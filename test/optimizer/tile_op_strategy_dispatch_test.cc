// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/pointwise_ops.h"
#include "optimizer_test_utils.h"
#include "paddle/cinn/common/type.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/hlir/spe/tile_tensor_view.h"
#include "paddle/cinn/ir/ir.h"
#include "paddle/cinn/ir/utils/ir_compare.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/cinn/lang/placeholder.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/program.h"

namespace spacemit::optimizer_test {
namespace {

namespace spe       = ::cinn::hlir::spe;
namespace ir        = ::cinn::ir;
namespace framework = ::cinn::hlir::framework;

pir::IrContext * EnsureOperatorDialect() {
    paddle::dialect::RegisterOperatorDialect();
    return pir::IrContext::Instance();
}

pir::DenseTensorType MakeDenseType(pir::IrContext * ctx, pir::Type dtype, const std::vector<int64_t> & dims) {
    return pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(dims));
}

struct ScopedPirOp {
    pir::Operation * op{ nullptr };

    explicit ScopedPirOp(pir::Operation * ptr) : op(ptr) {}

    ~ScopedPirOp() {
        if (op != nullptr) {
            op->Destroy();
        }
    }

    ScopedPirOp(const ScopedPirOp &)             = delete;
    ScopedPirOp & operator=(const ScopedPirOp &) = delete;
};

ScopedPirOp CreateRegisteredOp(pir::IrContext *                ctx,
                               const std::string &             op_name,
                               const std::vector<pir::Value> & inputs  = {},
                               const pir::AttributeMap &       attrs   = {},
                               const std::vector<pir::Type> &  outputs = {}) {
    const pir::OpInfo info = ctx->GetRegisteredOpInfo(op_name);
    EXPECT_TRUE(static_cast<bool>(info)) << "Expected registered PIR op: " << op_name;
    return ScopedPirOp(pir::Operation::Create(inputs, attrs, outputs, info, 0, {}, /*verify=*/false));
}

framework::TensorRegion MakeDomain(const std::vector<int64_t> & shape) {
    framework::TensorRegion region;
    for (int64_t dim : shape) {
        region.axes.push_back({ ir::Expr(int64_t{ 0 }), ir::Expr(dim) });
    }
    return region;
}

spe::TileStorageView MakeStorageView(const std::string &          name,
                                     const std::vector<int64_t> & shape,
                                     cinn::common::Type           type,
                                     spe::Residency               residency = spe::Residency::kDdr) {
    std::vector<ir::Expr> expr_shape;
    expr_shape.reserve(shape.size());
    for (int64_t d : shape) {
        expr_shape.emplace_back(d);
    }
    auto                  tensor = cinn::lang::CreatePlaceHolder(expr_shape, type, name);
    auto                  domain = MakeDomain(shape);
    std::vector<ir::Expr> origin(shape.size(), ir::Expr(int64_t{ 0 }));
    return spe::BindTileStorageView(tensor, residency, domain, origin, domain);
}

spe::TileOutput MakeTileOutput(const std::string &          name,
                               const std::vector<int64_t> & shape,
                               cinn::common::Type           type,
                               spe::Residency               residency = spe::Residency::kDdr) {
    spe::TileOutput out;
    out.storage          = MakeStorageView(name, shape, type, residency);
    out.iteration_region = out.storage.logical_domain;
    out.defined_region   = out.storage.logical_domain;
    out.owned_region     = out.storage.logical_domain;
    return out;
}

framework::OperandAccess MakeIdentityAccess(uint32_t operand_index, size_t rank, uint32_t output_index = 0) {
    framework::OperandAccess access;
    access.operand_index = operand_index;
    access.access_id     = operand_index;
    access.output_index  = output_index;
    for (size_t axis = 0; axis < rank; ++axis) {
        access.input_axes.push_back({ framework::AxisAccessKind::kMapped, static_cast<int64_t>(axis), 1, 0, 1, 1 });
    }
    return access;
}

std::set<std::string> CollectCallNames(const ir::stmt::BlockRef & block) {
    std::set<std::string> names;
    const auto            nodes =
        ir::ir_utils::CollectIRNodes(block, [](const ir::Expr * expr) { return expr->As<ir::Call>() != nullptr; });
    for (const auto & expr : nodes) {
        names.insert(expr.As<ir::Call>()->name);
    }
    return names;
}

template <typename Fn> void ExpectThrowsContaining(Fn && fn, const std::string & needle) {
    try {
        fn();
        FAIL() << "Expected exception containing: " << needle;
    } catch (const std::exception & ex) {
        EXPECT_NE(std::string(ex.what()).find(needle), std::string::npos)
            << "Actual error: " << ex.what() << "\nExpected substring: " << needle;
    }
}

spe::TileLoweringContext MakeLoweringContext() {
    spe::TileLoweringContext ctx;
    ctx.target = DefaultTestTarget();
    return ctx;
}

}  // namespace

TEST(TileOpStrategyDispatch, ConvTransposeSchedulesPackOutsideChannelBlocksOnlyForDisjointInt8) {
    auto *       ctx = EnsureOperatorDialect();
    pir::Program program(ctx);
    pir::Builder builder(ctx, program.block());
    const auto   i8  = pir::Int8Type::get(ctx);
    const auto   f32 = pir::Float32Type::get(ctx);
    auto         arg = [&](pir::Type dtype, const std::vector<int64_t> & dims) {
        return program.block()->AddArg(MakeDenseType(ctx, dtype, dims));
    };
    using CT    = paddle::dialect::Conv2dTransposeMmt4dOp;
    using Shape = std::vector<int64_t>;
    auto build  = [&](Shape kernel, Shape pads, Shape dilation, int64_t width, bool real = false) {
        const pir::Value none;
        const auto       zp   = arg(i8, { 1 });
        const auto       taps = kernel[0] * kernel[1];
        return builder.Build<CT>(arg(i8, { 1, 3, 7, 13 }), arg(i8, { 1, taps, 2, 1, 32, 16 }), none, none, none,
                                  Shape{ 1, 6, width, 35 }, 16, 32, 16, false, Shape{ 2, 3 }, pads, dilation, kernel, 1,
                                  std::string("spe_mmt4d_quantize_v2"), true, arg(f32, { 35 }),
                                  arg(pir::Int32Type::get(ctx), { taps * 2, 32 }), zp, real ? none : zp,
                                 real ? pir::Type(f32) : pir::Type(i8));
    };
    auto schedule = [&](const CT & conv) {
        return spe::DeclareConv2dTransposeMmt4dSchedule(
                   conv, 13, { ir::Expr(1), ir::Expr(3), ir::Expr(17), ir::Expr(35) }, { 1, 3, 17, 35 }, 1)
            .problem;
    };
    const Shape zero(4, 0), unit{ 1, 1 };
    const auto  disjoint = build({ 2, 3 }, zero, unit, 21);
    const auto  direct   = schedule(disjoint);
    ASSERT_EQ(direct.calls.size(), 2u);
    const auto solved = spe::SolveLoopScheduleScored(direct, 128 * 1024);
    ASSERT_TRUE(solved.solved);
    ASSERT_FALSE(solved.decision.axis_order.empty());
    EXPECT_EQ(solved.decision.axis_order.back()->name, "ocb");
    EXPECT_EQ(direct.calls[0].id, spe::kCallPack);
    EXPECT_EQ(direct.calls[1].id, spe::kCallCompute);
    const auto overlap = build({ 2, 4 }, zero, unit, 22);
    const auto generic = schedule(overlap);
    EXPECT_EQ(generic.calls.size(), 1u);
    EXPECT_EQ(spe::EvaluateScratchFootprint(generic, {}) - spe::EvaluateScratchFootprint(direct, {}), 16 * 3 * 32 * 4);
    EXPECT_EQ(schedule(build({ 2, 3 }, { 0, 1, 0, 0 }, unit, 20)).calls.size(), 1u);
    EXPECT_EQ(schedule(build({ 2, 3 }, zero, { 1, 2 }, 23)).calls.size(), 1u);
    EXPECT_EQ(schedule(build({ 2, 3 }, zero, unit, 22)).calls.size(), 1u);
    EXPECT_EQ(schedule(build({ 2, 3 }, zero, unit, 21, true)).calls.size(), 1u);

    // An output window starting mid-stride, with empty phases and a C tail.
    auto lower = [&](const CT & conv, int64_t width) {
        framework::OpTileAccess            access;
        std::vector<spe::TileStorageView>  views;
        std::vector<std::optional<size_t>> indices;
        for (uint32_t slot = 0; slot < conv.operation()->num_operands(); ++slot) {
            const auto value = conv.operand_source(slot);
            if (!value) {
                indices.emplace_back();
                continue;
            }
            const auto type  = value.type().cast<pir::DenseTensorType>();
            const auto dims  = ::common::vectorize<int64_t>(type.dims());
            const auto dtype = type.dtype() == i8  ? cinn::common::Int(8) :
                               type.dtype() == f32 ? cinn::common::Float(32) :
                                                     cinn::common::Int(32);
            indices.emplace_back(views.size());
            views.push_back(MakeStorageView("ct_in_" + std::to_string(slot), dims, dtype));
            auto read = MakeIdentityAccess(slot, dims.size());
            for (auto & axis : read.input_axes) {
                axis.kind = framework::AxisAccessKind::kFull;
            }
            access.tensor_reads.push_back(read);
        }
        auto output = MakeTileOutput("ct_out", { 1, 6, width, 35 }, cinn::common::Int(8), spe::Residency::kTcmScratch);
        output.iteration_region.axes[2] = { ir::Expr(int64_t{ 1 }), ir::Expr(int64_t{ 1 }) };
        output.defined_region           = output.iteration_region;
        output.owned_region             = output.iteration_region;
        output.storage.available_region = output.iteration_region;
        auto inv = spe::MakeOpTileInvocation(conv.operation(), indices, views, { output }, access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        auto ctx            = MakeLoweringContext();
        ctx.schedule_budget = 128 * 1024;
        return CollectCallNames(spe::LowerOp(inv, ctx));
    };
    const auto calls = lower(disjoint, 21);
    EXPECT_TRUE(calls.count("spe_conv2d_transpose_finalize_quantize"));
    EXPECT_FALSE(calls.count("spe_col2im_2d_nc"));
    EXPECT_FALSE(calls.count("spe_col2im_2d_nc_common"));
    EXPECT_TRUE(lower(overlap, 22).count("spe_col2im_2d_nc_common"));
}

TEST(TileOpStrategyDispatch, FloatingGeluRequestsStandardPrecision) {
    auto *       ctx  = EnsureOperatorDialect();
    const auto   type = MakeDenseType(ctx, pir::Float32Type::get(ctx), { 2, 4 });
    pir::Program program(ctx);
    const auto   input = program.block()->AddArg(type);
    const auto   dtype = cinn::common::Float(32);
    for (const std::string mode : { "", "none", "tanh" }) {
        SCOPED_TRACE(mode);
        pir::AttributeMap attrs;
        if (!mode.empty()) {
            attrs.emplace("approximate", pir::StrAttribute::get(ctx, mode));
        }
        auto                    op = CreateRegisteredOp(ctx, "pd_op.gelu", { input }, attrs, { type });
        framework::OpTileAccess access;
        access.tensor_reads.push_back(MakeIdentityAccess(0, 2));
        auto inv =
            spe::MakeOpTileInvocation(op.op, { std::optional<size_t>{ 0 } }, { MakeStorageView("in", { 2, 4 }, dtype) },
                                      { MakeTileOutput("out", { 2, 4 }, dtype) }, access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        const auto body  = spe::LowerOp(inv, MakeLoweringContext());
        const auto calls = ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * expr) {
            const auto * call = expr->As<ir::Call>();
            return call && call->name == "spe_unary_2d";
        });
        ASSERT_EQ(calls.size(), 1U);
        const auto * call = calls.begin()->As<ir::Call>();
        EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.semantic")),
                  mode == "tanh" ? "pd_op.gelu_tanh" : "pd_op.gelu");
        ASSERT_FALSE(call->read_args.empty());
        const auto * config = call->read_args.back().As<ir::Call>();
        ASSERT_NE(config, nullptr);
        EXPECT_EQ(config->name, "spe_unary_config");
        EXPECT_EQ(std::get<int>(config->attrs.at("spe.precision_mode")), 0);
    }
}

TEST(TileOpStrategyDispatch, PerAxisQdqUsesOneCoreRowPerEncoding) {
    auto *       ctx = EnsureOperatorDialect();
    const auto   f32 = pir::Float32Type::get(ctx);
    const auto   i8  = pir::Int8Type::get(ctx);
    pir::Program program(ctx);
    for (int64_t axis : { 0, 1 }) {
        const int64_t count = axis == 0 ? 2 : 4;
        for (bool quantize : { true, false }) {
            SCOPED_TRACE(::testing::Message() << axis << "/" << quantize);
            auto *     block = program.block();
            const auto x     = block->AddArg(MakeDenseType(ctx, quantize ? pir::Type(f32) : pir::Type(i8), { 2, 4 }));
            const auto scale = block->AddArg(MakeDenseType(ctx, f32, { count }));
            const auto zp    = block->AddArg(MakeDenseType(ctx, i8, { count }));
            auto       op    = CreateRegisteredOp(ctx, quantize ? "pd_op.quantize_linear" : "pd_op.dequantize_linear",
                                                  {
                                             x, scale, zp
            },
                                                  { { "axis", pir::Int64Attribute::get(ctx, axis) } },
                                                  { MakeDenseType(ctx, quantize ? pir::Type(i8) : pir::Type(f32), { 2, 4 }) });
            framework::OpTileAccess access;
            access.tensor_reads.push_back(MakeIdentityAccess(0, 2));
            for (uint32_t slot : { 1u, 2u }) {
                auto param          = MakeIdentityAccess(slot, 1);
                param.input_axes[0] = { framework::AxisAccessKind::kMapped, axis, 1, 0, 1, 1 };
                access.tensor_reads.push_back(param);
            }
            auto input  = quantize ? cinn::common::Float(32) : cinn::common::Int(8);
            auto output = quantize ? cinn::common::Int(8) : cinn::common::Float(32);
            auto inv    = spe::MakeOpTileInvocation(
                op.op, { size_t{ 0 }, size_t{ 1 }, size_t{ 2 } },
                { MakeStorageView("x", { 2, 4 }, input), MakeStorageView("s", { count }, cinn::common::Float(32)),
                     MakeStorageView("z", { count }, cinn::common::Int(8)) },
                { MakeTileOutput("y", { 2, 4 }, output) }, access);
            spe::VerifyInvocationCoverage(&inv, {}, {});
            const auto body = spe::LowerOp(inv, MakeLoweringContext());
            const auto calls =
                ir::ir_utils::CollectIRNodes(body, [](const ir::Expr * e) { return e->As<ir::Call>() != nullptr; });
            ASSERT_EQ(calls.size(), 1u);
            const auto * call = calls.begin()->As<ir::Call>();
            EXPECT_EQ(call->name, quantize ? "spe_quantize_2d" : "spe_dequantize_2d");
            EXPECT_EQ(std::get<std::string>(call->attrs.at("spe.name_space")), "spekernel");
            ASSERT_EQ(call->read_args.size(), 10u);
            const auto &  args = call->read_args;
            const int64_t cols = axis == 0 ? 4 : 1;
            EXPECT_EQ(args[6].as_int64(), 1);
            EXPECT_EQ(args[7].as_int64(), cols);
            EXPECT_EQ(args[2].as_int64(), cols * input.bytes());
            EXPECT_EQ(args[5].as_int64(), cols * output.bytes());
            const auto * s    = args[8].As<ir::Load>();
            const auto * cast = args[9].As<ir::Cast>();
            ASSERT_NE(s, nullptr);
            ASSERT_NE(cast, nullptr);
            const auto * z = cast->v().As<ir::Load>();
            ASSERT_NE(z, nullptr);
            EXPECT_EQ(s->name(), "s");
            EXPECT_EQ(z->name(), "z");
            ASSERT_EQ(s->indices.size(), 1u);
            ASSERT_EQ(z->indices.size(), 1u);
            EXPECT_FALSE(s->indices[0].As<ir::IntImm>());
            EXPECT_TRUE(ir::ir_utils::IRCompare(s->indices[0], z->indices[0]));
        }
    }
}

TEST(TileOpStrategyDispatch, LowerOpDispatchesRepresentativeFamiliesToDistinctKernels) {
    auto *       ctx       = EnsureOperatorDialect();
    const auto   f32_ir    = pir::Float32Type::get(ctx);
    const auto   i8_ir     = pir::Int8Type::get(ctx);
    const auto   i32_ir    = pir::Int32Type::get(ctx);
    const auto   bool_ir   = pir::BoolType::get(ctx);
    const auto   f32_2x4   = MakeDenseType(ctx, f32_ir, { 2, 4 });
    const auto   i8_2x4    = MakeDenseType(ctx, i8_ir, { 2, 4 });
    const auto   i32_2x4   = MakeDenseType(ctx, i32_ir, { 2, 4 });
    const auto   b_2x4     = MakeDenseType(ctx, bool_ir, { 2, 4 });
    const auto   f32_1     = MakeDenseType(ctx, f32_ir, { 1 });
    const auto   i8_1      = MakeDenseType(ctx, i8_ir, { 1 });
    const auto   lower_ctx = MakeLoweringContext();
    pir::Program program(ctx);
    pir::Block * block   = program.block();
    const auto   add_arg = [&](pir::Type t) {
        return block->AddArg(t);
    };

    const auto x_f32  = add_arg(f32_2x4);
    const auto y_f32  = add_arg(f32_2x4);
    const auto x_i8   = add_arg(i8_2x4);
    const auto x_i32  = add_arg(i32_2x4);
    const auto y_i32  = add_arg(i32_2x4);
    const auto x_bool = add_arg(b_2x4);
    const auto y_bool = add_arg(b_2x4);
    const auto s_in   = add_arg(f32_1);
    const auto zp_in  = add_arg(i8_1);
    const auto s_out  = add_arg(f32_1);
    const auto zp_out = add_arg(i8_1);

    const auto lower_unary_like = [&](const std::string & op_name, pir::Value in_val, pir::Type out_type,
                                      cinn::common::Type in_t, cinn::common::Type out_t,
                                      const pir::AttributeMap & attrs = {}) {
        auto                    op = CreateRegisteredOp(ctx, op_name, { in_val }, attrs, { out_type });
        framework::OpTileAccess access;
        access.tensor_reads.push_back(MakeIdentityAccess(0, 2));
        auto inv =
            spe::MakeOpTileInvocation(op.op, { std::optional<size_t>{ 0 } }, { MakeStorageView("in", { 2, 4 }, in_t) },
                                      { MakeTileOutput("out", { 2, 4 }, out_t) }, access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        return CollectCallNames(spe::LowerOp(inv, lower_ctx));
    };

    const auto lower_binary_like = [&](const std::string & op_name, pir::Value lhs, pir::Value rhs, pir::Type out_type,
                                       cinn::common::Type elem_t) {
        auto                    op = CreateRegisteredOp(ctx, op_name, { lhs, rhs }, {}, { out_type });
        framework::OpTileAccess access;
        access.tensor_reads.push_back(MakeIdentityAccess(0, 2));
        access.tensor_reads.push_back(MakeIdentityAccess(1, 2));
        auto inv = spe::MakeOpTileInvocation(
            op.op, { std::optional<size_t>{ 0 }, std::optional<size_t>{ 1 } },
            { MakeStorageView("lhs", { 2, 4 }, elem_t), MakeStorageView("rhs", { 2, 4 }, elem_t) },
            { MakeTileOutput("out", { 2, 4 }, elem_t) }, access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        return CollectCallNames(spe::LowerOp(inv, lower_ctx));
    };

    // Distinct kernel identities across pointwise, cast, copy, requantize, assign_value, col_scale, and view ops.
    EXPECT_EQ(lower_unary_like("pd_op.relu", x_f32, f32_2x4, cinn::common::Float(32), cinn::common::Float(32))
                  .count("spe_unary_2d"),
              1U);
    EXPECT_EQ(lower_binary_like("pd_op.add", x_f32, y_f32, f32_2x4, cinn::common::Float(32)).count("spe_binary_2d"),
              1U);
    EXPECT_EQ(lower_unary_like("pd_op.logical_not", x_bool, b_2x4, cinn::common::Bool(), cinn::common::Bool())
                  .count("spe_logical_unary_2d"),
              1U);
    EXPECT_EQ(lower_binary_like("pd_op.logical_and", x_bool, y_bool, b_2x4, cinn::common::Bool())
                  .count("spe_logical_binary_2d"),
              1U);
    EXPECT_EQ(lower_unary_like("pd_op.bitwise_not", x_i32, i32_2x4, cinn::common::Int(32), cinn::common::Int(32))
                  .count("spe_bitwise_unary_2d"),
              1U);
    EXPECT_EQ(lower_binary_like("pd_op.bitwise_and", x_i32, y_i32, i32_2x4, cinn::common::Int(32))
                  .count("spe_bitwise_binary_2d"),
              1U);
    // Cast must route to spe_cast_2d (NOT LowerUnary).
    {
        const auto calls = lower_unary_like("pd_op.cast", x_f32, i8_2x4, cinn::common::Float(32), cinn::common::Int(8));
        EXPECT_EQ(calls.count("spe_cast_2d"), 1U);
        EXPECT_EQ(calls.count("spe_unary_2d"), 0U);
    }
    // Copy must route to spe_memcpy (NOT LowerCast or LowerUnary).
    {
        const auto calls =
            lower_unary_like("pd_op.copy", x_f32, f32_2x4, cinn::common::Float(32), cinn::common::Float(32));
        EXPECT_EQ(calls.count("spe_memcpy"), 1U);
        EXPECT_EQ(calls.count("spe_cast_2d"), 0U);
    }
    // RequantizeLinear must route to spe_requantize_2d.
    {
        auto op =
            CreateRegisteredOp(ctx, "pd_op.requantize_linear", { x_i8, s_in, zp_in, s_out, zp_out }, {}, { i8_2x4 });
        framework::OpTileAccess access;
        access.tensor_reads.push_back(MakeIdentityAccess(0, 2));
        for (uint32_t slot = 1; slot < 5; ++slot) {
            framework::OperandAccess param;
            param.operand_index = slot;
            param.access_id     = slot;
            param.output_index  = 0;
            param.input_axes.push_back({ framework::AxisAccessKind::kFull, -1, 1, 0, 1, 1 });
            access.tensor_reads.push_back(param);
        }
        auto inv = spe::MakeOpTileInvocation(
            op.op,
            { std::optional<size_t>{ 0 }, std::optional<size_t>{ 1 }, std::optional<size_t>{ 2 },
              std::optional<size_t>{ 3 }, std::optional<size_t>{ 4 } },
            { MakeStorageView("in", { 2, 4 }, cinn::common::Int(8)),
              MakeStorageView("s_in", { 1 }, cinn::common::Float(32)),
              MakeStorageView("zp_in", { 1 }, cinn::common::Int(8)),
              MakeStorageView("s_out", { 1 }, cinn::common::Float(32)),
              MakeStorageView("zp_out", { 1 }, cinn::common::Int(8)) },
            { MakeTileOutput("out", { 2, 4 }, cinn::common::Int(8)) }, access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        const auto calls = CollectCallNames(spe::LowerOp(inv, lower_ctx));
        EXPECT_EQ(calls.count("spe_requantize_2d"), 1U);
    }
    // AssignValue (singleton fill) must route to spe_fill_n.
    {
        pir::AttributeMap attrs;
        attrs["shape"] =
            pir::ArrayAttribute::get(ctx, { pir::Int64Attribute::get(ctx, 2), pir::Int64Attribute::get(ctx, 4) });
        attrs["dtype"]             = paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::FLOAT32);
        attrs["values"]            = pir::ArrayAttribute::get(ctx, { pir::FloatAttribute::get(ctx, 1.5f) });
        auto                    op = CreateRegisteredOp(ctx, "pd_op.assign_value", {}, attrs, { f32_2x4 });
        framework::OpTileAccess access;
        auto                    inv = spe::MakeOpTileInvocation(op.op, {}, {},
                                                                { MakeTileOutput("out", { 2, 4 }, cinn::common::Float(32)) }, access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        const auto calls = CollectCallNames(spe::LowerOp(inv, lower_ctx));
        EXPECT_EQ(calls.count("spe_fill_n"), 1U);
    }
    // ColScale (typed OpT) must route to spe_col_scale.
    {
        const auto        w_2x4 = add_arg(f32_2x4);
        const auto        s_4   = add_arg(MakeDenseType(ctx, f32_ir, { 4 }));
        pir::AttributeMap attrs;
        attrs["channels"] = pir::Int64Attribute::get(ctx, 4);
        auto op =
            CreateRegisteredOp(ctx, paddle::dialect::ColScaleOp::name(), { x_f32, w_2x4, s_4 }, attrs, { f32_2x4 });
        framework::OpTileAccess access;
        for (uint32_t slot = 0; slot < 3; ++slot) {
            framework::OperandAccess read;
            read.operand_index = slot;
            read.access_id     = slot;
            read.output_index  = 0;
            const size_t rank  = slot == 2 ? 1U : 2U;
            for (size_t a = 0; a < rank; ++a) {
                read.input_axes.push_back({ framework::AxisAccessKind::kFull, -1, 1, 0, 1, 1 });
            }
            access.tensor_reads.push_back(read);
        }
        auto inv = spe::MakeOpTileInvocation(
            op.op, { std::optional<size_t>{ 0 }, std::optional<size_t>{ 1 }, std::optional<size_t>{ 2 } },
            { MakeStorageView("in", { 2, 4 }, cinn::common::Float(32)),
              MakeStorageView("w", { 2, 4 }, cinn::common::Float(32)),
              MakeStorageView("s", { 4 }, cinn::common::Float(32)) },
            { MakeTileOutput("out", { 2, 4 }, cinn::common::Float(32)) }, access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        const auto calls = CollectCallNames(spe::LowerOp(inv, lower_ctx));
        EXPECT_EQ(calls.count("spe_col_scale"), 1U);
    }
    // View ops (flatten/reshape/squeeze/unsqueeze/slice) must produce empty BlockRef via LowerFlatten.
    for (const std::string & view_op :
         { "pd_op.flatten", "pd_op.reshape", "pd_op.squeeze", "pd_op.unsqueeze", "pd_op.slice" }) {
        auto                    op = CreateRegisteredOp(ctx, view_op, { x_f32 }, {}, { f32_2x4 });
        framework::OpTileAccess access;
        access.tensor_reads.push_back(MakeIdentityAccess(0, 2));
        auto inv = spe::MakeOpTileInvocation(op.op, { std::optional<size_t>{ 0 } },
                                             { MakeStorageView("in", { 2, 4 }, cinn::common::Float(32)) },
                                             { MakeTileOutput("out", { 2, 4 }, cinn::common::Float(32)) }, access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        const auto body = spe::LowerOp(inv, lower_ctx);
        EXPECT_TRUE(body->stmts().empty()) << view_op;
    }
    // LowerOpMulti: split (2 outputs) emits empty block; concat (TCM scratch) emits spe_memcpy / spe_memcpy2d.
    {
        auto                    split_op = CreateRegisteredOp(ctx, "pd_op.split", { x_f32 }, {}, { f32_2x4, f32_2x4 });
        framework::OpTileAccess access;
        access.tensor_reads.push_back(MakeIdentityAccess(0, 2, 0));
        auto inv = spe::MakeOpTileInvocation(split_op.op, { std::optional<size_t>{ 0 } },
                                             { MakeStorageView("in", { 2, 4 }, cinn::common::Float(32)) },
                                             { MakeTileOutput("out0", { 2, 4 }, cinn::common::Float(32)),
                                               MakeTileOutput("out1", { 2, 4 }, cinn::common::Float(32)) },
                                             access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        const auto body = spe::LowerOpMulti(inv, lower_ctx);
        EXPECT_TRUE(body->stmts().empty());
    }
    {
        const auto        f32_4x4 = MakeDenseType(ctx, f32_ir, { 4, 4 });
        pir::AttributeMap attrs;
        attrs["axis"]  = pir::Int64Attribute::get(ctx, 0);
        auto concat_op = CreateRegisteredOp(ctx, "pd_op.concat", { x_f32, y_f32 }, attrs, { f32_4x4 });
        framework::OpTileAccess access;
        access.tensor_reads.push_back(MakeIdentityAccess(0, 2));
        access.tensor_reads.push_back(MakeIdentityAccess(1, 2));
        auto inv = spe::MakeOpTileInvocation(
            concat_op.op, { std::optional<size_t>{ 0 }, std::optional<size_t>{ 1 } },
            { MakeStorageView("in0", { 2, 4 }, cinn::common::Float(32)),
              MakeStorageView("in1", { 2, 4 }, cinn::common::Float(32)) },
            { MakeTileOutput("out", { 4, 4 }, cinn::common::Float(32), spe::Residency::kTcmScratch) }, access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        const auto calls = CollectCallNames(spe::LowerOpMulti(inv, lower_ctx));
        EXPECT_TRUE(calls.count("spe_memcpy") > 0 || calls.count("spe_memcpy2d") > 0);
    }
}

TEST(TileOpStrategyDispatch, CompleteRegistryMembershipAndMultiOutputErrorPrecedence) {
    auto *       ctx       = EnsureOperatorDialect();
    const auto   lower_ctx = MakeLoweringContext();
    const auto   f32_ir    = pir::Float32Type::get(ctx);
    const auto   f32_2x4   = MakeDenseType(ctx, f32_ir, { 2, 4 });
    pir::Program program(ctx);
    pir::Block * block = program.block();
    const auto   x_f32 = block->AddArg(f32_2x4);

    // Every single one of the 87 ops in LowerOp must be dispatched (must NOT throw "has no spine-kernel lowering").
    std::vector<std::string> single_output_ops = {
        // 22 typed ops
        paddle::dialect::Conv2dTransposeMmt4dOp::name(),
        paddle::dialect::Conv2dTransposeMmt4dPackWeightOp::name(),
        paddle::dialect::Conv2dIm2colMmt4dOp::name(),
        paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp::name(),
        paddle::dialect::Conv2dExpandIm2colMmt4dOp::name(),
        paddle::dialect::Conv2dDirectOp::name(),
        paddle::dialect::Conv2dDwOp::name(),
        paddle::dialect::Conv2dGdwOp::name(),
        paddle::dialect::Pool2DAvgOp::name(),
        paddle::dialect::Pool2DMaxOp::name(),
        paddle::dialect::ColScaleOp::name(),
        paddle::dialect::ColSumOp::name(),
        paddle::dialect::PoolNdGlobalAvgOp::name(),
        paddle::dialect::PoolNdGlobalMaxOp::name(),
        paddle::dialect::Conv2dMmt4dPackWeightOp::name(),
        paddle::dialect::Conv2dDirectPackWeightOp::name(),
        paddle::dialect::Conv2dDwPackWeightOp::name(),
        paddle::dialect::Conv2dGdwPackWeightOp::name(),
        paddle::dialect::MatmulMmt4dPackWeightOp::name(),
        paddle::dialect::MatmulMmt4dConstantOp::name(),
        paddle::dialect::MatmulMmt4dConstantWithBinaryOp::name(),
        paddle::dialect::SEModuleOp::name(),
        // 20 named non-pointwise ops
        "pd_op.depth_to_space",
        "pd_op.resize2d",
        "pd_op.requantize_linear",
        "pd_op.cast",
        "pd_op.copy",
        "pd_op.assign_value",
        "pd_op.permute_single_axis",
        "pd_op.gather",
        "pd_op.gather_elements",
        "pd_op.flatten",
        "pd_op.reshape",
        "pd_op.squeeze",
        "pd_op.unsqueeze",
        "pd_op.slice",
        "pd_op.layer_norm",
        "pd_op.mean",
        "pd_op.sum",
        "pd_op.softmax",
        "pd_op.log_softmax",
        "pd_op.matmul_mmt4d",
    };

    size_t pointwise_tile_count = 0;
    for (const auto & desc : core::kPointwiseOps) {
        if (desc.tile_elementwise) {
            single_output_ops.emplace_back(desc.pir_name);
            ++pointwise_tile_count;
        }
    }
    EXPECT_EQ(pointwise_tile_count, 45U);
    EXPECT_EQ(single_output_ops.size(), 87U);
    EXPECT_EQ(std::set<std::string>(single_output_ops.begin(), single_output_ops.end()).size(), 87U);

    for (const auto & op_name : single_output_ops) {
        auto                  op = CreateRegisteredOp(ctx, op_name, {}, {}, { f32_2x4 });
        spe::OpTileInvocation inv;
        inv.op = op.op;
        try {
            (void) spe::LowerOp(inv, lower_ctx);
        } catch (const std::exception & ex) {
            EXPECT_EQ(std::string(ex.what()).find("has no spine-kernel lowering"), std::string::npos)
                << "Op unexpectedly missed LowerOp dispatch: " << op_name << "\nError: " << ex.what();
        }
    }

    // Non-tile_elementwise pointwise ops without custom lowerers + other unsupported ops must throw missing lowering.
    const std::set<std::string> custom_non_tile_pw = { "pd_op.cast", "pd_op.copy", "pd_op.requantize_linear" };
    for (const auto & desc : core::kPointwiseOps) {
        if (!desc.tile_elementwise && !custom_non_tile_pw.count(std::string(desc.pir_name))) {
            auto                  op = CreateRegisteredOp(ctx, std::string(desc.pir_name), {}, {}, { f32_2x4 });
            spe::OpTileInvocation inv;
            inv.op = op.op;
            ExpectThrowsContaining([&] { (void) spe::LowerOp(inv, lower_ctx); }, "has no spine-kernel lowering");
        }
    }
    for (const std::string & unsupported : { "pd_op.matmul", "pd_op.conv2d", "pd_op.batch_norm", "pd_op.pad",
                                             "pd_op.tile", "pd_op.where", "pd_op.equal" }) {
        auto                  op = CreateRegisteredOp(ctx, unsupported, {}, {}, { f32_2x4 });
        spe::OpTileInvocation inv;
        inv.op = op.op;
        ExpectThrowsContaining([&] { (void) spe::LowerOp(inv, lower_ctx); }, "has no spine-kernel lowering");
    }

    // Direct LowerOp on the 3 LowerOpMulti ops must throw "has no spine-kernel lowering" (C5).
    for (const std::string & multi_op : { std::string("pd_op.split"), std::string("pd_op.concat"),
                                          std::string(paddle::dialect::ColSumColScaleHpOp::name()) }) {
        auto                  op = CreateRegisteredOp(ctx, multi_op, {}, {}, { f32_2x4 });
        spe::OpTileInvocation inv;
        inv.op = op.op;
        ExpectThrowsContaining([&] { (void) spe::LowerOp(inv, lower_ctx); }, "has no spine-kernel lowering");
    }

    // LowerOpMulti on ColSumColScaleHpOp (2 outputs) must enter LowerColsumColscaleHp (NOT single-output error).
    {
        auto op =
            CreateRegisteredOp(ctx, paddle::dialect::ColSumColScaleHpOp::name(), { x_f32 }, {}, { f32_2x4, f32_2x4 });
        framework::OpTileAccess access;
        access.tensor_reads.push_back(MakeIdentityAccess(0, 2, 0));
        auto inv = spe::MakeOpTileInvocation(op.op, { std::optional<size_t>{ 0 } },
                                             { MakeStorageView("in", { 2, 4 }, cinn::common::Float(32)) },
                                             { MakeTileOutput("o0", { 2, 4 }, cinn::common::Float(32)),
                                               MakeTileOutput("o1", { 2, 4 }, cinn::common::Float(32)) },
                                             access);
        spe::VerifyInvocationCoverage(&inv, {}, {});
        try {
            (void) spe::LowerOpMulti(inv, lower_ctx);
        } catch (const std::exception & ex) {
            const std::string msg = ex.what();
            EXPECT_EQ(msg.find("this compute family requires one output"), std::string::npos) << msg;
            EXPECT_EQ(msg.find("has no spine-kernel lowering"), std::string::npos) << msg;
        }
    }

    // LowerOpMulti on an unsupported 2-output op must throw "this compute family requires one output" BEFORE LowerOp.
    {
        auto                    op = CreateRegisteredOp(ctx, "pd_op.matmul", { x_f32 }, {}, { f32_2x4, f32_2x4 });
        framework::OpTileAccess access;
        access.tensor_reads.push_back(MakeIdentityAccess(0, 2, 0));
        auto inv = spe::MakeOpTileInvocation(op.op, { std::optional<size_t>{ 0 } },
                                             { MakeStorageView("in", { 2, 4 }, cinn::common::Float(32)) },
                                             { MakeTileOutput("o0", { 2, 4 }, cinn::common::Float(32)),
                                               MakeTileOutput("o1", { 2, 4 }, cinn::common::Float(32)) },
                                             access);
        ExpectThrowsContaining([&] { (void) spe::LowerOpMulti(inv, lower_ctx); },
                               "this compute family requires one output");
    }

    // Null source op checks on both LowerOp and LowerOpMulti.
    {
        spe::OpTileInvocation null_inv;
        ExpectThrowsContaining([&] { (void) spe::LowerOp(null_inv, lower_ctx); }, "LowerOp requires a source op");
        ExpectThrowsContaining([&] { (void) spe::LowerOpMulti(null_inv, lower_ctx); },
                               "invocation requires a source operation");
    }
}

TEST(TileOpStrategyDispatch, NullOpInfoAndWrongTypeIdEnforcement) {
    const auto lower_ctx = MakeLoweringContext();
    const auto f32_t     = cinn::common::Float(32);

    // 1. Null OpInfo: LowerOp throws missing lowering, AcceptsSectionStorage allows, WholeOpOutput rejects.
    {
        ScopedPirOp           null_op(pir::Operation::Create({}, {}, {}, pir::OpInfo(), 0, {}, /*verify=*/false));
        spe::OpTileInvocation inv;
        inv.op = null_op.op;
        ExpectThrowsContaining([&] { (void) spe::LowerOp(inv, lower_ctx); }, "has no spine-kernel lowering");
        EXPECT_TRUE(spe::AcceptsSectionStorage(*null_op.op, 0, false, f32_t, { 2, 4 }, { 4, 1 }));
        EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*null_op.op, { 1, 2, 3, 4 }, { 24, 12, 4, 1 }));
    }

    // 2. Test-local IrContext with synthetic dummy TypeId under typed-op names (C6 / Gap 2).
    {
        pir::IrContext local_ctx;
        static int     kDummyIdTag    = 0;
        const auto     dummy_id       = pir::TypeId::RecoverFromVoidPointer(&kDummyIdTag);
        auto           register_dummy = [&](const char * name) {
            local_ctx.RegisterOpInfo(nullptr, dummy_id, name, {}, {}, 0, nullptr, nullptr, nullptr);
            return local_ctx.GetRegisteredOpInfo(name);
        };

        const auto f32_local   = pir::Float32Type::get(&local_ctx);
        const auto f32_2x4_loc = MakeDenseType(&local_ctx, f32_local, { 2, 4 });

        // Typed single-output op with wrong TypeId must fail LowerOp dispatch instead of crashing on null dyn_cast.
        {
            const auto  fake_info = register_dummy(paddle::dialect::Conv2dDirectOp::name());
            ScopedPirOp fake_op(pir::Operation::Create({}, {}, { f32_2x4_loc }, fake_info, 0, {}, /*verify=*/false));
            ASSERT_FALSE(fake_op.op->isa<paddle::dialect::Conv2dDirectOp>());
            spe::OpTileInvocation inv;
            inv.op = fake_op.op;
            ExpectThrowsContaining([&] { (void) spe::LowerOp(inv, lower_ctx); }, "has no spine-kernel lowering");
        }

        // Typed multi-output op with wrong TypeId and 2 outputs must hit single-output error, NOT LowerColsumColscaleHp.
        {
            const auto  fake_info = register_dummy(paddle::dialect::ColSumColScaleHpOp::name());
            ScopedPirOp fake_op(
                pir::Operation::Create({}, {}, { f32_2x4_loc, f32_2x4_loc }, fake_info, 0, {}, /*verify=*/false));
            ASSERT_FALSE(fake_op.op->isa<paddle::dialect::ColSumColScaleHpOp>());
            framework::OpTileAccess access;
            auto                    inv = spe::MakeOpTileInvocation(
                fake_op.op, {}, {}, { MakeTileOutput("o0", { 2, 4 }, f32_t), MakeTileOutput("o1", { 2, 4 }, f32_t) },
                access);
            ExpectThrowsContaining([&] { (void) spe::LowerOpMulti(inv, lower_ctx); },
                                   "this compute family requires one output");
        }

        // PermuteSingleAxisOp with wrong TypeId must fall through to true in AcceptsSectionStorage (matches baseline).
        {
            const auto  fake_info = register_dummy(paddle::dialect::PermuteSingleAxisOp::name());
            ScopedPirOp fake_op(pir::Operation::Create({}, {}, { f32_2x4_loc }, fake_info, 0, {}, /*verify=*/false));
            ASSERT_FALSE(static_cast<bool>(fake_op.op->dyn_cast<paddle::dialect::PermuteSingleAxisOp>()));
            EXPECT_TRUE(spe::AcceptsSectionStorage(*fake_op.op, 0, false, f32_t, { 2, 4 }, { 8, 2 }));
        }
    }
}

TEST(TileOpStrategyDispatch, SupportsStridedWholeOperatorOutputCoversAllSixOpsAndBoundaries) {
    auto * ctx = EnsureOperatorDialect();

    // pd_op.grid_sample: rank 4 with non-overlapping positive strides (even strided inner axis).
    {
        auto op = CreateRegisteredOp(ctx, "pd_op.grid_sample");
        EXPECT_TRUE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 1, 2, 3, 4 }, { 48, 24, 8, 2 }));
        EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 2, 3, 4 }, { 12, 4, 1 }));
        // Overlapping strides rejected upfront.
        EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 1, 2, 3, 4 }, { 12, 6, 2, 1 }));
    }

    // pd_op.permute_expand_single_axis: rank 4 AND strides[3] == 1.
    {
        auto op = CreateRegisteredOp(ctx, "pd_op.permute_expand_single_axis");
        EXPECT_TRUE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 1, 2, 3, 4 }, { 48, 24, 8, 1 }));
        EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 1, 2, 3, 4 }, { 48, 24, 8, 2 }));
        EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 2, 3, 4 }, { 12, 4, 1 }));
    }

    // pd_op.attention, pd_op.swin_attention, pd_op.rotary_embedding: strides.back() == 1.
    for (const std::string & op_name : { "pd_op.attention", "pd_op.swin_attention", "pd_op.rotary_embedding" }) {
        auto op = CreateRegisteredOp(ctx, op_name);
        EXPECT_TRUE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 2, 3, 4 }, { 24, 8, 1 })) << op_name;
        EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 2, 3, 4 }, { 24, 8, 2 })) << op_name;
        EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 2, 3, 1 }, { 12, 4, 2 })) << op_name;
    }

    // pd_op.yolo_decode: shape.back() == 1 || strides.back() == 1.
    {
        auto op = CreateRegisteredOp(ctx, "pd_op.yolo_decode");
        EXPECT_TRUE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 2, 3, 4 }, { 24, 8, 1 }));
        EXPECT_TRUE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 2, 3, 1 }, { 12, 4, 2 }));
        EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 2, 3, 4 }, { 24, 8, 2 }));
    }

    // Unregistered op in SupportsStridedWholeOperatorOutput returns false.
    {
        auto op = CreateRegisteredOp(ctx, "pd_op.relu");
        EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*op.op, { 1, 2, 3, 4 }, { 24, 12, 4, 1 }));
    }
}

TEST(TileOpStrategyDispatch, AcceptsSectionStorageCoversAllElevenOpsAndBoundaries) {
    auto *       ctx     = EnsureOperatorDialect();
    const auto   f32_ir  = pir::Float32Type::get(ctx);
    const auto   f32_t   = cinn::common::Float(32);
    const auto   f32_2x4 = MakeDenseType(ctx, f32_ir, { 2, 4 });
    pir::Program program(ctx);
    pir::Block * block = program.block();
    const auto   x0    = block->AddArg(f32_2x4);
    const auto   x1    = block->AddArg(f32_2x4);
    const auto   x2    = block->AddArg(f32_2x4);
    const auto   x3    = block->AddArg(f32_2x4);

    // 1. pd_op.layer_norm: handles BOTH output=true and output=false, including Gap 3 boundaries.
    {
        pir::AttributeMap attrs;
        attrs["axis"] = pir::Int32Attribute::get(ctx, 1);
        auto op       = CreateRegisteredOp(ctx, "pd_op.layer_norm", { x0, x1, x2 }, attrs, { f32_2x4 });
        // output=true, slot=0: uniform suffix step accepted, non-positive suffix step rejected.
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, true, f32_t, { 2, 4 }, { 8, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, true, f32_t, { 2, 4 }, { 16, 2 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 0, true, f32_t, { 2, 4 }, { 16, 0 }));
        // Gap 3: output=true, slot=1 must return false (NOT short-circuited to true!).
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 1, true, f32_t, { 2, 4 }, { 4, 1 }));
        // input slot=0: uniform suffix step accepted, non-positive rejected.
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 4 }, { 8, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 4 }, { 16, 0 }));
        // input slot=1/2 (affine gamma/beta): matching suffix shape + unit step accepted, stride 2 or wrong shape rejected.
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 1, false, f32_t, { 4 }, { 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 1, false, f32_t, { 4 }, { 2 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 2, false, f32_t, { 3 }, { 1 }));
        // input slot=3 with valid axis returns true.
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 3, false, f32_t, { 2, 4 }, { 16, 2 }));

        // Multi-axis suffix (axis=0): uniform step {8, 2} accepted, non-uniform gap {16, 2} rejected on input & output.
        pir::AttributeMap attrs0;
        attrs0["axis"] = pir::Int32Attribute::get(ctx, 0);
        auto op0       = CreateRegisteredOp(ctx, "pd_op.layer_norm", { x0, x1, x2 }, attrs0, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op0.op, 0, true, f32_t, { 2, 4 }, { 8, 2 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op0.op, 0, true, f32_t, { 2, 4 }, { 16, 2 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op0.op, 0, false, f32_t, { 2, 4 }, { 16, 2 }));

        // Gap 3: invalid axis causes LayerNormAxis to throw BEFORE slot>=3 allow -> returns false.
        pir::AttributeMap bad_attrs;
        bad_attrs["axis"] = pir::Int32Attribute::get(ctx, 5);
        auto bad_op       = CreateRegisteredOp(ctx, "pd_op.layer_norm", { x0 }, bad_attrs, { f32_2x4 });
        EXPECT_FALSE(spe::AcceptsSectionStorage(*bad_op.op, 3, false, f32_t, { 2, 4 }, { 4, 1 }));
    }

    // 2. pd_op.attention (3-in vs 4-in) & 3. pd_op.swin_attention.
    {
        auto attn3 = CreateRegisteredOp(ctx, "pd_op.attention", { x0, x1, x2 }, {}, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*attn3.op, 0, false, f32_t, { 2, 3, 4 }, { 24, 8, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*attn3.op, 2, false, f32_t, { 1, 2, 3, 4 }, { 48, 24, 8, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*attn3.op, 1, false, f32_t, { 2, 3, 4 }, { 24, 8, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*attn3.op, 3, false, f32_t, { 2, 4 }, { 16, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*attn3.op, 0, true, f32_t, { 2, 3, 4 }, { 24, 8, 2 }));

        // 4-input masked attention requires rank 4 on Q/K/V slots 0..2.
        auto attn4 = CreateRegisteredOp(ctx, "pd_op.attention", { x0, x1, x2, x3 }, {}, { f32_2x4 });
        EXPECT_FALSE(spe::AcceptsSectionStorage(*attn4.op, 0, false, f32_t, { 2, 3, 4 }, { 24, 8, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*attn4.op, 0, false, f32_t, { 1, 2, 3, 4 }, { 48, 24, 8, 1 }));

        // swin_attention always requires rank 4 even with 3 operands.
        auto swin = CreateRegisteredOp(ctx, "pd_op.swin_attention", { x0, x1, x2 }, {}, { f32_2x4 });
        EXPECT_FALSE(spe::AcceptsSectionStorage(*swin.op, 0, false, f32_t, { 2, 3, 4 }, { 24, 8, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*swin.op, 0, false, f32_t, { 1, 2, 3, 4 }, { 48, 24, 8, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*swin.op, 0, true, f32_t, { 2, 3, 4 }, { 24, 8, 2 }));
    }

    // 4. pd_op.rotary_embedding.
    {
        auto op = CreateRegisteredOp(ctx, "pd_op.rotary_embedding", { x0, x1, x2 }, {}, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 1, 4, 8 }, { 64, 16, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 1, 2, 4, 8 }, { 128, 64, 16, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 4, 8 }, { 8, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 1, false, f32_t, { 1, 4, 4 }, { 32, 8, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 1, false, f32_t, { 1, 2, 4, 4 }, { 32, 16, 4, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 2, false, f32_t, { 1, 4, 4 }, { 32, 8, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 3, false, f32_t, { 4 }, { 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, true, f32_t, { 4, 8 }, { 16, 2 }));
    }

    // 5. pd_op.permute_expand_single_axis.
    {
        auto op = CreateRegisteredOp(ctx, "pd_op.permute_expand_single_axis", { x0 }, {}, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 1, 2, 3, 4 }, { 48, 24, 8, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 1, 2, 3, 4 }, { 48, 24, 8, 2 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 3, 4 }, { 12, 4, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 1, false, f32_t, { 2, 3, 4 }, { 12, 4, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, true, f32_t, { 2, 3, 4 }, { 12, 4, 2 }));
    }

    // 6. pd_op.permute_single_axis (PermuteSingleAxisOp).
    {
        pir::AttributeMap attrs;
        attrs["from"] = pir::Int64Attribute::get(ctx, 1);
        attrs["to"]   = pir::Int64Attribute::get(ctx, 2);
        auto op = CreateRegisteredOp(ctx, paddle::dialect::PermuteSingleAxisOp::name(), { x0 }, attrs, { f32_2x4 });
        // Admissible move [1, 4, 8] from=1 to=2: row axis max(1,2)=2 must have unit stride.
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 1, 4, 8 }, { 64, 16, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 1, 4, 8 }, { 64, 16, 2 }));
        // Non-admissible move [2, 3, 4, 5] from=1 to=2 (trailing product 5 > 1): general positive strides allowed.
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 3, 4, 5 }, { 1000, 200, 40, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 1, false, f32_t, { 1, 4, 8 }, { 64, 16, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, true, f32_t, { 1, 4, 8 }, { 64, 16, 2 }));
    }

    // 7 & 8. pd_op.mean and pd_op.sum.
    for (const std::string & op_name : { "pd_op.mean", "pd_op.sum" }) {
        pir::AttributeMap attrs;
        attrs["axis"] =
            pir::ArrayAttribute::get(ctx, { pir::Int64Attribute::get(ctx, 1), pir::Int64Attribute::get(ctx, 2) });
        auto op = CreateRegisteredOp(ctx, op_name, { x0 }, attrs, { f32_2x4 });
        // Contiguous reduction span axes 1,2: stride[1] == shape[2] * stride[2].
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 3, 4 }, { 100, 8, 2 })) << op_name;
        // Row gap between axis 1 and axis 2 rejected.
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 3, 4 }, { 100, 12, 2 })) << op_name;
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 1, false, f32_t, { 2, 3, 4 }, { 100, 12, 2 })) << op_name;
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, true, f32_t, { 2, 3, 4 }, { 100, 12, 2 })) << op_name;
    }

    // 9 & 10. pd_op.softmax and pd_op.log_softmax.
    for (const std::string & op_name : { "pd_op.softmax", "pd_op.log_softmax" }) {
        // Missing axis attribute defaults to -1 (last axis).
        auto op_def = CreateRegisteredOp(ctx, op_name, { x0 }, {}, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op_def.op, 0, false, f32_t, { 2, 4 }, { 8, 1 })) << op_name;
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op_def.op, 0, false, f32_t, { 2, 4 }, { 8, 2 })) << op_name;
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op_def.op, 0, true, f32_t, { 2, 4 }, { 8, 2 })) << op_name;

        // Explicit Int32Attribute axis=1: suffix [3, 4] must be compact (stride 4, 1); prefix stride arbitrary.
        pir::AttributeMap a32;
        a32["axis"] = pir::Int32Attribute::get(ctx, 1);
        auto op32   = CreateRegisteredOp(ctx, op_name, { x0 }, a32, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op32.op, 0, false, f32_t, { 2, 3, 4 }, { 100, 4, 1 })) << op_name;
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op32.op, 0, false, f32_t, { 2, 3, 4 }, { 100, 8, 1 })) << op_name;

        // Invalid attribute type for axis rejected.
        pir::AttributeMap a_bad;
        a_bad["axis"] = pir::StrAttribute::get(ctx, "last");
        auto op_bad   = CreateRegisteredOp(ctx, op_name, { x0 }, a_bad, { f32_2x4 });
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op_bad.op, 0, false, f32_t, { 2, 4 }, { 4, 1 })) << op_name;
    }

    // 11. pd_op.yolo_decode: rank 3, axis 1 suffix must be compact.
    {
        auto op = CreateRegisteredOp(ctx, "pd_op.yolo_decode", { x0 }, {}, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 3, 4 }, { 64, 4, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 3, 4 }, { 64, 8, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 4 }, { 4, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 1, false, f32_t, { 2, 4 }, { 8, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, true, f32_t, { 2, 4 }, { 8, 2 }));
    }

    // 12 & 13. pd_op.conv2d_im2col_mmt4d_with_binary and pd_op.matmul_mmt4d_constant_with_binary slot 9 (residual).
    {
        auto conv_op =
            CreateRegisteredOp(ctx, paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp::name(), { x0 }, {}, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*conv_op.op, 9, false, f32_t, { 1, 2, 3, 4 }, { 48, 24, 8, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*conv_op.op, 9, false, f32_t, { 1, 2, 3, 4 }, { 48, 24, 8, 2 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*conv_op.op, 9, false, f32_t, { 1, 2, 3, 4 }, { 64, 32, 8, 1 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*conv_op.op, 0, false, f32_t, { 1, 2, 3, 4 }, { 64, 32, 8, 2 }));
        auto mm_op =
            CreateRegisteredOp(ctx, paddle::dialect::MatmulMmt4dConstantWithBinaryOp::name(), { x0 }, {}, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*mm_op.op, 9, false, f32_t, { 2, 3, 4 }, { 48, 8, 1 }));
        EXPECT_FALSE(spe::AcceptsSectionStorage(*mm_op.op, 9, false, f32_t, { 2, 3, 4 }, { 48, 8, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*mm_op.op, 0, false, f32_t, { 2, 3, 4 }, { 48, 8, 2 }));
    }

    // Unregistered op defaults to true regardless of strides/slots.
    {
        auto op = CreateRegisteredOp(ctx, "pd_op.relu", { x0 }, {}, { f32_2x4 });
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, false, f32_t, { 2, 4 }, { 16, 2 }));
        EXPECT_TRUE(spe::AcceptsSectionStorage(*op.op, 0, true, f32_t, { 2, 4 }, { 16, 2 }));
    }
}

}  // namespace spacemit::optimizer_test
