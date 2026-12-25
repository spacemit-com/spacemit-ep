// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <exception>
#include <string>
#include <vector>

#include "core/pointwise_ops.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/common/ddim.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_dialect.h"

namespace spacemit::optimizer_test {
namespace {

using Role = ::paddle::dialect::AxisRole;
using Dims = std::vector<int64_t>;

template <typename Fn> void ExpectThrowsContaining(Fn && fn, const std::string & needle) {
    try {
        fn();
        FAIL() << "Expected exception containing: " << needle;
    } catch (const std::exception & ex) {
        EXPECT_NE(std::string(ex.what()).find(needle), std::string::npos)
            << "Actual error: " << ex.what() << "\nExpected substring: " << needle;
    }
}

struct AxisRoleGraph {
    pir::IrContext * ctx = nullptr;
    pir::Program     program;
    pir::Builder     builder;

    AxisRoleGraph() : ctx(EnsureDialect()), program(ctx), builder(ctx) {
        builder.SetInsertionPointToBlockEnd(program.block());
    }

    static pir::IrContext * EnsureDialect() {
        paddle::dialect::RegisterOperatorDialect();
        auto * ctx = pir::IrContext::Instance();
        ctx->GetOrRegisterDialect<pir::ControlFlowDialect>();
        return ctx;
    }

    pir::Type Float32() const { return pir::Float32Type::get(ctx); }

    pir::Type Int64() const { return pir::Int64Type::get(ctx); }

    pir::DenseTensorType TensorType(const Dims & dims, pir::Type dtype = {}) const {
        if (!dtype) {
            dtype = Float32();
        }
        return pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(dims));
    }

    pir::Value Arg(const Dims & dims, pir::Type dtype = {}) { return program.block()->AddArg(TensorType(dims, dtype)); }

    pir::ArrayAttribute I64Array(const std::vector<int64_t> & values) const {
        std::vector<pir::Attribute> attrs;
        attrs.reserve(values.size());
        for (int64_t v : values) {
            attrs.push_back(pir::Int64Attribute::get(ctx, v));
        }
        return pir::ArrayAttribute::get(ctx, attrs);
    }

    pir::Operation * Op(const std::string &             name,
                        const std::vector<pir::Value> & inputs,
                        const std::vector<Dims> &       output_dims,
                        const pir::AttributeMap &       attrs  = {},
                        const std::vector<pir::Type> &  dtypes = {}) {
        const pir::OpInfo info = ctx->GetRegisteredOpInfo(name);
        EXPECT_TRUE(static_cast<bool>(info)) << "Expected registered PIR op: " << name;
        std::vector<pir::Type> outputs;
        outputs.reserve(output_dims.size());
        for (size_t i = 0; i < output_dims.size(); ++i) {
            const pir::Type dt = i < dtypes.size() && dtypes[i] ? dtypes[i] : Float32();
            outputs.push_back(TensorType(output_dims[i], dt));
        }
        auto * op = pir::Operation::Create(inputs, attrs, outputs, info, 0, {}, /*verify=*/false);
        program.block()->push_back(op);
        return op;
    }

    pir::Value ModuleInitConst(const Dims & dims, pir::Type dtype = {}) {
        auto init = builder.Build<paddle::dialect::ModuleInitOp>(std::vector<pir::Type>{ TensorType(dims, dtype) });
        return init->result(0);
    }

    pir::Value Reshape(pir::Value input, const Dims & out_dims) {
        return Op("pd_op.reshape",
                  {
                      input
        },
                  { out_dims }, { { "shape", I64Array(out_dims) } })
            ->result(0);
    }

    pir::Value ExplicitRoles(const Dims & dims, const std::vector<Role> & roles) {
        auto * op = Op("pd_op.reshape",
                       {
                           Arg(dims)
        },
                       { dims }, { { "shape", I64Array(dims) } });
        ::paddle::dialect::SetReshapeResultRoles(op, roles);
        return op->result(0);
    }

    // Build an unresolved mixed-role reshape: [1, 2, 3, 5] (B, C, S, S) -> out_dims
    // merges channel(2) and spatial(3) on a combined extent (product = 30).
    pir::Operation * UnresolvedMixedFold(const Dims &        out_dims = { 1, 6, 5 },
                                         const std::string & op_name  = "pd_op.reshape") {
        auto              x    = Arg({ 1, 3, 5, 2 });  // default NHWC: [B, S, S, C]
        auto *            perm = Op("pd_op.permute_single_axis",
                                    {
                             x
        },
                                    { { 1, 2, 3, 5 } },
                                    { { "from", pir::Int64Attribute::get(ctx, 3) }, { "to", pir::Int64Attribute::get(ctx, 1) } });
        pir::AttributeMap attrs;
        if (op_name == "pd_op.reshape") {
            attrs["shape"] = I64Array(out_dims);
        }
        return Op(op_name, { perm->result(0) }, { out_dims }, attrs);
    }

    // Build an unresolved mixed-role reshape of arbitrary 4D shape [b, h, w, c] with b*h*w*c == 2*3*5*4 = 120
    // (or custom input [1, s1, s2, c] where channel and spatial fold together).
    pir::Operation * UnresolvedMixedFold4D(const Dims & out_dims = { 1, 6, 2, 5 }) {
        // [1, 3, 10, 2] (B, S, S, C) -> perm(3->1) [1, 2, 3, 10] (B, C, S, S) -> reshape out_dims (product 60).
        auto   x    = Arg({ 1, 3, 10, 2 });
        auto * perm = Op("pd_op.permute_single_axis",
                         {
                             x
        },
                         { { 1, 2, 3, 10 } },
                         { { "from", pir::Int64Attribute::get(ctx, 3) }, { "to", pir::Int64Attribute::get(ctx, 1) } });
        return Op("pd_op.reshape",
                  {
                      perm->result(0)
        },
                  { out_dims }, { { "shape", I64Array(out_dims) } });
    }
};

}  // namespace

TEST(AxisRoleAnalysisTest, AllPointwiseOpsFollowCoreTableRules) {
    const std::vector<Role> kNchw{ Role::kBatch, Role::kChannel, Role::kSpatial, Role::kSpatial };
    const std::vector<Role> kCustom{ Role::kBatch, Role::kSpatial, Role::kChannel };

    size_t preserve_count  = 0;
    size_t broadcast_count = 0;
    size_t special_count   = 0;

    for (const auto & entry : ::spacemit::core::kPointwiseOps) {
        SCOPED_TRACE(std::string(entry.pir_name));
        switch (entry.axis_rule) {
            case ::spacemit::core::AxisRule::kPreserve:
                {
                    ++preserve_count;
                    // Forward propagation inherits non-default roles from producer.
                    {
                        AxisRoleGraph g;
                        const auto    nchw = g.ExplicitRoles({ 2, 4, 3, 5 }, kNchw);
                        auto *        op   = g.Op(std::string(entry.pir_name),
                                                  {
                                             nchw
                        },
                                                  { { 2, 4, 3, 5 } });
                        const auto    map  = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                        EXPECT_EQ(map.at(op), kNchw);
                    }
                    // External constraint transport across every kPreserve op.
                    {
                        AxisRoleGraph g;
                        const auto    x      = g.Arg({ 2, 3, 5 });
                        auto *        chain  = g.Op(std::string(entry.pir_name),
                                                    {
                                                x
                        },
                                                    { { 2, 3, 5 } });
                        auto *        branch = g.Op("pd_op.relu",
                                                    {
                                                 x
                        },
                                                    { { 2, 3, 5 } });
                        const auto    sig    = g.ExplicitRoles({ 2, 3, 5 }, kCustom);
                        g.Op("pd_op.add",
                             {
                                 chain->result(0), sig
                        },
                             { { 2, 3, 5 } });
                        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                        EXPECT_EQ(map.at(chain), kCustom);
                        EXPECT_EQ(map.at(branch), kCustom);
                    }
                    // BackwardAlignedAnyOperand through every kPreserve op resolves an unresolved reshape.
                    {
                        AxisRoleGraph g;
                        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
                        auto *        op    = g.Op(std::string(entry.pir_name),
                                                   {
                                             mixed->result(0)
                        },
                                                   { { 1, 6, 5 } });
                        g.Op("pd_op.attention",
                             {
                                 op->result(0), g.Arg({ 1, 6, 5 }
                                  ), g.Arg({ 1, 6, 5 }
                                  )
                        },
                             { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
                        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                        EXPECT_EQ(map.at(op), kCustom);
                        EXPECT_EQ(map.at(mixed), kCustom);
                    }
                    // ProjectionSameShapeOperand0Axis through every kPreserve op proves LHS rows for constant projection.
                    {
                        AxisRoleGraph g;
                        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
                        auto *        perm  = g.Op("pd_op.permute_single_axis",
                                                   {
                                               mixed->result(0)
                        },
                                                   { { 1, 5, 6 } },
                                                   { { "from", pir::Int64Attribute::get(g.ctx, 2) },
                                                     { "to", pir::Int64Attribute::get(g.ctx, 1) } });
                        auto *        op    = g.Op(std::string(entry.pir_name),
                                                   {
                                             perm->result(0)
                        },
                                                   { { 1, 5, 6 } });
                        auto *        mm    = g.Op("pd_op.matmul_mmt4d_constant",
                                                   {
                                             op->result(0), g.ModuleInitConst({ 1, 1, 32, 8 }
                                              )
                        },
                                                   { { 1, 5, 4 } });
                        const auto    map   = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                        EXPECT_EQ(map.at(mm), kCustom);
                        EXPECT_EQ(map.at(op), kCustom);
                        EXPECT_EQ(map.at(mixed), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial }));
                    }
                    break;
                }
            case ::spacemit::core::AxisRule::kBroadcast:
                {
                    ++broadcast_count;
                    // Forward broadcast right-aligns when LHS is smaller than RHS (proves ForwardBroadcast != ForwardUnary).
                    {
                        AxisRoleGraph g;
                        const auto    lhs =
                            g.ExplicitRoles({ 1, 3, 5 }, { Role::kChannel, Role::kSpatial, Role::kSpatial });
                        const auto rhs = g.ExplicitRoles({ 2, 4, 3, 5 }, kNchw);
                        auto *     op  = g.Op(std::string(entry.pir_name),
                                              {
                                             lhs, rhs
                        },
                                              { { 2, 4, 3, 5 } });
                        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                        EXPECT_EQ(map.at(op), kNchw);
                    }
                    // Equal-shape binary join seeds external input constraints.
                    {
                        AxisRoleGraph g;
                        const auto    x      = g.Arg({ 2, 3, 5 });
                        auto *        branch = g.Op("pd_op.relu",
                                                    {
                                                 x
                        },
                                                    { { 2, 3, 5 } });
                        const auto    sig    = g.ExplicitRoles({ 2, 3, 5 }, kCustom);
                        g.Op(std::string(entry.pir_name),
                             {
                                 x, sig
                        },
                             { { 2, 3, 5 } });
                        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                        EXPECT_EQ(map.at(branch), kCustom);
                    }
                    // BackwardAlignedAnyOperand through every kBroadcast op (on operand 1 as well as operand 0).
                    {
                        AxisRoleGraph g;
                        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
                        const auto    lhs   = g.ExplicitRoles({ 1, 6, 5 }, kCustom);
                        auto *        op    = g.Op(std::string(entry.pir_name),
                                                   {
                                             lhs, mixed->result(0)
                        },
                                                   { { 1, 6, 5 } });
                        g.Op("pd_op.attention",
                             {
                                 op->result(0), g.Arg({ 1, 6, 5 }
                                  ), g.Arg({ 1, 6, 5 }
                                  )
                        },
                             { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
                        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                        EXPECT_EQ(map.at(op), kCustom);
                        EXPECT_EQ(map.at(mixed), kCustom);
                    }
                    break;
                }
            case ::spacemit::core::AxisRule::kSpecial:
                {
                    ++special_count;
                    AxisRoleGraph g;
                    const auto    x = g.Arg({ 2, 3, 5 });
                    g.Op(std::string(entry.pir_name),
                         {
                             x
                    },
                         { { 2, 3, 5 } });
                    ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                                           "has no axis-role resolution");
                    break;
                }
        }
    }

    EXPECT_EQ(preserve_count, 31U);
    EXPECT_EQ(broadcast_count, 17U);
    EXPECT_EQ(special_count, 12U);
}

TEST(AxisRoleAnalysisTest, BroadcastHandlesSingletonsInitializersAndConflicts) {
    // Both size-1 with matching role preserve role; differing size-1 roles collapse to kSingleton.
    {
        AxisRoleGraph g;
        const auto    lhs = g.ExplicitRoles({ 1, 1, 3 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        const auto    rhs = g.ExplicitRoles({ 1, 1, 3 }, { Role::kBatch, Role::kChannel, Role::kChannel });
        auto *        add = g.Op("pd_op.add",
                                 {
                              lhs, rhs
        },
                                 { { 1, 1, 3 } });
        const auto    map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(add), (std::vector<Role>{ Role::kBatch, Role::kSingleton, Role::kChannel }));
    }

    // Initializer rank default defers to activation on aligned non-singleton axes.
    {
        AxisRoleGraph g;
        const auto    data = g.ExplicitRoles({ 2, 4, 8 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        const auto    init = g.ModuleInitConst({ 4, 8 });  // default [C, C], must not conflict with [S, C]
        auto *        mul  = g.Op("pd_op.multiply",
                                  {
                              data, init
        },
                                  { { 2, 4, 8 } });
        const auto    map  = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(mul), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
    }

    // Non-singleton role mismatch between two activations throws.
    {
        AxisRoleGraph g;
        const auto    lhs = g.ExplicitRoles({ 2, 4, 8 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        const auto    rhs = g.ExplicitRoles({ 2, 4, 8 }, { Role::kBatch, Role::kChannel, Role::kSpatial });
        g.Op("pd_op.add",
             {
                 lhs, rhs
        },
             { { 2, 4, 8 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "mixes axis roles");
    }
}

TEST(AxisRoleAnalysisTest, SkippedOpsExcludedAndFullPreSeeded) {
    // Null program throws immediately.
    ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(nullptr); }, "non-null program");

    AxisRoleGraph g;
    const auto    x      = g.Arg({ 1, 4, 4, 8 });
    const auto    init_v = g.ModuleInitConst({ 1, 4, 4, 8 });
    const auto *  init   = init_v.defining_op();

    std::vector<const pir::Operation *> skipped;
    skipped.push_back(init);
    skipped.push_back(g.builder.Build<paddle::dialect::ParallelDispatchOp>(1U).operation());
    for (const char * name :
         { "pd_op.conv2d_mmt4d_pack_weight", "pd_op.conv2d_transpose_mmt4d_pack_weight",
           "pd_op.conv1d_transpose_mmt4d_pack_weight", "pd_op.conv3d_transpose_mmt4d_pack_weight",
           "pd_op.conv1d_direct_pack_weight", "pd_op.conv2d_direct_pack_weight", "pd_op.conv2d_dw_pack_weight",
           "pd_op.conv2d_gdw_pack_weight", "pd_op.matmul_mmt4d_pack_weight", "pd_op.assign_value" }) {
        skipped.push_back(g.Op(name,
                               {
        },
                               { { 1, 8 } }));
    }
    auto * assign_op       = const_cast<pir::Operation *>(skipped.back());
    // Consuming a skipped non-module_init op (pd_op.assign_value) in a NON-signature op (pd_op.layer_norm)
    // genuinely exercises OperandsReady skipping skipped producers.
    auto * ln_with_skipped = g.Op("pd_op.layer_norm",
                                  {
                                      x, assign_op->result(0), assign_op->result(0)
    },
                                  { { 1, 4, 4, 8 } }, { { "axis", pir::Int64Attribute::get(g.ctx, -1) } });

    auto *     scalar_full = g.Op("pd_op.full", {}, { {} });
    auto *     unit_full   = g.Op("pd_op.full",
                                  {
    },
                                  { { 1, 1, 1, 1 } });
    const auto x_b2        = g.Arg({ 2, 4, 4, 8 });
    auto *     add_scalar  = g.Op("pd_op.add",
                                  {
                                 x, scalar_full->result(0)
    },
                                  { { 1, 4, 4, 8 } });
    auto *     add_unit_b1 = g.Op("pd_op.add",
                                  {
                                  x, unit_full->result(0)
    },
                                  { { 1, 4, 4, 8 } });
    auto *     add_unit_b2 = g.Op("pd_op.add",
                                  {
                                  x_b2, unit_full->result(0)
    },
                                  { { 2, 4, 4, 8 } });
    auto *     conv        = g.Op("pd_op.conv2d_direct",
                                  {
                           x, skipped[2]->result(0)
    },
                                  { { 1, 4, 4, 8 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") } });
    // Include cf.yield terminator so all 13/13 entries of SkippedOpsRegistry() are exercised.
    skipped.push_back(g.Op("cf.yield", { conv->result(0) }, {}));
    EXPECT_EQ(skipped.size(), 13U);

    const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
    for (const auto * op : skipped) {
        EXPECT_EQ(map.count(op), 0U) << op->name();
    }
    EXPECT_EQ(map.at(scalar_full), (std::vector<Role>{}));
    EXPECT_EQ(map.at(unit_full),
              (std::vector<Role>{ Role::kSingleton, Role::kSingleton, Role::kSingleton, Role::kSingleton }));
    const std::vector<Role> kNhwc{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel };
    EXPECT_EQ(map.at(ln_with_skipped), kNhwc);
    EXPECT_EQ(map.at(add_scalar), kNhwc);
    // Size-1 batch vs size-1 kSingleton collapses axis 0 to kSingleton; batch=2 preserves kBatch.
    EXPECT_EQ(map.at(add_unit_b1),
              (std::vector<Role>{ Role::kSingleton, Role::kSpatial, Role::kSpatial, Role::kChannel }));
    EXPECT_EQ(map.at(add_unit_b2), kNhwc);
    EXPECT_EQ(map.at(conv), kNhwc);
}

TEST(AxisRoleAnalysisTest, FullDoesNotSeedExternalConstraintsOnSizeOneJoin) {
    AxisRoleGraph g;
    const auto    x      = g.Arg({ 1, 1, 1, 1 });
    auto *        full   = g.Op("pd_op.full",
                                {
    },
                                { { 1, 1, 1, 1 } });
    auto *        branch = g.Op("pd_op.relu",
                                {
                             x
    },
                                { { 1, 1, 1, 1 } });
    auto *        add    = g.Op("pd_op.add",
                                {
                          x, full->result(0)
    },
                                { { 1, 1, 1, 1 } });

    const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
    // x retains rank-4 default [B, S, S, C], NOT constrained to all-kSingleton by full.
    EXPECT_EQ(map.at(branch), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel }));
    EXPECT_EQ(map.at(add),
              (std::vector<Role>{ Role::kSingleton, Role::kSingleton, Role::kSingleton, Role::kSingleton }));
}

TEST(AxisRoleAnalysisTest, SignatureLayoutAndBoundaryOpsDispatch) {
    const std::vector<Role> kNchw{ Role::kBatch, Role::kChannel, Role::kSpatial, Role::kSpatial };
    const std::vector<Role> kNhwc{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel };

    // Default data_format: grid_sample and depth_to_space default to NCHW; resize2d defaults to NHWC.
    {
        AxisRoleGraph g;
        const auto    x      = g.Arg({ 1, 4, 8, 8 });
        auto *        gs     = g.Op("pd_op.grid_sample",
                                    {
                             x
        },
                                    { { 1, 4, 8, 8 } });
        auto *        d2s    = g.Op("pd_op.depth_to_space",
                                    {
                              x
        },
                                    { { 1, 4, 8, 8 } });
        auto *        r2d    = g.Op("pd_op.resize2d",
                                    {
                              x
        },
                                    { { 1, 4, 8, 8 } });
        auto *        gs_nh  = g.Op("pd_op.grid_sample",
                                    {
                                x
        },
                                    { { 1, 4, 8, 8 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") } });
        auto *        d2s_nh = g.Op("pd_op.depth_to_space",
                                    {
                                 x
        },
                                    { { 1, 4, 8, 8 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") } });
        auto *        r2d_nc = g.Op("pd_op.resize2d",
                                    {
                                 x
        },
                                    { { 1, 4, 8, 8 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NCHW") } });
        auto *        r1d    = g.Op("pd_op.resize1d",
                                    {
                              g.Arg({ 1, 8, 4 }
                              )
        },
                                    { { 1, 16, 4 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NWC") } });
        auto *        r3d    = g.Op("pd_op.resize3d",
                                    {
                              g.Arg({ 1, 4, 4, 4 }
                              )
        },
                                    { { 1, 2, 4, 4, 8 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NDHWC") } });
        auto *        yolo   = g.Op("pd_op.yolo_decode",
                                    {
                               g.Arg({ 1, 8, 4 }
                               )
        },
                                    { { 1, 4, 8 } });
        auto *        pexp   = g.Op("pd_op.permute_expand_single_axis",
                                    {
                               x
        },
                                    { { 1, 8, 8, 4 } });

        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(gs), kNchw);
        EXPECT_EQ(map.at(d2s), kNchw);
        EXPECT_EQ(map.at(r2d), kNhwc);
        EXPECT_EQ(map.at(gs_nh), kNhwc);
        EXPECT_EQ(map.at(d2s_nh), kNhwc);
        EXPECT_EQ(map.at(r2d_nc), kNchw);
        EXPECT_EQ(map.at(r1d), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(r3d),
                  (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(yolo), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial }));
        EXPECT_EQ(map.at(pexp), kNhwc);
    }

    // Discriminate SignatureKind::kAlways + BackwardAlignedOperand0 on all 6 layout/boundary ops:
    // consuming an unresolved mixed reshape on operand 0 resolves both the op and operand 0; operand 1 does NOT.
    for (const char * op4d :
         { "pd_op.grid_sample", "pd_op.depth_to_space", "pd_op.resize2d", "pd_op.permute_expand_single_axis" }) {
        SCOPED_TRACE(op4d);
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold4D({ 1, 6, 2, 5 });
        auto *        op    = g.Op(op4d,
                                   {
                             mixed->result(0)
        },
                                   { { 1, 6, 2, 5 } });
        const auto    map   = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        const auto    expected =
            (std::string(op4d) == "pd_op.grid_sample" || std::string(op4d) == "pd_op.depth_to_space") ? kNchw : kNhwc;
        EXPECT_EQ(map.at(op), expected);
        EXPECT_EQ(map.at(mixed), expected);
    }
    {
        // grid_sample operand 1 (grid) must NOT receive backward roles.
        AxisRoleGraph g;
        auto *        mixed_grid = g.UnresolvedMixedFold4D({ 1, 6, 2, 5 });
        g.Op("pd_op.grid_sample",
             {
                 g.Arg({ 1, 6, 2, 5 }
                 ), mixed_grid->result(0)
        },
             { { 1, 6, 2, 5 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }
    {
        // resize1d (rank 3 NWC) and resize3d (rank 5 NDHWC) resolve an unresolved mixed operand 0 backward.
        AxisRoleGraph g;
        auto *        mixed3 = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        r1d    = g.Op("pd_op.resize1d",
                                    {
                              mixed3->result(0)
        },
                                    { { 1, 6, 5 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NWC") } });
        auto *        mixed5 = g.UnresolvedMixedFold4D({ 1, 6, 2, 1, 5 });
        auto *        r3d    = g.Op("pd_op.resize3d",
                                    {
                              mixed5->result(0)
        },
                                    { { 1, 6, 2, 1, 5 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NDHWC") } });
        const auto    map    = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(mixed3), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(r1d), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(mixed5),
                  (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(r3d),
                  (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kSpatial, Role::kChannel }));
    }

    // Unsupported layout and wrong rank on RankFourLayoutRoles throw.
    {
        AxisRoleGraph g;
        g.Op("pd_op.resize2d",
             {
                 g.Arg({ 1, 4, 8, 8 }
                 )
        },
             { { 1, 4, 8, 8 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NWC") } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "unsupported layout");
    }
    {
        AxisRoleGraph g;
        g.Op("pd_op.grid_sample",
             {
                 g.Arg({ 1, 4, 8 }
                 )
        },
             { { 1, 4, 8 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "requires rank-four layout roles");
    }

    // resize1d and resize3d with missing/wrong data_format return nullopt from forward: fail unresolved standalone,
    // and are skipped cleanly inside ConstrainExternalInputs when resolved backward by a consumer.
    for (const char * op_name : { "pd_op.resize1d", "pd_op.resize3d" }) {
        SCOPED_TRACE(op_name);
        AxisRoleGraph g;
        g.Op(op_name,
             {
                 g.Arg({ 1, 8, 4 }
                 )
        },
             { { 1, 16, 4 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NCHW") } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "has no axis-role resolution");
    }
    {
        AxisRoleGraph g;
        const auto    x   = g.Arg({ 1, 8, 4 });
        const auto    sig = g.ExplicitRoles({ 1, 8, 4 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        g.Op("pd_op.add",
             {
                 x, sig
        },
             { { 1, 8, 4 } });  // constrain x to [B, S, C]
        auto * r1d = g.Op("pd_op.resize1d",
                          {
                              x
        },
                          { { 1, 8, 4 } });  // missing data_format -> forward nullopt
        // Equal-shape binary join triggers ConstrainExternalInputs on r1d (which is IsSignatureOp==true).
        // r1d returns nullopt so ConstrainExternalInputs must skip it without throwing, and attention resolves
        // r1d backward (passing the `!forward` consistency check) before sweep 2 resolves add.
        auto * add = g.Op("pd_op.add",
                          {
                              x, r1d->result(0)
        },
                          { { 1, 8, 4 } });
        g.Op("pd_op.attention",
             {
                 r1d->result(0), g.Arg({ 1, 8, 4 }
                  ), g.Arg({ 1, 8, 4 }
                  )
        },
             { { 1, 8, 4 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(add), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(r1d), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
    }

    // yolo_decode backward propagation on aligned vs unaligned operand 0.
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        yolo  = g.Op("pd_op.yolo_decode",
                                   {
                               mixed->result(0)
        },
                                   { { 1, 6, 5 } });
        const auto    map   = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(yolo), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial }));
        EXPECT_EQ(map.at(mixed), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial }));
    }
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        g.Op("pd_op.yolo_decode",
             {
                 mixed->result(0)
        },
             { { 1, 4, 5 } });  // unaligned dim 6 != 4
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }
}

TEST(AxisRoleAnalysisTest, AttentionSwinAttentionAndRotaryEmbeddingDistinctions) {
    // Attention backward propagation: operand 0 gets aligned output roles.
    {
        AxisRoleGraph g;
        auto *        q_mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        const auto    k       = g.Arg({ 1, 6, 5 });
        const auto    v       = g.Arg({ 1, 6, 5 });
        auto *        attn    = g.Op("pd_op.attention",
                                     {
                               q_mixed->result(0), k, v
        },
                                     { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        const auto    map     = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(attn), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(q_mixed), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
    }

    // Operand 1 (K) and operand 2 (V) do NOT receive backward roles from attention.
    for (int slot : { 1, 2 }) {
        SCOPED_TRACE(slot);
        AxisRoleGraph           g;
        auto *                  mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        const auto              other = g.Arg({ 1, 6, 5 });
        std::vector<pir::Value> inputs{ other, other, other };
        inputs[slot] = mixed->result(0);
        g.Op("pd_op.attention", inputs,
             {
                 { 1, 6, 5 }
        },
             { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }

    // Masked pd_op.attention (operand 3) validates via ValidateAttention and resolves non-1 batch/head dims to kBatch.
    {
        AxisRoleGraph g;
        const auto    q    = g.Arg({ 2, 2, 6, 4 });
        const auto    k    = g.Arg({ 2, 2, 6, 4 });
        const auto    v    = g.Arg({ 2, 2, 6, 4 });
        // Unresolved mixed mask: [2, 2, 3, 2] ([B, S, S, C]) -> [2, 2, 1, 6] folds axis 2 (S) and axis 3 (C)
        // into output axis 3 (size 6), forcing forward deferral so BackwardAttention(operand 3) must name it.
        const auto    m_in = g.Arg({ 2, 2, 3, 2 });
        auto *        mask = g.Op("pd_op.reshape",
                                  {
                               m_in
        },
                                  { { 2, 2, 1, 6 } }, { { "shape", g.I64Array({ 2, 2, 1, 6 }) } });
        auto *        attn = g.Op("pd_op.attention",
                                  {
                               q, k, v, mask->result(0)
        },
                                  { { 2, 2, 6, 4 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 2) } });
        const auto    map  = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(attn), (std::vector<Role>{ Role::kBatch, Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(mask), (std::vector<Role>{ Role::kBatch, Role::kBatch, Role::kSingleton, Role::kSpatial }));
    }

    // Masked attention error paths: wrong operand count proves ValidateAttention vs ValidateSwinAttention binding,
    // and schema-mismatched output shape triggers the explicit schema check.
    {
        AxisRoleGraph g;
        const auto    q    = g.Arg({ 1, 2, 6, 4 });
        auto *        mask = g.UnresolvedMixedFold4D({ 1, 1, 1, 60 });  // 5 operands on pd_op.attention is invalid
        g.Op("pd_op.attention",
             {
                 q, q, q, g.Arg({ 1, 1, 6, 6 }
                    ), mask->result(0)
        },
             { { 1, 2, 6, 4 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 2) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "pd_op.attention: requires Q/K/V and an optional attention_mask");
    }
    {
        AxisRoleGraph g;
        const auto    q    = g.Arg({ 1, 2, 6, 4 });
        const auto    m_in = g.Arg({ 1, 3, 6, 2 });
        auto *        mp =
            g.Op("pd_op.permute_single_axis",
                 {
                     m_in
        },
                 { { 1, 2, 3, 6 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 3) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
        auto * mask = g.Op("pd_op.reshape",
                           {
                               mp->result(0)
        },
                           { { 1, 1, 6, 6 } }, { { "shape", g.I64Array({ 1, 1, 6, 6 }) } });
        // Declared output [1, 2, 6, 8] disagrees with Q/K/V [1, 2, 6, 4].
        g.Op("pd_op.attention",
             {
                 q, q, q, mask->result(0)
        },
             { { 1, 2, 6, 8 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 2) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "masked attention result shape disagrees with its schema");
    }
    {
        // swin_attention with only 4 operands fails ValidateSwinAttention.
        AxisRoleGraph g;
        const auto    q    = g.Arg({ 1, 2, 6, 4 });
        auto *        mask = g.UnresolvedMixedFold4D({ 1, 1, 6, 10 });
        g.Op("pd_op.swin_attention",
             {
                 q, q, q, mask->result(0)
        },
             { { 1, 2, 6, 4 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 2) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "pd_op.swin_attention: requires Q/K/V, attention_mask and shift_mask");
    }

    // Masked swin_attention (operands 3 & 4) propagates score roles backward.
    {
        AxisRoleGraph g;
        const auto    q    = g.Arg({ 1, 2, 6, 4 });
        const auto    k    = g.Arg({ 1, 2, 6, 4 });
        const auto    v    = g.Arg({ 1, 2, 6, 4 });
        // Mixed reshape producing mask of shape [1, 1, 6, 6] from [1, 2, 3, 6] (C=2, S=3 folded into S=6).
        const auto    m_in = g.Arg({ 1, 3, 6, 2 });
        auto *        m_perm =
            g.Op("pd_op.permute_single_axis",
                 {
                     m_in
        },
                 { { 1, 2, 3, 6 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 3) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
        auto *     mask1 = g.Op("pd_op.reshape",
                                {
                                m_perm->result(0)
        },
                                { { 1, 1, 6, 6 } }, { { "shape", g.I64Array({ 1, 1, 6, 6 }) } });
        auto *     mask2 = g.Op("pd_op.reshape",
                                {
                                m_perm->result(0)
        },
                                { { 1, 6, 6 } }, { { "shape", g.I64Array({ 1, 6, 6 }) } });
        auto *     swin  = g.Op("pd_op.swin_attention",
                                {
                               q, k, v, mask1->result(0), mask2->result(0)
        },
                                { { 1, 2, 6, 4 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 2) } });
        const auto map   = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(swin), (std::vector<Role>{ Role::kBatch, Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(mask1),
                  (std::vector<Role>{ Role::kSingleton, Role::kSingleton, Role::kSpatial, Role::kSpatial }));
        EXPECT_EQ(map.at(mask2), (std::vector<Role>{ Role::kSingleton, Role::kSpatial, Role::kSpatial }));
    }

    // rotary_embedding is NOT a signature op and does NOT propagate backward.
    {
        AxisRoleGraph g;
        const auto    x      = g.Arg({ 1, 6, 5 });
        auto *        branch = g.Op("pd_op.relu",
                                    {
                                 x
        },
                                    { { 1, 6, 5 } });
        auto *        rot    = g.Op("pd_op.rotary_embedding",
                                    {
                              g.Arg({ 1, 6, 5 }
                              )
        },
                                    { { 1, 6, 5 } });
        // Because rotary_embedding is not a signature op, ConstrainExternalInputs must NOT constrain x to [B,S,C].
        // x keeps default [B, S, S], so add(x, rot) must detect mismatch on axis 2 (S vs C).
        g.Op("pd_op.add",
             {
                 x, rot->result(0)
        },
             { { 1, 6, 5 } });
        (void) branch;
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "mixes axis roles");
    }
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        g.Op("pd_op.rotary_embedding",
             {
                 mixed->result(0)
        },
             { { 1, 6, 5 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }
    {
        AxisRoleGraph g;
        auto *        rot3 = g.Op("pd_op.rotary_embedding",
                                  {
                               g.Arg({ 1, 6, 5 }
                               )
        },
                                  { { 1, 6, 5 } });
        auto *        rot4 = g.Op("pd_op.rotary_embedding",
                                  {
                               g.Arg({ 1, 2, 6, 5 }
                               )
        },
                                  { { 1, 2, 6, 5 } });
        const auto    map  = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(rot3), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(rot4), (std::vector<Role>{ Role::kBatch, Role::kBatch, Role::kSpatial, Role::kChannel }));
    }
}

TEST(AxisRoleAnalysisTest, AxisRoleInterfaceFallbackAndEmptySignature) {
    // Standard AxisRoleInterface ops (Conv2dDirect, PoolNdGlobalAvg) fall through cleanly.
    {
        AxisRoleGraph g;
        const auto    x     = g.Arg({ 1, 4, 8, 8 });
        auto *        conv  = g.Op("pd_op.conv2d_direct",
                                   {
                               x, g.ModuleInitConst({ 4, 4, 3, 3 }
                                )
        },
                                   { { 1, 4, 8, 8 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NCHW") } });
        auto *        gpool = g.Op(paddle::dialect::PoolNdGlobalAvgOp::name(),
                                   {
                                x
        },
                                   { { 1, 1, 1, 8 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") } });
        const auto    map   = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(conv), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial, Role::kSpatial }));
        EXPECT_EQ(map.at(gpool), (std::vector<Role>{ Role::kBatch, Role::kReduce, Role::kReduce, Role::kChannel }));
    }

    // PoolNdGlobalAvg returns empty signature on rank < 3 -> unresolved error.
    {
        AxisRoleGraph g;
        g.Op(paddle::dialect::PoolNdGlobalAvgOp::name(),
             {
                 g.Arg({ 4, 8 }
                 )
        },
             { { 4, 8 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "has no axis-role resolution");
    }

    // AxisRoleInterface fallback propagates backward ONLY on operand 0 (activation), NOT operand 1 (weight).
    {
        AxisRoleGraph g;
        auto *        mixed_weight = g.UnresolvedMixedFold4D({ 1, 6, 2, 5 });
        g.Op("pd_op.conv2d_direct",
             {
                 g.Arg({ 1, 6, 2, 5 }
                 ), mixed_weight->result(0)
        },
             { { 1, 6, 2, 5 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }
}

TEST(AxisRoleAnalysisTest, PermuteSingleAxisOverridesInterfaceForwardBackwardAndProjection) {
    // Forward uses operand roles (moving axis 1 -> 2 on NHWC [B,S,S,C] yields [B,S,S,C], NOT AxisRoleInterface's
    // static heuristic which would mark axis `to=2` as kChannel).
    {
        AxisRoleGraph g;
        const auto    x = g.Arg({ 2, 3, 4, 5 });  // [B, S, S, C]
        auto *        perm =
            g.Op("pd_op.permute_single_axis",
                 {
                     x
        },
                 { { 2, 4, 3, 5 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 1) }, { "to", pir::Int64Attribute::get(g.ctx, 2) } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(perm), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel }));
    }

    // permute_single_axis is NOT a signature op, so it does not seed ConstrainExternalInputs.
    {
        AxisRoleGraph g;
        const auto    x = g.Arg({ 2, 3, 4, 5 });  // [B, S, S, C]
        auto *        perm =
            g.Op("pd_op.permute_single_axis",
                 {
                     g.Arg({ 2, 5, 3, 4 }
                     )
        },
                 { { 2, 3, 4, 5 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 1) }, { "to", pir::Int64Attribute::get(g.ctx, 3) } });
        // perm's input is [B, S, S, C], moving 1->3 yields [B, S, C, S]. Because perm is not a signature op,
        // x keeps [B, S, S, C] and add detects mismatch.
        g.Op("pd_op.add",
             {
                 x, perm->result(0)
        },
             { { 2, 3, 4, 5 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "mixes axis roles");
    }

    // Backward inverse move resolves an unresolved reshape behind permute_single_axis (including negative attrs).
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        perm =
            g.Op("pd_op.permute_single_axis",
                 {
                     mixed->result(0)
        },
                 { { 1, 5, 6 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, -1) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
        g.Op("pd_op.attention",
             {
                 perm->result(0), g.Arg({ 1, 5, 6 }
                  ), g.Arg({ 1, 5, 6 }
                  )
        },
             { { 1, 5, 6 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(perm), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(mixed), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial }));
    }

    // Out-of-range from/to: throws in ProjectionAxisRole, returns nullopt in BackwardRoles (leaving producer
    // unresolved with its forward defer reason rather than throwing OOB during backward).
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        perm =
            g.Op("pd_op.permute_single_axis",
                 {
                     mixed->result(0)
        },
                 { { 1, 5, 6 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 5) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
        g.Op("pd_op.matmul_mmt4d_constant",
             {
                 perm->result(0), g.ModuleInitConst({ 1, 1, 32, 8 }
                  )
        },
             { { 1, 5, 4 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "permute_single_axis from/to is out of range");
    }
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        perm =
            g.Op("pd_op.permute_single_axis",
                 {
                     mixed->result(0)
        },
                 { { 1, 5, 6 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 5) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
        g.Op("pd_op.attention",
             {
                 perm->result(0), g.Arg({ 1, 5, 6 }
                  ), g.Arg({ 1, 5, 6 }
                  )
        },
             { { 1, 5, 6 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        // Forward sweep skips perm (operand mixed is unresolved), backward resolves perm from attention, then backward
        // from perm to mixed returns nullopt on OOB `from=5`, so mixed stays unresolved with its fold defer reason.
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }
}

TEST(AxisRoleAnalysisTest, ConstantProjectionReadsPreservedRowsThroughUnresolvedLayerNorm) {
    for (const std::string kind : { "projection", "unanchored", "mixed_row" }) {
        SCOPED_TRACE(kind);
        AxisRoleGraph g;
        auto *        view    = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto          feature = view->result(0);
        Dims          dims{ 1, 6, 5 };
        if (kind != "mixed_row") {
            dims = { 1, 5, 6 };
            feature =
                g.Op("pd_op.permute_single_axis",
                     {
                         view->result(0)
            },
                     { dims },
                     { { "from", pir::Int64Attribute::get(g.ctx, 2) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } })
                    ->result(0);
        }
        auto * norm = g.Op("pd_op.layer_norm",
                           {
                               feature, g.Arg({ dims.back() }
                                ), g.Arg({ dims.back() }
                                )
        },
                           { dims }, { { "axis", pir::Int64Attribute::get(g.ctx, -1) } });
        if (kind != "unanchored") {
            auto output   = dims;
            output.back() = 4;
            g.Op("pd_op.matmul_mmt4d_constant", { norm->result(0), g.Arg({ 1, 1, 32, 8 }) }, { output });
        }
        if (kind == "projection") {
            const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
            EXPECT_EQ(roles.at(norm)[1], Role::kSpatial);
            EXPECT_EQ(roles.at(norm).back(), Role::kChannel);
            EXPECT_EQ(roles.at(view)[1], Role::kChannel);
        } else {
            ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                                   "reshape folds axes of mixed roles");
        }
    }

    // Contrast: softmax, log_softmax, split, slice, and concat have projection_axis == nullptr and must NOT
    // transport LHS row coordinates across an unresolved producer into matmul_mmt4d_constant.
    for (const char * non_proj :
         { "pd_op.softmax", "pd_op.log_softmax", "pd_op.split", "pd_op.slice", "pd_op.concat" }) {
        SCOPED_TRACE(non_proj);
        AxisRoleGraph g;
        auto *        view = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        perm =
            g.Op("pd_op.permute_single_axis",
                 {
                     view->result(0)
        },
                 { { 1, 5, 6 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 2) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
        pir::Operation * mid = nullptr;
        if (std::string(non_proj) == "pd_op.softmax" || std::string(non_proj) == "pd_op.log_softmax") {
            mid = g.Op(non_proj,
                       {
                           perm->result(0)
            },
                       { { 1, 5, 6 } }, { { "axis", pir::Int64Attribute::get(g.ctx, -1) } });
        } else if (std::string(non_proj) == "pd_op.split") {
            mid = g.Op(non_proj,
                       {
                           perm->result(0)
            },
                       { { 1, 5, 6 }, { 1, 5, 6 } });
        } else {
            mid = g.Op(non_proj,
                       {
                           perm->result(0)
            },
                       { { 1, 5, 6 } });
        }
        g.Op("pd_op.matmul_mmt4d_constant",
             {
                 mid->result(0), g.ModuleInitConst({ 1, 1, 32, 8 }
                  )
        },
             { { 1, 5, 4 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }
}

TEST(AxisRoleAnalysisTest, MatmulDualPersonalityConstantVsRuntime) {
    // matmul_mmt4d_constant overrides AxisRoleInterface: preserves proven non-default row roles [B, C, S, K] -> [B, C, S, C].
    {
        AxisRoleGraph g;
        const auto    lhs =
            g.ExplicitRoles({ 1, 4, 6, 8 }, { Role::kBatch, Role::kChannel, Role::kSpatial, Role::kSpatial });
        auto *     mm  = g.Op("pd_op.matmul_mmt4d_constant",
                              {
                             lhs, g.ModuleInitConst({ 1, 1, 32, 8 }
                              )
        },
                              { { 1, 4, 6, 16 } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(mm), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial, Role::kChannel }));
    }

    // pd_op.matmul with module_init rhs acts as constant projection (signature + backward K=kChannel on operand 0).
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        perm =
            g.Op("pd_op.permute_single_axis",
                 {
                     mixed->result(0)
        },
                 { { 1, 5, 6 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 2) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
        auto *     mm  = g.Op("pd_op.matmul",
                              {
                             perm->result(0), g.ModuleInitConst({ 6, 4 }
                              )
        },
                              { { 1, 5, 4 } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(mm), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(perm), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(mixed), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial }));
    }

    // pd_op.matmul with non-module_init rhs and pd_op.matmul_mmt4d are runtime matmuls:
    // inherit M/N free axes honoring transA/transB, broadcast batch axes as kBatch, and do NOT propagate backward.
    for (const char * op_name : { "pd_op.matmul", "pd_op.matmul_mmt4d" }) {
        SCOPED_TRACE(op_name);
        {
            AxisRoleGraph g;
            const auto    lhs =
                g.ExplicitRoles({ 2, 1, 7, 3 }, { Role::kBatch, Role::kSingleton, Role::kChannel, Role::kSpatial });
            const auto rhs = g.ExplicitRoles({ 4, 11, 7 }, { Role::kSpatial, Role::kChannel, Role::kBatch });
            auto *     mm  = g.Op(op_name,
                                  {
                                 lhs, rhs
            },
                                  { { 2, 4, 3, 11 } },
                                  { { "transA", pir::BoolAttribute::get(g.ctx, true) },
                                    { "transB", pir::BoolAttribute::get(g.ctx, true) } });
            const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
            EXPECT_EQ(map.at(mm), (std::vector<Role>{ Role::kBatch, Role::kBatch, Role::kSpatial, Role::kChannel }));
        }
        {
            AxisRoleGraph g;
            auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
            g.Op(op_name,
                 {
                     mixed->result(0), g.Arg({ 1, 5, 4 }
                      )
            },
                 { { 1, 6, 4 } });
            ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                                   "reshape folds axes of mixed roles");
        }
    }

    // pd_op.matmul_mmt4d stays runtime even when rhs comes from pd_op.module_init (IsConstantMatmul == false).
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        perm =
            g.Op("pd_op.permute_single_axis",
                 {
                     mixed->result(0)
        },
                 { { 1, 5, 6 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 2) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
        g.Op("pd_op.matmul_mmt4d",
             {
                 perm->result(0), g.ModuleInitConst({ 1, 6, 4 }
                  )
        },
             { { 1, 5, 4 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }

    // Constant matmul as signature producer in ConstrainExternalInputs (both external Arg LHS -> MatmulSignatureRoles
    // and partial unresolved LHS rows where only the known output channel axis N constrains the external join).
    for (bool specialized : { false, true }) {
        SCOPED_TRACE(specialized);
        AxisRoleGraph           g;
        const auto              lhs    = g.Arg({ 2, 3, 5 });
        const auto              x      = g.Arg({ 2, 3, 7 });
        auto *                  branch = g.Op("pd_op.relu",
                                              {
                                 x
        },
                                              { { 2, 3, 7 } });
        auto *                  proj   = specialized ? g.Op("pd_op.matmul_mmt4d_constant",
                                                            {
                                             lhs, g.ModuleInitConst({ 1, 1, 32, 8 }
                                              )
        },
                                                            { { 2, 3, 7 } }) :
                                                       g.Op("pd_op.matmul", { lhs, g.ModuleInitConst({ 5, 7 }) }, { { 2, 3, 7 } });
        auto *                  add    = g.Op("pd_op.add",
                                              {
                              x, proj->result(0)
        },
                                              { { 2, 3, 7 } });
        const auto              map    = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        const std::vector<Role> kBsc{ Role::kBatch, Role::kSpatial, Role::kChannel };
        EXPECT_EQ(map.at(proj), kBsc);
        EXPECT_EQ(map.at(branch), kBsc);
        EXPECT_EQ(map.at(add), kBsc);
    }
    {
        // PartialConstantMatmulRoles with an unresolved row prefix still constrains output channel axis N on external x.
        AxisRoleGraph g;
        auto *        mixed  = g.UnresolvedMixedFold({ 1, 6, 5 });  // axis 1 mixed, so row 1 is nullopt
        const auto    x      = g.Arg({ 1, 6, 4 });                  // default [B, S, S] -> axis 2 constrained to C!
        auto *        branch = g.Op("pd_op.relu",
                                    {
                                 x
        },
                                    { { 1, 6, 4 } });
        auto *        proj   = g.Op("pd_op.matmul_mmt4d_constant",
                                    {
                               mixed->result(0), g.ModuleInitConst({ 1, 1, 32, 8 }
                                )
        },
                                    { { 1, 6, 4 } });
        // Anchor proj via attention so mixed resolves backward after ConstrainExternalInputs ran with partial roles.
        g.Op("pd_op.attention",
             {
                 proj->result(0), g.Arg({ 1, 6, 4 }
                  ), g.Arg({ 1, 6, 4 }
                  )
        },
             { { 1, 6, 4 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        auto *                  add = g.Op("pd_op.add",
                                           {
                              x, proj->result(0)
        },
                                           { { 1, 6, 4 } });
        const auto              map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        const std::vector<Role> kBsc{ Role::kBatch, Role::kSpatial, Role::kChannel };
        EXPECT_EQ(map.at(branch), kBsc);
        EXPECT_EQ(map.at(add), kBsc);
    }
}

TEST(AxisRoleAnalysisTest, ViewNormReduceGatherAndSplitConcatSlice) {
    // Forward, backward (2-step chain), and ProjectionFoldAxis for BOTH pd_op.reshape and pd_op.flatten.
    for (const char * view_op : { "pd_op.reshape", "pd_op.flatten" }) {
        SCOPED_TRACE(view_op);
        // Forward non-mixed fold.
        {
            AxisRoleGraph g;
            const auto    x =
                g.ExplicitRoles({ 2, 3, 4, 5 }, { Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel });
            pir::AttributeMap attrs;
            if (std::string(view_op) == "pd_op.reshape") {
                attrs["shape"] = g.I64Array({ 2, 12, 5 });
            }
            auto *     v   = g.Op(view_op,
                                  {
                                x
            },
                                  { { 2, 12, 5 } }, attrs);
            const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
            EXPECT_EQ(map.at(v), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        }
        // 2-step unresolved chain exercises BackwardFold on view_op itself (mixed -> view_op -> attention).
        {
            AxisRoleGraph     g;
            auto *            mixed = g.UnresolvedMixedFold({ 1, 6, 5 }, view_op);
            pir::AttributeMap attrs;
            if (std::string(view_op) == "pd_op.reshape") {
                attrs["shape"] = g.I64Array({ 1, 6, 5 });
            }
            auto * v2 = g.Op(view_op,
                             {
                                 mixed->result(0)
            },
                             { { 1, 6, 5 } }, attrs);
            g.Op("pd_op.attention",
                 {
                     v2->result(0), g.Arg({ 1, 6, 5 }
                      ), g.Arg({ 1, 6, 5 }
                      )
            },
                 { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
            const auto              map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
            const std::vector<Role> kBsc{ Role::kBatch, Role::kSpatial, Role::kChannel };
            EXPECT_EQ(map.at(v2), kBsc);
            EXPECT_EQ(map.at(mixed), kBsc);
        }
        // ProjectionFoldAxis through unresolved view_op into matmul_mmt4d_constant:
        // [1, 3, 5, 2] -> perm(3->1) [1, 2, 3, 5] -> perm(2->1) [1, 3, 2, 5] (B, S, C, S) -> view_op [1, 3, 10]
        // preserves row axis 1 (S) while contracting mixed axis 2 (C*S=10)!
        {
            AxisRoleGraph g;
            const auto    x = g.Arg({ 1, 3, 5, 2 });  // [B, S, S, C]
            auto *        p1 =
                g.Op("pd_op.permute_single_axis",
                     {
                         x
            },
                     { { 1, 2, 3, 5 } },
                     { { "from", pir::Int64Attribute::get(g.ctx, 3) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
            auto * p2 =
                g.Op("pd_op.permute_single_axis",
                     {
                         p1->result(0)
            },
                     { { 1, 3, 2, 5 } },
                     { { "from", pir::Int64Attribute::get(g.ctx, 2) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
            pir::AttributeMap attrs;
            if (std::string(view_op) == "pd_op.reshape") {
                attrs["shape"] = g.I64Array({ 1, 3, 10 });
            }
            auto *                  v   = g.Op(view_op,
                                               {
                                p2->result(0)
            },
                                               { { 1, 3, 10 } }, attrs);
            auto *                  mm  = g.Op("pd_op.matmul_mmt4d_constant",
                                               {
                                 v->result(0), g.ModuleInitConst({ 1, 1, 32, 8 }
                                  )
            },
                                               { { 1, 3, 4 } });
            const auto              map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
            const std::vector<Role> kBsc{ Role::kBatch, Role::kSpatial, Role::kChannel };
            EXPECT_EQ(map.at(mm), kBsc);
            EXPECT_EQ(map.at(v), kBsc);
        }
    }

    // Squeeze (explicit axis, negative axis, empty drops all size-1, error paths) and Unsqueeze.
    {
        AxisRoleGraph g;
        const auto    x =
            g.ExplicitRoles({ 1, 4, 1, 8 }, { Role::kBatch, Role::kChannel, Role::kSingleton, Role::kSpatial });
        auto *     s1  = g.Op("pd_op.squeeze",
                              {
                             x
        },
                              { { 4, 8 } });
        auto *     s2  = g.Op("pd_op.squeeze",
                              {
                             x
        },
                              { { 1, 4, 8 } }, { { "axes", g.I64Array({ -2 }) } });
        auto *     u1  = g.Op("pd_op.unsqueeze",
                              {
                             s1->result(0)
        },
                              { { 1, 4, 8, 1 } }, { { "axis", g.I64Array({ 0, -1 }) } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(s1), (std::vector<Role>{ Role::kChannel, Role::kSpatial }));
        EXPECT_EQ(map.at(s2), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial }));
        EXPECT_EQ(map.at(u1),
                  (std::vector<Role>{ Role::kSingleton, Role::kChannel, Role::kSpatial, Role::kSingleton }));
    }
    {
        AxisRoleGraph g;
        g.Op("pd_op.squeeze",
             {
                 g.Arg({ 1, 4, 8 }
                 )
        },
             { { 1, 8 } }, { { "axis", g.I64Array({ 1 }) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "is not size-1");
    }
    {
        AxisRoleGraph g;
        g.Op("pd_op.squeeze",
             {
                 g.Arg({ 1, 4, 8 }
                 )
        },
             { { 4, 8 } }, { { "axis", g.I64Array({ 5 }) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "squeeze axis");
    }
    {
        AxisRoleGraph g;
        g.Op("pd_op.unsqueeze",
             {
                 g.Arg({ 4, 8 }
                 )
        },
             { { 1, 4, 8 } }, { { "axis", g.I64Array({ 4 }) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "unsqueeze axis");
    }

    // Backward through squeeze & unsqueeze resolves mixed reshape when anchored by a signature consumer.
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 1, 6, 5 });
        auto *        sq    = g.Op("pd_op.squeeze",
                                   {
                             mixed->result(0)
        },
                                   { { 1, 6, 5 } }, { { "axis", g.I64Array({ 1 }) } });
        g.Op("pd_op.attention",
             {
                 sq->result(0), g.Arg({ 1, 6, 5 }
                  ), g.Arg({ 1, 6, 5 }
                  )
        },
             { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(sq), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(mixed), (std::vector<Role>{ Role::kBatch, Role::kSingleton, Role::kSpatial, Role::kChannel }));
    }
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        unsq  = g.Op("pd_op.unsqueeze",
                                   {
                               mixed->result(0)
        },
                                   { { 1, 1, 6, 5 } }, { { "axis", g.I64Array({ 1 }) } });
        g.Op("pd_op.conv2d_direct",
             {
                 unsq->result(0), g.ModuleInitConst({ 5, 5, 1, 1 }
                  )
        },
             { { 1, 1, 6, 5 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(unsq), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(mixed), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
    }

    // LayerNorm propagates backward ONLY to operand 0, NOT gamma (operand 1).
    {
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        ln    = g.Op("pd_op.layer_norm",
                                   {
                             mixed->result(0), g.Arg({ 5 }
                              ), g.Arg({ 5 }
                              )
        },
                                   { { 1, 6, 5 } }, { { "axis", pir::Int64Attribute::get(g.ctx, -1) } });
        g.Op("pd_op.attention",
             {
                 ln->result(0), g.Arg({ 1, 6, 5 }
                  ), g.Arg({ 1, 6, 5 }
                  )
        },
             { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(mixed), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
    }
    {
        AxisRoleGraph g;
        auto *        mixed_gamma = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        ln          = g.Op("pd_op.layer_norm",
                                         {
                             g.Arg({ 1, 6, 5 }
                             ), mixed_gamma->result(0), g.Arg({ 5 }
                             )
        },
                                         { { 1, 6, 5 } }, { { "axis", pir::Int64Attribute::get(g.ctx, -1) } });
        g.Op("pd_op.attention",
             {
                 ln->result(0), g.Arg({ 1, 6, 5 }
                  ), g.Arg({ 1, 6, 5 }
                  )
        },
             { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }

    // Softmax / log_softmax preserve roles forward and propagate aligned backward.
    for (const char * op_name : { "pd_op.softmax", "pd_op.log_softmax" }) {
        SCOPED_TRACE(op_name);
        AxisRoleGraph g;
        auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        sm    = g.Op(op_name,
                                   {
                             mixed->result(0)
        },
                                   { { 1, 6, 5 } }, { { "axis", pir::Int64Attribute::get(g.ctx, -1) } });
        g.Op("pd_op.attention",
             {
                 sm->result(0), g.Arg({ 1, 6, 5 }
                  ), g.Arg({ 1, 6, 5 }
                  )
        },
             { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(sm), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(mixed), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
    }

    // Mean / Sum: keepdim=false removes reduced axes, keepdim=true marks them kSingleton, and backward == nullptr.
    for (const char * op_name : { "pd_op.mean", "pd_op.sum" }) {
        SCOPED_TRACE(op_name);
        {
            AxisRoleGraph g;
            const auto    x =
                g.ExplicitRoles({ 2, 4, 3, 5 }, { Role::kBatch, Role::kChannel, Role::kSpatial, Role::kSpatial });
            auto * drop =
                g.Op(op_name,
                     {
                         x
            },
                     { { 2, 4 } },
                     { { "axis", g.I64Array({ 2, 3 }) }, { "keepdim", pir::BoolAttribute::get(g.ctx, false) } });
            auto * keep =
                g.Op(op_name,
                     {
                         x
            },
                     { { 2, 4, 1, 1 } },
                     { { "axis", g.I64Array({ 2, 3 }) }, { "keepdim", pir::BoolAttribute::get(g.ctx, true) } });
            const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
            EXPECT_EQ(map.at(drop), (std::vector<Role>{ Role::kBatch, Role::kChannel }));
            EXPECT_EQ(map.at(keep),
                      (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSingleton, Role::kSingleton }));
        }
        {
            // Equal-shape keepdim=true reduction on size-1 axis over unresolved mixed reshape must NOT propagate backward.
            AxisRoleGraph g;
            auto *        mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
            auto *        red   = g.Op(op_name,
                                       {
                                  mixed->result(0)
            },
                                       { { 1, 6, 5 } },
                                       { { "axis", g.I64Array({ 0 }) }, { "keepdim", pir::BoolAttribute::get(g.ctx, true) } });
            g.Op("pd_op.attention",
                 {
                     red->result(0), g.Arg({ 1, 6, 5 }
                      ), g.Arg({ 1, 6, 5 }
                      )
            },
                 { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
            ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                                   "reshape folds axes of mixed roles");
        }
    }

    // Softmax / LayerNorm out-of-range axis attribute throws.
    {
        AxisRoleGraph g;
        g.Op("pd_op.softmax",
             {
                 g.Arg({ 1, 6, 5 }
                 )
        },
             { { 1, 6, 5 } }, { { "axis", pir::Int64Attribute::get(g.ctx, 4) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "is out of range");
    }

    // Gather (tensor vs scalar index), GatherElements, rank-mismatch throws, and backward == nullptr.
    {
        AxisRoleGraph g;
        const auto    x      = g.ExplicitRoles({ 2, 4, 6 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        const auto    idx2d  = g.Arg({ 3, 5 }, g.Int64());
        const auto    idx1d  = g.Arg({ 1 }, g.Int64());
        auto *        g_vec  = g.Op("pd_op.gather",
                                    {
                                x, idx2d
        },
                                    { { 2, 3, 5, 6 } }, { { "axis", pir::Int64Attribute::get(g.ctx, 1) } });
        auto *        g_scal = g.Op("pd_op.gather",
                                    {
                                 x, idx1d
        },
                                    { { 2, 6 } },
                                    { { "axis", pir::Int64Attribute::get(g.ctx, 1) },
                                      { "index_is_scalar", pir::BoolAttribute::get(g.ctx, true) } });
        auto *        g_elem = g.Op("pd_op.gather_elements",
                                    {
                                 x, g.Arg({ 2, 4, 6 },
                                  g.Int64())
        },
                                    { { 2, 4, 6 } }, { { "axis", pir::Int64Attribute::get(g.ctx, 1) } });
        const auto    map    = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(g_vec), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(g_scal), (std::vector<Role>{ Role::kBatch, Role::kChannel }));
        EXPECT_EQ(map.at(g_elem), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
    }
    {
        // GatherElements keeps identical shape, yet backward == nullptr must NOT resolve an unresolved operand.
        AxisRoleGraph g;
        auto *        mixed  = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        g_elem = g.Op("pd_op.gather_elements",
                                    {
                                 mixed->result(0), g.Arg({ 1, 6, 5 },
                                  g.Int64())
        },
                                    { { 1, 6, 5 } }, { { "axis", pir::Int64Attribute::get(g.ctx, 1) } });
        g.Op("pd_op.attention",
             {
                 g_elem->result(0), g.Arg({ 1, 6, 5 }
                  ), g.Arg({ 1, 6, 5 }
                  )
        },
             { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }
    {
        AxisRoleGraph g;
        g.Op("pd_op.gather",
             {
                 g.Arg({ 2, 4, 6 }
                 ), g.Arg({ 3, 5 },
                 g.Int64())
        },
             { { 2, 3, 6 } }, { { "axis", pir::Int64Attribute::get(g.ctx, 1) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "Gather output rank disagrees with logical indices");
    }
    {
        AxisRoleGraph g;
        g.Op("pd_op.gather_elements",
             {
                 g.Arg({ 2, 4, 6 }
                 ), g.Arg({ 2, 4, 6 },
                 g.Int64())
        },
             { { 2, 6 } }, { { "axis", pir::Int64Attribute::get(g.ctx, 1) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "GatherElements output rank disagrees with data rank");
    }

    // Split, Slice, and Concat: forward (incl. all-initializer/graph-input fallback) and BackwardAlignedAnyOperand.
    {
        AxisRoleGraph           g;
        const auto              init_tok  = g.ModuleInitConst({ 1, 1, 8 });  // default [B, S, S]
        const auto              init_tok2 = g.ModuleInitConst({ 1, 2, 8 });
        const auto              act = g.ExplicitRoles({ 1, 5, 8 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        auto *                  cat = g.Op("pd_op.concat",
                                           {
                              init_tok, act
        },
                                           { { 1, 6, 8 } });
        auto *                  cat_init = g.Op("pd_op.concat",
                                                {
                                   init_tok, init_tok2
        },
                                                { { 1, 3, 8 } });
        auto *                  slc      = g.Op("pd_op.slice",
                                                {
                              cat->result(0)
        },
                                                { { 1, 3, 8 } });
        auto *                  spl      = g.Op("pd_op.split",
                                                {
                              cat->result(0)
        },
                                                { { 1, 3, 8 }, { 1, 3, 8 } });
        const auto              map      = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        const std::vector<Role> kBsc{ Role::kBatch, Role::kSpatial, Role::kChannel };
        EXPECT_EQ(map.at(cat), kBsc);
        EXPECT_EQ(map.at(cat_init), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial }));
        EXPECT_EQ(map.at(slc), kBsc);
        EXPECT_EQ(map.at(spl), kBsc);
    }
    for (const char * op_name : { "pd_op.split", "pd_op.slice", "pd_op.concat" }) {
        SCOPED_TRACE(op_name);
        AxisRoleGraph    g;
        auto *           mixed = g.UnresolvedMixedFold({ 1, 6, 5 });
        pir::Operation * view  = std::string(op_name) == "pd_op.split" ?
                                     g.Op(op_name,
                                          {
                                             mixed->result(0)
        },
                                          { { 1, 6, 5 }, { 1, 6, 5 } }) :
                                     (std::string(op_name) == "pd_op.concat" ?
                                          g.Op(op_name, { g.Arg({ 1, 6, 5 }), mixed->result(0) }, { { 1, 6, 5 } }) :
                                          g.Op(op_name, { mixed->result(0) }, { { 1, 6, 5 } }));
        g.Op("pd_op.attention",
             {
                 view->result(0), g.Arg({ 1, 6, 5 }
                  ), g.Arg({ 1, 6, 5 }
                  )
        },
             { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
        const auto              map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        const std::vector<Role> kBsc{ Role::kBatch, Role::kSpatial, Role::kChannel };
        EXPECT_EQ(map.at(view), kBsc);
        EXPECT_EQ(map.at(mixed), kBsc);
    }
}

TEST(AxisRoleAnalysisTest, ReshapeExplicitRolesBlockBackwardAndRejectLegacyAttr) {
    // Explicit result_axis_roles blocks backward propagation onto an unresolved mixed fold.
    {
        AxisRoleGraph g;
        auto *        mixed      = g.UnresolvedMixedFold({ 1, 6, 5 });
        auto *        explicit_r = g.Op("pd_op.reshape",
                                        {
                                     mixed->result(0)
        },
                                        { { 1, 6, 5 } }, { { "shape", g.I64Array({ 1, 6, 5 }) } });
        ::paddle::dialect::SetReshapeResultRoles(explicit_r, { Role::kBatch, Role::kChannel, Role::kSpatial });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "reshape folds axes of mixed roles");
    }

    // Legacy spine.reshape_result_roles attribute throws even on non-reshape ops encountered by analysis.
    {
        AxisRoleGraph g;
        const auto    x = g.Arg({ 2, 3, 5 });
        g.Op("pd_op.relu",
             {
                 x
        },
             { { 2, 3, 5 } }, { { "spine.reshape_result_roles", g.I64Array({ 0, 1, 2 }) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "legacy reshape roles are unsupported");
    }
}

TEST(AxisRoleAnalysisTest, ExternalInputConstraintsBranchConsistencyBarriersAndConflicts) {
    const std::vector<Role> kCustom{ Role::kBatch, Role::kSpatial, Role::kChannel };

    // Residual signature constrains every use of an external input across shape-preserving unary/cast/copy chains.
    {
        AxisRoleGraph g;
        const auto    x     = g.Arg({ 2, 3, 5 });
        auto *        cast  = g.Op("pd_op.cast",
                                   {
                               x
        },
                                   { { 2, 3, 5 } });
        auto *        copy  = g.Op("pd_op.copy",
                                   {
                               cast->result(0)
        },
                                   { { 2, 3, 5 } });
        auto *        other = g.Op("pd_op.relu",
                                   {
                                x
        },
                                   { { 2, 3, 5 } });
        const auto    sig   = g.ExplicitRoles({ 2, 3, 5 }, kCustom);
        auto *        add   = g.Op("pd_op.add",
                                   {
                              copy->result(0), sig
        },
                                   { { 2, 3, 5 } });
        const auto    roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(roles.at(cast), kCustom);
        EXPECT_EQ(roles.at(copy), kCustom);
        EXPECT_EQ(roles.at(other), kCustom);
        EXPECT_EQ(roles.at(add), kCustom);
    }

    // Unconstrained graph inputs keep rank defaults (ranks 0..4); rank > 4 throws.
    {
        AxisRoleGraph g;
        auto *        r0 = g.Op("pd_op.relu", { g.Arg({}) }, { {} });
        auto *        r1 = g.Op("pd_op.relu", { g.Arg({ 4 }) }, { { 4 } });
        auto *        r2 = g.Op("pd_op.relu",
                                {
                             g.Arg({ 4, 8 }
                             )
        },
                                { { 4, 8 } });
        auto *        r3 = g.Op("pd_op.relu",
                                {
                             g.Arg({ 2, 4, 8 }
                             )
        },
                                { { 2, 4, 8 } });
        auto *        r4 = g.Op("pd_op.relu",
                                {
                             g.Arg({ 2, 3, 4, 8 }
                             )
        },
                                { { 2, 3, 4, 8 } });
        const auto    m  = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(m.at(r0), (std::vector<Role>{}));
        EXPECT_EQ(m.at(r1), (std::vector<Role>{ Role::kChannel }));
        EXPECT_EQ(m.at(r2), (std::vector<Role>{ Role::kChannel, Role::kChannel }));
        EXPECT_EQ(m.at(r3), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial }));
        EXPECT_EQ(m.at(r4), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel }));
    }
    {
        AxisRoleGraph g;
        g.Op("pd_op.relu",
             {
                 g.Arg({ 1, 2, 3, 4, 5 }
                 )
        },
             { { 1, 2, 3, 4, 5 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "has no default axis roles");
    }

    // Barriers: reshape, permute_single_axis, slice, and layer_norm must NOT transport external constraints to x.
    for (const char * barrier : { "pd_op.reshape", "pd_op.permute_single_axis", "pd_op.slice", "pd_op.layer_norm" }) {
        SCOPED_TRACE(barrier);
        AxisRoleGraph    g;
        const auto       x = g.Arg({ 2, 3, 5 });
        pir::Operation * b = nullptr;
        if (std::string(barrier) == "pd_op.layer_norm") {
            b = g.Op(barrier,
                     {
                         x, g.Arg({ 5 }
                          ), g.Arg({ 5 }
                          )
            },
                     { { 2, 3, 5 } }, { { "axis", pir::Int64Attribute::get(g.ctx, -1) } });
        } else if (std::string(barrier) == "pd_op.reshape") {
            b = g.Op(barrier,
                     {
                         x
            },
                     { { 2, 3, 5 } }, { { "shape", g.I64Array({ 2, 3, 5 }) } });
        } else if (std::string(barrier) == "pd_op.permute_single_axis") {
            b = g.Op(barrier,
                     {
                         x
            },
                     { { 2, 3, 5 } },
                     { { "from", pir::Int64Attribute::get(g.ctx, 1) }, { "to", pir::Int64Attribute::get(g.ctx, 1) } });
        } else {
            b = g.Op(barrier,
                     {
                         x
            },
                     { { 2, 3, 5 } });
        }
        const auto sig = g.ExplicitRoles({ 2, 3, 5 }, kCustom);
        g.Op("pd_op.add",
             {
                 b->result(0), sig
        },
             { { 2, 3, 5 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "mixes axis roles");
    }

    // Broadcasting binary join (non-equal shapes) must NOT constrain graph input x.
    {
        AxisRoleGraph g;
        const auto    x      = g.Arg({ 1, 3, 5 });  // default [B, S, S]
        auto *        branch = g.Op("pd_op.relu",
                                    {
                                 x
        },
                                    { { 1, 3, 5 } });
        const auto    sig    = g.ExplicitRoles({ 2, 3, 5 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        g.Op("pd_op.add",
             {
                 x, sig
        },
             { { 2, 3, 5 } });
        (void) branch;
        // Because shapes differ ({1,3,5} != {2,3,5}), x is not constrained and axis 2 (S vs C) conflicts.
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "mixes axis roles");
    }

    // Conflicting non-singleton external constraints throw.
    {
        AxisRoleGraph g;
        const auto    x    = g.Arg({ 2, 3, 5 });
        const auto    sig1 = g.ExplicitRoles({ 2, 3, 5 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        const auto    sig2 = g.ExplicitRoles({ 2, 3, 5 }, { Role::kBatch, Role::kChannel, Role::kSpatial });
        g.Op("pd_op.add",
             {
                 x, sig1
        },
             { { 2, 3, 5 } });
        g.Op("pd_op.add",
             {
                 x, sig2
        },
             { { 2, 3, 5 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "conflicting semantic axis roles for graph input");
    }

    // Conflicting constraints on size-1 axis collapse to kSingleton without error.
    {
        AxisRoleGraph g;
        const auto    x      = g.Arg({ 1, 1, 3, 4 });
        auto *        branch = g.Op("pd_op.relu",
                                    {
                                 x
        },
                                    { { 1, 1, 3, 4 } });
        for (Role second : { Role::kSpatial, Role::kBatch }) {
            const auto sig = g.ExplicitRoles({ 1, 1, 3, 4 }, { Role::kBatch, second, Role::kSpatial, Role::kChannel });
            g.Op("pd_op.add",
                 {
                     x, sig
            },
                 { { 1, 1, 3, 4 } });
        }
        const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(roles.at(branch),
                  (std::vector<Role>{ Role::kBatch, Role::kSingleton, Role::kSpatial, Role::kChannel }));
    }
}

TEST(AxisRoleAnalysisTest, RuntimeMatmulResidualConstrainsOnlyExternalFreeAxes) {
    // Use non-default M=kChannel and N=kChannel (distinct from rank-3 default [B, S, S]) so BOTH
    // LHS (transA=false/true) and RHS (transB=false/true) free-axis constraints are genuinely discriminated.
    const std::vector<Role> feature{ Role::kBatch, Role::kChannel, Role::kChannel };
    for (bool specialized : { false, true }) {
        for (bool transA : { false, true }) {
            for (bool transB : { false, true }) {
                SCOPED_TRACE(::testing::Message() << specialized << "/" << transA << "/" << transB);
                AxisRoleGraph g;
                const Dims    lhs_shape = transA ? Dims{ 2, 7, 3 } : Dims{ 2, 3, 7 };
                const Dims    rhs_shape = transB ? Dims{ 2, 11, 7 } : Dims{ 2, 7, 11 };
                const auto    lhs       = g.Arg(lhs_shape);
                const auto    rhs       = g.Arg(rhs_shape);
                auto *        lhs_obs   = g.Op("pd_op.relu", { lhs }, { lhs_shape });
                auto *        rhs_obs   = g.Op("pd_op.copy", { rhs }, { rhs_shape });
                auto *        matrix    = g.Op(specialized ? "pd_op.matmul_mmt4d" : "pd_op.matmul",
                                     {
                                         lhs_obs->result(0), rhs_obs->result(0)
                },
                                     { { 2, 3, 11 } },
                                     { { "transA", pir::BoolAttribute::get(g.ctx, transA) },
                                       { "transB", pir::BoolAttribute::get(g.ctx, transB) } });
                const auto sig   = g.ExplicitRoles({ 2, 3, 11 }, feature);
                auto *     add   = g.Op("pd_op.add",
                                        {
                                      matrix->result(0), sig
                },
                                        { { 2, 3, 11 } });
                const auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
                EXPECT_EQ(roles.at(matrix), feature);
                EXPECT_EQ(roles.at(add), feature);
                // Only free M/N axes receive kChannel; K and batch axes retain rank-3 default [B, S, S].
                const std::vector<Role> expected_lhs =
                    transA ? std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel } :
                             std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial };
                const std::vector<Role> expected_rhs =
                    transB ? std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kSpatial } :
                             std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel };
                EXPECT_EQ(roles.at(lhs_obs), expected_lhs);
                EXPECT_EQ(roles.at(rhs_obs), expected_rhs);
            }
        }
    }
}

TEST(AxisRoleAnalysisTest, BidirectionalConsistencyCheckDetectsLayoutDisagreement) {
    AxisRoleGraph g;
    auto *        mixed  = g.UnresolvedMixedFold({ 1, 6, 5 });
    auto *        relu_m = g.Op("pd_op.relu",
                                {
                             mixed->result(0)
    },
                                { { 1, 6, 5 } });
    // Signature ops resolve in sweep 1: yolo_decode = [B, C, S], attention = [B, S, C].
    // Backward sweep visits in reverse program order:
    //   1) attention names `mixed` = [B, S, C]
    //   2) yolo_decode tries to name `relu_m` = [B, C, S], while `OperandsReady(relu_m)` is now true
    //      and `ResolveOpRoles(relu_m)` produces [B, S, C] -> layout disagreement error.
    g.Op("pd_op.yolo_decode",
         {
             relu_m->result(0)
    },
         { { 1, 6, 5 } });
    g.Op("pd_op.attention",
         {
             mixed->result(0), g.Arg({ 1, 6, 5 }
              ), g.Arg({ 1, 6, 5 }
              )
    },
         { { 1, 6, 5 } }, { { "q_num_heads", pir::Int64Attribute::get(g.ctx, 1) } });
    ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "by its consumer and");
}

TEST(AxisRoleAnalysisTest, ExternalHighRankReshapeDefersToSemanticConsumer) {
    // External >4D tensor reshaped to 4D defers forward and is resolved by a downstream semantic consumer.
    {
        AxisRoleGraph g;
        const auto    hi   = g.Arg({ 1, 2, 2, 3, 4 });
        auto *        view = g.Op("pd_op.reshape",
                                  {
                               hi
        },
                                  { { 1, 4, 3, 4 } }, { { "shape", g.I64Array({ 1, 4, 3, 4 }) } });
        g.Op("pd_op.conv2d_direct",
             {
                 view->result(0), g.ModuleInitConst({ 4, 4, 1, 1 }
                  )
        },
             { { 1, 4, 3, 4 } }, { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(view), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel }));
    }
    // Unanchored external >4D reshape fails with the recorded defer diagnostic.
    {
        AxisRoleGraph g;
        const auto    hi = g.Arg({ 1, 2, 2, 3, 4 });
        g.Op("pd_op.reshape",
             {
                 hi
        },
             { { 1, 4, 3, 4 } }, { { "shape", g.I64Array({ 1, 4, 3, 4 }) } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); },
                               "external high-rank reshape requires semantic consumer roles");
    }
}

TEST(AxisRoleAnalysisTest, RuntimeMatmulConstraintsMergeIndependentAxesAndPreserveProducers) {
    // Two separate residual joins constrain independent free axes of one external input.
    {
        AxisRoleGraph g;
        const auto    shared = g.Arg({ 2, 3, 5 });
        auto *        obs    = g.Op("pd_op.relu",
                                    {
                              shared
        },
                                    { { 2, 3, 5 } });
        auto *        mm1    = g.Op("pd_op.matmul",
                                    {
                              shared, g.Arg({ 2, 5, 7 }
                               )
        },
                                    { { 2, 3, 7 } });
        auto *        mm2    = g.Op("pd_op.matmul",
                                    {
                              g.Arg({ 2, 7, 3 }
                              ), shared
        },
                                    { { 2, 7, 5 } });
        g.Op("pd_op.add",
             {
                 mm1->result(0), g.ExplicitRoles({ 2,            3,              7              },
                  { Role::kBatch, Role::kChannel, Role::kSpatial }
                  )
        },
             { { 2, 3, 7 } });
        g.Op("pd_op.add",
             {
                 mm2->result(0), g.ExplicitRoles({ 2,            7,              5              },
                  { Role::kBatch, Role::kSpatial, Role::kChannel }
                  )
        },
             { { 2, 7, 5 } });
        const auto map = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(obs), (std::vector<Role>{ Role::kBatch, Role::kChannel, Role::kChannel }));
    }

    // Established producer signatures feeding a runtime matmul are NOT overwritten by residual joins.
    {
        AxisRoleGraph g;
        const auto    pos = g.ExplicitRoles({ 2, 3, 7 }, { Role::kBatch, Role::kChannel, Role::kSpatial });
        const auto    rhs = g.ExplicitRoles({ 2, 7, 5 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        auto *        mm  = g.Op("pd_op.matmul",
                                 {
                             pos, rhs
        },
                                 { { 2, 3, 5 } });
        const auto    sig = g.ExplicitRoles({ 2, 3, 5 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        g.Op("pd_op.add",
             {
                 mm->result(0), sig
        },
             { { 2, 3, 5 } });
        ExpectThrowsContaining([&]() { ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program); }, "mixes axis roles");
    }
}

TEST(AxisRoleAnalysisTest, FusedResidualBinaryOpsPropagateConstrainAndValidateResidual) {
    const auto make_residual_operands = [](pir::Value x, pir::Value w, pir::Value residual) {
        return std::vector<pir::Value>{ x,
                                        w,
                                        pir::Value(),
                                        pir::Value(),
                                        pir::Value(),
                                        pir::Value(),
                                        pir::Value(),
                                        pir::Value(),
                                        pir::Value(),
                                        residual,
                                        pir::Value(),
                                        pir::Value(),
                                        pir::Value(),
                                        pir::Value() };
    };

    // 1. Multi-batch restore_reshape pattern: ConvAddFusionPass wraps [B, S, N] residual into [B*S, N] Reshape
    //    without explicit roles; MatmulMmt4dConstantWithBinaryOp must name kResidual (operand 9) backward.
    {
        AxisRoleGraph g;
        const auto    lhs      = g.ExplicitRoles({ 32, 64 }, { Role::kSpatial, Role::kChannel });
        const auto    res_3d   = g.ExplicitRoles({ 2, 16, 64 }, { Role::kBatch, Role::kSpatial, Role::kChannel });
        auto *        res_flat = g.Op("pd_op.reshape",
                                      {
                                   res_3d
        },
                                      { { 32, 64 } }, { { "shape", g.I64Array({ 32, 64 }) } });
        auto *        mm_bin   = g.Op("pd_op.matmul_mmt4d_constant_with_binary",
                                      make_residual_operands(lhs,
                                                             g.ModuleInitConst({
                                                        2, 8, 32, 8
        }),
                                                             res_flat->result(0)),
                                      { { 32, 64 } }, { { "binary_type", pir::StrAttribute::get(g.ctx, "add") } });
        const auto    map      = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(mm_bin), (std::vector<Role>{ Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(res_flat), (std::vector<Role>{ Role::kSpatial, Role::kChannel }));
    }

    // 2. Unresolved mixed-role reshape feeding kResidual of Conv2dIm2colMmt4dWithBinaryOp resolves backward to NHWC.
    {
        AxisRoleGraph           g;
        auto *                  mixed    = g.UnresolvedMixedFold4D({ 1, 6, 2, 5 });
        auto *                  conv_bin = g.Op("pd_op.conv2d_im2col_mmt4d_with_binary",
                                                make_residual_operands(g.Arg({
                                                          1, 6, 2, 5
        }),
                                                                       g.ModuleInitConst({ 1, 1, 1, 32, 8 }), mixed->result(0)),
                                                { { 1, 6, 2, 5 } },
                                                { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") },
                                                  { "binary_type", pir::StrAttribute::get(g.ctx, "add") } });
        const auto              map      = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        const std::vector<Role> nhwc{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel };
        EXPECT_EQ(map.at(conv_bin), nhwc);
        EXPECT_EQ(map.at(mixed), nhwc);
    }

    // 3. External 3D graph input residual is constrained by MatmulMmt4dConstantWithBinaryOp so barrier branches match.
    {
        AxisRoleGraph           g;
        const auto              x      = g.Arg({ 2, 3, 5 });
        auto *                  mm_bin = g.Op("pd_op.matmul_mmt4d_constant_with_binary",
                                              make_residual_operands(x,
                                                                     g.ModuleInitConst({
                                                        1, 1, 32, 8
        }),
                                                                     x),
                                              { { 2, 3, 5 } }, { { "binary_type", pir::StrAttribute::get(g.ctx, "add") } });
        auto *                  ln     = g.Op("pd_op.layer_norm",
                                              {
                             x
        },
                                              { { 2, 3, 5 } });
        auto *                  join   = g.Op("pd_op.add",
                                              {
                               mm_bin->result(0), ln->result(0)
        },
                                              { { 2, 3, 5 } });
        const auto              map    = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        const std::vector<Role> expected{ Role::kBatch, Role::kSpatial, Role::kChannel };
        EXPECT_EQ(map.at(mm_bin), expected);
        EXPECT_EQ(map.at(ln), expected);
        EXPECT_EQ(map.at(join), expected);
    }

    // 4. Runtime MatMul feeding kResidual of MatmulMmt4dConstantWithBinaryOp constrains external free axes.
    {
        AxisRoleGraph g;
        const auto    a      = g.Arg({ 2, 3, 7 });
        const auto    b      = g.Arg({ 2, 7, 5 });
        auto *        obs_b  = g.Op("pd_op.relu",
                                    {
                                b
        },
                                    { { 2, 7, 5 } });
        auto *        mm_rt  = g.Op("pd_op.matmul",
                                    {
                                a, b
        },
                                    { { 2, 3, 5 } });
        auto *        mm_bin = g.Op("pd_op.matmul_mmt4d_constant_with_binary",
                                    make_residual_operands(g.Arg({
                                                        2, 3, 5
        }),
                                                           g.ModuleInitConst({ 1, 1, 32, 8 }), mm_rt->result(0)),
                                    { { 2, 3, 5 } }, { { "binary_type", pir::StrAttribute::get(g.ctx, "add") } });
        const auto    map    = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(mm_bin), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
        EXPECT_EQ(map.at(obs_b), (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kChannel }));
    }

    // 5. NCHW graph input adapted via ORT's NCHW->NHWC permute_single_axis feeding kResidual of NHWC
    //    Conv2dIm2colMmt4dWithBinaryOp must succeed (graph input fallback roles are not layout facts).
    {
        AxisRoleGraph g;
        const auto    res_nchw = g.Arg({ 1, 8, 4, 4 });
        auto *        res_nhwc =
            g.Op("pd_op.permute_single_axis",
                 {
                     res_nchw
        },
                 { { 1, 4, 4, 8 } },
                 { { "from", pir::Int64Attribute::get(g.ctx, 1) }, { "to", pir::Int64Attribute::get(g.ctx, 3) } });
        auto *     conv_bin = g.Op("pd_op.conv2d_im2col_mmt4d_with_binary",
                                   make_residual_operands(g.Arg({
                                                          1, 4, 4, 1
        }),
                                                          g.ModuleInitConst({ 1, 1, 1, 32, 8 }), res_nhwc->result(0)),
                                   { { 1, 4, 4, 8 } },
                                   { { "data_format", pir::StrAttribute::get(g.ctx, "NHWC") },
                                     { "binary_type", pir::StrAttribute::get(g.ctx, "add") } });
        const auto map      = ::cinn::dialect::ir::RunAxisRoleAnalysis(&g.program);
        EXPECT_EQ(map.at(conv_bin),
                  (std::vector<Role>{ Role::kBatch, Role::kSpatial, Role::kSpatial, Role::kChannel }));
    }
}

}  // namespace spacemit::optimizer_test
