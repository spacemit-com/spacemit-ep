// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Data-movement (transform) op lowering: the two weight-pack ops hoisted into
// pd_op.module_init by PrepackHoist. Both run once at dispatch time (no tile
// loop); conv2d packs a 4-D filter through the dedicated kernel, matmul packs a
// rank-2 rhs through the generic spe_pack.

#include "paddle/cinn/hlir/spe/conv_group.h"
#include "paddle/cinn/hlir/spe/tile_access_lowering.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"

#include <cstring>
#include <limits>
#include "paddle/common/conv_transpose_storage.h"

#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/gather_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/pir/include/core/builtin_attribute.h"

namespace cinn::hlir::spe {

namespace {

ir::Expr Fold(ir::Expr expr) {
    return framework::SimplifyTileExpr(expr);
}

ir::Expr E(int64_t value) {
    return ir::Expr(value);
}

int64_t Constant(const ir::Expr & expr, const char * diagnostic) {
    const auto   folded = Fold(expr);
    const auto * value  = folded.As<ir::IntImm>();
    PADDLE_ENFORCE_NOT_NULL(value, ::common::errors::InvalidArgument("%s", diagnostic));
    return value->value;
}

bool IsTrue(const ir::Expr & expr) {
    const auto   folded = Fold(expr);
    const auto * value  = folded.As<ir::UIntImm>();
    return value && value->value != 0;
}

std::vector<int64_t> LogicalShape(const TileStorageView & view) {
    std::vector<int64_t> shape;
    for (const auto & axis : view.logical_domain.axes) {
        shape.push_back(Constant(axis.size, "logical shape must be static"));
    }
    return shape;
}

ir::Expr DomainCount(const TileStorageView & view) {
    ir::Expr count = E(1);
    for (const auto & axis : view.logical_domain.axes) {
        count = Fold(ir::Mul::Make(count, axis.size));
    }
    return count;
}

void RequireDenseWhole(const TileStorageView & view) {
    ir::Expr compact = E(1);
    for (std::size_t axis = view.logical_domain.axes.size(); axis-- > 0;) {
        PADDLE_ENFORCE_EQ(IsTrue(ir::EQ::Make(view.strides_elements[axis], compact)), true,
                          ::common::errors::InvalidArgument("whole parameter kernel requires dense logical storage"));
        compact = Fold(ir::Mul::Make(compact, view.logical_domain.axes[axis].size));
    }
}

ir::Expr WholeBase(const TileStorageView & view) {
    std::vector<ir::Expr> point;
    for (const auto & axis : view.logical_domain.axes) {
        point.push_back(axis.begin);
    }
    const auto offset = view.ElemOffset(point);
    return IsTrue(ir::EQ::Make(offset, E(0))) ? ir::Expr(view.tensor) : ir::Add::Make(ir::Expr(view.tensor), offset);
}

const TileStorageView & WholeInput(const OpTileInvocation & invocation, uint32_t slot, bool dense = true) {
    const auto & operand = RequireTensorOperand(invocation, slot);
    VerifyOperandAccess(invocation, slot, slot);
    if (dense) {
        RequireDenseWhole(*operand.tensor);
    }
    return *operand.tensor;
}

const TileStorageView & WholeOutput(const OpTileInvocation & invocation) {
    const auto & output = RequireOutput(invocation, 0);
    VerifyWholeOutput(invocation, 0);
    RequireDenseWhole(output.storage);
    return output.storage;
}

ir::stmt::BlockRef WrapWholeOutput(const OpTileInvocation & invocation, const ir::Expr & call) {
    const auto &             output   = RequireOutput(invocation, 0);
    const auto               nonempty = Fold(ir::Not::Make(framework::RegionIsEmpty(output.iteration_region)));
    const ir::stmt::BlockRef body({ ir::stmt::Evaluate(call) });
    if (IsTrue(nonempty)) {
        return body;
    }
    // This guard also dominates evaluation of the call's pointer arguments.
    return ir::stmt::BlockRef({ ir::stmt::IfThenElse(nonempty, body) });
}

// Copy uses a precise point map supplied by the copy/section contract. Its
// operation access may conservatively cover the whole source (atomic concat).
ir::stmt::BlockRef CopyRegion(const TileStorageView &          input,
                              const TileOutput &               output,
                              const framework::OperandAccess & access,
                              const OpTileInvocation *         invocation         = nullptr,
                              uint32_t                         slot               = 0,
                              const CopyWorkerPartition *      partition          = nullptr,
                              bool *                           worker_partitioned = nullptr) {
    if (invocation) VerifyOperandAccess(*invocation, slot, slot);
    PADDLE_ENFORCE_EQ(input.tensor->type() == output.storage.tensor->type(), true,
                      ::common::errors::InvalidArgument("copy tensor dtypes differ"));
    auto       loop              = MakePointwiseLoopNest(output,
                                                         {
                                          {&input, &access}
    },
                                                         "copy_axis_");
    const auto vector_begin      = loop.vector_begin;
    const auto fold              = FoldPointwiseRows(&loop, input, access, output);
    const auto rows              = fold.rows;
    const auto input_row_stride  = fold.input_row_stride;
    const auto output_row_stride = fold.output_row_stride;
    const auto out_span    = NormalizePointwiseOutput(output, loop.output_block, vector_begin);
    auto       in_span     = NormalizePointwiseSpan(input, access, loop.output_block, vector_begin);
    const auto covered_block = PointwiseCoveredBlock(loop, vector_begin);
    in_span.required_guard = PointwiseRectangleGuard(output, input, access, covered_block);
    if (invocation) {
        VerifyPointwiseAccess(*invocation, slot, slot, covered_block, in_span);
    }
    // A standalone storage copy is called only immediately after
    // VerifyStorageCopyCoverage proves its complete source/destination region.
    // Each row is a bounded subregion of that region; static contradictions
    // are already rejected by the normalizers, never treated as padding.
    const auto bytes      = input.tensor->type().bytes();
    const auto columns    = loop.vector_count;
    // A single static storage-copy call can be partitioned in elements for
    // a contiguous span or in rows for a pitched rectangle. The existing
    // normalizers prove disjoint destination units and complete source access.
    // No enclosing ordinal loop may remain: otherwise these units do not
    // describe the entire copy and the caller retains its tile-0 fallback.
    const bool contiguous = vector_begin == 0;
    ir::Expr partition_start = E(0);
    ir::Expr partition_count = contiguous ? columns : rows;
    const auto folded_count = Fold(partition_count);
    const auto * static_count = folded_count.As<ir::IntImm>();
    if (partition != nullptr && loop.vector_begin == 0 && static_count && IsTrue(in_span.required_guard)) {
        PADDLE_ENFORCE_GT(partition->workers, 0,
                          ::common::errors::InvalidArgument("a copy partition requires a positive worker count"));
        const int64_t total = static_count->value;
        if (total > 1 && partition->workers > 1) {
            const int64_t chunk = total / partition->workers + (total % partition->workers != 0);
            // Every worker ordinal is in [0, workers). If its product cannot
            // be represented, preserve the original unpartitioned copy.
            if (partition->workers - 1 <= std::numeric_limits<int64_t>::max() / chunk) {
                partition_start = Fold(ir::Min::Make(ir::Mul::Make(partition->worker, E(chunk)), E(total)));
                partition_count = Fold(ir::Min::Make(E(chunk), ir::Sub::Make(E(total), partition_start)));
                if (worker_partitioned != nullptr) {
                    *worker_partitioned = true;
                }
            }
        }
    }
    const auto row_start = contiguous ? E(0) : partition_start;
    const auto row_count = contiguous ? rows : partition_count;
    const auto column_start = contiguous ? partition_start : E(0);
    const auto column_count = contiguous ? partition_count : columns;
    const auto input_element_offset = Fold(ir::Add::Make(in_span.element_offset, column_start));
    const auto output_element_offset = Fold(ir::Add::Make(out_span.element_offset, column_start));
    const auto in_row_bytes  = Fold(ir::Mul::Make(input_row_stride, E(bytes)));
    const auto out_row_bytes = Fold(ir::Mul::Make(output_row_stride, E(bytes)));
    const auto in_offset     = Fold(ir::Add::Make(Fold(ir::Mul::Make(input_element_offset, E(bytes))),
                                              Fold(ir::Mul::Make(row_start, in_row_bytes))));
    const auto out_offset    = Fold(ir::Add::Make(Fold(ir::Mul::Make(output_element_offset, E(bytes))),
                                               Fold(ir::Mul::Make(row_start, out_row_bytes))));
    ir::Expr   call;
    if (vector_begin == 0) {
        const auto source      = ir::Add::Make(ir::Expr(input.tensor), input_element_offset);
        const auto destination = ir::Add::Make(ir::Expr(output.storage.tensor), output_element_offset);
        call                   = MakeSpeCall("spe_memcpy",
                                             {
                               destination, source, Fold(ir::Mul::Make(column_count, E(bytes)))
        },
                                             { ir::Expr(output.storage.tensor), out_offset }, { { "spe.name_space", "spekernel" } });
    } else {
        call = MakeSpeCall("spe_memcpy2d",
                           {
                               ir::Expr(input.tensor), in_offset, in_row_bytes,
                               ir::Expr(output.storage.tensor), out_offset, out_row_bytes, row_count, columns
        },
                           { ir::Expr(output.storage.tensor), out_offset },
                           { { "spe.name_space", "spekernel" }, { "spe.dtype", SpeDtypeName(input.tensor->type()) } });
    }
    // WrapPointwiseLoopNest guards the entire call before evaluating pointer
    // arguments, including workers beyond the final element/row.
    loop.vector_count = Fold(ir::Mul::Make(column_count, row_count));
    return WrapPointwiseLoopNest(loop, ir::stmt::BlockRef({ ir::stmt::Evaluate(call) }));
}

// Expand the original consumer/producer edge exactly once. Physical leaves may
// share tensor identity with the logical descriptor; CopyRegion never re-expands.
ir::stmt::BlockRef CopyOperandRegion(const TileStorageView & input, const TileOutput & output,
                                     const framework::OperandAccess & access,
                                     const OpTileInvocation & invocation, uint32_t slot) {
    VerifyOperandAccess(invocation, slot, slot);
    const auto & src_pieces = RequireTensorOperand(invocation, slot).copy_sources;
    const auto & dst_pieces = output.copy_destinations;
    if (src_pieces.empty() && dst_pieces.empty()) {
        return CopyRegion(input, output, access, &invocation, slot);
    }
    std::vector<std::pair<const TileStorageView *, framework::TensorRegion>> sources;
    if (src_pieces.empty()) {
        sources.emplace_back(&input, output.storage.logical_domain);
    } else {
        for (const auto & piece : src_pieces) {
            auto              domain = output.storage.logical_domain;
            std::vector<bool> mapped(domain.axes.size(), false);
            PADDLE_ENFORCE_EQ(access.input_axes.size(), domain.axes.size(),
                              ::common::errors::InvalidArgument("segmented copy requires equal ranks"));
            for (size_t axis = 0; axis < access.input_axes.size(); ++axis) {
                const auto & map = access.input_axes[axis];
                PADDLE_ENFORCE_EQ(map.kind == framework::AxisAccessKind::kMapped && map.scale == 1 &&
                                      map.tap_count == 1 && map.output_axis >= 0 &&
                                      map.output_axis < static_cast<int64_t>(domain.axes.size()) &&
                                      !mapped[map.output_axis],
                                  true, ::common::errors::InvalidArgument("segmented copy requires a unit point map"));
                mapped[map.output_axis]      = true;
                domain.axes[map.output_axis] = { Fold(ir::Sub::Make(piece.available_region.axes[axis].begin,
                                                                    E(map.shift))),
                                                 piece.available_region.axes[axis].size };
            }
            sources.emplace_back(&piece, std::move(domain));
        }
    }
    std::vector<std::pair<const TileStorageView *, framework::TensorRegion>> destinations;
    if (dst_pieces.empty()) {
        destinations.emplace_back(&output.storage, output.storage.logical_domain);
    } else {
        for (const auto & piece : dst_pieces) {
            destinations.emplace_back(&piece, piece.available_region);
        }
    }
    std::vector<ir::stmt::StmtRef> statements;
    for (const auto & [src_view, src_domain] : sources) {
        for (const auto & [dst_view, dst_domain] : destinations) {
            const auto domain = framework::IntersectRegions(src_domain, dst_domain);
            if (IsTrue(framework::RegionIsEmpty(domain))) {
                continue;
            }
            auto section = output;
            section.storage          = *dst_view;
            section.copy_destinations.clear();
            section.iteration_region = framework::IntersectRegions(output.iteration_region, domain);
            section.defined_region   = framework::IntersectRegions(output.defined_region, domain);
            if (output.owned_region) section.owned_region = framework::IntersectRegions(*output.owned_region, domain);
            auto body = CopyRegion(*src_view, section, access, &invocation, slot);
            statements.insert(statements.end(), body->stmts().begin(), body->stmts().end());
        }
    }
    return ir::stmt::BlockRef(std::move(statements));
}

}  // namespace

ir::stmt::BlockRef LowerColScale(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto   op     = invocation.op->dyn_cast<::paddle::dialect::ColScaleOp>();
    const auto & in     = WholeInput(invocation, 0);
    const auto & weight = WholeInput(invocation, 1);
    const auto & scale  = WholeInput(invocation, 2);
    const auto & out    = WholeOutput(invocation);
    const auto   call   = MakeSpeCall(
        "spe_col_scale",
        {
            WholeBase(in), WholeBase(weight), WholeBase(scale), WholeBase(out), E(op.channels()), DomainCount(weight)
    },
        { ir::Expr(out.tensor) },
        { { "spe.name_space", "spekernel_ext" },
              { "spe.dtype", SpeDtypeName(in.tensor->type()) },
              { "spe.out_dtype", SpeDtypeName(out.tensor->type()) } });
    return WrapWholeOutput(invocation, call);
}

namespace {
std::vector<ir::Expr> PackedColSumShape(const TileStorageView & weight, const std::string & format) {
    const auto dims = LogicalShape(weight);
    if (format == "nc_kh_kw_m_nb") {
        PADDLE_ENFORCE_EQ(dims.size(), 5U,
                          ::common::errors::InvalidArgument("col_sum nc_kh_kw_m_nb requires rank-5 packed weight"));
        return { E(dims[0]), E(1), Fold(ir::Mul::Make(E(dims[1]), E(dims[2]))),
                 Fold(ir::Mul::Make(E(dims[3]), E(dims[4]))), E(1) };
    }
    const std::size_t base_rank = format == "nc_kc_kh_kw_nb_kb" ? 6U : 4U;
    PADDLE_ENFORCE_EQ(dims.size() >= base_rank &&
        (format == "nc_kc_nb_kb" || dims.size() <= base_rank + 1), true,
        ::common::errors::InvalidArgument("col_sum packed rank does not match its format"));
    const int64_t d = dims.size() - base_rank;
    auto nc_blocks = E(dims[0]);
    for (int64_t axis = 1; axis <= d; ++axis) {
        nc_blocks = Fold(ir::Mul::Make(nc_blocks, E(dims[axis])));
    }
    std::vector<ir::Expr> shape;
    if (format == "nc_kc_nb_kb") {
        shape = { nc_blocks, E(dims[1 + d]), E(1), E(dims[2 + d]), E(dims[3 + d]) };
    } else if (format == "nc_kc_kb_nb") {
        shape = { nc_blocks, E(dims[1 + d]), E(dims[2 + d]), E(dims[3 + d]), E(1) };
    } else if (format == "nc_kh_kw_nb") {
        shape = { nc_blocks, E(1), Fold(ir::Mul::Make(E(dims[1 + d]), E(dims[2 + d]))), E(dims[3 + d]), E(1) };
    } else if (format == "nc_kc_kh_kw_nb_kb") {
        shape = { nc_blocks, E(dims[1 + d]), Fold(ir::Mul::Make(E(dims[2 + d]), E(dims[3 + d]))), E(dims[4 + d]),
                  E(dims[5 + d]) };
    } else {
        PADDLE_THROW(::common::errors::InvalidArgument("unknown col_sum packed format"));
    }
    return shape;
}
}  // namespace

ir::stmt::BlockRef LowerColSum(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto   op         = invocation.op->dyn_cast<::paddle::dialect::ColSumOp>();
    const auto & weight     = WholeInput(invocation, 0);
    const auto & zero_point = WholeInput(invocation, 1);
    const auto & out        = WholeOutput(invocation);
    const auto shape = PackedColSumShape(weight, op.weight_format());
    auto stride = E(1);
    for (std::size_t axis = 1; axis < shape.size(); ++axis) { stride = Fold(ir::Mul::Make(stride, shape[axis])); }
    const auto zp =
        ir::Load::Make(ir::Expr(zero_point.tensor),
                       { zero_point.ElemOffset(std::vector<ir::Expr>(zero_point.logical_domain.axes.size(), E(0))) });
    const auto call = MakeSpeCall(
        "spe_colsum",
        {
            WholeBase(weight), WholeBase(out), MakeSpeArray(shape), stride, shape[3], shape[3], zp
    },
        { ir::Expr(out.tensor) },
        { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", "int8_t" }, { "spe.out_dtype", "int32_t" } });
    return WrapWholeOutput(invocation, call);
}

ir::stmt::BlockRef LowerColsumColscaleHp(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto op = invocation.op->dyn_cast<::paddle::dialect::ColSumColScaleHpOp>();
    const auto & weight = WholeInput(invocation, 0);
    const auto & bias = WholeInput(invocation, 1);
    const auto & in_scale = WholeInput(invocation, 2);
    const auto & weight_scale = WholeInput(invocation, 3);
    const auto & out_scale = WholeInput(invocation, 4);
    const auto & hp_bias = WholeOutput(invocation);
    const auto & hp_scale = RequireOutput(invocation, 1).storage;
    VerifyWholeOutput(invocation, 1);
    RequireDenseWhole(hp_scale);
    const auto load_zp = [&](uint32_t slot) {
        const auto & value = WholeInput(invocation, slot);
        return ir::Load::Make(ir::Expr(value.tensor),
            { value.ElemOffset(std::vector<ir::Expr>(value.logical_domain.axes.size(), E(0))) });
    };
    const auto dims = LogicalShape(weight);
    const auto shape = PackedColSumShape(weight, op.weight_format());
    const size_t rank = op.weight_format() == "nc_kc_nb_kb" ? 4U : 6U;
    const int64_t groups = dims.size() == rank + 1 ? dims[0] : 1;
    auto stride = E(1);
    for (size_t axis = 1; axis < shape.size(); ++axis) { stride = Fold(ir::Mul::Make(stride, shape[axis])); }
    const auto call = MakeSpeCall("spe_colsum_colscale_hp",
        { WholeBase(weight), WholeBase(bias), WholeBase(in_scale), WholeBase(weight_scale), WholeBase(out_scale),
          WholeBase(hp_bias), WholeBase(hp_scale), MakeSpeArray(shape), stride, E(groups), E(op.channels() / groups),
          DomainCount(weight_scale), load_zp(5), load_zp(6) },
        { ir::Expr(hp_bias.tensor), ir::Expr(hp_scale.tensor) },
        { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", "int8_t" }, { "spe.out_dtype", "_spe_fp16_" } });
    return WrapWholeOutput(invocation, call);
}

namespace {

// Read an op's integer `axis` attribute (split / concat), tolerating both the
// Int32 (type-safe builder) and Int64 (importer) spellings.
int64_t ReadAxisAttr(const ::pir::Operation * op) {
    PADDLE_ENFORCE_EQ(op->HasAttribute("axis"), true,
                      ::common::errors::InvalidArgument("{} has no axis attribute", op->name()));
    const auto axis_attr = op->attribute("axis");
    if (const auto v = axis_attr.dyn_cast<::pir::Int32Attribute>()) {
        return v.data();
    }
    if (const auto v = axis_attr.dyn_cast<::pir::Int64Attribute>()) {
        return v.data();
    }
    PADDLE_THROW(::common::errors::InvalidArgument("{} axis is not an integer", op->name()));
}

// Normalize a (possibly negative) axis index into [0, rank).
int64_t NormalizeAxis(int64_t axis, int64_t rank) {
    if (axis < 0) {
        axis += rank;
    }
    PADDLE_ENFORCE_GE(axis, 0, ::common::errors::InvalidArgument("axis out of range"));
    PADDLE_ENFORCE_LT(axis, rank, ::common::errors::InvalidArgument("axis out of range"));
    return axis;
}

}  // namespace

ir::stmt::BlockRef LowerDepthToSpace(const OpTileInvocation & invocation, const TileLoweringContext &) {
    const auto * op = invocation.op;
    const auto & input = *RequireTensorOperand(invocation, 0).tensor;
    const auto & output = RequireOutput(invocation, 0);
    const auto input_type = op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
    const auto output_type = op->result(0).type().dyn_cast<::pir::DenseTensorType>();
    const auto in_shape = ::common::vectorize(input_type.dims());
    const auto out_shape = ::common::vectorize(output_type.dims());
    PADDLE_ENFORCE_EQ(in_shape.size() == 4 && out_shape.size() == 4, true,
                      ::common::errors::InvalidArgument("DepthToSpace requires rank four"));
    const auto format = op->attribute<::pir::StrAttribute>("data_format").AsString();
    const auto mode = op->attribute<::pir::StrAttribute>("mode").AsString();
    const auto b = op->attribute<::pir::Int64Attribute>("blocksize").data();
    PADDLE_ENFORCE_EQ((format == "NCHW" || format == "NHWC") && (mode == "DCR" || mode == "CRD") &&
                          b > 0 && b <= std::numeric_limits<int64_t>::max() / b, true,
                      ::common::errors::InvalidArgument("invalid DepthToSpace attributes"));
    const auto axes = LayoutAxes::From(format);
    const auto channels = out_shape[axes.c];
    PADDLE_ENFORCE_EQ(in_shape[axes.c] % (b * b) == 0 && channels == in_shape[axes.c] / (b * b) &&
                          in_shape[axes.h] <= std::numeric_limits<int64_t>::max() / b &&
                          in_shape[axes.w] <= std::numeric_limits<int64_t>::max() / b &&
                          out_shape[0] == in_shape[0] && out_shape[axes.h] == in_shape[axes.h] * b &&
                          out_shape[axes.w] == in_shape[axes.w] * b && input.tensor->type() == output.storage.tensor->type(),
                      true, ::common::errors::InvalidArgument("DepthToSpace shape/type mismatch"));
    VerifyWholeOperand(invocation, 0, 0, framework::LogicalDomain(in_shape));
    VerifyWholeOutput(invocation, 0);
    PADDLE_ENFORCE_EQ(LogicalShape(output.storage) == out_shape, true,
                      ::common::errors::InvalidArgument("DepthToSpace output logical domain is clipped"));
    for (const auto & axis : output.storage.logical_domain.axes) {
        PADDLE_ENFORCE_EQ(IsTrue(ir::EQ::Make(axis.begin, E(0))), true,
                          ::common::errors::InvalidArgument("DepthToSpace output logical domain must start at zero"));
    }
    PADDLE_ENFORCE_NE(input.tensor, output.storage.tensor,
                      ::common::errors::InvalidArgument("DepthToSpace requires separate result storage"));
    const auto bytes = input.tensor->type().bytes();
    const std::array<ir::Var, 5> vars{ir::Var("d2s_n", common::Int(64)), ir::Var("d2s_c", common::Int(64)),
                                     ir::Var("d2s_h", common::Int(64)), ir::Var("d2s_dh", common::Int(64)),
                                     ir::Var("d2s_dw", common::Int(64))};
    const auto q = ir::Add::Make(ir::Mul::Make(ir::Expr(vars[3]), E(b)), ir::Expr(vars[4]));
    const auto channel = mode == "DCR" ? ir::Add::Make(ir::Mul::Make(q, E(channels)), ir::Expr(vars[1]))
                                      : ir::Add::Make(ir::Mul::Make(ir::Expr(vars[1]), E(b * b)), q);
    std::vector<ir::Expr> source(4, E(0)), destination(4, E(0));
    source[axes.n] = destination[axes.n] = ir::Expr(vars[0]);
    source[axes.c] = channel;
    destination[axes.c] = ir::Expr(vars[1]);
    source[axes.h] = ir::Expr(vars[2]);
    destination[axes.h] = ir::Add::Make(ir::Mul::Make(ir::Expr(vars[2]), E(b)), ir::Expr(vars[3]));
    destination[axes.w] = ir::Expr(vars[4]);
    const auto out_offset = output.storage.ByteOffset(destination);
    const auto call = MakeSpeCall("spe_memcpy2d",
        {ir::Expr(input.tensor), input.ByteOffset(source), Fold(ir::Mul::Make(input.strides_elements[axes.w], E(bytes))),
         ir::Expr(output.storage.tensor), out_offset, Fold(ir::Mul::Make(output.storage.strides_elements[axes.w], E(b * bytes))),
         E(in_shape[axes.w]), E(1)},
        {ir::Expr(output.storage.tensor), out_offset},
        {{"spe.name_space", "spekernel"}, {"spe.dtype", SpeDtypeName(input.tensor->type())}});
    ir::stmt::BlockRef body({ir::stmt::Evaluate(call)});
    const std::array<int64_t, 5> extents{in_shape[axes.n], channels, in_shape[axes.h], b, b};
    for (size_t i = vars.size(); i-- > 0;) {
        body = ir::stmt::BlockRef({ir::stmt::For(vars[i], E(0), E(extents[i]), ir::ForType::Serial,
                                               ir::DeviceAPI::Host, body)});
    }
    // Atomic SPMD gives the complete output to one worker and empty regions to
    // all others. The guard dominates every pointer expression and kernel call.
    const auto nonempty = Fold(ir::Not::Make(framework::RegionIsEmpty(output.iteration_region)));
    if (!IsTrue(nonempty)) body = ir::stmt::BlockRef({ir::stmt::IfThenElse(nonempty, body)});
    return body;
}

ir::stmt::BlockRef LowerPermuteSingleAxis(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto op = invocation.op->dyn_cast<::paddle::dialect::PermuteSingleAxisOp>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(op), true,
                      ::common::errors::InvalidArgument("permute lower requires a single-axis permute"));
    const auto & operand = RequireTensorOperand(invocation, 0);
    const auto & input   = *operand.tensor;
    const auto & output  = RequireOutput(invocation, 0);
    const auto & access  = RequireOperandAccess(operand, 0);
    VerifyOperandAccess(invocation, 0, 0);
    const auto shape = LogicalShape(input);
    const auto rank = static_cast<int64_t>(shape.size());
    const auto from = NormalizeAxis(op.from(), rank);
    const auto to = NormalizeAxis(op.to(), rank);
    // Nothing below is rank-specific: the move is described by `from`/`to` and
    // every extent, stride and coordinate is read off the bound views. What the
    // rank does decide is whether the two axes form a genuine 2-D transpose,
    // and that is checked separately below. A rank-three move (a transformer's
    // head re-layout) and a rank-two one are therefore both admissible.
    PADDLE_ENFORCE_GE(rank, 2, ::common::errors::InvalidArgument("permute requires at least two axes"));
    PADDLE_ENFORCE_NE(from, to, ::common::errors::InvalidArgument("permute must move an axis"));
    // The move must be one the kernel can express; the search asks the SAME
    // question (see spe::PermuteMoveAdmissible), so a move the declarer admits
    // never lands here and gets rejected.
    if (!spe::PermuteMoveAdmissible(shape, from, to)) {
        // General axis moves are copies through the bijective descriptor.
        // The pointwise copy builder proves its contiguous suffix and uses
        // strided rows for the remaining axes; no transpose-kernel ABI is assumed.
        return CopyOperandRegion(input, output, access, invocation, 0);
    }
    const auto input_m = from < to ? from : from - 1;
    const auto input_n = from < to ? to : from;
    const auto output_axis = [&](int64_t axis) {
        const auto & mapping = access.input_axes.at(axis);
        PADDLE_ENFORCE_EQ(mapping.kind == framework::AxisAccessKind::kMapped && mapping.scale == 1 &&
                              mapping.shift == 0 && mapping.tap_count == 1, true,
                          ::common::errors::InvalidArgument("permute requires a bijective axis descriptor"));
        return static_cast<std::size_t>(mapping.output_axis);
    };
    const auto output_m = output_axis(input_m);
    const auto output_n = output_axis(input_n);
    const auto region = framework::IntersectRegions(output.iteration_region, output.defined_region);
    // This is a COMPLETE rectangle proof, not a first-row offset proof. A
    // coalesced block may cross logical rows; its linear interval stays within
    // this exact rectangle by the bijection established below.
    NormalizedPointwiseSpan coverage;
    coverage.required_guard = PointwiseRectangleGuard(output, input, access, region);
    VerifyPointwiseAccess(invocation, 0, 0, region, coverage);
    const auto bytes = input.tensor->type().bytes();
    const auto byte_stride = [bytes](const TileStorageView & view, std::size_t axis) {
        return Fold(ir::Mul::Make(view.strides_elements[axis], E(bytes)));
    };
    const auto block =
        from == rank - 1 || to == rank - 1 ?
            PermuteBlockSpecForTarget(framework::MakeTargetCapabilities(ctx.target).KernelTarget(), bytes) :
            std::nullopt;
    std::vector<ir::Expr> extents;
    for (const auto & axis : region.axes) {
        extents.push_back(axis.size);
    }
    const auto replay    = PermuteStagedReplay(ctx.external_loop_schedule);
    const auto headroom  = ctx.TcmCapacity();
    auto       canonical = DeclarePermuteSchedule(
        extents, output_m, output_n, bytes,
        input.residency == Residency::kDdr ? FeatureSource::kDdr : FeatureSource::kTcmScratch, block, headroom, replay,
        0, 0, !replay.has_value() && block && PermuteStagingAdmissible(shape, from, to, *block));
    auto decision = ctx.external_loop_schedule.value_or(LoopScheduleDecision{});
    ValidatePermuteReplay(canonical, decision);
    if (canonical.staged) {
        PADDLE_ENFORCE_EQ(IsTrue(ir::EQ::Make(input.strides_elements[input_n], E(1))) ||
                              IsTrue(ir::EQ::Make(region.axes[output_n].size, E(1))),
                          true,
                          ::common::errors::InvalidArgument("staged permute requires a contiguous input matrix row"));
        PADDLE_ENFORCE_EQ(IsTrue(ir::EQ::Make(output.storage.strides_elements[output_m], E(1))) ||
                              IsTrue(ir::EQ::Make(region.axes[output_m].size, E(1))),
                          true,
                          ::common::errors::InvalidArgument("staged permute requires a contiguous output matrix row"));
    }

    // A rank-preserving matrix frame, separate from the immutable canonical
    // cost problem. [H,W] -> [1,H*W] keeps every genuine axis name/step/order.
    // New t maps to (H_begin+t/W, W_begin+t%W). The equalities on BOTH storage
    // views reduce both addresses to base+t*stride_W; no row gap is crossed.
    auto     emission_axes  = canonical.problem.axes;
    int64_t  coalesced_axis = -1;
    ir::Expr matrix_m       = region.axes[output_m].size;
    if (canonical.staged && input_m > 0) {
        const int64_t input_prefix = input_m - 1;
        const auto    prefix       = output_axis(input_prefix);
        const auto    width        = Fold(matrix_m);
        const bool    full_width   = IsTrue(ir::EQ::Make(width, input.logical_domain.axes[input_m].size)) &&
                                IsTrue(ir::EQ::Make(width, output.storage.logical_domain.axes[output_m].size));
        const bool contiguous =
            prefix + 1 == output_m && prefix != output_n &&
            IsTrue(ir::EQ::Make(input.strides_elements[input_prefix],
                                Fold(ir::Mul::Make(width, input.strides_elements[input_m])))) &&
            IsTrue(ir::EQ::Make(output.storage.strides_elements[prefix],
                                Fold(ir::Mul::Make(width, output.storage.strides_elements[output_m]))));
        // A singleton M may carry a non-unit output stride, legal for one
        // element but not for a coalesced contiguous scatter. Keep that
        // frame, as well as unproved or pitched/partial widths, uncoalesced.
        if (full_width && contiguous && width.is_constant() && width.as_int64() > 1) {
            const int64_t full_h = shape[input_prefix], full_w = shape[input_m];
            PADDLE_ENFORCE_LE(full_h, std::numeric_limits<int64_t>::max() / full_w,
                              ::common::errors::InvalidArgument("permute coalesced extent overflows"));
            coalesced_axis = prefix;
            matrix_m       = Fold(ir::Mul::Make(region.axes[prefix].size, width));
            for (auto & axis : emission_axes) {
                if (axis.output_axis == coalesced_axis) {
                    axis.extent = E(1);
                }
                if (axis.var->name == "m_block") {
                    axis.extent = matrix_m;
                }
            }
        }
    }
    std::vector<ir::Expr> point;
    for (const auto & axis : region.axes) {
        point.push_back(axis.begin);
    }
    ir::Var m_ordinal, n_ordinal;
    for (const auto & axis : emission_axes) {
        if (axis.var->name == "m_block") {
            m_ordinal = axis.var;
            continue;
        }
        if (axis.var->name == "n_block") {
            n_ordinal = axis.var;
            continue;
        }
        const auto index = static_cast<std::size_t>(axis.output_axis);
        if (static_cast<int64_t>(index) == coalesced_axis) {
            // The retained singleton frame coordinate has one iteration and
            // steps across an entire old rectangle, not across one old row.
            const auto unit = MakeOutputAxisBlock({ E(0), E(1) }, ir::Expr(axis.var), 1);
            point[index]    = Fold(ir::Add::Make(region.axes[index].begin,
                                                 Fold(ir::Mul::Make(unit.logical_begin, region.axes[index].size))));
        } else {
            point[index] = MakeOutputAxisBlock(region.axes[index], ir::Expr(axis.var), 1).logical_begin;
        }
    }
    ir::Expr m_begin = E(0), cur_m = matrix_m, cur_n = region.axes[output_n].size;
    if (canonical.staged) {
        const auto m    = MakeOutputAxisBlock({ E(0), matrix_m }, ir::Expr(m_ordinal), block->m);
        const auto n    = MakeOutputAxisBlock(region.axes[output_n], ir::Expr(n_ordinal), block->n);
        m_begin         = m.logical_begin;
        cur_m           = m.active_count;
        cur_n           = n.active_count;
        point[output_n] = n.logical_begin;
    }
    // Keep the original logical M origin in the bound view. Flat t is an
    // address displacement justified by the full-rectangle frame proof, not
    // a fabricated logical W coordinate beyond that axis' domain.
    const auto input_point =
        framework::MapInputPoint(access, point, std::vector<ir::Expr>(rank, E(0)), std::vector<ir::Expr>(rank, E(0)));
    const auto in_offset =
        Fold(ir::Add::Make(input.ByteOffset(input_point), Fold(ir::Mul::Make(m_begin, byte_stride(input, input_m)))));
    const auto                              out_offset = Fold(ir::Add::Make(output.storage.ByteOffset(point),
                                                                            Fold(ir::Mul::Make(m_begin, byte_stride(output.storage, output_m)))));
    const std::map<std::string, ir::attr_t> attrs{
        {"spe.name_space", "spekernel"                       },
        { "spe.dtype",     SpeDtypeName(input.tensor->type())}
    };
    auto calls = canonical.problem.calls;
    if (!canonical.staged) {
        auto direct_attrs = attrs;
        if (bytes == 1) direct_attrs["spe.permute_vector_only"] = int{1};
        calls.front().call = MakeSpeCall(
            "spe_permute",
            { ir::Expr(input.tensor), in_offset,
              MakeSpeArray({ byte_stride(input, input_m), byte_stride(input, input_n) }),
              ir::Expr(output.storage.tensor), out_offset,
              MakeSpeArray({ byte_stride(output.storage, output_n), byte_stride(output.storage, output_m) }),
              MakeSpeArray({ cur_m, cur_n }), E(0) },
            { ir::Expr(output.storage.tensor), out_offset }, direct_attrs);
    } else {
        const auto a =
            MakeTempTensor(TempName(kPermuteInput, invocation.op), { E(block->buffer_bytes) }, input.tensor->type());
        const auto b =
            MakeTempTensor(TempName(kPermuteOutput, invocation.op), { E(block->buffer_bytes) }, input.tensor->type());
        const auto c =
            MakeTempTensor(TempName(kPermuteCache, invocation.op), { E(block->buffer_bytes) }, input.tensor->type());
        for (auto & call : calls) {
            if (call.id == kPermuteStageIn) {
                call.call = MakeSpeCall("spe_memcpy2d",
                                        { ir::Expr(input.tensor), in_offset, byte_stride(input, input_m), ir::Expr(a),
                                          E(0), cur_n, cur_m, cur_n },
                                        { ir::Expr(a) }, attrs);
            } else if (call.id == kPermuteTranspose) {
                call.call = MakeSpeCall("spe_permute",
                                        { ir::Expr(a), E(0), MakeSpeArray({ cur_n, E(1) }), ir::Expr(b), E(0),
                                          MakeSpeArray({ cur_m, E(1) }), MakeSpeArray({ cur_m, cur_n }), ir::Expr(c) },
                                        { ir::Expr(b), ir::Expr(c) }, attrs);
            } else if (call.id == kPermuteStageOut) {
                call.call = MakeSpeCall("spe_memcpy2d",
                                        { ir::Expr(b), E(0), cur_m, ir::Expr(output.storage.tensor), out_offset,
                                          byte_stride(output.storage, output_n), cur_n, cur_m },
                                        { ir::Expr(output.storage.tensor), out_offset }, attrs);
            } else {
                PADDLE_THROW(::common::errors::InvalidArgument("unknown permute schedule call"));
            }
        }
    }
    auto       body     = ApplyLoopSchedule(calls, emission_axes, decision);
    const auto nonempty = Fold(ir::Not::Make(framework::RegionIsEmpty(region)));
    if (IsTrue(nonempty)) return body;
    return ir::stmt::BlockRef({ ir::stmt::IfThenElse(nonempty, body) });
}

ir::stmt::BlockRef LowerFlatten(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    VerifyOpTileInvocation(invocation);
    // Bufferization owns the alias, bound Slice base and independent result
    // shape/strides. A view operation performs no data movement here.
    return ir::stmt::BlockRef(std::vector<ir::stmt::StmtRef>{});
}

ir::stmt::BlockRef LowerSplit(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    VerifyOpTileInvocation(invocation);
    RequireTensorOperand(invocation, 0);
    // Every result has its own already-bound view; no result is compacted or
    // reinterpreted in the backing tensor's logical coordinate system.
    return ir::stmt::BlockRef(std::vector<ir::stmt::StmtRef>{});
}

ir::stmt::BlockRef LowerConcat(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    VerifyOpTileInvocation(invocation);
    (void)ctx;
    const auto & output = RequireOutput(invocation, 0);
    if (output.storage.residency != Residency::kTcmScratch) {
        // Standalone DDR concat retains bufferized alias/copy effects.
        return ir::stmt::BlockRef(std::vector<ir::stmt::StmtRef>{});
    }
    const auto shape = LogicalShape(output.storage);
    const auto axis = NormalizeAxis(ReadAxisAttr(invocation.op), shape.size());
    int64_t prefix = 0;
    std::vector<ir::stmt::StmtRef> statements;
    for (uint32_t slot = 0; slot < invocation.op->num_operands(); ++slot) {
        const auto & input = *RequireTensorOperand(invocation, slot).tensor;
        const auto input_shape = LogicalShape(input);
        auto section = output;
        auto domain = output.storage.logical_domain;
        domain.axes[axis].begin = E(prefix);
        domain.axes[axis].size = E(input_shape[axis]);
        section.iteration_region = framework::IntersectRegions(output.iteration_region, domain);
        section.defined_region = framework::IntersectRegions(output.defined_region, domain);
        if (output.owned_region) section.owned_region = framework::IntersectRegions(*output.owned_region, domain);
        framework::OperandAccess access;
        for (size_t a = 0; a < shape.size(); ++a) {
            framework::AxisAccess mapped;
            mapped.output_axis = a;
            mapped.shift = a == static_cast<size_t>(axis) ? -prefix : 0;
            access.input_axes.push_back(mapped);
        }
        auto body = CopyOperandRegion(input, section, access, invocation, slot);
        for (const auto & statement : body->stmts()) statements.push_back(statement);
        prefix += input_shape[axis];
    }
    PADDLE_ENFORCE_EQ(prefix, shape[axis],
                      ::common::errors::InvalidArgument("TCM concat sections do not cover output"));
    return ir::stmt::BlockRef(statements);
}

// Copy one output stripe using true storage strides. Only the gathered source
// coordinate is indirect; all other coordinates follow the worker's live tile.
ir::stmt::BlockRef LowerGather(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void)ctx;
    ::paddle::dialect::ValidateGatherOperation(*invocation.op);
    VerifyOpTileInvocation(invocation);
    const auto & input = *RequireTensorOperand(invocation, 0).tensor;
    const auto & indices = *RequireTensorOperand(invocation, 1).tensor;
    const auto & output = RequireOutput(invocation, 0);
    const auto & out = output.storage;
    const int64_t axis = ::paddle::dialect::GatherAxis(invocation.op->attributes(), input.logical_domain.axes.size());
    const bool scalar = ::paddle::dialect::GatherIndexIsScalar(invocation.op->attributes(), LogicalShape(indices));
    const int64_t index_rank = scalar ? 0 : indices.logical_domain.axes.size();
    const int64_t rank = out.logical_domain.axes.size();
    PADDLE_ENFORCE_EQ(rank > 0 && rank == static_cast<int64_t>(input.logical_domain.axes.size()) - 1 + index_rank,
                     true, ::common::errors::InvalidArgument("Gather requires a non-scalar, schema-consistent output"));
    const auto & data_access = RequireOperandAccess(RequireTensorOperand(invocation, 0), 0);
    const auto & index_access = RequireOperandAccess(RequireTensorOperand(invocation, 1), 1);
    VerifyOperandAccess(invocation, 0, 0);
    VerifyOperandAccess(invocation, 1, 1);
    PADDLE_ENFORCE_EQ(data_access.input_axes[axis].kind, framework::AxisAccessKind::kFull,
                     ::common::errors::InvalidArgument("Gather requires its complete selected source axis"));
    const auto region = framework::IntersectRegions(output.iteration_region, out.logical_domain);
    // A worker owns a rectangular output tile. Merge its retained suffix only
    // while both bound views are physically contiguous and the index is fixed.
    // Clipped column extents must participate in the stride proof: a dense
    // tensor can still have gaps between the rows of this worker's rectangle.
    int64_t stripe_begin = rank - 1;
    ir::Expr stripe_count = region.axes.back().size;
    ir::Expr contiguous_count = E(1);
    for (int64_t d = rank; d-- > 0;) {
        const auto mapped = std::find_if(data_access.input_axes.begin(), data_access.input_axes.end(),
            [d](const framework::AxisAccess & access) {
                return access.kind == framework::AxisAccessKind::kMapped && access.output_axis == d &&
                       access.scale == 1 && access.tap_count == 1;
            });
        const bool varying_index = std::any_of(index_access.input_axes.begin(), index_access.input_axes.end(),
            [d](const framework::AxisAccess & access) {
                return access.kind == framework::AxisAccessKind::kMapped && access.output_axis == d;
            });
        if (mapped == data_access.input_axes.end() || varying_index ||
            !IsTrue(ir::EQ::Make(input.strides_elements[mapped - data_access.input_axes.begin()], contiguous_count)) ||
            !IsTrue(ir::EQ::Make(out.strides_elements[d], contiguous_count))) break;
        contiguous_count = Fold(ir::Mul::Make(contiguous_count, region.axes[d].size));
        stripe_begin = d;
        stripe_count = contiguous_count;
    }
    std::vector<ir::Var> ordinals;
    std::vector<ir::Expr> point;
    for (int64_t d = 0; d < rank; ++d) {
        if (d >= stripe_begin) point.push_back(region.axes[d].begin);
        else {
            ordinals.emplace_back("gather_o" + std::to_string(d));
            point.push_back(MakeOutputAxisBlock(region.axes[d], ir::Expr(ordinals.back()), 1).logical_begin);
        }
    }
    const std::vector<ir::Expr> zero(input.logical_domain.axes.size(), E(0));
    const auto data_point = framework::MapInputPoint(data_access, point, zero, zero);
    const std::vector<ir::Expr> izero(indices.logical_domain.axes.size(), E(0));
    const auto index_point = framework::MapInputPoint(index_access, point, izero, izero);
    const auto data_offset = input.ElemOffset(data_point);
    const auto index_offset = indices.ElemOffset(index_point);
    const auto out_offset = out.ElemOffset(point);
    ir::Expr data_step = E(0), index_step = E(0);
    for (size_t d = 0; d < data_access.input_axes.size(); ++d) {
        const auto & access = data_access.input_axes[d];
        if (access.kind == framework::AxisAccessKind::kMapped && access.output_axis == rank - 1)
            data_step = input.strides_elements[d];
    }
    for (size_t d = 0; d < index_access.input_axes.size(); ++d) {
        const auto & access = index_access.input_axes[d];
        if (access.kind == framework::AxisAccessKind::kMapped && access.output_axis == rank - 1)
            index_step = indices.strides_elements[d];
    }
    const auto call = MakeSpeCall("spe_gather",
        {ir::Add::Make(ir::Expr(input.tensor), data_offset),
         ir::Add::Make(ir::Expr(indices.tensor), index_offset),
         ir::Add::Make(ir::Expr(out.tensor), out_offset), input.logical_domain.axes[axis].size,
         input.strides_elements[axis], data_step, index_step, out.strides_elements.back(), stripe_count},
        {ir::Expr(out.tensor), out_offset},
        {{"spe.name_space", "spekernel_ext"}, {"spe.dtype", SpeDtypeName(input.tensor->type())},
         {"spe.element_bytes", input.tensor->type().bytes()}, {"spe.index_dtype", SpeDtypeName(indices.tensor->type())}});
    auto body = ir::stmt::BlockRef({ir::stmt::Evaluate(call)});
    for (int64_t d = stripe_begin; d-- > 0;) {
        body = ir::stmt::BlockRef({ir::stmt::For(ordinals[d], E(0), region.axes[d].size,
                                               ir::ForType::Serial, ir::DeviceAPI::Host, body)});
    }
    const auto active = Fold(ir::Not::Make(framework::RegionIsEmpty(region)));
    return ir::stmt::BlockRef({ir::stmt::IfThenElse(active, body)});
}

ir::stmt::BlockRef LowerGatherElements(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    ::paddle::dialect::ValidateGatherElementsOperation(*invocation.op);
    VerifyOpTileInvocation(invocation);
    const auto &  input   = *RequireTensorOperand(invocation, 0).tensor;
    const auto &  indices = *RequireTensorOperand(invocation, 1).tensor;
    const auto &  output  = RequireOutput(invocation, 0);
    const auto &  out     = output.storage;
    const int64_t rank    = static_cast<int64_t>(out.logical_domain.axes.size());
    PADDLE_ENFORCE_EQ(rank > 0 && static_cast<int64_t>(input.logical_domain.axes.size()) == rank &&
                          static_cast<int64_t>(indices.logical_domain.axes.size()) == rank,
                      true, ::common::errors::InvalidArgument("GatherElements requires matching positive ranks"));
    const int64_t axis         = ::paddle::dialect::GatherAxis(invocation.op->attributes(), rank);
    const auto &  data_access  = RequireOperandAccess(RequireTensorOperand(invocation, 0), 0);
    const auto &  index_access = RequireOperandAccess(RequireTensorOperand(invocation, 1), 1);
    VerifyOperandAccess(invocation, 0, 0);
    VerifyOperandAccess(invocation, 1, 1);
    PADDLE_ENFORCE_EQ(data_access.input_axes[axis].kind, framework::AxisAccessKind::kFull,
                      ::common::errors::InvalidArgument("GatherElements requires its complete selected source axis"));
    const auto region = framework::IntersectRegions(output.iteration_region, out.logical_domain);

    std::vector<ir::Var>  ordinals;
    std::vector<ir::Expr> point;
    for (int64_t d = 0; d < rank; ++d) {
        if (d + 1 == rank) {
            point.push_back(region.axes[d].begin);
        } else {
            ordinals.emplace_back("gather_elem_o" + std::to_string(d));
            point.push_back(MakeOutputAxisBlock(region.axes[d], ir::Expr(ordinals.back()), 1).logical_begin);
        }
    }
    const std::vector<ir::Expr> zero(static_cast<size_t>(rank), E(0));
    const auto                  data_point   = framework::MapInputPoint(data_access, point, zero, zero);
    const auto                  index_point  = framework::MapInputPoint(index_access, point, zero, zero);
    const auto                  data_offset  = input.ElemOffset(data_point);
    const auto                  index_offset = indices.ElemOffset(index_point);
    const auto                  out_offset   = out.ElemOffset(point);
    const ir::Expr              data_step    = axis == rank - 1 ? E(0) : input.strides_elements[rank - 1];
    const ir::Expr              index_step   = indices.strides_elements[rank - 1];
    const ir::Expr              output_step  = out.strides_elements[rank - 1];
    const auto                  call         = MakeSpeCall(
        "spe_gather",
        { ir::Add::Make(ir::Expr(input.tensor), data_offset),
          ir::Add::Make(ir::Expr(indices.tensor), index_offset),
          ir::Add::Make(ir::Expr(out.tensor), out_offset), input.logical_domain.axes[axis].size,
          input.strides_elements[axis], data_step, index_step, output_step, region.axes.back().size },
        { ir::Expr(out.tensor), out_offset },
        { { "spe.name_space", "spekernel_ext" },
          { "spe.dtype", SpeDtypeName(input.tensor->type()) },
          { "spe.element_bytes", input.tensor->type().bytes() },
          { "spe.index_dtype", SpeDtypeName(indices.tensor->type()) } });
    auto body = ir::stmt::BlockRef({ ir::stmt::Evaluate(call) });
    for (int64_t d = rank - 1; d-- > 0;) {
        body = ir::stmt::BlockRef(
            { ir::stmt::For(ordinals[d], E(0), region.axes[d].size, ir::ForType::Serial, ir::DeviceAPI::Host, body) });
    }
    const auto active = Fold(ir::Not::Make(framework::RegionIsEmpty(region)));
    return ir::stmt::BlockRef({ ir::stmt::IfThenElse(active, body) });
}

ir::stmt::BlockRef LowerConv2dTransposePackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void)ctx;
    const auto pack = invocation.op->dyn_cast<::paddle::dialect::Conv2dTransposeMmt4dPackWeightOp>();
    const auto & input = WholeInput(invocation, 0, true);
    const auto & output = WholeOutput(invocation);
    const auto shape = LogicalShape(input);
    PADDLE_ENFORCE_EQ(shape.size(), 4U, ::common::errors::InvalidArgument("ConvTranspose pack requires IOHW"));
    const auto call = MakeSpeCall("spe_conv2d_transpose_mmt4d_pack_weight",
        {WholeBase(input), MakeSpePackedView(WholeBase(output),ir::Expr(int64_t(0)),SpePanelViewType(SpeDtypeName(input.tensor->type()),pack.nb(),pack.kb(),pack.perm_inner())), ir::Expr(shape[0]),
         ir::Expr(::common::conv_transpose::CheckedProduct({shape[1], pack.group()}, "output channels")),
         ir::Expr(shape[2]), ir::Expr(shape[3]), ir::Expr(pack.group())}, {ir::Expr(output.tensor)},
        {{"spe.name_space", "spekernel_ext"}, {"spe.dtype", SpeDtypeName(input.tensor->type())},
         {"spe.nb", int(pack.nb())}, {"spe.kb", int(pack.kb())}, {"spe.perm_inner", pack.perm_inner() ? 1 : 0}});
    return WrapWholeOutput(invocation, call);
}

ir::stmt::BlockRef LowerConv2dPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto    pack        = invocation.op->dyn_cast<::paddle::dialect::Conv2dMmt4dPackWeightOp>();
    const auto &  input_view  = WholeInput(invocation, 0, true);
    const auto &  output_view = WholeOutput(invocation);
    const auto &  weight      = input_view.tensor;
    const auto    input_shape = LogicalShape(input_view);
    const int64_t nb          = pack.nb();
    const int64_t kb          = pack.kb();
    const bool    perm_inner  = pack.perm_inner();

    // weight is [oc, ic, kh, kw] with `ic` the PER-GROUP input channel count and
    // `oc` the FULL output channel count; packed is [g, nc, kc, nb, kb]
    // (perm_inner flips the inner tile to [kb, nb]) with K = kh*kw*ic and
    // nc/kc per group -- see conv_group.h.
    PADDLE_ENFORCE_EQ(input_shape.size(), 4U,
                      ::common::errors::InvalidArgument("conv2d weight must be rank-4 [oc,ic,kh,kw]"));
    const int64_t     ic      = input_shape[1];
    const int64_t     kh      = input_shape[2];
    const int64_t     kw      = input_shape[3];
    const int64_t     oc      = input_shape[0];
    const int64_t     group = pack.group();
    const int64_t     ocg =
        ResolveConvGroupOutputChannels(oc, group, "pd_op.conv2d_mmt4d_pack_weight");
    const int64_t     nc = (ocg + nb - 1) / nb;
    const std::string dtype = SpeDtypeName(weight->type());
    const int64_t     ic_expand = pack.ic_expand();
    const int64_t     kw_expand = pack.kw_expand();
    PADDLE_ENFORCE_EQ((ic_expand == 0) == (kw_expand == 0), true,
                      ::common::errors::InvalidArgument("ic_expand and kw_expand must be set together"));
    // The expanded fused im2col pack is a group-1 algorithm; its zero-extended
    // reduction domain has no per-group form.
    PADDLE_ENFORCE_EQ(ic_expand == 0 || group == 1, true,
                      ::common::errors::InvalidArgument(
                          "pd_op.conv2d_mmt4d_pack_weight expansion requires group == 1"));
    // The packed view is the op's own result type; a mismatch means the op and
    // its consumer disagree on the group blocking.
    const auto output_shape = LogicalShape(output_view);
    PADDLE_ENFORCE_EQ(output_shape.size(), 5U,
                      ::common::errors::InvalidArgument("grouped mmt4d packed weight must be rank-5 [g,nc,kc,..]"));
    PADDLE_ENFORCE_EQ(output_shape[0], group, ::common::errors::InvalidArgument("packed weight group mismatch"));
    PADDLE_ENFORCE_EQ(output_shape[1], nc, ::common::errors::InvalidArgument("packed weight NC mismatch"));

    const std::map<std::string, ir::attr_t> attrs = {
        { "spe.name_space", "spekernel_ext" },
        { "spe.dtype",       dtype                },
        { "spe.nb",          static_cast<int>(nb) },
        { "spe.kb",          static_cast<int>(kb) },
        { "spe.perm_inner",  perm_inner ? 1 : 0   }
    };

    // spe_conv2d_mmt4d_pack_weight<Dst>(weight, packed, ic, kh,
    // kw, oc, nc_start, nc_count, pad): packs the whole weight in one call
    // (nc_start=0, nc_count=nc). `oc` is the m-tail zero-pad guard — the last
    // row block's padding rows must not read past the [oc, ic, kh, kw] weight.
    // Geometry rides as call attrs; weight/packed are tensor refs.
    //
    // The expanded variant keeps the SAME source operand — it reads the
    // original [oc, ic, kh, kw] initializer and zero-fills the added reduction
    // lanes (ic -> ic_expand, kw -> kw_expand) while packing. That is what lets
    // the im2col side use the IME2 x8 fused pack, whose reduction domain is
    // fixed at channel_align channels and an aligned kernel width.
    ir::Expr call;
    if (ic_expand == 0) {
        call = MakeSpeCall("spe_conv2d_mmt4d_pack_weight",
                           {
                               WholeBase(input_view), MakeSpePackedView(WholeBase(output_view),ir::Expr(int64_t(0)),SpePanelViewType(dtype,nb,kb,perm_inner)), ir::Expr(ic), ir::Expr(kh),
                               ir::Expr(kw), ir::Expr(oc), ir::Expr(group), ir::Expr(int64_t(0)), ir::Expr(nc),
                               MakeSpePadNull()
    },
                           { ir::Expr(output_view.tensor) }, attrs);
    } else {
        call = MakeSpeCall("spe_conv2d_expand_mmt4d_pack_weight",
                           {
                               WholeBase(input_view), MakeSpePackedView(WholeBase(output_view),ir::Expr(int64_t(0)),SpePanelViewType(dtype,nb,kb,perm_inner)), ir::Expr(ic), ir::Expr(ic_expand),
                               ir::Expr(kh), ir::Expr(kw), ir::Expr(kw_expand), ir::Expr(oc),
                               ir::Expr(int64_t(0)), ir::Expr(nc), MakeSpePadNull()
    },
                           { ir::Expr(output_view.tensor) }, attrs);
    }
    return WrapWholeOutput(invocation, call);
}

ir::stmt::BlockRef LowerConv2dDirectPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto    pack        = invocation.op->dyn_cast<::paddle::dialect::Conv2dDirectPackWeightOp>();
    const auto &  input_view  = WholeInput(invocation, 0, true);
    const auto &  output_view = WholeOutput(invocation);
    const auto &  weight      = input_view.tensor;
    const auto    input_shape = LogicalShape(input_view);
    const int64_t nb          = pack.nb();
    const int64_t kb          = pack.kb();

    // weight is [oc, ic, kh, kw] with `ic` the PER-GROUP input channel count and
    // `oc` the FULL output channel count; packed is [g, nc, kc, kh, kw, nb, kb]
    // with kc = ceil(ic/kb) (direct conv keeps kh/kw as independent sliding
    // dims, so its reduction axis is k = ic — see LowerConv2dDirect) and nc/kc
    // per group — see conv_group.h.
    PADDLE_ENFORCE_EQ(input_shape.size(), 4U,
                      ::common::errors::InvalidArgument("conv2d weight must be rank-4 [oc,ic,kh,kw]"));
    const int64_t     oc    = input_shape[0];
    const int64_t     ic    = input_shape[1];
    const int64_t     kh    = input_shape[2];
    const int64_t     kw    = input_shape[3];
    const int64_t     group = pack.group();
    const int64_t     ocg =
        ResolveConvGroupOutputChannels(oc, group, "pd_op.conv2d_direct_pack_weight");
    const int64_t     nc    = (ocg + nb - 1) / nb;
    const std::string dtype = SpeDtypeName(weight->type());
    // The packed view is the op's own result type; a mismatch means the op and
    // its consumer disagree on the group blocking.
    const auto output_shape = LogicalShape(output_view);
    PADDLE_ENFORCE_EQ(output_shape.size(), 7U,
                      ::common::errors::InvalidArgument("direct packed weight must be rank-7 [g,nc,kc,kh,kw,nb,kb]"));
    PADDLE_ENFORCE_EQ(output_shape[0], group, ::common::errors::InvalidArgument("packed weight group mismatch"));
    PADDLE_ENFORCE_EQ(output_shape[1], nc, ::common::errors::InvalidArgument("packed weight NC mismatch"));

    // spe_direct_conv2d_pack_weight<Dst>(weight, packed, oc, ic, kh, kw,
    // group, nc_start, nc_count): packs the whole weight in one call
    // (nc_start=0, nc_count=nc). Geometry rides as call attrs.
    const ir::Expr call =
        MakeSpeCall("spe_direct_conv2d_pack_weight",
                    {
                        WholeBase(input_view), MakeSpePackedView(WholeBase(output_view),ir::Expr(int64_t(0)),SpePanelViewType(dtype,nb,kb,false)), ir::Expr(oc), ir::Expr(ic), ir::Expr(kh),
                        ir::Expr(kw), ir::Expr(group), ir::Expr(int64_t(0)), ir::Expr(nc), MakeSpePadNull()
    },
                    { ir::Expr(output_view.tensor) },
                    { { "spe.name_space", "spekernel_ext" },
                      { "spe.dtype", dtype },
                      { "spe.nb", static_cast<int>(nb) },
                      { "spe.kb", static_cast<int>(kb) } });
    return WrapWholeOutput(invocation, call);
}

ir::stmt::BlockRef LowerMatmulPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto    pack              = invocation.op->dyn_cast<::paddle::dialect::MatmulMmt4dPackWeightOp>();
    const auto &  input_view        = WholeInput(invocation, 0, false);
    const auto &  output_view       = WholeOutput(invocation);
    const auto &  rhs               = input_view.tensor;
    const auto    input_shape       = LogicalShape(input_view);
    const int64_t nb                = pack.nb();
    const int64_t kb                = pack.kb();
    const bool    transB       = pack.transB();
    // The mmt4d kernel that consumes this packed rhs wants either [nc,kc,nb,kb]
    // (spe_mmt4d) or [nc,kc,kb,nb] (spe_mmt4d_transb); `pack.perm_inner()`
    // carries which, as decided by DecideInnerTileMMT4D.
    const bool    kernel_perm_inner = pack.perm_inner();

    // rhs is [k,n] (transB=false) or [n,k] (transB=true); packed is [nc,kc,nb,kb]
    // with nc = ceil(n/nb), kc = ceil(k/kb) — exactly the mmt4d rhs layout.
    PADDLE_ENFORCE_EQ(input_shape.size(), 2U,
                      ::common::errors::InvalidArgument("matmul rhs must be rank-2 [k,n] / [n,k]"));
    const int64_t     dim0  = input_shape[0];
    const int64_t     dim1  = input_shape[1];
    const int64_t     k     = transB ? dim1 : dim0;
    const int64_t     n     = transB ? dim0 : dim1;
    const int64_t     nc    = (n + nb - 1) / nb;
    const int64_t     kc    = (k + kb - 1) / kb;
    const std::string dtype = SpeDtypeName(rhs->type());

    // spe_pack's template mb/nb are the FIRST/SECOND block dims of its [m,n]
    // input. The rhs is ALWAYS packed through its [n,k] view, i.e.
    // (pack_mb, pack_nb) = (nb, kb): that is the block pair spine-kernel
    // instantiates for weight packing (e.g. fp32 has {32,8} but no {8,32}).
    //
    // A transB=false rhs is laid out [k,n], yet spe_pack indexes purely as
    // `src + m_idx*in_stride[0] + n_idx*in_stride[1]`, so reading it as its
    // transpose costs nothing — just SWAP the two stride components. This keeps
    // one pack parameterization for both rhs layouts.
    //
    // With the [n,k] view: perm_outer=false yields outer [n//nb, k//kb] =
    // [nc,kc]; perm_inner then selects the inner pair, [nb,kb] for spe_mmt4d or
    // [kb,nb] for spe_mmt4d_transb — exactly `kernel_perm_inner`.
    const int64_t elem_bytes = rhs->type().bytes();
    const int64_t pack_mb    = nb;  // first block dim (m dir == N axis)
    const int64_t pack_nb    = kb;  // second block dim (n dir == K axis)
    const int64_t in_rows    = n;
    const int64_t in_cols    = k;
    const int64_t in_stride0 = Constant(Fold(ir::Mul::Make(input_view.strides_elements[transB ? 0 : 1], E(elem_bytes))),
                                        "matmul pack stride must be static");  // step along N
    const int64_t in_stride1 = Constant(Fold(ir::Mul::Make(input_view.strides_elements[transB ? 1 : 0], E(elem_bytes))),
                                        "matmul pack stride must be static");  // step along K
    const bool    perm_inner = kernel_perm_inner;
    const bool    perm_outer = false;

    const ir::Expr call = MakeSpeCall(
        "spe_pack_v2",
        {
            MakeSpePackedView(WholeBase(input_view), ir::Expr(int64_t(0)), SpePackInViewType(elem_bytes)),
            MakeSpeArray({ ir::Expr(in_stride0), ir::Expr(in_stride1) }),
            MakeSpePackedView(WholeBase(output_view), ir::Expr(int64_t(0)),
                              SpePackOutViewType(elem_bytes, pack_mb, pack_nb, perm_inner, perm_outer)),
            MakeSpeArray({ ir::Expr(kc * pack_mb * pack_nb * elem_bytes), ir::Expr(pack_mb * pack_nb * elem_bytes) }),
            MakeSpeArray({ ir::Expr(in_rows), ir::Expr(in_cols) }),
            MakeSpeArray({ ir::Expr(nc), ir::Expr(kc) }),
            MakeSpePadZero()
        },
        { ir::Expr(output_view.tensor) },
        { { "spe.name_space", "spekernel" },
          { "spe.dtype", dtype },
          { "spe.mb", static_cast<int>(pack_mb) },
          { "spe.kb", static_cast<int>(pack_nb) },
          { "spe.perm_inner", perm_inner ? 1 : 0 },
          { "spe.perm_outer", perm_outer ? 1 : 0 } });
    return WrapWholeOutput(invocation, call);
}

ir::stmt::BlockRef LowerConv2dDwPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto    pack         = invocation.op->dyn_cast<::paddle::dialect::Conv2dDwPackWeightOp>();
    const auto &  input_view   = WholeInput(invocation, 0, true);
    const auto &  output_view  = WholeOutput(invocation);
    const auto &  weight       = input_view.tensor;
    const auto    input_shape  = LogicalShape(input_view);
    const auto    output_shape = LogicalShape(output_view);
    const int64_t nb           = pack.nb();

    // weight is [ic, kh, kw] or [ic, 1, kh, kw]; packed is [nc, kh, kw, nb].
    PADDLE_ENFORCE_EQ(input_shape.size() == 3U || input_shape.size() == 4U, true,
                      ::common::errors::InvalidArgument("depthwise weight must be [ic,kh,kw] or [ic,1,kh,kw]"));
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("dw pack nb must be positive"));
    const bool    has_ic1 = input_shape.size() == 4U;
    const int64_t ic      = input_shape[0];
    const int64_t kh      = input_shape[has_ic1 ? 2 : 1];
    const int64_t kw      = input_shape[has_ic1 ? 3 : 2];
    const int64_t nc      = (ic + nb - 1) / nb;
    PADDLE_ENFORCE_EQ(output_shape.size(), 4U,
                      ::common::errors::InvalidArgument("depthwise packed weight must be [nc,kh,kw,nb]"));
    PADDLE_ENFORCE_EQ(output_shape[0], nc, ::common::errors::InvalidArgument("depthwise packed weight NC mismatch"));
    PADDLE_ENFORCE_EQ(output_shape[1], kh, ::common::errors::InvalidArgument("depthwise packed weight KH mismatch"));
    PADDLE_ENFORCE_EQ(output_shape[2], kw, ::common::errors::InvalidArgument("depthwise packed weight KW mismatch"));
    PADDLE_ENFORCE_EQ(output_shape[3], nb, ::common::errors::InvalidArgument("depthwise packed weight NB mismatch"));
    const std::string dtype = SpeDtypeName(weight->type());

    const ir::Expr call = MakeSpeCall(
        "spe_conv2d_dw_pack_weight",
        {
            WholeBase(input_view), WholeBase(output_view), ir::Expr(ic), ir::Expr(kh), ir::Expr(kw), ir::Expr(nb)
    },
        { ir::Expr(output_view.tensor) }, { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype } });
    return WrapWholeOutput(invocation, call);
}

ir::stmt::BlockRef LowerConv2dGdwPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto    pack         = invocation.op->dyn_cast<::paddle::dialect::Conv2dGdwPackWeightOp>();
    const auto &  input_view   = WholeInput(invocation, 0, true);
    const auto &  output_view  = WholeOutput(invocation);
    const auto &  weight       = input_view.tensor;
    const auto    input_shape  = LogicalShape(input_view);
    const auto    output_shape = LogicalShape(output_view);
    const int64_t nb           = pack.nb();
    const int64_t mult         = pack.multiplier();

    PADDLE_ENFORCE_EQ((input_shape.size() == 3U || input_shape.size() == 4U) && input_shape[1] == 1, true,
                      ::common::errors::InvalidArgument(
                          "grouped depthwise weight must be [oc,1,kh,kw] or [oc,1,kw]"));
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("gdw pack nb must be positive"));
    PADDLE_ENFORCE_EQ(mult == 2 || mult == 4, true,
                      ::common::errors::InvalidArgument("gdw pack multiplier must be 2 or 4"));
    PADDLE_ENFORCE_EQ(input_shape[0] > 0 && input_shape[0] % mult == 0, true,
                      ::common::errors::InvalidArgument("gdw weight oc must be positive and divisible by multiplier"));
    const int64_t ic = input_shape[0] / mult;
    const int64_t kh = input_shape.size() == 4U ? input_shape[2] : 1;
    const int64_t kw = input_shape.back();
    const int64_t              nc = (ic + nb - 1) / nb;
    const std::vector<int64_t> expected_output_shape{ nc, kh, kw, mult, nb };
    PADDLE_ENFORCE_EQ(output_shape == expected_output_shape, true,
                      ::common::errors::InvalidArgument("grouped depthwise packed weight must be [nc,kh,kw,m,nb]"));
    const std::string dtype = SpeDtypeName(weight->type());

    const ir::Expr call = MakeSpeCall(
        "spe_conv2d_gdw_pack_weight",
        { WholeBase(input_view), WholeBase(output_view), ir::Expr(ic), ir::Expr(kh), ir::Expr(kw), ir::Expr(nb),
          ir::Expr(mult) },
        { ir::Expr(output_view.tensor) }, { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype } });
    return WrapWholeOutput(invocation, call);
}

ir::stmt::BlockRef LowerCast(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto & operand   = RequireTensorOperand(invocation, 0);
    const auto & input     = *operand.tensor;
    const auto & output    = RequireOutput(invocation, 0);
    const auto & access    = RequireOperandAccess(operand, 0);
    const auto rectangle = MakePointwise2DLoopNest(output, { { &input, &access } }, "cast_axis_");
    auto in_span = NormalizePointwiseSpan(input, access, rectangle.loop.output_block, rectangle.column_begin);
    in_span.required_guard = rectangle.inputs[0].required_guard;
    VerifyPointwiseAccess(invocation, 0, 0, rectangle.covered_block, in_span);
    const auto in_bytes = input.tensor->type().bytes();
    const auto out_bytes = output.storage.tensor->type().bytes();
    const auto in_offset = Fold(ir::Mul::Make(rectangle.inputs[0].element_offset, E(in_bytes)));
    const auto out_offset = Fold(ir::Mul::Make(rectangle.output.element_offset, E(out_bytes)));
    const auto call = MakeSpeCall("spe_cast_2d",
        { ir::Expr(input.tensor), in_offset,
          Fold(ir::Mul::Make(rectangle.inputs[0].row_stride_elements, E(in_bytes))),
          ir::Expr(output.storage.tensor), out_offset,
          Fold(ir::Mul::Make(rectangle.output.row_stride_elements, E(out_bytes))),
          rectangle.output.rows, rectangle.output.cols },
        { ir::Expr(output.storage.tensor), out_offset },
        { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", SpeDtypeName(input.tensor->type()) },
          { "spe.out_dtype", SpeDtypeName(output.storage.tensor->type()) } });
    return WrapPointwiseLoopNest(rectangle.loop, ir::stmt::BlockRef({ ir::stmt::Evaluate(call) }));
}

ir::stmt::BlockRef LowerStorageCopy(const TileStorageView &     source,
                                    const TileOutput &          destination,
                                    const TileLoweringContext & ctx) {
    (void) ctx;
    PADDLE_ENFORCE_EQ(LogicalShape(source) == LogicalShape(destination.storage), true,
                      ::common::errors::InvalidArgument("storage copy requires equal logical endpoint shapes"));
    framework::OperandAccess identity;
    for (std::size_t axis = 0; axis < source.logical_domain.axes.size(); ++axis) {
        identity.input_axes.push_back({ framework::AxisAccessKind::kMapped, static_cast<int64_t>(axis), 1, 0, 1, 1 });
    }
    return CopyRegion(source, destination, identity);
}

PartitionedCopy LowerWorkerPartitionedStorageCopy(const TileStorageView &     source,
                                                  const TileOutput &          destination,
                                                  const TileLoweringContext & ctx,
                                                  const CopyWorkerPartition & partition) {
    (void) ctx;
    PADDLE_ENFORCE_EQ(LogicalShape(source) == LogicalShape(destination.storage), true,
                      ::common::errors::InvalidArgument("storage copy requires equal logical endpoint shapes"));
    framework::OperandAccess identity;
    for (std::size_t axis = 0; axis < source.logical_domain.axes.size(); ++axis) {
        identity.input_axes.push_back({ framework::AxisAccessKind::kMapped, static_cast<int64_t>(axis), 1, 0, 1, 1 });
    }
    PartitionedCopy result;
    result.body = CopyRegion(source, destination, identity, nullptr, 0, &partition, &result.worker_partitioned);
    return result;
}

ir::stmt::BlockRef LowerCopy(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto & operand = RequireTensorOperand(invocation, 0);
    return CopyRegion(*operand.tensor, RequireOutput(invocation, 0), RequireOperandAccess(operand, 0), &invocation, 0);
}

namespace {
template <typename Word> std::vector<ir::Expr> LiteralWords(const std::vector<uint8_t> & bytes) {
    std::vector<ir::Expr> words;
    words.reserve(bytes.size() / sizeof(Word));
    for (size_t offset = 0; offset < bytes.size(); offset += sizeof(Word)) {
        Word word;
        std::memcpy(&word, bytes.data() + offset, sizeof(word));
        words.emplace_back(word);
    }
    return words;
}

ir::Expr LiteralArrayPointer(const ::paddle::dialect::AssignValueData & literal) {
    std::vector<ir::Expr> words;
    switch (literal.element_bytes) {
        case 1: words = LiteralWords<uint8_t>(literal.bytes); break;
        case 2: words = LiteralWords<uint16_t>(literal.bytes); break;
        case 4: words = LiteralWords<uint32_t>(literal.bytes); break;
        case 8: words = LiteralWords<uint64_t>(literal.bytes); break;
        default: PADDLE_THROW(::common::errors::InvalidArgument("Unsupported assign_value element width"));
    }
    return ir::Call::Make(common::Void(), "spe_array", std::move(words), {}, ir::CallType::CINN,
                          ir::FunctionRef(), 0,
                          { { "spe.array_element_type", "uint" + std::to_string(literal.element_bytes * 8) + "_t" },
                            { "spe.array_decay", true }, { "spe.array_static", true } });
}
}  // namespace

ir::stmt::BlockRef LowerAssignValue(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto literal = ::paddle::dialect::ReadAssignValueData(*invocation.op);
    PADDLE_ENFORCE_GT(literal.count, 0,
                      ::common::errors::InvalidArgument("TileCompiler assign_value requires positive tensor extents"));
    const auto & output = WholeOutput(invocation);
    PADDLE_ENFORCE_EQ(literal.element_bytes, static_cast<size_t>(output.tensor->type().bytes()),
                      ::common::errors::InvalidArgument("assign_value lowering changed the literal's element width"));
    const auto values = LiteralArrayPointer(literal);
    if (literal.bytes.size() == literal.element_bytes) {
        return WrapWholeOutput(invocation,
            MakeSpeCall("spe_fill_n", { WholeBase(output), DomainCount(output), values }, { ir::Expr(output.tensor) },
                        { { "spe.name_space", "spekernel" },
                          { "spe.element_bytes", static_cast<int>(literal.element_bytes) } }));
    }
    PADDLE_ENFORCE_LE(literal.bytes.size(), static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                      ::common::errors::InvalidArgument("assign_value payload exceeds SPE byte count"));
    const auto call = MakeSpeCall("spe_memcpy", { WholeBase(output), values, ir::Expr(static_cast<int64_t>(literal.bytes.size())) },
                                  { ir::Expr(output.tensor) }, { { "spe.name_space", "spekernel" } });
    return WrapWholeOutput(invocation, call);
}

}  // namespace cinn::hlir::spe
