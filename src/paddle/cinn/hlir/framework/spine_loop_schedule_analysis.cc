// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/framework/spine_loop_schedule_analysis.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/cinn/common/type.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "spe_kernel_ext.h"

namespace cinn::hlir::framework {
namespace {

// Full static shape of a value in element counts (empty value -> empty shape).
std::vector<int64_t> ValueShape(const ::pir::Value & value) {
    if (!value) {
        return {};
    }
    const auto tensor_type = value.type().dyn_cast<::pir::DenseTensorType>();
    if (!tensor_type) {
        return {};
    }
    auto shape = ReadLogicalShape(value);
    if (shape.empty()) {
        shape.push_back(1);
    }
    return shape;
}

// Element size in bytes of a value's dtype (0 when undecidable).
int64_t ValueElemBytes(const ::pir::Value & value) {
    if (!value) {
        return 0;
    }
    const auto tensor_type = value.type().dyn_cast<::pir::DenseTensorType>();
    if (!tensor_type) {
        return 0;
    }
    return pir::CompatibleInfo::ConvertIRType(tensor_type.dtype()).bytes();
}

// The physical-axis-order symbolic-free extent fed to the shared declarer. The
// nominal tile shape keeps the FULL extent on every untiled axis (the channel
// axis is never SPMD-tiled for the conv family) and the nominal tile on tiled
// spatial axes — a constant, which matches the group-local scratch output the
// search is simulating (a fused intermediate whose materialized capacity is its
// static shape, hence constant, hence macro-steppable by SolveLoopSchedule).
std::vector<ir::Expr> NominalExtent(const OperationTilePlan & plan) {
    const auto shape = BuildNominalTileShape(plan);
    std::vector<ir::Expr> extent;
    extent.reserve(shape.size());
    for (int64_t d : shape) {
        extent.emplace_back(d);
    }
    return extent;
}

// The whole-set level-A residency the prepared path would hold: the sum of the
// prepare candidates' resident bytes (weight + bias + whole-read scalar
// operands — a misaligned-OC bias in its padded layout). The conv declarers'
// weight_full_fits rule prices THIS set against the capacity — the exact bytes
// the group_prepare segment's buffers occupy when prepared.
int64_t StagedConstantBytes(const ::pir::Operation & op, const OperationTilePlan & plan) {
    int64_t staged = 0;
    for (const auto & candidate : GetSpmdTempBufferInterface(pir::CompatibleInfo::OpName(op))
                                      ->GetPrepareCandidates(BuildNominalTileShape(plan), op)) {
        staged += candidate.resident_bytes;
    }
    return staged;
}

void AddWindowFeatureRead(spe::LoopScheduleProblem * problem, spe::FeatureSource source, int64_t numel) {
    for (auto & call : problem->calls) {
        if (call.id != spe::kCallCompute) {
            continue;
        }
        // Window pooling folds rows and columns into one row-table call.
        spe::ExternalReadAccess access{ numel, {ir::Var("h"), ir::Var("wi")} };
        if (source == spe::FeatureSource::kTcmScratch) {
            call.tcm_tensor_reads.push_back(std::move(access));
        } else {
            call.ddr_reads.push_back(std::move(access));
        }
        return;
    }
}

}  // namespace

std::optional<DeclaredSchedule> DeclareLoopSchedule(const ::pir::Operation &          op,
                                                    const OperationTilePlan &         plan,
                                                    std::optional<spe::FeatureSource> feature_source,
                                                    std::size_t                       prepare_capacity,
                                                    std::size_t                       schedule_headroom,
                                                    backends::SpeKernelTarget                          target_arch,
                                                    const std::vector<int64_t> *      output_halo_before,
                                                    const std::vector<int64_t> *      output_halo_after) {
    const auto nominal_extent = BuildNominalTileShape(plan);
    const std::vector<ir::Expr> extent     = NominalExtent(plan);
    const int64_t               elem_bytes = ValueElemBytes(op.operand_source(0));
    if (elem_bytes <= 0) {
        return std::nullopt;
    }

    if (const auto permute = op.dyn_cast<::paddle::dialect::PermuteSingleAxisOp>()) {
        const int64_t rank = extent.size();
        const int64_t from = permute.from() < 0 ? permute.from() + rank : permute.from();
        const int64_t to   = permute.to() < 0 ? permute.to() + rank : permute.to();
        // The admissibility question is the lowering's, asked once in spe:: so
        // the two can never disagree about which moves exist.
        if (!spe::PermuteMoveAdmissible(ValueShape(op.operand_source(0)), from, to)) {
            return std::nullopt;
        }
        const int64_t input_m     = from < to ? from : from - 1;
        const int64_t input_n     = from < to ? to : from;
        const auto    output_axis = [&](int64_t axis) {
            if (axis == from) {
                return to;
            }
            if (from < to && axis > from && axis <= to) {
                return axis - 1;
            }
            if (from > to && axis >= to && axis < from) {
                return axis + 1;
            }
            return axis;
        };
        // Both contiguous matrix dimensions are last storage axes in this case.
        const auto block =
            from == rank - 1 || to == rank - 1 ? spe::PermuteBlockSpecForTarget(target_arch, elem_bytes) : std::nullopt;
        const auto matrix_halo = [&](int64_t axis) {
            for (const auto * halo : { output_halo_before, output_halo_after }) {
                PADDLE_ENFORCE_EQ(!halo || halo->size() == extent.size(), true,
                                  ::common::errors::InvalidArgument("permute output halo rank mismatch"));
            }
            const int64_t before = output_halo_before ? output_halo_before->at(axis) : 0;
            const int64_t after = output_halo_after ? output_halo_after->at(axis) : 0;
            PADDLE_ENFORCE_EQ(before >= 0 && after >= 0, true,
                              ::common::errors::InvalidArgument("permute output halo must be nonnegative"));
            PADDLE_ENFORCE_LE(before, std::numeric_limits<int64_t>::max() - after,
                              ::common::errors::InvalidArgument("permute output halo overflows"));
            return before + after;
        };
        auto decl =
            spe::DeclarePermuteSchedule(extent, output_axis(input_m), output_axis(input_n), elem_bytes,
                                        feature_source.value_or(spe::FeatureSource::kDdr), block, schedule_headroom,
                                        std::nullopt, matrix_halo(output_axis(input_m)), matrix_halo(output_axis(input_n)),
                                        block && spe::PermuteStagingAdmissible(ValueShape(op.operand_source(0)), from, to, *block));
        DeclaredSchedule result{ std::move(decl.problem), {} };
        result.scheduled_read_operands = { 0 };
        return result;
    }

    if (const auto conv = op.dyn_cast<::paddle::dialect::Conv2dTransposeMmt4dOp>()) {
        PADDLE_ENFORCE_EQ(feature_source != spe::FeatureSource::kTcmScratch, true,
                          ::common::errors::InvalidArgument("ConvTranspose requires a complete DDR feature boundary"));
        auto decl = spe::DeclareConv2dTransposeMmt4dSchedule(conv,
            ValueShape(op.operand_source(0)).at(3) / conv.group(), extent, nominal_extent, elem_bytes);
        DeclaredSchedule result{std::move(decl.problem), {}};
        result.scheduled_read_operands = {0, 1, 2, 3, 4};
        if (conv.quantized()) {
            using CT = ::paddle::dialect::Conv2dTransposeMmt4dOp;
            for (auto slot : {CT::kScale, CT::kCorrection, CT::kInputZp, CT::kOutputZp}) {
                result.scheduled_read_operands.push_back(slot);
            }
        }
        return result;
    }
    if (op.isa<::paddle::dialect::Conv2dIm2colMmt4dOp>() || op.isa<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>()) {
        const auto in_shape = ValueShape(op.operand_source(0));
        const auto format   = op.isa<::paddle::dialect::Conv2dIm2colMmt4dOp>()
                                  ? op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dOp>().data_format()
                                  : op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>().data_format();
        const auto ax       = spe::LayoutAxes::From(format);
        const int  c_axis   = ax.c;
        if (in_shape.size() <= static_cast<std::size_t>(c_axis)) {
            return std::nullopt;
        }
        // Two-step declare: the first call derives the whole-weight capacity
        // rule under `prepare_capacity`; when it (and stage_rhs) says the
        // weight is whole-staged, the search's problem is re-declared with
        // weight_prepared so the solved facts carry no weight copy / footprint.
        // The SAME rule runs in DerivePreparePlan for the execution side — one
        // definition.
        //
        // Expose BOTH the four-axis problem (primary, minimal fallback
        // footprint) and, when structurally legal, the 2D full-window
        // materialized problem as budget-independent candidates. That lets
        // SolveLoopScheduleCandidates arbitrate 2D materialization against the
        // actual `operation_budget` instead of gating it on `prepare_capacity`
        // (which is 0 whenever whole-weight preparation is disabled, e.g. on
        // OC-split tiles or partial prepare thresholds).
        const int64_t staged         = StagedConstantBytes(op, plan);
        const bool    feature_in_tcm = feature_source == spe::FeatureSource::kTcmScratch;
        const int64_t group_ic       = in_shape[c_axis] / ReadOperationConvGroup(op);
        auto          decl           = spe::DeclareConv2dIm2colMmt4dSchedule(
            op, group_ic, extent, nominal_extent, elem_bytes, prepare_capacity, staged,
            /*weight_prepared=*/false, feature_in_tcm, /*a_materialized_replay=*/false, output_halo_before,
            output_halo_after);
        bool prepared = false;
        if (decl.stage_rhs && decl.weight_full_fits) {
            decl = spe::DeclareConv2dIm2colMmt4dSchedule(
                op, group_ic, extent, nominal_extent, elem_bytes, prepare_capacity, staged,
                /*weight_prepared=*/true, feature_in_tcm, /*a_materialized_replay=*/false, output_halo_before,
                output_halo_after);
            prepared = true;
        }
        DeclaredSchedule result{ std::move(decl.problem), {} };
        const int64_t    halo_h =
            (output_halo_before && output_halo_after && static_cast<std::size_t>(ax.h) < output_halo_before->size())
                ? (*output_halo_before)[ax.h] + (*output_halo_after)[ax.h]
                : 0;
        const int64_t    halo_w =
            (output_halo_before && output_halo_after && static_cast<std::size_t>(ax.w) < output_halo_before->size())
                ? (*output_halo_before)[ax.w] + (*output_halo_after)[ax.w]
                : 0;
        const bool can_materialize =
            nominal_extent[ax.n] == 1 &&
            (!decl.is_1x1_s1 ||
             (halo_w == 0 &&
              (nominal_extent[ax.h] + halo_h == 1 ||
               (static_cast<std::size_t>(ax.w) < in_shape.size() && nominal_extent[ax.w] == in_shape[ax.w]))));
        if (can_materialize) {
            result.alternatives.push_back(spe::DeclareConv2dIm2colMmt4dSchedule(
                                              op, group_ic, extent, nominal_extent, elem_bytes, prepare_capacity,
                                              staged, prepared, feature_in_tcm, /*a_materialized_replay=*/true,
                                              output_halo_before, output_halo_after)
                                              .problem);
        }
        result.scheduled_read_operands = { 0 };
        if (prepared) {
            result.setup_tcm_write_bytes = staged;
        } else {
            result.scheduled_read_operands.push_back(1);
            result.scheduled_read_operands.push_back(2);
            if (op.HasAttribute("precision") && op.attribute("precision").dyn_cast<::pir::StrAttribute>().AsString() == "int8") {
                result.scheduled_read_operands.push_back(6);
                if (op.operand_source(7)) result.scheduled_read_operands.push_back(7);
            }
        }
        return result;
    }
    if (const auto expand = op.dyn_cast<::paddle::dialect::Conv2dExpandIm2colMmt4dOp>()) {
        const auto in_shape = ValueShape(op.operand_source(0));
        const int  c_axis   = spe::LayoutAxes::From(expand.data_format()).c;
        if (in_shape.size() <= static_cast<std::size_t>(c_axis)) {
            return std::nullopt;
        }
        const int64_t staged = StagedConstantBytes(op, plan);
        auto          decl   = spe::DeclareConv2dExpandIm2colMmt4dSchedule(
            expand, in_shape[c_axis], extent, nominal_extent, elem_bytes, prepare_capacity, staged,
            /*weight_prepared=*/false, feature_source == spe::FeatureSource::kTcmScratch);
        bool prepared = false;
        if (decl.weight_full_fits) {
            decl = spe::DeclareConv2dExpandIm2colMmt4dSchedule(
                expand, in_shape[c_axis], extent, nominal_extent, elem_bytes, prepare_capacity, staged,
                /*weight_prepared=*/true, feature_source == spe::FeatureSource::kTcmScratch);
            prepared = true;
        }
        DeclaredSchedule result{ decl.problem, {} };
        result.scheduled_read_operands = { 0 };
        if (prepared) {
            result.setup_tcm_write_bytes = staged;
        } else {
            result.scheduled_read_operands.push_back(1);
            result.scheduled_read_operands.push_back(2);
            if (op.HasAttribute("precision") &&
                op.attribute("precision").dyn_cast<::pir::StrAttribute>().AsString() == "int8") {
                result.scheduled_read_operands.push_back(6);
                result.scheduled_read_operands.push_back(7);
            }
        }
        return result;
    }
    if (const auto direct = op.dyn_cast<::paddle::dialect::Conv2dDirectOp>()) {
        const auto in_shape = ValueShape(op.operand_source(0));
        const auto ax       = spe::LayoutAxes::From(direct.data_format());
        const int  c_axis   = ax.c;
        if (in_shape.size() <= static_cast<std::size_t>(c_axis)) {
            return std::nullopt;
        }
        const int64_t staged         = StagedConstantBytes(op, plan);
        const bool    feature_in_tcm = feature_source == spe::FeatureSource::kTcmScratch;
        const int64_t group_ic       = in_shape[c_axis] / ReadOperationConvGroup(op);
        auto          decl           = spe::DeclareConv2dDirectSchedule(
            direct, group_ic, extent, nominal_extent, elem_bytes, prepare_capacity, staged,
            /*weight_prepared=*/false, /*a_materialized_replay=*/false, output_halo_before, output_halo_after,
            /*allow_compact_rows=*/true, feature_in_tcm);
        bool prepared = false;
        if (decl.weight_full_fits) {
            decl = spe::DeclareConv2dDirectSchedule(
                direct, group_ic, extent, nominal_extent, elem_bytes, prepare_capacity, staged,
                /*weight_prepared=*/true, /*a_materialized_replay=*/false, output_halo_before, output_halo_after,
                /*allow_compact_rows=*/true, feature_in_tcm);
            prepared = true;
        }
        DeclaredSchedule result{ std::move(decl.problem), {} };
        const bool       can_materialize = nominal_extent[ax.n] == 1 && decl.mr > 0;
        if (can_materialize) {
            result.alternatives.push_back(spe::DeclareConv2dDirectSchedule(
                                              direct, group_ic, extent, nominal_extent, elem_bytes, prepare_capacity,
                                              staged, prepared, /*a_materialized_replay=*/true, output_halo_before,
                                              output_halo_after, /*allow_compact_rows=*/true, feature_in_tcm)
                                              .problem);
        }
        result.scheduled_read_operands = { 0 };
        if (prepared) {
            result.setup_tcm_write_bytes = staged;
        } else {
            result.alternatives.push_back(spe::DeclareConv2dDirectSchedule(
                direct, group_ic, extent, nominal_extent, elem_bytes, prepare_capacity, staged,
                /*weight_prepared=*/false, /*a_materialized_replay=*/false, output_halo_before, output_halo_after,
                /*allow_compact_rows=*/true, feature_in_tcm,
                /*stage_rhs=*/false).problem);
            if (can_materialize) {
                result.alternatives.push_back(spe::DeclareConv2dDirectSchedule(
                    direct, group_ic, extent, nominal_extent, elem_bytes, prepare_capacity, staged,
                    /*weight_prepared=*/false, /*a_materialized_replay=*/true, output_halo_before, output_halo_after,
                    /*allow_compact_rows=*/true, feature_in_tcm,
                    /*stage_rhs=*/false).problem);
            }
            result.scheduled_read_operands.push_back(1);
            result.scheduled_read_operands.push_back(2);
            if (op.HasAttribute("precision") && op.attribute("precision").dyn_cast<::pir::StrAttribute>().AsString() == "int8") {
                result.scheduled_read_operands.push_back(6);
                result.scheduled_read_operands.push_back(7);
            }
        }
        return result;
    }
    if (const auto dw = op.dyn_cast<::paddle::dialect::Conv2dDwOp>()) {
        // The feature plan (design §8.1/§8.2): the RESIDENCY fact is stamped so
        // the lowering can fail loud on a topology disagreement; the problem is
        // the single DIRECT one (no staging variant to arbitrate). The feature
        // read itself is declared by the declarer (scaled by the oh/wi macro
        // steps), so only the source token rides the plan.
        const auto source         = feature_source.value_or(spe::FeatureSource::kDdr);
        const bool feature_in_tcm = source == spe::FeatureSource::kTcmScratch;
        // Two-step declare, same as the conv family: the first call derives the
        // whole-weight capacity rule; when it says the staged set fits, the
        // problem is re-declared with weight_prepared so the solved facts carry
        // no weight copy / footprint. The SAME rule runs in DerivePreparePlan
        // for the execution side — one definition.
        const int64_t staged = StagedConstantBytes(op, plan);
        auto          decl           = spe::DeclareDwConvSchedule(dw, extent, elem_bytes, prepare_capacity, staged,
                                                                  /*weight_prepared=*/false, feature_in_tcm);
        bool          prepared = false;
        if (decl.weight_full_fits) {
            decl     = spe::DeclareDwConvSchedule(dw, extent, elem_bytes, prepare_capacity, staged,
                                                  /*weight_prepared=*/true, feature_in_tcm);
            prepared = true;
        }
        spe::ScheduledOpPlan plan;
        plan.source = source;
        DeclaredSchedule result{ decl.direct_problem, plan };
        result.scheduled_read_operands = { 0 };
        if (prepared) {
            result.setup_tcm_write_bytes = staged;
        } else {
            result.scheduled_read_operands.push_back(1);
            result.scheduled_read_operands.push_back(2);
            if (op.HasAttribute("precision") && op.attribute("precision").dyn_cast<::pir::StrAttribute>().AsString() == "int8") {
                result.scheduled_read_operands.push_back(6);
                result.scheduled_read_operands.push_back(7);
            }
        }
        return result;
    }
    if (const auto gdw = op.dyn_cast<::paddle::dialect::Conv2dGdwOp>()) {
        const auto    source         = feature_source.value_or(spe::FeatureSource::kDdr);
        const bool    feature_in_tcm = source == spe::FeatureSource::kTcmScratch;
        const int64_t staged         = StagedConstantBytes(op, plan);
        auto          decl           = spe::DeclareGdwConvSchedule(gdw, extent, elem_bytes, prepare_capacity, staged,
                                                                   /*weight_prepared=*/false, feature_in_tcm);
        bool          prepared       = false;
        if (decl.weight_full_fits) {
            decl     = spe::DeclareGdwConvSchedule(gdw, extent, elem_bytes, prepare_capacity, staged,
                                                   /*weight_prepared=*/true, feature_in_tcm);
            prepared = true;
        }
        spe::ScheduledOpPlan scheduled_plan;
        scheduled_plan.source = source;
        DeclaredSchedule result{ decl.direct_problem, scheduled_plan };
        result.scheduled_read_operands = { 0 };
        if (prepared) {
            result.setup_tcm_write_bytes = staged;
        } else {
            result.scheduled_read_operands.push_back(1);
            result.scheduled_read_operands.push_back(2);
            if (op.HasAttribute("precision") &&
                op.attribute("precision").dyn_cast<::pir::StrAttribute>().AsString() == "int8") {
                result.scheduled_read_operands.push_back(6);
                result.scheduled_read_operands.push_back(7);
            }
        }
        return result;
    }
    if (const auto pool = op.dyn_cast<::paddle::dialect::Pool2DAvgOp>()) {
        const auto source = feature_source.value_or(spe::FeatureSource::kDdr);
        auto       decl =
            spe::DeclareWindowPoolSchedule(pool.mb(), pool.nb(), pool.kernel_size(), pool.strides(), pool.paddings(),
                                           pool.dilations(), pool.data_format(), extent, elem_bytes, prepare_capacity);
        const auto kernel = pool.kernel_size();
        AddWindowFeatureRead(&decl.direct_problem, source, pool.mb() * pool.nb() * kernel[0] * kernel[1]);
        spe::ScheduledOpPlan plan;
        plan.source = source;
        DeclaredSchedule result{ decl.direct_problem, plan };
        result.scheduled_read_operands = { 0 };
        return result;
    }
    if (const auto pool = op.dyn_cast<::paddle::dialect::Pool2DMaxOp>()) {
        const auto source = feature_source.value_or(spe::FeatureSource::kDdr);
        auto       decl =
            spe::DeclareWindowPoolSchedule(pool.mb(), pool.nb(), pool.kernel_size(), pool.strides(), pool.paddings(),
                                           pool.dilations(), pool.data_format(), extent, elem_bytes, prepare_capacity);
        const auto kernel = pool.kernel_size();
        AddWindowFeatureRead(&decl.direct_problem, source, pool.mb() * pool.nb() * kernel[0] * kernel[1]);
        spe::ScheduledOpPlan plan;
        plan.source = source;
        DeclaredSchedule result{ decl.direct_problem, plan };
        result.scheduled_read_operands = { 0 };
        return result;
    }
    if (const auto mm = op.dyn_cast<::paddle::dialect::MatmulMmt4dOp>()) {
        const auto lhs_shape = ValueShape(op.operand_source(0));
        const auto out_shape = ValueShape(op.result(0));
        const int64_t K = lhs_shape[lhs_shape.size() - (mm.transA() ? 2 : 1)];
        const int64_t kc = (K + mm.kb() - 1) / mm.kb();
        DeclaredSchedule result{
            spe::DeclareMatmulMmt4dSchedule(mm, K, kc, out_shape.back(), extent, nominal_extent, elem_bytes, prepare_capacity).problem, {}};
        result.scheduled_read_operands = {0, 1};
        if (op.operand_source(2)) result.scheduled_read_operands.push_back(2);
        return result;
    }
    if (op.isa<::paddle::dialect::MatmulMmt4dConstantOp>() ||
        op.isa<::paddle::dialect::MatmulMmt4dConstantWithBinaryOp>()) {
        const auto lhs_shape = ValueShape(op.operand_source(0));  // [M, K]
        const auto rhs_shape = ValueShape(op.operand_source(1));  // [nc, kc, nb, kb]
        const auto out_shape = ValueShape(op.result(0));
        const int64_t K      = lhs_shape.size() > 1 ? lhs_shape.back() : 0;
        const int64_t kc     = rhs_shape.size() > 1 ? rhs_shape[1] : 0;
        const int64_t full_n = out_shape.size() > 1 ? out_shape.back() : 0;
        const bool    perm_inner =
            op.isa<::paddle::dialect::MatmulMmt4dConstantOp>()
                ? op.dyn_cast<::paddle::dialect::MatmulMmt4dConstantOp>().perm_inner()
                : op.dyn_cast<::paddle::dialect::MatmulMmt4dConstantWithBinaryOp>().perm_inner();
        const std::string precision =
            op.isa<::paddle::dialect::MatmulMmt4dConstantOp>()
                ? op.dyn_cast<::paddle::dialect::MatmulMmt4dConstantOp>().precision()
                : op.dyn_cast<::paddle::dialect::MatmulMmt4dConstantWithBinaryOp>().precision();
        DeclaredSchedule result{ spe::DeclareMatmulMmt4dConstantSchedule(
                                     op, K, kc, full_n, extent, elem_bytes, prepare_capacity, false,
                                     feature_source == spe::FeatureSource::kTcmScratch, target_arch)
                                     .problem,
                                 {} };
        if (!perm_inner) {
            result.alternatives.push_back(
                spe::DeclareMatmulMmt4dConstantSchedule(op, K, kc, full_n, extent, elem_bytes, prepare_capacity, true,
                                                        feature_source == spe::FeatureSource::kTcmScratch, target_arch)
                    .problem);
        }
        result.scheduled_read_operands = { 0, 1 };
        if (op.operand_source(2)) {
            result.scheduled_read_operands.push_back(2);
        }
        if (precision == "int8") {
            result.scheduled_read_operands.push_back(6);
            if (op.operand_source(7)) result.scheduled_read_operands.push_back(7);
        }
        return result;
    }
    if (op.name() == "pd_op.layer_norm") {
        // Fixed kernel algorithm, not a macro-loop choice. Price the actual
        // materialized rows: a consumer may require more than the nominal tile
        // (e.g. an N-partitioned MatMul repeats its full normalized lhs).
        const auto axis = GetSpmdParallelInterface("layer_norm")->FullOutputAxes(op).front();
        const int64_t channels = paddle::dialect::LayerNormSuffixElements(plan.output_shape, axis);
        const int64_t row_axis = axis - 1;
        int64_t rows = 1;
        int64_t kernel_calls = 1;
        const auto checked_product = [](int64_t a, int64_t b) {
            PADDLE_ENFORCE_EQ(a > 0 && b > 0 && a <= std::numeric_limits<int64_t>::max() / b, true,
                              ::common::errors::InvalidArgument("layer_norm work volume overflows"));
            return a * b;
        };
        for (const auto * halo : { output_halo_before, output_halo_after }) {
            PADDLE_ENFORCE_EQ(!halo || halo->size() == nominal_extent.size(), true,
                              ::common::errors::InvalidArgument("layer_norm halo rank mismatch"));
        }
        for (size_t i = 0; i < nominal_extent.size(); ++i) {
            const int64_t before = output_halo_before ? output_halo_before->at(i) : 0;
            const int64_t after = output_halo_after ? output_halo_after->at(i) : 0;
            PADDLE_ENFORCE_EQ(before >= 0 && after >= 0 &&
                              before <= std::numeric_limits<int64_t>::max() - after &&
                              nominal_extent[i] <= std::numeric_limits<int64_t>::max() - before - after, true,
                              ::common::errors::InvalidArgument("layer_norm materialized extent overflows"));
            if (static_cast<int64_t>(i) >= axis) {
                PADDLE_ENFORCE_EQ(nominal_extent[i] == plan.output_shape[i] && before == 0 && after == 0, true,
                                  ::common::errors::InvalidArgument("layer_norm requires a complete reduction axis"));
            } else {
                // The capacity bounds tail tiles; normalization clips execution
                // to the logical domain, including spatial halo padding.
                const int64_t extent = std::min(plan.output_shape[i], nominal_extent[i] + before + after);
                rows = checked_product(rows, extent);
                if (static_cast<int64_t>(i) != row_axis) kernel_calls = checked_product(kernel_calls, extent);
            }
        }
        const int64_t elements = checked_product(rows, channels);
        const auto precision = op.attribute("precision").dyn_cast<::pir::StrAttribute>();
        const bool quantized = precision && precision.AsString() == "int8";
        const bool has_beta = static_cast<bool>(op.operand_source(2));
        spe::SpeCallDecl compute;
        compute.id = spe::kCallCompute;
        compute.access_elem_bytes = elem_bytes;
        compute.writes_disjoint_output = true;
        const spe::ExternalReadAccess feature{ checked_product(elements, quantized ? 1 : 2), {} };
        PADDLE_ENFORCE_EQ(feature_source.has_value(), true,
                          ::common::errors::InvalidArgument("layer_norm feature residency is missing"));
        if (*feature_source == spe::FeatureSource::kTcmScratch) compute.tcm_tensor_reads.push_back(feature);
        else compute.ddr_reads.push_back(feature);
        // Per element: sum + square FMA (3), subtract/multiply/affine (3),
        // optional beta (1). INT8 adds DQ subtract/multiply (2) and Q
        // multiply/clamp/clamp/zero-point add (4). Per row: reciprocal C,
        // two means, variance multiply/subtract, epsilon, sqrt, reciprocal (8).
        // This arithmetic proxy uses existing target rates, not calibrated LN
        // latency; reduction latency and private scratch turnover are not
        // represented as extra DDR passes or allocation-sized traffic.
        const int64_t element_work = checked_product(elements, 6 + has_beta + (quantized ? 6 : 0));
        const int64_t row_work = checked_product(rows, 8);
        PADDLE_ENFORCE_LE(element_work, std::numeric_limits<int64_t>::max() - row_work,
                          ::common::errors::InvalidArgument("layer_norm arithmetic work overflows"));
        compute.compute_ops = element_work + row_work;
        std::vector<spe::ScratchFootprint> scratch;
        if (quantized) {
            // Each kernel call converts gamma/beta once before its row loop.
            // This setup repeats for finer tiles even when total row work does
            // not change. Count one conversion per affine element, rather than
            // an empirical penalty favoring a particular tile size.
            const int64_t affine_work = checked_product(checked_product(channels, 1 + has_beta), kernel_calls);
            PADDLE_ENFORCE_LE(compute.compute_ops, std::numeric_limits<int64_t>::max() - affine_work,
                              ::common::errors::InvalidArgument("layer_norm affine work overflows"));
            compute.compute_ops += affine_work;
            scratch.push_back({ "layernorm_buf",
                mlir::speir::spekernel_ext::LayernormQuantizeWorkspaceElements(channels) *
                    static_cast<int64_t>(sizeof(_spe_fp16_)), {}, {} });
        }
        DeclaredSchedule result{ spe::DeclareLoopSchedule({ compute }, {}, std::move(scratch)), {} };
        // Only feature reads are complete here. Affine and encoding parameters
        // retain the existing boundary-read accounting.
        result.scheduled_read_operands = { 0 };
        return result;
    }
    if (op.isa<::paddle::dialect::SEModuleOp>()) {
        // Only gating repeats per tile. Attention traffic/work is owned by
        // GetWorkerPreparation; no attention computation belongs in this ledger.
        int64_t numel = 1;
        const auto tile = BuildNominalTileShape(plan);
        for (std::size_t axis = 0; axis < tile.size(); ++axis) {
            numel *= tile[axis] + (output_halo_before ? output_halo_before->at(axis) : 0) +
                                  (output_halo_after ? output_halo_after->at(axis) : 0);
        }
        spe::SpeCallDecl multiply;
        multiply.id = spe::kCallCompute;
        multiply.access_elem_bytes = elem_bytes;
        multiply.ddr_reads = { { numel, {} } };
        multiply.tcm_tensor_reads = { { numel, {} } };
        multiply.compute_ops = numel;
        multiply.writes_disjoint_output = true;
        DeclaredSchedule result{ spe::DeclareLoopSchedule({ multiply }, {}, {}), {} };
        for (std::size_t i = 0; i < op.num_operands(); ++i) result.scheduled_read_operands.push_back(i);
        return result;
    }
    return std::nullopt;
}

SpinePreparePlan DerivePreparePlan(const ::pir::Operation & op, const OperationTilePlan & plan,
                                   std::size_t             tcm_capacity) {
    SpinePreparePlan prepare;
    prepare.candidates = GetSpmdTempBufferInterface(pir::CompatibleInfo::OpName(op))
                             ->GetPrepareCandidates(BuildNominalTileShape(plan), op);
    if (prepare.candidates.empty()) {
        return prepare;
    }
    // The prepare switch is the declarer's whole-weight capacity rule (never a
    // per-op name list): stage the op's level-A set once per worker exactly
    // when its weight is whole-staged. The matmul/pool families declare no
    // weight-copy capacity rule and keep staging inside the tile body.
    const auto nominal_extent = BuildNominalTileShape(plan);
    const std::vector<ir::Expr> extent     = NominalExtent(plan);
    const int64_t               elem_bytes = ValueElemBytes(op.operand_source(0));
    if (elem_bytes <= 0) {
        return prepare;
    }
    if (op.isa<::paddle::dialect::Conv2dIm2colMmt4dOp>() || op.isa<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>()) {
        const auto in_shape = ValueShape(op.operand_source(0));
        const auto format   = op.isa<::paddle::dialect::Conv2dIm2colMmt4dOp>()
                                  ? op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dOp>().data_format()
                                  : op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>().data_format();
        const int  c_axis   = spe::LayoutAxes::From(format).c;
        if (in_shape.size() <= static_cast<std::size_t>(c_axis)) {
            return prepare;
        }
        int64_t staged = 0;
        for (const auto & candidate : prepare.candidates) {
            staged += candidate.resident_bytes;
        }
        const auto decl = spe::DeclareConv2dIm2colMmt4dSchedule(
            op, in_shape[c_axis] / ReadOperationConvGroup(op), extent, nominal_extent, elem_bytes, tcm_capacity,
            staged);
        prepare.prepared = decl.stage_rhs && decl.weight_full_fits;
        return prepare;
    }
    if (const auto expand = op.dyn_cast<::paddle::dialect::Conv2dExpandIm2colMmt4dOp>()) {
        const auto in_shape = ValueShape(op.operand_source(0));
        const int  c_axis   = spe::LayoutAxes::From(expand.data_format()).c;
        if (in_shape.size() <= static_cast<std::size_t>(c_axis)) {
            return prepare;
        }
        int64_t staged = 0;
        for (const auto & candidate : prepare.candidates) {
            staged += candidate.resident_bytes;
        }
        const auto decl = spe::DeclareConv2dExpandIm2colMmt4dSchedule(
            expand, in_shape[c_axis], extent, nominal_extent, elem_bytes, tcm_capacity, staged);
        prepare.prepared = decl.weight_full_fits;
        return prepare;
    }
    if (const auto direct = op.dyn_cast<::paddle::dialect::Conv2dDirectOp>()) {
        const auto in_shape = ValueShape(op.operand_source(0));
        const int  c_axis   = spe::LayoutAxes::From(direct.data_format()).c;
        if (in_shape.size() <= static_cast<std::size_t>(c_axis)) {
            return prepare;
        }
        int64_t staged = 0;
        for (const auto & candidate : prepare.candidates) {
            staged += candidate.resident_bytes;
        }
        const auto decl = spe::DeclareConv2dDirectSchedule(
            direct, in_shape[c_axis] / ReadOperationConvGroup(op), extent, nominal_extent, elem_bytes, tcm_capacity,
            staged);
        prepare.prepared = decl.weight_full_fits;
        return prepare;
    }
    if (const auto dw = op.dyn_cast<::paddle::dialect::Conv2dDwOp>()) {
        // The same whole-set capacity rule the search-side two-step declare
        // uses: the staged constant set (packed weight + bias) against TCM, with
        // no feature-staging floor (the window path reads DIRECTLY). One
        // definition for search and execution — they cannot disagree.
        int64_t staged = 0;
        for (const auto & candidate : prepare.candidates) {
            staged += candidate.resident_bytes;
        }
        const auto decl = spe::DeclareDwConvSchedule(dw, extent, elem_bytes, tcm_capacity, staged);
        prepare.prepared = decl.weight_full_fits;
        return prepare;
    }
    if (const auto gdw = op.dyn_cast<::paddle::dialect::Conv2dGdwOp>()) {
        int64_t staged = 0;
        for (const auto & candidate : prepare.candidates) {
            staged += candidate.resident_bytes;
        }
        const auto decl  = spe::DeclareGdwConvSchedule(gdw, extent, elem_bytes, tcm_capacity, staged);
        prepare.prepared = decl.weight_full_fits;
        return prepare;
    }
    return prepare;
}

namespace {

// "<order-csv>|<steps-csv>" — see the header for the contract. An empty string
// encodes the default decision (declaration order, base block).

std::vector<std::string> Split(const std::string & text, char sep) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (true) {
        const std::size_t pos = text.find(sep, start);
        if (pos == std::string::npos) {
            parts.push_back(text.substr(start));
            break;
        }
        parts.push_back(text.substr(start, pos - start));
        start = pos + 1;
    }
    return parts;
}

std::string SourceToken(spe::FeatureSource source) {
    return source == spe::FeatureSource::kTcmScratch ? std::string("tcm") : std::string("ddr");
}

spe::FeatureSource ParseSourceToken(const std::string & token) {
    if (token == "tcm") {
        return spe::FeatureSource::kTcmScratch;
    }
    if (token == "ddr") {
        return spe::FeatureSource::kDdr;
    }
    PADDLE_THROW(::common::errors::InvalidArgument("malformed feature source token '%s'", token));
}

}  // namespace

std::string EncodeScheduleEntry(const spe::LoopScheduleDecision & decision, const spe::ScheduledOpPlan * plan) {
    std::string order;
    for (const ir::Var & v : decision.axis_order) {
        if (!order.empty()) order += ",";
        order += v->name;
    }
    std::string steps;
    for (const spe::AxisStep & s : decision.steps) {
        if (!steps.empty()) steps += ",";
        steps += s.axis->name + ":" + std::to_string(s.value);
    }
    if (!decision.staged_read_operands.empty()) {
        std::string       staged;
        std::set<int64_t> unique;
        for (const auto operand : decision.staged_read_operands) {
            PADDLE_ENFORCE_EQ(
                operand >= 0 && unique.insert(operand).second, true,
                ::common::errors::InvalidArgument("staged operand indices must be unique and nonnegative"));
            if (!staged.empty()) {
                staged += ",";
            }
            staged += std::to_string(operand);
        }
        return order + "|" + steps + "|" + (plan ? SourceToken(plan->source) : "") + "|" + staged;
    }
    if (plan == nullptr) {
        return steps.empty() ? order : order + "|" + steps;
    }
    // A plan entry always carries all three fields: the steps field keeps its
    // SLOT even when the solver chose no macro steps ("n,h,wi,ci||tcm"), so the
    // parser addresses source positionally whatever the decision's shape.
    return order + "|" + steps + "|" + SourceToken(plan->source);
}

DecodedScheduleEntry DecodeScheduleEntry(const std::string & encoded) {
    DecodedScheduleEntry out;
    const auto halves = Split(encoded, '|');
    // 1 field: order only. 2: order|steps. 3: order|steps|source (a window op's
    // feature plan; the steps slot is present but may be empty). A fourth field
    // carries staged operands and permits an empty source slot. Other counts
    // fail loudly instead of guessing where the plan starts.
    PADDLE_ENFORCE_EQ(halves.size() >= 1 && halves.size() <= 4, true,
                      ::common::errors::InvalidArgument("malformed loop-schedule entry '%s'", encoded));
    for (const std::string & name : Split(halves[0], ',')) {
        if (name.empty()) {
            continue;
        }
        out.decision.axis_order.push_back(ir::Var(name));
    }
    if (halves.size() >= 2) {
        for (const std::string & step : Split(halves[1], ',')) {
            if (step.empty()) {
                continue;  // the empty steps slot of a plan entry
            }
            const std::size_t colon = step.rfind(':');
            PADDLE_ENFORCE_NE(colon, std::string::npos,
                              ::common::errors::InvalidArgument("malformed loop-schedule step '%s'", step));
            const std::string name  = step.substr(0, colon);
            const std::string value = step.substr(colon + 1);
            PADDLE_ENFORCE_EQ(!name.empty() && !value.empty(), true,
                              ::common::errors::InvalidArgument("malformed loop-schedule step '%s'", step));
            out.decision.steps.push_back({ ir::Var(name), std::stoll(value) });
        }
    }
    if (halves.size() >= 3 && !halves[2].empty()) {
        spe::ScheduledOpPlan plan;
        plan.source = ParseSourceToken(halves[2]);
        out.plan    = plan;
    }
    PADDLE_ENFORCE_EQ(halves.size() != 3 || !halves[2].empty(), true,
                      ::common::errors::InvalidArgument("empty feature source token"));
    if (halves.size() == 4) {
        PADDLE_ENFORCE_EQ(!halves[3].empty(), true, ::common::errors::InvalidArgument("empty staged operand list"));
        std::set<int64_t> unique;
        for (const auto & token : Split(halves[3], ',')) {
            PADDLE_ENFORCE_EQ(
                !token.empty() && std::all_of(token.begin(), token.end(), [](char c) { return c >= '0' && c <= '9'; }),
                true, ::common::errors::InvalidArgument("malformed staged operand index"));
            const auto operand = std::stoll(token);
            PADDLE_ENFORCE_EQ(unique.insert(operand).second, true,
                              ::common::errors::InvalidArgument("duplicate staged operand index"));
            out.decision.staged_read_operands.push_back(operand);
        }
        PADDLE_ENFORCE_EQ(halves[3].back() != ',', true,
                          ::common::errors::InvalidArgument("empty staged operand index"));
    }
    return out;
}

::pir::Attribute EncodeLoopSchedules(
    const std::vector<::pir::Operation *> &                                         ops,
    const std::unordered_map<const ::pir::Operation *, spe::LoopScheduleDecision> & schedules,
    const std::unordered_map<const ::pir::Operation *, spe::ScheduledOpPlan> &     feature_plans) {
    std::vector<::pir::Attribute> entries;
    entries.reserve(ops.size());
    for (::pir::Operation * op : ops) {
        const auto it      = schedules.find(op);
        const auto plan_it = feature_plans.find(op);
        // A window op's entry carries its full feature plan (source + staging)
        // so the lowering replays the search's selection instead of
        // re-deriving it (design §8.1). Ops absent from either map keep the
        // empty default entry.
        const std::string encoded = EncodeScheduleEntry(
            it == schedules.end() ? spe::LoopScheduleDecision{} : it->second,
            plan_it == feature_plans.end() ? nullptr : &plan_it->second);
        entries.push_back(::pir::StrAttribute::get(::pir::IrContext::Instance(), encoded));
    }
    return ::pir::ArrayAttribute::get(::pir::IrContext::Instance(), std::move(entries));
}

std::unordered_map<::pir::Operation *, spe::LoopScheduleDecision> DecodeLoopSchedules(
    const ::pir::Operation & dispatch, const std::vector<::pir::Operation *> & ops) {
    std::unordered_map<::pir::Operation *, spe::LoopScheduleDecision> schedules;
    if (!dispatch.HasAttribute("external_loop_schedule")) {
        return schedules;  // nothing stamped — every op re-solves (search did not run)
    }
    const auto array = dispatch.attribute("external_loop_schedule").dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(array), true,
                      ::common::errors::InvalidArgument("external_loop_schedule attribute is not an array"));
    PADDLE_ENFORCE_EQ(array.size(), ops.size(),
                      ::common::errors::InvalidArgument(
                          "external_loop_schedule entry count {} does not match the group's {} operations",
                          array.size(), ops.size()));
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const auto entry = array.at(i).dyn_cast<::pir::StrAttribute>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(entry), true,
                          ::common::errors::InvalidArgument("external_loop_schedule entry is not a string"));
        schedules.emplace(ops[i], DecodeScheduleEntry(entry.AsString()).decision);
    }
    return schedules;
}

::pir::Attribute EncodeOperationScheduleBudgets(
    const std::vector<::pir::Operation *> & ops,
    const std::unordered_map<const ::pir::Operation *, int64_t> & budgets,
    int64_t capacity) {
    PADDLE_ENFORCE_GE(capacity, 0,
                      ::common::errors::InvalidArgument("operation schedule capacity must be nonnegative"));
    PADDLE_ENFORCE_EQ(budgets.size(), ops.size(),
                      ::common::errors::InvalidArgument("operation schedule budgets must cover every operation"));
    std::vector<::pir::Attribute> entries;
    entries.reserve(ops.size());
    std::unordered_map<const ::pir::Operation *, bool> seen;
    for (const auto * op : ops) {
        PADDLE_ENFORCE_EQ(seen.emplace(op, true).second, true,
                          ::common::errors::InvalidArgument("operation schedule budgets require unique operations"));
        const auto it = budgets.find(op);
        PADDLE_ENFORCE_NE(it, budgets.end(),
                          ::common::errors::InvalidArgument("operation schedule budget is missing an operation"));
        PADDLE_ENFORCE_GE(it->second, 0,
                          ::common::errors::InvalidArgument("operation schedule budget must be nonnegative"));
        PADDLE_ENFORCE_LE(it->second, capacity,
                          ::common::errors::InvalidArgument("operation schedule budget exceeds target capacity"));
        entries.push_back(::pir::Int64Attribute::get(::pir::IrContext::Instance(), it->second));
    }
    return ::pir::ArrayAttribute::get(::pir::IrContext::Instance(), std::move(entries));
}

std::unordered_map<const ::pir::Operation *, int64_t> DecodeOperationScheduleBudgets(
    const ::pir::Operation & dispatch, const std::vector<::pir::Operation *> & ops,
    int64_t capacity) {
    std::unordered_map<const ::pir::Operation *, int64_t> budgets;
    PADDLE_ENFORCE_GE(capacity, 0,
                      ::common::errors::InvalidArgument("operation schedule capacity must be nonnegative"));
    if (!dispatch.HasAttribute("operation_schedule_budgets")) return budgets;
    const auto array = dispatch.attribute("operation_schedule_budgets").dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(array), true,
                      ::common::errors::InvalidArgument("operation_schedule_budgets attribute is not an array"));
    PADDLE_ENFORCE_EQ(array.size(), ops.size(),
                      ::common::errors::InvalidArgument("operation_schedule_budgets entry count does not match operations"));
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const auto entry = array.at(i).dyn_cast<::pir::Int64Attribute>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(entry), true,
                          ::common::errors::InvalidArgument("operation_schedule_budgets entry is not int64"));
        PADDLE_ENFORCE_GE(entry.data(), 0,
                          ::common::errors::InvalidArgument("operation schedule budget must be nonnegative"));
        PADDLE_ENFORCE_LE(entry.data(), capacity,
                          ::common::errors::InvalidArgument("operation schedule budget exceeds target capacity"));
        PADDLE_ENFORCE_EQ(budgets.emplace(ops[i], entry.data()).second, true,
                          ::common::errors::InvalidArgument("operation schedule budgets require unique operations"));
    }
    return budgets;
}

std::unordered_map<const ::pir::Operation *, spe::ScheduledOpPlan> DecodeFeaturePlans(
    const ::pir::Operation & dispatch, const std::vector<::pir::Operation *> & ops) {
    std::unordered_map<const ::pir::Operation *, spe::ScheduledOpPlan> plans;
    if (!dispatch.HasAttribute("external_loop_schedule")) {
        return plans;
    }
    const auto array = dispatch.attribute("external_loop_schedule").dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(array), true,
                      ::common::errors::InvalidArgument("external_loop_schedule attribute is not an array"));
    PADDLE_ENFORCE_EQ(array.size(), ops.size(),
                      ::common::errors::InvalidArgument(
                          "external_loop_schedule entry count {} does not match the group's {} operations",
                          array.size(), ops.size()));
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const auto entry = array.at(i).dyn_cast<::pir::StrAttribute>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(entry), true,
                          ::common::errors::InvalidArgument("external_loop_schedule entry is not a string"));
        // Same parser as DecodeLoopSchedules: the plan exists exactly when the
        // entry carries its four-field form, so decision and plan can never
        // disagree about where the fields start.
        const auto decoded = DecodeScheduleEntry(entry.AsString());
        if (decoded.plan.has_value()) {
            plans.emplace(ops[i], *decoded.plan);
        }
    }
    return plans;
}

}  // namespace cinn::hlir::framework
