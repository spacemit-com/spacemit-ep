// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spmd_temp_buffer_interface.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>

#include "paddle/cinn/common/type.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"
#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/common/ddim.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "spe_kernel_ext.h"

namespace cinn::hlir::framework {
namespace {

using cinn::common::Type;

std::vector<int64_t> GetValueShape(const ::pir::Value & value) {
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

Type GetValueDtype(const ::pir::Value & value) {
    // DenseTensorType::dtype() returns by value, so bind a handle (copy), not a
    // reference, before calling ConvertIRType. Optional operands (e.g. a null
    // matmul bias) have no dtype.
    if (!value) {
        return cinn::common::Type{};
    }
    auto type = value.type().dyn_cast<::pir::DenseTensorType>();
    if (!type) {
        return cinn::common::Type{};
    }
    return pir::CompatibleInfo::ConvertIRType(type.dtype());
}

int64_t NumelBytes(const std::vector<int64_t> & shape, const Type & dtype) {
    int64_t numel = 1;
    for (int64_t d : shape) {
        numel *= d;
    }
    return numel * dtype.bytes();
}

// The sole SpmdTile compatibility adapter derives static read envelopes from
// explicit descriptors and preserved logical shapes, including attribute gaps.
std::vector<SpmdTile> PropagateInputTiles(const std::string &          op_name,
                                          const std::vector<int64_t> & output_tile_sizes,
                                          const ::pir::Operation &     op) {
    SpmdTile output;
    output.size = output_tile_sizes;
    output.start.assign(output_tile_sizes.size(), 0);
    return GetSpmdParallelInterface(op_name)->PropagateInputTiles(output, op);
}

// Identity: elementwise/broadcast/injective/reduce/pool/permute. The lowering
// addresses this family's inputs and outputs through the boundary proxy (DDR),
// and any internal staging belongs to the family's own loop-schedule declarer
// (level B) — so the identity budget is zero on every level.
class IdentitySpmdTempBufferInterface : public SpmdTempBufferInterface {
  public:
    SpmdTempBufferBudget GetBudget(const std::vector<int64_t> & output_tile_sizes,
                                   const ::pir::Operation &     op) const override {
        (void)output_tile_sizes;
        (void)op;
        return SpmdTempBufferBudget{};
    }
};

// Immediate metadata folded into the consumer carries no buffer traffic.
bool IsConstantProducer(const ::pir::Value & operand) {
    const auto * producer = operand.defining_op();
    return producer != nullptr && pir::CompatibleInfo::IsMetadataOnlyOp(*producer);
}

// The specialized conv families share the operand contract
// [feature, weight, bias, min, max, pad, scale, col_sum, out_zp] followed on
// *_with_binary by [residual, res_scale, res_zp, out_scale, out_zp].
// Epilogue scalars and runtime residual operands never allocate a TCM prepare
// buffer or contribute to level-A constant capacity.
bool IsConvEpilogueScalar(std::size_t index) {
    return index == 3 || index == 4 || index == 8 || index >= 9;
}

// Level-A prepare candidates shared by the conv-family interfaces: every
// operand after the feature (index 0) that PropagateInputTiles reports as read
// WHOLE (the descriptor envelope covers the operand's logical domain) — the same
// operands GetBudget prices into constant_buffer_size. Scalar-constant
// operands (clip bounds) are excluded: an immediate is not a buffer.
std::vector<SpmdPrepareCandidate> ConvPrepareCandidates(const std::string &          op_name,
                                                        const std::vector<int64_t> & output_tile_sizes,
                                                        const ::pir::Operation &     op) {
    std::vector<SpmdPrepareCandidate> candidates;
    // A grouped conv prepares NOTHING. Every prepared buffer is laid out for the
    // WHOLE tensor -- the packed weight keeps its per-group stride and the
    // padded bias its per-channel vectors -- while the declarer prices ONE group
    // per tile, so a prepared residency would bill TCM for a layout the tile's
    // group-local block index no longer addresses. Each tile stages its own
    // group inside the tile body instead.
    if (ReadOperationConvGroup(op) > 1) {
        return candidates;
    }
    const auto                         input_tiles = PropagateInputTiles(op_name, output_tile_sizes, op);
    const auto                         operands    = op.operands_source();
    // The conv block width (nb) of the preparable families: the mmt4d/direct
    // epilogue reads nb bias values per block REGARDLESS of the tail clamp, so
    // a misaligned OC stages its bias PADDED ([ceil(oc/nb)*nb]) and the pad is
    // filled once per worker in group_prepare instead of once per tile.
    // dwconv is deliberately absent here: its kernel reads only this block's
    // cin bias values (SetVl(cin) / cc < cin), so its prepared bias needs no
    // padded layout.
    int64_t bias_nb = 0;
    if (const auto conv = op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dOp>()) {
        bias_nb = conv.nb();
    } else if (const auto conv_bin = op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>()) {
        bias_nb = conv_bin.nb();
    } else if (const auto expand = op.dyn_cast<::paddle::dialect::Conv2dExpandIm2colMmt4dOp>()) {
        bias_nb = expand.nb();
    } else if (const auto direct = op.dyn_cast<::paddle::dialect::Conv2dDirectOp>()) {
        bias_nb = direct.nb();
    }
    for (std::size_t i = 1; i < input_tiles.size() && i < operands.size(); ++i) {
        if (IsConvEpilogueScalar(i) || !operands[i] || input_tiles[i].empty() || IsConstantProducer(operands[i])) {
            continue;
        }
        // Broadcast data (for example a pad vector) is shared init storage:
        // a per-worker TCM copy buys nothing, so it never prepares. The
        // operand arrives through an extract_tensor subview marker (the group
        // cluster wraps group inputs), so peel to the ultimate source first.
        ::pir::Value fill_source = operands[i];
        while (fill_source) {
            const auto * view_def = fill_source.defining_op();
            if (view_def == nullptr || !view_def->isa<::paddle::dialect::ExtractTensorOp>()) {
                break;
            }
            fill_source = view_def->operand_source(0);
        }
        if (fill_source) {
            const auto * def = fill_source.defining_op();
            // Bias and quantization vectors retain the same prepared/padded
            // buffer contract even when init produces a uniform fill.
            const bool block_parameter = i == 2 || i == 6 || i == 7;
            if (!block_parameter && def != nullptr && def->isa<::paddle::dialect::ModuleInitOp>() &&
                ::paddle::dialect::ReadAssignValueSplat(fill_source)) {
                continue;
            }
        }
        const std::vector<int64_t> full = GetValueShape(operands[i]);
        const auto &               size = input_tiles[i].size;
        if (full.size() != size.size()) {
            continue;
        }
        bool whole = true;
        for (std::size_t ax = 0; ax < full.size(); ++ax) {
            const auto end = SimplifyTileExpr(IntervalEnd({ ir::Expr(input_tiles[i].start[ax]), ir::Expr(size[ax]) }));
            whole = whole && input_tiles[i].start[ax] <= 0 && end.as_int64() >= full[ax];
        }
        if (!whole) {
            continue;
        }
        const int64_t bytes   = NumelBytes(full, GetValueDtype(operands[i]));
        int64_t       resident = bytes;
        if ((i == 2 || i == 6) && bias_nb > 0 && full.size() == 1 && full[0] % bias_nb != 0) {
            resident = ((full[0] + bias_nb - 1) / bias_nb) * bias_nb * GetValueDtype(operands[i]).bytes();
        }
        candidates.push_back({ i, bytes, resident });
    }
    return candidates;
}

// Conv/depthwise: weights (and bias) move to level A (held whole; vertical fusion
// keeps OC unsplit). The feature tile and output tile are addressed through the
// boundary proxy (level C prices only in-group dataflow); the family's staging
// scratch is the loop-schedule declarer's footprint (level B).
class ConvSpmdTempBufferInterface : public SpmdTempBufferInterface {
  public:
    SpmdTempBufferBudget GetBudget(const std::vector<int64_t> & output_tile_sizes,
                                   const ::pir::Operation &     op) const override {
        SpmdTempBufferBudget budget;

        const auto input_tiles = PropagateInputTiles(pir::CompatibleInfo::OpName(op), output_tile_sizes, op);

        // input_tiles[0] is the feature map (with spatial halo); [1..] are weight/bias.
        int64_t constant = 0;
        for (size_t i = 1; i < input_tiles.size(); ++i) {
            if (!IsConvEpilogueScalar(i) && !input_tiles[i].empty()) {
                constant += NumelBytes(input_tiles[i].size, GetValueDtype(op.operand_source(i)));
            }
        }

        budget.constant_buffer_size = constant;
        return budget;
    }

    std::vector<SpmdPrepareCandidate> GetPrepareCandidates(const std::vector<int64_t> & output_tile_sizes,
                                                           const ::pir::Operation &     op) const override {
        return ConvPrepareCandidates(pir::CompatibleInfo::OpName(op), output_tile_sizes, op);
    }
};

// Direct conv: level B is the feature pack [kh, mc, kc, mb, kb] (the dc_pack_tcm
// of the declarer's footprint, same geometry); weight + bias sit in level A —
// the same level split as the other conv families (the feature tile and output
// tile are proxy-addressed, no per-op level-C quantity). Without this interface
// the op fell through to the identity budget, which prices the WHOLE packed
// weight and the full input window into level C and leaves the pack scratch
// unpriced: a single-op group on a wide layer then "did not fit" against TCM.
class ConvDirectTempBufferInterface : public SpmdTempBufferInterface {
  public:
    SpmdTempBufferBudget GetBudget(const std::vector<int64_t> & output_tile_sizes,
                                   const ::pir::Operation &     op) const override {
        SpmdTempBufferBudget budget;
        const auto           conv = op.dyn_cast<::paddle::dialect::Conv2dDirectOp>();
        PADDLE_ENFORCE_NOT_NULL(conv,
                                ::common::errors::InvalidArgument("direct-conv budget needs a Conv2dDirectOp"));

        const int64_t mb      = conv.mb();
        const int64_t kb      = conv.kb();
        const auto    kernel  = conv.kernel_size();
        const auto    strides = conv.strides();
        PADDLE_ENFORCE_EQ(kernel.size(), 2U,
                          ::common::errors::InvalidArgument("conv2d_direct needs a 2D kernel"));
        const int64_t kh = kernel[0];
        const int64_t kw = kernel[1];
        const int64_t sw = strides[1];
        const int     c_axis = cinn::hlir::spe::LayoutAxes::From(conv.data_format()).c;

        // One group is the whole problem (see ConvMmt4dTempBufferInterface).
        const auto    in_shape   = GetValueShape(op.operand_source(0));
        const int64_t ic         = in_shape[c_axis] / ReadOperationConvGroup(op);
        const int64_t kc         = (ic + kb - 1) / kb;
        const int64_t elem_bytes = GetValueDtype(op.operand_source(0)).bytes();

        // dc_pack_tcm = [kh, mc, kc, mb, kb] with mc = mc_window (the pack covers
        // the last output block's window; see the declarer for the derivation).
        const int64_t mr        = mb / sw;
        const int64_t mc_window = (mr * sw + kw - 1 + mb - 1) / mb;
        budget.temp_buffer_size = kh * mc_window * kc * mb * kb * elem_bytes;

        // Level A (held whole): packed weight + bias. The feature tile and
        // output tile are proxy-addressed (no per-op level-C quantity).
        const auto input_tiles = PropagateInputTiles(pir::CompatibleInfo::OpName(op), output_tile_sizes, op);
        int64_t    constant    = 0;
        for (size_t i = 1; i < input_tiles.size(); ++i) {
            if (!IsConvEpilogueScalar(i) && !input_tiles[i].empty()) {
                constant += NumelBytes(input_tiles[i].size, GetValueDtype(op.operand_source(i)));
            }
        }
        budget.constant_buffer_size = constant;
        return budget;
    }

    std::vector<SpmdPrepareCandidate> GetPrepareCandidates(const std::vector<int64_t> & output_tile_sizes,
                                                           const ::pir::Operation &     op) const override {
        return ConvPrepareCandidates(pir::CompatibleInfo::OpName(op), output_tile_sizes, op);
    }
};

// im2col-mmt4d conv: level B carries the op-internal lowering scratch
// (temp_im2col[mb,K] + temp_pack[1,kc,mb,kb]), reused per block. It is NOT held
// whole — it is live only during its own op, so AnalyzeTempBuffers contributes
// it to the level-C peak as a [i, i] interval (see the header's level-B
// semantics). Weight/bias stay in level A; the feature tile and output tile
// are proxy-addressed (no per-op level-C quantity).
class ConvTransposeTempBufferInterface : public SpmdTempBufferInterface {
  public:
    SpmdTempBufferBudget GetBudget(const std::vector<int64_t> & output_tile_sizes,
                                   const ::pir::Operation & op) const override {
        const auto conv = op.dyn_cast<::paddle::dialect::Conv2dTransposeMmt4dOp>();
        std::vector<ir::Expr> extent;
        for (auto size : output_tile_sizes) { extent.emplace_back(size); }
        const auto decl = spe::DeclareConv2dTransposeMmt4dSchedule(conv,
            GetValueShape(op.operand_source(0)).at(3) / conv.group(), extent,
            output_tile_sizes, GetValueDtype(op.operand_source(0)).bytes());
        return {0, spe::EvaluateScratchFootprint(decl.problem, {})};
    }
};

class ConvMmt4dTempBufferInterface : public SpmdTempBufferInterface {
  public:
    SpmdTempBufferBudget GetBudget(const std::vector<int64_t> & output_tile_sizes,
                                   const ::pir::Operation &     op) const override {
        SpmdTempBufferBudget budget;
        const auto           conv     = op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dOp>();
        const auto           conv_bin = op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>();
        PADDLE_ENFORCE_EQ(
            static_cast<bool>(conv) || static_cast<bool>(conv_bin), true,
            ::common::errors::InvalidArgument("im2col-mmt4d budget needs a Conv2dIm2colMmt4dOp or WithBinary"));

        const int64_t mb         = conv ? conv.mb() : conv_bin.mb();
        const int64_t nb         = conv ? conv.nb() : conv_bin.nb();
        const int64_t kb         = conv ? conv.kb() : conv_bin.kb();
        const bool    perm_inner = conv ? conv.perm_inner() : conv_bin.perm_inner();
        const auto    kernel     = conv ? conv.kernel_size() : conv_bin.kernel_size();
        const auto    format     = conv ? conv.data_format() : conv_bin.data_format();
        PADDLE_ENFORCE_EQ(kernel.size(), 2U,
                          ::common::errors::InvalidArgument("conv2d_im2col_mmt4d needs a 2D kernel"));

        const int64_t kh = kernel[0];
        const int64_t kw = kernel[1];
        const int64_t c_axis = cinn::hlir::spe::LayoutAxes::From(format).c;

        const auto    in_shape = GetValueShape(op.operand_source(0));
        PADDLE_ENFORCE_GT(in_shape.size(), static_cast<size_t>(c_axis),
                          ::common::errors::InvalidArgument("im2col-mmt4d input has no channel axis"));
        // One group is the whole problem: the schedule, the packed weight and
        // this scratch are all sized for the group's channel slice.
        const int64_t ic         = in_shape[c_axis] / ReadOperationConvGroup(op);
        const int64_t K          = kh * kw * ic;
        const int64_t kc         = (K + kb - 1) / kb;
        const int64_t elem_bytes = GetValueDtype(op.operand_source(0)).bytes();

        // temp_im2col[mb, K] (omitted on the 1x1 stride-1 zero-padding
        // direct-pack fast path, matching DeclareConv2dIm2colMmt4dSchedule and
        // LowerConv2dIm2colMmt4d) + temp_pack[1, kc, mb, kb] (loop-local,
        // per-block), plus weight_tcm[kc, nb, kb] on the IME2 path: the IME2
        // mmt4d (perm_inner == false, fp16 on the wide vector) stages the
        // packed weight's ocb block into TCM (mirroring LowerConv2dDirect's
        // weight_tcm), while the RVV mmt4d (perm_inner == true, fp16 on the
        // narrow vector / fp32) reads the rhs straight from DDR and stages
        // nothing. Omitting the weight_tcm term let the cluster planner fuse
        // 1x1 convs past the shared-buffer limit and fail at dispatch with an
        // over-budget scratch.
        const bool is_1x1_s1 = cinn::hlir::spe::IsUnitPointwiseConv2dIm2colMmt4d(op);
        int64_t temp_buffer = (is_1x1_s1 ? kc * mb * kb : (mb * K + kc * mb * kb)) * elem_bytes;
        if (!perm_inner) {
            temp_buffer += kc * nb * kb * elem_bytes;
        }
        budget.temp_buffer_size = temp_buffer;

        // Level A (held whole): packed weight + channel parameters — but
        // ONLY on the staged path. The RVV mmt4d (perm_inner == true) reads the
        // packed rhs straight from DDR and stages nothing (see the level-B note
        // above and DeclareConv2dIm2colMmt4dSchedule's stage_rhs), so its level
        // A is empty: holding the weight whole here (or falling back to a
        // per-block price via the not-prepared calibration) bills TCM the
        // physical layout never allocates — a large-K conv (e.g. 512-channel
        // 3x3, one ocb block alone ≈ 576KB) then exceeds the 384KB budget on
        // every strategy and the single-op group dies as "does not fit".
        if (perm_inner) {
            budget.constant_buffer_size = 0;
            return budget;
        }
        // Mirror
        // ConvSpmdTempBufferInterface (no per-op level-C quantity).
        const auto input_tiles = PropagateInputTiles(pir::CompatibleInfo::OpName(op), output_tile_sizes, op);
        int64_t    constant    = 0;
        for (size_t i = 1; i < input_tiles.size(); ++i) {
            if (!IsConvEpilogueScalar(i) && !input_tiles[i].empty()) {
                constant += NumelBytes(input_tiles[i].size, GetValueDtype(op.operand_source(i)));
            }
        }
        budget.constant_buffer_size = constant;
        return budget;
    }

    std::vector<SpmdPrepareCandidate> GetPrepareCandidates(const std::vector<int64_t> & output_tile_sizes,
                                                           const ::pir::Operation &     op) const override {
        return ConvPrepareCandidates(pir::CompatibleInfo::OpName(op), output_tile_sizes, op);
    }
};

// Expanded im2col + mmt4d. The A side is ONE fused pack that writes
// temp_pack[mc, kc, mb, kb] straight from the padded feature, so there is no
// temp_im2col transient to price. The whole packed weight is staged into TCM
// above every loop whenever it fits (this form has no per-block weight
// staging -- see DeclareConv2dExpandIm2colMmt4dSchedule), so its buffer is part
// of the tile-local scratch here.
//
// Level B is restated by the declarer, which is the authority; this budget is
// the tile planner's per-op view of the same buffers and uses the BASE macro
// step (one m-block of A plus the whole weight), exactly like the general
// im2col-mmt4d interface.
class ConvExpandIm2colMmt4dTempBufferInterface : public SpmdTempBufferInterface {
  public:
    SpmdTempBufferBudget GetBudget(const std::vector<int64_t> & output_tile_sizes,
                                   const ::pir::Operation &     op) const override {
        SpmdTempBufferBudget budget;
        const auto           conv = op.dyn_cast<::paddle::dialect::Conv2dExpandIm2colMmt4dOp>();
        PADDLE_ENFORCE_NOT_NULL(
            conv, ::common::errors::InvalidArgument("expanded im2col-mmt4d budget needs a Conv2dExpandIm2colMmt4dOp"));

        const int64_t mb = conv.mb();
        const int64_t nb = conv.nb();
        const int64_t kb = conv.kb();
        const auto    kernel = conv.kernel_size();
        PADDLE_ENFORCE_EQ(kernel.size(), 2U,
                          ::common::errors::InvalidArgument("conv2d_expand_im2col_mmt4d needs a 2D kernel"));

        const int64_t c_axis = cinn::hlir::spe::LayoutAxes::From(conv.data_format()).c;
        const auto    in_shape = GetValueShape(op.operand_source(0));
        PADDLE_ENFORCE_GT(in_shape.size(), static_cast<size_t>(c_axis),
                          ::common::errors::InvalidArgument("expanded im2col-mmt4d input has no channel axis"));
        // The reduction domain is the EXPANDED one: the op's kernel_size is
        // already [kh, kw_expand] and the producer's channel count is the
        // alignment (4), so K matches the packed weight by construction.
        const int64_t ic         = in_shape[c_axis];
        const int64_t K          = kernel[0] * kernel[1] * ic;
        const int64_t kc         = (K + kb - 1) / kb;
        const int64_t elem_bytes = GetValueDtype(op.operand_source(0)).bytes();
        const int64_t oc         = conv.output_channels();
        const int64_t nc         = (oc + nb - 1) / nb;

        budget.temp_buffer_size = (mb * K + kc * nc * nb * kb) * elem_bytes;

        // Level A (held whole): the prepared constant set, exactly as the
        // general conv-family interfaces derive it.
        const auto input_tiles = PropagateInputTiles(pir::CompatibleInfo::OpName(op), output_tile_sizes, op);
        int64_t    constant    = 0;
        for (size_t i = 1; i < input_tiles.size(); ++i) {
            if (!IsConvEpilogueScalar(i) && !input_tiles[i].empty()) {
                constant += NumelBytes(input_tiles[i].size, GetValueDtype(op.operand_source(i)));
            }
        }
        budget.constant_buffer_size = constant;
        return budget;
    }

    std::vector<SpmdPrepareCandidate> GetPrepareCandidates(const std::vector<int64_t> & output_tile_sizes,
                                                           const ::pir::Operation &     op) const override {
        return ConvPrepareCandidates(pir::CompatibleInfo::OpName(op), output_tile_sizes, op);
    }
};

// SE computes channel attention before the worker's inner tile loop. Only the
// attention rows persist; channel/hidden workspace is reusable by tile compute.
class SEModuleTempBufferInterface : public SpmdTempBufferInterface {
  public:
    SpmdTempBufferBudget GetBudget(const std::vector<int64_t> &,
                                   const ::pir::Operation &) const override {
        return {};  // Multiply needs no tile-local scratch.
    }

    SpmdWorkerPreparation GetWorkerPreparation(const OperationTilePlan & plan,
                                               const ::pir::Operation & op) const override {
        const auto se = op.dyn_cast<::paddle::dialect::SEModuleOp>();
        const auto shape = GetValueShape(op.operand_source(0));
        PADDLE_ENFORCE_EQ(se.data_format() == "NHWC" && shape.size() == 4, true,
                          ::common::errors::InvalidArgument("SE preparation requires NHWC"));
        const auto range = BuildWorkerBatchRange(plan, ir::Expr(int64_t(0)));
        const auto precision = op.attribute("precision").dyn_cast<::pir::StrAttribute>();
        const bool quantized = precision && precision.AsString() == "int8";
        const int64_t channels = shape[3], hidden = se.c0();
        const int64_t output_bytes = GetValueDtype(op.result(0)).bytes();
        const int64_t compute_bytes = quantized ? 2 : output_bytes;
        SpmdWorkerPreparation prep;
        prep.resident_buffers = { range.max_extent * channels * output_bytes };
        prep.workspace_buffers = { channels * compute_bytes, hidden * compute_bytes };
        // Full GAP feature and both packed MV weights/biases are streamed once
        // per owned batch. Scalars stay in DDR and are not TCM allocations.
        int64_t batch_reads = shape[1] * shape[2] * channels * output_bytes;
        for (std::size_t i = 1; i < op.num_operands(); ++i) {
            if (!op.operand_source(i)) continue;
            int64_t elements = 1;
            for (int64_t dim : GetValueShape(op.operand_source(i))) elements *= dim;
            batch_reads += elements * GetValueDtype(op.operand_source(i)).bytes();
        }
        prep.ddr_read_bytes = range.total_extent * batch_reads;
        prep.tcm_read_bytes = range.max_extent * ((2 * channels + 2 * hidden) * compute_bytes +
                                                  (quantized ? channels * compute_bytes : 0));
        prep.tcm_write_bytes = range.max_extent * ((3 * channels + 2 * hidden) * compute_bytes +
                                                   (quantized ? channels : 0));
        // GAP additions, two MV multiply-adds, and one operation per activation
        // element (the same unary approximation as the generic cost model).
        prep.compute_ops = static_cast<double>(range.max_extent) *
            (shape[1] * shape[2] * channels + 4 * channels * hidden + hidden + channels +
             (quantized ? channels : 0));
        return prep;
    }
};

// Quantized LayerNorm reuses one FP16 row and converted FP16 affine across the worker.
// Floating LayerNorm's reserved workspace remains unused.
class LayernormTempBufferInterface : public SpmdTempBufferInterface {
  public:
    SpmdTempBufferBudget GetBudget(const std::vector<int64_t> & output_tile_sizes,
                                   const ::pir::Operation & op) const override {
        (void)output_tile_sizes;
        SpmdTempBufferBudget budget;
        const auto precision = op.attribute("precision").dyn_cast<::pir::StrAttribute>();
        if (!precision || precision.AsString() != "int8") return budget;
        const auto shape = GetValueShape(op.operand_source(0));
        const auto axis = paddle::dialect::LayerNormAxis(op.attributes(), shape.size());
        const auto channels = paddle::dialect::LayerNormSuffixElements(shape, axis);
        budget.temp_buffer_size = mlir::speir::spekernel_ext::LayernormQuantizeWorkspaceElements(channels) * sizeof(_spe_fp16_);
        return budget;
    }
};

// Both normalization variants use the public float workspace contract. NC
// batches one trailing axis rather than flattening a possibly pitched suffix;
// its effective column bound must match LowerSoftmax exactly.
class SoftmaxTempBufferInterface : public SpmdTempBufferInterface {
  public:
    SpmdTempBufferBudget GetBudget(const std::vector<int64_t> & output_tile_sizes,
                                   const ::pir::Operation &     op) const override {
        (void)output_tile_sizes;  // Static workspace covers every live worker tail.
        SpmdTempBufferBudget budget;
        const auto           in_shape = GetValueShape(op.operand_source(0));
        const int64_t        rank     = static_cast<int64_t>(in_shape.size());
        PADDLE_ENFORCE_GT(rank, 0, ::common::errors::InvalidArgument("softmax budget needs a ranked input"));

        int64_t axis = -1;
        if (op.HasAttribute("axis")) {
            const auto attr = op.attribute("axis");
            if (const auto v = attr.dyn_cast<::pir::Int64Attribute>()) {
                axis = v.data();
            } else if (const auto v = attr.dyn_cast<::pir::Int32Attribute>()) {
                axis = v.data();
            }
        }
        if (axis < 0) {
            axis += rank;
        }
        PADDLE_ENFORCE_EQ(axis >= 0 && axis < rank, true,
                          ::common::errors::InvalidArgument("softmax axis {} is out of range", axis));
        const bool nc = axis != rank - 1;
        const int64_t n = in_shape[static_cast<std::size_t>(axis)];
        int64_t c = 1;
        if (nc) {
            const auto tile = op.attribute("column_tile").dyn_cast<::pir::Int64Attribute>().data();
            PADDLE_ENFORCE_GT(tile, 0,
                              ::common::errors::InvalidArgument("softmax column tile must be positive"));
            c = std::min(tile, in_shape.back());
        }
        const int64_t elements = mlir::speir::spekernel_ext::SoftmaxWorkspaceElements(nc, c, n);
        PADDLE_ENFORCE_LE(elements, std::numeric_limits<int64_t>::max() / sizeof(float),
                          ::common::errors::InvalidArgument("softmax workspace byte size overflows"));
        budget.temp_buffer_size = elements * sizeof(float);
        return budget;
    }
};

SpmdTempBufferInterface & IdentityInterface() {
    static IdentitySpmdTempBufferInterface instance;
    return instance;
}

std::unordered_map<std::string, SpmdTempBufferInterface *> & Registry() {
    static std::unordered_map<std::string, SpmdTempBufferInterface *> registry;
    return registry;
}

}  // namespace

SpmdTempBufferInterface * GetSpmdTempBufferInterface(const std::string & op_name) {
    auto & registry = Registry();
    auto   it       = registry.find(op_name);
    PADDLE_ENFORCE_NE(it, registry.end(),
                      ::common::errors::InvalidArgument(
                          "op '%s' has no SpmdTempBufferInterface registered: an unregistered op used to fall back "
                          "to a silent zero budget, hiding any real temp-buffer footprint from the capacity "
                          "analysis. Zero-budget semantics are opt-in: register the op explicitly (see the "
                          "registrar below) or give it a real interface",
                          op_name));
    return it->second;
}

void RegisterSpmdTempBufferInterface(const std::string & op_name, std::unique_ptr<SpmdTempBufferInterface> iface) {
    Registry().emplace(op_name, iface.release());
}

// Register the concrete interfaces once at static-init time. Identity is NOT
// a fallback: an op reaches this registry only by being listed, so a missing
// entry is a capacity-analysis gap, not a zero-cost op.
namespace {

struct SpmdTempBufferInterfaceRegistrar {
    SpmdTempBufferInterfaceRegistrar() {
        // Zero-budget family, registered explicitly (the old silent fallback
        // hid exactly these): elementwise ops are addressed through the
        // boundary proxy, and the window-pool / matmul / SE / data-movement
        // families' staging is priced by their own loop-schedule declarers
        // (level B) — the temp-buffer budget is zero on every level. Names are
        // CompatibleInfo::OpName-resolved ("pd_op.add" -> "elementwise_add").
        // conv2d_dw is NOT here: its weight/bias are level-A constants with a
        // prepare plan (see DeclareDwConvSchedule's whole-weight rule), so it
        // registers the conv interface below.
        for (const char * name :
             { "elementwise_add", "subtract", "elementwise_mul", "divide", "mod", "relu", "abs", "sigmoid", "tanh",
               "exp", "expm1", "round", "sign", "mish", "shrink", "thresholded_relu",
               "clip", "swish", "hard_sigmoid", "hard_swish", "gelu", "cast", "copy", "erf", "sqrt", "log", "log1p",
               "neg",
               "softplus", "sin", "cos", "pow", "prelu", "geglu", "swiglu", "logical_not", "logical_and", "logical_or",
               "logical_xor", "bitwise_not", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift",
               "bitwise_right_shift", "reduce_mean", "reduce_sum",
               "quantize_linear", "dequantize_linear", "requantize_linear",
               // window pool compute ops: level B lives in
               // DeclareWindowPoolSchedule, never in a temp buffer
               "pool2d_avg", "pool2d_max", "poolnd_global_avg", "poolnd_global_max",
               // Resize gathers directly from DDR, without temporary storage.
               "resize2d", "depth_to_space",
               // matmul: level B lives in its declarer (both forms declare their
               // packed operands as schedule footprints, not as a temp budget)
               "matmul_mmt4d_constant", "matmul_mmt4d_constant_with_binary", "matmul_mmt4d", "matmul",
               // data movement / atomic boundaries: full-tensor, no staging
               "permute_single_axis", "reshape", "flatten", "squeeze", "unsqueeze", "split", "concat", "slice",
               // Gather / GatherElements copy output stripes directly from their boundary source, no staging
               "gather", "gather_elements", "col_scale", "colsum_colscale_hp" }) {
            RegisterSpmdTempBufferInterface(name, std::make_unique<IdentitySpmdTempBufferInterface>());
        }
        RegisterSpmdTempBufferInterface("conv2d", std::make_unique<ConvSpmdTempBufferInterface>());
        RegisterSpmdTempBufferInterface("depthwise_conv2d", std::make_unique<ConvSpmdTempBufferInterface>());
        RegisterSpmdTempBufferInterface("conv2d_dw", std::make_unique<ConvSpmdTempBufferInterface>());
        RegisterSpmdTempBufferInterface("conv2d_gdw", std::make_unique<ConvSpmdTempBufferInterface>());
        RegisterSpmdTempBufferInterface("conv2d_direct", std::make_unique<ConvDirectTempBufferInterface>());
        RegisterSpmdTempBufferInterface("conv2d_transpose_mmt4d", std::make_unique<ConvTransposeTempBufferInterface>());
        RegisterSpmdTempBufferInterface("conv2d_im2col_mmt4d", std::make_unique<ConvMmt4dTempBufferInterface>());
        RegisterSpmdTempBufferInterface("conv2d_im2col_mmt4d_with_binary",
                                        std::make_unique<ConvMmt4dTempBufferInterface>());
        RegisterSpmdTempBufferInterface("conv2d_expand_im2col_mmt4d",
                                        std::make_unique<ConvExpandIm2colMmt4dTempBufferInterface>());
        RegisterSpmdTempBufferInterface("se_module", std::make_unique<SEModuleTempBufferInterface>());
        RegisterSpmdTempBufferInterface("softmax", std::make_unique<SoftmaxTempBufferInterface>());
        RegisterSpmdTempBufferInterface("log_softmax", std::make_unique<SoftmaxTempBufferInterface>());
        RegisterSpmdTempBufferInterface("layer_norm", std::make_unique<LayernormTempBufferInterface>());
    }
} registrar;

}  // namespace

}  // namespace cinn::hlir::framework
