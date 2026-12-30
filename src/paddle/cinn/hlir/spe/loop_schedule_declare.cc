// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"

#include "spe_kernel_artifacts.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <initializer_list>
#include <numeric>
#include <set>

#include "paddle/cinn/hlir/spe/conv_group.h"
#include "paddle/cinn/hlir/framework/spmd_scratch_layout.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/common/conv_transpose_storage.h"
#include "paddle/pir/include/core/builtin_attribute.h"

namespace cinn::hlir::spe {

namespace {

// Public IME2 byte transpose is a square compact microblock.
constexpr int64_t          kPermuteBlockEdge = 128;
constexpr PermuteBlockSpec kPermuteIme2Block{ kPermuteBlockEdge, kPermuteBlockEdge,
                                              kPermuteBlockEdge * kPermuteBlockEdge };

// ceil(a / b) for positive a, b.
int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// `extent[axis]` as a constant, or -1 when symbolic.
int64_t ConstExtent(const std::vector<ir::Expr> & extent, int axis) {
    return (axis >= 0 && static_cast<std::size_t>(axis) < extent.size() && extent[axis].is_constant())
               ? extent[axis].as_int64()
               : -1;
}

// The CHANNEL extent of the problem a conv declarer declares.
//
// A grouped conv is `group` independent problems sharing one output tensor, and
// the group's lowering runs one of them per iteration. The tile's channel window
// can span several groups -- the cluster pass keeps the tile alignment a whole
// number of them -- but every C-quantity a declarer derives (the N block count,
// the N macro step, the whole-weight capacity rule) belongs to a SINGLE group.
// Clamping here, inside the declarer, is what keeps the search's declared facts
// and the lowering's replay in agreement: both declare through these functions
// with the TILE's extent.
std::vector<ir::Expr> ProblemChannelExtent(const std::vector<ir::Expr> & tile_extent, int channel_axis,
                                           int64_t problem_channels) {
    std::vector<ir::Expr> extent = tile_extent;
    if (problem_channels > 0 && channel_axis >= 0 && static_cast<std::size_t>(channel_axis) < extent.size()) {
        extent[channel_axis] = ir::Expr(problem_channels);
    }
    return extent;
}

// The padded-bias staging's footprint: the mmt4d epilogue reads nb bias values
// per block REGARDLESS of the tail clamp (the kernel ABI), so an OC/N misaligned
// to nb stages a padded [ceil(n/nb)*nb] copy once per tile (see the bias_stage
// blocks in nn.cc). Priced as a constant per-op footprint: the search's unified
// view must see it, or a plan is accepted at exactly-the-padding over budget
// (inception_v3 f16: physical peak 393728 against the 393216 TCM — one [128]f32
// pad). `n` is the full output channel / column count; 0 when undecidable.
int64_t TensorElemBytes(const ::pir::Value & operand) {
    if (!operand) {
        return 0;
    }
    const auto tensor = operand.type().dyn_cast<::pir::DenseTensorType>();
    if (!tensor) {
        return 0;
    }
    const auto dtype = tensor.dtype();
    return dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::BFloat16Type>() ? 2 :
           dtype.isa<::pir::Float32Type>() || dtype.isa<::pir::Int32Type>()     ? 4 :
           dtype.isa<::pir::Int8Type>()                                        ? 1 :
                                                                                 0;
}

int64_t BiasPadBytes(int64_t n, int64_t nb, const ::pir::Value & bias_operand) {
    if (n <= 0 || nb <= 0 || !bias_operand) {
        return 0;
    }
    const int64_t bias_elem = TensorElemBytes(bias_operand);
    if (bias_elem <= 0 || n % nb == 0) {
        return 0;
    }
    return ((n + nb - 1) / nb) * nb * bias_elem;
}

// `problem_channels` is the channel count of the problem this schedule is
// declared for: `OC/group` for a grouped conv, 0 for "the whole tensor". The
// per-channel epilogue vectors are staged per problem, and the padding the
// kernel's nb-wide block read needs is measured against the problem's own
// channel count -- not the tensor's, which a grouped conv only ever reads a
// slice of (see ProblemChannelExtent).
LoopScheduleProblem DeclareDenseSchedule(std::vector<SpeCallDecl> calls, std::vector<LoopAxis> axes,
                                        std::vector<ScratchFootprint> footprints, const ::pir::Operation * op,
                                        int64_t nb, bool prepared, int64_t problem_channels = 0) {
    const auto precision = op->attribute("precision").dyn_cast<::pir::StrAttribute>();
    if (precision && precision.AsString() == "int8") {
        const auto scale = op->operand_source(6).type().dyn_cast<::pir::DenseTensorType>();
        const int64_t channels = problem_channels > 0 ? problem_channels : scale.dims()[0];
        const int64_t scale_bytes = TensorElemBytes(op->operand_source(6));
        const bool pad_scale = !prepared && channels % nb != 0;
        if (pad_scale) {
            const int64_t count = ((channels + nb - 1) / nb) * nb;
            SpeCallDecl stage{ ir::Expr(), {}, { "quant_scale_pad" }, {}, { count }, {}, 1,
                               "quant_scale_stage", false };
            stage.access_elem_bytes = scale_bytes;
            stage.ddr_reads.push_back(ExternalReadAccess{ channels, {}, scale_bytes });
            calls.insert(calls.begin(), std::move(stage));
            footprints.push_back({ "quant_scale_pad", count * scale_bytes, {}, {} });
        }
        for (auto & call : calls) {
            if (call.id != kCallCompute) { continue; }
            ir::Var channel_axis;
            for (const auto & axis : axes) {
                if (axis.var->name == "ocb" || axis.var->name == "ni") { channel_axis = axis.var; }
            }
            for (int parameter = 0; parameter < 2; ++parameter) {
                const auto value = op->operand_source(6 + parameter);
                if (!value) { continue; }  // HP folds correction into its bias.
                const int64_t parameter_bytes = TensorElemBytes(value);
                if (prepared || (parameter == 0 && pad_scale)) {
                    call.reads.push_back(parameter == 0 ? (pad_scale ? "quant_scale_pad" : "prepared_scale") :
                                                        "prepared_col_sum");
                    call.read_numel.push_back(nb);
                    call.read_scale.push_back(channel_axis);
                    if (!call.read_scale_axes.empty()) {
                        call.read_scale_axes.push_back(channel_axis.defined() ?
                            std::vector<ir::Var>{ channel_axis } : std::vector<ir::Var>{});
                    }
                    if (!call.read_tail_clipped_axes.empty()) call.read_tail_clipped_axes.emplace_back();
                    call.read_elem_bytes.resize(call.reads.size(), 0);
                    call.read_elem_bytes.back() = parameter_bytes;
                } else {
                    call.ddr_reads.push_back(ExternalReadAccess{ nb, channel_axis.defined() ?
                        std::vector<ir::Var>{ channel_axis } : std::vector<ir::Var>{}, parameter_bytes });
                }
            }
        }
    }
    return DeclareLoopSchedule(std::move(calls), std::move(axes), std::move(footprints));
}

// Decide from logical tensor shapes, never from a possibly clipped tile.
// An exact expansion excludes output padding and uncovered output positions.
bool CanDirectQuantize(const ::paddle::dialect::Conv2dTransposeMmt4dOp & conv) {
    using CT = ::paddle::dialect::Conv2dTransposeMmt4dOp;
    const auto stride = conv.strides();
    if (!conv.quantized() || !conv.operand_source(CT::kOutputZp) || conv.group() != 1 ||
        conv.data_format() != "NHWC" || conv.kernel_size() != stride ||
        conv.dilations() != std::vector<int64_t>{1, 1} || conv.paddings() != std::vector<int64_t>(4, 0)) {
        return false;
    }
    const auto input = conv.operand_source(0).type().cast<::pir::DenseTensorType>();
    const auto output = conv.operation()->result(0).type().cast<::pir::DenseTensorType>();
    if (!output.dtype().isa<::pir::Int8Type>() || input.dims().size() != 4 || output.dims().size() != 4) {
        return false;
    }
    for (int axis = 0; axis < 2; ++axis) {
        const int64_t in = input.dims()[axis + 1], out = output.dims()[axis + 1];
        if (in <= 0 || out % stride[axis] || out / stride[axis] != in) { return false; }
    }
    return true;
}

}  // namespace

int64_t ConvTransposeScratchBytes::Total() const {
    return ::common::conv_transpose::CheckedSum({lhs, col, acc, rhs, pad}, "minimum scratch bytes");
}

ConvTransposeScratchBytes PlanConvTransposeScratch(int64_t mb, int64_t nb, int64_t kb,
    int64_t input_channels, int64_t stride_width, int64_t elem_bytes, bool pad_row, int64_t col_elem_bytes) {
    if (!col_elem_bytes) col_elem_bytes = elem_bytes;
    using ::common::conv_transpose::CheckedProduct;
    const int64_t kp = ::common::conv_transpose::RoundUp(input_channels, kb, "padded input channels");
    const int64_t width = CheckedProduct({mb, stride_width}, "base output width");
    const int64_t logical_pad = pad_row ? CheckedProduct({kp, elem_bytes}, "pad row bytes") : 0;
    // Use the allocation authority; a Kp=8 FP16 row occupies 64, not 16 bytes.
    const int64_t pad = logical_pad ? framework::SimulateSpmdAllocation({{"ct_pad", logical_pad, 0, 0}}).peak_bytes : 0;
    return {width, kp, CheckedProduct({mb, kp, elem_bytes}, "packed feature bytes"),
        CheckedProduct({mb, nb, col_elem_bytes}, "column bytes"),
        CheckedProduct({width, nb, sizeof(float)}, "accumulator bytes"),
        CheckedProduct({kp, nb, elem_bytes}, "tap weight bytes"), pad};
}

Conv2dTransposeMmt4dDecl DeclareConv2dTransposeMmt4dSchedule(
    const ::paddle::dialect::Conv2dTransposeMmt4dOp & conv, int64_t input_channels,
    const std::vector<ir::Expr> & tile_extent, const std::vector<int64_t> & nominal_extent,
    int64_t elem_bytes) {
    using ::common::conv_transpose::CheckedProduct;
    using ::common::conv_transpose::CheckedSum;
    PADDLE_ENFORCE_EQ(tile_extent.size() == 4 && nominal_extent.size() == 4 &&
                      input_channels > 0 && (elem_bytes == 1 || elem_bytes == 2 || elem_bytes == 4), true,
                      ::common::errors::InvalidArgument("ConvTranspose schedule requires positive NHWC geometry"));
    Conv2dTransposeMmt4dDecl decl;
    const auto extent = ProblemChannelExtent(tile_extent, 3, ConvGroupProblemChannels(conv.operation()));
    const auto stride = conv.strides();
    const auto dilation = conv.dilations();
    const auto kernel = conv.kernel_size();
    const int64_t mb = conv.mb(), nb = conv.nb(), kb = conv.kb();
    PADDLE_ENFORCE_EQ(mb > 0 && nb > 0 && kb > 0 && stride.size() == 2 && dilation.size() == 2 &&
                      kernel.size() == 2 && stride[0] > 0 && stride[1] > 0 && dilation[0] > 0 &&
                      dilation[1] > 0 && kernel[0] > 0 && kernel[1] > 0, true,
                      ::common::errors::InvalidArgument("ConvTranspose schedule requires positive block and 2D geometry"));
    for (const auto size : nominal_extent) {
        PADDLE_ENFORCE_GT(size, 0, ::common::errors::InvalidArgument("ConvTranspose schedule capacity must be positive"));
    }
    const auto scratch = PlanConvTransposeScratch(mb, nb, kb, input_channels, stride[1], elem_bytes, conv.pack_pad_row(), conv.quantized() ? 4 : elem_bytes);
    const int64_t kp = scratch.packed_input_channels, width = scratch.output_width;
    decl.pad_bytes = scratch.pad;
    decl.base_output_width = width;
    decl.packed_input_channels = kp;
    const ir::Var n("n"), h("oh"), w("wi"), c("ocb"), g("g");
    const int64_t max_scale = ::common::conv_transpose::CeilDiv(nominal_extent[2], width);
    std::vector<LoopAxis> axes{
        {n, extent[0], 0, 1, false, {}, 0}, {h, extent[1], 0, 1, false, {}, 1},
        {w, extent[2], width, max_scale, true, {}, 2}, {c, extent[3], nb, 1, true, {}, 3}
    };
    if (conv.group() > 1) {
        const auto ocg = ir::Expr(conv.output_channels() / conv.group());
        // Group policy aligns channel windows to complete groups.
        const auto owned_groups = framework::SimplifyTileExpr(ir::Div::Make(tile_extent[3], ocg));
        axes.insert(axes.begin(), {g, owned_groups, 0, 1, false, {}, -1});
    }
    const int64_t lhs_bytes = scratch.lhs, col_bytes = scratch.col;
    decl.direct_quantize = CanDirectQuantize(conv);
    const int64_t acc_bytes = decl.direct_quantize ? 0 : scratch.acc, rhs_bytes = scratch.rhs;
    const int64_t scaled_scratch = CheckedProduct({CheckedSum({lhs_bytes, col_bytes, acc_bytes},
        "streamed scratch bytes"), max_scale}, "macro scratch bytes");
    CheckedSum({scaled_scratch, rhs_bytes, scratch.pad}, "total macro scratch bytes");
    const int64_t max_width = CheckedProduct({width, max_scale}, "macro output width");
    CheckedSum({nominal_extent[2], max_width - 1}, "width loop bound");
    const int64_t problem_channels = conv.output_channels() / conv.group();
    CheckedSum({problem_channels, nb - 1}, "channel loop bound");
    // A source row is needed only for kernel rows in this stride/dilation
    // phase. This is a boundary-independent upper bound; invalid/empty windows
    // are skipped before every real pack/GEMM, including the K8S8 case.
    const int64_t phases = decl.direct_quantize ? kernel[1] : 1;
    const int64_t taps = decl.direct_quantize ? 1 : CheckedProduct({::common::conv_transpose::CeilDiv(
        kernel[0], stride[0] / std::gcd(stride[0], dilation[0])), kernel[1]}, "active tap bound");
    const int64_t contribution_bytes = decl.direct_quantize ? 0 :
        CheckedProduct({mb, nb, sizeof(float), taps}, "scatter bytes");
    const int64_t packed_bytes = CheckedProduct({lhs_bytes, taps}, "feature pack traffic");
    const int64_t column_bytes = CheckedProduct({col_bytes, taps}, "column traffic");
    const int64_t accumulation_bytes = CheckedSum({acc_bytes, contribution_bytes}, "accumulation traffic");
    const int64_t weight_bytes = CheckedProduct({rhs_bytes, taps}, "tap weight traffic");
    SpeCallDecl pack, compute;
    compute.id = kCallCompute;
    compute.loop_deps = {n, h, w, c};
    if (conv.group() > 1) { compute.loop_deps.insert(compute.loop_deps.begin(), g); }
    compute.writes_disjoint_output = true;
    compute.access_elem_bytes = 1;  // mixed T/f32 buffers: access volumes are bytes
    // The portable scalar/RVV family may reuse matrix operands in registers.
    // Price a per-output-element read upper bound, without coupling this shared
    // declaration to a particular VLEN or private RVV register grouping.
    const int64_t matrix_read_bytes = CheckedProduct({mb, nb, input_channels, elem_bytes, taps}, "matrix read traffic");
    const int64_t feature_bytes = CheckedProduct({mb, input_channels, elem_bytes, taps}, "feature read traffic");
    // Disjoint phases partition W. Expose the pack separately so the schedule
    // can reuse it across channel blocks without assuming an aligned W origin.
    if (decl.direct_quantize) {
        const ir::Var phase("kw");
        axes.insert(axes.end() - 1, {phase, ir::Expr(phases), 0, 1, false, {}, -1});
        pack.id = kCallPack;
        pack.loop_deps = {n, h, w, phase};
        pack.access_elem_bytes = 1;
        pack.write_cost = kPackWriteCost;
        pack.writes = {"ct_lhs"};
        pack.write_numel = {packed_bytes};
        pack.write_scale = {w};
        pack.write_tail_clipped_axes = {{w}};
        pack.ddr_reads = {{feature_bytes, {w}}};
        pack.operation_bytes = packed_bytes;
        pack.operation_scale_axes = {w};

        compute.loop_deps = {n, h, w, phase, c};
        compute.writes = {"ct_col", "ct_rhs"};
        compute.write_numel = {column_bytes, weight_bytes};
        compute.write_scale = {w, c};
        compute.write_tail_clipped_axes = {{w}, {c}};
        compute.reads = {"ct_lhs", "ct_col", "ct_rhs"};
        compute.read_numel = {matrix_read_bytes, column_bytes, matrix_read_bytes};
        compute.read_scale = {w, w, w};
        compute.ddr_reads = {{weight_bytes, {}}};
        compute.operation_bytes = column_bytes;
    } else {
        // Count every recurrence write. The fixed C scale gives one RHS copy
        // per tap/macro invocation, independent of the width scale.
        compute.writes = {"ct_lhs", "ct_col", "ct_acc", "ct_rhs"};
        compute.write_numel = {packed_bytes, column_bytes, accumulation_bytes, weight_bytes};
        compute.write_scale = {w, w, w, c};
        compute.write_tail_clipped_axes = {{w}, {w}, {w}, {c}};
        compute.reads = compute.writes;
        compute.read_numel = {matrix_read_bytes, column_bytes, accumulation_bytes, matrix_read_bytes};
        compute.read_scale = {w, w, w, w};
        compute.ddr_reads = {{feature_bytes, {w}}, {weight_bytes, {}}};
        compute.operation_bytes = CheckedSum({packed_bytes, column_bytes, contribution_bytes, acc_bytes}, "transform work");
    }
    const int64_t finalize_bytes = decl.direct_quantize ? col_bytes : acc_bytes;
    // Finalize reads the channel vector for each output pixel. Bounds are
    // scalar arguments evaluated once per finalization call.
    if (conv.operand_source(2)) { compute.ddr_reads.push_back({finalize_bytes, {w}}); }
    for (uint32_t slot : {3U, 4U}) {
        if (conv.operand_source(slot)) { compute.ddr_reads.push_back({int64_t(sizeof(float)), {}}); }
    }
    if (conv.quantized()) {
        compute.ddr_reads.push_back({finalize_bytes, {w}});  // output-channel scale
        compute.ddr_reads.push_back({CheckedProduct({nb, 4, taps}, "correction read bytes"), {}});
        compute.ddr_reads.push_back({2, {}});  // scalar input/output zero points
    }
    compute.compute_ops = CheckedSum({CheckedProduct({2, mb, nb, input_channels, taps}, "matrix compute ops"),
        decl.direct_quantize ? 0 : CheckedProduct({mb, nb, taps}, "scatter compute ops"),
        CheckedProduct({decl.direct_quantize ? mb : width, nb}, "finalize compute ops")}, "total compute ops");
    compute.compute_scale_axes = {w};
    compute.operation_scale_axes = {w};
    // The common schedule evaluator uses int64 counters. Bound its largest
    // whole-tile sum before handing it this declaration; for any macro scale,
    // ceil(W/scale)*scale is less than twice the number of base width blocks.
    const int64_t owned_groups = conv.group() > 1 ?
        ::common::conv_transpose::CeilDiv(nominal_extent[3], problem_channels) : 1;
    const int64_t channel_blocks = ::common::conv_transpose::CeilDiv(problem_channels, nb);
    const int64_t volume_factor = CheckedProduct({2, nominal_extent[0], nominal_extent[1],
        owned_groups, channel_blocks, max_scale, phases}, "scheduled traffic multiplicity");
    int64_t traffic_bound = CheckedSum({matrix_read_bytes, matrix_read_bytes, column_bytes, accumulation_bytes,
        packed_bytes, column_bytes, accumulation_bytes, weight_bytes, compute.operation_bytes, compute.compute_ops,
        pack.operation_bytes},
        "scheduled access/work bound");
    for (const auto * call : {&pack, &compute}) {
        for (const auto & read : call->ddr_reads) {
            traffic_bound = CheckedSum({traffic_bound, read.numel}, "scheduled external access bound");
        }
    }
    CheckedProduct({traffic_bound, volume_factor}, "whole-tile access/work bound");
    std::vector<ScratchFootprint> footprints{
        {"ct_lhs", lhs_bytes, {lhs_bytes}, {w}}, {"ct_col", col_bytes, {col_bytes}, {w}},
        {"ct_rhs", rhs_bytes, {}, {}}
    };
    if (!decl.direct_quantize) { footprints.push_back({"ct_acc", acc_bytes, {acc_bytes}, {w}}); }
    if (scratch.pad) {
        const int64_t pad_reads = CheckedProduct({mb, kp, elem_bytes, taps}, "pad read traffic");
        CheckedProduct({CheckedSum({traffic_bound, scratch.pad, pad_reads}, "padded traffic bound"),
                        volume_factor}, "whole-tile padded access bound");
        footprints.push_back({"ct_pad", scratch.pad, {}, {}});
        auto & packing = decl.direct_quantize ? pack : compute;
        packing.writes.push_back("ct_pad");
        packing.reads.push_back("ct_pad");
        packing.write_numel.push_back(scratch.pad);
        packing.write_scale.emplace_back();  // one fixed-size pad row per pack invocation
        packing.write_tail_clipped_axes.emplace_back();
        packing.read_numel.push_back(pad_reads);
        packing.read_scale.push_back(w);
    }
    std::vector<SpeCallDecl> calls;
    if (decl.direct_quantize) { calls.push_back(std::move(pack)); }
    calls.push_back(std::move(compute));
    decl.problem = DeclareLoopSchedule(std::move(calls), std::move(axes), std::move(footprints));
    return decl;
}

Conv2dIm2colMmt4dDecl DeclareConv2dIm2colMmt4dSchedule(const ::pir::Operation &      conv_op,
                                                       int64_t                       input_channels,
                                                       const std::vector<ir::Expr> & tile_extent,
                                                       const std::vector<int64_t> &  nominal_extent,
                                                       int64_t                       elem_bytes,
                                                       std::size_t                   tcm_capacity,
                                                       int64_t staged_constant_bytes,
                                                       bool    weight_prepared,
                                                       bool    feature_in_tcm,
                                                       std::optional<bool> a_materialized_replay,
                                                       const std::vector<int64_t> * output_halo_before,
                                                       const std::vector<int64_t> * output_halo_after) {
    const auto conv     = conv_op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dOp>();
    const auto conv_bin = conv_op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(conv) || static_cast<bool>(conv_bin), true,
                      ::common::errors::InvalidArgument(
                          "DeclareConv2dIm2colMmt4dSchedule requires Conv2dIm2colMmt4dOp or WithBinary"));
    PADDLE_ENFORCE_EQ(nominal_extent.size(), tile_extent.size(),
                      ::common::errors::InvalidArgument("schedule nominal/active extent rank mismatch"));
    for (const auto size : nominal_extent) {
        PADDLE_ENFORCE_GT(size, 0, ::common::errors::InvalidArgument("schedule nominal capacity must be positive"));
    }

    const int64_t mb         = conv ? conv.mb() : conv_bin.mb();
    const int64_t nb         = conv ? conv.nb() : conv_bin.nb();
    const int64_t kb         = conv ? conv.kb() : conv_bin.kb();
    const bool    perm_inner = conv ? conv.perm_inner() : conv_bin.perm_inner();
    const auto    kernel     = conv ? conv.kernel_size() : conv_bin.kernel_size();
    const auto    format     = conv ? conv.data_format() : conv_bin.data_format();
    const int64_t oc_attr    = conv ? conv.output_channels() : conv_bin.output_channels();
    const int64_t kh         = kernel[0];
    const int64_t kw         = kernel[1];

    const LayoutAxes ax = LayoutAxes::From(format);
    const int64_t    ic = input_channels;
    const int64_t    K  = kh * kw * ic;
    // One group is the whole problem (see ProblemChannelExtent).
    const std::vector<ir::Expr> extent =
        ProblemChannelExtent(tile_extent, ax.c, ConvGroupProblemChannels(&conv_op));
    const int64_t kc = CeilDiv(K, kb);


    // 1x1 s1 group-1 conv: im2col degenerates to an identity copy, so the pack
    // gathers the input directly (no im2col scratch). This holds for a
    // TCM-scratch input too: the direct-input pack then runs with h_tile == 1
    // (the H axis loses its max_scale), which is still cheaper than the extra
    // im2col pass for a pointwise conv.
    // Even trailing-only padding produces valid output points whose value
    // includes bias. The direct pack skips image-invalid rows, so every
    // nonzero spatial padding must retain the im2col path that computes them.
    // The direct-pack fast path is a property of the GEOMETRY, not of the group
    // count: a grouped 1x1 conv's group is a problem partition, so its A row is
    // still one contiguous channel run -- the group's own -- read from the
    // group's channel origin (see conv_group.h and NormalizeInvocationWindow's
    // channel offset).
    const bool is_1x1_s1 = IsUnitPointwiseConv2dIm2colMmt4d(conv_op);
    const bool stage_rhs = !perm_inner;

    // Whole-weight prologue staging (capacity rule).
    const int64_t oc_ext_const      = ConstExtent(extent, ax.c);
    const int64_t nc_full           = oc_ext_const > 0 ? CeilDiv(oc_ext_const, nb) : 0;
    const int64_t weight_full_numel = oc_ext_const > 0 ? kc * nc_full * nb * kb : 0;
    const auto    bias_operand      = conv_op.operand_source(2);
    const int64_t bias_elem_bytes   = TensorElemBytes(bias_operand);
    // Kernel parameter safety follows the logical extent of the PROBLEM this
    // schedule is declared for: a grouped conv's epilogue reads the group's
    // slice of the bias, so the padding is measured against `ocg`, not against
    // the full tensor (which is a multiple of nb on every real grouped model,
    // so pricing the tensor would silently declare NO bias staging while the
    // lowering, correctly, still needs one).
    const int64_t logical_oc        = ConvGroupProblemChannels(&conv_op) > 0
                                          ? ConvGroupProblemChannels(&conv_op)
                                          : oc_attr;
    const int64_t bias_pad_bytes    = BiasPadBytes(logical_oc, nb, bias_operand);
    const int64_t min_feature_bytes = (is_1x1_s1 ? kc * mb * kb : (mb * K + kc * mb * kb)) * elem_bytes;
    // The prepared residency is the STAGED CONSTANT SET (weight + bias + whole
    // scalars) plus the minimum feature staging — both terms the unified check
    // prices when the prepared variant is selected. Pricing the weight alone
    // omitted the bias and flipped boundary layers to whole-weight staging that
    // then overflowed at the unified check.
    const bool    weight_full_fits  = stage_rhs && oc_ext_const > 0 &&
                                     staged_constant_bytes > 0 &&
                                     staged_constant_bytes + min_feature_bytes <=
                                         static_cast<int64_t>(tcm_capacity);



    // Macro-step caps (max_scale), gated on the extent being constant — a
    // symbolic (boundary tail-clamped) spatial extent keeps the single block.
    // The H axis is a base-step-1 block axis folded into a flat M after the W
    // macro step covers the whole row; the 1x1 s1 pack reads the NHWC feature
    // in place with a UNIFORM W stride and cannot flatten (the H-boundary
    // stride is not uniform), so only the im2col path scales H.
    int64_t h_max_scale = 1;
    const int64_t oh_ext = ConstExtent(extent, ax.h);
    if (oh_ext > 0 && !is_1x1_s1) h_max_scale = oh_ext;
    int64_t w_max_scale = 1;
    const int64_t ow_ext = ConstExtent(extent, ax.w);
    if (ow_ext > 0 && mb > 0) w_max_scale = CeilDiv(ow_ext, mb);
    int64_t n_max_scale = 1;
    if (oc_ext_const > 0 && nb > 0) n_max_scale = CeilDiv(oc_ext_const, nb);


    ir::Var n("n"), oh("oh"), wi("wi"), ocb("ocb");

    // One DEFAULT order (n, oh, wi, ocb); the solver reorders the block axes —
    // ocb is allowed to cross the element axis oh (allow_interchange) so the
    // whole-weight / per-block staging choice is the cost model's, not a
    // declarer-side `ocb_outer` bool.
    std::vector<LoopAxis> solve_axes = {
        { n,   extent[ax.n], 0 },
        { oh,  extent[ax.h], 1, h_max_scale },
        { wi,  extent[ax.w], mb, w_max_scale },
        { ocb, extent[ax.c], nb, n_max_scale, /*allow_interchange=*/true },
    };
    solve_axes[0].output_axis         = ax.n;
    solve_axes[1].output_axis         = ax.h;
    solve_axes[2].output_axis         = ax.w;
    solve_axes[2].allow_macro_steps_with_halo = true;
    solve_axes[3].output_axis         = ax.c;
    // H folds rows into one flat M only once W covers the full row (the flat M
    // is contiguous only then).
    solve_axes[1].requires_full = wi;

    // Weight-copy facts: whole-weight staging hoists it out of every loop (empty
    // deps), per-block staging depends on {ocb} and its numel scales with the N
    // macro step.
    const std::vector<ir::Var> weight_deps  = weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb };
    const std::vector<int64_t> weight_numel = weight_full_fits ? std::vector<int64_t>{ weight_full_numel }
                                                               : std::vector<int64_t>{ kc * nb * kb };
    const std::vector<ir::Var> weight_scale = weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb };

    // --- 2D [M, N] materialization gate -----------------------------------
    // The whole local spatial extent may fold into ONE full-M A matrix:
    // (im2col +) pack run once above every loop, and the N loop re-runs only
    // weight staging + mmt4d against the shared A. This covers BOTH feature
    // forms: the explicit-im2col gather (a non-pointwise geometry) and the 1x1
    // s1 direct-input pack (the input slice IS the im2col output — no
    // transient, and the flat [n*h*w, ic] read is exactly the uniform-stride
    // pack spe_pack wants, which the four-axis pointwise schedule could never
    // fold over H).
    //
    // Capacity uses the SUM view (see Conv2dIm2colMmt4dDecl::a_materialized):
    // the im2col transient (non-pointwise only) + packed A + one weight
    // N-block (+ bias pad), plus the staged-constant set under weight_prepared
    // — the prepared weight lives alongside BOTH phases. Batch > 1 keeps the
    // four-axis schedule (the A matrix is per-batch there; a deps={n} variant
    // can extend this later).
    bool a_materialized = false;
    int64_t m_full = 0;    // local spatial positions per batch
    int64_t mc_full = 0;   // ceil(m_full / mb) packed M blocks
    int64_t a_pack_numel = 0;
    {
        // Nominal capacity is an explicit plan/storage fact. Runtime active
        // extents can have arbitrary equivalent clipping expressions; only
        // h_count/w_count and loop bounds consume those expressions.
        const int64_t n_nominal  = nominal_extent[ax.n];
        const int64_t oh_nominal = nominal_extent[ax.h];
        const int64_t ow_nominal = nominal_extent[ax.w];
        if (n_nominal == 1) {
            // The consumer halo widens the window the lowering materializes; a
            // 2D problem carries no oh/wi axis for the post-hoc widening, so
            // the gate must price nominal ⊕ halo directly (the four-axis
            // problems widen through WidenLoopScheduleForOutputHalo instead).
            int64_t halo_h = 0, halo_w = 0;
            if (output_halo_before != nullptr && output_halo_after != nullptr) {
                if (static_cast<std::size_t>(ax.h) < output_halo_before->size()) {
                    halo_h = (*output_halo_before)[ax.h] + (*output_halo_after)[ax.h];
                }
                if (static_cast<std::size_t>(ax.w) < output_halo_before->size()) {
                    halo_w = (*output_halo_before)[ax.w] + (*output_halo_after)[ax.w];
                }
            }
            // The pointwise (1x1 s1) materialized pack reads the window as
            // ONE flat [n*h*w, ic] matrix — sound only while the W window is
            // a single contiguous image row (halo_w == 0 and, whenever
            // multiple H rows are flattened, W is untiled so row pitch equals
            // ow_nominal * in_iw_stride). The im2col gather and the direct-conv
            // pack bounds-check per axis and do not need this.
            int64_t in_w = -1;
            if (const auto in_val = conv_op.operand_source(0)) {
                if (const auto in_tensor = in_val.type().dyn_cast<::pir::DenseTensorType>()) {
                    if (static_cast<std::size_t>(ax.w) < static_cast<std::size_t>(in_tensor.dims().size())) {
                        in_w = in_tensor.dims()[ax.w];
                    }
                }
            }
            const int64_t oh_widened = oh_nominal + halo_h;
            const bool    w_window_flat =
                !is_1x1_s1 || (halo_w == 0 && (oh_widened == 1 || (in_w > 0 && ow_nominal == in_w)));
            m_full       = w_window_flat ? oh_widened * (ow_nominal + halo_w) : 0;
            // An empty window (the veto above, or a degenerate extent) must
            // NOT fall through to the sum gate below: a zero phase_sum always
            // fits, and an empty 2D problem would be stamped as a materialized
            // decision the lowering then replays over the real window.
            mc_full      = (m_full + mb - 1) / mb;
            a_pack_numel = mc_full * kc * mb * kb;
            const int64_t im2col_bytes = is_1x1_s1 ? 0 : m_full * K * elem_bytes;
            const int64_t weight_phase = weight_prepared ? 0 :
                                          (weight_full_fits ? weight_full_numel : kc * nb * kb) * elem_bytes;
            const int64_t phase_sum    = im2col_bytes + a_pack_numel * elem_bytes + weight_phase + bias_pad_bytes;
            a_materialized             = m_full > 0 &&
                             phase_sum + (weight_prepared ? staged_constant_bytes : 0) <=
                                 static_cast<int64_t>(tcm_capacity);
        }
    }
    if (a_materialized_replay.has_value()) {
        // A stamped decision pins the problem shape in BOTH directions: the
        // lowering's capacity inputs differ from the search's (no
        // staged-constant set), so an unpinned gate could return the other
        // shape and the apply-side axis-count check would reject the stamped
        // order.
        if (*a_materialized_replay) {
            PADDLE_ENFORCE_EQ(m_full > 0, true,
                              ::common::errors::InvalidArgument(
                                  "a stamped 2D-materialized decision requires constant nominal spatial extents"));
            a_materialized = true;
        } else {
            a_materialized = false;
        }
    }

    if (a_materialized) {
        // The 2D problem: [n (element), ocb (N block)]. The M axis lives inside
        // the mmt4d kernel (its m parameter spans the whole local extent; the
        // kernel loops m in mb blocks internally), so no oh/wi axes exist and
        // the A-side facts carry EMPTY loop_deps — the placement rule hoists
        // them above every loop, ahead of the N loop's weight staging.
        std::vector<LoopAxis> axes2d = {
            { n,   extent[ax.n], 0 },
            { ocb, extent[ax.c], nb, n_max_scale, /*allow_interchange=*/true },
        };
        axes2d[0].output_axis = ax.n;
        axes2d[1].output_axis = ax.c;

        std::vector<SpeCallDecl> facts2d;
        facts2d.push_back({ ir::Expr(), {}, {}, {}, {}, {}, 1, kCallEpilogueInit, false });
        if (bias_pad_bytes > 0 && !weight_prepared) {
            facts2d.push_back({ ir::Expr(),
                                {},
                                { "bias_pad" },
                                {},
                                { bias_pad_bytes / bias_elem_bytes },
                                {},
                                1,
                                kCallBiasStage,
                                false });
        }
        // A-side prepare: one full-M (im2col +) pack above every loop (empty
        // deps). The feature read is the whole local gather — M_local x K,
        // read ONCE, against the four-axis schedule's once-per-(oh, wi, ocb)
        // re-read of the same feature rows. The pointwise form packs the input
        // directly (no transient), so the pack itself carries the feature
        // read.
        if (!is_1x1_s1) {
            SpeCallDecl im2col_full{ ir::Expr(),
                                     {},
                                     { "temp_im2col" },
                                     {},
                                     { m_full * K },
                                     {},
                                     kGatherWriteCost,
                                     kCallIm2col,
                                     false };
            ExternalReadAccess feature_read_full{ m_full * K, {} };
            if (feature_in_tcm) {
                im2col_full.tcm_tensor_reads = { feature_read_full };
            } else {
                im2col_full.ddr_reads = { feature_read_full };
            }
            facts2d.push_back(std::move(im2col_full));
            facts2d.push_back({ ir::Expr(), {}, { "temp_pack" }, { "temp_im2col" }, { a_pack_numel }, {},
                               kPackWriteCost, kCallPack, false });
        } else {
            SpeCallDecl pack_full{ ir::Expr(), {}, { "temp_pack" }, {}, { a_pack_numel }, {}, kPackWriteCost,
                                   kCallPack, false };
            ExternalReadAccess feature_read_full{ m_full * K, {} };
            if (feature_in_tcm) {
                pack_full.tcm_tensor_reads = { feature_read_full };
            } else {
                pack_full.ddr_reads = { feature_read_full };
            }
            facts2d.push_back(std::move(pack_full));
        }
        // Weight staging: the same whole-vs-per-block facts as the four-axis
        // schedule.
        if (stage_rhs && !weight_prepared) {
            facts2d.push_back({ ir::Expr(), weight_deps, { "mmt4d_weight_tcm" }, {}, weight_numel, weight_scale, 1,
                               kCallWeightCopy, false });
        }
        {
            std::vector<std::string> compute_reads{ "temp_pack" };
            if (stage_rhs) {
                compute_reads.push_back("mmt4d_weight_tcm");
            }
            SpeCallDecl compute{ ir::Expr(), { n, ocb }, {}, std::move(compute_reads), {}, {}, 1, kCallCompute,
                                 /*writes_disjoint_output=*/true };
            compute.compute_ops        = 2 * mc_full * mb * nb * K;
            compute.compute_scale_axes = { ocb };
            facts2d.push_back(std::move(compute));
        }
        for (auto & fact : facts2d) {
            fact.access_elem_bytes = elem_bytes;
            if (fact.id == kCallWeightCopy) {
                fact.ddr_reads = {
                    ExternalReadAccess{weight_numel.front(),
                                       weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb }}
                };
            }
            if (fact.id == kCallBiasStage) {
                fact.access_elem_bytes = bias_elem_bytes;
                fact.ddr_reads = { ExternalReadAccess{ logical_oc, {}, bias_elem_bytes } };
            }
            if (fact.id != kCallCompute) continue;
            fact.read_numel.reserve(fact.reads.size());
            fact.read_scale.reserve(fact.reads.size());
            for (const auto & buffer : fact.reads) {
                if (buffer == "temp_pack") {
                    // The whole packed A is read once per N block.
                    fact.read_numel.push_back(a_pack_numel);
                    fact.read_scale.emplace_back();
                } else if (buffer == "mmt4d_weight_tcm") {
                    fact.read_numel.push_back(kc * nb * kb);
                    fact.read_scale.push_back(ocb);
                } else {
                    fact.read_numel.push_back(0);
                    fact.read_scale.emplace_back();
                }
            }
            if (!stage_rhs) {
                fact.ddr_reads = {
                    ExternalReadAccess{kc * nb * kb, { ocb }}
                };
            }
            if (bias_pad_bytes > 0 && !weight_prepared) {
                fact.reads.push_back("bias_pad");
                fact.read_numel.push_back(nb);
                fact.read_scale.push_back(ocb);
                fact.read_elem_bytes.resize(fact.reads.size(), 0);
                fact.read_elem_bytes.back() = bias_elem_bytes;
            } else if (weight_prepared) {
                fact.reads.push_back("prepared_bias");
                fact.read_numel.push_back(nb);
                fact.read_scale.push_back(ocb);
                fact.read_elem_bytes.resize(fact.reads.size(), 0);
                fact.read_elem_bytes.back() = bias_elem_bytes;
            } else {
                fact.ddr_reads.push_back(ExternalReadAccess{ nb, { ocb }, bias_elem_bytes });
            }
        }

        // Footprints under the SUM view (the gate above): the im2col
        // transient, the packed A, and the long-lived weight/bias stages all
        // priced together. The physical layout's true peak is lower (the
        // transient dies before the weight staging is born), but the search's
        // per-op level-B model holds every buffer of one op at a single point
        // — under-declaring the transient is what let the search accept groups
        // the physical layout then overflowed.
        std::vector<ScratchFootprint> footprints2d;
        if (!is_1x1_s1) {
            footprints2d.push_back({ "temp_im2col", m_full * K * elem_bytes, {}, {} });
        }
        footprints2d.push_back({ "temp_pack", a_pack_numel * elem_bytes, {}, {} });
        if (bias_pad_bytes > 0 && !weight_prepared) {
            footprints2d.push_back({ "bias_pad", bias_pad_bytes, {}, {} });
        }
        if (stage_rhs && !weight_prepared) {
            if (weight_full_fits) {
                footprints2d.push_back({ "mmt4d_weight_tcm", weight_full_numel * elem_bytes, {}, {} });
            } else {
                footprints2d.push_back(
                    { "mmt4d_weight_tcm", kc * nb * kb * elem_bytes, { kc * nb * kb * elem_bytes }, { ocb } });
            }
        }
        return { DeclareDenseSchedule(std::move(facts2d), std::move(axes2d), std::move(footprints2d), &conv_op, nb,
                                      weight_prepared, ConvGroupProblemChannels(&conv_op)),
                 is_1x1_s1, stage_rhs, weight_full_fits, weight_full_numel, nc_full,
                 /*a_materialized=*/true };
    }

    std::vector<SpeCallDecl> facts;
    facts.push_back({ ir::Expr(), {}, {}, {}, {}, {}, 1, kCallEpilogueInit, false });
    // The padded-bias stage is a TILE-BODY copy only in per-block mode. Under
    // prepare the group_prepare segment stages the bias already PADDED (the
    // prepared buffer's resident layout), so no per-tile pad copy exists and
    // the compute reads the prepared buffer directly.
    if (bias_pad_bytes > 0 && !weight_prepared) {
        facts.push_back({ ir::Expr(),
                          {},
                          { "bias_pad" },
                          {},
                          { bias_pad_bytes / bias_elem_bytes },
                          {},
                          1,
                          kCallBiasStage,
                          false });
    }
    // `weight_prepared` implies whole staging (the caller only prepares a weight
    // that fits whole), so the weight_copy fact and the mmt4d_weight_tcm
    // footprint disappear — the copy lives in the group_prepare segment OUTSIDE
    // the loop schedule, and its TCM occupancy is priced once by the level-A
    // budget instead of again by the solver's footprint sum.
    if (stage_rhs && !weight_prepared) {
        facts.push_back({ ir::Expr(), weight_deps, { "mmt4d_weight_tcm" }, {}, weight_numel, weight_scale, 1,
                          kCallWeightCopy, false });
    }
    // The selected input base includes the output block's batch coordinate.
    // Keep that real dependency explicit; n is already outside oh/wi in every
    // legal frozen order, so call placement and traffic remain unchanged.
    if (is_1x1_s1) {
        facts.push_back({ ir::Expr(), { n, oh, wi }, { "temp_pack" }, {}, { kc * mb * kb }, { wi }, kPackWriteCost,
                          kCallPack, false });
    } else {
        // Only non-pointwise geometries reach the explicit im2col path now, so
        // its access is always the strided/receptive-field gather.
        const int64_t im2col_cost = kGatherWriteCost;
        facts.push_back({
            ir::Expr(), { n, oh, wi },
             { "temp_im2col" },
             {},
             { mb * K },
             { wi },
             im2col_cost, kCallIm2col, false
        });
        facts.push_back({ ir::Expr(), { n, oh, wi }, { "temp_pack" }, { "temp_im2col" }, { kc * mb * kb }, { wi },
                          kPackWriteCost, kCallPack, false });
    }
    {
        std::vector<std::string> compute_reads{ "temp_pack" };
        if (stage_rhs) {
            compute_reads.push_back("mmt4d_weight_tcm");
        }
        facts.push_back({ ir::Expr(), { n, oh, wi, ocb }, {}, std::move(compute_reads), {}, {}, 1, kCallCompute,
                          /*writes_disjoint_output=*/true });
    }
    for (auto & fact : facts) {
        fact.access_elem_bytes = elem_bytes;
        if (fact.id == kCallWeightCopy) {
            fact.ddr_reads = {
                ExternalReadAccess{weight_numel.front(),
                                   weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb }}
            };
        }
        if ((fact.id == kCallPack && is_1x1_s1) || (fact.id == kCallIm2col && !is_1x1_s1)) {
            ExternalReadAccess feature_read{ mb * K, { wi } };
            if (!is_1x1_s1) {
                feature_read.scale_axes.push_back(oh);
            }
            if (feature_in_tcm) {
                fact.tcm_tensor_reads = { std::move(feature_read) };
            } else {
                fact.ddr_reads = { std::move(feature_read) };
            }
        }
        if (fact.id == kCallBiasStage) {
            fact.access_elem_bytes = bias_elem_bytes;
            fact.ddr_reads         = {
                ExternalReadAccess{ logical_oc, {}, bias_elem_bytes }
            };
        }
        if (fact.id != kCallCompute) continue;
        fact.read_numel.reserve(fact.reads.size());
        fact.read_scale.reserve(fact.reads.size());
        for (const auto & buffer : fact.reads) {
            if (buffer == "temp_pack") {
                // The packed lhs is a macro-step-shaped scratch. Its footprint
                // carries BOTH W and optional H folding; using one explicit
                // scale axis under-counted H-folded reads.
                fact.read_numel.push_back(0);
                fact.read_scale.emplace_back();
            } else if (buffer == "mmt4d_weight_tcm") {
                fact.read_numel.push_back(kc * nb * kb);
                fact.read_scale.push_back(ocb);
            } else {
                fact.read_numel.push_back(0);
                fact.read_scale.emplace_back();
            }
        }
        // perm_inner=true consumes the packed rhs directly from DDR. It has no
        // local scratch-buffer name, but its per-call N-block access still
        // participates in placement/macro-step traffic.
        if (!stage_rhs) {
            fact.ddr_reads = {
                ExternalReadAccess{kc * nb * kb, { ocb }}
            };
        }
        if (bias_pad_bytes > 0 && !weight_prepared) {
            fact.reads.push_back("bias_pad");
            fact.read_numel.push_back(nb);
            fact.read_scale.push_back(ocb);
            fact.read_elem_bytes.resize(fact.reads.size(), 0);
            fact.read_elem_bytes.back() = bias_elem_bytes;
        } else if (weight_prepared) {
            // The prepared bias buffer (padded when OC is misaligned) is read
            // in place from TCM — the pad copy lives in group_prepare.
            fact.reads.push_back("prepared_bias");
            fact.read_numel.push_back(nb);
            fact.read_scale.push_back(ocb);
            fact.read_elem_bytes.resize(fact.reads.size(), 0);
            fact.read_elem_bytes.back() = bias_elem_bytes;
        } else {
            fact.ddr_reads.push_back(ExternalReadAccess{ nb, { ocb }, bias_elem_bytes });
        }
        fact.compute_ops        = 2 * mb * nb * K;
        fact.compute_scale_axes = { oh, wi, ocb };
    }

    std::vector<ScratchFootprint> footprints;
    // The H fold is only legal once W covers the full row (requires_full), so
    // the footprint's H term prices a whole W row per +1 H step: the flat-M
    // scratch holds w_scale x h_scale blocks, and at the only legal H folds
    // w_scale == w_max_scale, so scale_h = per-block * w_max_scale.
    const int64_t im2col_h_step = mb * K * elem_bytes * w_max_scale;
    const int64_t pack_h_step   = kc * mb * kb * elem_bytes * w_max_scale;
    if (!is_1x1_s1) {
        footprints.push_back({ "temp_im2col", mb * K * elem_bytes,
                               { mb * K * elem_bytes, im2col_h_step }, { wi, oh } });
    }
    footprints.push_back({ "temp_pack", kc * mb * kb * elem_bytes,
                           { kc * mb * kb * elem_bytes, pack_h_step }, { wi, oh } });
    if (bias_pad_bytes > 0 && !weight_prepared) {
        footprints.push_back({ "bias_pad", bias_pad_bytes, {}, {} });
    }
    if (stage_rhs && !weight_prepared) {
        if (weight_full_fits) {
            footprints.push_back({ "mmt4d_weight_tcm", weight_full_numel * elem_bytes, {}, {} });
        } else {
            footprints.push_back(
                { "mmt4d_weight_tcm", kc * nb * kb * elem_bytes, { kc * nb * kb * elem_bytes }, { ocb } });
        }
    }

    return { DeclareDenseSchedule(std::move(facts), solve_axes, std::move(footprints), &conv_op, nb,
                                  weight_prepared, ConvGroupProblemChannels(&conv_op)),
             is_1x1_s1, stage_rhs, weight_full_fits, weight_full_numel, nc_full };
}

Conv2dExpandIm2colMmt4dDecl DeclareConv2dExpandIm2colMmt4dSchedule(
    const ::paddle::dialect::Conv2dExpandIm2colMmt4dOp & conv,
    int64_t                                             input_channels,
    const std::vector<ir::Expr> &                       extent,
    const std::vector<int64_t> &                        nominal_extent,
    int64_t                                             elem_bytes,
    std::size_t                                         tcm_capacity,
    int64_t                                             staged_constant_bytes,
    bool                                                weight_prepared,
    bool                                                feature_in_tcm) {
    PADDLE_ENFORCE_EQ(nominal_extent.size(), extent.size(),
                      ::common::errors::InvalidArgument("schedule nominal/active extent rank mismatch"));
    for (const auto size : nominal_extent) {
        PADDLE_ENFORCE_GT(size, 0, ::common::errors::InvalidArgument("schedule nominal capacity must be positive"));
    }

    const int64_t mb = conv.mb();
    const int64_t nb = conv.nb();
    const int64_t kb = conv.kb();
    const auto    kernel = conv.kernel_size();  // EXPANDED [kh, kw_expand]
    PADDLE_ENFORCE_EQ(kernel.size(), 2U,
                      ::common::errors::InvalidArgument("expanded im2col kernel_size must be [kh, kw_expand]"));
    const auto strides = conv.strides();
    PADDLE_ENFORCE_EQ(strides.size(), 2U, ::common::errors::InvalidArgument("expanded im2col needs two strides"));

    const LayoutAxes ax = LayoutAxes::From(conv.data_format());
    // The reduction domain is the EXPANDED one: kh * kw_expand * channel_align.
    // It is exactly what the fused pack emits as its A columns and what the
    // expanded weight pack produced as its K, so the two agree by construction.
    const int64_t K  = kernel[0] * kernel[1] * input_channels;
    const int64_t kc = CeilDiv(K, kb);

    const int64_t oc_ext_const    = ConstExtent(extent, ax.c);
    const int64_t nc_full         = oc_ext_const > 0 ? CeilDiv(oc_ext_const, nb) : 0;
    const int64_t weight_full_numel = oc_ext_const > 0 ? kc * nc_full * nb * kb : 0;

    const auto    bias_operand    = conv.operation()->operand_source(2);
    const int64_t bias_elem_bytes = TensorElemBytes(bias_operand);
    const int64_t logical_oc      = conv.output_channels();
    const int64_t bias_pad_bytes  = BiasPadBytes(logical_oc, nb, bias_operand);

    // One output row's packed A: the base macro step of the `oh` axis.
    const int64_t ow_row = nominal_extent[ax.w];
    const int64_t mc_row = CeilDiv(ow_row, mb);
    const int64_t a_pack_row      = mc_row * kc * mb * kb;
    const int64_t a_pack_row_bytes = a_pack_row * elem_bytes;

    // Whole-weight staging must leave room for the minimum feature staging --
    // one row's packed A -- alongside the staged constant set. Same rule shape
    // as the general im2col declarer; the only difference is which "minimum
    // feature" applies, because here the A side has no im2col transient.
    //
    // There is no PER-BLOCK weight staging in this form: with no `ocb` loop
    // there is no smaller repeated slice to stage, so a weight that does not
    // fit whole is read straight from DDR by the compute call (the same shape
    // the general declarer's `!stage_rhs` branch uses). Declaring a per-block
    // copy here would price a copy the lowering never emits.
    const bool weight_full_fits = oc_ext_const > 0 && staged_constant_bytes > 0 &&
                                  staged_constant_bytes + a_pack_row_bytes <= static_cast<int64_t>(tcm_capacity);
    const bool stage_weight = weight_full_fits && !weight_prepared;

    // Macro-step cap on the H axis, gated on the extent being constant -- a
    // symbolic (boundary tail-clamped) spatial extent keeps the single row.
    int64_t h_max_scale = 1;
    const int64_t oh_ext = ConstExtent(extent, ax.h);
    if (oh_ext > 0) {
        h_max_scale = oh_ext;
    }

    ir::Var n("n"), oh("oh");
    std::vector<LoopAxis> axes = {
        { n,  extent[ax.n], 0 },
        { oh, extent[ax.h], 1, h_max_scale },
    };
    axes[0].output_axis = ax.n;
    axes[1].output_axis = ax.h;

    std::vector<SpeCallDecl> facts;
    facts.push_back({ ir::Expr(), {}, {}, {}, {}, {}, 1, kCallEpilogueInit, false });
    if (bias_pad_bytes > 0 && !weight_prepared) {
        facts.push_back({ ir::Expr(),
                          {},
                          { "bias_pad" },
                          {},
                          { bias_pad_bytes / bias_elem_bytes },
                          {},
                          1,
                          kCallBiasStage,
                          false });
    }
    // The fused im2col + pack, one call per `oh` step. Its write volume is one
    // row's packed A at the base step and scales with the oh macro step.
    {
        SpeCallDecl pack{ ir::Expr(),
                          { n, oh },
                          { "temp_pack" },
                          {},
                          { a_pack_row },
                          { oh },
                          kGatherWriteCost,
                          kCallPack,
                          false };
        ExternalReadAccess feature_read{ ow_row * K, { oh } };
        if (feature_in_tcm) {
            pack.tcm_tensor_reads = { feature_read };
        } else {
            pack.ddr_reads = { feature_read };
        }
        facts.push_back(std::move(pack));
    }
    if (stage_weight) {
        // One contiguous copy above every loop: the whole packed weight, hoisted
        // by its empty dependency set.
        facts.push_back(
            { ir::Expr(), {}, { "mmt4d_weight_tcm" }, {}, { weight_full_numel }, {}, 1, kCallWeightCopy, false });
    }
    {
        std::vector<std::string> compute_reads{ "temp_pack" };
        if (stage_weight) {
            compute_reads.push_back("mmt4d_weight_tcm");
        }
        SpeCallDecl compute{ ir::Expr(), { n, oh }, {}, std::move(compute_reads), {}, {}, 1, kCallCompute,
                             /*writes_disjoint_output=*/true };
        compute.compute_ops        = 2 * mc_row * mb * nb * K;
        compute.compute_scale_axes = { oh };
        facts.push_back(std::move(compute));
    }
    for (auto & fact : facts) {
        fact.access_elem_bytes = elem_bytes;
        if (fact.id == kCallWeightCopy) {
            fact.ddr_reads = { ExternalReadAccess{ weight_full_numel, {} } };
        }
        if (fact.id == kCallBiasStage) {
            fact.access_elem_bytes = bias_elem_bytes;
            fact.ddr_reads         = { ExternalReadAccess{ logical_oc, {}, bias_elem_bytes } };
        }
        if (fact.id != kCallCompute) {
            continue;
        }
        fact.read_numel.reserve(fact.reads.size());
        fact.read_scale.reserve(fact.reads.size());
        for (const auto & buffer : fact.reads) {
            if (buffer == "temp_pack") {
                fact.read_numel.push_back(a_pack_row);
                fact.read_scale.push_back(oh);
            } else if (buffer == "mmt4d_weight_tcm") {
                fact.read_numel.push_back(weight_full_numel);
                fact.read_scale.emplace_back();
            } else {
                fact.read_numel.push_back(0);
                fact.read_scale.emplace_back();
            }
        }
        if (!stage_weight) {
            fact.ddr_reads = { ExternalReadAccess{ weight_full_numel, {} } };
        }
        if (bias_pad_bytes > 0 && !weight_prepared) {
            fact.reads.push_back("bias_pad");
            fact.read_numel.push_back(nb);
            fact.read_scale.push_back(oh);
            fact.read_elem_bytes.resize(fact.reads.size(), 0);
            fact.read_elem_bytes.back() = bias_elem_bytes;
        } else if (weight_prepared) {
            fact.reads.push_back("prepared_bias");
            fact.read_numel.push_back(nb);
            fact.read_scale.push_back(oh);
            fact.read_elem_bytes.resize(fact.reads.size(), 0);
            fact.read_elem_bytes.back() = bias_elem_bytes;
        } else {
            fact.ddr_reads.push_back(ExternalReadAccess{ nb, { oh }, bias_elem_bytes });
        }
    }

    std::vector<ScratchFootprint> footprints;
    footprints.push_back({ "temp_pack", a_pack_row_bytes, { a_pack_row_bytes }, { oh } });
    if (bias_pad_bytes > 0 && !weight_prepared) {
        footprints.push_back({ "bias_pad", bias_pad_bytes, {}, {} });
    }
    if (stage_weight) {
        footprints.push_back({ "mmt4d_weight_tcm", weight_full_numel * elem_bytes, {}, {} });
    }

    Conv2dExpandIm2colMmt4dDecl decl;
    decl.problem = DeclareDenseSchedule(std::move(facts), std::move(axes), std::move(footprints), conv.operation(), nb,
                                        weight_prepared);
    decl.stage_rhs         = stage_weight;
    decl.weight_full_fits  = weight_full_fits;
    decl.weight_full_numel = weight_full_numel;
    decl.nc_full           = nc_full;
    decl.kc                = kc;
    return decl;
}

Conv2dDirectDecl DeclareConv2dDirectSchedule(const ::paddle::dialect::Conv2dDirectOp & conv,
                                             int64_t                                  input_channels,
                                             const std::vector<ir::Expr> &             tile_extent,
                                             const std::vector<int64_t> &              nominal_extent,
                                             int64_t                                  elem_bytes,
                                             std::size_t                              tcm_capacity,
                                             int64_t                                  staged_constant_bytes,
                                             bool                                     weight_prepared,
                                             std::optional<bool>                      a_materialized_replay,
                                             const std::vector<int64_t> *              output_halo_before,
                                             const std::vector<int64_t> *              output_halo_after,
                                             bool                                     allow_compact_rows,
                                             bool                                     feature_in_tcm,
                                             bool                                     stage_rhs) {
    stage_rhs = stage_rhs && !weight_prepared;
    PADDLE_ENFORCE_EQ(nominal_extent.size(), tile_extent.size(),
                      ::common::errors::InvalidArgument("schedule nominal/active extent rank mismatch"));
    for (const auto size : nominal_extent) {
        PADDLE_ENFORCE_GT(size, 0, ::common::errors::InvalidArgument("schedule nominal capacity must be positive"));
    }

    const int64_t mb      = conv.mb();
    const int64_t nb      = conv.nb();
    const int64_t kb      = conv.kb();
    const auto    strides = conv.strides();
    const auto    kernel  = conv.kernel_size();
    const int64_t kh      = kernel[0];
    const int64_t kw      = kernel[1];
    const int64_t sh      = strides[0];
    const int64_t sw      = strides[1];

    const LayoutAxes ax = LayoutAxes::From(conv.data_format());
    const int64_t    ic = input_channels;
    // One group is the whole problem (see ProblemChannelExtent).
    const std::vector<ir::Expr> extent =
        ProblemChannelExtent(tile_extent, ax.c, ConvGroupProblemChannels(conv.operation()));
    const int64_t kc = CeilDiv(ic, kb);

    const int64_t mr        = mb / sw;
    int64_t mc_window = (mr * sw + kw - 1 + mb - 1) / mb;  // ceil((mr*sw + kw - 1)/mb)

    // A single W step whose valid receptive field fits one packed block can
    // share compact rows. IME2 still loads a second block for invalid M lanes:
    // pack one extra complete row so the final load remains initialized and
    // in bounds. Multi-step W and W-halo keep the conservative row layout.
    const int64_t nominal_w = nominal_extent[ax.w];
    const auto has_w_halo = [&](const std::vector<int64_t> * halo) {
        return halo != nullptr && static_cast<size_t>(ax.w) < halo->size() && (*halo)[ax.w] != 0;
    };
    const bool compact_rows = allow_compact_rows && nominal_w <= mr &&
                              (nominal_w - 1) * sw + kw <= mb && mc_window == 2 &&
                              !has_w_halo(output_halo_before) && !has_w_halo(output_halo_after);
    const int64_t pack_guard_rows = compact_rows ? 1 : 0;
    if (compact_rows) mc_window = 1;
    const int64_t per_block_pack = (kh + pack_guard_rows) * kc * mb * kb * elem_bytes;

    const int64_t oc_ext_const      = ConstExtent(extent, ax.c);
    const int64_t nc_full           = oc_ext_const > 0 ? CeilDiv(oc_ext_const, nb) : 0;
    const int64_t weight_full_numel = oc_ext_const > 0 ? kc * nc_full * kh * kw * nb * kb : 0;
    const int64_t bias_elem_bytes   = TensorElemBytes(conv.operation()->operand_source(2));
    const int64_t min_feature_bytes = per_block_pack * mc_window;
    // See DeclareConv2dIm2colMmt4dSchedule: the prepared residency is the staged
    // constant set (weight + bias + whole scalars) + the feature pack, priced
    // together so the prepared rule and the unified check agree.
    const bool    weight_full_fits  = oc_ext_const > 0 &&
                                     staged_constant_bytes > 0 &&
                                     staged_constant_bytes + min_feature_bytes <=
                                         static_cast<int64_t>(tcm_capacity);

    int64_t w_max_scale = 1;
    const int64_t ow_ext = ConstExtent(extent, ax.w);
    if (ow_ext > 0 && mr > 0) w_max_scale = CeilDiv(ow_ext, mr);
    int64_t h_max_scale = 1;
    const int64_t oh_ext = ConstExtent(extent, ax.h);
    if (oh_ext > 0) h_max_scale = oh_ext;
    int64_t n_max_scale = 1;
    if (oc_ext_const > 0 && nb > 0) n_max_scale = CeilDiv(oc_ext_const, nb);

    ir::Var n("n"), oh("oh"), wi("wi"), ocb("ocb");

    std::vector<LoopAxis> solve_axes = {
        { n,   extent[ax.n], 0 },
        { oh,  extent[ax.h], 1, h_max_scale },
        { wi,  extent[ax.w], mr, w_max_scale },
        { ocb, extent[ax.c], nb, n_max_scale, /*allow_interchange=*/true },
    };
    solve_axes[0].output_axis         = ax.n;
    solve_axes[1].output_axis         = ax.h;
    solve_axes[1].allow_macro_steps_with_halo = true;
    solve_axes[2].output_axis         = ax.w;
    solve_axes[2].allow_macro_steps_with_halo = true;
    solve_axes[3].output_axis         = ax.c;
    // A multi-row direct tile shares the packed input-row slab. Its footprint
    // is bilinear in H and W; requiring the W macro step to be full makes the H
    // coefficient exact and lets the generic linear footprint model price it.
    solve_axes[1].requires_full = wi;

    const std::vector<ir::Var> weight_deps  = weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb };
    const std::vector<int64_t> weight_numel = weight_full_fits ? std::vector<int64_t>{ weight_full_numel }
                                                               : std::vector<int64_t>{ kc * kh * kw * nb * kb };
    const std::vector<ir::Var> weight_scale = weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb };

    // --- 2D [n, ocb] materialization gate ----------------------------------
    // The whole local window may pack ONCE into the full direct-conv A slab
    // [packed_h, mc, kc, mb, kb] — input-row slabs, one
    // spe_direct_conv2d_pack call above every loop — and the N loop re-runs
    // only weight staging + spe_direct_conv2d_v2 against the shared pack. The
    // compute kernel already walks h x m internally (its a_ptr advances by
    // a_row_stride per output row and (m_index / mr) blocks per W block), so
    // the materialized call is the four-axis call with h_tile / m_tile set to
    // the FULL window: packed_h = kh + (H_win - 1) * sh input rows, and
    // mc = ceil(W_win / mr) - 1 + mc_window pack blocks (the last output W
    // block's window overhang — see LowerConv2dDirect). Capacity uses the SUM
    // view (see Conv2dIm2colMmt4dDecl::a_materialized): the full pack plus
    // the selected RHS footprint (zero for DDR), plus the prepared constant
    // set when weight_prepared. Local staging prices its selected weight slab.
    // Batch > 1 keeps the four-axis schedule (the pack is per-batch).
    bool a_materialized = false;
    int64_t pack_numel_full = 0;
    {
        const int64_t n_nominal  = nominal_extent[ax.n];
        const int64_t oh_nominal = nominal_extent[ax.h];
        const int64_t ow_nominal = nominal_extent[ax.w];
        if (n_nominal == 1 && mr > 0) {
            // The consumer halo widens the window the lowering materializes
            // (see the im2col declarer's gate — a 2D problem is widened here,
            // a four-axis problem post-hoc).
            int64_t halo_h = 0, halo_w = 0;
            if (output_halo_before != nullptr && output_halo_after != nullptr) {
                if (static_cast<std::size_t>(ax.h) < output_halo_before->size()) {
                    halo_h = (*output_halo_before)[ax.h] + (*output_halo_after)[ax.h];
                }
                if (static_cast<std::size_t>(ax.w) < output_halo_before->size()) {
                    halo_w = (*output_halo_before)[ax.w] + (*output_halo_after)[ax.w];
                }
            }
            const int64_t oh_widened     = oh_nominal + halo_h;
            const int64_t ow_widened     = ow_nominal + halo_w;
            const int64_t packed_h_full  = kh + (oh_widened - 1) * sh + pack_guard_rows;
            const int64_t m_blocks_full  = (ow_widened + mr - 1) / mr;
            const int64_t mc_full        = m_blocks_full - 1 + mc_window;
            pack_numel_full              = packed_h_full * mc_full * kc * mb * kb;
            const int64_t weight_phase   = !stage_rhs ? 0 :
                                           (weight_full_fits ? weight_full_numel : kc * kh * kw * nb * kb) * elem_bytes;
            const int64_t phase_sum      = pack_numel_full * elem_bytes + weight_phase;
            a_materialized               = pack_numel_full > 0 &&
                             phase_sum + (weight_prepared ? staged_constant_bytes : 0) <=
                                 static_cast<int64_t>(tcm_capacity);
        }
    }
    if (a_materialized_replay.has_value()) {
        // See DeclareConv2dIm2colMmt4dSchedule: a stamped decision pins the
        // problem shape in BOTH directions (the lowering's capacity inputs
        // differ from the search's).
        if (*a_materialized_replay) {
            PADDLE_ENFORCE_EQ(pack_numel_full > 0, true,
                              ::common::errors::InvalidArgument(
                                  "a stamped 2D-materialized decision requires constant nominal spatial extents"));
            a_materialized = true;
        } else {
            a_materialized = false;
        }
    }

    if (a_materialized) {
        // The 2D problem: [n (element), ocb (N block)]. The pack fact carries
        // EMPTY loop_deps — placement hoists it above every loop, ahead of the
        // N loop's weight staging. The window (and every size below) is the
        // halo-widened one the gate priced.
        const int64_t oh_nom = nominal_extent[ax.h];
        const int64_t ow_nom = nominal_extent[ax.w];
        int64_t     halo_h2 = 0, halo_w2 = 0;
        if (output_halo_before != nullptr && output_halo_after != nullptr) {
            if (static_cast<std::size_t>(ax.h) < output_halo_before->size()) {
                halo_h2 = (*output_halo_before)[ax.h] + (*output_halo_after)[ax.h];
            }
            if (static_cast<std::size_t>(ax.w) < output_halo_before->size()) {
                halo_w2 = (*output_halo_before)[ax.w] + (*output_halo_after)[ax.w];
            }
        }
        const int64_t oh_win        = oh_nom + halo_h2;
        const int64_t ow_win        = ow_nom + halo_w2;
        const int64_t packed_h_full = kh + (oh_win - 1) * sh + pack_guard_rows;
        const int64_t m_blocks_full = (ow_win + mr - 1) / mr;
        const int64_t mc_full       = m_blocks_full - 1 + mc_window;

        std::vector<LoopAxis> axes2d = {
            { n,   extent[ax.n], 0 },
            { ocb, extent[ax.c], nb, n_max_scale, /*allow_interchange=*/true },
        };
        axes2d[0].output_axis = ax.n;
        axes2d[1].output_axis = ax.c;

        std::vector<SpeCallDecl> facts2d;
        facts2d.push_back({ ir::Expr(), {}, {}, {}, {}, {}, 1, kCallEpilogueInit, false });
        if (stage_rhs) {
            facts2d.push_back({ ir::Expr(), weight_deps, { "dc_weight_tcm" }, {}, weight_numel, weight_scale, 1,
                               kCallWeightCopy, false });
        }
        // The full-window pack, once above every loop. Its input read volume
        // is its own footprint (the gather reads each packed element once,
        // bounds-checked against the image).
        facts2d.push_back({ ir::Expr(), {}, { "dc_pack_tcm" }, {}, { pack_numel_full }, {}, kPackWriteCost,
                           kCallPack, false });
        {
            std::vector<std::string> compute_reads{ "dc_pack_tcm" };
            if (weight_prepared || stage_rhs) compute_reads.push_back("dc_weight_tcm");
            SpeCallDecl compute{ ir::Expr(), { n, ocb }, {}, std::move(compute_reads), {}, {}, 1, kCallCompute,
                                 /*writes_disjoint_output=*/true };
            compute.compute_ops        = 2 * oh_win * m_blocks_full * mr * nb * kc * kb * kh * kw;
            compute.compute_scale_axes = { ocb };
            facts2d.push_back(std::move(compute));
        }
        for (auto & fact : facts2d) {
            fact.access_elem_bytes = elem_bytes;
            if (fact.id == kCallWeightCopy) {
                fact.ddr_reads = {
                    ExternalReadAccess{weight_numel.front(),
                                       weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb }}
                };
            }
            if (fact.id == kCallPack) {
                auto & reads = feature_in_tcm ? fact.tcm_tensor_reads : fact.ddr_reads;
            reads.push_back(ExternalReadAccess{ 0, {}, 0, "dc_pack_tcm" });
            }
            if (fact.id != kCallCompute) continue;
            // The whole pack is read once per N block; the weight block
            // follows the ocb macro step.
            fact.read_numel = { pack_numel_full };
            fact.read_scale = { ir::Var() };
            fact.read_scale_axes = { {} };
            fact.read_tail_clipped_axes = { {} };
            const int64_t rhs_numel = oh_win * m_blocks_full * kc * kh * kw * nb * kb;
            if (weight_prepared || stage_rhs) {
                fact.read_numel.push_back(rhs_numel);
                fact.read_scale.push_back(ocb);
                fact.read_scale_axes.push_back({ ocb });
                fact.read_tail_clipped_axes.push_back({ ocb });
            } else {
                fact.ddr_reads.push_back(ExternalReadAccess{ rhs_numel, { ocb }, 0, "", { ocb } });
            }
            if (weight_prepared) {
                fact.reads.push_back("prepared_bias");
                fact.read_numel.push_back(nb);
                fact.read_scale.push_back(ocb);
                fact.read_scale_axes.push_back({ ocb });
                fact.read_tail_clipped_axes.emplace_back();
                fact.read_elem_bytes = { 0, 0, bias_elem_bytes };
            } else {
                fact.ddr_reads.push_back(ExternalReadAccess{ nb, { ocb }, bias_elem_bytes });
            }
        }

        std::vector<ScratchFootprint> footprints2d;
        footprints2d.push_back({ "dc_pack_tcm", pack_numel_full * elem_bytes, {}, {} });
        if (stage_rhs) {
            if (weight_full_fits) {
                footprints2d.push_back({ "dc_weight_tcm", weight_full_numel * elem_bytes, {}, {} });
            } else {
                footprints2d.push_back({ "dc_weight_tcm", kc * kh * kw * nb * kb * elem_bytes,
                                         { kc * kh * kw * nb * kb * elem_bytes }, { ocb } });
            }
        }

        auto problem = DeclareDenseSchedule(std::move(facts2d), std::move(axes2d), std::move(footprints2d),
                                             conv.operation(), nb, weight_prepared, ConvGroupProblemChannels(conv.operation()));
        if (stage_rhs) problem.staged_read_operands = { 1 };
        return { std::move(problem), weight_full_fits, weight_full_numel, nc_full, mr, mc_window,
                 /*a_materialized=*/true, pack_guard_rows, stage_rhs };
    }

    std::vector<SpeCallDecl> facts;
    facts.push_back({ ir::Expr(), {}, {}, {}, {}, {}, 1, kCallEpilogueInit, false });
    // Same weight_prepared contract as the im2col declarer: a prepared weight's
    // copy lives in the group_prepare segment (outside the schedule) and its
    // occupancy is priced by the level-A budget, not the solver footprint.
    if (stage_rhs) {
        facts.push_back({ ir::Expr(), weight_deps, { "dc_weight_tcm" }, {}, weight_numel, weight_scale, 1,
                          kCallWeightCopy, false });
    }
    facts.push_back({ ir::Expr(), { n, oh, wi }, { "dc_pack_tcm" }, {}, { (kh + pack_guard_rows) * mc_window * kc * mb * kb }, { wi },
                      kPackWriteCost, kCallPack, false });
    std::vector<std::string> compute_reads{ "dc_pack_tcm" };
    if (weight_prepared || stage_rhs) compute_reads.push_back("dc_weight_tcm");
    facts.push_back({ ir::Expr(), { n, oh, wi, ocb }, {}, std::move(compute_reads), {}, {}, 1,
                          kCallCompute, /*writes_disjoint_output=*/true });
    for (auto & fact : facts) {
        fact.access_elem_bytes = elem_bytes;
        if (fact.id == kCallWeightCopy) {
            fact.ddr_reads = {
                ExternalReadAccess{weight_numel.front(),
                                   weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb }}
            };
        }
        if (fact.id == kCallPack) {
            auto & reads = feature_in_tcm ? fact.tcm_tensor_reads : fact.ddr_reads;
            reads.push_back(ExternalReadAccess{ 0, {}, 0, "dc_pack_tcm" });
        }
        if (fact.id != kCallCompute) continue;
        fact.read_numel = { 0 };
        fact.read_scale = { ir::Var() };
        fact.read_scale_axes = { {} };
        fact.read_tail_clipped_axes = { {} };
        const std::vector<ir::Var> rhs_axes{ oh, wi, ocb };
        if (weight_prepared || stage_rhs) {
            fact.read_numel.push_back(kc * kh * kw * nb * kb);
            fact.read_scale.push_back(ocb);
            fact.read_scale_axes.push_back(rhs_axes);
            fact.read_tail_clipped_axes.push_back(rhs_axes);
        } else {
            fact.ddr_reads.push_back(ExternalReadAccess{ kc * kh * kw * nb * kb, rhs_axes, 0, "", rhs_axes });
        }
        if (weight_prepared) {
            fact.reads.push_back("prepared_bias");
            fact.read_numel.push_back(nb);
            fact.read_scale.push_back(ocb);
            fact.read_scale_axes.push_back({ ocb });
            fact.read_tail_clipped_axes.emplace_back();
            fact.read_elem_bytes = { 0, 0, bias_elem_bytes };
        } else {
            fact.ddr_reads.push_back(ExternalReadAccess{ nb, { ocb }, bias_elem_bytes });
        }
        fact.compute_ops        = 2 * mr * nb * kc * kb * kh * kw;
        fact.compute_scale_axes = { oh, wi, ocb };
        // The direct kernel loops over h_count=min(h_tile, remaining_h).
        // W and N still execute whole IME2 micro blocks, including tail lanes.
        fact.compute_tail_clipped_axes = { oh };
    }

    std::vector<ScratchFootprint> footprints;
    if (stage_rhs) {
        if (weight_full_fits) {
            footprints.push_back({ "dc_weight_tcm", weight_full_numel * elem_bytes, {}, {} });
        } else {
            footprints.push_back({ "dc_weight_tcm", kc * kh * kw * nb * kb * elem_bytes,
                                   { kc * kh * kw * nb * kb * elem_bytes }, { ocb } });
        }
    }
    const int64_t mc_full = w_max_scale - 1 + mc_window;
    const int64_t h_step_bytes = sh * mc_full * kc * mb * kb * elem_bytes;
    footprints.push_back(
        { "dc_pack_tcm", per_block_pack * mc_window, { per_block_pack, h_step_bytes }, { wi, oh } });

    auto problem = DeclareDenseSchedule(std::move(facts), solve_axes, std::move(footprints), conv.operation(), nb,
                                         weight_prepared, ConvGroupProblemChannels(conv.operation()));
    if (stage_rhs) problem.staged_read_operands = { 1 };
    return { std::move(problem), weight_full_fits, weight_full_numel, nc_full, mr, mc_window,
             /*a_materialized=*/false, pack_guard_rows, stage_rhs };
}

int64_t DirectConvMinimumFeatureResidencyBytes(int64_t mb,
                                        int64_t kb,
                                        int64_t kh,
                                        int64_t kw,
                                        int64_t sw,
                                        int64_t input_channels,
                                        int64_t elem_bytes) {
    if (mb <= 0 || kb <= 0 || kh <= 0 || kw <= 0 || sw <= 0 || input_channels <= 0 || elem_bytes <= 0) {
        return std::numeric_limits<int64_t>::max();  // undeclarable geometry never fits
    }
    const int64_t kc         = CeilDiv(input_channels, kb);
    const int64_t mr         = mb / sw;
    const int64_t mc_window  = (mr * sw + kw - 1 + mb - 1) / mb;
    const int64_t pack       = kh * mc_window * kc * mb * kb;
    return pack * elem_bytes;
}

DwConvDecl DeclareDwConvSchedule(const ::paddle::dialect::Conv2dDwOp & dw,
                                 const std::vector<ir::Expr> &        extent,
                                 int64_t                              elem_bytes,
                                 std::size_t                          tcm_capacity,
                                 int64_t                              staged_constant_bytes,
                                 bool                                 weight_prepared,
                                 bool                                 feature_in_tcm) {
    const int64_t mb = dw.mb();
    // The NC blocking decision lives in the specialization pass (it stamps the
    // op's nb attribute); the declarer READS it — a second hardcode here could
    // disagree with the stamped value and price a different block than the
    // lowering emits.
    const int64_t nb    = dw.nb();
    const auto    kernel = dw.kernel_size();
    const int64_t kh     = kernel[0];
    const int64_t kw     = kernel[1];
    const auto    bias_operand    = dw.operation()->operand_source(2);
    const int64_t bias_elem_bytes = TensorElemBytes(bias_operand);

    const LayoutAxes ax = LayoutAxes::From(dw.data_format());

    // Whole-weight capacity rule: the staged constant set (packed weight +
    // bias) against TCM. The window path reads the feature DIRECTLY (§8.3), so
    // there is no minimum feature staging to price alongside the set — the
    // prepared residency IS the staged set (an intentional difference from the
    // conv family, whose pack/im2col floor rides along).
    const int64_t oc_ext_const      = ConstExtent(extent, ax.c);
    const int64_t nc_full           = oc_ext_const > 0 ? CeilDiv(oc_ext_const, nb) : 0;
    const int64_t weight_full_numel = oc_ext_const > 0 ? nc_full * kh * kw * nb : 0;
    const bool    weight_full_fits  = oc_ext_const > 0 &&
                                     staged_constant_bytes > 0 &&
                                     staged_constant_bytes <= static_cast<int64_t>(tcm_capacity);

    ir::Var n("n"), oh("oh"), wi("wi"), ocb("ocb");

    // Macro-step caps, gated on the extent being constant (a symbolic
    // boundary-tail extent keeps the base step — the solver bails anyway).
    // oh folds output rows into one multi-row row-table call; wi folds W
    // blocks up to the full row; ocb is FIXED at nb (the SetVl(cin) ABI rule
    // above) but may still leave its declared position (allow_interchange) so
    // the per-block weight copy runs once per channel block instead of once
    // per (n, oh, wi) — matching the im2col conv's ocb axis.
    int64_t oh_max_scale = 1;
    const int64_t oh_ext = ConstExtent(extent, ax.h);
    if (oh_ext > 0) oh_max_scale = oh_ext;
    int64_t w_max_scale = 1;
    const int64_t ow_ext = ConstExtent(extent, ax.w);
    if (ow_ext > 0 && mb > 0) w_max_scale = CeilDiv(ow_ext, mb);

    std::vector<LoopAxis> solve_axes = {
        { n,   extent[ax.n], 0 },
        { oh,  extent[ax.h], 1, oh_max_scale },
        { wi,  extent[ax.w], mb, w_max_scale },
        { ocb, extent[ax.c], nb, /*max_scale=*/1, /*allow_interchange=*/true },
    };
    solve_axes[0].output_axis         = ax.n;
    solve_axes[1].output_axis         = ax.h;
    solve_axes[2].output_axis         = ax.w;
    solve_axes[2].allow_macro_steps_with_halo = true;
    solve_axes[3].output_axis         = ax.c;

    // Weight-copy facts: whole-weight residency hoists the copy out of every
    // loop (empty deps, whole numel, no scale); per-block staging depends on
    // {ocb} and its numel scales with the channel macro step. A prepared
    // weight's copy lives in the group_prepare segment OUTSIDE the schedule
    // (no fact, no footprint — the level-A budget prices its occupancy once),
    // exactly like the conv family's prepared path.
    const std::vector<ir::Var> weight_deps  = weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb };
    const std::vector<int64_t> weight_numel = weight_full_fits ? std::vector<int64_t>{ weight_full_numel }
                                                               : std::vector<int64_t>{ kh * kw * nb };
    const std::vector<ir::Var> weight_scale = weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb };

    // DIRECT (design §8.3): the feature input is read in place (TCM scratch or
    // DDR) through the typed row table — no feature gather, no feature
    // footprint (the producer's plan prices its occupancy). The weight copy +
    // epilogue + compute remain.
    std::vector<SpeCallDecl> direct_facts = {
        { ir::Expr(), {}, {}, {}, {}, {}, 1, kCallEpilogueInit, false },
    };
    if (!weight_prepared) {
        direct_facts.push_back({ ir::Expr(), weight_deps, { "dw_weight_tmp" }, {}, weight_numel, weight_scale, 1,
                                kCallWeightCopy, false });
    }
    direct_facts.push_back({ ir::Expr(), { ocb }, {}, {}, {}, {}, 1, kCallEpilogueUpdate, false });
    direct_facts.push_back({ ir::Expr(), { n, oh, wi, ocb }, {}, { "dw_weight_tmp" }, {}, {}, 1, kCallCompute,
                            /*writes_disjoint_output=*/true });
    for (auto & fact : direct_facts) {
        fact.access_elem_bytes = elem_bytes;
        if (fact.id == kCallWeightCopy) {
            fact.ddr_reads = {
                ExternalReadAccess{ weight_numel.front(),
                                    weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb } }
            };
        } else if (fact.id == kCallCompute) {
            // The compute reads exactly its [kh,kw,nb] weight block per call
            // (the whole/prepared buffer is selected by the block index), so
            // the read is priced at the per-call volume, never at the buffer
            // footprint.
            fact.read_numel = { kh * kw * nb };
            fact.read_scale = { ocb };
            // The feature read is DIRECT (in place): the per-call volume scales
            // with the oh/wi macro steps exactly like the im2col conv's gather
            // (row sharing under sh < kh is not modelled — linear, conservative).
            ExternalReadAccess feature_read{ mb * nb * kh * kw, { oh, wi } };
            if (feature_in_tcm) {
                fact.tcm_tensor_reads = { std::move(feature_read) };
            } else {
                fact.ddr_reads = { std::move(feature_read) };
            }
            // A prepared bias is read in place from the group_prepare segment's
            // TCM buffer; the dwconv kernel reads only this block's cin bias
            // values (never an nb-wide block), so no padded staging exists.
            if (weight_prepared) {
                fact.reads.push_back("prepared_bias");
                fact.read_numel.push_back(nb);
                fact.read_scale.push_back(ocb);
                fact.read_elem_bytes.resize(fact.reads.size(), 0);
                fact.read_elem_bytes.back() = bias_elem_bytes;
            } else {
                fact.ddr_reads.push_back(ExternalReadAccess{ nb, { ocb }, bias_elem_bytes });
            }
            fact.compute_ops        = 2 * mb * nb * kh * kw;
            fact.compute_scale_axes = { oh, wi, ocb };
        }
    }
    std::vector<ScratchFootprint> direct_footprints;
    if (!weight_prepared) {
        if (weight_full_fits) {
            direct_footprints.push_back({ "dw_weight_tmp", weight_full_numel * elem_bytes, {}, {} });
        } else {
            direct_footprints.push_back(
                { "dw_weight_tmp", kh * kw * nb * elem_bytes, { kh * kw * nb * elem_bytes }, { ocb } });
        }
    }

    return { DeclareDenseSchedule(std::move(direct_facts), solve_axes, std::move(direct_footprints), dw.operation(), nb, weight_prepared),
             weight_full_fits, weight_full_numel, nc_full };
}

GdwConvDecl DeclareGdwConvSchedule(const ::paddle::dialect::Conv2dGdwOp & gdw,
                                   const std::vector<ir::Expr> &          extent,
                                   int64_t                                elem_bytes,
                                   std::size_t                            tcm_capacity,
                                   int64_t                                staged_constant_bytes,
                                   bool                                   weight_prepared,
                                   bool                                   feature_in_tcm) {
    const int64_t mb       = gdw.mb();
    const int64_t nb       = gdw.nb();
    const int64_t mult     = gdw.multiplier();
    const int64_t oc_block = nb * mult;
    const auto    kernel   = gdw.kernel_size();
    const int64_t kh       = kernel[0];
    const int64_t kw       = kernel[1];
    const auto    bias_operand    = gdw.operation()->operand_source(2);
    const int64_t bias_elem_bytes = TensorElemBytes(bias_operand);

    const LayoutAxes ax = LayoutAxes::From(gdw.data_format());

    // Derive full packed weight count from logical output_channels(), never the
    // tiled channel extent, so channel-tiled schedules size whole-weight residency
    // accurately.
    const int64_t full_oc           = gdw.output_channels();
    const int64_t nc_full           = full_oc > 0 ? CeilDiv(full_oc, oc_block) : 0;
    const int64_t weight_full_numel = nc_full * kh * kw * oc_block;
    const bool    weight_full_fits  = full_oc > 0 &&
                                      staged_constant_bytes > 0 &&
                                      staged_constant_bytes <= static_cast<int64_t>(tcm_capacity);

    ir::Var n("n"), oh("oh"), wi("wi"), ocb("ocb");

    int64_t oh_max_scale = 1;
    const int64_t oh_ext = ConstExtent(extent, ax.h);
    if (oh_ext > 0) oh_max_scale = oh_ext;
    int64_t w_max_scale = 1;
    const int64_t ow_ext = ConstExtent(extent, ax.w);
    if (ow_ext > 0 && mb > 0) w_max_scale = CeilDiv(ow_ext, mb);

    std::vector<LoopAxis> solve_axes = {
        { n,   extent[ax.n], 0 },
        { oh,  extent[ax.h], 1, oh_max_scale },
        { wi,  extent[ax.w], mb, w_max_scale },
        { ocb, extent[ax.c], oc_block, /*max_scale=*/1, /*allow_interchange=*/true },
    };
    solve_axes[0].output_axis                 = ax.n;
    solve_axes[1].output_axis                 = ax.h;
    solve_axes[2].output_axis                 = ax.w;
    solve_axes[2].allow_macro_steps_with_halo = true;
    solve_axes[3].output_axis                 = ax.c;

    const std::vector<ir::Var> weight_deps  = weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb };
    const std::vector<int64_t> weight_numel = weight_full_fits ? std::vector<int64_t>{ weight_full_numel }
                                                               : std::vector<int64_t>{ kh * kw * oc_block };
    const std::vector<ir::Var> weight_scale = weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb };

    std::vector<SpeCallDecl> direct_facts = {
        { ir::Expr(), {}, {}, {}, {}, {}, 1, kCallEpilogueInit, false },
    };
    if (!weight_prepared) {
        direct_facts.push_back({ ir::Expr(), weight_deps, { "gdw_weight_tmp" }, {}, weight_numel, weight_scale, 1,
                                 kCallWeightCopy, false });
    }
    direct_facts.push_back({ ir::Expr(), { ocb }, {}, {}, {}, {}, 1, kCallEpilogueUpdate, false });
    direct_facts.push_back({ ir::Expr(), { n, oh, wi, ocb }, {}, { "gdw_weight_tmp" }, {}, {}, 1, kCallCompute,
                             /*writes_disjoint_output=*/true });
    for (auto & fact : direct_facts) {
        fact.access_elem_bytes = elem_bytes;
        if (fact.id == kCallWeightCopy) {
            fact.ddr_reads = {
                ExternalReadAccess{ weight_numel.front(),
                                    weight_full_fits ? std::vector<ir::Var>{} : std::vector<ir::Var>{ ocb } }
            };
        } else if (fact.id == kCallCompute) {
            fact.read_numel = { kh * kw * oc_block };
            fact.read_scale = { ocb };
            ExternalReadAccess feature_read{ mb * nb * kh * kw, { oh, wi } };
            if (feature_in_tcm) {
                fact.tcm_tensor_reads = { std::move(feature_read) };
            } else {
                fact.ddr_reads = { std::move(feature_read) };
            }
            if (weight_prepared) {
                fact.reads.push_back("prepared_bias");
                fact.read_numel.push_back(oc_block);
                fact.read_scale.push_back(ocb);
                fact.read_elem_bytes.resize(fact.reads.size(), 0);
                fact.read_elem_bytes.back() = bias_elem_bytes;
            } else {
                fact.ddr_reads.push_back(ExternalReadAccess{ oc_block, { ocb }, bias_elem_bytes });
            }
            fact.compute_ops        = 2 * mb * oc_block * kh * kw;
            fact.compute_scale_axes = { oh, wi, ocb };
        }
    }
    std::vector<ScratchFootprint> direct_footprints;
    if (!weight_prepared) {
        if (weight_full_fits) {
            direct_footprints.push_back({ "gdw_weight_tmp", weight_full_numel * elem_bytes, {}, {} });
        } else {
            direct_footprints.push_back(
                { "gdw_weight_tmp", kh * kw * oc_block * elem_bytes, { kh * kw * oc_block * elem_bytes }, { ocb } });
        }
    }

    return { DeclareDenseSchedule(std::move(direct_facts), solve_axes, std::move(direct_footprints), gdw.operation(),
                                  oc_block, weight_prepared),
             weight_full_fits, weight_full_numel, nc_full };
}

WindowPoolDecl DeclareWindowPoolSchedule(int64_t                       mb,
                                         int64_t                       nb,
                                         const std::vector<int64_t> &  kernel_size,
                                         const std::vector<int64_t> &  strides,
                                         const std::vector<int64_t> &  paddings,
                                         const std::vector<int64_t> &  dilations,
                                         const std::string &           data_format,
                                         const std::vector<ir::Expr> & extent,
                                         int64_t                       elem_bytes,
                                         std::size_t                   tcm_capacity) {
    (void) strides;
    (void) paddings;
    (void) dilations;  // the direct problem has no weight/feature geometry
    (void) elem_bytes;
    (void) tcm_capacity;

    const LayoutAxes ax = LayoutAxes::From(data_format);
    const int64_t height = ConstExtent(extent, ax.h);
    const int64_t width = ConstExtent(extent, ax.w);
    const int64_t h_max_scale = height > 0 ? height : 1;
    const int64_t w_max_scale = width > 0 ? CeilDiv(width, mb) : 1;

    ir::Var n("n"), h("h"), wi("wi"), ci("ci");

    // ci max_scale 1: the ABI rule (see DeclareDwConvSchedule).
    std::vector<LoopAxis> solve_axes = {
        { n, extent[ax.n], 0 },
        { h, extent[ax.h], 1, h_max_scale },
        { wi, extent[ax.w], mb, w_max_scale },
        { ci, extent[ax.c], nb, /*max_scale=*/1 },
    };
    solve_axes[0].output_axis         = ax.n;
    solve_axes[1].output_axis         = ax.h;
    solve_axes[2].output_axis         = ax.w;
    solve_axes[2].allow_macro_steps_with_halo = true;
    solve_axes[3].output_axis         = ax.c;

    // DIRECT (design §8.3): the compute call only — no feature staging, no
    // feature footprint.
    std::vector<SpeCallDecl> direct_facts = {
        { ir::Expr(), { n, h, wi, ci }, {}, {}, {}, {}, 1, kCallCompute,
          /*writes_disjoint_output=*/true },
    };
    for (auto & fact : direct_facts) fact.access_elem_bytes = elem_bytes;
    for (auto & fact : direct_facts) {
        if (fact.id == kCallCompute) {
            fact.compute_ops = mb * nb * kernel_size[0] * kernel_size[1];
            fact.compute_scale_axes = {h, wi, ci};
            fact.compute_tail_clipped_axes = {h, wi, ci};
        }
    }

    return { DeclareLoopSchedule(direct_facts, solve_axes, {}) };
}

MatmulMmt4dConstantDecl DeclareMatmulMmt4dConstantSchedule(const ::pir::Operation &      mm_op,
                                                           int64_t                       K,
                                                           int64_t                       kc,
                                                           int64_t                       full_n,
                                                           const std::vector<ir::Expr> & extent,
                                                           int64_t                       elem_bytes,
                                                           std::size_t                   tcm_capacity,
                                                           bool                          stage_rhs,
                                                           bool                          feature_in_tcm,
                                                           backends::SpeKernelTarget     target_arch) {
    (void) tcm_capacity;  // Candidate existence is independent of the solve budget.
    const auto mm     = mm_op.dyn_cast<::paddle::dialect::MatmulMmt4dConstantOp>();
    const auto mm_bin = mm_op.dyn_cast<::paddle::dialect::MatmulMmt4dConstantWithBinaryOp>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(mm) || static_cast<bool>(mm_bin), true,
                      ::common::errors::InvalidArgument(
                          "DeclareMatmulMmt4dConstantSchedule requires MatmulMmt4dConstantOp or WithBinary"));
    const bool perm_inner = mm ? mm.perm_inner() : mm_bin.perm_inner();
    PADDLE_ENFORCE_EQ(!stage_rhs || !perm_inner, true,
                      ::common::errors::InvalidArgument("permuted constant MatMul retains direct RHS reads"));
    const int64_t         mb = mm ? mm.mb() : mm_bin.mb();
    const int64_t         nb = mm ? mm.nb() : mm_bin.nb();
    const int64_t         kb = mm ? mm.kb() : mm_bin.kb();
    const auto            bias       = mm_op.operand_source(2);
    const int64_t         bias_bytes = TensorElemBytes(bias);
    const int64_t         bias_pad   = BiasPadBytes(full_n, nb, bias);
    ir::Var mi("mi"), ni("ni");
    std::vector<LoopAxis> axes;
    std::vector<ir::Var>  batch;
    for (size_t axis = 0; axis + 2 < extent.size(); ++axis) {
        ir::Var b("b" + std::to_string(axis));
        batch.push_back(b);
        axes.push_back({ b, extent[axis], 0 });
        axes.back().output_axis = axis;
    }
    const auto max_scale = [&](size_t axis, int64_t block) {
        const auto size = ConstExtent(extent, axis);
        return size > 0 ? CeilDiv(size, block) : int64_t{ 1 };
    };
    axes.push_back({ mi, extent[extent.size() - 2], mb, max_scale(extent.size() - 2, mb), true });
    axes.back().output_axis                 = extent.size() - 2;
    axes.back().allow_macro_steps_with_halo = true;
    axes.push_back({ ni, extent.back(), nb, max_scale(extent.size() - 1, nb), true });
    axes.back().output_axis                 = extent.size() - 1;
    axes.back().allow_macro_steps_with_halo = true;
    auto pack_deps                          = batch;
    pack_deps.push_back(mi);
    auto compute_deps = pack_deps;
    compute_deps.push_back(ni);
    const auto access = [&](int64_t numel, std::vector<ir::Var> scales, int64_t bytes) {
        return ExternalReadAccess{ numel, scales, bytes, {}, scales };
    };
    std::vector<SpeCallDecl> facts = {
        {ir::Expr(), {}, {}, {}, {}, {}, 1, kCallEpilogueInit, false},
    };
    std::vector<ScratchFootprint> footprints = {
        {"mm_lhs_pack", kc * mb * kb * elem_bytes, { kc * mb * kb * elem_bytes }, { mi }},
    };
    if (bias_pad > 0) {
        SpeCallDecl stage{ ir::Expr(), {}, { "mm_bias_pad" }, {},   { bias_pad / bias_bytes },
                           {},         1,  kCallBiasStage,    false };
        stage.access_elem_bytes = bias_bytes;
        stage.ddr_reads         = {
            ExternalReadAccess{full_n, {}, bias_bytes}
        };
        facts.push_back(std::move(stage));
        footprints.push_back({ "mm_bias_pad", bias_pad, {}, {} });
    }
    // Matrix packing performs row gathers and layout conversion. Account for
    // that work when comparing repeated packs against RHS staging.
    SpeCallDecl pack{ ir::Expr(), pack_deps,        { "mm_lhs_pack" }, {},   { kc * mb * kb },
                      { mi },     kGatherWriteCost, kCallPack,         false };
    pack.access_elem_bytes = elem_bytes;
    const auto pack_kernel = backends::SelectSpePackNs(target_arch, elem_bytes, mb, kb, false, false);
    if (elem_bytes == 2 && mb == 16 && kb == 8 && pack_kernel.scope == backends::SpeKernelScope::kSpeKernel &&
        pack_kernel.arch == backends::SpeKernelArch::kIme2) {
        // IME2 m16k8 pack executes PACK_X16_M16N8 for each 64-element
        // K chunk, including a partial chunk. Pure M-padding blocks only
        // store zeros (spe_pack_inner_kernel.h); they do not transpose.
        constexpr int64_t kPackProcessingK = 64;
        pack.write_cost                    = 1;
        pack.operation_bytes =
            mb * CeilDiv(kc * kb, kPackProcessingK) * kPackProcessingK * elem_bytes * (kGatherWriteCost - 1);
        pack.operation_scale_axes = pack.operation_tail_clipped_axes = { mi };
    }
    // Microblock-rounded source upper bound; the pack writes the full mc,
    // including zeros in inactive rows of its final macro tile.
    auto & feature_reads   = feature_in_tcm ? pack.tcm_tensor_reads : pack.ddr_reads;
    feature_reads.push_back(access(mb * K, { mi }, elem_bytes));
    facts.push_back(std::move(pack));
    if (stage_rhs) {
        SpeCallDecl copy{ ir::Expr(), { ni }, { "mm_rhs_stage" }, {},   { kc * nb * kb },
                          { ni },     1,      kCallWeightCopy,    false };
        copy.access_elem_bytes       = elem_bytes;
        copy.ddr_reads               = { access(kc * nb * kb, { ni }, elem_bytes) };
        copy.write_tail_clipped_axes = { { ni } };
        facts.push_back(std::move(copy));
        footprints.push_back({ "mm_rhs_stage", kc * nb * kb * elem_bytes, { kc * nb * kb * elem_bytes }, { ni } });
    }
    SpeCallDecl compute{ ir::Expr(), compute_deps, {}, { "mm_lhs_pack" }, {}, {}, 1, kCallCompute, true };
    compute.access_elem_bytes = elem_bytes;
    compute.read_numel        = { kc * mb * kb };
    if (stage_rhs) {
        compute.reads.push_back("mm_rhs_stage");
        compute.read_numel.push_back(kc * nb * kb);
    } else {
        compute.ddr_reads.push_back(access(kc * nb * kb, { mi, ni }, elem_bytes));
    }
    compute.read_elem_bytes.resize(compute.reads.size(), elem_bytes);
    if (bias) {
        if (bias_pad) {
            compute.reads.push_back("mm_bias_pad");
            compute.read_numel.push_back(nb);
            compute.read_elem_bytes.push_back(bias_bytes);
        } else {
            compute.ddr_reads.push_back(access(nb, { mi, ni }, bias_bytes));
        }
    }
    compute.compute_ops        = 2 * mb * nb * K;
    compute.compute_scale_axes = compute.compute_tail_clipped_axes = { mi, ni };
    facts.push_back(std::move(compute));
    auto problem =
        DeclareDenseSchedule(std::move(facts), std::move(axes), std::move(footprints), &mm_op, nb, false);
    // Dense quantization appends scale/correction slots. Set all matrix reads
    // after that extension so no parameter can inherit the packed-A slot.
    for (auto & call : problem.calls) {
        if (call.id != kCallCompute) {
            continue;
        }
        call.read_scale_axes.assign(call.reads.size(), { mi, ni });
        call.read_tail_clipped_axes.assign(call.reads.size(), { mi, ni });
        call.read_scale.clear();
        call.read_elem_bytes.resize(call.reads.size(), 0);
        for (auto & read : call.ddr_reads) {
            read.scale_axes = read.tail_clipped_axes = { mi, ni };
        }
    }
    if (stage_rhs) {
        problem.staged_read_operands = { 1 };
    }
    return { std::move(problem) };
}

MatmulMmt4dDecl DeclareMatmulMmt4dSchedule(const ::paddle::dialect::MatmulMmt4dOp & mm,
                                           int64_t                                    K,
                                           int64_t                                    kc,
                                           int64_t                                    full_n,
                                           const std::vector<ir::Expr> &              extent,
                                           const std::vector<int64_t> &               nominal_extent,
                                           int64_t                                    elem_bytes,
                                           std::size_t                                tcm_capacity) {
    (void) tcm_capacity;
    const int64_t mb = mm.mb();
    const int64_t nb = mm.nb();
    const int64_t kb = mm.kb();
    PADDLE_ENFORCE_EQ(extent.size() >= 2 && nominal_extent.size() == extent.size(), true,
                      ::common::errors::InvalidArgument("runtime matmul nominal and active ranks must agree"));
    PADDLE_ENFORCE_EQ(K > 0 && kc > 0 && full_n > 0 && mb > 0 && nb > 0 && kb > 0 && elem_bytes > 0, true,
                      ::common::errors::InvalidArgument("runtime matmul dimensions and element size must be positive"));
    for (const auto size : nominal_extent) {
        PADDLE_ENFORCE_GT(size, 0, ::common::errors::InvalidArgument("runtime matmul nominal extent must be positive"));
    }
    PADDLE_ENFORCE_EQ(kc, 1 + (K - 1) / kb,
                      ::common::errors::InvalidArgument("runtime matmul kc must cover the contraction"));
    const auto product = [](std::initializer_list<int64_t> factors) {
        int64_t value = 1;
        for (const int64_t factor : factors) {
            PADDLE_ENFORCE_EQ(factor > 0 && value <= std::numeric_limits<int64_t>::max() / factor, true,
                              ::common::errors::InvalidArgument("runtime matmul packed size overflows"));
            value *= factor;
        }
        return value;
    };
    const int64_t nominal_n = nominal_extent.back();
    const int64_t rhs_nc = 1 + (nominal_n - 1) / nb;
    const int64_t rhs_numel = product({ rhs_nc, kc, nb, kb });
    const int64_t lhs_numel = product({ kc, mb, kb });
    const int64_t rhs_bytes = product({ rhs_numel, elem_bytes });
    const int64_t lhs_bytes = product({ lhs_numel, elem_bytes });
    const auto    bias_operand    = mm.operation()->operand_source(2);
    const int64_t bias_elem_bytes = TensorElemBytes(bias_operand);
    const int64_t bias_pad_bytes = bias_operand && full_n % nb != 0 ?
        product({ 1 + (full_n - 1) / nb, nb, bias_elem_bytes }) : 0;

    ir::Var mi("mi"), ni("ni");
    std::vector<LoopAxis> solve_axes;
    std::vector<ir::Var> batch_deps;
    for (size_t axis = 0; axis + 2 < extent.size(); ++axis) {
        ir::Var b("b" + std::to_string(axis));
        batch_deps.push_back(b);
        solve_axes.push_back({b, extent[axis], 1});
        solve_axes.back().output_axis = axis;
    }
    solve_axes.push_back({mi, extent[extent.size() - 2], mb});
    solve_axes.back().output_axis = extent.size() - 2;
    // Row halo adds fixed-mb iterations: each packs one LHS microblock and
    // clips active_m. Keep max_scale=1; RHS capacity depends on N, not M.
    solve_axes.back().allow_macro_steps_with_halo = true;
    solve_axes.push_back({ni, extent.back(), nb});
    solve_axes.back().output_axis = extent.size() - 1;
    auto pack_deps = batch_deps;
    pack_deps.push_back(mi);
    auto compute_deps = pack_deps;
    compute_deps.push_back(ni);

    std::vector<SpeCallDecl> facts = {
        {ir::Expr(), {}, {}, {}, {}, {}, 1, kCallEpilogueInit, false},
    };
    if (bias_pad_bytes > 0) {
        facts.push_back({ ir::Expr(),
                          {},
                          { "mm_bias_pad" },
                          {},
                          { bias_pad_bytes / bias_elem_bytes },
                          {},
                          1,
                          kCallBiasStage,
                          false });
    }
    // The RHS covers this tile's nominal N capacity, packed once per batch
    // slice and read by every tile-local m/n block.
    facts.push_back({ ir::Expr(),
                      batch_deps,
                      { "mm_rhs_pack" },
                      {},
                      { rhs_numel },
                      {},
                      kPackWriteCost,
                      kCallPackRhs,
                      false });
    facts.push_back({ ir::Expr(),
                      pack_deps,
                      { "mm_lhs_pack" },
                      {},
                      { lhs_numel },
                      {},
                      kPackWriteCost,
                      kCallPack,
                      false });
    facts.push_back({ ir::Expr(),
                      compute_deps,
                      {},
                      { "mm_lhs_pack", "mm_rhs_pack" },
                      {},
                      {},
                      1,
                      kCallCompute,
                      /*writes_disjoint_output=*/true });
    for (auto & fact : facts) {
        fact.access_elem_bytes = elem_bytes;
        if (fact.id == kCallBiasStage) {
            fact.ddr_reads = { ExternalReadAccess{ full_n, {}, bias_elem_bytes } };
        } else if (fact.id == kCallPackRhs) {
            // Nominal tile traffic bounds active reads; pack still writes every
            // allocated block, including padding on an active tail.
            fact.ddr_reads   = { ExternalReadAccess{ product({ nominal_n, K }), {}, elem_bytes } };
            fact.compute_ops = 0;
        } else if (fact.id == kCallPack) {
            // One pass over the m-block's lhs rows; every n-block reads the same
            // packed tile, so this is not multiplied by nc.
            fact.ddr_reads   = { ExternalReadAccess{ mb * K, {}, elem_bytes } };
            fact.compute_ops = 0;
        } else if (fact.id == kCallCompute) {
            fact.reads           = { "mm_lhs_pack", "mm_rhs_pack" };
            fact.read_numel      = { lhs_numel, kc * nb * kb };
            fact.read_scale      = { ir::Var(), ni };
            fact.read_elem_bytes = { elem_bytes, elem_bytes };
            if (bias_operand && bias_pad_bytes == 0) {
                fact.ddr_reads.push_back(ExternalReadAccess{ nb, {}, bias_elem_bytes });
            }
            fact.compute_ops = product({ 2, mb, nb, K });
        }
    }
    std::vector<ScratchFootprint> footprints = {
        { "mm_lhs_pack", lhs_bytes, {}, {} },
        { "mm_rhs_pack", rhs_bytes, {}, {} },
    };
    if (bias_pad_bytes > 0) {
        footprints.push_back({ "mm_bias_pad", bias_pad_bytes, {}, {} });
    }

    return { DeclareDenseSchedule(std::move(facts), solve_axes, std::move(footprints), mm.operation(), nb, false), rhs_nc };
}

bool PermuteMoveAdmissible(const std::vector<int64_t> & shape, int64_t from, int64_t to) {
    const auto rank = static_cast<int64_t>(shape.size());
    if (rank < 2 || from < 0 || to < 0 || from >= rank || to >= rank || from == to) {
        return false;
    }
    const auto product = [&](int64_t begin, int64_t end) {
        int64_t result = 1;
        for (auto axis = begin; axis < end; ++axis) {
            result *= shape[static_cast<std::size_t>(axis)];
        }
        return result;
    };
    // A move that lands ON the last axis (to == rank-1) is unconditional only
    // when it moves FORWARD; a backward move to the last axis still has to
    // leave nothing but size-1 axes behind the axis it moved. This is exactly
    // the pair of conditions the lowering used before the two were unified, so
    // unifying them cannot admit a move that used to be rejected.
    if (from < to) {
        if (to == rank - 1) {
            return true;
        }
        return product(from + 1, to) == 1 && product(to + 1, rank) == 1;
    }
    if (from == rank - 1) {
        return true;
    }
    return product(to + 1, from) == 1 && product(from + 1, rank) == 1;
}

std::optional<PermuteBlockSpec> PermuteBlockSpecForTarget(backends::SpeKernelTarget arch, int64_t bytes) {
    if (bytes != 1) {
        return std::nullopt;
    }
    const auto selected = backends::SelectSpePermuteNs(arch, bytes);
    if (selected.scope != backends::SpeKernelScope::kSpeKernel || selected.arch != backends::SpeKernelArch::kIme2) {
        return std::nullopt;
    }
    // Existing public IME2 spe_permute<1> compact matrix specialization.
    return kPermuteIme2Block;
}

std::optional<bool> PermuteStagedReplay(const std::optional<LoopScheduleDecision> & decision) {
    if (!decision) {
        return std::nullopt;
    }
    // An absent stamp permits local planning. A present but EMPTY stamp is
    // malformed, not authorization to replace a staged algorithm with direct:
    // the stamp array is indexed by the group's operation list, so an empty
    // entry means the search failed to declare this op -- which is a group the
    // planner must not have accepted, not a licence to re-plan it here.
    // (SpePermuteScheduleTest.StampedScheduleRequiresCompleteAxisOrder pins
    // this contract; both callers of the declarer must agree on admissibility
    // so that it can never be reached.)
    PADDLE_ENFORCE_EQ(decision->axis_order.empty(), false,
                      ::common::errors::InvalidArgument("stamped permute requires a complete nonempty axis order"));
    bool m = false, n = false;
    for (const auto & axis : decision->axis_order) {
        m |= axis->name == "m_block";
        n |= axis->name == "n_block";
    }
    PADDLE_ENFORCE_EQ(m, n, ::common::errors::InvalidArgument("permute replay needs both block axes"));
    return m;
}

void ValidatePermuteReplay(const PermuteScheduleDecl & declaration, const LoopScheduleDecision & decision) {
    const auto & axes = declaration.problem.axes;
    if (!decision.axis_order.empty()) {
        PADDLE_ENFORCE_EQ(decision.axis_order.size(), axes.size(),
                          ::common::errors::InvalidArgument("permute replay axis count differs"));
        for (std::size_t i = 0; i < axes.size(); ++i) {
            PADDLE_ENFORCE_EQ(
                decision.axis_order[i]->name, axes[i].var->name,
                ::common::errors::InvalidArgument("permute replay must preserve the complete canonical order"));
        }
    }
    std::set<std::string> seen;
    for (const auto & step : decision.steps) {
        const auto found = std::find_if(axes.begin(), axes.end(), [&](const LoopAxis & axis) {
            return axis.var->name == step.axis->name && axis.block > 0;
        });
        PADDLE_ENFORCE_EQ(found != axes.end() && seen.insert(step.axis->name).second, true,
                          ::common::errors::InvalidArgument("permute replay has an unknown or repeated block step"));
        PADDLE_ENFORCE_EQ(step.value, found->block,
                          ::common::errors::InvalidArgument("permute replay changes a fixed microblock"));
    }
}

bool PermuteStagingAdmissible(const std::vector<int64_t>& full_input_shape,
                             int64_t from, int64_t to, const PermuteBlockSpec& block) {
    const int64_t rank = full_input_shape.size();
    if (from < 0) from += rank;
    if (to < 0) to += rank;
    PADDLE_ENFORCE_EQ(from >= 0 && from < rank && to >= 0 && to < rank && from != to,
                      true, ::common::errors::InvalidArgument("invalid permute family geometry"));
    PADDLE_ENFORCE_EQ(block.m > 0 && block.n > 0, true,
                      ::common::errors::InvalidArgument("invalid permute family block"));
    // The staged family is rank-four only. Other legal matrix moves retain
    // the existing direct algorithm; rank is not an operator-legality error.
    if (rank != 4) return false;
    for (const auto extent : full_input_shape) {
        if (extent <= 0) return false;
    }
    const int64_t input_m = from < to ? from : from - 1;
    const int64_t input_n = from < to ? to : from;
    const auto output_axis = [&](int64_t axis) {
        if (axis == from) return to;
        if (from < to && axis > from && axis <= to) return axis - 1;
        if (from > to && axis >= to && axis < from) return axis + 1;
        return axis;
    };
    const int64_t output_m = output_axis(input_m), output_n = output_axis(input_n);
    int64_t m = full_input_shape[input_m];
    const int64_t input_prefix = input_m - 1;
    // This is an operator-level family policy, not a promise that a worker's
    // active tile or either physical storage view can actually coalesce.
    if (input_prefix > 0 && m > 1) {
        const int64_t prefix = output_axis(input_prefix);
        if (prefix + 1 == output_m && prefix != output_n) {
            const int64_t rows = full_input_shape[input_prefix];
            PADDLE_ENFORCE_LE(rows, std::numeric_limits<int64_t>::max() / m,
                              ::common::errors::InvalidArgument("permute family matrix rows overflow"));
            m *= rows;
        }
    }
    return m >= block.m && full_input_shape[input_n] >= block.n;
}

PermuteScheduleDecl DeclarePermuteSchedule(const std::vector<ir::Expr> &   extents,
                                           int64_t                         output_m,
                                           int64_t                         output_n,
                                           int64_t                         bytes,
                                           FeatureSource                   source,
                                           std::optional<PermuteBlockSpec> block,
                                           std::size_t                     headroom,
                                           std::optional<bool>             replay,
                                           int64_t                         matrix_m_halo,
                                           int64_t                         matrix_n_halo,
                                           bool                            staging_admissible) {
    PADDLE_ENFORCE_EQ(output_m >= 0 && output_n >= 0 && output_m != output_n &&
                          output_m < static_cast<int64_t>(extents.size()) &&
                          output_n < static_cast<int64_t>(extents.size()),
                      true, ::common::errors::InvalidArgument("invalid permute matrix axes"));
    PADDLE_ENFORCE_GT(bytes, 0, ::common::errors::InvalidArgument("invalid permute element size"));
    PADDLE_ENFORCE_EQ(matrix_m_halo >= 0 && matrix_n_halo >= 0, true,
                      ::common::errors::InvalidArgument("permute matrix halo must be nonnegative"));
    if (block) {
        PADDLE_ENFORCE_EQ(
            block->m == kPermuteIme2Block.m && block->n == kPermuteIme2Block.n &&
                block->buffer_bytes == kPermuteIme2Block.buffer_bytes && bytes == 1,
            true, ::common::errors::InvalidArgument("permute workspace differs from the registered microkernel"));
    }
    const bool fits = block && headroom >= static_cast<std::size_t>(3 * block->buffer_bytes);
    // Logical family eligibility is invariant across a given op's tile
    // candidates. Capacity may still require the existing direct fallback.
    const bool staged = replay.value_or(fits && staging_admissible);
    PADDLE_ENFORCE_EQ(
        !staged || fits, true,
        ::common::errors::InvalidArgument("stamped permute workspace does not fit or its artifact is unavailable"));
    std::vector<LoopAxis> axes;
    for (std::size_t i = 0; i < extents.size(); ++i) {
        if (i == static_cast<std::size_t>(output_m) || i == static_cast<std::size_t>(output_n)) {
            continue;
        }
        LoopAxis axis{ ir::Var("permute_axis_" + std::to_string(i), common::Int(64)), extents[i], 0 };
        axis.output_axis = i;
        axes.push_back(axis);
    }
    if (staged) {
        for (const auto & entry : { std::make_pair(output_m, "m_block"), std::make_pair(output_n, "n_block") }) {
            LoopAxis axis{ ir::Var(entry.second, common::Int(64)), extents[entry.first],
                           entry.first == output_m ? block->m : block->n };
            axis.output_axis                 = entry.first;
            // Fixed microblocks clip halos; this permits widening, not macro scaling.
            axis.allow_macro_steps_with_halo = true;
            axes.push_back(axis);
        }
    }
    std::vector<ir::Var> deps;
    for (const auto & axis : axes) {
        deps.push_back(axis.var);
    }
    const auto read = [&](SpeCallDecl * call, int64_t numel) {
        auto & accesses = source == FeatureSource::kDdr ? call->ddr_reads : call->tcm_tensor_reads;
        accesses.push_back({ numel, {}, bytes });
    };
    if (!staged) {
        SpeCallDecl direct;
        direct.id                = kPermuteTranspose;
        direct.loop_deps         = deps;
        direct.access_elem_bytes = bytes;
        int64_t m = ConstExtent(extents, output_m), n = ConstExtent(extents, output_n);
        // Direct M/N are call arguments, so generic loop-axis widening cannot
        // price their halo. Outer axes are still widened exactly once later.
        // Symbolic active extents occur only at emission; search supplies nominal constants.
        if (m > 0 && n > 0) {
            PADDLE_ENFORCE_LE(m, std::numeric_limits<int64_t>::max() - matrix_m_halo,
                              ::common::errors::InvalidArgument("permute matrix M halo overflows"));
            PADDLE_ENFORCE_LE(n, std::numeric_limits<int64_t>::max() - matrix_n_halo,
                              ::common::errors::InvalidArgument("permute matrix N halo overflows"));
            m += matrix_m_halo;
            n += matrix_n_halo;
            PADDLE_ENFORCE_LE(m, std::numeric_limits<int64_t>::max() / n,
                              ::common::errors::InvalidArgument("permute matrix volume overflows"));
            read(&direct, m * n);
        }
        return { DeclareLoopSchedule({ direct }, axes, {}), false };
    }
    const int64_t count = block->buffer_bytes;
    SpeCallDecl   in;
    in.id          = kPermuteStageIn;
    in.loop_deps   = deps;
    in.writes      = { kPermuteInput };
    in.write_numel = { count };
    read(&in, count);
    SpeCallDecl transpose;
    transpose.id          = kPermuteTranspose;
    transpose.loop_deps   = deps;
    transpose.writes      = { kPermuteOutput, kPermuteCache };
    transpose.write_numel = { count, count };
    transpose.reads       = { kPermuteInput, kPermuteCache };
    SpeCallDecl out;
    out.id        = kPermuteStageOut;
    out.loop_deps = deps;
    out.reads     = { kPermuteOutput };
    // The output call's default writes_disjoint_output=false locks the original order.
    std::vector<ScratchFootprint> footprints;
    for (const auto * name : { kPermuteInput, kPermuteOutput, kPermuteCache }) {
        footprints.push_back({ name, count, {}, {} });
    }
    return { DeclareLoopSchedule({ in, transpose, out }, axes, footprints), true };
}

}  // namespace cinn::hlir::spe
