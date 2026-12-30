// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// NN op lowering: conv2d im2col+mmt4d, depthwise conv2d, pool2d. Each function
// turns one `pd_op` into a block-granular loop nest of spine-kernel `ir::Call`s.

#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/cinn/hlir/spe/tile_access_lowering.h"

#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/spe/conv_group.h"
#include "paddle/cinn/hlir/spe/loop_schedule.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "paddle/common/conv_transpose_storage.h"
#include "paddle/common/enforce.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"
#include "spe_kernel_artifacts.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::spe {

namespace {

// Every window input is derived from a bounded block of the invocation's
// logical output interval. Conv uses a single output-channel point here:
// its full input-channel access is independent of the OC loop, preserving
// the frozen feature-pack placement across weight blocks.
framework::TensorRegion MakeWindowOutputBlock(const TileOutput & output, const LayoutAxes & axes,
                                               const ir::Expr & n, const ir::Expr & h, int64_t h_step,
                                               const ir::Expr & w, int64_t w_step,
                                               const ir::Expr & c, int64_t c_step) {
    PADDLE_ENFORCE_EQ(output.iteration_region.axes.size(), 4U,
                      ::common::errors::InvalidArgument("window output must have rank four"));
    auto block = output.iteration_region;
    const auto bind = [&](std::size_t axis, const ir::Expr & ordinal, int64_t step) {
        const auto part = MakeOutputAxisBlock(output.iteration_region.axes[axis], ordinal, step);
        block.axes[axis] = { part.logical_begin, part.active_count };
    };
    bind(axes.n, n, 1);
    bind(axes.h, h, h_step);
    bind(axes.w, w, w_step);
    bind(axes.c, c, c_step);
    return block;
}

std::vector<ir::Expr> RegionBegin(const framework::TensorRegion & region) {
    std::vector<ir::Expr> point;
    for (const auto & axis : region.axes) { point.push_back(axis.begin); }
    return point;
}

std::vector<ir::Expr> RegionSizes(const framework::TensorRegion & region) {
    std::vector<ir::Expr> sizes;
    for (const auto & axis : region.axes) { sizes.push_back(axis.size); }
    return sizes;
}

// Whole-region emptiness is independent of each axis's extent. Keep the
// branch outside all loops so empty outputs form no runtime pointers/calls.
ir::stmt::BlockRef GuardNonemptyOutput(const framework::TensorRegion & region, ir::stmt::BlockRef body) {
    const auto active = framework::SimplifyTileExpr(ir::Not::Make(framework::RegionIsEmpty(region)));
    if (const auto * constant = active.As<ir::UIntImm>()) {
        return constant->value != 0 ? body : ir::stmt::BlockRef(std::vector<ir::stmt::StmtRef>{});
    }
    return ir::stmt::BlockRef({ ir::stmt::IfThenElse(active, body) });
}

// Static schedule capacity and runtime activity are separate facts. DDR
// allocations can be larger than one tile; scratch capacity already includes
// its materialized halo. Never recover either fact from a clipped IR tree.
std::vector<int64_t> OutputScheduleCapacity(const OpTileInvocation & invocation, const TileOutput & output) {
    if (output.storage.residency == Residency::kTcmScratch) { return output.storage.capacity_shape; }
    return framework::BuildNominalTileShape(framework::ReadOperationTilePlan(*invocation.op));
}

const TileStorageView & BoundOperand(const OpTileInvocation & invocation, uint32_t slot) {
    const auto & operand = RequireTensorOperand(invocation, slot);
    PADDLE_ENFORCE_EQ(operand.accesses.empty(), false,
        ::common::errors::InvalidArgument("NN tensor operand requires an access descriptor"));
    // Original slots retain independent access identities, including SE's
    // full-domain preparation read and its pointwise gating read.
    for (const auto & access : operand.accesses) {
        VerifyOperandAccess(invocation, slot, access.access_id);
    }
    return *operand.tensor;
}

// The group a tile owns. A grouped conv is `group` INDEPENDENT problems
// sharing one feature and one output tensor, and the tile owns exactly ONE of
// them (see conv_group.h): the group index and the per-channel offsets every
// kernel argument of that problem takes. An ungrouped conv collapses to zero
// offsets -- a channel STRIP of a plain conv is a tiling artifact, not a group,
// and must keep addressing the whole tensor.
struct ConvGroupPlan {
    ConvGroupGeometry geometry;
    ir::Expr          index{ ir::Expr(int64_t(0)) };          // g
    ir::Expr          channel_begin{ ir::Expr(int64_t(0)) };  // g * ocg (output channels)
    bool              grouped() const { return geometry.group > 1; }
};

ConvGroupPlan PlanConvGroup(int64_t output_channels, int64_t input_channels, int64_t group,
                            const ir::Expr & tile_channel_begin, const char * who) {
    ConvGroupPlan plan;
    plan.geometry      = ResolveConvGroupGeometry(output_channels, input_channels, group, who);
    plan.index         = ConvGroupIndex(tile_channel_begin, plan.geometry);
    plan.channel_begin = ConvGroupChannelBegin(plan.index, plan.geometry);
    return plan;
}

ir::Expr ParameterPointer(const OpTileInvocation & invocation, uint32_t slot,
                          ir::Expr extra_elements = ir::Expr(int64_t(0))) {
    const auto & view = BoundOperand(invocation, slot);
    return ir::Add::Make(ir::Expr(view.tensor), framework::SimplifyTileExpr(
        ir::Add::Make(view.ElemOffset(RegionBegin(view.logical_domain)), extra_elements)));
}

ir::Expr ScalarLoad(const OpTileInvocation & invocation, uint32_t slot) {
    const auto & view = BoundOperand(invocation, slot);
    return ir::Load::Make(ir::Expr(view.tensor), { view.ElemOffset(RegionBegin(view.logical_domain)) });
}

bool ContiguousAxisPair(const TileStorageView & view, const framework::TensorRegion & region,
                         std::size_t outer, std::size_t inner) {
    if (outer + 1 != inner || region.axes.size() != view.strides_elements.size()) { return false; }
    const auto equal = framework::SimplifyTileExpr(ir::EQ::Make(view.strides_elements[outer],
        ir::Mul::Make(region.axes[inner].size, view.strides_elements[inner])));
    const auto * proof = equal.As<ir::UIntImm>();
    return proof != nullptr && proof->value != 0;
}

ir::Expr PhysicalAxisCoordinate(const TileStorageView & view, std::size_t axis,
                                const ir::Expr & absolute) {
    return framework::SimplifyTileExpr(ir::Sub::Make(absolute, view.origin[axis]));
}

// m_start is retained for the existing epilogue ABI. The physical address
// itself always uses ElemOffset; the M-plane pitch comes from storage strides.
ir::Expr OutputMatrixRow(const TileStorageView & view, const LayoutAxes & axes,
                          const ir::Expr & n, const ir::Expr & h, const ir::Expr & w) {
    auto point = view.origin;
    point[axes.n] = n; point[axes.h] = h; point[axes.w] = w;
    return framework::SimplifyTileExpr(ir::Div::Make(view.ElemOffset(point), view.strides_elements[axes.w]));
}

// `channel_offset` is the feature window's channel origin: a grouped conv reads
// only ITS group's input channels, which are contiguous in this layout, and the
// channel is a reduction axis (never mapped from the output), so the offset
// rides the fixed coordinate the window base is built from. It defaults to zero
// and `MapInputPoint` reads it only for non-mapped axes, so an ungrouped window
// -- including a channel STRIP of a plain conv -- is bit-for-bit unchanged.
NormalizedWindow2D NormalizeInvocationWindow(const OpTileInvocation & invocation,
                                              const framework::TensorRegion & output_block,
                                              const LayoutAxes & axes,
                                              const ir::Expr & channel_offset = ir::Expr(int64_t(0))) {
    const auto & operand = RequireTensorOperand(invocation, 0);
    const auto & access = RequireOperandAccess(operand, 0);
    std::vector<ir::Expr> output_point;
    for (const auto & interval : output_block.axes) {
        output_point.push_back(interval.begin);
    }
    const std::vector<ir::Expr> zero(access.input_axes.size(), ir::Expr(int64_t(0)));
    std::vector<ir::Expr> fixed = zero;
    PADDLE_ENFORCE_LT(static_cast<std::size_t>(axes.c), fixed.size(),
        ::common::errors::InvalidArgument("window channel axis is outside the operand rank"));
    fixed[axes.c] = channel_offset;
    const auto input_point = framework::MapInputPoint(access, output_point, zero, fixed);
    auto window = NormalizeWindow2D(*operand.tensor, access, output_block, input_point, axes.h, axes.w);
    // The binder proves the full iteration-domain demand. Bounded blocks and
    // monotone access maps preserve that coverage; a missing real input is
    // an error, never a semantic padding mask.
    VerifyBlockAccess(invocation, 0, 0, window);
    return window;
}

ir::Expr WindowReadableH(const NormalizedWindow2D & window) {
    return framework::SimplifyTileExpr(ir::Sub::Make(window.valid_h_end, window.valid_h_begin));
}

ir::Expr WindowReadableW(const NormalizedWindow2D & window) {
    return framework::SimplifyTileExpr(ir::Sub::Make(window.valid_w_end, window.valid_w_begin));
}

WindowRowTable InvocationWindowRows(const OpTileInvocation & invocation,
                                    const NormalizedWindow2D & window,
                                    const WindowGeometry & geometry, int64_t h_step,
                                    const ir::Expr & w_count, const std::string & dtype) {
    const auto & input = *RequireTensorOperand(invocation, 0).tensor;
    // Use the raw tensor and one integer offset. A nested pointer Add would
    // lose the element-pointer contract in the existing EmitC expression IR.
    const WindowRowTableFrame frame{ ir::Expr(input.tensor), window.stride_h_elements,
                                      window.base_offset_elements, window.stride_w_elements };
    return BuildWindowRowTable(geometry, frame, window.start_h, window.start_w,
                                WindowReadableH(window), WindowReadableW(window),
                                ir::Expr(h_step), w_count, dtype);
}

// Preserve the existing scratch-row macro-step limit while changing only
// iteration representation. This adapter changes no coordinate or extent.
void ConstrainScratchOutputAxis(std::vector<LoopAxis> & axes, const TileStorageView & out,
                                std::size_t output_axis) {
    if (out.residency != Residency::kTcmScratch) {
        return;
    }
    for (auto & axis : axes) {
        if (axis.output_axis == static_cast<int64_t>(output_axis)) {
            ConstrainLoopAxisForHalo(&axis);
        }
    }
}

// A resolved epilogue bound (min/max slot). `present=false` means the slot is
// null (the corresponding post-processing is absent). A present slot is always
// a runtime buffer prepared by module_init or owned by a graph initializer.
struct EpilogueBound {
    bool present{ false };
    ir::Expr value;
};

EpilogueBound ResolveEpilogueBound(const OpTileInvocation & invocation, uint32_t slot) {
    if (!invocation.op->operand_source(slot)) { return {}; }
    return { true, ScalarLoad(invocation, slot) };
}

ir::Expr EpilogueBoundExpr(const EpilogueBound & bound, const std::string & dtype, bool minimum) {
    if (bound.present) {
        return bound.value;
    }
    const float limit = dtype == "_spe_fp16_" ? 65504.0f : std::numeric_limits<float>::max();
    return ir::Expr(minimum ? -limit : limit);
}

// The kernel's null-pad convention denotes positive zero in the input dtype.
bool IsZeroInitFill(::pir::Value operand) {
    const auto literal = ::paddle::dialect::ReadAssignValueSplat(operand);
    if (!literal) return false;
    const auto value = literal->to<double>();
    return value == 0.0 && !std::signbit(value);
}

// Peel extract_tensor subview markers (the group cluster wraps every group
// input crossing the parallel_dispatch boundary) down to the value's ultimate
// source, so a pad operand can be traced to its module_init result.
::pir::Value PadViewSourceValue(::pir::Value value) {
    while (value) {
        const auto * def = value.defining_op();
        if (def == nullptr || !def->isa<::paddle::dialect::ExtractTensorOp>()) {
            return value;
        }
        value = def->operand_source(0);
    }
    return value;
}

// Resolve by original PIR slot. A proven zero initializer keeps the kernel's
// semantic zero token; nonzero runtime padding uses its own storage base.
struct PadFillVector { ir::Expr pointer; };

PadFillVector ResolvePadFillVector(const OpTileInvocation & invocation, uint32_t slot,
                                    const char * op_name, ir::Expr channel = ir::Expr(int64_t(0))) {
    auto operand = invocation.op->operand_source(slot);
    if (!operand) { return {}; }
    operand = PadViewSourceValue(operand);
    const auto * def = operand.defining_op();
    PADDLE_ENFORCE_EQ(def != nullptr && def->isa<::paddle::dialect::ModuleInitOp>(), true,
        ::common::errors::InvalidArgument("%s: pad must reference a module_init result", op_name));
    const auto pointer = ParameterPointer(invocation, slot, channel);
    return IsZeroInitFill(operand) ? PadFillVector{} : PadFillVector{ pointer };
}

ir::Expr PadFillArgument(const PadFillVector & pad) {
    return pad.pointer.defined() ? pad.pointer : MakeSpePadNull();
}

struct DenseQuantization {
    bool enabled{ false };
    bool hp{ false };
    bool dequant{ false };
    int64_t scale_bytes{ 4 };
    ir::Expr scale, correction, output_zp, scale_stage;
    EpilogueBound minimum, maximum;
};

// `group` states which group this tile's problem is. A grouped conv's epilogue
// reads the per-channel vectors (scale, correction) as the GROUP's slice -- the
// kernel indexes them by a group-local n_start -- so both the base pointer and
// the pad length follow the group. An ungrouped op leaves every expression at
// its whole-tensor form.
bool IsQuantizedDense(const OpTileInvocation & invocation) {
    const auto precision = invocation.op->attribute("precision").dyn_cast<::pir::StrAttribute>();
    return precision && precision.AsString() == "int8";
}

// `group_index` is the tile's GLOBAL group ordinal for this iteration: every
// per-channel vector is the group's slice, so it is addressed from the group,
// never from the tile.
DenseQuantization ResolveDenseQuantization(const OpTileInvocation & invocation,
                                           const EpilogueBound & minimum, const EpilogueBound & maximum,
                                           const ConvGroupPlan & group = ConvGroupPlan{},
                                           const ir::Expr & group_index = ir::Expr(int64_t(0))) {
    DenseQuantization quant;
    const auto * op = invocation.op;
    quant.enabled = IsQuantizedDense(invocation);
    if (!quant.enabled) { return quant; }
    using Epi = ::paddle::dialect::SpineEpilogue;
    const auto flags = op->attribute("epilogue").dyn_cast<::pir::Int64Attribute>().data();
    quant.hp = (flags & (Epi::kHpRequant | Epi::kHpDequant)) != 0;
    quant.dequant = (flags & (Epi::kDequant | Epi::kHpDequant)) != 0;
    quant.minimum = minimum;
    quant.maximum = maximum;
    const auto & original_scale = BoundOperand(invocation, 6);
    // The prepared residency interposes its own buffer, which is laid out for
    // the WHOLE tensor: reading it with a group-local n_start would silently
    // pick another group's scale. Grouped convs therefore never prepare (see
    // ConvPrepareCandidates).
    PADDLE_ENFORCE_EQ(!group.grouped() || original_scale.residency != Residency::kTcmPrepared, true,
        ::common::errors::InvalidArgument("a grouped conv must not prepare its per-channel scale"));
    // The scale is dense per output channel; the correction is stored BLOCKED
    // ([g*nc, nb]) like the packed weight it is derived from, so the two take
    // different group origins whenever ocg is not a multiple of nb.
    const int64_t nb_attr = op->attribute("nb").dyn_cast<::pir::Int64Attribute>().data();
    const int64_t mult    = op->HasAttribute("multiplier")
                                ? op->attribute("multiplier").dyn_cast<::pir::Int64Attribute>().data()
                                : 1;
    const int64_t nb      = nb_attr * mult;
    const ir::Expr channel_begin = ConvGroupChannelBegin(group_index, group.geometry);
    quant.scale      = ParameterPointer(invocation, 6, channel_begin);
    if (!quant.hp) {
        quant.correction = ParameterPointer(invocation, 7, ConvGroupBlockBegin(group_index, group.geometry, nb));
        if (!quant.dequant) quant.output_zp = ScalarLoad(invocation, 8);
    }
    const auto scale_type = original_scale.tensor->type();
    quant.scale_bytes = scale_type.bytes();
    const int64_t channels = original_scale.logical_domain.axes[0].size.as_int64();
    const int64_t problem_channels = group.grouped() ? group.geometry.output_channels : channels;
    if (problem_channels % nb != 0 && original_scale.residency != Residency::kTcmPrepared) {
        const auto staged = MakeTempTensor(TempName("quant_scale_pad", op),
            { ir::Expr(((problem_channels + nb - 1) / nb) * nb) }, scale_type);
        quant.scale = ir::Expr(staged);
        quant.scale_stage = MakeSpeCall("spe_memcpy", { quant.scale, ParameterPointer(invocation, 6, channel_begin),
            ir::Expr(problem_channels * quant.scale_bytes) }, { quant.scale },
            { { "spe.name_space", "spekernel" }, { "spe.dtype", SpeDtypeName(scale_type) } });
    }
    return quant;
}

// Keep a single typed tensor base when appending channel-element offsets.
ir::Expr AddPointerOffset(const ir::Expr & pointer, const ir::Expr & elements) {
    if (const auto * add = pointer.As<ir::Add>()) {
        return ir::Add::Make(add->a(), framework::SimplifyTileExpr(ir::Add::Make(add->b(), elements)));
    }
    return ir::Add::Make(pointer, elements);
}

ir::Expr QuantizedEpilogue(ir::Expr epilogue, const DenseQuantization & quant,
                           int64_t nb, ir::Expr channel_offset = ir::Expr(int64_t(0)),
                           bool residual_add = false) {
    if (!quant.enabled) { return epilogue; }
    epilogue = MakeSpeEpilogueUpdate(epilogue, "ReQuantAndDeQuant.scale", AddPointerOffset(quant.scale, channel_offset));
    epilogue = MakeSpeEpilogueUpdate(epilogue, "ReQuantAndDeQuant.scale_stride_0", ir::Expr(nb * quant.scale_bytes));
    if (!quant.hp) {
        if (!quant.dequant)
            epilogue = MakeSpeEpilogueUpdate(epilogue, "ReQuantAndDeQuant.zero_point", ir::Cast::Make(common::I32(), quant.output_zp));
        epilogue = MakeSpeEpilogueUpdate(epilogue, "MMT4D.cols_sum", AddPointerOffset(quant.correction, channel_offset));
        epilogue = MakeSpeEpilogueUpdate(epilogue, "MMT4D.cols_sum_stride_0", ir::Expr(nb * 4));
    }
    // DEQUANT retains the real clip fields already supplied by the caller.
    if (quant.dequant) return epilogue;
    if (residual_add) {
        epilogue = MakeSpeEpilogueUpdate(epilogue, "MinMaxClip.min_value", ir::Expr(int32_t(-128)));
        return MakeSpeEpilogueUpdate(epilogue, "MinMaxClip.max_value", ir::Expr(int32_t(127)));
    }
    const auto minimum = quant.minimum.present ?
        ir::Cast::Make(common::I32(), quant.minimum.value) : ir::Expr(int32_t(-128));
    const auto maximum = quant.maximum.present ?
        ir::Cast::Make(common::I32(), quant.maximum.value) : ir::Expr(int32_t(127));
    epilogue = MakeSpeEpilogueUpdate(epilogue, "MinMaxClip.min_value", minimum);
    return MakeSpeEpilogueUpdate(epilogue, "MinMaxClip.max_value", maximum);
}

ir::Expr AttachResidualEpilogue(ir::Expr epilogue, const OpTileInvocation & invocation) {
    epilogue = MakeSpeEpilogueUpdate(epilogue, "InplaceAddOrMul.rhs_scale", ScalarLoad(invocation, 10));
    epilogue = MakeSpeEpilogueUpdate(epilogue, "InplaceAddOrMul.rhs_zero_point",
                                     ir::Cast::Make(common::I32(), ScalarLoad(invocation, 11)));
    epilogue = MakeSpeEpilogueUpdate(epilogue, "InplaceAddOrMul.out_scale",
                                     ir::Div::Make(ir::Expr(1.0f), ScalarLoad(invocation, 12)));
    return MakeSpeEpilogueUpdate(epilogue, "InplaceAddOrMul.out_zero_point",
                                 ir::Cast::Make(common::I32(), ScalarLoad(invocation, 13)));
}

// Geometry tags the same Var node that the declarer later emits in its For.
// A fresh same-name Var would carry an independent, unbound ordinal assertion.
ir::Var ScheduledAxis(const LoopScheduleProblem & problem, const std::string & name) {
    const auto axis = std::find_if(problem.axes.begin(), problem.axes.end(),
        [&](const LoopAxis & candidate) { return candidate.var->name == name; });
    PADDLE_ENFORCE_NE(axis, problem.axes.end(),
        ::common::errors::InvalidArgument("NN lowering requires declared loop axis '%s'", name));
    return axis->var;
}

// Read the frozen macro step by name; materialized spatial axes have no For.
int64_t SolvedStep(const LoopScheduleDecision & decision, const std::string & axis, int64_t base_block) {
    for (const auto & step : decision.steps) {
        if (step.axis->name == axis) {
            return step.value;
        }
    }
    return base_block;
}

}  // namespace

// Each worker owns its output. Only a proven single contribution can bypass
// the private accumulator and its ordered scatter (including holes).
ir::stmt::BlockRef LowerConv2dTransposeMmt4d(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    using ::common::conv_transpose::CheckedProduct;
    const auto conv = invocation.op->dyn_cast<::paddle::dialect::Conv2dTransposeMmt4dOp>();
    const auto & input = BoundOperand(invocation, 0);
    const auto & weight = BoundOperand(invocation, 1);
    const auto & output = RequireOutput(invocation, 0);
    const auto & out = output.storage;
    const auto nominal = OutputScheduleCapacity(invocation, output);
    PADDLE_ENFORCE_EQ(input.residency == Residency::kDdr && input.strides_elements[3].as_int64() == 1 &&
                      out.strides_elements[3].as_int64() == 1, true,
                      ::common::errors::InvalidArgument("ConvTranspose needs complete DDR NHWC feature and contiguous C"));
    const auto e = [](int64_t value) { return ir::Expr(value); };
    const auto add = [](ir::Expr a, ir::Expr b) { return framework::SimplifyTileExpr(ir::Add::Make(a, b)); };
    const auto sub = [](ir::Expr a, ir::Expr b) { return framework::SimplifyTileExpr(ir::Sub::Make(a, b)); };
    const auto mul = [](ir::Expr a, ir::Expr b) { return framework::SimplifyTileExpr(ir::Mul::Make(a, b)); };
    const int64_t ih_size = input.logical_domain.axes[1].size.as_int64();
    const int64_t iw_size = input.logical_domain.axes[2].size.as_int64();
    const int64_t full_ic = input.logical_domain.axes[3].size.as_int64();
    const auto groups = PlanConvGroup(conv.output_channels(), full_ic, conv.group(),
                                     output.iteration_region.axes[3].begin, "ConvTranspose");
    const int64_t ic = groups.geometry.input_channels, oc = groups.geometry.output_channels;
    const int64_t mb = conv.mb(), nb = conv.nb(), kb = conv.kb();
    const auto stride = conv.strides(), dilation = conv.dilations(), kernel = conv.kernel_size(), pads = conv.paddings();
    const int64_t kh = kernel[0], kw = kernel[1], sh = stride[0], sw = stride[1];
    const int64_t dh = dilation[0], dw = dilation[1], pt = pads[0], pl = pads[1];
    const int64_t nc = ::common::conv_transpose::CeilDiv(oc, nb);
    auto extent = RegionSizes(output.iteration_region);
    auto decl = DeclareConv2dTransposeMmt4dSchedule(conv, ic, extent, nominal, input.tensor->type().bytes());
    LoopScheduleDecision decision;
    if (ctx.external_loop_schedule) {
        decision = *ctx.external_loop_schedule;
    } else {
        std::vector<ir::Expr> static_extent;
        for (auto size : nominal) { static_extent.emplace_back(size); }
        const auto static_decl = DeclareConv2dTransposeMmt4dSchedule(conv, ic, static_extent, nominal,
                                                                     input.tensor->type().bytes());
        const auto solved = SolveLoopScheduleScored(static_decl.problem, ctx.TcmCapacity());
        PADDLE_ENFORCE_EQ(solved.solved, true, ::common::errors::ResourceExhausted(
            "ConvTranspose block [%lld,%lld,%lld], ICg=%lld requires %lld TCM bytes; available=%lld",
            mb, nb, kb, ic, EvaluateScratchFootprint(static_decl.problem, {}), int64_t(ctx.TcmCapacity())));
        decision = solved.decision;
    }
    const auto required = EvaluateScratchFootprint(decl.problem, decision);
    PADDLE_ENFORCE_LE(required, int64_t(ctx.TcmCapacity()), ::common::errors::ResourceExhausted(
        "ConvTranspose block [%lld,%lld,%lld], ICg=%lld requires %lld TCM bytes; available=%lld",
        mb, nb, kb, ic, required, int64_t(ctx.TcmCapacity())));
    const int64_t width = SolvedStep(decision, "wi", decl.base_output_width);
    // The schedule's width step is an integral multiple of mb*sw.
    const int64_t mp = width / sw;
    const int64_t kp = decl.packed_input_channels;
    const int64_t elem_bytes = input.tensor->type().bytes();
    const auto source_op = conv.operation();
    using CT = ::paddle::dialect::Conv2dTransposeMmt4dOp;
    const bool integer = conv.quantized();
    const auto col_type = integer ? common::I32() : input.tensor->type();
    const auto acc_type = integer ? common::I32() : common::F32();
    const int64_t col_bytes = col_type.bytes();
    const int64_t acc_elements = CheckedProduct({width, nb}, "accumulator elements");
    const int64_t rhs_elements = CheckedProduct({kp, nb}, "tap weight elements");
    const int64_t taps = CheckedProduct({kh, kw}, "kernel taps");
    const auto lhs = MakeTempTensor(TempName("ct_lhs", source_op),
        {e(CheckedProduct({mp, kp}, "packed feature elements"))}, input.tensor->type());
    const auto col = MakeTempTensor(TempName("ct_col", source_op),
        {e(CheckedProduct({mp, nb}, "column elements"))}, col_type);
    ir::Tensor acc;
    if (!decl.direct_quantize) {
        acc = MakeTempTensor(TempName("ct_acc", source_op), {e(acc_elements)}, acc_type);
    }
    const auto rhs = MakeTempTensor(TempName("ct_rhs", source_op), {e(rhs_elements)}, input.tensor->type());
    ir::Tensor pad;
    if (decl.pad_bytes) {
        pad = MakeTempTensor(TempName("ct_pad", source_op), {e(decl.pad_bytes / elem_bytes)}, input.tensor->type());
    }
    const std::string dtype = SpeDtypeName(input.tensor->type());
    const std::map<std::string, ir::attr_t> attrs{
        {"spe.name_space", "spekernel_ext"}, {"spe.dtype", dtype}, {"spe.mb", int(mb)},
        {"spe.nb", int(nb)}, {"spe.kb", int(kb)}, {"spe.perm_inner", conv.perm_inner() ? 1 : 0}
    };
    const auto minimum = ResolveEpilogueBound(invocation, 3), maximum = ResolveEpilogueBound(invocation, 4);
    const auto min_value = minimum.present ? minimum.value : ir::Expr(-std::numeric_limits<float>::infinity());
    const auto max_value = maximum.present ? maximum.value : ir::Expr(std::numeric_limits<float>::infinity());
    const auto n = ScheduledAxis(decl.problem, "n"), h = ScheduledAxis(decl.problem, "oh");
    const auto w = ScheduledAxis(decl.problem, "wi"), c = ScheduledAxis(decl.problem, "ocb");
    const auto group_var = groups.grouped() ? ScheduledAxis(decl.problem, "g") : ir::Var("unused_group");
    const auto group_count = ir::Div::Make(output.iteration_region.axes[3].size, e(oc));
    if (groups.grouped()) { DeclareTileOutputOrdinal(ir::Expr(group_var), group_count, 1); }
    const auto emit_group = [&](ir::Expr local_group) {
        const auto g = add(groups.index, local_group);
        auto tile = output;
        if (groups.grouped()) {
            tile.iteration_region.axes[3] = {add(output.iteration_region.axes[3].begin, mul(local_group, e(oc))), e(oc)};
        }
        const auto block = MakeWindowOutputBlock(tile, LayoutAxes{}, ir::Expr(n), ir::Expr(h), 1,
                                                 ir::Expr(w), width, ir::Expr(c), nb);
        const auto batch = block.axes[0].begin, oh = block.axes[1].begin, ow = block.axes[2].begin;
        const auto c_global = block.axes[3].begin, channels = block.axes[3].size, out_width = block.axes[2].size;
        const auto c_local = ConvGroupLocalChannel(c_global, g, groups.geometry);
        const auto output_ptr = add(ir::Expr(out.tensor), out.ElemOffset(RegionBegin(block)));
        std::vector<ir::stmt::StmtRef> body;
        if (pad.defined()) {
            body.push_back(ir::stmt::Evaluate(MakeSpeCall("spe_fill_n",
                {ir::Expr(pad), e(decl.pad_bytes / elem_bytes), integer ? ParameterPointer(invocation, CT::kInputZp) : MakeSpeFillValue(0.0, dtype)}, {ir::Expr(pad)},
                {{"spe.name_space", "spekernel"}, {"spe.dtype", dtype}, {"spe.element_bytes", int(elem_bytes)}})));
        }
        ir::Var kernel_h(TempName("ct_kh", source_op), common::Int(64));
        const auto kernel_w = decl.direct_quantize ? ScheduledAxis(decl.problem, "kw") :
            ir::Var(TempName("ct_kw", source_op), common::Int(64));
        // Kernel=stride,dilation=1 has exactly one kernel row for this output
        // phase. K8S8 executes at most 8 tap GEMMs, not 64.
        const bool unique_row = dh == 1 && kh == sh;
        const auto shifted_h = add(oh, e(pt));
        const auto khi = unique_row ? ir::Mod::Make(shifted_h, e(sh)) : ir::Expr(kernel_h);
        const auto u = sub(shifted_h, mul(khi, e(dh)));
        const auto ih = ir::Div::Make(u, e(sh));
        const auto valid_h = ir::And::Make(ir::GE::Make(khi, e(0)), ir::And::Make(
            ir::GE::Make(u, e(0)), ir::And::Make(ir::LT::Make(ih, e(ih_size)),
            ir::EQ::Make(ir::Mod::Make(u, e(sh)), e(0)))));
        const auto tap = add(mul(khi, e(kw)), ir::Expr(kernel_w));
        const auto ceil_input = [&](ir::Expr bound) {
            return ir::Div::Make(add(ir::Max::Make(bound, e(0)), e(sw - 1)), e(sw));
        };
        const auto w_numerator = sub(add(ow, e(pl)), mul(ir::Expr(kernel_w), e(dw)));
        const auto begin = ir::Min::Make(ceil_input(w_numerator), e(iw_size));
        const auto end = ir::Min::Make(ceil_input(add(w_numerator, out_width)), e(iw_size));
        const auto count = sub(end, begin);
        const auto feature_ptr = add(ir::Expr(input.tensor), input.ElemOffset(
            {batch, ih, begin, ConvGroupFeatureOffset(g, groups.geometry)}));
        const auto weight_block = add(mul(add(mul(g, e(taps)), tap), e(nc)), ir::Div::Make(c_local, e(nb)));
        const auto weight_ptr = ParameterPointer(invocation, 1, mul(weight_block, e(rhs_elements)));
        const auto pack_call = MakeSpeCall("spe_pack_v2",
            {MakeSpePackedView(feature_ptr, e(0), SpePackInViewType(elem_bytes)),
             MakeSpeArray({mul(input.strides_elements[2], e(elem_bytes)), e(elem_bytes)}),
             MakeSpePackedView(ir::Expr(lhs), e(0), SpePackOutViewType(elem_bytes, mb, kb, false, false)),
             MakeSpeArray({e(mb * kp * elem_bytes), e(mb * kb * elem_bytes)}),
             MakeSpeArray({count, e(ic)}),
             MakeSpeArray({ir::Div::Make(add(count, e(mb - 1)), e(mb)), e(kp / kb)}),
             pad.defined() ? ir::Expr(pad) : ir::Cast::Make(common::Void().PointerOf(), MakeSpeFillValue(0.0, dtype))}, {ir::Expr(lhs)},
            {{"spe.name_space", "spekernel"}, {"spe.dtype", dtype}, {"spe.mb", int(mb)},
             {"spe.kb", int(kb)}, {"spe.perm_inner", 0}, {"spe.perm_outer", 0}});
        const auto copy_call = MakeSpeCall("spe_memcpy",
            {ir::Expr(rhs), weight_ptr, e(CheckedProduct({rhs_elements, input.tensor->type().bytes()}, "tap copy bytes"))},
            {ir::Expr(rhs)},
            {{"spe.name_space", "spekernel"}, {"spe.dtype", dtype}});
        // Public NONE still requires a valid epilogue object. Bias/clip
        // remain after FP32 overlap; no matrix tap applies them early.
        auto epilogue = MakeSpeEpilogue("bias_minmax", "float", TempName("ct_none", source_op));
        if (integer) {
            epilogue = MakeSpeEpilogueUpdate(epilogue, "MMT4D.cols_sum",
                ParameterPointer(invocation, CT::kCorrection, mul(weight_block, e(nb))));
            epilogue = MakeSpeEpilogueUpdate(epilogue, "MMT4D.cols_sum_stride_0", e(nb * 4));
        }
        // Compound statements are already lowered; the schedule driver
        // does not extract nested epilogue expressions into declarations.
        const auto matmul_call = MakeSpeCall(conv.matrix_kernel(),
            {MakeSpePackedView(ir::Expr(lhs), e(0), SpeMmt4dLhsViewType(dtype, mb, kb)),
             MakeSpeArray({e(mb * kp * elem_bytes), e(mb * kb * elem_bytes)}),
             MakeSpePackedView(ir::Expr(rhs), e(0), SpeMmt4dRhsViewType(dtype, nb, kb, conv.perm_inner())),
             MakeSpeArray({e(nb * kp * elem_bytes), e(nb * kb * elem_bytes)}),
             MakeSpePackedView(ir::Expr(col), e(0), SpeMmt4dOutViewType(SpeDtypeName(col_type))),
             MakeSpeArray({e(mb * nb * col_bytes), e(nb * col_bytes)}),
             count, channels, e(ic), e(0), e(0), epilogue}, {ir::Expr(col)},
            {{"spe.name_space", "spekernel"}, {"spe.dtype", dtype}, {"spe.lhs_dtype", dtype},
             {"spe.rhs_dtype", dtype}, {"spe.out_dtype", SpeDtypeName(col_type)}, {"spe.mb", int(mb)},
             {"spe.nb", int(nb)}, {"spe.kb", int(kb)}, {"spe.perm_inner", conv.perm_inner() ? 1 : 0},
             {"spe.epilogue_type", int(::paddle::dialect::SpineEpilogue::kNone)}});
        const auto bias_ptr = conv.operand_source(2) ? ParameterPointer(invocation, 2, c_global) : MakeSpePadNull();
        const auto quantize = [&](const ir::Tensor & src, ir::Expr dst, ir::Expr length,
                                  ir::Expr row_stride, ir::Expr pixel_stride) {
            return MakeSpeCall("spe_conv2d_transpose_finalize_quantize",
                {ir::Expr(src), bias_ptr, ParameterPointer(invocation, CT::kScale, c_local), dst,
                 MakeSpeArray({e(1), length}), MakeSpeArray({row_stride, e(nb)}),
                 MakeSpeArray({out.strides_elements[1], pixel_stride}), channels,
                 ScalarLoad(invocation, CT::kOutputZp)}, {ir::Expr(out.tensor)}, attrs);
        };
        if (decl.direct_quantize) {
            // The window may start between phases. Map the first valid input
            // back to its absolute output coordinate, then use the view pitch.
            auto first = RegionBegin(block);
            first[2] = add(mul(begin, e(sw)), ir::Expr(kernel_w));
            const auto dst = add(ir::Expr(out.tensor), out.ElemOffset(first));
            const auto finalize = quantize(col, dst, count, e(mp * nb), mul(out.strides_elements[2], e(sw)));
            body.push_back(ir::stmt::Evaluate(pack_call));
            const ir::stmt::BlockRef compute({ir::stmt::Evaluate(copy_call), ir::stmt::Evaluate(epilogue),
                ir::stmt::Evaluate(matmul_call), ir::stmt::Evaluate(finalize)});
            auto calls = decl.problem.calls;
            for (auto & call : calls) {
                call.lowered_stmts = {ir::stmt::IfThenElse(ir::GT::Make(count, e(0)),
                    call.id == kCallPack ? ir::stmt::BlockRef(body) : compute)};
            }
            return ApplyLoopSchedule(calls, decl.problem.axes, decision);
        }
        body.push_back(ir::stmt::Evaluate(MakeSpeCall("spe_fill_n",
            {ir::Expr(acc), mul(out_width, e(nb)), MakeSpeFillValue(0.0, SpeDtypeName(acc_type))}, {ir::Expr(acc)},
            {{"spe.name_space", "spekernel"}, {"spe.dtype", SpeDtypeName(acc_type)}, {"spe.element_bytes", 4}})));
        std::vector<ir::Expr> col_args{
            ir::Expr(col), ir::Expr(acc), MakeSpeArray({e(ih_size), e(iw_size)}), MakeSpeArray({ih, begin}),
            MakeSpeArray({e(1), count}), MakeSpeArray({mul(count, e(nb)), e(nb), e(nb)}), tap, e(1),
            MakeSpeArray({oh, ow}), MakeSpeArray({e(1), out_width}), MakeSpeArray({e(acc_elements), e(nb)}), channels
        };
        const bool fixed = dh == 1 && dw == 1 && backends::IsSpeCol2im2dNcSpecialized(
            backends::SpeKernelDTypeId(SpeDtypeName(col_type)),
            backends::SpeKernelDTypeId(SpeDtypeName(acc_type)), kh, kw, sh, sw);
        auto col_attrs = attrs;
        col_attrs["spe.dtype"] = SpeDtypeName(col_type);
        col_attrs["spe.out_dtype"] = SpeDtypeName(acc_type);
        if (fixed) {
            col_args.push_back(e(pt)); col_args.push_back(e(pl));
            col_attrs.insert({{"spe.kh", int(kh)}, {"spe.kw", int(kw)}, {"spe.sh", int(sh)}, {"spe.sw", int(sw)}});
        } else {
            for (auto value : {kh, kw, sh, sw, dh, dw, pt, pl}) { col_args.push_back(e(value)); }
        }
        const std::string col_kernel = fixed ? "spe_col2im_2d_nc" : "spe_col2im_2d_nc_common";
        const auto accumulate = MakeSpeCall(col_kernel,
                                            col_args, {ir::Expr(acc)}, col_attrs);
        ir::stmt::BlockRef valid_window({ir::stmt::Evaluate(pack_call), ir::stmt::Evaluate(copy_call),
                                        ir::stmt::Evaluate(epilogue), ir::stmt::Evaluate(matmul_call), ir::stmt::Evaluate(accumulate)});
        ir::stmt::BlockRef width_body({ir::stmt::IfThenElse(ir::GT::Make(count, e(0)), valid_window)});
        ir::stmt::BlockRef taps_body({ir::stmt::IfThenElse(valid_h,
            ir::stmt::BlockRef({ir::stmt::For(kernel_w, e(0), e(kw), ir::ForType::Serial, ir::DeviceAPI::Host, width_body)}))});
        if (unique_row) {
            for (auto statement : taps_body->stmts()) { body.push_back(statement); }
        } else {
            body.push_back(ir::stmt::For(kernel_h, e(0), e(kh), ir::ForType::Serial, ir::DeviceAPI::Host, taps_body));
        }
        const auto finalize = integer ? quantize(acc, output_ptr, out_width, e(acc_elements), out.strides_elements[2]) :
            MakeSpeCall("spe_conv2d_transpose_finalize",
            {ir::Expr(acc), bias_ptr, output_ptr, MakeSpeArray({e(1), out_width}),
             MakeSpeArray({e(acc_elements), e(nb)}), MakeSpeArray({out.strides_elements[1], out.strides_elements[2]}),
             channels, min_value, max_value}, {ir::Expr(out.tensor)}, attrs);
        body.push_back(ir::stmt::Evaluate(finalize));
        auto calls = decl.problem.calls;
        calls.front().lowered_stmts = std::move(body);
        return ApplyLoopSchedule(calls, decl.problem.axes, decision);
    };
    // Group is a declared loop, so its repetitions affect traffic and kernel
    // calls without replicating the reusable scratch buffers.
    const auto body = emit_group(groups.grouped() ? ir::Expr(group_var) : e(0));
    return GuardNonemptyOutput(output.iteration_region, body);
}

// Conv2d (im2col + mmt4d): the kernel path lowers to a block-granular loop nest
//
//   for n  in [0, extent_n)                               (ordinal)
//   for oh in [0, ceil_div(extent_h, h_tile))              (ordinal)
//   for wi in [0, ceil_div(extent_w, mb))                  (M block)
//   for ocb in [0, ceil_div(extent_c, nb))                 (N block)
//     spe_im2col(src, output_start, output_count) -> temp_im2col
//     spe_pack<mb,kb>(temp_im2col)               -> temp_pack
//     spe_mmt4d<mb,nb,kb,epilogue>(temp_pack, packed_w, bias, m, n, k, m_start, n_start) -> dst
//
// The packed weight is already [nc,kc,nb,kb] (PrepackHoist), so no weight-pack
// call is needed here; epilogue (bias/relu) is fused into the mmt4d call.
ir::stmt::BlockRef LowerConv2dIm2colMmt4d(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto conv       = invocation.op->dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dOp>();
    const auto conv_bin   = invocation.op->dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>();
    const bool has_binary = static_cast<bool>(conv_bin);
    PADDLE_ENFORCE_EQ(static_cast<bool>(conv) || has_binary, true,
                      ::common::errors::InvalidArgument(
                          "LowerConv2dIm2colMmt4d requires Conv2dIm2colMmt4dOp or Conv2dIm2colMmt4dWithBinaryOp"));
    const auto & input_view = BoundOperand(invocation, 0);
    const auto & input = input_view.tensor;
    const auto & packed_view = BoundOperand(invocation, 1);
    const auto & packed = packed_view.tensor;
    const auto & bias_view = BoundOperand(invocation, 2);
    const auto & bias = bias_view.tensor;
    const TileStorageView * res_view = has_binary ? &BoundOperand(invocation, 9) : nullptr;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto nominal_extent = OutputScheduleCapacity(invocation, tile_output);
    const auto & out_view = tile_output.storage;
    const auto & out = out_view.tensor;
    const auto output_dtype = SpeDtypeName(out->type());
    const int64_t output_bytes = out->type().bytes();
    const ::pir::Operation * source_op = invocation.op;
    const char * const op_label =
        has_binary ? "pd_op.conv2d_im2col_mmt4d_with_binary" : "pd_op.conv2d_im2col_mmt4d";

    // Epilogue clip slots min(3) / max(4), null until relu/clip is fused. A slot
    // is either a pd_op.full scalar constant (relu/clip bound) or a runtime tensor.
    const EpilogueBound minb = ResolveEpilogueBound(invocation, 3);
    const EpilogueBound maxb = ResolveEpilogueBound(invocation, 4);
    // Pad fill-value slot (5): the init buffer the module_init allocated and
    // filled (zero today), or the null pointer for the constant fast path.
    const PadFillVector padf = ResolvePadFillVector(invocation, 5, op_label);

    const int64_t mb         = conv ? conv.mb() : conv_bin.mb();
    const int64_t nb         = conv ? conv.nb() : conv_bin.nb();
    const int64_t kb         = conv ? conv.kb() : conv_bin.kb();
    const bool    perm_inner = conv ? conv.perm_inner() : conv_bin.perm_inner();
    const auto    strides    = conv ? conv.strides() : conv_bin.strides();
    const auto    dilations  = conv ? conv.dilations() : conv_bin.dilations();
    const auto    kernel     = conv ? conv.kernel_size() : conv_bin.kernel_size();
    const int64_t conv_group = conv ? conv.group() : conv_bin.group();
    const int64_t OC_full    = conv ? conv.output_channels() : conv_bin.output_channels();
    const int64_t op_epi     = conv ? conv.epilogue() : conv_bin.epilogue();
    const auto    format     = conv ? conv.data_format() : conv_bin.data_format();
    const int64_t kh         = kernel[0];
    const int64_t kw         = kernel[1];
    const int64_t sh         = strides[0];
    const int64_t sw         = strides[1];
    const int64_t dh         = dilations[0];
    const int64_t dw         = dilations[1];

    const LayoutAxes ax = LayoutAxes::From(format);
    const int n_axis = ax.n;
    const int c_axis = ax.c;
    const int h_axis = ax.h;
    const int w_axis = ax.w;
    if (has_binary) {
        PADDLE_ENFORCE_EQ(res_view->strides_elements[c_axis].as_int64(), 1,
                          ::common::errors::InvalidArgument("conv_with_binary residual channels must be contiguous"));
    }

    // The tile owns exactly ONE group of a grouped conv (see conv_group.h and
    // TileStrategySearchSpace::channel_group_extent), so the whole problem --
    // K, kc, the packed rhs block and every per-channel epilogue vector -- is
    // that group's slice. `in_c` stays the FULL feature channel count: it is
    // the tensor fact the window and the pad vector are read with.
    const int64_t in_c    = input_view.logical_domain.axes[c_axis].size.as_int64();
    const ConvGroupPlan group_plan = PlanConvGroup(OC_full, in_c, conv_group,
        tile_output.iteration_region.axes[c_axis].begin, op_label);
    const int64_t ic = group_plan.geometry.input_channels;
    const int64_t K  = kh * kw * ic;
    const int64_t kc = (K + kb - 1) / kb;
    PADDLE_ENFORCE_EQ(!IsQuantizedDense(invocation) || !perm_inner, true,
        ::common::errors::InvalidArgument("quantized mmt4d requires packed [nc,kc,nb,kb] weights"));

    // Physical output channel stride: a zero-copy write-side view (a concat
    // section) carries the concat output's dense channel stride in
    // `buffer->strides[w_axis]`, so mmt4d writes at the SOURCE's stride, not the
    // section's logical channel count. Absent strides use the physical scratch
    // shape, never logical OC.
    const int64_t out_c_phys = out_view.strides_elements[w_axis].as_int64();

    // Every axis — including the channel — follows the worker's WINDOW: a
    // spatially degenerate group (a 1x1xC head) tiles the channel axis, and a
    // full-shape extent there would re-run the whole channel range per strip
    // (redundant work whose writes also escape the tensor on the window ops).
    // The search declares under the nominal tile (same window), so this is the
    // one fact both sides share. Logical tensor-end/bias facts use op metadata;
    // physical storage facts use the output allocation.
    std::vector<ir::Expr> extent(4);
    for (int a = 0; a < 4; ++a) {
        extent[a] = tile_output.iteration_region.axes[a].size;
    }
    // A grouped conv's declared problem is ONE group: K, kc, the packed rhs
    // block, the TCM capacity rule and the N tail clamp are all that group's
    // slice, so the C axis the schedule sees is the per-group channel count.
    // The group loop above walks the rest of the tile's channels.
    if (group_plan.grouped()) {
        extent[c_axis] = ir::Expr(group_plan.geometry.output_channels);
    }

    const int64_t elem_bytes = input->type().bits() / 8;

    // Pure loop-schedule facts declaration (shared with the fusion search — see
    // loop_schedule_declare.h): geometry + TCM capacity -> the solve problem plus
    // the derived staging / loop-order decisions. This is the single source of
    // truth for the whole-weight capacity rule and the ocb-outer placement rule;
    // the lowering below only re-attaches real kernel calls and sizes scratch
    // from these returned decisions, never re-deriving them.
    //
    // A prepared weight (BucketLower's group_prepare segment staged it once per
    // worker) is declared with no weight-copy fact and no weight footprint: the
    // copy lives outside the schedule and level A prices its TCM occupancy.
    const bool weight_prepared = packed_view.residency == Residency::kTcmPrepared;
    PADDLE_ENFORCE_EQ(!group_plan.grouped() || !weight_prepared, true,
        ::common::errors::InvalidArgument("a grouped conv must not prepare its weight"));
    // A stamped decision PINS the 2D-vs-four-axis problem shape in both
    // directions: the declarer's own capacity gate sees different inputs here
    // (no staged-constant set) than at the search, so an unpinned gate could
    // return the other shape and the apply-side axis-count check would reject
    // the stamped order. A materialized decision's axis order is always
    // written in full and carries no oh/wi (the cluster pass completes it); a
    // four-axis decision carries oh/wi or an empty (identity) order.
    std::optional<bool> a_materialized_replay;
    if (ctx.external_loop_schedule.has_value()) {
        const auto & order = ctx.external_loop_schedule->axis_order;
        a_materialized_replay = order.empty() ||
                                std::any_of(order.begin(), order.end(),
                                            [](const ir::Var & v) {
                                                return v->name == "oh" || v->name == "wi";
                                            });
        a_materialized_replay = !*a_materialized_replay;
    }
    auto schedule_decl = DeclareConv2dIm2colMmt4dSchedule(*source_op, ic, extent, nominal_extent, elem_bytes, ctx.TcmCapacity(),
                                                           /*staged_constant_bytes=*/0, weight_prepared,
                                                           /*feature_in_tcm=*/input_view.residency == Residency::kTcmScratch,
                                                           a_materialized_replay);
    ConstrainScratchOutputAxis(schedule_decl.problem.axes, out_view, static_cast<std::size_t>(h_axis));
    const bool    is_1x1_s1         = schedule_decl.is_1x1_s1;
    PADDLE_ENFORCE_EQ(!has_binary || is_1x1_s1, true,
                      ::common::errors::InvalidArgument(
                          "conv2d_im2col_mmt4d_with_binary requires 1x1 stride-1 pad-0 ungrouped pointwise conv"));
    const bool    stage_rhs         = schedule_decl.stage_rhs;
    // A prepared weight IS the whole-weight residency (group_prepare staged the
    // full set once per worker): the whole-vs-per-block addressing below must
    // fold the block index against it exactly as against a whole-staged buffer.
    // The declarer's own weight_full_fits is the capacity rule under the
    // schedule budget with the staged-constant set passed on the search side —
    // the lowering-side call carries no such set, so its flag alone must not
    // veto the staging that already happened.
    const bool    weight_full_fits  = weight_prepared || schedule_decl.weight_full_fits;
    const int64_t weight_full_numel = schedule_decl.weight_full_numel;
    const int64_t nc_full           = schedule_decl.nc_full;

    // Scratch buffer names are fixed up front (source-op suffix); their shapes
    // depend on the chosen M-tile and are materialised below.
    const std::string im2col_name = TempName("temp_im2col", source_op);
    const std::string pack_name    = TempName("temp_pack", source_op);
    const std::string weight_name  = TempName("mmt4d_weight_tcm", source_op);

    const LoopScheduleDecision decision =
        ctx.external_loop_schedule.has_value()
            ? *ctx.external_loop_schedule
            : SolveLoopSchedule(schedule_decl.problem, ctx.TcmCapacity());
    // The 2D materialized schedule: the problem's axes are [n, ocb] only —
    // the whole local spatial extent is ONE full-M A matrix, im2col + pack run
    // once above every loop (their facts carry empty deps), and the mmt4d's m
    // parameter spans the full extent (the kernel blocks m internally). The
    // loop variables oh/wi do not exist in this form; every expression below
    // that used them takes its full-extent / window-start value instead.
    const bool a_materialized = schedule_decl.a_materialized;
    const auto ocb = ScheduledAxis(schedule_decl.problem, "ocb");
    // Macro steps are read by axis NAME (not position), so M/N stay correct
    // whatever order the solver chose. `oh` is a base-step-1 block axis: the
    // macro step folds h_tile output rows into one flat M dimension (h_tile x
    // m_tile), so the mmt4d's mb block spans H boundaries and the per-row W tail
    // pairs into full blocks.
    // The materialized form spans the FULL nominal window; a boundary tensor's
    // Static schedule capacity sizes the packed A independently of the
    // clipped runtime extent. The runtime h_count/w_count clamps the actual
    // gather against the same window.
    const int64_t h_tile = a_materialized ? nominal_extent[h_axis] : SolvedStep(decision, "oh", 1);
    const int64_t m_tile = a_materialized ? nominal_extent[w_axis] : SolvedStep(decision, "wi", mb);
    const int64_t n_tile = SolvedStep(decision, "ocb", nb);
    const int64_t mc     = (h_tile * m_tile + mb - 1) / mb;
    // --- one iteration per group the tile covers ------------------------
    // The channel axis only splits into tiles at GROUP granularity (the
    // cluster pass keeps the tile alignment a multiple of ocg), but the worker
    // budget can be smaller than the group count, so the group is a LOOP
    // here: one iteration per group the tile owns, each a complete,
    // self-contained conv problem with its own window, weight block and
    // epilogue vectors. `group == 1` runs one iteration at index zero and
    // leaves every expression at its ungrouped form.
    const int64_t ocg = group_plan.geometry.output_channels;
    ir::Var       group_var("group");
    // ceil: a boundary tile's channel window extent is only known at dispatch,
    // and the alignment rule makes it a whole number of groups. The bounds are
    // DECLARED on the loop var (the certification every scheduled axis gets)
    // because the group coordinate enters block predicates, and an uncertified
    // block coordinate cannot be proven.
    const ir::Expr tile_c_origin = tile_output.iteration_region.axes[c_axis].begin;
    const ir::Expr group_count   = framework::SimplifyTileExpr(ir::Div::Make(
        ir::Add::Make(ir::Min::Make(ir::Expr(nominal_extent[c_axis]),
                                    ir::Sub::Make(ir::Expr(OC_full), tile_c_origin)),
                      ir::Expr(ocg - 1)),
        ir::Expr(ocg)));
    if (group_plan.grouped()) {
        DeclareTileOutputOrdinal(ir::Expr(group_var), group_count, 1);
    }
    // `group_local` is the group's position WITHIN the tile; the global group
    // ordinal (what the packed weight and the feature window are addressed by)
    // adds the tile's own first group.
    const auto    emit_group = [&](const ir::Expr & group_local) -> ir::stmt::BlockRef {
        const ir::Expr group_index =
            framework::SimplifyTileExpr(ir::Add::Make(group_plan.index, group_local));
        const ir::Expr group_channel_begin = ConvGroupChannelBegin(group_index, group_plan.geometry);
        // The per-channel epilogue vectors are the GROUP's slice, so they are
        // resolved per iteration: the correction's block origin differs from the
        // dense channel origin whenever ocg is not a multiple of nb, and the
        // tile's own base group is not the iteration's group.
        const auto quant = ResolveDenseQuantization(invocation, minb, maxb, group_plan, group_index);
        auto           group_tile          = tile_output;
        if (group_plan.grouped()) {
            const auto & tile_c = tile_output.iteration_region.axes[c_axis];
            group_tile.iteration_region.axes[c_axis] = {
                framework::SimplifyTileExpr(
                    ir::Add::Make(tile_c.begin, ir::Mul::Make(group_local, ir::Expr(ocg)))),
                ir::Expr(ocg)
            };
        }
        const auto output_block = MakeWindowOutputBlock(group_tile, ax,
            a_materialized ? ir::Expr(int64_t(0)) : ir::Expr(ScheduledAxis(schedule_decl.problem, "n")),
            a_materialized ? ir::Expr(int64_t(0)) : ir::Expr(ScheduledAxis(schedule_decl.problem, "oh")), h_tile,
            a_materialized ? ir::Expr(int64_t(0)) : ir::Expr(ScheduledAxis(schedule_decl.problem, "wi")), m_tile,
            ir::Expr(int64_t(0)), 1);
        const auto window = NormalizeInvocationWindow(
            invocation, output_block, ax, ConvGroupFeatureOffset(group_index, group_plan.geometry));
        const ir::Expr batch_local = output_block.axes[n_axis].begin;
        const ir::Expr oh_base = output_block.axes[h_axis].begin;
        const ir::Expr w_window_base = output_block.axes[w_axis].begin;

        // Loop-local scratch (blocked physical shapes), shared-buffer resident. The
        // name is suffixed by the source op address so two convs in one composed
        // region do not collide on the emitted C++ local name. temp_im2col is only
        // staged when im2col actually runs (1x1 s1 packs the input directly).
        ir::Tensor temp_im2col;
        if (!is_1x1_s1) {
            temp_im2col = MakeTempTensor(im2col_name, { ir::Expr(h_tile * m_tile), ir::Expr(K) }, input->type());
        }
        const auto temp_pack = MakeTempTensor(pack_name, { ir::Expr(mc), ir::Expr(kc), ir::Expr(mb), ir::Expr(kb) },
                                              input->type());
        ir::Tensor weight_tcm;
        if (stage_rhs) {
            // A prepared weight consumes the group_prepare segment's buffer (the
            // copy already ran, once per worker); only the unprepared path stages
            // its own whole/per-block buffer here.
            weight_tcm = weight_prepared
                             ? packed
                             : MakeTempTensor(
                                   weight_name,
                                   { ir::Expr(weight_full_fits ? kc * nc_full * nb * kb : kc * n_tile * kb) },
                                   packed->type());
        }

        const ir::Expr m_start = OutputMatrixRow(out_view, ax, batch_local, oh_base, w_window_base);

        // The H macro step folds h_count output rows and the W block folds
        // w_count columns into one flat M dimension; the mmt4d's M count is their
        // product, tail-clamped on each axis against the window.
        const ir::Expr h_count = output_block.axes[h_axis].size;
        const ir::Expr w_count = output_block.axes[w_axis].size;
        const ir::Expr output_count = ir::Mul::Make(h_count, w_count);
        const auto c_block = MakeOutputAxisBlock(group_tile.iteration_region.axes[c_axis], ir::Expr(ocb), n_tile);
        const ir::Expr c_global = c_block.logical_begin;
        // The block counts clamp against the WINDOW (extent - local base) AND the
        // OUTPUT TENSOR's end (full extent - global base): a group whose grid tiles
        // the channel axis runs one strip per dispatch iteration. The tensor-end
        // clamp uses global C while the window clamp stays loop-local; otherwise
        // the last blocks of a shifted strip would write
        // past the tensor (a 1001-way 1x1-conv FC head: strip 1's block 3 wrote
        // elements 1024..1256 of a [1001] tensor).
        const ir::Expr n_count =
            ir::Min::Make(ir::Min::Make(ir::Expr(n_tile), ir::Sub::Make(extent[c_axis], ir::Mul::Make(ir::Expr(ocb), ir::Expr(n_tile)))),
                          ir::Sub::Make(ir::Expr(OC_full), c_global));

        const std::string dtype = SpeDtypeName(input->type());

        // Normalization uses element units. The public spe_pack memref converts
        // the selected base and physical strides to bytes exactly once below.
        const ir::Expr in_ih_stride = window.stride_h_elements;
        const ir::Expr in_iw_stride = window.stride_w_elements;
        ir::Expr im2col_call;
        ir::Expr pack_call;
        ir::Expr pointwise_valid_rows;
        ir::Expr pointwise_out_h;
        ir::Expr pointwise_out_w;
        if (is_1x1_s1) {
            const auto & access = RequireOperandAccess(RequireTensorOperand(invocation, 0), 0);
            for (const auto axis : { h_axis, w_axis }) {
                const auto & map = access.input_axes[axis];
                PADDLE_ENFORCE_EQ(map.kind == framework::AxisAccessKind::kMapped && map.scale == 1 &&
                                     map.tap_count == 1, true,
                                  ::common::errors::InvalidArgument("direct 1x1 pack requires a point mapping"));
            }
            if (a_materialized && h_tile > 1) {
                // Flatten only a physically contiguous valid rectangle. This is
                // the existing materialized schedule's row-density requirement,
                // checked against the actual mapped columns rather than capacity.
                // The point mapping preserves W size. Ignore other-axis empty
                // predicates for this layout-only proof: they can remove reads,
                // but cannot change the physical pitch of a nonempty row.
                const auto columns = framework::IntersectIntervals(
                    { window.requested_region.axes[w_axis].begin, output_block.axes[w_axis].size },
                    input_view.logical_domain.axes[w_axis]);
                const auto row_pitch = ir::Mul::Make(columns.size, in_iw_stride);
                const auto contiguous = framework::SimplifyTileExpr(ir::EQ::Make(in_ih_stride, row_pitch));
                const auto * proof = contiguous.As<ir::UIntImm>();
                PADDLE_ENFORCE_EQ(proof != nullptr && proof->value != 0, true,
                                  ::common::errors::InvalidArgument(
                                      "materialized 1x1 pack requires a contiguous valid spatial rectangle"));
                if (has_binary) {
                    const auto res_pitch = ir::Mul::Make(columns.size, res_view->strides_elements[w_axis]);
                    const auto res_contig =
                        framework::SimplifyTileExpr(ir::EQ::Make(res_view->strides_elements[h_axis], res_pitch));
                    const auto * res_proof = res_contig.As<ir::UIntImm>();
                    PADDLE_ENFORCE_EQ(res_proof != nullptr && res_proof->value != 0, true,
                                      ::common::errors::InvalidArgument(
                                          "materialized 1x1 conv_with_binary requires a contiguous residual rectangle"));
                }
            } else if (!a_materialized) {
                PADDLE_ENFORCE_EQ(h_tile, 1,
                                  ::common::errors::InvalidArgument("row-wise 1x1 pack requires one output row"));
            }
            pointwise_valid_rows = a_materialized
                ? ir::Mul::Make(WindowReadableH(window), WindowReadableW(window)) : WindowReadableW(window);
            pointwise_out_h = ir::Add::Make(output_block.axes[h_axis].begin, window.valid_h_begin);
            pointwise_out_w = ir::Add::Make(output_block.axes[w_axis].begin, window.valid_w_begin);
            // spe_pack forms its byte base even for M=0. Always pass the real
            // backing tensor; normalization supplies offset zero for empty input.
            // Its pad pointer is also mandatory, including exact block multiples.
            pack_call = MakeSpeCall(
                "spe_pack_v2",
                { MakeSpePackedView(ir::Expr(input_view.tensor),
                                    ir::Mul::Make(window.base_offset_elements, ir::Expr(elem_bytes)),
                                    SpePackInViewType(elem_bytes)),
                  MakeSpeArray({ ir::Mul::Make(in_iw_stride, ir::Expr(elem_bytes)), ir::Expr(elem_bytes) }),
                  MakeSpePackedView(ir::Expr(temp_pack), ir::Expr(int64_t(0)),
                                    SpePackOutViewType(elem_bytes, mb, kb, false, false)),
                  MakeSpeArray({ ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
                  MakeSpeArray({ pointwise_valid_rows, ir::Expr(K) }),
                  MakeSpeArray({ ir::Expr(mc), ir::Expr(kc) }),
                  MakeSpePadZero() },
                { ir::Expr(temp_pack) },
                { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype },
                  { "spe.mb", static_cast<int>(mb) }, { "spe.kb", static_cast<int>(kb) },
                  { "spe.perm_inner", 0 }, { "spe.perm_outer", 0 } });
        } else {
            // o_start=0 and pad=valid_begin adapt the requested frame to the
            // unchanged im2col ABI: local*tap_scale+tap-pad addresses its base.
            // The fixed-geometry ABI requires unit dilation AND an exported
            // template instance. Otherwise common carries the complete runtime
            // geometry, including geometries absent from the artifact inventory.
            if (dh == 1 && dw == 1 && backends::IsSpeIm2col2dNcSpecialized(
                    backends::SpeKernelDTypeId(dtype), kh, kw, sh, sw)) {
                im2col_call = MakeSpeCall(
                    "spe_im2col_2d_nc",
                    { window.base, ir::Expr(temp_im2col), MakeSpeArray({ WindowReadableH(window), WindowReadableW(window) }),
                      MakeSpeArray({ in_ih_stride, in_iw_stride }),
                      MakeSpeArray({ ir::Expr(int64_t(0)), ir::Expr(int64_t(0)) }),
                      MakeSpeArray({ h_count, w_count }),
                      window.valid_h_begin, window.valid_w_begin, ir::Expr(ic), ir::Expr(ic),
                      PadFillArgument(padf) },
                    { ir::Expr(temp_im2col) },
                    { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype },
                      { "spe.kh", static_cast<int>(kh) }, { "spe.kw", static_cast<int>(kw) },
                      { "spe.sh", static_cast<int>(sh) }, { "spe.sw", static_cast<int>(sw) } });
            } else {
                im2col_call = MakeSpeCall(
                    "spe_im2col_2d_nc_common",
                    { window.base, ir::Expr(temp_im2col), MakeSpeArray({ WindowReadableH(window), WindowReadableW(window) }),
                      MakeSpeArray({ in_ih_stride, in_iw_stride }),
                      MakeSpeArray({ ir::Expr(int64_t(0)), ir::Expr(int64_t(0)) }),
                      MakeSpeArray({ h_count, w_count }),
                      ir::Expr(kh), ir::Expr(kw), ir::Expr(sh), ir::Expr(sw), ir::Expr(dh), ir::Expr(dw),
                      window.valid_h_begin, window.valid_w_begin, ir::Expr(ic), ir::Expr(ic),
                      PadFillArgument(padf) },
                    { ir::Expr(temp_im2col) },
                    { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype } });
            }
            pack_call = MakeSpeCall(
                "spe_pack_v2",
                { MakeSpePackedView(ir::Expr(temp_im2col), ir::Expr(int64_t(0)), SpePackInViewType(elem_bytes)),
                  MakeSpeArray({ ir::Expr(K * elem_bytes), ir::Expr(elem_bytes) }),
                  MakeSpePackedView(ir::Expr(temp_pack), ir::Expr(int64_t(0)),
                                    SpePackOutViewType(elem_bytes, mb, kb, false, false)),
                  MakeSpeArray({ ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
                  MakeSpeArray({ output_count, ir::Expr(K) }),
                  MakeSpeArray({ ir::Expr(mc), ir::Expr(kc) }),
                  MakeSpePadZero() },
                { ir::Expr(temp_pack) },
                { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype },
                  { "spe.mb", static_cast<int>(mb) }, { "spe.kb", static_cast<int>(kb) },
                  { "spe.perm_inner", 0 }, { "spe.perm_outer", 0 } });
        }
        // --- B matrix block: spe_memcpy(packed @ ocb -> weight_tcm) ---
        // Only the IME2 mmt4d path (stage_rhs) stages the rhs, and only when it is
        // NOT already prepared: a prepared weight's copy ran in the group_prepare
        // segment (the declarer emitted no weight-copy fact, so nothing binds
        // here). The packed weight is a full init-time constant buffer (never
        // tiled); the staged step is contiguous, so a single memcpy carries it
        // (identical to LowerConv2dDirect's weight staging). The src offset is in
        // ELEMENTS (the packed tensor is a typed pointer); the size is in bytes.
        //
        // The per-step copy mirrors the kernel's own addressing — the same rule
        // the whole-weight rhs fold below already uses: the source block is the
        // GLOBAL one (c_global folds the channel-strip origin; a window-local
        // ocb would stage the wrong slice on a shifted strip), and the span is
        // exactly the blocks the mmt4d reads this step: ceil(n_count / nb), NOT a
        // full n_tile — the tail step's clamped n leaves the last staged blocks
        // unread, and copying them anyway runs past the packed weight's end
        // (resnet50 f16 t1, a 512->1024 1x1: three 180224-elem steps over a
        // 32x16384-elem buffer read 32768 bytes past; ASAN).
        ir::Expr memcpy_call;
        if (stage_rhs && !weight_prepared) {
            const ir::Expr step_blocks =
                ir::Div::Make(ir::Add::Make(n_count, ir::Expr(nb - 1)), ir::Expr(nb));
            // A whole-weight staging copies ONE GROUP (that is the capacity the
            // declarer priced), so its source is the group's slice of the packed
            // tensor; the per-block form copies this step's blocks by their global
            // index. For an ungrouped conv `group_index` is zero and the
            // global block equals the old `c_global/nb`, so both are unchanged.
            const ir::Expr w_in_off_elem =
                weight_full_fits
                    ? ir::Mul::Make(group_index, ir::Expr(weight_full_numel))
                    : ir::Mul::Make(ConvGroupWeightBlock(c_global, group_index, group_plan.geometry, nb),
                                    ir::Expr(kc * nb * kb));
            const ir::Expr w_bytes = weight_full_fits
                                         ? ir::Expr(weight_full_numel * elem_bytes)
                                         : ir::Mul::Make(step_blocks, ir::Expr(kc * nb * kb * elem_bytes));
            const ir::Expr memcpy_src = ParameterPointer(invocation, 1, w_in_off_elem);
            memcpy_call = MakeSpeCall(
                "spe_memcpy",
                { ir::Expr(weight_tcm), memcpy_src, w_bytes },
                { ir::Expr(weight_tcm) }, { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype } });
        }

        // The specialized op owns the complete epilogue, including quantization.
        const int epilogue = static_cast<int>(op_epi);
        const ir::Expr min_arg = EpilogueBoundExpr(minb, (quant.dequant || has_binary) ? "float" : dtype, true);
        const ir::Expr max_arg = EpilogueBoundExpr(maxb, (quant.dequant || has_binary) ? "float" : dtype, false);
        const ir::Expr rhs_arg = stage_rhs ? ir::Expr(weight_tcm) : ir::Expr(packed);
        // Epilogue parameter pack (bias + min/max clip), sunk into IR as a
        // immutable epilogue chain (the base and updates are scheduled by dependency)
        // every loop by ApplyLoopSchedule). Bias is always present for conv; min/max
        // collapse to an unbounded no-op clip.
        const std::string epi_name = TempName("mmt4d_epi", source_op);
        const ir::Expr epilogue_base = MakeSpeEpilogue("bias_minmax", (!quant.enabled && (epilogue & ::paddle::dialect::SpineEpilogue::kHpAddBias)) ? "_spe_fp16_" : "float", epi_name);
        // A prepared bias reads the group_prepare segment's TCM buffer instead of
        // the DDR operand; the epilogue value renders as the buffer's local
        // pointer either way, so this is a pure address switch.
        const bool bias_prepared = bias_view.residency == Residency::kTcmPrepared;
        const ir::Tensor bias_src = bias;
        // The mmt4d epilogue reads nb bias values per OC block REGARDLESS of the
        // tail clamp (only the output writes are clamped to valid_n) — the kernel
        // ABI, so the CALLER must hand it a bias readable to the nb block ceiling.
        // An nb-aligned OC reads inside the operand anyway; a misaligned one (a
        // 1x1-conv FC head with 1001 classes) would read past the operand's
        // allocation on the last block. A PREPARED bias is staged already padded
        // by the group_prepare segment (the prepared buffer's resident layout), so
        // the epilogue reads it directly; only the per-block form needs the pad
        // staged into a tile-body buffer once per tile.
        // A grouped conv's epilogue reads the GROUP's bias slice (n_start is
        // group-local, see the mmt4d call), so the operand pointer and the pad
        // length both follow the group: reading nb values from a group's slice must
        // never leave it, and the last group's tail is the tensor end.
        PADDLE_ENFORCE_EQ(!group_plan.grouped() || !bias_prepared, true,
            ::common::errors::InvalidArgument("a grouped conv must not prepare its bias"));
        const int64_t problem_oc = group_plan.grouped() ? group_plan.geometry.output_channels : OC_full;
        ir::Tensor        bias_operand = bias_src;
        ir::Expr          bias_stage_call;
        if (problem_oc % nb != 0 && !bias_prepared) {
            const int64_t padded_oc = ((problem_oc + nb - 1) / nb) * nb;
            bias_operand            = MakeTempTensor(TempName("bias_pad", source_op), { ir::Expr(padded_oc) },
                                                     bias->type());
            // The copy spans the BIAS's own element width — the operand is f32
            // (CastBiasToF32) while the feature elem_bytes is the input dtype, so
            // scaling by elem_bytes copies half the values on an fp16 conv and
            // leaves the tail block reading uninitialized memory.
            bias_stage_call         = MakeSpeCall(
                "spe_memcpy",
                {
                    ir::Expr(bias_operand), ParameterPointer(invocation, 2, group_channel_begin),
                    ir::Expr(problem_oc * (bias_src->type().bits() / 8))
            },
                { ir::Expr(bias_operand) },
                { { "spe.name_space", "spekernel" }, { "spe.dtype", SpeDtypeName(bias->type()) } });
        }
        const ir::Expr epilogue_bias = MakeSpeEpilogueUpdate(epilogue_base, "AddBias.bias",
            bias_stage_call.defined() ? ir::Expr(bias_operand)
                                      : ParameterPointer(invocation, 2, group_channel_begin));
        const ir::Expr epilogue_stride = MakeSpeEpilogueUpdate(epilogue_bias, "AddBias.bias_stride_0", ir::Expr(nb * bias->type().bytes()));
        const ir::Expr epilogue_min = MakeSpeEpilogueUpdate(epilogue_stride, "MinMaxClip.f_min_value", min_arg);
        const ir::Expr epilogue_float = MakeSpeEpilogueUpdate(epilogue_min, "MinMaxClip.f_max_value", max_arg);
        ir::Expr epilogue_init =
            QuantizedEpilogue(quant.enabled && !quant.dequant && !has_binary ? epilogue_stride : epilogue_float, quant,
                              nb, ir::Expr(int64_t(0)), has_binary);
        if (has_binary && quant.enabled && !quant.dequant) {
            epilogue_init = AttachResidualEpilogue(epilogue_init, invocation);
        }

        // --- byte-unit offsets, sunk from codegen (the "semantic sink" discipline) ---
        // rhs offset: a per-block staged TCM block is already selected (offset 0).
        // Every other form selects an nc block, but from a DIFFERENT origin: the
        // DDR operand (and a prepared whole-tensor buffer) is indexed by the GLOBAL
        // block -- `g*nc + local` for a grouped conv, because nc is per group --
        // while a whole-GROUP TCM staging holds exactly this group's weight and is
        // indexed from that group's own first block.
        const ir::Expr rhs_staged_block = framework::SimplifyTileExpr(ir::Div::Make(
            ConvGroupLocalChannel(c_global, group_index, group_plan.geometry), ir::Expr(nb)));
        const ir::Expr rhs_global_block = ConvGroupWeightBlock(c_global, group_index, group_plan.geometry, nb);
        const ir::Expr rhs_block_bytes  = ir::Mul::Make(
            (stage_rhs && weight_full_fits && !weight_prepared) ? rhs_staged_block : rhs_global_block,
            ir::Expr(kc * nb * kb * elem_bytes));
        const ir::Expr rhs_offset_bytes = (stage_rhs && !weight_full_fits)
            ? ir::Expr(int64_t(0))
            : ir::Add::Make(rhs_block_bytes, stage_rhs ? ir::Expr(int64_t(0))
                : packed_view.ByteOffset(RegionBegin(packed_view.logical_domain)));
        // spe_pack has no leading-pad coordinates. Both 1x1 forms compute only
        // the valid span at its matching output position. Keeping the original
        // count after shifting the destination would write past a leading halo.
        const ir::Expr pointwise_m_start = is_1x1_s1
            ? OutputMatrixRow(out_view, ax, batch_local,
                  framework::SimplifyTileExpr(ir::Select::Make(window.has_data, pointwise_out_h, out_view.origin[h_axis])),
                  framework::SimplifyTileExpr(ir::Select::Make(window.has_data, pointwise_out_w, out_view.origin[w_axis])))
            : m_start;
        const ir::Expr mmt4d_m = is_1x1_s1 ? pointwise_valid_rows : output_count;
        const ir::Expr mmt4d_m_start = is_1x1_s1
            ? framework::SimplifyTileExpr(ir::Select::Make(window.has_data, pointwise_m_start, ir::Expr(int64_t(0))))
            : m_start;
        auto output_point = RegionBegin(output_block);
        output_point[c_axis] = c_global;
        auto res_point = output_point;
        if (is_1x1_s1) {
            output_point[h_axis] = pointwise_out_h;
            output_point[w_axis] = pointwise_out_w;
            res_point[h_axis]    = pointwise_out_h;
            res_point[w_axis]    = pointwise_out_w;
            for (std::size_t axis = 0; axis < output_point.size(); ++axis) {
                output_point[axis] = framework::SimplifyTileExpr(ir::Select::Make(
                    window.has_data, output_point[axis], out_view.origin[axis]));
                if (has_binary) {
                    res_point[axis] = framework::SimplifyTileExpr(ir::Select::Make(
                        window.has_data, res_point[axis], res_view->origin[axis]));
                }
            }
        }
        const ir::Expr out_offset_bytes = out_view.ByteOffset(output_point);

        std::vector<ir::Expr> mmt4d_reads{
            MakeSpePackedView(ir::Expr(temp_pack), ir::Expr(int64_t(0)), SpeMmt4dLhsViewType(dtype, mb, kb)),
            MakeSpeArray({ ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
            MakeSpePackedView(rhs_arg, rhs_offset_bytes, SpeMmt4dRhsViewType(dtype, nb, kb, perm_inner)),
            MakeSpeArray({ ir::Expr(kc * nb * kb * elem_bytes), ir::Expr(nb * kb * elem_bytes) }),
        };
        if (has_binary) {
            const int64_t  res_c_phys       = res_view->strides_elements[w_axis].as_int64();
            const ir::Expr res_offset_bytes = res_view->ByteOffset(res_point);
            mmt4d_reads.push_back(
                MakeSpePackedView(ir::Expr(res_view->tensor), res_offset_bytes, SpeMmt4dResidualViewType(output_dtype)));
            mmt4d_reads.push_back(
                MakeSpeArray({ ir::Expr(mb * res_c_phys * output_bytes), ir::Expr(res_c_phys * output_bytes) }));
        }
        mmt4d_reads.push_back(MakeSpePackedView(ir::Expr(out), out_offset_bytes, SpeMmt4dOutViewType(output_dtype)));
        mmt4d_reads.push_back(
            MakeSpeArray({ ir::Expr(mb * out_c_phys * output_bytes), ir::Expr(out_c_phys * output_bytes) }));
        mmt4d_reads.push_back(mmt4d_m);
        mmt4d_reads.push_back(n_count);
        mmt4d_reads.push_back(ir::Expr(K));
        mmt4d_reads.push_back(mmt4d_m_start);
        mmt4d_reads.push_back(ConvGroupLocalChannel(c_global, group_index, group_plan.geometry));
        mmt4d_reads.push_back(epilogue_init);

        const std::string kernel_name = has_binary
                                            ? (quant.enabled ? "spe_mmt4d_add_quantize_v2" : "spe_mmt4d_add_v2")
                                            : (quant.enabled ? "spe_mmt4d_quantize_v2" : "spe_mmt4d_v2");
        const ir::Expr mmt4d_call =
            MakeSpeCall(kernel_name, std::move(mmt4d_reads), { ir::Expr(out) },
                        { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype },
                          { "spe.lhs_dtype", dtype }, { "spe.rhs_dtype", dtype }, { "spe.out_dtype", output_dtype },
                          { "spe.mb", static_cast<int>(mb) }, { "spe.nb", static_cast<int>(nb) },
                          { "spe.kb", static_cast<int>(kb) }, { "spe.perm_inner", perm_inner ? 1 : 0 },
                          { "spe.epilogue_type", epilogue } });

        // Attach the real kernel calls to the declarer's facts by id — deps / writes
        // / reads / numel / scale stay the declarer's single source of truth and are
        // NOT re-declared here.
        auto calls = schedule_decl.problem.calls;
        for (auto & call : calls) {
            if (call.id == "quant_scale_stage") { call.call = quant.scale_stage; continue; }
            if (call.id == kCallEpilogueInit) {
                call.call = epilogue_init;
            } else if (call.id == kCallBiasStage) {
                call.call = bias_stage_call;
            } else if (call.id == kCallWeightCopy) {
                call.call = memcpy_call;
            } else if (call.id == kCallIm2col) {
                call.call = im2col_call;
            } else if (call.id == kCallPack) {
                call.call = pack_call;
            } else if (call.id == kCallCompute) {
                call.call = mmt4d_call;
            }
        }
        return ApplyLoopSchedule(calls, schedule_decl.problem.axes, decision);
    };
    if (!group_plan.grouped()) {
        return emit_group(ir::Expr(int64_t(0)));
    }
    return ir::stmt::BlockRef({ ir::stmt::For(group_var, ir::Expr(int64_t(0)), group_count, ir::ForType::Serial,
                                              ir::DeviceAPI::Host, emit_group(ir::Expr(group_var))) });
}

// Expanded im2col + mmt4d (pd_op.conv2d_expand_im2col_mmt4d, int8 NHWC, IME2
// x8 fused pack). Two nested tile loops over the output (n -> oh); the body is
//
//   spe_im2col_pack_2d(padded NHWC feature -> temp_pack)   // fused im2col + A pack
//   spe_mmt4d_quantize(temp_pack, packed weight -> out)
//
// plus one whole-weight spe_memcpy hoisted above every loop when the packed
// weight fits in TCM. The im2col and the A pack are ONE call: the fused kernel
// gathers the padded feature straight into the [mc,kc,mb,kb] A layout, so there
// is no temp_im2col transient and no separate spe_pack.
//
// The feature operand is the output of pd_op.permute_expand_single_axis: NHWC,
// already padded (the op's own `paddings` is asserted zero) and channel-aligned
// with the input zero point. That is what lets the kernel address the window as
// `padded_row = output_row * stride_h` with NO pad arithmetic, and why the
// fill pointer it dereferences for its tails must be a real buffer.
//
// W and C are NOT loop axes: the fused pack writes whole aligned output rows,
// so `oh` is the only macro-step axis and both W and OC stay full. See the op's
// own contract comment and DeclareConv2dExpandIm2colMmt4dSchedule.
ir::stmt::BlockRef LowerConv2dExpandIm2colMmt4d(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto conv = invocation.op->dyn_cast<::paddle::dialect::Conv2dExpandIm2colMmt4dOp>();
    const auto & input_view = BoundOperand(invocation, 0);
    const auto & input = input_view.tensor;
    const auto & packed_view = BoundOperand(invocation, 1);
    const auto & packed = packed_view.tensor;
    const auto & bias_view = BoundOperand(invocation, 2);
    const auto & bias = bias_view.tensor;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto nominal_extent = OutputScheduleCapacity(invocation, tile_output);
    const auto & out_view = tile_output.storage;
    const auto & out = out_view.tensor;
    const ::pir::Operation * source_op = conv.operation();

    // Epilogue clip slots min(3) / max(4), null until relu/clip is fused.
    const EpilogueBound minb = ResolveEpilogueBound(invocation, 3);
    const EpilogueBound maxb = ResolveEpilogueBound(invocation, 4);
    // Pad slot (5): validate the module_init fill vector and pass its address.
    // The fused pack reads the fill value for the packed tails even when the
    // input already contains the spatial padding.
    const PadFillVector padf = ResolvePadFillVector(invocation, 5, "pd_op.conv2d_expand_im2col_mmt4d");
    (void) padf;
    const ir::Expr         pad_arg = ParameterPointer(invocation, 5);
    const DenseQuantization quant   = ResolveDenseQuantization(invocation, minb, maxb);

    const int64_t mb = conv.mb();
    const int64_t nb = conv.nb();
    const int64_t kb = conv.kb();
    const auto    strides = conv.strides();
    const auto    kernel  = conv.kernel_size();  // EXPANDED [kh, kw_expand]
    const auto    dilations = conv.dilations();
    PADDLE_ENFORCE_EQ(conv.data_format() == "NHWC", true,
                      ::common::errors::InvalidArgument("the expanded im2col algorithm is NHWC only"));
    const std::vector<int64_t> zero_paddings(4, 0);
    const std::vector<int64_t> unit_dilations{ 1, 1 };
    PADDLE_ENFORCE_EQ(conv.paddings() == zero_paddings, true,
                      ::common::errors::InvalidArgument(
                          "pd_op.conv2d_expand_im2col_mmt4d expects a zero-padded input; the padding belongs to "
                          "pd_op.permute_expand_single_axis"));
    PADDLE_ENFORCE_EQ(dilations == unit_dilations, true,
                      ::common::errors::InvalidArgument("the fused im2col pack is dilation-1 only"));
    PADDLE_ENFORCE_EQ(kernel.size(), 2U,
                      ::common::errors::InvalidArgument("expanded im2col kernel_size must be [kh, kw_expand]"));
    const int64_t kh     = kernel[0];
    const int64_t kw_exp = kernel[1];
    const int64_t sh     = strides[0];
    const int64_t sw     = strides[1];

    const LayoutAxes ax     = LayoutAxes::From(conv.data_format());
    const int        n_axis = ax.n;
    const int        c_axis = ax.c;
    const int        h_axis = ax.h;
    const int        w_axis = ax.w;

    const int64_t ic = input_view.logical_domain.axes[c_axis].size.as_int64();
    // The fused pack's reduction domain is fixed at the channel alignment:
    // the kernel reads whole channel groups per window column and the wrapper
    // asserts the resulting K-block count. Sizing the op differently would ask
    // for an instantiation that does not exist.
    PADDLE_ENFORCE_EQ(ic == 4, true,
                      ::common::errors::InvalidArgument(
                          "the fused im2col pack requires a 4-channel aligned input"));
    const int64_t K  = kh * kw_exp * ic;
    const int64_t kc = (K + kb - 1) / kb;

    const int64_t OC_full    = conv.output_channels();
    const int64_t out_c_phys = out_view.strides_elements[w_axis].as_int64();
    const int64_t elem_bytes = input->type().bits() / 8;

    std::vector<ir::Expr> extent(4);
    for (int a = 0; a < 4; ++a) {
        extent[a] = tile_output.iteration_region.axes[a].size;
    }

    const bool weight_prepared = packed_view.residency == Residency::kTcmPrepared;
    const auto schedule_decl =
        DeclareConv2dExpandIm2colMmt4dSchedule(conv, ic, extent, nominal_extent, elem_bytes, ctx.TcmCapacity(),
                                               /*staged_constant_bytes=*/0, weight_prepared,
                                               input_view.residency == Residency::kTcmScratch);
    PADDLE_ENFORCE_EQ(schedule_decl.kc, kc, ::common::errors::InvalidArgument("declared and lowered kc disagree"));
    // A prepared weight IS the whole-weight residency (the group_prepare segment
    // staged it once per worker), so the staged-vs-direct choice below follows
    // from either the declarer's capacity rule or that fact.
    const bool    stage_weight      = !weight_prepared && schedule_decl.weight_full_fits;
    const int64_t weight_full_numel = schedule_decl.weight_full_numel;
    const int64_t nc_full           = schedule_decl.nc_full;

    const LoopScheduleDecision decision = ctx.external_loop_schedule.has_value()
                                              ? *ctx.external_loop_schedule
                                              : SolveLoopSchedule(schedule_decl.problem, ctx.TcmCapacity());
    // `oh` is the only macro-step axis: the solver folds several output rows
    // into one packed A of (rows x OW) positions. W and C have no loop, so the
    // M tile's W side is the whole window and the N side is all of OC.
    const int64_t h_tile = SolvedStep(decision, "oh", 1);
    const int64_t m_tile = nominal_extent[w_axis];
    const int64_t mc     = (h_tile * m_tile + mb - 1) / mb;

    const auto output_block =
        MakeWindowOutputBlock(tile_output, ax, ir::Expr(ScheduledAxis(schedule_decl.problem, "n")),
                              ir::Expr(ScheduledAxis(schedule_decl.problem, "oh")), h_tile, ir::Expr(int64_t(0)),
                              m_tile, ir::Expr(int64_t(0)), 1);
    const auto window          = NormalizeInvocationWindow(invocation, output_block, ax);
    const ir::Expr oh_base     = output_block.axes[h_axis].begin;
    const ir::Expr w_window_base = output_block.axes[w_axis].begin;

    const std::string pack_name   = TempName("temp_pack", source_op);
    const std::string weight_name = TempName("mmt4d_weight_tcm", source_op);
    const auto temp_pack = MakeTempTensor(pack_name, { ir::Expr(mc), ir::Expr(kc), ir::Expr(mb), ir::Expr(kb) },
                                          input->type());
    ir::Tensor weight_tcm;
    if (stage_weight) {
        weight_tcm = MakeTempTensor(weight_name, { ir::Expr(weight_full_numel) }, packed->type());
    }

    const auto     h_count      = output_block.axes[h_axis].size;
    const auto     w_count      = output_block.axes[w_axis].size;
    const ir::Expr output_count = ir::Mul::Make(h_count, w_count);

    const std::string dtype = SpeDtypeName(input->type());

    // --- A matrix: fused im2col + pack, one call per oh macro step ---
    // `in` is the RAW feature tensor plus one element offset to the window's
    // first padded pixel. This window already contains the spatial padding,
    // so the four kernel padding arguments are zero.
    const ir::Expr in_offset_bytes = ir::Mul::Make(window.base_offset_elements, ir::Expr(elem_bytes));
    const ir::Expr in_ih_stride    = window.stride_h_elements;
    const ir::Expr in_iw_stride    = window.stride_w_elements;
    const ir::Expr zero(int64_t{ 0 });
    const ir::Expr im2col_pack_call = MakeSpeCall(
        "spe_im2col_pack_2d_v2",
        { MakeSpePackedView(ir::Expr(input_view.tensor), in_offset_bytes, SpePackInViewType(elem_bytes)),
          MakeSpeArray({ ir::Mul::Make(in_ih_stride, ir::Expr(elem_bytes)),
                         ir::Mul::Make(in_iw_stride, ir::Expr(elem_bytes)) }),
          MakeSpePackedView(ir::Expr(temp_pack), ir::Expr(int64_t(0)),
                            SpePackOutViewType(elem_bytes, mb, kb, false, false)),
          MakeSpeArray({ ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
          // input_shape is the readable window; output_shape is THIS tile's
          // output plane, because the kernel decodes the row ordinal as
          // `mz / output_shape[1]` against a window-local base.
          MakeSpeArray({ WindowReadableH(window), WindowReadableW(window) }),
          MakeSpeArray({ h_count, w_count }), zero, zero, zero, zero, zero, output_count, pad_arg },
        { ir::Expr(temp_pack) },
        { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype }, { "spe.lhs_dtype", dtype },
          { "spe.rhs_dtype", dtype }, { "spe.out_dtype", dtype }, { "spe.mb", static_cast<int>(mb) },
          // The pack's inner block IS the packed A's width, which the consumer
          // mmt4d reads as its own kb — not the mmt4d's N block.
          { "spe.nb", static_cast<int>(kb) }, { "spe.kb", static_cast<int>(kb) },
          { "spe.kh", static_cast<int>(kh) }, { "spe.kw", static_cast<int>(kw_exp) },
          { "spe.sh", static_cast<int>(sh) }, { "spe.sw", static_cast<int>(sw) },
          { "spe.dh", 1 }, { "spe.dw", 1 } });

    // --- B matrix: one whole-weight memcpy, hoisted above every loop ---
    ir::Expr memcpy_call;
    if (stage_weight) {
        memcpy_call = MakeSpeCall(
            "spe_memcpy",
            { ir::Expr(weight_tcm), ParameterPointer(invocation, 1), ir::Expr(weight_full_numel * elem_bytes) },
            { ir::Expr(weight_tcm) }, { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype } });
    }

    // Preserve the specialization decision, including HP and quantization bits.
    const int epilogue = static_cast<int>(conv.epilogue());
    const ir::Expr min_arg = EpilogueBoundExpr(minb, dtype, true);
    const ir::Expr max_arg = EpilogueBoundExpr(maxb, dtype, false);
    const ir::Expr rhs_arg = stage_weight ? ir::Expr(weight_tcm) : ir::Expr(packed);

    const std::string epi_name    = TempName("mmt4d_epi", source_op);
    const ir::Expr    epilogue_base = MakeSpeEpilogue("bias_minmax", (!quant.enabled && (epilogue & ::paddle::dialect::SpineEpilogue::kHpAddBias)) ? "_spe_fp16_" : "float", epi_name);
    const bool        bias_prepared = bias_view.residency == Residency::kTcmPrepared;
    const ir::Tensor  bias_src      = bias;
    // The mmt4d epilogue reads nb bias values per OC block regardless of the
    // tail clamp, so an OC not aligned to nb needs a padded copy readable to
    // the block ceiling.
    ir::Tensor        bias_operand = bias_src;
    ir::Expr          bias_stage_call;
    if (OC_full % nb != 0 && !bias_prepared) {
        const int64_t padded_oc = ((OC_full + nb - 1) / nb) * nb;
        bias_operand = MakeTempTensor(TempName("bias_pad", source_op), { ir::Expr(padded_oc) }, bias->type());
        bias_stage_call = MakeSpeCall(
            "spe_memcpy",
            { ir::Expr(bias_operand), ParameterPointer(invocation, 2), ir::Expr(OC_full * (bias_src->type().bits() / 8)) },
            { ir::Expr(bias_operand) },
            { { "spe.name_space", "spekernel" }, { "spe.dtype", SpeDtypeName(bias->type()) } });
    }
    const ir::Expr epilogue_bias = MakeSpeEpilogueUpdate(
        epilogue_base, "AddBias.bias",
        bias_stage_call.defined() ? ir::Expr(bias_operand) : ParameterPointer(invocation, 2));
    const ir::Expr epilogue_stride = MakeSpeEpilogueUpdate(epilogue_bias, "AddBias.bias_stride_0", ir::Expr(nb * bias->type().bytes()));
    const ir::Expr epilogue_min    = MakeSpeEpilogueUpdate(epilogue_stride, "MinMaxClip.f_min_value", min_arg);
    const ir::Expr epilogue_float  = MakeSpeEpilogueUpdate(epilogue_min, "MinMaxClip.f_max_value", max_arg);
    const ir::Expr epilogue_init = QuantizedEpilogue(quant.enabled ? epilogue_stride : epilogue_float, quant, nb);

    // C is not a loop axis: the whole OC range is one N block range starting at
    // channel zero, clamped to the logical OC and the output tensor's own C
    // extent (a channel-strip output is legal).
    const ir::Expr n_count = framework::SimplifyTileExpr(
        ir::Min::Make(ir::Expr(OC_full), framework::SimplifyTileExpr(extent[c_axis])));

    // --- byte-unit offsets ---
    // The packed weight is a full init-time constant buffer, never tiled.
    const ir::Expr rhs_offset_bytes =
        stage_weight ? ir::Expr(int64_t(0)) : packed_view.ByteOffset(RegionBegin(packed_view.logical_domain));

    const ir::Expr m_start = OutputMatrixRow(out_view, ax, output_block.axes[n_axis].begin, oh_base, w_window_base);
    auto           output_point = RegionBegin(output_block);
    output_point[c_axis] = ir::Expr(int64_t(0));
    const ir::Expr out_offset_bytes = out_view.ByteOffset(output_point);

    const ir::Expr mmt4d_call =
        MakeSpeCall(quant.enabled ? "spe_mmt4d_quantize_v2" : "spe_mmt4d_v2",
                    { MakeSpePackedView(ir::Expr(temp_pack), ir::Expr(int64_t(0)),
                                        SpeMmt4dLhsViewType(dtype, mb, kb)),
                      MakeSpeArray({ ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
                      MakeSpePackedView(rhs_arg, rhs_offset_bytes, SpeMmt4dRhsViewType(dtype, nb, kb, false)),
                      MakeSpeArray({ ir::Expr(kc * nb * kb * elem_bytes), ir::Expr(nb * kb * elem_bytes) }),
                      MakeSpePackedView(ir::Expr(out), out_offset_bytes, SpeMmt4dOutViewType(dtype)),
                      MakeSpeArray({ ir::Expr(mb * out_c_phys * elem_bytes), ir::Expr(out_c_phys * elem_bytes) }),
                      output_count, n_count, ir::Expr(K), m_start, ir::Expr(int64_t(0)), epilogue_init },
                    { ir::Expr(out) },
                    { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype }, { "spe.lhs_dtype", dtype },
                      { "spe.rhs_dtype", dtype }, { "spe.out_dtype", dtype }, { "spe.mb", static_cast<int>(mb) },
                      { "spe.nb", static_cast<int>(nb) }, { "spe.kb", static_cast<int>(kb) },
                      { "spe.perm_inner", 0 }, { "spe.epilogue_type", epilogue } });

    // Attach the real kernel calls to the declarer's facts by id — deps /
    // writes / reads / numel / scale stay the declarer's single source of truth.
    auto calls = schedule_decl.problem.calls;
    for (auto & call : calls) {
        if (call.id == "quant_scale_stage") { call.call = quant.scale_stage; continue; }
        if (call.id == kCallEpilogueInit) {
            call.call = epilogue_init;
        } else if (call.id == kCallBiasStage) {
            call.call = bias_stage_call;
        } else if (call.id == kCallWeightCopy) {
            call.call = memcpy_call;
        } else if (call.id == kCallPack) {
            call.call = im2col_pack_call;
        } else if (call.id == kCallCompute) {
            call.call = mmt4d_call;
        }
    }
    return ApplyLoopSchedule(calls, schedule_decl.problem.axes, decision);
}

// Direct conv2d (pd_op.conv2d_direct, fp16 / ime2 / vlen1024 / 3x3 / s1 / d1).
// Four nested tile loops over the output (n → oh → wi → ocb); the innermost
// body is the three-call sequence spe_direct_conv2d_v2 needs:
//
//   spe_memcpy2d(packed_w @ ocb block -> weight_tcm)   // [kc,kh,kw,nb,kb]
//   spe_direct_conv2d_pack(input -> pack_tcm)          // [kh,mc,kc,mb,kb]
//   spe_direct_conv2d_v2(pack_tcm, weight_tcm -> out)
//
// Direct conv keeps kh/kw as independent sliding dims (reduction k = ic), so
// the feature is packed (not im2col'd) into the A layout [kh,mc,kc,mb,kb] and
// the weight is pre-packed to [nc,kc,kh,kw,nb,kb] (kc = ceil(ic/kb)). The
// m16n32k8 block (mb/nb/kb = 16/32/8) is fixed by the engine's instantiation
// and materialized in the op attributes by the specialization pass.
ir::stmt::BlockRef LowerConv2dDirect(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto conv = invocation.op->dyn_cast<::paddle::dialect::Conv2dDirectOp>();
    const auto & input_view = BoundOperand(invocation, 0);
    const auto & input = input_view.tensor;
    const auto & packed_view = BoundOperand(invocation, 1);
    const auto & packed = packed_view.tensor;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto nominal_extent = OutputScheduleCapacity(invocation, tile_output);
    const auto & out_view = tile_output.storage;
    const auto & out = out_view.tensor;
    const ::pir::Operation * source_op = conv.operation();

    const EpilogueBound minb = ResolveEpilogueBound(invocation, 3);
    const EpilogueBound maxb = ResolveEpilogueBound(invocation, 4);
    // Pad fill-value slot (5): the init buffer the module_init allocated and
    // filled (zero today), or the null pointer for the constant fast path.
    const PadFillVector padf = ResolvePadFillVector(invocation, 5, "pd_op.conv2d_direct");

    const int64_t mb = conv.mb();
    const int64_t nb = conv.nb();
    const int64_t kb = conv.kb();
    const auto    strides  = conv.strides();    // [sh, sw]
    const auto    kernel   = conv.kernel_size();  // [3, 3]
    const int64_t kh = kernel[0];
    const int64_t kw = kernel[1];
    const int64_t sh = strides[0];
    const int64_t sw = strides[1];

    const LayoutAxes ax = LayoutAxes::From(conv.data_format());
    const int n_axis = ax.n;
    const int c_axis = ax.c;
    const int h_axis = ax.h;
    const int w_axis = ax.w;

    // The tile owns exactly ONE group of a grouped conv (see conv_group.h and
    // TileStrategySearchSpace::channel_group_extent): the reduction k = ic, the
    // packed rhs block and every per-channel epilogue vector are that group's
    // slice. `in_c` stays the FULL feature channel count -- the tensor fact the
    // window and the pad vector are read with.
    const int64_t in_c    = input_view.logical_domain.axes[c_axis].size.as_int64();
    const int64_t OC_full = conv.output_channels();
    const ConvGroupPlan group_plan = PlanConvGroup(OC_full, in_c, conv.group(),
        tile_output.iteration_region.axes[c_axis].begin, "pd_op.conv2d_direct");
    const int64_t ic = group_plan.geometry.input_channels;
    const int64_t kc = (ic + kb - 1) / kb;

    // Packed-A column-block count.
    //
    // The compute kernel walks the output columns in `mr == mb / sw` sized
    // blocks (s1: mr=16, s2: mr=8) and, for EACH such block, reads `mc_window`
    // consecutive packed column-blocks starting at that block's own index:
    //
    //     a_ptr = feature + (m_index / mr) * mc_stride      // spe_direct_conv2d_v2
    //
    // So the pack must cover the LAST output block's window too, not just the
    // first one's. With `m_blocks` output blocks the highest packed block touched
    // is `(m_blocks - 1) + mc_window`, i.e. the pack has to over-write by
    // `m_blocks - 1` blocks:
    //
    //     m=30, mb=16, kw=3  ->  m_blocks=2, mc_window=2  ->  mc=3  (48 columns)
    //
    // 32 columns would NOT be enough there: output block 1 starts at packed block
    // 1 and still reads mc_window=2 blocks, so it slides into packed block 2. A
    // short pack leaves that block uninitialised, and the garbage it accumulates
    // saturates fp16 to +/-65504 instead of failing visibly.
    //
    // `mb` is the INPUT-W tap block (feature layout [kh,mc,kc,mb,kb]), which is
    // stride-independent; `mr = mb/sw` is the OUTPUT-W block the compute walks.
    // Because mr*sw == mb, `mc_window = ceil((mr*sw + kw - 1)/mb)` is the same
    // for s1 and s2, so the pack buffer (and hence the scratch budget) does not
    // grow for downsample layers.
    //
    // `m` is a runtime extent, so size the buffer from its compile-time upper
    // bound: this lowering tiles the W axis by `mr` and issues one call per tile,
    // hence m <= mr and m_blocks == 1 today (mc == mc_window). The general form is
    // kept so widening the W tile cannot silently under-allocate.
    PADDLE_ENFORCE_EQ(mb % sw, 0,
                      ::common::errors::InvalidArgument("conv2d_direct requires stride to divide mb"));

    // Every axis — including the channel — follows the worker's WINDOW: a
    // spatially degenerate group (a 1x1xC head) tiles the channel axis, and a
    // full-shape extent there would re-run the whole channel range per strip
    // (redundant work whose writes also escape the tensor on the window ops).
    // The search declares under the nominal tile (same window), so this is the
    // one fact both sides share. Logical tensor-end facts use op metadata;
    // physical row strides use the output allocation.
    std::vector<ir::Expr> extent(4);
    for (int a = 0; a < 4; ++a) {
        extent[a] = tile_output.iteration_region.axes[a].size;
    }
    // A grouped conv's declared problem is ONE group: K, kc, the packed rhs
    // block, the TCM capacity rule and the N tail clamp are all that group's
    // slice, so the C axis the schedule sees is the per-group channel count.
    // The group loop above walks the rest of the tile's channels.
    if (group_plan.grouped()) {
        extent[c_axis] = ir::Expr(group_plan.geometry.output_channels);
    }

    const std::string dtype     = SpeDtypeName(input->type());
    const int64_t     elem_bytes = input->type().bits() / 8;
    const int64_t     out_bytes = out->type().bits() / 8;
    const std::string out_dtype = SpeDtypeName(out->type());

    // Pure loop-schedule facts declaration (shared with the fusion search — see
    // loop_schedule_declare.h). Single source of truth for the whole-weight
    // capacity rule and the ocb-outer placement rule; the lowering below only
    // re-attaches real kernel calls and sizes scratch from the returned
    // decisions, never re-deriving them. A prepared weight (group_prepare
    // segment) is declared with no weight-copy fact and no weight footprint.
    const bool weight_prepared = packed_view.residency == Residency::kTcmPrepared;
    PADDLE_ENFORCE_EQ(!group_plan.grouped() || !weight_prepared, true,
        ::common::errors::InvalidArgument("a grouped conv must not prepare its weight"));
    // See LowerConv2dIm2colMmt4d: a stamped decision PINS the 2D-vs-four-axis
    // problem shape in both directions (the declarer's own capacity gate sees
    // different inputs here than at the search). A materialized decision's
    // axis order is always written in full and carries no oh/wi; a four-axis
    // decision carries oh/wi or an empty (identity) order.
    std::optional<bool> a_materialized_replay;
    if (ctx.external_loop_schedule.has_value()) {
        const auto & order      = ctx.external_loop_schedule->axis_order;
        const bool   has_spatial = !order.empty() && std::any_of(order.begin(), order.end(),
                                                                [](const ir::Var & v) {
                                                                    return v->name == "oh" || v->name == "wi";
                                                                });
        a_materialized_replay   = order.empty() ? std::optional<bool>(false) : std::optional<bool>(!has_spatial);
    }
    // Capacity is frozen as nominal width plus nonnegative propagated halo.
    // Equality therefore preserves the historical no-W-halo scheduling gate;
    // it does not reconstruct input geometry or introduce a broader policy.
    bool allow_compact_rows = true;
    if (out_view.residency == Residency::kTcmScratch) {
        const auto nominal_shape = framework::BuildNominalTileShape(framework::ReadOperationTilePlan(*source_op));
        allow_compact_rows = out_view.capacity_shape[w_axis] == nominal_shape[w_axis];
    }
    const auto declare = [&](bool staged) {
        return DeclareConv2dDirectSchedule(conv, ic, extent, nominal_extent, elem_bytes, ctx.TcmCapacity(),
                                           /*staged_constant_bytes=*/0, weight_prepared, a_materialized_replay,
                                           nullptr, nullptr, allow_compact_rows,
                                           input_view.residency == Residency::kTcmScratch, staged);
    };
    LoopScheduleDecision decision;
    if (ctx.external_loop_schedule) {
        decision = *ctx.external_loop_schedule;
    } else {
        std::vector<LoopScheduleProblem> candidates{ declare(true).problem };
        if (!weight_prepared) candidates.push_back(declare(false).problem);
        decision = SolveLoopScheduleCandidates(candidates, ctx.TcmCapacity()).result.decision;
    }
    PADDLE_ENFORCE_EQ(
        decision.staged_read_operands.empty() || decision.staged_read_operands == std::vector<int64_t>{ 1 }, true,
        ::common::errors::InvalidArgument("direct Conv may only stage operand 1"));
    PADDLE_ENFORCE_EQ(!weight_prepared || decision.staged_read_operands.empty(), true,
        ::common::errors::InvalidArgument("prepared direct Conv RHS cannot also be locally staged"));
    const bool stage_rhs = !decision.staged_read_operands.empty();
    const auto schedule_decl = declare(stage_rhs);
    // For halo-widened scratch, H and W use block ordinals. Carry halo in the element base so a
    // multi-row macro step neither loses leading rows nor multiplies a
    // negative loop minimum by the step.
    // See LowerConv2dIm2colMmt4d: a prepared weight IS the whole-weight
    // residency — the offset folding and buffer sizing below must treat it as
    // such regardless of the declarer's budget-side flag.
    const bool    weight_full_fits  = weight_prepared || schedule_decl.weight_full_fits;
    const int64_t weight_full_numel = schedule_decl.weight_full_numel;
    const int64_t nc_full           = schedule_decl.nc_full;
    const int64_t mr                = schedule_decl.mr;
    const int64_t mc_window         = schedule_decl.mc_window;

    const std::string weight_name = TempName("dc_weight_tcm", source_op);
    const std::string pack_name   = TempName("dc_pack_tcm", source_op);

    // The 2D materialized schedule: the problem's axes are [n, ocb] only — the
    // whole local window packs ONCE above every loop (empty-deps pack fact),
    // and the compute call spans the FULL window (the kernel walks h x m
    // internally). The oh/wi loop variables do not exist in this form; every
    // expression below that used them takes its full-window / window-start
    // value instead — mirroring LowerConv2dIm2colMmt4d's materialized form.
    const bool a_materialized = schedule_decl.a_materialized;
    const auto ocb = ScheduledAxis(schedule_decl.problem, "ocb");
    const int64_t h_tile = a_materialized ? nominal_extent[h_axis] : SolvedStep(decision, "oh", 1);
    const int64_t m_tile = a_materialized ? nominal_extent[w_axis] : SolvedStep(decision, "wi", mr);
    const int64_t n_tile   = SolvedStep(decision, "ocb", nb);
    // ceil: the materialized m_tile is the raw window width, not a solver step
    // (a multiple of mr) — the block count still counts every partial block.
    const int64_t m_blocks = (m_tile + mr - 1) / mr;
    const int64_t mc       = m_blocks - 1 + mc_window;
    const int64_t packed_h = kh + (h_tile - 1) * sh;
    // The declarer owns the physical read guard. Pack it using the same
    // boundary-checked row gather; it is never part of compute's output H.
    const int64_t pack_rows = packed_h + schedule_decl.pack_guard_rows;
    // --- one iteration per group the tile covers ------------------------
    // The channel axis only splits into tiles at GROUP granularity (the
    // cluster pass keeps the tile alignment a multiple of ocg), but the worker
    // budget can be smaller than the group count, so the group is a LOOP
    // here: one iteration per group the tile owns, each a complete,
    // self-contained conv problem with its own window, weight block and
    // epilogue vectors. `group == 1` runs one iteration at index zero and
    // leaves every expression at its ungrouped form.
    const int64_t ocg = group_plan.geometry.output_channels;
    ir::Var       group_var("group");
    // ceil: a boundary tile's channel window extent is only known at dispatch,
    // and the alignment rule makes it a whole number of groups. The bounds are
    // DECLARED on the loop var (the certification every scheduled axis gets)
    // because the group coordinate enters block predicates, and an uncertified
    // block coordinate cannot be proven.
    const ir::Expr tile_c_origin = tile_output.iteration_region.axes[c_axis].begin;
    const ir::Expr group_count   = framework::SimplifyTileExpr(ir::Div::Make(
        ir::Add::Make(ir::Min::Make(ir::Expr(nominal_extent[c_axis]),
                                    ir::Sub::Make(ir::Expr(OC_full), tile_c_origin)),
                      ir::Expr(ocg - 1)),
        ir::Expr(ocg)));
    if (group_plan.grouped()) {
        DeclareTileOutputOrdinal(ir::Expr(group_var), group_count, 1);
    }
    // `group_local` is the group's position WITHIN the tile; the global group
    // ordinal (what the packed weight and the feature window are addressed by)
    // adds the tile's own first group.
    const auto    emit_group = [&](const ir::Expr & group_local) -> ir::stmt::BlockRef {
        const ir::Expr group_index =
            framework::SimplifyTileExpr(ir::Add::Make(group_plan.index, group_local));
        const ir::Expr group_channel_begin = ConvGroupChannelBegin(group_index, group_plan.geometry);
        // The per-channel epilogue vectors are the GROUP's slice, so they are
        // resolved per iteration: the correction's block origin differs from the
        // dense channel origin whenever ocg is not a multiple of nb, and the
        // tile's own base group is not the iteration's group.
        const auto quant = ResolveDenseQuantization(invocation, minb, maxb, group_plan, group_index);
        auto           group_tile          = tile_output;
        if (group_plan.grouped()) {
            const auto & tile_c = tile_output.iteration_region.axes[c_axis];
            group_tile.iteration_region.axes[c_axis] = {
                framework::SimplifyTileExpr(
                    ir::Add::Make(tile_c.begin, ir::Mul::Make(group_local, ir::Expr(ocg)))),
                ir::Expr(ocg)
            };
        }
        const auto output_block = MakeWindowOutputBlock(group_tile, ax,
            a_materialized ? ir::Expr(int64_t(0)) : ir::Expr(ScheduledAxis(schedule_decl.problem, "n")),
            a_materialized ? ir::Expr(int64_t(0)) : ir::Expr(ScheduledAxis(schedule_decl.problem, "oh")), h_tile,
            a_materialized ? ir::Expr(int64_t(0)) : ir::Expr(ScheduledAxis(schedule_decl.problem, "wi")), m_tile,
            ir::Expr(int64_t(0)), 1);
        const auto window = NormalizeInvocationWindow(
            invocation, output_block, ax, ConvGroupFeatureOffset(group_index, group_plan.geometry));
        const ir::Expr w_tile_base = output_block.axes[w_axis].begin;

        // Loop-local scratch: the staged weight block [kc*kh*kw*n_tile*kb] and the
        // packed A tile [kh*mc*kc*mb*kb], both flattened. Whole-weight staging sizes
        // the weight for the full OC extent instead of the per-block n_tile. A
        // prepared weight consumes the group_prepare segment's buffer instead.
        const auto weight_tcm =
            !stage_rhs
                ? packed
                : MakeTempTensor(
                      weight_name,
                      { ir::Expr(weight_full_fits ? kc * nc_full * kh * kw * nb * kb : kc * kh * kw * n_tile * kb) },
                      packed->type());
        const auto pack_tcm =
            MakeTempTensor(pack_name, { ir::Expr(pack_rows * mc * kc * mb * kb) }, input->type());

        const ir::Expr w_count = output_block.axes[w_axis].size;
        const ir::Expr h_count = output_block.axes[h_axis].size;
        // The block count clamps against the WINDOW and the OUTPUT TENSOR's end:
        // a group whose grid tiles the channel axis shifts global C by the strip
        // origin while the window clamp alone stays loop-local — the
        // last blocks of a shifted strip would write past the tensor. Same rule
        // as the im2col conv's n_count.
        const auto c_block = MakeOutputAxisBlock(group_tile.iteration_region.axes[c_axis], ir::Expr(ocb), n_tile);
        const ir::Expr c_global = c_block.logical_begin;
        const ir::Expr n_count        = ir::Min::Make(
            ir::Min::Make(ir::Expr(n_tile), ir::Sub::Make(extent[c_axis], ir::Mul::Make(ir::Expr(ocb), ir::Expr(n_tile)))),
            ir::Sub::Make(ir::Expr(OC_full), c_global));

        // --- weight block: spe_memcpy([nc,kc,kh,kw,nb,kb] -> weight_tcm) ---
        // Whole-weight staging copies the full constant once (offset 0, hoisted by
        // empty loop_deps); the per-block fallback selects the step's blocks. A
        // prepared weight's copy already ran in the group_prepare segment (nothing
        // binds to the absent weight-copy fact). The src offset is in ELEMENTS
        // (typed pointer), the size in bytes. Same addressing rule as the im2col
        // conv's staging: the per-step source block is the GLOBAL one (c_global
        // folds the channel-strip origin), and the span is exactly the blocks the
        // kernel reads this step — ceil(n_count / nb), never a full n_tile (the
        // tail step would otherwise read past the packed weight's end).
        ir::Expr memcpy_call;
        if (stage_rhs) {
            const ir::Expr step_blocks =
                ir::Div::Make(ir::Add::Make(n_count, ir::Expr(nb - 1)), ir::Expr(nb));
            // A whole-weight staging copies ONE GROUP (the capacity the declarer
            // priced), so its source is the group's slice of the packed tensor; the
            // per-block form copies this step's blocks by their global index. For an
            // ungrouped conv `group_index` is zero and the global block equals
            // the old `c_global/nb`, so both forms are unchanged.
            const ir::Expr w_in_off_elem =
                weight_full_fits
                    ? ir::Mul::Make(group_index, ir::Expr(weight_full_numel))
                    : ir::Mul::Make(ConvGroupWeightBlock(c_global, group_index, group_plan.geometry, nb),
                                    ir::Expr(kc * kh * kw * nb * kb));
            const ir::Expr w_bytes =
                weight_full_fits
                    ? ir::Expr(weight_full_numel * elem_bytes)
                    : ir::Mul::Make(step_blocks, ir::Expr(kc * kh * kw * nb * kb * elem_bytes));
            const ir::Expr memcpy_src = ParameterPointer(invocation, 1, w_in_off_elem);
            memcpy_call = MakeSpeCall("spe_memcpy", { ir::Expr(weight_tcm), memcpy_src, w_bytes },
                                      { ir::Expr(weight_tcm) },
                                      { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype } });
        }

        // Preserve the packed capacity, including the declarer's guard rows.
        // The exact semantic request bounds the real input; extra packed lanes
        // and rows are filled by the existing pack kernel instead of read from
        // another worker's unowned data. Starts are relative to first valid input.
        const ir::Expr direct_pack_call = MakeSpeCall(
            "spe_direct_conv2d_pack", { window.base, MakeSpePackedView(ir::Expr(pack_tcm),ir::Expr(int64_t(0)),SpePanelViewType(dtype,mb,kb,false)), MakeSpeArray({ WindowReadableH(window), WindowReadableW(window) }),
                                        MakeSpeArray({ window.stride_h_elements, window.stride_w_elements }), MakeSpeArray({ window.start_h, window.start_w }),
                                        MakeSpeArray({ ir::Expr(pack_rows), ir::Expr(mc), ir::Expr(kc) }), ir::Expr(int64_t(0)), ir::Expr(int64_t(0)), ir::Expr(ic), PadFillArgument(padf) },
            { ir::Expr(pack_tcm) },
            { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype },
              { "spe.mb", static_cast<int>(mb) }, { "spe.kb", static_cast<int>(kb) } });

        // --- compute: spe_direct_conv2d_v2(pack_tcm, weight_tcm -> out) ---
        // The direct kernel's H loop slides over the packed input-row slab, so
        // one call may cover the H macro step selected by the access cost.
        const int epilogue = static_cast<int>(conv.epilogue());
        const ir::Expr min_arg = EpilogueBoundExpr(minb, quant.dequant ? "float" : dtype, true);
        const ir::Expr max_arg = EpilogueBoundExpr(maxb, quant.dequant ? "float" : dtype, false);
        const ir::Expr m_start  = PhysicalAxisCoordinate(out_view, w_axis, w_tile_base);
        auto output_point = RegionBegin(output_block);
        output_point[c_axis] = c_global;
        const ir::Expr out_off = out_view.ElemOffset(output_point);
        // out offset, sunk from codegen: element-unit origin scaled to bytes.
        const ir::Expr out_offset_bytes = ir::Mul::Make(out_off, ir::Expr(out_bytes));
        // Epilogue parameter pack (bias + min/max clip), sunk into IR as a
        // immutable epilogue chain (bias always present, min/max may
        // be null).
        const std::string epi_name = TempName("direct_epi", source_op);
        const ir::Expr epilogue_base = MakeSpeEpilogue("bias_minmax", "float", epi_name);
        // A grouped conv's epilogue reads the GROUP's bias slice (n_start is
        // group-local, see the call below), so the operand pointer follows the
        // group. A prepared bias would be the whole tensor's buffer -- grouped
        // convs never prepare it (see ConvPrepareCandidates).
        PADDLE_ENFORCE_EQ(!group_plan.grouped() ||
                RequireTensorOperand(invocation, 2).tensor->residency != Residency::kTcmPrepared,
            true, ::common::errors::InvalidArgument("a grouped conv must not prepare its bias"));
        const ir::Expr epilogue_bias = MakeSpeEpilogueUpdate(
            epilogue_base, "AddBias.bias", ParameterPointer(invocation, 2, group_channel_begin));
        const ir::Expr epilogue_stride = MakeSpeEpilogueUpdate(epilogue_bias, "AddBias.bias_stride_0", ir::Expr(nb * 4));
        const ir::Expr epilogue_min = MakeSpeEpilogueUpdate(epilogue_stride, "MinMaxClip.f_min_value", min_arg);
        const ir::Expr epilogue_float = MakeSpeEpilogueUpdate(epilogue_min, "MinMaxClip.f_max_value", max_arg);
        const ir::Expr epilogue_init = QuantizedEpilogue(quant.enabled && !quant.dequant ? epilogue_stride : epilogue_float, quant, nb);
        // Weight base offset (bytes). Per-block staging leaves the step's blocks
        // already selected (offset 0); whole-weight staging holds exactly ONE
        // GROUP's weight, so it selects the step's block from the GROUP's own first
        // block — the `c_global` fold minus the group origin, never the window-local
        // ocb alone (a shifted channel strip would read another strip's weights).
        const ir::Expr weight_offset_bytes =
            (weight_prepared || (stage_rhs && weight_full_fits))
                ? ir::Mul::Make(
                      framework::SimplifyTileExpr(ir::Div::Make(
                          ConvGroupLocalChannel(c_global, group_index, group_plan.geometry), ir::Expr(nb))),
                      ir::Expr(kc * kh * kw * nb * kb * elem_bytes))
                : ir::Expr(int64_t(0));
        const ir::Expr weight_base = stage_rhs ? ir::Expr(weight_tcm) :
            ParameterPointer(invocation, 1, weight_prepared ? ir::Expr(int64_t(0)) :
                ir::Mul::Make(ConvGroupWeightBlock(c_global, group_index, group_plan.geometry, nb),
                              ir::Expr(kc * kh * kw * nb * kb)));
        const ir::Expr direct_conv2d_call = MakeSpeCall(
            quant.enabled ? "spe_direct_conv2d_quantize_v2" : "spe_direct_conv2d_v2",
            { MakeSpePackedView(ir::Expr(pack_tcm),ir::Expr(int64_t(0)),SpeMmt4dLhsViewType(dtype,mb,kb)),
              MakeSpeArray({ ir::Expr(int64_t(0)), ir::Expr(mc * kc * mb * kb * elem_bytes), ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
              MakeSpePackedView(weight_base,weight_offset_bytes,SpeMmt4dRhsViewType(dtype,nb,kb,false)),
              MakeSpeArray({ ir::Expr(kc * kh * kw * nb * kb * elem_bytes), ir::Expr(kh * kw * nb * kb * elem_bytes), ir::Expr(kw * nb * kb * elem_bytes), ir::Expr(nb * kb * elem_bytes) }),
              MakeSpePackedView(ir::Expr(out),out_offset_bytes,SpeMmt4dOutViewType(out_dtype)),
              MakeSpeArray({ ir::Mul::Make(out_view.strides_elements[n_axis], ir::Expr(out_bytes)),
                             ir::Mul::Make(out_view.strides_elements[h_axis], ir::Expr(out_bytes)),
                             ir::Mul::Make(out_view.strides_elements[w_axis], ir::Expr(out_bytes)) }),
              ir::Expr(int64_t(1)), h_count, w_count, n_count, ir::Expr(ic), m_start,
              ConvGroupLocalChannel(c_global, group_index, group_plan.geometry), epilogue_init },
            { ir::Expr(out) },
            { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype },
              { "spe.lhs_dtype", dtype }, { "spe.rhs_dtype", dtype }, { "spe.out_dtype", out_dtype },
              { "spe.mb", static_cast<int>(mb) }, { "spe.nb", static_cast<int>(nb) },
              { "spe.kb", static_cast<int>(kb) },
              { "spe.kh", static_cast<int>(kh) }, { "spe.kw", static_cast<int>(kw) },
              { "spe.sh", static_cast<int>(sh) }, { "spe.sw", static_cast<int>(sw) },
              { "spe.epilogue_type", epilogue } });

        // Attach the real kernel calls to the declarer's facts by id — deps / writes
        // / reads / numel / scale stay the declarer's single source of truth.
        auto calls = schedule_decl.problem.calls;
        for (auto & call : calls) {
            if (call.id == "quant_scale_stage") { call.call = quant.scale_stage; continue; }
            if (call.id == kCallEpilogueInit) {
                call.call = epilogue_init;
            } else if (call.id == kCallWeightCopy) {
                call.call = memcpy_call;
            } else if (call.id == kCallPack) {
                call.call = direct_pack_call;
            } else if (call.id == kCallCompute) {
                call.call = direct_conv2d_call;
            }
        }
        return ApplyLoopSchedule(calls, schedule_decl.problem.axes, decision);
    };
    if (!group_plan.grouped()) {
        return emit_group(ir::Expr(int64_t(0)));
    }
    return ir::stmt::BlockRef({ ir::stmt::For(group_var, ir::Expr(int64_t(0)), group_count, ir::ForType::Serial,
                                              ir::DeviceAPI::Host, emit_group(ir::Expr(group_var))) });
}

// Matmul with a pre-packed constant rhs [nc,kc,nb,kb] (pd_op.matmul_mmt4d_constant).
// The lhs is a bare [M,K] (not im2col); the A-pack reuses the same spe_pack<mb,kb>
// the conv im2col path calls — that pack machinery was built for matmul, conv only
// borrows it. Float uses the broadly instantiated ADD_BIAS_MINMAXCLIP (136),
// with a null bias or unbounded clip when absent. Quantized paths preserve the
// specialization's complete requant, HP or dequant epilogue mask.
ir::stmt::BlockRef LowerMatmulMmt4dConstant(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto mm         = invocation.op->dyn_cast<::paddle::dialect::MatmulMmt4dConstantOp>();
    const auto mm_bin     = invocation.op->dyn_cast<::paddle::dialect::MatmulMmt4dConstantWithBinaryOp>();
    const bool has_binary = static_cast<bool>(mm_bin);
    PADDLE_ENFORCE_EQ(
        static_cast<bool>(mm) || has_binary, true,
        ::common::errors::InvalidArgument(
            "LowerMatmulMmt4dConstant requires MatmulMmt4dConstantOp or MatmulMmt4dConstantWithBinaryOp"));
    const auto & lhs_view = BoundOperand(invocation, 0);
    const auto & lhs = lhs_view.tensor;
    const auto & rhs_view = BoundOperand(invocation, 1);
    const auto & rhs = rhs_view.tensor;
    const TileStorageView * res_view = has_binary ? &BoundOperand(invocation, 9) : nullptr;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto & out_view = tile_output.storage;
    const auto & out = out_view.tensor;

    // Epilogue slots preserve their original PIR identities. Absent bias and
    // clip operands do not shift any later parameter's binding.
    const auto * op = invocation.op;
    ir::Tensor   bias;  // undefined == absent
    if (op->operand_source(2)) bias = BoundOperand(invocation, 2).tensor;
    const EpilogueBound minb = ResolveEpilogueBound(invocation, 3);
    const EpilogueBound maxb = ResolveEpilogueBound(invocation, 4);
    // Matmul retains the original pad slot although its feature access has no spatial padding.
    (void) ResolvePadFillVector(invocation, 5,
                                has_binary ? "pd_op.matmul_mmt4d_constant_with_binary" : "pd_op.matmul_mmt4d_constant");
    const auto quant = ResolveDenseQuantization(invocation, minb, maxb);
    const bool perm_inner = mm ? mm.perm_inner() : mm_bin.perm_inner();
    PADDLE_ENFORCE_EQ(!quant.enabled || !perm_inner, true,
        ::common::errors::InvalidArgument("quantized mmt4d requires packed [nc,kc,nb,kb] weights"));

    const int64_t mb = mm ? mm.mb() : mm_bin.mb();
    const int64_t nb = mm ? mm.nb() : mm_bin.nb();
    const int64_t kb = mm ? mm.kb() : mm_bin.kb();
    const int64_t op_epi = mm ? mm.epilogue() : mm_bin.epilogue();
    const int64_t elem_bytes = lhs->type().bits() / 8;
    const int64_t out_elem_bytes = out->type().bits() / 8;

    const size_t rank = out_view.logical_domain.axes.size();
    const size_t m_axis = rank - 2, n_axis = rank - 1;
    const int64_t K = lhs_view.logical_domain.axes.back().size.as_int64();
    const int64_t kc = rhs_view.logical_domain.axes[1].size.as_int64();
    const int64_t N_full = out_view.logical_domain.axes.back().size.as_int64();
    const auto N_stride = out_view.strides_elements[m_axis];
    PADDLE_ENFORCE_EQ(out_view.strides_elements[n_axis].as_int64() == 1, true,
                      ::common::errors::InvalidArgument("matmul output columns must be contiguous"));
    if (has_binary) {
        PADDLE_ENFORCE_EQ(res_view->strides_elements[n_axis].as_int64(), 1,
                          ::common::errors::InvalidArgument("matmul residual columns must be contiguous"));
    }
    const auto extent = RegionSizes(tile_output.iteration_region);
    const std::string dtype = SpeDtypeName(lhs->type());

    const auto declare = [&](bool staged) {
        return DeclareMatmulMmt4dConstantSchedule(*op, K, kc, N_full, extent, elem_bytes, ctx.TcmCapacity(), staged,
                                                  lhs_view.residency == Residency::kTcmScratch,
                                                  framework::MakeTargetCapabilities(ctx.target).KernelTarget());
    };
    LoopScheduleDecision decision;
    if (ctx.external_loop_schedule) {
        decision = *ctx.external_loop_schedule;
    } else {
        std::vector<LoopScheduleProblem> candidates{ declare(false).problem };
        if (!perm_inner) {
            candidates.push_back(declare(true).problem);
        }
        decision = SolveLoopScheduleCandidates(candidates, ctx.TcmCapacity()).result.decision;
    }
    PADDLE_ENFORCE_EQ(
        decision.staged_read_operands.empty() || decision.staged_read_operands == std::vector<int64_t>{ 1 }, true,
        ::common::errors::InvalidArgument("constant MatMul may only stage operand 1"));
    const bool    stage_rhs     = !decision.staged_read_operands.empty();
    const auto    schedule_decl = declare(stage_rhs);
    const int64_t m_tile        = SolvedStep(decision, "mi", mb);
    const int64_t n_tile        = SolvedStep(decision, "ni", nb);
    PADDLE_ENFORCE_EQ(m_tile >= mb && m_tile % mb == 0 && n_tile >= nb && n_tile % nb == 0, true,
                      ::common::errors::InvalidArgument("MatMul macro steps must be positive microblock multiples"));
    const int64_t mc        = m_tile / mb;
    const auto    temp_pack = MakeTempTensor(TempName("mm_lhs_pack", op),
                                             { ir::Expr(mc), ir::Expr(kc), ir::Expr(mb), ir::Expr(kb) }, lhs->type());
    ir::Tensor    weight_tcm;
    if (stage_rhs) {
        weight_tcm = MakeTempTensor(TempName("mm_rhs_stage", op),
                                    { ir::Expr(n_tile / nb), ir::Expr(kc), ir::Expr(nb), ir::Expr(kb) }, rhs->type());
    }
    const auto mi = ScheduledAxis(schedule_decl.problem, "mi");
    const auto ni = ScheduledAxis(schedule_decl.problem, "ni");
    const auto     m_block      = MakeOutputAxisBlock(tile_output.iteration_region.axes[m_axis], ir::Expr(mi), m_tile);
    const auto     n_block      = MakeOutputAxisBlock(tile_output.iteration_region.axes[n_axis], ir::Expr(ni), n_tile);
    const ir::Expr m_start = m_block.logical_begin;
    const ir::Expr active_m = m_block.active_count;
    const ir::Expr n_start = n_block.logical_begin;
    const ir::Expr n_count = n_block.active_count;
    auto output_point = RegionBegin(tile_output.iteration_region);
    for (size_t axis = 0; axis < m_axis; ++axis) {
        output_point[axis] = MakeOutputAxisBlock(tile_output.iteration_region.axes[axis],
            ir::Expr(ScheduledAxis(schedule_decl.problem, "b" + std::to_string(axis))), 1).logical_begin;
    }
    output_point[m_axis] = m_start;
    output_point[n_axis] = n_start;
    const auto & lhs_access = RequireOperandAccess(RequireTensorOperand(invocation, 0), 0);
    const std::vector<ir::Expr> zero(lhs_access.input_axes.size(), ir::Expr(int64_t(0)));
    const auto lhs_point = framework::MapInputPoint(lhs_access, output_point, zero, zero);
    const auto lhs_offset = lhs_view.ByteOffset(lhs_point);

    // spe_pack<mb,kb>(lhs [M,K] -> [mc,kc,mb,kb]): `in_rows` is the ACTUAL M (the
    // pack kernel pads the m-axis to mb), so the [1,K] lhs is not read past its
    // end. M=1 wastes mb-1 rows in the packed tile; spe_mmt4d only reads them back
    // up to `m`.
    const ir::Expr pack_call =
        MakeSpeCall("spe_pack_v2",
                    {
                        MakeSpePackedView(ir::Expr(lhs), lhs_offset, SpePackInViewType(elem_bytes)),
                        MakeSpeArray({ ir::Mul::Make(lhs_view.strides_elements[m_axis], ir::Expr(elem_bytes)),
                                      ir::Mul::Make(lhs_view.strides_elements[n_axis], ir::Expr(elem_bytes)) }),
                        MakeSpePackedView(ir::Expr(temp_pack), ir::Expr(int64_t(0)),
                                          SpePackOutViewType(elem_bytes, mb, kb, false, false)),
                        MakeSpeArray({ ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
                        MakeSpeArray({ active_m, ir::Expr(K) }),
                        MakeSpeArray({ ir::Expr(mc), ir::Expr(kc) }),
                        MakeSpePadZero()
                    },
                    { ir::Expr(temp_pack) },
                    { { "spe.name_space", "spekernel" },
                      { "spe.dtype", dtype },
                      { "spe.mb", static_cast<int>(mb) },
                      { "spe.kb", static_cast<int>(kb) },
                      { "spe.perm_inner", 0 },
                      { "spe.perm_outer", 0 } });

    // Preserve the quantized specialization's complete mask (requant, HP or
    // dequant), and preserve HP/Add epilogues on fused MatMul+Add. Ordinary
    // float dispatch retains its universal bias+clip instance; absent
    // parameters become a null bias and an unbounded clip.
    const int epilogue = (quant.enabled || has_binary) ? static_cast<int>(op_epi) : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    // The mmt4d epilogue reads nb bias values per n-block REGARDLESS of the
    // tail clamp (only the output writes are clamped to valid_n) — that is the
    // kernel ABI, so the CALLER must hand it a bias readable to the nb block
    // ceiling. An nb-aligned N (every conv channel count in the presets) reads
    // inside the operand anyway; a misaligned one (resnet's 1000-way FC) would
    // read past the operand's allocation on the last block — stage such a bias
    // into a padded buffer once per tile and feed the epilogue from there.
    ir::Tensor    bias_operand       = bias;
    ir::Expr      bias_stage_call;
    if (bias.defined() && N_full % nb != 0) {
        const int64_t padded_n = ((N_full + nb - 1) / nb) * nb;
        bias_operand           = MakeTempTensor(TempName("mm_bias_pad", op), { ir::Expr(padded_n) },
                                                bias->type());
        // See LowerConv2dIm2colMmt4d's bias_pad: the copy spans the bias's own
        // element width, not the lhs dtype's.
        bias_stage_call =
            MakeSpeCall("spe_memcpy",
                        {
                            ir::Expr(bias_operand), ParameterPointer(invocation, 2), ir::Expr(N_full * (bias->type().bits() / 8))
        },
                        { ir::Expr(bias_operand) },
                        { { "spe.name_space", "spekernel" }, { "spe.dtype", SpeDtypeName(bias->type()) } });
    }
    const ir::Expr bias_arg = bias_operand.defined()
        ? (bias_stage_call.defined() ? ir::Expr(bias_operand) : ParameterPointer(invocation, 2))
        : ir::Expr(int64_t(0));
    const ir::Expr min_arg  = EpilogueBoundExpr(minb, (quant.dequant || has_binary) ? "float" : dtype, true);
    const ir::Expr max_arg  = EpilogueBoundExpr(maxb, (quant.dequant || has_binary) ? "float" : dtype, false);
    // Epilogue parameter pack (bias + min/max clip), sunk into IR as a
    // immutable epilogue chain. Ordinary FC bias is optional; HP preparation
    // materializes a bias even when the source FC omits it. The block stride
    // follows the prepared bias's storage width.
    const std::string epi_name = TempName("mmt4d_epi", op);
    const ir::Expr epilogue_base = MakeSpeEpilogue(
        "bias_minmax", (!quant.enabled && (epilogue & ::paddle::dialect::SpineEpilogue::kHpAddBias)) ? "_spe_fp16_" : "float",
        epi_name);
    const ir::Expr epilogue_bias = MakeSpeEpilogueUpdate(epilogue_base, "AddBias.bias", bias_arg);
    const ir::Expr epilogue_stride = MakeSpeEpilogueUpdate(
        epilogue_bias, "AddBias.bias_stride_0", ir::Expr(bias.defined() ? nb * bias->type().bytes() : int64_t(0)));
    const ir::Expr epilogue_min = MakeSpeEpilogueUpdate(epilogue_stride, "MinMaxClip.f_min_value", min_arg);
    const ir::Expr epilogue_float = MakeSpeEpilogueUpdate(epilogue_min, "MinMaxClip.f_max_value", max_arg);
    ir::Expr epilogue_init = QuantizedEpilogue(
        quant.enabled && !quant.dequant && !has_binary ? epilogue_stride : epilogue_float, quant, nb,
        ir::Expr(int64_t(0)), has_binary);
    if (has_binary && quant.enabled && !quant.dequant) {
        epilogue_init = AttachResidualEpilogue(epilogue_init, invocation);
    }

    // --- byte-unit offsets/strides, sunk from codegen (dtype + block known here) ---
    const ir::Expr rhs_offset_bytes = ir::Add::Make(
        rhs_view.ByteOffset(RegionBegin(rhs_view.logical_domain)),
        ir::Mul::Make(ir::Div::Make(n_start, ir::Expr(nb)), ir::Expr(kc * nb * kb * elem_bytes)));
    ir::Expr weight_copy;
    if (stage_rhs) {
        const auto blocks = ir::Div::Make(ir::Add::Make(n_count, ir::Expr(nb - 1)), ir::Expr(nb));
        weight_copy =
            MakeSpeCall("spe_memcpy",
                        {
                            ir::Expr(weight_tcm),
                            ir::Add::Make(ir::Expr(rhs), ir::Div::Make(rhs_offset_bytes, ir::Expr(elem_bytes))),
                            ir::Mul::Make(blocks, ir::Expr(kc * nb * kb * elem_bytes))
        },
                        { ir::Expr(weight_tcm) }, { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype } });
    }
    const ir::Expr out_offset_bytes = out_view.ByteOffset(output_point);
    const std::string out_dtype_name = SpeDtypeName(out->type());
    std::vector<ir::Expr> mmt4d_reads{
        MakeSpePackedView(ir::Expr(temp_pack), ir::Expr(int64_t(0)), SpeMmt4dLhsViewType(dtype, mb, kb)),
        MakeSpeArray({ ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
        MakeSpePackedView(ir::Expr(stage_rhs ? weight_tcm : rhs),
                          stage_rhs ? ir::Expr(int64_t(0)) : rhs_offset_bytes,
                          SpeMmt4dRhsViewType(dtype, nb, kb, perm_inner)),
        MakeSpeArray({ ir::Expr(kc * nb * kb * elem_bytes), ir::Expr(nb * kb * elem_bytes) }),
    };
    if (has_binary) {
        const auto     res_row_stride   = res_view->strides_elements[m_axis];
        const ir::Expr res_offset_bytes = res_view->ByteOffset(output_point);
        mmt4d_reads.push_back(
            MakeSpePackedView(ir::Expr(res_view->tensor), res_offset_bytes, SpeMmt4dResidualViewType(out_dtype_name)));
        mmt4d_reads.push_back(MakeSpeArray({ ir::Mul::Make(res_row_stride, ir::Expr(mb * out_elem_bytes)),
                                             ir::Mul::Make(res_row_stride, ir::Expr(out_elem_bytes)) }));
    }
    mmt4d_reads.push_back(MakeSpePackedView(ir::Expr(out), out_offset_bytes, SpeMmt4dOutViewType(out_dtype_name)));
    mmt4d_reads.push_back(MakeSpeArray({ ir::Mul::Make(N_stride, ir::Expr(mb * out_elem_bytes)),
                                         ir::Mul::Make(N_stride, ir::Expr(out_elem_bytes)) }));
    mmt4d_reads.push_back(active_m);
    mmt4d_reads.push_back(n_count);
    mmt4d_reads.push_back(ir::Expr(K));
    mmt4d_reads.push_back(m_start);
    mmt4d_reads.push_back(n_start);
    mmt4d_reads.push_back(epilogue_init);

    const std::string kernel_name = has_binary
                                        ? (quant.enabled ? "spe_mmt4d_add_quantize_v2" : "spe_mmt4d_add_v2")
                                        : (quant.enabled ? "spe_mmt4d_quantize_v2" : "spe_mmt4d_v2");
    const ir::Expr mmt4d_call =
        MakeSpeCall(kernel_name, std::move(mmt4d_reads), { ir::Expr(out) },
                    { { "spe.name_space", "spekernel" },
                      { "spe.dtype", dtype },
                      { "spe.lhs_dtype", dtype },
                      { "spe.rhs_dtype", dtype },
                      { "spe.mb", static_cast<int>(mb) },
                      { "spe.nb", static_cast<int>(nb) },
                      { "spe.kb", static_cast<int>(kb) },
                      { "spe.perm_inner", perm_inner ? 1 : 0 },
                      { "spe.out_dtype", out_dtype_name },
                      { "spe.epilogue_type", epilogue } });

    // Replay the selected residency and macro geometry; call placement and
    // scratch lifetimes remain the shared declarer's facts.
    auto calls = schedule_decl.problem.calls;
    for (auto & call : calls) {
        if (call.id == "quant_scale_stage") { call.call = quant.scale_stage; continue; }
        if (call.id == kCallEpilogueInit) {
            call.call = epilogue_init;
        } else if (call.id == kCallBiasStage) {
            call.call = bias_stage_call;
        } else if (call.id == kCallPack) {
            call.call = pack_call;
        } else if (call.id == kCallWeightCopy) {
            call.call = weight_copy;
        } else if (call.id == kCallCompute) {
            call.call = mmt4d_call;
        }
    }
    return ApplyLoopSchedule(calls, schedule_decl.problem.axes, decision);
}

// Matmul with a RUNTIME rhs (pd_op.matmul_mmt4d) — attention's QK^T and PV.
// The op, its operands and its result are pd_op.matmul's; what differs from
// LowerMatmulMmt4dConstant is that NOTHING is pre-packed, so both operands are
// packed inside the group, per worker tile:
//
//   for bi in [0, batch)                     (one batch slice of the operands)
//     spe_pack(rhs[bi] -> [nc,kc,nb,kb])      once per slice, read by every n block
//     for mi in [0, ceil(m_tile/mb))
//       spe_pack(lhs[bi, mi*mb..] -> [1,kc,mb,kb])
//       for ni in [0, ceil(n_tile/nb))
//         spe_mmt4d(packed A, packed B[ni], out[bi, mi*mb, ni*nb], K, ...)
//
// The rhs pack normally reads its [n,k] view with template blocks (nb,kb).
// When the [k,n] orientation exposes contiguous elements and has a retained
// accelerated artifact, exchange the input/block axes and both permutation
// flags instead. Both forms produce the same packed tensor consumed by the
// selected spe_mmt4d or spe_mmt4d_transb kernel.
//
// Every leading axis of the operands is a batch axis: the SPMD tile map hands
// this worker a slice of each, and the loop walks that slice.
ir::stmt::BlockRef LowerMatmulMmt4d(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto mm = invocation.op->dyn_cast<::paddle::dialect::MatmulMmt4dOp>();
    const auto & lhs_view = BoundOperand(invocation, 0);
    const auto & rhs_view = BoundOperand(invocation, 1);
    const auto & lhs = lhs_view.tensor;
    const auto & rhs = rhs_view.tensor;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto & out_view = tile_output.storage;
    const auto & out = out_view.tensor;
    const auto fold = [](const ir::Expr & expr) { return framework::SimplifyTileExpr(expr); };

    const auto * op = mm.operation();
    ir::Tensor   bias;  // undefined == absent
    if (op->operand_source(2)) {
        bias = BoundOperand(invocation, 2).tensor;
        PADDLE_ENFORCE_EQ(bias->type() == common::Float(32), true,
                          ::common::errors::InvalidArgument("runtime matmul AddBias requires FP32 bias"));
    }
    const auto quant = ResolveDenseQuantization(invocation, ResolveEpilogueBound(invocation, 3),
                                                ResolveEpilogueBound(invocation, 4));
    PADDLE_ENFORCE_EQ(quant.enabled, false,
                      ::common::errors::InvalidArgument(
                          "TileCompiler matmul_mmt4d lowering supports float precision only"));

    const int64_t mb = mm.mb();
    const int64_t nb = mm.nb();
    const int64_t kb = mm.kb();
    const int64_t elem_bytes = lhs->type().bits() / 8;
    const std::string dtype = SpeDtypeName(lhs->type());

    const auto & out_domain = out_view.logical_domain;
    const auto   rank = static_cast<int64_t>(out_domain.axes.size());
    PADDLE_ENFORCE_GE(rank, 2, ::common::errors::InvalidArgument("matmul_mmt4d needs at least two output axes"));
    // This consumer's SPMD mapping has no batch-broadcast access rule. Shared
    // specialization also serves Default, whose runtime supports broadcasting.
    PADDLE_ENFORCE_EQ(lhs_view.logical_domain.axes.size() == static_cast<size_t>(rank) &&
                      rhs_view.logical_domain.axes.size() == static_cast<size_t>(rank), true,
                      ::common::errors::InvalidArgument("TileCompiler runtime matmul requires equal operand/output rank"));
    for (int64_t axis = 0; axis + 2 < rank; ++axis) {
        const int64_t lhs_batch = fold(lhs_view.logical_domain.axes[axis].size).as_int64();
        const int64_t rhs_batch = fold(rhs_view.logical_domain.axes[axis].size).as_int64();
        const int64_t out_batch = fold(out_domain.axes[axis].size).as_int64();
        PADDLE_ENFORCE_EQ(lhs_batch == rhs_batch && lhs_batch == out_batch, true,
                          ::common::errors::InvalidArgument("TileCompiler runtime matmul does not support batch broadcasting"));
    }
    const int64_t batch_rank = rank - 2;

    // The operands are [batch..., M, K] / [batch..., K, N], the transpose flags
    // choosing which of each operand's last two axes is which.
    const int64_t lhs_m_axis = mm.transA() ? rank - 1 : rank - 2;
    const int64_t lhs_k_axis = mm.transA() ? rank - 2 : rank - 1;
    const int64_t rhs_k_axis = mm.transB() ? rank - 1 : rank - 2;
    const int64_t rhs_n_axis = mm.transB() ? rank - 2 : rank - 1;

    const int64_t K = lhs_view.logical_domain.axes[static_cast<std::size_t>(lhs_k_axis)].size.as_int64();
    const int64_t kc = (K + kb - 1) / kb;
    const int64_t N_full = out_domain.axes[static_cast<std::size_t>(rank - 1)].size.as_int64();
    const auto N_stride = out_view.strides_elements[static_cast<std::size_t>(rank - 2)];
    PADDLE_ENFORCE_EQ(out_view.strides_elements.back().as_int64() == 1, true,
                      ::common::errors::InvalidArgument("matmul output columns must be contiguous"));

    const auto extent = RegionSizes(tile_output.iteration_region);
    const auto nominal_extent = OutputScheduleCapacity(invocation, tile_output);
    const auto schedule_decl = DeclareMatmulMmt4dSchedule(mm, K, kc, N_full, extent, nominal_extent,
                                                         elem_bytes, ctx.TcmCapacity());
    const int64_t rhs_nc = schedule_decl.rhs_nc;
    const auto mi = ScheduledAxis(schedule_decl.problem, "mi");
    const auto ni = ScheduledAxis(schedule_decl.problem, "ni");
    auto output_point = RegionBegin(tile_output.iteration_region);
    for (int64_t axis = 0; axis < batch_rank; ++axis) {
        output_point[axis] = MakeOutputAxisBlock(tile_output.iteration_region.axes[axis],
            ir::Expr(ScheduledAxis(schedule_decl.problem, "b" + std::to_string(axis))), 1).logical_begin;
    }
    const auto operand_point = [&](uint32_t slot, const std::vector<ir::Expr> & point) {
        const auto & access = RequireOperandAccess(RequireTensorOperand(invocation, slot), slot);
        const std::vector<ir::Expr> zero(access.input_axes.size(), ir::Expr(int64_t(0)));
        return framework::MapInputPoint(access, point, zero, zero);
    };

    // --- rhs pack: [nc,kc,nb,kb], one call per batch slice -------------------
    ir::Tensor rhs_pack = MakeTempTensor(TempName("mm_rhs_pack", op),
                                         { ir::Expr(rhs_nc), ir::Expr(kc), ir::Expr(nb), ir::Expr(kb) },
                                         rhs->type());
    const auto rhs_point = operand_point(1, output_point);
    const auto rhs_base  = rhs_view.ByteOffset(rhs_point);
    // spe_pack indexes its [m,n] input purely by stride, so a [k,n] operand is
    // read as its [n,k] view by swapping the two stride components.
    const auto rhs_stride_n =
        fold(ir::Mul::Make(rhs_view.strides_elements[static_cast<std::size_t>(rhs_n_axis)], ir::Expr(elem_bytes)));
    const auto rhs_stride_k =
        fold(ir::Mul::Make(rhs_view.strides_elements[static_cast<std::size_t>(rhs_k_axis)], ir::Expr(elem_bytes)));
    // Either input orientation can produce the same packed RHS. Prefer the
    // equivalent [K,N] form when it exposes a contiguous inner axis and the
    // target actually retains an accelerated artifact for that form. Merely
    // forcing the [N,K] call to IME2 would ignore its non-unit K byte stride.
    const bool contiguous_n = rhs_stride_n.is_constant() && rhs_stride_n.as_int64() == elem_bytes;
    const bool noncontiguous_k = rhs_stride_k.is_constant() && rhs_stride_k.as_int64() != elem_bytes;
    const bool pack_kn = contiguous_n && noncontiguous_k &&
        backends::SelectSpePackNs(framework::MakeTargetCapabilities(ctx.target).KernelTarget(), elem_bytes,
                                  kb, nb, !mm.perm_inner(), true).arch != backends::SpeKernelArch::kScalar;
    const int64_t rhs_pack_mb         = pack_kn ? kb : nb;
    const int64_t rhs_pack_kb         = pack_kn ? nb : kb;
    const bool    rhs_pack_perm_inner = pack_kn ? !mm.perm_inner() : mm.perm_inner();
    const ir::Expr rhs_pack_call =
        MakeSpeCall("spe_pack_v2",
                    { MakeSpePackedView(ir::Expr(rhs), rhs_base, SpePackInViewType(elem_bytes)),
                      pack_kn ? MakeSpeArray({ rhs_stride_k, rhs_stride_n }) :
                                MakeSpeArray({ rhs_stride_n, rhs_stride_k }),
                      MakeSpePackedView(ir::Expr(rhs_pack), ir::Expr(int64_t(0)),
                                        SpePackOutViewType(elem_bytes, rhs_pack_mb, rhs_pack_kb, rhs_pack_perm_inner,
                                                           pack_kn)),
                      MakeSpeArray({ ir::Expr(kc * nb * kb * elem_bytes), ir::Expr(nb * kb * elem_bytes) }),
                      pack_kn ? MakeSpeArray({ ir::Expr(K), extent.back() }) :
                                MakeSpeArray({ extent.back(), ir::Expr(K) }),
                      MakeSpeArray({ ir::Expr(rhs_nc), ir::Expr(kc) }), MakeSpePadZero() },
                    { ir::Expr(rhs_pack) },
                    { { "spe.name_space", "spekernel" },
                      { "spe.dtype", dtype },
                      { "spe.mb", static_cast<int>(rhs_pack_mb) },
                      { "spe.kb", static_cast<int>(rhs_pack_kb) },
                      { "spe.perm_inner", rhs_pack_perm_inner ? 1 : 0 },
                      { "spe.perm_outer", pack_kn ? 1 : 0 } });

    // --- lhs pack: [1,kc,mb,kb], one call per (batch, m-block) ---------------
    const auto m_block = MakeOutputAxisBlock(tile_output.iteration_region.axes[rank - 2], ir::Expr(mi), mb);
    const ir::Expr m_start = m_block.logical_begin;
    const ir::Expr active_m = m_block.active_count;
    output_point[rank - 2] = m_start;
    const auto     lhs_stride_m =
        fold(ir::Mul::Make(lhs_view.strides_elements[static_cast<std::size_t>(lhs_m_axis)], ir::Expr(elem_bytes)));
    const auto lhs_stride_k =
        fold(ir::Mul::Make(lhs_view.strides_elements[static_cast<std::size_t>(lhs_k_axis)], ir::Expr(elem_bytes)));
    const auto lhs_base = lhs_view.ByteOffset(operand_point(0, output_point));
    ir::Tensor lhs_pack = MakeTempTensor(TempName("mm_lhs_pack", op),
                                         { ir::Expr(int64_t(1)), ir::Expr(kc), ir::Expr(mb), ir::Expr(kb) }, lhs->type());
    const ir::Expr lhs_pack_call =
        MakeSpeCall("spe_pack_v2",
                    { MakeSpePackedView(ir::Expr(lhs), lhs_base, SpePackInViewType(elem_bytes)),
                      MakeSpeArray({ lhs_stride_m, lhs_stride_k }),
                      MakeSpePackedView(ir::Expr(lhs_pack), ir::Expr(int64_t(0)),
                                        SpePackOutViewType(elem_bytes, mb, kb, false, false)),
                      MakeSpeArray({ ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
                      MakeSpeArray({ active_m, ir::Expr(K) }),
                      MakeSpeArray({ ir::Expr(1), ir::Expr(kc) }), MakeSpePadZero() },
                    { ir::Expr(lhs_pack) },
                    { { "spe.name_space", "spekernel" },
                      { "spe.dtype", dtype },
                      { "spe.mb", static_cast<int>(mb) },
                      { "spe.kb", static_cast<int>(kb) },
                      { "spe.perm_inner", 0 },
                      { "spe.perm_outer", 0 } });

    // --- epilogue (bias only; a float matmul has no activation bounds) ------
    ir::Tensor    bias_operand = bias;
    ir::Expr      bias_stage_call;
    if (bias.defined() && N_full % nb != 0) {
        const int64_t padded_n = ((N_full + nb - 1) / nb) * nb;
        bias_operand = MakeTempTensor(TempName("mm_bias_pad", op), { ir::Expr(padded_n) }, bias->type());
        bias_stage_call =
            MakeSpeCall("spe_memcpy",
                        { ir::Expr(bias_operand), ParameterPointer(invocation, 2),
                          ir::Expr(N_full * (bias->type().bits() / 8)) },
                        { ir::Expr(bias_operand) },
                        { { "spe.name_space", "spekernel" }, { "spe.dtype", SpeDtypeName(bias->type()) } });
    }
    const ir::Expr bias_arg = bias_operand.defined()
                                  ? (bias_stage_call.defined() ? ir::Expr(bias_operand) : ParameterPointer(invocation, 2))
                                  : ir::Expr(int64_t(0));
    constexpr int kUniversalEpilogue = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    const std::string epi_name   = TempName("mmt4d_epi", op);
    const ir::Expr    epilogue_base   = MakeSpeEpilogue("bias_minmax", "float", epi_name);
    const ir::Expr    epilogue_bias   = MakeSpeEpilogueUpdate(epilogue_base, "AddBias.bias", bias_arg);
    const ir::Expr    epilogue_stride = MakeSpeEpilogueUpdate(epilogue_bias, "AddBias.bias_stride_0", ir::Expr(nb * 4));
    const ir::Expr    epilogue_min    = MakeSpeEpilogueUpdate(
        epilogue_stride, "MinMaxClip.f_min_value", EpilogueBoundExpr(EpilogueBound{}, dtype, true));
    const ir::Expr epilogue_init =
        MakeSpeEpilogueUpdate(epilogue_min, "MinMaxClip.f_max_value", EpilogueBoundExpr(EpilogueBound{}, dtype, false));

    // --- compute: one mmt4d per (batch, m-block, n-block) -------------------
    const auto n_block   = MakeOutputAxisBlock(tile_output.iteration_region.axes[static_cast<std::size_t>(rank - 1)],
                                               ir::Expr(ni), nb);
    const ir::Expr n_start = n_block.logical_begin;
    const ir::Expr n_count = n_block.active_count;
    output_point.back() = n_start;
    const ir::Expr out_offset = out_view.ByteOffset(output_point);
    // Packed RHS starts at the tile's N origin; epilogue uses global N.
    const ir::Expr rhs_pack_offset = fold(ir::Mul::Make(ir::Expr(ni), ir::Expr(kc * nb * kb * elem_bytes)));
    const ir::Expr mmt4d_call =
        MakeSpeCall("spe_mmt4d_v2",
                    { MakeSpePackedView(ir::Expr(lhs_pack), ir::Expr(int64_t(0)), SpeMmt4dLhsViewType(dtype, mb, kb)),
                      MakeSpeArray({ ir::Expr(kc * mb * kb * elem_bytes), ir::Expr(mb * kb * elem_bytes) }),
                      MakeSpePackedView(ir::Expr(rhs_pack), rhs_pack_offset,
                                        SpeMmt4dRhsViewType(dtype, nb, kb, mm.perm_inner())),
                      MakeSpeArray({ ir::Expr(kc * nb * kb * elem_bytes), ir::Expr(nb * kb * elem_bytes) }),
                      MakeSpePackedView(ir::Expr(out), out_offset, SpeMmt4dOutViewType(dtype)),
                      MakeSpeArray({ ir::Mul::Make(N_stride, ir::Expr(mb * elem_bytes)), ir::Mul::Make(N_stride, ir::Expr(elem_bytes)) }),
                      active_m, n_count, ir::Expr(K), m_start, n_start, epilogue_init },
                    { ir::Expr(out) },
                    { { "spe.name_space", "spekernel" },
                      { "spe.dtype", dtype },
                      { "spe.lhs_dtype", dtype },
                      { "spe.rhs_dtype", dtype },
                      { "spe.out_dtype", dtype },
                      { "spe.mb", static_cast<int>(mb) },
                      { "spe.nb", static_cast<int>(nb) },
                      { "spe.kb", static_cast<int>(kb) },
                      { "spe.perm_inner", mm.perm_inner() ? 1 : 0 },
                      { "spe.epilogue_type", kUniversalEpilogue } });

    const LoopScheduleDecision decision = ctx.external_loop_schedule.has_value()
                                              ? *ctx.external_loop_schedule
                                              : SolveLoopSchedule(schedule_decl.problem, ctx.TcmCapacity());
    auto calls = schedule_decl.problem.calls;
    for (auto & call : calls) {
        if (call.id == kCallEpilogueInit) {
            call.call = epilogue_init;
        } else if (call.id == kCallBiasStage) {
            call.call = bias_stage_call;
        } else if (call.id == kCallPack) {
            call.call = lhs_pack_call;
        } else if (call.id == kCallPackRhs) {
            call.call = rhs_pack_call;
        } else if (call.id == kCallCompute) {
            call.call = mmt4d_call;
        }
    }
    return ApplyLoopSchedule(calls, schedule_decl.problem.axes, decision);
}

// Design §8.1: the window op's feature-source resolution. The input
// Storage residency is the ground truth; the stamped plan (when the
// fusion search ran) must AGREE with it — a disagreement means the search and
// the lowering see different group topologies (the producer moved across the
// group boundary between the two passes) and fails loud instead of silently
// staging a TCM-direct input or reading DDR directly.
static FeatureSource ResolveFeatureSource(const TileStorageView & input_view, const TileLoweringContext & ctx) {
    PADDLE_ENFORCE_NE(input_view.residency, Residency::kTcmPrepared,
                      ::common::errors::InvalidArgument(
                          "a kTcmPrepared tensor cannot be a window op's feature input: prepare stages whole "
                          "constant weights only, a feature input has a compute producer"));
    const FeatureSource actual =
        input_view.residency == Residency::kDdr ? FeatureSource::kDdr : FeatureSource::kTcmScratch;
    if (ctx.external_feature_plan) {
        const bool stamped_direct = ctx.external_feature_plan->source == FeatureSource::kTcmScratch;
        const bool actual_direct  = actual == FeatureSource::kTcmScratch;
        PADDLE_ENFORCE_EQ(stamped_direct, actual_direct,
                          ::common::errors::InvalidArgument(
                              "stamped feature plan says the window feature input is " +
                              std::string(stamped_direct ? "kTcmScratch" : "kDdr") +
                              " but the input tensor's residency is " +
                              std::string(actual_direct ? "kTcmScratch" : "kDdr") +
                              ": the search and the lowering disagree on the group topology"));
    }
    return actual;
}

// Depthwise conv2d: the im2col conv's axis pattern (n, oh, wi, ocb) over the
// DIRECT row-table compute (design §7.6/§8.3) —
//
//   for n   in [0, n_ext)                     (element)
//   for oh  in [0, ceil(h_ext / h_tile))      (H macro step, base block 1)
//   for wi  in [0, ceil(w_ext / m_tile))      (W macro step, base block mb)
//   for ocb in [0, ceil(c_ext / nb))          (channel block, fixed nb)
//     [group_prepare already staged the weight+bias | spe_memcpy weight block]
//     spe_conv2d_dw_nc(row table, ...)     (one MULTI-ROW call)
//
// The row table carries one pointer per LOGICAL window row — (h_tile-1)*sh +
// (kh-1)*dh + 1 entries, which EXCEEDS the kernel height once h_tile > 1; the
// kernel indexes input_rows[ohi*sh + khi*dh], so a multi-row call is the same
// ABI as the historical oh==1 one. Read and write are decoupled: the input
// window comes from the canonical input view and operand access; output
// addressing uses the output storage view independently.
ir::stmt::BlockRef LowerDwConv(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto dw = invocation.op->dyn_cast<::paddle::dialect::Conv2dDwOp>();
    const auto & input_view = BoundOperand(invocation, 0);
    const auto & input = input_view.tensor;
    const auto & weight_view = BoundOperand(invocation, 1);
    const auto & weight = weight_view.tensor;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto & out_view = tile_output.storage;
    const auto & out = out_view.tensor;

    const int64_t mb       = dw.mb();
    // Specialization owns channel blocking; lower validates the exported
    // widths and derives every weight/tile stride from the stamped value.
    const int64_t nb = dw.nb();
    PADDLE_ENFORCE_EQ(backends::IsDepthwiseChannelBlock(nb), true,
                      ::common::errors::InvalidArgument("depthwise v2 kernels require NB 16, 32, 64 or 128"));
    // Bias and clip bounds ride the trailing epilogue pointer. Specialization
    // already records the complete mask, including REQUANT for int8.
    const int64_t epilogue = dw.epilogue();

    // Epilogue clip slots min(3) / max(4), null until relu/clip is fused.
    const EpilogueBound minb = ResolveEpilogueBound(invocation, 3);
    const EpilogueBound maxb = ResolveEpilogueBound(invocation, 4);
    const auto quant = ResolveDenseQuantization(invocation, minb, maxb);
    PADDLE_ENFORCE_EQ(epilogue, static_cast<int64_t>(::mlir::speir::spekernel_ext::DepthwiseEpilogue(quant.enabled)),
                      ::common::errors::InvalidArgument("depthwise epilogue does not match its precision"));
    const auto    kernel   = dw.kernel_size();
    const auto    strides  = dw.strides();
    const auto    paddings = dw.paddings();
    const auto    dilations = dw.dilations();
    const int64_t kh       = kernel[0];
    const int64_t kw       = kernel[1];
    const int64_t sh       = strides[0];
    const int64_t sw       = strides[1];
    const int64_t pt       = paddings[0];
    const int64_t pl       = paddings[1];

    // The v2 row-table kernels read DILATED taps (row ohi*sh + khi*dh, column
    // owi*sw + kwi*dw), so a dilated geometry is executed, not rejected; the
    // row table uses the effective geometry.
    const int64_t dil_h = dilations[0];
    const int64_t dil_w = dilations[1];

    const LayoutAxes ax         = LayoutAxes::From(dw.data_format());
    const std::string dtype      = SpeDtypeName(input->type());
    const int64_t     elem_bytes = input->type().bits() / 8;
    PADDLE_ENFORCE_EQ(input_view.logical_domain.axes.size(), 4U,
                      ::common::errors::InvalidArgument("depthwise feature image extent must have rank 4"));
    const int64_t full_channels = input_view.logical_domain.axes[ax.c].size.as_int64();
    PADDLE_ENFORCE_GT(full_channels, 0,
                      ::common::errors::InvalidArgument("depthwise full feature channels must be positive"));
    PADDLE_ENFORCE_EQ(full_channels, dw.output_channels(),
                      ::common::errors::InvalidArgument(
                          "depthwise full feature channels must equal logical output channels"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes.size(), 4U,
                      ::common::errors::InvalidArgument("depthwise packed weight must have shape [NC,KH,KW,NB]"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes[0].size.as_int64(), (full_channels + nb - 1) / nb,
                      ::common::errors::InvalidArgument("depthwise packed weight NC mismatch"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes[1].size.as_int64(), kh,
                      ::common::errors::InvalidArgument("depthwise packed weight KH mismatch"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes[2].size.as_int64(), kw,
                      ::common::errors::InvalidArgument("depthwise packed weight KW mismatch"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes[3].size.as_int64(), nb,
                      ::common::errors::InvalidArgument("depthwise packed weight NB mismatch"));

    // Every axis — including the channel — follows the worker's WINDOW: a
    // spatially degenerate group (a 1x1xC head) tiles the channel axis, and a
    // full-shape extent there would re-run the whole channel range per strip
    // (redundant work whose writes also escape the tensor on the window ops).
    // The search declares under the nominal tile (same window), so this is the
    // one fact both sides share. Full-channel facts come from the feature image
    // and op metadata; physical row strides come from each allocation.
    std::vector<ir::Expr> extent(4);
    for (int a = 0; a < 4; ++a) {
        extent[a] = tile_output.iteration_region.axes[a].size;
    }

    // Pool/dw are channel-wise INDEPENDENT ops: the input and output share one
    // channel window (the group's strip under a channel-tiled grid; the common
    // full extent otherwise). Output iteration owns C; descriptor coverage
    // proves the corresponding input strip without reading neighboring tails.

    // Pure loop-schedule facts declaration (shared with the fusion search — see
    // loop_schedule_declare.h). Single source of truth for the whole-weight
    // capacity rule and the oh/wi macro-step caps. The window op's feature
    // input is DIRECT (design §7.6): the row table reads the input in place
    // (TCM scratch or DDR), no feature staging.
    //
    // The lowering-side call carries no staged-constant set, so the declarer's
    // weight_full_fits is false here — the only whole-residency form this side
    // can take is the PREPARED one (the group_prepare segment staged the set
    // once per worker). The whole branch below mirrors the conv family's
    // defensive form and stays symmetric with it (see LowerConv2dIm2colMmt4d).
    const bool weight_prepared = weight_view.residency == Residency::kTcmPrepared;
    auto schedule_decl = DeclareDwConvSchedule(dw, extent, elem_bytes, ctx.TcmCapacity(),
                                               /*staged_constant_bytes=*/0, weight_prepared,
                                               /*feature_in_tcm=*/input_view.residency == Residency::kTcmScratch);



    const auto n = ScheduledAxis(schedule_decl.direct_problem, "n");
    const auto oh = ScheduledAxis(schedule_decl.direct_problem, "oh");
    const auto wi = ScheduledAxis(schedule_decl.direct_problem, "wi");
    const auto ocb = ScheduledAxis(schedule_decl.direct_problem, "ocb");

    const std::string weight_name = TempName("dw_weight_tmp", dw.operation());

    // Feature source (design §8.1): the residency is resolved from the input
    // storage view; the stamped plan (when the search ran) must AGREE — a
    // disagreement fails loud in ResolveFeatureSource. Both kDdr and kTcmScratch
    // read DIRECTLY, so the source only guards the topology, it selects nothing.
    ResolveFeatureSource(input_view, ctx);

    LoopScheduleProblem & selected_problem = schedule_decl.direct_problem;
    // Retain the existing scratch-row macro-step eligibility.
    ConstrainScratchOutputAxis(selected_problem.axes, out_view, static_cast<std::size_t>(ax.h));
    // Decision replay (§2.1): the stamped decision was solved against the same
    // direct problem; an unstamped lowering re-solves it.
    const LoopScheduleDecision decision =
        ctx.external_loop_schedule.has_value()
            ? *ctx.external_loop_schedule
            : SolveLoopSchedule(schedule_decl.direct_problem, ctx.TcmCapacity());
    // Macro steps are read by axis NAME (see LowerConv2dIm2colMmt4d): oh folds
    // output rows into one multi-row row-table call, wi folds W blocks, and the
    // channel step is the ABI-fixed nb (the RVV fast path's SetVl(cin) <= nb).
    const int64_t h_tile = SolvedStep(decision, "oh", 1);
    const int64_t m_tile = SolvedStep(decision, "wi", mb);
    const int64_t n_tile = SolvedStep(decision, "ocb", nb);
    const auto output_block = MakeWindowOutputBlock(tile_output, ax, ir::Expr(n), ir::Expr(oh), h_tile,
                                                     ir::Expr(wi), m_tile, ir::Expr(ocb), n_tile);
    const auto window = NormalizeInvocationWindow(invocation, output_block, ax);

    // Loop-local scratch: the staged weight block [kh,kw,n_tile]. No feature
    // temp — the input is read in place (DIRECT, §7.6). A prepared weight
    // consumes the group_prepare segment's buffer (the copy already ran, once
    // per worker); only the unprepared path stages its own per-block buffer.
    // See LowerConv2dIm2colMmt4d: a prepared weight IS the whole-weight
    // residency, so the whole/per-block addressing below folds the block index
    // against it exactly as against a whole-staged buffer.
    const bool    weight_full_fits  = weight_prepared || schedule_decl.weight_full_fits;
    const int64_t weight_full_numel = schedule_decl.weight_full_numel;
    const auto weight_tcm =
        weight_prepared
            ? weight
            : MakeTempTensor(weight_name,
                             { ir::Expr(weight_full_fits ? weight_full_numel : kh * kw * n_tile) },
                             weight->type());

    const ir::Expr h_count = output_block.axes[ax.h].size;
    const ir::Expr w_count = output_block.axes[ax.w].size;
    // ocb is a block ordinal. Global C selects the full weight, bias, and tensor
    // end; output storage remains in the strip's own physical allocation.
    const ir::Expr ch_global = output_block.axes[ax.c].begin;
    // Block count clamps against the WINDOW and the TENSOR END: a strip-mined
    // channel axis shifts the global start past the core, and a window-only
    // clamp would write past the tensor (the conv family's origin-blind defect).
    const ir::Expr c_count =
        ir::Min::Make(ir::Min::Make(ir::Expr(n_tile),
                                    ir::Sub::Make(extent[ax.c], ir::Mul::Make(ir::Expr(ocb), ir::Expr(n_tile)))),
                      ir::Sub::Make(ir::Expr(dw.output_channels()), ch_global));

    // --- weight block: spe_memcpy([NC,KH,KW,NB] @ ocb -> [KH,KW,nb]) ---
    // The packed weight is a full init-time constant buffer (never tiled); each
    // NC block is a contiguous [KH,KW,NB] plane, so the ocb-block is one plain
    // memcpy of the WHOLE padded block (the channel-block index is global C /
    // nb). The kernel's weight ABI is this padded layout — taps stride by nb
    // and only the first cin lanes of each tap are read — so a tail block
    // (c_count < nb) stages verbatim too; a byte span clamped to c_count would
    // interleave the taps wrongly (the tail-block defect this pinned). A
    // PREPARED weight's copy ran in the group_prepare segment (nothing binds to
    // the absent weight-copy fact); the whole-weight form hoists out of every
    // loop (empty deps). The src offset is in ELEMENTS (typed pointer), the
    // size in bytes.
    ir::Expr memcpy_call;
    if (!weight_prepared) {
        const ir::Expr w_block       = ir::Div::Make(ch_global, ir::Expr(nb));
        const ir::Expr w_in_off_elem = weight_full_fits ?
                                       ir::Expr(int64_t(0)) :
                                       ir::Mul::Make(w_block, ir::Expr(kh * kw * nb));
        const ir::Expr w_bytes = weight_full_fits ?
                                     ir::Expr(weight_full_numel * elem_bytes) :
                                     ir::Expr(kh * kw * nb * elem_bytes);
        memcpy_call = MakeSpeCall(
            "spe_memcpy",
            { ir::Expr(weight_tcm), ParameterPointer(invocation, 1, w_in_off_elem), w_bytes },
            { ir::Expr(weight_tcm) },
            { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype } });
    }

    // --- compute: spe_conv2d_dw_nc ---
    // Output block base and strides come from storage; bias
    // base offset is the channel-element index (full constant buffer, never
    // tiled). All runtime scalars (row count / W validity / cin / oh / ow and
    // the output strides) ride as read args so symbolic tile extents are never
    // forced through as_int64.
    const ir::Expr out_base = out_view.ElemOffset(RegionBegin(output_block));
    const ir::Expr bias_off  = ch_global;
    // Physical output strides (element-unit): a zero-copy concat section carries
    // the concat output's dense stride in `buffer->strides`, so the W stride is
    // the concat's FULL channel count, not the section's logical count. The
    // kernel writes at [ohi*oh_stride + owi*ow_stride + cc] relative to out_base
    // (computed with the same explicit storage strides), so both
    // must use the physical stride or a narrower section writes off-lane.
    const ir::Expr oh_stride = out_view.strides_elements[ax.h];
    const ir::Expr ow_stride = out_view.strides_elements[ax.w];

    const ir::Expr min_arg = EpilogueBoundExpr(minb, dtype, true);
    const ir::Expr max_arg = EpilogueBoundExpr(maxb, dtype, false);
    // Epilogue parameter pack (bias + min/max clip), sunk into IR as an
    // immutable epilogue chain. dwconv offsets AddBias.bias by the
    // global channel-element index and carries no bias_stride_0.
    const std::string epi_name = TempName("dwconv_epi", dw.operation());
    // The chain splits exactly as the old init/update pair did: the init chain
    // assigns the loop-INVARIANT bias base (hoisted above every loop by its
    // empty runtime deps), and the trailing update re-assigns bias = base +
    // bias_off inside the ocb loop (its value expression carries the ocb dep).
    // A prepared bias reads the group_prepare segment's TCM buffer instead of
    // the DDR operand (a pure address switch — see LowerConv2dIm2colMmt4d).
    // The kernel reads only this block's cin bias values, so the prepared
    // buffer needs no padded layout (unlike the mmt4d family's nb-wide reads).
    const ir::Expr epilogue_base = MakeSpeEpilogue("bias_minmax", "float", epi_name);
    const ir::Expr epilogue_bias = MakeSpeEpilogueUpdate(epilogue_base, "AddBias.bias", ParameterPointer(invocation, 2));
    const ir::Expr epilogue_min = MakeSpeEpilogueUpdate(epilogue_bias, "MinMaxClip.f_min_value", min_arg);
    const ir::Expr epilogue_float = MakeSpeEpilogueUpdate(epilogue_min, "MinMaxClip.f_max_value", max_arg);
    const ir::Expr epilogue_init = QuantizedEpilogue(quant.enabled ? epilogue_bias : epilogue_float, quant, nb);
    const ir::Expr epilogue_bias_update =
        MakeSpeEpilogueUpdate(epilogue_base, "AddBias.bias", ParameterPointer(invocation, 2, bias_off));
    const ir::Expr epilogue_update = QuantizedEpilogue(epilogue_bias_update, quant, nb, bias_off);
    const ir::Expr dwconv_out_ptr = ir::Add::Make(ir::Expr(out), out_base);

    const WindowGeometry window_geometry{ kh, kw, sh, sw, dil_h, dil_w, pt, pl };
    // The compile-time table still covers h_tile rows. Entries beyond the
    // runtime active block are null; every actual kernel tap keeps its index.
    const auto row_table = InvocationWindowRows(invocation, window, window_geometry, h_tile, w_count, dtype);
    // The pad, like the bias, starts at the live block's channel origin.
    const auto padf = ResolvePadFillVector(invocation, 5, "pd_op.conv2d_dw", ch_global);
    // read: [input_rows, weight, out, input_row_count, valid_w_begin,
    // valid_w_end, iw_stride, cin, oh, ow, oh_stride, ow_stride, epilogue, pad];
    // write: [out, out_base]. The trailing epilogue carries bias/clip. The row
    // table points each LOGICAL window row at the input in place; semantic
    // validity — null rows and the W range — derives from the IMAGE placement,
    // so boundary zeros never enter the taps as data. The weight pointer is
    // per-block staging's preselected block (offset 0); a prepared/whole
    // resident buffer folds the GLOBAL channel block (ch_global/nb) against
    // the full buffer — the conv family's rhs addressing rule.
    const ir::Expr weight_arg =
        weight_full_fits
            ? ir::Add::Make(ir::Expr(weight_tcm),
                            ir::Mul::Make(ir::Div::Make(ch_global, ir::Expr(nb)), ir::Expr(kh * kw * nb)))
            : ir::Expr(weight_tcm);
    const bool use_fixed_dw = backends::SupportsSpeConv2dDwNcV2(
        backends::SpeKernelDTypeId(dtype), static_cast<int>(nb), static_cast<int>(kh), static_cast<int>(kw),
        static_cast<int>(sh), static_cast<int>(sw), static_cast<int>(dil_h), static_cast<int>(dil_w),
        static_cast<uint64_t>(epilogue));
    const ir::Expr dwconv_call =
        use_fixed_dw
            ? MakeSpeCall(
                  "spe_conv2d_dw_nc",
                  { row_table.input_rows, weight_arg, dwconv_out_ptr, row_table.input_row_count,
                    row_table.valid_w_begin, row_table.valid_w_end, row_table.iw_stride, c_count, h_count, w_count,
                    oh_stride, ow_stride, epilogue_update, PadFillArgument(padf) },
                  { ir::Expr(out), out_base },
                  { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype }, { "spe.nb", static_cast<int>(nb) },
                    { "spe.kh", static_cast<int>(kh) }, { "spe.kw", static_cast<int>(kw) },
                    { "spe.sh", static_cast<int>(sh) }, { "spe.sw", static_cast<int>(sw) },
                    { "spe.dh", static_cast<int>(dil_h) }, { "spe.dw", static_cast<int>(dil_w) },
                    { "spe.epilogue_type", static_cast<int>(epilogue) } })
            : MakeSpeCall(
                  "spe_conv2d_dw_nc_common",
                  { row_table.input_rows, weight_arg, dwconv_out_ptr, row_table.input_row_count,
                    row_table.valid_w_begin, row_table.valid_w_end, row_table.iw_stride, c_count, h_count, w_count,
                    oh_stride, ow_stride, ir::Expr(kh), ir::Expr(kw), ir::Expr(sh), ir::Expr(sw), ir::Expr(dil_h),
                    ir::Expr(dil_w), epilogue_update, PadFillArgument(padf) },
                  { ir::Expr(out), out_base },
                  { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype }, { "spe.nb", static_cast<int>(nb) },
                    { "spe.epilogue_type", static_cast<int>(epilogue) } });

    // Attach the real kernel calls to the problem's facts by id — deps / writes
    // / reads / numel / scale stay the declarer's single source of truth. The
    // direct problem carries no feature call at all.
    auto calls = selected_problem.calls;
    for (auto & call : calls) {
        if (call.id == "quant_scale_stage") { call.call = quant.scale_stage; continue; }
        if (call.id == kCallEpilogueInit) {
            call.call = epilogue_init;
        } else if (call.id == kCallWeightCopy) {
            call.call = memcpy_call;
        } else if (call.id == kCallEpilogueUpdate) {
            call.call = epilogue_update;
        } else if (call.id == kCallCompute) {
            call.call = dwconv_call;
        }
    }
    return ApplyLoopSchedule(calls, selected_problem.axes, decision);
}

ir::stmt::BlockRef LowerGdwConv(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto   gdw         = invocation.op->dyn_cast<::paddle::dialect::Conv2dGdwOp>();
    const auto & input_view  = BoundOperand(invocation, 0);
    const auto & input       = input_view.tensor;
    const auto & weight_view = BoundOperand(invocation, 1);
    const auto & weight      = weight_view.tensor;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto & out_view    = tile_output.storage;
    const auto & out         = out_view.tensor;

    const int64_t mb       = gdw.mb();
    const int64_t nb       = gdw.nb();
    const int64_t mult     = gdw.multiplier();
    const int64_t oc_block = nb * mult;
    PADDLE_ENFORCE_EQ(gdw.data_format(), std::string("NHWC"),
                      ::common::errors::InvalidArgument("grouped depthwise lowering requires NHWC"));
    PADDLE_ENFORCE_EQ(backends::IsGdwChannelBlock(static_cast<int>(nb)), true,
                      ::common::errors::InvalidArgument("grouped depthwise kernels require NB 16, 32 or 64"));
    PADDLE_ENFORCE_EQ(backends::IsGdwMultiplier(static_cast<int>(mult)), true,
                      ::common::errors::InvalidArgument("grouped depthwise kernels require multiplier 2 or 4"));
    const int64_t epilogue = gdw.epilogue();

    const EpilogueBound minb  = ResolveEpilogueBound(invocation, 3);
    const EpilogueBound maxb  = ResolveEpilogueBound(invocation, 4);
    const auto          quant = ResolveDenseQuantization(invocation, minb, maxb);
    PADDLE_ENFORCE_EQ(epilogue, static_cast<int64_t>(::mlir::speir::spekernel_ext::DepthwiseEpilogue(quant.enabled)),
                      ::common::errors::InvalidArgument("grouped depthwise epilogue does not match its precision"));

    const auto    kernel    = gdw.kernel_size();
    const auto    strides   = gdw.strides();
    const auto    paddings  = gdw.paddings();
    const auto    dilations = gdw.dilations();
    const int64_t kh        = kernel[0];
    const int64_t kw        = kernel[1];
    const int64_t sh        = strides[0];
    const int64_t sw        = strides[1];
    const int64_t pt        = paddings[0];
    const int64_t pl        = paddings[1];
    const int64_t dil_h     = dilations[0];
    const int64_t dil_w     = dilations[1];

    const LayoutAxes  ax         = LayoutAxes::From(gdw.data_format());
    const std::string dtype      = SpeDtypeName(input->type());
    const int64_t     elem_bytes = input->type().bits() / 8;
    PADDLE_ENFORCE_EQ(backends::SupportsSpeConv2dGdwNc(backends::SpeKernelDTypeId(dtype), static_cast<int>(nb),
                                                       static_cast<int>(mult), static_cast<uint64_t>(epilogue)),
                      true, ::common::errors::InvalidArgument("unavailable SPE GDW kernel instance"));
    PADDLE_ENFORCE_EQ(input_view.logical_domain.axes.size(), 4U,
                      ::common::errors::InvalidArgument("grouped depthwise feature image extent must have rank 4"));
    PADDLE_ENFORCE_EQ(input_view.strides_elements[ax.c].is_constant() &&
                          input_view.strides_elements[ax.c].as_int64() == 1 &&
                          out_view.strides_elements[ax.c].is_constant() &&
                          out_view.strides_elements[ax.c].as_int64() == 1,
                      true, ::common::errors::InvalidArgument("grouped depthwise requires unit channel stride"));

    const int64_t full_ic = input_view.logical_domain.axes[ax.c].size.as_int64();
    const int64_t full_oc = out_view.logical_domain.axes[ax.c].size.as_int64();
    PADDLE_ENFORCE_EQ(full_ic > 0 && full_ic * mult == gdw.output_channels() && full_oc == gdw.output_channels(), true,
                      ::common::errors::InvalidArgument(
                          "grouped depthwise full input/output channels mismatch multiplier"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes.size(), 5U,
                      ::common::errors::InvalidArgument("grouped depthwise packed weight must have shape [NC,KH,KW,M,NB]"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes[0].size.as_int64(), (full_ic + nb - 1) / nb,
                      ::common::errors::InvalidArgument("grouped depthwise packed weight NC mismatch"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes[1].size.as_int64(), kh,
                      ::common::errors::InvalidArgument("grouped depthwise packed weight KH mismatch"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes[2].size.as_int64(), kw,
                      ::common::errors::InvalidArgument("grouped depthwise packed weight KW mismatch"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes[3].size.as_int64(), mult,
                      ::common::errors::InvalidArgument("grouped depthwise packed weight multiplier mismatch"));
    PADDLE_ENFORCE_EQ(weight_view.logical_domain.axes[4].size.as_int64(), nb,
                      ::common::errors::InvalidArgument("grouped depthwise packed weight NB mismatch"));

    // Prove on the invocation coverage grid that every nonempty channel tile
    // starts on an oc_block boundary and spans a whole multiple of mult.
    const auto & tile_c = tile_output.iteration_region.axes[ax.c];
    const auto   aligned_c = ir::Or::Make(
        framework::RegionIsEmpty(tile_output.iteration_region),
        ir::And::Make(ir::EQ::Make(ir::Mod::Make(tile_c.begin, ir::Expr(oc_block)), ir::Expr(int64_t(0))),
                      ir::EQ::Make(ir::Mod::Make(tile_c.size, ir::Expr(mult)), ir::Expr(int64_t(0)))));
    VerifyInvocationPredicate(invocation, aligned_c);

    std::vector<ir::Expr> extent(4);
    for (int a = 0; a < 4; ++a) {
        extent[a] = tile_output.iteration_region.axes[a].size;
    }

    const bool weight_prepared = weight_view.residency == Residency::kTcmPrepared;
    auto       schedule_decl   = DeclareGdwConvSchedule(
        gdw, extent, elem_bytes, ctx.TcmCapacity(), /*staged_constant_bytes=*/0, weight_prepared,
        /*feature_in_tcm=*/input_view.residency == Residency::kTcmScratch);

    const auto n   = ScheduledAxis(schedule_decl.direct_problem, "n");
    const auto oh  = ScheduledAxis(schedule_decl.direct_problem, "oh");
    const auto wi  = ScheduledAxis(schedule_decl.direct_problem, "wi");
    const auto ocb = ScheduledAxis(schedule_decl.direct_problem, "ocb");

    const std::string weight_name = TempName("gdw_weight_tmp", gdw.operation());

    ResolveFeatureSource(input_view, ctx);

    LoopScheduleProblem & selected_problem = schedule_decl.direct_problem;
    ConstrainScratchOutputAxis(selected_problem.axes, out_view, static_cast<std::size_t>(ax.h));
    const LoopScheduleDecision decision =
        ctx.external_loop_schedule.has_value() ? *ctx.external_loop_schedule
                                               : SolveLoopSchedule(schedule_decl.direct_problem, ctx.TcmCapacity());

    const int64_t h_tile = SolvedStep(decision, "oh", 1);
    const int64_t m_tile = SolvedStep(decision, "wi", mb);
    const int64_t n_tile = SolvedStep(decision, "ocb", oc_block);
    PADDLE_ENFORCE_EQ(n_tile, oc_block,
                      ::common::errors::InvalidArgument("grouped depthwise ocb step must equal nb * multiplier"));

    const auto output_block = MakeWindowOutputBlock(tile_output, ax, ir::Expr(n), ir::Expr(oh), h_tile, ir::Expr(wi),
                                                    m_tile, ir::Expr(ocb), n_tile);
    const ir::Expr oc_global = output_block.axes[ax.c].begin;
    const ir::Expr w_block   = ir::Div::Make(oc_global, ir::Expr(oc_block));
    const ir::Expr ic_global = ir::Div::Make(oc_global, ir::Expr(mult));
    const auto     window    = NormalizeInvocationWindow(invocation, output_block, ax, ic_global);

    const bool    weight_full_fits  = weight_prepared || schedule_decl.weight_full_fits;
    const int64_t weight_full_numel = schedule_decl.weight_full_numel;
    const auto    weight_tcm =
        weight_prepared
            ? weight
            : MakeTempTensor(weight_name, { ir::Expr(weight_full_fits ? weight_full_numel : kh * kw * oc_block) },
                             weight->type());

    const ir::Expr h_count = output_block.axes[ax.h].size;
    const ir::Expr w_count = output_block.axes[ax.w].size;
    const ir::Expr oc_count =
        ir::Min::Make(ir::Min::Make(ir::Expr(oc_block),
                                    ir::Sub::Make(extent[ax.c], ir::Mul::Make(ir::Expr(ocb), ir::Expr(oc_block)))),
                      ir::Sub::Make(ir::Expr(gdw.output_channels()), oc_global));
    const ir::Expr cin_count = ir::Div::Make(oc_count, ir::Expr(mult));

    ir::Expr memcpy_call;
    if (!weight_prepared) {
        const ir::Expr w_in_off_elem =
            weight_full_fits ? ir::Expr(int64_t(0)) : ir::Mul::Make(w_block, ir::Expr(kh * kw * oc_block));
        const ir::Expr w_bytes = weight_full_fits ? ir::Expr(weight_full_numel * elem_bytes)
                                                  : ir::Expr(kh * kw * oc_block * elem_bytes);
        memcpy_call = MakeSpeCall(
            "spe_memcpy",
            { ir::Expr(weight_tcm), ParameterPointer(invocation, 1, w_in_off_elem), w_bytes },
            { ir::Expr(weight_tcm) }, { { "spe.name_space", "spekernel" }, { "spe.dtype", dtype } });
    }

    const ir::Expr out_base  = out_view.ElemOffset(RegionBegin(output_block));
    const ir::Expr oh_stride = out_view.strides_elements[ax.h];
    const ir::Expr ow_stride = out_view.strides_elements[ax.w];

    const ir::Expr    min_arg  = EpilogueBoundExpr(minb, dtype, true);
    const ir::Expr    max_arg  = EpilogueBoundExpr(maxb, dtype, false);
    const std::string epi_name = TempName("gdwconv_epi", gdw.operation());

    const ir::Expr epilogue_base  = MakeSpeEpilogue("bias_minmax", "float", epi_name);
    const ir::Expr epilogue_bias  = MakeSpeEpilogueUpdate(epilogue_base, "AddBias.bias", ParameterPointer(invocation, 2));
    const ir::Expr epilogue_min   = MakeSpeEpilogueUpdate(epilogue_bias, "MinMaxClip.f_min_value", min_arg);
    const ir::Expr epilogue_float = MakeSpeEpilogueUpdate(epilogue_min, "MinMaxClip.f_max_value", max_arg);
    const ir::Expr epilogue_init  = QuantizedEpilogue(quant.enabled ? epilogue_bias : epilogue_float, quant, oc_block);
    const ir::Expr epilogue_bias_update =
        MakeSpeEpilogueUpdate(epilogue_base, "AddBias.bias", ParameterPointer(invocation, 2, oc_global));
    const ir::Expr epilogue_update = QuantizedEpilogue(epilogue_bias_update, quant, oc_block, oc_global);
    const ir::Expr gdw_out_ptr     = ir::Add::Make(ir::Expr(out), out_base);

    const WindowGeometry window_geometry{ kh, kw, sh, sw, dil_h, dil_w, pt, pl };
    const auto row_table = InvocationWindowRows(invocation, window, window_geometry, h_tile, w_count, dtype);
    const auto padf      = ResolvePadFillVector(invocation, 5, "pd_op.conv2d_gdw", ic_global);

    const ir::Expr weight_arg =
        weight_full_fits
            ? ir::Add::Make(ir::Expr(weight_tcm), ir::Mul::Make(w_block, ir::Expr(kh * kw * oc_block)))
            : ir::Expr(weight_tcm);

    const ir::Expr gdw_call = MakeSpeCall(
        "spe_conv2d_gdw_nc",
        { row_table.input_rows, weight_arg, gdw_out_ptr, row_table.input_row_count, row_table.valid_w_begin,
          row_table.valid_w_end, row_table.iw_stride, cin_count, h_count, w_count, oh_stride, ow_stride,
          ir::Expr(kh), ir::Expr(kw), ir::Expr(sh), ir::Expr(sw), ir::Expr(dil_h), ir::Expr(dil_w),
          epilogue_update, PadFillArgument(padf) },
        { ir::Expr(out), out_base },
        { { "spe.name_space", "spekernel_ext" },
          { "spe.dtype", dtype },
          { "spe.nb", static_cast<int>(nb) },
          { "spe.mult", static_cast<int>(mult) },
          { "spe.epilogue_type", static_cast<int>(epilogue) } });

    auto calls = selected_problem.calls;
    for (auto & call : calls) {
        if (call.id == "quant_scale_stage") {
            call.call = quant.scale_stage;
            continue;
        }
        if (call.id == kCallEpilogueInit) {
            call.call = epilogue_init;
        } else if (call.id == kCallWeightCopy) {
            call.call = memcpy_call;
        } else if (call.id == kCallEpilogueUpdate) {
            call.call = epilogue_update;
        } else if (call.id == kCallCompute) {
            call.call = gdw_call;
        }
    }
    return ApplyLoopSchedule(calls, selected_problem.axes, decision);
}

// Shared lowering for window avg/max pooling: run the window kernel DIRECTLY
// over the input (no feature staging). Same (n, h, wi, ci) tile structure and
// decoupled read/write contract as dwconv.
static ir::stmt::BlockRef LowerWindowPool(bool                            is_avg,
                                          int64_t                         mb,
                                          int64_t                         nb,
                                          const std::vector<int64_t> &     kernel_size,
                                          const std::vector<int64_t> &     strides,
                                          const std::vector<int64_t> &     paddings,
                                          const std::vector<int64_t> &     dilations,
                                          int64_t                         count_include_pad,
                                          const OpTileInvocation & invocation,
                                          const TileLoweringContext &      ctx,
                                          const ::pir::Operation *         source_op,
                                          const std::string &              data_format) {
    const bool quantized = source_op->attribute("precision").dyn_cast<::pir::StrAttribute>().AsString() == "int8";
    const auto & input_view = BoundOperand(invocation, 0);
    const auto & input = input_view.tensor;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto & out_view = tile_output.storage;
    const auto & out = out_view.tensor;
    const int64_t kh   = kernel_size[0];
    const int64_t kw   = kernel_size[1];
    const int64_t sh   = strides[0];
    const int64_t sw   = strides[1];
    const int64_t pt   = paddings[0];
    const int64_t pl   = paddings[1];

    // The v2 row-table kernels read dilated taps (see LowerDwConv). Shared
    // classification preserves dilation; the backend admits exported geometries.
    const int64_t dil_h = dilations[0];
    const int64_t dil_w = dilations[1];

    const LayoutAxes ax   = LayoutAxes::From(data_format);
    const std::string dtype = SpeDtypeName(input->type());

    // Every axis — including the channel — follows the worker's WINDOW: a
    // spatially degenerate group (a 1x1xC head) tiles the channel axis, and a
    // full-shape extent there would re-run the whole channel range per strip
    // (redundant work whose writes also escape the tensor on the window ops).
    // The search declares under the nominal tile (same window), so this is the
    // one fact both sides share. Full-channel facts (tensor end, row stride,
    // bias padding) read the logical domain explicitly where needed.
    std::vector<ir::Expr> extent(4);
    for (int a = 0; a < 4; ++a) {
        extent[a] = tile_output.iteration_region.axes[a].size;
    }

    // Pool/dw are channel-wise INDEPENDENT ops: the input and output share one
    // channel window (the group's strip under a channel-tiled grid; the common
    // full extent otherwise). Output iteration owns C; descriptor coverage
    // proves the corresponding input strip independently of logical tensor size.

    const int64_t elem_bytes = input->type().bits() / 8;

    // Pure loop-schedule facts declaration (shared with the fusion search — see
    // loop_schedule_declare.h). Single source of truth for the macro-step facts.
    // The window op's feature input is DIRECT (design §7.6): the row table reads
    // the input in place (TCM scratch or DDR), no feature staging.
    auto schedule_decl =
        DeclareWindowPoolSchedule(mb, nb, kernel_size, strides, paddings, dilations, data_format, extent, elem_bytes,
                                  ctx.TcmCapacity());



    const auto n = ScheduledAxis(schedule_decl.direct_problem, "n");
    const auto h = ScheduledAxis(schedule_decl.direct_problem, "h");
    const auto wi = ScheduledAxis(schedule_decl.direct_problem, "wi");
    const auto ci = ScheduledAxis(schedule_decl.direct_problem, "ci");

    // Haloed producer: when a downstream receptive-field consumer (a 3x3 conv /
    // dwconv fused into this group) needs rows beyond this pool's core tile, the
    // halo propagation marks THIS op's output as halo'd scratch, and the H write
    // loop must compute those extra rows too -- otherwise the halo slots of the
    // scratch are never written and the consumer gathers uninitialised TCM.
    // Same rule and same `For(var, min, extent)` upper-bound convention as
    // LowerConv2dIm2colMmt4d: start at -halo_before, run to core + halo_after.

    // Feature source (design §8.1): the residency is resolved from the input
    // storage view; the stamped plan (when the search ran) must AGREE — a
    // disagreement fails loud in ResolveFeatureSource. Both kDdr and kTcmScratch
    // read DIRECTLY, so the source only guards the topology, it selects nothing.
    ResolveFeatureSource(input_view, ctx);

    LoopScheduleProblem & selected_problem = schedule_decl.direct_problem;
    ConstrainScratchOutputAxis(selected_problem.axes, out_view, static_cast<std::size_t>(ax.h));
    // Decision replay (§2.1): the stamped decision was solved against the same
    // direct problem; an unstamped lowering re-solves it.
    const LoopScheduleDecision decision =
        ctx.external_loop_schedule.has_value()
            ? *ctx.external_loop_schedule
            : SolveLoopSchedule(schedule_decl.direct_problem, ctx.TcmCapacity());
    const int64_t n_tile = SolvedStep(decision, "ci", nb);
    const int64_t h_tile = SolvedStep(decision, "h", 1);
    const int64_t w_tile = SolvedStep(decision, "wi", mb);
    const auto output_block = MakeWindowOutputBlock(tile_output, ax, ir::Expr(n), ir::Expr(h), h_tile,
                                                     ir::Expr(wi), w_tile, ir::Expr(ci), n_tile);
    const auto window = NormalizeInvocationWindow(invocation, output_block, ax);
    const ir::Expr h_count = output_block.axes[ax.h].size;
    const ir::Expr w_count = output_block.axes[ax.w].size;
    // Channel-element index of the ci-block START (core-relative): ci is a
    // block ordinal. A degenerate group may strip-mine the channel axis, so the
    // PHYSICAL start (strip origin + local) clamps the block count against the
    // tensor end — the conv family's origin-blind rule, applied here too.
    const ir::Expr c_count = output_block.axes[ax.c].size;

    const ir::Expr out_base = out_view.ElemOffset(RegionBegin(output_block));
    // Physical output strides (element-unit): a zero-copy concat section carries
    // the concat output's dense stride in `buffer->strides`; the W stride must be
    // the concat's FULL channel count (see LowerDwConv) or the window kernel
    // writes each output column off-lane.
    const ir::Expr oh_stride = out_view.strides_elements[ax.h];
    const ir::Expr ow_stride = out_view.strides_elements[ax.w];
    // A plain window pool has no activation. In particular, AveragePool must
    // preserve negative values; MINMAXCLIP is a separate kernel instantiation
    // that implements ReLU and cannot stand in for an absent epilogue.
    namespace ext = ::mlir::speir::spekernel_ext;
    const int epilogue = is_avg ? ext::AveragePoolEpilogue(ext::EpilogueKind::kNone).value() : EPILOGUE_TYPE_NONE;
    const WindowGeometry window_geometry{ kh, kw, sh, sw, dil_h, dil_w, pt, pl };
    const auto row_table = InvocationWindowRows(invocation, window, window_geometry, h_tile, w_count, dtype);
    // read: [input_rows, out, input_row_count, valid_w_begin, valid_w_end,
    // iw_stride, cin, oh, ow, oh_stride, ow_stride, count_include_pad(avg
    // only)]; write: [out, out_base]. Semantic validity — null rows and the W
    // range — derives from the IMAGE placement, so an avg divisor and a max
    // accumulator never see boundary zeros as data.
    const ir::Expr pool_out_ptr = ir::Add::Make(ir::Expr(out), out_base);
    std::vector<ir::Expr> pool_reads = { row_table.input_rows, pool_out_ptr, row_table.input_row_count,
                                         row_table.valid_w_begin,   row_table.valid_w_end, row_table.iw_stride,
                                         c_count,                   h_count,  w_count,
                                         oh_stride,                 ow_stride };
    if (is_avg) {
        pool_reads.push_back(ir::Expr(count_include_pad));
    }
    if (is_avg && quantized) {
        for (size_t i = 2; i < 6; ++i) {
            auto value = ScalarLoad(invocation, i);
            pool_reads.push_back(i % 2 == 0 ? value : ir::Cast::Make(common::I32(), value));
        }
    }
    const std::string pool_kernel = is_avg ? (quantized ? "spe_pool2d_avg_quantize_nc" : "spe_pool2d_avg_nc") :
                                              "spe_pool2d_max_nc";
    const ir::Expr    pool_call   = MakeSpeCall(
        pool_kernel,
        pool_reads,
        { ir::Expr(out), out_base },
        { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype }, { "spe.nb", static_cast<int>(nb) }, { "spe.kh", static_cast<int>(kh) },
          { "spe.kw", static_cast<int>(kw) }, { "spe.sh", static_cast<int>(sh) }, { "spe.sw", static_cast<int>(sw) },
          { "spe.dh", static_cast<int>(dil_h) }, { "spe.dw", static_cast<int>(dil_w) },
          { "spe.epilogue_type", epilogue } });

    // Attach the real kernel call to the problem's fact by id — deps / writes /
    // reads / numel / scale stay the declarer's single source of truth. The
    // direct problem carries no feature call at all.
    auto calls = selected_problem.calls;
    for (auto & call : calls) {
        if (call.id == kCallCompute) {
            call.call = pool_call;

        }
    }
    return ApplyLoopSchedule(calls, selected_problem.axes, decision);
}

// pd_op.pool2d_avg (window average pooling).
ir::stmt::BlockRef LowerPool2dAvg(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto op = invocation.op->dyn_cast<::paddle::dialect::Pool2DAvgOp>();
    PADDLE_ENFORCE_EQ(op.ceil_mode(), 0,
                      ::common::errors::Unimplemented("TileCompiler window pooling requires floor mode"));
    PADDLE_ENFORCE_EQ(op.dilations() == std::vector<int64_t>({1, 1}) ||
                     (op.kernel_size() == std::vector<int64_t>({3, 3}) &&
                      op.strides() == std::vector<int64_t>({1, 1}) &&
                      op.dilations() == std::vector<int64_t>({2, 2})), true,
                      ::common::errors::Unimplemented("TileCompiler average pooling has no kernel for this dilation"));
    // Consume the pad slot. Row-table validity excludes out-of-image taps;
    // quantized average accounts for their real zero through its parameters.
    (void) ResolvePadFillVector(invocation, 1, "pd_op.pool2d_avg");
    return LowerWindowPool(/*is_avg=*/true, op.mb(), op.nb(), op.kernel_size(), op.strides(), op.paddings(),
                           op.dilations(), op.count_include_pad(), invocation, ctx, op.operation(),
                           op.data_format());
}

// pd_op.pool2d_max (window max pooling).
ir::stmt::BlockRef LowerPool2dMax(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto op = invocation.op->dyn_cast<::paddle::dialect::Pool2DMaxOp>();
    PADDLE_ENFORCE_EQ(op.ceil_mode(), 0,
                      ::common::errors::Unimplemented("TileCompiler window pooling requires floor mode"));
    // Max pooling excludes invalid taps through row-table validity.
    (void) ResolvePadFillVector(invocation, 1, "pd_op.pool2d_max");
    return LowerWindowPool(/*is_avg=*/false, op.mb(), op.nb(), op.kernel_size(), op.strides(), op.paddings(),
                           op.dilations(), /*count_include_pad=*/0, invocation, ctx, op.operation(),
                           op.data_format());
}

namespace {

enum class ReductionAxis { kRows, kTrailing };

struct ReductionOperand {
    ir::Tensor tensor;
    ir::Expr offset_bytes;
};

// Both global pooling and SE reduce an affine spatial plane into a contiguous
// channel vector. The SE result can be FP16 even when its source is INT8.
ir::Expr MakePoolReduction(bool average, ReductionAxis axis,
                           const ReductionOperand & input, const ReductionOperand & output,
                           const ir::Expr & row_pitch_elements, const ir::Expr & spatial,
                           const ir::Expr & channels, const std::vector<ir::Expr> & encoding) {
    const bool rows = axis == ReductionAxis::kRows;
    const auto input_type = input.tensor->type();
    const auto output_type = output.tensor->type();
    const ir::Expr in_bytes(int64_t(input_type.bytes())), out_bytes(int64_t(output_type.bytes()));
    const auto pitch = input_type.bytes() == 1 ? row_pitch_elements : ir::Mul::Make(row_pitch_elements, in_bytes);
    std::vector<ir::Expr> reads{
        ir::Expr(input.tensor), input.offset_bytes, MakeSpeArray({ pitch, in_bytes }),
        ir::Expr(output.tensor), output.offset_bytes, MakeSpeArray({ out_bytes, out_bytes }),
        channels, spatial };
    const char * kernel   = rows ? "spe_reduce_nc" : "spe_reduce_cn";
    const char * semantic = average ? "pd_op.mean" : "pd_op.max";
    if (!encoding.empty()) {
        PADDLE_ENFORCE_EQ(average && input_type.is_int(8) && encoding.size() == 4, true,
            ::common::errors::InvalidArgument("quantized average requires INT8 input and four encoding scalars"));
        kernel = rows ? "spe_reduce_quantize_nc" : "spe_reduce_quantize_cn";
        reads.insert(reads.end(), encoding.begin(), encoding.end());
    }
    return MakeSpeCall(kernel, std::move(reads), { ir::Expr(output.tensor), output.offset_bytes },
        { { "spe.name_space", "spekernel_ext" }, { "spe.semantic", semantic },
          { "spe.dtype", SpeDtypeName(input_type) }, { "spe.out_dtype", SpeDtypeName(output_type) } });
}

}  // namespace

// Shared lowering for global avg/max pooling: reduce the whole spatial plane per
// channel, tiling the channel axis by `nb`. The reduce axes (H/W) are read off
// the isolation view; the spatial reduce extent is the product of those axes'
// input extents. NHWC reduces rows (NC), NCHW the trailing axis (CN).
static ir::stmt::BlockRef LowerGlobalPool(bool is_avg, int64_t nb,
                                          const std::string & data_format,
                                          const OpTileInvocation & invocation,
                                          const TileLoweringContext & ctx, bool quantized = false) {
    (void)ctx;
    const auto & in_view = BoundOperand(invocation, 0);
    const auto & in = in_view.tensor;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto & out_view = tile_output.storage;
    const auto & out = out_view.tensor;
    const auto & access = RequireOperandAccess(RequireTensorOperand(invocation, 0), 0);
    const auto ax = LayoutAxes::From(data_format);
    const bool nhwc = data_format != "NCHW";
    PADDLE_ENFORCE_EQ(in->type() == out->type(), true,
        ::common::errors::InvalidArgument("global pooling requires matching input and output storage types"));
    PADDLE_ENFORCE_EQ(access.input_axes.size() == 4 &&
        access.input_axes[ax.h].kind == framework::AxisAccessKind::kFull &&
        access.input_axes[ax.w].kind == framework::AxisAccessKind::kFull, true,
        ::common::errors::InvalidArgument("global pooling requires full spatial access"));
    PADDLE_ENFORCE_EQ(ContiguousAxisPair(in_view, in_view.logical_domain, ax.h, ax.w), true,
        ::common::errors::InvalidArgument("global pooling requires a contiguous spatial plane"));
    const auto spatial = framework::SimplifyTileExpr(ir::Mul::Make(
        in_view.logical_domain.axes[ax.h].size, in_view.logical_domain.axes[ax.w].size));
    ir::Var n("n"), ci("ci");
    const auto block = MakeWindowOutputBlock(tile_output, ax, ir::Expr(n), ir::Expr(int64_t(0)), 1,
        ir::Expr(int64_t(0)), 1, ir::Expr(ci), nb);
    const auto output_point = RegionBegin(block);
    const std::vector<ir::Expr> zero(4, ir::Expr(int64_t(0)));
    const auto input_point = framework::MapInputPoint(access, output_point, zero, zero);
    const auto in_offset = in_view.ByteOffset(input_point);
    const auto out_offset = out_view.ByteOffset(output_point);
    // Trailing-axis `_cn` reduces contiguous spatial values per channel (NCHW);
    // non-trailing-axis `_nc` reduces strided spatial rows per channel (NHWC).
    PADDLE_ENFORCE_EQ(in_view.strides_elements[nhwc ? ax.c : ax.w].as_int64(), 1,
        ::common::errors::InvalidArgument("global pooling kernel requires contiguous inner values"));
    PADDLE_ENFORCE_EQ(out_view.strides_elements[ax.c].as_int64(), 1,
        ::common::errors::InvalidArgument("global pooling output channels must be contiguous"));
    std::vector<ir::Expr> encoding;
    if (quantized && is_avg) {
        for (uint32_t slot = 1; slot < 5; ++slot) {
            const auto value = ScalarLoad(invocation, slot);
            encoding.push_back(slot % 2 == 1 ? value : ir::Cast::Make(common::I32(), value));
        }
    }
    const auto call = MakePoolReduction(is_avg, nhwc ? ReductionAxis::kRows : ReductionAxis::kTrailing,
        { in, in_offset }, { out, out_offset }, in_view.strides_elements[nhwc ? ax.w : ax.c],
        spatial, block.axes[ax.c].size, encoding);
    auto body = ir::stmt::BlockRef({ ir::stmt::Evaluate(call) });
    body = ir::stmt::BlockRef({ ir::stmt::For(ci, ir::Expr(int64_t(0)),
        CeilDivExpr(tile_output.iteration_region.axes[ax.c].size, nb), ir::ForType::Serial, ir::DeviceAPI::Host, body) });
    return ir::stmt::BlockRef({ ir::stmt::For(n, ir::Expr(int64_t(0)),
        tile_output.iteration_region.axes[ax.n].size, ir::ForType::Serial, ir::DeviceAPI::Host, body) });
}

// pd_op.poolnd_global_avg.
ir::stmt::BlockRef LowerPoolNdGlobalAvg(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto op = invocation.op->dyn_cast<::paddle::dialect::PoolNdGlobalAvgOp>();
    return LowerGlobalPool(/*is_avg=*/true, op.nb(), op.data_format(), invocation, ctx, op.precision() == "int8");
}

// pd_op.poolnd_global_max.
ir::stmt::BlockRef LowerPoolNdGlobalMax(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto op = invocation.op->dyn_cast<::paddle::dialect::PoolNdGlobalMaxOp>();
    return LowerGlobalPool(/*is_avg=*/false, op.nb(), op.data_format(), invocation, ctx, op.precision() == "int8");
}

// LayerNorm owns each complete logical suffix. Physical suffix axes must
// collapse to one NC channel step; independent prefix pitches remain explicit.
ir::stmt::BlockRef LowerLayerNormalization(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto * op = invocation.op;
    std::vector<::pir::Type> types;
    for (auto value : op->operands_source()) types.push_back(value ? value.type() : ::pir::Type{});
    const auto shape = paddle::dialect::ValidateLayerNorm(types, op->attributes(), true);
    const auto rank = static_cast<int64_t>(shape.size());
    const auto axis = paddle::dialect::LayerNormAxis(op->attributes(), rank);
    const auto channels = paddle::dialect::LayerNormSuffixElements(shape, axis);
    const auto precision = op->attribute("precision").dyn_cast<::pir::StrAttribute>();
    const bool quantized = precision && precision.AsString() == "int8";
    const auto e = [](int64_t value) { return ir::Expr(value); };
    const auto fold = [](const ir::Expr & expr) { return framework::SimplifyTileExpr(expr); };
    const auto & input = BoundOperand(invocation, 0);
    const auto & output = RequireOutput(invocation, 0);
    const auto & out = output.storage;
    PADDLE_ENFORCE_EQ(out.tensor->type() == input.tensor->type() &&
                      out.logical_domain.axes.size() == shape.size(), true,
                      ::common::errors::InvalidArgument("layer_norm input/output rank and dtype must match"));
    const auto & access = RequireOperandAccess(RequireTensorOperand(invocation, 0), 0);
    const auto channel_step = [&](const TileStorageView & view, int64_t first) {
        std::vector<int64_t> dims, strides;
        for (size_t i = 0; i < view.logical_domain.axes.size(); ++i) {
            dims.push_back(view.logical_domain.axes[i].size.as_int64());
            strides.push_back(view.strides_elements[i].as_int64());
        }
        const auto step = paddle::dialect::LayerNormSuffixStep(dims, strides, first);
        PADDLE_ENFORCE_EQ(step.has_value(), true,
                          ::common::errors::InvalidArgument("layer_norm suffix storage cannot collapse into NC channels"));
        return fold(ir::Mul::Make(e(*step), e(view.tensor->type().bytes())));
    };
    const auto input_step = channel_step(input, axis), output_step = channel_step(out, axis);
    const auto rows_region = framework::IntersectRegions(output.iteration_region, output.defined_region);
    auto proof_region = rows_region;
    for (int64_t i = axis; i < rank; ++i) {
        proof_region.axes[i] = out.logical_domain.axes[i];
        proof_region.axes[i].size = fold(ir::Select::Make(framework::RegionIsEmpty(rows_region),
                                                          e(0), out.logical_domain.axes[i].size));
    }
    NormalizedPointwiseSpan coverage;
    coverage.required_guard = PointwiseRectangleGuard(output, input, access, proof_region);
    VerifyPointwiseAccess(invocation, 0, 0, proof_region, coverage);
    const auto parameter = [&](uint32_t slot) {
        if (slot == 2 && !op->operand_source(slot)) return std::make_pair(MakeSpePadNull(), e(0));
        const auto & view = BoundOperand(invocation, slot);
        PADDLE_ENFORCE_EQ(channel_step(view, 0).as_int64(), view.tensor->type().bytes(),
                          ::common::errors::InvalidArgument("layer_norm affine must be contiguous"));
        VerifyWholeOperand(invocation, slot, slot, view.logical_domain);
        return std::make_pair(ir::Expr(view.tensor), view.ByteOffset(RegionBegin(view.logical_domain)));
    };
    const auto gamma = parameter(1), beta = parameter(2);
    const int64_t row_axis = axis - 1;
    auto point = RegionBegin(rows_region);
    std::vector<std::pair<int64_t, ir::Var>> loops;
    for (int64_t i = 0; i < row_axis; ++i) {
        ir::Var ordinal(TempName("layernorm_row_" + std::to_string(i), op), common::Int(64));
        point[i] = MakeOutputAxisBlock(rows_region.axes[i], ir::Expr(ordinal), 1).logical_begin;
        loops.emplace_back(i, ordinal);
    }
    const std::vector<ir::Expr> zero(rank, e(0));
    const auto input_point = framework::MapInputPoint(access, point, zero, zero);
    const auto input_offset = input.ByteOffset(input_point), output_offset = out.ByteOffset(point);
    const auto row_stride = [&](const TileStorageView & view, const ir::Expr & step) {
        return row_axis < 0 ? fold(ir::Mul::Make(e(channels), step)) :
               fold(ir::Mul::Make(view.strides_elements[row_axis], e(view.tensor->type().bytes())));
    };
    std::vector<ir::Expr> args{
        ir::Expr(input.tensor), input_offset, row_stride(input, input_step), input_step,
        gamma.first, gamma.second, beta.first, beta.second,
        ir::Expr(out.tensor), output_offset, row_stride(out, output_step), output_step,
        row_axis < 0 ? e(1) : rows_region.axes[row_axis].size, e(channels),
        ir::Expr(paddle::dialect::LayerNormEpsilon(op->attributes()))};
    ir::Expr workspace = MakeSpePadNull();
    if (quantized) {
        for (uint32_t slot = 3; slot < 7; ++slot) {
            const auto & view = BoundOperand(invocation, slot);
            VerifyWholeOperand(invocation, slot, slot, view.logical_domain);
            auto value = ScalarLoad(invocation, slot);
            args.push_back(slot % 2 ? value : ir::Cast::Make(common::I32(), value));
        }
        const int64_t elements = mlir::speir::spekernel_ext::LayernormQuantizeWorkspaceElements(channels);
        workspace = ir::Expr(MakeTempTensor(TempName("layernorm_buf", op), {e(elements)}, common::F16()));
    }
    args.push_back(workspace);
    const auto call = MakeSpeCall(quantized ? "spe_layernorm_quantize_nc" : "spe_layernorm_nc", args,
        {ir::Expr(out.tensor), output_offset},
        {{"spe.name_space", "spekernel_ext"}, {"spe.dtype", SpeDtypeName(input.tensor->type())}});
    ir::stmt::BlockRef body({ir::stmt::Evaluate(call)});
    for (auto it = loops.rbegin(); it != loops.rend(); ++it) {
        body = ir::stmt::BlockRef({ir::stmt::For(it->second, e(0), rows_region.axes[it->first].size,
            ir::ForType::Serial, ir::DeviceAPI::Host, body)});
    }
    return GuardNonemptyOutput(rows_region, body);
}

// Softmax and LogSoftmax partition independent distributions, never their reduction.
// Batch only one independent physical axis per call; the other axes remain
// loops so sliced rectangles and input/output row pitches stay independent.
ir::stmt::BlockRef LowerSoftmax(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void)ctx;
    const auto * op = invocation.op;
    const auto e = [](int64_t value) { return ir::Expr(value); };
    const auto fold = [](const ir::Expr & value) { return framework::SimplifyTileExpr(value); };
    const auto & input = BoundOperand(invocation, 0);
    const auto & output = RequireOutput(invocation, 0);
    const auto & out = output.storage;
    const auto & access = RequireOperandAccess(RequireTensorOperand(invocation, 0), 0);
    const int64_t rank = input.logical_domain.axes.size();
    PADDLE_ENFORCE_GT(rank, 0, ::common::errors::InvalidArgument("softmax requires a ranked input"));
    PADDLE_ENFORCE_EQ(out.logical_domain.axes.size(), static_cast<size_t>(rank),
                      ::common::errors::InvalidArgument("softmax input/output ranks must match"));
    int64_t axis = -1;
    if (op->HasAttribute("axis")) {
        const auto attr = op->attribute("axis");
        if (const auto value = attr.dyn_cast<::pir::Int64Attribute>()) axis = value.data();
        else if (const auto value = attr.dyn_cast<::pir::Int32Attribute>()) axis = value.data();
        else PADDLE_THROW(::common::errors::InvalidArgument("softmax axis must be an integer"));
    }
    if (axis < 0) axis += rank;
    PADDLE_ENFORCE_EQ(axis >= 0 && axis < rank, true,
                      ::common::errors::InvalidArgument("softmax axis is out of range"));
    const auto rows_region = framework::IntersectRegions(output.iteration_region, output.defined_region);
    auto proof_region = rows_region;
    proof_region.axes[axis] = out.logical_domain.axes[axis];
    // Expanding the reduction axis must not turn an empty live tile into a call.
    proof_region.axes[axis].size = fold(ir::Select::Make(framework::RegionIsEmpty(rows_region),
                                                        e(0), out.logical_domain.axes[axis].size));
    NormalizedPointwiseSpan coverage;
    coverage.required_guard = PointwiseRectangleGuard(output, input, access, proof_region);
    VerifyPointwiseAccess(invocation, 0, 0, proof_region, coverage);

    // Both layouts reduce N. Batch C independent columns for NC or rows for CN.
    const bool nc = axis != rank - 1;
    const int64_t batch_axis = nc ? rank - 1 : rank - 2;
    for (const auto * view : { &input, &out }) {
        PADDLE_ENFORCE_EQ(view->logical_domain.axes.back().size.as_int64() == 1 ||
                              view->strides_elements.back().as_int64() == 1, true,
                          ::common::errors::InvalidArgument("softmax requires contiguous inner values"));
    }
    const auto n = input.logical_domain.axes[axis].size;
    auto point = RegionBegin(rows_region);
    std::vector<std::pair<int64_t, ir::Var>> loops;
    for (int64_t i = 0; i < rank; ++i) {
        if (i == axis || i == batch_axis) continue;
        ir::Var ordinal(TempName("softmax_outer_" + std::to_string(i), op), common::Int(64));
        point[i] = MakeOutputAxisBlock(rows_region.axes[i], ir::Expr(ordinal), 1).logical_begin;
        loops.emplace_back(i, ordinal);
    }
    ir::Expr c = batch_axis < 0 ? e(1) : rows_region.axes[batch_axis].size;
    int64_t column_tile = 1;
    ir::Var column(TempName("softmax_column", op), common::Int(64));
    if (nc) {
        column_tile = op->attribute("column_tile").dyn_cast<::pir::Int64Attribute>().data();
        PADDLE_ENFORCE_GT(column_tile, 0,
                          ::common::errors::InvalidArgument("softmax column tile must be positive"));
        column_tile = std::min(column_tile, out.logical_domain.axes[batch_axis].size.as_int64());
        const auto start = fold(ir::Mul::Make(ir::Expr(column), e(column_tile)));
        point[batch_axis] = fold(ir::Add::Make(point[batch_axis], start));
        c = fold(ir::Min::Make(e(column_tile), ir::Sub::Make(c, start)));
    }
    const std::vector<ir::Expr> zero(rank, e(0));
    const auto input_point = framework::MapInputPoint(access, point, zero, zero);
    const auto input_offset = input.ByteOffset(input_point), output_offset = out.ByteOffset(point);
    const auto strides = [&](const TileStorageView & view) {
        const auto bytes = e(view.tensor->type().bytes());
        const auto row_elements = nc ? view.strides_elements[axis]
                                     : (batch_axis < 0 ? n : view.strides_elements[batch_axis]);
        return MakeSpeArray({ fold(ir::Mul::Make(row_elements, bytes)), bytes });
    };
    const int64_t workspace_elements = mlir::speir::spekernel_ext::SoftmaxWorkspaceElements(
        nc, column_tile, n.as_int64());
    PADDLE_ENFORCE_LE(workspace_elements, std::numeric_limits<int64_t>::max() / sizeof(float),
                      ::common::errors::InvalidArgument("softmax workspace byte size overflows"));
    const ir::Expr workspace = ir::Expr(MakeTempTensor(TempName("softmax_buf", op),
        { e(workspace_elements) }, common::F32()));
    const bool logarithmic = op->name() == "pd_op.log_softmax";
    const auto call = MakeSpeCall(logarithmic ? (nc ? "spe_log_softmax_nc" : "spe_log_softmax_cn")
                                             : (nc ? "spe_softmax_nc" : "spe_softmax_cn"),
        { ir::Expr(input.tensor), input_offset, strides(input), ir::Expr(out.tensor), output_offset,
          strides(out), c, n, workspace }, { ir::Expr(out.tensor), output_offset },
        { { "spe.name_space", "spekernel_ext" },
          { "spe.dtype", SpeDtypeName(out.tensor->type()) } });
    ir::stmt::BlockRef body({ ir::stmt::Evaluate(call) });
    if (nc) {
        body = ir::stmt::BlockRef({ ir::stmt::For(column, e(0),
            CeilDivExpr(rows_region.axes[batch_axis].size, column_tile), ir::ForType::Serial, ir::DeviceAPI::Host, body) });
    }
    for (auto it = loops.rbegin(); it != loops.rend(); ++it) {
        body = ir::stmt::BlockRef({ ir::stmt::For(it->second, e(0), rows_region.axes[it->first].size,
            ir::ForType::Serial, ir::DeviceAPI::Host, body) });
    }
    return GuardNonemptyOutput(rows_region, body);
}

// Squeeze-and-excitation module: GAP over the full spatial plane once per batch,
// then two 1x1 FCs (spe_mv_v2) separated by a Swish, a Sigmoid, and a per-pixel
// broadcast multiply. The scale vector is computed per batch into scratch; only
// the final mul iterates the (tiled) spatial plane.
//
//   worker_prepare, for b in owned batches:
//     spekernel_ext::spe_reduce_nc<..., ReduceMean>(x[b], -> scale[C]) # GAP
//     spe_mv_v2(scale, W0, B0, -> hidden[c0])          # FC1
//     spe_unary(swish, hidden -> hidden)
//     spe_mv_v2(hidden, W1, B1, -> scale[c1])          # FC2
//     spe_unary(sigmoid, scale -> scale)
//     persist scale in attention[b - worker_batch_begin]
//   tile_inner, for b, h, w in tile:
//     spe_binary(mul, attention row, x[b,h,w], -> y[b,h,w])
//
// The input `x` must be a group boundary tensor (full [N,H,W,C] shape): the GAP
// reads the WHOLE spatial plane regardless of the output tile, while the mul
// reads only the descriptor-mapped tile window. Both FC weights stream
// straight from their constant buffer (DDR): an mv reads every weight element
// exactly once per batch, so a TCM staging copy adds traffic without any reuse
// to amortize it — and the [c0*C] region it would need is larger than the whole
// shared buffer on wide SE heads. The biases B0/B1 are read the same way.
ir::stmt::BlockRef LowerSEModule(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto op = invocation.op->dyn_cast<::paddle::dialect::SEModuleOp>();
    const auto precision = op->attribute("precision").dyn_cast<::pir::StrAttribute>();
    const bool quantized = precision && precision.AsString() == "int8";
    const auto & x_view = BoundOperand(invocation, 0);
    const auto & x = x_view.tensor;
    const auto & w0_view = BoundOperand(invocation, 1);
    const auto & b0_view = BoundOperand(invocation, 2);
    const auto & b0 = b0_view.tensor;
    const auto & w1_view = BoundOperand(invocation, 3);
    const auto & b1_view = BoundOperand(invocation, 4);
    const auto & b1 = b1_view.tensor;
    const auto & tile_output = RequireOutput(invocation, 0);
    const auto & out_view = tile_output.storage;
    const auto & out = out_view.tensor;
    PADDLE_ENFORCE_EQ(ctx.worker_prepare != nullptr && ctx.worker_batches.has_value(), true,
                      ::common::errors::InvalidArgument("SE attention requires worker-entry operands and batch coverage"));
    const auto & batches = *ctx.worker_batches;

    PADDLE_ENFORCE_EQ(op.data_format() == "NHWC", true,
                      ::common::errors::InvalidArgument("se_module expects NHWC"));
    const int64_t c0 = op.c0();
    const int64_t c1 = op.c1();

    const auto compute_type = quantized ? common::F16() : out->type();
    const std::string dtype      = SpeDtypeName(compute_type);
    const int64_t     elem_bytes = out->type().bits() / 8;
    const auto parameter_value = [&](size_t slot, bool scale) {
        auto value = ScalarLoad(invocation, slot);
        return scale ? value : ir::Cast::Make(common::Int(32), value);
    };

    // Full geometry read off the (boundary) input's own shape — the GAP must see
    // the whole spatial plane, never the tile. NHWC: n=0, h=1, w=2, c=3.
    const int64_t H       = x_view.logical_domain.axes[1].size.as_int64();
    const int64_t W       = x_view.logical_domain.axes[2].size.as_int64();
    const int64_t C       = x_view.logical_domain.axes[3].size.as_int64();
    const int64_t spatial = H * W;
    // The excite FC must restore the original channel count (SE scale is
    // per-channel and multiplies x channel-wise).
    PADDLE_ENFORCE_EQ(c1, C,
                      ::common::errors::InvalidArgument("se_module excite output c1 must equal input channel C"));

    std::vector<ir::Expr> extent(4);
    for (int a = 0; a < 4; ++a) {
        extent[a] = tile_output.iteration_region.axes[a].size;
    }

    // Preparation workspace is reused across batches and dies before tile
    // compute. Attention remains live through the entire inner tile loop.
    const auto temp_vec = MakeTempTensor(TempName("se_scale", op.operation()), { ir::Expr(C) }, compute_type);
    const auto temp_h = MakeTempTensor(TempName("se_hidden", op.operation()), { ir::Expr(c0) }, compute_type);
    const auto attention = MakeTempTensor(TempName("se_attention", op.operation()),
                                          { ir::Expr(batches.max_extent), ir::Expr(C) }, out->type());
    const ir::Tensor bias0 = b0;
    const ir::Tensor bias1 = b1;
    PADDLE_ENFORCE_EQ(bias0->type() == compute_type && bias1->type() == compute_type, true,
                      ::common::errors::InvalidArgument("SE MV biases must be prepared in the compute dtype"));

    // Full parameter geometry is independent of prepared allocation capacity.
    const auto mv_layout = [&](const TileStorageView & weight, int64_t m, int64_t k)
        -> std::tuple<int64_t, int64_t, bool> {
        const auto & axes = weight.logical_domain.axes;
        if (axes.size() == 5) {
            // Conv2dMmt4dPackWeightOp retains its group axis even for an SE FC.
            const bool perm_inner = axes[3].size.as_int64() == 8;
            const int64_t nb = perm_inner ? axes[4].size.as_int64() : axes[3].size.as_int64();
            const int64_t kb = perm_inner ? axes[3].size.as_int64() : axes[4].size.as_int64();
            PADDLE_ENFORCE_EQ(kb == 8 &&
                ((compute_type == common::F32() && nb == 16 && perm_inner) ||
                 (compute_type == common::F16() && nb == 32)), true,
                ::common::errors::InvalidArgument("SE packed FC requires FP32 16x8 perm_inner or FP16 32x8"));
            PADDLE_ENFORCE_EQ(axes[0].size.as_int64() == 1 &&
                axes[1].size.as_int64() == (m + nb - 1) / nb &&
                axes[2].size.as_int64() == (k + kb - 1) / kb, true,
                ::common::errors::InvalidArgument("SE packed FC weight must match group, M/K blocks and [nb,kb] or [kb,nb]"));
            return { nb, kb, perm_inner };
        }
        PADDLE_ENFORCE_EQ(axes.size() == 4 && axes[0].size.as_int64() == m &&
            axes[1].size.as_int64() == k && axes[2].size.as_int64() == 1 && axes[3].size.as_int64() == 1, true,
            ::common::errors::InvalidArgument("SE plain FC weight must be [m,k,1,1]"));
        return { 1, 1, false };
    };
    const auto [mv_nb, mv_kb, mv_perm_inner] = mv_layout(w0_view, c0, C);
    PADDLE_ENFORCE_EQ(mv_layout(w1_view, c1, c0) == std::make_tuple(mv_nb, mv_kb, mv_perm_inner), true,
        ::common::errors::InvalidArgument("se_module FC weights must share one layout"));
    PADDLE_ENFORCE_EQ(x_view.residency, Residency::kDdr,
        ::common::errors::InvalidArgument("SE GAP requires a full boundary feature"));
    PADDLE_ENFORCE_EQ(ContiguousAxisPair(x_view, x_view.logical_domain, 1, 2) &&
        x_view.strides_elements[3].as_int64() == 1 && out_view.strides_elements[3].as_int64() == 1, true,
        ::common::errors::InvalidArgument("SE requires contiguous spatial rows and channel vectors"));
    const auto & gap_access = RequireOperandAccess(RequireTensorOperand(invocation, 0), 0);
    const auto & gate_access = RequireOperandAccess(RequireTensorOperand(invocation, 0), op->num_operands());
    for (const auto & axis : gap_access.input_axes) {
        PADDLE_ENFORCE_EQ(axis.kind, framework::AxisAccessKind::kFull,
            ::common::errors::InvalidArgument("SE preparation requires full-domain GAP access"));
    }
    // The binder separately proves the worker's complete batch range readable
    // for preparation. Gate iteration remains the output's semantic region.
    const auto gate_region = framework::IntersectRegions(tile_output.iteration_region, out_view.logical_domain);
    extent = RegionSizes(gate_region);
    ir::Var prepare_batch("se_batch");
    framework::TensorRegion attention_domain{ { x_view.logical_domain.axes[0],
        { ir::Expr(int64_t(0)), ir::Expr(C) } } };
    framework::TensorRegion attention_available{ {
        { batches.begin, ir::Sub::Make(batches.end, batches.begin) },
        { ir::Expr(int64_t(0)), ir::Expr(C) } } };
    const auto attention_view = BindTileStorageView(attention, Residency::kTcmPrepared,
        attention_domain, { batches.begin, ir::Expr(int64_t(0)) }, attention_available);
    framework::OperandAccess attention_access;
    attention_access.input_axes = {
        { framework::AxisAccessKind::kMapped, 0, 1, 0, 1, 1 },
        { framework::AxisAccessKind::kMapped, 3, 1, 0, 1, 1 } };
    auto gate_output = tile_output;
    gate_output.iteration_region = gate_region;
    const auto gate = MakePointwise2DLoopNest(gate_output,
        { { &attention_view, &attention_access }, { &x_view, &gate_access } }, "se_gate_axis_");
    auto gate_span = NormalizePointwiseSpan(x_view, gate_access, gate.loop.output_block, gate.column_begin);
    gate_span.required_guard = gate.output.required_guard;
    VerifyPointwiseAccess(invocation, 0, op->num_operands(), gate.covered_block, gate_span);

    const ir::Expr attention_row = ir::Mul::Make(ir::Sub::Make(ir::Expr(prepare_batch), batches.begin), ir::Expr(C));
    const ir::Expr excite_vector = quantized ? ir::Expr(temp_vec) :
        ir::Add::Make(ir::Expr(attention), attention_row);

    // GAP is prepared once for each worker-owned logical batch, independently
    // of tile iteration. Its entire spatial plane was proved readable above.
    const auto in_offset = x_view.ByteOffset({ ir::Expr(prepare_batch), ir::Expr(int64_t(0)),
        ir::Expr(int64_t(0)), ir::Expr(int64_t(0)) });
    std::vector<ir::Expr> gap_encoding;
    if (quantized) {
        gap_encoding = { parameter_value(5, true), parameter_value(6, false), ir::Expr(1.0f), ir::Expr(int32_t(0)) };
    }
    const auto gap_call = MakePoolReduction(/*average=*/true, ReductionAxis::kRows,
        { x, in_offset }, { temp_vec, ir::Expr(int64_t(0)) }, x_view.strides_elements[2],
        ir::Expr(spatial), ir::Expr(C), gap_encoding);

    // FC1: scale[C] @ W0 -> hidden[c0]. The weight streams from its constant
    // buffer in either layout (nb/kb carry the blocking facts).
    const ir::Expr mv1 = MakeSpeCall(
                       "spe_mv_v2",
                       { MakeSpePackedView(ir::Expr(temp_vec), ir::Expr(int64_t(0)),SpeMmt4dLhsViewType(dtype,1,1)),
                         MakeSpePackedView(ParameterPointer(invocation, 1),ir::Expr(int64_t(0)),SpeMmt4dRhsViewType(dtype,mv_nb,mv_kb,mv_perm_inner)), ParameterPointer(invocation, 2), ir::Expr(temp_h), ir::Expr(C), ir::Expr(c0),
                         ir::Expr(int64_t(0)) },
                       { ir::Expr(temp_h) },
                       { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype }, { "spe.epilogue_type", static_cast<int>(EPILOGUE_TYPE_NONE) },
                         { "spe.nb", static_cast<int>(mv_nb) }, { "spe.kb", static_cast<int>(mv_kb) },
                         { "spe.perm_inner", static_cast<int>(mv_perm_inner) } });
    // Both activations retain the FC compute dtype and in-place vector storage.
    const ir::Expr compute_stride = ir::Expr(int64_t(compute_type.bytes()));
    const auto activate = [&](const ir::Expr & vector, int64_t channels, const std::string & kind) {
        return MakeSpeCall("spe_unary_2d",
            { vector, ir::Expr(int64_t(0)), ir::Mul::Make(compute_stride, ir::Expr(channels)),
              vector, ir::Expr(int64_t(0)), ir::Mul::Make(compute_stride, ir::Expr(channels)),
              ir::Expr(int64_t(1)), ir::Expr(channels),
              kind == "swish" ? MakeSpeUnaryConfig("swish", {}, 0) : ir::Expr(int64_t(0)) },
            { vector, ir::Expr(int64_t(0)) },
            { { "spe.name_space", std::string("spekernel_ext") }, { "spe.dtype", dtype },
              { "spe.out_dtype", dtype }, { "spe.semantic", "pd_op." + kind } });
    };
    const ir::Expr activation0 = activate(ir::Expr(temp_h), c0, op.activation0());

    // Floating FC2 writes its persistent attention row directly. QDQ reuses
    // the fp16 vector before quantizing it into the persistent int8 row.
    const ir::Expr mv2 = MakeSpeCall(
                       "spe_mv_v2",
                       { MakeSpePackedView(ir::Expr(temp_h), ir::Expr(int64_t(0)),SpeMmt4dLhsViewType(dtype,1,1)),
                         MakeSpePackedView(ParameterPointer(invocation, 3),ir::Expr(int64_t(0)),SpeMmt4dRhsViewType(dtype,mv_nb,mv_kb,mv_perm_inner)), ParameterPointer(invocation, 4), excite_vector, ir::Expr(c0), ir::Expr(c1),
                         ir::Expr(int64_t(0)) },
                       { excite_vector },
                       { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype }, { "spe.epilogue_type", static_cast<int>(EPILOGUE_TYPE_NONE) },
                         { "spe.nb", static_cast<int>(mv_nb) }, { "spe.kb", static_cast<int>(mv_kb) },
                         { "spe.perm_inner", static_cast<int>(mv_perm_inner) } });
    const ir::Expr activation1 = activate(excite_vector, c1, op.activation1());

    // Shared normalization folds affine spatial rows and proves the complete
    // feature/attention/output rectangle, keeping the batch encoding outside.
    const auto bytes = ir::Expr(elem_bytes);
    const auto byte_offset = [&](const NormalizedPointwise2D & view) {
        return framework::SimplifyTileExpr(ir::Mul::Make(view.element_offset, bytes));
    };
    const auto byte_pitch = [&](const NormalizedPointwise2D & view) {
        return framework::SimplifyTileExpr(ir::Mul::Make(view.row_stride_elements, bytes));
    };
    const auto out_off = byte_offset(gate.output);
    std::vector<ir::Expr> gate_reads{
        ir::Expr(attention), byte_offset(gate.inputs[0]), byte_pitch(gate.inputs[0]),
        ir::Expr(x), byte_offset(gate.inputs[1]), byte_pitch(gate.inputs[1]),
        ir::Expr(out), out_off, byte_pitch(gate.output),
        gate.inputs[0].rows, gate.inputs[0].cols, gate.inputs[1].rows, gate.inputs[1].cols };
    if (quantized) {
        const std::vector<ir::Expr> encodings{ parameter_value(7, true), parameter_value(8, false),
            parameter_value(5, true), parameter_value(6, false), parameter_value(9, true), parameter_value(10, false) };
        gate_reads.insert(gate_reads.end(), encodings.begin(), encodings.end());
    }
    const auto gate_dtype = SpeDtypeName(out->type());
    const auto mul_call = MakeSpeCall(quantized ? "spe_binary_2d_quantize" : "spe_binary_2d", gate_reads,
        { ir::Expr(out), out_off },
        { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", gate_dtype },
          { "spe.lhs_dtype", gate_dtype }, { "spe.rhs_dtype", gate_dtype }, { "spe.out_dtype", gate_dtype },
          { "spe.semantic", std::string("pd_op.multiply") } });

    std::vector<ir::stmt::StmtRef> batch_stmts;
    batch_stmts.reserve(6);
    batch_stmts.emplace_back(ir::stmt::Evaluate(gap_call));
    batch_stmts.emplace_back(ir::stmt::Evaluate(mv1));
    batch_stmts.emplace_back(ir::stmt::Evaluate(activation0));
    batch_stmts.emplace_back(ir::stmt::Evaluate(mv2));
    batch_stmts.emplace_back(ir::stmt::Evaluate(activation1));
    if (quantized) {
        batch_stmts.emplace_back(ir::stmt::Evaluate(MakeSpeCall("spe_quantize_2d",
            { ir::Expr(temp_vec), ir::Expr(int64_t(0)), ir::Expr(C * compute_type.bytes()),
              ir::Expr(attention), attention_row, ir::Expr(C), ir::Expr(int64_t(1)), ir::Expr(C),
              parameter_value(7, true), parameter_value(8, false) },
            { ir::Expr(attention), attention_row },
            { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", dtype }, { "spe.out_dtype", std::string("int8_t") } })));
    }
    ctx.worker_prepare->push_back(ir::stmt::For(prepare_batch, batches.begin, batches.end,
        ir::ForType::Serial, ir::DeviceAPI::Host, ir::stmt::BlockRef(std::move(batch_stmts))));
    return WrapPointwiseLoopNest(gate.loop, ir::stmt::BlockRef({ ir::stmt::Evaluate(mul_call) }));
}

ir::stmt::BlockRef LowerResize2d(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void)ctx;
    const auto * op = invocation.op;
    const auto & input = BoundOperand(invocation, 0);
    const auto & output = RequireOutput(invocation, 0);
    const auto & out = output.storage;
    const auto & access = RequireOperandAccess(RequireTensorOperand(invocation, 0), 0);
    PADDLE_ENFORCE_EQ(input.residency, Residency::kDdr,
        ::common::errors::InvalidArgument("Resize requires a full-image boundary input"));
    const auto text = [&](const char * key) { return op->attribute(key).dyn_cast<::pir::StrAttribute>().AsString(); };
    const auto mode = text("mode"), coord = text("coordinate_transformation_mode"), nearest = text("nearest_mode");
    PADDLE_ENFORCE_EQ(text("data_format") == "NHWC" && input.logical_domain.axes.size() == 4 &&
        out.logical_domain.axes.size() == 4 && (mode == "linear" || mode == "nearest") &&
        (coord == "asymmetric" || coord == "half_pixel") &&
        (mode != "nearest" || nearest == "floor" || nearest == "round_prefer_floor"), true,
        ::common::errors::InvalidArgument("unsupported NHWC Resize mode"));
    PADDLE_ENFORCE_EQ(access.input_axes[1].kind == framework::AxisAccessKind::kFull &&
        access.input_axes[2].kind == framework::AxisAccessKind::kFull &&
        input.strides_elements[3].as_int64() == 1 && out.strides_elements[3].as_int64() == 1, true,
        ::common::errors::InvalidArgument("Resize requires full spatial input and contiguous channels"));
    constexpr int64_t nb = 32;
    ir::Var n("resize_n"), h("resize_h"), c("resize_c");
    const auto region = framework::IntersectRegions(output.iteration_region, out.logical_domain);
    const auto n_block = MakeOutputAxisBlock(region.axes[0], ir::Expr(n), 1);
    const auto h_block = MakeOutputAxisBlock(region.axes[1], ir::Expr(h), 1);
    const auto c_block = MakeOutputAxisBlock(region.axes[3], ir::Expr(c), nb);
    const std::vector<ir::Expr> output_point{
        n_block.logical_begin, h_block.logical_begin, region.axes[2].begin, c_block.logical_begin };
    const std::vector<ir::Expr> zero(4, ir::Expr(int64_t(0)));
    const auto input_point = framework::MapInputPoint(access, output_point, zero, zero);
    const auto input_offset = input.ElemOffset(input_point);
    const auto output_offset = out.ElemOffset(output_point);
    const auto strides = [](const TileStorageView & view) {
        return MakeSpeArray({ view.strides_elements[1], view.strides_elements[2] });
    };
    const auto input_hw = MakeSpeArray({ input.logical_domain.axes[1].size, input.logical_domain.axes[2].size });
    const auto call = MakeSpeCall(mode == "linear" ? "spe_resize2d_linear_nc" : "spe_resize2d_nearest_nc",
        { ir::Add::Make(ir::Expr(input.tensor), input_offset), ir::Add::Make(ir::Expr(out.tensor), output_offset),
          c_block.active_count, input_hw,
          MakeSpeArray({ out.logical_domain.axes[1].size, out.logical_domain.axes[2].size }), input_hw,
          MakeSpeArray({ ir::Expr(int64_t(0)), ir::Expr(int64_t(0)) }),
          MakeSpeArray({ h_block.logical_begin, region.axes[2].begin }),
          MakeSpeArray({ h_block.active_count, region.axes[2].size }), strides(input), strides(out) },
        { ir::Expr(out.tensor), output_offset },
        { { "spe.name_space", "spekernel_ext" }, { "spe.dtype", SpeDtypeName(input.tensor->type()) }, { "spe.nb", int(nb) },
          { "spe.coordinate_mode", coord == "half_pixel" ? 1 : 0 }, { "spe.nearest_mode", nearest == "floor" ? 0 : 1 } });
    auto body = ir::stmt::BlockRef({ ir::stmt::Evaluate(call) });
    body = ir::stmt::BlockRef({ ir::stmt::For(c, ir::Expr(int64_t(0)), CeilDivExpr(region.axes[3].size, nb),
        ir::ForType::Serial, ir::DeviceAPI::Host, body) });
    body = ir::stmt::BlockRef({ ir::stmt::For(h, ir::Expr(int64_t(0)), region.axes[1].size,
        ir::ForType::Serial, ir::DeviceAPI::Host, body) });
    return GuardNonemptyOutput(region, ir::stmt::BlockRef({ ir::stmt::For(n, ir::Expr(int64_t(0)), region.axes[0].size,
        ir::ForType::Serial, ir::DeviceAPI::Host, body) }));
}

}  // namespace cinn::hlir::spe
