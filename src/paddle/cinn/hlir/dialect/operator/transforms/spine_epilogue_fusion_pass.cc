// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_epilogue_fusion_pass.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_dense_quantization.h"
#include "paddle/fluid_meta/pir/transforms/general/clip_utils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "spe_kernel_data_types.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/pass/pass_registry.h"
#include "paddle/pir/include/pattern_rewrite/pattern_applicator.h"
#include "paddle/pir/include/pattern_rewrite/pattern_match.h"
#include "paddle/pir/include/pattern_rewrite/pattern_rewrite_driver.h"

namespace cinn::dialect::ir {
namespace {

using ::paddle::dialect::ClipOp;
using ::paddle::dialect::ReluOp;
using ::paddle::dialect::SpineEpilogue;
using ::pir::static_tensor::Private;
using ::common::pointwise_quantization::ClipBounds;

// Both producer families share the min/max ABI. A residual Add has separate
// pre/post-Add domains, so trailing activations fold only into pre-Add ops.
struct EpilogueSlots {
    static constexpr uint32_t kMinimum = 3;
    static constexpr uint32_t kMaximum = 4;
    bool relu;
    bool clip;

    static std::optional<EpilogueSlots> Lookup(::pir::Operation * op) {
        using namespace ::paddle::dialect;
        if (!op || op->num_results() != 1 || op->num_operands() <= kMaximum) return std::nullopt;
        if (op->isa<Conv2dDirectOp>() || op->isa<Conv2dIm2colMmt4dOp>() || op->isa<MatmulMmt4dConstantOp>())
            return EpilogueSlots{true, true};
        if (op->isa<Conv1dIm2colMmt4dOp>() || op->isa<Conv3dIm2colMmt4dOp>() ||
            op->isa<Conv2dExpandIm2colMmt4dOp>() || op->isa<Conv1dDirectOp>() || op->isa<Conv2dDwOp>() ||
            op->isa<Conv2dGdwOp>())
            return EpilogueSlots{false, true};
        return std::nullopt;
    }
};

// The epilogue consumes a one-element FP32 buffer prepared by module_init.
::pir::Value MaterializeScalar(::pir::Builder & builder, float value) {
    return ::paddle::dialect::BuildAssignValue(builder, value, { 1 }, ::pir::Float32Type::get(builder.ir_context()));
}

bool IsInt8(::pir::Operation * op) {
    const auto precision = op->attribute("precision").dyn_cast<::pir::StrAttribute>();
    return precision && precision.AsString() == "int8";
}

struct EpilogueMatch {
    ::pir::Operation * producer;
    ::pir::Operation * activation;
    ::pir::Operation * dq{nullptr};
    ::pir::Operation * q{nullptr};
    ClipBounds bounds{};
    ::pir::Value minimum{};
    ::pir::Value maximum{};
};

class FoldEpilogue {
  public:
    FoldEpilogue(std::vector<::pir::Value> * outputs, const ::pir::TensorDataContext * constants)
        : outputs_(outputs), constants_(constants) {}

    bool Match(ReluOp relu, ::pir::PatternRewriter & rewriter) const {
        EpilogueMatch match{relu->operand_source(0).defining_op(), relu.operation()};
        match.bounds.minimum = 0.f;
        return Rebuild(match, rewriter);
    }

    bool Match(ClipOp clip, ::pir::PatternRewriter & rewriter) const {
        if (clip->HasAttribute("quantize_dtype")) return false;
        const auto input = clip->operand_source(0);
        EpilogueMatch match{input.defining_op(), clip.operation()};
        if (::pir::IsNamed(match.producer, "pd_op.dequantize_linear")) {
            match.dq = match.producer;
            if (match.dq->num_operands() != 3 || !Private(input, outputs_) ||
                !Private(clip->result(0), outputs_)) return false;
            match.producer = match.dq->operand_source(0).defining_op();
            match.q = clip->result(0).first_use().owner();
            if (!::pir::IsNamed(match.q, "pd_op.quantize_linear") || match.q->HasAttribute("quantize_dtype") ||
                match.q->num_operands() != 3 || match.q->operand_source(0) != clip->result(0)) return false;
        }
        // Native algorithm epilogues require prepared constant bounds (and
        // ordered finite/infinite endpoints); leave runtime-bounded Clip alone.
        if (!::pir::ReadConstantClipBounds(clip.operation(), constants_, &match.bounds)) return false;
        return Rebuild(match, rewriter);
    }

  private:
    bool Rebuild(EpilogueMatch & match, ::pir::PatternRewriter & rewriter) const {
        auto * producer = match.producer;
        auto * activation = match.activation;
        const bool relu = activation->isa<ReluOp>();
        const auto slots = EpilogueSlots::Lookup(producer);
        if (!slots || !(relu ? slots->relu : slots->clip) || !Private(producer->result(0), outputs_)) return false;
        auto * terminal = match.q ? match.q : activation;
        if (terminal->result(0).type() != producer->result(0).type()) return false;
        const auto epilogue = ::pir::IntAttr(producer, "epilogue");
        const bool dequant = (producer->isa<::paddle::dialect::Conv2dIm2colMmt4dOp>() ||
                              producer->isa<::paddle::dialect::MatmulMmt4dConstantOp>()) &&
                             (epilogue & (SpineEpilogue::kDequant | SpineEpilogue::kHpDequant));
        // DEQUANT has real bounds, with HP narrowing before clipping. An
        // inexact HP endpoint stays on the standalone op.
        if (dequant && (epilogue & SpineEpilogue::kHpDequant)) {
            for (float bound : {match.bounds.minimum, match.bounds.maximum}) {
                if (static_cast<float>(static_cast<_spe_fp16_>(bound)) != bound) return false;
            }
        }
        const bool quantized = IsInt8(producer) && !dequant;
        if (quantized) {
            // ReLU cannot cross output rounding. Clip needs equal, proven
            // input and output encodings and constant code-domain bounds.
            if (relu || !EncodeClip(match)) return false;
        } else {
            const auto dtype = ::pir::ValueDtype(producer->result(0));
            if (match.dq || IsInt8(activation) ||
                (!dtype.isa<::pir::Float32Type>() && !dtype.isa<::pir::Float16Type>())) return false;
        }
        const auto old_min = producer->operand_source(EpilogueSlots::kMinimum);
        const auto old_max = producer->operand_source(EpilogueSlots::kMaximum);
        auto & bounds = match.bounds;
        if (old_min || old_max) {
            ClipBounds previous;
            if (quantized) previous = {-128.f, 127.f};
            if ((old_min && !::pir::ReadClipScalar(old_min, constants_, &previous.minimum)) ||
                (old_max && !::pir::ReadClipScalar(old_max, constants_, &previous.maximum)) ||
                !::common::pointwise_quantization::NormalizeClipBounds(&previous)) return false;
            // Apply the second clamp to both endpoints. Disjoint intervals
            // collapse to the nearer endpoint of the second clamp.
            bounds = {std::clamp(previous.minimum, bounds.minimum, bounds.maximum),
                      std::clamp(previous.maximum, bounds.minimum, bounds.maximum)};
        }

        // Rebuild at the activation so newly materialized scalars and existing
        // algorithm/preparation operands remain well-ordered in the block.
        rewriter.set_insertion_point(activation);
        if (bounds.minimum != -std::numeric_limits<float>::infinity()) {
            match.minimum = MaterializeScalar(rewriter, bounds.minimum);
        }
        if (bounds.maximum != std::numeric_limits<float>::infinity()) {
            match.maximum = MaterializeScalar(rewriter, bounds.maximum);
        }
        ::pir::OperationArgument argument(producer->info());
        for (uint32_t slot = 0; slot < producer->num_operands(); ++slot) {
            argument.AddInput(slot == EpilogueSlots::kMinimum ? match.minimum :
                              slot == EpilogueSlots::kMaximum ? match.maximum : producer->operand_source(slot));
        }
        auto attrs = producer->attributes();
        int64_t next_epilogue = epilogue;
        if (match.minimum || match.maximum) {
            next_epilogue = (next_epilogue & ~SpineEpilogue::kNone) | SpineEpilogue::kRelu;
            // Floating MMT4D kernels instantiate ADD_BIAS_MINMAXCLIP (with
            // optional null bias), not standalone MINMAXCLIP.
            if (producer->isa<::paddle::dialect::MatmulMmt4dConstantOp>() &&
                !(next_epilogue & (SpineEpilogue::kAddBias | SpineEpilogue::kHpAddBias))) {
                next_epilogue |= SpineEpilogue::kAddBias;
            }
        }
        attrs["epilogue"] = ::pir::Int64Attribute::get(producer->ir_context(), next_epilogue);
        argument.AddAttributes(attrs);
        argument.AddOutput(producer->result(0).type());
        const auto result = rewriter.Build(std::move(argument))->result(0);
        ::pir::CopySourceProvenance(producer->result(0), result);
        ::pir::CopySymbolicShape(terminal->result(0), result);
        if (outputs_) std::replace(outputs_->begin(), outputs_->end(), ::pir::Value(terminal->result(0)), result);
        rewriter.ReplaceOp(terminal, {result});
        if (match.dq) {
            rewriter.EraseOp(activation);
            rewriter.EraseOp(match.dq);
        }
        rewriter.EraseOp(producer);
        return true;
    }

    bool EncodeClip(EpilogueMatch & match) const {
        auto * clip = match.activation;
        if (!constants_ || !::pir::ValueDtype(match.producer->result(0)).isa<::pir::Int8Type>()) return false;
        const auto encoding = ReadDenseOutputEncoding(match.producer, *constants_);
        float scale;
        int zero;
        if (!encoding || !ReadEncoding(*encoding, &scale, &zero)) return false;
        if (IsInt8(clip)) {
            if (match.dq || clip->num_operands() != 5) return false;
            for (const char * key : {"quantize_type_0", "quantize_type_out"}) {
                const auto type = clip->attribute(key).dyn_cast<::pir::StrAttribute>();
                if (type && type.AsString() != "pertensor") return false;
            }
            if (!MatchesEncoding({clip->operand_source(1), clip->operand_source(2)}, scale, zero) ||
                !MatchesEncoding({clip->operand_source(3), clip->operand_source(4)}, scale, zero)) return false;
        } else {
            // Raw integer Clip has no standalone code-domain contract.
            if (!match.dq || !::pir::ValueDtype(clip->operand_source(0)).isa<::pir::Float32Type>()) return false;
            for (auto * boundary : {match.dq, match.q}) {
                if (::paddle::dialect::QuantizationType(boundary) != "pertensor" ||
                    !MatchesEncoding({boundary->operand_source(1), boundary->operand_source(2)}, scale, zero)) return false;
            }
        }
        auto & bounds = match.bounds;
        if (!::common::pointwise_quantization::NativeClipEncodingSupported(scale, zero, scale, zero, bounds)) return false;
        bounds.minimum = ::common::pointwise_quantization::QuantizeClipBound(bounds.minimum, scale, zero);
        bounds.maximum = ::common::pointwise_quantization::QuantizeClipBound(bounds.maximum, scale, zero);
        return true;
    }

    bool ReadEncoding(DenseOutputEncoding encoding, float * scale, int * zero) const {
        if (!encoding.scale || !encoding.zero_point ||
            !::pir::ValueDtype(encoding.scale).isa<::pir::Float32Type>() ||
            !::pir::ValueDtype(encoding.zero_point).isa<::pir::Int8Type>()) return false;
        for (const auto value : { encoding.scale, encoding.zero_point }) {
            const auto dims = ::pir::ValueDims(value);
            if (!dims.empty() && dims != std::vector<int64_t>{ 1 }) return false;
        }
        float zp;
        if (!::pir::ReadClipScalar(encoding.scale, constants_, scale) ||
            !::pir::ReadClipScalar(encoding.zero_point, constants_, &zp) || !std::isfinite(*scale) || *scale <= 0 ||
            !std::isfinite(zp) || zp < -128 || zp > 127 || zp != std::floor(zp)) return false;
        *zero = static_cast<int>(zp);
        return true;
    }

    bool MatchesEncoding(DenseOutputEncoding encoding, float scale, int zero) const {
        float other_scale;
        int other_zero;
        return ReadEncoding(encoding, &other_scale, &other_zero) && other_scale == scale && other_zero == zero;
    }

    std::vector<::pir::Value> * outputs_;
    const ::pir::TensorDataContext * constants_;
};

template <typename Activation>
class FoldActivationPattern : public ::pir::OpRewritePattern<Activation> {
  public:
    FoldActivationPattern(::pir::IrContext * context, FoldEpilogue fold)
        : ::pir::OpRewritePattern<Activation>(context), fold_(fold) {}

    bool MatchAndRewrite(Activation activation, ::pir::PatternRewriter & rewriter) const override {
        return fold_.Match(activation, rewriter);
    }

  private:
    FoldEpilogue fold_;
};

class EpilogueFusionPass : public ::pir::PatternRewritePass {
  public:
    EpilogueFusionPass() : ::pir::PatternRewritePass("spine_epilogue_fusion_pass", /*opt_level=*/2) {}

    ::pir::RewritePatternSet InitializePatterns(::pir::IrContext * context) override {
        ::pir::RewritePatternSet ps(context);
        auto *                   outputs =
            ::pir::GraphOutputs(*this);
        auto * constants = ::pir::GraphTensors(*this);
        const FoldEpilogue fold(outputs, constants);
        ps.Add<FoldActivationPattern<ReluOp>>(context, fold);
        ps.Add<FoldActivationPattern<ClipOp>>(context, fold);
        return ps;
    }
};

}  // namespace

std::unique_ptr<::pir::Pass> CreateEpilogueFusionPass() {
    return std::make_unique<EpilogueFusionPass>();
}

}  // namespace cinn::dialect::ir

REGISTER_IR_PASS(spine_epilogue_fusion_pass, ::cinn::dialect::ir::EpilogueFusionPass);
