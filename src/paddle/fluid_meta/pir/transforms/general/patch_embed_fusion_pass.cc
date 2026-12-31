// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/patch_embed_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/phi_meta/common/float16.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

using ::paddle::dialect::DenseTensorType;

bool IsNamed(::pir::Operation * op, const char * name) {
    return op != nullptr && op->name() == name;
}

bool IsGraphOutput(::pir::Value value, const std::vector<::pir::Value> * outputs) {
    return outputs != nullptr && std::find(outputs->begin(), outputs->end(), value) != outputs->end();
}

bool IsSingleInternalUse(::pir::Value value, const std::vector<::pir::Value> * outputs) {
    return value && value.use_count() == 1 && !IsGraphOutput(value, outputs);
}

std::string ReadStrAttr(::pir::Operation * op, const char * key, const std::string & fallback) {
    if (!op->HasAttribute(key)) {
        return fallback;
    }
    const auto attr = op->attribute(key).dyn_cast<::pir::StrAttribute>();
    return attr ? attr.AsString() : fallback;
}

int64_t ReadIntAttr(::pir::Operation * op, const char * key, int64_t fallback) {
    if (!op->HasAttribute(key)) {
        return fallback;
    }
    const auto v = ReadIntegerAttr(op->attribute(key));
    return v ? *v : fallback;
}

bool ReadBoolAttr(::pir::Operation * op, const char * key, bool fallback) {
    if (!op->HasAttribute(key)) {
        return fallback;
    }
    const auto attr = op->attribute(key).dyn_cast<::pir::BoolAttribute>();
    return attr ? attr.data() : fallback;
}

std::optional<double> ReadFloatAttr(::pir::Operation * op, const char * key) {
    if (!op->HasAttribute(key)) {
        return std::nullopt;
    }
    const auto attr = op->attribute(key);
    if (const auto f = attr.dyn_cast<::pir::FloatAttribute>()) {
        return static_cast<double>(f.data());
    }
    if (const auto d = attr.dyn_cast<::pir::DoubleAttribute>()) {
        return d.data();
    }
    if (const auto i = ReadIntegerAttr(attr)) {
        return static_cast<double>(*i);
    }
    return std::nullopt;
}

bool HasActiveActivation(::pir::Operation * op) {
    if (op->HasAttribute("activation")) {
        const std::string act = ReadStrAttr(op, "activation", "");
        if (!act.empty() && act != "None" && act != "none") {
            return true;
        }
    }
    if (op->HasAttribute("fused_activation")) {
        const std::string act = ReadStrAttr(op, "fused_activation", "");
        if (!act.empty() && act != "None" && act != "none") {
            return true;
        }
    }
    return false;
}

bool IsDimExprDivisibleBy(const symbol::DimExpr & expr, int64_t divisor) {
    if (divisor <= 1) {
        return true;
    }
    if (expr.isa<int64_t>()) {
        const int64_t v = expr.Get<int64_t>();
        return v > 0 && (v % divisor) == 0;
    }
    if (expr.isa<symbol::Mul<symbol::DimExpr>>()) {
        int64_t    rem = divisor;
        const auto ops = expr.Get<symbol::Mul<symbol::DimExpr>>().operands;
        for (const auto & term : *ops) {
            if (term.isa<int64_t>()) {
                const int64_t v = term.Get<int64_t>();
                if (v <= 0) {
                    return false;
                }
                rem /= std::gcd(rem, v);
                if (rem == 1) {
                    return true;
                }
            } else if (IsDimExprDivisibleBy(term, rem)) {
                return true;
            }
        }
        return rem == 1;
    }
    if (expr.isa<symbol::Add<symbol::DimExpr>>()) {
        const auto ops = expr.Get<symbol::Add<symbol::DimExpr>>().operands;
        if (ops->empty()) {
            return false;
        }
        for (const auto & term : *ops) {
            if (!IsDimExprDivisibleBy(term, divisor)) {
                return false;
            }
        }
        return true;
    }
    return false;
}

bool HasProvenDivisibleSpatialDim(::pir::Value                             value,
                                  size_t                                   axis,
                                  int64_t                                  divisor,
                                  const ::pir::ShapeConstraintIRAnalysis * shape_analysis) {
    const auto dims = ValueDims(value);
    if (axis >= dims.size() || divisor <= 0) {
        return false;
    }
    if (dims[axis] > 0) {
        return (dims[axis] % divisor) == 0;
    }
    if (dims[axis] == 0) {
        return false;
    }
    if (divisor == 1) {
        return true;
    }
    if (shape_analysis == nullptr) {
        return false;
    }
    const auto * sym = shape_analysis->TryGetShapeOrDataForValue(value);
    if (!sym || sym->shape().size() != dims.size()) {
        return false;
    }
    return IsDimExprDivisibleBy(sym->shape()[axis], divisor);
}

bool SameStaticOrSymbolicDim(::pir::Value                             a,
                             size_t                                   ai,
                             ::pir::Value                             b,
                             size_t                                   bi,
                             const ::pir::ShapeConstraintIRAnalysis * shape_analysis) {
    const auto da = ValueDims(a);
    const auto db = ValueDims(b);
    if (ai >= da.size() || bi >= db.size()) {
        return false;
    }
    if (da[ai] > 0 && db[bi] > 0) {
        return da[ai] == db[bi];
    }
    if (shape_analysis == nullptr) {
        return false;
    }
    const auto * sa = shape_analysis->TryGetShapeOrDataForValue(a);
    const auto * sb = shape_analysis->TryGetShapeOrDataForValue(b);
    if (!sa || !sb || ai >= sa->shape().size() || bi >= sb->shape().size()) {
        return false;
    }
    return shape_analysis->IsEqual(sa->shape()[ai], sb->shape()[bi]);
}

::pir::ArrayAttribute MakeInt64ArrayAttr(::pir::IrContext * ctx, const std::vector<int64_t> & values) {
    std::vector<::pir::Attribute> elems;
    elems.reserve(values.size());
    for (int64_t v : values) {
        elems.push_back(::pir::Int64Attribute::get(ctx, v));
    }
    return ::pir::ArrayAttribute::get(ctx, elems);
}

::pir::ArrayAttribute MakeFloatArrayAttr(::pir::IrContext * ctx, const std::vector<float> & values) {
    std::vector<::pir::Attribute> elems;
    elems.reserve(values.size());
    for (float v : values) {
        elems.push_back(::pir::FloatAttribute::get(ctx, v));
    }
    return ::pir::ArrayAttribute::get(ctx, elems);
}

bool IsFloatOrHalf(::pir::Type t) {
    return t && (t.isa<::pir::Float16Type>() || t.isa<::pir::Float32Type>());
}

::phi::DataType ToPhiDataType(::pir::Type t) {
    if (t.isa<::pir::Float16Type>()) {
        return ::phi::DataType::FLOAT16;
    }
    if (t.isa<::pir::Float32Type>()) {
        return ::phi::DataType::FLOAT32;
    }
    if (t.isa<::pir::Int8Type>()) {
        return ::phi::DataType::INT8;
    }
    return ::phi::DataType::UNDEFINED;
}

bool PlainFloatElementwise(::pir::Operation * op) {
    if (!op || op->num_results() != 1) {
        return false;
    }
    const std::string prec = ReadStrAttr(op, "precision", "float");
    if (prec != "float") {
        return false;
    }
    if (op->HasAttribute("activation") || op->HasAttribute("fused_activation")) {
        return false;
    }
    for (uint32_t i = 2; i < op->num_operands(); ++i) {
        if (op->operand_source(i)) {
            return false;
        }
    }
    return true;
}

// Read constant tensor values as either scalar (size 1) or per-channel vector
// (size C) aligned with `data_format` ("NHWC" or "NCHW") under standard
// right-aligned NumPy/ONNX broadcasting onto a 4D activation tensor.
bool ReadScalarOrChannelConstant(::pir::Value              value,
                                 const TensorDataContext & constants,
                                 const std::string &       data_format,
                                 int64_t                   channels,
                                 std::vector<double> *     out,
                                 bool *                    is_per_channel) {
    if (!value || !constants.IsInitializer(value)) {
        return false;
    }
    const auto dims = ValueDims(value);
    const auto data = constants.Read(value);
    if (data.empty() || dims.size() > 4) {
        return false;
    }
    if (data.size() == 1) {
        const bool all_unit = std::all_of(dims.begin(), dims.end(), [](int64_t d) { return d == 1; });
        if (!all_unit) {
            return false;
        }
        *out            = data;
        *is_per_channel = false;
        return true;
    }
    if (static_cast<int64_t>(data.size()) != channels) {
        return false;
    }
    // Right-align `dims` against 4D activation: channel axis is 3 (NHWC) or 1 (NCHW).
    const int64_t channel_axis_4d = (data_format == "NHWC") ? 3 : 1;
    const int64_t pad_left        = 4 - static_cast<int64_t>(dims.size());
    bool          matched_channel = false;
    for (size_t i = 0; i < dims.size(); ++i) {
        const int64_t axis_4d = pad_left + static_cast<int64_t>(i);
        if (axis_4d == channel_axis_4d) {
            if (dims[i] != channels) {
                return false;
            }
            matched_channel = true;
        } else if (dims[i] != 1) {
            return false;
        }
    }
    if (!matched_channel) {
        return false;
    }
    *out            = data;
    *is_per_channel = true;
    return true;
}

bool ReadConstantScalar(::pir::Value value, const TensorDataContext & constants, double * out) {
    if (!value) {
        return false;
    }
    if (constants.IsInitializer(value)) {
        const auto data = constants.Read(value);
        if (data.size() == 1) {
            *out = data[0];
            return true;
        }
        return false;
    }
    auto * def = value.defining_op();
    if (IsNamed(def, "pd_op.full")) {
        if (const auto v = ReadFloatAttr(def, "value")) {
            *out = *v;
            return true;
        }
    }
    return false;
}

struct AffineStep {
    enum class Kind { kAdd, kSubRhs, kSubLhs, kMul, kDivRhs, kScale, kCast };
    Kind                kind;
    std::vector<double> rhs;
    double              bias{ 0.0 };
    bool                bias_after_scale{ true };
    bool                per_channel{ false };
    bool                is_fp16{ false };
};

float RoundCompute(float v, bool is_fp16) {
    return is_fp16 ? static_cast<float>(::phi::dtype::float16(v)) : v;
}

// Pure read-only match result for optional upstream preprocessing (NCHW
// Transpose, FP32->FP16 Cast, and UINT8 affine normalization scale/bias).
struct UpstreamPlan {
    ::pir::Value                    x;
    std::string                     data_format;
    bool                            absorbed_u8_norm{ false };
    std::vector<float>              norm_scale;
    std::vector<float>              norm_bias;
    bool                            absorbed_any{ false };
    std::vector<::pir::Operation *> ops_to_cleanup;
};

bool MatchUint8NormChain(::pir::Value                      cur,
                         ::pir::Block &                    block,
                         const std::string &               data_format,
                         int64_t                           channels,
                         ::pir::Type                       out_compute_dtype,
                         const std::vector<::pir::Value> * outputs,
                         const TensorDataContext &         constants,
                         ::pir::Value *                    u8_input,
                         std::vector<float> *              norm_scale_out,
                         std::vector<float> *              norm_bias_out,
                         std::vector<::pir::Operation *> * consumed) {
    std::vector<AffineStep>         rev_steps;
    std::vector<::pir::Operation *> chain_ops;
    ::pir::Value                    probe           = cur;
    bool                            any_per_channel = false;

    for (int depth = 0; depth < 12; ++depth) {
        if (!IsSingleInternalUse(probe, outputs)) {
            return false;
        }
        auto * op = probe.defining_op();
        if (!op || op->GetParent() != &block) {
            return false;
        }
        const ::pir::Type cur_dtype = ValueDtype(probe);
        if (!IsFloatOrHalf(cur_dtype)) {
            return false;
        }
        const bool cur_fp16 = cur_dtype.isa<::pir::Float16Type>();

        if (IsNamed(op, "pd_op.cast") && op->num_operands() == 1 && op->num_results() == 1) {
            const ::pir::Value src = op->operand_source(0);
            if (!src || ValueDims(src) != ValueDims(cur)) {
                return false;
            }
            const ::pir::Type src_dtype = ValueDtype(src);
            if (src_dtype.isa<::pir::UInt8Type>()) {
                AffineStep step;
                step.kind    = AffineStep::Kind::kCast;
                step.is_fp16 = cur_fp16;
                rev_steps.push_back(std::move(step));
                chain_ops.push_back(op);
                *u8_input = src;
                break;
            }
            // Support mixed-precision chains such as UINT8 -> FP32 norm -> FP16.
            if (IsFloatOrHalf(src_dtype)) {
                AffineStep step;
                step.kind    = AffineStep::Kind::kCast;
                step.is_fp16 = cur_fp16;
                rev_steps.push_back(std::move(step));
                chain_ops.push_back(op);
                probe = src;
                continue;
            }
            return false;
        }

        if (IsNamed(op, "pd_op.scale") && op->num_operands() >= 1 && op->num_results() == 1 &&
            !HasActiveActivation(op)) {
            const ::pir::Value src = op->operand_source(0);
            if (!src || ValueDtype(src) != cur_dtype || ValueDims(src) != ValueDims(cur)) {
                return false;
            }
            double scale_val = 1.0;
            if (op->num_operands() >= 2 && op->operand_source(1)) {
                if (!ReadConstantScalar(op->operand_source(1), constants, &scale_val)) {
                    return false;
                }
            } else if (const auto attr_scale = ReadFloatAttr(op, "scale")) {
                scale_val = *attr_scale;
            }
            const double bias_val = ReadFloatAttr(op, "bias").value_or(0.0);
            AffineStep   step;
            step.kind             = AffineStep::Kind::kScale;
            step.rhs              = { scale_val };
            step.bias             = bias_val;
            step.bias_after_scale = ReadBoolAttr(op, "bias_after_scale", true);
            step.is_fp16          = cur_fp16;
            rev_steps.push_back(std::move(step));
            chain_ops.push_back(op);
            probe = src;
            continue;
        }

        if (!PlainFloatElementwise(op) || op->num_operands() < 2) {
            return false;
        }
        const std::string name = op->name();
        if (name != "pd_op.add" && name != "pd_op.subtract" && name != "pd_op.multiply" && name != "pd_op.divide") {
            return false;
        }
        const ::pir::Value lhs = op->operand_source(0);
        const ::pir::Value rhs = op->operand_source(1);
        if (!lhs || !rhs || ValueDtype(lhs) != cur_dtype || ValueDtype(rhs) != cur_dtype) {
            return false;
        }
        std::vector<double> cvals;
        bool                per_ch = false;
        AffineStep          step;
        step.is_fp16 = cur_fp16;
        if (ReadScalarOrChannelConstant(rhs, constants, data_format, channels, &cvals, &per_ch) &&
            ValueDims(lhs) == ValueDims(cur)) {
            if (name == "pd_op.add") {
                step.kind = AffineStep::Kind::kAdd;
            } else if (name == "pd_op.subtract") {
                step.kind = AffineStep::Kind::kSubRhs;
            } else if (name == "pd_op.multiply") {
                step.kind = AffineStep::Kind::kMul;
            } else {
                step.kind = AffineStep::Kind::kDivRhs;
            }
            probe = lhs;
        } else if ((name == "pd_op.add" || name == "pd_op.subtract" || name == "pd_op.multiply") &&
                   ReadScalarOrChannelConstant(lhs, constants, data_format, channels, &cvals, &per_ch) &&
                   ValueDims(rhs) == ValueDims(cur)) {
            if (name == "pd_op.add") {
                step.kind = AffineStep::Kind::kAdd;
            } else if (name == "pd_op.subtract") {
                step.kind = AffineStep::Kind::kSubLhs;
            } else {
                step.kind = AffineStep::Kind::kMul;
            }
            probe = rhs;
        } else {
            return false;
        }
        step.rhs         = std::move(cvals);
        step.per_channel = per_ch;
        any_per_channel |= per_ch;
        rev_steps.push_back(std::move(step));
        chain_ops.push_back(op);
    }
    if (!*u8_input) {
        return false;
    }

    constexpr int64_t kMaxNormChannels = 16;
    const bool        out_fp16         = out_compute_dtype.isa<::pir::Float16Type>();
    const int64_t     rows             = any_per_channel ? channels : 1;
    if (rows > kMaxNormChannels) {
        return false;
    }

    std::vector<float> scales(static_cast<size_t>(rows));
    std::vector<float> biases(static_cast<size_t>(rows));
    bool               is_identity = true;
    for (int64_t r = 0; r < rows; ++r) {
        double scale = 1.0;
        double bias  = 0.0;
        for (auto it = rev_steps.rbegin(); it != rev_steps.rend(); ++it) {
            if (it->kind == AffineStep::Kind::kCast) {
                if (!std::isfinite(RoundCompute(static_cast<float>(bias), it->is_fp16)) ||
                    !std::isfinite(RoundCompute(static_cast<float>(255.0 * scale + bias), it->is_fp16))) {
                    return false;
                }
                continue;
            }
            if (it->kind == AffineStep::Kind::kScale) {
                const double sc = it->rhs[0];
                const double bi = it->bias;
                if (!std::isfinite(sc) || !std::isfinite(bi)) {
                    return false;
                }
                if (it->bias_after_scale) {
                    scale *= sc;
                    bias = bias * sc + bi;
                } else {
                    bias = (bias + bi) * sc;
                    scale *= sc;
                }
                continue;
            }
            const double c = it->rhs[it->per_channel ? static_cast<size_t>(r) : 0];
            if (!std::isfinite(c)) {
                return false;
            }
            switch (it->kind) {
                case AffineStep::Kind::kAdd:
                    bias += c;
                    break;
                case AffineStep::Kind::kSubRhs:
                    bias -= c;
                    break;
                case AffineStep::Kind::kSubLhs:
                    scale = -scale;
                    bias  = c - bias;
                    break;
                case AffineStep::Kind::kMul:
                    scale *= c;
                    bias *= c;
                    break;
                case AffineStep::Kind::kDivRhs:
                    if (c == 0.0) {
                        return false;
                    }
                    scale /= c;
                    bias /= c;
                    break;
                case AffineStep::Kind::kScale:
                case AffineStep::Kind::kCast:
                    break;
            }
        }
        const float sf = static_cast<float>(scale);
        const float bf = static_cast<float>(bias);
        if (!std::isfinite(sf) || !std::isfinite(bf) || !std::isfinite(RoundCompute(bf, out_fp16)) ||
            !std::isfinite(RoundCompute(255.0f * sf + bf, out_fp16))) {
            return false;
        }
        scales[static_cast<size_t>(r)] = sf;
        biases[static_cast<size_t>(r)] = bf;
        if (sf != 1.0f || bf != 0.0f) {
            is_identity = false;
        }
    }

    if (is_identity) {
        norm_scale_out->clear();
        norm_bias_out->clear();
    } else {
        *norm_scale_out = std::move(scales);
        *norm_bias_out  = std::move(biases);
    }
    consumed->insert(consumed->end(), chain_ops.begin(), chain_ops.end());
    return true;
}

UpstreamPlan PlanUpstream(::pir::Value                      input,
                          const std::string &               init_format,
                          int64_t                           channels,
                          ::pir::Type                       compute_dtype,
                          ::pir::Block &                    block,
                          const std::vector<::pir::Value> * outputs,
                          const TensorDataContext &         constants) {
    UpstreamPlan res;
    res.x           = input;
    res.data_format = init_format;

    // Step 1: Absorb leading NHWC-conversion Transpose([0, 2, 3, 1]).
    if (res.data_format == "NHWC" && IsSingleInternalUse(res.x, outputs)) {
        auto * t = res.x.defining_op();
        if (IsNamed(t, "pd_op.transpose") && t->GetParent() == &block && t->num_operands() == 1) {
            const auto perm = ReadIntegerArrayAttr(t->attribute("perm"));
            if (perm && *perm == std::vector<int64_t>{ 0, 2, 3, 1 } && ValueDims(t->operand_source(0)).size() == 4) {
                res.ops_to_cleanup.push_back(t);
                res.x            = t->operand_source(0);
                res.data_format  = "NCHW";
                res.absorbed_any = true;
            }
        }
    }

    // Step 2: Absorb UINT8 affine norm chain (including Scale and u8->f32->f16) -> norm_scale/norm_bias.
    ::pir::Value                    u8_in;
    std::vector<float>              norm_scale;
    std::vector<float>              norm_bias;
    std::vector<::pir::Operation *> norm_ops;
    if (MatchUint8NormChain(res.x, block, res.data_format, channels, compute_dtype, outputs, constants, &u8_in,
                            &norm_scale, &norm_bias, &norm_ops)) {
        res.x                = u8_in;
        res.absorbed_u8_norm = true;
        res.norm_scale       = std::move(norm_scale);
        res.norm_bias        = std::move(norm_bias);
        res.absorbed_any     = true;
        res.ops_to_cleanup.insert(res.ops_to_cleanup.end(), norm_ops.begin(), norm_ops.end());
        return res;
    }

    // Step 3: Absorb FP32 -> FP16 input Cast (e.g., ViT/Swin/DINOv2 FP16 stems).
    if (compute_dtype.isa<::pir::Float16Type>() && IsSingleInternalUse(res.x, outputs)) {
        auto * c = res.x.defining_op();
        if (IsNamed(c, "pd_op.cast") && c->GetParent() == &block && c->num_operands() == 1 &&
            ValueDtype(c->operand_source(0)).isa<::pir::Float32Type>() &&
            ValueDims(c->operand_source(0)) == ValueDims(res.x)) {
            res.ops_to_cleanup.push_back(c);
            res.x            = c->operand_source(0);
            res.absorbed_any = true;
        }
    }

    // Step 4: Also handle Transpose([0, 2, 3, 1]) placed before Cast(f32->f16).
    if (res.data_format == "NHWC" && IsSingleInternalUse(res.x, outputs)) {
        auto * t = res.x.defining_op();
        if (IsNamed(t, "pd_op.transpose") && t->GetParent() == &block && t->num_operands() == 1) {
            const auto perm = ReadIntegerArrayAttr(t->attribute("perm"));
            if (perm && *perm == std::vector<int64_t>{ 0, 2, 3, 1 } && ValueDims(t->operand_source(0)).size() == 4) {
                res.ops_to_cleanup.push_back(t);
                res.x            = t->operand_source(0);
                res.data_format  = "NCHW";
                res.absorbed_any = true;
            }
        }
    }
    return res;
}

struct Int8UpstreamPlan {
    ::pir::Value                    x;
    std::string                     data_format;
    bool                            absorbed_quant{ false };
    std::vector<::pir::Operation *> ops_to_cleanup;
};

bool MatchesScalarConstant(::pir::Value              a,
                           ::pir::Value              b,
                           const TensorDataContext & constants,
                           double *                  value_out = nullptr) {
    if (!a || !b || !constants.IsInitializer(a) || !constants.IsInitializer(b)) {
        return false;
    }
    const auto da = constants.Read(a);
    const auto db = constants.Read(b);
    if (da.size() != 1 || db.size() != 1 || da[0] != db[0]) {
        return false;
    }
    if (value_out) {
        *value_out = da[0];
    }
    return true;
}

Int8UpstreamPlan PlanInt8Upstream(::pir::Value                      input,
                                  const std::string &               init_format,
                                  ::pir::Value                      x_scale,
                                  ::pir::Value                      x_zp,
                                  ::pir::Block &                    block,
                                  const std::vector<::pir::Value> * outputs,
                                  const TensorDataContext &         constants) {
    Int8UpstreamPlan res;
    res.x           = input;
    res.data_format = init_format;

    const auto try_absorb_transpose = [&]() -> bool {
        if (res.data_format != "NHWC" || !IsSingleInternalUse(res.x, outputs)) {
            return false;
        }
        auto * t = res.x.defining_op();
        if (!IsNamed(t, "pd_op.transpose") || t->GetParent() != &block || t->num_operands() != 1) {
            return false;
        }
        const auto perm = ReadIntegerArrayAttr(t->attribute("perm"));
        if (!perm || *perm != std::vector<int64_t>{ 0, 2, 3, 1 } || ValueDims(t->operand_source(0)).size() != 4) {
            return false;
        }
        res.ops_to_cleanup.push_back(t);
        res.x           = t->operand_source(0);
        res.data_format = "NCHW";
        return true;
    };

    const auto try_absorb_quantize = [&]() -> bool {
        if (res.absorbed_quant || !IsSingleInternalUse(res.x, outputs)) {
            return false;
        }
        auto * q = res.x.defining_op();
        if (!IsNamed(q, "pd_op.quantize_linear") || q->GetParent() != &block || q->num_operands() < 3 ||
            q->num_results() != 1) {
            return false;
        }
        // Only match default F32 reciprocal division with non-blocked saturating quantization,
        // matching SpineQuantizeDispatch bit-for-bit.
        if (!ReadStrAttr(q, "quantize_dtype", "").empty() || ReadIntAttr(q, "block_size", 0) != 0 ||
            ReadIntAttr(q, "saturate", 1) != 1) {
            return false;
        }
        const ::pir::Value q_in = q->operand_source(0);
        if (!q_in || !IsFloatOrHalf(ValueDtype(q_in)) || ValueDims(q_in).size() != 4) {
            return false;
        }
        double scale_val = 0.0;
        double zp_val    = 0.0;
        if (!MatchesScalarConstant(q->operand_source(1), x_scale, constants, &scale_val) ||
            !MatchesScalarConstant(q->operand_source(2), x_zp, constants, &zp_val)) {
            return false;
        }
        const float scale_f = static_cast<float>(scale_val);
        if (!std::isfinite(scale_f) || scale_f <= 0.0f || !std::isfinite(1.0f / scale_f)) {
            return false;
        }
        res.ops_to_cleanup.push_back(q);
        res.x              = q_in;
        res.absorbed_quant = true;
        return true;
    };

    // Handle both Q -> Transpose([0,2,3,1]) -> Conv and Transpose([0,2,3,1]) -> Q -> Conv.
    try_absorb_transpose();
    try_absorb_quantize();
    try_absorb_transpose();
    return res;
}

::pir::Operation * BuildPatchEmbedOp(::pir::Operation *           anchor,
                                     ::pir::Block &               block,
                                     ::pir::Value                 x,
                                     ::pir::Value                 weight,
                                     ::pir::Value                 bias,
                                     const std::vector<int64_t> & patch_size,
                                     const std::vector<int64_t> & merge_factors,
                                     int64_t                      temporal_repeat,
                                     const std::string &          data_format,
                                     const std::string &          weight_format,
                                     const std::string &          output_format,
                                     ::pir::Type                  out_dtype,
                                     const std::vector<float> &   norm_scale = {},
                                     const std::vector<float> &   norm_bias  = {},
                                     const std::string &          precision  = "float",
                                     ::pir::Value                 x_scale    = {},
                                     ::pir::Value                 x_zp       = {},
                                     ::pir::Value                 w_scale    = {},
                                     ::pir::Value                 w_zp       = {},
                                     ::pir::Value                 out_scale  = {},
                                     ::pir::Value                 out_zp     = {}) {
    auto *                    ctx = anchor->ir_context();
    std::vector<::pir::Value> operands(9);
    operands[0] = x;
    operands[1] = weight;
    operands[2] = bias;
    operands[3] = x_scale;
    operands[4] = x_zp;
    operands[5] = w_scale;
    operands[6] = w_zp;
    operands[7] = out_scale;
    operands[8] = out_zp;

    ::pir::AttributeMap attrs;
    attrs["patch_size"]      = MakeInt64ArrayAttr(ctx, patch_size);
    attrs["strides"]         = MakeInt64ArrayAttr(ctx, patch_size);
    attrs["merge_factors"]   = MakeInt64ArrayAttr(ctx, merge_factors);
    attrs["temporal_repeat"] = ::pir::Int64Attribute::get(ctx, temporal_repeat);
    attrs["data_format"]     = ::pir::StrAttribute::get(ctx, data_format);
    attrs["weight_format"]   = ::pir::StrAttribute::get(ctx, weight_format);
    attrs["output_format"]   = ::pir::StrAttribute::get(ctx, output_format);
    attrs["precision"]       = ::pir::StrAttribute::get(ctx, precision);
    attrs["norm_scale"]      = MakeFloatArrayAttr(ctx, norm_scale);
    attrs["norm_bias"]       = MakeFloatArrayAttr(ctx, norm_bias);
    attrs["out_dtype"]       = ::paddle::dialect::DataTypeAttribute::get(ctx, ToPhiDataType(out_dtype));

    std::vector<::pir::Type> in_types;
    in_types.reserve(operands.size());
    for (const auto & v : operands) {
        in_types.push_back(v ? v.type() : ::pir::Type{});
    }
    const auto schema = ::paddle::dialect::ValidatePatchEmbed(in_types, attrs, /*require_static=*/false);
    const auto result_type =
        DenseTensorType::get(ctx, schema.out_dtype, ::common::make_ddim(schema.out_dims));
    return CreateOpBefore(anchor, block, "pd_op.patch_embed", operands, attrs, result_type);
}

void EraseIfDead(::pir::Operation * op, const std::vector<::pir::Value> * outputs) {
    if (!op || !op->GetParent()) {
        return;
    }
    for (uint32_t i = 0; i < op->num_results(); ++i) {
        if (!op->result(i).use_empty() || IsGraphOutput(op->result(i), outputs)) {
            return;
        }
    }
    op->Erase();
}

// ============================================================================
// Pattern 1: Non-overlapping Conv2d patchify (ViT-B/16, Swin, DINOv2, etc.)
// ============================================================================
bool TryFuseConv2dPatchEmbed(::pir::Operation *                       conv,
                             ::pir::Block &                           block,
                             std::vector<::pir::Value> *              outputs,
                             TensorDataContext &                      constants,
                             const ::pir::ShapeConstraintIRAnalysis * shape_analysis) {
    if (!IsNamed(conv, "pd_op.conv2d") || conv->num_operands() < 2 || conv->num_results() != 1) {
        return false;
    }
    const std::string precision = ReadStrAttr(conv, "precision", "float");
    const bool        is_int8   = (precision == "int8");
    if ((precision != "float" && !is_int8) || HasActiveActivation(conv)) {
        return false;
    }
    const int64_t group = ReadIntAttr(conv, "groups", ReadIntAttr(conv, "group", 1));
    if (group != 1) {
        return false;
    }
    const std::string pad_algo = ReadStrAttr(conv, "padding_algorithm", "EXPLICIT");
    if (!pad_algo.empty() && pad_algo != "EXPLICIT" && pad_algo != "NOTSET" && pad_algo != "VALID") {
        return false;
    }
    // Only match canonical NHWC Conv2d directly (raw NCHW inputs are absorbed
    // via PlanUpstream / PlanInt8Upstream through their leading Transpose([0, 2, 3, 1])),
    // ensuring output layout contracts are never silently altered.
    const std::string data_format = ReadStrAttr(conv, "data_format", "NHWC");
    if (data_format != "NHWC") {
        return false;
    }

    const ::pir::Value x_in = conv->operand_source(0);
    const ::pir::Value w_in = conv->operand_source(1);
    const ::pir::Value bias = conv->num_operands() > 2 ? conv->operand_source(2) : ::pir::Value{};
    if (!x_in || !w_in || !constants.IsInitializer(w_in)) {
        return false;
    }
    const ::pir::Type compute_dtype = ValueDtype(w_in);
    const ::pir::Type out_dtype     = ValueDtype(conv->result(0));
    const auto        w_dims        = ValueDims(w_in);
    if (w_dims.size() != 4 || w_dims[0] <= 0 || w_dims[1] <= 0 || w_dims[2] < 1 || w_dims[3] < 1 ||
        (w_dims[2] == 1 && w_dims[3] == 1)) {
        return false;
    }
    const int64_t oc = w_dims[0];
    const int64_t ic = w_dims[1];
    const int64_t ph = w_dims[2];
    const int64_t pw = w_dims[3];

    ::pir::Value x_scale, x_zp, w_scale, w_zp, out_scale, out_zp;
    if (!is_int8) {
        if (!IsFloatOrHalf(compute_dtype) || ValueDtype(x_in) != compute_dtype || out_dtype != compute_dtype) {
            return false;
        }
        if (bias && (!IsFloatOrHalf(ValueDtype(bias)) || ValueDims(bias) != std::vector<int64_t>{ oc })) {
            return false;
        }
    } else {
        if (conv->num_operands() != 9U || !compute_dtype.isa<::pir::Int8Type>() ||
            !ValueDtype(x_in).isa<::pir::Int8Type>() ||
            (!out_dtype.isa<::pir::Int8Type>() && !IsFloatOrHalf(out_dtype))) {
            return false;
        }
        if (bias && (!ValueDtype(bias).isa<::pir::Float32Type>() || ValueDims(bias) != std::vector<int64_t>{ oc })) {
            return false;
        }
        x_scale   = conv->operand_source(3);
        x_zp      = conv->operand_source(4);
        w_scale   = conv->operand_source(5);
        w_zp      = conv->operand_source(6);
        out_scale = conv->operand_source(7);
        out_zp    = conv->operand_source(8);

        const auto valid_qpair = [&](::pir::Value s, ::pir::Value z, bool allow_per_channel, bool require_zero_zp) {
            if (!s || !z || !constants.IsInitializer(s) || !constants.IsInitializer(z)) {
                return false;
            }
            if (!ValueDtype(s).isa<::pir::Float32Type>() || !ValueDtype(z).isa<::pir::Int8Type>()) {
                return false;
            }
            const auto sd = ValueDims(s);
            const auto zd = ValueDims(z);
            const auto dim_ok = [&](const std::vector<int64_t> & d) {
                if (d.empty() || (d.size() == 1 && d[0] == 1)) {
                    return true;
                }
                return allow_per_channel && d.size() == 1 && d[0] == oc;
            };
            if (!dim_ok(sd) || !dim_ok(zd) || sd != zd) {
                return false;
            }
            const auto sv = constants.Read(s);
            const auto zv = constants.Read(z);
            if (sv.empty() || sv.size() != zv.size()) {
                return false;
            }
            if (!std::all_of(sv.begin(), sv.end(), [](double v) { return std::isfinite(v) && v > 0.0; })) {
                return false;
            }
            if (require_zero_zp && !std::all_of(zv.begin(), zv.end(), [](double v) { return v == 0.0; })) {
                return false;
            }
            return true;
        };

        if (!valid_qpair(x_scale, x_zp, /*allow_per_channel=*/false, /*require_zero_zp=*/false) ||
            !valid_qpair(w_scale, w_zp, /*allow_per_channel=*/true, /*require_zero_zp=*/true)) {
            return false;
        }
        if (out_dtype.isa<::pir::Int8Type>()) {
            if (!valid_qpair(out_scale, out_zp, /*allow_per_channel=*/false, /*require_zero_zp=*/false)) {
                return false;
            }
        } else if (out_scale || out_zp) {
            return false;
        }
    }

    const auto strides = ReadIntegerArrayAttr(conv->attribute("strides"));
    if (!strides || *strides != std::vector<int64_t>{ ph, pw }) {
        return false;
    }
    if (const auto dilations = ReadIntegerArrayAttr(conv->attribute("dilations"))) {
        if (*dilations != std::vector<int64_t>{ 1, 1 }) {
            return false;
        }
    }
    if (const auto pads = ReadIntegerArrayAttr(conv->attribute("paddings"))) {
        if (!std::all_of(pads->begin(), pads->end(), [](int64_t p) { return p == 0; })) {
            return false;
        }
    }
    if (const auto pads = ReadIntegerArrayAttr(conv->attribute("pads"))) {
        if (!std::all_of(pads->begin(), pads->end(), [](int64_t p) { return p == 0; })) {
            return false;
        }
    }

    // Require proven exact divisibility on both spatial axes (static or
    // symbolic). Unproven dynamic Conv2d may legally truncate remainder pixels
    // and must remain pd_op.conv2d.
    const auto x_dims = ValueDims(x_in);
    if (x_dims.size() != 4 || x_dims[0] == 0) {
        return false;
    }
    if (!HasProvenDivisibleSpatialDim(x_in, 1, ph, shape_analysis) ||
        !HasProvenDivisibleSpatialDim(x_in, 2, pw, shape_analysis)) {
        return false;
    }

    // Inspect downstream token-flatten pattern before materializing any constants.
    std::string                     output_format       = "NHWC";
    ::pir::Operation *              replace_anchor      = conv;
    bool                            emit_trailing_trans = false;
    std::vector<::pir::Operation *> downstream_ops;

    if (IsSingleInternalUse(conv->result(0), outputs)) {
        ::pir::Operation * user = conv->result(0).use_begin()->owner();
        if (user && user->GetParent() == &block && user->num_results() == 1) {
            const ::pir::Value conv_out = conv->result(0);
            const auto         c_dims   = ValueDims(conv_out);
            if (IsNamed(user, "pd_op.reshape") && user->num_operands() >= 1) {
                const ::pir::Value r_out   = user->result(0);
                const auto         r_dims  = ValueDims(r_out);
                const auto         r_shape = ReadIntegerArrayAttr(user->attribute("shape"));
                const bool         explicit_nlc =
                    (r_shape && r_shape->size() == 3 && (*r_shape)[0] == 0 && (*r_shape)[1] == -1 &&
                     (*r_shape)[2] == oc);
                const bool static_nlc = (r_dims.size() == 3 && c_dims[0] > 0 && r_dims[0] == c_dims[0] &&
                                         c_dims[1] > 0 && c_dims[2] > 0 && r_dims[1] == c_dims[1] * c_dims[2] &&
                                         r_dims[2] == oc);
                const bool sym_nlc =
                    (r_dims.size() == 3 && r_dims[2] == oc &&
                     SameStaticOrSymbolicDim(conv_out, 0, r_out, 0, shape_analysis) && shape_analysis != nullptr &&
                     const_cast<::pir::ShapeConstraintIRAnalysis *>(shape_analysis)
                         ->IsProductEqual(conv_out, { 1, 2 }, r_out, { 1 }));

                const bool explicit_lc =
                    (r_shape && r_shape->size() == 2 && (*r_shape)[0] == -1 && (*r_shape)[1] == oc);
                const bool static_lc = (r_dims.size() == 2 && c_dims[0] > 0 && c_dims[1] > 0 && c_dims[2] > 0 &&
                                        r_dims[0] == c_dims[0] * c_dims[1] * c_dims[2] && r_dims[1] == oc);
                const bool sym_lc =
                    (r_dims.size() == 2 && r_dims[1] == oc && shape_analysis != nullptr &&
                     const_cast<::pir::ShapeConstraintIRAnalysis *>(shape_analysis)
                         ->IsProductEqual(conv_out, { 0, 1, 2 }, r_out, { 0 }));

                if (r_dims.size() == 3 && r_dims[2] == oc && (static_nlc || explicit_nlc || sym_nlc)) {
                    output_format  = "NLC";
                    replace_anchor = user;
                    downstream_ops.push_back(user);
                } else if (r_dims.size() == 2 && r_dims[1] == oc && (static_lc || explicit_lc || sym_lc)) {
                    output_format  = "LC";
                    replace_anchor = user;
                    downstream_ops.push_back(user);
                }
            } else if (IsNamed(user, "pd_op.transpose") && user->num_operands() == 1) {
                const auto p1 = ReadIntegerArrayAttr(user->attribute("perm"));
                if (p1 && *p1 == std::vector<int64_t>{ 0, 3, 1, 2 } && IsSingleInternalUse(user->result(0), outputs)) {
                    ::pir::Operation * r = user->result(0).use_begin()->owner();
                    if (IsNamed(r, "pd_op.reshape") && r->GetParent() == &block && r->num_results() == 1) {
                        const ::pir::Value r_out   = r->result(0);
                        const auto         r_dims  = ValueDims(r_out);
                        const auto         r_shape = ReadIntegerArrayAttr(r->attribute("shape"));
                        const bool         explicit_ncl =
                            (r_shape && r_shape->size() == 3 && (*r_shape)[0] == 0 && (*r_shape)[1] == oc &&
                             (*r_shape)[2] == -1);
                        const bool static_ncl =
                            (r_dims.size() == 3 && c_dims[0] > 0 && r_dims[0] == c_dims[0] && r_dims[1] == oc &&
                             c_dims[1] > 0 && c_dims[2] > 0 && r_dims[2] == c_dims[1] * c_dims[2]);
                        const bool sym_ncl =
                            (r_dims.size() == 3 && r_dims[1] == oc &&
                             SameStaticOrSymbolicDim(conv_out, 0, r_out, 0, shape_analysis) &&
                             shape_analysis != nullptr &&
                             const_cast<::pir::ShapeConstraintIRAnalysis *>(shape_analysis)
                                 ->IsProductEqual(conv_out, { 1, 2 }, r_out, { 2 }));
                        if (r_dims.size() == 3 && r_dims[1] == oc && (static_ncl || explicit_ncl || sym_ncl)) {
                            // Check for trailing Transpose([0, 2, 1]) -> [N, P, Cout]
                            if (IsSingleInternalUse(r_out, outputs)) {
                                ::pir::Operation * t2 = r_out.use_begin()->owner();
                                const auto         p2 = IsNamed(t2, "pd_op.transpose") ?
                                                            ReadIntegerArrayAttr(t2->attribute("perm")) :
                                                            std::nullopt;
                                if (t2 && t2->GetParent() == &block && p2 && *p2 == std::vector<int64_t>{ 0, 2, 1 }) {
                                    output_format  = "NLC";
                                    replace_anchor = t2;
                                    downstream_ops = { t2, r, user };
                                }
                            }
                            if (downstream_ops.empty()) {
                                // ViT/Swin FP32 post-ORT case: Conv(NHWC)->Transpose[0,3,1,2]->Reshape[N,C,P]
                                // simplifies to PatchEmbed("NLC")->Transpose[0,2,1].
                                output_format       = "NLC";
                                replace_anchor      = r;
                                emit_trailing_trans = true;
                                downstream_ops      = { r, user };
                            }
                        }
                    }
                }
            }
        }
    }

    // Pure read-only upstream plan + profitability gate before mutating IR or
    // registering constants.
    const bool                      has_downstream_flatten = !downstream_ops.empty();
    ::pir::Operation *              pe                     = nullptr;
    std::vector<::pir::Operation *> upstream_cleanup;

    if (!is_int8) {
        auto       up                      = PlanUpstream(x_in, data_format, ic, compute_dtype, block, outputs, constants);
        const bool absorbed_layout_or_norm = (up.data_format != data_format) || up.absorbed_u8_norm;
        if (!absorbed_layout_or_norm && !has_downstream_flatten && ic >= 8) {
            return false;
        }
        pe = BuildPatchEmbedOp(replace_anchor, block, up.x, w_in, bias, { ph, pw }, {},
                               /*temporal_repeat=*/1, up.data_format, "OIHW", output_format, out_dtype, up.norm_scale,
                               up.norm_bias);
        upstream_cleanup = std::move(up.ops_to_cleanup);
    } else {
        auto       up = PlanInt8Upstream(x_in, data_format, x_scale, x_zp, block, outputs, constants);
        const bool absorbed_layout_or_quant = (up.data_format != data_format) || up.absorbed_quant;
        if (!absorbed_layout_or_quant && !has_downstream_flatten && ic >= 8) {
            return false;
        }
        pe = BuildPatchEmbedOp(replace_anchor, block, up.x, w_in, bias, { ph, pw }, {},
                               /*temporal_repeat=*/1, up.data_format, "OIHW", output_format, out_dtype, {}, {}, "int8",
                               x_scale, x_zp, w_scale, w_zp, out_scale, out_zp);
        upstream_cleanup = std::move(up.ops_to_cleanup);
    }
    ::pir::Value replacement = pe->result(0);
    if (emit_trailing_trans) {
        auto *              ctx = conv->ir_context();
        ::pir::AttributeMap t_attrs;
        t_attrs["perm"] = MakeInt64ArrayAttr(ctx, { 0, 2, 1 });
        auto * trans    = CreateOpBefore(replace_anchor, block, "pd_op.transpose", { replacement }, t_attrs,
                                         replace_anchor->result(0).type());
        replacement     = trans->result(0);
    }
    CopySourceProvenance(conv->result(0), pe->result(0));
    ReplaceValueAndOutputs(replace_anchor->result(0), replacement, outputs);

    for (auto * dop : downstream_ops) {
        EraseIfDead(dop, outputs);
    }
    EraseIfDead(conv, outputs);
    for (auto * uop : upstream_cleanup) {
        EraseIfDead(uop, outputs);
    }
    return true;
}

// ============================================================================
// Pattern 2: Merged-Patch MatMul (MiniCPM-o-5.5, Qwen3.5-0.8B, and general
// NHWC block-merge / Z-order / temporal-repeat linear patch embedding)
// ============================================================================
bool NormalizeWeightToOithw(::pir::Value                      rhs,
                            bool                              trans_b,
                            bool                              inner_chw,
                            int64_t                           oc,
                            int64_t                           ic,
                            int64_t                           temporal_repeat,
                            int64_t                           ph,
                            int64_t                           pw,
                            ::pir::Block &                    block,
                            TensorDataContext &               constants,
                            ::pir::Value *                    out_weight,
                            std::vector<::pir::Operation *> * weight_ops) {
    // Fast path: rhs is a reshape of an existing OIHW/OITHW initializer with transB=true & CHW inner order.
    if (trans_b && inner_chw && !constants.IsInitializer(rhs)) {
        auto * r = rhs.defining_op();
        if (IsNamed(r, "pd_op.reshape") && r->GetParent() == &block && r->num_operands() >= 1 &&
            constants.IsInitializer(r->operand_source(0))) {
            const ::pir::Value orig = r->operand_source(0);
            const auto         dims = ValueDims(orig);
            const std::vector<int64_t> want =
                temporal_repeat == 1 ? std::vector<int64_t>{ oc, ic, ph, pw } :
                                       std::vector<int64_t>{ oc, ic, temporal_repeat, ph, pw };
            if (dims == want) {
                *out_weight = orig;
                weight_ops->push_back(r);
                return true;
            }
        }
    }

    ::pir::Value src_val = rhs;
    if (!constants.IsInitializer(src_val)) {
        auto * r = src_val.defining_op();
        if (IsNamed(r, "pd_op.reshape") && r->GetParent() == &block && r->num_operands() >= 1 &&
            constants.IsInitializer(r->operand_source(0))) {
            src_val = r->operand_source(0);
            weight_ops->push_back(r);
        } else {
            return false;
        }
    }
    const auto raw = constants.Find(src_val);
    if (!raw) {
        return false;
    }
    const ::pir::Type dtype      = ValueDtype(src_val);
    const size_t      elem_bytes = dtype.isa<::pir::Float16Type>() ? 2U : 4U;
    const int64_t     k          = ic * temporal_repeat * ph * pw;
    const size_t      total      = static_cast<size_t>(oc) * static_cast<size_t>(k);
    if (raw->size() != total * elem_bytes) {
        return false;
    }

    std::vector<uint8_t> out_bytes(raw->size());
    if (trans_b && inner_chw) {
        // Logical [oc, ic, (T,) ph, pw] is already identical in memory!
        std::memcpy(out_bytes.data(), raw->data(), raw->size());
    } else {
        // Source is [oc, k] if trans_b else [k, oc].
        // Inner k order is either CHW: ((c*T + t)*ph + kh)*pw + kw
        // or HWC (only when T==1): (kh*pw + kw)*ic + c.
        for (int64_t o = 0; o < oc; ++o) {
            for (int64_t c = 0; c < ic; ++c) {
                for (int64_t t = 0; t < temporal_repeat; ++t) {
                    for (int64_t kh = 0; kh < ph; ++kh) {
                        for (int64_t kw = 0; kw < pw; ++kw) {
                            const int64_t dst_k   = ((c * temporal_repeat + t) * ph + kh) * pw + kw;
                            const int64_t src_k   = inner_chw ? dst_k : ((kh * pw + kw) * ic + c);
                            const size_t  src_idx = trans_b ? (static_cast<size_t>(o) * static_cast<size_t>(k) +
                                                              static_cast<size_t>(src_k)) :
                                                              (static_cast<size_t>(src_k) * static_cast<size_t>(oc) +
                                                               static_cast<size_t>(o));
                            const size_t  dst_idx =
                                static_cast<size_t>(o) * static_cast<size_t>(k) + static_cast<size_t>(dst_k);
                            std::memcpy(out_bytes.data() + dst_idx * elem_bytes,
                                        raw->data() + src_idx * elem_bytes, elem_bytes);
                        }
                    }
                }
            }
        }
    }

    auto * ctx = ::pir::IrContext::Instance();
    const std::vector<int64_t> target_dims =
        temporal_repeat == 1 ? std::vector<int64_t>{ oc, ic, ph, pw } :
                               std::vector<int64_t>{ oc, ic, temporal_repeat, ph, pw };
    auto type   = DenseTensorType::get(ctx, dtype, ::common::make_ddim(target_dims));
    *out_weight = constants.RegisterConstant(block, type, std::move(out_bytes), "patch_embed_weight");
    return true;
}

// Read-only feasibility check for folding static temporal_repeat > 1 weights
// [Cout, C, T, Ph, Pw] along T into [Cout, C, Ph, Pw] before rewriting IR.
// If any folded element overflows target compute dtype, keep the original chain.
bool CanFoldTemporalRepeatWeight(::pir::Value              rhs,
                                 bool                      trans_b,
                                 bool                      inner_chw,
                                 int64_t                   oc,
                                 int64_t                   ic,
                                 int64_t                   temporal_repeat,
                                 int64_t                   ph,
                                 int64_t                   pw,
                                 const TensorDataContext & constants) {
    if (temporal_repeat <= 1) {
        return true;
    }
    ::pir::Value src_val = rhs;
    if (!constants.IsInitializer(src_val)) {
        auto * r = src_val.defining_op();
        if (IsNamed(r, "pd_op.reshape") && r->num_operands() >= 1 && constants.IsInitializer(r->operand_source(0))) {
            src_val = r->operand_source(0);
        } else {
            return false;
        }
    }
    const auto raw = constants.Find(src_val);
    if (!raw) {
        return false;
    }
    const ::pir::Type dtype      = ValueDtype(src_val);
    const bool        is_fp16    = dtype.isa<::pir::Float16Type>();
    const size_t      elem_bytes = is_fp16 ? sizeof(::phi::dtype::float16) : sizeof(float);
    const int64_t     area       = ph * pw;
    const int64_t     k          = ic * temporal_repeat * area;
    const size_t      total      = static_cast<size_t>(oc) * static_cast<size_t>(k);
    if (raw->size() != total * elem_bytes) {
        return false;
    }
    for (int64_t o = 0; o < oc; ++o) {
        for (int64_t c = 0; c < ic; ++c) {
            for (int64_t kh = 0; kh < ph; ++kh) {
                for (int64_t kw = 0; kw < pw; ++kw) {
                    float acc = 0.0f;
                    for (int64_t t = 0; t < temporal_repeat; ++t) {
                        const int64_t src_k =
                            inner_chw ? (((c * temporal_repeat + t) * ph + kh) * pw + kw) : ((kh * pw + kw) * ic + c);
                        const size_t src_idx =
                            trans_b ? (static_cast<size_t>(o) * static_cast<size_t>(k) + static_cast<size_t>(src_k)) :
                                      (static_cast<size_t>(src_k) * static_cast<size_t>(oc) + static_cast<size_t>(o));
                        if (is_fp16) {
                            ::phi::dtype::float16 h;
                            std::memcpy(&h, raw->data() + src_idx * sizeof(h), sizeof(h));
                            acc += static_cast<float>(h);
                        } else {
                            float f;
                            std::memcpy(&f, raw->data() + src_idx * sizeof(f), sizeof(f));
                            acc += f;
                        }
                    }
                    const float folded = RoundCompute(acc, is_fp16);
                    if (!std::isfinite(folded)) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

bool TryFuseMatmulPatchEmbed(::pir::Operation *          mm,
                             ::pir::Block &              block,
                             std::vector<::pir::Value> * outputs,
                             TensorDataContext &         constants) {
    if (!IsNamed(mm, "pd_op.matmul") || mm->num_operands() < 2 || mm->num_results() != 1) {
        return false;
    }
    if (ReadStrAttr(mm, "precision", "float") != "float" || ReadBoolAttr(mm, "transA", false) ||
        HasActiveActivation(mm)) {
        return false;
    }
    const bool trans_b = ReadBoolAttr(mm, "transB", false);

    const ::pir::Value lhs  = mm->operand_source(0);
    const ::pir::Value rhs  = mm->operand_source(1);
    const ::pir::Value bias = mm->num_operands() > 2 ? mm->operand_source(2) : ::pir::Value{};
    if (!lhs || !rhs) {
        return false;
    }
    const ::pir::Type compute_dtype = ValueDtype(rhs);
    if (!IsFloatOrHalf(compute_dtype) || ValueDtype(lhs) != compute_dtype ||
        ValueDtype(mm->result(0)) != compute_dtype) {
        return false;
    }
    const auto lhs_dims = ValueDims(lhs);
    const auto rhs_dims = ValueDims(rhs);
    if (lhs_dims.size() != 2 || rhs_dims.size() != 2) {
        return false;
    }
    const int64_t k_total = trans_b ? rhs_dims[1] : rhs_dims[0];
    const int64_t oc      = trans_b ? rhs_dims[0] : rhs_dims[1];
    if (k_total <= 0 || oc <= 0 || lhs_dims[1] != k_total) {
        return false;
    }
    if (bias && (!IsFloatOrHalf(ValueDtype(bias)) || ValueDims(bias) != std::vector<int64_t>{ oc })) {
        return false;
    }

    // Walk backwards from lhs: [-1, k_total]
    std::vector<::pir::Operation *> chain_ops;
    ::pir::Value                    cur = lhs;
    if (!IsSingleInternalUse(cur, outputs)) {
        return false;
    }
    auto * final_reshape = cur.defining_op();
    if (!IsNamed(final_reshape, "pd_op.reshape") || final_reshape->GetParent() != &block ||
        final_reshape->num_operands() < 1) {
        return false;
    }
    chain_ops.push_back(final_reshape);
    cur = final_reshape->operand_source(0);

    // Optional Step A: Temporal repeat Concat(%v, %v, ..., axis=1) (e.g., Qwen3.5 T=2).
    int64_t temporal_repeat = 1;
    if (IsSingleInternalUse(cur, outputs) && IsNamed(cur.defining_op(), "pd_op.concat")) {
        auto * concat = cur.defining_op();
        if (concat->GetParent() != &block || concat->num_operands() < 2) {
            return false;
        }
        const ::pir::Value first = concat->operand_source(0);
        const auto         fdims = ValueDims(first);
        if (fdims.size() != 2 || fdims[1] <= 0) {
            return false;
        }
        int64_t axis = ReadIntAttr(concat, "axis", 0);
        if (axis < 0) {
            axis += 2;
        }
        if (axis != 1) {
            return false;
        }
        for (uint32_t i = 1; i < concat->num_operands(); ++i) {
            if (concat->operand_source(i) != first) {
                return false;
            }
        }
        // `first` must be used ONLY by this Concat (use_count == T) and not exported.
        if (first.use_count() != concat->num_operands() || IsGraphOutput(first, outputs)) {
            return false;
        }
        auto * pre_concat_reshape = first.defining_op();
        if (!IsNamed(pre_concat_reshape, "pd_op.reshape") || pre_concat_reshape->GetParent() != &block ||
            pre_concat_reshape->num_operands() < 1) {
            return false;
        }
        temporal_repeat = static_cast<int64_t>(concat->num_operands());
        chain_ops.push_back(concat);
        chain_ops.push_back(pre_concat_reshape);
        cur = pre_concat_reshape->operand_source(0);
    }

    // Optional Step B: Intra-block Z-order sub-merge (e.g., MiniCPM 4x4 -> 2x2x2x2).
    // Shape: [-1, mh0, mh1, mw0, mw1, K_patch] -> Transpose([0, 1, 3, 2, 4, 5])
    std::vector<int64_t> z_merge_factors;
    if (temporal_repeat == 1 && IsSingleInternalUse(cur, outputs) && IsNamed(cur.defining_op(), "pd_op.transpose")) {
        auto * t_z = cur.defining_op();
        const auto p_z = ReadIntegerArrayAttr(t_z->attribute("perm"));
        if (t_z->GetParent() == &block && p_z && *p_z == std::vector<int64_t>{ 0, 1, 3, 2, 4, 5 }) {
            const ::pir::Value r_z_val = t_z->operand_source(0);
            if (!IsSingleInternalUse(r_z_val, outputs) || !IsNamed(r_z_val.defining_op(), "pd_op.reshape")) {
                return false;
            }
            auto *     r_z    = r_z_val.defining_op();
            const auto r_dims = ValueDims(r_z_val);
            if (r_z->GetParent() != &block || r_dims.size() != 6 || r_dims[1] < 2 || r_dims[2] < 2 || r_dims[3] < 2 ||
                r_dims[4] < 2 || r_dims[5] != k_total) {
                return false;
            }
            z_merge_factors = { r_dims[1], r_dims[3], r_dims[2], r_dims[4] };
            chain_ops.push_back(t_z);
            chain_ops.push_back(r_z);
            cur = r_z->operand_source(0);
        }
    }

    // Core Step C: 7D block-patchify Transpose on [N*Hb, Mh, Ph, Wb, Mw, Pw, C]
    if (!IsSingleInternalUse(cur, outputs) || !IsNamed(cur.defining_op(), "pd_op.transpose")) {
        return false;
    }
    auto *     t_patch = cur.defining_op();
    const auto p_patch = ReadIntegerArrayAttr(t_patch->attribute("perm"));
    if (t_patch->GetParent() != &block || !p_patch) {
        return false;
    }
    const bool inner_chw = (*p_patch == std::vector<int64_t>{ 0, 3, 1, 4, 6, 2, 5 });
    const bool inner_hwc = (*p_patch == std::vector<int64_t>{ 0, 3, 1, 4, 2, 5, 6 });
    if (!inner_chw && !(inner_hwc && temporal_repeat == 1)) {
        return false;
    }
    chain_ops.push_back(t_patch);

    const ::pir::Value split7_val = t_patch->operand_source(0);
    if (!IsSingleInternalUse(split7_val, outputs) || !IsNamed(split7_val.defining_op(), "pd_op.reshape")) {
        return false;
    }
    auto *     r7     = split7_val.defining_op();
    const auto dims7  = ValueDims(split7_val);
    if (r7->GetParent() != &block || dims7.size() != 7) {
        return false;
    }
    const int64_t mh = dims7[1];
    const int64_t ph = dims7[2];
    const int64_t mw = dims7[4];
    const int64_t pw = dims7[5];
    const int64_t ic = dims7[6];
    if (mh < 1 || mw < 1 || ph < 1 || pw < 1 || ic < 1) {
        return false;
    }
    if (ic * temporal_repeat * ph * pw != k_total) {
        return false;
    }
    // If temporal_repeat > 1, pre_concat_reshape must have grouped exactly [P*C, Ph*Pw].
    if (temporal_repeat > 1) {
        const auto pre_dims = ValueDims(chain_ops[2]->result(0));
        if (pre_dims.size() != 2 || pre_dims[1] != ph * pw) {
            return false;
        }
    }
    std::vector<int64_t> merge_factors;
    if (!z_merge_factors.empty()) {
        if (z_merge_factors[0] * z_merge_factors[2] != mh || z_merge_factors[1] * z_merge_factors[3] != mw) {
            return false;
        }
        merge_factors = z_merge_factors;
    } else if (mh > 1 || mw > 1) {
        merge_factors = { mh, mw };
    }

    // Trace r7's input back to the 4D NHWC tensor [N, H, W, C]:
    //   Form 1 (static canonicalized): directly 4D [N, H, W, C] with
    //     dims7[0] * mh * ph == N * H && dims7[3] * mw * pw == W.
    //   Form 2 (dynamic/unfolded): intermediate 4D Reshape([d0, mh*ph, d2, C])
    //     from [N, H, W, C] with r7.shape == [0|d0, mh, ph, -1|wb, mw, pw, C].
    ::pir::Value x_nhwc;
    const ::pir::Value r7_in = r7->operand_source(0);
    const auto         r7_in_dims = ValueDims(r7_in);
    if (r7_in_dims.size() != 4 || r7_in_dims[3] != ic) {
        return false;
    }
    const auto r7_shape_attr = ReadIntegerArrayAttr(r7->attribute("shape"));

    // Try Form 2 first when r7_in is a single-use Reshape([-1|N*Hb, mh*ph, 0|W, C]).
    bool matched_form = false;
    if (r7_in_dims[1] == mh * ph && IsSingleInternalUse(r7_in, outputs) && IsNamed(r7_in.defining_op(), "pd_op.reshape")) {
        auto *     r4     = r7_in.defining_op();
        const auto x4     = r4->operand_source(0);
        const auto x4dims = ValueDims(x4);
        const auto r4_shape_attr = ReadIntegerArrayAttr(r4->attribute("shape"));
        if (r4->GetParent() == &block && x4dims.size() == 4 && x4dims[3] == ic && r4_shape_attr &&
            r4_shape_attr->size() == 4 && (*r4_shape_attr)[1] == mh * ph && (*r4_shape_attr)[3] == ic &&
            ((*r4_shape_attr)[2] == 0 || (x4dims[2] > 0 && (*r4_shape_attr)[2] == x4dims[2])) &&
            r7_shape_attr && r7_shape_attr->size() == 7 && (*r7_shape_attr)[1] == mh && (*r7_shape_attr)[2] == ph &&
            (*r7_shape_attr)[4] == mw && (*r7_shape_attr)[5] == pw && (*r7_shape_attr)[6] == ic &&
            ((*r7_shape_attr)[0] == 0 || (r7_in_dims[0] > 0 && (*r7_shape_attr)[0] == r7_in_dims[0]))) {
            // Verify static divisibility when H/W are known.
            if ((x4dims[1] < 0 || (x4dims[1] > 0 && (x4dims[1] % (mh * ph)) == 0)) &&
                (x4dims[2] < 0 || (x4dims[2] > 0 && (x4dims[2] % (mw * pw)) == 0))) {
                chain_ops.push_back(r7);
                chain_ops.push_back(r4);
                x_nhwc       = x4;
                matched_form = true;
            }
        }
    }
    // Try Form 1: static single-Reshape [N, H, W, C] -> [N*Hb, Mh, Ph, Wb, Mw, Pw, C].
    if (!matched_form && r7_in_dims[0] > 0 && r7_in_dims[1] > 0 && r7_in_dims[2] > 0 && dims7[0] > 0 &&
        dims7[3] > 0 && (r7_in_dims[1] % (mh * ph)) == 0 && (r7_in_dims[2] % (mw * pw)) == 0 &&
        dims7[0] == r7_in_dims[0] * (r7_in_dims[1] / (mh * ph)) && dims7[3] == r7_in_dims[2] / (mw * pw)) {
        chain_ops.push_back(r7);
        x_nhwc       = r7_in;
        matched_form = true;
    }
    if (!matched_form) {
        return false;
    }

    // Verify temporal_repeat > 1 weights fold finitely BEFORE mutating IR or
    // registering any constants (otherwise keep the original MatMul chain).
    if (!CanFoldTemporalRepeatWeight(rhs, trans_b, inner_chw, oc, ic, temporal_repeat, ph, pw, constants)) {
        return false;
    }

    // Plan upstream absorption before registering any constants.
    auto up = PlanUpstream(x_nhwc, "NHWC", ic, compute_dtype, block, outputs, constants);

    // Normalize weight to OIHW / OITHW.
    ::pir::Value                    norm_weight;
    std::vector<::pir::Operation *> weight_ops;
    if (!NormalizeWeightToOithw(rhs, trans_b, inner_chw, oc, ic, temporal_repeat, ph, pw, block, constants,
                                &norm_weight, &weight_ops)) {
        return false;
    }

    const std::string weight_format = (temporal_repeat > 1) ? "OITHW" : "OIHW";
    auto * pe = BuildPatchEmbedOp(mm, block, up.x, norm_weight, bias, { ph, pw }, merge_factors, temporal_repeat,
                                  up.data_format, weight_format, "LC", compute_dtype, up.norm_scale, up.norm_bias);
    CopySourceProvenance(mm->result(0), pe->result(0));
    ReplaceValueAndOutputs(mm->result(0), pe->result(0), outputs);

    EraseIfDead(mm, outputs);
    for (auto * op : chain_ops) {
        EraseIfDead(op, outputs);
    }
    for (auto * op : weight_ops) {
        EraseIfDead(op, outputs);
    }
    for (auto * op : up.ops_to_cleanup) {
        EraseIfDead(op, outputs);
    }
    return true;
}

class PatchEmbedFusionPass final : public ::pir::Pass {
  public:
    explicit PatchEmbedFusionPass(int64_t * fused_count = nullptr) :
        Pass("patch_embed_fusion_pass", /*opt_level=*/2),
        fused_count_(fused_count) {}

    bool CanApplyOn(::pir::Operation * op) const override { return op->isa<::pir::ModuleOp>(); }

    void Run(::pir::Operation * op) override {
        auto * constants = ::pir::GraphTensors(*this);
        if (constants == nullptr) {
            return;
        }
        auto & block   = op->dyn_cast<::pir::ModuleOp>().block();
        auto * outputs = ::pir::GraphOutputs(*this);
        auto * program = op->GetParentProgram();
        const ::pir::ShapeConstraintIRAnalysis * shape_analysis =
            program ? &::pir::ShapeAnalysisManager::Instance().Get(program) : nullptr;

        std::vector<::pir::Operation *> candidates;
        for (auto & candidate : block) {
            if (candidate.name() == "pd_op.conv2d" || candidate.name() == "pd_op.matmul") {
                candidates.push_back(&candidate);
            }
        }
        int64_t count = 0;
        for (auto * candidate : candidates) {
            if (!candidate || !candidate->GetParent()) {
                continue;
            }
            const bool fused = candidate->name() == "pd_op.conv2d" ?
                                   TryFuseConv2dPatchEmbed(candidate, block, outputs, *constants, shape_analysis) :
                                   TryFuseMatmulPatchEmbed(candidate, block, outputs, *constants);
            if (fused) {
                ++count;
            }
        }
        if (fused_count_ != nullptr) {
            *fused_count_ += count;
        }
    }

  private:
    int64_t * fused_count_{ nullptr };
};

}  // namespace

std::unique_ptr<::pir::Pass> CreatePatchEmbedFusionPass(int64_t * fused_count) {
    return std::make_unique<PatchEmbedFusionPass>(fused_count);
}

}  // namespace pir

REGISTER_IR_PASS(patch_embed_fusion_pass, pir::PatchEmbedFusionPass);
