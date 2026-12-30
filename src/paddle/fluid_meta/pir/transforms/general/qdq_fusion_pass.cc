// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "paddle/common/conv_transpose_quantization.h"
#include "paddle/common/conv_quantization.h"
#include "paddle/common/pointwise_quantization.h"
#include "paddle/fluid_meta/pir/transforms/general/clip_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/phi_meta/core/dim_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using qdq::ValidateQuantization;
using qdq::IsIdentityRoundTrip;
using qdq::WithDtype;
using qdq::IsPerTensorBoundary;
using qdq::InsertQdqBefore;

bool IsOutput(::pir::Value value, const std::vector<::pir::Value> * outputs) {
    return outputs && std::find(outputs->begin(), outputs->end(), value) != outputs->end();
}

bool IsSourceProvenance(std::string_view key) {
    return key == "source_name" || key == "source_domain" || key == "source_opset";
}

}  // namespace

Operation * DenseRealOutput(Operation * compute, const std::vector<Value> * outputs) {
    const auto real = compute->result(0);
    if (!ValueDtype(real).isa<Float32Type>() || real.use_count() != 1 || IsOutput(real, outputs)) return compute;
    auto * cast = real.first_use().owner();
    return IsNamed(cast, "pd_op.cast") && cast->num_operands() == 1 && cast->num_results() == 1 &&
           ValueDtype(cast->result(0)).isa<Float16Type>() && ValueDims(cast->result(0)) == ValueDims(real) ? cast : compute;
}

float MaxDynamicActivationScale(const Operation * quantizer) {
    constexpr float max_float = std::numeric_limits<float>::max();
    // The DQL with a scale floor can compute the full range in double before division by 255.
    const float full_range = static_cast<float>(2.0 * max_float / 255.0);
    if (!quantizer) return full_range;
    const auto floor = quantizer->attribute<FloatAttribute>("min_scale");
    return floor && floor.data() > 0.f ? std::max(full_range, floor.data()) : max_float / 255.f;
}

bool EvaluateBias(::pir::Value                bias,
                  const TensorDataContext & constants,
                  ::pir::Value *              direct,
                  std::vector<float> *        folded,
                  bool                        allow_extended_dq) {
    (void)allow_extended_dq;
    if (!bias) {
        return true;
    }
    if (ValueDtype(bias).isa<::pir::Float32Type>() && constants.IsInitializer(bias)) {
        *direct = bias;
        return true;
    }
    ::pir::Value source = bias;
    bool squeezed_vector = false;
    if (auto * view = bias.defining_op();
        (IsNamed(view, "pd_op.squeeze") || IsNamed(view, "pd_op.reshape")) && view->num_operands() >= 1 &&
        view->operand_source(0) && ValueDims(bias).size() == 1 && ValueDims(bias)[0] > 0) {
        const auto inner = view->operand_source(0);
        const auto inner_dims = ValueDims(inner);
        if (!inner_dims.empty() && inner_dims.back() == ValueDims(bias)[0] &&
            std::all_of(inner_dims.begin(), inner_dims.end() - 1, [](int64_t d) { return d == 1; })) {
            source = inner;
            squeezed_vector = true;
        }
    }
    auto *              dq = source.defining_op();
    std::vector<double> values;
    if (IsNamed(dq, "pd_op.dequantize_linear")) {
        if (dq->num_operands() != 3) {
            return false;
        }
        values      = constants.Read(dq->operand_source(0));
        auto scales = constants.Read(dq->operand_source(1));
        auto zps    = constants.Read(dq->operand_source(2));
        if (values.empty() || scales.empty() || zps.empty()) {
            return false;
        }
        const auto dtype = ValueDtype(dq->operand_source(0));
        const auto scale_dtype = ValueDtype(dq->operand_source(1));
        if ((!dtype.isa<::pir::Int32Type>() && !dtype.isa<::pir::Int8Type>() &&
             !dtype.isa<::pir::UInt8Type>() && !dtype.isa<::pir::Int16Type>()) ||
            ValueDtype(dq->operand_source(2)) != dtype ||
            (!scale_dtype.isa<::pir::Float32Type>() && !scale_dtype.isa<::pir::Float16Type>())) {
            throw std::invalid_argument("bias DQ storage or scale dtype is unsupported by this consumer");
        }
        const auto source_dims = ValueDims(source);
        if ((scales.size() != 1 && scales.size() != values.size()) || scales.size() != zps.size() ||
            (!squeezed_vector && source_dims.size() != 1)) {
            throw std::invalid_argument("bias DQ broadcast must be scalar or channel vector");
        }
        const auto quantize_type = paddle::dialect::QuantizationType(dq);
        if (quantize_type == "perblock") {
            return false;
        }
        if (quantize_type == "pertensor" && scales.size() != 1) {
            throw std::invalid_argument("per-tensor bias DQ requires scalar parameters");
        }
        if (quantize_type == "perchannel") {
            const auto axis = paddle::dialect::QuantizationAxis(dq->attributes());
            const auto channel_axis = static_cast<int64_t>(source_dims.size()) - 1;
            if (axis != channel_axis && axis != -1) {
                throw std::invalid_argument("bias DQ axis must select its channel dimension");
            }
        }
        for (size_t i = 0; i < values.size(); ++i) {
            const auto j = scales.size() == 1 ? 0 : i;
            if (!std::isfinite(scales[j]) || scales[j] <= 0) {
                throw std::invalid_argument("invalid bias DQ scale");
            }
            values[i] = (values[i] - zps[j]) * scales[j];
            if (ValueDtype(source).isa<::pir::Float16Type>()) {
                // Fold the original DQ result before widening the dense bias.
                values[i] = static_cast<float>(phi::dtype::float16(static_cast<float>(values[i])));
            }
        }
    } else if (ValueDtype(bias).isa<::pir::Float32Type>()) {
        // A real-domain runtime bias already has the required representation.
        // Keep its explicit dependency; never register its current contents as
        // an initializer. Known DQ biases still use the folding path above.
        *direct = bias;
        return true;
    } else if (ValueDtype(source).isa<::pir::Float16Type>()) {
        values = constants.Read(source);
        if (values.empty()) {
            // Non-initializer FP16 bias (e.g. Cast/Reshape/elementwise over constants
            // hoisted to module_init): keep SSA dependency and widen to FP32 at consumer.
            *direct = bias;
            return true;
        }
    } else if (ValueDtype(bias).isa<::pir::Int32Type>()) {
        throw std::invalid_argument("QDQ bias requires real-domain f32 or an explicit bias dequantize operation");
    } else {
        return false;
    }
    if (values.empty()) {
        return false;
    }
    folded->assign(values.begin(), values.end());
    return true;
}

bool HasPackedMatmulWeight(Value weight, Value zero_point, const TensorDataContext & constants) {
    if (!constants.IsInitializer(weight) || !phi::IsFixedPositiveMatrix(ValueDims(weight))) return false;
    if (!ValueDtype(weight).isa<Int8Type>() || !zero_point || !ValueDtype(zero_point).isa<Int8Type>()) return true;
    // An asymmetric RHS needs row corrections from A in addition to column
    // corrections from B. The unpacked matrix implementation computes both.
    const auto zeros = constants.Read(zero_point);
    return std::all_of(zeros.begin(), zeros.end(), [](double value) { return value == 0; });
}

namespace {

bool IsConv(const Operation * op) {
    return op && (op->name() == "pd_op.conv1d" || op->name() == "pd_op.conv2d" || op->name() == "pd_op.conv2d_expand" || op->name() == "pd_op.conv3d");
}

bool IsConvTranspose(const Operation * op) {
    return IsNamed(op, "pd_op.conv1d_transpose") || IsNamed(op, "pd_op.conv2d_transpose") ||
           IsNamed(op, "pd_op.conv3d_transpose");
}

bool HasQuantizeConsumer(Operation * op) {
    for (auto use = op->result(0).use_begin(); use != op->result(0).use_end(); ++use) {
        if (IsNamed(use->owner(), "pd_op.quantize_linear")) return true;
    }
    return false;
}

bool ConvBoundarySupported(const Operation * boundary, const TensorDataContext & constants, int64_t weight_axis,
                           bool allow_half_scale = false, bool allow_division_dtype = false) {
    if (!boundary || boundary->num_operands() != 3 || boundary->num_results() != 1) return false;
    const bool quantize = boundary->name() == "pd_op.quantize_linear";
    if (!quantize && boundary->name() != "pd_op.dequantize_linear") return false;
    const auto integer = quantize ? boundary->result(0) : boundary->operand_source(0);
    if (!integer || !boundary->operand_source(1) || !boundary->operand_source(2) ||
        !ValueDtype(integer).isa<Int8Type>() ||
        (!ValueDtype(boundary->operand_source(1)).isa<Float32Type>() &&
         !(allow_half_scale && ValueDtype(boundary->operand_source(1)).isa<Float16Type>())) ||
        !ValueDtype(boundary->operand_source(2)).isa<Int8Type>()) return false;
    for (const auto & attr : boundary->attributes()) {
        const auto & key = attr.first;
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0 || key == "quantize_type" ||
            key == "axis" || key == "quant_axis" || key == "dtype") continue;
        if (key == "quantize_dtype" && quantize && allow_division_dtype) {
            const auto dtype = attr.second.dyn_cast<StrAttribute>();
            if (dtype && (dtype.AsString() == "float16" || dtype.AsString() == "float32")) continue;
        }
        if (key == "block_size") {
            const auto i64 = attr.second.dyn_cast<Int64Attribute>();
            const auto i32 = attr.second.dyn_cast<Int32Attribute>();
            if ((i64 && i64.data() == 0) || (i32 && i32.data() == 0)) continue;
        }
        return false;
    }
    for (uint32_t slot : { 1u, 2u }) if (!constants.IsInitializer(boundary->operand_source(slot))) return false;
    const auto scales = constants.Read(boundary->operand_source(1));
    const auto zps = constants.Read(boundary->operand_source(2));
    const auto shape = ValueDims(boundary->operand_source(1));
    if (scales.empty() || scales.size() != zps.size() || shape != ValueDims(boundary->operand_source(2)) ||
        std::any_of(scales.begin(), scales.end(), [](double v) { return !std::isfinite(v) || v <= 0; })) return false;
    const auto mode = paddle::dialect::QuantizationType(boundary);
    if (mode == "pertensor") return scales.size() == 1 && (shape.empty() || shape == std::vector<int64_t>{1});
    if (weight_axis < 0 || mode != "perchannel" || shape.size() != 1) return false;
    const auto dims = ValueDims(integer);
    auto axis = paddle::dialect::QuantizationAxis(boundary->attributes());
    if (axis < 0) axis += dims.size();
    return axis == weight_axis && axis < static_cast<int64_t>(dims.size()) && dims[axis] == static_cast<int64_t>(scales.size());
}

bool HasNonzeroWeightZeroPoint(const Operation * dq, const TensorDataContext & constants) {
    if (!dq || dq->num_operands() != 3) return false;
    const auto zeros = constants.Read(dq->operand_source(2));
    return std::any_of(zeros.begin(), zeros.end(), [](double z) { return z != 0; });
}

// Check only the values actually present in the immutable weight tensor.
bool WeightDecodePreservesRealValues(const Operation * wdq, const TensorDataContext & constants, size_t weight_axis) {
    const bool half = ValueDtype(wdq->result(0)).isa<Float16Type>();
    const auto exact = [half](float value) {
        return std::isfinite(value) && (!half || static_cast<float>(phi::dtype::float16(value)) == value);
    };
    const auto scales = constants.Read(wdq->operand_source(1));
    if (scales.empty()) return false;
    if (!half) {
        // In the usual FP32 range every signed weight decodes to a finite
        // value, independent of the (potentially large) initializer payload.
        if (std::all_of(scales.begin(), scales.end(), [](double s) { return std::isfinite(128.f * float(s)); })) return true;
    }
    const auto weight = wdq->operand_source(0);
    const auto dims = ValueDims(weight);
    const auto weights = constants.Int8Data(weight);
    if (weights.empty()) return false;
    size_t inner = 1;
    for (size_t axis = weight_axis + 1; axis < dims.size(); ++axis) inner *= dims[axis];
    for (size_t i = 0; i < weights.size(); ++i) {
        const auto channel = scales.size() == 1 ? 0 : (i / inner) % scales.size();
        if (!exact(static_cast<float>(weights[i]) * static_cast<float>(scales[channel]))) return false;
    }
    return true;
}

bool ActivationDecodePreservesRealValues(const Operation * xdq, const TensorDataContext & constants) {
    const auto scales = constants.Read(xdq->operand_source(1)), zeros = constants.Read(xdq->operand_source(2));
    if (scales.empty() || scales.size() != zeros.size()) return false;
    for (size_t i = 0; i < scales.size(); ++i) {
        const float xs = static_cast<float>(scales[i]);
        const int xz = static_cast<int>(zeros[i]);
        if (ValueDtype(xdq->result(0)).isa<Float16Type>()) {
            for (int code = -128; code <= 127; ++code) {
                const float value = (code - xz) * xs;
                if (!std::isfinite(value) || static_cast<float>(phi::dtype::float16(value)) != value) return false;
            }
        } else if (!std::isfinite(std::max(128 + xz, 127 - xz) * xs)) {
            return false;
        }
    }
    return true;
}

bool DecodesPreserveRealValues(const Operation * xdq, const Operation * wdq,
                               const TensorDataContext & constants, size_t weight_axis) {
    return ActivationDecodePreservesRealValues(xdq, constants) &&
           WeightDecodePreservesRealValues(wdq, constants, weight_axis);
}

// The split DEQUANT applies the weight scale to the centered dot before the live activation scale.
bool ScaledInt32FitsFloat(double weight_scale) {
    return -double(std::numeric_limits<int32_t>::min()) * weight_scale <= std::numeric_limits<float>::max();
}

bool CombinedDenseScaleSafe(float activation_scale, double weight_scale) {
    const float product = activation_scale * static_cast<float>(weight_scale);
    return std::isfinite(product) && product > 0.f;
}

bool ValidateConvTransposeQdq(const Operation * compute, const Operation * q, const TensorDataContext & constants,
                              bool quantize_activation = false) {
    if (!IsConvTranspose(compute) || compute->num_operands() != 9 || compute->num_results() != 1 ||
        !compute->operand_source(0) || !compute->operand_source(1)) return false;
    const auto real = ValueDtype(compute->result(0));
    if (!real.isa<Float32Type>() && (q || !real.isa<Float16Type>())) return false;
    for (uint32_t slot = 3; slot < 9; ++slot) if (compute->operand_source(slot)) return false;
    if (const auto activation = compute->attribute("activation")) {
        const auto value = activation.dyn_cast<StrAttribute>();
        if (!value || (!value.AsString().empty() && value.AsString() != "None")) return false;
    }

    auto * xdq = compute->operand_source(0).defining_op();
    auto * wdq = compute->operand_source(1).defining_op();
    if (!IsNamed(wdq, "pd_op.dequantize_linear") ||
        !ConvBoundarySupported(wdq, constants, 1, !q) || !constants.IsInitializer(wdq->operand_source(0)) ||
        HasNonzeroWeightZeroPoint(wdq, constants) ||
        ValueDtype(wdq->result(0)) != real || ValueDtype(compute->operand_source(0)) != real) return false;

    const auto dims = ValueDims(wdq->operand_source(0));
    const auto out = ValueDims(compute->result(0));
    if (dims.size() < 3 || dims.size() > 5 || out.size() != dims.size() ||
        ValueDims(compute->operand_source(0)).size() != dims.size() ||
        dims != ValueDims(wdq->result(0))) return false;
    if (const auto bias = compute->operand_source(2)) {
        if (ValueDims(bias) != std::vector<int64_t>{out.back()} ||
            (!ValueDtype(bias).isa<Float32Type>() && !ValueDtype(bias).isa<Float16Type>())) return false;
    }
    const auto ws = constants.Read(wdq->operand_source(1));
    double input_zp = ::common::conv_transpose::kWorstCaseInputZeroPoint;
    if (quantize_activation) {
        if (q || !WeightDecodePreservesRealValues(wdq, constants, 1) ||
            !std::all_of(ws.begin(), ws.end(), ScaledInt32FitsFloat)) return false;
    } else {
        if (!IsNamed(xdq, "pd_op.dequantize_linear")) return false;
        if (q) {
            if (!IsPerTensorBoundary(const_cast<Operation *>(q), constants) || !IsPerTensorBoundary(xdq, constants)) return false;
        } else if (!ConvBoundarySupported(xdq, constants, -1, true) || !DecodesPreserveRealValues(xdq, wdq, constants, 1)) return false;
        if (ValueDims(xdq->operand_source(0)) != ValueDims(xdq->result(0))) return false;
        const auto ys = q ? constants.Read(q->operand_source(1)) : std::vector<double>{1.0};
        if (!::common::conv_transpose::QuantizedScaleSafe(constants.Read(xdq->operand_source(1)), ws, ys) &&
            (q || !std::all_of(ws.begin(), ws.end(), ScaledInt32FitsFloat))) return false;
        input_zp = constants.Read(xdq->operand_source(2)).front();
    }
    const std::vector<int64_t> unit(dims.size() - 2, 1);
    const auto strides = ReadIntegerArrayAttr(compute->attribute("strides"));
    const auto dilations = ReadIntegerArrayAttr(compute->attribute("dilations"));
    const auto groups = ReadIntegerAttr(compute->attribute("groups"));
    if ((compute->HasAttribute("strides") && !strides) || (compute->HasAttribute("dilations") && !dilations) ||
        (compute->HasAttribute("groups") && !groups)) return false;
    return ::common::conv_transpose::Int32AccumulationSafe(
               constants.Int8Data(wdq->operand_source(0)), dims, groups.value_or(1), strides.value_or(unit),
               dilations.value_or(unit), input_zp);
}


uint32_t DenseViewDataInputs(const Operation * op) {
    if (IsNamed(op, "pd_op.concat")) return op->num_operands();
    const bool view = paddle::dialect::IsQuantizationTransparentOp(op) || IsNamed(op, "pd_op.assign") ||
           IsNamed(op, "pd_op.copy") || IsNamed(op, "pd_op.cast") || IsNamed(op, "pd_op.tile") ||
           IsNamed(op, "pd_op.split");
    return view ? 1 : 0;
}

// Only a value that depends on an unbound block argument needs a frame-specific
// encoding. Constant expressions can still be visible before constant folding.
bool DependsOnRuntimeInput(Value value, const TensorDataContext & constants) {
    std::vector<Value> pending{value};
    std::unordered_set<Value> seen;
    while (!pending.empty()) {
        const auto current = pending.back();
        pending.pop_back();
        if (!current || constants.IsInitializer(current) || !seen.insert(current).second) continue;
        const auto * producer = current.defining_op();
        if (!producer) return true;
        for (const auto input : producer->operands_source()) pending.push_back(input);
    }
    return false;
}

// An explicit Q on any output branch fixes the rounding boundary, including
// when a layout conversion separates the quantizer and its producer.
bool FeedsExplicitQuantizer(Value result) {
    std::vector<Value> pending{result};
    std::unordered_set<Value> seen;
    while (!pending.empty()) {
        auto value = pending.back();
        pending.pop_back();
        if (!seen.insert(value).second) continue;
        for (auto use = value.use_begin(); use != value.use_end(); ++use) {
            auto * consumer = use->owner();
            if (use->index() == 0 &&
                (IsNamed(consumer, "pd_op.quantize_linear") || IsNamed(consumer, "pd_op.dynamic_quantize_linear")))
                return true;
            if (use->index() < DenseViewDataInputs(consumer))
                for (auto result : consumer->results()) pending.push_back(result);
        }
    }
    return false;
}

Operation * SignedDynamicEncoding(Value activation) {
    auto * dq = activation.defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || dq->num_operands() != 3 || !dq->operand_source(0) ||
        !dq->operand_source(1) || !dq->operand_source(2) || !ValueDtype(activation).isa<Float32Type>()) return nullptr;
    auto * quantize = dq->operand_source(0).defining_op();
    if (!IsNamed(quantize, "pd_op.dynamic_quantize_linear") || quantize->num_results() != 3 ||
        !ValueDtype(quantize->result(0)).isa<Int8Type>() || !ValueDtype(quantize->result(1)).isa<Float32Type>() ||
        !ValueDtype(quantize->result(2)).isa<Int8Type>() || !ValueDims(quantize->result(1)).empty() ||
        !ValueDims(quantize->result(2)).empty() || ValueDims(quantize->result(0)) != ValueDims(activation) ||
        paddle::dialect::QuantizationType(dq) != "pertensor") return nullptr;
    for (uint32_t i = 0; i < 3; ++i) if (dq->operand_source(i) != quantize->result(i)) return nullptr;
    return quantize;
}

bool CanQuantizeDenseActivation(const Operation * compute, const TensorDataContext & constants) {
    const auto activation = compute->operand_source(0);
    if (!activation || (!ValueDtype(activation).isa<Float32Type>() && !ValueDtype(activation).isa<Float16Type>()) ||
        !DependsOnRuntimeInput(activation, constants) ||
        FeedsExplicitQuantizer(compute->result(0))) return false;
    std::vector<Value> pending{activation};
    std::unordered_set<Value> seen;
    while (!pending.empty()) {
        const auto value = pending.back();
        pending.pop_back();
        if (!value || !seen.insert(value).second) continue;
        const auto * producer = value.defining_op();
        if (!producer) continue;
        if (IsNamed(producer, "pd_op.dequantize_linear") || IsNamed(producer, "pd_op.dynamic_quantize_linear"))
            return false;
        const auto count = DenseViewDataInputs(producer);
        for (uint32_t i = 0; i < count; ++i) pending.push_back(producer->operand_source(i));
    }
    return true;
}

auto QuantizeDenseActivation(Operation * compute, Block & block) {
    Builder builder(compute->ir_context(), &block, Block::Iterator(*compute));
    const auto min_scale = std::nextafter(1.f / std::numeric_limits<float>::max(),
                                          std::numeric_limits<float>::infinity());
    return builder.Build<paddle::dialect::DynamicQuantizeLinearOp>(compute->operand_source(0),
        AttributeMap{{"dtype", paddle::dialect::DataTypeAttribute::get(compute->ir_context(), phi::DataType::INT8)},
                     {"min_scale", FloatAttribute::get(compute->ir_context(), min_scale)}});
}

bool ValidateConvQdq(const Operation * compute, const Operation * q, const TensorDataContext & constants,
                     bool extended_real_output, bool quantize_activation) {
    if (!IsConv(compute) || compute->num_operands() != 9 || compute->num_results() != 1) return false;
    const auto real_dtype = ValueDtype(compute->result(0));
    if (!real_dtype.isa<Float32Type>() && !real_dtype.isa<Float16Type>()) return false;
    for (uint32_t slot = 3; slot < 9; ++slot) if (compute->operand_source(slot)) return false;
    const auto precision = compute->attribute<StrAttribute>("precision");
    if (precision && precision.AsString() != "float") return false;
    if (const auto activation = compute->attribute("activation")) {
        const auto value = activation.dyn_cast<StrAttribute>();
        if (!value || (!value.AsString().empty() && value.AsString() != "None")) return false;
    }
    const auto rank = compute->name() == "pd_op.conv1d" ? 3u : compute->name() == "pd_op.conv3d" ? 5u : 4u;
    for (uint32_t slot : { 0u, 1u }) {
        const auto input = compute->operand_source(slot);
        const auto * dq = input ? input.defining_op() : nullptr;
        if (slot == 0 && quantize_activation) {
            if (!input || !extended_real_output || q || ValueDtype(input) != real_dtype) return false;
            if (SignedDynamicEncoding(input)) {
                if (FeedsExplicitQuantizer(compute->result(0))) return false;
            } else if (!CanQuantizeDenseActivation(compute, constants)) return false;
            const auto dims = ValueDims(input);
            if (dims.size() != rank || std::any_of(dims.begin(), dims.end(), [](int64_t d) { return d <= 0; }))
                return false;
            continue;
        }
        if (!ConvBoundarySupported(dq, constants, slot == 1 ? 0 : -1, extended_real_output && !q) || ValueDtype(input) != real_dtype ||
            ValueDims(input).size() != rank || ValueDims(input) != ValueDims(dq->operand_source(0))) return false;
        if (slot == 1 && (HasNonzeroWeightZeroPoint(dq, constants) || constants.Int8Data(dq->operand_source(0)).empty()))
            return false;
    }
    const auto xdims = ValueDims(compute->operand_source(0));
    const auto wdims = ValueDims(compute->operand_source(1));
    const auto format = compute->attribute<StrAttribute>("data_format");
    const std::string first[] = {"NCW", "NCHW", "NCDHW"}, last[] = {"NWC", "NHWC", "NDHWC"};
    if (!format || (format.AsString() != first[rank - 3] && format.AsString() != last[rank - 3])) return false;
    int64_t groups = 1;
    if (const auto attr = compute->attribute("groups")) {
        if (const auto i = attr.dyn_cast<Int64Attribute>()) groups = i.data();
        else if (const auto i = attr.dyn_cast<Int32Attribute>()) groups = i.data();
        else return false;
    }
    const auto channels = xdims[format.AsString() == first[rank - 3] ? 1 : rank - 1];
    if (groups <= 0 || wdims[0] % groups != 0 ||
        std::any_of(wdims.begin(), wdims.end(), [](int64_t d) { return d <= 0; }) ||
        (channels >= 0 && (channels % groups != 0 || channels / groups != wdims[1]))) return false;
    auto geometry = [&](const char * key, bool padding) {
        const auto array = compute->attribute<ArrayAttribute>(key);
        if (!array || (array.size() != rank - 2 && (!padding || array.size() != 2 * (rank - 2)))) return false;
        for (const auto attr : array.AsVector()) {
            const auto i64 = attr.dyn_cast<Int64Attribute>();
            const auto i32 = attr.dyn_cast<Int32Attribute>();
            if (!i64 && !i32) return false;
            if ((i64 ? i64.data() : i32.data()) < (padding ? 0 : 1)) return false;
        }
        return true;
    };
    if (!geometry("strides", false) || !geometry("dilations", false) || !geometry("paddings", true)) return false;
    // The selected kernels accumulate centered i8 products into signed i32.
    int64_t reduction = 1;
    constexpr int64_t max_reduction = std::numeric_limits<int32_t>::max() / (255 * 255);
    for (size_t axis = 1; axis < wdims.size(); ++axis) {
        if (wdims[axis] > max_reduction / reduction) return false;
        reduction *= wdims[axis];
    }
    if (q && (!ConvBoundarySupported(q, constants, -1) || !real_dtype.isa<Float32Type>() ||
              q->operand_source(0) != compute->result(0) || ValueDims(q->result(0)) != ValueDims(compute->result(0)))) return false;
    const auto * xdq = compute->operand_source(0).defining_op();
    const auto * wdq = compute->operand_source(1).defining_op();
    if (quantize_activation) {
        const auto scales = constants.Read(wdq->operand_source(1));
        const auto bias = compute->operand_source(2);
        return WeightDecodePreservesRealValues(wdq, constants, 0) &&
               (!bias || ((ValueDtype(bias).isa<Float32Type>() || ValueDtype(bias).isa<Float16Type>()) &&
                          ValueDims(bias) == std::vector<int64_t>{wdims[0]})) &&
               std::all_of(scales.begin(), scales.end(), ScaledInt32FitsFloat);
    }
    if (!q && !DecodesPreserveRealValues(xdq, wdq, constants, 0)) return false;
    const float xs = constants.Read(xdq->operand_source(1))[0];
    const float ys = q ? constants.Read(q->operand_source(1))[0] : 1.0f;
    const auto weight_scales = constants.Read(wdq->operand_source(1));
    const bool safe = std::all_of(weight_scales.begin(), weight_scales.end(), [=](double scale) {
        if (!q) return CombinedDenseScaleSafe(xs, scale);
        const float combined = xs * static_cast<float>(scale) / ys;
        return std::isfinite(combined) && combined > 0.f;
    });
    if (!safe && (q || !extended_real_output || !std::all_of(weight_scales.begin(), weight_scales.end(), ScaledInt32FitsFloat)))
        return false;
    std::vector<double> real_bias(wdims[0], 0);
    const auto bias = compute->operand_source(2);
    if (bias) {
        if (ValueDims(bias) != std::vector<int64_t>{ ValueDims(compute->operand_source(1))[0] }) return false;
        if (!q && extended_real_output) return ValueDtype(bias).isa<Float32Type>() || ValueDtype(bias).isa<Float16Type>();
        const auto * dq = bias.defining_op();
        if (!constants.IsInitializer(bias)) {
            if (!dq || dq->name() != "pd_op.dequantize_linear" || dq->num_operands() != 3) return false;
            for (uint32_t slot = 0; slot < 3; ++slot) if (!constants.IsInitializer(dq->operand_source(slot))) return false;
        }
        Value direct;
        std::vector<float> folded;
        if (!EvaluateBias(bias, constants, &direct, &folded)) return false;
        real_bias = direct ? constants.Read(direct) : std::vector<double>(folded.begin(), folded.end());
        if (real_bias.empty() || std::any_of(real_bias.begin(), real_bias.end(), [ys](double value) {
                return !std::isfinite(static_cast<float>(value) / ys);
            })) return false;
    }
    if (q) {
        TensorDataContext::Int8Statistics statistics;
        const auto weight_zeros = constants.Read(wdq->operand_source(2));
        const auto xzero = static_cast<int32_t>(constants.Read(xdq->operand_source(2))[0]);
        const auto yzero = static_cast<int32_t>(constants.Read(q->operand_source(2))[0]);
        for (int64_t channel = 0; channel < wdims[0]; ++channel) {
            const size_t encoding = weight_scales.size() == 1 ? 0 : channel;
            const auto weight_zero = static_cast<int32_t>(weight_zeros[encoding]);
            const float scale = xs * static_cast<float>(weight_scales[encoding]) / ys;
            const float bias = static_cast<float>(real_bias[channel]) / ys;
            const auto safe = [&](int64_t l1, int64_t centered_sum) {
                return ::common::conv_quantization::Int32RequantizationSafe(
                    l1, centered_sum, reduction, xzero, weight_zero, scale, bias, yzero);
            };
            // The epilogue bound is monotone in raw L1 and |centered sum|.
            // An inconclusive upper bound must not reject a sparse channel.
            if (!weight_zero && safe(128 * reduction, 128 * reduction)) continue;
            if (!statistics) statistics = constants.ReduceInt8(wdq->operand_source(0), 0);
            const auto & actual = (*statistics)[channel];
            if (!safe(actual.l1, actual.sum - weight_zero * reduction)) return false;
        }
    }
    return true;
}

bool CanFuseConv(const Operation * compute, const Operation * output, const TensorDataContext & constants,
                 bool extended_real_output, bool quantize_activation) {
    try {
        if (IsConvTranspose(compute)) {
            if (!(output || extended_real_output) || !ValidateConvTransposeQdq(compute, output, constants, quantize_activation))
                return false;
            return !quantize_activation || SignedDynamicEncoding(compute->operand_source(0)) ||
                   CanQuantizeDenseActivation(compute, constants);
        }
        return ValidateConvQdq(compute, output, constants, extended_real_output, quantize_activation);
    } catch (const std::invalid_argument &) {
        return false;
    }
}

Value WidenDenseScale(Value scale, Block & block, TensorDataContext & constants) {
    if (!ValueDtype(scale).isa<Float16Type>()) return scale;
    const auto values = constants.Read(scale);
    return constants.RegisterF32(&block, ValueDims(scale), {values.begin(), values.end()});
}

Value ApplyDeferredDenseScale(Operation * compute, Block & block, Value dot, Value scale, Value bias, Type output_dtype) {
    Builder builder(compute->ir_context(), &block, Block::Iterator(*compute));
    auto real = builder.Build<paddle::dialect::MultiplyOp>(dot, scale).result(0);
    if (bias) {
        const auto format = compute->attribute<StrAttribute>("data_format");
        if (format && format.AsString().rfind("NC", 0) == 0) {
            std::vector<int64_t> shape(ValueDims(dot).size(), 1);
            shape[1] = ValueDims(bias)[0];
            bias = builder.Build<paddle::dialect::ReshapeOp>(bias, shape).result(0);
        }
        real = builder.Build<paddle::dialect::AddOp>(real, bias).result(0);
    }
    if (output_dtype.isa<Float16Type>())
        real = builder.Build<paddle::dialect::CastOp>(real, phi::DataType::FLOAT16).result(0);
    return real;
}

// Rewrites usually erase the candidate and its producers. Only a dense
// real-output binding can also erase a following private FP16 cast.
void EraseDensePair(Operation * compute, Operation * output, Block::Iterator * next) {
    if (output != compute) {
        // Compare operations, since a nested user may belong to a different list.
        if (next && *next != compute->GetParent()->end() && &**next == output) ++*next;
        output->Erase();
    }
    compute->Erase();
}

bool TryFuseConv(Operation * compute, Operation * q, Block & block, std::vector<Value> * outputs,
                 TensorDataContext & constants, Block::Iterator * next, bool extended_real_output = false,
                 bool quantize_activation = false) {
    if (!CanFuseConv(compute, q, constants, extended_real_output, quantize_activation)) return false;
    if (q && (compute->result(0).use_count() != 1 || IsOutput(compute->result(0), outputs))) return false;
    bool split_scale = false;
    if (extended_real_output && !q) {
        const auto activation = compute->operand_source(0);
        const auto ws = constants.Read(compute->operand_source(1).defining_op()->operand_source(1));
        const float xs = quantize_activation ? MaxDynamicActivationScale(SignedDynamicEncoding(activation)) :
                                               constants.Read(activation.defining_op()->operand_source(1)).front();
        split_scale = !std::all_of(ws.begin(), ws.end(), [=](double w) {
            return quantize_activation ? DynamicDenseScaleSafe(w, xs) : CombinedDenseScaleSafe(xs, w);
        });
    }
    std::vector<Value> operands(9);
    const auto bias = compute->operand_source(2);
    std::vector<float> folded;
    if (extended_real_output && !q) {
        // No output quantizer rescales this bias. Preserve the real operand,
        // including the rounding of an explicit DQ and runtime dependencies.
        operands[2] = bias;
    } else if (!EvaluateBias(bias, constants, &operands[2], &folded, !q)) {
        return false;
    }
    // Commit only after both encodings, the accumulator bound and bias are valid.
    // Keep runtime real bias as an SSA dependency. Widening a half bias preserves
    // any rounding in its producer before the F32 finalizer consumes it.
    if (!folded.empty()) {
        operands[2] = constants.RegisterF32(&block, ValueDims(bias), folded);
    } else if (operands[2] && ValueDtype(operands[2]).isa<Float16Type>()) {
        operands[2] = CreateOpBefore(compute, block, "pd_op.cast", {operands[2]},
            {{"dtype", paddle::dialect::DataTypeAttribute::get(compute->ir_context(), phi::DataType::FLOAT32)}},
            WithDtype(operands[2], Float32Type::get(compute->ir_context())))->result(0);
    }
    auto attrs = compute->attributes();
    for (uint32_t slot : { 0u, 1u }) {
        if (slot == 0 && quantize_activation) {
            auto * quantize = SignedDynamicEncoding(compute->operand_source(0));
            if (!quantize) quantize = QuantizeDenseActivation(compute, block).operation();
            operands[0] = quantize->result(0);
            operands[3] = quantize->result(1);
            operands[4] = quantize->result(2);
            attrs["quantize_type_0"] = StrAttribute::get(compute->ir_context(), "pertensor");
            continue;
        }
        const auto * dq = compute->operand_source(slot).defining_op();
        operands[slot] = dq->operand_source(0);
        operands[3 + slot * 2] = WidenDenseScale(dq->operand_source(1), block, constants);
        operands[4 + slot * 2] = dq->operand_source(2);
        const auto suffix = std::to_string(slot);
        const auto mode = paddle::dialect::QuantizationType(dq);
        attrs["quantize_type_" + suffix] = StrAttribute::get(compute->ir_context(), mode);
        if (mode == "perchannel") attrs["quant_axis_" + suffix] = Int64Attribute::get(compute->ir_context(), IsConvTranspose(compute) ? 1 : 0);
        else attrs.erase("quant_axis_" + suffix);
    }
    attrs["precision"] = StrAttribute::get(compute->ir_context(), "int8");
    attrs.erase("out_dtype");
    attrs.erase("quantize_type_out");
    attrs.erase("quant_axis_out");
    auto * output = q ? q : DenseRealOutput(compute, outputs);
    const auto result = output->result(0);
    if (q) {
        operands[7] = q->operand_source(1);
        operands[8] = q->operand_source(2);
        attrs["quantize_type_out"] = StrAttribute::get(compute->ir_context(), "pertensor");
    }
    Value deferred_scale;
    const auto real_bias = operands[2];
    if (split_scale) {
        // Apply the activation scale after the weight-scaled dot to preserve its FP32 range.
        deferred_scale = operands[3];
        operands[3] = constants.RegisterF32(&block, {}, {1.f});
        operands[2] = Value{};
    }
    const auto type = deferred_scale ? WithDtype(result, Float32Type::get(compute->ir_context())) : result.type();
    if (!q) {
        attrs["out_dtype"] = paddle::dialect::DataTypeAttribute::get(compute->ir_context(),
            !deferred_scale && ValueDtype(result).isa<Float16Type>() ? phi::DataType::FLOAT16 : phi::DataType::FLOAT32);
    }
    auto * fused = CreateOpBefore(q ? q : compute, block, compute->name(), operands, attrs, type);
    CopySourceProvenance(compute->result(0), fused->result(0));
    Value real = fused->result(0);
    if (deferred_scale)
        real = ApplyDeferredDenseScale(compute, block, real, deferred_scale, real_bias, ValueDtype(result));
    ReplaceValueAndOutputs(result, real, outputs);
    EraseDensePair(compute, output, next);
    return true;
}

// Authorized dense-bias approximation: remove the private pre-bias rounding,
// then let the ordinary binder select the Add's final output encoding.
bool TryFoldSingleMatmulBias(Operation * q, Block & block, std::vector<Value> * outputs,
                            TensorDataContext & constants) {
    auto ordinary_boundary = [](Operation * op) {
        if (!op || op->num_operands() != 3 || op->num_results() != 1 || !op->operand_source(0) ||
            ValueDims(op->operand_source(0)) != ValueDims(op->result(0))) return false;
        const auto real = IsNamed(op, "pd_op.quantize_linear") ? op->operand_source(0) : op->result(0);
        if (!ValueDtype(real).isa<Float32Type>()) return false;
        for (const auto & item : op->attributes()) {
            const auto & key = item.first;
            if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
            if (key == "quantize_type" && item.second.isa<StrAttribute>()) continue;
            if (key == "axis" || key == "quant_axis" || key == "block_size") {
                const auto i64 = item.second.dyn_cast<Int64Attribute>();
                const auto i32 = item.second.dyn_cast<Int32Attribute>();
                if (!i64 && !i32) return false;
                const auto value = i64 ? i64.data() : i32.data();
                const auto rank = static_cast<int64_t>(ValueDims(real).size());
                if (key == "block_size" ? value != 0 : (value < -rank || value >= rank)) return false;
                continue;
            }
            return false;
        }
        return true;
    };
    if (!IsNamed(q, "pd_op.quantize_linear") || !ordinary_boundary(q) || !IsPerTensorBoundary(q, constants)) return false;
    auto * add = q->operand_source(0).defining_op();
    if (!IsNamed(add, "pd_op.add") || add->num_operands() < 2 || add->num_results() != 1 ||
        !static_tensor::Private(add->result(0), outputs) || !ValueDtype(add->result(0)).isa<Float32Type>()) return false;
    auto plain = [](Operation * op, uint32_t count, bool matrix) {
        for (uint32_t i = count; i < op->num_operands(); ++i) if (op->operand_source(i)) return false;
        for (const auto & item : op->attributes()) {
            const auto & key = item.first;
            if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
            if (key == "precision" && item.second.isa<StrAttribute>() &&
                item.second.dyn_cast<StrAttribute>().AsString() == "float") continue;
            if (matrix && (key == "transA" || key == "transB") && item.second.isa<BoolAttribute>() &&
                (key != "transA" || !item.second.dyn_cast<BoolAttribute>().data())) continue;
            if (matrix && (key == "alpha" || key == "beta") && item.second.isa<FloatAttribute>() &&
                item.second.dyn_cast<FloatAttribute>().data() == 1.0f) continue;
            return false;
        }
        return true;
    };
    if (!plain(add, 2, false)) return false;
    for (auto use = q->result(0).use_begin(); use != q->result(0).use_end(); ++use) {
        if (IsNamed(use->owner(), "pd_op.dequantize_linear") &&
            !EncodingMatches(q, use->owner(), q->result(0), &constants)) return false;
    }
    for (uint32_t side = 0; side < 2; ++side) {
        auto * dq = add->operand_source(side).defining_op();
        if (!IsNamed(dq, "pd_op.dequantize_linear") || !ordinary_boundary(dq) || !IsPerTensorBoundary(dq, constants) ||
            !static_tensor::Private(dq->result(0), outputs)) continue;
        auto * inner_q = dq->operand_source(0).defining_op();
        if (!IsNamed(inner_q, "pd_op.quantize_linear") || !ordinary_boundary(inner_q) || !IsPerTensorBoundary(inner_q, constants) ||
            !EncodingMatches(inner_q, dq, inner_q->result(0), &constants) ||
            !static_tensor::Private(inner_q->result(0), outputs)) continue;
        auto * mm = inner_q->operand_source(0).defining_op();
        if (!IsNamed(mm, "pd_op.matmul") || mm->num_operands() < 3 || mm->num_results() != 1 ||
            mm->operand_source(2) || !plain(mm, 3, true) || !static_tensor::Private(mm->result(0), outputs)) continue;
        const auto a = ValueDims(mm->operand_source(0)), w = ValueDims(mm->operand_source(1));
        const auto y = ValueDims(mm->result(0));
        const auto trans = mm->attribute("transB");
        const bool trans_b = trans && trans.dyn_cast<BoolAttribute>().data();
        int64_t count;
        if (a.size() < 2 || w.size() != 2 || y.size() != a.size() ||
            !static_tensor::Product(a, &count) || !static_tensor::Product(w, &count) ||
            !static_tensor::Product(y, &count) || a.back() != w[trans_b ? 1 : 0] ||
            y.back() != w[trans_b ? 0 : 1] || !std::equal(a.begin(), a.end()-1, y.begin()) ||
            ValueDims(add->result(0)) != y || ValueDims(dq->result(0)) != y ||
            ValueDims(inner_q->result(0)) != y || ValueDims(q->result(0)) != y) continue;
        auto * lhs = mm->operand_source(0).defining_op();
        auto * rhs = mm->operand_source(1).defining_op();
        if (!IsNamed(lhs, "pd_op.dequantize_linear") || !IsNamed(rhs, "pd_op.dequantize_linear") ||
            !ordinary_boundary(lhs) || !ordinary_boundary(rhs) ||
            !HasPackedMatmulWeight(rhs->operand_source(0), rhs->operand_source(2), constants) ||
            !IsPerTensorBoundary(lhs, constants) || !ValidateQuantization(rhs, constants, trans_b ? 0 : 1, true)) continue;
        if (!ValueDtype(mm->result(0)).isa<Float32Type>() || !ValueDtype(lhs->result(0)).isa<Float32Type>() ||
            !ValueDtype(rhs->result(0)).isa<Float32Type>() || !ValueDtype(dq->result(0)).isa<Float32Type>()) continue;
        const auto bias = add->operand_source(1-side);
        if (ValueDims(bias) != std::vector<int64_t>{y.back()} || !ValueDtype(bias).isa<Float32Type>()) continue;
        auto * bias_dq = bias.defining_op();
        if (!constants.IsInitializer(bias) &&
            (!IsNamed(bias_dq, "pd_op.dequantize_linear") || !ordinary_boundary(bias_dq) ||
             !constants.IsInitializer(bias_dq->operand_source(0)) ||
             !ValueDtype(bias_dq->operand_source(0)).isa<Int8Type>())) continue;
        Value direct;
        std::vector<float> folded;
        try {
            if (!EvaluateBias(bias, constants, &direct, &folded) ||
                std::any_of(folded.begin(), folded.end(), [](float v) { return !std::isfinite(v); })) continue;
        } catch (const std::invalid_argument &) {
            continue;
        }
        // All graph and constant validation precedes this commit point.
        if (!folded.empty()) direct = constants.RegisterF32(&block, ValueDims(bias), folded);
        auto operands = mm->operands_source();
        operands[2] = direct;
        auto * fused = CreateOpBefore(add, block, mm->name(), operands, mm->attributes(), mm->result(0).type());
    CopySourceProvenance(mm->result(0), fused->result(0));
        ReplaceValueAndOutputs(add->result(0), fused->result(0), outputs);
        add->Erase();
        dq->Erase();
        inner_q->Erase();
        mm->Erase();
        return true;
    }
    return false;
}

// Only arithmetic producers can choose a new output encoding. Views and max
// pooling preserve existing integer codes and cannot absorb a conversion.
bool HasConfigurableOutputEncoding(::pir::Operation * op) {
    if (!op || op->num_results() != 1 || op->HasAttribute("quantize_dtype") ||
        !paddle::dialect::QuantizationOperandCount(op->name())) return false;
    if (paddle::dialect::IsLocalMaxPool(op->name()) || op->name() == "pd_op.poolnd_global_max") return false;
    const auto kind = op->name();
    // Fusing Sigmoid preserves its output rounding. Retargeting it to a
    // different Concat encoding would remove that rounding boundary.
    if (kind == "pd_op.sigmoid") return false;
    if ((::common::pointwise_quantization::DefaultUnaryKind(kind) ||
         ::common::pointwise_quantization::DefaultBinaryKind(kind)) &&
        !::common::pointwise_quantization::TileCompilerUnaryKind(kind) &&
        !::common::pointwise_quantization::TileCompilerBinaryKind(kind)) return false;
    if (const auto activation = op->attribute("activation")) {
        const auto value = activation.dyn_cast<::pir::StrAttribute>();
        if (!value || (!value.AsString().empty() && value.AsString() != "None")) return false;
    }
    // LayerNorm binding preserves its original Q map; producer retargeting
    // is not part of the frontend-only quantized LayerNorm contract.
    return !paddle::dialect::IsExtendedNormalization(op->name()) && op->name() != "pd_op.subtract" && op->name() != "pd_op.divide" && op->name() != "pd_op.layer_norm" &&
           op->name() != "pd_op.conv1d_transpose" && op->name() != "pd_op.conv2d_transpose" && op->name() != "pd_op.conv3d_transpose";
}

::pir::Operation * ExclusiveConcatProducer(::pir::Value input,
                                           const std::vector<::pir::Value> * outputs,
                                           const TensorDataContext & constants) {
    auto * dq = input.defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || !IsPerTensorBoundary(dq, constants) ||
        input.use_count() != 1 || IsOutput(input, outputs)) return {};
    const auto integer = dq->operand_source(0);
    auto * producer = integer.defining_op();
    if (!producer || producer->num_results() != 1 || integer.use_count() != 1 || IsOutput(integer, outputs)) return {};
    const bool quantize = IsNamed(producer, "pd_op.quantize_linear");
    if (quantize) {
        if (!IsPerTensorBoundary(producer, constants) || !EncodingMatches(producer, dq, integer, &constants)) return {};
        const auto real = producer->operand_source(0);
        if (!HasConfigurableOutputEncoding(real.defining_op()) || real.use_count() != 1 || IsOutput(real, outputs)) return {};
    } else {
        const auto count = paddle::dialect::QuantizationOperandCount(producer->name());
        if (!HasConfigurableOutputEncoding(producer) || producer->num_operands() != count ||
            !ValueDtype(integer).isa<::pir::Int8Type>()) return {};
        const auto precision = producer->attribute("precision").dyn_cast<::pir::StrAttribute>();
        const auto encoding = producer->attribute("quantize_type_out").dyn_cast<::pir::StrAttribute>();
        if (!precision || precision.AsString() != "int8" || !encoding || encoding.AsString() != "pertensor" ||
            !SameParameter(producer->operand_source(count - 2), dq->operand_source(1), &constants) ||
            !SameParameter(producer->operand_source(count - 1), dq->operand_source(2), &constants)) return {};
    }
    return producer;
}

::pir::Value RetargetConcatInput(::pir::Value input,
                                 ::pir::Operation * producer,
                                 ::pir::Operation * canonical,
                                 ::pir::Block & block) {
    const bool quantize = IsNamed(producer, "pd_op.quantize_linear");
    std::vector<::pir::Value> operands;
    for (size_t i = 0; i < producer->num_operands(); ++i) operands.push_back(producer->operand_source(i));
    operands[operands.size() - 2] = canonical->operand_source(1);
    operands.back() = canonical->operand_source(2);
    auto attrs = quantize ? canonical->attributes() : producer->attributes();
    if (!quantize) {
        attrs["quantize_type_out"] = ::pir::StrAttribute::get(producer->ir_context(), "pertensor");
        attrs.erase("quant_axis_out");
    }
    // This deliberately removes an intermediate rounding/saturation boundary.
    // Clone after the canonical parameters, never relabel existing bytes or
    // mutate initializers that may also describe another branch.
    auto * replacement = CreateOpBefore(canonical, block, producer->name(), operands, attrs, producer->result(0).type());
    auto * real = CreateOpBefore(canonical, block, "pd_op.dequantize_linear",
                                  {replacement->result(0), canonical->operand_source(1), canonical->operand_source(2)},
                                  canonical->attributes(), input.type());
    return real->result(0);
}

bool TryLegalizeConcat(::pir::Operation * concat,
                       ::pir::Block & block,
                       const std::vector<::pir::Value> * outputs,
                       const TensorDataContext & constants) {
    if (!IsNamed(concat, "pd_op.concat") || concat->num_results() != 1 || !concat->num_operands() ||
        !ValueDtype(concat->result(0)).isa<::pir::Float32Type>() || IsOutput(concat->result(0), outputs)) {
        return false;
    }
    // Choose the earliest output Q: its parameters dominate the newly placed
    // conversions and concat, even when produced after the original concat.
    ::pir::Operation * canonical = nullptr;
    for (auto & candidate : block) {
        if (IsNamed(&candidate, "pd_op.quantize_linear") && candidate.num_operands() == 3 &&
            candidate.operand_source(0) == concat->result(0)) {
            canonical = &candidate;
            break;
        }
    }
    if (!IsPerTensorBoundary(canonical, constants) || !IsIdentityRoundTrip(canonical, constants)) {
        return false;
    }
    // Moving output quantization onto each concat input preserves only this
    // quantized observation. A real fanout or another encoding retains the
    // original graph rather than changing an observable floating-point value.
    for (auto use = concat->result(0).use_begin(); use != concat->result(0).use_end(); ++use) {
        auto * q = use->owner();
        if (!IsNamed(q, "pd_op.quantize_linear") || !IsPerTensorBoundary(q, constants) ||
            q->operand_source(0) != concat->result(0) || !EncodingMatches(q, canonical, q->result(0), &constants)) {
            return false;
        }
    }
    std::vector<::pir::Value> inputs;
    std::vector<bool> needs_conversion;
    std::vector<::pir::Operation *> producers;
    bool changed = false;
    for (size_t i = 0; i < concat->num_operands(); ++i) {
        const auto input = concat->operand_source(i);
        if (!ValueDtype(input).isa<::pir::Float32Type>()) return false;
        auto * dq = input.defining_op();
        const bool matches = IsNamed(dq, "pd_op.dequantize_linear") && IsPerTensorBoundary(dq, constants) &&
                             EncodingMatches(dq, canonical, dq->operand_source(0), &constants);
        inputs.push_back(input);
        needs_conversion.push_back(!matches);
        producers.push_back(matches ? nullptr : ExclusiveConcatProducer(input, outputs, constants));
        changed |= !matches;
    }
    if (!changed) return false;
    std::vector<::pir::Operation *> obsolete;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!needs_conversion[i]) continue;
        if (producers[i]) {
            obsolete.push_back(inputs[i].defining_op());
            obsolete.push_back(producers[i]);
            inputs[i] = RetargetConcatInput(inputs[i], producers[i], canonical, block);
        } else {
            inputs[i] = InsertQdqBefore(canonical, block, inputs[i], canonical);
        }
    }
    auto * legalized = CreateOpBefore(canonical, block, concat->name(), inputs, concat->attributes(), concat->result(0).type());
    concat->result(0).ReplaceAllUsesWith(legalized->result(0));
    concat->Erase();
    for (auto * old : obsolete) old->Erase();
    return true;
}

bool TryLegalizeSplit(::pir::Operation * split,
                      ::pir::Block & block,
                      const TensorDataContext & constants) {
    if (!IsNamed(split, "pd_op.split") || !split->num_operands() || !split->num_results()) return false;
    auto * dq = split->operand_source(0).defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || !IsPerTensorBoundary(dq, constants) ||
        !ValueDtype(dq->result(0)).isa<::pir::Float32Type>() || !IsIdentityRoundTrip(dq, constants)) {
        return false;
    }
    std::vector<::pir::Operation *> quantizes;
    for (size_t i = 0; i < split->num_results(); ++i) {
        const auto result = split->result(i);
        if (!ValueDtype(result).isa<::pir::Float32Type>()) return false;
        for (auto use = result.use_begin(); use != result.use_end(); ++use) {
            auto * q = use->owner();
            if (IsNamed(q, "pd_op.quantize_linear") && IsPerTensorBoundary(q, constants) &&
                q->operand_source(0) == result && !EncodingMatches(q, dq, dq->operand_source(0), &constants)) {
                quantizes.push_back(q);
            }
        }
    }
    for (auto * q : quantizes) {
        q->operand(0).set_source(InsertQdqBefore(q, block, q->operand_source(0), dq));
    }
    return !quantizes.empty();
}

bool EvaluateSeWeight(::pir::Operation *                    dq,
                      TensorDataContext &                   constants,
                      TensorDataContext::ConstantWriter *   folded) {
    const auto values = constants.Int8Data(dq->operand_source(0));
    const auto scales = constants.Read(dq->operand_source(1));
    const auto zps    = constants.Read(dq->operand_source(2));
    if (values.empty() || scales.empty() || zps.empty()) {
        return false;
    }
    const auto dims = ValueDims(dq->operand_source(0));
    if (dims.size() != 4 || dims[0] <= 0 || values.size() % dims[0] != 0) {
        throw std::invalid_argument("SE weight must have a static logical output-channel axis");
    }
    const size_t channel_size = values.size() / dims[0];
    if (values.size() > std::numeric_limits<size_t>::max() / sizeof(phi::dtype::float16)) return false;
    *folded = constants.CreateConstantWriter(values.size() * sizeof(phi::dtype::float16));
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t channel = scales.size() == 1 ? 0 : i / channel_size;
        const float  real =
            (static_cast<float>(values[i]) - static_cast<float>(zps[channel])) * static_cast<float>(scales[channel]);
        phi::dtype::float16 value(real);
        if (!std::isfinite(static_cast<float>(value))) {
            throw std::invalid_argument("SE dequantized weight must be finite in fp16");
        }
        std::memcpy(folded->data() + i * sizeof(value), &value, sizeof(value));
    }
    return true;
}

bool ValidateSeGateEncoding(::pir::Operation * se, const TensorDataContext & constants) {
    const auto scale = se->operand_source(7);
    const auto zp    = se->operand_source(8);
    if (!scale || !zp) {
        return false;
    }
    if (!ValueDtype(scale).isa<::pir::Float32Type>() || !ValueDtype(zp).isa<::pir::Int8Type>()) {
        throw std::invalid_argument("SE sigmoid encoding requires f32 scale and i8 zero point");
    }
    const auto scales = constants.Read(scale);
    const auto zps    = constants.Read(zp);
    if (scales.empty() || zps.empty()) {
        return false;
    }
    if (scales.size() != 1 || zps.size() != 1 || !std::isfinite(scales[0]) || scales[0] <= 0) {
        throw std::invalid_argument("SE sigmoid encoding must be per-tensor with a finite positive scale");
    }
    return true;
}

// Collapse an int8 -> f32 -> int8 boundary into one pd_op.requantize_linear.
// Both halves must be ordinary per-tensor boundaries with readable scalar
// parameters, and the real-valued middle must not be observable (a graph
// output), because the rewrite removes it. A DQ with other real consumers
// stays; only the consuming Q is replaced, so one shared DQ feeding several
// target encodings becomes one requantize per edge.
bool TryFuseRequantize(::pir::Operation *          q,
                       ::pir::Block &              block,
                       std::vector<::pir::Value> * outputs,
                       const TensorDataContext & constants) {
    if (!IsNamed(q, "pd_op.quantize_linear") || q->num_operands() != 3 || q->num_results() != 1) {
        return false;
    }
    auto * dq = q->operand_source(0).defining_op();
    if (!IsNamed(dq, "pd_op.dequantize_linear") || dq->num_operands() != 3 || dq->num_results() != 1) {
        return false;
    }
    // The requant kernel models f32 DQ/Q arithmetic, not an intervening
    // half rounding stage introduced by a closed precision-adjusted region.
    if (!IsPerTensorBoundary(dq, constants) || !IsPerTensorBoundary(q, constants) ||
        !ValueDtype(dq->result(0)).isa<Float32Type>()) {
        return false;
    }
    if (IsOutput(dq->result(0), outputs)) {
        return false;
    }
    if (EncodingMatches(q, dq, q->result(0), &constants) &&
        dq->operand_source(0).type() == q->result(0).type() &&
        ValueDtype(dq->result(0)).isa<Float32Type>() && IsIdentityRoundTrip(dq, constants)) {
        ReplaceValueAndOutputs(q->result(0), dq->operand_source(0), outputs);
        q->Erase();
        return true;
    }
    // The complete per-tensor map lives on the one operator: the replaced DQ->Q
    // pair contributes (in_scale, in_zp) and (out_scale, out_zp). The kernel
    // applies it in a single pass over the integer bytes, so the f32
    // intermediate never exists; the per-implementation arithmetic is
    // documented in doc/tile_compiler/spe_kernel.md.
    auto * requantize = CreateOpBefore(q, block, "pd_op.requantize_linear",
                                       { dq->operand_source(0), dq->operand_source(1), dq->operand_source(2),
                                         q->operand_source(1), q->operand_source(2) },
                                       {}, q->result(0).type());
    ReplaceValueAndOutputs(q->result(0), requantize->result(0), outputs);
    q->Erase();
    // The DQ is left for DCE: it may still have real-domain consumers.
    return true;
}

// Default owns this FP16-intermediate contract. Auxiliary real outputs are
// observable semantics, so leave their original floating normalization intact.
bool TryFuseExtendedNormalization(Operation * compute, Operation * q, Block & block,
                                  std::vector<Value> * outputs, TensorDataContext & constants) {
    if (!compute || !paddle::dialect::IsExtendedNormalization(compute->name()) ||
        compute->num_results() == 0 || compute->result(0).use_count() != 1 || IsOutput(compute->result(0), outputs)) return false;
    for (uint32_t i = 1; i < compute->num_results(); ++i) {
        if (compute->result(i).use_count() || IsOutput(compute->result(i), outputs)) return false;
    }
    const auto floating = [] (Type t) { return t.isa<Float32Type>() || t.isa<Float16Type>(); };
    if (!floating(ValueDtype(compute->result(0)))) return false;
    const auto boundary = [&](Operation * op, bool quantize) {
        if (!op || op->num_operands() != 3 || op->num_results() != 1 ||
            !IsNamed(op, quantize ? "pd_op.quantize_linear" : "pd_op.dequantize_linear")) return false;
        const auto integer = quantize ? op->result(0) : op->operand_source(0);
        if (!ValueDtype(integer).isa<Int8Type>() || !ValueDtype(op->operand_source(2)).isa<Int8Type>() ||
            !floating(ValueDtype(op->operand_source(1))) || paddle::dialect::QuantizationType(op) != "pertensor" ||
            !constants.IsInitializer(op->operand_source(1)) || !constants.IsInitializer(op->operand_source(2))) return false;
        const auto scalar_shape = [](Value value) {
            const auto shape = ValueDims(value);
            return shape.empty() || shape == std::vector<int64_t>{1};
        };
        if (!scalar_shape(op->operand_source(1)) || !scalar_shape(op->operand_source(2))) return false;
        const auto scale = constants.Read(op->operand_source(1)), zero = constants.Read(op->operand_source(2));
        if (const auto attr = op->attribute("quantize_dtype")) {
            const auto division = attr.dyn_cast<StrAttribute>();
            if (!quantize || !division ||
                (division.AsString() != "float16" && division.AsString() != "float32")) return false;
            if (division.AsString() == "float16" && scale.size() == 1) {
                const float half_scale = static_cast<float>(phi::dtype::float16(static_cast<float>(scale[0])));
                if (!std::isfinite(half_scale) || half_scale <= 0) return false;
            }
        }
        return scale.size() == 1 && zero.size() == 1 && std::isfinite(scale[0]) && scale[0] > 0 &&
               std::isfinite(float(1.0 / scale[0])) && zero[0] >= -128 && zero[0] <= 127;
    };
    if (!boundary(q, true)) return false;
    const bool skip = compute->name() == "pd_op.skip_simplified_layer_norm";
    const size_t base = skip ? 4 : (compute->name() == "pd_op.instance_norm" || compute->name() == "pd_op.group_norm") ? 3 : 2;
    std::vector<Operation *> dqs;
    for (size_t slot = 0; slot < (skip ? 2 : 1); ++slot) {
        auto * dq = compute->operand_source(slot).defining_op();
        if (!boundary(dq, false) || !floating(ValueDtype(dq->result(0)))) return false;
        dqs.push_back(dq);
    }
    auto operands = compute->operands_source();
    if (operands.size() != base + (skip ? 6 : 4)) return false;
    for (size_t i = base; i < operands.size(); ++i) if (operands[i]) return false;
    for (size_t i = skip ? 2 : 1; i < base; ++i) {
        if (operands[i] && !floating(ValueDtype(operands[i]))) return false;
    }
    auto attrs = compute->attributes();
    attrs["precision"] = StrAttribute::get(q->ir_context(), "int8");
    if (const auto division = q->attribute("quantize_dtype")) attrs["quantize_dtype"] = division;
    if (skip || compute->name() == "pd_op.simplified_layer_norm") {
        attrs["output_mask"] = Int64Attribute::get(q->ir_context(), 1);
    }
    const auto scale = [&](Value value) {
        if (ValueDtype(value).isa<Float32Type>()) return value;
        const auto v = constants.Read(value);
        return constants.RegisterF32(&block, ValueDims(value), {float(v[0])});
    };
    size_t param = base;
    for (size_t i = 0; i < dqs.size(); ++i) {
        operands[i] = dqs[i]->operand_source(0);
        operands[param++] = scale(dqs[i]->operand_source(1));
        operands[param++] = dqs[i]->operand_source(2);
        attrs["quantize_type_" + std::to_string(i)] = StrAttribute::get(q->ir_context(), "pertensor");
    }
    operands[param++] = scale(q->operand_source(1));
    operands[param] = q->operand_source(2);
    attrs["quantize_type_out"] = StrAttribute::get(q->ir_context(), "pertensor");
    auto * fused = CreateOpBefore(q, block, compute->name(), operands, attrs, q->result(0).type());
    CopySourceProvenance(compute->result(0), fused->result(0));
    ReplaceValueAndOutputs(q->result(0), fused->result(0), outputs);
    q->Erase();
    compute->Erase();
    return true;
}

bool QuantizableLayerNorm(Operation * op) {
    if (op->num_operands() < 3 || op->num_results() != 1 || !op->operand_source(0) ||
        !op->operand_source(1) || !op->operand_source(2)) return false;
    const auto input = op->operand_source(0);
    const auto shape = ValueDims(input);
    int64_t elements;
    if (!ValueDtype(input).isa<Float32Type>() || op->result(0).type() != input.type() ||
        shape.empty() || !static_tensor::Product(shape, &elements)) return false;
    int64_t axis = -1;
    for (const auto & item : op->attributes()) {
        const auto & key = item.first;
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
        if (key == "precision") {
            const auto value = item.second.dyn_cast<StrAttribute>();
            if (!value || value.AsString() != "float") return false;
        } else if (key == "axis" || key == "stash_type") {
            const auto i64 = item.second.dyn_cast<Int64Attribute>();
            const auto i32 = item.second.dyn_cast<Int32Attribute>();
            if (!i64 && !i32) return false;
            const int64_t value = i64 ? i64.data() : i32.data();
            if (key == "axis") axis = value;
            else if (value != 0 && value != 1) return false;
        } else if (key == "epsilon") {
            const auto f32 = item.second.dyn_cast<FloatAttribute>();
            const auto f64 = item.second.dyn_cast<DoubleAttribute>();
            if (!f32 && !f64) return false;
            const double value = f32 ? f32.data() : f64.data();
            if (!std::isfinite(value) || value < 0) return false;
        } else return false;
    }
    if (axis < -static_cast<int64_t>(shape.size()) || axis >= static_cast<int64_t>(shape.size())) return false;
    axis = paddle::dialect::LayerNormAxis(shape.size(), axis);
    for (uint32_t slot = 1; slot < 3; ++slot) {
        const auto parameter = op->operand_source(slot);
        if (!ValueDtype(parameter).isa<Float32Type>() ||
            !paddle::dialect::LayerNormAffineMatches(shape, axis, ValueDims(parameter))) return false;
    }
    for (uint32_t slot = 3; slot < op->num_operands(); ++slot) if (op->operand_source(slot)) return false;
    return true;
}


// Default keeps the floating source domain explicit. Promote immutable half
// scales only after all validation; the runtime encoding ABI stays F32/I8.
bool TryFuseDefaultPointwise(Operation * q, Block & block, std::vector<Value> * outputs,
                             TensorDataContext & constants,
                             bool * commit_started) {
    auto * compute = q->operand_source(0).defining_op();
    if (!SupportsDefaultPointwiseQdq(compute, q, constants)) return false;
    for (auto use = q->result(0).use_begin(); use != q->result(0).use_end(); ++use) {
        auto * dq = use->owner();
        if (IsNamed(dq, "pd_op.dequantize_linear") && !EncodingMatches(q, dq, q->result(0), &constants)) return false;
    }
    const auto name = compute->name();
    const size_t data_count = ::common::pointwise_quantization::DefaultUnaryKind(name) ? 1 : 2;
    auto attrs = compute->attributes();
    attrs["compute_dtype"] = StrAttribute::get(q->ir_context(),
        ValueDtype(compute->result(0)).isa<Float16Type>() ? "float16" : "float32");
    attrs["precision"] = StrAttribute::get(q->ir_context(), "int8");
    if (const auto division = q->attribute("quantize_dtype")) attrs["quantize_dtype"] = division;
    if (name == "pd_op.clip") {
        ::common::pointwise_quantization::ClipBounds bounds;
        if (!ReadConstantClipBounds(compute, &constants, &bounds)) return false;
        attrs["min"] = FloatAttribute::get(q->ir_context(), bounds.minimum);
        attrs["max"] = FloatAttribute::get(q->ir_context(), bounds.maximum);
    }
    std::vector<Value> operands(paddle::dialect::QuantizationOperandCount(name));
    std::vector<Operation *> boundaries;
    for (size_t i = 0; i < data_count; ++i) {
        auto * dq = compute->operand_source(i).defining_op();
        operands[i] = dq->operand_source(0);
        boundaries.push_back(dq);
    }
    boundaries.push_back(q);
    // No mutation precedes this point. Folded scales are owned initializers;
    // observed source DQ operations retain their original encodings and dtype.
    if (commit_started) *commit_started = true;
    for (size_t i = 0; i < boundaries.size(); ++i) {
        auto scale = boundaries[i]->operand_source(1);
        if (ValueDtype(scale).isa<Float16Type>()) {
            scale = constants.RegisterF32(&block, ValueDims(scale),
                                           { static_cast<float>(constants.Read(scale)[0]) });
        }
        operands[data_count + 2 * i] = scale;
        operands[data_count + 2 * i + 1] = boundaries[i]->operand_source(2);
        const auto suffix = i == data_count ? std::string("out") : std::to_string(i);
        attrs["quantize_type_" + suffix] = StrAttribute::get(q->ir_context(), "pertensor");
        attrs.erase("quant_axis_" + suffix);
    }
    auto * fused = CreateOpBefore(q, block, name, operands, attrs, q->result(0).type());
    CopySourceProvenance(compute->result(0), fused->result(0));
    ReplaceValueAndOutputs(q->result(0), fused->result(0), outputs);
    q->Erase();
    compute->Erase();
    return true;
}

bool TryFuse(::pir::Operation *          q,
             ::pir::Block &              block,
             std::vector<::pir::Value> * outputs,
             TensorDataContext &       constants,
             bool *                      commit_started,
             const std::set<QdqBinding> * extensions = nullptr) {
    if (!IsNamed(q, "pd_op.quantize_linear") || q->num_operands() != 3) return false;
    auto * compute = q->operand_source(0).defining_op();
    if (!compute) return false;
    const auto name = compute->name();
    // Extended normalization can have additional statistics results. Its
    // matcher validates their visibility before binding the primary output.
    if (paddle::dialect::IsExtendedNormalization(name)) {
        return extensions && extensions->count(QdqBinding::Normalization) &&
               TryFuseExtendedNormalization(compute, q, block, outputs, constants);
    }
    if (compute->num_results() != 1 || compute->result(0).use_count() != 1 ||
        IsOutput(compute->result(0), outputs)) return false;
    const bool pointwise = ::common::pointwise_quantization::DefaultUnaryKind(name) ||
                           ::common::pointwise_quantization::DefaultBinaryKind(name);
    if (extensions && pointwise) {
        return extensions->count(QdqBinding::ExtendedPointwise) &&
               TryFuseDefaultPointwise(q, block, outputs, constants, commit_started);
    }
    // Only the two families above preserve explicit division rounding.
    if (q->HasAttribute("quantize_dtype")) return false;
    bool runtime_matmul = false;
    if (name == "pd_op.mean" || name == "pd_op.sum") {
        if (!extensions || !extensions->count(QdqBinding::Reduction) ||
            !SupportsDefaultReductionQdq(compute, q, constants)) return false;
    } else if (extensions) {
        runtime_matmul = extensions->count(QdqBinding::RuntimeMatmul) &&
                         SupportsRuntimeMatmulQdq(compute, q, constants);
        if (!runtime_matmul) return false;
    }
    const bool pointwise_clip = name == "pd_op.clip";
    if (pointwise_clip && !SupportsDefaultPointwiseQdq(compute, q, constants)) return false;
    if (pointwise && !SupportsTileCompilerPointwiseQdq(compute, q, constants)) return false;
    if (paddle::dialect::IsLocalMaxPool(name) || name == "pd_op.poolnd_global_max") {
        return false;  // Transport DQ through MaxPool; never fuse output requantization into it.
    }
    if (name == "pd_op.conv1d" || name == "pd_op.conv3d") {
        const bool fused = TryFuseConv(compute, q, block, outputs, constants, /*next=*/nullptr);
        if (fused && commit_started) *commit_started = true;
        return fused;
    }
    if (name == "pd_op.gelu") {
        if (compute->num_operands() < 1 || !compute->operand_source(0)) return false;
        if (!ValueDtype(compute->operand_source(0)).isa<Float32Type>() ||
            compute->result(0).type() != compute->operand_source(0).type()) return false;
        for (uint32_t i = 1; i < compute->num_operands(); ++i) if (compute->operand_source(i)) return false;
        for (const auto & item : compute->attributes()) {
            const auto & key = item.first;
            if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
            const auto value = item.second.dyn_cast<StrAttribute>();
            if (key == "precision" && value && value.AsString() == "float") continue;
            if (key == "approximate" && value && (value.AsString() == "none" || value.AsString() == "tanh")) continue;
            return false;
        }
    }
    const bool layer_norm = name == "pd_op.layer_norm";
    if (layer_norm && !QuantizableLayerNorm(compute)) return false;
    const size_t count = paddle::dialect::QuantizationOperandCount(name);
    if (!count) {
        return false;
    }
    // Explicit real-domain activation bounds are not implied by the output
    // encoding. Keep that computation and its QDQ when the integer epilogue
    // cannot preserve it; reject before registering any folded constants.
    if (const auto activation = compute->attribute("activation")) {
        const auto value = activation.dyn_cast<::pir::StrAttribute>();
        if (!value || (!value.AsString().empty() && value.AsString() != "None")) {
            return false;
        }
    }
    auto precision = compute->attribute("precision");
    if (precision && precision.dyn_cast<::pir::StrAttribute>().AsString() == "int8") {
        return false;
    }

    const bool transpose = IsConvTranspose(compute);
    const bool                      dense      = name == "pd_op.conv2d" || name == "pd_op.conv2d_expand" || name == "pd_op.matmul" || transpose;
    const bool                      se         = name == "pd_op.se_module";
    const bool                      unary      = count == 5 || paddle::dialect::IsLocalAveragePool(name);
    std::vector<size_t>             data_slots = dense ? std::vector<size_t>{ 0, 1 } :
                                                 se    ? std::vector<size_t>{ 0, 1, 3 } :
                                                 (unary || layer_norm) ? std::vector<size_t>{ 0 } :
                                                         std::vector<size_t>{ 0, 1 };
    std::vector<::pir::Operation *> dqs;
    for (size_t slot : data_slots) {
        auto * dq = compute->operand_source(slot).defining_op();
        if (!IsNamed(dq, "pd_op.dequantize_linear")) {
            return false;
        }
        dqs.push_back(dq);
    }
    // The extension matcher above admits only an unpacked RHS. Shared
    // MatMul instead requires the persistent weight preparation contract.
    if (name == "pd_op.matmul" && !runtime_matmul &&
        !HasPackedMatmulWeight(dqs[1]->operand_source(0), dqs[1]->operand_source(2), constants)) return false;
    if (transpose && !ValidateConvTransposeQdq(compute, q, constants)) return false;
    // A valid asymmetric signed convolution retains both decodes and the
    // original bias. Other dense kernels keep their own weight contracts.
    if (IsConv(compute) && ConvBoundarySupported(dqs[1], constants, 0, true) &&
        constants.IsInitializer(dqs[1]->operand_source(0)) && HasNonzeroWeightZeroPoint(dqs[1], constants)) return false;
    if (layer_norm && (!IsPerTensorBoundary(q, constants) || !IsPerTensorBoundary(dqs[0], constants) ||
        ValueDims(dqs[0]->operand_source(0)) != ValueDims(dqs[0]->result(0)) ||
        ValueDims(q->result(0)) != ValueDims(compute->result(0)))) return false;
    if (!ValidateQuantization(q, constants, -1, false)) {
        return false;
    }
    // A following DQ must interpret the encoding actually performed by Q.
    for (auto use = q->result(0).use_begin(); use != q->result(0).use_end(); ++use) {
        auto * dq = use->owner();
        if (IsNamed(dq, "pd_op.dequantize_linear") &&
            !EncodingMatches(q, dq, q->result(0), &constants)) {
            return false;
        }
    }
    for (size_t i = 0; i < dqs.size(); ++i) {
        const bool weight = (dense || se) && i > 0 && !runtime_matmul;
        int64_t    axis   = weight ? (transpose ? 1 : 0) : -1;
        if (name == "pd_op.matmul" && weight) {
            const auto trans = compute->attribute("transB");
            axis             = trans && trans.dyn_cast<::pir::BoolAttribute>().data() ? 0 : 1;
        }
        // SE folds real weights to FP16; it does not use symmetric integer FC
        // arithmetic. Preserve nonzero weight zero points during that fold.
        if (!ValidateQuantization(dqs[i], constants, axis, weight && !se)) {
            return false;
        }
        if (weight && !constants.IsInitializer(dqs[i]->operand_source(0))) {
            return false;
        }
    }
    using Writer = TensorDataContext::ConstantWriter;
    Writer folded_weights[]{Writer(0), Writer(0)};
    if (se) {
        if (!ValidateSeGateEncoding(compute, constants) || !EvaluateSeWeight(dqs[1], constants, &folded_weights[0]) ||
            !EvaluateSeWeight(dqs[2], constants, &folded_weights[1])) {
            return false;
        }
    }
    std::vector<::pir::Value> operands(count);
    for (size_t i = 0; i < data_slots.size(); ++i) {
        operands[data_slots[i]] = dqs[i]->operand_source(0);
    }
    if (paddle::dialect::IsLocalAveragePool(name)) operands[1] = compute->operand_source(1);
    if (layer_norm) {
        // Affine parameters stay in the real domain, including runtime SSA
        // dependencies. They are neither feature maps nor folded dense bias.
        operands[1] = compute->operand_source(1);
        operands[2] = compute->operand_source(2);
    }
    std::vector<std::vector<float>> folded_biases(count);
    if (dense || se) {
        const std::vector<size_t> bias_slots = se ? std::vector<size_t>{ 2, 4 } : std::vector<size_t>{ 2 };
        for (size_t slot : bias_slots) {
            auto bias = compute->num_operands() > slot ? compute->operand_source(slot) : ::pir::Value();
            if (!bias) {
                continue;
            }
            if (transpose) {
                const auto bd = ValueDims(bias);
                const auto od = ValueDims(compute->result(0));
                if (bd.size() != 1 || od.size() < 3 || od.size() > 5 || bd[0] != od.back()) return false;
            }
            if (name == "pd_op.conv2d" || name == "pd_op.conv2d_expand" || se) {
                const auto weight_dims = ValueDims(operands[slot - 1]);
                const auto bias_dims   = ValueDims(bias);
                if (weight_dims.size() != 4 || bias_dims.size() != 1 || bias_dims[0] != weight_dims[0]) {
                    throw std::invalid_argument("QDQ Conv/SE bias must have one value per logical output channel");
                }
            }
            try {
                if (!EvaluateBias(bias, constants, &operands[slot], &folded_biases[slot])) {
                    return false;
                }
            } catch (const std::invalid_argument &) {
                return false;
            }
        }
    }
    // From here exceptions are compilation failures, not validation rejection.
    // The structural SE caller may only roll back before this point.
    if (commit_started) {
        *commit_started = true;
    }
    // Commit folded initializers only after every boundary and bias is valid.
    // A rejected SE candidate must not accumulate orphaned FC1 bias constants.
    for (size_t slot = 0; slot < folded_biases.size(); ++slot) {
        if (!folded_biases[slot].empty()) {
            operands[slot] = constants.RegisterF32(&block, ValueDims(compute->operand_source(slot)),
                                                   folded_biases[slot]);
        } else if (operands[slot] && ValueDtype(operands[slot]).isa<Float16Type>()) {
            operands[slot] = CreateOpBefore(
                compute, block, "pd_op.cast", {operands[slot]},
                {{"dtype", paddle::dialect::DataTypeAttribute::get(compute->ir_context(), phi::DataType::FLOAT32)}},
                WithDtype(operands[slot], Float32Type::get(compute->ir_context())))->result(0);
        }
    }
    if (se) {
        for (size_t i = 0; i < 2; ++i) {
            const size_t slot = data_slots[i + 1];
            const auto type = qdq::WithDtype(compute->operand_source(slot), Float16Type::get(compute->ir_context()));
            operands[slot] = constants.RegisterBuffer(block, type, std::move(folded_weights[i]).Finish());
        }
    }
    size_t param = (dense || layer_norm) ? 3 : se ? 5 : paddle::dialect::IsLocalAveragePool(name) ? 2 : unary ? 1 : 2;
    auto   attrs = compute->attributes();
    if (pointwise_clip) {
        ::common::pointwise_quantization::ClipBounds bounds;
        if (!ReadConstantClipBounds(compute, &constants, &bounds)) return false;
        attrs["min"] = FloatAttribute::get(q->ir_context(), bounds.minimum);
        attrs["max"] = FloatAttribute::get(q->ir_context(), bounds.maximum);
    }
    for (size_t i = 0; i < (se ? 1 : dqs.size()); ++i) {
        operands[param++] = dqs[i]->operand_source(1);
        operands[param++] = dqs[i]->operand_source(2);
        const auto suffix = std::to_string(data_slots[i]);
        const auto quantize_type = paddle::dialect::QuantizationType(dqs[i]);
        attrs["quantize_type_" + suffix] = ::pir::StrAttribute::get(q->ir_context(), quantize_type);
        if (quantize_type == "perchannel") {
            attrs["quant_axis_" + suffix] = ::pir::Int64Attribute::get(
                q->ir_context(), paddle::dialect::QuantizationAxis(dqs[i]->attributes()));
        } else {
            attrs.erase("quant_axis_" + suffix);
        }
    }
    if (se) {
        operands[param++] = compute->operand_source(7);
        operands[param++] = compute->operand_source(8);
    }
    operands[param++]       = q->operand_source(1);
    operands[param]         = q->operand_source(2);
    attrs["precision"]      = ::pir::StrAttribute::get(q->ir_context(), "int8");
    if (pointwise) attrs["compute_dtype"] = StrAttribute::get(q->ir_context(), "float32");
    attrs["quantize_type_out"] = ::pir::StrAttribute::get(q->ir_context(), paddle::dialect::QuantizationType(q));
    attrs.erase("quant_axis_out");  // Fused activation outputs are per-tensor.
    auto * fused = CreateOpBefore(q, block, name, operands, attrs, q->result(0).type());
    CopySourceProvenance(compute->result(0), fused->result(0));
    ReplaceValueAndOutputs(q->result(0), fused->result(0), outputs);
    q->Erase();
    compute->Erase();
    // DCE owns input cleanup, including shared DQs and graph-output roots.
    return true;
}

}  // namespace

bool SupportsDefaultReductionQdq(const Operation * compute, const Operation * output,
                                 const TensorDataContext & constants) {
    if (!compute || (compute->name() != "pd_op.mean" && compute->name() != "pd_op.sum") ||
        compute->num_operands() != 1 || compute->num_results() != 1 || !output ||
        output->name() != "pd_op.quantize_linear" ||
        !ValueDtype(compute->result(0)).isa<Float32Type>() ||
        !IsPerTensorBoundary(const_cast<Operation *>(output), constants)) return false;
    auto * dq = compute->operand_source(0).defining_op();
    return IsNamed(dq, "pd_op.dequantize_linear") && IsPerTensorBoundary(dq, constants) &&
           ValueDtype(dq->result(0)).isa<Float32Type>();
}

bool SupportsRuntimeMatmulQdq(const Operation * compute, const Operation * output, const TensorDataContext & constants) {
    if (!compute || compute->name() != "pd_op.matmul" || compute->num_operands() != 9 ||
        compute->num_results() != 1 || !output || output->name() != "pd_op.quantize_linear") return false;
    auto * q = const_cast<Operation *>(output);
    if (!IsPerTensorBoundary(q, constants)) return false;
    const auto real_type = ValueDtype(compute->result(0));
    if (!real_type.isa<Float32Type>()) return false;
    std::vector<double> scales;
    for (size_t slot : {size_t(0), size_t(1)}) {
        auto * dq = compute->operand_source(slot).defining_op();
        if (!IsNamed(dq, "pd_op.dequantize_linear") || !IsPerTensorBoundary(dq, constants) ||
            ValueDtype(dq->result(0)) != real_type || ValueDims(dq->operand_source(0)).empty()) return false;
        if (slot == 1 && HasPackedMatmulWeight(dq->operand_source(0), dq->operand_source(2), constants)) return false;
        scales.push_back(constants.Read(dq->operand_source(1)).front());
    }
    for (const char * name : {"alpha", "beta"}) {
        const auto attr = compute->attribute(name);
        if (attr && (!attr.isa<FloatAttribute>() || attr.dyn_cast<FloatAttribute>().data() != 1.0f)) return false;
    }
    const auto output_scale = constants.Read(output->operand_source(1)).front();
    const float combined = scales[0] * scales[1] / output_scale;
    if (!std::isfinite(combined) || combined <= 0 || !std::isfinite(float(1.0 / output_scale))) return false;
    if (const auto bias = compute->operand_source(2)) {
        const auto dims = ValueDims(bias), result = ValueDims(compute->result(0));
        if (dims.size() != 1 || result.empty() || dims[0] < 0 || dims[0] != result.back()) return false;
        Value direct; std::vector<float> folded;
        try {
            if (!EvaluateBias(bias, constants, &direct, &folded)) return false;
        } catch (const std::invalid_argument &) {
            return false;
        }
    }
    return true;
}

static bool ValidatePointwiseQdq(const Operation * compute, const Operation * output,
                                 const TensorDataContext & constants, bool allow_bridge) {
    if (!compute || !output || compute->num_results() != 1) return false;
    const auto & kind = compute->name();
    const bool supported_kind = allow_bridge ?
        (::common::pointwise_quantization::DefaultUnaryKind(kind) || ::common::pointwise_quantization::DefaultBinaryKind(kind)) :
        (::common::pointwise_quantization::TileCompilerUnaryKind(kind) || ::common::pointwise_quantization::TileCompilerBinaryKind(kind));
    if (!supported_kind) return false;
    try {
        const bool unary = ::common::pointwise_quantization::DefaultUnaryKind(kind);
        const size_t data_count = unary ? 1 : 2;
        const auto compute_dtype = ValueDtype(compute->result(0));
        if (compute->num_operands() < data_count ||
            (!compute_dtype.isa<Float32Type>() && !(allow_bridge && compute_dtype.isa<Float16Type>())) ||
            !ConvBoundarySupported(output, constants, -1, allow_bridge, allow_bridge) || output->name() != "pd_op.quantize_linear" ||
            output->operand_source(0) != compute->result(0) ||
            ValueDims(output->result(0)) != ValueDims(compute->result(0))) return false;
        ::common::pointwise_quantization::ClipBounds clip_bounds;
        if (kind == "pd_op.clip") {
            if (!ReadConstantClipBounds(compute, &constants, &clip_bounds)) return false;
        } else {
            for (size_t slot = data_count; slot < compute->num_operands(); ++slot)
                if (compute->operand_source(slot)) return false;
        }
        if (kind == "pd_op.mod") {
            const auto fmod = compute->attribute("fmod");
            int64_t    val  = 0;
            if (auto v = fmod.dyn_cast<Int64Attribute>()) {
                val = v.data();
            } else if (auto v = fmod.dyn_cast<Int32Attribute>()) {
                val = v.data();
            } else {
                return false;
            }
            if (val != 1) return false;
        }
        for (const auto & attribute : compute->attributes()) {
            const auto & key = attribute.first;
            if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0 || IsSourceProvenance(key)) continue;
            if (key == "precision") {
                const auto precision = attribute.second.dyn_cast<StrAttribute>();
                if (precision && precision.AsString() == "float") continue;
            }
            // Pointwise dispatch consumes the canonical pd_op attributes.
            const bool float_parameter =
                (kind == "pd_op.leaky_relu" && key == "negative_slope") ||
                ((kind == "pd_op.elu" || kind == "pd_op.celu") && key == "alpha") ||
                (kind == "pd_op.selu" && (key == "alpha" || key == "scale")) ||
                (kind == "pd_op.hard_sigmoid" && (key == "slope" || key == "offset")) ||
                (kind == "pd_op.swish" && key == "beta") ||
                (kind == "pd_op.shrink" && (key == "bias" || key == "lambd")) ||
                (kind == "pd_op.thresholded_relu" && key == "alpha") ||
                (kind == "pd_op.clip" && (key == "min" || key == "max"));
            if (kind == "pd_op.clip" && (key == "min" || key == "max")) {
                // ReadConstantClipBounds already applied operand precedence and
                // validated the bound that actually participates in execution.
                continue;
            }
            if (float_parameter) {
                if (auto value = attribute.second.dyn_cast<FloatAttribute>()) {
                    if (!std::isnan(value.data()) && (kind == "pd_op.clip" || std::isfinite(value.data()))) continue;
                }
                if (auto value = attribute.second.dyn_cast<DoubleAttribute>()) {
                    if (!std::isnan(value.data()) && (kind == "pd_op.clip" || std::isfinite(value.data()))) continue;
                }
            }
            if (kind == "pd_op.softplus" && (key == "beta" || key == "threshold")) {
                const double expected = key == "beta" ? 1.0 : 20.0;
                if (auto value = attribute.second.dyn_cast<FloatAttribute>()) { if (value.data() == expected) continue; }
                if (auto value = attribute.second.dyn_cast<DoubleAttribute>()) { if (value.data() == expected) continue; }
            }
            if (kind == "pd_op.gelu" && key == "approximate") {
                if (attribute.second.isa<BoolAttribute>()) continue;
                if (auto value = attribute.second.dyn_cast<StrAttribute>()) {
                    if (value.AsString() == "none" || value.AsString() == "tanh") continue;
                }
            }
            if (kind == "pd_op.mod" && key == "fmod") {
                if (auto value = attribute.second.dyn_cast<Int64Attribute>(); value && value.data() == 1) continue;
                if (auto value = attribute.second.dyn_cast<Int32Attribute>(); value && value.data() == 1) continue;
            }
            return false;
        }
        float scales[2] = {1, 1};
        int input_zero = 0;
        for (size_t slot = 0; slot < data_count; ++slot) {
            const auto value = compute->operand_source(slot);
            const auto * dq = value ? value.defining_op() : nullptr;
            if (!ConvBoundarySupported(dq, constants, -1, allow_bridge) || dq->name() != "pd_op.dequantize_linear" ||
                ValueDtype(value) != compute_dtype || ValueDims(value) != ValueDims(dq->operand_source(0))) return false;
            scales[slot] = static_cast<float>(constants.Read(dq->operand_source(1))[0]);
            if (slot == 0) input_zero = static_cast<int>(constants.Read(dq->operand_source(2))[0]);
        }
        const float output_scale = static_cast<float>(constants.Read(output->operand_source(1))[0]);
        const int output_zero = static_cast<int>(constants.Read(output->operand_source(2))[0]);
        if (const auto division = output->attribute("quantize_dtype").dyn_cast<StrAttribute>();
            division && division.AsString() == "float16") {
            const float half_scale = static_cast<float>(phi::dtype::float16(output_scale));
            if (!std::isfinite(half_scale) || half_scale <= 0) return false;
        }
        if (allow_bridge)
            return ::common::pointwise_quantization::ValidEncoding(scales[0], scales[1], output_scale, output_zero, !unary);
        if (kind == "pd_op.clip")
            return ::common::pointwise_quantization::NativeClipEncodingSupported(
                scales[0], input_zero, output_scale, output_zero, clip_bounds);
        return ::common::pointwise_quantization::NativeEncodingSupported(
            kind, scales[0], scales[1], output_scale, output_zero);
    } catch (const std::invalid_argument &) {
        return false;
    }
}

bool SupportsDefaultPointwiseQdq(const Operation * compute, const Operation * output, const TensorDataContext & constants) {
    return ValidatePointwiseQdq(compute, output, constants, true);
}

bool SupportsTileCompilerPointwiseQdq(const Operation * compute, const Operation * output, const TensorDataContext & constants) {
    return ValidatePointwiseQdq(compute, output, constants, false);
}

bool IsQdqConvolution(const Operation * op) {
    return IsConv(op) || IsConvTranspose(op);
}

bool SupportsConvQdq(const Operation * compute, const Operation * output, const TensorDataContext & constants,
                     bool extended_real_output) {
    return CanFuseConv(compute, output, constants, extended_real_output, false);
}

// The prepared FP32 multiplier is dynamic_scale * weight_scale. The dynamic
// quantizer requires both its scale and reciprocal to be finite for every frame.
bool DynamicDenseScaleSafe(double scale, float max_activation_scale) {
    constexpr float max_float = std::numeric_limits<float>::max();
    return scale >= double(std::numeric_limits<float>::denorm_min()) * max_float &&
           scale * double(max_activation_scale) <= max_float;
}

bool MatmulInt32AccumulationSafe(Value weight, bool transposed, const TensorDataContext & constants) {
    if (!weight || !ValueDtype(weight).isa<Int8Type>() || !constants.IsInitializer(weight)) return false;
    const auto dims = ValueDims(weight);
    if (dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0) return false;
    if (constants.Int8Data(weight).empty()) return false;
    const auto reduction = dims[transposed ? 1 : 0];
    // A centered activation has magnitude at most 255. For most weights the
    // dtype bound proves all raw dot products and corrections without a scan.
    constexpr int64_t limit = std::numeric_limits<int32_t>::max() / 255;
    if (reduction <= limit / 128) return true;
    const auto statistics = constants.ReduceInt8(weight, transposed ? 0 : 1);
    return std::all_of(statistics->begin(), statistics->end(), [](const auto & channel) {
        return channel.l1 <= limit;
    });
}

static bool TryBindRealMatmul(Operation * mm, Block & block, std::vector<Value> * outputs,
                              TensorDataContext & constants, Block::Iterator & next,
                              bool real_matmul, bool dynamic_matmul, bool packed_only = false) {
    if (!IsNamed(mm, "pd_op.matmul") || mm->num_operands() != 9 || mm->num_results() != 1 ||
        !mm->operand_source(0) || !mm->operand_source(1)) return false;
    const auto real = mm->result(0), activation = mm->operand_source(0);
    const auto dtype = ValueDtype(real);
    if ((!dtype.isa<Float16Type>() && !dtype.isa<Float32Type>()) ||
        ValueDtype(activation) != dtype || ValueDtype(mm->operand_source(1)) != dtype) return false;
    for (uint32_t slot = 3; slot < 9; ++slot) if (mm->operand_source(slot)) return false;
    for (const auto & [key, attr] : mm->attributes()) {
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0 || IsSourceProvenance(key)) continue;
        if (key == "precision" && attr.isa<StrAttribute>() && attr.dyn_cast<StrAttribute>().AsString() == "float") continue;
        if (key == "out_dtype" && attr.isa<paddle::dialect::DataTypeAttribute>() &&
            attr.dyn_cast<paddle::dialect::DataTypeAttribute>().data() ==
                (dtype.isa<Float16Type>() ? phi::DataType::FLOAT16 : phi::DataType::FLOAT32)) continue;
        if ((key == "transA" || key == "transB") && attr.isa<BoolAttribute>()) continue;
        if ((key == "alpha" || key == "beta") && attr.isa<FloatAttribute>() && attr.dyn_cast<FloatAttribute>().data() == 1.f) continue;
        return false;
    }
    auto * lhs = activation.defining_op();
    auto * rhs = mm->operand_source(1).defining_op();
    if (!IsNamed(rhs, "pd_op.dequantize_linear") || rhs->num_operands() != 3 || !rhs->operand_source(0)) return false;
    const auto weight = rhs->operand_source(0);
    const auto a = ValueDims(activation), b = ValueDims(weight);
    if (a.empty() || b.empty() || b != ValueDims(mm->operand_source(1))) return false;
    const auto ta = mm->attribute<BoolAttribute>("transA"), tb = mm->attribute<BoolAttribute>("transB");
    const bool trans_a = ta && ta.data(), trans_b = tb && tb.data();
    if ((trans_a && a.size() == 1) || (trans_b && b.size() == 1)) return false;
    const auto n_axis = b.size() == 1 ? 0 : b.size() - (trans_b ? 2 : 1);
    const auto columns = b.size() == 1 ? 1 : b[n_axis];
    const auto rhs_k = b.size() == 1 ? b[0] : b[b.size() - (trans_b ? 1 : 2)];
    const auto lhs_k = a[a.size() - (trans_a ? 2 : 1)];
    if (rhs_k >= 0 && lhs_k >= 0 && rhs_k != lhs_k) return false;
    const auto k = rhs_k >= 0 ? rhs_k : lhs_k;
    auto bias = mm->operand_source(2);
    if (bias && (columns < 0 || ValueDims(bias) != std::vector<int64_t>{ columns } ||
                 (!ValueDtype(bias).isa<Float16Type>() && !ValueDtype(bias).isa<Float32Type>()))) return false;

    auto * dynamic_q = SignedDynamicEncoding(activation);
    const bool quantize = !IsNamed(lhs, "pd_op.dequantize_linear");
    const bool live = quantize || dynamic_q;
    if ((live && !dynamic_matmul) || (!dynamic_q && !real_matmul)) return false;
    if (!ConvBoundarySupported(rhs, constants, n_axis, real_matmul)) return false;
    const bool packed = HasPackedMatmulWeight(weight, rhs->operand_source(2), constants);
    if ((!real_matmul || packed_only) && (!packed || trans_a)) return false;
    if (packed_only && (a.size() != 2 || (bias && !constants.IsInitializer(bias)))) return false;
    if (packed) {
        if (!MatmulInt32AccumulationSafe(weight, trans_b, constants) ||
            !WeightDecodePreservesRealValues(rhs, constants, n_axis)) return false;
    } else {
        // A and B may both change. The runtime kernel computes both zero-point
        // corrections for a uniform RHS zero point and one scale per column.
        const auto zeros = constants.Read(rhs->operand_source(2));
        if ((b.size() == 1 && paddle::dialect::QuantizationType(rhs) != "pertensor") ||
            std::adjacent_find(zeros.begin(), zeros.end(), std::not_equal_to<double>()) != zeros.end() || k < 0 ||
            k > INT32_MAX / (4 * 128 * 128) || !ActivationDecodePreservesRealValues(rhs, constants)) return false;
    }
    if (quantize && !CanQuantizeDenseActivation(mm, constants)) return false;
    if (!live && (!ConvBoundarySupported(lhs, constants, -1, true) ||
                  !ActivationDecodePreservesRealValues(lhs, constants))) return false;

    const auto ws = constants.Read(rhs->operand_source(1));
    bool split;
    if (live) {
        const float max_scale = MaxDynamicActivationScale(dynamic_q);
        split = !std::all_of(ws.begin(), ws.end(), [=](double w) { return DynamicDenseScaleSafe(w, max_scale); });
    } else {
        const float sx = constants.Read(lhs->operand_source(1)).front();
        split = !std::all_of(ws.begin(), ws.end(), [=](double w) { return CombinedDenseScaleSafe(sx, w); });
    }
    if (split && !std::all_of(ws.begin(), ws.end(), ScaledInt32FitsFloat)) return false;

    auto * output = DenseRealOutput(mm, outputs);
    const auto result = output->result(0);
    auto operands = mm->operands_source();
    if (quantize) dynamic_q = QuantizeDenseActivation(mm, block).operation();
    operands[0] = live ? dynamic_q->result(0) : lhs->operand_source(0);
    const auto sx = live ? dynamic_q->result(1) : WidenDenseScale(lhs->operand_source(1), block, constants);
    operands[3] = split ? constants.RegisterF32(&block, {}, {1.f}) : sx;
    operands[4] = live ? dynamic_q->result(2) : lhs->operand_source(2);
    operands[1] = weight;
    operands[5] = WidenDenseScale(rhs->operand_source(1), block, constants);
    operands[6] = rhs->operand_source(2);
    if (bias && ValueDtype(bias).isa<Float16Type>()) {
        Builder builder(mm->ir_context(), &block, Block::Iterator(*mm));
        bias = builder.Build<paddle::dialect::CastOp>(bias, phi::DataType::FLOAT32).result(0);
    }
    operands[2] = split ? Value{} : bias;
    auto attrs = mm->attributes();
    auto * ctx = mm->ir_context();
    attrs["precision"] = StrAttribute::get(ctx, "int8");
    attrs["out_dtype"] = paddle::dialect::DataTypeAttribute::get(ctx,
        !split && ValueDtype(result).isa<Float16Type>() ? phi::DataType::FLOAT16 : phi::DataType::FLOAT32);
    attrs["quantize_type_0"] = StrAttribute::get(ctx, "pertensor");
    const auto rhs_mode = paddle::dialect::QuantizationType(rhs);
    attrs["quantize_type_1"] = StrAttribute::get(ctx, rhs_mode);
    if (rhs_mode == "perchannel") attrs["quant_axis_1"] = Int64Attribute::get(ctx, n_axis);
    Value fused = CreateOpBefore(mm, block, mm->name(), operands, attrs,
                        split ? WithDtype(result, Float32Type::get(ctx)) : result.type())->result(0);
    CopySourceProvenance(real, fused);
    if (split) fused = ApplyDeferredDenseScale(mm, block, fused, sx, bias, ValueDtype(result));
    ReplaceValueAndOutputs(result, fused, outputs);
    EraseDensePair(mm, output, &next);
    return true;
}

bool TryFuseQdq(::pir::Operation *          q,
                ::pir::Block &              block,
                std::vector<::pir::Value> * outputs,
                TensorDataContext &       constants,
                bool *                      commit_started) {
    if (commit_started) {
        *commit_started = false;
    }
    return TryFuse(q, block, outputs, constants, commit_started);
}

QdqFusionPass::QdqFusionPass(bool allow_native_requantization)
    : ::pir::Pass("qdq_fusion_pass", 2), allow_native_requantization_(allow_native_requantization) {}

QdqFusionPass::QdqFusionPass(std::set<QdqBinding> bindings, bool dynamic_matmul, bool allow_native_requantization)
    : ::pir::Pass("qdq_fusion_pass", 2), allow_native_requantization_(allow_native_requantization),
      extended_(true), bindings_(std::move(bindings)),
      dynamic_matmul_(dynamic_matmul) {}

// Advance before rewriting so erasing the candidate is safe. Keep the
// phase boundary: revisit newly inserted or newly enabled earlier matches
// only after finishing the current sweep.
template <typename Rewrite>
static void SweepToFixpoint(Block & block, Rewrite rewrite) {
    bool changed;
    do {
        changed = false;
        for (auto next = block.begin(); next != block.end();) {
            auto * candidate = &*next++;
            if (rewrite(candidate, next)) changed = true;
        }
    } while (changed);
}

// Runtime INT8 MatMul checks padded K. Both supported K tiles (8 and 16)
// must fit before the frontend can select an integer reduction.
static bool MatmulRequantizationSafe(Operation * mm, const TensorDataContext & constants) {
    if (mm->num_operands() != 9 || !mm->operand_source(1)) return false;
    auto * rhs = mm->operand_source(1).defining_op();
    if (!IsNamed(rhs, "pd_op.dequantize_linear") || rhs->num_operands() != 3) return false;
    const auto weight = rhs->operand_source(0);
    const auto trans = mm->attribute<BoolAttribute>("transB");
    const bool trans_b = trans && trans.data();
    if (HasPackedMatmulWeight(weight, rhs->operand_source(2), constants)) {
        return MatmulInt32AccumulationSafe(weight, trans_b, constants);
    }
    const auto dims = ValueDims(weight);
    if (dims.empty()) return false;
    const auto k = dims.size() == 1 ? dims.front() : dims[dims.size() - (trans_b ? 1 : 2)];
    constexpr int64_t max_k = INT32_MAX / (4 * 128 * 128);
    return k >= 0 && k <= max_k / 16 * 16;
}

// Only the final producer binding may relax division. Transport, bias folding,
// standalone Q and rejected matches must see the original ONNX encoding.
static bool TryBindOutput(Operation * q, Block & block, std::vector<Value> * outputs,
                          TensorDataContext & constants, const std::set<QdqBinding> * extensions,
                          bool allow_native_requantization) {
    if (!allow_native_requantization || !IsNamed(q, "pd_op.quantize_linear") || !q->HasAttribute("quantize_dtype") ||
        !ConvBoundarySupported(q, constants, -1, false, true) || !q->operand_source(0) ||
        !ValueDtype(q->operand_source(0)).isa<Float32Type>()) {
        return TryFuse(q, block, outputs, constants, nullptr, extensions);
    }
    auto * compute = q->operand_source(0).defining_op();
    if (!compute) return false;
    const auto division = q->attribute<StrAttribute>("quantize_dtype");
    const float scale = static_cast<float>(constants.Read(q->operand_source(1)).front());
    const float divisor = division.AsString() == "float16" ? static_cast<float>(phi::dtype::float16(scale)) : scale;
    if (!std::isfinite(divisor) || divisor <= 0.f || !std::isfinite(1.f / scale) ||
        (IsNamed(compute, "pd_op.matmul") && !MatmulRequantizationSafe(compute, constants))) {
        return TryFuse(q, block, outputs, constants, nullptr, extensions);
    }

    // The normal matcher validates encodings, users and graph outputs. A new
    // Conv2D binding must also prove its accumulator and epilogue bounds.
    q->erase_attribute("quantize_dtype");
    bool committing = false;
    try {
        if ((!IsConv(compute) || CanFuseConv(compute, q, constants, false, false)) &&
            TryFuse(q, block, outputs, constants, &committing, extensions)) {
            return true;  // The binding consumed Q.
        }
    } catch (...) {
        if (!committing) q->set_attribute("quantize_dtype", division);
        throw;
    }
    q->set_attribute("quantize_dtype", division);
    return false;
}

void QdqFusionPass::Run(::pir::Operation * op) {
    if (!::pir::GraphTensors(*this)) {
        return;
    }
    auto & constants = *::pir::GraphTensors(*this);
    auto * outputs   = ::pir::GraphOutputs(*this);
    auto & block = op->dyn_cast<::pir::ModuleOp>().block();
    if (extended_) {
        // Bind explicit output encodings first. A scoped pass never performs
        // the shared binder's bias approximation or requantization cleanup.
        if (!bindings_.empty()) {
            SweepToFixpoint(block, [&](Operation * candidate, Block::Iterator &) {
                return TryBindOutput(candidate, block, outputs, constants, &bindings_, allow_native_requantization_);
            });
        }
        const bool real_matmul = bindings_.count(QdqBinding::RealMatmul);
        const bool real_conv = bindings_.count(QdqBinding::RealConv);
        if (!real_matmul && !dynamic_matmul_ && !real_conv) return;
        SweepToFixpoint(block, [&](Operation * candidate, Block::Iterator & next) {
            if ((real_matmul || dynamic_matmul_) &&
                TryBindRealMatmul(candidate, block, outputs, constants, next, real_matmul, dynamic_matmul_)) {
                return true;
            }
            return real_conv && IsQdqConvolution(candidate) && !HasQuantizeConsumer(candidate) &&
                   (TryFuseConv(candidate, nullptr, block, outputs, constants, &next, /*extended_real_output=*/true) ||
                    TryFuseConv(candidate, nullptr, block, outputs, constants, &next, true, /*quantize_activation=*/true));
        });
        return;
    }
    // Fold only single-path dense bias before producer Qs are bound to INT8.
    SweepToFixpoint(block, [&](Operation * candidate, Block::Iterator &) {
        return TryFoldSingleMatmulBias(candidate, block, outputs, constants);
    });
    SweepToFixpoint(block, [&](Operation * candidate, Block::Iterator & next) {
        // Constant, symmetric RHS and an existing activation DQ can use the
        // shared MMT4D lowering. Runtime matrices and new quantizers stay opt-in.
        return TryBindOutput(candidate, block, outputs, constants, nullptr, allow_native_requantization_) ||
               (IsNamed(candidate, "pd_op.matmul") && !HasQuantizeConsumer(candidate) &&
                TryBindRealMatmul(candidate, block, outputs, constants, next, /*real_matmul=*/true,
                                  /*dynamic_matmul=*/false, /*packed_only=*/true)) ||
               (IsConv(candidate) && !HasQuantizeConsumer(candidate) &&
                TryFuseConv(candidate, nullptr, block, outputs, constants, &next));
    });
    // Only the DQ->Q boundaries left after binding may become requantizations.
    SweepToFixpoint(block, [&](Operation * candidate, Block::Iterator &) {
        return TryFuseRequantize(candidate, block, outputs, constants);
    });
}

std::unique_ptr<::pir::Pass> CreateQdqFusionPass(bool allow_native_requantization) {
    return std::make_unique<QdqFusionPass>(allow_native_requantization);
}

std::unique_ptr<::pir::Pass> CreateExtendedQdqFusionPass(std::set<QdqBinding> bindings, bool dynamic_matmul,
                                                        bool allow_native_requantization) {
    return std::make_unique<QdqFusionPass>(std::move(bindings), dynamic_matmul, allow_native_requantization);
}

QdqLegalizePass::QdqLegalizePass() : ::pir::Pass("qdq_legalize_pass", 2) {}

void QdqLegalizePass::Run(::pir::Operation * op) {
    if (!::pir::GraphTensors(*this)) return;
    const auto & constants = *::pir::GraphTensors(*this);
    auto * outputs = ::pir::GraphOutputs(*this);
    auto & block = op->dyn_cast<::pir::ModuleOp>().block();
    SweepToFixpoint(block, [&](Operation * candidate, Block::Iterator &) {
        return TryLegalizeConcat(candidate, block, outputs, constants) || TryLegalizeSplit(candidate, block, constants);
    });
}

std::unique_ptr<::pir::Pass> CreateQdqLegalizePass() {
    return std::make_unique<QdqLegalizePass>();
}

}  // namespace pir

REGISTER_IR_PASS(qdq_fusion_pass, pir::QdqFusionPass);
REGISTER_IR_PASS(qdq_legalize_pass, pir::QdqLegalizePass);
