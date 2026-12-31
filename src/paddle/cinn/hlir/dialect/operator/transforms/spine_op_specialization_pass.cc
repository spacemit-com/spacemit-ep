// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_constant_preparation.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_dense_quantization.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"
#include "spe_kernel_data_types.h"
#include "paddle/common/conv_transpose_storage.h"
#include "paddle/common/conv_transpose_quantization.h"
#include "paddle/common/ddim.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/transpose_rewrite_pass.h"
#include "paddle/phi_meta/core/dim_utils.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/pass/pass.h"
#include "utils/node_helper.h"
#include "paddle/common/pool_geometry.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "spe_kernel_op_types.h"

namespace cinn::dialect::ir {
namespace {

// The channel count the fused im2col pack reads physically. It is an
// instantiation property of that kernel family, not a tuning knob: the pack's
// reduction domain is `kernel_w * channel_align`, and the wrapper asserts the
// resulting K-block count. The expanded convolution therefore admits only
// producers whose channel axis is aligned to it.
constexpr int64_t kExpandChannelAlign = 4;

using ::paddle::dialect::CastOp;
using ::paddle::dialect::Conv2dDirectOp;
using ::paddle::dialect::Conv2dDirectPackWeightOp;
using ::paddle::dialect::Conv2dDwOp;
using ::paddle::dialect::Conv2dDwPackWeightOp;
using ::paddle::dialect::Conv2dGdwOp;
using ::paddle::dialect::Conv2dGdwPackWeightOp;
using ::paddle::dialect::Conv2dExpandIm2colMmt4dOp;
using ::paddle::dialect::Conv2dIm2colMmt4dOp;
using ::paddle::dialect::Conv2dMmt4dPackWeightOp;
using ::paddle::dialect::Conv2dOp;
using ::paddle::dialect::DenseTensorType;
using ::paddle::dialect::MatmulMmt4dConstantOp;
using ::paddle::dialect::MatmulMmt4dOp;
using ::paddle::dialect::MatmulMmt4dPackWeightOp;
using ::paddle::dialect::MatmulOp;
using ::paddle::dialect::Pool1DAvgOp;
using ::paddle::dialect::Pool1DMaxOp;
using ::paddle::dialect::Pool3DAvgOp;
using ::paddle::dialect::Pool3DMaxOp;
using ::paddle::dialect::Pool2DAvgOp;
using ::paddle::dialect::Pool2DMaxOp;
using ::paddle::dialect::PoolNdGlobalAvgOp;
using ::paddle::dialect::PoolNdGlobalMaxOp;
using ::paddle::dialect::PermuteExpandSingleAxisOp;
using ::paddle::dialect::SEModuleOp;
using ::paddle::dialect::SpineEpilogue;

// Materialize the decided HP mode and prepared precision as the complete mask.
// Null bounds represent an unbounded clip; lowering forwards this attribute.
int64_t DenseEpilogue(bool hp_bias, const std::string & precision, ::pir::Type output_dtype = {}) {
    if (precision == "int8" && output_dtype && !output_dtype.isa<::pir::Int8Type>()) {
        PADDLE_ENFORCE_EQ(output_dtype.isa<::pir::Float32Type>() || output_dtype.isa<::pir::Float16Type>(),
                          true, ::common::errors::InvalidArgument("INT8 dequant output must be f16 or f32"));
        return hp_bias ? SpineEpilogue::kHpDequant | SpineEpilogue::kHpAddBias | SpineEpilogue::kRelu :
                         SpineEpilogue::kAddBiasRelu | SpineEpilogue::kDequant;
    }
    const int64_t requant = hp_bias ? SpineEpilogue::kHpRequant : SpineEpilogue::kRequant;
    return (hp_bias ? SpineEpilogue::kHpAddBias : SpineEpilogue::kAddBias) | SpineEpilogue::kRelu |
           (precision == "int8" ? requant : 0);
}

std::vector<int64_t> OutputShape(::pir::Operation * op) {
    const auto tensor_type = op->result(0).type().dyn_cast<DenseTensorType>();
    return ::common::vectorize<int64_t>(tensor_type.dims());
}

std::vector<int64_t> ValueShape(const ::pir::Value & value) {
    const auto tensor_type = value.type().dyn_cast<DenseTensorType>();
    return tensor_type ? ::common::vectorize<int64_t>(tensor_type.dims()) : std::vector<int64_t>{};
}

// Ordinary mmt4d / dwconv consume f32 bias. Normalize preparation to f32;
// HP specialization casts the final prepared value to f16. PrepackHoist moves
// initializer-fed casts into module_init; runtime bias casts stay in forward.
::pir::Value CastBiasToF32(::pir::Builder & builder, const ::pir::Value & bias) {
    if (!bias) {
        return bias;
    }
    const auto tensor_type = bias.type().dyn_cast<DenseTensorType>();
    if (!tensor_type || !tensor_type.dtype().isa<::pir::Float16Type>()) {
        return bias;
    }
    auto casted = builder.Build<CastOp>(bias, ::phi::DataType::FLOAT32);
    return casted.result(0);
}

// Read only a provable constant bias closure. This does not fold or allocate
// execution state: its original Cast/DQ/copy operations remain explicit PIR.
std::vector<double> ReadPreparedBias(::pir::Value value, const ::pir::TensorDataContext & context) {
    auto values = context.Read(value);
    if (!values.empty() || !value) return values;
    auto * producer = value.defining_op();
    if (!producer) return {};
    if ((producer->name() == "pd_op.cast" || producer->name() == "pd_op.copy") && producer->num_operands() == 1) {
        values = ReadPreparedBias(producer->operand_source(0), context);
        const auto type = value.type().dyn_cast<DenseTensorType>();
        if (!type || (!type.dtype().isa<::pir::Float32Type>() && !type.dtype().isa<::pir::Float16Type>())) return {};
        for (auto & scalar : values) {
            scalar = type.dtype().isa<::pir::Float16Type>() ?
                static_cast<float>(static_cast<_spe_fp16_>(static_cast<float>(scalar))) : static_cast<float>(scalar);
        }
        return values;
    }
    if ((producer->name() == "pd_op.squeeze" || producer->name() == "pd_op.reshape") && producer->num_operands() >= 1) {
        const auto inner = producer->operand_source(0);
        if (inner && inner.defining_op() && inner.defining_op()->name() == "pd_op.dequantize_linear") {
            try {
                ::pir::Value direct;
                std::vector<float> folded;
                if (!::pir::EvaluateBias(value, context, &direct, &folded, true)) return {};
                return direct ? context.Read(direct) : std::vector<double>(folded.begin(), folded.end());
            } catch (const std::invalid_argument &) {
                return {};
            }
        }
        return ReadPreparedBias(inner, context);
    }
    if (producer->name() == "pd_op.dequantize_linear") {
        try {
            ::pir::Value direct;
            std::vector<float> folded;
            if (!::pir::EvaluateBias(value, context, &direct, &folded, true)) return {};
            return direct ? context.Read(direct) : std::vector<double>(folded.begin(), folded.end());
        } catch (const std::invalid_argument &) {
            return {};
        }
    }
    return {};
}

// The packed column reduction is stored in s32. Dynamic quantization
// prepares -sum(W) and applies a signed zero point at execution time.
bool ColumnCorrectionSafe(const ::pir::TensorDataContext & constants, ::pir::Value weight,
                          int64_t axis, int64_t channels, bool dynamic_zero, int64_t zero) {
    const auto codes = constants.Int8Data(weight);
    if (codes.empty()) return false;
    const auto logical_k = codes.size() / channels;
    const auto multiplier = dynamic_zero ? 128 : std::max<int64_t>(1, std::abs(zero));
    if (logical_k <= static_cast<size_t>(INT32_MAX / multiplier / 128)) return true;
    const auto exact = constants.ReduceInt8(weight, axis);
    for (const auto & channel : *exact) {
        if (channel.sum < INT32_MIN || channel.sum > INT32_MAX) return false;
        const auto fits = [&](int64_t zp) {
            const int64_t correction = -zp * channel.sum;
            return correction >= INT32_MIN && correction <= INT32_MAX;
        };
        if (dynamic_zero ? !(fits(-128) && fits(127) && fits(1)) : !fits(zero)) return false;
    }
    return true;
}

// HP stores the rounded scale separately from the folded column correction.
// Check both half intermediates and the cancellation at the input zero point.
bool HpDequantSafe(float scale, float bias, int64_t zero, int64_t sum, int64_t l1) {
    if (l1 > INT32_MAX / 128 || !std::isfinite(scale) || scale < 0x1p-14f) return false;
    const auto half = [](float x) { return static_cast<float>(static_cast<_spe_fp16_>(x)); };
    const float packed_scale = half(scale);
    const float dot_at_zero = static_cast<float>(zero * sum);
    const volatile float correction = -dot_at_zero * scale;
    const float folded = correction + bias;
    const float packed_bias = half(folded);
    const float bound = static_cast<float>(128 * l1) * packed_scale;
    if (!std::isfinite(packed_scale) || !std::isfinite(packed_bias) ||
        (folded != 0.f && packed_bias == 0.f) || !std::isfinite(bound) || bound > 65504.f ||
        half(bound) + std::abs(packed_bias) > 65504.f) return false;
    return half(half(dot_at_zero * packed_scale) + packed_bias) == half(bias);
}

bool ReadTransB(::pir::Operation * op) {
    const auto attribute = op->attribute("transB");
    return attribute && attribute.dyn_cast<::pir::BoolAttribute>().data();
}

bool ReadTransA(::pir::Operation * op) {
    const auto attribute = op->attribute("transA");
    return attribute && attribute.dyn_cast<::pir::BoolAttribute>().data();
}

// Read the input-transpose permutation for the physical expansion matcher.

std::vector<int64_t> ReadPermAttr(const ::pir::Operation * op) {
    PADDLE_ENFORCE_EQ(op->HasAttribute("perm"), true,
                      ::common::errors::InvalidArgument("transpose op has no perm attribute"));
    const auto array = op->attribute("perm").dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(array), true,
                      ::common::errors::InvalidArgument("transpose perm must be an array attribute"));
    std::vector<int64_t> perm;
    perm.reserve(array.size());
    for (std::size_t i = 0; i < array.size(); ++i) {
        if (const auto v = array.at(i).dyn_cast<::pir::Int32Attribute>()) {
            perm.push_back(v.data());
        } else if (const auto v = array.at(i).dyn_cast<::pir::Int64Attribute>()) {
            perm.push_back(v.data());
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("transpose perm element is not an integer"));
        }
    }
    return perm;
}

// ONNX Gemm computes alpha*A@B + beta*C. The mmt4d epilogue only adds an
// unscaled bias, so a non-unit alpha/beta cannot be represented and the node is
// left generic. Absent attributes default to 1.0 (the ONNX default).
bool GemmScalesAreUnit(::pir::Operation * op) {
    const auto read_scale = [op](const char * name) -> float {
        const auto attribute = op->attribute(name);
        if (!attribute) {
            return 1.0F;
        }
        const auto value = attribute.dyn_cast<::pir::FloatAttribute>();
        return static_cast<bool>(value) ? value.data() : 1.0F;
    };
    return read_scale("alpha") == 1.0F && read_scale("beta") == 1.0F;
}

// Lower vector promotion after QDQ binding so both input decodes and the
// original output quantizer stay adjacent to the semantic MatMul.
::pir::Operation * PromoteMatmulVectors(::pir::Builder & builder, ::pir::Operation * matmul,
                                        std::vector<::pir::Value> * outputs) {
    const bool lhs_vector = ValueShape(matmul->operand_source(0)).size() == 1;
    const bool rhs_vector = ValueShape(matmul->operand_source(1)).size() == 1;
    if (!lhs_vector && !rhs_vector) return matmul;

    builder.set_insertion_point(matmul);
    auto * ctx = builder.ir_context();
    const auto build = [&](const std::string & name, const std::vector<::pir::Value> & inputs,
                           const ::pir::AttributeMap & attrs) {
        return builder.Build(inputs, attrs, ::paddle::dialect::InferMetaForOp(name, inputs, attrs),
                             ctx->GetRegisteredOpInfo(name));
    };
    const auto view = [&](const char * name, ::pir::Value input, const std::vector<::pir::Attribute> & axes) {
        return build(name, {input}, {{"axis", ::pir::ArrayAttribute::get(ctx, axes)}})->result(0);
    };
    auto operands = matmul->operands_source();
    auto attrs = matmul->attributes();
    attrs.erase("sym_shape_str");
    std::vector<::pir::Attribute> squeeze_axes;
    if (lhs_vector) {
        operands[0] = view("pd_op.unsqueeze", operands[0], {::pir::Int64Attribute::get(ctx, 0)});
        attrs["transA"] = ::pir::BoolAttribute::get(ctx, false);
        squeeze_axes.push_back(::pir::Int64Attribute::get(ctx, -2));
    }
    if (rhs_vector) {
        operands[1] = view("pd_op.unsqueeze", operands[1], {::pir::Int64Attribute::get(ctx, 1)});
        attrs["transB"] = ::pir::BoolAttribute::get(ctx, false);
        squeeze_axes.push_back(::pir::Int64Attribute::get(ctx, -1));
    }
    auto * promoted = build(matmul->name(), operands, attrs);
    ::pir::CopySourceProvenance(matmul->result(0), promoted->result(0));
    const auto result = view("pd_op.squeeze", promoted->result(0), squeeze_axes);
    ::pir::ReplaceValueAndOutputs(matmul->result(0), result, outputs);
    matmul->Erase();
    return promoted;
}

// The generic pd_op.conv2d carries its conv geometry as ONNX-style attributes
// (data_format/strides/pads/dilations/kernel_shape/group) verbatim from the
// importer. These readers fall back to the ONNX defaults when an attribute is
// absent so a minimally-annotated node still specializes.
std::string ReadStrOrDefault(::pir::Operation * op, const std::string & name, const std::string & fallback) {
    if (!op->HasAttribute(name)) {
        return fallback;
    }
    const auto attr = op->attribute(name).dyn_cast<::pir::StrAttribute>();
    return attr ? attr.AsString() : fallback;
}

std::vector<int64_t> ReadIntVecOrDefault(::pir::Operation *           op,
                                         const std::string &         name,
                                         const std::vector<int64_t> & fallback) {
    if (!op->HasAttribute(name)) {
        return fallback;
    }
    const auto array = op->attribute(name).dyn_cast<::pir::ArrayAttribute>();
    if (!array) {
        return fallback;
    }
    std::vector<int64_t> result;
    result.reserve(array.size());
    for (std::size_t i = 0; i < array.size(); ++i) {
        if (const auto v = array.at(i).dyn_cast<::pir::Int64Attribute>()) {
            result.push_back(v.data());
        } else if (const auto v = array.at(i).dyn_cast<::pir::Int32Attribute>()) {
            result.push_back(v.data());
        }
    }
    return result;
}

int64_t ReadIntOrDefault(::pir::Operation * op, const std::string & name, int64_t fallback) {
    if (!op->HasAttribute(name)) {
        return fallback;
    }
    const auto attr = op->attribute(name);
    if (const auto v = attr.dyn_cast<::pir::Int64Attribute>()) {
        return v.data();
    }
    if (const auto v = attr.dyn_cast<::pir::Int32Attribute>()) {
        return v.data();
    }
    return fallback;
}

// The EP folds Relu/Clip into the conv's `activation` attribute before the graph
// is imported, so no standalone ReluOp survives for EpilogueFusionPass to match.
// Read the bound here instead; dropping it silently loses the activation.
std::vector<double> ReadFloatVecOrDefault(::pir::Operation *          op,
                                          const std::string &        name,
                                          const std::vector<double> & fallback) {
    if (!op->HasAttribute(name)) {
        return fallback;
    }
    const auto array = op->attribute(name).dyn_cast<::pir::ArrayAttribute>();
    if (!array) {
        return fallback;
    }
    std::vector<double> result;
    result.reserve(array.size());
    for (std::size_t i = 0; i < array.size(); ++i) {
        if (const auto v = array.at(i).dyn_cast<::pir::DoubleAttribute>()) {
            result.push_back(v.data());
        } else if (const auto v = array.at(i).dyn_cast<::pir::FloatAttribute>()) {
            result.push_back(static_cast<double>(v.data()));
        } else if (const auto v = array.at(i).dyn_cast<::pir::Int64Attribute>()) {
            result.push_back(static_cast<double>(v.data()));
        } else if (const auto v = array.at(i).dyn_cast<::pir::Int32Attribute>()) {
            result.push_back(static_cast<double>(v.data()));
        }
    }
    return result;
}

// The epilogue reads a one-element FP32 buffer prepared by module_init.
::pir::Value MaterializeClipBound(::pir::Builder & builder, double value) {
    return ::paddle::dialect::BuildAssignValue(builder, value, { 1 }, ::pir::Float32Type::get(builder.ir_context()));
}

// Resolve the conv/pool `activation` attribute into explicit min/max epilogue
// slots. Relu is clip(0, +inf); an infinite bound stays null so codegen emits
// the dtype limit instead of materializing a constant.
struct ActivationBounds {
    ::pir::Value min;
    ::pir::Value max;
    bool         present{ false };
};

ActivationBounds ResolveActivation(::pir::Builder & builder, ::pir::Operation * op) {
    ActivationBounds  out;
    const std::string activation = ReadStrOrDefault(op, "activation", "");
    if (activation.empty() || activation == "None") {
        return out;
    }
    PADDLE_ENFORCE_NE(ReadStrOrDefault(op, "precision", "float"), std::string("int8"),
                      ::common::errors::InvalidArgument(
                          "int8 QDQ activation must already be represented by the output encoding"));
    double lo = -std::numeric_limits<double>::infinity();
    double hi = std::numeric_limits<double>::infinity();
    if (activation == "Relu") {
        lo = 0.0;
    } else if (activation == "Clip") {
        const auto params = ReadFloatVecOrDefault(op, "activation_params", {});
        if (params.size() >= 1) lo = params[0];
        if (params.size() >= 2) hi = params[1];
    } else {
        // An activation this pass cannot express as a clip must not be dropped.
        PADDLE_THROW(::common::errors::Unimplemented(
            "conv/pool activation '%s' has no MinMaxClip epilogue equivalent", activation.c_str()));
    }
    if (std::isfinite(lo)) out.min = MaterializeClipBound(builder, lo);
    if (std::isfinite(hi)) out.max = MaterializeClipBound(builder, hi);
    out.present = true;
    return out;
}

// Paddings are normalized to [h_begin, w_begin, h_end, w_end]. ONNX accepts a
// scalar [p] or symmetric [ph, pw] which expand to all four sides.
std::vector<int64_t> NormalizePaddings(const std::vector<int64_t> & pads) {
    if (pads.size() == 1) {
        return { pads[0], pads[0], pads[0], pads[0] };
    }
    if (pads.size() == 2) {
        return { pads[0], pads[1], pads[0], pads[1] };
    }
    if (pads.size() == 4) {
        return pads;
    }
    return { 0, 0, 0, 0 };
}

// Keep the logical weight contract beside the packed algorithm. ReCompile
// derives output geometry from current activation types without unpacking or
// re-specializing immutable weights.
void PreserveAlgorithmGeometry(::pir::Operation * source, ::pir::Operation * algorithm) {
    std::vector<::pir::Attribute> shape;
    for (auto dim : ValueShape(source->operand_source(1)))
        shape.push_back(::pir::Int64Attribute::get(source->ir_context(), dim));
    algorithm->set_attribute("logical_weight_shape", ::pir::ArrayAttribute::get(source->ir_context(), shape));
    if (algorithm->name() != "pd_op.conv2d_expand_im2col_mmt4d") {
        if (const auto padding = source->attribute("padding_algorithm")) algorithm->set_attribute("padding_algorithm", padding);
    }
}

bool IsConv(::pir::Operation * op) {
    return op->name() == "pd_op.conv1d" || op->name() == "pd_op.conv2d" || op->name() == "pd_op.conv3d";
}

bool IsConvTranspose(::pir::Operation * op) {
    return op->name() == "pd_op.conv1d_transpose" || op->name() == "pd_op.conv2d_transpose" ||
           op->name() == "pd_op.conv3d_transpose";
}

const ::pir::Operation * ActivationQuantizer(::pir::Value codes, ::pir::Value zero_point) {
    const auto * producer = codes.defining_op();
    return producer && producer->name() == "pd_op.dynamic_quantize_linear" &&
           codes == producer->result(0) && zero_point == producer->result(2) ? producer : nullptr;
}

bool ChannelsLast(const std::string & format) {
    return format == "NWC" || format == "NHWC" || format == "NDHWC";
}

// Kernel and immutable RHS packing depend on channel/reduction dimensions, not
// batch, spatial extents or matrix row count. Unknown runtime geometry remains
// symbolic while the same algorithm/packing contract survives redispatch.
bool HasFixedReduction(::pir::Operation * op) {
    if (op->num_operands() < 2 || !op->operand_source(0) || !op->operand_source(1)) return false;
    const auto x = ValueShape(op->operand_source(0));
    const auto w = ValueShape(op->operand_source(1));
    if (w.empty() || !std::all_of(w.begin(), w.end(), [](int64_t extent) { return extent > 0; })) return false;
    if (IsConv(op)) {
        if (x.size() < 3 || x.size() > 5 || w.size() != x.size()) return false;
        const auto axis = ChannelsLast(ReadStrOrDefault(op, "data_format", "NHWC")) ? x.size() - 1 : 1;
        const auto group = ReadIntOrDefault(op, "group", 1);
        PADDLE_ENFORCE_GT(group, 0, ::common::errors::InvalidArgument("Conv groups must be positive"));
        PADDLE_ENFORCE_LE(w[1], std::numeric_limits<int64_t>::max() / group,
                          ::common::errors::InvalidArgument("Conv channel constraint overflows"));
        if (x[axis] >= 0) {
            PADDLE_ENFORCE_EQ(x[axis], w[1] * group, ::common::errors::InvalidArgument("Conv input channels differ from immutable weight"));
        }
        // The immutable filter proves the only legal runtime IC even when the
        // graph input declares that axis symbolically. Do not freeze its type.
        return true;
    }
    if (IsConvTranspose(op)) {
        if (x.size() < 3 || x.size() > 5 || w.size() != x.size()) return false;
        const auto axis = ChannelsLast(ReadStrOrDefault(op, "data_format", "NHWC")) ? x.size() - 1 : 1;
        const auto group = ReadIntOrDefault(op, "groups", ReadIntOrDefault(op, "group", 1));
        PADDLE_ENFORCE_GT(group, 0, ::common::errors::InvalidArgument("ConvTranspose groups must be positive"));
        PADDLE_ENFORCE_EQ(w[0] % group, 0,
                          ::common::errors::InvalidArgument("ConvTranspose weight channels must divide by group"));
        PADDLE_ENFORCE_LE(w[1], std::numeric_limits<int64_t>::max() / group,
                          ::common::errors::InvalidArgument("ConvTranspose output channel constraint overflows"));
        if (x[axis] >= 0) {
            PADDLE_ENFORCE_EQ(x[axis], w[0],
                              ::common::errors::InvalidArgument("ConvTranspose input channels differ from weight"));
        }
        return true;
    }
    if (op->isa<MatmulOp>()) {
        if (x.size() < 2 || w.size() < 2) return false;
        const auto k = x[x.size() - (ReadTransA(op) ? 2 : 1)];
        const auto wk = w[w.size() - (ReadTransB(op) ? 1 : 2)];
        if (k >= 0) PADDLE_ENFORCE_EQ(k, wk, ::common::errors::InvalidArgument("MatMul contraction dimensions differ"));
        return true;
    }
    return false;
}

// These algorithms still need concrete geometry for their selection policy.
// The check is local: static neighbours in a symbolic graph still lower.
bool HasConcreteGeometry(const ::pir::Operation & op) {
    const auto concrete = [](const ::pir::Value & value) {
        if (!value) return true;
        const auto type = value.type().dyn_cast<DenseTensorType>();
        if (!type) return true;
        const auto shape = ::common::vectorize<int64_t>(type.dims());
        return std::all_of(shape.begin(), shape.end(), [](int64_t extent) { return extent > 0; });
    };
    for (auto operand : op.operands_source()) if (!concrete(operand)) return false;
    for (auto result : op.results()) if (!concrete(result)) return false;
    return true;
}

// The blocking decision is computed once here (policy) and materialized into
// the specialized op attributes (IR). Downstream lowering never re-derives it.
class OpSpecializationPass : public ::pir::Pass {
  public:
    explicit OpSpecializationPass(const common::Target & target, bool disable_float16_epilogue,
                                  OpSpecializationPolicy policy)
        : ::pir::Pass("spine_op_specialization_pass", /*opt_level=*/2),
          caps_(hlir::framework::MakeTargetCapabilities(target)),
          disable_float16_epilogue_(disable_float16_epilogue),
          policy_(policy) {}

    bool CanApplyOn(::pir::Operation * op) const override { return op->isa<::pir::ModuleOp>(); }

    // Record the per-dtype largest input-channel count the shared zero pad
    // vector must cover. conv/pool count their channel axis (data_format
    // aware); matmul counts the lhs trailing contraction dim K — a 1x1/linear
    // matmul has no spatial window, so its slot only ever references the zero
    // vector, but it must still be wide enough if it is ever read.
    void CollectMaxPadInputChannels(const std::vector<::pir::Operation *> & conv_ops,
                                    const std::vector<::pir::Operation *> & matmul_ops,
                                    const std::vector<::pir::Operation *> & pool_ops) {
        const auto record_conv_like = [&](::pir::Operation * op) {
            const std::string data_format = ReadStrOrDefault(op, "data_format", "NHWC");
            const auto shape = ValueShape(op->operand_source(0));
            const std::size_t channel_axis = ChannelsLast(data_format) && !shape.empty() ? shape.size() - 1 : 1;
            RecordPadInputChannel(op->operand_source(0), channel_axis);
        };
        for (auto * conv : conv_ops) {
            record_conv_like(conv);
        }
        for (auto * pool : pool_ops) {
            if (::paddle::dialect::IsLocalAveragePool(pool->name()) || ::paddle::dialect::IsLocalMaxPool(pool->name())) record_conv_like(pool);
        }
        for (auto * matmul : matmul_ops) {
            const auto shape = ValueShape(matmul->operand_source(0));
            if (!shape.empty()) {
                RecordPadInputChannel(matmul->operand_source(0), shape.size() - (ReadTransA(matmul) && shape.size() > 1 ? 2 : 1));
            }
        }
    }

    void RecordPadInputChannel(const ::pir::Value & input, std::size_t channel_axis) {
        const auto tensor_type = input.type().dyn_cast<DenseTensorType>();
        if (!tensor_type) {
            return;
        }
        const auto dims = ::common::vectorize<int64_t>(tensor_type.dims());
        if (channel_axis >= dims.size() || dims[channel_axis] <= 0) {
            return;
        }
        const auto dtype = ::paddle::dialect::TransToPhiDataType(tensor_type.dtype());
        max_pad_ic_[dtype] = std::max(max_pad_ic_[dtype], dims[channel_axis]);
    }

    // One zero pad vector per dtype, materialized lazily at the first window
    // op's insertion point and shared by every pad slot afterwards. The QDQ
    // zero-point round replaces this with real per-channel tensors; until then
    // the slot is explicit but constant-zero.
    ::pir::Value SharedZeroPadVector(::pir::Builder & builder, const ::pir::Value & input) {
        const auto tensor_type = input.type().dyn_cast<DenseTensorType>();
        if (!tensor_type) {
            return ::pir::Value();
        }
        const auto dtype = ::paddle::dialect::TransToPhiDataType(tensor_type.dtype());
        const auto cached = zero_pad_.find(dtype);
        if (cached != zero_pad_.end()) {
            return cached->second;
        }
        const auto ic_it = max_pad_ic_.find(dtype);
        if (ic_it == max_pad_ic_.end() || ic_it->second <= 0) {
            return ::pir::Value();
        }
        const auto pad = ::paddle::dialect::BuildAssignValue(builder, 0.0, { ic_it->second }, tensor_type.dtype());
        zero_pad_.emplace(dtype, pad);
        return pad;
    }

    void Run(::pir::Operation * op) override {
        auto * block = &op->dyn_cast<::pir::ModuleOp>().block();
        // The importer snapshots graph-output value handles; when a specialized
        // op IS a graph output, its old result must be re-pointed to the new
        // result (Value::ReplaceAllUsesWith only rewires IR uses, it leaves the
        // caller's external output handles dangling).
        auto * outputs = ::pir::GraphOutputs(*this);

        std::vector<::pir::Operation *> conv_ops;
        std::vector<::pir::Operation *> conv_transpose_ops;
        std::vector<::pir::Operation *> deform_ops;
        std::vector<::pir::Operation *> patch_embed_ops;
        std::vector<::pir::Operation *> matmul_ops;
        std::vector<::pir::Operation *> pool_ops;
        std::vector<::pir::Operation *> transpose_ops;
        std::vector<::pir::Operation *> se_ops;
        std::vector<::pir::Operation *> lstm_ops;
        std::vector<::pir::Operation *> half_dequantize_ops;
        for (auto & sub : *block) {
            // Transpose decomposition does not require concrete extents and
            // deliberately keeps dynamic moves instead of freezing a reshape.
            const auto & name = sub.name();
            if (IsConv(&sub) && !HasFixedReduction(&sub)) continue;
            if (IsConvTranspose(&sub) &&
                (!HasFixedReduction(&sub) ||
                 (policy_.conv_transpose == OpSpecializationPolicy::ConvTransposePlan::kStatic2dTcm &&
                  !HasConcreteGeometry(sub))))
                continue;
            if (!HasConcreteGeometry(sub) &&
                (sub.isa<SEModuleOp>() || name == "pd_op.softmax" || name == "pd_op.log_softmax")) continue;
            if (IsConv(&sub)) {
                conv_ops.push_back(&sub);
            } else if (name == "pd_op.deform_conv2d" &&
                       policy_.deform_conv2d != OpSpecializationPolicy::DeformConvPlan::kDisabled) {
                deform_ops.push_back(&sub);
            } else if (name == "pd_op.patch_embed" && policy_.patch_embed) {
                patch_embed_ops.push_back(&sub);
            } else if (IsConvTranspose(&sub)) {
                conv_transpose_ops.push_back(&sub);
            } else if (sub.isa<MatmulOp>()) {
                matmul_ops.push_back(&sub);
            } else if (::paddle::dialect::IsLocalAveragePool(sub.name()) || ::paddle::dialect::IsLocalMaxPool(sub.name()) ||
                       sub.isa<PoolNdGlobalAvgOp>() || sub.isa<PoolNdGlobalMaxOp>()) {
                const bool local = ::paddle::dialect::IsLocalAveragePool(sub.name()) || ::paddle::dialect::IsLocalMaxPool(sub.name());
                PADDLE_ENFORCE_EQ(sub.num_operands(), local ? 6U : 5U,
                                  ::common::errors::InvalidArgument("Pool has an invalid fixed operand schema"));
                const auto mb = sub.attribute<::pir::Int64Attribute>("mb");
                const auto nb = sub.attribute<::pir::Int64Attribute>("nb");
                const bool scheduled = sub.HasAttribute("mb") || sub.HasAttribute("nb");
                if (scheduled) {
                    PADDLE_ENFORCE_EQ(nb && nb.data() > 0 && (local ? mb && mb.data() > 0 : !sub.HasAttribute("mb")),
                                      true, ::common::errors::InvalidArgument("Pool has incomplete or invalid scheduling attributes"));
                } else {
                    PADDLE_ENFORCE_EQ(!local || !sub.operand_source(1), true,
                                      ::common::errors::InvalidArgument("Unscheduled Pool cannot contain prepared padding"));
                    pool_ops.push_back(&sub);
                }
            } else if (sub.name() == "pd_op.softmax" || sub.name() == "pd_op.log_softmax") {
                const auto shape = ValueShape(sub.operand_source(0));
                int64_t    axis  = ReadIntOrDefault(&sub, "axis", -1);
                if (axis < 0) {
                    axis += static_cast<int64_t>(shape.size());
                }
                PADDLE_ENFORCE_EQ(axis >= 0 && axis < static_cast<int64_t>(shape.size()), true,
                                  ::common::errors::InvalidArgument("softmax axis out of range"));
                if (axis + 1 < static_cast<int64_t>(shape.size())) {
                    int64_t inner = 1;
                    for (size_t i = axis + 1; i < shape.size(); ++i) {
                        PADDLE_ENFORCE_GT(shape[i], 0,
                                          ::common::errors::InvalidArgument("softmax requires positive dimensions"));
                        PADDLE_ENFORCE_LE(shape[i], std::numeric_limits<int64_t>::max() / inner,
                                          ::common::errors::InvalidArgument("softmax logical suffix overflows"));
                        inner *= shape[i];
                    }
                    const auto columns = hlir::framework::DecideSoftmaxColumnTile(caps_, shape[axis], inner);
                    sub.set_attribute("column_tile", ::pir::Int64Attribute::get(sub.ir_context(), columns));
                }
            } else if (sub.name() == "pd_op.transpose") {
                transpose_ops.push_back(&sub);
            } else if (sub.isa<SEModuleOp>()) {
                se_ops.push_back(&sub);
            } else if (sub.name() == "pd_op.lstm_recurrence") {
                lstm_ops.push_back(&sub);
            } else if (sub.name() == "pd_op.dequantize_linear" &&
                       sub.result(0).type().dyn_cast<DenseTensorType>().dtype().isa<::pir::Float16Type>()) {
                // The 2D INT8 per-tensor kernel writes FP16 directly, including
                // the rounding boundary. Keep the fallback for other forms.
                const auto input_type = sub.operand_source(0).type().dyn_cast<DenseTensorType>();
                if (!input_type.dtype().isa<::pir::Int8Type>() ||
                    paddle::dialect::QuantizationType(&sub) != "pertensor") {
                    half_dequantize_ops.push_back(&sub);
                }
            }
        }

        // The shared zero pad vector is sized by the LARGEST input-channel
        // count per dtype across every window op: the lowering reads only
        // pad[0..IC), so one max-IC vector serves every smaller channel count
        // and the pad slots stay deduplicated by construction (a single
        // pd_op.full def per dtype, which the stage-5 CSE then sees once).
        CollectMaxPadInputChannels(conv_ops, matmul_ops, pool_ops);

        ::pir::Builder builder(::pir::IrContext::Instance(), block);
        for (auto * dq : half_dequantize_ops) {
            const auto half_type = dq->result(0).type().dyn_cast<DenseTensorType>();
            const auto float_type = DenseTensorType::get(
                dq->ir_context(), ::pir::Float32Type::get(dq->ir_context()), half_type.dims(),
                half_type.data_layout(), half_type.lod(), half_type.offset());
            auto attrs = dq->attributes();
            attrs["dtype"] = paddle::dialect::DataTypeAttribute::get(dq->ir_context(), ::phi::DataType::FLOAT32);
            auto * real = ::pir::CreateOpBefore(dq, *block, dq->name(), dq->operands_source(),
                                                attrs, float_type);
            builder.set_insertion_point(dq);
            auto cast = builder.Build<CastOp>(real->result(0), ::phi::DataType::FLOAT16);
            ::pir::ReplaceValueAndOutputs(dq->result(0), cast.result(0), outputs);
            dq->Erase();
        }
        for (auto * conv : conv_ops) {
            if (conv->isa<Conv2dOp>()) RewriteConv2d(builder, conv, outputs);
            else RewriteConvNd(builder, conv, outputs);
        }
        for (auto * conv : deform_ops) {
            RewriteDeformConv2d(builder, conv, outputs);
        }
        for (auto * pe : patch_embed_ops) {
            RewritePatchEmbed(builder, pe, outputs);
        }
        for (auto * conv : conv_transpose_ops) {
            RewriteConvTranspose(builder, conv, outputs);
        }
        for (auto * matmul : matmul_ops) {
            RewriteMatmul(builder, matmul, outputs);
        }
        for (auto * pool : pool_ops) {
            RewritePool(builder, pool, outputs);
        }
        for (auto * transpose : transpose_ops) {
            if (consumed_transposes_.count(transpose) != 0) {
                // Absorbed by the expanded conv rewrite: its result now comes
                // from pd_op.permute_expand_single_axis instead.
                transpose->Erase();
                continue;
            }
            ::pir::RewriteTranspose(builder, transpose, outputs);
        }
        for (auto * se : se_ops) {
            RewriteSEModule(builder, se);
        }
        for (auto * lstm : lstm_ops) {
            RewriteLstmRecurrence(builder, lstm);
        }
    }

  private:
    struct QuantizedPreparation {
        ::pir::Value bias, min, max, pad, scale, correction, out_zp;
        std::string  precision = "float";
    };

    bool ProveInt8HpScaleSafety(::pir::Operation * op) {
        const bool is_patch_embed = op->name() == "pd_op.patch_embed";
        if (ReadStrOrDefault(op, "precision", "float") != "int8" || op->num_operands() != 9U ||
            !::pir::GraphTensors(*this)) { return false; }
        const auto shape = ValueShape(op->operand_source(1));
        auto & context = *::pir::GraphTensors(*this);
        const auto output = ::pir::ValueDtype(op->result(0));
        const bool dequant = output.isa<::pir::Float32Type>() || output.isa<::pir::Float16Type>();
        if (dequant && (op->operand_source(7) || op->operand_source(8))) return false;
        int64_t logical_k = 1, channels = 0;
        if (IsConv(op) || is_patch_embed) {
            if (is_patch_embed && (shape.size() != 4 || ReadIntOrDefault(op, "temporal_repeat", 1) != 1)) {
                return false;
            }
            if (shape.size() < 3 || shape.size() > 5 || shape[0] <= 0) { return false; }
            channels = shape[0];
            for (size_t axis = 1; axis < shape.size(); ++axis) {
                if (shape[axis] <= 0 || logical_k > std::numeric_limits<int64_t>::max() / shape[axis]) { return false; }
                logical_k *= shape[axis];
            }
        } else if (op->isa<MatmulOp>()) {
            if ((!dequant && (!output.isa<::pir::Int8Type>() || !op->operand_source(7) || !op->operand_source(8))) ||
                !context.IsInitializer(op->operand_source(1)) || shape.size() != 2) { return false; }
            channels = shape[ReadTransB(op) ? 0 : 1];
            logical_k = shape[ReadTransB(op) ? 1 : 0];
            if (channels <= 0 || logical_k <= 0) { return false; }
        } else {
            return false;
        }
        for (int slot : { 3, 5, 7 }) {
            if (dequant && slot == 7) continue;
            if (!op->operand_source(slot)) { return false; }
            const auto type = op->operand_source(slot).type().dyn_cast<DenseTensorType>();
            if (!type || !type.dtype().isa<::pir::Float32Type>()) { return false; }
        }
        const auto fs = context.Read(op->operand_source(3));
        const auto ws = context.Read(op->operand_source(5));
        const auto os = dequant ? std::vector<double>{1.0} : context.Read(op->operand_source(7));
        if (fs.size() != 1 || os.size() != 1 || (ws.size() != 1 && ws.size() != static_cast<size_t>(channels))) {
            return false;
        }
        for (const auto & scales : { fs, ws, os }) {
            if (!std::all_of(scales.begin(), scales.end(), [](double value) {
                return std::isfinite(value) && value > 0;
            })) { return false; }
        }
        const auto input_zero = context.Read(op->operand_source(4));
        const auto weight_zero = context.Read(op->operand_source(6));
        const auto output_zero = dequant ? std::vector<double>{0.0} : context.Read(op->operand_source(8));
        if (input_zero.size() != 1 || output_zero.size() != 1 || weight_zero.empty() ||
            !std::all_of(weight_zero.begin(), weight_zero.end(), [](double value) { return value == 0; })) return false;
        const auto weight = op->operand_source(1);
        const auto weights = context.Int8Data(weight);
        if (logical_k > std::numeric_limits<int64_t>::max() / 128 || logical_k > std::numeric_limits<int64_t>::max() / channels ||
            weights.size() != static_cast<size_t>(logical_k * channels)) return false;
        const auto bias_value = op->operand_source(2);
        const auto bias = bias_value ? ReadPreparedBias(bias_value, context) : std::vector<double>{};
        if (bias_value && bias.size() != static_cast<size_t>(channels)) return false;
        ::pir::TensorDataContext::Int8Statistics statistics;
        const size_t axis = op->isa<MatmulOp>() && !ReadTransB(op) ? 1 : 0;
        if (dequant) statistics = context.ReduceInt8(weight, axis);
        // Keep the common preparation kernel's F32 operation order. Scale
        // safety alone is insufficient: the zero-point correction and real
        // bias are folded together before narrowing the HP payload to F16.
        for (int64_t channel = 0; channel < channels; ++channel) {
            const float scale = static_cast<float>(ws[ws.size() == 1 ? 0 : channel]) * static_cast<float>(fs[0]) /
                                static_cast<float>(os[0]);
            if (dequant) {
                const auto & stats = (*statistics)[channel];
                const float real_bias = bias_value ? static_cast<float>(bias[channel]) : 0.f;
                if (!HpDequantSafe(scale, real_bias, static_cast<int64_t>(input_zero[0]), stats.sum, stats.l1))
                    return false;
                continue;
            }
            if (!::spacemit::utils::IsInt8HpRequantScaleSafe(scale, logical_k)) return false;
            const auto fits = [&](int64_t sum) {
                const double column = -input_zero[0] * static_cast<double>(sum);
                if (!std::isfinite(column) || column < INT32_MIN || column > INT32_MAX) return false;
                const volatile float scaled_column = static_cast<float>(column) * scale;
                const float real_bias = bias_value ? static_cast<float>(bias[channel]) / static_cast<float>(os[0]) : 0.f;
                const float corrected = scaled_column + real_bias;
                const float folded = corrected + static_cast<float>(output_zero[0]);
                return std::isfinite(static_cast<float>(static_cast<_spe_fp16_>(folded)));
            };
            // For a fixed channel, folding is monotone in the column sum.
            // Test both endpoints before looking at the actual INT8 codes.
            if (fits(-128 * logical_k) && fits(127 * logical_k)) continue;
            if (!statistics) {
                statistics = context.ReduceInt8(weight, axis);
            }
            if (!fits((*statistics)[channel].sum)) return false;
        }
        return true;
    }

    hlir::framework::InnerTile SelectDenseTile(::pir::Operation * op, hlir::framework::Mmt4dAlgorithm algorithm) {
        // Only pay for the numerical proof when the target, geometry and
        // output storage admit an HP kernel. An unsafe candidate must be
        // reselected because the ordinary epilogue also changes blocking.
        const auto candidate = hlir::framework::DecideInnerTileMMT4D(
            caps_, op, algorithm, true, disable_float16_epilogue_);
        const ::pir::Value compute_val =
            op->name() == "pd_op.patch_embed" ? op->operand_source(1) : op->operand_source(0);
        if (candidate.hp_epilogue && ::pir::ValueDtype(compute_val).isa<::pir::Int8Type>() &&
            !ProveInt8HpScaleSafety(op)) {
            return hlir::framework::DecideInnerTileMMT4D(caps_, op, algorithm, false, disable_float16_epilogue_);
        }
        return candidate;
    }

    // Sized fill tensors cover window gathering and native pack kernels that
    // can read an entire aligned K row. DW kernels read a complete channel block.
    int64_t PadElements(::pir::Value packed, const std::string & format, int64_t channels) {
        const auto shape = ValueShape(packed);
        int64_t required = channels;
        if (format == "nc_kh_kw_nb") {
            PADDLE_ENFORCE_EQ(shape.size(), 4U, ::common::errors::InvalidArgument("depthwise packed rank mismatch"));
            required = shape[0] * shape[3];
        } else if (format == "nc_kh_kw_m_nb") {
            PADDLE_ENFORCE_EQ(shape.size(), 5U,
                              ::common::errors::InvalidArgument("grouped depthwise packed rank mismatch"));
            required = shape[0] * shape[4];
        } else if (format == "nc_kc_kw_nb_kb") {
            PADDLE_ENFORCE_EQ(shape.size(), 6U, ::common::errors::InvalidArgument("direct1d packed rank mismatch"));
            required = shape[2] * shape[5];
        } else if (format == "nc_kc_kh_kw_nb_kb") {
            PADDLE_ENFORCE_EQ(shape.size(), 7U, ::common::errors::InvalidArgument("direct packed rank mismatch"));
            required = shape[2] * shape[6];
        } else {
            PADDLE_ENFORCE_EQ(shape.size() == 4 || shape.size() == 5, true,
                              ::common::errors::InvalidArgument("MMT4D packed rank mismatch"));
            const size_t base = shape.size() - 4;
            required = shape[base + 1] * shape[base + (format == "nc_kc_kb_nb" ? 2 : 3)];
        }
        return std::max(channels, required);
    }

    QuantizedPreparation PrepareQuantization(::pir::Builder &    builder,
                                             ::pir::Operation *  op,
                                             ::pir::Value        bias,
                                             ActivationBounds    act,
                                             int64_t             output_channel_axis,
                                             int64_t             input_channels,
                                             ::pir::Value        packed_weight,
                                             const std::string & weight_format,
                                             bool                hp_bias = false) {
        QuantizedPreparation prepared;
        prepared.bias      = bias;
        prepared.min       = act.min;
        prepared.max       = act.max;
        prepared.precision = ReadStrOrDefault(op, "precision", "float");
        const int64_t pad_elements = PadElements(packed_weight, weight_format, input_channels);
        // Conv and HP preparation require an explicit f32 bias vector even
        // when the original dense operation has no bias.
        if (!bias && (IsConv(op) || hp_bias)) {
            prepared.bias = ::paddle::dialect::BuildAssignValue(
                builder, 0.0, { ValueShape(op->operand_source(1)).at(output_channel_axis) },
                ::pir::Float32Type::get(builder.ir_context()));
        }
        PADDLE_ENFORCE_EQ(prepared.precision == "float" || prepared.precision == "int8", true,
                          ::common::errors::InvalidArgument("unsupported dense operation precision"));
        if (prepared.precision == "float") {
            if (hp_bias && prepared.bias) {
                prepared.bias = builder.Build<CastOp>(prepared.bias, ::phi::DataType::FLOAT16).result(0);
            }
            prepared.pad = ::paddle::dialect::BuildAssignValue(
                builder, 0.0, { pad_elements }, op->operand_source(0).type().dyn_cast<DenseTensorType>().dtype());
            return prepared;
        }
        const bool is_patch_embed = op->name() == "pd_op.patch_embed";
        PADDLE_ENFORCE_EQ(op->num_operands(), 9U,
                          ::common::errors::InvalidArgument("int8 dense operation requires nine operands"));
        PADDLE_ENFORCE_EQ(::pir::GraphTensors(*this) != nullptr, true,
                          ::common::errors::InvalidArgument("int8 specialization requires initializer data context"));
        auto &     context = *::pir::GraphTensors(*this);
        const auto read    = [&](int slot) {
            const auto values = context.Read(op->operand_source(slot));
            PADDLE_ENFORCE_EQ(
                values.empty(), false,
                ::common::errors::InvalidArgument("int8 specialization requires constant quantization parameters"));
            return values;
        };
        const auto result_dtype = op->result(0).type().cast<DenseTensorType>().dtype();
        const bool dequant = result_dtype.isa<::pir::Float32Type>() || result_dtype.isa<::pir::Float16Type>();
        const auto lhs_scale = op->operand_source(3);
        const auto lhs_zero = op->operand_source(4);
        const auto * quantizer = ActivationQuantizer(op->operand_source(0), lhs_zero);
        const bool dynamic_zero = policy_.dynamic_zero_point && dequant && quantizer && (IsConv(op) || op->name() == "pd_op.matmul");
        // A split epilogue uses the live zero point here and the live scale downstream.
        const bool dynamic_scale = dynamic_zero && lhs_scale == quantizer->result(1);
        const auto fs = dynamic_scale ? std::vector<double>{} : read(3);
        const auto fz = dynamic_zero ? std::vector<double>{} : read(4);
        const auto ws = read(5), wz = read(6);
        const auto os = dequant ? std::vector<double>{1.0} : read(7);
        const auto oz = dequant ? std::vector<double>{0.0} : read(8);
        PADDLE_ENFORCE_EQ((dynamic_scale || fs.size() == 1) && (dynamic_zero || fz.size() == 1) &&
                          os.size() == 1 && oz.size() == 1, true,
                          ::common::errors::InvalidArgument("feature and output quantization must be per-tensor"));
        PADDLE_ENFORCE_EQ(std::all_of(wz.begin(), wz.end(), [](double v) { return v == 0; }), true,
                          ::common::errors::InvalidArgument("int8 specialization requires zero weight zero-points"));
        for (const auto & scales : { fs, ws, os }) {
            PADDLE_ENFORCE_EQ(
                std::all_of(scales.begin(), scales.end(), [](double v) { return std::isfinite(v) && v > 0; }), true,
                ::common::errors::InvalidArgument("quantization scales must be positive and finite"));
        }
        const auto weight = op->operand_source(1);
        PADDLE_ENFORCE_EQ(context.IsInitializer(weight), true,
                          ::common::errors::InvalidArgument("int8 specialization requires an initializer weight"));
        for (int slot : { 0, 1, 4, 6, 8 }) {
            if (dequant && slot == 8) continue;
            if (is_patch_embed && slot == 0) {
                const auto type = op->operand_source(slot).type().dyn_cast<DenseTensorType>();
                PADDLE_ENFORCE_EQ(static_cast<bool>(type) &&
                                      (type.dtype().isa<::pir::Int8Type>() || type.dtype().isa<::pir::Float32Type>() ||
                                       type.dtype().isa<::pir::Float16Type>()),
                                  true,
                                  ::common::errors::InvalidArgument("int8 patch_embed x must have i8, f32 or f16 dtype"));
                continue;
            }
            const auto type = op->operand_source(slot).type().dyn_cast<DenseTensorType>();
            PADDLE_ENFORCE_EQ(static_cast<bool>(type) && type.dtype().isa<::pir::Int8Type>(), true,
                              ::common::errors::InvalidArgument("int8 dense data and zero-points must have i8 dtype"));
        }
        for (int slot : { 3, 5, 7 }) {
            if (dequant && slot == 7) continue;
            const auto type = op->operand_source(slot).type().dyn_cast<DenseTensorType>();
            PADDLE_ENFORCE_EQ(static_cast<bool>(type) && type.dtype().isa<::pir::Float32Type>(), true,
                              ::common::errors::InvalidArgument("int8 dense scales must have f32 dtype"));
        }
        PADDLE_ENFORCE_EQ(!bias || bias.type().dyn_cast<DenseTensorType>().dtype().isa<::pir::Float32Type>(), true,
                          ::common::errors::InvalidArgument("int8 dense bias must be real-domain f32"));
        const auto shape = ValueShape(weight);
        PADDLE_ENFORCE_GE(output_channel_axis, 0, ::common::errors::InvalidArgument("invalid output channel axis"));
        PADDLE_ENFORCE_LT(output_channel_axis, static_cast<int64_t>(shape.size()),
                          ::common::errors::InvalidArgument("invalid weight rank"));
        const auto channels = shape[output_channel_axis];
        PADDLE_ENFORCE_EQ(
            ws.size() == 1 || ValueShape(op->operand_source(5)).size() == 1, true,
            ::common::errors::InvalidArgument("per-channel weight scales must be a logical channel vector"));
        PADDLE_ENFORCE_EQ(
            channels > 0 && (ws.size() == 1 || ws.size() == static_cast<size_t>(channels)), true,
            ::common::errors::InvalidArgument("weight scales must be scalar or logical output-channel vectors"));
        PADDLE_ENFORCE_EQ(
            wz.size() == 1 || wz.size() == ws.size(), true,
            ::common::errors::InvalidArgument("weight zero-point shape is incompatible with weight scales"));
        PADDLE_ENFORCE_EQ(
            ColumnCorrectionSafe(context, weight, output_channel_axis, channels, dynamic_zero,
                                 dynamic_zero ? 0 : static_cast<int64_t>(fz.front())),
            true, ::common::errors::InvalidArgument("int8 weight payload or zero-point correction is invalid"));
        const auto denominator = dequant ? ::paddle::dialect::BuildAssignValue(
            builder, 1.0, { 1 }, ::pir::Float32Type::get(builder.ir_context())) : op->operand_source(7);
        QuantizedDenseRecipe recipe;
        recipe.packed_weight  = packed_weight;
        recipe.bias           =
            prepared.bias;
        recipe.feature_scale = lhs_scale;
        recipe.weight_scale   = op->operand_source(5);
        recipe.output_scale   = denominator;
        recipe.feature_zero = lhs_zero;
        recipe.output_zero = dequant ? ::pir::Value{} : op->operand_source(8);
        // HP folds the column correction into real-domain bias. Its preparation
        // uses a neutral output encoding that is never attached to the compute op.
        if (hp_bias && dequant) {
            recipe.output_zero = ::paddle::dialect::BuildAssignValue(
                builder, 0.0, { 1 }, ::pir::Int8Type::get(builder.ir_context()));
        }
        recipe.channels       = channels;
        recipe.weight_format  = weight_format;
        recipe.dynamic_feature_zero = dynamic_zero;
        const auto parameters = BuildDenseQuantization(builder, recipe, hp_bias, bias && !dequant);
        prepared.bias         = parameters.bias;
        prepared.scale        = parameters.scale;
        prepared.correction   = parameters.correction;
        prepared.out_zp       = parameters.output_zero;
        PADDLE_ENFORCE_GT(input_channels, 0,
                          ::common::errors::InvalidArgument("int8 pad requires static input channels"));
        if (dynamic_zero && IsConv(op)) {
            // The Default INT8 Conv uses the current frame's per-tensor zero point for padding.
            prepared.pad = lhs_zero;
        } else {
            // MatMul's K tail multiplies zero-padded weights.
            prepared.pad = ::paddle::dialect::BuildAssignValue(
                builder, dynamic_zero ? 0.0 : fz[0], { pad_elements }, ::pir::Int8Type::get(builder.ir_context()));
        }
        return prepared;
    }

    // int8 Transpose[0,2,3,1] + Conv, specialized as the target-native expanded fused
    // im2col pack: pd_op.permute_expand_single_axis performs the move, the
    // spatial padding and the channel alignment in one contrib op, and
    // pd_op.conv2d_expand_im2col_mmt4d runs the fused pack + mmt4d over a
    // zero-extended weight. Returns true when the pair was replaced.
    //
    // Matching is deliberately narrow, because the expanded algorithm has
    // kernel instantiations only for these cases and the fused pack requires a
    // physically aligned input:
    //   * int8, NHWC, group 1, unit dilation, stride 2;
    //   * a square 3x3 / 6x6 / 7x7 kernel;
    //   * SYMMETRIC paddings -- the runtime derives the H pad from the output
    //     shape, which is only well defined when top == bottom (and the
    //     horizontal split is left-aligned);
    //   * a direct [0,2,3,1] transpose feeding the conv, with the conv as its
    //     single consumer and the transpose not being a graph output;
    //   * 1..4 input channels, i.e. at most one aligned channel group.
    // Anything else keeps the existing specialization.
    bool TryRewriteConv2dExpand(::pir::Builder &             builder,
                                ::pir::Operation *           conv,
                                const std::string &          data_format,
                                const std::vector<int64_t> & strides,
                                const std::vector<int64_t> & paddings,
                                const std::vector<int64_t> & dilations,
                                const std::vector<int64_t> & kernel_size,
                                int64_t                      group,
                                std::vector<::pir::Value> *  outputs) {
        if (ReadStrOrDefault(conv, "precision", "float") != "int8" || data_format != "NHWC" || group != 1) {
            return false;
        }
        const std::vector<int64_t> stride_2{ 2, 2 };
        const std::vector<int64_t> dilation_1{ 1, 1 };
        if (strides != stride_2 || dilations != dilation_1) {
            return false;
        }
        const bool square_ok = kernel_size == std::vector<int64_t>{ 3, 3 } ||
                               kernel_size == std::vector<int64_t>{ 6, 6 } ||
                               kernel_size == std::vector<int64_t>{ 7, 7 };
        if (!square_ok || paddings.size() != 4U) {
            return false;
        }
        if (!std::all_of(paddings.begin(), paddings.end(),
                         [&](int64_t pad) { return pad == paddings.front(); })) {
            return false;
        }

        const ::pir::Value input = conv->operand_source(0);
        auto *             transpose = input.defining_op();
        if (transpose == nullptr || transpose->name() != "pd_op.transpose" || transpose->num_operands() != 1) {
            return false;
        }
        if (input.use_count() != 1) {
            return false;
        }
        if (outputs != nullptr && std::find(outputs->begin(), outputs->end(), input) != outputs->end()) {
            return false;
        }
        const std::vector<int64_t> perm_expected{ 0, 2, 3, 1 };
        if (ReadPermAttr(transpose) != perm_expected) {
            return false;
        }

        const ::pir::Value feature = transpose->operand_source(0);
        const auto         feature_shape = ValueShape(feature);
        const auto         feature_type  = feature.type().dyn_cast<DenseTensorType>();
        if (feature_shape.size() != 4U || !feature_type || !feature_type.dtype().isa<::pir::Int8Type>()) {
            return false;
        }
        const int64_t input_channels = feature_shape[1];
        if (input_channels <= 0 || input_channels > kExpandChannelAlign) {
            return false;
        }

        const ::pir::Value filter = conv->operand_source(1);
        const ::pir::Value bias   = conv->num_operands() > 2 ? conv->operand_source(2) : ::pir::Value();
        const auto         shape  = OutputShape(conv);
        const int64_t      kh     = kernel_size[0];
        const int64_t      kw     = kernel_size[1];
        // The fused pack's reduction domain is the EXPANDED kernel width,
        // aligned to the channel count the pack reads physically.
        const auto tile = SelectDenseTile(conv, hlir::framework::Mmt4dAlgorithm::kExpandedConv);
        const int64_t width_alignment = tile.kb / kExpandChannelAlign;
        const int64_t kw_expand = ((kw + width_alignment - 1) / width_alignment) * width_alignment;

        // The producer's W padding must be widened so the last expanded window
        // ends exactly at the padded tensor's end: the fused pack reads
        // `kw_expand` columns while the true output width comes from the
        // UNEXPANDED `kw`, so without this the final tap reads past the buffer.
        // Equivalently, `(OW - 1) * sw + kw_expand` is the padded width.
        const int64_t input_w  = feature_shape[3];
        const int64_t padded_w = input_w + paddings[1] + paddings[3];
        const int64_t ow       = (padded_w - kw) / strides[1] + 1;
        if (ow <= 0) {
            return false;
        }
        const int64_t target_w = (ow - 1) * strides[1] + kw_expand;
        if (target_w < padded_w || target_w - padded_w > kExpandChannelAlign) {
            return false;
        }
        const std::vector<int64_t> expand_pads{ paddings[0], paddings[1], paddings[2],
                                                paddings[3] + (target_w - padded_w) };

        builder.set_insertion_point(conv);
        // Normalize preparation to f32; HP converts its final bias to f16.
        const ::pir::Value bias_f32 = CastBiasToF32(builder, bias);
        const ActivationBounds act  = ResolveActivation(builder, conv);

        // Weight first: the quantization preparation derives its correction
        // from the packed weight, and the same fill vector it materializes
        // serves the producer's padding.
        auto pack = builder.Build<Conv2dMmt4dPackWeightOp>(filter, tile.nb, tile.kb, tile.perm_inner,
                                                           kExpandChannelAlign, kw_expand);
        const auto prepared = PrepareQuantization(
            builder, conv, bias_f32, act, 0, input_channels, pack.result(0), "nc_kc_nb_kb", tile.hp_epilogue);
        PADDLE_ENFORCE_EQ(static_cast<bool>(prepared.pad), true,
                          ::common::errors::InvalidArgument(
                              "the expanded conv requires a materialized zero-point fill vector"));
        PADDLE_ENFORCE_EQ(prepared.precision == "int8", true,
                          ::common::errors::InvalidArgument("the expanded conv is an int8 algorithm"));

        auto permute = builder.Build<::paddle::dialect::PermuteExpandSingleAxisOp>(
            feature, prepared.pad, /*from=*/1, /*to=*/3, expand_pads, kExpandChannelAlign, "int8");
        const auto remember_array = [&](const char * key, const std::vector<int64_t> & values) {
            std::vector<::pir::Attribute> attrs;
            for (auto value : values) attrs.push_back(::pir::Int64Attribute::get(conv->ir_context(), value));
            permute->set_attribute(key, ::pir::ArrayAttribute::get(conv->ir_context(), attrs));
        };
        remember_array("logical_paddings", paddings);
        remember_array("logical_kernel_size", kernel_size);
        remember_array("strides", strides);
        permute->set_attribute("expanded_kernel_width", ::pir::Int64Attribute::get(conv->ir_context(), kw_expand));
        if (const auto algorithm = conv->attribute("padding_algorithm")) permute->set_attribute("padding_algorithm", algorithm);
        // kernel_size carries the EXPANDED pair: with the producer's zero
        // padding, the ordinary output-size formula over it reproduces the true
        // convolution output, which is what the schedule's geometry uses.
        const std::vector<int64_t> expand_kernel{ kh, kw_expand };
        const std::vector<int64_t> no_padding(4, 0);
        auto                       specialized = builder.Build<::paddle::dialect::Conv2dExpandIm2colMmt4dOp>(
            permute.result(0), pack.result(0), prepared.bias, prepared.min, prepared.max, prepared.pad, shape,
            tile.mb, tile.nb, tile.kb, DenseEpilogue(tile.hp_epilogue, prepared.precision),
            "NHWC", strides, no_padding, dilations, expand_kernel, prepared.scale, prepared.correction,
            prepared.out_zp, prepared.precision);
        PreserveAlgorithmGeometry(conv, specialized.operation());
        ::pir::ReplaceValueAndOutputs(conv->result(0), specialized.result(0), outputs);
        consumed_transposes_.insert(transpose);
        conv->Erase();
        return true;
    }

    void RewriteConvTranspose(::pir::Builder & builder, ::pir::Operation * conv,
                              std::vector<::pir::Value> * outputs) {
        PADDLE_ENFORCE_GE(conv->num_operands(), 2U,
                          ::common::errors::InvalidArgument("ConvTranspose requires X and IOHW weight"));
        const auto input = conv->operand_source(0);
        const auto weight = conv->operand_source(1);
        const auto input_shape = ValueShape(input);
        const auto weight_shape = ValueShape(weight);
        const auto output_shape = OutputShape(conv);
        const auto group = ReadIntOrDefault(conv, "groups", ReadIntOrDefault(conv, "group", 1));
        const size_t spatial = weight_shape.size() - 2;
        PADDLE_ENFORCE_EQ(ChannelsLast(ReadStrOrDefault(conv, "data_format", "NHWC")) &&
                          spatial >= 1 && spatial <= 3 && input_shape.size() == weight_shape.size() && output_shape.size() == weight_shape.size(),
                          true, ::common::errors::InvalidArgument("ConvTranspose specialization requires NHWC/IOHW"));
        PADDLE_ENFORCE_EQ(group > 0 && input_shape.back() == weight_shape[0] && input_shape.back() % group == 0 &&
                          output_shape.back() == ::common::conv_transpose::CheckedProduct(
                              {weight_shape[1], group}, "output channels"), true,
                          ::common::errors::InvalidArgument("ConvTranspose input/weight/output group mismatch"));
        const auto type = input.type().dyn_cast<DenseTensorType>();
        const bool integer = type.dtype().isa<::pir::Int8Type>();
        const auto output_dtype = conv->result(0).type().cast<DenseTensorType>().dtype();
        const bool real_output = integer && !output_dtype.isa<::pir::Int8Type>();
        PADDLE_ENFORCE_EQ(!real_output || policy_.real_conv_transpose_output, true,
                          ::common::errors::InvalidArgument("real-output INT8 ConvTranspose is disabled by the specialization policy"));
        PADDLE_ENFORCE_EQ(output_dtype == ::paddle::dialect::QuantizedDenseResultDtype(
                              conv->operands_source(), conv->attributes()), true,
                          ::common::errors::InvalidArgument("ConvTranspose result disagrees with its output encoding"));
        PADDLE_ENFORCE_EQ(type.dtype().isa<::pir::Float16Type>() || type.dtype().isa<::pir::Float32Type>() || integer, true,
                          ::common::errors::InvalidArgument("ConvTranspose supports FP16/FP32/INT8"));
        PADDLE_ENFORCE_EQ((ReadStrOrDefault(conv, "precision", "float") == "int8") == integer, true,
                          ::common::errors::InvalidArgument("ConvTranspose precision and input dtype disagree"));
        builder.set_insertion_point(conv);
        auto bias = CastBiasToF32(builder, conv->num_operands() > 2 ? conv->operand_source(2) : ::pir::Value{});
        const auto activation = ResolveActivation(builder, conv);
        const auto strides = ReadIntVecOrDefault(conv, "strides", std::vector<int64_t>(spatial, 1));
        const auto dilations = ReadIntVecOrDefault(conv, "dilations", std::vector<int64_t>(spatial, 1));
        const std::vector<int64_t> kernel_size(weight_shape.begin() + 2, weight_shape.end());
        const auto                 config     = hlir::framework::DecideConvTransposeMmt4d(caps_, type.dtype());
        const auto & tile = config.tile;
        // The semantic schema permits one symmetric pad per spatial axis;
        // algorithm operands always carry leading axes followed by trailing axes.
        auto paddings = ReadIntVecOrDefault(conv, "paddings", std::vector<int64_t>(spatial, 0));
        if (paddings.empty()) paddings.assign(spatial, 0);
        if (paddings.size() == spatial) {
            paddings.resize(2 * spatial);
            for (size_t axis = 0; axis < spatial; ++axis) paddings[axis + spatial] = paddings[axis];
        }
        const auto algorithm   = ReadStrOrDefault(conv, "padding_algorithm", "NOTSET");
        const auto output_size = ReadIntVecOrDefault(conv, "output_size", {});
        if (!integer && (spatial == 1U || spatial == 2U) &&
            policy_.conv_transpose == OpSpecializationPolicy::ConvTransposePlan::kRuntimeNd &&
            dilations == std::vector<int64_t>(spatial, 1) && output_size.empty() &&
            (algorithm == "NOTSET" || algorithm == "EXPLICIT" || algorithm == "VALID")) {
            int64_t stride_prod = 1;
            bool    geom_ok     = true;
            bool    pad_ok      = true;
            for (size_t axis = 0; axis < spatial; ++axis) {
                geom_ok &= strides[axis] >= 1 && kernel_size[axis] >= strides[axis];
                if (geom_ok) {
                    stride_prod *= strides[axis];
                    const int64_t k_sub = ::common::conv_transpose::CeilDiv(kernel_size[axis], strides[axis]);
                    if (algorithm != "VALID") {
                        pad_ok &= paddings[axis] >= 0 && paddings[axis] < strides[axis] * k_sub;
                    }
                }
            }
            geom_ok &= stride_prod > 1 && stride_prod <= 16;
            const int dtype_id = type.dtype().isa<::pir::Float16Type>()
                                     ? static_cast<int>(backends::SpeKernelDType::kFloat16)
                                     : static_cast<int>(backends::SpeKernelDType::kFloat32);
            if (geom_ok && pad_ok &&
                backends::SupportsSpeMmt4d(caps_.KernelTarget(), dtype_id, dtype_id, tile.mb, tile.nb, tile.kb,
                                           tile.perm_inner, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)) {
                const auto pack =
                    spatial == 1U
                        ? builder
                              .Build<::paddle::dialect::Conv1dTransposeSubpixelPackWeightOp>(
                                  weight, tile.nb, tile.kb, tile.perm_inner, group, strides)
                              .result(0)
                        : builder
                              .Build<::paddle::dialect::Conv2dTransposeSubpixelPackWeightOp>(
                                  weight, tile.nb, tile.kb, tile.perm_inner, group, strides)
                              .result(0);
                auto * specialized =
                    spatial == 1U
                        ? builder
                              .Build<::paddle::dialect::Conv1dTransposeSubpixelMmt4dOp>(
                                  input, pack, bias, activation.min, activation.max, output_shape, tile.mb, tile.nb,
                                  tile.kb, tile.perm_inner, strides, paddings, dilations, kernel_size, group,
                                  config.matrix_kernel, config.pack_pad_row)
                              .operation()
                        : builder
                              .Build<::paddle::dialect::Conv2dTransposeSubpixelMmt4dOp>(
                                  input, pack, bias, activation.min, activation.max, output_shape, tile.mb, tile.nb,
                                  tile.kb, tile.perm_inner, strides, paddings, dilations, kernel_size, group,
                                  config.matrix_kernel, config.pack_pad_row)
                              .operation();
                for (const auto * name : {"output_padding", "output_size"}) {
                    if (const auto value = conv->attribute(name)) specialized->set_attribute(name, value);
                }
                PreserveAlgorithmGeometry(conv, specialized);
                ::pir::ReplaceValueAndOutputs(conv->result(0), specialized->result(0), outputs);
                conv->Erase();
                return;
            }
        }
        const auto build_pack = [&](auto tag) {
            return builder.Build<decltype(tag)>(weight, tile.nb, tile.kb, tile.perm_inner, group).result(0);
        };
        const auto pack = spatial == 1 ? build_pack(::paddle::dialect::Conv1dTransposeMmt4dPackWeightOp{}) :
                          spatial == 3 ? build_pack(::paddle::dialect::Conv3dTransposeMmt4dPackWeightOp{}) :
                                         build_pack(::paddle::dialect::Conv2dTransposeMmt4dPackWeightOp{});
        ::pir::Value scale, correction, input_zp, output_zp;
        if (integer) {
            PADDLE_ENFORCE_EQ(conv->num_operands() == 9 && ::pir::GraphTensors(*this) != nullptr &&
                !activation.min && !activation.max, true,
                ::common::errors::InvalidArgument("INT8 ConvTranspose requires nine operands, initializer context and no real clip"));
            const auto weight_encoding = ReadStrOrDefault(conv, "quantize_type_1", "pertensor");
            PADDLE_ENFORCE_EQ(ReadStrOrDefault(conv, "quantize_type_0", "pertensor") == "pertensor" &&
                ReadStrOrDefault(conv, "quantize_type_out", "pertensor") == "pertensor" &&
                (weight_encoding == "pertensor" || weight_encoding == "perchannel"), true,
                ::common::errors::InvalidArgument("INT8 ConvTranspose encoding granularity is unsupported"));
            PADDLE_ENFORCE_EQ(!bias || bias.type().cast<DenseTensorType>().dtype().isa<::pir::Float32Type>(), true,
                ::common::errors::InvalidArgument("INT8 ConvTranspose bias must be real-domain F32 after widening"));
            auto & context = *::pir::GraphTensors(*this);
            const auto input_scale = conv->operand_source(3);
            input_zp = conv->operand_source(4);
            const auto * quantizer = ActivationQuantizer(input, input_zp);
            const bool live_zero = policy_.dynamic_zero_point && real_output && quantizer;
            const bool live_scale = live_zero && input_scale == quantizer->result(1);
            const auto xs = live_scale ? std::vector<double>{1.0} : context.Read(input_scale);
            const auto xz = context.Read(input_zp);
            const auto ws = context.Read(conv->operand_source(5)), wz = context.Read(conv->operand_source(6));
            auto output_scale = conv->operand_source(7);
            output_zp = conv->operand_source(8);
            const auto ys = real_output ? std::vector<double>{1.0} : context.Read(output_scale);
            PADDLE_ENFORCE_EQ((live_zero || xz.size() == 1) && (real_output || context.Read(output_zp).size() == 1) && !wz.empty() &&
                (ws.size() == 1 || ws.size() == static_cast<size_t>(weight_shape[1])) &&
                (wz.size() == 1 || wz.size() == ws.size()) &&
                std::all_of(wz.begin(), wz.end(), [](double v) { return v == 0; }) &&
                ::common::conv_transpose::QuantizedScaleSafe(xs, ws, ys), true,
                ::common::errors::InvalidArgument("INT8 ConvTranspose requires valid per-tensor x/y and symmetric output-channel weight encoding"));
            for (int slot : {0, 1, 4, 6, 8}) {
                if (real_output && slot == 8) continue;
                const auto t = conv->operand_source(slot).type().dyn_cast<DenseTensorType>();
                PADDLE_ENFORCE_EQ(t && t.dtype().isa<::pir::Int8Type>(), true,
                    ::common::errors::InvalidArgument("INT8 ConvTranspose storage/zero-points must be i8"));
            }
            for (int slot : {3, 5, 7}) {
                if (real_output && slot == 7) continue;
                const auto t = conv->operand_source(slot).type().dyn_cast<DenseTensorType>();
                PADDLE_ENFORCE_EQ(t && t.dtype().isa<::pir::Float32Type>(), true,
                    ::common::errors::InvalidArgument("INT8 ConvTranspose scales must be f32"));
            }
            PADDLE_ENFORCE_EQ(weight_encoding != "pertensor" || ws.size() == 1, true,
                ::common::errors::InvalidArgument("Per-tensor ConvTranspose weight encoding requires a scalar scale"));
            if (weight_encoding == "perchannel") {
                PADDLE_ENFORCE_EQ(ValueShape(conv->operand_source(5)) == std::vector<int64_t>{weight_shape[1]}, true,
                    ::common::errors::InvalidArgument("ConvTranspose per-channel scale must be an OCg vector"));
                auto axis = ReadIntOrDefault(conv, "quant_axis_1", 1);
                if (axis < 0) axis += weight_shape.size();
                PADDLE_ENFORCE_EQ(axis, 1, ::common::errors::InvalidArgument("ConvTranspose weight scale axis must be IOHW OCg"));
            }
            PADDLE_ENFORCE_EQ(context.IsInitializer(weight) &&
                ::common::conv_transpose::Int32AccumulationSafe(context.Int8Data(weight), weight_shape, group,
                    strides, ReadIntVecOrDefault(conv, "dilations", std::vector<int64_t>(spatial, 1)),
                    live_zero ? ::common::conv_transpose::kWorstCaseInputZeroPoint : xz.front()), true,
                ::common::errors::InvalidArgument("INT8 ConvTranspose cannot prove matrix/correction/overlap fits INT32"));
            correction = BuildColSum(builder, pack, input_zp, "nc_kc_nb_kb", live_zero);
            ::pir::Value one;
            if (real_output || bias) {
                one = ::paddle::dialect::BuildAssignValue(
                    builder, 1.0, { 1 }, ::pir::Float32Type::get(builder.ir_context()));
            }
            scale = builder.Build<::paddle::dialect::ColScaleOp>(input_scale, conv->operand_source(5),
                real_output ? one : output_scale, weight_shape[1]).result(0);
            if (bias && !real_output) {
                bias = builder.Build<::paddle::dialect::ColScaleOp>(one, bias, output_scale, output_shape.back()).result(0);
            }
        }
        const auto build_algorithm = [&](auto tag) {
            return builder
                .Build<decltype(tag)>(input, pack, bias, activation.min, activation.max, output_shape, tile.mb, tile.nb,
                                      tile.kb, tile.perm_inner, strides, paddings, dilations, kernel_size, group,
                                      config.matrix_kernel, config.pack_pad_row, scale, correction, input_zp, output_zp,
                                      output_dtype)
                .operation();
        };
        auto * specialized = spatial == 1 ? build_algorithm(::paddle::dialect::Conv1dTransposeMmt4dOp{}) :
                             spatial == 3 ? build_algorithm(::paddle::dialect::Conv3dTransposeMmt4dOp{}) :
                                            build_algorithm(::paddle::dialect::Conv2dTransposeMmt4dOp{});
        if (policy_.conv_transpose == OpSpecializationPolicy::ConvTransposePlan::kStatic2dTcm) {
            PADDLE_ENFORCE_EQ(spatial, 2U, ::common::errors::InvalidArgument("TileCompiler supports 2D ConvTranspose only"));
            std::vector<cinn::ir::Expr> extent;
            for (auto dim : output_shape) extent.emplace_back(dim);
            const auto schedule = hlir::spe::DeclareConv2dTransposeMmt4dSchedule(
                specialized->dyn_cast<::paddle::dialect::Conv2dTransposeMmt4dOp>(), input_shape.back() / group,
                extent, output_shape, integer ? 1 : type.dtype().isa<::pir::Float16Type>() ? 2 : 4);
            const auto required = hlir::spe::EvaluateScratchFootprint(schedule.problem, {});
            PADDLE_ENFORCE_LE(required, caps_.PerCoreTcmBytes(), ::common::errors::ResourceExhausted(
                "ConvTranspose block [%lld,%lld,%lld], ICg=%lld requires %lld TCM bytes; available=%lld",
                tile.mb, tile.nb, tile.kb, input_shape.back() / group, required, caps_.PerCoreTcmBytes()));
        }
        for (const auto * name : {"output_padding", "output_size"}) {
            if (const auto value = conv->attribute(name)) specialized->set_attribute(name, value);
        }
        PreserveAlgorithmGeometry(conv, specialized);
        ::pir::ReplaceValueAndOutputs(conv->result(0), specialized->result(0), outputs);
        conv->Erase();
    }

    // The NB=1 FP32 reduction is independent of matrix architecture.
    // Both fixed filter geometry and immutable preparation membership are required.
    bool UseFp32ConvReduction(::pir::Operation * conv) const {
        if (!policy_.fp32_conv_reduction || !::pir::GraphTensors(*this) ||
            ReadStrOrDefault(conv, "precision", "float") != "float") {
            return false;
        }
        const auto input = conv->operand_source(0), weight = conv->operand_source(1);
        const auto fp32 = [](::pir::Value value) {
            const auto type = value.type().dyn_cast<DenseTensorType>();
            return type && type.dtype().isa<::pir::Float32Type>();
        };
        if (!fp32(input) || !fp32(weight) || !fp32(conv->result(0))) {
            return false;
        }
        const auto x = ValueShape(input), w = ValueShape(weight), y = OutputShape(conv);
        if (x.size() < 3 || x.size() > 5 || w.size() != x.size() || y.size() != x.size() ||
            !ChannelsLast(ReadStrOrDefault(conv, "data_format", "NHWC")) || ReadIntOrDefault(conv, "group", 1) != 1 ||
            x.back() <= 0 || w[0] != 1 || w[1] != x.back() || y.back() != 1) {
            return false;
        }
        const size_t spatial = x.size() - 2;
        const auto   all     = [](const std::vector<int64_t> & values, int64_t expected) {
            return std::all_of(values.begin(), values.end(), [=](int64_t value) { return value == expected; });
        };
        const auto strides   = ReadIntVecOrDefault(conv, "strides", std::vector<int64_t>(spatial, 1));
        const auto dilations = ReadIntVecOrDefault(conv, "dilations", std::vector<int64_t>(spatial, 1));
        if (!all(std::vector<int64_t>(w.begin() + 2, w.end()), 1) || strides.size() != spatial ||
            dilations.size() != spatial || !all(strides, 1) || !all(dilations, 1)) {
            return false;
        }
        const auto padding = ReadStrOrDefault(conv, "padding_algorithm", "EXPLICIT");
        if (padding != "VALID" && padding != "SAME" && padding != "SAME_UPPER" && padding != "SAME_LOWER") {
            if (padding != "EXPLICIT" && padding != "NOTSET") {
                return false;
            }
            // Import supplies identical ONNX/shape-inference aliases. A direct
            // PIR caller must not qualify through only the zero-valued alias.
            for (const auto * name : { "pads", "paddings" }) {
                const auto pads = ReadIntVecOrDefault(conv, name, std::vector<int64_t>(2 * spatial, 0));
                if ((pads.size() != spatial && pads.size() != 2 * spatial) || !all(pads, 0)) {
                    return false;
                }
            }
        }
        for (size_t axis = 0; axis + 1 < x.size(); ++axis) {
            if (x[axis] >= 0 && y[axis] >= 0 && x[axis] != y[axis]) {
                return false;
            }
        }
        std::unordered_set<::pir::Value> constants;
        const auto &                     context = *::pir::GraphTensors(*this);
        for (auto argument : conv->GetParent()->args()) {
            if (context.IsInitializer(argument)) {
                constants.insert(argument);
            }
        }
        for (auto & previous : *conv->GetParent()) {
            if (&previous == conv) {
                break;
            }
            if (HasConstantPreparationInputs(&previous, constants)) {
                for (auto result : previous.results()) {
                    constants.insert(result);
                }
            }
        }
        return constants.count(weight) != 0;
    }

    void RewriteConvNd(::pir::Builder & builder, ::pir::Operation * conv, std::vector<::pir::Value> * outputs) {
        const auto input = conv->operand_source(0), weight = conv->operand_source(1);
        const auto output_dtype = conv->result(0).type().cast<DenseTensorType>().dtype();
        const auto weight_shape = ValueShape(weight);
        const size_t spatial = weight_shape.size() - 2;
        PADDLE_ENFORCE_EQ(spatial == 1 || spatial == 3, true,
                          ::common::errors::InvalidArgument("ND specialization requires rank-one or rank-three Conv"));
        const auto format = ReadStrOrDefault(conv, "data_format", spatial == 1 ? "NWC" : "NDHWC");
        const auto strides = ReadIntVecOrDefault(conv, "strides", std::vector<int64_t>(spatial, 1));
        const auto dilations = ReadIntVecOrDefault(conv, "dilations", std::vector<int64_t>(spatial, 1));
        auto pads = ReadIntVecOrDefault(conv, "pads", std::vector<int64_t>(2 * spatial, 0));
        if (pads.size() == spatial) { const auto starts = pads; pads.insert(pads.end(), starts.begin(), starts.end()); }
        const auto group = ReadIntOrDefault(conv, "group", 1);
        const std::vector<int64_t> kernel(weight_shape.begin() + 2, weight_shape.end());
        builder.set_insertion_point(conv);
        const auto bias = CastBiasToF32(builder, conv->num_operands() > 2 ? conv->operand_source(2) : ::pir::Value());
        const auto act = ResolveActivation(builder, conv);
        const auto input_type = input.type().cast<DenseTensorType>();
        const bool real_output_int8 = ReadStrOrDefault(conv, "precision", "float") == "int8" &&
            !output_dtype.isa<::pir::Int8Type>();
        const auto input_shape = ValueShape(input);
        const auto output_shape = OutputShape(conv);
        if (spatial == 1 && !real_output_int8 && format == "NWC" && input_type.dtype() == output_dtype &&
            strides.size() == 1U && dilations.size() == 1U && pads.size() == 2U &&
            pads[0] >= 0 && pads[1] >= 0 &&
            input_shape.size() == 3U && output_shape.size() == 3U &&
            group > 1 && weight_shape[1] == 1 && weight_shape[0] == group &&
            (input_shape[2] < 0 || input_shape[2] == group) && output_shape[2] == group) {
            const std::vector<int64_t> kernel_2d{ 1, kernel[0] };
            const std::vector<int64_t> strides_2d{ 1, strides[0] };
            const std::vector<int64_t> dilations_2d{ 1, dilations[0] };
            const std::vector<int64_t> paddings_2d{ 0, pads[0], 0, pads[1] };
            if (hlir::framework::SupportsDepthwiseKernel(caps_, conv, group, kernel_2d, strides_2d, dilations_2d)) {
                auto * ctx = builder.ir_context();
                const auto view = [&](const char * name, ::pir::Value value) {
                    const ::pir::AttributeMap attrs{
                        { "axis", ::pir::ArrayAttribute::get(ctx, { ::pir::Int64Attribute::get(ctx, 1) }) }
                    };
                    return builder.Build({ value }, attrs, ::paddle::dialect::InferMetaForOp(name, { value }, attrs),
                                         ctx->GetRegisteredOpInfo(name))->result(0);
                };
                const auto tile = hlir::framework::DecideInnerTileDepthwise(caps_, conv, group);
                const auto input_2d = view("pd_op.unsqueeze", input);
                auto pack = builder.Build<Conv2dDwPackWeightOp>(weight, tile.nb);
                const auto prepared = PrepareQuantization(builder, conv, bias, act, 0, group,
                                                          pack.result(0), "nc_kh_kw_nb", false);
                const std::vector<int64_t> output_shape_2d{ output_shape[0], 1, output_shape[1], output_shape[2] };
                auto specialized = builder.Build<Conv2dDwOp>(
                    input_2d, pack.result(0), prepared.bias, prepared.min, prepared.max, prepared.pad,
                    output_shape_2d, tile.mb, tile.nb, "NHWC", strides_2d, paddings_2d, dilations_2d, kernel_2d,
                    DenseEpilogue(/*hp_bias=*/false, prepared.precision),
                    prepared.scale, prepared.correction, prepared.out_zp, prepared.precision);
                PreserveAlgorithmGeometry(conv, specialized.operation());
                specialized->set_attribute(
                    "logical_weight_shape",
                    ::pir::ArrayAttribute::get(ctx, {
                        ::pir::Int64Attribute::get(ctx, weight_shape[0]),
                        ::pir::Int64Attribute::get(ctx, 1),
                        ::pir::Int64Attribute::get(ctx, 1),
                        ::pir::Int64Attribute::get(ctx, weight_shape[2]),
                    }));
                ::pir::CopySourceProvenance(conv->result(0), specialized.result(0));
                const auto output_1d = view("pd_op.squeeze", specialized.result(0));
                ::pir::ReplaceValueAndOutputs(conv->result(0), output_1d, outputs);
                conv->Erase();
                return;
            }
        }
        if (spatial == 1 && !real_output_int8 && format == "NWC" && input_type.dtype() == output_dtype &&
            strides.size() == 1U && dilations.size() == 1U && pads.size() == 2U &&
            pads[0] >= 0 && pads[1] >= 0 &&
            input_shape.size() == 3U && output_shape.size() == 3U &&
            group > 1 && weight_shape[1] == 1 &&
            weight_shape[0] > 0 && weight_shape[0] % group == 0 &&
            (weight_shape[0] / group == 2 || weight_shape[0] / group == 4) &&
            (input_shape[2] < 0 || input_shape[2] == group) && output_shape[2] == weight_shape[0]) {
            const int64_t mult = weight_shape[0] / group;
            const std::vector<int64_t> kernel_2d{ 1, kernel[0] };
            const std::vector<int64_t> strides_2d{ 1, strides[0] };
            const std::vector<int64_t> dilations_2d{ 1, dilations[0] };
            const std::vector<int64_t> paddings_2d{ 0, pads[0], 0, pads[1] };
            if (hlir::framework::SupportsGdwKernel(caps_, conv, group, mult, kernel_2d, strides_2d, dilations_2d)) {
                auto * ctx = builder.ir_context();
                const auto view = [&](const char * name, ::pir::Value value) {
                    const ::pir::AttributeMap attrs{
                        { "axis", ::pir::ArrayAttribute::get(ctx, { ::pir::Int64Attribute::get(ctx, 1) }) }
                    };
                    return builder.Build({ value }, attrs, ::paddle::dialect::InferMetaForOp(name, { value }, attrs),
                                         ctx->GetRegisteredOpInfo(name))->result(0);
                };
                const auto tile     = hlir::framework::DecideInnerTileGdw(caps_, conv, group);
                const auto input_2d = view("pd_op.unsqueeze", input);
                auto       pack     = builder.Build<Conv2dGdwPackWeightOp>(weight, tile.nb, mult);
                const auto prepared = PrepareQuantization(builder, conv, bias, act, 0, group,
                                                          pack.result(0), "nc_kh_kw_m_nb", false);
                const std::vector<int64_t> output_shape_2d{ output_shape[0], 1, output_shape[1], output_shape[2] };
                auto specialized = builder.Build<Conv2dGdwOp>(
                    input_2d, pack.result(0), prepared.bias, prepared.min, prepared.max, prepared.pad,
                    output_shape_2d, tile.mb, tile.nb, mult, "NHWC", strides_2d, paddings_2d, dilations_2d,
                    kernel_2d, DenseEpilogue(/*hp_bias=*/false, prepared.precision),
                    prepared.scale, prepared.correction, prepared.out_zp, prepared.precision);
                PreserveAlgorithmGeometry(conv, specialized.operation());
                specialized->set_attribute(
                    "logical_weight_shape",
                    ::pir::ArrayAttribute::get(ctx, {
                        ::pir::Int64Attribute::get(ctx, weight_shape[0]),
                        ::pir::Int64Attribute::get(ctx, 1),
                        ::pir::Int64Attribute::get(ctx, 1),
                        ::pir::Int64Attribute::get(ctx, weight_shape[2]),
                    }));
                ::pir::CopySourceProvenance(conv->result(0), specialized.result(0));
                const auto output_1d = view("pd_op.squeeze", specialized.result(0));
                ::pir::ReplaceValueAndOutputs(conv->result(0), output_1d, outputs);
                conv->Erase();
                return;
            }
        }
        const bool    reduction = UseFp32ConvReduction(conv);
        const int64_t out_width =
            spatial == 1 && output_shape.size() == 3U ? output_shape[format == "NCW" ? 2 : 1] : -1;
        const bool slides = out_width < 0 || out_width > 1;
        const auto direct = spatial == 1 && !reduction && slides ?
                                hlir::framework::QueryDirectConvCapability(
                                    caps_, input_type.dtype(), output_dtype, kernel, strides, dilations, group,
                                    weight_shape[1]) :
                                std::optional<hlir::framework::DirectConvCapability>{};
        if (direct) {
            const auto & t = direct->tile;
            auto packed = builder.Build<::paddle::dialect::Conv1dDirectPackWeightOp>(weight, t.nb, t.kb, group);
            const auto prepared = PrepareQuantization(builder, conv, bias, act, 0,
                weight_shape[1] * group, packed.result(0), "nc_kc_kw_nb_kb", false);
            auto algorithm = builder.Build<::paddle::dialect::Conv1dDirectOp>(
                input, packed.result(0), prepared.bias, prepared.min, prepared.max, prepared.pad,
                OutputShape(conv), t.mb, t.nb, t.kb, DenseEpilogue(false, prepared.precision, output_dtype),
                format, strides, pads, dilations, kernel, group,
                prepared.scale, prepared.correction, prepared.out_zp, prepared.precision, output_dtype);
            PreserveAlgorithmGeometry(conv, algorithm.operation());
            ::pir::ReplaceValueAndOutputs(conv->result(0), algorithm.result(0), outputs);
            conv->Erase();
            return;
        }
        const auto tile = reduction ? hlir::framework::InnerTile{ 1, 1, 1, false } :
            SelectDenseTile(conv, hlir::framework::Mmt4dAlgorithm::kStandard);
        const auto packed = spatial == 1 ?
            builder.Build<::paddle::dialect::Conv1dMmt4dPackWeightOp>(weight, tile.nb, tile.kb, tile.perm_inner, group).result(0) :
            builder.Build<::paddle::dialect::Conv3dMmt4dPackWeightOp>(weight, tile.nb, tile.kb, tile.perm_inner, group).result(0);
        const auto prepared = PrepareQuantization(builder, conv, bias, act, 0,
            weight_shape[1] * group, packed,
            tile.perm_inner ? "nc_kc_kb_nb" : "nc_kc_nb_kb", tile.hp_epilogue);
        const auto shape = OutputShape(conv);
        ::pir::Operation * algorithm;
        if (spatial == 1) {
            algorithm = builder.Build<::paddle::dialect::Conv1dIm2colMmt4dOp>(
                input, packed, prepared.bias, prepared.min, prepared.max, prepared.pad, shape,
                tile.mb, tile.nb, tile.kb, DenseEpilogue(tile.hp_epilogue, prepared.precision, output_dtype),
                format, strides, pads, dilations, kernel, group, tile.perm_inner,
                prepared.scale, prepared.correction, prepared.out_zp, prepared.precision, output_dtype).operation();
        } else {
            algorithm = builder.Build<::paddle::dialect::Conv3dIm2colMmt4dOp>(
                input, packed, prepared.bias, prepared.min, prepared.max, prepared.pad, shape,
                tile.mb, tile.nb, tile.kb, DenseEpilogue(tile.hp_epilogue, prepared.precision, output_dtype),
                format, strides, pads, dilations, kernel, group, tile.perm_inner,
                prepared.scale, prepared.correction, prepared.out_zp, prepared.precision, output_dtype).operation();
        }
        PreserveAlgorithmGeometry(conv, algorithm);
        ::pir::ReplaceValueAndOutputs(conv->result(0), algorithm->result(0), outputs);
        conv->Erase();
    }

    void RewritePatchEmbed(::pir::Builder & builder, ::pir::Operation * op, std::vector<::pir::Value> * outputs) {
        auto * ctx = builder.ir_context();
        std::vector<::pir::Type> in_types;
        in_types.reserve(op->num_operands());
        for (uint32_t i = 0; i < op->num_operands(); ++i) {
            const auto v = op->operand_source(i);
            in_types.push_back(v ? v.type() : ::pir::Type{});
        }
        const auto schema = ::paddle::dialect::ValidatePatchEmbed(in_types, op->attributes(), /*require_static=*/false);
        const std::string precision = ReadStrOrDefault(op, "precision", "float");
        const bool        is_int8   = (precision == "int8");
        PADDLE_ENFORCE_EQ(precision == "float" || is_int8, true,
                          ::common::errors::Unimplemented("patch_embed specialization supports float and int8 only"));

        builder.set_insertion_point(op);
        const ::pir::Value x      = op->operand_source(0);
        ::pir::Value       weight = op->operand_source(1);
        const ::pir::Value bias   = op->num_operands() > 2 ? op->operand_source(2) : ::pir::Value{};

        const auto merge_factors = ReadIntVecOrDefault(op, "merge_factors", {});
        PADDLE_ENFORCE_LE(merge_factors.size() / 2, static_cast<size_t>(8),
                          ::common::errors::Unimplemented("patch_embed merge_factors depth exceeds target limit (8)"));

        // Fold static temporal_repeat > 1 float weight [Cout, C, T, Ph, Pw] -> [Cout, C, Ph, Pw]
        // by summing along T in FP32 accumulation and checking target dtype finiteness.
        const int64_t area = ::paddle::dialect::patch_embed_detail::CheckedMul(
            schema.ph, schema.pw, "patch_embed: ", "patch area overflows");
        const int64_t k = ::paddle::dialect::patch_embed_detail::CheckedMul(
            schema.ic, area, "patch_embed: ", "patch reduction K overflows");
        if (schema.temporal_repeat > 1) {
            auto * constants = ::pir::GraphTensors(*this);
            PADDLE_ENFORCE_EQ(constants != nullptr && constants->IsInitializer(weight), true,
                              ::common::errors::InvalidArgument("patch_embed temporal_repeat > 1 requires initializer weight"));
            const auto raw = constants->Find(weight);
            PADDLE_ENFORCE_EQ(raw.has_value(), true,
                              ::common::errors::InvalidArgument("patch_embed temporal_repeat > 1 requires weight payload"));
            const bool    is_fp16    = schema.compute_dtype.isa<::pir::Float16Type>();
            const size_t  elem_bytes = is_fp16 ? sizeof(_spe_fp16_) : sizeof(float);
            const int64_t oc         = schema.oc;
            const int64_t ic         = schema.ic;
            const int64_t t_rep      = schema.temporal_repeat;
            const int64_t out_elems_i64 = ::paddle::dialect::patch_embed_detail::CheckedMul(
                oc, k, "patch_embed: ", "folded weight element count overflows");
            const int64_t in_elems_i64 = ::paddle::dialect::patch_embed_detail::CheckedMul(
                out_elems_i64, t_rep, "patch_embed: ", "OITHW weight element count overflows");
            const int64_t in_bytes_i64 = ::paddle::dialect::patch_embed_detail::CheckedMul(
                in_elems_i64, static_cast<int64_t>(elem_bytes), "patch_embed: ", "OITHW weight byte size overflows");
            const size_t  out_elems = static_cast<size_t>(out_elems_i64);
            PADDLE_ENFORCE_EQ(raw->size(), static_cast<size_t>(in_bytes_i64),
                              ::common::errors::InvalidArgument("patch_embed OITHW payload size mismatch"));
            std::vector<uint8_t> folded(out_elems * elem_bytes);
            for (int64_t o = 0; o < oc; ++o) {
                for (int64_t c = 0; c < ic; ++c) {
                    for (int64_t a = 0; a < area; ++a) {
                        float acc = 0.0f;
                        for (int64_t t = 0; t < t_rep; ++t) {
                            const size_t src_idx =
                                static_cast<size_t>((((o * ic + c) * t_rep + t) * area) + a);
                            if (is_fp16) {
                                _spe_fp16_ h;
                                std::memcpy(&h, raw->data() + src_idx * sizeof(h), sizeof(h));
                                acc += static_cast<float>(h);
                            } else {
                                float f;
                                std::memcpy(&f, raw->data() + src_idx * sizeof(f), sizeof(f));
                                acc += f;
                            }
                        }
                        const size_t dst_idx = static_cast<size_t>((o * ic + c) * area + a);
                        if (is_fp16) {
                            const _spe_fp16_ out_h = static_cast<_spe_fp16_>(acc);
                            PADDLE_ENFORCE_EQ(std::isfinite(static_cast<float>(out_h)), true,
                                              ::common::errors::InvalidArgument(
                                                  "patch_embed temporal_repeat weight fold overflows FP16"));
                            std::memcpy(folded.data() + dst_idx * sizeof(out_h), &out_h, sizeof(out_h));
                        } else {
                            PADDLE_ENFORCE_EQ(std::isfinite(acc), true,
                                              ::common::errors::InvalidArgument(
                                                  "patch_embed temporal_repeat weight fold overflows FP32"));
                            std::memcpy(folded.data() + dst_idx * sizeof(acc), &acc, sizeof(acc));
                        }
                    }
                }
            }
            const auto folded_type = DenseTensorType::get(
                ctx, schema.compute_dtype, ::common::make_ddim({ oc, ic, schema.ph, schema.pw }));
            weight = constants->RegisterConstant(*op->GetParent(), folded_type, std::move(folded),
                                                 "patch_embed_folded_weight");
        }

        const auto tile = is_int8 ? SelectDenseTile(op, hlir::framework::Mmt4dAlgorithm::kStandard) :
                                    hlir::framework::DecideInnerTileMMT4D(
                                        caps_, op, hlir::framework::Mmt4dAlgorithm::kStandard,
                                        /*int8_hp_scale_safe=*/false, /*disable_float16_epilogue=*/true);

        const int64_t kc = (k - 1) / tile.kb + 1;
        ::pir::Value  packed_weight;
        if (schema.data_format == "NHWC") {
            packed_weight =
                builder.Build<Conv2dMmt4dPackWeightOp>(weight, tile.nb, tile.kb, tile.perm_inner, 0, 0, 1).result(0);
        } else {
            // NCHW keeps CHW K-order [ic, kh, kw] via reshape + matmul_mmt4d_pack_weight(transB=true).
            auto w_2d = builder.Build<::paddle::dialect::ReshapeOp>(
                weight, std::vector<int64_t>{ schema.oc, k }).result(0);
            packed_weight =
                builder.Build<MatmulMmt4dPackWeightOp>(w_2d, tile.nb, tile.kb, /*transB=*/true, tile.perm_inner).result(0);
        }

        ::pir::Value prepared_bias = CastBiasToF32(builder, bias);
        if (!prepared_bias) {
            prepared_bias = ::paddle::dialect::BuildAssignValue(
                builder, 0.0, { schema.oc }, ::pir::Float32Type::get(ctx));
        }
        ::pir::Value pad;
        ::pir::Value quant_scale;
        ::pir::Value quant_correction;
        ::pir::Value quant_out_zp;
        ::pir::Value x_scale;
        ::pir::Value x_zp;
        int64_t      epilogue = DenseEpilogue(/*hp_bias=*/false, "float");

        if (!is_int8) {
            pad = ::paddle::dialect::BuildAssignValue(builder, 0.0, { kc * tile.kb }, schema.compute_dtype);
        } else {
            const auto prepared = PrepareQuantization(
                builder, op, prepared_bias, {}, /*output_channel_axis=*/0, /*input_channels=*/k, packed_weight,
                tile.perm_inner ? "nc_kc_kb_nb" : "nc_kc_nb_kb", tile.hp_epilogue);
            prepared_bias    = prepared.bias;
            pad              = prepared.pad;
            quant_scale      = prepared.scale;
            quant_correction = prepared.correction;
            quant_out_zp     = prepared.out_zp;
            epilogue         = DenseEpilogue(tile.hp_epilogue, "int8", schema.out_dtype);
            if (!::pir::ValueDtype(x).isa<::pir::Int8Type>()) {
                x_scale = op->operand_source(3);
                x_zp    = op->operand_source(4);
            }
        }

        const auto read_float_vec = [&](const char * key) {
            std::vector<float> out;
            if (const auto arr = op->attribute<::pir::ArrayAttribute>(key)) {
                out.reserve(arr.size());
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (const auto f = arr.at(i).dyn_cast<::pir::FloatAttribute>()) {
                        out.push_back(f.data());
                    } else if (const auto d = arr.at(i).dyn_cast<::pir::DoubleAttribute>()) {
                        out.push_back(static_cast<float>(d.data()));
                    }
                }
            }
            return out;
        };
        const auto      norm_scale    = read_float_vec("norm_scale");
        const auto      norm_bias     = read_float_vec("norm_bias");
        ::phi::DataType out_phi_dtype = ::phi::DataType::UNDEFINED;
        if (const auto od = op->attribute("out_dtype")) {
            if (const auto dta = od.dyn_cast<::paddle::dialect::DataTypeAttribute>()) {
                out_phi_dtype = dta.data();
            }
        }
        auto algorithm = builder.Build<::paddle::dialect::PatchEmbedMmt4dOp>(
            x, packed_weight, prepared_bias, pad, ::pir::Value{}, quant_scale, quant_correction, quant_out_zp, x_scale,
            x_zp, std::vector<int64_t>{ schema.oc, schema.ic, schema.ph, schema.pw }, merge_factors, schema.data_format,
            schema.output_format, tile.mb, tile.nb, tile.kb, tile.perm_inner, epilogue, precision,
            /*has_residual=*/false, norm_scale, norm_bias, out_phi_dtype);
        ::pir::CopySourceProvenance(op->result(0), algorithm.result(0));
        ::pir::ReplaceValueAndOutputs(op->result(0), algorithm.result(0), outputs);
        op->Erase();
    }

    void RewriteDeformConv2d(::pir::Builder & builder, ::pir::Operation * conv, std::vector<::pir::Value> * outputs) {
        auto * ctx = builder.ir_context();
        builder.set_insertion_point(conv);
        if (policy_.deform_conv2d == OpSpecializationPolicy::DeformConvPlan::kFloat32 &&
            ::pir::ValueDtype(conv->operand_source(0)).isa<::pir::Float16Type>()) {
            // Keep fractional samples in float through the dot product. Promote before
            // tile selection: FP32 consumes a transposed RHS even on IME2 targets.
            auto inputs = conv->operands_source();
            for (size_t i = 0; i < 3; ++i)
                inputs[i] = builder.Build<CastOp>(inputs[i], ::phi::DataType::FLOAT32).result(0);
            auto types = ::paddle::dialect::InferMetaForOp(conv->name(), inputs, conv->attributes());
            auto * promoted = builder.Build(inputs, conv->attributes(), types, ctx->GetRegisteredOpInfo(conv->name()));
            ::pir::CopySourceProvenance(conv->result(0), promoted->result(0));
            auto restore = builder.Build<CastOp>(promoted->result(0), ::phi::DataType::FLOAT16);
            ::pir::ReplaceValueAndOutputs(conv->result(0), restore.result(0), outputs);
            conv->Erase();
            conv = promoted;
            builder.set_insertion_point(conv);
        }

        // Only W follows the regular Conv preparation path. Runtime offsets
        // and activations stay outside module_init.
        const auto tile = hlir::framework::DecideInnerTileMMT4D(
            caps_, conv, hlir::framework::Mmt4dAlgorithm::kStandard, false, /*disable_float16_epilogue=*/true);
        auto operands = conv->operands_source();
        operands[1] = builder.Build<Conv2dMmt4dPackWeightOp>(operands[1], tile.nb, tile.kb, tile.perm_inner).result(0);
        auto attrs = conv->attributes();
        attrs["mb"] = ::pir::Int64Attribute::get(ctx, tile.mb);
        attrs["nb"] = ::pir::Int64Attribute::get(ctx, tile.nb);
        attrs["kb"] = ::pir::Int64Attribute::get(ctx, tile.kb);
        attrs["perm_inner"] = ::pir::BoolAttribute::get(ctx, tile.perm_inner);
        auto * algorithm = builder.Build(operands, attrs, {conv->result(0).type()},
                                         ctx->GetRegisteredOpInfo("pd_op.deform_conv2d_mmt4d"));
        PreserveAlgorithmGeometry(conv, algorithm);
        ::pir::ReplaceValueAndOutputs(conv->result(0), algorithm->result(0), outputs);
        conv->Erase();
    }

    // Apply only to supported Direct2D geometries. Both channel counts are
    // per group, before blocking, for REQUANT and DEQUANT alike.
    bool PreferDirectConv2d(int64_t kernel, int64_t ic, int64_t oc) const {
        if (kernel == 5) return ic >= 4 && (oc < 128 || ic >= 32);
        if (kernel == 7) return caps_.VlenBits() == 256 ? ic > 32 : ic >= 4;
        return true;
    }

    void RewriteConv2d(::pir::Builder & builder, ::pir::Operation * conv, std::vector<::pir::Value> * outputs) {
        // ONNX Conv carries [x, w, b] with an optional bias operand.
        if (conv->num_operands() < 2) return;

        const ::pir::Value input  = conv->operand_source(0);
        const ::pir::Value filter = conv->operand_source(1);
        const ::pir::Value bias   = conv->num_operands() > 2 ? conv->operand_source(2) : ::pir::Value();
        const auto         shape  = OutputShape(conv);
        const auto output_dtype = conv->result(0).type().cast<DenseTensorType>().dtype();
        const bool real_output_int8 = ReadStrOrDefault(conv, "precision", "float") == "int8" &&
            !output_dtype.isa<::pir::Int8Type>();

        // NHWC, matching the pooling default below: the EP transforms activations
        // to NHWC before import, so an NCHW default would make the lowering read
        // the channel count off the H axis.
        const std::string data_format = ReadStrOrDefault(conv, "data_format", "NHWC");
        const auto        strides     = ReadIntVecOrDefault(conv, "strides", { 1, 1 });
        const auto        paddings    = NormalizePaddings(ReadIntVecOrDefault(conv, "pads", { 0, 0, 0, 0 }));
        const auto        dilations   = ReadIntVecOrDefault(conv, "dilations", { 1, 1 });
        auto              kernel_size = ReadIntVecOrDefault(conv, "kernel_shape", {});
        const int64_t     group       = ReadIntOrDefault(conv, "group", 1);
        if (kernel_size.empty()) {
            // Derive [kh, kw] from the filter shape [oc, ic, kh, kw].
            const auto filter_shape = ValueShape(filter);
            kernel_size = filter_shape.size() == 4 ? std::vector<int64_t>{ filter_shape[2], filter_shape[3] }
                                                   : std::vector<int64_t>{ 1, 1 };
        }

        // The expanded int8 path is a DIFFERENT algorithm, not a property of the
        // general one, so it is decided first and returns.
        if (!real_output_int8 && HasConcreteGeometry(*conv) && TryRewriteConv2dExpand(builder, conv, data_format, strides, paddings, dilations, kernel_size, group,
                                   outputs)) {
            return;
        }

        // Depthwise: group == C_in == C_out (group > 1). The per-channel window
        // gather does not mix channels, so it gets its own algorithm op without
        // mmt4d blocking or weight repacking.
        const auto         input_shape = ValueShape(input);
        const std::size_t  channel_axis = data_format == "NHWC" ? 3U : 1U;
        // A grouped conv is `group` INDEPENDENT problems: the filter is
        // [oc, ic/group, kh, kw], so the feature's channel count must be the
        // filter's channel count times the group count. A mismatch is a
        // malformed import, never something to specialize around.
        const auto filter_shape = ValueShape(filter);
        const int64_t input_channels = filter_shape[1] * group;
        if (group > 1 && channel_axis < input_shape.size() && input_shape[channel_axis] >= 0 && filter_shape.size() == 4U) {
            PADDLE_ENFORCE_EQ(input_shape[channel_axis], filter_shape[1] * group,
                              ::common::errors::InvalidArgument(
                                  "grouped conv2d feature channels must equal filter channels * group"));
        }
        const bool         depthwise    = group > 1 && channel_axis < input_shape.size() &&
                                          channel_axis < shape.size() && input_channels == group &&
                                          shape[channel_axis] == group;

        builder.set_insertion_point(conv);
        // Normalize preparation to f32; HP converts its final bias to f16.
        const ::pir::Value bias_f32 = CastBiasToF32(builder, bias);
        // Relu/Clip already lives in the `activation` attribute at this point,
        // so carry it into the min/max epilogue slots here.
        const ActivationBounds act = ResolveActivation(builder, conv);
        const auto             prepare  = [&](::pir::Value packed_weight, const std::string & weight_format,
                                              bool hp_bias = false) {
            return PrepareQuantization(builder, conv, bias_f32, act, 0, input_channels, packed_weight,
                                                    weight_format, hp_bias);
        };
        // The dedicated INT8 depthwise kernel returns INT8. Real-output grouped
        // convolution uses a Direct or MMT4D DEQUANT tuple below.
        if (!real_output_int8 && depthwise && hlir::framework::SupportsDepthwiseKernel(caps_, conv, group, kernel_size, strides, dilations)) {
            const auto tile = hlir::framework::DecideInnerTileDepthwise(caps_, conv, group);
            // The depthwise weight is transposed [IC,KH,KW] -> [NC,KH,KW,NB];
            // each NC block is a contiguous [KH,KW,NB] plane (no cross-channel
            // reduction), so the conv body stages it with a plain memcpy.
            auto pack       = builder.Build<Conv2dDwPackWeightOp>(filter, tile.nb);
            const auto        prepared     = prepare(pack.result(0), "nc_kh_kw_nb");
            // Depthwise and direct retain ordinary bias + clip, with REQUANT
            // recorded here for int8 rather than reconstructed by lowering.
            auto              specialized  = builder.Build<Conv2dDwOp>(
                input, pack.result(0), prepared.bias, prepared.min, prepared.max, prepared.pad, shape, tile.mb,
                tile.nb, data_format, strides, paddings, dilations, kernel_size,
                DenseEpilogue(/*hp_bias=*/false, prepared.precision),
                prepared.scale, prepared.correction, prepared.out_zp, prepared.precision);
            PreserveAlgorithmGeometry(conv, specialized.operation());
            ::pir::ReplaceValueAndOutputs(conv->result(0), specialized.result(0), outputs);
            conv->Erase();
            return;
        }

        const auto input_type = input.type().dyn_cast<DenseTensorType>();
        const bool grouped_depthwise =
            !real_output_int8 && data_format == "NHWC" && input_type && input_type.dtype() == output_dtype &&
            strides.size() == 2U && dilations.size() == 2U && kernel_size.size() == 2U && paddings.size() == 4U &&
            paddings[0] >= 0 && paddings[1] >= 0 && paddings[2] >= 0 && paddings[3] >= 0 &&
            group > 1 && filter_shape.size() == 4U && filter_shape[1] == 1 &&
            filter_shape[0] > 0 && filter_shape[0] % group == 0 &&
            (filter_shape[0] / group == 2 || filter_shape[0] / group == 4) &&
            input_shape.size() == 4U && shape.size() == 4U &&
            (input_shape[3] < 0 || input_shape[3] == group) &&
            shape[3] == filter_shape[0];
        if (grouped_depthwise) {
            const int64_t mult = filter_shape[0] / group;
            if (hlir::framework::SupportsGdwKernel(caps_, conv, group, mult, kernel_size, strides, dilations)) {
                const auto tile = hlir::framework::DecideInnerTileGdw(caps_, conv, group);
                auto       pack = builder.Build<Conv2dGdwPackWeightOp>(filter, tile.nb, mult);
                const auto prepared = prepare(pack.result(0), "nc_kh_kw_m_nb");
                auto       specialized = builder.Build<Conv2dGdwOp>(
                    input, pack.result(0), prepared.bias, prepared.min, prepared.max, prepared.pad, shape, tile.mb,
                    tile.nb, mult, data_format, strides, paddings, dilations, kernel_size,
                    DenseEpilogue(/*hp_bias=*/false, prepared.precision),
                    prepared.scale, prepared.correction, prepared.out_zp, prepared.precision);
                PreserveAlgorithmGeometry(conv, specialized.operation());
                ::pir::ReplaceValueAndOutputs(conv->result(0), specialized.result(0), outputs);
                conv->Erase();
                return;
            }
        }

        // The target capability table owns dtype, geometry and packing ABI.
        // The pass also checks padding and per-core TCM residency.
        const auto direct =
            hlir::framework::QueryDirectConvCapability(
                caps_, input_type.dtype(), output_dtype, kernel_size, strides, dilations, group, filter_shape[1]);
        // Admission conservatively prices ONE group's feature pack. RHS
        // can stay in DDR; the full schedule validates remaining storage.
        const int64_t group_input_channels = filter_shape[1];
        const bool direct_fits =
            direct && PreferDirectConv2d(kernel_size[0], group_input_channels, filter_shape[0] / group) &&
            paddings[1] <= direct->tile.mb &&
            input_shape.size() > channel_axis && shape.size() > channel_axis &&
            hlir::spe::DirectConvMinimumFeatureResidencyBytes(
                direct->tile.mb, direct->tile.kb, kernel_size[0], kernel_size[1], strides[1],
                group_input_channels, direct->element_bytes) <= caps_.PerCoreTcmBytes();
        const bool reduction = UseFp32ConvReduction(conv);
        if (!reduction && direct_fits) {
            const auto & direct_tile = direct->tile;
            auto         pack =
                builder.Build<Conv2dDirectPackWeightOp>(filter, direct_tile.nb, direct_tile.kb, group);
            const auto   prepared    = prepare(pack.result(0), "nc_kc_kh_kw_nb_kb");
            auto         specialized = builder.Build<Conv2dDirectOp>(
                input, pack.result(0), prepared.bias, prepared.min, prepared.max, prepared.pad, shape, direct_tile.mb,
                direct_tile.nb, direct_tile.kb, DenseEpilogue(/*hp_bias=*/false, prepared.precision, output_dtype),
                data_format, strides, paddings, dilations,
                kernel_size, group, prepared.scale, prepared.correction, prepared.out_zp, prepared.precision, output_dtype);
            PreserveAlgorithmGeometry(conv, specialized.operation());
            ::pir::ReplaceValueAndOutputs(conv->result(0), specialized.result(0), outputs);
            conv->Erase();
            return;
        }

        const auto tile = reduction ? hlir::framework::InnerTile{ 1, 1, 1, false } :
            SelectDenseTile(conv, hlir::framework::Mmt4dAlgorithm::kStandard);
        auto       pack        = builder.Build<Conv2dMmt4dPackWeightOp>(filter, tile.nb, tile.kb, tile.perm_inner,
                                                                  /*ic_expand=*/0, /*kw_expand=*/0, group);
        const auto prepared    = prepare(pack.result(0), tile.perm_inner ? "nc_kc_kb_nb" : "nc_kc_nb_kb", tile.hp_epilogue);
        auto       specialized = builder.Build<Conv2dIm2colMmt4dOp>(
            input, pack.result(0), prepared.bias, prepared.min, prepared.max, prepared.pad, shape, tile.mb, tile.nb,
            tile.kb, DenseEpilogue(tile.hp_epilogue, prepared.precision, output_dtype),
            data_format, strides,
            paddings, dilations, kernel_size, group, tile.perm_inner, prepared.scale, prepared.correction,
            prepared.out_zp, prepared.precision, output_dtype);
        PreserveAlgorithmGeometry(conv, specialized.operation());
        ::pir::ReplaceValueAndOutputs(conv->result(0), specialized.result(0), outputs);
        conv->Erase();
    }

    // The runtime-rhs sibling: same operands, same result, but nothing is
    // pre-packed, so both operands are packed inside the group. It exists to
    // mark the stage: a generic pd_op.matmul that reaches the planner means this
    // rewrite did not run, and the planner fails loud on the un-specialized name
    // rather than guessing an algorithm.
    void RewriteMatmulRuntime(::pir::Builder & builder, ::pir::Operation * matmul, std::vector<::pir::Value> * outputs) {
        // Same gate as the constant path: an ONNX Gemm with non-unit alpha/beta
        // is a different computation, not a different algorithm.
        if (!GemmScalesAreUnit(matmul)) {
            return;
        }
        const ::pir::Value lhs = matmul->operand_source(0);
        const ::pir::Value rhs = matmul->operand_source(1);
        const auto         lhs_type = lhs.type().dyn_cast<::pir::DenseTensorType>();
        const auto         rhs_type = rhs.type().dyn_cast<::pir::DenseTensorType>();
        if (!lhs_type || !rhs_type) {
            return;
        }
        const auto lhs_dims = ::common::vectorize(lhs_type.dims());
        const auto rhs_dims = ::common::vectorize(rhs_type.dims());
        if (lhs_dims.size() < 2U || rhs_dims.size() < 2U) return;
        const std::string precision = ReadStrOrDefault(matmul, "precision", "float");
        PADDLE_ENFORCE_EQ(precision == "float" || precision == "int8", true,
                          ::common::errors::InvalidArgument("runtime matmul precision must be float or int8"));
        const bool transA = ReadTransA(matmul);
        const bool transB = ReadTransB(matmul);
        const int64_t logical_n = rhs_dims[rhs_dims.size() - (transB ? 2 : 1)];
        const auto output_dims = OutputShape(matmul);
        PADDLE_ENFORCE_EQ(!output_dims.empty() && (output_dims.back() < 0 || logical_n < 0 || output_dims.back() == logical_n), true,
                          ::common::errors::InvalidArgument("runtime matmul output must match RHS logical N"));
        const ::pir::Value bias = matmul->num_operands() > 2 ? matmul->operand_source(2) : ::pir::Value();
        if (bias) {
            // The epilogue reads one bias vector indexed by the output's N axis.
            PADDLE_ENFORCE_EQ(ValueShape(bias) == std::vector<int64_t>{ logical_n }, true,
                              ::common::errors::InvalidArgument(
                                  "runtime matmul bias must be a logical [N] vector matching the output's last "
                                  "axis; this algorithm's epilogue describes a per-column vector only"));
        }
        const auto tile = hlir::framework::DecideInnerTileMMT4D(caps_, matmul, hlir::framework::Mmt4dAlgorithm::kStandard, false, disable_float16_epilogue_);
        builder.set_insertion_point(matmul);
        const ::pir::Value bias_f32 = CastBiasToF32(builder, bias);
        const auto output_dtype = matmul->result(0).type().cast<DenseTensorType>().dtype();
        auto specialized = builder.Build<MatmulMmt4dOp>(
            lhs, rhs, bias_f32, tile.mb, tile.nb, tile.kb, transA, transB, tile.perm_inner,
            precision == "int8" ? DenseEpilogue(false, precision, output_dtype) :
                static_cast<int64_t>(bias ? SpineEpilogue::kAddBias : SpineEpilogue::kNone),
            matmul->operand_source(3), matmul->operand_source(4), matmul->operand_source(5),
            matmul->operand_source(6), matmul->operand_source(7), matmul->operand_source(8), precision, output_dtype);
        PreserveAlgorithmGeometry(matmul, specialized.operation());
        ::pir::ReplaceValueAndOutputs(matmul->result(0), specialized.result(0), outputs);
        matmul->Erase();
    }

    bool CanPrepackMatmulRhs(::pir::Operation * matmul) {
        const auto rhs = matmul->operand_source(1);
        if (policy_.matmul.require_fixed_positive_rhs && !::phi::IsFixedPositiveMatrix(ValueShape(rhs))) return false;
        if (!::pir::GraphTensors(*this)) return !rhs.defining_op();
        auto & context = *::pir::GraphTensors(*this);
        // Quantization must prove the logical initializer's shape and column
        // corrections before packing. A prepared view cannot supply this proof.
        if (policy_.matmul.require_quantized_initializer && ReadStrOrDefault(matmul, "precision", "float") == "int8")
            return ::pir::HasPackedMatmulWeight(rhs, matmul->operand_source(6), context);
        if (context.IsInitializer(rhs)) return true;
        std::unordered_set<::pir::Value> constants;
        for (auto arg : matmul->GetParent()->args()) if (context.IsInitializer(arg)) constants.insert(arg);
        for (auto & previous : *matmul->GetParent()) {
            if (&previous == matmul) break;
            if (HasConstantPreparationInputs(&previous, constants))
                for (auto result : previous.results()) constants.insert(result);
        }
        return constants.count(rhs) != 0;
    }

    void RewriteMatmul(::pir::Builder & builder, ::pir::Operation * matmul, std::vector<::pir::Value> * outputs) {
        const bool prepack = CanPrepackMatmulRhs(matmul);
        if (policy_.matmul.promote_vectors) matmul = PromoteMatmulVectors(builder, matmul, outputs);
        if (!prepack) {
            RewriteMatmulRuntime(builder, matmul, outputs);
            return;
        }
        const auto lhs = matmul->operand_source(0);
        const auto rhs = matmul->operand_source(1);
        // Only persistent weight preparation fixes the reduction dimensions.
        // Runtime operands resolve M/N/K and broadcast extents at redispatch.
        if (!HasFixedReduction(matmul)) return;
        if (!GemmScalesAreUnit(matmul)) {
            return;
        }
        const bool transA = ReadTransA(matmul);
        if (transA && !policy_.matmul.prepacked_transpose_a) return;
        // ONNX Gemm's optional third input (C) is the FC bias; it goes straight
        // into the epilogue bias slot. A bare MatMul has only two operands.
        const ::pir::Value bias =
            matmul->num_operands() > 2 ? matmul->operand_source(2) : ::pir::Value();
        const auto tile = SelectDenseTile(matmul, hlir::framework::Mmt4dAlgorithm::kStandard);

        const bool transB = ReadTransB(matmul);
        // The imported result type mirrors the spine-graph tensor, whose N is
        // derived WITHOUT the Gemm transB flag and can therefore be the
        // contraction extent instead of the real output width. Recompute the
        // trailing dim from the rhs: N is the axis that is not contracted.
        // Getting this wrong makes the mmt4d N loop run past the packed rhs's
        // nc blocks and read out of bounds.
        auto shape = OutputShape(matmul);
        const auto rhs_type = rhs.type().dyn_cast<::pir::DenseTensorType>();
        if (!rhs_type || rhs_type.dims().size() != 2 || shape.empty()) {
            return;
        }
        shape.back() = transB ? rhs_type.dims()[0] : rhs_type.dims()[1];
        // Gemm C admits general unidirectional broadcasting, while this
        // algorithm's epilogue only describes a logical per-column vector.
        // Do not silently reinterpret scalar, row-matrix or per-row bias.
        if (bias && ValueShape(bias) != std::vector<int64_t>{ shape.back() }) {
            return;
        }

        builder.set_insertion_point(matmul);
        // Normalize bias to f32 before preparation. Ordinary/dequant retain
        // f32, while HP folds correction and output zero point into f16 bias.
        const ::pir::Value bias_f32 = CastBiasToF32(builder, bias);
        // `transB` is the ORIGINAL rhs logical layout ([k,n] vs [n,k]);
        // `tile.perm_inner` is the PACKED inner-block layout the available mmt4d
        // kernel expects. They are independent: the pack normalizes the former
        // into the latter. Dropping perm_inner here (as an earlier revision did)
        // silently requests a kernel instantiation that may not exist — fp32
        // blocking is mb8/nb32/kb8 with perm_inner=true, and only
        // spe_mmt4d_transb is instantiated for that block.
        auto pack = builder.Build<MatmulMmt4dPackWeightOp>(rhs, tile.nb, tile.kb, transB, tile.perm_inner);
        const auto prepared = PrepareQuantization(builder, matmul, bias_f32, {}, transB ? 0 : 1,
                                                  rhs_type.dims()[transB ? 1 : 0],
                                                  pack.result(0), tile.perm_inner ? "nc_kc_kb_nb" : "nc_kc_nb_kb",
                                                  tile.hp_epilogue);
        const auto output_dtype = matmul->result(0).type().dyn_cast<DenseTensorType>().dtype();
        // Pure bias uses the shared bias+clip ABI with absent (unbounded)
        // clip operands. K1 floating MMT4D has no bias-only artifact.
        const int64_t epilogue = prepared.precision == "int8" ?
            DenseEpilogue(tile.hp_epilogue, prepared.precision, output_dtype) :
            (prepared.bias ? SpineEpilogue::kAddBias | SpineEpilogue::kRelu : SpineEpilogue::kNone);
        auto       specialized = builder.Build<MatmulMmt4dConstantOp>(
            lhs, pack.result(0), prepared.bias, ::pir::Value(), ::pir::Value(), prepared.pad, shape, tile.mb, tile.nb,
            tile.kb, epilogue, transB, tile.perm_inner,
            prepared.scale, prepared.correction, prepared.out_zp, prepared.precision, output_dtype, transA);
        PreserveAlgorithmGeometry(matmul, specialized.operation());
        ::pir::ReplaceValueAndOutputs(matmul->result(0), specialized.result(0), outputs);
        matmul->Erase();
    }

    // Import already selected the semantic type and fixed operand schema.
    // Stage2 only chooses scheduling and prepares immutable padding.
    void RewritePool(::pir::Builder & builder, ::pir::Operation * pool, std::vector<::pir::Value> * outputs) {
        const bool global_pooling = pool->isa<PoolNdGlobalAvgOp>() || pool->isa<PoolNdGlobalMaxOp>();
        const bool average = ::paddle::dialect::IsLocalAveragePool(pool->name()) || pool->isa<PoolNdGlobalAvgOp>();
        const size_t first_encoding = global_pooling ? 1 : 2;

        const ::pir::Value input       = pool->operand_source(0);
        const auto         shape       = OutputShape(pool);
        const std::string  data_format = ReadStrOrDefault(pool, "data_format", "NHWC");
        const auto input_shape = ValueShape(input);
        PADDLE_ENFORCE_EQ(input_shape.size() >= 3 && input_shape.size() <= 5, true,
                          ::common::errors::InvalidArgument("Pool requires rank 3/4/5"));
        const size_t spatial = input_shape.size() - 2;
        auto               tile        = hlir::framework::DecideInnerTileNC(caps_, pool);

        const std::string precision = ReadStrOrDefault(pool, "precision", "float");
        PADDLE_ENFORCE_EQ(precision == "float" || precision == "int8", true,
                          ::common::errors::InvalidArgument("unsupported pool precision"));
        ::pir::Value input_scale, input_zp, out_scale, out_zp;
        double       input_zero_point = 0;
        if (precision == "int8") {
            PADDLE_ENFORCE_EQ(pool->num_operands(), first_encoding + 4,
                              ::common::errors::InvalidArgument("int8 pool has an invalid operand schema"));
            PADDLE_ENFORCE_EQ(::pir::GraphTensors(*this) != nullptr, true,
                              ::common::errors::InvalidArgument("int8 pool requires initializer data context"));
            auto & context = *::pir::GraphTensors(*this);
            input_scale    = pool->operand_source(first_encoding + 0);
            input_zp       = pool->operand_source(first_encoding + 1);
            out_scale      = pool->operand_source(first_encoding + 2);
            out_zp         = pool->operand_source(first_encoding + 3);
            for (const auto value : { input_scale, input_zp, out_scale, out_zp }) {
                PADDLE_ENFORCE_EQ(context.Read(value).size(), 1U,
                                  ::common::errors::InvalidArgument("pool quantization must be constant per-tensor"));
            }
            for (const auto value : { input_scale, out_scale }) {
                const double scale = context.Read(value)[0];
                PADDLE_ENFORCE_EQ(std::isfinite(scale) && scale > 0, true,
                                  ::common::errors::InvalidArgument("pool scales must be positive and finite"));
            }
            input_zero_point = context.Read(input_zp)[0];
            if (!average) {
                PADDLE_ENFORCE_EQ(context.Read(input_scale) == context.Read(out_scale) &&
                                      context.Read(input_zp) == context.Read(out_zp), true,
                                  ::common::errors::InvalidArgument(
                                      "MaxPool preserves its input encoding; requantization must remain an explicit QDQ boundary"));
            }
        } else {
            for (size_t slot = first_encoding; slot < first_encoding + 4; ++slot) {
                PADDLE_ENFORCE_EQ(!pool->operand_source(slot), true,
                                  ::common::errors::InvalidArgument("floating Pool cannot contain integer encodings"));
            }
        }

        builder.set_insertion_point(pool);
        if (global_pooling) {
            if (average) {
                auto specialized = builder.Build<PoolNdGlobalAvgOp>(input, shape, tile.nb, data_format, input_scale,
                                                                    input_zp, out_scale, out_zp, precision);
                ::pir::ReplaceValueAndOutputs(pool->result(0), specialized.result(0), outputs);
            } else {
                auto specialized = builder.Build<PoolNdGlobalMaxOp>(input, shape, tile.nb, data_format, input_scale,
                                                                    input_zp, out_scale, out_zp, precision);
                ::pir::ReplaceValueAndOutputs(pool->result(0), specialized.result(0), outputs);
            }
        } else {
            const auto kernel = ReadIntVecOrDefault(pool, "kernel_size", std::vector<int64_t>(spatial, 1));
            const auto strides = ReadIntVecOrDefault(pool, "strides", std::vector<int64_t>(spatial, 1));
            auto paddings = ReadIntVecOrDefault(pool, "paddings", std::vector<int64_t>(spatial * 2, 0));
            const auto padding_algorithm = ReadStrOrDefault(pool, "padding_algorithm", "NOTSET");
            // Semantics attributes the algorithm ops must carry (the v2
            // row-table kernels consume them; a dropped attribute silently
            // changes numerics — avg divisor, dilated taps). Both pool kinds
            // preserve dilation; backend admission owns kernel availability.
            const int64_t ceil_mode = ReadIntOrDefault(pool, "ceil_mode", 0);
            PADDLE_ENFORCE_EQ(ceil_mode == 0 || ceil_mode == 1, true,
                              ::common::errors::InvalidArgument("pool ceil_mode must be zero or one"));
            const auto dilations = ReadIntVecOrDefault(pool, "dilations", std::vector<int64_t>(spatial, 1));
            int64_t count_include_pad = 0;
            if (average) {
                count_include_pad = ReadIntOrDefault(pool, "count_include_pad", 0);
                PADDLE_ENFORCE_EQ(count_include_pad == 0 || count_include_pad == 1, true,
                                  ::common::errors::InvalidArgument(
                                      "AveragePool count_include_pad must be 0 or 1, got %d",
                                      static_cast<int>(count_include_pad)));
            }
            if (spatial == 2)
                tile = hlir::framework::DecideInnerTilePool2d(caps_, pool, average, kernel, strides, dilations);
            const bool last = ChannelsLast(data_format);
            const size_t spatial_axis = last ? 1 : 2;
            paddings = ::cinn::common::ResolvePoolNdGeometry(
                std::vector<int64_t>(input_shape.begin() + spatial_axis, input_shape.begin() + spatial_axis + spatial),
                kernel, strides, paddings, dilations, ceil_mode != 0, padding_algorithm).paddings;
            ::pir::Value pad;
            const auto channels = input_shape.at(last ? input_shape.size() - 1 : 1);
            if (precision == "int8" && channels > 0) {
                const double padding_value = average ? input_zero_point : -128.0;
                pad = ::paddle::dialect::BuildAssignValue(
                    builder, padding_value, { channels }, ::pir::Int8Type::get(builder.ir_context()));
            } else if (precision == "float" && channels > 0) {
                pad = SharedZeroPadVector(builder, input);
            }
            // Unknown C has no constant-sized pad. Row-table kernels use
            // explicit validity masks; native runtime-tap fallbacks materialize
            // their transient pad row in the current-shape external workspace.
            ::pir::Value result;
            if (average) {
                if (spatial == 1) result = builder.Build<Pool1DAvgOp>(
                    input, pad, shape, tile.mb, tile.nb, kernel, strides, paddings, data_format, dilations,
                    count_include_pad, ceil_mode, input_scale, input_zp, out_scale, out_zp, precision, padding_algorithm).result(0);
                else if (spatial == 2) result = builder.Build<Pool2DAvgOp>(
                    input, pad, shape, tile.mb, tile.nb, kernel, strides, paddings, data_format, dilations,
                    count_include_pad, ceil_mode, input_scale, input_zp, out_scale, out_zp, precision, padding_algorithm).result(0);
                else if (spatial == 3) result = builder.Build<Pool3DAvgOp>(
                    input, pad, shape, tile.mb, tile.nb, kernel, strides, paddings, data_format, dilations,
                    count_include_pad, ceil_mode, input_scale, input_zp, out_scale, out_zp, precision, padding_algorithm).result(0);
            } else {
                if (spatial == 1) result = builder.Build<Pool1DMaxOp>(
                    input, pad, shape, tile.mb, tile.nb, kernel, strides, paddings, data_format, dilations,
                    ceil_mode, input_scale, input_zp, out_scale, out_zp, precision, padding_algorithm).result(0);
                else if (spatial == 2) result = builder.Build<Pool2DMaxOp>(
                    input, pad, shape, tile.mb, tile.nb, kernel, strides, paddings, data_format, dilations,
                    ceil_mode, input_scale, input_zp, out_scale, out_zp, precision, padding_algorithm).result(0);
                else if (spatial == 3) result = builder.Build<Pool3DMaxOp>(
                    input, pad, shape, tile.mb, tile.nb, kernel, strides, paddings, data_format, dilations,
                    ceil_mode, input_scale, input_zp, out_scale, out_zp, precision, padding_algorithm).result(0);
            }
            ::pir::ReplaceValueAndOutputs(pool->result(0), result, outputs);
        }
        pool->Erase();
    }

    // Prepare the target layout once: FP32 16x8 inner-N; FP16 32x8 inner-K
    // on IME2/VLEN1024, otherwise inner-N. Dispatch must honor this layout
    // even when a matching scalar fallback is needed.
    void RewriteSEModule(::pir::Builder & builder, ::pir::Operation * se) {
        const auto input_type = se->operand_source(0).type().dyn_cast<DenseTensorType>();
        const bool int8       = ReadStrOrDefault(se, "precision", "float") == "int8";
        if (!input_type || (!input_type.dtype().isa<::pir::Float16Type>() &&
                            !input_type.dtype().isa<::pir::Float32Type>() && !int8)) {
            return;
        }
        for (int slot : { 1, 3 }) {  // W0, W1
            const ::pir::Value weight = se->operand_source(slot);
            if (weight.defining_op() != nullptr) {
                return;  // not a constant initializer: nothing to pack at init
            }
            if (int8) {
                const auto weight_type = weight.type().dyn_cast<DenseTensorType>();
                PADDLE_ENFORCE_EQ(weight_type && weight_type.dtype().isa<::pir::Float16Type>(), true,
                                  ::common::errors::InvalidArgument("int8 SE requires folded fp16 MV weights"));
                if (!::pir::GraphTensors(*this) ||
                    !(*::pir::GraphTensors(*this)).IsInitializer(weight)) {
                    return;
                }
            }
        }
        const auto module = se->dyn_cast<SEModuleOp>();
        const auto tile = hlir::framework::DecideSEWeightTile(
            caps_, input_type.dtype(), module.activation0(), module.activation1());
        builder.set_insertion_point(se);
        if (int8) {
            for (int slot : { 2, 4 }) {
                const auto bias = se->operand_source(slot);
                const auto bias_type = bias.type().dyn_cast<DenseTensorType>();
                if (!bias_type.dtype().isa<::pir::Float16Type>()) {
                    auto cast = builder.Build<CastOp>(bias, ::phi::DataType::FLOAT16);
                    se->operand(slot).set_source(cast.result(0));
                }
            }
        }
        if (tile.nb == 1 && tile.kb == 1) return;
        for (int slot : { 1, 3 }) {
            const ::pir::Value weight = se->operand_source(slot);
            auto pack = builder.Build<Conv2dMmt4dPackWeightOp>(weight, tile.nb, tile.kb, tile.perm_inner);
            se->operand(slot).set_source(pack.result(0));
        }
    }

    bool IsConstantPreparedValue(::pir::Operation * consumer, ::pir::Value value) {
        if (!value) return false;
        if (!::pir::GraphTensors(*this)) return !value.defining_op();
        const auto & context = *::pir::GraphTensors(*this);
        if (context.IsInitializer(value)) return true;
        std::unordered_set<::pir::Value> constants;
        for (auto arg : consumer->GetParent()->args()) {
            if (context.IsInitializer(arg)) constants.insert(arg);
        }
        for (auto & previous : *consumer->GetParent()) {
            if (&previous == consumer) break;
            if (HasConstantPreparationInputs(&previous, constants)) {
                for (auto result : previous.results()) constants.insert(result);
            }
        }
        return constants.count(value) != 0;
    }

    // Pack constant recurrent weight R [4H, H] into per-gate 5D MV layout
    // [4, ceil(H/nb), ceil(H/kb), inner0, inner1] via Reshape + Conv2dMmt4dPackWeightOp(group=4).
    // Runs after half-dequant and transpose rewrites so DynamicQuantizeLSTM's
    // DQ -> [cast] -> squeeze -> permute_single_axis chain is recognized as constant preparation
    // and hoisted cleanly into module_init.
    void RewriteLstmRecurrence(::pir::Builder & builder, ::pir::Operation * lstm) {
        if (lstm->num_operands() < 2 || !lstm->operand_source(0) || !lstm->operand_source(1)) return;
        const auto xw = lstm->operand_source(0);
        const auto r = lstm->operand_source(1);
        const auto xw_type = xw.type().dyn_cast<DenseTensorType>();
        const auto r_type = r.type().dyn_cast<DenseTensorType>();
        if (!xw_type || !r_type ||
            (!r_type.dtype().isa<::pir::Float32Type>() && !r_type.dtype().isa<::pir::Float16Type>())) {
            return;
        }
        const auto xw_dims = ::common::vectorize<int64_t>(xw_type.dims());
        const auto r_dims = ::common::vectorize<int64_t>(r_type.dims());
        if (xw_dims.size() != 3 || r_dims.size() != 2) return;
        const int64_t hidden = r_dims[1];
        if (hidden <= 0 || hidden > std::numeric_limits<int64_t>::max() / 4) return;
        const int64_t gate = hidden * 4;
        if (r_dims[0] != gate || xw_dims[2] != gate) return;
        if (!IsConstantPreparedValue(lstm, r)) return;

        const auto tile = hlir::framework::DecideMvWeightTile(caps_, r_type.dtype());
        if (tile.nb == 1 && tile.kb == 1) return;

        builder.set_insertion_point(lstm);
        auto r_4d = builder.Build<::paddle::dialect::ReshapeOp>(r, std::vector<int64_t>{ gate, hidden, 1, 1 });
        auto packed = builder.Build<Conv2dMmt4dPackWeightOp>(
            r_4d.result(0), tile.nb, tile.kb, tile.perm_inner, /*ic_expand=*/0, /*kw_expand=*/0, /*group=*/4);
        lstm->operand(1).set_source(packed.result(0));
    }

    hlir::framework::TargetCapabilities caps_;
    bool disable_float16_epilogue_;
    OpSpecializationPolicy policy_;

    // Shared zero pad vector state: per-dtype max input-channel count (sized
    // once in Run) and the lazily materialized full([max_ic], 0) value.
    // Transposes the expanded rewrite has already absorbed. The transpose
    // traversal runs after the conv traversal over a snapshot taken before it,
    // so an absorbed transpose is still in that list and must be erased when
    // reached instead of rewritten.
    std::unordered_set<::pir::Operation *> consumed_transposes_;
    std::unordered_map<::phi::DataType, int64_t>   max_pad_ic_;
    std::unordered_map<::phi::DataType, ::pir::Value> zero_pad_;
};

}  // namespace

std::unique_ptr<::pir::Pass> CreateOpSpecializationPass(const common::Target & target, bool disable_float16_epilogue,
                                                        OpSpecializationPolicy policy) {
    return std::make_unique<OpSpecializationPass>(target, disable_float16_epilogue, policy);
}

}  // namespace cinn::dialect::ir
