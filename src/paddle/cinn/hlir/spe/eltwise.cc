// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/tile_access_lowering.h"
#include "paddle/cinn/hlir/spe/pointwise_call.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "core/pointwise_ops.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/clip_utils.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::spe {
namespace {

ir::Expr Fold(ir::Expr expr) {
    return framework::SimplifyTileExpr(expr);
}

ir::Expr E(int64_t value) {
    return ir::Expr(value);
}

int64_t ParameterCount(const TileStorageView & view) {
    ir::Expr count(int64_t(1));
    for (const auto & axis : view.logical_domain.axes) {
        count = Fold(ir::Mul::Make(count, axis.size));
    }
    const auto * constant = count.As<ir::IntImm>();
    PADDLE_ENFORCE_EQ(constant != nullptr && constant->value > 0, true,
                      ::common::errors::InvalidArgument("encoding parameters require a static positive logical shape"));
    return constant->value;
}

ir::Expr ParameterOffset(const OpTileInvocation & invocation, uint32_t slot, const ir::Expr & index) {
    const auto & operand = RequireTensorOperand(invocation, slot);
    const auto & storage = *operand.tensor;
    VerifyOperandAccess(invocation, slot, slot);
    std::vector<ir::Expr> point(storage.logical_domain.axes.size(), E(0));
    if (ParameterCount(storage) != 1) {
        PADDLE_ENFORCE_EQ(point.size(), 1U,
                          ::common::errors::InvalidArgument("per-axis encoding must be a logical vector"));
        point[0] = index;
    }
    return storage.ElemOffset(point);
}

template <typename T> ir::Expr DefaultTypedBoundExpr(bool is_min) {
    if constexpr (std::is_floating_point_v<T>) {
        return ir::Expr(is_min ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::infinity());
    } else {
        return ir::Expr(is_min ? std::numeric_limits<T>::lowest() : std::numeric_limits<T>::max());
    }
}

template <typename T> ir::Expr DoubleToTypedBoundExpr(double value, bool is_min) {
    if constexpr (std::is_floating_point_v<T>) {
        return ir::Expr(static_cast<T>(value));
    } else {
        if (std::isnan(value)) {
            return DefaultTypedBoundExpr<T>(is_min);
        }
        const double lo = static_cast<double>(std::numeric_limits<T>::lowest());
        const double hi = static_cast<double>(std::numeric_limits<T>::max());
        if (value <= lo) {
            return ir::Expr(std::numeric_limits<T>::lowest());
        }
        if (value >= hi) {
            return ir::Expr(std::numeric_limits<T>::max());
        }
        return ir::Expr(static_cast<T>(value));
    }
}

ir::Expr DefaultTypedClipBound(common::Type type, bool is_min) {
    if (type.is_float16()) {
        return ir::Expr(
            common::float16(is_min ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity()));
    }
    if (type.is_float(32)) return DefaultTypedBoundExpr<float>(is_min);
    if (type.is_float(64)) return DefaultTypedBoundExpr<double>(is_min);
    if (type.is_int(8)) return DefaultTypedBoundExpr<int8_t>(is_min);
    if (type.is_uint(8)) return DefaultTypedBoundExpr<uint8_t>(is_min);
    if (type.is_int(16)) return DefaultTypedBoundExpr<int16_t>(is_min);
    if (type.is_uint(16)) return DefaultTypedBoundExpr<uint16_t>(is_min);
    if (type.is_int(32)) return DefaultTypedBoundExpr<int32_t>(is_min);
    if (type.is_uint(32)) return DefaultTypedBoundExpr<uint32_t>(is_min);
    if (type.is_int(64)) return DefaultTypedBoundExpr<int64_t>(is_min);
    if (type.is_uint(64)) return DefaultTypedBoundExpr<uint64_t>(is_min);
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported typed Clip dtype"));
}

ir::Expr DoubleToTypedClipBound(common::Type type, double value, bool is_min) {
    if (type.is_float16()) return ir::Expr(common::float16(static_cast<float>(value)));
    if (type.is_float(32)) return DoubleToTypedBoundExpr<float>(value, is_min);
    if (type.is_float(64)) return DoubleToTypedBoundExpr<double>(value, is_min);
    if (type.is_int(8)) return DoubleToTypedBoundExpr<int8_t>(value, is_min);
    if (type.is_uint(8)) return DoubleToTypedBoundExpr<uint8_t>(value, is_min);
    if (type.is_int(16)) return DoubleToTypedBoundExpr<int16_t>(value, is_min);
    if (type.is_uint(16)) return DoubleToTypedBoundExpr<uint16_t>(value, is_min);
    if (type.is_int(32)) return DoubleToTypedBoundExpr<int32_t>(value, is_min);
    if (type.is_uint(32)) return DoubleToTypedBoundExpr<uint32_t>(value, is_min);
    if (type.is_int(64)) return DoubleToTypedBoundExpr<int64_t>(value, is_min);
    if (type.is_uint(64)) return DoubleToTypedBoundExpr<uint64_t>(value, is_min);
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported typed Clip dtype"));
}

ir::Expr ScalarToTypedClipBound(common::Type type, const ::phi::Scalar & scalar) {
    if (type.is_float16()) return ir::Expr(common::float16(scalar.to<float>()));
    if (type.is_float(32)) return ir::Expr(scalar.to<float>());
    if (type.is_float(64)) return ir::Expr(scalar.to<double>());
    if (type.is_int(8)) return ir::Expr(scalar.to<int8_t>());
    if (type.is_uint(8)) return ir::Expr(scalar.to<uint8_t>());
    if (type.is_int(16)) return ir::Expr(scalar.to<int16_t>());
    if (type.is_uint(16)) return ir::Expr(scalar.to<uint16_t>());
    if (type.is_int(32)) return ir::Expr(scalar.to<int32_t>());
    if (type.is_uint(32)) return ir::Expr(scalar.to<uint32_t>());
    if (type.is_int(64)) return ir::Expr(scalar.to<int64_t>());
    if (type.is_uint(64)) return ir::Expr(scalar.to<uint64_t>());
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported typed Clip dtype"));
}

ir::Expr ReadTypedClipBound(const OpTileInvocation & invocation, uint32_t slot, common::Type type, bool is_min) {
    const auto read_attr_fallback = [&]() -> ir::Expr {
        const char * attr_name = is_min ? "min" : "max";
        if (const auto attr = invocation.op->attribute(attr_name)) {
            if (const auto v = attr.dyn_cast<::pir::FloatAttribute>()) {
                return DoubleToTypedClipBound(type, static_cast<double>(v.data()), is_min);
            }
            if (const auto v = attr.dyn_cast<::pir::DoubleAttribute>()) {
                return DoubleToTypedClipBound(type, v.data(), is_min);
            }
        }
        return DefaultTypedClipBound(type, is_min);
    };
    if (slot >= invocation.operands.size()) {
        return read_attr_fallback();
    }
    const auto & operand = invocation.operands[slot];
    if (operand.kind == OperandSlotKind::kAbsent) {
        return read_attr_fallback();
    }
    if (operand.kind == OperandSlotKind::kAttribute) {
        const auto * source = invocation.op->operand_source(slot).defining_op();
        PADDLE_ENFORCE_NOT_NULL(source, ::common::errors::InvalidArgument("clip attribute bound has no defining op"));
        if (!source->HasAttribute("value") && source->name() == "pd_op.full" && source->num_operands() > 1) {
            source = source->operand_source(1).defining_op();
            PADDLE_ENFORCE_NOT_NULL(source, ::common::errors::InvalidArgument("clip Full scalar source is missing"));
        }
        const auto value = source->attribute("value");
        if (const auto scalar = value.dyn_cast<::paddle::dialect::ScalarAttribute>()) {
            return ScalarToTypedClipBound(type, scalar.data());
        }
        if (const auto scalar = value.dyn_cast<::pir::Int64Attribute>()) {
            return ScalarToTypedClipBound(type, ::phi::Scalar(scalar.data()));
        }
        if (const auto scalar = value.dyn_cast<::pir::Int32Attribute>()) {
            return ScalarToTypedClipBound(type, ::phi::Scalar(scalar.data()));
        }
        if (const auto scalar = value.dyn_cast<::pir::FloatAttribute>()) {
            return DoubleToTypedClipBound(type, static_cast<double>(scalar.data()), is_min);
        }
        if (const auto scalar = value.dyn_cast<::pir::DoubleAttribute>()) {
            return DoubleToTypedClipBound(type, scalar.data(), is_min);
        }
        PADDLE_THROW(::common::errors::InvalidArgument("typed clip bound must be a scalar attribute"));
    }
    PADDLE_ENFORCE_EQ(ParameterCount(*operand.tensor), 1,
                      ::common::errors::InvalidArgument("clip bounds must be scalar"));
    PADDLE_ENFORCE_EQ(operand.tensor->tensor->type() == type, true,
                      ::common::errors::InvalidArgument("typed clip bound dtype mismatch"));
    return ir::Load::Make(ir::Expr(operand.tensor->tensor), { ParameterOffset(invocation, slot, E(0)) });
}

ir::stmt::BlockRef LowerElementwise(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto * op   = invocation.op;
    if (op->name() == "pd_op.softplus") {
        const auto is_default = [op](const char * name, double expected) {
            const auto attr = op->attribute(name);
            if (!attr) return true;
            if (auto value = attr.dyn_cast<::pir::DoubleAttribute>()) return value.data() == expected;
            if (auto value = attr.dyn_cast<::pir::FloatAttribute>()) return value.data() == expected;
            return false;
        };
        PADDLE_ENFORCE_EQ(is_default("beta", 1.0) && is_default("threshold", 20.0), true,
                          ::common::errors::InvalidArgument("SPE Softplus supports only ONNX defaults"));
    }
    using ::spacemit::core::PointwiseFamily;
    const auto * descriptor = ::spacemit::core::FindPointwise(op->name());
    PADDLE_ENFORCE_EQ(descriptor && descriptor->tile_elementwise, true,
                      ::common::errors::InvalidArgument("unsupported Tile pointwise operation {}", op->name()));
    const bool binary  = descriptor->data_arity == 2;
    const bool logical = descriptor->family == PointwiseFamily::kLogical;
    const bool bitwise = descriptor->family == PointwiseFamily::kBitwise;
    const bool        quantize   = op->name() == "pd_op.quantize_linear";
    PADDLE_ENFORCE_EQ(op->HasAttribute("quantize_dtype"), false,
        ::common::errors::InvalidArgument("TileCompiler does not lower explicit QuantizeLinear division precision"));
    const bool        dequantize = op->name() == "pd_op.dequantize_linear";
    const bool        boundary   = quantize || dequantize;
    const auto        precision  = op->attribute("precision").dyn_cast<::pir::StrAttribute>();
    const bool        quantized  = precision && precision.AsString() == "int8";
    const auto &      output     = RequireOutput(invocation, 0);
    const auto &      out        = output.storage.tensor;
    const auto &      input      = RequireTensorOperand(invocation, 0);
    const auto &      in         = input.tensor->tensor;
    const bool        typed_clip = op->name() == "pd_op.clip" && !quantized;
    const int64_t     out_bytes  = out->type().bytes();
    std::string kernel =
        boundary  ? (quantize ? (in->type().is_float16() ? "spe_quantize_with_scale_type" : "spe_quantize") :
                                "spe_dequantize") :
        quantized ? (binary ? "spe_binary_quantize" : "spe_unary_quantize") :
                    (binary ? "spe_binary" : "spe_unary");

    int64_t parameter_axis = -1;
    if (boundary || quantized) {
        const uint32_t first        = descriptor->data_arity;
        const uint32_t count        = boundary ? 2 : binary ? 6 : 4;
        const auto     integer_type = dequantize ? in->type() : out->type();
        PADDLE_ENFORCE_EQ(integer_type.is_int(8) || (dequantize && integer_type.is_int(32)), true,
                          ::common::errors::InvalidArgument("QDQ storage must be i8 or constant i32 DQ"));
        for (uint32_t slot = first; slot < first + count; ++slot) {
            const auto & storage = *RequireTensorOperand(invocation, slot).tensor;
            const bool   scale   = (slot - first) % 2 == 0;
            PADDLE_ENFORCE_EQ(boundary || ParameterCount(storage) == 1, true,
                              ::common::errors::InvalidArgument("fused elementwise requires per-tensor encoding"));
            PADDLE_ENFORCE_EQ(
                scale ? storage.tensor->type().is_float(32) : storage.tensor->type() == integer_type, true,
                ::common::errors::InvalidArgument("QDQ requires f32 scale and matching integer zero point"));
        }
        if (boundary) {
            const auto quantization = paddle::dialect::QuantizationType(op);
            const auto block_size   = op->attribute("block_size");
            PADDLE_ENFORCE_EQ(
                quantization != "perblock" && (!block_size ||
                                               (block_size.isa<::pir::Int64Attribute>() &&
                                                block_size.dyn_cast<::pir::Int64Attribute>().data() == 0) ||
                                               (block_size.isa<::pir::Int32Attribute>() &&
                                                block_size.dyn_cast<::pir::Int32Attribute>().data() == 0)),
                true, ::common::errors::InvalidArgument("blocked QDQ is not supported"));
            const auto real_type = quantize ? in->type() : out->type();
            PADDLE_ENFORCE_EQ(real_type.is_float(32) || real_type.is_float16(), true,
                              ::common::errors::InvalidArgument("QDQ real storage must be f32 or f16"));
            const auto & scale      = *RequireTensorOperand(invocation, 1).tensor;
            const auto & zero_point = *RequireTensorOperand(invocation, 2).tensor;
            const auto   count      = ParameterCount(scale);
            PADDLE_ENFORCE_EQ(count, ParameterCount(zero_point),
                              ::common::errors::InvalidArgument("QDQ scale and zero point shapes differ"));
            if (quantization == "pertensor") {
                PADDLE_ENFORCE_EQ(count, 1,
                                  ::common::errors::InvalidArgument("per-tensor QDQ requires scalar parameters"));
            } else {
                PADDLE_ENFORCE_EQ(scale.logical_domain.axes.size(), 1U,
                                  ::common::errors::InvalidArgument("per-axis QDQ scale must be a vector"));
                parameter_axis  = paddle::dialect::QuantizationAxis(op->attributes());
                const auto rank = output.storage.logical_domain.axes.size();
                if (parameter_axis < 0) {
                    parameter_axis += rank;
                }
                PADDLE_ENFORCE_EQ(parameter_axis >= 0 && parameter_axis < static_cast<int64_t>(rank), true,
                                  ::common::errors::InvalidArgument("QDQ axis is outside logical rank"));
                const auto   axis_size     = Fold(output.storage.logical_domain.axes[parameter_axis].size);
                const auto * axis_constant = axis_size.As<ir::IntImm>();
                PADDLE_ENFORCE_EQ(
                    axis_constant != nullptr && axis_constant->value == count, true,
                    ::common::errors::InvalidArgument("QDQ encoding length does not match its logical axis"));
            }
        }
    }

    std::vector<PointwiseAccessView> views;
    for (uint32_t slot = 0; slot < descriptor->data_arity; ++slot) {
        const auto & operand = RequireTensorOperand(invocation, slot);
        views.push_back({ &*operand.tensor, &RequireOperandAccess(operand, slot) });
    }
    if (op->name() == "pd_op.geglu" || op->name() == "pd_op.swiglu") {
        const auto & op_name = op->name();
        PADDLE_ENFORCE_EQ(quantized, false,
                          ::common::errors::InvalidArgument("%s does not support quantized lowering", op_name.c_str()));
        const auto & rhs = RequireTensorOperand(invocation, 1).tensor->tensor;
        PADDLE_ENFORCE_EQ(in->type() == out->type() && rhs->type() == out->type() &&
                              (out->type().is_float(32) || out->type().is_float16()),
                          true,
                          ::common::errors::InvalidArgument("%s supports matching FP32 or FP16 tensors only",
                                                            op_name.c_str()));
        const auto & out_axes = output.storage.logical_domain.axes;
        for (uint32_t slot = 0; slot < 2; ++slot) {
            const auto & in_axes = views[slot].storage->logical_domain.axes;
            PADDLE_ENFORCE_EQ(in_axes.size(), out_axes.size(),
                              ::common::errors::InvalidArgument("%s requires same-rank inputs without broadcasting",
                                                                op_name.c_str()));
            PADDLE_ENFORCE_EQ(
                views[slot].access->input_axes.size(), out_axes.size(),
                ::common::errors::InvalidArgument("%s access rank must match output rank", op_name.c_str()));
            for (size_t axis = 0; axis < out_axes.size(); ++axis) {
                const auto in_sz  = Fold(in_axes[axis].size);
                const auto out_sz = Fold(out_axes[axis].size);
                if (const auto * ic = in_sz.As<ir::IntImm>()) {
                    if (const auto * oc = out_sz.As<ir::IntImm>()) {
                        PADDLE_ENFORCE_EQ(ic->value, oc->value,
                                          ::common::errors::InvalidArgument("%s requires identical input shapes",
                                                                            op_name.c_str()));
                    }
                }
                const auto & mapping = views[slot].access->input_axes[axis];
                if (mapping.kind == framework::AxisAccessKind::kBroadcast) {
                    const auto * oc = out_sz.As<ir::IntImm>();
                    PADDLE_ENFORCE_EQ(
                        oc != nullptr && oc->value == 1, true,
                        ::common::errors::InvalidArgument("%s does not support broadcasted inputs", op_name.c_str()));
                }
            }
        }
    }
    const bool use_2d = !boundary || parameter_axis < 0;
    auto loop = MakePointwiseLoopNest(output, views, "tile_axis_", parameter_axis);
    Pointwise2DLoopNest rectangle;
    if (use_2d) {
        rectangle = MakePointwise2DLoopNest(output, views, "tile_axis_");
        loop = rectangle.loop;
        kernel = logical        ? (binary ? "spe_logical_binary_2d" : "spe_logical_unary_2d") :
                 bitwise        ? (binary ? "spe_bitwise_binary_2d" : "spe_bitwise_unary_2d") :
                 typed_clip     ? "spe_clip_2d" :
                 boundary       ? (quantize ? "spe_quantize_2d" : "spe_dequantize_2d") :
                 quantized      ? (binary ? "spe_binary_2d_quantize" : "spe_unary_2d_quantize") :
                                  (binary ? "spe_binary_2d" : "spe_unary_2d");
    }
    const auto column_begin = use_2d ? rectangle.column_begin : loop.vector_begin;
    const auto out_span = NormalizePointwiseOutput(output, loop.output_block, column_begin);
    std::vector<NormalizedPointwiseSpan> spans;
    for (uint32_t slot = 0; slot < views.size(); ++slot) {
        auto span = NormalizePointwiseSpan(*views[slot].storage, *views[slot].access, loop.output_block, column_begin);
        span.required_guard = use_2d ? rectangle.inputs[slot].required_guard :
            Fold(ir::And::Make(span.required_guard, out_span.required_guard));
        VerifyPointwiseAccess(invocation, slot, slot, use_2d ? rectangle.covered_block : loop.output_block, span);
        spans.push_back(std::move(span));
    }
    const auto parameter_index = parameter_axis >= 0 ? loop.output_block.axes[parameter_axis].begin : E(0);
    const auto parameter_value = [&](uint32_t slot, bool scale) {
        const auto & storage = *RequireTensorOperand(invocation, slot).tensor;
        const auto   value =
            ir::Load::Make(ir::Expr(storage.tensor), { ParameterOffset(invocation, slot, parameter_index) });
        return scale ? value : ir::Cast::Make(common::Int(32), value);
    };
    const auto            in_offset  = Fold(ir::Mul::Make(spans[0].element_offset, E(in->type().bytes())));
    const auto            out_offset = Fold(ir::Mul::Make(out_span.element_offset, E(out_bytes)));
    const auto            size       = use_2d ? rectangle.output.cols : loop.vector_count;
    std::vector<ir::Expr> reads;
    if (!binary) {
        reads = { ir::Expr(in), in_offset, E(in->type().bytes()), ir::Expr(out), out_offset, E(out_bytes), size };
        if (use_2d) {
            reads = { ir::Expr(in), in_offset,
                      Fold(ir::Mul::Make(rectangle.inputs[0].row_stride_elements, E(in->type().bytes()))),
                      ir::Expr(out), out_offset,
                      Fold(ir::Mul::Make(rectangle.output.row_stride_elements, E(out_bytes))),
                      rectangle.output.rows, rectangle.output.cols };
        }
        // An int8 site may ask for the table implementation of its op; a
        // floating-point site may not, because the flag means something else
        // there. Kinds whose kernel has no table ignore the request, so the
        // rule stays "quantized sites take the table" rather than a list of
        // kinds that must be kept in step with the library.
        const int64_t unary_precision_mode = quantized ? kSpeUnaryTableMode : 0;
        if (logical || bitwise) {
            // Logical and bitwise 2D unary kernels take the 8-arg view ABI with no config.
        } else if (typed_clip) {
            reads.push_back(ReadTypedClipBound(invocation, 1, in->type(), /*is_min=*/true));
            reads.push_back(ReadTypedClipBound(invocation, 2, in->type(), /*is_min=*/false));
        } else if (op->name() == "pd_op.clip") {
            ::common::pointwise_quantization::ClipBounds bounds;
            PADDLE_ENFORCE_EQ(::pir::ReadConstantClipBounds(op, nullptr, &bounds), true,
                              ::common::errors::InvalidArgument("encoded Clip requires canonical real bounds"));
            reads.push_back(MakeSpeUnaryConfig("clip", { ir::Expr(bounds.minimum), ir::Expr(bounds.maximum) },
                                               unary_precision_mode));
        } else if (quantized && op->name() == "pd_op.sigmoid") {
            reads.push_back(MakeSpeUnaryConfig("sigmoid", {}, unary_precision_mode));
        } else if (op->name() == "pd_op.swish") {
            reads.push_back(MakeSpeUnaryConfig("swish", {}, unary_precision_mode));
        } else if (op->name() == "pd_op.gelu") {
            reads.push_back(MakeSpeUnaryConfig("gelu", {}, unary_precision_mode));
        } else if (op->name() == "pd_op.hard_sigmoid") {
            const auto read_float = [op](const char * name, float fallback) {
                const auto attribute = op->attribute(name);
                if (!attribute) {
                    return fallback;
                }
                const auto value = attribute.dyn_cast<::pir::FloatAttribute>();
                PADDLE_ENFORCE_EQ(static_cast<bool>(value), true,
                                  ::common::errors::InvalidArgument("hard_sigmoid attribute must be float"));
                return value.data();
            };
            reads.push_back(MakeSpeUnaryConfig(
                "hard_sigmoid", { ir::Expr(read_float("slope", 0.2f)), ir::Expr(read_float("offset", 0.5f)) },
                unary_precision_mode));
        } else if (op->name() == "pd_op.hard_swish") {
            reads.push_back(MakeSpeUnaryConfig("hard_swish", {}, unary_precision_mode));
        } else if (op->name() == "pd_op.shrink") {
            const auto read_float = [op](const char * name, float fallback) {
                const auto attribute = op->attribute(name);
                if (!attribute) {
                    return fallback;
                }
                const auto value = attribute.dyn_cast<::pir::FloatAttribute>();
                PADDLE_ENFORCE_EQ(static_cast<bool>(value), true,
                                  ::common::errors::InvalidArgument("shrink attribute must be float"));
                return value.data();
            };
            reads.push_back(MakeSpeUnaryConfig(
                "shrink", { ir::Expr(read_float("bias", 0.0f)), ir::Expr(read_float("lambd", 0.5f)) },
                unary_precision_mode));
        } else if (op->name() == "pd_op.thresholded_relu") {
            const auto attribute = op->attribute("alpha");
            float      alpha     = 1.0f;
            if (attribute) {
                const auto value = attribute.dyn_cast<::pir::FloatAttribute>();
                PADDLE_ENFORCE_EQ(static_cast<bool>(value), true,
                                  ::common::errors::InvalidArgument("thresholded_relu alpha attribute must be float"));
                alpha = value.data();
            }
            reads.push_back(MakeSpeUnaryConfig("thresholded_relu", { ir::Expr(alpha) }, unary_precision_mode));
        } else {
            reads.push_back(E(0));
        }
        if (boundary && use_2d) {
            reads.resize(8);  // Q/DQ has scalar encoding, never unary config.
            reads.push_back(parameter_value(1, true));
            reads.push_back(parameter_value(2, false));
        } else if (boundary) {
            const auto & scale       = *RequireTensorOperand(invocation, 1).tensor;
            const auto & zp          = *RequireTensorOperand(invocation, 2).tensor;
            const auto   input_bytes = in->type().bytes();
            const auto   zp_bytes    = zp.tensor->type().bytes();
            reads                    = { ir::Expr(in),
                                         in_offset,
                                         MakeSpeArray({ Fold(ir::Mul::Make(size, E(input_bytes))), E(input_bytes) }),
                                         ir::Expr(scale.tensor),
                                         Fold(ir::Mul::Make(ParameterOffset(invocation, 1, parameter_index), E(4))),
                                         MakeSpeArray({ E(4) }),
                                         ir::Expr(zp.tensor),
                                         Fold(ir::Mul::Make(ParameterOffset(invocation, 2, parameter_index), E(zp_bytes))),
                                         MakeSpeArray({ E(zp_bytes) }),
                                         ir::Expr(out),
                                         out_offset,
                                         MakeSpeArray({ Fold(ir::Mul::Make(size, E(out_bytes))), E(out_bytes) }),
                                         E(1),
                                         size };
        } else if (quantized) {
            for (uint32_t slot = 1; slot < 5; ++slot) {
                reads.push_back(parameter_value(slot, slot % 2 == 1));
            }
        }
    }
    // GELU and GeGLU select between erf and tanh kernels by their `approximate`
    // attribute rather than by op name, so the semantic tag carries the variant.
    std::string semantic = op->name();
    if (semantic == "pd_op.gelu") {
        const auto approximate = op->attribute("approximate");
        const auto value = approximate ? approximate.dyn_cast<::pir::StrAttribute>() : nullptr;
        if (value && value.AsString() == "tanh") {
            semantic = "pd_op.gelu_tanh";
        }
    } else if (semantic == "pd_op.geglu") {
        PADDLE_ENFORCE_EQ(!spans[0].broadcast && !spans[1].broadcast, true,
                          ::common::errors::InvalidArgument("pd_op.geglu does not support broadcasted spans"));
        const auto  approximate = op->attribute("approximate");
        std::string mode        = "none";
        if (approximate) {
            const auto value = approximate.dyn_cast<::pir::StrAttribute>();
            PADDLE_ENFORCE_EQ(static_cast<bool>(value), true,
                              ::common::errors::InvalidArgument("pd_op.geglu approximate attribute must be string"));
            mode = value.AsString();
        }
        PADDLE_ENFORCE_EQ(mode == "none" || mode == "tanh", true,
                          ::common::errors::InvalidArgument("pd_op.geglu approximate must be \"none\" or \"tanh\""));
        if (mode == "tanh") {
            semantic = "pd_op.geglu_tanh";
        }
    } else if (semantic == "pd_op.swiglu") {
        PADDLE_ENFORCE_EQ(!spans[0].broadcast && !spans[1].broadcast, true,
                          ::common::errors::InvalidArgument("pd_op.swiglu does not support broadcasted spans"));
    } else if (semantic == "pd_op.mod") {
        const auto fmod_attr = op->attribute("fmod");
        int64_t    fmod_val  = 0;
        if (fmod_attr) {
            if (auto v = fmod_attr.dyn_cast<::pir::Int64Attribute>()) {
                fmod_val = v.data();
            } else if (auto v = fmod_attr.dyn_cast<::pir::Int32Attribute>()) {
                fmod_val = v.data();
            } else {
                PADDLE_THROW(::common::errors::InvalidArgument("pd_op.mod fmod attribute must be integer"));
            }
        }
        PADDLE_ENFORCE_EQ(fmod_val == 0 || fmod_val == 1, true,
                          ::common::errors::InvalidArgument("pd_op.mod fmod must be 0 or 1"));
        if (fmod_val == 1) {
            semantic = "pd_op.mod_trunc";
        }
    }
    std::map<std::string, ir::attr_t> attrs = {
        {"spe.name_space", use_2d ? "spekernel_ext" : "spekernel" },
        { "spe.dtype",     SpeDtypeName(in->type()) },
        { "spe.out_dtype", SpeDtypeName(out->type()) },
        { "spe.semantic",  std::move(semantic)      }
    };
    if (binary) {
        attrs["spe.lhs_dtype"] = SpeDtypeName(in->type());
        attrs["spe.rhs_dtype"] = SpeDtypeName(RequireTensorOperand(invocation, 1).tensor->tensor->type());
    }
    if (boundary) {
        attrs["spe.dtype"]     = SpeDtypeName(in->type());
        attrs["spe.out_dtype"] = SpeDtypeName(out->type());
    }
    if (binary) {
        Binary2DCall call;
        call.kernel = kernel;
        call.attrs = attrs;
        for (size_t i = 0; i < 2; ++i) {
            const auto & tensor = RequireTensorOperand(invocation, i).tensor->tensor;
            call.addresses[i] = {ir::Expr(tensor),
                Fold(ir::Mul::Make(spans[i].element_offset, E(tensor->type().bytes()))),
                Fold(ir::Mul::Make(rectangle.inputs[i].row_stride_elements, E(tensor->type().bytes())))};
            call.inputs[i] = {rectangle.inputs[i].rows, rectangle.inputs[i].cols};
        }
        call.addresses[2] = {ir::Expr(out), out_offset,
            Fold(ir::Mul::Make(rectangle.output.row_stride_elements, E(out_bytes)))};
        if (quantized) {
            for (uint32_t slot = 2; slot < 8; ++slot)
                call.parameters.push_back(parameter_value(slot, slot % 2 == 0));
        }
        return WrapPointwiseLoopNest(loop, ir::stmt::BlockRef({ir::stmt::Evaluate(call.Encode())}));
    }
    const auto call = MakeSpeCall(kernel, std::move(reads), { ir::Expr(out), out_offset }, std::move(attrs));
    return WrapPointwiseLoopNest(loop, ir::stmt::BlockRef({ ir::stmt::Evaluate(call) }));
}

}  // namespace

// One fused int8 -> int8 requantization per uniform row block. The replaced
// DQ->Q pair materialized an f32 tensor between the two boundaries; this kernel
// reads and writes integer bytes only, so the intermediate never exists.
//
// The ext kernel offsets and row strides are byte counts. The row count is how many uniform outer rows the pointwise nest
// folds; the kernel's own row stride carries them, so a band of W*C rows costs
// one call instead of one per pixel. An un-foldable nest keeps rows at one,
// which reproduces the single contiguous call. See
// doc/tile_compiler/spe_kernel.md for the per-n arithmetic bodies.
ir::stmt::BlockRef LowerRequantizeLinear(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    const auto * op = invocation.op;
    const auto & output = RequireOutput(invocation, 0);
    const auto & out    = output.storage.tensor;
    const auto & input  = RequireTensorOperand(invocation, 0);
    const auto & in     = input.tensor->tensor;
    PADDLE_ENFORCE_EQ(in->type() == out->type() && in->type().is_int(8), true,
                      ::common::errors::InvalidArgument("requantization requires int8 input and output"));
    for (uint32_t slot = 1; slot < 5; ++slot) {
        const auto & storage = *RequireTensorOperand(invocation, slot).tensor;
        PADDLE_ENFORCE_EQ(ParameterCount(storage) == 1, true,
                          ::common::errors::InvalidArgument("requantization requires one scalar per encoding"));
        const bool scale = slot == 1 || slot == 3;
        PADDLE_ENFORCE_EQ(scale ? storage.tensor->type().is_float(32) : storage.tensor->type().is_int(8), true,
                          ::common::errors::InvalidArgument("requantization requires f32 scales and int8 zero points"));
    }
    std::vector<PointwiseAccessView> views;
    for (uint32_t slot = 0; slot < 1U; ++slot) {
        const auto & operand = RequireTensorOperand(invocation, slot);
        views.push_back({ &*operand.tensor, &RequireOperandAccess(operand, slot) });
    }
    auto       loop         = MakePointwiseLoopNest(output, views, "requantize_axis_");
    const auto vector_begin = loop.vector_begin;
    const auto fold         = FoldPointwiseRows(&loop, *views[0].storage, *views[0].access, output);
    const auto out_span     = NormalizePointwiseOutput(output, loop.output_block, vector_begin);
    auto       in_span = NormalizePointwiseSpan(*views[0].storage, *views[0].access, loop.output_block, vector_begin);
    const auto covered_block = PointwiseCoveredBlock(loop, vector_begin);
    in_span.required_guard = PointwiseRectangleGuard(output, *views[0].storage, *views[0].access, covered_block);
    VerifyPointwiseAccess(invocation, 0, 0, covered_block, in_span);
    // Every encoding parameter is a per-tensor scalar, so its storage offset is
    // the constant element 0 of its own logical domain.
    const auto parameter_value = [&](uint32_t slot, bool scale) {
        const auto & storage = *RequireTensorOperand(invocation, slot).tensor;
        const auto   value   = ir::Load::Make(ir::Expr(storage.tensor), { ParameterOffset(invocation, slot, E(0)) });
        return scale ? value : ir::Cast::Make(common::Int(32), value);
    };
    const auto size = loop.vector_count;
    const auto in_offset = Fold(ir::Mul::Make(in_span.element_offset, E(in->type().bytes())));
    const auto out_offset = Fold(ir::Mul::Make(out_span.element_offset, E(out->type().bytes())));
    const auto reads = std::vector<ir::Expr>{ ir::Expr(in), in_offset,
        Fold(ir::Mul::Make(ir::Select::Make(ir::EQ::Make(fold.rows, E(1)), size, fold.input_row_stride), E(in->type().bytes()))),
        ir::Expr(out), out_offset,
        Fold(ir::Mul::Make(ir::Select::Make(ir::EQ::Make(fold.rows, E(1)), size, fold.output_row_stride), E(out->type().bytes()))),
        fold.rows, size, parameter_value(1, true), parameter_value(2, false),
        parameter_value(3, true), parameter_value(4, false) };
    std::map<std::string, ir::attr_t> attrs = { { "spe.name_space", "spekernel_ext" },
        { "spe.dtype", SpeDtypeName(in->type()) }, { "spe.out_dtype", SpeDtypeName(out->type()) },
        { "spe.semantic", op->name() } };
    const auto call = MakeSpeCall("spe_requantize_2d", reads, { ir::Expr(out), out_offset }, std::move(attrs));
    loop.vector_count = Fold(ir::Mul::Make(size, fold.rows));
    return WrapPointwiseLoopNest(loop, ir::stmt::BlockRef({ ir::stmt::Evaluate(call) }));
}


// A worker owns complete reductions and only partitions independent output
// coordinates. Flatten only the explicitly contiguous reduction span; all
// address arithmetic uses the bound physical views, including pitched tiles.
ir::stmt::BlockRef LowerMean(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    (void) ctx;
    PADDLE_ENFORCE_NOT_NULL(invocation.op,
                            ::common::errors::InvalidArgument("reduction lowering requires a source op"));
    const std::string & op_name = invocation.op->name();
    PADDLE_ENFORCE_EQ(op_name == "pd_op.mean" || op_name == "pd_op.sum", true,
                      ::common::errors::InvalidArgument("unsupported reduction op %s", op_name));
    const bool is_sum = op_name == "pd_op.sum";
    const auto & operand = RequireTensorOperand(invocation, 0);
    const auto & input = *operand.tensor;
    const auto & access = RequireOperandAccess(operand, 0);
    const auto & output = RequireOutput(invocation, 0);
    const auto & out = output.storage;
    VerifyOperandAccess(invocation, 0, 0);
    const auto type = out.tensor->type();
    const bool sum_numeric =
        type.is_float(32) || type.is_float16() || type.is_float(64) || type.is_int(8) || type.is_uint(8) ||
        type.is_int(16) || type.is_uint(16) || type.is_int(32) || type.is_uint(32) || type.is_int(64) ||
        type.is_uint(64);
    PADDLE_ENFORCE_EQ(input.tensor->type() == type &&
                          (is_sum ? sum_numeric : (type.is_float(32) || type.is_float16())),
                      true, ::common::errors::InvalidArgument("unsupported reduction dtype"));
    std::vector<size_t> reduced;
    for (size_t axis = 0; axis < access.input_axes.size(); ++axis) {
        if (access.input_axes[axis].kind == framework::AxisAccessKind::kFull) reduced.push_back(axis);
    }
    PADDLE_ENFORCE_EQ(reduced.empty(), false,
                      ::common::errors::InvalidArgument("reduction requires explicit full reduction axes"));
    int64_t count = 1;
    for (size_t i = 0; i < reduced.size(); ++i) {
        const auto axis = reduced[i];
        const int64_t extent = input.logical_domain.axes[axis].size.as_int64();
        PADDLE_ENFORCE_GT(extent, 0, ::common::errors::InvalidArgument("reduction requires positive extents"));
        PADDLE_ENFORCE_LE(extent, std::numeric_limits<int64_t>::max() / count,
                          ::common::errors::InvalidArgument("reduction extent overflows"));
        count *= extent;
        if (i > 0) {
            PADDLE_ENFORCE_EQ(axis, reduced[i - 1] + 1,
                              ::common::errors::InvalidArgument("reduction axes must be contiguous"));
            const auto expected = Fold(ir::Mul::Make(E(extent), input.strides_elements[axis]));
            const auto equal = Fold(ir::EQ::Make(input.strides_elements[axis - 1], expected));
            const auto * proof = equal.As<ir::UIntImm>();
            PADDLE_ENFORCE_EQ(proof != nullptr && proof->value != 0, true,
                              ::common::errors::InvalidArgument("reduction has discontinuous physical axes"));
        }
    }
    const int64_t bytes = out.tensor->type().bytes();
    PADDLE_ENFORCE_LE(count, std::numeric_limits<int64_t>::max() / bytes,
                      ::common::errors::InvalidArgument("reduction bytes overflow"));
    const auto reduce_stride = input.strides_elements[reduced.back()];
    const bool trailing = reduced.back() + 1 == input.logical_domain.axes.size() &&
                          reduce_stride.is_constant() && reduce_stride.as_int64() == 1;
    const size_t rank = output.iteration_region.axes.size();
    PADDLE_ENFORCE_GT(rank, 0U, ::common::errors::InvalidArgument("reduction requires positive output rank"));
    const auto & last = access.input_axes.back();
    const bool vector = !trailing && last.kind == framework::AxisAccessKind::kMapped &&
        last.output_axis == static_cast<int64_t>(rank - 1) && input.strides_elements.back().is_constant() &&
        input.strides_elements.back().as_int64() == 1 && out.strides_elements.back().is_constant() &&
        out.strides_elements.back().as_int64() == 1;
    const auto begin = [](const framework::TensorRegion & region) {
        std::vector<ir::Expr> point;
        for (const auto & axis : region.axes) point.push_back(axis.begin);
        return point;
    };
    auto point = begin(output.iteration_region);
    std::vector<ir::Var> ordinals;
    const std::string prefix = is_sum ? "sum_axis_" : "mean_axis_";
    for (size_t axis = 0; axis < rank - (vector ? 1 : 0); ++axis) {
        ir::Var ordinal(prefix + std::to_string(axis), common::Int(64));
        point[axis] = MakeOutputAxisBlock(output.iteration_region.axes[axis], ir::Expr(ordinal), 1).logical_begin;
        ordinals.push_back(ordinal);
    }
    const auto input_point = framework::MapInputPoint(access, point,
        std::vector<ir::Expr>(access.input_axes.size(), E(0)), begin(input.logical_domain));
    const auto input_offset = input.ByteOffset(input_point);
    const auto output_offset = out.ByteOffset(point);
    // Each call produces c independent values, reducing n elements per value.
    // CN reads a trailing span. NC walks pitched rows over a channel vector
    // (or one output at a time when the mapped axis is not contiguous).
    const auto channels = vector ? output.iteration_region.axes.back().size : E(1);
    const auto pitch = trailing ? E(count * bytes) : Fold(ir::Mul::Make(reduce_stride, E(bytes)));
    const char * kernel   = trailing ? "spe_reduce_cn" : "spe_reduce_nc";
    const char * semantic = is_sum ? "pd_op.sum" : "pd_op.mean";
    const auto call = MakeSpeCall(kernel,
        { ir::Expr(input.tensor), input_offset, MakeSpeArray({ pitch, E(bytes) }),
          ir::Expr(out.tensor), output_offset, MakeSpeArray({ E(bytes), E(bytes) }),
          channels, E(count) },
        { ir::Expr(out.tensor), output_offset },
        { { "spe.name_space", "spekernel_ext" },
          { "spe.semantic", semantic },
          { "spe.dtype", SpeDtypeName(out.tensor->type()) } });
    auto body = ir::stmt::BlockRef({ ir::stmt::Evaluate(call) });
    if (vector) body = ir::stmt::BlockRef({ ir::stmt::IfThenElse(ir::GT::Make(channels, E(0)), body) });
    for (size_t axis = ordinals.size(); axis-- > 0;) {
        body = ir::stmt::BlockRef({ ir::stmt::For(ordinals[axis], E(0), output.iteration_region.axes[axis].size,
            ir::ForType::Serial, ir::DeviceAPI::Host, body) });
    }
    return body;
}

ir::stmt::BlockRef LowerUnary(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    return LowerElementwise(invocation, ctx);
}

ir::stmt::BlockRef LowerBinary(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    return LowerElementwise(invocation, ctx);
}

}  // namespace cinn::hlir::spe
