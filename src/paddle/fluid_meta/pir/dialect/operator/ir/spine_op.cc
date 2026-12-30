// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "paddle/common/conv_transpose_storage.h"
#include "paddle/common/pool_geometry.h"
#include "paddle/phi_meta/core/dim_utils.h"
#include "paddle/phi_meta/infermeta/infermeta.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/dialect/shape/transforms/shape_optimization_pass.h"
#include "paddle/pir/include/dialect/shape/utils/dim_expr.h"
#include "paddle/pir/include/dialect/shape/utils/dim_expr_builder.h"
#include "paddle/pir/include/dialect/shape/utils/shape_or_data_expr.h"

namespace paddle::dialect {

const char * ColScaleOp::attributes_name[ColScaleOp::attributes_num] = { "channels" };

const char * ColSumColScaleHpOp::attributes_name[ColSumColScaleHpOp::attributes_num] = { "channels", "weight_format" };

const char * ColSumOp::attributes_name[ColSumOp::attributes_num] = { "weight_format" };

const char * ParallelDispatchOp::attributes_name[ParallelDispatchOp::attributes_num] = { "num_threads",
                                                                                          "parallel_tile_sizes" };
const char * ExtractTensorOp::attributes_name[ExtractTensorOp::attributes_num]       = { "sizes", "origin" };
const char * InsertTensorOp::attributes_name[InsertTensorOp::attributes_num]         = { "sizes", "origin" };
const char * Conv2dIm2colMmt4dOp::attributes_name[Conv2dIm2colMmt4dOp::attributes_num] = {
    "mb",        "nb",          "kb",    "epilogue",   "data_format",     "strides",  "paddings",
    "dilations", "kernel_size", "group", "perm_inner", "output_channels", "precision"
};
const char * Conv2dIm2colMmt4dWithBinaryOp::attributes_name[attributes_num] = {
    "mb",        "nb",          "kb",    "epilogue",   "data_format",     "strides",   "paddings",
    "dilations", "kernel_size", "group", "perm_inner", "output_channels", "precision", "binary_type"
};
const char * Conv3dIm2colMmt4dOp::attributes_name[Conv3dIm2colMmt4dOp::attributes_num] = {
    "mb",        "nb",          "kb",    "epilogue",   "data_format",     "strides",  "paddings",
    "dilations", "kernel_size", "group", "perm_inner", "output_channels", "precision"
};
const char * Conv1dIm2colMmt4dOp::attributes_name[Conv1dIm2colMmt4dOp::attributes_num] = {
    "mb",        "nb",          "kb",    "epilogue",   "data_format",     "strides",  "paddings",
    "dilations", "kernel_size", "group", "perm_inner", "output_channels", "precision"
};
const char * Conv2dTransposeMmt4dOp::attributes_name[Conv2dTransposeMmt4dOp::attributes_num] = {
    "mb", "nb", "kb", "perm_inner", "data_format", "strides", "paddings", "dilations",
    "kernel_size", "group", "output_channels", "matrix_kernel", "pack_pad_row"
};
const char * Conv1dTransposeMmt4dOp::attributes_name[Conv1dTransposeMmt4dOp::attributes_num] = {
    "mb", "nb", "kb", "perm_inner", "data_format", "strides", "paddings", "dilations",
    "kernel_size", "group", "output_channels", "matrix_kernel", "pack_pad_row"
};
const char * Conv3dTransposeMmt4dOp::attributes_name[Conv3dTransposeMmt4dOp::attributes_num] = {
    "mb", "nb", "kb", "perm_inner", "data_format", "strides", "paddings", "dilations",
    "kernel_size", "group", "output_channels", "matrix_kernel", "pack_pad_row"
};
const char * Conv2dTransposeMmt4dPackWeightOp::attributes_name[Conv2dTransposeMmt4dPackWeightOp::attributes_num] = {
    "nb", "kb", "perm_inner", "group"
};
const char * Conv2dTransposeSubpixelMmt4dOp::attributes_name[Conv2dTransposeSubpixelMmt4dOp::attributes_num] = {
    "mb", "nb", "kb", "perm_inner", "data_format", "strides", "paddings", "dilations",
    "kernel_size", "group", "output_channels", "matrix_kernel", "pack_pad_row"
};
const char * Conv1dTransposeSubpixelMmt4dOp::attributes_name[Conv1dTransposeSubpixelMmt4dOp::attributes_num] = {
    "mb", "nb", "kb", "perm_inner", "data_format", "strides", "paddings", "dilations",
    "kernel_size", "group", "output_channels", "matrix_kernel", "pack_pad_row"
};
const char * Conv2dTransposeSubpixelPackWeightOp::attributes_name[Conv2dTransposeSubpixelPackWeightOp::attributes_num] = {
    "nb", "kb", "perm_inner", "group", "strides"
};
const char * Conv1dTransposeSubpixelPackWeightOp::attributes_name[Conv1dTransposeSubpixelPackWeightOp::attributes_num] = {
    "nb", "kb", "perm_inner", "group", "strides"
};
const char * Conv1dTransposeMmt4dPackWeightOp::attributes_name[Conv1dTransposeMmt4dPackWeightOp::attributes_num] = {
    "nb", "kb", "perm_inner", "group"
};
const char * Conv3dTransposeMmt4dPackWeightOp::attributes_name[Conv3dTransposeMmt4dPackWeightOp::attributes_num] = {
    "nb", "kb", "perm_inner", "group"
};
const char * Conv2dExpandIm2colMmt4dOp::attributes_name[Conv2dExpandIm2colMmt4dOp::attributes_num] = {
    "mb",       "nb",        "kb",          "epilogue",        "data_format", "strides",
    "paddings", "dilations", "kernel_size", "output_channels", "precision"
};
const char * Conv1dDirectOp::attributes_name[Conv1dDirectOp::attributes_num] = {
    "mb",       "nb",          "kb",          "epilogue",       "data_format", "strides", "paddings",
    "dilations", "kernel_size", "group",       "output_channels", "precision"
};
const char * Conv2dDirectOp::attributes_name[Conv2dDirectOp::attributes_num] = {
    "mb",       "nb",          "kb",          "epilogue",       "data_format", "strides", "paddings",
    "dilations", "kernel_size", "group",       "output_channels", "precision"
};
const char * Conv2dDwOp::attributes_name[Conv2dDwOp::attributes_num]   = { "mb",          "nb",       "data_format",
                                                                           "strides",     "paddings", "dilations",
                                                                           "kernel_size", "epilogue", "output_channels",
                                                                           "precision" };
const char * Conv2dGdwOp::attributes_name[Conv2dGdwOp::attributes_num] = { "mb",          "nb",          "multiplier",
                                                                           "data_format", "strides",     "paddings",
                                                                           "dilations",   "kernel_size", "epilogue",
                                                                           "output_channels", "precision" };
const char * Pool1DAvgOp::attributes_name[Pool1DAvgOp::attributes_num] = {
    "mb",        "nb",          "kernel_size", "strides", "paddings", "dilations", "count_include_pad",
    "ceil_mode", "data_format", "precision", "padding_algorithm"
};
const char * Pool1DMaxOp::attributes_name[Pool1DMaxOp::attributes_num] = { "mb",        "nb",          "kernel_size",
                                                                           "strides",   "paddings",    "dilations",
                                                                           "ceil_mode", "data_format", "precision", "padding_algorithm" };
const char * Pool3DAvgOp::attributes_name[Pool3DAvgOp::attributes_num] = {
    "mb",        "nb",          "kernel_size", "strides", "paddings", "dilations", "count_include_pad",
    "ceil_mode", "data_format", "precision", "padding_algorithm"
};
const char * Pool3DMaxOp::attributes_name[Pool3DMaxOp::attributes_num] = { "mb",        "nb",          "kernel_size",
                                                                           "strides",   "paddings",    "dilations",
                                                                           "ceil_mode", "data_format", "precision", "padding_algorithm" };
const char * Pool2DAvgOp::attributes_name[Pool2DAvgOp::attributes_num] = {
    "mb",        "nb",          "kernel_size", "strides", "paddings", "dilations", "count_include_pad",
    "ceil_mode", "data_format", "precision", "padding_algorithm"
};
const char * Pool2DMaxOp::attributes_name[Pool2DMaxOp::attributes_num] = { "mb",        "nb",          "kernel_size",
                                                                           "strides",   "paddings",    "dilations",
                                                                           "ceil_mode", "data_format", "precision", "padding_algorithm" };
const char * PoolNdGlobalAvgOp::attributes_name[PoolNdGlobalAvgOp::attributes_num]             = { "nb", "data_format",
                                                                                                   "precision" };
const char * PoolNdGlobalMaxOp::attributes_name[PoolNdGlobalMaxOp::attributes_num]             = { "nb", "data_format",
                                                                                                   "precision" };
const char * Conv1dMmt4dPackWeightOp::attributes_name[Conv1dMmt4dPackWeightOp::attributes_num] = { "nb", "kb", "perm_inner", "group" };
const char * Conv3dMmt4dPackWeightOp::attributes_name[Conv3dMmt4dPackWeightOp::attributes_num] = { "nb", "kb", "perm_inner", "group" };
const char * Conv2dMmt4dPackWeightOp::attributes_name[Conv2dMmt4dPackWeightOp::attributes_num] = {
    "nb", "kb", "perm_inner", "ic_expand", "kw_expand", "group"
};
const char * Conv1dDirectPackWeightOp::attributes_name[Conv1dDirectPackWeightOp::attributes_num] = { "nb", "kb", "group" };
const char * Conv2dDirectPackWeightOp::attributes_name[Conv2dDirectPackWeightOp::attributes_num] = { "nb", "kb", "group" };
const char * Conv2dDwPackWeightOp::attributes_name[Conv2dDwPackWeightOp::attributes_num]   = { "nb" };
const char * Conv2dGdwPackWeightOp::attributes_name[Conv2dGdwPackWeightOp::attributes_num] = { "nb", "multiplier" };
const char * MatmulMmt4dConstantOp::attributes_name[MatmulMmt4dConstantOp::attributes_num]       = {
    "mb", "nb", "kb", "epilogue", "transB", "perm_inner", "precision", "transA"
};
const char * MatmulMmt4dConstantWithBinaryOp::attributes_name[MatmulMmt4dConstantWithBinaryOp::attributes_num] = {
    "mb", "nb", "kb", "epilogue", "transB", "perm_inner", "precision", "transA", "binary_type"
};
const char * MatmulMmt4dOp::attributes_name[MatmulMmt4dOp::attributes_num] = {
    "mb", "nb", "kb", "transA", "transB", "perm_inner", "epilogue", "precision"
};
const char * MatmulMmt4dPackWeightOp::attributes_name[MatmulMmt4dPackWeightOp::attributes_num] = {
    "nb", "kb", "transB", "perm_inner"
};
const char * SEModuleOp::attributes_name[SEModuleOp::attributes_num] = { "data_format", "c0", "c1", "precision", "activation0", "activation1" };
const char * PermuteSingleAxisOp::attributes_name[PermuteSingleAxisOp::attributes_num] = { "from", "to" };
const char * PermuteExpandSingleAxisOp::attributes_name[PermuteExpandSingleAxisOp::attributes_num] = {
    "from", "to", "paddings", "channel_align", "precision"
};

namespace {

void AddAlgorithmQuantization(pir::OperationArgument & argument,
                              pir::Value               input,
                              pir::Value               scale,
                              pir::Value               col_sum,
                              pir::Value               out_zp,
                              const std::string &      precision,
                              int64_t                  epilogue,
                              pir::Value               bias) {
    const bool dequant = (epilogue & SpineEpilogue::kDequant) != 0;
    PADDLE_ENFORCE_EQ(!dequant || (precision == "int8" &&
                          !(epilogue & (SpineEpilogue::kRequant | SpineEpilogue::kHpRequant | SpineEpilogue::kHpAddBias))), true,
                      ::common::errors::InvalidArgument("dequant requires INT8 arithmetic without requant or HP epilogues"));
    const bool hp_dequant = (epilogue & SpineEpilogue::kHpDequant) != 0;
    PADDLE_ENFORCE_EQ(!hp_dequant || (precision == "int8" &&
                          epilogue == (SpineEpilogue::kHpDequant | SpineEpilogue::kHpAddBias | SpineEpilogue::kRelu)),
                      true, ::common::errors::InvalidArgument("invalid HP dequant epilogue"));
    const bool hp_requant = (epilogue & SpineEpilogue::kHpRequant) != 0;
    const bool hp_bias = (epilogue & SpineEpilogue::kHpAddBias) != 0;
    if (hp_bias) {
        const auto bias_type = bias ? bias.type().dyn_cast<DenseTensorType>() : DenseTensorType{};
        PADDLE_ENFORCE_EQ(bias_type && bias_type.dtype().isa<pir::Float16Type>(), true,
                          ::common::errors::InvalidArgument("HP algorithm bias must be f16"));
    }
    PADDLE_ENFORCE_EQ(precision == "float" || precision == "int8", true,
                      ::common::errors::InvalidArgument("algorithm precision must be float or int8"));
    if (precision == "int8" && (hp_requant || hp_dequant)) {
        PADDLE_ENFORCE_EQ(hp_bias && !(epilogue & SpineEpilogue::kRequant) && scale && !col_sum && !out_zp, true,
                          ::common::errors::InvalidArgument("HP quantization requires half parameters and folded correction/zp"));
        const auto scale_type = scale.type().dyn_cast<DenseTensorType>();
        PADDLE_ENFORCE_EQ(input.type().dyn_cast<DenseTensorType>().dtype().isa<pir::Int8Type>() &&
                              scale_type && scale_type.dtype().isa<pir::Float16Type>(), true,
                          ::common::errors::InvalidArgument("HP quantization requires i8 input and f16 scale"));
    } else if (precision == "int8") {
        PADDLE_ENFORCE_EQ(static_cast<bool>(scale && col_sum) && (dequant ? !out_zp : static_cast<bool>(out_zp)), true,
                          ::common::errors::InvalidArgument("int8 algorithm requires scale/correction and an output zero-point only for requant"));
        const auto dtype = [](pir::Value v) {
            return v.type().dyn_cast<DenseTensorType>().dtype();
        };
        PADDLE_ENFORCE_EQ(dtype(input).isa<pir::Int8Type>() && dtype(scale).isa<pir::Float32Type>() &&
                              dtype(col_sum).isa<pir::Int32Type>() && (dequant || dtype(out_zp).isa<pir::Int8Type>()),
                          true,
                          ::common::errors::InvalidArgument("int8 algorithm parameter dtypes must be i8/f32/i32/i8"));
        const auto correction_shape = col_sum.type().dyn_cast<DenseTensorType>().dims();
        PADDLE_ENFORCE_EQ(correction_shape.size(), 2,
                          ::common::errors::InvalidArgument("int8 algorithm col_sum must have shape [nc,nb]"));
        PADDLE_ENFORCE_EQ(correction_shape[0] > 0 && correction_shape[1] > 0, true,
                          ::common::errors::InvalidArgument("int8 algorithm col_sum dimensions must be positive"));
    } else {
        PADDLE_ENFORCE_EQ(static_cast<bool>(scale || col_sum || out_zp), false,
                          ::common::errors::InvalidArgument("float algorithm quantization operands must be empty"));
    }
    argument.AddInput(scale);
    argument.AddInput(col_sum);
    argument.AddInput(out_zp);
    argument.AddAttribute("precision", pir::StrAttribute::get(pir::IrContext::Instance(), precision));
}

void AddPoolQuantization(pir::OperationArgument & argument,
                         pir::Value               input,
                         pir::Value               input_scale,
                         pir::Value               input_zp,
                         pir::Value               out_scale,
                         pir::Value               out_zp,
                         const std::string &      precision) {
    PADDLE_ENFORCE_EQ(precision == "float" || precision == "int8", true,
                      ::common::errors::InvalidArgument("pool precision must be float or int8"));
    if (precision == "int8") {
        PADDLE_ENFORCE_EQ(static_cast<bool>(input_scale && input_zp && out_scale && out_zp), true,
                          ::common::errors::InvalidArgument("int8 pool requires input/output scale and zero-point"));
        const auto dtype = [](pir::Value v) {
            return v.type().dyn_cast<DenseTensorType>().dtype();
        };
        PADDLE_ENFORCE_EQ(dtype(input).isa<pir::Int8Type>() && dtype(input_scale).isa<pir::Float32Type>() &&
                              dtype(input_zp).isa<pir::Int8Type>() && dtype(out_scale).isa<pir::Float32Type>() &&
                              dtype(out_zp).isa<pir::Int8Type>(),
                          true,
                          ::common::errors::InvalidArgument("int8 pool parameter dtypes must be i8/f32/i8/f32/i8"));
    } else {
        PADDLE_ENFORCE_EQ(static_cast<bool>(input_scale || input_zp || out_scale || out_zp), false,
                          ::common::errors::InvalidArgument("float pool quantization operands must be empty"));
    }
    argument.AddInput(input_scale);
    argument.AddInput(input_zp);
    argument.AddInput(out_scale);
    argument.AddInput(out_zp);
    argument.AddAttribute("precision", pir::StrAttribute::get(pir::IrContext::Instance(), precision));
}

::pir::Attribute MakeInt64Array(const std::vector<int64_t> & values) {
    std::vector<::pir::Attribute> attributes;
    attributes.reserve(values.size());
    for (const int64_t value : values) {
        attributes.push_back(::pir::Int64Attribute::get(::pir::IrContext::Instance(), value));
    }
    return ::pir::ArrayAttribute::get(::pir::IrContext::Instance(), std::move(attributes));
}

int64_t ResolveConvOutputChannels(const std::vector<int64_t> & output_shape, const std::string & data_format) {
    PADDLE_ENFORCE_EQ(output_shape.size() >= 3 && output_shape.size() <= 5, true,
                      ::common::errors::InvalidArgument("conv algorithm output shape must have rank 3, 4 or 5"));
    std::size_t channel_axis = 0;
    if (data_format == "NHWC" || data_format == "NWC" || data_format == "NDHWC") {
        channel_axis = output_shape.size() - 1;
    } else if (data_format == "NCHW" || data_format == "NCW" || data_format == "NCDHW") {
        channel_axis = 1;
    } else {
        PADDLE_THROW(::common::errors::InvalidArgument(
            "conv algorithm data_format must be NHWC or NCHW, but got {}", data_format));
    }
    const int64_t output_channels = output_shape[channel_axis];
    PADDLE_ENFORCE_GT(output_channels, 0,
                      ::common::errors::InvalidArgument("conv algorithm output channels must be positive"));
    return output_channels;
}

// Move `shape[from]` to position `to`, keeping every other element in relative
// order. This is the single-axis move `pd_op.permute_single_axis{from,to}`
// applies; templated so it works on both int64_t (static) and symbol::DimExpr
// (symbolic) dims.
template <typename T>
std::vector<T> MoveAxis(const std::vector<T> & shape, int64_t from, int64_t to) {
    const int64_t rank = static_cast<int64_t>(shape.size());
    PADDLE_ENFORCE_EQ(from >= 0 && from < rank, true,
                      ::common::errors::InvalidArgument("permute_single_axis `from` is out of range"));
    PADDLE_ENFORCE_EQ(to >= 0 && to < rank, true,
                      ::common::errors::InvalidArgument("permute_single_axis `to` is out of range"));
    std::vector<T> out;
    out.reserve(shape.size());
    if (from < to) {
        for (int64_t i = 0; i < rank; ++i) {
            if (i == from) {
                continue;
            }
            out.push_back(shape[static_cast<std::size_t>(i)]);
            if (i == to) {
                out.push_back(shape[static_cast<std::size_t>(from)]);
            }
        }
    } else {
        for (int64_t i = 0; i < rank; ++i) {
            if (i == to) {
                out.push_back(shape[static_cast<std::size_t>(from)]);
            }
            if (i == from) {
                continue;
            }
            out.push_back(shape[static_cast<std::size_t>(i)]);
        }
    }
    return out;
}

std::vector<int64_t> ReadInt64Array(const ::pir::AttributeMap & attrs, const std::string & name) {
    const auto it = attrs.find(name);
    if (it == attrs.end()) return {};
    const auto array = it->second.dyn_cast<::pir::ArrayAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(array), true,
                      ::common::errors::InvalidArgument("pd_op attribute {} is not an array", name));
    std::vector<int64_t> result;
    result.reserve(array.size());
    for (std::size_t i = 0; i < array.size(); ++i) {
        const auto element = array.at(i);
        if (const auto value = element.dyn_cast<::pir::Int64Attribute>()) {
            result.push_back(value.data());
        } else if (const auto value = element.dyn_cast<::pir::Int32Attribute>()) {
            result.push_back(value.data());
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("pd_op attribute {} has a non-integer element",
                                                           name));
        }
    }
    return result;
}

std::vector<int64_t> ReadInt64Array(const ::pir::Operation & op, const std::string & name) {
    PADDLE_ENFORCE_EQ(op.HasAttribute(name), true,
                      ::common::errors::InvalidArgument("pd_op {} is missing attribute {}", op.name(), name));
    return ReadInt64Array(op.attributes(), name);
}

int64_t ReadInt64Attr(const ::pir::Operation & op, const std::string & name) {
    const auto attribute = op.attribute(name);
    PADDLE_ENFORCE_EQ(static_cast<bool>(attribute), true,
                      ::common::errors::InvalidArgument("pd_op {} is missing attribute {}", op.name(), name));
    if (const auto value = attribute.dyn_cast<::pir::Int64Attribute>()) {
        return value.data();
    }
    if (const auto value = attribute.dyn_cast<::pir::Int32Attribute>()) {
        return value.data();
    }
    PADDLE_THROW(::common::errors::InvalidArgument("pd_op {} attribute {} is not an integer", op.name(), name));
}

bool ReadBoolAttr(const ::pir::Operation & op, const std::string & name) {
    const auto attribute = op.attribute(name);
    PADDLE_ENFORCE_EQ(static_cast<bool>(attribute), true,
                      ::common::errors::InvalidArgument("pd_op {} is missing attribute {}", op.name(), name));
    return attribute.dyn_cast<::pir::BoolAttribute>().data();
}

std::string ReadStrAttr(const ::pir::Operation & op, const std::string & name) {
    const auto attribute = op.attribute(name);
    PADDLE_ENFORCE_EQ(static_cast<bool>(attribute), true,
                      ::common::errors::InvalidArgument("pd_op {} is missing attribute {}", op.name(), name));
    const auto str = attribute.dyn_cast<::pir::StrAttribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(str), true,
                      ::common::errors::InvalidArgument("pd_op {} attribute {} is not a string", op.name(), name));
    return str.AsString();
}

int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// ---- symbolic shape helpers ------------------------------------------------

symbol::DimExpr SymC(int64_t v) { return symbol::DimExpr{ v }; }

std::vector<symbol::DimExpr> GetSymShape(::pir::InferSymbolicShapeContext * ctx, ::pir::Value v) {
    if (ctx->HasShapeOrDataForValue(v)) {
        return ctx->GetShapeOrDataForValue(v).shape();
    }
    ctx->SetSymbolForValueByStaticShape(v);
    return ctx->GetShapeOrDataForValue(v).shape();
}

void SetSymShape(::pir::InferSymbolicShapeContext * ctx, ::pir::Value v, const std::vector<symbol::DimExpr> & dims) {
    ctx->SetShapeOrDataForValue(v, symbol::TensorShapeOrDataDimExprs(dims));
}

symbol::DimExpr SymCeilDiv(const symbol::DimExpr & a, int64_t b) {
    return (a + SymC(b - 1)) / SymC(b);
}

using Inputs = const std::vector<pir::Value> &;
using Types = std::vector<pir::Type>;

Types AlgorithmResult(pir::Value input, const std::vector<int64_t> & dims) {
    const auto type = input.type().cast<DenseTensorType>();
    return {DenseTensorType::get(type.ir_context(), type.dtype(), ::common::make_ddim(dims),
                                 type.data_layout(), type.lod(), type.offset())};
}

phi::MetaTensor ShapeMeta(const std::vector<int64_t> & dims) {
    return phi::MetaTensor(phi::TensorMeta(::common::make_ddim(dims), phi::DataType::FLOAT32));
}

int64_t Int(const pir::AttributeMap & attrs, const char * key, int64_t fallback = 0) {
    const auto it = attrs.find(key);
    if (it == attrs.end()) return fallback;
    if (auto v = it->second.dyn_cast<pir::Int32Attribute>()) return v.data();
    if (auto v = it->second.dyn_cast<pir::Int64Attribute>()) return v.data();
    SPINE_THROW_INVALID_ARGUMENT("Algorithm attribute {} requires an integer", key);
}

std::string String(const pir::AttributeMap & attrs, const char * key, const char * fallback) {
    const auto it = attrs.find(key);
    if (it == attrs.end()) return fallback;
    if (auto v = it->second.dyn_cast<pir::StrAttribute>()) return v.AsString();
    SPINE_THROW_INVALID_ARGUMENT("Algorithm attribute {} requires a string", key);
}

Types ConvMeta(const std::string & name, Inputs inputs, pir::AttributeMap & attrs) {
    const auto shape = ::common::vectorize(inputs.at(0).type().cast<DenseTensorType>().dims());
    SPINE_EXPECT(shape.size() >= 3 && shape.size() <= 5, "Algorithm Conv activation rank is invalid");
    const auto format = String(attrs, "data_format", "NHWC");
    const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
    const auto channels = shape[last ? shape.size() - 1 : 1];
    auto weight = ReadInt64Array(attrs, "logical_weight_shape");
    int64_t group = 1;
    if (name == Conv2dGdwOp::name()) {
        const auto multiplier = Int(attrs, "multiplier");
        const auto oc         = Int(attrs, "output_channels");
        SPINE_EXPECT((multiplier == 2 || multiplier == 4) && oc > 0 && oc % multiplier == 0,
                     "Algorithm Conv2dGdw multiplier/output_channels is invalid");
        if (!weight.empty()) {
            SPINE_EXPECT(weight.size() == 4 && weight[0] == oc && weight[1] == 1,
                         "Algorithm Conv2dGdw logical_weight_shape is invalid");
        }
        group = oc / multiplier;
    } else {
        group = Int(attrs, "group", name == Conv2dDwOp::name() ? (weight.empty() ? channels : weight[0]) : 1);
    }
    SPINE_EXPECT(group > 0 && group <= std::numeric_limits<int>::max(), "Algorithm Conv group is invalid");
    // Expanded windows consume padded input and the expanded kernel. The
    // original weight metadata still describes the unexpanded source.
    if (weight.empty() || name == Conv2dExpandIm2colMmt4dOp::name()) {
        const auto kernels = ReadInt64Array(attrs, "kernel_size");
        weight = { Int(attrs, "output_channels"),
                   name == Conv2dGdwOp::name() ? int64_t{ 1 } : (channels < 0 ? -1 : channels / group) };
        weight.insert(weight.end(), kernels.begin(), kernels.end());
    }
    SPINE_EXPECT(weight.size() == shape.size() && (channels < 0 || weight[1] < 0 ||
                 (channels % group == 0 && channels / group == weight[1])),
                 "Algorithm Conv current channels differ from immutable weight");
    phi::MetaTensor output;
    std::vector<int64_t> resolved;
    phi::ConvInferMeta(ShapeMeta(shape), ShapeMeta(weight), ReadInt64Array(attrs, "strides"),
                       ReadInt64Array(attrs, "paddings"), ReadInt64Array(attrs, "dilations"),
                       static_cast<int>(group), format, &output, String(attrs, "padding_algorithm", "NOTSET"), &resolved);
    if (!resolved.empty()) attrs["paddings"] = MakeInt64Array(resolved);
    if (name == Conv2dIm2colMmt4dWithBinaryOp::name()) {
        SPINE_EXPECT(inputs.size() == 14 && inputs[9] &&
                     inputs[9].type().cast<DenseTensorType>().dims() == output.dims(),
                     "Conv Add redispatch requires equal residual/output shapes; recompile a broadcasting graph");
    }
    return AlgorithmResult(inputs[0], ::common::vectorize(output.dims()));
}

Types ConvTransposeMeta(const std::string &, Inputs inputs, pir::AttributeMap & attrs) {
    const auto shape = ::common::vectorize(inputs.at(0).type().cast<DenseTensorType>().dims());
    const auto weight = ReadInt64Array(attrs, "logical_weight_shape");
    SPINE_EXPECT(weight.size() == shape.size(), "Algorithm ConvTranspose logical_weight_shape rank mismatch");
    phi::MetaTensor output;
    phi::ConvTransposeInferMeta(ShapeMeta(shape), ShapeMeta(weight), ReadInt64Array(attrs, "strides"),
                                ReadInt64Array(attrs, "paddings"), ReadInt64Array(attrs, "output_padding"),
                                Int(attrs, "group", 1), ReadInt64Array(attrs, "dilations"),
                                ReadInt64Array(attrs, "output_size"), String(attrs, "data_format", "NHWC"),
                                String(attrs, "padding_algorithm", "NOTSET"), &output);
    return AlgorithmResult(inputs[0], ::common::vectorize(output.dims()));
}

Types PoolMeta(const std::string & name, Inputs inputs, pir::AttributeMap & attrs) {
    // Pool and ConvTranspose dispatch retain declared pads. Their shared
    // geometry helpers derive the current physical pads from the policy.
    return InferMetaForOp(name, inputs, attrs);
}

Types MatmulMeta(const std::string & name, Inputs inputs, pir::AttributeMap & attrs) {
    const auto lhs = ::common::vectorize(inputs.at(0).type().cast<DenseTensorType>().dims());
    const auto rhs = name == MatmulMmt4dOp::name() ?
        ::common::vectorize(inputs.at(1).type().cast<DenseTensorType>().dims()) :
        ReadInt64Array(attrs, "logical_weight_shape");
    // Older hand-built packed IR stores the logical N only on the result.
    // Its symbolic interface preserves N and derives M from the current lhs.
    if (rhs.empty() &&
        (name == MatmulMmt4dConstantOp::name() || name == MatmulMmt4dConstantWithBinaryOp::name())) return {};
    SPINE_EXPECT(lhs.size() >= 2 && rhs.size() >= 2, "Algorithm MatMul requires matrix operands");
    const bool trans_a = attrs.count("transA") && attrs.at("transA").dyn_cast<pir::BoolAttribute>().data();
    const bool trans_b = attrs.count("transB") && attrs.at("transB").dyn_cast<pir::BoolAttribute>().data();
    const auto out_dims = phi::MatMulOutputDims(lhs, rhs, trans_a, trans_b);
    if (name == MatmulMmt4dConstantWithBinaryOp::name()) {
        SPINE_EXPECT(inputs.size() == 14 && inputs[9] &&
                     inputs[9].type().cast<DenseTensorType>().dims() == ::common::make_ddim(out_dims),
                     "MatMul Add redispatch requires equal residual/output shapes; recompile a broadcasting graph");
    }
    return AlgorithmResult(inputs[0], out_dims);
}

Types IdentityMeta(const std::string &, Inputs inputs, pir::AttributeMap &) {
    return {inputs.at(0).type()};
}

Types PermuteExpandMeta(const std::string &, Inputs inputs, pir::AttributeMap & attrs) {
    const auto input = ::common::vectorize(inputs.at(0).type().cast<DenseTensorType>().dims());
    SPINE_EXPECT(input.size() == 4, "Expanded permutation requires a rank-four input");
    auto shape = MoveAxis(input, Int(attrs, "from"), Int(attrs, "to"));
    auto pads = ReadInt64Array(attrs, "paddings");
    const auto logical = ReadInt64Array(attrs, "logical_paddings");
    const bool bound = shape[1] >= 0 && shape[2] >= 0;
    if (!logical.empty() && bound) {
        const auto kernels = ReadInt64Array(attrs, "logical_kernel_size");
        const auto strides = ReadInt64Array(attrs, "strides");
        const auto expanded = Int(attrs, "expanded_kernel_width");
        SPINE_EXPECT(logical.size() == 4 && kernels.size() == 2 && strides.size() == 2 && expanded >= kernels[1],
                     "Expanded permutation logical window contract is invalid");
        const auto geometry = ::cinn::common::ResolvePoolNdGeometry(
            {shape[1], shape[2]}, kernels, strides, logical, {}, false, String(attrs, "padding_algorithm", "NOTSET"));
        pads = geometry.paddings;
        const auto width = geometry.output[1];
        SPINE_EXPECT(width > 0, "Expanded permutation has an empty convolution window");
        // Preserve any unused stride tail while covering the last expanded tap.
        int64_t covered;
        if (__builtin_mul_overflow(width - 1, strides[1], &covered) ||
            __builtin_add_overflow(covered, expanded, &covered)) SPINE_THROW_OVERFLOW("Expanded window overflow");
        pads[3] = std::max(pads[3], covered - shape[2] - pads[1]);
        attrs["paddings"] = MakeInt64Array(pads);
    }
    const auto align = Int(attrs, "channel_align");
    SPINE_EXPECT(pads.size() == 4 && align > 0, "Expanded permutation requires padding and positive alignment");
    for (size_t i = 1; i <= 2; ++i) {
        if (shape[i] < 0) continue;
        if (!logical.empty() && !bound) { shape[i] = -1; continue; }
        if (__builtin_add_overflow(shape[i], pads[i - 1], &shape[i]) ||
            __builtin_add_overflow(shape[i], pads[i + 1], &shape[i])) SPINE_THROW_OVERFLOW("Expanded padding overflow");
    }
    if (shape[3] >= 0 && __builtin_mul_overflow(shape[3] / align + (shape[3] % align != 0), align, &shape[3]))
        SPINE_THROW_OVERFLOW("Expanded channel alignment overflow");
    return AlgorithmResult(inputs[0], shape);
}

bool InferConvAlgorithmShape(::pir::Operation * op, ::pir::InferSymbolicShapeContext * context) {
    auto shape = GetSymShape(context, op->operand_source(0));
    const auto kernel = ReadInt64Array(*op, "kernel_size");
    if (shape.size() != kernel.size() + 2) return false;
    const auto format = ReadStrAttr(*op, "data_format");
    const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
    const auto stride = ReadInt64Array(*op, "strides");
    const auto dilation = ReadInt64Array(*op, "dilations");
    const auto pads = ReadInt64Array(*op, "paddings");
    const auto attr = op->attribute<::pir::StrAttribute>("padding_algorithm");
    const auto padding = attr ? attr.AsString() : "NOTSET";
    shape[last ? shape.size() - 1 : 1] = SymC(ReadInt64Attr(*op, "output_channels"));
    for (size_t i = 0; i < kernel.size(); ++i) {
        const size_t axis = last ? i + 1 : i + 2;
        if (padding == "SAME" || padding == "SAME_UPPER" || padding == "SAME_LOWER") {
            shape[axis] = SymCeilDiv(shape[axis], stride[i]);
        } else {
            const int64_t pad = padding == "VALID" ? 0 : pads[i] + pads[i + kernel.size()];
            shape[axis] = (shape[axis] + SymC(pad - dilation[i] * (kernel[i] - 1) - 1)) / SymC(stride[i]) + SymC(1);
        }
    }
    SetSymShape(context, op->result(0), shape);
    return true;
}

}  // namespace

// Each algorithm advertises its own PIR interface. Family implementations
// share geometry without teaching the shape pass a second operation catalog.
#define DEFINE_ALGORITHM_META(Op, Family)                                                     \
    std::vector<pir::Type> Op::InferMeta(const std::vector<pir::Value> & inputs, pir::AttributeMap * attrs) { \
        return Family(name(), inputs, *attrs);                                                 \
    }

DEFINE_ALGORITHM_META(Conv1dIm2colMmt4dOp, ConvMeta)
DEFINE_ALGORITHM_META(Conv2dIm2colMmt4dOp, ConvMeta)
DEFINE_ALGORITHM_META(Conv2dIm2colMmt4dWithBinaryOp, ConvMeta)
DEFINE_ALGORITHM_META(Conv3dIm2colMmt4dOp, ConvMeta)
DEFINE_ALGORITHM_META(Conv2dExpandIm2colMmt4dOp, ConvMeta)
DEFINE_ALGORITHM_META(Conv1dDirectOp, ConvMeta)
DEFINE_ALGORITHM_META(Conv2dDirectOp, ConvMeta)
DEFINE_ALGORITHM_META(Conv2dDwOp, ConvMeta)
DEFINE_ALGORITHM_META(Conv2dGdwOp, ConvMeta)
DEFINE_ALGORITHM_META(Conv2dTransposeMmt4dOp, ConvTransposeMeta)
DEFINE_ALGORITHM_META(Conv2dTransposeSubpixelMmt4dOp, ConvTransposeMeta)
DEFINE_ALGORITHM_META(Conv1dTransposeSubpixelMmt4dOp, ConvTransposeMeta)
DEFINE_ALGORITHM_META(Conv1dTransposeMmt4dOp, ConvTransposeMeta)
DEFINE_ALGORITHM_META(Conv3dTransposeMmt4dOp, ConvTransposeMeta)
DEFINE_ALGORITHM_META(Pool2DAvgOp, PoolMeta)
DEFINE_ALGORITHM_META(Pool2DMaxOp, PoolMeta)
DEFINE_ALGORITHM_META(Pool1DAvgOp, PoolMeta)
DEFINE_ALGORITHM_META(Pool1DMaxOp, PoolMeta)
DEFINE_ALGORITHM_META(Pool3DAvgOp, PoolMeta)
DEFINE_ALGORITHM_META(Pool3DMaxOp, PoolMeta)
DEFINE_ALGORITHM_META(PoolNdGlobalAvgOp, PoolMeta)
DEFINE_ALGORITHM_META(PoolNdGlobalMaxOp, PoolMeta)
DEFINE_ALGORITHM_META(MatmulMmt4dConstantOp, MatmulMeta)
DEFINE_ALGORITHM_META(MatmulMmt4dConstantWithBinaryOp, MatmulMeta)
DEFINE_ALGORITHM_META(MatmulMmt4dOp, MatmulMeta)
DEFINE_ALGORITHM_META(CopyOp, IdentityMeta)
DEFINE_ALGORITHM_META(SEModuleOp, IdentityMeta)
DEFINE_ALGORITHM_META(PermuteExpandSingleAxisOp, PermuteExpandMeta)
#undef DEFINE_ALGORITHM_META

// ---- ParallelDispatchOp ----------------------------------------------------

void ParallelDispatchOp::Build(pir::Builder &           builder,   // NOLINT
                               pir::OperationArgument & argument,  // NOLINT
                               uint32_t                 num_threads) {
    argument.AddRegion(nullptr);
    argument.AddAttribute("num_threads", ::pir::Int32Attribute::get(::pir::IrContext::Instance(),
                                                                    static_cast<int32_t>(num_threads)));
    argument.AddAttribute("parallel_tile_sizes", MakeInt64Array({}));
}

void ParallelDispatchOp::Build(pir::Builder &                builder,   // NOLINT
                               pir::OperationArgument &      argument,  // NOLINT
                               uint32_t                      num_threads,
                               const std::vector<int64_t> &  parallel_tile_sizes,
                               const std::vector<pir::Type> & output_types) {
    argument.AddRegion(nullptr);
    argument.output_types = output_types;
    argument.AddAttribute("num_threads", ::pir::Int32Attribute::get(::pir::IrContext::Instance(),
                                                                    static_cast<int32_t>(num_threads)));
    argument.AddAttribute("parallel_tile_sizes", MakeInt64Array(parallel_tile_sizes));
}

pir::Block * ParallelDispatchOp::body() {
    ::pir::Region & region = (*this)->region(0);
    if (region.empty()) {
        region.emplace_back();
    }
    return &region.front();
}

pir::Block * ParallelDispatchOp::body() const {
    ::pir::Region & region = (*this)->region(0);
    PADDLE_ENFORCE_EQ(region.empty(), false,
                      ::common::errors::InvalidArgument("pd_op.parallel_dispatch region must not be empty"));
    return &region.front();
}

uint32_t ParallelDispatchOp::num_threads() const {
    return static_cast<uint32_t>((*this)->attribute<::pir::Int32Attribute>("num_threads").data());
}

std::vector<int64_t> ParallelDispatchOp::parallel_tile_sizes() const {
    return ReadInt64Array(*operation(), "parallel_tile_sizes");
}

bool ParallelDispatchOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    // Seed the `iter` block arg (static rank-1 int64 scalar) so the extract/
    // insert ops inside the region can resolve their `iter` operand, then recurse
    // into the region body — the top-level block walk (InferSymExprForBlock on the
    // module block) does not descend into nested region blocks on its own.
    auto * body = this->body();
    for (auto arg : body->args()) {
        if (!infer_context->HasShapeOrDataForValue(arg)) {
            infer_context->SetSymbolForValueByStaticShape(arg);
        }
    }
    ::pir::InferSymExprForBlock(*body, infer_context);

    // Mirror each yielded value's shape onto the op result (full output shape),
    // matching the cinn_op.group / fusion_op region-op convention.
    const auto & yield = body->back();
    for (uint32_t i = 0; i < num_results(); ++i) {
        const auto & shape = infer_context->GetShapeOrDataForValue(yield.operand_source(i));
        infer_context->SetShapeOrDataForValue(result(i), shape);
    }
    return true;
}

// ---- ExtractTensorOp -------------------------------------------------------

void ExtractTensorOp::Build(pir::Builder &           builder,   // NOLINT
                            pir::OperationArgument & argument,  // NOLINT
                            pir::Value               source,
                            pir::Value               iter,
                            const std::vector<int64_t> & sizes,
                            const std::vector<int64_t> & origin) {
    argument.AddInput(source);
    argument.AddInput(iter);

    const auto source_type = source.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(source_type), true,
                      ::common::errors::InvalidArgument("pd_op.extract_tensor source must be a dense tensor"));
    PADDLE_ENFORCE_EQ(sizes.size(), source_type.dims().size(),
                      ::common::errors::InvalidArgument("pd_op.extract_tensor sizes rank mismatch"));
    PADDLE_ENFORCE_EQ(origin.size(), source_type.dims().size(),
                      ::common::errors::InvalidArgument("pd_op.extract_tensor origin rank mismatch"));

    argument.AddOutput(source_type);

    argument.AddAttribute("sizes", MakeInt64Array(sizes));
    argument.AddAttribute("origin", MakeInt64Array(origin));
}

std::vector<int64_t> ExtractTensorOp::sizes() const { return ReadInt64Array(*operation(), "sizes"); }
std::vector<int64_t> ExtractTensorOp::origin() const { return ReadInt64Array(*operation(), "origin"); }

bool ExtractTensorOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    // The marker carries read demand; its value still denotes the full source.
    if (!infer_context->HasShapeOrDataForValue(operand_source(0)))
        infer_context->SetSymbolForValueByStaticShape(operand_source(0));
    infer_context->SetShapeOrDataForValue(result(0), infer_context->GetShapeOrDataForValue(operand_source(0)));
    return true;
}

// ---- InsertTensorOp --------------------------------------------------------

void InsertTensorOp::Build(pir::Builder &           builder,   // NOLINT
                           pir::OperationArgument & argument,  // NOLINT
                           pir::Value               dest,
                           pir::Value               iter,
                           pir::Value               value,
                           const std::vector<int64_t> & sizes,
                           const std::vector<int64_t> & origin) {
    argument.AddInput(dest);
    argument.AddInput(iter);
    argument.AddInput(value);
    argument.AddAttribute("sizes", MakeInt64Array(sizes));
    argument.AddAttribute("origin", MakeInt64Array(origin));
}

std::vector<int64_t> InsertTensorOp::sizes() const { return ReadInt64Array(*operation(), "sizes"); }
std::vector<int64_t> InsertTensorOp::origin() const { return ReadInt64Array(*operation(), "origin"); }

bool InsertTensorOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    // A pure side-effecting subview store with no result: there is no output
    // shape to derive, but implementing the interface keeps it from falling into
    // the shape-optimization "no InferSymbolicShapeInterface" warning path.
    return true;
}

// ---- ModuleInitOp ----------------------------------------------------------

void ModuleInitOp::Build(pir::Builder &           builder,   // NOLINT
                         pir::OperationArgument & argument) {  // NOLINT
    argument.AddRegion(nullptr);
}

void ModuleInitOp::Build(pir::Builder &                builder,   // NOLINT
                         pir::OperationArgument &      argument,  // NOLINT
                         const std::vector<pir::Type> & output_types) {
    argument.AddRegion(nullptr);
    argument.output_types = output_types;
}

pir::Block * ModuleInitOp::body() {
    ::pir::Region & region = (*this)->region(0);
    if (region.empty()) {
        region.emplace_back();
    }
    return &region.front();
}

pir::Block * ModuleInitOp::body() const {
    ::pir::Region & region = (*this)->region(0);
    PADDLE_ENFORCE_EQ(region.empty(), false,
                      ::common::errors::InvalidArgument("pd_op.module_init region must not be empty"));
    return &region.front();
}

bool ModuleInitOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    // Recurse into the init body so the hoisted pack-op results get their own
    // symbolic shape (the top-level block walk does not descend into nested
    // regions on its own), then mirror each yielded value's shape onto the op
    // result — matching the GroupOp / ParallelDispatchOp region-op convention.
    ::pir::InferSymExprForBlock(*body(), infer_context);
    const auto & yield = body()->back();
    for (uint32_t i = 0; i < num_results(); ++i) {
        const auto & shape = infer_context->GetShapeOrDataForValue(yield.operand_source(i));
        infer_context->SetShapeOrDataForValue(result(i), shape);
    }
    return true;
}

void ColScaleOp::Build(pir::Builder & builder, pir::OperationArgument & argument,
                       pir::Value in_scale, pir::Value weight_scale, pir::Value out_scale, int64_t channels) {
    PADDLE_ENFORCE_GT(channels, 0, ::common::errors::InvalidArgument("col_scale channels must be positive"));
    const auto type_of = [](pir::Value value) {
        const auto type = value ? value.type().dyn_cast<DenseTensorType>() : DenseTensorType{};
        PADDLE_ENFORCE_EQ(type && type.dtype().isa<pir::Float32Type>(), true,
                          ::common::errors::InvalidArgument("col_scale requires f32 dense scales"));
        return type;
    };
    const auto scalar = [](const DenseTensorType & type) {
        for (int64_t i = 0; i < type.dims().size(); ++i) {
            if (type.dims()[i] != 1) { return false; }
        }
        return true;
    };
    const auto in_type = type_of(in_scale), weight_type = type_of(weight_scale), out_type = type_of(out_scale);
    PADDLE_ENFORCE_EQ(scalar(in_type) && scalar(out_type), true,
                      ::common::errors::InvalidArgument("col_scale input/output scales must be scalar"));
    PADDLE_ENFORCE_EQ(scalar(weight_type) ||
                          (weight_type.dims().size() == 1 && weight_type.dims()[0] == channels), true,
                      ::common::errors::InvalidArgument("col_scale weight scale must be scalar or [channels]"));
    argument.AddInput(in_scale);
    argument.AddInput(weight_scale);
    argument.AddInput(out_scale);
    argument.AddOutput(DenseTensorType::get(builder.ir_context(), in_type.dtype(), ::common::make_ddim({ channels })));
    argument.AddAttribute("channels", pir::Int64Attribute::get(builder.ir_context(), channels));
}

int64_t ColScaleOp::channels() const {
    return operation()->attribute("channels").dyn_cast<pir::Int64Attribute>().data();
}

bool ColScaleOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    SetSymShape(infer_context, result(0), { symbol::DimExpr(channels()) });
    return true;
}

void ColSumColScaleHpOp::Build(pir::Builder & builder, pir::OperationArgument & argument,
                               pir::Value weight, pir::Value bias, pir::Value in_scale,
                               pir::Value weight_scale, pir::Value out_scale,
                               pir::Value in_zp, pir::Value out_zp, int64_t channels,
                               const std::string & weight_format) {
    PADDLE_ENFORCE_GT(channels, 0, ::common::errors::InvalidArgument("HP channels must be positive"));
    const auto packed = weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(packed && packed.dtype().isa<pir::Int8Type>(), true,
                      ::common::errors::InvalidArgument("HP preparation requires packed i8 weights"));
    const int rank = weight_format == "nc_kc_nb_kb" ? 4 : 6;
    PADDLE_ENFORCE_EQ(weight_format == "nc_kc_nb_kb" || weight_format == "nc_kc_kh_kw_nb_kb", true,
                      ::common::errors::InvalidArgument("unsupported HP packed weight format"));
    const bool grouped = packed.dims().size() == static_cast<size_t>(rank + 1);
    PADDLE_ENFORCE_EQ(grouped || packed.dims().size() == static_cast<size_t>(rank), true,
                      ::common::errors::InvalidArgument("HP packed weight rank mismatch"));
    for (int64_t i = 0; i < packed.dims().size(); ++i) {
        PADDLE_ENFORCE_GT(packed.dims()[i], 0, ::common::errors::InvalidArgument("HP weight dimensions must be positive"));
    }
    const int64_t groups = grouped ? packed.dims()[0] : 1;
    const int64_t nc = packed.dims()[grouped ? 1 : 0];
    const int64_t nb = packed.dims()[packed.dims().size() - 2];
    PADDLE_ENFORCE_EQ(channels % groups == 0 && (channels / groups + nb - 1) / nb == nc, true,
                      ::common::errors::InvalidArgument("HP logical channels must match packed group blocks"));
    const auto check = [&](pir::Value value, bool integer, bool scalar, bool broadcast) {
        const auto type = value ? value.type().dyn_cast<DenseTensorType>() : DenseTensorType{};
        PADDLE_ENFORCE_EQ(type && (integer ? type.dtype().isa<pir::Int8Type>() : type.dtype().isa<pir::Float32Type>()), true,
                          ::common::errors::InvalidArgument("HP encoding/bias dtype mismatch"));
        int64_t count = 1;
        for (int64_t i = 0; i < type.dims().size(); ++i) {
            PADDLE_ENFORCE_GT(type.dims()[i], 0, ::common::errors::InvalidArgument("HP parameters must be nonempty"));
            count *= type.dims()[i];
        }
        PADDLE_ENFORCE_EQ(scalar ? count == 1 :
            ((broadcast && count == 1) || (type.dims().size() == 1 && count == channels)), true,
            ::common::errors::InvalidArgument("HP parameters must be scalar encodings or logical channel vectors"));
    };
    check(bias, false, false, false);
    check(in_scale, false, true, false);
    check(weight_scale, false, false, true);
    check(out_scale, false, true, false);
    check(in_zp, true, true, false);
    check(out_zp, true, true, false);
    for (auto value : { weight, bias, in_scale, weight_scale, out_scale, in_zp, out_zp }) { argument.AddInput(value); }
    const auto output = DenseTensorType::get(builder.ir_context(), pir::Float16Type::get(builder.ir_context()),
                                             ::common::make_ddim({ channels }));
    argument.AddOutput(output);
    argument.AddOutput(output);
    argument.AddAttribute("channels", pir::Int64Attribute::get(builder.ir_context(), channels));
    argument.AddAttribute("weight_format", pir::StrAttribute::get(builder.ir_context(), weight_format));
}

int64_t ColSumColScaleHpOp::channels() const {
    return operation()->attribute("channels").dyn_cast<pir::Int64Attribute>().data();
}

std::string ColSumColScaleHpOp::weight_format() const {
    return ReadStrAttr(*operation(), "weight_format");
}

bool ColSumColScaleHpOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    for (uint32_t i = 0; i < 2; ++i) { SetSymShape(infer_context, result(i), { symbol::DimExpr(channels()) }); }
    return true;
}

void ColSumOp::Build(pir::Builder &           builder,
                     pir::OperationArgument & argument,
                     pir::Value               packed_weight,
                     pir::Value               feature_zp,
                     const std::string &      weight_format) {
    const auto type = packed_weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(type) && type.dtype().isa<pir::Int8Type>(), true,
                      ::common::errors::InvalidArgument("col_sum requires packed dense i8 weights"));
    int64_t rank = 4, nb_axis = -1;
    bool    gdw_packed = false;
    if (weight_format == "nc_kh_kw_nb" || weight_format == "nc_kc_kb_nb") {
        nb_axis = 3;
    } else if (weight_format == "nc_kh_kw_m_nb") {
        rank       = 5;
        gdw_packed = true;
    } else if (weight_format == "nc_kc_nb_kb") {
        nb_axis = 2;
    } else if (weight_format == "nc_kc_kw_nb_kb") {
        rank    = 5;
        nb_axis = 3;
    } else if (weight_format == "nc_kc_kh_kw_nb_kb") {
        rank    = 6;
        nb_axis = 4;
    } else {
        PADDLE_THROW(::common::errors::InvalidArgument("unsupported col_sum weight_format"));
    }
    // Contiguous outer prefixes (group and optionally tap) are independent
    // block domains. Flatten them without changing the reduction domain.
    const int64_t extra = static_cast<int64_t>(type.dims().size()) - rank;
    PADDLE_ENFORCE_EQ(extra >= 0 && (gdw_packed ? extra == 0 : (weight_format == "nc_kc_nb_kb" || extra <= 1)), true,
                      ::common::errors::InvalidArgument("col_sum weight rank does not match weight_format"));
    if (!gdw_packed) {
        nb_axis += extra;
    }
    rank += extra;
    for (int64_t axis = 0; axis < rank; ++axis) {
        PADDLE_ENFORCE_GT(type.dims()[axis], 0,
                          ::common::errors::InvalidArgument("col_sum requires static positive packed dimensions"));
    }
    int64_t blocks = 1;
    for (int64_t axis = 0; axis <= extra; ++axis) {
        blocks = ::common::conv_transpose::CheckedProduct({blocks, type.dims()[axis]}, "correction blocks");
    }
    const int64_t col_width = gdw_packed
        ? ::common::conv_transpose::CheckedProduct({ type.dims()[3], type.dims()[4] }, "gdw correction cols")
        : type.dims()[nb_axis];
    const auto zp_type = feature_zp ? feature_zp.type().dyn_cast<DenseTensorType>() : DenseTensorType{};
    PADDLE_ENFORCE_EQ(static_cast<bool>(zp_type) && zp_type.dtype().isa<pir::Int8Type>(), true,
                      ::common::errors::InvalidArgument("col_sum feature zero-point must be dense i8"));
    for (int64_t axis = 0; axis < zp_type.dims().size(); ++axis) {
        PADDLE_ENFORCE_EQ(zp_type.dims()[axis], 1,
                          ::common::errors::InvalidArgument("col_sum feature zero-point must have one element"));
    }
    argument.AddInput(packed_weight);
    argument.AddInput(feature_zp);
    argument.AddOutput(DenseTensorType::get(pir::IrContext::Instance(), pir::Int32Type::get(pir::IrContext::Instance()),
                                            ::common::make_ddim({ blocks, col_width })));
    argument.AddAttribute("weight_format", pir::StrAttribute::get(pir::IrContext::Instance(), weight_format));
}

std::string ColSumOp::weight_format() const {
    return ReadStrAttr(*operation(), "weight_format");
}

bool ColSumOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto type = result(0).type().dyn_cast<DenseTensorType>();
    SetSymShape(infer_context, result(0), { symbol::DimExpr(type.dims()[0]), symbol::DimExpr(type.dims()[1]) });
    return true;
}

// ---- Conv2dIm2colMmt4dOp ---------------------------------------------------

static void BuildConvIm2colMmt4d(pir::Builder &               builder,   // NOLINT
                                pir::OperationArgument &     argument,  // NOLINT
                                pir::Value                   input,
                                pir::Value                   packed_weight,
                                pir::Value                   bias,
                                pir::Value                   min,
                                pir::Value                   max,
                                pir::Value                   pad,
                                const std::vector<int64_t> & output_shape,
                                int64_t                      mb,
                                int64_t                      nb,
                                int64_t                      kb,
                                int64_t                      epilogue,
                                const std::string &          data_format,
                                const std::vector<int64_t> & strides,
                                const std::vector<int64_t> & paddings,
                                const std::vector<int64_t> & dilations,
                                const std::vector<int64_t> & kernel_size,
                                int64_t                      group,
                                bool                         perm_inner,
                                pir::Value                   scale,
                                pir::Value                   col_sum,
                                pir::Value                   out_zp,
                                const std::string &          precision, size_t spatial_rank,
                                pir::Type                    output_dtype) {
    PADDLE_ENFORCE_EQ(output_shape.size(), spatial_rank + 2, ::common::errors::InvalidArgument("algorithm Conv rank mismatch"));
    PADDLE_ENFORCE_EQ(strides.size() == spatial_rank && dilations.size() == spatial_rank && kernel_size.size() == spatial_rank && paddings.size() == 2 * spatial_rank, true, ::common::errors::InvalidArgument("algorithm Conv geometry rank mismatch"));

    const int64_t output_channels = ResolveConvOutputChannels(output_shape, data_format);
    argument.AddInput(input);
    argument.AddInput(packed_weight);
    argument.AddInput(bias);
    // Bias and clip slots may be null. The pad slot holds an aligned fill row
    // or the per-tensor zero point for Default INT8 Conv with DEQUANT.
    argument.AddInput(min);
    argument.AddInput(max);
    argument.AddInput(pad);
    AddAlgorithmQuantization(argument, input, scale, col_sum, out_zp, precision, epilogue, bias);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_im2col_mmt4d input must be a dense tensor"));
    if (!output_dtype) output_dtype = input_type.dtype();
    const bool dequant = (epilogue & (SpineEpilogue::kDequant | SpineEpilogue::kHpDequant)) != 0;
    PADDLE_ENFORCE_EQ(dequant ? (precision == "int8" &&
                              (output_dtype.isa<pir::Float16Type>() || output_dtype.isa<pir::Float32Type>())) :
                              output_dtype == input_type.dtype(), true,
                      ::common::errors::InvalidArgument("MMT4D Conv output dtype must agree with its epilogue"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), output_dtype,
                                            ::common::make_ddim(output_shape), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("mb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), mb));
    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("epilogue", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), epilogue));
    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
    argument.AddAttribute("strides", MakeInt64Array(strides));
    argument.AddAttribute("paddings", MakeInt64Array(paddings));
    argument.AddAttribute("dilations", MakeInt64Array(dilations));
    argument.AddAttribute("kernel_size", MakeInt64Array(kernel_size));
    argument.AddAttribute("group", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), group));
    argument.AddAttribute("perm_inner",
                          ::pir::BoolAttribute::get(::pir::IrContext::Instance(), perm_inner));
    argument.AddAttribute("output_channels",
                          ::pir::Int64Attribute::get(::pir::IrContext::Instance(), output_channels));
}

void Conv1dIm2colMmt4dOp::Build(pir::Builder &               builder,   // NOLINT
                                pir::OperationArgument &     argument,  // NOLINT
                                pir::Value                   input,
                                pir::Value                   packed_weight,
                                pir::Value                   bias,
                                pir::Value                   min,
                                pir::Value                   max,
                                pir::Value                   pad,
                                const std::vector<int64_t> & output_shape,
                                int64_t                      mb,
                                int64_t                      nb,
                                int64_t                      kb,
                                int64_t                      epilogue,
                                const std::string &          data_format,
                                const std::vector<int64_t> & strides,
                                const std::vector<int64_t> & paddings,
                                const std::vector<int64_t> & dilations,
                                const std::vector<int64_t> & kernel_size,
                                int64_t                      group,
                                bool                         perm_inner,
                                pir::Value                   scale,
                                pir::Value                   col_sum,
                                pir::Value                   out_zp,
                                const std::string &          precision,
                                pir::Type                    output_dtype) {
    BuildConvIm2colMmt4d(builder, argument, input, packed_weight, bias, min, max, pad, output_shape, mb, nb, kb, epilogue, data_format, strides, paddings, dilations, kernel_size, group, perm_inner, scale, col_sum, out_zp, precision, 1, output_dtype);
}

void Conv2dIm2colMmt4dOp::Build(pir::Builder &               builder,   // NOLINT
                                pir::OperationArgument &     argument,  // NOLINT
                                pir::Value                   input,
                                pir::Value                   packed_weight,
                                pir::Value                   bias,
                                pir::Value                   min,
                                pir::Value                   max,
                                pir::Value                   pad,
                                const std::vector<int64_t> & output_shape,
                                int64_t                      mb,
                                int64_t                      nb,
                                int64_t                      kb,
                                int64_t                      epilogue,
                                const std::string &          data_format,
                                const std::vector<int64_t> & strides,
                                const std::vector<int64_t> & paddings,
                                const std::vector<int64_t> & dilations,
                                const std::vector<int64_t> & kernel_size,
                                int64_t                      group,
                                bool                         perm_inner,
                                pir::Value                   scale,
                                pir::Value                   col_sum,
                                pir::Value                   out_zp,
                                const std::string &          precision,
                                pir::Type                    output_dtype) {
    BuildConvIm2colMmt4d(builder, argument, input, packed_weight, bias, min, max, pad, output_shape, mb, nb, kb, epilogue, data_format, strides, paddings, dilations, kernel_size, group, perm_inner, scale, col_sum, out_zp, precision, 2, output_dtype);
}

void Conv3dIm2colMmt4dOp::Build(pir::Builder &               builder,   // NOLINT
                                pir::OperationArgument &     argument,  // NOLINT
                                pir::Value                   input,
                                pir::Value                   packed_weight,
                                pir::Value                   bias,
                                pir::Value                   min,
                                pir::Value                   max,
                                pir::Value                   pad,
                                const std::vector<int64_t> & output_shape,
                                int64_t                      mb,
                                int64_t                      nb,
                                int64_t                      kb,
                                int64_t                      epilogue,
                                const std::string &          data_format,
                                const std::vector<int64_t> & strides,
                                const std::vector<int64_t> & paddings,
                                const std::vector<int64_t> & dilations,
                                const std::vector<int64_t> & kernel_size,
                                int64_t                      group,
                                bool                         perm_inner,
                                pir::Value                   scale,
                                pir::Value                   col_sum,
                                pir::Value                   out_zp,
                                const std::string &          precision,
                                pir::Type                    output_dtype) {
    BuildConvIm2colMmt4d(builder, argument, input, packed_weight, bias, min, max, pad, output_shape, mb, nb, kb, epilogue, data_format, strides, paddings, dilations, kernel_size, group, perm_inner, scale, col_sum, out_zp, precision, 3, output_dtype);
}


std::string Conv2dIm2colMmt4dOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}

int64_t Conv2dIm2colMmt4dOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv2dIm2colMmt4dOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dIm2colMmt4dOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t Conv2dIm2colMmt4dOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
std::string Conv2dIm2colMmt4dOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv2dIm2colMmt4dOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv2dIm2colMmt4dOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv2dIm2colMmt4dOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv2dIm2colMmt4dOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv2dIm2colMmt4dOp::group() const { return ReadInt64Attr(*operation(), "group"); }
bool    Conv2dIm2colMmt4dOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv2dIm2colMmt4dOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool Conv2dIm2colMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvAlgorithmShape(operation(), infer_context);
}

namespace {

// Both fused ops retain the producer's nine operands. Only an encoded
// INT8 result needs the extra residual and output scale/zero-point pairs.
template <typename Op>
void BuildMmt4dAdd(pir::OperationArgument &        argument,
                   const std::vector<pir::Value> & operands,
                   const pir::AttributeMap &       attributes,
                   pir::Type                       result_type) {
    PADDLE_ENFORCE_EQ(operands.size(), Op::kOperandCount,
                      ::common::errors::InvalidArgument("MMT4D Add requires fourteen operands"));
    PADDLE_ENFORCE_EQ(String(attributes, "binary_type", "") == "add", true,
                      ::common::errors::InvalidArgument("MMT4D Add binary_type must be add"));
    const auto output = result_type.dyn_cast<DenseTensorType>();
    const auto dtype  = output ? output.dtype() : pir::Type{};
    const bool real   = output && (dtype.isa<pir::Float16Type>() || dtype.isa<pir::Float32Type>());
    PADDLE_ENFORCE_EQ(output && (real || dtype.isa<pir::Int8Type>()), true,
                      ::common::errors::InvalidArgument("MMT4D Add requires INT8/FP16/FP32 output"));
    PADDLE_ENFORCE_EQ(operands[Op::kResidual] && operands[Op::kResidual].type() == result_type, true,
                      ::common::errors::InvalidArgument("MMT4D Add residual must have the output type and shape"));
    const auto precision = String(attributes, "precision", "float");
    const auto epilogue  = Int(attributes, "epilogue");
    const bool dequant   = (epilogue & (SpineEpilogue::kDequant | SpineEpilogue::kHpDequant)) != 0;
    PADDLE_ENFORCE_EQ(precision == (dequant || !real ? "int8" : "float") && (!dequant || real), true,
                      ::common::errors::InvalidArgument("MMT4D Add output must agree with precision and epilogue"));
    for (uint32_t slot = 0; slot < 2; ++slot) {
        const DenseTensorType type = operands[slot] ? operands[slot].type().dyn_cast<DenseTensorType>() : DenseTensorType{};
        PADDLE_ENFORCE_EQ(type && (dequant ? type.dtype().isa<pir::Int8Type>() : type.dtype() == dtype), true,
                          ::common::errors::InvalidArgument("MMT4D Add activation/weight dtype mismatch"));
    }
    for (auto slot : { Op::kResidualScale, Op::kResidualZero, Op::kOutputScale, Op::kOutputZero }) {
        PADDLE_ENFORCE_EQ(static_cast<bool>(operands[slot]), !real,
                          ::common::errors::InvalidArgument("only INT8 output requires residual and output encodings"));
    }
    for (size_t i = 0; i < 6; ++i) {
        argument.AddInput(operands[i]);
    }
    AddAlgorithmQuantization(argument, operands[0], operands[6], operands[7], operands[8], precision, epilogue,
                             operands[2]);
    for (size_t i = Op::kResidual; i < operands.size(); ++i) {
        argument.AddInput(operands[i]);
    }
    for (const auto & attribute : attributes) {
        if (attribute.first != "precision") argument.AddAttribute(attribute.first, attribute.second);
    }
    argument.AddOutput(result_type);
}

}  // namespace

void Conv2dIm2colMmt4dWithBinaryOp::Build(pir::Builder &                  builder,
                                          pir::OperationArgument &        argument,
                                          const std::vector<pir::Value> & operands,
                                          const pir::AttributeMap &       attributes,
                                          pir::Type                       result_type) {
    const auto output = result_type.dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(output && output.dims().size() == 4, true,
                      ::common::errors::InvalidArgument("Conv Add output rank must be == 4"));
    BuildMmt4dAdd<Conv2dIm2colMmt4dWithBinaryOp>(argument, operands, attributes, result_type);
    (void) builder;
}

int64_t Conv2dIm2colMmt4dWithBinaryOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv2dIm2colMmt4dWithBinaryOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dIm2colMmt4dWithBinaryOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t Conv2dIm2colMmt4dWithBinaryOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
std::string Conv2dIm2colMmt4dWithBinaryOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv2dIm2colMmt4dWithBinaryOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv2dIm2colMmt4dWithBinaryOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv2dIm2colMmt4dWithBinaryOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv2dIm2colMmt4dWithBinaryOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv2dIm2colMmt4dWithBinaryOp::group() const { return ReadInt64Attr(*operation(), "group"); }
bool    Conv2dIm2colMmt4dWithBinaryOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv2dIm2colMmt4dWithBinaryOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }
std::string Conv2dIm2colMmt4dWithBinaryOp::precision() const { return ReadStrAttr(*operation(), "precision"); }
std::string Conv2dIm2colMmt4dWithBinaryOp::binary_type() const { return ReadStrAttr(*operation(), "binary_type"); }

bool Conv2dIm2colMmt4dWithBinaryOp::InferSymbolicShape(pir::InferSymbolicShapeContext * context) {
    return InferConvAlgorithmShape(operation(), context);
}

std::string Conv1dIm2colMmt4dOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}

int64_t Conv1dIm2colMmt4dOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv1dIm2colMmt4dOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv1dIm2colMmt4dOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t Conv1dIm2colMmt4dOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
std::string Conv1dIm2colMmt4dOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv1dIm2colMmt4dOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv1dIm2colMmt4dOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv1dIm2colMmt4dOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv1dIm2colMmt4dOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv1dIm2colMmt4dOp::group() const { return ReadInt64Attr(*operation(), "group"); }
bool    Conv1dIm2colMmt4dOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv1dIm2colMmt4dOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool Conv1dIm2colMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvAlgorithmShape(operation(), infer_context);
}

std::string Conv3dIm2colMmt4dOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}

int64_t Conv3dIm2colMmt4dOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv3dIm2colMmt4dOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv3dIm2colMmt4dOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t Conv3dIm2colMmt4dOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
std::string Conv3dIm2colMmt4dOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv3dIm2colMmt4dOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv3dIm2colMmt4dOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv3dIm2colMmt4dOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv3dIm2colMmt4dOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv3dIm2colMmt4dOp::group() const { return ReadInt64Attr(*operation(), "group"); }
bool    Conv3dIm2colMmt4dOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv3dIm2colMmt4dOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool Conv3dIm2colMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvAlgorithmShape(operation(), infer_context);
}

void BuildConvTransposeMmt4d(
    pir::Builder & builder, pir::OperationArgument & argument, pir::Value input,
    pir::Value packed_weight, pir::Value bias, pir::Value min, pir::Value max,
    const std::vector<int64_t> & output_shape, int64_t mb, int64_t nb, int64_t kb,
    bool perm_inner, const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
    const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size, int64_t group,
    const std::string & matrix_kernel, bool pack_pad_row, pir::Value scale, pir::Value correction,
    pir::Value input_zp, pir::Value output_zp, pir::Type output_dtype) {
    auto * ctx = ::pir::IrContext::Instance();
    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(input_type && (input_type.dtype().isa<pir::Float16Type>() ||
                                      input_type.dtype().isa<pir::Float32Type>() || input_type.dtype().isa<pir::Int8Type>()), true,
                      ::common::errors::InvalidArgument("ConvTranspose requires f16/f32/i8 dense input"));
    PADDLE_ENFORCE_EQ(kernel_size.size() >= 1 && kernel_size.size() <= 3 &&
                      output_shape.size() == kernel_size.size() + 2 && input_type.dims().size() == output_shape.size() &&
                      strides.size() == kernel_size.size() && dilations.size() == kernel_size.size() && paddings.size() == 2 * kernel_size.size(),
                      true, ::common::errors::InvalidArgument("ConvTranspose requires static channel-last 1D/2D/3D geometry"));
    PADDLE_ENFORCE_EQ(group > 0 && input_type.dims()[input_type.dims().size() - 1] % group == 0 &&
                      output_shape.back() % group == 0, true,
                      ::common::errors::InvalidArgument("ConvTranspose group geometry is invalid"));
    const bool integer = input_type.dtype().isa<pir::Int8Type>();
    if (!output_dtype) output_dtype = input_type.dtype();
    const bool real_output = output_dtype.isa<pir::Float16Type>() || output_dtype.isa<pir::Float32Type>();
    PADDLE_ENFORCE_EQ(output_dtype == input_type.dtype() || (integer && real_output), true,
                      ::common::errors::InvalidArgument("ConvTranspose output must match the input dtype or dequantize to f16/f32"));
    if (bias) {
        const auto type = bias.type().dyn_cast<DenseTensorType>();
        PADDLE_ENFORCE_EQ(type && type.dtype().isa<pir::Float32Type>() && type.dims().size() == 1 &&
                          type.dims()[0] == output_shape.back(), true,
                          ::common::errors::InvalidArgument("ConvTranspose bias must be f32[OC]"));
    }
    const auto weight_type = packed_weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(weight_type && weight_type.dtype() == input_type.dtype() && weight_type.dims().size() == 6,
        true, ::common::errors::InvalidArgument("ConvTranspose requires a six-axis packed weight with the input dtype"));
    if (integer) {
        PADDLE_ENFORCE_EQ(scale && correction && input_zp && bool(output_zp) == !real_output && !min && !max, true,
            ::common::errors::InvalidArgument("INT8 ConvTranspose requires scale, correction, input zp and an output zp only for i8 results"));
        const auto st = scale.type().dyn_cast<DenseTensorType>();
        const auto ct = correction.type().dyn_cast<DenseTensorType>();
        PADDLE_ENFORCE_EQ(st && st.dtype().isa<pir::Float32Type>() && st.dims().size() == 1 &&
            st.dims()[0] == output_shape.back() / group && ct && ct.dtype().isa<pir::Int32Type>() &&
            ct.dims().size() == 2, true,
            ::common::errors::InvalidArgument("INT8 ConvTranspose scale/correction shape mismatch"));
        for (auto zp : {input_zp, output_zp}) {
            if (!zp) continue;
            const auto zt = zp.type().dyn_cast<DenseTensorType>();
            PADDLE_ENFORCE_EQ(zt && zt.dtype().isa<pir::Int8Type>() && ::common::product(zt.dims()) == 1, true,
                ::common::errors::InvalidArgument("INT8 ConvTranspose zero-points must be scalar i8"));
        }
    } else {
        PADDLE_ENFORCE_EQ(!scale && !correction && !input_zp && !output_zp, true,
            ::common::errors::InvalidArgument("Floating ConvTranspose cannot consume quantization operands"));
    }
    for (auto value : {input, packed_weight, bias, min, max, scale, correction, input_zp, output_zp}) {
        argument.AddInput(value);
    }
    argument.AddOutput(DenseTensorType::get(ctx, output_dtype, ::common::make_ddim(output_shape),
                                            input_type.data_layout(), input_type.lod(), input_type.offset()));
    for (const auto & item : std::vector<std::pair<const char *, int64_t>>{
             {"mb", mb}, {"nb", nb}, {"kb", kb}, {"group", group}, {"output_channels", output_shape.back()}}) {
        argument.AddAttribute(item.first, pir::Int64Attribute::get(ctx, item.second));
    }
    argument.AddAttribute("matrix_kernel", pir::StrAttribute::get(ctx, matrix_kernel));
    argument.AddAttribute("pack_pad_row", pir::BoolAttribute::get(ctx, pack_pad_row));
    argument.AddAttribute("perm_inner", pir::BoolAttribute::get(ctx, perm_inner));
    argument.AddAttribute("data_format", pir::StrAttribute::get(ctx, kernel_size.size() == 1 ? "NWC" : kernel_size.size() == 3 ? "NDHWC" : "NHWC"));
    argument.AddAttribute("strides", MakeInt64Array(strides));
    argument.AddAttribute("paddings", MakeInt64Array(paddings));
    argument.AddAttribute("dilations", MakeInt64Array(dilations));
    argument.AddAttribute("kernel_size", MakeInt64Array(kernel_size));
}
void Conv2dTransposeMmt4dOp::Build(
    pir::Builder & builder, pir::OperationArgument & argument, pir::Value input,
    pir::Value packed_weight, pir::Value bias, pir::Value min, pir::Value max,
    const std::vector<int64_t> & output_shape, int64_t mb, int64_t nb, int64_t kb,
    bool perm_inner, const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
    const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size, int64_t group,
    const std::string & matrix_kernel, bool pack_pad_row, pir::Value scale, pir::Value correction,
    pir::Value input_zp, pir::Value output_zp, pir::Type output_dtype) {
    PADDLE_ENFORCE_EQ(kernel_size.size(), 2U, ::common::errors::InvalidArgument("ConvTranspose semantic rank mismatch"));
    BuildConvTransposeMmt4d(builder, argument, input, packed_weight, bias, min, max, output_shape,
        mb, nb, kb, perm_inner, strides, paddings, dilations, kernel_size, group,
        matrix_kernel, pack_pad_row, scale, correction, input_zp, output_zp, output_dtype);
}

bool Conv2dTransposeMmt4dOp::quantized() const {
    return operand_source(0).type().cast<DenseTensorType>().dtype().isa<pir::Int8Type>();
}
std::string Conv2dTransposeMmt4dOp::matrix_kernel() const { return ReadStrAttr(*operation(), "matrix_kernel"); }
bool Conv2dTransposeMmt4dOp::pack_pad_row() const { return ReadBoolAttr(*operation(), "pack_pad_row"); }
int64_t Conv2dTransposeMmt4dOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv2dTransposeMmt4dOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dTransposeMmt4dOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool Conv2dTransposeMmt4dOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
std::string Conv2dTransposeMmt4dOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv2dTransposeMmt4dOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv2dTransposeMmt4dOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv2dTransposeMmt4dOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv2dTransposeMmt4dOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv2dTransposeMmt4dOp::group() const { return ReadInt64Attr(*operation(), "group"); }
int64_t Conv2dTransposeMmt4dOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool InferConvTransposeAlgorithmShape(pir::Operation * op, pir::InferSymbolicShapeContext * infer_context) {
    const auto x = GetSymShape(infer_context, op->operand_source(0));
    if (x.size() < 3 || x.size() > 5) {
        return false;
    }
    const size_t spatial = x.size() - 2;
    const auto   strides = ReadInt64Array(*op, "strides");
    const auto   pads = ReadInt64Array(*op, "paddings");
    const auto   dilations = ReadInt64Array(*op, "dilations");
    const auto   kernels = ReadInt64Array(*op, "kernel_size");
    const auto   output_padding = op->HasAttribute("output_padding") ? ReadInt64Array(*op, "output_padding")
                                                                     : std::vector<int64_t>(spatial, 0);
    const auto   output_size = op->HasAttribute("output_size") ? ReadInt64Array(*op, "output_size")
                                                               : std::vector<int64_t>{};
    const std::string algorithm = op->HasAttribute("padding_algorithm") ? ReadStrAttr(*op, "padding_algorithm")
                                                                        : std::string("NOTSET");
    const auto        output_channels = ReadInt64Attr(*op, "output_channels");
    if (strides.size() != spatial || dilations.size() != spatial || kernels.size() != spatial ||
        pads.size() != 2 * spatial || output_padding.size() != spatial ||
        (!output_size.empty() && output_size.size() != spatial)) {
        return false;
    }
    std::vector<symbol::DimExpr> out(x.size());
    out.front() = x.front();
    out.back()  = symbol::DimExpr{ output_channels };
    const bool same = algorithm == "SAME_UPPER" || algorithm == "SAME_LOWER";
    for (size_t axis = 0; axis < spatial; ++axis) {
        if (!output_size.empty()) {
            out[axis + 1] = symbol::DimExpr{ output_size[axis] };
        } else if (same) {
            out[axis + 1] = x[axis + 1] * symbol::DimExpr{ strides[axis] };
        } else {
            const int64_t head = algorithm == "VALID" ? 0 : pads[axis];
            const int64_t tail = algorithm == "VALID" ? 0 : pads[axis + spatial];
            const int64_t delta = (kernels[axis] - 1) * dilations[axis] + 1 + output_padding[axis] - head - tail;
            out[axis + 1] = (x[axis + 1] - symbol::DimExpr{ 1 }) * symbol::DimExpr{ strides[axis] } +
                            symbol::DimExpr{ delta };
        }
    }
    SetSymShape(infer_context, op->result(0), out);
    return true;
}

bool Conv2dTransposeMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvTransposeAlgorithmShape(operation(), infer_context);
}

void BuildConvTransposeMmt4dPackWeight(pir::Builder & builder, pir::OperationArgument & argument,
                                           pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group) {
    const auto type = weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(type && type.dims().size() >= 3 && type.dims().size() <= 5 &&
                      (type.dtype().isa<pir::Float16Type>() || type.dtype().isa<pir::Float32Type>() || type.dtype().isa<pir::Int8Type>()), true,
                      ::common::errors::InvalidArgument("ConvTranspose weight must be f16/f32/i8 IOHW"));
    const auto dims = ::common::vectorize<int64_t>(type.dims());
    PADDLE_ENFORCE_EQ(nb > 0 && kb > 0 && group > 0 && dims[0] > 0 && dims[0] % group == 0 &&
                      dims[1] > 0 && std::all_of(dims.begin() + 2, dims.end(), [](int64_t dim) { return dim > 0; }), true,
                      ::common::errors::InvalidArgument("ConvTranspose pack has invalid group or dimensions"));
    using ::common::conv_transpose::CheckedProduct;
    int64_t taps = 1;
    for (size_t axis = 2; axis < dims.size(); ++axis) taps = CheckedProduct({taps, dims[axis]}, "weight taps");
    const std::vector<int64_t> shape{
        group, taps,
        ::common::conv_transpose::CeilDiv(dims[1], nb),
        ::common::conv_transpose::CeilDiv(dims[0] / group, kb), perm_inner ? kb : nb, perm_inner ? nb : kb };
    CheckedProduct({shape[0], shape[1], shape[2], shape[3], shape[4], shape[5],
                    type.dtype().isa<pir::Int8Type>() ? 1 : type.dtype().isa<pir::Float16Type>() ? 2 : 4}, "packed weight bytes");
    CheckedProduct({group, dims[1]}, "output channels");
    auto * ctx = ::pir::IrContext::Instance();
    argument.AddInput(weight);
    argument.AddOutput(DenseTensorType::get(ctx, type.dtype(), ::common::make_ddim(shape), type.data_layout(),
                                            type.lod(), type.offset()));
    argument.AddAttribute("nb", pir::Int64Attribute::get(ctx, nb));
    argument.AddAttribute("kb", pir::Int64Attribute::get(ctx, kb));
    argument.AddAttribute("group", pir::Int64Attribute::get(ctx, group));
    argument.AddAttribute("perm_inner", pir::BoolAttribute::get(ctx, perm_inner));
}

void Conv2dTransposeMmt4dPackWeightOp::Build(pir::Builder & builder, pir::OperationArgument & argument,
                                           pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group) {
    PADDLE_ENFORCE_EQ(weight.type().cast<DenseTensorType>().dims().size(), 4,
        ::common::errors::InvalidArgument("ConvTranspose weight semantic rank mismatch"));
    BuildConvTransposeMmt4dPackWeight(builder, argument, weight, nb, kb, perm_inner, group);
}

int64_t Conv2dTransposeMmt4dPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dTransposeMmt4dPackWeightOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool Conv2dTransposeMmt4dPackWeightOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv2dTransposeMmt4dPackWeightOp::group() const { return ReadInt64Attr(*operation(), "group"); }
bool Conv2dTransposeMmt4dPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    // The builder requires static IOHW and checked every packed dimension.
    // Reuse that result instead of rebuilding potentially overflowing roundups.
    const auto type = result(0).type().dyn_cast<DenseTensorType>();
    std::vector<symbol::DimExpr> shape;
    for (const auto dim : ::common::vectorize<int64_t>(type.dims())) { shape.emplace_back(dim); }
    SetSymShape(infer_context, result(0), shape);
    return true;
}

namespace {
void BuildConvTransposeSubpixelMmt4d(
    size_t spatial, pir::OperationArgument & argument, pir::Value input,
    pir::Value packed_weight, pir::Value bias, pir::Value min, pir::Value max,
    const std::vector<int64_t> & output_shape, int64_t mb, int64_t nb, int64_t kb,
    bool perm_inner, const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
    const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size, int64_t group,
    const std::string & matrix_kernel, bool pack_pad_row) {
    auto * ctx = ::pir::IrContext::Instance();
    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(input_type && (input_type.dtype().isa<pir::Float16Type>() ||
                                      input_type.dtype().isa<pir::Float32Type>()), true,
                      ::common::errors::InvalidArgument("ConvTransposeSubpixel requires f16/f32 dense input"));
    int64_t stride_prod = 1;
    bool    geom_ok     = (spatial == 1U || spatial == 2U) && kernel_size.size() == spatial &&
                   output_shape.size() == spatial + 2 && static_cast<size_t>(input_type.dims().size()) == spatial + 2 &&
                   strides.size() == spatial && dilations == std::vector<int64_t>(spatial, 1) &&
                   paddings.size() == 2 * spatial;
    if (geom_ok) {
        for (size_t a = 0; a < spatial; ++a) {
            geom_ok &= strides[a] >= 1 && kernel_size[a] >= strides[a];
            stride_prod *= strides[a];
        }
        geom_ok &= stride_prod > 1;
    }
    PADDLE_ENFORCE_EQ(geom_ok, true,
                      ::common::errors::InvalidArgument("ConvTransposeSubpixel requires 1D/2D upsampling geometry"));
    PADDLE_ENFORCE_EQ(group > 0 && input_type.dims()[spatial + 1] % group == 0 && output_shape.back() % group == 0,
                      true, ::common::errors::InvalidArgument("ConvTransposeSubpixel group geometry is invalid"));
    if (bias) {
        const auto type = bias.type().dyn_cast<DenseTensorType>();
        PADDLE_ENFORCE_EQ(type && type.dtype().isa<pir::Float32Type>() && type.dims().size() == 1 &&
                          type.dims()[0] == output_shape.back(), true,
                          ::common::errors::InvalidArgument("ConvTransposeSubpixel bias must be f32[OC]"));
    }
    const auto weight_type = packed_weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(weight_type && weight_type.dtype() == input_type.dtype() && weight_type.dims().size() == 5,
                      true, ::common::errors::InvalidArgument("ConvTransposeSubpixel requires five-axis packed weight"));
    for (auto value : {input, packed_weight, bias, min, max}) {
        argument.AddInput(value);
    }
    argument.AddOutput(DenseTensorType::get(ctx, input_type.dtype(), ::common::make_ddim(output_shape),
                                            input_type.data_layout(), input_type.lod(), input_type.offset()));
    for (const auto & item : std::vector<std::pair<const char *, int64_t>>{
             {"mb", mb}, {"nb", nb}, {"kb", kb}, {"group", group}, {"output_channels", output_shape.back()}}) {
        argument.AddAttribute(item.first, pir::Int64Attribute::get(ctx, item.second));
    }
    argument.AddAttribute("matrix_kernel", pir::StrAttribute::get(ctx, matrix_kernel));
    argument.AddAttribute("pack_pad_row", pir::BoolAttribute::get(ctx, pack_pad_row));
    argument.AddAttribute("perm_inner", pir::BoolAttribute::get(ctx, perm_inner));
    argument.AddAttribute("data_format", pir::StrAttribute::get(ctx, spatial == 1U ? "NWC" : "NHWC"));
    argument.AddAttribute("strides", MakeInt64Array(strides));
    argument.AddAttribute("paddings", MakeInt64Array(paddings));
    argument.AddAttribute("dilations", MakeInt64Array(dilations));
    argument.AddAttribute("kernel_size", MakeInt64Array(kernel_size));
}

void BuildConvTransposeSubpixelPackWeight(size_t spatial, pir::OperationArgument & argument,
                                          pir::Value weight, int64_t nb, int64_t kb, bool perm_inner,
                                          int64_t group, const std::vector<int64_t> & strides) {
    const auto type = weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(type && static_cast<size_t>(type.dims().size()) == spatial + 2 &&
                      (type.dtype().isa<pir::Float16Type>() || type.dtype().isa<pir::Float32Type>()), true,
                      ::common::errors::InvalidArgument("ConvTransposeSubpixel weight must be f16/f32 IOW/IOHW"));
    const auto dims = ::common::vectorize<int64_t>(type.dims());
    using ::common::conv_transpose::CeilDiv;
    using ::common::conv_transpose::CheckedProduct;
    int64_t stride_prod = 1;
    int64_t k_sub_spatial = 1;
    bool    geom_ok = nb > 0 && kb > 0 && group > 0 && dims[0] > 0 && dims[0] % group == 0 && dims[1] > 0 &&
                   strides.size() == spatial;
    if (geom_ok) {
        for (size_t a = 0; a < spatial; ++a) {
            geom_ok &= dims[2 + a] > 0 && strides[a] >= 1 && dims[2 + a] >= strides[a];
            if (geom_ok) {
                stride_prod   = CheckedProduct({stride_prod, strides[a]}, "subpixel stride product");
                k_sub_spatial = CheckedProduct({k_sub_spatial, CeilDiv(dims[2 + a], strides[a])}, "subpixel sub-kernel");
            }
        }
        geom_ok &= stride_prod > 1;
    }
    PADDLE_ENFORCE_EQ(geom_ok, true,
                      ::common::errors::InvalidArgument("ConvTransposeSubpixel pack has invalid geometry"));
    const int64_t n_sub = CheckedProduct({stride_prod, dims[1]}, "subpixel output channels");
    const int64_t k_sub = CheckedProduct({k_sub_spatial, dims[0] / group}, "subpixel reduction");
    const std::vector<int64_t> shape{
        group, CeilDiv(n_sub, nb), CeilDiv(k_sub, kb), perm_inner ? kb : nb, perm_inner ? nb : kb };
    CheckedProduct({shape[0], shape[1], shape[2], shape[3], shape[4],
                    type.dtype().isa<pir::Float16Type>() ? 2 : 4}, "subpixel packed weight bytes");
    CheckedProduct({group, dims[1]}, "output channels");
    auto * ctx = ::pir::IrContext::Instance();
    argument.AddInput(weight);
    argument.AddOutput(DenseTensorType::get(ctx, type.dtype(), ::common::make_ddim(shape), type.data_layout(),
                                            type.lod(), type.offset()));
    argument.AddAttribute("nb", pir::Int64Attribute::get(ctx, nb));
    argument.AddAttribute("kb", pir::Int64Attribute::get(ctx, kb));
    argument.AddAttribute("group", pir::Int64Attribute::get(ctx, group));
    argument.AddAttribute("perm_inner", pir::BoolAttribute::get(ctx, perm_inner));
    argument.AddAttribute("strides", MakeInt64Array(strides));
}
}  // namespace

void Conv1dTransposeSubpixelMmt4dOp::Build(
    pir::Builder &, pir::OperationArgument & argument, pir::Value input,
    pir::Value packed_weight, pir::Value bias, pir::Value min, pir::Value max,
    const std::vector<int64_t> & output_shape, int64_t mb, int64_t nb, int64_t kb,
    bool perm_inner, const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
    const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size, int64_t group,
    const std::string & matrix_kernel, bool pack_pad_row) {
    BuildConvTransposeSubpixelMmt4d(1U, argument, input, packed_weight, bias, min, max, output_shape,
                                    mb, nb, kb, perm_inner, strides, paddings, dilations, kernel_size,
                                    group, matrix_kernel, pack_pad_row);
}

bool Conv1dTransposeSubpixelMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvTransposeAlgorithmShape(operation(), infer_context);
}

void Conv1dTransposeSubpixelPackWeightOp::Build(pir::Builder &, pir::OperationArgument & argument,
                                                pir::Value weight, int64_t nb, int64_t kb, bool perm_inner,
                                                int64_t group, const std::vector<int64_t> & strides) {
    BuildConvTransposeSubpixelPackWeight(1U, argument, weight, nb, kb, perm_inner, group, strides);
}

bool Conv1dTransposeSubpixelPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto type = result(0).type().dyn_cast<DenseTensorType>();
    std::vector<symbol::DimExpr> shape;
    for (const auto dim : ::common::vectorize<int64_t>(type.dims())) { shape.emplace_back(dim); }
    SetSymShape(infer_context, result(0), shape);
    return true;
}

void Conv2dTransposeSubpixelMmt4dOp::Build(
    pir::Builder &, pir::OperationArgument & argument, pir::Value input,
    pir::Value packed_weight, pir::Value bias, pir::Value min, pir::Value max,
    const std::vector<int64_t> & output_shape, int64_t mb, int64_t nb, int64_t kb,
    bool perm_inner, const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
    const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size, int64_t group,
    const std::string & matrix_kernel, bool pack_pad_row) {
    BuildConvTransposeSubpixelMmt4d(2U, argument, input, packed_weight, bias, min, max, output_shape,
                                    mb, nb, kb, perm_inner, strides, paddings, dilations, kernel_size,
                                    group, matrix_kernel, pack_pad_row);
}

bool Conv2dTransposeSubpixelMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvTransposeAlgorithmShape(operation(), infer_context);
}

void Conv2dTransposeSubpixelPackWeightOp::Build(pir::Builder &, pir::OperationArgument & argument,
                                                pir::Value weight, int64_t nb, int64_t kb, bool perm_inner,
                                                int64_t group, const std::vector<int64_t> & strides) {
    BuildConvTransposeSubpixelPackWeight(2U, argument, weight, nb, kb, perm_inner, group, strides);
}

bool Conv2dTransposeSubpixelPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto type = result(0).type().dyn_cast<DenseTensorType>();
    std::vector<symbol::DimExpr> shape;
    for (const auto dim : ::common::vectorize<int64_t>(type.dims())) { shape.emplace_back(dim); }
    SetSymShape(infer_context, result(0), shape);
    return true;
}
void Conv1dTransposeMmt4dOp::Build(
    pir::Builder & builder, pir::OperationArgument & argument, pir::Value input,
    pir::Value packed_weight, pir::Value bias, pir::Value min, pir::Value max,
    const std::vector<int64_t> & output_shape, int64_t mb, int64_t nb, int64_t kb,
    bool perm_inner, const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
    const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size, int64_t group,
    const std::string & matrix_kernel, bool pack_pad_row, pir::Value scale, pir::Value correction,
    pir::Value input_zp, pir::Value output_zp, pir::Type output_dtype) {
    PADDLE_ENFORCE_EQ(kernel_size.size(), 1U, ::common::errors::InvalidArgument("ConvTranspose semantic rank mismatch"));
    BuildConvTransposeMmt4d(builder, argument, input, packed_weight, bias, min, max, output_shape,
        mb, nb, kb, perm_inner, strides, paddings, dilations, kernel_size, group,
        matrix_kernel, pack_pad_row, scale, correction, input_zp, output_zp, output_dtype);
}

bool Conv1dTransposeMmt4dOp::quantized() const {
    return operand_source(0).type().cast<DenseTensorType>().dtype().isa<pir::Int8Type>();
}
std::string Conv1dTransposeMmt4dOp::matrix_kernel() const { return ReadStrAttr(*operation(), "matrix_kernel"); }
bool Conv1dTransposeMmt4dOp::pack_pad_row() const { return ReadBoolAttr(*operation(), "pack_pad_row"); }
int64_t Conv1dTransposeMmt4dOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv1dTransposeMmt4dOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv1dTransposeMmt4dOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool Conv1dTransposeMmt4dOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
std::string Conv1dTransposeMmt4dOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv1dTransposeMmt4dOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv1dTransposeMmt4dOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv1dTransposeMmt4dOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv1dTransposeMmt4dOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv1dTransposeMmt4dOp::group() const { return ReadInt64Attr(*operation(), "group"); }
int64_t Conv1dTransposeMmt4dOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool Conv1dTransposeMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvTransposeAlgorithmShape(operation(), infer_context);
}

void Conv1dTransposeMmt4dPackWeightOp::Build(pir::Builder & builder, pir::OperationArgument & argument,
                                           pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group) {
    PADDLE_ENFORCE_EQ(weight.type().cast<DenseTensorType>().dims().size(), 3,
        ::common::errors::InvalidArgument("ConvTranspose weight semantic rank mismatch"));
    BuildConvTransposeMmt4dPackWeight(builder, argument, weight, nb, kb, perm_inner, group);
}

int64_t Conv1dTransposeMmt4dPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv1dTransposeMmt4dPackWeightOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool Conv1dTransposeMmt4dPackWeightOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv1dTransposeMmt4dPackWeightOp::group() const { return ReadInt64Attr(*operation(), "group"); }
bool Conv1dTransposeMmt4dPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    // The builder requires static IOHW and checked every packed dimension.
    // Reuse that result instead of rebuilding potentially overflowing roundups.
    const auto type = result(0).type().dyn_cast<DenseTensorType>();
    std::vector<symbol::DimExpr> shape;
    for (const auto dim : ::common::vectorize<int64_t>(type.dims())) { shape.emplace_back(dim); }
    SetSymShape(infer_context, result(0), shape);
    return true;
}
void Conv3dTransposeMmt4dOp::Build(
    pir::Builder & builder, pir::OperationArgument & argument, pir::Value input,
    pir::Value packed_weight, pir::Value bias, pir::Value min, pir::Value max,
    const std::vector<int64_t> & output_shape, int64_t mb, int64_t nb, int64_t kb,
    bool perm_inner, const std::vector<int64_t> & strides, const std::vector<int64_t> & paddings,
    const std::vector<int64_t> & dilations, const std::vector<int64_t> & kernel_size, int64_t group,
    const std::string & matrix_kernel, bool pack_pad_row, pir::Value scale, pir::Value correction,
    pir::Value input_zp, pir::Value output_zp, pir::Type output_dtype) {
    PADDLE_ENFORCE_EQ(kernel_size.size(), 3U, ::common::errors::InvalidArgument("ConvTranspose semantic rank mismatch"));
    BuildConvTransposeMmt4d(builder, argument, input, packed_weight, bias, min, max, output_shape,
        mb, nb, kb, perm_inner, strides, paddings, dilations, kernel_size, group,
        matrix_kernel, pack_pad_row, scale, correction, input_zp, output_zp, output_dtype);
}

bool Conv3dTransposeMmt4dOp::quantized() const {
    return operand_source(0).type().cast<DenseTensorType>().dtype().isa<pir::Int8Type>();
}
std::string Conv3dTransposeMmt4dOp::matrix_kernel() const { return ReadStrAttr(*operation(), "matrix_kernel"); }
bool Conv3dTransposeMmt4dOp::pack_pad_row() const { return ReadBoolAttr(*operation(), "pack_pad_row"); }
int64_t Conv3dTransposeMmt4dOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv3dTransposeMmt4dOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv3dTransposeMmt4dOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool Conv3dTransposeMmt4dOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
std::string Conv3dTransposeMmt4dOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv3dTransposeMmt4dOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv3dTransposeMmt4dOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv3dTransposeMmt4dOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv3dTransposeMmt4dOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv3dTransposeMmt4dOp::group() const { return ReadInt64Attr(*operation(), "group"); }
int64_t Conv3dTransposeMmt4dOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool Conv3dTransposeMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvTransposeAlgorithmShape(operation(), infer_context);
}

void Conv3dTransposeMmt4dPackWeightOp::Build(pir::Builder & builder, pir::OperationArgument & argument,
                                           pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group) {
    PADDLE_ENFORCE_EQ(weight.type().cast<DenseTensorType>().dims().size(), 5,
        ::common::errors::InvalidArgument("ConvTranspose weight semantic rank mismatch"));
    BuildConvTransposeMmt4dPackWeight(builder, argument, weight, nb, kb, perm_inner, group);
}

int64_t Conv3dTransposeMmt4dPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv3dTransposeMmt4dPackWeightOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool Conv3dTransposeMmt4dPackWeightOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv3dTransposeMmt4dPackWeightOp::group() const { return ReadInt64Attr(*operation(), "group"); }
bool Conv3dTransposeMmt4dPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    // The builder requires static IOHW and checked every packed dimension.
    // Reuse that result instead of rebuilding potentially overflowing roundups.
    const auto type = result(0).type().dyn_cast<DenseTensorType>();
    std::vector<symbol::DimExpr> shape;
    for (const auto dim : ::common::vectorize<int64_t>(type.dims())) { shape.emplace_back(dim); }
    SetSymShape(infer_context, result(0), shape);
    return true;
}

// ---- Conv2dExpandIm2colMmt4dOp ----------------------------------------------

void Conv2dExpandIm2colMmt4dOp::Build(pir::Builder &               builder,   // NOLINT
                                      pir::OperationArgument &     argument,  // NOLINT
                                      pir::Value                   input,
                                      pir::Value                   packed_weight,
                                      pir::Value                   bias,
                                      pir::Value                   min,
                                      pir::Value                   max,
                                      pir::Value                   pad,
                                      const std::vector<int64_t> & output_shape,
                                      int64_t                      mb,
                                      int64_t                      nb,
                                      int64_t                      kb,
                                      int64_t                      epilogue,
                                      const std::string &          data_format,
                                      const std::vector<int64_t> & strides,
                                      const std::vector<int64_t> & paddings,
                                      const std::vector<int64_t> & dilations,
                                      const std::vector<int64_t> & kernel_size,
                                      pir::Value                   scale,
                                      pir::Value                   col_sum,
                                      pir::Value                   out_zp,
                                      const std::string &          precision) {
    const int64_t output_channels = ResolveConvOutputChannels(output_shape, data_format);
    PADDLE_ENFORCE_EQ(data_format == "NHWC", true,
                      ::common::errors::InvalidArgument("the expanded im2col algorithm is NHWC only"));
    // The producer owns every padded lane, so a non-zero pad here means the
    // caller expects the schedule to do something it cannot express.
    PADDLE_ENFORCE_EQ(paddings.size() == 4 && std::all_of(paddings.begin(), paddings.end(),
                                                          [](int64_t p) { return p == 0; }),
                      true,
                      ::common::errors::InvalidArgument(
                          "pd_op.conv2d_expand_im2col_mmt4d must carry zero paddings; the padding belongs to "
                          "pd_op.permute_expand_single_axis"));
    argument.AddInput(input);
    argument.AddInput(packed_weight);
    argument.AddInput(bias);
    // Epilogue slots: bias / min / max always present, null when absent. The
    // pad slot is an explicit fill tensor covering channels and rounded K.
    argument.AddInput(min);
    argument.AddInput(max);
    argument.AddInput(pad);
    AddAlgorithmQuantization(argument, input, scale, col_sum, out_zp, precision, epilogue, bias);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument(
                          "pd_op.conv2d_expand_im2col_mmt4d input must be a dense tensor"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), input_type.dtype(),
                                            ::common::make_ddim(output_shape), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("mb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), mb));
    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("epilogue", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), epilogue));
    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
    argument.AddAttribute("strides", MakeInt64Array(strides));
    argument.AddAttribute("paddings", MakeInt64Array(paddings));
    argument.AddAttribute("dilations", MakeInt64Array(dilations));
    argument.AddAttribute("kernel_size", MakeInt64Array(kernel_size));
    argument.AddAttribute("output_channels",
                          ::pir::Int64Attribute::get(::pir::IrContext::Instance(), output_channels));
}

std::string Conv2dExpandIm2colMmt4dOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}

int64_t Conv2dExpandIm2colMmt4dOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv2dExpandIm2colMmt4dOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dExpandIm2colMmt4dOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t Conv2dExpandIm2colMmt4dOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
std::string Conv2dExpandIm2colMmt4dOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv2dExpandIm2colMmt4dOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv2dExpandIm2colMmt4dOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv2dExpandIm2colMmt4dOp::dilations() const {
    return ReadInt64Array(*operation(), "dilations");
}
std::vector<int64_t> Conv2dExpandIm2colMmt4dOp::kernel_size() const {
    return ReadInt64Array(*operation(), "kernel_size");
}
int64_t Conv2dExpandIm2colMmt4dOp::output_channels() const {
    return ReadInt64Attr(*operation(), "output_channels");
}

bool Conv2dExpandIm2colMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvAlgorithmShape(operation(), infer_context);
}

// ---- Conv1dDirectOp ---------------------------------------------------------

void Conv1dDirectOp::Build(pir::Builder &               builder,   // NOLINT
                           pir::OperationArgument &     argument,  // NOLINT
                           pir::Value                   input,
                           pir::Value                   packed_weight,
                           pir::Value                   bias,
                           pir::Value                   min,
                           pir::Value                   max,
                           pir::Value                   pad,
                           const std::vector<int64_t> & output_shape,
                           int64_t                      mb,
                           int64_t                      nb,
                           int64_t                      kb,
                           int64_t                      epilogue,
                           const std::string &          data_format,
                           const std::vector<int64_t> & strides,
                           const std::vector<int64_t> & paddings,
                           const std::vector<int64_t> & dilations,
                           const std::vector<int64_t> & kernel_size,
                           int64_t                      group,
                           pir::Value                   scale,
                           pir::Value                   col_sum,
                           pir::Value                   out_zp,
                           const std::string &          precision,
                           pir::Type                    output_dtype) {
    const int64_t output_channels = ResolveConvOutputChannels(output_shape, data_format);
    // The group is a problem partition: the tensor's channels divide evenly and
    // every group owns the SAME channel count (see the pack-weight op).
    PADDLE_ENFORCE_GT(group, 0, ::common::errors::InvalidArgument("conv1d group must be positive"));
    PADDLE_ENFORCE_EQ(output_channels % group, 0,
                      ::common::errors::InvalidArgument("conv1d output channels must divide by the group count"));
    argument.AddInput(input);
    argument.AddInput(packed_weight);
    argument.AddInput(bias);
    argument.AddInput(min);
    argument.AddInput(max);
    argument.AddInput(pad);
    AddAlgorithmQuantization(argument, input, scale, col_sum, out_zp, precision, epilogue, bias);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("pd_op.conv1d_direct input must be a dense tensor"));
    if (!output_dtype) output_dtype = input_type.dtype();
    const bool dequant = (epilogue & SpineEpilogue::kDequant) != 0;
    PADDLE_ENFORCE_EQ(dequant ? (precision == "int8" &&
                                 (output_dtype.isa<pir::Float16Type>() || output_dtype.isa<pir::Float32Type>())) :
                                output_dtype == input_type.dtype(),
                      true,
                      ::common::errors::InvalidArgument("Direct Conv output dtype must agree with its epilogue"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), output_dtype,
                                            ::common::make_ddim(output_shape), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("mb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), mb));
    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("epilogue", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), epilogue));
    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
    argument.AddAttribute("strides", MakeInt64Array(strides));
    argument.AddAttribute("paddings", MakeInt64Array(paddings));
    argument.AddAttribute("dilations", MakeInt64Array(dilations));
    argument.AddAttribute("kernel_size", MakeInt64Array(kernel_size));
    argument.AddAttribute("group", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), group));
    argument.AddAttribute("output_channels",
                          ::pir::Int64Attribute::get(::pir::IrContext::Instance(), output_channels));
}

std::string Conv1dDirectOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}

int64_t Conv1dDirectOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv1dDirectOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv1dDirectOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t Conv1dDirectOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
std::string Conv1dDirectOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv1dDirectOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv1dDirectOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv1dDirectOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv1dDirectOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv1dDirectOp::group() const { return ReadInt64Attr(*operation(), "group"); }
int64_t Conv1dDirectOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool Conv1dDirectOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvAlgorithmShape(operation(), infer_context);
}

// ---- Conv2dDirectOp ---------------------------------------------------------

void Conv2dDirectOp::Build(pir::Builder &               builder,   // NOLINT
                           pir::OperationArgument &     argument,  // NOLINT
                           pir::Value                   input,
                           pir::Value                   packed_weight,
                           pir::Value                   bias,
                           pir::Value                   min,
                           pir::Value                   max,
                           pir::Value                   pad,
                           const std::vector<int64_t> & output_shape,
                           int64_t                      mb,
                           int64_t                      nb,
                           int64_t                      kb,
                           int64_t                      epilogue,
                           const std::string &          data_format,
                           const std::vector<int64_t> & strides,
                           const std::vector<int64_t> & paddings,
                           const std::vector<int64_t> & dilations,
                           const std::vector<int64_t> & kernel_size,
                           int64_t                      group,
                           pir::Value                   scale,
                           pir::Value                   col_sum,
                           pir::Value                   out_zp,
                           const std::string &          precision,
                           pir::Type                    output_dtype) {
    const int64_t output_channels = ResolveConvOutputChannels(output_shape, data_format);
    // The group is a problem partition: the tensor's channels divide evenly and
    // every group owns the SAME channel count (see the pack-weight op).
    PADDLE_ENFORCE_GT(group, 0, ::common::errors::InvalidArgument("conv2d group must be positive"));
    PADDLE_ENFORCE_EQ(output_channels % group, 0,
                      ::common::errors::InvalidArgument("conv2d output channels must divide by the group count"));
    argument.AddInput(input);
    argument.AddInput(packed_weight);
    argument.AddInput(bias);
    argument.AddInput(min);
    argument.AddInput(max);
    argument.AddInput(pad);
    AddAlgorithmQuantization(argument, input, scale, col_sum, out_zp, precision, epilogue, bias);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_direct input must be a dense tensor"));
    if (!output_dtype) output_dtype = input_type.dtype();
    const bool dequant = (epilogue & SpineEpilogue::kDequant) != 0;
    PADDLE_ENFORCE_EQ(dequant ? (precision == "int8" &&
                                 (output_dtype.isa<pir::Float16Type>() || output_dtype.isa<pir::Float32Type>())) :
                                output_dtype == input_type.dtype(),
                      true,
                      ::common::errors::InvalidArgument("Direct Conv output dtype must agree with its epilogue"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), output_dtype,
                                            ::common::make_ddim(output_shape), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("mb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), mb));
    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("epilogue", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), epilogue));
    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
    argument.AddAttribute("strides", MakeInt64Array(strides));
    argument.AddAttribute("paddings", MakeInt64Array(paddings));
    argument.AddAttribute("dilations", MakeInt64Array(dilations));
    argument.AddAttribute("kernel_size", MakeInt64Array(kernel_size));
    argument.AddAttribute("group", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), group));
    argument.AddAttribute("output_channels",
                          ::pir::Int64Attribute::get(::pir::IrContext::Instance(), output_channels));
}

std::string Conv2dDirectOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}

int64_t Conv2dDirectOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv2dDirectOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dDirectOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t Conv2dDirectOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
std::string Conv2dDirectOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv2dDirectOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv2dDirectOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv2dDirectOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv2dDirectOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv2dDirectOp::group() const { return ReadInt64Attr(*operation(), "group"); }
int64_t Conv2dDirectOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool Conv2dDirectOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvAlgorithmShape(operation(), infer_context);
}

// ---- Conv2dDwOp ------------------------------------------------------------

void Conv2dDwOp::Build(pir::Builder &               builder,   // NOLINT
                       pir::OperationArgument &     argument,  // NOLINT
                       pir::Value                   input,
                       pir::Value                   weight,
                       pir::Value                   bias,
                       pir::Value                   min,
                       pir::Value                   max,
                       pir::Value                   pad,
                       const std::vector<int64_t> & output_shape,
                       int64_t                      mb,
                       int64_t                      nb,
                       const std::string &          data_format,
                       const std::vector<int64_t> & strides,
                       const std::vector<int64_t> & paddings,
                       const std::vector<int64_t> & dilations,
                       const std::vector<int64_t> & kernel_size,
                       int64_t                      epilogue,
                       pir::Value                   scale,
                       pir::Value                   col_sum,
                       pir::Value                   out_zp,
                       const std::string &          precision) {
    const int64_t output_channels = ResolveConvOutputChannels(output_shape, data_format);
    argument.AddInput(input);
    argument.AddInput(weight);
    argument.AddInput(bias);
    argument.AddInput(min);
    argument.AddInput(max);
    argument.AddInput(pad);
    AddAlgorithmQuantization(argument, input, scale, col_sum, out_zp, precision, epilogue, bias);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_dw input must be a dense tensor"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), input_type.dtype(),
                                            ::common::make_ddim(output_shape), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("mb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), mb));
    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
    argument.AddAttribute("strides", MakeInt64Array(strides));
    argument.AddAttribute("paddings", MakeInt64Array(paddings));
    argument.AddAttribute("dilations", MakeInt64Array(dilations));
    argument.AddAttribute("kernel_size", MakeInt64Array(kernel_size));
    argument.AddAttribute("epilogue", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), epilogue));
    argument.AddAttribute("output_channels",
                          ::pir::Int64Attribute::get(::pir::IrContext::Instance(), output_channels));
}

std::string Conv2dDwOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}

int64_t Conv2dDwOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv2dDwOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
std::string Conv2dDwOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv2dDwOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv2dDwOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv2dDwOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv2dDwOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv2dDwOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
int64_t Conv2dDwOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool Conv2dDwOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvAlgorithmShape(operation(), infer_context);
}

// ---- Conv2dDwPackWeightOp ---------------------------------------------------

void Conv2dDwPackWeightOp::Build(pir::Builder &           builder,   // NOLINT
                                 pir::OperationArgument & argument,  // NOLINT
                                 pir::Value               weight,
                                 int64_t                  nb) {
    argument.AddInput(weight);

    const auto weight_type = weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(weight_type), true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_dw_pack_weight must be a dense tensor"));
    const auto dims = ::common::vectorize<int64_t>(weight_type.dims());
    // The ONNX depthwise weight is rank-4 [ic, 1, kh, kw] (ic_per_group == 1);
    // accept that plus the already-squeezed rank-3 [ic, kh, kw] form.
    PADDLE_ENFORCE_EQ(dims.size() == 3U || (dims.size() == 4U && dims[1] == 1), true,
                      ::common::errors::InvalidArgument(
                          "depthwise conv weight must be [ic,kh,kw] or [ic,1,kh,kw]"));
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("nb must be positive"));

    // [ic, kh, kw] -> [nc, kh, kw, nb] (nc = ceil(ic/nb), tail block zero-padded).
    const int64_t ic = dims[0];
    const int64_t kh = dims.size() == 4U ? dims[2] : dims[1];
    const int64_t kw = dims.size() == 4U ? dims[3] : dims[2];
    const int64_t nc = CeilDiv(ic, nb);
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), weight_type.dtype(),
                                            ::common::make_ddim({ nc, kh, kw, nb }),
                                            weight_type.data_layout(), weight_type.lod(), weight_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
}

int64_t Conv2dDwPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }

bool Conv2dDwPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto w = GetSymShape(infer_context, operand_source(0));  // [ic, kh, kw] / [ic, 1, kh, kw]
    if (w.size() == 3) {
        SetSymShape(infer_context, result(0), { SymCeilDiv(w[0], nb()), w[1], w[2], SymC(nb()) });  // [nc, kh, kw, nb]
        return true;
    }
    if (w.size() == 4) {
        SetSymShape(infer_context, result(0), { SymCeilDiv(w[0], nb()), w[2], w[3], SymC(nb()) });  // [nc, kh, kw, nb]
        return true;
    }
    return false;
}

// ---- Conv2dGdwOp -----------------------------------------------------------

void Conv2dGdwOp::Build(pir::Builder &               builder,   // NOLINT
                        pir::OperationArgument &     argument,  // NOLINT
                        pir::Value                   input,
                        pir::Value                   weight,
                        pir::Value                   bias,
                        pir::Value                   min,
                        pir::Value                   max,
                        pir::Value                   pad,
                        const std::vector<int64_t> & output_shape,
                        int64_t                      mb,
                        int64_t                      nb,
                        int64_t                      multiplier,
                        const std::string &          data_format,
                        const std::vector<int64_t> & strides,
                        const std::vector<int64_t> & paddings,
                        const std::vector<int64_t> & dilations,
                        const std::vector<int64_t> & kernel_size,
                        int64_t                      epilogue,
                        pir::Value                   scale,
                        pir::Value                   col_sum,
                        pir::Value                   out_zp,
                        const std::string &          precision) {
    PADDLE_ENFORCE_EQ(data_format, std::string("NHWC"),
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw requires NHWC data_format"));
    PADDLE_ENFORCE_EQ(multiplier == 2 || multiplier == 4, true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw multiplier must be 2 or 4"));
    PADDLE_ENFORCE_EQ(mb > 0 && nb > 0, true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw mb and nb must be positive"));
    PADDLE_ENFORCE_EQ(output_shape.size(), 4U,
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw output shape must have rank 4"));
    PADDLE_ENFORCE_EQ(strides.size() == 2U && dilations.size() == 2U && kernel_size.size() == 2U &&
                          paddings.size() == 4U,
                      true, ::common::errors::InvalidArgument("pd_op.conv2d_gdw geometry rank mismatch"));
    for (int i = 0; i < 2; ++i) {
        PADDLE_ENFORCE_EQ(strides[i] > 0 && dilations[i] > 0 && kernel_size[i] > 0, true,
                          ::common::errors::InvalidArgument("pd_op.conv2d_gdw strides/dilations/kernel must be positive"));
    }
    for (int i = 0; i < 4; ++i) {
        PADDLE_ENFORCE_GE(paddings[i], 0,
                          ::common::errors::InvalidArgument("pd_op.conv2d_gdw paddings must be non-negative"));
    }
    const int64_t output_channels = ResolveConvOutputChannels(output_shape, data_format);
    PADDLE_ENFORCE_EQ(output_channels % multiplier, 0,
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw output_channels must divide by multiplier"));
    const int64_t ic = output_channels / multiplier;
    const int64_t nc = CeilDiv(ic, nb);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type) && input_type.dims().size() == 4, true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw input must be a rank-4 dense tensor"));
    PADDLE_ENFORCE_EQ(input_type.dtype().isa<pir::Float32Type>() || input_type.dtype().isa<pir::Float16Type>() ||
                          input_type.dtype().isa<pir::Int8Type>(),
                      true, ::common::errors::InvalidArgument("pd_op.conv2d_gdw supports f32/f16/i8"));
    PADDLE_ENFORCE_EQ(precision == "int8", input_type.dtype().isa<pir::Int8Type>(),
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw precision must match input dtype"));
    PADDLE_ENFORCE_EQ(input_type.dims()[3] < 0 || input_type.dims()[3] == ic, true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw input channels must equal output_channels / multiplier"));

    const auto weight_type = weight ? weight.type().dyn_cast<DenseTensorType>() : DenseTensorType{};
    const std::vector<int64_t> expected_weight_dims{ nc, kernel_size[0], kernel_size[1], multiplier, nb };
    PADDLE_ENFORCE_EQ(static_cast<bool>(weight_type) && weight_type.dtype() == input_type.dtype() &&
                          ::common::vectorize<int64_t>(weight_type.dims()) == expected_weight_dims,
                      true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw packed_weight must be [nc,kh,kw,m,nb]"));

    if (bias) {
        const auto bias_type = bias.type().dyn_cast<DenseTensorType>();
        const std::vector<int64_t> expected_bias_dims{ output_channels };
        PADDLE_ENFORCE_EQ(static_cast<bool>(bias_type) && bias_type.dtype().isa<pir::Float32Type>() &&
                              ::common::vectorize<int64_t>(bias_type.dims()) == expected_bias_dims,
                          true, ::common::errors::InvalidArgument("pd_op.conv2d_gdw bias must be f32[output_channels]"));
    }

    for (auto bound : { min, max }) {
        if (!bound) continue;
        const auto bt = bound.type().dyn_cast<DenseTensorType>();
        const bool ok_dtype = bt && (bt.dtype().isa<pir::Float32Type>() || bt.dtype().isa<pir::Float16Type>() ||
                                     bt.dtype().isa<pir::Int8Type>() || bt.dtype().isa<pir::Int32Type>());
        PADDLE_ENFORCE_EQ(ok_dtype && ::common::product(bt.dims()) == 1, true,
                          ::common::errors::InvalidArgument("pd_op.conv2d_gdw clip bounds must be scalar"));
    }

    if (pad) {
        const auto pad_type = pad.type().dyn_cast<DenseTensorType>();
        PADDLE_ENFORCE_EQ(static_cast<bool>(pad_type) && pad_type.dtype() == input_type.dtype() &&
                              ::common::product(pad_type.dims()) >= nc * nb,
                          true,
                          ::common::errors::InvalidArgument("pd_op.conv2d_gdw pad must cover nc * nb input channels"));
    }

    const int64_t expected_epilogue =
        precision == "int8" ? (SpineEpilogue::kAddBiasRelu | SpineEpilogue::kRequant) : SpineEpilogue::kAddBiasRelu;
    PADDLE_ENFORCE_EQ(epilogue, expected_epilogue,
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw epilogue does not match precision"));

    argument.AddInput(input);
    argument.AddInput(weight);
    argument.AddInput(bias);
    argument.AddInput(min);
    argument.AddInput(max);
    argument.AddInput(pad);
    AddAlgorithmQuantization(argument, input, scale, col_sum, out_zp, precision, epilogue, bias);
    if (precision == "int8") {
        const auto scale_dims = ::common::vectorize<int64_t>(scale.type().cast<DenseTensorType>().dims());
        const auto col_dims   = ::common::vectorize<int64_t>(col_sum.type().cast<DenseTensorType>().dims());
        const auto zp_type    = out_zp.type().cast<DenseTensorType>();
        const std::vector<int64_t> expected_scale_dims{ output_channels };
        const std::vector<int64_t> expected_col_dims{ nc, multiplier * nb };
        PADDLE_ENFORCE_EQ(scale_dims == expected_scale_dims, true,
                          ::common::errors::InvalidArgument("pd_op.conv2d_gdw int8 scale must be f32[output_channels]"));
        PADDLE_ENFORCE_EQ(col_dims == expected_col_dims, true,
                          ::common::errors::InvalidArgument("pd_op.conv2d_gdw int8 col_sum must be i32[nc, m*nb]"));
        PADDLE_ENFORCE_EQ(::common::product(zp_type.dims()), 1,
                          ::common::errors::InvalidArgument("pd_op.conv2d_gdw int8 out_zp must be scalar i8"));
    }

    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), input_type.dtype(),
                                            ::common::make_ddim(output_shape), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("mb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), mb));
    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("multiplier", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), multiplier));
    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
    argument.AddAttribute("strides", MakeInt64Array(strides));
    argument.AddAttribute("paddings", MakeInt64Array(paddings));
    argument.AddAttribute("dilations", MakeInt64Array(dilations));
    argument.AddAttribute("kernel_size", MakeInt64Array(kernel_size));
    argument.AddAttribute("epilogue", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), epilogue));
    argument.AddAttribute("output_channels",
                          ::pir::Int64Attribute::get(::pir::IrContext::Instance(), output_channels));
    (void) builder;
}

std::string Conv2dGdwOp::precision() const { return ReadStrAttr(*operation(), "precision"); }
int64_t Conv2dGdwOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t Conv2dGdwOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dGdwOp::multiplier() const { return ReadInt64Attr(*operation(), "multiplier"); }
std::string Conv2dGdwOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Conv2dGdwOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Conv2dGdwOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::vector<int64_t> Conv2dGdwOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
std::vector<int64_t> Conv2dGdwOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
int64_t Conv2dGdwOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
int64_t Conv2dGdwOp::output_channels() const { return ReadInt64Attr(*operation(), "output_channels"); }

bool Conv2dGdwOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferConvAlgorithmShape(operation(), infer_context);
}

// ---- Conv2dGdwPackWeightOp --------------------------------------------------

void Conv2dGdwPackWeightOp::Build(pir::Builder &           builder,   // NOLINT
                                  pir::OperationArgument & argument,  // NOLINT
                                  pir::Value               weight,
                                  int64_t                  nb,
                                  int64_t                  multiplier) {
    argument.AddInput(weight);

    const auto weight_type = weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(weight_type), true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_gdw_pack_weight must be a dense tensor"));
    PADDLE_ENFORCE_EQ(weight_type.dtype().isa<pir::Float32Type>() || weight_type.dtype().isa<pir::Float16Type>() ||
                          weight_type.dtype().isa<pir::Int8Type>(),
                      true, ::common::errors::InvalidArgument("pd_op.conv2d_gdw_pack_weight supports f32/f16/i8"));
    const auto dims = ::common::vectorize<int64_t>(weight_type.dims());
    PADDLE_ENFORCE_EQ((dims.size() == 3U || dims.size() == 4U) && dims[1] == 1, true,
                      ::common::errors::InvalidArgument(
                          "grouped depthwise weight must be [oc,1,kh,kw] or [oc,1,kw]"));
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("nb must be positive"));
    PADDLE_ENFORCE_EQ(multiplier == 2 || multiplier == 4, true,
                      ::common::errors::InvalidArgument("grouped depthwise multiplier must be 2 or 4"));
    PADDLE_ENFORCE_EQ(dims[0] > 0 && dims[0] % multiplier == 0, true,
                      ::common::errors::InvalidArgument("grouped depthwise weight oc must be positive and divisible by multiplier"));

    const int64_t ic = dims[0] / multiplier;
    const int64_t kh = dims.size() == 4U ? dims[2] : 1;
    const int64_t kw = dims.back();
    PADDLE_ENFORCE_EQ(kh > 0 && kw > 0, true,
                      ::common::errors::InvalidArgument("grouped depthwise kernel dimensions must be positive"));
    const int64_t nc = CeilDiv(ic, nb);
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), weight_type.dtype(),
                                            ::common::make_ddim({ nc, kh, kw, multiplier, nb }),
                                            weight_type.data_layout(), weight_type.lod(), weight_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("multiplier", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), multiplier));
    (void) builder;
}

int64_t Conv2dGdwPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dGdwPackWeightOp::multiplier() const { return ReadInt64Attr(*operation(), "multiplier"); }

bool Conv2dGdwPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto w = GetSymShape(infer_context, operand_source(0));  // [oc, 1, kw] or [oc, 1, kh, kw]
    const int64_t m = multiplier();
    if (w.size() == 3) {
        SetSymShape(infer_context, result(0), { SymCeilDiv(w[0] / SymC(m), nb()), SymC(1), w[2], SymC(m), SymC(nb()) });
        return true;
    }
    if (w.size() == 4) {
        SetSymShape(infer_context, result(0), { SymCeilDiv(w[0] / SymC(m), nb()), w[2], w[3], SymC(m), SymC(nb()) });
        return true;
    }
    return false;
}

// ---- Pool2DAvgOp ------------------------------------------------------------

namespace {
void BuildWindowPool(pir::OperationArgument & argument, pir::Value input, pir::Value pad,
                     const std::vector<int64_t> & output_shape, int64_t mb, int64_t nb,
                     const std::vector<int64_t> & kernel_size, const std::vector<int64_t> & strides,
                     const std::vector<int64_t> & paddings, const std::string & data_format,
                     const std::vector<int64_t> & dilations, bool average, int64_t count_include_pad,
                     int64_t ceil_mode, pir::Value input_scale, pir::Value input_zp, pir::Value out_scale,
                     pir::Value out_zp, const std::string & precision, const std::string & padding_algorithm) {
    argument.AddInput(input);
    argument.AddInput(pad);

    AddPoolQuantization(argument, input, input_scale, input_zp, out_scale, out_zp, precision);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("local Pool input must be a dense tensor"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), input_type.dtype(),
                                            ::common::make_ddim(output_shape), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("mb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), mb));
    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kernel_size", MakeInt64Array(kernel_size));
    argument.AddAttribute("strides", MakeInt64Array(strides));
    // Consumers use begin-R then end-R; normalize the symmetric builder
    // shorthand before publishing the operation to symbolic/runtime inference.
    auto normalized_paddings = paddings;
    if (paddings.size() == kernel_size.size()) {
        normalized_paddings.insert(normalized_paddings.end(), paddings.begin(), paddings.end());
    }
    argument.AddAttribute("paddings", MakeInt64Array(normalized_paddings));
    argument.AddAttribute("dilations", MakeInt64Array(dilations));
    if (average) argument.AddAttribute("count_include_pad",
                          ::pir::Int64Attribute::get(::pir::IrContext::Instance(), count_include_pad));
    argument.AddAttribute("padding_algorithm", ::pir::StrAttribute::get(::pir::IrContext::Instance(), padding_algorithm));
    argument.AddAttribute("ceil_mode", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), ceil_mode));
    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
}
}  // namespace

void Pool2DAvgOp::Build(pir::Builder &               builder,   // NOLINT
                        pir::OperationArgument &     argument,  // NOLINT
                        pir::Value                   input,
                        pir::Value                   pad,
                        const std::vector<int64_t> & output_shape,
                        int64_t                      mb,
                        int64_t                      nb,
                        const std::vector<int64_t> & kernel_size,
                        const std::vector<int64_t> & strides,
                        const std::vector<int64_t> & paddings,
                        const std::string &          data_format,
                        const std::vector<int64_t> & dilations,
                        int64_t                      count_include_pad,
                        int64_t                      ceil_mode,
                        pir::Value                   input_scale,
                        pir::Value                   input_zp,
                        pir::Value                   out_scale,
                        pir::Value                   out_zp,
                        const std::string &          precision,
                        const std::string &          padding_algorithm) {
    BuildWindowPool(argument, input, pad, output_shape, mb, nb, kernel_size, strides, paddings, data_format,
                    dilations, true, count_include_pad, ceil_mode, input_scale, input_zp, out_scale, out_zp,
                    precision, padding_algorithm);
}

int64_t Pool2DAvgOp::mb() const { return ReadInt64Attr(*operation(), "mb");
}

int64_t Pool2DAvgOp::nb() const {
    return ReadInt64Attr(*operation(), "nb");
}

std::string Pool2DAvgOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}
std::vector<int64_t> Pool2DAvgOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
std::vector<int64_t> Pool2DAvgOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Pool2DAvgOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::string Pool2DAvgOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Pool2DAvgOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
int64_t Pool2DAvgOp::count_include_pad() const { return ReadInt64Attr(*operation(), "count_include_pad"); }
std::string Pool2DAvgOp::padding_algorithm() const { return ReadStrAttr(*operation(), "padding_algorithm"); }
int64_t Pool2DAvgOp::ceil_mode() const { return ReadInt64Attr(*operation(), "ceil_mode"); }

namespace {
bool InferWindowPoolShape(::pir::Operation * op, ::pir::InferSymbolicShapeContext * context) {
    auto shape = GetSymShape(context, op->operand_source(0));
    if (shape.size() < 3 || shape.size() > 5) return false;
    const size_t spatial = shape.size() - 2;
    const auto kernel = ReadInt64Array(*op, "kernel_size");
    const auto strides = ReadInt64Array(*op, "strides");
    const auto dilations = ReadInt64Array(*op, "dilations");
    const auto pads = ReadInt64Array(*op, "paddings");
    const auto algorithm_attr = op->attribute<::pir::StrAttribute>("padding_algorithm");
    const std::string algorithm = algorithm_attr ? algorithm_attr.AsString() : "EXPLICIT";
    const auto format = ReadStrAttr(*op, "data_format");
    const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
    const bool ceil = ReadInt64Attr(*op, "ceil_mode") != 0;
    symbol::DimExprBuilder builder;
    for (size_t i = 0; i < spatial; ++i) {
        const size_t axis = last ? i + 1 : i + 2;
        if (algorithm == "SAME" || algorithm == "SAME_UPPER" || algorithm == "SAME_LOWER") {
            shape[axis] = SymCeilDiv(shape[axis], strides[i]);
        } else {
            const auto begin = algorithm == "VALID" ? 0 : pads[i];
            const auto total = algorithm == "VALID" ? 0 : pads[i] + pads[i + spatial];
            // Fold the final +1 into the numerator before clamping. Integer
            // DimExpr division truncates toward zero, so a negative numerator
            // followed by +1 would invent a nonempty undersized window.
            const auto numerator = shape[axis] + SymC(total - (kernel[i] - 1) * dilations[i] - 1) +
                                   SymC(strides[i]) + SymC(ceil ? strides[i] - 1 : 0);
            auto size = builder.Max(numerator, SymC(0)) / SymC(strides[i]);
            if (ceil) size = builder.Min(size, SymCeilDiv(shape[axis] + SymC(begin), strides[i]));
            shape[axis] = builder.Max(size, SymC(0));
        }
    }
    SetSymShape(context, op->result(0), shape);
    return true;
}
}  // namespace

bool Pool2DAvgOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferWindowPoolShape(operation(), infer_context);
}

// ---- Pool2DMaxOp ------------------------------------------------------------

void Pool2DMaxOp::Build(pir::Builder &               builder,   // NOLINT
                        pir::OperationArgument &     argument,  // NOLINT
                        pir::Value                   input,
                        pir::Value                   pad,
                        const std::vector<int64_t> & output_shape,
                        int64_t                      mb,
                        int64_t                      nb,
                        const std::vector<int64_t> & kernel_size,
                        const std::vector<int64_t> & strides,
                        const std::vector<int64_t> & paddings,
                        const std::string &          data_format,
                        const std::vector<int64_t> & dilations,
                        int64_t                      ceil_mode,
                        pir::Value                   input_scale,
                        pir::Value                   input_zp,
                        pir::Value                   out_scale,
                        pir::Value                   out_zp,
                        const std::string &          precision,
                        const std::string &          padding_algorithm) {
    BuildWindowPool(argument, input, pad, output_shape, mb, nb, kernel_size, strides, paddings, data_format,
                    dilations, false, 0, ceil_mode, input_scale, input_zp, out_scale, out_zp,
                    precision, padding_algorithm);
}

int64_t Pool2DMaxOp::mb() const { return ReadInt64Attr(*operation(), "mb");
}

int64_t Pool2DMaxOp::nb() const {
    return ReadInt64Attr(*operation(), "nb");
}

std::string Pool2DMaxOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}
std::vector<int64_t> Pool2DMaxOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
std::vector<int64_t> Pool2DMaxOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Pool2DMaxOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::string Pool2DMaxOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Pool2DMaxOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
int64_t Pool2DMaxOp::ceil_mode() const { return ReadInt64Attr(*operation(), "ceil_mode"); }
std::string Pool2DMaxOp::padding_algorithm() const { return ReadStrAttr(*operation(), "padding_algorithm"); }

bool Pool2DMaxOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    return InferWindowPoolShape(operation(), infer_context);
}

void Pool1DAvgOp::Build(pir::Builder &               builder,   // NOLINT
                        pir::OperationArgument &     argument,  // NOLINT
                        pir::Value                   input,
                        pir::Value                   pad,
                        const std::vector<int64_t> & output_shape,
                        int64_t                      mb,
                        int64_t                      nb,
                        const std::vector<int64_t> & kernel_size,
                        const std::vector<int64_t> & strides,
                        const std::vector<int64_t> & paddings,
                        const std::string &          data_format,
                        const std::vector<int64_t> & dilations,
                        int64_t                      count_include_pad,
                        int64_t                      ceil_mode,
                        pir::Value                   input_scale,
                        pir::Value                   input_zp,
                        pir::Value                   out_scale,
                        pir::Value                   out_zp,
                        const std::string &          precision,
                        const std::string &          padding_algorithm) {
    const auto type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(type && type.dims().size() == 3 && output_shape.size() == 3 &&
                          kernel_size.size() == 1 && strides.size() == 1 && dilations.size() == 1 &&
                          (paddings.size() == 1 || paddings.size() == 2), true,
                      ::common::errors::InvalidArgument("Pool1D tensor/window rank mismatch"));
    PADDLE_ENFORCE_EQ(data_format == "NWC" || data_format == "NCW", true,
                      ::common::errors::InvalidArgument("Pool1D data format mismatch"));
    PADDLE_ENFORCE_EQ((ceil_mode == 0 || ceil_mode == 1) &&
                          (count_include_pad == 0 || count_include_pad == 1), true,
                      ::common::errors::InvalidArgument("Pool boolean attributes must be zero or one"));
    (void) ::cinn::common::ResolvePoolNdGeometry(std::vector<int64_t>(1, -1), kernel_size, strides,
                                               paddings, dilations, ceil_mode != 0, padding_algorithm);

    BuildWindowPool(argument, input, pad, output_shape, mb, nb, kernel_size, strides, paddings, data_format,
                    dilations, true, count_include_pad, ceil_mode, input_scale, input_zp, out_scale, out_zp,
                    precision, padding_algorithm);
}

int64_t Pool1DAvgOp::mb() const { return ReadInt64Attr(*operation(), "mb");
}

int64_t Pool1DAvgOp::nb() const {
    return ReadInt64Attr(*operation(), "nb");
}

std::string Pool1DAvgOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}
std::vector<int64_t> Pool1DAvgOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
std::vector<int64_t> Pool1DAvgOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Pool1DAvgOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::string Pool1DAvgOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Pool1DAvgOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
int64_t Pool1DAvgOp::count_include_pad() const { return ReadInt64Attr(*operation(), "count_include_pad"); }
std::string Pool1DAvgOp::padding_algorithm() const { return ReadStrAttr(*operation(), "padding_algorithm"); }
int64_t Pool1DAvgOp::ceil_mode() const { return ReadInt64Attr(*operation(), "ceil_mode"); }


bool Pool1DAvgOp::InferSymbolicShape(pir::InferSymbolicShapeContext * context) {
    return InferWindowPoolShape(operation(), context);
}

void Pool1DMaxOp::Build(pir::Builder &               builder,   // NOLINT
                        pir::OperationArgument &     argument,  // NOLINT
                        pir::Value                   input,
                        pir::Value                   pad,
                        const std::vector<int64_t> & output_shape,
                        int64_t                      mb,
                        int64_t                      nb,
                        const std::vector<int64_t> & kernel_size,
                        const std::vector<int64_t> & strides,
                        const std::vector<int64_t> & paddings,
                        const std::string &          data_format,
                        const std::vector<int64_t> & dilations,
                        int64_t                      ceil_mode,
                        pir::Value                   input_scale,
                        pir::Value                   input_zp,
                        pir::Value                   out_scale,
                        pir::Value                   out_zp,
                        const std::string &          precision,
                        const std::string &          padding_algorithm) {
    const auto type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(type && type.dims().size() == 3 && output_shape.size() == 3 &&
                          kernel_size.size() == 1 && strides.size() == 1 && dilations.size() == 1 &&
                          (paddings.size() == 1 || paddings.size() == 2), true,
                      ::common::errors::InvalidArgument("Pool1D tensor/window rank mismatch"));
    PADDLE_ENFORCE_EQ(data_format == "NWC" || data_format == "NCW", true,
                      ::common::errors::InvalidArgument("Pool1D data format mismatch"));
    PADDLE_ENFORCE_EQ((ceil_mode == 0 || ceil_mode == 1) &&
                          true, true,
                      ::common::errors::InvalidArgument("Pool boolean attributes must be zero or one"));
    (void) ::cinn::common::ResolvePoolNdGeometry(std::vector<int64_t>(1, -1), kernel_size, strides,
                                               paddings, dilations, ceil_mode != 0, padding_algorithm);

    BuildWindowPool(argument, input, pad, output_shape, mb, nb, kernel_size, strides, paddings, data_format,
                    dilations, false, 0, ceil_mode, input_scale, input_zp, out_scale, out_zp,
                    precision, padding_algorithm);
}

int64_t Pool1DMaxOp::mb() const { return ReadInt64Attr(*operation(), "mb");
}

int64_t Pool1DMaxOp::nb() const {
    return ReadInt64Attr(*operation(), "nb");
}

std::string Pool1DMaxOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}
std::vector<int64_t> Pool1DMaxOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
std::vector<int64_t> Pool1DMaxOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Pool1DMaxOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::string Pool1DMaxOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Pool1DMaxOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
int64_t Pool1DMaxOp::ceil_mode() const { return ReadInt64Attr(*operation(), "ceil_mode"); }
std::string Pool1DMaxOp::padding_algorithm() const { return ReadStrAttr(*operation(), "padding_algorithm"); }


bool Pool1DMaxOp::InferSymbolicShape(pir::InferSymbolicShapeContext * context) {
    return InferWindowPoolShape(operation(), context);
}

void Pool3DAvgOp::Build(pir::Builder &               builder,   // NOLINT
                        pir::OperationArgument &     argument,  // NOLINT
                        pir::Value                   input,
                        pir::Value                   pad,
                        const std::vector<int64_t> & output_shape,
                        int64_t                      mb,
                        int64_t                      nb,
                        const std::vector<int64_t> & kernel_size,
                        const std::vector<int64_t> & strides,
                        const std::vector<int64_t> & paddings,
                        const std::string &          data_format,
                        const std::vector<int64_t> & dilations,
                        int64_t                      count_include_pad,
                        int64_t                      ceil_mode,
                        pir::Value                   input_scale,
                        pir::Value                   input_zp,
                        pir::Value                   out_scale,
                        pir::Value                   out_zp,
                        const std::string &          precision,
                        const std::string &          padding_algorithm) {
    const auto type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(type && type.dims().size() == 5 && output_shape.size() == 5 &&
                          kernel_size.size() == 3 && strides.size() == 3 && dilations.size() == 3 &&
                          (paddings.size() == 3 || paddings.size() == 6), true,
                      ::common::errors::InvalidArgument("Pool3D tensor/window rank mismatch"));
    PADDLE_ENFORCE_EQ(data_format == "NDHWC" || data_format == "NCDHW", true,
                      ::common::errors::InvalidArgument("Pool3D data format mismatch"));
    PADDLE_ENFORCE_EQ((ceil_mode == 0 || ceil_mode == 1) &&
                          (count_include_pad == 0 || count_include_pad == 1), true,
                      ::common::errors::InvalidArgument("Pool boolean attributes must be zero or one"));
    (void) ::cinn::common::ResolvePoolNdGeometry(std::vector<int64_t>(3, -1), kernel_size, strides,
                                               paddings, dilations, ceil_mode != 0, padding_algorithm);

    BuildWindowPool(argument, input, pad, output_shape, mb, nb, kernel_size, strides, paddings, data_format,
                    dilations, true, count_include_pad, ceil_mode, input_scale, input_zp, out_scale, out_zp,
                    precision, padding_algorithm);
}

int64_t Pool3DAvgOp::mb() const { return ReadInt64Attr(*operation(), "mb");
}

int64_t Pool3DAvgOp::nb() const {
    return ReadInt64Attr(*operation(), "nb");
}

std::string Pool3DAvgOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}
std::vector<int64_t> Pool3DAvgOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
std::vector<int64_t> Pool3DAvgOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Pool3DAvgOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::string Pool3DAvgOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Pool3DAvgOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
int64_t Pool3DAvgOp::count_include_pad() const { return ReadInt64Attr(*operation(), "count_include_pad"); }
std::string Pool3DAvgOp::padding_algorithm() const { return ReadStrAttr(*operation(), "padding_algorithm"); }
int64_t Pool3DAvgOp::ceil_mode() const { return ReadInt64Attr(*operation(), "ceil_mode"); }


bool Pool3DAvgOp::InferSymbolicShape(pir::InferSymbolicShapeContext * context) {
    return InferWindowPoolShape(operation(), context);
}

void Pool3DMaxOp::Build(pir::Builder &               builder,   // NOLINT
                        pir::OperationArgument &     argument,  // NOLINT
                        pir::Value                   input,
                        pir::Value                   pad,
                        const std::vector<int64_t> & output_shape,
                        int64_t                      mb,
                        int64_t                      nb,
                        const std::vector<int64_t> & kernel_size,
                        const std::vector<int64_t> & strides,
                        const std::vector<int64_t> & paddings,
                        const std::string &          data_format,
                        const std::vector<int64_t> & dilations,
                        int64_t                      ceil_mode,
                        pir::Value                   input_scale,
                        pir::Value                   input_zp,
                        pir::Value                   out_scale,
                        pir::Value                   out_zp,
                        const std::string &          precision,
                        const std::string &          padding_algorithm) {
    const auto type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(type && type.dims().size() == 5 && output_shape.size() == 5 &&
                          kernel_size.size() == 3 && strides.size() == 3 && dilations.size() == 3 &&
                          (paddings.size() == 3 || paddings.size() == 6), true,
                      ::common::errors::InvalidArgument("Pool3D tensor/window rank mismatch"));
    PADDLE_ENFORCE_EQ(data_format == "NDHWC" || data_format == "NCDHW", true,
                      ::common::errors::InvalidArgument("Pool3D data format mismatch"));
    PADDLE_ENFORCE_EQ((ceil_mode == 0 || ceil_mode == 1) &&
                          true, true,
                      ::common::errors::InvalidArgument("Pool boolean attributes must be zero or one"));
    (void) ::cinn::common::ResolvePoolNdGeometry(std::vector<int64_t>(3, -1), kernel_size, strides,
                                               paddings, dilations, ceil_mode != 0, padding_algorithm);

    BuildWindowPool(argument, input, pad, output_shape, mb, nb, kernel_size, strides, paddings, data_format,
                    dilations, false, 0, ceil_mode, input_scale, input_zp, out_scale, out_zp,
                    precision, padding_algorithm);
}

int64_t Pool3DMaxOp::mb() const { return ReadInt64Attr(*operation(), "mb");
}

int64_t Pool3DMaxOp::nb() const {
    return ReadInt64Attr(*operation(), "nb");
}

std::string Pool3DMaxOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}
std::vector<int64_t> Pool3DMaxOp::kernel_size() const { return ReadInt64Array(*operation(), "kernel_size"); }
std::vector<int64_t> Pool3DMaxOp::strides() const { return ReadInt64Array(*operation(), "strides"); }
std::vector<int64_t> Pool3DMaxOp::paddings() const { return ReadInt64Array(*operation(), "paddings"); }
std::string Pool3DMaxOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
std::vector<int64_t> Pool3DMaxOp::dilations() const { return ReadInt64Array(*operation(), "dilations"); }
int64_t Pool3DMaxOp::ceil_mode() const { return ReadInt64Attr(*operation(), "ceil_mode"); }
std::string Pool3DMaxOp::padding_algorithm() const { return ReadStrAttr(*operation(), "padding_algorithm"); }


bool Pool3DMaxOp::InferSymbolicShape(pir::InferSymbolicShapeContext * context) {
    return InferWindowPoolShape(operation(), context);
}

// ---- PoolNdGlobalAvgOp ------------------------------------------------------

void PoolNdGlobalAvgOp::Build(pir::Builder &               builder,   // NOLINT
                              pir::OperationArgument &     argument,  // NOLINT
                              pir::Value                   input,
                              const std::vector<int64_t> & output_shape,
                              int64_t                      nb,
                              const std::string &          data_format,
                              pir::Value                   input_scale,
                              pir::Value                   input_zp,
                              pir::Value                   out_scale,
                              pir::Value                   out_zp,
                              const std::string &          precision) {
    argument.AddInput(input);

    AddPoolQuantization(argument, input, input_scale, input_zp, out_scale, out_zp, precision);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("pd_op.poolnd_global_avg input must be a dense tensor"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), input_type.dtype(),
                                            ::common::make_ddim(output_shape), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
}

int64_t PoolNdGlobalAvgOp::nb() const {
    return ReadInt64Attr(*operation(), "nb");
}

std::string PoolNdGlobalAvgOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}
std::string PoolNdGlobalAvgOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }

bool PoolNdGlobalAvgOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    auto shape = GetSymShape(infer_context, operand_source(0));
    if (shape.size() < 3 || shape.size() > 5) return false;
    const auto format = data_format();
    const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
    const bool first = format == "NCW" || format == "NCHW" || format == "NCDHW";
    if (!last && !first) return false;
    for (size_t axis = last ? 1 : 2; axis < shape.size() - (last ? 1 : 0); ++axis) shape[axis] = SymC(1);
    SetSymShape(infer_context, result(0), shape);
    return true;
}

// ---- PoolNdGlobalMaxOp ------------------------------------------------------

void PoolNdGlobalMaxOp::Build(pir::Builder &               builder,   // NOLINT
                              pir::OperationArgument &     argument,  // NOLINT
                              pir::Value                   input,
                              const std::vector<int64_t> & output_shape,
                              int64_t                      nb,
                              const std::string &          data_format,
                              pir::Value                   input_scale,
                              pir::Value                   input_zp,
                              pir::Value                   out_scale,
                              pir::Value                   out_zp,
                              const std::string &          precision) {
    argument.AddInput(input);

    AddPoolQuantization(argument, input, input_scale, input_zp, out_scale, out_zp, precision);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("pd_op.poolnd_global_max input must be a dense tensor"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), input_type.dtype(),
                                            ::common::make_ddim(output_shape), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
}

int64_t PoolNdGlobalMaxOp::nb() const {
    return ReadInt64Attr(*operation(), "nb");
}

std::string PoolNdGlobalMaxOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}
std::string PoolNdGlobalMaxOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }

bool PoolNdGlobalMaxOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    auto shape = GetSymShape(infer_context, operand_source(0));
    if (shape.size() < 3 || shape.size() > 5) return false;
    const auto format = data_format();
    const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
    const bool first = format == "NCW" || format == "NCHW" || format == "NCDHW";
    if (!last && !first) return false;
    for (size_t axis = last ? 1 : 2; axis < shape.size() - (last ? 1 : 0); ++axis) shape[axis] = SymC(1);
    SetSymShape(infer_context, result(0), shape);
    return true;
}

// ---- Conv2dMmt4dPackWeightOp -----------------------------------------------

void Conv2dMmt4dPackWeightOp::Build(pir::Builder &           builder,   // NOLINT
                                    pir::OperationArgument & argument,  // NOLINT
                                    pir::Value               weight,
                                    int64_t                  nb,
                                    int64_t                  kb,
                                    bool                     perm_inner,
                                    int64_t                  ic_expand,
                                    int64_t                  kw_expand,
                                    int64_t                  group) {
    argument.AddInput(weight);

    const auto weight_type = weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(weight_type), true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_mmt4d_pack_weight must be a dense tensor"));
    const auto dims = ::common::vectorize<int64_t>(weight_type.dims());
    PADDLE_ENFORCE_EQ(dims.size(), 4U,
                      ::common::errors::InvalidArgument("conv2d weight must be rank-4 [oc,ic,kh,kw]"));
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("nb must be positive"));
    PADDLE_ENFORCE_GT(kb, 0, ::common::errors::InvalidArgument("kb must be positive"));
    PADDLE_ENFORCE_GT(group, 0, ::common::errors::InvalidArgument("group must be positive"));

    // dims[0] is the FULL output channel count and dims[1] the PER-GROUP input
    // channel count: an ONNX grouped filter is [oc, ic/group, kh, kw], which is
    // the same memory as [group, oc/group, ic/group, kh, kw]. Every group owns
    // the same output channel count, so oc must divide evenly.
    const int64_t oc = dims[0];
    const int64_t ic = dims[1];
    const int64_t kh = dims[2];
    const int64_t kw = dims[3];
    PADDLE_ENFORCE_EQ(oc % group, 0,
                      ::common::errors::InvalidArgument("conv2d weight oc must divide by the group count"));
    // The expansion pair is all-or-nothing: a half-specified domain would pack
    // a K extent no producer can match.
    PADDLE_ENFORCE_EQ((ic_expand == 0) == (kw_expand == 0), true,
                      ::common::errors::InvalidArgument("ic_expand and kw_expand must be set together"));
    // The expanded fused im2col pack is a group-1 algorithm (its producer
    // aligns ONE channel group); keeping the pair apart avoids a packed K the
    // expanded producer can never emit.
    PADDLE_ENFORCE_EQ(ic_expand == 0 || group == 1, true,
                      ::common::errors::InvalidArgument("the expanded pack requires group == 1"));
    // 0 means "no expansion": the reduction keeps the weight's own ic / kw.
    // Any other value must be a real widening, never a shrink.
    PADDLE_ENFORCE_EQ(ic_expand == 0 || (ic_expand >= ic && ic_expand <= 64), true,
                      ::common::errors::InvalidArgument("ic_expand must be 0 or a channel count in [ic, 64]"));
    PADDLE_ENFORCE_EQ(kw_expand == 0 || kw_expand >= kw, true,
                      ::common::errors::InvalidArgument("kw_expand must be 0 or at least the weight's kw"));
    const int64_t reduction_ic = ic_expand == 0 ? ic : ic_expand;
    const int64_t reduction_kw = kw_expand == 0 ? kw : kw_expand;
    const int64_t ocg = oc / group;
    const int64_t nc  = CeilDiv(ocg, nb);
    const int64_t kc  = CeilDiv(reduction_ic * kh * reduction_kw, kb);

    // perm_inner=false packs the rhs inner tile as [nb, kb]; true flips it
    // to [kb, nb] so spe_mmt4d_transb can read the rhs in the transposed layout.
    // The leading `group` axis is the per-group block slice: nc/kc are per-group
    // block counts, so a consumer addresses a block as `g*nc + local`.
    const std::vector<int64_t> packed_shape = perm_inner ? std::vector<int64_t>{ group, nc, kc, kb, nb }
                                                         : std::vector<int64_t>{ group, nc, kc, nb, kb };
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), weight_type.dtype(),
                                            ::common::make_ddim(packed_shape), weight_type.data_layout(),
                                            weight_type.lod(), weight_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("perm_inner",
                          ::pir::BoolAttribute::get(::pir::IrContext::Instance(), perm_inner));
    argument.AddAttribute("ic_expand", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), ic_expand));
    argument.AddAttribute("kw_expand", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kw_expand));
    argument.AddAttribute("group", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), group));
}

int64_t Conv2dMmt4dPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dMmt4dPackWeightOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool    Conv2dMmt4dPackWeightOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv2dMmt4dPackWeightOp::ic_expand() const { return ReadInt64Attr(*operation(), "ic_expand"); }
int64_t Conv2dMmt4dPackWeightOp::kw_expand() const { return ReadInt64Attr(*operation(), "kw_expand"); }
int64_t Conv2dMmt4dPackWeightOp::group() const { return ReadInt64Attr(*operation(), "group"); }

bool Conv2dMmt4dPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto w = GetSymShape(infer_context, operand_source(0));  // [oc,ic,kh,kw]
    if (w.size() != 4) {
        return false;
    }
    // packed [g,nc,kc,nb,kb] (or [g,nc,kc,kb,nb] when perm_inner): the group
    // count is the leading axis and nc/kc are PER GROUP -- nc = ceil((oc/g)/nb),
    // kc = ceil(ic*kh*kw/kb) over the (possibly zero-extended) reduction domain
    // of one group. `ic` (w[1]) is already the per-group input channel count.
    const auto reduction_ic = ic_expand() == 0 ? w[1] : SymC(ic_expand());
    const auto reduction_kw = kw_expand() == 0 ? w[3] : SymC(kw_expand());
    const auto ocg          = w[0] / SymC(group());
    SetSymShape(infer_context, result(0),
                { SymC(group()), SymCeilDiv(ocg, nb()), SymCeilDiv(reduction_ic * w[2] * reduction_kw, kb()),
                  perm_inner() ? SymC(kb()) : SymC(nb()), perm_inner() ? SymC(nb()) : SymC(kb()) });
    return true;
}

// Spatial rank changes the logical OI... tensor, not the packed matrix ABI.
static void BuildConvNdPack(pir::OperationArgument & argument, pir::Value weight,
                            int64_t nb, int64_t kb, bool perm_inner, int64_t group, size_t rank) {
    const auto type = weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(type), true, ::common::errors::InvalidArgument("ND weight must be a dense tensor"));
    const auto dims = ::common::vectorize<int64_t>(type.dims());
    PADDLE_ENFORCE_EQ(dims.size(), rank, ::common::errors::InvalidArgument("ND weight rank mismatch"));
    PADDLE_ENFORCE_EQ(nb > 0 && kb > 0 && group > 0, true, ::common::errors::InvalidArgument("ND packing requires positive blocks/groups"));
    int64_t reduction = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
        PADDLE_ENFORCE_GT(dims[i], 0, ::common::errors::InvalidArgument("ND weight dimensions must be static and positive"));
        if (i > 0) {
            PADDLE_ENFORCE_LE(dims[i], std::numeric_limits<int64_t>::max() / reduction,
                              ::common::errors::InvalidArgument("ND reduction overflows"));
            reduction *= dims[i];
        }
    }
    PADDLE_ENFORCE_EQ(dims[0] % group, 0, ::common::errors::InvalidArgument("ND output channels must divide into groups"));
    const std::vector<int64_t> packed{group, CeilDiv(dims[0] / group, nb), CeilDiv(reduction, kb),
                                      perm_inner ? kb : nb, perm_inner ? nb : kb};
    argument.AddInput(weight);
    argument.AddOutput(DenseTensorType::get(pir::IrContext::Instance(), type.dtype(), ::common::make_ddim(packed),
                                            type.data_layout(), type.lod(), type.offset()));
    argument.AddAttribute("nb", pir::Int64Attribute::get(pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", pir::Int64Attribute::get(pir::IrContext::Instance(), kb));
    argument.AddAttribute("perm_inner", pir::BoolAttribute::get(pir::IrContext::Instance(), perm_inner));
    argument.AddAttribute("group", pir::Int64Attribute::get(pir::IrContext::Instance(), group));
}

void Conv1dMmt4dPackWeightOp::Build(pir::Builder &, pir::OperationArgument & argument,
                                        pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group) {
    BuildConvNdPack(argument, weight, nb, kb, perm_inner, group, 3);
}
int64_t Conv1dMmt4dPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv1dMmt4dPackWeightOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool Conv1dMmt4dPackWeightOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv1dMmt4dPackWeightOp::group() const { return ReadInt64Attr(*operation(), "group"); }
bool Conv1dMmt4dPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * context) {
    const auto shape = GetSymShape(context, operand_source(0));
    if (shape.size() != 3) return false;
    auto reduction = SymC(1);
    for (size_t i = 1; i < shape.size(); ++i) reduction = reduction * shape[i];
    SetSymShape(context, result(0), {SymC(group()), SymCeilDiv(shape[0] / SymC(group()), nb()),
                SymCeilDiv(reduction, kb()), SymC(perm_inner() ? kb() : nb()), SymC(perm_inner() ? nb() : kb())});
    return true;
}

void Conv3dMmt4dPackWeightOp::Build(pir::Builder &, pir::OperationArgument & argument,
                                        pir::Value weight, int64_t nb, int64_t kb, bool perm_inner, int64_t group) {
    BuildConvNdPack(argument, weight, nb, kb, perm_inner, group, 5);
}
int64_t Conv3dMmt4dPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv3dMmt4dPackWeightOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool Conv3dMmt4dPackWeightOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }
int64_t Conv3dMmt4dPackWeightOp::group() const { return ReadInt64Attr(*operation(), "group"); }
bool Conv3dMmt4dPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * context) {
    const auto shape = GetSymShape(context, operand_source(0));
    if (shape.size() != 5) return false;
    auto reduction = SymC(1);
    for (size_t i = 1; i < shape.size(); ++i) reduction = reduction * shape[i];
    SetSymShape(context, result(0), {SymC(group()), SymCeilDiv(shape[0] / SymC(group()), nb()),
                SymCeilDiv(reduction, kb()), SymC(perm_inner() ? kb() : nb()), SymC(perm_inner() ? nb() : kb())});
    return true;
}

// ---- Conv1dDirectPackWeightOp ----------------------------------------------

void Conv1dDirectPackWeightOp::Build(pir::Builder &           builder,   // NOLINT
                                     pir::OperationArgument & argument,  // NOLINT
                                     pir::Value               weight,
                                     int64_t                  nb,
                                     int64_t                  kb,
                                     int64_t                  group) {
    argument.AddInput(weight);

    const auto weight_type = weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(weight_type), true,
                      ::common::errors::InvalidArgument("pd_op.conv1d_direct_pack_weight must be a dense tensor"));
    const auto dims = ::common::vectorize<int64_t>(weight_type.dims());
    PADDLE_ENFORCE_EQ(dims.size(), 3U,
                      ::common::errors::InvalidArgument("conv1d weight must be rank-3 [oc,ic,kw]"));
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("nb must be positive"));
    PADDLE_ENFORCE_GT(kb, 0, ::common::errors::InvalidArgument("kb must be positive"));
    PADDLE_ENFORCE_GT(group, 0, ::common::errors::InvalidArgument("group must be positive"));

    // See Conv2dMmt4dPackWeightOp::Build: dims[0] is the FULL output channel
    // count, dims[1] the PER-GROUP input channel count.
    const int64_t oc = dims[0];
    const int64_t ic = dims[1];
    const int64_t kw = dims[2];
    PADDLE_ENFORCE_EQ(oc % group, 0,
                      ::common::errors::InvalidArgument("conv1d weight oc must divide by the group count"));
    const int64_t ocg = oc / group;
    const int64_t nc  = CeilDiv(ocg, nb);
    const int64_t kc  = CeilDiv(ic, kb);

    // Direct-conv rhs keeps kw as independent sliding dims: kc indexes the
    // INPUT CHANNELS (kc = ceil(ic/kb)), and the KW planes sit between kc
    // and the inner [nb, kb] tile. Inner order is always [nb, kb] (no perm).
    // The leading `group` axis is the per-group block slice (nc/kc per group).
    const std::vector<int64_t> packed_shape = { group, nc, kc, kw, nb, kb };
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), weight_type.dtype(),
                                            ::common::make_ddim(packed_shape), weight_type.data_layout(),
                                            weight_type.lod(), weight_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("group", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), group));
}

int64_t Conv1dDirectPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv1dDirectPackWeightOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t Conv1dDirectPackWeightOp::group() const { return ReadInt64Attr(*operation(), "group"); }

bool Conv1dDirectPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto w = GetSymShape(infer_context, operand_source(0));  // [oc,ic,kw]
    if (w.size() != 3) {
        return false;
    }
    // packed [g,nc,kc,kw,nb,kb]: the group count is the leading axis and
    // nc/kc are PER GROUP -- nc = ceil((oc/g)/nb), kc = ceil(ic/kb) with w[1]
    // already the per-group input channel count.
    const auto ocg = w[0] / SymC(group());
    SetSymShape(infer_context, result(0),
                { SymC(group()), SymCeilDiv(ocg, nb()), SymCeilDiv(w[1], kb()), w[2], SymC(nb()), SymC(kb()) });
    return true;
}

// ---- Conv2dDirectPackWeightOp ----------------------------------------------

void Conv2dDirectPackWeightOp::Build(pir::Builder &           builder,   // NOLINT
                                     pir::OperationArgument & argument,  // NOLINT
                                     pir::Value               weight,
                                     int64_t                  nb,
                                     int64_t                  kb,
                                     int64_t                  group) {
    argument.AddInput(weight);

    const auto weight_type = weight.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(weight_type), true,
                      ::common::errors::InvalidArgument("pd_op.conv2d_direct_pack_weight must be a dense tensor"));
    const auto dims = ::common::vectorize<int64_t>(weight_type.dims());
    PADDLE_ENFORCE_EQ(dims.size(), 4U,
                      ::common::errors::InvalidArgument("conv2d weight must be rank-4 [oc,ic,kh,kw]"));
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("nb must be positive"));
    PADDLE_ENFORCE_GT(kb, 0, ::common::errors::InvalidArgument("kb must be positive"));
    PADDLE_ENFORCE_GT(group, 0, ::common::errors::InvalidArgument("group must be positive"));

    // See Conv2dMmt4dPackWeightOp::Build: dims[0] is the FULL output channel
    // count, dims[1] the PER-GROUP input channel count.
    const int64_t oc = dims[0];
    const int64_t ic = dims[1];
    const int64_t kh = dims[2];
    const int64_t kw = dims[3];
    PADDLE_ENFORCE_EQ(oc % group, 0,
                      ::common::errors::InvalidArgument("conv2d weight oc must divide by the group count"));
    const int64_t ocg = oc / group;
    const int64_t nc  = CeilDiv(ocg, nb);
    const int64_t kc  = CeilDiv(ic, kb);

    // Direct-conv rhs keeps kh/kw as independent sliding dims: kc indexes the
    // INPUT CHANNELS (kc = ceil(ic/kb)), and the [kh, kw] planes sit between kc
    // and the inner [nb, kb] tile. Inner order is always [nb, kb] (no perm).
    // The leading `group` axis is the per-group block slice (nc/kc per group).
    const std::vector<int64_t> packed_shape = { group, nc, kc, kh, kw, nb, kb };
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), weight_type.dtype(),
                                            ::common::make_ddim(packed_shape), weight_type.data_layout(),
                                            weight_type.lod(), weight_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("group", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), group));
}

int64_t Conv2dDirectPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t Conv2dDirectPackWeightOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t Conv2dDirectPackWeightOp::group() const { return ReadInt64Attr(*operation(), "group"); }

bool Conv2dDirectPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto w = GetSymShape(infer_context, operand_source(0));  // [oc,ic,kh,kw]
    if (w.size() != 4) {
        return false;
    }
    // packed [g,nc,kc,kh,kw,nb,kb]: the group count is the leading axis and
    // nc/kc are PER GROUP -- nc = ceil((oc/g)/nb), kc = ceil(ic/kb) with w[1]
    // already the per-group input channel count.
    const auto ocg = w[0] / SymC(group());
    SetSymShape(infer_context, result(0),
                { SymC(group()), SymCeilDiv(ocg, nb()), SymCeilDiv(w[1], kb()), w[2], w[3], SymC(nb()), SymC(kb()) });
    return true;
}

// ---- MatmulMmt4dConstantOp -------------------------------------------------

void MatmulMmt4dConstantOp::Build(pir::Builder &               builder,   // NOLINT
                                  pir::OperationArgument &     argument,  // NOLINT
                                  pir::Value                   lhs,
                                  pir::Value                   packed_rhs,
                                  pir::Value                   bias,
                                  pir::Value                   min,
                                  pir::Value                   max,
                                  pir::Value                   pad,
                                  const std::vector<int64_t> & output_shape,
                                  int64_t                      mb,
                                  int64_t                      nb,
                                  int64_t                      kb,
                                  int64_t                      epilogue,
                                  bool                         transB,
                                  bool                         perm_inner,
                                  pir::Value                   scale,
                                  pir::Value                   col_sum,
                                  pir::Value                   out_zp,
                                  const std::string &          precision,
                                  pir::Type                    output_dtype,
                                  bool                         transA) {
    argument.AddInput(lhs);
    argument.AddInput(packed_rhs);
    // bias / min / max are the three epilogue slots: always present, null when
    // the corresponding post-processing is absent. Float lowering uses the
    // baseline ADD_BIAS|MinMaxClip (136); quantized lowering preserves the
    // complete requant, HP or dequant mask. The pad slot is the reserved
    // window fill-value vector. MatMul has no spatial window, but missing-row
    // feature packing can read the complete rounded K extent.
    argument.AddInput(bias);
    argument.AddInput(min);
    argument.AddInput(max);
    argument.AddInput(pad);
    AddAlgorithmQuantization(argument, lhs, scale, col_sum, out_zp, precision, epilogue, bias);

    const auto lhs_type = lhs.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(lhs_type), true,
                      ::common::errors::InvalidArgument("pd_op.matmul_mmt4d_constant lhs must be a dense tensor"));
    if (!output_dtype) output_dtype = lhs_type.dtype();
    const bool dequant = (epilogue & (SpineEpilogue::kDequant | SpineEpilogue::kHpDequant)) != 0;
    PADDLE_ENFORCE_EQ(dequant ? (precision == "int8" &&
                              (output_dtype.isa<pir::Float16Type>() || output_dtype.isa<pir::Float32Type>())) :
                              output_dtype == lhs_type.dtype(), true,
                      ::common::errors::InvalidArgument("constant MatMul output dtype must agree with its epilogue"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), output_dtype,
                                            ::common::make_ddim(output_shape), lhs_type.data_layout(), lhs_type.lod(),
                                            lhs_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("mb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), mb));
    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("epilogue", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), epilogue));
    if (transA) argument.AddAttribute("transA", ::pir::BoolAttribute::get(builder.ir_context(), true));
    argument.AddAttribute("transB", ::pir::BoolAttribute::get(::pir::IrContext::Instance(), transB));
    argument.AddAttribute("perm_inner", ::pir::BoolAttribute::get(::pir::IrContext::Instance(), perm_inner));
}

std::string MatmulMmt4dConstantOp::precision() const {
    return ReadStrAttr(*operation(), "precision");
}

int64_t MatmulMmt4dConstantOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t MatmulMmt4dConstantOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t MatmulMmt4dConstantOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t MatmulMmt4dConstantOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
bool    MatmulMmt4dConstantOp::transB() const { return ReadBoolAttr(*operation(), "transB"); }
bool    MatmulMmt4dConstantOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }

bool MatmulMmt4dConstantOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    auto x = GetSymShape(infer_context, operand_source(0));
    if (x.size() < 2) return false;
    const auto trans_a = operation()->attribute<pir::BoolAttribute>("transA");
    if (trans_a && trans_a.data()) std::iter_swap(x.end() - 2, x.end() - 1);
    const auto weight = ReadInt64Array(operation()->attributes(), "logical_weight_shape");
    if (weight.empty()) {
        // Packed nc * nb includes a possible tail. Only the originally
        // declared logical N is fixed when the older IR omits its RHS shape.
        const auto type = result(0).type().cast<DenseTensorType>();
        if (type.dims().size() < 2) return false;
        x.back() = SymC(type.dims()[type.dims().size() - 1]);
    } else {
        if (weight.size() != 2) return false;
        x.back() = SymC(weight[transB() ? 0 : 1]);
    }
    SetSymShape(infer_context, result(0), x);
    return true;
}

// ---- MatmulMmt4dConstantWithBinaryOp ---------------------------------------

void MatmulMmt4dConstantWithBinaryOp::Build(pir::Builder &                  builder,
                                            pir::OperationArgument &        argument,
                                            const std::vector<pir::Value> & operands,
                                            const pir::AttributeMap &       attributes,
                                            pir::Type                       result_type) {
    const auto output = result_type.dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(output && output.dims().size() >= 2, true,
                      ::common::errors::InvalidArgument("MatMul Add output rank must be >= 2"));
    BuildMmt4dAdd<MatmulMmt4dConstantWithBinaryOp>(argument, operands, attributes, result_type);
    (void) builder;
}

std::string MatmulMmt4dConstantWithBinaryOp::precision() const { return ReadStrAttr(*operation(), "precision"); }
std::string MatmulMmt4dConstantWithBinaryOp::binary_type() const { return ReadStrAttr(*operation(), "binary_type"); }
int64_t     MatmulMmt4dConstantWithBinaryOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t     MatmulMmt4dConstantWithBinaryOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t     MatmulMmt4dConstantWithBinaryOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t     MatmulMmt4dConstantWithBinaryOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
bool        MatmulMmt4dConstantWithBinaryOp::transB() const { return ReadBoolAttr(*operation(), "transB"); }
bool        MatmulMmt4dConstantWithBinaryOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }

bool MatmulMmt4dConstantWithBinaryOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    auto x = GetSymShape(infer_context, operand_source(0));
    if (x.size() < 2) return false;
    const auto trans_a = operation()->attribute<pir::BoolAttribute>("transA");
    if (trans_a && trans_a.data()) std::iter_swap(x.end() - 2, x.end() - 1);
    const auto weight = ReadInt64Array(operation()->attributes(), "logical_weight_shape");
    if (weight.empty()) {
        const auto type = result(0).type().cast<DenseTensorType>();
        if (type.dims().size() < 2) return false;
        x.back() = SymC(type.dims()[type.dims().size() - 1]);
    } else {
        if (weight.size() != 2) return false;
        x.back() = SymC(weight[transB() ? 0 : 1]);
    }
    SetSymShape(infer_context, result(0), x);
    return true;
}

// ---- MatmulMmt4dOp ---------------------------------------------------------

void MatmulMmt4dOp::Build(pir::Builder &               builder,   // NOLINT
                          pir::OperationArgument &     argument,  // NOLINT
                          pir::Value                   lhs,
                          pir::Value                   rhs,
                          pir::Value                   bias,
                          int64_t                      mb,
                          int64_t                      nb,
                          int64_t                      kb,
                          bool                         transA,
                          bool                         transB,
                          bool                         perm_inner,
                          int64_t                      epilogue,
                          pir::Value                   feature_scale,
                          pir::Value                   feature_zp,
                          pir::Value                   weight_scale,
                          pir::Value                   weight_zp,
                          pir::Value                   out_scale,
                          pir::Value                   out_zp,
                          const std::string &          precision,
                          pir::Type                    output_dtype) {
    PADDLE_ENFORCE_EQ(precision == "float" || precision == "int8", true,
                      ::common::errors::InvalidArgument("matmul_mmt4d precision must be float or int8"));
    const bool dequant = (epilogue & SpineEpilogue::kDequant) != 0;
    const bool encoded = feature_scale && feature_zp && weight_scale && weight_zp &&
                         (dequant ? !out_scale && !out_zp : out_scale && out_zp);
    PADDLE_ENFORCE_EQ(precision == "int8" ? encoded : !(feature_scale || feature_zp || weight_scale || weight_zp || out_scale || out_zp), true,
                      ::common::errors::InvalidArgument("matmul_mmt4d encodings must match precision"));
    // The operand contract is pd_op.matmul's, verbatim: the same nine slots in
    // the same order, so the QDQ normalization and every reader of a matmul's
    // operands keep working on this op unchanged.
    argument.AddInput(lhs);
    argument.AddInput(rhs);
    argument.AddInput(bias);
    argument.AddInput(feature_scale);
    argument.AddInput(feature_zp);
    argument.AddInput(weight_scale);
    argument.AddInput(weight_zp);
    argument.AddInput(out_scale);
    argument.AddInput(out_zp);

    const auto lhs_type = lhs.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(lhs_type), true,
                      ::common::errors::InvalidArgument("pd_op.matmul_mmt4d lhs must be a dense tensor"));
    const auto rhs_type = rhs.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(rhs_type), true,
                      ::common::errors::InvalidArgument("pd_op.matmul_mmt4d rhs must be a dense tensor"));
    const auto lhs_dims = ::common::vectorize(lhs_type.dims());
    const auto rhs_dims = ::common::vectorize(rhs_type.dims());
    PADDLE_ENFORCE_GE(lhs_dims.size(), 2U,
                      ::common::errors::InvalidArgument("pd_op.matmul_mmt4d lhs must have at least two axes"));
    PADDLE_ENFORCE_GE(rhs_dims.size(), 2U,
                      ::common::errors::InvalidArgument("pd_op.matmul_mmt4d rhs must have at least two axes"));
    const auto ka = lhs_dims[lhs_dims.size() - (transA ? 2 : 1)];
    const auto kb_logical = rhs_dims[rhs_dims.size() - (transB ? 1 : 2)];
    PADDLE_ENFORCE_EQ(ka < 0 || kb_logical < 0 || ka == kb_logical, true,
                      ::common::errors::InvalidArgument("matmul_mmt4d contraction dimensions differ"));
    const auto batch_rank = std::max(lhs_dims.size(), rhs_dims.size()) - 2;
    std::vector<int64_t> output_shape(batch_rank, 1);
    for (size_t rev = 0; rev < batch_rank; ++rev) {
        const auto a = rev + 2 < lhs_dims.size() ? lhs_dims[lhs_dims.size()-3-rev] : 1;
        const auto b = rev + 2 < rhs_dims.size() ? rhs_dims[rhs_dims.size()-3-rev] : 1;
        PADDLE_ENFORCE_EQ(a < 0 || b < 0 || a == b || a == 1 || b == 1, true,
                          ::common::errors::InvalidArgument("matmul_mmt4d batch dimensions are not broadcastable"));
        output_shape[batch_rank-1-rev] = a == 1 ? b : b == 1 || a == b ? a : -1;
    }
    output_shape.push_back(lhs_dims[lhs_dims.size() - (transA ? 1 : 2)]);
    output_shape.push_back(rhs_dims[rhs_dims.size() - (transB ? 2 : 1)]);
    if (!output_dtype) output_dtype = lhs_type.dtype();
    PADDLE_ENFORCE_EQ(dequant ? (precision == "int8" &&
                                (output_dtype.isa<pir::Float16Type>() || output_dtype.isa<pir::Float32Type>())) :
                               output_dtype == lhs_type.dtype(), true,
                      ::common::errors::InvalidArgument("runtime MatMul output dtype must agree with its epilogue"));
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), output_dtype,
                                            ::common::make_ddim(output_shape), lhs_type.data_layout(), lhs_type.lod(),
                                            lhs_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("mb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), mb));
    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("transA", ::pir::BoolAttribute::get(::pir::IrContext::Instance(), transA));
    argument.AddAttribute("transB", ::pir::BoolAttribute::get(::pir::IrContext::Instance(), transB));
    argument.AddAttribute("perm_inner", ::pir::BoolAttribute::get(::pir::IrContext::Instance(), perm_inner));
    argument.AddAttribute("epilogue", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), epilogue));
    argument.AddAttribute("precision", ::pir::StrAttribute::get(::pir::IrContext::Instance(), precision));
}

std::string MatmulMmt4dOp::precision() const { return ReadStrAttr(*operation(), "precision"); }

int64_t MatmulMmt4dOp::mb() const { return ReadInt64Attr(*operation(), "mb"); }
int64_t MatmulMmt4dOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t MatmulMmt4dOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
int64_t MatmulMmt4dOp::epilogue() const { return ReadInt64Attr(*operation(), "epilogue"); }
bool    MatmulMmt4dOp::transA() const { return ReadBoolAttr(*operation(), "transA"); }
bool    MatmulMmt4dOp::transB() const { return ReadBoolAttr(*operation(), "transB"); }
bool    MatmulMmt4dOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }

bool MatmulMmt4dOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto x = GetSymShape(infer_context, operand_source(0));
    const auto y = GetSymShape(infer_context, operand_source(1));
    if (x.size() < 2 || y.size() < 2) return false;
    symbol::DimExprBuilder builder;
    const auto batch_rank = std::max(x.size(), y.size()) - 2;
    std::vector<symbol::DimExpr> shape(batch_rank, symbol::DimExpr(int64_t(1)));
    for (size_t rev = 0; rev < batch_rank; ++rev) {
        const auto a = rev + 2 < x.size() ? x[x.size()-3-rev] : symbol::DimExpr(int64_t(1));
        const auto b = rev + 2 < y.size() ? y[y.size()-3-rev] : symbol::DimExpr(int64_t(1));
        shape[batch_rank-1-rev] = builder.Broadcast(a, b);
    }
    shape.push_back(x[x.size() - (transA() ? 1 : 2)]);
    shape.push_back(y[y.size() - (transB() ? 2 : 1)]);
    SetSymShape(infer_context, result(0), shape);
    return true;
}

// ---- MatmulMmt4dPackWeightOp -----------------------------------------------

void MatmulMmt4dPackWeightOp::Build(pir::Builder &           builder,   // NOLINT
                                    pir::OperationArgument & argument,  // NOLINT
                                    pir::Value               rhs,
                                    int64_t                  nb,
                                    int64_t                  kb,
                                    bool                     transB,
                                    bool                     perm_inner) {
    argument.AddInput(rhs);

    const auto rhs_type = rhs.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(rhs_type), true,
                      ::common::errors::InvalidArgument("pd_op.matmul_mmt4d_pack_weight must be a dense tensor"));
    const auto dims = ::common::vectorize<int64_t>(rhs_type.dims());
    PADDLE_ENFORCE_EQ(dims.size(), 2U,
                      ::common::errors::InvalidArgument("matmul rhs must be rank-2 [k,n] or [n,k]"));
    PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("nb must be positive"));
    PADDLE_ENFORCE_GT(kb, 0, ::common::errors::InvalidArgument("kb must be positive"));

    const int64_t d0 = dims[0];
    const int64_t d1 = dims[1];
    // RHS is [k, n] without transB and [n, k] with it. The packed layout keeps
    // [nc, kc, nb, kb] with nc over the N axis and kc over the K axis.
    const int64_t k = transB ? d1 : d0;
    const int64_t n = transB ? d0 : d1;
    const int64_t nc = CeilDiv(n, nb);
    const int64_t kc = CeilDiv(k, kb);

    // The inner block pair follows `perm_inner`: [nb,kb] feeds spe_mmt4d, while
    // [kb,nb] feeds spe_mmt4d_transb. Element count is identical either way.
    const std::vector<int64_t> packed_dims =
        perm_inner ? std::vector<int64_t>{ nc, kc, kb, nb } : std::vector<int64_t>{ nc, kc, nb, kb };
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), rhs_type.dtype(),
                                            ::common::make_ddim(packed_dims), rhs_type.data_layout(),
                                            rhs_type.lod(), rhs_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("nb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), nb));
    argument.AddAttribute("kb", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), kb));
    argument.AddAttribute("transB", ::pir::BoolAttribute::get(::pir::IrContext::Instance(), transB));
    argument.AddAttribute("perm_inner", ::pir::BoolAttribute::get(::pir::IrContext::Instance(), perm_inner));
}

int64_t MatmulMmt4dPackWeightOp::nb() const { return ReadInt64Attr(*operation(), "nb"); }
int64_t MatmulMmt4dPackWeightOp::kb() const { return ReadInt64Attr(*operation(), "kb"); }
bool    MatmulMmt4dPackWeightOp::transB() const { return ReadBoolAttr(*operation(), "transB"); }
bool    MatmulMmt4dPackWeightOp::perm_inner() const { return ReadBoolAttr(*operation(), "perm_inner"); }

bool MatmulMmt4dPackWeightOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto r = GetSymShape(infer_context, operand_source(0));  // [k,n] or [n,k] (transB)
    if (r.size() != 2) {
        return false;
    }
    const symbol::DimExpr k = transB() ? r[1] : r[0];
    const symbol::DimExpr n = transB() ? r[0] : r[1];
    // packed [nc,kc,nb,kb] (or [nc,kc,kb,nb] when perm_inner):
    // nc = ceil(n/nb), kc = ceil(k/kb).
    if (perm_inner()) {
        SetSymShape(infer_context, result(0), { SymCeilDiv(n, nb()), SymCeilDiv(k, kb()), SymC(kb()), SymC(nb()) });
    } else {
        SetSymShape(infer_context, result(0), { SymCeilDiv(n, nb()), SymCeilDiv(k, kb()), SymC(nb()), SymC(kb()) });
    }
    return true;
}

// ---- SEModuleOp ------------------------------------------------------------

void SEModuleOp::Build(pir::Builder &           builder,   // NOLINT
                       pir::OperationArgument & argument,  // NOLINT
                       pir::Value               input,
                       pir::Value               w0,
                       pir::Value               b0,
                       pir::Value               w1,
                       pir::Value               b1,
                       const std::string &      data_format,
                       int64_t                  c0,
                       int64_t                  c1,
                       pir::Value               feature_scale,
                       pir::Value               feature_zp,
                       pir::Value               gate_scale,
                       pir::Value               gate_zp,
                       pir::Value               out_scale,
                       pir::Value               out_zp,
                       const std::string &      precision,
                       const std::string &      activation0,
                       const std::string &      activation1) {
    for (const auto & activation : { activation0, activation1 }) {
        PADDLE_ENFORCE_EQ(activation == "relu" || activation == "swish" || activation == "sigmoid", true,
                          ::common::errors::InvalidArgument("SE activation must be relu, swish or sigmoid"));
    }
    argument.AddAttribute("activation0", ::pir::StrAttribute::get(builder.ir_context(), activation0));
    argument.AddAttribute("activation1", ::pir::StrAttribute::get(builder.ir_context(), activation1));
    argument.AddInput(input);
    argument.AddInput(w0);
    argument.AddInput(b0);
    argument.AddInput(w1);
    argument.AddInput(b1);

    argument.AddInputs({ feature_scale, feature_zp, gate_scale, gate_zp, out_scale, out_zp });
    PADDLE_ENFORCE_EQ(precision == "float" || precision == "int8", true,
                      ::common::errors::InvalidArgument("SE precision must be float or int8"));
    argument.AddAttribute("precision", ::pir::StrAttribute::get(builder.ir_context(), precision));

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("pd_op.se_module input must be a dense tensor"));
    if (precision == "int8") {
        PADDLE_ENFORCE_EQ(input_type.dtype().isa<::pir::Int8Type>(), true,
                          ::common::errors::InvalidArgument("int8 SE feature must use i8 storage"));
        for (auto weight : { w0, w1 }) {
            auto type = weight.type().dyn_cast<DenseTensorType>();
            PADDLE_ENFORCE_EQ(type && type.dtype().isa<::pir::Float16Type>(), true,
                              ::common::errors::InvalidArgument("int8 SE weights must be dequantized to fp16"));
        }
        for (auto parameter : { feature_scale, feature_zp, gate_scale, gate_zp, out_scale, out_zp }) {
            PADDLE_ENFORCE_EQ(static_cast<bool>(parameter), true,
                              ::common::errors::InvalidArgument("int8 SE requires feature/gate/output encodings"));
        }
        for (auto scale : { feature_scale, gate_scale, out_scale }) {
            const auto type = scale.type().dyn_cast<DenseTensorType>();
            PADDLE_ENFORCE_EQ(type && type.dtype().isa<::pir::Float32Type>(), true,
                              ::common::errors::InvalidArgument("int8 SE scales must use f32 storage"));
        }
        for (auto zp : { feature_zp, gate_zp, out_zp }) {
            const auto type = zp.type().dyn_cast<DenseTensorType>();
            PADDLE_ENFORCE_EQ(type && type.dtype().isa<::pir::Int8Type>(), true,
                              ::common::errors::InvalidArgument("int8 SE zero points must use i8 storage"));
        }
        for (auto bias : { b0, b1 }) {
            if (bias) {
                const auto type = bias.type().dyn_cast<DenseTensorType>();
                PADDLE_ENFORCE_EQ(type && type.dtype().isa<::pir::Float32Type>(), true,
                                  ::common::errors::InvalidArgument("int8 SE biases must use real-domain f32 storage"));
            }
        }
    } else {
        for (auto parameter : { feature_scale, feature_zp, gate_scale, gate_zp, out_scale, out_zp }) {
            PADDLE_ENFORCE_EQ(static_cast<bool>(parameter), false,
                              ::common::errors::InvalidArgument("float SE must not carry quantization parameters"));
        }
    }
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), input_type.dtype(), input_type.dims(),
                                            input_type.data_layout(), input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("data_format", ::pir::StrAttribute::get(::pir::IrContext::Instance(), data_format));
    argument.AddAttribute("c0", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), c0));
    argument.AddAttribute("c1", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), c1));
}

namespace {
std::string ReadSEActivation(const ::pir::Operation & op, const char * name, const char * fallback) {
    const auto value = op.attribute(name) ? ReadStrAttr(op, name) : std::string(fallback);
    PADDLE_ENFORCE_EQ(value == "relu" || value == "swish" || value == "sigmoid", true,
                      ::common::errors::InvalidArgument("SE activation must be relu, swish or sigmoid"));
    return value;
}
}  // namespace

std::string SEModuleOp::activation0() const { return ReadSEActivation(*operation(), "activation0", "swish"); }
std::string SEModuleOp::activation1() const { return ReadSEActivation(*operation(), "activation1", "sigmoid"); }

std::string SEModuleOp::data_format() const { return ReadStrAttr(*operation(), "data_format"); }
int64_t     SEModuleOp::c0() const { return ReadInt64Attr(*operation(), "c0"); }
int64_t     SEModuleOp::c1() const { return ReadInt64Attr(*operation(), "c1"); }

bool SEModuleOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto x = GetSymShape(infer_context, operand_source(0));
    if (x.size() != 4) {
        return false;
    }
    // The SE module preserves logical shape, including a symbolic batch.
    SetSymShape(infer_context, result(0), x);
    return true;
}

// ---- CopyOp ----------------------------------------------------------------

void CopyOp::Build(pir::Builder &           builder,   // NOLINT
                   pir::OperationArgument & argument,  // NOLINT
                   pir::Value               input) {
    argument.AddInput(input);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("pd_op.copy input must be a dense tensor"));
    // Shape- and dtype-preserving: the copy is a pure data movement.
    argument.AddOutput(input_type);
}

bool CopyOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    // Copy is identity: the output mirrors the input's symbolic shape exactly.
    const auto input = operand_source(0);
    if (!infer_context->HasShapeOrDataForValue(input)) infer_context->SetSymbolForValueByStaticShape(input);
    infer_context->SetShapeOrDataForValue(result(0), infer_context->GetShapeOrDataForValue(input));
    return true;
}

// ---- PermuteExpandSingleAxisOp ----------------------------------------------

void PermuteExpandSingleAxisOp::Build(pir::Builder &               builder,   // NOLINT
                                      pir::OperationArgument &     argument,  // NOLINT
                                      pir::Value                   input,
                                      pir::Value                   fill,
                                      int64_t                      from,
                                      int64_t                      to,
                                      const std::vector<int64_t> & paddings,
                                      int64_t                      channel_align,
                                      const std::string &          precision) {
    argument.AddInput(input);
    argument.AddInput(fill);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument(
                          "pd_op.permute_expand_single_axis input must be a dense tensor"));
    PADDLE_ENFORCE_EQ(paddings.size(), 4U,
                      ::common::errors::InvalidArgument("permute_expand paddings must be [top,left,bottom,right]"));
    PADDLE_ENFORCE_GT(channel_align, 0,
                      ::common::errors::InvalidArgument("permute_expand channel_align must be positive"));
    const std::vector<int64_t> dims = ::common::vectorize<int64_t>(input_type.dims());
    std::vector<int64_t>       out_dims = MoveAxis(dims, from, to);
    PADDLE_ENFORCE_EQ(out_dims.size(), 4U,
                      ::common::errors::InvalidArgument("permute_expand requires a rank-4 moved shape"));
    // The moved layout is NHWC, so the pads act on axes 1 (H) and 2 (W).
    out_dims[1] += paddings[0] + paddings[2];
    out_dims[2] += paddings[1] + paddings[3];
    out_dims[3] = ((out_dims[3] + channel_align - 1) / channel_align) * channel_align;
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), input_type.dtype(),
                                            ::common::make_ddim(out_dims), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("from", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), from));
    argument.AddAttribute("to", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), to));
    argument.AddAttribute("paddings", MakeInt64Array(paddings));
    argument.AddAttribute("channel_align", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), channel_align));
    argument.AddAttribute("precision", ::pir::StrAttribute::get(::pir::IrContext::Instance(), precision));
}

int64_t PermuteExpandSingleAxisOp::from() const { return ReadInt64Attr(*operation(), "from"); }
int64_t PermuteExpandSingleAxisOp::to() const { return ReadInt64Attr(*operation(), "to"); }
std::vector<int64_t> PermuteExpandSingleAxisOp::paddings() const {
    return ReadInt64Array(*operation(), "paddings");
}
int64_t PermuteExpandSingleAxisOp::channel_align() const {
    return ReadInt64Attr(*operation(), "channel_align");
}
std::string PermuteExpandSingleAxisOp::precision() const { return ReadStrAttr(*operation(), "precision"); }

bool PermuteExpandSingleAxisOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto x = GetSymShape(infer_context, operand_source(0));
    if (x.size() != 4) {
        return false;
    }
    auto moved = MoveAxis(x, from(), to());
    const auto pads = paddings();
    moved[1] = moved[1] + SymC(pads[0] + pads[2]);
    moved[2] = moved[2] + SymC(pads[1] + pads[3]);
    // align_up(c, channel_align) == ((c + a - 1) / a) * a
    moved[3] = ((moved[3] + SymC(channel_align() - 1)) / SymC(channel_align())) * SymC(channel_align());
    SetSymShape(infer_context, result(0), moved);
    return true;
}

// ---- PermuteSingleAxisOp ----------------------------------------------------

void PermuteSingleAxisOp::Build(pir::Builder &           builder,   // NOLINT
                                pir::OperationArgument & argument,  // NOLINT
                                pir::Value               input,
                                int64_t                  from,
                                int64_t                  to) {
    argument.AddInput(input);

    const auto input_type = input.type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_type), true,
                      ::common::errors::InvalidArgument("pd_op.permute_single_axis input must be a dense tensor"));
    const std::vector<int64_t> dims      = ::common::vectorize<int64_t>(input_type.dims());
    const std::vector<int64_t> out_dims  = MoveAxis(dims, from, to);
    auto output_type = DenseTensorType::get(::pir::IrContext::Instance(), input_type.dtype(),
                                            ::common::make_ddim(out_dims), input_type.data_layout(),
                                            input_type.lod(), input_type.offset());
    argument.AddOutput(output_type);

    argument.AddAttribute("from", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), from));
    argument.AddAttribute("to", ::pir::Int64Attribute::get(::pir::IrContext::Instance(), to));
}

std::vector<pir::Type> PermuteSingleAxisOp::InferMeta(const std::vector<pir::Value> & inputs,
                                                     pir::AttributeMap * attrs) {
    const auto type = inputs.at(0).type().dyn_cast<DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(type), true,
                      ::common::errors::InvalidArgument("pd_op.permute_single_axis input must be a dense tensor"));
    const auto from = attrs->at("from").dyn_cast<pir::Int64Attribute>().data();
    const auto to = attrs->at("to").dyn_cast<pir::Int64Attribute>().data();
    const auto dims = MoveAxis(::common::vectorize<int64_t>(type.dims()), from, to);
    return { DenseTensorType::get(pir::IrContext::Instance(), type.dtype(), ::common::make_ddim(dims),
                                  type.data_layout(), type.lod(), type.offset()) };
}

int64_t PermuteSingleAxisOp::from() const { return ReadInt64Attr(*operation(), "from"); }
int64_t PermuteSingleAxisOp::to() const { return ReadInt64Attr(*operation(), "to"); }

bool PermuteSingleAxisOp::InferSymbolicShape(pir::InferSymbolicShapeContext * infer_context) {
    const auto x = GetSymShape(infer_context, operand_source(0));
    SetSymShape(infer_context, result(0), MoveAxis(x, from(), to()));
    return true;
}

}  // namespace paddle::dialect

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::ParallelDispatchOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::ExtractTensorOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::InsertTensorOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::ModuleInitOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dIm2colMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv3dIm2colMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dIm2colMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dTransposeMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dTransposeSubpixelMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dTransposeSubpixelMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dTransposeMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv3dTransposeMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dTransposeMmt4dPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dTransposeSubpixelPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dTransposeSubpixelPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dTransposeMmt4dPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv3dTransposeMmt4dPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dExpandIm2colMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dDirectOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dDirectOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dDwOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dDwPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dGdwOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dGdwPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Pool2DAvgOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Pool2DMaxOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::PoolNdGlobalAvgOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::PoolNdGlobalMaxOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dMmt4dPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv3dMmt4dPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dMmt4dPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv1dDirectPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Conv2dDirectPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::MatmulMmt4dConstantOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::MatmulMmt4dConstantWithBinaryOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::MatmulMmt4dOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::MatmulMmt4dPackWeightOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::SEModuleOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::CopyOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::PermuteSingleAxisOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::PermuteExpandSingleAxisOp)

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::ColScaleOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::ColSumOp)
IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::ColSumColScaleHpOp)

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Pool1DAvgOp)

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Pool1DMaxOp)

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Pool3DAvgOp)

IR_DEFINE_EXPLICIT_TYPE_ID(paddle::dialect::Pool3DMaxOp)
