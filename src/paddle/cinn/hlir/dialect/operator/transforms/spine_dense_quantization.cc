// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_dense_quantization.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include <algorithm>

namespace cinn::dialect::ir {
namespace {
using namespace ::paddle::dialect;

bool Scalar(::pir::Value value, ::pir::Type dtype) {
    if (!value || ::pir::ValueDtype(value) != dtype) {
        return false;
    }
    const auto dims = ::pir::ValueDims(value);
    return std::all_of(dims.begin(), dims.end(), [](int64_t d) { return d == 1; });
}

bool IsOne(::pir::Value value, const ::pir::TensorDataContext & constants) {
    auto data = constants.Read(value);
    if (data.size() == 1) {
        return data[0] == 1;
    }
    const auto literal = ReadAssignValueSplat(value);
    return literal && literal->to<double>() == 1.0 && ::pir::ValueDtype(value).isa<::pir::Float32Type>() &&
           Scalar(value, ::pir::ValueDtype(value));
}

::pir::Operation * HpPreparation(::pir::Operation * op) {
    auto * producer = op->operand_source(6) ? op->operand_source(6).defining_op() : nullptr;
    if (!producer || !producer->isa<ColSumColScaleHpOp>() || producer->num_operands() != 7 ||
        producer->num_results() != 2 || op->operand_source(2) != producer->result(0) ||
        op->operand_source(6) != producer->result(1) || op->operand_source(1) != producer->operand_source(0)) {
        return nullptr;
    }
    return producer;
}

bool QuantizedAlgorithm(::pir::Operation * op) {
    if (!op || op->num_operands() != 9 || op->num_results() != 1 ||
        (op->name().rfind("pd_op.conv", 0) != 0 && !op->isa<MatmulMmt4dConstantOp>()) || !op->operand_source(0) ||
        !::pir::ValueDtype(op->result(0)).isa<::pir::Int8Type>()) {
        return false;
    }
    const auto precision = op->attribute<::pir::StrAttribute>("precision");
    return precision && precision.AsString() == "int8";
}
}  // namespace

std::optional<DenseOutputEncoding> ReadDenseOutputEncoding(::pir::Operation *                 op,
                                                           const ::pir::TensorDataContext & constants) {
    (void) constants;
    if (!QuantizedAlgorithm(op)) {
        return {};
    }
    DenseOutputEncoding result;
    if (::pir::IntAttr(op, "epilogue") & SpineEpilogue::kHpAddBias) {
        auto * hp = HpPreparation(op);
        if (!hp) {
            return {};
        }
        result = { hp->operand_source(4), hp->operand_source(6) };
    } else {
        auto * scale = op->operand_source(6) ? op->operand_source(6).defining_op() : nullptr;
        if (!scale || !scale->isa<ColScaleOp>() || scale->num_operands() != 3 || scale->num_results() != 1 ||
            scale->result(0) != op->operand_source(6)) {
            return {};
        }
        result = { scale->operand_source(2), op->operand_source(8) };
    }
    if (!Scalar(result.scale, ::pir::Float32Type::get(op->ir_context())) ||
        !Scalar(result.zero_point, ::pir::Int8Type::get(op->ir_context()))) {
        return {};
    }
    return result;
}

std::optional<QuantizedDenseRecipe> ReadQuantizedConvRecipe(::pir::Operation *                 op,
                                                            const ::pir::TensorDataContext & constants) {
    const auto encoding = ReadDenseOutputEncoding(op, constants);
    if (!encoding || !op->isa<Conv2dIm2colMmt4dOp>()) {
        return {};
    }
    auto * pack = op->operand_source(1).defining_op();
    if (!pack || !pack->isa<Conv2dMmt4dPackWeightOp>() || pack->num_operands() != 1 || pack->num_results() != 1 ||
        pack->result(0) != op->operand_source(1) || ::pir::IntAttr(pack, "nb") != ::pir::IntAttr(op, "nb") ||
        ::pir::IntAttr(pack, "kb") != ::pir::IntAttr(op, "kb") || ::pir::IntAttr(pack, "group", 1) != 1 ||
        !constants.IsInitializer(pack->operand_source(0))) {
        return {};
    }
    QuantizedDenseRecipe recipe;
    recipe.packed_weight  = op->operand_source(1);
    recipe.logical_weight = pack->operand_source(0);
    recipe.output_scale   = encoding->scale;
    recipe.output_zero    = encoding->zero_point;
    recipe.channels       = ::pir::IntAttr(op, "output_channels");
    recipe.weight_format  = "nc_kc_nb_kb";
    if (auto * hp = HpPreparation(op)) {
        if (::pir::IntAttr(hp, "channels") != recipe.channels ||
            hp->attribute<::pir::StrAttribute>("weight_format").AsString() != recipe.weight_format) {
            return {};
        }
        recipe.bias          = hp->operand_source(1);
        recipe.feature_scale = hp->operand_source(2);
        recipe.weight_scale  = hp->operand_source(3);
        recipe.feature_zero  = hp->operand_source(5);
    } else {
        auto * scale = op->operand_source(6).defining_op();
        auto * sum   = op->operand_source(7) ? op->operand_source(7).defining_op() : nullptr;
        if (!sum || !sum->isa<ColSumOp>() || sum->num_operands() != 2 ||
            sum->operand_source(0) != recipe.packed_weight ||
            sum->attribute<::pir::StrAttribute>("weight_format").AsString() != recipe.weight_format ||
            ::pir::IntAttr(scale, "channels") != recipe.channels) {
            return {};
        }
        recipe.feature_scale = scale->operand_source(0);
        recipe.weight_scale  = scale->operand_source(1);
        recipe.feature_zero  = sum->operand_source(1);
        auto * bias          = op->operand_source(2) ? op->operand_source(2).defining_op() : nullptr;
        if (bias && bias->isa<ColScaleOp>() && bias->num_operands() == 3 &&
            bias->operand_source(2) == recipe.output_scale && IsOne(bias->operand_source(0), constants) &&
            ::pir::IntAttr(bias, "channels") == recipe.channels) {
            recipe.bias = bias->operand_source(1);
        } else if (const auto literal = ReadAssignValueSplat(op->operand_source(2));
                   literal && literal->to<double>() == 0.0) {
            recipe.bias = op->operand_source(2);
        } else {
            return {};
        }
    }
    const auto weight_shape = ::pir::ValueDims(recipe.logical_weight);
    if (recipe.channels <= 0 || weight_shape.size() != 4 || weight_shape[0] != recipe.channels || !recipe.bias ||
        !::pir::ValueDtype(recipe.bias).isa<::pir::Float32Type>() ||
        ::pir::ValueDims(recipe.bias) != std::vector<int64_t>{ recipe.channels } ||
        !Scalar(recipe.feature_scale, ::pir::Float32Type::get(op->ir_context())) ||
        !Scalar(recipe.feature_zero, ::pir::Int8Type::get(op->ir_context()))) {
        return {};
    }
    return recipe;
}

std::optional<QuantizedDenseRecipe> ReadQuantizedMatmulRecipe(::pir::Operation *                 op,
                                                              const ::pir::TensorDataContext & constants) {
    const auto encoding = ReadDenseOutputEncoding(op, constants);
    if (!encoding || !op->isa<MatmulMmt4dConstantOp>()) {
        return {};
    }
    const auto mm      = op->dyn_cast<MatmulMmt4dConstantOp>();
    auto *     pack    = op->operand_source(1).defining_op();
    const auto pack_op = pack ? pack->dyn_cast<MatmulMmt4dPackWeightOp>() : MatmulMmt4dPackWeightOp();
    if (!pack_op || pack->num_operands() != 1 || pack->num_results() != 1 ||
        pack->result(0) != op->operand_source(1) || pack_op.nb() != mm.nb() || pack_op.kb() != mm.kb() ||
        pack_op.transB() != mm.transB() || pack_op.perm_inner() || !constants.IsInitializer(pack->operand_source(0))) {
        return {};
    }
    const auto weight_shape = ::pir::ValueDims(pack->operand_source(0));
    if (weight_shape.size() != 2) {
        return {};
    }
    const int64_t channels = weight_shape[mm.transB() ? 0 : 1];
    if (channels <= 0) {
        return {};
    }
    QuantizedDenseRecipe recipe;
    recipe.packed_weight  = op->operand_source(1);
    recipe.logical_weight = pack->operand_source(0);
    recipe.output_scale   = encoding->scale;
    recipe.output_zero    = encoding->zero_point;
    recipe.channels       = channels;
    recipe.weight_format  = "nc_kc_nb_kb";
    if (auto * hp = HpPreparation(op)) {
        if (::pir::IntAttr(hp, "channels") != recipe.channels ||
            hp->attribute<::pir::StrAttribute>("weight_format").AsString() != recipe.weight_format) {
            return {};
        }
        recipe.bias          = hp->operand_source(1);
        recipe.feature_scale = hp->operand_source(2);
        recipe.weight_scale  = hp->operand_source(3);
        recipe.feature_zero  = hp->operand_source(5);
    } else {
        auto * scale = op->operand_source(6).defining_op();
        auto * sum   = op->operand_source(7) ? op->operand_source(7).defining_op() : nullptr;
        if (!sum || !sum->isa<ColSumOp>() || sum->num_operands() != 2 ||
            sum->operand_source(0) != recipe.packed_weight ||
            sum->attribute<::pir::StrAttribute>("weight_format").AsString() != recipe.weight_format ||
            ::pir::IntAttr(scale, "channels") != recipe.channels) {
            return {};
        }
        recipe.feature_scale = scale->operand_source(0);
        recipe.weight_scale  = scale->operand_source(1);
        recipe.feature_zero  = sum->operand_source(1);
        if (!op->operand_source(2)) {
            recipe.bias = ::pir::Value{};
        } else {
            auto * bias = op->operand_source(2).defining_op();
            if (bias && bias->isa<ColScaleOp>() && bias->num_operands() == 3 &&
                bias->operand_source(2) == recipe.output_scale && IsOne(bias->operand_source(0), constants) &&
                ::pir::IntAttr(bias, "channels") == recipe.channels) {
                recipe.bias = bias->operand_source(1);
            } else if (const auto literal = ReadAssignValueSplat(op->operand_source(2));
                       literal && literal->to<double>() == 0.0) {
                recipe.bias = op->operand_source(2);
            } else {
                return {};
            }
        }
    }
    if ((recipe.bias && (!::pir::ValueDtype(recipe.bias).isa<::pir::Float32Type>() ||
                         ::pir::ValueDims(recipe.bias) != std::vector<int64_t>{ recipe.channels })) ||
        !Scalar(recipe.feature_scale, ::pir::Float32Type::get(op->ir_context())) ||
        !Scalar(recipe.feature_zero, ::pir::Int8Type::get(op->ir_context()))) {
        return {};
    }
    return recipe;
}

::pir::Value BuildColSum(::pir::Builder &    builder,
                         ::pir::Value        packed_weight,
                         ::pir::Value        feature_zero,
                         const std::string & weight_format,
                         bool                dynamic_feature_zero) {
    if (!dynamic_feature_zero) {
        return builder.Build<ColSumOp>(packed_weight, feature_zero, weight_format).result(0);
    }
    // Using +1 as the constant zero point lets ColSumOp compute -sum(W) once
    // inside module_init; runtime then multiplies that [nc, nb] vector by int32(zp).
    auto one_i8 = BuildAssignValue(builder, 1.0, { 1 }, ::pir::Int8Type::get(builder.ir_context()));
    auto neg_weight_sum = builder.Build<ColSumOp>(packed_weight, one_i8, weight_format).result(0);
    auto zp_i32 = builder.Build<CastOp>(feature_zero, ::phi::DataType::INT32).result(0);
    return builder.Build<MultiplyOp>(neg_weight_sum, zp_i32).result(0);
}

PreparedDenseParameters BuildDenseQuantization(::pir::Builder &             builder,
                                               const QuantizedDenseRecipe & recipe,
                                               bool                         hp,
                                               bool                         normalize_bias) {
    PreparedDenseParameters result;
    result.bias = recipe.bias;
    if (hp) {
        auto prepared = builder.Build<ColSumColScaleHpOp>(recipe.packed_weight, recipe.bias, recipe.feature_scale,
                                                          recipe.weight_scale, recipe.output_scale, recipe.feature_zero,
                                                          recipe.output_zero, recipe.channels, recipe.weight_format);
        result.bias   = prepared.result(0);
        result.scale  = prepared.result(1);
    } else {
        result.correction = BuildColSum(builder, recipe.packed_weight, recipe.feature_zero, recipe.weight_format,
                                        recipe.dynamic_feature_zero);
        result.scale =
            builder.Build<ColScaleOp>(recipe.feature_scale, recipe.weight_scale, recipe.output_scale, recipe.channels)
                .result(0);
        if (normalize_bias && recipe.bias) {
            auto one = BuildAssignValue(builder, 1.0, { 1 }, ::pir::Float32Type::get(builder.ir_context()));
            result.bias = builder.Build<ColScaleOp>(one, recipe.bias, recipe.output_scale, recipe.channels).result(0);
        }
        result.output_zero = recipe.output_zero;
    }
    return result;
}
}  // namespace cinn::dialect::ir
