// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <unordered_set>

#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"

namespace cinn::dialect::ir {

// Only these pure tensor transforms may become init-time preparation. Constant
// membership is propagated through every operand; a graph input is never a seed.
inline bool IsConstantPreparationOp(::pir::Operation * op) {
    // Storage dtype of a value; an absent or non-tensor value has no dtype.
    const auto dtype = [](::pir::Value value) -> ::pir::Type {
        const auto type = value ? value.type().dyn_cast<::pir::DenseTensorType>() : ::pir::DenseTensorType();
        return type ? type.dtype() : ::pir::Type();
    };
    if (op->name() == "pd_op.dequantize_linear") {
        // An unfused real-valued Conv can still have constant quantized
        // weights. Keep their DQ and pack in the same init-time closure.
        // Public DQ also supports constant i32 bias preparation, u8 storage
        // (DynamicQuantizeLSTM weights) and an f16 scale on i8 weights. The
        // caller still requires the entire operand closure to be constant.
        if (op->num_regions() != 0 || op->num_results() != 1 || op->num_operands() != 3) {
            return false;
        }
        const auto out = dtype(op->result(0));
        const auto integer = dtype(op->operand_source(0));
        const auto scale = dtype(op->operand_source(1));
        return (integer.isa<::pir::Int8Type>() || integer.isa<::pir::UInt8Type>() || integer.isa<::pir::Int32Type>()) &&
               (scale.isa<::pir::Float32Type>() || (integer.isa<::pir::Int8Type>() && scale.isa<::pir::Float16Type>())) &&
               dtype(op->operand_source(2)) == integer &&
               (out.isa<::pir::Float32Type>() || out.isa<::pir::Float16Type>());
    }
    if (op->name() == "pd_op.requantize_linear") {
        // A fused int8 -> int8 boundary over constant integer data is a pure
        // preparation step: it keeps its own encoding operands and produces
        // i8, so it belongs to neither the float family below nor the DQ
        // branch above (which yields f32/f16).
        if (op->num_regions() != 0 || op->num_results() != 1 || op->num_operands() != 5) {
            return false;
        }
        return dtype(op->operand_source(0)).isa<::pir::Int8Type>() &&
               dtype(op->operand_source(1)).isa<::pir::Float32Type>() &&
               dtype(op->operand_source(2)).isa<::pir::Int8Type>() &&
               dtype(op->operand_source(3)).isa<::pir::Float32Type>() &&
               dtype(op->operand_source(4)).isa<::pir::Int8Type>() && dtype(op->result(0)).isa<::pir::Int8Type>();
    }
    if (op->name() == "pd_op.colsum_colscale_hp") {
        return op->num_regions() == 0 && op->num_operands() == 7 && op->num_results() == 2;
    }
    static const std::unordered_set<std::string> names{ "pd_op.conv1d_mmt4d_pack_weight",
                                                        "pd_op.conv2d_mmt4d_pack_weight",
                                                        "pd_op.conv3d_mmt4d_pack_weight",
                                                        "pd_op.conv1d_direct_pack_weight", "pd_op.conv2d_direct_pack_weight",
                                                        "pd_op.conv1d_transpose_mmt4d_pack_weight",
                                                        "pd_op.conv2d_transpose_mmt4d_pack_weight",
                                                        "pd_op.conv3d_transpose_mmt4d_pack_weight",
                                                        "pd_op.conv1d_transpose_subpixel_pack_weight",
                                                        "pd_op.conv2d_transpose_subpixel_pack_weight",
                                                        "pd_op.conv2d_dw_pack_weight",
                                                        "pd_op.conv2d_gdw_pack_weight",
                                                        "pd_op.matmul_mmt4d_pack_weight",
                                                        "pd_op.cast",
                                                        "pd_op.copy",
                                                        "pd_op.assign",
                                                        "pd_op.reshape",
                                                        "pd_op.flatten",
                                                        "pd_op.permute_single_axis",
                                                        "pd_op.squeeze",
                                                        "pd_op.unsqueeze",
                                                        "pd_op.concat",
                                                        "pd_op.assign_value",
                                                        "pd_op.col_sum",
                                                        "pd_op.col_scale",
                                                        "pd_op.multiply",
                                                        "pd_op.divide",
                                                        "pd_op.subtract",
                                                        "pd_op.add" };
    if (names.count(op->name()) == 0 || op->num_regions() != 0 || op->num_results() != 1) {
        return false;
    }
    const auto precision = op->attribute("precision").dyn_cast<::pir::StrAttribute>();
    return !precision || precision.AsString() == "float";
}

inline bool HasConstantPreparationInputs(::pir::Operation * op, const std::unordered_set<::pir::Value> & constants) {
    if (!IsConstantPreparationOp(op)) {
        return false;
    }
    for (auto result : op->results()) {
        const auto type = result.type().dyn_cast<::pir::DenseTensorType>();
        if (!type) return false;
        for (int i = 0; i < type.dims().size(); ++i) {
            if (type.dims()[i] < 0) return false;
        }
    }
    for (uint32_t i = 0; i < op->num_operands(); ++i) {
        auto input = op->operand_source(i);
        if (input && constants.count(input) == 0) {
            return false;
        }
    }
    return true;
}

}  // namespace cinn::dialect::ir
