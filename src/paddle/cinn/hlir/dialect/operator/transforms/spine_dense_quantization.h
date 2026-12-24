// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/pir/include/core/builder.h"
#include <optional>
#include <string>

namespace cinn::dialect::ir {
struct DenseOutputEncoding {
    ::pir::Value scale, zero_point;
};

// Reads SSA operands of explicit preparation producers, never prepared storage.
// Geometry-independent so activation fusion can use every quantized Conv family.
std::optional<DenseOutputEncoding> ReadDenseOutputEncoding(::pir::Operation *                 op,
                                                           const ::pir::TensorDataContext & constants);

struct QuantizedDenseRecipe {
    ::pir::Value packed_weight, logical_weight, bias;
    ::pir::Value feature_scale, weight_scale, output_scale, feature_zero, output_zero;
    int64_t      channels{ 0 };
    std::string  weight_format;
    bool         dynamic_feature_zero{ false };
};

std::optional<QuantizedDenseRecipe> ReadQuantizedConvRecipe(::pir::Operation *                 op,
                                                            const ::pir::TensorDataContext & constants);

std::optional<QuantizedDenseRecipe> ReadQuantizedMatmulRecipe(::pir::Operation *                 op,
                                                              const ::pir::TensorDataContext & constants);

struct PreparedDenseParameters {
    ::pir::Value bias, scale, correction, output_zero;
};

// Builds zero-point column correction. When feature_zero is a runtime scalar
// (dynamic quantization), emits a constant ColSumOp(packed_weight, +1) that
// PrepackHoistPass hoists into module_init, followed by runtime
// CastOp(feature_zero -> int32) + MultiplyOp.
::pir::Value BuildColSum(::pir::Builder &    builder,
                         ::pir::Value        packed_weight,
                         ::pir::Value        feature_zero,
                         const std::string & weight_format,
                         bool                dynamic_feature_zero);

PreparedDenseParameters BuildDenseQuantization(::pir::Builder &             builder,
                                               const QuantizedDenseRecipe & recipe,
                                               bool                         hp,
                                               bool                         normalize_bias);
}  // namespace cinn::dialect::ir
