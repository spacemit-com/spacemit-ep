// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spine_graph_test_builder.h"
#include "utils/utils.h"

namespace spacemit::test {
using DType        = DLDataType;
using Dims         = core::SpineDims;
using GraphBuilder = ::onnxruntime::spacemit::SpineGraphTestBuilder;

// DynamicInt8 has INT8 inputs and an unencoded floating output (no output Q).
enum class Precision { F32, F16, StaticInt8, DynamicInt8 };
const char * PrecisionName(Precision precision);
DType        StorageType(Precision precision);
DType        OutputType(Precision precision, DType dynamic_output = core::dtype::kFloat32);

struct Tensor {
    DType                dtype;
    Dims                 shape;
    std::vector<uint8_t> bytes;
};

using TensorMap = std::map<std::string, Tensor>;

// Common storage matrix for byte-preserving tensor movement operators.
inline constexpr std::array<DType, 7> kDataMovementTypes{ core::dtype::kInt8,    core::dtype::kUInt8,
                                                          core::dtype::kBool,    core::dtype::kInt16,
                                                          core::dtype::kFloat16, core::dtype::kInt32,
                                                          core::dtype::kFloat32 };
inline constexpr std::array<DType, 3> kRepresentativeDataMovementTypes{ core::dtype::kInt8, core::dtype::kFloat16,
                                                                        core::dtype::kFloat32 };
inline constexpr std::array<DType, 4> kRemainingDataMovementTypes{ core::dtype::kUInt8, core::dtype::kBool,
                                                                   core::dtype::kInt16, core::dtype::kInt32 };
Tensor                                MakeBytePatternTensor(DType dtype, const Dims & shape, uint8_t seed = 0);

int                 ToOnnxDType(DType dtype);
void                DeclareTensorType(framework::SpineTensor & tensor, int onnx_elem_type, const Dims & shape);
void                AttachInitializers(framework::SpineGraph & graph, const TensorMap & initializers);
Tensor              MakeTensor(DType dtype, const Dims & shape, const std::vector<double> & values);
std::vector<double> Values(const Tensor & tensor);
void                AddInitializer(GraphBuilder &              builder,
                                   TensorMap &                 initializers,
                                   const std::string &         name,
                                   DType                       dtype,
                                   const Dims &                shape,
                                   const std::vector<double> & values);

// Uses the provider's single-backend executor factory with owned initializers.
// It fails if a caller-owned output binding or either boundary guard changes.
TensorMap              RunGraph(std::unique_ptr<framework::SpineGraph> graph,
                                const TensorMap &                      inputs,
                                const TensorMap &                      initializers,
                                int64_t                                workers              = 3,
                                std::string_view                       expected_dispatch    = {},
                                int64_t                                dense_accuracy_level = 1);
std::vector<TensorMap> RunGraphSequence(std::unique_ptr<framework::SpineGraph> graph,
                                        const std::vector<TensorMap> &         input_batches,
                                        const TensorMap &                      initializers,
                                        int64_t                                workers              = 3,
                                        std::string_view                       expected_dispatch    = {},
                                        int64_t                                dense_accuracy_level = 1);
void                   ExpectTensorNear(const Tensor &              actual,
                                        DType                       dtype,
                                        const Dims &                shape,
                                        const std::vector<double> & expected,
                                        double                      atol,
                                        double                      rtol = 0);
}  // namespace spacemit::test
