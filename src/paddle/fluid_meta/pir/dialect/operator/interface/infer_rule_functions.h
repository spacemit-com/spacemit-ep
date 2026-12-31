// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_rule.h"

namespace paddle::dialect {

// Optional operands retain their slot so validators see the original signature.
inline std::vector<::pir::Type> InferenceInputTypes(const std::vector<::pir::Value> & inputs) {
    std::vector<::pir::Type> types;
    types.reserve(inputs.size());
    for (auto input : inputs) types.push_back(input ? input.type() : ::pir::Type{});
    return types;
}

namespace infer_meta {
InferMetaFn Einsum;
InferMetaFn AssignValue;
InferMetaFn Normalization;
InferMetaFn LayerNorm;
InferMetaFn DeformConv;
InferMetaFn PatchEmbed;
InferMetaFn GridSample;
InferMetaFn RotaryEmbedding;
InferMetaFn Attention;
InferMetaFn YoloDecode;
InferMetaFn Quantize;
InferMetaFn Glu;
InferMetaFn Unary;
InferMetaFn Binary;
InferMetaFn Nary;
InferMetaFn Reduce;
InferMetaFn DynamicQuantize;
InferMetaFn Lstm;
InferMetaFn ArgReduce;
InferMetaFn LogicalNot;
InferMetaFn Compare;
InferMetaFn Where;
InferMetaFn Pad;
InferMetaFn Tile;
InferMetaFn Resize;
InferMetaFn ConvTranspose;
InferMetaFn Gather;
InferMetaFn GatherElements;
InferMetaFn Slice;
InferMetaFn Squeeze;
InferMetaFn Unsqueeze;
InferMetaFn Matmul;
InferMetaFn Conv;
InferMetaFn Pool;
InferMetaFn Concat;
InferMetaFn Split;
InferMetaFn Transpose;
InferMetaFn Shape;
InferMetaFn Reshape;
InferMetaFn Flatten;
InferMetaFn Cast;
}  // namespace infer_meta

namespace infer_symbolic {
InferSymbolicFn Einsum;
InferSymbolicFn Normalization;
InferSymbolicFn LayerNorm;
InferSymbolicFn DeformConv;
InferSymbolicFn PatchEmbed;
InferSymbolicFn GridSample;
InferSymbolicFn RotaryEmbedding;
InferSymbolicFn Attention;
InferSymbolicFn YoloDecode;
InferSymbolicFn Glu;
InferSymbolicFn Unary;
InferSymbolicFn Binary;
InferSymbolicFn Nary;
InferSymbolicFn Where;
InferSymbolicFn DynamicQuantize;
InferSymbolicFn Lstm;
InferSymbolicFn ArgReduce;
InferSymbolicFn Reduce;
InferSymbolicFn Matmul;
InferSymbolicFn ConvTranspose;
InferSymbolicFn Conv;
InferSymbolicFn Pool;
InferSymbolicFn Concat;
InferSymbolicFn Split;
InferSymbolicFn Transpose;
InferSymbolicFn Shape;
InferSymbolicFn Reshape;
InferSymbolicFn SqueezeOrUnsqueeze;
InferSymbolicFn Flatten;
InferSymbolicFn View;
InferSymbolicFn Literal;
InferSymbolicFn OutShape;
InferSymbolicFn Slice;
InferSymbolicFn Gather;
InferSymbolicFn GatherElements;
InferSymbolicFn Pad;
InferSymbolicFn Tile;
}  // namespace infer_symbolic

}  // namespace paddle::dialect
