// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/native_kernel.h"
#include "spe_kernel_ext.h"
#include <string_view>

namespace spacemit::operator_impl {
class OperatorItem;
}

namespace spacemit::operator_impl::detail {
namespace ext              = mlir::speir::spekernel_ext;
namespace sk               = mlir::speir::spekernel;
using Unary2DFunction      = decltype(&sk::scalar::spe_unary_2d<float, float, sk::spe_unary_op::Relu>);
using UnaryInt8_2DFunction = decltype(&sk::scalar::spe_unary_2d_quantize<int8_t, int8_t, sk::spe_unary_op::Relu>);
using Binary2DFunction     = decltype(&sk::scalar::spe_binary_2d<float, float, float, sk::spe_binary_op::ADD>);
using BinaryInt8_2DFunction =
    decltype(&sk::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, sk::spe_binary_op::ADD>);
using Cast2DFunction = decltype(&sk::scalar::spe_cast_2d<float, _spe_fp16_>);
using Clip2DFunction =
    void (*)(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, const void *, const void *);
using LogicalUnary2DFunction  = decltype(&ext::scalar::spe_logical_unary_2d<ext::spe_logical_op::Not>);
using LogicalBinary2DFunction = decltype(&ext::scalar::spe_logical_binary_2d<ext::spe_logical_op::And>);
using BitwiseUnary2DFunction  = decltype(&ext::scalar::spe_bitwise_unary_2d<int32_t, ext::spe_bitwise_op::Not>);
using BitwiseBinary2DFunction = decltype(&ext::scalar::spe_bitwise_binary_2d<int32_t, ext::spe_bitwise_op::And>);
using Nary2DFunction          = decltype(&ext::scalar::spe_nary_2d<float, sk::spe_nary_op::Sum>);
using Quantize2DFunction      = decltype(&sk::scalar::spe_quantize_2d<float, int8_t>);
using Dequantize2DFunction    = decltype(&sk::scalar::spe_dequantize_2d<int8_t, float>);

sk::spe_binary_op BinaryOperation(std::string_view kind);
sk::spe_nary_op   NaryOperation(std::string_view kind);

// Resolve only during dispatch initialization. Exact artifact selectors own
// architecture fallback; these bindings preserve each extension's typed ABI.
Unary2DFunction         SelectUnary2D(uint64_t arch, DLDataType dtype, sk::spe_unary_op op);
UnaryInt8_2DFunction    SelectUnaryInt8_2D(uint64_t arch, sk::spe_unary_op op);
Binary2DFunction        SelectBinary2D(uint64_t arch, DLDataType dtype, sk::spe_binary_op op);
BinaryInt8_2DFunction   SelectBinaryInt8_2D(uint64_t arch, sk::spe_binary_op op);
Cast2DFunction          SelectCast2D(uint64_t arch, DLDataType input, DLDataType output);
Clip2DFunction          SelectClip2D(uint64_t arch, DLDataType dtype);
LogicalUnary2DFunction  SelectLogicalUnary2D(uint64_t arch, ext::spe_logical_op op);
LogicalBinary2DFunction SelectLogicalBinary2D(uint64_t arch, ext::spe_logical_op op);
BitwiseUnary2DFunction  SelectBitwiseUnary2D(uint64_t arch, DLDataType dtype, ext::spe_bitwise_op op);
BitwiseBinary2DFunction SelectBitwiseBinary2D(uint64_t arch, DLDataType dtype, ext::spe_bitwise_op op);
Nary2DFunction          SelectNary2D(uint64_t arch, DLDataType dtype, sk::spe_nary_op op);
DLDataType              QuantizeDivisionDtype(const OperatorItem & item);
Quantize2DFunction      SelectQuantize2D(uint64_t   arch,
                                         DLDataType input,
                                         DLDataType output,
                                         DLDataType division = core::dtype::kUndefined);
Dequantize2DFunction    SelectDequantize2D(uint64_t arch, DLDataType input, DLDataType output);
}  // namespace spacemit::operator_impl::detail
