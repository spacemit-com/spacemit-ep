// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/native_kernel.h"
#include "spe_kernel_cxx.h"

namespace spacemit::operator_impl::detail {
namespace sk = mlir::speir::spekernel;

using ReduceOp                = sk::spe_reduce_op;
using ReduceFunction          = decltype(&sk::scalar::spe_reduce_nc<float, float, ReduceOp::ReduceMean>);
using QuantizedReduceFunction = decltype(&sk::scalar::spe_reduce_quantize_nc<int8_t, int8_t, ReduceOp::ReduceMean>);

// The n axis is reduced in both layouts. All callers pass (c outputs, n inputs per output).
enum class ReduceLayout { kNC, kCN };

ReduceFunction          SelectExtrema(uint64_t arch, DLDataType dtype, ReduceOp op);
ReduceFunction          SelectReduce(uint64_t arch, DLDataType dtype, ReduceOp op, ReduceLayout layout);
QuantizedReduceFunction SelectQuantizedReduce(uint64_t arch, DLDataType output, ReduceOp op, ReduceLayout layout);

}  // namespace spacemit::operator_impl::detail
