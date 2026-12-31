// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "framework/spine_graph.h"
#include "spacemit_ep_core.h"
#include "spe_kernel_cxx.h"
#include "utils/utils.h"

namespace spacemit::operator_impl {
// The compiler may target RVV even when the linked core omits RVV kernels.
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
using mlir::speir::spekernel::rvv::spe_fill_n;
using mlir::speir::spekernel::rvv::spe_memcpy;
#else
using mlir::speir::spekernel::scalar::spe_fill_n;
using mlir::speir::spekernel::scalar::spe_memcpy;
#endif

using framework::SpineTensorInfo;

// Reject unresolved dimensions and overflow before allocating or selecting kernels.
size_t TensorBytes(const SpineTensorInfo & tensor);

struct NativeKernelOptions {
    uint64_t arch{ 0 };
    int64_t  vector_bits{ 256 };
    int64_t  workers{ 1 };
    size_t   shared_mem_bytes{ 0 };
};

struct ConvKernelConfig {
    core::SpineDims kernel;
    core::SpineDims strides;
    core::SpineDims paddings;
    core::SpineDims dilations;
    int64_t         groups{ 1 };
    int64_t         mb{ 0 };
    int64_t         nb{ 0 };
    int64_t         kb{ 0 };
    bool            perm_inner{ false };
};

}  // namespace spacemit::operator_impl
