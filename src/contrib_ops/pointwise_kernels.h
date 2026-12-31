// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"

namespace mlir::speir::speoperator::pointwise {
using Binary  = decltype(&spekernel::scalar::spe_binary_2d<float, float, float, spekernel::spe_binary_op::ADD>);
using Sigmoid = decltype(&spekernel::scalar::spe_unary_2d<float, float, spekernel::spe_unary_op::Sigmoid>);
using Softmax = decltype(&spekernel::scalar::spe_softmax_cn<float>);

template <class T>
inline constexpr int dtype = static_cast<int>(std::is_same_v<T, float> ? cinn::backends::SpeKernelDType::kFloat32 :
                                                                         cinn::backends::SpeKernelDType::kFloat16);

template <class T, spekernel::spe_binary_op op> Binary SelectBinary(uint64_t arch) {
#ifdef SPINE_KERNEL_ARTIFACTS_HAS_RVV
    if (cinn::backends::SelectSpeBinary2DNs(arch, dtype<T>, dtype<T>, dtype<T>, static_cast<int>(op)).arch ==
        cinn::backends::SpeKernelArch::kRvv) {
        return spekernel::rvv::spe_binary_2d<T, T, T, op>;
    }
#endif
    return spekernel::scalar::spe_binary_2d<T, T, T, op>;
}

template <class T> Sigmoid SelectSigmoid(uint64_t arch) {
    constexpr auto op = spekernel::spe_unary_op::Sigmoid;
#ifdef SPINE_KERNEL_ARTIFACTS_HAS_RVV
    if (cinn::backends::SelectSpeUnary2DNs(arch, dtype<T>, dtype<T>, static_cast<int>(op)).arch ==
        cinn::backends::SpeKernelArch::kRvv) {
        return spekernel::rvv::spe_unary_2d<T, T, op>;
    }
#endif
    return spekernel::scalar::spe_unary_2d<T, T, op>;
}

template <class T> Softmax SelectSoftmax(uint64_t arch) {
#ifdef SPINE_KERNEL_ARTIFACTS_HAS_RVV
    if (cinn::backends::SelectSpeSoftmaxCnNs(arch, dtype<T>).arch == cinn::backends::SpeKernelArch::kRvv) {
        return spekernel::rvv::spe_softmax_cn<T>;
    }
#endif
    return spekernel::scalar::spe_softmax_cn<T>;
}
}  // namespace mlir::speir::speoperator::pointwise
