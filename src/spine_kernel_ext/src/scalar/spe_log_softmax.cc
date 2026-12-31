// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

namespace mlir::speir::spekernel_ext::scalar {
namespace {

template <typename T> double Read(const char * address) {
    T value;
    spekernel::scalar::spe_memcpy(&value, address, sizeof(T));
    return static_cast<double>(value);
}

// Each distribution is read completely before its output is written. Keeping
// the logarithm in the widened domain avoids materializing an FP16 probability
// that can underflow to zero even when its log is finite and representable.
template <typename T, bool nc>
void LogSoftmax(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                int64_t c,
                int64_t n,
                void *  workspace) {
    if (c <= 0 || n <= 0) {
        return;
    }
    assert(input_stride[1] == sizeof(T) && output_stride[1] == sizeof(T));
    if constexpr (nc) {
        if (c == 1 && input_stride[0] == sizeof(T) && output_stride[0] == sizeof(T)) {
            // Keep NC's reserved first float. One CN row stages only n values.
            return LogSoftmax<T, false>(input, input_offset, input_stride, output, output_offset, output_stride, c, n,
                                        workspace ? static_cast<float *>(workspace) + 1 : nullptr);
        }
    }
    const auto *  source                     = static_cast<const char *>(input) + input_offset;
    auto *        destination                = static_cast<char *>(output) + output_offset;
    const int64_t input_distribution_stride  = input_stride[nc ? 1 : 0];
    const int64_t output_distribution_stride = output_stride[nc ? 1 : 0];
    const int64_t input_reduction_stride     = input_stride[nc ? 0 : 1];
    const int64_t output_reduction_stride    = output_stride[nc ? 0 : 1];
    auto *        scratch                    = static_cast<float *>(workspace);
    for (int64_t distribution = 0; distribution < c; ++distribution) {
        const auto * in      = source + distribution * input_distribution_stride;
        auto *       out     = destination + distribution * output_distribution_stride;
        double       maximum = -std::numeric_limits<double>::infinity();
        for (int64_t reduction = 0; reduction < n; ++reduction) {
            maximum = std::max(maximum, Read<T>(in + reduction * input_reduction_stride));
        }
        // NC stages [N,C] centered logits. CN reuses one row.
        float *       staged         = nullptr;
        const int64_t scratch_stride = nc ? c : 1;
        if (scratch != nullptr) {
            staged = nc ? scratch + c + distribution : scratch;
        }
        double sum = 0;
        for (int64_t reduction = 0; reduction < n; ++reduction) {
            const double shifted = Read<T>(in + reduction * input_reduction_stride) - maximum;
            const double weight  = std::exp(shifted);
            if (staged != nullptr) {
                staged[reduction * scratch_stride] = static_cast<float>(shifted);
            }
            sum += weight;
        }
        const double normalizer = std::log(sum);
        for (int64_t reduction = 0; reduction < n; ++reduction) {
            double component;
            if (staged != nullptr) {
                component = staged[reduction * scratch_stride];
            } else {
                const double shifted = Read<T>(in + reduction * input_reduction_stride) - maximum;
                component            = shifted;
            }
            const T value = static_cast<T>(component - normalizer);
            spekernel::scalar::spe_memcpy(out + reduction * output_reduction_stride, &value, sizeof(T));
        }
    }
}
}  // namespace

template <typename T>
void spe_log_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                        int64_t c,
                        int64_t n,
                        void *  workspace) {
    LogSoftmax<T, true>(input, input_offset, input_stride, output, output_offset, output_stride, c, n, workspace);
}

template <typename T>
void spe_log_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                        int64_t c,
                        int64_t n,
                        void *  workspace) {
    LogSoftmax<T, false>(input, input_offset, input_stride, output, output_offset, output_stride, c, n, workspace);
}

#define INSTANTIATE_SOFTMAX(T)                                                                              \
    template void spe_log_softmax_nc<T>(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),                             \
                                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t, int64_t, void *); \
    template void spe_log_softmax_cn<T>(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),                             \
                                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2), int64_t, int64_t, void *);
INSTANTIATE_SOFTMAX(float)
INSTANTIATE_SOFTMAX(_spe_fp16_)
#undef INSTANTIATE_SOFTMAX

}  // namespace mlir::speir::spekernel_ext::scalar
