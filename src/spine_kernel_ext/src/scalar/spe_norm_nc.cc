// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include <cassert>
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {
namespace {
using namespace norm_detail;

template <typename T> float LoadChannel(const int8_t * base, int64_t index, int64_t stride) {
    return float(*reinterpret_cast<const T *>(base + index * stride));
}

template <NormKind kind, typename InT, typename OutT, bool input_precision = false>
void RunNorm(const NormArgs & args) {
    using Policy = NormPolicy<kind, InT, input_precision>;
    if (args.n <= 0 || args.c <= 0) {
        return;
    }
    const auto * gamma = static_cast<const OutT *>(args.gamma);
    const auto * beta  = static_cast<const OutT *>(args.beta);
    for (int64_t row = 0; row < args.n; ++row) {
        const auto * input  = args.input.Row(row);
        auto *       output = args.output.Row(row);
        const auto   value  = [&](int64_t index) {
            return LoadChannel<InT>(input, index, args.input.channel_stride);
        };
        float sum = 0.f, square = 0.f;
        if constexpr (Policy::one_pass_moments) {
            for (int64_t i = 0; i < args.c; ++i) {
                const float v = value(i);
                sum += v;
                if constexpr (Policy::fused_squares) {
                    square = std::fma(v, v, square);
                } else if constexpr (Policy::round_squares) {
                    square += RoundInput<InT>(v * v);
                } else {
                    square += v * v;
                }
            }
        } else if constexpr (Policy::need_mean) {
            for (int64_t i = 0; i < args.c; ++i) {
                sum += value(i);
            }
        }
        const float mean = Policy::Mean(sum, args.c);
        if constexpr (!Policy::one_pass_moments) {
            for (int64_t i = 0; i < args.c; ++i) {
                float v = value(i);
                if constexpr (Policy::centered_variance) {
                    v -= mean;
                }
                if constexpr (Policy::round_squares) {
                    square += RoundInput<InT>(v * v);
                } else {
                    square += v * v;
                }
            }
        }
        const auto statistics = Policy::Statistics(mean, square, args.c, args.epsilon);
        for (int64_t i = 0; i < args.c; ++i) {
            float v = value(i);
            v = NormalizeValue<kind, InT, input_precision>(v, statistics, float(gamma[i]), beta ? float(beta[i]) : 0.f,
                                                           beta != nullptr);
            *reinterpret_cast<OutT *>(output + i * args.output.channel_stride) = OutT(v);
        }
    }
}
}  // namespace

template <typename T>
void spe_instance_norm_nc(void *  in,
                          int64_t in_offset,
                          int64_t in_row_stride,
                          int64_t in_chan_stride,
                          void *  gamma,
                          void *  beta,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_row_stride,
                          int64_t out_chan_stride,
                          int64_t n,
                          int64_t c,
                          float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.beta = beta;
    RunNorm<NormKind::kInstance, T, T>(args);
}

template <typename T, bool input_precision>
void spe_group_norm_nc(void *  in,
                       int64_t in_offset,
                       int64_t in_row_stride,
                       int64_t in_chan_stride,
                       void *  gamma,
                       void *  beta,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_row_stride,
                       int64_t out_chan_stride,
                       int64_t n,
                       int64_t c,
                       float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.beta = beta;
    RunNorm<NormKind::kGroup, T, T, input_precision>(args);
}

#define INSTANTIATE_NORM_TYPE(T)                                                                                       \
    template void spe_instance_norm_nc<T>(void *, int64_t, int64_t, int64_t, void *, void *, void *, int64_t, int64_t, \
                                          int64_t, int64_t, int64_t, float);                                           \
    template void spe_group_norm_nc<T, false>(void *, int64_t, int64_t, int64_t, void *, void *, void *, int64_t,      \
                                              int64_t, int64_t, int64_t, int64_t, float);                              \
    template void spe_group_norm_nc<T, true>(void *, int64_t, int64_t, int64_t, void *, void *, void *, int64_t,       \
                                             int64_t, int64_t, int64_t, int64_t, float);

INSTANTIATE_NORM_TYPE(float)
INSTANTIATE_NORM_TYPE(_spe_fp16_)

#undef INSTANTIATE_NORM_TYPE

}  // namespace mlir::speir::spekernel_ext::scalar
