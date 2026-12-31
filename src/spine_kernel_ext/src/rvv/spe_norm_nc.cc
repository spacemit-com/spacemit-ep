// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_normalization_rvv_utils.h"
#include <cassert>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {
using namespace norm_detail;
using namespace normalization_detail;

template <NormKind kind, typename InT, typename OutT, bool input_precision = false> struct NormRows {
    using Policy = NormPolicy<kind, InT, input_precision>;

    template <bool input_contiguous, bool output_contiguous> static void RunRows(const NormArgs & args) {
        const size_t max_vl = __riscv_vsetvlmax_e32m4();
        for (int64_t row = 0; row < args.n; ++row) {
            const auto * input  = args.input.Row(row);
            auto *       output = args.output.Row(row);
            const auto   value  = [&](int64_t index, size_t vl) {
                return LoadChannels<InT, input_contiguous>(input, index, args.input.channel_stride, vl);
            };
            float sum_value = 0.f;
            auto  square    = __riscv_vfmv_v_f_f32m4(0.f, max_vl);
            if constexpr (Policy::need_mean) {
                auto sum = __riscv_vfmv_v_f_f32m4(0.f, max_vl);
                for (int64_t i = 0; i < args.c;) {
                    const size_t vl = __riscv_vsetvl_e32m4(args.c - i);
                    const auto   v  = value(i, vl);
                    sum             = __riscv_vfadd_vv_f32m4_tu(sum, sum, v, vl);
                    if constexpr (Policy::one_pass_moments) {
                        auto product = __riscv_vfmul_vv_f32m4(v, v, vl);
                        if constexpr (Policy::round_squares) {
                            product = RoundChannels<InT>(product, vl);
                        }
                        square = __riscv_vfadd_vv_f32m4_tu(square, square, product, vl);
                    }
                    i += vl;
                }
                sum_value = ReduceSum(sum);
            }
            const float mean = Policy::Mean(sum_value, args.c);
            if constexpr (!Policy::one_pass_moments) {
                for (int64_t i = 0; i < args.c;) {
                    const size_t vl = __riscv_vsetvl_e32m4(args.c - i);
                    auto         v  = value(i, vl);
                    if constexpr (Policy::centered_variance) {
                        v = __riscv_vfsub_vf_f32m4(v, mean, vl);
                    }
                    auto product = __riscv_vfmul_vv_f32m4(v, v, vl);
                    if constexpr (Policy::round_squares) {
                        product = RoundChannels<InT>(product, vl);
                    }
                    square = __riscv_vfadd_vv_f32m4_tu(square, square, product, vl);
                    i += vl;
                }
            }
            const auto statistics = Policy::Statistics(mean, ReduceSum(square), args.c, args.epsilon);
            const auto v_mean     = __riscv_vfmv_v_f_f32m4(statistics.mean, max_vl);
            const auto v_norm     = __riscv_vfmv_v_f_f32m4(statistics.normalizer, max_vl);
            for (int64_t i = 0; i < args.c;) {
                const size_t vl = __riscv_vsetvl_e32m4(args.c - i);
                auto         v  = value(i, vl);
                const auto   gamma =
                    LoadChannels<OutT, true>(static_cast<const int8_t *>(args.gamma), i, sizeof(OutT), vl);
                const auto beta =
                    args.beta ? LoadChannels<OutT, true>(static_cast<const int8_t *>(args.beta), i, sizeof(OutT), vl) :
                                gamma;
                v = NormalizeChannels<Policy, InT>(v, v_mean, v_norm, gamma, beta, args.beta != nullptr, vl);
                StoreChannels<OutT, output_contiguous>(output, i, args.output.channel_stride, v, vl);
                i += vl;
            }
        }
    }

    static void Run(const NormArgs & args) {
        if (args.n <= 0 || args.c <= 0) {
            return;
        }
        const bool in_c  = args.input.channel_stride == int64_t(sizeof(InT));
        const bool out_c = args.output.channel_stride == int64_t(sizeof(OutT));
        if (in_c && out_c) {
            RunRows<true, true>(args);
        } else if (in_c) {
            RunRows<true, false>(args);
        } else if (out_c) {
            RunRows<false, true>(args);
        } else {
            RunRows<false, false>(args);
        }
    }
};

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
    NormRows<NormKind::kInstance, T, T>::Run(args);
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
    NormRows<NormKind::kGroup, T, T, input_precision>::Run(args);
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

}  // namespace mlir::speir::spekernel_ext::rvv
