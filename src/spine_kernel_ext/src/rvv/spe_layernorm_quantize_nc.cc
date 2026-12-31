// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include <riscv_vector.h>

namespace mlir::speir::spekernel_ext::rvv {

namespace {

inline float ReduceSum(vfloat32m4_t accumulator) {
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(accumulator, zero, __riscv_vsetvlmax_e32m4()));
}

template <bool input_contiguous, bool output_contiguous>
void Run(const int8_t *     input,
         int64_t            in_row_stride,
         int64_t            in_chan_stride,
         const _spe_fp16_ * gamma,
         const _spe_fp16_ * beta,
         int8_t *           output,
         int64_t            out_row_stride,
         int64_t            out_chan_stride,
         int64_t            n,
         int64_t            c,
         float              epsilon,
         float              in_scale,
         int32_t            in_zero_point,
         float              inverse_scale,
         int32_t            out_zero_point,
         _spe_fp16_ *       values) {
    const float reciprocal = 1.0f / static_cast<float>(c);
    for (int64_t row = 0; row < n; ++row) {
        const auto * input_row  = input + row * in_row_stride;
        auto *       output_row = output + row * out_row_stride;
        const size_t max_vl     = __riscv_vsetvlmax_e32m4();
        auto         sum        = __riscv_vfmv_v_f_f32m4(0.0f, max_vl);
        auto         square     = sum;
        for (int64_t ci = 0; ci < c;) {
            const size_t vl = __riscv_vsetvl_e32m4(c - ci);
            vint8m1_t    quantized;
            if constexpr (input_contiguous) {
                quantized = __riscv_vle8_v_i8m1(input_row + ci, vl);
            } else {
                quantized = __riscv_vlse8_v_i8m1(input_row + ci * in_chan_stride, in_chan_stride, vl);
            }
            auto centered   = __riscv_vsext_vf4_i32m4(quantized, vl);
            centered        = __riscv_vsub_vx_i32m4(centered, in_zero_point, vl);
            const auto real = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(centered, vl), in_scale, vl);
            const auto half = __riscv_vfncvt_f_f_w_f16m2(real, vl);
            __riscv_vse16_v_f16m2(values + ci, half, vl);
            // Statistics must consume the rounded FP16 DQ result.
            const auto x = __riscv_vfwcvt_f_f_v_f32m4(half, vl);
            sum          = __riscv_vfadd_vv_f32m4_tu(sum, sum, x, vl);
            square       = __riscv_vfmacc_vv_f32m4_tu(square, x, x, vl);
            ci += vl;
        }
        const float mean        = ReduceSum(sum) * reciprocal;
        const float square_mean = ReduceSum(square) * reciprocal;
        float       inverse_norm;
        if (c == 1) {
            // Match the standalone half LN's scalar C=1 statistics, while
            // retaining explicit RNE in the vector quantizer below.
            volatile float mean_square = mean * mean;
            const float    variance    = square_mean - mean_square;
            inverse_norm               = 1.0f / std::sqrt(variance + epsilon);
        } else {
            inverse_norm = static_cast<float>(
                1.0 / std::sqrt(static_cast<double>(square_mean) - static_cast<double>(mean) * mean + epsilon));
        }
        for (int64_t ci = 0; ci < c;) {
            const size_t vl         = __riscv_vsetvl_e32m4(c - ci);
            auto         normalized = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(values + ci, vl), vl);
            const auto   scale      = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(gamma + ci, vl), vl);
            normalized              = __riscv_vfsub_vf_f32m4(normalized, mean, vl);
            normalized              = __riscv_vfmul_vf_f32m4(normalized, inverse_norm, vl);
            normalized              = __riscv_vfmul_vv_f32m4(normalized, scale, vl);
            if (beta != nullptr) {
                const auto bias = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(beta + ci, vl), vl);
                normalized      = __riscv_vfadd_vv_f32m4(normalized, bias, vl);
            }
            // Q consumes a rounded FP16 LN result, without a workspace round trip.
            normalized           = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vfncvt_f_f_w_f16m2(normalized, vl), vl);
            normalized           = __riscv_vfmul_vf_f32m4(normalized, inverse_scale, vl);
            const auto nan       = __riscv_vmfne_vv_f32m4_b8(normalized, normalized, vl);
            normalized           = __riscv_vfmerge_vfm_f32m4(normalized, 0.0f, nan, vl);
            // Clamp before conversion, so infinities cannot overflow integers.
            normalized           = __riscv_vfmax_vf_f32m4(normalized, -128.0f - out_zero_point, vl);
            normalized           = __riscv_vfmin_vf_f32m4(normalized, 127.0f - out_zero_point, vl);
            auto rounded         = __riscv_vfcvt_x_f_v_i32m4_rm(normalized, __RISCV_FRM_RNE, vl);
            rounded              = __riscv_vadd_vx_i32m4(rounded, out_zero_point, vl);
            const auto quantized = __riscv_vncvt_x_x_w_i8m1(__riscv_vncvt_x_x_w_i16m2(rounded, vl), vl);
            if constexpr (output_contiguous) {
                __riscv_vse8_v_i8m1(output_row + ci, quantized, vl);
            } else {
                __riscv_vsse8_v_i8m1(output_row + ci * out_chan_stride, out_chan_stride, quantized, vl);
            }
            ci += vl;
        }
    }
}

}  // namespace

template <typename in_type>
void spe_layernorm_quantize_nc(void *  in,
                               int64_t in_offset,
                               int64_t in_row_stride,
                               int64_t in_chan_stride,
                               void *  gamma,
                               int64_t gamma_offset,
                               void *  beta,
                               int64_t beta_offset,
                               void *  out,
                               int64_t out_offset,
                               int64_t out_row_stride,
                               int64_t out_chan_stride,
                               int64_t n,
                               int64_t c,
                               float   epsilon,
                               float   in_scale,
                               int32_t in_zero_point,
                               float   out_scale,
                               int32_t out_zero_point,
                               void *  workspace) {
    static_assert(std::is_same_v<in_type, int8_t>, "quantized LayerNorm supports INT8 only");
    if (n <= 0 || c <= 0) {
        return;
    }
    assert(workspace != nullptr && reinterpret_cast<uintptr_t>(workspace) % alignof(_spe_fp16_) == 0);
    assert(in_chan_stride > 0 && out_chan_stride > 0);
    assert(epsilon >= 0.0f);
    assert(std::isfinite(in_scale) && in_scale > 0 && std::isfinite(out_scale) && out_scale > 0);
    assert(in_zero_point >= -128 && in_zero_point <= 127 && out_zero_point >= -128 && out_zero_point <= 127);
    (void) LayernormQuantizeWorkspaceElements(c);
    const int64_t row_bytes  = c * sizeof(_spe_fp16_);
    auto *        values     = static_cast<_spe_fp16_ *>(workspace);
    auto *        half_gamma = values + c;
    auto *        half_beta  = values + 2 * c;
    // Affine parameters retain their external FP32 ABI, but the internal LN
    // operates on FP16 data and affine. Convert only once across all rows.
    spekernel::rvv::spe_cast_2d<float, _spe_fp16_>(gamma, gamma_offset, c * sizeof(float), half_gamma, 0, row_bytes, 1,
                                                   c);
    if (beta != nullptr) {
        spekernel::rvv::spe_cast_2d<float, _spe_fp16_>(beta, beta_offset, c * sizeof(float), half_beta, 0, row_bytes, 1,
                                                       c);
    }
    const auto * input         = static_cast<const int8_t *>(in) + in_offset;
    auto *       output        = static_cast<int8_t *>(out) + out_offset;
    const float  inverse_scale = 1.0f / out_scale;
    const auto * affine_beta   = beta == nullptr ? nullptr : half_beta;
    if (in_chan_stride == 1 && out_chan_stride == 1) {
        Run<true, true>(input, in_row_stride, in_chan_stride, half_gamma, affine_beta, output, out_row_stride,
                        out_chan_stride, n, c, epsilon, in_scale, in_zero_point, inverse_scale, out_zero_point, values);
    } else if (in_chan_stride == 1) {
        Run<true, false>(input, in_row_stride, in_chan_stride, half_gamma, affine_beta, output, out_row_stride,
                         out_chan_stride, n, c, epsilon, in_scale, in_zero_point, inverse_scale, out_zero_point,
                         values);
    } else if (out_chan_stride == 1) {
        Run<false, true>(input, in_row_stride, in_chan_stride, half_gamma, affine_beta, output, out_row_stride,
                         out_chan_stride, n, c, epsilon, in_scale, in_zero_point, inverse_scale, out_zero_point,
                         values);
    } else {
        Run<false, false>(input, in_row_stride, in_chan_stride, half_gamma, affine_beta, output, out_row_stride,
                          out_chan_stride, n, c, epsilon, in_scale, in_zero_point, inverse_scale, out_zero_point,
                          values);
    }
}

template void spe_layernorm_quantize_nc<int8_t>(void *,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                void *,
                                                int64_t,
                                                void *,
                                                int64_t,
                                                void *,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                float,
                                                float,
                                                int32_t,
                                                float,
                                                int32_t,
                                                void *);

}  // namespace mlir::speir::spekernel_ext::rvv
