// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Migrated from spine-kernel spe_unary_f32.cc / spe_unary_f16.cc.
// Row kernels preserve byte pitches; config preparation is per call.

#include "asm/spe_unary_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_pointwise_rvv_utils.h"
#include <cstdint>
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
using namespace pointwise_detail;

namespace {
// Chebyshev interpolation in two ranges. Use x + x*P(x*x) near zero
// (no cancellation) and 1 - erfc(x) in the tail. erf(4) rounds to 1.
inline vfloat32m4_t ErfF32(vfloat32m4_t x, size_t vl) {
    const auto a     = __riscv_vfabs_v_f32m4(x, vl);
    const auto small = __riscv_vmflt_vf_f32m4_b8(a, 1.f, vl);
    const auto u     = __riscv_vfmin_vf_f32m4(a, 1.f, vl);
    const auto z     = __riscv_vfmul_vv_f32m4(u, u, vl);
    // P(z) interpolates erf(sqrt(z))/sqrt(z) - 1 on [0, 1].
    auto       p     = __riscv_vfmv_v_f_f32m4(-9.667044571e-06f, vl);
    for (float c : { 0.0001126595903f, -0.0008484080406f, 0.005221031808f, -0.02686543073f, 0.112837825f,
                     -0.3761263847f, 0.1283791671f }) {
        p = __riscv_vfmadd_vv_f32m4(p, z, __riscv_vfmv_v_f_f32m4(c, vl), vl);
    }
    p = __riscv_vfmacc_vv_f32m4(u, u, p, vl);

    // Interpolate erfc(2 + t) on [-1, 2].
    const auto t = __riscv_vfsub_vf_f32m4(__riscv_vfmin_vf_f32m4(a, 4.f, vl), 2.f, vl);
    auto       q = __riscv_vfmv_v_f_f32m4(3.701029459e-07f, vl);
    for (float c : { -3.669206205e-06f, 1.234785384e-05f, -2.0908736e-06f, -0.0001000838642f, 0.0002571662443f,
                     4.914006895e-05f, -0.001586995093f, 0.003378520743f, -0.0004606461343f, -0.01308887854f,
                     0.03444518884f, -0.04822298854f, 0.04133395972f, -0.02066698535f, 0.004677735029f }) {
        q = __riscv_vfmadd_vv_f32m4(q, t, __riscv_vfmv_v_f_f32m4(c, vl), vl);
    }
    auto y = __riscv_vmerge_vvm_f32m4(__riscv_vfrsub_vf_f32m4(q, 1.f, vl), p, small, vl);
    // vfmin discards NaNs. Recover them and the sign bit of negative zero.
    y      = __riscv_vfmerge_vfm_f32m4(y, NAN, __riscv_vmfne_vv_f32m4_b8(x, x, vl), vl);
    return __riscv_vfsgnj_vv_f32m4(y, x, vl);
}

template <typename T> void ErfRow(const T * in, T * out, int64_t count) {
    for (int64_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(count - i);
        if constexpr (std::is_same_v<T, float>) {
            const auto x = __riscv_vle32_v_f32m4(in + i, vl);
            __riscv_vse32_v_f32m4(out + i, ErfF32(x, vl), vl);
        } else {
            const auto x = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(in + i, vl), vl);
            __riscv_vse16_v_f16m2(out + i, __riscv_vfncvt_f_f_w_f16m2(ErfF32(x, vl), vl), vl);
        }
        i += vl;
    }
}

// A seven-bit rsqrt estimate is insufficient for either the F32 output or a
// half QDQ bridge. Evaluate in F32, narrowing only the final half output.
template <typename T> void ReciprocalSqrtRow(const T * input, T * output, int64_t count) {
    for (int64_t i = 0; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(count - i);
        vfloat32m4_t value;
        if constexpr (std::is_same_v<T, float>) {
            value = __riscv_vle32_v_f32m4(input + i, vl);
        } else {
            value = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(input + i, vl), vl);
        }
        const auto result = __riscv_vfrdiv_vf_f32m4(__riscv_vfsqrt_v_f32m4(value, vl), 1.0f, vl);
        if constexpr (std::is_same_v<T, float>) {
            __riscv_vse32_v_f32m4(output + i, result, vl);
        } else {
            __riscv_vse16_v_f16m2(output + i, __riscv_vfncvt_f_f_w_f16m2(result, vl), vl);
        }
        i += vl;
    }
}
}  // namespace

template <>
void spe_unary_2d<float, float, spe_unary_op::Relu>(void *  in,
                                                    int64_t in_offset,
                                                    int64_t in_stride,
                                                    void *  out,
                                                    int64_t out_offset,
                                                    int64_t out_stride,
                                                    int64_t x0,
                                                    int64_t x1,
                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_relu(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::LeakyRelu>(void *  in,
                                                         int64_t in_offset,
                                                         int64_t in_stride,
                                                         void *  out,
                                                         int64_t out_offset,
                                                         int64_t out_stride,
                                                         int64_t x0,
                                                         int64_t x1,
                                                         void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg  = (spe_unary_config *) config;
    const float              relu_min   = 0.0f;
    const float              relu_alpha = unary_cfg->parameters.LeakyRelu.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        // max(0, x) + a * min(0, x)
        _spe_unary_f32f32_leakyrelu(in_ptr, out_ptr, x1, relu_min, relu_alpha);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Tanh>(void *  in,
                                                    int64_t in_offset,
                                                    int64_t in_stride,
                                                    void *  out,
                                                    int64_t out_offset,
                                                    int64_t out_stride,
                                                    int64_t x0,
                                                    int64_t x1,
                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_tanh(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Sigmoid>(void *  in,
                                                       int64_t in_offset,
                                                       int64_t in_stride,
                                                       void *  out,
                                                       int64_t out_offset,
                                                       int64_t out_stride,
                                                       int64_t x0,
                                                       int64_t x1,
                                                       void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_sigmoid(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::HardSigmoid>(void *  in,
                                                           int64_t in_offset,
                                                           int64_t in_stride,
                                                           void *  out,
                                                           int64_t out_offset,
                                                           int64_t out_stride,
                                                           int64_t x0,
                                                           int64_t x1,
                                                           void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_hardsigmoid(in_ptr, out_ptr, x1, alpha, beta);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Swish>(void *  in,
                                                     int64_t in_offset,
                                                     int64_t in_stride,
                                                     void *  out,
                                                     int64_t out_offset,
                                                     int64_t out_stride,
                                                     int64_t x0,
                                                     int64_t x1,
                                                     void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Swish.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_swish(in_ptr, out_ptr, x1, alpha);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::HardSwish>(void *  in,
                                                         int64_t in_offset,
                                                         int64_t in_stride,
                                                         void *  out,
                                                         int64_t out_offset,
                                                         int64_t out_stride,
                                                         int64_t x0,
                                                         int64_t x1,
                                                         void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_hardswish(in_ptr, out_ptr, x1, alpha, beta);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Elu>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_elu(in_ptr, out_ptr, x1, alpha);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Selu>(void *  in,
                                                    int64_t in_offset,
                                                    int64_t in_stride,
                                                    void *  out,
                                                    int64_t out_offset,
                                                    int64_t out_stride,
                                                    int64_t x0,
                                                    int64_t x1,
                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Selu.alpha;
    const float              gamma     = unary_cfg->parameters.Selu.gamma;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_selu(in_ptr, out_ptr, x1, alpha, gamma);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::GeluTanh>(void *  in,
                                                        int64_t in_offset,
                                                        int64_t in_stride,
                                                        void *  out,
                                                        int64_t out_offset,
                                                        int64_t out_stride,
                                                        int64_t x0,
                                                        int64_t x1,
                                                        void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_gelutanh(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::GeluErf>(void *  in,
                                                       int64_t in_offset,
                                                       int64_t in_stride,
                                                       void *  out,
                                                       int64_t out_offset,
                                                       int64_t out_stride,
                                                       int64_t x0,
                                                       int64_t x1,
                                                       void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const auto * unary_cfg = static_cast<const spe_unary_config *>(config);
    const bool   quick     = unary_cfg && unary_cfg->precision_mode == 1;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (quick) {
            _spe_unary_f32f32_quickgelu(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f32f32_geluerf(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<_spe_fp16_, float, spe_unary_op::Exp>(void *  in,
                                                        int64_t in_offset,
                                                        int64_t in_stride,
                                                        void *  out,
                                                        int64_t out_offset,
                                                        int64_t out_stride,
                                                        int64_t x0,
                                                        int64_t x1,
                                                        void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (precision_mode == 0) {
            _spe_unary_f16f32_exp_hp(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f16f32_exp_lp(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Exp>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (precision_mode == 0) {
            _spe_unary_f32f32_exp_hp(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f32f32_exp_lp(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Sqrt>(void *  in,
                                                    int64_t in_offset,
                                                    int64_t in_stride,
                                                    void *  out,
                                                    int64_t out_offset,
                                                    int64_t out_stride,
                                                    int64_t x0,
                                                    int64_t x1,
                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_sqrt(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Reciprocal>(void *  in,
                                                          int64_t in_offset,
                                                          int64_t in_stride,
                                                          void *  out,
                                                          int64_t out_offset,
                                                          int64_t out_stride,
                                                          int64_t x0,
                                                          int64_t x1,
                                                          void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_reciprocal(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::RSqrt>(void *  in,
                                                     int64_t in_offset,
                                                     int64_t in_stride,
                                                     void *  out,
                                                     int64_t out_offset,
                                                     int64_t out_stride,
                                                     int64_t x0,
                                                     int64_t x1,
                                                     void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        ReciprocalSqrtRow(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Abs>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_abs(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Neg>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_neg(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Log>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_log(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Sin>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_sin(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Cos>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f32f32_cos(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<float, float, spe_unary_op::Erf>(void *  in,
                                                   int64_t in_offset,
                                                   int64_t in_stride,
                                                   void *  out,
                                                   int64_t out_offset,
                                                   int64_t out_stride,
                                                   int64_t x0,
                                                   int64_t x1,
                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<float *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<float *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        ErfRow(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_relu(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu>(void *  in,
                                                                   int64_t in_offset,
                                                                   int64_t in_stride,
                                                                   void *  out,
                                                                   int64_t out_offset,
                                                                   int64_t out_stride,
                                                                   int64_t x0,
                                                                   int64_t x1,
                                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg  = (spe_unary_config *) config;
    const _spe_fp16_         relu_min   = (_spe_fp16_) (0);
    const _spe_fp16_         relu_alpha = (_spe_fp16_) (unary_cfg->parameters.LeakyRelu.alpha);
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        // max(0, x) + a * min(0, x)
        _spe_unary_f16f16_leakyrelu(in_ptr, out_ptr, x1, relu_min, relu_alpha);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_tanh(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_sigmoid(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid>(void *  in,
                                                                     int64_t in_offset,
                                                                     int64_t in_stride,
                                                                     void *  out,
                                                                     int64_t out_offset,
                                                                     int64_t out_stride,
                                                                     int64_t x0,
                                                                     int64_t x1,
                                                                     void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const _spe_fp16_         alpha     = _spe_fp16_(unary_cfg->parameters.HardSigmoid.alpha);
    const _spe_fp16_         beta      = _spe_fp16_(unary_cfg->parameters.HardSigmoid.beta);
    _spe_fp16_               temp_min  = (_spe_fp16_) (0);
    _spe_fp16_               temp_max  = (_spe_fp16_) (1);
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_hardsigmoid(in_ptr, out_ptr, x1, alpha, beta, temp_min, temp_max);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Swish.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_swish(in_ptr, out_ptr, x1, alpha);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish>(void *  in,
                                                                   int64_t in_offset,
                                                                   int64_t in_stride,
                                                                   void *  out,
                                                                   int64_t out_offset,
                                                                   int64_t out_stride,
                                                                   int64_t x0,
                                                                   int64_t x1,
                                                                   void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = (float) (unary_cfg->parameters.HardSigmoid.alpha);
    const float              beta      = (float) (unary_cfg->parameters.HardSigmoid.beta);
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_hardswish(in_ptr, out_ptr, x1, alpha, beta);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_elu(in_ptr, out_ptr, x1, alpha);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Selu.alpha;
    const float              gamma     = unary_cfg->parameters.Selu.gamma;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_selu(in_ptr, out_ptr, x1, alpha, gamma);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh>(void *  in,
                                                                  int64_t in_offset,
                                                                  int64_t in_stride,
                                                                  void *  out,
                                                                  int64_t out_offset,
                                                                  int64_t out_stride,
                                                                  int64_t x0,
                                                                  int64_t x1,
                                                                  void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_gelutanh(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const auto * unary_cfg = static_cast<const spe_unary_config *>(config);
    const bool   quick     = unary_cfg && unary_cfg->precision_mode == 1;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (quick) {
            _spe_unary_f16f16_quickgelu(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f16f16_geluerf(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        if (precision_mode == 0) {
            _spe_unary_f16f16_exp_hp(in_ptr, out_ptr, x1);
        } else {
            _spe_unary_f16f16_exp_lp(in_ptr, out_ptr, x1);
        }
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_sqrt(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_reciprocal(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        ReciprocalSqrtRow(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_abs(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_neg(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Log>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_log(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_sin(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        _spe_unary_f16f16_cos(in_ptr, out_ptr, x1);
    }
}

template <>
void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config) {
    if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
        return;
    }
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(in) + in_offset + row * in_stride);
        auto * out_ptr = reinterpret_cast<_spe_fp16_ *>(static_cast<int8_t *>(out) + out_offset + row * out_stride);
        ErfRow(in_ptr, out_ptr, x1);
    }
}

namespace {
template <typename T> void AbsRowRvv(const T * in_ptr, T * out_ptr, int64_t cols) {
    if constexpr (std::is_same_v<T, double>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e64m8(cols - col);
            __riscv_vse64_v_f64m8(out_ptr + col, __riscv_vfabs_v_f64m8(__riscv_vle64_v_f64m8(in_ptr + col, vl), vl),
                                  vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int8_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e8m8(cols - col);
            const auto   v   = __riscv_vle8_v_i8m8(in_ptr + col, vl);
            const auto   neg = __riscv_vrsub_vx_i8m8(v, 0, vl);
            __riscv_vse8_v_i8m8(out_ptr + col, __riscv_vmax_vv_i8m8(v, neg, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int16_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e16m8(cols - col);
            const auto   v   = __riscv_vle16_v_i16m8(in_ptr + col, vl);
            const auto   neg = __riscv_vrsub_vx_i16m8(v, 0, vl);
            __riscv_vse16_v_i16m8(out_ptr + col, __riscv_vmax_vv_i16m8(v, neg, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int32_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e32m8(cols - col);
            const auto   v   = __riscv_vle32_v_i32m8(in_ptr + col, vl);
            const auto   neg = __riscv_vrsub_vx_i32m8(v, 0, vl);
            __riscv_vse32_v_i32m8(out_ptr + col, __riscv_vmax_vv_i32m8(v, neg, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int64_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e64m8(cols - col);
            const auto   v   = __riscv_vle64_v_i64m8(in_ptr + col, vl);
            const auto   neg = __riscv_vrsub_vx_i64m8(v, 0, vl);
            __riscv_vse64_v_i64m8(out_ptr + col, __riscv_vmax_vv_i64m8(v, neg, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e8m8(cols - col);
            __riscv_vse8_v_u8m8(out_ptr + col, __riscv_vle8_v_u8m8(in_ptr + col, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e16m8(cols - col);
            __riscv_vse16_v_u16m8(out_ptr + col, __riscv_vle16_v_u16m8(in_ptr + col, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e32m8(cols - col);
            __riscv_vse32_v_u32m8(out_ptr + col, __riscv_vle32_v_u32m8(in_ptr + col, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else {
        static_assert(std::is_same_v<T, uint64_t>);
        for (int64_t col = 0; col < cols;) {
            const size_t vl = __riscv_vsetvl_e64m8(cols - col);
            __riscv_vse64_v_u64m8(out_ptr + col, __riscv_vle64_v_u64m8(in_ptr + col, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    }
}
}  // namespace

#define DEFINE_RVV_ABS_2D(T)                                                                                   \
    template <>                                                                                                \
    void spe_unary_2d<T, T, spe_unary_op::Abs>(void * in, int64_t in_offset, int64_t in_stride, void * out,    \
                                               int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, \
                                               void * config) {                                                \
        (void) config;                                                                                         \
        if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {                                                  \
            return;                                                                                            \
        }                                                                                                      \
        for (int64_t row = 0; row < x0; ++row) {                                                               \
            const auto * in_ptr  = spekernel_ext::pointwise_detail::Row<T>(in, in_offset, in_stride, row);     \
            auto *       out_ptr = spekernel_ext::pointwise_detail::Row<T>(out, out_offset, out_stride, row);  \
            AbsRowRvv(in_ptr, out_ptr, x1);                                                                    \
        }                                                                                                      \
    }

DEFINE_RVV_ABS_2D(double)
DEFINE_RVV_ABS_2D(int8_t)
DEFINE_RVV_ABS_2D(uint8_t)
DEFINE_RVV_ABS_2D(int16_t)
DEFINE_RVV_ABS_2D(uint16_t)
DEFINE_RVV_ABS_2D(int32_t)
DEFINE_RVV_ABS_2D(uint32_t)
DEFINE_RVV_ABS_2D(int64_t)
DEFINE_RVV_ABS_2D(uint64_t)

#undef DEFINE_RVV_ABS_2D

namespace {

// Above 2^23 all finite FP32 values are integral. Exclude them and
// non-finite inputs from integer conversion, and keep the input sign on zero.
template <unsigned Mode, typename T> void RoundRowRvv(const T * in_ptr, T * out_ptr, int64_t cols) {
    for (int64_t col = 0; col < cols;) {
        const size_t vl = __riscv_vsetvl_e32m4(cols - col);
        vfloat32m4_t vx;
        if constexpr (std::is_same_v<T, float>) {
            vx = __riscv_vle32_v_f32m4(in_ptr + col, vl);
        } else {
            vx = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(in_ptr + col, vl), vl);
        }
        const auto ax      = __riscv_vfabs_v_f32m4(vx, vl);
        const auto small   = __riscv_vmflt_vf_f32m4_b8(ax, 8388608.0f, vl);
        const auto zero    = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        const auto vx_safe = __riscv_vmerge_vvm_f32m4(zero, vx, small, vl);
        const auto vi      = __riscv_vfcvt_x_f_v_i32m4_rm(vx_safe, Mode, vl);
        const auto vf      = __riscv_vfsgnj_vv_f32m4(__riscv_vfcvt_f_x_v_f32m4(vi, vl), vx, vl);
        const auto vr      = __riscv_vmerge_vvm_f32m4(vx, vf, small, vl);
        if constexpr (std::is_same_v<T, float>) {
            __riscv_vse32_v_f32m4(out_ptr + col, vr, vl);
        } else {
            __riscv_vse16_v_f16m2(out_ptr + col, __riscv_vfncvt_f_f_w_f16m2(vr, vl), vl);
        }
        col += static_cast<int64_t>(vl);
    }
}

// Widen each input by one precision for x / (1 + |x|). In particular,
// adding 1 in FP32 can lose it entirely near 2^24. Keep the division
// for infinities too, matching the scalar Inf/Inf -> NaN result.
template <typename T> void SoftsignRowRvv(const T * in, T * out, int64_t cols) {
    for (int64_t i = 0; i < cols;) {
        const size_t vl = __riscv_vsetvl_e32m4(cols - i);
        if constexpr (std::is_same_v<T, float>) {
            const auto x = __riscv_vfwcvt_f_f_v_f64m8(__riscv_vle32_v_f32m4(in + i, vl), vl);
            const auto d = __riscv_vfadd_vf_f64m8(__riscv_vfabs_v_f64m8(x, vl), 1.0, vl);
            const auto y = __riscv_vfdiv_vv_f64m8(x, d, vl);
            __riscv_vse32_v_f32m4(out + i, __riscv_vfncvt_f_f_w_f32m4(y, vl), vl);
        } else {
            const auto x = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(in + i, vl), vl);
            // For the smallest half subnormal, 1 + |x| can round to 1 in
            // FP32. Keep it strictly larger so directed rounding of the
            // quotient can still distinguish this result from x itself.
            const auto d = __riscv_vfadd_vf_f32m4_rm(__riscv_vfabs_v_f32m4(x, vl), 1.f, __RISCV_FRM_RUP, vl);
            const auto y = __riscv_vfdiv_vv_f32m4(x, d, vl);
            __riscv_vse16_v_f16m2(out + i, __riscv_vfncvt_f_f_w_f16m2(y, vl), vl);
        }
        i += vl;
    }
}

template <typename T> void ThresholdedReluRowRvv(const T * in_ptr, T * out_ptr, int64_t cols, float alpha) {
    if constexpr (std::is_same_v<T, float>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl   = __riscv_vsetvl_e32m8(cols - col);
            const auto   vx   = __riscv_vle32_v_f32m8(in_ptr + col, vl);
            const auto   keep = __riscv_vmfgt_vf_f32m8_b4(vx, alpha, vl);
            const auto   zero = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            __riscv_vse32_v_f32m8(out_ptr + col, __riscv_vmerge_vvm_f32m8(zero, vx, keep, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    } else {
        static_assert(std::is_same_v<T, _spe_fp16_>);
        for (int64_t col = 0; col < cols;) {
            const size_t vl     = __riscv_vsetvl_e16m4(cols - col);
            const auto   vx_f16 = __riscv_vle16_v_f16m4(in_ptr + col, vl);
            const auto   vx_f32 = __riscv_vfwcvt_f_f_v_f32m8(vx_f16, vl);
            const auto   keep   = __riscv_vmfgt_vf_f32m8_b4(vx_f32, alpha, vl);
            const auto   zero   = __riscv_vfmv_v_f_f16m4(static_cast<_spe_fp16_>(0.0f), vl);
            __riscv_vse16_v_f16m4(out_ptr + col, __riscv_vmerge_vvm_f16m4(zero, vx_f16, keep, vl), vl);
            col += static_cast<int64_t>(vl);
        }
    }
}

template <typename T> void SignRowRvv(const T * in_ptr, T * out_ptr, int64_t cols) {
    if constexpr (std::is_same_v<T, float>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e32m8(cols - col);
            const auto   vx  = __riscv_vle32_v_f32m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmfgt_vf_f32m8_b4(vx, 0.0f, vl);
            const auto   neg = __riscv_vmflt_vf_f32m8_b4(vx, 0.0f, vl);
            auto         vr  = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            vr               = __riscv_vfmerge_vfm_f32m8(vr, 1.0f, pos, vl);
            vr               = __riscv_vfmerge_vfm_f32m8(vr, -1.0f, neg, vl);
            __riscv_vse32_v_f32m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        const _spe_fp16_ zero_h = static_cast<_spe_fp16_>(0.0f);
        const _spe_fp16_ pos_h  = static_cast<_spe_fp16_>(1.0f);
        const _spe_fp16_ neg_h  = static_cast<_spe_fp16_>(-1.0f);
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e16m8(cols - col);
            const auto   vx  = __riscv_vle16_v_f16m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmfgt_vf_f16m8_b2(vx, zero_h, vl);
            const auto   neg = __riscv_vmflt_vf_f16m8_b2(vx, zero_h, vl);
            auto         vr  = __riscv_vfmv_v_f_f16m8(zero_h, vl);
            vr               = __riscv_vfmerge_vfm_f16m8(vr, pos_h, pos, vl);
            vr               = __riscv_vfmerge_vfm_f16m8(vr, neg_h, neg, vl);
            __riscv_vse16_v_f16m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int8_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e8m8(cols - col);
            const auto   vx  = __riscv_vle8_v_i8m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmsgt_vx_i8m8_b1(vx, 0, vl);
            const auto   neg = __riscv_vmslt_vx_i8m8_b1(vx, 0, vl);
            auto         vr  = __riscv_vmv_v_x_i8m8(0, vl);
            vr               = __riscv_vmerge_vxm_i8m8(vr, 1, pos, vl);
            vr               = __riscv_vmerge_vxm_i8m8(vr, -1, neg, vl);
            __riscv_vse8_v_i8m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int16_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e16m8(cols - col);
            const auto   vx  = __riscv_vle16_v_i16m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmsgt_vx_i16m8_b2(vx, 0, vl);
            const auto   neg = __riscv_vmslt_vx_i16m8_b2(vx, 0, vl);
            auto         vr  = __riscv_vmv_v_x_i16m8(0, vl);
            vr               = __riscv_vmerge_vxm_i16m8(vr, 1, pos, vl);
            vr               = __riscv_vmerge_vxm_i16m8(vr, -1, neg, vl);
            __riscv_vse16_v_i16m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int32_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e32m8(cols - col);
            const auto   vx  = __riscv_vle32_v_i32m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmsgt_vx_i32m8_b4(vx, 0, vl);
            const auto   neg = __riscv_vmslt_vx_i32m8_b4(vx, 0, vl);
            auto         vr  = __riscv_vmv_v_x_i32m8(0, vl);
            vr               = __riscv_vmerge_vxm_i32m8(vr, 1, pos, vl);
            vr               = __riscv_vmerge_vxm_i32m8(vr, -1, neg, vl);
            __riscv_vse32_v_i32m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, int64_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e64m8(cols - col);
            const auto   vx  = __riscv_vle64_v_i64m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmsgt_vx_i64m8_b8(vx, 0, vl);
            const auto   neg = __riscv_vmslt_vx_i64m8_b8(vx, 0, vl);
            auto         vr  = __riscv_vmv_v_x_i64m8(0, vl);
            vr               = __riscv_vmerge_vxm_i64m8(vr, 1, pos, vl);
            vr               = __riscv_vmerge_vxm_i64m8(vr, -1, neg, vl);
            __riscv_vse64_v_i64m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e8m8(cols - col);
            const auto   vx  = __riscv_vle8_v_u8m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmsne_vx_u8m8_b1(vx, 0, vl);
            const auto   vr  = __riscv_vmerge_vxm_u8m8(__riscv_vmv_v_x_u8m8(0, vl), 1, pos, vl);
            __riscv_vse8_v_u8m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e16m8(cols - col);
            const auto   vx  = __riscv_vle16_v_u16m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmsne_vx_u16m8_b2(vx, 0, vl);
            const auto   vr  = __riscv_vmerge_vxm_u16m8(__riscv_vmv_v_x_u16m8(0, vl), 1, pos, vl);
            __riscv_vse16_v_u16m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e32m8(cols - col);
            const auto   vx  = __riscv_vle32_v_u32m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmsne_vx_u32m8_b4(vx, 0, vl);
            const auto   vr  = __riscv_vmerge_vxm_u32m8(__riscv_vmv_v_x_u32m8(0, vl), 1, pos, vl);
            __riscv_vse32_v_u32m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    } else {
        static_assert(std::is_same_v<T, uint64_t>);
        for (int64_t col = 0; col < cols;) {
            const size_t vl  = __riscv_vsetvl_e64m8(cols - col);
            const auto   vx  = __riscv_vle64_v_u64m8(in_ptr + col, vl);
            const auto   pos = __riscv_vmsne_vx_u64m8_b8(vx, 0, vl);
            const auto   vr  = __riscv_vmerge_vxm_u64m8(__riscv_vmv_v_x_u64m8(0, vl), 1, pos, vl);
            __riscv_vse64_v_u64m8(out_ptr + col, vr, vl);
            col += static_cast<int64_t>(vl);
        }
    }
}

template <typename T> void ShrinkRowRvv(const T * in_ptr, T * out_ptr, int64_t cols, float bias, float lambd) {
    for (int64_t col = 0; col < cols;) {
        const size_t vl = __riscv_vsetvl_e32m4(cols - col);
        vfloat32m4_t vf;
        if constexpr (std::is_same_v<T, float>) {
            vf = __riscv_vle32_v_f32m4(in_ptr + col, vl);
        } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
            vf = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(in_ptr + col, vl), vl);
        } else if constexpr (std::is_same_v<T, int8_t>) {
            vf = __riscv_vfcvt_f_x_v_f32m4(__riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(in_ptr + col, vl), vl), vl);
        } else if constexpr (std::is_same_v<T, uint8_t>) {
            vf = __riscv_vfcvt_f_xu_v_f32m4(__riscv_vzext_vf4_u32m4(__riscv_vle8_v_u8m1(in_ptr + col, vl), vl), vl);
        } else if constexpr (std::is_same_v<T, int16_t>) {
            vf = __riscv_vfcvt_f_x_v_f32m4(__riscv_vsext_vf2_i32m4(__riscv_vle16_v_i16m2(in_ptr + col, vl), vl), vl);
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            vf = __riscv_vfcvt_f_xu_v_f32m4(__riscv_vzext_vf2_u32m4(__riscv_vle16_v_u16m2(in_ptr + col, vl), vl), vl);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            vf = __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4(in_ptr + col, vl), vl);
        } else if constexpr (std::is_same_v<T, uint32_t>) {
            vf = __riscv_vfcvt_f_xu_v_f32m4(__riscv_vle32_v_u32m4(in_ptr + col, vl), vl);
        } else if constexpr (std::is_same_v<T, int64_t>) {
            vf = __riscv_vfncvt_f_x_w_f32m4(__riscv_vle64_v_i64m8(in_ptr + col, vl), vl);
        } else {
            static_assert(std::is_same_v<T, uint64_t>);
            vf = __riscv_vfncvt_f_xu_w_f32m4(__riscv_vle64_v_u64m8(in_ptr + col, vl), vl);
        }
        const auto gt  = __riscv_vmfgt_vf_f32m4_b8(vf, lambd, vl);
        const auto lt  = __riscv_vmflt_vf_f32m4_b8(vf, -lambd, vl);
        const auto sub = __riscv_vfsub_vf_f32m4(vf, bias, vl);
        const auto add = __riscv_vfadd_vf_f32m4(vf, bias, vl);
        auto       vr  = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vr             = __riscv_vmerge_vvm_f32m4(vr, sub, gt, vl);
        vr             = __riscv_vmerge_vvm_f32m4(vr, add, lt, vl);
        if constexpr (std::is_same_v<T, float>) {
            __riscv_vse32_v_f32m4(out_ptr + col, vr, vl);
        } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
            __riscv_vse16_v_f16m2(out_ptr + col, __riscv_vfncvt_f_f_w_f16m2(vr, vl), vl);
        } else if constexpr (std::is_same_v<T, int8_t>) {
            const auto i16 = __riscv_vncvt_x_x_w_i16m2(__riscv_vfcvt_rtz_x_f_v_i32m4(vr, vl), vl);
            __riscv_vse8_v_i8m1(out_ptr + col, __riscv_vncvt_x_x_w_i8m1(i16, vl), vl);
        } else if constexpr (std::is_same_v<T, uint8_t>) {
            const auto u16 = __riscv_vncvt_x_x_w_u16m2(__riscv_vfcvt_rtz_xu_f_v_u32m4(vr, vl), vl);
            __riscv_vse8_v_u8m1(out_ptr + col, __riscv_vncvt_x_x_w_u8m1(u16, vl), vl);
        } else if constexpr (std::is_same_v<T, int16_t>) {
            __riscv_vse16_v_i16m2(out_ptr + col, __riscv_vncvt_x_x_w_i16m2(__riscv_vfcvt_rtz_x_f_v_i32m4(vr, vl), vl),
                                  vl);
        } else if constexpr (std::is_same_v<T, uint16_t>) {
            __riscv_vse16_v_u16m2(out_ptr + col, __riscv_vncvt_x_x_w_u16m2(__riscv_vfcvt_rtz_xu_f_v_u32m4(vr, vl), vl),
                                  vl);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            __riscv_vse32_v_i32m4(out_ptr + col, __riscv_vfcvt_rtz_x_f_v_i32m4(vr, vl), vl);
        } else if constexpr (std::is_same_v<T, uint32_t>) {
            __riscv_vse32_v_u32m4(out_ptr + col, __riscv_vfcvt_rtz_xu_f_v_u32m4(vr, vl), vl);
        } else if constexpr (std::is_same_v<T, int64_t>) {
            __riscv_vse64_v_i64m8(out_ptr + col, __riscv_vfwcvt_rtz_x_f_v_i64m8(vr, vl), vl);
        } else {
            static_assert(std::is_same_v<T, uint64_t>);
            __riscv_vse64_v_u64m8(out_ptr + col, __riscv_vfwcvt_rtz_xu_f_v_u64m8(vr, vl), vl);
        }
        col += static_cast<int64_t>(vl);
    }
}

// All exponents passed here are in [-126, 127].
inline vfloat32m2_t Pow2Normal(vint32m2_t n, size_t vl) {
    return __riscv_vreinterpret_v_i32m2_f32m2(__riscv_vsll_vx_i32m2(__riscv_vadd_vx_i32m2(n, 127, vl), 23, vl));
}

// Reduce by the nearest multiple of ln(2). Keep expm1(r) separate from
// the 1 so the n == 0 case retains small inputs, including subnormals.
template <bool MinusOne> inline vfloat32m2_t ExpReduced(vfloat32m2_t x, size_t vl) {
    const auto & c = SpeErfConstants_RVV;
    // Saturate only beyond the points that round to -1 / infinity (expm1)
    // or zero (the negative tail of Softplus).
    x              = __riscv_vfmax_vf_f32m2(x, MinusOne ? -18.f : -104.f, vl);
    if constexpr (MinusOne) {
        x = __riscv_vfmin_vf_f32m2(x, 89.f, vl);
    }
    const auto n =
        __riscv_vfcvt_x_f_v_i32m2_rm(__riscv_vfmul_vf_f32m2(x, c.Exp_Log2Reciprocal, vl), __RISCV_FRM_RNE, vl);
    const auto nf = __riscv_vfcvt_f_x_v_f32m2(n, vl);
    auto       r  = __riscv_vfmacc_vf_f32m2(x, c.Exp_log2_hi, nf, vl);
    r             = __riscv_vfmacc_vf_f32m2(r, c.Exp_log2_lo, nf, vl);
    // Chebyshev interpolation of (expm1(r) - r) / r^2 on [-ln(2)/2, ln(2)/2].
    auto p        = __riscv_vfmv_v_f_f32m2(2.485957822e-05f, vl);
    for (float k : { 0.0001989927396f, 0.001388885405f, 0.008333298484f, 0.04166666672f, 0.1666666672f, 0.5f }) {
        p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(k, vl), vl);
    }
    p = __riscv_vfmacc_vv_f32m2(r, __riscv_vfmul_vv_f32m2(r, r, vl), p, vl);
    if constexpr (MinusOne) {
        // Split 2^128 to keep finite values just below the overflow threshold.
        const auto s    = Pow2Normal(__riscv_vmin_vx_i32m2(n, 127, vl), vl);
        // s - 1 is exact for n in [-24, 24]. Below that interval,
        // form exp(x) first to preserve the rounding transition at -1.
        auto       y    = __riscv_vfmacc_vv_f32m2(__riscv_vfsub_vf_f32m2(s, 1.f, vl), s, p, vl);
        const auto tiny = __riscv_vmslt_vx_i32m2_b16(n, -24, vl);
        y               = __riscv_vfsub_vf_f32m2_mu(tiny, y, __riscv_vfmacc_vv_f32m2(s, s, p, vl), 1.f, vl);
        return __riscv_vfadd_vv_f32m2_mu(__riscv_vmseq_vx_i32m2_b16(n, 128, vl), y, y, y, vl);
    } else {
        // exp(r) can be below 1. Leave one bit of headroom so the first
        // product stays normal and only the final scaling can underflow.
        const auto first = __riscv_vmax_vx_i32m2(n, -125, vl);
        const auto s     = Pow2Normal(first, vl);
        return __riscv_vfmul_vv_f32m2(__riscv_vfmacc_vv_f32m2(s, s, p, vl),
                                      Pow2Normal(__riscv_vsub_vv_i32m2(n, first, vl), vl), vl);
    }
}

// For x > -1, normalize 1+x to [sqrt(0.5), sqrt(2)). Use the rounded
// sum only to choose n, then form r = 2^-n*x + (2^-n - 1) from x itself.
inline vfloat32m2_t Log1pReduced(vfloat32m2_t x, size_t vl) {
    const auto bits = __riscv_vreinterpret_v_f32m2_i32m2(__riscv_vfadd_vf_f32m2(x, 1.f, vl));
    const auto n    = __riscv_vsra_vx_i32m2(__riscv_vsub_vx_i32m2(bits, 0x3f3504f3, vl), 23, vl);
    // n can be 128 for finite FP32 inputs. Construct 2^(2-n) before scaling.
    const auto s    = __riscv_vfmul_vf_f32m2(Pow2Normal(__riscv_vrsub_vx_i32m2(n, 2, vl), vl), .25f, vl);
    const auto r    = __riscv_vfmacc_vv_f32m2(__riscv_vfsub_vf_f32m2(s, 1.f, vl), x, s, vl);
    // Chebyshev interpolation of (log1p(r) - r) / r^2 over the reduced interval.
    auto       p    = __riscv_vfmv_v_f_f32m2(0.06769024114f, vl);
    for (float k : { -0.1155728788f, 0.1181213614f, -0.1242081447f, 0.1423231786f, -0.1666753677f, 0.2000144672f,
                     -0.2500001094f, 0.3333332279f, -0.5f }) {
        p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(k, vl), vl);
    }
    const auto & c    = SpeErfConstants_RVV;
    const auto   nf   = __riscv_vfcvt_f_x_v_f32m2(n, vl);
    auto         tail = __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vf_f32m2(nf, -c.Exp_log2_lo, vl),
                                                __riscv_vfmul_vv_f32m2(r, r, vl), p, vl);
    return __riscv_vfmacc_vf_f32m2(__riscv_vfadd_vv_f32m2(r, tail, vl), -c.Exp_log2_hi, nf, vl);
}

template <spe_unary_op Op> inline vfloat32m2_t EvalExpLog(vfloat32m2_t x, size_t vl) {
    vfloat32m2_t y;
    if constexpr (Op == spe_unary_op::Softplus) {
        const auto neg_abs = __riscv_vfneg_v_f32m2(__riscv_vfabs_v_f32m2(x, vl), vl);
        y = __riscv_vfadd_vv_f32m2(__riscv_vfmax_vf_f32m2(x, 0.f, vl), Log1pReduced(ExpReduced<false>(neg_abs, vl), vl),
                                   vl);
    } else if constexpr (Op == spe_unary_op::Expm1) {
        y = ExpReduced<true>(x, vl);
    } else {
        static_assert(Op == spe_unary_op::Log1p);
        const auto valid   = __riscv_vmand_mm_b16(__riscv_vmfgt_vf_f32m2_b16(x, -1.f, vl),
                                                  __riscv_vmflt_vf_f32m2_b16(x, INFINITY, vl), vl);
        const auto invalid = __riscv_vmnot_m_b16(valid, vl);
        y                  = Log1pReduced(__riscv_vfmerge_vfm_f32m2(x, 0.f, invalid, vl), vl);
        y                  = __riscv_vfmerge_vfm_f32m2(y, NAN, invalid, vl);
        y                  = __riscv_vfmerge_vfm_f32m2(y, -INFINITY, __riscv_vmfeq_vf_f32m2_b16(x, -1.f, vl), vl);
        y                  = __riscv_vfmerge_vfm_f32m2(y, INFINITY, __riscv_vmfeq_vf_f32m2_b16(x, INFINITY, vl), vl);
    }
    if constexpr (Op != spe_unary_op::Softplus) {
        y = __riscv_vmerge_vvm_f32m2(y, x, __riscv_vmfeq_vf_f32m2_b16(x, 0.f, vl), vl);
    }
    return __riscv_vfmerge_vfm_f32m2(y, NAN, __riscv_vmfne_vv_f32m2_b16(x, x, vl), vl);
}

template <spe_unary_op Op, typename T> void ExpLogRow(const T * in, T * out, int64_t cols) {
    for (int64_t i = 0; i < cols;) {
        const size_t vl = __riscv_vsetvl_e32m2(cols - i);
        if constexpr (std::is_same_v<T, float>) {
            const auto x = __riscv_vle32_v_f32m2(in + i, vl);
            __riscv_vse32_v_f32m2(out + i, EvalExpLog<Op>(x, vl), vl);
        } else {
            const auto x      = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(in + i, vl), vl);
            const auto y      = EvalExpLog<Op>(x, vl);
            // The FP32 approximations can straddle a half rounding midpoint.
            // Leave those inputs intact for the double reference, even in place.
            auto       repair = HalfRoundingBoundary(__riscv_vfabs_v_f32m2(y, vl), 2, vl);
            const auto result = __riscv_vfncvt_f_f_w_f16m1(y, vl);
            __riscv_vse16_v_f16m1_m(__riscv_vmnot_m_b16(repair, vl), out + i, result, vl);
            for (auto j = __riscv_vfirst_m_b16(repair, vl); j >= 0; j = __riscv_vfirst_m_b16(repair, vl)) {
                repair  = __riscv_vmandn_mm_b16(repair, __riscv_vmsif_m_b16(repair, vl), vl);
                T value = in[i + j];
                scalar::spe_unary_2d<T, T, Op>(&value, 0, sizeof(T), out + i + j, 0, sizeof(T), 1, 1, nullptr);
            }
        }
        i += vl;
    }
}

template <typename T> void MishRowRvv(const T * in_ptr, T * out_ptr, int64_t cols) {
    const auto & c = SpeSigmoidConstants;
    for (int64_t col = 0; col < cols;) {
        const size_t vl = __riscv_vsetvl_e32m4(cols - col);
        vfloat32m4_t vx;
        if constexpr (std::is_same_v<T, float>) {
            vx = __riscv_vle32_v_f32m4(in_ptr + col, vl);
        } else {
            vx = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(in_ptr + col, vl), vl);
        }
        const auto vz        = __riscv_vfabs_v_f32m4(vx, vl);
        const auto underflow = __riscv_vmfge_vf_f32m4_b8(vz, c.vdenorm_cutoff, vl);
        const auto z_clamped = __riscv_vfmin_vf_f32m4(vz, c.vdenorm_cutoff, vl);
        const auto zc        = __riscv_vfmerge_vfm_f32m4(z_clamped, 0.0f, underflow, vl);
        const auto vn_biased =
            __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(zc, c.vminus_log2e, vl), c.vmagic_bias, vl);
        const auto vs = __riscv_vreinterpret_v_u32m4_f32m4(
            __riscv_vsll_vx_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(vn_biased), 23, vl));
        const auto vn = __riscv_vfsub_vf_f32m4(vn_biased, c.vmagic_bias, vl);
        auto       vt = __riscv_vfmacc_vf_f32m4(zc, c.vln2_hi, vn, vl);
        vt            = __riscv_vfmacc_vf_f32m4(vt, c.vln2_lo, vn, vl);
        auto vp       = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(vt, c.vc5, vl), c.vc4, vl);
        vp            = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(vt, vp, vl), c.vc3, vl);
        vp            = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(vt, vp, vl), c.vc2, vl);
        vp            = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(vt, vp, vl), c.vc1, vl);
        auto vu       = __riscv_vfmacc_vv_f32m4(vs, __riscv_vfmul_vv_f32m4(vs, vt, vl), vp, vl);
        vu            = __riscv_vfmerge_vfm_f32m4(vu, 0.0f, underflow, vl);

        const auto u2      = __riscv_vfmul_vv_f32m4(vu, vu, vl);
        const auto two_u   = __riscv_vfadd_vv_f32m4(vu, vu, vl);
        const auto num_pos = __riscv_vfadd_vf_f32m4(two_u, 1.0f, vl);
        const auto den_pos = __riscv_vfmacc_vf_f32m4(num_pos, 2.0f, u2, vl);
        const auto num_neg = __riscv_vfadd_vv_f32m4(u2, two_u, vl);
        const auto den_neg = __riscv_vfadd_vf_f32m4(num_neg, 2.0f, vl);
        const auto is_neg  = __riscv_vmflt_vf_f32m4_b8(vx, 0.0f, vl);
        const auto num     = __riscv_vmerge_vvm_f32m4(num_pos, num_neg, is_neg, vl);
        const auto den     = __riscv_vmerge_vvm_f32m4(den_pos, den_neg, is_neg, vl);
        const auto vr      = __riscv_vfmul_vv_f32m4(vx, __riscv_vfdiv_vv_f32m4(num, den, vl), vl);
        if constexpr (std::is_same_v<T, float>) {
            __riscv_vse32_v_f32m4(out_ptr + col, vr, vl);
        } else {
            __riscv_vse16_v_f16m2(out_ptr + col, __riscv_vfncvt_f_f_w_f16m2(vr, vl), vl);
        }
        col += static_cast<int64_t>(vl);
    }
}

}  // namespace

#define DEFINE_RVV_SIMPLE_UNARY_2D(T, OP, ROW_FN)                                                             \
    template <>                                                                                               \
    void spe_unary_2d<T, T, spe_unary_op::OP>(void * in, int64_t in_offset, int64_t in_stride, void * out,    \
                                              int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, \
                                              void * config) {                                                \
        (void) config;                                                                                        \
        if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {                                                 \
            return;                                                                                           \
        }                                                                                                     \
        for (int64_t row = 0; row < x0; ++row) {                                                              \
            const auto * in_ptr  = spekernel_ext::pointwise_detail::Row<T>(in, in_offset, in_stride, row);    \
            auto *       out_ptr = spekernel_ext::pointwise_detail::Row<T>(out, out_offset, out_stride, row); \
            ROW_FN(in_ptr, out_ptr, x1);                                                                      \
        }                                                                                                     \
    }

#define DEFINE_RVV_THRESHOLDED_RELU_2D(T)                                                                      \
    template <>                                                                                                \
    void spe_unary_2d<T, T, spe_unary_op::ThresholdedRelu>(void * in, int64_t in_offset, int64_t in_stride,    \
                                                           void * out, int64_t out_offset, int64_t out_stride, \
                                                           int64_t x0, int64_t x1, void * config) {            \
        if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {                                                  \
            return;                                                                                            \
        }                                                                                                      \
        const auto * unary_cfg = static_cast<const spe_unary_config *>(config);                                \
        const float  alpha     = unary_cfg ? unary_cfg->parameters.ThresholdedRelu.alpha : 1.0f;               \
        for (int64_t row = 0; row < x0; ++row) {                                                               \
            const auto * in_ptr  = spekernel_ext::pointwise_detail::Row<T>(in, in_offset, in_stride, row);     \
            auto *       out_ptr = spekernel_ext::pointwise_detail::Row<T>(out, out_offset, out_stride, row);  \
            ThresholdedReluRowRvv(in_ptr, out_ptr, x1, alpha);                                                 \
        }                                                                                                      \
    }

#define DEFINE_RVV_SHRINK_2D(T)                                                                                   \
    template <>                                                                                                   \
    void spe_unary_2d<T, T, spe_unary_op::Shrink>(void * in, int64_t in_offset, int64_t in_stride, void * out,    \
                                                  int64_t out_offset, int64_t out_stride, int64_t x0, int64_t x1, \
                                                  void * config) {                                                \
        if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {                                                     \
            return;                                                                                               \
        }                                                                                                         \
        const auto * unary_cfg = static_cast<const spe_unary_config *>(config);                                   \
        const float  bias      = unary_cfg ? unary_cfg->parameters.Shrink.bias : 0.0f;                            \
        const float  lambd     = unary_cfg ? unary_cfg->parameters.Shrink.lambd : 0.5f;                           \
        for (int64_t row = 0; row < x0; ++row) {                                                                  \
            const auto * in_ptr  = spekernel_ext::pointwise_detail::Row<T>(in, in_offset, in_stride, row);        \
            auto *       out_ptr = spekernel_ext::pointwise_detail::Row<T>(out, out_offset, out_stride, row);     \
            ShrinkRowRvv(in_ptr, out_ptr, x1, bias, lambd);                                                       \
        }                                                                                                         \
    }

DEFINE_RVV_SIMPLE_UNARY_2D(float, Softplus, ExpLogRow<spe_unary_op::Softplus>)
DEFINE_RVV_SIMPLE_UNARY_2D(_spe_fp16_, Softplus, ExpLogRow<spe_unary_op::Softplus>)
DEFINE_RVV_SIMPLE_UNARY_2D(float, Expm1, ExpLogRow<spe_unary_op::Expm1>)
DEFINE_RVV_SIMPLE_UNARY_2D(_spe_fp16_, Expm1, ExpLogRow<spe_unary_op::Expm1>)
DEFINE_RVV_SIMPLE_UNARY_2D(float, Log1p, ExpLogRow<spe_unary_op::Log1p>)
DEFINE_RVV_SIMPLE_UNARY_2D(_spe_fp16_, Log1p, ExpLogRow<spe_unary_op::Log1p>)
DEFINE_RVV_SIMPLE_UNARY_2D(float, Round, RoundRowRvv<__RISCV_FRM_RNE>)
DEFINE_RVV_SIMPLE_UNARY_2D(_spe_fp16_, Round, RoundRowRvv<__RISCV_FRM_RNE>)
DEFINE_RVV_SIMPLE_UNARY_2D(float, Floor, RoundRowRvv<__RISCV_FRM_RDN>)
DEFINE_RVV_SIMPLE_UNARY_2D(_spe_fp16_, Floor, RoundRowRvv<__RISCV_FRM_RDN>)
DEFINE_RVV_SIMPLE_UNARY_2D(float, Ceil, RoundRowRvv<__RISCV_FRM_RUP>)
DEFINE_RVV_SIMPLE_UNARY_2D(_spe_fp16_, Ceil, RoundRowRvv<__RISCV_FRM_RUP>)
DEFINE_RVV_SIMPLE_UNARY_2D(float, Softsign, SoftsignRowRvv)
DEFINE_RVV_SIMPLE_UNARY_2D(_spe_fp16_, Softsign, SoftsignRowRvv)
DEFINE_RVV_SIMPLE_UNARY_2D(float, Mish, MishRowRvv)
DEFINE_RVV_SIMPLE_UNARY_2D(_spe_fp16_, Mish, MishRowRvv)
DEFINE_RVV_THRESHOLDED_RELU_2D(float)
DEFINE_RVV_THRESHOLDED_RELU_2D(_spe_fp16_)

#define DEFINE_RVV_SIGN_AND_SHRINK_10(T)            \
    DEFINE_RVV_SIMPLE_UNARY_2D(T, Sign, SignRowRvv) \
    DEFINE_RVV_SHRINK_2D(T)

DEFINE_RVV_SIGN_AND_SHRINK_10(float)
DEFINE_RVV_SIGN_AND_SHRINK_10(_spe_fp16_)
DEFINE_RVV_SIGN_AND_SHRINK_10(int8_t)
DEFINE_RVV_SIGN_AND_SHRINK_10(uint8_t)
DEFINE_RVV_SIGN_AND_SHRINK_10(int16_t)
DEFINE_RVV_SIGN_AND_SHRINK_10(uint16_t)
DEFINE_RVV_SIGN_AND_SHRINK_10(int32_t)
DEFINE_RVV_SIGN_AND_SHRINK_10(uint32_t)
DEFINE_RVV_SIGN_AND_SHRINK_10(int64_t)
DEFINE_RVV_SIGN_AND_SHRINK_10(uint64_t)

#undef DEFINE_RVV_SIGN_AND_SHRINK_10
#undef DEFINE_RVV_SHRINK_2D
#undef DEFINE_RVV_THRESHOLDED_RELU_2D
#undef DEFINE_RVV_SIMPLE_UNARY_2D

}  // namespace mlir::speir::spekernel_ext::rvv
