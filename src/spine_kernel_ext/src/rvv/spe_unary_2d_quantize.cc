// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.
#include "asm/spe_unary_quantize_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_kernel_ext_utils.h"
#include "spe_pointwise_rvv_utils.h"

#include <cfenv>

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
using namespace pointwise_detail;
namespace geometry = mlir::speir::spekernel_ext::pointwise_detail;

namespace {
// Index by the input byte itself. Signed codes 0x80..0xff are sign-extended
// when building the table, so the hot loop is identical for I8 and U8.
template <typename T, spe_unary_op Op>
void BuildUnaryTable(uint8_t * table, float in_scale, int32_t in_zero, float out_scale, int32_t out_zero) {
    constexpr float lo = std::numeric_limits<T>::lowest();
    constexpr float hi = std::numeric_limits<T>::max();
    for (size_t i = 0; i < 256;) {
        const size_t vl    = __riscv_vsetvl_e8m1(256 - i);
        const auto   bytes = __riscv_vadd_vx_u8m1(__riscv_vid_v_u8m1(vl), i, vl);
        vint32m4_t   codes;
        if constexpr (std::is_signed_v<T>) {
            codes = __riscv_vsext_vf4_i32m4(__riscv_vreinterpret_v_u8m1_i8m1(bytes), vl);
        } else {
            codes = __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(bytes, vl));
        }
        const auto   centered = __riscv_vsub_vx_i32m4(codes, in_zero, vl);
        vfloat64m8_t value;
        vbool8_t     interior;
        if constexpr (Op == spe_unary_op::Abs) {
            const auto x = __riscv_vfwcvt_f_x_v_f64m8(centered, vl);
            value        = __riscv_vfmul_vf_f64m8(__riscv_vfabs_v_f64m8(x, vl), in_scale, vl);
        } else {
            static_assert(Op == spe_unary_op::Erf);
            // erff receives the decoded value rounded to FP32.
            const auto x    = __riscv_vfmul_vf_f32m4(__riscv_vfcvt_f_x_v_f32m4(centered, vl), in_scale, vl);
            // For |x| >= 4, erff rounds to exactly +/-1. Exclude this
            // plateau from scalar repair when its quantized code is a tie.
            interior        = __riscv_vmflt_vf_f32m4_b8(__riscv_vfabs_v_f32m4(x, vl), 4.f, vl);
            const auto unit = __riscv_vfsgnj_vv_f32m4(__riscv_vfmv_v_f_f32m4(1.f, vl), x, vl);
            value = __riscv_vfwcvt_f_f_v_f64m8(__riscv_vmerge_vvm_f32m4(unit, ErfF32(x, vl), interior, vl), vl);
        }
        // The scalar ABI adds the zero point in double before nearbyintf.
        const auto shifted = __riscv_vfadd_vf_f64m8(__riscv_vfdiv_vf_f64m8(value, out_scale, vl), out_zero, vl);
        auto       q       = __riscv_vfncvt_f_f_w_f32m4(shifted, vl);
        q                  = __riscv_vfmax_vf_f32m4(__riscv_vfmin_vf_f32m4(q, hi, vl), lo, vl);
        const auto rounded = __riscv_vfcvt_x_f_v_i32m4(q, vl);
        const auto narrow  = __riscv_vncvt_x_x_w_i8m1(__riscv_vncvt_x_x_w_i16m2(rounded, vl), vl);
        __riscv_vse8_v_u8m1(table + i, __riscv_vreinterpret_v_i8m1_u8m1(narrow), vl);

        if constexpr (Op == spe_unary_op::Erf) {
            // Before saturation, |erf(x)/out_scale| is at most 256.
            // Recheck half-integer boundaries with a margin of 2^-10 code
            // units to cover FP32 polynomial and requantization error.
            const auto delta    = __riscv_vfsub_vv_f32m4(q, __riscv_vfcvt_f_x_v_f32m4(rounded, vl), vl);
            const auto near_tie = __riscv_vmfge_vf_f32m4_b8(__riscv_vfabs_v_f32m4(delta, vl), .5f - 0x1p-10f, vl);
            auto       repair   = __riscv_vmand_mm_b8(interior, near_tie, vl);
            for (auto j = __riscv_vfirst_m_b8(repair, vl); j >= 0; j = __riscv_vfirst_m_b8(repair, vl)) {
                repair           = __riscv_vmandn_mm_b8(repair, __riscv_vmsif_m_b8(repair, vl), vl);
                const float x    = (static_cast<T>(i + j) - in_zero) * in_scale;
                const float code = std::nearbyintf(static_cast<double>(std::erff(x)) / out_scale + out_zero);
                table[i + j]     = static_cast<uint8_t>(static_cast<T>(std::clamp(code, lo, hi)));
            }
        }
        i += vl;
    }
}

template <bool Wide>
void ApplyUnaryTable(const uint8_t * table,
                     const uint8_t * in,
                     int64_t         in_stride,
                     uint8_t *       out,
                     int64_t         out_stride,
                     int64_t         rows,
                     int64_t         cols) {
    const auto load = [](const uint8_t * ptr, size_t vl) {
        if constexpr (Wide) {
            return __riscv_vle8_v_u8m2(ptr, vl);
        } else {
            return __riscv_vle8_v_u8m8(ptr, vl);
        }
    };
    // vrgather indexes up to VLMAX even when the last row chunk is short.
    const auto lut = load(table, 256);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols;) {
            const size_t vl      = std::min<int64_t>(256, cols - c);
            const auto   indices = load(in + r * in_stride + c, vl);
            __riscv_vse8(out + r * out_stride + c, __riscv_vrgather(lut, indices, vl), vl);
            c += vl;
        }
    }
}

template <typename T, spe_unary_op Op>
void QuantizedAbsErf(void *  in,
                     int64_t in_offset,
                     int64_t in_stride,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_stride,
                     int64_t rows,
                     int64_t cols,
                     void *  config,
                     float   in_scale,
                     int32_t in_zero,
                     float   out_scale,
                     int32_t out_zero) {
    if (geometry::Empty(rows, cols)) {
        return;
    }
    const auto vlenb      = __riscv_vlenb();
    const auto valid_zero = [](int32_t z) {
        return z >= std::numeric_limits<T>::lowest() && z <= std::numeric_limits<T>::max();
    };
    if (vlenb < 32 || !(in_scale > 0 && out_scale > 0) || !std::isnormal(in_scale) || !std::isnormal(out_scale) ||
        !valid_zero(in_zero) || !valid_zero(out_zero) || std::fegetround() != FE_TONEAREST) {
        return scalar::spe_unary_2d_quantize<T, T, Op>(in, in_offset, in_stride, out, out_offset, out_stride, rows,
                                                       cols, config, in_scale, in_zero, out_scale, out_zero);
    }
    alignas(64) uint8_t table[256];
    BuildUnaryTable<T, Op>(table, in_scale, in_zero, out_scale, out_zero);
    const auto * src = geometry::Row<uint8_t>(in, in_offset, in_stride, 0);
    auto *       dst = geometry::Row<uint8_t>(out, out_offset, out_stride, 0);
    if (vlenb >= 128) {
        ApplyUnaryTable<true>(table, src, in_stride, dst, out_stride, rows, cols);
    } else {
        ApplyUnaryTable<false>(table, src, in_stride, dst, out_stride, rows, cols);
    }
}
}  // namespace

#define DEFINE_ABS_ERF(T, OP)                                                                                        \
    template <>                                                                                                      \
    void spe_unary_2d_quantize<T, T, spe_unary_op::OP>(void * in, int64_t in_offset, int64_t in_stride, void * out,  \
                                                       int64_t out_offset, int64_t out_stride, int64_t rows,         \
                                                       int64_t cols, void * config, float in_scale, int32_t in_zero, \
                                                       float out_scale, int32_t out_zero) {                          \
        QuantizedAbsErf<T, spe_unary_op::OP>(in, in_offset, in_stride, out, out_offset, out_stride, rows, cols,      \
                                             config, in_scale, in_zero, out_scale, out_zero);                        \
    }
DEFINE_ABS_ERF(int8_t, Abs)
DEFINE_ABS_ERF(int8_t, Erf)
DEFINE_ABS_ERF(uint8_t, Abs)
DEFINE_ABS_ERF(uint8_t, Erf)
#undef DEFINE_ABS_ERF

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Relu>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config,
                                                               float   in_scale,
                                                               int32_t in_zero_point,
                                                               float   out_scale,
                                                               int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto *         in_ptr       = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *         out_ptr      = reinterpret_cast<int8_t *>(out) + out_offset;
    constexpr auto MinimumValue = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue = numeric_limits_max<int8_t>();

    float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_relu(in_ptr, out_ptr, size, MinimumValue, MaximumValue, in_scale, out_scale_d,
                                  in_zero_point, out_zero_point, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config,
                                                                    float   in_scale,
                                                                    int32_t in_zero_point,
                                                                    float   out_scale,
                                                                    int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.LeakyRelu.alpha;

    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    constexpr auto MinimumValue = numeric_limits_min<int8_t>();
    constexpr auto MaximumValue = numeric_limits_max<int8_t>();

    float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_leakyrelu(in_ptr, out_ptr, size, MinimumValue, MaximumValue, in_scale, out_scale_d,
                                       in_zero_point, out_zero_point, alpha, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Tanh>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config,
                                                               float   in_scale,
                                                               int32_t in_zero_point,
                                                               float   out_scale,
                                                               int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto *      in_ptr      = reinterpret_cast<char *>(in) + in_offset;
    auto *      out_ptr     = reinterpret_cast<char *>(out) + out_offset;
    const float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_tanh(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point, out_zero_point, x0,
                                  in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(void *  in,
                                                                  int64_t in_offset,
                                                                  int64_t in_stride,
                                                                  void *  out,
                                                                  int64_t out_offset,
                                                                  int64_t out_stride,
                                                                  int64_t x0,
                                                                  int64_t x1,
                                                                  void *  config,
                                                                  float   in_scale,
                                                                  int32_t in_zero_point,
                                                                  float   out_scale,
                                                                  int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    size_t      vlenb          = __riscv_vlenb();
    auto *      in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *      out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    const float out_scale_d    = 1.0 / out_scale;
    int64_t     precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (UnaryQuantizeUsesLookup(spe_unary_op::Sigmoid, precision_mode, x0, x1, vlenb)) {
        _spe_unary_quantize_s8s8_sigmoid_table(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point,
                                               out_zero_point, x0, in_stride, out_stride);
    } else {
        _spe_unary_quantize_s8s8_sigmoid(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point, out_zero_point,
                                         x0, in_stride, out_stride);
    }
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>(void *  in,
                                                               int64_t in_offset,
                                                               int64_t in_stride,
                                                               void *  out,
                                                               int64_t out_offset,
                                                               int64_t out_stride,
                                                               int64_t x0,
                                                               int64_t x1,
                                                               void *  config,
                                                               float   in_scale,
                                                               int32_t in_zero_point,
                                                               float   out_scale,
                                                               int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              minimum   = unary_cfg->parameters.Clip.minimum;
    const float              maximum   = unary_cfg->parameters.Clip.maximum;

    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;

    const float out_scale_d = 1.0 / out_scale;
    _spe_unary_quantize_s8s8_clip(in_ptr, out_ptr, size, in_scale, out_scale_d, in_zero_point, out_zero_point, minimum,
                                  maximum, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid>(void *  in,
                                                                      int64_t in_offset,
                                                                      int64_t in_stride,
                                                                      void *  out,
                                                                      int64_t out_offset,
                                                                      int64_t out_stride,
                                                                      int64_t x0,
                                                                      int64_t x1,
                                                                      void *  config,
                                                                      float   in_scale,
                                                                      int32_t in_zero_point,
                                                                      float   out_scale,
                                                                      int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    auto *                   in_ptr    = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_unary_quantize_s8s8_hardsigmoid(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                         alpha, beta, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(void *  in,
                                                                int64_t in_offset,
                                                                int64_t in_stride,
                                                                void *  out,
                                                                int64_t out_offset,
                                                                int64_t out_stride,
                                                                int64_t x0,
                                                                int64_t x1,
                                                                void *  config,
                                                                float   in_scale,
                                                                int32_t in_zero_point,
                                                                float   out_scale,
                                                                int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg      = (spe_unary_config *) config;
    const float              alpha          = unary_cfg->parameters.Swish.alpha;
    size_t                   vlenb          = __riscv_vlenb();
    auto *                   in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *                   out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    int64_t                  precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (UnaryQuantizeUsesLookup(spe_unary_op::Swish, precision_mode, x0, x1, vlenb)) {
        _spe_unary_quantize_s8s8_swish_table(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                             alpha, x0, in_stride, out_stride);
    } else {
        _spe_unary_quantize_s8s8_swish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       x0, in_stride, out_stride);
    }
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSwish>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config,
                                                                    float   in_scale,
                                                                    int32_t in_zero_point,
                                                                    float   out_scale,
                                                                    int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    auto *                   in_ptr    = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_unary_quantize_s8s8_hardswish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       beta, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Elu>(void *  in,
                                                              int64_t in_offset,
                                                              int64_t in_stride,
                                                              void *  out,
                                                              int64_t out_offset,
                                                              int64_t out_stride,
                                                              int64_t x0,
                                                              int64_t x1,
                                                              void *  config,
                                                              float   in_scale,
                                                              int32_t in_zero_point,
                                                              float   out_scale,
                                                              int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;

    auto * in_ptr  = reinterpret_cast<int8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<int8_t *>(out) + out_offset;
    _spe_unary_quantize_s8s8_elu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha, x0,
                                 in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluTanh>(void *  in,
                                                                   int64_t in_offset,
                                                                   int64_t in_stride,
                                                                   void *  out,
                                                                   int64_t out_offset,
                                                                   int64_t out_stride,
                                                                   int64_t x0,
                                                                   int64_t x1,
                                                                   void *  config,
                                                                   float   in_scale,
                                                                   int32_t in_zero_point,
                                                                   float   out_scale,
                                                                   int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto *  in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *  out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t  vlenb          = __riscv_vlenb();
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (UnaryQuantizeUsesLookup(spe_unary_op::GeluTanh, precision_mode, x0, x1, vlenb)) {
        _spe_unary_quantize_s8s8_gelutanh_table(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point,
                                                out_zero_point, x0, in_stride, out_stride);
    } else {
        _spe_unary_quantize_s8s8_gelutanh(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                          in_stride, out_stride);
    }
}

template <>
void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluErf>(void *  in,
                                                                  int64_t in_offset,
                                                                  int64_t in_stride,
                                                                  void *  out,
                                                                  int64_t out_offset,
                                                                  int64_t out_stride,
                                                                  int64_t x0,
                                                                  int64_t x1,
                                                                  void *  config,
                                                                  float   in_scale,
                                                                  int32_t in_zero_point,
                                                                  float   out_scale,
                                                                  int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto *  in_ptr         = reinterpret_cast<int8_t *>(in) + in_offset;
    auto *  out_ptr        = reinterpret_cast<int8_t *>(out) + out_offset;
    size_t  vlenb          = __riscv_vlenb();
    int64_t precision_mode = config ? reinterpret_cast<spe_unary_config *>(config)->precision_mode : 0;
    if (UnaryQuantizeUsesLookup(spe_unary_op::GeluErf, precision_mode, x0, x1, vlenb)) {
        _spe_unary_quantize_s8s8_geluerf_table(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point,
                                               out_zero_point, x0, in_stride, out_stride);
    } else {
        _spe_unary_quantize_s8s8_geluerf(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                         in_stride, out_stride);
    }
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Relu>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config,
                                                                 float   in_scale,
                                                                 int32_t in_zero_point,
                                                                 float   out_scale,
                                                                 int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_relu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                  in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu>(void *  in,
                                                                      int64_t in_offset,
                                                                      int64_t in_stride,
                                                                      void *  out,
                                                                      int64_t out_offset,
                                                                      int64_t out_stride,
                                                                      int64_t x0,
                                                                      int64_t x1,
                                                                      void *  config,
                                                                      float   in_scale,
                                                                      int32_t in_zero_point,
                                                                      float   out_scale,
                                                                      int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.LeakyRelu.alpha;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_leakyrelu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Tanh>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config,
                                                                 float   in_scale,
                                                                 int32_t in_zero_point,
                                                                 float   out_scale,
                                                                 int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<char *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<char *>(out) + out_offset;
    _spe_unary_quantize_u8u8_tanh(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                  in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config,
                                                                    float   in_scale,
                                                                    int32_t in_zero_point,
                                                                    float   out_scale,
                                                                    int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<char *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<char *>(out) + out_offset;
    _spe_unary_quantize_u8u8_sigmoid(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                     in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Clip>(void *  in,
                                                                 int64_t in_offset,
                                                                 int64_t in_stride,
                                                                 void *  out,
                                                                 int64_t out_offset,
                                                                 int64_t out_stride,
                                                                 int64_t x0,
                                                                 int64_t x1,
                                                                 void *  config,
                                                                 float   in_scale,
                                                                 int32_t in_zero_point,
                                                                 float   out_scale,
                                                                 int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              minimum   = unary_cfg->parameters.Clip.minimum;
    const float              maximum   = unary_cfg->parameters.Clip.maximum;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_clip(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, minimum,
                                  maximum, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid>(void *  in,
                                                                        int64_t in_offset,
                                                                        int64_t in_stride,
                                                                        void *  out,
                                                                        int64_t out_offset,
                                                                        int64_t out_stride,
                                                                        int64_t x0,
                                                                        int64_t x1,
                                                                        void *  config,
                                                                        float   in_scale,
                                                                        int32_t in_zero_point,
                                                                        float   out_scale,
                                                                        int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    auto *                   in_ptr    = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_hardsigmoid(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point,
                                         alpha, beta, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Swish>(void *  in,
                                                                  int64_t in_offset,
                                                                  int64_t in_stride,
                                                                  void *  out,
                                                                  int64_t out_offset,
                                                                  int64_t out_stride,
                                                                  int64_t x0,
                                                                  int64_t x1,
                                                                  void *  config,
                                                                  float   in_scale,
                                                                  int32_t in_zero_point,
                                                                  float   out_scale,
                                                                  int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Swish.alpha;
    auto *                   in_ptr    = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_swish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha, x0,
                                   in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish>(void *  in,
                                                                      int64_t in_offset,
                                                                      int64_t in_stride,
                                                                      void *  out,
                                                                      int64_t out_offset,
                                                                      int64_t out_stride,
                                                                      int64_t x0,
                                                                      int64_t x1,
                                                                      void *  config,
                                                                      float   in_scale,
                                                                      int32_t in_zero_point,
                                                                      float   out_scale,
                                                                      int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.HardSigmoid.alpha;
    const float              beta      = unary_cfg->parameters.HardSigmoid.beta;
    auto *                   in_ptr    = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto *                   out_ptr   = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_hardswish(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha,
                                       beta, x0, in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Elu>(void *  in,
                                                                int64_t in_offset,
                                                                int64_t in_stride,
                                                                void *  out,
                                                                int64_t out_offset,
                                                                int64_t out_stride,
                                                                int64_t x0,
                                                                int64_t x1,
                                                                void *  config,
                                                                float   in_scale,
                                                                int32_t in_zero_point,
                                                                float   out_scale,
                                                                int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    const spe_unary_config * unary_cfg = (spe_unary_config *) config;
    const float              alpha     = unary_cfg->parameters.Elu.alpha;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;

    _spe_unary_quantize_u8u8_elu(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, alpha, x0,
                                 in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh>(void *  in,
                                                                     int64_t in_offset,
                                                                     int64_t in_stride,
                                                                     void *  out,
                                                                     int64_t out_offset,
                                                                     int64_t out_stride,
                                                                     int64_t x0,
                                                                     int64_t x1,
                                                                     void *  config,
                                                                     float   in_scale,
                                                                     int32_t in_zero_point,
                                                                     float   out_scale,
                                                                     int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_gelutanh(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                      in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf>(void *  in,
                                                                    int64_t in_offset,
                                                                    int64_t in_stride,
                                                                    void *  out,
                                                                    int64_t out_offset,
                                                                    int64_t out_stride,
                                                                    int64_t x0,
                                                                    int64_t x1,
                                                                    void *  config,
                                                                    float   in_scale,
                                                                    int32_t in_zero_point,
                                                                    float   out_scale,
                                                                    int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<uint8_t *>(in) + in_offset;
    auto * out_ptr = reinterpret_cast<uint8_t *>(out) + out_offset;
    _spe_unary_quantize_u8u8_geluerf(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, out_zero_point, x0,
                                     in_stride, out_stride);
}

template <>
void spe_unary_2d_quantize<int8_t, float, spe_unary_op::Exp>(void *  in,
                                                             int64_t in_offset,
                                                             int64_t in_stride,
                                                             void *  out,
                                                             int64_t out_offset,
                                                             int64_t out_stride,
                                                             int64_t x0,
                                                             int64_t x1,
                                                             void *  config,
                                                             float   in_scale,
                                                             int32_t in_zero_point,
                                                             float   out_scale,
                                                             int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const int64_t size = x1;

    auto * in_ptr  = reinterpret_cast<int8_t *>(reinterpret_cast<int8_t *>(in) + in_offset);
    auto * out_ptr = reinterpret_cast<float *>(reinterpret_cast<int8_t *>(out) + out_offset);
    _spe_unary_quantize_s8f32_exp(in_ptr, out_ptr, size, in_scale, out_scale, in_zero_point, x0, in_stride, out_stride);
}

}  // namespace mlir::speir::spekernel_ext::rvv
