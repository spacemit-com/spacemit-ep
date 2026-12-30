// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once
#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv::pointwise_detail {
using namespace mlir::speir::spekernel;

SPINE_FORCE_INLINE void _spe_memcpy2d_quantize_s8(const int8_t * in,
                                                  int64_t        in_stride,
                                                  int8_t *       out,
                                                  int64_t        out_stride,
                                                  int64_t        n,
                                                  int64_t        c,
                                                  float          scale,
                                                  int8_t         in_zp,
                                                  int8_t         out_zp) {
    // For any nonzero centered code, ratios >= 256 already saturate INT8.
    // Bounding the ratio keeps the FP16 FMA finite, including at the zero point.
    const _Float16 ratio = static_cast<_Float16>(scale > 256.0f ? 256.0f : scale);
    for (int64_t row = 0; row < n; ++row) {
        const auto * src = in + row * in_stride;
        auto *       dst = out + row * out_stride;
        for (int64_t col = 0; col < c;) {
            const size_t vl         = __riscv_vsetvl_e8m1(c - col);
            vint8m1_t    vec_in_s8  = __riscv_vle8_v_i8m1(src + col, vl);
            vint16m2_t   vec_in_s16 = __riscv_vwsub_vx_i16m2(vec_in_s8, static_cast<int16_t>(in_zp), vl);
            vfloat16m2_t centered   = __riscv_vfcvt_f_x_v_f16m2(vec_in_s16, vl);
            vfloat16m2_t bias       = __riscv_vfmv_v_f_f16m2(static_cast<_Float16>(out_zp), vl);
            vfloat16m2_t scaled     = __riscv_vfmadd_vf_f16m2(centered, ratio, bias, vl);
            vint8m1_t    vec_out    = __riscv_vfncvt_x_f_w_i8m1(scaled, vl);
            __riscv_vse8_v_i8m1(dst + col, vec_out, vl);
            col += vl;
        }
    }
}

SPINE_FORCE_INLINE void _spe_memcpy2d_quantize_u8(const uint8_t * in,
                                                  uint8_t *       out,
                                                  int64_t         cblock,
                                                  int64_t &       vl,
                                                  float           io_scale,
                                                  float           io_zp) {
    vl                      = __riscv_vsetvl_e8m1(cblock);
    vuint8m1_t   vec_in_u8  = __riscv_vle8_v_u8m1(in, vl);
    vuint16m2_t  vec_in_u16 = __riscv_vwaddu_vx_u16m2(vec_in_u8, 0, vl);
    vfloat32m4_t vec_in_f32 = __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_xu_v_f32m4(vec_in_u16, vl), io_scale, vl);

    vec_in_f32 = __riscv_vfadd_vf_f32m4(vec_in_f32, io_zp, vl);
#if (__riscv_v_intrinsic > 11000)
    vuint8m1_t vec_out = __riscv_vnclipu_wx_u8m1(__riscv_vfncvt_xu_f_w_u16m2(vec_in_f32, vl), 0, __RISCV_VXRM_RNU, vl);
#else
    vuint8m1_t vec_out = __riscv_vnclipu_wx_u8m1(__riscv_vfncvt_xu_f_w_u16m2(vec_in_f32, vl), 0, vl);
#endif
    __riscv_vse8_v_u8m1(out, vec_out, vl);
}

}  // namespace mlir::speir::spekernel_ext::rvv::pointwise_detail
