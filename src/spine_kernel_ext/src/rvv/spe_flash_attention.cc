// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// VLEN-agnostic RVV micro-kernels for TCM-resident strip-mined FP16
// FlashAttention (zero stack buffers, zero libc expf calls).
//
// Online softmax executes in 3 zero-stack register stages:
//   1. Positive-finite scale-hoisted 8-row e16m2 parallel max reduction with a
//      single shared tail-undisturbed vmaxu NaN accumulator across all 8 rows
//      (cold per-row re-scan only when NaN is present), plus exact per-element
//      scale path for scale <= 0 / +-Inf / NaN.
//   2. Vectorized e32m1 state update computing m_new, degree-7 exp(m_old-m_new)
//      for alpha, need_rescale, and has_special (non-finite m_new) flag.
//   3. Single-asm all-rows e32m4 (128 lanes on VLEN=1024) constrained degree-4
//      minimax exp2 (c0=1 exact, ~7.8e-6 max rel err on [-87, 0]) with
//      loop-invariant c0/c1/c2 hoisted in v20..v31, fused l_io update, and
//      optional padding zeroing (cold row-by-row path when has_special).

#include "spe_kernel_ext.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

#define RVV_CLOBBER_ALL_VREGS                                                                                    \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", \
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

// High-precision degree-7 vectorized exp on nonpositive FP32 inputs (e32m1)
// used for per-row online rescale factors alpha = exp(m_old - m_new).
inline vfloat32m1_t ExpNonpositiveDeg7M1(vfloat32m1_t x, size_t vl) {
    const auto nan        = __riscv_vmfne_vv_f32m1_b32(x, x, vl);
    const auto tiny       = __riscv_vmflt_vf_f32m1_b32(x, -87.0f, vl);
    auto       xc         = __riscv_vfmax_vf_f32m1(x, -87.0f, vl);
    auto       scaled     = __riscv_vfsub_vf_f32m1(__riscv_vfmul_vf_f32m1(xc, 1.4426950408889634f, vl), 0.5f, vl);
    const auto exponent   = __riscv_vfcvt_rtz_x_f_v_i32m1(scaled, vl);
    const auto exponent_f = __riscv_vfcvt_f_x_v_f32m1(exponent, vl);
    auto       r          = __riscv_vfmacc_vf_f32m1(xc, -0.693145751953125f, exponent_f, vl);
    r                     = __riscv_vfmacc_vf_f32m1(r, -1.428606765330187e-6f, exponent_f, vl);
    auto p                = __riscv_vfmv_v_f_f32m1(1.0f / 5040.0f, vl);
    p                     = __riscv_vfmadd_vv_f32m1(p, r, __riscv_vfmv_v_f_f32m1(1.0f / 720.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m1(p, r, __riscv_vfmv_v_f_f32m1(1.0f / 120.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m1(p, r, __riscv_vfmv_v_f_f32m1(1.0f / 24.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m1(p, r, __riscv_vfmv_v_f_f32m1(1.0f / 6.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m1(p, r, __riscv_vfmv_v_f_f32m1(0.5f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m1(p, r, __riscv_vfmv_v_f_f32m1(1.0f, vl), vl);
    p                     = __riscv_vfmadd_vv_f32m1(p, r, __riscv_vfmv_v_f_f32m1(1.0f, vl), vl);
    const auto power_bits = __riscv_vsll_vx_i32m1(__riscv_vadd_vx_i32m1(exponent, 127, vl), 23, vl);
    p                     = __riscv_vfmul_vv_f32m1(p, __riscv_vreinterpret_v_i32m1_f32m1(power_bits), vl);
    p                     = __riscv_vfmerge_vfm_f32m1(p, 0.0f, tiny, vl);
    return __riscv_vfmerge_vfm_f32m1(p, std::numeric_limits<float>::quiet_NaN(), nan, vl);
}

// Single-row e16m2 max reduction (zero-spill inline asm; used for tail rows,
// cold NaN per-row re-scan, and non-hoistable scale_h <= 0 / +-Inf / NaN).
template <bool DoScale, bool HoistScale>
inline float ReduceRowMaxSingleE16M2(const _spe_fp16_ * row, int64_t valid_cols, size_t red_vl, _spe_fp16_ scale_h) {
    const _spe_fp16_ neg_inf16 = static_cast<_spe_fp16_>(-std::numeric_limits<float>::infinity());
    uint64_t         max_abs   = 0;
    float            out_max   = 0.0f;

    // clang-format off
#define FLASH_MAX1_ASM(INNER_SCALE, OUTER_SCALE)             \
    "vsetvli        zero, %[red_vl], e16, m2, ta, ma   \n\t" \
    "vfmv.v.f       v0,  %[ninf]                       \n\t" \
    "vmv.v.i        v20, 0                             \n\t" \
    "mv             t1, %[cols]                        \n\t" \
    "mv             t2, %[row]                         \n\t" \
    ".Lmax1%=:                                         \n\t" \
    "vsetvli        t0, t1, e16, m2, tu, ma            \n\t" \
    "vle16.v        v16, (t2)                          \n\t" \
    INNER_SCALE                                              \
    "vfmax.vv       v0, v0, v16                        \n\t" \
    "vsll.vi        v18, v16, 1                        \n\t" \
    "vmaxu.vv       v20, v20, v18                      \n\t" \
    "slli           t3, t0, 1                          \n\t" \
    "add            t2, t2, t3                         \n\t" \
    "sub            t1, t1, t0                         \n\t" \
    "bnez           t1, .Lmax1%=                       \n\t" \
    "vsetivli       zero, 1, e16, m1, ta, ma           \n\t" \
    "vfmv.v.f       v22, %[ninf]                       \n\t" \
    "vmv.v.i        v23, 0                             \n\t" \
    "vsetvli        zero, %[red_vl], e16, m2, ta, ma   \n\t" \
    "vredmaxu.vs    v23, v20, v23                      \n\t" \
    "vmv.x.s        %[max_abs], v23                    \n\t" \
    "vfredmax.vs    v23, v0, v22                       \n\t" \
    "vfmv.f.s       %[out_max], v23                    \n\t" \
    OUTER_SCALE                                              \
    "fcvt.s.h       %[out_max], %[out_max]             \n\t"
    // clang-format on

    if constexpr (DoScale && !HoistScale) {
        __asm__ volatile(
            // clang-format off
            FLASH_MAX1_ASM("vfmul.vf v16, v16, %[scale_h] \n\t", "")
            // clang-format on
            : [max_abs] "=&r"(max_abs), [out_max] "=&f"(out_max)
            :
            [row] "r"(row), [cols] "r"(valid_cols), [red_vl] "r"(red_vl), [ninf] "f"(neg_inf16), [scale_h] "f"(scale_h)
            : "memory", "cc", "t0", "t1", "t2", "t3", RVV_CLOBBER_ALL_VREGS);
    } else if constexpr (DoScale && HoistScale) {
        __asm__ volatile(
            // clang-format off
            FLASH_MAX1_ASM("", "fmul.h %[out_max], %[out_max], %[scale_h] \n\t")
            // clang-format on
            : [max_abs] "=&r"(max_abs), [out_max] "=&f"(out_max)
            :
            [row] "r"(row), [cols] "r"(valid_cols), [red_vl] "r"(red_vl), [ninf] "f"(neg_inf16), [scale_h] "f"(scale_h)
            : "memory", "cc", "t0", "t1", "t2", "t3", RVV_CLOBBER_ALL_VREGS);
    } else {
        (void) scale_h;
        __asm__ volatile(
            // clang-format off
            FLASH_MAX1_ASM("", "")
            // clang-format on
            : [max_abs] "=&r"(max_abs), [out_max] "=&f"(out_max)
            : [row] "r"(row), [cols] "r"(valid_cols), [red_vl] "r"(red_vl), [ninf] "f"(neg_inf16)
            : "memory", "cc", "t0", "t1", "t2", "t3", RVV_CLOBBER_ALL_VREGS);
    }
#undef FLASH_MAX1_ASM
    return (static_cast<uint16_t>(max_abs) > 0xf800u) ? std::numeric_limits<float>::quiet_NaN() : out_max;
}

#define FLASH_MAX8_STEP(MREG, NEXT_ROW)             \
    "vle16.v        v16, (t3)                 \n\t" \
    "vfmax.vv       " MREG ", " MREG                \
    ", v16   \n\t"                                  \
    "vsll.vi        v18, v16, 1               \n\t" \
    "vmaxu.vv       v20, v20, v18             \n\t" NEXT_ROW

#define FLASH_MAX8_FIN_UNIT(MREG, OFF)              \
    "vfredmax.vs    v23, " MREG                     \
    ", v22        \n\t"                             \
    "vfmv.f.s       ft0, v23                  \n\t" \
    "fcvt.s.h       ft0, ft0                  \n\t" \
    "fsw            ft0, " OFF "(%[out])      \n\t"

#define FLASH_MAX8_FIN_SCALED(MREG, OFF)            \
    "vfredmax.vs    v23, " MREG                     \
    ", v22        \n\t"                             \
    "vfmv.f.s       ft0, v23                  \n\t" \
    "fmul.h         ft0, ft0, %[scale_h]      \n\t" \
    "fcvt.s.h       ft0, ft0                  \n\t" \
    "fsw            ft0, " OFF "(%[out])      \n\t"

// Stage 1 fast path: 8-row e16m2 parallel max reduction with positive-finite
// scale hoisted out of the scan loop and one shared tu vmaxu NaN accumulator.
// Returns true iff any element across the 8 rows was NaN.
template <bool ApplyScale>
inline bool ReduceRowMax8HoistedE16M2(const _spe_fp16_ * p0,
                                      int64_t            valid_cols,
                                      int64_t            stride_bytes,
                                      size_t             red_vl,
                                      _spe_fp16_         scale_h,
                                      float *            out) {
    const _spe_fp16_ neg_inf16 = static_cast<_spe_fp16_>(-std::numeric_limits<float>::infinity());
    uint64_t         max_abs   = 0;

    if constexpr (ApplyScale) {
        __asm__ volatile(
            // clang-format off
            "vsetvli        zero, %[red_vl], e16, m2, ta, ma  \n\t"
            "vfmv.v.f       v0,  %[ninf]                      \n\t"
            "vmv2r.v        v2,  v0                           \n\t"
            "vmv2r.v        v4,  v0                           \n\t"
            "vmv2r.v        v6,  v0                           \n\t"
            "vmv2r.v        v8,  v0                           \n\t"
            "vmv2r.v        v10, v0                           \n\t"
            "vmv2r.v        v12, v0                           \n\t"
            "vmv2r.v        v14, v0                           \n\t"
            "vmv.v.i        v20, 0                            \n\t"
            "mv             t1, %[cols]                       \n\t"
            "mv             t2, %[p0]                         \n\t"
            ".Lmax8_s%=:                                      \n\t"
            "vsetvli        t0, t1, e16, m2, tu, ma           \n\t"
            "mv             t3, t2                            \n\t"
            FLASH_MAX8_STEP("v0",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v2",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v4",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v6",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v8",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v10", "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v12", "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v14", "")
            "slli           t4, t0, 1                         \n\t"
            "add            t2, t2, t4                        \n\t"
            "sub            t1, t1, t0                        \n\t"
            "bnez           t1, .Lmax8_s%=                    \n\t"
            "vsetivli       zero, 1, e16, m1, ta, ma          \n\t"
            "vfmv.v.f       v22, %[ninf]                      \n\t"
            "vmv.v.i        v23, 0                            \n\t"
            "vsetvli        zero, %[red_vl], e16, m2, ta, ma  \n\t"
            "vredmaxu.vs    v23, v20, v23                     \n\t"
            "vmv.x.s        %[max_abs], v23                   \n\t"
            FLASH_MAX8_FIN_SCALED("v0",  "0")
            FLASH_MAX8_FIN_SCALED("v2",  "4")
            FLASH_MAX8_FIN_SCALED("v4",  "8")
            FLASH_MAX8_FIN_SCALED("v6",  "12")
            FLASH_MAX8_FIN_SCALED("v8",  "16")
            FLASH_MAX8_FIN_SCALED("v10", "20")
            FLASH_MAX8_FIN_SCALED("v12", "24")
            FLASH_MAX8_FIN_SCALED("v14", "28")
            // clang-format on
            : [max_abs] "=&r"(max_abs)
            : [p0] "r"(p0), [cols] "r"(valid_cols), [rstride] "r"(stride_bytes), [red_vl] "r"(red_vl), [out] "r"(out),
              [ninf] "f"(neg_inf16), [scale_h] "f"(scale_h)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "ft0", RVV_CLOBBER_ALL_VREGS);
    } else {
        (void) scale_h;
        __asm__ volatile(
            // clang-format off
            "vsetvli        zero, %[red_vl], e16, m2, ta, ma  \n\t"
            "vfmv.v.f       v0,  %[ninf]                      \n\t"
            "vmv2r.v        v2,  v0                           \n\t"
            "vmv2r.v        v4,  v0                           \n\t"
            "vmv2r.v        v6,  v0                           \n\t"
            "vmv2r.v        v8,  v0                           \n\t"
            "vmv2r.v        v10, v0                           \n\t"
            "vmv2r.v        v12, v0                           \n\t"
            "vmv2r.v        v14, v0                           \n\t"
            "vmv.v.i        v20, 0                            \n\t"
            "mv             t1, %[cols]                       \n\t"
            "mv             t2, %[p0]                         \n\t"
            ".Lmax8_u%=:                                      \n\t"
            "vsetvli        t0, t1, e16, m2, tu, ma           \n\t"
            "mv             t3, t2                            \n\t"
            FLASH_MAX8_STEP("v0",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v2",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v4",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v6",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v8",  "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v10", "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v12", "add t3, t3, %[rstride] \n\t")
            FLASH_MAX8_STEP("v14", "")
            "slli           t4, t0, 1                         \n\t"
            "add            t2, t2, t4                        \n\t"
            "sub            t1, t1, t0                        \n\t"
            "bnez           t1, .Lmax8_u%=                    \n\t"
            "vsetivli       zero, 1, e16, m1, ta, ma          \n\t"
            "vfmv.v.f       v22, %[ninf]                      \n\t"
            "vmv.v.i        v23, 0                            \n\t"
            "vsetvli        zero, %[red_vl], e16, m2, ta, ma  \n\t"
            "vredmaxu.vs    v23, v20, v23                     \n\t"
            "vmv.x.s        %[max_abs], v23                   \n\t"
            FLASH_MAX8_FIN_UNIT("v0",  "0")
            FLASH_MAX8_FIN_UNIT("v2",  "4")
            FLASH_MAX8_FIN_UNIT("v4",  "8")
            FLASH_MAX8_FIN_UNIT("v6",  "12")
            FLASH_MAX8_FIN_UNIT("v8",  "16")
            FLASH_MAX8_FIN_UNIT("v10", "20")
            FLASH_MAX8_FIN_UNIT("v12", "24")
            FLASH_MAX8_FIN_UNIT("v14", "28")
            // clang-format on
            : [max_abs] "=&r"(max_abs)
            : [p0] "r"(p0), [cols] "r"(valid_cols), [rstride] "r"(stride_bytes), [red_vl] "r"(red_vl), [out] "r"(out),
              [ninf] "f"(neg_inf16)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "ft0", RVV_CLOBBER_ALL_VREGS);
    }
    return static_cast<uint16_t>(max_abs) > 0xf800u;
}

#undef FLASH_MAX8_FIN_SCALED
#undef FLASH_MAX8_FIN_UNIT
#undef FLASH_MAX8_STEP

template <bool ApplyScale>
inline void ReduceRowMaxHoistedE16M2(const _spe_fp16_ * scores,
                                     int64_t            rows,
                                     int64_t            valid_cols,
                                     int64_t            cols_stride,
                                     _spe_fp16_         scale_h,
                                     float *            row_max_out) {
    const size_t  vlmax        = __riscv_vsetvlmax_e16m2();
    const size_t  red_vl       = std::min<size_t>(static_cast<size_t>(valid_cols), vlmax);
    const int64_t stride_bytes = cols_stride * static_cast<int64_t>(sizeof(_spe_fp16_));

    int64_t r = 0;
    for (; r + 8 <= rows; r += 8) {
        if (ReduceRowMax8HoistedE16M2<ApplyScale>(scores + r * cols_stride, valid_cols, stride_bytes, red_vl, scale_h,
                                                  row_max_out + r)) {
            // Cold path: re-scan each row individually so NaN only poisons rows that contain NaN.
            for (int64_t k = 0; k < 8; ++k) {
                row_max_out[r + k] = ReduceRowMaxSingleE16M2<ApplyScale, true>(scores + (r + k) * cols_stride,
                                                                               valid_cols, red_vl, scale_h);
            }
        }
    }
    for (; r < rows; ++r) {
        row_max_out[r] =
            ReduceRowMaxSingleE16M2<ApplyScale, true>(scores + r * cols_stride, valid_cols, red_vl, scale_h);
    }
}

inline void ReduceRowMaxExactScaleE16M2(const _spe_fp16_ * scores,
                                        int64_t            rows,
                                        int64_t            valid_cols,
                                        int64_t            cols_stride,
                                        _spe_fp16_         scale_h,
                                        float *            row_max_out) {
    const size_t vlmax  = __riscv_vsetvlmax_e16m2();
    const size_t red_vl = std::min<size_t>(static_cast<size_t>(valid_cols), vlmax);
    for (int64_t r = 0; r < rows; ++r) {
        row_max_out[r] = ReduceRowMaxSingleE16M2<true, false>(scores + r * cols_stride, valid_cols, red_vl, scale_h);
    }
}

// Stage 3 fast path: entire rows loop inside one zero-spill e32m4 inline asm.
// Constrained degree-4 minimax 2^f on [-0.5, 0.5] with c0 = 1.0f exact:
//   exp(0) == 1.0f exact, max rel err ~7.8e-6 on [-87, 0].
// Loop-invariant c0/c1/c2 live in v20..v31; zero vfmv.v.f in strip loop and
// zero flw constant reloads per row.
#define FLASH_EXP2_ROWS_ASM(SCALE_INSN, UPDATE_L_INSN)                     \
    "vsetvli        zero, %[red_vl], e32, m4, ta, ma   \n\t"               \
    "vfmv.v.f       v20, %[c0]                         \n\t"               \
    "vfmv.v.f       v24, %[c1]                         \n\t"               \
    "vfmv.v.f       v28, %[c2]                         \n\t"               \
    ".Lrow_loop%=:                                     \n\t"               \
    "flw            ft0, 0(%[m_ptr])                   \n\t"               \
    "vsetvli        zero, %[red_vl], e32, m4, ta, ma   \n\t"               \
    "vmv.v.i        v16, 0                             \n\t"               \
    "mv             t1, %[cols]                        \n\t"               \
    "mv             t3, %[row_ptr]                     \n\t"               \
    ".Lstrip%=:                                        \n\t"               \
    "vsetvli        t0, t1, e16, m2, ta, ma            \n\t"               \
    "vle16.v        v2, (t3)                           \n\t" SCALE_INSN    \
    "vfwcvt.f.f.v   v4, v2                             \n\t"               \
    "vsetvli        zero, t0, e32, m4, tu, ma          \n\t"               \
    "vfsub.vf       v4, v4, ft0                        \n\t"               \
    "vmflt.vf       v0, v4, %[lo]                      \n\t"               \
    "vfmax.vf       v4, v4, %[lo]                      \n\t"               \
    "vfmul.vf       v4, v4, %[log2e]                   \n\t"               \
    "vfadd.vf       v8, v4, %[bias]                    \n\t"               \
    "vfsub.vf       v12, v8, %[bias]                   \n\t"               \
    "vfsub.vv       v4, v4, v12                        \n\t"               \
    "vsll.vi        v8, v8, 23                         \n\t"               \
    "vadd.vx        v8, v8, %[ebias]                   \n\t"               \
    "vfmul.vf       v12, v4, %[c4]                     \n\t"               \
    "vfadd.vf       v12, v12, %[c3]                    \n\t"               \
    "vfmadd.vv      v12, v4, v28                       \n\t"               \
    "vfmadd.vv      v12, v4, v24                       \n\t"               \
    "vfmadd.vv      v12, v4, v20                       \n\t"               \
    "vfmul.vv       v12, v12, v8                       \n\t"               \
    "vfmerge.vfm    v12, v12, %[zero], v0              \n\t"               \
    "vfadd.vv       v16, v16, v12                      \n\t"               \
    "vsetvli        zero, t0, e16, m2, ta, ma          \n\t"               \
    "vfncvt.f.f.w   v2, v12                            \n\t"               \
    "vse16.v        v2, (t3)                           \n\t"               \
    "slli           t2, t0, 1                          \n\t"               \
    "add            t3, t3, t2                         \n\t"               \
    "sub            t1, t1, t0                         \n\t"               \
    "bnez           t1, .Lstrip%=                      \n\t"               \
    "vsetivli       zero, 1, e32, m1, ta, ma           \n\t"               \
    "vmv.v.i        v1, 0                              \n\t"               \
    "vsetvli        zero, %[red_vl], e32, m4, ta, ma   \n\t"               \
    "vfredusum.vs   v1, v16, v1                        \n\t"               \
    "vfmv.f.s       ft1, v1                            \n\t" UPDATE_L_INSN \
    "mv             t1, %[pad_cnt]                     \n\t"               \
    "beqz           t1, .Lpad_done%=                   \n\t"               \
    ".Lpad_loop%=:                                     \n\t"               \
    "vsetvli        t0, t1, e16, m2, ta, ma            \n\t"               \
    "vmv.v.i        v2, 0                              \n\t"               \
    "vse16.v        v2, (t3)                           \n\t"               \
    "slli           t2, t0, 1                          \n\t"               \
    "add            t3, t3, t2                         \n\t"               \
    "sub            t1, t1, t0                         \n\t"               \
    "bnez           t1, .Lpad_loop%=                   \n\t"               \
    ".Lpad_done%=:                                     \n\t"               \
    "add            %[row_ptr], %[row_ptr], %[rstride] \n\t"               \
    "addi           %[m_ptr], %[m_ptr], 4              \n\t"               \
    "addi           %[l_ptr], %[l_ptr], 4              \n\t"               \
    "addi           %[rows_rem], %[rows_rem], -1       \n\t"               \
    "bnez           %[rows_rem], .Lrow_loop%=          \n\t"

#define FLASH_UPDATE_L_FIRST "fsw ft1, 0(%[l_ptr]) \n\t"

#define FLASH_UPDATE_L_CONT              \
    "flw     ft2, 0(%[a_ptr])      \n\t" \
    "flw     ft3, 0(%[l_ptr])      \n\t" \
    "fmadd.s ft1, ft2, ft3, ft1    \n\t" \
    "fsw     ft1, 0(%[l_ptr])      \n\t" \
    "addi    %[a_ptr], %[a_ptr], 4 \n\t"

template <bool DoScale, bool FirstBlock>
inline void Exp2SumStoreRowsFastE32M4(_spe_fp16_ *  row_ptr,
                                      const float * m_ptr,
                                      float *       l_ptr,
                                      const float * a_ptr,
                                      int64_t       rows_rem,
                                      int64_t       valid_cols,
                                      int64_t       pad_cnt,
                                      int64_t       stride_bytes,
                                      size_t        red_vl,
                                      _spe_fp16_    scale_h) {
    constexpr float   kZero    = 0.0f;
    constexpr float   kLo      = -87.0f;
    constexpr float   kLog2E   = 0x1.715476p+0f;
    constexpr float   kBias    = 0x1.8p+23f;
    constexpr int32_t kExpBias = 0x3f800000;
    constexpr float   kC0      = 1.0f;
    constexpr float   kC1      = 0x1.62e01ap-1f;
    constexpr float   kC2      = 0x1.ec0004p-3f;
    constexpr float   kC3      = 0x1.ca52f2p-5f;
    constexpr float   kC4      = 0x1.3b1b5ap-7f;

    if constexpr (DoScale && FirstBlock) {
        (void) a_ptr;
        __asm__ volatile(
            // clang-format off
            FLASH_EXP2_ROWS_ASM("vfmul.vf v2, v2, %[scale_h] \n\t", FLASH_UPDATE_L_FIRST)
            // clang-format on
            : [row_ptr] "+&r"(row_ptr), [m_ptr] "+&r"(m_ptr), [l_ptr] "+&r"(l_ptr), [rows_rem] "+&r"(rows_rem)
            : [cols] "r"(valid_cols), [pad_cnt] "r"(pad_cnt), [rstride] "r"(stride_bytes), [red_vl] "r"(red_vl),
              [ebias] "r"(kExpBias), [scale_h] "f"(scale_h), [zero] "f"(kZero), [lo] "f"(kLo), [log2e] "f"(kLog2E),
              [bias] "f"(kBias), [c0] "f"(kC0), [c1] "f"(kC1), [c2] "f"(kC2), [c3] "f"(kC3), [c4] "f"(kC4)
            : "memory", "cc", "t0", "t1", "t2", "t3", "ft0", "ft1", RVV_CLOBBER_ALL_VREGS);
    } else if constexpr (DoScale && !FirstBlock) {
        __asm__ volatile(
            // clang-format off
            FLASH_EXP2_ROWS_ASM("vfmul.vf v2, v2, %[scale_h] \n\t", FLASH_UPDATE_L_CONT)
            // clang-format on
            : [row_ptr] "+&r"(row_ptr), [m_ptr] "+&r"(m_ptr), [l_ptr] "+&r"(l_ptr), [a_ptr] "+&r"(a_ptr),
              [rows_rem] "+&r"(rows_rem)
            : [cols] "r"(valid_cols), [pad_cnt] "r"(pad_cnt), [rstride] "r"(stride_bytes), [red_vl] "r"(red_vl),
              [ebias] "r"(kExpBias), [scale_h] "f"(scale_h), [zero] "f"(kZero), [lo] "f"(kLo), [log2e] "f"(kLog2E),
              [bias] "f"(kBias), [c0] "f"(kC0), [c1] "f"(kC1), [c2] "f"(kC2), [c3] "f"(kC3), [c4] "f"(kC4)
            : "memory", "cc", "t0", "t1", "t2", "t3", "ft0", "ft1", "ft2", "ft3", RVV_CLOBBER_ALL_VREGS);
    } else if constexpr (!DoScale && FirstBlock) {
        (void) a_ptr;
        (void) scale_h;
        __asm__ volatile(
            // clang-format off
            FLASH_EXP2_ROWS_ASM("", FLASH_UPDATE_L_FIRST)
            // clang-format on
            : [row_ptr] "+&r"(row_ptr), [m_ptr] "+&r"(m_ptr), [l_ptr] "+&r"(l_ptr), [rows_rem] "+&r"(rows_rem)
            : [cols] "r"(valid_cols), [pad_cnt] "r"(pad_cnt), [rstride] "r"(stride_bytes), [red_vl] "r"(red_vl),
              [ebias] "r"(kExpBias), [zero] "f"(kZero), [lo] "f"(kLo), [log2e] "f"(kLog2E), [bias] "f"(kBias),
              [c0] "f"(kC0), [c1] "f"(kC1), [c2] "f"(kC2), [c3] "f"(kC3), [c4] "f"(kC4)
            : "memory", "cc", "t0", "t1", "t2", "t3", "ft0", "ft1", RVV_CLOBBER_ALL_VREGS);
    } else {
        (void) scale_h;
        __asm__ volatile(
            // clang-format off
            FLASH_EXP2_ROWS_ASM("", FLASH_UPDATE_L_CONT)
            // clang-format on
            : [row_ptr] "+&r"(row_ptr), [m_ptr] "+&r"(m_ptr), [l_ptr] "+&r"(l_ptr), [a_ptr] "+&r"(a_ptr),
              [rows_rem] "+&r"(rows_rem)
            : [cols] "r"(valid_cols), [pad_cnt] "r"(pad_cnt), [rstride] "r"(stride_bytes), [red_vl] "r"(red_vl),
              [ebias] "r"(kExpBias), [zero] "f"(kZero), [lo] "f"(kLo), [log2e] "f"(kLog2E), [bias] "f"(kBias),
              [c0] "f"(kC0), [c1] "f"(kC1), [c2] "f"(kC2), [c3] "f"(kC3), [c4] "f"(kC4)
            : "memory", "cc", "t0", "t1", "t2", "t3", "ft0", "ft1", "ft2", "ft3", RVV_CLOBBER_ALL_VREGS);
    }
}

#undef FLASH_UPDATE_L_CONT
#undef FLASH_UPDATE_L_FIRST
#undef FLASH_EXP2_ROWS_ASM
#undef RVV_CLOBBER_ALL_VREGS

inline void ZeroFp16Range(_spe_fp16_ * dst, int64_t count) {
    for (int64_t col = 0; col < count;) {
        const size_t vl = __riscv_vsetvl_e16m2(static_cast<size_t>(count - col));
        __riscv_vse16_v_f16m2(dst + col, __riscv_vfmv_v_f_f16m2(static_cast<_spe_fp16_>(0.0f), vl), vl);
        col += static_cast<int64_t>(vl);
    }
}

inline void FillFp16Range(_spe_fp16_ * dst, int64_t count, _spe_fp16_ val) {
    for (int64_t col = 0; col < count;) {
        const size_t vl = __riscv_vsetvl_e16m2(static_cast<size_t>(count - col));
        __riscv_vse16_v_f16m2(dst + col, __riscv_vfmv_v_f_f16m2(val, vl), vl);
        col += static_cast<int64_t>(vl);
    }
}

// Cold path when at least one row has non-finite m_new (-Inf, +Inf, or NaN).
__attribute__((noinline, cold)) void Exp2SumStoreRowsCold(_spe_fp16_ *  scores,
                                                          int64_t       rows,
                                                          int64_t       valid_cols,
                                                          int64_t       pad_end,
                                                          int64_t       cols_stride,
                                                          const float * m_io,
                                                          float *       l_io,
                                                          const float * alpha_out,
                                                          bool          first_block,
                                                          bool          do_scale,
                                                          _spe_fp16_    scale_h,
                                                          size_t        red_vl) {
    const float      neg_inf      = -std::numeric_limits<float>::infinity();
    const float      qnan         = std::numeric_limits<float>::quiet_NaN();
    const _spe_fp16_ qnan_h       = static_cast<_spe_fp16_>(qnan);
    const int64_t    pad_cnt      = pad_end - valid_cols;
    const int64_t    stride_bytes = cols_stride * static_cast<int64_t>(sizeof(_spe_fp16_));

    for (int64_t r = 0; r < rows; ++r) {
        auto *      row   = scores + r * cols_stride;
        const float m_new = m_io[r];
        if (m_new == neg_inf) {
            ZeroFp16Range(row, pad_end);
            l_io[r] = first_block ? 0.0f : (alpha_out[r] * l_io[r]);
        } else if (std::isnan(m_new)) {
            FillFp16Range(row, valid_cols, qnan_h);
            ZeroFp16Range(row + valid_cols, pad_cnt);
            l_io[r] = qnan;
        } else if (std::isinf(m_new)) {
            // m_new == +Inf: scaled scores == +Inf (or NaN) produce NaN; finite/-Inf scores produce 0.0.
            auto sum_vec = __riscv_vfmv_v_f_f32m4(0.0f, red_vl);
            for (int64_t col = 0; col < valid_cols;) {
                const size_t vl = __riscv_vsetvl_e16m2(static_cast<size_t>(valid_cols - col));
                auto         vh = __riscv_vle16_v_f16m2(row + col, vl);
                if (do_scale) {
                    vh = __riscv_vfmul_vf_f16m2(vh, scale_h, vl);
                }
                const auto vf   = __riscv_vfwcvt_f_f_v_f32m4(vh, vl);
                const auto diff = __riscv_vfsub_vf_f32m4(vf, m_new, vl);
                const auto nan  = __riscv_vmfne_vv_f32m4_b8(diff, diff, vl);
                const auto p    = __riscv_vfmerge_vfm_f32m4(__riscv_vfmv_v_f_f32m4(0.0f, vl), qnan, nan, vl);
                sum_vec         = __riscv_vfadd_vv_f32m4_tu(sum_vec, sum_vec, p, vl);
                __riscv_vse16_v_f16m2(row + col, __riscv_vfncvt_f_f_w_f16m2(p, vl), vl);
                col += static_cast<int64_t>(vl);
            }
            ZeroFp16Range(row + valid_cols, pad_cnt);
            const auto  seed    = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            const float row_sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum_vec, seed, red_vl));
            l_io[r]             = first_block ? row_sum : (alpha_out[r] * l_io[r] + row_sum);
        } else {
            // Sibling finite row: reuse the exact fast degree-4 exp2 path for 1 row.
            if (do_scale) {
                if (first_block) {
                    Exp2SumStoreRowsFastE32M4<true, true>(row, m_io + r, l_io + r, alpha_out + r, 1, valid_cols,
                                                          pad_cnt, stride_bytes, red_vl, scale_h);
                } else {
                    Exp2SumStoreRowsFastE32M4<true, false>(row, m_io + r, l_io + r, alpha_out + r, 1, valid_cols,
                                                           pad_cnt, stride_bytes, red_vl, scale_h);
                }
            } else {
                if (first_block) {
                    Exp2SumStoreRowsFastE32M4<false, true>(row, m_io + r, l_io + r, alpha_out + r, 1, valid_cols,
                                                           pad_cnt, stride_bytes, red_vl, scale_h);
                } else {
                    Exp2SumStoreRowsFastE32M4<false, false>(row, m_io + r, l_io + r, alpha_out + r, 1, valid_cols,
                                                            pad_cnt, stride_bytes, red_vl, scale_h);
                }
            }
        }
    }
}

}  // namespace

bool spe_flash_online_softmax_f16(void *  scores_io,
                                  int64_t rows,
                                  int64_t valid_cols,
                                  int64_t cols_pad,
                                  int64_t cols_stride,
                                  float * m_io,
                                  float * l_io,
                                  float * alpha_out,
                                  bool    first_block,
                                  float   qk_scale) {
    if (rows <= 0 || valid_cols <= 0) {
        return false;
    }
    const int64_t    pad_end      = std::min(cols_stride, std::max(valid_cols, cols_pad));
    const int64_t    pad_cnt      = pad_end - valid_cols;
    const int64_t    stride_bytes = cols_stride * static_cast<int64_t>(sizeof(_spe_fp16_));
    auto *           scores       = static_cast<_spe_fp16_ *>(scores_io);
    const float      qnan         = std::numeric_limits<float>::quiet_NaN();
    const _spe_fp16_ scale_h      = static_cast<_spe_fp16_>(qk_scale);
    const float      scale_f      = static_cast<float>(scale_h);
    const bool       do_scale     = (scale_h != static_cast<_spe_fp16_>(1.0f));
    const bool       can_hoist    = !do_scale || (scale_f > 0.0f && std::isfinite(scale_f));

    // Stage 1: Row max reduction into caller's alpha_out[0..rows-1] scratch.
    if (!do_scale) {
        ReduceRowMaxHoistedE16M2<false>(scores, rows, valid_cols, cols_stride, scale_h, alpha_out);
    } else if (can_hoist) {
        ReduceRowMaxHoistedE16M2<true>(scores, rows, valid_cols, cols_stride, scale_h, alpha_out);
    } else {
        ReduceRowMaxExactScaleE16M2(scores, rows, valid_cols, cols_stride, scale_h, alpha_out);
    }

    // Stage 2: Vectorized e32m1 state update (m_new, degree-7 exp alpha,
    // need_rescale, and has_special detection for non-finite m_new).
    bool need_rescale = false;
    bool has_special  = false;
    if (first_block) {
        for (int64_t r = 0; r < rows;) {
            const size_t vl    = __riscv_vsetvl_e32m1(static_cast<size_t>(rows - r));
            const auto   m_new = __riscv_vle32_v_f32m1(alpha_out + r, vl);
            const auto   abs_m = __riscv_vand_vx_u32m1(__riscv_vreinterpret_v_f32m1_u32m1(m_new), 0x7fffffffu, vl);
            if (__riscv_vcpop_m_b32(__riscv_vmsgeu_vx_u32m1_b32(abs_m, 0x7f800000u, vl), vl) != 0) {
                has_special = true;
            }
            __riscv_vse32_v_f32m1(m_io + r, m_new, vl);
            __riscv_vse32_v_f32m1(alpha_out + r, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
            r += static_cast<int64_t>(vl);
        }
    } else {
        for (int64_t r = 0; r < rows;) {
            const size_t vl      = __riscv_vsetvl_e32m1(static_cast<size_t>(rows - r));
            const auto   m_old   = __riscv_vle32_v_f32m1(m_io + r, vl);
            const auto   rmax    = __riscv_vle32_v_f32m1(alpha_out + r, vl);
            const auto   nan_any = __riscv_vmor_mm_b32(__riscv_vmfne_vv_f32m1_b32(m_old, m_old, vl),
                                                       __riscv_vmfne_vv_f32m1_b32(rmax, rmax, vl), vl);
            auto         m_new   = __riscv_vfmax_vv_f32m1(m_old, rmax, vl);
            m_new                = __riscv_vfmerge_vfm_f32m1(m_new, qnan, nan_any, vl);
            const auto abs_m     = __riscv_vand_vx_u32m1(__riscv_vreinterpret_v_f32m1_u32m1(m_new), 0x7fffffffu, vl);
            if (__riscv_vcpop_m_b32(__riscv_vmsgeu_vx_u32m1_b32(abs_m, 0x7f800000u, vl), vl) != 0) {
                has_special = true;
            }
            const auto same      = __riscv_vmfeq_vv_f32m1_b32(m_new, m_old, vl);
            const auto diff      = __riscv_vfsub_vv_f32m1(m_old, m_new, vl);
            auto       alpha_vec = ExpNonpositiveDeg7M1(diff, vl);
            alpha_vec            = __riscv_vfmerge_vfm_f32m1(alpha_vec, 1.0f, same, vl);
            alpha_vec            = __riscv_vfmerge_vfm_f32m1(alpha_vec, qnan, nan_any, vl);
            if (__riscv_vcpop_m_b32(__riscv_vmfne_vf_f32m1_b32(alpha_vec, 1.0f, vl), vl) != 0) {
                need_rescale = true;
            }
            __riscv_vse32_v_f32m1(m_io + r, m_new, vl);
            __riscv_vse32_v_f32m1(alpha_out + r, alpha_vec, vl);
            r += static_cast<int64_t>(vl);
        }
    }

    // Stage 3: Single-asm all-rows e32m4 degree-4 exp2 + FP32 sum + FP16 store
    // + fused l_io update + padding zeroing (or cold path for special rows).
    const size_t vlmax_m4 = __riscv_vsetvlmax_e32m4();
    const size_t red_vl   = std::min<size_t>(static_cast<size_t>(valid_cols), vlmax_m4);
    if (!has_special) {
        if (do_scale) {
            if (first_block) {
                Exp2SumStoreRowsFastE32M4<true, true>(scores, m_io, l_io, alpha_out, rows, valid_cols, pad_cnt,
                                                      stride_bytes, red_vl, scale_h);
            } else {
                Exp2SumStoreRowsFastE32M4<true, false>(scores, m_io, l_io, alpha_out, rows, valid_cols, pad_cnt,
                                                       stride_bytes, red_vl, scale_h);
            }
        } else {
            if (first_block) {
                Exp2SumStoreRowsFastE32M4<false, true>(scores, m_io, l_io, alpha_out, rows, valid_cols, pad_cnt,
                                                       stride_bytes, red_vl, scale_h);
            } else {
                Exp2SumStoreRowsFastE32M4<false, false>(scores, m_io, l_io, alpha_out, rows, valid_cols, pad_cnt,
                                                        stride_bytes, red_vl, scale_h);
            }
        }
    } else {
        Exp2SumStoreRowsCold(scores, rows, valid_cols, pad_end, cols_stride, m_io, l_io, alpha_out, first_block,
                             do_scale, scale_h, red_vl);
    }
    return need_rescale;
}

// Rescales `n_tiles` contiguous 2048 B IME2 folded FP32 tiles
// (`TileLayout<R<2>, C<4>, R<8>, C<8>>`: offset(r,c) = (r/8)*256 + (c/8)*64 + (r%8)*8 + (c%8)).
void spe_flash_acc_rescale_ime2_f32(void * acc, int64_t rows, int64_t n_tiles, const float * alpha) {
    if (rows <= 0 || n_tiles <= 0) {
        return;
    }
    const int64_t valid_rows = std::min<int64_t>(rows, 16);
    auto *        acc_f32    = static_cast<float *>(acc);

    // Fast path for VLEN >= 1024 (e32m2 >= 64 floats = one full 8x8 (r_in, c_in) block).
    if (__riscv_vsetvlmax_e32m2() >= 64) {
        const auto   idx     = __riscv_vsrl_vx_u32m2(__riscv_vid_v_u32m2(64), 3, 64);
        const auto   ones    = __riscv_vfmv_v_f_f32m2(1.0f, 64);
        const size_t lo_rows = static_cast<size_t>(std::min<int64_t>(valid_rows, 8));
        const auto   a_lo    = __riscv_vle32_v_f32m2_tu(ones, alpha, lo_rows);
        const auto   s_lo    = __riscv_vrgather_vv_f32m2(a_lo, idx, 64);
        const bool   has_hi  = valid_rows > 8;
        vfloat32m2_t s_hi    = ones;
        if (has_hi) {
            const size_t hi_rows = static_cast<size_t>(valid_rows - 8);
            const auto   a_hi    = __riscv_vle32_v_f32m2_tu(ones, alpha + 8, hi_rows);
            s_hi                 = __riscv_vrgather_vv_f32m2(a_hi, idx, 64);
        }
        for (int64_t t = 0; t < n_tiles; ++t) {
            float * tile = acc_f32 + t * 512;
            for (int64_t c_out = 0; c_out < 4; ++c_out) {
                float *    p = tile + c_out * 64;
                const auto v = __riscv_vle32_v_f32m2(p, 64);
                __riscv_vse32_v_f32m2(p, __riscv_vfmul_vv_f32m2(v, s_lo, 64), 64);
            }
            if (has_hi) {
                for (int64_t c_out = 0; c_out < 4; ++c_out) {
                    float *    p = tile + 256 + c_out * 64;
                    const auto v = __riscv_vle32_v_f32m2(p, 64);
                    __riscv_vse32_v_f32m2(p, __riscv_vfmul_vv_f32m2(v, s_hi, 64), 64);
                }
            }
        }
        return;
    }

    // VLEN-agnostic path (each contiguous 8-float chunk belongs to one logical row).
    for (int64_t t = 0; t < n_tiles; ++t) {
        float * tile = acc_f32 + t * 512;
        for (int64_t r = 0; r < valid_rows; ++r) {
            const float a = alpha[r];
            if (a == 1.0f) {
                continue;
            }
            const int64_t r_out = r >> 3;
            const int64_t r_in  = r & 7;
            for (int64_t c_out = 0; c_out < 4; ++c_out) {
                float * p = tile + ((r_out * 4 + c_out) * 8 + r_in) * 8;
                for (int64_t off = 0; off < 8;) {
                    const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(8 - off));
                    const auto   v  = __riscv_vle32_v_f32m2(p + off, vl);
                    __riscv_vse32_v_f32m2(p + off, __riscv_vfmul_vf_f32m2(v, a, vl), vl);
                    off += static_cast<int64_t>(vl);
                }
            }
        }
    }
}

void spe_flash_acc_finalize_ime2_f16(const void *  acc,
                                     void *        dst,
                                     int64_t       dst_row_stride_bytes,
                                     int64_t       rows,
                                     int64_t       dv,
                                     int64_t       n_tiles,
                                     const float * l) {
    if (rows <= 0 || dv <= 0 || n_tiles <= 0) {
        return;
    }
    const int64_t valid_rows = std::min<int64_t>(rows, 16);
    const auto *  acc_f32    = static_cast<const float *>(acc);
    auto *        dst_bytes  = static_cast<uint8_t *>(dst);

    for (int64_t r = 0; r < valid_rows; ++r) {
        const float   inv_l   = 1.0f / l[r];
        const int64_t r_out   = r >> 3;
        const int64_t r_in    = r & 7;
        auto *        out_row = reinterpret_cast<_spe_fp16_ *>(dst_bytes + r * dst_row_stride_bytes);
        for (int64_t t = 0; t < n_tiles; ++t) {
            const int64_t col_base = t * 32;
            if (col_base >= dv) {
                break;
            }
            const int64_t valid_c = std::min<int64_t>(32, dv - col_base);
            const float * tile    = acc_f32 + t * 512;
            for (int64_t c_out = 0; c_out < 4 && c_out * 8 < valid_c; ++c_out) {
                const int64_t chunk = std::min<int64_t>(8, valid_c - c_out * 8);
                const float * src   = tile + ((r_out * 4 + c_out) * 8 + r_in) * 8;
                auto *        out   = out_row + col_base + c_out * 8;
                for (int64_t off = 0; off < chunk;) {
                    const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(chunk - off));
                    const auto   v  = __riscv_vle32_v_f32m2(src + off, vl);
                    const auto   h  = __riscv_vfncvt_f_f_w_f16m1(__riscv_vfmul_vf_f32m2(v, inv_l, vl), vl);
                    __riscv_vse16_v_f16m1(out + off, h, vl);
                    off += static_cast<int64_t>(vl);
                }
            }
        }
    }
}

}  // namespace mlir::speir::spekernel_ext::rvv
