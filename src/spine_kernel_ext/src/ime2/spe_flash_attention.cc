// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// IME2 VLENB128 zero-stack micro-kernels for TCM-resident strip-mined FP16
// FlashAttention:
//   - spe_flash_acc_finalize_ime2_f16: folded FP32 -> normalized FP16 finalize
//   - spe_flash_pack_v_f16: full 64-col + tail-col (1..63) + row-tail (1..7)
//     V pack via 12 smt.vpack.vv transpose instructions (zero strided stores)
//   - spe_flash_pv_acc: fused in-register per-row FP32 rescale + upstream
//     MMT4D_FP16_M16N32K8_COMPUTE_LOOP accumulation across arbitrary m >= 1.

#include "spe_kernel_ext.h"

#include <algorithm>
#include <array>
#include <cstdint>

#include "ime2/micro-kernel/spe_mmt4d_asm.h"
#include "spe_kernel_def.h"

#if defined(__riscv)

namespace mlir::speir::spekernel_ext::ime2 {
namespace {

#define IME2_CLOBBER_VREGS                                                                                       \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", \
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

#define FLASH_SCALE_ROW_LT16(VREG, OFF)          \
    "flw                ft0, " OFF               \
    "(t1)   \n\t"                                \
    "fdiv.s             ft0, %[one], ft0   \n\t" \
    "vfmul.vf           " VREG ", " VREG         \
    ", ft0 \n\t"                                 \
    "addi               t2, t2, -1         \n\t" \
    "blez               t2, .Lscaled%=     \n\t"

#define FLASH_SCALE_ROW_M16(VREG, OFF, FREG)     \
    "flw                " FREG ", " OFF          \
    "(t1) \n\t"                                  \
    "fdiv.s             " FREG ", %[one], " FREG \
    " \n\t"                                      \
    "vfmul.vf           " VREG ", " VREG ", " FREG " \n\t"

inline void FinalizeFlashTileF16(size_t m, size_t n, const void * acc, const float * l, int8_t * c, int64_t cs) {
    const float one = 1.0f;
    __asm__ volatile(
        // clang-format off
        "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
        "vle32.v            v16, (%[acc])                   \n\t"
        "addi               t1, %[acc], 1024                \n\t"
        "vle32.v            v24, (t1)                       \n\t"
        "vsetvli            t0, zero, e32, m1               \n\t"
        MMT4D_FP16_UNPACK_M16N32
        "vsetvli            t0, %[n], e32, m1               \n\t"
        "mv                 t1, %[l]                        \n\t"
        "srli               t2, %[m], 4                     \n\t"
        "bnez               t2, .Lscale_m16%=               \n\t"
        "mv                 t2, %[m]                        \n\t"
        FLASH_SCALE_ROW_LT16("v16", "0")
        FLASH_SCALE_ROW_LT16("v17", "4")
        FLASH_SCALE_ROW_LT16("v18", "8")
        FLASH_SCALE_ROW_LT16("v19", "12")
        FLASH_SCALE_ROW_LT16("v20", "16")
        FLASH_SCALE_ROW_LT16("v21", "20")
        FLASH_SCALE_ROW_LT16("v22", "24")
        FLASH_SCALE_ROW_LT16("v23", "28")
        FLASH_SCALE_ROW_LT16("v24", "32")
        FLASH_SCALE_ROW_LT16("v25", "36")
        FLASH_SCALE_ROW_LT16("v26", "40")
        FLASH_SCALE_ROW_LT16("v27", "44")
        FLASH_SCALE_ROW_LT16("v28", "48")
        FLASH_SCALE_ROW_LT16("v29", "52")
        FLASH_SCALE_ROW_LT16("v30", "56")
        "flw                ft0, 60(t1)                     \n\t"
        "fdiv.s             ft0, %[one], ft0                \n\t"
        "vfmul.vf           v31, v31, ft0                   \n\t"
        "j                  .Lscaled%=                      \n\t"
        ".Lscale_m16%=:                                     \n\t"
        FLASH_SCALE_ROW_M16("v16", "0",  "ft0")
        FLASH_SCALE_ROW_M16("v17", "4",  "ft1")
        FLASH_SCALE_ROW_M16("v18", "8",  "ft0")
        FLASH_SCALE_ROW_M16("v19", "12", "ft1")
        FLASH_SCALE_ROW_M16("v20", "16", "ft0")
        FLASH_SCALE_ROW_M16("v21", "20", "ft1")
        FLASH_SCALE_ROW_M16("v22", "24", "ft0")
        FLASH_SCALE_ROW_M16("v23", "28", "ft1")
        FLASH_SCALE_ROW_M16("v24", "32", "ft0")
        FLASH_SCALE_ROW_M16("v25", "36", "ft1")
        FLASH_SCALE_ROW_M16("v26", "40", "ft0")
        FLASH_SCALE_ROW_M16("v27", "44", "ft1")
        FLASH_SCALE_ROW_M16("v28", "48", "ft0")
        FLASH_SCALE_ROW_M16("v29", "52", "ft1")
        FLASH_SCALE_ROW_M16("v30", "56", "ft0")
        FLASH_SCALE_ROW_M16("v31", "60", "ft1")
        ".Lscaled%=:                                        \n\t"
        "vsetvli            t0, %[n], e16, mf2              \n\t"
        "srli               t2, %[m], 4                     \n\t"
        MMT4D_FP16_CONVERT_M16N32
        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+&r"(c), [m] "+&r"(m)
        : [acc] "r"(acc), [l] "r"(l), [n] "r"(n), [cs] "r"(cs), [one] "f"(one)
        : "memory", "cc", "t0", "t1", "t2", "ft0", "ft1", IME2_CLOBBER_VREGS);
}

#undef FLASH_SCALE_ROW_M16
#undef FLASH_SCALE_ROW_LT16

// Transpose 8x64 FP16 (v0..v7) -> two [32, 8] FP16 tiles (v16..v19 and v20..v23).
#define FLASH_PACK_V_TRANSPOSE_8X64                         \
    "vsetvli            t0, zero, e16, m1, tu, mu     \n\t" \
    "smt.vpack.vv       v16, v0, v1, 0                \n\t" \
    "smt.vpack.vv       v18, v2, v3, 0                \n\t" \
    "smt.vpack.vv       v20, v4, v5, 0                \n\t" \
    "smt.vpack.vv       v22, v6, v7, 0                \n\t" \
    "vsetvli            t0, zero, e32, m1, tu, mu     \n\t" \
    "smt.vpack.vv       v0, v16, v18, 0               \n\t" \
    "smt.vpack.vv       v2, v17, v19, 0               \n\t" \
    "smt.vpack.vv       v4, v20, v22, 0               \n\t" \
    "smt.vpack.vv       v6, v21, v23, 0               \n\t" \
    "vsetvli            t0, zero, e64, m1, tu, mu     \n\t" \
    "smt.vpack.vv       v16, v0, v4, 0                \n\t" \
    "smt.vpack.vv       v18, v1, v5, 0                \n\t" \
    "smt.vpack.vv       v20, v2, v6, 0                \n\t" \
    "smt.vpack.vv       v22, v3, v7, 0                \n\t"

inline void PackVFull64Slabs(const uint8_t * src,
                             int64_t         is0,
                             uint8_t *       dst0,
                             uint8_t *       dst1,
                             int64_t         os1,
                             int64_t         mc_full) {
    if (mc_full <= 0) {
        return;
    }
    __asm__ volatile(
        // clang-format off
        ".Lpf64%=:                                          \n\t"
        "mv                 t1, %[src]                      \n\t"
        "vsetvli            t0, zero, e16, m1, tu, mu       \n\t"
        "vle16.v            v0, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v1, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v2, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v3, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v4, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v5, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v6, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v7, (t1)                        \n\t"
        "add                %[src], t1, %[is0]              \n\t"
        FLASH_PACK_V_TRANSPOSE_8X64
        "vsetvli            t0, zero, e8, m1, tu, mu        \n\t"
        "mv                 t1, %[dst0]                     \n\t"
        "vse8.v             v16, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v17, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v18, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v19, (t1)                       \n\t"
        "add                %[dst0], %[dst0], %[os1]        \n\t"
        "mv                 t1, %[dst1]                     \n\t"
        "vse8.v             v20, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v21, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v22, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v23, (t1)                       \n\t"
        "add                %[dst1], %[dst1], %[os1]        \n\t"
        "addi               %[mc], %[mc], -1                \n\t"
        "bnez               %[mc], .Lpf64%=                 \n\t"
        // clang-format on
        : [src] "+&r"(src), [dst0] "+&r"(dst0), [dst1] "+&r"(dst1), [mc] "+&r"(mc_full)
        : [is0] "r"(is0), [os1] "r"(os1)
        : "memory", "cc", "t0", "t1", IME2_CLOBBER_VREGS);
}

inline void PackVTailColsFullRows(const uint8_t * src,
                                  int64_t         is0,
                                  uint8_t *       dst0,
                                  uint8_t *       dst1,
                                  int64_t         os1,
                                  int64_t         mc_full,
                                  int64_t         valid_c,
                                  int64_t         write_two) {
    if (mc_full <= 0) {
        return;
    }
    __asm__ volatile(
        // clang-format off
        ".Lptc%=:                                           \n\t"
        "vsetvli            t0, zero, e16, m1, tu, mu       \n\t"
        "vmv.v.i            v0, 0                           \n\t"
        "vmv.v.i            v1, 0                           \n\t"
        "vmv.v.i            v2, 0                           \n\t"
        "vmv.v.i            v3, 0                           \n\t"
        "vmv.v.i            v4, 0                           \n\t"
        "vmv.v.i            v5, 0                           \n\t"
        "vmv.v.i            v6, 0                           \n\t"
        "vmv.v.i            v7, 0                           \n\t"
        "mv                 t1, %[src]                      \n\t"
        "vsetvli            t0, %[vc], e16, m1, tu, mu      \n\t"
        "vle16.v            v0, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v1, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v2, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v3, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v4, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v5, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v6, (t1)                        \n\t"
        "add                t1, t1, %[is0]                  \n\t"
        "vle16.v            v7, (t1)                        \n\t"
        "add                %[src], t1, %[is0]              \n\t"
        FLASH_PACK_V_TRANSPOSE_8X64
        "vsetvli            t0, zero, e8, m1, tu, mu        \n\t"
        "mv                 t1, %[dst0]                     \n\t"
        "vse8.v             v16, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v17, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v18, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v19, (t1)                       \n\t"
        "add                %[dst0], %[dst0], %[os1]        \n\t"
        "beqz               %[w2], .Lptc_next%=             \n\t"
        "mv                 t1, %[dst1]                     \n\t"
        "vse8.v             v20, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v21, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v22, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v23, (t1)                       \n\t"
        "add                %[dst1], %[dst1], %[os1]        \n\t"
        ".Lptc_next%=:                                      \n\t"
        "addi               %[mc], %[mc], -1                \n\t"
        "bnez               %[mc], .Lptc%=                  \n\t"
        // clang-format on
        : [src] "+&r"(src), [dst0] "+&r"(dst0), [dst1] "+&r"(dst1), [mc] "+&r"(mc_full)
        : [is0] "r"(is0), [os1] "r"(os1), [vc] "r"(valid_c), [w2] "r"(write_two)
        : "memory", "cc", "t0", "t1", IME2_CLOBBER_VREGS);
}

#define PACK_V_LOAD_ROW_LT8(VREG)              \
    "vle16.v            " VREG                 \
    ", (t1)   \n\t"                            \
    "addi               t2, t2, -1       \n\t" \
    "blez               t2, .Lpr_pack%=  \n\t" \
    "add                t1, t1, %[is0]   \n\t"

inline void PackVPartialRowSlab(const uint8_t * src,
                                int64_t         is0,
                                uint8_t *       dst0,
                                uint8_t *       dst1,
                                int64_t         valid_r,
                                int64_t         valid_c,
                                int64_t         write_two) {
    if (valid_r <= 0 || valid_c <= 0) {
        return;
    }
    __asm__ volatile(
        // clang-format off
        "vsetvli            t0, zero, e16, m1, tu, mu       \n\t"
        "vmv.v.i            v0, 0                           \n\t"
        "vmv.v.i            v1, 0                           \n\t"
        "vmv.v.i            v2, 0                           \n\t"
        "vmv.v.i            v3, 0                           \n\t"
        "vmv.v.i            v4, 0                           \n\t"
        "vmv.v.i            v5, 0                           \n\t"
        "vmv.v.i            v6, 0                           \n\t"
        "vmv.v.i            v7, 0                           \n\t"
        "mv                 t1, %[src]                      \n\t"
        "mv                 t2, %[vr]                       \n\t"
        "vsetvli            t0, %[vc], e16, m1, tu, mu      \n\t"
        PACK_V_LOAD_ROW_LT8("v0")
        PACK_V_LOAD_ROW_LT8("v1")
        PACK_V_LOAD_ROW_LT8("v2")
        PACK_V_LOAD_ROW_LT8("v3")
        PACK_V_LOAD_ROW_LT8("v4")
        PACK_V_LOAD_ROW_LT8("v5")
        PACK_V_LOAD_ROW_LT8("v6")
        "vle16.v            v7, (t1)                        \n\t"
        ".Lpr_pack%=:                                       \n\t"
        FLASH_PACK_V_TRANSPOSE_8X64
        "vsetvli            t0, zero, e8, m1, tu, mu        \n\t"
        "mv                 t1, %[dst0]                     \n\t"
        "vse8.v             v16, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v17, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v18, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v19, (t1)                       \n\t"
        "beqz               %[w2], .Lpr_done%=              \n\t"
        "mv                 t1, %[dst1]                     \n\t"
        "vse8.v             v20, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v21, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v22, (t1)                       \n\t"
        "addi               t1, t1, 128                     \n\t"
        "vse8.v             v23, (t1)                       \n\t"
        ".Lpr_done%=:                                       \n\t"
        // clang-format on
        :
        : [src] "r"(src), [is0] "r"(is0), [dst0] "r"(dst0), [dst1] "r"(dst1), [vr] "r"(valid_r), [vc] "r"(valid_c),
          [w2] "r"(write_two)
        : "memory", "cc", "t0", "t1", "t2", IME2_CLOBBER_VREGS);
}

#undef PACK_V_LOAD_ROW_LT8
#undef FLASH_PACK_V_TRANSPOSE_8X64

inline void FlashPvAccMicroInit(size_t kc, const void * a, const void * b, void * acc) {
    __asm__ volatile(
        // clang-format off
        MMT4D_FP16_M16N32K8_INIT
        MMT4D_FP16_M16N32K8_COMPUTE_LOOP
        "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
        "vse32.v            v16, (%[acc])                   \n\t"
        "addi               t1, %[acc], 1024                \n\t"
        "vse32.v            v24, (t1)                       \n\t"
        // clang-format on
        :
        : [a] "r"(a), [b] "r"(b), [kc] "r"(kc), [acc] "r"(acc)
        : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "s1", "s2", "s3", "s4", IME2_CLOBBER_VREGS);
}

inline void FlashPvAccMicroCont(size_t kc, const void * a, const void * b, void * acc) {
    __asm__ volatile(
        // clang-format off
        "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
        "vle32.v            v16, (%[acc])                   \n\t"
        "addi               t1, %[acc], 1024                \n\t"
        "vle32.v            v24, (t1)                       \n\t"
        "vsetvli            t0, zero, e16, m1               \n\t"
        "addi               a1, %[a], 0                     \n\t"
        "addi               a2, %[a], 8*8*2                 \n\t"
        "addi               s1, %[b], 0                     \n\t"
        "addi               s2, %[b], 8*8*2                 \n\t"
        "addi               s3, %[b], 8*8*4                 \n\t"
        "addi               s4, %[b], 8*8*6                 \n\t"
        "srli               t2, %[kc], 2                    \n\t"
        MMT4D_FP16_M16N32K8_COMPUTE_LOOP
        "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
        "vse32.v            v16, (%[acc])                   \n\t"
        "addi               t1, %[acc], 1024                \n\t"
        "vse32.v            v24, (t1)                       \n\t"
        // clang-format on
        :
        : [a] "r"(a), [b] "r"(b), [kc] "r"(kc), [acc] "r"(acc)
        : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "s1", "s2", "s3", "s4", IME2_CLOBBER_VREGS);
}

// Fused in-register per-row FP32 rescale + PV K-chunk accumulation (saves 4 KiB
// accumulator traffic per rescaled 16x32 tile; tail rows > valid_m padded with 1.0f).
inline void FlashPvAccMicroRescale(size_t        kc,
                                   const void *  a,
                                   const void *  b,
                                   void *        acc,
                                   const float * alpha,
                                   size_t        lo_rows,
                                   size_t        hi_rows) {
    const float one = 1.0f;
    __asm__ volatile(
        // clang-format off
        "vsetvli            t0, zero, e32, m2, tu, mu       \n\t"
        "vid.v              v4                              \n\t"
        "vsrl.vi            v4, v4, 3                       \n\t"
        "vfmv.v.f           v6, %[one]                      \n\t"
        "vmv2r.v            v8, v6                          \n\t"
        "vsetvli            t0, %[lo_r], e32, m2, tu, mu    \n\t"
        "vle32.v            v8, (%[alpha])                  \n\t"
        "vsetvli            t0, zero, e32, m2, tu, mu       \n\t"
        "vrgather.vv        v0, v8, v4                      \n\t"
        "vmv2r.v            v2, v6                          \n\t"
        "beqz               %[hi_r], .Ls_ready%=            \n\t"
        "vmv2r.v            v8, v6                          \n\t"
        "addi               t1, %[alpha], 32                \n\t"
        "vsetvli            t0, %[hi_r], e32, m2, tu, mu    \n\t"
        "vle32.v            v8, (t1)                        \n\t"
        "vsetvli            t0, zero, e32, m2, tu, mu       \n\t"
        "vrgather.vv        v2, v8, v4                      \n\t"
        ".Ls_ready%=:                                       \n\t"
        "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
        "vle32.v            v16, (%[acc])                   \n\t"
        "addi               t1, %[acc], 1024                \n\t"
        "vle32.v            v24, (t1)                       \n\t"
        "vsetvli            t0, zero, e32, m2, tu, mu       \n\t"
        "vfmul.vv           v16, v16, v0                    \n\t"
        "vfmul.vv           v18, v18, v0                    \n\t"
        "vfmul.vv           v20, v20, v0                    \n\t"
        "vfmul.vv           v22, v22, v0                    \n\t"
        "vfmul.vv           v24, v24, v2                    \n\t"
        "vfmul.vv           v26, v26, v2                    \n\t"
        "vfmul.vv           v28, v28, v2                    \n\t"
        "vfmul.vv           v30, v30, v2                    \n\t"
        "vsetvli            t0, zero, e16, m1               \n\t"
        "addi               a1, %[a], 0                     \n\t"
        "addi               a2, %[a], 8*8*2                 \n\t"
        "addi               s1, %[b], 0                     \n\t"
        "addi               s2, %[b], 8*8*2                 \n\t"
        "addi               s3, %[b], 8*8*4                 \n\t"
        "addi               s4, %[b], 8*8*6                 \n\t"
        "srli               t2, %[kc], 2                    \n\t"
        MMT4D_FP16_M16N32K8_COMPUTE_LOOP
        "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
        "vse32.v            v16, (%[acc])                   \n\t"
        "addi               t1, %[acc], 1024                \n\t"
        "vse32.v            v24, (t1)                       \n\t"
        // clang-format on
        :
        : [a] "r"(a), [b] "r"(b), [kc] "r"(kc), [acc] "r"(acc), [alpha] "r"(alpha), [lo_r] "r"(lo_rows),
          [hi_r] "r"(hi_rows), [one] "f"(one)
        : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "s1", "s2", "s3", "s4", IME2_CLOBBER_VREGS);
}

#undef IME2_CLOBBER_VREGS

}  // namespace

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
    const size_t valid_rows = static_cast<size_t>(std::min<int64_t>(rows, 16));
    const auto * acc_bytes  = static_cast<const uint8_t *>(acc);
    auto *       dst_bytes  = static_cast<int8_t *>(dst);

    for (int64_t t = 0; t < n_tiles; ++t) {
        const int64_t col_base = t * 32;
        if (col_base >= dv) {
            break;
        }
        const size_t valid_n = static_cast<size_t>(std::min<int64_t>(32, dv - col_base));
        FinalizeFlashTileF16(valid_rows, valid_n, acc_bytes + t * 2048, l, dst_bytes + col_base * 2,
                             dst_row_stride_bytes);
    }
}

void spe_flash_pack_v_f16(ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>         src,
                          std::array<int64_t, 2>                           src_stride,
                          PackedPtr<_spe_fp16_, Tile2D_T<8, 32>, ColMajor> dst,
                          std::array<int64_t, 2>                           dst_stride,
                          int64_t                                          rows,
                          int64_t                                          cols) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    if (src_stride[1] != static_cast<int64_t>(sizeof(_spe_fp16_))) {
        scalar::spe_flash_pack_v_f16(src, src_stride, dst, dst_stride, rows, cols);
        return;
    }
    const auto *  src_base = reinterpret_cast<const uint8_t *>(src.data());
    auto *        dst_base = reinterpret_cast<uint8_t *>(dst.data());
    const int64_t is0      = src_stride[0];
    const int64_t os0      = dst_stride[0];
    const int64_t os1      = dst_stride[1];
    const int64_t mc_full  = rows / 8;
    const int64_t rem_r    = rows % 8;
    const int64_t nc2      = cols / 64;
    const int64_t rem_c    = cols % 64;

    for (int64_t g = 0; g < nc2; ++g) {
        const uint8_t * s_col = src_base + g * 64 * 2;
        uint8_t *       d0    = dst_base + (2 * g) * os0;
        uint8_t *       d1    = d0 + os0;
        if (mc_full > 0) {
            PackVFull64Slabs(s_col, is0, d0, d1, os1, mc_full);
        }
        if (rem_r > 0) {
            PackVPartialRowSlab(s_col + mc_full * 8 * is0, is0, d0 + mc_full * os1, d1 + mc_full * os1, rem_r, 64, 1);
        }
    }

    if (rem_c > 0) {
        const uint8_t * s_col     = src_base + nc2 * 64 * 2;
        uint8_t *       d0        = dst_base + (2 * nc2) * os0;
        const int64_t   write_two = rem_c > 32 ? 1 : 0;
        uint8_t *       d1        = write_two ? (d0 + os0) : d0;
        if (mc_full > 0) {
            PackVTailColsFullRows(s_col, is0, d0, d1, os1, mc_full, rem_c, write_two);
        }
        if (rem_r > 0) {
            PackVPartialRowSlab(s_col + mc_full * 8 * is0, is0, d0 + mc_full * os1, d1 + mc_full * os1, rem_r, rem_c,
                                write_two);
        }
    }
}

using Ime2AccTile = TileLayout<R<2>, C<4>, R<8>, C<8>>;

template <>
void spe_flash_pv_acc<PackedPtr<float, Ime2AccTile>>(ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>> lhs,
                                                     std::array<int64_t, 2>                    lhs_stride,
                                                     ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>> rhs,
                                                     std::array<int64_t, 2>                    rhs_stride,
                                                     PackedPtr<float, Ime2AccTile>             acc,
                                                     std::array<int64_t, 2>                    acc_tile_stride,
                                                     const float *                             alpha,
                                                     int64_t                                   m,
                                                     int64_t                                   n,
                                                     int64_t                                   kc,
                                                     bool                                      init_zero,
                                                     bool                                      need_rescale) {
    if (m <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    if (kc > 1 && (lhs_stride[1] != 16 * 8 * 2 || rhs_stride[1] != 32 * 8 * 2)) {
        scalar::spe_flash_pv_acc(lhs, lhs_stride, rhs, rhs_stride, acc, acc_tile_stride, alpha, m, n, kc, init_zero,
                                 need_rescale);
        return;
    }
    const auto * lhs_ptr = reinterpret_cast<const uint8_t *>(lhs.data());
    const auto * rhs_ptr = reinterpret_cast<const uint8_t *>(rhs.data());
    auto *       acc_ptr = reinterpret_cast<uint8_t *>(acc.data());

    for (int64_t mi = 0, mc = 0; mi < m; mi += 16, ++mc) {
        const int64_t valid_m  = std::min<int64_t>(16, m - mi);
        const auto *  lhs_mc   = lhs_ptr + mc * lhs_stride[0];
        auto *        acc_mc   = acc_ptr + mc * acc_tile_stride[0];
        const float * alpha_mc = alpha ? (alpha + mi) : nullptr;
        bool          do_scale = false;
        if (!init_zero && need_rescale && alpha_mc) {
            for (int64_t r = 0; r < valid_m; ++r) {
                if (alpha_mc[r] != 1.0f) {
                    do_scale = true;
                    break;
                }
            }
        }
        const size_t lo_rows = static_cast<size_t>(std::min<int64_t>(valid_m, 8));
        const size_t hi_rows = static_cast<size_t>(std::max<int64_t>(0, valid_m - 8));

        for (int64_t ni = 0, nc = 0; ni < n; ni += 32, ++nc) {
            const auto * rhs_nc   = rhs_ptr + nc * rhs_stride[0];
            auto *       acc_tile = acc_mc + nc * acc_tile_stride[1];
            if (init_zero) {
                FlashPvAccMicroInit(static_cast<size_t>(kc), lhs_mc, rhs_nc, acc_tile);
            } else if (do_scale) {
                FlashPvAccMicroRescale(static_cast<size_t>(kc), lhs_mc, rhs_nc, acc_tile, alpha_mc, lo_rows, hi_rows);
            } else {
                FlashPvAccMicroCont(static_cast<size_t>(kc), lhs_mc, rhs_nc, acc_tile);
            }
        }
    }
}

}  // namespace mlir::speir::spekernel_ext::ime2

#endif  // defined(__riscv)
