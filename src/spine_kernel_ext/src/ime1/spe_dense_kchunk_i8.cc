// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// IME1 INT8 K-chunked accumulation (MMT4D m8n16k8, DirectConv2D 3x3 s1
// m8n16k8, and DirectConv1D 1x{3,5,7,11} s1 m8n16k8) and zero-stack
// in-register INT32 epilogue finalization (PackedPtr ABI, VLEN256). All paths
// share the standard folded TileLayout<R<2>, C<4>, R<4>, C<4>> accumulator
// view (512 B per 8x16 micro-tile matching v16..v31) and reuse upstream macros.

#include "spe_kernel_ext.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "ime1/micro-kernel/spe_direct_conv2d_quantize_channel_x8x8_stride1_asm.h"
#include "ime1/micro-kernel/spe_mmt4d_quantize_x8x8_asm.h"
#include "spe_kernel_def.h"

#if defined(__riscv)

namespace mlir::speir::spekernel_ext::ime1 {
namespace {

using mlir::speir::spekernel::spe_epilogue_params_t;
using Ime1AccTile = TileLayout<R<2>, C<4>, R<4>, C<4>>;

#define IME1_CLOBBER_VREGS                                                                                       \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", \
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

// Pure S8 m8n16k8 K-chunk accumulation loop (same compute body as upstream
// GEMM_s8s8s8_M8N16_BODY, omitting SLIDE_M8x16 so v16..v31 stay in native
// TileLayout<R<2>, C<4>, R<4>, C<4>> form across chunks).
#define IME1_MMT4D_I8_M8N16K8_ACC_BODY                                                                              \
    "vsetvli          " _A2 ", zero, e32, m1, tu, mu         \n\t" setAddrM8x16 "srli             " _TMP_VL ", " _K \
    ", 2                 \n\t"                                                                                      \
    "blez             " _TMP_VL ", .Ltail_m8n16%=            \n\t" MMT4D_QUANTIZE_S8_8x8x16_I                       \
    "addi             " _TMP_VL ", " _TMP_VL                                                                        \
    ", -1           \n\t"                                                                                           \
    "blez             " _TMP_VL                                                                                     \
    ", .Lmain_tail_m8n16%=       \n\t"                                                                              \
    ".align 4                                                \n\t"                                                  \
    ".Lmain_m8n16%=:                                         \n\t" MMT4D_QUANTIZE_S8_8x8x16_M2                      \
        MMT4D_QUANTIZE_S8_8x8x16_M3 MMT4D_QUANTIZE_S8_8x8x16_M4 MMT4D_QUANTIZE_S8_8x8x16_M1                         \
    "addi             " _TMP_VL ", " _TMP_VL                                                                        \
    ", -1           \n\t"                                                                                           \
    "bgtz             " _TMP_VL                                                                                     \
    ", .Lmain_m8n16%=            \n\t"                                                                              \
    ".Lmain_tail_m8n16%=:                                    \n\t" MMT4D_QUANTIZE_S8_8x8x16_E2                      \
        MMT4D_QUANTIZE_S8_8x8x16_E3 MMT4D_QUANTIZE_S8_8x8x16_E4                                                     \
    ".Ltail_m8n16%=:                                         \n\t"                                                  \
    "andi             " _TMP_VL ", " _K                                                                             \
    ", 3                 \n\t"                                                                                      \
    "blez             " _TMP_VL                                                                                     \
    ", .Ldone_m8n16%=            \n\t"                                                                              \
    "vsetvli          " _A2                                                                                         \
    ", zero, e8, m1, tu, mu          \n\t"                                                                          \
    ".Ltailloop_m8n16%=:                                     \n\t" INT_M8x16_TAILLOOP "addi             " _TMP_VL   \
    ", " _TMP_VL                                                                                                    \
    ", -1           \n\t"                                                                                           \
    "bgtz             " _TMP_VL                                                                                     \
    ", .Ltailloop_m8n16%=        \n\t"                                                                              \
    ".Ldone_m8n16%=:                                         \n\t"                                                  \
    "vsetvli          t0, zero, e32, m8, tu, mu              \n\t"                                                  \
    "vse32.v          v16, (%[acc])                          \n\t"                                                  \
    "addi             t1, %[acc], 256                        \n\t"                                                  \
    "vse32.v          v24, (t1)                              \n\t"

inline void Mmt4dI8KChunkAccMicro(int64_t kc, const void * lhs, const void * rhs, void * acc, bool init_zero) {
    if (init_zero) {
        __asm__ volatile(
            // clang-format off
            "vsetvli          t0, zero, e32, m8, tu, mu              \n\t"
            "vxor.vv          v16, v16, v16                          \n\t"
            "vxor.vv          v24, v24, v24                          \n\t"
            IME1_MMT4D_I8_M8N16K8_ACC_BODY
            // clang-format on
            :
            : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [acc] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
              IME1_CLOBBER_VREGS);
    } else {
        __asm__ volatile(
            // clang-format off
            "vsetvli          t0, zero, e32, m8, tu, mu              \n\t"
            "vle32.v          v16, (%[acc])                          \n\t"
            "addi             t1, %[acc], 256                        \n\t"
            "vle32.v          v24, (t1)                              \n\t"
            IME1_MMT4D_I8_M8N16K8_ACC_BODY
            // clang-format on
            :
            : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [acc] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
              IME1_CLOBBER_VREGS);
    }
}

#define IME1_DIRECT3X3_I8_M8N16K8_ACC_BODY                                                                       \
    "li                   t3, 3                             \n\t"                                                \
    "vsetvli              t0, zero, e8, m1, tu, mu          \n\t"                                                \
    ".Lkh_loop%=:                                           \n\t"                                                \
    "addi                 s1, %[W], 0                       \n\t"                                                \
    "addi                 s2, %[W], 4*8                     \n\t"                                                \
    "addi                 s3, %[W], 4*8*2                   \n\t"                                                \
    "addi                 s4, %[W], 4*8*3                   \n\t"                                                \
    "addi                 a1, %[A], 0                       \n\t"                                                \
    "addi                 a2, %[A], 4*8                     \n\t"                                                \
    "add                  a3, %[A], %[ATS]                  \n\t"                                                \
    "add                  %[A], %[A], %[ARS]                \n\t"                                                \
    "srli                 t2, %[KC], 2                      \n\t"                                                \
    "blez                 t2, .Lkc1_tail%=                  \n\t" CONV2D3x3_PRELOAD_8x16c8                       \
    "addi                 t2, t2, -1                        \n\t"                                                \
    "blez                 t2, .Lkc4_tail%=                  \n\t"                                                \
    ".Lkc4_main%=:                                          \n\t" CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2    \
        CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2                                                              \
    "addi                 t2, t2, -1                        \n\t"                                                \
    "bgtz                 t2, .Lkc4_main%=                  \n\t"                                                \
    ".Lkc4_tail%=:                                          \n\t" CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_M2    \
        CONV2D3x3_8x16c8s3_M1 CONV2D3x3_8x16c8s3_E2                                                              \
    ".Lkc1_tail%=:                                          \n\t"                                                \
    "andi                 t2, %[KC], 3                      \n\t"                                                \
    "blez                 t2, .Lkh_next%=                   \n\t"                                                \
    ".Lkc1_loop%=:                                          \n\t" CONV2D3x3_PRELOAD_8x16c8 CONV2D3x3_8x16c8s3_T1 \
    "addi                 t2, t2, -1                        \n\t"                                                \
    "bgtz                 t2, .Lkc1_loop%=                  \n\t"                                                \
    ".Lkh_next%=:                                           \n\t"                                                \
    "addi                 %[W], %[W], 3*8*16                \n\t"                                                \
    "addi                 t3, t3, -1                        \n\t"                                                \
    "bgtz                 t3, .Lkh_loop%=                   \n\t"                                                \
    "vsetvli              t0, zero, e32, m8, tu, mu         \n\t"                                                \
    "vse32.v              v16, (%[ACC])                     \n\t"                                                \
    "addi                 t1, %[ACC], 256                   \n\t"                                                \
    "vse32.v              v24, (t1)                         \n\t"

inline void DirectConv2dI8KChunkAccMicro(size_t       kc,
                                         const void * a,
                                         const void * w,
                                         size_t       a_row_stride,
                                         size_t       a_tile_stride,
                                         void *       acc,
                                         bool         init_zero) {
    if (init_zero) {
        __asm__ volatile(
            // clang-format off
            "vsetvli              t0, zero, e32, m8, tu, mu         \n\t"
            "vxor.vv              v16, v16, v16                     \n\t"
            "vxor.vv              v24, v24, v24                     \n\t"
            IME1_DIRECT3X3_I8_M8N16K8_ACC_BODY
            // clang-format on
            : [A] "+&r"(a), [W] "+&r"(w)
            : [KC] "r"(kc), [ARS] "r"(a_row_stride), [ATS] "r"(a_tile_stride), [ACC] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "s1", "s2", "s3", "s4", IME1_CLOBBER_VREGS);
    } else {
        __asm__ volatile(
            // clang-format off
            "vsetvli              t0, zero, e32, m8, tu, mu         \n\t"
            "vle32.v              v16, (%[ACC])                     \n\t"
            "addi                 t1, %[ACC], 256                   \n\t"
            "vle32.v              v24, (t1)                         \n\t"
            IME1_DIRECT3X3_I8_M8N16K8_ACC_BODY
            // clang-format on
            : [A] "+&r"(a), [W] "+&r"(w)
            : [KC] "r"(kc), [ARS] "r"(a_row_stride), [ATS] "r"(a_tile_stride), [ACC] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "a1", "a2", "a3", "s1", "s2", "s3", "s4", IME1_CLOBBER_VREGS);
    }
}

// Load split 0, reduce splits 1..split_count-1 directly in v16..v31 (zero
// stack traffic), then unpack v16..v31 into row-major v0:v1..v14:v15 once.
#define IME1_I8_LOAD_REDUCE_AND_UNPACK                               \
    "vsetvli        t0, zero, e32, m8, tu, mu                  \n\t" \
    "vle32.v        v16, (%[acc])                              \n\t" \
    "addi           t1, %[acc], 256                            \n\t" \
    "vle32.v        v24, (t1)                                  \n\t" \
    "addi           s2, %[split_count], -1                     \n\t" \
    "beqz           s2, .Lreduced_i8%=                         \n\t" \
    "mv             s1, %[acc]                                 \n\t" \
    ".Lreduce_i8%=:                                            \n\t" \
    "add            s1, s1, %[split_stride]                    \n\t" \
    "vle32.v        v0, (s1)                                   \n\t" \
    "addi           t1, s1, 256                                \n\t" \
    "vle32.v        v8, (t1)                                   \n\t" \
    "vadd.vv        v16, v16, v0                               \n\t" \
    "vadd.vv        v24, v24, v8                               \n\t" \
    "addi           s2, s2, -1                                 \n\t" \
    "bnez           s2, .Lreduce_i8%=                          \n\t" \
    ".Lreduced_i8%=:                                           \n\t" SLIDE_M8x16

// Apply optional per-column zero-point correction to row-major v0,v2..v14.
#define IME1_I8_ADD_COLSUM                                           \
    "beqz           " _COLSUM                                        \
    ", .Lcolsum_done%=               \n\t"                           \
    "vsetvli        t0, " _NB                                        \
    ", e32, m2, tu, mu               \n\t"                           \
    "vle32.v        v16, (" _COLSUM                                  \
    ")                         \n\t"                                 \
    "vadd.vv        v0, v0, v16                                \n\t" \
    "vadd.vv        v2, v2, v16                                \n\t" \
    "vadd.vv        v4, v4, v16                                \n\t" \
    "vadd.vv        v6, v6, v16                                \n\t" \
    "vadd.vv        v8, v8, v16                                \n\t" \
    "vadd.vv        v10, v10, v16                              \n\t" \
    "vadd.vv        v12, v12, v16                              \n\t" \
    "vadd.vv        v14, v14, v16                              \n\t" \
    ".Lcolsum_done%=:                                          \n\t"

inline void FinalizeI8Requant(const void * acc,
                              int64_t      split_stride,
                              int64_t      split_count,
                              const void * col_sum,
                              const void * bias,
                              const void * row_sum,
                              const void * scale,
                              void *       out,
                              int64_t      out_stride,
                              int64_t      mr,
                              int64_t      nr,
                              int32_t      out_zp,
                              int32_t      min_v,
                              int32_t      max_v) {
    __asm__ volatile(
        // clang-format off
        IME1_I8_LOAD_REDUCE_AND_UNPACK
        IME1_I8_ADD_COLSUM
        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_INT_COLROW
        MMT4D_QUANTIZE_M8N16K8_STORE_INT_S8
        // clang-format on
        :
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr), [mr] "r"(mr),
          [colsum] "r"(col_sum), [row_sum] "r"(row_sum), [scale] "r"(scale), [bias] "r"(bias), [out_zp] "r"(out_zp),
          [fmax] "r"(max_v), [fmin] "r"(min_v), [out_stride1] "r"(out_stride), [out] "r"(out)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          IME1_CLOBBER_VREGS);
}

inline void FinalizeI8BinaryAddRequant(const void * acc,
                                       int64_t      split_stride,
                                       int64_t      split_count,
                                       const void * col_sum,
                                       const void * bias,
                                       const void * row_sum,
                                       const void * scale,
                                       const void * out_rhs,
                                       int64_t      out_rhs_stride,
                                       void *       out,
                                       int64_t      out_stride,
                                       int64_t      mr,
                                       int64_t      nr,
                                       float        min_f,
                                       float        max_f,
                                       float        out_scale,
                                       float        rhs_out_scale,
                                       float        tail_zp) {
    __asm__ volatile(
        // clang-format off
        IME1_I8_LOAD_REDUCE_AND_UNPACK
        IME1_I8_ADD_COLSUM
        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32_ADD
        MMT4D_QUANTIZE_M8N16K8_STORE_INT_S8
        // clang-format on
        :
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr), [mr] "r"(mr),
          [colsum] "r"(col_sum), [row_sum] "r"(row_sum), [scale] "r"(scale), [bias] "r"(bias), [fmin] "f"(min_f),
          [fmax] "f"(max_f), [out_scale] "f"(out_scale), [rhs_out_scale] "f"(rhs_out_scale), [tail_zp] "f"(tail_zp),
          [out_rhs] "m"(out_rhs), [out_rhs_stride] "m"(out_rhs_stride), [out_stride1] "r"(out_stride), [out] "r"(out)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          IME1_CLOBBER_VREGS);
}

inline void FinalizeI8HpRequant(const void * acc,
                                int64_t      split_stride,
                                int64_t      split_count,
                                const void * bias,
                                const void * scale,
                                void *       out,
                                int64_t      out_stride,
                                int64_t      mr,
                                int64_t      nr,
                                _spe_fp16_   min_h,
                                _spe_fp16_   max_h) {
    __asm__ volatile(
        // clang-format off
        IME1_I8_LOAD_REDUCE_AND_UNPACK
        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP
        MMT4D_QUANTIZE_M8N16K8_STORE_HP
        // clang-format on
        :
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr), [mr] "r"(mr),
          [scale] "r"(scale), [bias] "r"(bias), [fmin] "f"(min_h), [fmax] "f"(max_h), [out_stride1] "r"(out_stride),
          [out] "r"(out)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          IME1_CLOBBER_VREGS);
}

inline void FinalizeI8HpBinaryAddRequant(const void * acc,
                                         int64_t      split_stride,
                                         int64_t      split_count,
                                         const void * bias,
                                         const void * scale,
                                         const void * out_rhs,
                                         int64_t      out_rhs_stride,
                                         void *       out,
                                         int64_t      out_stride,
                                         int64_t      mr,
                                         int64_t      nr,
                                         int32_t      rhs_zp,
                                         float        rhs_scale,
                                         int32_t      out_zp,
                                         float        out_scale,
                                         _spe_fp16_   min_h,
                                         _spe_fp16_   max_h) {
    __asm__ volatile(
        // clang-format off
        IME1_I8_LOAD_REDUCE_AND_UNPACK
        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP
        MMT4D_QUANTIZE_M8N16K8_STORE_ADD
        // clang-format on
        :
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr), [mr] "r"(mr),
          [scale] "r"(scale), [bias] "r"(bias), [fmin] "f"(min_h), [fmax] "f"(max_h), [out_rhs] "m"(out_rhs),
          [out_rhs_stride] "m"(out_rhs_stride), [out_stride1] "r"(out_stride), [out] "r"(out),
          [rhs_zp] "f"(static_cast<_spe_fp16_>(rhs_zp)), [rhs_scale] "f"(static_cast<_spe_fp16_>(rhs_scale)),
          [out_zp] "f"(static_cast<_spe_fp16_>(out_zp)), [out_scale] "f"(static_cast<_spe_fp16_>(out_scale))
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          IME1_CLOBBER_VREGS);
}

inline void FinalizeI8DequantF32(const void * acc,
                                 int64_t      split_stride,
                                 int64_t      split_count,
                                 const void * col_sum,
                                 const void * bias,
                                 const void * row_sum,
                                 const void * scale,
                                 void *       out,
                                 int64_t      out_stride,
                                 int64_t      mr,
                                 int64_t      nr,
                                 float        min_f,
                                 float        max_f) {
    __asm__ volatile(
        // clang-format off
        IME1_I8_LOAD_REDUCE_AND_UNPACK
        IME1_I8_ADD_COLSUM
        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32
        MMT4D_QUANTIZE_M8N16K8_STORE_F32
        // clang-format on
        :
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr), [mr] "r"(mr),
          [colsum] "r"(col_sum), [row_sum] "r"(row_sum), [scale] "r"(scale), [bias] "r"(bias), [fmin] "f"(min_f),
          [fmax] "f"(max_f), [out_stride1] "r"(out_stride), [out] "r"(out)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          IME1_CLOBBER_VREGS);
}

inline void FinalizeI8DequantF16(const void * acc,
                                 int64_t      split_stride,
                                 int64_t      split_count,
                                 const void * col_sum,
                                 const void * bias,
                                 const void * row_sum,
                                 const void * scale,
                                 void *       out,
                                 int64_t      out_stride,
                                 int64_t      mr,
                                 int64_t      nr,
                                 float        min_f,
                                 float        max_f) {
    __asm__ volatile(
        // clang-format off
        IME1_I8_LOAD_REDUCE_AND_UNPACK
        IME1_I8_ADD_COLSUM
        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32
        MMT4D_QUANTIZE_M8N16K8_NARROW_F16
        MMT4D_QUANTIZE_M8N16K8_STORE_F16
        // clang-format on
        :
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr), [mr] "r"(mr),
          [colsum] "r"(col_sum), [row_sum] "r"(row_sum), [scale] "r"(scale), [bias] "r"(bias), [fmin] "f"(min_f),
          [fmax] "f"(max_f), [out_stride1] "r"(out_stride), [out] "r"(out)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          IME1_CLOBBER_VREGS);
}

template <typename OutT>
inline void FinalizeI8HpDequant(const void * acc,
                                int64_t      split_stride,
                                int64_t      split_count,
                                const void * bias,
                                const void * scale,
                                void *       out,
                                int64_t      out_stride,
                                int64_t      mr,
                                int64_t      nr,
                                _spe_fp16_   min_h,
                                _spe_fp16_   max_h) {
    // clang-format off
    if constexpr (std::is_same_v<OutT, float>) {
        __asm__ volatile(
            IME1_I8_LOAD_REDUCE_AND_UNPACK
            MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP
            "vsetvli        t0, %[nb], e16, m1, tu, mu             \n\t"
            ".irp reg, v0,v2,v4,v6,v8,v10,v12,v14                  \n\t"
            "vfwcvt.f.f.v   v16, \\reg                             \n\t"
            "vse32.v        v16, (%[out])                          \n\t"
            "addi           %[mr], %[mr], -1                       \n\t"
            "add            %[out], %[out], %[out_stride1]         \n\t"
            "beqz           %[mr], 9f                              \n\t"
            ".endr                                                 \n\t"
            "9:                                                    \n\t"
            : [out] "+&r"(out), [mr] "+&r"(mr)
            : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr),
              [scale] "r"(scale), [bias] "r"(bias), [fmin] "f"(min_h), [fmax] "f"(max_h), [out_stride1] "r"(out_stride)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
              IME1_CLOBBER_VREGS);
    } else {
        __asm__ volatile(
            IME1_I8_LOAD_REDUCE_AND_UNPACK
            MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP
            "vsetvli        t0, %[nb], e16, m1, tu, mu             \n\t"
            MMT4D_QUANTIZE_M8N16K8_STORE_F16
            :
            : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr),
              [mr] "r"(mr), [scale] "r"(scale), [bias] "r"(bias), [fmin] "f"(min_h), [fmax] "f"(max_h),
              [out_stride1] "r"(out_stride), [out] "r"(out)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
              IME1_CLOBBER_VREGS);
    }
    // clang-format on
}

template <bool HP, typename OutT, typename Bound>
inline void FinalizeI8DequantAdd(const void * acc,
                                 int64_t      split_stride,
                                 int64_t      split_count,
                                 const void * col_sum,
                                 const void * bias,
                                 const void * row_sum,
                                 const void * scale,
                                 const void * out_rhs,
                                 int64_t      out_rhs_stride,
                                 void *       out,
                                 int64_t      out_stride,
                                 int64_t      mr,
                                 int64_t      nr,
                                 Bound        min_v,
                                 Bound        max_v) {
    // clang-format off
#define IME1_I8_DQ_ADD(POST, CONVERT, REG, VLOAD, VSTORE)                                                           \
    __asm__ volatile(                                                                                               \
        IME1_I8_LOAD_REDUCE_AND_UNPACK                                                                              \
        POST                                                                                                        \
        ".irp row, v0,v2,v4,v6,v8,v10,v12,v14                      \n\t"                                            \
        CONVERT                                                                                                     \
        VLOAD "         v18, (%[res])                              \n\t"                                            \
        "vfadd.vv       v18, " REG ", v18                          \n\t"                                            \
        VSTORE "        v18, (%[out])                             \n\t"                                            \
        "addi           %[mr], %[mr], -1                           \n\t"                                            \
        "beqz           %[mr], 9f                                  \n\t"                                            \
        "add            %[res], %[res], %[rs]                      \n\t"                                            \
        "add            %[out], %[out], %[os]                      \n\t"                                            \
        ".endr                                                     \n\t"                                            \
        "9:                                                        \n\t"                                            \
        : [res] "+&r"(out_rhs), [out] "+&r"(out), [mr] "+&r"(mr)                                                    \
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr),           \
          [colsum] "r"(col_sum), [row_sum] "r"(row_sum), [scale] "r"(scale), [bias] "r"(bias), [fmin] "f"(min_v),   \
          [fmax] "f"(max_v), [rs] "r"(out_rhs_stride), [os] "r"(out_stride)                                         \
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",             \
          IME1_CLOBBER_VREGS)
    if constexpr (HP && std::is_same_v<OutT, float>) {
        IME1_I8_DQ_ADD(MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP,
                       "vsetvli t0, %[nb], e16, m1, ta, ma\n\t"
                       "vfwcvt.f.f.v v16, \\row\n\t"
                       "vsetvli t0, %[nb], e32, m2, ta, ma\n\t",
                       "v16", "vle32.v", "vse32.v");
    } else if constexpr (HP) {
        IME1_I8_DQ_ADD(MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_HP_CLIP "vsetvli t0, %[nb], e16, m1, ta, ma\n\t", "", "\\row",
                       "vle16.v", "vse16.v");
    } else if constexpr (std::is_same_v<OutT, float>) {
        IME1_I8_DQ_ADD(IME1_I8_ADD_COLSUM MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32, "", "\\row", "vle32.v", "vse32.v");
    } else {
        IME1_I8_DQ_ADD(IME1_I8_ADD_COLSUM MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_F32 MMT4D_QUANTIZE_M8N16K8_NARROW_F16, "",
                       "\\row", "vle16.v", "vse16.v");
    }
#undef IME1_I8_DQ_ADD
    // clang-format on
}

inline void FinalizeI8ToI32(const void * acc,
                            int64_t      split_stride,
                            int64_t      split_count,
                            const void * col_sum,
                            const void * row_sum,
                            void *       out,
                            int64_t      out_stride,
                            int64_t      mr,
                            int64_t      nr) {
    __asm__ volatile(
        // clang-format off
        IME1_I8_LOAD_REDUCE_AND_UNPACK
        IME1_I8_ADD_COLSUM
        MMT4D_QUANTIZE_M8N16K8_POSTPROCESS_ROWSUM
        MMT4D_QUANTIZE_M8N16K8_STORE_E32
        // clang-format on
        :
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [nb] "r"(nr), [mr] "r"(mr),
          [colsum] "r"(col_sum), [row_sum] "r"(row_sum), [out_stride1] "r"(out_stride), [out] "r"(out)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          IME1_CLOBBER_VREGS);
}

#define IME1_DIRECT1XN_ACC_BODY(FEAT_SETUP, PRELOAD, M1, M2, E2, T1)        \
    "vsetvli              t0, zero, e8, m1, tu, mu         \n\t"            \
    "addi                 s1, %[W], 0                      \n\t"            \
    "addi                 s2, %[W], 4*8                    \n\t"            \
    "addi                 s3, %[W], 4*8*2                  \n\t"            \
    "addi                 s4, %[W], 4*8*3                  \n\t" FEAT_SETUP \
    "srli                 t2, %[KC], 1                     \n\t"            \
    "blez                 t2, .Lkc1_tail%=                 \n\t" PRELOAD    \
    "addi                 t2, t2, -1                       \n\t"            \
    "blez                 t2, .Lkc2_tail%=                 \n\t"            \
    ".Lkc2_main%=:                                         \n\t" M1 M2      \
    "addi                 t2, t2, -1                       \n\t"            \
    "bgtz                 t2, .Lkc2_main%=                 \n\t"            \
    ".Lkc2_tail%=:                                         \n\t" M1 E2      \
    ".Lkc1_tail%=:                                         \n\t"            \
    "andi                 t2, %[KC], 1                     \n\t"            \
    "blez                 t2, .Lstore%=                    \n\t" PRELOAD T1 \
    ".Lstore%=:                                            \n\t"            \
    "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"            \
    "vse32.v              v16, (%[ACC])                    \n\t"            \
    "addi                 t1, %[ACC], 256                  \n\t"            \
    "vse32.v              v24, (t1)                        \n\t"

#define IME1_DIRECT1XN_FEAT_3_5                              \
    "addi                 a1, %[A], 0                  \n\t" \
    "addi                 a2, %[A], 4*8                \n\t" \
    "add                  a3, %[A], %[ATS]             \n\t"

#define IME1_DIRECT1XN_FEAT_7                                \
    "addi                 a1, %[A], 0                  \n\t" \
    "add                  a2, %[A], %[ATS]             \n\t"

#define IME1_DIRECT1XN_FEAT_11                               \
    "addi                 a1, %[A], 0                  \n\t" \
    "add                  a2, %[A], %[ATS]             \n\t" \
    "add                  a3, a2, %[ATS]               \n\t"

#define DEFINE_IME1_DIRECT1XN_MICRO(KW, FEAT_SETUP, PRELOAD, M1, M2, E2, T1)                                        \
    inline void DirectConv1x##KW##I8KChunkAccMicro(size_t kc, const void * a, const void * w, size_t a_tile_stride, \
                                                   void * acc, bool init_zero) {                                    \
        if (init_zero) {                                                                                            \
            __asm__ volatile(                                                                                       \
                "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"                                        \
                "vxor.vv              v16, v16, v16                    \n\t"                                        \
                "vxor.vv              v24, v24, v24                    \n\t" IME1_DIRECT1XN_ACC_BODY(               \
                    FEAT_SETUP, PRELOAD, M1, M2, E2, T1)                                                            \
                :                                                                                                   \
                : [A] "r"(a), [W] "r"(w), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ACC] "r"(acc)                    \
                : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", IME1_CLOBBER_VREGS);  \
        } else {                                                                                                    \
            __asm__ volatile(                                                                                       \
                "vsetvli              t0, zero, e32, m8, tu, mu        \n\t"                                        \
                "vle32.v              v16, (%[ACC])                    \n\t"                                        \
                "addi                 t1, %[ACC], 256                  \n\t"                                        \
                "vle32.v              v24, (t1)                        \n\t" IME1_DIRECT1XN_ACC_BODY(               \
                    FEAT_SETUP, PRELOAD, M1, M2, E2, T1)                                                            \
                :                                                                                                   \
                : [A] "r"(a), [W] "r"(w), [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ACC] "r"(acc)                    \
                : "memory", "cc", "t0", "t1", "t2", "a1", "a2", "a3", "s1", "s2", "s3", "s4", IME1_CLOBBER_VREGS);  \
        }                                                                                                           \
    }

DEFINE_IME1_DIRECT1XN_MICRO(3,
                            IME1_DIRECT1XN_FEAT_3_5,
                            CONV1x3_8x16c8_PRELOAD,
                            CONV1x3_8x16c8s3_M1,
                            CONV1x3_8x16c8s3_M2,
                            CONV1x3_8x16c8s3_E2,
                            CONV1x3_8x16c8s3_T1)
DEFINE_IME1_DIRECT1XN_MICRO(5,
                            IME1_DIRECT1XN_FEAT_3_5,
                            CONV1x5_8x16c8_PRELOAD,
                            CONV1x5_8x16c8s3_M1,
                            CONV1x5_8x16c8s3_M2,
                            CONV1x5_8x16c8s3_E2,
                            CONV1x5_8x16c8s3_T1)
DEFINE_IME1_DIRECT1XN_MICRO(7,
                            IME1_DIRECT1XN_FEAT_7,
                            CONV1x7_8x16c8_PRELOAD,
                            CONV1x7_8x16c8s3_M1,
                            CONV1x7_8x16c8s3_M2,
                            CONV1x7_8x16c8s3_E2,
                            CONV1x7_8x16c8s3_T1)
DEFINE_IME1_DIRECT1XN_MICRO(11,
                            IME1_DIRECT1XN_FEAT_11,
                            CONV1x11_8x16c8_PRELOAD,
                            CONV1x11_8x16c8s3_M1,
                            CONV1x11_8x16c8s3_M2,
                            CONV1x11_8x16c8s3_E2,
                            CONV1x11_8x16c8s3_T1)

#undef DEFINE_IME1_DIRECT1XN_MICRO
#undef IME1_DIRECT1XN_FEAT_11
#undef IME1_DIRECT1XN_FEAT_7
#undef IME1_DIRECT1XN_FEAT_3_5
#undef IME1_DIRECT1XN_ACC_BODY
#undef IME1_I8_ADD_COLSUM
#undef IME1_I8_LOAD_REDUCE_AND_UNPACK
#undef IME1_DIRECT3X3_I8_M8N16K8_ACC_BODY
#undef IME1_MMT4D_I8_M8N16K8_ACC_BODY
#undef IME1_CLOBBER_VREGS

}  // namespace

template <>
void spe_mmt4d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                          ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                          PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>>>(
    ConstPackedPtr<int8_t, Tile2D<8, 8>>                   lhs,
    std::array<int64_t, 2>                                 lhs_stride,
    ConstPackedPtr<int8_t, Tile2D<16, 8>>                  rhs,
    std::array<int64_t, 2>                                 rhs_stride,
    PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>> acc,
    std::array<int64_t, 2>                                 acc_tile_stride,
    int64_t                                                m,
    int64_t                                                n,
    int64_t                                                kc,
    bool                                                   init_zero) {
    if (m <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    constexpr int64_t mb      = 8;
    constexpr int64_t nb      = 16;
    const auto *      lhs_ptr = reinterpret_cast<const uint8_t *>(lhs.data());
    const auto *      rhs_ptr = reinterpret_cast<const uint8_t *>(rhs.data());
    auto *            acc_ptr = reinterpret_cast<uint8_t *>(acc.data());

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, ++mc) {
        const auto * lhs_mc = lhs_ptr + mc * lhs_stride[0];
        auto *       acc_mc = acc_ptr + mc * acc_tile_stride[0];
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc) {
            Mmt4dI8KChunkAccMicro(kc, lhs_mc, rhs_ptr + nc * rhs_stride[0], acc_mc + nc * acc_tile_stride[1],
                                  init_zero);
        }
    }
}

template <>
void spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                  ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                  PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>>,
                                  3,
                                  3,
                                  1,
                                  1>(ConstPackedPtr<int8_t, Tile2D<8, 8>>                   feature,
                                     std::array<int64_t, 3>                                 feature_stride,
                                     ConstPackedPtr<int8_t, Tile2D<16, 8>>                  weight,
                                     std::array<int64_t, 4>                                 weight_stride,
                                     PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>> acc,
                                     std::array<int64_t, 3>                                 acc_tile_stride,
                                     int64_t                                                h,
                                     int64_t                                                w,
                                     int64_t                                                n,
                                     int64_t                                                kc,
                                     bool                                                   init_zero) {
    if (h <= 0 || w <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    constexpr int64_t mr          = 8;
    constexpr int64_t nr          = 16;
    const auto *      feature_ptr = reinterpret_cast<const uint8_t *>(feature.data());
    const auto *      weight_ptr  = reinterpret_cast<const uint8_t *>(weight.data());
    auto *            acc_ptr     = reinterpret_cast<uint8_t *>(acc.data());
    const size_t      ars         = static_cast<size_t>(feature_stride[0]);
    const size_t      ats         = static_cast<size_t>(feature_stride[1]);
    const int64_t     w_stride    = weight_stride[0];

    for (int64_t hi = 0; hi < h; ++hi) {
        const auto * feat_h = feature_ptr + hi * feature_stride[0];
        auto *       acc_h  = acc_ptr + hi * acc_tile_stride[0];
        for (int64_t mi = 0, mc = 0; mi < w; mi += mr, ++mc) {
            const auto * a_ptr  = feat_h + mc * feature_stride[1];
            auto *       acc_mc = acc_h + mc * acc_tile_stride[1];
            for (int64_t ni = 0, nc = 0; ni < n; ni += nr, ++nc) {
                DirectConv2dI8KChunkAccMicro(static_cast<size_t>(kc), a_ptr, weight_ptr + nc * w_stride, ars, ats,
                                             acc_mc + nc * acc_tile_stride[2], init_zero);
            }
        }
    }
}

#define DEFINE_IME1_DIRECT_CONV_1XN_KCHUNK_ACC(KW)                                                                     \
    template <>                                                                                                        \
    void spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,     \
                                      PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>>, 1, KW, 1, 1>(            \
        ConstPackedPtr<int8_t, Tile2D<8, 8>> feature, std::array<int64_t, 3> feature_stride,                           \
        ConstPackedPtr<int8_t, Tile2D<16, 8>> weight, std::array<int64_t, 4> weight_stride,                            \
        PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>> acc, std::array<int64_t, 3> acc_tile_stride, int64_t h, \
        int64_t w, int64_t n, int64_t kc, bool init_zero) {                                                            \
        if (h <= 0 || w <= 0 || n <= 0 || kc <= 0) {                                                                   \
            return;                                                                                                    \
        }                                                                                                              \
        constexpr int64_t mr          = 8;                                                                             \
        constexpr int64_t nr          = 16;                                                                            \
        const auto *      feature_ptr = reinterpret_cast<const uint8_t *>(feature.data());                             \
        const auto *      weight_ptr  = reinterpret_cast<const uint8_t *>(weight.data());                              \
        auto *            acc_ptr     = reinterpret_cast<uint8_t *>(acc.data());                                       \
        const size_t      ats         = static_cast<size_t>(feature_stride[1]);                                        \
        const int64_t     w_stride    = weight_stride[0];                                                              \
        for (int64_t hi = 0; hi < h; ++hi) {                                                                           \
            const auto * feat_h = feature_ptr + hi * feature_stride[0];                                                \
            auto *       acc_h  = acc_ptr + hi * acc_tile_stride[0];                                                   \
            for (int64_t mi = 0, mc = 0; mi < w; mi += mr, ++mc) {                                                     \
                const auto * a_ptr  = feat_h + mc * feature_stride[1];                                                 \
                auto *       acc_mc = acc_h + mc * acc_tile_stride[1];                                                 \
                for (int64_t ni = 0, nc = 0; ni < n; ni += nr, ++nc) {                                                 \
                    DirectConv1x##KW##I8KChunkAccMicro(static_cast<size_t>(kc), a_ptr, weight_ptr + nc * w_stride,     \
                                                       ats, acc_mc + nc * acc_tile_stride[2], init_zero);              \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
    }

DEFINE_IME1_DIRECT_CONV_1XN_KCHUNK_ACC(3)
DEFINE_IME1_DIRECT_CONV_1XN_KCHUNK_ACC(5)
DEFINE_IME1_DIRECT_CONV_1XN_KCHUNK_ACC(7)
DEFINE_IME1_DIRECT_CONV_1XN_KCHUNK_ACC(11)
#undef DEFINE_IME1_DIRECT_CONV_1XN_KCHUNK_ACC

template <typename acc_type, typename out_type, size_t epilogue_type>
void spe_dense_epilogue_finalize(acc_type                               acc_base,
                                 std::array<int64_t, 2>                 acc_tile_stride,
                                 int64_t                                split_stride,
                                 int64_t                                split_count,
                                 spekernel::spe_mmt4d_input_t<out_type> out_rhs,
                                 std::array<int64_t, 2>                 out_rhs_stride,
                                 out_type                               out,
                                 std::array<int64_t, 2>                 out_stride,
                                 int64_t                                m,
                                 int64_t                                n,
                                 int64_t                                m_start,
                                 int64_t                                n_start,
                                 const void *                           epilogue) {
    using OutT              = typename out_type::raw_elem_t;
    constexpr bool is_hp_rq = epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT;
    constexpr bool is_hp_dq = epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT;
    constexpr bool is_rq    = epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
    constexpr bool is_dq    = epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    constexpr bool allow_rhs =
        (std::is_same_v<OutT, int8_t> && (is_rq || is_hp_rq)) ||
        ((std::is_same_v<OutT, float> || std::is_same_v<OutT, _spe_fp16_>) && (is_dq || is_hp_dq));
    static_assert(std::is_same_v<acc_type, ConstPackedPtr<int32_t, Ime1AccTile>>,
                  "IME1 I8 finalize expects ConstPackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>>");
    static_assert(spekernel::is_dense_tile<out_type>, "IME1 I8 finalize expects dense Tile2D<1, 1> output");
    if (m <= 0 || n <= 0 || split_count <= 0) {
        return;
    }
    if constexpr (!allow_rhs) {
        (void) out_rhs;
        (void) out_rhs_stride;
    }

    constexpr int64_t mb_i = 8;
    constexpr int64_t nb_i = 16;
    const auto *      ep   = static_cast<const spe_epilogue_params_t<float> *>(epilogue);
    const int64_t     nci  = n_start / nb_i;
    const int64_t     mci  = m_start / mb_i;

    const int64_t bias_stride = (ep && ep->parameters.AddBias.bias) ? ep->parameters.AddBias.bias_stride_0 : 0;
    const auto *  bias_base   = (ep && ep->parameters.AddBias.bias) ?
                                    reinterpret_cast<const uint8_t *>(ep->parameters.AddBias.bias) + nci * bias_stride :
                                    nullptr;
    const int64_t scale_stride =
        (ep && ep->parameters.ReQuantAndDeQuant.scale) ? ep->parameters.ReQuantAndDeQuant.scale_stride_0 : 0;
    const auto * scale_base =
        (ep && ep->parameters.ReQuantAndDeQuant.scale) ?
            reinterpret_cast<const uint8_t *>(ep->parameters.ReQuantAndDeQuant.scale) + nci * scale_stride :
            nullptr;
    const int64_t cols_stride = (ep && ep->parameters.MMT4D.cols_sum) ? ep->parameters.MMT4D.cols_sum_stride_0 : 0;
    const auto *  cols_base   = (ep && ep->parameters.MMT4D.cols_sum) ?
                                    reinterpret_cast<const uint8_t *>(ep->parameters.MMT4D.cols_sum) + nci * cols_stride :
                                    nullptr;
    const int64_t rows_stride = (ep && ep->parameters.MMT4D.rows_sum) ? ep->parameters.MMT4D.rows_sum_stride_0 : 0;
    const auto *  rows_base   = (ep && ep->parameters.MMT4D.rows_sum) ?
                                    reinterpret_cast<const uint8_t *>(ep->parameters.MMT4D.rows_sum) + mci * rows_stride :
                                    nullptr;

    const int32_t out_zp   = ep ? ep->parameters.ReQuantAndDeQuant.zero_point : 0;
    const int32_t min_v    = ep ? ep->parameters.MinMaxClip.min_value : -128;
    const int32_t max_v    = ep ? ep->parameters.MinMaxClip.max_value : 127;
    const float   min_f    = ep ? ep->parameters.MinMaxClip.f_min_value : -std::numeric_limits<float>::infinity();
    const float   max_f    = ep ? ep->parameters.MinMaxClip.f_max_value : std::numeric_limits<float>::infinity();
    const auto    min_h    = static_cast<_spe_fp16_>(min_f);
    const auto    max_h    = static_cast<_spe_fp16_>(max_f);
    const auto *  acc_root = reinterpret_cast<const uint8_t *>(acc_base.data());
    auto *        out_root = reinterpret_cast<uint8_t *>(out.data());
    const auto * rhs_root = (allow_rhs && out_rhs.data()) ? reinterpret_cast<const uint8_t *>(out_rhs.data()) : nullptr;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
        const auto *  acc_mc  = acc_root + mc * acc_tile_stride[0];
        auto *        out_mc  = out_root + mc * out_stride[0];
        const auto *  rhs_mc  = rhs_root ? (rhs_root + mc * out_rhs_stride[0]) : nullptr;
        const void *  row_ptr = rows_base ? (rows_base + mc * rows_stride) : nullptr;
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const int64_t valid_n   = std::min<int64_t>(n - ni, nb_i);
            const auto *  acc_tile  = acc_mc + nc * acc_tile_stride[1];
            const void *  col_ptr   = cols_base ? (cols_base + nc * cols_stride) : nullptr;
            const void *  bias_ptr  = bias_base ? (bias_base + nc * bias_stride) : nullptr;
            const void *  scale_ptr = scale_base ? (scale_base + nc * scale_stride) : nullptr;
            void *        out_ptr   = out_mc + ni * static_cast<int64_t>(sizeof(OutT));
            const void *  rhs_ptr   = rhs_mc ? (rhs_mc + ni * static_cast<int64_t>(sizeof(OutT))) : nullptr;

            if constexpr (std::is_same_v<OutT, int8_t> && is_rq) {
                if (rhs_ptr) {
                    const auto & add           = ep->parameters.InplaceAddOrMul;
                    const float  rhs_out_scale = add.rhs_scale * add.out_scale;
                    const float  tail_zp       = add.out_zero_point - add.rhs_zero_point * rhs_out_scale;
                    FinalizeI8BinaryAddRequant(acc_tile, split_stride, split_count, col_ptr, bias_ptr, row_ptr,
                                               scale_ptr, rhs_ptr, out_rhs_stride[1], out_ptr, out_stride[1], valid_m,
                                               valid_n, min_f, max_f, add.out_scale, rhs_out_scale, tail_zp);
                } else {
                    FinalizeI8Requant(acc_tile, split_stride, split_count, col_ptr, bias_ptr, row_ptr, scale_ptr,
                                      out_ptr, out_stride[1], valid_m, valid_n, out_zp, min_v, max_v);
                }
            } else if constexpr (std::is_same_v<OutT, int8_t> && is_hp_rq) {
                if (rhs_ptr) {
                    const auto & add = ep->parameters.InplaceAddOrMul;
                    FinalizeI8HpBinaryAddRequant(acc_tile, split_stride, split_count, bias_ptr, scale_ptr, rhs_ptr,
                                                 out_rhs_stride[1], out_ptr, out_stride[1], valid_m, valid_n,
                                                 add.rhs_zero_point, add.rhs_scale, add.out_zero_point, add.out_scale,
                                                 min_h, max_h);
                } else {
                    FinalizeI8HpRequant(acc_tile, split_stride, split_count, bias_ptr, scale_ptr, out_ptr,
                                        out_stride[1], valid_m, valid_n, static_cast<_spe_fp16_>(min_v),
                                        static_cast<_spe_fp16_>(max_v));
                }
            } else if constexpr (std::is_same_v<OutT, float> && is_dq) {
                if (rhs_ptr) {
                    FinalizeI8DequantAdd<false, float>(acc_tile, split_stride, split_count, col_ptr, bias_ptr, row_ptr,
                                                       scale_ptr, rhs_ptr, out_rhs_stride[1], out_ptr, out_stride[1],
                                                       valid_m, valid_n, min_f, max_f);
                } else {
                    FinalizeI8DequantF32(acc_tile, split_stride, split_count, col_ptr, bias_ptr, row_ptr, scale_ptr,
                                         out_ptr, out_stride[1], valid_m, valid_n, min_f, max_f);
                }
            } else if constexpr (std::is_same_v<OutT, _spe_fp16_> && is_dq) {
                if (rhs_ptr) {
                    FinalizeI8DequantAdd<false, _spe_fp16_>(acc_tile, split_stride, split_count, col_ptr, bias_ptr,
                                                            row_ptr, scale_ptr, rhs_ptr, out_rhs_stride[1], out_ptr,
                                                            out_stride[1], valid_m, valid_n, min_f, max_f);
                } else {
                    FinalizeI8DequantF16(acc_tile, split_stride, split_count, col_ptr, bias_ptr, row_ptr, scale_ptr,
                                         out_ptr, out_stride[1], valid_m, valid_n, min_f, max_f);
                }
            } else if constexpr (std::is_same_v<OutT, float> && is_hp_dq) {
                if (rhs_ptr) {
                    FinalizeI8DequantAdd<true, float>(acc_tile, split_stride, split_count, nullptr, bias_ptr, nullptr,
                                                      scale_ptr, rhs_ptr, out_rhs_stride[1], out_ptr, out_stride[1],
                                                      valid_m, valid_n, min_h, max_h);
                } else {
                    FinalizeI8HpDequant<float>(acc_tile, split_stride, split_count, bias_ptr, scale_ptr, out_ptr,
                                               out_stride[1], valid_m, valid_n, min_h, max_h);
                }
            } else if constexpr (std::is_same_v<OutT, _spe_fp16_> && is_hp_dq) {
                if (rhs_ptr) {
                    FinalizeI8DequantAdd<true, _spe_fp16_>(acc_tile, split_stride, split_count, nullptr, bias_ptr,
                                                           nullptr, scale_ptr, rhs_ptr, out_rhs_stride[1], out_ptr,
                                                           out_stride[1], valid_m, valid_n, min_h, max_h);
                } else {
                    FinalizeI8HpDequant<_spe_fp16_>(acc_tile, split_stride, split_count, bias_ptr, scale_ptr, out_ptr,
                                                    out_stride[1], valid_m, valid_n, min_h, max_h);
                }
            } else {
                static_assert(std::is_same_v<OutT, int32_t> && epilogue_type == EPILOGUE_TYPE_NONE,
                              "Unsupported IME1 I8 finalize epilogue");
                FinalizeI8ToI32(acc_tile, split_stride, split_count, col_ptr, row_ptr, out_ptr, out_stride[1], valid_m,
                                valid_n);
            }
        }
    }
}

#define INSTANTIATE_IME1_I8_FINALIZE(OUT_T, EP)                                                                \
    template void spe_dense_epilogue_finalize<ConstPackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>>,     \
                                              PackedPtr<OUT_T, Tile2D<1, 1>>, EP>(                             \
        ConstPackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>>, std::array<int64_t, 2>, int64_t, int64_t, \
        ConstPackedPtr<OUT_T, Tile2D<1, 1>>, std::array<int64_t, 2>, PackedPtr<OUT_T, Tile2D<1, 1>>,           \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, const void *);

INSTANTIATE_IME1_I8_FINALIZE(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
INSTANTIATE_IME1_I8_FINALIZE(int8_t, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT)
INSTANTIATE_IME1_I8_FINALIZE(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
INSTANTIATE_IME1_I8_FINALIZE(float, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT)
INSTANTIATE_IME1_I8_FINALIZE(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
INSTANTIATE_IME1_I8_FINALIZE(_spe_fp16_, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT)
INSTANTIATE_IME1_I8_FINALIZE(int32_t, EPILOGUE_TYPE_NONE)
#undef INSTANTIATE_IME1_I8_FINALIZE

}  // namespace mlir::speir::spekernel_ext::ime1

#endif  // defined(__riscv)
