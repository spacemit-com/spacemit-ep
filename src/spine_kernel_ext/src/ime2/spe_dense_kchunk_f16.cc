// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// IME2 FP16 K-chunked accumulation (MMT4D m16n32k8 and DirectConv2D 3x3 s1
// m16n32k8) and zero-stack in-register FP32->FP16 epilogue finalization
// (PackedPtr ABI). Both MMT4D and DirectConv2D use the standard folded
// TileLayout<R<2>, C<4>, R<8>, C<8>> accumulator view (2048 B per 16x32
// micro-tile matching v16..v31) and reuse the upstream IME2 macros directly.

#include "spe_kernel_ext.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include "ime2/micro-kernel/spe_direct_conv2d_f16f16_asm.h"
#include "ime2/micro-kernel/spe_mmt4d_asm.h"
#include "spe_kernel_def.h"

#if defined(__riscv)

namespace mlir::speir::spekernel_ext::ime2 {
namespace {

using mlir::speir::spekernel::spe_epilogue_params_t;

#define IME2_CLOBBER_VREGS                                                                                       \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", \
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

inline void Mmt4dF16KChunkAccMicro(size_t kc, const void * a, const void * b, void * acc, bool init_zero) {
    if (init_zero) {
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
    } else {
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
}

inline void DirectConv2dF16KChunkAccMicroFull(size_t       kc,
                                              const void * a,
                                              const void * w,
                                              size_t       a_row_stride,
                                              size_t       a_tile_stride,
                                              void *       acc,
                                              bool         init_zero) {
    if (init_zero) {
        __asm__ volatile(
            // clang-format off
            "li                 t3, 3                           \n\t"
            "li                 t4, 7*32*8*2                    \n\t"
            "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
            "vxor.vv            v16, v16, v16                   \n\t"
            "vxor.vv            v24, v24, v24                   \n\t"
            "vsetvli            t0, zero, e16, m1, tu, mu       \n\t"
            "START%=:                                           \n\t"
            "addi               s1, %[W], 0                     \n\t"
            "addi               s2, %[W], 8*8*2                 \n\t"
            "addi               s3, %[W], 8*8*4                 \n\t"
            "addi               s4, %[W], 8*8*6                 \n\t"
            "addi               a1, %[A], 0                     \n\t"
            "addi               a2, %[A], 8*8*2                 \n\t"
            "add                a3, %[A], %[ATS]                \n\t"
            "add                %[A], %[A], %[ARS]              \n\t"
            "srli               t2, %[KC], 2                    \n\t"
            "blez               t2, TAIL_KC1%=                  \n\t"
            DIRECT_CONV2D_F16_PRELOAD_8x16c8
            "addi               t2, t2, -1                      \n\t"
            "blez               t2, TAIL_KC4%=                  \n\t"
            "MAINLOOP_KC4%=:                                    \n\t"
            DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2
            DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2
            "addi               t2, t2, -1                      \n\t"
            "bgtz               t2, MAINLOOP_KC4%=              \n\t"
            "TAIL_KC4%=:                                        \n\t"
            DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2
            DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_E2
            "TAIL_KC1%=:                                        \n\t"
            "andi               t2, %[KC], 3                    \n\t"
            "blez               t2, SLIDEDOWN%=                 \n\t"
            "TAILLOOP_KC1%=:                                    \n\t"
            DIRECT_CONV2D_F16_PRELOAD_8x16c8
            DIRECT_CONV2D_F16_8x16c8s3_T1
            "addi               t2, t2, -1                      \n\t"
            "bgtz               t2, TAILLOOP_KC1%=              \n\t"
            "SLIDEDOWN%=:                                       \n\t"
            "addi               %[W], %[W], 3*32*8*2            \n\t"
            "addi               t3, t3, -1                      \n\t"
            "bgtz               t3, START%=                     \n\t"
            "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
            "vse32.v            v16, (%[ACC])                   \n\t"
            "addi               t1, %[ACC], 1024                \n\t"
            "vse32.v            v24, (t1)                       \n\t"
            // clang-format on
            : [A] "+&r"(a), [W] "+&r"(w)
            : [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride), [ACC] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "a1", "a2", "a3", "s1", "s2", "s3", "s4",
              IME2_CLOBBER_VREGS);
    } else {
        __asm__ volatile(
            // clang-format off
            "li                 t3, 3                           \n\t"
            "li                 t4, 7*32*8*2                    \n\t"
            "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
            "vle32.v            v16, (%[ACC])                   \n\t"
            "addi               t1, %[ACC], 1024                \n\t"
            "vle32.v            v24, (t1)                       \n\t"
            "vsetvli            t0, zero, e16, m1, tu, mu       \n\t"
            "START%=:                                           \n\t"
            "addi               s1, %[W], 0                     \n\t"
            "addi               s2, %[W], 8*8*2                 \n\t"
            "addi               s3, %[W], 8*8*4                 \n\t"
            "addi               s4, %[W], 8*8*6                 \n\t"
            "addi               a1, %[A], 0                     \n\t"
            "addi               a2, %[A], 8*8*2                 \n\t"
            "add                a3, %[A], %[ATS]                \n\t"
            "add                %[A], %[A], %[ARS]              \n\t"
            "srli               t2, %[KC], 2                    \n\t"
            "blez               t2, TAIL_KC1%=                  \n\t"
            DIRECT_CONV2D_F16_PRELOAD_8x16c8
            "addi               t2, t2, -1                      \n\t"
            "blez               t2, TAIL_KC4%=                  \n\t"
            "MAINLOOP_KC4%=:                                    \n\t"
            DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2
            DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2
            "addi               t2, t2, -1                      \n\t"
            "bgtz               t2, MAINLOOP_KC4%=              \n\t"
            "TAIL_KC4%=:                                        \n\t"
            DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_M2
            DIRECT_CONV2D_F16_8x16c8s3_M1
            DIRECT_CONV2D_F16_8x16c8s3_E2
            "TAIL_KC1%=:                                        \n\t"
            "andi               t2, %[KC], 3                    \n\t"
            "blez               t2, SLIDEDOWN%=                 \n\t"
            "TAILLOOP_KC1%=:                                    \n\t"
            DIRECT_CONV2D_F16_PRELOAD_8x16c8
            DIRECT_CONV2D_F16_8x16c8s3_T1
            "addi               t2, t2, -1                      \n\t"
            "bgtz               t2, TAILLOOP_KC1%=              \n\t"
            "SLIDEDOWN%=:                                       \n\t"
            "addi               %[W], %[W], 3*32*8*2            \n\t"
            "addi               t3, t3, -1                      \n\t"
            "bgtz               t3, START%=                     \n\t"
            "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
            "vse32.v            v16, (%[ACC])                   \n\t"
            "addi               t1, %[ACC], 1024                \n\t"
            "vse32.v            v24, (t1)                       \n\t"
            // clang-format on
            : [A] "+&r"(a), [W] "+&r"(w)
            : [KC] "r"(kc), [ATS] "r"(a_tile_stride), [ARS] "r"(a_row_stride), [ACC] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "a1", "a2", "a3", "s1", "s2", "s3", "s4",
              IME2_CLOBBER_VREGS);
    }
}

inline void DirectConv2dF16KChunkAccMicroTail(size_t       kc,
                                              const void * a,
                                              const void * w,
                                              size_t       a_row_stride,
                                              void *       acc,
                                              bool         init_zero) {
    if (init_zero) {
        __asm__ volatile(
            // clang-format off
            "li                 t3, 3                           \n\t"
            "li                 t4, 7*32*8*2                    \n\t"
            "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
            "vxor.vv            v16, v16, v16                   \n\t"
            "vxor.vv            v24, v24, v24                   \n\t"
            "vsetvli            t0, zero, e16, m1, tu, mu       \n\t"
            "START%=:                                           \n\t"
            "vmv.v.i            v3, 0                           \n\t"
            "vmv.v.i            v7, 0                           \n\t"
            "addi               s1, %[W], 0                     \n\t"
            "addi               s2, %[W], 8*8*2                 \n\t"
            "addi               s3, %[W], 8*8*4                 \n\t"
            "addi               s4, %[W], 8*8*6                 \n\t"
            "addi               a1, %[A], 0                     \n\t"
            "addi               a2, %[A], 8*8*2                 \n\t"
            "add                %[A], %[A], %[ARS]              \n\t"
            "srli               t2, %[KC], 2                    \n\t"
            "blez               t2, TAIL_KC1%=                  \n\t"
            DIRECT_CONV2D_F16_PRELOAD_8x16c8_TAIL
            "addi               t2, t2, -1                      \n\t"
            "blez               t2, TAIL_KC4%=                  \n\t"
            "MAINLOOP_KC4%=:                                    \n\t"
            DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
            "addi               t2, t2, -1                      \n\t"
            "bgtz               t2, MAINLOOP_KC4%=              \n\t"
            "TAIL_KC4%=:                                        \n\t"
            DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_E2
            "TAIL_KC1%=:                                        \n\t"
            "andi               t2, %[KC], 3                    \n\t"
            "blez               t2, SLIDEDOWN%=                 \n\t"
            "TAILLOOP_KC1%=:                                    \n\t"
            DIRECT_CONV2D_F16_PRELOAD_8x16c8_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_T1
            "addi               t2, t2, -1                      \n\t"
            "bgtz               t2, TAILLOOP_KC1%=              \n\t"
            "SLIDEDOWN%=:                                       \n\t"
            "addi               %[W], %[W], 3*32*8*2            \n\t"
            "addi               t3, t3, -1                      \n\t"
            "bgtz               t3, START%=                     \n\t"
            "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
            "vse32.v            v16, (%[ACC])                   \n\t"
            "addi               t1, %[ACC], 1024                \n\t"
            "vse32.v            v24, (t1)                       \n\t"
            // clang-format on
            : [A] "+&r"(a), [W] "+&r"(w)
            : [KC] "r"(kc), [ARS] "r"(a_row_stride), [ACC] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "a1", "a2", "s1", "s2", "s3", "s4", IME2_CLOBBER_VREGS);
    } else {
        __asm__ volatile(
            // clang-format off
            "li                 t3, 3                           \n\t"
            "li                 t4, 7*32*8*2                    \n\t"
            "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
            "vle32.v            v16, (%[ACC])                   \n\t"
            "addi               t1, %[ACC], 1024                \n\t"
            "vle32.v            v24, (t1)                       \n\t"
            "vsetvli            t0, zero, e16, m1, tu, mu       \n\t"
            "START%=:                                           \n\t"
            "vmv.v.i            v3, 0                           \n\t"
            "vmv.v.i            v7, 0                           \n\t"
            "addi               s1, %[W], 0                     \n\t"
            "addi               s2, %[W], 8*8*2                 \n\t"
            "addi               s3, %[W], 8*8*4                 \n\t"
            "addi               s4, %[W], 8*8*6                 \n\t"
            "addi               a1, %[A], 0                     \n\t"
            "addi               a2, %[A], 8*8*2                 \n\t"
            "add                %[A], %[A], %[ARS]              \n\t"
            "srli               t2, %[KC], 2                    \n\t"
            "blez               t2, TAIL_KC1%=                  \n\t"
            DIRECT_CONV2D_F16_PRELOAD_8x16c8_TAIL
            "addi               t2, t2, -1                      \n\t"
            "blez               t2, TAIL_KC4%=                  \n\t"
            "MAINLOOP_KC4%=:                                    \n\t"
            DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
            "addi               t2, t2, -1                      \n\t"
            "bgtz               t2, MAINLOOP_KC4%=              \n\t"
            "TAIL_KC4%=:                                        \n\t"
            DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M2_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_M1_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_E2
            "TAIL_KC1%=:                                        \n\t"
            "andi               t2, %[KC], 3                    \n\t"
            "blez               t2, SLIDEDOWN%=                 \n\t"
            "TAILLOOP_KC1%=:                                    \n\t"
            DIRECT_CONV2D_F16_PRELOAD_8x16c8_TAIL
            DIRECT_CONV2D_F16_8x16c8s3_T1
            "addi               t2, t2, -1                      \n\t"
            "bgtz               t2, TAILLOOP_KC1%=              \n\t"
            "SLIDEDOWN%=:                                       \n\t"
            "addi               %[W], %[W], 3*32*8*2            \n\t"
            "addi               t3, t3, -1                      \n\t"
            "bgtz               t3, START%=                     \n\t"
            "vsetvli            t0, zero, e32, m8, tu, mu       \n\t"
            "vse32.v            v16, (%[ACC])                   \n\t"
            "addi               t1, %[ACC], 1024                \n\t"
            "vse32.v            v24, (t1)                       \n\t"
            // clang-format on
            : [A] "+&r"(a), [W] "+&r"(w)
            : [KC] "r"(kc), [ARS] "r"(a_row_stride), [ACC] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "a1", "a2", "s1", "s2", "s3", "s4", IME2_CLOBBER_VREGS);
    }
}

// Load split 0 and reduce splits 1..split_count-1 directly in v16..v31
// (zero stack traffic; fused into the same asm block as postprocess + store).
#define IME2_F16_LOAD_AND_REDUCE_ACC                          \
    "vsetvli            t0, zero, e32, m8, tu, mu       \n\t" \
    "vle32.v            v16, (%[acc])                   \n\t" \
    "addi               t1, %[acc], 1024                \n\t" \
    "vle32.v            v24, (t1)                       \n\t" \
    "addi               t2, %[split_count], -1          \n\t" \
    "beqz               t2, .Lreduced_f16%=             \n\t" \
    "mv                 t3, %[acc]                      \n\t" \
    ".Lreduce_f16%=:                                    \n\t" \
    "add                t3, t3, %[split_stride]         \n\t" \
    "vle32.v            v0, (t3)                        \n\t" \
    "addi               t1, t3, 1024                    \n\t" \
    "vle32.v            v8, (t1)                        \n\t" \
    "vfadd.vv           v16, v16, v0                    \n\t" \
    "vfadd.vv           v24, v24, v8                    \n\t" \
    "addi               t2, t2, -1                      \n\t" \
    "bnez               t2, .Lreduce_f16%=              \n\t" \
    ".Lreduced_f16%=:                                   \n\t"

inline void FinalizeF16None(size_t       m,
                            size_t       n,
                            const void * acc,
                            int64_t      split_stride,
                            int64_t      split_count,
                            int8_t *     c,
                            size_t       cs) {
    __asm__ volatile(
        // clang-format off
        IME2_F16_LOAD_AND_REDUCE_ACC
        MMT4D_FP16_M16N32K8_POSTPROCESS_NONE
        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+&r"(c), [m] "+&r"(m)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [n] "r"(n), [cs] "r"(cs)
        : "memory", "cc", "t0", "t1", "t2", "t3", IME2_CLOBBER_VREGS);
}

inline void FinalizeF16AddBias(size_t       m,
                               size_t       n,
                               const void * acc,
                               int64_t      split_stride,
                               int64_t      split_count,
                               const void * bias,
                               int8_t *     c,
                               size_t       cs) {
    __asm__ volatile(
        // clang-format off
        IME2_F16_LOAD_AND_REDUCE_ACC
        "vsetvli            t0, zero, e32, m1               \n\t"
        MMT4D_FP16_UNPACK_M16N32
        "beq                %[bias], zero, 1f               \n\t"
        "vsetvli            t0, %[n], e32, m1               \n\t"
        "vle32.v            v0, (%[bias])                   \n\t"
        MMT4D_FP16_ADD_BIAS_M16N32_IMPL("%[bias]")
        "1:                                                 \n\t"
        "vsetvli            t0, %[n], e16, mf2              \n\t"
        "srli               t2, %[m], 4                     \n\t"
        MMT4D_FP16_CONVERT_M16N32
        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+&r"(c), [m] "+&r"(m)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [bias] "r"(bias),
          [n] "r"(n), [cs] "r"(cs)
        : "memory", "cc", "t0", "t1", "t2", "t3", IME2_CLOBBER_VREGS);
}

inline void FinalizeF16BiasMinMax(size_t       m,
                                  size_t       n,
                                  const void * acc,
                                  int64_t      split_stride,
                                  int64_t      split_count,
                                  const void * bias,
                                  int8_t *     c,
                                  size_t       cs,
                                  _spe_fp16_   min_v,
                                  _spe_fp16_   max_v) {
    __asm__ volatile(
        // clang-format off
        IME2_F16_LOAD_AND_REDUCE_ACC
        MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_MINMAX
        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+&r"(c), [m] "+&r"(m)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [bias] "r"(bias),
          [n] "r"(n), [cs] "r"(cs), [min] "f"(min_v), [max] "f"(max_v)
        : "memory", "cc", "t0", "t1", "t2", "t3", IME2_CLOBBER_VREGS);
}

inline void FinalizeF16HpBiasMinMax(size_t       m,
                                    size_t       n,
                                    const void * acc,
                                    int64_t      split_stride,
                                    int64_t      split_count,
                                    const void * bias,
                                    int8_t *     c,
                                    size_t       cs,
                                    _spe_fp16_   min_v,
                                    _spe_fp16_   max_v) {
    __asm__ volatile(
        // clang-format off
        IME2_F16_LOAD_AND_REDUCE_ACC
        MMT4D_FP16_M16N32K8_POSTPROCESS_HP_BIAS_MINMAX
        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+&r"(c), [m] "+&r"(m)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [bias] "r"(bias),
          [n] "r"(n), [cs] "r"(cs), [min] "f"(min_v), [max] "f"(max_v)
        : "memory", "cc", "t0", "t1", "t2", "t3", IME2_CLOBBER_VREGS);
}

inline void FinalizeF16BiasMinMaxAdd(size_t       m,
                                     size_t       n,
                                     const void * acc,
                                     int64_t      split_stride,
                                     int64_t      split_count,
                                     const void * bias,
                                     const void * out_rhs,
                                     size_t       out_rhs_stride,
                                     int8_t *     c,
                                     size_t       cs,
                                     _spe_fp16_   min_v,
                                     _spe_fp16_   max_v) {
    __asm__ volatile(
        // clang-format off
        IME2_F16_LOAD_AND_REDUCE_ACC
        MMT4D_FP16_M16N32K8_POSTPROCESS_BIAS_MINMAX
        MMT4D_FP16_RESIDUAL_ADD_M16N32_IMPL("%[out_rhs]", "%[out_rhs_s]", _M, _TMP_KC, _A0)
        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+&r"(c), [m] "+&r"(m)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [bias] "r"(bias),
          [out_rhs] "r"(out_rhs), [out_rhs_s] "r"(out_rhs_stride), [n] "r"(n), [cs] "r"(cs), [min] "f"(min_v),
          [max] "f"(max_v)
        : "memory", "cc", "t0", "t1", "t2", "t3", "a1", IME2_CLOBBER_VREGS);
}

inline void FinalizeF16HpBiasMinMaxAdd(size_t       m,
                                       size_t       n,
                                       const void * acc,
                                       int64_t      split_stride,
                                       int64_t      split_count,
                                       const void * bias,
                                       const void * out_rhs,
                                       size_t       out_rhs_stride,
                                       int8_t *     c,
                                       size_t       cs,
                                       _spe_fp16_   min_v,
                                       _spe_fp16_   max_v) {
    __asm__ volatile(
        // clang-format off
        IME2_F16_LOAD_AND_REDUCE_ACC
        MMT4D_FP16_M16N32K8_POSTPROCESS_HP_BIAS_MINMAX
        MMT4D_FP16_RESIDUAL_ADD_M16N32_IMPL("%[out_rhs]", "%[out_rhs_s]", _M, _TMP_KC, _A0)
        MMT4D_FP16_M16N32K8_STORE
        // clang-format on
        : [c] "+&r"(c), [m] "+&r"(m)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [bias] "r"(bias),
          [out_rhs] "r"(out_rhs), [out_rhs_s] "r"(out_rhs_stride), [n] "r"(n), [cs] "r"(cs), [min] "f"(min_v),
          [max] "f"(max_v)
        : "memory", "cc", "t0", "t1", "t2", "t3", "a1", IME2_CLOBBER_VREGS);
}

#undef IME2_F16_LOAD_AND_REDUCE_ACC
#undef IME2_CLOBBER_VREGS

}  // namespace

template <>
void spe_mmt4d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                          ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                          PackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>>>(
    ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>            lhs,
    std::array<int64_t, 2>                               lhs_stride,
    ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>            rhs,
    std::array<int64_t, 2>                               rhs_stride,
    PackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>> acc,
    std::array<int64_t, 2>                               acc_tile_stride,
    int64_t                                              m,
    int64_t                                              n,
    int64_t                                              kc,
    bool                                                 init_zero) {
    if (m <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    constexpr int64_t mb      = 16;
    constexpr int64_t nb      = 32;
    const auto *      lhs_ptr = reinterpret_cast<const uint8_t *>(lhs.data());
    const auto *      rhs_ptr = reinterpret_cast<const uint8_t *>(rhs.data());
    auto *            acc_ptr = reinterpret_cast<uint8_t *>(acc.data());

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, ++mc) {
        const auto * lhs_mc = lhs_ptr + mc * lhs_stride[0];
        auto *       acc_mc = acc_ptr + mc * acc_tile_stride[0];
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc) {
            Mmt4dF16KChunkAccMicro(static_cast<size_t>(kc), lhs_mc, rhs_ptr + nc * rhs_stride[0],
                                   acc_mc + nc * acc_tile_stride[1], init_zero);
        }
    }
}

template <>
void spe_direct_conv2d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                  ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                  PackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>>,
                                  3,
                                  3,
                                  1,
                                  1>(ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>            feature,
                                     std::array<int64_t, 3>                               feature_stride,
                                     ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>            weight,
                                     std::array<int64_t, 4>                               weight_stride,
                                     PackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>> acc,
                                     std::array<int64_t, 3>                               acc_tile_stride,
                                     int64_t                                              h,
                                     int64_t                                              w,
                                     int64_t                                              n,
                                     int64_t                                              kc,
                                     bool                                                 init_zero) {
    if (h <= 0 || w <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    constexpr int64_t mr            = 16;
    constexpr int64_t nr            = 32;
    const auto *      feature_ptr   = reinterpret_cast<const uint8_t *>(feature.data());
    const auto *      weight_ptr    = reinterpret_cast<const uint8_t *>(weight.data());
    auto *            acc_ptr       = reinterpret_cast<uint8_t *>(acc.data());
    const size_t      a_row_stride  = static_cast<size_t>(feature_stride[0]);
    const size_t      a_tile_stride = static_cast<size_t>(feature_stride[1]);
    const int64_t     w_tile_stride = weight_stride[0];

    for (int64_t hi = 0; hi < h; ++hi) {
        const auto * feat_h = feature_ptr + hi * feature_stride[0];
        auto *       acc_h  = acc_ptr + hi * acc_tile_stride[0];
        for (int64_t mi = 0, mc = 0; mi < w; mi += mr, ++mc) {
            const int64_t m_remain = std::min<int64_t>(w - mi, mr);
            const auto *  a_ptr    = feat_h + mc * feature_stride[1];
            auto *        acc_mc   = acc_h + mc * acc_tile_stride[1];
            for (int64_t ni = 0, nc = 0; ni < n; ni += nr, ++nc) {
                const auto * w_ptr    = weight_ptr + nc * w_tile_stride;
                auto *       tile_acc = acc_mc + nc * acc_tile_stride[2];
                if (m_remain <= mr - 2) {
                    DirectConv2dF16KChunkAccMicroTail(static_cast<size_t>(kc), a_ptr, w_ptr, a_row_stride, tile_acc,
                                                      init_zero);
                } else {
                    DirectConv2dF16KChunkAccMicroFull(static_cast<size_t>(kc), a_ptr, w_ptr, a_row_stride,
                                                      a_tile_stride, tile_acc, init_zero);
                }
            }
        }
    }
}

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
    static_assert(std::is_same_v<acc_type, ConstPackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>>>,
                  "IME2 F16 finalize expects ConstPackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>>");
    static_assert(std::is_same_v<out_type, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>,
                  "IME2 F16 finalize expects dense FP16 output");
    constexpr bool allow_rhs =
        (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP || epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP);
    if constexpr (!allow_rhs) {
        (void) out_rhs;
        (void) out_rhs_stride;
    }
    (void) m_start;
    if (m <= 0 || n <= 0 || split_count <= 0) {
        return;
    }
    constexpr int64_t mb_i = 16;
    constexpr int64_t nb_i = 32;
    const auto *      ep   = static_cast<const spe_epilogue_params_t<float> *>(epilogue);
    const int64_t     nci  = n_start / nb_i;

    const int64_t bias_stride = (ep && ep->parameters.AddBias.bias) ? ep->parameters.AddBias.bias_stride_0 : 0;
    const auto *  bias_base   = (ep && ep->parameters.AddBias.bias) ?
                                    reinterpret_cast<const uint8_t *>(ep->parameters.AddBias.bias) + nci * bias_stride :
                                    nullptr;
    const auto    min_h =
        static_cast<_spe_fp16_>(ep ? ep->parameters.MinMaxClip.f_min_value : -std::numeric_limits<float>::infinity());
    const auto max_h =
        static_cast<_spe_fp16_>(ep ? ep->parameters.MinMaxClip.f_max_value : std::numeric_limits<float>::infinity());

    const auto * acc_root = reinterpret_cast<const uint8_t *>(acc_base.data());
    auto *       out_root = reinterpret_cast<int8_t *>(out.data());
    const auto * rhs_root = (allow_rhs && out_rhs.data()) ? reinterpret_cast<const uint8_t *>(out_rhs.data()) : nullptr;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const size_t valid_m = static_cast<size_t>(std::min<int64_t>(m - mi, mb_i));
        auto *       out_mc  = out_root + mc * out_stride[0];
        const auto * rhs_mc  = rhs_root ? (rhs_root + mc * out_rhs_stride[0]) : nullptr;
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const size_t valid_n  = static_cast<size_t>(std::min<int64_t>(n - ni, nb_i));
            const auto * tile_src = acc_root + mc * acc_tile_stride[0] + nc * acc_tile_stride[1];
            const void * bias_ptr = bias_base ? (bias_base + nc * bias_stride) : nullptr;
            auto *       out_ptr  = out_mc + ni * 2;
            const size_t cs       = static_cast<size_t>(out_stride[1]);

            if constexpr (epilogue_type == EPILOGUE_TYPE_NONE) {
                FinalizeF16None(valid_m, valid_n, tile_src, split_stride, split_count, out_ptr, cs);
            } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS) {
                FinalizeF16AddBias(valid_m, valid_n, tile_src, split_stride, split_count, bias_ptr, out_ptr, cs);
            } else if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) {
                if (rhs_mc) {
                    FinalizeF16BiasMinMaxAdd(valid_m, valid_n, tile_src, split_stride, split_count, bias_ptr,
                                             rhs_mc + ni * 2, static_cast<size_t>(out_rhs_stride[1]), out_ptr, cs,
                                             min_h, max_h);
                } else {
                    FinalizeF16BiasMinMax(valid_m, valid_n, tile_src, split_stride, split_count, bias_ptr, out_ptr, cs,
                                          min_h, max_h);
                }
            } else if constexpr (epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP) {
                if (rhs_mc) {
                    FinalizeF16HpBiasMinMaxAdd(valid_m, valid_n, tile_src, split_stride, split_count, bias_ptr,
                                               rhs_mc + ni * 2, static_cast<size_t>(out_rhs_stride[1]), out_ptr, cs,
                                               min_h, max_h);
                } else {
                    FinalizeF16HpBiasMinMax(valid_m, valid_n, tile_src, split_stride, split_count, bias_ptr, out_ptr,
                                            cs, min_h, max_h);
                }
            }
        }
    }
}

#define INSTANTIATE_IME2_F16_FINALIZE(EP)                                                                      \
    template void spe_dense_epilogue_finalize<ConstPackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>>,       \
                                              PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EP>(                        \
        ConstPackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>>, std::array<int64_t, 2>, int64_t, int64_t,   \
        ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>, std::array<int64_t, 2>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>, \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, const void *);

INSTANTIATE_IME2_F16_FINALIZE(EPILOGUE_TYPE_NONE)
INSTANTIATE_IME2_F16_FINALIZE(EPILOGUE_TYPE_ADD_BIAS)
INSTANTIATE_IME2_F16_FINALIZE(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
INSTANTIATE_IME2_F16_FINALIZE(EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP)
#undef INSTANTIATE_IME2_F16_FINALIZE

}  // namespace mlir::speir::spekernel_ext::ime2

#endif  // defined(__riscv)
