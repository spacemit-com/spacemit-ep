// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// IME2 INT8 K-chunked accumulation (MMT4D m16n32k16, DirectConv2D 3x3 s1
// m16n32k16, and DirectConv1D 1x{3,5,7,11} s1 m16n32k16) and zero-stack
// in-register INT32 epilogue finalization (PackedPtr ABI). All paths share the
// standard folded TileLayout<R<2>, C<4>, R<8>, C<8>> accumulator view (2048 B
// per 16x32 micro-tile matching v16..v31) and reuse upstream IME2 macros.

#include "spe_kernel_ext.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include "ime2/micro-kernel/spe_direct_conv2d_quantize_channel_x8x8_asm.h"
#include "ime2/micro-kernel/spe_mmt4d_quantize_asm.h"
#include "spe_kernel_def.h"

#if defined(__riscv)

namespace mlir::speir::spekernel_ext::ime2 {
namespace {

using mlir::speir::spekernel::spe_epilogue_params_t;

#define IME2_CLOBBER_VREGS                                                                                       \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", \
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

inline void Mmt4dI8KChunkAccMicro(int64_t kc, const void * lhs, const void * rhs, void * acc, bool init_zero) {
    const void * null_rowsum = nullptr;
    if (init_zero) {
        __asm__ volatile(
            // clang-format off
            "vsetvli        t0, zero, e32, m8, tu, mu             \n\t"
            "vxor.vv        v16, v16, v16                         \n\t"
            "vxor.vv        v24, v24, v24                         \n\t"
            "vsetvli        t0, x0, e32, m1, tu, mu               \n\t"
            "addi           s1, %[b], 0                           \n\t"
            "addi           s2, %[b], 128                         \n\t"
            "addi           s3, %[b], 2*128                       \n\t"
            "addi           s4, %[b], 3*128                       \n\t"
            "addi           s5, %[b], 4*128                       \n\t"
            "addi           s6, %[b], 5*128                       \n\t"
            "addi           s7, %[b], 6*128                       \n\t"
            "addi           s8, %[b], 7*128                       \n\t"
            "addi           t1, %[a], 0                           \n\t"
            "addi           t2, %[a], 128                         \n\t"
            "addi           t3, %[a], 2*128                       \n\t"
            "addi           t4, %[a], 3*128                       \n\t"
            MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM
            "vsetvli        t0, zero, e32, m8, tu, mu             \n\t"
            "vse32.v        v16, (%[acc])                         \n\t"
            "addi           t1, %[acc], 1024                      \n\t"
            "vse32.v        v24, (t1)                             \n\t"
            // clang-format on
            :
            : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [rowsum] "r"(null_rowsum), [acc] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
              IME2_CLOBBER_VREGS);
    } else {
        __asm__ volatile(
            // clang-format off
            "vsetvli        t0, zero, e32, m8, tu, mu             \n\t"
            "vle32.v        v16, (%[acc])                         \n\t"
            "addi           t1, %[acc], 1024                      \n\t"
            "vle32.v        v24, (t1)                             \n\t"
            "vsetvli        t0, x0, e32, m1, tu, mu               \n\t"
            "addi           s1, %[b], 0                           \n\t"
            "addi           s2, %[b], 128                         \n\t"
            "addi           s3, %[b], 2*128                       \n\t"
            "addi           s4, %[b], 3*128                       \n\t"
            "addi           s5, %[b], 4*128                       \n\t"
            "addi           s6, %[b], 5*128                       \n\t"
            "addi           s7, %[b], 6*128                       \n\t"
            "addi           s8, %[b], 7*128                       \n\t"
            "addi           t1, %[a], 0                           \n\t"
            "addi           t2, %[a], 128                         \n\t"
            "addi           t3, %[a], 2*128                       \n\t"
            "addi           t4, %[a], 3*128                       \n\t"
            MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_COMPUTE_ROWSUM
            "vsetvli        t0, zero, e32, m8, tu, mu             \n\t"
            "vse32.v        v16, (%[acc])                         \n\t"
            "addi           t1, %[acc], 1024                      \n\t"
            "vse32.v        v24, (t1)                             \n\t"
            // clang-format on
            :
            : [a] "r"(lhs), [b] "r"(rhs), [k] "r"(kc), [rowsum] "r"(null_rowsum), [acc] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
              IME2_CLOBBER_VREGS);
    }
}

inline void DirectConv2dI8KChunkAccMicro(size_t       m,
                                         size_t       kc,
                                         const void * a,
                                         const void * w,
                                         size_t       feature_stride_1,
                                         size_t       feature_stride_2,
                                         void *       acc,
                                         bool         init_zero) {
    if (init_zero) {
        __asm__ volatile(
            // clang-format off
            "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
            "vxor.vv              v16, v16, v16                   \n\t"
            "vxor.vv              v24, v24, v24                   \n\t"
            "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
            "li                   t3, 3                           \n\t"
            "li                   s1, 4608-128*9                  \n\t"
            "andi                 t5, %[KC], 1                    \n\t"
            "li                   t4, 14                          \n\t"
            "bgt                  %[M], t4, _M_GT14%=             \n\t"
            "li                   t2, 2                           \n\t"
            "beq                  %[KC], t2, _K2_EQ32_BR4%=       \n\t"
            "li                   t2, 1                           \n\t"
            "beq                  %[KC], t2, _K1_EQ16_BR5%=       \n\t"
            "j                    _K2_GT32_BR3%=                  \n\t"
            "_M_GT14%=:                                           \n\t"
            "li                   t2, 2                           \n\t"
            "beq                  %[KC], t2, _K2_EQ32_BR1%=       \n\t"
            "li                   t2, 1                           \n\t"
            "beq                  %[KC], t2, _K1_EQ16_BR2%=       \n\t"

            "_KH3_BR0_LPST%=:                                     \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            "srli                 t2, %[KC], 1                    \n\t"
            CONV2D3X3H1_PRELOAD
            "addi                 t2, t2, -1                      \n\t"
            "beqz                 t2, _KC2_BR0_LPND%=             \n\t"
            "_KC2_BR0_LPST%=:                                     \n\t"
            CONV2D3X3H1_M2N4K2EXP_P1
            CONV2D3X3H1_M2N4K2EXP_P2
            "addi                 t2, t2, -1                      \n\t"
            "bgtz                 t2, _KC2_BR0_LPST%=             \n\t"
            "_KC2_BR0_LPND%=:                                     \n\t"
            CONV2D3X3H1_M2N4K2EXP_P1
            CONV2D3X3H1_M2N4K2EXP_TAIL
            "beqz                 t5, _KC2_BR0_EVEN_KC%=          \n\t"
            CONV2D3X3H1_PRELOAD
            CONV2D3X3H1_M2N4K1EXP
            "_KC2_BR0_EVEN_KC%=:                                  \n\t"
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _KH3_BR0_LPST%=             \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K2_EQ32_BR1%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            CONV2D3X3H1_PRELOAD
            CONV2D3X3H1_M2N4K2EXP_P1
            CONV2D3X3H1_M2N4K2EXP_TAIL
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K2_EQ32_BR1%=              \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K1_EQ16_BR2%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            CONV2D3X3H1_PRELOAD
            CONV2D3X3H1_M2N4K1EXP
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K1_EQ16_BR2%=              \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K2_GT32_BR3%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            "srli                 t2, %[KC], 1                    \n\t"
            CONV2D3X3H1_PRELOAD_MT_LE14
            "addi                 t2, t2, -1                      \n\t"
            "beqz                 t2, _KC2_BR3_LPND%=             \n\t"
            "_KC2_BR3_LPST%=:                                     \n\t"
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2
            "addi                 t2, t2, -1                      \n\t"
            "bgtz                 t2, _KC2_BR3_LPST%=             \n\t"
            "_KC2_BR3_LPND%=:                                     \n\t"
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1
            CONV2D3X3H1_M2N4K2EXP_TAIL
            "beqz                 t5, _KC2_BR3_EVEN_KC%=          \n\t"
            CONV2D3X3H1_PRELOAD_MT_LE14
            CONV2D3X3H1_M2N4K1EXP
            "_KC2_BR3_EVEN_KC%=:                                  \n\t"
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K2_GT32_BR3%=              \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K2_EQ32_BR4%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            CONV2D3X3H1_PRELOAD_MT_LE14
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1
            CONV2D3X3H1_M2N4K2EXP_TAIL
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K2_EQ32_BR4%=              \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K1_EQ16_BR5%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            CONV2D3X3H1_PRELOAD_MT_LE14
            CONV2D3X3H1_M2N4K1EXP
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K1_EQ16_BR5%=              \n\t"

            "_STORE_ACC%=:                                        \n\t"
            "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
            "vse32.v              v16, (%[ACC])                   \n\t"
            "addi                 t1, %[ACC], 1024                \n\t"
            "vse32.v              v24, (t1)                       \n\t"
            // clang-format on
            : [A] "+&r"(a), [W] "+&r"(w)
            : [M] "r"(m), [KC] "r"(kc), [FS1] "r"(feature_stride_1), [FS2] "r"(feature_stride_2), [ACC] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4",
              IME2_CLOBBER_VREGS);
    } else {
        __asm__ volatile(
            // clang-format off
            "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
            "vle32.v              v16, (%[ACC])                   \n\t"
            "addi                 t1, %[ACC], 1024                \n\t"
            "vle32.v              v24, (t1)                       \n\t"
            "vsetvli              t0, zero, e8, m1, tu, mu        \n\t"
            "li                   t3, 3                           \n\t"
            "li                   s1, 4608-128*9                  \n\t"
            "andi                 t5, %[KC], 1                    \n\t"
            "li                   t4, 14                          \n\t"
            "bgt                  %[M], t4, _M_GT14%=             \n\t"
            "li                   t2, 2                           \n\t"
            "beq                  %[KC], t2, _K2_EQ32_BR4%=       \n\t"
            "li                   t2, 1                           \n\t"
            "beq                  %[KC], t2, _K1_EQ16_BR5%=       \n\t"
            "j                    _K2_GT32_BR3%=                  \n\t"
            "_M_GT14%=:                                           \n\t"
            "li                   t2, 2                           \n\t"
            "beq                  %[KC], t2, _K2_EQ32_BR1%=       \n\t"
            "li                   t2, 1                           \n\t"
            "beq                  %[KC], t2, _K1_EQ16_BR2%=       \n\t"

            "_KH3_BR0_LPST%=:                                     \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            "srli                 t2, %[KC], 1                    \n\t"
            CONV2D3X3H1_PRELOAD
            "addi                 t2, t2, -1                      \n\t"
            "beqz                 t2, _KC2_BR0_LPND%=             \n\t"
            "_KC2_BR0_LPST%=:                                     \n\t"
            CONV2D3X3H1_M2N4K2EXP_P1
            CONV2D3X3H1_M2N4K2EXP_P2
            "addi                 t2, t2, -1                      \n\t"
            "bgtz                 t2, _KC2_BR0_LPST%=             \n\t"
            "_KC2_BR0_LPND%=:                                     \n\t"
            CONV2D3X3H1_M2N4K2EXP_P1
            CONV2D3X3H1_M2N4K2EXP_TAIL
            "beqz                 t5, _KC2_BR0_EVEN_KC%=          \n\t"
            CONV2D3X3H1_PRELOAD
            CONV2D3X3H1_M2N4K1EXP
            "_KC2_BR0_EVEN_KC%=:                                  \n\t"
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _KH3_BR0_LPST%=             \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K2_EQ32_BR1%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            CONV2D3X3H1_PRELOAD
            CONV2D3X3H1_M2N4K2EXP_P1
            CONV2D3X3H1_M2N4K2EXP_TAIL
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K2_EQ32_BR1%=              \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K1_EQ16_BR2%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            CONV2D3X3H1_PRELOAD
            CONV2D3X3H1_M2N4K1EXP
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K1_EQ16_BR2%=              \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K2_GT32_BR3%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            "srli                 t2, %[KC], 1                    \n\t"
            CONV2D3X3H1_PRELOAD_MT_LE14
            "addi                 t2, t2, -1                      \n\t"
            "beqz                 t2, _KC2_BR3_LPND%=             \n\t"
            "_KC2_BR3_LPST%=:                                     \n\t"
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P2
            "addi                 t2, t2, -1                      \n\t"
            "bgtz                 t2, _KC2_BR3_LPST%=             \n\t"
            "_KC2_BR3_LPND%=:                                     \n\t"
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1
            CONV2D3X3H1_M2N4K2EXP_TAIL
            "beqz                 t5, _KC2_BR3_EVEN_KC%=          \n\t"
            CONV2D3X3H1_PRELOAD_MT_LE14
            CONV2D3X3H1_M2N4K1EXP
            "_KC2_BR3_EVEN_KC%=:                                  \n\t"
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K2_GT32_BR3%=              \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K2_EQ32_BR4%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            CONV2D3X3H1_PRELOAD_MT_LE14
            CONV2D3X3H1_M2N4K2EXP_MT_LE14_P1
            CONV2D3X3H1_M2N4K2EXP_TAIL
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K2_EQ32_BR4%=              \n\t"
            "j                    _STORE_ACC%=                    \n\t"

            "_K1_EQ16_BR5%=:                                      \n\t"
            "mv                   s2, %[W]                        \n\t"
            "addi                 s3, %[W], 128*1                 \n\t"
            "addi                 s4, %[W], 128*2                 \n\t"
            "mv                   a1, %[A]                        \n\t"
            "addi                 a2, %[A], 8*16                  \n\t"
            "add                  a3, %[A], %[FS2]                \n\t"
            "add                  %[A], %[A], %[FS1]              \n\t"
            CONV2D3X3H1_PRELOAD_MT_LE14
            CONV2D3X3H1_M2N4K1EXP
            "addi                 %[W], %[W], 3*32*16             \n\t"
            "addi                 t3, t3, -1                      \n\t"
            "bgtz                 t3, _K1_EQ16_BR5%=              \n\t"

            "_STORE_ACC%=:                                        \n\t"
            "vsetvli              t0, zero, e32, m8, tu, mu       \n\t"
            "vse32.v              v16, (%[ACC])                   \n\t"
            "addi                 t1, %[ACC], 1024                \n\t"
            "vse32.v              v24, (t1)                       \n\t"
            // clang-format on
            : [A] "+&r"(a), [W] "+&r"(w)
            : [M] "r"(m), [KC] "r"(kc), [FS1] "r"(feature_stride_1), [FS2] "r"(feature_stride_2), [ACC] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "t5", "a1", "a2", "a3", "s1", "s2", "s3", "s4",
              IME2_CLOBBER_VREGS);
    }
}

// Load split 0, reduce splits 1..split_count-1 directly in v16..v31 (zero
// stack traffic), then apply optional cols_sum and rows_sum once.
#define IME2_I8_LOAD_REDUCE_AND_CORRECTIONS                           \
    "vsetvli        t0, zero, e32, m8, tu, mu                   \n\t" \
    "vle32.v        v16, (%[acc])                               \n\t" \
    "addi           t1, %[acc], 1024                            \n\t" \
    "vle32.v        v24, (t1)                                   \n\t" \
    "addi           s2, %[split_count], -1                      \n\t" \
    "beqz           s2, .Lreduced_i8%=                          \n\t" \
    "mv             s1, %[acc]                                  \n\t" \
    ".Lreduce_i8%=:                                             \n\t" \
    "add            s1, s1, %[split_stride]                     \n\t" \
    "vle32.v        v0, (s1)                                    \n\t" \
    "addi           t1, s1, 1024                                \n\t" \
    "vle32.v        v8, (t1)                                    \n\t" \
    "vadd.vv        v16, v16, v0                                \n\t" \
    "vadd.vv        v24, v24, v8                                \n\t" \
    "addi           s2, s2, -1                                  \n\t" \
    "bnez           s2, .Lreduce_i8%=                           \n\t" \
    ".Lreduced_i8%=:                                            \n\t" \
    "vsetvli        t0, zero, e32, m1, tu, mu                   \n\t" \
    "beqz           " _COL_SUM                                        \
    ", COLSUM_DONE%=                 \n\t"                            \
    "vle32.v        v0, (" _COL_SUM                                   \
    ")                          \n\t"                                 \
    "smt.vpack.vv   v2, v0, v0, 2                               \n\t" \
    "smt.vpack.vv   v4, v2, v2, 3                               \n\t" \
    "smt.vpack.vv   v6, v3, v3, 3                               \n\t" \
    "vadd.vv        v16, v16, v4                                \n\t" \
    "vadd.vv        v17, v17, v4                                \n\t" \
    "vadd.vv        v24, v24, v4                                \n\t" \
    "vadd.vv        v25, v25, v4                                \n\t" \
    "vadd.vv        v18, v18, v5                                \n\t" \
    "vadd.vv        v19, v19, v5                                \n\t" \
    "vadd.vv        v26, v26, v5                                \n\t" \
    "vadd.vv        v27, v27, v5                                \n\t" \
    "vadd.vv        v20, v20, v6                                \n\t" \
    "vadd.vv        v21, v21, v6                                \n\t" \
    "vadd.vv        v28, v28, v6                                \n\t" \
    "vadd.vv        v29, v29, v6                                \n\t" \
    "vadd.vv        v22, v22, v7                                \n\t" \
    "vadd.vv        v23, v23, v7                                \n\t" \
    "vadd.vv        v30, v30, v7                                \n\t" \
    "vadd.vv        v31, v31, v7                                \n\t" \
    "COLSUM_DONE%=:                                             \n\t" MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_ADD_ROWSUM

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
        IME2_I8_LOAD_REDUCE_AND_CORRECTIONS
        MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_RQ
        MMT4D_QUANTIZE_X8X8_STORE_S8_M16N32
        // clang-format on
        : [mr] "+&r"(mr)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [zp] "r"(out_zp),
          [scale] "r"(scale), [out] "r"(out), [os0] "r"(out_stride), [bias] "r"(bias), [rowsum] "r"(row_sum),
          [col_sum] "r"(col_sum), [min] "r"(min_v), [max] "r"(max_v), [nr] "r"(nr)
        : "memory", "cc", "t0", "t1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", IME2_CLOBBER_VREGS);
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
                                       float        rhs_scale_mul_out_scale,
                                       float        f32_tail_zp,
                                       float        out_scale) {
    __asm__ volatile(
        // clang-format off
        IME2_I8_LOAD_REDUCE_AND_CORRECTIONS
        MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_ADD
        MMT4D_QUANTIZE_X8X8_STORE_S8_M16N32
        // clang-format on
        : [mr] "+&r"(mr)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [scale] "r"(scale),
          [out_rhs] "m"(out_rhs), [out_rhs_stride] "m"(out_rhs_stride), [out] "r"(out), [os0] "r"(out_stride),
          [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum), [min_f] "f"(min_f), [max_f] "f"(max_f),
          [nr] "r"(nr), [tail_zp] "f"(f32_tail_zp), [out_scale] "f"(out_scale),
          [rhs_out_scale] "f"(rhs_scale_mul_out_scale)
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",
          IME2_CLOBBER_VREGS);
}

template <typename OutT>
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
                                 float        min_f,
                                 float        max_f) {
    // clang-format off
#define IME2_I8_DQ_ADD(POST, VTYPE, VLOAD, VSTORE)                                                           \
    __asm__ volatile(                                                                                        \
        IME2_I8_LOAD_REDUCE_AND_CORRECTIONS                                                                  \
        POST                                                                                                 \
        "vsetvli        t0, %[nr], " VTYPE ", ta, ma                 \n\t"                                   \
        ".irp v, v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31\n\t"                        \
        VLOAD "         v0, (%[res])                                 \n\t"                                   \
        "add            %[res], %[res], %[rs]                        \n\t"                                   \
        "vfadd.vv       v0, \\v, v0                                  \n\t"                                   \
        VSTORE "        v0, (%[out])                                 \n\t"                                   \
        "add            %[out], %[out], %[os0]                       \n\t"                                   \
        "addi           %[mr], %[mr], -1                             \n\t"                                   \
        "beqz           %[mr], 9f                                    \n\t"                                   \
        ".endr                                                       \n\t"                                   \
        "9:                                                          \n\t"                                   \
        : [mr] "+&r"(mr), [res] "+&r"(out_rhs), [out] "+&r"(out)                                             \
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [scale] "r"(scale), \
          [rs] "r"(out_rhs_stride), [os0] "r"(out_stride), [bias] "r"(bias), [rowsum] "r"(row_sum),          \
          [col_sum] "r"(col_sum), [min_f] "f"(min_f), [max_f] "f"(max_f), [nr] "r"(nr)                       \
        : "memory", "cc", "t0", "t1", "t2", "t3", "t4", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8",      \
          IME2_CLOBBER_VREGS)
    // clang-format on
    if constexpr (std::is_same_v<OutT, float>) {
        IME2_I8_DQ_ADD(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ, "e32, m1", "vle32.v", "vse32.v");
    } else {
        IME2_I8_DQ_ADD(MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ_F16, "e16, mf2", "vle16.v", "vse16.v");
    }
#undef IME2_I8_DQ_ADD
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
        IME2_I8_LOAD_REDUCE_AND_CORRECTIONS
        MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ
        MMT4D_QUANTIZE_X8X8_STORE_S32_M16N32
        // clang-format on
        : [mr] "+&r"(mr)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [scale] "r"(scale),
          [out] "r"(out), [os0] "r"(out_stride), [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum),
          [min_f] "f"(min_f), [max_f] "f"(max_f), [nr] "r"(nr)
        : "memory", "cc", "t0", "t1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", IME2_CLOBBER_VREGS);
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
        IME2_I8_LOAD_REDUCE_AND_CORRECTIONS
        MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_DQ_F16
        MMT4D_QUANTIZE_X8X8_STORE_F16_M16N32
        // clang-format on
        : [mr] "+&r"(mr)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [scale] "r"(scale),
          [out] "r"(out), [os0] "r"(out_stride), [bias] "r"(bias), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum),
          [min_f] "f"(min_f), [max_f] "f"(max_f), [nr] "r"(nr)
        : "memory", "cc", "t0", "t1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", IME2_CLOBBER_VREGS);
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
        IME2_I8_LOAD_REDUCE_AND_CORRECTIONS
        MMT4D_QUANTIZE_X8X8_S16x32x16_STAGE_POSTPROCESS_I32_LAYOUT
        MMT4D_QUANTIZE_X8X8_STORE_S32_M16N32
        // clang-format on
        : [mr] "+&r"(mr)
        : [acc] "r"(acc), [split_stride] "r"(split_stride), [split_count] "r"(split_count), [out] "r"(out),
          [os0] "r"(out_stride), [rowsum] "r"(row_sum), [col_sum] "r"(col_sum), [nr] "r"(nr)
        : "memory", "cc", "t0", "t1", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", IME2_CLOBBER_VREGS);
}

#undef IME2_I8_LOAD_REDUCE_AND_CORRECTIONS

#define IME2_1XN_DOT_PREFETCH(OP)                                                                       \
    OP "        v16, v0, v8, i8              \n\t" OP                                                   \
       "        v24, v2, v8, i8              \n\t"                                                      \
       "vle8.v     v10, (%[b])                  \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v18, v0, v9, i8              \n\t" OP \
       "        v26, v2, v9, i8              \n\t"                                                      \
       "vle8.v     v11, (%[b])                  \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t"                                                   \
       "vle8.v     v8, (%[b])                   \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v20, v0, v10, i8             \n\t" OP \
       "        v28, v2, v10, i8             \n\t"                                                      \
       "vle8.v     v9, (%[b])                   \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v22, v0, v11, i8             \n\t" OP \
       "        v30, v2, v11, i8             \n\t"

#define IME2_1XN_DOT_FINAL(OP)                                                                          \
    OP "        v16, v0, v8, i8              \n\t" OP                                                   \
       "        v24, v2, v8, i8              \n\t"                                                      \
       "vle8.v     v10, (%[b])                  \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v18, v0, v9, i8              \n\t" OP \
       "        v26, v2, v9, i8              \n\t"                                                      \
       "vle8.v     v11, (%[b])                  \n\t"                                                   \
       "addi       %[b], %[b], 128              \n\t" OP "        v20, v0, v10, i8             \n\t" OP \
       "        v28, v2, v10, i8             \n\t" OP "        v22, v0, v11, i8             \n\t" OP    \
       "        v30, v2, v11, i8             \n\t"

#define IME2_1XN_SHIFT                               \
    "vslidedown.vx v0, v0, t3                  \n\t" \
    "vslideup.vx   v0, v1, t3                  \n\t" \
    "vslidedown.vx v1, v1, t3                  \n\t" \
    "vslideup.vx   v1, v3, t3                  \n\t" \
    "vmv.v.v       v2, v1                      \n\t"

#define IME2_1XN_FOUR                    \
    IME2_1XN_DOT_PREFETCH("smt.vmadot")  \
    IME2_1XN_DOT_PREFETCH("smt.vmadot1") \
    IME2_1XN_DOT_PREFETCH("smt.vmadot2") \
    IME2_1XN_DOT_PREFETCH("smt.vmadot3")

#define IME2_1XN_KLOOP_AND_STORE \
    "vsetvli    t0, zero, e8, m1, ta, ma       \n\t" \
    "li         t3, 64                         \n\t" \
    "1:                                        \n\t" \
    "add        t2, %[a_base], %[a_ts]         \n\t" \
    "vle8.v     v0, (%[a_base])                \n\t" \
    "addi       t1, %[a_base], 128             \n\t" \
    "vle8.v     v1, (t1)                       \n\t" \
    "vle8.v     v8, (%[b])                     \n\t" \
    "addi       %[b], %[b], 128                \n\t" \
    "vle8.v     v9, (%[b])                     \n\t" \
    "addi       %[b], %[b], 128                \n\t" \
    "vmv.v.v    v2, v1                         \n\t" \
    "vle8.v     v3, (t2)                       \n\t" \
    ".if        %c[kw] > 3                     \n\t" \
    IME2_1XN_FOUR                                    \
    IME2_1XN_SHIFT                                   \
    ".endif                                    \n\t" \
    ".if        %c[kw] == 5                    \n\t" \
    IME2_1XN_DOT_FINAL("smt.vmadot")                 \
    ".else                                     \n\t" \
    ".if        %c[kw] >= 7                    \n\t" \
    "addi       t1, t2, 64                     \n\t" \
    "vle8.v     v3, (t1)                       \n\t" \
    ".endif                                    \n\t" \
    ".if        %c[kw] == 11                   \n\t" \
    IME2_1XN_FOUR                                    \
    IME2_1XN_SHIFT                                   \
    "addi       t1, t2, 128                    \n\t" \
    "vle8.v     v3, (t1)                       \n\t" \
    ".endif                                    \n\t" \
    IME2_1XN_DOT_PREFETCH("smt.vmadot")              \
    IME2_1XN_DOT_PREFETCH("smt.vmadot1")             \
    IME2_1XN_DOT_FINAL("smt.vmadot2")                \
    ".endif                                    \n\t" \
    "addi       %[a_base], %[a_base], 256      \n\t" \
    "addi       %[kc], %[kc], -1               \n\t" \
    "bnez       %[kc], 1b                      \n\t" \
    "vsetvli    t0, zero, e32, m8, tu, mu      \n\t" \
    "vse32.v    v16, (%[acc])                  \n\t" \
    "addi       t1, %[acc], 1024               \n\t" \
    "vse32.v    v24, (t1)                      \n\t"

template <size_t KW>
inline void DirectConv1xNI8KChunkAccMicro(size_t       kc,
                                          const void * a_base,
                                          const void * b,
                                          int64_t      a_tile_stride,
                                          void *       acc,
                                          bool         init_zero) {
    static_assert(KW == 3 || KW == 5 || KW == 7 || KW == 11);
    if (init_zero) {
        __asm__ volatile(
            // clang-format off
            "vsetvli    t0, zero, e32, m8, tu, mu      \n\t"
            "vxor.vv    v16, v16, v16                  \n\t"
            "vxor.vv    v24, v24, v24                  \n\t"
            IME2_1XN_KLOOP_AND_STORE
            // clang-format on
            : [a_base] "+&r"(a_base), [b] "+&r"(b), [kc] "+&r"(kc)
            : [kw] "i"(KW), [a_ts] "r"(a_tile_stride), [acc] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", IME2_CLOBBER_VREGS);
    } else {
        __asm__ volatile(
            // clang-format off
            "vsetvli    t0, zero, e32, m8, tu, mu      \n\t"
            "vle32.v    v16, (%[acc])                  \n\t"
            "addi       t1, %[acc], 1024               \n\t"
            "vle32.v    v24, (t1)                      \n\t"
            IME2_1XN_KLOOP_AND_STORE
            // clang-format on
            : [a_base] "+&r"(a_base), [b] "+&r"(b), [kc] "+&r"(kc)
            : [kw] "i"(KW), [a_ts] "r"(a_tile_stride), [acc] "r"(acc)
            : "memory", "cc", "t0", "t1", "t2", "t3", IME2_CLOBBER_VREGS);
    }
}

#undef IME2_1XN_KLOOP_AND_STORE
#undef IME2_1XN_FOUR
#undef IME2_1XN_SHIFT
#undef IME2_1XN_DOT_FINAL
#undef IME2_1XN_DOT_PREFETCH
#undef IME2_CLOBBER_VREGS

}  // namespace

template <>
void spe_mmt4d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                          ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                          PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>>>(
    ConstPackedPtr<int8_t, Tile2D<16, 16>>                 lhs,
    std::array<int64_t, 2>                                 lhs_stride,
    ConstPackedPtr<int8_t, Tile2D<32, 16>>                 rhs,
    std::array<int64_t, 2>                                 rhs_stride,
    PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>> acc,
    std::array<int64_t, 2>                                 acc_tile_stride,
    int64_t                                                m,
    int64_t                                                n,
    int64_t                                                kc,
    bool                                                   init_zero) {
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
            Mmt4dI8KChunkAccMicro(kc, lhs_mc, rhs_ptr + nc * rhs_stride[0], acc_mc + nc * acc_tile_stride[1],
                                  init_zero);
        }
    }
}

template <>
void spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                  ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                  PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>>,
                                  3,
                                  3,
                                  1,
                                  1>(ConstPackedPtr<int8_t, Tile2D<16, 16>>                 feature,
                                     std::array<int64_t, 3>                                 feature_stride,
                                     ConstPackedPtr<int8_t, Tile2D<32, 16>>                 weight,
                                     std::array<int64_t, 4>                                 weight_stride,
                                     PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>> acc,
                                     std::array<int64_t, 3>                                 acc_tile_stride,
                                     int64_t                                                h,
                                     int64_t                                                w,
                                     int64_t                                                n,
                                     int64_t                                                kc,
                                     bool                                                   init_zero) {
    if (h <= 0 || w <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    constexpr int64_t mr          = 16;
    constexpr int64_t nr          = 32;
    const auto *      feature_ptr = reinterpret_cast<const uint8_t *>(feature.data());
    const auto *      weight_ptr  = reinterpret_cast<const uint8_t *>(weight.data());
    auto *            acc_ptr     = reinterpret_cast<uint8_t *>(acc.data());
    const size_t      fs1         = static_cast<size_t>(feature_stride[0]);
    const size_t      fs2         = static_cast<size_t>(feature_stride[1]);
    const int64_t     w_stride    = weight_stride[0];

    for (int64_t hi = 0; hi < h; ++hi) {
        const auto * feat_h = feature_ptr + hi * feature_stride[0];
        auto *       acc_h  = acc_ptr + hi * acc_tile_stride[0];
        for (int64_t mi = 0, mc = 0; mi < w; mi += mr, ++mc) {
            const size_t valid_m = static_cast<size_t>(std::min<int64_t>(w - mi, mr));
            const auto * a_ptr   = feat_h + mc * feature_stride[1];
            auto *       acc_mc  = acc_h + mc * acc_tile_stride[1];
            for (int64_t ni = 0, nc = 0; ni < n; ni += nr, ++nc) {
                DirectConv2dI8KChunkAccMicro(valid_m, static_cast<size_t>(kc), a_ptr, weight_ptr + nc * w_stride, fs1,
                                             fs2, acc_mc + nc * acc_tile_stride[2], init_zero);
            }
        }
    }
}

#define DEFINE_IME2_DIRECT_CONV_1XN_KCHUNK_ACC(KW)                                                                     \
    template <>                                                                                                        \
    void spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,  \
                                      PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>>, 1, KW, 1, 1>(            \
        ConstPackedPtr<int8_t, Tile2D<16, 16>> feature, std::array<int64_t, 3> feature_stride,                         \
        ConstPackedPtr<int8_t, Tile2D<32, 16>> weight, std::array<int64_t, 4> weight_stride,                           \
        PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>> acc, std::array<int64_t, 3> acc_tile_stride, int64_t h, \
        int64_t w, int64_t n, int64_t kc, bool init_zero) {                                                            \
        if (h <= 0 || w <= 0 || n <= 0 || kc <= 0) {                                                                   \
            return;                                                                                                    \
        }                                                                                                              \
        constexpr int64_t mr          = 16;                                                                            \
        constexpr int64_t nr          = 32;                                                                            \
        const auto *      feature_ptr = reinterpret_cast<const uint8_t *>(feature.data());                             \
        const auto *      weight_ptr  = reinterpret_cast<const uint8_t *>(weight.data());                              \
        auto *            acc_ptr     = reinterpret_cast<uint8_t *>(acc.data());                                       \
        const int64_t     a_ts        = feature_stride[1];                                                             \
        const int64_t     w_stride    = weight_stride[0];                                                              \
        for (int64_t hi = 0; hi < h; ++hi) {                                                                           \
            const auto * feat_h = feature_ptr + hi * feature_stride[0];                                                \
            auto *       acc_h  = acc_ptr + hi * acc_tile_stride[0];                                                   \
            for (int64_t mi = 0, mc = 0; mi < w; mi += mr, ++mc) {                                                     \
                const auto * a_ptr  = feat_h + mc * a_ts;                                                              \
                auto *       acc_mc = acc_h + mc * acc_tile_stride[1];                                                 \
                for (int64_t ni = 0, nc = 0; ni < n; ni += nr, ++nc) {                                                 \
                    DirectConv1xNI8KChunkAccMicro<KW>(static_cast<size_t>(kc), a_ptr, weight_ptr + nc * w_stride,      \
                                                      a_ts, acc_mc + nc * acc_tile_stride[2], init_zero);              \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
    }

DEFINE_IME2_DIRECT_CONV_1XN_KCHUNK_ACC(3)
DEFINE_IME2_DIRECT_CONV_1XN_KCHUNK_ACC(5)
DEFINE_IME2_DIRECT_CONV_1XN_KCHUNK_ACC(7)
DEFINE_IME2_DIRECT_CONV_1XN_KCHUNK_ACC(11)
#undef DEFINE_IME2_DIRECT_CONV_1XN_KCHUNK_ACC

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
    using OutT = typename out_type::raw_elem_t;
    constexpr bool allow_rhs =
        (std::is_same_v<OutT, int8_t> && epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) ||
        ((std::is_same_v<OutT, float> || std::is_same_v<OutT, _spe_fp16_>) &&
         epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    static_assert(std::is_same_v<acc_type, ConstPackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>>>,
                  "IME2 I8 finalize expects ConstPackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>>");
    static_assert(spekernel::is_dense_tile<out_type>, "IME2 I8 finalize expects dense Tile2D<1, 1> output");
    if (m <= 0 || n <= 0 || split_count <= 0) {
        return;
    }
    if constexpr (!allow_rhs) {
        (void) out_rhs;
        (void) out_rhs_stride;
    }
    constexpr int64_t mb_i = 16;
    constexpr int64_t nb_i = 32;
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

    const int32_t out_zp     = ep ? ep->parameters.ReQuantAndDeQuant.zero_point : 0;
    const int32_t min_i      = ep ? ep->parameters.MinMaxClip.min_value : -128;
    const int32_t max_i      = ep ? ep->parameters.MinMaxClip.max_value : 127;
    const float   min_f      = ep ? ep->parameters.MinMaxClip.f_min_value : -std::numeric_limits<float>::infinity();
    const float   max_f      = ep ? ep->parameters.MinMaxClip.f_max_value : std::numeric_limits<float>::infinity();
    const float   rhs_scale  = ep ? ep->parameters.InplaceAddOrMul.rhs_scale : 1.0f;
    const float   rhs_zp_f   = static_cast<float>(ep ? ep->parameters.InplaceAddOrMul.rhs_zero_point : 0);
    const float   ip_oscale  = ep ? ep->parameters.InplaceAddOrMul.out_scale : 1.0f;
    const float   ip_ozp_f   = static_cast<float>(ep ? ep->parameters.InplaceAddOrMul.out_zero_point : 0);
    const float   rhs_mul_os = rhs_scale * ip_oscale;
    const float   tail_zp    = ip_ozp_f - rhs_zp_f * rhs_mul_os;

    const auto * acc_root = reinterpret_cast<const uint8_t *>(acc_base.data());
    auto *       out_root = reinterpret_cast<uint8_t *>(out.data());
    const auto * rhs_root = (allow_rhs && out_rhs.data()) ? reinterpret_cast<const uint8_t *>(out_rhs.data()) : nullptr;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const int64_t valid_m  = std::min<int64_t>(m - mi, mb_i);
        auto *        out_mc   = out_root + mc * out_stride[0];
        const auto *  rhs_mc   = rhs_root ? (rhs_root + mc * out_rhs_stride[0]) : nullptr;
        const void *  rows_ptr = rows_base ? (rows_base + mc * rows_stride) : nullptr;
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const int64_t valid_n   = std::min<int64_t>(n - ni, nb_i);
            const auto *  tile_src  = acc_root + mc * acc_tile_stride[0] + nc * acc_tile_stride[1];
            const void *  bias_ptr  = bias_base ? (bias_base + nc * bias_stride) : nullptr;
            const void *  scale_ptr = scale_base ? (scale_base + nc * scale_stride) : nullptr;
            const void *  cols_ptr  = cols_base ? (cols_base + nc * cols_stride) : nullptr;
            auto *        out_ptr   = out_mc + ni * static_cast<int64_t>(sizeof(OutT));

            if constexpr (std::is_same_v<OutT, int8_t> && epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
                if (rhs_mc) {
                    const auto * rhs_ptr = rhs_mc + ni * static_cast<int64_t>(sizeof(OutT));
                    FinalizeI8BinaryAddRequant(tile_src, split_stride, split_count, cols_ptr, bias_ptr, rows_ptr,
                                               scale_ptr, rhs_ptr, out_rhs_stride[1], out_ptr, out_stride[1], valid_m,
                                               valid_n, min_f, max_f, rhs_mul_os, tail_zp, ip_oscale);
                } else {
                    FinalizeI8Requant(tile_src, split_stride, split_count, cols_ptr, bias_ptr, rows_ptr, scale_ptr,
                                      out_ptr, out_stride[1], valid_m, valid_n, out_zp, min_i, max_i);
                }
            } else if constexpr (std::is_same_v<OutT, float> &&
                                 epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
                if (rhs_mc) {
                    const auto * rhs_ptr = rhs_mc + ni * static_cast<int64_t>(sizeof(OutT));
                    FinalizeI8DequantAdd<float>(tile_src, split_stride, split_count, cols_ptr, bias_ptr, rows_ptr,
                                                scale_ptr, rhs_ptr, out_rhs_stride[1], out_ptr, out_stride[1], valid_m,
                                                valid_n, min_f, max_f);
                } else {
                    FinalizeI8DequantF32(tile_src, split_stride, split_count, cols_ptr, bias_ptr, rows_ptr, scale_ptr,
                                         out_ptr, out_stride[1], valid_m, valid_n, min_f, max_f);
                }
            } else if constexpr (std::is_same_v<OutT, _spe_fp16_> &&
                                 epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) {
                if (rhs_mc) {
                    const auto * rhs_ptr = rhs_mc + ni * static_cast<int64_t>(sizeof(OutT));
                    FinalizeI8DequantAdd<_spe_fp16_>(tile_src, split_stride, split_count, cols_ptr, bias_ptr, rows_ptr,
                                                     scale_ptr, rhs_ptr, out_rhs_stride[1], out_ptr, out_stride[1],
                                                     valid_m, valid_n, min_f, max_f);
                } else {
                    FinalizeI8DequantF16(tile_src, split_stride, split_count, cols_ptr, bias_ptr, rows_ptr, scale_ptr,
                                         out_ptr, out_stride[1], valid_m, valid_n, min_f, max_f);
                }
            } else if constexpr (std::is_same_v<OutT, int32_t> && epilogue_type == EPILOGUE_TYPE_NONE) {
                FinalizeI8ToI32(tile_src, split_stride, split_count, cols_ptr, rows_ptr, out_ptr, out_stride[1],
                                valid_m, valid_n);
            }
        }
    }
}

#define INSTANTIATE_IME2_I8_FINALIZE(OUT_T, EP)                                                                \
    template void spe_dense_epilogue_finalize<ConstPackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>>,     \
                                              PackedPtr<OUT_T, Tile2D<1, 1>>, EP>(                             \
        ConstPackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>>, std::array<int64_t, 2>, int64_t, int64_t, \
        ConstPackedPtr<OUT_T, Tile2D<1, 1>>, std::array<int64_t, 2>, PackedPtr<OUT_T, Tile2D<1, 1>>,           \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, const void *);

INSTANTIATE_IME2_I8_FINALIZE(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
INSTANTIATE_IME2_I8_FINALIZE(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
INSTANTIATE_IME2_I8_FINALIZE(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
INSTANTIATE_IME2_I8_FINALIZE(int32_t, EPILOGUE_TYPE_NONE)
#undef INSTANTIATE_IME2_I8_FINALIZE

}  // namespace mlir::speir::spekernel_ext::ime2

#endif  // defined(__riscv)
