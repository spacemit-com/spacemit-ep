// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// IME2 matrix-vector product. The A100 matrix engine executes
// `vfwmadot vd, vs1, vs2` as an 8x8x8 widening FP16->FP32 matmul:
// C[i][j] += sum_k vs1[i][k] * vs2[j][k], with C row-major across the
// register pair (vd, vd+1). Feeding one 64-element vector chunk as vs1 and
// one 64-element weight-row chunk as vs2 keeps both operands as plain
// contiguous loads; the dot product of the two chunks lands on the diagonal
// of C (positions 9*i), so a row output is a lane-0 reduction of the pair's
// diagonal. Measured on the K3 A100 worker, one vfwmadot retires in ~0.5 ns
// versus ~4 ns for a 64-lane vfwmacc, which makes the K loop load-bound
// instead of FMA-bound.

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#if defined(__riscv)

namespace mlir::speir::spekernel_ext::ime2 {
namespace {

// Eight rows per pass. Vector register map:
//   v4        shared vector chunk (A operand)
//   v2        weight-row chunk (B operand)
//   v8..v23   eight fp32 accumulator pairs, one per row
//   v24/v26   alternating slide scratch for the diagonal reduction
// The accumulators are zeroed with per-register m1 self-xors: a group-lmul
// self-xor is not executable on the A100 (illegal instruction) and QEMU
// applies it only partially.
__attribute__((noinline)) void MvRows8F16Madot(const _spe_fp16_ * vec,
                                               const _spe_fp16_ * weight,
                                               float *            sums,
                                               int64_t            k) {
    int64_t            chunks = k >> 6;
    int64_t            rem    = k & 63;
    const _spe_fp16_ * w0     = weight;
    const _spe_fp16_ * w1     = weight + k;
    const _spe_fp16_ * w2     = weight + 2 * k;
    const _spe_fp16_ * w3     = weight + 3 * k;
    const _spe_fp16_ * w4     = weight + 4 * k;
    const _spe_fp16_ * w5     = weight + 5 * k;
    const _spe_fp16_ * w6     = weight + 6 * k;
    const _spe_fp16_ * w7     = weight + 7 * k;
    const long         vl64   = 64;
    const long         vl32   = 32;
    __asm__ volatile(
        "vsetvli                t0, zero, e32, m1, tu, mu       \n\t"
        "vxor.vv                v8, v8, v8                      \n\t"
        "vxor.vv                v9, v9, v9                      \n\t"
        "vxor.vv                v10, v10, v10                   \n\t"
        "vxor.vv                v11, v11, v11                   \n\t"
        "vxor.vv                v12, v12, v12                   \n\t"
        "vxor.vv                v13, v13, v13                   \n\t"
        "vxor.vv                v14, v14, v14                   \n\t"
        "vxor.vv                v15, v15, v15                   \n\t"
        "vxor.vv                v16, v16, v16                   \n\t"
        "vxor.vv                v17, v17, v17                   \n\t"
        "vxor.vv                v18, v18, v18                   \n\t"
        "vxor.vv                v19, v19, v19                   \n\t"
        "vxor.vv                v20, v20, v20                   \n\t"
        "vxor.vv                v21, v21, v21                   \n\t"
        "vxor.vv                v22, v22, v22                   \n\t"
        "vxor.vv                v23, v23, v23                   \n\t"
        "beqz                   %[chunks], 2f                   \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "1:                                                     \n\t"
        "vle16.v                v4, (%[vec])                    \n\t"
        "addi                   %[vec], %[vec], 128             \n\t"
        "vle16.v                v2, (%[w0])                     \n\t"
        "addi                   %[w0], %[w0], 128               \n\t"
        "vfwmadot               v8, v4, v2, fp16                \n\t"
        "vle16.v                v2, (%[w1])                     \n\t"
        "addi                   %[w1], %[w1], 128               \n\t"
        "vfwmadot               v10, v4, v2, fp16               \n\t"
        "vle16.v                v2, (%[w2])                     \n\t"
        "addi                   %[w2], %[w2], 128               \n\t"
        "vfwmadot               v12, v4, v2, fp16               \n\t"
        "vle16.v                v2, (%[w3])                     \n\t"
        "addi                   %[w3], %[w3], 128               \n\t"
        "vfwmadot               v14, v4, v2, fp16               \n\t"
        "vle16.v                v2, (%[w4])                     \n\t"
        "addi                   %[w4], %[w4], 128               \n\t"
        "vfwmadot               v16, v4, v2, fp16               \n\t"
        "vle16.v                v2, (%[w5])                     \n\t"
        "addi                   %[w5], %[w5], 128               \n\t"
        "vfwmadot               v18, v4, v2, fp16               \n\t"
        "vle16.v                v2, (%[w6])                     \n\t"
        "addi                   %[w6], %[w6], 128               \n\t"
        "vfwmadot               v20, v4, v2, fp16               \n\t"
        "vle16.v                v2, (%[w7])                     \n\t"
        "addi                   %[w7], %[w7], 128               \n\t"
        "vfwmadot               v22, v4, v2, fp16               \n\t"
        "addi                   %[chunks], %[chunks], -1        \n\t"
        "bnez                   %[chunks], 1b                   \n\t"
        "2:                                                     \n\t"
        "beqz                   %[rem], 8f                      \n\t"
        // Tail chunk: zero-fill the operands first, then load `rem` elements
        // with tu so the padding lanes stay zero and contribute nothing.
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vxor.vv                v4, v4, v4                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v4, (%[vec])                    \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vxor.vv                v2, v2, v2                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v2, (%[w0])                     \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vfwmadot               v8, v4, v2, fp16                \n\t"
        "vxor.vv                v2, v2, v2                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v2, (%[w1])                     \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vfwmadot               v10, v4, v2, fp16               \n\t"
        "vxor.vv                v2, v2, v2                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v2, (%[w2])                     \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vfwmadot               v12, v4, v2, fp16               \n\t"
        "vxor.vv                v2, v2, v2                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v2, (%[w3])                     \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vfwmadot               v14, v4, v2, fp16               \n\t"
        "vxor.vv                v2, v2, v2                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v2, (%[w4])                     \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vfwmadot               v16, v4, v2, fp16               \n\t"
        "vxor.vv                v2, v2, v2                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v2, (%[w5])                     \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vfwmadot               v18, v4, v2, fp16               \n\t"
        "vxor.vv                v2, v2, v2                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v2, (%[w6])                     \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vfwmadot               v20, v4, v2, fp16               \n\t"
        "vxor.vv                v2, v2, v2                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v2, (%[w7])                     \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vfwmadot               v22, v4, v2, fp16               \n\t"
        "8:                                                     \n\t"
        // Reduce the diagonal of each accumulator pair: a 4-lane slide puts
        // the odd register's diagonal (lanes 4,13,22,31) on top of the even
        // register's (lanes 0,9,18,27), then a 9/18 slide-add tree folds the
        // eight products into lane 0. Three vslidedown ops per row keep the
        // epilogue off the vfredusum unit (whose latency dominates) while
        // staying cheaper than per-register trees.
        "vsetvli                zero, %[vl32], e32, m1, tu, mu  \n\t"
        "vslidedown.vi          v24, v9, 4                      \n\t"
        "vfadd.vv               v8, v8, v24                     \n\t"
        "vslidedown.vi          v24, v8, 9                      \n\t"
        "vfadd.vv               v8, v8, v24                     \n\t"
        "vslidedown.vi          v24, v8, 18                     \n\t"
        "vfadd.vv               v8, v8, v24                     \n\t"
        "vfmv.f.s               ft1, v8                         \n\t"
        "fsw                    ft1, 0(%[sums])                 \n\t"
        "vslidedown.vi          v26, v11, 4                     \n\t"
        "vfadd.vv               v10, v10, v26                   \n\t"
        "vslidedown.vi          v26, v10, 9                     \n\t"
        "vfadd.vv               v10, v10, v26                   \n\t"
        "vslidedown.vi          v26, v10, 18                    \n\t"
        "vfadd.vv               v10, v10, v26                   \n\t"
        "vfmv.f.s               ft1, v10                        \n\t"
        "fsw                    ft1, 4(%[sums])                 \n\t"
        "vslidedown.vi          v24, v13, 4                     \n\t"
        "vfadd.vv               v12, v12, v24                   \n\t"
        "vslidedown.vi          v24, v12, 9                     \n\t"
        "vfadd.vv               v12, v12, v24                   \n\t"
        "vslidedown.vi          v24, v12, 18                    \n\t"
        "vfadd.vv               v12, v12, v24                   \n\t"
        "vfmv.f.s               ft1, v12                        \n\t"
        "fsw                    ft1, 8(%[sums])                 \n\t"
        "vslidedown.vi          v26, v15, 4                     \n\t"
        "vfadd.vv               v14, v14, v26                   \n\t"
        "vslidedown.vi          v26, v14, 9                     \n\t"
        "vfadd.vv               v14, v14, v26                   \n\t"
        "vslidedown.vi          v26, v14, 18                    \n\t"
        "vfadd.vv               v14, v14, v26                   \n\t"
        "vfmv.f.s               ft1, v14                        \n\t"
        "fsw                    ft1, 12(%[sums])                \n\t"
        "vslidedown.vi          v24, v17, 4                     \n\t"
        "vfadd.vv               v16, v16, v24                   \n\t"
        "vslidedown.vi          v24, v16, 9                     \n\t"
        "vfadd.vv               v16, v16, v24                   \n\t"
        "vslidedown.vi          v24, v16, 18                    \n\t"
        "vfadd.vv               v16, v16, v24                   \n\t"
        "vfmv.f.s               ft1, v16                        \n\t"
        "fsw                    ft1, 16(%[sums])                \n\t"
        "vslidedown.vi          v26, v19, 4                     \n\t"
        "vfadd.vv               v18, v18, v26                   \n\t"
        "vslidedown.vi          v26, v18, 9                     \n\t"
        "vfadd.vv               v18, v18, v26                   \n\t"
        "vslidedown.vi          v26, v18, 18                    \n\t"
        "vfadd.vv               v18, v18, v26                   \n\t"
        "vfmv.f.s               ft1, v18                        \n\t"
        "fsw                    ft1, 20(%[sums])                \n\t"
        "vslidedown.vi          v24, v21, 4                     \n\t"
        "vfadd.vv               v20, v20, v24                   \n\t"
        "vslidedown.vi          v24, v20, 9                     \n\t"
        "vfadd.vv               v20, v20, v24                   \n\t"
        "vslidedown.vi          v24, v20, 18                    \n\t"
        "vfadd.vv               v20, v20, v24                   \n\t"
        "vfmv.f.s               ft1, v20                        \n\t"
        "fsw                    ft1, 24(%[sums])                \n\t"
        "vslidedown.vi          v26, v23, 4                     \n\t"
        "vfadd.vv               v22, v22, v26                   \n\t"
        "vslidedown.vi          v26, v22, 9                     \n\t"
        "vfadd.vv               v22, v22, v26                   \n\t"
        "vslidedown.vi          v26, v22, 18                    \n\t"
        "vfadd.vv               v22, v22, v26                   \n\t"
        "vfmv.f.s               ft1, v22                        \n\t"
        "fsw                    ft1, 28(%[sums])                \n\t"
        : [chunks] "+r"(chunks), [rem] "+r"(rem), [vec] "+r"(vec), [w0] "+r"(w0), [w1] "+r"(w1), [w2] "+r"(w2),
          [w3] "+r"(w3), [w4] "+r"(w4), [w5] "+r"(w5), [w6] "+r"(w6), [w7] "+r"(w7)
        : [sums] "r"(sums), [vl64] "r"(vl64), [vl32] "r"(vl32)
        : "memory", "cc", "t0", "v2", "v4", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
          "v19", "v20", "v21", "v22", "v23", "v24", "v26", "ft1");
}

// Single-row variant for the M tail. Same diagonal scheme with one
// accumulator pair: v4 vector chunk, v2 weight chunk, v8:v9 accumulator.
__attribute__((noinline)) void MvRow1F16Madot(const _spe_fp16_ * vec,
                                              const _spe_fp16_ * weight,
                                              float *            sums,
                                              int64_t            k) {
    int64_t    chunks = k >> 6;
    int64_t    rem    = k & 63;
    const long vl64   = 64;
    const long vl32   = 32;
    __asm__ volatile(
        "vsetvli                t0, zero, e32, m1, tu, mu       \n\t"
        "vxor.vv                v8, v8, v8                      \n\t"
        "vxor.vv                v9, v9, v9                      \n\t"
        "beqz                   %[chunks], 2f                   \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "1:                                                     \n\t"
        "vle16.v                v4, (%[vec])                    \n\t"
        "addi                   %[vec], %[vec], 128             \n\t"
        "vle16.v                v2, (%[w])                      \n\t"
        "addi                   %[w], %[w], 128                 \n\t"
        "vfwmadot               v8, v4, v2, fp16                \n\t"
        "addi                   %[chunks], %[chunks], -1        \n\t"
        "bnez                   %[chunks], 1b                   \n\t"
        "2:                                                     \n\t"
        "beqz                   %[rem], 8f                      \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vxor.vv                v4, v4, v4                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v4, (%[vec])                    \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vxor.vv                v2, v2, v2                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v2, (%[w])                      \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vfwmadot               v8, v4, v2, fp16                \n\t"
        "8:                                                     \n\t"
        "vsetvli                zero, %[vl32], e32, m1, tu, mu  \n\t"
        "vslidedown.vi          v24, v9, 4                      \n\t"
        "vfadd.vv               v8, v8, v24                     \n\t"
        "vslidedown.vi          v24, v8, 9                      \n\t"
        "vfadd.vv               v8, v8, v24                     \n\t"
        "vslidedown.vi          v24, v8, 18                     \n\t"
        "vfadd.vv               v8, v8, v24                     \n\t"
        "vfmv.f.s               ft1, v8                         \n\t"
        "fsw                    ft1, 0(%[sums])                 \n\t"
        : [chunks] "+r"(chunks), [rem] "+r"(rem), [vec] "+r"(vec), [w] "+r"(weight)
        : [sums] "r"(sums), [vl64] "r"(vl64), [vl32] "r"(vl32)
        : "memory", "cc", "t0", "v2", "v4", "v8", "v9", "v24", "ft1");
}

template <typename T, size_t epilogue_type> float EpilogueValue(float value, void * epilogue) {
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE || epilogue_type == EPILOGUE_TYPE_MINMAXCLIP);
    if constexpr (epilogue_type == EPILOGUE_TYPE_MINMAXCLIP) {
        const auto * params   = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
        const float min_value = params == nullptr ? numeric_limits_min<T>() : params->parameters.MinMaxClip.f_min_value;
        const float max_value = params == nullptr ? numeric_limits_max<T>() : params->parameters.MinMaxClip.f_max_value;
        return std::min(std::max(value, min_value), max_value);
    }
    return value;
}

template <typename T, size_t rows, size_t epilogue_type>
void StoreMvResults(const float * sums, const T * bias, T * out, int64_t row, void * epilogue) {
    for (size_t r = 0; r < rows; ++r) {
        const float value = sums[r] + (bias == nullptr ? 0.0f : static_cast<float>(bias[row + r]));
        out[row + r]      = static_cast<T>(EpilogueValue<T, epilogue_type>(value, epilogue));
    }
}

// Intrinsic fallback for cores whose vector registers cannot hold the 8x8
// fp16 madot operands (VLEN < 1024). Plain widening-FMA row dot product.
void MvRowFallback(const _spe_fp16_ * vec, const _spe_fp16_ * weight, float * sums, int64_t k) {
    float  sum = 0.0f;
    size_t one = __riscv_vsetvl_e32m1(1);
    for (int64_t i = 0; i < k;) {
        const size_t       vl   = __riscv_vsetvl_e16m1(k - i);
        vfloat32m2_t       zero = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        const vfloat16m1_t v    = __riscv_vle16_v_f16m1(vec + i, vl);
        const vfloat16m1_t w    = __riscv_vle16_v_f16m1(weight + i, vl);
        zero                    = __riscv_vfwmacc_vv_f32m2(zero, v, w, vl);
        const vfloat32m1_t seed = __riscv_vfmv_v_f_f32m1(0.0f, one);
        const vfloat32m1_t red  = __riscv_vfredusum_vs_f32m2_f32m1(zero, seed, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(red);
        i += static_cast<int64_t>(vl);
    }
    sums[0] = sum;
}

template <size_t epilogue_type>
void SpeMvF16(const void * vec,
              const void * weight,
              const void * bias,
              void *       out,
              int64_t      k,
              int64_t      m,
              void *       epilogue) {
    const auto * input   = static_cast<const _spe_fp16_ *>(vec);
    const auto * weights = static_cast<const _spe_fp16_ *>(weight);
    const auto * biases  = static_cast<const _spe_fp16_ *>(bias);
    auto *       output  = static_cast<_spe_fp16_ *>(out);

    if (__riscv_vlenb() != 128) {
        for (int64_t row = 0; row < m; ++row) {
            float sums[1];
            MvRowFallback(input, weights + row * k, sums, k);
            StoreMvResults<_spe_fp16_, 1, epilogue_type>(sums, biases, output, row, epilogue);
        }
        return;
    }

    int64_t row = 0;
    for (; row + 8 <= m; row += 8) {
        float sums[8];
        MvRows8F16Madot(input, weights + row * k, sums, k);
        StoreMvResults<_spe_fp16_, 8, epilogue_type>(sums, biases, output, row, epilogue);
    }
    for (; row < m; ++row) {
        float sums[1];
        MvRow1F16Madot(input, weights + row * k, sums, k);
        StoreMvResults<_spe_fp16_, 1, epilogue_type>(sums, biases, output, row, epilogue);
    }
}

// ---------------------------------------------------------------------------
// nb=32 / kb=8 packed layout: weights arrive as [nc][kc][32][8] with
// nc = ceil(m/32) and kc = ceil(k/8), zero-padded on both tails. One m1
// load of the packed block is an 8x8 [row][k] tile, which is exactly the
// vfwmadot B operand for eight output rows, so the k tail of the broadcast
// vector segment (the A operand) needs no repacking: only A row 0 carries
// data and the accumulator pair's even register leaves the eight outputs in
// lanes 0..7 — no diagonal extraction at all.
// ---------------------------------------------------------------------------

// One 32-row block of the packed layout. Accumulates every k block into four
// accumulator pairs and stores lane 0..7 of each even register (eight fp32
// outputs apiece) to sums[0..31].
__attribute__((noinline)) void MvPacked32x8Block(const _spe_fp16_ * vec,
                                                 const _spe_fp16_ * packed,
                                                 float *            sums,
                                                 int64_t            k) {
    int64_t    full  = k >> 3;
    int64_t    rem   = k & 7;
    const long vl8   = 8;
    const long vl64  = 64;
    const long vl32e = 32;  // unused; kept symmetric with the group kernel
    (void) vl32e;
    __asm__ volatile(
        // Zero the accumulators and the A operand (per-register m1 self-xors;
        // a group-lmul self-xor is illegal on the A100).
        "vsetvli                t0, zero, e32, m1, tu, mu       \n\t"
        "vxor.vv                v8, v8, v8                      \n\t"
        "vxor.vv                v9, v9, v9                      \n\t"
        "vxor.vv                v10, v10, v10                   \n\t"
        "vxor.vv                v11, v11, v11                   \n\t"
        "vxor.vv                v12, v12, v12                   \n\t"
        "vxor.vv                v13, v13, v13                   \n\t"
        "vxor.vv                v14, v14, v14                   \n\t"
        "vxor.vv                v15, v15, v15                   \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vxor.vv                v4, v4, v4                      \n\t"
        "beqz                   %[full], 2f                     \n\t"
        "1:                                                     \n\t"
        // A row 0 := the 8-element vector segment. Rows 1..7 keep the
        // previous iteration's data: only C row 0 is consumed, so the stale
        // rows just waste madot lanes and never reach an output.
        "vsetvli                zero, %[vl8], e16, m1, tu, mu   \n\t"
        "vle16.v                v4, (%[vec])                    \n\t"
        "addi                   %[vec], %[vec], 16              \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vle16.v                v16, (%[pk])                    \n\t"
        "addi                   %[pk], %[pk], 128               \n\t"
        "vle16.v                v18, (%[pk])                    \n\t"
        "addi                   %[pk], %[pk], 128               \n\t"
        "vle16.v                v20, (%[pk])                    \n\t"
        "addi                   %[pk], %[pk], 128               \n\t"
        "vle16.v                v22, (%[pk])                    \n\t"
        "addi                   %[pk], %[pk], 128               \n\t"
        "vfwmadot               v8, v4, v16, fp16               \n\t"
        "vfwmadot               v10, v4, v18, fp16              \n\t"
        "vfwmadot               v12, v4, v20, fp16              \n\t"
        "vfwmadot               v14, v4, v22, fp16              \n\t"
        "addi                   %[full], %[full], -1            \n\t"
        "bnez                   %[full], 1b                     \n\t"
        "2:                                                     \n\t"
        // k tail: zero A first so lanes beyond k contribute nothing (the
        // packed weight tail is zero-padded by contract).
        "beqz                   %[rem], 8f                      \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vxor.vv                v4, v4, v4                      \n\t"
        "vsetvli                zero, %[rem], e16, m1, tu, mu   \n\t"
        "vle16.v                v4, (%[vec])                    \n\t"
        "vsetvli                zero, %[vl64], e16, m1, tu, mu  \n\t"
        "vle16.v                v16, (%[pk])                    \n\t"
        "addi                   %[pk], %[pk], 128               \n\t"
        "vle16.v                v18, (%[pk])                    \n\t"
        "addi                   %[pk], %[pk], 128               \n\t"
        "vle16.v                v20, (%[pk])                    \n\t"
        "addi                   %[pk], %[pk], 128               \n\t"
        "vle16.v                v22, (%[pk])                    \n\t"
        "vfwmadot               v8, v4, v16, fp16               \n\t"
        "vfwmadot               v10, v4, v18, fp16              \n\t"
        "vfwmadot               v12, v4, v20, fp16              \n\t"
        "vfwmadot               v14, v4, v22, fp16              \n\t"
        "8:                                                     \n\t"
        // Lane 0..7 of each even register is one group of eight outputs.
        "vsetvli                zero, %[vl8], e32, m1, tu, mu   \n\t"
        "vse32.v                v8, (%[sums])                   \n\t"
        "addi                   %[sums], %[sums], 32            \n\t"
        "vse32.v                v10, (%[sums])                  \n\t"
        "addi                   %[sums], %[sums], 32            \n\t"
        "vse32.v                v12, (%[sums])                  \n\t"
        "addi                   %[sums], %[sums], 32            \n\t"
        "vse32.v                v14, (%[sums])                  \n\t"
        : [full] "+r"(full), [rem] "+r"(rem), [vec] "+r"(vec), [pk] "+r"(packed), [sums] "+r"(sums)
        : [vl8] "r"(vl8), [vl64] "r"(vl64)
        : "memory", "cc", "t0", "v4", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v16", "v18", "v20",
          "v22");
}

// Vectorised bias + clip + fp16 store for one 32-row block: one pass over
// sums[0..rows) in fp32, then a single narrowing store.
//
// noinline is load-bearing: the RVV intrinsics below track vtype/vl lazily,
// and GCC only re-emits the vsetvli state at a function boundary. Leaving
// this inlined after MvPacked32x8Block's inline asm (which leaves e32 m1
// vl=8 in the CSR) desyncs that tracking and miscompiles the loads.
template <size_t epilogue_type>
__attribute__((noinline)) void StorePacked32Results(const float *      sums,
                                                    const _spe_fp16_ * bias,
                                                    _spe_fp16_ *       out,
                                                    int64_t            row,
                                                    int64_t            rows,
                                                    void *             epilogue) {
    const size_t vl  = __riscv_vsetvl_e32m2(static_cast<size_t>(rows < 32 ? rows : 32));
    vfloat32m2_t acc = __riscv_vle32_v_f32m2(sums, vl);
    if (bias != nullptr) {
        const size_t vhb = __riscv_vsetvl_e16m1(vl);
        vfloat16m1_t b   = __riscv_vle16_v_f16m1(bias + row, vhb);
        vfloat32m2_t bw  = __riscv_vfwcvt_f_f_v_f32m2(b, vhb);
        acc              = __riscv_vfadd_vv_f32m2(acc, bw, vl);
    }
    if constexpr (epilogue_type == EPILOGUE_TYPE_MINMAXCLIP) {
        const auto * params = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
        const float  min_value =
            params == nullptr ? numeric_limits_min<_spe_fp16_>() : params->parameters.MinMaxClip.f_min_value;
        const float max_value =
            params == nullptr ? numeric_limits_max<_spe_fp16_>() : params->parameters.MinMaxClip.f_max_value;
        acc = __riscv_vfmax_vf_f32m2(acc, min_value, vl);
        acc = __riscv_vfmin_vf_f32m2(acc, max_value, vl);
    }
    const vfloat16m1_t h = __riscv_vfncvt_f_f_w_f16m1(acc, vl);
    __riscv_vse16_v_f16m1(out + row, h, vl);
}

// Scalar fallback over the packed layout (VLEN < 1024 workers).
template <size_t epilogue_type>
void SpeMvF16PackedScalar(const _spe_fp16_ * vec,
                          const _spe_fp16_ * packed,
                          const _spe_fp16_ * bias,
                          _spe_fp16_ *       out,
                          int64_t            k,
                          int64_t            m,
                          void *             epilogue) {
    const int64_t kceil = (k + 7) >> 3;
    for (int64_t r = 0; r < m; ++r) {
        const _spe_fp16_ * rowp = packed + (r >> 5) * kceil * 256 + (r & 31) * 8;
        float              acc  = 0.0f;
        for (int64_t kc = 0; kc < kceil; ++kc) {
            for (int64_t kk = 0; kk < 8; ++kk) {
                const int64_t idx = kc * 8 + kk;
                acc += (idx < k ? static_cast<float>(vec[idx]) : 0.0f) * static_cast<float>(rowp[kc * 256 + kk]);
            }
        }
        const float value = acc + (bias == nullptr ? 0.0f : static_cast<float>(bias[r]));
        out[r]            = static_cast<_spe_fp16_>(EpilogueValue<_spe_fp16_, epilogue_type>(value, epilogue));
    }
}

template <size_t epilogue_type>
void SpeMvF16Packed(const void * vec,
                    const void * weight,
                    const void * bias,
                    void *       out,
                    int64_t      k,
                    int64_t      m,
                    void *       epilogue) {
    const auto * input  = static_cast<const _spe_fp16_ *>(vec);
    const auto * packed = static_cast<const _spe_fp16_ *>(weight);
    const auto * biases = static_cast<const _spe_fp16_ *>(bias);
    auto *       output = static_cast<_spe_fp16_ *>(out);

    if (__riscv_vlenb() != 128) {
        SpeMvF16PackedScalar<epilogue_type>(input, packed, biases, output, k, m, epilogue);
        return;
    }

    const int64_t kceil = (k + 7) >> 3;
    const int64_t nc    = (m + 31) >> 5;
    for (int64_t nb = 0; nb < nc; ++nb) {
        float sums[32];
        MvPacked32x8Block(input, packed + nb * kceil * 256, sums, k);
        const int64_t row  = nb * 32;
        const int64_t rows = (m - row) < 32 ? (m - row) : 32;
        StorePacked32Results<epilogue_type>(sums, biases, output, row, rows, epilogue);
    }
}

constexpr int kInt8NB = 32;
constexpr int kInt8KB = 16;

// Join the 8 live lanes from each of the four accumulators before widening.
// Only the last K tile needs zero padding in the input register.
inline vint32m2_t DotInt8Panel(const int8_t * x, const int8_t * w, int64_t k) {
    constexpr int lanes = kInt8NB / 4;
    vint32m2_t    dot;
    __asm__ volatile(
        "vsetvli             t0, zero, e32, m2, ta, ma         \n\t"
        "vmv.v.i             v8, 0                             \n\t"
        "vmv.v.i             v10, 0                            \n\t"
        "vmv.v.i             v12, 0                            \n\t"
        "vmv.v.i             v14, 0                            \n\t"
        "vsetvli             t0, zero, e8, m1, tu, mu          \n\t"
        "1:                                                    \n\t"
        "li                  t1, %[kb]                         \n\t"
        "bge                 %[k], t1, 2f                      \n\t"
        "mv                  t1, %[k]                          \n\t"
        "vmv.v.i             v0, 0                             \n\t"

        "2:                                                    \n\t"
        "vsetvli             zero, t1, e8, m1, tu, mu          \n\t"
        "vle8.v              v0, (%[x])                        \n\t"
        "add                 %[x], %[x], t1                    \n\t"

        "vsetvli             t0, zero, e8, m1, tu, mu          \n\t"
        "vl4re8.v            v4, (%[w])                        \n\t"
        "addi                %[w], %[w], %[panel]              \n\t"

        "smt.vmadot          v8, v0, v4, i8                    \n\t"
        "smt.vmadot          v10, v0, v5, i8                   \n\t"
        "smt.vmadot          v12, v0, v6, i8                   \n\t"
        "smt.vmadot          v14, v0, v7, i8                   \n\t"

        "sub                 %[k], %[k], t1                    \n\t"
        "bnez                %[k], 1b                          \n\t"

        "vsetvli             t0, zero, e32, m2, ta, ma         \n\t"
        "vmv2r.v             %[dot], v8                        \n\t"
        "vslideup.vi         %[dot], v10, %[q1]                \n\t"
        "vslideup.vi         %[dot], v12, %[q2]                \n\t"
        "vslideup.vi         %[dot], v14, %[q3]                \n\t"
        : [dot] "=&vr"(dot), [x] "+&r"(x), [w] "+&r"(w), [k] "+&r"(k)
        : [kb] "i"(kInt8KB), [panel] "i"(kInt8NB * kInt8KB), [q1] "i"(lanes), [q2] "i"(2 * lanes), [q3] "i"(3 * lanes)
        : "memory", "t0", "t1", "v0", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
    return dot;
}

}  // namespace

template <>
void spe_mv_v2<Panel<const _spe_fp16_, 1, 1>, _spe_fp16_, EPILOGUE_TYPE_NONE>(Panel<const _spe_fp16_, 1, 1> vec,
                                                                              Panel<const _spe_fp16_, 1, 1> weight,
                                                                              const _spe_fp16_ *            bias,
                                                                              _spe_fp16_ *                  out,
                                                                              int64_t                       k,
                                                                              int64_t                       m,
                                                                              void *                        epilogue) {
    SpeMvF16<EPILOGUE_TYPE_NONE>(vec.data(), weight.data(), bias, out, k, m, epilogue);
}

template <>
void spe_mv_v2<Panel<const _spe_fp16_, 1, 1>, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>(
    Panel<const _spe_fp16_, 1, 1> vec,
    Panel<const _spe_fp16_, 1, 1> weight,
    const _spe_fp16_ *            bias,
    _spe_fp16_ *                  out,
    int64_t                       k,
    int64_t                       m,
    void *                        epilogue) {
    SpeMvF16<EPILOGUE_TYPE_MINMAXCLIP>(vec.data(), weight.data(), bias, out, k, m, epilogue);
}

template <>
void spe_mv_v2<Panel<const _spe_fp16_, 32, 8>, _spe_fp16_, EPILOGUE_TYPE_NONE>(Panel<const _spe_fp16_, 1, 1>  vec,
                                                                               Panel<const _spe_fp16_, 32, 8> weight,
                                                                               const _spe_fp16_ *             bias,
                                                                               _spe_fp16_ *                   out,
                                                                               int64_t                        k,
                                                                               int64_t                        m,
                                                                               void * epilogue) {
    SpeMvF16Packed<EPILOGUE_TYPE_NONE>(vec.data(), weight.data(), bias, out, k, m, epilogue);
}

template <>
void spe_mv_v2<Panel<const _spe_fp16_, 32, 8>, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>(
    Panel<const _spe_fp16_, 1, 1>  vec,
    Panel<const _spe_fp16_, 32, 8> weight,
    const _spe_fp16_ *             bias,
    _spe_fp16_ *                   out,
    int64_t                        k,
    int64_t                        m,
    void *                         epilogue) {
    SpeMvF16Packed<EPILOGUE_TYPE_MINMAXCLIP>(vec.data(), weight.data(), bias, out, k, m, epilogue);
}

template <class W, class Out, size_t epilogue_type>
void spe_mv_v2(ConstPackedPtr<typename W::raw_elem_t, Tile2D<1, 1>> vec_view,
               W                                                    weight_view,
               const MvBias<W> *                                    bias,
               Out *                                                out,
               int64_t                                              k,
               int64_t                                              m,
               void *                                               epilogue) {
    using Lhs           = typename W::raw_elem_t;
    using Rhs           = Lhs;
    constexpr size_t nb = W::logical_tile_r, kb = W::logical_tile_c;
    constexpr bool   perm_inner = !spekernel::is_row_major_tile<W>;
    const auto *     vec        = vec_view.data();
    const auto *     weight     = weight_view.data();
    static_assert(std::is_same_v<Lhs, int8_t> && std::is_same_v<Rhs, int8_t>);
    static_assert(nb == kInt8NB && kb == kInt8KB && !perm_inner);
    if (m <= 0) {
        return;
    }
    static_assert(detail::kMvDotChunk % kInt8KB == 0);
    const auto &  p   = detail::MvQuantParams(epilogue).parameters;
    const auto *  x   = static_cast<const int8_t *>(vec);
    const auto *  w   = static_cast<const int8_t *>(weight);
    const auto *  b   = bias ? static_cast<const float *>(bias) : p.AddBias.bias;
    const int64_t row = p.MMT4D.rows_sum ? p.MMT4D.rows_sum[0] : 0;
    const auto    kc  = (k + kInt8KB - 1) / kInt8KB;
    for (int64_t j = 0; j < m; j += kInt8NB) {
        const auto vl  = static_cast<size_t>(std::min<int64_t>(kInt8NB, m - j));
        auto       sum = __riscv_vmv_v_x_i64m4(row, vl);
        for (int64_t i = 0; i < k;) {
            const auto length = std::min(k - i, detail::kMvDotChunk);
            const auto dot    = DotInt8Panel(x + i, w + j * kc * kInt8KB + i * kInt8NB, length);
            sum               = __riscv_vwadd_wv_i64m4(sum, dot, vl);
            i += length;
        }
        if (p.MMT4D.cols_sum) {
            sum = __riscv_vwadd_wv_i64m4(sum, __riscv_vle32_v_i32m2(p.MMT4D.cols_sum + j, vl), vl);
        }
        // Round the product to FP32 before adding bias, including at INT8 ties.
        const auto scale = __riscv_vle32_v_f32m2(p.ReQuantAndDeQuant.scale + j, vl);
        auto       value = __riscv_vfmul_vv_f32m2(__riscv_vfncvt_f_x_w_f32m2(sum, vl), scale, vl);
        if (b) {
            value = __riscv_vfadd_vv_f32m2(value, __riscv_vle32_v_f32m2(b + j, vl), vl);
        }
        auto * dst = static_cast<Out *>(out) + j;
        if constexpr (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
            static_assert(std::is_same_v<Out, int8_t>);
            const auto  zp = p.ReQuantAndDeQuant.zero_point;
            const float lo = static_cast<float>(std::clamp(p.MinMaxClip.min_value, -128, 127)) - zp;
            const float hi = static_cast<float>(std::clamp(p.MinMaxClip.max_value, -128, 127)) - zp;
            // Clip in the unshifted domain to saturate infinities before conversion.
            value          = __riscv_vfmerge_vfm_f32m2(value, 0.f, __riscv_vmfne_vv_f32m2_b16(value, value, vl), vl);
            value          = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(value, lo, vl), hi, vl);
            auto q         = __riscv_vadd_vx_i32m2(__riscv_vfcvt_x_f_v_i32m2(value, vl), zp, vl);
            __riscv_vse8_v_i8mf2(dst, __riscv_vncvt_x_x_w_i8mf2(__riscv_vncvt_x_x_w_i16m1(q, vl), vl), vl);
        } else {
            static_assert(epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
            const float lo = p.MinMaxClip.f_min_value, hi = p.MinMaxClip.f_max_value;
            // Ordered comparisons preserve NaN exactly as the scalar clamp does.
            value = __riscv_vfmerge_vfm_f32m2(value, lo, __riscv_vmflt_vf_f32m2_b16(value, lo, vl), vl);
            value = __riscv_vfmerge_vfm_f32m2(value, hi, __riscv_vmfgt_vf_f32m2_b16(value, hi, vl), vl);
            if constexpr (std::is_same_v<Out, float>) {
                __riscv_vse32_v_f32m2(dst, value, vl);
            } else {
                __riscv_vse16_v_f16m1(dst, __riscv_vfncvt_f_f_w_f16m1(value, vl), vl);
            }
        }
    }
}

}  // namespace mlir::speir::spekernel_ext::ime2

SPE_MV_INT8_INSTANCES(SPE_MV_INSTANTIATE_INT8, ime2, 32, 16)

#endif  // defined(__riscv)
