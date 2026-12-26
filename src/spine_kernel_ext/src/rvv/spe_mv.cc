// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

inline float Reduce(vfloat32m2_t value, size_t vl) {
    const size_t       one  = __riscv_vsetvl_e32m1(1);
    vfloat32m1_t       zero = __riscv_vfmv_v_f_f32m1(0.0f, one);
    const vfloat32m1_t sum  = __riscv_vfredusum_vs_f32m2_f32m1(value, zero, vl);
    return __riscv_vfmv_f_s_f32m1_f32(sum);
}

template <size_t rows>
void MvRowsF32(const float * vec, const float * weight, const float * bias, float * out, int64_t k, int64_t row) {
    float sums[rows]{};
    for (int64_t i = 0; i < k;) {
        const size_t       vl    = __riscv_vsetvl_e32m2(k - i);
        const vfloat32m2_t input = __riscv_vle32_v_f32m2(vec + i, vl);
        vfloat32m2_t       acc0  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc1  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc2  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc3  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc4  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc5  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc6  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc7  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        acc0 = __riscv_vfmacc_vv_f32m2(acc0, input, __riscv_vle32_v_f32m2(weight + row * k + i, vl), vl);
        if constexpr (rows > 1) {
            acc1 = __riscv_vfmacc_vv_f32m2(acc1, input, __riscv_vle32_v_f32m2(weight + (row + 1) * k + i, vl), vl);
        }
        if constexpr (rows > 2) {
            acc2 = __riscv_vfmacc_vv_f32m2(acc2, input, __riscv_vle32_v_f32m2(weight + (row + 2) * k + i, vl), vl);
        }
        if constexpr (rows > 3) {
            acc3 = __riscv_vfmacc_vv_f32m2(acc3, input, __riscv_vle32_v_f32m2(weight + (row + 3) * k + i, vl), vl);
        }
        if constexpr (rows > 4) {
            acc4 = __riscv_vfmacc_vv_f32m2(acc4, input, __riscv_vle32_v_f32m2(weight + (row + 4) * k + i, vl), vl);
        }
        if constexpr (rows > 5) {
            acc5 = __riscv_vfmacc_vv_f32m2(acc5, input, __riscv_vle32_v_f32m2(weight + (row + 5) * k + i, vl), vl);
        }
        if constexpr (rows > 6) {
            acc6 = __riscv_vfmacc_vv_f32m2(acc6, input, __riscv_vle32_v_f32m2(weight + (row + 6) * k + i, vl), vl);
        }
        if constexpr (rows > 7) {
            acc7 = __riscv_vfmacc_vv_f32m2(acc7, input, __riscv_vle32_v_f32m2(weight + (row + 7) * k + i, vl), vl);
        }
        sums[0] += Reduce(acc0, vl);
        if constexpr (rows > 1) {
            sums[1] += Reduce(acc1, vl);
        }
        if constexpr (rows > 2) {
            sums[2] += Reduce(acc2, vl);
        }
        if constexpr (rows > 3) {
            sums[3] += Reduce(acc3, vl);
        }
        if constexpr (rows > 4) {
            sums[4] += Reduce(acc4, vl);
        }
        if constexpr (rows > 5) {
            sums[5] += Reduce(acc5, vl);
        }
        if constexpr (rows > 6) {
            sums[6] += Reduce(acc6, vl);
        }
        if constexpr (rows > 7) {
            sums[7] += Reduce(acc7, vl);
        }
        i += static_cast<int64_t>(vl);
    }
    for (size_t r = 0; r < rows; ++r) {
        out[row + r] = sums[r] + (bias == nullptr ? 0.0f : bias[row + r]);
    }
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

template <size_t rows, size_t epilogue_type>
void MvRowsF16(const _spe_fp16_ * vec,
               const _spe_fp16_ * weight,
               const _spe_fp16_ * bias,
               _spe_fp16_ *       out,
               int64_t            k,
               int64_t            row,
               void *             epilogue) {
    float sums[rows]{};
    for (int64_t i = 0; i < k;) {
        const size_t       vl    = __riscv_vsetvl_e16m1(k - i);
        const vfloat16m1_t input = __riscv_vle16_v_f16m1(vec + i, vl);
        vfloat32m2_t       acc0  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc1  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc2  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc3  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc4  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc5  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc6  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        vfloat32m2_t       acc7  = __riscv_vfmv_v_f_f32m2(0.0f, vl);
        acc0 = __riscv_vfwmacc_vv_f32m2(acc0, input, __riscv_vle16_v_f16m1(weight + row * k + i, vl), vl);
        if constexpr (rows > 1) {
            acc1 = __riscv_vfwmacc_vv_f32m2(acc1, input, __riscv_vle16_v_f16m1(weight + (row + 1) * k + i, vl), vl);
        }
        if constexpr (rows > 2) {
            acc2 = __riscv_vfwmacc_vv_f32m2(acc2, input, __riscv_vle16_v_f16m1(weight + (row + 2) * k + i, vl), vl);
        }
        if constexpr (rows > 3) {
            acc3 = __riscv_vfwmacc_vv_f32m2(acc3, input, __riscv_vle16_v_f16m1(weight + (row + 3) * k + i, vl), vl);
        }
        if constexpr (rows > 4) {
            acc4 = __riscv_vfwmacc_vv_f32m2(acc4, input, __riscv_vle16_v_f16m1(weight + (row + 4) * k + i, vl), vl);
        }
        if constexpr (rows > 5) {
            acc5 = __riscv_vfwmacc_vv_f32m2(acc5, input, __riscv_vle16_v_f16m1(weight + (row + 5) * k + i, vl), vl);
        }
        if constexpr (rows > 6) {
            acc6 = __riscv_vfwmacc_vv_f32m2(acc6, input, __riscv_vle16_v_f16m1(weight + (row + 6) * k + i, vl), vl);
        }
        if constexpr (rows > 7) {
            acc7 = __riscv_vfwmacc_vv_f32m2(acc7, input, __riscv_vle16_v_f16m1(weight + (row + 7) * k + i, vl), vl);
        }
        sums[0] += Reduce(acc0, vl);
        if constexpr (rows > 1) {
            sums[1] += Reduce(acc1, vl);
        }
        if constexpr (rows > 2) {
            sums[2] += Reduce(acc2, vl);
        }
        if constexpr (rows > 3) {
            sums[3] += Reduce(acc3, vl);
        }
        if constexpr (rows > 4) {
            sums[4] += Reduce(acc4, vl);
        }
        if constexpr (rows > 5) {
            sums[5] += Reduce(acc5, vl);
        }
        if constexpr (rows > 6) {
            sums[6] += Reduce(acc6, vl);
        }
        if constexpr (rows > 7) {
            sums[7] += Reduce(acc7, vl);
        }
        i += static_cast<int64_t>(vl);
    }
    for (size_t r = 0; r < rows; ++r) {
        const float value = sums[r] + (bias == nullptr ? 0.0f : static_cast<float>(bias[row + r]));
        out[row + r]      = static_cast<_spe_fp16_>(EpilogueValue<_spe_fp16_, epilogue_type>(value, epilogue));
    }
}

#if defined(__riscv)

// The small-K path keeps four output accumulators live while the input vector
// is loaded once per K chunk. Weight loads are intentionally interleaved with
// the four FMAs to avoid a load/use dependency chain in the generated loop.
__attribute__((noinline)) void MvRows4F32AsmSingle(const float * vec, const float * weight, float * sums, int64_t k) {
    float zero = 0.0f;
    auto  w0   = weight;
    auto  w1   = weight + k;
    auto  w2   = weight + 2 * k;
    auto  w3   = weight + 3 * k;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v8, %[zero]\n\t"
        "vfmv.v.f v10, %[zero]\n\t"
        "vfmv.v.f v12, %[zero]\n\t"
        "vfmv.v.f v14, %[zero]\n\t"
        "vsetvli t0, %[count], e32, m2, tu, mu\n\t"
        "vle32.v v0, (%[vec])\n\t"
        "vle32.v v2, (%[w0])\n\t"
        "vfmacc.vv v8, v0, v2\n\t"
        "vle32.v v2, (%[w1])\n\t"
        "vfmacc.vv v10, v0, v2\n\t"
        "vle32.v v2, (%[w2])\n\t"
        "vfmacc.vv v12, v0, v2\n\t"
        "vle32.v v2, (%[w3])\n\t"
        "vfmacc.vv v14, v0, v2\n\t"
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v8, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 0(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v10, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 4(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v12, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 8(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v14, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 12(%[sums])\n\t"
        :
        : [count] "r"(k), [vec] "r"(vec), [w0] "r"(w0), [w1] "r"(w1), [w2] "r"(w2), [w3] "r"(w3), [zero] "f"(zero),
          [sums] "r"(sums)
        : "memory", "cc", "t0", "ft0");
}

__attribute__((noinline)) void MvRows4F16AsmSingle(const _spe_fp16_ * vec,
                                                   const _spe_fp16_ * weight,
                                                   float *            sums,
                                                   int64_t            k) {
    float zero = 0.0f;
    auto  w0   = weight;
    auto  w1   = weight + k;
    auto  w2   = weight + 2 * k;
    auto  w3   = weight + 3 * k;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v8, %[zero]\n\t"
        "vfmv.v.f v10, %[zero]\n\t"
        "vfmv.v.f v12, %[zero]\n\t"
        "vfmv.v.f v14, %[zero]\n\t"
        "vsetvli t0, %[count], e16, m1, tu, mu\n\t"
        "vle16.v v0, (%[vec])\n\t"
        "vle16.v v2, (%[w0])\n\t"
        "vfwmacc.vv v8, v0, v2\n\t"
        "vle16.v v2, (%[w1])\n\t"
        "vfwmacc.vv v10, v0, v2\n\t"
        "vle16.v v2, (%[w2])\n\t"
        "vfwmacc.vv v12, v0, v2\n\t"
        "vle16.v v2, (%[w3])\n\t"
        "vfwmacc.vv v14, v0, v2\n\t"
        "slli t1, t0, 1\n\t"
        "sub %[count], %[count], t0\n\t"
        "beqz %[count], 1f\n\t"
        "add %[vec], %[vec], t1\n\t"
        "add %[w0], %[w0], t1\n\t"
        "add %[w1], %[w1], t1\n\t"
        "add %[w2], %[w2], t1\n\t"
        "add %[w3], %[w3], t1\n\t"
        "vsetvli t0, %[count], e16, m1, tu, mu\n\t"
        "vle16.v v0, (%[vec])\n\t"
        "vle16.v v2, (%[w0])\n\t"
        "vfwmacc.vv v8, v0, v2\n\t"
        "vle16.v v2, (%[w1])\n\t"
        "vfwmacc.vv v10, v0, v2\n\t"
        "vle16.v v2, (%[w2])\n\t"
        "vfwmacc.vv v12, v0, v2\n\t"
        "vle16.v v2, (%[w3])\n\t"
        "vfwmacc.vv v14, v0, v2\n\t"
        "1:\n\t"
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v8, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 0(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v10, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 4(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v12, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 8(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v14, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 12(%[sums])\n\t"
        : [count] "+r"(k), [vec] "+r"(vec), [w0] "+r"(w0), [w1] "+r"(w1), [w2] "+r"(w2), [w3] "+r"(w3)
        : [zero] "f"(zero), [sums] "r"(sums)
        : "memory", "cc", "t0", "t1", "ft0");
}

__attribute__((noinline)) void MvRows4F32Asm(const float * vec, const float * weight, float * sums, int64_t k) {
    float zero = 0.0f;
    auto  w0   = weight;
    auto  w1   = weight + k;
    auto  w2   = weight + 2 * k;
    auto  w3   = weight + 3 * k;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v8, %[zero]\n\t"
        "vfmv.v.f v10, %[zero]\n\t"
        "vfmv.v.f v12, %[zero]\n\t"
        "vfmv.v.f v14, %[zero]\n\t"
        "1:\n\t"
        "vsetvli t0, %[count], e32, m2, tu, mu\n\t"
        "vle32.v v0, (%[vec])\n\t"
        "vle32.v v2, (%[w0])\n\t"
        "vfmacc.vv v8, v0, v2\n\t"
        "vle32.v v2, (%[w1])\n\t"
        "vfmacc.vv v10, v0, v2\n\t"
        "vle32.v v2, (%[w2])\n\t"
        "vfmacc.vv v12, v0, v2\n\t"
        "vle32.v v2, (%[w3])\n\t"
        "vfmacc.vv v14, v0, v2\n\t"
        "slli t1, t0, 2\n\t"
        "sub %[count], %[count], t0\n\t"
        "add %[vec], %[vec], t1\n\t"
        "add %[w0], %[w0], t1\n\t"
        "add %[w1], %[w1], t1\n\t"
        "add %[w2], %[w2], t1\n\t"
        "add %[w3], %[w3], t1\n\t"
        "bnez %[count], 1b\n\t"
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v8, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 0(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v10, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 4(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v12, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 8(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v14, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 12(%[sums])\n\t"
        : [count] "+r"(k), [vec] "+r"(vec), [w0] "+r"(w0), [w1] "+r"(w1), [w2] "+r"(w2), [w3] "+r"(w3)
        : [zero] "f"(zero), [sums] "r"(sums)
        : "memory", "cc", "t0", "t1", "ft0");
}

__attribute__((noinline)) void MvRows4F16Asm(const _spe_fp16_ * vec,
                                             const _spe_fp16_ * weight,
                                             float *            sums,
                                             int64_t            k) {
    float zero = 0.0f;
    auto  w0   = weight;
    auto  w1   = weight + k;
    auto  w2   = weight + 2 * k;
    auto  w3   = weight + 3 * k;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v8, %[zero]\n\t"
        "vfmv.v.f v10, %[zero]\n\t"
        "vfmv.v.f v12, %[zero]\n\t"
        "vfmv.v.f v14, %[zero]\n\t"
        "1:\n\t"
        "vsetvli t0, %[count], e16, m1, tu, mu\n\t"
        "vle16.v v0, (%[vec])\n\t"
        "vle16.v v2, (%[w0])\n\t"
        "vfwmacc.vv v8, v0, v2\n\t"
        "vle16.v v2, (%[w1])\n\t"
        "vfwmacc.vv v10, v0, v2\n\t"
        "vle16.v v2, (%[w2])\n\t"
        "vfwmacc.vv v12, v0, v2\n\t"
        "vle16.v v2, (%[w3])\n\t"
        "vfwmacc.vv v14, v0, v2\n\t"
        "slli t1, t0, 1\n\t"
        "sub %[count], %[count], t0\n\t"
        "add %[vec], %[vec], t1\n\t"
        "add %[w0], %[w0], t1\n\t"
        "add %[w1], %[w1], t1\n\t"
        "add %[w2], %[w2], t1\n\t"
        "add %[w3], %[w3], t1\n\t"
        "bnez %[count], 1b\n\t"
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v8, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 0(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v10, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 4(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v12, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 8(%[sums])\n\t"
        "vfmv.v.f v16, %[zero]\n\t"
        "vfredusum.vs v16, v14, v16\n\t"
        "vfmv.f.s ft0, v16\n\t"
        "fsw ft0, 12(%[sums])\n\t"
        : [count] "+r"(k), [vec] "+r"(vec), [w0] "+r"(w0), [w1] "+r"(w1), [w2] "+r"(w2), [w3] "+r"(w3)
        : [zero] "f"(zero), [sums] "r"(sums)
        : "memory", "cc", "t0", "t1", "ft0");
}

__attribute__((noinline)) void MvRows1F32Asm(const float * vec, const float * weight, float * sums, int64_t k) {
    float zero = 0.0f;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v8, %[zero]\n\t"
        "1:\n\t"
        "vsetvli t0, %[count], e32, m2, tu, mu\n\t"
        "vle32.v v0, (%[vec])\n\t"
        "vle32.v v2, (%[weight])\n\t"
        "vfmacc.vv v8, v0, v2\n\t"
        "slli t1, t0, 2\n\t"
        "sub %[count], %[count], t0\n\t"
        "add %[vec], %[vec], t1\n\t"
        "add %[weight], %[weight], t1\n\t"
        "bnez %[count], 1b\n\t"
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v10, %[zero]\n\t"
        "vfredusum.vs v10, v8, v10\n\t"
        "vfmv.f.s ft0, v10\n\t"
        "fsw ft0, 0(%[sums])\n\t"
        : [count] "+r"(k), [vec] "+r"(vec), [weight] "+r"(weight)
        : [zero] "f"(zero), [sums] "r"(sums)
        : "memory", "cc", "t0", "t1", "ft0");
}

__attribute__((noinline)) void MvRows1F16Asm(const _spe_fp16_ * vec,
                                             const _spe_fp16_ * weight,
                                             float *            sums,
                                             int64_t            k) {
    float zero = 0.0f;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v8, %[zero]\n\t"
        "1:\n\t"
        "vsetvli t0, %[count], e16, m1, tu, mu\n\t"
        "vle16.v v0, (%[vec])\n\t"
        "vle16.v v2, (%[weight])\n\t"
        "vfwmacc.vv v8, v0, v2\n\t"
        "slli t1, t0, 1\n\t"
        "sub %[count], %[count], t0\n\t"
        "add %[vec], %[vec], t1\n\t"
        "add %[weight], %[weight], t1\n\t"
        "bnez %[count], 1b\n\t"
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v10, %[zero]\n\t"
        "vfredusum.vs v10, v8, v10\n\t"
        "vfmv.f.s ft0, v10\n\t"
        "fsw ft0, 0(%[sums])\n\t"
        : [count] "+r"(k), [vec] "+r"(vec), [weight] "+r"(weight)
        : [zero] "f"(zero), [sums] "r"(sums)
        : "memory", "cc", "t0", "t1", "ft0");
}

__attribute__((noinline)) void MvRows8F32Asm(const float * vec, const float * weight, float * sums, int64_t k) {
    float zero = 0.0f;
    auto  w0   = weight;
    auto  w1   = weight + k;
    auto  w2   = weight + 2 * k;
    auto  w3   = weight + 3 * k;
    auto  w4   = weight + 4 * k;
    auto  w5   = weight + 5 * k;
    auto  w6   = weight + 6 * k;
    auto  w7   = weight + 7 * k;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v8, %[zero]\n\t"
        "vfmv.v.f v10, %[zero]\n\t"
        "vfmv.v.f v12, %[zero]\n\t"
        "vfmv.v.f v14, %[zero]\n\t"
        "vfmv.v.f v18, %[zero]\n\t"
        "vfmv.v.f v20, %[zero]\n\t"
        "vfmv.v.f v22, %[zero]\n\t"
        "vfmv.v.f v24, %[zero]\n\t"
        "1:\n\t"
        "vsetvli t0, %[count], e32, m2, tu, mu\n\t"
        "vle32.v v0, (%[vec])\n\t"
        "vle32.v v2, (%[w0])\n\t"
        "vfmacc.vv v8, v0, v2\n\t"
        "vle32.v v2, (%[w1])\n\t"
        "vfmacc.vv v10, v0, v2\n\t"
        "vle32.v v2, (%[w2])\n\t"
        "vfmacc.vv v12, v0, v2\n\t"
        "vle32.v v2, (%[w3])\n\t"
        "vfmacc.vv v14, v0, v2\n\t"
        "vle32.v v2, (%[w4])\n\t"
        "vfmacc.vv v18, v0, v2\n\t"
        "vle32.v v2, (%[w5])\n\t"
        "vfmacc.vv v20, v0, v2\n\t"
        "vle32.v v2, (%[w6])\n\t"
        "vfmacc.vv v22, v0, v2\n\t"
        "vle32.v v2, (%[w7])\n\t"
        "vfmacc.vv v24, v0, v2\n\t"
        "slli t1, t0, 2\n\t"
        "sub %[count], %[count], t0\n\t"
        "add %[vec], %[vec], t1\n\t"
        "add %[w0], %[w0], t1\n\t"
        "add %[w1], %[w1], t1\n\t"
        "add %[w2], %[w2], t1\n\t"
        "add %[w3], %[w3], t1\n\t"
        "add %[w4], %[w4], t1\n\t"
        "add %[w5], %[w5], t1\n\t"
        "add %[w6], %[w6], t1\n\t"
        "add %[w7], %[w7], t1\n\t"
        "bnez %[count], 1b\n\t"
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v8, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 0(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v10, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 4(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v12, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 8(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v14, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 12(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v18, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 16(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v20, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 20(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v22, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 24(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v24, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 28(%[sums])\n\t"
        : [count] "+r"(k), [vec] "+r"(vec), [w0] "+r"(w0), [w1] "+r"(w1), [w2] "+r"(w2), [w3] "+r"(w3), [w4] "+r"(w4),
          [w5] "+r"(w5), [w6] "+r"(w6), [w7] "+r"(w7)
        : [zero] "f"(zero), [sums] "r"(sums)
        : "memory", "cc", "t0", "t1", "ft0");
}

__attribute__((noinline)) void MvRows8F16Asm(const _spe_fp16_ * vec,
                                             const _spe_fp16_ * weight,
                                             float *            sums,
                                             int64_t            k) {
    float zero = 0.0f;
    auto  w0   = weight;
    auto  w1   = weight + k;
    auto  w2   = weight + 2 * k;
    auto  w3   = weight + 3 * k;
    auto  w4   = weight + 4 * k;
    auto  w5   = weight + 5 * k;
    auto  w6   = weight + 6 * k;
    auto  w7   = weight + 7 * k;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v8, %[zero]\n\t"
        "vfmv.v.f v10, %[zero]\n\t"
        "vfmv.v.f v12, %[zero]\n\t"
        "vfmv.v.f v14, %[zero]\n\t"
        "vfmv.v.f v18, %[zero]\n\t"
        "vfmv.v.f v20, %[zero]\n\t"
        "vfmv.v.f v22, %[zero]\n\t"
        "vfmv.v.f v24, %[zero]\n\t"
        "1:\n\t"
        "vsetvli t0, %[count], e16, m1, tu, mu\n\t"
        "vle16.v v0, (%[vec])\n\t"
        "vle16.v v2, (%[w0])\n\t"
        "vfwmacc.vv v8, v0, v2\n\t"
        "vle16.v v2, (%[w1])\n\t"
        "vfwmacc.vv v10, v0, v2\n\t"
        "vle16.v v2, (%[w2])\n\t"
        "vfwmacc.vv v12, v0, v2\n\t"
        "vle16.v v2, (%[w3])\n\t"
        "vfwmacc.vv v14, v0, v2\n\t"
        "vle16.v v2, (%[w4])\n\t"
        "vfwmacc.vv v18, v0, v2\n\t"
        "vle16.v v2, (%[w5])\n\t"
        "vfwmacc.vv v20, v0, v2\n\t"
        "vle16.v v2, (%[w6])\n\t"
        "vfwmacc.vv v22, v0, v2\n\t"
        "vle16.v v2, (%[w7])\n\t"
        "vfwmacc.vv v24, v0, v2\n\t"
        "slli t1, t0, 1\n\t"
        "sub %[count], %[count], t0\n\t"
        "add %[vec], %[vec], t1\n\t"
        "add %[w0], %[w0], t1\n\t"
        "add %[w1], %[w1], t1\n\t"
        "add %[w2], %[w2], t1\n\t"
        "add %[w3], %[w3], t1\n\t"
        "add %[w4], %[w4], t1\n\t"
        "add %[w5], %[w5], t1\n\t"
        "add %[w6], %[w6], t1\n\t"
        "add %[w7], %[w7], t1\n\t"
        "bnez %[count], 1b\n\t"
        "vsetvli t0, zero, e32, m2, tu, mu\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v8, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 0(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v10, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 4(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v12, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 8(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v14, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 12(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v18, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 16(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v20, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 20(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v22, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 24(%[sums])\n\t"
        "vfmv.v.f v26, %[zero]\n\t"
        "vfredusum.vs v26, v24, v26\n\t"
        "vfmv.f.s ft0, v26\n\t"
        "fsw ft0, 28(%[sums])\n\t"
        : [count] "+r"(k), [vec] "+r"(vec), [w0] "+r"(w0), [w1] "+r"(w1), [w2] "+r"(w2), [w3] "+r"(w3), [w4] "+r"(w4),
          [w5] "+r"(w5), [w6] "+r"(w6), [w7] "+r"(w7)
        : [zero] "f"(zero), [sums] "r"(sums)
        : "memory", "cc", "t0", "t1", "ft0");
}

#endif

template <typename T, size_t epilogue_type> void ApplyEpilogue(T * output, int64_t m, void * epilogue) {
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE || epilogue_type == EPILOGUE_TYPE_MINMAXCLIP);
    if constexpr (epilogue_type == EPILOGUE_TYPE_MINMAXCLIP) {
        const auto * params   = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
        const float min_value = params == nullptr ? numeric_limits_min<T>() : params->parameters.MinMaxClip.f_min_value;
        const float max_value = params == nullptr ? numeric_limits_max<T>() : params->parameters.MinMaxClip.f_max_value;
        for (int64_t i = 0; i < m; ++i) {
            const float value = static_cast<float>(output[i]);
            output[i]         = static_cast<T>(std::min(std::max(value, min_value), max_value));
        }
    }
}

template <size_t epilogue_type>
void SpeMvF32(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m, void * epilogue) {
    const auto * input   = static_cast<const float *>(vec);
    const auto * weights = static_cast<const float *>(weight);
    const auto * biases  = static_cast<const float *>(bias);
    auto *       output  = static_cast<float *>(out);
    const size_t v       = __riscv_vsetvlmax_e32m1();

    int64_t row               = 0;
    bool    asm_rows_done     = false;
    bool    asm_epilogue_done = false;
#if defined(__riscv)
    if (k <= static_cast<int64_t>(2 * v)) {
        for (; row + 4 <= m; row += 4) {
            float sums[4];
            MvRows4F32AsmSingle(input, weights + row * k, sums, k);
            StoreMvResults<float, 4, epilogue_type>(sums, biases, output, row, epilogue);
        }
        for (; row < m; ++row) {
            float sums[1];
            MvRows1F32Asm(input, weights + row * k, sums, k);
            StoreMvResults<float, 1, epilogue_type>(sums, biases, output, row, epilogue);
        }
        asm_rows_done     = true;
        asm_epilogue_done = true;
    } else if (k <= static_cast<int64_t>(4 * v)) {
        for (; row + 4 <= m; row += 4) {
            float sums[4];
            MvRows4F32Asm(input, weights + row * k, sums, k);
            StoreMvResults<float, 4, epilogue_type>(sums, biases, output, row, epilogue);
        }
        for (; row < m; ++row) {
            float sums[1];
            MvRows1F32Asm(input, weights + row * k, sums, k);
            StoreMvResults<float, 1, epilogue_type>(sums, biases, output, row, epilogue);
        }
        asm_rows_done     = true;
        asm_epilogue_done = true;
    } else {
        for (; row + 8 <= m; row += 8) {
            float sums[8];
            MvRows8F32Asm(input, weights + row * k, sums, k);
            StoreMvResults<float, 8, epilogue_type>(sums, biases, output, row, epilogue);
        }
        for (; row + 4 <= m; row += 4) {
            float sums[4];
            MvRows4F32Asm(input, weights + row * k, sums, k);
            StoreMvResults<float, 4, epilogue_type>(sums, biases, output, row, epilogue);
        }
        for (; row < m; ++row) {
            float sums[1];
            MvRows1F32Asm(input, weights + row * k, sums, k);
            StoreMvResults<float, 1, epilogue_type>(sums, biases, output, row, epilogue);
        }
        asm_rows_done     = true;
        asm_epilogue_done = true;
    }
#endif
    if (!asm_rows_done) {
        for (; row + 4 <= m; row += 4) {
            MvRowsF32<4>(input, weights, biases, output, k, row);
        }
    }
    for (; row < m; ++row) {
        MvRowsF32<1>(input, weights, biases, output, k, row);
    }
    if (!asm_epilogue_done) {
        ApplyEpilogue<float, epilogue_type>(output, m, epilogue);
    }
}

template <size_t epilogue_type>
void SpeMvF16(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m, void * epilogue) {
    const auto * input   = static_cast<const _spe_fp16_ *>(vec);
    const auto * weights = static_cast<const _spe_fp16_ *>(weight);
    const auto * biases  = static_cast<const _spe_fp16_ *>(bias);
    auto *       output  = static_cast<_spe_fp16_ *>(out);
    const size_t v       = __riscv_vsetvlmax_e16m1();

    int64_t row           = 0;
    bool    asm_rows_done = false;
#if defined(__riscv)
    if (k <= static_cast<int64_t>(2 * v)) {
        for (; row + 4 <= m; row += 4) {
            float sums[4];
            MvRows4F16AsmSingle(input, weights + row * k, sums, k);
            StoreMvResults<_spe_fp16_, 4, epilogue_type>(sums, biases, output, row, epilogue);
        }
        for (; row < m; ++row) {
            float sums[1];
            MvRows1F16Asm(input, weights + row * k, sums, k);
            StoreMvResults<_spe_fp16_, 1, epilogue_type>(sums, biases, output, row, epilogue);
        }
        asm_rows_done = true;
    } else if (k <= static_cast<int64_t>(4 * v)) {
        for (; row + 4 <= m; row += 4) {
            float sums[4];
            MvRows4F16Asm(input, weights + row * k, sums, k);
            StoreMvResults<_spe_fp16_, 4, epilogue_type>(sums, biases, output, row, epilogue);
        }
        for (; row < m; ++row) {
            float sums[1];
            MvRows1F16Asm(input, weights + row * k, sums, k);
            StoreMvResults<_spe_fp16_, 1, epilogue_type>(sums, biases, output, row, epilogue);
        }
        asm_rows_done = true;
    } else {
        for (; row + 8 <= m; row += 8) {
            float sums[8];
            MvRows8F16Asm(input, weights + row * k, sums, k);
            StoreMvResults<_spe_fp16_, 8, epilogue_type>(sums, biases, output, row, epilogue);
        }
        for (; row + 4 <= m; row += 4) {
            float sums[4];
            MvRows4F16Asm(input, weights + row * k, sums, k);
            StoreMvResults<_spe_fp16_, 4, epilogue_type>(sums, biases, output, row, epilogue);
        }
        for (; row < m; ++row) {
            float sums[1];
            MvRows1F16Asm(input, weights + row * k, sums, k);
            StoreMvResults<_spe_fp16_, 1, epilogue_type>(sums, biases, output, row, epilogue);
        }
        asm_rows_done = true;
    }
#endif
    if (!asm_rows_done) {
        for (; row + 4 <= m; row += 4) {
            MvRowsF16<4, epilogue_type>(input, weights, biases, output, k, row, epilogue);
        }
    }
    for (; row < m; ++row) {
        MvRowsF16<1, epilogue_type>(input, weights, biases, output, k, row, epilogue);
    }
}

}  // namespace

// Row-major weights use perm_inner=false. Packed inner-N instances below use
// true; this namespace never consumes an inner-K pack as row-major storage.

template <>
void spe_mv<float, float, float, 1, 1, EPILOGUE_TYPE_NONE, false>(void *  vec,
                                                                  void *  weight,
                                                                  void *  bias,
                                                                  void *  out,
                                                                  int64_t k,
                                                                  int64_t m,
                                                                  void *  epilogue) {
    SpeMvF32<EPILOGUE_TYPE_NONE>(vec, weight, bias, out, k, m, epilogue);
}

template <>
void spe_mv<float, float, float, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false>(void *  vec,
                                                                        void *  weight,
                                                                        void *  bias,
                                                                        void *  out,
                                                                        int64_t k,
                                                                        int64_t m,
                                                                        void *  epilogue) {
    SpeMvF32<EPILOGUE_TYPE_MINMAXCLIP>(vec, weight, bias, out, k, m, epilogue);
}

template <>
void spe_mv<_spe_fp16_, _spe_fp16_, _spe_fp16_, 1, 1, EPILOGUE_TYPE_NONE, false>(void *  vec,
                                                                                 void *  weight,
                                                                                 void *  bias,
                                                                                 void *  out,
                                                                                 int64_t k,
                                                                                 int64_t m,
                                                                                 void *  epilogue) {
    SpeMvF16<EPILOGUE_TYPE_NONE>(vec, weight, bias, out, k, m, epilogue);
}

template <>
void spe_mv<_spe_fp16_, _spe_fp16_, _spe_fp16_, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false>(void *  vec,
                                                                                       void *  weight,
                                                                                       void *  bias,
                                                                                       void *  out,
                                                                                       int64_t k,
                                                                                       int64_t m,
                                                                                       void *  epilogue) {
    SpeMvF16<EPILOGUE_TYPE_MINMAXCLIP>(vec, weight, bias, out, k, m, epilogue);
}

namespace {
// Vectorize the output channels: every K scalar broadcasts against a
// contiguous [nb] row. True K/N bounds keep the vector and bias unpadded.
template <typename T, size_t nb, size_t kb, size_t epilogue_type, bool wide>
void PackedMv(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m, void * epilogue) {
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE || epilogue_type == EPILOGUE_TYPE_MINMAXCLIP);
    const auto *  v      = static_cast<const T *>(vec);
    const auto *  w      = static_cast<const T *>(weight);
    const auto *  b      = static_cast<const T *>(bias);
    auto *        output = static_cast<T *>(out);
    const int64_t kc     = (k + kb - 1) / kb;
    const auto *  params = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    for (int64_t block = 0; block < m; block += nb) {
        for (int64_t lane = 0; lane < std::min<int64_t>(nb, m - block);) {
            const size_t remaining = std::min<int64_t>(nb - lane, m - block - lane);
            const size_t vl        = wide ? __riscv_vsetvl_e32m4(remaining) : __riscv_vsetvl_e32m1(remaining);
            const auto   zero      = [&] {
                if constexpr (wide) {
                    return __riscv_vfmv_v_f_f32m4(0.f, vl);
                } else {
                    return __riscv_vfmv_v_f_f32m1(0.f, vl);
                }
            };
            using Vector   = decltype(zero());
            const auto add = [&](Vector lhs, Vector rhs) {
                if constexpr (wide) {
                    return __riscv_vfadd_vv_f32m4(lhs, rhs, vl);
                } else {
                    return __riscv_vfadd_vv_f32m1(lhs, rhs, vl);
                }
            };
            auto       acc0 = zero();
            auto       acc1 = acc0, acc2 = acc0, acc3 = acc0;
            const T *  row        = w + (block / nb) * kc * kb * nb + lane;
            // Independent K streams hide FMA latency without changing the
            // physical block or reading a padded input element.
            const auto accumulate = [&](Vector acc, int64_t i) {
                if constexpr (std::is_same_v<T, float>) {
                    if constexpr (wide) {
                        return __riscv_vfmacc_vf_f32m4(acc, v[i], __riscv_vle32_v_f32m4(row + i * nb, vl), vl);
                    } else {
                        return __riscv_vfmacc_vf_f32m1(acc, v[i], __riscv_vle32_v_f32m1(row + i * nb, vl), vl);
                    }
                } else {
                    if constexpr (wide) {
                        return __riscv_vfwmacc_vf_f32m4(acc, v[i], __riscv_vle16_v_f16m2(row + i * nb, vl), vl);
                    } else {
                        return __riscv_vfwmacc_vf_f32m1(acc, v[i], __riscv_vle16_v_f16mf2(row + i * nb, vl), vl);
                    }
                }
            };
            int64_t i = 0;
            for (; i + 4 <= k; i += 4) {
                acc0 = accumulate(acc0, i);
                acc1 = accumulate(acc1, i + 1);
                acc2 = accumulate(acc2, i + 2);
                acc3 = accumulate(acc3, i + 3);
            }
            auto acc = add(add(acc0, acc1), add(acc2, acc3));
            for (; i < k; ++i) {
                acc = accumulate(acc, i);
            }
            if (b) {
                if constexpr (std::is_same_v<T, float>) {
                    if constexpr (wide) {
                        acc = add(acc, __riscv_vle32_v_f32m4(b + block + lane, vl));
                    } else {
                        acc = add(acc, __riscv_vle32_v_f32m1(b + block + lane, vl));
                    }
                } else {
                    if constexpr (wide) {
                        acc = add(acc, __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(b + block + lane, vl), vl));
                    } else {
                        acc = add(acc, __riscv_vfwcvt_f_f_v_f32m1(__riscv_vle16_v_f16mf2(b + block + lane, vl), vl));
                    }
                }
            }
            if constexpr (epilogue_type == EPILOGUE_TYPE_MINMAXCLIP) {
                const float lo = params ? params->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
                const float hi = params ? params->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();
                if constexpr (wide) {
                    acc = __riscv_vfmin_vf_f32m4(__riscv_vfmax_vf_f32m4(acc, lo, vl), hi, vl);
                } else {
                    acc = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(acc, lo, vl), hi, vl);
                }
            }
            if constexpr (std::is_same_v<T, float>) {
                if constexpr (wide) {
                    __riscv_vse32_v_f32m4(output + block + lane, acc, vl);
                } else {
                    __riscv_vse32_v_f32m1(output + block + lane, acc, vl);
                }
            } else {
                if constexpr (wide) {
                    __riscv_vse16_v_f16m2(output + block + lane, __riscv_vfncvt_f_f_w_f16m2(acc, vl), vl);
                } else {
                    __riscv_vse16_v_f16mf2(output + block + lane, __riscv_vfncvt_f_f_w_f16mf2(acc, vl), vl);
                }
            }
            lane += vl;
        }
    }
}

}  // namespace

template <typename Lhs, typename Rhs, typename Out, size_t nb, size_t kb, size_t epilogue_type, bool perm_inner>
void spe_mv(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m, void * epilogue) {
    using T = Lhs;
    static_assert(std::is_same_v<T, Rhs>);
    if constexpr (std::is_same_v<T, int8_t>) {
        static_assert(nb == 1 && kb == 1 && !perm_inner);
        if (m <= 0) {
            return;
        }
        const auto & ep  = detail::MvQuantParams(epilogue);
        const auto * b   = bias ? static_cast<const float *>(bias) : ep.parameters.AddBias.bias;
        const auto * x   = static_cast<const int8_t *>(vec);
        const auto * w   = static_cast<const int8_t *>(weight);
        auto *       dst = static_cast<Out *>(out);
        // Keep short rows in one register. Wider loads amortize the reduction
        // for rows that would otherwise need multiple iterations.
        if (k > 0 && static_cast<size_t>(k) <= __riscv_vlenb()) {
            const auto vl    = __riscv_vsetvl_e8m1(k);
            const auto input = __riscv_vle8_v_i8m1(x, vl);
            const auto zero  = __riscv_vmv_v_x_i32m1(0, 1);
            for (int64_t j = 0; j < m; ++j) {
                const auto product = __riscv_vwmul_vv_i16m2(input, __riscv_vle8_v_i8m1(w + j * k, vl), vl);
                const auto sum     = __riscv_vwredsum_vs_i16m2_i32m1(product, zero, vl);
                dst[j]             = detail::FinishMv<Out, epilogue_type>(__riscv_vmv_x_s_i32m1_i32(sum), j, ep, b);
            }
            return;
        }
        for (int64_t j = 0; j < m; ++j) {
            int64_t dot = 0;
            for (int64_t begin = 0; begin < k;) {
                const int64_t end = begin + std::min(k - begin, detail::kMvDotChunk);
                auto          sum = __riscv_vmv_v_x_i32m1(0, 1);
                while (begin < end) {
                    const auto vl      = __riscv_vsetvl_e8m2(end - begin);
                    const auto product = __riscv_vwmul_vv_i16m4(__riscv_vle8_v_i8m2(x + begin, vl),
                                                                __riscv_vle8_v_i8m2(w + j * k + begin, vl), vl);
                    sum                = __riscv_vwredsum_vs_i16m4_i32m1(product, sum, vl);
                    begin += vl;
                }
                dot += __riscv_vmv_x_s_i32m1_i32(sum);
            }
            dst[j] = detail::FinishMv<Out, epilogue_type>(dot, j, ep, b);
        }
    } else {
        static_assert(std::is_same_v<T, Out>);
        static_assert(perm_inner && nb == (std::is_same_v<T, float> ? 16 : 32) && kb == 8);
        // Keep one dtype-specific NB tile in a single register on wide-vector cores. Narrow
        // cores use LMUL=4 to cover the same tile; the stored layout never changes.
        if (__riscv_vsetvlmax_e32m1() >= nb) {
            PackedMv<T, nb, kb, epilogue_type, false>(vec, weight, bias, out, k, m, epilogue);
        } else {
            PackedMv<T, nb, kb, epilogue_type, true>(vec, weight, bias, out, k, m, epilogue);
        }
    }
}

template void
spe_mv<float, float, float, 16, 8, EPILOGUE_TYPE_NONE, true>(void *, void *, void *, void *, int64_t, int64_t, void *);
template void spe_mv<float, float, float, 16, 8, EPILOGUE_TYPE_MINMAXCLIP, true>(void *,
                                                                                 void *,
                                                                                 void *,
                                                                                 void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 void *);
template void spe_mv<_spe_fp16_, _spe_fp16_, _spe_fp16_, 32, 8, EPILOGUE_TYPE_NONE, true>(void *,
                                                                                          void *,
                                                                                          void *,
                                                                                          void *,
                                                                                          int64_t,
                                                                                          int64_t,
                                                                                          void *);
template void spe_mv<_spe_fp16_, _spe_fp16_, _spe_fp16_, 32, 8, EPILOGUE_TYPE_MINMAXCLIP, true>(void *,
                                                                                                void *,
                                                                                                void *,
                                                                                                void *,
                                                                                                int64_t,
                                                                                                int64_t,
                                                                                                void *);

}  // namespace mlir::speir::spekernel_ext::rvv

SPE_MV_INT8_INSTANCES(SPE_MV_INSTANTIATE_INT8, rvv, 1, 1)
