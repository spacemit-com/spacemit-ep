// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext_common_inner.h"
#include <riscv_vector.h>

namespace mlir::speir::spekernel_ext {
namespace {

// Each of the four dot accumulators contains one live row. IME1 produces
// 4 lanes per row and IME2 produces 8. Join the rows before widening so
// corrections, channel parameters and output all use the same logical VL.
template <int NB, int KB> inline vint32m2_t DotPanel(const int8_t * x, const int8_t * w, int64_t k) {
    constexpr int lanes = NB / 4;
    vint32m2_t    dot;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vmv.v.i v8,  0\n\t"
        "vmv.v.i v10, 0\n\t"
        "vmv.v.i v12, 0\n\t"
        "vmv.v.i v14, 0\n\t"
        "vsetvli t0, zero, e8, m1, tu, mu\n\t"
        "1:\n\t"
        "li t1, %[kb]\n\t"
        "bge %[k], t1, 2f\n\t"
        "mv t1, %[k]\n\t"
        "vmv.v.i v0, 0\n\t"
        "2:\n\t"
        "vsetvli zero, t1, e8, m1, tu, mu\n\t"
        "vle8.v v0, (%[x])\n\t"
        "add %[x], %[x], t1\n\t"
        "vsetvli t0, zero, e8, m1, tu, mu\n\t"
        ".if %[kb] == 16\n\t"
        "vl4re8.v v4, (%[w])\n\t"
        "addi %[w], %[w], %[panel]\n\t"
        "smt.vmadot v8,  v0, v4, i8\n\t"
        "smt.vmadot v10, v0, v5, i8\n\t"
        "smt.vmadot v12, v0, v6, i8\n\t"
        "smt.vmadot v14, v0, v7, i8\n\t"
        ".else\n\t"
        "vle8.v v4, (%[w])\n\t"
        "addi %[w], %[w], %[chunk]\n\t"
        "smt.vmadot v8, v0, v4\n\t"
        "vle8.v v5, (%[w])\n\t"
        "addi %[w], %[w], %[chunk]\n\t"
        "smt.vmadot v10, v0, v5\n\t"
        "vle8.v v6, (%[w])\n\t"
        "addi %[w], %[w], %[chunk]\n\t"
        "smt.vmadot v12, v0, v6\n\t"
        "vle8.v v7, (%[w])\n\t"
        "addi %[w], %[w], %[chunk]\n\t"
        "smt.vmadot v14, v0, v7\n\t"
        ".endif\n\t"
        "sub %[k], %[k], t1\n\t"
        "bnez %[k], 1b\n\t"
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vmv2r.v %[dot], v8\n\t"
        "vslideup.vi %[dot], v10, %[q1]\n\t"
        "vslideup.vi %[dot], v12, %[q2]\n\t"
        "vslideup.vi %[dot], v14, %[q3]\n\t"
        : [dot] "=&vr"(dot), [x] "+&r"(x), [w] "+&r"(w), [k] "+&r"(k)
        : [kb] "i"(KB), [panel] "i"(NB * KB), [chunk] "i"(lanes * KB), [q1] "i"(lanes), [q2] "i"(2 * lanes),
          [q3] "i"(3 * lanes)
        : "memory", "t0", "t1", "v0", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
    return dot;
}

template <typename Out, int NB, int KB, size_t Epilogue>
void QuantizedImeMv(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m, void * epilogue) {
    if (m <= 0) {
        return;
    }
    static_assert(detail::kMvDotChunk % KB == 0);
    const auto &  p   = detail::MvQuantParams(epilogue).parameters;
    const auto *  x   = static_cast<const int8_t *>(vec);
    const auto *  w   = static_cast<const int8_t *>(weight);
    const auto *  b   = bias ? static_cast<const float *>(bias) : p.AddBias.bias;
    const int64_t row = p.MMT4D.rows_sum ? p.MMT4D.rows_sum[0] : 0;
    const auto    kc  = (k + KB - 1) / KB;
    for (int64_t j = 0; j < m; j += NB) {
        const auto vl  = static_cast<size_t>(std::min<int64_t>(NB, m - j));
        auto       sum = __riscv_vmv_v_x_i64m4(row, vl);
        for (int64_t i = 0; i < k;) {
            const auto length = std::min(k - i, detail::kMvDotChunk);
            const auto dot    = DotPanel<NB, KB>(x + i, w + j * kc * KB + i * NB, length);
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
        if constexpr (Epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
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
            static_assert(Epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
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
}  // namespace

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
namespace ime1 {
template <typename Lhs, typename Rhs, typename Out, size_t nb, size_t kb, size_t epilogue_type, bool perm_inner>
void spe_mv(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m, void * epilogue) {
    static_assert(std::is_same_v<Lhs, int8_t> && std::is_same_v<Rhs, int8_t> && nb == 16 && kb == 8 && !perm_inner);
    QuantizedImeMv<Out, nb, kb, epilogue_type>(vec, weight, bias, out, k, m, epilogue);
}
}  // namespace ime1
SPE_MV_INT8_INSTANCES(SPE_MV_INSTANTIATE_INT8, ime1, 16, 8)
#endif
#if defined(SPINE_KERNEL_EXT_MV_IME2)
namespace ime2 {
template <typename Lhs, typename Rhs, typename Out, size_t nb, size_t kb, size_t epilogue_type, bool perm_inner>
void spe_mv(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m, void * epilogue) {
    static_assert(std::is_same_v<Lhs, int8_t> && std::is_same_v<Rhs, int8_t> && nb == 32 && kb == 16 && !perm_inner);
    QuantizedImeMv<Out, nb, kb, epilogue_type>(vec, weight, bias, out, k, m, epilogue);
}
}  // namespace ime2
SPE_MV_INT8_INSTANCES(SPE_MV_INSTANTIATE_INT8, ime2, 32, 16)
#endif
}  // namespace mlir::speir::spekernel_ext
