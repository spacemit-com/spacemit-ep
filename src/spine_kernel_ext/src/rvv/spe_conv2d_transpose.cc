// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "floating_tile.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include <algorithm>
#include <cassert>
#include <cstring>

namespace mlir::speir::spekernel_ext::rvv {
template <class Dst>
void spe_conv2d_transpose_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,
                                            Dst                              dst,
                                            int64_t                          ic,
                                            int64_t                          oc,
                                            int64_t                          kh,
                                            int64_t                          kw,
                                            int64_t                          group) {
    using T             = typename Dst::raw_elem_t;
    constexpr size_t nb = Dst::logical_tile_r, kb = Dst::logical_tile_c;
    auto *           packed     = dst.data();
    constexpr bool   perm_inner = !spekernel::is_row_major_tile<Dst>;
    if (ic <= 0 || oc <= 0 || kh <= 0 || kw <= 0) {
        return;
    }
    assert(group > 0 && ic % group == 0 && oc % group == 0);
    const int64_t icg = ic / group, ocg = oc / group, taps = kh * kw;
    const int64_t nc = (ocg + nb - 1) / nb, kc = (icg + kb - 1) / kb;
    for (int64_t g = 0; g < group; ++g) {
        for (int64_t t = 0; t < taps; ++t) {
            for (int64_t n = 0; n < nc; ++n) {
                for (int64_t k = 0; k < kc; ++k) {
                    T * out = packed + (((g * taps + t) * nc + n) * kc + k) * nb * kb;
                    if constexpr (perm_inner) {
                        const int64_t valid = std::min<int64_t>(nb, ocg - n * nb);
                        for (int64_t ki = 0; ki < static_cast<int64_t>(kb); ++ki) {
                            const int64_t i = k * kb + ki;
                            if (i < icg) {
                                detail::CopyStrided(weight + ((g * icg + i) * ocg + n * nb) * taps + t, out + ki * nb,
                                                    valid, taps);
                                detail::Zero(out + ki * nb + valid, nb - valid);
                            } else {
                                detail::Zero(out + ki * nb, nb);
                            }
                        }
                    } else if constexpr (std::is_same_v<T, int8_t>) {
                        const int64_t valid = std::min<int64_t>(kb, icg - k * kb);
                        const int64_t rows  = std::min<int64_t>(nb, ocg - n * nb);
                        // Clear the entire K-tail tile once. With a complete K block
                        // only the unused output-channel rows need initialization.
                        if (valid < static_cast<int64_t>(kb)) {
                            std::memset(out, 0, nb * kb);
                        } else {
                            for (int64_t ni = rows; ni < static_cast<int64_t>(nb); ++ni) {
                                std::memset(out + ni * kb, 0, kb);
                            }
                        }
                        for (int64_t ni = 0; ni < rows; ++ni) {
                            detail::CopyStrided(weight + ((g * icg + k * kb) * ocg + n * nb + ni) * taps + t,
                                                out + ni * kb, valid, ocg * taps);
                        }
                    } else {
                        const int64_t valid = std::min<int64_t>(kb, icg - k * kb);
                        for (int64_t ni = 0; ni < static_cast<int64_t>(nb); ++ni) {
                            const int64_t o = n * nb + ni;
                            if (o < ocg) {
                                detail::CopyStrided(weight + ((g * icg + k * kb) * ocg + o) * taps + t, out + ni * kb,
                                                    valid, ocg * taps);
                                detail::Zero(out + ni * kb + valid, kb - valid);
                            } else {
                                detail::Zero(out + ni * kb, kb);
                            }
                        }
                    }
                }
            }
        }
    }
}

template <typename T>
void spe_conv2d_transpose_finalize(const float *          acc,
                                   const float *          bias,
                                   T *                    output,
                                   std::array<int64_t, 2> output_size,
                                   std::array<int64_t, 2> acc_stride,
                                   std::array<int64_t, 2> output_stride,
                                   int64_t                channels,
                                   float                  clip_min,
                                   float                  clip_max) {
    for (int64_t h = 0; h < output_size[0]; ++h) {
        for (int64_t w = 0; w < output_size[1]; ++w) {
            for (int64_t c = 0; c < channels;) {
                const size_t vl = __riscv_vsetvl_e32m2(channels - c);
                auto         v  = __riscv_vle32_v_f32m2(acc + h * acc_stride[0] + w * acc_stride[1] + c, vl);
                if (bias) {
                    v = __riscv_vfadd_vv_f32m2(v, __riscv_vle32_v_f32m2(bias + c, vl), vl);
                }
                // Compare/merge preserves NaNs and matches the scalar clamp.
                v = __riscv_vfmerge_vfm_f32m2(v, clip_min, __riscv_vmflt_vf_f32m2_b16(v, clip_min, vl), vl);
                v = __riscv_vfmerge_vfm_f32m2(v, clip_max, __riscv_vmfgt_vf_f32m2_b16(v, clip_max, vl), vl);
                detail::StoreFloat(output + h * output_stride[0] + w * output_stride[1] + c, v, vl);
                c += vl;
            }
        }
    }
}

template decltype(spe_conv2d_transpose_mmt4d_pack_weight<Panel<int8_t, 32, 16>>)
    spe_conv2d_transpose_mmt4d_pack_weight<Panel<int8_t, 32, 16>>;
template decltype(spe_conv2d_transpose_mmt4d_pack_weight<Panel<int8_t, 16, 8>>)
    spe_conv2d_transpose_mmt4d_pack_weight<Panel<int8_t, 16, 8>>;
SPE_CONVTRANSPOSE_INSTANTIATE_PACK(float, 32, false)
SPE_CONVTRANSPOSE_INSTANTIATE_PACK(float, 32, true)
SPE_CONVTRANSPOSE_INSTANTIATE_PACK(float, 16, true)
SPE_CONVTRANSPOSE_INSTANTIATE_PACK(_spe_fp16_, 32, false)
SPE_CONVTRANSPOSE_INSTANTIATE_PACK(_spe_fp16_, 32, true)
SPE_CONVTRANSPOSE_INSTANTIATE_PACK(_spe_fp16_, 16, true)
SPE_CONVTRANSPOSE_INSTANTIATE_FINALIZE(float)
SPE_CONVTRANSPOSE_INSTANTIATE_FINALIZE(_spe_fp16_)
}  // namespace mlir::speir::spekernel_ext::rvv
