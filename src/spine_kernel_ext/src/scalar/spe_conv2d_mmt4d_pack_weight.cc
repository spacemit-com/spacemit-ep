// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Pack a conv2d weight [oc, ic, kh, kw] into the mmt4d rhs layout
// [g, nc, kc, nb, kb] for pd_op.conv2d_mmt4d_pack_weight. Runs per nb-block:
// the caller loops `nc in [nc_start, nc_start+nc_count)` and this kernel packs
// one nb-slice of the N dimension. K = kh*kw*ic is the reduction dim,
// kc = ceil(K/kb).
//
// `perm_inner` flips the inner tile: false packs [nb, kb] (spe_mmt4d), true
// packs [kb, nb] (spe_mmt4d_transb reads the rhs transposed). Same naming as
// spe_pack's perm_inner (inner-tile transpose).
//
// A grouped conv is `group` INDEPENDENT problems sharing one weight tensor:
// group g owns output channels [g*ocg, (g+1)*ocg) and reads input channels
// [g*ic, (g+1)*ic) -- the ONNX filter is stored [oc, ic, kh, kw] with the
// per-group channel count in dim 1, which is the same memory as
// [g, ocg, ic, kh, kw]. So `ic` is the PER-GROUP input channel count (the
// weight's own dim 1) while `oc` is the FULL output channel count, and the
// packed tensor is blocked per group: its group stride is exactly one group's
// `nc*kc*nb*kb` block. nc and kc are per-group block counts, so a consumer
// selects a block as `g*nc + (oc % ocg)/nb`, never `oc/nb`.

#include <cstdint>

#include "spe_kernel_ext.h"
#include <algorithm>

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <class Dst>
void spe_conv2d_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,
                                  Dst                              dst,
                                  int64_t                          ic,  // per-group input channels (weight dim 1)
                                  int64_t                          kh,
                                  int64_t                          kw,
                                  int64_t oc,        // full output-channel count (m-tail zero-pad guard)
                                  int64_t group,     // number of groups
                                  int64_t nc_start,  // per-group N block index
                                  int64_t nc_count,
                                  const typename Dst::raw_elem_t * pad) {
    using T             = typename Dst::raw_elem_t;
    constexpr size_t nb = Dst::logical_tile_r, kb = Dst::logical_tile_c;
    auto *           packed     = dst.data();
    constexpr bool   perm_inner = !spekernel::is_row_major_tile<Dst>;
    // Only 1x1 OIHW is already in the reduction order used by NHWC im2col.
    // Keep this list in sync with the scalar pack instances.
    constexpr bool   packable =
        (std::is_same_v<T, float> && (nb == 16 || nb == 32) && kb == 8 && perm_inner) ||
        (std::is_same_v<T, _spe_fp16_> && kb == 8 && ((nb == 16 && perm_inner) || (nb == 32 && !perm_inner))) ||
        (std::is_same_v<T, int8_t> && !perm_inner && ((nb == 16 && kb == 8) || (nb == 32 && kb == 16)));
    if constexpr (packable) {
        if (kh == 1 && kw == 1) {
            if (nc_count <= 0) {
                return;
            }
            constexpr int64_t block = nb * kb, bytes = sizeof(T);
            const int64_t     rows = oc / group, nc = (rows + nb - 1) / nb, kc = (ic + kb - 1) / kb;
            const int64_t     start = nc_start * static_cast<int64_t>(nb);
            const int64_t     valid = std::min(rows - start, nc_count * static_cast<int64_t>(nb));
            T                 fill  = pad ? *pad : T{};
            for (int64_t g = 0; g < group; ++g) {
                using Src = ConstPackedPtr<T, Tile2D<1, 1>>;
                spekernel::scalar::spe_pack_v2(Src(weight + (g * rows + start) * ic), { ic * bytes, bytes },
                                               Dst(packed + (g * nc + nc_start) * kc * block),
                                               { kc * block * bytes, block * bytes }, { valid, ic }, { nc_count, kc },
                                               &fill);
            }
            return;
        }
    }
    const int64_t k           = kh * kw * ic;
    const int64_t kc          = (k + kb - 1) / kb;
    const int64_t kspan       = kh * kw;
    const int64_t ocg         = oc / group;
    const int64_t nc          = (ocg + nb - 1) / nb;
    const T       pad_value   = pad == nullptr ? T{ 0 } : *pad;
    // One group's packed volume: both inner-tile orders have the same size.
    const int64_t group_numel = nc * kc * static_cast<int64_t>(nb) * static_cast<int64_t>(kb);
    for (int64_t g = 0; g < group; ++g) {
        const T * wg = weight + g * ocg * ic * kspan;
        T *       pg = packed + g * group_numel;
        for (int64_t nci = 0; nci < nc_count; ++nci) {
            const int64_t nc_block = nc_start + nci;
            for (int64_t kci = 0; kci < kc; ++kci) {
                for (int64_t ni = 0; ni < static_cast<int64_t>(nb); ++ni) {
                    const int64_t oc_row = nc_block * nb + ni;
                    for (int64_t ki = 0; ki < static_cast<int64_t>(kb); ++ki) {
                        const int64_t k_idx = kci * kb + ki;
                        // The reduction index must be laid out exactly as
                        // spe_im2col_2d_nc emits it. That kernel walks kh, then kw,
                        // and memcpy's the whole channel row per window column, so
                        // its K order is (kh, kw, c) -- channel innermost. The
                        // weight is stored [oc, ic, kh, kw], so decompose k_idx as
                        // hw-major/channel-minor and index the weight accordingly.
                        // Reading the weight in its own (ic, kh, kw) order instead
                        // pairs each activation element with the wrong tap.
                        // Pad BOTH tails: the k tail (k_idx >= k) and the m tail
                        // (oc_row >= ocg, this group's last row block's padding
                        // rows). Reading the weight for a padding row indexes past
                        // the group's [ocg, ic, kh, kw] slice -- out-of-bounds reads
                        // whose garbage the consumer never sees, but still UB (and a
                        // real fault at a buffer's page edge).
                        T             val   = pad_value;
                        if (k_idx < k && oc_row < ocg) {
                            const int64_t ic_i = k_idx % ic;
                            const int64_t hw_i = k_idx / ic;
                            val                = wg[((oc_row * ic) + ic_i) * kspan + hw_i];
                        }
                        // perm_inner=false: [nc,kc,nb,kb]; true: [nc,kc,kb,nb].
                        if constexpr (perm_inner) {
                            pg[(((nc_block * kc) + kci) * kb + ki) * nb + ni] = val;
                        } else {
                            pg[(((nc_block * kc) + kci) * nb + ni) * kb + ki] = val;
                        }
                    }
                }
            }
        }
    }
}

template <class Dst>
void spe_conv2d_expand_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,
                                         Dst                              dst,
                                         int64_t                          ic,
                                         int64_t                          ic_expand,
                                         int64_t                          kh,
                                         int64_t                          kw,
                                         int64_t                          kw_expand,
                                         int64_t                          oc,
                                         int64_t                          nc_start,
                                         int64_t                          nc_count,
                                         const typename Dst::raw_elem_t * pad) {
    using T             = typename Dst::raw_elem_t;
    constexpr size_t nb = Dst::logical_tile_r, kb = Dst::logical_tile_c;
    auto *           packed     = dst.data();
    constexpr bool   perm_inner = !spekernel::is_row_major_tile<Dst>;
    const int64_t    k          = kh * kw_expand * ic_expand;
    const int64_t    kc         = (k + kb - 1) / kb;
    const T          pad_value  = pad == nullptr ? T{ 0 } : *pad;
    for (int64_t nc = 0; nc < nc_count; ++nc) {
        const int64_t oc_base = (nc_start + nc) * nb;
        for (int64_t kci = 0; kci < kc; ++kci) {
            for (int64_t ni = 0; ni < nb; ++ni) {
                const int64_t oc_row = oc_base + ni;
                for (int64_t ki = 0; ki < kb; ++ki) {
                    const int64_t k_idx = kci * kb + ki;
                    // The lanes the expansion ADDS are semantically absent, so
                    // they are always ZERO -- never `pad`, which would inject a
                    // spurious product with the staged activation. `pad` only
                    // covers the two tails handled below: the k tail (k_idx >=
                    // k, paired with the im2col's own fill value) and the m tail
                    // (oc_row >= oc, padding rows the consumer never reads).
                    T             val   = pad_value;
                    if (k_idx < k && oc_row < oc) {
                        const int64_t c  = k_idx % ic_expand;
                        const int64_t hw = k_idx / ic_expand;
                        const int64_t h  = hw / kw_expand;
                        const int64_t x  = hw % kw_expand;
                        val = (c < ic && x < kw) ? weight[((oc_row * ic) + c) * kh * kw + h * kw + x] : T{ 0 };
                    }
                    if constexpr (perm_inner) {
                        packed[(((nc * kc) + kci) * kb + ki) * nb + ni] = val;
                    } else {
                        packed[(((nc * kc) + kci) * nb + ni) * kb + ki] = val;
                    }
                }
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

#define SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(T, NB, KB, PERM)                                             \
    template decltype(mlir::speir::spekernel_ext::scalar::spe_conv2d_mmt4d_pack_weight<                         \
                      mlir::speir::spekernel_ext::Panel<T, NB, KB, PERM>>) mlir::speir::spekernel_ext::scalar:: \
        spe_conv2d_mmt4d_pack_weight<mlir::speir::spekernel_ext::Panel<T, NB, KB, PERM>>

SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(float, 1, 1, false);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(float, 32, 8, true);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(float, 16, 8, true);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(_spe_fp16_, 32, 8, false);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(_spe_fp16_, 32, 8, true);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(_spe_fp16_, 16, 8, true);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(int8_t, 16, 8, false);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(int8_t, 32, 8, true);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(int8_t, 32, 8, false);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(int8_t, 32, 16, true);
SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT(int8_t, 32, 16, false);

#undef SPINE_INSTANTIATE_CONV2D_MMT4D_PACK_WEIGHT

template decltype(mlir::speir::spekernel_ext::scalar::spe_conv2d_expand_mmt4d_pack_weight<
                  mlir::speir::spekernel_ext::Panel<int8_t, 32, 16>>) mlir::speir::spekernel_ext::scalar::
    spe_conv2d_expand_mmt4d_pack_weight<mlir::speir::spekernel_ext::Panel<int8_t, 32, 16>>;

template decltype(mlir::speir::spekernel_ext::scalar::spe_conv2d_expand_mmt4d_pack_weight<
                  mlir::speir::spekernel_ext::Panel<int8_t, 16, 8>>) mlir::speir::spekernel_ext::scalar::
    spe_conv2d_expand_mmt4d_pack_weight<mlir::speir::spekernel_ext::Panel<int8_t, 16, 8>>;
