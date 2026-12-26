// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Pack a conv2d weight [oc, ic, kh, kw] into the direct-conv rhs layout
// [g, nc, kc, kh, kw, nb, kb] for pd_op.conv2d_direct_pack_weight.
//
// Direct conv (spe_direct_conv2d_v2) keeps kh/kw as INDEPENDENT sliding
// dimensions instead of folding them into the reduction axis (as
// im2col+mmt4d does). Its reduction axis is k = ic, so the weight's kc block
// indexes the INPUT CHANNELS (kc = ceil(ic/kb)), and the [kh, kw] planes are
// retained between kc and the inner [nb, kb] tile. This is exactly the rhs
// layout the scalar/ime2 `spe_direct_conv2d_v2` consumes (see
// thirdparty/spine-kernel/benchmarks/kernels/bench_direct_conv2d.cc for the
// authoritative stride derivation):
//
//   weight_stride[0] = kb*kc*kh*kw*nb   (nc)
//   weight_stride[1] = kh*kw*nb*kb       (kc)
//   weight_stride[2] = kw*nb*kb          (kh)
//   weight_stride[3] = nb*kb             (kw)
//
// oc = nc*nb + nb_i, ic = kc_i*kb + kb_i, inner tile order [nb, kb] (no
// perm_inner -- direct conv reads rhs as [nb, kb] only).
//
// A grouped conv is `group` INDEPENDENT problems sharing one weight tensor:
// group g owns output channels [g*ocg, (g+1)*ocg) and reads input channels
// [g*ic, (g+1)*ic) -- the ONNX filter is stored [oc, ic, kh, kw] with the
// per-group channel count in dim 1, which is the same memory as
// [g, ocg, ic, kh, kw]. So `ic` is the PER-GROUP input channel count (the
// weight's own dim 1) while `oc` is the FULL output channel count, and the
// packed tensor is blocked per group: its group stride is exactly one group's
// `nc*kc*kh*kw*nb*kb` block. nc and kc are per-group block counts, so a
// consumer selects a block as `g*nc + (oc % ocg)/nb`, never `oc/nb`.

#include <algorithm>
#include <cstdint>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <class Dst>
void spe_direct_conv2d_pack_weight(const typename Dst::raw_elem_t * weight,
                                   Dst                              dst,
                                   int64_t oc,  // full output-channel count (m-tail zero-pad guard)
                                   int64_t ic,  // per-group input channels (weight dim 1)
                                   int64_t kh,
                                   int64_t kw,
                                   int64_t group,     // number of groups
                                   int64_t nc_start,  // per-group N block index
                                   int64_t nc_count,
                                   const typename Dst::raw_elem_t * pad) {
    using T              = typename Dst::raw_elem_t;
    constexpr int64_t nb = Dst::logical_tile_r, kb = Dst::logical_tile_c;
    if (nc_count <= 0 || ic <= 0 || oc <= 0 || kh <= 0 || kw <= 0) {
        return;
    }
    const int64_t ocg = oc / group, taps = kh * kw;
    const int64_t nc = (ocg + nb - 1) / nb, kc = (ic + kb - 1) / kb;
    const T       fill = pad ? *pad : T{ 0 };
    for (int64_t g = 0; g < group; ++g) {
        // nc_start selects the source slice. The caller positions dst at its
        // first output block. The group pitch still spans the entire group.
        auto * tile = dst.data() + g * nc * kc * taps * nb * kb;
        for (int64_t nci = 0; nci < nc_count; ++nci) {
            const int64_t first = (nc_start + nci) * nb;
            const int64_t rows  = std::clamp<int64_t>(ocg - first, 0, nb);
            for (int64_t kci = 0; kci < kc; ++kci) {
                const int64_t cols = std::min(kb, ic - kci * kb);
                for (int64_t tap = 0; tap < taps; ++tap) {
                    for (int64_t ni = 0; ni < rows; ++ni) {
                        const T * src = weight + ((g * ocg + first + ni) * ic + kci * kb) * taps + tap;
                        for (int64_t ki = 0; ki < cols; ++ki) {
                            tile[ki] = src[ki * taps];
                        }
                        std::fill_n(tile + cols, kb - cols, fill);
                        tile += kb;
                    }
                    tile = std::fill_n(tile, (nb - rows) * kb, fill);
                }
            }
        }
    }
}

#define INSTANTIATE_DIRECT_WEIGHT(T, NB, KB)                       \
    template void spe_direct_conv2d_pack_weight<Panel<T, NB, KB>>( \
        const T *, Panel<T, NB, KB>, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, const T *)
INSTANTIATE_DIRECT_WEIGHT(_spe_fp16_, 32, 8);
INSTANTIATE_DIRECT_WEIGHT(int8_t, 32, 16);
INSTANTIATE_DIRECT_WEIGHT(int8_t, 16, 8);
#undef INSTANTIATE_DIRECT_WEIGHT

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext
