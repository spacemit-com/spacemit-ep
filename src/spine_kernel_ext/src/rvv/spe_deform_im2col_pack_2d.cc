// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "deform_im2col_pack.h"
#include "floating_tile.h"

namespace mlir::speir::spekernel_ext::rvv {

template <class Dst>
void spe_deform_im2col_pack_2d(const typename Dst::raw_elem_t * image,
                               const typename Dst::raw_elem_t * offsets,
                               const DeformPack2D &             geometry,
                               int64_t                          first_pixel,
                               int64_t                          rows,
                               Dst                              dst) {
    using T          = typename Dst::raw_elem_t;
    constexpr int MB = Dst::logical_tile_r, KB = Dst::logical_tile_c;
    static_assert(KB == 8 && MB <= 16);
    if (geometry.channels % KB) {
        return scalar::spe_deform_im2col_pack_2d<Dst>(image, offsets, geometry, first_pixel, rows, dst);
    }
    // One vector spans complete K blocks. With <=64 lanes, the largest
    // relative byte index is (7*16*8+7)*4, independent of the full K.
    const size_t lanes = std::min<size_t>(64, __riscv_vsetvlmax_e32m2());
    const auto   id    = __riscv_vid_v_u16m1(lanes);
    const auto   block = __riscv_vand_vx_u16m1(id, 0xfff8, lanes);
    const auto   index = __riscv_vmul_vx_u16m1(
        __riscv_vadd_vv_u16m1(id, __riscv_vmul_vx_u16m1(block, MB - 1, lanes), lanes), sizeof(T), lanes);
    const auto store = [&](T * row, int64_t first_k, const deform_detail::Sample<T> & sample) {
        for (int64_t c = 0; c < geometry.channels; c += lanes) {
            const size_t vl    = std::min<size_t>(geometry.channels - c, lanes);
            auto         value = __riscv_vfmv_v_f_f32m2(0.f, vl);
            for (int i = 0; i < sample.count; ++i) {
                value =
                    __riscv_vfmacc_vf_f32m2(value, sample.weights[i], detail::LoadFloat(sample.pixels[i] + c, vl), vl);
            }
            auto * dst = row + (first_k + c) / KB * MB * KB;
            if constexpr (std::is_same_v<T, float>) {
                __riscv_vsuxei16_v_f32m2(dst, index, value, vl);
            } else {
                __riscv_vsuxei16_v_f16m1(dst, index, __riscv_vfncvt_f_f_w_f16m1(value, vl), vl);
            }
        }
    };
    deform_detail::Pack<T, MB, KB>(image, offsets, geometry, first_pixel, rows, dst.data(), store);
}

#define INSTANTIATE(T, MB) \
    template decltype(spe_deform_im2col_pack_2d<Panel<T, MB, 8>>) spe_deform_im2col_pack_2d<Panel<T, MB, 8>>
INSTANTIATE(_spe_fp16_, 16);
INSTANTIATE(_spe_fp16_, 8);
INSTANTIATE(float, 8);
#undef INSTANTIATE

}  // namespace mlir::speir::spekernel_ext::rvv
