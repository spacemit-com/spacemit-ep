// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "deform_im2col_pack.h"

namespace mlir::speir::spekernel_ext::scalar {

template <class Dst>
void spe_deform_im2col_pack_2d(const typename Dst::raw_elem_t * image,
                               const typename Dst::raw_elem_t * offsets,
                               const DeformPack2D &             geometry,
                               int64_t                          first_pixel,
                               int64_t                          rows,
                               Dst                              dst) {
    using T          = typename Dst::raw_elem_t;
    constexpr int MB = Dst::logical_tile_r, KB = Dst::logical_tile_c;
    const auto    store = [&](T * row, int64_t first_k, const deform_detail::Sample<T> & sample) {
        // A channel tail can share a KB block with the next spatial tap.
        for (int64_t c = 0; c < geometry.channels; ++c) {
            float value = 0.f;
            for (int i = 0; i < sample.count; ++i) {
                value = std::fma(sample.weights[i], float(sample.pixels[i][c]), value);
            }
            const auto k                   = first_k + c;
            row[k / KB * MB * KB + k % KB] = static_cast<T>(value);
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

}  // namespace mlir::speir::spekernel_ext::scalar
