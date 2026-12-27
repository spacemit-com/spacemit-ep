// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::scalar {

template <class Dst>
void spe_direct_conv2d_pack(const typename Dst::raw_elem_t * data_im,
                            Dst                              dst,
                            std::array<int64_t, 2>           i_size,
                            std::array<int64_t, 2>           i_stride,
                            std::array<int64_t, 2>           o_start,
                            std::array<int64_t, 3>           o_size,
                            int64_t                          pad_t,
                            int64_t                          pad_l,
                            int64_t                          input_channels,
                            const typename Dst::raw_elem_t * pad) {
    using T = typename Dst::raw_elem_t;
    detail::PackDirectConvRows<ConstPackedPtr<T, Tile2D<1, 1>>, Dst, spekernel::scalar::spe_pack_v2,
                               spekernel::scalar::spe_pack_slide_v2, spekernel::scalar::spe_fill_n<sizeof(T)>>(
        data_im, dst.data(), i_size, i_stride, o_start, o_size, pad_t, pad_l, input_channels, pad);
}

template decltype(spe_direct_conv2d_pack<Panel<_spe_fp16_, 16, 8>>) spe_direct_conv2d_pack<Panel<_spe_fp16_, 16, 8>>;
template decltype(spe_direct_conv2d_pack<Panel<int8_t, 16, 16>>)    spe_direct_conv2d_pack<Panel<int8_t, 16, 16>>;
template decltype(spe_direct_conv2d_pack<Panel<int8_t, 8, 8>>)      spe_direct_conv2d_pack<Panel<int8_t, 8, 8>>;

}  // namespace mlir::speir::spekernel_ext::scalar
