// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.
#include "asm/spe_memcpy2d_quantize_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
using namespace pointwise_detail;
namespace geometry = mlir::speir::spekernel_ext::pointwise_detail;

template <typename in_type, typename out_type>
void spe_requantize_2d(void *  in,
                       int64_t in_offset,
                       int64_t in_stride,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_stride,
                       int64_t x0,
                       int64_t x1,
                       float   in_scale,
                       int32_t in_zero_point,
                       float   out_scale,
                       int32_t out_zero_point) {
    if (geometry::Empty(x0, x1)) {
        return;
    }
    const float ratio      = in_scale / out_scale;
    auto *      input_ptr  = geometry::Row<in_type>(in, in_offset, in_stride, 0);
    auto *      output_ptr = geometry::Row<out_type>(out, out_offset, out_stride, 0);
    if constexpr (std::is_same_v<in_type, int8_t>) {
        _spe_memcpy2d_quantize_s8(input_ptr, in_stride, output_ptr, out_stride, x0, x1, ratio,
                                  static_cast<int8_t>(in_zero_point), static_cast<int8_t>(out_zero_point));
    } else {
        const float merged_zp = static_cast<float>(out_zero_point) - static_cast<float>(in_zero_point) * ratio;
        for (int64_t row = 0; row < x0; ++row) {
            auto * src       = geometry::Row<in_type>(in, in_offset, in_stride, row);
            auto * dst       = geometry::Row<out_type>(out, out_offset, out_stride, row);
            auto   remaining = x1;
            // The legacy u8 wrapper processed only its first VL; cover the entire row.
            for (int64_t vl; remaining > 0; remaining -= vl, src += vl, dst += vl) {
                _spe_memcpy2d_quantize_u8(src, dst, remaining, vl, ratio, merged_zp);
            }
        }
    }
}

template void spe_requantize_2d<int8_t, int8_t>(void *,
                                                int64_t,
                                                int64_t,
                                                void *,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                float,
                                                int32_t,
                                                float,
                                                int32_t);
template void spe_requantize_2d<uint8_t, uint8_t>(void *,
                                                  int64_t,
                                                  int64_t,
                                                  void *,
                                                  int64_t,
                                                  int64_t,
                                                  int64_t,
                                                  int64_t,
                                                  float,
                                                  int32_t,
                                                  float,
                                                  int32_t);

}  // namespace mlir::speir::spekernel_ext::rvv
