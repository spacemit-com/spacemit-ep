// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_ext.h"

#include <cstdint>
#include <cstring>

namespace mlir::speir::spekernel_ext::scalar {
namespace {

// Materialize each product in target dtype before the final add/sub so FP32
// never contracts into FMA and both FP16 and FP32 stay bit-exact with staged
// binary kernels.
template <typename T> inline T Product(T a, T b) {
    volatile float p = static_cast<float>(a) * static_cast<float>(b);
    return static_cast<T>(p);
}

}  // namespace

template <typename T>
void spe_rotary_non_interleaved(const void * src,
                                const void * cos_ptr,
                                const void * sin_ptr,
                                void *       dst,
                                int64_t      rows,
                                int64_t      src_row_stride_bytes,
                                int64_t      dst_row_stride_bytes,
                                int64_t      cos_row_stride_bytes,
                                int64_t      sin_row_stride_bytes,
                                int64_t      half,
                                int64_t      tail_bytes) {
    if (rows <= 0) {
        return;
    }
    const auto *  src_bytes   = static_cast<const uint8_t *>(src);
    const auto *  cos_bytes   = static_cast<const uint8_t *>(cos_ptr);
    const auto *  sin_bytes   = static_cast<const uint8_t *>(sin_ptr);
    auto *        dst_bytes   = static_cast<uint8_t *>(dst);
    const int64_t tail_offset = 2 * half * static_cast<int64_t>(sizeof(T));

    for (int64_t r = 0; r < rows; ++r) {
        if (half > 0) {
            const auto * src_row = reinterpret_cast<const T *>(src_bytes + r * src_row_stride_bytes);
            auto *       dst_row = reinterpret_cast<T *>(dst_bytes + r * dst_row_stride_bytes);
            const auto * c_row   = reinterpret_cast<const T *>(cos_bytes + r * cos_row_stride_bytes);
            const auto * s_row   = reinterpret_cast<const T *>(sin_bytes + r * sin_row_stride_bytes);
            for (int64_t p = 0; p < half; ++p) {
                const T a         = src_row[p];
                const T z         = src_row[p + half];
                const T c         = c_row[p];
                const T s         = s_row[p];
                const T ac        = Product<T>(a, c);
                const T zs        = Product<T>(z, s);
                const T zc        = Product<T>(z, c);
                const T as        = Product<T>(a, s);
                dst_row[p]        = static_cast<T>(static_cast<float>(ac) - static_cast<float>(zs));
                dst_row[p + half] = static_cast<T>(static_cast<float>(zc) + static_cast<float>(as));
            }
        }
        if (tail_bytes > 0) {
            std::memcpy(dst_bytes + r * dst_row_stride_bytes + tail_offset,
                        src_bytes + r * src_row_stride_bytes + tail_offset, static_cast<size_t>(tail_bytes));
        }
    }
}

template void spe_rotary_non_interleaved<float>(const void *,
                                                const void *,
                                                const void *,
                                                void *,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t);

template void spe_rotary_non_interleaved<_spe_fp16_>(const void *,
                                                     const void *,
                                                     const void *,
                                                     void *,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t,
                                                     int64_t);

}  // namespace mlir::speir::spekernel_ext::scalar
