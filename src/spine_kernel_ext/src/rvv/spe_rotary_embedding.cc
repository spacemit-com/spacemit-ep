// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"

#include <cstdint>
#include <riscv_vector.h>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <typename T> struct RotaryTraits;

template <> struct RotaryTraits<float> {
    using Vec = vfloat32m4_t;

    static inline size_t SetVl(size_t n) { return __riscv_vsetvl_e32m4(n); }

    static inline Vec Load(const float * p, size_t vl) { return __riscv_vle32_v_f32m4(p, vl); }

    static inline void Store(float * p, Vec v, size_t vl) { __riscv_vse32_v_f32m4(p, v, vl); }

    static inline Vec Mul(Vec a, Vec b, size_t vl) { return __riscv_vfmul_vv_f32m4(a, b, vl); }

    static inline Vec Add(Vec a, Vec b, size_t vl) { return __riscv_vfadd_vv_f32m4(a, b, vl); }

    static inline Vec Sub(Vec a, Vec b, size_t vl) { return __riscv_vfsub_vv_f32m4(a, b, vl); }
};

template <> struct RotaryTraits<_spe_fp16_> {
    using Vec = vfloat16m4_t;

    static inline size_t SetVl(size_t n) { return __riscv_vsetvl_e16m4(n); }

    static inline Vec Load(const _spe_fp16_ * p, size_t vl) { return __riscv_vle16_v_f16m4(p, vl); }

    static inline void Store(_spe_fp16_ * p, Vec v, size_t vl) { __riscv_vse16_v_f16m4(p, v, vl); }

    static inline Vec Mul(Vec a, Vec b, size_t vl) { return __riscv_vfmul_vv_f16m4(a, b, vl); }

    static inline Vec Add(Vec a, Vec b, size_t vl) { return __riscv_vfadd_vv_f16m4(a, b, vl); }

    static inline Vec Sub(Vec a, Vec b, size_t vl) { return __riscv_vfsub_vv_f16m4(a, b, vl); }
};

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
    using Traits              = RotaryTraits<T>;
    const auto *  src_bytes   = static_cast<const uint8_t *>(src);
    const auto *  cos_bytes   = static_cast<const uint8_t *>(cos_ptr);
    const auto *  sin_bytes   = static_cast<const uint8_t *>(sin_ptr);
    auto *        dst_bytes   = static_cast<uint8_t *>(dst);
    const int64_t tail_offset = 2 * half * static_cast<int64_t>(sizeof(T));

    if (half > 0) {
        if (cos_row_stride_bytes == 0 && sin_row_stride_bytes == 0) {
            // Rank-3 [B, S, H*D] / shared-cache path: keep cos/sin resident in
            // vector registers across all heads for the current position.
            const auto * c_ptr = reinterpret_cast<const T *>(cos_bytes);
            const auto * s_ptr = reinterpret_cast<const T *>(sin_bytes);
            for (int64_t p = 0; p < half;) {
                const size_t vl = Traits::SetVl(static_cast<size_t>(half - p));
                const auto   c  = Traits::Load(c_ptr + p, vl);
                const auto   s  = Traits::Load(s_ptr + p, vl);
                for (int64_t r = 0; r < rows; ++r) {
                    const auto * src_row = reinterpret_cast<const T *>(src_bytes + r * src_row_stride_bytes);
                    auto *       dst_row = reinterpret_cast<T *>(dst_bytes + r * dst_row_stride_bytes);
                    const auto   a       = Traits::Load(src_row + p, vl);
                    const auto   z       = Traits::Load(src_row + half + p, vl);
                    const auto   ac      = Traits::Mul(a, c, vl);
                    const auto   zs      = Traits::Mul(z, s, vl);
                    Traits::Store(dst_row + p, Traits::Sub(ac, zs, vl), vl);
                    const auto zc = Traits::Mul(z, c, vl);
                    const auto as = Traits::Mul(a, s, vl);
                    Traits::Store(dst_row + half + p, Traits::Add(zc, as, vl), vl);
                }
                p += static_cast<int64_t>(vl);
            }
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                const auto * src_row = reinterpret_cast<const T *>(src_bytes + r * src_row_stride_bytes);
                auto *       dst_row = reinterpret_cast<T *>(dst_bytes + r * dst_row_stride_bytes);
                const auto * c_row   = reinterpret_cast<const T *>(cos_bytes + r * cos_row_stride_bytes);
                const auto * s_row   = reinterpret_cast<const T *>(sin_bytes + r * sin_row_stride_bytes);
                for (int64_t p = 0; p < half;) {
                    const size_t vl = Traits::SetVl(static_cast<size_t>(half - p));
                    const auto   c  = Traits::Load(c_row + p, vl);
                    const auto   s  = Traits::Load(s_row + p, vl);
                    const auto   a  = Traits::Load(src_row + p, vl);
                    const auto   z  = Traits::Load(src_row + half + p, vl);
                    const auto   ac = Traits::Mul(a, c, vl);
                    const auto   zs = Traits::Mul(z, s, vl);
                    Traits::Store(dst_row + p, Traits::Sub(ac, zs, vl), vl);
                    const auto zc = Traits::Mul(z, c, vl);
                    const auto as = Traits::Mul(a, s, vl);
                    Traits::Store(dst_row + half + p, Traits::Add(zc, as, vl), vl);
                    p += static_cast<int64_t>(vl);
                }
            }
        }
    }

    if (tail_bytes > 0) {
        for (int64_t r = 0; r < rows; ++r) {
            spekernel::rvv::spe_memcpy(dst_bytes + r * dst_row_stride_bytes + tail_offset,
                                       src_bytes + r * src_row_stride_bytes + tail_offset,
                                       static_cast<size_t>(tail_bytes));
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

}  // namespace mlir::speir::spekernel_ext::rvv
