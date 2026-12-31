// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "spe_kernel_ext.h"
#include "spert_arch_info.h"
#include <gtest/gtest.h>

namespace {
namespace ext = mlir::speir::spekernel_ext;

template <typename T> T StagedProduct(T a, T b) {
    volatile float p = static_cast<float>(a) * static_cast<float>(b);
    return static_cast<T>(p);
}

template <typename T>
void ReferenceNonInterleaved(const uint8_t * src_bytes,
                             const uint8_t * cos_bytes,
                             const uint8_t * sin_bytes,
                             uint8_t *       dst_bytes,
                             int64_t         rows,
                             int64_t         src_stride,
                             int64_t         dst_stride,
                             int64_t         cos_stride,
                             int64_t         sin_stride,
                             int64_t         half,
                             int64_t         tail_bytes) {
    const int64_t tail_offset = 2 * half * static_cast<int64_t>(sizeof(T));
    for (int64_t r = 0; r < rows; ++r) {
        const auto * s = reinterpret_cast<const T *>(src_bytes + r * src_stride);
        const auto * c = reinterpret_cast<const T *>(cos_bytes + r * cos_stride);
        const auto * t = reinterpret_cast<const T *>(sin_bytes + r * sin_stride);
        auto *       d = reinterpret_cast<T *>(dst_bytes + r * dst_stride);
        for (int64_t p = 0; p < half; ++p) {
            const T ac  = StagedProduct<T>(s[p], c[p]);
            const T zs  = StagedProduct<T>(s[p + half], t[p]);
            const T zc  = StagedProduct<T>(s[p + half], c[p]);
            const T as  = StagedProduct<T>(s[p], t[p]);
            d[p]        = static_cast<T>(static_cast<float>(ac) - static_cast<float>(zs));
            d[p + half] = static_cast<T>(static_cast<float>(zc) + static_cast<float>(as));
        }
        if (tail_bytes > 0) {
            std::memcpy(dst_bytes + r * dst_stride + tail_offset, src_bytes + r * src_stride + tail_offset,
                        static_cast<size_t>(tail_bytes));
        }
    }
}

template <typename T>
void VerifyKernelBitExact(ext::spe_rotary_non_interleaved_fn fn,
                          int64_t                            rows,
                          int64_t                            half,
                          int64_t                            tail_elems,
                          int64_t                            src_extra_elems,
                          int64_t                            dst_extra_elems,
                          bool                               shared_cache,
                          int64_t                            cache_extra_elems) {
    const int64_t dim        = 2 * half + tail_elems;
    const int64_t src_pitch  = (dim + src_extra_elems) * static_cast<int64_t>(sizeof(T));
    const int64_t dst_pitch  = (dim + dst_extra_elems) * static_cast<int64_t>(sizeof(T));
    const int64_t c_pitch    = shared_cache ? 0 : (half + cache_extra_elems) * static_cast<int64_t>(sizeof(T));
    const int64_t s_pitch    = c_pitch;
    const int64_t cache_rows = shared_cache ? 1 : std::max<int64_t>(rows, 1);

    std::vector<uint8_t> src(static_cast<size_t>(std::max<int64_t>(rows, 1) * src_pitch), 0x5a);
    std::vector<uint8_t> cos_buf(static_cast<size_t>(cache_rows * (half + cache_extra_elems) * sizeof(T)), 0x3c);
    std::vector<uint8_t> sin_buf(cos_buf.size(), 0x3c);
    std::vector<uint8_t> dst(static_cast<size_t>(std::max<int64_t>(rows, 1) * dst_pitch), 0xa5);
    std::vector<uint8_t> ref = dst;

    for (int64_t r = 0; r < rows; ++r) {
        auto * row = reinterpret_cast<T *>(src.data() + r * src_pitch);
        for (int64_t d = 0; d < dim; ++d) {
            row[d] = static_cast<T>((static_cast<int>((r * 31 + d * 13) % 41) - 20) * 0.137f + (d % 3) * 0.011f);
        }
    }
    for (int64_t r = 0; r < cache_rows; ++r) {
        auto * c = reinterpret_cast<T *>(cos_buf.data() + r * (half + cache_extra_elems) * sizeof(T));
        auto * t = reinterpret_cast<T *>(sin_buf.data() + r * (half + cache_extra_elems) * sizeof(T));
        for (int64_t p = 0; p < half; ++p) {
            const float angle = static_cast<float>(r * half + p) * 0.173f - 1.2f;
            c[p]              = static_cast<T>(std::cos(angle));
            t[p]              = static_cast<T>(std::sin(angle));
        }
    }

    const int64_t tail_bytes = tail_elems * static_cast<int64_t>(sizeof(T));
    ReferenceNonInterleaved<T>(src.data(), cos_buf.data(), sin_buf.data(), ref.data(), rows, src_pitch, dst_pitch,
                               c_pitch, s_pitch, half, tail_bytes);
    fn(src.data(), cos_buf.data(), sin_buf.data(), dst.data(), rows, src_pitch, dst_pitch, c_pitch, s_pitch, half,
       tail_bytes);
    EXPECT_EQ(dst, ref);
}

TEST(SpeRotaryEmbeddingTest, ScalarBitExactAcrossGeometriesStridesAndTails) {
    auto fn_f32 = ext::get_spe_rotary_non_interleaved_function(0, typeid(float));
    auto fn_f16 = ext::get_spe_rotary_non_interleaved_function(0, typeid(_spe_fp16_));
    ASSERT_NE(fn_f32, nullptr);
    ASSERT_NE(fn_f16, nullptr);

    struct Case {
        int64_t rows, half, tail, src_extra, dst_extra, cache_extra;
        bool    shared;
    };

    const std::vector<Case> cases{
        { 0,  5,  0, 0,   0, 0, true  }, // empty
        { 3,  5,  0, 0,   0, 0, true  }, // S=5, H=3, D=10 rank-3 heads
        { 5,  5,  2, 20,  4, 3, false }, // rank-4 pitched src/dst/cache + tail
        { 16, 36, 0, 0,   0, 0, true  }, // D=72, H=16 rank-3 heads
        { 16, 36, 8, 144, 0, 7, true  }, // D=72+tail, non-compact src stride
        { 7,  65, 3, 19,  5, 9, false }, // half=65 (multi-VL tail on K1 & K3)
    };
    for (const auto & c : cases) {
        VerifyKernelBitExact<float>(fn_f32, c.rows, c.half, c.tail, c.src_extra, c.dst_extra, c.shared, c.cache_extra);
        VerifyKernelBitExact<_spe_fp16_>(fn_f16, c.rows, c.half, c.tail, c.src_extra, c.dst_extra, c.shared,
                                         c.cache_extra);
    }
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(SpeRotaryEmbeddingTest, RvvBitExactMatchesScalarAcrossAllLanes) {
    SpineArchInfoDef arch{ .value = 0 };
    arch.fields.core_ext_info.fields.rvv = 1;
    auto fn_f32                          = ext::get_spe_rotary_non_interleaved_function(arch.value, typeid(float));
    auto fn_f16                          = ext::get_spe_rotary_non_interleaved_function(arch.value, typeid(_spe_fp16_));
    ASSERT_EQ(fn_f32, &mlir::speir::spekernel::rvv::spe_rotary_non_interleaved<float>);
    ASSERT_EQ(fn_f16, &mlir::speir::spekernel::rvv::spe_rotary_non_interleaved<_spe_fp16_>);

    for (bool shared : { true, false }) {
        for (int64_t half : { int64_t(1), int64_t(5), int64_t(36), int64_t(65) }) {
            VerifyKernelBitExact<float>(fn_f32, 16, half, 4, 24, 8, shared, 5);
            VerifyKernelBitExact<_spe_fp16_>(fn_f16, 16, half, 4, 24, 8, shared, 5);
        }
    }
}
#endif

}  // namespace
