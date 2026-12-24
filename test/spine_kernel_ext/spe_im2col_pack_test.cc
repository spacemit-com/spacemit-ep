// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <vector>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_cxx_helper.h"
#include "spe_kernel_cxx_v2.h"
#include "spert_arch_info.h"
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
#include <riscv_vector.h>
#endif

namespace {
namespace sk = mlir::speir::spekernel;
using namespace mlir::speir;
using namespace cinn::backends;

template <int64_t kh = 3, int64_t kw = 4>
void CheckWindows(const sk::spe_im2col_pack_2d_function_def & pack,
                  int64_t                                     pixel_pitch,
                  int64_t                                     out_w,
                  int64_t                                     start,
                  int64_t                                     count,
                  int64_t                                     panel_pitch = 64,
                  const std::array<int64_t, 4> &              padding     = {}) {
    SCOPED_TRACE(::testing::Message() << "pixel_pitch=" << pixel_pitch << " out_w=" << out_w << " start=" << start
                                      << " count=" << count);
    constexpr int64_t mb = 8, kb = 8, in_offset = 11, out_offset = 7;
    constexpr int8_t  pad = -17, guard = 109;
    const auto [left, right, top, bottom] = padding;
    const int64_t                out_h    = (start + count + out_w - 1) / out_w;
    const std::array<int64_t, 2> in_shape{ 2 * (out_h - 1) + kh - top - bottom, 2 * (out_w - 1) + kw - left - right };
    const std::array<int64_t, 2> out_shape{ out_h, out_w };
    const std::array<int64_t, 2> in_stride{ in_shape[1] * pixel_pitch + 13, pixel_pitch };
    const int64_t                k_width = kw * pixel_pitch, k_size = kh * k_width;
    const int64_t                kc = (k_size + kb - 1) / kb, mc = (count + mb - 1) / mb;
    const std::array<int64_t, 2> out_stride{ kc * panel_pitch + 19, panel_pitch };
    std::vector<int8_t>          input(in_offset + in_shape[0] * in_stride[0] + 23, guard);
    for (int64_t h = 0; h < in_shape[0]; ++h) {
        for (int64_t w = 0; w < in_shape[1]; ++w) {
            for (int64_t c = 0; c < pixel_pitch; ++c) {
                input[in_offset + h * in_stride[0] + w * pixel_pitch + c] =
                    c == 3 ? pad : static_cast<int8_t>((h * 53 + w * 29 + c * 11) % 127 - 63);
            }
        }
    }
    const auto          original = input;
    std::vector<int8_t> expected(out_offset + mc * out_stride[0] + 29, guard), actual = expected, scalar = expected;
    // Flatten each NHWC window before padding K to a full block. Unused
    // M lanes also carry the nonzero input zero point.
    for (int64_t m = 0; m < mc * mb; ++m) {
        const int64_t pos = start + m;
        for (int64_t k = 0; k < kc * kb; ++k) {
            const int64_t dst = out_offset + m / mb * out_stride[0] + k / kb * out_stride[1] + m % mb * kb + k % kb;
            const int64_t h   = 2 * (pos / out_w) + k / k_width - top;
            const int64_t w   = 2 * (pos % out_w) + k % k_width / pixel_pitch - left;
            const int64_t c   = k % pixel_pitch;
            expected[dst]     = m < count && k < k_size && h >= 0 && h < in_shape[0] && w >= 0 && w < in_shape[1] ?
                                    input[in_offset + h * in_stride[0] + w * pixel_pitch + c] :
                                    pad;
        }
    }
    int8_t padding_value = pad;
    sk::scalar::spe_im2col_pack_2d_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<8, 8>>, kh, kw, 2,
                                      2, 1, 1>(ConstPackedPtr<int8_t, Tile2D<1, 1>>(input.data() + in_offset),
                                               in_stride, PackedPtr<int8_t, Tile2D<8, 8>>(scalar.data() + out_offset),
                                               out_stride, in_shape, out_shape, left, right, top, bottom, start, count,
                                               &padding_value);
    pack(input.data(), in_offset, in_stride, actual.data(), out_offset, out_stride, in_shape.data(), out_shape.data(),
         left, right, top, bottom, start, count, &padding_value);
    EXPECT_EQ(expected, scalar);
    EXPECT_EQ(scalar, actual);
    EXPECT_EQ(original, input);
}

void CheckRanges(const sk::spe_im2col_pack_2d_function_def & pack) {
    CheckWindows(pack, 4, 17, 2, 19);  // Full C4 vectors, row-crossing MB, final M tail.
    CheckWindows(pack, 4, 3, 1, 10);   // One MB crosses several output rows.
    CheckWindows(pack, 5, 5, 3, 11);   // Non-C4 pitch and a K tail after flattening the whole window.
    CheckWindows(pack, 4, 3, 2, 0);    // Empty range leaves every guard untouched.
}

TEST(SpeIm2colPackTest, ScalarMatchesPitchedWindowsAndLeavesGuardsUntouched) {
    const auto pack = sk::get_spe_im2col_pack_2d_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                             PackedPtr<int8_t, Tile2D<8, 8>>, 3, 4, 2, 2, 1, 1>(0);
    ASSERT_TRUE(pack);
    CheckRanges(pack);
}

TEST(SpeIm2colPackTest, ArtifactSelectionUsesRvvAcrossVectorLengthsAndPreservesIme2) {
    for (const uint8_t vector_bytes : { 16, 32, 64, 128 }) {
        SpineArchInfoDef info{};
        info.fields.vector_info              = vector_bytes;
        info.fields.core_ext_info.fields.rvv = 1;
        info.fields.core_ext_info.fields.ime = 3;
        const auto selected = SelectSpeIm2colPack2dNs({ info.value, kSpeKernelRvv }, 1, 8, 8, 3, 4, 2, 2, 1, 1);
        EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernel);
        EXPECT_EQ(selected.arch, SpeKernelArch::kRvv);
        EXPECT_EQ(SelectSpeIm2colPack2dNs({ info.value, 0 }, 1, 8, 8, 3, 4, 2, 2, 1, 1).arch, SpeKernelArch::kScalar);
        EXPECT_EQ(SelectSpeIm2colPack2dNs({ info.value, kSpeKernelRvv }, 1, 8, 8, 6, 6, 2, 2, 1, 1).arch,
                  SpeKernelArch::kRvv);
        EXPECT_EQ(SelectSpeIm2colPack2dNs({ info.value, 0 }, 1, 8, 8, 6, 6, 2, 2, 1, 1).arch, SpeKernelArch::kScalar);
        const auto wide = SelectSpeIm2colPack2dNs({ info.value, kSpeKernelIme2 }, 1, 16, 16, 3, 4, 2, 2, 1, 1);
        EXPECT_EQ(wide.arch, vector_bytes == 128 ? SpeKernelArch::kIme2 : SpeKernelArch::kScalar);
    }
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(SpeIm2colPackTest, PublicGetterSelectsRvvAndMatchesScalarWindows) {
    SpineArchInfoDef info{};
    info.fields.vector_info              = __riscv_vlenb();
    info.fields.core_ext_info.fields.rvv = 1;
    auto pack                            = sk::get_spe_im2col_pack_2d_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                                                  PackedPtr<int8_t, Tile2D<8, 8>>, 3, 4, 2, 2, 1, 1>(info.value);
    auto scalar                          = sk::get_spe_im2col_pack_2d_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                                                  PackedPtr<int8_t, Tile2D<8, 8>>, 3, 4, 2, 2, 1, 1>(0);
    ASSERT_TRUE(pack);
    ASSERT_TRUE(scalar);
    using Entry =
        void (*)(void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &,
                 const int64_t *, const int64_t *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void *);
    ASSERT_NE(pack.target<Entry>(), nullptr);
    ASSERT_NE(scalar.target<Entry>(), nullptr);
    EXPECT_NE(*pack.target<Entry>(), *scalar.target<Entry>());
    CheckRanges(pack);
}

TEST(SpeIm2colPackTest, SixBySixRvvMatchesScalarAndPreservesPanelGaps) {
    SpineArchInfoDef info{};
    info.fields.vector_info              = __riscv_vlenb();
    info.fields.core_ext_info.fields.rvv = 1;
    auto pack                            = sk::get_spe_im2col_pack_2d_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                                                  PackedPtr<int8_t, Tile2D<8, 8>>, 6, 6, 2, 2, 1, 1>(info.value);
    auto scalar                          = sk::get_spe_im2col_pack_2d_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                                                  PackedPtr<int8_t, Tile2D<8, 8>>, 6, 6, 2, 2, 1, 1>(0);
    ASSERT_TRUE(pack);
    ASSERT_TRUE(scalar);
    using Entry =
        void (*)(void *, int64_t, const std::array<int64_t, 2> &, void *, int64_t, const std::array<int64_t, 2> &,
                 const int64_t *, const int64_t *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void *);
    ASSERT_NE(pack.target<Entry>(), nullptr);
    ASSERT_NE(scalar.target<Entry>(), nullptr);
    EXPECT_NE(*pack.target<Entry>(), *scalar.target<Entry>());

    CheckWindows<6, 6>(pack, 4, 16, 0, 64);
    CheckWindows<6, 6>(pack, 4, 17, 2, 26, 73);  // Full vector panels, row crossing and M tail.
    CheckWindows<6, 6>(pack, 5, 9, 1, 19, 79);   // Non-C4 geometry also has a K tail.
    CheckWindows<6, 6>(pack, 4, 13, 0, 33, 71, { 1, 2, 2, 1 });
    CheckWindows<6, 6>(pack, 4, 3, 2, 0);
}
#endif
}  // namespace
