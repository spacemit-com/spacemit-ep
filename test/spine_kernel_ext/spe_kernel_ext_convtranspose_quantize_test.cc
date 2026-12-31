// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "spe_kernel_ext.h"

using mlir::speir::spekernel_ext::Panel;

namespace {
namespace sk  = mlir::speir::spekernel;
namespace ext = mlir::speir::spekernel_ext;
using Pair    = std::array<int64_t, 2>;
using Triple  = std::array<int64_t, 3>;

template <typename Fn> void ForEachBackend(Fn fn) {
    {
        SCOPED_TRACE("scalar");
        fn(std::false_type{});
    }
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    {
        SCOPED_TRACE("rvv");
        fn(std::true_type{});
    }
#endif
}

template <int KH, int KW, int SH, int SW, int DH = 1, int DW = 1, bool Fixed = true> void CheckIntegerCol2im() {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv    = decltype(rvv_tag)::value;
        auto           common_fn = &sk::scalar::spe_col2im_2d_nc_common<int32_t, int32_t>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            common_fn = &sk::rvv::spe_col2im_2d_nc_common<int32_t, int32_t>;
        }
#endif
        constexpr int64_t    channels = 35;
        const Pair           input{ 4, 5 }, start{ 1, 1 }, size{ 2, 3 }, origin{ 1, 2 };
        const Pair           output{ 4 * SH + KH * DH, 5 * SW + KW * DW };
        const Triple         stride{ size[1] * (channels + 3) + 5, channels + 3,
                             size[0] * (size[1] * (channels + 3) + 5) + 11 };
        const Pair           pitch{ output[1] * (channels + 4) + 7, channels + 4 };
        std::vector<int32_t> col(KH * KW * stride[2] + 13, -99);
        for (int64_t t = 0; t < KH * KW; ++t) {
            for (int64_t h = 0; h < size[0]; ++h) {
                for (int64_t w = 0; w < size[1]; ++w) {
                    for (int64_t c = 0; c < channels; ++c) {
                        col[t * stride[2] + h * stride[0] + w * stride[1] + c] =
                            (t % 2 ? -1 : 1) * ((1 << 24) + 2 * c + 1);
                    }
                }
            }
        }
        const auto           col_before = col;
        std::vector<int32_t> initial(output[0] * pitch[0] + 17, -123);
        for (int64_t h = 0; h < output[0]; ++h) {
            for (int64_t w = 0; w < output[1]; ++w) {
                for (int64_t c = 0; c < channels; ++c) {
                    initial[h * pitch[0] + w * pitch[1] + c] = 7 + c;
                }
            }
        }
        // I64 scatter visits all source coordinates independently of clipped kernel intervals.
        std::vector<int64_t> expected(initial.begin(), initial.end());
        for (int64_t t = 0; t < KH * KW; ++t) {
            for (int64_t h = 0; h < size[0]; ++h) {
                for (int64_t w = 0; w < size[1]; ++w) {
                    const auto ih = start[0] + h, iw = start[1] + w;
                    const auto oh = ih * SH - 1 + (t / KW) * DH - origin[0];
                    const auto ow = iw * SW - 2 + (t % KW) * DW - origin[1];
                    if (ih < 0 || ih >= input[0] || iw < 0 || iw >= input[1] || oh < 0 || oh >= output[0] || ow < 0 ||
                        ow >= output[1]) {
                        continue;
                    }
                    for (int64_t c = 0; c < channels; ++c) {
                        expected[oh * pitch[0] + ow * pitch[1] + c] +=
                            col[t * stride[2] + h * stride[0] + w * stride[1] + c];
                    }
                }
            }
        }
        auto check = [&](const std::vector<int32_t> & actual) {
            EXPECT_EQ(std::vector<int64_t>(actual.begin(), actual.end()), expected)
                << "integer contributions retain low bits and leave all pitched guards untouched";
        };
        auto actual = initial;
        common_fn(col.data(), actual.data(), input, start, size, stride, 0, KH * KW, origin, output, pitch, channels,
                  KH, KW, SH, SW, DH, DW, 1, 2);
        check(actual);
        if constexpr (Fixed) {
            auto fixed_fn = &sk::scalar::spe_col2im_2d_nc<int32_t, int32_t, KH, KW, SH, SW>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
            if constexpr (UseRvv) {
                fixed_fn = &sk::rvv::spe_col2im_2d_nc<int32_t, int32_t, KH, KW, SH, SW>;
            }
#endif
            actual = initial;
            fixed_fn(col.data(), actual.data(), input, start, size, stride, 0, KH * KW, origin, output, pitch, channels,
                     1, 2);
            check(actual);
        }
        actual = initial;
        for (int64_t t = 0; t < KH * KW; ++t) {
            for (int64_t h = 0; h < size[0]; ++h) {
                common_fn(col.data() + t * stride[2] + h * stride[0], actual.data(), input, { start[0] + h, start[1] },
                          { 1, size[1] }, stride, t, 1, origin, output, pitch, channels, KH, KW, SH, SW, DH, DW, 1, 2);
            }
        }
        check(actual);
        EXPECT_EQ(col, col_before);
    });
}

TEST(ConvTransposeQuantizedCol2im, AllFixedGeometriesPreserveIntegerBitsAndPitches) {
    CheckIntegerCol2im<2, 2, 2, 2>();
    CheckIntegerCol2im<3, 3, 3, 3>();
    CheckIntegerCol2im<4, 4, 4, 4>();
    CheckIntegerCol2im<8, 8, 8, 8>();
    CheckIntegerCol2im<1, 4, 1, 1>();
    CheckIntegerCol2im<1, 8, 1, 8>();
}

TEST(ConvTransposeQuantizedCol2im, CommonHandlesDilationAndDeferredWindows) {
    CheckIntegerCol2im<3, 2, 2, 3, 2, 2, false>();
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        auto           fn     = &sk::scalar::spe_col2im_2d_nc_common<int32_t, int32_t>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            fn = &sk::rvv::spe_col2im_2d_nc_common<int32_t, int32_t>;
        }
#endif
        fn(nullptr, nullptr, { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0, 0 }, 0, 0, { 0, 0 }, { 0, 0 }, { 0, 0 }, 0, 0, 0, 0,
           0, 0, 0, 0, 0);
    });
}

TEST(ConvTransposeQuantizedPack, GroupsAndBothChannelTailsRemainIndependent) {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool    UseRvv = decltype(rvv_tag)::value;
        constexpr int64_t G = 2, IC = 34, OC = 70, KH = 2, KW = 3, NB = 32, KB = 16;
        constexpr int64_t ICG = IC / G, OCG = OC / G, NC = 2, KC = 2;
        auto              pack_fn = &ext::scalar::spe_conv2d_transpose_mmt4d_pack_weight<Panel<int8_t, NB, KB>>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            pack_fn = &ext::rvv::spe_conv2d_transpose_mmt4d_pack_weight<Panel<int8_t, NB, KB>>;
        }
#endif
        std::vector<int8_t> weight(IC * OCG * KH * KW);
        for (size_t i = 0; i < weight.size(); ++i) {
            weight[i] = static_cast<int8_t>(static_cast<int>(i % 256) - 128);
        }
        const auto          before = weight;
        std::vector<int8_t> actual(G * KH * KW * NC * KC * NB * KB + 17, -99);
        auto                expected = actual;
        std::fill(expected.begin(), expected.end() - 17, 0);
        for (int64_t i = 0; i < IC; ++i) {
            for (int64_t o = 0; o < OCG; ++o) {
                for (int64_t t = 0; t < KH * KW; ++t) {
                    const auto g = i / ICG, k = i % ICG;
                    const auto block = (((g * KH * KW + t) * NC + o / NB) * KC + k / KB) * NB * KB;
                    expected[block + (o % NB) * KB + k % KB] = weight[(i * OCG + o) * KH * KW + t];
                }
            }
        }
        pack_fn(weight.data(), Panel<int8_t, NB, KB>(actual.data()), IC, OC, KH, KW, G);
        EXPECT_EQ(actual, expected);
        EXPECT_EQ(weight, before);
    });
}

TEST(ConvTransposeQuantizedFinalize, RoundsBeforeOddZeroPointAndSaturatesWithoutOverflow) {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv      = decltype(rvv_tag)::value;
        auto           finalize_fn = &sk::scalar::spe_conv2d_transpose_finalize_quantize;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            finalize_fn = &sk::rvv::spe_conv2d_transpose_finalize_quantize;
        }
#endif
        constexpr int64_t    channels = 35;
        const Pair           size{ 2, 3 }, ap{ 137, 43 }, op{ 149, 47 };
        std::vector<int32_t> acc(280, 0);
        std::vector<float>   scale(channels, 0.5f), bias(channels, 0.0f);
        for (int64_t c = 0; c < channels; ++c) {
            bias[c] = float(c % 5 - 2) * 0.5f;
        }
        scale[0] = scale[1] = std::numeric_limits<float>::max();
        for (int64_t h = 0; h < size[0]; ++h) {
            for (int64_t w = 0; w < size[1]; ++w) {
                for (int64_t c = 0; c < channels; ++c) {
                    acc[h * ap[0] + w * ap[1] + c] = c == 0 ? INT32_MAX : c == 1 ? INT32_MIN : 2 * (c % 9) - 9;
                }
            }
        }
        // An output hole still receives bias and the output zero point exactly once.
        std::fill(acc.begin(), acc.begin() + channels, 0);
        for (bool with_bias : { false, true }) {
            for (int8_t zp : { int8_t{ 7 }, int8_t{ -3 } }) {
                std::vector<int8_t> actual(320, -99);
                auto                expected = actual;
                for (int64_t h = 0; h < size[0]; ++h) {
                    for (int64_t w = 0; w < size[1]; ++w) {
                        for (int64_t c = 0; c < channels; ++c) {
                            volatile float product = float(acc[h * ap[0] + w * ap[1] + c]) * scale[c];
                            const double   v       = product + (with_bias ? bias[c] : 0.0f);
                            // An independent ties-to-even oracle, without ambient rounding-mode dependence.
                            const double   lo = std::floor(v), fraction = v - lo;
                            const double   rounded = fraction < 0.5                      ? lo :
                                                     fraction > 0.5                      ? lo + 1 :
                                                     std::fmod(std::abs(lo), 2.0) == 0.0 ? lo :
                                                                                           lo + 1;
                            expected[h * op[0] + w * op[1] + c] =
                                static_cast<int8_t>(std::clamp(rounded + zp, -128.0, 127.0));
                        }
                    }
                }
                finalize_fn(acc.data(), with_bias ? bias.data() : nullptr, scale.data(), actual.data(), size, ap, op,
                            channels, zp);
                EXPECT_EQ(actual, expected)
                    << "finalize uses one RNE, integer zero point, independent pitches and safe saturation";
            }
        }
    });
}

TEST(ConvTransposeQuantizedFinalize, MultiplyAndAddHaveSeparateFloatRounding) {
    // The rounded product plus bias is exactly 0.5. A contracted FMA instead
    // retains the product low bits and rounds the final value to 1.
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv      = decltype(rvv_tag)::value;
        auto           finalize_fn = &sk::scalar::spe_conv2d_transpose_finalize_quantize;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            finalize_fn = &sk::rvv::spe_conv2d_transpose_finalize_quantize;
        }
#endif
        const int32_t acc    = 257;
        const float   scale  = 0.500000059604644775390625f;
        const float   bias   = -128.0000152587890625f;
        int8_t        output = 0;
        finalize_fn(&acc, &bias, &scale, &output, { 1, 1 }, { 1, 1 }, { 1, 1 }, 1, 0);
        EXPECT_EQ(output, 0);
    });
}
}  // namespace
