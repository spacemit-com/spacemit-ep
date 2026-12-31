// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "spe_kernel_ext.h"

using mlir::speir::spekernel_ext::Panel;

namespace ext = mlir::speir::spekernel_ext;

namespace {
namespace sk = mlir::speir::spekernel;
using Pair   = std::array<int64_t, 2>;
using Triple = std::array<int64_t, 3>;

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

template <typename T> T Value(int64_t i) {
    return static_cast<T>(static_cast<float>((i * 17 + 5) % 61 - 30) * 0.125f);
}

// Scatter original input/tap coordinates into the owned output rectangle.
// This deliberately does not implement the kernel's clipped-window traversal.
template <typename T, typename Out>
void Scatter(const T *          col,
             std::vector<Out> & acc,
             Pair               input,
             Pair               start,
             Pair               size,
             Triple             stride,
             int64_t            first,
             int64_t            count,
             Pair               origin,
             Pair               output,
             Pair               pitch,
             int64_t            channels,
             int64_t            kw,
             Pair               step,
             Pair               dilation,
             Pair               pad) {
    for (int64_t t = first; t < first + count; ++t) {
        for (int64_t h = 0; h < size[0]; ++h) {
            for (int64_t w = 0; w < size[1]; ++w) {
                const int64_t ih = start[0] + h, iw = start[1] + w;
                if (ih < 0 || ih >= input[0] || iw < 0 || iw >= input[1]) {
                    continue;
                }
                const int64_t oh = ih * step[0] - pad[0] + (t / kw) * dilation[0] - origin[0];
                const int64_t ow = iw * step[1] - pad[1] + (t % kw) * dilation[1] - origin[1];
                if (oh < 0 || oh >= output[0] || ow < 0 || ow >= output[1]) {
                    continue;
                }
                for (int64_t c = 0; c < channels; ++c) {
                    auto & value = acc[oh * pitch[0] + ow * pitch[1] + c];
                    value        = static_cast<Out>(
                        static_cast<float>(value) +
                        static_cast<float>(col[h * stride[0] + w * stride[1] + (t - first) * stride[2] + c]));
                }
            }
        }
    }
}

template <typename T, int KH, int KW, int SH, int SW, int DH = 1, int DW = 1, bool Fixed = true, typename Out = float>
void CheckCol2im() {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv    = decltype(rvv_tag)::value;
        auto           common_fn = &sk::scalar::spe_col2im_2d_nc_common<T, Out>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            common_fn = &sk::rvv::spe_col2im_2d_nc_common<T, Out>;
        }
#endif
        const int64_t  c = 35;
        const Pair     input{ 4, 5 }, start{ 1, 1 }, size{ 2, 3 }, origin{ 1, 2 };
        const Pair     output{ 4 * SH + KH * DH, 5 * SW + KW * DW };
        const Triple   stride{ size[1] * (c + 3) + 5, c + 3, size[0] * (size[1] * (c + 3) + 5) + 11 };
        const Pair     pitch{ output[1] * (c + 4) + 7, c + 4 };
        std::vector<T> col(KH * KW * stride[2] + 13, static_cast<T>(-99.0f));
        for (int64_t t = 0; t < KH * KW; ++t) {
            for (int64_t h = 0; h < size[0]; ++h) {
                for (int64_t w = 0; w < size[1]; ++w) {
                    for (int64_t ch = 0; ch < c; ++ch) {
                        col[t * stride[2] + h * stride[0] + w * stride[1] + ch] =
                            Value<T>(t * 29 + h * 19 + w * 7 + ch);
                    }
                }
            }
        }
        const auto       col_before = col;
        std::vector<Out> initial(output[0] * pitch[0] + 17, static_cast<Out>(-123.0f));
        for (int64_t h = 0; h < output[0]; ++h) {
            for (int64_t w = 0; w < output[1]; ++w) {
                for (int64_t ch = 0; ch < c; ++ch) {
                    initial[h * pitch[0] + w * pitch[1] + ch] = static_cast<Out>(0.25f + ch * 0.125f);
                }
            }
        }
        auto expected = initial;
        Scatter(col.data(), expected, input, start, size, stride, 0, KH * KW, origin, output, pitch, c, KW, { SH, SW },
                { DH, DW }, { 1, 2 });
        auto actual = initial;
        common_fn(col.data(), actual.data(), input, start, size, stride, 0, KH * KW, origin, output, pitch, c, KH, KW,
                  SH, SW, DH, DW, 1, 2);
        EXPECT_EQ(actual, expected) << "common preserves partial-contribution and pitch semantics";
        if constexpr (Fixed) {
            auto fixed_fn = &sk::scalar::spe_col2im_2d_nc<T, Out, KH, KW, SH, SW>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
            if constexpr (UseRvv) {
                fixed_fn = &sk::rvv::spe_col2im_2d_nc<T, Out, KH, KW, SH, SW>;
            }
#endif
            actual = initial;
            fixed_fn(col.data(), actual.data(), input, start, size, stride, 0, KH * KW, origin, output, pitch, c, 1, 2);
            EXPECT_EQ(actual, expected) << "fixed agrees with the scatter oracle";
        }
        actual = initial;
        for (int64_t t = 0; t < KH * KW; ++t) {
            for (int64_t h = 0; h < size[0]; ++h) {
                common_fn(col.data() + t * stride[2] + h * stride[0], actual.data(), input, { start[0] + h, start[1] },
                          { 1, size[1] }, stride, t, 1, origin, output, pitch, c, KH, KW, SH, SW, DH, DW, 1, 2);
            }
        }
        EXPECT_EQ(actual, expected) << "partitioning col rows and taps neither loses nor duplicates contributions";
        common_fn(col.data(), actual.data(), input, start, size, stride, 0, KH * KW, origin, output, pitch, c, KH, KW,
                  SH, SW, DH, DW, 1, 2);
        Scatter(col.data(), expected, input, start, size, stride, 0, KH * KW, origin, output, pitch, c, KW, { SH, SW },
                { DH, DW }, { 1, 2 });
        EXPECT_EQ(actual, expected) << "a repeated partial call adds again instead of overwriting";
        EXPECT_EQ(col, col_before);
    });
}

#define GEOMETRY_TEST(NAME, KH, KW, SH, SW)        \
    TEST(Col2im2dNc, NAME##Float32) {              \
        CheckCol2im<float, KH, KW, SH, SW>();      \
    }                                              \
    TEST(Col2im2dNc, NAME##Float16) {              \
        CheckCol2im<_spe_fp16_, KH, KW, SH, SW>(); \
    }
GEOMETRY_TEST(K2S2, 2, 2, 2, 2)
GEOMETRY_TEST(K3S3, 3, 3, 3, 3)
GEOMETRY_TEST(K4S4, 4, 4, 4, 4)
GEOMETRY_TEST(K8S8, 8, 8, 8, 8)
GEOMETRY_TEST(K1X4S1X1, 1, 4, 1, 1)
GEOMETRY_TEST(K1X8S1X8, 1, 8, 1, 8)
#undef GEOMETRY_TEST

TEST(Col2im2dNc, RuntimeDilationAndStridePhases) {
    CheckCol2im<float, 3, 2, 2, 3, 2, 2, false>();
    CheckCol2im<_spe_fp16_, 3, 2, 2, 3, 2, 2, false>();
}

TEST(Col2im2dNc, HalfContributionsAccumulateWithoutHalfRounding) {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        auto           fn     = &sk::scalar::spe_col2im_2d_nc<_spe_fp16_, float, 1, 4, 1, 1>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            fn = &sk::rvv::spe_col2im_2d_nc<_spe_fp16_, float, 1, 4, 1, 1>;
        }
#endif
        std::vector<_spe_fp16_> col(16, static_cast<_spe_fp16_>(0.0f));
        col[3 * 4]     = static_cast<_spe_fp16_>(2048.0f);
        col[2 * 4 + 1] = static_cast<_spe_fp16_>(1.0f);
        col[1 * 4 + 2] = static_cast<_spe_fp16_>(-2048.0f);
        col[3]         = static_cast<_spe_fp16_>(1.0f);
        float acc      = 0;
        fn(col.data(), &acc, { 1, 4 }, { 0, 0 }, { 1, 4 }, { 16, 4, 1 }, 0, 4, { 0, 3 }, { 1, 1 }, { 1, 1 }, 1, 0, 0);
        EXPECT_EQ(acc, 2.0f);
    });
}

TEST(Col2im2dNc, HalfOutputCoversFixedCommonPitchesAndDeferredWindows) {
    CheckCol2im<_spe_fp16_, 2, 2, 2, 2, 1, 1, true, _spe_fp16_>();
    CheckCol2im<_spe_fp16_, 3, 3, 3, 3, 1, 1, true, _spe_fp16_>();
    CheckCol2im<_spe_fp16_, 4, 4, 4, 4, 1, 1, true, _spe_fp16_>();
    CheckCol2im<_spe_fp16_, 8, 8, 8, 8, 1, 1, true, _spe_fp16_>();
    CheckCol2im<_spe_fp16_, 1, 4, 1, 1, 1, 1, true, _spe_fp16_>();
    CheckCol2im<_spe_fp16_, 1, 8, 1, 8, 1, 1, true, _spe_fp16_>();
    CheckCol2im<_spe_fp16_, 3, 2, 2, 3, 2, 2, false, _spe_fp16_>();
}

TEST(Col2im2dNc, HalfOutputRoundsEachOrderedContribution) {
    // 2048 + 1 rounds to 2048 in F16; then -2048 + 1 gives 1.
    // A widened reduction rounded only at the end would incorrectly give 2.
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv    = decltype(rvv_tag)::value;
        auto           fixed_fn  = &sk::scalar::spe_col2im_2d_nc<_spe_fp16_, _spe_fp16_, 1, 4, 1, 1>;
        auto           common_fn = &sk::scalar::spe_col2im_2d_nc_common<_spe_fp16_, _spe_fp16_>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            fixed_fn  = &sk::rvv::spe_col2im_2d_nc<_spe_fp16_, _spe_fp16_, 1, 4, 1, 1>;
            common_fn = &sk::rvv::spe_col2im_2d_nc_common<_spe_fp16_, _spe_fp16_>;
        }
#endif
        constexpr int64_t       channels = 35, pitch = channels + 3;
        std::vector<_spe_fp16_> col(16 * pitch, static_cast<_spe_fp16_>(0));
        for (int64_t c = 0; c < channels; ++c) {
            col[12 * pitch + c] = static_cast<_spe_fp16_>(2048);
            col[9 * pitch + c]  = static_cast<_spe_fp16_>(1);
            col[6 * pitch + c]  = static_cast<_spe_fp16_>(-2048);
            col[3 * pitch + c]  = static_cast<_spe_fp16_>(1);
        }
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<_spe_fp16_> acc(pitch, static_cast<_spe_fp16_>(-99));
            std::fill(acc.begin(), acc.begin() + channels, static_cast<_spe_fp16_>(0));
            if (mode == 0) {
                fixed_fn(col.data(), acc.data(), { 1, 4 }, { 0, 0 }, { 1, 4 }, { 16 * pitch, 4 * pitch, pitch }, 0, 4,
                         { 0, 3 }, { 1, 1 }, { pitch, pitch }, channels, 0, 0);
            } else if (mode == 1) {
                common_fn(col.data(), acc.data(), { 1, 4 }, { 0, 0 }, { 1, 4 }, { 16 * pitch, 4 * pitch, pitch }, 0, 4,
                          { 0, 3 }, { 1, 1 }, { pitch, pitch }, channels, 1, 4, 1, 1, 1, 1, 0, 0);
            } else {
                for (int64_t t = 0; t < 4; ++t) {
                    common_fn(col.data() + t * pitch, acc.data(), { 1, 4 }, { 0, 0 }, { 1, 4 },
                              { 16 * pitch, 4 * pitch, pitch }, t, 1, { 0, 3 }, { 1, 1 }, { pitch, pitch }, channels, 1,
                              4, 1, 1, 1, 1, 0, 0);
                }
            }
            for (int64_t c = 0; c < pitch; ++c) {
                EXPECT_EQ(static_cast<float>(acc[c]), c < channels ? 1.0f : -99.0f) << "mode=" << mode << " c=" << c;
            }
        }
    });
}

TEST(Col2im2dNc, EmptyCallDoesNotFormPointers) {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        auto           fn     = &sk::scalar::spe_col2im_2d_nc_common<float, float>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            fn = &sk::rvv::spe_col2im_2d_nc_common<float, float>;
        }
#endif
        fn(nullptr, nullptr, { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0, 0 }, 0, 0, { 0, 0 }, { 0, 0 }, { 0, 0 }, 0, 0, 0, 0,
           0, 0, 0, 0, 0);
    });
}

template <typename T, bool PI> void CheckWeightPack() {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool    UseRvv = decltype(rvv_tag)::value;
        constexpr int64_t G = 2, IC = 18, OC = 70, KH = 2, KW = 3, NB = 32, KB = 8;
        constexpr int64_t ICG = IC / G, OCG = OC / G, NC = (OCG + NB - 1) / NB, KC = (ICG + KB - 1) / KB;
        auto              pack_fn = &ext::scalar::spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, NB, KB, PI>>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            pack_fn = &ext::rvv::spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, NB, KB, PI>>;
        }
#endif
        std::vector<T> weight(IC * OCG * KH * KW);
        for (size_t i = 0; i < weight.size(); ++i) {
            weight[i] = Value<T>(i);
        }
        const auto     before = weight;
        std::vector<T> actual(G * KH * KW * NC * KC * NB * KB + 17, static_cast<T>(-99.0f));
        auto           expected = actual;
        std::fill(expected.begin(), expected.end() - 17, static_cast<T>(0.0f));
        // Start at original IOHW coordinates; no blocked-loop copy of the kernel.
        for (int64_t i = 0; i < IC; ++i) {
            for (int64_t o = 0; o < OCG; ++o) {
                for (int64_t t = 0; t < KH * KW; ++t) {
                    const int64_t g = i / ICG, local_i = i % ICG;
                    const int64_t block     = (((g * KH * KW + t) * NC + o / NB) * KC + local_i / KB) * NB * KB;
                    const int64_t inner     = PI ? (local_i % KB) * NB + o % NB : (o % NB) * KB + local_i % KB;
                    expected[block + inner] = weight[(i * OCG + o) * KH * KW + t];
                }
            }
        }
        pack_fn(weight.data(), Panel<T, NB, KB, PI>(actual.data()), IC, OC, KH, KW, G);
        EXPECT_EQ(actual, expected) << "each group and tap has independently padded channel blocks";
        EXPECT_EQ(weight, before);
    });
}

TEST(ConvTransposePack, Float32OriginalInnerTile) {
    CheckWeightPack<float, false>();
}

TEST(ConvTransposePack, Float32TransposedInnerTile) {
    CheckWeightPack<float, true>();
}

TEST(ConvTransposePack, Float16OriginalInnerTile) {
    CheckWeightPack<_spe_fp16_, false>();
}

TEST(ConvTransposePack, Float16TransposedInnerTile) {
    CheckWeightPack<_spe_fp16_, true>();
}

template <typename T> void CheckFinalize() {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv      = decltype(rvv_tag)::value;
        auto           finalize_fn = &sk::scalar::spe_conv2d_transpose_finalize<T>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            finalize_fn = &sk::rvv::spe_conv2d_transpose_finalize<T>;
        }
#endif
        const Pair         size{ 2, 3 }, ap{ 31, 8 }, op{ 37, 10 };
        constexpr int64_t  c = 5;
        std::vector<float> acc(70, 0.0f), bias{ 1.0f, -2048.0f, 0.25f, -0.5f, 2.0f };
        for (int64_t h = 0; h < size[0]; ++h) {
            for (int64_t w = 0; w < size[1]; ++w) {
                for (int64_t ch = 0; ch < c; ++ch) {
                    acc[h * ap[0] + w * ap[1] + ch] = ch == 1 ? 2049.0f : static_cast<float>(h + w + ch - 4);
                }
            }
        }
        // A bias-only pixel still needs a final store.
        std::fill(acc.begin(), acc.begin() + c, 0.0f);
        for (bool with_bias : { false, true }) {
            for (bool clipped : { false, true }) {
                const float    lo = clipped ? -1.0f : -std::numeric_limits<float>::infinity();
                const float    hi = clipped ? 1.0f : std::numeric_limits<float>::infinity();
                std::vector<T> actual(90, static_cast<T>(-99.0f));
                auto           expected = actual;
                for (int64_t h = 0; h < size[0]; ++h) {
                    for (int64_t w = 0; w < size[1]; ++w) {
                        for (int64_t ch = 0; ch < c; ++ch) {
                            float v = acc[h * ap[0] + w * ap[1] + ch] + (with_bias ? bias[ch] : 0.0f);
                            expected[h * op[0] + w * op[1] + ch] = static_cast<T>(std::min(std::max(v, lo), hi));
                        }
                    }
                }
                finalize_fn(acc.data(), with_bias ? bias.data() : nullptr, actual.data(), size, ap, op, c, lo, hi);
                EXPECT_EQ(actual, expected) << "bias and clipping happen in FP32 before one output cast";
            }
        }
    });
}

TEST(ConvTransposeFinalize, Float32) {
    CheckFinalize<float>();
}

TEST(ConvTransposeFinalize, Float16) {
    CheckFinalize<_spe_fp16_>();
}
}  // namespace
