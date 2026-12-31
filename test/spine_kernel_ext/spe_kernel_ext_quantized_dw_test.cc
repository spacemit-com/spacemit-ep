// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <vector>
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
#include "core/core.h"
#endif
namespace {
namespace sk   = mlir::speir::spekernel;
using Epilogue = sk::spe_epilogue_params_t<float>;

template <typename F> void RunKernel(F fn) {
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) { fn(); });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
#else
    fn();
#endif
}

int8_t Encode(float normalized, int zp, int lower, int upper) {
    float rounded = std::isnan(normalized) ? 0.0f : std::nearbyint(normalized);
    return static_cast<int8_t>(std::clamp(rounded + zp, float(lower), float(upper)));
}

template <int NB, int KH, int KW, int SH, int SW, int DH, int DW> void CheckGeometry() {
    constexpr int nb = NB, oh = 3;
    for (int cin : { 1, 7, NB / 2 + 1, NB - 1, NB }) {
        for (int ow : { 1, 2, 5, 11 }) {
            for (int mode : { 0, 1, 2, 3 }) {
                SCOPED_TRACE(::testing::Message()
                             << KH << "/" << SH << "/" << DH << " cin=" << cin << " ow=" << ow << " mode=" << mode);
                const int            row_count = (oh - 1) * SH + (KH - 1) * DH + 1;
                const int            width     = (ow - 1) * SW + (KW - 1) * DW + 1;
                const int            pitch = cin + 5, out_pitch = cin + 3, out_row_pitch = ow * out_pitch + 7;
                const bool           edge = mode != 0, with_pad = mode == 1 || mode == 3, with_epilogue = mode != 2;
                const int            begin = edge ? 2 : 0, end = edge ? width - 1 : width;
                std::vector<int8_t>  input(row_count * width * pitch + cin, 99), weights(KH * KW * nb, 117), pad(cin);
                std::vector<int32_t> correction(cin, 0);
                std::vector<float>   scale(cin), bias(cin);
                std::vector<const int8_t *> rows(row_count);
                for (int i = 0; i < row_count; ++i) {
                    rows[i] = edge && (i == 0 || i == row_count - 1) ? nullptr : input.data() + 1 + i * width * pitch;
                }
                for (size_t i = 0; i < input.size(); ++i) {
                    input[i] = static_cast<int8_t>((i * 37 + 3) % 256 - 128);
                }
                for (int c = 0; c < cin; ++c) {
                    pad[c]   = static_cast<int8_t>(c % 2 ? 127 : -128);
                    scale[c] = mode == 3 ? (0.00011f * (c + 1)) : (1.0f / 4096) * (c % 4 + 1);
                    bias[c]  = mode == 3 ? (0.3f * c - 2.1f) : (0.5f * (c % 7) - 2);
                    for (int tap = 0; tap < KH * KW; ++tap) {
                        // Maximal products on one channel require i32 accumulation;
                        // other channels distinguish tap pitch NB from live cin.
                        int8_t weight         = c == 0 ? -128 : static_cast<int8_t>((tap * 13 + c * 29) % 256 - 128);
                        weights[tap * nb + c] = weight;
                        correction[c] -= int32_t(pad[c]) * weight;
                    }
                }
                Epilogue epi{};
                epi.parameters.MMT4D.cols_sum               = with_epilogue ? correction.data() : nullptr;
                epi.parameters.ReQuantAndDeQuant.scale      = scale.data();
                epi.parameters.ReQuantAndDeQuant.zero_point = 3;
                epi.parameters.AddBias.bias                 = with_epilogue ? bias.data() : nullptr;
                epi.parameters.MinMaxClip.min_value         = -101;
                epi.parameters.MinMaxClip.max_value         = 109;
                std::vector<int8_t> expected(oh * out_row_pitch + 2, 77), actual(expected);
                for (int h = 0; h < oh; ++h) {
                    for (int w = 0; w < ow; ++w) {
                        for (int c = 0; c < cin; ++c) {
                            int64_t dot = with_epilogue ? correction[c] : 0;
                            for (int y = 0; y < KH; ++y) {
                                for (int x = 0; x < KW; ++x) {
                                    const int      col = w * SW + x * DW;
                                    const int8_t * row = rows[h * SH + y * DH];
                                    int value = row && col >= begin && col < end ? row[(col - begin) * pitch + c] :
                                                                                   (with_pad ? pad[c] : 0);
                                    dot += int64_t(value) * weights[(y * KW + x) * nb + c];
                                }
                            }
                            const float normalized = std::fma(float(dot), scale[c], with_epilogue ? bias[c] : 0.0f);
                            expected[1 + h * out_row_pitch + w * out_pitch + c] = Encode(normalized, 3, -101, 109);
                        }
                    }
                }
                auto check = [&](auto kernel) {
                    std::fill(actual.begin(), actual.end(), 77);
                    RunKernel([&] {
                        kernel(rows.data(), weights.data(), actual.data() + 1, row_count, begin, end, pitch, cin, oh,
                               ow, out_row_pitch, out_pitch, &epi, with_pad ? pad.data() : nullptr);
                    });
                    EXPECT_EQ(expected, actual);
                };
                check(sk::scalar::spe_conv2d_dw_nc<int8_t, NB, KH, KW, SH, SW, DH, DW,
                                                   EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
                check(sk::rvv::spe_conv2d_dw_nc<int8_t, NB, KH, KW, SH, SW, DH, DW,
                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);
#endif
            }
        }
    }
}

TEST(QuantizedDepthwiseTest, K3S1D1PackedTailPaddingAndRequantization) {
    CheckGeometry<16, 3, 3, 1, 1, 1, 1>();
    CheckGeometry<32, 3, 3, 1, 1, 1, 1>();
    CheckGeometry<64, 3, 3, 1, 1, 1, 1>();
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if (spert::backend_info(spert::default_backend()).vlen >= 64) {
        CheckGeometry<128, 3, 3, 1, 1, 1, 1>();
    }
#else
    CheckGeometry<128, 3, 3, 1, 1, 1, 1>();
#endif
}

TEST(QuantizedDepthwiseTest, K3S2D1PackedTailPaddingAndRequantization) {
    CheckGeometry<32, 3, 3, 2, 2, 1, 1>();
    CheckGeometry<64, 3, 3, 2, 2, 1, 1>();
}

TEST(QuantizedDepthwiseTest, K5S1D1PackedTailPaddingAndRequantization_Full) {
    CheckGeometry<32, 5, 5, 1, 1, 1, 1>();
    CheckGeometry<64, 5, 5, 1, 1, 1, 1>();
}

TEST(QuantizedDepthwiseTest, K5S2D1PackedTailPaddingAndRequantization_Full) {
    CheckGeometry<32, 5, 5, 2, 2, 1, 1>();
    CheckGeometry<64, 5, 5, 2, 2, 1, 1>();
}

TEST(QuantizedDepthwiseTest, K7S1D1PackedTailPaddingAndRequantization_Full) {
    CheckGeometry<32, 7, 7, 1, 1, 1, 1>();
    CheckGeometry<64, 7, 7, 1, 1, 1, 1>();
}

TEST(QuantizedDepthwiseTest, K7S1P3SmallWidthsZeroVsNonZeroPadAndTails_Full) {
    // Discriminating 7x7 s=1 p=3 INT8 coverage across small/medium widths,
    // full top/bottom/left/right borders, tail channels, and nullptr vs
    // non-null all-zero vs non-zero pad vectors.
    constexpr int kh = 7, kw = 7, pad_hw = 3, oh = 8, ih = 8;
    for (int ow : { 1, 2, 3, 5, 7, 8, 16, 32 }) {
        for (int cin : { 1, 31, 32, 33, 64 }) {
            for (int pad_mode : { 0, 1, 2 }) {  // 0=nullptr, 1=all-zero, 2=non-zero
                SCOPED_TRACE(::testing::Message() << "ow=" << ow << " cin=" << cin << " pad_mode=" << pad_mode);
                const int                   iw            = ow;
                const int                   row_count     = oh + kh - 1;
                const int                   pitch         = cin + 3;
                const int                   out_pitch     = cin + 2;
                const int                   out_row_pitch = ow * out_pitch + 5;
                const int                   begin         = pad_hw;
                const int                   end           = pad_hw + iw;
                std::vector<int8_t>         input(static_cast<size_t>(ih * iw * pitch + cin), 99);
                std::vector<int8_t>         weights(static_cast<size_t>(kh * kw * 64), 117);
                std::vector<int8_t>         pad(static_cast<size_t>(cin), 0);
                std::vector<int32_t>        correction(static_cast<size_t>(cin), 0);
                std::vector<float>          scale(static_cast<size_t>(cin));
                std::vector<float>          bias(static_cast<size_t>(cin));
                std::vector<const int8_t *> rows(static_cast<size_t>(row_count), nullptr);

                for (size_t i = 0; i < input.size(); ++i) {
                    input[i] = static_cast<int8_t>((i * 29 + 7) % 256 - 128);
                }
                for (int r = 0; r < row_count; ++r) {
                    const int y = r - pad_hw;
                    rows[r]     = (y >= 0 && y < ih) ? input.data() + 1 + y * iw * pitch : nullptr;
                }
                for (int c = 0; c < cin; ++c) {
                    pad[c]   = pad_mode == 2 ? static_cast<int8_t>(c % 2 ? 73 : -91) : int8_t{ 0 };
                    scale[c] = 0.00012f * (c % 7 + 1);
                    bias[c]  = 0.25f * (c % 5) - 0.5f;
                    for (int tap = 0; tap < kh * kw; ++tap) {
                        const int8_t w        = static_cast<int8_t>((tap * 17 + c * 23) % 256 - 128);
                        weights[tap * 64 + c] = w;
                        correction[c] -= int32_t(pad[c]) * w;
                    }
                }
                Epilogue epi{};
                epi.parameters.MMT4D.cols_sum               = correction.data();
                epi.parameters.ReQuantAndDeQuant.scale      = scale.data();
                epi.parameters.ReQuantAndDeQuant.zero_point = -3;
                epi.parameters.AddBias.bias                 = bias.data();
                epi.parameters.MinMaxClip.min_value         = -105;
                epi.parameters.MinMaxClip.max_value         = 112;

                std::vector<int8_t> expected(static_cast<size_t>(oh * out_row_pitch + 2), 77);
                std::vector<int8_t> actual(expected);
                int8_t *            pad_ptr = pad_mode == 0 ? nullptr : pad.data();

                sk::scalar::spe_conv2d_dw_nc<int8_t, 64, 7, 7, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                    rows.data(), weights.data(), expected.data() + 1, row_count, begin, end, pitch, cin, oh, ow,
                    out_row_pitch, out_pitch, &epi, pad_ptr);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
                RunKernel([&] {
                    sk::rvv::spe_conv2d_dw_nc<int8_t, 64, 7, 7, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                        rows.data(), weights.data(), actual.data() + 1, row_count, begin, end, pitch, cin, oh, ow,
                        out_row_pitch, out_pitch, &epi, pad_ptr);
                });
                EXPECT_EQ(expected, actual);
#else
                EXPECT_EQ(expected.front(), 77);
                EXPECT_EQ(expected.back(), 77);
#endif
            }
        }
    }
}

TEST(QuantizedDepthwiseTest, K3S1D2PackedTailPaddingAndRequantization) {
    CheckGeometry<32, 3, 3, 1, 1, 2, 2>();
    CheckGeometry<64, 3, 3, 1, 1, 2, 2>();
}

template <int NB>
void CheckCommonGeometry(int kh, int kw, int sh, int sw, int dh, int dw, int oh, int ow, int pad_t, int pad_l) {
    const int ih = oh * sh;
    const int iw = ow * sw;
    for (int cin : { 1, 7, NB - 1, NB }) {
        for (bool with_pad : { false, true }) {
            SCOPED_TRACE(::testing::Message()
                         << "common nb=" << NB << " k=" << kh << "x" << kw << " s=" << sh << "x" << sw << " d=" << dh
                         << "x" << dw << " cin=" << cin << " ow=" << ow << " pad=" << with_pad);
            const int                   row_count     = (oh - 1) * sh + (kh - 1) * dh + 1;
            const int                   pitch         = cin + 5;
            const int                   out_pitch     = cin + 3;
            const int                   out_row_pitch = ow * out_pitch + 7;
            const int                   begin         = pad_l;
            const int                   end           = pad_l + iw;
            std::vector<int8_t>         input(ih * iw * pitch + cin, 99), weights(kh * kw * NB, 117), pad(cin);
            std::vector<int32_t>        correction(cin, 0);
            std::vector<float>          scale(cin), bias(cin);
            std::vector<const int8_t *> rows(row_count, nullptr);
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = static_cast<int8_t>((i * 41 + 11) % 256 - 128);
            }
            for (int r = 0; r < row_count; ++r) {
                const int y = r - pad_t;
                rows[r]     = y >= 0 && y < ih ? input.data() + 1 + y * iw * pitch : nullptr;
            }
            for (int c = 0; c < cin; ++c) {
                pad[c]   = static_cast<int8_t>(c % 3 == 0 ? -128 : (c % 3 == 1 ? 127 : -17));
                scale[c] = 0.00013f * (c % 8 + 1);
                bias[c]  = 0.25f * (c % 7) - 1.5f;
                for (int tap = 0; tap < kh * kw; ++tap) {
                    int8_t weight         = c == 0 ? -128 : static_cast<int8_t>((tap * 19 + c * 31) % 256 - 128);
                    weights[tap * NB + c] = weight;
                    correction[c] -= int32_t(pad[c]) * weight;
                }
            }
            Epilogue epi{};
            epi.parameters.MMT4D.cols_sum               = correction.data();
            epi.parameters.ReQuantAndDeQuant.scale      = scale.data();
            epi.parameters.ReQuantAndDeQuant.zero_point = -5;
            epi.parameters.AddBias.bias                 = bias.data();
            epi.parameters.MinMaxClip.min_value         = -110;
            epi.parameters.MinMaxClip.max_value         = 115;
            std::vector<int8_t> expected(oh * out_row_pitch + 2, 77), actual(expected);
            for (int h = 0; h < oh; ++h) {
                for (int w = 0; w < ow; ++w) {
                    for (int c = 0; c < cin; ++c) {
                        int64_t dot = correction[c];
                        for (int y = 0; y < kh; ++y) {
                            for (int x = 0; x < kw; ++x) {
                                const int      ri  = h * sh + y * dh;
                                const int      col = w * sw + x * dw;
                                const int8_t * row = ri >= 0 && ri < row_count ? rows[ri] : nullptr;
                                int            val = row && col >= begin && col < end ? row[(col - begin) * pitch + c] :
                                                                                        (with_pad ? pad[c] : 0);
                                dot += int64_t(val) * weights[(y * kw + x) * NB + c];
                            }
                        }
                        const float normalized                              = std::fma(float(dot), scale[c], bias[c]);
                        expected[1 + h * out_row_pitch + w * out_pitch + c] = Encode(normalized, -5, -110, 115);
                    }
                }
            }
            auto check = [&](auto kernel) {
                std::fill(actual.begin(), actual.end(), 77);
                RunKernel([&] {
                    kernel(rows.data(), weights.data(), actual.data() + 1, row_count, begin, end, pitch, cin, oh, ow,
                           out_row_pitch, out_pitch, kh, kw, sh, sw, dh, dw, &epi, with_pad ? pad.data() : nullptr);
                });
                EXPECT_EQ(expected, actual);
            };
            check(sk::scalar::spe_conv2d_dw_nc_common<int8_t, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
            check(sk::rvv::spe_conv2d_dw_nc_common<int8_t, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);
#endif
        }
    }
}

TEST(QuantizedDepthwiseTest, CommonArbitraryDilationAndAsymmetricGeometry) {
    CheckCommonGeometry<32>(5, 5, 1, 1, 2, 2, 4, 15, 4, 4);
    CheckCommonGeometry<64>(3, 3, 1, 1, 6, 6, 4, 17, 6, 6);
    CheckCommonGeometry<64>(3, 3, 1, 1, 12, 12, 4, 17, 12, 12);
    // Large ASPP dilation where no output column has all 3 taps in bounds.
    CheckCommonGeometry<64>(3, 3, 1, 1, 18, 18, 4, 32, 18, 18);
    CheckCommonGeometry<32>(3, 5, 2, 1, 3, 2, 3, 11, 3, 4);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if (spert::backend_info(spert::default_backend()).vlen >= 64) {
        CheckCommonGeometry<128>(3, 3, 1, 1, 18, 18, 2, 32, 18, 18);
    }
#else
    CheckCommonGeometry<128>(3, 3, 1, 1, 18, 18, 2, 32, 18, 18);
#endif
}

TEST(QuantizedDepthwiseTest, HalfTiesNonfiniteBiasAndWideCorrection) {
    constexpr int       cin     = 7;
    const int8_t *      rows[3] = { nullptr, nullptr, nullptr };
    std::vector<int8_t> weights(9 * 32, 0), actual(cin + 2, 77);
    int32_t             correction[cin] = {
        1, 3, -1, 0, 0, std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()
    };
    float scale[cin] = { 0.5f, 0.5f, 0.5f, 1, 1, 1, 1 };
    float bias[cin]  = {
        0, 0, 0, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 0, 0
    };
    Epilogue epi{};
    epi.parameters.MMT4D.cols_sum               = correction;
    epi.parameters.ReQuantAndDeQuant.scale      = scale;
    epi.parameters.ReQuantAndDeQuant.zero_point = 3;
    epi.parameters.AddBias.bias                 = bias;
    epi.parameters.MinMaxClip.min_value         = -128;
    epi.parameters.MinMaxClip.max_value         = 127;
    for (bool wide : { false, true }) {
        // The non-wide case exercises the RVV epilogue, not its fallback.
        const int count = wide ? cin : cin - 2;
        auto      check = [&](auto kernel) {
            std::fill(actual.begin(), actual.end(), 77);
            RunKernel([&] {
                kernel(rows, weights.data(), actual.data() + 1, 3, 0, 3, cin, count, 1, 1, cin, cin, &epi, nullptr);
            });
            EXPECT_EQ(actual.front(), 77);
            for (int c = 0; c < count; ++c) {
                EXPECT_EQ(actual[c + 1], Encode(std::fma(float(correction[c]), scale[c], bias[c]), 3, -128, 127)) << c;
            }
            for (int c = count + 1; c < cin + 2; ++c) {
                EXPECT_EQ(actual[c], 77);
            }
        };
        check(sk::scalar::spe_conv2d_dw_nc<int8_t, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        check(sk::rvv::spe_conv2d_dw_nc<int8_t, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);
#endif
    }
}
}  // namespace
