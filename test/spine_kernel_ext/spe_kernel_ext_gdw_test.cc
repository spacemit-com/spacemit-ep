// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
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

template <typename T> void CheckPackWeight(int64_t ic, int64_t kh, int64_t kw, int64_t nb, int64_t mult) {
    const int64_t  nc = (ic + nb - 1) / nb;
    std::vector<T> src(ic * mult * kh * kw);
    for (size_t i = 0; i < src.size(); ++i) {
        if constexpr (std::is_same_v<T, int8_t>) {
            src[i] = static_cast<int8_t>((i * 17 + 5) % 251 - 125);
        } else {
            src[i] = static_cast<T>(static_cast<float>((i * 19 + 3) % 61 - 30) * 0.125f);
        }
    }
    std::vector<T> packed(nc * kh * kw * mult * nb, static_cast<T>(7));
    sk::scalar::spe_conv2d_gdw_pack_weight<T>(src.data(), packed.data(), ic, kh, kw, nb, mult);
    for (int64_t b = 0; b < nc; ++b) {
        for (int64_t y = 0; y < kh; ++y) {
            for (int64_t x = 0; x < kw; ++x) {
                for (int64_t m = 0; m < mult; ++m) {
                    for (int64_t c = 0; c < nb; ++c) {
                        const int64_t g   = b * nb + c;
                        const int64_t dst = (((b * kh + y) * kw + x) * mult + m) * nb + c;
                        const T       ref = g < ic ? src[(g * mult + m) * kh * kw + y * kw + x] : static_cast<T>(0);
                        EXPECT_EQ(static_cast<float>(packed[dst]), static_cast<float>(ref));
                    }
                }
            }
        }
    }
}

template <typename T, size_t NB, size_t MULT>
void CheckFloatGdw(int kh, int kw, int sh, int sw, int dh, int dw, int oh, int ow, int pad_t, int pad_l) {
    const int ih = std::max(1, (oh - 1) * sh + (kh - 1) * dh + 1 - 2 * pad_t);
    const int iw = std::max(1, (ow - 1) * sw + (kw - 1) * dw + 1 - 2 * pad_l);
    for (int cin : { 1, 7, static_cast<int>(NB / 2 + 1), static_cast<int>(NB - 1), static_cast<int>(NB) }) {
        for (int mode : { 0, 1, 2 }) {
            // mode 0: zero pad + bias; mode 1: nonzero pad + bias + tight clip; mode 2: null bias + null pad
            const bool with_pad  = mode == 1;
            const bool with_bias = mode != 2;
            const int  row_count = (oh - 1) * sh + (kh - 1) * dh + 1;
            const int  in_pitch  = cin + 5;
            const int  out_pitch = cin * static_cast<int>(MULT) + 3;
            const int  out_row   = ow * out_pitch + 7;
            const int  begin     = pad_l;
            const int  end       = pad_l + iw;

            std::vector<T>         input(ih * iw * in_pitch + cin + 4);
            std::vector<T>         weights(kh * kw * MULT * NB, static_cast<T>(0));
            std::vector<T>         pad(cin);
            std::vector<float>     bias(cin * MULT);
            std::vector<const T *> rows(row_count, nullptr);
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = static_cast<T>(static_cast<float>((static_cast<int>(i * 29 + 7) % 31) - 15) * 0.125f);
            }
            for (int r = 0; r < row_count; ++r) {
                const int y = r - pad_t;
                rows[r]     = y >= 0 && y < ih ? input.data() + 1 + y * iw * in_pitch : nullptr;
            }
            for (int c = 0; c < cin; ++c) {
                pad[c] = static_cast<T>(static_cast<float>((c % 5) - 2) * 0.25f);
                for (size_t m = 0; m < MULT; ++m) {
                    bias[c * MULT + m] = static_cast<float>(((c * 3 + static_cast<int>(m) * 7) % 13) - 6) * 0.25f;
                    for (int tap = 0; tap < kh * kw; ++tap) {
                        const float w =
                            static_cast<float>(((tap * 11 + c * 5 + static_cast<int>(m) * 13) % 19) - 9) * 0.0625f;
                        weights[(tap * MULT + m) * NB + c] = static_cast<T>(w);
                    }
                }
            }

            Epilogue epi{};
            epi.parameters.AddBias.bias           = with_bias ? bias.data() : nullptr;
            epi.parameters.MinMaxClip.f_min_value = mode == 1 ? -1.5f : -1e6f;
            epi.parameters.MinMaxClip.f_max_value = mode == 1 ? 2.25f : 1e6f;

            std::vector<T> expected(oh * out_row + 4, static_cast<T>(3.5f));
            for (int h = 0; h < oh; ++h) {
                for (int w = 0; w < ow; ++w) {
                    for (int c = 0; c < cin; ++c) {
                        for (size_t m = 0; m < MULT; ++m) {
                            float acc = 0.0f;
                            for (int y = 0; y < kh; ++y) {
                                const int ri  = h * sh + y * dh;
                                const T * row = ri >= 0 && ri < row_count ? rows[ri] : nullptr;
                                for (int x = 0; x < kw; ++x) {
                                    const int   col = w * sw + x * dw;
                                    const float in  = row && col >= begin && col < end ?
                                                          static_cast<float>(row[(col - begin) * in_pitch + c]) :
                                                          (with_pad ? static_cast<float>(pad[c]) : 0.0f);
                                    acc += in * static_cast<float>(weights[((y * kw + x) * MULT + m) * NB + c]);
                                }
                            }
                            if (with_bias) {
                                acc += bias[c * MULT + m];
                            }
                            acc = std::min(std::max(acc, epi.parameters.MinMaxClip.f_min_value),
                                           epi.parameters.MinMaxClip.f_max_value);
                            expected[1 + h * out_row + w * out_pitch + c * static_cast<int>(MULT) +
                                     static_cast<int>(m)] = static_cast<T>(acc);
                        }
                    }
                }
            }

            std::vector<T> actual(expected.size());
            const float    tol    = std::is_same_v<T, float> ? 1e-4f : 5e-3f;
            auto           verify = [&](auto kernel) {
                std::fill(actual.begin(), actual.end(), static_cast<T>(3.5f));
                RunKernel([&] {
                    kernel(rows.data(), weights.data(), actual.data() + 1, row_count, begin, end, in_pitch, cin, oh, ow,
                                     out_row, out_pitch, kh, kw, sh, sw, dh, dw, &epi, with_pad ? pad.data() : nullptr);
                });
                for (size_t i = 0; i < expected.size(); ++i) {
                    EXPECT_NEAR(static_cast<float>(actual[i]), static_cast<float>(expected[i]), tol);
                }
            };
            verify(sk::scalar::spe_conv2d_gdw_nc<T, NB, MULT, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
            const int64_t vlen_bits = spert::backend_info(spert::default_backend()).vlen * 8;
            if (static_cast<int64_t>(NB) <= cinn::backends::GdwChannelCapacity(vlen_bits, sizeof(T) * 8)) {
                verify(sk::rvv::spe_conv2d_gdw_nc<T, NB, MULT, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>);
            }
#endif
        }
    }
}

int8_t EncodeInt8(float normalized, int zp, int lower, int upper) {
    const float rounded = std::isnan(normalized) ? 0.0f : std::nearbyint(normalized);
    return static_cast<int8_t>(std::clamp(rounded + zp, static_cast<float>(lower), static_cast<float>(upper)));
}

template <size_t NB, size_t MULT>
void CheckInt8Gdw(int kh, int kw, int sh, int sw, int dh, int dw, int oh, int ow, int pad_t, int pad_l) {
    const int ih = std::max(1, (oh - 1) * sh + (kh - 1) * dh + 1 - 2 * pad_t);
    const int iw = std::max(1, (ow - 1) * sw + (kw - 1) * dw + 1 - 2 * pad_l);
    for (int cin : { 1, 7, static_cast<int>(NB / 2 + 1), static_cast<int>(NB - 1), static_cast<int>(NB) }) {
        for (int mode : { 0, 1, 2 }) {
            const bool with_pad  = mode == 1;
            const bool with_epi  = mode != 2;
            const int  row_count = (oh - 1) * sh + (kh - 1) * dh + 1;
            const int  in_pitch  = cin + 5;
            const int  out_pitch = cin * static_cast<int>(MULT) + 3;
            const int  out_row   = ow * out_pitch + 7;
            const int  begin     = pad_l;
            const int  end       = pad_l + iw;

            std::vector<int8_t>         input(ih * iw * in_pitch + cin + 4);
            std::vector<int8_t>         weights(kh * kw * MULT * NB, 117);
            std::vector<int8_t>         pad(cin);
            std::vector<int32_t>        correction(MULT * NB, 0);
            std::vector<float>          scale(cin * MULT);
            std::vector<float>          bias(cin * MULT);
            std::vector<const int8_t *> rows(row_count, nullptr);
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = static_cast<int8_t>((i * 37 + 11) % 256 - 128);
            }
            for (int r = 0; r < row_count; ++r) {
                const int y = r - pad_t;
                rows[r]     = y >= 0 && y < ih ? input.data() + 1 + y * iw * in_pitch : nullptr;
            }
            for (int c = 0; c < cin; ++c) {
                pad[c] = static_cast<int8_t>(c % 3 == 0 ? -128 : (c % 3 == 1 ? 127 : -19));
                for (size_t m = 0; m < MULT; ++m) {
                    const size_t ch_out = static_cast<size_t>(c) * MULT + m;
                    scale[ch_out]       = 0.00013f * static_cast<float>((ch_out % 7) + 1);
                    bias[ch_out]        = 0.25f * static_cast<float>(ch_out % 9) - 1.25f;
                    for (int tap = 0; tap < kh * kw; ++tap) {
                        const int8_t w =
                            c == 0 && m == 0 ?
                                static_cast<int8_t>(-128) :
                                static_cast<int8_t>((tap * 19 + c * 31 + static_cast<int>(m) * 43) % 256 - 128);
                        weights[(tap * MULT + m) * NB + c] = w;
                        correction[m * NB + c] -= static_cast<int32_t>(pad[c]) * w;
                    }
                }
            }

            Epilogue epi{};
            epi.parameters.MMT4D.cols_sum               = with_epi ? correction.data() : nullptr;
            epi.parameters.ReQuantAndDeQuant.scale      = scale.data();
            epi.parameters.ReQuantAndDeQuant.zero_point = -5;
            epi.parameters.AddBias.bias                 = with_epi ? bias.data() : nullptr;
            epi.parameters.MinMaxClip.min_value         = -105;
            epi.parameters.MinMaxClip.max_value         = 111;

            std::vector<int8_t> expected(oh * out_row + 4, 77);
            for (int h = 0; h < oh; ++h) {
                for (int w = 0; w < ow; ++w) {
                    for (int c = 0; c < cin; ++c) {
                        for (size_t m = 0; m < MULT; ++m) {
                            int64_t dot = with_epi ? correction[m * NB + c] : 0;
                            for (int y = 0; y < kh; ++y) {
                                const int      ri  = h * sh + y * dh;
                                const int8_t * row = ri >= 0 && ri < row_count ? rows[ri] : nullptr;
                                for (int x = 0; x < kw; ++x) {
                                    const int col = w * sw + x * dw;
                                    const int val = row && col >= begin && col < end ?
                                                        row[(col - begin) * in_pitch + c] :
                                                        (with_pad ? pad[c] : 0);
                                    dot += static_cast<int64_t>(val) * weights[((y * kw + x) * MULT + m) * NB + c];
                                }
                            }
                            const size_t ch_out = static_cast<size_t>(c) * MULT + m;
                            const float  normalized =
                                std::fma(static_cast<float>(dot), scale[ch_out], with_epi ? bias[ch_out] : 0.0f);
                            expected[1 + h * out_row + w * out_pitch + static_cast<int>(ch_out)] =
                                EncodeInt8(normalized, -5, -105, 111);
                        }
                    }
                }
            }

            std::vector<int8_t> actual(expected.size());
            auto                verify = [&](auto kernel) {
                std::fill(actual.begin(), actual.end(), 77);
                RunKernel([&] {
                    kernel(rows.data(), weights.data(), actual.data() + 1, row_count, begin, end, in_pitch, cin, oh, ow,
                                          out_row, out_pitch, kh, kw, sh, sw, dh, dw, &epi, with_pad ? pad.data() : nullptr);
                });
                EXPECT_EQ(actual, expected);
            };
            verify(sk::scalar::spe_conv2d_gdw_nc<int8_t, NB, MULT, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
            const int64_t vlen_bits = spert::backend_info(spert::default_backend()).vlen * 8;
            if (static_cast<int64_t>(NB) <= cinn::backends::GdwChannelCapacity(vlen_bits, 8)) {
                verify(sk::rvv::spe_conv2d_gdw_nc<int8_t, NB, MULT, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);
            }
#endif
        }
    }
}

TEST(GdwKernelTest, PackWeightMatchesLayoutForAllDtypesAndMultipliers) {
    for (int64_t mult : { 2, 4 }) {
        for (int64_t nb : { 16, 32, 64 }) {
            for (int64_t ic : { int64_t(1), int64_t(17), nb, nb + 5 }) {
                CheckPackWeight<float>(ic, 3, 3, nb, mult);
                CheckPackWeight<_spe_fp16_>(ic, 7, 7, nb, mult);
                CheckPackWeight<int8_t>(ic, 1, 5, nb, mult);
            }
        }
    }
}

TEST(GdwKernelTest, ArtifactInventoryEnforcesBlockAndMultiplierBounds) {
    using namespace cinn::backends;
    const int f32 = static_cast<int>(SpeKernelDType::kFloat32);
    const int f16 = static_cast<int>(SpeKernelDType::kFloat16);
    const int i8  = static_cast<int>(SpeKernelDType::kInt8);
    EXPECT_TRUE(SupportsSpeConv2dGdwNc(f32, 16, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_TRUE(SupportsSpeConv2dGdwNc(f32, 32, 4, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_FALSE(SupportsSpeConv2dGdwNc(f32, 64, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_TRUE(SupportsSpeConv2dGdwNc(f16, 64, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_TRUE(SupportsSpeConv2dGdwNc(f16, 64, 4, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_TRUE(SupportsSpeConv2dGdwNc(i8, 64, 4, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT));
    EXPECT_FALSE(SupportsSpeConv2dGdwNc(f16, 64, 3, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_FALSE(SupportsSpeConv2dGdwNc(f16, 128, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_FALSE(SupportsSpeConv2dGdwNc(i8, 32, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_EQ(GdwChannelCapacity(1024, 32), 32);
    EXPECT_EQ(GdwChannelCapacity(1024, 16), 64);
    EXPECT_EQ(GdwChannelCapacity(1024, 8), 64);
    EXPECT_EQ(GdwChannelCapacity(256, 32), 16);
    EXPECT_EQ(GdwChannelCapacity(256, 16), 16);
    EXPECT_EQ(GdwChannelCapacity(256, 8), 16);
}

TEST(GdwKernelTest, Float32GeometriesAndMultipliers) {
    CheckFloatGdw<float, 16, 2>(7, 7, 2, 2, 1, 1, 5, 11, 3, 3);
    CheckFloatGdw<float, 32, 2>(7, 7, 2, 2, 1, 1, 5, 11, 3, 3);
    CheckFloatGdw<float, 32, 4>(3, 3, 1, 1, 1, 1, 4, 9, 1, 1);
    CheckFloatGdw<float, 16, 4>(1, 7, 1, 2, 1, 1, 1, 9, 0, 3);
    CheckFloatGdw<float, 32, 2>(3, 5, 2, 1, 2, 3, 3, 7, 2, 4);
}

TEST(GdwKernelTest, Float16GeometriesAndMultipliers) {
    CheckFloatGdw<_spe_fp16_, 16, 2>(7, 7, 2, 2, 1, 1, 5, 11, 3, 3);
    CheckFloatGdw<_spe_fp16_, 64, 2>(7, 7, 2, 2, 1, 1, 5, 13, 3, 3);
    CheckFloatGdw<_spe_fp16_, 64, 2>(3, 3, 1, 1, 1, 1, 4, 9, 1, 1);
    CheckFloatGdw<_spe_fp16_, 32, 2>(3, 3, 2, 2, 1, 1, 4, 9, 1, 1);
    CheckFloatGdw<_spe_fp16_, 64, 4>(7, 7, 2, 2, 1, 1, 4, 9, 3, 3);
    CheckFloatGdw<_spe_fp16_, 32, 4>(1, 5, 1, 1, 1, 2, 1, 11, 0, 4);
    // Small ow < 4 and all-padding edge cases.
    CheckFloatGdw<_spe_fp16_, 64, 2>(3, 3, 1, 1, 1, 1, 2, 1, 2, 2);
    CheckFloatGdw<_spe_fp16_, 64, 4>(3, 3, 1, 1, 1, 1, 2, 2, 1, 1);
}

TEST(GdwKernelTest, Int8GeometriesMultipliersAndWideCorrectionFallback) {
    CheckInt8Gdw<16, 2>(7, 7, 2, 2, 1, 1, 5, 11, 3, 3);
    CheckInt8Gdw<64, 2>(7, 7, 2, 2, 1, 1, 5, 11, 3, 3);
    CheckInt8Gdw<64, 2>(3, 3, 1, 1, 1, 1, 4, 9, 1, 1);
    CheckInt8Gdw<64, 4>(3, 3, 2, 2, 1, 1, 4, 9, 1, 1);
    CheckInt8Gdw<32, 4>(1, 7, 1, 2, 1, 1, 1, 9, 0, 3);
    CheckInt8Gdw<32, 2>(3, 3, 1, 1, 6, 6, 3, 9, 6, 6);

    // Wide int32 correction near INT32_MAX triggers exact int64 scalar fallback.
    constexpr int        cin = 5, nb = 16, mult = 2;
    const int8_t *       rows[1] = { nullptr };
    std::vector<int8_t>  weights(mult * nb, 0), actual(cin * mult + 2, 77);
    std::vector<int32_t> corr(mult * nb, std::numeric_limits<int32_t>::max() - 10);
    std::vector<float>   scale(cin * mult, 1e-8f), bias(cin * mult, 0.0f);
    Epilogue             epi{};
    epi.parameters.MMT4D.cols_sum               = corr.data();
    epi.parameters.ReQuantAndDeQuant.scale      = scale.data();
    epi.parameters.ReQuantAndDeQuant.zero_point = 0;
    epi.parameters.AddBias.bias                 = bias.data();
    epi.parameters.MinMaxClip.min_value         = -128;
    epi.parameters.MinMaxClip.max_value         = 127;
    std::vector<int8_t> expected(actual);
    sk::scalar::spe_conv2d_gdw_nc<int8_t, nb, mult, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
        rows, weights.data(), expected.data() + 1, 1, 0, 0, cin, cin, 1, 1, cin * mult, cin * mult, 1, 1, 1, 1, 1, 1,
        &epi, nullptr);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    RunKernel([&] {
        sk::rvv::spe_conv2d_gdw_nc<int8_t, nb, mult, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            rows, weights.data(), actual.data() + 1, 1, 0, 0, cin, cin, 1, 1, cin * mult, cin * mult, 1, 1, 1, 1, 1, 1,
            &epi, nullptr);
    });
    EXPECT_EQ(actual, expected);
#endif
}

}  // namespace
