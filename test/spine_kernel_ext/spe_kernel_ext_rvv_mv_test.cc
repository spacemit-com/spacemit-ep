// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/core.h"
#include "spe_kernel_ext.h"

using mlir::speir::spekernel_ext::Panel;

namespace {

template <typename Fn> void LaunchAndSync(spert::Stream & stream, Fn fn) {
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, std::move(fn));
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
}

template <typename T> T TestValue(int64_t index) {
    const float value = static_cast<float>((index * 17 + 5) % 29 - 14) / 16.0f;
    return static_cast<T>(value);
}

template <typename T> void ExpectNear(const std::vector<T> & expected, const std::vector<T> & actual) {
    ASSERT_EQ(expected.size(), actual.size());
    constexpr float rtol = std::is_same_v<T, float> ? 1.0e-5f : 1.0e-2f;
    constexpr float atol = std::is_same_v<T, float> ? 1.0e-6f : 1.0e-3f;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float ref = static_cast<float>(expected[i]);
        const float got = static_cast<float>(actual[i]);
        EXPECT_LE(std::abs(got - ref), atol + rtol * std::abs(ref))
            << "index=" << i << " got=" << got << " ref=" << ref;
    }
}

template <typename T> void RunMvCase(int64_t k, int64_t m, bool with_bias) {
    std::vector<T> vec(k);
    std::vector<T> weight(m * k);
    std::vector<T> bias(m);
    std::vector<T> expected(m);
    std::vector<T> actual(m);
    for (int64_t i = 0; i < k; ++i) {
        vec[i] = TestValue<T>(i);
    }
    for (int64_t i = 0; i < m * k; ++i) {
        weight[i] = TestValue<T>(i + 101);
    }
    for (int64_t i = 0; i < m; ++i) {
        bias[i] = TestValue<T>(i + 307);
    }

    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::scalar::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T,
                                                      EPILOGUE_TYPE_NONE>(
            Panel<const T, 1, 1>(vec.data()), Panel<const T, 1, 1>(weight.data()), with_bias ? bias.data() : nullptr,
            expected.data(), k, m, nullptr);
    });
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::rvv::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T, EPILOGUE_TYPE_NONE>(
            Panel<const T, 1, 1>(vec.data()), Panel<const T, 1, 1>(weight.data()), with_bias ? bias.data() : nullptr,
            actual.data(), k, m, nullptr);
    });
    ExpectNear(expected, actual);
#if defined(SPACEMIT_SPEKERNEL_TEST_IME2)
    if constexpr (std::is_same_v<T, _spe_fp16_>) {
        // The ime2 kernel takes the vfwmadot path on VLEN=1024 workers and
        // the widening-FMA fallback elsewhere; both must match the scalar
        // reference so the dispatch stays correctness-preserving.
        LaunchAndSync(stream, [&](spert::Context *) {
            mlir::speir::spekernel_ext::ime2::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T,
                                                        EPILOGUE_TYPE_NONE>(
                Panel<const T, 1, 1>(vec.data()), Panel<const T, 1, 1>(weight.data()),
                with_bias ? bias.data() : nullptr, actual.data(), k, m, nullptr);
        });
        ExpectNear(expected, actual);
    }
#endif
}

template <typename T> void RunMvClipCase(int64_t k, int64_t m) {
    std::vector<T> vec(k);
    std::vector<T> weight(m * k);
    std::vector<T> bias(m);
    std::vector<T> expected(m);
    std::vector<T> actual(m);
    for (int64_t i = 0; i < k; ++i) {
        vec[i] = TestValue<T>(i + 401);
    }
    for (int64_t i = 0; i < m * k; ++i) {
        weight[i] = TestValue<T>(i + 503);
    }
    for (int64_t i = 0; i < m; ++i) {
        bias[i] = TestValue<T>(i + 601);
    }

    mlir::speir::spekernel::spe_epilogue_params_t<float> params{};
    params.parameters.MinMaxClip.f_min_value = -0.25f;
    params.parameters.MinMaxClip.f_max_value = 0.25f;

    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::scalar::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T,
                                                      EPILOGUE_TYPE_MINMAXCLIP>(
            Panel<const T, 1, 1>(vec.data()), Panel<const T, 1, 1>(weight.data()), bias.data(), expected.data(), k, m,
            &params);
    });
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::rvv::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T,
                                                   EPILOGUE_TYPE_MINMAXCLIP>(Panel<const T, 1, 1>(vec.data()),
                                                                             Panel<const T, 1, 1>(weight.data()),
                                                                             bias.data(), actual.data(), k, m, &params);
    });
    ExpectNear(expected, actual);
#if defined(SPACEMIT_SPEKERNEL_TEST_IME2)
    if constexpr (std::is_same_v<T, _spe_fp16_>) {
        LaunchAndSync(stream, [&](spert::Context *) {
            mlir::speir::spekernel_ext::ime2::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T,
                                                        EPILOGUE_TYPE_MINMAXCLIP>(
                Panel<const T, 1, 1>(vec.data()), Panel<const T, 1, 1>(weight.data()), bias.data(), actual.data(), k, m,
                &params);
        });
        ExpectNear(expected, actual);
    }
#endif
    for (const T value : actual) {
        EXPECT_GE(static_cast<float>(value), -0.25f);
        EXPECT_LE(static_cast<float>(value), 0.25f);
    }
}

TEST(SpeMvRvvTest, MinMaxClipNullUsesOutputTypeRange) {
    std::vector<float> vec{ 300.0f };
    std::vector<float> weight{ 300.0f };
    std::vector<float> bias{ 0.0f };
    std::vector<float> expected(1);
    std::vector<float> actual(1);

    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::scalar::spe_mv_v2<Panel<const float, 1, 1>, Panel<const float, 1, 1>, float,
                                                      EPILOGUE_TYPE_MINMAXCLIP>(
            Panel<const float, 1, 1>(vec.data()), Panel<const float, 1, 1>(weight.data()), bias.data(), expected.data(),
            1, 1, nullptr);
    });
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::rvv::spe_mv_v2<Panel<const float, 1, 1>, Panel<const float, 1, 1>, float,
                                                   EPILOGUE_TYPE_MINMAXCLIP>(Panel<const float, 1, 1>(vec.data()),
                                                                             Panel<const float, 1, 1>(weight.data()),
                                                                             bias.data(), actual.data(), 1, 1, nullptr);
    });

    EXPECT_FLOAT_EQ(expected[0], 90000.0f);
    EXPECT_FLOAT_EQ(actual[0], expected[0]);
}

TEST(SpeMvRvvTest, F32MatchesScalarWithBiasAndKTail) {
    RunMvCase<float>(67, 7, true);
    RunMvCase<float>(64, 4, false);
}

TEST(SpeMvRvvTest, F16MatchesScalarWithoutBiasAndMTail) {
    RunMvCase<_spe_fp16_>(67, 5, false);
    RunMvCase<_spe_fp16_>(64, 8, true);
}

TEST(SpeMvRvvTest, F32CoversTwoVectorFourVectorAndGeneralPaths) {
    RunMvCase<float>(64, 8, true);
    RunMvCase<float>(128, 5, false);
    RunMvCase<float>(129, 9, true);
}

TEST(SpeMvRvvTest, F16CoversTwoVectorFourVectorAndGeneralPaths) {
    RunMvCase<_spe_fp16_>(128, 8, true);
    RunMvCase<_spe_fp16_>(256, 5, false);
    RunMvCase<_spe_fp16_>(257, 9, true);
}

// The ime2 matrix-engine kernel processes rows in groups of eight and walks
// K in 64-element chunks with a zero-padded tail; these shapes pin both the
// group loop (m=16 spans two groups, m=9 spans one plus a tail row) and the
// K tail (64/65/192/259).
TEST(SpeMvRvvTest, F16Ime2CoversRowGroupsAndChunkTails) {
    RunMvCase<_spe_fp16_>(64, 16, true);
    RunMvCase<_spe_fp16_>(65, 9, false);
    RunMvCase<_spe_fp16_>(192, 17, true);
    RunMvCase<_spe_fp16_>(259, 8, false);
}

#if defined(SPACEMIT_SPEKERNEL_TEST_IME2)
// The nb=32/kb=8 packed layout: weights arrive as [nc][kc][32][8] with both
// tails zero-padded. These shapes pin the row-block loop (m=33 spans one
// full block plus a one-row tail block, m=40 an eight-row tail) and the
// k tail (64/65/256/259).
template <typename T> void RunMvPackedCase(int64_t k, int64_t m, bool with_bias) {
    std::vector<T> vec(k);
    std::vector<T> weight(m * k);
    std::vector<T> bias(m);
    std::vector<T> expected(m);
    std::vector<T> actual(m);
    for (int64_t i = 0; i < k; ++i) {
        vec[i] = TestValue<T>(i);
    }
    for (int64_t i = 0; i < m * k; ++i) {
        weight[i] = TestValue<T>(i + 101);
    }
    for (int64_t i = 0; i < m; ++i) {
        bias[i] = TestValue<T>(i + 307);
    }
    const int64_t  kceil = (k + 7) / 8;
    const int64_t  nc    = (m + 31) / 32;
    std::vector<T> packed(nc * kceil * 256, T{ 0 });
    for (int64_t nb = 0; nb < nc; ++nb) {
        for (int64_t kc = 0; kc < kceil; ++kc) {
            for (int64_t j = 0; j < 32; ++j) {
                const int64_t row = nb * 32 + j;
                for (int64_t kk = 0; kk < 8; ++kk) {
                    const int64_t col = kc * 8 + kk;
                    if (row < m && col < k) {
                        packed[(nb * kceil + kc) * 256 + j * 8 + kk] = weight[row * k + col];
                    }
                }
            }
        }
    }

    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::scalar::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T,
                                                      EPILOGUE_TYPE_NONE>(
            Panel<const T, 1, 1>(vec.data()), Panel<const T, 1, 1>(weight.data()), with_bias ? bias.data() : nullptr,
            expected.data(), k, m, nullptr);
    });
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::ime2::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 32, 8>, T, EPILOGUE_TYPE_NONE>(
            Panel<const T, 1, 1>(vec.data()), Panel<const T, 32, 8>(packed.data()), with_bias ? bias.data() : nullptr,
            actual.data(), k, m, nullptr);
    });
    ExpectNear(expected, actual);
}

template <typename T> void RunMvPackedClipCase(int64_t k, int64_t m) {
    std::vector<T> vec(k);
    std::vector<T> weight(m * k);
    std::vector<T> bias(m);
    std::vector<T> expected(m);
    std::vector<T> actual(m);
    for (int64_t i = 0; i < k; ++i) {
        vec[i] = TestValue<T>(i + 401);
    }
    for (int64_t i = 0; i < m * k; ++i) {
        weight[i] = TestValue<T>(i + 503);
    }
    for (int64_t i = 0; i < m; ++i) {
        bias[i] = TestValue<T>(i + 601);
    }
    const int64_t  kceil = (k + 7) / 8;
    const int64_t  nc    = (m + 31) / 32;
    std::vector<T> packed(nc * kceil * 256, T{ 0 });
    for (int64_t nb = 0; nb < nc; ++nb) {
        for (int64_t kc = 0; kc < kceil; ++kc) {
            for (int64_t j = 0; j < 32; ++j) {
                const int64_t row = nb * 32 + j;
                for (int64_t kk = 0; kk < 8; ++kk) {
                    const int64_t col = kc * 8 + kk;
                    if (row < m && col < k) {
                        packed[(nb * kceil + kc) * 256 + j * 8 + kk] = weight[row * k + col];
                    }
                }
            }
        }
    }

    mlir::speir::spekernel::spe_epilogue_params_t<float> params{};
    params.parameters.MinMaxClip.f_min_value = -0.25f;
    params.parameters.MinMaxClip.f_max_value = 0.25f;

    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::scalar::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T,
                                                      EPILOGUE_TYPE_MINMAXCLIP>(
            Panel<const T, 1, 1>(vec.data()), Panel<const T, 1, 1>(weight.data()), bias.data(), expected.data(), k, m,
            &params);
    });
    LaunchAndSync(stream, [&](spert::Context *) {
        mlir::speir::spekernel_ext::ime2::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 32, 8>, T,
                                                    EPILOGUE_TYPE_MINMAXCLIP>(
            Panel<const T, 1, 1>(vec.data()), Panel<const T, 32, 8>(packed.data()), bias.data(), actual.data(), k, m,
            &params);
    });
    ExpectNear(expected, actual);
    for (const T value : actual) {
        EXPECT_GE(static_cast<float>(value), -0.25f);
        EXPECT_LE(static_cast<float>(value), 0.25f);
    }
}

TEST(SpeMvRvvTest, F16Ime2PackedCoversRowBlocksAndKTails) {
    RunMvPackedCase<_spe_fp16_>(64, 32, true);
    RunMvPackedCase<_spe_fp16_>(65, 33, false);
    RunMvPackedCase<_spe_fp16_>(256, 40, true);
    RunMvPackedCase<_spe_fp16_>(259, 17, false);
    RunMvPackedClipCase<_spe_fp16_>(259, 40);
}
#endif

TEST(SpeMvRvvTest, MinMaxClipUsesEpilogueParameters) {
    RunMvClipCase<float>(67, 7);
    RunMvClipCase<_spe_fp16_>(67, 5);
}

}  // namespace
