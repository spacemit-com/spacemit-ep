// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spe_window_utils.h"
#include "spert_arch_info.h"
#include <array>
#include <cfenv>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <vector>
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
#include "core/core.h"
#include "rvv/quantized_average.h"
#endif

namespace {
namespace sk        = mlir::speir::spekernel;
namespace artifacts = cinn::backends;

template <typename T, typename Check> void FloatingKernels(Check check) {
    check(sk::scalar::spe_poolnd_avg_nc<T>, sk::scalar::spe_poolnd_max_nc<T>);
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) {
        check(sk::rvv::spe_poolnd_avg_nc<T>, sk::rvv::spe_poolnd_max_nc<T>);
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
#endif
}

template <typename Check> void QuantizedKernel(Check check) {
    check(sk::scalar::spe_poolnd_avg_quantize_nc<int8_t>, sk::scalar::spe_poolnd_max_nc<int8_t>);
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) {
        check(sk::rvv::spe_poolnd_avg_quantize_nc<int8_t>, sk::rvv::spe_poolnd_max_nc<int8_t>);
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
#endif
}

template <typename T> void CheckFloatingWindow() {
    constexpr int64_t        channels = 137, pitch = channels + 5;
    std::vector<T>           storage(4 * pitch, T(99));
    std::array<const T *, 3> taps{ storage.data() + 2 * pitch + 1, storage.data() + 1, storage.data() + 3 * pitch + 1 };
    for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < channels; ++c) {
            const_cast<T *>(taps[i])[c] = T(-20 + i * 3 + c % 7);
        }
    }
    FloatingKernels<T>([&](auto avg, auto max) {
        std::vector<T> output(channels + 2, T(71));
        avg(taps.data(), output.data() + 1, 3, channels, 5);
        EXPECT_EQ(float(output.front()), 71);
        EXPECT_EQ(float(output.back()), 71);
        for (int c = 0; c < channels; ++c) {
            float sum = 0;
            for (auto p : taps) {
                sum += float(p[c]);
            }
            EXPECT_EQ(float(output[c + 1]), float(T(sum / 5))) << c;
        }
        max(taps.data(), output.data() + 1, 3, channels);
        for (int c = 0; c < channels; ++c) {
            EXPECT_EQ(float(output[c + 1]), float(taps[2][c]));
        }
        EXPECT_EQ(float(output.front()), 71);
        EXPECT_EQ(float(output.back()), 71);
    });
}

TEST(PoolNdKernel, F32NoncontiguousTapAddressesAndDeclaredPadDivisor) {
    CheckFloatingWindow<float>();
}

TEST(PoolNdKernel, F16NoncontiguousTapAddressesAndDeclaredPadDivisor) {
    CheckFloatingWindow<_spe_fp16_>();
}

TEST(PoolNdKernel, EmptyTablesHaveDefinedSeedsWithoutReadingInputs) {
    FloatingKernels<float>([](auto avg, auto max) {
        float out = 9;
        avg(nullptr, &out, 0, 1, 3);
        EXPECT_EQ(out, 0);
        avg(nullptr, &out, 0, 1, 0);
        EXPECT_EQ(out, 0);
        max(nullptr, &out, 0, 1);
        EXPECT_EQ(out, -std::numeric_limits<float>::infinity());
        avg(nullptr, nullptr, 0, 0, 0);
        max(nullptr, nullptr, 0, 0);
    });
    QuantizedKernel([](auto avg, auto max) {
        int8_t out = 9;
        avg(nullptr, &out, 0, 1, 3, .5f, 27, .25f, -3);
        EXPECT_EQ(out, -3);
        avg(nullptr, &out, 0, 1, 0, .5f, 27, .25f, -3);
        EXPECT_EQ(out, -3);
        max(nullptr, &out, 0, 1);
        EXPECT_EQ(out, -128);
        avg(nullptr, nullptr, 0, 0, 0, 1, 0, 1, 0);
        max(nullptr, nullptr, 0, 0);
    });
}

TEST(PoolNdKernel, FloatingMaxKeepsInfinityAndIgnoresNanSamples) {
    FloatingKernels<float>([](auto avg, auto max) {
        const float   inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
        const float   a[]{ -inf, nan, nan }, b[]{ -inf, nan, -7 };
        const float * taps[]{ a, b };
        float         out[3];
        max(taps, out, 2, 3);
        EXPECT_EQ(out[0], -inf);
        EXPECT_EQ(out[1], -inf);
        EXPECT_EQ(out[2], -7);
        avg(taps, out, 2, 3, 2);
        EXPECT_TRUE(std::isnan(out[1]));
    });
}

TEST(PoolNdKernel, QuantizedAverageHandlesEncodingAndSaturation) {
    QuantizedKernel([](auto avg, auto max) {
        const int8_t   a[]{ -128, 127, 11, 15, 19 }, b[]{ -128, 127, 13, 17, 21 };
        const int8_t * taps[]{ a, b };
        int8_t         out[7]{ 91, 0, 0, 0, 0, 0, 91 };
        avg(taps, out + 1, 2, 5, 4, 2, 11, .5f, -3);
        const int expected[]{ -128, 127, -1, 7, 15 };
        for (int i = 0; i < 5; ++i) {
            EXPECT_EQ(out[i + 1], expected[i]);
        }
        EXPECT_EQ(out[0], 91);
        EXPECT_EQ(out[6], 91);
        max(taps, out + 1, 2, 5);
        for (int i = 0; i < 5; ++i) {
            EXPECT_EQ(out[i + 1], b[i]);
        }
    });
}

TEST(PoolNdKernel, ThreeDimensionalVolumeDoesNotOverflowInt16RawSum) {
    QuantizedKernel([](auto avg, auto) {
        std::array<int8_t, 137> row;
        row.fill(127);
        std::vector<const int8_t *> taps(343, row.data());
        std::array<int8_t, 137>     out;
        avg(taps.data(), out.data(), 343, 137, 343, .5f, 127, .25f, -9);
        for (auto v : out) {
            EXPECT_EQ(v, -9);
        }
    });
}

TEST(PoolNdKernel, FinalRoundingTiesUseEvenBeforeOddZeroPoint) {
    QuantizedKernel([](auto avg, auto) {
        const int8_t   row[]{ -7, -5, -3, -1, 1, 3, 5, 7 };
        const int8_t * taps[]{ row };
        int8_t         out[8];
        avg(taps, out, 1, 8, 2, 1, 0, 1, 3);
        const int8_t expected[]{ -1, 1, 1, 3, 3, 5, 5, 7 };
        for (int i = 0; i < 8; ++i) {
            EXPECT_EQ(out[i], expected[i]);
        }
    });
}

TEST(PoolNdKernel, PrivateFinalRoundIsIndependentOfFloatingEnvironment) {
    const int  saved   = std::fegetround();
    const auto restore = [&]() {
        std::fesetround(saved);
    };
    for (int mode : { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO }) {
        if (std::fesetround(mode) != 0) {
            restore();
            FAIL() << "cannot set rounding mode";
        }
        volatile float values[]{ -3.5f, -2.5f, -1.5f, -.5f, .5f, 1.5f, 2.5f, 3.5f };
        const int      expected[]{ -1, 1, 1, 3, 3, 5, 5, 7 };
        for (int i = 0; i < 8; ++i) {
            EXPECT_EQ(sk::QuantizeInt8Rne(values[i], 3), expected[i]);
        }
        EXPECT_EQ(sk::QuantizeInt8Rne(std::numeric_limits<float>::quiet_NaN(), 3), 3);
        EXPECT_EQ(sk::QuantizeInt8Rne(std::numeric_limits<float>::infinity(), 3), 127);
        EXPECT_EQ(sk::QuantizeInt8Rne(-std::numeric_limits<float>::infinity(), 3), -128);
    }
    restore();
}

TEST(PoolNdKernel, F16AverageAccumulatesBeforeNarrowing) {
    FloatingKernels<_spe_fp16_>([](auto avg, auto) {
        const _spe_fp16_   a(2048.0f), b(1.0f), c(-2048.0f);
        const _spe_fp16_ * taps[]{ &a, &b, &c };
        _spe_fp16_         out;
        avg(taps, &out, 3, 1, 3);
        EXPECT_EQ(float(out), float(_spe_fp16_(1.0f / 3)));
    });
}
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
TEST(PoolNdKernel, RvvFinalConversionIgnoresWorkerRoundingMode) {
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [](spert::Context *) {
        const int saved = std::fegetround();
        for (int mode : { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO }) {
            EXPECT_EQ(std::fesetround(mode), 0);
            const float  input[]{ -3.5f, -2.5f, -1.5f, -.5f, .5f, 1.5f, 2.5f, 3.5f };
            const int8_t expected[]{ -1, 1, 1, 3, 3, 5, 5, 7 };
            int8_t       out[8];
            for (size_t c = 0; c < 8;) {
                const auto vl = __riscv_vsetvl_e32m4(8 - c);
                __riscv_vse8_v_i8m1(out + c, sk::rvv::QuantizeAverage(__riscv_vle32_v_f32m4(input + c, vl), 3, vl), vl);
                c += vl;
            }
            for (int i = 0; i < 8; ++i) {
                EXPECT_EQ(out[i], expected[i]);
            }
        }
        EXPECT_EQ(std::fesetround(saved), 0);
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
}
#endif
TEST(PoolNdKernel, ArtifactSelectorsRejectUnsupportedDtypesAndKeepScalarFallback) {
    using A = artifacts::SpeKernelArch;
    using D = artifacts::SpeKernelDType;
    SpineArchInfoDef device{};
    device.fields.vector_info              = 32;
    device.fields.core_ext_info.fields.rvv = 1;
    for (const auto target : {
             artifacts::SpeKernelTarget{ 0,            artifacts::kSpeKernelRvv },
             artifacts::SpeKernelTarget{ device.value, 0                        },
             artifacts::SpeKernelTarget{ device.value, artifacts::kSpeKernelRvv }
    }) {
        const auto expected = target.arch && target.capabilities ? A::kRvv : A::kScalar;
        EXPECT_EQ(artifacts::SelectSpePoolNdMaxNcNs(target, int(D::kInt8)).arch, expected);
        EXPECT_EQ(artifacts::SelectSpePoolNdAvgNcNs(target, int(D::kFloat16)).arch, expected);
        EXPECT_EQ(artifacts::SelectSpePoolNdAvgQuantizeNcNs(target, int(D::kInt8)).arch, expected);
        EXPECT_EQ(artifacts::SelectSpePoolNdMaxNcNs(target, int(D::kFloat32)).scope,
                  artifacts::SpeKernelScope::kSpeKernel);
    }
    EXPECT_THROW(artifacts::SelectSpePoolNdAvgNcNs({ 0, 0 }, int(D::kInt8)), std::invalid_argument);
    EXPECT_THROW(artifacts::SelectSpePoolNdAvgQuantizeNcNs({ 0, 0 }, int(D::kFloat32)), std::invalid_argument);
    EXPECT_THROW(artifacts::SelectSpePoolNdMaxNcNs({ 0, 0 }, int(D::kInt16)), std::invalid_argument);
}
}  // namespace
