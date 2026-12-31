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

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV) && defined(__linux__)
#include <riscv_vector.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "spe_kernel_cxx.h"

namespace {
namespace sk = mlir::speir::spekernel;

using sk::spe_reduce_op;

template <typename T> void ExpectValue(T actual, T expected, bool exact, int64_t ci) {
    if constexpr (std::is_integral_v<T>) {
        EXPECT_EQ(actual, expected) << "channel=" << ci;
    } else {
        const double a = static_cast<double>(actual);
        const double e = static_cast<double>(expected);
        if (std::isnan(e)) {
            EXPECT_TRUE(std::isnan(a)) << "channel=" << ci;
        } else if (exact || std::isinf(e)) {
            EXPECT_EQ(a, e) << "channel=" << ci;
        } else {
            // Floating sums, means and L2 norms permit reordering and rounding.
            const double tol = std::is_same_v<T, double> ? 1e-12 : std::is_same_v<T, float> ? 1e-5 : 5e-3;
            EXPECT_NEAR(a, e, tol * std::max(1.0, std::abs(e))) << "channel=" << ci;
        }
    }
}

// Start from one logical sequence per channel. Compute the reference before
// packing either physical layout so a swapped kernel or extent is observable.
template <typename T> void CheckReductions(const std::vector<T> & samples, int64_t c, int64_t n) {
    SCOPED_TRACE(::testing::Message() << "c=" << c << " n=" << n << " bytes=" << sizeof(T)
                                      << " signed=" << std::is_signed_v<T>);
    ASSERT_EQ(samples.size(), c * n);
    constexpr bool has_l2 = std::is_same_v<T, float> || std::is_same_v<T, _spe_fp16_>;
    std::vector<T> sums(c), means(c), minima(c), maxima(c), norms(c);
    for (int64_t ci = 0; ci < c; ++ci) {
        const T * row  = samples.data() + ci * n;
        using Acc      = std::conditional_t<std::is_integral_v<T>, __int128, double>;
        Acc    sum     = 0;
        double squares = 0;
        T      lo      = row[0];
        T      hi      = row[0];
        for (int64_t ni = 0; ni < n; ++ni) {
            sum += static_cast<Acc>(row[ni]);
            if constexpr (has_l2) {
                const double x = static_cast<double>(row[ni]);
                squares += x * x;
            }
            if constexpr (std::is_integral_v<T>) {
                lo = std::min(lo, row[ni]);
                hi = std::max(hi, row[ni]);
            } else {
                lo = static_cast<T>(std::fmin(static_cast<double>(lo), static_cast<double>(row[ni])));
                hi = static_cast<T>(std::fmax(static_cast<double>(hi), static_cast<double>(row[ni])));
            }
        }
        // Only Sum wraps to the destination width. Mean divides the exact
        // integer sum once, including for signed values with a remainder.
        sums[ci]  = static_cast<T>(sum);
        means[ci] = static_cast<T>(sum / n);
        if constexpr (has_l2) {
            norms[ci] = static_cast<T>(std::sqrt(squares));
        }
        minima[ci] = lo;
        maxima[ci] = hi;
    }

    constexpr int64_t bytes    = sizeof(T);
    const T           sentinel = static_cast<T>(73);
    for (bool nc : { true, false }) {
        const int64_t  rows  = nc ? n : c;
        // Exercise the single-column CN path for every registered dtype and operation.
        const int64_t  pitch = nc && c == 1 ? 1 : (nc ? c : n) + 3;
        std::vector<T> input(1 + rows * pitch, static_cast<T>(127));
        for (int64_t ci = 0; ci < c; ++ci) {
            for (int64_t ni = 0; ni < n; ++ni) {
                input[1 + (nc ? ni * pitch + ci : ci * pitch + ni)] = samples[ci * n + ni];
            }
        }
        const auto run = [&](auto kernel, const std::vector<T> & expected, bool exact, const char * tag) {
            SCOPED_TRACE(tag);
            std::vector<T> output(c + 3, sentinel);
            kernel(input.data(), bytes, std::array<int64_t, 2>{ pitch * bytes, bytes }, output.data(), 2 * bytes,
                   std::array<int64_t, 2>{ bytes, 3 * bytes }, c, n);
            EXPECT_EQ(output[0], sentinel);
            EXPECT_EQ(output[1], sentinel);
            EXPECT_EQ(output.back(), sentinel);
            for (int64_t ci = 0; ci < c; ++ci) {
                ExpectValue(output[2 + ci], expected[ci], exact, ci);
            }
        };

#define CHECK_KERNELS(ARCH, LAYOUT)                                                                            \
    if constexpr (has_l2) {                                                                                    \
        run(sk::ARCH::spe_reduce_##LAYOUT<T, T, spe_reduce_op::ReduceL2>, norms, false, #ARCH "_l2_" #LAYOUT); \
    }                                                                                                          \
    run(sk::ARCH::spe_reduce_##LAYOUT<T, T, spe_reduce_op::ReduceSum>, sums, false, #ARCH "_sum_" #LAYOUT);    \
    run(sk::ARCH::spe_reduce_##LAYOUT<T, T, spe_reduce_op::ReduceMean>, means, false, #ARCH "_avg_" #LAYOUT);  \
    run(sk::ARCH::spe_reduce_##LAYOUT<T, T, spe_reduce_op::ReduceMin>, minima, true, #ARCH "_min_" #LAYOUT);   \
    run(sk::ARCH::spe_reduce_##LAYOUT<T, T, spe_reduce_op::ReduceMax>, maxima, true, #ARCH "_max_" #LAYOUT)

        if (nc) {
            CHECK_KERNELS(scalar, nc);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
            CHECK_KERNELS(rvv, nc);
#endif
        } else {
            CHECK_KERNELS(scalar, cn);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
            CHECK_KERNELS(rvv, cn);
#endif
        }
#undef CHECK_KERNELS
    }
}

template <typename T> void CheckFiniteShape(int64_t c, int64_t n) {
    std::vector<T> samples(c * n);
    for (int64_t ci = 0; ci < c; ++ci) {
        for (int64_t ni = 0; ni < n; ++ni) {
            T &           x = samples[ci * n + ni];
            const int64_t v = (ci * 23 + ni * 37) % 251 - 125;
            if constexpr (std::is_integral_v<T>) {
                // Overflow both signs without losing low bits near 64-bit
                // extrema. Other channels exercise mixed signs and codes.
                if (ci == 0) {
                    x = static_cast<T>(std::numeric_limits<T>::max() - ni % 3);
                } else if (ci == 1) {
                    x = static_cast<T>(std::numeric_limits<T>::lowest() + ni % 3);
                } else {
                    x = static_cast<T>(v);
                }
            } else {
                x = static_cast<T>(v * 0.25);
            }
        }
    }
    CheckReductions(samples, c, n);
}

template <typename T> void CheckFiniteValues() {
    // Keep the short, even, odd and single-element extents of the existing
    // sum/mean and min/max suites across every dtype.
    for (int64_t c : { 1, 4, 17, 19, 65, 129 }) {
        for (int64_t n : { 1, 2, 3, 7, 16, 17, 33, 65, 80 }) {
            CheckFiniteShape<T>(c, n);
        }
    }
    // Exercise short final strips even at VLEN=1024 with 8-bit elements and LMUL=4.
    CheckFiniteShape<T>(129, 1027);
    CheckFiniteShape<T>(1025, 9);
}

TEST(SpeReduceAllTest, ContiguousSingleColumnUsesTheSameMeanAsOneRow) {
    // 5 / 3 distinguishes the CN division from an NC reciprocal multiply.
    // With a gap between inputs only the strided column is valid.
    const auto check = [](auto nc, auto cn) {
        constexpr int64_t bytes = sizeof(float);
        float             row[]{ 1, 2, 2 }, pitched[]{ 1, 99, 2, 99, 2 };
        float             reference = 0, result = 0;
        cn(row, 0, { 3 * bytes, bytes }, &reference, 0, { bytes, bytes }, 1, 3);
        nc(row, 0, { bytes, bytes }, &result, 0, { bytes, bytes }, 1, 3);
        EXPECT_EQ(result, reference);
        nc(pitched, 0, { 2 * bytes, bytes }, &result, 0, { bytes, bytes }, 1, 3);
        EXPECT_FLOAT_EQ(result, 5.0f / 3.0f);
    };
    check(sk::scalar::spe_reduce_nc<float, float, spe_reduce_op::ReduceMean>,
          sk::scalar::spe_reduce_cn<float, float, spe_reduce_op::ReduceMean>);
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    check(sk::rvv::spe_reduce_nc<float, float, spe_reduce_op::ReduceMean>,
          sk::rvv::spe_reduce_cn<float, float, spe_reduce_op::ReduceMean>);
#endif
}

TEST(SpeReduceAllTest, NcAndCnCoverFloatingDtypesAndVectorTails) {
    CheckFiniteValues<_spe_fp16_>();
    CheckFiniteValues<float>();
    CheckFiniteValues<double>();
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
template <typename T> void CheckNcPartialSums() {
    // The even chain cancels exactly. A serial accumulator discards the
    // first small term next to 65504, even if the accumulator is FP32.
    constexpr float   small = 0x1p-10f;
    constexpr int64_t bytes = sizeof(T);
    for (const int64_t c : { 16, 32, 127, 128, 129 }) {
        const int64_t  pitch = c + 3;
        std::vector<T> input(1 + pitch * 13, T{ 0 });
        for (int64_t i = 0; i < c; ++i) {
            input[1 + i]             = 65504;
            input[1 + pitch + i]     = small;
            input[1 + 2 * pitch + i] = -65504;
            input[1 + 3 * pitch + i] = small;
        }
        // Include complete four-row preload blocks and every residual length.
        for (const int64_t n : { 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 }) {
            const auto check = [&](auto kernel, T expected) {
                std::vector<T> result(c + 2, T{ -7 });
                kernel(input.data(), bytes, { pitch * bytes, bytes }, result.data(), bytes, { bytes, bytes }, c, n);
                EXPECT_EQ(result.front(), T{ -7 });
                EXPECT_EQ(result.back(), T{ -7 });
                for (int64_t i = 0; i < c; ++i) {
                    EXPECT_EQ(static_cast<float>(result[1 + i]), static_cast<float>(expected)) << i;
                }
            };
            check(sk::rvv::spe_reduce_nc<T, T, spe_reduce_op::ReduceSum>, static_cast<T>(2 * small));
            check(sk::rvv::spe_reduce_nc<T, T, spe_reduce_op::ReduceMean>, static_cast<T>((2 * small) / n));
        }
    }
}

TEST(SpeReduceAllTest, HalfNcRetainsBothFp32PartialSumsAcrossChannelTails) {
    CheckNcPartialSums<_spe_fp16_>();
}

TEST(SpeReduceAllTest, FloatNcRetainsBothFp32PartialSumsAcrossChannelTails) {
    CheckNcPartialSums<float>();
}
#endif

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV) && defined(__linux__)
template <typename T> void CheckPreloadBounds() {
    const int64_t vl   = __riscv_vsetvlmax_e32m4();
    const int64_t page = sysconf(_SC_PAGESIZE);
    ASSERT_GT(page, 0);
    // Place the final valid element next to PROT_NONE. Padded pitches must
    // not be treated as permission to load another row or a full tail.
    const int64_t width = 3 * vl + 1;
    const int64_t span  = (9 * (width + 3) * sizeof(T) + page - 1) / page * page;
    auto *        base =
        static_cast<char *>(mmap(nullptr, span + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(base, MAP_FAILED);
    ASSERT_EQ(mprotect(base + span, page, PROT_NONE), 0);
    constexpr int64_t bytes = sizeof(T);
    for (bool nc : { false, true }) {
        for (const int64_t rows : { 1, 2, 3, 4, 5, 6, 7, 8, 9 }) {
            for (const int64_t cols : { vl - 1, vl, vl + 1, 2 * vl - 1, 2 * vl, width }) {
                const int64_t c      = nc ? cols : rows;
                const int64_t n      = nc ? rows : cols;
                const int64_t pitch  = cols + 3;
                const int64_t offset = span - ((rows - 1) * pitch + cols) * bytes;
                const auto    run    = [&](auto kernel, bool average) {
                    std::vector<T> dst(c + 2, static_cast<T>(-1));
                    kernel(base, offset, { pitch * bytes, bytes }, dst.data(), bytes, { bytes, bytes }, c, n);
                    EXPECT_EQ(static_cast<float>(dst.front()), -1);
                    EXPECT_EQ(static_cast<float>(dst.back()), -1);
                    for (int64_t i = 0; i < c; ++i) {
                        const float value = static_cast<float>(i % 7 + 1);
                        const float sum   = value * static_cast<float>(n);
                        const float mean  = nc ? sum * (1.0f / static_cast<float>(n)) : sum / static_cast<float>(n);
                        EXPECT_EQ(dst[i + 1], static_cast<T>(average ? mean : sum))
                            << "i=" << i << " c=" << c << " n=" << n;
                    }
                };
                auto * in = reinterpret_cast<T *>(base + offset);
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t j = 0; j < cols; ++j) {
                        in[r * pitch + j] = static_cast<T>((nc ? j : r) % 7 + 1);
                    }
                }
                run(nc ? sk::rvv::spe_reduce_nc<T, T, spe_reduce_op::ReduceSum> :
                         sk::rvv::spe_reduce_cn<T, T, spe_reduce_op::ReduceSum>,
                    false);
                run(nc ? sk::rvv::spe_reduce_nc<T, T, spe_reduce_op::ReduceMean> :
                         sk::rvv::spe_reduce_cn<T, T, spe_reduce_op::ReduceMean>,
                    true);
            }
        }
    }
    EXPECT_EQ(munmap(base, span + page), 0);
}

TEST(SpeReduceAllTest, FloatingPreloadHonorsPitchesAndGuardedTails) {
    CheckPreloadBounds<_spe_fp16_>();
    CheckPreloadBounds<float>();
}
#endif

TEST(SpeReduceAllTest, NcAndCnCoverSignedAndUnsignedIntegerWidths) {
    CheckFiniteValues<int8_t>();
    CheckFiniteValues<uint8_t>();
    CheckFiniteValues<int16_t>();
    CheckFiniteValues<uint16_t>();
    CheckFiniteValues<int32_t>();
    CheckFiniteValues<uint32_t>();
    CheckFiniteValues<int64_t>();
    CheckFiniteValues<uint64_t>();
}

template <typename T> void CheckNonFiniteValues() {
    constexpr int64_t c   = 6;
    constexpr int64_t n   = 1025;
    const T           inf = static_cast<T>(std::numeric_limits<float>::infinity());
    const T           nan = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
    std::vector<T>    samples(c * n, nan);
    std::fill_n(samples.begin(), n, inf);
    std::fill_n(samples.begin() + n, n, -inf);
    // One all-NaN window, then isolated finite values at the head, tail
    // and in a lane the last short vector must leave undisturbed.
    samples[3 * n]     = static_cast<T>(-4.5);
    samples[5 * n - 1] = static_cast<T>(3.5);
    samples[6 * n - 2] = static_cast<T>(7.5);
    CheckReductions(samples, c, n);
}

TEST(SpeReduceAllTest, FloatingExtremaIgnoreIsolatedNanAndPreserveAllNanAndInfinity) {
    CheckNonFiniteValues<_spe_fp16_>();
    CheckNonFiniteValues<float>();
    CheckNonFiniteValues<double>();
}

TEST(SpeReduceAllTest, DoubleExtremaPreservePrecisionBelowOneFloatUlp) {
    const double step = std::ldexp(1.0, -40);
    CheckReductions<double>({ 1.0, 1.0 + step, 1.0 - step, -1.0, -1.0 - step, -1.0 + step }, 2, 3);
}

TEST(SpeReduceAllTest, L2WidensBeforeSquaringAndBoundsLongPartialSums) {
    const std::vector<float> values{ -300, 400, 0, 0, 0, 0, 0, -3, -4 };
    CheckReductions(std::vector<_spe_fp16_>(values.begin(), values.end()), 3, 3);
    // Alternating signs keep the existing sum/mean exact while all squares accumulate.
    std::vector<float> samples(2 * 65536, 0.1f);
    for (size_t i = 1; i < samples.size(); i += 2) {
        samples[i] = -samples[i];
    }
    CheckReductions(samples, 2, 65536);
}

TEST(SpeReduceAllTest, L2PreservesInputOrderAcrossHalfRoundingBoundary) {
    // Accumulating the first and third squares before the second gives
    // sqrt(sum) == 1121.5f, which narrows to 1122 instead of 1121.
    const auto check = [](auto kernel, bool nc) {
        constexpr int64_t       n    = 64;
        const int64_t           step = nc ? 2 : 1;
        std::vector<_spe_fp16_> input(n * step, static_cast<_spe_fp16_>(0.f));
        input[0]         = static_cast<_spe_fp16_>(910.f);
        input[step]      = static_cast<_spe_fp16_>(496.25f);
        input[32 * step] = static_cast<_spe_fp16_>(428.25f);
        _spe_fp16_ output{};
        // The pitched single column must take the NC path, not the packed CN shortcut.
        kernel(input.data(), 0, { nc ? 4 : 2 * n, 2 }, &output, 0, { 2, 2 }, 1, n);
        EXPECT_EQ(static_cast<float>(output), 1121.f);
    };
    check(sk::scalar::spe_reduce_nc<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceL2>, true);
    check(sk::scalar::spe_reduce_cn<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceL2>, false);
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    check(sk::rvv::spe_reduce_nc<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceL2>, true);
    check(sk::rvv::spe_reduce_cn<_spe_fp16_, _spe_fp16_, spe_reduce_op::ReduceL2>, false);
#endif
}

TEST(SpeReduceAllTest, L2RetainsSmallBlockSumsAfterOneLargeSquare_Full) {
    // A float accumulator at 4096^2 would round away every following block of 256*(1/16)^2.
    constexpr int64_t n        = 1 << 20;
    const auto        expected = static_cast<float>(std::sqrt(4096.0 * 4096.0 + (n - 256) / 256.0));
    const auto        check    = [&](auto nc, auto cn) {
        std::vector<float> input(2 * n, 1.0f / 16);
        std::fill_n(input.begin(), 2 * 256, 0.0f);
        input[0] = input[1] = 4096;
        float output[2]{};
        nc(input.data(), 0, { 8, 4 }, output, 0, { 4, 4 }, 2, n);
        EXPECT_FLOAT_EQ(output[0], expected);
        EXPECT_FLOAT_EQ(output[1], expected);

        input[1] = 0;
        std::fill_n(input.begin() + 256, 256, 1.0f / 16);
        output[0] = 0;
        cn(input.data(), 0, { n * 4, 4 }, output, 0, { 4, 4 }, 1, n);
        EXPECT_FLOAT_EQ(output[0], expected);
    };
    check(sk::scalar::spe_reduce_nc<float, float, spe_reduce_op::ReduceL2>,
          sk::scalar::spe_reduce_cn<float, float, spe_reduce_op::ReduceL2>);
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    check(sk::rvv::spe_reduce_nc<float, float, spe_reduce_op::ReduceL2>,
          sk::rvv::spe_reduce_cn<float, float, spe_reduce_op::ReduceL2>);
#endif
}

TEST(SpeReduceAllTest, AvgFp16DoesNotOverflowIntermediateSum) {
    // 200 * 500 = 100000 exceeds the FP16 range, while the mean fits.
    constexpr int64_t c = 19, n = 200;
    CheckReductions(std::vector<_spe_fp16_>(c * n, static_cast<_spe_fp16_>(500.0f)), c, n);
}

template <typename T> void CheckWideAverage() {
    // For a 16-bit input, 65536 terms fit in a 32-bit vector lane.
    // The longer case overflows that lane before division for either sign.
    for (int64_t n : { 65536, 65539 }) {
        std::vector<T> samples(2 * n, std::numeric_limits<T>::max());
        std::fill_n(samples.begin() + n, n, std::numeric_limits<T>::lowest());
        CheckReductions(samples, 2, n);
    }
}

TEST(SpeReduceAllTest, IntegerMeanUsesExactSumAcrossAccumulatorLimit_Full) {
    CheckWideAverage<int16_t>();
    CheckWideAverage<uint16_t>();
}

}  // namespace
