// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <vector>

namespace {
namespace sk = mlir::speir::spekernel;
using sk::spe_reduce_op;
using Kernel = decltype(&sk::scalar::spe_reduce_quantize_nc<int8_t, int8_t, spe_reduce_op::ReduceSum>);

template <typename Check> void ForEachKernelPair(Check check) {
    check(true, sk::scalar::spe_reduce_quantize_nc<int8_t, int8_t, spe_reduce_op::ReduceSum>,
          sk::scalar::spe_reduce_quantize_nc<int8_t, int8_t, spe_reduce_op::ReduceMean>);
    check(false, sk::scalar::spe_reduce_quantize_cn<int8_t, int8_t, spe_reduce_op::ReduceSum>,
          sk::scalar::spe_reduce_quantize_cn<int8_t, int8_t, spe_reduce_op::ReduceMean>);
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    check(true, sk::rvv::spe_reduce_quantize_nc<int8_t, int8_t, spe_reduce_op::ReduceSum>,
          sk::rvv::spe_reduce_quantize_nc<int8_t, int8_t, spe_reduce_op::ReduceMean>);
    check(false, sk::rvv::spe_reduce_quantize_cn<int8_t, int8_t, spe_reduce_op::ReduceSum>,
          sk::rvv::spe_reduce_quantize_cn<int8_t, int8_t, spe_reduce_op::ReduceMean>);
#endif
}

TEST(SpeReduceQuantized, NonSquareViewReducesNAndRoundsBeforeAddingOddZeroPoint) {
    // The same two physical rows yield three column totals in NC and two
    // row totals in CN. Half ties must round before adding the output zp.
    int8_t input[] = { -99, 1, 2, 3, -99, 10, 20, 30 };
    ForEachKernelPair([&](bool nc, Kernel sum, Kernel mean) {
        SCOPED_TRACE(nc ? "NC" : "CN");
        const int64_t c = nc ? 3 : 2, n = nc ? 2 : 3;
        using Output = std::array<int8_t, 5>;
        Output out{ 77, 77, 77, 77, 77 };
        sum(input, 1, { 4, 1 }, out.data(), 1, { 1, 1 }, c, n, .25f, 1, .5f, -3);
        EXPECT_EQ(out, (nc ? Output{ 77, 1, 7, 13, 77 } : Output{ 77, -1, 25, 77, 77 }));
        out.fill(77);
        mean(input, 1, { 4, 1 }, out.data(), 1, { 1, 1 }, c, n, .25f, 1, .5f, -3);
        EXPECT_EQ(out, (nc ? Output{ 77, -1, 2, 5, 77 } : Output{ 77, -3, 7, 77, 77 }));
    });
}

TEST(SpeReduceQuantized, SingleColumnRealMeanIgnoresOutputEncoding) {
    // Average the centered values [0,1,5] before applying the input scale.
    // The real output must not be rounded or shifted by the output encoding.
    int8_t     input[]{ -99, 1, 2, 6 };
    const auto check = [&](auto kernel, auto value) {
        using T = decltype(value);
        T output{};
        kernel(input, 1, { 1, 1 }, &output, 0, { sizeof(T), sizeof(T) }, 1, 3, .25f, 1, 4.f, 5);
        EXPECT_EQ(static_cast<float>(output), .5f);
    };
    check(sk::scalar::spe_reduce_quantize_nc<int8_t, float, spe_reduce_op::ReduceMean>, float{});
    check(sk::scalar::spe_reduce_quantize_nc<int8_t, _spe_fp16_, spe_reduce_op::ReduceMean>, _spe_fp16_{});
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    check(sk::rvv::spe_reduce_quantize_nc<int8_t, float, spe_reduce_op::ReduceMean>, float{});
    check(sk::rvv::spe_reduce_quantize_nc<int8_t, _spe_fp16_, spe_reduce_op::ReduceMean>, _spe_fp16_{});
#endif
}

TEST(SpeReduceQuantized, WideAccumulationPrecedesConversionForStridedViewsAndVectorTails) {
    // Both dimensions cross 128 lanes. Constant channels overflow I16 in
    // both directions, while the mixed channels expose premature saturation.
    constexpr int64_t c = 131, n = 259;
    ForEachKernelPair([&](bool nc, Kernel sum, Kernel mean) {
        for (int64_t inner : { 1, 2 }) {
            const int64_t          pitch = (nc ? c : n) * inner + 7;
            std::vector<int8_t>    input(3 + (nc ? n : c) * pitch, -99);
            std::array<int64_t, c> sums{};
            for (int64_t ci = 0; ci < c; ++ci) {
                for (int64_t ni = 0; ni < n; ++ni) {
                    const int8_t value = ci % 3 == 0 ? 127 : ci % 3 == 1 ? -128 : (ni * 37 + ci * 13) % 256 - 128;
                    input[3 + (nc ? ni * pitch + ci * inner : ci * pitch + ni * inner)] = value;
                    sums[ci] += int64_t(value) + 1;
                }
            }
            for (int64_t out_pitch : { 1, 3 }) {
                for (auto kernel : { sum, mean }) {
                    SCOPED_TRACE(::testing::Message()
                                 << nc << "/" << inner << "/" << out_pitch << "/" << (kernel == mean));
                    const float         scale = (.125f / (kernel == mean ? n : 1)) / .25f;
                    std::vector<int8_t> expected(5 + c * out_pitch, 77), output(expected);
                    for (int64_t ci = 0; ci < c; ++ci) {
                        const float rounded          = std::nearbyint(float(sums[ci]) * scale);
                        expected[2 + ci * out_pitch] = static_cast<int8_t>(std::clamp(rounded + 11, -128.f, 127.f));
                    }
                    kernel(input.data(), 3, { pitch, inner }, output.data(), 2, { out_pitch, 1 }, c, n, .125f, -1, .25f,
                           11);
                    EXPECT_EQ(output, expected);
                }
            }
        }
    });
}

#if defined(__linux__)
TEST(SpeReduceQuantized, LastTapAtGuardPageWithExtremeZeroPoints) {
    // The last useful byte immediately precedes a guard page. Neither
    // a pipelined preload nor an unmasked short strip may read past it.
    const long page = sysconf(_SC_PAGESIZE);
    ASSERT_GT(page, 0);

    struct Mapping {
        void * base;
        size_t size;

        ~Mapping() {
            if (base != MAP_FAILED) {
                munmap(base, size);
            }
        }
    } mapping{ mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0),
               static_cast<size_t>(2 * page) };

    ASSERT_NE(mapping.base, MAP_FAILED);
    auto * end = static_cast<int8_t *>(mapping.base) + page;
    ASSERT_EQ(mprotect(end, page, PROT_NONE), 0);

    ForEachKernelPair([&](bool nc, Kernel sum, Kernel mean) {
        for (const int64_t n : { 1, 2, 3, 4, 5, 7, 8, 9, 127, 128, 129, 255, 256, 257, 511, 512, 513 }) {
            // The compact single column can use the CN tail. With a gap
            // the same final tap must still be read at its NC address.
            for (auto [c, gap] : {
                     std::array<int64_t, 2>{ 1, 0 },
                      { 1, 1 },
                      { 5, 1 }
            }) {
                const int64_t pitch = (nc ? c : n) + gap;
                const int64_t span  = pitch * (nc ? n : c) - gap;
                ASSERT_LE(span, page);
                auto * input = end - span;
                for (const int zp : { -128, 127 }) {
                    SCOPED_TRACE(::testing::Message() << nc << "/" << n << "/" << c << "/" << zp);
                    // Large raw sums cancel the zero point exactly. Every
                    // output's entire centered contribution comes from its final tap.
                    std::fill(input, end, static_cast<int8_t>(zp));
                    const int sign = zp < 0 ? 1 : -1;
                    for (int64_t ci = 0; ci < c; ++ci) {
                        input[nc ? (n - 1) * pitch + ci : ci * pitch + n - 1] =
                            static_cast<int8_t>(zp + sign * (ci + 1));
                    }
                    for (const auto kernel : { sum, mean }) {
                        std::vector<int8_t> out(c + 2, 77);
                        kernel(input, 0, { pitch, 1 }, out.data(), 1, { 1, 1 }, c, n,
                               kernel == mean ? static_cast<float>(n) : 1.f, zp, 1.f, 3);
                        EXPECT_EQ(out.front(), 77);
                        EXPECT_EQ(out.back(), 77);
                        for (int64_t ci = 0; ci < c; ++ci) {
                            EXPECT_EQ(out[ci + 1], 3 + sign * (ci + 1));
                        }
                    }
                }
            }
        }
    });
}
#endif

TEST(SpeReduceQuantized, FinalRoundingIsNearestEvenAcrossLayoutsAndFallbacks) {
    struct RoundingGuard {
        int mode = std::fegetround();

        ~RoundingGuard() { std::fesetround(mode); }
    } guard;

    ForEachKernelPair([&](bool nc, Kernel sum, Kernel mean) {
        for (int mode : { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO }) {
            ASSERT_EQ(std::fesetround(mode), 0);
            // With a single result, either orientation reads the same pair.
            // Pitched outputs also exercise the RVV-to-scalar fallback.
            for (int pitch : { 1, 3 }) {
                SCOPED_TRACE(::testing::Message() << nc << "/" << mode << "/" << pitch);
                for (int v : { -5, -3, -1, 1, 3, 5 }) {
                    int8_t    input[]{ static_cast<int8_t>(v), 0 };
                    const int rounded = (v > 0 ? 1 : -1) * (std::abs(v) == 1 ? 0 : 2);
                    for (auto kernel : { sum, mean }) {
                        int8_t output = 0;
                        kernel(input, 0, { nc ? 1 : 2, 1 }, &output, 0, { pitch, 1 }, 1, 2, kernel == mean ? 1.f : .5f,
                               0, 1.f, 3);
                        EXPECT_EQ(output, rounded + 3);
                    }
                }
            }
        }
    });
}

TEST(SpeReduceQuantized, OverflowingScaleKeepsZeroAndSaturatesBothSigns) {
    // Finite scales can yield infinity after division. The middle lane
    // then has zero times infinity and must encode the output zero point.
    int8_t input[]{ 6, 7, 8 };
    ForEachKernelPair([&](bool nc, Kernel sum, Kernel mean) {
        for (const int zp : { -128, 19, 127 }) {
            for (const auto kernel : { sum, mean }) {
                std::array<int8_t, 3> output{};
                kernel(input, 0, { nc ? 3 : 1, 1 }, output.data(), 0, { 1, 1 }, 3, 1, std::numeric_limits<float>::max(),
                       7, std::numeric_limits<float>::min(), zp);
                EXPECT_EQ(output[0], -128);
                EXPECT_EQ(output[1], zp);
                EXPECT_EQ(output[2], 127);
            }
        }
    });
}

TEST(SpeReduceQuantized, FallsBackBeforeCenteredInt32Overflow_Full) {
    constexpr int64_t   limit = std::numeric_limits<int32_t>::max() / 255;
    std::vector<int8_t> input(limit + 1, 127);
    ForEachKernelPair([&](bool nc, Kernel sum, Kernel mean) {
        for (int64_t n : { limit, limit + 1 }) {
            SCOPED_TRACE(::testing::Message() << nc << "/" << n);
            const int64_t pitch  = nc ? 1 : n;
            int8_t        output = 0;
            sum(input.data(), 0, { pitch, 1 }, &output, 0, { 1, 1 }, 1, n, 1, -128, 33554432.f, -3);
            EXPECT_EQ(output, std::nearbyint(double(n) * 255 / 33554432.) - 3);
            mean(input.data(), 0, { pitch, 1 }, &output, 0, { 1, 1 }, 1, n, 1, -128, 4.f, -7);
            EXPECT_EQ(output, 57);
        }
    });
}
}  // namespace
