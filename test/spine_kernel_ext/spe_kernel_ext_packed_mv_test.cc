// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_ext.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <type_traits>
#include <vector>

using mlir::speir::spekernel_ext::Panel;

namespace {
namespace ext = mlir::speir::spekernel_ext;
using Params  = mlir::speir::spekernel::spe_epilogue_params_t<float>;

// These checks exercise the public declarations without relying on link failures.
template <class V, class W, class = void> struct CanBindMv : std::false_type {};

template <class V, class W>
struct CanBindMv<V, W, std::void_t<decltype(&ext::scalar::spe_mv_v2<V, W, float, EPILOGUE_TYPE_NONE>)>>
    : std::true_type {};

using DenseVector  = Panel<const float, 1, 1>;
using PackedWeight = Panel<const float, 16, 8, true>;
static_assert(CanBindMv<DenseVector, PackedWeight>::value);
static_assert(!CanBindMv<Panel<const float, 1, 8>, PackedWeight>::value);
static_assert(!CanBindMv<Panel<const _spe_fp16_, 1, 1>, PackedWeight>::value);
static_assert(!CanBindMv<Panel<float, 1, 1>, PackedWeight>::value);
static_assert(!CanBindMv<DenseVector, Panel<float, 16, 8, true>>::value);

template <typename T, size_t epilogue> void CheckPackedMV(bool rvv) {
    constexpr int64_t nb = std::is_same_v<T, float> ? 16 : 32, kb = 8;
    for (int64_t k : { 1, 8, 35, 259 }) {
        for (int64_t m : { int64_t{ 1 }, nb, nb + 3, 2 * nb + 1 }) {
            for (bool with_bias : { false, true }) {
                SCOPED_TRACE(::testing::Message() << k << "x" << m << " bias=" << with_bias);
                const int64_t  kc = (k + 7) / 8, nc = (m + nb - 1) / nb;
                // Nonzero poison in padded lanes catches accidental participation
                // of padded K; exact-sized input/bias and output guards cover tails.
                std::vector<T> input(k), bias(m), packed(nc * kc * nb * kb, T(17));
                std::vector<T> output(m + 2, T(19));
                for (int64_t i = 0; i < k; ++i) {
                    input[i] = T(float(i % 13 - 6) / 16);
                }
                for (int64_t n = 0; n < m; ++n) {
                    bias[n] = T(float(n % 7 - 3) / 8);
                    for (int64_t i = 0; i < k; ++i) {
                        packed[(((n / nb) * kc + i / kb) * kb + i % kb) * nb + n % nb] =
                            T(float((n * k + i) % 17 - 8) / 16);
                    }
                }
                Params params{};
                params.parameters.MinMaxClip.f_min_value = -.25f;
                params.parameters.MinMaxClip.f_max_value = .5f;
                auto kernel = ext::scalar::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, nb, kb, true>, T, epilogue>;
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
                if (rvv) {
                    kernel = ext::rvv::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, nb, kb, true>, T, epilogue>;
                }
#else
                (void) rvv;
#endif
                kernel(Panel<const T, 1, 1>(input.data()), Panel<const T, nb, kb, true>(packed.data()),
                       with_bias ? bias.data() : nullptr, output.data() + 1, k, m, &params);
                for (int64_t n = 0; n < m; ++n) {
                    float expected = 0;
                    for (int64_t i = 0; i < k; ++i) {
                        expected += float(input[i]) * float(T(float((n * k + i) % 17 - 8) / 16));
                    }
                    if (with_bias) {
                        expected += float(bias[n]);
                    }
                    if constexpr (epilogue == EPILOGUE_TYPE_MINMAXCLIP) {
                        expected = std::clamp(expected, -.25f, .5f);
                    }
                    EXPECT_NEAR(float(output[n + 1]), float(T(expected)), (std::is_same_v<T, float> ? 1e-6 : 1e-3));
                }
                EXPECT_EQ(float(output.front()), 19);
                EXPECT_EQ(float(output.back()), 19);
            }
        }
    }
}

template <typename T> void CheckAll(bool rvv) {
    CheckPackedMV<T, EPILOGUE_TYPE_NONE>(rvv);
    CheckPackedMV<T, EPILOGUE_TYPE_MINMAXCLIP>(rvv);
}

TEST(PackedMVScalar, F32InnerNLayout) {
    CheckAll<float>(false);
}

TEST(PackedMVScalar, F16InnerNLayout) {
    CheckAll<_spe_fp16_>(false);
}
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
TEST(PackedMVRvv, F32InnerNLayout) {
    CheckAll<float>(true);
}

TEST(PackedMVRvv, F16InnerNLayout) {
    CheckAll<_spe_fp16_>(true);
}
#endif
}  // namespace
