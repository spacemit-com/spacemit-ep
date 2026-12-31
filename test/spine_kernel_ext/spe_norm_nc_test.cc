// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

namespace {
namespace ext = mlir::speir::spekernel_ext;

#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
#define KERNELS(scope, name, ...)                                         \
    std::array {                                                          \
        &scope::scalar::name<__VA_ARGS__>, &scope::rvv::name<__VA_ARGS__> \
    }
#else
#define KERNELS(scope, name, ...)         \
    std::array {                          \
        &scope::scalar::name<__VA_ARGS__> \
    }
#endif

// Distinct row/channel pitches and nonzero offsets expose accidental dense
// addressing while C=67 covers vector tails on the supported RVV targets.
template <typename I, typename O> struct Rows {
    static constexpr int64_t n = 2, c = 67, in_offset = 2, out_offset = 3;
    static constexpr int64_t input_pitch = 2 * c + 5, output_pitch = 3 * c + 7;
    std::vector<I>           x = std::vector<I>(in_offset + n * input_pitch, I(9));
    std::vector<O>           g = std::vector<O>(c);
    std::vector<O>           y = std::vector<O>(out_offset + n * output_pitch, O(17));

    Rows() {
        for (int64_t i = 0; i < c; ++i) {
            g[i] = O(.75f + (i % 5) / 16.f);
            for (int64_t row = 0; row < n; ++row) {
                x[in_offset + row * input_pitch + 2 * i] = I((int((i * 13 + row) % 43) - 21) / 16.f);
            }
        }
    }

    float Input(int64_t row, int64_t i) const { return float(x[in_offset + row * input_pitch + 2 * i]); }

    void Expect(int64_t row, int64_t i, float expected) const {
        EXPECT_NEAR(float(y[out_offset + row * output_pitch + 3 * i]), float(O(expected)),
                    sizeof(O) == 2 ? .002 : 3e-6);
    }

    void CheckPadding() const {
        for (size_t i = 0; i < y.size(); ++i) {
            const int64_t relative = int64_t(i) - out_offset;
            const bool    active   = relative >= 0 && relative / output_pitch < n && relative % output_pitch < 3 * c &&
                                relative % output_pitch % 3 == 0;
            if (!active) {
                EXPECT_EQ(float(y[i]), 17);
            }
        }
    }
};

template <typename I, typename O> void CheckRms() {
    for (auto kernel : KERNELS(mlir::speir::spekernel, spe_rms_norm_nc, I, O)) {
        Rows<I, O> rows;
        kernel(rows.x.data(), rows.in_offset * sizeof(I), rows.input_pitch * sizeof(I), 2 * sizeof(I), rows.g.data(),
               rows.y.data(), rows.out_offset * sizeof(O), rows.output_pitch * sizeof(O), 3 * sizeof(O), rows.n, rows.c,
               1e-5f);
        for (int64_t row = 0; row < rows.n; ++row) {
            float square = 0;
            for (int64_t i = 0; i < rows.c; ++i) {
                const float v = rows.Input(row, i);
                square += v * v;
            }
            const float inv = 1.f / std::sqrt(square / rows.c + 1e-5f);
            for (int64_t i = 0; i < rows.c; ++i) {
                rows.Expect(row, i, float(I(rows.Input(row, i) * inv)) * float(rows.g[i]));
            }
        }
        rows.CheckPadding();
    }
}

TEST(NormalizationNc, RmsRoundsNormalizedInputBeforeMixedAffine) {
    CheckRms<float, float>();
    CheckRms<float, _spe_fp16_>();
    CheckRms<_spe_fp16_, float>();
    CheckRms<_spe_fp16_, _spe_fp16_>();
}

template <typename I, typename O> void CheckSimplified() {
    for (auto kernel : KERNELS(mlir::speir::spekernel, spe_simplified_layer_norm_nc, I, O)) {
        Rows<I, O>         rows;
        std::vector<float> inverse(rows.n);
        for (const bool emit_inverse : { true, false }) {
            kernel(rows.x.data(), rows.in_offset * sizeof(I), rows.input_pitch * sizeof(I), 2 * sizeof(I),
                   rows.g.data(), rows.y.data(), rows.out_offset * sizeof(O), rows.output_pitch * sizeof(O),
                   3 * sizeof(O), emit_inverse ? inverse.data() : nullptr, rows.n, rows.c, 1e-5f);
            for (int64_t row = 0; row < rows.n; ++row) {
                float square = 0;
                for (int64_t i = 0; i < rows.c; ++i) {
                    const float v = rows.Input(row, i);
                    square += v * v;
                }
                const float inv = 1.f / std::sqrt(square / rows.c + 1e-5f);
                if (emit_inverse) {
                    EXPECT_NEAR(inverse[row], inv, 2e-6);
                }
                for (int64_t i = 0; i < rows.c; ++i) {
                    rows.Expect(row, i, rows.Input(row, i) * inv * float(rows.g[i]));
                }
            }
            rows.CheckPadding();
        }
    }
}

TEST(NormalizationNc, SimplifiedRetainsFloatIntermediatesAndOptionalInverse) {
    CheckSimplified<float, float>();
    CheckSimplified<float, _spe_fp16_>();
    CheckSimplified<_spe_fp16_, float>();
    CheckSimplified<_spe_fp16_, _spe_fp16_>();
}

template <typename I, typename O> void CheckSkip() {
    for (auto kernel : KERNELS(mlir::speir::spekernel, spe_skip_simplified_layer_norm_nc, I, O)) {
        Rows<I, O>         rows;
        std::vector<I>     skip(rows.n * rows.c), pre(rows.c), residual(rows.n * rows.c);
        std::vector<float> inverse(rows.n), mean(rows.n);
        for (int64_t i = 0; i < rows.c; ++i) {
            pre[i] = I((int(i % 3) - 1) / 64.f);
            for (int64_t row = 0; row < rows.n; ++row) {
                // The small skip/bias contributions must survive FP32 summation
                // even when the stored residual rounds them away in FP16.
                rows.x[rows.in_offset + row * rows.input_pitch + 2 * i] = I(16 + rows.Input(row, i));
                skip[row * rows.c + i]                                  = I((int(i % 7) - 3) / 1024.f);
            }
        }
        for (const bool emit_residual : { true, false }) {
            kernel(rows.x.data(), rows.in_offset * sizeof(I), rows.input_pitch * sizeof(I), 2 * sizeof(I),
                   rows.g.data(), skip.data(), pre.data(), rows.y.data(), rows.out_offset * sizeof(O),
                   rows.output_pitch * sizeof(O), 3 * sizeof(O), emit_residual ? residual.data() : nullptr,
                   emit_residual ? nullptr : mean.data(), emit_residual ? nullptr : inverse.data(), rows.n, rows.c,
                   1e-5f);
            for (int64_t row = 0; row < rows.n; ++row) {
                const auto value = [&](int64_t i) {
                    return rows.Input(row, i) + float(skip[row * rows.c + i]) + float(pre[i]);
                };
                float square = 0;
                for (int64_t i = 0; i < rows.c; ++i) {
                    const float v = value(i);
                    square += v * v;
                }
                const float inv = 1.f / std::sqrt(square / rows.c + 1e-5f);
                if (!emit_residual) {
                    EXPECT_NEAR(inverse[row], inv, 1e-8);
                    EXPECT_FLOAT_EQ(mean[row], 0);
                }
                for (int64_t i = 0; i < rows.c; ++i) {
                    rows.Expect(row, i, value(i) * inv * float(rows.g[i]));
                    if (emit_residual) {
                        EXPECT_EQ(float(residual[row * rows.c + i]), float(I(value(i))));
                    }
                }
            }
            rows.CheckPadding();
        }
    }
}

TEST(NormalizationNc, SkipPreservesSumPrecisionAndIndependentOptionalOutputs) {
    CheckSkip<float, float>();
    CheckSkip<float, _spe_fp16_>();
    CheckSkip<_spe_fp16_, float>();
    CheckSkip<_spe_fp16_, _spe_fp16_>();
}

TEST(NormalizationNc, ContiguousAndStridedChannelsMatchScalar) {
    auto verify = []<typename T>(int64_t in_step, int64_t out_step) {
        constexpr int64_t n = 3, c = 131;
        const int64_t     in_row = c * in_step + 3, out_row = c * out_step + 5;
        std::vector<T>    x(n * in_row, T(0)), skip(n * c), pre(c), gamma(c), beta(c);
        std::vector<T>    y_ref(n * out_row, T(17)), y_test(n * out_row, T(17));
        for (int64_t i = 0; i < c; ++i) {
            gamma[i] = T(0.8f + (i % 7) * 0.05f);
            beta[i]  = T(-0.15f + (i % 5) * 0.04f);
            pre[i]   = T(((i % 3) - 1) * 0.0625f);
            for (int64_t r = 0; r < n; ++r) {
                x[r * in_row + i * in_step] = T(((r * 17 + i * 11) % 29 - 14) * 0.125f);
                skip[r * c + i]             = T(((r * 5 + i * 3) % 13 - 6) * 0.0625f);
            }
        }
        const float tol = sizeof(T) == 2 ? 2e-3f : 3e-6f;
        auto        cmp = [&]() {
            for (size_t i = 0; i < y_ref.size(); ++i) {
                EXPECT_NEAR(float(y_test[i]), float(y_ref[i]), tol);
            }
        };

        std::fill(y_ref.begin(), y_ref.end(), T(17));
        mlir::speir::spekernel::scalar::spe_rms_norm_nc<T, T>(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T),
                                                              gamma.data(), y_ref.data(), 0, out_row * sizeof(T),
                                                              out_step * sizeof(T), n, c, 1e-5f);
        for (auto kernel : KERNELS(mlir::speir::spekernel, spe_rms_norm_nc, T, T)) {
            std::fill(y_test.begin(), y_test.end(), T(17));
            kernel(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), y_test.data(), 0,
                   out_row * sizeof(T), out_step * sizeof(T), n, c, 1e-5f);
            cmp();
        }

        std::vector<float> inv_ref(n), inv_test(n);
        std::fill(y_ref.begin(), y_ref.end(), T(17));
        mlir::speir::spekernel::scalar::spe_simplified_layer_norm_nc<T, T>(
            x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), y_ref.data(), 0, out_row * sizeof(T),
            out_step * sizeof(T), inv_ref.data(), n, c, 1e-5f);
        for (auto kernel : KERNELS(mlir::speir::spekernel, spe_simplified_layer_norm_nc, T, T)) {
            std::fill(y_test.begin(), y_test.end(), T(17));
            kernel(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), y_test.data(), 0,
                   out_row * sizeof(T), out_step * sizeof(T), inv_test.data(), n, c, 1e-5f);
            cmp();
            for (int64_t r = 0; r < n; ++r) {
                EXPECT_NEAR(inv_test[r], inv_ref[r], 2e-6f);
            }
        }

        std::vector<T> res_ref(n * c), res_test(n * c);
        std::fill(y_ref.begin(), y_ref.end(), T(17));
        mlir::speir::spekernel::scalar::spe_skip_simplified_layer_norm_nc<T, T>(
            x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), skip.data(), pre.data(), y_ref.data(),
            0, out_row * sizeof(T), out_step * sizeof(T), res_ref.data(), nullptr, inv_ref.data(), n, c, 1e-5f);
        for (auto kernel : KERNELS(mlir::speir::spekernel, spe_skip_simplified_layer_norm_nc, T, T)) {
            std::fill(y_test.begin(), y_test.end(), T(17));
            kernel(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), skip.data(), pre.data(),
                   y_test.data(), 0, out_row * sizeof(T), out_step * sizeof(T), res_test.data(), nullptr,
                   inv_test.data(), n, c, 1e-5f);
            cmp();
            for (size_t i = 0; i < res_ref.size(); ++i) {
                EXPECT_NEAR(float(res_test[i]), float(res_ref[i]), tol);
            }
        }

        std::fill(y_ref.begin(), y_ref.end(), T(17));
        ext::scalar::spe_instance_norm_nc<T>(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(),
                                             beta.data(), y_ref.data(), 0, out_row * sizeof(T), out_step * sizeof(T), n,
                                             c, 1e-5f);
        for (auto kernel : KERNELS(ext, spe_instance_norm_nc, T)) {
            std::fill(y_test.begin(), y_test.end(), T(17));
            kernel(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), beta.data(), y_test.data(), 0,
                   out_row * sizeof(T), out_step * sizeof(T), n, c, 1e-5f);
            cmp();
        }

        std::fill(y_ref.begin(), y_ref.end(), T(17));
        ext::scalar::spe_group_norm_nc<T, false>(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(),
                                                 beta.data(), y_ref.data(), 0, out_row * sizeof(T),
                                                 out_step * sizeof(T), n, c, 1e-5f);
        for (auto kernel : KERNELS(ext, spe_group_norm_nc, T, false)) {
            std::fill(y_test.begin(), y_test.end(), T(17));
            kernel(x.data(), 0, in_row * sizeof(T), in_step * sizeof(T), gamma.data(), beta.data(), y_test.data(), 0,
                   out_row * sizeof(T), out_step * sizeof(T), n, c, 1e-5f);
            cmp();
        }
    };
    for (int64_t in_step : { 1, 2 }) {
        for (int64_t out_step : { 1, 2 }) {
            verify.template operator()<float>(in_step, out_step);
            verify.template operator()<_spe_fp16_>(in_step, out_step);
        }
    }
}

template <typename T> void CheckInstance() {
    for (auto kernel : KERNELS(ext, spe_instance_norm_nc, T)) {
        constexpr int64_t n = 2, c = 5, input_pitch = 13, output_pitch = 17;
        std::vector<T>    x(1 + n * input_pitch, T(9)), y(2 + n * output_pitch, T(17));
        std::vector<T>    gamma(c, T(.81f)), beta(c, T(.13f));
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t i = 0; i < c; ++i) {
                x[1 + row * input_pitch + 2 * i] = T((sizeof(T) == 4 ? 8192.f : 64.f) + (i - 2) / 4.f + row);
            }
        }
        kernel(x.data(), sizeof(T), input_pitch * sizeof(T), 2 * sizeof(T), gamma.data(), beta.data(), y.data(),
               2 * sizeof(T), output_pitch * sizeof(T), 3 * sizeof(T), n, c, 1e-5f);
        for (int64_t row = 0; row < n; ++row) {
            // Variance is exactly 1/8 despite the large offset. Raw moments
            // lose it for FP32, so this fixes the centered two-pass contract.
            const float inverse = 1.f / std::sqrt(.125f + 1e-5f);
            for (int64_t i = 0; i < c; ++i) {
                const float expected = float(T((i - 2) / 4.f * inverse * float(gamma[i]) + float(beta[i])));
                EXPECT_NEAR(float(y[2 + row * output_pitch + 3 * i]), expected, sizeof(T) == 2 ? .002 : 3e-6);
                EXPECT_EQ(float(y[2 + row * output_pitch + 3 * i + 1]), 17);
            }
        }
        EXPECT_EQ(float(y[0]), 17);
    }
}

TEST(NormalizationNc, InstanceUsesCenteredVarianceWithPitchedRows) {
    CheckInstance<float>();
    CheckInstance<_spe_fp16_>();
}

template <typename T, bool input_precision> void CheckGroup() {
    for (auto kernel : KERNELS(ext, spe_group_norm_nc, T, input_precision)) {
        constexpr int64_t          n = 2, c = 5, input_pitch = 13, output_pitch = 17;
        const std::array<float, c> values{ .23f, .79f, 1.37f, -.17f, 1.89f };
        std::vector<T>             x(1 + n * input_pitch, T(9)), y(2 + n * output_pitch, T(17));
        std::vector<T>             g(c, T(.81f)), b(c, T(.13f));
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t i = 0; i < c; ++i) {
                x[1 + row * input_pitch + 2 * i] = T(values[i] + row / 16.f);
            }
        }
        kernel(x.data(), sizeof(T), input_pitch * sizeof(T), 2 * sizeof(T), g.data(), b.data(), y.data(), 2 * sizeof(T),
               output_pitch * sizeof(T), 3 * sizeof(T), n, c, 1e-4f);
        const auto cast = [](float value) {
            volatile float stored = float(T(value));
            return stored;
        };
        for (int64_t row = 0; row < n; ++row) {
            const auto value = [&](int64_t i) {
                return float(x[1 + row * input_pitch + 2 * i]);
            };
            float mean = 0, square = 0;
            for (int64_t i = 0; i < c; ++i) {
                const float v = value(i);
                mean += v;
                square += input_precision ? cast(v * v) : v * v;
            }
            mean /= c;
            square /= c;
            if constexpr (input_precision) {
                mean   = cast(mean);
                square = cast(square);
            }
            float variance = square - (input_precision ? cast(mean * mean) : mean * mean);
            if constexpr (input_precision) {
                variance = cast(variance);
            }
            float stabilized = variance + (input_precision ? cast(1e-4f) : 1e-4f);
            if constexpr (input_precision) {
                stabilized = cast(stabilized);
            }
            float deviation = std::sqrt(stabilized);
            if constexpr (input_precision) {
                deviation = cast(deviation);
            }
            for (int64_t i = 0; i < c; ++i) {
                const float centered = input_precision ? cast(value(i) - mean) : value(i) - mean;
                const float norm     = cast(centered / deviation);
                const float expected = cast(cast(norm * float(g[i])) + float(b[i]));
                if constexpr (sizeof(T) == 2) {
                    EXPECT_EQ(float(y[2 + row * output_pitch + 3 * i]), expected);
                } else {
                    EXPECT_NEAR(float(y[2 + row * output_pitch + 3 * i]), expected, 3e-6);
                }
                EXPECT_EQ(float(y[2 + row * output_pitch + 3 * i + 1]), 17);
            }
        }
        EXPECT_EQ(float(y[0]), 17);
    }
}

TEST(NormalizationNc, Group18RoundsFunctionTensorsAndGroup21RoundsOnlyAffine) {
    CheckGroup<float, true>();
    CheckGroup<_spe_fp16_, true>();
    CheckGroup<float, false>();
    CheckGroup<_spe_fp16_, false>();
}

TEST(NormalizationNc, IndependentSelectorsMatchFloatingInstances) {
    using namespace cinn::backends;
    SpineArchInfoDef arch{ .value = 0 };
    arch.fields.vector_info              = 32;
    arch.fields.core_ext_info.fields.rvv = 1;
    const SpeKernelTarget rvv(arch.value, kSpeKernelRvv);
    for (auto selector :
         { SelectSpeRmsNormNcNs, SelectSpeSimplifiedLayerNormNcNs, SelectSpeSkipSimplifiedLayerNormNcNs }) {
        for (const auto * input : { "float", "_spe_fp16_" }) {
            for (const auto * output : { "float", "_spe_fp16_" }) {
                const auto ns = selector(0, SpeKernelDTypeId(input), SpeKernelDTypeId(output));
                EXPECT_EQ(ns.scope, SpeKernelScope::kSpeKernel);
                EXPECT_EQ(ns.arch, SpeKernelArch::kScalar);
                EXPECT_EQ(selector(rvv, SpeKernelDTypeId(input), SpeKernelDTypeId(output)).arch, SpeKernelArch::kRvv);
            }
        }
    }
    for (auto selector : { SelectSpeInstanceNormNcNs, SelectSpeGroupNormNcNs }) {
        for (const auto * dtype : { "float", "_spe_fp16_" }) {
            EXPECT_EQ(selector(0, SpeKernelDTypeId(dtype)).scope, SpeKernelScope::kSpeKernelExt);
            EXPECT_EQ(selector(rvv, SpeKernelDTypeId(dtype)).arch, SpeKernelArch::kRvv);
        }
    }
}

// Compact affine is indexed by the logical channel/group, never by the
// spatial reduction position. The two physical layouts must normalize the
// same region even when their padding and input/output pitches differ.
template <typename T, bool group, bool input_precision = false, bool group_affine = false> void CheckSpatial() {
    // Group width 131 crosses K3 e32m4 VLMAX=128 and retains a tail.
    constexpr int64_t spatial = 67, channels = group ? 262 : 10, groups = group ? 2 : channels;
    constexpr int64_t group_channels = channels / groups;
    const int64_t     affine_count   = group_affine ? groups : channels;
    for (const bool channel_last : { false, true }) {
        for (const bool output_channel_last : { false, true }) {
            SCOPED_TRACE(channel_last ? "input NHWC" : "input NCHW");
            SCOPED_TRACE(output_channel_last ? "output NHWC" : "output NCHW");
            const int64_t  xs = channel_last ? channels + 3 : 1, xc = channel_last ? 1 : spatial + 5;
            const int64_t  ys = output_channel_last ? channels + 7 : 1, yc = output_channel_last ? 1 : spatial + 11;
            const int64_t  xspan = 2 + (spatial - 1) * xs + (channels - 1) * xc + 1;
            const int64_t  yspan = 3 + (spatial - 1) * ys + (channels - 1) * yc + 1;
            std::vector<T> x(xspan + 2, T(19)), y(yspan + 2, T(17));
            std::vector<T> gamma(affine_count), beta(affine_count);
            for (int64_t c = 0; c < channels; ++c) {
                for (int64_t sp = 0; sp < spatial; ++sp) {
                    const float v           = group ? (int((sp * 7 + c * 11) % 29) - 13) / 16.f :
                                                      (sizeof(T) == 4 ? 8192.f : 64.f) + (int(sp % 5) - 2) / 4.f;
                    x[2 + sp * xs + c * xc] = T(v);
                }
            }
            for (int64_t a = 0; a < affine_count; ++a) {
                gamma[a] = T(.81f + a / 32.f);
                beta[a]  = T(.13f - a / 64.f);
            }
            const auto original = x;
            const auto cast     = [](float v) {
                volatile float rounded = float(T(v));
                return rounded;
            };
            std::vector<float> expected(spatial * channels);
            for (int64_t g = 0; g < groups; ++g) {
                float sum = 0, square = 0;
                for (int64_t sp = 0; sp < spatial; ++sp) {
                    for (int64_t c = 0; c < group_channels; ++c) {
                        const float v = float(x[2 + sp * xs + (g * group_channels + c) * xc]);
                        sum += v;
                        if constexpr (group) {
                            square += input_precision ? cast(v * v) : v * v;
                        }
                    }
                }
                const int64_t count = spatial * group_channels;
                float         mean  = sum / count;
                if constexpr (input_precision) {
                    mean = cast(mean);
                }
                float normalizer;
                if constexpr (group) {
                    float variance = input_precision ? cast(square / count) : square / count;
                    variance -= input_precision ? cast(mean * mean) : mean * mean;
                    if constexpr (input_precision) {
                        variance = cast(variance);
                    }
                    float stabilized = variance + (input_precision ? cast(1e-5f) : 1e-5f);
                    if constexpr (input_precision) {
                        stabilized = cast(stabilized);
                    }
                    normalizer = std::sqrt(stabilized);
                    if constexpr (input_precision) {
                        normalizer = cast(normalizer);
                    }
                } else {
                    for (int64_t sp = 0; sp < spatial; ++sp) {
                        const float v = float(x[2 + sp * xs + g * xc]) - mean;
                        square += v * v;
                    }
                    normalizer = 1.f / std::sqrt(square / count + 1e-5f);
                }
                for (int64_t sp = 0; sp < spatial; ++sp) {
                    for (int64_t cc = 0; cc < group_channels; ++cc) {
                        const int64_t c = g * group_channels + cc, a = group_affine ? g : c;
                        float         v = float(x[2 + sp * xs + c * xc]) - mean;
                        if constexpr (input_precision) {
                            v = cast(v);
                        }
                        v = group ? v / normalizer : v * normalizer;
                        if constexpr (group) {
                            v = cast(v);
                        }
                        v *= float(gamma[a]);
                        if constexpr (group) {
                            v = cast(v);
                        }
                        expected[sp * channels + c] = cast(v + float(beta[a]));
                    }
                }
            }
            auto run = [&](auto kernel) {
                std::vector<float> scratch(ext::SpatialNormWorkspaceElements(channels));
                if constexpr (group) {
                    kernel(x.data(), 2 * sizeof(T), xs * sizeof(T), xc * sizeof(T), gamma.data(), beta.data(), y.data(),
                           3 * sizeof(T), ys * sizeof(T), yc * sizeof(T), spatial, channels, groups, 1e-5f,
                           scratch.data());
                } else {
                    kernel(x.data(), 2 * sizeof(T), xs * sizeof(T), xc * sizeof(T), gamma.data(), beta.data(), y.data(),
                           3 * sizeof(T), ys * sizeof(T), yc * sizeof(T), spatial, channels, 1e-5f, scratch.data());
                }
                std::vector<bool> active(y.size(), false);
                for (int64_t sp = 0; sp < spatial; ++sp) {
                    for (int64_t c = 0; c < channels; ++c) {
                        const auto i = 3 + sp * ys + c * yc;
                        active[i]    = true;
                        EXPECT_NEAR(float(y[i]), expected[sp * channels + c], sizeof(T) == 2 ? .002 : 3e-6);
                    }
                }
                for (size_t i = 0; i < y.size(); ++i) {
                    if (!active[i]) {
                        EXPECT_EQ(float(y[i]), 17);
                    }
                }
                EXPECT_EQ(x, original);
                if (channel_last == output_channel_last) {
                    // All statistics for a region must precede its in-place stores.
                    if constexpr (group) {
                        kernel(x.data(), 2 * sizeof(T), xs * sizeof(T), xc * sizeof(T), gamma.data(), beta.data(),
                               x.data(), 2 * sizeof(T), xs * sizeof(T), xc * sizeof(T), spatial, channels, groups,
                               1e-5f, scratch.data());
                    } else {
                        kernel(x.data(), 2 * sizeof(T), xs * sizeof(T), xc * sizeof(T), gamma.data(), beta.data(),
                               x.data(), 2 * sizeof(T), xs * sizeof(T), xc * sizeof(T), spatial, channels, 1e-5f,
                               scratch.data());
                    }
                    for (int64_t sp = 0; sp < spatial; ++sp) {
                        for (int64_t c = 0; c < channels; ++c) {
                            EXPECT_NEAR(float(x[2 + sp * xs + c * xc]), expected[sp * channels + c],
                                        sizeof(T) == 2 ? .002 : 3e-6);
                        }
                    }
                    x = original;
                }
            };
            if constexpr (group) {
                for (auto kernel : KERNELS(ext, spe_group_norm_spatial, T, input_precision, group_affine)) {
                    run(kernel);
                }
            } else {
                for (auto kernel : KERNELS(ext, spe_instance_norm_spatial, T)) {
                    run(kernel);
                }
            }
        }
    }
}

TEST(NormalizationSpatial, InstanceCompactAffinePreservesCenteredVarianceAcrossLayouts) {
    CheckSpatial<float, false>();
    CheckSpatial<_spe_fp16_, false>();
}

TEST(NormalizationSpatial, GroupCompactAffineRetainsVersionBoundaries) {
    CheckSpatial<float, true>();
    CheckSpatial<_spe_fp16_, true>();
    CheckSpatial<_spe_fp16_, true, true, true>();
}

TEST(NormalizationSpatial, ContiguousAndStridedInnerPitchesMatchScalarAcrossLargeSpatial) {
    auto verify = []<typename T>(bool group, bool channel_last, int64_t in_step, int64_t out_step) {
        const int64_t  spatial = 257, channels = 8, groups = group ? 4 : channels;
        const int64_t  xs    = channel_last ? channels * in_step + 3 : in_step;
        const int64_t  xc    = channel_last ? in_step : spatial * in_step + 5;
        const int64_t  ys    = channel_last ? channels * out_step + 7 : out_step;
        const int64_t  yc    = channel_last ? out_step : spatial * out_step + 11;
        const int64_t  xspan = (spatial - 1) * xs + (channels - 1) * xc + 1;
        const int64_t  yspan = (spatial - 1) * ys + (channels - 1) * yc + 1;
        std::vector<T> x(xspan, T(0)), y_ref(yspan, T(13)), y_test(yspan, T(13));
        std::vector<T> gamma(channels), beta(channels);
        for (int64_t c = 0; c < channels; ++c) {
            gamma[c] = T(0.75f + 0.05f * c);
            beta[c]  = T(-0.2f + 0.03f * c);
            for (int64_t sp = 0; sp < spatial; ++sp) {
                x[sp * xs + c * xc] = T(((sp * 13 + c * 7) % 31 - 15) * 0.125f);
            }
        }
        std::vector<float> scratch(ext::SpatialNormWorkspaceElements(channels));
        if (group) {
            ext::scalar::spe_group_norm_spatial<T, false, false>(
                x.data(), 0, xs * sizeof(T), xc * sizeof(T), gamma.data(), beta.data(), y_ref.data(), 0, ys * sizeof(T),
                yc * sizeof(T), spatial, channels, groups, 1e-5f, scratch.data());
            for (auto kernel : KERNELS(ext, spe_group_norm_spatial, T, false, false)) {
                std::fill(y_test.begin(), y_test.end(), T(13));
                kernel(x.data(), 0, xs * sizeof(T), xc * sizeof(T), gamma.data(), beta.data(), y_test.data(), 0,
                       ys * sizeof(T), yc * sizeof(T), spatial, channels, groups, 1e-5f, scratch.data());
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    EXPECT_NEAR(float(y_test[i]), float(y_ref[i]), sizeof(T) == 2 ? 2e-3f : 3e-6f);
                }
            }
        } else {
            ext::scalar::spe_instance_norm_spatial<T>(x.data(), 0, xs * sizeof(T), xc * sizeof(T), gamma.data(),
                                                      beta.data(), y_ref.data(), 0, ys * sizeof(T), yc * sizeof(T),
                                                      spatial, channels, 1e-5f, scratch.data());
            for (auto kernel : KERNELS(ext, spe_instance_norm_spatial, T)) {
                std::fill(y_test.begin(), y_test.end(), T(13));
                kernel(x.data(), 0, xs * sizeof(T), xc * sizeof(T), gamma.data(), beta.data(), y_test.data(), 0,
                       ys * sizeof(T), yc * sizeof(T), spatial, channels, 1e-5f, scratch.data());
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    EXPECT_NEAR(float(y_test[i]), float(y_ref[i]), sizeof(T) == 2 ? 2e-3f : 3e-6f);
                }
            }
        }
    };
    for (bool group : { false, true }) {
        for (bool channel_last : { false, true }) {
            for (int64_t in_step : { 1, 2 }) {
                for (int64_t out_step : { 1, 2 }) {
                    verify.template operator()<float>(group, channel_last, in_step, out_step);
                    verify.template operator()<_spe_fp16_>(group, channel_last, in_step, out_step);
                }
            }
        }
    }
}

TEST(NormalizationSpatial, WorkspaceSizeIsCheckedBeforeBytesOverflow) {
    EXPECT_EQ(ext::SpatialNormWorkspaceElements(0), 0);
    EXPECT_EQ(ext::SpatialNormWorkspaceElements(11), 22);
    EXPECT_THROW(ext::SpatialNormWorkspaceElements(INT64_MAX), std::overflow_error);
}

template <typename T> void CheckBatchNormSpatial() {
    const int64_t      spatial = 5, channels = 19;
    std::vector<float> alpha(channels), beta(channels);
    for (int64_t c = 0; c < channels; ++c) {
        alpha[c] = 0.75f + float(c % 5) * 0.25f;
        beta[c]  = float((c % 7) - 3) * 0.125f;
    }
    for (const bool in_nhwc : { true, false }) {
        for (const bool out_nhwc : { true, false }) {
            const int64_t      xc = in_nhwc ? 1 : spatial + 2, xs = in_nhwc ? channels + 3 : 1;
            const int64_t      yc = out_nhwc ? 1 : spatial + 4, ys = out_nhwc ? channels + 5 : 1;
            std::vector<T>     x(2 + (spatial - 1) * xs + (channels - 1) * xc + 1, T(11.f));
            std::vector<T>     y(3 + (spatial - 1) * ys + (channels - 1) * yc + 1, T(17.f));
            std::vector<float> expected(spatial * channels);
            for (int64_t sp = 0; sp < spatial; ++sp) {
                for (int64_t c = 0; c < channels; ++c) {
                    const T v                   = T(float(((sp * 17 + c * 11) % 37) - 18) / 8.f);
                    x[2 + sp * xs + c * xc]     = v;
                    expected[sp * channels + c] = float(T(alpha[c] * float(v) + beta[c]));
                }
            }
            const auto original = x;
            for (auto kernel : KERNELS(ext, spe_batch_norm_spatial, T)) {
                std::fill(y.begin(), y.end(), T(17.f));
                kernel(x.data(), 2 * sizeof(T), xs * sizeof(T), xc * sizeof(T), alpha.data(), beta.data(), y.data(),
                       3 * sizeof(T), ys * sizeof(T), yc * sizeof(T), spatial, channels);
                std::vector<bool> active(y.size(), false);
                for (int64_t sp = 0; sp < spatial; ++sp) {
                    for (int64_t c = 0; c < channels; ++c) {
                        const auto idx = 3 + sp * ys + c * yc;
                        active[idx]    = true;
                        EXPECT_NEAR(float(y[idx]), expected[sp * channels + c], sizeof(T) == 2 ? .002 : 1e-6);
                    }
                }
                for (size_t i = 0; i < y.size(); ++i) {
                    if (!active[i]) {
                        EXPECT_EQ(float(y[i]), 17.f);
                    }
                }
                EXPECT_EQ(x, original);
                if (in_nhwc == out_nhwc) {
                    kernel(x.data(), 2 * sizeof(T), xs * sizeof(T), xc * sizeof(T), alpha.data(), beta.data(), x.data(),
                           2 * sizeof(T), xs * sizeof(T), xc * sizeof(T), spatial, channels);
                    for (int64_t sp = 0; sp < spatial; ++sp) {
                        for (int64_t c = 0; c < channels; ++c) {
                            EXPECT_NEAR(float(x[2 + sp * xs + c * xc]), expected[sp * channels + c],
                                        sizeof(T) == 2 ? .002 : 1e-6);
                        }
                    }
                    x = original;
                }
                // Empty geometry must touch no buffers.
                kernel(nullptr, 0, sizeof(T), sizeof(T), nullptr, nullptr, nullptr, 0, sizeof(T), sizeof(T), 0,
                       channels);
                kernel(nullptr, 0, sizeof(T), sizeof(T), nullptr, nullptr, nullptr, 0, sizeof(T), sizeof(T), spatial,
                       0);
            }
        }
    }
}

TEST(NormalizationSpatial, BatchNormSpatialPreservesAffineAcrossLayoutsAndPitches) {
    CheckBatchNormSpatial<float>();
    CheckBatchNormSpatial<_spe_fp16_>();
}

#undef KERNELS
}  // namespace
