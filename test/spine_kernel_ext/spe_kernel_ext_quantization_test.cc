// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_cxx_helper.h"
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_def.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
#include "core/core.h"

#endif

using mlir::speir::spekernel_ext::Panel;

namespace {
namespace scalar = mlir::speir::spekernel_ext::scalar;
using mlir::speir::spekernel::spe_binary_op;
using mlir::speir::spekernel::spe_epilogue_params_t;
using mlir::speir::spekernel::spe_unary_op;

// An independent ties-to-even oracle, without the kernel's nearbyint helper.
int ReferenceQuantize(double normalized, int zp) {
    const double floor_value = std::floor(normalized);
    const double fraction    = normalized - floor_value;
    const double rounded     = floor_value + (fraction > 0.5 || (fraction == 0.5 && std::fmod(floor_value, 2.0) != 0));
    return static_cast<int>(std::clamp(rounded + zp, -128.0, 127.0));
}

TEST(SpeKernelExtQuantizationTest, ColScaleBroadcastsOnlyTheWeightScaleAndPreservesF32Order) {
    for (int64_t channels : { 1, 17, 129 }) {
        for (bool broadcast : { false, true }) {
            const int64_t      weight_count = broadcast ? 1 : channels;
            std::vector<float> weight(weight_count + 2, -77.0f), result(channels + 2, -99.0f);
            float              input_scale = 0.37f, output_scale = 0.13f;
            for (int64_t i = 0; i < weight_count; ++i) {
                weight[i + 1] = 0.01f * (i + 1);
            }
            const auto original = weight;
            scalar::spe_col_scale<float, float>(&input_scale, weight.data() + 1, &output_scale, result.data() + 1,
                                                channels, weight_count);
            for (int64_t i = 0; i < channels; ++i) {
                const float product = input_scale * weight[1 + (broadcast ? 0 : i)];
                EXPECT_EQ(result[i + 1], product / output_scale);
            }
            EXPECT_EQ(weight, original);
            EXPECT_EQ(result.front(), -99.0f);
            EXPECT_EQ(result.back(), -99.0f);
        }
    }
}

TEST(SpeKernelExtQuantizationTest, ColScaleNormalizesSignedBiasWithoutChangingDivision) {
    float              one = 1.0f, out_scale = 0.13f;
    std::vector<float> bias{ -31.75f, -0.5f, -0.0f, 0.0f, 0.5f, 17.125f };
    std::vector<float> result(bias.size());
    scalar::spe_col_scale<float, float>(&one, bias.data(), &out_scale, result.data(), bias.size(), bias.size());
    for (size_t i = 0; i < bias.size(); ++i) {
        EXPECT_EQ(result[i], bias[i] / out_scale);
        EXPECT_EQ(std::signbit(result[i]), std::signbit(bias[i]));
    }
}

TEST(SpeKernelExtQuantizationTest, ColScaleRejectsUnsupportedShapesAndDtypes) {
    float scalar_value = 1.0f, result = -99.0f;
    for (auto shape : {
             std::array<int64_t, 2>{ 0,  1 },
              { 17, 0 },
              { 17, 2 }
    }) {
        EXPECT_THROW((scalar::spe_col_scale<float, float>(&scalar_value, &scalar_value, &scalar_value, &result,
                                                          shape[0], shape[1])),
                     std::invalid_argument);
        EXPECT_EQ(result, -99.0f);
    }
    using namespace cinn::backends;
    const int f32 = SpeKernelDTypeId("float");
    EXPECT_EQ(SelectSpeColScaleNs(0, f32, f32).scope, SpeKernelScope::kSpeKernelExt);
    EXPECT_EQ(SelectSpeColScaleNs(0, f32, f32).arch, SpeKernelArch::kScalar);
    EXPECT_THROW(SelectSpeColScaleNs(0, SpeKernelDTypeId("int8_t"), f32), std::invalid_argument);
    EXPECT_THROW(SelectSpeColScaleNs(0, f32, SpeKernelDTypeId("_spe_fp16_")), std::invalid_argument);
}

TEST(SpeKernelPublicQuantizationTest, BoundaryMemrefsPreserveOffsetsAndEncodingTypes) {
    namespace public_scalar = mlir::speir::spekernel::scalar;
    std::vector<float>  input{ -99, -0.625f, -0.375f, -0.125f, 0.125f, 0.375f, 0.625f, -100, 100 };
    std::vector<int8_t> output(10, 77);
    float               scale = 0.25f;
    int8_t              zp    = 3;
    public_scalar::spe_quantize<float, int8_t>(input.data(), sizeof(float), { 32, 4 }, &scale, 0, { 4 }, &zp, 0, { 1 },
                                               output.data(), 1, { 8, 1 }, 1, 8);
    EXPECT_EQ(output.front(), 77);
    EXPECT_EQ(output.back(), 77);
    for (int i = 0; i < 8; ++i) {
        // Public Q rounds the encoded value, including its zero point.
        EXPECT_EQ(output[i + 1], ReferenceQuantize(input[i + 1] / 0.25 + zp, 0));
    }
    std::vector<float> dequantized(10, 99);
    public_scalar::spe_dequantize<int8_t, float>(output.data(), 1, { 8, 1 }, &scale, 0, { 4 }, &zp, 0, { 1 },
                                                 dequantized.data(), sizeof(float), { 32, 4 }, 1, 8);
    EXPECT_EQ(dequantized.front(), 99);
    EXPECT_EQ(dequantized.back(), 99);
    std::vector<_spe_fp16_> half(8);
    for (int i = 0; i < 8; ++i) {
        EXPECT_FLOAT_EQ(dequantized[i + 1], (output[i + 1] - zp) * scale);
        half[i] = static_cast<_spe_fp16_>(dequantized[i + 1]);
    }
    std::vector<int8_t> roundtrip(8);
    public_scalar::spe_quantize_with_scale_type<_spe_fp16_, float, int8_t>(
        half.data(), 0, { 16, 2 }, &scale, 0, { 4 }, &zp, 0, { 1 }, roundtrip.data(), 0, { 8, 1 }, 1, 8);
    EXPECT_TRUE(std::equal(roundtrip.begin(), roundtrip.end(), output.begin() + 1));
}

TEST(SpeKernelPublicQuantizationTest, HalfInputRetainsFloatScaleAtRoundingBoundary) {
    _spe_fp16_            input = static_cast<_spe_fp16_>(0.25f);
    float                 scale = 0.100001f;
    int8_t                zp    = 0;
    std::array<int8_t, 3> output{ 77, 77, 77 };
    // With f32 scale, .25 * reciprocal(scale) is about 2.499975 -> 2.
    // Narrowing scale to fp16 gives .099975586 and about 2.500610 -> 3.
    // Both cases are away from an exact half tie, so this witnesses scale
    // precision without imposing the removed extension's rounding policy.
    const float           narrowed_scale = static_cast<float>(static_cast<_spe_fp16_>(scale));
    ASSERT_EQ(ReferenceQuantize(0.25 / static_cast<double>(scale), 0), 2);
    ASSERT_EQ(ReferenceQuantize(0.25 / static_cast<double>(narrowed_scale), 0), 3);
    mlir::speir::spekernel::scalar::spe_quantize_with_scale_type<_spe_fp16_, float, int8_t>(
        &input, 0, { 2, 2 }, &scale, 0, { 4 }, &zp, 0, { 1 }, output.data(), 1, { 1, 1 }, 1, 1);
    EXPECT_EQ(output[1], 2);
    EXPECT_EQ(output.front(), 77);
    EXPECT_EQ(output.back(), 77);
}

TEST(SpeKernelPublicQuantizationTest, BoundarySelectorRequiresRegisteredEncodingTypes) {
    using namespace cinn::backends;
    const int                               i8  = static_cast<int>(SpeKernelDType::kInt8);
    const int                               i32 = static_cast<int>(SpeKernelDType::kInt32);
    const int                               f16 = static_cast<int>(SpeKernelDType::kFloat16);
    const int                               f32 = static_cast<int>(SpeKernelDType::kFloat32);
    const std::array<std::array<int, 2>, 4> supported{
        { { f32, i8 }, { f16, i8 }, { i8, f32 }, { i32, f32 } }
    };
    for (const auto & pair : supported) {
        const auto selected = SelectSpeQuantizeNs(0, pair[0], pair[1]);
        EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernel);
        EXPECT_EQ(selected.arch, SpeKernelArch::kScalar);
    }
    // f32-scale DQ to f16 must be decomposed into public DQ-f32 plus Cast;
    // selecting the public fp16-scale ABI would silently truncate encoding.
    const std::array<std::array<int, 2>, 4> unsupported{
        { { i8, f16 }, { i32, f16 }, { f32, i32 }, { f16, f32 } }
    };
    for (const auto & pair : unsupported) {
        EXPECT_THROW(SelectSpeQuantizeNs(0, pair[0], pair[1]), std::invalid_argument);
    }
}

template <spe_binary_op op, bool vector_scalar> void CheckPublicBinary(bool scalar_left = false) {
    // Dyadic encodings give exact integer output codes: this checks the public
    // ABI and indexing independently of backend-specific rounding shortcuts.
    constexpr int64_t   count = 37;
    std::vector<int8_t> lhs(count + 2, 77), rhs(count + 2, 77), out(count + 2, 77);
    for (int64_t i = 0; i < count; ++i) {
        lhs[i + 1] = static_cast<int8_t>(i % 17 - 8);
        rhs[i + 1] = static_cast<int8_t>(i % 9 - 4);
    }
    const int64_t lhs_size = vector_scalar && scalar_left ? 1 : count;
    const int64_t rhs_size = vector_scalar && !scalar_left ? 1 : count;
    mlir::speir::spekernel::scalar::spe_binary_quantize<int8_t, int8_t, int8_t, op, vector_scalar>(
        lhs.data(), 1, 1, rhs.data(), 1, 1, out.data(), 1, 1, lhs_size, rhs_size, count, 0.5f, -2, 0.25f, 1, 0.125f, 3);
    EXPECT_EQ(out.front(), 77);
    EXPECT_EQ(out.back(), 77);
    for (int64_t i = 0; i < count; ++i) {
        const int l          = lhs[1 + (lhs_size == 1 ? 0 : i)] + 2;
        const int r          = rhs[1 + (rhs_size == 1 ? 0 : i)] - 1;
        const int normalized = op == spe_binary_op::ADD ? 4 * l + 2 * r : l * r;
        EXPECT_EQ(out[i + 1], std::clamp(normalized + 3, -128, 127));
    }
}

TEST(SpeKernelPublicQuantizedBinaryTest, ContiguousVectorsAndEitherScalarUsePublicAbi) {
    CheckPublicBinary<spe_binary_op::ADD, false>();
    CheckPublicBinary<spe_binary_op::ADD, true>();
    CheckPublicBinary<spe_binary_op::ADD, true>(true);
    CheckPublicBinary<spe_binary_op::MUL, false>();
    CheckPublicBinary<spe_binary_op::MUL, true>();
    CheckPublicBinary<spe_binary_op::MUL, true>(true);
    // Isolate the SE gate's positive/negative half ties at the public Mul
    // boundary. An odd output zp must participate before scalar RNE rounding;
    // a downstream HP convolution can change any fixed whole-model probe.
    std::array<int8_t, 2> lhs{ 7, 2 }, rhs{ 4, 7 }, output{};
    mlir::speir::spekernel::scalar::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, false>(
        lhs.data(), 0, 1, rhs.data(), 0, 1, output.data(), 0, 1, 2, 2, 2, 0.125f, 3, 0.125f, 3, 0.125f, 3);
    EXPECT_EQ(output[0], 4);  // RNE(3 + .5)
    EXPECT_EQ(output[1], 2);  // RNE(3 - .5)
}

TEST(SpeKernelPublicQuantizedBinaryTest, PoolRequantizationAllowsExactVectorInPlace) {
    std::vector<int8_t> values{ 77, -20, -4, 0, 5, 21, 77 };
    const auto          original = values;
    int8_t              zero     = -3;
    mlir::speir::spekernel::scalar::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, true>(
        values.data(), 1, 1, &zero, 0, 1, values.data(), 1, 1, 5, 1, 5, 0.5f, -3, 0.5f, -3, 0.25f, 1);
    for (size_t i = 1; i + 1 < values.size(); ++i) {
        EXPECT_EQ(values[i], (original[i] + 3) * 2 + 1);
    }
    EXPECT_EQ(values.front(), 77);
    EXPECT_EQ(values.back(), 77);
    EXPECT_EQ(zero, -3);
}

template <spe_unary_op op> void CheckUnary() {
    int8_t                                   input[] = { -20, -4, 0, 5, 21 };
    int8_t                                   output[5]{};
    mlir::speir::spekernel::spe_unary_config config{};
    config.parameters.HardSigmoid.alpha = op == spe_unary_op::Swish ? 1.0f : 1.0f / 6.0f;
    config.parameters.HardSigmoid.beta  = 0.5f;
    mlir::speir::spekernel::scalar::spe_unary_quantize<int8_t, int8_t, op>(input, 0, 1, output, 0, 1, 5, &config, 0.25f,
                                                                           -2, 0.125f, 3);
    for (int i = 0; i < 5; ++i) {
        const double x = (input[i] + 2) * 0.25;
        double       y;
        if constexpr (op == spe_unary_op::Swish) {
            y = x / (1.0 + std::exp(-x));
        }
        if constexpr (op == spe_unary_op::HardSwish) {
            y = x * std::clamp(x / 6.0 + 0.5, 0.0, 1.0);
        }
        EXPECT_EQ(output[i], ReferenceQuantize(y / 0.125, 3));
    }
}

TEST(SpeKernelPublicQuantizationTest, SwishIgnoresInternalQuantizationAndPreservesBoundaries) {
    CheckUnary<spe_unary_op::Swish>();
    CheckUnary<spe_unary_op::HardSwish>();
}

TEST(SpeKernelPublicQuantizationTest, SwishUsesExplicitNondefaultBeta) {
    int8_t                                   input[] = { -7, 1, 5, 13 };
    int8_t                                   output[4]{};
    mlir::speir::spekernel::spe_unary_config config{};
    config.parameters.HardSigmoid.alpha = 2.0f;
    mlir::speir::spekernel::scalar::spe_unary_quantize<int8_t, int8_t, spe_unary_op::Swish>(
        input, 0, 1, output, 0, 1, 4, &config, 0.25f, 1, 0.03125f, 3);
    for (int i = 0; i < 4; ++i) {
        const double x = (input[i] - 1) * 0.25;
        EXPECT_EQ(output[i], ReferenceQuantize(x / (1.0 + std::exp(-2 * x)) / 0.03125, 3));
    }
}

// Exercise every signed input code and non-default Swish slopes. A one-code
// RVV approximation budget still catches wrong configuration or missing zp.
template <spe_unary_op op> void CheckPublicUnaryCodes() {
    for (float alpha : { 1.0f, 2.0f }) {
        SCOPED_TRACE(::testing::Message() << static_cast<int>(op) << "/" << alpha);
        std::vector<int8_t> input(259, 77), reference(259, 77);
        for (int i = 0; i < 256; ++i) {
            input[i + 1] = static_cast<int8_t>(i - 128);
        }
        mlir::speir::spekernel::spe_unary_config config{};
        config.parameters.HardSigmoid.alpha = op == spe_unary_op::HardSwish ? 1.0f / 6.0f : alpha;
        config.parameters.HardSigmoid.beta  = 0.5f;
        mlir::speir::spekernel::scalar::spe_unary_quantize<int8_t, int8_t, op>(input.data(), 1, 1, reference.data(), 1,
                                                                               1, 256, &config, 0.125f, -3, 0.0625f, 3);
        for (int i = 0; i < 256; ++i) {
            const double x = (input[i + 1] + 3) * 0.125;
            double       y = 1.0 / (1.0 + std::exp(-x));
            if constexpr (op == spe_unary_op::Swish) {
                y = x / (1.0 + std::exp(-alpha * x));
            }
            if constexpr (op == spe_unary_op::HardSwish) {
                y = x * std::clamp(x * config.parameters.HardSigmoid.alpha + 0.5, 0.0, 1.0);
            }
            // The public API applies nearbyintf, so conversion to f32 precedes rounding.
            EXPECT_EQ(reference[i + 1], ReferenceQuantize(static_cast<float>(y / 0.0625 + 3), 0));
        }
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        auto          actual = input;
        spert::Stream stream{ 1 };
        ASSERT_TRUE(stream.valid());
        auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) {
            mlir::speir::spekernel::rvv::spe_unary_quantize<int8_t, int8_t, op>(
                actual.data(), 1, 1, actual.data(), 1, 1, 256, &config, 0.125f, -3, 0.0625f, 3);
        });
        ASSERT_TRUE(future.valid());
        ASSERT_EQ(future.sync(), spert::Status::Ok);
        for (int i = 0; i < 256; ++i) {
            EXPECT_LE(std::abs(int(actual[i + 1]) - int(reference[i + 1])), 1) << i;
        }
        EXPECT_EQ(actual.front(), 77);
        EXPECT_EQ(actual[257], 77);
        EXPECT_EQ(actual.back(), 77);
#endif
        EXPECT_EQ(reference.front(), 77);
        EXPECT_EQ(reference[257], 77);
        EXPECT_EQ(reference.back(), 77);
    }
}

TEST(SpeKernelPublicQuantizationTest, UnarySignedCodesAndInPlaceRvvRespectEncodingAndConfig) {
    CheckPublicUnaryCodes<spe_unary_op::Sigmoid>();
    CheckPublicUnaryCodes<spe_unary_op::Swish>();
    CheckPublicUnaryCodes<spe_unary_op::HardSwish>();
}

TEST(SpeKernelExtQuantizationTest, AveragePoolPaddingIsRealZeroWithNonzeroInputZp) {
    int8_t         row[]  = { 1, 3, 3, 7 };
    const int8_t * rows[] = { nullptr, row };
    for (int include : { 0, 1 }) {
        int8_t output[2]{};
        scalar::spe_pool2d_avg_quantize_nc<int8_t, 32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>(
            rows, output, 2, 0, 2, 2, 2, 1, 1, 2, 2, include, 0.5f, 1, 0.25f, 3);
        const int divisor = include ? 4 : 2;
        EXPECT_EQ(output[0], ReferenceQuantize(4.0 / divisor, 3));
        EXPECT_EQ(output[1], ReferenceQuantize(16.0 / divisor, 3));
    }
}

TEST(SpeKernelExtQuantizationTest, MaxPoolInt8SkipsPaddingWithoutRequantization) {
    int8_t         row[]  = { -9, -3, -7, -5 };
    const int8_t * rows[] = { nullptr, row, nullptr };
    int8_t         output[2]{};
    scalar::spe_pool2d_max_nc<int8_t, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>(rows, output, 3, 0, 2, 2, 2, 1, 1, 2,
                                                                                2);
    EXPECT_EQ(output[0], -7);
    EXPECT_EQ(output[1], -3);
}

template <size_t nb> void CheckMaxPoolInt8MinimumSeed() {
    // Every valid sample is strongly negative; padding must never introduce
    // encoded zero. Empty windows retain the minimum representable value.
    int8_t         row[]        = { -128, -127, -126, -128 };
    const int8_t * valid_rows[] = { nullptr, row, nullptr };
    const int8_t * empty_rows[] = { nullptr, nullptr, nullptr };
    for (const auto rows : { valid_rows, empty_rows }) {
        int8_t output[] = { 77, 77, 77, 77 };
        scalar::spe_pool2d_max_nc<int8_t, nb, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>(rows, output + 1, 3, 0, 2, 2, 2, 1,
                                                                                    1, 2, 2);
        EXPECT_EQ(output[1], rows == valid_rows ? -126 : -128);
        EXPECT_EQ(output[2], rows == valid_rows ? -127 : -128);
        EXPECT_EQ(output[0], 77);
        EXPECT_EQ(output[3], 77);
    }
    int8_t output[] = { 77, 77 };
    scalar::spe_pool2d_max_nc<int8_t, nb, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>(valid_rows, output, 3, 0, 0, 2, 2, 1, 1,
                                                                                2, 2);
    EXPECT_EQ(output[0], -128);
    EXPECT_EQ(output[1], -128);
}

TEST(SpeKernelExtQuantizationTest, MaxPoolInt8StrongNegativeAndEmptyWindowsUseIntegerMinimum) {
    CheckMaxPoolInt8MinimumSeed<32>();
    CheckMaxPoolInt8MinimumSeed<128>();
}

TEST(SpeKernelExtQuantizationTest, ReduceAverageSupportsByteOffsetsAndRealOutput) {
    using mlir::speir::spekernel::spe_reduce_op;
    int8_t input[] = { 99, 1, 3, 99, 5, 7, 99, 9, 11 };
    float  real[5] = { 99, 99, 99, 99, 99 };
    scalar::spe_reduce_quantize_nc<int8_t, float, spe_reduce_op::ReduceMean>(input, 1, { 3, 1 }, real, 4, { 8, 4 }, 2,
                                                                             3, 0.25f, 1, 2.0f, 3);
    EXPECT_FLOAT_EQ(real[1], 1);
    EXPECT_FLOAT_EQ(real[3], 1.5f);
    EXPECT_FLOAT_EQ(real[2], 99);
    int8_t output[2]{};
    scalar::spe_reduce_quantize_nc<int8_t, int8_t, spe_reduce_op::ReduceMean>(input, 1, { 3, 1 }, output, 0, { 1, 1 },
                                                                              2, 3, 0.25f, 1, 2.0f, 3);
    EXPECT_EQ(output[0], 3);
    EXPECT_EQ(output[1], 4);
}

TEST(SpeKernelExtQuantizationTest, ColsumReducesOnlyPackedReductionAxesAndKeepsBlockStrides) {
    const std::array<int64_t, 5> shape{ 2, 2, 3, 4, 2 };
    constexpr int                block_elements = 2 * 3 * 4 * 2;
    std::vector<int8_t>          weights(2 * (block_elements + 7), 99);
    std::vector<int32_t>         expected(8, 0);
    for (int nc = 0; nc < 2; ++nc) {
        for (int k0 = 0; k0 < 2; ++k0) {
            for (int k1 = 0; k1 < 3; ++k1) {
                for (int c = 0; c < 4; ++c) {
                    for (int k2 = 0; k2 < 2; ++k2) {
                        const int value = c == 3 ? 0 : nc + k0 - 2 * k1 + c + k2;
                        weights[nc * (block_elements + 7) + ((k0 * 3 + k1) * 4 + c) * 2 + k2] = value;
                        expected[nc * 4 + c] += 128 * value;
                    }
                }
            }
        }
    }
    std::vector<int32_t> output(12, 999);
    scalar::spe_colsum<int8_t>(weights.data(), output.data(), shape, block_elements + 7, 6, 4, int8_t{ -128 });
    for (int nc = 0; nc < 2; ++nc) {
        for (int c = 0; c < 4; ++c) {
            EXPECT_EQ(output[nc * 6 + c], expected[nc * 4 + c]);
        }
        EXPECT_EQ(output[nc * 6 + 4], 999);
        EXPECT_EQ(output[nc * 6 + 5], 999);
    }
}

TEST(SpeKernelExtQuantizationTest, DepthwiseCorrectionCancelsNonzeroPadding) {
    constexpr int       channels = 3;
    int8_t              row[]    = { 1, 2, 3, 4, 5, 6 };
    const int8_t *      rows[]   = { nullptr, row, nullptr };
    std::vector<int8_t> weights(9 * 32, 0);
    int32_t             correction[channels]{};
    for (int tap = 0; tap < 9; ++tap) {
        for (int c = 0; c < channels; ++c) {
            weights[tap * 32 + c] = tap - 4 + c;
            correction[c] += 2 * weights[tap * 32 + c];
        }
    }
    float                        scale[] = { 0.125f, 0.25f, 0.5f };
    float                        bias[]  = { 0.5f, -1, 2 };
    int8_t                       pad[]   = { -2, -2, -2 };
    int8_t                       output[channels]{};
    spe_epilogue_params_t<float> epi{};
    epi.parameters.MMT4D.cols_sum               = correction;
    epi.parameters.ReQuantAndDeQuant.scale      = scale;
    epi.parameters.ReQuantAndDeQuant.zero_point = 3;
    epi.parameters.AddBias.bias                 = bias;
    epi.parameters.MinMaxClip.min_value         = -128;
    epi.parameters.MinMaxClip.max_value         = 127;
    scalar::spe_conv2d_dw_nc<int8_t, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
        rows, weights.data(), output, 3, 0, 2, channels, channels, 1, 1, channels, channels, &epi, pad);
    for (int c = 0; c < channels; ++c) {
        const int real_dot = (row[c] + 2) * weights[3 * 32 + c] + (row[channels + c] + 2) * weights[4 * 32 + c];
        EXPECT_EQ(output[c], ReferenceQuantize(real_dot * scale[c] + bias[c], 3));
    }
}

TEST(SpeKernelExtQuantizationTest, MatrixVectorPackedTailUsesF32BiasAndSeparateOutputZp) {
    constexpr int        k = 19, m = 35, nb = 32, kb = 16, kc = 2;
    std::vector<int8_t>  vec(k), raw(m * k), packed(2 * kc * nb * kb, 0), output(m);
    std::vector<float>   scale(m, 0.125f), bias(m, 0.5f);
    std::vector<int32_t> correction(m, 0);
    for (int i = 0; i < k; ++i) {
        vec[i] = i % 7 - 3;
    }
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < k; ++i) {
            const int8_t value                                             = (i + j) % 5 - 2;
            raw[j * k + i]                                                 = value;
            packed[(((j / nb) * kc + i / kb) * nb + j % nb) * kb + i % kb] = value;
            correction[j] += 2 * value;
        }
    }
    spe_epilogue_params_t<float> epi{};
    epi.parameters.MMT4D.cols_sum               = correction.data();
    epi.parameters.ReQuantAndDeQuant.scale      = scale.data();
    epi.parameters.ReQuantAndDeQuant.zero_point = 3;
    epi.parameters.MinMaxClip.min_value         = -128;
    epi.parameters.MinMaxClip.max_value         = 127;
    scalar::spe_mv_v2<Panel<const int8_t, 1, 1>, Panel<const int8_t, 32, 16>, int8_t,
                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(Panel<const int8_t, 1, 1>(vec.data()),
                                                                 Panel<const int8_t, 32, 16>(packed.data()),
                                                                 bias.data(), output.data(), k, m, &epi);
    for (int j = 0; j < m; ++j) {
        int sum = 0;
        for (int i = 0; i < k; ++i) {
            sum += (vec[i] + 2) * raw[j * k + i];
        }
        EXPECT_EQ(output[j], ReferenceQuantize(sum * scale[j] + bias[j], 3));
    }
}

template <int stride> void CheckDirectConv() {
    constexpr int       ih = 5, iw = 45, ic = 3, oc = 5, mb = 16, nb = 32, kb = 16, kh = 3, kw = 3, m = 19;
    constexpr int       mc = ((m - 1) * stride + kw + mb - 1) / mb;
    std::vector<int8_t> input(ih * iw * ic), weights(oc * ic * kh * kw), packed(9 * nb * kb), feature(3 * mc * mb * kb),
        output(m * (oc + 2) + 2, 77);
    for (int i = 0; i < static_cast<int>(input.size()); ++i) {
        input[i] = i % 11 - 5;
    }
    for (int i = 0; i < static_cast<int>(weights.size()); ++i) {
        weights[i] = i % 5 - 2;
    }
    int8_t feature_zp = -2, weight_zp = 0;
    scalar::spe_direct_conv2d_pack_weight<Panel<int8_t, nb, kb>>(weights.data(), Panel<int8_t, nb, kb>(packed.data()),
                                                                 oc, ic, kh, kw, 1, 0, 1, &weight_zp);
    scalar::spe_direct_conv2d_pack<Panel<int8_t, mb, kb>>(input.data(), Panel<int8_t, mb, kb>(feature.data()),
                                                          { ih, iw }, { iw * ic, ic }, { 0, 0 }, { kh, mc, 1 }, 1, 1,
                                                          ic, &feature_zp);
    std::vector<int32_t> correction(nb);
    scalar::spe_colsum<int8_t>(packed.data(), correction.data(), { 1, 1, 9, nb, kb }, 9 * nb * kb, nb, nb, feature_zp);
    std::vector<float>           scales(nb, 0.125f), bias(nb, 0.5f);
    spe_epilogue_params_t<float> epi{};
    epi.parameters.MMT4D.cols_sum                   = correction.data();
    epi.parameters.MMT4D.cols_sum_stride_0          = nb * 4;
    epi.parameters.ReQuantAndDeQuant.scale          = scales.data();
    epi.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * 4;
    epi.parameters.ReQuantAndDeQuant.zero_point     = 3;
    epi.parameters.AddBias.bias                     = bias.data();
    epi.parameters.AddBias.bias_stride_0            = nb * 4;
    epi.parameters.MinMaxClip.min_value             = -128;
    epi.parameters.MinMaxClip.max_value             = 127;
    mlir::speir::spekernel::scalar::spe_direct_conv2d_quantize_v2<
        Panel<const int8_t, mb, kb>, Panel<const int8_t, nb, kb>, Panel<int8_t, 1, 1>, 1, 3, 3, stride, stride, 1, 1,
        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
        Panel<const int8_t, mb, kb>(feature.data()), { 3 * mc * mb * kb, mc * mb * kb, mb * kb, mb * kb },
        Panel<const int8_t, nb, kb>(packed.data()), { 9 * nb * kb, 9 * nb * kb, 3 * nb * kb, nb * kb },
        Panel<int8_t, 1, 1>(output.data() + 1), { m * (oc + 2), m * (oc + 2), oc + 2 }, 1, 1, m, oc, ic, 0, 0, &epi);
    for (int x = 0; x < m; ++x) {
        for (int c = 0; c < oc; ++c) {
            int sum = 0;
            for (int y = 0; y < kh; ++y) {
                for (int kx = 0; kx < kw; ++kx) {
                    for (int ci = 0; ci < ic; ++ci) {
                        const int iy = y - 1, ix = x * stride + kx - 1;
                        if (iy >= 0 && iy < ih && ix >= 0 && ix < iw) {
                            sum += (input[(iy * iw + ix) * ic + ci] - feature_zp) *
                                   weights[((c * ic + ci) * kh + y) * kw + kx];
                        }
                    }
                }
            }
            EXPECT_EQ(output[1 + x * (oc + 2) + c], ReferenceQuantize(sum * 0.125 + 0.5, 3));
        }
    }
    EXPECT_EQ(output.front(), 77);
    EXPECT_EQ(output.back(), 77);
}

TEST(SpeKernelExtQuantizationTest, DirectConvInt8PackColsumAndPublicComputeK16) {
    CheckDirectConv<1>();
    CheckDirectConv<2>();
}

// The fused int8 boundary is a third quantization artifact: it shares the
// spekernel scope with the public Q/DQ pair but moves integer bytes only, so
// only int8 storage has a retained instantiation.
TEST(SpeKernelExtQuantizationTest, RequantizationSelectorAcceptsInt8StorageOnly) {
    using namespace cinn::backends;
    const int i8 = static_cast<int>(SpeKernelDType::kInt8), u8 = static_cast<int>(SpeKernelDType::kUInt8);
    const int f16 = static_cast<int>(SpeKernelDType::kFloat16), f32 = static_cast<int>(SpeKernelDType::kFloat32);
    for (const int dtype : { i8, u8 }) {
        const auto selected = SelectSpeMemcpy2dQuantizeNs(0, dtype);
        EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernel);
        EXPECT_EQ(selected.arch, SpeKernelArch::kScalar);
    }
    for (const int dtype : { f16, f32 }) {
        EXPECT_THROW(SelectSpeMemcpy2dQuantizeNs(0, dtype), std::invalid_argument);
    }
}

TEST(SpeKernelExtQuantizationTest, ArtifactSelectionKeepsQdqOnVerifiedNamespaces) {
    using namespace cinn::backends;
    const int i8 = static_cast<int>(SpeKernelDType::kInt8), f32 = static_cast<int>(SpeKernelDType::kFloat32);
    EXPECT_EQ(SelectSpeQuantizeNs(0, f32, i8).scope, SpeKernelScope::kSpeKernel);
    for (const auto op : { spe_binary_op::ADD, spe_binary_op::MUL }) {
        for (const bool scalar_input : { false, true }) {
            const auto selected = SelectSpeBinaryQuantizeNs(0, i8, i8, i8, static_cast<int>(op), scalar_input);
            EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernel);
            EXPECT_EQ(selected.arch, SpeKernelArch::kScalar);
        }
    }
    for (const auto op : { spe_binary_op::SUB, spe_binary_op::DIV }) {
        EXPECT_THROW(SelectSpeBinaryQuantizeNs(0, i8, i8, i8, static_cast<int>(op), false), std::invalid_argument);
    }
    EXPECT_EQ(SelectSpeColsumNs(0, i8).scope, SpeKernelScope::kSpeKernelExt);
    EXPECT_EQ(SelectSpeMmt4dQuantizeNs(0, i8, i8, i8, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT).scope,
              SpeKernelScope::kSpeKernel);
    EXPECT_THROW(SelectSpeMmt4dQuantizeNs(0, i8, i8, i8, 16, 32, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                 std::invalid_argument);
}

TEST(SpeKernelExtQuantizationTest, NarrowExpandedArtifactsMatchLegacyBlocks) {
    using namespace cinn::backends;
    const int i8  = static_cast<int>(SpeKernelDType::kInt8);
    const int f16 = static_cast<int>(SpeKernelDType::kFloat16), f32 = static_cast<int>(SpeKernelDType::kFloat32);
    for (const auto kernel : {
             std::array<int, 2>{ 3, 4 },
              { 6, 6 },
              { 7, 8 }
    }) {
        EXPECT_EQ(SelectSpeIm2colPack2dNs(0, 1, 8, 8, kernel[0], kernel[1], 2, 2, 1, 1).arch, SpeKernelArch::kScalar);
    }
    EXPECT_THROW(SelectSpeIm2colPack2dNs(0, 1, 8, 8, 6, 8, 2, 2, 1, 1), std::invalid_argument);
    EXPECT_EQ(SelectSpeConv2dExpandMmt4dPackWeightNs(0, i8, 16, 8, false).scope, SpeKernelScope::kSpeKernelExt);
    EXPECT_THROW(SelectSpeConv2dExpandMmt4dPackWeightNs(0, i8, 16, 16, false), std::invalid_argument);
    EXPECT_EQ(SelectSpeMmt4dQuantizeNs(0, i8, i8, i8, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT).arch,
              SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeMmt4dQuantizeNs(0, i8, i8, f32, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT).arch,
              SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeMmt4dQuantizeNs(0, i8, i8, f16, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT).arch,
              SpeKernelArch::kScalar);
    SpineArchInfoDef narrow{};
    narrow.fields.vector_info              = 32;
    narrow.fields.core_ext_info.fields.ime = 1;
    EXPECT_EQ(SelectSpeMmt4dQuantizeNs({ narrow.value, kSpeKernelIme1 }, i8, i8, f16, 8, 16, 8,
                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
                  .arch,
              SpeKernelArch::kIme1);
}

TEST(QuantizedKernelTest, DirectFeaturePackSelectsOnlyMatchingPackAndSlideArtifacts) {
    using namespace cinn::backends;
    const int        i8 = SpeKernelDTypeId("int8_t"), f16 = SpeKernelDTypeId("_spe_fp16_");
    SpineArchInfoDef target{};
    target.fields.core_ext_info.fields.rvv = 1;
    target.fields.vector_info              = 32;
    for (int block : { 8, 16 }) {
        const auto selected = SelectSpeConv2dDirectPackNs({ target.value, kSpeKernelRvv }, i8, block, block);
        EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernelExt);
        EXPECT_EQ(selected.arch, SpeKernelArch::kRvv);
        EXPECT_EQ(SelectSpeConv2dDirectPackNs({ target.value, 0 }, i8, block, block).arch, SpeKernelArch::kScalar);
    }
    EXPECT_EQ(SelectSpeConv2dDirectPackNs({ target.value, kSpeKernelRvv }, f16, 16, 8).arch, SpeKernelArch::kScalar);
    target.fields.vector_info              = 128;
    target.fields.core_ext_info.fields.ime = 2;
    for (int block : { 8, 16 }) {
        EXPECT_EQ(SelectSpeConv2dDirectPackNs({ target.value, kSpeKernelRvv }, i8, block, block).arch,
                  SpeKernelArch::kScalar);
    }
    const SpeKernelTarget wide{ target.value, kSpeKernelRvv | kSpeKernelIme2 };
    EXPECT_EQ(SelectSpeConv2dDirectPackNs(wide, i8, 8, 8).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeConv2dDirectPackNs(wide, i8, 16, 16).arch, SpeKernelArch::kIme2);
    EXPECT_EQ(SelectSpeConv2dDirectPackNs(wide, f16, 16, 8).arch, SpeKernelArch::kIme2);
}

TEST(QuantizedKernelTest, K1DirectFeaturePackingFillsFullPhysicalTailPanels) {
    constexpr int       mb = 8, kb = 8, channels = 13, kc = 2, mc = 3;
    std::vector<int8_t> input(channels);
    int8_t              pad = 3;
    for (int i = 0; i < channels; ++i) {
        input[i] = int8_t(i - 6);
    }
    std::vector<int8_t> output(mc * kc * mb * kb + 2, 77);
    scalar::spe_direct_conv2d_pack<Panel<int8_t, mb, kb>>(input.data(), Panel<int8_t, mb, kb>(output.data() + 1),
                                                          { 1, 1 }, { channels, channels }, { 0, 0 }, { 1, mc, kc }, 0,
                                                          1, channels, &pad);
    for (int x = 0; x < mc * mb; ++x) {
        for (int c = 0; c < kc * kb; ++c) {
            const auto offset = (((x / mb) * kc + c / kb) * mb + x % mb) * kb + c % kb;
            EXPECT_EQ(output[1 + offset], x == 1 && c < channels ? input[c] : int8_t(3));
        }
    }
    EXPECT_EQ(output.front(), 77);
    EXPECT_EQ(output.back(), 77);
}

TEST(QuantizedKernelTest, DirectFeaturePackFillsWindowsWithoutReadableInput) {
    constexpr int64_t mb = 8, kb = 8, kh = 2, mc = 2, kc = 1;

    struct Window {
        int64_t ih, iw, ic, start_h, start_w;
    };

    constexpr Window windows[] = {
        { 2, 3, 4, -kh, 0        },
        { 2, 3, 4, 2,   0        },
        { 2, 3, 4, 0,   -mc * mb },
        { 2, 3, 4, 0,   3        },
        { 0, 3, 4, 0,   0        },
        { 2, 0, 4, 0,   0        },
        { 2, 3, 0, 0,   0        }
    };
    int8_t              pad = -7;
    std::vector<int8_t> expected(kh * mc * kc * mb * kb + 2, pad);
    expected.front() = expected.back() = 99;
    for (const auto & w : windows) {
        SCOPED_TRACE(::testing::Message()
                     << "input=" << w.ih << "," << w.iw << "," << w.ic << " start=" << w.start_h << "," << w.start_w);
        std::vector<int8_t> actual(expected.size(), 99);
        scalar::spe_direct_conv2d_pack<Panel<int8_t, mb, kb>>(nullptr, Panel<int8_t, mb, kb>(actual.data() + 1),
                                                              { w.ih, w.iw }, { 31, 9 }, { w.start_h, w.start_w },
                                                              { kh, mc, kc }, 0, 0, w.ic, &pad);
        ASSERT_EQ(actual, expected);
    }
}

TEST(QuantizedKernelTest, DirectFeaturePackAllowsNullBuffersForEmptyOutput) {
    for (size_t axis = 0; axis < 3; ++axis) {
        std::array<int64_t, 3> size{ 2, 2, 1 };
        size[axis] = 0;
        scalar::spe_direct_conv2d_pack<Panel<int8_t, 8, 8>>(nullptr, Panel<int8_t, 8, 8>(nullptr), { 2, 3 }, { 31, 9 },
                                                            { 0, 0 }, size, 0, 0, 4, nullptr);
    }
}

TEST(QuantizedKernelTest, InplaceMatrixReadsOnlyLogicalResidualAndKeepsRealClipSeparate_Full) {
    namespace sk = mlir::speir::spekernel;
    cinn::backends::InitSpeKernelContext();
    uint64_t arch = 0;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    const auto       backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef info{};
    SpineCoreInfo::GetSpineCoreArchInfo(info, SpineCoreArchID(backend.core_arch_id));
    arch = info.value;
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
#endif
    const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));

    struct Mapping {
        void * base;
        size_t bytes;

        ~Mapping() {
            if (base != MAP_FAILED) {
                munmap(base, bytes);
            }
        }
    } mapping{ mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), 2 * page };

    ASSERT_NE(mapping.base, MAP_FAILED);
    ASSERT_EQ(mprotect(static_cast<char *>(mapping.base) + page, page, PROT_NONE), 0);
    const std::array<int8_t, 7> residual_codes{ -128, -1, 0, 7, 8, 63, 127 };
    const int                   i8 = cinn::backends::SpeKernelDTypeId("int8_t");

    struct Block {
        int  mb, nb, kb;
        bool hp;
    };

    for (const Block block : {
             Block{ 8,  16, 8,  false },
             Block{ 8,  16, 8,  true  },
             Block{ 16, 32, 16, false },
             Block{ 32, 32, 16, true  }
    }) {
        const int  mb = block.mb, nb = block.nb, kb = block.kb;
        const bool hp = block.hp;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if ((mb == 8) != (backend.vlen == 32)) {
            continue;
        }
#endif
        const size_t flags =
            hp ? EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
        const auto artifact = cinn::backends::SelectSpeMmt4dAddQuantizeNs(arch, i8, i8, i8, mb, nb, kb, flags);
        EXPECT_EQ(artifact.scope, cinn::backends::SpeKernelScope::kSpeKernel);
        using namespace mlir::speir;
        const auto kernel =
            mb == 8  ? sk::get_spe_mmt4d_add_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                                  ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                                  PackedPtr<int8_t, Tile2D<1, 1>>>(arch, flags) :
            mb == 16 ? sk::get_spe_mmt4d_add_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                                  ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                                  PackedPtr<int8_t, Tile2D<1, 1>>>(arch, flags) :
                       sk::get_spe_mmt4d_add_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                                  ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                                  PackedPtr<int8_t, Tile2D<1, 1>>>(arch, flags);
        ASSERT_TRUE(kernel);
        for (int64_t m : { 1, 8, 9, 12, 15, 16, 17, 31, 32, 33 }) {
            // Each eight-byte segment boundary must retain row/column order.
            for (int64_t n : { 1, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 37, 63, 64 }) {
                for (int64_t row_padding : { 0, 3 }) {
                    SCOPED_TRACE(::testing::Message() << "mb=" << mb << " hp=" << hp << " m=" << m << " n=" << n
                                                      << " row_padding=" << row_padding);
                    const int64_t pitch = n + row_padding;
                    for (const bool separate_residual : { false, true }) {
                        const int64_t rhs_pitch = separate_residual ? pitch + 5 : pitch;
                        const int64_t span      = (m - 1) * pitch + n;
                        ASSERT_LE(static_cast<size_t>(span), page);
                        // The last valid byte touches PROT_NONE. Neither row gaps
                        // nor an oversized backing allocation can hide overreads.
                        auto * out = static_cast<int8_t *>(mapping.base) + page - span;
                        for (int64_t i = 0; i < span; ++i) {
                            out[i] = 77;
                        }
                        std::vector<int8_t> rhs_storage;
                        int8_t *            rhs_buf = out;
                        if (separate_residual) {
                            rhs_storage.assign(static_cast<size_t>((m - 1) * rhs_pitch + n), 66);
                            rhs_buf = rhs_storage.data();
                        }
                        for (int64_t r = 0; r < m; ++r) {
                            for (int64_t c = 0; c < n; ++c) {
                                rhs_buf[r * rhs_pitch + c] = residual_codes[(r * n + c) % residual_codes.size()];
                            }
                        }
                        const std::vector<int8_t> rhs_snapshot = rhs_storage;
                        const auto                channels     = (n + nb - 1) / nb * nb;
                        const int64_t             k = kb + 3, kc = 2;
                        std::vector<int8_t>       a((m + mb - 1) / mb * kc * mb * kb, 0), b(channels * kc * kb, 0);
                        // Nonzero products in both packed K blocks exercise the matrix accumulator.
                        for (int64_t r = 0; r < m; ++r) {
                            a[(r / mb * kc * mb + r % mb) * kb]           = int8_t(r % 5 - 2);
                            a[((r / mb * kc + 1) * mb + r % mb) * kb + 1] = 1;
                        }
                        for (int64_t c = 0; c < n; ++c) {
                            b[(c / nb * kc * nb + c % nb) * kb]           = int8_t(c % 3 - 1);
                            b[((c / nb * kc + 1) * nb + c % nb) * kb + 1] = 1;
                        }
                        std::vector<float>      bias(channels), scale(channels);
                        std::vector<_spe_fp16_> half_bias(channels), half_scale(channels);
                        std::vector<int32_t>    correction(channels);
                        // Distinguish metadata across N blocks as well as the
                        // per-element residual values across both dimensions.
                        for (int64_t c = 0; c < channels; ++c) {
                            bias[c]       = (c / nb) % 2 ? -.09375f : .09375f;
                            scale[c]      = (c / nb) % 2 ? .03125f : .0625f;
                            half_bias[c]  = _spe_fp16_(bias[c]);
                            half_scale[c] = _spe_fp16_(scale[c]);
                            correction[c] = hp ? 0 : c % 5 - 2;
                        }
                        if (!hp) {
                            // This column contributes one output code. Its scale would round to zero in FP16.
                            scale[0]      = 0x1p-26f;
                            correction[0] = 1 << 23;
                            bias[0]       = 0.f;
                        }
                        sk::spe_epilogue_params_t<float> ep{};
                        ep.parameters.AddBias.bias = hp ? reinterpret_cast<float *>(half_bias.data()) : bias.data();
                        ep.parameters.AddBias.bias_stride_0 = nb * (hp ? 2 : 4);
                        ep.parameters.ReQuantAndDeQuant.scale =
                            hp ? reinterpret_cast<float *>(half_scale.data()) : scale.data();
                        ep.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * (hp ? 2 : 4);
                        ep.parameters.MMT4D.cols_sum                   = correction.data();
                        ep.parameters.MMT4D.cols_sum_stride_0          = nb * sizeof(int32_t);
                        ep.parameters.MinMaxClip.f_min_value           = -.125f;
                        ep.parameters.MinMaxClip.f_max_value           = .125f;
                        ep.parameters.InplaceAddOrMul.rhs_scale        = .125f;
                        ep.parameters.InplaceAddOrMul.rhs_zero_point   = 7;
                        ep.parameters.InplaceAddOrMul.out_scale        = 8;
                        ep.parameters.InplaceAddOrMul.out_zero_point   = -8;
                        const auto execute                             = [&] {
                            kernel(a.data(), 0, { kc * mb * kb, mb * kb }, b.data(), 0, { kc * nb * kb, nb * kb },
                                                               rhs_buf, 0, { mb * rhs_pitch, rhs_pitch }, out, 0, { mb * pitch, pitch }, m, n, k, 0,
                                                               0, &ep);
                        };
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
                        auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) { execute(); });
                        ASSERT_EQ(future.sync(), spert::Status::Ok);
#else
                        execute();
#endif
                        if (separate_residual) {
                            EXPECT_EQ(rhs_storage, rhs_snapshot);
                        }
                        for (int64_t r = 0; r < m; ++r) {
                            for (int64_t c = 0; c < n; ++c) {
                                const float dot = float((r % 5 - 2) * (c % 3 - 1) + 1);
                                const float conv =
                                    std::clamp((dot + correction[c]) * scale[c] + bias[c], -.125f, .125f);
                                const float residual =
                                    float(residual_codes[(r * n + c) % residual_codes.size()] - 7) * .125f;
                                EXPECT_EQ(out[r * pitch + c], ReferenceQuantize((conv + residual) * 8.f - 8.f, 0))
                                    << "row " << r << " column " << c;
                            }
                            if (r + 1 < m) {
                                for (int64_t c = n; c < pitch; ++c) {
                                    EXPECT_EQ(out[r * pitch + c], 77);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(QuantizedKernelTest, OrdinaryImeAddV2RoundsTheCombinedScaleAtHalfway) {
    namespace sk = mlir::speir::spekernel;
    using namespace mlir::speir;
    cinn::backends::InitSpeKernelContext();
    const auto       backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef info{};
    SpineCoreInfo::GetSpineCoreArchInfo(info, SpineCoreArchID(backend.core_arch_id));
    const int  mb = backend.vlen == 32 ? 8 : 16, nb = 2 * mb, kb = mb;
    const int  i8    = cinn::backends::SpeKernelDTypeId("int8_t");
    const auto flags = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
    if (cinn::backends::SelectSpeMmt4dAddQuantizeNs(info.value, i8, i8, i8, mb, nb, kb, flags).arch ==
        cinn::backends::SpeKernelArch::kScalar) {
        GTEST_SKIP() << "Requires a native IME ordinary mmt4d_add_quantize_v2";
    }
    const auto kernel =
        mb == 8 ? sk::get_spe_mmt4d_add_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                             ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                             PackedPtr<int8_t, Tile2D<1, 1>>>(info.value, flags) :
                  sk::get_spe_mmt4d_add_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                             ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                             PackedPtr<int8_t, Tile2D<1, 1>>>(info.value, flags);
    ASSERT_TRUE(kernel);
    std::vector<int8_t>              lhs(mb * kb), rhs(nb * kb);
    std::vector<float>               scale(nb, .01f);
    std::vector<int32_t>             correction(nb);
    int8_t                           residual = 6;
    sk::spe_epilogue_params_t<float> ep{};
    lhs[0]                                       = 2;
    rhs[0]                                       = 3;
    ep.parameters.MMT4D.cols_sum                 = correction.data();
    ep.parameters.ReQuantAndDeQuant.scale        = scale.data();
    ep.parameters.MinMaxClip.f_min_value         = -1.f;
    ep.parameters.MinMaxClip.f_max_value         = 1.f;
    ep.parameters.InplaceAddOrMul.rhs_scale      = .01f;
    ep.parameters.InplaceAddOrMul.rhs_zero_point = -3;
    ep.parameters.InplaceAddOrMul.out_scale      = 10.f;
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) {
        kernel(lhs.data(), 0, { mb * kb, mb * kb }, rhs.data(), 0, { nb * kb, nb * kb }, &residual, 0, { mb, 1 },
               &residual, 0, { mb, 1 }, 1, 1, 1, 0, 0, &ep);
    });
    ASSERT_EQ(future.sync(), spert::Status::Ok);
    // The two FP32 FMAs yield exactly 1.5. Scaling after the real-domain sum yields one ULP below.
    EXPECT_EQ(residual, 2);
}
#endif
}  // namespace
