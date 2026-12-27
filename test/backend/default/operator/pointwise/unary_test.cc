// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/operator_manager.h"
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
constexpr double kInputScale = 1.0 / 16, kOutputScale = 1.0 / 32;
constexpr int    kInputZero  = 3;
constexpr float  kLeakyAlpha = .125f, kHardAlpha = .25f, kHardBeta = .375f;
constexpr float  kSwishAlpha = .75f, kEluAlpha = .75f, kCeluAlpha = .75f;
constexpr float  kSeluAlpha = 1.5f, kSeluGamma = 1.125f;
constexpr float  kShrinkBias = .25f, kShrinkLambd = .75f, kThresholdedAlpha = .75f;
constexpr double kClipMin = -.75, kClipMax = 1.25;

TEST(OperatorUnaryRegistry, RegistryExcludesTileOnlyAndLoweredVariantNames) {
    for (const auto * name : { "relu",  "leaky_relu", "hard_sigmoid", "hard_swish", "sigmoid",  "swish",
                               "gelu",  "elu",        "celu",         "selu",       "clip",     "sqrt",
                               "rsqrt", "abs",        "neg",          "exp",        "expm1",    "log",
                               "log1p", "erf",        "reciprocal",   "softplus",   "softsign", "sin",
                               "cos",   "tan",        "sinh",         "cosh",       "tanh",     "floor",
                               "ceil",  "round",      "sign",         "mish",       "shrink",   "thresholded_relu" }) {
        EXPECT_TRUE(operator_impl::OperatorManager::Has(std::string("pd_op.") + name)) << name;
    }
    for (const auto * name : { "pd_op.gelu_tanh", "pd_op.unknown" }) {
        EXPECT_FALSE(operator_impl::OperatorManager::Has(name)) << name;
    }
}

struct UnaryCase {
    std::string op;
    std::string approximate;
    Precision   precision;
    Dims        shape;
    std::string domain{};
    bool        half_qdq{ false };
    int         output_zero{ -127 };
};

std::vector<double> UnaryInputs(const std::string & op) {
    if (op == "Sqrt" || op == "RSqrt" || op == "Log") {
        std::vector<double> values{
            .25, .375, .5, .625, .75, .875, 1, 1.125, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4
        };
        if (op == "Sqrt") {
            values[0] = 0;
        }
        return values;
    }
    if (op == "Round") {
        return { -3.5, -2.5, -1.5, -0.5, -0.25, 0.0, 0.25, 0.5, 1.5, 2.5, 3.5, -1.75, 1.75 };
    }
    if (op == "Exp" || op == "Expm1") {
        return { -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.125, 1.25 };
    }
    if (op == "Log1p") {
        return { -0.875, -0.75, -0.5, -0.25, -0.125, 0.0, 0.125, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0 };
    }
    if (op == "Tan" || op == "Sinh" || op == "Cosh") {
        const double        step = op == "Tan" ? .125 : .25;
        std::vector<double> values;
        for (int i = -8; i <= 8; ++i) {
            values.push_back(i * step);
        }
        return values;
    }
    std::vector<double> values{ -4, -3, -2, -1.5, -1, -.75, -.25, 0, .25, .5, .75, 1, 1.5, 2, 2.5, 3, 4 };
    if (op == "Reciprocal") {
        values[7] = -.5;
    }
    return values;
}

// Mathematical references deliberately do not share kernel configuration or
// dispatch code.
double UnaryReference(const UnaryCase & test, double x) {
    const auto & op = test.op;
    if (op == "Relu") {
        return std::max(x, 0.0);
    }
    if (op == "LeakyRelu") {
        return x >= 0 ? x : kLeakyAlpha * x;
    }
    if (op == "HardSigmoid") {
        return std::clamp(kHardAlpha * x + kHardBeta, 0.0, 1.0);
    }
    if (op == "HardSwish") {
        return x * std::clamp(x / 6 + .5, 0.0, 1.0);
    }
    if (op == "Sigmoid") {
        return 1 / (1 + std::exp(-x));
    }
    if (op == "Swish") {
        return x / (1 + std::exp(-kSwishAlpha * x));
    }
    if (op == "Gelu") {
        if (test.approximate == "tanh") {
            const double sqrt_two_over_pi = std::sqrt(2 / std::acos(-1.0));
            return .5 * x * (1 + std::tanh(sqrt_two_over_pi * (x + .044715 * x * x * x)));
        }
        return .5 * x * (1 + std::erf(x / std::sqrt(2.0)));
    }
    if (op == "Elu") {
        return x >= 0 ? x : kEluAlpha * std::expm1(x);
    }
    if (op == "Celu") {
        return std::max(x, 0.0) + std::min(0.0, kCeluAlpha * std::expm1(x / kCeluAlpha));
    }
    if (op == "Selu") {
        return kSeluGamma * (x >= 0 ? x : kSeluAlpha * std::expm1(x));
    }
    if (op == "Clip") {
        return std::clamp(x, kClipMin, kClipMax);
    }
    if (op == "Sqrt") {
        return std::sqrt(x);
    }
    if (op == "RSqrt") {
        return 1 / std::sqrt(x);
    }
    if (op == "Abs") {
        return std::abs(x);
    }
    if (op == "Neg") {
        return -x;
    }
    if (op == "Exp") {
        return std::exp(x);
    }
    if (op == "Expm1") {
        return std::expm1(x);
    }
    if (op == "Log") {
        return std::log(x);
    }
    if (op == "Log1p") {
        return std::log1p(x);
    }
    if (op == "Erf") {
        return std::erf(x);
    }
    if (op == "Reciprocal") {
        return 1 / x;
    }
    if (op == "Softplus") {
        return std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
    }
    if (op == "Softsign") {
        return x / (1 + std::abs(x));
    }
    if (op == "Sin") {
        return std::sin(x);
    }
    if (op == "Cos") {
        return std::cos(x);
    }
    if (op == "Tan") {
        return std::tan(x);
    }
    if (op == "Sinh") {
        return std::sinh(x);
    }
    if (op == "Cosh") {
        return std::cosh(x);
    }
    if (op == "Tanh") {
        return std::tanh(x);
    }
    if (op == "Floor") {
        return std::floor(x);
    }
    if (op == "Ceil") {
        return std::ceil(x);
    }
    if (op == "Round") {
        const double fl = std::floor(x);
        const double fr = x - fl;
        if (fr > 0.5) {
            return fl + 1.0;
        }
        if (fr < 0.5) {
            return fl;
        }
        return std::fmod(fl, 2.0) == 0.0 ? fl : fl + 1.0;
    }
    if (op == "Sign") {
        return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
    }
    if (op == "Mish") {
        const double sp = std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
        return x * std::tanh(sp);
    }
    if (op == "Shrink") {
        if (x < -kShrinkLambd) {
            return x + kShrinkBias;
        }
        if (x > kShrinkLambd) {
            return x - kShrinkBias;
        }
        return 0.0;
    }
    if (op == "ThresholdedRelu") {
        return x > kThresholdedAlpha ? x : 0.0;
    }
    SPINE_THROW_INVALID_ARGUMENT("missing unary test reference: {}", op);
}

class OperatorUnary : public ::testing::TestWithParam<UnaryCase> {};

TEST_P(OperatorUnary, ExecutesSourceGraphAgainstIndependentReference) {
    const auto   test        = GetParam();
    const bool   quantized   = test.precision == Precision::StaticInt8;
    const auto   dtype       = StorageType(test.precision);
    const auto   real_dtype  = quantized ? (test.half_qdq ? core::dtype::kFloat16 : core::dtype::kFloat32) : dtype;
    const double input_scale = test.half_qdq ? Values(MakeTensor(core::dtype::kFloat16, {}, { .1 }))[0] : kInputScale;
    const auto   pattern     = UnaryInputs(test.op);
    const int    output_zero = test.output_zero;
    const auto & shape       = test.shape;
    std::vector<double> values(core::ShapeSize(shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = pattern[i % pattern.size()];
    }
    GraphBuilder builder("unary_" + test.op);
    TensorMap    initializers, inputs;
    builder.AddInput("x", shape, dtype);
    builder.AddOutput("y", shape, dtype);

    auto stored = values;
    if (quantized) {
        for (auto & value : stored) {
            value = std::nearbyint(value / input_scale) + kInputZero;
        }
    }
    inputs.emplace("x", MakeTensor(dtype, shape, stored));
    auto decoded = Values(inputs.at("x"));
    if (quantized) {
        for (auto & value : decoded) {
            value = (value - kInputZero) * input_scale;
        }
    }

    if (test.half_qdq) {
        decoded = Values(MakeTensor(real_dtype, shape, decoded));
    }

    std::string data = "x", result = "y";
    if (quantized) {
        AddInitializer(builder, initializers, "xs", real_dtype, {}, { input_scale });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { kInputZero });
        AddInitializer(builder, initializers, "ys", real_dtype, {}, { kOutputScale });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { output_zero });
        builder.AddTensor("x_real", shape, real_dtype);
        builder.AddTensor("y_real", shape, real_dtype);
        builder.AddNode("input_dq", "DequantizeLinear", { "x", "xs", "xz" }, { "x_real" });
        data   = "x_real";
        result = "y_real";
    }

    {
        std::vector<std::string> operands{ data };
        if (test.op == "Clip") {
            AddInitializer(builder, initializers, "minimum", real_dtype, {}, { kClipMin });
            AddInitializer(builder, initializers, "maximum", real_dtype, {}, { kClipMax });
            operands.insert(operands.end(), { "minimum", "maximum" });
        }
        auto & node     = builder.AddNode("unary", test.op, operands, { result });
        node.OpDomain() = test.domain;
        if (test.op == "LeakyRelu") {
            node.AddAttribute("alpha", kLeakyAlpha);
        }
        if (test.op == "HardSigmoid") {
            node.AddAttribute("alpha", kHardAlpha);
            node.AddAttribute("beta", kHardBeta);
        }
        if (test.op == "Swish") {
            node.AddAttribute("alpha", kSwishAlpha);
        }
        if (test.op == "Elu") {
            node.AddAttribute("alpha", kEluAlpha);
        }
        if (test.op == "Celu") {
            node.AddAttribute("alpha", kCeluAlpha);
        }
        if (test.op == "Selu") {
            node.AddAttribute("alpha", kSeluAlpha);
            node.AddAttribute("gamma", kSeluGamma);
        }
        if (test.op == "Shrink") {
            node.AddAttribute("bias", kShrinkBias);
            node.AddAttribute("lambd", kShrinkLambd);
        }
        if (test.op == "ThresholdedRelu") {
            node.AddAttribute("alpha", kThresholdedAlpha);
        }
        if (test.op == "Gelu" && test.domain != "com.microsoft") {
            node.AddAttribute("approximate", test.approximate);
        }
    }
    if (quantized) {
        auto & q = builder.AddNode("output_q", "QuantizeLinear", { result, "ys", "yz" }, { "y" });
        if (test.half_qdq) {
            q.SetSinceVersion(23);
        }
    }

    std::vector<double> expected;
    expected.reserve(decoded.size());
    for (const auto value : decoded) {
        auto output = UnaryReference(test, value);
        if (test.half_qdq) {
            output = Values(MakeTensor(real_dtype, {}, { output }))[0];
        }
        if (quantized) {
            auto normalized = output / kOutputScale;
            if (test.half_qdq) {
                normalized = Values(MakeTensor(real_dtype, {}, { normalized }))[0];
            }
            output = std::clamp(std::nearbyint(normalized) + output_zero, -128.0, 127.0);
        }
        expected.push_back(output);
    }
    // Compare with the stored output precision, without changing the formula
    // or granting Gelu a separate tolerance for its current implementation.
    if (!quantized) {
        expected = Values(MakeTensor(dtype, shape, expected));
    }
    const auto output = RunGraph(builder.Build(), inputs, initializers, 3, test.half_qdq ? "unary_int8" : "");
    ASSERT_EQ(output.size(), 1u);
    const double atol = quantized ? 1.0 : test.precision == Precision::F16 ? 2e-3 : 2e-5;
    const double rtol = quantized ? 0.0 : test.precision == Precision::F16 ? 2e-3 : 2e-5;
    // One integer code accounts for the existing fixed-point rounding ABI.
    ExpectTensorNear(output.at("y"), dtype, shape, expected, atol, rtol);
}

TEST(OperatorGeluPrecisionMode, MissingApproximateUsesErf) {
    // The parameterized tests cover explicit none, tanh, com.microsoft and QDQ.
    // At +/-2, the sigmoid approximation differs by more than 0.018.
    const Dims                shape{ 1, 4 };
    const std::vector<double> values{ -2, -1, 1, 2 };
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        GraphBuilder builder("gelu_default");
        builder.AddInput("x", shape, dtype);
        builder.AddOutput("y", shape, dtype);
        builder.AddNode("gelu", "Gelu", { "x" }, { "y" });
        const TensorMap inputs{
            { "x", MakeTensor(dtype, shape, values) }
        };
        const auto          result = RunGraph(builder.Build(), inputs, {}, 2, "unary");
        std::vector<double> expected;
        for (double x : values) {
            expected.push_back(0.5 * x * std::erfc(-x / std::sqrt(2.0)));
        }
        ExpectTensorNear(result.at("y"), dtype, shape, expected, dtype.bits == 16 ? 1e-3 : 1e-6, 0);
    }
}

TEST(OperatorQuantizedClip, IndependentEncodingsRoundBeforeOddZeroPoint) {
    for (const auto bounds : {
             std::array<double, 2>{ -.5, 1.5 },
              std::array<double, 2>{ 1.5, -.5 }
    }) {
        SCOPED_TRACE(::testing::Message() << bounds[0] << "," << bounds[1]);
        const Dims   shape{ 1, 7 };
        GraphBuilder builder("quantized_clip_independent_encodings");
        TensorMap    initializers;
        builder.AddInput("x", shape, core::dtype::kInt8);
        builder.AddTensor("decoded", shape, core::dtype::kFloat32);
        builder.AddTensor("clipped", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, {}, { .5 });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { -2 });
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, {}, { 1.0 });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { 3 });
        AddInitializer(builder, initializers, "minimum", core::dtype::kFloat32, {}, { bounds[0] });
        AddInitializer(builder, initializers, "maximum", core::dtype::kFloat32, {}, { bounds[1] });
        builder.AddNode("decode", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
        builder.AddNode("clip", "Clip", { "decoded", "minimum", "maximum" }, { "clipped" });
        builder.AddNode("encode", "QuantizeLinear", { "clipped", "ys", "yz" }, { "y" });
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(core::dtype::kInt8, shape, { -128, -3, -2, -1, 0, 1, 127 }) }
        },
                     initializers);
        const std::vector<double> expected =
            bounds[0] < bounds[1] ? std::vector<double>{ 3, 3, 3, 3, 4, 5, 5 } : std::vector<double>(7, 3);
        ExpectTensorNear(output.at("y"), core::dtype::kInt8, shape, expected, 0.0);
    }
}

TEST(OperatorQuantizedClip, PropagatedOutputEncodingPreservesRoundingAndFloatObservation) {
    // 2 * 7 * 59 = 826 elements > 791 midpoint/bound pattern entries.
    const Dims shape{ 2, 7, 59 };
    for (float scale : { .1f, .5f }) {
        SCOPED_TRACE(scale);
        const int           zero    = 5;
        const float         minimum = -.25f, maximum = 1.25f;
        std::vector<double> pattern{ -1000.0, 1000.0 };
        // Include both neighbors of every code midpoint, plus the Clip bounds.
        // The reference evaluates the exported float Clip -> Q directly.
        for (int code = -130; code <= 130; ++code) {
            const float midpoint = (static_cast<float>(code - zero) + .5f) * scale;
            pattern.insert(pattern.end(),
                           { std::nextafter(midpoint, -INFINITY), midpoint, std::nextafter(midpoint, INFINITY) });
        }
        for (float bound : { minimum, maximum }) {
            pattern.insert(pattern.end(), { std::nextafter(bound, -INFINITY), bound, std::nextafter(bound, INFINITY) });
        }
        std::vector<double> input(core::ShapeSize(shape)), clipped(input.size()), expected(input.size());
        const float         inverse = 1.0 / static_cast<double>(scale);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i]         = pattern[i % pattern.size()];
            const float real = std::clamp(static_cast<float>(input[i]), minimum, maximum);
            clipped[i]       = real;
            expected[i]      = std::clamp(std::nearbyint(real * inverse) + zero, -128.f, 127.f);
        }
        GraphBuilder builder("clip_output_encoding_propagation");
        TensorMap    initializers;
        builder.AddInput("x", shape, core::dtype::kFloat32);
        builder.AddOutput("clipped", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        AddInitializer(builder, initializers, "minimum", core::dtype::kFloat32, {}, { minimum });
        AddInitializer(builder, initializers, "maximum", core::dtype::kFloat32, {}, { maximum });
        AddInitializer(builder, initializers, "scale", core::dtype::kFloat32, {}, { scale });
        AddInitializer(builder, initializers, "zero", core::dtype::kInt8, {}, { zero });
        builder.AddNode("clip", "Clip", { "x", "minimum", "maximum" }, { "clipped" });
        builder.AddNode("encode", "QuantizeLinear", { "clipped", "scale", "zero" }, { "y" });
        const auto output = RunGraph(builder.Build(),
                                     {
                                         { "x", MakeTensor(core::dtype::kFloat32, shape, input) }
        },
                                     initializers);
        ExpectTensorNear(output.at("y"), core::dtype::kInt8, shape, expected, 0.0);
        ExpectTensorNear(output.at("clipped"), core::dtype::kFloat32, shape, clipped, 0.0);
    }
}

TEST(OperatorClipInt, IntegerAndFloat64ClipUseSeparateClipIntDispatch) {
    // INT64 Clip with omitted min (tests INT64_MIN default) and constant max
    {
        GraphBuilder builder("clip_int_i64");
        TensorMap    initializers;
        const Dims   shape{ 2, 4 };
        builder.AddInput("x", shape, core::dtype::kInt64);
        builder.AddOutput("y", shape, core::dtype::kInt64);
        AddInitializer(builder, initializers, "hi", core::dtype::kInt64, {}, { 25.0 });
        builder.AddNode("clip", "Clip", { "x", "", "hi" }, { "y" }).SetSinceVersion(13);
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(core::dtype::kInt64, shape,
                          { -10000000000.0, -50.0, -1.0, 0.0, 1.0, 10.0, 50.0, 10000000000.0 }) }
        },
                     initializers);
        ExpectTensorNear(output.at("y"), core::dtype::kInt64, shape,
                         { -10000000000.0, -50.0, -1.0, 0.0, 1.0, 10.0, 25.0, 25.0 }, 0.0);
    }
    // Runtime INT32 bounds (both min and max supplied at runtime)
    {
        GraphBuilder builder("clip_int_i32_runtime");
        const Dims   shape{ 2, 3 };
        builder.AddInput("x", shape, core::dtype::kInt32);
        builder.AddInput("lo", {}, core::dtype::kInt32);
        builder.AddInput("hi", {}, core::dtype::kInt32);
        builder.AddOutput("y", shape, core::dtype::kInt32);
        builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x",  MakeTensor(core::dtype::kInt32, shape, { -10.0, -3.0, 0.0, 4.0, 9.0, 20.0 }) },
                         { "lo", MakeTensor(core::dtype::kInt32, {},    { -2.0 })                             },
                         { "hi", MakeTensor(core::dtype::kInt32, {},    { 7.0 })                              }
        },
                     {});
        ExpectTensorNear(output.at("y"), core::dtype::kInt32, shape, { -2.0, -2.0, 0.0, 4.0, 7.0, 7.0 }, 0.0);
    }
    // Raw unquantized INT8 Clip (must route to clip, not QDQ int8 unary)
    {
        GraphBuilder builder("clip_int_i8_raw");
        TensorMap    initializers;
        const Dims   shape{ 6 };
        builder.AddInput("x", shape, core::dtype::kInt8);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        AddInitializer(builder, initializers, "lo", core::dtype::kInt8, {}, { -10.0 });
        AddInitializer(builder, initializers, "hi", core::dtype::kInt8, {}, { 10.0 });
        builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(core::dtype::kInt8, shape, { -128.0, -10.0, -1.0, 5.0, 10.0, 127.0 }) }
        },
                     initializers);
        ExpectTensorNear(output.at("y"), core::dtype::kInt8, shape, { -10.0, -10.0, -1.0, 5.0, 10.0, 10.0 }, 0.0);
    }
    // FLOAT64 Clip with exact double bounds
    {
        GraphBuilder builder("clip_int_f64");
        TensorMap    initializers;
        const Dims   shape{ 4 };
        builder.AddInput("x", shape, core::dtype::kFloat64);
        builder.AddOutput("y", shape, core::dtype::kFloat64);
        AddInitializer(builder, initializers, "lo", core::dtype::kFloat64, {}, { -1.25 });
        AddInitializer(builder, initializers, "hi", core::dtype::kFloat64, {}, { 2.5 });
        builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(core::dtype::kFloat64, shape, { -10.0, -0.5, 2.5, 99.0 }) }
        },
                     initializers);
        ExpectTensorNear(output.at("y"), core::dtype::kFloat64, shape, { -1.25, -0.5, 2.5, 2.5 }, 0.0);
    }
}

TEST(OperatorExtendedAbsAndClip, AllElevenNumericTypesAndEdgeCases) {
    const std::array<DType, 11> numeric_dtypes{
        core::dtype::kFloat16, core::dtype::kFloat32, core::dtype::kFloat64, core::dtype::kInt8,
        core::dtype::kUInt8,   core::dtype::kInt16,   core::dtype::kUInt16,  core::dtype::kInt32,
        core::dtype::kUInt32,  core::dtype::kInt64,   core::dtype::kUInt64,
    };
    const Dims shape{ 2, 4 };

    for (const auto dtype : numeric_dtypes) {
        const bool                is_unsigned = dtype.code == kDLUInt;
        const std::vector<double> in_vals     = is_unsigned ? std::vector<double>{ 0, 1, 5, 10, 20, 40, 80, 120 } :
                                                              std::vector<double>{ -40, -10, -1, 0, 1, 5, 20, 80 };

        // Abs
        {
            GraphBuilder builder("abs_numeric");
            builder.AddInput("x", shape, dtype);
            builder.AddOutput("y", shape, dtype);
            builder.AddNode("abs", "Abs", { "x" }, { "y" });
            auto graph = builder.Build();
            ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
            std::vector<double> expected(in_vals.size());
            std::transform(in_vals.begin(), in_vals.end(), expected.begin(), [](double v) { return std::abs(v); });
            const auto actual = RunGraph(std::move(graph),
                                         {
                                             { "x", MakeTensor(dtype, shape, in_vals) }
            },
                                         {}, 3);
            ExpectTensorNear(actual.at("y"), dtype, shape, expected, 0);
        }

        // Clip with constant scalar bounds
        {
            const double lo = is_unsigned ? 5.0 : -5.0;
            const double hi = 25.0;
            GraphBuilder builder("clip_numeric");
            TensorMap    initializers;
            builder.AddInput("x", shape, dtype);
            AddInitializer(builder, initializers, "lo", dtype, {}, { lo });
            AddInitializer(builder, initializers, "hi", dtype, {}, { hi });
            builder.AddOutput("y", shape, dtype);
            builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
            auto graph = builder.Build();
            AttachInitializers(*graph, initializers);
            ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
            std::vector<double> expected(in_vals.size());
            std::transform(in_vals.begin(), in_vals.end(), expected.begin(),
                           [&](double v) { return std::min(std::max(v, lo), hi); });
            const auto actual = RunGraph(std::move(graph),
                                         {
                                             { "x", MakeTensor(dtype, shape, in_vals) }
            },
                                         {}, 3);
            ExpectTensorNear(actual.at("y"), dtype, shape, expected, 0);
        }
    }

    // Clip with runtime bounds + inverted min > max (ONNX: min(max(x, lo), hi) == hi)
    {
        GraphBuilder builder("clip_runtime_inverted");
        builder.AddInput("x", { 4 }, core::dtype::kInt64);
        builder.AddInput("lo", {}, core::dtype::kInt64);
        builder.AddInput("hi", {}, core::dtype::kInt64);
        builder.AddOutput("y", { 4 }, core::dtype::kInt64);
        builder.AddNode("clip", "Clip", { "x", "lo", "hi" }, { "y" }).SetSinceVersion(13);
        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "x",  MakeTensor(core::dtype::kInt64, { 4 }, { -100, 0, 50, 200 }) },
                                         { "lo", MakeTensor(core::dtype::kInt64, {},    { 30 })               },
                                         { "hi", MakeTensor(core::dtype::kInt64, {},    { 10 })               }
        },
                                     {}, 2);
        ExpectTensorNear(actual.at("y"), core::dtype::kInt64, { 4 }, { 10, 10, 10, 10 }, 0);
    }

    // Clip opset-6 attribute bounds
    {
        GraphBuilder builder("clip_opset6");
        builder.AddInput("x", { 4 }, core::dtype::kFloat64);
        builder.AddOutput("y", { 4 }, core::dtype::kFloat64);
        auto & node = builder.AddNode("clip", "Clip", { "x" }, { "y" });
        node.SetSinceVersion(6);
        node.AddAttribute("min", -1.5f);
        node.AddAttribute("max", 2.5f);
        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "x", MakeTensor(core::dtype::kFloat64, { 4 }, { -5.0, -0.5, 1.5, 8.0 }) }
        },
                                     {}, 2);
        ExpectTensorNear(actual.at("y"), core::dtype::kFloat64, { 4 }, { -1.5, -0.5, 1.5, 2.5 }, 0);
    }

    // BOOL rejected for Abs and Clip
    for (const std::string & op : { "Abs", "Clip" }) {
        GraphBuilder builder("bool_rejected_" + op);
        DeclareTensorType(builder.AddInput("x", { 4 }, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 4 });
        DeclareTensorType(builder.AddOutput("y", { 4 }, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 4 });
        builder.AddNode("op", op, { "x" }, { "y" });
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph)) << op;
    }
}

TEST(OperatorUnaryNewOps, IntegerSignShrinkAndFloatBoundarySemantics) {
    // Sign and Shrink on all 8 integer dtypes (including raw unquantized int8 and 64-bit extremes).
    auto run_int_sign_shrink = [&]<typename T>(DType dtype, const std::vector<T> & vals) {
        const Dims shape{ static_cast<int64_t>(vals.size()) };
        Tensor     in{ dtype, shape, std::vector<uint8_t>(vals.size() * sizeof(T)) };
        std::memcpy(in.bytes.data(), vals.data(), in.bytes.size());

        // Sign
        {
            GraphBuilder b("sign_int");
            b.AddInput("x", shape, dtype);
            b.AddOutput("y", shape, dtype);
            b.AddNode("s", "Sign", { "x" }, { "y" }).SetSinceVersion(13);
            const auto     out = RunGraph(b.Build(),
                                          {
                                          { "x", in }
            },
                                          {}, 3, "unary");
            std::vector<T> got(vals.size());
            std::memcpy(got.data(), out.at("y").bytes.data(), out.at("y").bytes.size());
            for (size_t i = 0; i < vals.size(); ++i) {
                const T ref = vals[i] > T(0) ? T(1) : (vals[i] < T(0) ? static_cast<T>(-1) : T(0));
                EXPECT_EQ(got[i], ref) << "Sign idx=" << i;
            }
        }
        // Shrink (bias=1.0, lambd=2.0) matching ORT CPU float-cast semantics
        {
            GraphBuilder b("shrink_int");
            b.AddInput("x", shape, dtype);
            b.AddOutput("y", shape, dtype);
            auto & n = b.AddNode("sh", "Shrink", { "x" }, { "y" });
            n.SetSinceVersion(9);
            n.AddAttribute("bias", 1.0f);
            n.AddAttribute("lambd", 2.0f);
            const auto     out = RunGraph(b.Build(),
                                          {
                                          { "x", in }
            },
                                          {}, 3, "unary");
            std::vector<T> got(vals.size());
            std::memcpy(got.data(), out.at("y").bytes.data(), out.at("y").bytes.size());
            for (size_t i = 0; i < vals.size(); ++i) {
                const float fv  = static_cast<float>(vals[i]);
                const T     ref = fv < -2.0f ? static_cast<T>(fv + 1.0f) :
                                  fv > 2.0f  ? static_cast<T>(fv - 1.0f) :
                                               static_cast<T>(0.0f);
                EXPECT_EQ(got[i], ref) << "Shrink idx=" << i;
            }
        }
    };

    run_int_sign_shrink.template operator()<int8_t>(core::dtype::kInt8, { -128, -5, -2, -1, 0, 1, 2, 5, 127 });
    run_int_sign_shrink.template operator()<uint8_t>(core::dtype::kUInt8, { 0, 1, 2, 3, 10, 128, 255 });
    run_int_sign_shrink.template operator()<int16_t>(core::dtype::kInt16, { -32768, -100, -2, 0, 2, 100, 32767 });
    run_int_sign_shrink.template operator()<uint16_t>(core::dtype::kUInt16, { 0, 1, 2, 10, 50000, 65535 });
    run_int_sign_shrink.template operator()<int32_t>(core::dtype::kInt32, { -100000, -2, -1, 0, 1, 2, 100000 });
    run_int_sign_shrink.template operator()<uint32_t>(core::dtype::kUInt32, { 0u, 1u, 2u, 100u, 1000000u });
    run_int_sign_shrink.template operator()<int64_t>(core::dtype::kInt64, { -100000, -2, -1, 0, 1, 2, 100000 });
    run_int_sign_shrink.template operator()<uint64_t>(core::dtype::kUInt64, { 0ull, 1ull, 2ull, 100ull, 1000000ull });

    const float inf     = std::numeric_limits<float>::infinity();
    const float nan     = std::numeric_limits<float>::quiet_NaN();
    const auto  run_f32 = [&](const std::string & op, const std::vector<float> & xs,
                             const std::function<void(framework::SpineNode &)> & setup = {}) {
        const Dims   shape{ static_cast<int64_t>(xs.size()) };
        GraphBuilder b("edge_" + op);
        b.AddInput("x", shape, core::dtype::kFloat32);
        b.AddOutput("y", shape, core::dtype::kFloat32);
        auto & node = b.AddNode("u", op, { "x" }, { "y" });
        if (setup) {
            setup(node);
        }
        Tensor in{ core::dtype::kFloat32, shape, std::vector<uint8_t>(xs.size() * sizeof(float)) };
        std::memcpy(in.bytes.data(), xs.data(), in.bytes.size());
        const auto         out = RunGraph(b.Build(),
                                           {
                                      { "x", in }
        },
                                           {}, 2, "unary");
        std::vector<float> got(xs.size());
        std::memcpy(got.data(), out.at("y").bytes.data(), out.at("y").bytes.size());
        return got;
    };

    const auto r = run_f32("Round", { -2.5f, -1.5f, -0.5f, -0.0f, 0.0f, 0.5f, 1.5f, 2.5f, inf, -inf, nan });
    EXPECT_FLOAT_EQ(r[0], -2.0f);
    EXPECT_FLOAT_EQ(r[1], -2.0f);
    EXPECT_FLOAT_EQ(r[2], 0.0f);
    EXPECT_TRUE(std::signbit(r[2]));
    EXPECT_TRUE(std::signbit(r[3]));
    EXPECT_FALSE(std::signbit(r[4]));
    EXPECT_FALSE(std::signbit(r[5]));
    EXPECT_FLOAT_EQ(r[6], 2.0f);
    EXPECT_FLOAT_EQ(r[7], 2.0f);
    EXPECT_TRUE(std::isinf(r[8]) && !std::signbit(r[8]));
    EXPECT_TRUE(std::isinf(r[9]) && std::signbit(r[9]));
    EXPECT_TRUE(std::isnan(r[10]));

    const auto sg = run_f32("Sign", { -inf, -0.5f, -0.0f, 0.0f, 0.5f, inf, nan });
    EXPECT_FLOAT_EQ(sg[0], -1.0f);
    EXPECT_FLOAT_EQ(sg[1], -1.0f);
    EXPECT_FLOAT_EQ(sg[2], 0.0f);
    EXPECT_FLOAT_EQ(sg[3], 0.0f);
    EXPECT_FLOAT_EQ(sg[4], 1.0f);
    EXPECT_FLOAT_EQ(sg[5], 1.0f);
    EXPECT_FLOAT_EQ(sg[6], 0.0f);

    const auto m = run_f32("Mish", { -50.0f, 0.0f, 50.0f, inf, -inf, nan });
    EXPECT_NEAR(m[0], 0.0f, 1e-6f);
    EXPECT_FLOAT_EQ(m[1], 0.0f);
    EXPECT_NEAR(m[2], 50.0f, 1e-4f);
    EXPECT_TRUE(std::isinf(m[3]) && !std::signbit(m[3]));
    EXPECT_TRUE(std::isnan(m[4]));
    EXPECT_TRUE(std::isnan(m[5]));

    const auto tr = run_f32("ThresholdedRelu", { -1.0f, 1.5f, 1.5001f, inf, -inf, nan },
                            [](framework::SpineNode & n) { n.AddAttribute("alpha", 1.5f); });
    EXPECT_FLOAT_EQ(tr[0], 0.0f);
    EXPECT_FLOAT_EQ(tr[1], 0.0f);
    EXPECT_FLOAT_EQ(tr[2], 1.5001f);
    EXPECT_TRUE(std::isinf(tr[3]) && !std::signbit(tr[3]));
    EXPECT_FLOAT_EQ(tr[4], 0.0f);
    EXPECT_FLOAT_EQ(tr[5], 0.0f);

    // Expm1 & Log1p small-|x| cancellation accuracy, special floats, and opset 29 capability.
    const auto e1 = run_f32("Expm1", { -1e-6f, -0.0f, 0.0f, 1e-6f, -inf, inf, nan },
                            [](framework::SpineNode & n) { n.SetSinceVersion(29); });
    EXPECT_NEAR(e1[0], std::expm1(-1e-6f), 1e-12f);
    EXPECT_TRUE(std::signbit(e1[1]) && e1[1] == 0.0f);
    EXPECT_TRUE(!std::signbit(e1[2]) && e1[2] == 0.0f);
    EXPECT_NEAR(e1[3], std::expm1(1e-6f), 1e-12f);
    EXPECT_FLOAT_EQ(e1[4], -1.0f);
    EXPECT_TRUE(std::isinf(e1[5]) && !std::signbit(e1[5]));
    EXPECT_TRUE(std::isnan(e1[6]));

    const auto l1 = run_f32("Log1p", { -2.0f, -1.0f, -1e-6f, -0.0f, 0.0f, 1e-6f, inf, nan },
                            [](framework::SpineNode & n) { n.SetSinceVersion(29); });
    EXPECT_TRUE(std::isnan(l1[0]));
    EXPECT_TRUE(std::isinf(l1[1]) && std::signbit(l1[1]));
    EXPECT_NEAR(l1[2], std::log1p(-1e-6f), 1e-12f);
    EXPECT_TRUE(std::signbit(l1[3]) && l1[3] == 0.0f);
    EXPECT_TRUE(!std::signbit(l1[4]) && l1[4] == 0.0f);
    EXPECT_NEAR(l1[5], std::log1p(1e-6f), 1e-12f);
    EXPECT_TRUE(std::isinf(l1[6]) && !std::signbit(l1[6]));
    EXPECT_TRUE(std::isnan(l1[7]));
}

struct UnaryOpVariant {
    const char * op;
    const char * approximate;
    const char * domain;
    bool         fast_half_qdq;
};

constexpr std::array<UnaryOpVariant, 38> kAllUnaryVariants{
    {
     { "Relu", "none", "", true },
     { "LeakyRelu", "none", "", true },
     { "HardSigmoid", "none", "", false },
     { "HardSwish", "none", "", true },
     { "Sigmoid", "none", "", true },
     { "Swish", "none", "", true },
     { "Gelu", "none", "com.microsoft", false },
     { "Gelu", "none", "", true },
     { "Gelu", "tanh", "", true },
     { "Elu", "none", "", false },
     { "Celu", "none", "", false },
     { "Selu", "none", "", false },
     { "Clip", "none", "", true },
     { "Sqrt", "none", "", false },
     { "RSqrt", "none", "", false },
     { "Abs", "none", "", false },
     { "Neg", "none", "", false },
     { "Exp", "none", "", true },
     { "Expm1", "none", "", false },
     { "Log", "none", "", false },
     { "Log1p", "none", "", false },
     { "Erf", "none", "", true },
     { "Reciprocal", "none", "", false },
     { "Softplus", "none", "", false },
     { "Softsign", "none", "", false },
     { "Sin", "none", "", false },
     { "Cos", "none", "", false },
     { "Tan", "none", "", false },
     { "Sinh", "none", "", false },
     { "Cosh", "none", "", false },
     { "Tanh", "none", "", true },
     { "Floor", "none", "", false },
     { "Ceil", "none", "", false },
     { "Round", "none", "", false },
     { "Sign", "none", "", false },
     { "Mish", "none", "", true },
     { "Shrink", "none", "", false },
     { "ThresholdedRelu", "none", "", false },
     }
};

std::vector<UnaryCase> UnaryFastCases() {
    const Dims             compact{ 2, 5, 19 };
    std::vector<UnaryCase> cases;
    for (size_t i = 0; i < kAllUnaryVariants.size(); ++i) {
        const auto & v           = kAllUnaryVariants[i];
        // Exercise both negative and positive asymmetric INT8 zero points.
        const int    output_zero = (i % 2 == 0) ? -127 : 17;
        for (const auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
            cases.push_back({ v.op, v.approximate, precision, compact, v.domain, false, output_zero });
        }
        if (v.fast_half_qdq) {
            cases.push_back({ v.op, v.approximate, Precision::StaticInt8, compact, v.domain, true, output_zero });
        }
    }
    return cases;
}

std::vector<UnaryCase> UnaryFullCases() {
    const Dims             compact{ 2, 5, 19 };
    const Dims             large{ 2, 32, 67 };
    std::vector<UnaryCase> cases;
    // Multi-worker large-shape stress on representative unary families across all 4 precisions.
    for (const auto * op : { "Relu", "Sigmoid", "Gelu", "Erf", "HardSwish", "Clip" }) {
        for (const auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
            cases.push_back({ op, "none", precision, large, "", false, -127 });
        }
        cases.push_back({ op, "none", Precision::StaticInt8, large, "", true, 17 });
    }
    // Remaining F16-compute QDQ variants on compact shape.
    for (size_t i = 0; i < kAllUnaryVariants.size(); ++i) {
        const auto & v = kAllUnaryVariants[i];
        if (!v.fast_half_qdq) {
            const int output_zero = (i % 2 == 0) ? -127 : 17;
            cases.push_back({ v.op, v.approximate, Precision::StaticInt8, compact, v.domain, true, output_zero });
        }
    }
    return cases;
}

std::string FormatUnaryCaseName(const ::testing::TestParamInfo<UnaryCase> & info) {
    const auto & test   = info.param;
    auto         domain = test.domain;
    std::replace(domain.begin(), domain.end(), '.', '_');
    return test.op + (test.op == "Gelu" ? "_" + test.approximate : "") + (domain.empty() ? "" : "_" + domain) + "_" +
           PrecisionName(test.precision) + (test.half_qdq ? "_F16Compute" : "") + "_" + std::to_string(test.shape[0]) +
           "x" + std::to_string(test.shape[1]) + "x" + std::to_string(test.shape[2]);
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorUnary, ::testing::ValuesIn(UnaryFastCases()), FormatUnaryCaseName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorUnary, ::testing::ValuesIn(UnaryFullCases()), FormatUnaryCaseName);
}  // namespace
}  // namespace spacemit::test
