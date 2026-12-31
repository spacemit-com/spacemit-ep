// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/spine_default_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "operator_test_utils.h"
#include "spe_kernel_artifacts.h"
#include "spert_arch_info.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

// =============================================================================
// QuantizeLinear
// =============================================================================

struct QuantizeCase {
    DType input, output;
    int   axis;  // -2 denotes scalar encoding; -1 is a real negative ONNX axis.
    Dims  shape;
};

class OperatorQuantizeLinear : public ::testing::TestWithParam<QuantizeCase> {};

TEST_P(OperatorQuantizeLinear, RoundsBeforeZeroPointAndSaturatesThroughExecutor) {
    const auto                test            = GetParam();
    const auto &              shape           = test.shape;
    const bool                scalar          = test.axis == -2;
    const int                 axis            = test.axis < 0 ? test.axis + static_cast<int>(shape.size()) : test.axis;
    const int64_t             channels        = scalar ? 1 : shape[axis];
    const int64_t             channel_stride  = scalar ? 1 : core::ShapeSize(shape.begin() + axis + 1, shape.end());
    const Dims                encoding_shape  = scalar ? Dims{} : Dims{ channels };
    const bool                unsigned_output = test.output == core::dtype::kUInt8;
    const double              minimum = unsigned_output ? 0 : -128, maximum = unsigned_output ? 255 : 127;
    std::vector<double>       scales(channels), zeros(channels);
    const std::vector<double> scale_pattern{ .125, .25, .5, 1 };
    for (int channel = 0; channel < channels; ++channel) {
        scales[channel] = scale_pattern[channel % scale_pattern.size()];
        zeros[channel]  = (unsigned_output ? 128 : 0) + (scalar ? 3 : channel % 9 - 4);
    }
    const auto channel_at = [&](size_t index) {
        return scalar ? size_t{ 0 } : index / channel_stride % channels;
    };
    // Include ties with odd/nonzero zero points, non-ties, and both saturation
    // ends. Power-of-two scales preserve these values in both F32 and F16.
    const std::vector<double> centered{ -160.25, -128.75, -127.5, -126.25, -4.5,  -3.5,   -2.25,  -.5,
                                        .5,      1.25,    2.5,    3.5,     126.5, 127.25, 160.75, 7.875 };
    std::vector<double>       values(core::ShapeSize(shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = centered[(i * 5 + i / shape.back()) % centered.size()] * scales[channel_at(i)];
    }
    const auto input    = MakeTensor(test.input, shape, values);
    auto       expected = Values(input);
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto channel = channel_at(i);
        expected[i] = std::clamp(std::nearbyint(expected[i] / scales[channel]) + zeros[channel], minimum, maximum);
    }
    GraphBuilder builder("operator_quantize_linear");
    TensorMap    initializers;
    builder.AddInput("x", shape, test.input);
    builder.AddOutput("y", shape, test.output);
    const auto scale_dtype =
        test.input == core::dtype::kFloat16 && scalar ? core::dtype::kFloat16 : core::dtype::kFloat32;
    AddInitializer(builder, initializers, "scale", scale_dtype, encoding_shape, scales);
    AddInitializer(builder, initializers, "zero", test.output, encoding_shape, zeros);
    auto & quantize = builder.AddNode("quantize", "QuantizeLinear", { "x", "scale", "zero" }, { "y" });
    if (!scalar) {
        quantize.AddAttribute("axis", test.axis);
    }
    quantize.SetSinceVersion(23);
    quantize.AddAttribute("precision", scalar ? 0 : int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    quantize.AddAttribute("output_dtype", unsigned_output ? int(ONNX_NAMESPACE::TensorProto_DataType_UINT8) :
                                                            int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
    quantize.AddAttribute("saturate", 1);
    quantize.AddAttribute("block_size", 0);
    // The data is runtime-bound and Q has no adjacent DQ that could collapse.
    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers);
    ASSERT_EQ(output.size(), 1u);
    ExpectTensorNear(output.at("y"), test.output, shape, expected, 0);
}

std::vector<QuantizeCase> QuantizeFastCases() {
    const Dims                compact{ 2, 7, 31 };
    std::vector<QuantizeCase> cases;
    for (const auto input : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const auto output : { core::dtype::kInt8, core::dtype::kUInt8 }) {
            for (const auto axis : { -2, -1, 1 }) {
                cases.push_back({ input, output, axis, compact });
            }
        }
    }
    return cases;
}

std::vector<QuantizeCase> QuantizeFullCases() {
    const Dims large{ 2, 32, 67 };
    return {
        { core::dtype::kFloat32, core::dtype::kInt8,  -2, large },
        { core::dtype::kFloat16, core::dtype::kInt8,  -1, large },
        { core::dtype::kFloat32, core::dtype::kUInt8, 1,  large },
        { core::dtype::kFloat16, core::dtype::kUInt8, -2, large },
    };
}

std::string FormatQuantizeCaseName(const ::testing::TestParamInfo<QuantizeCase> & info) {
    const auto & test = info.param;
    return core::DTypeName(test.input) + "_to_" + core::DTypeName(test.output) + "_" +
           (test.axis == -2 ? "PerTensor" :
            test.axis == -1 ? "LastAxis" :
                              "MiddleAxis") +
           "_" + std::to_string(test.shape[0]) + "x" + std::to_string(test.shape[1]) + "x" +
           std::to_string(test.shape[2]);
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorQuantizeLinear,
                         ::testing::ValuesIn(QuantizeFastCases()),
                         FormatQuantizeCaseName);
INSTANTIATE_TEST_SUITE_P(Full,
                         OperatorQuantizeLinear,
                         ::testing::ValuesIn(QuantizeFullCases()),
                         FormatQuantizeCaseName);

TEST(OperatorQuantizeLinearPrecision, DividesInDeclaredTypeBeforeRoundingEvenAfterPointwiseFusion) {
    const Dims shape{ 1, 1, 67 };
    // The first value is half-divide 2.5 -> 2 but float-divide 2.50061 -> 3.
    // The second scale has an FP32 reciprocal/divide disagreement at -28.5.
    for (const auto real : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        for (const int precision : { 0, int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16),
                                     int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT) }) {
            for (const int version : { 19, 21, 23 }) {
                // Before ONNX23, data and scale share a type and there is no precision override.
                if (version < 23 && (real != core::dtype::kFloat16 || precision != 0)) {
                    continue;
                }
                for (const int producer : { 0, 1, 2 }) {  // standalone, Relu, Add
                    SCOPED_TRACE(::testing::Message()
                                 << version << ":" << core::DTypeName(real) << ":" << precision << ":" << producer);
                    const bool   half        = precision != ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
                    const auto   scale_dtype = half ? core::dtype::kFloat16 : core::dtype::kFloat32;
                    const double scale       = Values(MakeTensor(scale_dtype, {}, { half ? .1 : .912125289440155 }))[0];
                    GraphBuilder builder("quantize_division");
                    TensorMap    initializers, inputs;
                    builder.AddOutput("y", shape, core::dtype::kInt8);
                    AddInitializer(builder, initializers, "ys", scale_dtype, {}, { scale });
                    AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { 3 });
                    std::string         value = "x";
                    std::vector<double> reference(core::ShapeSize(shape));
                    if (!producer) {
                        for (size_t i = 0; i < reference.size(); ++i) {
                            reference[i] = half ? (i % 2 ? -.25 : .25) : -25.99557113647461;
                        }
                        builder.AddInput("x", shape, real);
                        inputs["x"] = MakeTensor(real, shape, reference);
                        reference   = Values(inputs["x"]);
                    } else {
                        builder.AddInput("x", shape, core::dtype::kInt8);
                        std::vector<double> codes(reference.size());
                        for (size_t i = 0; i < codes.size(); ++i) {
                            codes[i] = int(i % 19) - 9;
                        }
                        inputs["x"] = MakeTensor(core::dtype::kInt8, shape, codes);
                        AddInitializer(builder, initializers, "xs", real, {}, { .25 });
                        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { 0 });
                        builder.AddTensor("decoded", shape, real);
                        builder.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
                        builder.AddTensor("real", shape, real);
                        builder.AddNode("pointwise", producer == 1 ? "Relu" : "Add",
                                        producer == 1 ? std::vector<std::string>{ "decoded" } :
                                                        std::vector<std::string>{ "decoded", "decoded" },
                                        { "real" });
                        for (size_t i = 0; i < codes.size(); ++i) {
                            reference[i] = producer == 1 ? std::max(0., codes[i] * .25) : codes[i] * .5;
                        }
                        reference = Values(MakeTensor(real, shape, reference));
                        value     = "real";
                    }
                    auto & q = builder.AddNode("q", "QuantizeLinear", { value, "ys", "yz" }, { "y" });
                    q.SetSinceVersion(version);
                    if (version >= 23) {
                        q.AddAttribute("precision", precision);
                    }
                    for (auto & x : reference) {
                        if (half) {
                            x = Values(MakeTensor(core::dtype::kFloat16, {}, { x }))[0];
                            x = Values(MakeTensor(core::dtype::kFloat16, {}, { x / scale }))[0];
                        } else {
                            x = static_cast<float>(x) / static_cast<float>(scale);
                        }
                        x = std::clamp(std::nearbyint(x) + 3, -128., 127.);
                    }
                    const auto outputs = RunGraph(builder.Build(), inputs, initializers, 3,
                                                  producer == 1 ? "unary_int8" :
                                                  producer == 2 ? "binary_int8" :
                                                                  "quantize");
                    ExpectTensorNear(outputs.at("y"), core::dtype::kInt8, shape, reference, 0);
                }
            }
        }
    }
}

// =============================================================================
// DequantizeLinear
// =============================================================================

TEST(DequantizeDispatch, UInt8ToHalfUsesAvailableKernel) {
    namespace be = cinn::backends;
    namespace sk = mlir::speir::spekernel;
    using operator_impl::detail::SelectDequantize2D;
    SpineArchInfoDef info{};
    info.fields.core_ext_info.fields.rvv = 1;
    const int u8 = int(be::SpeKernelDType::kUInt8), f16 = int(be::SpeKernelDType::kFloat16);
    EXPECT_EQ(be::SelectSpeDequantize2DNs({ info.value, be::kSpeKernelRvv }, u8, f16).arch, be::SpeKernelArch::kRvv);
    EXPECT_EQ(be::SelectSpeDequantize2DNs({ info.value, 0 }, u8, f16).arch, be::SpeKernelArch::kScalar);
    EXPECT_THROW(be::SelectSpeDequantize2DNs({ info.value, be::kSpeKernelRvv }, int(be::SpeKernelDType::kInt16), f16),
                 std::invalid_argument);

    const auto scalar = &sk::scalar::spe_dequantize_2d<uint8_t, _spe_fp16_>;
    EXPECT_EQ(SelectDequantize2D(0, core::dtype::kUInt8, core::dtype::kFloat16), scalar);
    const auto kernel = SelectDequantize2D(info.value, core::dtype::kUInt8, core::dtype::kFloat16);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel != scalar, (be::NativeSpeKernelCapabilities() & be::kSpeKernelRvv) != 0);

    // Include all unsigned codes, a partial final vector, and untouched row gaps.
    constexpr int                            rows = 2, cols = 257, in_pitch = 263, out_pitch = 269;
    constexpr int                            zp    = 159;
    constexpr float                          scale = .037f;
    std::array<uint8_t, rows * in_pitch>     input{};
    std::array<_spe_fp16_, rows * out_pitch> actual;
    actual.fill(_spe_fp16_(-99));
    auto expected = actual;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const auto code                 = static_cast<uint8_t>(c + 43 * r);
            input[3 + r * in_pitch + c]     = code;
            expected[5 + r * out_pitch + c] = _spe_fp16_((int(code) - zp) * scale);
        }
    }
    kernel(input.data(), 3, in_pitch, actual.data(), 5 * sizeof(_spe_fp16_), out_pitch * sizeof(_spe_fp16_), rows, cols,
           scale, zp);
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_EQ(float(actual[i]), float(expected[i])) << i;
    }
}

struct DequantizeCase {
    DType input, output;
    int   axis;  // -2 denotes scalar encoding; -1 is a real negative ONNX axis.
    Dims  shape;
    DType scale_dtype;
};

class OperatorDequantizeLinear : public ::testing::TestWithParam<DequantizeCase> {};

TEST_P(OperatorDequantizeLinear, PreservesDeclaredPrecisionAndAxisEncodingThroughExecutor) {
    const auto                test           = GetParam();
    const auto &              shape          = test.shape;
    const bool                scalar         = test.axis == -2;
    const int                 axis           = test.axis < 0 ? test.axis + static_cast<int>(shape.size()) : test.axis;
    const int64_t             channels       = scalar ? 1 : shape[axis];
    const int64_t             channel_stride = scalar ? 1 : core::ShapeSize(shape.begin() + axis + 1, shape.end());
    const Dims                encoding_shape = scalar ? Dims{} : Dims{ channels };
    std::vector<double>       scales(channels), zeros(channels);
    const std::vector<double> scale_pattern{ .125, .25, .5, 1 };
    for (int channel = 0; channel < channels; ++channel) {
        scales[channel] = scale_pattern[channel % scale_pattern.size()];
        zeros[channel]  = (test.input == core::dtype::kUInt8 ? 128 : 0) + (scalar ? 3 : channel % 9 - 4);
    }
    std::vector<double> codes;
    switch (core::DTypeKey(test.input)) {
        case core::DTypeKey(core::dtype::kInt8):
            codes = { -128, -127, -81, -33, -7, -1, 0, 1, 3, 7, 31, 63, 95, 126, 127 };
            break;
        case core::DTypeKey(core::dtype::kUInt8):
            codes = { 0, 1, 47, 95, 121, 127, 128, 129, 131, 135, 159, 191, 223, 254, 255 };
            break;
        case core::DTypeKey(core::dtype::kInt16):
            codes = { -32768, -32767, -1025, -257, -128, -1, 0, 1, 127, 255, 1025, 32766, 32767 };
            break;
        case core::DTypeKey(core::dtype::kInt32):
            codes = { -16777215, -65537, -32769, -257, -1, 0, 1, 255, 32768, 65537, 16777215 };
            break;
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported Dequantize test input dtype");
    }
    std::vector<double> values(core::ShapeSize(shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = codes[(i * 7 + i / shape.back()) % codes.size()];
    }
    const auto input    = MakeTensor(test.input, shape, values);
    auto       expected = Values(input);
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto channel = scalar ? size_t{ 0 } : i / channel_stride % channels;
        expected[i]        = (expected[i] - zeros[channel]) * scales[channel];
    }
    expected = Values(MakeTensor(test.output, shape, expected));
    GraphBuilder builder("operator_dequantize_linear");
    TensorMap    initializers;
    builder.AddInput("x", shape, test.input);
    // Cover half scalar/vector scale storage and F32 scales with half results.
    // The result precision is always explicit, independently of scale dtype.
    builder.AddOutput("y", shape, test.output);
    AddInitializer(builder, initializers, "scale", test.scale_dtype, encoding_shape, scales);
    AddInitializer(builder, initializers, "zero", test.input, encoding_shape, zeros);
    auto & dequantize = builder.AddNode("dequantize", "DequantizeLinear", { "x", "scale", "zero" }, { "y" });
    if (!scalar) {
        dequantize.AddAttribute("axis", test.axis);
    }
    dequantize.SetSinceVersion(23);
    dequantize.AddAttribute("output_dtype", test.output == core::dtype::kFloat16 ?
                                                int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) :
                                                int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    dequantize.AddAttribute("block_size", 0);
    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers);
    ASSERT_EQ(output.size(), 1u);
    // Power-of-two scales isolate dtype/axis correctness. The reference has
    // already been rounded to the declared output storage, including INT32 DQ.
    ExpectTensorNear(output.at("y"), test.output, shape, expected, 0);
}

std::vector<DequantizeCase> DequantizeFastCases() {
    const Dims                                 compact{ 2, 7, 31 };
    const std::vector<std::pair<DType, DType>> pairs{
        { core::dtype::kInt8,  core::dtype::kFloat32 },
        { core::dtype::kInt8,  core::dtype::kFloat16 },
        { core::dtype::kUInt8, core::dtype::kFloat32 },
        { core::dtype::kUInt8, core::dtype::kFloat16 },
        { core::dtype::kInt16, core::dtype::kFloat32 },
        { core::dtype::kInt32, core::dtype::kFloat32 },
    };
    std::vector<DequantizeCase> cases;
    for (const auto & [input, output] : pairs) {
        const auto default_scale_dtype =
            output == core::dtype::kFloat16 ? core::dtype::kFloat16 : core::dtype::kFloat32;
        for (const auto axis : { -2, -1, 1 }) {
            cases.push_back({ input, output, axis, compact, default_scale_dtype });
        }
    }
    // Explicitly preserve F32 scalar scales producing F16 output.
    cases.push_back({ core::dtype::kInt8, core::dtype::kFloat16, -2, compact, core::dtype::kFloat32 });
    cases.push_back({ core::dtype::kUInt8, core::dtype::kFloat16, -2, compact, core::dtype::kFloat32 });
    return cases;
}

std::vector<DequantizeCase> DequantizeFullCases() {
    const Dims large{ 2, 32, 67 };
    return {
        { core::dtype::kInt8,  core::dtype::kFloat32, -2, large, core::dtype::kFloat32 },
        { core::dtype::kInt8,  core::dtype::kFloat16, -1, large, core::dtype::kFloat16 },
        { core::dtype::kUInt8, core::dtype::kFloat32, 1,  large, core::dtype::kFloat32 },
        { core::dtype::kUInt8, core::dtype::kFloat16, -2, large, core::dtype::kFloat32 },
        { core::dtype::kInt16, core::dtype::kFloat32, -1, large, core::dtype::kFloat32 },
        { core::dtype::kInt32, core::dtype::kFloat32, 1,  large, core::dtype::kFloat32 },
    };
}

std::string FormatDequantizeCaseName(const ::testing::TestParamInfo<DequantizeCase> & info) {
    const auto & test = info.param;
    return core::DTypeName(test.input) + "_to_" + core::DTypeName(test.output) + "_" +
           (test.axis == -2 ? "PerTensor" :
            test.axis == -1 ? "LastAxis" :
                              "MiddleAxis") +
           "_" + core::DTypeName(test.scale_dtype) + "Scale_" + std::to_string(test.shape[0]) + "x" +
           std::to_string(test.shape[1]) + "x" + std::to_string(test.shape[2]);
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorDequantizeLinear,
                         ::testing::ValuesIn(DequantizeFastCases()),
                         FormatDequantizeCaseName);
INSTANTIATE_TEST_SUITE_P(Full,
                         OperatorDequantizeLinear,
                         ::testing::ValuesIn(DequantizeFullCases()),
                         FormatDequantizeCaseName);

// =============================================================================
// DynamicQuantizeLinear
// =============================================================================

class OperatorDynamicQuantize : public ::testing::TestWithParam<std::pair<DType, DType>> {};

TEST_P(OperatorDynamicQuantize, PublishesAllThreeResultsAndRefreshesEncodingEveryFrame) {
    const auto [input_dtype, dtype] = GetParam();
    GraphBuilder builder("dynamic_quantize");
    builder.AddInput("x", { 3 }, input_dtype);
    builder.AddOutput("y", { 3 }, dtype);
    builder.AddOutput("scale", {}, core::dtype::kFloat32);
    builder.AddOutput("zp", {}, dtype);
    auto & node = builder.AddNode("dynamic_q", "DynamicQuantizeLinear", { "x" }, { "y", "scale", "zp" });
    if (dtype == core::dtype::kInt8) {
        node.AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
    }
    const std::vector<std::vector<double>> values{
        { -3,   0,   5   },
        { 1,    3,   5   },
        { -5,   -3,  -1  },
        { 0,    0,   0   },
        { 0,    0.5, 255 },
        { -128, 1.5, 127 }
    };
    std::vector<TensorMap> frames;
    for (const auto & v : values) {
        frames.push_back({
            { "x", MakeTensor(input_dtype, { 3 }, v) }
        });
    }
    // More workers than elements exercises empty worker participation in the
    // global encoding phases without adding synchronization assertions here.
    const auto actual = RunGraphSequence(builder.Build(), frames, {}, 4);
    const int  qmin = dtype == core::dtype::kInt8 ? -128 : 0, qmax = qmin + 255;
    for (size_t i = 0; i < values.size(); ++i) {
        const float         low       = std::min(0.0, *std::min_element(values[i].begin(), values[i].end()));
        const float         high      = std::max(0.0, *std::max_element(values[i].begin(), values[i].end()));
        const float         scale     = high == low ? 1 : (high - low) / 255;
        const float         inv_scale = static_cast<float>(1.0 / static_cast<double>(scale));
        const auto          zp        = std::nearbyint(std::clamp(-low * inv_scale, 0.0f, 255.0f)) + float(qmin);
        std::vector<double> expected;
        for (double v : values[i]) {
            expected.push_back(std::clamp(std::nearbyint(float(v) * inv_scale) + zp, float(qmin), float(qmax)));
        }
        ExpectTensorNear(actual[i].at("y"), dtype, { 3 }, expected, 0);
        ExpectTensorNear(actual[i].at("scale"), core::dtype::kFloat32, {}, { scale }, 1e-8);
        ExpectTensorNear(actual[i].at("zp"), dtype, {}, { zp }, 0);
    }
}

TEST_P(OperatorDynamicQuantize, FeedsDequantizeLinearAndRefreshesEncodingEveryFrame) {
    const auto [float_dtype, quant_dtype] = GetParam();
    GraphBuilder builder("dynamic_quantize_to_dequantize");
    builder.AddInput("x", { 2, 4 }, float_dtype);
    builder.AddTensor("q", { 2, 4 }, quant_dtype);
    builder.AddTensor("scale", {}, core::dtype::kFloat32);
    builder.AddTensor("zp", {}, quant_dtype);
    builder.AddOutput("y", { 2, 4 }, float_dtype);
    auto & dql = builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q", "scale", "zp" });
    if (quant_dtype == core::dtype::kInt8) {
        dql.AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
    }
    auto & dq = builder.AddNode("dq", "DequantizeLinear", { "q", "scale", "zp" }, { "y" });
    dq.SetSinceVersion(23);
    dq.AddAttribute("output_dtype", float_dtype == core::dtype::kFloat16 ?
                                        int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) :
                                        int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    // TileCompiler does not support dynamic scale/zero-point DQ.
    EXPECT_FALSE(backend::SpineTileCompilerCapability::Support(*graph->GetSpineNode(1), graph.get()));

    const std::vector<std::vector<double>> values{
        { -3.0,  -1.5, 0.0,  0.5,  1.0,  2.0, 4.0, 5.0 },
        { 0.0,   0.0,  0.0,  0.0,  0.0,  0.0, 0.0, 0.0 },
        { -10.0, -4.0, -2.0, -1.0, -0.5, 0.0, 0.0, 0.0 },
    };
    std::vector<TensorMap> frames;
    for (const auto & v : values) {
        frames.push_back({
            { "x", MakeTensor(float_dtype, { 2, 4 }, v) }
        });
    }
    const auto actual = RunGraphSequence(std::move(graph), frames, {}, 2);
    const int  qmin = quant_dtype == core::dtype::kInt8 ? -128 : 0, qmax = qmin + 255;
    for (size_t i = 0; i < values.size(); ++i) {
        const auto          input_vals = Values(frames[i].at("x"));
        const float         low        = std::min(0.0, *std::min_element(input_vals.begin(), input_vals.end()));
        const float         high       = std::max(0.0, *std::max_element(input_vals.begin(), input_vals.end()));
        const float         scale      = high == low ? 1.0f : (high - low) / 255.0f;
        const float         inv_scale  = static_cast<float>(1.0 / static_cast<double>(scale));
        const float         zp         = std::nearbyint(std::clamp(-low * inv_scale, 0.0f, 255.0f)) + float(qmin);
        std::vector<double> expected;
        for (double v : input_vals) {
            const float q = std::clamp(std::nearbyint(float(v) * inv_scale) + zp, float(qmin), float(qmax));
            expected.push_back(double((q - zp) * scale));
        }
        expected = Values(MakeTensor(float_dtype, { 2, 4 }, expected));
        ExpectTensorNear(actual[i].at("y"), float_dtype, { 2, 4 }, expected,
                         float_dtype == core::dtype::kFloat16 ? 1e-2 : 1e-5);
    }
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorDynamicQuantize,
                         ::testing::Values(std::make_pair(core::dtype::kFloat32, core::dtype::kUInt8),
                                           std::make_pair(core::dtype::kFloat32, core::dtype::kInt8),
                                           std::make_pair(core::dtype::kFloat16, core::dtype::kUInt8),
                                           std::make_pair(core::dtype::kFloat16, core::dtype::kInt8)));

TEST(OperatorDynamicQuantize, RuntimeScalarDequantizeAdmissionBoundary) {
    // Default accepts runtime scalar ({} and {1}) scale/zero-point DQ in FP32 and FP16,
    // while still rejecting runtime per-channel DQ and runtime QuantizeLinear.
    for (const Dims scale_shape : { Dims{}, Dims{ 1 } }) {
        for (const DType scale_dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
            SCOPED_TRACE(scale_shape.size());
            GraphBuilder builder("runtime_scalar_dq");
            builder.AddInput("q", { 2, 3 }, core::dtype::kUInt8);
            builder.AddInput("scale", scale_shape, scale_dtype);
            builder.AddInput("zp", scale_shape, core::dtype::kUInt8);
            builder.AddOutput("y", { 2, 3 }, scale_dtype);
            auto & dq = builder.AddNode("dq", "DequantizeLinear", { "q", "scale", "zp" }, { "y" });
            dq.SetSinceVersion(19);
            auto graph = builder.Build();
            EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(dq, *graph));
            EXPECT_FALSE(backend::SpineTileCompilerCapability::Support(dq, graph.get()));

            const auto outputs =
                RunGraph(std::move(graph),
                         {
                             { "q",     MakeTensor(core::dtype::kUInt8, { 2, 3 },    { 126, 128, 130, 132, 136, 140 }) },
                             { "scale", MakeTensor(scale_dtype,         scale_shape, { 0.25 })                         },
                             { "zp",    MakeTensor(core::dtype::kUInt8, scale_shape, { 128 })                          },
            },
                         {}, 2);
            ExpectTensorNear(outputs.at("y"), scale_dtype, { 2, 3 }, { -0.5, 0.0, 0.5, 1.0, 2.0, 3.0 }, 0);
        }
    }

    // Runtime per-channel DQ must remain rejected.
    {
        GraphBuilder builder("runtime_per_channel_dq");
        builder.AddInput("q", { 2, 4 }, core::dtype::kInt8);
        builder.AddInput("scale", { 4 }, core::dtype::kFloat32);
        builder.AddInput("zp", { 4 }, core::dtype::kInt8);
        builder.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        auto & dq = builder.AddNode("dq", "DequantizeLinear", { "q", "scale", "zp" }, { "y" });
        dq.AddAttribute("axis", 1);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(dq, *graph));
    }

    // Runtime QuantizeLinear must remain rejected.
    {
        GraphBuilder builder("runtime_q");
        builder.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        builder.AddInput("scale", {}, core::dtype::kFloat32);
        builder.AddInput("zp", {}, core::dtype::kInt8);
        builder.AddOutput("q", { 2, 4 }, core::dtype::kInt8);
        auto & q     = builder.AddNode("q", "QuantizeLinear", { "x", "scale", "zp" }, { "q" });
        auto   graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(q, *graph));
    }
}

TEST(OperatorDynamicQuantize, ResidualBranchWithLargeKMatMulIntegerMatchesReference) {
    // Mirrors residual activation quantization: a single UINT8 DynamicQuantizeLinear
    // feeds both DequantizeLinear -> Sub (residual) and a large-K MatMulInteger -> Cast -> Mul chain.
    constexpr int64_t M = 2, K = 768, N = 4;
    GraphBuilder      builder("laya_residual_dynq_dq_mmi");
    TensorMap         initializers;
    builder.AddInput("x", { M, K }, core::dtype::kFloat32);
    builder.AddTensor("q", { M, K }, core::dtype::kUInt8);
    builder.AddTensor("a_scale", {}, core::dtype::kFloat32);
    builder.AddTensor("a_zp", {}, core::dtype::kUInt8);
    builder.AddTensor("dq", { M, K }, core::dtype::kFloat32);
    builder.AddOutput("residual", { M, K }, core::dtype::kFloat32);

    std::vector<double> x_vals(M * K);
    for (int64_t i = 0; i < M * K; ++i) {
        x_vals[i] = double(((i * 17) % 41) - 20) * 0.125;
    }
    std::vector<double> w_vals(K * N);
    for (int64_t i = 0; i < K * N; ++i) {
        w_vals[i] = double(((i * 13) % 11) - 5);
    }
    const std::vector<double> w_scales{ 0.0625, 0.125, 0.25, 0.5 };
    AddInitializer(builder, initializers, "w_i8", core::dtype::kInt8, { K, N }, w_vals);
    AddInitializer(builder, initializers, "w_scale", core::dtype::kFloat32, { N }, w_scales);
    builder.AddTensor("mm_i32", { M, N }, core::dtype::kInt32);
    builder.AddTensor("mm_f32", { M, N }, core::dtype::kFloat32);
    builder.AddTensor("comb_scale", { N }, core::dtype::kFloat32);
    builder.AddOutput("proj", { M, N }, core::dtype::kFloat32);

    builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q", "a_scale", "a_zp" }).SetSinceVersion(11);
    builder.AddNode("dq_node", "DequantizeLinear", { "q", "a_scale", "a_zp" }, { "dq" }).SetSinceVersion(13);
    builder.AddNode("sub_res", "Sub", { "x", "dq" }, { "residual" }).SetSinceVersion(13);
    builder.AddNode("mmi", "MatMulInteger", { "q", "w_i8", "a_zp" }, { "mm_i32" }).SetSinceVersion(10);
    auto & cast = builder.AddNode("cast_mm", "Cast", { "mm_i32" }, { "mm_f32" });
    cast.SetSinceVersion(13);
    cast.AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    builder.AddNode("mul_s", "Mul", { "a_scale", "w_scale" }, { "comb_scale" }).SetSinceVersion(13);
    builder.AddNode("mul_out", "Mul", { "mm_f32", "comb_scale" }, { "proj" }).SetSinceVersion(13);

    auto graph = builder.Build();
    AttachInitializers(*graph, initializers);
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

    const auto outputs = RunGraph(std::move(graph),
                                  {
                                      { "x", MakeTensor(core::dtype::kFloat32, { M, K }, x_vals) }
    },
                                  {}, 2);

    // Compute exact reference from UINT8 DynamicQuantizeLinear formula using
    // the reciprocal-multiply quantization contract (vfmul.vf).
    const float         low       = std::min(0.0, *std::min_element(x_vals.begin(), x_vals.end()));
    const float         high      = std::max(0.0, *std::max_element(x_vals.begin(), x_vals.end()));
    const float         scale     = high == low ? 1.0f : (high - low) / 255.0f;
    const float         inv_scale = static_cast<float>(1.0 / static_cast<double>(scale));
    const int           zp        = static_cast<int>(std::nearbyint(std::clamp(-low * inv_scale, 0.0f, 255.0f)));
    std::vector<int>    q_vals(M * K);
    std::vector<double> expected_res(M * K);
    for (int64_t i = 0; i < M * K; ++i) {
        q_vals[i]       = static_cast<int>(std::clamp(std::nearbyint(float(x_vals[i]) * inv_scale) + zp, 0.0f, 255.0f));
        expected_res[i] = double(float(x_vals[i]) - float(q_vals[i] - zp) * scale);
    }
    std::vector<double> expected_proj(M * N, 0.0);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (int64_t k = 0; k < K; ++k) {
                acc += (q_vals[m * K + k] - zp) * static_cast<int32_t>(w_vals[k * N + n]);
            }
            expected_proj[m * N + n] = double(float(acc) * (scale * float(w_scales[n])));
        }
    }
    ExpectTensorNear(outputs.at("residual"), core::dtype::kFloat32, { M, K }, expected_res, 1e-5);
    ExpectTensorNear(outputs.at("proj"), core::dtype::kFloat32, { M, N }, expected_proj, 1e-4, 1e-5);
}

TEST(OperatorDynamicQuantize, DynamicUInt8DequantizeBeforeSignedInt8QuantizeDoesNotCrashQdqFusion) {
    GraphBuilder builder("dynq_u8_dq_relu_q_i8");
    TensorMap    initializers;
    builder.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
    builder.AddTensor("q_u8", { 2, 4 }, core::dtype::kUInt8);
    builder.AddTensor("a_scale", {}, core::dtype::kFloat32);
    builder.AddTensor("a_zp", {}, core::dtype::kUInt8);
    builder.AddTensor("dq", { 2, 4 }, core::dtype::kFloat32);
    builder.AddTensor("relu_y", { 2, 4 }, core::dtype::kFloat32);
    AddInitializer(builder, initializers, "out_scale", core::dtype::kFloat32, {}, { 0.125 });
    AddInitializer(builder, initializers, "out_zp", core::dtype::kInt8, {}, { 0 });
    builder.AddOutput("y_i8", { 2, 4 }, core::dtype::kInt8);

    builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q_u8", "a_scale", "a_zp" }).SetSinceVersion(11);
    builder.AddNode("dq", "DequantizeLinear", { "q_u8", "a_scale", "a_zp" }, { "dq" }).SetSinceVersion(13);
    builder.AddNode("relu", "Relu", { "dq" }, { "relu_y" }).SetSinceVersion(13);
    builder.AddNode("q_out", "QuantizeLinear", { "relu_y", "out_scale", "out_zp" }, { "y_i8" }).SetSinceVersion(13);

    const std::vector<double> x_vals{ -4.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0 };
    const auto                outputs = RunGraph(builder.Build(),
                                                 {
                                      { "x", MakeTensor(core::dtype::kFloat32, { 2, 4 }, x_vals) }
    },
                                                 initializers, 2);

    const float         scale     = (4.0f - (-4.0f)) / 255.0f;
    const float         inv_scale = static_cast<float>(1.0 / static_cast<double>(scale));
    const float         zp        = std::nearbyint(std::clamp(4.0f * inv_scale, 0.0f, 255.0f));
    std::vector<double> expected;
    for (double v : x_vals) {
        const float q    = std::clamp(std::nearbyint(float(v) * inv_scale) + zp, 0.0f, 255.0f);
        const float dq_v = std::max(0.0f, (q - zp) * scale);
        expected.push_back(std::clamp(std::nearbyint(dq_v / 0.125f), -128.0f, 127.0f));
    }
    ExpectTensorNear(outputs.at("y_i8"), core::dtype::kInt8, { 2, 4 }, expected, 0);
}

TEST(OperatorDynamicQuantize, ReciprocalZeroPointMatchesElementQuantizationAndHandlesEdgeCases) {
    // Symmetric range [-24.625, +24.625]: exact division -low/scale = 127.5 rounds to 128,
    // whereas -low * inv_scale = 127.499992 rounds to 127, matching low * inv_scale = -127
    // so the minimum endpoint maps consistently to qmin (-128 for INT8 / 0 for UINT8).
    for (const DType quant_dtype : { core::dtype::kUInt8, core::dtype::kInt8 }) {
        SCOPED_TRACE(quant_dtype == core::dtype::kInt8 ? "int8" : "uint8");
        GraphBuilder builder("dql_symmetric_tie_and_const");
        builder.AddInput("x", { 4 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 4 }, quant_dtype);
        builder.AddOutput("scale", {}, core::dtype::kFloat32);
        builder.AddOutput("zp", {}, quant_dtype);
        auto & dql = builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "y", "scale", "zp" });
        if (quant_dtype == core::dtype::kInt8) {
            dql.AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
        }
        const std::vector<std::vector<double>> frames_data{
            { -24.625, -12.3125, 0.0,  24.625 },
            { -0.0,    -0.0,     -0.0, -0.0   },
            { 5.0,     5.0,      5.0,  5.0    },
        };
        std::vector<TensorMap> frames;
        for (const auto & v : frames_data) {
            frames.push_back({
                { "x", MakeTensor(core::dtype::kFloat32, { 4 }, v) }
            });
        }
        const auto actual = RunGraphSequence(builder.Build(), frames, {}, 2);
        const int  qmin   = quant_dtype == core::dtype::kInt8 ? -128 : 0;
        const int  qmax   = qmin + 255;
        for (size_t f = 0; f < frames_data.size(); ++f) {
            const float         low   = std::min(0.0, *std::min_element(frames_data[f].begin(), frames_data[f].end()));
            const float         high  = std::max(0.0, *std::max_element(frames_data[f].begin(), frames_data[f].end()));
            const float         scale = high == low ? 1.0f : (high - low) / 255.0f;
            const float         inv_scale = static_cast<float>(1.0 / static_cast<double>(scale));
            const float         zp        = std::nearbyint(std::clamp(-low * inv_scale, 0.0f, 255.0f)) + float(qmin);
            std::vector<double> expected;
            for (double v : frames_data[f]) {
                expected.push_back(std::clamp(std::nearbyint(float(v) * inv_scale) + zp, float(qmin), float(qmax)));
            }
            if (f == 0) {
                // Verify minimum endpoint maps directly to qmin.
                EXPECT_DOUBLE_EQ(expected[0], double(qmin));
            }
            ExpectTensorNear(actual[f].at("y"), quant_dtype, { 4 }, expected, 0);
            ExpectTensorNear(actual[f].at("scale"), core::dtype::kFloat32, {}, { scale }, 1e-8);
            ExpectTensorNear(actual[f].at("zp"), quant_dtype, {}, { zp }, 0);
        }
    }

    // Exercise odd RVV tail lengths (1, 7, 17, 65).
    for (const int64_t len : { 1, 7, 17, 65 }) {
        SCOPED_TRACE(len);
        GraphBuilder builder("dql_odd_len");
        builder.AddInput("x", { len }, core::dtype::kFloat32);
        builder.AddOutput("y", { len }, core::dtype::kInt8);
        builder.AddOutput("scale", {}, core::dtype::kFloat32);
        builder.AddOutput("zp", {}, core::dtype::kInt8);
        auto & dql = builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "y", "scale", "zp" });
        dql.AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
        std::vector<double> vals(static_cast<size_t>(len));
        for (int64_t i = 0; i < len; ++i) {
            vals[static_cast<size_t>(i)] = double((i % 19) - 9) * 0.375;
        }
        const auto          actual = RunGraph(builder.Build(),
                                              {
                                         { "x", MakeTensor(core::dtype::kFloat32, { len }, vals) }
        },
                                              {}, 2);
        const float         low    = std::min(0.0, *std::min_element(vals.begin(), vals.end()));
        const float         high   = std::max(0.0, *std::max_element(vals.begin(), vals.end()));
        const float         scale  = high == low ? 1.0f : (high - low) / 255.0f;
        const float         inv_s  = static_cast<float>(1.0 / static_cast<double>(scale));
        const float         zp     = std::nearbyint(std::clamp(-low * inv_s, 0.0f, 255.0f)) - 128.0f;
        std::vector<double> expected;
        expected.reserve(static_cast<size_t>(len));
        for (double v : vals) {
            expected.push_back(std::clamp(std::nearbyint(float(v) * inv_s) + zp, -128.0f, 127.0f));
        }
        ExpectTensorNear(actual.at("y"), core::dtype::kInt8, { len }, expected, 0);
        ExpectTensorNear(actual.at("zp"), core::dtype::kInt8, {}, { zp }, 0);
    }

    // Subnormal scale whose reciprocal overflows FP32 must throw rather than emit Inf/NaN.
    {
        GraphBuilder builder("dql_subnormal_scale_overflow");
        builder.AddInput("x", { 2 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2 }, core::dtype::kUInt8);
        builder.AddOutput("scale", {}, core::dtype::kFloat32);
        builder.AddOutput("zp", {}, core::dtype::kUInt8);
        builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "y", "scale", "zp" });
        const TensorMap frame{
            { "x", MakeTensor(core::dtype::kFloat32, { 2 }, { 0.0, double(std::numeric_limits<float>::min()) }) }
        };
        EXPECT_THROW(RunGraph(builder.Build(), frame, {}, 1), std::exception);
    }
}
}  // namespace
}  // namespace spacemit::test
