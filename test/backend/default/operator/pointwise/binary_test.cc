// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/native_kernel.h"
#include "backend/default/operator_manager.h"
#include "backend/default/spine_default_capability.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/spine_executor_factory.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "operator_test_utils.h"
#include "pir_item_fixture.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
constexpr double kLhsScale = 1.0 / 16, kRhsScale = 1.0 / 8, kOutputScale = 1.0 / 16;
constexpr int    kLhsZero = 3, kRhsZero = -5;

enum class Geometry { SameShape, RightBroadcast, LeftScalar, Multidirectional, RightScalar };

struct BinaryCase {
    std::string op;
    Precision   precision;
    Geometry    geometry;
    Dims        shape;
    bool        half_qdq{ false };
};

const char * GeometryName(Geometry geometry) {
    switch (geometry) {
        case Geometry::SameShape:
            return "SameShape";
        case Geometry::RightBroadcast:
            return "RightBroadcast";
        case Geometry::LeftScalar:
            return "LeftScalar";
        case Geometry::Multidirectional:
            return "Multidirectional";
        case Geometry::RightScalar:
            return "RightScalar";
    }
    SPINE_THROW_INVALID_ARGUMENT("invalid binary test geometry");
}

template <typename T> Tensor MakeTypedTensor(DType dtype, const Dims & shape, const std::vector<T> & values) {
    Tensor t{ dtype, shape, std::vector<uint8_t>(values.size() * sizeof(T)) };
    if (!values.empty()) {
        std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    }
    return t;
}

template <typename T> std::vector<T> ReadTypedTensor(const Tensor & t) {
    const size_t   count = t.bytes.size() / sizeof(T);
    std::vector<T> out(count);
    if (count > 0) {
        std::memcpy(out.data(), t.bytes.data(), t.bytes.size());
    }
    return out;
}

std::vector<double> BinaryInputs(const std::string & op, const Dims & shape, bool rhs) {
    std::vector<double> pattern = rhs ? std::vector<double>{ -1.5, -1, -.75, -.25, .5, .75, 1.5, 2 } :
                                        std::vector<double>{ -2, -1.5, -1, -.5, .25, .75, 1.25, 2 };
    if (op == "Pow") {
        pattern = rhs ? std::vector<double>{ -1.5, -1, -.5, .5, 1, 1.5, 2 } :
                        std::vector<double>{ .5, .75, 1, 1.25, 1.5, 1.75, 2 };
    } else if (op == "PRelu" && rhs) {
        pattern = { -.5, .125, .25, .5, .75, 1, 1.25 };
    }
    std::vector<double> values(core::ShapeSize(shape));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = pattern[(i * 3 + (rhs ? 1 : 0)) % pattern.size()];
    }
    return values;
}

// Convert one output coordinate to a source coordinate using the ONNX trailing
// broadcast rule, independently of the production stride/scheduling helpers.
size_t BroadcastIndex(size_t flat, const Dims & output, const Dims & input) {
    size_t index = 0, stride = 1;
    for (size_t axis = output.size(); axis > 0; --axis) {
        const auto coordinate = flat % static_cast<size_t>(output[axis - 1]);
        flat /= output[axis - 1];
        if (axis > output.size() - input.size()) {
            const auto extent = input[axis - 1 - (output.size() - input.size())];
            if (extent != 1) {
                index += coordinate * stride;
            }
            stride *= extent;
        }
    }
    return index;
}

size_t BroadcastCoordsIndex(const Dims & out_coords, const Dims & in_shape) {
    const size_t offset = out_coords.size() - in_shape.size();
    size_t       flat   = 0;
    for (size_t i = 0; i < in_shape.size(); ++i) {
        const int64_t coord = in_shape[i] == 1 ? 0 : out_coords[offset + i];
        flat                = flat * static_cast<size_t>(in_shape[i]) + static_cast<size_t>(coord);
    }
    return flat;
}

std::vector<Dims> EnumerateCoords(const Dims & shape) {
    const int64_t     total = core::ShapeSize(shape);
    std::vector<Dims> coords(static_cast<size_t>(total), Dims(shape.size(), 0));
    for (int64_t idx = 0; idx < total; ++idx) {
        int64_t rem = idx;
        for (size_t axis = shape.size(); axis-- > 0;) {
            coords[static_cast<size_t>(idx)][axis] = rem % shape[axis];
            rem /= shape[axis];
        }
    }
    return coords;
}

double BinaryReference(const std::string & op, double lhs, double rhs) {
    if (op == "Add") {
        return lhs + rhs;
    }
    if (op == "Sub") {
        return lhs - rhs;
    }
    if (op == "Mul") {
        return lhs * rhs;
    }
    if (op == "Div") {
        return lhs / rhs;
    }
    if (op == "Pow") {
        return std::pow(lhs, rhs);
    }
    if (op == "PRelu") {
        return lhs >= 0 ? lhs : lhs * rhs;
    }
    SPINE_THROW_INVALID_ARGUMENT("missing binary test reference: {}", op);
}

class OperatorBinary : public ::testing::TestWithParam<BinaryCase> {};

TEST_P(OperatorBinary, PreservesBroadcastAndOperandOrderThroughExecutor) {
    const auto   test         = GetParam();
    const bool   quantized    = test.precision == Precision::StaticInt8;
    // Exercise asymmetric output encodings through the existing geometry matrix.
    const int    output_zero  = !quantized ? 0 : test.geometry == Geometry::SameShape ? -128 : 7;
    const auto   dtype        = StorageType(test.precision);
    const auto   real_dtype   = quantized ? (test.half_qdq ? core::dtype::kFloat16 : core::dtype::kFloat32) : dtype;
    const double lhs_scale    = test.half_qdq ? Values(MakeTensor(core::dtype::kFloat16, {}, { .1 }))[0] : kLhsScale;
    const double rhs_scale    = test.half_qdq ? Values(MakeTensor(core::dtype::kFloat16, {}, { .2 }))[0] : kRhsScale;
    const auto & output_shape = test.shape;
    Dims         lhs_shape = output_shape, rhs_shape = output_shape;
    if (test.geometry == Geometry::RightBroadcast) {
        rhs_shape = { output_shape.back() };
    }
    if (test.geometry == Geometry::LeftScalar) {
        lhs_shape = {};
    }
    if (test.geometry == Geometry::RightScalar) {
        rhs_shape = {};
    }
    if (test.geometry == Geometry::Multidirectional) {
        lhs_shape = { output_shape[0], 1, output_shape[2] };
        rhs_shape = { 1, output_shape[1], 1 };
    }
    // An initializer RHS exercises preparation ownership; the other geometries
    // keep both operands runtime-bound. PRelu never expands its data operand.
    const bool constant_rhs =
        !test.half_qdq && (test.geometry == Geometry::RightBroadcast || test.geometry == Geometry::RightScalar);
    GraphBuilder builder("binary_" + test.op);
    TensorMap    inputs, initializers;
    builder.AddInput("a", lhs_shape, dtype);
    builder.AddOutput("y", output_shape, dtype);
    auto lhs = BinaryInputs(test.op, lhs_shape, false);
    auto rhs = BinaryInputs(test.op, rhs_shape, true);
    if (quantized) {
        for (auto & value : lhs) {
            value = std::nearbyint(value / lhs_scale) + kLhsZero;
        }
        for (auto & value : rhs) {
            value = std::nearbyint(value / rhs_scale) + kRhsZero;
        }
    }
    inputs.emplace("a", MakeTensor(dtype, lhs_shape, lhs));
    lhs = Values(inputs.at("a"));
    if (constant_rhs) {
        AddInitializer(builder, initializers, "b", dtype, rhs_shape, rhs);
        rhs = Values(initializers.at("b"));
    } else {
        builder.AddInput("b", rhs_shape, dtype);
        inputs.emplace("b", MakeTensor(dtype, rhs_shape, rhs));
        rhs = Values(inputs.at("b"));
    }

    std::string lhs_name = "a", rhs_name = "b", result = "y";
    if (quantized) {
        AddInitializer(builder, initializers, "as", real_dtype, { 1 }, { lhs_scale });
        AddInitializer(builder, initializers, "az", core::dtype::kInt8, { 1 }, { kLhsZero });
        AddInitializer(builder, initializers, "bs", real_dtype, { 1 }, { rhs_scale });
        AddInitializer(builder, initializers, "bz", core::dtype::kInt8, { 1 }, { kRhsZero });
        AddInitializer(builder, initializers, "ys", real_dtype, { 1 }, { kOutputScale });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, { 1 }, { output_zero });
        builder.AddTensor("a_real", lhs_shape, real_dtype);
        builder.AddTensor("b_real", rhs_shape, real_dtype);
        builder.AddTensor("y_real", output_shape, real_dtype);
        builder.AddNode("lhs_dq", "DequantizeLinear", { "a", "as", "az" }, { "a_real" });
        builder.AddNode("rhs_dq", "DequantizeLinear", { "b", "bs", "bz" }, { "b_real" });
        lhs_name = "a_real";
        rhs_name = "b_real";
        result   = "y_real";
        for (auto & value : lhs) {
            value = (value - kLhsZero) * lhs_scale;
        }
        for (auto & value : rhs) {
            value = (value - kRhsZero) * rhs_scale;
        }
    }
    if (test.half_qdq) {
        lhs = Values(MakeTensor(real_dtype, lhs_shape, lhs));
        rhs = Values(MakeTensor(real_dtype, rhs_shape, rhs));
    }
    builder.AddNode("binary", test.op, { lhs_name, rhs_name }, { result });
    if (quantized) {
        auto & q = builder.AddNode("output_q", "QuantizeLinear", { result, "ys", "yz" }, { "y" });
        if (test.half_qdq) {
            q.SetSinceVersion(23);
        }
    }

    std::vector<double> expected(core::ShapeSize(output_shape));
    for (size_t i = 0; i < expected.size(); ++i) {
        auto value = BinaryReference(test.op, lhs[BroadcastIndex(i, output_shape, lhs_shape)],
                                     rhs[BroadcastIndex(i, output_shape, rhs_shape)]);
        if (test.half_qdq) {
            value = Values(MakeTensor(real_dtype, {}, { value }))[0];
        }
        if (quantized) {
            auto normalized = value / kOutputScale;
            if (test.half_qdq) {
                normalized = Values(MakeTensor(real_dtype, {}, { normalized }))[0];
            }
            value = std::clamp(std::nearbyint(normalized) + output_zero, -128.0, 127.0);
        }
        expected[i] = value;
    }
    if (!quantized) {
        expected = Values(MakeTensor(dtype, output_shape, expected));
    }
    const auto output = RunGraph(builder.Build(), inputs, initializers, 3, test.half_qdq ? "binary_int8" : "");
    ASSERT_EQ(output.size(), 1u);
    const double atol = quantized ? 1.0 : test.precision == Precision::F16 ? 2e-3 : 2e-5;
    const double rtol = quantized ? 0.0 : test.precision == Precision::F16 ? 2e-3 : 2e-5;
    // Keep the existing one-code allowance for fixed-point INT8 rounding.
    ExpectTensorNear(output.at("y"), dtype, output_shape, expected, atol, rtol);
}

std::vector<BinaryCase> BinaryFastCases() {
    const Dims              compact{ 2, 5, 19 };
    std::vector<BinaryCase> cases;
    const auto              add_triad = [&](const char * op, std::initializer_list<Geometry> geoms) {
        for (const auto geometry : geoms) {
            for (const auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
                cases.push_back({ op, precision, geometry, compact, false });
            }
        }
    };
    add_triad("Add",
              { Geometry::SameShape, Geometry::RightBroadcast, Geometry::LeftScalar, Geometry::Multidirectional });
    add_triad("Sub", { Geometry::SameShape, Geometry::RightBroadcast, Geometry::LeftScalar, Geometry::Multidirectional,
                       Geometry::RightScalar });
    add_triad("Mul", { Geometry::SameShape, Geometry::Multidirectional });
    add_triad("Div", { Geometry::SameShape, Geometry::RightScalar });
    add_triad("Pow", { Geometry::SameShape, Geometry::RightBroadcast });
    add_triad("PRelu", { Geometry::SameShape, Geometry::RightBroadcast });
    // F16-compute QDQ across all 6 binary ops and all 5 geometries.
    cases.push_back({ "Add", Precision::StaticInt8, Geometry::SameShape, compact, true });
    cases.push_back({ "Sub", Precision::StaticInt8, Geometry::RightScalar, compact, true });
    cases.push_back({ "Mul", Precision::StaticInt8, Geometry::Multidirectional, compact, true });
    cases.push_back({ "Div", Precision::StaticInt8, Geometry::LeftScalar, compact, true });
    cases.push_back({ "Pow", Precision::StaticInt8, Geometry::RightBroadcast, compact, true });
    cases.push_back({ "PRelu", Precision::StaticInt8, Geometry::RightScalar, compact, true });
    return cases;
}

std::vector<BinaryCase> BinaryFullCases() {
    const Dims              large{ 2, 32, 67 };
    std::vector<BinaryCase> cases;
    const auto              add_triad = [&](const char * op, std::initializer_list<Geometry> geoms) {
        for (const auto geometry : geoms) {
            for (const auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
                cases.push_back({ op, precision, geometry, large, false });
            }
        }
    };
    add_triad("Add", { Geometry::SameShape, Geometry::RightBroadcast, Geometry::Multidirectional });
    add_triad("Sub", { Geometry::SameShape, Geometry::LeftScalar, Geometry::RightScalar });
    add_triad("Mul", { Geometry::RightBroadcast, Geometry::LeftScalar });
    add_triad("Div", { Geometry::RightBroadcast, Geometry::LeftScalar, Geometry::Multidirectional });
    add_triad("Pow", { Geometry::LeftScalar, Geometry::Multidirectional, Geometry::RightScalar });
    add_triad("PRelu", { Geometry::RightScalar });
    // Multi-worker large-shape F16-compute QDQ coverage across ops.
    cases.push_back({ "Add", Precision::StaticInt8, Geometry::LeftScalar, large, true });
    cases.push_back({ "Sub", Precision::StaticInt8, Geometry::Multidirectional, large, true });
    cases.push_back({ "Mul", Precision::StaticInt8, Geometry::SameShape, large, true });
    cases.push_back({ "Div", Precision::StaticInt8, Geometry::RightBroadcast, large, true });
    cases.push_back({ "Pow", Precision::StaticInt8, Geometry::Multidirectional, large, true });
    cases.push_back({ "PRelu", Precision::StaticInt8, Geometry::SameShape, large, true });
    return cases;
}

std::string FormatBinaryCaseName(const ::testing::TestParamInfo<BinaryCase> & info) {
    const auto & test = info.param;
    return test.op + "_" + GeometryName(test.geometry) + "_" + PrecisionName(test.precision) +
           (test.half_qdq ? "_F16Compute" : "") + "_" + std::to_string(test.shape[0]) + "x" +
           std::to_string(test.shape[1]) + "x" + std::to_string(test.shape[2]);
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorBinary, ::testing::ValuesIn(BinaryFastCases()), FormatBinaryCaseName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorBinary, ::testing::ValuesIn(BinaryFullCases()), FormatBinaryCaseName);

TEST(OperatorBinaryFp16, BroadcastDivisionMatchesUnsplitRowsAcrossWorkers) {
    // For 5/3, rounding the reciprocal before multiplying differs by one FP16 ULP
    // from direct division. An elementwise tolerance would hide a split row.
    const auto dtype = core::dtype::kFloat16;
    auto       run   = [&](const Dims & shape, const Dims & rhs_shape, int workers) {
        GraphBuilder graph("half_div");
        graph.AddInput("a", shape, dtype);
        graph.AddInput("b", rhs_shape, dtype);
        graph.AddOutput("y", shape, dtype);
        graph.AddNode("divide", "Div", { "a", "b" }, { "y" });
        TensorMap inputs{
                    { "a", MakeTensor(dtype, shape,     std::vector<double>(core::ShapeSize(shape),     5.0)) },
                    { "b", MakeTensor(dtype, rhs_shape, std::vector<double>(core::ShapeSize(rhs_shape), 3.0)) }
        };
        return RunGraph(graph.Build(), inputs, {}, workers, "binary").at("y").bytes;
    };
    for (const Dims & shape : {
             Dims{ 500, 2   },
             Dims{ 3,   3   },
             Dims{ 7,   5   },
             Dims{ 1,   257 }
    }) {
        SCOPED_TRACE(::testing::PrintToString(shape));
        const Dims rhs{ shape[0], 1 };
        const auto reference = run(shape, rhs, 1);
        EXPECT_EQ(run(shape, rhs, 4), reference);
        EXPECT_EQ(run(shape, rhs, 8), reference);
    }
    const Dims same{ 500, 2 };
    EXPECT_EQ(run(same, same, 8), MakeTensor(dtype, same, std::vector<double>(1000, 5.0 / 3.0)).bytes);
}

TEST(OperatorBinaryQdq, PreservesCancellationAndSaturationOutsideNativeScaleRange) {
    const Dims      shape{ 2, 5, 19 };
    constexpr float output_scale = 0x1p-24f;
    constexpr int   output_zero  = 7;
    GraphBuilder    builder("binary_qdq_large_ratio");
    TensorMap       inputs, initializers;
    builder.AddInput("a", shape, core::dtype::kInt8);
    builder.AddInput("b", shape, core::dtype::kInt8);
    builder.AddOutput("y", shape, core::dtype::kInt8);
    AddInitializer(builder, initializers, "as", core::dtype::kFloat32, { 1 }, { 1 });
    AddInitializer(builder, initializers, "az", core::dtype::kInt8, { 1 }, { kLhsZero });
    AddInitializer(builder, initializers, "bs", core::dtype::kFloat32, { 1 }, { 1 });
    AddInitializer(builder, initializers, "bz", core::dtype::kInt8, { 1 }, { kRhsZero });
    AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, { 1 }, { output_scale });
    AddInitializer(builder, initializers, "yz", core::dtype::kInt8, { 1 }, { output_zero });
    for (const auto * name : { "a_real", "b_real", "y_real" }) {
        builder.AddTensor(name, shape, core::dtype::kFloat32);
    }
    builder.AddNode("lhs_decode", "DequantizeLinear", { "a", "as", "az" }, { "a_real" });
    builder.AddNode("rhs_decode", "DequantizeLinear", { "b", "bs", "bz" }, { "b_real" });
    builder.AddNode("add", "Add", { "a_real", "b_real" }, { "y_real" });
    builder.AddNode("encode", "QuantizeLinear", { "y_real", "ys", "yz" }, { "y" });
    const std::array<double, 6> lhs_codes{ 3, 4, 2, 127, -128, 5 };
    const std::array<double, 6> rhs_codes{ -5, -6, -4, 127, -128, -3 };
    std::vector<double>         lhs(core::ShapeSize(shape)), rhs(lhs.size()), expected(lhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
        lhs[i]      = lhs_codes[i % lhs_codes.size()];
        rhs[i]      = rhs_codes[i % rhs_codes.size()];
        expected[i] = std::clamp(std::nearbyint((lhs[i] - kLhsZero + rhs[i] - kRhsZero) / output_scale) + output_zero,
                                 -128.0, 127.0);
    }
    inputs.emplace("a", MakeTensor(core::dtype::kInt8, shape, lhs));
    inputs.emplace("b", MakeTensor(core::dtype::kInt8, shape, rhs));
    const auto output = RunGraph(builder.Build(), inputs, initializers);
    ExpectTensorNear(output.at("y"), core::dtype::kInt8, shape, expected, 0);
}

TEST(OperatorBinaryInt64, SupportsAddSubMulDivBroadcastAndRejectsTileCompiler) {
    using namespace core::dtype;
    for (const std::string op : { "Add", "Sub", "Mul", "Div" }) {
        for (const auto geometry : { Geometry::SameShape, Geometry::RightScalar, Geometry::Multidirectional }) {
            SCOPED_TRACE(op + "_" + GeometryName(geometry));
            const Dims output_shape = { 2, 3, 4 };
            Dims       lhs_shape = output_shape, rhs_shape = output_shape;
            if (geometry == Geometry::RightScalar) {
                rhs_shape = {};
            } else if (geometry == Geometry::Multidirectional) {
                lhs_shape = { 2, 1, 4 };
                rhs_shape = { 1, 3, 1 };
            }
            GraphBuilder builder("binary_i64_" + op);
            TensorMap    inputs, initializers;
            builder.AddInput("a", lhs_shape, kInt64);
            builder.AddOutput("y", output_shape, kInt64);
            const auto make_i64 = [&](const Dims & shape, bool rhs) {
                const auto           count = core::ShapeSize(shape);
                std::vector<int64_t> vals(static_cast<size_t>(count));
                for (size_t i = 0; i < vals.size(); ++i) {
                    const int64_t raw = static_cast<int64_t>((i * 5 + (rhs ? 3 : 1)) % 13) - 6;
                    vals[i]           = (rhs && op == "Div" && raw == 0) ? 2 : raw;
                }
                return std::make_pair(MakeTypedTensor<int64_t>(kInt64, shape, vals), std::move(vals));
            };
            auto [lhs_t, lhs_v] = make_i64(lhs_shape, false);
            auto [rhs_t, rhs_v] = make_i64(rhs_shape, true);
            inputs.emplace("a", std::move(lhs_t));
            if (geometry == Geometry::RightScalar) {
                builder.AddInitializer("b", rhs_shape, kInt64);
                initializers.emplace("b", std::move(rhs_t));
            } else {
                builder.AddInput("b", rhs_shape, kInt64);
                inputs.emplace("b", std::move(rhs_t));
            }
            auto & node  = builder.AddNode("bin", op, { "a", "b" }, { "y" });
            auto   graph = builder.Build();
            EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(node, *graph));
            EXPECT_FALSE(backend::SpineTileCompilerCapability::Support(node));

            const auto out = RunGraph(std::move(graph), inputs, initializers, 3);
            ASSERT_EQ(out.at("y").dtype, kInt64);
            ASSERT_EQ(out.at("y").shape, output_shape);
            const auto * actual = reinterpret_cast<const int64_t *>(out.at("y").bytes.data());
            const size_t total  = static_cast<size_t>(core::ShapeSize(output_shape));
            for (size_t i = 0; i < total; ++i) {
                const int64_t a        = lhs_v[BroadcastIndex(i, output_shape, lhs_shape)];
                const int64_t b        = rhs_v[BroadcastIndex(i, output_shape, rhs_shape)];
                const int64_t expected = op == "Add" ? a + b : op == "Sub" ? a - b : op == "Mul" ? a * b : a / b;
                EXPECT_EQ(actual[i], expected) << "index " << i;
            }
        }
    }
}

template <typename T> void CheckSignedBinary(DType dtype) {
    const T              high = (T{ 1 } << (sizeof(T) == 8 ? 53 : 24)) + 1;
    const Dims           shape{ 2, 5 };
    const std::vector<T> values{ high, -high, -7, 7, 1, -1, 3, -3, high + 2, -high - 2 };
    for (const std::string op : { "Add", "Sub", "Mul", "Div" }) {
        SCOPED_TRACE(op);
        GraphBuilder builder("signed_binary");
        builder.AddInput("a", {}, dtype);
        builder.AddInput("b", shape, dtype);
        builder.AddOutput("y", shape, dtype);
        auto & node  = builder.AddNode("op", op, { "a", "b" }, { "y" });
        auto   graph = builder.Build();
        EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(node, *graph));
        EXPECT_FALSE(backend::SpineTileCompilerCapability::Support(node));
        const T         a = op == "Div" ? high : -3;
        const TensorMap inputs{
            { "a", MakeTypedTensor<T>(dtype, {},    { a })  },
            { "b", MakeTypedTensor<T>(dtype, shape, values) }
        };
        const auto out    = RunGraph(std::move(graph), inputs, {}, 3, "binary");
        const auto actual = ReadTypedTensor<T>(out.at("y"));
        ASSERT_EQ(values.size(), actual.size());
        for (size_t i = 0; i < values.size(); ++i) {
            const T b        = values[i];
            const T expected = op == "Add" ? a + b : op == "Sub" ? a - b : op == "Mul" ? a * b : a / b;
            EXPECT_EQ(expected, actual[i]) << i;
        }
    }

    GraphBuilder builder("signed_div_zero");
    builder.AddInput("a", shape, dtype);
    builder.AddInput("b", shape, dtype);
    builder.AddOutput("y", shape, dtype);
    builder.AddNode("div", "Div", { "a", "b" }, { "y" });
    auto divisors   = values;
    divisors.back() = 0;
    const TensorMap inputs{
        { "a", MakeTypedTensor<T>(dtype, shape, values)   },
        { "b", MakeTypedTensor<T>(dtype, shape, divisors) }
    };
    EXPECT_THROW(RunGraph(builder.Build(), inputs, {}, 3, "binary"), std::exception);
}

TEST(OperatorBinaryInteger, FullWidthLeftScalarAndZeroDivisor) {
    CheckSignedBinary<int32_t>(core::dtype::kInt32);
    CheckSignedBinary<int64_t>(core::dtype::kInt64);
}

TEST(OperatorBinaryGlu, StandaloneSchemaAndGeometry) {
    using namespace core::dtype;
    for (const std::string op : { "SwiGLU", "GeGLU" }) {
        SCOPED_TRACE(op);
        const bool   swish   = op == "SwiGLU";
        const int    version = swish ? 28 : 29;
        GraphBuilder builder("glu_schema");
        auto &       a     = builder.AddInput("a", { 2, 7 }, kFloat32);
        auto &       b     = builder.AddInput("b", { 2, 7 }, kFloat32);
        auto &       y     = builder.AddOutput("y", { 2, 7 }, kFloat32);
        auto &       node  = builder.AddNode("glu", op, { "a", "b" }, { "y" });
        auto         graph = builder.Build();
        const auto   check = [&](bool expected_default, bool expected_tile) {
            EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), expected_default);
            EXPECT_EQ(backend::SpineTileCompilerCapability::Support(node), expected_tile);
        };
        node.SetSinceVersion(version - 1);
        check(false, false);
        node.SetSinceVersion(version);
        check(true, true);
        node.OpDomain() = "com.microsoft";
        check(false, false);
        node.OpDomain() = "ai.onnx";
        check(true, true);
        node.AddAttribute(swish ? "alpha" : "approximate", 1);
        check(false, false);
        node.Attributes().clear();
        if (swish) {
            node.AddAttribute("alpha", 0.5f);
        } else {
            node.AddAttribute("approximate", std::string("fast"));
        }
        check(false, false);
        node.Attributes().clear();
        node.AddAttribute("axis", 0);
        check(false, false);
        node.Attributes().clear();
        b.SetType(kFloat16);
        check(false, false);
        a.SetType(kInt32);
        b.SetType(kInt32);
        y.SetType(kInt32);
        check(false, false);
        a.SetType(kFloat32);
        b.SetType(kFloat32);
        y.SetType(kFloat32);
        b.SetDim({ 1, 7 });
        check(false, false);
        b.SetDim({ 2, 7 });
        a.SetDim({ -1, 7 });
        y.SetDim({ 3, 7 });
        check(false, false);
        y.SetDim({ -1, 7 });
        check(true, false);
        for (auto * tensor : { &a, &b, &y }) {
            tensor->SetDim({ 1, 2, 3, 4, 5 });
        }
        check(true, false);
    }
}

TEST(OperatorBinaryGlu, StandaloneNodesPreserveOrderAndAttributes) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const std::string mode : { "swish", "none", "tanh" }) {
            SCOPED_TRACE(mode);
            const bool   swish = mode == "swish";
            GraphBuilder builder("standalone_glu");
            builder.AddInput("a", { -1, 7 }, dtype);
            builder.AddInput("b", { -1, 7 }, dtype);
            builder.AddOutput("y", { -1, 7 }, dtype);
            auto & node = builder.AddNode("glu", swish ? "SwiGLU" : "GeGLU", { "a", "b" }, { "y" });
            node.SetSinceVersion(swish ? 28 : 29);
            if (swish) {
                node.AddAttribute("alpha", 1.f);
            } else {
                node.AddAttribute("approximate", mode);
            }
            auto graph = builder.Build();
            ASSERT_TRUE(operator_impl::IsDefaultNodeSupported(node, *graph));
            std::vector<TensorMap> batches;
            for (const auto & shape : {
                     Dims{ 2, 7 },
                     Dims{ 0, 7 },
                     Dims{ 3, 7 }
            }) {
                batches.push_back({
                    { "a", MakeTensor(dtype, shape, BinaryInputs(mode, shape, false)) },
                    { "b", MakeTensor(dtype, shape, BinaryInputs(mode, shape, true))  }
                });
            }
            const auto out = RunGraphSequence(std::move(graph), batches, {}, 2, "binary");
            ASSERT_EQ(out.size(), batches.size());
            for (size_t n = 0; n < out.size(); ++n) {
                auto       expected = Values(batches[n].at("a"));
                const auto b        = Values(batches[n].at("b"));
                for (size_t i = 0; i < b.size(); ++i) {
                    const double x    = expected[i];
                    const double gelu = mode == "tanh" ? std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)) :
                                                         std::erf(x / std::sqrt(2.0));
                    expected[i]       = b[i] * (swish ? x / (1 + std::exp(-x)) : 0.5 * x * (1 + gelu));
                }
                const double tol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
                ExpectTensorNear(out[n].at("y"), dtype, batches[n].at("a").shape, expected, tol, tol);
            }
        }
    }
}

TEST(OperatorBinaryGlu, DynamicInputsNeverBroadcast) {
    GraphBuilder builder("dynamic_glu");
    builder.AddInput("a", { -1, 7 }, core::dtype::kFloat32);
    builder.AddInput("b", { -1, 7 }, core::dtype::kFloat32);
    builder.AddOutput("y", { -1, 7 }, core::dtype::kFloat32);
    builder.AddNode("glu", "SwiGLU", { "a", "b" }, { "y" }).SetSinceVersion(28);
    const auto                   a = MakeTensor(core::dtype::kFloat32, { 2, 7 }, std::vector<double>(14, 1.));
    const auto                   b = MakeTensor(core::dtype::kFloat32, { 1, 7 }, std::vector<double>(7, 1.));
    const std::vector<TensorMap> batches{
        { { "a", a }, { "b", a } },
        { { "a", a }, { "b", b } }
    };
    try {
        RunGraphSequence(builder.Build(), batches, {}, 2, "binary");
        FAIL() << "SwiGLU broadcast the second input on re-dispatch";
    } catch (const std::runtime_error & e) {
        EXPECT_NE(std::string(e.what()).find("requires identical input shapes"), std::string::npos) << e.what();
    }
}

TEST(OperatorBinaryGeGLU, SliceSplitGeGLUDynamicStridedAndRejectsBroadcast) {
    constexpr double kInvSqrt2    = 0.70710678118654752440;
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    constexpr double kGeluCoefA   = 0.044715;
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const std::string approx : { "none", "tanh" }) {
            for (bool gelu_on_rhs : { false, true }) {
                SCOPED_TRACE(std::string(dtype == core::dtype::kFloat16 ? "f16_" : "f32_") + approx +
                             (gelu_on_rhs ? "_rhs" : "_lhs"));
                constexpr int64_t width = 64, half = 32;
                auto              make_case = [&]() {
                    GraphBuilder builder("default_slice_geglu");
                    TensorMap    initializers;
                    builder.AddInput("x", { -1, -1, width }, dtype);
                    builder.AddTensor("gate", { -1, -1, half }, dtype);
                    builder.AddTensor("act", { -1, -1, half }, dtype);
                    builder.AddTensor("g", { -1, -1, half }, dtype);
                    builder.AddOutput("y", { -1, -1, half }, dtype);
                    AddInitializer(builder, initializers, "st0", core::dtype::kInt64, { 1 }, { half });
                    AddInitializer(builder, initializers, "en0", core::dtype::kInt64, { 1 }, { width });
                    AddInitializer(builder, initializers, "st1", core::dtype::kInt64, { 1 }, { 0 });
                    AddInitializer(builder, initializers, "en1", core::dtype::kInt64, { 1 }, { half });
                    AddInitializer(builder, initializers, "ax", core::dtype::kInt64, { 1 }, { 2 });
                    AddInitializer(builder, initializers, "sp", core::dtype::kInt64, { 1 }, { 1 });
                    builder.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
                    builder.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
                    auto & gelu = builder.AddNode("gelu", "Gelu", { "act" }, { "g" });
                    gelu.AddAttribute("approximate", approx);
                    builder.AddNode(
                        "mul", "Mul",
                        gelu_on_rhs ? std::vector<std::string>{ "gate", "g" } : std::vector<std::string>{ "g", "gate" },
                        { "y" });
                    return std::make_pair(builder.Build(), std::move(initializers));
                };

                // Verify SliceToSplit + GeGLUFusion actually fired in Default's compiled program.
                {
                    auto [probe_graph, probe_inits] = make_case();
                    AttachInitializers(*probe_graph, probe_inits);
                    backend::SpineExecutorConfiguration cfg;
                    cfg.kind                = backend::SpineImplBackendKind::kDefaultImpl;
                    cfg.runtime.num_threads = 2;
                    auto exec_owner         = backend::CreateSpineGraphExecutor(std::move(probe_graph), cfg);
                    exec_owner->Compile();
                    const auto * exec = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(exec_owner.get());
                    const std::string dump = exec->DumpProgram();
                    EXPECT_NE(dump.find("pd_op.split"), std::string::npos) << dump;
                    EXPECT_NE(dump.find("pd_op.geglu"), std::string::npos) << dump;
                    EXPECT_EQ(dump.find("pd_op.slice"), std::string::npos) << dump;
                    EXPECT_EQ(dump.find("pd_op.gelu"), std::string::npos) << dump;
                }

                // Cover dynamic re-dispatch, zero-element batch {0, 5, width}, and
                // repeat shape cache hit.
                auto [run_graph, initializers] = make_case();
                const std::vector<Dims> shapes = {
                    { 2, 5, width },
                    { 3, 7, width },
                    { 0, 5, width },
                    { 2, 5, width }
                };
                std::vector<TensorMap>           batches;
                std::vector<std::vector<double>> expected_batches;
                for (size_t b = 0; b < shapes.size(); ++b) {
                    const auto &        sh = shapes[b];
                    const int64_t       n  = core::ShapeSize(sh);
                    std::vector<double> raw(static_cast<size_t>(n));
                    for (int64_t i = 0; i < n; ++i) {
                        raw[static_cast<size_t>(i)] = -3.0 + static_cast<double>((i * 11 + b * 7) % 61) * 0.1;
                    }
                    Tensor              in_tensor = MakeTensor(dtype, sh, raw);
                    const auto          vals      = Values(in_tensor);
                    const int64_t       rows      = sh[0] * sh[1];
                    std::vector<double> exp(static_cast<size_t>(rows * half));
                    for (int64_t r = 0; r < rows; ++r) {
                        for (int64_t c = 0; c < half; ++c) {
                            const double xv = vals[static_cast<size_t>(r * width + c)];
                            const double gv = vals[static_cast<size_t>(r * width + half + c)];
                            const double gu =
                                approx == "none" ?
                                    0.5 * xv * (1.0 + std::erf(xv * kInvSqrt2)) :
                                    0.5 * xv * (1.0 + std::tanh(kSqrt2OverPi * (xv + kGeluCoefA * xv * xv * xv)));
                            exp[static_cast<size_t>(r * half + c)] = gu * gv;
                        }
                    }
                    expected_batches.push_back(Values(MakeTensor(dtype, { sh[0], sh[1], half }, exp)));
                    batches.push_back({
                        { "x", std::move(in_tensor) }
                    });
                }

                const auto outputs = RunGraphSequence(std::move(run_graph), batches, initializers, 3, "binary");
                ASSERT_EQ(outputs.size(), shapes.size());
                const double atol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
                const double rtol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
                for (size_t b = 0; b < shapes.size(); ++b) {
                    ExpectTensorNear(outputs[b].at("y"), dtype, { shapes[b][0], shapes[b][1], half },
                                     expected_batches[b], atol, rtol);
                }
            }
        }
    }

    // Narrow-width (half=4) strided Split->GeGLU exercises PointwiseTcmStaging.
    {
        constexpr int64_t width = 8, half = 4;
        GraphBuilder      builder("default_narrow_tcm_geglu");
        TensorMap         initializers;
        builder.AddInput("x", { 4, 6, width }, core::dtype::kFloat16);
        builder.AddTensor("gate", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("act", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("g", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddOutput("y", { 4, 6, half }, core::dtype::kFloat16);
        AddInitializer(builder, initializers, "st0", core::dtype::kInt64, { 1 }, { half });
        AddInitializer(builder, initializers, "en0", core::dtype::kInt64, { 1 }, { width });
        AddInitializer(builder, initializers, "st1", core::dtype::kInt64, { 1 }, { 0 });
        AddInitializer(builder, initializers, "en1", core::dtype::kInt64, { 1 }, { half });
        AddInitializer(builder, initializers, "ax", core::dtype::kInt64, { 1 }, { 2 });
        AddInitializer(builder, initializers, "sp", core::dtype::kInt64, { 1 }, { 1 });
        builder.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
        builder.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
        builder.AddNode("gelu", "Gelu", { "act" }, { "g" }).AddAttribute("approximate", std::string("none"));
        builder.AddNode("mul", "Mul", { "g", "gate" }, { "y" });
        std::vector<double> raw(4 * 6 * width);
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = -2.0 + static_cast<double>(i % 41) * 0.1;
        }
        Tensor              in_t = MakeTensor(core::dtype::kFloat16, { 4, 6, width }, raw);
        const auto          vals = Values(in_t);
        std::vector<double> exp(4 * 6 * half);
        for (int64_t r = 0; r < 24; ++r) {
            for (int64_t c = 0; c < half; ++c) {
                const double xv                        = vals[static_cast<size_t>(r * width + c)];
                const double gv                        = vals[static_cast<size_t>(r * width + half + c)];
                exp[static_cast<size_t>(r * half + c)] = 0.5 * xv * (1.0 + std::erf(xv * kInvSqrt2)) * gv;
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", std::move(in_t) }
        },
                                  initializers, 2, "binary");
        ExpectTensorNear(out.at("y"), core::dtype::kFloat16, { 4, 6, half },
                         Values(MakeTensor(core::dtype::kFloat16, { 4, 6, half }, exp)), 2e-3, 2e-3);
    }

    // Direct PIR pd_op.geglu must reject broadcasted, invalid dtype, invalid
    // approximate, rank-mismatched, and quantized forms.
    PirItems               items;
    std::vector<float>     x_buf(2 * 4 * 8, 1.0f), g_buf(2 * 1 * 8, 1.0f), y_buf(2 * 4 * 8, 0.0f);
    std::array<int64_t, 3> x_shape{ 2, 4, 8 }, g_shape{ 2, 1, 8 };
    std::array<int64_t, 2> r2_shape{ 4, 8 };
    auto                   x_t  = core::MakeTensor(x_buf.data(), core::dtype::kFloat32, 3, x_shape.data());
    auto                   g_t  = core::MakeTensor(g_buf.data(), core::dtype::kFloat32, 3, g_shape.data());
    auto                   y_t  = core::MakeTensor(y_buf.data(), core::dtype::kFloat32, 3, x_shape.data());
    auto                   r2_t = core::MakeTensor(x_buf.data(), core::dtype::kFloat32, 2, r2_shape.data());
    EXPECT_THROW(
        items.Wire("pd_op.geglu", { &x_t, &g_t }, { &y_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
    EXPECT_THROW(
        items.Wire("pd_op.geglu", { &x_t, &r2_t }, { &y_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.geglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "approximate", items.builder.str_attr("bad") } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.geglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "approximate", items.builder.bool_attr(true) } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.geglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "approximate", items.builder.bool_attr(false) } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.geglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "precision", items.builder.str_attr("int8") } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    std::vector<int32_t> i32_buf(2 * 4 * 8, 1);
    auto                 i32_t = core::MakeTensor(i32_buf.data(), core::dtype::kInt32, 3, x_shape.data());
    EXPECT_THROW(
        items.Wire("pd_op.geglu", { &i32_t, &i32_t }, { &i32_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
}

TEST(OperatorBinarySwiGLU, SliceSplitSwiGLUDynamicStridedAndRejectsBroadcast) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (bool swish_on_rhs : { false, true }) {
            SCOPED_TRACE(std::string(dtype == core::dtype::kFloat16 ? "f16" : "f32") +
                         (swish_on_rhs ? "_rhs" : "_lhs"));
            constexpr int64_t width = 64, half = 32;
            auto              make_case = [&]() {
                GraphBuilder builder("default_slice_swiglu");
                TensorMap    initializers;
                builder.AddInput("x", { -1, -1, width }, dtype);
                builder.AddTensor("gate", { -1, -1, half }, dtype);
                builder.AddTensor("act", { -1, -1, half }, dtype);
                builder.AddTensor("sig", { -1, -1, half }, dtype);
                builder.AddTensor("sw", { -1, -1, half }, dtype);
                builder.AddOutput("y", { -1, -1, half }, dtype);
                AddInitializer(builder, initializers, "st0", core::dtype::kInt64, { 1 }, { half });
                AddInitializer(builder, initializers, "en0", core::dtype::kInt64, { 1 }, { width });
                AddInitializer(builder, initializers, "st1", core::dtype::kInt64, { 1 }, { 0 });
                AddInitializer(builder, initializers, "en1", core::dtype::kInt64, { 1 }, { half });
                AddInitializer(builder, initializers, "ax", core::dtype::kInt64, { 1 }, { 2 });
                AddInitializer(builder, initializers, "sp", core::dtype::kInt64, { 1 }, { 1 });
                builder.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
                builder.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
                builder.AddNode("sigmoid", "Sigmoid", { "act" }, { "sig" });
                builder.AddNode("swish_mul", "Mul", { "act", "sig" }, { "sw" });
                builder.AddNode(
                    "mul", "Mul",
                    swish_on_rhs ? std::vector<std::string>{ "gate", "sw" } : std::vector<std::string>{ "sw", "gate" },
                    { "y" });
                return std::make_pair(builder.Build(), std::move(initializers));
            };

            // Verify Swish + SliceToSplit + SwiGLUFusion all fired in Default's compiled program.
            {
                auto [probe_graph, probe_inits] = make_case();
                AttachInitializers(*probe_graph, probe_inits);
                backend::SpineExecutorConfiguration cfg;
                cfg.kind                = backend::SpineImplBackendKind::kDefaultImpl;
                cfg.runtime.num_threads = 2;
                auto exec_owner         = backend::CreateSpineGraphExecutor(std::move(probe_graph), cfg);
                exec_owner->Compile();
                const auto * exec = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(exec_owner.get());
                const std::string dump = exec->DumpProgram();
                EXPECT_NE(dump.find("pd_op.split"), std::string::npos) << dump;
                EXPECT_NE(dump.find("pd_op.swiglu"), std::string::npos) << dump;
                EXPECT_EQ(dump.find("pd_op.slice"), std::string::npos) << dump;
                EXPECT_EQ(dump.find("pd_op.sigmoid"), std::string::npos) << dump;
                EXPECT_EQ(dump.find("pd_op.swish"), std::string::npos) << dump;
            }

            auto [run_graph, initializers] = make_case();
            const std::vector<Dims> shapes = {
                { 2, 5, width },
                { 3, 7, width },
                { 0, 5, width },
                { 2, 5, width }
            };
            std::vector<TensorMap>           batches;
            std::vector<std::vector<double>> expected_batches;
            for (size_t b = 0; b < shapes.size(); ++b) {
                const auto &        sh = shapes[b];
                const int64_t       n  = core::ShapeSize(sh);
                std::vector<double> raw(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    raw[static_cast<size_t>(i)] = -3.0 + static_cast<double>((i * 11 + b * 7) % 61) * 0.1;
                }
                Tensor              in_tensor = MakeTensor(dtype, sh, raw);
                const auto          vals      = Values(in_tensor);
                const int64_t       rows      = sh[0] * sh[1];
                std::vector<double> exp(static_cast<size_t>(rows * half));
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < half; ++c) {
                        const double xv                        = vals[static_cast<size_t>(r * width + c)];
                        const double gv                        = vals[static_cast<size_t>(r * width + half + c)];
                        const double sw                        = xv / (1.0 + std::exp(-xv));
                        exp[static_cast<size_t>(r * half + c)] = sw * gv;
                    }
                }
                expected_batches.push_back(Values(MakeTensor(dtype, { sh[0], sh[1], half }, exp)));
                batches.push_back({
                    { "x", std::move(in_tensor) }
                });
            }

            const auto outputs = RunGraphSequence(std::move(run_graph), batches, initializers, 3, "binary");
            ASSERT_EQ(outputs.size(), shapes.size());
            const double atol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
            const double rtol = dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5;
            for (size_t b = 0; b < shapes.size(); ++b) {
                ExpectTensorNear(outputs[b].at("y"), dtype, { shapes[b][0], shapes[b][1], half }, expected_batches[b],
                                 atol, rtol);
            }
        }
    }

    // Narrow-width (half=4) strided Split->SwiGLU exercises PointwiseTcmStaging.
    {
        constexpr int64_t width = 8, half = 4;
        GraphBuilder      builder("default_narrow_tcm_swiglu");
        TensorMap         initializers;
        builder.AddInput("x", { 4, 6, width }, core::dtype::kFloat16);
        builder.AddTensor("gate", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("act", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("sig", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddTensor("sw", { 4, 6, half }, core::dtype::kFloat16);
        builder.AddOutput("y", { 4, 6, half }, core::dtype::kFloat16);
        AddInitializer(builder, initializers, "st0", core::dtype::kInt64, { 1 }, { half });
        AddInitializer(builder, initializers, "en0", core::dtype::kInt64, { 1 }, { width });
        AddInitializer(builder, initializers, "st1", core::dtype::kInt64, { 1 }, { 0 });
        AddInitializer(builder, initializers, "en1", core::dtype::kInt64, { 1 }, { half });
        AddInitializer(builder, initializers, "ax", core::dtype::kInt64, { 1 }, { 2 });
        AddInitializer(builder, initializers, "sp", core::dtype::kInt64, { 1 }, { 1 });
        builder.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
        builder.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
        builder.AddNode("sigmoid", "Sigmoid", { "act" }, { "sig" });
        builder.AddNode("swish_mul", "Mul", { "act", "sig" }, { "sw" });
        builder.AddNode("mul", "Mul", { "sw", "gate" }, { "y" });
        std::vector<double> raw(4 * 6 * width);
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = -2.0 + static_cast<double>(i % 41) * 0.1;
        }
        Tensor              in_t = MakeTensor(core::dtype::kFloat16, { 4, 6, width }, raw);
        const auto          vals = Values(in_t);
        std::vector<double> exp(4 * 6 * half);
        for (int64_t r = 0; r < 24; ++r) {
            for (int64_t c = 0; c < half; ++c) {
                const double xv                        = vals[static_cast<size_t>(r * width + c)];
                const double gv                        = vals[static_cast<size_t>(r * width + half + c)];
                exp[static_cast<size_t>(r * half + c)] = (xv / (1.0 + std::exp(-xv))) * gv;
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", std::move(in_t) }
        },
                                  initializers, 2, "binary");
        ExpectTensorNear(out.at("y"), core::dtype::kFloat16, { 4, 6, half },
                         Values(MakeTensor(core::dtype::kFloat16, { 4, 6, half }, exp)), 2e-3, 2e-3);
    }

    // Imported ONNX Swish node (SpineGraphImporter publishes beta=1.0f) + Mul
    // must fuse into pd_op.swiglu and match reference numerically on Default.
    {
        auto make_swish_graph = []() {
            GraphBuilder builder("default_imported_swish_swiglu");
            builder.AddInput("x", { 2, 4, 16 }, core::dtype::kFloat16);
            builder.AddInput("gate", { 2, 4, 16 }, core::dtype::kFloat16);
            builder.AddTensor("sw", { 2, 4, 16 }, core::dtype::kFloat16);
            builder.AddOutput("y", { 2, 4, 16 }, core::dtype::kFloat16);
            builder.AddNode("swish", "Swish", { "x" }, { "sw" });
            builder.AddNode("mul", "Mul", { "sw", "gate" }, { "y" });
            return builder.Build();
        };
        backend::SpineExecutorConfiguration cfg;
        cfg.kind                = backend::SpineImplBackendKind::kDefaultImpl;
        cfg.runtime.num_threads = 2;
        auto exec_owner         = backend::CreateSpineGraphExecutor(make_swish_graph(), cfg);
        exec_owner->Compile();
        const auto *      exec = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(exec_owner.get());
        const std::string dump = exec->DumpProgram();
        EXPECT_NE(dump.find("pd_op.swiglu"), std::string::npos) << dump;
        EXPECT_EQ(dump.find("pd_op.swish"), std::string::npos) << dump;

        std::vector<double> xraw(2 * 4 * 16), graw(2 * 4 * 16);
        for (size_t i = 0; i < xraw.size(); ++i) {
            xraw[i] = -2.5 + static_cast<double>((i * 7) % 51) * 0.1;
            graw[i] = -1.5 + static_cast<double>((i * 5) % 31) * 0.1;
        }
        Tensor              xt = MakeTensor(core::dtype::kFloat16, { 2, 4, 16 }, xraw);
        Tensor              gt = MakeTensor(core::dtype::kFloat16, { 2, 4, 16 }, graw);
        const auto          xv = Values(xt), gv = Values(gt);
        std::vector<double> exp(xv.size());
        for (size_t i = 0; i < xv.size(); ++i) {
            exp[i] = (xv[i] / (1.0 + std::exp(-xv[i]))) * gv[i];
        }
        const auto out = RunGraph(make_swish_graph(),
                                  {
                                      { "x",    std::move(xt) },
                                      { "gate", std::move(gt) }
        },
                                  {}, 2, "binary");
        ExpectTensorNear(out.at("y"), core::dtype::kFloat16, { 2, 4, 16 },
                         Values(MakeTensor(core::dtype::kFloat16, { 2, 4, 16 }, exp)), 2e-3, 2e-3);
    }

    // Direct PIR pd_op.swiglu must reject broadcasted, rank-mismatched,
    // quantized, and non-FP32/FP16 forms.
    PirItems               items;
    std::vector<float>     x_buf(2 * 4 * 8, 1.0f), g_buf(2 * 1 * 8, 1.0f), y_buf(2 * 4 * 8, 0.0f);
    std::array<int64_t, 3> x_shape{ 2, 4, 8 }, g_shape{ 2, 1, 8 };
    std::array<int64_t, 2> r2_shape{ 4, 8 };
    auto                   x_t  = core::MakeTensor(x_buf.data(), core::dtype::kFloat32, 3, x_shape.data());
    auto                   g_t  = core::MakeTensor(g_buf.data(), core::dtype::kFloat32, 3, g_shape.data());
    auto                   y_t  = core::MakeTensor(y_buf.data(), core::dtype::kFloat32, 3, x_shape.data());
    auto                   r2_t = core::MakeTensor(x_buf.data(), core::dtype::kFloat32, 2, r2_shape.data());
    EXPECT_THROW(
        items.Wire("pd_op.swiglu", { &x_t, &g_t }, { &y_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
    EXPECT_THROW(
        items.Wire("pd_op.swiglu", { &x_t, &r2_t }, { &y_t })->KernelDispatch(operator_impl::NativeKernelOptions{}),
        std::invalid_argument);
    EXPECT_THROW(items
                     .Wire("pd_op.swiglu",
                           {
                               &x_t, &x_t
    },
                           { &y_t }, {}, { { "precision", items.builder.str_attr("int8") } })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
    std::vector<int32_t> i32_buf(2 * 4 * 8, 1);
    auto                 i32_t = core::MakeTensor(i32_buf.data(), core::dtype::kInt32, 3, x_shape.data());
    EXPECT_THROW(items.Wire("pd_op.swiglu", { &i32_t, &i32_t }, { &i32_t })
                     ->KernelDispatch(operator_impl::NativeKernelOptions{}),
                 std::invalid_argument);
}

TEST(OperatorMod, ExecutesIntegerFloorTruncFloatAndQdqAndEdges) {
    auto run_int_mod = [&]<typename T>(DType dtype, const std::vector<T> & lhs, const std::vector<T> & rhs, int fmod) {
        const Dims   lhs_shape{ 2, 4 };
        const Dims   rhs_shape{ 1, 4 };
        GraphBuilder builder("mod_int");
        builder.AddInput("a", lhs_shape, dtype);
        builder.AddInput("b", rhs_shape, dtype);
        builder.AddOutput("y", lhs_shape, dtype);
        auto & node = builder.AddNode("mod", "Mod", { "a", "b" }, { "y" });
        node.SetSinceVersion(13);
        node.AddAttribute("fmod", fmod);

        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "a", MakeTypedTensor<T>(dtype, lhs_shape, lhs) },
                                      { "b", MakeTypedTensor<T>(dtype, rhs_shape, rhs) }
        },
                                  {}, 3, "binary");
        const auto got = ReadTypedTensor<T>(out.at("y"));
        for (size_t i = 0; i < lhs.size(); ++i) {
            const T x = lhs[i];
            const T y = rhs[i % 4];
            T       ref{};
            if constexpr (std::is_signed_v<T>) {
                if (x == std::numeric_limits<T>::min() && y == T(-1)) {
                    ref = T(0);
                } else {
                    const T rem = static_cast<T>(x % y);
                    if (fmod == 0 && rem != T(0) && ((rem < T(0)) != (y < T(0)))) {
                        ref = static_cast<T>(rem + y);
                    } else {
                        ref = rem;
                    }
                }
            } else {
                ref = static_cast<T>(x % y);
            }
            EXPECT_EQ(got[i], ref) << "fmod=" << fmod << " i=" << i;
        }
    };

    for (int fmod : { 0, 1 }) {
        run_int_mod.template operator()<int8_t>(core::dtype::kInt8, { -128, -7, -7, 7, 7, 0, 127, -1 },
                                                { -1, 3, -3, -3 }, fmod);
        run_int_mod.template operator()<uint8_t>(core::dtype::kUInt8, { 0, 7, 17, 255, 128, 13, 99, 250 },
                                                 { 3, 5, 7, 11 }, fmod);
        run_int_mod.template operator()<int16_t>(core::dtype::kInt16, { -32768, -7, -7, 7, 7, 0, 32767, -1 },
                                                 { -1, 3, -3, -3 }, fmod);
        run_int_mod.template operator()<uint16_t>(core::dtype::kUInt16, { 0, 7, 17, 65535, 32768, 13, 99, 50000 },
                                                  { 3, 5, 7, 11 }, fmod);
        run_int_mod.template operator()<int32_t>(core::dtype::kInt32, { INT32_MIN, -7, -7, 7, 7, 0, INT32_MAX, -1 },
                                                 { -1, 3, -3, -3 }, fmod);
        run_int_mod.template operator()<uint32_t>(
            core::dtype::kUInt32, { 0u, 7u, 17u, UINT32_MAX, 1u << 31, 13u, 99u, 50000u }, { 3u, 5u, 7u, 11u }, fmod);
        run_int_mod.template operator()<int64_t>(core::dtype::kInt64, { INT64_MIN, -7, -7, 7, 7, 0, INT64_MAX, -1 },
                                                 { -1, 3, -3, -3 }, fmod);
        run_int_mod.template operator()<uint64_t>(core::dtype::kUInt64,
                                                  { 0ull, 7ull, 17ull, UINT64_MAX, 1ull << 62, 13ull, 99ull, 50000ull },
                                                  { 3ull, 5ull, 7ull, 11ull }, fmod);
    }

    // Integer zero divisor throws invalid_argument.
    {
        GraphBuilder builder("mod_zero");
        builder.AddInput("a", { 4 }, core::dtype::kInt32);
        builder.AddInput("b", { 4 }, core::dtype::kInt32);
        builder.AddOutput("y", { 4 }, core::dtype::kInt32);
        builder.AddNode("mod", "Mod", { "a", "b" }, { "y" }).SetSinceVersion(13);
        EXPECT_THROW(RunGraph(builder.Build(),
                              {
                                  { "a", MakeTensor(core::dtype::kInt32, { 4 }, { 1, 2, 3, 4 }) },
                                  { "b", MakeTensor(core::dtype::kInt32, { 4 }, { 2, 0, 2, 2 }) }
        },
                              {}, 1),
                     std::exception);
    }

    // Floating Mod(fmod=1) on F32 and F16 with non-commutative broadcast.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        const Dims   a_shape{ 2, 1, 3 }, b_shape{ 1, 2, 3 }, out_shape{ 2, 2, 3 };
        GraphBuilder builder("mod_float");
        builder.AddInput("a", a_shape, dtype);
        builder.AddInput("b", b_shape, dtype);
        builder.AddOutput("y", out_shape, dtype);
        auto & node = builder.AddNode("mod", "Mod", { "a", "b" }, { "y" });
        node.SetSinceVersion(13);
        node.AddAttribute("fmod", 1);

        const std::vector<double> av{ -5.5, -2.25, 7.5, 4.25, -3.5, 0.0 };
        const std::vector<double> bv{ 2.0, -1.5, 2.5, -2.0, 1.5, -2.5 };
        const auto                at  = MakeTensor(dtype, a_shape, av);
        const auto                bt  = MakeTensor(dtype, b_shape, bv);
        const auto                avs = Values(at), bvs = Values(bt);
        const auto                out = RunGraph(builder.Build(),
                                                 {
                                      { "a", at },
                                      { "b", bt }
        },
                                                 {}, 3, "binary");
        std::vector<double>       expected;
        for (size_t i = 0; i < 2; ++i) {
            for (size_t j = 0; j < 2; ++j) {
                for (size_t k = 0; k < 3; ++k) {
                    expected.push_back(std::fmod(avs[i * 3 + k], bvs[j * 3 + k]));
                }
            }
        }
        ExpectTensorNear(out.at("y"), dtype, out_shape, expected, dtype == core::dtype::kFloat16 ? 2e-3 : 1e-5);
    }

    // Floating Mod(fmod=1) fuses Default QDQ (DQ -> Mod(fmod=1) -> Q -> binary_int8).
    {
        const Dims   shape{ 2, 8 };
        GraphBuilder builder("mod_qdq");
        TensorMap    inits;
        builder.AddInput("a", shape, core::dtype::kInt8);
        builder.AddInput("b", shape, core::dtype::kInt8);
        builder.AddTensor("af", shape, core::dtype::kFloat32);
        builder.AddTensor("bf", shape, core::dtype::kFloat32);
        builder.AddTensor("yf", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        AddInitializer(builder, inits, "as", core::dtype::kFloat32, {}, { 0.25 });
        AddInitializer(builder, inits, "az", core::dtype::kInt8, {}, { 0 });
        AddInitializer(builder, inits, "bs", core::dtype::kFloat32, {}, { 0.25 });
        AddInitializer(builder, inits, "bz", core::dtype::kInt8, {}, { 0 });
        AddInitializer(builder, inits, "ys", core::dtype::kFloat32, {}, { 0.125 });
        AddInitializer(builder, inits, "yz", core::dtype::kInt8, {}, { 5 });
        builder.AddNode("dqa", "DequantizeLinear", { "a", "as", "az" }, { "af" });
        builder.AddNode("dqb", "DequantizeLinear", { "b", "bs", "bz" }, { "bf" });
        auto & mod = builder.AddNode("mod", "Mod", { "af", "bf" }, { "yf" });
        mod.SetSinceVersion(13);
        mod.AddAttribute("fmod", 1);
        builder.AddNode("qy", "QuantizeLinear", { "yf", "ys", "yz" }, { "y" });

        std::vector<double> aq(16), bq(16), expected(16);
        for (int i = 0; i < 16; ++i) {
            aq[i]          = static_cast<double>((i - 8) * 3);
            bq[i]          = static_cast<double>((i % 2 == 0 ? 1 : -1) * (4 + (i % 5)));
            const double r = std::fmod(aq[i] * 0.25, bq[i] * 0.25);
            expected[i]    = std::clamp(std::nearbyint(r / 0.125) + 5.0, -128.0, 127.0);
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "a", MakeTensor(core::dtype::kInt8, shape, aq) },
                                      { "b", MakeTensor(core::dtype::kInt8, shape, bq) }
        },
                                  inits, 2, "binary_int8");
        ExpectTensorNear(out.at("y"), core::dtype::kInt8, shape, expected, 1.0);
    }

    // Capability rejection checks
    auto cap_mod = [](DType dtype, int fmod, int opset) {
        GraphBuilder b("cap_mod");
        b.AddInput("a", { 2, 4 }, dtype);
        b.AddInput("b", { 2, 4 }, dtype);
        b.AddOutput("y", { 2, 4 }, dtype);
        auto & n = b.AddNode("m", "Mod", { "a", "b" }, { "y" });
        n.SetSinceVersion(opset);
        n.AddAttribute("fmod", fmod);
        auto g = b.Build();
        return operator_impl::IsDefaultNodeSupported(*g->GetSpineNodes().front(), *g);
    };
    EXPECT_TRUE(cap_mod(core::dtype::kInt32, 0, 10));
    EXPECT_TRUE(cap_mod(core::dtype::kFloat32, 1, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kFloat32, 0, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kFloat16, 0, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kFloat64, 1, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kBool, 0, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kInt32, 2, 13));
    EXPECT_FALSE(cap_mod(core::dtype::kInt32, 0, 9));
}

// =============================================================================
// Comparison operators (Equal / Greater / GreaterOrEqual / Less / LessOrEqual)
// =============================================================================

TEST(OperatorCompare, AllOpsBroadcastAndHandleNaNAndSignedZero) {
    struct OpSpec {
        const char *         op;
        int                  opset;
        std::vector<uint8_t> expected;
    };

    const float               nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<double> lhs{ -0.0, 2.0, -3.0, nan, 5.0, 0.0 };
    const std::vector<double> rhs{ 0.0, 1.0, 0.0 };
    // lhs [2, 3] vs rhs [3] -> pairs: (-0,0), (2,1), (-3,0), (nan,0), (5,1), (0,0)
    const std::vector<OpSpec> specs{
        { "Equal",          13, { 1, 0, 0, 0, 0, 1 } },
        { "Greater",        13, { 0, 1, 0, 0, 1, 0 } },
        { "GreaterOrEqual", 12, { 1, 1, 0, 0, 1, 1 } },
        { "Less",           13, { 0, 0, 1, 0, 0, 0 } },
        { "LessOrEqual",    12, { 1, 0, 1, 0, 0, 1 } },
    };
    for (const auto & spec : specs) {
        SCOPED_TRACE(spec.op);
        GraphBuilder builder("compare_fp32");
        DeclareTensorType(builder.AddInput("a", { 2, 3 }, core::dtype::kFloat32),
                          ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 2, 3 });
        DeclareTensorType(builder.AddInput("b", { 3 }, core::dtype::kFloat32),
                          ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 3 });
        DeclareTensorType(builder.AddOutput("y", { 2, 3 }, core::dtype::kBool),
                          ONNX_NAMESPACE::TensorProto_DataType_BOOL, { 2, 3 });
        builder.AddNode("cmp", spec.op, { "a", "b" }, { "y" }).SetSinceVersion(spec.opset);

        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "a", MakeTensor(core::dtype::kFloat32, { 2, 3 }, lhs) },
                                         { "b", MakeTensor(core::dtype::kFloat32, { 3 },    rhs) }
        },
                                     {}, 4, "compare");
        ASSERT_EQ(actual.at("y").shape, (Dims{ 2, 3 }));
        EXPECT_EQ(actual.at("y").bytes, spec.expected);
    }
}

TEST(OperatorCompare, DynamicBroadcastScalarRhsAndInt64MaskRebind) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    // Matches the Matcha-TTS / SenseVoice pattern: INT64[1, T] < INT64[N, 1] -> BOOL[N, T].
    GraphBuilder   builder("compare_int64_dynamic");
    DeclareTensorType(builder.AddInput("a", { 1, dynamic }, core::dtype::kInt64),
                      ONNX_NAMESPACE::TensorProto_DataType_INT64, { 1, dynamic });
    DeclareTensorType(builder.AddInput("b", { dynamic, 1 }, core::dtype::kInt64),
                      ONNX_NAMESPACE::TensorProto_DataType_INT64, { dynamic, 1 });
    DeclareTensorType(builder.AddOutput("y", { dynamic, dynamic }, core::dtype::kBool),
                      ONNX_NAMESPACE::TensorProto_DataType_BOOL, { dynamic, dynamic });
    builder.AddNode("less", "Less", { "a", "b" }, { "y" }).SetSinceVersion(13);

    const auto results = RunGraphSequence(builder.Build(),
                                          {
                                              { { "a", MakeTensor(core::dtype::kInt64, { 1, 3 }, { 0, 1, 2 }) },
                                               { "b", MakeTensor(core::dtype::kInt64, { 2, 1 }, { 1, 3 }) } },
                                              { { "a", MakeTensor(core::dtype::kInt64, { 1, 4 }, { 0, 1, 2, 3 }) },
                                               { "b", MakeTensor(core::dtype::kInt64, { 1, 1 }, { 2 }) }    },
                                              { { "a", MakeTensor(core::dtype::kInt64, { 1, 3 }, { 0, 1, 2 }) },
                                               { "b", MakeTensor(core::dtype::kInt64, { 2, 1 }, { 2, 0 }) } },
    },
                                          {});
    ASSERT_EQ(results[0].at("y").shape, (Dims{ 2, 3 }));
    EXPECT_EQ(results[0].at("y").bytes, (std::vector<uint8_t>{ 1, 0, 0, 1, 1, 1 }));
    ASSERT_EQ(results[1].at("y").shape, (Dims{ 1, 4 }));
    EXPECT_EQ(results[1].at("y").bytes, (std::vector<uint8_t>{ 1, 1, 0, 0 }));
    ASSERT_EQ(results[2].at("y").shape, (Dims{ 2, 3 }));
    EXPECT_EQ(results[2].at("y").bytes, (std::vector<uint8_t>{ 1, 1, 0, 0, 0, 0 }));
}

TEST(OperatorCompare, SupportsBoolEqualFloat16AndScalarOutput) {
    // Scalar Equal on FP16.
    {
        GraphBuilder builder("compare_fp16_scalar");
        DeclareTensorType(builder.AddInput("a", {}, core::dtype::kFloat16),
                          ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {});
        DeclareTensorType(builder.AddInput("b", {}, core::dtype::kFloat16),
                          ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, {});
        DeclareTensorType(builder.AddOutput("y", {}, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          {});
        builder.AddNode("eq", "Equal", { "a", "b" }, { "y" }).SetSinceVersion(13);

        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "a", MakeTensor(core::dtype::kFloat16, {}, { -0.0 }) },
                                         { "b", MakeTensor(core::dtype::kFloat16, {}, { 0.0 })  }
        },
                                     {}, 2, "compare");
        ASSERT_EQ(actual.at("y").shape, Dims{});
        EXPECT_EQ(actual.at("y").bytes, (std::vector<uint8_t>{ 1 }));
    }
    // Equal on BOOL normalizes nonzero bytes.
    {
        GraphBuilder builder("compare_bool_equal");
        DeclareTensorType(builder.AddInput("a", { 3 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 3 });
        DeclareTensorType(builder.AddInput("b", { 3 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 3 });
        DeclareTensorType(builder.AddOutput("y", { 3 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 3 });
        builder.AddNode("eq", "Equal", { "a", "b" }, { "y" }).SetSinceVersion(13);

        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "a", Tensor{ core::dtype::kBool, { 3 }, { 0, 2, 1 } } },
                                         { "b", Tensor{ core::dtype::kBool, { 3 }, { 0, 1, 0 } } }
        },
                                     {}, 2, "compare");
        EXPECT_EQ(actual.at("y").bytes, (std::vector<uint8_t>{ 1, 1, 0 }));
    }
}

TEST(OperatorCompare, ExtendedNumericDTypesPreserveSignedUnsignedAndFloat64Semantics) {
    auto run_typed = []<typename T>(const char * op, DLDataType dt, int onnx_dt, const std::vector<T> & a,
                                    const std::vector<T> & b) {
        const Dims   shape{ static_cast<int64_t>(a.size()) };
        GraphBuilder builder(std::string("compare_ext_") + op);
        DeclareTensorType(builder.AddInput("a", shape, dt), onnx_dt, shape);
        DeclareTensorType(builder.AddInput("b", shape, dt), onnx_dt, shape);
        DeclareTensorType(builder.AddOutput("y", shape, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          shape);
        auto & node = builder.AddNode("cmp", op, { "a", "b" }, { "y" });
        node.SetSinceVersion(13);
        auto graph = builder.Build();
        EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(node, *graph));
        return RunGraph(std::move(graph),
                        {
                            { "a", MakeTypedTensor<T>(dt, shape, a) },
                            { "b", MakeTypedTensor<T>(dt, shape, b) }
        },
                        {}, 2, "compare")
            .at("y")
            .bytes;
    };

    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(run_typed("Less", core::dtype::kFloat64, ONNX_NAMESPACE::TensorProto_DataType_DOUBLE,
                        std::vector<double>{ -1.5, 2.0, nan, 3.0 }, std::vector<double>{ 0.5, 2.0, 1.0, 2.5 }),
              (std::vector<uint8_t>{ 1, 0, 0, 0 }));
    EXPECT_EQ(run_typed("Equal", core::dtype::kFloat64, ONNX_NAMESPACE::TensorProto_DataType_DOUBLE,
                        std::vector<double>{ 1.25, nan, -0.0 }, std::vector<double>{ 1.25, nan, 0.0 }),
              (std::vector<uint8_t>{ 1, 0, 1 }));
    // Signed INT16 orders negative values below zero.
    EXPECT_EQ(run_typed("Less", core::dtype::kInt16, ONNX_NAMESPACE::TensorProto_DataType_INT16,
                        std::vector<int16_t>{ -32768, -1, 0, 100 }, std::vector<int16_t>{ 0, 1, 0, -5 }),
              (std::vector<uint8_t>{ 1, 1, 0, 0 }));
    // Unsigned integer types must treat high-bit values as larger than zero.
    EXPECT_EQ(run_typed("Greater", core::dtype::kUInt16, ONNX_NAMESPACE::TensorProto_DataType_UINT16,
                        std::vector<uint16_t>{ 65535, 0, 40000 }, std::vector<uint16_t>{ 1, 1, 40000 }),
              (std::vector<uint8_t>{ 1, 0, 0 }));
    EXPECT_EQ(run_typed("GreaterOrEqual", core::dtype::kUInt32, ONNX_NAMESPACE::TensorProto_DataType_UINT32,
                        std::vector<uint32_t>{ 0xFFFFFFFFu, 10u, 5u }, std::vector<uint32_t>{ 0u, 10u, 6u }),
              (std::vector<uint8_t>{ 1, 1, 0 }));
    EXPECT_EQ(run_typed("LessOrEqual", core::dtype::kUInt64, ONNX_NAMESPACE::TensorProto_DataType_UINT64,
                        std::vector<uint64_t>{ 0ULL, 0xFFFFFFFFFFFFFFFFULL, 42ULL },
                        std::vector<uint64_t>{ 0xFFFFFFFFFFFFFFFFULL, 1ULL, 42ULL }),
              (std::vector<uint8_t>{ 1, 0, 1 }));
}

TEST(OperatorCompare, CapabilityRejectsInvalidSchemas) {
    // Ordering on BOOL is unsupported.
    {
        GraphBuilder builder("bool_less");
        DeclareTensorType(builder.AddInput("a", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 2 });
        DeclareTensorType(builder.AddInput("b", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 2 });
        DeclareTensorType(builder.AddOutput("y", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 2 });
        auto & node = builder.AddNode("less", "Less", { "a", "b" }, { "y" });
        node.SetSinceVersion(13);
        const auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
    }
    // Legacy broadcast attribute is rejected.
    {
        GraphBuilder builder("legacy_equal");
        DeclareTensorType(builder.AddInput("a", { 2 }, core::dtype::kFloat32),
                          ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 2 });
        DeclareTensorType(builder.AddInput("b", { 2 }, core::dtype::kFloat32),
                          ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 2 });
        DeclareTensorType(builder.AddOutput("y", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 2 });
        auto & node = builder.AddNode("eq", "Equal", { "a", "b" }, { "y" });
        node.SetSinceVersion(7);
        node.AddAttribute("broadcast", 1);
        const auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
    }
    // LessOrEqual requires opset >= 12.
    {
        GraphBuilder builder("old_le");
        DeclareTensorType(builder.AddInput("a", { 2 }, core::dtype::kFloat32),
                          ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 2 });
        DeclareTensorType(builder.AddInput("b", { 2 }, core::dtype::kFloat32),
                          ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 2 });
        DeclareTensorType(builder.AddOutput("y", { 2 }, core::dtype::kBool), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 2 });
        auto & node = builder.AddNode("le", "LessOrEqual", { "a", "b" }, { "y" });
        node.SetSinceVersion(11);
        const auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
    }
}

// =============================================================================
// Logical & Bitwise operators (Not/And/Or/Xor, Bitwise*, BitShift)
// =============================================================================

TEST(OperatorLogical, OperatorFamiliesRemainDisjointBeforeDispatch) {
    namespace ext    = mlir::speir::spekernel_ext;
    namespace be     = cinn::backends;
    const auto check = [](const char * name, ext::spe_logical_op logical, ext::spe_bitwise_op bitwise) {
        const auto l = std::string("pd_op.logical_") + name;
        const auto b = std::string("pd_op.bitwise_") + name;
        EXPECT_TRUE(operator_impl::OperatorManager::Has(l));
        EXPECT_TRUE(operator_impl::OperatorManager::Has(b));
        EXPECT_EQ(be::SpeKernelLogicalOpId(l), static_cast<int>(logical));
        EXPECT_EQ(be::SpeKernelBitwiseOpId(b), static_cast<int>(bitwise));
        EXPECT_EQ(be::SpeKernelLogicalOpId(b), -1);
        EXPECT_EQ(be::SpeKernelBitwiseOpId(l), -1);
    };
    check("not", ext::spe_logical_op::Not, ext::spe_bitwise_op::Not);
    check("and", ext::spe_logical_op::And, ext::spe_bitwise_op::And);
    check("or", ext::spe_logical_op::Or, ext::spe_bitwise_op::Or);
    check("xor", ext::spe_logical_op::Xor, ext::spe_bitwise_op::Xor);
    EXPECT_THROW(
        be::SelectSpeBitwiseBinary2DNs(0, be::SpeKernelDTypeId("bool"), be::SpeKernelBitwiseOpId("pd_op.bitwise_and")),
        std::invalid_argument);
}

TEST(OperatorLogical, NotCanonicalizesNonZeroBytesAndSupportsOrtBoolBoundary) {
    const Dims   shape{ 2, 3, 7 };
    GraphBuilder builder("logical_not_ort_bool");
    // Legacy callers may still supply a byte carrier with a BOOL declaration.
    DeclareTensorType(builder.AddInput("x", shape, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                      shape);
    DeclareTensorType(builder.AddOutput("y", shape, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                      shape);
    builder.AddNode("not_op", "Not", { "x" }, { "y" });

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

    const size_t                 count = static_cast<size_t>(core::ShapeSize(shape));
    Tensor                       input{ core::dtype::kUInt8, shape, std::vector<uint8_t>(count) };
    std::vector<uint8_t>         expected(count);
    const std::array<uint8_t, 5> pattern{ 0, 1, 2, 7, 255 };
    for (size_t i = 0; i < count; ++i) {
        input.bytes[i] = pattern[i % pattern.size()];
        expected[i]    = input.bytes[i] == 0 ? 1 : 0;
    }

    const auto actual = RunGraph(std::move(graph),
                                 {
                                     { "x", input }
    },
                                 {}, 3, "logical_unary");
    EXPECT_EQ(actual.at("y").shape, shape);
    EXPECT_EQ(actual.at("y").dtype, core::dtype::kBool);
    EXPECT_EQ(actual.at("y").bytes, expected);
}

TEST(OperatorLogical, BinaryAndOrXorBroadcastAndDynamicRebind) {
    for (const std::string & op : { "And", "Or", "Xor" }) {
        constexpr auto dynamic = core::kSpineDynamicDim;
        GraphBuilder   builder("logical_" + op);
        DeclareTensorType(builder.AddInput("a", { dynamic, 3, 5 }, core::dtype::kUInt8),
                          ONNX_NAMESPACE::TensorProto_DataType_BOOL, { dynamic, 3, 5 });
        DeclareTensorType(builder.AddInput("b", { 1, 5 }, core::dtype::kUInt8),
                          ONNX_NAMESPACE::TensorProto_DataType_BOOL, { 1, 5 });
        DeclareTensorType(builder.AddOutput("y", { dynamic, 3, 5 }, core::dtype::kUInt8),
                          ONNX_NAMESPACE::TensorProto_DataType_BOOL, { dynamic, 3, 5 });
        builder.AddNode("op", op, { "a", "b" }, { "y" });

        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        std::vector<TensorMap>            frames;
        std::vector<std::vector<uint8_t>> expected_frames;
        for (int64_t batch : { 2, 4, 1 }) {
            const Dims a_shape{ batch, 3, 5 };
            const Dims b_shape{ 1, 5 };
            Tensor     a{ core::dtype::kUInt8, a_shape, std::vector<uint8_t>(static_cast<size_t>(batch * 15)) };
            Tensor     b{ core::dtype::kUInt8, b_shape, std::vector<uint8_t>(5) };
            for (size_t i = 0; i < a.bytes.size(); ++i) {
                a.bytes[i] = (i % 3 == 0) ? 0 : static_cast<uint8_t>(1 + (i % 4));
            }
            for (size_t i = 0; i < b.bytes.size(); ++i) {
                b.bytes[i] = (i % 2 == 0) ? 0 : static_cast<uint8_t>(10 + i);
            }
            std::vector<uint8_t> expected;
            for (const auto & c : EnumerateCoords(a_shape)) {
                const bool lhs = a.bytes[BroadcastCoordsIndex(c, a_shape)] != 0;
                const bool rhs = b.bytes[BroadcastCoordsIndex(c, b_shape)] != 0;
                bool       res = false;
                if (op == "And") {
                    res = lhs && rhs;
                } else if (op == "Or") {
                    res = lhs || rhs;
                } else {
                    res = lhs != rhs;
                }
                expected.push_back(res ? 1 : 0);
            }
            frames.push_back({
                { "a", a },
                { "b", b }
            });
            expected_frames.push_back(std::move(expected));
        }

        const auto results = RunGraphSequence(std::move(graph), frames, {}, 3);
        ASSERT_EQ(results.size(), expected_frames.size());
        for (size_t i = 0; i < results.size(); ++i) {
            EXPECT_EQ(results[i].at("y").dtype, core::dtype::kBool);
            EXPECT_EQ(results[i].at("y").bytes, expected_frames[i]) << "op=" << op << " frame=" << i;
        }
    }
}

TEST(OperatorLogical, CapabilityRejectsNonBoolInputs) {
    for (const std::string & op : { "Not", "And", "Or", "Xor" }) {
        GraphBuilder builder("bad_logical_" + op);
        builder.AddInput("a", { 2, 4 }, core::dtype::kUInt8);
        std::vector<std::string> inputs{ "a" };
        if (op != "Not") {
            builder.AddInput("b", { 2, 4 }, core::dtype::kUInt8);
            inputs.push_back("b");
        }
        builder.AddOutput("y", { 2, 4 }, core::dtype::kUInt8);
        builder.AddNode("op", op, inputs, { "y" });
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph)) << op;
    }
}

template <typename T> void VerifyBitwiseForType(DType dtype) {
    const Dims   shape{ 2, 3, 5 };
    const Dims   b_shape{ 3, 1 };
    const size_t n_a = static_cast<size_t>(core::ShapeSize(shape));
    const size_t n_b = static_cast<size_t>(core::ShapeSize(b_shape));

    std::vector<T> a_vals(n_a);
    std::vector<T> b_vals(n_b);
    for (size_t i = 0; i < n_a; ++i) {
        const uint64_t bits = (i == 0) ? 0ULL :
                              (i == 1) ? ~0ULL :
                              (i == 2) ? (1ULL << (sizeof(T) * 8 - 1)) :
                                         (0x5a3c96f1a5c3690fULL ^ (i * 0x9e3779b97f4a7c15ULL));
        a_vals[i]           = static_cast<T>(bits);
    }
    for (size_t i = 0; i < n_b; ++i) {
        const uint64_t bits = (i == 0) ? 0x0f0f0f0f0f0f0f0fULL :
                              (i == 1) ? 0xf0f0f0f0f0f0f0f0ULL :
                                         0xaa55aa55aa55aa55ULL;
        b_vals[i]           = static_cast<T>(bits);
    }

    const Tensor a_tensor = MakeTypedTensor<T>(dtype, shape, a_vals);
    const Tensor b_tensor = MakeTypedTensor<T>(dtype, b_shape, b_vals);

    // Unary BitwiseNot
    {
        GraphBuilder builder("bitwise_not");
        builder.AddInput("x", shape, dtype);
        builder.AddOutput("y", shape, dtype);
        builder.AddNode("op", "BitwiseNot", { "x" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto     actual = RunGraph(std::move(graph),
                                         {
                                         { "x", a_tensor }
        },
                                         {}, 3, "bitwise_unary");
        std::vector<T> expected(n_a);
        for (size_t i = 0; i < n_a; ++i) {
            expected[i] = static_cast<T>(~a_vals[i]);
        }
        EXPECT_EQ(actual.at("y").dtype, dtype);
        EXPECT_EQ(actual.at("y").shape, shape);
        EXPECT_EQ(actual.at("y").bytes, MakeTypedTensor<T>(dtype, shape, expected).bytes);
    }

    // Binary BitwiseAnd / BitwiseOr / BitwiseXor with broadcast
    for (const std::string & op : { "BitwiseAnd", "BitwiseOr", "BitwiseXor" }) {
        GraphBuilder builder("bitwise_" + op);
        builder.AddInput("a", shape, dtype);
        builder.AddInput("b", b_shape, dtype);
        builder.AddOutput("y", shape, dtype);
        builder.AddNode("op", op, { "a", "b" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto actual = RunGraph(std::move(graph),
                                     {
                                         { "a", a_tensor },
                                         { "b", b_tensor }
        },
                                     {}, 3);

        std::vector<T> expected;
        expected.reserve(n_a);
        for (const auto & c : EnumerateCoords(shape)) {
            const T lhs = a_vals[BroadcastCoordsIndex(c, shape)];
            const T rhs = b_vals[BroadcastCoordsIndex(c, b_shape)];
            if (op == "BitwiseAnd") {
                expected.push_back(static_cast<T>(lhs & rhs));
            } else if (op == "BitwiseOr") {
                expected.push_back(static_cast<T>(lhs | rhs));
            } else {
                expected.push_back(static_cast<T>(lhs ^ rhs));
            }
        }
        EXPECT_EQ(actual.at("y").dtype, dtype) << op;
        EXPECT_EQ(actual.at("y").shape, shape) << op;
        EXPECT_EQ(actual.at("y").bytes, MakeTypedTensor<T>(dtype, shape, expected).bytes) << op;
    }
}

TEST(OperatorBitwise, AllEightIntegerTypesUnaryAndBroadcastBinary) {
    VerifyBitwiseForType<int8_t>(core::dtype::kInt8);
    VerifyBitwiseForType<uint8_t>(core::dtype::kUInt8);
    VerifyBitwiseForType<int16_t>(core::dtype::kInt16);
    VerifyBitwiseForType<uint16_t>(core::dtype::kUInt16);
    VerifyBitwiseForType<int32_t>(core::dtype::kInt32);
    VerifyBitwiseForType<uint32_t>(core::dtype::kUInt32);
    VerifyBitwiseForType<int64_t>(core::dtype::kInt64);
    VerifyBitwiseForType<uint64_t>(core::dtype::kUInt64);
}

TEST(OperatorBitwise, CapabilityRejectsUnsupportedOpsetOrDtype) {
    // Opset < 18 rejected
    {
        GraphBuilder builder("bitwise_old_opset");
        builder.AddInput("x", { 4 }, core::dtype::kInt32);
        builder.AddOutput("y", { 4 }, core::dtype::kInt32);
        builder.AddNode("op", "BitwiseNot", { "x" }, { "y" }).SetSinceVersion(17);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
    // Float32 rejected
    {
        GraphBuilder builder("bitwise_float");
        builder.AddInput("a", { 4 }, core::dtype::kFloat32);
        builder.AddInput("b", { 4 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 4 }, core::dtype::kFloat32);
        builder.AddNode("op", "BitwiseAnd", { "a", "b" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
    // Bool rejected
    {
        GraphBuilder builder("bitwise_bool");
        DeclareTensorType(builder.AddInput("x", { 4 }, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 4 });
        DeclareTensorType(builder.AddOutput("y", { 4 }, core::dtype::kUInt8), ONNX_NAMESPACE::TensorProto_DataType_BOOL,
                          { 4 });
        builder.AddNode("op", "BitwiseNot", { "x" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
    // Mismatched dtypes rejected
    {
        GraphBuilder builder("bitwise_mismatch");
        builder.AddInput("a", { 4 }, core::dtype::kInt32);
        builder.AddInput("b", { 4 }, core::dtype::kUInt32);
        builder.AddOutput("y", { 4 }, core::dtype::kInt32);
        builder.AddNode("op", "BitwiseXor", { "a", "b" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
}

template <typename T> void VerifyBitShiftForType(DType dtype) {
    constexpr unsigned kBits     = sizeof(T) * 8;
    const auto         shift_ref = [](T x, T s, bool left) -> T {
        if (static_cast<uint64_t>(s) >= kBits) {
            return T(0);
        }
        return left ? static_cast<T>(x << s) : static_cast<T>(x >> s);
    };

    // Test both LEFT and RIGHT with (a) 2D broadcast rhs, (b) scalar lhs broadcast to vector rhs (non-commutative xv!).
    for (const std::string & dir : { "LEFT", "RIGHT" }) {
        const bool left = dir == "LEFT";
        // Case A: lhs {2, 6}, rhs {1, 6} (includes shift == 0, 1, kBits-1, kBits, kBits+5)
        {
            const Dims     a_shape{ 2, 6 }, b_shape{ 1, 6 };
            std::vector<T> a_vals{ static_cast<T>(0x01ULL),
                                   static_cast<T>(0xA5A5A5A5A5A5A5A5ULL),
                                   static_cast<T>(~0ULL),
                                   static_cast<T>(1ULL << (kBits - 1)),
                                   static_cast<T>(0x5A3C96F1A5C3690FULL),
                                   static_cast<T>(0x80ULL),
                                   static_cast<T>(0x0FULL),
                                   static_cast<T>(0xF0F0F0F0F0F0F0F0ULL),
                                   static_cast<T>(0x123456789ABCDEF0ULL),
                                   static_cast<T>(7ULL),
                                   static_cast<T>(0ULL),
                                   static_cast<T>(~0ULL) };
            std::vector<T> b_vals{
                T(0), T(1), T(3), static_cast<T>(kBits - 1), static_cast<T>(kBits), static_cast<T>(kBits + 5)
            };
            GraphBuilder builder("bitshift_" + dir);
            builder.AddInput("a", a_shape, dtype);
            builder.AddInput("b", b_shape, dtype);
            builder.AddOutput("y", a_shape, dtype);
            auto & n = builder.AddNode("sh", "BitShift", { "a", "b" }, { "y" });
            n.SetSinceVersion(11);
            n.AddAttribute("direction", dir);

            const auto     out = RunGraph(builder.Build(),
                                          {
                                          { "a", MakeTypedTensor<T>(dtype, a_shape, a_vals) },
                                          { "b", MakeTypedTensor<T>(dtype, b_shape, b_vals) }
            },
                                          {}, 3, "bitwise_binary");
            std::vector<T> expected(a_vals.size());
            for (size_t i = 0; i < a_vals.size(); ++i) {
                expected[i] = shift_ref(a_vals[i], b_vals[i % 6], left);
            }
            EXPECT_EQ(out.at("y").bytes, MakeTypedTensor<T>(dtype, a_shape, expected).bytes) << dir;
        }
        // Case B: scalar lhs {}, vector rhs {6} (non-commutative xv path)
        {
            const Dims     a_shape{}, b_shape{ 6 };
            std::vector<T> a_vals{ static_cast<T>(0xA5A5A5A5A5A5A5A5ULL) };
            std::vector<T> b_vals{
                T(0), T(1), T(2), static_cast<T>(kBits - 1), static_cast<T>(kBits), static_cast<T>(kBits + 3)
            };
            GraphBuilder builder("bitshift_xv_" + dir);
            builder.AddInput("a", a_shape, dtype);
            builder.AddInput("b", b_shape, dtype);
            builder.AddOutput("y", b_shape, dtype);
            auto & n = builder.AddNode("sh", "BitShift", { "a", "b" }, { "y" });
            n.SetSinceVersion(11);
            n.AddAttribute("direction", dir);

            const auto     out = RunGraph(builder.Build(),
                                          {
                                          { "a", MakeTypedTensor<T>(dtype, a_shape, a_vals) },
                                          { "b", MakeTypedTensor<T>(dtype, b_shape, b_vals) }
            },
                                          {}, 2, "bitwise_binary");
            std::vector<T> expected(b_vals.size());
            for (size_t i = 0; i < b_vals.size(); ++i) {
                expected[i] = shift_ref(a_vals[0], b_vals[i], left);
            }
            EXPECT_EQ(out.at("y").bytes, MakeTypedTensor<T>(dtype, b_shape, expected).bytes) << dir << " xv";
        }
    }
}

TEST(OperatorBitShift, ExecutesAllFourUnsignedTypesAndEnforcesCapability) {
    VerifyBitShiftForType<uint8_t>(core::dtype::kUInt8);
    VerifyBitShiftForType<uint16_t>(core::dtype::kUInt16);
    VerifyBitShiftForType<uint32_t>(core::dtype::kUInt32);
    VerifyBitShiftForType<uint64_t>(core::dtype::kUInt64);

    auto cap = [](DType dtype, const std::string & dir, int opset) {
        GraphBuilder b("cap_bitshift");
        b.AddInput("a", { 4 }, dtype);
        b.AddInput("b", { 4 }, dtype);
        b.AddOutput("y", { 4 }, dtype);
        auto & n = b.AddNode("sh", "BitShift", { "a", "b" }, { "y" });
        n.SetSinceVersion(opset);
        if (!dir.empty()) {
            n.AddAttribute("direction", dir);
        }
        auto g = b.Build();
        return operator_impl::IsDefaultNodeSupported(*g->GetSpineNodes().front(), *g);
    };
    EXPECT_TRUE(cap(core::dtype::kUInt32, "LEFT", 11));
    EXPECT_TRUE(cap(core::dtype::kUInt64, "RIGHT", 11));
    EXPECT_FALSE(cap(core::dtype::kInt32, "LEFT", 11));
    EXPECT_FALSE(cap(core::dtype::kInt8, "RIGHT", 11));
    EXPECT_FALSE(cap(core::dtype::kFloat32, "LEFT", 11));
    EXPECT_FALSE(cap(core::dtype::kUInt32, "", 11));
    EXPECT_FALSE(cap(core::dtype::kUInt32, "UP", 11));
    EXPECT_FALSE(cap(core::dtype::kUInt32, "LEFT", 10));
}

// =============================================================================
// Variadic N-ary elementwise operators (Sum / Mean / Max / Min)
// =============================================================================

TEST(OperatorNaryRegistry, RegistersIndependentPirNaryOps) {
    for (const auto * name : { "pd_op.sum_n", "pd_op.mean_n", "pd_op.max_n", "pd_op.min_n" }) {
        EXPECT_TRUE(operator_impl::OperatorManager::Has(name)) << name;
    }
}

TEST(OperatorNary, ExecutesSumMeanMaxMinWithMixedBroadcastAndSingleInput) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        const double tol = dtype == core::dtype::kFloat16 ? 1e-2 : 1e-5;
        // Single-input N=1 pass-through for all 4 ops
        for (const char * op : { "Sum", "Mean", "Max", "Min" }) {
            SCOPED_TRACE(std::string(op) + "_N1");
            const Dims   shape{ 2, 5 };
            GraphBuilder builder("nary_n1_" + std::string(op));
            builder.AddInput("x0", shape, dtype);
            builder.AddOutput("y", shape, dtype);
            builder.AddNode("nary", op, { "x0" }, { "y" }).SetSinceVersion(13);

            const std::vector<double> vals{ -3.5, -1.0, 0.0, 0.5, 2.25, 4.0, -0.25, 1.5, 3.0, -2.0 };
            const auto                output = RunGraph(builder.Build(),
                                                        {
                                             { "x0", MakeTensor(dtype, shape, vals) }
            },
                                                        {}, 3, "nary");
            ExpectTensorNear(output.at("y"), dtype, shape, vals, tol);
        }

        // 4-input mixed broadcast: {2, 1, 3}, {1, 4, 1}, {3}, {} -> {2, 4, 3}
        const Dims                s0{ 2, 1, 3 }, s1{ 1, 4, 1 }, s2{ 3 }, s3{}, out_shape{ 2, 4, 3 };
        const std::vector<double> v0{ 1.0, -2.0, 3.5, -4.0, 5.0, 0.5 };
        const std::vector<double> v1{ 0.25, -1.5, 2.0, 4.5 };
        const std::vector<double> v2{ -0.5, 1.5, -3.0 };
        const std::vector<double> v3{ 2.0 };

        for (const char * op : { "Sum", "Mean", "Max", "Min" }) {
            SCOPED_TRACE(std::string(op) + "_Broadcast4");
            GraphBuilder builder("nary_bcast4_" + std::string(op));
            builder.AddInput("x0", s0, dtype);
            builder.AddInput("x1", s1, dtype);
            builder.AddInput("x2", s2, dtype);
            builder.AddInput("x3", s3, dtype);
            builder.AddOutput("y", out_shape, dtype);
            builder.AddNode("nary", op, { "x0", "x1", "x2", "x3" }, { "y" }).SetSinceVersion(13);

            const auto output = RunGraph(builder.Build(),
                                         {
                                             { "x0", MakeTensor(dtype, s0, v0) },
                                             { "x1", MakeTensor(dtype, s1, v1) },
                                             { "x2", MakeTensor(dtype, s2, v2) },
                                             { "x3", MakeTensor(dtype, s3, v3) }
            },
                                         {}, 5, "nary");

            std::vector<double> expected;
            expected.reserve(2 * 4 * 3);
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 4; ++j) {
                    for (int k = 0; k < 3; ++k) {
                        const double a = v0[i * 3 + k];
                        const double b = v1[j];
                        const double c = v2[k];
                        const double d = v3[0];
                        if (std::string_view(op) == "Sum") {
                            expected.push_back(a + b + c + d);
                        } else if (std::string_view(op) == "Mean") {
                            expected.push_back((a + b + c + d) / 4.0);
                        } else if (std::string_view(op) == "Max") {
                            expected.push_back(std::max({ a, b, c, d }));
                        } else {
                            expected.push_back(std::min({ a, b, c, d }));
                        }
                    }
                }
            }
            ExpectTensorNear(output.at("y"), dtype, out_shape, expected, tol);
        }
    }
}

TEST(OperatorNary, Fp16MeanAccumulatesInFp32WithoutOverflow) {
    // 4 inputs each 20000.0 -> sum = 80000.0 (> FP16 max 65504), mean = 20000.0.
    const Dims   shape{ 2, 19 };
    GraphBuilder builder("nary_fp16_mean_acc");
    for (int i = 0; i < 4; ++i) {
        builder.AddInput("x" + std::to_string(i), shape, core::dtype::kFloat16);
    }
    builder.AddOutput("y", shape, core::dtype::kFloat16);
    builder.AddNode("mean", "Mean", { "x0", "x1", "x2", "x3" }, { "y" }).SetSinceVersion(13);

    const std::vector<double> vals(2 * 19, 20000.0);
    const auto                t      = MakeTensor(core::dtype::kFloat16, shape, vals);
    const auto                output = RunGraph(builder.Build(),
                                                {
                                     { "x0", t },
                                     { "x1", t },
                                     { "x2", t },
                                     { "x3", t }
    },
                                                {}, 3, "nary");
    ExpectTensorNear(output.at("y"), core::dtype::kFloat16, shape, vals, 1.0);
}

TEST(OperatorNary, FloatMaxMinPropagateNaNFromAnyInputSlot) {
    const Dims  shape{ 4 };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (const char * op : { "Max", "Min" }) {
        SCOPED_TRACE(op);
        GraphBuilder builder("nary_nan_" + std::string(op));
        builder.AddInput("x0", shape, core::dtype::kFloat32);
        builder.AddInput("x1", shape, core::dtype::kFloat32);
        builder.AddInput("x2", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kFloat32);
        builder.AddNode("nary", op, { "x0", "x1", "x2" }, { "y" }).SetSinceVersion(13);

        const auto output =
            RunGraph(builder.Build(),
                     {
                         { "x0", MakeTypedTensor<float>(core::dtype::kFloat32, shape, { nan, 1.0f, 2.0f, -5.0f }) },
                         { "x1", MakeTypedTensor<float>(core::dtype::kFloat32, shape, { 3.0f, nan, 4.0f, 1.0f })  },
                         { "x2", MakeTypedTensor<float>(core::dtype::kFloat32, shape, { 0.0f, 5.0f, nan, 2.0f })  }
        },
                     {}, 2, "nary");
        const auto got = ReadTypedTensor<float>(output.at("y"));
        ASSERT_EQ(got.size(), 4u);
        EXPECT_TRUE(std::isnan(got[0]));
        EXPECT_TRUE(std::isnan(got[1]));
        EXPECT_TRUE(std::isnan(got[2]));
        EXPECT_FLOAT_EQ(got[3], std::string_view(op) == "Max" ? 2.0f : -5.0f);
    }
}

template <typename T>
void RunIntegerMaxMinCase(DType dtype, const std::vector<T> & a, const std::vector<T> & b, const std::vector<T> & c) {
    const Dims shape{ 2, 3 };
    const Dims c_shape{ 1, 3 };
    for (const char * op : { "Max", "Min" }) {
        GraphBuilder builder("nary_int_" + std::string(op));
        builder.AddInput("x0", shape, dtype);
        builder.AddInput("x1", shape, dtype);
        builder.AddInput("x2", c_shape, dtype);
        builder.AddOutput("y", shape, dtype);
        builder.AddNode("nary", op, { "x0", "x1", "x2" }, { "y" }).SetSinceVersion(13);

        const auto output = RunGraph(builder.Build(),
                                     {
                                         { "x0", MakeTypedTensor<T>(dtype, shape,   a) },
                                         { "x1", MakeTypedTensor<T>(dtype, shape,   b) },
                                         { "x2", MakeTypedTensor<T>(dtype, c_shape, c) }
        },
                                     {}, 3, "nary");
        const auto got    = ReadTypedTensor<T>(output.at("y"));
        ASSERT_EQ(got.size(), 6u);
        for (size_t i = 0; i < 6; ++i) {
            const T cv  = c[i % 3];
            const T ref = std::string_view(op) == "Max" ? std::max({ a[i], b[i], cv }) : std::min({ a[i], b[i], cv });
            EXPECT_EQ(got[i], ref) << op << " idx=" << i;
        }
    }
}

TEST(OperatorNary, MaxMinSupportAllEightIntegerDtypesIncludingExactInt64AndUint64) {
    RunIntegerMaxMinCase<int8_t>(core::dtype::kInt8, { -128, -5, 0, 10, 127, -1 }, { -10, 20, -3, 10, 50, 127 },
                                 { -100, 0, 100 });
    RunIntegerMaxMinCase<uint8_t>(core::dtype::kUInt8, { 0, 5, 10, 200, 255, 128 }, { 10, 2, 255, 100, 10, 128 },
                                  { 50, 128, 250 });
    RunIntegerMaxMinCase<int16_t>(core::dtype::kInt16, { -32768, -100, 0, 500, 32767, -1 },
                                  { -1000, 200, -5, 500, 1000, 32767 }, { -5000, 0, 5000 });
    RunIntegerMaxMinCase<uint16_t>(core::dtype::kUInt16, { 0, 50, 100, 50000, 65535, 32768 },
                                   { 100, 20, 65535, 1000, 50, 32768 }, { 1000, 32768, 60000 });
    RunIntegerMaxMinCase<int32_t>(core::dtype::kInt32, { INT32_MIN, -100000, 0, 50000, INT32_MAX, -1 },
                                  { -1000000, 200000, -5, 50000, 100000, INT32_MAX }, { -500000, 0, 500000 });
    RunIntegerMaxMinCase<uint32_t>(core::dtype::kUInt32, { 0u, 50u, 100u, 3000000000u, UINT32_MAX, 1u << 31 },
                                   { 100u, 20u, UINT32_MAX, 1000u, 50u, 1u << 31 }, { 1000u, 1u << 31, 4000000000u });
    // Values above 2^53 test lossless 64-bit integer comparisons.
    constexpr int64_t  kBigI64 = (int64_t{ 1 } << 55) + 3;
    constexpr uint64_t kBigU64 = (uint64_t{ 1 } << 62) + 7;
    RunIntegerMaxMinCase<int64_t>(core::dtype::kInt64, { INT64_MIN, kBigI64, 0, -kBigI64, INT64_MAX, kBigI64 + 1 },
                                  { -10, kBigI64 + 1, kBigI64, -kBigI64 - 1, 10, kBigI64 },
                                  { kBigI64 + 2, 0, -kBigI64 });
    RunIntegerMaxMinCase<uint64_t>(core::dtype::kUInt64, { 0ull, kBigU64, 1ull, kBigU64 + 2, UINT64_MAX, kBigU64 + 1 },
                                   { 10ull, kBigU64 + 1, UINT64_MAX, kBigU64, 5ull, kBigU64 },
                                   { kBigU64 + 3, 1ull, UINT64_MAX - 1 });
}

TEST(OperatorNary, DynamicShapeRedispatchAndEmptyBroadcast) {
    // Dynamic shape sequence
    {
        constexpr auto dynamic = core::kSpineDynamicDim;
        GraphBuilder   builder("nary_dynamic");
        builder.AddInput("x0", { dynamic, 3 }, core::dtype::kFloat32);
        builder.AddInput("x1", { 1, 3 }, core::dtype::kFloat32);
        builder.AddInput("x2", { dynamic, 1 }, core::dtype::kFloat32);
        builder.AddOutput("y", { dynamic, 3 }, core::dtype::kFloat32);
        builder.AddNode("sum", "Sum", { "x0", "x1", "x2" }, { "y" }).SetSinceVersion(13);

        const auto x1      = MakeTensor(core::dtype::kFloat32, { 1, 3 }, { 10.0, 20.0, 30.0 });
        const auto results = RunGraphSequence(
            builder.Build(),
            {
                { { "x0", MakeTensor(core::dtype::kFloat32, { 2, 3 }, { 1, 2, 3, 4, 5, 6 }) },
                 { "x1", x1 },
                 { "x2", MakeTensor(core::dtype::kFloat32, { 2, 1 }, { 100, 200 }) } },
                { { "x0", MakeTensor(core::dtype::kFloat32, { 3, 3 }, { 1, 0, -1, 2, 0, -2, 3, 0, -3 }) },
                 { "x1", x1 },
                 { "x2", MakeTensor(core::dtype::kFloat32, { 3, 1 }, { 1, 2, 3 }) }  }
        },
            {}, 3, "nary");
        ExpectTensorNear(results[0].at("y"), core::dtype::kFloat32, { 2, 3 }, { 111, 122, 133, 214, 225, 236 }, 1e-5);
        ExpectTensorNear(results[1].at("y"), core::dtype::kFloat32, { 3, 3 }, { 12, 21, 30, 14, 22, 30, 16, 23, 30 },
                         1e-5);
    }
    // Empty broadcast {0, 1} + {1, 3} -> {0, 3}
    {
        GraphBuilder builder("nary_empty");
        builder.AddInput("x0", { 0, 1 }, core::dtype::kFloat32);
        builder.AddInput("x1", { 1, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 0, 3 }, core::dtype::kFloat32);
        builder.AddNode("sum", "Sum", { "x0", "x1" }, { "y" }).SetSinceVersion(13);

        const auto output = RunGraph(builder.Build(),
                                     {
                                         { "x0", Tensor{ core::dtype::kFloat32, { 0, 1 }, {} } },
                                         { "x1", MakeTensor(core::dtype::kFloat32, { 1, 3 }, { 1, 2, 3 }) }
        },
                                     {}, 2, "nary");
        ExpectTensorNear(output.at("y"), core::dtype::kFloat32, { 0, 3 }, {}, 0.0);
    }
}

TEST(OperatorNaryCapability, EnforcesOpsetDtypeAndBroadcastContracts) {
    auto check_nary = [](const std::string & op, DType dtype, const std::vector<Dims> & in_shapes,
                         const Dims & out_shape, int opset) {
        GraphBuilder             builder("cap_" + op);
        std::vector<std::string> names;
        for (size_t i = 0; i < in_shapes.size(); ++i) {
            const std::string name = "x" + std::to_string(i);
            builder.AddInput(name, in_shapes[i], dtype);
            names.push_back(name);
        }
        builder.AddOutput("y", out_shape, dtype);
        builder.AddNode("n", op, names, { "y" }).SetSinceVersion(opset);
        auto graph = builder.Build();
        return operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph);
    };

    // Valid cases
    EXPECT_TRUE(check_nary("Sum", core::dtype::kFloat32,
                           {
                               { 2, 1 },
                               { 1, 3 }
    },
                           { 2, 3 }, 13));
    EXPECT_TRUE(check_nary("Mean", core::dtype::kFloat16,
                           {
                               { 2, 3 },
                               { 2, 3 }
    },
                           { 2, 3 }, 6));
    EXPECT_TRUE(check_nary("Max", core::dtype::kInt32,
                           {
                               { 2, 1 },
                               { 3 }
    },
                           { 2, 3 }, 12));
    EXPECT_TRUE(check_nary("Min", core::dtype::kUInt64, { { 4 } }, { 4 }, 13));

    // Rejected cases: FP64, integer Sum/Mean, integer Max/Min before opset 12, opset 6 broadcast, incompatible shapes
    EXPECT_FALSE(check_nary("Sum", core::dtype::kFloat64,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Max", core::dtype::kFloat64,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Sum", core::dtype::kInt32,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Mean", core::dtype::kInt32,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Max", core::dtype::kBool,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 13));
    EXPECT_FALSE(check_nary("Max", core::dtype::kInt32,
                            {
                                { 2, 3 },
                                { 2, 3 }
    },
                            { 2, 3 }, 8));
    EXPECT_FALSE(check_nary("Sum", core::dtype::kFloat32,
                            {
                                { 2, 1 },
                                { 1, 3 }
    },
                            { 2, 3 }, 6));
    EXPECT_FALSE(check_nary("Sum", core::dtype::kFloat32,
                            {
                                { 2, 4 },
                                { 2, 3 }
    },
                            { 2, 4 }, 13));

    // Exp capability: FP16/FP32 accepted, FP64/INT32 rejected.
    for (const auto dtype :
         { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kFloat64, core::dtype::kInt32 }) {
        GraphBuilder builder("cap_exp");
        builder.AddInput("x", { 2, 4 }, dtype);
        builder.AddOutput("y", { 2, 4 }, dtype);
        builder.AddNode("e", "Exp", { "x" }, { "y" }).SetSinceVersion(13);
        auto       graph = builder.Build();
        const bool ok    = operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph);
        EXPECT_EQ(ok, dtype == core::dtype::kFloat32 || dtype == core::dtype::kFloat16);
    }
}

// =============================================================================
// Conditional selection (Where)
// =============================================================================

TEST(OperatorWhere, BroadcastsThreeOperandsWithConditionExtendingRank) {
    constexpr auto dtype = core::dtype::kFloat16;
    const Dims     condition_shape{ 2, 1, 3 }, x_shape{ 2, 1 }, y_shape{ 3 }, output_shape{ 2, 2, 3 };
    GraphBuilder   builder("where_broadcast");
    auto &         condition = builder.AddInput("condition", condition_shape, core::dtype::kUInt8);
    DeclareTensorType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, condition_shape);
    builder.AddInput("x", x_shape, dtype);
    builder.AddInput("y", y_shape, dtype);
    builder.AddOutput("out", output_shape, dtype);
    builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" }).SetSinceVersion(9);

    const auto output =
        RunGraph(builder.Build(),
                 {
                     { "condition", MakeTensor(core::dtype::kUInt8, condition_shape, { 1, 0, 1, 0, 1, 0 }) },
                     { "x",         MakeTensor(dtype,               x_shape,         { 10, 20 })           },
                     { "y",         MakeTensor(dtype,               y_shape,         { -1, -2, -3 })       }
    },
                 {}, 5);
    ExpectTensorNear(output.at("out"), dtype, output_shape, { 10, -2, 10, 20, -2, 20, -1, 10, -3, -1, 20, -3 }, 0);
}

TEST(OperatorWhere, RebindsCurrentMasksAndRebuildsBroadcastOnShapeChange) {
    constexpr auto dtype   = core::dtype::kInt32;
    constexpr auto dynamic = core::kSpineDynamicDim;
    GraphBuilder   builder("where_dynamic");
    builder.AddInput("condition", { dynamic, 1 }, core::dtype::kBool);
    builder.AddInput("x", { 2 }, dtype);
    builder.AddInput("y", {}, dtype);
    builder.AddOutput("out", { dynamic, 2 }, dtype);
    builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" }).SetSinceVersion(16);

    const auto x      = MakeTensor(dtype, { 2 }, { 5, 7 });
    const auto scalar = MakeTensor(dtype, {}, { -6 });
    const auto frame  = [&](const Dims & shape, std::vector<uint8_t> mask) {
        return TensorMap{
             { "condition", Tensor{ core::dtype::kBool, shape, std::move(mask) } },
             { "x",         x                                                    },
             { "y",         scalar                                               }
        };
    };
    const auto results = RunGraphSequence(builder.Build(),
                                          { frame({ 2, 1 }, { 1, 0 }), frame({ 2, 1 }, { 0, 1 }),
                                            frame({ 3, 1 }, { 0, 1, 0 }), frame({ 2, 1 }, { 1, 0 }) },
                                          {});
    ExpectTensorNear(results[0].at("out"), dtype, { 2, 2 }, { 5, 7, -6, -6 }, 0);
    ExpectTensorNear(results[1].at("out"), dtype, { 2, 2 }, { -6, -6, 5, 7 }, 0);
    ExpectTensorNear(results[2].at("out"), dtype, { 3, 2 }, { -6, -6, 5, 7, -6, -6 }, 0);
    ExpectTensorNear(results[3].at("out"), dtype, { 2, 2 }, { 5, 7, -6, -6 }, 0);
}

TEST(OperatorWhere, PreservesScalarInt64Bits) {
    constexpr auto dtype = core::dtype::kInt64;
    GraphBuilder   builder("where_scalar");
    auto &         condition = builder.AddInput("condition", {}, core::dtype::kBool);
    DeclareTensorType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, {});
    for (const auto * name : { "x", "y" }) {
        DeclareTensorType(builder.AddInput(name, {}, dtype), ONNX_NAMESPACE::TensorProto_DataType_INT64, {});
    }
    DeclareTensorType(builder.AddOutput("out", {}, dtype), ONNX_NAMESPACE::TensorProto_DataType_INT64, {});
    builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" }).SetSinceVersion(16);

    const auto x = MakeBytePatternTensor(dtype, {}, 71);
    const auto y = MakeBytePatternTensor(dtype, {}, 3);
    const auto results =
        RunGraphSequence(builder.Build(),
                         {
                             { { "condition", Tensor{ core::dtype::kBool, {}, { 1 } } }, { "x", x }, { "y", y } },
                             { { "condition", Tensor{ core::dtype::kBool, {}, { 0 } } }, { "x", x }, { "y", y } }
    },
                         {});
    ASSERT_EQ(results[0].at("out").dtype, dtype);
    EXPECT_TRUE(results[0].at("out").shape.empty());
    EXPECT_EQ(results[0].at("out").bytes, x.bytes);
    EXPECT_EQ(results[1].at("out").bytes, y.bytes);
}

TEST(OperatorWhere, BroadcastsUnitExtentToEmptyExtent) {
    constexpr auto dtype = core::dtype::kFloat32;
    const Dims     condition_shape{ 0, 1 }, x_shape{ 1, 3 }, y_shape{ 1 }, output_shape{ 0, 3 };
    GraphBuilder   builder("where_empty");
    builder.AddInput("condition", condition_shape, core::dtype::kBool);
    builder.AddInput("x", x_shape, dtype);
    builder.AddInput("y", y_shape, dtype);
    builder.AddOutput("out", output_shape, dtype);
    builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" });

    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "condition", Tensor{ core::dtype::kBool, condition_shape, {} } },
                                     { "x", MakeTensor(dtype, x_shape, { 1, 2, 3 }) },
                                     { "y", MakeTensor(dtype, y_shape, { 4 }) }
    },
                                 {});
    ExpectTensorNear(output.at("out"), dtype, output_shape, {}, 0);
}

TEST(OperatorWhere, AppliesAttentionMaskAcrossHeadsWithScalarData) {
    constexpr auto dtype = core::dtype::kFloat16;
    const Dims     mask_shape{ 1, 1, 4, 7 }, output_shape{ 1, 3, 4, 7 };
    Tensor         mask{ core::dtype::kBool, mask_shape, std::vector<uint8_t>(28) };
    for (size_t i = 0; i < mask.bytes.size(); ++i) {
        mask.bytes[i] = i % 3 != 0;
    }
    std::vector<double> scores(84), expected(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) {
        scores[i]   = i;
        expected[i] = mask.bytes[i % mask.bytes.size()] ? -128 : scores[i];
    }

    GraphBuilder builder("where_attention_mask");
    builder.AddInput("mask", mask_shape, mask.dtype);
    builder.AddInput("masked_value", { 1 }, dtype);
    builder.AddInput("scores", output_shape, dtype);
    builder.AddOutput("out", output_shape, dtype);
    builder.AddNode("where", "Where", { "mask", "masked_value", "scores" }, { "out" }).SetSinceVersion(16);
    const TensorMap inputs{
        { "mask", mask },
        { "masked_value", MakeTensor(dtype, { 1 }, { -128 }) },
        { "scores", MakeTensor(dtype, output_shape, scores) }
    };
    const auto output = RunGraph(builder.Build(), inputs, {}, 4);
    ExpectTensorNear(output.at("out"), dtype, output_shape, expected, 0);
}

TEST(OperatorWhere, SelectsCacheSlicesAcrossBatchesAndWorkers) {
    constexpr auto    dtype   = core::dtype::kFloat32;
    constexpr int64_t batches = 2, slots = 17, heads = 3, width = 8, slice = heads * width;
    const Dims        mask_shape{ 1, slots, 1, 1 }, update_shape{ batches, 1, heads, width };
    const Dims        cache_shape{ batches, slots, heads, width };
    Tensor            mask{ core::dtype::kBool, mask_shape, std::vector<uint8_t>(slots) };
    mask.bytes[3] = mask.bytes[8] = mask.bytes[16] = 1;
    std::vector<double> update(batches * slice), cache(batches * slots * slice), expected(cache.size());
    for (size_t i = 0; i < update.size(); ++i) {
        update[i] = 100 + i;
    }
    for (int64_t i = 0; i < static_cast<int64_t>(cache.size()); ++i) {
        const auto slot  = (i / slice) % slots;
        const auto batch = i / (slots * slice);
        cache[i]         = -1 - i;
        expected[i]      = mask.bytes[slot] ? update[batch * slice + i % slice] : cache[i];
    }

    GraphBuilder builder("where_cache_update");
    builder.AddInput("mask", mask_shape, mask.dtype);
    builder.AddInput("update", update_shape, dtype);
    builder.AddInput("cache", cache_shape, dtype);
    builder.AddOutput("out", cache_shape, dtype);
    builder.AddNode("where", "Where", { "mask", "update", "cache" }, { "out" }).SetSinceVersion(16);
    const TensorMap inputs{
        { "mask", mask },
        { "update", MakeTensor(dtype, update_shape, update) },
        { "cache", MakeTensor(dtype, cache_shape, cache) }
    };
    const auto output = RunGraph(builder.Build(), inputs, {}, 4);
    ExpectTensorNear(output.at("out"), dtype, cache_shape, expected, 0);
}

TEST(OperatorWhere, ChecksLogicalTypesAndBroadcastBeforePartitionCompilation) {
    constexpr auto dtype = core::dtype::kFloat32;
    const Dims     condition_shape{ 2, 1 }, x_shape{ 3 }, y_shape{ 1 }, output_shape{ 2, 3 };
    GraphBuilder   builder("where_capability");
    auto &         condition = builder.AddInput("condition", condition_shape, core::dtype::kUInt8);
    DeclareTensorType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, condition_shape);
    auto & x = builder.AddInput("x", x_shape, dtype);
    DeclareTensorType(x, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, x_shape);
    auto & y = builder.AddInput("y", y_shape, dtype);
    DeclareTensorType(y, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, y_shape);
    DeclareTensorType(builder.AddOutput("out", output_shape, dtype), ONNX_NAMESPACE::TensorProto_DataType_FLOAT,
                      output_shape);
    auto & node = builder.AddNode("where", "Where", { "condition", "x", "y" }, { "out" });
    node.SetSinceVersion(16);

    const auto graph = builder.Build();
    const auto check = [&](bool supported) {
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), supported);
    };
    check(true);
    DeclareTensorType(condition, ONNX_NAMESPACE::TensorProto_DataType_UINT8, condition_shape);
    check(false);
    DeclareTensorType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, condition_shape);
    y.SetType(core::dtype::kInt32);
    DeclareTensorType(y, ONNX_NAMESPACE::TensorProto_DataType_INT32, y_shape);
    check(false);
    y.SetType(dtype);
    DeclareTensorType(y, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, y_shape);
    auto * out        = node.OutputPtr(0);
    node.Outputs()[0] = nullptr;
    check(false);
    node.Outputs()[0] = out;

    // An unknown X extent cannot hide a conflict between condition and Y.
    const Dims dynamic_x{ core::kSpineDynamicDim };
    x.SetDim(dynamic_x);
    DeclareTensorType(x, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, dynamic_x);
    condition.SetDim({ 2, 3 });
    DeclareTensorType(condition, ONNX_NAMESPACE::TensorProto_DataType_BOOL, { 2, 3 });
    check(true);
    y.SetDim({ 4 });
    DeclareTensorType(y, ONNX_NAMESPACE::TensorProto_DataType_FLOAT, { 4 });
    check(false);
}
}  // namespace
}  // namespace spacemit::test
