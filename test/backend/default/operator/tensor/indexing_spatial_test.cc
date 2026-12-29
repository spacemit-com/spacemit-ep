// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "operator_test_utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

// =============================================================================
// Gather
// =============================================================================

struct GatherCase {
    DType data_dtype;
    DType index_dtype;
    Dims  indices;
};

class OperatorGather : public ::testing::TestWithParam<GatherCase> {};

TEST(OperatorGatherDense, ResidualRowsWithBatchAndNegativeIndex) {
    GraphBuilder b("project_rows");
    TensorMap    init;
    const auto   f32 = core::dtype::kFloat32;
    b.AddInput("x", { 2, 5, 3 }, f32);
    b.AddInput("skip", { 2, 5, 2 }, f32);
    AddInitializer(b, init, "w", f32, { 3, 2 }, { 1, -2, 3, 1, -1, 2 });
    AddInitializer(b, init, "index", core::dtype::kInt64, {}, { -2 });
    b.AddTensor("m", { 2, 5, 2 }, f32);
    b.AddTensor("sum", { 2, 5, 2 }, f32);
    b.AddOutput("y", { 2, 2 }, f32);
    b.AddNode("mm", "MatMul", { "x", "w" }, { "m" });
    b.AddNode("add", "Add", { "m", "skip" }, { "sum" });
    b.AddNode("select", "Gather", { "sum", "index" }, { "y" }).AddAttribute("axis", 1);

    std::vector<double> x(30), skip(20), expected;
    std::iota(x.begin(), x.end(), -10.);
    std::iota(skip.begin(), skip.end(), 2.);
    for (const auto row : { 3, 8 }) {
        expected.push_back(x[3 * row] + 3 * x[3 * row + 1] - x[3 * row + 2] + skip[2 * row]);
        expected.push_back(-2 * x[3 * row] + x[3 * row + 1] + 2 * x[3 * row + 2] + skip[2 * row + 1]);
    }
    TensorMap inputs;
    inputs["x"]       = MakeTensor(f32, { 2, 5, 3 }, x);
    inputs["skip"]    = MakeTensor(f32, { 2, 5, 2 }, skip);
    const auto actual = RunGraph(b.Build(), inputs, init, 3, "slice", 0);
    ExpectTensorNear(actual.at("y"), f32, { 2, 2 }, expected, 0);
}

TEST(OperatorGatherDense, LastAxisRowsSplitAcrossWorkers) {
    GraphBuilder builder("gather_dense_rows");
    TensorMap    initializers;
    builder.AddInput("x", { 4, 7 }, core::dtype::kFloat16);
    builder.AddOutput("y", { 4, 2, 3 }, core::dtype::kFloat16);
    AddInitializer(builder, initializers, "indices", core::dtype::kInt64, { 2, 3 }, { -1, 0, 2, 2, -7, 4 });
    auto & op = builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
    op.AddAttribute("axis", -1);

    const auto           input = MakeBytePatternTensor(core::dtype::kFloat16, { 4, 7 }, 19);
    std::vector<uint8_t> expected;
    const auto           bytes = core::DTypeBytes(input.dtype);
    for (int64_t row = 0; row < 4; ++row) {
        for (int index : { 6, 0, 2, 2, 0, 4 }) {
            const auto first = input.bytes.begin() + (row * 7 + index) * bytes;
            expected.insert(expected.end(), first, first + bytes);
        }
    }
    // Eight outputs per worker split the six-element rows at two different columns.
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers, 3, "gather");
    EXPECT_EQ(actual.at("y").bytes, expected);
}

TEST_P(OperatorGather, PreservesStorageAndLogicalIndexRank) {
    const auto        test  = GetParam();
    constexpr int64_t inner = 37;
    const Dims        shape{ 2, 5, inner };
    Dims              out_shape{ 2 };
    out_shape.insert(out_shape.end(), test.indices.begin(), test.indices.end());
    out_shape.push_back(inner);
    std::vector<double>         indices(core::ShapeSize(test.indices));
    const std::array<double, 4> pattern{ -1, 0, -3, 1 };
    for (size_t i = 0; i < indices.size(); ++i) {
        indices[i] = pattern[i % pattern.size()];
    }
    GraphBuilder builder("gather");
    TensorMap    initializers;
    builder.AddInput("x", shape, test.data_dtype);
    builder.AddOutput("y", out_shape, test.data_dtype);
    AddInitializer(builder, initializers, "indices", test.index_dtype, test.indices, indices);
    auto & op = builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
    op.AddAttribute("axis", -2);
    const auto input    = MakeBytePatternTensor(test.data_dtype, shape, 19);
    auto       expected = MakeBytePatternTensor(test.data_dtype, out_shape);
    const auto bytes    = core::DTypeBytes(test.data_dtype);
    for (int64_t outer = 0; outer < 2; ++outer) {
        for (size_t i = 0; i < indices.size(); ++i) {
            const int64_t index = static_cast<int64_t>(indices[i]) < 0 ? indices[i] + 5 : indices[i];
            std::memcpy(expected.bytes.data() + (outer * indices.size() + i) * inner * bytes,
                        input.bytes.data() + (outer * 5 + index) * inner * bytes, inner * bytes);
        }
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers, 3, test.indices.empty() ? "" : "gather");
    ASSERT_EQ(actual.at("y").shape, out_shape);
    ASSERT_EQ(actual.at("y").dtype, test.data_dtype);
    EXPECT_EQ(actual.at("y").bytes, expected.bytes);
}

std::vector<GatherCase> GatherCases() {
    std::vector<GatherCase> cases;
    for (auto data : { core::dtype::kInt8, core::dtype::kFloat16, core::dtype::kInt32, core::dtype::kInt64 }) {
        for (auto index : { core::dtype::kInt32, core::dtype::kInt64 }) {
            cases.push_back({
                data, index, { 2, 2 }
            });
        }
    }
    cases.push_back({ core::dtype::kInt64, core::dtype::kInt64, {} });
    cases.push_back({ core::dtype::kFloat32, core::dtype::kInt64, {} });
    cases.push_back({ core::dtype::kFloat32, core::dtype::kInt64, { 1 } });
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorGather, ::testing::ValuesIn(GatherCases()));

TEST(OperatorGatherDynamic, RuntimeIndicesAndDynamicShapesRebind) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    GraphBuilder   builder("gather_runtime_indices");
    TensorMap      initializers;
    AddInitializer(builder, initializers, "table", core::dtype::kFloat32, { 4, 3 },
                   { 10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42 });
    builder.AddInput("ids", { dynamic, dynamic }, core::dtype::kInt64);
    builder.AddOutput("y", { dynamic, dynamic, 3 }, core::dtype::kFloat32);
    builder.AddNode("gather", "Gather", { "table", "ids" }, { "y" }).AddAttribute("axis", 0);

    const auto results = RunGraphSequence(builder.Build(),
                                          {
                                              { { "ids", MakeTensor(core::dtype::kInt64, { 1, 2 }, { 2, -1 }) } },
                                              { { "ids", MakeTensor(core::dtype::kInt64, { 2, 2 }, { 0, 3, -4, 1 }) } },
                                              { { "ids", MakeTensor(core::dtype::kInt64, { 1, 2 }, { 1, 0 }) } },
                                          },
                                          initializers);
    ExpectTensorNear(results[0].at("y"), core::dtype::kFloat32, { 1, 2, 3 }, { 30, 31, 32, 40, 41, 42 }, 0);
    ExpectTensorNear(results[1].at("y"), core::dtype::kFloat32, { 2, 2, 3 },
                     { 10, 11, 12, 40, 41, 42, 10, 11, 12, 20, 21, 22 }, 0);
    ExpectTensorNear(results[2].at("y"), core::dtype::kFloat32, { 1, 2, 3 }, { 20, 21, 22, 10, 11, 12 }, 0);
}

TEST(OperatorGatherDynamic, ScalarGatherFromShapeVectorProducesRankZeroOutput) {
    GraphBuilder builder("gather_shape_scalar");
    TensorMap    initializers;
    builder.AddInput("shape_vec", { 3 }, core::dtype::kInt64);
    AddInitializer(builder, initializers, "idx", core::dtype::kInt64, {}, { 1 });
    builder.AddOutput("dim", {}, core::dtype::kInt64);
    builder.AddNode("gather", "Gather", { "shape_vec", "idx" }, { "dim" }).AddAttribute("axis", 0);

    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "shape_vec", MakeTensor(core::dtype::kInt64, { 3 }, { 2, 7, 560 }) }
    },
                                 initializers, 2, "gather");
    ASSERT_EQ(actual.at("dim").shape, Dims{});
    ExpectTensorNear(actual.at("dim"), core::dtype::kInt64, {}, { 7 }, 0);
}

TEST(OperatorGatherDynamic, ExtendedNumericDTypesRunOnDefault) {
    auto verify_dtype = []<typename T>(DLDataType dt, const std::vector<T> & table, const std::vector<T> & expected) {
        GraphBuilder builder("gather_ext_dtype");
        builder.AddInput("data", { 3, 2 }, dt);
        builder.AddInput("idx", { -1 }, core::dtype::kInt64);
        builder.AddOutput("y", { -1, 2 }, dt);
        auto & node = builder.AddNode("gather", "Gather", { "data", "idx" }, { "y" });
        node.AddAttribute("axis", 0);
        auto graph = builder.Build();
        EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(node, *graph));

        Tensor data_tensor{
            dt, { 3, 2 },
             std::vector<uint8_t>(table.size() * sizeof(T))
        };
        std::memcpy(data_tensor.bytes.data(), table.data(), data_tensor.bytes.size());
        const auto actual = RunGraph(
            std::move(graph),
            {
                { "data", std::move(data_tensor) },
                { "idx", MakeTensor(core::dtype::kInt64, { 2 }, { -1, 0 }) }
        },
            {}, 2, "gather");
        ASSERT_EQ(actual.at("y").shape, (Dims{ 2, 2 }));
        ASSERT_EQ(actual.at("y").bytes.size(), expected.size() * sizeof(T));
        std::vector<T> got(expected.size());
        std::memcpy(got.data(), actual.at("y").bytes.data(), actual.at("y").bytes.size());
        EXPECT_EQ(got, expected);
    };

    verify_dtype(core::dtype::kFloat64, std::vector<double>{ 1.25, -2.5, 3.75, 4.0, 5.5, -6.25 },
                 std::vector<double>{ 5.5, -6.25, 1.25, -2.5 });
    verify_dtype(core::dtype::kInt16, std::vector<int16_t>{ -1000, 2, 3, 4, -500, 32767 },
                 std::vector<int16_t>{ -500, 32767, -1000, 2 });
    verify_dtype(core::dtype::kUInt16, std::vector<uint16_t>{ 1, 2, 3, 4, 60000, 65535 },
                 std::vector<uint16_t>{ 60000, 65535, 1, 2 });
    verify_dtype(core::dtype::kUInt32, std::vector<uint32_t>{ 10u, 20u, 30u, 40u, 0x80000000u, 0xFFFFFFFFu },
                 std::vector<uint32_t>{ 0x80000000u, 0xFFFFFFFFu, 10u, 20u });
    verify_dtype(core::dtype::kUInt64,
                 std::vector<uint64_t>{ 1ULL, 2ULL, 3ULL, 4ULL, 0x100000000ULL, 0xFFFFFFFFFFFFFFFFULL },
                 std::vector<uint64_t>{ 0x100000000ULL, 0xFFFFFFFFFFFFFFFFULL, 1ULL, 2ULL });
}

// =============================================================================
// GatherElements
// =============================================================================

struct GatherElementsCase {
    DType   data_dtype;
    DType   index_dtype;
    int64_t axis;
};

Tensor ReferenceGatherElements(const Tensor &               data,
                               const Dims &                 indices_shape,
                               const std::vector<int64_t> & indices,
                               int64_t                      axis) {
    const int64_t rank       = static_cast<int64_t>(data.shape.size());
    const int64_t norm       = axis < 0 ? axis + rank : axis;
    const size_t  elem_bytes = core::DTypeBytes(data.dtype);
    const size_t  out_count  = static_cast<size_t>(core::ShapeSize(indices_shape));
    Tensor        out{ data.dtype, indices_shape, std::vector<uint8_t>(out_count * elem_bytes) };

    std::vector<int64_t> data_strides(rank, 1);
    for (int64_t d = rank - 2; d >= 0; --d) {
        data_strides[d] = data_strides[d + 1] * data.shape[d + 1];
    }

    for (size_t linear = 0; linear < out_count; ++linear) {
        int64_t rem        = static_cast<int64_t>(linear);
        int64_t src_linear = 0;
        for (int64_t d = rank - 1; d >= 0; --d) {
            int64_t coord = rem % indices_shape[d];
            rem /= indices_shape[d];
            if (d == norm) {
                int64_t idx = indices[linear];
                if (idx < 0) {
                    idx += data.shape[norm];
                }
                coord = idx;
            }
            src_linear += coord * data_strides[d];
        }
        std::memcpy(out.bytes.data() + linear * elem_bytes,
                    data.bytes.data() + static_cast<size_t>(src_linear) * elem_bytes, elem_bytes);
    }
    return out;
}

class OperatorGatherElements : public ::testing::TestWithParam<GatherElementsCase> {};

TEST_P(OperatorGatherElements, WidthDispatchedPreservesExactBytesAcrossAxesAndIndices) {
    const auto    test = GetParam();
    const Dims    data_shape{ 2, 4, 5 };
    const Dims    idx_shape{ 2, 3, 4 };
    const int64_t norm_axis = test.axis < 0 ? test.axis + 3 : test.axis;
    const int64_t axis_dim  = data_shape[norm_axis];

    const size_t         count = static_cast<size_t>(core::ShapeSize(idx_shape));
    std::vector<int64_t> idx_vals(count);
    std::vector<double>  idx_doubles(count);
    for (size_t i = 0; i < count; ++i) {
        // Mix non-negative and negative valid indices.
        const int64_t raw = static_cast<int64_t>((i * 5 + 1) % (2 * axis_dim)) - axis_dim;
        idx_vals[i]       = raw;
        idx_doubles[i]    = static_cast<double>(raw);
    }

    GraphBuilder builder("gather_elements");
    TensorMap    initializers;
    builder.AddInput("data", data_shape, test.data_dtype);
    builder.AddOutput("y", idx_shape, test.data_dtype);
    AddInitializer(builder, initializers, "indices", test.index_dtype, idx_shape, idx_doubles);
    builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" })
        .AddAttribute("axis", static_cast<int>(test.axis));

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

    const auto input    = MakeBytePatternTensor(test.data_dtype, data_shape, 31);
    const auto expected = ReferenceGatherElements(input, idx_shape, idx_vals, test.axis);
    const auto actual   = RunGraph(std::move(graph),
                                   {
                                     { "data", input }
    },
                                   initializers, 3, "gather_elements");

    ASSERT_EQ(actual.at("y").shape, idx_shape);
    ASSERT_EQ(actual.at("y").dtype, test.data_dtype);
    EXPECT_EQ(actual.at("y").bytes, expected.bytes);
}

std::vector<GatherElementsCase> GatherElementsCases() {
    std::vector<GatherElementsCase> cases;
    const std::array<DType, 12>     all_dtypes{
        core::dtype::kBool,    core::dtype::kInt8,    core::dtype::kUInt8,  core::dtype::kInt16,
        core::dtype::kUInt16,  core::dtype::kFloat16, core::dtype::kInt32,  core::dtype::kUInt32,
        core::dtype::kFloat32, core::dtype::kInt64,   core::dtype::kUInt64, core::dtype::kFloat64,
    };
    for (size_t i = 0; i < all_dtypes.size(); ++i) {
        const DType   idx_type = (i % 2 == 0) ? core::dtype::kInt64 : core::dtype::kInt32;
        const int64_t axis     = static_cast<int64_t>(i % 3) - 1;  // -1, 0, 1
        cases.push_back({ all_dtypes[i], idx_type, axis });
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorGatherElements, ::testing::ValuesIn(GatherElementsCases()));

TEST(OperatorGatherElementsDynamic, RuntimeIndicesAndDynamicRebind) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    GraphBuilder   builder("gather_elements_dynamic");
    builder.AddInput("data", { dynamic, dynamic, 4 }, core::dtype::kFloat16);
    builder.AddInput("indices", { dynamic, dynamic, 4 }, core::dtype::kInt64);
    builder.AddOutput("y", { dynamic, dynamic, 4 }, core::dtype::kFloat16);
    builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

    std::vector<TensorMap> frames;
    std::vector<Tensor>    expected;
    for (int64_t b : { 1, 3, 2 }) {
        const Dims   data_shape{ b, 5, 4 };
        const Dims   idx_shape{ b, 2, 4 };
        const auto   data  = MakeBytePatternTensor(core::dtype::kFloat16, data_shape, static_cast<uint8_t>(11 + b));
        const size_t count = static_cast<size_t>(core::ShapeSize(idx_shape));
        std::vector<int64_t> idx_vals(count);
        std::vector<double>  idx_doubles(count);
        for (size_t i = 0; i < count; ++i) {
            idx_vals[i]    = static_cast<int64_t>((i + b) % 10) - 5;
            idx_doubles[i] = static_cast<double>(idx_vals[i]);
        }
        expected.push_back(ReferenceGatherElements(data, idx_shape, idx_vals, 1));
        frames.push_back({
            { "data", data },
            { "indices", MakeTensor(core::dtype::kInt64, idx_shape, idx_doubles) }
        });
    }

    const auto results = RunGraphSequence(std::move(graph), frames, {}, 3, "gather_elements");
    ASSERT_EQ(results.size(), expected.size());
    for (size_t i = 0; i < results.size(); ++i) {
        EXPECT_EQ(results[i].at("y").shape, expected[i].shape);
        EXPECT_EQ(results[i].at("y").bytes, expected[i].bytes);
    }
}

TEST(OperatorGatherElementsEdge, EmptyOutputSucceeds) {
    GraphBuilder builder("gather_elements_empty");
    builder.AddInput("data", { 2, 4, 3 }, core::dtype::kFloat32);
    builder.AddInput("indices", { 2, 0, 3 }, core::dtype::kInt64);
    builder.AddOutput("y", { 2, 0, 3 }, core::dtype::kFloat32);
    builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);

    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "data", MakeBytePatternTensor(core::dtype::kFloat32, { 2, 4, 3 }, 5) },
                                     { "indices", Tensor{ core::dtype::kInt64, { 2, 0, 3 }, {} } }
    },
                                 {}, 2, "gather_elements");
    EXPECT_EQ(actual.at("y").shape, (Dims{ 2, 0, 3 }));
    EXPECT_TRUE(actual.at("y").bytes.empty());
}

TEST(OperatorGatherElementsEdge, EmptyInitializerWithNonemptyTrailingAxis) {
    GraphBuilder builder("empty_indices_initializer");
    builder.AddInput("data", { 2, 4, 3 }, core::dtype::kFloat32);
    builder.AddInitializer("indices", { 2, 0, 3 }, core::dtype::kInt64);
    builder.AddOutput("y", { 2, 0, 3 }, core::dtype::kFloat32);
    builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
    auto outputs = RunGraph(builder.Build(),
                            {
                                { "data", MakeBytePatternTensor(core::dtype::kFloat32, { 2, 4, 3 }, 5) }
    },
                            { { "indices", Tensor{ core::dtype::kInt64, { 2, 0, 3 }, {} } } }, 2, "gather_elements");
    EXPECT_EQ(outputs.at("y").shape, (Dims{ 2, 0, 3 }));
    EXPECT_TRUE(outputs.at("y").bytes.empty());
}

TEST(OperatorGatherElementsError, OutOfBoundsIndicesThrowNoSilentClamp) {
    for (const double bad_idx : { 4.0, -5.0 }) {
        // Runtime OOB index
        {
            GraphBuilder builder("ge_oob_runtime");
            builder.AddInput("data", { 2, 4 }, core::dtype::kFloat32);
            builder.AddInput("indices", { 2, 2 }, core::dtype::kInt64);
            builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
            builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
            EXPECT_ANY_THROW(
                RunGraph(builder.Build(),
                         {
                             { "data",    MakeBytePatternTensor(core::dtype::kFloat32, { 2, 4 }, 1)                     },
                             { "indices", MakeTensor(core::dtype::kInt64,              { 2, 2 }, { 0, bad_idx, 1, -1 }) }
            },
                         {}, 2));
        }
        // Constant OOB index
        {
            GraphBuilder builder("ge_oob_const");
            TensorMap    initializers;
            builder.AddInput("data", { 2, 4 }, core::dtype::kFloat32);
            builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
            AddInitializer(builder, initializers, "indices", core::dtype::kInt32, { 2, 2 }, { 0, bad_idx, 1, -1 });
            builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
            EXPECT_ANY_THROW(RunGraph(builder.Build(),
                                      {
                                          { "data", MakeBytePatternTensor(core::dtype::kFloat32, { 2, 4 }, 1) }
            },
                                      initializers, 2));
        }
    }
}

TEST(OperatorGatherElementsCapability, RejectsInvalidIndexTypeOrRankMismatch) {
    // Non-integer indices rejected
    {
        GraphBuilder builder("ge_bad_idx_dtype");
        builder.AddInput("data", { 2, 4 }, core::dtype::kFloat32);
        builder.AddInput("indices", { 2, 2 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 2 }, core::dtype::kFloat32);
        builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
    // Rank mismatch rejected
    {
        GraphBuilder builder("ge_rank_mismatch");
        builder.AddInput("data", { 2, 4, 3 }, core::dtype::kFloat32);
        builder.AddInput("indices", { 2, 4 }, core::dtype::kInt64);
        builder.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        builder.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", 1);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
}

// =============================================================================
// GridSample
// =============================================================================

TEST(OperatorGridSample, OnnxDefaultsUseHalfPixelsAndZeroOutsideEachChannel) {
    const Dims   x_shape{ 1, 2, 2, 3 }, grid_shape{ 1, 1, 4, 2 }, y_shape{ 1, 2, 1, 4 };
    GraphBuilder builder("half_pixel");
    builder.AddInput("x", x_shape, core::dtype::kFloat32);
    builder.AddInput("grid", grid_shape, core::dtype::kFloat16);
    builder.AddOutput("y", y_shape, core::dtype::kFloat32);
    builder.AddNode("sample", "GridSample", { "x", "grid" }, { "y" }).SetSinceVersion(20);

    // At (-1,-1) and (1,1) only one corner contributes, with weight 1/4.
    const auto x    = MakeTensor(core::dtype::kFloat32, x_shape, { 4, 8, 12, 16, 20, 24, -4, -8, -12, -16, -20, -24 });
    const auto grid = MakeTensor(core::dtype::kFloat16, grid_shape, { -1, -1, 0, 0, 1, 1, -3, 0 });
    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "x",    x    },
                                      { "grid", grid }
    },
                                  {}, 3, "grid_sample");
    ExpectTensorNear(outputs.at("y"), core::dtype::kFloat32, y_shape, { 1, 14, 6, 0, -1, -14, -6, 0 }, 0);
}

TEST(OperatorGridSample, NearestRoundsHalfToEvenOnTheNhwcPixelGrid) {
    const Dims   x_shape{ 2, 1, 5, 2 }, grid_shape{ 2, 1, 6, 2 }, y_shape{ 2, 1, 6, 2 };
    GraphBuilder builder("nearest_even");
    builder.AddInput("x", x_shape, core::dtype::kFloat16);
    builder.AddInput("grid", grid_shape, core::dtype::kFloat32);
    builder.AddOutput("y", y_shape, core::dtype::kFloat16);
    auto & node     = builder.AddNode("sample", "GridSample", { "x", "grid" }, { "y" });
    node.OpDomain() = framework::kMSInternalNHWCDomain;
    node.SetSinceVersion(16);
    node.AddAttribute("mode", std::string("nearest"));
    node.AddAttribute("align_corners", 1);

    // The sampled columns on the first image are -0.5, 0.5, 1.5, 2.5, 3.5, 4.5.
    const auto x    = MakeTensor(core::dtype::kFloat16, x_shape,
                                 { 1, 11, 2, 12, 3, 13, 4, 14, 5, 15, -1, -11, -2, -12, -3, -13, -4, -14, -5, -15 });
    const auto grid = MakeTensor(
        core::dtype::kFloat32, grid_shape,
        { -1.25, 0, -.75, 0, -.25, 0, .25, 0, .75, 0, 1.25, 0, 1.25, 0, .75, 0, .25, 0, -.25, 0, -.75, 0, 1e30, 0 });
    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "x",    x    },
                                      { "grid", grid }
    },
                                  {}, 3);
    ExpectTensorNear(outputs.at("y"), core::dtype::kFloat16, y_shape,
                     { 1, 11, 1, 11, 3, 13, 3, 13, 5, 15, 5, 15, -5, -15, -5, -15, -3, -13, -3, -13, -1, -11, 0, 0 },
                     0);
}

TEST(OperatorGridSample, RebindsInputsAndDerivesOutputExtentsFromTheNewGrid) {
    constexpr auto dynamic = core::kSpineDynamicDim;
    const auto     dtype   = core::dtype::kFloat32;
    GraphBuilder   builder("dynamic_grid");
    builder.AddInput("x", { 1, dynamic, dynamic, dynamic }, dtype);
    builder.AddInput("grid", { 1, dynamic, dynamic, 2 }, dtype);
    builder.AddOutput("y", { 1, dynamic, dynamic, dynamic }, dtype);
    auto & node = builder.AddNode("sample", "GridSample", { "x", "grid" }, { "y" });
    node.SetSinceVersion(16);
    node.AddAttribute("mode", std::string("bilinear"));
    node.AddAttribute("align_corners", 1);

    const auto a        = MakeTensor(dtype, { 1, 1, 2, 2 }, { 1, 2, 3, 4 });
    const auto b        = MakeTensor(dtype, { 1, 2, 1, 3 }, { 4, 5, 6, 7, 8, 9 });
    const auto corners  = MakeTensor(dtype, { 1, 1, 2, 2 }, { -1, -1, 1, 1 });
    const auto reversed = MakeTensor(dtype, { 1, 1, 2, 2 }, { 1, 1, -1, -1 });
    const auto column   = MakeTensor(dtype, { 1, 2, 1, 2 }, { 0, 0, -1, -1 });
    const auto outputs  = RunGraphSequence(builder.Build(),
                                           {
                                              { { "x", a }, { "grid", corners }  },
                                              { { "x", a }, { "grid", reversed } },
                                              { { "x", b }, { "grid", column }   },
                                              { { "x", a }, { "grid", corners }  }
    },
                                           {});
    ExpectTensorNear(outputs[0].at("y"), dtype, { 1, 1, 1, 2 }, { 1, 4 }, 0);
    ExpectTensorNear(outputs[1].at("y"), dtype, { 1, 1, 1, 2 }, { 4, 1 }, 0);
    ExpectTensorNear(outputs[2].at("y"), dtype, { 1, 2, 2, 1 }, { 5, 4, 8, 7 }, 0);
    ExpectTensorNear(outputs[3].at("y"), dtype, { 1, 1, 1, 2 }, { 1, 4 }, 0);
}

TEST(OperatorGridSample, BothBackendsRejectUnsupportedSamplingBeforeDispatch) {
    const auto   dtype = core::dtype::kFloat32;
    GraphBuilder builder("admission");
    builder.AddInput("x", { 2, 3, 4, 5 }, dtype);
    auto & grid = builder.AddInput("grid", { 2, 1, 7, 2 }, dtype);
    auto & out  = builder.AddOutput("y", { 2, 3, 1, 7 }, dtype);
    auto & node = builder.AddNode("sample", "GridSample", { "x", "grid" }, { "y" });
    node.SetSinceVersion(20);
    auto       graph = builder.Build();
    const auto check = [&](bool expected) {
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), expected);
        EXPECT_EQ(backend::SpineTileCompilerCapability::Support(node), expected);
    };
    node.AddAttribute("mode", std::string("linear"));
    check(true);
    node.Attributes().at("mode").set_s("cubic");
    check(false);
    node.Attributes().erase("mode");
    node.AddAttribute("padding_mode", std::string("reflection"));
    check(false);
    node.Attributes().erase("padding_mode");
    node.AddAttribute("align_corners", 2);
    check(false);
    node.Attributes().erase("align_corners");
    grid.SetDim({ 1, 1, 7, 2 });
    check(false);
    grid.SetDim({ 2, 1, 7, 3 });
    check(false);
    grid.SetDim({ 2, 1, 7, 2 });
    grid.SetType(core::dtype::kInt32);
    check(false);
    grid.SetType(dtype);
    out.SetDim({ 2, 3, 4, 5 });
    check(false);
}

// =============================================================================
// Resize (1D / 2D / 3D)
// =============================================================================

struct ResizeCase {
    int   rank;
    DType dtype;
    bool  linear, half_pixel, floor, qdq;
    bool  compact{ true };
};

int64_t ResizeCount(const Dims & shape) {
    return std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
}

std::vector<double> ResizeReference(const ResizeCase & test, const Tensor & tensor, const Dims & output) {
    const auto & input  = tensor.shape;
    auto         values = Values(tensor);
    if (test.qdq) {
        for (auto & x : values) {
            x = float(float(x - 3) * .125f);
        }
    }
    std::vector<double> result(ResizeCount(output));
    const auto          channels = input.back();
    const Dims          spatial(input.begin() + 1, input.end() - 1);
    for (int64_t index = 0; index < ResizeCount(output); ++index) {
        auto                left = index / channels;
        const auto          c    = index % channels;
        Dims                coordinate(test.rank), lower(test.rank), upper(test.rank);
        std::vector<double> weight(test.rank);
        for (int axis = test.rank - 1; axis >= 0; --axis) {
            coordinate[axis] = left % output[axis + 1];
            left /= output[axis + 1];
            const double scale  = double(output[axis + 1]) / input[axis + 1];
            const double source = test.half_pixel ? (coordinate[axis] + .5) / scale - .5 : coordinate[axis] / scale;
            const auto   lo     = int64_t(std::floor(source));
            weight[axis]        = source - lo;
            const auto clamp    = [&](int64_t x) {
                return std::clamp<int64_t>(x, 0, spatial[axis] - 1);
            };
            lower[axis] = clamp(test.linear || test.floor ? lo : lo + (weight[axis] > .5));
            upper[axis] = clamp(lo + 1);
        }
        const auto read = [&](const Dims & position) {
            int64_t offset = left;
            for (int axis = 0; axis < test.rank; ++axis) {
                offset = offset * spatial[axis] + position[axis];
            }
            return values[offset * channels + c];
        };
        double sum = 0;
        if (!test.linear) {
            sum = read(lower);
        } else {
            for (int corner = 0; corner < (1 << test.rank); ++corner) {
                auto   position = lower;
                double factor   = 1;
                for (int axis = 0; axis < test.rank; ++axis) {
                    const bool high = (corner >> (test.rank - axis - 1)) & 1;
                    if (high) {
                        position[axis] = upper[axis];
                    }
                    factor *= high ? weight[axis] : 1 - weight[axis];
                }
                sum += factor * read(position);
            }
        }
        if (test.qdq) {
            sum = std::clamp(std::nearbyint(float(sum) * 8.f) + 3.f, -128.f, 127.f);
        } else if (test.dtype == core::dtype::kInt8 && test.linear) {
            sum = std::round(sum);
        }
        result[index] = sum;
    }
    return result;
}

class OperatorResize : public ::testing::TestWithParam<ResizeCase> {};

TEST_P(OperatorResize, MatchesOnnxInterpolation) {
    const auto    test     = GetParam();
    const int64_t batch    = (test.compact && test.rank == 3) ? 1 : 2;
    const int64_t channels = test.compact ? 19 : 35;
    Dims          input{ batch };
    const Dims    spatial = test.rank == 1 ? Dims{ 7 } :
                            test.rank == 2 ? Dims{ 3, 7 } :
                            test.compact   ? Dims{ 2, 2, 3 } :
                                             Dims{ 2, 3, 7 };
    input.insert(input.end(), spatial.begin(), spatial.end());
    input.push_back(channels);
    auto                output = input;
    std::vector<double> scales(input.size(), 1);
    for (int axis = 0; axis < test.rank; ++axis) {
        scales[axis + 1] = axis + 1 == test.rank ? 3 : 2;
        output[axis + 1] *= int64_t(scales[axis + 1]);
    }
    std::vector<double> values(ResizeCount(input));
    for (int64_t i = 0; i < ResizeCount(input); ++i) {
        // Nonuniform scales introduce thirds. Avoid exact half-integer ties
        // in I8 linear so this tests interpolation, not F32/F64 accumulation
        // order at a discontinuous rounding boundary. Kernel tests cover
        // exactly representable half ties separately.
        values[i] = test.dtype == core::dtype::kInt8 ? (test.linear ? double(32 * (i % 7 - 3)) : double(i % 101 - 50)) :
                                                       double(i % 101 - 50) / 16;
    }
    Tensor       x = MakeTensor(test.dtype, input, values);
    GraphBuilder builder("resize_nd");
    TensorMap    initializers;
    builder.AddInput("x", input, test.dtype);
    AddInitializer(builder, initializers, "scales", core::dtype::kFloat32, { int64_t(scales.size()) }, scales);
    const auto  real   = test.qdq ? core::dtype::kFloat32 : test.dtype;
    std::string source = "x", destination = "y";
    if (test.qdq) {
        AddInitializer(builder, initializers, "scale", core::dtype::kFloat32, {}, { .125 });
        AddInitializer(builder, initializers, "zero", core::dtype::kInt8, {}, { 3 });
        builder.AddTensor("decoded", input, real);
        builder.AddTensor("resized", output, real);
        builder.AddNode("decode", "DequantizeLinear", { "x", "scale", "zero" }, { "decoded" });
        source      = "decoded";
        destination = "resized";
    }
    builder.AddOutput("y", output, test.dtype);
    auto & node     = builder.AddNode("resize", "Resize", { source, "", "scales" }, { destination });
    node.OpDomain() = framework::kMSInternalNHWCDomain;
    node.AddAttribute("mode", std::string(test.linear ? "linear" : "nearest"));
    node.AddAttribute("coordinate_transformation_mode", std::string(test.half_pixel ? "half_pixel" : "asymmetric"));
    node.AddAttribute("nearest_mode", std::string(test.floor ? "floor" : "round_prefer_floor"));
    if (test.qdq) {
        builder.AddNode("encode", "QuantizeLinear", { "resized", "scale", "zero" }, { "y" });
    }
    const auto expected = ResizeReference(test, x, output);
    const auto result   = RunGraph(builder.Build(),
                                   {
                                     { "x", x }
    },
                                   initializers);
    ExpectTensorNear(result.at("y"), test.dtype, output, expected,
                     test.dtype == core::dtype::kInt8    ? 0 :
                     test.dtype == core::dtype::kFloat16 ? .003 :
                                                           2e-5);
}

std::vector<ResizeCase> ResizeFastCases() {
    // Combinatorial slice covering every (rank, dtype) x {linear, nearest},
    // both coordinate modes, both nearest rounding modes, and QDQ on all 3 ranks.
    return {
        { 1, core::dtype::kFloat32, true,  true,  true,  false, true },
        { 1, core::dtype::kFloat32, false, false, false, false, true },
        { 1, core::dtype::kFloat16, true,  false, true,  false, true },
        { 1, core::dtype::kFloat16, false, true,  true,  false, true },
        { 1, core::dtype::kInt8,    true,  true,  true,  false, true },
        { 1, core::dtype::kInt8,    false, false, true,  false, true },
        { 1, core::dtype::kInt8,    false, true,  false, true,  true },

        { 2, core::dtype::kFloat32, true,  false, true,  false, true },
        { 2, core::dtype::kFloat32, false, true,  true,  false, true },
        { 2, core::dtype::kFloat16, true,  true,  true,  false, true },
        { 2, core::dtype::kFloat16, false, false, false, false, true },
        { 2, core::dtype::kInt8,    true,  false, true,  false, true },
        { 2, core::dtype::kInt8,    false, true,  false, false, true },
        { 2, core::dtype::kInt8,    false, true,  false, true,  true },

        { 3, core::dtype::kFloat32, true,  true,  true,  false, true },
        { 3, core::dtype::kFloat32, false, false, true,  false, true },
        { 3, core::dtype::kFloat16, true,  false, true,  false, true },
        { 3, core::dtype::kFloat16, false, true,  false, false, true },
        { 3, core::dtype::kInt8,    true,  true,  true,  false, true },
        { 3, core::dtype::kInt8,    false, false, false, false, true },
        { 3, core::dtype::kInt8,    false, true,  false, true,  true },
    };
}

std::vector<ResizeCase> ResizeFullCases() {
    const auto fast = ResizeFastCases();
    const auto same = [](const ResizeCase & a, const ResizeCase & b) {
        return a.rank == b.rank && a.dtype == b.dtype && a.linear == b.linear && a.half_pixel == b.half_pixel &&
               a.floor == b.floor && a.qdq == b.qdq;
    };
    std::vector<ResizeCase> result;
    for (int rank : { 1, 2, 3 }) {
        for (auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
            for (bool half : { false, true }) {
                const ResizeCase lin{ rank, dtype, true, half, true, false, false };
                if (std::none_of(fast.begin(), fast.end(), [&](const ResizeCase & f) { return same(f, lin); })) {
                    result.push_back(lin);
                }
                for (bool floor : { false, true }) {
                    const ResizeCase near{ rank, dtype, false, half, floor, false, false };
                    if (std::none_of(fast.begin(), fast.end(), [&](const ResizeCase & f) { return same(f, near); })) {
                        result.push_back(near);
                    }
                }
            }
        }
        result.push_back({ rank, core::dtype::kInt8, false, true, false, true, false });
    }
    return result;
}

std::string FormatResizeCaseName(const ::testing::TestParamInfo<ResizeCase> & info) {
    const auto & t = info.param;
    return "Resize" + std::to_string(t.rank) + "D_" +
           (t.dtype == core::dtype::kFloat32 ? "f32" :
            t.dtype == core::dtype::kFloat16 ? "f16" :
                                               "i8") +
           (t.linear ? "_linear" : "_nearest") + (t.half_pixel ? "_half" : "_asymmetric") +
           (t.floor ? "_floor" : "_round") + (t.qdq ? "_qdq" : "");
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorResize, ::testing::ValuesIn(ResizeFastCases()), FormatResizeCaseName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorResize, ::testing::ValuesIn(ResizeFullCases()), FormatResizeCaseName);

TEST(OperatorResizeSizes, MatchesOnnxInterpolationAcrossRanksAndDtypes) {
    struct SizesCase {
        int   rank;
        DType dtype;
        bool  linear, half_pixel, floor, empty_scales_tensor;
    };

    const std::vector<SizesCase> cases = {
        { 1, core::dtype::kFloat32, false, false, true,  false },
        { 2, core::dtype::kFloat32, false, false, true,  false }, // 4x nearest asymmetric floor
        { 2, core::dtype::kFloat16, false, false, true,  true  }, // empty 0-element scales initializer
        { 2, core::dtype::kFloat16, true,  true,  false, false },
        { 2, core::dtype::kInt8,    false, true,  false, false },
        { 3, core::dtype::kFloat32, true,  false, true,  false },
    };
    for (const auto & tc : cases) {
        Dims       input{ 1 };
        const Dims spatial = tc.rank == 1 ? Dims{ 5 } : tc.rank == 2 ? Dims{ 4, 6 } : Dims{ 2, 3, 4 };
        input.insert(input.end(), spatial.begin(), spatial.end());
        input.push_back(9);
        auto output = input;
        for (int axis = 0; axis < tc.rank; ++axis) {
            output[axis + 1] *= (tc.rank == 2 && !tc.linear) ? 4 : 2;
        }
        std::vector<double> values(ResizeCount(input));
        for (int64_t i = 0; i < ResizeCount(input); ++i) {
            values[i] = tc.dtype == core::dtype::kInt8 ? double(i % 97 - 48) : double(i % 97 - 48) / 16.0;
        }
        Tensor       x = MakeTensor(tc.dtype, input, values);
        GraphBuilder builder("resize_sizes_nd");
        TensorMap    initializers;
        builder.AddInput("x", input, tc.dtype);
        builder.AddOutput("y", output, tc.dtype);
        std::vector<double> sizes_vals(output.begin(), output.end());
        AddInitializer(builder, initializers, "sizes", core::dtype::kInt64, { int64_t(output.size()) }, sizes_vals);
        std::string scales_slot;
        if (tc.empty_scales_tensor) {
            AddInitializer(builder, initializers, "empty_scales", core::dtype::kFloat32, { 0 }, {});
            scales_slot = "empty_scales";
        }
        auto & node     = builder.AddNode("resize", "Resize", { "x", "", scales_slot, "sizes" }, { "y" });
        node.OpDomain() = framework::kMSInternalNHWCDomain;
        node.AddAttribute("mode", std::string(tc.linear ? "linear" : "nearest"));
        node.AddAttribute("coordinate_transformation_mode", std::string(tc.half_pixel ? "half_pixel" : "asymmetric"));
        node.AddAttribute("nearest_mode", std::string(tc.floor ? "floor" : "round_prefer_floor"));

        const ResizeCase  ref_case{ tc.rank, tc.dtype, tc.linear, tc.half_pixel, tc.floor, false, true };
        const auto        expected      = ResizeReference(ref_case, x, output);
        const std::string dispatch_name = tc.rank == 1 ? "resize1d" : tc.rank == 2 ? "resize2d" : "resize3d";
        const auto        result        = RunGraph(builder.Build(),
                                                   {
                                         { "x", x }
        },
                                                   initializers, 3, dispatch_name);
        ExpectTensorNear(result.at("y"), tc.dtype, output, expected,
                         tc.dtype == core::dtype::kInt8    ? 0 :
                         tc.dtype == core::dtype::kFloat16 ? .003 :
                                                             2e-5);
    }
}

TEST(OperatorResizeSizes, RejectsMismatchedSizesOrDualScalesAndSizes) {
    // 1. sizes disagrees with output shape
    {
        GraphBuilder builder("resize_sizes_mismatch");
        TensorMap    initializers;
        builder.AddInput("x", { 1, 4, 4, 9 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 8, 8, 9 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "sizes", core::dtype::kInt64, { 4 }, { 1, 16, 16, 9 });
        auto & node     = builder.AddNode("resize", "Resize", { "x", "", "", "sizes" }, { "y" });
        node.OpDomain() = framework::kMSInternalNHWCDomain;
        node.AddAttribute("mode", std::string("nearest"));
        node.AddAttribute("coordinate_transformation_mode", std::string("asymmetric"));
        node.AddAttribute("nearest_mode", std::string("floor"));
        Tensor x = MakeTensor(core::dtype::kFloat32, { 1, 4, 4, 9 }, std::vector<double>(144, 1.0));
        EXPECT_THROW(RunGraph(builder.Build(),
                              {
                                  { "x", x }
        },
                              initializers),
                     std::exception);
    }
    // 2. both non-empty scales and sizes provided
    {
        GraphBuilder builder("resize_dual_scales_sizes");
        TensorMap    initializers;
        builder.AddInput("x", { 1, 4, 4, 9 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 1, 8, 8, 9 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "scales", core::dtype::kFloat32, { 4 }, { 1, 2, 2, 1 });
        AddInitializer(builder, initializers, "sizes", core::dtype::kInt64, { 4 }, { 1, 8, 8, 9 });
        auto & node     = builder.AddNode("resize", "Resize", { "x", "", "scales", "sizes" }, { "y" });
        node.OpDomain() = framework::kMSInternalNHWCDomain;
        node.AddAttribute("mode", std::string("nearest"));
        Tensor x = MakeTensor(core::dtype::kFloat32, { 1, 4, 4, 9 }, std::vector<double>(144, 1.0));
        EXPECT_THROW(RunGraph(builder.Build(),
                              {
                                  { "x", x }
        },
                              initializers),
                     std::exception);
    }
}

TEST(OperatorResizeScaleBoundary, Supports32xAnd33xForBothScalesAndSizes) {
    const Dims          input{ 1, 2, 2, 4 };
    const Dims          output{ 1, 64, 66, 4 };  // H x32, W x33 across the 32/33 boundary
    std::vector<double> values(ResizeCount(input));
    for (int64_t i = 0; i < ResizeCount(input); ++i) {
        values[i] = double(i % 29 - 14) / 4.0;
    }
    const Tensor x = MakeTensor(core::dtype::kFloat32, input, values);

    for (bool use_sizes : { false, true }) {
        for (bool linear : { false, true }) {
            GraphBuilder builder("resize_32_33_boundary");
            TensorMap    initializers;
            builder.AddInput("x", input, core::dtype::kFloat32);
            builder.AddOutput("y", output, core::dtype::kFloat32);
            if (use_sizes) {
                const std::vector<double> sizes_vals(output.begin(), output.end());
                AddInitializer(builder, initializers, "sizes", core::dtype::kInt64, { 4 }, sizes_vals);
                auto & node     = builder.AddNode("resize", "Resize", { "x", "", "", "sizes" }, { "y" });
                node.OpDomain() = framework::kMSInternalNHWCDomain;
                node.AddAttribute("mode", std::string(linear ? "linear" : "nearest"));
                node.AddAttribute("coordinate_transformation_mode", std::string(linear ? "half_pixel" : "asymmetric"));
                node.AddAttribute("nearest_mode", std::string("floor"));
            } else {
                AddInitializer(builder, initializers, "scales", core::dtype::kFloat32, { 4 }, { 1.0, 32.0, 33.0, 1.0 });
                auto & node     = builder.AddNode("resize", "Resize", { "x", "", "scales" }, { "y" });
                node.OpDomain() = framework::kMSInternalNHWCDomain;
                node.AddAttribute("mode", std::string(linear ? "linear" : "nearest"));
                node.AddAttribute("coordinate_transformation_mode", std::string(linear ? "half_pixel" : "asymmetric"));
                node.AddAttribute("nearest_mode", std::string("floor"));
            }

            const ResizeCase ref_case{ 2, core::dtype::kFloat32, linear, linear, true, false, true };
            const auto       expected = ResizeReference(ref_case, x, output);
            const auto       result   = RunGraph(builder.Build(),
                                                 {
                                             { "x", x }
            },
                                                 initializers, 3, "resize2d");
            ExpectTensorNear(result.at("y"), core::dtype::kFloat32, output, expected, 2e-5);
        }
    }
}
}  // namespace
}  // namespace spacemit::test
