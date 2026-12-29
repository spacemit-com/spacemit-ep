// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/transforms/general/einsum_legalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include "spe_kernel_data_types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace spacemit::test {
namespace {

// ============================================================================
// MatMulInteger & DynamicQuantizeMatMul & Dequantized MatMul Regressions
// ============================================================================

TEST(OperatorMatMulInteger, PreservesExposedAccumulatorAndSharedScale) {
    using namespace core::dtype;
    GraphBuilder builder("scaled_integer_matmul");
    TensorMap    initializers;
    const Dims   shape{ 1, 2, 2 };
    builder.AddInput("x", shape, kFloat32);
    builder.AddTensor("q", shape, kUInt8);
    builder.AddTensor("scale", {}, kFloat32);
    builder.AddTensor("zp", {}, kUInt8);
    builder.AddNode("quantize", "DynamicQuantizeLinear", { "x" }, { "q", "scale", "zp" });
    AddInitializer(builder, initializers, "weight_scale", kFloat32, { 2 }, { -.5, .25 });
    builder.AddOutput("combined_scale", { 2 }, kFloat32);
    builder.AddNode("scales", "Mul", { "weight_scale", "scale" }, { "combined_scale" });

    const auto add_projection = [&](const std::string & name, const std::vector<double> & weight,
                                    const std::vector<double> & zero) {
        AddInitializer(builder, initializers, name + "_weight", kInt8, { 2, 2 }, weight);
        AddInitializer(builder, initializers, name + "_zero", kInt8, { 2 }, zero);
        builder.AddTensor(name + "_acc", shape, kInt32);
        builder.AddTensor(name + "_cast", shape, kFloat32);
        builder.AddOutput(name, shape, kFloat32);
        builder.AddNode(name + "_dot", "MatMulInteger", { "q", name + "_weight", "zp", name + "_zero" },
                        { name + "_acc" });
        builder.AddNode(name + "_float", "Cast", { name + "_acc" }, { name + "_cast" })
            .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
        builder.AddNode(name + "_rescale", "Mul", { "combined_scale", name + "_cast" }, { name });
    };
    add_projection("left", { 1, 2, 3, 4 }, { 0, 0 });
    add_projection("right", { 4, 2, 1, -2 }, { 1, -1 });
    builder.MarkOutput("left_acc");
    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    const TensorMap inputs{
        { "x", MakeTensor(kFloat32, shape, { -64, -.125, 1.125, 63.5 }) }
    };
    const auto outputs = RunGraph(std::move(graph), inputs, initializers);
    ExpectTensorNear(outputs.at("left_acc"), kInt32, shape, { -128, -256, 383, 512 }, 0);
    ExpectTensorNear(outputs.at("left"), kFloat32, shape, { 32, -32, -95.75, 64 }, 0);
    ExpectTensorNear(outputs.at("right"), kFloat32, shape, { 96, -48, -1.5, -15.125 }, 0);
    ExpectTensorNear(outputs.at("combined_scale"), kFloat32, { 2 }, { -.25, .125 }, 0);
}

TEST(OperatorMatMulInteger, AdmitsOnlyExactlyRepresentablePartialSums) {
    using namespace core::dtype;
    for (int64_t k : { 258, 259 }) {
        SCOPED_TRACE(k);
        GraphBuilder builder("integer_dot");
        builder.AddInput("a", { 1, k }, kUInt8);
        builder.AddInput("b", { k, 1 }, kUInt8);
        builder.AddOutput("sum", { 1, 1 }, kInt32);
        const auto & dot      = builder.AddNode("dot", "MatMulInteger", { "a", "b" }, { "sum" });
        auto         graph    = builder.Build();
        auto         imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        ASSERT_EQ(imported.program->block()->size(), 1u);
        auto * integer = imported.outputs.at(0).defining_op();
        ASSERT_EQ(integer->name(), "pd_op.matmul_integer");
        if (k == 259) {
            EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(dot, *graph));
            continue;
        }
        ASSERT_TRUE(operator_impl::IsDefaultNodeSupported(dot, *graph));
        const std::vector<double> codes(k, 255);
        const auto                outputs =
            RunGraph(std::move(graph),
                     {
                         { "a", MakeTensor(kUInt8, { 1, k }, codes) },
                         { "b", MakeTensor(kUInt8, { k, 1 }, codes) }
        },
                     {});
        ExpectTensorNear(outputs.at("sum"), kInt32, { 1, 1 }, { double(k * 255 * 255) }, 0);
    }
}

TEST(OperatorMatMulInteger, AdmitsLargeKWhenFusedWithDynamicQuantizeLinear) {
    using namespace core::dtype;
    constexpr int64_t k = 512;
    GraphBuilder      builder("large_k_dynq_matmul_integer");
    TensorMap         initializers;
    builder.AddInput("x", { 1, k }, kFloat32);
    builder.AddTensor("q", { 1, k }, kUInt8);
    builder.AddTensor("xs", {}, kFloat32);
    builder.AddTensor("xz", {}, kUInt8);
    builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q", "xs", "xz" });
    AddInitializer(builder, initializers, "w", kInt8, { k, 2 }, std::vector<double>(k * 2, 1.0));
    AddInitializer(builder, initializers, "ws", kFloat32, { 2 }, { 0.5, 0.25 });
    builder.AddTensor("acc", { 1, 2 }, kInt32);
    builder.AddTensor("acc_f", { 1, 2 }, kFloat32);
    builder.AddTensor("scale", { 2 }, kFloat32);
    builder.AddOutput("y", { 1, 2 }, kFloat32);
    const auto & dot = builder.AddNode("dot", "MatMulInteger", { "q", "w", "xz" }, { "acc" });
    builder.AddNode("cast", "Cast", { "acc" }, { "acc_f" }).AddAttribute("to", 1);
    builder.AddNode("mul_s", "Mul", { "xs", "ws" }, { "scale" });
    builder.AddNode("mul_y", "Mul", { "acc_f", "scale" }, { "y" });
    auto graph = builder.Build();
    ASSERT_TRUE(operator_impl::IsDefaultNodeSupported(dot, *graph));
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    const auto outputs = RunGraph(std::move(graph),
                                  {
                                      { "x", MakeTensor(kFloat32, { 1, k }, std::vector<double>(k, 1.0)) }
    },
                                  initializers);
    ExpectTensorNear(outputs.at("y"), kFloat32, { 1, 2 }, { k * 0.5, k * 0.25 }, 1e-2);
}

TEST(OperatorMatMulInteger, FusesPrivateDotWhilePreservingSharedUnsignedEncodingAndScale) {
    using namespace core::dtype;
    GraphBuilder builder("private_integer_projection");
    TensorMap    initializers;
    const Dims   shape{ 2, 2 };
    builder.AddInput("x", shape, kFloat32);
    builder.AddOutput("q", shape, kUInt8);
    builder.AddTensor("xs", {}, kFloat32);
    builder.AddTensor("xz", {}, kUInt8);
    builder.AddNode("encode", "DynamicQuantizeLinear", { "x" }, { "q", "xs", "xz" });
    AddInitializer(builder, initializers, "w", kInt8, shape, { 1, 2, 3, 4 });
    AddInitializer(builder, initializers, "ws", kFloat32, { 2 }, { .5, .25 });
    builder.AddOutput("scale", { 2 }, kFloat32);
    builder.AddNode("weight_scale", "Mul", { "ws", "xs" }, { "scale" });
    builder.AddTensor("acc", shape, kInt32);
    builder.AddNode("dot", "MatMulInteger", { "q", "w", "xz" }, { "acc" });
    builder.AddTensor("cast", shape, kFloat32);
    builder.AddNode("as_float", "Cast", { "acc" }, { "cast" })
        .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
    builder.AddOutput("y", shape, kFloat32);
    builder.AddNode("rescale", "Mul", { "scale", "cast" }, { "y" });
    const TensorMap first{
        { "x", MakeTensor(kFloat32, shape, { 0, .25, 1.75, 255 }) }
    };
    const TensorMap second{
        { "x", MakeTensor(kFloat32, shape, { -64, -.125, 1.125, 63.5 }) }
    };
    const auto outputs =
        RunGraphSequence(builder.Build(), { first, second }, initializers, 2, "matmul_mmt4d_constant_int8");
    ExpectTensorNear(outputs[0].at("q"), kUInt8, shape, { 0, 0, 2, 255 }, 0);
    ExpectTensorNear(outputs[0].at("scale"), kFloat32, { 2 }, { .5, .25 }, 0);
    ExpectTensorNear(outputs[0].at("y"), kFloat32, shape, { 0, 0, 383.5, 256 }, 0);
    ExpectTensorNear(outputs[1].at("q"), kUInt8, shape, { 0, 128, 130, 255 }, 0);
    ExpectTensorNear(outputs[1].at("scale"), kFloat32, { 2 }, { .25, .125 }, 0);
    ExpectTensorNear(outputs[1].at("y"), kFloat32, shape, { -32, -32, 95.75, 64 }, 0);
}

TEST(OperatorMatMulInteger, KeepsTheExplicitMultiplierOrderForRealOutputs) {
    using namespace core::dtype;
    for (const float scale : { .125f, -std::ldexp(1.f, -30) }) {
        GraphBuilder builder("scaled_integer_half");
        TensorMap    initializers;
        builder.AddInput("x", { 1, 2 }, kFloat32);
        builder.AddTensor("q", { 1, 2 }, kUInt8);
        builder.AddTensor("xs", {}, kFloat32);
        builder.AddTensor("xz", {}, kUInt8);
        builder.AddNode("encode", "DynamicQuantizeLinear", { "x" }, { "q", "xs", "xz" });
        AddInitializer(builder, initializers, "w", kInt8, { 2, 1 }, { 1, 3 });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { scale });
        builder.AddTensor("multiplier", {}, kFloat32);
        builder.AddNode("combine", "Mul", { "ws", "xs" }, { "multiplier" });
        builder.AddTensor("acc", { 1, 1 }, kInt32);
        builder.AddNode("dot", "MatMulInteger", { "q", "w", "xz" }, { "acc" });
        builder.AddTensor("cast", { 1, 1 }, kFloat32);
        builder.AddNode("as_float", "Cast", { "acc" }, { "cast" }).AddAttribute("to", 1);
        builder.AddTensor("real", { 1, 1 }, kFloat32);
        builder.AddNode("rescale", "Mul", { "cast", "multiplier" }, { "real" });
        builder.AddOutput("y", { 1, 1 }, kFloat16);
        builder.AddNode("half", "Cast", { "real" }, { "y" }).AddAttribute("to", 10);
        const float step   = scale < 0 ? std::ldexp(1.f, 30) : 1.f;
        const auto  result = RunGraph(builder.Build(),
                                      {
                                         { "x", MakeTensor(kFloat32, { 1, 2 }, { 0, 255 * step }) }
        },
                                      initializers, 2, "matmul_mmt4d_constant_int8");
        ExpectTensorNear(result.at("y"), kFloat16, { 1, 1 }, { 765 * (step * scale) }, 0);
    }
}

TEST(OperatorDynamicQuantizeMatMul, RefreshesActivationEncodingAndAppliesWeightScaleAndBias) {
    using namespace core::dtype;
    GraphBuilder builder("dynamic_quantize_matmul");
    TensorMap    initializers;
    builder.AddInput("a", { 2, 2 }, kFloat32);
    builder.AddOutput("y", { 2, 3 }, kFloat32);
    AddInitializer(builder, initializers, "b", kInt8, { 2, 3 }, { 2, 4, 8, 4, 6, 2 });
    AddInitializer(builder, initializers, "scale", kFloat32, { 3 }, { .5, .25, .125 });
    AddInitializer(builder, initializers, "bias", kFloat32, { 3 }, { 1, -2, 3 });
    auto & node     = builder.AddNode("dq_matmul", "DynamicQuantizeMatMul", { "a", "b", "scale", "", "bias" }, { "y" });
    node.OpDomain() = "com.microsoft";
    node.SetSinceVersion(1);

    const TensorMap first{
        { "a", MakeTensor(kFloat32, { 2, 2 }, { 0, .25, 1.75, 255 }) }
    };
    const TensorMap second{
        { "a", MakeTensor(kFloat32, { 2, 2 }, { -64, -.125, 1.125, 63.5 }) }
    };
    const TensorMap zero_point_tie{
        { "a", MakeTensor(kFloat32, { 2, 2 }, { -0.50000006f, 254.5, .25, 1.25 }) }
    };
    const TensorMap division_tie{
        { "a", MakeTensor(kFloat32, { 2, 2 }, { 0, 0.00058823527f, .1f, 0 }) }
    };
    const auto outputs = RunGraphSequence(builder.Build(), { first, second, zero_point_tie, division_tie },
                                          initializers, 3, "matmul_mmt4d_constant_int8");
    ASSERT_EQ(outputs.size(), 4u);
    ExpectTensorNear(outputs[0].at("y"), kFloat32, { 2, 3 }, { 1, -2, 3, 513, 382.5, 68.75 }, 0);
    ExpectTensorNear(outputs[1].at("y"), kFloat32, { 2, 3 }, { -63, -66, -61, 129, 94.25, 19.875 }, 0);
    ExpectTensorNear(outputs[2].at("y"), kFloat32, { 2, 3 }, { 508, 378, 65.5, 3, -.5, 3.25 }, 0);
    const float step = .1f / 255;
    ExpectTensorNear(outputs[3].at("y"), kFloat32, { 2, 3 },
                     { 1 + 2 * step, -2 + 1.5 * step, 3 + .25 * step, 1.1, -1.9, 3.1 }, 1e-6);
}

TEST(OperatorDynamicQuantizeMatMul, ConvertsF32EpilogueToFp16WithRuntimeEncoding) {
    using namespace core::dtype;
    GraphBuilder builder("dynamic_matmul_fp16_output");
    TensorMap    initializers;
    builder.AddInput("a", { 2, 2 }, kFloat32);
    builder.AddTensor("real", { 2, 3 }, kFloat32);
    builder.AddOutput("y", { 2, 3 }, kFloat16);
    AddInitializer(builder, initializers, "b", kInt8, { 2, 3 }, { 2, 4, 8, 4, 6, 2 });
    AddInitializer(builder, initializers, "scale", kFloat32, { 3 }, { .5, .25, .125 });
    AddInitializer(builder, initializers, "bias", kFloat32, { 3 }, { 1.0003, -2.0005, 3.0006 });
    auto & node     = builder.AddNode("matmul", "DynamicQuantizeMatMul", { "a", "b", "scale", "", "bias" }, { "real" });
    node.OpDomain() = "com.microsoft";
    node.SetSinceVersion(1);
    builder.AddNode("cast", "Cast", { "real" }, { "y" }).AddAttribute("to", 10);
    const TensorMap first{
        { "a", MakeTensor(kFloat32, { 2, 2 }, { 0, .25, 1.75, 255 }) }
    };
    const TensorMap second{
        { "a", MakeTensor(kFloat32, { 2, 2 }, { -64, -.125, 1.125, 63.5 }) }
    };
    const auto outputs =
        RunGraphSequence(builder.Build(), { first, second }, initializers, 3, "matmul_mmt4d_constant_int8");
    const auto half = [](std::vector<double> values) {
        for (auto & value : values) {
            value = static_cast<float>(static_cast<_spe_fp16_>(static_cast<float>(value)));
        }
        return values;
    };
    ExpectTensorNear(outputs[0].at("y"), kFloat16, { 2, 3 },
                     half({ 1.0003, -2.0005, 3.0006, 513.0003, 382.4995, 68.7506 }), 0);
    ExpectTensorNear(outputs[1].at("y"), kFloat16, { 2, 3 },
                     half({ -62.9997, -66.0005, -60.9994, 129.0003, 94.2495, 19.8756 }), 0);
}

TEST(OperatorDynamicQuantizeMatMul, AppliesTinyWeightScaleBeforeTheLiveActivationScale) {
    using namespace core::dtype;
    for (const float scale : { .5f, std::ldexp(1.f, -30) }) {
        GraphBuilder builder("decoded_matrix");
        TensorMap    initializers;
        builder.AddInput("x", { 2, 2 }, kFloat32);
        AddInitializer(builder, initializers, "codes", kInt8, { 2, 1 }, { 2, 4 });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { scale });
        AddInitializer(builder, initializers, "zero", kInt8, {}, { 0 });
        builder.AddTensor("weight", { 2, 1 }, kFloat32);
        builder.AddNode("decode", "DequantizeLinear", { "codes", "ws", "zero" }, { "weight" });
        builder.AddOutput("y", { 2, 1 }, kFloat32);
        builder.AddNode("dot", "MatMul", { "x", "weight" }, { "y" });
        const TensorMap frame{
            { "x", MakeTensor(kFloat32, { 2, 2 }, { 0, .25, 1.75, 255 }) }
        };
        const float step =
            std::nextafter(1.f / std::numeric_limits<float>::max(), std::numeric_limits<float>::infinity());
        const TensorMap tiny{
            { "x", MakeTensor(kFloat32, { 2, 2 }, { 0, step, 127 * step, 255 * step }) }
        };
        const auto results =
            RunGraphSequence(builder.Build(), { frame, tiny }, initializers, 2, "matmul_mmt4d_constant_int8");
        ExpectTensorNear(results[0].at("y"), kFloat32, { 2, 1 }, { 0, 1024 * scale }, 0);
        const auto scaled = [&](float dot) {
            return scale == .5f ? dot * (step * scale) : (dot * scale) * step;
        };
        ExpectTensorNear(results[1].at("y"), kFloat32, { 2, 1 }, { scaled(4), scaled(1274) }, 0);
    }
}

TEST(OperatorDynamicQuantizeMatMul, QuantizesTransposedHalfActivationAndStoresAfterRealBias) {
    using namespace core::dtype;
    GraphBuilder builder("half_transposed_matmul");
    TensorMap    initializers;
    builder.AddInput("x", { 2, 3 }, kFloat16);
    AddInitializer(builder, initializers, "w", kInt8, { 2, 1 }, { 2, 4 });
    AddInitializer(builder, initializers, "s", kFloat16, {}, { .5 });
    AddInitializer(builder, initializers, "z", kInt8, {}, { 0 });
    AddInitializer(builder, initializers, "bias", kFloat16, { 1 }, { .5 });
    builder.AddTensor("weight", { 2, 1 }, kFloat16);
    builder.AddNode("decode", "DequantizeLinear", { "w", "s", "z" }, { "weight" }).SetSinceVersion(19);
    builder.AddOutput("y", { 3, 1 }, kFloat16);
    builder.AddNode("dot", "Gemm", { "x", "weight", "bias" }, { "y" }).AddAttribute("transA", 1);
    const auto result = RunGraph(builder.Build(),
                                 {
                                     { "x", MakeTensor(kFloat16, { 2, 3 }, { 0, 1.75, 254, .25, 255, 1.25 }) }
    },
                                 initializers, 2, "matmul_mmt4d_constant_int8");
    ExpectTensorNear(result.at("y"), kFloat16, { 3, 1 }, { .5, 512.5, 256.5 }, 0);
}

TEST(OperatorMatmulDequant, Mmt4dAddClipsBeforeSameTypeResidualAndRebindsFrames) {
    using namespace core::dtype;
    for (bool conv : { false, true }) {
        for (auto dtype : { kFloat16, kFloat32 }) {
            for (double ws : { 0.125, 0x1p-14 }) {
                SCOPED_TRACE(::testing::Message() << "conv=" << conv << " f16=" << (dtype == kFloat16) << " ws=" << ws);
                GraphBuilder  b("mmt4d_dequant_add");
                TensorMap     init;
                constexpr int rows = 35, k = 3, n = 37;
                const Dims    xs = conv ? Dims{ 1, 5, 7, k } : Dims{ rows, k };
                const Dims    ys = conv ? Dims{ 1, 5, 7, n } : Dims{ rows, n };
                const Dims    wt = conv ? Dims{ n, k, 1, 1 } : Dims{ k, n };
                b.AddInput("x", xs, kInt8);
                b.AddInput("r", ys, dtype);
                std::vector<double> weights(k * n);
                for (int j = 0; j < n; ++j) {
                    for (int i = 0; i < k; ++i) {
                        weights[conv ? j * k + i : i * n + j] = (j + i) % 5 - 1;
                    }
                }
                AddInitializer(b, init, "w", kInt8, wt, weights);
                AddInitializer(b, init, "xs", kFloat32, {}, { .25 });
                AddInitializer(b, init, "ws", kFloat32, {}, { ws });
                AddInitializer(b, init, "xz", kInt8, {}, { 3 });
                AddInitializer(b, init, "wz", kInt8, {}, { 0 });
                b.AddTensor("xr", xs, kFloat32);
                b.AddTensor("wr", wt, kFloat32);
                b.AddTensor("raw", ys, kFloat32);
                b.AddTensor("clipped", ys, dtype);
                b.AddOutput("y", ys, dtype);
                b.AddOutput("r_copy", ys, dtype);
                b.AddNode("dx", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
                b.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" });
                auto & op = b.AddNode("project", conv ? "Conv" : "MatMul", { "xr", "wr" }, { "raw" });
                if (conv) {
                    op.OpDomain() = framework::kMSInternalNHWCDomain;
                    op.AddAttribute("kernel_shape", Dims{ 1, 1 });
                }
                if (dtype == kFloat16) {
                    b.AddTensor("half", ys, kFloat16);
                    b.AddNode("cast", "Cast", { "raw" }, { "half" }).AddAttribute("to", 10);
                }
                b.AddNode("relu", "Relu", { dtype == kFloat16 ? "half" : "raw" }, { "clipped" });
                b.AddNode("add", "Add", { "clipped", "r" }, { "y" });
                b.AddNode("observe", "Identity", { "r" }, { "r_copy" });

                std::vector<TensorMap>           frames;
                std::vector<std::vector<double>> expected, residuals;
                for (int seed : { 1, 4 }) {
                    std::vector<double> x(rows * k), r(rows * n), y(rows * n);
                    for (int i = 0; i < rows * k; ++i) {
                        x[i] = (i * 7 + seed) % 23 - 9;
                    }
                    for (int i = 0; i < rows; ++i) {
                        for (int j = 0; j < n; ++j) {
                            double dot = 0;
                            for (int t = 0; t < k; ++t) {
                                dot += (x[i * k + t] - 3) * weights[conv ? j * k + t : t * n + j];
                            }
                            const int idx = i * n + j;
                            r[idx]        = ((idx + seed) % 5 - 3) * .5 + (dtype == kFloat32 ? 0x1p-14 : 0.0);
                            y[idx]        = std::max(0.0, dot * .25 * ws) + r[idx];
                        }
                    }
                    frames.push_back({
                        { "x", MakeTensor(kInt8, xs, x) },
                        { "r", MakeTensor(dtype, ys, r) }
                    });
                    expected.push_back(Values(MakeTensor(dtype, ys, y)));
                    residuals.push_back(r);
                }
                const auto results = RunGraphSequence(
                    b.Build(), frames, init, 3,
                    conv ? "conv_nd_mmt4d_int8_with_binary" : "matmul_mmt4d_constant_int8_with_binary");
                for (size_t i = 0; i < results.size(); ++i) {
                    ExpectTensorNear(results[i].at("y"), dtype, ys, expected[i], 0);
                    ExpectTensorNear(results[i].at("r_copy"), dtype, ys, residuals[i], 0);
                }
            }
        }
    }
}

TEST(OperatorMatmulDequant, RuntimeAsymmetricRhsKeepsRealRangeAndBothZeroPointCorrections) {
    using namespace core::dtype;
    for (const auto dtype : { kFloat16, kFloat32 }) {
        for (const bool per_column : { false, true }) {
            GraphBuilder builder("runtime_rhs_real_output");
            TensorMap    initializers;
            builder.AddInput("a", { 2, 3 }, kInt8);
            builder.AddInput("b", { 3, 2 }, kInt8);
            AddInitializer(builder, initializers, "as", dtype, {}, { 4 });
            AddInitializer(builder, initializers, "az", kInt8, {}, { -3 });
            if (per_column) {
                AddInitializer(builder, initializers, "bs", dtype, { 2 }, { 2, .5 });
                AddInitializer(builder, initializers, "bz", kInt8, { 2 }, { -1, -1 });
            } else {
                AddInitializer(builder, initializers, "bs", dtype, {}, { 2 });
                AddInitializer(builder, initializers, "bz", kInt8, {}, { -1 });
            }
            builder.AddTensor("ar", { 2, 3 }, dtype);
            builder.AddTensor("br", { 3, 2 }, dtype);
            builder.AddNode("decode_a", "DequantizeLinear", { "a", "as", "az" }, { "ar" }).SetSinceVersion(19);
            auto & wdq = builder.AddNode("decode_b", "DequantizeLinear", { "b", "bs", "bz" }, { "br" });
            wdq.SetSinceVersion(19);
            if (per_column) {
                wdq.AddAttribute("axis", 1);
            }
            builder.AddOutput("y", { 2, 2 }, dtype);
            builder.AddNode("dot", "MatMul", { "ar", "br" }, { "y" });
            const TensorMap first{
                { "a", MakeTensor(kInt8, { 2, 3 }, { 1, 2, 3, 4, 5, 6 })   },
                { "b", MakeTensor(kInt8, { 3, 2 }, { 2, 1, 4, 7, -4, -2 }) }
            };
            auto second    = first;
            second.at("b") = MakeTensor(kInt8, { 3, 2 }, { -4, -3, -6, -9, 2, 0 });
            const auto results =
                RunGraphSequence(builder.Build(), { first, second }, initializers, 2, "matmul_mmt4d_int8");
            const double second_channel = per_column ? 2 : 8;
            ExpectTensorNear(results[0].at("y"), dtype, { 2, 2 },
                             { 152, 42 * second_channel, 272, 69 * second_channel }, 0);
            ExpectTensorNear(results[1].at("y"), dtype, { 2, 2 },
                             { -152, -42 * second_channel, -272, -69 * second_channel }, 0);
        }
    }
}

TEST(OperatorMatmulDequant, LiveActivationAndRhsRefreshWhileTheSharedFloatOutputKeepsItsPrecision) {
    using namespace core::dtype;
    GraphBuilder builder("runtime_two_frames");
    TensorMap    initializers;
    builder.AddInput("a", { 2, 2 }, kFloat32);
    builder.AddInput("b", { 2, 1 }, kInt8);
    constexpr float scale = .501f;
    AddInitializer(builder, initializers, "bs", kFloat32, {}, { scale });
    AddInitializer(builder, initializers, "bz", kInt8, {}, { -2 });
    builder.AddTensor("br", { 2, 1 }, kFloat32);
    builder.AddNode("decode_b", "DequantizeLinear", { "b", "bs", "bz" }, { "br" });
    builder.AddOutput("y", { 2, 1 }, kFloat32);
    builder.AddNode("dot", "MatMul", { "a", "br" }, { "y" });
    builder.AddOutput("half", { 2, 1 }, kFloat16);
    builder.AddNode("cast", "Cast", { "y" }, { "half" }).AddAttribute("to", 10);
    const TensorMap first{
        { "a", MakeTensor(kFloat32, { 2, 2 }, { 0, .25, 1.75, 255 }) },
        { "b", MakeTensor(kInt8,    { 2, 1 }, { 0, 2 })              }
    };
    const TensorMap second{
        { "a", MakeTensor(kFloat32, { 2, 2 }, { -64, -.125, 1.125, 63.5 }) },
        { "b", MakeTensor(kInt8,    { 2, 1 }, { 2, 0 })                    }
    };
    const auto result = RunGraphSequence(builder.Build(), { first, second }, initializers, 2, "matmul_mmt4d_int8");
    const std::array<std::vector<double>, 2> expected{
        { { 0, 1024 * scale }, { -256 * scale, 131 * scale } }
    };
    for (size_t i = 0; i < expected.size(); ++i) {
        ExpectTensorNear(result[i].at("y"), kFloat32, { 2, 1 }, expected[i], 0);
        ExpectTensorNear(result[i].at("half"), kFloat16, { 2, 1 }, Values(MakeTensor(kFloat16, { 2, 1 }, expected[i])),
                         0);
    }
}

TEST(OperatorMatmulDequant, PreservesRuntimeColumnDecodesThatCannotMoveAfterTheDot) {
    using namespace core::dtype;
    for (const bool differing_zeros : { false, true }) {
        GraphBuilder builder("per_column_decode");
        TensorMap    initializers;
        builder.AddInput("a", { 1, 2 }, kFloat16);
        builder.AddInput("b", { 2, 2 }, kInt8);
        const float scale       = static_cast<float>(_spe_fp16_(differing_zeros ? .5f : .1f));
        const int   second_zero = differing_zeros ? -2 : 0;
        AddInitializer(builder, initializers, "s", kFloat16, { 2 }, { 1, scale });
        AddInitializer(builder, initializers, "z", kInt8, { 2 }, { 0, double(second_zero) });
        builder.AddTensor("br", { 2, 2 }, kFloat16);
        auto & dq = builder.AddNode("decode", "DequantizeLinear", { "b", "s", "z" }, { "br" });
        dq.SetSinceVersion(19);
        dq.AddAttribute("axis", 1);
        builder.AddOutput("y", { 1, 2 }, kFloat16);
        builder.AddNode("dot", "MatMul", { "a", "br" }, { "y" });
        const TensorMap frame{
            { "a", MakeTensor(kFloat16, { 1, 2 }, { .5, 1.5 })       },
            { "b", MakeTensor(kInt8,    { 2, 2 }, { 3, 11, -1, 13 }) }
        };
        const auto result = RunGraph(builder.Build(), frame, initializers, 2, "matmul_mmt4d");
        const auto decode = [&](int code) {
            return static_cast<float>(_spe_fp16_((code - second_zero) * scale));
        };
        ExpectTensorNear(result.at("y"), kFloat16, { 1, 2 },
                         Values(MakeTensor(kFloat16, { 1, 2 }, { 0, .5 * decode(11) + 1.5 * decode(13) })), 0);
    }
}

TEST(OperatorMatmulRank, PromotesOnlyVectorAxesAndBroadcastsConstantBatches) {
    using namespace core::dtype;
    const auto run = [](const char * name, DType dtype, const Dims & a_shape, const Dims & b_shape,
                        const Dims & y_shape, const std::vector<double> & lhs, std::vector<double> rhs,
                        const std::vector<double> & expected, bool constant_b) {
        SCOPED_TRACE(name);
        const bool   quantized = dtype == kInt8;
        GraphBuilder builder(name);
        TensorMap    inputs, initializers;
        if (quantized) {
            for (auto & value : rhs) {
                value -= 3;
            }
        }
        builder.AddInput("a", a_shape, dtype);
        inputs.emplace("a", MakeTensor(dtype, a_shape, lhs));
        if (constant_b) {
            AddInitializer(builder, initializers, "b", dtype, b_shape, rhs);
        } else {
            builder.AddInput("b", b_shape, dtype);
            inputs.emplace("b", MakeTensor(dtype, b_shape, rhs));
        }
        builder.AddOutput("y", y_shape, dtype);
        if (quantized) {
            AddInitializer(builder, initializers, "scale", kFloat32, {}, { 1 });
            AddInitializer(builder, initializers, "zero", kInt8, {}, { 0 });
            AddInitializer(builder, initializers, "bz", kInt8, {}, { -3 });
            builder.AddTensor("ar", a_shape, kFloat32);
            builder.AddTensor("br", b_shape, kFloat32);
            builder.AddTensor("yr", y_shape, kFloat32);
            builder.AddNode("da", "DequantizeLinear", { "a", "scale", "zero" }, { "ar" });
            builder.AddNode("db", "DequantizeLinear", { "b", "scale", "bz" }, { "br" });
            builder.AddNode("mm", "MatMul", { "ar", "br" }, { "yr" });
            builder.AddNode("q", "QuantizeLinear", { "yr", "scale", "zero" }, { "y" });
        } else {
            builder.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
        }
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto outputs = RunGraph(std::move(graph), inputs, initializers, 2, quantized ? "matmul_mmt4d_int8" : "");
        ExpectTensorNear(outputs.at("y"), dtype, y_shape, expected, 0);
    };
    run("dot", kFloat32, { 3 }, { 3 }, {}, { 1, 2, 3 }, { 2, -1, 3 }, { 9 }, false);
    run("vector_batch", kFloat16, { 3 }, { 1, 3, 2 }, { 1, 2 }, { 1, 2, -1 }, { 2, -1, 3, 4, 5, -2 }, { 3, 9 }, true);
    run("vector_matrix_asymmetric", kInt8, { 3 }, { 3, 2 }, { 2 }, { 1, 2, -1 }, { 2, -1, 3, 4, 5, -2 }, { 3, 9 },
        true);
    run("batch_vector", kInt8, { 1, 2, 3 }, { 3 }, { 1, 2 }, { 1, 2, 3, 4, 5, 6 }, { 2, -1, 3 }, { 9, 21 }, true);
    run("constant_cross_broadcast", kInt8, { 2, 1, 1, 2 }, { 1, 2, 2, 1 }, { 2, 2, 1, 1 }, { 1, 2, 3, 4 },
        { 1, 0, 2, -1 }, { 1, 0, 3, 2 }, true);
    run("quantized_dot", kInt8, { 3 }, { 3 }, {}, { 1, 2, 3 }, { 2, -1, 3 }, { 9 }, false);
    run("empty_reduction", kFloat32, { 2, 0 }, { 0, 3 }, { 2, 3 }, {}, {}, { 0, 0, 0, 0, 0, 0 }, true);
    run("rank_nine_weight", kFloat32, { 2 }, { 2, 1, 1, 1, 1, 1, 1, 2, 1 }, { 2, 1, 1, 1, 1, 1, 1, 1 }, { 1, 2 },
        { 2, -1, 3, 4 }, { 0, 11 }, true);
}

TEST(OperatorMatmulRank, ConstantAndRuntimeWeightsShareShapeValidation) {
    using namespace core::dtype;
    for (bool constant_b : { false, true }) {
        const auto admitted = [constant_b](const Dims & a, const Dims & b, const Dims & y) {
            GraphBuilder builder("matmul_shape_validation");
            builder.AddInput("a", a, kFloat32);
            if (constant_b) {
                builder.AddInitializer("b", b, kFloat32);
            } else {
                builder.AddInput("b", b, kFloat32);
            }
            builder.AddOutput("y", y, kFloat32);
            auto & node  = builder.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
            auto   graph = builder.Build();
            return operator_impl::IsDefaultNodeSupported(node, *graph);
        };
        EXPECT_TRUE(admitted({ 3 }, { 2, 3, 1 }, { 2, 1 }));
        EXPECT_FALSE(admitted({ 3 }, {}, { 3 }));
        EXPECT_FALSE(admitted({ 2, 3 }, { 4 }, { 2 }));
        EXPECT_FALSE(admitted({ 2, 1, 3 }, { 4, 3, 1 }, { 2, 1, 1 }));
        EXPECT_FALSE(admitted({ 3 }, { 3 }, { 1 }));
    }
}

TEST(OperatorMatmulRank, AsymmetricConstantGemmAppliesRowCorrectionAndColumnBiasBeforeRounding) {
    using namespace core::dtype;
    GraphBuilder builder("asymmetric_gemm_bias");
    TensorMap    initializers;
    builder.AddInput("a", { 2, 3 }, kInt8);
    AddInitializer(builder, initializers, "b", kInt8, { 3, 2 }, { -1, -4, 0, 1, 2, -5 });
    AddInitializer(builder, initializers, "bias", kFloat32, { 2 }, { .5, -1.5 });
    AddInitializer(builder, initializers, "scale", kFloat32, {}, { 1 });
    AddInitializer(builder, initializers, "zero", kInt8, {}, { 0 });
    AddInitializer(builder, initializers, "bz", kInt8, {}, { -3 });
    builder.AddTensor("ar", { 2, 3 }, kFloat32);
    builder.AddTensor("br", { 3, 2 }, kFloat32);
    builder.AddTensor("yr", { 2, 2 }, kFloat32);
    builder.AddOutput("y", { 2, 2 }, kInt8);
    builder.AddNode("da", "DequantizeLinear", { "a", "scale", "zero" }, { "ar" });
    builder.AddNode("db", "DequantizeLinear", { "b", "scale", "bz" }, { "br" });
    builder.AddNode("gemm", "Gemm", { "ar", "br", "bias" }, { "yr" });
    builder.AddNode("q", "QuantizeLinear", { "yr", "scale", "zero" }, { "y" });
    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "a", MakeTensor(kInt8, { 2, 3 }, { 1, 2, -1, 0, -1, 2 }) }
    },
                                  initializers, 2, "matmul_mmt4d_int8");
    ExpectTensorNear(outputs.at("y"), kInt8, { 2, 2 }, { 4, 8, 8, -10 }, 0);
}

TEST(OperatorGemmVectorWeight, BareVectorRejectedAndUnsqueezedColumnAccepted) {
    using namespace core::dtype;
    {
        GraphBuilder builder("gemm_rank_one_rhs");
        builder.AddInput("a", { 2, 3 }, kFloat32);
        builder.AddInitializer("b", { 3 }, kFloat32);
        builder.AddOutput("y", { 2, 1 }, kFloat32);
        auto & gemm  = builder.AddNode("gemm", "Gemm", { "a", "b" }, { "y" });
        auto   graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(gemm, *graph));
        EXPECT_THROW(cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph), std::invalid_argument);
    }
    {
        GraphBuilder builder("gemm_with_promoted_weight");
        TensorMap    initializers;
        builder.AddInput("a", { 2, 3 }, kFloat32);
        AddInitializer(builder, initializers, "b", kFloat32, { 3 }, { 2, -1, 3 });
        AddInitializer(builder, initializers, "axis", kInt64, { 1 }, { 1 });
        AddInitializer(builder, initializers, "bias", kFloat32, { 1 }, { .5 });
        builder.AddTensor("column", { 3, 1 }, kFloat32);
        builder.AddOutput("y", { 2, 1 }, kFloat32);
        builder.AddNode("unsqueeze", "Unsqueeze", { "b", "axis" }, { "column" }).SetSinceVersion(13);
        auto & gemm  = builder.AddNode("gemm", "Gemm", { "a", "column", "bias" }, { "y" });
        auto   graph = builder.Build();
        ASSERT_TRUE(operator_impl::IsDefaultNodeSupported(gemm, *graph));
        const auto result = RunGraph(std::move(graph),
                                     {
                                         { "a", MakeTensor(kFloat32, { 2, 3 }, { 1, 2, 3, 4, 5, 6 }) }
        },
                                     initializers, 2, "matmul_mmt4d_constant");
        ExpectTensorNear(result.at("y"), kFloat32, { 2, 1 }, { 9.5, 21.5 }, 0);
    }
}

// ============================================================================
// Runtime MatMul (Fast + Full)
// ============================================================================

struct RuntimeMatmulCase {
    Precision   precision;
    std::string name;
    Dims        lhs_batch, rhs_batch;
    int64_t     m, n, k;
    bool        trans_a{ false }, trans_b{ false };
};

class OperatorMatmulRuntime : public ::testing::TestWithParam<RuntimeMatmulCase> {};

TEST_P(OperatorMatmulRuntime, ChangedOperandsPreserveBroadcastAndTails) {
    const auto   test      = GetParam();
    const auto   dtype     = StorageType(test.precision);
    const bool   quantized = test.precision == Precision::StaticInt8;
    const int    az = 7, bz = -5, yz = 3;
    const double as = 0.125, bs = 0.0625, ys = 0.25;
    Dims         lhs = test.lhs_batch, rhs = test.rhs_batch;
    lhs.push_back(test.trans_a ? test.k : test.m);
    lhs.push_back(test.trans_a ? test.m : test.k);
    rhs.push_back(test.trans_b ? test.n : test.k);
    rhs.push_back(test.trans_b ? test.k : test.n);
    const size_t rank = std::max(test.lhs_batch.size(), test.rhs_batch.size());
    Dims         output(rank, 1);
    for (size_t axis = 0; axis < rank; ++axis) {
        const auto a = axis + test.lhs_batch.size() >= rank ? test.lhs_batch[axis + test.lhs_batch.size() - rank] : 1;
        const auto b = axis + test.rhs_batch.size() >= rank ? test.rhs_batch[axis + test.rhs_batch.size() - rank] : 1;
        output[axis] = a == 1 ? b : a;
    }
    output.insert(output.end(), { test.m, test.n });
    const auto count = [](const Dims & dims) {
        return std::accumulate(dims.begin(), dims.end(), int64_t(1), std::multiplies<>());
    };
    GraphBuilder builder("operator_matmul_runtime");
    TensorMap    initializers;
    builder.AddInput("a", lhs, dtype);
    builder.AddInput("b", rhs, dtype);
    builder.AddOutput("y", output, dtype);
    std::string a = "a", b = "b", y = "y";
    if (quantized) {
        for (const auto & entry : std::vector<std::pair<std::string, double>>{
                 { "as", as },
                 { "bs", bs },
                 { "ys", ys }
        }) {
            AddInitializer(builder, initializers, entry.first, core::dtype::kFloat32, { 1 }, { entry.second });
        }
        for (const auto & entry : std::vector<std::pair<std::string, double>>{
                 { "az", az },
                 { "bz", bz },
                 { "yz", yz }
        }) {
            AddInitializer(builder, initializers, entry.first, core::dtype::kInt8, { 1 }, { entry.second });
        }
        builder.AddTensor("ar", lhs, core::dtype::kFloat32);
        builder.AddTensor("br", rhs, core::dtype::kFloat32);
        builder.AddTensor("yr", output, core::dtype::kFloat32);
        builder.AddNode("a_dq", "DequantizeLinear", { "a", "as", "az" }, { "ar" });
        builder.AddNode("b_dq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" });
        a = "ar";
        b = "br";
        y = "yr";
    }
    if (test.trans_a) {
        builder.AddTensor("at", { test.m, test.k }, dtype);
        builder.AddNode("transpose_a", "Transpose", { a }, { "at" }).AddAttribute("perm", Dims{ 1, 0 });
        a = "at";
    }
    if (test.trans_b) {
        builder.AddTensor("bt", { test.k, test.n }, dtype);
        builder.AddNode("transpose_b", "Transpose", { b }, { "bt" }).AddAttribute("perm", Dims{ 1, 0 });
        b = "bt";
    }
    builder.AddNode("matmul", "MatMul", { a, b }, { y });
    if (quantized) {
        builder.AddNode("y_q", "QuantizeLinear", { y, "ys", "yz" }, { "y" });
    }
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> expected_frames;
    for (int frame = 0; frame < 2; ++frame) {
        std::vector<double> av(count(lhs)), bv(count(rhs));
        for (size_t i = 0; i < av.size(); ++i) {
            av[i] = ((int64_t(i) * 7 + int64_t(i / 13) + frame * 3) % 17 - 8) * (quantized ? 1 : 0.125) +
                    (quantized ? az : 0);
        }
        for (size_t i = 0; i < bv.size(); ++i) {
            bv[i] = ((int64_t(i) * 11 + int64_t(i / 7) + frame * 5) % 13 - 6) * (quantized ? 1 : 0.0625) +
                    (quantized ? bz : 0);
        }
        frames.push_back({
            { "a", MakeTensor(dtype, lhs, av) },
            { "b", MakeTensor(dtype, rhs, bv) }
        });
        av = Values(frames.back().at("a"));
        bv = Values(frames.back().at("b"));
        std::vector<double> expected(count(output));
        const auto          batch_index = [&](int64_t batch, const Dims & shape) {
            int64_t index = 0, stride = 1;
            for (size_t rev = 0; rev < rank; ++rev) {
                const auto dim = output[rank - 1 - rev], coordinate = batch % dim;
                batch /= dim;
                if (rev < shape.size()) {
                    const auto extent = shape[shape.size() - 1 - rev];
                    index += (extent == 1 ? 0 : coordinate) * stride;
                    stride *= extent;
                }
            }
            return index;
        };
        for (int64_t batch = 0; batch < count(output) / (test.m * test.n); ++batch) {
            const auto ai = batch_index(batch, test.lhs_batch), bi = batch_index(batch, test.rhs_batch);
            for (int64_t row = 0; row < test.m; ++row) {
                for (int64_t column = 0; column < test.n; ++column) {
                    double sum = 0;
                    for (int64_t k = 0; k < test.k; ++k) {
                        sum += (av[ai * test.m * test.k + (test.trans_a ? k * test.m + row : row * test.k + k)] -
                                (quantized ? az : 0)) *
                               (bv[bi * test.k * test.n + (test.trans_b ? column * test.k + k : k * test.n + column)] -
                                (quantized ? bz : 0));
                    }
                    if (quantized) {
                        sum = std::clamp(std::nearbyint(sum * as * bs / ys) + yz, -128.0, 127.0);
                    }
                    expected[(batch * test.m + row) * test.n + column] = sum;
                }
            }
        }
        expected_frames.push_back(Values(MakeTensor(dtype, output, expected)));
    }
    const auto actual =
        RunGraphSequence(builder.Build(), frames, initializers, 3, quantized ? "matmul_mmt4d_int8" : "matmul_mmt4d");
    ASSERT_EQ(actual.size(), expected_frames.size());
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        ExpectTensorNear(actual[frame].at("y"), dtype, output, expected_frames[frame],
                         quantized                        ? 0.0 :
                         test.precision == Precision::F16 ? 2e-3 :
                                                            1e-5,
                         test.precision == Precision::F16 ? 2e-3 : 0.0);
    }
}

std::vector<RuntimeMatmulCase> FastRuntimeMatmulCases() {
    std::vector<RuntimeMatmulCase> result;
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        result.push_back({ precision, "matrix_aligned", {}, {}, 32, 32, 32 });
        result.push_back({
            precision, "cross_broadcast", { 2, 1 },
              { 1, 3 },
              19, 35, 33
        });
        result.push_back({
            precision, "unequal_rank", {},
              { 2, 2 },
              17, 19, 33
        });
    }
    result.push_back({ Precision::F32, "transposed_lhs", {}, {}, 35, 32, 33, true, false });
    result.push_back({ Precision::F16, "transposed_rhs", {}, {}, 32, 35, 33, false, true });
    result.push_back({ Precision::F32, "transposed_both", {}, {}, 35, 35, 33, true, true });
    return result;
}

std::vector<RuntimeMatmulCase> FullRuntimeMatmulCases() {
    std::vector<RuntimeMatmulCase> result;
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        result.push_back({ precision, "matched_batch", { 2 }, { 2 }, 32, 67, 67 });
        result.push_back({ precision, "lhs_broadcast", { 1 }, { 3 }, 67, 32, 67 });
        result.push_back({ precision, "rhs_broadcast", { 3 }, { 1 }, 32, 67, 32 });
        result.push_back({
            precision, "cross_broadcast_67", { 2, 1 },
              { 1, 3 },
              67, 67, 67
        });
    }
    result.push_back({ Precision::F16, "transposed_lhs_67", {}, {}, 67, 32, 67, true, false });
    result.push_back({ Precision::F32, "transposed_rhs_67", {}, {}, 32, 67, 67, false, true });
    result.push_back({ Precision::F16, "transposed_both_67", {}, {}, 67, 67, 67, true, true });
    return result;
}

auto RuntimeMatmulName = [](const ::testing::TestParamInfo<RuntimeMatmulCase> & info) {
    return std::string(PrecisionName(info.param.precision)) + "_" + info.param.name;
};

INSTANTIATE_TEST_SUITE_P(Fast, OperatorMatmulRuntime, ::testing::ValuesIn(FastRuntimeMatmulCases()), RuntimeMatmulName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorMatmulRuntime, ::testing::ValuesIn(FullRuntimeMatmulCases()), RuntimeMatmulName);

TEST(OperatorMatmulRuntimeDynamic, ChangedGeometryReusesTheSameExecutor) {
    GraphBuilder builder("operator_matmul_runtime_dynamic");
    builder.AddInput("a", { -1, -1, -1 }, core::dtype::kFloat32);
    builder.AddInput("b", { -1, -1, -1 }, core::dtype::kFloat32);
    builder.AddOutput("y", { -1, -1, -1 }, core::dtype::kFloat32);
    builder.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
    std::vector<TensorMap> frames;
    std::vector<Tensor>    references;
    for (int frame = 0; frame < 2; ++frame) {
        const int64_t       m = frame ? 4 : 3, n = frame ? 11 : 7, k = frame ? 9 : 5;
        const int64_t       ab = frame ? 2 : 1, bb = frame ? 1 : 2;
        std::vector<double> a(ab * m * k), b(bb * k * n), expected(2 * m * n);
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = (int64_t(i) % 7 - 3) / 8.0;
        }
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = (int64_t(i) % 11 - 5) / 16.0;
        }
        for (int64_t batch = 0; batch < 2; ++batch) {
            for (int64_t row = 0; row < m; ++row) {
                for (int64_t column = 0; column < n; ++column) {
                    for (int64_t reduction = 0; reduction < k; ++reduction) {
                        expected[(batch * m + row) * n + column] +=
                            a[((ab == 1 ? 0 : batch) * m + row) * k + reduction] *
                            b[((bb == 1 ? 0 : batch) * k + reduction) * n + column];
                    }
                }
            }
        }
        frames.push_back({
            { "a", MakeTensor(core::dtype::kFloat32, { ab, m, k }, a) },
            { "b", MakeTensor(core::dtype::kFloat32, { bb, k, n }, b) }
        });
        references.push_back(MakeTensor(core::dtype::kFloat32, { 2, m, n }, expected));
    }
    const auto results = RunGraphSequence(builder.Build(), frames, {}, 3, "matmul_mmt4d");
    ASSERT_EQ(results.size(), references.size());
    for (size_t i = 0; i < results.size(); ++i) {
        ExpectTensorNear(results[i].at("y"), core::dtype::kFloat32, references[i].shape, Values(references[i]), 1e-5);
    }
}

// ============================================================================
// Constant MatMul & Gemm Bias (Fast + Full)
// ============================================================================

struct MatmulCase {
    Precision precision;
    int64_t   batch, rows, columns, contraction;
};

class OperatorMatmulConstant : public ::testing::TestWithParam<MatmulCase> {};

class OperatorGemmBias : public ::testing::TestWithParam<Precision> {};

TEST_P(OperatorGemmBias, TransposedConstantWeightPreservesUnclippedColumnBias) {
    const auto        dtype = StorageType(GetParam());
    constexpr int64_t k = 13, n = 35;
    GraphBuilder      builder("operator_gemm_bias");
    TensorMap         initializers;
    builder.AddInput("x", { 1, k }, dtype);
    builder.AddOutput("y", { 1, n }, dtype);
    std::vector<double> x(k), w(n * k), bias(n), expected(n);
    for (int64_t i = 0; i < k; ++i) {
        x[i] = (i % 5 - 2) / 8.0;
    }
    for (int64_t j = 0; j < n; ++j) {
        bias[j]     = (j % 2 ? -1.0 : 1.0) * (j + 1);
        expected[j] = bias[j];
        for (int64_t i = 0; i < k; ++i) {
            w[j * k + i] = ((j + i) % 7 - 3) / 16.0;
            expected[j] += x[i] * w[j * k + i];
        }
    }
    AddInitializer(builder, initializers, "w", dtype, { n, k }, w);
    AddInitializer(builder, initializers, "bias", dtype, { n }, bias);
    builder.AddNode("gemm", "Gemm", { "x", "w", "bias" }, { "y" }).AddAttribute("transB", 1);
    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "x", MakeTensor(dtype, { 1, k }, x) }
    },
                                 initializers);
    expected          = Values(MakeTensor(dtype, { 1, n }, expected));
    ExpectTensorNear(output.at("y"), dtype, { 1, n }, expected, GetParam() == Precision::F16 ? 2e-3 : 1e-5,
                     GetParam() == Precision::F16 ? 2e-3 : 0.0);
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorGemmBias,
                         ::testing::Values(Precision::F32, Precision::F16),
                         [](const ::testing::TestParamInfo<Precision> & info) { return PrecisionName(info.param); });

TEST_P(OperatorMatmulConstant, ConstantRhsHasNoGroupAxisAndPreservesBatchAndBlockTails) {
    const auto       test      = GetParam();
    const auto       precision = test.precision;
    const auto       dtype     = StorageType(precision);
    const bool       quantized = precision == Precision::StaticInt8;
    const auto       batch = test.batch, rows = test.rows, columns = test.columns, contraction = test.contraction;
    constexpr double input_scale = 0.125, weight_scale = 0.0625, output_scale = 0.125;
    constexpr int    input_zero = 3, output_zero = -9;
    const Dims       input_shape{ batch, rows, contraction }, weight_shape{ contraction, columns },
        output_shape{ batch, rows, columns };
    std::vector<double> input_values(batch * rows * contraction), weight_values(contraction * columns);
    for (int64_t i = 0; i < static_cast<int64_t>(input_values.size()); ++i) {
        const auto value = (i * 7 + i / 11) % 9 - 4;
        input_values[i]  = quantized ? input_zero + value : value / 8.0;
    }
    for (int64_t i = 0; i < static_cast<int64_t>(weight_values.size()); ++i) {
        const auto value = (i * 5 + i / 7) % 7 - 3;
        weight_values[i] = quantized ? value : value / 16.0;
    }
    GraphBuilder builder("operator_matmul_constant");
    TensorMap    initializers;
    builder.AddInput("x", input_shape, dtype);
    builder.AddOutput("y", output_shape, dtype);
    AddInitializer(builder, initializers, "w", dtype, weight_shape, weight_values);
    std::string x = "x", w = "w", y = "y";
    if (quantized) {
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, { 1 }, { input_scale });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, { 1 }, { input_zero });
        AddInitializer(builder, initializers, "ws", core::dtype::kFloat32, { 1 }, { weight_scale });
        AddInitializer(builder, initializers, "wz", core::dtype::kInt8, { 1 }, { 0 });
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, { 1 }, { output_scale });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, { 1 }, { output_zero });
        builder.AddTensor("x_real", input_shape, core::dtype::kFloat32);
        builder.AddTensor("w_real", weight_shape, core::dtype::kFloat32);
        builder.AddTensor("y_real", output_shape, core::dtype::kFloat32);
        builder.AddNode("input_dq", "DequantizeLinear", { "x", "xs", "xz" }, { "x_real" });
        builder.AddNode("weight_dq", "DequantizeLinear", { "w", "ws", "wz" }, { "w_real" });
        x = "x_real";
        w = "w_real";
        y = "y_real";
    }
    builder.AddNode("matmul", "MatMul", { x, w }, { y });
    if (quantized) {
        builder.AddNode("output_q", "QuantizeLinear", { y, "ys", "yz" }, { "y" });
    }
    const auto          input          = MakeTensor(dtype, input_shape, input_values);
    const auto          decoded_input  = Values(input);
    const auto          decoded_weight = Values(initializers.at("w"));
    std::vector<double> expected(batch * rows * columns);
    for (int64_t row = 0; row < batch * rows; ++row) {
        for (int64_t column = 0; column < columns; ++column) {
            double value = 0;
            for (int64_t k = 0; k < contraction; ++k) {
                const auto a = decoded_input[row * contraction + k] - (quantized ? input_zero : 0);
                value += a * decoded_weight[k * columns + column];
            }
            if (quantized) {
                value = std::nearbyint(value * input_scale * weight_scale / output_scale) + output_zero;
                value = std::clamp(value, -128.0, 127.0);
            }
            expected[row * columns + column] = value;
        }
    }
    expected          = Values(MakeTensor(dtype, output_shape, expected));
    const auto output = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers, 3, quantized ? "matmul_mmt4d_constant_int8" : "matmul_mmt4d_constant");
    ExpectTensorNear(output.at("y"), dtype, output_shape, expected,
                     quantized                   ? 1.0 :
                     precision == Precision::F16 ? 2e-3 :
                                                   1e-5,
                     precision == Precision::F16 ? 2e-3 : 0.0);
}

std::vector<MatmulCase> FastMatmulConstantCases() {
    const std::array<std::array<int64_t, 4>, 6> profiles{
        {
         { 1, 32, 32, 32 },  // exact tile multiple
            { 1, 35, 32, 32 },  // M-tail
            { 1, 32, 35, 32 },  // N-tail
            { 1, 32, 32, 35 },  // K-tail
            { 1, 35, 37, 33 },  // all-tail
            { 3, 19, 35, 33 },  // multi-batch
        }
    };
    std::vector<MatmulCase> cases;
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        for (const auto & p : profiles) {
            cases.push_back({ precision, p[0], p[1], p[2], p[3] });
        }
    }
    return cases;
}

std::vector<MatmulCase> FullMatmulConstantCases() {
    const std::array<std::array<int64_t, 4>, 10> profiles{
        {
         { 1, 67, 67, 67 },
         { 1, 128, 128, 128 },
         { 1, 128, 67, 32 },
         { 1, 67, 128, 128 },
         { 4, 32, 67, 67 },
         { 4, 67, 32, 128 },
         { 4, 67, 67, 67 },
         { 4, 128, 67, 67 },
         { 4, 128, 128, 67 },
         { 4, 128, 128, 128 },
         }
    };
    std::vector<MatmulCase> cases;
    for (auto precision : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        for (const auto & p : profiles) {
            cases.push_back({ precision, p[0], p[1], p[2], p[3] });
        }
    }
    return cases;
}

auto MatmulConstantName = [](const ::testing::TestParamInfo<MatmulCase> & info) {
    const auto & test = info.param;
    return std::string(PrecisionName(test.precision)) + "_B" + std::to_string(test.batch) + "_M" +
           std::to_string(test.rows) + "_N" + std::to_string(test.columns) + "_K" + std::to_string(test.contraction);
};

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorMatmulConstant,
                         ::testing::ValuesIn(FastMatmulConstantCases()),
                         MatmulConstantName);
INSTANTIATE_TEST_SUITE_P(Full,
                         OperatorMatmulConstant,
                         ::testing::ValuesIn(FullMatmulConstantCases()),
                         MatmulConstantName);

TEST(OperatorMatmulBiasFusion, DynamicScaledMatmulIntegerAndDequantizedBiasMatchReference) {
    using namespace core::dtype;
    constexpr int64_t K = 16, N = 8;
    GraphBuilder      builder("dynamic_mmi_fused_bias_add");
    TensorMap         initializers;
    builder.AddInput("x", { 1, core::kSpineDynamicDim, K }, kFloat32);
    builder.AddTensor("q", { 1, core::kSpineDynamicDim, K }, kUInt8);
    builder.AddTensor("a_scale", {}, kFloat32);
    builder.AddTensor("a_zp", {}, kUInt8);
    std::vector<double> w_vals(K * N);
    for (int64_t i = 0; i < K * N; ++i) {
        w_vals[i] = static_cast<double>((i * 11 % 19) - 9);
    }
    const std::vector<double> w_scale = { 0.125, 0.25, 0.0625, 0.5, 0.125, 0.25, 0.0625, 0.5 };
    const std::vector<double> bias_q  = { 4, -8, 12, -16, 20, -24, 28, -32 };
    constexpr double          bias_s  = 0.125;
    AddInitializer(builder, initializers, "w_i8", kInt8, { K, N }, w_vals);
    AddInitializer(builder, initializers, "w_scale", kFloat32, { N }, w_scale);
    AddInitializer(builder, initializers, "bias_q", kInt8, { 1, N }, bias_q);
    AddInitializer(builder, initializers, "bias_s", kFloat32, {}, { bias_s });
    AddInitializer(builder, initializers, "bias_z", kInt8, {}, { 0 });
    builder.AddTensor("mm_i32", { 1, core::kSpineDynamicDim, N }, kInt32);
    builder.AddTensor("mm_f32", { 1, core::kSpineDynamicDim, N }, kFloat32);
    builder.AddTensor("comb_scale", { N }, kFloat32);
    builder.AddTensor("scaled", { 1, core::kSpineDynamicDim, N }, kFloat32);
    builder.AddTensor("bias_dq", { 1, N }, kFloat32);
    builder.AddOutput("y", { 1, core::kSpineDynamicDim, N }, kFloat32);

    builder.AddNode("dql", "DynamicQuantizeLinear", { "x" }, { "q", "a_scale", "a_zp" }).SetSinceVersion(11);
    builder.AddNode("mmi", "MatMulInteger", { "q", "w_i8", "a_zp" }, { "mm_i32" }).SetSinceVersion(10);
    builder.AddNode("cast_mm", "Cast", { "mm_i32" }, { "mm_f32" }).AddAttribute("to", 1);
    builder.AddNode("mul_s", "Mul", { "a_scale", "w_scale" }, { "comb_scale" }).SetSinceVersion(13);
    builder.AddNode("mul_out", "Mul", { "mm_f32", "comb_scale" }, { "scaled" }).SetSinceVersion(13);
    builder.AddNode("dq_bias", "DequantizeLinear", { "bias_q", "bias_s", "bias_z" }, { "bias_dq" }).SetSinceVersion(13);
    builder.AddNode("add_bias", "Add", { "bias_dq", "scaled" }, { "y" }).SetSinceVersion(13);

    auto make_frame = [&](int64_t T, double offset) {
        std::vector<double> x_vals(T * K);
        for (int64_t i = 0; i < T * K; ++i) {
            x_vals[i] = ((i * 7 % 23) - 11) * 0.25 + offset;
        }
        return std::pair<TensorMap, std::vector<double>>{
            TensorMap{ { "x", MakeTensor(kFloat32, { 1, T, K }, x_vals) } }, x_vals
        };
    };
    const auto [frame1, x1] = make_frame(3, 0.0);
    const auto [frame2, x2] = make_frame(11, 0.5);
    const auto results =
        RunGraphSequence(builder.Build(), { frame1, frame2 }, initializers, 2, "matmul_mmt4d_constant_int8");

    auto check = [&](const Tensor & got, int64_t T, const std::vector<double> & x_vals) {
        double lo = 0.0, hi = 0.0;
        for (double v : x_vals) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        const float scale     = static_cast<float>((hi - lo) / 255.0);
        const float inv_scale = static_cast<float>(1.0 / static_cast<double>(scale));
        const int zp = std::clamp(static_cast<int>(std::nearbyint(static_cast<float>(-lo * inv_scale))), 0, 255) - 128;
        std::vector<int> qx(T * K);
        for (int64_t i = 0; i < T * K; ++i) {
            qx[i] =
                std::clamp(static_cast<int>(std::nearbyint(static_cast<float>(x_vals[i]) * inv_scale)) + zp, -128, 127);
        }
        std::vector<double> expected(T * N, 0.0);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t n = 0; n < N; ++n) {
                int64_t acc = 0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += static_cast<int64_t>(qx[t * K + k] - zp) * static_cast<int64_t>(w_vals[k * N + n]);
                }
                expected[t * N + n] = static_cast<float>(acc) * (scale * static_cast<float>(w_scale[n])) +
                                      static_cast<float>(bias_q[n] * bias_s);
            }
        }
        ExpectTensorNear(got, kFloat32, { 1, T, N }, expected, 1e-4);
    };
    check(results[0].at("y"), 3, x1);
    check(results[1].at("y"), 11, x2);
}

TEST(OperatorMatmulConstant, CooperativeSharedPackedAMatchesReferenceAcrossThreadGrids) {
    using namespace core::dtype;
    for (const auto precision : { Precision::F32, Precision::StaticInt8 }) {
        const bool    quantized = precision == Precision::StaticInt8;
        const int64_t M         = quantized ? 67 : 37;
        const int64_t K         = quantized ? 509 : 253;
        const int64_t N         = 131;
        const auto    dtype     = StorageType(precision);
        GraphBuilder  builder("shared_packed_a_matmul");
        TensorMap     initializers;
        builder.AddInput("x", { M, K }, dtype);
        std::vector<double> x_vals(M * K), w_vals(K * N);
        for (int64_t i = 0; i < M * K; ++i) {
            x_vals[i] =
                quantized ? static_cast<double>((i * 7 % 17) - 8) : static_cast<double>((i * 5 % 19) - 9) * 0.05;
        }
        for (int64_t i = 0; i < K * N; ++i) {
            w_vals[i] =
                quantized ? static_cast<double>((i * 11 % 15) - 7) : static_cast<double>((i * 3 % 17) - 8) * 0.05;
        }
        AddInitializer(builder, initializers, "w", dtype, { K, N }, w_vals);
        builder.AddOutput("y", { M, N }, dtype);
        constexpr double xs = 0.0625, ws = 0.0625, ys = 0.25;
        constexpr int    xz = -3, yz = 5;
        std::string      x_in = "x", w_in = "w", y_out = "y";
        if (quantized) {
            AddInitializer(builder, initializers, "xs", kFloat32, {}, { xs });
            AddInitializer(builder, initializers, "xz", kInt8, {}, { double(xz) });
            AddInitializer(builder, initializers, "ws", kFloat32, {}, { ws });
            AddInitializer(builder, initializers, "wz", kInt8, {}, { 0 });
            AddInitializer(builder, initializers, "ys", kFloat32, {}, { ys });
            AddInitializer(builder, initializers, "yz", kInt8, {}, { double(yz) });
            builder.AddTensor("xr", { M, K }, kFloat32);
            builder.AddTensor("wr", { K, N }, kFloat32);
            builder.AddTensor("yr", { M, N }, kFloat32);
            builder.AddNode("dx", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
            builder.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" });
            x_in  = "xr";
            w_in  = "wr";
            y_out = "yr";
        }
        builder.AddNode("mm", "MatMul", { x_in, w_in }, { y_out });
        if (quantized) {
            builder.AddNode("qy", "QuantizeLinear", { y_out, "ys", "yz" }, { "y" });
        }
        const auto          input = MakeTensor(dtype, { M, K }, x_vals);
        const auto          dec_x = Values(input), dec_w = Values(initializers.at("w"));
        std::vector<double> expected(M * N, 0.0);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += (dec_x[m * K + k] - (quantized ? xz : 0)) * dec_w[k * N + n];
                }
                if (quantized) {
                    acc = std::clamp(std::nearbyint(acc * xs * ws / ys) + yz, -128.0, 127.0);
                }
                expected[m * N + n] = acc;
            }
        }
        auto graph = builder.Build();
        for (const int64_t workers : { 1, 4, 8 }) {
            const auto out =
                RunGraph(std::make_unique<framework::SpineGraph>(*graph),
                         {
                             { "x", input }
            },
                         initializers, workers, quantized ? "matmul_mmt4d_constant_int8" : "matmul_mmt4d_constant");
            ExpectTensorNear(out.at("y"), dtype, { M, N }, expected, quantized ? 1.0 : 1e-4);
        }
    }
}

TEST(OperatorMatmulConstant, CooperativeSharedPackedADynamicReDispatch3DTransitions) {
    using namespace core::dtype;
    constexpr int64_t K = 253, N = 131;
    GraphBuilder      builder("shared_packed_a_dynamic_3d");
    TensorMap         initializers;
    builder.AddInput("x", { core::kSpineDynamicDim, core::kSpineDynamicDim, K }, kFloat32);
    std::vector<double> w_vals(K * N);
    for (int64_t i = 0; i < K * N; ++i) {
        w_vals[i] = static_cast<double>((i * 3 % 17) - 8) * 0.05;
    }
    AddInitializer(builder, initializers, "w", kFloat32, { K, N }, w_vals);
    builder.AddOutput("y", { core::kSpineDynamicDim, core::kSpineDynamicDim, N }, kFloat32);
    builder.AddNode("mm", "MatMul", { "x", "w" }, { "y" });

    const std::vector<std::pair<int64_t, int64_t>> shapes{
        { 2, 21 },
        { 1, 4  },
        { 3, 22 }
    };
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> refs;
    for (const auto & [B, T] : shapes) {
        const int64_t       M = B * T;
        std::vector<double> x_vals(M * K);
        for (int64_t i = 0; i < M * K; ++i) {
            x_vals[i] = static_cast<double>(((i + B * 7) * 5 % 19) - 9) * 0.05;
        }
        auto                t     = MakeTensor(kFloat32, { B, T, K }, x_vals);
        const auto          dec_x = Values(t), dec_w = Values(initializers.at("w"));
        std::vector<double> expected(M * N, 0.0);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += dec_x[m * K + k] * dec_w[k * N + n];
                }
                expected[m * N + n] = acc;
            }
        }
        frames.push_back({
            { "x", std::move(t) }
        });
        refs.push_back(std::move(expected));
    }
    const auto results = RunGraphSequence(builder.Build(), frames, initializers, 8, "matmul_mmt4d_constant");
    ASSERT_EQ(results.size(), shapes.size());
    for (size_t i = 0; i < shapes.size(); ++i) {
        ExpectTensorNear(results[i].at("y"), kFloat32, { shapes[i].first, shapes[i].second, N }, refs[i], 1e-4);
    }
}

// ============================================================================
// Einsum Contraction Patterns & Legalization
// ============================================================================

void LegalizeEinsums(cinn::tile_compiler::SpineGraphImportResult & imported) {
    pir::PassManager       manager(imported.program->module_op().ir_context());
    auto                   pass = pir::CreateEinsumLegalizePass();
    ::pir::PirGraphContext pass_graph{ imported.outputs };
    pass_graph.Attach(*pass);
    manager.AddPass(std::move(pass));
    ASSERT_TRUE(manager.Run(imported.program.get()));
}

TEST(OperatorEinsumContraction, KeepsChannelMajorPositionsContiguous) {
    using namespace core::dtype;
    const Dims   image{ 2, 2, 1, 3 }, text{ 2, 2, 2 }, scores{ 2, 2, 1, 3 };
    GraphBuilder builder("text_scores");
    builder.AddInput("image", image, kFloat32);
    builder.AddInput("text", text, kFloat32);
    builder.AddOutput("y", scores, kFloat32);
    auto & node = builder.AddNode("scores", "Einsum", { "image", "text" }, { "y" });
    node.SetSinceVersion(12);
    node.AddAttribute("equation", std::string("pcxy, ptc -> ptxy"));

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    auto   imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    auto * block    = imported.program->block();
    ASSERT_EQ(block->size(), 1u);
    const auto * source = pir::SourceOf(*block->begin());
    ASSERT_NE(source, nullptr);
    LegalizeEinsums(imported);
    int matmuls = 0;
    for (auto & op : *block) {
        EXPECT_NE(op.name(), "pd_op.einsum");
        EXPECT_NE(op.name(), "pd_op.transpose");
        if (op.name() == "pd_op.matmul") {
            EXPECT_EQ(pir::SourceOf(op), source);
        }
        matmuls += op.name() == "pd_op.matmul";
    }
    EXPECT_EQ(matmuls, 1);
    const TensorMap inputs{
        { "image", MakeTensor(kFloat32, image, { 1, 2, 3, 4, 5, 6, 2, 4, 3, 6, 1, 7 }) },
        { "text",  MakeTensor(kFloat32, text,  { 1, -1, 2, 1, 1, 2, -1, 0 })           },
    };
    const auto outputs = RunGraph(std::move(graph), inputs, {});
    ExpectTensorNear(outputs.at("y"), kFloat32, scores, { -3, -3, -3, 6, 9, 12, 14, 6, 17, -2, -4, -3 }, 0);
}

TEST(OperatorEinsumContraction, GroupedPermutedAndOuterProductEquationsMatchReference) {
    using namespace core::dtype;
    // 1. Grouped FP16 contraction: pgcxy,ptgc->pgxyt
    {
        const Dims   image{ 1, 2, 2, 2, 2 }, text{ 1, 2, 2, 2 }, scores{ 1, 2, 2, 2, 2 };
        GraphBuilder builder("grouped_text_scores");
        builder.AddInput("image", image, kFloat16);
        builder.AddInput("text", text, kFloat16);
        builder.AddOutput("y", scores, kFloat16);
        auto & node = builder.AddNode("scores", "Einsum", { "image", "text" }, { "y" });
        node.SetSinceVersion(12);
        node.AddAttribute("equation", std::string("pgcxy,ptgc->pgxyt"));
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto outputs =
            RunGraph(std::move(graph),
                     {
                         { "image", MakeTensor(kFloat16, image, { 1, 2, 3, 8, 4, 5, 6, 1, 2, 4, 3, 5, 6, 1, 7, 3 }) },
                         { "text",  MakeTensor(kFloat16, text,  { 1, -1, 1, 2, 2, 1, -1, 0 })                       }
        },
                     {});
        ExpectTensorNear(outputs.at("y"), kFloat16, scores,
                         { -3, 6, -3, 9, -3, 12, 7, 17, 14, -2, 6, -4, 17, -3, 11, -5 }, 0);
    }
    // 2. Broadcasted batch & joint reduction: bikl,blkj->jib
    {
        const Dims   left{ 2, 1, 2, 2 }, right{ 1, 2, 2, 2 }, output{ 2, 1, 2 };
        GraphBuilder builder("permuted_scores");
        builder.AddInput("a", left, kFloat32);
        builder.AddInput("b", right, kFloat32);
        builder.AddOutput("y", output, kFloat32);
        auto & node = builder.AddNode("dot", "Einsum", { "a", "b" }, { "y" });
        node.SetSinceVersion(12);
        node.AddAttribute("equation", std::string("bikl,blkj->jib"));
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto outputs = RunGraph(std::move(graph),
                                      {
                                          { "a", MakeTensor(kFloat32, left,  { 1, 2, 3, 4, -1, 3, 0, 2 }) },
                                          { "b", MakeTensor(kFloat32, right, { 1, 4, 2, 5, 3, 6, 9, 7 })  }
        },
                                      {});
        ExpectTensorNear(outputs.at("y"), kFloat32, output, { 49, 26, 59, 28 }, 0);
    }
    // 3. Outer product: i,j->ij
    {
        GraphBuilder builder("outer_product");
        builder.AddInput("x", { 2 }, kFloat32);
        builder.AddInput("z", { 3 }, kFloat32);
        builder.AddOutput("y", { 2, 3 }, kFloat32);
        auto & node = builder.AddNode("outer", "Einsum", { "x", "z" }, { "y" });
        node.SetSinceVersion(12);
        node.AddAttribute("equation", std::string("i,j->ij"));
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto outputs = RunGraph(
            std::move(graph),
            {
                { "x", MakeTensor(kFloat32, { 2 }, { -2, 3 })    },
                { "z", MakeTensor(kFloat32, { 3 }, { 1, -4, 5 }) }
        },
            {});
        ExpectTensorNear(outputs.at("y"), kFloat32, { 2, 3 }, { -2, 8, -10, 3, -12, 15 }, 0);
    }
}

TEST(OperatorEinsumContraction, PreservesUnmatchedThreeOperandEquationAndInfersSymbolicShape) {
    using namespace core::dtype;
    {
        GraphBuilder builder("three_operand_einsum");
        builder.AddInput("x", { 2 }, kFloat32);
        builder.AddInput("y", { 3, 5 }, kFloat32);
        builder.AddInput("z", { 4 }, kFloat32);
        builder.AddOutput("out", { 3, 4, 2, 5 }, kFloat32);
        auto & node = builder.AddNode("outer", "Einsum", { "x", "y", "z" }, { "out" });
        node.SetSinceVersion(12);
        node.AddAttribute("equation", std::string("i,...j,k->...kij"));
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        LegalizeEinsums(imported);
        auto * block = imported.program->block();
        ASSERT_EQ(block->size(), 1u);
        auto & einsum = *block->begin();
        ASSERT_EQ(einsum.name(), "pd_op.einsum");
        EXPECT_EQ(pir::ValueDims(einsum.result(0)), (Dims{ 3, 4, 2, 5 }));
        pir::InferSymbolicShapeContext symbols;
        ASSERT_TRUE(paddle::dialect::RunInferSymbolicShape(&einsum, &symbols));
        EXPECT_EQ(symbols.GetShapeOrDataForValue(imported.outputs[0]).shape(),
                  (std::vector<symbol::DimExpr>{ 3, 4, 2, 5 }));
    }
    {
        GraphBuilder builder("symbolic_scores");
        builder.AddInput("image", { -1, 3, -1, 2 }, kFloat32);
        builder.AddInput("text", { 1, -1, 3 }, kFloat32);
        builder.AddOutput("scores", { -1, -1, -1, -1 }, kFloat32);
        auto & node = builder.AddNode("scores", "Einsum", { "image", "text" }, { "scores" });
        node.SetSinceVersion(12);
        node.AddAttribute("equation", std::string("bchw,bkc->bkhw"));
        const auto graph    = builder.Build();
        auto       imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        auto &     op       = imported.program->block()->front();
        const auto types    = paddle::dialect::InferMetaForOp(op.name(), op.operands_source(), op.attributes());
        ASSERT_EQ(types.size(), 1u);
        const auto dims = ::common::vectorize(types[0].cast<pir::DenseTensorType>().dims());
        ASSERT_EQ(dims.size(), 4u);
        EXPECT_EQ(dims[3], 2);
        pir::InferSymbolicShapeContext symbols;
        ASSERT_TRUE(paddle::dialect::RunInferSymbolicShape(&op, &symbols));
        const auto image = symbols.GetShapeOrDataForValue(imported.inputs[0]).shape();
        const auto text  = symbols.GetShapeOrDataForValue(imported.inputs[1]).shape();
        EXPECT_EQ(symbols.GetShapeOrDataForValue(imported.outputs[0]).shape(),
                  (std::vector<symbol::DimExpr>{ image[0], text[1], image[2], image[3] }));
    }
}

TEST(OperatorMatmul, ConstantMatmulAddFusionClipBeforeAddAllDtypesAndDynamic) {
    using namespace core::dtype;

    // 1. FP32 & FP16 constant-RHS MatMul + (Relu) + Add with and without bias.
    for (const auto dtype : { kFloat32, kFloat16 }) {
        for (const bool with_bias : { false, true }) {
            for (const bool with_relu : { false, true }) {
                SCOPED_TRACE(std::string(dtype == kFloat32 ? "f32" : "f16") + "_bias" + std::to_string(with_bias) +
                             "_relu" + std::to_string(with_relu));
                const int64_t B = 2, M = 9, K = 19, N = 35;
                GraphBuilder  builder("const_mm_add_float");
                TensorMap     initializers;
                builder.AddInput("x", { B, M, K }, dtype);
                builder.AddInput("res", { B, M, N }, dtype);
                std::vector<double> w_vals(K * N), b_vals(N);
                for (int64_t i = 0; i < K * N; ++i) {
                    w_vals[i] = static_cast<double>(((i * 5) % 11) - 5) * 0.0625;
                }
                for (int64_t n = 0; n < N; ++n) {
                    b_vals[n] = (n % 2 == 0) ? -0.5 : 0.25;
                }
                AddInitializer(builder, initializers, "w", dtype, { K, N }, w_vals);
                std::string cur = "mm_out";
                builder.AddTensor(cur, { B, M, N }, dtype);
                builder.AddNode("mm", "MatMul", { "x", "w" }, { cur });
                if (with_bias) {
                    AddInitializer(builder, initializers, "b", dtype, { N }, b_vals);
                    builder.AddTensor("b_out", { B, M, N }, dtype);
                    builder.AddNode("add_b", "Add", { cur, "b" }, { "b_out" });
                    cur = "b_out";
                }
                if (with_relu) {
                    builder.AddTensor("r_out", { B, M, N }, dtype);
                    builder.AddNode("relu", "Relu", { cur }, { "r_out" });
                    cur = "r_out";
                }
                builder.AddOutput("y", { B, M, N }, dtype);
                builder.AddNode("add_res", "Add", { cur, "res" }, { "y" });

                std::vector<double> x_vals(B * M * K), res_vals(B * M * N);
                for (int64_t i = 0; i < static_cast<int64_t>(x_vals.size()); ++i) {
                    x_vals[i] = static_cast<double>(((i * 7) % 13) - 6) * 0.125;
                }
                for (int64_t i = 0; i < static_cast<int64_t>(res_vals.size()); ++i) {
                    res_vals[i] = (i % 3 == 0) ? -1.5 : static_cast<double>(((i * 3) % 9) - 4) * 0.25;
                }
                auto                tx = MakeTensor(dtype, { B, M, K }, x_vals);
                auto                tr = MakeTensor(dtype, { B, M, N }, res_vals);
                const auto          dx = Values(tx), dr = Values(tr), dw = Values(initializers.at("w"));
                const auto          db = with_bias ? Values(initializers.at("b")) : std::vector<double>(N, 0.0);
                std::vector<double> expected(B * M * N, 0.0);
                for (int64_t row = 0; row < B * M; ++row) {
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = db[n];
                        for (int64_t k = 0; k < K; ++k) {
                            acc += dx[row * K + k] * dw[k * N + n];
                        }
                        if (with_relu) {
                            acc = std::max(0.0, acc);
                        }
                        expected[row * N + n] = acc + dr[row * N + n];
                    }
                }
                const auto out = RunGraph(builder.Build(),
                                          {
                                              { "x",   std::move(tx) },
                                              { "res", std::move(tr) }
                },
                                          initializers, 2, "matmul_mmt4d_constant_with_binary");
                ExpectTensorNear(out.at("y"), dtype, { B, M, N }, expected, dtype == kFloat32 ? 1e-4 : 5e-2);
            }
        }
    }

    // 2. INT8 constant-RHS MatMul + Add (both HP and non-HP fallback via output scale).
    for (const double y_scale : { 0.25, 32.0 }) {
        const int64_t B = 1, M = 10, K = 20, N = 35;
        GraphBuilder  builder("const_mm_add_int8");
        TensorMap     initializers;
        builder.AddInput("x", { B, M, K }, kInt8);
        builder.AddInput("res", { B, M, N }, kInt8);
        std::vector<double> w_vals(K * N);
        for (int64_t i = 0; i < K * N; ++i) {
            w_vals[i] = static_cast<double>(((i * 5) % 9) - 4);
        }
        AddInitializer(builder, initializers, "w", kInt8, { K, N }, w_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, {}, { 0.125 });
        AddInitializer(builder, initializers, "xz", kInt8, {}, { 3 });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { 0.25 });
        AddInitializer(builder, initializers, "wz", kInt8, {}, { 0 });
        AddInitializer(builder, initializers, "ms", kFloat32, {}, { 0.5 });
        AddInitializer(builder, initializers, "mz", kInt8, {}, { -2 });
        AddInitializer(builder, initializers, "rs", kFloat32, {}, { 0.125 });
        AddInitializer(builder, initializers, "rz", kInt8, {}, { 4 });
        AddInitializer(builder, initializers, "ys", kFloat32, {}, { y_scale });
        AddInitializer(builder, initializers, "yz", kInt8, {}, { -5 });
        builder.AddTensor("xdq", { B, M, K }, kFloat32);
        builder.AddTensor("wdq", { K, N }, kFloat32);
        builder.AddTensor("mr", { B, M, N }, kFloat32);
        builder.AddTensor("mq", { B, M, N }, kInt8);
        builder.AddTensor("md", { B, M, N }, kFloat32);
        builder.AddTensor("rd", { B, M, N }, kFloat32);
        builder.AddTensor("sum", { B, M, N }, kFloat32);
        builder.AddOutput("y", { B, M, N }, kInt8);
        builder.AddNode("dx", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
        builder.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
        builder.AddNode("mm", "MatMul", { "xdq", "wdq" }, { "mr" });
        builder.AddNode("qm", "QuantizeLinear", { "mr", "ms", "mz" }, { "mq" });
        builder.AddNode("dm", "DequantizeLinear", { "mq", "ms", "mz" }, { "md" });
        builder.AddNode("dr", "DequantizeLinear", { "res", "rs", "rz" }, { "rd" });
        builder.AddNode("add", "Add", { "md", "rd" }, { "sum" });
        builder.AddNode("qy", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });

        std::vector<double> x_vals(B * M * K), r_vals(B * M * N);
        for (int64_t i = 0; i < static_cast<int64_t>(x_vals.size()); ++i) {
            x_vals[i] = static_cast<double>(((i * 7) % 19) - 9);
        }
        for (int64_t i = 0; i < static_cast<int64_t>(r_vals.size()); ++i) {
            r_vals[i] = static_cast<double>(((i * 3) % 21) - 10);
        }
        auto                tx = MakeTensor(kInt8, { B, M, K }, x_vals);
        auto                tr = MakeTensor(kInt8, { B, M, N }, r_vals);
        const auto          dx = Values(tx), dr = Values(tr), dw = Values(initializers.at("w"));
        const double        clip_lo = (-128.0 - (-2.0)) * 0.5;
        const double        clip_hi = (127.0 - (-2.0)) * 0.5;
        std::vector<double> expected(B * M * N, 0.0);
        for (int64_t row = 0; row < B * M; ++row) {
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += (dx[row * K + k] - 3.0) * 0.125 * dw[k * N + n] * 0.25;
                }
                acc                   = std::clamp(acc, clip_lo, clip_hi);
                const double res_f    = (dr[row * N + n] - 4.0) * 0.125;
                const double q        = std::nearbyint((acc + res_f) / y_scale + (-5.0));
                expected[row * N + n] = std::clamp(q, -128.0, 127.0);
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x",   std::move(tx) },
                                      { "res", std::move(tr) }
        },
                                  initializers, 2, "matmul_mmt4d_constant_int8_with_binary");
        ExpectTensorNear(out.at("y"), kInt8, { B, M, N }, expected, 1.0);
    }

    // 3. Dynamic [B, S, 16] skip-connection MatMul + Relu + Add across two runtime shapes.
    {
        const int64_t D = 16;
        GraphBuilder  builder("dyn_const_mm_add");
        TensorMap     initializers;
        const Dims    dyn{ core::kSpineDynamicDim, core::kSpineDynamicDim, D };
        builder.AddInput("x", dyn, kFloat32);
        std::vector<double> w_vals(D * D);
        for (int64_t i = 0; i < D * D; ++i) {
            w_vals[i] = static_cast<double>(((i * 3) % 7) - 3) * 0.125;
        }
        AddInitializer(builder, initializers, "w", kFloat32, { D, D }, w_vals);
        builder.AddTensor("m_out", dyn, kFloat32);
        builder.AddTensor("r_out", dyn, kFloat32);
        builder.AddOutput("y", dyn, kFloat32);
        builder.AddNode("mm", "MatMul", { "x", "w" }, { "m_out" });
        builder.AddNode("relu", "Relu", { "m_out" }, { "r_out" });
        builder.AddNode("add", "Add", { "r_out", "x" }, { "y" });

        std::vector<Dims> shapes{
            { 1, 5, D },
            { 2, 9, D }
        };
        std::vector<TensorMap>           frames;
        std::vector<std::vector<double>> refs;
        const auto                       dw = Values(initializers.at("w"));
        for (const auto & s : shapes) {
            const int64_t       M = s[0] * s[1];
            std::vector<double> xv(M * D);
            for (int64_t i = 0; i < M * D; ++i) {
                xv[i] = static_cast<double>(((i * 5 + M) % 11) - 5) * 0.25;
            }
            auto                tx = MakeTensor(kFloat32, s, xv);
            const auto          dx = Values(tx);
            std::vector<double> expected(M * D, 0.0);
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t n = 0; n < D; ++n) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < D; ++k) {
                        acc += dx[m * D + k] * dw[k * D + n];
                    }
                    expected[m * D + n] = std::max(0.0, acc) + dx[m * D + n];
                }
            }
            frames.push_back({
                { "x", std::move(tx) }
            });
            refs.push_back(std::move(expected));
        }
        const auto results =
            RunGraphSequence(builder.Build(), frames, initializers, 2, "matmul_mmt4d_constant_with_binary");
        ASSERT_EQ(results.size(), shapes.size());
        for (size_t i = 0; i < shapes.size(); ++i) {
            ExpectTensorNear(results[i].at("y"), kFloat32, shapes[i], refs[i], 1e-4);
        }
    }
}

TEST(OperatorDynamicQuantizeMatMul, FusesTrailingClipAcrossDtypesAndLargeK) {
    using namespace core::dtype;

    // 1. Dynamic 3D DynamicQuantizeMatMul (no bias & with bias, FP32 & FP16 output) + Clip.
    for (const bool with_bias : { false, true }) {
        for (const bool fp16_out : { false, true }) {
            SCOPED_TRACE(std::string("bias=") + std::to_string(with_bias) + " f16=" + std::to_string(fp16_out));
            const int64_t K = 19, N = 35;
            const Dims    dyn_x{ core::kSpineDynamicDim, core::kSpineDynamicDim, K };
            const Dims    dyn_y{ core::kSpineDynamicDim, core::kSpineDynamicDim, N };
            GraphBuilder  builder("dqmm_clip_e2e");
            TensorMap     initializers;
            builder.AddInput("a", dyn_x, kFloat32);
            std::vector<double> w_vals(K * N), s_vals(N), b_vals(N);
            for (int64_t i = 0; i < K * N; ++i) {
                w_vals[i] = static_cast<double>(((i * 7 + 3) % 19) - 9);
            }
            for (int64_t n = 0; n < N; ++n) {
                s_vals[n] = (n % 3 == 0) ? 0.0625 : ((n % 3 == 1) ? 0.125 : 0.03125);
                b_vals[n] = static_cast<double>((n % 7) - 3) * 0.25;
            }
            AddInitializer(builder, initializers, "b", kInt8, { K, N }, w_vals);
            AddInitializer(builder, initializers, "s", kFloat32, { N }, s_vals);
            std::vector<std::string> dq_in{ "a", "b", "s" };
            if (with_bias) {
                AddInitializer(builder, initializers, "bias", kFloat32, { N }, b_vals);
                dq_in.push_back("");
                dq_in.push_back("bias");
            }
            builder.AddTensor("mm", dyn_y, kFloat32);
            auto & node     = builder.AddNode("dq_mm", "DynamicQuantizeMatMul", dq_in, { "mm" });
            node.OpDomain() = "com.microsoft";
            node.SetSinceVersion(1);

            const double lo = fp16_out ? -1.5 : -1.25;
            const double hi = fp16_out ? 2.5 : 1.75;
            if (fp16_out) {
                builder.AddTensor("mm16", dyn_y, kFloat16);
                builder.AddNode("cast", "Cast", { "mm" }, { "mm16" }).AddAttribute("to", 10);
                AddInitializer(builder, initializers, "lo", kFloat16, {}, { lo });
                AddInitializer(builder, initializers, "hi", kFloat16, {}, { hi });
                builder.AddOutput("y", dyn_y, kFloat16);
                builder.AddNode("clip", "Clip", { "mm16", "lo", "hi" }, { "y" });
            } else {
                AddInitializer(builder, initializers, "lo", kFloat32, {}, { lo });
                AddInitializer(builder, initializers, "hi", kFloat32, {}, { hi });
                builder.AddOutput("y", dyn_y, kFloat32);
                builder.AddNode("clip", "Clip", { "mm", "lo", "hi" }, { "y" });
            }

            std::vector<Dims> shapes{
                { 1, 5, K },
                { 2, 7, K }
            };
            std::vector<TensorMap>           frames;
            std::vector<std::vector<double>> refs;
            for (const auto & s : shapes) {
                const int64_t       M = s[0] * s[1];
                std::vector<double> av(M * K);
                for (int64_t i = 0; i < M * K; ++i) {
                    av[i] = static_cast<double>(((i * 11 + M * 5) % 29) - 14) * 0.25;
                }
                auto       ta   = MakeTensor(kFloat32, s, av);
                const auto da   = Values(ta);
                // Reference dynamic quantization matching ONNX DynamicQuantizeLinear (signed int8).
                float      xmin = 0.0f, xmax = 0.0f;
                for (double v : da) {
                    xmin = std::min(xmin, static_cast<float>(v));
                    xmax = std::max(xmax, static_cast<float>(v));
                }
                const float   a_scale   = (xmax == xmin) ? 1.0f : (xmax - xmin) / 255.0f;
                const float   inv_scale = static_cast<float>(1.0 / static_cast<double>(a_scale));
                const int32_t a_zp =
                    static_cast<int32_t>(std::nearbyintf(std::clamp(-xmin * inv_scale, 0.0f, 255.0f))) - 128;
                std::vector<int8_t> aq(M * K);
                for (int64_t i = 0; i < M * K; ++i) {
                    const float q =
                        std::clamp(std::nearbyintf(static_cast<float>(da[i]) * inv_scale) + static_cast<float>(a_zp),
                                   -128.0f, 127.0f);
                    aq[i] = static_cast<int8_t>(q);
                }
                std::vector<double> expected(M * N, 0.0);
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t n = 0; n < N; ++n) {
                        int64_t dot = 0;
                        for (int64_t k = 0; k < K; ++k) {
                            dot += static_cast<int64_t>(static_cast<int32_t>(aq[m * K + k]) - a_zp) *
                                   static_cast<int64_t>(static_cast<int32_t>(w_vals[k * N + n]));
                        }
                        double val = static_cast<double>(dot) * static_cast<double>(a_scale) * s_vals[n] +
                                     (with_bias ? b_vals[n] : 0.0);
                        val                 = std::clamp(val, lo, hi);
                        expected[m * N + n] = fp16_out ? static_cast<float>(static_cast<_spe_fp16_>(val)) : val;
                    }
                }
                frames.push_back({
                    { "a", std::move(ta) }
                });
                refs.push_back(std::move(expected));
            }
            const auto results =
                RunGraphSequence(builder.Build(), frames, initializers, 3, "matmul_mmt4d_constant_int8");
            ASSERT_EQ(results.size(), shapes.size());
            for (size_t i = 0; i < shapes.size(); ++i) {
                const Dims out_s{ shapes[i][0], shapes[i][1], N };
                ExpectTensorNear(results[i].at("y"), fp16_out ? kFloat16 : kFloat32, out_s, refs[i],
                                 fp16_out ? 2e-3 : 1e-4, fp16_out ? 1e-3 : 1e-5);
            }
        }
    }

    // 2. Large-K (K=4096) DynamicQuantizeMatMul + Clip exercising K-blocking finalize path.
    {
        const int64_t M = 17, K = 4096, N = 35;
        GraphBuilder  builder("dqmm_clip_large_k");
        TensorMap     initializers;
        builder.AddInput("a", { 1, M, K }, kFloat32);
        std::vector<double> w_vals(K * N), s_vals(N);
        for (int64_t i = 0; i < K * N; ++i) {
            w_vals[i] = static_cast<double>(((i * 13 + 5) % 15) - 7);
        }
        for (int64_t n = 0; n < N; ++n) {
            s_vals[n] = 0.0078125;
        }
        AddInitializer(builder, initializers, "b", kInt8, { K, N }, w_vals);
        AddInitializer(builder, initializers, "s", kFloat32, { N }, s_vals);
        AddInitializer(builder, initializers, "lo", kFloat32, {}, { -2.0 });
        AddInitializer(builder, initializers, "hi", kFloat32, {}, { 3.5 });
        builder.AddTensor("mm", { 1, M, N }, kFloat32);
        builder.AddOutput("y", { 1, M, N }, kFloat32);
        auto & node     = builder.AddNode("dq_mm", "DynamicQuantizeMatMul", { "a", "b", "s" }, { "mm" });
        node.OpDomain() = "com.microsoft";
        node.SetSinceVersion(1);
        builder.AddNode("clip", "Clip", { "mm", "lo", "hi" }, { "y" });

        std::vector<double> av(M * K);
        for (int64_t i = 0; i < M * K; ++i) {
            av[i] = static_cast<double>(((i * 17 + 7) % 23) - 11) * 0.0625;
        }
        auto       ta   = MakeTensor(kFloat32, { 1, M, K }, av);
        const auto da   = Values(ta);
        float      xmin = 0.0f, xmax = 0.0f;
        for (double v : da) {
            xmin = std::min(xmin, static_cast<float>(v));
            xmax = std::max(xmax, static_cast<float>(v));
        }
        const float   a_scale   = (xmax - xmin) / 255.0f;
        const float   inv_scale = static_cast<float>(1.0 / static_cast<double>(a_scale));
        const int32_t a_zp = static_cast<int32_t>(std::nearbyintf(std::clamp(-xmin * inv_scale, 0.0f, 255.0f))) - 128;
        std::vector<int8_t> aq(M * K);
        for (int64_t i = 0; i < M * K; ++i) {
            aq[i] = static_cast<int8_t>(std::clamp(
                std::nearbyintf(static_cast<float>(da[i]) * inv_scale) + static_cast<float>(a_zp), -128.0f, 127.0f));
        }
        std::vector<double> expected(M * N, 0.0);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                int64_t dot = 0;
                for (int64_t k = 0; k < K; ++k) {
                    dot += static_cast<int64_t>(static_cast<int32_t>(aq[m * K + k]) - a_zp) *
                           static_cast<int64_t>(static_cast<int32_t>(w_vals[k * N + n]));
                }
                expected[m * N + n] =
                    std::clamp(static_cast<double>(dot) * static_cast<double>(a_scale) * s_vals[n], -2.0, 3.5);
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "a", std::move(ta) }
        },
                                  initializers, 4, "matmul_mmt4d_constant_int8");
        ExpectTensorNear(out.at("y"), kFloat32, { 1, M, N }, expected, 2e-2, 1e-2);
    }
}

TEST(OperatorMatmul, BiaslessConstantMatmulReluClipAndRuntimeClipMatchReference) {
    using namespace core::dtype;

    // 1. Biasless FP32/FP16 constant MatMul + Relu / Clip / one-sided Clip / inverted constant Clip.
    for (const auto dtype : { kFloat32, kFloat16 }) {
        for (const int mode : { 0, 1, 2, 3 }) {
            SCOPED_TRACE(std::string(dtype == kFloat32 ? "f32" : "f16") + "_mode" + std::to_string(mode));
            const int64_t M = 9, K = 19, N = 35;
            GraphBuilder  builder("biasless_mm_act");
            TensorMap     initializers;
            builder.AddInput("x", { M, K }, dtype);
            std::vector<double> w_vals(K * N);
            for (int64_t i = 0; i < K * N; ++i) {
                w_vals[i] = static_cast<double>(((i * 5 + 1) % 13) - 6) * 0.0625;
            }
            AddInitializer(builder, initializers, "w", dtype, { K, N }, w_vals);
            builder.AddTensor("mm", { M, N }, dtype);
            builder.AddOutput("y", { M, N }, dtype);
            builder.AddNode("mm", "MatMul", { "x", "w" }, { "mm" });
            if (mode == 0) {
                builder.AddNode("relu", "Relu", { "mm" }, { "y" });
            } else if (mode == 1) {
                auto & clip = builder.AddNode("clip", "Clip", { "mm" }, { "y" });
                clip.AddAttribute("min", -0.5f);
                clip.AddAttribute("max", 0.75f);
            } else if (mode == 2) {
                auto & clip = builder.AddNode("clip", "Clip", { "mm" }, { "y" });
                clip.AddAttribute("min", -0.25f);
            } else {
                auto & clip = builder.AddNode("clip", "Clip", { "mm" }, { "y" });
                clip.AddAttribute("min", 1.5f);
                clip.AddAttribute("max", -0.5f);  // ONNX inverted constant clip -> constant -0.5
            }

            std::vector<double> x_vals(M * K);
            for (int64_t i = 0; i < M * K; ++i) {
                x_vals[i] = static_cast<double>(((i * 7 + 2) % 15) - 7) * 0.125;
            }
            auto                tx = MakeTensor(dtype, { M, K }, x_vals);
            const auto          dx = Values(tx), dw = Values(initializers.at("w"));
            std::vector<double> expected(M * N, 0.0);
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        acc += dx[m * K + k] * dw[k * N + n];
                    }
                    if (mode == 0) {
                        acc = std::max(0.0, acc);
                    } else if (mode == 1) {
                        acc = std::clamp(acc, -0.5, 0.75);
                    } else if (mode == 2) {
                        acc = std::max(-0.25, acc);
                    } else {
                        acc = -0.5;
                    }
                    expected[m * N + n] = acc;
                }
            }
            const auto out = RunGraph(builder.Build(),
                                      {
                                          { "x", std::move(tx) }
            },
                                      initializers, 2, "matmul_mmt4d_constant");
            ExpectTensorNear(out.at("y"), dtype, { M, N }, expected, dtype == kFloat32 ? 1e-4 : 3e-2);
        }
    }

    // 2. Runtime-bounded Clip (including inverted min > max) stays standalone and preserves ONNX semantics.
    {
        const int64_t M = 5, K = 16, N = 16;
        GraphBuilder  builder("mm_runtime_clip_e2e");
        TensorMap     initializers;
        builder.AddInput("x", { M, K }, kFloat32);
        builder.AddInput("lo", {}, kFloat32);
        builder.AddInput("hi", {}, kFloat32);
        AddInitializer(builder, initializers, "w", kFloat32, { K, N }, std::vector<double>(K * N, 0.125));
        builder.AddTensor("mm", { M, N }, kFloat32);
        builder.AddOutput("y", { M, N }, kFloat32);
        builder.AddNode("mm", "MatMul", { "x", "w" }, { "mm" });
        builder.AddNode("clip", "Clip", { "mm", "lo", "hi" }, { "y" });

        auto       tx  = MakeTensor(kFloat32, { M, K }, std::vector<double>(M * K, 1.0));
        auto       tlo = MakeTensor(kFloat32, {}, { 3.0 });
        auto       thi = MakeTensor(kFloat32, {}, { -1.0 });
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x",  std::move(tx)  },
                                      { "lo", std::move(tlo) },
                                      { "hi", std::move(thi) }
        },
                                  initializers, 2, "matmul_mmt4d_constant");
        ExpectTensorNear(out.at("y"), kFloat32, { M, N }, std::vector<double>(M * N, -1.0), 1e-6);
    }

    // 3. INT8 requant constant MatMul + DQ -> Clip -> Q fuses into code-domain epilogue bounds.
    {
        const int64_t M = 9, K = 16, N = 35;
        GraphBuilder  builder("int8_mm_clip_e2e");
        TensorMap     initializers;
        builder.AddInput("x", { M, K }, kInt8);
        std::vector<double> w_vals(K * N);
        for (int64_t i = 0; i < K * N; ++i) {
            w_vals[i] = static_cast<double>(((i * 5 + 1) % 9) - 4);
        }
        AddInitializer(builder, initializers, "w", kInt8, { K, N }, w_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, {}, { 0.125 });
        AddInitializer(builder, initializers, "xz", kInt8, {}, { 2 });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { 0.25 });
        AddInitializer(builder, initializers, "wz", kInt8, {}, { 0 });
        AddInitializer(builder, initializers, "ys", kFloat32, {}, { 0.5 });
        AddInitializer(builder, initializers, "yz", kInt8, {}, { -4 });
        builder.AddTensor("xdq", { M, K }, kFloat32);
        builder.AddTensor("wdq", { K, N }, kFloat32);
        builder.AddTensor("mr", { M, N }, kFloat32);
        builder.AddTensor("mq", { M, N }, kInt8);
        builder.AddTensor("md", { M, N }, kFloat32);
        builder.AddTensor("cl", { M, N }, kFloat32);
        builder.AddOutput("y", { M, N }, kInt8);
        builder.AddNode("dx", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
        builder.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
        builder.AddNode("mm", "MatMul", { "xdq", "wdq" }, { "mr" });
        builder.AddNode("qm", "QuantizeLinear", { "mr", "ys", "yz" }, { "mq" });
        builder.AddNode("dm", "DequantizeLinear", { "mq", "ys", "yz" }, { "md" });
        auto & clip = builder.AddNode("clip", "Clip", { "md" }, { "cl" });
        clip.AddAttribute("min", 0.0f);
        clip.AddAttribute("max", 6.0f);
        builder.AddNode("qy", "QuantizeLinear", { "cl", "ys", "yz" }, { "y" });

        std::vector<double> x_vals(M * K);
        for (int64_t i = 0; i < M * K; ++i) {
            x_vals[i] = static_cast<double>(((i * 7 + 3) % 21) - 10);
        }
        auto                tx = MakeTensor(kInt8, { M, K }, x_vals);
        const auto          dx = Values(tx), dw = Values(initializers.at("w"));
        std::vector<double> expected(M * N, 0.0);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += (dx[m * K + k] - 2.0) * 0.125 * dw[k * N + n] * 0.25;
                }
                const double q_raw  = std::clamp(std::nearbyint(acc / 0.5) - 4.0, -128.0, 127.0);
                const double real_c = std::clamp((q_raw + 4.0) * 0.5, 0.0, 6.0);
                expected[m * N + n] = std::clamp(std::nearbyint(real_c / 0.5) - 4.0, -128.0, 127.0);
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", std::move(tx) }
        },
                                  initializers, 2, "matmul_mmt4d_constant_int8");
        ExpectTensorNear(out.at("y"), kInt8, { M, N }, expected, 1.0);
    }
}
}  // namespace
}  // namespace spacemit::test
