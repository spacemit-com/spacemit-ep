// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "backend/default/operator_manager.h"
#include "operator_test_utils.h"
#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/frontend/frontend_optimize.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include "spacemit_ep_core.h"
#include "spe_kernel_ext.h"

#include <array>
#include <cmath>
#include <cstring>
#include <memory>

#include <gtest/gtest.h>

using mlir::speir::spekernel_ext::Panel;

namespace spacemit::test {
namespace {

constexpr auto kF32 = core::dtype::kFloat32;
constexpr auto kF16 = core::dtype::kFloat16;

double Sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

TEST(DefaultLstm, RecurrenceTakesNoAttributesAndPropagatesIoDtype) {
    namespace pd = paddle::dialect;
    auto * ctx   = pir::IrContext::Instance();
    pd::RegisterOperatorDialect();
    pir::Program program(ctx);
    pir::Builder builder(ctx, program.block());
    const auto   f32 = pir::Float32Type::get(ctx);
    const auto   f16 = pir::Float16Type::get(ctx);
    const auto   i8  = pir::Int8Type::get(ctx);
    for (const auto io : { pir::Type(f32), pir::Type(f16) }) {
        const auto xw = program.block()->AddArg(pir::DenseTensorType::get(ctx, io, common::make_ddim({ 2, 1, 4 })));
        for (const auto r_type : { pir::Type(f32), pir::Type(f16) }) {
            const auto r = program.block()->AddArg(pir::DenseTensorType::get(ctx, r_type, common::make_ddim({ 4, 1 })));
            const auto op = builder.Build<pd::LstmRecurrenceOp>(xw, r);
            EXPECT_TRUE(op.operation()->attributes().empty());
            EXPECT_EQ(op.result(0).type(), pir::DenseTensorType::get(ctx, io, common::make_ddim({ 2, 1, 1, 1 })));
            EXPECT_EQ(op.result(1).type(), pir::DenseTensorType::get(ctx, io, common::make_ddim({ 1, 1, 1 })));
            EXPECT_EQ(op.result(2).type(), pir::DenseTensorType::get(ctx, io, common::make_ddim({ 1, 1, 1 })));
        }
    }
    EXPECT_TRUE(pd::GetPdAttributeSpecs("pd_op.lstm_recurrence").empty());
    const auto xw    = program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ 2, 1, 4 })));
    const auto bad_r = program.block()->AddArg(pir::DenseTensorType::get(ctx, i8, common::make_ddim({ 4, 1 })));
    EXPECT_THROW(builder.Build<pd::LstmRecurrenceOp>(xw, bad_r), std::exception);

    // Packed rank-5 R schema: [4, ceil(H/nb), ceil(H/kb), inner0, inner1].
    constexpr int64_t kH = 37;
    const auto        xw37 =
        program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ -1, -1, 4 * kH })));
    const auto r_f32_packed =
        program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ 4, 3, 5, 8, 16 })));
    const auto op_f32 = builder.Build<pd::LstmRecurrenceOp>(xw37, r_f32_packed);
    EXPECT_EQ(op_f32.result(0).type(), pir::DenseTensorType::get(ctx, f32, common::make_ddim({ -1, 1, -1, kH })));
    for (const auto inner : {
             std::pair<int64_t, int64_t>{ 32, 8  },
              std::pair<int64_t, int64_t>{ 8,  32 }
    }) {
        const auto r_f16_packed = program.block()->AddArg(
            pir::DenseTensorType::get(ctx, f16, common::make_ddim({ 4, 2, 5, inner.first, inner.second })));
        const auto op_f16 = builder.Build<pd::LstmRecurrenceOp>(xw37, r_f16_packed);
        EXPECT_EQ(op_f16.result(0).type(), pir::DenseTensorType::get(ctx, f32, common::make_ddim({ -1, 1, -1, kH })));
    }
    // Reject non-permuted FP32, wrong group, wrong block counts, and dynamic xw[2].
    const auto bad_f32_noperm =
        program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ 4, 3, 5, 16, 8 })));
    const auto bad_group =
        program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ 1, 3, 5, 8, 16 })));
    const auto bad_nc =
        program.block()->AddArg(pir::DenseTensorType::get(ctx, f16, common::make_ddim({ 4, 3, 5, 32, 8 })));
    const auto xw_dyn_h = program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ 2, 1, -1 })));
    EXPECT_THROW(builder.Build<pd::LstmRecurrenceOp>(xw37, bad_f32_noperm), std::exception);
    EXPECT_THROW(builder.Build<pd::LstmRecurrenceOp>(xw37, bad_group), std::exception);
    EXPECT_THROW(builder.Build<pd::LstmRecurrenceOp>(xw37, bad_nc), std::exception);
    EXPECT_THROW(builder.Build<pd::LstmRecurrenceOp>(xw_dyn_h, r_f32_packed), std::exception);
}

TEST(DefaultLstm, HalfPrecisionInitialStatesAndOmittedMiddleOutput) {
    GraphBuilder builder("lstm_half");
    TensorMap    initializers;
    builder.AddInput("X", { 2, 1, 2 }, kF16);
    builder.AddInput("B", { 1, 8 }, kF16);
    builder.AddInput("H", { 1, 1, 1 }, kF16);
    builder.AddInput("C", { 1, 1, 1 }, kF16);
    AddInitializer(builder, initializers, "W", kF16, { 1, 4, 2 }, { 0.5, -0.5, 0.25, 0.5, 0.5, 0.5, 1, -1 });
    AddInitializer(builder, initializers, "R", kF16, { 1, 4, 1 }, { -0.5, 0.75, -0.25, 0.5 });
    builder.AddOutput("Y", { 2, 1, 1, 1 }, kF16);
    builder.AddOutput("Yc", { 1, 1, 1 }, kF16);
    auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R", "B", "", "H", "C" }, { "Y", "", "Yc" });
    node.AddAttribute("hidden_size", 1);
    node.SetSinceVersion(14);

    const std::vector<double> x{ 0.125, -0.5, 0.75, 0.25 };
    const std::vector<double> b{ 0.125, 0.5, -0.5, 0.25, 0.25, -0.25, 0.125, -0.375 };
    const TensorMap           inputs{
                  { "X", MakeTensor(kF16, { 2, 1, 2 }, x)        },
                  { "B", MakeTensor(kF16, { 1, 8 },    b)        },
                  { "H", MakeTensor(kF16, { 1, 1, 1 }, { 0.25 }) },
                  { "C", MakeTensor(kF16, { 1, 1, 1 }, { -0.5 }) },
    };
    const auto outputs = RunGraph(builder.Build(), inputs, initializers, 3, "lstm_recurrence");

    // Distinct gate weights and both bias halves make IOFC swaps observable.
    double              h = 0.25;
    double              c = -0.5;
    std::vector<double> y;
    for (size_t step = 0; step < 2; ++step) {
        const double x0 = x[2 * step], x1 = x[2 * step + 1];
        const double i = Sigmoid(0.5 * x0 - 0.5 * x1 - 0.5 * h + 0.375);
        const double o = Sigmoid(0.25 * x0 + 0.5 * x1 + 0.75 * h + 0.25);
        const double f = Sigmoid(0.5 * x0 + 0.5 * x1 - 0.25 * h - 0.375);
        const double g = std::tanh(x0 - x1 + 0.5 * h - 0.125);
        c              = f * c + i * g;
        h              = o * std::tanh(c);
        y.push_back(h);
    }
    ExpectTensorNear(outputs.at("Y"), kF16, { 2, 1, 1, 1 }, y, 1e-3, 0);
    ExpectTensorNear(outputs.at("Yc"), kF16, { 1, 1, 1 }, { c }, 1e-3, 0);
}

class DefaultDynamicQuantizeLstm : public ::testing::TestWithParam<bool> {};

TEST_P(DefaultDynamicQuantizeLstm, QuantizesBothProjectionsWithOnnxGateEncodings) {
    const bool   unsigned_weights = GetParam();
    const auto   storage          = unsigned_weights ? core::dtype::kUInt8 : core::dtype::kInt8;
    const double offset           = unsigned_weights ? 128 : 0;
    auto         encode           = [&](std::vector<double> values) {
        for (auto & value : values) {
            value += offset;
        }
        return values;
    };
    GraphBuilder builder("dynamic_quantize_lstm");
    TensorMap    initializers;
    builder.AddInput("X", { 2, 2, 2 }, kF32);
    AddInitializer(builder, initializers, "W", storage, { 1, 2, 4 }, encode({ 2, -5, 9, 4, 3, 5, -1, -3 }));
    AddInitializer(builder, initializers, "R", storage, { 1, 1, 4 }, encode({ 9, -4, -6, 5 }));
    AddInitializer(builder, initializers, "Ws", kF32, { 1, 4 }, { 0.18, 0.11, 0.08, 0.15 });
    AddInitializer(builder, initializers, "Wz", storage, { 1, 4 }, encode({ 0, 0, 0, 0 }));
    AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { 0.17 });
    AddInitializer(builder, initializers, "Rz", storage, { 1 }, encode({ -4 }));
    AddInitializer(builder, initializers, "B", kF32, { 1, 8 }, { 0.02, 0.03, -0.05, 0.3, -0.2, 0.04, 0.1, 0.12 });
    AddInitializer(builder, initializers, "H", kF32, { 1, 2, 1 }, { 0.4, -0.21 });
    if (!unsigned_weights) {
        builder.AddOutput("Y", { 2, 1, 2, 1 }, kF32);
    }
    builder.AddOutput("Yh", { 1, 2, 1 }, kF32);
    builder.AddOutput("Yc", { 1, 2, 1 }, kF32);
    auto & node     = builder.AddNode("dq_lstm", "DynamicQuantizeLSTM",
                                      { "X", "W", "R", "B", "", "H", "", "", "Ws", "Wz", "Rs", "Rz" },
                                      { unsigned_weights ? "" : "Y", "Yh", "Yc" });
    node.OpDomain() = framework::kMSDomain;
    node.SetSinceVersion(1);
    node.AddAttribute("hidden_size", 1);
    const TensorMap inputs{
        { "X", MakeTensor(kF32, { 2, 2, 2 }, { 0.32, -0.82, 1.14, 0.08, 0.53, 0.75, -0.22, -0.13 }) }
    };
    // INT8 weights must reach the projection as an integer matmul: the weight
    // dequantization is fused into it instead of being materialized as FP32.
    // UINT8 weights have no integer path and keep the FP32 projection.
    const auto outputs = RunGraph(builder.Build(), inputs, initializers, 4,
                                  unsigned_weights ? "matmul_mmt4d_constant" : "matmul_mmt4d_constant_int8");

    // Expected values come from ORT CPU. ORT also quantizes the hidden state to
    // UINT8 at every step, while the Default recurrence keeps it in FP32; that
    // drifts these outputs by up to 2.7e-4. The bound sits between that drift
    // and the 1.4e-3 error left if the X projection skipped UINT8 rounding.
    const double tolerance = 5e-4;
    if (!unsigned_weights) {
        ExpectTensorNear(outputs.at("Y"), kF32, { 2, 1, 2, 1 }, { 0.18082587, 0.10415465, 0.33919847, 0.18037397 },
                         tolerance, 0);
    }
    ExpectTensorNear(outputs.at("Yh"), kF32, { 1, 2, 1 }, { 0.33919847, 0.18037397 }, tolerance, 0);
    ExpectTensorNear(outputs.at("Yc"), kF32, { 1, 2, 1 }, { 0.72334081, 0.35435796 }, tolerance, 0);
}

INSTANTIATE_TEST_SUITE_P(Fast, DefaultDynamicQuantizeLstm, ::testing::Bool());

// A recurrent scale whose decoded 8-bit values exceed finite FP16 must fall back
// to FP32 R instead of overflowing to Inf/NaN.
TEST(DefaultLstm, DynamicQuantizeFallsBackToFp32RWhenScaleExceedsFp16Range) {
    GraphBuilder builder("dq_lstm_large_r_scale");
    TensorMap    initializers;
    builder.AddInput("X", { 2, 1, 1 }, kF32);
    AddInitializer(builder, initializers, "W", core::dtype::kInt8, { 1, 1, 4 }, { 1, 1, 1, 1 });
    AddInitializer(builder, initializers, "R", core::dtype::kInt8, { 1, 1, 4 }, { 127, 127, 127, 127 });
    AddInitializer(builder, initializers, "Ws", kF32, { 1 }, { 0.25 });
    AddInitializer(builder, initializers, "Wz", core::dtype::kInt8, { 1 }, { 0 });
    AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { 600.0 });
    AddInitializer(builder, initializers, "Rz", core::dtype::kInt8, { 1 }, { 0 });
    builder.AddOutput("Yh", { 1, 1, 1 }, kF32);
    auto & node     = builder.AddNode("dq_lstm", "DynamicQuantizeLSTM",
                                      { "X", "W", "R", "", "", "", "", "", "Ws", "Wz", "Rs", "Rz" }, { "", "Yh" });
    node.OpDomain() = framework::kMSDomain;
    node.SetSinceVersion(1);
    node.AddAttribute("hidden_size", 1);
    const TensorMap inputs{
        { "X", MakeTensor(kF32, { 2, 1, 1 }, { 0.5, 0.25 }) }
    };
    // Step 0 starts from h=0 (0 * Inf would be NaN if R overflowed FP16).
    const auto   outputs = RunGraph(builder.Build(), inputs, initializers, 2, "lstm_recurrence");
    const double g0      = 0.5 * 0.25;
    const double c1      = Sigmoid(g0) * std::tanh(g0);
    const double h1      = Sigmoid(g0) * std::tanh(c1);
    const double g1      = 0.25 * 0.25 + 127.0 * 600.0 * h1;
    const double c2      = Sigmoid(g1) * c1 + Sigmoid(g1) * std::tanh(g1);
    const double h2      = Sigmoid(g1) * std::tanh(c2);
    ExpectTensorNear(outputs.at("Yh"), kF32, { 1, 1, 1 }, { h2 }, 5e-4, 0);
}

// An 8-bit R whose decoded values all fit in normal FP16 is decoded to FP16, so
// the recurrence rounds h and R*h to FP16 at every step. The expected value is
// computed in FP32 with R kept at full precision; the tolerance covers that
// rounding and nothing larger.
TEST(DefaultLstm, DynamicQuantizeDecodesRecurrentWeightAsFp16WhenItFits) {
    GraphBuilder builder("dq_lstm_fp16_r");
    TensorMap    initializers;
    builder.AddInput("X", { 3, 1, 1 }, kF32);
    AddInitializer(builder, initializers, "W", core::dtype::kInt8, { 1, 1, 4 }, { 4, -3, 2, 5 });
    AddInitializer(builder, initializers, "R", core::dtype::kInt8, { 1, 1, 4 }, { 9, -7, 3, -11 });
    AddInitializer(builder, initializers, "Ws", kF32, { 1 }, { 0.05 });
    AddInitializer(builder, initializers, "Wz", core::dtype::kInt8, { 1 }, { 0 });
    AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { 0.02 });
    AddInitializer(builder, initializers, "Rz", core::dtype::kInt8, { 1 }, { 0 });
    builder.AddOutput("Yh", { 1, 1, 1 }, kF32);
    auto & node     = builder.AddNode("dq_lstm", "DynamicQuantizeLSTM",
                                      { "X", "W", "R", "", "", "", "", "", "Ws", "Wz", "Rs", "Rz" }, { "", "Yh" });
    node.OpDomain() = framework::kMSDomain;
    node.SetSinceVersion(1);
    node.AddAttribute("hidden_size", 1);
    const TensorMap inputs{
        { "X", MakeTensor(kF32, { 3, 1, 1 }, { 0.4, -0.3, 0.6 }) }
    };
    const auto outputs = RunGraph(builder.Build(), inputs, initializers, 1, "lstm_recurrence");

    // Reference keeps R at full precision and only rounds the hidden state to
    // FP16 between steps, matching the recurrence's FP16 R path.
    double h = 0.0, c = 0.0;
    for (double value : { 0.4, -0.3, 0.6 }) {
        const double i = Sigmoid(value * 0.2 + h * 0.18);
        const double o = Sigmoid(value * -0.15 + h * -0.14);
        const double f = Sigmoid(value * 0.1 + h * 0.06);
        const double g = std::tanh(value * 0.25 + h * -0.22);
        c              = f * c + i * g;
        h              = static_cast<double>(static_cast<_Float16>(o * std::tanh(c)));
    }
    ExpectTensorNear(outputs.at("Yh"), kF32, { 1, 1, 1 }, { h }, 5e-5, 0);
}

// H > 1 forces the gate-column split, which copies a subset of R rows per worker.
// FP16 R changes that copy from elements to bytes, so the split must still match
// the single-worker result exactly.
TEST(DefaultLstm, Fp16RecurrentWeightMatchesAcrossGateSplit) {
    constexpr int64_t kSteps = 4, kInput = 2, kHidden = 3;
    const auto        pattern = [](size_t count, size_t salt) {
        std::vector<double> values(count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = (static_cast<double>((i * 7919 + salt * 104729) % 101) - 50.0) * 0.01;
        }
        return values;
    };
    const auto run = [&](int64_t workers) {
        GraphBuilder builder("lstm_fp16_r_gate_split");
        TensorMap    initializers;
        builder.AddInput("X", { kSteps, 1, kInput }, kF16);
        builder.AddOutput("Yh", { 1, 1, kHidden }, kF16);
        builder.AddOutput("Yc", { 1, 1, kHidden }, kF16);
        AddInitializer(builder, initializers, "W", kF16, { 1, 4 * kHidden, kInput }, pattern(4 * kHidden * kInput, 1));
        AddInitializer(builder, initializers, "R", kF16, { 1, 4 * kHidden, kHidden },
                       pattern(4 * kHidden * kHidden, 2));
        AddInitializer(builder, initializers, "B", kF16, { 1, 8 * kHidden }, pattern(8 * kHidden, 3));
        auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R", "B" }, { "", "Yh", "Yc" });
        node.AddAttribute("hidden_size", static_cast<int>(kHidden));
        node.SetSinceVersion(14);
        std::vector<double> x(kSteps * kInput);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = 0.05 * static_cast<double>(i) - 0.1;
        }
        return RunGraph(builder.Build(),
                        {
                            { "X", MakeTensor(kF16, { kSteps, 1, kInput }, x) }
        },
                        initializers, workers, "lstm_recurrence");
    };
    const auto single = run(1);
    const auto split  = run(4);
    for (const auto * name : { "Yh", "Yc" }) {
        EXPECT_EQ(single.at(name).bytes, split.at(name).bytes) << name;
    }
}

TEST(DefaultLstm, UpdatesSequenceAndBatchGeometryOnRebind) {
    GraphBuilder builder("lstm_rebind");
    TensorMap    initializers;
    builder.AddInput("X", { -1, -1, 1 }, kF32);
    AddInitializer(builder, initializers, "W", kF32, { 1, 4, 1 }, { 0, 0, 0, 1 });
    AddInitializer(builder, initializers, "R", kF32, { 1, 4, 1 }, { 0, 0, 0, 0.5 });
    builder.AddOutput("Y", { -1, 1, -1, 1 }, kF32);
    auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R" }, { "Y" });
    node.AddAttribute("hidden_size", 1);
    node.SetSinceVersion(14);

    const std::array<int64_t, 4>     lengths{ 2, 2, 3, 2 }, batches{ 2, 2, 1, 2 };
    std::vector<TensorMap>           input_batches;
    std::vector<std::vector<double>> expected;
    for (size_t frame = 0; frame < lengths.size(); ++frame) {
        const auto          length = lengths[frame], batch = batches[frame];
        std::vector<double> h(batch), c(batch), x(length * batch), y(length * batch);
        for (int64_t i = 0; i < length * batch; ++i) {
            x[i]         = 0.125 * (1 + i + frame);
            const auto b = i % batch;
            c[b]         = 0.5 * (c[b] + std::tanh(x[i] + 0.5 * h[b]));
            h[b]         = 0.5 * std::tanh(c[b]);
            y[i]         = h[b];
        }
        input_batches.push_back({
            { "X", MakeTensor(kF32, { length, batch, 1 }, x) }
        });
        expected.push_back(y);
    }
    const auto outputs = RunGraphSequence(builder.Build(), input_batches, initializers, 3, "lstm_recurrence");
    ASSERT_EQ(outputs.size(), lengths.size());
    for (size_t frame = 0; frame < lengths.size(); ++frame) {
        ExpectTensorNear(outputs[frame].at("Y"), kF32, { lengths[frame], 1, batches[frame], 1 }, expected[frame], 3e-5,
                         0);
    }
}

// The recurrence splits work over batch rows when there are enough of them and
// over hidden columns otherwise. Both splits, with even and uneven partitions,
// must reproduce the single-worker result exactly: the per-element arithmetic is
// independent of who computes it.
struct WorkerSplitCase {
    bool    dynamic;
    int64_t batch;
    int64_t workers;
};

class DefaultLstmWorkerSplit : public ::testing::TestWithParam<WorkerSplitCase> {};

TEST_P(DefaultLstmWorkerSplit, MatchesSingleWorkerForEveryPartition) {
    const auto [dynamic, batch, workers] = GetParam();
    constexpr int64_t kSteps = 5, kInput = 3, kHidden = 10;
    const auto        pattern = [](size_t count, size_t salt, double scale) {
        std::vector<double> values(count);
        for (size_t i = 0; i < count; ++i) {
            values[i] = (static_cast<double>((i * 7919 + salt * 104729) % 101) - 50.0) * scale;
        }
        return values;
    };
    const auto run = [&](int64_t worker_count) {
        GraphBuilder builder("lstm_worker_split");
        TensorMap    initializers;
        builder.AddInput("X", { kSteps, batch, kInput }, kF32);
        builder.AddOutput("Y", { kSteps, 1, batch, kHidden }, kF32);
        builder.AddOutput("Yh", { 1, batch, kHidden }, kF32);
        builder.AddOutput("Yc", { 1, batch, kHidden }, kF32);
        AddInitializer(builder, initializers, "B", kF32, { 1, 8 * kHidden }, pattern(8 * kHidden, 3, 0.004));
        if (dynamic) {
            const auto int8 = core::dtype::kInt8;
            AddInitializer(builder, initializers, "W", int8, { 1, kInput, 4 * kHidden },
                           pattern(kInput * 4 * kHidden, 1, 0.5));
            AddInitializer(builder, initializers, "R", int8, { 1, kHidden, 4 * kHidden },
                           pattern(kHidden * 4 * kHidden, 2, 0.5));
            AddInitializer(builder, initializers, "Ws", kF32, { 1, 4 * kHidden },
                           std::vector<double>(4 * kHidden, 0.01));
            AddInitializer(builder, initializers, "Wz", int8, { 1, 4 * kHidden }, std::vector<double>(4 * kHidden, 0));
            AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { 0.01 });
            AddInitializer(builder, initializers, "Rz", int8, { 1 }, { 0 });
            auto & node =
                builder.AddNode("lstm", "DynamicQuantizeLSTM",
                                { "X", "W", "R", "B", "", "", "", "", "Ws", "Wz", "Rs", "Rz" }, { "Y", "Yh", "Yc" });
            node.OpDomain() = framework::kMSDomain;
            node.SetSinceVersion(1);
            node.AddAttribute("hidden_size", static_cast<int>(kHidden));
        } else {
            AddInitializer(builder, initializers, "W", kF32, { 1, 4 * kHidden, kInput },
                           pattern(4 * kHidden * kInput, 1, 0.01));
            AddInitializer(builder, initializers, "R", kF32, { 1, 4 * kHidden, kHidden },
                           pattern(4 * kHidden * kHidden, 2, 0.01));
            auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R", "B" }, { "Y", "Yh", "Yc" });
            node.SetSinceVersion(14);
            node.AddAttribute("hidden_size", static_cast<int>(kHidden));
        }
        const TensorMap inputs{
            { "X", MakeTensor(kF32, { kSteps, batch, kInput }, pattern(kSteps * batch * kInput, 4, 0.02)) }
        };
        return RunGraph(builder.Build(), inputs, initializers, worker_count, "lstm_recurrence");
    };
    const auto single = run(1);
    const auto split  = run(workers);
    for (const auto * name : { "Y", "Yh", "Yc" }) {
        EXPECT_EQ(single.at(name).bytes, split.at(name).bytes) << name;
    }
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         DefaultLstmWorkerSplit,
                         ::testing::Values(WorkerSplitCase{ false, 1, 4 },
                                           WorkerSplitCase{ false, 3, 5 },
                                           WorkerSplitCase{ true, 1, 4 },
                                           WorkerSplitCase{ true, 6, 4 }));

INSTANTIATE_TEST_SUITE_P(Full,
                         DefaultLstmWorkerSplit,
                         ::testing::Values(WorkerSplitCase{ false, 6, 4 }, WorkerSplitCase{ true, 3, 5 }));

std::vector<double> DeterministicPattern(size_t count, size_t salt, double scale) {
    std::vector<double> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = (static_cast<double>((i * 7919 + salt * 104729) % 101) - 50.0) * scale;
    }
    return values;
}

// Analytical double-precision forward LSTM reference (ONNX IOFC gate order).
void ReferenceForwardLstm(int64_t                     steps,
                          int64_t                     batch,
                          int64_t                     input_size,
                          int64_t                     hidden_size,
                          const std::vector<double> & x,
                          const std::vector<double> & w,
                          const std::vector<double> & r,
                          const std::vector<double> & b,
                          std::vector<double> &       y,
                          std::vector<double> &       yh,
                          std::vector<double> &       yc) {
    y.assign(static_cast<size_t>(steps * batch * hidden_size), 0.0);
    yh.assign(static_cast<size_t>(batch * hidden_size), 0.0);
    yc.assign(static_cast<size_t>(batch * hidden_size), 0.0);
    for (int64_t t = 0; t < steps; ++t) {
        std::vector<double> next_h(static_cast<size_t>(batch * hidden_size), 0.0);
        for (int64_t b_idx = 0; b_idx < batch; ++b_idx) {
            std::vector<double> gates(static_cast<size_t>(4 * hidden_size), 0.0);
            for (int64_t g = 0; g < 4 * hidden_size; ++g) {
                double sum = 0.0;
                for (int64_t k = 0; k < input_size; ++k) {
                    sum += x[static_cast<size_t>((t * batch + b_idx) * input_size + k)] *
                           w[static_cast<size_t>(g * input_size + k)];
                }
                for (int64_t k = 0; k < hidden_size; ++k) {
                    sum +=
                        yh[static_cast<size_t>(b_idx * hidden_size + k)] * r[static_cast<size_t>(g * hidden_size + k)];
                }
                if (!b.empty()) {
                    sum += b[static_cast<size_t>(g)] + b[static_cast<size_t>(4 * hidden_size + g)];
                }
                gates[static_cast<size_t>(g)] = sum;
            }
            for (int64_t j = 0; j < hidden_size; ++j) {
                const double i = Sigmoid(gates[static_cast<size_t>(j)]);
                const double o = Sigmoid(gates[static_cast<size_t>(hidden_size + j)]);
                const double f = Sigmoid(gates[static_cast<size_t>(2 * hidden_size + j)]);
                const double g = std::tanh(gates[static_cast<size_t>(3 * hidden_size + j)]);
                const size_t s = static_cast<size_t>(b_idx * hidden_size + j);
                yc[s]          = f * yc[s] + i * g;
                next_h[s]      = o * std::tanh(yc[s]);
                y[static_cast<size_t>((t * batch + b_idx) * hidden_size + j)] = next_h[s];
            }
        }
        yh = std::move(next_h);
    }
}

TEST(DefaultLstm, HoistsPackedRecurrentWeightIntoModuleInit) {
    constexpr int64_t kSteps = 2, kInput = 4, kHidden = 37;
    const auto        attach_initializers = [](framework::SpineGraph & graph, const TensorMap & initializers) {
        for (const auto & entry : initializers) {
            const auto & name   = entry.first;
            const auto & tensor = entry.second;
            auto         data   = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            data->set_name(name);
            const auto onnx_dtype = [&] {
                switch (core::DTypeKey(tensor.dtype)) {
                    case core::DTypeKey(core::dtype::kFloat32):
                        return ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
                    case core::DTypeKey(core::dtype::kFloat16):
                        return ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
                    case core::DTypeKey(core::dtype::kInt8):
                        return ONNX_NAMESPACE::TensorProto_DataType_INT8;
                    case core::DTypeKey(core::dtype::kUInt8):
                        return ONNX_NAMESPACE::TensorProto_DataType_UINT8;
                    default:
                        SPINE_THROW_INVALID_ARGUMENT("unsupported test initializer dtype");
                }
            }();
            data->set_data_type(onnx_dtype);
            for (auto dim : tensor.shape) {
                data->add_dims(dim);
            }
            data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
            graph.AddInitializerData(std::move(data), true);
        }
    };
    const auto verify_packed = [&](const std::unique_ptr<framework::SpineGraph> & graph,
                                   const cinn::common::Target & target, const std::vector<int64_t> & expected_r_shape) {
        auto imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph);
        cinn::tile_compiler::FrontendOptimizer::Optimize(imported, target);
        auto * block = imported.program->block();
        ASSERT_NE(imported.constant_bindings.init, nullptr);
        auto init       = imported.constant_bindings.init->dyn_cast<paddle::dialect::ModuleInitOp>();
        bool found_pack = false;
        for (auto & op : *init.body()) {
            if (auto pack = op.dyn_cast<paddle::dialect::Conv2dMmt4dPackWeightOp>()) {
                if (pack.group() == 4) {
                    found_pack = true;
                }
            }
        }
        EXPECT_TRUE(found_pack);

        pir::Operation * lstm_op = nullptr;
        for (auto & op : *block) {
            if (op.name() == "pd_op.lstm_recurrence") {
                lstm_op = &op;
            }
        }
        ASSERT_NE(lstm_op, nullptr);
        const auto r_val = lstm_op->operand_source(1);
        ASSERT_EQ(r_val.defining_op(), imported.constant_bindings.init);
        const auto r_type = r_val.type().dyn_cast<pir::DenseTensorType>();
        ASSERT_TRUE(static_cast<bool>(r_type));
        EXPECT_EQ(common::vectorize<int64_t>(r_type.dims()), expected_r_shape);
    };

    const auto default_target = cinn::common::MakeSpacemiTTarget();
    // 1. FP32 LSTM (static and dynamic S/B): always permuted 16x8 -> [4, 3, 5, 8, 16].
    for (bool dynamic_sb : { false, true }) {
        GraphBuilder builder(dynamic_sb ? "lstm_f32_dyn" : "lstm_f32");
        TensorMap    initializers;
        const auto   s = dynamic_sb ? -1 : kSteps;
        const auto   b = dynamic_sb ? -1 : int64_t{ 1 };
        builder.AddInput("X", { s, b, kInput }, kF32);
        builder.AddOutput("Y", { s, 1, b, kHidden }, kF32);
        AddInitializer(builder, initializers, "W", kF32, { 1, 4 * kHidden, kInput },
                       DeterministicPattern(4 * kHidden * kInput, 1, 0.01));
        AddInitializer(builder, initializers, "R", kF32, { 1, 4 * kHidden, kHidden },
                       DeterministicPattern(4 * kHidden * kHidden, 2, 0.01));
        auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R" }, { "Y" });
        node.AddAttribute("hidden_size", static_cast<int>(kHidden));
        node.SetSinceVersion(14);
        auto graph = builder.Build();
        attach_initializers(*graph, initializers);
        verify_packed(graph, default_target, { 4, 3, 5, 8, 16 });
    }

    // 2. FP16 LSTM: K3 IME2 [4, 2, 5, 32, 8] and K1 RVV permuted [4, 2, 5, 8, 32].
    {
        GraphBuilder builder("lstm_f16");
        TensorMap    initializers;
        builder.AddInput("X", { kSteps, 1, kInput }, kF16);
        builder.AddOutput("Y", { kSteps, 1, 1, kHidden }, kF16);
        AddInitializer(builder, initializers, "W", kF16, { 1, 4 * kHidden, kInput },
                       DeterministicPattern(4 * kHidden * kInput, 3, 0.01));
        AddInitializer(builder, initializers, "R", kF16, { 1, 4 * kHidden, kHidden },
                       DeterministicPattern(4 * kHidden * kHidden, 4, 0.01));
        auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R" }, { "Y" });
        node.AddAttribute("hidden_size", static_cast<int>(kHidden));
        node.SetSinceVersion(14);
        auto graph = builder.Build();
        attach_initializers(*graph, initializers);
#if defined(__x86_64__)
        verify_packed(graph, cinn::common::SpacemiTK3Target(), { 4, 2, 5, 32, 8 });
        verify_packed(graph, cinn::common::SpacemiTK1Target(), { 4, 2, 5, 8, 32 });
#else
        const auto caps = cinn::hlir::framework::MakeTargetCapabilities(default_target);
        const bool ime2 = caps.HasIme2() && caps.VlenBits() == 1024;
        verify_packed(graph, default_target,
                      ime2 ? std::vector<int64_t>{ 4, 2, 5, 32, 8 } : std::vector<int64_t>{ 4, 2, 5, 8, 32 });
#endif
    }

    // 3. DynamicQuantizeLSTM: INT8->FP16, UINT8->FP16 (Cast chain), and large-scale INT8->FP32.
    for (int mode = 0; mode < 3; ++mode) {
        const bool   u8_storage = mode == 1;
        const bool   large_r    = mode == 2;
        const auto   storage    = u8_storage ? core::dtype::kUInt8 : core::dtype::kInt8;
        const double zp_val     = u8_storage ? 128.0 : 0.0;
        GraphBuilder builder("dq_lstm_pack_" + std::to_string(mode));
        TensorMap    initializers;
        builder.AddInput("X", { kSteps, 1, kInput }, kF32);
        builder.AddOutput("Yh", { 1, 1, kHidden }, kF32);
        auto w_vals = DeterministicPattern(kInput * 4 * kHidden, 5 + mode, 0.5);
        auto r_vals = DeterministicPattern(kHidden * 4 * kHidden, 9 + mode, 0.5);
        if (u8_storage) {
            for (auto & v : w_vals) {
                v += 128.0;
            }
            for (auto & v : r_vals) {
                v += 128.0;
            }
        }
        AddInitializer(builder, initializers, "W", storage, { 1, kInput, 4 * kHidden }, w_vals);
        AddInitializer(builder, initializers, "R", storage, { 1, kHidden, 4 * kHidden }, r_vals);
        AddInitializer(builder, initializers, "Ws", kF32, { 1 }, { 0.01 });
        AddInitializer(builder, initializers, "Wz", storage, { 1 }, { zp_val });
        AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { large_r ? 600.0 : 0.01 });
        AddInitializer(builder, initializers, "Rz", storage, { 1 }, { zp_val });
        auto & node     = builder.AddNode("dq_lstm", "DynamicQuantizeLSTM",
                                          { "X", "W", "R", "", "", "", "", "", "Ws", "Wz", "Rs", "Rz" }, { "", "Yh" });
        node.OpDomain() = framework::kMSDomain;
        node.SetSinceVersion(1);
        node.AddAttribute("hidden_size", static_cast<int>(kHidden));
        auto graph = builder.Build();
        attach_initializers(*graph, initializers);
        if (large_r) {
            verify_packed(graph, default_target, { 4, 3, 5, 8, 16 });
        } else {
#if defined(__x86_64__)
            verify_packed(graph, cinn::common::SpacemiTK3Target(), { 4, 2, 5, 32, 8 });
            verify_packed(graph, cinn::common::SpacemiTK1Target(), { 4, 2, 5, 8, 32 });
#else
            const auto caps = cinn::hlir::framework::MakeTargetCapabilities(default_target);
            const bool ime2 = caps.HasIme2() && caps.VlenBits() == 1024;
            verify_packed(graph, default_target,
                          ime2 ? std::vector<int64_t>{ 4, 2, 5, 32, 8 } : std::vector<int64_t>{ 4, 2, 5, 8, 32 });
#endif
        }
    }

    // 4. Runtime (non-initializer) R in PIR must remain unpacked rank-2 [4H, H].
    {
        auto * ctx = pir::IrContext::Instance();
        paddle::dialect::RegisterOperatorDialect();
        pir::Program program(ctx);
        pir::Builder builder(ctx, program.block());
        const auto   f32 = pir::Float32Type::get(ctx);
        const auto   xw_arg =
            program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ kSteps, 1, 4 * kHidden })));
        const auto r_arg =
            program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ 4 * kHidden, kHidden })));
        auto op = builder.Build<paddle::dialect::LstmRecurrenceOp>(xw_arg, r_arg);

        std::vector<pir::Value> outputs{ op.result(0), op.result(1), op.result(2) };
        pir::TensorDataContext  empty_tensors;  // r_arg is NOT registered as an initializer
        std::vector<pir::Value> graph_inputs{ xw_arg, r_arg };
        pir::PirGraphContext    graph_ctx{ outputs, &empty_tensors, &graph_inputs };
        pir::PassManager        pm(ctx);
        pm.AddPass(graph_ctx.Bind(cinn::dialect::ir::CreateOpSpecializationPass(default_target)));
        ASSERT_TRUE(pm.Run(&program));
        const auto r_type = op.operation()->operand_source(1).type().dyn_cast<pir::DenseTensorType>();
        ASSERT_TRUE(static_cast<bool>(r_type));
        EXPECT_EQ(common::vectorize<int64_t>(r_type.dims()), (std::vector<int64_t>{ 4 * kHidden, kHidden }));
    }
}

struct PackedGeometryCase {
    DType   dtype;
    int64_t hidden;
    int64_t batch;
    int64_t workers;
};

class DefaultLstmPackedGeometry : public ::testing::TestWithParam<PackedGeometryCase> {};

TEST_P(DefaultLstmPackedGeometry, MatchesReferenceAndSingleWorkerAcrossPackedBlocks) {
    const auto        param    = GetParam();
    const auto        io_dtype = param.dtype;
    const auto        hidden   = param.hidden;
    const auto        batch    = param.batch;
    const auto        workers  = param.workers;
    constexpr int64_t kSteps = 4, kInput = 5;
    const auto        w_raw = DeterministicPattern(4 * hidden * kInput, 21, 0.01);
    const auto        r_raw = DeterministicPattern(4 * hidden * hidden, 22, 0.01);
    const auto        b_raw = DeterministicPattern(8 * hidden, 23, 0.005);
    const auto        x_raw = DeterministicPattern(kSteps * batch * kInput, 24, 0.02);

    const auto run = [&](int64_t worker_count) {
        GraphBuilder builder("lstm_packed_geom");
        TensorMap    initializers;
        builder.AddInput("X", { kSteps, batch, kInput }, io_dtype);
        builder.AddOutput("Y", { kSteps, 1, batch, hidden }, io_dtype);
        builder.AddOutput("Yh", { 1, batch, hidden }, io_dtype);
        builder.AddOutput("Yc", { 1, batch, hidden }, io_dtype);
        AddInitializer(builder, initializers, "W", io_dtype, { 1, 4 * hidden, kInput }, w_raw);
        AddInitializer(builder, initializers, "R", io_dtype, { 1, 4 * hidden, hidden }, r_raw);
        AddInitializer(builder, initializers, "B", io_dtype, { 1, 8 * hidden }, b_raw);
        auto & node = builder.AddNode("lstm", "LSTM", { "X", "W", "R", "B" }, { "Y", "Yh", "Yc" });
        node.AddAttribute("hidden_size", static_cast<int>(hidden));
        node.SetSinceVersion(14);
        const TensorMap inputs{
            { "X", MakeTensor(io_dtype, { kSteps, batch, kInput }, x_raw) }
        };
        return RunGraph(builder.Build(), inputs, initializers, worker_count, "lstm_recurrence");
    };

    const auto single = run(1);
    const auto split  = run(workers);
    for (const auto * name : { "Y", "Yh", "Yc" }) {
        EXPECT_EQ(single.at(name).bytes, split.at(name).bytes) << name;
    }

    // Round inputs to storage dtype before running double reference.
    const auto          x_q = Values(MakeTensor(io_dtype, { kSteps, batch, kInput }, x_raw));
    const auto          w_q = Values(MakeTensor(io_dtype, { 1, 4 * hidden, kInput }, w_raw));
    const auto          r_q = Values(MakeTensor(io_dtype, { 1, 4 * hidden, hidden }, r_raw));
    const auto          b_q = Values(MakeTensor(io_dtype, { 1, 8 * hidden }, b_raw));
    std::vector<double> ref_y, ref_h, ref_c;
    ReferenceForwardLstm(kSteps, batch, kInput, hidden, x_q, w_q, r_q, b_q, ref_y, ref_h, ref_c);
    const double tol = io_dtype == kF16 ? 2e-3 : 1e-5;
    ExpectTensorNear(split.at("Y"), io_dtype, { kSteps, 1, batch, hidden }, ref_y, tol, 0);
    ExpectTensorNear(split.at("Yh"), io_dtype, { 1, batch, hidden }, ref_h, tol, 0);
    ExpectTensorNear(split.at("Yc"), io_dtype, { 1, batch, hidden }, ref_c, tol, 0);
}

INSTANTIATE_TEST_SUITE_P(
    Fast,
    DefaultLstmPackedGeometry,
    ::testing::Values(PackedGeometryCase{ kF32, 7, 1, 4 },   // H < nb (16), gate_split with idle workers
                      PackedGeometryCase{ kF16, 7, 1, 4 },   // H < nb (32), gate_split with idle workers
                      PackedGeometryCase{ kF32, 37, 1, 3 },  // 3 blocks across 3 workers, tail=5
                      PackedGeometryCase{ kF16, 37, 3, 2 },  // batch > 1, non-multiple of nb=32
                      PackedGeometryCase{ kF16, 64, 1, 4 }   // exact nb=32 multiple, gate_split
                      ));

INSTANTIATE_TEST_SUITE_P(Full,
                         DefaultLstmPackedGeometry,
                         ::testing::Values(PackedGeometryCase{ kF32, 19, 1, 3 },  // non-multiple of nb=16, gate_split
                                           PackedGeometryCase{ kF32, 37, 3, 2 },  // batch > 1, non-multiple of nb=16
                                           PackedGeometryCase{ kF16, 37, 1, 3 },  // non-multiple of nb=32, gate_split
                                           PackedGeometryCase{ kF32, 64, 1, 4 },  // exact nb=16 multiple, gate_split
                                           PackedGeometryCase{ kF16, 64, 3, 2 }   // exact nb=32 multiple, batch split
                                           ));

TEST(DefaultLstm, DynamicQuantizeNonMultipleHiddenMatchesSingleWorker) {
    constexpr int64_t kSteps = 4, kInput = 5, kHidden = 37;
    const auto        w_raw = DeterministicPattern(kInput * 4 * kHidden, 31, 0.5);
    const auto        r_raw = DeterministicPattern(kHidden * 4 * kHidden, 32, 0.5);
    const auto        b_raw = DeterministicPattern(8 * kHidden, 33, 0.005);
    for (int64_t batch : { int64_t{ 1 }, int64_t{ 3 } }) {
        const auto x_raw = DeterministicPattern(kSteps * batch * kInput, 34 + batch, 0.02);
        const auto run   = [&](int64_t workers) {
            GraphBuilder builder("dq_lstm_h37");
            TensorMap    initializers;
            builder.AddInput("X", { kSteps, batch, kInput }, kF32);
            builder.AddOutput("Y", { kSteps, 1, batch, kHidden }, kF32);
            builder.AddOutput("Yh", { 1, batch, kHidden }, kF32);
            builder.AddOutput("Yc", { 1, batch, kHidden }, kF32);
            AddInitializer(builder, initializers, "W", core::dtype::kInt8, { 1, kInput, 4 * kHidden }, w_raw);
            AddInitializer(builder, initializers, "R", core::dtype::kInt8, { 1, kHidden, 4 * kHidden }, r_raw);
            AddInitializer(builder, initializers, "Ws", kF32, { 1 }, { 0.01 });
            AddInitializer(builder, initializers, "Wz", core::dtype::kInt8, { 1 }, { 0 });
            AddInitializer(builder, initializers, "Rs", kF32, { 1 }, { 0.01 });
            AddInitializer(builder, initializers, "Rz", core::dtype::kInt8, { 1 }, { 0 });
            AddInitializer(builder, initializers, "B", kF32, { 1, 8 * kHidden }, b_raw);
            auto & node =
                builder.AddNode("dq_lstm", "DynamicQuantizeLSTM",
                                  { "X", "W", "R", "B", "", "", "", "", "Ws", "Wz", "Rs", "Rz" }, { "Y", "Yh", "Yc" });
            node.OpDomain() = framework::kMSDomain;
            node.SetSinceVersion(1);
            node.AddAttribute("hidden_size", static_cast<int>(kHidden));
            return RunGraph(builder.Build(),
                              {
                                { "X", MakeTensor(kF32, { kSteps, batch, kInput }, x_raw) }
            },
                              initializers, workers, "lstm_recurrence");
        };
        const auto single = run(1);
        const auto split  = run(batch == 1 ? 3 : 2);
        for (const auto * name : { "Y", "Yh", "Yc" }) {
            EXPECT_EQ(single.at(name).bytes, split.at(name).bytes) << "batch=" << batch << " " << name;
        }
    }
}

// Directly exercises both FP16 packed layouts — K3 IME2 [4, nc, kc, 32, 8]
// (perm_inner=false) and K1 RVV [4, nc, kc, 8, 32] (perm_inner=true) — across
// DDR and TCM-cached paths, verifying exact agreement with unpacked FP16 R.
TEST(DefaultLstm, DirectPackedFp16LayoutsMatchUnpackedWithAndWithoutTcm) {
    namespace pd         = paddle::dialect;
    constexpr int64_t kS = 3, kB = 2, kH = 37, kNb = 32, kKb = 8;
    constexpr int64_t kNc = (kH + kNb - 1) / kNb;  // 2
    constexpr int64_t kKc = (kH + kKb - 1) / kKb;  // 5

    const auto           xw_vals = DeterministicPattern(kS * kB * 4 * kH, 41, 0.05);
    const auto           r_vals  = DeterministicPattern(4 * kH * kH, 42, 0.02);
    auto                 xw_t    = MakeTensor(kF32, { kS, kB, 4 * kH }, xw_vals);
    auto                 r_t     = MakeTensor(kF16, { 4 * kH, kH }, r_vals);
    std::vector<uint8_t> r_ime2_bytes(static_cast<size_t>(4 * kNc * kKc * kNb * kKb * sizeof(_spe_fp16_)), 0);
    std::vector<uint8_t> r_rvv_bytes(r_ime2_bytes.size(), 0);
    mlir::speir::spekernel_ext::scalar::spe_conv2d_mmt4d_pack_weight<Panel<_spe_fp16_, kNb, kKb>>(
        reinterpret_cast<const _spe_fp16_ *>(r_t.bytes.data()),
        Panel<_spe_fp16_, kNb, kKb>::from_raw(static_cast<void *>(r_ime2_bytes.data())), kH, 1, 1, 4 * kH, 4, 0, kNc,
        nullptr);
    mlir::speir::spekernel_ext::scalar::spe_conv2d_mmt4d_pack_weight<Panel<_spe_fp16_, kNb, kKb, true>>(
        reinterpret_cast<const _spe_fp16_ *>(r_t.bytes.data()),
        Panel<_spe_fp16_, kNb, kKb, true>::from_raw(static_cast<void *>(r_rvv_bytes.data())), kH, 1, 1, 4 * kH, 4, 0,
        kNc, nullptr);

    auto * ctx = pir::IrContext::Instance();
    pd::RegisterOperatorDialect();

    const auto run_direct = [&](bool packed, bool perm_inner, int64_t workers, size_t tcm_budget) {
        pir::Program program(ctx);
        pir::Builder builder(ctx, program.block());
        const auto   f32 = pir::Float32Type::get(ctx);
        const auto   f16 = pir::Float16Type::get(ctx);
        const auto   xw_arg =
            program.block()->AddArg(pir::DenseTensorType::get(ctx, f32, common::make_ddim({ kS, kB, 4 * kH })));
        const std::vector<int64_t> r_shape =
            packed ? std::vector<int64_t>{ 4, kNc, kKc, perm_inner ? kKb : kNb, perm_inner ? kNb : kKb } :
                     std::vector<int64_t>{ 4 * kH, kH };
        const auto r_arg = program.block()->AddArg(pir::DenseTensorType::get(ctx, f16, common::make_ddim(r_shape)));
        auto       op    = builder.Build<pd::LstmRecurrenceOp>(xw_arg, r_arg);

        std::vector<int64_t> xw_shape{ kS, kB, 4 * kH };
        std::vector<int64_t> r_shape_mut = r_shape;
        std::vector<int64_t> y_shape{ kS, 1, kB, kH }, state_shape{ 1, kB, kH };
        std::vector<float>   y_buf(static_cast<size_t>(kS * kB * kH)), yh_buf(static_cast<size_t>(kB * kH)),
            yc_buf(static_cast<size_t>(kB * kH));

        auto make_dl = [](void * data, DType dt, std::vector<int64_t> & shape) {
            DLTensor t{};
            t.data  = data;
            t.dtype = dt;
            t.ndim  = static_cast<int>(shape.size());
            t.shape = shape.data();
            return t;
        };
        void *   r_data = !packed ? r_t.bytes.data() : perm_inner ? r_rvv_bytes.data() : r_ime2_bytes.data();
        DLTensor xw_dl  = make_dl(xw_t.bytes.data(), kF32, xw_shape);
        DLTensor r_dl   = make_dl(r_data, kF16, r_shape_mut);
        DLTensor y_dl   = make_dl(y_buf.data(), kF32, y_shape);
        DLTensor yh_dl  = make_dl(yh_buf.data(), kF32, state_shape);
        DLTensor yc_dl  = make_dl(yc_buf.data(), kF32, state_shape);

        auto item                 = operator_impl::OperatorManager::CreateOperator(*op.operation());
        item->GetInputs()         = { &xw_dl, &r_dl };
        item->GetConstantInputs() = { false, true };
        item->GetOutputs()        = { &y_dl, &yh_dl, &yc_dl };

        std::vector<operator_impl::SpineTensorInfo> in_specs{ operator_impl::SpineTensorInfo(kF32, xw_shape),
                                                              operator_impl::SpineTensorInfo(kF16, r_shape_mut) };
        std::vector<operator_impl::SpineTensorInfo> out_specs{ operator_impl::SpineTensorInfo(kF32, y_shape),
                                                               operator_impl::SpineTensorInfo(kF32, state_shape),
                                                               operator_impl::SpineTensorInfo(kF32, state_shape) };
        operator_impl::NativeKernelOptions          options;
        options.arch             = 0;  // scalar host
        options.workers          = workers;
        options.shared_mem_bytes = tcm_budget;
        auto dispatch            = operator_impl::CreateLstmRecurrenceDispatch(*item, in_specs, out_specs, options);
        dispatch->ReDispatch(*item, in_specs, out_specs, options);
        std::unique_ptr<void, decltype(&spert::Free)> workspace(spert::Alloc(dispatch->WorkspaceBytes()), &spert::Free);
        EXPECT_TRUE(workspace != nullptr);
        spert::Stream stream(spert::default_backend(), 1);
        auto          future = stream.launch(spert::Grid(workers), [&](spert::Context * context) {
            dispatch->Run(item->GetInputs(), item->GetOutputs(), workspace.get(), context->program_id(0), workers,
                                   context);
        });
        EXPECT_TRUE(future.valid());
        EXPECT_EQ(future.sync(), spert::Status::Ok);
        return std::array<std::vector<float>, 3>{ std::move(y_buf), std::move(yh_buf), std::move(yc_buf) };
    };

    const auto unpacked_ref = run_direct(false, false, 1, 0);
    // Test both perm_inner=false (K3 IME2) and perm_inner=true (K1 RVV),
    // with workers=1 (TCM reuse across time) and workers=3 (gate_split with b=2 > 1).
    for (bool perm_inner : { false, true }) {
        for (int64_t workers : { int64_t{ 1 }, int64_t{ 3 } }) {
            const auto ddr = run_direct(true, perm_inner, workers, 0);
            const auto tcm = run_direct(true, perm_inner, workers, 256 * 1024);
            for (size_t out = 0; out < 3; ++out) {
                EXPECT_EQ(ddr[out], tcm[out]) << "perm=" << perm_inner << " workers=" << workers << " out=" << out;
                ASSERT_EQ(ddr[out].size(), unpacked_ref[out].size());
                for (size_t i = 0; i < ddr[out].size(); ++i) {
                    EXPECT_NEAR(ddr[out][i], unpacked_ref[out][i], 1e-5f)
                        << "perm=" << perm_inner << " workers=" << workers << " out=" << out << " i=" << i;
                }
            }
        }
    }
}

}  // namespace
}  // namespace spacemit::test
