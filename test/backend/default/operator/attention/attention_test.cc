// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/native_kernel.h"
#include "backend/default/spine_default_capability.h"
#include "common/se_module_test_graph.h"
#include "contrib_ops/attention.h"
#include "operator_test_utils.h"
#include "pir_item_fixture.h"
#include "spe_kernel_artifacts.h"
#include "spert_arch_info.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

// =============================================================================
// Attention (Fused QKV / Softmax / Cooperative Schedule / Dynamic)
// =============================================================================

struct AttentionCase {
    Precision precision;
    bool      packed, mask, scales;
};

float RoundAttention(float value, DType dtype) {
    return dtype == core::dtype::kFloat16 ? static_cast<float>(static_cast<_Float16>(value)) : value;
}

std::vector<double> AttentionReference(const std::vector<double> &  q,
                                       const std::vector<double> &  k,
                                       const std::vector<double> &  v,
                                       const std::vector<double> &  mask,
                                       DType                        dtype,
                                       bool                         packed,
                                       int64_t                      batch,
                                       int64_t                      heads,
                                       int64_t                      sequence,
                                       int64_t                      depth,
                                       int64_t                      value_depth,
                                       const std::array<float, 4> & scales) {
    const auto offset = [&](int64_t b, int64_t h, int64_t s, int64_t d, int64_t width) {
        return packed ? ((b * sequence + s) * heads + h) * width + d : ((b * heads + h) * sequence + s) * width + d;
    };
    const auto rounded = [dtype](float value) {
        return RoundAttention(value, dtype);
    };
    std::vector<double> output(v.size());
    std::vector<float>  scores(sequence), probabilities(sequence);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t row = 0; row < sequence; ++row) {
                float maximum = -std::numeric_limits<float>::infinity();
                for (int64_t col = 0; col < sequence; ++col) {
                    float dot = 0;
                    for (int64_t d = 0; d < depth; ++d) {
                        const float a = rounded(rounded(q[offset(b, h, row, d, depth)]) * scales[0]);
                        const float c = rounded(rounded(k[offset(b, h, col, d, depth)]) * scales[1]);
                        dot += a * c;
                    }
                    scores[col] = rounded(rounded(dot) * scales[3]);
                    if (!mask.empty()) {
                        scores[col] = rounded(scores[col] + mask[col]);
                    }
                    maximum = std::max(maximum, scores[col]);
                }
                float sum = 0;
                for (int64_t col = 0; col < sequence; ++col) {
                    probabilities[col] = std::exp(scores[col] - maximum);
                    sum += probabilities[col];
                }
                for (auto & value : probabilities) {
                    value = rounded(value / sum);
                }
                for (int64_t d = 0; d < value_depth; ++d) {
                    float dot = 0;
                    for (int64_t col = 0; col < sequence; ++col) {
                        dot += probabilities[col] * rounded(rounded(v[offset(b, h, col, d, value_depth)]) * scales[2]);
                    }
                    output[offset(b, h, row, d, value_depth)] = rounded(dot);
                }
            }
        }
    }
    return output;
}

class OperatorAttention : public ::testing::TestWithParam<AttentionCase> {};

TEST_P(OperatorAttention, FusedPrimitivesRespectLayoutScalesMaskAndLiveBindings) {
    const auto                 test      = GetParam();
    const bool                 quantized = test.precision == Precision::StaticInt8;
    const DType                dtype     = StorageType(test.precision);
    const DType                real      = quantized ? core::dtype::kFloat32 : dtype;
    const DType                compute   = quantized ? core::dtype::kFloat16 : dtype;
    constexpr int64_t          B = 2, H = 3, S = 19, D = 5;
    const int64_t              V      = test.packed ? D : 11;
    const Dims                 qshape = test.packed ? Dims{ B, S, H * D } : Dims{ B, H, S, D };
    const Dims                 vshape = test.packed ? Dims{ B, S, H * V } : Dims{ B, H, S, V };
    const Dims                 heads{ B, H, S, D }, values{ B, H, S, V }, kt{ B, H, D, S }, score{ B, H, S, S };
    const std::array<float, 4> scales =
        test.scales ? std::array<float, 4>{ .125f, -.75f, 1.25f, -.5f } : std::array<float, 4>{ 1, 1, 1, 1 };
    GraphBuilder builder("operator_attention");
    TensorMap    initializers;
    builder.AddOutput("y", vshape, dtype);
    if (quantized) {
        AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, {}, { .0625 });
        AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { -3 });
        AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, {}, { .03125 });
        AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { 7 });
    }
    std::array<std::string, 3> names;
    size_t                     index = 0;
    for (const std::string name : { "q", "k", "v" }) {
        const auto & shape = name == "v" ? vshape : qshape;
        builder.AddInput(name, shape, dtype);
        std::string input = name;
        if (quantized) {
            input = name + "_dq";
            builder.AddTensor(input, shape, real);
            builder.AddNode(input, "DequantizeLinear", { name, "xs", "xz" }, { input });
        }
        if (test.packed) {
            const auto split = name + "_split";
            const auto head  = name + "_head";
            builder.AddTensor(split, { B, S, H, D }, real);
            builder.AddNode(split, "Reshape", { input }, { split }).AddAttribute("shape", Dims{ B, S, H, D });
            builder.AddTensor(head, name == "k" ? kt : heads, real);
            builder.AddNode(head, "Transpose", { split }, { head })
                .AddAttribute("perm", name == "k" ? Dims{ 0, 2, 3, 1 } : Dims{ 0, 2, 1, 3 });
            input = head;
        }
        if (test.scales) {
            const auto factor = name + "_factor";
            AddInitializer(builder, initializers, factor, real, {}, { name == "q" ? 8. : scales[index] });
            const auto scaled = name + "_scaled";
            builder.AddTensor(scaled, test.packed && name == "k" ? kt : name == "v" ? values : heads, real);
            builder.AddNode(scaled, name == "q" ? "Div" : "Mul", { input, factor }, { scaled });
            input = scaled;
        }
        if (name == "k" && !test.packed) {
            builder.AddTensor("k_transposed", kt, real);
            builder.AddNode("k_transposed", "Transpose", { input }, { "k_transposed" })
                .AddAttribute("perm", Dims{ 0, 1, 3, 2 });
            input = "k_transposed";
        }
        names[index++] = input;
    }
    builder.AddTensor("scores", score, real);
    builder.AddNode("qk", "MatMul", { names[0], names[1] }, { "scores" });
    std::string logits = "scores";
    if (test.scales) {
        AddInitializer(builder, initializers, "qk_factor", real, {}, { scales[3] });
        builder.AddTensor("scaled_scores", score, real);
        builder.AddNode("scale_scores", "Mul", { logits, "qk_factor" }, { "scaled_scores" });
        logits = "scaled_scores";
    }
    if (test.mask) {
        builder.AddInput("mask", { 1, 1, 1, S }, real);
        builder.AddTensor("masked", score, real);
        builder.AddNode("add_mask", "Add", { logits, "mask" }, { "masked" });
        logits = "masked";
    }
    builder.AddTensor("prob", score, real);
    builder.AddNode("softmax", "Softmax", { logits }, { "prob" }).AddAttribute("axis", -1);
    const std::string out = test.packed ? "head_out" : quantized ? "real_y" : "y";
    if (out != "y") {
        builder.AddTensor(out, values, real);
    }
    builder.AddNode("pv", "MatMul", { "prob", names[2] }, { out });
    if (test.packed) {
        builder.AddTensor("merged", { B, S, H, D }, real);
        builder.AddNode("merged", "Transpose", { out }, { "merged" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
        builder.AddNode("merge", "Reshape", { "merged" }, { "y" }).AddAttribute("shape", vshape);
    }
    if (quantized) {
        builder.AddNode("y_q", "QuantizeLinear", { out, "ys", "yz" }, { "y" });
    }
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> references;
    for (int frame = 0; frame < 2; ++frame) {
        TensorMap                          inputs;
        std::array<std::vector<double>, 3> decoded;
        index = 0;
        for (const std::string name : { "q", "k", "v" }) {
            const auto &        shape = name == "v" ? vshape : qshape;
            std::vector<double> data(core::ShapeSize(shape));
            for (size_t i = 0; i < data.size(); ++i) {
                data[i] =
                    (static_cast<int>((i * 7 + i / 11 + frame * 13 + index * 3) % 31) - 15) * (quantized ? 1 : .0625) +
                    (quantized ? -3 : 0);
            }
            inputs.emplace(name, MakeTensor(dtype, shape, data));
            decoded[index] = Values(inputs.at(name));
            if (quantized) {
                for (auto & value : decoded[index]) {
                    value = (value + 3) * .0625;
                }
            }
            ++index;
        }
        std::vector<double> mask;
        if (test.mask) {
            mask.resize(S);
            for (int64_t s = 0; s < S; ++s) {
                mask[s] = (s % 5 - 2) * .25;
            }
            inputs.emplace("mask", MakeTensor(real, { 1, 1, 1, S }, mask));
        }
        auto expected =
            AttentionReference(decoded[0], decoded[1], decoded[2], mask, compute, test.packed, B, H, S, D, V, scales);
        if (quantized) {
            for (auto & value : expected) {
                value = std::clamp(std::nearbyint(value * 32) + 7, -128., 127.);
            }
        }
        references.push_back(std::move(expected));
        frames.push_back(std::move(inputs));
    }
    auto       graph = builder.Build();
    const auto actual =
        RunGraphSequence(std::make_unique<framework::SpineGraph>(*graph), frames, initializers, 3, "attention",
                         /*dense_accuracy_level=*/0);
    // Match the existing contrib Attention absolute gate: the public RVV
    // Softmax uses an exp approximation, including near signed-V cancellation.
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        ExpectTensorNear(actual[frame].at("y"), dtype, vshape, references[frame],
                         quantized                        ? 1 :
                         compute == core::dtype::kFloat16 ? .002 :
                                                            2e-4);
    }
    if (test.precision == Precision::F32) {
        const auto default_actual = RunGraphSequence(std::move(graph), frames, initializers, 3, "attention");
        for (size_t frame = 0; frame < default_actual.size(); ++frame) {
            ExpectTensorNear(default_actual[frame].at("y"), dtype, vshape, references[frame], .002);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorAttention,
                         ::testing::Values(AttentionCase{ Precision::F32, false, false, false },
                                           AttentionCase{ Precision::F16, false, false, false },
                                           AttentionCase{ Precision::F32, true, false, true },
                                           AttentionCase{ Precision::F16, true, false, true },
                                           AttentionCase{ Precision::F32, false, true, false },
                                           AttentionCase{ Precision::F16, false, true, false },
                                           AttentionCase{ Precision::StaticInt8, false, false, false }));

TEST(OperatorAttentionFusion, SoftmaxOverQueriesPreservesTheSourceReduction) {
    GraphBuilder builder("attention_over_queries");
    const auto   dtype = core::dtype::kFloat16;
    const Dims   heads{ 1, 1, 2, 1 }, scores{ 1, 1, 2, 2 };
    for (const auto * name : { "q", "k", "v" }) {
        builder.AddInput(name, heads, dtype);
    }
    builder.AddTensor("kt", { 1, 1, 1, 2 }, dtype);
    builder.AddTensor("scores", scores, dtype);
    builder.AddTensor("prob", scores, dtype);
    builder.AddOutput("y", heads, dtype);
    builder.AddNode("transpose", "Transpose", { "k" }, { "kt" }).AddAttribute("perm", Dims{ 0, 1, 3, 2 });
    builder.AddNode("qk", "MatMul", { "q", "kt" }, { "scores" });
    auto & softmax = builder.AddNode("softmax", "Softmax", { "scores" }, { "prob" });
    softmax.SetSinceVersion(13);
    softmax.AddAttribute("axis", 2);
    builder.AddNode("pv", "MatMul", { "prob", "v" }, { "y" });

    const auto   input  = MakeTensor(dtype, heads, { 0, 1 });
    const auto   result = RunGraph(builder.Build(),
                                   {
                                     { "q", input },
                                     { "k", input },
                                     { "v", input }
    },
                                   {});
    // The first query receives 1/(1+e) of the second value. Fusing a
    // last-axis Softmax here would normalize the first row to [0.5, 0.5].
    const double first  = 1.0 / (1.0 + std::exp(1.0));
    ExpectTensorNear(result.at("y"), dtype, heads, { first, 1.0 - first }, .001);
}

TEST(OperatorAttentionSchedule, CooperatesOnlyWhenShardedKvFitsPerWorker) {
    constexpr int64_t  S = 145, D = 11, V = 19;
    constexpr uint32_t workers    = 3;
    const auto         dtype      = core::dtype::kFloat32;
    const auto         make_input = [=](int64_t width, int64_t seed) {
        std::vector<double> data(S * width);
        for (int64_t i = 0; i < S * width; ++i) {
            data[i] = ((i * 13 + i / 7 + seed) % 31 - 15) * .0625;
        }
        return MakeTensor(dtype, { 1, 1, S, width }, data);
    };
    auto q = make_input(D, 0), k = make_input(D, 5), v = make_input(V, 9), y = v;
    std::fill(y.bytes.begin(), y.bytes.end(), 0xff);
    const auto view = [](Tensor & t) {
        return core::MakeTensor(t.bytes.data(), t.dtype, t.shape.size(), t.shape.data());
    };
    auto mask                     = make_input(1, 4);
    mask.shape                    = { S };
    auto                       qv = view(q), kv = view(k), vv = view(v), yv = view(y), mv = view(mask);
    const std::array<float, 4> scales{ .5f, -.75f, 1.25f, .25f };
    const auto                 expected =
        AttentionReference(Values(q), Values(k), Values(v), Values(mask), dtype, false, 1, 1, S, D, V, scales);
    PirItems          ops;
    pir::AttributeMap attrs{
        { "q_num_heads", ops.builder.int64_attr(1) }
    };
    size_t i = 0;
    for (const char * key : { "q_scale", "k_scale", "v_scale", "qk_scale" }) {
        attrs[key] = ops.builder.float_attr(scales[i++]);
    }
    auto item = ops.Wire("pd_op.attention", { &qv, &kv, &vv, &mv }, { &yv }, {}, attrs);

    // The last query group has one row. All three workers must still synchronize.
    operator_impl::NativeKernelOptions options{ 0, 128, workers, 20 * 1024 };
    item->KernelDispatch(options);
    EXPECT_EQ(item->DispatchName(), "attention_cooperative");
    std::unique_ptr<void, decltype(&spert::Free)> scratch(spert::Alloc(item->WorkspaceBytes()), &spert::Free);
    ASSERT_NE(scratch, nullptr);
    spert::Stream stream(spert::default_backend(), workers);
    auto          future = stream.launch(spert::Grid(workers), [&](spert::Context * context) {
        item->Predict(context->program_id(0), workers, context, scratch.get());
        context->sync();
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
    ExpectTensorNear(y, dtype, v.shape, expected, 2e-4);

    // Rebinding must drop the cooperative plan when full K/V fits or even a shard cannot fit.
    for (size_t budget : { 128 * 1024, 1024 }) {
        options.shared_mem_bytes = budget;
        item->KernelReDispatch(options);
        EXPECT_EQ(item->DispatchName(), "attention");
    }
}

TEST(OperatorAttentionSchedule, CooperativeTilesCanShareOnePhysicalWorker_Full) {
    // Each shard fits alone. A tile holding TCM while waiting at the grid
    // barrier would prevent the second tile from ever reaching that barrier.
    constexpr int64_t  sequence = 1024, depth = 64;
    int64_t            shape[]{ 1, 1, sequence, depth };
    std::vector<float> q(sequence * depth), k(q), v(q.size(), 1.f), y(q);
    const auto         view = [&](auto & data) {
        return core::MakeTensor(data.data(), core::dtype::kFloat32, 4, shape);
    };
    auto                    qv = view(q), kv = view(k), vv = view(v), yv = view(y);
    PirItems                ops;
    const pir::AttributeMap attrs{
        { "q_num_heads", ops.builder.int64_attr(1) }
    };
    auto item = ops.Wire("pd_op.attention", { &qv, &kv, &vv }, { &yv }, {}, attrs);
    item->KernelDispatch({ 0, 128, 2, 384 * 1024 });
    ASSERT_EQ(item->DispatchName(), "attention_cooperative");
    std::unique_ptr<void, decltype(&spert::Free)> scratch(spert::Alloc(item->WorkspaceBytes()), &spert::Free);
    ASSERT_NE(scratch, nullptr);
    spert::Stream stream(spert::default_backend(), 1);
    auto          future = stream.launch(spert::Grid(2), [&](spert::Context * context) {
        item->Predict(context->program_id(), 2, context, scratch.get());
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
    EXPECT_TRUE(std::all_of(y.begin(), y.end(), [](float v) { return std::abs(v - 1.f) < 1e-5f; }));
}

namespace {

uint64_t MakeAttentionArch(bool has_rvv, uint8_t ime_bits, uint8_t vector_bytes) {
    SpineArchInfoDef info{};
    info.fields.core_ext_info.fields.rvv = has_rvv ? 1U : 0U;
    info.fields.core_ext_info.fields.ime = ime_bits;
    info.fields.vector_info              = vector_bytes;
    return info.value;
}

bool CanExecuteFlashArchOnThisHost() {
    if (cinn::backends::NativeSpeKernelCapabilities() == 0) {
        return true;  // Host x86_64 runs scalar 16x32x8 kernels safely.
    }
    const auto       info = spert::backend_info(spert::default_backend());
    SpineArchInfoDef arch_info{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(info.core_arch_id));
    return (arch_info.fields.core_ext_info.fields.ime & 2U) != 0 && info.vlen == 128;
}

std::vector<double> FlashAttentionRef(const std::vector<double> &                 q,
                                      const std::vector<double> &                 k,
                                      const std::vector<double> &                 v,
                                      const std::vector<std::vector<double>> &    masks,
                                      const std::vector<std::array<int64_t, 4>> & mask_shapes,
                                      const std::vector<std::array<int64_t, 4>> & mask_strides,
                                      const std::vector<int64_t> &                mask_bases,
                                      bool                                        packed_rank3,
                                      int64_t                                     batch,
                                      int64_t                                     heads,
                                      int64_t                                     sequence,
                                      int64_t                                     dq,
                                      int64_t                                     dv,
                                      const std::array<float, 4> &                scales) {
    const auto rounded = [](float value) {
        return static_cast<float>(static_cast<_Float16>(value));
    };
    const auto offset = [&](int64_t b, int64_t h, int64_t s, int64_t d, int64_t width) {
        return packed_rank3 ? ((b * sequence + s) * heads + h) * width + d :
                              ((b * heads + h) * sequence + s) * width + d;
    };
    std::vector<double> output(v.size());
    std::vector<float>  scores(static_cast<size_t>(sequence)), probs(static_cast<size_t>(sequence));
    const float qs = rounded(scales[0]), ks = rounded(scales[1]), vs = rounded(scales[2]), ss = rounded(scales[3]);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t h = 0; h < heads; ++h) {
            for (int64_t row = 0; row < sequence; ++row) {
                float maximum = -std::numeric_limits<float>::infinity();
                for (int64_t col = 0; col < sequence; ++col) {
                    float dot = 0.0f;
                    for (int64_t d = 0; d < dq; ++d) {
                        const float a = rounded(rounded(static_cast<float>(q[offset(b, h, row, d, dq)])) * qs);
                        const float c = rounded(rounded(static_cast<float>(k[offset(b, h, col, d, dq)])) * ks);
                        dot += a * c;
                    }
                    float sc = rounded(rounded(dot) * ss);
                    for (size_t m = 0; m < masks.size(); ++m) {
                        const int64_t pt[]{ b, h, row, col };
                        int64_t       idx = mask_bases[m];
                        for (int ax = 0; ax < 4; ++ax) {
                            if (mask_shapes[m][ax] != 1) {
                                idx += pt[ax] * mask_strides[m][ax];
                            }
                        }
                        sc = rounded(sc + rounded(static_cast<float>(masks[m][static_cast<size_t>(idx)])));
                    }
                    scores[static_cast<size_t>(col)] = sc;
                    maximum                          = std::isnan(sc) ? sc : std::max(maximum, sc);
                }
                float sum = 0.0f;
                for (int64_t col = 0; col < sequence; ++col) {
                    probs[static_cast<size_t>(col)] = std::exp(scores[static_cast<size_t>(col)] - maximum);
                    sum += probs[static_cast<size_t>(col)];
                }
                for (auto & p : probs) {
                    p = rounded(p / sum);
                }
                for (int64_t d = 0; d < dv; ++d) {
                    float dot = 0.0f;
                    for (int64_t col = 0; col < sequence; ++col) {
                        dot += probs[static_cast<size_t>(col)] *
                               rounded(rounded(static_cast<float>(v[offset(b, h, col, d, dv)])) * vs);
                    }
                    output[offset(b, h, row, d, dv)] = rounded(dot);
                }
            }
        }
    }
    return output;
}

}  // namespace

TEST(OperatorAttentionFlash, PlannerSelectsExpectedTilesAndRespectsRegressionGuards) {
    namespace attn = mlir::speir::speoperator::attention_detail;
    namespace ws   = mlir::speir::speoperator::workspace_detail;
    if (!CanExecuteFlashArchOnThisHost()) {
        GTEST_SKIP() << "Requires host x86_64 or K3 IME2 target";
    }
    const uint64_t k3_arch = MakeAttentionArch(true, 2, 128);
    const uint64_t k1_arch = MakeAttentionArch(true, 1, 32);

    auto plan_for = [&](DType dtype, uint64_t arch, int64_t vbits, int64_t B, int64_t H, int64_t S, int64_t Dq,
                        int64_t Dv, int64_t workers, size_t tcm_bytes, int64_t col_stride = 1, float k_scale = 1.0f) {
        int64_t  qshape[]{ B, H, S, Dq }, vshape[]{ B, H, S, Dv };
        int64_t  qstrides[]{ H * S * Dq * col_stride, S * Dq * col_stride, Dq * col_stride, col_stride };
        int64_t  vstrides[]{ H * S * Dv * col_stride, S * Dv * col_stride, Dv * col_stride, col_stride };
        DLTensor qv = core::MakeTensor(nullptr, dtype, 4, qshape, qstrides);
        DLTensor kv = core::MakeTensor(nullptr, dtype, 4, qshape, qstrides);
        DLTensor vv = core::MakeTensor(nullptr, dtype, 4, vshape, vstrides);
        DLTensor yv = core::MakeTensor(nullptr, dtype, 4, vshape, vstrides);
        DLTensor ins[]{ qv, kv, vv };
        ws::Prepared<attn::Context> prepared{};
        EXPECT_EQ(attn::BindPlan(attn::Select({ H, 1.0f, k_scale, 1.0f, 1.0f }, dtype, arch, vbits, false), ins, 3, &yv,
                                 1, true, &prepared),
                  nullptr);
        return attn::PlanFlash(prepared.context, workers, tcm_bytes);
    };

    // Target 384 KiB K3 workloads: 0.8b (H=12, D=64), 2b (H=16, D=64), 30b (H=16, D=72), single-head BH=1.
    const auto p_08b = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 12, 2304, 64, 64, 8, 384 * 1024);
    EXPECT_EQ(p_08b.br, 288);
    EXPECT_EQ(p_08b.bc, 512);
    EXPECT_EQ(p_08b.m_sub, 64);
    EXPECT_LE(p_08b.bytes, size_t(384 * 1024));

    const auto p_2b = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 16, 2304, 64, 64, 8, 384 * 1024);
    EXPECT_EQ(p_2b.br, 288);
    EXPECT_EQ(p_2b.bc, 512);
    EXPECT_EQ(p_2b.m_sub, 64);
    EXPECT_LE(p_2b.bytes, size_t(384 * 1024));

    const auto p_30b = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 16, 2304, 72, 72, 8, 384 * 1024);
    EXPECT_EQ(p_30b.br, 288);
    EXPECT_EQ(p_30b.bc, 512);
    EXPECT_EQ(p_30b.m_sub, 32);
    EXPECT_LE(p_30b.bytes, size_t(384 * 1024));

    const auto p_bh1_64 = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 1, 2304, 64, 64, 8, 384 * 1024);
    EXPECT_EQ(p_bh1_64.br, 288);
    EXPECT_EQ(p_bh1_64.bc, 512);
    EXPECT_EQ(p_bh1_64.m_sub, 64);
    EXPECT_LE(p_bh1_64.bytes, size_t(384 * 1024));

    const auto p_bh1_72 = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 1, 2304, 72, 72, 8, 384 * 1024);
    EXPECT_EQ(p_bh1_72.br, 288);
    EXPECT_EQ(p_bh1_72.bc, 512);
    EXPECT_EQ(p_bh1_72.m_sub, 32);
    EXPECT_LE(p_bh1_72.bytes, size_t(384 * 1024));

    // Target 512 KiB K3 workloads (unit scale, m_sub=128 BH=1, and non-unit k_scale requiring scale_stage).
    const auto p_512_d64 = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 12, 2304, 64, 64, 8, 512 * 1024);
    EXPECT_EQ(p_512_d64.br, 576);
    EXPECT_EQ(p_512_d64.bc, 512);
    EXPECT_EQ(p_512_d64.m_sub, 64);
    EXPECT_LE(p_512_d64.bytes, size_t(512 * 1024));

    const auto p_512_d72 = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 16, 2304, 72, 72, 8, 512 * 1024);
    EXPECT_EQ(p_512_d72.br, 288);
    EXPECT_EQ(p_512_d72.bc, 512);
    EXPECT_EQ(p_512_d72.m_sub, 64);
    EXPECT_LE(p_512_d72.bytes, size_t(512 * 1024));

    const auto p_512_bh1_64 = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 1, 2304, 64, 64, 8, 512 * 1024);
    EXPECT_EQ(p_512_bh1_64.br, 288);
    EXPECT_EQ(p_512_bh1_64.bc, 512);
    EXPECT_EQ(p_512_bh1_64.m_sub, 128);
    EXPECT_LE(p_512_bh1_64.bytes, size_t(512 * 1024));

    const auto p_512_d64_ks =
        plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 12, 2304, 64, 64, 8, 512 * 1024, 1, 0.5f);
    EXPECT_EQ(p_512_d64_ks.br, 576);
    EXPECT_EQ(p_512_d64_ks.bc, 512);
    EXPECT_EQ(p_512_d64_ks.m_sub, 32);
    EXPECT_LE(p_512_d64_ks.bytes, size_t(512 * 1024));

    const auto p_512_d72_ks =
        plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 16, 2304, 72, 72, 8, 512 * 1024, 1, 0.5f);
    EXPECT_EQ(p_512_d72_ks.br, 288);
    EXPECT_EQ(p_512_d72_ks.bc, 512);
    EXPECT_EQ(p_512_d72_ks.m_sub, 32);
    EXPECT_LE(p_512_d72_ks.bytes, size_t(512 * 1024));

    // Extreme workers == INT64_MAX must never overflow signed arithmetic in PlanFlash.
    const auto p_max_w = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 1, 2304, 64, 64,
                                  std::numeric_limits<int64_t>::max(), 384 * 1024);
    EXPECT_GT(p_max_w.br, 0);
    EXPECT_LE(p_max_w.bytes, size_t(384 * 1024));

    // Tight TCM (256 KiB): gracefully steps down br/bc/m_sub.
    const auto p_tight = plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 16, 2304, 72, 72, 8, 256 * 1024);
    EXPECT_GT(p_tight.br, 0);
    EXPECT_LE(p_tight.br, 288);
    EXPECT_GE(p_tight.m_sub, 16);
    EXPECT_LE(p_tight.bytes, size_t(256 * 1024));

    // Regression guards: MUST stay on existing Packed / Cooperative / Reference paths (br == 0).
    EXPECT_EQ(plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 12, 197, 64, 64, 8, 384 * 1024).br, 0);
    EXPECT_EQ(plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 12, 576, 64, 64, 8, 384 * 1024).br, 0);
    EXPECT_EQ(plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 12, 1024, 64, 64, 8, 384 * 1024).br, 0);
    EXPECT_EQ(plan_for(core::dtype::kFloat32, k3_arch, 1024, 1, 12, 2304, 64, 64, 8, 384 * 1024).br, 0);
    EXPECT_EQ(plan_for(core::dtype::kFloat16, k1_arch, 256, 1, 12, 2304, 64, 64, 8, 384 * 1024).br, 0);
    EXPECT_EQ(plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 12, 2304, 64, 64, 8, 4 * 1024).br, 0);
    EXPECT_EQ(plan_for(core::dtype::kFloat16, k3_arch, 1024, 1, 12, 2304, 64, 64, 8, 384 * 1024, 2).br, 0);
}

TEST(OperatorAttentionFlash, LongSequenceAccuracyTailsScalesAndLayout) {
    if (!CanExecuteFlashArchOnThisHost()) {
        GTEST_SKIP() << "Requires host x86_64 or K3 IME2 target";
    }
    const uint64_t k3_arch = MakeAttentionArch(true, 2, 128);

    struct FlashCase {
        const char *         label;
        int64_t              B, H, S, Dq, Dv;
        uint32_t             workers;
        size_t               tcm_bytes;
        bool                 packed_rank3;
        bool                 strided_qkv_pitch;
        std::array<float, 4> scales;
        int                  logit_pattern;  // 0=normal, 1=cross-block max shift + +/-V cancel, 2=uniform, 3=spiky
        bool                 require_cluster_aligned{ false };
        int64_t              require_m_sub{ 0 };
    };

    const std::vector<FlashCase> cases = {
        { "S2304_D64_BH1_t8",     1, 1,  2304, 64, 64, 8, 384 * 1024, false, false, { 1.f, 1.f, 1.f, 0.125f },   0, false, 0 },
        { "S2304_D72_BH1_t8",     1, 1,  2304, 72, 72, 8, 384 * 1024, true,  false, { 1.f, 1.f, 1.f, 0.125f },   1, false, 0 },
        { "S2303_tail_D63x73",
         1,                          1,
         2303,                                 63,
         73,                                           4,
         384 * 1024,
         false,                                                              false,
         { .5f, -.75f, 1.25f, .25f },
         1,                                                                                                         false,
         0                                                                                                                   },
        { "S2305_tail_D65x72",    1, 1,  2305, 65, 72, 8, 384 * 1024, false, false, { 1.f, 1.f, 1.f, 1.f },      3, false, 0 },
        { "MSub128_S2304_BH1_t8",
         1,                          1,
         2304,                                 64,
         64,                                           8,
         512 * 1024,
         false,                                                              false,
         { 1.f, 1.f, 1.f, 0.125f },
         1,                                                                                                         false,
         128                                                                                                                 },
        { "Rank3_3HD_pitch",      1, 4,  320,  64, 64, 4, 48 * 1024,  true,  true,  { .75f, 1.f, -.5f, -.125f }, 1, false, 0 },
        { "Cluster_H12_t8",       1, 12, 256,  64, 64, 8, 64 * 1024,  false, false, { 1.f, 1.f, 1.f, .25f },     0, true,  0 },
        { "Cluster_H16_t8_D72",   1, 16, 256,  72, 72, 8, 72 * 1024,  false, false, { 1.f, 1.f, 1.f, .125f },    2, true,  0 },
        { "SingleThread_t1",      2, 2,  291,  65, 63, 1, 48 * 1024,  false, false, { -.5f, .5f, 1.f, -.25f },   3, false, 0 },
    };

    for (const auto & tc : cases) {
        SCOPED_TRACE(tc.label);
        const auto dtype  = core::dtype::kFloat16;
        const Dims qshape = tc.packed_rank3 ? Dims{ tc.B, tc.S, tc.H * tc.Dq } : Dims{ tc.B, tc.H, tc.S, tc.Dq };
        const Dims vshape = tc.packed_rank3 ? Dims{ tc.B, tc.S, tc.H * tc.Dv } : Dims{ tc.B, tc.H, tc.S, tc.Dv };
        const auto offset = [&](int64_t b, int64_t h, int64_t s, int64_t d, int64_t width) {
            return tc.packed_rank3 ? ((b * tc.S + s) * tc.H + h) * width + d : ((b * tc.H + h) * tc.S + s) * width + d;
        };

        std::vector<double> q_data(static_cast<size_t>(tc.B * tc.H * tc.S * tc.Dq));
        std::vector<double> k_data(q_data.size());
        std::vector<double> v_data(static_cast<size_t>(tc.B * tc.H * tc.S * tc.Dv));
        for (int64_t b = 0; b < tc.B; ++b) {
            for (int64_t h = 0; h < tc.H; ++h) {
                for (int64_t s = 0; s < tc.S; ++s) {
                    for (int64_t d = 0; d < tc.Dq; ++d) {
                        const int64_t idx = offset(b, h, s, d, tc.Dq);
                        if (tc.logit_pattern == 2) {
                            q_data[idx] = 0.25;
                            k_data[idx] = 0.25;
                        } else if (tc.logit_pattern == 3) {
                            q_data[idx] = (d == 0) ? 2.0 : ((s + d) % 7 - 3) * 0.03125;
                            k_data[idx] = (d == 0) ? ((s == tc.S - 5) ? 4.0 : -0.5) : ((s * 3 + d) % 5 - 2) * 0.03125;
                        } else if (tc.logit_pattern == 1) {
                            // Cross-K-block max shift: keys in later blocks score higher for alternating queries.
                            const double qv = ((b * 5 + h * 7 + s * 11 + d * 13) % 23 - 11) * 0.0625;
                            double       kv = ((b * 3 + h * 13 + s * 7 + d * 5) % 23 - 11) * 0.0625;
                            if (d == 0 && s >= tc.S / 2) {
                                kv += 1.5;
                            }
                            q_data[idx] = qv;
                            k_data[idx] = kv;
                        } else {
                            q_data[idx] = ((b * 7 + h * 11 + s * 13 + d * 5) % 31 - 15) * 0.0625;
                            k_data[idx] = ((b * 13 + h * 5 + s * 7 + d * 11) % 31 - 15) * 0.0625;
                        }
                    }
                    for (int64_t d = 0; d < tc.Dv; ++d) {
                        const int64_t idx = offset(b, h, s, d, tc.Dv);
                        double        val = ((b * 11 + h * 3 + s * 17 + d * 7) % 29 - 14) * 0.0625;
                        if (tc.logit_pattern == 1) {
                            // Deliberate +/- V cancellation across K blocks.
                            val = (s % 2 == 0 ? 1.0 : -1.0) * (1.0 + (d % 7) * 0.125) + 0.0625 * ((s % 5) - 2);
                        }
                        v_data[idx] = val;
                    }
                }
            }
        }

        auto q_t = MakeTensor(dtype, qshape, q_data);
        auto k_t = MakeTensor(dtype, qshape, k_data);
        auto v_t = MakeTensor(dtype, vshape, v_data);
        auto y_t = v_t;
        std::fill(y_t.bytes.begin(), y_t.bytes.end(), 0xff);

        // Optional strided packed QKV layout (row pitch = 3 * H * D, matching fused QKV projection output!).
        std::vector<_Float16> qkv_packed;
        std::vector<int64_t>  q_strides, v_strides;
        DLTensor              qv{}, kv{}, vv{}, yv{};
        if (tc.strided_qkv_pitch) {
            const int64_t hd = tc.H * tc.Dq;
            qkv_packed.resize(static_cast<size_t>(tc.B * tc.S * 3 * hd));
            const auto * q_src = reinterpret_cast<const _Float16 *>(q_t.bytes.data());
            const auto * k_src = reinterpret_cast<const _Float16 *>(k_t.bytes.data());
            const auto * v_src = reinterpret_cast<const _Float16 *>(v_t.bytes.data());
            for (int64_t bs = 0; bs < tc.B * tc.S; ++bs) {
                std::memcpy(qkv_packed.data() + bs * 3 * hd + 0 * hd, q_src + bs * hd, static_cast<size_t>(hd) * 2);
                std::memcpy(qkv_packed.data() + bs * 3 * hd + 1 * hd, k_src + bs * hd, static_cast<size_t>(hd) * 2);
                std::memcpy(qkv_packed.data() + bs * 3 * hd + 2 * hd, v_src + bs * hd, static_cast<size_t>(hd) * 2);
            }
            q_strides = { tc.S * 3 * hd, 3 * hd, 1 };
            qv = core::MakeTensor(qkv_packed.data() + 0 * hd, dtype, qshape.size(), qshape.data(), q_strides.data());
            kv = core::MakeTensor(qkv_packed.data() + 1 * hd, dtype, qshape.size(), qshape.data(), q_strides.data());
            vv = core::MakeTensor(qkv_packed.data() + 2 * hd, dtype, vshape.size(), vshape.data(), q_strides.data());
            yv = core::MakeTensor(y_t.bytes.data(), dtype, vshape.size(), vshape.data());
        } else {
            qv = core::MakeTensor(q_t.bytes.data(), dtype, qshape.size(), qshape.data());
            kv = core::MakeTensor(k_t.bytes.data(), dtype, qshape.size(), qshape.data());
            vv = core::MakeTensor(v_t.bytes.data(), dtype, vshape.size(), vshape.data());
            yv = core::MakeTensor(y_t.bytes.data(), dtype, vshape.size(), vshape.data());
        }

        PirItems          ops;
        pir::AttributeMap attrs{
            { "q_num_heads", ops.builder.int64_attr(tc.H)         },
            { "q_scale",     ops.builder.float_attr(tc.scales[0]) },
            { "k_scale",     ops.builder.float_attr(tc.scales[1]) },
            { "v_scale",     ops.builder.float_attr(tc.scales[2]) },
            { "qk_scale",    ops.builder.float_attr(tc.scales[3]) },
        };
        auto                               item = ops.Wire("pd_op.attention", { &qv, &kv, &vv }, { &yv }, {}, attrs);
        operator_impl::NativeKernelOptions options{ k3_arch, 1024, tc.workers, tc.tcm_bytes };
        item->KernelDispatch(options);
        ASSERT_EQ(item->DispatchName(), "attention_flash");
        if (tc.require_cluster_aligned || tc.require_m_sub > 0) {
            namespace attn = mlir::speir::speoperator::attention_detail;
            namespace ws   = mlir::speir::speoperator::workspace_detail;
            DLTensor ins_meta[]{
                core::MakeTensor(nullptr, dtype, qshape.size(), qshape.data()),
                core::MakeTensor(nullptr, dtype, qshape.size(), qshape.data()),
                core::MakeTensor(nullptr, dtype, vshape.size(), vshape.data()),
            };
            DLTensor                    y_meta = core::MakeTensor(nullptr, dtype, vshape.size(), vshape.data());
            ws::Prepared<attn::Context> prep{};
            ASSERT_EQ(attn::BindPlan(attn::Select({ tc.H, tc.scales[0], tc.scales[1], tc.scales[2], tc.scales[3] },
                                                  dtype, k3_arch, 1024, false),
                                     ins_meta, 3, &y_meta, 1, true, &prep),
                      nullptr);
            const auto plan = attn::PlanFlash(prep.context, tc.workers, tc.tcm_bytes);
            ASSERT_GT(plan.br, 0);
            if (tc.require_cluster_aligned) {
                const int64_t q_blocks = (tc.S + plan.br - 1) / plan.br;
                ASSERT_EQ(q_blocks % 4, 0) << "Expected cluster-head-grouped schedule (q_blocks=" << q_blocks << ")";
            }
            if (tc.require_m_sub > 0) {
                ASSERT_EQ(plan.m_sub, tc.require_m_sub);
            }
        }

        std::unique_ptr<void, decltype(&spert::Free)> scratch(spert::Alloc(item->WorkspaceBytes()), &spert::Free);
        ASSERT_NE(scratch, nullptr);
        spert::Stream stream(spert::default_backend(), tc.workers);
        auto          future = stream.launch(spert::Grid(tc.workers), [&](spert::Context * context) {
            item->Predict(context->program_id(0), tc.workers, context, scratch.get());
        });
        ASSERT_TRUE(future.valid());
        ASSERT_EQ(future.sync(), spert::Status::Ok);

        // Verify numerical accuracy against exact reference (sample rows for S>=2300 to keep unit test fast, all rows otherwise).
        if (tc.S <= 576) {
            const auto expected = FlashAttentionRef(Values(q_t), Values(k_t), Values(v_t), {}, {}, {}, {},
                                                    tc.packed_rank3, tc.B, tc.H, tc.S, tc.Dq, tc.Dv, tc.scales);
            ExpectTensorNear(y_t, dtype, vshape, expected, 0.002);
        } else {
            const auto q_vals = Values(q_t), k_vals = Values(k_t), v_vals = Values(v_t), y_vals = Values(y_t);
            const auto rd = [](float v) {
                return static_cast<float>(static_cast<_Float16>(v));
            };
            const float qs = rd(tc.scales[0]), ks = rd(tc.scales[1]), vs = rd(tc.scales[2]), ss = rd(tc.scales[3]);
            // Verify first, boundary (including m_sub=128 boundaries), middle, and tail query rows across every Q-block.
            std::vector<int64_t> check_rows{ 0,   1,   15,  16,   127,  128,       255,      256,     287,
                                             288, 575, 576, 1151, 1152, tc.S - 17, tc.S - 2, tc.S - 1 };
            std::vector<float>   sc(static_cast<size_t>(tc.S)), pr(static_cast<size_t>(tc.S));
            for (int64_t row : check_rows) {
                if (row < 0 || row >= tc.S) {
                    continue;
                }
                float maximum = -std::numeric_limits<float>::infinity();
                for (int64_t col = 0; col < tc.S; ++col) {
                    float dot = 0.0f;
                    for (int64_t d = 0; d < tc.Dq; ++d) {
                        dot += rd(rd(static_cast<float>(q_vals[offset(0, 0, row, d, tc.Dq)])) * qs) *
                               rd(rd(static_cast<float>(k_vals[offset(0, 0, col, d, tc.Dq)])) * ks);
                    }
                    sc[static_cast<size_t>(col)] = rd(rd(dot) * ss);
                    maximum                      = std::max(maximum, sc[static_cast<size_t>(col)]);
                }
                float sum = 0.0f;
                for (int64_t col = 0; col < tc.S; ++col) {
                    pr[static_cast<size_t>(col)] = std::exp(sc[static_cast<size_t>(col)] - maximum);
                    sum += pr[static_cast<size_t>(col)];
                }
                for (auto & p : pr) {
                    p = rd(p / sum);
                }
                for (int64_t d = 0; d < tc.Dv; ++d) {
                    float dot = 0.0f;
                    for (int64_t col = 0; col < tc.S; ++col) {
                        dot += pr[static_cast<size_t>(col)] *
                               rd(rd(static_cast<float>(v_vals[offset(0, 0, col, d, tc.Dv)])) * vs);
                    }
                    EXPECT_NEAR(y_vals[offset(0, 0, row, d, tc.Dv)], rd(dot), 0.002) << "row=" << row << " d=" << d;
                }
            }
            for (double v : y_vals) {
                ASSERT_TRUE(std::isfinite(v));
            }
        }
    }
}

TEST(OperatorAttentionFlash, MasksSwinAllMaskedAndRebindABA) {
    if (!CanExecuteFlashArchOnThisHost()) {
        GTEST_SKIP() << "Requires host x86_64 or K3 IME2 target";
    }
    const uint64_t      k3_arch = MakeAttentionArch(true, 2, 128);
    constexpr int64_t   B = 1, H = 2, S = 293, D = 64;
    const auto          dtype = core::dtype::kFloat16;
    const Dims          shape{ B, H, S, D };
    std::vector<double> q_data(B * H * S * D), k_data(q_data.size()), v_data(q_data.size());
    for (size_t i = 0; i < q_data.size(); ++i) {
        q_data[i] = (static_cast<int>((i * 7 + i / 13) % 23) - 11) * 0.0625;
        k_data[i] = (static_cast<int>((i * 11 + i / 7) % 23) - 11) * 0.0625;
        v_data[i] = (static_cast<int>((i * 5 + i / 11) % 29) - 14) * 0.0625;
    }
    auto q_t = MakeTensor(dtype, shape, q_data);
    auto k_t = MakeTensor(dtype, shape, k_data);
    auto v_t = MakeTensor(dtype, shape, v_data);
    auto y_t = v_t;

    // 1. SwinAttention (2 masks: +2048 scalar and -2048 + delta, plus first-K-block all -inf!)
    {
        std::vector<double> m0_data{ 2048.0 };
        std::vector<double> m1_data(S * S);
        for (int64_t q = 0; q < S; ++q) {
            for (int64_t k = 0; k < S; ++k) {
                m1_data[q * S + k] = -2048.0 + static_cast<double>((q + k) % 3) * 0.5;
            }
        }
        // Row 0 has first K-block completely masked with -inf, finite later blocks!
        for (int64_t k = 0; k < 128; ++k) {
            m1_data[0 * S + k] = -std::numeric_limits<double>::infinity();
        }
        auto m0_t = MakeTensor(dtype, {}, m0_data);
        auto m1_t = MakeTensor(dtype, { S, S }, m1_data);
        std::fill(y_t.bytes.begin(), y_t.bytes.end(), 0xff);

        int64_t  m1_shape[]{ S, S };
        DLTensor qv = core::MakeTensor(q_t.bytes.data(), dtype, 4, shape.data());
        DLTensor kv = core::MakeTensor(k_t.bytes.data(), dtype, 4, shape.data());
        DLTensor vv = core::MakeTensor(v_t.bytes.data(), dtype, 4, shape.data());
        DLTensor m0 = core::MakeTensor(m0_t.bytes.data(), dtype, 0, nullptr);
        DLTensor m1 = core::MakeTensor(m1_t.bytes.data(), dtype, 2, m1_shape);
        DLTensor yv = core::MakeTensor(y_t.bytes.data(), dtype, 4, shape.data());

        PirItems          ops;
        pir::AttributeMap attrs{
            { "q_num_heads", ops.builder.int64_attr(H)      },
            { "qk_scale",    ops.builder.float_attr(0.125f) },
        };
        auto item = ops.Wire("pd_op.swin_attention", { &qv, &kv, &vv, &m0, &m1 }, { &yv }, {}, attrs);
        item->KernelDispatch({ k3_arch, 1024, 4, 48 * 1024 });
        ASSERT_EQ(item->DispatchName(), "swin_attention_flash");

        std::unique_ptr<void, decltype(&spert::Free)> scratch(spert::Alloc(item->WorkspaceBytes()), &spert::Free);
        ASSERT_NE(scratch, nullptr);
        spert::Stream stream(spert::default_backend(), 4);
        auto          future = stream.launch(spert::Grid(4), [&](spert::Context * context) {
            item->Predict(context->program_id(0), 4, context, scratch.get());
        });
        ASSERT_TRUE(future.valid());
        ASSERT_EQ(future.sync(), spert::Status::Ok);

        const auto expected = FlashAttentionRef(Values(q_t), Values(k_t), Values(v_t),
                                                {
                                                    Values(m0_t), Values(m1_t)
        },
                                                { { 1, 1, 1, 1 }, { 1, 1, S, S } }, { { 0, 0, 0, 0 }, { 0, 0, S, 1 } },
                                                { 0, 0 }, false, B, H, S, D, D, { 1.f, 1.f, 1.f, 0.125f });
        ExpectTensorNear(y_t, dtype, shape, expected, 0.002);
    }

    // 2. Single broadcast mask with an all-masked (-inf) query row -> NaN (matching Reference) + Rebind A -> B -> A.
    {
        std::vector<double> m_data(S * S, 0.0);
        for (int64_t k = 0; k < S; ++k) {
            m_data[3 * S + k] = -std::numeric_limits<double>::infinity();
        }
        auto     m_t = MakeTensor(dtype, { 1, 1, S, S }, m_data);
        DLTensor qv  = core::MakeTensor(q_t.bytes.data(), dtype, 4, shape.data());
        DLTensor kv  = core::MakeTensor(k_t.bytes.data(), dtype, 4, shape.data());
        DLTensor vv  = core::MakeTensor(v_t.bytes.data(), dtype, 4, shape.data());
        DLTensor mv  = core::MakeTensor(m_t.bytes.data(), dtype, 4, m_t.shape.data());
        DLTensor yv  = core::MakeTensor(y_t.bytes.data(), dtype, 4, shape.data());

        PirItems          ops;
        pir::AttributeMap attrs{
            { "q_num_heads", ops.builder.int64_attr(H) },
        };
        auto item = ops.Wire("pd_op.attention", { &qv, &kv, &vv, &mv }, { &yv }, {}, attrs);
        // A: tight TCM -> Flash
        operator_impl::NativeKernelOptions opts{ k3_arch, 1024, 4, 48 * 1024 };
        item->KernelDispatch(opts);
        ASSERT_EQ(item->DispatchName(), "attention_flash");

        // B: generous TCM (full head fits) -> Packed ("attention")
        opts.shared_mem_bytes = 512 * 1024;
        item->KernelReDispatch(opts);
        EXPECT_EQ(item->DispatchName(), "attention");

        // Tiny TCM (even min Flash doesn't fit) -> fallback ("attention")
        opts.shared_mem_bytes = 4 * 1024;
        item->KernelReDispatch(opts);
        EXPECT_EQ(item->DispatchName(), "attention");

        // Back to A: tight TCM -> Flash again!
        opts.shared_mem_bytes = 48 * 1024;
        item->KernelReDispatch(opts);
        ASSERT_EQ(item->DispatchName(), "attention_flash");

        std::unique_ptr<void, decltype(&spert::Free)> scratch(spert::Alloc(item->WorkspaceBytes()), &spert::Free);
        ASSERT_NE(scratch, nullptr);
        spert::Stream stream(spert::default_backend(), 4);
        auto          future = stream.launch(spert::Grid(4), [&](spert::Context * context) {
            item->Predict(context->program_id(0), 4, context, scratch.get());
        });
        ASSERT_TRUE(future.valid());
        ASSERT_EQ(future.sync(), spert::Status::Ok);

        const auto y_vals = Values(y_t);
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t d = 0; d < D; ++d) {
                EXPECT_TRUE(std::isnan(y_vals[(h * S + 3) * D + d])) << "all-masked row must produce NaN";
                EXPECT_TRUE(std::isfinite(y_vals[(h * S + 0) * D + d]));
            }
        }
    }
}

TEST(OperatorAttentionFlash, MixedTcmOwnershipDisjointAndComplete) {
    namespace attn = mlir::speir::speoperator::attention_detail;
    namespace ws   = mlir::speir::speoperator::workspace_detail;
    if (!CanExecuteFlashArchOnThisHost()) {
        GTEST_SKIP() << "Requires host x86_64 or K3 IME2 target";
    }
    const uint64_t    k3_arch = MakeAttentionArch(true, 2, 128);
    constexpr int64_t B = 1, H = 12, S = 256, D = 64, kWorkers = 8;
    constexpr size_t  kPlanTcm = 64 * 1024;
    const auto        dtype    = core::dtype::kFloat16;
    const Dims        shape{ B, H, S, D };
    const size_t      total_elems = static_cast<size_t>(B * H * S * D);

    std::vector<double> q_data(total_elems), k_data(total_elems), v_data(total_elems);
    for (size_t i = 0; i < total_elems; ++i) {
        q_data[i] = (static_cast<int>((i * 7 + i / 11) % 23) - 11) * 0.0625;
        k_data[i] = (static_cast<int>((i * 11 + i / 7) % 23) - 11) * 0.0625;
        v_data[i] = (static_cast<int>((i * 5 + i / 13) % 29) - 14) * 0.0625;
    }
    auto q_t = MakeTensor(dtype, shape, q_data);
    auto k_t = MakeTensor(dtype, shape, k_data);
    auto v_t = MakeTensor(dtype, shape, v_data);

    DLTensor meta_ins[]{
        core::MakeTensor(nullptr, dtype, 4, shape.data()),
        core::MakeTensor(nullptr, dtype, 4, shape.data()),
        core::MakeTensor(nullptr, dtype, 4, shape.data()),
    };
    DLTensor                    meta_y = core::MakeTensor(nullptr, dtype, 4, shape.data());
    ws::Prepared<attn::Context> prepared{};
    ASSERT_EQ(attn::BindPlan(attn::Select({ H, 1.f, 1.f, 1.f, 0.125f }, dtype, k3_arch, 1024, false), meta_ins, 3,
                             &meta_y, 1, true, &prepared),
              nullptr);
    const auto plan = attn::PlanFlash(prepared.context, kWorkers, kPlanTcm);
    ASSERT_GT(plan.br, 0);
    ASSERT_EQ(((S + plan.br - 1) / plan.br) % 4, 0) << "Must test cluster-head-grouped ownership";
    const size_t worker_ext_bytes = std::max(prepared.worker_bytes, plan.bytes);

    const auto expected = FlashAttentionRef(Values(q_t), Values(k_t), Values(v_t), {}, {}, {}, {}, false, B, H, S, D, D,
                                            { 1.f, 1.f, 1.f, 0.125f });

    // Scenario A: mixed TCM sizes (0 B, 4 KiB, 16 KiB, 64 KiB) with planned external workspace.
    // Scenario B: worker 0 has 0 B TCM AND 0 B external (per-owned-block Reference fallback).
    for (int scenario = 0; scenario < 2; ++scenario) {
        SCOPED_TRACE(scenario == 0 ? "MixedTcmWithExtFallback" : "MixedTcmWithZeroExtReferenceFallback");
        std::vector<uint8_t> tcm_pool(kPlanTcm + 128, 0);
        auto *               tcm_ptr = tcm_pool.data() + ws::AlignPadding(reinterpret_cast<uintptr_t>(tcm_pool.data()));
        std::vector<uint8_t> ext_pool(worker_ext_bytes + 128, 0);
        auto *               ext_ptr = ext_pool.data() + ws::AlignPadding(reinterpret_cast<uintptr_t>(ext_pool.data()));

        const std::array<size_t, kWorkers> worker_tcm_sizes = {
            0, 4 * 1024, 16 * 1024, kPlanTcm, kPlanTcm, 4 * 1024, kPlanTcm, 0,
        };
        const std::array<size_t, kWorkers> worker_ext_sizes = {
            scenario == 1 ? size_t{ 0 } : worker_ext_bytes,
            worker_ext_bytes,
            scenario == 1 ? size_t{ 0 } : worker_ext_bytes,
            worker_ext_bytes,
            worker_ext_bytes,
            worker_ext_bytes,
            worker_ext_bytes,
            worker_ext_bytes,
        };

        // Sentinel 0x7eff is a non-canonical NaN bit pattern never emitted by valid FP16 writes.
        constexpr uint16_t    kSentinel = 0x7eff;
        std::vector<int>      write_count(total_elems, 0);
        std::vector<uint16_t> combined(total_elems, kSentinel);

        DLTensor live_ins[]{
            core::MakeTensor(q_t.bytes.data(), dtype, 4, shape.data()),
            core::MakeTensor(k_t.bytes.data(), dtype, 4, shape.data()),
            core::MakeTensor(v_t.bytes.data(), dtype, 4, shape.data()),
        };

        spert::Stream stream(spert::default_backend(), 1);
        ASSERT_TRUE(stream.valid());
        for (int64_t w = 0; w < kWorkers; ++w) {
            std::vector<uint16_t>         worker_out(total_elems, kSentinel);
            DLTensor                      live_y = core::MakeTensor(worker_out.data(), dtype, 4, shape.data());
            const spert::SharedBufferView tcm_view{ worker_tcm_sizes[w] ? tcm_ptr : nullptr, worker_tcm_sizes[w] };
            const spert::SharedBufferView ext_view{ worker_ext_sizes[w] ? ext_ptr : nullptr, worker_ext_sizes[w] };
            auto                          future = stream.launch(spert::Grid(1), [&](spert::Context *) {
                attn::ForwardFlash(prepared.context, plan, live_ins, 3, &live_y, w, kWorkers, tcm_view, ext_view);
            });
            ASSERT_TRUE(future.valid());
            ASSERT_EQ(future.sync(), spert::Status::Ok);
            for (size_t i = 0; i < total_elems; ++i) {
                if (worker_out[i] != kSentinel) {
                    write_count[i] += 1;
                    combined[i] = worker_out[i];
                }
            }
        }

        for (size_t i = 0; i < total_elems; ++i) {
            ASSERT_EQ(write_count[i], 1) << "Ownership violation at elem " << i << " (count=" << write_count[i] << ")";
        }
        Tensor y_combined{ dtype, shape, std::vector<uint8_t>(total_elems * 2) };
        std::memcpy(y_combined.bytes.data(), combined.data(), total_elems * 2);
        ExpectTensorNear(y_combined, dtype, shape, expected, 0.002);
    }
}

TEST(OperatorAttentionDynamic, ResolvedGeometryUpdatesTheExistingDispatch) {
    // This graph carries the already normalized shared Attention schema. The
    // separate primitive cases above prove static frontend fusion itself.
    GraphBuilder builder("operator_attention_dynamic");
    for (const std::string name : { "q", "k", "v" }) {
        builder.AddInput(name, { -1, 3, -1, -1 }, core::dtype::kFloat32);
    }
    builder.AddOutput("y", { -1, 3, -1, -1 }, core::dtype::kFloat32);
    auto & attention = builder.AddNode("attention", "Attention", { "q", "k", "v" }, { "y" });
    attention.AddAttribute("q_num_heads", 3);
    attention.AddAttribute("kv_num_heads", 3);
    const std::array<float, 4> scales{ .5f, -.75f, 1.25f, .125f };
    size_t                     i = 0;
    for (const char * key : { "q_scale", "k_scale", "v_scale", "qk_scale" }) {
        attention.AddAttribute(key, scales[i++]);
    }
    std::vector<TensorMap> frames;
    std::vector<Tensor>    references;
    for (int frame = 0; frame < 2; ++frame) {
        const int64_t                      B = frame + 1, S = frame ? 11 : 7, D = frame ? 9 : 5, V = frame ? 6 : 3;
        TensorMap                          inputs;
        std::array<std::vector<double>, 3> decoded;
        i = 0;
        for (const std::string name : { "q", "k", "v" }) {
            const Dims          shape{ B, 3, S, name == "v" ? V : D };
            std::vector<double> data(core::ShapeSize(shape));
            for (size_t j = 0; j < data.size(); ++j) {
                data[j] = (static_cast<int>((j * 13 + j / 7 + frame * 3 + i * 5) % 23) - 11) * .0625;
            }
            inputs.emplace(name, MakeTensor(core::dtype::kFloat32, shape, data));
            decoded[i++] = Values(inputs.at(name));
        }
        references.push_back(MakeTensor(core::dtype::kFloat32, { B, 3, S, V },
                                        AttentionReference(decoded[0], decoded[1], decoded[2], {},
                                                           core::dtype::kFloat32, false, B, 3, S, D, V, scales)));
        frames.push_back(std::move(inputs));
    }
    auto       graph  = builder.Build();
    const auto actual = RunGraphSequence(std::make_unique<framework::SpineGraph>(*graph), frames, {}, 3, "attention",
                                         /*dense_accuracy_level=*/0);
    ASSERT_EQ(actual.size(), references.size());
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        ExpectTensorNear(actual[frame].at("y"), core::dtype::kFloat32, references[frame].shape,
                         Values(references[frame]), 2e-4);
    }
    const auto default_actual = RunGraphSequence(std::move(graph), frames, {}, 3, "attention");
    ASSERT_EQ(default_actual.size(), references.size());
    for (size_t frame = 0; frame < default_actual.size(); ++frame) {
        ExpectTensorNear(default_actual[frame].at("y"), core::dtype::kFloat32, references[frame].shape,
                         Values(references[frame]), .002);
    }
}

TEST(OperatorAttentionPrecision, ExternalFp32ScaleBeforeUnmaskedAttentionAvoidsFp16Overflow) {
    // Regression: Q = K = 0, V = 100000.0f, V_scaled = V * 1e-5f -> 3-input
    // FP32 Attention lowered by AttentionPrecisionPass (dense_accuracy_level=1).
    // If AbsorbInputScales or AttentionPrecisionPass moved Cast(F32->F16)
    // ahead of Mul(1e-5), Cast(100000) would overflow FP16 to +Inf instead of
    // computing 100000 * 1e-5 = 1.0 first.
    constexpr int64_t B = 1, H = 2, S = 4, D = 8;
    const size_t      n = static_cast<size_t>(B * H * S * D);

    // 1. Native 3-input FP32 Attention consuming V * 1e-5 directly.
    {
        const Dims   shape{ B, H, S, D };
        GraphBuilder builder("ext_fp32_scale_native_attn");
        TensorMap    initializers;
        builder.AddInput("q", shape, core::dtype::kFloat32);
        builder.AddInput("k", shape, core::dtype::kFloat32);
        builder.AddInput("v", shape, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "v_scale", core::dtype::kFloat32, {}, { 1e-5 });
        builder.AddTensor("v_scaled", shape, core::dtype::kFloat32);
        builder.AddNode("v_mul", "Mul", { "v", "v_scale" }, { "v_scaled" });
        builder.AddOutput("y", shape, core::dtype::kFloat32);
        builder.AddNode("attn", "Attention", { "q", "k", "v_scaled" }, { "y" })
            .AddAttribute("q_num_heads", static_cast<int>(H));

        TensorMap inputs{
            { "q", MakeTensor(core::dtype::kFloat32, shape, std::vector<double>(n, 0.0))      },
            { "k", MakeTensor(core::dtype::kFloat32, shape, std::vector<double>(n, 0.0))      },
            { "v", MakeTensor(core::dtype::kFloat32, shape, std::vector<double>(n, 100000.0)) },
        };
        const auto actual = RunGraph(builder.Build(), inputs, initializers, 2, "attention");
        const auto vals   = Values(actual.at("y"));
        ASSERT_EQ(vals.size(), n);
        for (double v : vals) {
            ASSERT_TRUE(std::isfinite(v));
            EXPECT_NEAR(v, 1.0, 5e-3);
        }
    }

    // 2. Decomposed MatMul->Softmax->MatMul where Mul(1e-5) precedes Transpose
    //    on V (matching the exact pre-transpose Mul path hit by AbsorbInputScales).
    {
        const Dims   bhsd{ B, H, S, D }, bshd{ B, S, H, D };
        GraphBuilder builder("ext_fp32_scale_pre_transpose_v");
        TensorMap    initializers;
        builder.AddInput("q", bhsd, core::dtype::kFloat32);
        builder.AddInput("k", bhsd, core::dtype::kFloat32);
        builder.AddInput("v", bshd, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "v_scale", core::dtype::kFloat32, {}, { 1e-5 });
        builder.AddTensor("v_scaled", bshd, core::dtype::kFloat32);
        builder.AddNode("v_mul", "Mul", { "v", "v_scale" }, { "v_scaled" });
        builder.AddTensor("v_head", bhsd, core::dtype::kFloat32);
        builder.AddNode("tr_v", "Transpose", { "v_scaled" }, { "v_head" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
        builder.AddTensor("kt", { B, H, D, S }, core::dtype::kFloat32);
        builder.AddNode("tr_k", "Transpose", { "k" }, { "kt" }).AddAttribute("perm", Dims{ 0, 1, 3, 2 });
        builder.AddTensor("scores", { B, H, S, S }, core::dtype::kFloat32);
        builder.AddNode("qk", "MatMul", { "q", "kt" }, { "scores" });
        builder.AddTensor("prob", { B, H, S, S }, core::dtype::kFloat32);
        builder.AddNode("sm", "Softmax", { "scores" }, { "prob" }).AddAttribute("axis", -1);
        builder.AddOutput("y", bhsd, core::dtype::kFloat32);
        builder.AddNode("pv", "MatMul", { "prob", "v_head" }, { "y" });

        TensorMap inputs{
            { "q", MakeTensor(core::dtype::kFloat32, bhsd, std::vector<double>(n, 0.0))      },
            { "k", MakeTensor(core::dtype::kFloat32, bhsd, std::vector<double>(n, 0.0))      },
            { "v", MakeTensor(core::dtype::kFloat32, bshd, std::vector<double>(n, 100000.0)) },
        };
        const auto actual = RunGraph(builder.Build(), inputs, initializers, 2, "attention");
        const auto vals   = Values(actual.at("y"));
        ASSERT_EQ(vals.size(), n);
        for (double v : vals) {
            ASSERT_TRUE(std::isfinite(v));
            EXPECT_NEAR(v, 1.0, 5e-3);
        }
    }
}

TEST(OperatorAttentionLayout, FormBPitchedQkvSplitRopeAndAttentionMatchesReference) {
    // End-to-end execution of the real Qwen3-VL / Qwen3.5 ViT attention pattern:
    //   QKV[S, 3*H*D] -> Reshape([S, 3, H, D]) -> Split(axis=1) ->
    //     Q/K: Transpose([1,0,2,3]) -> Squeeze(0) -> half-rotate RoPE -> head layout + Mul_4 / Mul_5
    //     V:   Squeeze(1) -> Transpose([1,0,2]) -> Unsqueeze(0)
    //   -> MatMul -> Softmax -> MatMul -> Transpose([0,2,1,3]) -> Reshape([S, H*D])
    // Tested across FP16, FP32 (level 0 & 1), and dynq (INT8->FP16 QKV + D=72
    // non-multiple-of-32 pitched V + FP16 RoPE + k_scale + FP16 DQL OutProj).
    struct Case {
        const char * name;
        DType        dtype;
        bool         dynq;
        int64_t      S, H, D;
        int64_t      accuracy_level;
    };

    const std::vector<Case> cases{
        { "fp16_nonuniform",   core::dtype::kFloat16, false, 7,  3, 10, 1 },
        { "fp32_level0",       core::dtype::kFloat32, false, 7,  3, 10, 0 },
        { "fp32_level1",       core::dtype::kFloat32, false, 7,  3, 10, 1 },
        { "dynq_d72_pitchedv", core::dtype::kFloat32, true,  16, 2, 72, 1 },
    };

    for (const auto & tc : cases) {
        SCOPED_TRACE(tc.name);
        const int64_t S = tc.S, H = tc.H, D = tc.D, Half = D / 2, C = H * D;
        const float   scale = 1.0f / std::sqrt(std::sqrt(static_cast<float>(D)));

        GraphBuilder b(std::string("form_b_") + tc.name);
        TensorMap    inits;

        AddInitializer(b, inits, "r_qkv", core::dtype::kInt64, { 4 }, { double(S), 3.0, double(H), double(D) });
        AddInitializer(b, inits, "r_out", core::dtype::kInt64, { 2 }, { double(S), double(C) });
        AddInitializer(b, inits, "s0", core::dtype::kInt64, { 1 }, { 0 });
        AddInitializer(b, inits, "s1", core::dtype::kInt64, { 1 }, { double(Half) });
        AddInitializer(b, inits, "s2", core::dtype::kInt64, { 1 }, { double(D) });
        AddInitializer(b, inits, "ax2", core::dtype::kInt64, { 1 }, { 2 });
        AddInitializer(b, inits, "neg1", tc.dtype, {}, { -1.0 });
        AddInitializer(b, inits, "attn_scale", tc.dtype, {}, { double(scale) });

        std::vector<double> cos_full(static_cast<size_t>(S * D));
        std::vector<double> sin_full(static_cast<size_t>(S * D));
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t p = 0; p < Half; ++p) {
                const double theta         = (s * 0.23 + p * 0.17);
                cos_full[s * D + p]        = std::cos(theta);
                cos_full[s * D + Half + p] = std::cos(theta);
                sin_full[s * D + p]        = std::sin(theta);
                sin_full[s * D + Half + p] = std::sin(theta);
            }
        }
        AddInitializer(b, inits, "cos", tc.dtype, { S, 1, D }, cos_full);
        AddInitializer(b, inits, "sin", tc.dtype, { S, 1, D }, sin_full);

        std::vector<double> qkv_ref(static_cast<size_t>(S * 3 * C));
        TensorMap           inputs;
        if (tc.dynq) {
            b.AddInput("x", { S, C }, core::dtype::kFloat32);
            std::vector<double> x_vals(static_cast<size_t>(S * C));
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = (static_cast<int>((i * 19 + i / 7) % 41) - 20) * 0.05;
            }
            inputs.emplace("x", MakeTensor(core::dtype::kFloat32, { S, C }, x_vals));

            std::vector<double> w_qkv(static_cast<size_t>(C * 3 * C));
            std::vector<double> s_qkv(static_cast<size_t>(3 * C));
            std::vector<double> z_qkv(static_cast<size_t>(3 * C), 0.0);
            std::vector<double> b_qkv(static_cast<size_t>(3 * C));
            for (size_t i = 0; i < w_qkv.size(); ++i) {
                w_qkv[i] = static_cast<double>(static_cast<int>((i * 11 + i / 17) % 25) - 12);
            }
            for (int64_t j = 0; j < 3 * C; ++j) {
                s_qkv[j] = 0.002 + static_cast<double>(j % 7) * 0.0003;
                b_qkv[j] = (static_cast<int>(j % 13) - 6) * 0.04;
            }
            AddInitializer(b, inits, "w_qkv", core::dtype::kInt8, { C, 3 * C }, w_qkv);
            AddInitializer(b, inits, "s_qkv", core::dtype::kFloat32, { 3 * C }, s_qkv);
            AddInitializer(b, inits, "z_qkv", core::dtype::kInt8, { 3 * C }, z_qkv);
            AddInitializer(b, inits, "b_qkv", core::dtype::kFloat32, { 3 * C }, b_qkv);

            b.AddTensor("qkv", { S, 3 * C }, core::dtype::kFloat32);
            auto & qkv_mm =
                b.AddNode("qkv_mm", "DynamicQuantizeMatMul", { "x", "w_qkv", "s_qkv", "z_qkv", "b_qkv" }, { "qkv" });
            qkv_mm.OpDomain() = "com.microsoft";
            qkv_mm.SetSinceVersion(1);

            // Compute exact reference QKV using dynamic quantization of x.
            const auto x_in = Values(inputs.at("x"));
            double     lo = 0.0, hi = 0.0;
            for (double v : x_in) {
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            const double        xs = (lo == hi) ? 1.0 : (hi - lo) / 255.0;
            const int           xz = static_cast<int>(std::nearbyint(std::clamp(-lo / xs, 0.0, 255.0))) - 128;
            std::vector<double> x_deq(x_in.size());
            for (size_t i = 0; i < x_in.size(); ++i) {
                const double q = std::clamp(std::nearbyint(x_in[i] / xs) + xz, -128.0, 127.0);
                x_deq[i]       = (q - xz) * xs;
            }
            for (int64_t m = 0; m < S; ++m) {
                for (int64_t n = 0; n < 3 * C; ++n) {
                    double acc = b_qkv[n];
                    for (int64_t k = 0; k < C; ++k) {
                        acc += x_deq[m * C + k] * (w_qkv[k * 3 * C + n] * s_qkv[n]);
                    }
                    qkv_ref[m * 3 * C + n] = acc;
                }
            }
        } else {
            b.AddInput("qkv", { S, 3 * C }, tc.dtype);
            for (size_t i = 0; i < qkv_ref.size(); ++i) {
                qkv_ref[i] = (static_cast<int>((i * 23 + i / 13) % 47) - 23) * 0.0625;
            }
            inputs.emplace("qkv", MakeTensor(tc.dtype, { S, 3 * C }, qkv_ref));
            qkv_ref = Values(inputs.at("qkv"));
        }

        b.AddTensor("qkv4", { S, 3, H, D }, tc.dtype);
        b.AddNode("r4", "Reshape", { "qkv", "r_qkv" }, { "qkv4" });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { S, 1, H, D }, tc.dtype);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 1);
        sp.AddAttribute("split", Dims{ 1, 1, 1 });
        for (const auto * n : { "q", "k" }) {
            b.AddTensor(std::string(n) + "0_t", { 1, S, H, D }, tc.dtype);
            b.AddNode(std::string("tr_") + n + "0", "Transpose", { std::string(n) + "0" }, { std::string(n) + "0_t" })
                .AddAttribute("perm", Dims{ 1, 0, 2, 3 });
            b.AddTensor(n, { S, H, D }, tc.dtype);
            b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0_t" }, { n })
                .AddAttribute("axes", Dims{ 0 });
        }
        b.AddTensor("v", { S, H, D }, tc.dtype);
        b.AddNode("sq_v", "Squeeze", { "v0" }, { "v" }).AddAttribute("axes", Dims{ 1 });

        auto add_rope = [&](const std::string & pfx, const std::string & src, const std::string & dst) {
            b.AddTensor(pfx + "_lo", { S, H, Half }, tc.dtype);
            b.AddTensor(pfx + "_hi", { S, H, Half }, tc.dtype);
            b.AddTensor(pfx + "_nhi", { S, H, Half }, tc.dtype);
            b.AddTensor(pfx + "_rot", { S, H, D }, tc.dtype);
            b.AddTensor(pfx + "_mc", { S, H, D }, tc.dtype);
            b.AddTensor(pfx + "_ms", { S, H, D }, tc.dtype);
            b.AddTensor(dst, { S, H, D }, tc.dtype);
            b.AddNode(pfx + "_sl0", "Slice", { src, "s0", "s1", "ax2" }, { pfx + "_lo" });
            b.AddNode(pfx + "_sl1", "Slice", { src, "s1", "s2", "ax2" }, { pfx + "_hi" });
            b.AddNode(pfx + "_neg", "Mul", { pfx + "_hi", "neg1" }, { pfx + "_nhi" });
            b.AddNode(pfx + "_cat", "Concat", { pfx + "_nhi", pfx + "_lo" }, { pfx + "_rot" }).AddAttribute("axis", 2);
            b.AddNode(pfx + "_mc", "Mul", { src, "cos" }, { pfx + "_mc" });
            b.AddNode(pfx + "_ms", "Mul", { pfx + "_rot", "sin" }, { pfx + "_ms" });
            b.AddNode(pfx + "_add", "Add", { pfx + "_mc", pfx + "_ms" }, { dst });
        };
        add_rope("q", "q", "qr");
        add_rope("k", "k", "kr");

        b.AddTensor("qt", { H, S, D }, tc.dtype);
        b.AddNode("tr_q", "Transpose", { "qr" }, { "qt" }).AddAttribute("perm", Dims{ 1, 0, 2 });
        b.AddTensor("qu", { 1, H, S, D }, tc.dtype);
        b.AddNode("unsq_q", "Unsqueeze", { "qt" }, { "qu" }).AddAttribute("axes", Dims{ 0 });
        b.AddTensor("q_sc", { 1, H, S, D }, tc.dtype);
        b.AddNode("mul_4", "Mul", { "qu", "attn_scale" }, { "q_sc" });

        b.AddTensor("ku", { 1, S, H, D }, tc.dtype);
        b.AddNode("unsq_k", "Unsqueeze", { "kr" }, { "ku" }).AddAttribute("axes", Dims{ 0 });
        b.AddTensor("k_sc", { 1, S, H, D }, tc.dtype);
        b.AddNode("mul_5", "Mul", { "ku", "attn_scale" }, { "k_sc" });
        b.AddTensor("kt", { 1, H, D, S }, tc.dtype);
        b.AddNode("tr_k", "Transpose", { "k_sc" }, { "kt" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });

        b.AddTensor("vt", { H, S, D }, tc.dtype);
        b.AddNode("tr_v", "Transpose", { "v" }, { "vt" }).AddAttribute("perm", Dims{ 1, 0, 2 });
        b.AddTensor("vu", { 1, H, S, D }, tc.dtype);
        b.AddNode("unsq_v", "Unsqueeze", { "vt" }, { "vu" }).AddAttribute("axes", Dims{ 0 });

        b.AddTensor("scores", { 1, H, S, S }, tc.dtype);
        b.AddNode("qk_mm", "MatMul", { "q_sc", "kt" }, { "scores" });
        b.AddTensor("probs", { 1, H, S, S }, tc.dtype);
        b.AddNode("sm", "Softmax", { "scores" }, { "probs" }).AddAttribute("axis", -1);
        b.AddTensor("ctx", { 1, H, S, D }, tc.dtype);
        b.AddNode("pv_mm", "MatMul", { "probs", "vu" }, { "ctx" });
        b.AddTensor("ctx_t", { 1, S, H, D }, tc.dtype);
        b.AddNode("tr_out", "Transpose", { "ctx" }, { "ctx_t" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });

        std::vector<double> w_out, s_out, b_out;
        if (tc.dynq) {
            b.AddTensor("ctx_2d", { S, C }, tc.dtype);
            b.AddNode("out_r", "Reshape", { "ctx_t", "r_out" }, { "ctx_2d" });
            w_out.resize(static_cast<size_t>(C * C));
            s_out.resize(static_cast<size_t>(C));
            b_out.resize(static_cast<size_t>(C));
            for (size_t i = 0; i < w_out.size(); ++i) {
                w_out[i] = static_cast<double>(static_cast<int>((i * 7 + i / 11) % 21) - 10);
            }
            for (int64_t j = 0; j < C; ++j) {
                s_out[j] = 0.002 + static_cast<double>(j % 5) * 0.0004;
                b_out[j] = (static_cast<int>(j % 11) - 5) * 0.03;
            }
            AddInitializer(b, inits, "w_out", core::dtype::kInt8, { C, C }, w_out);
            AddInitializer(b, inits, "s_out", core::dtype::kFloat32, { C }, s_out);
            AddInitializer(b, inits, "z_out", core::dtype::kInt8, { C }, std::vector<double>(C, 0.0));
            AddInitializer(b, inits, "b_out", core::dtype::kFloat32, { C }, b_out);
            b.AddOutput("y", { S, C }, core::dtype::kFloat32);
            auto & out_mm =
                b.AddNode("out_mm", "DynamicQuantizeMatMul", { "ctx_2d", "w_out", "s_out", "z_out", "b_out" }, { "y" });
            out_mm.OpDomain() = "com.microsoft";
            out_mm.SetSinceVersion(1);
        } else {
            b.AddOutput("y", { S, C }, tc.dtype);
            b.AddNode("out_r", "Reshape", { "ctx_t", "r_out" }, { "y" });
        }

        // Independent FP64 reference over QKV -> Split -> RoPE -> Attention [-> OutProj].
        std::vector<double> q_r(static_cast<size_t>(S * C)), k_r(static_cast<size_t>(S * C)),
            v_r(static_cast<size_t>(S * C));
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t p = 0; p < Half; ++p) {
                    const double  c   = cos_full[s * D + p];
                    const double  sn  = sin_full[s * D + p];
                    const int64_t qo  = s * 3 * C + 0 * C + h * D;
                    const int64_t ko  = s * 3 * C + 1 * C + h * D;
                    const int64_t vo  = s * 3 * C + 2 * C + h * D;
                    const int64_t o   = (s * H + h) * D;
                    q_r[o + p]        = qkv_ref[qo + p] * c - qkv_ref[qo + Half + p] * sn;
                    q_r[o + Half + p] = qkv_ref[qo + Half + p] * c + qkv_ref[qo + p] * sn;
                    k_r[o + p]        = qkv_ref[ko + p] * c - qkv_ref[ko + Half + p] * sn;
                    k_r[o + Half + p] = qkv_ref[ko + Half + p] * c + qkv_ref[ko + p] * sn;
                    v_r[o + p]        = qkv_ref[vo + p];
                    v_r[o + Half + p] = qkv_ref[vo + Half + p];
                }
            }
        }
        auto expected = AttentionReference(q_r, k_r, v_r, {}, core::dtype::kFloat32, /*packed=*/true, 1, H, S, D, D,
                                           { scale, scale, 1.0f, 1.0f });
        if (tc.dynq) {
            double lo = 0.0, hi = 0.0;
            for (double v : expected) {
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            const double        os = (lo == hi) ? 1.0 : (hi - lo) / 255.0;
            const int           oz = static_cast<int>(std::nearbyint(std::clamp(-lo / os, 0.0, 255.0))) - 128;
            std::vector<double> act_deq(expected.size());
            for (size_t i = 0; i < expected.size(); ++i) {
                const double q = std::clamp(std::nearbyint(expected[i] / os) + oz, -128.0, 127.0);
                act_deq[i]     = (q - oz) * os;
            }
            std::vector<double> proj(static_cast<size_t>(S * C));
            for (int64_t m = 0; m < S; ++m) {
                for (int64_t n = 0; n < C; ++n) {
                    double acc = b_out[n];
                    for (int64_t k = 0; k < C; ++k) {
                        acc += act_deq[m * C + k] * (w_out[k * C + n] * s_out[n]);
                    }
                    proj[m * C + n] = acc;
                }
            }
            expected = std::move(proj);
        }

        const auto   actual = RunGraph(b.Build(), inputs, inits, 3, "attention", tc.accuracy_level);
        const double tol = tc.dynq ? 0.05 : (tc.dtype == core::dtype::kFloat16 || tc.accuracy_level == 1 ? 5e-3 : 5e-4);
        ExpectTensorNear(actual.at("y"), tc.dtype, { S, C }, expected, tol);
    }
}

// =============================================================================
// RotaryEmbedding
// =============================================================================

class OperatorRotary : public ::testing::TestWithParam<std::tuple<DType, bool, bool>> {};

TEST_P(OperatorRotary, RotatesEveryBatchCacheAndPreservesUnrotatedSuffix) {
    const auto [dtype, interleaved, rank_four] = GetParam();
    const Dims   shape                         = rank_four ? Dims{ 2, 2, 3, 6 } : Dims{ 2, 3, 12 };
    GraphBuilder builder("rotary_embedding");
    builder.AddInput("x", shape, dtype);
    builder.AddInput("cos", { 2, 3, 2 }, dtype);
    builder.AddInput("sin", { 2, 3, 2 }, dtype);
    builder.AddOutput("y", shape, dtype);
    auto & node = builder.AddNode("rotary", "RotaryEmbedding", { "x", "cos", "sin" }, { "y" });
    node.SetSinceVersion(23);
    node.AddAttribute("num_heads", 2);
    node.AddAttribute("rotary_embedding_dim", 4);
    node.AddAttribute("interleaved", int(interleaved));
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> references;
    const auto                       round = [&](double value) {
        return Values(MakeTensor(dtype, {}, { value })).front();
    };
    for (int frame = 0; frame < 2; ++frame) {
        std::vector<double> input(72), cosine(12), sine(12);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = round((int(i % 17) - 8 + frame) * 0.173 + (i % 3) * 0.007);
        }
        for (size_t i = 0; i < cosine.size(); ++i) {
            cosine[i] = round(0.3125 + (i % 5) * 0.119);
            sine[i]   = round((int(i % 7) - 3 + frame) * 0.137 + 0.021);
        }
        auto expected                = input;
        bool staged_rounding_matters = false;
        for (int b = 0; b < 2; ++b) {
            for (int h = 0; h < 2; ++h) {
                for (int s = 0; s < 3; ++s) {
                    const int base = rank_four ? ((b * 2 + h) * 3 + s) * 6 : ((b * 3 + s) * 2 + h) * 6;
                    for (int r = 0; r < 2; ++r) {
                        const int first  = base + (interleaved ? r * 2 : r);
                        const int second = first + (interleaved ? 1 : 2);
                        const int cache  = (b * 3 + s) * 2 + r;
                        // Existing project Rotary rounds each product to the
                        // tensor dtype before its final add/subtract.
                        expected[first] =
                            round(round(input[first] * cosine[cache]) - round(input[second] * sine[cache]));
                        expected[second] =
                            round(round(input[first] * sine[cache]) + round(input[second] * cosine[cache]));
                        staged_rounding_matters |=
                            expected[first] != round(input[first] * cosine[cache] - input[second] * sine[cache]);
                    }
                }
            }
        }
        if (dtype == core::dtype::kFloat16) {
            EXPECT_TRUE(staged_rounding_matters);
        }
        frames.push_back({
            { "x",   MakeTensor(dtype, shape,       input)  },
            { "cos", MakeTensor(dtype, { 2, 3, 2 }, cosine) },
            { "sin", MakeTensor(dtype, { 2, 3, 2 }, sine)   }
        });
        references.push_back(expected);
    }
    const auto actual = RunGraphSequence(builder.Build(), frames, {}, 3);
    for (size_t frame = 0; frame < actual.size(); ++frame) {
        ExpectTensorNear(actual[frame].at("y"), dtype, shape, references[frame], 0);
    }
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorRotary,
                         ::testing::Combine(::testing::Values(core::dtype::kFloat32, core::dtype::kFloat16),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

TEST(OperatorRotary, NonInterleavedLargeVisionAndSmallNonUniformBitExact) {
    struct ShapeCase {
        int64_t S, H, D, R;
    };

    const std::vector<ShapeCase> cases{
        { 5,    3,  10, 10 },
        { 5,    3,  10, 6  },
        { 2304, 16, 72, 72 },
    };
    for (const auto & sc : cases) {
        for (DType dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
            const Dims   x_shape{ 1, sc.S, sc.H * sc.D };
            const Dims   c_shape{ 1, sc.S, sc.R / 2 };
            GraphBuilder builder("rotary_non_interleaved");
            builder.AddInput("x", x_shape, dtype);
            builder.AddInput("cos", c_shape, dtype);
            builder.AddInput("sin", c_shape, dtype);
            builder.AddOutput("y", x_shape, dtype);
            auto & node = builder.AddNode("rotary", "RotaryEmbedding", { "x", "cos", "sin" }, { "y" });
            node.SetSinceVersion(23);
            node.AddAttribute("num_heads", static_cast<int>(sc.H));
            node.AddAttribute("rotary_embedding_dim", static_cast<int>(sc.R));
            node.AddAttribute("interleaved", 0);

            const auto round = [&](double v) {
                return Values(MakeTensor(dtype, {}, { v })).front();
            };
            std::vector<double> x(static_cast<size_t>(sc.S * sc.H * sc.D));
            std::vector<double> cos(static_cast<size_t>(sc.S * (sc.R / 2)));
            std::vector<double> sin(cos.size());
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = round((int(i % 29) - 14) * 0.137 + (i % 5) * 0.009);
            }
            for (size_t i = 0; i < cos.size(); ++i) {
                cos[i] = round(std::cos(double(i) * 0.017));
                sin[i] = round(std::sin(double(i) * 0.017));
            }
            auto          expected = x;
            const int64_t half     = sc.R / 2;
            for (int64_t s = 0; s < sc.S; ++s) {
                for (int64_t h = 0; h < sc.H; ++h) {
                    const int64_t base = (s * sc.H + h) * sc.D;
                    for (int64_t p = 0; p < half; ++p) {
                        const double a = x[base + p], z = x[base + half + p];
                        const double c = cos[s * half + p], t = sin[s * half + p];
                        expected[base + p]        = round(round(a * c) - round(z * t));
                        expected[base + half + p] = round(round(z * c) + round(a * t));
                    }
                }
            }
            const auto actual = RunGraph(builder.Build(),
                                         {
                                             { "x",   MakeTensor(dtype, x_shape, x)   },
                                             { "cos", MakeTensor(dtype, c_shape, cos) },
                                             { "sin", MakeTensor(dtype, c_shape, sin) }
            },
                                         {}, 4, "rotary_embedding");
            ExpectTensorNear(actual.at("y"), dtype, x_shape, expected, 0.0);
        }
    }
}

TEST(OperatorRotaryEndToEnd, FusedQkvSplitRopeAndRank3AttentionMatchesReference) {
    constexpr int64_t S = 5, H = 3, D = 10, Half = 5;
    for (DType dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        SCOPED_TRACE(dtype == core::dtype::kFloat16 ? "f16" : "f32");
        GraphBuilder builder("vit_qkv_rope_attn_e2e");
        TensorMap    initializers;
        builder.AddInput("qkv", { S, 3 * H * D }, dtype);
        const auto round = [&](double v) {
            return Values(MakeTensor(dtype, {}, { v })).front();
        };

        std::vector<double> cos_full(S * D), sin_full(S * D);
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t p = 0; p < Half; ++p) {
                const double c             = round(std::cos(double(s * Half + p) * 0.19 + 0.1));
                const double t             = round(std::sin(double(s * Half + p) * 0.19 + 0.1));
                cos_full[s * D + p]        = c;
                cos_full[s * D + Half + p] = c;
                sin_full[s * D + p]        = t;
                sin_full[s * D + Half + p] = t;
            }
        }
        AddInitializer(builder, initializers, "cos", dtype, { S, 1, D }, cos_full);
        AddInitializer(builder, initializers, "sin", dtype, { S, 1, D }, sin_full);
        AddInitializer(builder, initializers, "r_qkv", core::dtype::kInt64, { 4 },
                       { double(S), 3.0, double(H), double(D) });
        AddInitializer(builder, initializers, "r_out", core::dtype::kInt64, { 2 }, { double(S), double(H * D) });

        builder.AddTensor("qkv4", { S, 3, H, D }, dtype);
        builder.AddTensor("qkv_t", { 3, S, H, D }, dtype);
        builder.AddNode("r1", "Reshape", { "qkv", "r_qkv" }, { "qkv4" });
        builder.AddNode("t1", "Transpose", { "qkv4" }, { "qkv_t" }).AddAttribute("perm", Dims{ 1, 0, 2, 3 });
        for (const auto * n : { "q0", "k0", "v0" }) {
            builder.AddTensor(n, { 1, S, H, D }, dtype);
        }
        auto & sp = builder.AddNode("sp", "Split", { "qkv_t" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", Dims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            builder.AddTensor(n, { S, H, D }, dtype);
            builder.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n })
                .AddAttribute("axes", Dims{ 0 });
        }

        const auto add_rope = [&](const std::string & pfx, const std::string & in, const std::string & out) {
            builder.AddTensor(pfx + "_lo", { S, H, Half }, dtype);
            builder.AddTensor(pfx + "_hi", { S, H, Half }, dtype);
            auto & rsp = builder.AddNode(pfx + "_sp", "Split", { in }, { pfx + "_lo", pfx + "_hi" });
            rsp.AddAttribute("axis", 2);
            rsp.AddAttribute("split", Dims{ Half, Half });
            builder.AddTensor(pfx + "_nhi", { S, H, Half }, dtype);
            builder.AddNode(pfx + "_neg", "Neg", { pfx + "_hi" }, { pfx + "_nhi" });
            builder.AddTensor(pfx + "_rot", { S, H, D }, dtype);
            builder.AddNode(pfx + "_cat", "Concat", { pfx + "_nhi", pfx + "_lo" }, { pfx + "_rot" })
                .AddAttribute("axis", 2);
            builder.AddTensor(pfx + "_mc", { S, H, D }, dtype);
            builder.AddTensor(pfx + "_ms", { S, H, D }, dtype);
            builder.AddNode(pfx + "_mulc", "Mul", { in, "cos" }, { pfx + "_mc" });
            builder.AddNode(pfx + "_muls", "Mul", { pfx + "_rot", "sin" }, { pfx + "_ms" });
            builder.AddTensor(out, { S, H, D }, dtype);
            builder.AddNode(pfx + "_add", "Add", { pfx + "_mc", pfx + "_ms" }, { out });
        };
        add_rope("q", "q", "qr");
        add_rope("k", "k", "kr");

        for (const auto & [src, dst] : std::vector<std::pair<std::string, std::string>>{
                 { "qr", "q4" },
                 { "kr", "k4" },
                 { "v",  "v4" }
        }) {
            builder.AddTensor(dst + "_t", { H, S, D }, dtype);
            builder.AddNode(dst + "_t", "Transpose", { src }, { dst + "_t" }).AddAttribute("perm", Dims{ 1, 0, 2 });
            builder.AddTensor(dst, { 1, H, S, D }, dtype);
            builder.AddNode(dst, "Unsqueeze", { dst + "_t" }, { dst }).AddAttribute("axes", Dims{ 0 });
        }
        builder.AddTensor("ctx", { 1, H, S, D }, dtype);
        auto & attn = builder.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" });
        attn.AddAttribute("q_num_heads", static_cast<int>(H));
        attn.AddAttribute("qk_scale", 0.3125f);
        builder.AddTensor("ctx_t", { 1, S, H, D }, dtype);
        builder.AddNode("ctx_t", "Transpose", { "ctx" }, { "ctx_t" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
        builder.AddOutput("y", { S, H * D }, dtype);
        builder.AddNode("out_r", "Reshape", { "ctx_t", "r_out" }, { "y" });

        // Non-uniform numbered QKV input so any channel/head/token transposition error fails immediately.
        std::vector<double> qkv(S * 3 * H * D);
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t c = 0; c < 3 * H * D; ++c) {
                qkv[s * 3 * H * D + c] = round(((s * 73 + c * 17) % 43 - 21) * 0.0625 + (c % 7) * 0.015);
            }
        }
        std::vector<double> qr(S * H * D), kr(S * H * D), vr(S * H * D);
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t d = 0; d < D; ++d) {
                    const int64_t idx = (s * H + h) * D + d;
                    vr[idx]           = qkv[s * 3 * H * D + 2 * H * D + h * D + d];
                }
                for (int64_t p = 0; p < Half; ++p) {
                    const double c = cos_full[s * D + p], t = sin_full[s * D + p];
                    const auto   rot_pair = [&](int64_t branch, std::vector<double> & dst) {
                        const int64_t base = s * 3 * H * D + branch * H * D + h * D;
                        const double  a = qkv[base + p], z = qkv[base + Half + p];
                        dst[(s * H + h) * D + p]        = round(round(a * c) - round(z * t));
                        dst[(s * H + h) * D + Half + p] = round(round(z * c) + round(a * t));
                    };
                    rot_pair(0, qr);
                    rot_pair(1, kr);
                }
            }
        }
        const auto expected =
            AttentionReference(qr, kr, vr, {}, dtype, /*packed=*/true, 1, H, S, D, D, { 1.f, 1.f, 1.f, 0.3125f });

        const auto actual = RunGraph(builder.Build(),
                                     {
                                         { "qkv", MakeTensor(dtype, { S, 3 * H * D }, qkv) }
        },
                                     initializers, 3, "rotary_embedding");
        ExpectTensorNear(actual.at("y"), dtype, { S, H * D }, expected, dtype == core::dtype::kFloat16 ? 5e-3 : 5e-3,
                         dtype == core::dtype::kFloat16 ? 5e-3 : 5e-3);
    }
}

TEST(OperatorRotaryEndToEnd, DynqVitBlockWithFp16BoundaryExpansionMatchesFp32Reference) {
    constexpr int64_t S = 5, H = 3, D = 10, Half = 5, C = H * D;
    const auto        build = [&](TensorMap & initializers) {
        GraphBuilder b("dynq_vit_e2e");
        b.AddInput("x", { S, C }, core::dtype::kFloat32);
        std::vector<double> w_qkv(C * 3 * C), b_qkv(3 * C), w_out(C * C), cos_v(S * Half), sin_v(S * Half);
        for (size_t i = 0; i < w_qkv.size(); ++i) {
            w_qkv[i] = double(int((i * 19 + 5) % 41) - 20);
        }
        for (size_t i = 0; i < b_qkv.size(); ++i) {
            b_qkv[i] = (int(i % 11) - 5) * 0.02;
        }
        for (size_t i = 0; i < w_out.size(); ++i) {
            w_out[i] = double(int((i * 13 + 3) % 37) - 18);
        }
        for (size_t i = 0; i < cos_v.size(); ++i) {
            cos_v[i] = std::cos(double(i) * 0.13);
            sin_v[i] = std::sin(double(i) * 0.13);
        }
        AddInitializer(b, initializers, "w_qkv", core::dtype::kInt8, { C, 3 * C }, w_qkv);
        AddInitializer(b, initializers, "s_qkv", core::dtype::kFloat32, {}, { 0.01 });
        AddInitializer(b, initializers, "z_qkv", core::dtype::kInt8, {}, { 0 });
        AddInitializer(b, initializers, "b_qkv", core::dtype::kFloat32, { 3 * C }, b_qkv);
        AddInitializer(b, initializers, "w_out", core::dtype::kInt8, { C, C }, w_out);
        AddInitializer(b, initializers, "s_out", core::dtype::kFloat32, {}, { 0.01 });
        AddInitializer(b, initializers, "z_out", core::dtype::kInt8, {}, { 0 });
        AddInitializer(b, initializers, "cos", core::dtype::kFloat32, { 1, S, Half }, cos_v);
        AddInitializer(b, initializers, "sin", core::dtype::kFloat32, { 1, S, Half }, sin_v);
        AddInitializer(b, initializers, "s3", core::dtype::kInt64, { 3 }, { 1.0, double(S), double(C) });
        AddInitializer(b, initializers, "s2", core::dtype::kInt64, { 2 }, { double(S), double(C) });

        b.AddTensor("qkv", { S, 3 * C }, core::dtype::kFloat32);
        auto & qkv_mm =
            b.AddNode("qkv_mm", "DynamicQuantizeMatMul", { "x", "w_qkv", "s_qkv", "z_qkv", "b_qkv" }, { "qkv" });
        qkv_mm.OpDomain() = "com.microsoft";
        qkv_mm.SetSinceVersion(1);
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(n, { S, C }, core::dtype::kFloat32);
            b.AddTensor(std::string(n) + "3", { 1, S, C }, core::dtype::kFloat32);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv" }, { "q", "k", "v" });
        sp.AddAttribute("axis", 1);
        sp.AddAttribute("split", Dims{ C, C, C });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddNode(std::string("r_") + n, "Reshape", { n, "s3" }, { std::string(n) + "3" });
        }
        b.AddTensor("qr", { 1, S, C }, core::dtype::kFloat32);
        b.AddTensor("kr", { 1, S, C }, core::dtype::kFloat32);
        auto & rq = b.AddNode("rq", "RotaryEmbedding", { "q3", "cos", "sin" }, { "qr" });
        rq.SetSinceVersion(23);
        rq.AddAttribute("num_heads", static_cast<int>(H));
        auto & rk = b.AddNode("rk", "RotaryEmbedding", { "k3", "cos", "sin" }, { "kr" });
        rk.SetSinceVersion(23);
        rk.AddAttribute("num_heads", static_cast<int>(H));
        b.AddTensor("ctx", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "qr", "kr", "v3" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddTensor("ctx2d", { S, C }, core::dtype::kFloat32);
        b.AddNode("r_ctx", "Reshape", { "ctx", "s2" }, { "ctx2d" });
        b.AddOutput("y", { S, C }, core::dtype::kFloat32);
        auto & out_mm = b.AddNode("out_mm", "DynamicQuantizeMatMul", { "ctx2d", "w_out", "s_out", "z_out" }, { "y" });
        out_mm.OpDomain() = "com.microsoft";
        out_mm.SetSinceVersion(1);
        return b.Build();
    };

    TensorMap           inits_f16, inits_f32;
    auto                g_f16 = build(inits_f16);
    auto                g_f32 = build(inits_f32);
    std::vector<double> x_vals(S * C);
    for (size_t i = 0; i < x_vals.size(); ++i) {
        x_vals[i] = (int((i * 23 + 7) % 31) - 15) * 0.08;
    }
    const TensorMap inputs{
        { "x", MakeTensor(core::dtype::kFloat32, { S, C }, x_vals) }
    };
    const auto fp16_out = RunGraph(std::move(g_f16), inputs, inits_f16, 3, "rotary_embedding",
                                   /*dense_accuracy_level=*/1);
    const auto fp32_out = RunGraph(std::move(g_f32), inputs, inits_f32, 3, "rotary_embedding",
                                   /*dense_accuracy_level=*/0);
    ExpectTensorNear(fp16_out.at("y"), core::dtype::kFloat32, { S, C }, Values(fp32_out.at("y")), 2e-2, 2e-2);
}

// =============================================================================
// Squeeze-and-Excitation (SEModule)
// =============================================================================

struct SECase {
    DType       dtype;
    int64_t     batch, channels, hidden;
    std::string activation0, activation1;
    bool        rebind_batch{ false };
};

class OperatorSEModule : public ::testing::TestWithParam<SECase> {};

TEST_P(OperatorSEModule, FusedAttentionMatchesSourceGraphArithmetic) {
    const auto    test    = GetParam();
    const int64_t spatial = 7 * 13;
    const Dims    shape{ test.batch, 7, 13, test.channels };
    GraphBuilder  builder("se_module");
    TensorMap     initializers;
    const int64_t batch = test.rebind_batch ? -1 : test.batch;
    builder.AddInput("x", { batch, 7, 13, test.channels }, test.dtype);
    builder.AddOutput("y", { batch, 7, 13, test.channels }, test.dtype);
    const auto pattern = [](int64_t count, int seed, double scale) {
        std::vector<double> values(count);
        for (int64_t i = 0; i < count; ++i) {
            values[i] = (static_cast<int>((i * seed + 3) % 23) - 11) * scale;
        }
        return values;
    };
    const auto x = MakeTensor(test.dtype, shape, pattern(core::ShapeSize(shape), 7, .125));
    AddInitializer(builder, initializers, "w0", test.dtype, { test.hidden, test.channels, 1, 1 },
                   pattern(test.hidden * test.channels, 5, .03125));
    AddInitializer(builder, initializers, "w1", test.dtype, { test.channels, test.hidden, 1, 1 },
                   pattern(test.channels * test.hidden, 11, .0625));
    AddInitializer(builder, initializers, "b0", test.dtype, { test.hidden }, pattern(test.hidden, 13, .0625));
    AddInitializer(builder, initializers, "b1", test.dtype, { test.channels }, pattern(test.channels, 17, .03125));
    builder.AddTensor("pooled", { batch, 1, 1, test.channels }, test.dtype);
    builder.AddNode("gap", "GlobalAveragePool", { "x" }, { "pooled" }).OpDomain() = framework::kMSInternalNHWCDomain;
    const auto fc = [&](const std::string & in, const std::string & out, int stage, int64_t channels) {
        builder.AddTensor(out, { batch, 1, 1, channels }, test.dtype);
        auto & conv =
            builder.AddNode(out, "Conv", { in, "w" + std::to_string(stage), "b" + std::to_string(stage) }, { out });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", std::vector<int>{ 1, 1 });
        conv.AddAttribute("strides", std::vector<int>{ 1, 1 });
        conv.AddAttribute("pads", std::vector<int>{ 0, 0, 0, 0 });
        conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
        conv.AddAttribute("group", 1);
    };
    const auto activation = [&](const std::string & in, const std::string & out, const std::string & kind,
                                int64_t channels) {
        const Dims dims{ batch, 1, 1, channels };
        builder.AddTensor(out, dims, test.dtype);
        if (kind == "swish") {
            builder.AddTensor(out + "_sigmoid", dims, test.dtype);
            builder.AddNode(out + "_sigmoid", "Sigmoid", { in }, { out + "_sigmoid" });
            builder.AddNode(out, "Mul", { in, out + "_sigmoid" }, { out });
        } else {
            builder.AddNode(out, kind == "relu" ? "Relu" : "Sigmoid", { in }, { out });
        }
    };
    fc("pooled", "fc0", 0, test.hidden);
    activation("fc0", "hidden", test.activation0, test.hidden);
    fc("hidden", "fc1", 1, test.channels);
    activation("fc1", "gate", test.activation1, test.channels);
    builder.AddNode("scale_feature", "Mul", { "x", "gate" }, { "y" });

    const auto values = Values(x), w0 = Values(initializers.at("w0")), w1 = Values(initializers.at("w1"));
    const auto b0 = Values(initializers.at("b0")), b1 = Values(initializers.at("b1"));
    const auto round = [&](double value) {
        return Values(MakeTensor(test.dtype, {}, { value }))[0];
    };
    const auto activate = [&](double value, const std::string & kind) {
        return round(kind == "relu"    ? std::max(0., value) :
                     kind == "sigmoid" ? 1 / (1 + std::exp(-value)) :
                                         value / (1 + std::exp(-value)));
    };
    std::vector<double> expected(values.size());
    for (int64_t b = 0; b < test.batch; ++b) {
        std::vector<double> pooled(test.channels), hidden(test.hidden), gate(test.channels);
        for (int64_t c = 0; c < test.channels; ++c) {
            double sum = 0;
            for (int64_t s = 0; s < spatial; ++s) {
                sum += values[(b * spatial + s) * test.channels + c];
            }
            pooled[c] = round(sum / spatial);
        }
        for (int64_t h = 0; h < test.hidden; ++h) {
            double value = b0[h];
            for (int64_t c = 0; c < test.channels; ++c) {
                value += pooled[c] * w0[h * test.channels + c];
            }
            hidden[h] = activate(round(value), test.activation0);
        }
        for (int64_t c = 0; c < test.channels; ++c) {
            double value = b1[c];
            for (int64_t h = 0; h < test.hidden; ++h) {
                value += hidden[h] * w1[c * test.hidden + h];
            }
            gate[c] = activate(round(value), test.activation1);
        }
        for (int64_t s = 0; s < spatial; ++s) {
            for (int64_t c = 0; c < test.channels; ++c) {
                const auto i = (b * spatial + s) * test.channels + c;
                expected[i]  = round(values[i] * gate[c]);
            }
        }
    }
    if (test.rebind_batch) {
        // Reuse all operations and prepared weights across 1 -> 2 -> 1. The
        // previous concrete result must not constrain the next symbolic batch.
        auto doubled = x;
        doubled.shape[0] *= 2;
        doubled.bytes.insert(doubled.bytes.end(), x.bytes.begin(), x.bytes.end());
        auto reference = expected;
        reference.insert(reference.end(), expected.begin(), expected.end());
        auto frames = RunGraphSequence(builder.Build(), { { { "x", x } }, { { "x", doubled } }, { { "x", x } } },
                                       initializers, 3, "se_module");
        ASSERT_EQ(frames.size(), 3u);
        ExpectTensorNear(frames[0].at("y"), test.dtype, shape, expected, 3e-6, 2e-5);
        ExpectTensorNear(frames[1].at("y"), test.dtype, doubled.shape, reference, 3e-6, 2e-5);
        ExpectTensorNear(frames[2].at("y"), test.dtype, shape, expected, 3e-6, 2e-5);
        return;
    }
    const auto actual = RunGraph(builder.Build(),
                                 {
                                     { "x", x }
    },
                                 initializers, 3, "se_module");
    ExpectTensorNear(actual.at("y"), test.dtype, shape, expected, test.dtype == core::dtype::kFloat16 ? 2e-3 : 3e-6,
                     test.dtype == core::dtype::kFloat16 ? 3e-3 : 2e-5);
}

std::vector<SECase> SEFastCases() {
    std::vector<SECase> cases;
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const auto & activation : { "swish", "relu", "sigmoid" }) {
            cases.push_back({ dtype, 1, 35, 9, activation, "sigmoid" });
        }
    }
    cases.push_back({ core::dtype::kFloat32, 1, 35, 9, "relu", "sigmoid", true });
    return cases;
}

std::vector<SECase> SEFullCases() {
    std::vector<SECase> cases;
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const auto & activation : { "swish", "relu", "sigmoid" }) {
            cases.push_back({ dtype, 4, 64, 16, "swish", activation });
        }
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorSEModule, ::testing::ValuesIn(SEFastCases()));
INSTANTIATE_TEST_SUITE_P(Full, OperatorSEModule, ::testing::ValuesIn(SEFullCases()));

TEST(OperatorSEModuleInt8, HalfInteriorUsesRealWeightsAndPreservesBoundaryEncodings) {
    using Q = QuantizedSEGraph;
    for (const int activation : { 0, 1, 2 }) {
        const bool swish = activation == 1;
        Q          source(true, swish, false, true, activation == 2);
        TensorMap  initializers;
        for (auto * value : source.graph->GetGraphInitializers()) {
            initializers.emplace(value->Name(), Tensor{ value->Type(), value->Dim(), source.data.at(value->Name()) });
        }
        const Dims          shape{ Q::batch, 3, 5, Q::channels };
        std::vector<double> x(core::ShapeSize(shape)), expected(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = (i * 13 + 5) % 151 - 72.;
        }
        const auto half = [](double value) {
            return Values(MakeTensor(core::dtype::kFloat16, {}, { value }))[0];
        };
        const auto quantize = [](double value, float scale, int8_t zero) {
            return std::clamp(double(std::nearbyint(float(value) / scale)) + zero, -128., 127.);
        };
        for (int64_t batch = 0; batch < Q::batch; ++batch) {
            std::vector<double> pooled(Q::channels), hidden(Q::hidden), gate(Q::channels);
            for (int64_t c = 0; c < Q::channels; ++c) {
                double sum = 0;
                for (int64_t s = 0; s < Q::spatial; ++s) {
                    sum += x[(batch * Q::spatial + s) * Q::channels + c] - Q::input_zero;
                }
                pooled[c] = half(sum * Q::input_scale / Q::spatial);
            }
            for (int64_t h = 0; h < Q::hidden; ++h) {
                double value = half(source.b0[h] * source.bs0[h]);
                for (int64_t c = 0; c < Q::channels; ++c) {
                    value += pooled[c] * half((source.w0[h * Q::channels + c] - source.w0_zero) * source.ws0[h]);
                }
                value     = half(value);
                hidden[h] = half(swish ? value / (1 + std::exp(-value)) : std::max(0., value));
            }
            for (int64_t c = 0; c < Q::channels; ++c) {
                double value = half(source.b1[c] * source.bs1[c]);
                for (int64_t h = 0; h < Q::hidden; ++h) {
                    value += hidden[h] * half(source.w1[c * Q::hidden + h] * source.ws1[c]);
                }
                gate[c] = quantize(half(1 / (1 + std::exp(-half(value)))), Q::gate_scale, Q::gate_zero);
            }
            for (int64_t s = 0; s < Q::spatial; ++s) {
                for (int64_t c = 0; c < Q::channels; ++c) {
                    const auto i = (batch * Q::spatial + s) * Q::channels + c;
                    expected[i] =
                        quantize((x[i] - Q::input_zero) * Q::input_scale * (gate[c] - Q::gate_zero) * Q::gate_scale,
                                 Q::output_scale, Q::output_zero);
                }
            }
        }
        const auto actual = RunGraph(std::move(source.graph),
                                     {
                                         { "x", MakeTensor(core::dtype::kInt8, shape, x) }
        },
                                     initializers, 3, "se_module");
        // Half activation implementations may choose adjacent gate bins.
        ExpectTensorNear(actual.at("y"), core::dtype::kInt8, shape, expected, 1);
    }
}

// =============================================================================
// YoloDecode
// =============================================================================

struct DecodeCase {
    DType dtype;
    bool  large;
};

float RoundDecode(double value, DType dtype) {
    return dtype == core::dtype::kFloat16 ? float(_Float16(value)) : float(value);
}

class OperatorYoloDecode : public ::testing::TestWithParam<DecodeCase> {};

TEST(OperatorYoloDecodeImport, UsesFunctionProjectionOffsetsAndCenterDivisor) {
    using namespace core::dtype;
    GraphBuilder builder("custom_yolo_decode");
    TensorMap    initializers;
    builder.AddInput("raw", { 1, 9, 2 }, kFloat16);
    AddInitializer(builder, initializers, "projection", kFloat32, { 2 }, { 1, 3 });
    builder.AddInput("left", { 1, 2, 2 }, kFloat32);
    builder.AddInput("right", { 1, 2, 2 }, kFloat32);
    builder.AddInput("scale", { 1, 2 }, kFloat32);
    builder.AddOutput("y", { -1, -1, -1 }, kFloat16);
    auto & node = builder.AddNode("decode", "YoloDecode", { "raw", "projection", "left", "right", "scale" }, { "y" });
    node.OpDomain() = "spacemit_functions";
    node.SetSinceVersion(1);
    node.AddAttribute("num_class", 1);
    node.AddAttribute("reg_max", 2);

    // Equal bin logits project to (1 + 3) / 2 on all four sides.
    std::vector<double> raw(18, 0.);
    raw.back() = std::log(3.);
    TensorMap inputs{
        { "raw",   MakeTensor(kFloat16, { 1, 9, 2 }, raw)              },
        { "left",  MakeTensor(kFloat32, { 1, 2, 2 }, { 2, 4, 7, 9 })   },
        { "right", MakeTensor(kFloat32, { 1, 2, 2 }, { 5, 9, 11, 15 }) },
        { "scale", MakeTensor(kFloat32, { 1, 2 },    { .5, 2 })        },
    };
    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
    const auto outputs = RunGraph(std::move(graph), inputs, initializers, 2, "yolo_decode");
    ExpectTensorNear(outputs.at("y"), kFloat16, { 1, 5, 2 }, { 1.75, 13, 4.5, 24, 3.5, 18, 4, 20, .5, .75 }, .001);
}

TEST_P(OperatorYoloDecode, FusedDflMatchesReferenceWithLiveBroadcastOperands) {
    const auto    test = GetParam();
    const int64_t n = test.large ? 2 : 1, g = test.large ? 6 : 4, x = test.large ? 7 : 4;
    const int64_t c = test.large ? 5 : 3, f = test.large ? 67 : 7, channels = g * x + c;
    const auto    dtype = test.dtype;
    const Dims    raw_shape{ n, channels, f }, left_shape{ test.large ? n : 1, g / 2, test.large ? 1 : f };
    const Dims    right_shape{ test.large ? 1 : n, g / 2, test.large ? f : 1 }, scale_shape{ 1, test.large ? 1 : f };
    const Dims    output_shape{ n, g + c, f }, divisor_shape = test.large ? Dims{ 1 } : Dims{};
    GraphBuilder  builder("default_yolo_decode");
    TensorMap     initializers;
    builder.AddInput("x", raw_shape, dtype);
    builder.AddInput("left_offset", left_shape, dtype);
    builder.AddInput("right_offset", right_shape, dtype);
    builder.AddInput("divisor", divisor_shape, dtype);
    builder.AddInput("scale", scale_shape, dtype);
    AddInitializer(builder, initializers, "pre_scale", dtype, { 1 }, { .5 });
    AddInitializer(builder, initializers, "post_bias", dtype, { 1 }, { .125 });
    std::vector<double> weight(x);
    for (int64_t i = 0; i < x; ++i) {
        weight[i] = double((i * 3) % 11 - 2) / 8;
    }
    AddInitializer(builder, initializers, "projection", dtype, { 1, x, 1, 1 }, weight);
    AddInitializer(builder, initializers, "sections", core::dtype::kInt64, { 2 }, { double(g * x), double(c) });
    AddInitializer(builder, initializers, "shape1", core::dtype::kInt64, { 4 },
                   { double(n), double(g), double(x), double(f) });
    AddInitializer(builder, initializers, "shape2", core::dtype::kInt64, { 3 }, { double(n), double(g), double(f) });
    AddInitializer(builder, initializers, "axis", core::dtype::kInt64, { 1 }, { 1 });
    AddInitializer(builder, initializers, "start", core::dtype::kInt64, { 1 }, { 0 });
    AddInitializer(builder, initializers, "middle", core::dtype::kInt64, { 1 }, { double(g / 2) });
    AddInitializer(builder, initializers, "end", core::dtype::kInt64, { 1 }, { double(g) });
    const auto add = [&](const std::string & name, const std::string & op, const Dims & shape,
                         std::vector<std::string> inputs) -> framework::SpineNode & {
        builder.AddTensor(name, shape, dtype);
        return builder.AddNode(name, op, std::move(inputs), { name });
    };
    add("raw", "Mul", raw_shape, { "x", "pre_scale" });
    builder.AddTensor("bins", { n, g * x, f }, dtype);
    builder.AddTensor("classes", { n, c, f }, dtype);
    builder.AddNode("split", "Split", { "raw", "sections" }, { "bins", "classes" }).AddAttribute("axis", 1);
    add("scores", "Sigmoid", { n, c, f }, { "classes" });
    add("distribution", "Reshape", { n, g, x, f }, { "bins", "shape1" });
    add("probability", "Softmax", { n, g, x, f }, { "distribution" }).AddAttribute("axis", 2);
    add("transposed", "Transpose", { n, g, f, x }, { "probability" }).AddAttribute("perm", Dims{ 0, 1, 3, 2 });
    auto & conv     = add("projected", "Conv", { n, g, f, 1 }, { "transposed", "projection" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
    conv.AddAttribute("strides", Dims{ 1, 1 });
    conv.AddAttribute("pads", Dims{ 0, 0, 0, 0 });
    add("reordered", "Transpose", { n, 1, g, f }, { "projected" }).AddAttribute("perm", Dims{ 0, 3, 1, 2 });
    add("distance", "Reshape", { n, g, f }, { "reordered", "shape2" });
    add("first", "Slice", { n, g / 2, f }, { "distance", "start", "middle", "axis" });
    add("second", "Slice", { n, g / 2, f }, { "distance", "middle", "end", "axis" });
    add("left", "Sub", { n, g / 2, f }, { "left_offset", "first" });
    add("right", "Add", { n, g / 2, f }, { "right_offset", "second" });
    add("width", "Sub", { n, g / 2, f }, { "right", "left" });
    add("sum", "Add", { n, g / 2, f }, { "left", "right" });
    add("center", "Div", { n, g / 2, f }, { "sum", "divisor" });
    add("boxes", "Concat", { n, g, f }, { "center", "width" }).AddAttribute("axis", 1);
    add("scaled", "Mul", { n, g, f }, { "boxes", "scale" });
    add("decoded", "Concat", output_shape, { "scaled", "scores" }).AddAttribute("axis", 1);
    builder.AddOutput("y", output_shape, dtype);
    builder.AddNode("post", "Add", { "decoded", "post_bias" }, { "y" });

    const auto count = [](const Dims & shape) {
        return std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
    };
    std::vector<TensorMap>           frames;
    std::vector<std::vector<double>> expected;
    for (int frame = 0; frame < 2; ++frame) {
        TensorMap tensors;
        for (const auto & entry : std::vector<std::pair<std::string, Dims>>{
                 { "x",            raw_shape   },
                 { "left_offset",  left_shape  },
                 { "right_offset", right_shape },
                 { "scale",        scale_shape }
        }) {
            std::vector<double> values(count(entry.second));
            for (size_t i = 0; i < values.size(); ++i) {
                if (entry.first == "x") {
                    values[i] = (int64_t((i * 17 + frame * 13) % 79) - 39) / 16.;
                } else if (entry.first == "scale") {
                    values[i] = .5 + ((i + frame) % 5) / 8.;
                } else {
                    values[i] = (entry.first == "left_offset" ? .75 : 1.25) + ((i + frame * 3) % 7) / 16.;
                }
            }
            tensors.emplace(entry.first, MakeTensor(dtype, entry.second, values));
        }
        tensors.emplace("divisor", MakeTensor(dtype, divisor_shape, { frame ? 3. : 2. }));
        auto raw = Values(tensors.at("x"));
        for (auto & value : raw) {
            value = RoundDecode(value * .5, dtype);
        }
        const auto projection = Values(initializers.at("projection")), left = Values(tensors.at("left_offset"));
        const auto right = Values(tensors.at("right_offset")), scales = Values(tensors.at("scale"));
        const auto divisor = Values(tensors.at("divisor"))[0];
        std::vector<double> output(count(output_shape));
        const auto          round = [dtype](double value) {
            return RoundDecode(value, dtype);
        };
        const auto offset = [](int64_t b, int64_t side, int64_t point, const Dims & shape) {
            return ((shape[0] == 1 ? 0 : b) * shape[1] + side) * shape[2] + (shape[2] == 1 ? 0 : point);
        };
        for (int64_t b = 0; b < n; ++b) {
            for (int64_t point = 0; point < f; ++point) {
                std::vector<double> distance(g);
                for (int64_t side = 0; side < g; ++side) {
                    double maximum = -std::numeric_limits<double>::infinity(), sum = 0, dot = 0;
                    for (int64_t bin = 0; bin < x; ++bin) {
                        maximum = std::max(maximum, raw[(b * channels + side * x + bin) * f + point]);
                    }
                    for (int64_t bin = 0; bin < x; ++bin) {
                        sum += std::exp(raw[(b * channels + side * x + bin) * f + point] - maximum);
                    }
                    for (int64_t bin = 0; bin < x; ++bin) {
                        dot += round(std::exp(raw[(b * channels + side * x + bin) * f + point] - maximum) / sum) *
                               projection[bin];
                    }
                    distance[side] = round(dot);
                }
                const double scale = scales[scale_shape[1] == 1 ? 0 : point];
                for (int64_t side = 0; side < g / 2; ++side) {
                    const auto a = round(left[offset(b, side, point, left_shape)] - distance[side]);
                    const auto z = round(right[offset(b, side, point, right_shape)] + distance[g / 2 + side]);
                    output[(b * (g + c) + side) * f + point] =
                        round(round(round(round(a + z) / divisor) * scale) + .125);
                    output[(b * (g + c) + g / 2 + side) * f + point] = round(round(round(z - a) * scale) + .125);
                }
                for (int64_t cls = 0; cls < c; ++cls) {
                    const double value                          = raw[(b * channels + g * x + cls) * f + point];
                    output[(b * (g + c) + g + cls) * f + point] = round(round(1 / (1 + std::exp(-value))) + .125);
                }
            }
        }
        frames.push_back(std::move(tensors));
        expected.push_back(std::move(output));
    }
    const auto results = RunGraphSequence(builder.Build(), frames, initializers, test.large ? 3 : 1, "yolo_decode");
    ASSERT_EQ(results.size(), expected.size());
    for (size_t frame = 0; frame < results.size(); ++frame) {
        ExpectTensorNear(results[frame].at("y"), dtype, output_shape, expected[frame],
                         dtype == core::dtype::kFloat16 ? .01 : 1e-4, dtype == core::dtype::kFloat16 ? .005 : 1e-4);
    }
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorYoloDecode,
                         ::testing::Values(DecodeCase{ core::dtype::kFloat32, false },
                                           DecodeCase{ core::dtype::kFloat16, false },
                                           DecodeCase{ core::dtype::kFloat32, true },
                                           DecodeCase{ core::dtype::kFloat16, true }),
                         [](const auto & info) {
                             return std::string(info.param.dtype == core::dtype::kFloat32 ? "F32" : "F16") +
                                    (info.param.large ? "_BatchPositionTail" : "_Small");
                         });
}  // namespace
}  // namespace spacemit::test
