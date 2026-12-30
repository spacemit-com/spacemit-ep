// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_layout_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_precision_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/identity_op_clean_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/rotary_embedding_fusion_pass.h"
#include "paddle/phi_meta/common/float16.h"

namespace spacemit::optimizer_test {
namespace {

std::vector<uint8_t> FloatBytes(DLDataType dtype, const std::vector<float> & values) {
    if (dtype == core::dtype::kFloat16) {
        std::vector<phi::dtype::float16> halfs;
        halfs.reserve(values.size());
        for (float v : values) {
            halfs.emplace_back(v);
        }
        return Bytes(halfs);
    }
    return Bytes(values);
}

// Helper: append a full half-rotate RoPE subgraph to `b` producing `out_name`.
// Supports Slice or Split, Neg or Mul(-1) (both sides), and commuted Add/Mul.
void AddHalfRotateSubgraph(SpineGraphTestBuilder & b,
                           InitializerData &       data,
                           const std::string &     prefix,
                           const std::string &     x_name,
                           const std::string &     cos_name,
                           const std::string &     sin_name,
                           const std::string &     out_name,
                           const SpineDims &       x_dims,
                           DLDataType              dtype,
                           bool                    use_split,
                           bool                    use_mul_neg1,
                           bool                    commute_ops,
                           bool                    swap_halves = false,
                           float                   neg_scalar  = -1.0f) {
    const int64_t D         = x_dims.back();
    const int64_t half      = D / 2;
    SpineDims     half_dims = x_dims;
    half_dims.back()        = half;
    const int64_t last_axis = static_cast<int64_t>(x_dims.size()) - 1;

    const std::string lo_name     = prefix + "_lo";
    const std::string hi_name     = prefix + "_hi";
    const std::string neg_hi_name = prefix + "_neg_hi";
    const std::string rot_name    = prefix + "_rot";
    const std::string mul_c_name  = prefix + "_mul_cos";
    const std::string mul_s_name  = prefix + "_mul_sin";

    b.AddTensor(lo_name, half_dims, dtype);
    b.AddTensor(hi_name, half_dims, dtype);
    if (use_split) {
        auto & sp = b.AddNode(prefix + "_split", "Split", { x_name }, { lo_name, hi_name });
        sp.AddAttribute("axis", static_cast<int>(last_axis));
        sp.AddAttribute("split", SpineDims{ half, half });
    } else {
        AddI64Init(b, data, prefix + "_s0", { 0 });
        AddI64Init(b, data, prefix + "_s1", { half });
        AddI64Init(b, data, prefix + "_s2", { D });
        AddI64Init(b, data, prefix + "_ax", { last_axis });
        b.AddNode(prefix + "_slice_lo", "Slice", { x_name, prefix + "_s0", prefix + "_s1", prefix + "_ax" },
                  { lo_name });
        b.AddNode(prefix + "_slice_hi", "Slice", { x_name, prefix + "_s1", prefix + "_s2", prefix + "_ax" },
                  { hi_name });
    }

    b.AddTensor(neg_hi_name, half_dims, dtype);
    const std::string target_neg = swap_halves ? lo_name : hi_name;
    const std::string other_half = swap_halves ? hi_name : lo_name;
    if (use_mul_neg1) {
        b.AddInitializer(prefix + "_neg1", {}, dtype);
        data[prefix + "_neg1"]                = FloatBytes(dtype, { neg_scalar });
        const std::vector<std::string> mul_in = commute_ops ? std::vector<std::string>{ prefix + "_neg1", target_neg } :
                                                              std::vector<std::string>{ target_neg, prefix + "_neg1" };
        b.AddNode(prefix + "_neg", "Mul", mul_in, { neg_hi_name });
    } else {
        b.AddNode(prefix + "_neg", "Neg", { target_neg }, { neg_hi_name });
    }

    b.AddTensor(rot_name, x_dims, dtype);
    b.AddNode(prefix + "_concat", "Concat", { neg_hi_name, other_half }, { rot_name })
        .AddAttribute("axis", static_cast<int>(last_axis));

    b.AddTensor(mul_c_name, x_dims, dtype);
    b.AddTensor(mul_s_name, x_dims, dtype);
    const std::vector<std::string> mc_in =
        commute_ops ? std::vector<std::string>{ cos_name, x_name } : std::vector<std::string>{ x_name, cos_name };
    const std::vector<std::string> ms_in =
        commute_ops ? std::vector<std::string>{ sin_name, rot_name } : std::vector<std::string>{ rot_name, sin_name };
    b.AddNode(prefix + "_mc", "Mul", mc_in, { mul_c_name });
    b.AddNode(prefix + "_ms", "Mul", ms_in, { mul_s_name });

    const std::vector<std::string> add_in = commute_ops ? std::vector<std::string>{ mul_s_name, mul_c_name } :
                                                          std::vector<std::string>{ mul_c_name, mul_s_name };
    b.AddNode(prefix + "_add", "Add", add_in, { out_name });
}

// =============================================================================
// Increment 1: RotaryEmbeddingFusionPass
// =============================================================================

TEST(RotaryEmbeddingFusion, SliceSplitNegMulCommutativityAndSharedConstHalfCache) {
    constexpr int64_t S = 5, H = 3, D = 10, Half = 5;
    for (DLDataType dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (bool use_split : { false, true }) {
            for (bool use_mul_neg1 : { false, true }) {
                for (bool commute : { false, true }) {
                    SCOPED_TRACE(std::string(dtype == core::dtype::kFloat16 ? "f16" : "f32") +
                                 (use_split ? "_split" : "_slice") + (use_mul_neg1 ? "_mulneg1" : "_neg") +
                                 (commute ? "_commuted" : "_ordered"));
                    SpineGraphTestBuilder b("rope_const_shared");
                    InitializerData       data;
                    b.AddInput("q", { S, H, D }, dtype);
                    b.AddInput("k", { S, H, D }, dtype);
                    b.AddInitializer("cos", { S, 1, D }, dtype);
                    b.AddInitializer("sin", { S, 1, D }, dtype);
                    std::vector<float> cos_vals(S * D), sin_vals(S * D);
                    for (int64_t s = 0; s < S; ++s) {
                        for (int64_t p = 0; p < Half; ++p) {
                            const float c              = std::cos(static_cast<float>(s * Half + p) * 0.17f);
                            const float t              = std::sin(static_cast<float>(s * Half + p) * 0.17f);
                            cos_vals[s * D + p]        = c;
                            cos_vals[s * D + Half + p] = c;
                            sin_vals[s * D + p]        = t;
                            sin_vals[s * D + Half + p] = t;
                        }
                    }
                    data["cos"] = FloatBytes(dtype, cos_vals);
                    data["sin"] = FloatBytes(dtype, sin_vals);

                    b.AddOutput("qo", { S, H, D }, dtype);
                    b.AddOutput("ko", { S, H, D }, dtype);
                    AddHalfRotateSubgraph(b, data, "q", "q", "cos", "sin", "qo", { S, H, D }, dtype, use_split,
                                          use_mul_neg1, commute);
                    AddHalfRotateSubgraph(b, data, "k", "k", "cos", "sin", "ko", { S, H, D }, dtype, use_split,
                                          use_mul_neg1, commute);

                    auto graph = b.Build();
                    auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
                    RunPirPass(ir, pir::CreateRotaryEmbeddingFusionPass());

                    const auto ropes = FindOps(*ir.program, "pd_op.rotary_embedding");
                    ASSERT_EQ(ropes.size(), 2u);
                    // Both Q and K must share the exact same compact [1, S, D/2] constant caches!
                    EXPECT_EQ(ropes[0]->operand_source(1), ropes[1]->operand_source(1));
                    EXPECT_EQ(ropes[0]->operand_source(2), ropes[1]->operand_source(2));
                    EXPECT_EQ(pir::ValueDims(ropes[0]->operand_source(1)), (SpineDims{ 1, S, Half }));
                    EXPECT_EQ(pir::ValueDims(ropes[0]->operand_source(2)), (SpineDims{ 1, S, Half }));
                    EXPECT_TRUE(ir.tensor_data.IsInitializer(ropes[0]->operand_source(1)));
                    EXPECT_TRUE(ir.tensor_data.IsInitializer(ropes[0]->operand_source(2)));
                    EXPECT_EQ(pir::IntAttr(ropes[0], "num_heads"), H);
                    EXPECT_EQ(pir::IntAttr(ropes[0], "interleaved"), 0);
                    EXPECT_EQ(pir::IntAttr(ropes[0], "rotary_embedding_dim"), D);
                    EXPECT_TRUE(FindOps(*ir.program, "pd_op.add").empty());
                    EXPECT_TRUE(FindOps(*ir.program, "pd_op.concat").empty());
                }
            }
        }
    }
}

TEST(RotaryEmbeddingFusion, DynamicCosSinConcatTileCastAndSharedExportPreservation) {
    constexpr int64_t S = 5, H = 3, D = 10, Half = 5;
    namespace fe = cinn::tile_compiler;

    // 1. Dynamic Cos(Concat(u, u)) / Sin(Concat(u, u)) -> Cast(FP16) -> Unsqueeze(1):
    //    both Q and K share one half-width Cos(u)/Sin(u), and dead full trig ops disappear after DCE.
    for (bool export_full_cos : { false, true }) {
        SCOPED_TRACE(export_full_cos ? "export_full_cos" : "private_full_cos");
        SpineGraphTestBuilder b("rope_dynamic_trig");
        InitializerData       data;
        b.AddInput("q", { S, H, D }, core::dtype::kFloat16);
        b.AddInput("k", { S, H, D }, core::dtype::kFloat16);
        b.AddInput("freqs", { S, Half }, core::dtype::kFloat32);
        b.AddTensor("emb", { S, D }, core::dtype::kFloat32);
        b.AddTensor("cos32", { S, D }, core::dtype::kFloat32);
        b.AddTensor("sin32", { S, D }, core::dtype::kFloat32);
        b.AddTensor("cos16", { S, D }, core::dtype::kFloat16);
        b.AddTensor("sin16", { S, D }, core::dtype::kFloat16);
        b.AddTensor("cos", { S, 1, D }, core::dtype::kFloat16);
        b.AddTensor("sin", { S, 1, D }, core::dtype::kFloat16);
        b.AddNode("emb", "Concat", { "freqs", "freqs" }, { "emb" }).AddAttribute("axis", -1);
        b.AddNode("cos32", "Cos", { "emb" }, { "cos32" });
        b.AddNode("sin32", "Sin", { "emb" }, { "sin32" });
        b.AddNode("cos16", "Cast", { "cos32" }, { "cos16" }).AddAttribute("to", 10);  // FLOAT16
        b.AddNode("sin16", "Cast", { "sin32" }, { "sin16" }).AddAttribute("to", 10);
        b.AddNode("cos", "Unsqueeze", { "cos16" }, { "cos" }).AddAttribute("axes", SpineDims{ 1 });
        b.AddNode("sin", "Unsqueeze", { "sin16" }, { "sin" }).AddAttribute("axes", SpineDims{ 1 });
        b.AddOutput("qo", { S, H, D }, core::dtype::kFloat16);
        b.AddOutput("ko", { S, H, D }, core::dtype::kFloat16);
        AddHalfRotateSubgraph(b, data, "q", "q", "cos", "sin", "qo", { S, H, D }, core::dtype::kFloat16,
                              /*use_split=*/true, /*use_mul_neg1=*/false, /*commute_ops=*/false);
        AddHalfRotateSubgraph(b, data, "k", "k", "cos", "sin", "ko", { S, H, D }, core::dtype::kFloat16,
                              /*use_split=*/false, /*use_mul_neg1=*/true, /*commute_ops=*/true);
        if (export_full_cos) {
            b.MarkOutput("cos32");
        }

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));

        const auto ropes = FindOps(*ir.program, "pd_op.rotary_embedding");
        ASSERT_EQ(ropes.size(), 2u);
        EXPECT_EQ(ropes[0]->operand_source(1), ropes[1]->operand_source(1));
        EXPECT_EQ(ropes[0]->operand_source(2), ropes[1]->operand_source(2));
        EXPECT_EQ(pir::ValueDims(ropes[0]->operand_source(1)), (SpineDims{ 1, S, Half }));

        const auto cos_ops = FindOps(*ir.program, "pd_op.cos");
        EXPECT_EQ(cos_ops.size(), export_full_cos ? 2u : 1u);
        // The half-width Cos stays FP32 (never lowered to FP16).
        bool found_half_f32_cos = false;
        for (auto * op : cos_ops) {
            if (pir::ValueDims(op->result(0)) == (SpineDims{ 1, S, Half }) &&
                pir::ValueDtype(op->result(0)).isa<pir::Float32Type>()) {
                found_half_f32_cos = true;
            }
        }
        EXPECT_TRUE(found_half_f32_cos);
    }

    // 2. Tile(u, [1, 2]) on 4D [B, H, S, D] emits direct 4D pd_op.rotary_embedding with zero reshapes around RoPE.
    {
        SpineGraphTestBuilder b("rope_4d_tile");
        InitializerData       data;
        b.AddInput("x", { 2, H, S, D }, core::dtype::kFloat32);
        b.AddInput("u_cos", { 2, 1, S, Half }, core::dtype::kFloat32);
        b.AddInput("u_sin", { 2, 1, S, Half }, core::dtype::kFloat32);
        AddI64Init(b, data, "rep", { 1, 1, 1, 2 });
        b.AddTensor("cos", { 2, 1, S, D }, core::dtype::kFloat32);
        b.AddTensor("sin", { 2, 1, S, D }, core::dtype::kFloat32);
        b.AddNode("tc", "Tile", { "u_cos", "rep" }, { "cos" }).SetSinceVersion(13);
        b.AddNode("ts", "Tile", { "u_sin", "rep" }, { "sin" }).SetSinceVersion(13);
        b.AddOutput("y", { 2, H, S, D }, core::dtype::kFloat32);
        AddHalfRotateSubgraph(b, data, "r", "x", "cos", "sin", "y", { 2, H, S, D }, core::dtype::kFloat32,
                              /*use_split=*/true, /*use_mul_neg1=*/false, /*commute_ops=*/false);
        auto graph = b.Build();
        {
            auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            proto->set_name("rep");
            proto->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
            proto->add_dims(4);
            for (int64_t r : { int64_t(1), int64_t(1), int64_t(1), int64_t(2) }) {
                proto->add_int64_data(r);
            }
            graph->AddInitializerData(proto, /*is_constant=*/true);
        }
        auto ir = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateRotaryEmbeddingFusionPass());
        const auto ropes = FindOps(*ir.program, "pd_op.rotary_embedding");
        ASSERT_EQ(ropes.size(), 1u);
        EXPECT_EQ(pir::ValueDims(ropes[0]->result(0)), (SpineDims{ 2, H, S, D }));
        EXPECT_EQ(pir::ValueDims(ropes[0]->operand_source(1)), (SpineDims{ 2, S, Half }));
        EXPECT_EQ(ropes[0]->result(0), ir.outputs[0]);
    }
}

TEST(RotaryEmbeddingFusion, RejectsInvalidAndPreservesExportedIntermediates) {
    constexpr int64_t S = 4, H = 2, D = 8, Half = 4;

    // 1. Non-duplicate constant cache (single bit mismatch) -> rejected.
    {
        SpineGraphTestBuilder b("non_dup_const");
        InitializerData       data;
        b.AddInput("x", { S, H, D }, core::dtype::kFloat32);
        b.AddInitializer("cos", { S, 1, D }, core::dtype::kFloat32);
        b.AddInitializer("sin", { S, 1, D }, core::dtype::kFloat32);
        std::vector<float> cos_vals(S * D, 0.5f), sin_vals(S * D, 0.25f);
        cos_vals[D - 1] = 0.500001f;  // 2nd half differs
        data["cos"]     = Bytes(cos_vals);
        data["sin"]     = Bytes(sin_vals);
        b.AddOutput("y", { S, H, D }, core::dtype::kFloat32);
        AddHalfRotateSubgraph(b, data, "r", "x", "cos", "sin", "y", { S, H, D }, core::dtype::kFloat32, true, false,
                              false);
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateRotaryEmbeddingFusionPass());
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.rotary_embedding").empty());
    }

    // 2. Non-finite constant cache (NaN) -> rejected.
    {
        SpineGraphTestBuilder b("nan_const");
        InitializerData       data;
        b.AddInput("x", { S, H, D }, core::dtype::kFloat32);
        b.AddInitializer("cos", { S, 1, D }, core::dtype::kFloat32);
        b.AddInitializer("sin", { S, 1, D }, core::dtype::kFloat32);
        std::vector<float> cos_vals(S * D, 0.5f), sin_vals(S * D, 0.25f);
        cos_vals[0] = cos_vals[Half] = std::numeric_limits<float>::quiet_NaN();
        data["cos"]                  = Bytes(cos_vals);
        data["sin"]                  = Bytes(sin_vals);
        b.AddOutput("y", { S, H, D }, core::dtype::kFloat32);
        AddHalfRotateSubgraph(b, data, "r", "x", "cos", "sin", "y", { S, H, D }, core::dtype::kFloat32, true, false,
                              false);
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateRotaryEmbeddingFusionPass());
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.rotary_embedding").empty());
    }

    // 3. Different SSA operands in Concat(u, v) with identical shape -> rejected.
    {
        SpineGraphTestBuilder b("diff_ssa_concat");
        InitializerData       data;
        b.AddInput("x", { S, H, D }, core::dtype::kFloat32);
        b.AddInput("u", { S, 1, Half }, core::dtype::kFloat32);
        b.AddInput("v", { S, 1, Half }, core::dtype::kFloat32);
        b.AddTensor("cos", { S, 1, D }, core::dtype::kFloat32);
        b.AddTensor("sin", { S, 1, D }, core::dtype::kFloat32);
        b.AddNode("cc", "Concat", { "u", "v" }, { "cos" }).AddAttribute("axis", -1);
        b.AddNode("cs", "Concat", { "u", "u" }, { "sin" }).AddAttribute("axis", -1);
        b.AddOutput("y", { S, H, D }, core::dtype::kFloat32);
        AddHalfRotateSubgraph(b, data, "r", "x", "cos", "sin", "y", { S, H, D }, core::dtype::kFloat32, true, false,
                              false);
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateRotaryEmbeddingFusionPass());
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.rotary_embedding").empty());
    }

    // 4. Swapped half order Concat(Neg(lo), hi) -> rejected.
    {
        SpineGraphTestBuilder b("swapped_halves");
        InitializerData       data;
        b.AddInput("x", { S, H, D }, core::dtype::kFloat32);
        b.AddInitializer("cos", { S, 1, D }, core::dtype::kFloat32);
        b.AddInitializer("sin", { S, 1, D }, core::dtype::kFloat32);
        data["cos"] = Bytes(std::vector<float>(S * D, 0.5f));
        data["sin"] = Bytes(std::vector<float>(S * D, 0.25f));
        b.AddOutput("y", { S, H, D }, core::dtype::kFloat32);
        AddHalfRotateSubgraph(b, data, "r", "x", "cos", "sin", "y", { S, H, D }, core::dtype::kFloat32, true, false,
                              false, /*swap_halves=*/true);
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateRotaryEmbeddingFusionPass());
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.rotary_embedding").empty());
    }

    // 5. Wrong scalar factor Mul(hi, -2.0) -> rejected.
    {
        SpineGraphTestBuilder b("wrong_neg_factor");
        InitializerData       data;
        b.AddInput("x", { S, H, D }, core::dtype::kFloat32);
        b.AddInitializer("cos", { S, 1, D }, core::dtype::kFloat32);
        b.AddInitializer("sin", { S, 1, D }, core::dtype::kFloat32);
        data["cos"] = Bytes(std::vector<float>(S * D, 0.5f));
        data["sin"] = Bytes(std::vector<float>(S * D, 0.25f));
        b.AddOutput("y", { S, H, D }, core::dtype::kFloat32);
        AddHalfRotateSubgraph(b, data, "r", "x", "cos", "sin", "y", { S, H, D }, core::dtype::kFloat32, true, true,
                              false, false, /*neg_scalar=*/-2.0f);
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateRotaryEmbeddingFusionPass());
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.rotary_embedding").empty());
    }

    // 6. Exported intermediate (r_concat) is preserved alive while Add still fuses cleanly.
    {
        SpineGraphTestBuilder b("shared_intermediate");
        InitializerData       data;
        b.AddInput("x", { S, H, D }, core::dtype::kFloat32);
        b.AddInitializer("cos", { S, 1, D }, core::dtype::kFloat32);
        b.AddInitializer("sin", { S, 1, D }, core::dtype::kFloat32);
        data["cos"] = Bytes(std::vector<float>(S * D, 0.5f));
        data["sin"] = Bytes(std::vector<float>(S * D, 0.25f));
        b.AddOutput("y", { S, H, D }, core::dtype::kFloat32);
        AddHalfRotateSubgraph(b, data, "r", "x", "cos", "sin", "y", { S, H, D }, core::dtype::kFloat32, true, false,
                              false);
        b.MarkOutput("r_rot");
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateRotaryEmbeddingFusionPass());
        EXPECT_EQ(FindOps(*ir.program, "pd_op.rotary_embedding").size(), 1u);
        EXPECT_EQ(FindOps(*ir.program, "pd_op.concat").size(), 1u);
    }
}

// =============================================================================
// Increment 2: IdentityOpCleanPass (1-output Split) + AttentionLayoutPass
// =============================================================================

TEST(AttentionLayout, IdentitySingleOutputSplitFoldsAndMultiOutputPreserved) {
    SpineGraphTestBuilder b("id_split");
    b.AddInput("x", { 4, 6 }, core::dtype::kFloat32);
    b.AddTensor("id", { 4, 6 }, core::dtype::kFloat32);
    b.AddOutput("a", { 4, 3 }, core::dtype::kFloat32);
    b.AddOutput("b", { 4, 3 }, core::dtype::kFloat32);
    auto & sp1 = b.AddNode("sp1", "Split", { "x" }, { "id" });
    sp1.AddAttribute("axis", 1);
    sp1.AddAttribute("split", SpineDims{ 6 });
    auto & sp2 = b.AddNode("sp2", "Split", { "id" }, { "a", "b" });
    sp2.AddAttribute("axis", 1);
    sp2.AddAttribute("split", SpineDims{ 3, 3 });

    auto graph = b.Build();
    auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
    RunPirPass(ir, pir::CreateIdentityOpCleanPass());
    const auto splits = FindOps(*ir.program, "pd_op.split");
    ASSERT_EQ(splits.size(), 1u);
    EXPECT_EQ(splits[0]->num_results(), 2u);
    EXPECT_EQ(splits[0]->operand_source(0), ir.inputs[0]);
}

TEST(AttentionLayout, QkvSplitAnd4dTo3dUnmaskedAttentionEliminateAllTransposes) {
    constexpr int64_t S = 5, H = 3, D = 10, Half = 5;
    namespace fe = cinn::tile_compiler;

    SpineGraphTestBuilder b("vit_qkv_rope_attn");
    InitializerData       data;
    b.AddInput("qkv", { S, 3 * H * D }, core::dtype::kFloat32);
    b.AddInitializer("cos", { S, 1, D }, core::dtype::kFloat32);
    b.AddInitializer("sin", { S, 1, D }, core::dtype::kFloat32);
    std::vector<float> cos_vals(S * D), sin_vals(S * D);
    for (int64_t s = 0; s < S; ++s) {
        for (int64_t p = 0; p < Half; ++p) {
            cos_vals[s * D + p] = cos_vals[s * D + Half + p] = std::cos(static_cast<float>(s * Half + p) * 0.1f);
            sin_vals[s * D + p] = sin_vals[s * D + Half + p] = std::sin(static_cast<float>(s * Half + p) * 0.1f);
        }
    }
    data["cos"] = Bytes(cos_vals);
    data["sin"] = Bytes(sin_vals);
    AddI64Init(b, data, "r_qkv", { S, 3, H, D });
    AddI64Init(b, data, "r_out", { S, H * D });

    b.AddTensor("qkv4", { S, 3, H, D }, core::dtype::kFloat32);
    b.AddTensor("qkv_t", { 3, S, H, D }, core::dtype::kFloat32);
    b.AddNode("r1", "Reshape", { "qkv", "r_qkv" }, { "qkv4" });
    b.AddNode("t1", "Transpose", { "qkv4" }, { "qkv_t" }).AddAttribute("perm", SpineDims{ 1, 0, 2, 3 });
    for (const auto * n : { "q0", "k0", "v0" }) {
        b.AddTensor(n, { 1, S, H, D }, core::dtype::kFloat32);
    }
    auto & sp = b.AddNode("sp", "Split", { "qkv_t" }, { "q0", "k0", "v0" });
    sp.AddAttribute("axis", 0);
    sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
    for (const auto * n : { "q", "k", "v" }) {
        b.AddTensor(n, { S, H, D }, core::dtype::kFloat32);
        b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n })
            .AddAttribute("axes", SpineDims{ 0 });
    }
    b.AddTensor("qr", { S, H, D }, core::dtype::kFloat32);
    b.AddTensor("kr", { S, H, D }, core::dtype::kFloat32);
    AddHalfRotateSubgraph(b, data, "q", "q", "cos", "sin", "qr", { S, H, D }, core::dtype::kFloat32, true, false,
                          false);
    AddHalfRotateSubgraph(b, data, "k", "k", "cos", "sin", "kr", { S, H, D }, core::dtype::kFloat32, true, false,
                          false);

    for (const auto & [src, dst] : std::vector<std::pair<std::string, std::string>>{
             { "qr", "q4" },
             { "kr", "k4" },
             { "v",  "v4" }
    }) {
        b.AddTensor(dst + "_t", { H, S, D }, core::dtype::kFloat32);
        b.AddNode(dst + "_t", "Transpose", { src }, { dst + "_t" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        b.AddTensor(dst, { 1, H, S, D }, core::dtype::kFloat32);
        b.AddNode(dst, "Unsqueeze", { dst + "_t" }, { dst }).AddAttribute("axes", SpineDims{ 0 });
    }
    b.AddTensor("ctx", { 1, H, S, D }, core::dtype::kFloat32);
    auto & attn = b.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" });
    attn.AddAttribute("q_num_heads", static_cast<int>(H));
    attn.AddAttribute("kv_num_heads", static_cast<int>(H));
    attn.AddAttribute("qk_scale", 0.25f);
    b.AddTensor("ctx_t", { 1, S, H, D }, core::dtype::kFloat32);
    b.AddNode("ctx_t", "Transpose", { "ctx" }, { "ctx_t" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
    b.AddOutput("y", { S, H * D }, core::dtype::kFloat32);
    b.AddNode("out_r", "Reshape", { "ctx_t", "r_out" }, { "y" });

    auto graph = b.Build();
    auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(0));

    EXPECT_TRUE(FindOps(*ir.program, "pd_op.transpose").empty());
    const auto splits = FindOps(*ir.program, "pd_op.split");
    ASSERT_EQ(splits.size(), 1u);
    EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 1);
    EXPECT_EQ(pir::ValueDims(splits[0]->result(0)), (SpineDims{ S, H * D }));
    const auto ropes = FindOps(*ir.program, "pd_op.rotary_embedding");
    ASSERT_EQ(ropes.size(), 2u);
    const auto attns = FindOps(*ir.program, "pd_op.attention");
    ASSERT_EQ(attns.size(), 1u);
    EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, S, H * D }));
    EXPECT_FLOAT_EQ(attns[0]->attribute<pir::FloatAttribute>("qk_scale").data(), 0.25f);
}

TEST(AttentionLayout, RejectsMaskedAttentionSharedOutputAndExportedSplit) {
    constexpr int64_t B = 1, H = 3, S = 5, D = 8;

    // 1. Masked 4-input Attention must remain rank 4.
    {
        SpineGraphTestBuilder b("masked_attn_reject");
        b.AddInput("q", { B, S, H, D }, core::dtype::kFloat32);
        b.AddInput("k", { B, S, H, D }, core::dtype::kFloat32);
        b.AddInput("v", { B, S, H, D }, core::dtype::kFloat32);
        b.AddInput("mask", { B, 1, S, S }, core::dtype::kFloat32);
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(std::string(n) + "4", { B, H, S, D }, core::dtype::kFloat32);
            b.AddNode(std::string("t_") + n, "Transpose", { n }, { std::string(n) + "4" })
                .AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        }
        b.AddTensor("ctx", { B, H, S, D }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "q4", "k4", "v4", "mask" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { B, S, H, D }, core::dtype::kFloat32);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ B, H, S, D }));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 4u);
    }

    // 2. Shared / exported Attention output must NOT rewrite rank 4 -> rank 3.
    {
        SpineGraphTestBuilder b("shared_attn_out_reject");
        b.AddInput("q", { B, S, H, D }, core::dtype::kFloat32);
        b.AddInput("k", { B, S, H, D }, core::dtype::kFloat32);
        b.AddInput("v", { B, S, H, D }, core::dtype::kFloat32);
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(std::string(n) + "4", { B, H, S, D }, core::dtype::kFloat32);
            b.AddNode(std::string("t_") + n, "Transpose", { n }, { std::string(n) + "4" })
                .AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        }
        b.AddTensor("ctx", { B, H, S, D }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { B, S, H, D }, core::dtype::kFloat32);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        b.MarkOutput("ctx");

        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ B, H, S, D }));
    }

    // 3. Exported QKV Split result rejects Rule 1 QKV rewrite.
    {
        SpineGraphTestBuilder b("exported_qkv_split_reject");
        InitializerData       data;
        b.AddInput("qkv", { S, 3 * H * D }, core::dtype::kFloat32);
        AddI64Init(b, data, "r_qkv", { S, 3, H, D });
        b.AddTensor("qkv4", { S, 3, H, D }, core::dtype::kFloat32);
        b.AddTensor("qkv_t", { 3, S, H, D }, core::dtype::kFloat32);
        b.AddNode("r1", "Reshape", { "qkv", "r_qkv" }, { "qkv4" });
        b.AddNode("t1", "Transpose", { "qkv4" }, { "qkv_t" }).AddAttribute("perm", SpineDims{ 1, 0, 2, 3 });
        b.AddOutput("q0", { 1, S, H, D }, core::dtype::kFloat32);
        b.AddOutput("k0", { 1, S, H, D }, core::dtype::kFloat32);
        b.AddOutput("v0", { 1, S, H, D }, core::dtype::kFloat32);
        auto & sp = b.AddNode("sp", "Split", { "qkv_t" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });

        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 1u);
    }
}

TEST(AttentionLayout, SharedInputTransposeAcrossQkvRewritesWithoutDoubleErase) {
    constexpr int64_t B = 1, H = 3, S = 5, D = 8;

    // 1. Q and K directly share the exact same 4D Transpose([0,2,1,3]) input.
    {
        SpineGraphTestBuilder b("shared_qk_transpose_4d");
        b.AddInput("qk", { B, S, H, D }, core::dtype::kFloat32);
        b.AddInput("v", { B, S, H, D }, core::dtype::kFloat32);
        b.AddTensor("qk4", { B, H, S, D }, core::dtype::kFloat32);
        b.AddTensor("v4", { B, H, S, D }, core::dtype::kFloat32);
        b.AddNode("t_qk", "Transpose", { "qk" }, { "qk4" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        b.AddNode("t_v", "Transpose", { "v" }, { "v4" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        b.AddTensor("ctx", { B, H, S, D }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "qk4", "qk4", "v4" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { B, S, H, D }, core::dtype::kFloat32);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ B, S, H * D }));
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.transpose").empty());
    }

    // 2. Q, K, and V all share the exact same Transpose([1,0,2]) -> Unsqueeze(0) chain.
    {
        SpineGraphTestBuilder b("shared_qkv_transpose_3d");
        b.AddInput("x", { S, H, D }, core::dtype::kFloat32);
        b.AddTensor("xt", { H, S, D }, core::dtype::kFloat32);
        b.AddTensor("x4", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddNode("t_x", "Transpose", { "x" }, { "xt" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        b.AddNode("u_x", "Unsqueeze", { "xt" }, { "x4" }).AddAttribute("axes", SpineDims{ 0 });
        b.AddTensor("ctx", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "x4", "x4", "x4" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { 1, S, H, D }, core::dtype::kFloat32);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, S, H * D }));
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.transpose").empty());
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.unsqueeze").empty());
    }

    // 3. Q and K share Transpose([1,0,2]) through distinct Unsqueeze(0) ops:
    //    fixpoint cleanup erases both Unsqueeze ops and then the shared Transpose.
    {
        SpineGraphTestBuilder b("shared_producer_separate_unsqueeze");
        b.AddInput("qk", { S, H, D }, core::dtype::kFloat32);
        b.AddInput("v", { S, H, D }, core::dtype::kFloat32);
        b.AddTensor("qkt", { H, S, D }, core::dtype::kFloat32);
        b.AddTensor("q4", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddTensor("k4", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddTensor("vt", { H, S, D }, core::dtype::kFloat32);
        b.AddTensor("v4", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddNode("t_qk", "Transpose", { "qk" }, { "qkt" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        b.AddNode("u_q", "Unsqueeze", { "qkt" }, { "q4" }).AddAttribute("axes", SpineDims{ 0 });
        b.AddNode("u_k", "Unsqueeze", { "qkt" }, { "k4" }).AddAttribute("axes", SpineDims{ 0 });
        b.AddNode("t_v", "Transpose", { "v" }, { "vt" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        b.AddNode("u_v", "Unsqueeze", { "vt" }, { "v4" }).AddAttribute("axes", SpineDims{ 0 });
        b.AddTensor("ctx", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { 1, S, H, D }, core::dtype::kFloat32);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, S, H * D }));
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.transpose").empty());
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.unsqueeze").empty());
    }
}

TEST(AttentionLayout, DirectNoTransposeQkvSplitAndIdentitySplitsAndPreTransposeKScale) {
    constexpr int64_t S = 5, H = 3, D = 10, Half = 5, C = H * D;
    namespace fe = cinn::tile_compiler;

    // Helper: build the exact Qwen3.5 / Qwen3-VL ViT attention block with:
    //   - Direct Reshape([S, 3, H, D]) -> Split(axis=1, [1, 1, 1]) (NO Transpose before Split)
    //   - Q/K branches: unit-axis Transpose([1,0,2,3]) -> Squeeze(0) -> RoPE
    //   - V branch: Squeeze(1)
    //   - Optional 1-output identity Splits (Split_1/2/3) before Attention
    //   - Mul_4 (Q scale) after Transpose, Mul_5 (K scale) BEFORE Transpose([0,2,3,1]) -> MatMul
    //   - Optional dynq DynamicQuantizeMatMul on QKV (per-channel weight scale + bias) and OutProj
    const auto build_real_vit_block = [&](DLDataType dtype, bool dynq, bool add_id_splits, bool double_k_scale) {
        SpineGraphTestBuilder b("real_vit_block");
        InitializerData       data;

        b.AddInput("x", { S, dynq ? C : 3 * C }, dtype);
        b.AddInitializer("cos", { S, 1, D }, dtype);
        b.AddInitializer("sin", { S, 1, D }, dtype);
        std::vector<float> cos_vals(S * D), sin_vals(S * D);
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t p = 0; p < Half; ++p) {
                cos_vals[s * D + p] = cos_vals[s * D + Half + p] = std::cos(static_cast<float>(s * Half + p) * 0.13f);
                sin_vals[s * D + p] = sin_vals[s * D + Half + p] = std::sin(static_cast<float>(s * Half + p) * 0.13f);
            }
        }
        data["cos"] = FloatBytes(dtype, cos_vals);
        data["sin"] = FloatBytes(dtype, sin_vals);

        b.AddInitializer("attn_scale", {}, dtype);
        data["attn_scale"] = FloatBytes(dtype, { 0.35f });
        if (double_k_scale) {
            b.AddInitializer("extra_k_scale", {}, dtype);
            data["extra_k_scale"] = FloatBytes(dtype, { 0.5f });
        }

        std::string qkv_name = "x";
        if (dynq) {
            b.AddInitializer("w_qkv", { C, 3 * C }, core::dtype::kInt8);
            b.AddInitializer("s_qkv", { 3 * C }, core::dtype::kFloat32);
            b.AddInitializer("z_qkv", { 3 * C }, core::dtype::kInt8);
            b.AddInitializer("b_qkv", { 3 * C }, core::dtype::kFloat32);
            data["w_qkv"] = Bytes(std::vector<int8_t>(C * 3 * C, 2));
            data["s_qkv"] = Bytes(std::vector<float>(3 * C, 0.02f));
            data["z_qkv"] = Bytes(std::vector<int8_t>(3 * C, 0));
            data["b_qkv"] = Bytes(std::vector<float>(3 * C, 0.1f));
            b.AddTensor("qkv", { S, 3 * C }, dtype);
            auto & qkv_mm =
                b.AddNode("qkv_mm", "DynamicQuantizeMatMul", { "x", "w_qkv", "s_qkv", "z_qkv", "b_qkv" }, { "qkv" });
            qkv_mm.OpDomain() = "com.microsoft";
            qkv_mm.SetSinceVersion(1);
            qkv_name = "qkv";
        }

        AddI64Init(b, data, "r_qkv", { S, 3, H, D });
        AddI64Init(b, data, "r_out", { S, C });
        b.AddTensor("qkv4", { S, 3, H, D }, dtype);
        b.AddNode("r1", "Reshape", { qkv_name, "r_qkv" }, { "qkv4" });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { S, 1, H, D }, dtype);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 1);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });

        // Q & K: unit-axis Transpose([1,0,2,3]) -> Squeeze(0) -> [S, H, D]
        for (const auto * n : { "q", "k" }) {
            b.AddTensor(std::string(n) + "0_t", { 1, S, H, D }, dtype);
            b.AddNode(std::string("tr_") + n + "0", "Transpose", { std::string(n) + "0" }, { std::string(n) + "0_t" })
                .AddAttribute("perm", SpineDims{ 1, 0, 2, 3 });
            b.AddTensor(n, { S, H, D }, dtype);
            b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0_t" }, { n })
                .AddAttribute("axes", SpineDims{ 0 });
        }
        // V: direct Squeeze(1) -> [S, H, D]
        b.AddTensor("v", { S, H, D }, dtype);
        b.AddNode("sq_v", "Squeeze", { "v0" }, { "v" }).AddAttribute("axes", SpineDims{ 1 });

        b.AddTensor("qr", { S, H, D }, dtype);
        b.AddTensor("kr", { S, H, D }, dtype);
        AddHalfRotateSubgraph(b, data, "q", "q", "cos", "sin", "qr", { S, H, D }, dtype, false, true, false);
        AddHalfRotateSubgraph(b, data, "k", "k", "cos", "sin", "kr", { S, H, D }, dtype, false, true, false);

        // Q -> Transpose([1,0,2]) -> Unsqueeze(0) -> [opt Split_1] -> Mul_4
        b.AddTensor("qt", { H, S, D }, dtype);
        b.AddNode("tr_q", "Transpose", { "qr" }, { "qt" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        b.AddTensor("qu", { 1, H, S, D }, dtype);
        b.AddNode("unsq_q", "Unsqueeze", { "qt" }, { "qu" }).AddAttribute("axes", SpineDims{ 0 });
        std::string q_pre_mul = "qu";
        if (add_id_splits) {
            b.AddTensor("q_id", { 1, H, S, D }, dtype);
            auto & s1 = b.AddNode("split_1", "Split", { "qu" }, { "q_id" });
            s1.AddAttribute("axis", 2);
            s1.AddAttribute("split", SpineDims{ S });
            q_pre_mul = "q_id";
        }
        b.AddTensor("q_scaled", { 1, H, S, D }, dtype);
        b.AddNode("mul_4", "Mul", { q_pre_mul, "attn_scale" }, { "q_scaled" });

        // K -> Unsqueeze(0) -> [opt Split_2] -> Mul_5 -> Transpose([0,2,3,1]) -> [opt extra Mul]
        b.AddTensor("ku", { 1, S, H, D }, dtype);
        b.AddNode("unsq_k", "Unsqueeze", { "kr" }, { "ku" }).AddAttribute("axes", SpineDims{ 0 });
        std::string k_pre_mul = "ku";
        if (add_id_splits) {
            b.AddTensor("k_id", { 1, S, H, D }, dtype);
            auto & s2 = b.AddNode("split_2", "Split", { "ku" }, { "k_id" });
            s2.AddAttribute("axis", 1);
            s2.AddAttribute("split", SpineDims{ S });
            k_pre_mul = "k_id";
        }
        b.AddTensor("k_scaled", { 1, S, H, D }, dtype);
        b.AddNode("mul_5", "Mul", { k_pre_mul, "attn_scale" }, { "k_scaled" });
        b.AddTensor("kt", { 1, H, D, S }, dtype);
        b.AddNode("tr_k", "Transpose", { "k_scaled" }, { "kt" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
        std::string k_mm_in = "kt";
        if (double_k_scale) {
            b.AddTensor("kt2", { 1, H, D, S }, dtype);
            b.AddNode("mul_k_extra", "Mul", { "kt", "extra_k_scale" }, { "kt2" });
            k_mm_in = "kt2";
        }

        // V -> Transpose([1,0,2]) -> Unsqueeze(0) -> [opt Split_3]
        b.AddTensor("vt", { H, S, D }, dtype);
        b.AddNode("tr_v", "Transpose", { "v" }, { "vt" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        b.AddTensor("vu", { 1, H, S, D }, dtype);
        b.AddNode("unsq_v", "Unsqueeze", { "vt" }, { "vu" }).AddAttribute("axes", SpineDims{ 0 });
        std::string v_mm_in = "vu";
        if (add_id_splits) {
            b.AddTensor("v_id", { 1, H, S, D }, dtype);
            auto & s3 = b.AddNode("split_3", "Split", { "vu" }, { "v_id" });
            s3.AddAttribute("axis", 2);
            s3.AddAttribute("split", SpineDims{ S });
            v_mm_in = "v_id";
        }

        // Core MatMul -> Softmax -> MatMul -> Transpose([0,2,1,3]) -> Reshape([S, C])
        b.AddTensor("scores", { 1, H, S, S }, dtype);
        b.AddNode("qk_mm", "MatMul", { "q_scaled", k_mm_in }, { "scores" });
        b.AddTensor("probs", { 1, H, S, S }, dtype);
        b.AddNode("sm", "Softmax", { "scores" }, { "probs" }).AddAttribute("axis", -1);
        b.AddTensor("ctx", { 1, H, S, D }, dtype);
        b.AddNode("pv_mm", "MatMul", { "probs", v_mm_in }, { "ctx" });
        b.AddTensor("ctx_t", { 1, S, H, D }, dtype);
        b.AddNode("tr_out", "Transpose", { "ctx" }, { "ctx_t" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        if (dynq) {
            b.AddTensor("ctx_2d", { S, C }, dtype);
            b.AddNode("out_r", "Reshape", { "ctx_t", "r_out" }, { "ctx_2d" });
            b.AddInitializer("w_out", { C, C }, core::dtype::kInt8);
            b.AddInitializer("s_out", { C }, core::dtype::kFloat32);
            b.AddInitializer("z_out", { C }, core::dtype::kInt8);
            b.AddInitializer("b_out", { C }, core::dtype::kFloat32);
            data["w_out"] = Bytes(std::vector<int8_t>(C * C, 1));
            data["s_out"] = Bytes(std::vector<float>(C, 0.02f));
            data["z_out"] = Bytes(std::vector<int8_t>(C, 0));
            data["b_out"] = Bytes(std::vector<float>(C, 0.05f));
            b.AddOutput("y", { S, C }, dtype);
            auto & out_mm =
                b.AddNode("out_mm", "DynamicQuantizeMatMul", { "ctx_2d", "w_out", "s_out", "z_out", "b_out" }, { "y" });
            out_mm.OpDomain() = "com.microsoft";
            out_mm.SetSinceVersion(1);
        } else {
            b.AddOutput("y", { S, C }, dtype);
            b.AddNode("out_r", "Reshape", { "ctx_t", "r_out" }, { "y" });
        }

        return std::pair{ b.Build(), std::move(data) };
    };

    // 1. Qwen3.5 FP16 block with direct Split(axis=1) + 1-output Split_1/2/3 + pre-transpose Mul_5:
    //    all Transposes, all 1-output Splits, and Mul_4/Mul_5 disappear cleanly.
    {
        auto [graph, data] = build_real_vit_block(core::dtype::kFloat16, /*dynq=*/false, /*add_id_splits=*/true,
                                                  /*double_k_scale=*/false);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        EXPECT_TRUE(FindOps(*ir.program, "pd_op.transpose").empty());
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.multiply").empty());
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(splits[0]->num_results(), 3u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 1);
        EXPECT_EQ(pir::ValueDims(splits[0]->result(0)), (SpineDims{ S, C }));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.rotary_embedding").size(), 2u);
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, S, C }));
        EXPECT_NEAR(attns[0]->attribute<pir::FloatAttribute>("q_scale").data(), 0.35f, 1e-3f);
        EXPECT_NEAR(attns[0]->attribute<pir::FloatAttribute>("k_scale").data(), 0.35f, 1e-3f);
    }

    // 2. Qwen3-VL 30B dynq block with direct Split(axis=1) + RoPE + pre-transpose Mul_5:
    //    Stage 1/2 (semantic-equivalent) fuse RoPE and eliminate all head Transposes into rank-3
    //    zero-copy QKV + Attention; Stage 3 (precision policy) keeps Mul_5 and FP32 RoPE in FP32
    //    ahead of Cast(F32->F16) (no pre-scale/pre-RoPE overflow), lowers Attention to FP16, and
    //    feeds OutProj DQL directly in FP16 with zero F16->F32 Cast!
    {
        auto [graph, data] = build_real_vit_block(core::dtype::kFloat32, /*dynq=*/true, /*add_id_splits=*/false,
                                                  /*double_k_scale=*/false);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        EXPECT_TRUE(FindOps(*ir.program, "pd_op.transpose").empty());
        // Pre-transpose FP32 Mul_5 stays in FP32 before Cast(F32->F16) — never hoisted across scale.
        const auto muls = FindOps(*ir.program, "pd_op.multiply");
        ASSERT_EQ(muls.size(), 1u);
        EXPECT_TRUE(pir::ValueDtype(muls[0]->result(0)).isa<pir::Float32Type>());
        const auto matmuls = FindOps(*ir.program, "pd_op.matmul");
        ASSERT_EQ(matmuls.size(), 2u);
        EXPECT_EQ(matmuls[0]->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        EXPECT_TRUE(pir::ValueDtype(matmuls[0]->result(0)).isa<pir::Float32Type>());
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 1);
        EXPECT_TRUE(pir::ValueDtype(splits[0]->result(0)).isa<pir::Float32Type>());
        const auto ropes = FindOps(*ir.program, "pd_op.rotary_embedding");
        ASSERT_EQ(ropes.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(ropes[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(ropes[1]->result(0)).isa<pir::Float32Type>());
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, S, C }));
        EXPECT_TRUE(pir::ValueDtype(attns[0]->result(0)).isa<pir::Float16Type>());
        EXPECT_FLOAT_EQ(attns[0]->attribute<pir::FloatAttribute>("q_scale").data(), 0.35f);
        const auto k_attr = attns[0]->attribute("k_scale");
        EXPECT_TRUE(!k_attr || k_attr.dyn_cast<pir::FloatAttribute>().data() == 1.0f);
        const auto dqls = FindOps(*ir.program, "pd_op.dynamic_quantize_linear");
        ASSERT_EQ(dqls.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(dqls[1]->operand_source(0)).isa<pir::Float16Type>());
        // All remaining casts are F32->F16 inputs into Attention; ZERO F16->F32 casts remain.
        const auto casts = FindOps(*ir.program, "pd_op.cast");
        EXPECT_EQ(casts.size(), 3u);
        for (auto * c : casts) {
            EXPECT_TRUE(pir::ValueDtype(c->result(0)).isa<pir::Float16Type>());
        }
    }

    // 3. Single-rounding guard: two sequential scalar scales on K must NOT merge into one k_scale!
    {
        auto [graph, data] = build_real_vit_block(core::dtype::kFloat32, /*dynq=*/false, /*add_id_splits=*/false,
                                                  /*double_k_scale=*/true);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(0));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        // Only the inner post-transpose scale (0.5) was absorbed; pre-transpose Mul_5 (0.35) remains intact.
        EXPECT_FLOAT_EQ(attns[0]->attribute<pir::FloatAttribute>("k_scale").data(), 0.5f);
        EXPECT_EQ(FindOps(*ir.program, "pd_op.multiply").size(), 1u);
    }
}

// =============================================================================
// Increment 3: AttentionPrecisionPass FP16 Boundary Expansion (Default dynq)
// =============================================================================

// Helper to build a DynamicQuantizeMatMul-based QKV -> Split -> [optional RoPE] -> Attention -> OutProj block.
std::pair<std::unique_ptr<framework::SpineGraph>, InitializerData> BuildDynqVitBlock(float qkv_weight_scale,
                                                                                     bool  expose_v_fp32,
                                                                                     bool  extra_split_sibling,
                                                                                     bool  implicit_out_dql,
                                                                                     bool  expose_attn_out_fp32,
                                                                                     bool  with_rope = false) {
    constexpr int64_t     S = 5, H = 3, D = 10, Half = 5, C = H * D;
    const int64_t         qkv_out_dim = extra_split_sibling ? 4 * C : 3 * C;
    SpineGraphTestBuilder b("dynq_vit_block");
    InitializerData       data;

    b.AddInput("x", { S, C }, core::dtype::kFloat32);
    b.AddInitializer("w_qkv", { C, qkv_out_dim }, core::dtype::kInt8);
    b.AddInitializer("s_qkv", {}, core::dtype::kFloat32);
    b.AddInitializer("z_qkv", {}, core::dtype::kInt8);
    b.AddInitializer("b_qkv", { qkv_out_dim }, core::dtype::kFloat32);
    data["w_qkv"] = Bytes(std::vector<int8_t>(C * qkv_out_dim, 2));
    data["s_qkv"] = Bytes<float>({ qkv_weight_scale });
    data["z_qkv"] = Bytes<int8_t>({ 0 });
    data["b_qkv"] = Bytes(std::vector<float>(qkv_out_dim, 0.1f));

    if (with_rope) {
        b.AddInitializer("cos", { 1, S, Half }, core::dtype::kFloat32);
        b.AddInitializer("sin", { 1, S, Half }, core::dtype::kFloat32);
        data["cos"] = Bytes(std::vector<float>(S * Half, 0.8f));
        data["sin"] = Bytes(std::vector<float>(S * Half, 0.6f));
    }

    b.AddInitializer("w_out", { C, C }, core::dtype::kInt8);
    b.AddInitializer("s_out", {}, core::dtype::kFloat32);
    b.AddInitializer("z_out", {}, core::dtype::kInt8);
    data["w_out"] = Bytes(std::vector<int8_t>(C * C, 1));
    data["s_out"] = Bytes<float>({ 0.02f });
    data["z_out"] = Bytes<int8_t>({ 0 });

    b.AddTensor("qkv", { S, qkv_out_dim }, core::dtype::kFloat32);
    auto & dqmm_qkv =
        b.AddNode("qkv_mm", "DynamicQuantizeMatMul", { "x", "w_qkv", "s_qkv", "z_qkv", "b_qkv" }, { "qkv" });
    dqmm_qkv.OpDomain() = "com.microsoft";
    dqmm_qkv.SetSinceVersion(1);

    std::vector<std::string> split_outs{ "q", "k", "v" };
    SpineDims                split_secs{ C, C, C };
    if (extra_split_sibling) {
        split_outs.push_back("extra");
        split_secs.push_back(C);
    }
    for (const auto & name : split_outs) {
        b.AddTensor(name, { S, C }, core::dtype::kFloat32);
    }
    auto & sp = b.AddNode("sp", "Split", { "qkv" }, split_outs);
    sp.AddAttribute("axis", 1);
    sp.AddAttribute("split", split_secs);

    AddI64Init(b, data, "shape_3d", { 1, S, C });
    AddI64Init(b, data, "shape_2d", { S, C });
    for (const auto * n : { "q", "k", "v" }) {
        b.AddTensor(std::string(n) + "3", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode(std::string("r_") + n, "Reshape", { n, "shape_3d" }, { std::string(n) + "3" });
    }
    std::string attn_q = "q3", attn_k = "k3";
    if (with_rope) {
        b.AddTensor("qr", { 1, S, C }, core::dtype::kFloat32);
        b.AddTensor("kr", { 1, S, C }, core::dtype::kFloat32);
        auto & rq = b.AddNode("rope_q", "RotaryEmbedding", { "q3", "cos", "sin" }, { "qr" });
        rq.SetSinceVersion(23);
        rq.AddAttribute("num_heads", static_cast<int>(H));
        rq.AddAttribute("interleaved", 0);
        rq.AddAttribute("rotary_embedding_dim", static_cast<int>(D));
        auto & rk = b.AddNode("rope_k", "RotaryEmbedding", { "k3", "cos", "sin" }, { "kr" });
        rk.SetSinceVersion(23);
        rk.AddAttribute("num_heads", static_cast<int>(H));
        rk.AddAttribute("interleaved", 0);
        rk.AddAttribute("rotary_embedding_dim", static_cast<int>(D));
        attn_q = "qr";
        attn_k = "kr";
    }

    b.AddTensor("ctx", { 1, S, C }, core::dtype::kFloat32);
    b.AddNode("attn", "Attention", { attn_q, attn_k, "v3" }, { "ctx" })
        .AddAttribute("q_num_heads", static_cast<int>(H));
    b.AddTensor("ctx2d", { S, C }, core::dtype::kFloat32);
    b.AddNode("r_ctx", "Reshape", { "ctx", "shape_2d" }, { "ctx2d" });

    b.AddOutput("y", { S, C }, core::dtype::kFloat32);
    if (implicit_out_dql) {
        // Weight-only DQ MatMul: ExtendedQdqFusionPass inserts DynamicQuantizeLinear AFTER AttentionPrecisionPass.
        b.AddTensor("w_out_f32", { C, C }, core::dtype::kFloat32);
        b.AddNode("w_out_dq", "DequantizeLinear", { "w_out", "s_out", "z_out" }, { "w_out_f32" });
        b.AddNode("out_mm", "MatMul", { "ctx2d", "w_out_f32" }, { "y" });
    } else {
        auto & dqmm_out = b.AddNode("out_mm", "DynamicQuantizeMatMul", { "ctx2d", "w_out", "s_out", "z_out" }, { "y" });
        dqmm_out.OpDomain() = "com.microsoft";
        dqmm_out.SetSinceVersion(1);
    }

    if (expose_v_fp32) {
        b.AddOutput("v_obs", { S, C }, core::dtype::kFloat32);
        b.AddNode("v_neg", "Neg", { "v" }, { "v_obs" });
    }
    if (extra_split_sibling) {
        b.MarkOutput("extra");
    }
    if (expose_attn_out_fp32) {
        b.AddOutput("ctx_obs", { S, C }, core::dtype::kFloat32);
        b.AddNode("ctx_neg", "Neg", { "ctx2d" }, { "ctx_obs" });
    }
    return { b.Build(), std::move(data) };
}

TEST(AttentionPrecisionFp16Region, DefaultDynqAbsorbsQkvCastAndFeedsFp16Dql) {
    namespace fe = cinn::tile_compiler;

    // 1. Explicit DynamicQuantizeMatMul on QKV -> Split -> Attention -> OutProj (no intervening RoPE/Mul):
    //    - qkv MatMul becomes INT8 -> FP16 (bit-equivalent epilogue narrowing, zero cast!)
    //    - Split, Attention, Reshape are all FP16
    //    - OutProj DQL receives FP16 directly with (I8, F32, I8) outputs and ZERO Casts anywhere!
    {
        auto [graph, data] = BuildDynqVitBlock(/*qkv_weight_scale=*/0.02f, false, false, false, false, false);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        const auto matmuls = FindOps(*ir.program, "pd_op.matmul");
        ASSERT_EQ(matmuls.size(), 2u);
        EXPECT_EQ(matmuls[0]->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        EXPECT_TRUE(pir::ValueDtype(matmuls[0]->result(0)).isa<pir::Float16Type>());
        EXPECT_EQ(matmuls[1]->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        EXPECT_TRUE(pir::ValueDtype(matmuls[1]->result(0)).isa<pir::Float32Type>());

        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_TRUE(pir::ValueDtype(attns[0]->result(0)).isa<pir::Float16Type>());

        // Zero Cast ops remain in the entire bit-equivalent QKV->Split->Attention->DQL block!
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.cast").empty());

        const auto dqls = FindOps(*ir.program, "pd_op.dynamic_quantize_linear");
        ASSERT_EQ(dqls.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(dqls[0]->operand_source(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(dqls[1]->operand_source(0)).isa<pir::Float16Type>());
        EXPECT_TRUE(pir::ValueDtype(dqls[1]->result(0)).isa<pir::Int8Type>());
        EXPECT_TRUE(pir::ValueDtype(dqls[1]->result(1)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(dqls[1]->result(2)).isa<pir::Int8Type>());
    }

    // 2. Implicit DQL created by ExtendedQdqFusionPass on OutProj is also cleaned to FP16 input!
    {
        auto [graph, data] =
            BuildDynqVitBlock(/*qkv_weight_scale=*/0.02f, false, false, /*implicit_out_dql=*/true, false, false);
        auto ir = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        const auto dqls = FindOps(*ir.program, "pd_op.dynamic_quantize_linear");
        ASSERT_EQ(dqls.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(dqls[1]->operand_source(0)).isa<pir::Float16Type>());
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.cast").empty());
    }

    // 3. Deferred-scale guard: huge weight scale forces split=true in TryBindRealMatmul;
    //    qkv INT8 MatMul MUST keep FP32 output -> FP32 Multiply -> FP32 Add -> Cast(F16)!
    {
        auto [graph, data] = BuildDynqVitBlock(/*qkv_weight_scale=*/1e10f, false, false, false, false, false);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        const auto matmuls = FindOps(*ir.program, "pd_op.matmul");
        ASSERT_EQ(matmuls.size(), 2u);
        EXPECT_EQ(matmuls[0]->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        EXPECT_TRUE(pir::ValueDtype(matmuls[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_EQ(FindOps(*ir.program, "pd_op.multiply").size(), 1u);
        EXPECT_EQ(FindOps(*ir.program, "pd_op.add").size(), 1u);
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.attention")[0]->result(0)).isa<pir::Float16Type>());
    }

    // 4. FP32 RotaryEmbedding guard: when RoPE sits on Q/K after QKV Split, Cast(F32->F16)
    //    must NOT hoist ahead of RoPE (prevents e.g. x=100000, cos=0.5, sin=0 from overflowing
    //    to Inf before rotation). RoPE & QKV stay FP32; Attention is FP16; OutProj DQL stays FP16.
    {
        auto [graph, data] = BuildDynqVitBlock(/*qkv_weight_scale=*/0.02f, false, false, false, false, true);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        const auto matmuls = FindOps(*ir.program, "pd_op.matmul");
        ASSERT_EQ(matmuls.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(matmuls[0]->result(0)).isa<pir::Float32Type>());
        const auto ropes = FindOps(*ir.program, "pd_op.rotary_embedding");
        ASSERT_EQ(ropes.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(ropes[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(ropes[1]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.attention")[0]->result(0)).isa<pir::Float16Type>());
        const auto dqls = FindOps(*ir.program, "pd_op.dynamic_quantize_linear");
        ASSERT_EQ(dqls.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(dqls[1]->operand_source(0)).isa<pir::Float16Type>());
        // All casts are F32->F16 after RoPE/Split; zero F16->F32 casts remain.
        for (auto * c : FindOps(*ir.program, "pd_op.cast")) {
            EXPECT_TRUE(pir::ValueDtype(c->result(0)).isa<pir::Float16Type>());
        }
    }
}

TEST(AttentionPrecisionFp16Region, AlreadyBoundInt8MatmulIntegerNarrowsDirectly) {
    constexpr int64_t S = 4, H = 2, D = 8, C = H * D;
    namespace fe = cinn::tile_compiler;

    SpineGraphTestBuilder b("matmul_int_qkv_attn");
    InitializerData       data;
    b.AddInput("x", { S, C }, core::dtype::kFloat32);
    b.AddTensor("xq", { S, C }, core::dtype::kUInt8);
    b.AddTensor("xs", {}, core::dtype::kFloat32);
    b.AddTensor("xz", {}, core::dtype::kUInt8);
    b.AddNode("dql_in", "DynamicQuantizeLinear", { "x" }, { "xq", "xs", "xz" }).SetSinceVersion(11);

    b.AddInitializer("w_qkv", { C, 3 * C }, core::dtype::kInt8);
    b.AddInitializer("ws_qkv", {}, core::dtype::kFloat32);
    b.AddInitializer("wz_qkv", {}, core::dtype::kInt8);
    data["w_qkv"]  = Bytes(std::vector<int8_t>(C * 3 * C, 1));
    data["ws_qkv"] = Bytes<float>({ 0.02f });
    data["wz_qkv"] = Bytes<int8_t>({ 0 });

    b.AddTensor("dot", { S, 3 * C }, core::dtype::kInt32);
    b.AddTensor("dot_f32", { S, 3 * C }, core::dtype::kFloat32);
    b.AddTensor("comb_s", {}, core::dtype::kFloat32);
    b.AddTensor("qkv", { S, 3 * C }, core::dtype::kFloat32);
    b.AddNode("mmi", "MatMulInteger", { "xq", "w_qkv", "xz", "wz_qkv" }, { "dot" }).SetSinceVersion(10);
    b.AddNode("dot_cast", "Cast", { "dot" }, { "dot_f32" }).AddAttribute("to", 1);  // FLOAT32
    b.AddNode("mul_s", "Mul", { "xs", "ws_qkv" }, { "comb_s" });
    b.AddNode("mul_dot", "Mul", { "dot_f32", "comb_s" }, { "qkv" });

    for (const auto * n : { "q", "k", "v" }) {
        b.AddTensor(n, { S, C }, core::dtype::kFloat32);
    }
    auto & sp = b.AddNode("sp", "Split", { "qkv" }, { "q", "k", "v" });
    sp.AddAttribute("axis", 1);
    sp.AddAttribute("split", SpineDims{ C, C, C });
    AddI64Init(b, data, "s3", { 1, S, C });
    for (const auto * n : { "q", "k", "v" }) {
        b.AddTensor(std::string(n) + "3", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode(std::string("r_") + n, "Reshape", { n, "s3" }, { std::string(n) + "3" });
    }
    b.AddOutput("y", { 1, S, C }, core::dtype::kFloat32);
    b.AddNode("attn", "Attention", { "q3", "k3", "v3" }, { "y" }).AddAttribute("q_num_heads", static_cast<int>(H));

    auto graph = b.Build();
    auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
    ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

    const auto matmuls = FindOps(*ir.program, "pd_op.matmul");
    ASSERT_EQ(matmuls.size(), 1u);
    EXPECT_EQ(matmuls[0]->attribute<pir::StrAttribute>("precision").AsString(), "int8");
    EXPECT_TRUE(pir::ValueDtype(matmuls[0]->result(0)).isa<pir::Float16Type>());
    EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.split")[0]->result(0)).isa<pir::Float16Type>());
}

TEST(AttentionPrecisionFp16Region, GuardsRejectExternalObserversAndHonorCapabilities) {
    namespace fe = cinn::tile_compiler;

    // 1. External FP32 observer on Split sibling `v` rejects upstream region expansion.
    {
        auto [graph, data] = BuildDynqVitBlock(0.02f, /*expose_v_fp32=*/true, false, false, false, false);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        const auto matmuls = FindOps(*ir.program, "pd_op.matmul");
        ASSERT_EQ(matmuls.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(matmuls[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.split")[0]->result(0)).isa<pir::Float32Type>());
        // Attention itself still runs in FP16 and feeds FP16 DQL downstream.
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.attention")[0]->result(0)).isa<pir::Float16Type>());
    }

    // 2. Extra 4th Split sibling rejects upstream region expansion.
    {
        auto [graph, data] = BuildDynqVitBlock(0.02f, false, /*extra_split_sibling=*/true, false, false, false);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.matmul")[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.split")[0]->result(0)).isa<pir::Float32Type>());
    }

    // 3. External FP32 observer on Attention output keeps F16->F32 Cast!
    {
        auto [graph, data] = BuildDynqVitBlock(0.02f, false, false, false, /*expose_attn_out_fp32=*/true, false);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        const auto dqls = FindOps(*ir.program, "pd_op.dynamic_quantize_linear");
        ASSERT_EQ(dqls.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(dqls[1]->operand_source(0)).isa<pir::Float32Type>());
    }

    // 4. Policy off (dense_accuracy_level=0) leaves everything FP32.
    {
        auto [graph, data] = BuildDynqVitBlock(0.02f, false, false, false, false, false);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(0));
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.attention")[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.matmul")[0]->result(0)).isa<pir::Float32Type>());
    }

    // 5. Tile capability (TileFrontendOptions(1)) does NOT expand Default-only QKV/DQL FP16 region.
    {
        auto [graph, data] = BuildDynqVitBlock(0.02f, false, false, false, false, false);
        auto ir            = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::TileFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.attention")[0]->result(0)).isa<pir::Float16Type>());
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.matmul")[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.split")[0]->result(0)).isa<pir::Float32Type>());
        const auto dqls = FindOps(*ir.program, "pd_op.dynamic_quantize_linear");
        ASSERT_EQ(dqls.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(dqls[1]->operand_source(0)).isa<pir::Float32Type>());
    }
}

TEST(AttentionPrecisionFp16Region, ExternalFp32ScaleBeforeUnmaskedAttentionStaysBeforeHalfCast) {
    constexpr int64_t S = 4, H = 2, D = 8, Half = 4, C = H * D;
    namespace fe = cinn::tile_compiler;

    // 1. Standalone 3-input FP32 Attention with external V = input * 1e-5:
    //    Neither AttentionFusionPass nor AttentionPrecisionPass may move Cast(F32->F16)
    //    ahead of Mul(1e-5) (which would turn V=100000 into Inf before scaling).
    {
        SpineGraphTestBuilder b("ext_fp32_scale_v");
        InitializerData       data;
        b.AddInput("q", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddInput("k", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddInput("v", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddInitializer("v_scale", {}, core::dtype::kFloat32);
        data["v_scale"] = Bytes<float>({ 1e-5f });
        b.AddTensor("v_scaled", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddNode("v_mul", "Mul", { "v", "v_scale" }, { "v_scaled" });
        b.AddOutput("y", { 1, H, S, D }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "q", "k", "v_scaled" }, { "y" })
            .AddAttribute("q_num_heads", static_cast<int>(H));

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        const auto muls = FindOps(*ir.program, "pd_op.multiply");
        ASSERT_EQ(muls.size(), 1u);
        EXPECT_TRUE(pir::ValueDtype(muls[0]->result(0)).isa<pir::Float32Type>());
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_TRUE(pir::ValueDtype(attns[0]->result(0)).isa<pir::Float16Type>());
        const auto v_attr = attns[0]->attribute("v_scale");
        EXPECT_TRUE(!v_attr || v_attr.dyn_cast<pir::FloatAttribute>().data() == 1.0f);
        // The Cast(F32->F16) on V must consume the FP32 Mul output, never the raw V input.
        auto * v_cast = attns[0]->operand_source(2).defining_op();
        ASSERT_NE(v_cast, nullptr);
        EXPECT_EQ(v_cast->name(), "pd_op.cast");
        EXPECT_EQ(v_cast->operand_source(0), muls[0]->result(0));
    }

    // 2. Mixed graph: Q and K have FP32 RoPE, V has Mul(1e-5). Neither RoPE nor
    //    Mul(1e-5) may be crossed by Cast(F32->F16) — preventing pre-RoPE (100000 * 0.5)
    //    and pre-scale (100000 * 1e-5) overflow to Inf!
    {
        SpineGraphTestBuilder b("mixed_rope_ext_v_scale");
        InitializerData       data;
        b.AddInput("q", { 1, S, C }, core::dtype::kFloat32);
        b.AddInput("k", { 1, S, C }, core::dtype::kFloat32);
        b.AddInput("v", { 1, S, C }, core::dtype::kFloat32);
        b.AddInitializer("cos", { 1, S, Half }, core::dtype::kFloat32);
        b.AddInitializer("sin", { 1, S, Half }, core::dtype::kFloat32);
        b.AddInitializer("v_scale", {}, core::dtype::kFloat32);
        data["cos"]     = Bytes(std::vector<float>(S * Half, 0.5f));
        data["sin"]     = Bytes(std::vector<float>(S * Half, 0.0f));
        data["v_scale"] = Bytes<float>({ 1e-5f });

        b.AddTensor("qr", { 1, S, C }, core::dtype::kFloat32);
        b.AddTensor("kr", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode("rq", "RotaryEmbedding", { "q", "cos", "sin" }, { "qr" })
            .AddAttribute("num_heads", static_cast<int>(H));
        b.AddNode("rk", "RotaryEmbedding", { "k", "cos", "sin" }, { "kr" })
            .AddAttribute("num_heads", static_cast<int>(H));
        b.AddTensor("v_scaled", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode("v_mul", "Mul", { "v", "v_scale" }, { "v_scaled" });
        b.AddOutput("y", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "qr", "kr", "v_scaled" }, { "y" })
            .AddAttribute("q_num_heads", static_cast<int>(H));

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        const auto ropes = FindOps(*ir.program, "pd_op.rotary_embedding");
        ASSERT_EQ(ropes.size(), 2u);
        EXPECT_TRUE(pir::ValueDtype(ropes[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(ropes[1]->result(0)).isa<pir::Float32Type>());

        const auto muls = FindOps(*ir.program, "pd_op.multiply");
        ASSERT_EQ(muls.size(), 1u);
        EXPECT_TRUE(pir::ValueDtype(muls[0]->result(0)).isa<pir::Float32Type>());
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        const auto v_attr = attns[0]->attribute("v_scale");
        EXPECT_TRUE(!v_attr || v_attr.dyn_cast<pir::FloatAttribute>().data() == 1.0f);
        auto * v_cast = attns[0]->operand_source(2).defining_op();
        ASSERT_NE(v_cast, nullptr);
        EXPECT_EQ(v_cast->name(), "pd_op.cast");
        EXPECT_EQ(v_cast->operand_source(0), muls[0]->result(0));
    }

    // 3. Separate FP32 MatMul producer -> Mul(1e-5) -> Attention:
    //    MatMul outputting 100000 followed by * 1e-5 MUST scale in FP32 before Cast(F16)!
    {
        SpineGraphTestBuilder b("fp32_mm_v_scale");
        InitializerData       data;
        b.AddInput("x", { 1, S, C }, core::dtype::kFloat32);
        b.AddInitializer("wq", { C, C }, core::dtype::kFloat32);
        b.AddInitializer("wk", { C, C }, core::dtype::kFloat32);
        b.AddInitializer("wv", { C, C }, core::dtype::kFloat32);
        b.AddInitializer("v_scale", {}, core::dtype::kFloat32);
        data["wq"]      = Bytes(std::vector<float>(C * C, 0.1f));
        data["wk"]      = Bytes(std::vector<float>(C * C, 0.1f));
        data["wv"]      = Bytes(std::vector<float>(C * C, 1000.0f));
        data["v_scale"] = Bytes<float>({ 1e-5f });
        b.AddTensor("q", { 1, S, C }, core::dtype::kFloat32);
        b.AddTensor("k", { 1, S, C }, core::dtype::kFloat32);
        b.AddTensor("v", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode("mm_q", "MatMul", { "x", "wq" }, { "q" });
        b.AddNode("mm_k", "MatMul", { "x", "wk" }, { "k" });
        b.AddNode("mm_v", "MatMul", { "x", "wv" }, { "v" });
        b.AddTensor("v_scaled", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode("v_mul", "Mul", { "v", "v_scale" }, { "v_scaled" });
        b.AddOutput("y", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "q", "k", "v_scaled" }, { "y" })
            .AddAttribute("q_num_heads", static_cast<int>(H));

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        const auto muls = FindOps(*ir.program, "pd_op.multiply");
        ASSERT_EQ(muls.size(), 1u);
        EXPECT_TRUE(pir::ValueDtype(muls[0]->result(0)).isa<pir::Float32Type>());
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        const auto v_attr = attns[0]->attribute("v_scale");
        EXPECT_TRUE(!v_attr || v_attr.dyn_cast<pir::FloatAttribute>().data() == 1.0f);
        auto * v_cast = attns[0]->operand_source(2).defining_op();
        ASSERT_NE(v_cast, nullptr);
        EXPECT_EQ(v_cast->name(), "pd_op.cast");
        EXPECT_EQ(v_cast->operand_source(0), muls[0]->result(0));
    }

    // 4. Shared QKV MatMul (both FP32 MatMul and Bound INT8 DQMM) -> Split -> V * 1e-5 -> Attention:
    //    NEVER narrow QKV MatMul or hoist Cast(F16) ahead of Split / Mul(1e-5)!
    for (const bool bound_int8 : { false, true }) {
        SCOPED_TRACE(bound_int8 ? "shared_qkv_bound_int8_v_scale" : "shared_qkv_fp32_v_scale");
        SpineGraphTestBuilder b("shared_qkv_v_scale");
        InitializerData       data;
        b.AddInput("x", { S, C }, core::dtype::kFloat32);
        b.AddTensor("qkv", { S, 3 * C }, core::dtype::kFloat32);
        if (bound_int8) {
            b.AddInitializer("w_qkv", { C, 3 * C }, core::dtype::kInt8);
            b.AddInitializer("s_qkv", {}, core::dtype::kFloat32);
            b.AddInitializer("z_qkv", {}, core::dtype::kInt8);
            data["w_qkv"] = Bytes(std::vector<int8_t>(C * 3 * C, 2));
            data["s_qkv"] = Bytes<float>({ 0.05f });
            data["z_qkv"] = Bytes<int8_t>({ 0 });
            auto & mm     = b.AddNode("qkv_mm", "DynamicQuantizeMatMul", { "x", "w_qkv", "s_qkv", "z_qkv" }, { "qkv" });
            mm.OpDomain() = "com.microsoft";
            mm.SetSinceVersion(1);
        } else {
            b.AddInitializer("w_qkv", { C, 3 * C }, core::dtype::kFloat32);
            data["w_qkv"] = Bytes(std::vector<float>(C * 3 * C, 1000.0f));
            b.AddNode("qkv_mm", "MatMul", { "x", "w_qkv" }, { "qkv" });
        }
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(n, { S, C }, core::dtype::kFloat32);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv" }, { "q", "k", "v" });
        sp.AddAttribute("axis", 1);
        sp.AddAttribute("split", SpineDims{ C, C, C });
        AddI64Init(b, data, "s3", { 1, S, C });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(std::string(n) + "3", { 1, S, C }, core::dtype::kFloat32);
            b.AddNode(std::string("r_") + n, "Reshape", { n, "s3" }, { std::string(n) + "3" });
        }
        b.AddInitializer("v_scale", {}, core::dtype::kFloat32);
        data["v_scale"] = Bytes<float>({ 1e-5f });
        b.AddTensor("v_scaled", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode("v_mul", "Mul", { "v3", "v_scale" }, { "v_scaled" });
        b.AddOutput("y", { 1, S, C }, core::dtype::kFloat32);
        b.AddNode("attn", "Attention", { "q3", "k3", "v_scaled" }, { "y" })
            .AddAttribute("q_num_heads", static_cast<int>(H));

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.matmul")[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(FindOps(*ir.program, "pd_op.split")[0]->result(0)).isa<pir::Float32Type>());
        const auto muls = FindOps(*ir.program, "pd_op.multiply");
        ASSERT_EQ(muls.size(), 1u);
        EXPECT_TRUE(pir::ValueDtype(muls[0]->result(0)).isa<pir::Float32Type>());
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        const auto v_attr = attns[0]->attribute("v_scale");
        EXPECT_TRUE(!v_attr || v_attr.dyn_cast<pir::FloatAttribute>().data() == 1.0f);
        auto * v_cast = attns[0]->operand_source(2).defining_op();
        ASSERT_NE(v_cast, nullptr);
        EXPECT_EQ(v_cast->name(), "pd_op.cast");
        EXPECT_EQ(v_cast->operand_source(0), muls[0]->result(0));
    }
}

TEST(AttentionLayoutCanonicalization, EarlyIdentityCleanPreservesDirectExternalPortCopies) {
    namespace fe = cinn::tile_compiler;

    // 1. Degenerate graph: input -> single-input Concat -> output must retain a
    //    materialized pd_op.copy through both Tile and Default frontend pipelines.
    for (const bool is_tile : { true, false }) {
        SCOPED_TRACE(is_tile ? "tile_single_concat" : "default_single_concat");
        SpineGraphTestBuilder b("single_concat_passthrough");
        b.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        b.AddNode("c", "Concat", { "x" }, { "y" }).AddAttribute("axis", 0);

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        fe::RunPassesFrontendCommon(ir, is_tile ? fe::TileFrontendOptions(1) : fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.concat").empty());
        EXPECT_EQ(FindOps(*ir.program, "pd_op.copy").size(), 1u);
        ASSERT_EQ(ir.outputs.size(), 1u);
        ASSERT_NE(ir.outputs[0].defining_op(), nullptr);
        EXPECT_EQ(ir.outputs[0].defining_op()->name(), "pd_op.copy");
    }

    // 2. Degenerate graph: input -> 1-output Split -> output also retains pd_op.copy.
    for (const bool is_tile : { true, false }) {
        SCOPED_TRACE(is_tile ? "tile_single_split" : "default_single_split");
        SpineGraphTestBuilder b("single_split_passthrough");
        b.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        auto & sp = b.AddNode("s", "Split", { "x" }, { "y" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", SpineDims{ 2 });

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        fe::RunPassesFrontendCommon(ir, is_tile ? fe::TileFrontendOptions(1) : fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_TRUE(FindOps(*ir.program, "pd_op.split").empty());
        EXPECT_EQ(FindOps(*ir.program, "pd_op.copy").size(), 1u);
    }
}

TEST(AttentionLayoutCanonicalization, FormBQkvSplitNegativeGuardsRejectRuntimeShapeSharedAndNonUnitTranspose) {
    constexpr int64_t S = 5, H = 3, D = 8, C = H * D;

    // 1. Runtime shape-tensor Reshape rejection: [-1, 3*C] -> Reshape(runtime_shape) -> Split(axis=1).
    {
        SpineGraphTestBuilder b("form_b_runtime_shape");
        b.AddInput("qkv", { -1, 3 * C }, core::dtype::kFloat16);
        b.AddInput("r4_rt", { 4 }, core::dtype::kInt64);
        b.AddTensor("qkv4", { -1, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("r", "Reshape", { "qkv", "r4_rt" }, { "qkv4" });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { -1, 1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 1);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddOutput(n, { -1, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n })
                .AddAttribute("axes", SpineDims{ 1 });
        }

        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());

        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        // Runtime shape tensor is unproven: must stay axis=1 on rank-4 tensor.
        EXPECT_EQ(pir::ValueDims(splits[0]->result(0)).size(), 4u);
    }

    // 2. Shared/exported Reshape or exported Split branch rejects Form B rewrite.
    for (const bool export_reshape : { true, false }) {
        SCOPED_TRACE(export_reshape ? "exported_reshape" : "exported_split_branch");
        SpineGraphTestBuilder b("form_b_shared");
        InitializerData       data;
        b.AddInput("qkv", { S, 3 * C }, core::dtype::kFloat16);
        AddI64Init(b, data, "r4", { S, 3, H, D });
        b.AddTensor("qkv4", { S, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("r", "Reshape", { "qkv", "r4" }, { "qkv4" });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { S, 1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 1);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddOutput(n, { S, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n })
                .AddAttribute("axes", SpineDims{ 1 });
        }
        if (export_reshape) {
            b.MarkOutput("qkv4");
        } else {
            b.MarkOutput("q0");
        }

        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());

        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::ValueDims(splits[0]->result(0)), (SpineDims{ S, 1, H, D }));
    }

    // 3. Non-unit-axis Transpose after Form B Split (e.g. [S, 1, H, D] -> [H, 1, S, D])
    //    must NOT be folded as a unit-axis-only view: the Transpose stays intact!
    {
        SpineGraphTestBuilder b("form_b_nonunit_transpose");
        InitializerData       data;
        b.AddInput("qkv", { S, 3 * C }, core::dtype::kFloat16);
        AddI64Init(b, data, "r4", { S, 3, H, D });
        b.AddTensor("qkv4", { S, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("r", "Reshape", { "qkv", "r4" }, { "qkv4" });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { S, 1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 1);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        // Q swaps non-unit axes S(0) and H(2): MUST remain a Transpose!
        b.AddTensor("q_tr", { H, 1, S, D }, core::dtype::kFloat16);
        b.AddNode("tr_q", "Transpose", { "q0" }, { "q_tr" }).AddAttribute("perm", SpineDims{ 2, 1, 0, 3 });
        b.AddOutput("q", { H, S, D }, core::dtype::kFloat16);
        b.AddNode("sq_q", "Squeeze", { "q_tr" }, { "q" }).AddAttribute("axes", SpineDims{ 1 });
        for (const auto * n : { "k", "v" }) {
            b.AddOutput(n, { S, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n })
                .AddAttribute("axes", SpineDims{ 1 });
        }

        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());

        const auto transposes = FindOps(*ir.program, "pd_op.transpose");
        ASSERT_EQ(transposes.size(), 1u);
        EXPECT_EQ(pir::ValueDims(transposes[0]->result(0)), (SpineDims{ H, 1, S, D }));
    }
}

TEST(AttentionLayoutDynamic, QwenFormBSplitAnd4dTo3dAttentionEliminateTransposes) {
    constexpr int64_t H = 4, D = 8, Half = 4, C = H * D;
    namespace fe = cinn::tile_compiler;

    // Mirrors dynamic Qwen3.5 ViT block (unfused runtime-cos/sin RoPE + Form B QKV Split + 4D Attention):
    //   [-1, 3*C] -> Reshape([-1, 3, H, D]) -> Split(axis=1, [1,1,1]) -> Reshape([-1, H, D])
    //   Q/K: dynamic RoPE with runtime cos/sin [-1, 1, D] -> Transpose([1,0,2]) -> Reshape([1, H, -1, D])
    //   V: Transpose([1,0,2]) -> Reshape([1, H, -1, D])
    //   Attention(4D) -> Transpose([0,2,1,3]) -> Reshape([-1, C])
    SpineGraphTestBuilder b("qwen_dynamic_block");
    InitializerData       data;
    b.AddInput("qkv", { -1, 3 * C }, core::dtype::kFloat16);
    b.AddInput("cos", { -1, 1, D }, core::dtype::kFloat16);
    b.AddInput("sin", { -1, 1, D }, core::dtype::kFloat16);
    AddI64Init(b, data, "r_qkv", { -1, 3, H, D });
    AddI64Init(b, data, "r_3d", { -1, H, D });
    AddI64Init(b, data, "r_4d", { 1, H, -1, D });
    AddI64Init(b, data, "r_out", { -1, C });

    b.AddTensor("qkv4", { -1, 3, H, D }, core::dtype::kFloat16);
    b.AddNode("r1", "Reshape", { "qkv", "r_qkv" }, { "qkv4" });
    for (const auto * n : { "q0", "k0", "v0" }) {
        b.AddTensor(n, { -1, 1, H, D }, core::dtype::kFloat16);
    }
    auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
    sp.AddAttribute("axis", 1);
    sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
    for (const auto * n : { "q", "k", "v" }) {
        b.AddTensor(n, { -1, H, D }, core::dtype::kFloat16);
        b.AddNode(std::string("r_") + n, "Reshape", { std::string(n) + "0", "r_3d" }, { n });
    }
    // Dynamic half-rotate RoPE on Q and K with runtime cos/sin (remains unfused).
    for (const auto * pfx : { "q", "k" }) {
        const std::string p(pfx);
        b.AddTensor(p + "_lo", { -1, H, Half }, core::dtype::kFloat16);
        b.AddTensor(p + "_hi", { -1, H, Half }, core::dtype::kFloat16);
        auto & rsp = b.AddNode(p + "_sp", "Split", { p }, { p + "_lo", p + "_hi" });
        rsp.AddAttribute("axis", 2);
        rsp.AddAttribute("split", SpineDims{ Half, Half });
        b.AddTensor(p + "_nhi", { -1, H, Half }, core::dtype::kFloat16);
        b.AddNode(p + "_neg", "Neg", { p + "_hi" }, { p + "_nhi" });
        b.AddTensor(p + "_rot", { -1, H, D }, core::dtype::kFloat16);
        b.AddNode(p + "_cat", "Concat", { p + "_nhi", p + "_lo" }, { p + "_rot" }).AddAttribute("axis", 2);
        b.AddTensor(p + "_mc", { -1, H, D }, core::dtype::kFloat16);
        b.AddTensor(p + "_ms", { -1, H, D }, core::dtype::kFloat16);
        b.AddNode(p + "_mulc", "Mul", { p, "cos" }, { p + "_mc" });
        b.AddNode(p + "_muls", "Mul", { p + "_rot", "sin" }, { p + "_ms" });
        b.AddTensor(p + "r", { -1, H, D }, core::dtype::kFloat16);
        b.AddNode(p + "_add", "Add", { p + "_mc", p + "_ms" }, { p + "r" });
    }

    for (const auto & [src, dst] : std::vector<std::pair<std::string, std::string>>{
             { "qr", "q4" },
             { "kr", "k4" },
             { "v",  "v4" }
    }) {
        b.AddTensor(dst + "_t", { H, -1, D }, core::dtype::kFloat16);
        b.AddNode(dst + "_t", "Transpose", { src }, { dst + "_t" }).AddAttribute("perm", SpineDims{ 1, 0, 2 });
        b.AddTensor(dst, { 1, H, -1, D }, core::dtype::kFloat16);
        b.AddNode(dst, "Reshape", { dst + "_t", "r_4d" }, { dst });
    }
    b.AddTensor("ctx", { 1, H, -1, D }, core::dtype::kFloat16);
    b.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" }).AddAttribute("q_num_heads", static_cast<int>(H));
    b.AddTensor("ctx_t", { 1, -1, H, D }, core::dtype::kFloat16);
    b.AddNode("ctx_t", "Transpose", { "ctx" }, { "ctx_t" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
    b.AddOutput("y", { -1, C }, core::dtype::kFloat16);
    b.AddNode("out_r", "Reshape", { "ctx_t", "r_out" }, { "y" });

    auto graph = b.Build();
    auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
    ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

    // All 4 Attention head transposes are eliminated!
    EXPECT_TRUE(FindOps(*ir.program, "pd_op.transpose").empty());
    // Attention is lowered to rank-3 [1, -1, C].
    const auto attns = FindOps(*ir.program, "pd_op.attention");
    ASSERT_EQ(attns.size(), 1u);
    EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, -1, C }));
    // QKV Split is rewritten to last-axis Split(axis=1, [C, C, C]) on [-1, 3*C].
    const auto       splits    = FindOps(*ir.program, "pd_op.split");
    pir::Operation * qkv_split = nullptr;
    for (auto * s : splits) {
        if (s->num_results() == 3) {
            qkv_split = s;
        }
    }
    ASSERT_NE(qkv_split, nullptr);
    EXPECT_EQ(pir::IntAttr(qkv_split, "axis"), 1);
    EXPECT_EQ(pir::ValueDims(qkv_split->result(0)), (SpineDims{ -1, C }));
}

TEST(AttentionLayoutDynamic, MiniCpmGlobalWindowAndDualDynamicDimsRewriteTo3D) {
    constexpr int64_t H = 4, D = 8, C = H * D;
    namespace fe = cinn::tile_compiler;

    // 1. Dynamic S (B=1, S=-1), Dynamic B (B=-1, S=4), and Dual Dynamic (B=-1, S=-1).
    for (const auto & [B, S] : std::vector<std::pair<int64_t, int64_t>>{
             { 1,  -1 },
             { -1, 4  },
             { -1, -1 }
    }) {
        SCOPED_TRACE("B=" + std::to_string(B) + "_S=" + std::to_string(S));
        SpineGraphTestBuilder b("dynamic_4d_to_3d");
        b.AddInput("q", { B, S, H, D }, core::dtype::kFloat16);
        b.AddInput("k", { B, S, H, D }, core::dtype::kFloat16);
        b.AddInput("v", { B, S, H, D }, core::dtype::kFloat16);
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(std::string(n) + "4", { B, H, S, D }, core::dtype::kFloat16);
            b.AddNode(std::string("t_") + n, "Transpose", { n }, { std::string(n) + "4" })
                .AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        }
        b.AddTensor("ctx", { B, H, S, D }, core::dtype::kFloat16);
        b.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { B, S, H, D }, core::dtype::kFloat16);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        EXPECT_TRUE(FindOps(*ir.program, "pd_op.transpose").empty());
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ B, S, C }));
        // Verify emitted reshapes have at most one -1 (dual dynamic uses 0-copy).
        for (auto * r : FindOps(*ir.program, "pd_op.reshape")) {
            const auto shape = pir::ReadIntegerArrayAttr(r->attribute("shape"));
            ASSERT_TRUE(shape.has_value());
            const auto neg1_count = std::count(shape->begin(), shape->end(), int64_t(-1));
            EXPECT_LE(neg1_count, 1);
        }
    }

    // 2. Dynamic Form A QKV Split with dual dynamic prefix [-1, -1, 3*C] -> [0, 0, H, D]
    //    (using Squeeze(axis=0) after Transpose([2,0,1,3,4]) -> Split(axis=0)).
    {
        SpineGraphTestBuilder b("dual_dyn_form_a_qkv");
        InitializerData       data;
        b.AddInput("qkv", { -1, -1, 3 * C }, core::dtype::kFloat16);
        AddI64Init(b, data, "r5", { 0, 0, 3, H, D });
        b.AddTensor("qkv5", { -1, -1, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("r1", "Reshape", { "qkv", "r5" }, { "qkv5" });
        b.AddTensor("qkv_t", { 3, -1, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("t1", "Transpose", { "qkv5" }, { "qkv_t" }).AddAttribute("perm", SpineDims{ 2, 0, 1, 3, 4 });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { 1, -1, -1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv_t" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddOutput(n, { -1, -1, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n })
                .AddAttribute("axes", SpineDims{ 0 });
        }

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));

        EXPECT_TRUE(FindOps(*ir.program, "pd_op.transpose").empty());
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 2);
        EXPECT_EQ(pir::ValueDims(splits[0]->result(0)), (SpineDims{ -1, -1, C }));
    }
}

TEST(AttentionLayoutDynamic, NegativeGuardsRejectUnprovenMaskedPitchedAndUnrepresentableDynamicShapes) {
    constexpr int64_t H = 2, D = 4, C = H * D;
    namespace fe = cinn::tile_compiler;

    // 1. Dynamic masked 4-input Attention stays rank-4.
    {
        SpineGraphTestBuilder b("dyn_masked_reject");
        b.AddInput("q", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddInput("k", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddInput("v", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddInput("mask", { 1, 1, -1, -1 }, core::dtype::kFloat16);
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(std::string(n) + "4", { 1, H, -1, D }, core::dtype::kFloat16);
            b.AddNode(std::string("t_") + n, "Transpose", { n }, { std::string(n) + "4" })
                .AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        }
        b.AddTensor("ctx", { 1, H, -1, D }, core::dtype::kFloat16);
        b.AddNode("attn", "Attention", { "q4", "k4", "v4", "mask" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, H, -1, D }));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 4u);
    }

    // 2. Dynamic pitched last-axis Split ([-1, H, 3*D] -> Split(axis=2, [D,D,D]))
    //    must NOT rewrite Attention 4D->3D (would break zero-copy split aliasing).
    {
        SpineGraphTestBuilder b("dyn_pitched_split_reject");
        b.AddInput("qkv", { -1, H, 3 * D }, core::dtype::kFloat16);
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(n, { -1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv" }, { "q", "k", "v" });
        sp.AddAttribute("axis", 2);
        sp.AddAttribute("split", SpineDims{ D, D, D });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(std::string(n) + "t", { H, -1, D }, core::dtype::kFloat16);
            b.AddNode(std::string("t_") + n, "Transpose", { n }, { std::string(n) + "t" })
                .AddAttribute("perm", SpineDims{ 1, 0, 2 });
            b.AddTensor(std::string(n) + "4", { 1, H, -1, D }, core::dtype::kFloat16);
            b.AddNode(std::string("u_") + n, "Unsqueeze", { std::string(n) + "t" }, { std::string(n) + "4" })
                .AddAttribute("axes", SpineDims{ 0 });
        }
        b.AddTensor("ctx", { 1, H, -1, D }, core::dtype::kFloat16);
        b.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, H, -1, D }));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 4u);
    }

    // 3. Genuinely unrepresentable dual-dynamic Form A Split:
    //    branch reshapes [1, B, S, H, D] -> [2, B, S, H/2, D] via [2, 0, 0, H/2, D].
    //    From new last-axis Split [B, S, C], non-unit leading 2 shifts BOTH dynamic
    //    axes (B, S) out of alignment and cannot be stripped as a unit axis -> must
    //    decline cleanly without mutating IR.
    {
        SpineGraphTestBuilder b("dual_dyn_unrepresentable_form_a");
        InitializerData       data;
        b.AddInput("qkv", { -1, -1, 3 * C }, core::dtype::kFloat16);
        AddI64Init(b, data, "r5", { 0, 0, 3, H, D });
        AddI64Init(b, data, "r_nonunit_shift", { 2, 0, 0, H / 2, D });
        b.AddTensor("qkv5", { -1, -1, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("r1", "Reshape", { "qkv", "r5" }, { "qkv5" });
        b.AddTensor("qkv_t", { 3, -1, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("t1", "Transpose", { "qkv5" }, { "qkv_t" }).AddAttribute("perm", SpineDims{ 2, 0, 1, 3, 4 });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { 1, -1, -1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv_t" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(std::string(n) + "1", { 2, -1, -1, H / 2, D }, core::dtype::kFloat16);
            b.AddNode(std::string("rb_") + n, "Reshape", { std::string(n) + "0", "r_nonunit_shift" },
                      { std::string(n) + "1" });
            b.AddOutput(n, { 2, -1, -1, H / 2, D }, core::dtype::kFloat16);
            b.AddNode(std::string("neg_") + n, "Neg", { std::string(n) + "1" }, { n });
        }

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir, fe::DefaultFrontendOptions(1));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 1u);
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 0);
    }

    // 4. Dynamic 4D Attention with runtime shape-tensor Reshape on input must stay rank-4
    //    (cannot drop runtime shape validation).
    {
        SpineGraphTestBuilder b("runtime_shape_dyn_attn");
        b.AddInput("q", { -1, H, D }, core::dtype::kFloat16);
        b.AddInput("k", { -1, H, D }, core::dtype::kFloat16);
        b.AddInput("v", { -1, H, D }, core::dtype::kFloat16);
        b.AddInput("rt_4d", { 4 }, core::dtype::kInt64);
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(std::string(n) + "t", { H, -1, D }, core::dtype::kFloat16);
            b.AddNode(std::string("t_") + n, "Transpose", { n }, { std::string(n) + "t" })
                .AddAttribute("perm", SpineDims{ 1, 0, 2 });
            b.AddTensor(std::string(n) + "4", { 1, H, -1, D }, core::dtype::kFloat16);
            b.AddNode(std::string("r_") + n, "Reshape", { std::string(n) + "t", "rt_4d" }, { std::string(n) + "4" });
        }
        b.AddTensor("ctx", { 1, H, -1, D }, core::dtype::kFloat16);
        b.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, H, -1, D }));
    }

    // 5. Dynamic empty-axes Squeeze on [-1, 1, H, D] must NOT be folded by Form B
    //    (at runtime the dynamic axis could equal 1 and also be squeezed).
    {
        SpineGraphTestBuilder b("dyn_empty_axes_squeeze_reject");
        InitializerData       data;
        b.AddInput("qkv", { -1, 3 * C }, core::dtype::kFloat16);
        AddI64Init(b, data, "r4", { -1, 3, H, D });
        b.AddTensor("qkv4", { -1, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("r", "Reshape", { "qkv", "r4" }, { "qkv4" });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { -1, 1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 1);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddOutput(n, { -1, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n });
        }

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        // Split rewrites to last-axis [-1, C] -> Reshape([-1, 1, H, D]), while empty-axes Squeeze stays intact!
        EXPECT_EQ(FindOps(*ir.program, "pd_op.squeeze").size(), 3u);
    }

    // 6. Branch Reshape that changes element count for any S > 0 (e.g. [1, S, H, D]
    //    -> Reshape([2, 0, H, D]) -> [2, S, H, D], valid only when S == 0) must NOT
    //    be rewritten into Reshape([2, -1, H, D]) which would silently accept S == 2.
    {
        SpineGraphTestBuilder b("dyn_qkv_branch_reshape_element_mismatch");
        InitializerData       data;
        b.AddInput("x", { -1, 3 * C }, core::dtype::kFloat16);
        AddI64Init(b, data, "s_r1", { 0, 3, H, D });
        AddI64Init(b, data, "s_bad", { 2, 0, H, D });
        b.AddTensor("r1", { -1, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("reshape1", "Reshape", { "x", "s_r1" }, { "r1" });
        b.AddTensor("tr", { 3, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("tr0", "Transpose", { "r1" }, { "tr" }).AddAttribute("perm", SpineDims{ 1, 0, 2, 3 });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { 1, -1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "tr" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddOutput(n, { 2, -1, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("r_") + n, "Reshape", { std::string(n) + "0", "s_bad" }, { n });
        }

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        // Must remain unrewritten (Split stays axis=0, Transpose preserved).
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 1u);
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 0);
    }
}

TEST(AttentionLayoutDynamic, GeneralizationGqaUnitShiftAndSymmetricInputReshape) {
    namespace fe = cinn::tile_compiler;

    // 1. Unequal packed GQA QKV in Form B with dual-dynamic [B, S]:
    //    [B, S, (Hq+2*Hkv)*D] -> Reshape([0,0,10,8]) -> Split(axis=2, [6,2,2])
    //    rewrites to last-axis Split(axis=2, [48, 16, 16]) + per-branch Reshape.
    {
        constexpr int64_t     Hq = 6, Hkv = 2, D = 8;
        SpineGraphTestBuilder b("dyn_form_b_gqa_unequal_split");
        InitializerData       data;
        b.AddInput("qkv", { -1, -1, (Hq + 2 * Hkv) * D }, core::dtype::kFloat16);
        AddI64Init(b, data, "r4", { 0, 0, Hq + 2 * Hkv, D });
        b.AddTensor("qkv4", { -1, -1, Hq + 2 * Hkv, D }, core::dtype::kFloat16);
        b.AddNode("r1", "Reshape", { "qkv", "r4" }, { "qkv4" });
        b.AddTensor("q0", { -1, -1, Hq, D }, core::dtype::kFloat16);
        b.AddTensor("k0", { -1, -1, Hkv, D }, core::dtype::kFloat16);
        b.AddTensor("v0", { -1, -1, Hkv, D }, core::dtype::kFloat16);
        auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 2);
        sp.AddAttribute("split", SpineDims{ Hq, Hkv, Hkv });
        b.AddOutput("q", { -1, -1, Hq, D }, core::dtype::kFloat16);
        b.AddOutput("k", { -1, -1, Hkv, D }, core::dtype::kFloat16);
        b.AddOutput("v", { -1, -1, Hkv, D }, core::dtype::kFloat16);
        b.AddNode("nq", "Neg", { "q0" }, { "q" });
        b.AddNode("nk", "Neg", { "k0" }, { "k" });
        b.AddNode("nv", "Neg", { "v0" }, { "v" });

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 2);
        EXPECT_EQ(pir::ValueDims(splits[0]->result(0)), (SpineDims{ -1, -1, Hq * D }));
        EXPECT_EQ(pir::ValueDims(splits[0]->result(1)), (SpineDims{ -1, -1, Hkv * D }));
        EXPECT_EQ(pir::ValueDims(splits[0]->result(2)), (SpineDims{ -1, -1, Hkv * D }));
    }

    // 2. Negative guard: Form A with unequal sections ([6, 2, 2]) MUST NOT rewrite
    //    (transposing section > 1 across dynamic [B, S] reorders elements).
    {
        constexpr int64_t     Hq = 6, Hkv = 2, D = 8;
        SpineGraphTestBuilder b("dyn_form_a_gqa_unequal_reject");
        InitializerData       data;
        b.AddInput("qkv", { -1, -1, (Hq + 2 * Hkv) * D }, core::dtype::kFloat16);
        AddI64Init(b, data, "r4", { 0, 0, Hq + 2 * Hkv, D });
        b.AddTensor("qkv4", { -1, -1, Hq + 2 * Hkv, D }, core::dtype::kFloat16);
        b.AddNode("r1", "Reshape", { "qkv", "r4" }, { "qkv4" });
        b.AddTensor("tr", { Hq + 2 * Hkv, -1, -1, D }, core::dtype::kFloat16);
        b.AddNode("t1", "Transpose", { "qkv4" }, { "tr" }).AddAttribute("perm", SpineDims{ 2, 0, 1, 3 });
        b.AddTensor("q0", { Hq, -1, -1, D }, core::dtype::kFloat16);
        b.AddTensor("k0", { Hkv, -1, -1, D }, core::dtype::kFloat16);
        b.AddTensor("v0", { Hkv, -1, -1, D }, core::dtype::kFloat16);
        auto & sp = b.AddNode("sp", "Split", { "tr" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", SpineDims{ Hq, Hkv, Hkv });
        b.AddOutput("q", { Hq, -1, -1, D }, core::dtype::kFloat16);
        b.AddOutput("k", { Hkv, -1, -1, D }, core::dtype::kFloat16);
        b.AddOutput("v", { Hkv, -1, -1, D }, core::dtype::kFloat16);
        b.AddNode("nq", "Neg", { "q0" }, { "q" });
        b.AddNode("nk", "Neg", { "k0" }, { "k" });
        b.AddNode("nv", "Neg", { "v0" }, { "v" });

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 1u);
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 0);
    }

    // 3. Unit-axis-shifted dual-dynamic Form A without Squeeze (shared consumers):
    //    [B, S, 3*H*D] -> ... -> Split(0) -> [1, B, S, H, D] (two consumers per branch)
    //    now rewrites via Split(last) -> Reshape([0,0,H,D]) -> Unsqueeze(0).
    {
        constexpr int64_t     H = 4, D = 8, C = H * D;
        SpineGraphTestBuilder b("dual_dyn_unit_shift_form_a");
        InitializerData       data;
        b.AddInput("qkv", { -1, -1, 3 * C }, core::dtype::kFloat16);
        AddI64Init(b, data, "r5", { 0, 0, 3, H, D });
        b.AddTensor("qkv5", { -1, -1, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("r1", "Reshape", { "qkv", "r5" }, { "qkv5" });
        b.AddTensor("qkv_t", { 3, -1, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("t1", "Transpose", { "qkv5" }, { "qkv_t" }).AddAttribute("perm", SpineDims{ 2, 0, 1, 3, 4 });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { 1, -1, -1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv_t" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddOutput(std::string(n) + "a", { 1, -1, -1, H, D }, core::dtype::kFloat16);
            b.AddOutput(std::string(n) + "b", { 1, -1, -1, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("neg_") + n, "Neg", { std::string(n) + "0" }, { std::string(n) + "a" });
            b.AddNode(std::string("relu_") + n, "Relu", { std::string(n) + "0" }, { std::string(n) + "b" });
        }

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 0u);
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 2);
        EXPECT_EQ(FindOps(*ir.program, "pd_op.unsqueeze").size(), 3u);
    }

    // 4. Symmetric Reshape([1, -1, H, D]) before 4D head transpose in dynamic Attention
    //    is stripped symmetrically with Unsqueeze(0) and lowered to rank-3 Attention.
    {
        constexpr int64_t     H = 4, D = 8;
        SpineGraphTestBuilder b("dyn_sym_reshape_before_head_tr");
        InitializerData       data;
        AddI64Init(b, data, "r4", { 1, -1, H, D });
        b.AddInput("q", { -1, H, D }, core::dtype::kFloat16);
        b.AddInput("k", { -1, H, D }, core::dtype::kFloat16);
        b.AddInput("v", { -1, H, D }, core::dtype::kFloat16);
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(std::string(n) + "4", { 1, -1, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("r_") + n, "Reshape", { n, "r4" }, { std::string(n) + "4" });
            b.AddTensor(std::string(n) + "t", { 1, H, -1, D }, core::dtype::kFloat16);
            b.AddNode(std::string("t_") + n, "Transpose", { std::string(n) + "4" }, { std::string(n) + "t" })
                .AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        }
        b.AddTensor("ctx", { 1, H, -1, D }, core::dtype::kFloat16);
        b.AddNode("attn", "Attention", { "qt", "kt", "vt" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 0u);
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, -1, H * D }));
    }

    // 5. Multi-unit-axis branch Squeeze ([1, S, 1, H, D] -> Squeeze([0, 2]) -> [S, H, D])
    //    is absorbed cleanly when all squeezed axes are statically 1.
    {
        constexpr int64_t     H = 4, D = 8, C = H * D;
        SpineGraphTestBuilder b("dyn_multi_unit_squeeze_branch");
        InitializerData       data;
        b.AddInput("x", { -1, 1, 3 * C }, core::dtype::kFloat16);
        AddI64Init(b, data, "r5", { 0, 1, 3, H, D });
        b.AddTensor("r1", { -1, 1, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("reshape1", "Reshape", { "x", "r5" }, { "r1" });
        b.AddTensor("tr", { 3, -1, 1, H, D }, core::dtype::kFloat16);
        b.AddNode("tr0", "Transpose", { "r1" }, { "tr" }).AddAttribute("perm", SpineDims{ 2, 0, 1, 3, 4 });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { 1, -1, 1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "tr" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddOutput(n, { -1, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n })
                .AddAttribute("axes", SpineDims{ 0, 2 });
        }

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 0u);
        EXPECT_EQ(FindOps(*ir.program, "pd_op.squeeze").size(), 0u);
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 2);
    }

    // 6. Full 3-stage LogicalViewPlan fallback (`Squeeze -> Reshape -> Unsqueeze`):
    //    x:[B, 1, S, 48] -> Reshape([B,1,S,3,2,8]) -> Transpose([3,0,1,2,4,5]) ->
    //    Split(0) -> shared branch [1, B, 1, S, 2, 8] must emit
    //    Split(axis=3) -> Squeeze([1]) -> Reshape([0,0,2,8]) -> Unsqueeze([0,2]).
    {
        constexpr int64_t     H = 2, D = 8, C = H * D;
        SpineGraphTestBuilder b("dyn_full_three_stage_view_fallback");
        InitializerData       data;
        b.AddInput("x", { -1, 1, -1, 3 * C }, core::dtype::kFloat16);
        AddI64Init(b, data, "r6", { 0, 1, 0, 3, H, D });
        b.AddTensor("r1", { -1, 1, -1, 3, H, D }, core::dtype::kFloat16);
        b.AddNode("reshape1", "Reshape", { "x", "r6" }, { "r1" });
        b.AddTensor("tr", { 3, -1, 1, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("tr0", "Transpose", { "r1" }, { "tr" }).AddAttribute("perm", SpineDims{ 3, 0, 1, 2, 4, 5 });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { 1, -1, 1, -1, H, D }, core::dtype::kFloat16);
        }
        auto & sp = b.AddNode("sp", "Split", { "tr" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", SpineDims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddOutput(std::string(n) + "a", { 1, -1, 1, -1, H, D }, core::dtype::kFloat16);
            b.AddOutput(std::string(n) + "b", { 1, -1, 1, -1, H, D }, core::dtype::kFloat16);
            b.AddNode(std::string("neg_") + n, "Neg", { std::string(n) + "0" }, { std::string(n) + "a" });
            b.AddNode(std::string("relu_") + n, "Relu", { std::string(n) + "0" }, { std::string(n) + "b" });
        }

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 0u);
        const auto splits = FindOps(*ir.program, "pd_op.split");
        ASSERT_EQ(splits.size(), 1u);
        EXPECT_EQ(pir::IntAttr(splits[0], "axis"), 3);
        const auto squeezes = FindOps(*ir.program, "pd_op.squeeze");
        ASSERT_EQ(squeezes.size(), 3u);
        for (auto * sq : squeezes) {
            EXPECT_EQ(pir::ValueDims(sq->result(0)), (SpineDims{ -1, -1, C }));
        }
        const auto reshapes = FindOps(*ir.program, "pd_op.reshape");
        ASSERT_EQ(reshapes.size(), 3u);
        for (auto * r : reshapes) {
            EXPECT_EQ(pir::ValueDims(r->result(0)), (SpineDims{ -1, -1, H, D }));
        }
        const auto unsqueezes = FindOps(*ir.program, "pd_op.unsqueeze");
        ASSERT_EQ(unsqueezes.size(), 3u);
        for (auto * unsq : unsqueezes) {
            EXPECT_EQ(pir::ValueDims(unsq->result(0)), (SpineDims{ 1, -1, 1, -1, H, D }));
        }
    }

    // 7. Pitched ancestor through axis-0 Split:
    //    Split(last, [8,8]) -> [4, S, 2, 8] -> Split(axis=0, [1,3]) -> [1, S, 2, 8]
    //    still carries row pitch 16 on H; Attention 4D->3D must NOT merge (H=2, D=8)
    //    into [1, S, 16] and break Split aliasing.
    {
        constexpr int64_t     H = 2, D = 8;
        SpineGraphTestBuilder b("dyn_pitched_through_axis0_split_attn_reject");
        b.AddInput("u", { 4, -1, H, 2 * D }, core::dtype::kFloat16);
        b.AddTensor("p0", { 4, -1, H, D }, core::dtype::kFloat16);
        b.AddTensor("p1", { 4, -1, H, D }, core::dtype::kFloat16);
        auto & sp_last = b.AddNode("sp_last", "Split", { "u" }, { "p0", "p1" });
        sp_last.AddAttribute("axis", 3);
        sp_last.AddAttribute("split", SpineDims{ D, D });
        b.AddTensor("q0", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddTensor("q1", { 3, -1, H, D }, core::dtype::kFloat16);
        auto & sp_ax0 = b.AddNode("sp_ax0", "Split", { "p0" }, { "q0", "q1" });
        sp_ax0.AddAttribute("axis", 0);
        sp_ax0.AddAttribute("split", SpineDims{ 1, 3 });
        b.AddInput("k_in", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddInput("v_in", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddTensor("qt", { 1, H, -1, D }, core::dtype::kFloat16);
        b.AddTensor("kt", { 1, H, -1, D }, core::dtype::kFloat16);
        b.AddTensor("vt", { 1, H, -1, D }, core::dtype::kFloat16);
        b.AddNode("tq", "Transpose", { "q0" }, { "qt" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        b.AddNode("tk", "Transpose", { "k_in" }, { "kt" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        b.AddNode("tv", "Transpose", { "v_in" }, { "vt" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });
        b.AddTensor("ctx", { 1, H, -1, D }, core::dtype::kFloat16);
        b.AddNode("attn", "Attention", { "qt", "kt", "vt" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddOutput("y", { 1, -1, H, D }, core::dtype::kFloat16);
        b.AddNode("out_t", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1, 3 });

        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph);
        RunPirPass(ir, pir::CreateAttentionLayoutPass());
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        const auto attns = FindOps(*ir.program, "pd_op.attention");
        ASSERT_EQ(attns.size(), 1u);
        EXPECT_EQ(pir::ValueDims(attns[0]->result(0)), (SpineDims{ 1, H, -1, D }));
        EXPECT_EQ(FindOps(*ir.program, "pd_op.transpose").size(), 4u);
    }
}

}  // namespace
}  // namespace spacemit::optimizer_test
