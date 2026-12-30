// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_propagate_pass.h"

namespace spacemit::optimizer_test {
namespace {

void ExpectEncoding(const OptimizedGraph & g, pir::Operation * op, size_t slot, float scale, int8_t zero) {
    ASSERT_TRUE(OptimizedGraph::OwnedByInit(op->operand_source(slot)));
    ASSERT_TRUE(OptimizedGraph::OwnedByInit(op->operand_source(slot + 1)));
    EXPECT_EQ(g.PreparedData(op->operand_source(slot)), (std::vector<double>{ scale }));
    EXPECT_EQ(g.PreparedData(op->operand_source(slot + 1)), (std::vector<double>{ double(zero) }));
}

OptimizedGraph QuantizedConvForProof(int64_t reduction, int8_t code, float scale, float bias) {
    SpineGraphTestBuilder b("conv_weight_proof");
    InitializerData       data;
    const SpineDims       x{ 1, 4, reduction / 4 }, w{ 2, reduction / 4, 4 }, y{ 1, 1, 2 };
    b.AddInput("x", x, core::dtype::kInt8);
    b.AddInitializer("w", w, core::dtype::kInt8);
    b.AddInitializer("b", { 2 }, core::dtype::kFloat32);
    data["w"] = Bytes(std::vector<int8_t>(2 * reduction, code));
    data["b"] = Bytes<float>({ bias, bias });
    AddEncoding(b, data, "x", 1.f, -128);
    AddEncoding(b, data, "w", scale, 0);
    AddEncoding(b, data, "y", 1.f, 0);
    b.AddTensor("dx", x, core::dtype::kFloat32);
    b.AddTensor("dw", w, core::dtype::kFloat32);
    b.AddTensor("out", y, core::dtype::kFloat32);
    b.AddOutput("y", y, core::dtype::kInt8);
    b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "dx" });
    b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "dw" });
    b.AddNode("conv", "Conv", { "dx", "dw", "b" }, { "out" }).OpDomain() = framework::kMSInternalNHWCDomain;
    b.AddNode("q", "QuantizeLinear", { "out", "y_scale", "y_zero" }, { "y" });
    return OptimizedGraph(b.Build(), data);
}

struct RealOutputConvGraph {
    SpineGraphTestBuilder builder{ "real_output_i8_conv" };
    InitializerData       data;
    SpineDims             in_s, out_s, w_s;
    std::string           algorithm, pack;

    RealOutputConvGraph(int rank, DLDataType dtype, int64_t groups = 1, bool per_ch = true) {
        in_s  = { 1 };
        out_s = { 1 };
        in_s.insert(in_s.end(), rank, 5);
        out_s.insert(out_s.end(), rank, 3);
        in_s.push_back(3 * groups);
        out_s.push_back(5 * groups);
        w_s = { 5 * groups, 3 };
        w_s.insert(w_s.end(), rank, 3);
        const auto caps = DefaultTestCapabilities();
        const bool dir  = (rank == 1 || rank == 2) &&
                         ((caps.HasIme2() && caps.VlenBits() == 1024) || (caps.HasIme1() && caps.VlenBits() == 256));
        algorithm = "pd_op.conv" + std::to_string(rank) + (dir ? "d_direct" : "d_im2col_mmt4d");
        pack      = "pd_op.conv" + std::to_string(rank) + (dir ? "d_direct_pack_weight" : "d_mmt4d_pack_weight");
        builder.AddInput("x", in_s, core::dtype::kInt8);
        builder.AddInitializer("w", w_s, core::dtype::kInt8);
        int64_t count = 1;
        for (auto e : w_s) {
            count *= e;
        }
        std::vector<int8_t> weight(count);
        for (size_t i = 0; i < weight.size(); ++i) {
            weight[i] = static_cast<int8_t>(int(i % 7) - 3);
        }
        data["w"] = Bytes(weight);
        AddEncoding(builder, data, "x", .25f, 3);
        const int64_t params = per_ch ? w_s[0] : 1;
        builder.AddInitializer("w_scale", { params }, core::dtype::kFloat32);
        builder.AddInitializer("w_zero", { params }, core::dtype::kInt8);
        std::vector<float> scales(params);
        for (size_t i = 0; i < scales.size(); ++i) {
            scales[i] = .125f * (1 + i % 4);
        }
        data["w_scale"] = Bytes(scales);
        data["w_zero"]  = Bytes(std::vector<int8_t>(params, 0));
        builder.AddTensor("xr", in_s, dtype);
        builder.AddTensor("wr", w_s, dtype);
        builder.AddOutput("y", out_s, dtype);
        builder.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xr" });
        builder.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wr" }).AddAttribute("axis", 0);
        builder.AddNode("conv", "Conv", { "xr", "wr" }, { "y" }).AddAttribute("group", int(groups));
    }
};

std::string SnapshotIr(const cinn::tile_compiler::SpineGraphImportResult & imported) {
    std::ostringstream text;
    imported.program->Print(text);
    return text.str();
}

}  // namespace

TEST(OptimizerQdq, WeightAccumulationProofAndHpFoldedBiasFallback) {
    // 1. Logical reduction proves safe <= limit without scanning; > limit caches signed stats and invalidates on update.
    {
        pir::TensorDataContext    constants;
        auto *                    ctx = pir::IrContext::Instance();
        pir::Program              program(ctx);
        constexpr int64_t         limit = INT32_MAX / 255 / 128;
        const std::vector<int8_t> worst((limit + 1) * 2, -128);
        const auto                weight = [&](int64_t k) {
            auto ty = pir::DenseTensorType::get(ctx, pir::Int8Type::get(ctx), common::make_ddim({ k, 2 }));
            return constants.RegisterBuffer(
                *program.block(), ty,
                pir::TensorDataContext::ByteView(reinterpret_cast<const uint8_t *>(worst.data()),
                                                                static_cast<size_t>(k * 2)));
        };
        const auto bounded = weight(limit);
        EXPECT_TRUE(pir::MatmulInt32AccumulationSafe(bounded, false, constants));
        EXPECT_FALSE(constants.FindInt8Statistics(bounded, 1));
        const auto dense = weight(limit + 1);
        EXPECT_FALSE(pir::MatmulInt32AccumulationSafe(dense, false, constants));
        ASSERT_TRUE(constants.FindInt8Statistics(dense, 1));
        constants.RemoveInitializer(dense);
        EXPECT_FALSE(constants.FindInt8Statistics(dense, 1));

        auto ty = pir::DenseTensorType::get(ctx, pir::Int8Type::get(ctx), common::make_ddim({ 2, limit + 1 }));
        std::vector<uint8_t> sparse(worst.size());
        sparse.back()  = 128;
        const auto rhs = constants.RegisterConstant(*program.block(), ty, std::move(sparse));
        EXPECT_TRUE(pir::MatmulInt32AccumulationSafe(rhs, true, constants));
        std::vector<uint8_t> repl(worst.size());
        std::fill(repl.begin() + limit + 1, repl.end(), 128);
        constants.ReplaceConstant(rhs, std::move(repl));
        EXPECT_FALSE(constants.FindInt8Statistics(rhs, 0));
        EXPECT_FALSE(pir::MatmulInt32AccumulationSafe(rhs, true, constants));
    }

    // 2. Sparse Conv retains requantization; dense overflow keeps explicit Q.
    for (const int8_t code : { 0, -128 }) {
        EXPECT_EQ(QuantizedConvForProof(2304, code, 64.f, 0.f).Forward("pd_op.quantize_linear").empty(), code == 0);
    }

    // 3. HP falls back to col_sum when folded bias overflows FP16 (aligned across K3/IME2 and K1/IME1).
    const auto caps = DefaultTestCapabilities();
    for (const int8_t code : { 0, 127 }) {
        auto       g = QuantizedConvForProof(1024, code, 1.f / 256.f, 10000.f);
        const bool hp =
            ((caps.HasIme2() && caps.VlenBits() == 1024) || (caps.HasIme1() && caps.VlenBits() == 256)) && code == 0;
        EXPECT_EQ(g.Prepared("pd_op.colsum_colscale_hp").size(), hp ? 1u : 0u);
        EXPECT_EQ(g.Prepared("pd_op.col_sum").size(), hp ? 0u : 1u);
    }
}

TEST(OptimizerQdq, TileSigmoidPreservesObservedFloatAndConcatEncoding) {
    enum class Use { Direct, Observed, Concat };
    for (auto use : { Use::Direct, Use::Observed, Use::Concat }) {
        SpineGraphTestBuilder b("qdq_sigmoid");
        InitializerData       data;
        AddEncoding(b, data, "a", .125f, 3);
        AddEncoding(b, data, "s", 1.f / 256, -128);
        b.AddInput("x", { 2, 3 }, core::dtype::kInt8);
        b.AddTensor("dx", { 2, 3 }, core::dtype::kFloat32);
        if (use == Use::Observed) {
            b.AddOutput("f", { 2, 3 }, core::dtype::kFloat32);
        } else {
            b.AddTensor("f", { 2, 3 }, core::dtype::kFloat32);
        }
        if (use == Use::Concat) {
            b.AddTensor("q", { 2, 3 }, core::dtype::kInt8);
            b.AddTensor("dq", { 2, 3 }, core::dtype::kFloat32);
            b.AddTensor("cat", { 2, 6 }, core::dtype::kFloat32);
            b.AddOutput("y", { 2, 6 }, core::dtype::kInt8);
        } else {
            b.AddOutput("q", { 2, 3 }, core::dtype::kInt8);
        }
        b.AddNode("decode", "DequantizeLinear", { "x", "a_scale", "a_zero" }, { "dx" });
        b.AddNode("sig", "Sigmoid", { "dx" }, { "f" });
        b.AddNode("encode", "QuantizeLinear", { "f", "s_scale", "s_zero" }, { "q" });
        if (use == Use::Concat) {
            b.AddNode("decode_sig", "DequantizeLinear", { "q", "s_scale", "s_zero" }, { "dq" });
            b.AddNode("concat", "Concat", { "dx", "dq" }, { "cat" }).AddAttribute("axis", 1);
            b.AddNode("out", "QuantizeLinear", { "cat", "a_scale", "a_zero" }, { "y" });
        }
        OptimizedGraph opt(b.Build(), data);
        const auto     sig = opt.Forward("pd_op.sigmoid");
        ASSERT_EQ(sig.size(), 1u);
        if (use == Use::Observed) {
            EXPECT_EQ(opt.imported.outputs[0], sig.front()->result(0));
            EXPECT_EQ(opt.Forward("pd_op.quantize_linear").size(), 1u);
            continue;
        }
        ASSERT_EQ(sig.front()->num_operands(), 5u);
        ExpectEncoding(opt, sig.front(), 1, .125f, 3);
        ExpectEncoding(opt, sig.front(), 3, 1.f / 256, -128);
        EXPECT_TRUE(opt.Forward("pd_op.quantize_linear").empty());
        EXPECT_EQ(opt.Forward("pd_op.requantize_linear").size(), use == Use::Concat ? 1u : 0u);
    }
}

TEST(OptimizerQdq, StaticInt8PointwiseChainedRequantAndOnnx23Precision) {
    // 1. Broadcast binary Add/Mul retain independent operand encodings in module_init.
    for (const auto * kind : { "Add", "Mul" }) {
        SpineGraphTestBuilder b("qdq_binary");
        InitializerData       data;
        b.AddInput("l", { 2, 3 }, core::dtype::kInt8);
        b.AddInput("r", { 1, 3 }, core::dtype::kInt8);
        AddEncoding(b, data, "l", .5f, 3);
        AddEncoding(b, data, "r", .25f, -2);
        AddEncoding(b, data, "o", .125f, 7);
        b.AddTensor("ld", { 2, 3 }, core::dtype::kFloat32);
        b.AddTensor("rd", { 1, 3 }, core::dtype::kFloat32);
        b.AddTensor("s", { 2, 3 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3 }, core::dtype::kInt8);
        b.AddNode("dl", "DequantizeLinear", { "l", "l_scale", "l_zero" }, { "ld" });
        b.AddNode("dr", "DequantizeLinear", { "r", "r_scale", "r_zero" }, { "rd" });
        b.AddNode("op", kind, { "ld", "rd" }, { "s" });
        b.AddNode("q", "QuantizeLinear", { "s", "o_scale", "o_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data);
        const auto     ops = opt.Forward(std::string_view(kind) == "Add" ? "pd_op.add" : "pd_op.multiply");
        ASSERT_EQ(ops.size(), 1u);
        auto * op = ops.front();
        EXPECT_EQ(op->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        ExpectEncoding(opt, op, 2, .5f, 3);
        ExpectEncoding(opt, op, 4, .25f, -2);
        ExpectEncoding(opt, op, 6, .125f, 7);
    }

    // 2. Chained QDQ folds identical encoding to identity, changed encoding to requantize_linear, preserves observed edges.
    {
        SpineGraphTestBuilder b("chained_requant");
        InitializerData       data;
        AddEncoding(b, data, "a", .25f, 0);
        AddEncoding(b, data, "b", .5f, 1);
        b.AddInput("x", { 2 }, core::dtype::kInt8);
        b.AddTensor("real", { 2 }, core::dtype::kFloat32);
        b.AddOutput("same", { 2 }, core::dtype::kInt8);
        b.AddOutput("changed", { 2 }, core::dtype::kInt8);
        b.AddOutput("obs", { 2 }, core::dtype::kFloat32);
        b.AddNode("dq", "DequantizeLinear", { "x", "a_scale", "a_zero" }, { "real" });
        b.AddNode("id", "QuantizeLinear", { "real", "a_scale", "a_zero" }, { "same" });
        b.AddNode("req", "QuantizeLinear", { "real", "b_scale", "b_zero" }, { "changed" });
        b.AddNode("obs", "DequantizeLinear", { "same", "a_scale", "a_zero" }, { "obs" });
        auto graph    = b.Build();
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(imported, pir::CreateQdqFusionPass());
        EXPECT_EQ(imported.outputs[0], imported.inputs[0]);
        EXPECT_EQ(imported.outputs[1].defining_op()->name(), "pd_op.requantize_linear");
        EXPECT_EQ(imported.outputs[2].defining_op()->operand_source(0), imported.inputs[0]);
    }

    // Explicit FP16 division survives strict binding and standalone Q.
    for (const auto & [tile, level] : {
             std::pair{ true,  1 },
             std::pair{ false, 0 },
             std::pair{ false, 1 }
    }) {
        SpineGraphTestBuilder b("qdq_f16_div");
        InitializerData       data;
        b.AddInput("x", { 2, 7 }, core::dtype::kInt8);
        b.AddTensor("xr", { 2, 7 }, core::dtype::kFloat32);
        b.AddTensor("r", { 2, 7 }, core::dtype::kFloat32);
        b.AddOutput("y", { 2, 7 }, core::dtype::kInt8);
        AddEncoding(b, data, "i", .125f, 0);
        AddEncoding(b, data, "o", .125f, 0);
        b.AddNode("dq", "DequantizeLinear", { "x", "i_scale", "i_zero" }, { "xr" });
        b.AddNode("relu", "Relu", { "xr" }, { "r" });
        auto & q = b.AddNode("q", "QuantizeLinear", { "r", "o_scale", "o_zero" }, { "y" });
        q.SetSinceVersion(23);
        q.AddAttribute("precision", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
        auto       graph = b.Build();
        auto       ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        const auto options =
            tile ? cinn::tile_compiler::TileFrontendOptions(level) : cinn::tile_compiler::DefaultFrontendOptions(level);
        cinn::tile_compiler::RunPassesFrontendCommon(ir, options);
        auto * out = ir.outputs[0].defining_op();
        ASSERT_NE(out, nullptr);
        EXPECT_EQ(out->name(), tile ? "pd_op.quantize_linear" : "pd_op.relu");
        ASSERT_EQ(out->HasAttribute("quantize_dtype"), tile || level == 0);
        if (tile || level == 0) {
            EXPECT_EQ(out->attribute<pir::StrAttribute>("quantize_dtype").AsString(), "float16");
        }
    }
}

TEST(OptimizerQdq, DenseAccuracyControlsOutputQuantization) {
    for (const std::string kind : { "Conv", "MatMul", "Add" }) {
        for (int level : { 0, 1 }) {
            SCOPED_TRACE(kind + std::to_string(level));
            SpineGraphTestBuilder b("explicit_division");
            InitializerData       data;
            const bool            conv = kind == "Conv";
            const SpineDims       x    = conv ? SpineDims{ 1, 3, 3, 4 } : SpineDims{ 3, 4 };
            const SpineDims       w    = conv ? SpineDims{ 4, 4, 1, 1 } : kind == "MatMul" ? SpineDims{ 4, 4 } : x;
            b.AddInput("x", x, core::dtype::kInt8);
            b.AddInitializer("w", w, core::dtype::kInt8);
            data["w"] = Bytes(std::vector<int8_t>(kind == "Add" ? 12 : 16, 2));
            AddEncoding(b, data, "x", .25f, -3);
            AddEncoding(b, data, "w", .125f, 0);
            AddEncoding(b, data, "y", .0625f, 5);
            b.AddTensor("dx", x, core::dtype::kFloat32);
            b.AddTensor("dw", w, core::dtype::kFloat32);
            b.AddTensor("out", x, core::dtype::kFloat32);
            b.AddOutput("y", x, core::dtype::kInt8);
            b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "dx" });
            b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "dw" });
            auto & op = b.AddNode("compute", kind, { "dx", "dw" }, { "out" });
            if (conv) {
                op.OpDomain() = framework::kMSInternalNHWCDomain;
            }
            b.AddNode("q", "QuantizeLinear", { "out", "y_scale", "y_zero" }, { "y" }).SetSinceVersion(23);
            auto graph = b.Build();
            auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
            cinn::tile_compiler::RunPassesFrontendCommon(ir, cinn::tile_compiler::DefaultFrontendOptions(level));
            auto * out = ir.outputs[0].defining_op();
            ASSERT_NE(out, nullptr);
            if (!level && kind != "Add") {
                EXPECT_EQ(out->name(), "pd_op.quantize_linear");
            } else {
                ASSERT_EQ(out->name(), conv ? "pd_op.conv2d" : kind == "MatMul" ? "pd_op.matmul" : "pd_op.add");
                EXPECT_EQ(out->attribute<pir::StrAttribute>("precision").AsString(), "int8");
                EXPECT_TRUE(
                    out->operand_source(0).type().dyn_cast<pir::DenseTensorType>().dtype().isa<pir::Int8Type>());
            }
            EXPECT_EQ(out->HasAttribute("quantize_dtype"), level == 0);
        }
    }
}

TEST(OptimizerQdq, ExplicitDivisionSurvivesRejectedBindings) {
    for (const std::string mode : { "runtime", "padded_k", "dynamic_k", "tiny_scale", "observed", "half" }) {
        SCOPED_TRACE(mode);
        SpineGraphTestBuilder b("runtime_requant");
        InitializerData       data;
        const int64_t         k     = mode == "padded_k" ? 32753 : mode == "dynamic_k" ? core::kSpineDynamicDim : 32752;
        const auto            dtype = mode == "half" ? core::dtype::kFloat16 : core::dtype::kFloat32;
        for (const std::string name : { "a", "b" }) {
            const SpineDims shape = name == "a" ? SpineDims{ 1, k } : SpineDims{ k, 1 };
            if (mode == "half" && name == "b") {
                // A runtime RHS already rejects half results independently of the new policy.
                b.AddInitializer(name, shape, core::dtype::kInt8);
                data[name] = Bytes(std::vector<int8_t>(k, 1));
            } else {
                b.AddInput(name, shape, core::dtype::kInt8);
            }
            AddEncoding(b, data, name, .25f, 0);
            b.AddTensor(name + "_real", shape, dtype);
            auto & dq = b.AddNode(name + "_dq", "DequantizeLinear", { name, name + "_scale", name + "_zero" },
                                  { name + "_real" });
            dq.SetSinceVersion(23);
            if (mode == "half") {
                dq.AddAttribute("output_dtype", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
            }
        }
        AddEncoding(b, data, "y", mode == "tiny_scale" ? std::numeric_limits<float>::denorm_min() : .5f, 0);
        b.AddOutput("y", { 1, 1 }, core::dtype::kInt8);
        if (mode == "observed") {
            b.AddOutput("dot", { 1, 1 }, dtype);
        } else {
            b.AddTensor("dot", { 1, 1 }, dtype);
        }
        b.AddNode("mm", "MatMul", { "a_real", "b_real" }, { "dot" });
        b.AddNode("q", "QuantizeLinear", { "dot", "y_scale", "y_zero" }, { "y" }).SetSinceVersion(23);
        auto graph = b.Build();
        auto ir    = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::tile_compiler::RunPassesFrontendCommon(ir, cinn::tile_compiler::DefaultFrontendOptions(1));
        auto * out = ir.outputs[0].defining_op();
        ASSERT_NE(out, nullptr);
        if (mode == "runtime") {
            ASSERT_EQ(out->name(), "pd_op.matmul");
            EXPECT_EQ(out->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        } else {
            ASSERT_EQ(out->name(), "pd_op.quantize_linear");
            ASSERT_TRUE(out->HasAttribute("quantize_dtype"));
            EXPECT_EQ(out->attribute<pir::StrAttribute>("quantize_dtype").AsString(), "float32");
        }
    }
}

TEST(OptimizerQdq, SharedRealMatmulUsesPackedConstantRhsOnly) {
    // Keep the shared path independent of Default's runtime RHS extension.
    for (bool constant : { false, true }) {
        SpineGraphTestBuilder b("shared_matmul_dequant");
        InitializerData       data;
        b.AddInput("x", { 1, 5 }, core::dtype::kInt8);
        b.AddInput("residual", { 1, 33 }, core::dtype::kFloat32);
        if (constant) {
            b.AddInitializer("w", { 5, 33 }, core::dtype::kInt8);
            data["w"] = Bytes(std::vector<int8_t>(5 * 33, 2));
        } else {
            b.AddInput("w", { 5, 33 }, core::dtype::kInt8);
        }
        AddEncoding(b, data, "x", .25f, 3);
        AddEncoding(b, data, "w", .125f, 0);
        b.AddTensor("dx", { 1, 5 }, core::dtype::kFloat32);
        b.AddTensor("dw", { 5, 33 }, core::dtype::kFloat32);
        b.AddTensor("dot", { 1, 33 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 33 }, core::dtype::kFloat32);
        b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "dx" });
        b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "dw" });
        b.AddNode("mm", "MatMul", { "dx", "dw" }, { "dot" });
        b.AddNode("plus", "Add", { "dot", "residual" }, { "y" });
        OptimizedGraph opt(b.Build(), data);
        const auto     fused = opt.Forward("pd_op.matmul_mmt4d_constant_with_binary");
        if (!constant) {
            EXPECT_TRUE(fused.empty());
            EXPECT_FALSE(opt.Forward("pd_op.dequantize_linear").empty());
            continue;
        }
        ASSERT_EQ(fused.size(), 1u);
        EXPECT_EQ(pir::IntAttr(fused[0], "epilogue"), 208);
        EXPECT_TRUE(pir::ValueDtype(fused[0]->operand_source(6)).isa<pir::Float16Type>());
        EXPECT_FALSE(fused[0]->operand_source(7));
        EXPECT_FALSE(fused[0]->operand_source(8));
    }
}

TEST(OptimizerQdq, HpDequantPreservesTheInputZeroPoint) {
    // x=127 represents real zero. Rounding 0.1 and the folded correction
    // independently would produce -1625 + 1626 instead of zero.
    for (const float scale : { 0.1f, 0.125f }) {
        RealOutputConvGraph src(3, core::dtype::kFloat32);
        auto                weights = std::vector<int8_t>(5 * 81, 0);
        weights.back()              = -128;
        src.data["w"]               = Bytes(weights);
        src.data["x_zero"]          = Bytes<int8_t>({ 127 });
        src.data["x_scale"]         = Bytes<float>({ scale });
        src.data["w_scale"]         = Bytes<float>({ 1.f, 1.f, 1.f, 1.f, 1.f });
        OptimizedGraph opt(src.builder.Build(), src.data);
        const auto     ops = opt.Forward(src.algorithm);
        ASSERT_EQ(ops.size(), 1u);
        EXPECT_EQ(pir::IntAttr(ops[0], "epilogue"), scale == 0.125f ? 208 : 138);
    }
}

TEST(OptimizerQdq, HpDequantRejectsUnsafeChannelsBeforeWeightPacking) {
    // The last channel alone can reject a tile. With K=81 the folded
    // zero-point term and the product can each fit while their sum cannot.
    struct Case {
        float  scale;
        int8_t zero;
        bool   hp;
    };

    for (const Case tc : {
             Case{ 0.125f,   3,    true  },
             Case{ 0x1p-17f, 0,    false },
             Case{ 1.f,      0,    false },
             Case{ 0.125f,   -128, false }
    }) {
        RealOutputConvGraph src(3, core::dtype::kFloat32);
        src.data["x_zero"] = Bytes<int8_t>({ tc.zero });
        auto weights       = std::vector<int8_t>(5 * 81, 1);
        std::fill(weights.end() - 81, weights.end(), -128);
        src.data["w"]       = Bytes(weights);
        src.data["w_scale"] = Bytes<float>({ .125f, .125f, .125f, .125f, tc.scale });
        OptimizedGraph opt(src.builder.Build(), src.data);
        const auto     ops = opt.Forward(src.algorithm);
        ASSERT_EQ(ops.size(), 1u);
        const auto caps = DefaultTestCapabilities();
        EXPECT_EQ(pir::IntAttr(ops[0], "epilogue"), tc.hp ? 208 : 138);
        EXPECT_EQ(pir::IntAttr(ops[0], "mb"), caps.HasIme2() ? (tc.hp ? 32 : 16) : 8);
        EXPECT_EQ(static_cast<bool>(ops[0]->operand_source(7)), !tc.hp);
    }
}

TEST(OptimizerQdq, RealOutputInt8ConvAllRanksAndFallbackBoundaries) {
    for (int rank : { 1, 2, 3 }) {
        for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
            RealOutputConvGraph src(rank, dtype);
            OptimizedGraph      opt(src.builder.Build(), src.data);
            const auto          convs = opt.Forward(src.algorithm);
            ASSERT_EQ(convs.size(), 1u);
            auto * conv = convs.front();
            EXPECT_EQ(conv->attribute<pir::StrAttribute>("precision").AsString(), "int8");
            EXPECT_EQ(pir::ValueDtype(conv->result(0)).isa<pir::Float16Type>(), dtype == core::dtype::kFloat16);
            // Direct1D/2D retain 138. Rank three goes through MMT4D with constant safe scales.
            const bool hp = src.algorithm.find("im2col_mmt4d") != std::string::npos;
            EXPECT_EQ(pir::IntAttr(conv, "epilogue"), hp ? 208 : 138);
            EXPECT_EQ(pir::ValueDtype(conv->operand_source(6)).isa<pir::Float16Type>(), hp);
            EXPECT_EQ(static_cast<bool>(conv->operand_source(7)), !hp);
            EXPECT_FALSE(conv->operand_source(8));
            EXPECT_EQ(opt.Prepared(src.pack).size(), 1u);
            EXPECT_TRUE(opt.Forward("pd_op.dequantize_linear").empty());
        }
    }
    // Asymmetric weight zero-point and observed real output with trailing Q retain real float computation.
    {
        RealOutputConvGraph src(2, core::dtype::kFloat32, 1, /*per_ch=*/false);
        src.data["w_zero"] = Bytes<int8_t>({ 2 });
        OptimizedGraph opt(src.builder.Build(), src.data);
        const auto     convs = opt.Forward("pd_op.conv2d_im2col_mmt4d");
        ASSERT_EQ(convs.size(), 1u);
        EXPECT_EQ(convs.front()->attribute<pir::StrAttribute>("precision").AsString(), "float");
    }
    {
        RealOutputConvGraph src(2, core::dtype::kFloat32);
        AddEncoding(src.builder, src.data, "out", .25f, 0);
        src.builder.AddOutput("enc", src.out_s, core::dtype::kInt8);
        src.builder.AddNode("enc", "QuantizeLinear", { "y", "out_scale", "out_zero" }, { "enc" });
        OptimizedGraph opt(src.builder.Build(), src.data);
        const auto     convs = opt.Forward("pd_op.conv2d_im2col_mmt4d");
        ASSERT_EQ(convs.size(), 1u);
        EXPECT_EQ(convs.front()->attribute<pir::StrAttribute>("precision").AsString(), "float");
        EXPECT_EQ(opt.Forward("pd_op.quantize_linear").size(), 1u);
    }
}

TEST(OptimizerQdq, QdqPropagationClipAndEndToEndConvClipBoundary) {
    for (const std::string mode : { "symbolic", "dynamic_bound", "overflow" }) {
        SpineGraphTestBuilder b("qdq_prop_" + mode);
        InitializerData       data;
        const SpineDims       shape{ mode == "symbolic" ? core::kSpineDynamicDim : 2, 3 };
        b.AddInput("x", shape, core::dtype::kFloat32);
        if (mode == "dynamic_bound") {
            b.AddInput("min_in", {}, core::dtype::kFloat32);
        }
        AddEncoding(b, data, "o", mode == "overflow" ? std::numeric_limits<float>::max() : .1f, 5);
        b.AddTensor("cl", shape, core::dtype::kFloat32);
        b.AddOutput("y", shape, core::dtype::kInt8);
        auto & clip = b.AddNode(
            "clip", "Clip",
            mode == "dynamic_bound" ? std::vector<std::string>{ "x", "min_in" } : std::vector<std::string>{ "x" },
            { "cl" });
        clip.AddAttribute("min", -.25f);
        clip.AddAttribute("max", 1.25f);
        b.AddNode("q", "QuantizeLinear", { "cl", "o_scale", "o_zero" }, { "y" });
        auto       graph  = b.Build();
        auto       ir     = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        const auto before = SnapshotIr(ir);
        RunPirPass(ir, pir::CreateQdqPropagatePass());
        if (mode == "symbolic") {
            EXPECT_EQ(FindOps(*ir.program, "pd_op.dequantize_linear").size(), 1u);
            const auto once = SnapshotIr(ir);
            RunPirPass(ir, pir::CreateQdqPropagatePass());
            EXPECT_EQ(SnapshotIr(ir), once);
        } else {
            EXPECT_EQ(SnapshotIr(ir), before);
        }
    }

    // End-to-end Conv -> Clip -> Q keeps both ordinary and depthwise Conv quantized.
    for (const int groups : { 1, 16 }) {
        SpineGraphTestBuilder b("conv_clip_q");
        InitializerData       data;
        const SpineDims       shape{ 1, 7, 7, 16 }, wshape{ 16, 16 / groups, 3, 3 };
        b.AddInput("x", shape, core::dtype::kInt8);
        b.AddInitializer("w", wshape, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(16 * 16 / groups * 9, 1));
        AddEncoding(b, data, "i", .25f, -3);
        AddEncoding(b, data, "w", .125f, 0);
        AddEncoding(b, data, "o", .0625f, -127);
        b.AddTensor("xd", shape, core::dtype::kFloat32);
        b.AddTensor("wd", wshape, core::dtype::kFloat32);
        b.AddTensor("c", shape, core::dtype::kFloat32);
        b.AddTensor("cl", shape, core::dtype::kFloat32);
        b.AddOutput("y", shape, core::dtype::kInt8);
        b.AddNode("dx", "DequantizeLinear", { "x", "i_scale", "i_zero" }, { "xd" });
        b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wd" });
        auto & conv = b.AddNode("conv", "Conv", { "xd", "wd" }, { "c" });
        conv.AddAttribute("group", groups);
        conv.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
        auto & clip = b.AddNode("clip", "Clip", { "c" }, { "cl" });
        clip.AddAttribute("min", 0.f);
        clip.AddAttribute("max", 6.f);
        b.AddNode("q", "QuantizeLinear", { "cl", "o_scale", "o_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data);
        auto *         out = opt.imported.outputs[0].defining_op();
        EXPECT_EQ(out->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        EXPECT_TRUE(opt.Forward("pd_op.clip").empty());
        if (groups == 16) {
            EXPECT_EQ(out->name(), "pd_op.conv2d_dw");
        }
    }
}

TEST(OptimizerQdq, ConvTransposeAxisOverlapAndQuantizedReductionBoundary) {
    // 1. Real-output INT8 ConvTranspose checks stride overlap (stride=1 rejected, stride=4 accepted) and observed Q.
    for (const auto & [stride, add_q] : {
             std::pair{ 1, false },
             std::pair{ 4, false },
             std::pair{ 4, true  }
    }) {
        constexpr int64_t     ch = 20000;
        const SpineDims       in{ 1, 5, ch }, w{ ch, 1, 4 }, out{ 1, 4 * stride + 4, 1 };
        SpineGraphTestBuilder b("conv_tr_overlap");
        InitializerData       data;
        b.AddInput("x", in, core::dtype::kInt8);
        b.AddInitializer("w", w, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(ch * 4, 127));
        AddEncoding(b, data, "x", .125f, -128);
        AddEncoding(b, data, "w", .25f, 0);
        b.AddTensor("xr", in, core::dtype::kFloat32);
        b.AddTensor("wr", w, core::dtype::kFloat32);
        b.AddOutput("real", out, core::dtype::kFloat32);
        b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xr" });
        b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wr" });
        auto & c     = b.AddNode("conv", "ConvTranspose", { "xr", "wr" }, { "real" });
        c.OpDomain() = framework::kMSInternalNHWCDomain;
        c.AddAttribute("strides", SpineDims{ stride });
        if (add_q) {
            AddEncoding(b, data, "y", .5f, 1);
            b.AddOutput("codes", out, core::dtype::kInt8);
            b.AddNode("q", "QuantizeLinear", { "real", "y_scale", "y_zero" }, { "codes" });
        }
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        const auto     algs = opt.Forward(stride == 4 && add_q ? "pd_op.conv1d_transpose_subpixel_mmt4d" :
                                                                 "pd_op.conv1d_transpose_mmt4d");
        ASSERT_EQ(algs.size(), 1u);
        auto * alg = algs.front();
        EXPECT_EQ(pir::ValueDtype(alg->operand_source(0)).isa<pir::Int8Type>(), stride == 4 && !add_q);
        EXPECT_EQ(opt.Forward("pd_op.quantize_linear").size(), size_t(add_q));
    }

    // 2. Grouped ConvTranspose3D keeps negative weight axis (-4) and symmetric/asymmetric preparation boundary.
    for (int8_t wz : { int8_t(0), int8_t(1) }) {
        SpineGraphTestBuilder b("conv_tr_3d_axis");
        InitializerData       data;
        const SpineDims       in{ 1, 3, 3, 3, 4 }, w{ 4, 3, 2, 2, 2 }, out{ 1, 4, 4, 4, 6 };
        b.AddInput("x", in, core::dtype::kInt8);
        b.AddInitializer("w", w, core::dtype::kInt8);
        b.AddInitializer("ws", { 3 }, core::dtype::kFloat32);
        b.AddInitializer("wz", { 3 }, core::dtype::kInt8);
        data["w"]  = Bytes(std::vector<int8_t>(4 * 3 * 8, 2));
        data["ws"] = Bytes<float>({ .0625f, .125f, .25f });
        data["wz"] = Bytes(std::vector<int8_t>(3, wz));
        AddEncoding(b, data, "i", .125f, 7);
        AddEncoding(b, data, "o", .25f, -11);
        b.AddTensor("xr", in, core::dtype::kFloat32);
        b.AddTensor("wr", w, core::dtype::kFloat32);
        b.AddTensor("yr", out, core::dtype::kFloat32);
        b.AddOutput("y", out, core::dtype::kInt8);
        b.AddNode("dx", "DequantizeLinear", { "x", "i_scale", "i_zero" }, { "xr" });
        b.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", -4);
        auto & c     = b.AddNode("conv", "ConvTranspose", { "xr", "wr" }, { "yr" });
        c.OpDomain() = framework::kMSInternalNHWCDomain;
        c.AddAttribute("group", 2);
        b.AddNode("q", "QuantizeLinear", { "yr", "o_scale", "o_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        const auto     algs = opt.Forward("pd_op.conv3d_transpose_mmt4d");
        ASSERT_EQ(algs.size(), 1u);
        auto * alg = algs.front();
        EXPECT_EQ(pir::ValueDtype(alg->operand_source(0)).isa<pir::Int8Type>(), wz == 0);
        EXPECT_EQ(opt.Prepared("pd_op.col_sum").size(), wz == 0 ? 1u : 0u);
    }

    // 3. Quantized reductions bind on Default only; ReduceMax emits requantize_linear only on encoding change.
    for (bool native : { false, true }) {
        for (const std::string kind : { "ReduceMean", "ReduceMax" }) {
            for (bool same : { false, true }) {
                SpineGraphTestBuilder b("reduce_qdq");
                InitializerData       data;
                b.AddInput("x", { 2, 3, 5 }, core::dtype::kInt8);
                b.AddTensor("dx", { 2, 3, 5 }, core::dtype::kFloat32);
                b.AddTensor("dy", { 2, 5 }, core::dtype::kFloat32);
                b.AddOutput("y", { 2, 5 }, core::dtype::kInt8);
                AddEncoding(b, data, "x", .125f, -7);
                AddEncoding(b, data, "y", same ? .125f : .25f, same ? int8_t(-7) : int8_t(11));
                b.AddNode("dq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "dx" });
                auto & r = b.AddNode("red", kind, { "dx" }, { "dy" });
                r.AddAttribute("axes", SpineDims{ 1 });
                r.AddAttribute("keepdims", 0);
                b.AddNode("q", "QuantizeLinear", { "dy", "y_scale", "y_zero" }, { "y" });
                OptimizedGraph opt(b.Build(), data, native);
                const auto     ops = opt.Forward(kind == "ReduceMean" ? "pd_op.mean" : "pd_op.max");
                ASSERT_EQ(ops.size(), 1u);
                auto * op = ops.front();
                EXPECT_EQ(pir::ValueDtype(op->result(0)).isa<pir::Int8Type>(), native);
                if (native && kind == "ReduceMax") {
                    EXPECT_EQ(op->num_operands(), 1u);
                    EXPECT_EQ(opt.Forward("pd_op.requantize_linear").size(), same ? 0u : 1u);
                } else if (native) {
                    EXPECT_EQ(op->num_operands(), 5u);
                }
            }
        }
    }
}

}  // namespace spacemit::optimizer_test
