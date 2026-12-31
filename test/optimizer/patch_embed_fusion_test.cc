// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/cinn/backends/codegen_c_spine_ir.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/phi_meta/common/float16.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"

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

std::vector<int64_t> ReadInt64ArrayAttr(const pir::Operation * op, const std::string & name) {
    std::vector<int64_t> out;
    const auto           attr = op->attribute(name);
    if (!attr) {
        return out;
    }
    if (const auto arr = attr.dyn_cast<pir::ArrayAttribute>()) {
        for (size_t i = 0; i < arr.size(); ++i) {
            out.push_back(arr.at(i).dyn_cast<pir::Int64Attribute>().data());
        }
    }
    return out;
}

std::string ReadStrAttr(const pir::Operation * op, const std::string & name) {
    const auto attr = op->attribute<pir::StrAttribute>(name);
    return attr ? attr.AsString() : "";
}

std::vector<float> ReadFloatArrayAttr(const pir::Operation * op, const std::string & name) {
    std::vector<float> out;
    const auto         attr = op->attribute(name);
    if (!attr) {
        return out;
    }
    if (const auto arr = attr.dyn_cast<pir::ArrayAttribute>()) {
        for (size_t i = 0; i < arr.size(); ++i) {
            out.push_back(arr.at(i).dyn_cast<pir::FloatAttribute>().data());
        }
    }
    return out;
}

bool ReadBoolAttr(const pir::Operation * op, const std::string & name) {
    const auto attr = op->attribute<pir::BoolAttribute>(name);
    return attr ? attr.data() : false;
}

// Build ViT-like FP16 patchify graph:
//   f32[1,3,64,64] -> Cast(f16) -> Transpose([0,2,3,1]) -> Conv(NHWC, 16x16, s=16)
//   -> Transpose([0,3,1,2]) -> Reshape([1,oc,16]) -> Transpose([0,2,1]) -> f16[1,16,oc]
std::pair<std::unique_ptr<framework::SpineGraph>, InitializerData> MakeVitFp16Graph(int64_t oc = 32) {
    SpineGraphTestBuilder b("vit_fp16_patch_embed");
    InitializerData       data;
    b.AddInput("x", { 1, 3, 64, 64 }, core::dtype::kFloat32);
    b.AddInitializer("w", { oc, 3, 16, 16 }, core::dtype::kFloat16);
    b.AddInitializer("bias", { oc }, core::dtype::kFloat16);
    data["w"]    = FloatBytes(core::dtype::kFloat16, std::vector<float>(static_cast<size_t>(oc * 3 * 16 * 16), 0.01f));
    data["bias"] = FloatBytes(core::dtype::kFloat16, std::vector<float>(static_cast<size_t>(oc), 0.25f));
    AddI64Init(b, data, "rshape", { 1, oc, 16 });

    b.AddTensor("x16", { 1, 3, 64, 64 }, core::dtype::kFloat16);
    b.AddTensor("x_nhwc", { 1, 64, 64, 3 }, core::dtype::kFloat16);
    b.AddTensor("c_nhwc", { 1, 4, 4, oc }, core::dtype::kFloat16);
    b.AddTensor("c_nchw", { 1, oc, 4, 4 }, core::dtype::kFloat16);
    b.AddTensor("c_flat", { 1, oc, 16 }, core::dtype::kFloat16);
    b.AddOutput("y", { 1, 16, oc }, core::dtype::kFloat16);

    b.AddNode("cast_in", "Cast", { "x" }, { "x16" })
        .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
    b.AddNode("t_in", "Transpose", { "x16" }, { "x_nhwc" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
    auto & conv     = b.AddNode("conv", "Conv", { "x_nhwc", "w", "bias" }, { "c_nhwc" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", SpineDims{ 16, 16 });
    conv.AddAttribute("strides", SpineDims{ 16, 16 });
    conv.AddAttribute("pads", SpineDims{ 0, 0, 0, 0 });
    b.AddNode("t_out0", "Transpose", { "c_nhwc" }, { "c_nchw" }).AddAttribute("perm", SpineDims{ 0, 3, 1, 2 });
    b.AddNode("r_out", "Reshape", { "c_nchw", "rshape" }, { "c_flat" });
    b.AddNode("t_out1", "Transpose", { "c_flat" }, { "y" }).AddAttribute("perm", SpineDims{ 0, 2, 1 });
    return { b.Build(), std::move(data) };
}

// Build MiniCPM-style u8 NHWC dynamic Z-order [2,2,2,2] merged-patch MatMul graph.
std::pair<std::unique_ptr<framework::SpineGraph>, InitializerData> MakeMiniCpmGraph(bool    dynamic_hw,
                                                                                    bool    with_residual,
                                                                                    bool    broadcast_residual,
                                                                                    int64_t oc = 32) {
    SpineGraphTestBuilder b("minicpm_patch_embed");
    InitializerData       data;
    const int64_t         H = dynamic_hw ? core::kSpineDynamicDim : 56;
    const int64_t         W = dynamic_hw ? core::kSpineDynamicDim : 56;
    const int64_t         L = dynamic_hw ? core::kSpineDynamicDim : 16;

    b.AddInput("x", { 1, H, W, 3 }, core::dtype::kUInt8);
    b.AddInitializer("sub_c", {}, core::dtype::kFloat16);
    b.AddInitializer("div_c", {}, core::dtype::kFloat16);
    data["sub_c"] = FloatBytes(core::dtype::kFloat16, { 127.5f });
    data["div_c"] = FloatBytes(core::dtype::kFloat16, { 127.5f });

    b.AddInitializer("w4d", { oc, 3, 14, 14 }, core::dtype::kFloat16);
    b.AddInitializer("bias", { oc }, core::dtype::kFloat16);
    data["w4d"]  = FloatBytes(core::dtype::kFloat16, std::vector<float>(static_cast<size_t>(oc * 588), 0.01f));
    data["bias"] = FloatBytes(core::dtype::kFloat16, std::vector<float>(static_cast<size_t>(oc), 0.1f));

    AddI64Init(b, data, "s0", { -1, 56, 0, 3 });
    AddI64Init(b, data, "s1", { 0, 4, 14, -1, 4, 14, 3 });
    AddI64Init(b, data, "s2", { -1, 2, 2, 2, 2, 588 });
    AddI64Init(b, data, "s3", { -1, 588 });
    AddI64Init(b, data, "ws", { oc, 588 });

    b.AddTensor("xf", { 1, H, W, 3 }, core::dtype::kFloat16);
    b.AddTensor("xs", { 1, H, W, 3 }, core::dtype::kFloat16);
    b.AddTensor("xd", { 1, H, W, 3 }, core::dtype::kFloat16);
    b.AddTensor("r0", { -1, 56, W, 3 }, core::dtype::kFloat16);
    b.AddTensor("r1", { -1, 4, 14, -1, 4, 14, 3 }, core::dtype::kFloat16);
    b.AddTensor("t1", { -1, -1, 4, 4, 3, 14, 14 }, core::dtype::kFloat16);
    b.AddTensor("r2", { -1, 2, 2, 2, 2, 588 }, core::dtype::kFloat16);
    b.AddTensor("t2", { -1, 2, 2, 2, 2, 588 }, core::dtype::kFloat16);
    b.AddTensor("r3", { L, 588 }, core::dtype::kFloat16);
    b.AddTensor("w2d", { oc, 588 }, core::dtype::kFloat16);
    if (with_residual) {
        const SpineDims pos_dims = broadcast_residual ? SpineDims{ 1, oc } : SpineDims{ L, oc };
        b.AddTensor("mm", { L, oc }, core::dtype::kFloat16);
        b.AddInput("pos", pos_dims, core::dtype::kFloat16);
        b.AddOutput("y", { L, oc }, core::dtype::kFloat16);
    } else {
        b.AddOutput("y", { L, oc }, core::dtype::kFloat16);
    }

    b.AddNode("cast", "Cast", { "x" }, { "xf" }).AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
    b.AddNode("sub", "Sub", { "xf", "sub_c" }, { "xs" });
    b.AddNode("div", "Div", { "xs", "div_c" }, { "xd" });
    b.AddNode("rs0", "Reshape", { "xd", "s0" }, { "r0" });
    b.AddNode("rs1", "Reshape", { "r0", "s1" }, { "r1" });
    b.AddNode("tr1", "Transpose", { "r1" }, { "t1" }).AddAttribute("perm", SpineDims{ 0, 3, 1, 4, 6, 2, 5 });
    b.AddNode("rs2", "Reshape", { "t1", "s2" }, { "r2" });
    b.AddNode("tr2", "Transpose", { "r2" }, { "t2" }).AddAttribute("perm", SpineDims{ 0, 1, 3, 2, 4, 5 });
    b.AddNode("rs3", "Reshape", { "t2", "s3" }, { "r3" });
    b.AddNode("wrs", "Reshape", { "w4d", "ws" }, { "w2d" });
    auto & gemm = b.AddNode("gemm", "Gemm", { "r3", "w2d", "bias" }, { with_residual ? "mm" : "y" });
    gemm.AddAttribute("transB", 1);

    if (with_residual) {
        b.AddNode("add_pos", "Add", { "mm", "pos" }, { "y" });
    }
    return { b.Build(), std::move(data) };
}

// Build Qwen3.5-style u8 NHWC [2,2] merged-patch + temporal_repeat=2 graph.
std::pair<std::unique_ptr<framework::SpineGraph>, InitializerData> MakeQwenGraph(bool dynamic_hw, int64_t oc = 32) {
    SpineGraphTestBuilder b("qwen_patch_embed");
    InitializerData       data;
    const int64_t         H = dynamic_hw ? core::kSpineDynamicDim : 32;
    const int64_t         W = dynamic_hw ? core::kSpineDynamicDim : 32;
    const int64_t         L = dynamic_hw ? core::kSpineDynamicDim : 4;

    b.AddInput("x", { 1, H, W, 3 }, core::dtype::kUInt8);
    b.AddInitializer("sub_c", {}, core::dtype::kFloat16);
    b.AddInitializer("div_c", {}, core::dtype::kFloat16);
    data["sub_c"] = FloatBytes(core::dtype::kFloat16, { 127.5f });
    data["div_c"] = FloatBytes(core::dtype::kFloat16, { 127.5f });

    // Weight layout [oc, 3, 2, 16, 16] flattened to [oc, 1536].
    // Put 0.25 in t=0 half and 0.50 in t=1 half so folded weight must equal 0.75.
    std::vector<float> w_vals(static_cast<size_t>(oc * 3 * 2 * 16 * 16), 0.0f);
    for (int64_t o = 0; o < oc; ++o) {
        for (int64_t c = 0; c < 3; ++c) {
            for (int64_t a = 0; a < 256; ++a) {
                w_vals[static_cast<size_t>((((o * 3 + c) * 2 + 0) * 256) + a)] = 0.25f;
                w_vals[static_cast<size_t>((((o * 3 + c) * 2 + 1) * 256) + a)] = 0.50f;
            }
        }
    }
    b.AddInitializer("w2d", { oc, 1536 }, core::dtype::kFloat16);
    b.AddInitializer("bias", { oc }, core::dtype::kFloat16);
    data["w2d"]  = FloatBytes(core::dtype::kFloat16, w_vals);
    data["bias"] = FloatBytes(core::dtype::kFloat16, std::vector<float>(static_cast<size_t>(oc), 0.125f));

    AddI64Init(b, data, "s0", { -1, 32, 0, 3 });
    AddI64Init(b, data, "s1", { 0, 2, 16, -1, 2, 16, 3 });
    AddI64Init(b, data, "s2", { -1, 256 });
    AddI64Init(b, data, "s3", { -1, 1536 });

    b.AddTensor("xf", { 1, H, W, 3 }, core::dtype::kFloat16);
    b.AddTensor("xs", { 1, H, W, 3 }, core::dtype::kFloat16);
    b.AddTensor("xd", { 1, H, W, 3 }, core::dtype::kFloat16);
    b.AddTensor("r0", { -1, 32, W, 3 }, core::dtype::kFloat16);
    b.AddTensor("r1", { -1, 2, 16, -1, 2, 16, 3 }, core::dtype::kFloat16);
    b.AddTensor("t1", { -1, -1, 2, 2, 3, 16, 16 }, core::dtype::kFloat16);
    b.AddTensor("r2", { -1, 256 }, core::dtype::kFloat16);
    b.AddTensor("cat", { -1, 512 }, core::dtype::kFloat16);
    b.AddTensor("r3", { L, 1536 }, core::dtype::kFloat16);
    b.AddOutput("y", { L, oc }, core::dtype::kFloat16);

    b.AddNode("cast", "Cast", { "x" }, { "xf" }).AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
    b.AddNode("sub", "Sub", { "xf", "sub_c" }, { "xs" });
    b.AddNode("div", "Div", { "xs", "div_c" }, { "xd" });
    b.AddNode("rs0", "Reshape", { "xd", "s0" }, { "r0" });
    b.AddNode("rs1", "Reshape", { "r0", "s1" }, { "r1" });
    b.AddNode("tr1", "Transpose", { "r1" }, { "t1" }).AddAttribute("perm", SpineDims{ 0, 3, 1, 4, 6, 2, 5 });
    b.AddNode("rs2", "Reshape", { "t1", "s2" }, { "r2" });
    b.AddNode("cat_t", "Concat", { "r2", "r2" }, { "cat" }).AddAttribute("axis", 1);
    b.AddNode("rs3", "Reshape", { "cat", "s3" }, { "r3" });
    auto & gemm = b.AddNode("gemm", "Gemm", { "r3", "w2d", "bias" }, { "y" });
    gemm.AddAttribute("transB", 1);
    return { b.Build(), std::move(data) };
}

}  // namespace

TEST(PatchEmbedFusion, Pattern1VitFp16FusesAndSpecializesOnlyForDefault) {
    // 1. Default frontend fuses into semantic pd_op.patch_embed.
    {
        auto [graph, data] = MakeVitFp16Graph();
        auto imported      = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));

        const auto pe_ops = FindOps(*imported.program, "pd_op.patch_embed");
        ASSERT_EQ(pe_ops.size(), 1U);
        const auto * pe = pe_ops[0];
        EXPECT_EQ(ReadStrAttr(pe, "data_format"), "NCHW");
        EXPECT_EQ(ReadStrAttr(pe, "output_format"), "NLC");
        EXPECT_EQ(ReadInt64ArrayAttr(pe, "patch_size"), (std::vector<int64_t>{ 16, 16 }));
        EXPECT_TRUE(ReadInt64ArrayAttr(pe, "merge_factors").empty());
        EXPECT_TRUE(pir::ValueDtype(pe->operand_source(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(pe->result(0)).isa<pir::Float16Type>());
        EXPECT_EQ(pir::ValueDims(pe->result(0)), (std::vector<int64_t>{ 1, 16, 32 }));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.conv2d").empty());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.cast").empty());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.reshape").empty());
    }

    // 2. TileCompiler full lowering (frontend -> specialization -> whole_operator cluster -> EmitC).
    {
        auto [graph, data] = MakeVitFp16Graph();
        auto imported      = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::TileFrontendOptions(1));
        ASSERT_EQ(FindOps(*imported.program, "pd_op.patch_embed").size(), 1U);
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.conv2d").empty());

        cinn::hlir::framework::TileCompilerOption tc_opt;
        tc_opt.target          = DefaultTestTarget();
        tc_opt.num_threads     = 2;
        tc_opt.compile_threads = 1;
        auto lowered           = cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, tc_opt);
        cinn::backends::SpineEmitCHostConfig cfg;
        cfg.region_id                     = 0x1;
        cfg.grid_size                     = 2;
        cfg.arch                          = spert::backend_info(spert::default_backend()).core_arch_id;
        cfg.input_tensor_count            = static_cast<int64_t>(imported.inputs.size());
        cfg.initializer_tensor_count      = static_cast<int64_t>(imported.constant_bindings.sources.size());
        cfg.output_tensor_count           = static_cast<int64_t>(imported.outputs.size());
        const auto                    req = cinn::backends::BuildSpineEmitCRequest(lowered, cfg);
        cinn::backends::CodeGenCSpine codegen(tc_opt.target);
        const auto                    unit = codegen.CompileSpine(lowered.module, req);
        EXPECT_NE(unit.forward_source.find("PatchEmbedPrepare"), std::string::npos);
        EXPECT_NE(unit.forward_source.find("PatchEmbedForward"), std::string::npos);
        EXPECT_NE(unit.forward_source.find("logical_weight_shape=32,3,16,16"), std::string::npos);
    }

    // 3. Full Default optimization specializes to patch_embed_mmt4d with NCHW matmul pack in module_init.
    {
        auto [graph, data] = MakeVitFp16Graph();
        OptimizedGraph opt(std::move(graph), data, /*default_consumer=*/true);
        const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "data_format"), "NCHW");
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "output_format"), "NLC");
        EXPECT_TRUE(ReadFloatArrayAttr(pe_ops[0], "norm_scale").empty());
        EXPECT_TRUE(ReadFloatArrayAttr(pe_ops[0], "norm_bias").empty());
        EXPECT_FALSE(ReadBoolAttr(pe_ops[0], "has_residual"));
        EXPECT_TRUE(opt.OwnedByInit(pe_ops[0]->operand_source(1)));
        EXPECT_EQ(opt.Prepared("pd_op.matmul_mmt4d_pack_weight").size(), 1U);
        EXPECT_EQ(opt.Prepared("pd_op.conv2d_mmt4d_pack_weight").size(), 0U);
        opt.ExpectInitIndependentOfInputs();
    }
}

TEST(PatchEmbedFusion, Pattern1VitFp32AndSwinFlattenForms) {
    // ViT FP32: Conv2d(NHWC) -> Transpose([0,3,1,2]) -> Reshape([1,oc,P])
    // rewrites to PatchEmbed("NLC") -> Transpose([0,2,1]).
    {
        SpineGraphTestBuilder b("vit_fp32");
        InitializerData       data;
        b.AddInput("x", { 1, 3, 64, 64 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 32, 3, 16, 16 }, core::dtype::kFloat32);
        data["w"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(32 * 3 * 16 * 16, 0.01f));
        AddI64Init(b, data, "rshape", { 1, 32, 16 });
        b.AddTensor("x_nhwc", { 1, 64, 64, 3 }, core::dtype::kFloat32);
        b.AddTensor("c_nhwc", { 1, 4, 4, 32 }, core::dtype::kFloat32);
        b.AddTensor("c_nchw", { 1, 32, 4, 4 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 32, 16 }, core::dtype::kFloat32);
        b.AddNode("t_in", "Transpose", { "x" }, { "x_nhwc" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
        auto & conv     = b.AddNode("conv", "Conv", { "x_nhwc", "w" }, { "c_nhwc" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 16, 16 });
        conv.AddAttribute("strides", SpineDims{ 16, 16 });
        b.AddNode("t_out", "Transpose", { "c_nhwc" }, { "c_nchw" }).AddAttribute("perm", SpineDims{ 0, 3, 1, 2 });
        b.AddNode("r_out", "Reshape", { "c_nchw", "rshape" }, { "y" });

        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        const auto pe_ops = FindOps(*imported.program, "pd_op.patch_embed");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "data_format"), "NCHW");
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "output_format"), "NLC");
        EXPECT_EQ(pir::ValueDims(pe_ops[0]->result(0)), (std::vector<int64_t>{ 1, 16, 32 }));
        const auto tr_ops = FindOps(*imported.program, "pd_op.transpose");
        ASSERT_EQ(tr_ops.size(), 1U);
        EXPECT_EQ(pir::ValueDims(tr_ops[0]->result(0)), (std::vector<int64_t>{ 1, 32, 16 }));
    }

    // Swin FP32: Transpose([0,2,3,1]) -> Conv2d(NHWC, 4x4, s=4) -> Reshape([1,64,24]).
    {
        SpineGraphTestBuilder b("swin_fp32");
        InitializerData       data;
        b.AddInput("x", { 1, 3, 32, 32 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 24, 3, 4, 4 }, core::dtype::kFloat32);
        data["w"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(24 * 3 * 4 * 4, 0.02f));
        AddI64Init(b, data, "rshape", { 1, 64, 24 });
        b.AddTensor("x_nhwc", { 1, 32, 32, 3 }, core::dtype::kFloat32);
        b.AddTensor("c_nhwc", { 1, 8, 8, 24 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 64, 24 }, core::dtype::kFloat32);
        b.AddNode("t_in", "Transpose", { "x" }, { "x_nhwc" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
        auto & conv     = b.AddNode("conv", "Conv", { "x_nhwc", "w" }, { "c_nhwc" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 4, 4 });
        conv.AddAttribute("strides", SpineDims{ 4, 4 });
        b.AddNode("r_out", "Reshape", { "c_nhwc", "rshape" }, { "y" });

        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        const auto pe_ops = FindOps(*imported.program, "pd_op.patch_embed");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_EQ(ReadInt64ArrayAttr(pe_ops[0], "patch_size"), (std::vector<int64_t>{ 4, 4 }));
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "data_format"), "NCHW");
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "output_format"), "NLC");
    }
}

TEST(PatchEmbedFusion, Pattern1NegativeControlsDoNotFuse) {
    // 1. Overlapping stride (strides != kernel_shape).
    {
        SpineGraphTestBuilder b("overlap");
        InitializerData       data;
        b.AddInput("x", { 1, 32, 32, 3 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 16, 3, 4, 4 }, core::dtype::kFloat32);
        data["w"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(16 * 3 * 4 * 4, 0.01f));
        b.AddOutput("y", { 1, 15, 15, 16 }, core::dtype::kFloat32);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 4, 4 });
        conv.AddAttribute("strides", SpineDims{ 2, 2 });
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.patch_embed").empty());
    }

    // 2. Non-zero padding.
    {
        SpineGraphTestBuilder b("padded");
        InitializerData       data;
        b.AddInput("x", { 1, 32, 32, 3 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 16, 3, 4, 4 }, core::dtype::kFloat32);
        data["w"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(16 * 3 * 4 * 4, 0.01f));
        b.AddOutput("y", { 1, 9, 9, 16 }, core::dtype::kFloat32);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 4, 4 });
        conv.AddAttribute("strides", SpineDims{ 4, 4 });
        conv.AddAttribute("pads", SpineDims{ 2, 2, 2, 2 });
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.patch_embed").empty());
    }

    // 3. High-channel mid-network NHWC conv (ic=32, no flatten, no NCHW transpose, no LUT).
    {
        SpineGraphTestBuilder b("mid_net_cnn");
        InitializerData       data;
        b.AddInput("x", { 1, 16, 16, 32 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 64, 32, 2, 2 }, core::dtype::kFloat32);
        data["w"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(64 * 32 * 2 * 2, 0.01f));
        b.AddOutput("y", { 1, 8, 8, 64 }, core::dtype::kFloat32);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 2, 2 });
        conv.AddAttribute("strides", SpineDims{ 2, 2 });
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.patch_embed").empty());
    }

    // 4. Static INT8 QDQ Conv2d with non-zero weight zero-point MUST NOT fuse.
    {
        SpineGraphTestBuilder b("int8_conv_nonzero_wzp");
        InitializerData       data;
        b.AddInput("x", { 1, 32, 32, 3 }, core::dtype::kInt8);
        b.AddInitializer("w", { 16, 3, 4, 4 }, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(16 * 3 * 4 * 4, 1));
        AddEncoding(b, data, "x", 0.05f, 0, {});
        AddEncoding(b, data, "w", 0.05f, 3, {});
        AddEncoding(b, data, "y", 0.1f, 0, {});
        b.AddTensor("xdq", { 1, 32, 32, 3 }, core::dtype::kFloat32);
        b.AddTensor("wdq", { 16, 3, 4, 4 }, core::dtype::kFloat32);
        b.AddTensor("cr", { 1, 8, 8, 16 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 8, 8, 16 }, core::dtype::kInt8);
        b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xdq" });
        b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wdq" });
        auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq" }, { "cr" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 4, 4 });
        conv.AddAttribute("strides", SpineDims{ 4, 4 });
        b.AddNode("qy", "QuantizeLinear", { "cr", "y_scale", "y_zero" }, { "y" });
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.patch_embed").empty());
        EXPECT_EQ(FindOps(*imported.program, "pd_op.conv2d").size(), 1U);
    }
}

TEST(PatchEmbedFusion, Pattern2MiniCpmDynamicLutAndResidualFusion) {
    // 1. Dynamic shape: frontend fuses u8 + LUT + Z-order [2,2,2,2] into pd_op.patch_embed.
    {
        auto [graph, data] = MakeMiniCpmGraph(/*dynamic_hw=*/true, /*with_residual=*/false, false);
        auto imported      = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));

        const auto pe_ops = FindOps(*imported.program, "pd_op.patch_embed");
        ASSERT_EQ(pe_ops.size(), 1U);
        const auto * pe = pe_ops[0];
        EXPECT_EQ(ReadStrAttr(pe, "data_format"), "NHWC");
        EXPECT_EQ(ReadStrAttr(pe, "output_format"), "LC");
        EXPECT_EQ(ReadInt64ArrayAttr(pe, "patch_size"), (std::vector<int64_t>{ 14, 14 }));
        EXPECT_EQ(ReadInt64ArrayAttr(pe, "merge_factors"), (std::vector<int64_t>{ 2, 2, 2, 2 }));
        ASSERT_EQ(pe->num_operands(), 9U);
        const auto norm_scale = ReadFloatArrayAttr(pe, "norm_scale");
        const auto norm_bias  = ReadFloatArrayAttr(pe, "norm_bias");
        ASSERT_EQ(norm_scale.size(), 1U);
        ASSERT_EQ(norm_bias.size(), 1U);
        EXPECT_NEAR(norm_scale[0], 1.0f / 127.5f, 1e-6f);
        EXPECT_NEAR(norm_bias[0], -1.0f, 1e-6f);
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.matmul").empty());
    }

    // 2. Static same-shape residual Add fuses into patch_embed_mmt4d(has_residual=true).
    {
        auto [graph, data] = MakeMiniCpmGraph(/*dynamic_hw=*/false, /*with_residual=*/true, /*broadcast=*/false);
        OptimizedGraph opt(std::move(graph), data, /*default_consumer=*/true);
        const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_EQ(ReadFloatArrayAttr(pe_ops[0], "norm_scale").size(), 1U);
        EXPECT_EQ(ReadFloatArrayAttr(pe_ops[0], "norm_bias").size(), 1U);
        EXPECT_TRUE(ReadBoolAttr(pe_ops[0], "has_residual"));
        EXPECT_EQ(pe_ops[0]->num_operands(), 10U);
        EXPECT_TRUE(static_cast<bool>(pe_ops[0]->operand_source(4)));
        EXPECT_TRUE(opt.Forward("pd_op.add").empty());
        EXPECT_EQ(opt.Prepared("pd_op.conv2d_mmt4d_pack_weight").size(), 1U);
        opt.ExpectInitIndependentOfInputs();
    }

    // 3. Broadcast residual [1, oc] vs [16, oc] MUST NOT fuse.
    {
        auto [graph, data] = MakeMiniCpmGraph(/*dynamic_hw=*/false, /*with_residual=*/true, /*broadcast=*/true);
        OptimizedGraph opt(std::move(graph), data, /*default_consumer=*/true);
        const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_FALSE(ReadBoolAttr(pe_ops[0], "has_residual"));
        EXPECT_EQ(opt.Forward("pd_op.add").size(), 1U);
    }

    // 4. Unprovable dynamic residual [-1, oc] MUST NOT fuse.
    {
        auto [graph, data] = MakeMiniCpmGraph(/*dynamic_hw=*/true, /*with_residual=*/true, /*broadcast=*/false);
        OptimizedGraph opt(std::move(graph), data, /*default_consumer=*/true);
        const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_FALSE(ReadBoolAttr(pe_ops[0], "has_residual"));
        EXPECT_EQ(opt.Forward("pd_op.add").size(), 1U);
    }
}

TEST(PatchEmbedFusion, Pattern2QwenTemporalRepeatFusesAndFoldsWeight) {
    // 1. Frontend matches temporal_repeat=2 and merge_factors=[2,2].
    {
        auto [graph, data] = MakeQwenGraph(/*dynamic_hw=*/true);
        auto imported      = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));

        const auto pe_ops = FindOps(*imported.program, "pd_op.patch_embed");
        ASSERT_EQ(pe_ops.size(), 1U);
        const auto * pe = pe_ops[0];
        EXPECT_EQ(ReadInt64ArrayAttr(pe, "patch_size"), (std::vector<int64_t>{ 16, 16 }));
        EXPECT_EQ(ReadInt64ArrayAttr(pe, "merge_factors"), (std::vector<int64_t>{ 2, 2 }));
        EXPECT_EQ(pe->attribute<pir::Int64Attribute>("temporal_repeat").data(), 2);
        EXPECT_EQ(ReadStrAttr(pe, "weight_format"), "OITHW");
        EXPECT_EQ(pir::ValueDims(pe->operand_source(1)), (std::vector<int64_t>{ 32, 3, 2, 16, 16 }));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.concat").empty());
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.matmul").empty());
    }

    // 2. Stage 2 folds T=2 weight into OIHW [32,3,16,16] with summed values 0.25 + 0.50 = 0.75.
    {
        auto [graph, data] = MakeQwenGraph(/*dynamic_hw=*/true);
        OptimizedGraph opt(std::move(graph), data, /*default_consumer=*/true);
        const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_EQ(ReadInt64ArrayAttr(pe_ops[0], "logical_weight_shape"), (std::vector<int64_t>{ 32, 3, 16, 16 }));
        const auto pack_ops = opt.Prepared("pd_op.conv2d_mmt4d_pack_weight");
        ASSERT_EQ(pack_ops.size(), 1U);
        const auto folded = opt.PreparedData(pack_ops[0]->operand_source(0));
        ASSERT_EQ(folded.size(), static_cast<size_t>(32 * 3 * 16 * 16));
        EXPECT_NEAR(folded.front(), 0.75, 1e-3);
        EXPECT_NEAR(folded.back(), 0.75, 1e-3);
        opt.ExpectInitIndependentOfInputs();
    }
}

TEST(PatchEmbedFusion, SchemaValidationRejectsInvalidContracts) {
    auto *     ctx = pir::IrContext::Instance();
    const auto f16 = pir::Float16Type::get(ctx);
    const auto f32 = pir::Float32Type::get(ctx);
    const auto u8  = pir::UInt8Type::get(ctx);
    auto       mk  = [&](pir::Type dt, const std::vector<int64_t> & dims) -> pir::Type {
        return paddle::dialect::DenseTensorType::get(ctx, dt, common::make_ddim(dims));
    };
    auto mk_arr = [&](const std::vector<int64_t> & vals) {
        std::vector<pir::Attribute> elems;
        for (int64_t v : vals) {
            elems.push_back(pir::Int64Attribute::get(ctx, v));
        }
        return pir::ArrayAttribute::get(ctx, elems);
    };
    auto mk_farr = [&](const std::vector<float> & vals) {
        std::vector<pir::Attribute> elems;
        for (float v : vals) {
            elems.push_back(pir::FloatAttribute::get(ctx, v));
        }
        return pir::ArrayAttribute::get(ctx, elems);
    };

    auto base_attrs = [&]() {
        pir::AttributeMap a;
        a["patch_size"]      = mk_arr({ 14, 14 });
        a["strides"]         = mk_arr({ 14, 14 });
        a["merge_factors"]   = mk_arr({});
        a["temporal_repeat"] = pir::Int64Attribute::get(ctx, 1);
        a["data_format"]     = pir::StrAttribute::get(ctx, "NHWC");
        a["weight_format"]   = pir::StrAttribute::get(ctx, "OIHW");
        a["output_format"]   = pir::StrAttribute::get(ctx, "NLC");
        a["precision"]       = pir::StrAttribute::get(ctx, "float");
        a["norm_scale"]      = mk_farr({});
        a["norm_bias"]       = mk_farr({});
        return a;
    };

    // 1. Non-divisible static H/W (20 % 14 != 0) must throw.
    {
        std::vector<pir::Type> ins(9);
        ins[0] = mk(f16, { 1, 20, 28, 3 });
        ins[1] = mk(f16, { 16, 3, 14, 14 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, base_attrs(), false), std::exception);
    }

    // 2. Odd-length merge_factors must throw.
    {
        auto attrs             = base_attrs();
        attrs["merge_factors"] = mk_arr({ 2, 2, 2 });
        std::vector<pir::Type> ins(9);
        ins[0] = mk(f16, { 1, 56, 56, 3 });
        ins[1] = mk(f16, { 16, 3, 14, 14 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, false), std::exception);
    }

    // 3. norm_scale/norm_bias with float input, mismatched length, non-finite float, or bad channel count must throw.
    {
        auto attrs          = base_attrs();
        attrs["norm_scale"] = mk_farr({ 1.0f / 127.5f });
        attrs["norm_bias"]  = mk_farr({ -1.0f });
        std::vector<pir::Type> ins(9);
        ins[0] = mk(f32, { 1, 28, 28, 3 });
        ins[1] = mk(f32, { 16, 3, 14, 14 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, false), std::exception);

        // Mismatched lengths on UINT8 input must throw.
        ins[0]              = mk(u8, { 1, 28, 28, 3 });
        attrs["norm_scale"] = mk_farr({ 1.0f, 1.0f, 1.0f });
        attrs["norm_bias"]  = mk_farr({ 0.0f });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, false), std::exception);

        // Channel count != 1 and != ic must throw.
        attrs["norm_scale"] = mk_farr({ 1.0f, 1.0f });
        attrs["norm_bias"]  = mk_farr({ 0.0f, 0.0f });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, false), std::exception);

        // Non-finite scale must throw.
        attrs["norm_scale"] = mk_farr({ std::numeric_limits<float>::infinity() });
        attrs["norm_bias"]  = mk_farr({ 0.0f });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, false), std::exception);
    }

    // 4. NHWC output with non-empty merge_factors must throw.
    {
        auto attrs             = base_attrs();
        attrs["merge_factors"] = mk_arr({ 2, 2 });
        attrs["output_format"] = pir::StrAttribute::get(ctx, "NHWC");
        attrs["norm_scale"]    = mk_farr({ 1.0f / 127.5f });
        attrs["norm_bias"]     = mk_farr({ -1.0f });
        std::vector<pir::Type> ins(9);
        ins[0] = mk(u8, { 1, 56, 56, 3 });
        ins[1] = mk(f16, { 16, 3, 14, 14 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, false), std::exception);
    }

    // 5. Malformed 2-input precision=="int8" must throw (requires full 9-slot QDQ schema).
    {
        auto attrs                = base_attrs();
        attrs["precision"]        = pir::StrAttribute::get(ctx, "int8");
        const auto             i8 = pir::Int8Type::get(ctx);
        std::vector<pir::Type> ins{ mk(i8, { 1, 28, 28, 3 }), mk(i8, { 16, 3, 14, 14 }) };
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, false), std::exception);
    }

    // 6. Non-square 1xP patch and single-axis merge [2, 1] are accepted by schema.
    {
        auto attrs             = base_attrs();
        attrs["patch_size"]    = mk_arr({ 1, 4 });
        attrs["strides"]       = mk_arr({ 1, 4 });
        attrs["merge_factors"] = mk_arr({ 2, 1 });
        std::vector<pir::Type> ins(9);
        ins[0]         = mk(f32, { 1, 4, 8, 3 });
        ins[1]         = mk(f32, { 16, 3, 1, 4 });
        const auto res = paddle::dialect::ValidatePatchEmbed(ins, attrs, true);
        EXPECT_EQ(res.out_dims, (std::vector<int64_t>{ 1, 8, 16 }));
    }

    // 7. PatchEmbedMmt4d rejects FP16 prepared bias on float, mismatched 10-slot flags,
    // and invalid INT8 epilogue/slot combinations; generated PatchEmbedMmt4dOp builder
    // works across all 4 float (norm, residual) combinations and INT8 HP/ordinary modes.
    {
        const auto i8        = pir::Int8Type::get(ctx);
        auto       mmt_attrs = [&](bool has_norm, bool has_res, const std::string & prec = "float", int64_t ep = 136,
                             phi::DataType od = phi::DataType::UNDEFINED) {
            pir::AttributeMap a;
            a["logical_weight_shape"] = mk_arr({ 16, 3, 4, 4 });
            a["merge_factors"]        = mk_arr({});
            a["data_format"]          = pir::StrAttribute::get(ctx, "NHWC");
            a["output_format"]        = pir::StrAttribute::get(ctx, "NLC");
            a["mb"]                   = pir::Int64Attribute::get(ctx, 16);
            a["nb"]                   = pir::Int64Attribute::get(ctx, 32);
            a["kb"]                   = pir::Int64Attribute::get(ctx, prec == "int8" ? 16 : 8);
            a["perm_inner"]           = pir::BoolAttribute::get(ctx, false);
            a["epilogue"]             = pir::Int64Attribute::get(ctx, ep);
            a["precision"]            = pir::StrAttribute::get(ctx, prec);
            a["has_residual"]         = pir::BoolAttribute::get(ctx, has_res);
            a["norm_scale"]           = has_norm ? mk_farr({ 1.0f / 127.5f }) : mk_farr({});
            a["norm_bias"]            = has_norm ? mk_farr({ -1.0f }) : mk_farr({});
            if (od != phi::DataType::UNDEFINED) {
                a["out_dtype"] = paddle::dialect::DataTypeAttribute::get(ctx, od);
            }
            return a;
        };

        // FP16 prepared bias must be rejected for float precision.
        {
            std::vector<pir::Type> ins(10);
            ins[0] = mk(f16, { 1, 8, 8, 3 });
            ins[1] = mk(f16, { 1, 1, 6, 32, 8 });
            ins[2] = mk(f16, { 16 });  // invalid: prepared bias must be FP32
            ins[3] = mk(f16, { 48 });
            EXPECT_THROW(paddle::dialect::ValidatePatchEmbedMmt4d(ins, mmt_attrs(false, false), true), std::exception);
        }

        // Residual flag must match slot 4 presence.
        {
            std::vector<pir::Type> ins(10);
            ins[0] = mk(f16, { 1, 8, 8, 3 });
            ins[1] = mk(f16, { 1, 1, 6, 32, 8 });
            ins[2] = mk(f32, { 16 });
            ins[3] = mk(f16, { 48 });
            EXPECT_THROW(paddle::dialect::ValidatePatchEmbedMmt4d(ins, mmt_attrs(false, true), true), std::exception);
            ins[4] = mk(f16, { 1, 4, 16 });
            EXPECT_THROW(paddle::dialect::ValidatePatchEmbedMmt4d(ins, mmt_attrs(false, false), true), std::exception);
        }

        // INT8 schema negative checks: temporal_repeat > 1 on patch_embed, missing x_scale on f32 x,
        // has_residual on int8 output, and mismatched HP/non-HP bias/scale dtypes.
        {
            auto attrs               = base_attrs();
            attrs["precision"]       = pir::StrAttribute::get(ctx, "int8");
            attrs["temporal_repeat"] = pir::Int64Attribute::get(ctx, 2);
            attrs["weight_format"]   = pir::StrAttribute::get(ctx, "OITHW");
            std::vector<pir::Type> ins(9);
            ins[0] = mk(i8, { 1, 8, 8, 3 });
            ins[1] = mk(i8, { 16, 3, 2, 4, 4 });
            ins[3] = mk(f32, { 1 });
            ins[4] = mk(i8, { 1 });
            ins[5] = mk(f32, { 16 });
            ins[6] = mk(i8, { 16 });
            ins[7] = mk(f32, { 1 });
            ins[8] = mk(i8, { 1 });
            EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, true), std::exception);
        }
        {
            // Ordinary INT8 requant with FP32 x but missing x_scale/x_zp MUST throw.
            const int64_t ep_req =
                paddle::dialect::SpineEpilogue::kAddBiasRelu | paddle::dialect::SpineEpilogue::kRequant;
            std::vector<pir::Type> ins(10);
            ins[0] = mk(f32, { 1, 8, 8, 3 });
            ins[1] = mk(i8, { 1, 1, 3, 32, 16 });
            ins[2] = mk(f32, { 16 });
            ins[3] = mk(i8, { 48 });
            ins[5] = mk(f32, { 16 });
            ins[6] = mk(pir::Int32Type::get(ctx), { 1, 32 });
            ins[7] = mk(i8, { 1 });
            EXPECT_THROW(paddle::dialect::ValidatePatchEmbedMmt4d(
                             ins, mmt_attrs(false, false, "int8", ep_req, phi::DataType::INT8), true),
                         std::exception);

            // Adding scalar x_scale & x_zp makes it valid.
            ins[8]         = mk(f32, { 1 });
            ins[9]         = mk(i8, { 1 });
            const auto res = paddle::dialect::ValidatePatchEmbedMmt4d(
                ins, mmt_attrs(false, false, "int8", ep_req, phi::DataType::INT8), true);
            EXPECT_EQ(res.out_dims, (std::vector<int64_t>{ 1, 4, 16 }));
            EXPECT_TRUE(res.out_dtype.isa<pir::Int8Type>());

            // INT8 output with has_residual=true MUST throw.
            ins[4] = mk(i8, { 1, 4, 16 });
            EXPECT_THROW(paddle::dialect::ValidatePatchEmbedMmt4d(
                             ins, mmt_attrs(false, true, "int8", ep_req, phi::DataType::INT8), true),
                         std::exception);
        }
        {
            // HP INT8 dequant with FP16 bias & scale and null corr/out_zp succeeds; adding corr throws.
            const int64_t ep_hp_deq = paddle::dialect::SpineEpilogue::kHpDequant |
                                      paddle::dialect::SpineEpilogue::kHpAddBias |
                                      paddle::dialect::SpineEpilogue::kRelu;
            std::vector<pir::Type> ins(10);
            ins[0]         = mk(i8, { 1, 8, 8, 3 });
            ins[1]         = mk(i8, { 1, 1, 3, 32, 16 });
            ins[2]         = mk(f16, { 16 });
            ins[3]         = mk(i8, { 48 });
            ins[5]         = mk(f16, { 16 });
            const auto res = paddle::dialect::ValidatePatchEmbedMmt4d(
                ins, mmt_attrs(false, false, "int8", ep_hp_deq, phi::DataType::FLOAT32), true);
            EXPECT_TRUE(res.out_dtype.isa<pir::Float32Type>());

            ins[6] = mk(pir::Int32Type::get(ctx), { 1, 32 });
            EXPECT_THROW(paddle::dialect::ValidatePatchEmbedMmt4d(
                             ins, mmt_attrs(false, false, "int8", ep_hp_deq, phi::DataType::FLOAT32), true),
                         std::exception);
        }

        // Build all 4 combinations with generated PatchEmbedMmt4dOp builder (10 fixed slots).
        paddle::dialect::RegisterOperatorDialect();
        for (bool has_norm : { false, true }) {
            for (bool has_res : { false, true }) {
                pir::Program prog(ctx);
                pir::Builder builder(ctx, prog.block());
                auto         x   = prog.block()->AddArg(mk(has_norm ? pir::Type(u8) : pir::Type(f16), { 1, 8, 8, 3 }));
                auto         w   = prog.block()->AddArg(mk(f16, { 1, 1, 6, 32, 8 }));
                auto         b   = prog.block()->AddArg(mk(f32, { 16 }));
                auto         p   = prog.block()->AddArg(mk(f16, { 48 }));
                pir::Value   res = has_res ? prog.block()->AddArg(mk(f16, { 1, 4, 16 })) : pir::Value{};
                std::vector<float> ns = has_norm ? std::vector<float>{ 1.0f / 127.5f } : std::vector<float>{};
                std::vector<float> nb = has_norm ? std::vector<float>{ -1.0f } : std::vector<float>{};
                auto               op = builder.Build<paddle::dialect::PatchEmbedMmt4dOp>(
                    x, w, b, p, res, pir::Value{}, pir::Value{}, pir::Value{}, pir::Value{}, pir::Value{},
                    std::vector<int64_t>{ 16, 3, 4, 4 }, std::vector<int64_t>{}, std::string("NHWC"),
                    std::string("NLC"), int64_t(16), int64_t(32), int64_t(8), false, int64_t(136), std::string("float"),
                    has_res, ns, nb, phi::DataType::FLOAT16);
                EXPECT_EQ(op->num_operands(), 10U);
                EXPECT_EQ(static_cast<bool>(op->operand_source(4)), has_res);
                EXPECT_EQ(ReadFloatArrayAttr(op, "norm_scale"), ns);
                EXPECT_EQ(ReadFloatArrayAttr(op, "norm_bias"), nb);
                EXPECT_EQ(pir::ValueDims(op.result(0)), (std::vector<int64_t>{ 1, 4, 16 }));
            }
        }
    }
}

TEST(PatchEmbedFusion, CodexCounterexamplesAndGeneralizations) {
    // 1. Dynamic Conv2d without proven H/W divisibility MUST NOT fuse even with downstream flatten.
    {
        SpineGraphTestBuilder b("dyn_conv_nondiv");
        InitializerData       data;
        b.AddInput("x", { 1, core::kSpineDynamicDim, core::kSpineDynamicDim, 3 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 16, 3, 2, 2 }, core::dtype::kFloat32);
        data["w"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(16 * 3 * 4, 0.05f));
        AddI64Init(b, data, "rshape", { 0, -1, 16 });
        b.AddTensor("c", { 1, -1, -1, 16 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, -1, 16 }, core::dtype::kFloat32);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "c" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 2, 2 });
        conv.AddAttribute("strides", SpineDims{ 2, 2 });
        b.AddNode("rs", "Reshape", { "c", "rshape" }, { "y" });

        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.patch_embed").empty());
        EXPECT_EQ(FindOps(*imported.program, "pd_op.conv2d").size(), 1U);
    }

    // 2. Dynamic batch regrouping Reshape ([N, Hp, Wp, OC] -> [N/2, 2*Hp*Wp, OC]) MUST NOT fuse.
    {
        SpineGraphTestBuilder b("dyn_batch_regroup");
        InitializerData       data;
        b.AddInput("x", { core::kSpineDynamicDim, 4, 4, 3 }, core::dtype::kFloat32);
        b.AddInput("rshape", { 3 }, core::dtype::kInt64);
        b.AddInitializer("w", { 16, 3, 2, 2 }, core::dtype::kFloat32);
        data["w"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(16 * 3 * 4, 0.05f));
        b.AddTensor("c", { -1, 2, 2, 16 }, core::dtype::kFloat32);
        b.AddOutput("y", { -1, -1, 16 }, core::dtype::kFloat32);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "c" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 2, 2 });
        conv.AddAttribute("strides", SpineDims{ 2, 2 });
        b.AddNode("rs", "Reshape", { "c", "rshape" }, { "y" });

        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        // Even if Conv itself fuses to NHWC PatchEmbed (ic=3 < 8), the dynamic Reshape MUST NOT be folded!
        EXPECT_EQ(FindOps(*imported.program, "pd_op.reshape").size(), 1U);
    }

    // 3. Direct NCHW Conv2d (without upstream Transpose) MUST NOT fuse into NHWC PatchEmbed.
    {
        SpineGraphTestBuilder b("direct_nchw_conv");
        InitializerData       data;
        b.AddInput("x", { 1, 3, 8, 8 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 16, 3, 2, 2 }, core::dtype::kFloat32);
        data["w"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(16 * 3 * 4, 0.05f));
        b.AddOutput("y", { 1, 16, 4, 4 }, core::dtype::kFloat32);
        auto & conv = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.AddAttribute("kernel_shape", SpineDims{ 2, 2 });
        conv.AddAttribute("strides", SpineDims{ 2, 2 });

        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.patch_embed").empty());
        EXPECT_EQ(FindOps(*imported.program, "pd_op.conv2d").size(), 1U);
    }

    // 4. Qwen temporal_repeat=2 whose FP16 weight sum overflows (40000 + 40000 > 65504)
    // MUST NOT fuse in Stage 1 and MUST survive full Default optimization via original MatMul chain.
    {
        auto [graph, data] = MakeQwenGraph(/*dynamic_hw=*/false, /*oc=*/16);
        data["w2d"]        = FloatBytes(core::dtype::kFloat16, std::vector<float>(16 * 1536, 40000.0f));
        OptimizedGraph opt(std::move(graph), data, /*default_consumer=*/true);
        EXPECT_TRUE(opt.Forward("pd_op.patch_embed_mmt4d").empty());
        EXPECT_FALSE(opt.Forward("pd_op.matmul_mmt4d_constant").empty());
    }

    // 5. Non-square 1x4 Conv2d patchify + mixed-precision UINT8 -> FP32 norm([1,3]) -> FP16 Cast fuses into 1 op.
    {
        SpineGraphTestBuilder b("nonsquare_mixed_prec_lut");
        InitializerData       data;
        b.AddInput("x", { 1, 8, 16, 3 }, core::dtype::kUInt8);
        b.AddInitializer("mean", { 1, 3 }, core::dtype::kFloat32);
        b.AddInitializer("inv", { 1, 3 }, core::dtype::kFloat32);
        data["mean"] = FloatBytes(core::dtype::kFloat32, { 120.0f, 125.0f, 130.0f });
        data["inv"]  = FloatBytes(core::dtype::kFloat32, { 1.0f / 64.0f, 1.0f / 64.0f, 1.0f / 64.0f });
        b.AddInitializer("w", { 16, 3, 1, 4 }, core::dtype::kFloat16);
        data["w"] = FloatBytes(core::dtype::kFloat16, std::vector<float>(16 * 3 * 4, 0.02f));
        AddI64Init(b, data, "rshape", { 1, 32, 16 });

        b.AddTensor("x32", { 1, 8, 16, 3 }, core::dtype::kFloat32);
        b.AddTensor("xs", { 1, 8, 16, 3 }, core::dtype::kFloat32);
        b.AddTensor("xm", { 1, 8, 16, 3 }, core::dtype::kFloat32);
        b.AddTensor("x16", { 1, 8, 16, 3 }, core::dtype::kFloat16);
        b.AddTensor("cn", { 1, 8, 4, 16 }, core::dtype::kFloat16);
        b.AddOutput("y", { 1, 32, 16 }, core::dtype::kFloat16);

        b.AddNode("c0", "Cast", { "x" }, { "x32" }).AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT));
        b.AddNode("sub", "Sub", { "x32", "mean" }, { "xs" });
        b.AddNode("mul", "Mul", { "xs", "inv" }, { "xm" });
        b.AddNode("c1", "Cast", { "xm" }, { "x16" })
            .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
        auto & conv     = b.AddNode("conv", "Conv", { "x16", "w" }, { "cn" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 1, 4 });
        conv.AddAttribute("strides", SpineDims{ 1, 4 });
        b.AddNode("rs", "Reshape", { "cn", "rshape" }, { "y" });

        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        const auto pe_ops = FindOps(*imported.program, "pd_op.patch_embed");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_EQ(ReadInt64ArrayAttr(pe_ops[0], "patch_size"), (std::vector<int64_t>{ 1, 4 }));
        const auto norm_scale = ReadFloatArrayAttr(pe_ops[0], "norm_scale");
        const auto norm_bias  = ReadFloatArrayAttr(pe_ops[0], "norm_bias");
        ASSERT_EQ(norm_scale.size(), 3U);
        ASSERT_EQ(norm_bias.size(), 3U);
        EXPECT_NEAR(norm_scale[0], 1.0f / 64.0f, 1e-6f);
        EXPECT_NEAR(norm_bias[0], -120.0f / 64.0f, 1e-6f);
        EXPECT_NEAR(norm_scale[1] * 189.0f + norm_bias[1], 1.0f, 1e-5f);
        EXPECT_NEAR(norm_scale[2] * 66.0f + norm_bias[2], -1.0f, 1e-5f);
    }
}

TEST(PatchEmbedFusion, Int8VitRequantSwinDequantHpAndNegativeControls) {
    auto add_f32_scalar = [](SpineGraphTestBuilder & b, InitializerData & d, const std::string & name, float v) {
        b.AddInitializer(name, { 1 }, core::dtype::kFloat32);
        d[name] = FloatBytes(core::dtype::kFloat32, { v });
    };
    auto add_i8_scalar = [](SpineGraphTestBuilder & b, InitializerData & d, const std::string & name, int8_t v) {
        b.AddInitializer(name, { 1 }, core::dtype::kInt8);
        d[name] = { static_cast<uint8_t>(v) };
    };
    auto add_i8_vec = [](SpineGraphTestBuilder & b, InitializerData & d, const std::string & name,
                         const SpineDims & shape, int8_t val) {
        b.AddInitializer(name, shape, core::dtype::kInt8);
        int64_t n = 1;
        for (int64_t s : shape) {
            n *= s;
        }
        d[name] = std::vector<uint8_t>(static_cast<size_t>(n), static_cast<uint8_t>(val));
    };

    // 1. ViT-style INT8 Requant: Q(f32->i8) -> DQ -> Transpose[0,2,3,1] -> Conv(16x16 s16) -> Q -> Reshape([1,16,32]).
    {
        auto make_vit_int8 = [&](float w_scale_val) {
            SpineGraphTestBuilder b("vit_int8");
            InitializerData       data;
            constexpr int64_t     kOc = 32;
            b.AddInput("x", { 1, 3, 64, 64 }, core::dtype::kFloat32);
            add_f32_scalar(b, data, "xs", 0.02f);
            add_i8_scalar(b, data, "xz", -12);
            add_i8_vec(b, data, "w_q", { kOc, 3, 16, 16 }, 3);
            b.AddInitializer("ws", { kOc }, core::dtype::kFloat32);
            data["ws"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(kOc, w_scale_val));
            add_i8_vec(b, data, "wz", { kOc }, 0);
            b.AddInitializer("bias", { kOc }, core::dtype::kFloat32);
            data["bias"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(kOc, 0.1f));
            add_f32_scalar(b, data, "os", 0.05f);
            add_i8_scalar(b, data, "oz", 7);
            AddI64Init(b, data, "rshape", { 1, 16, kOc });

            b.AddTensor("xq", { 1, 3, 64, 64 }, core::dtype::kInt8);
            b.AddTensor("xdq", { 1, 3, 64, 64 }, core::dtype::kFloat32);
            b.AddTensor("xt", { 1, 64, 64, 3 }, core::dtype::kFloat32);
            b.AddTensor("wdq", { kOc, 3, 16, 16 }, core::dtype::kFloat32);
            b.AddTensor("c_out", { 1, 4, 4, kOc }, core::dtype::kFloat32);
            b.AddTensor("c_q", { 1, 4, 4, kOc }, core::dtype::kInt8);
            b.AddOutput("y", { 1, 16, kOc }, core::dtype::kInt8);

            b.AddNode("q_in", "QuantizeLinear", { "x", "xs", "xz" }, { "xq" });
            b.AddNode("dq_in", "DequantizeLinear", { "xq", "xs", "xz" }, { "xdq" });
            b.AddNode("t_in", "Transpose", { "xdq" }, { "xt" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
            b.AddNode("dq_w", "DequantizeLinear", { "w_q", "ws", "wz" }, { "wdq" }).AddAttribute("axis", 0);
            auto & conv     = b.AddNode("conv", "Conv", { "xt", "wdq", "bias" }, { "c_out" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("kernel_shape", SpineDims{ 16, 16 });
            conv.AddAttribute("strides", SpineDims{ 16, 16 });
            b.AddNode("q_out", "QuantizeLinear", { "c_out", "os", "oz" }, { "c_q" });
            b.AddNode("rs", "Reshape", { "c_q", "rshape" }, { "y" });
            return std::make_pair(b.Build(), std::move(data));
        };

        // Frontend fusion absorbs Q + Transpose + Conv + Reshape into 1 INT8 PatchEmbed with FP32 x.
        {
            auto [g, d]   = make_vit_int8(0.01f);
            auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*g, d);
            cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
            const auto pe_ops = FindOps(*imported.program, "pd_op.patch_embed");
            ASSERT_EQ(pe_ops.size(), 1U);
            EXPECT_EQ(ReadStrAttr(pe_ops[0], "precision"), "int8");
            EXPECT_EQ(ReadStrAttr(pe_ops[0], "data_format"), "NCHW");
            EXPECT_EQ(ReadStrAttr(pe_ops[0], "output_format"), "NLC");
            EXPECT_TRUE(pir::ValueDtype(pe_ops[0]->operand_source(0)).isa<pir::Float32Type>());
            EXPECT_TRUE(pir::ValueDtype(pe_ops[0]->result(0)).isa<pir::Int8Type>());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.quantize_linear").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.transpose").empty());
            EXPECT_TRUE(FindOps(*imported.program, "pd_op.conv2d").empty());
        }

        // Full Default specialization lowers to 10-slot patch_embed_mmt4d with HP epilogue when scale is HP-safe
        // (0.02 * 0.01 / 0.05 = 0.004 in [2^-8, 65504/(127^2*768)=0.00529]): 32x32x16 on IME2 (K3), 8x16x8 on IME1.
        const auto caps     = DefaultTestCapabilities();
        const bool has_ime2 = caps.HasIme2() && caps.VlenBits() == 1024;
        {
            auto [g, d] = make_vit_int8(0.01f);
            OptimizedGraph opt(std::move(g), d, /*default_consumer=*/true);
            const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
            ASSERT_EQ(pe_ops.size(), 1U);
            EXPECT_EQ(pe_ops[0]->num_operands(), 10U);
            EXPECT_EQ(ReadStrAttr(pe_ops[0], "precision"), "int8");
            EXPECT_EQ(ReadStrAttr(pe_ops[0], "data_format"), "NCHW");
            EXPECT_TRUE(static_cast<bool>(pe_ops[0]->operand_source(5)));  // quant_scale
            EXPECT_TRUE(static_cast<bool>(pe_ops[0]->operand_source(8)));  // x_scale
            EXPECT_TRUE(static_cast<bool>(pe_ops[0]->operand_source(9)));  // x_zp
            EXPECT_EQ(pe_ops[0]->attribute<pir::Int64Attribute>("mb").data(), has_ime2 ? 32 : 8);
            EXPECT_EQ(pe_ops[0]->attribute<pir::Int64Attribute>("nb").data(), has_ime2 ? 32 : 16);
            EXPECT_EQ(pe_ops[0]->attribute<pir::Int64Attribute>("kb").data(), has_ime2 ? 16 : 8);
            EXPECT_FALSE(static_cast<bool>(pe_ops[0]->operand_source(6)));  // HP folds correction into bias
            EXPECT_FALSE(static_cast<bool>(pe_ops[0]->operand_source(7)));  // HP folds out_zp into bias
            EXPECT_FALSE(opt.Prepared("pd_op.colsum_colscale_hp").empty());
            EXPECT_FALSE(opt.Prepared("pd_op.matmul_mmt4d_pack_weight").empty());
        }

        // Unsafe requant scale (0.02 * 0.015 / 0.05 = 0.006 > 0.00529) safely falls back to ordinary INT8
        // (16x32x16 on IME2 / 8x16x8 on IME1).
        {
            auto [g, d] = make_vit_int8(0.015f);
            OptimizedGraph opt(std::move(g), d, /*default_consumer=*/true);
            const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
            ASSERT_EQ(pe_ops.size(), 1U);
            EXPECT_EQ(pe_ops[0]->attribute<pir::Int64Attribute>("mb").data(), has_ime2 ? 16 : 8);
            EXPECT_EQ(pe_ops[0]->attribute<pir::Int64Attribute>("nb").data(), has_ime2 ? 32 : 16);
            EXPECT_EQ(pe_ops[0]->attribute<pir::Int64Attribute>("kb").data(), has_ime2 ? 16 : 8);
            EXPECT_TRUE(static_cast<bool>(pe_ops[0]->operand_source(6)));  // quant_correction
            EXPECT_TRUE(static_cast<bool>(pe_ops[0]->operand_source(7)));  // quant_out_zp
            EXPECT_FALSE(opt.Prepared("pd_op.col_sum").empty());
            EXPECT_FALSE(opt.Prepared("pd_op.col_scale").empty());
        }

        // TileCompiler lowers INT8 ViT patch_embed_mmt4d (both HP and ordinary) to whole_operator EmitC.
        for (float ws : { 0.01f, 0.015f }) {
            auto [g, d]   = make_vit_int8(ws);
            auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*g, d);
            cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::TileFrontendOptions(1));
            ASSERT_EQ(FindOps(*imported.program, "pd_op.patch_embed").size(), 1U);

            cinn::hlir::framework::TileCompilerOption tc_opt;
            tc_opt.target          = DefaultTestTarget();
            tc_opt.num_threads     = 2;
            tc_opt.compile_threads = 1;
            auto lowered           = cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, tc_opt);
            cinn::backends::SpineEmitCHostConfig cfg;
            cfg.region_id                     = 0x2;
            cfg.grid_size                     = 2;
            cfg.arch                          = spert::backend_info(spert::default_backend()).core_arch_id;
            cfg.input_tensor_count            = static_cast<int64_t>(imported.inputs.size());
            cfg.initializer_tensor_count      = static_cast<int64_t>(imported.constant_bindings.sources.size());
            cfg.output_tensor_count           = static_cast<int64_t>(imported.outputs.size());
            const auto                    req = cinn::backends::BuildSpineEmitCRequest(lowered, cfg);
            cinn::backends::CodeGenCSpine codegen(tc_opt.target);
            const auto                    unit = codegen.CompileSpine(lowered.module, req);
            EXPECT_NE(unit.forward_source.find("PatchEmbedPrepare"), std::string::npos);
            EXPECT_NE(unit.forward_source.find("PatchEmbedForward"), std::string::npos);
            EXPECT_NE(unit.forward_source.find("precision=int8"), std::string::npos);
        }
    }

    // 2. Swin-style INT8 Real-Output Dequant (Transpose -> Q order) + trailing float Residual Add.
    {
        SpineGraphTestBuilder b("swin_int8_dequant_add");
        InitializerData       data;
        constexpr int64_t     kOc = 32;
        b.AddInput("x", { 1, 3, 16, 16 }, core::dtype::kFloat32);
        b.AddInput("pos", { 1, 16, kOc }, core::dtype::kFloat32);
        add_f32_scalar(b, data, "xs", 0.03f);
        add_i8_scalar(b, data, "xz", 5);
        add_i8_vec(b, data, "w_q", { kOc, 3, 4, 4 }, 2);
        b.AddInitializer("ws", { kOc }, core::dtype::kFloat32);
        data["ws"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(kOc, 0.02f));
        add_i8_vec(b, data, "wz", { kOc }, 0);
        b.AddInitializer("bias", { kOc }, core::dtype::kFloat32);
        data["bias"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(kOc, 0.05f));
        AddI64Init(b, data, "rshape", { 1, 16, kOc });

        b.AddTensor("xt", { 1, 16, 16, 3 }, core::dtype::kFloat32);
        b.AddTensor("xq", { 1, 16, 16, 3 }, core::dtype::kInt8);
        b.AddTensor("xdq", { 1, 16, 16, 3 }, core::dtype::kFloat32);
        b.AddTensor("wdq", { kOc, 3, 4, 4 }, core::dtype::kFloat32);
        b.AddTensor("c_out", { 1, 4, 4, kOc }, core::dtype::kFloat32);
        b.AddTensor("tok", { 1, 16, kOc }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 16, kOc }, core::dtype::kFloat32);

        b.AddNode("t_in", "Transpose", { "x" }, { "xt" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
        b.AddNode("q_in", "QuantizeLinear", { "xt", "xs", "xz" }, { "xq" });
        b.AddNode("dq_in", "DequantizeLinear", { "xq", "xs", "xz" }, { "xdq" });
        b.AddNode("dq_w", "DequantizeLinear", { "w_q", "ws", "wz" }, { "wdq" }).AddAttribute("axis", 0);
        auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 4, 4 });
        conv.AddAttribute("strides", SpineDims{ 4, 4 });
        b.AddNode("rs", "Reshape", { "c_out", "rshape" }, { "tok" });
        b.AddNode("add", "Add", { "tok", "pos" }, { "y" });

        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "precision"), "int8");
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "data_format"), "NCHW");
        EXPECT_TRUE(pir::ValueDtype(pe_ops[0]->operand_source(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pir::ValueDtype(pe_ops[0]->result(0)).isa<pir::Float32Type>());
        EXPECT_TRUE(pe_ops[0]->attribute<pir::BoolAttribute>("has_residual").data());
        EXPECT_TRUE(static_cast<bool>(pe_ops[0]->operand_source(4)));
        EXPECT_TRUE(opt.Forward("pd_op.add").empty());
    }

    // 3. Negative control: mismatched Q scale vs Conv x_scale must NOT absorb QuantizeLinear,
    // while still cleanly fusing Transpose + Conv into an i8-input PatchEmbed.
    {
        SpineGraphTestBuilder b("int8_mismatch_q");
        InitializerData       data;
        constexpr int64_t     kOc = 16;
        b.AddInput("x", { 1, 3, 16, 16 }, core::dtype::kFloat32);
        add_f32_scalar(b, data, "qs1", 0.02f);
        add_f32_scalar(b, data, "qs2", 0.04f);
        add_i8_scalar(b, data, "xz", 0);
        add_i8_vec(b, data, "w_q", { kOc, 3, 4, 4 }, 1);
        b.AddInitializer("ws", { kOc }, core::dtype::kFloat32);
        data["ws"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(kOc, 0.01f));
        add_i8_vec(b, data, "wz", { kOc }, 0);
        add_f32_scalar(b, data, "os", 0.05f);
        add_i8_scalar(b, data, "oz", 0);

        b.AddTensor("xq", { 1, 3, 16, 16 }, core::dtype::kInt8);
        b.AddTensor("xdq", { 1, 3, 16, 16 }, core::dtype::kFloat32);
        b.AddTensor("xt", { 1, 16, 16, 3 }, core::dtype::kFloat32);
        b.AddTensor("wdq", { kOc, 3, 4, 4 }, core::dtype::kFloat32);
        b.AddTensor("c_out", { 1, 4, 4, kOc }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 4, 4, kOc }, core::dtype::kInt8);

        b.AddNode("q_in", "QuantizeLinear", { "x", "qs1", "xz" }, { "xq" });
        b.AddNode("dq_in", "DequantizeLinear", { "xq", "qs2", "xz" }, { "xdq" });
        b.AddNode("t_in", "Transpose", { "xdq" }, { "xt" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
        b.AddNode("dq_w", "DequantizeLinear", { "w_q", "ws", "wz" }, { "wdq" }).AddAttribute("axis", 0);
        auto & conv     = b.AddNode("conv", "Conv", { "xt", "wdq" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 4, 4 });
        conv.AddAttribute("strides", SpineDims{ 4, 4 });
        b.AddNode("q_out", "QuantizeLinear", { "c_out", "os", "oz" }, { "y" });

        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*b.Build(), data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::DefaultFrontendOptions(1));
        const auto pe_ops = FindOps(*imported.program, "pd_op.patch_embed");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_TRUE(pir::ValueDtype(pe_ops[0]->operand_source(0)).isa<pir::Int8Type>());
        EXPECT_EQ(FindOps(*imported.program, "pd_op.quantize_linear").size(), 1U);
    }

    // 4. Negative control: broadcast Add after INT8 Dequant patch_embed_mmt4d must NOT fuse as residual.
    {
        SpineGraphTestBuilder b("int8_bcast_add_no_fuse");
        InitializerData       data;
        constexpr int64_t     kOc = 16;
        b.AddInput("x", { 1, 3, 16, 16 }, core::dtype::kFloat32);
        b.AddInput("bias_bcast", { 1, 1, kOc }, core::dtype::kFloat32);
        add_f32_scalar(b, data, "xs", 0.02f);
        add_i8_scalar(b, data, "xz", 0);
        add_i8_vec(b, data, "w_q", { kOc, 3, 4, 4 }, 1);
        b.AddInitializer("ws", { kOc }, core::dtype::kFloat32);
        data["ws"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(kOc, 0.01f));
        add_i8_vec(b, data, "wz", { kOc }, 0);
        b.AddInitializer("bias", { kOc }, core::dtype::kFloat32);
        data["bias"] = FloatBytes(core::dtype::kFloat32, std::vector<float>(kOc, 0.05f));
        AddI64Init(b, data, "rshape", { 1, 16, kOc });

        b.AddTensor("xt", { 1, 16, 16, 3 }, core::dtype::kFloat32);
        b.AddTensor("xq", { 1, 16, 16, 3 }, core::dtype::kInt8);
        b.AddTensor("xdq", { 1, 16, 16, 3 }, core::dtype::kFloat32);
        b.AddTensor("wdq", { kOc, 3, 4, 4 }, core::dtype::kFloat32);
        b.AddTensor("c_out", { 1, 4, 4, kOc }, core::dtype::kFloat32);
        b.AddTensor("tok", { 1, 16, kOc }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, 16, kOc }, core::dtype::kFloat32);

        b.AddNode("t_in", "Transpose", { "x" }, { "xt" }).AddAttribute("perm", SpineDims{ 0, 2, 3, 1 });
        b.AddNode("q_in", "QuantizeLinear", { "xt", "xs", "xz" }, { "xq" });
        b.AddNode("dq_in", "DequantizeLinear", { "xq", "xs", "xz" }, { "xdq" });
        b.AddNode("dq_w", "DequantizeLinear", { "w_q", "ws", "wz" }, { "wdq" }).AddAttribute("axis", 0);
        auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 4, 4 });
        conv.AddAttribute("strides", SpineDims{ 4, 4 });
        b.AddNode("rs", "Reshape", { "c_out", "rshape" }, { "tok" });
        b.AddNode("add", "Add", { "tok", "bias_bcast" }, { "y" });

        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_FALSE(pe_ops[0]->attribute<pir::BoolAttribute>("has_residual").data());
        EXPECT_FALSE(static_cast<bool>(pe_ops[0]->operand_source(4)));
        EXPECT_EQ(opt.Forward("pd_op.add").size(), 1U);
    }
}

}  // namespace spacemit::optimizer_test
