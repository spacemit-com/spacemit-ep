// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h"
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

    // 2. TileFrontendOptions leaves fuse_patch_embed disabled in Stage 1.
    {
        auto [graph, data] = MakeVitFp16Graph();
        auto imported      = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported, cinn::tile_compiler::TileFrontendOptions(1));
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.patch_embed").empty());
        EXPECT_EQ(FindOps(*imported.program, "pd_op.conv2d").size(), 1U);
    }

    // 3. Full Default optimization specializes to patch_embed_mmt4d with NCHW matmul pack in module_init.
    {
        auto [graph, data] = MakeVitFp16Graph();
        OptimizedGraph opt(std::move(graph), data, /*default_consumer=*/true);
        const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "data_format"), "NCHW");
        EXPECT_EQ(ReadStrAttr(pe_ops[0], "output_format"), "NLC");
        EXPECT_FALSE(ReadBoolAttr(pe_ops[0], "has_lut"));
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

    // 4. Static INT8 QDQ Conv2d stays untouched in Stage 1.
    {
        SpineGraphTestBuilder b("int8_conv");
        InitializerData       data;
        b.AddInput("x", { 1, 32, 32, 3 }, core::dtype::kInt8);
        b.AddInitializer("w", { 16, 3, 4, 4 }, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(16 * 3 * 4 * 4, 1));
        AddEncoding(b, data, "x", 0.05f, 0, {});
        AddEncoding(b, data, "w", 0.05f, 0, {});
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
        ASSERT_GE(pe->num_operands(), 10U);
        ASSERT_TRUE(static_cast<bool>(pe->operand_source(9)));
        const auto lut = imported.tensor_data.Read(pe->operand_source(9));
        ASSERT_EQ(lut.size(), 256U);
        EXPECT_NEAR(lut[0], -1.0, 1e-3);
        EXPECT_NEAR(lut[255], 1.0, 1e-3);
        EXPECT_TRUE(FindOps(*imported.program, "pd_op.matmul").empty());
    }

    // 2. Static same-shape residual Add fuses into patch_embed_mmt4d(has_residual=true).
    {
        auto [graph, data] = MakeMiniCpmGraph(/*dynamic_hw=*/false, /*with_residual=*/true, /*broadcast=*/false);
        OptimizedGraph opt(std::move(graph), data, /*default_consumer=*/true);
        const auto     pe_ops = opt.Forward("pd_op.patch_embed_mmt4d");
        ASSERT_EQ(pe_ops.size(), 1U);
        EXPECT_TRUE(ReadBoolAttr(pe_ops[0], "has_lut"));
        EXPECT_TRUE(ReadBoolAttr(pe_ops[0], "has_residual"));
        EXPECT_EQ(pe_ops[0]->num_operands(), 6U);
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
        return a;
    };

    // 1. Non-divisible static H/W (20 % 14 != 0) must throw.
    {
        std::vector<pir::Type> ins(10);
        ins[0] = mk(f16, { 1, 20, 28, 3 });
        ins[1] = mk(f16, { 16, 3, 14, 14 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, base_attrs(), false), std::exception);
    }

    // 2. Odd-length merge_factors must throw.
    {
        auto attrs             = base_attrs();
        attrs["merge_factors"] = mk_arr({ 2, 2, 2 });
        std::vector<pir::Type> ins(10);
        ins[0] = mk(f16, { 1, 56, 56, 3 });
        ins[1] = mk(f16, { 16, 3, 14, 14 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, false), std::exception);
    }

    // 3. norm_lut with float input must throw.
    {
        std::vector<pir::Type> ins(10);
        ins[0] = mk(f32, { 1, 28, 28, 3 });
        ins[1] = mk(f32, { 16, 3, 14, 14 });
        ins[9] = mk(f32, { 1, 256 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, base_attrs(), false), std::exception);
    }

    // 4. NHWC output with non-empty merge_factors must throw.
    {
        auto attrs             = base_attrs();
        attrs["merge_factors"] = mk_arr({ 2, 2 });
        attrs["output_format"] = pir::StrAttribute::get(ctx, "NHWC");
        std::vector<pir::Type> ins(10);
        ins[0] = mk(u8, { 1, 56, 56, 3 });
        ins[1] = mk(f16, { 16, 3, 14, 14 });
        ins[9] = mk(f16, { 1, 256 });
        EXPECT_THROW(paddle::dialect::ValidatePatchEmbed(ins, attrs, false), std::exception);
    }
}

}  // namespace spacemit::optimizer_test
