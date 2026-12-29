// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <string>
#include <vector>

#include "optimizer_test_utils.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_conv_add_fusion_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/frontend/passes_infer_shape.h"

namespace spacemit::optimizer_test {
namespace {

struct ResidualGraph {
    std::unique_ptr<framework::SpineGraph> graph;
    InitializerData                        data;
};

enum class ResidualUse { Normal, View };

ResidualGraph MakeResidualGraph(bool        reverse    = false,
                                bool        export_res = false,
                                ResidualUse use        = ResidualUse::Normal,
                                int64_t     kernel     = 1,
                                bool        dyn_batch  = false) {
    SpineGraphTestBuilder b("optimizer_conv_add");
    InitializerData       data;
    const SpineDims       x{ dyn_batch ? core::kSpineDynamicDim : 1, 3, 5, 3 },
        y{ dyn_batch ? core::kSpineDynamicDim : 1, 3, 5, 5 };
    b.AddInput("x", x, core::dtype::kInt8);
    b.AddInput("res_r", y, core::dtype::kFloat32);
    b.AddInitializer("w", { 5, 3, kernel, kernel }, core::dtype::kInt8);
    b.AddInitializer("bias", { 5 }, core::dtype::kFloat32);
    data["w"]    = Bytes(std::vector<int8_t>(15 * kernel * kernel, 1));
    data["bias"] = Bytes(std::vector<float>(5, .0625f));
    AddEncoding(b, data, "x", .125f, 3, {});
    AddEncoding(b, data, "w", .5f, 0, {});
    AddEncoding(b, data, "c", .5f, -3, {});
    AddEncoding(b, data, "r", .125f, 7, {});
    AddEncoding(b, data, "y", .125f, -8, {});
    b.AddTensor("xdq", x, core::dtype::kFloat32);
    b.AddTensor("wdq", { 5, 3, kernel, kernel }, core::dtype::kFloat32);
    for (const auto * n : { "cr", "cd", "rd", "sum" }) {
        b.AddTensor(n, y, core::dtype::kFloat32);
    }
    b.AddTensor("cq", y, core::dtype::kInt8);
    b.AddTensor("rq", y, core::dtype::kInt8);
    b.AddOutput("y", y, core::dtype::kInt8);
    b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xdq" });
    b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wdq" });
    auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "cr" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", SpineDims{ kernel, kernel });
    conv.AddAttribute("pads", SpineDims(4, kernel / 2));
    b.AddNode("qc", "QuantizeLinear", { "cr", "c_scale", "c_zero" }, { "cq" });
    b.AddNode("dc", "DequantizeLinear", { "cq", "c_scale", "c_zero" }, { "cd" });
    b.AddNode("qr", "QuantizeLinear", { "res_r", "r_scale", "r_zero" }, { "rq" });
    b.AddNode("dr", "DequantizeLinear", { "rq", "r_scale", "r_zero" }, { "rd" });
    b.AddNode("add", "Add", reverse ? std::vector<std::string>{ "rd", "cd" } : std::vector<std::string>{ "cd", "rd" },
              { "sum" });
    b.AddNode("qy", "QuantizeLinear", { "sum", "y_scale", "y_zero" }, { "y" });
    if (use == ResidualUse::View) {
        AddI64Init(b, data, "vs", { 1, 15, 5 });
        b.AddTensor("rv", { 1, 15, 5 }, core::dtype::kInt8);
        b.AddOutput("obs", { 1, 15, 5 }, core::dtype::kFloat32);
        b.AddNode("view", "Reshape", { "rq", "vs" }, { "rv" });
        b.AddNode("obs", "Cast", { "rv" }, { "obs" }).AddAttribute("to", 1);
    }
    if (export_res) {
        b.MarkOutput("rq");
    }
    return { b.Build(), std::move(data) };
}

pir::Value OutputByName(const cinn::tile_compiler::SpineGraphImportResult & g, const std::string & name) {
    return g.outputs.at(std::find(g.output_names.begin(), g.output_names.end(), name) - g.output_names.begin());
}

}  // namespace

TEST(OptimizerConvMatmul, DirectVsMmt4dSelectionFor2dAnd1dConv) {
    // 1. Kernel availability is independent of the graph channel policy.
    {
        cinn::hlir::framework::TargetCapabilities caps;
        caps.arch_info.fields.core_ext_info.fields.ime = 2;
        caps.arch_info.fields.vector_info              = 128;
        caps.kernel_capabilities                       = cinn::backends::kSpeKernelIme2;
        const auto i8                                  = pir::Int8Type::get(pir::IrContext::Instance());
        const auto f32                                 = pir::Float32Type::get(pir::IrContext::Instance());
        const auto f16                                 = pir::Float16Type::get(pir::IrContext::Instance());
        for (pir::Type out_ty : { pir::Type(i8), pir::Type(f32), pir::Type(f16) }) {
            EXPECT_TRUE(
                cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 5, 5 }, { 1, 1 }, { 1, 1 }, 2, 4));
            EXPECT_FALSE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 5, 5 }, { 2, 2 },
                                                                          { 1, 1 }, 1, 48));
            EXPECT_FALSE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 5, 5 }, { 1, 1 },
                                                                          { 2, 2 }, 1, 48));
            EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 3, 3 }, { 1, 1 }, { 1, 1 },
                                                                         1, 48));
            EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 3, 3 }, { 2, 2 }, { 1, 1 },
                                                                         1, 48));
            EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 7, 7 }, { 2, 2 }, { 1, 1 },
                                                                         1, 48));
        }
        // K3 1D fixed 1xKW (d in [1, 16]) supports REQUANT and FP32/FP16 DEQUANT,
        // including one input channel per group. Invalid widths and dilations remain excluded.
        for (int64_t kw : { int64_t(3), int64_t(5), int64_t(7), int64_t(11) }) {
            for (int64_t d : { int64_t(1), int64_t(2), int64_t(6), int64_t(12), int64_t(16) }) {
                EXPECT_TRUE(
                    cinn::hlir::framework::QueryDirectConvCapability(caps, i8, f32, { kw }, { 1 }, { d }, 1, 48));
                EXPECT_TRUE(
                    cinn::hlir::framework::QueryDirectConvCapability(caps, i8, f16, { kw }, { 1 }, { d }, 1, 48));
                EXPECT_TRUE(
                    cinn::hlir::framework::QueryDirectConvCapability(caps, i8, i8, { kw }, { 1 }, { d }, 1, 48));
            }
        }
        for (int kw : { 2, 4, 6, 9, 13, 19 }) {
            for (pir::Type out_ty : { pir::Type(i8), pir::Type(f16), pir::Type(f32) }) {
                EXPECT_FALSE(
                    cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { kw }, { 1 }, { 1 }, 1, 48));
            }
        }
        EXPECT_FALSE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, f32, { 1 }, { 1 }, { 1 }, 1, 48));
        EXPECT_FALSE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, f32, { 5 }, { 1 }, { 17 }, 1, 48));
        EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, f32, { 7 }, { 1 }, { 1 }, 64, 1));
        EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, i8, { 7 }, { 1 }, { 1 }, 64, 1));
        EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, f32, { 7 }, { 1 }, { 1 }, 1, 1));
        caps.arch_info.fields.core_ext_info.fields.ime = 1;
        caps.arch_info.fields.vector_info              = 32;
        caps.kernel_capabilities                       = cinn::backends::kSpeKernelIme1;
        for (pir::Type out_ty : { pir::Type(i8), pir::Type(f32), pir::Type(f16) }) {
            EXPECT_TRUE(
                cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 5, 5 }, { 1, 1 }, { 1, 1 }, 1, 4));
            EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 7, 7 }, { 2, 2 }, { 1, 1 },
                                                                         1, 33));
            EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 5 }, { 1 }, { 1 }, 1, 48));
            EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 3, 3 }, { 1, 1 }, { 1, 1 },
                                                                         1, 48));
            EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, out_ty, { 3, 3 }, { 2, 2 }, { 1, 1 },
                                                                         1, 48));
        }
        EXPECT_TRUE(cinn::hlir::framework::QueryDirectConvCapability(caps, i8, i8, { 5 }, { 1 }, { 1 }, 64, 1));
    }

    // 2. Use grouped weights to distinguish per-group channels from tensor dimensions.
    struct DirectCase {
        int64_t kernel, stride, ic, oc, groups;
        bool    ime1, ime2;
    };

    const DirectCase cases[] = {
        { 5, 1, 3,  32,  2, false, false },
        { 5, 1, 4,  127, 2, true,  true  },
        { 5, 1, 4,  128, 1, false, false },
        { 5, 1, 31, 128, 2, false, false },
        { 5, 1, 32, 128, 1, true,  true  },
        { 7, 2, 3,  33,  2, false, false },
        { 7, 2, 4,  33,  1, false, true  },
        { 7, 2, 32, 33,  2, false, true  },
        { 7, 2, 33, 33,  2, true,  true  },
        { 7, 2, 96, 128, 1, true,  true  },
    };
    for (const auto & tc : cases) {
        SCOPED_TRACE(::testing::Message() << "K" << tc.kernel << " ICg=" << tc.ic << " OCg=" << tc.oc);
        SpineGraphTestBuilder b("direct_channel_policy");
        InitializerData       data;
        const int64_t         ow = (7 + tc.stride - 1) / tc.stride;
        const SpineDims       x{ 1, 7, 7, tc.ic * tc.groups }, w{ tc.oc * tc.groups, tc.ic, tc.kernel, tc.kernel },
            y{ 1, ow, ow, tc.oc * tc.groups };
        b.AddInput("x", x, core::dtype::kInt8);
        b.AddInitializer("w", w, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(w[0] * w[1] * w[2] * w[3], 1));
        for (const auto * p : { "x", "w", "y" }) {
            AddEncoding(b, data, p, .25f, 0);
        }
        b.AddTensor("xf", x, core::dtype::kFloat32);
        b.AddTensor("wf", w, core::dtype::kFloat32);
        b.AddTensor("yf", y, core::dtype::kFloat32);
        b.AddOutput("y", y, core::dtype::kInt8);
        b.AddNode("xdq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xf" });
        b.AddNode("wdq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wf" });
        auto & conv     = b.AddNode("conv", "Conv", { "xf", "wf" }, { "yf" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(tc.groups));
        conv.AddAttribute("strides", SpineDims(2, tc.stride));
        conv.AddAttribute("pads", SpineDims(4, tc.kernel / 2));
        b.AddNode("q", "QuantizeLinear", { "yf", "y_scale", "y_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data);
        const auto     caps   = DefaultTestCapabilities();
        const bool     direct = (caps.HasIme2() && caps.VlenBits() == 1024 && tc.ime2) ||
                            (caps.HasIme1() && caps.VlenBits() == 256 && tc.ime1);
        EXPECT_EQ(opt.Forward("pd_op.conv2d_im2col_mmt4d").size(), direct ? 0u : 1u);
        EXPECT_EQ(opt.Forward("pd_op.conv2d_direct").size(), direct ? 1u : 0u);
        EXPECT_EQ(opt.Prepared("pd_op.conv2d_mmt4d_pack_weight").size(), direct ? 0u : 1u);
        EXPECT_EQ(opt.Prepared("pd_op.conv2d_direct_pack_weight").size(), direct ? 1u : 0u);
    }
    for (int64_t kw : { 3, 13 }) {
        constexpr auto        dyn = core::kSpineDynamicDim;
        SpineGraphTestBuilder b("conv1d_direct");
        InitializerData       data;
        b.AddInput("x", { dyn, dyn, 6 }, core::dtype::kInt8);
        b.AddInitializer("w", { 10, 3, kw }, core::dtype::kInt8);
        b.AddInitializer("b", { 10 }, core::dtype::kFloat32);
        data["w"] = Bytes(std::vector<int8_t>(30 * kw, 1));
        data["b"] = Bytes(std::vector<float>(10, .5f));
        AddEncoding(b, data, "x", .5f, 3);
        AddEncoding(b, data, "w", .25f, 0);
        b.AddTensor("xf", { dyn, dyn, 6 }, core::dtype::kFloat32);
        b.AddTensor("wf", { 10, 3, kw }, core::dtype::kFloat32);
        b.AddOutput("y", { dyn, dyn, 10 }, core::dtype::kFloat32);
        b.AddNode("xdq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xf" });
        b.AddNode("wdq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wf" });
        auto & c = b.AddNode("conv", "Conv", { "xf", "wf", "b" }, { "y" });
        c.AddAttribute("group", 2);
        c.AddAttribute("pads", SpineDims{ kw / 2, kw / 2 });
        OptimizedGraph opt(b.Build(), data);
        const auto     caps = DefaultTestCapabilities();
        const bool     dir =
            kw == 3 && ((caps.HasIme2() && caps.VlenBits() == 1024) || (caps.HasIme1() && caps.VlenBits() == 256));
        const auto ops = opt.Forward(dir ? "pd_op.conv1d_direct" : "pd_op.conv1d_im2col_mmt4d");
        ASSERT_EQ(ops.size(), 1u);
        EXPECT_EQ(ops.front()->attribute<pir::StrAttribute>("data_format").AsString(), "NWC");
        EXPECT_TRUE(OptimizedGraph::OwnedByInit(ops.front()->operand_source(1)));
        EXPECT_EQ(opt.Prepared(dir ? "pd_op.conv1d_direct_pack_weight" : "pd_op.conv1d_mmt4d_pack_weight").size(), 1u);
    }
    // 3. Conv1D: dilated REQUANT on K3 and grouped DEQUANT with one input channel per group.
    {
        constexpr auto        dyn = core::kSpineDynamicDim;
        SpineGraphTestBuilder b("conv1d_direct_k5_d6_requant");
        InitializerData       data;
        b.AddInput("x", { 1, dyn, 32 }, core::dtype::kInt8);
        b.AddInitializer("w", { 48, 32, 5 }, core::dtype::kInt8);
        b.AddInitializer("b", { 48 }, core::dtype::kFloat32);
        data["w"] = Bytes(std::vector<int8_t>(48 * 32 * 5, 1));
        data["b"] = Bytes(std::vector<float>(48, .25f));
        for (const auto * p : { "x", "w", "y" }) {
            AddEncoding(b, data, p, .25f, 0);
        }
        b.AddTensor("xf", { 1, dyn, 32 }, core::dtype::kFloat32);
        b.AddTensor("wf", { 48, 32, 5 }, core::dtype::kFloat32);
        b.AddTensor("yf", { 1, dyn, 48 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, dyn, 48 }, core::dtype::kInt8);
        b.AddNode("xdq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xf" });
        b.AddNode("wdq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wf" });
        auto & c = b.AddNode("conv", "Conv", { "xf", "wf", "b" }, { "yf" });
        c.AddAttribute("dilations", SpineDims{ 6 });
        c.AddAttribute("pads", SpineDims{ 12, 12 });
        b.AddNode("q", "QuantizeLinear", { "yf", "y_scale", "y_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data);
        const auto     caps = DefaultTestCapabilities();
        const bool     dir  = caps.HasIme2() && caps.VlenBits() == 1024;
        const auto     ops  = opt.Forward(dir ? "pd_op.conv1d_direct" : "pd_op.conv1d_im2col_mmt4d");
        ASSERT_EQ(ops.size(), 1u);
        EXPECT_EQ(opt.Prepared(dir ? "pd_op.conv1d_direct_pack_weight" : "pd_op.conv1d_mmt4d_pack_weight").size(), 1u);
    }
    {
        constexpr auto        dyn = core::kSpineDynamicDim;
        SpineGraphTestBuilder b("conv1d_dw_dequant");
        InitializerData       data;
        b.AddInput("x", { 1, dyn, 64 }, core::dtype::kInt8);
        b.AddInitializer("w", { 64, 1, 11 }, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(64 * 11, 1));
        AddEncoding(b, data, "x", .25f, 3);
        AddEncoding(b, data, "w", .25f, 0);
        b.AddTensor("xf", { 1, dyn, 64 }, core::dtype::kFloat32);
        b.AddTensor("wf", { 64, 1, 11 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, dyn, 64 }, core::dtype::kFloat32);
        b.AddNode("xdq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xf" });
        b.AddNode("wdq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wf" });
        auto & c = b.AddNode("conv", "Conv", { "xf", "wf" }, { "y" });
        c.AddAttribute("group", 64);
        c.AddAttribute("pads", SpineDims{ 5, 5 });
        OptimizedGraph opt(b.Build(), data);
        const auto     caps = DefaultTestCapabilities();
        const bool     dir  = (caps.HasIme2() && caps.VlenBits() == 1024) || (caps.HasIme1() && caps.VlenBits() == 256);
        EXPECT_EQ(opt.Forward("pd_op.conv1d_direct").size(), dir ? 1u : 0u);
        EXPECT_EQ(opt.Forward("pd_op.conv1d_im2col_mmt4d").size(), dir ? 0u : 1u);
    }
    // 4. 2D INT8 QDQ Conv 3x3 s1/s2 with FP32 and FP16 DEQUANT output selects conv2d_direct.
    for (const auto out_dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        SpineGraphTestBuilder b("conv2d_direct_dequant");
        InitializerData       data;
        b.AddInput("x", { 1, 7, 7, 32 }, core::dtype::kInt8);
        b.AddInitializer("w", { 32, 32, 3, 3 }, core::dtype::kInt8);
        b.AddInitializer("b", { 32 }, core::dtype::kFloat32);
        data["w"] = Bytes(std::vector<int8_t>(32 * 32 * 9, 1));
        data["b"] = Bytes(std::vector<float>(32, 0.25f));
        AddEncoding(b, data, "x", .25f, 3);
        AddEncoding(b, data, "w", .125f, 0);
        b.AddTensor("xf", { 1, 7, 7, 32 }, core::dtype::kFloat32);
        b.AddTensor("wf", { 32, 32, 3, 3 }, core::dtype::kFloat32);
        b.AddNode("xdq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xf" });
        b.AddNode("wdq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wf" });
        if (out_dtype == core::dtype::kFloat16) {
            b.AddTensor("yf", { 1, 7, 7, 32 }, core::dtype::kFloat32);
            b.AddOutput("y", { 1, 7, 7, 32 }, core::dtype::kFloat16);
            auto & conv     = b.AddNode("conv", "Conv", { "xf", "wf", "b" }, { "yf" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
            b.AddNode("cast", "Cast", { "yf" }, { "y" }).AddAttribute("to", 10);
        } else {
            b.AddOutput("y", { 1, 7, 7, 32 }, core::dtype::kFloat32);
            auto & conv     = b.AddNode("conv", "Conv", { "xf", "wf", "b" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
        }
        OptimizedGraph opt(b.Build(), data);
        const auto     caps = DefaultTestCapabilities();
        const bool     dir  = (caps.HasIme2() && caps.VlenBits() == 1024) || (caps.HasIme1() && caps.VlenBits() == 256);
        const auto     ops  = opt.Forward(dir ? "pd_op.conv2d_direct" : "pd_op.conv2d_im2col_mmt4d");
        ASSERT_EQ(ops.size(), 1u);
        EXPECT_EQ(pir::ValueDtype(ops.front()->result(0)).isa<pir::Float16Type>(), out_dtype == core::dtype::kFloat16);
        EXPECT_EQ(pir::IntAttr(ops.front(), "epilogue"), 138);
    }
}

TEST(OptimizerConvMatmul, DepthwiseGroupedDepthwiseAndExpandedConvPrepack) {
    const auto caps = DefaultTestCapabilities();
    const auto vlen = caps.VlenBits();

    // 1. Conv2D depthwise selects target-adaptive nb and prepacks in module_init.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        const bool            fp32 = dtype == core::dtype::kFloat32;
        const int             ch   = 49;
        SpineGraphTestBuilder b("dw_conv2d");
        b.AddInput("x", { 1, 7, 7, ch }, dtype);
        b.AddInitializer("w", { ch, 1, 3, 3 }, dtype);
        b.AddOutput("y", { 1, 5, 5, ch }, dtype);
        b.AddNode("conv", "Conv", { "x", "w" }, { "y" }).AddAttribute("group", ch);
        OptimizedGraph opt(b.Build(), {
                                          { "w", std::vector<uint8_t>(ch * 9 * (fp32 ? 4 : 2), 0) }
        });
        const auto     ops = opt.Forward("pd_op.conv2d_dw");
        ASSERT_EQ(ops.size(), 1u);
        const int nb = !caps.HasRvv() ? 64 : (vlen == 256 ? (fp32 ? 16 : 32) : 64);
        EXPECT_EQ(pir::IntAttr(ops.front(), "nb"), nb);
        EXPECT_EQ(opt.Prepared("pd_op.conv2d_dw_pack_weight").size(), 1u);
        EXPECT_TRUE(OptimizedGraph::OwnedByInit(ops.front()->operand_source(1)));
    }

    // 2. Dynamic Conv1D depthwise uses unsqueeze/squeeze views and survives dynamic width shape refresh.
    {
        constexpr auto        dyn = core::kSpineDynamicDim;
        SpineGraphTestBuilder b("dw_conv1d");
        b.AddInput("x", { dyn, dyn, 64 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 64, 1, 5 }, core::dtype::kFloat32);
        b.AddOutput("y", { dyn, dyn, 64 }, core::dtype::kFloat32);
        auto & c = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        c.AddAttribute("group", 64);
        c.AddAttribute("pads", SpineDims{ 2, 2 });
        OptimizedGraph opt(b.Build(),
                           {
                               { "w", Bytes(std::vector<float>(64 * 5, .25f)) }
        },
                           /*default_consumer=*/true);
        const auto     dws = opt.Forward("pd_op.conv2d_dw");
        ASSERT_EQ(dws.size(), 1u);
        auto *     dw   = dws.front();
        const auto pack = dw->operand_source(1);
        auto       in   = opt.imported.inputs.front();
        const auto ty   = in.type().cast<pir::DenseTensorType>();
        in.set_type(pir::DenseTensorType::get(dw->ir_context(), ty.dtype(), ::common::make_ddim(SpineDims{ 1, 37, 64 }),
                                              ty.data_layout(), ty.lod(), ty.offset()));
        cinn::tile_compiler::RunPassesInferShape(opt.imported.program.get());
        EXPECT_EQ(pir::ValueDims(opt.imported.outputs[0]), (SpineDims{ 1, 37, 64 }));
        EXPECT_EQ(dw->operand_source(1), pack);
    }

    // 3. INT8 grouped depthwise (multiplier=2) uses conv2d_gdw + col_sum; ICg=2 stays off GDW.
    {
        SpineGraphTestBuilder b("gdw_i8");
        InitializerData       data;
        b.AddInput("x", { 1, core::kSpineDynamicDim, core::kSpineDynamicDim, 32 }, core::dtype::kInt8);
        b.AddInitializer("w", { 64, 1, 3, 3 }, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(64 * 9, 1));
        AddEncoding(b, data, "x", .25f, 3);
        AddEncoding(b, data, "w", .25f, 0);
        AddEncoding(b, data, "y", .25f, 0);
        b.AddTensor("xf", { 1, core::kSpineDynamicDim, core::kSpineDynamicDim, 32 }, core::dtype::kFloat32);
        b.AddTensor("wf", { 64, 1, 3, 3 }, core::dtype::kFloat32);
        b.AddTensor("yf", { 1, core::kSpineDynamicDim, core::kSpineDynamicDim, 64 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, core::kSpineDynamicDim, core::kSpineDynamicDim, 64 }, core::dtype::kInt8);
        b.AddNode("xdq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xf" });
        b.AddNode("wdq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wf" });
        auto & c     = b.AddNode("conv", "Conv", { "xf", "wf" }, { "yf" });
        c.OpDomain() = framework::kMSInternalNHWCDomain;
        c.AddAttribute("group", 32);
        c.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
        b.AddNode("yq", "QuantizeLinear", { "yf", "y_scale", "y_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data);
        ASSERT_EQ(opt.Forward("pd_op.conv2d_gdw").size(), 1u);
        EXPECT_EQ(pir::IntAttr(opt.Forward("pd_op.conv2d_gdw").front(), "multiplier"), 2);
        EXPECT_EQ(opt.Prepared("pd_op.col_sum").size(), 1u);
        opt.ExpectInitIndependentOfInputs();
    }
    {
        SpineGraphTestBuilder b("non_gdw_icg2");
        InitializerData       data;
        b.AddInput("x", { 1, 14, 14, 32 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 64, 2, 3, 3 }, core::dtype::kFloat32);
        data["w"] = Bytes(std::vector<float>(64 * 2 * 9, 0.25f));
        b.AddOutput("y", { 1, 14, 14, 64 }, core::dtype::kFloat32);
        auto & c     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        c.OpDomain() = framework::kMSInternalNHWCDomain;
        c.AddAttribute("group", 16);
        c.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
        OptimizedGraph opt(b.Build(), data);
        EXPECT_TRUE(opt.Forward("pd_op.conv2d_gdw").empty());
        EXPECT_EQ(opt.Forward("pd_op.conv2d_im2col_mmt4d").size(), 1u);
    }

    // 4. Single-output FP32 pointwise Conv uses (mb=nb=kb=1) only on Default consumer.
    for (const bool default_consumer : { false, true }) {
        SpineGraphTestBuilder b("single_oc_pw");
        b.AddInput("x", { 1, core::kSpineDynamicDim, core::kSpineDynamicDim, 5 }, core::dtype::kFloat32);
        b.AddInitializer("w", { 1, 5, 1, 1 }, core::dtype::kFloat32);
        b.AddOutput("y", { 1, core::kSpineDynamicDim, core::kSpineDynamicDim, 1 }, core::dtype::kFloat32);
        b.AddNode("conv", "Conv", { "x", "w" }, { "y" }).OpDomain() = framework::kMSInternalNHWCDomain;
        OptimizedGraph opt(b.Build(),
                           {
                               { "w", Bytes(std::vector<float>(5, .25f)) }
        },
                           default_consumer);
        const auto     convs = opt.Forward("pd_op.conv2d_im2col_mmt4d");
        ASSERT_EQ(convs.size(), 1u);
        EXPECT_EQ(pir::IntAttr(convs.front(), "nb") == 1, default_consumer);
    }
}

TEST(OptimizerConvMatmul, ConvAddResidualFusionPolicyAndAliasSafety) {
    // 1. Both Default and TileCompiler fuse 1x1 Conv+Add (both operand orders) with HP epilogue
    //    and normalize HP parameters into the final output quantization domain (1 / y_scale).
    for (bool default_consumer : { false, true }) {
        for (bool reverse : { false, true }) {
            auto           src = MakeResidualGraph(reverse);
            OptimizedGraph opt(std::move(src.graph), src.data, default_consumer);
            const auto     fused = opt.Forward("pd_op.conv2d_im2col_mmt4d_with_binary");
            ASSERT_EQ(fused.size(), 1u);
            EXPECT_TRUE(opt.Forward("pd_op.add").empty());
            const bool narrow = DefaultTestCapabilities().VlenBits() == 256;
            EXPECT_EQ(pir::IntAttr(fused.front(), "nb"), narrow ? 16 : 32);
            EXPECT_EQ(pir::IntAttr(fused.front(), "kb"), narrow ? 8 : 16);
            EXPECT_EQ(pir::IntAttr(fused.front(), "epilogue"), 224);
            // Option B: r_scale / y_scale = 0.125 / 0.125 = 1.0, out_scale_src = 1.0.
            const auto rhs_scale_lit = paddle::dialect::ReadAssignValueSplat(fused.front()->operand_source(10));
            const auto out_scale_lit = paddle::dialect::ReadAssignValueSplat(fused.front()->operand_source(12));
            ASSERT_TRUE(rhs_scale_lit.has_value());
            ASSERT_TRUE(out_scale_lit.has_value());
            EXPECT_DOUBLE_EQ(rhs_scale_lit->to<double>(), 1.0);
            EXPECT_DOUBLE_EQ(out_scale_lit->to<double>(), 1.0);
        }
    }

    // 2. Unsafe final Add scale, subnormal normalized residual scale, or FP16-overflowing bias falls back to 140;
    //    DecideConvAddTile enforces IC<=256 HP limit.
    {
        auto src            = MakeResidualGraph();
        src.data["y_scale"] = Bytes<float>({ 32.f });
        OptimizedGraph opt(std::move(src.graph), src.data, /*default_consumer=*/true);
        EXPECT_EQ(pir::IntAttr(OutputByName(opt.imported, "y").defining_op(), "epilogue"), 140);
        const auto caps = DefaultTestCapabilities();
        EXPECT_TRUE(cinn::hlir::framework::DecideConvAddTile(caps, 256, true, false)->hp_epilogue);
        EXPECT_FALSE(cinn::hlir::framework::DecideConvAddTile(caps, 257, true, false)->hp_epilogue);
    }
    {
        // r_scale / y_scale = 1e-6 / 0.125 = 8e-6 < binary16 min normal (6.1e-5) -> falls back to 140.
        auto src            = MakeResidualGraph();
        src.data["r_scale"] = Bytes<float>({ 1e-6f });
        OptimizedGraph opt(std::move(src.graph), src.data, /*default_consumer=*/true);
        EXPECT_EQ(pir::IntAttr(OutputByName(opt.imported, "y").defining_op(), "epilogue"), 140);
    }
    {
        // bias / y_scale = 20000 / 0.125 = 160000 > binary16 max (65504) -> falls back to 140.
        auto src         = MakeResidualGraph();
        src.data["bias"] = Bytes(std::vector<float>(5, 20000.f));
        OptimizedGraph opt(std::move(src.graph), src.data, /*default_consumer=*/true);
        EXPECT_EQ(pir::IntAttr(OutputByName(opt.imported, "y").defining_op(), "epilogue"), 140);
    }
    {
        // max(|-128 - r_zero|, |127 - r_zero|) * (r_scale / y_scale) = 135 * (64.0 / 0.125) = 69120 > 65504 -> 140.
        auto src            = MakeResidualGraph();
        src.data["r_scale"] = Bytes<float>({ 64.f });
        OptimizedGraph opt(std::move(src.graph), src.data, /*default_consumer=*/true);
        EXPECT_EQ(pir::IntAttr(OutputByName(opt.imported, "y").defining_op(), "epilogue"), 140);
    }

    // 3. Exported residual and late view reader fuse safely without mutating residual; 3x3 or dynamic batch stays unfused.
    {
        auto           src = MakeResidualGraph(false, /*export_res=*/true);
        OptimizedGraph opt(std::move(src.graph), src.data, /*default_consumer=*/true);
        ASSERT_EQ(opt.Forward("pd_op.conv2d_im2col_mmt4d_with_binary").size(), 1u);
        EXPECT_EQ(OutputByName(opt.imported, "rq"),
                  opt.Forward("pd_op.conv2d_im2col_mmt4d_with_binary").front()->operand_source(9));
    }
    {
        auto src      = MakeResidualGraph(false, false, ResidualUse::View);
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*src.graph, src.data);
        cinn::tile_compiler::RunPassesFrontendCommon(imported);
        RunPirPass(imported, pir::CreateExtendedQdqFusionPass({ pir::QdqBinding::ExtendedPointwise }));
        RunPirPass(imported,
                   cinn::dialect::ir::CreateOpSpecializationPass(
                       DefaultTestTarget(), false, cinn::hlir::framework::DefaultSpecializationOptions().algorithms));
        auto *     add = OutputByName(imported, "y").defining_op(), *obs = OutputByName(imported, "obs").defining_op();
        const auto res = add->operand_source(1);
        obs->MoveTo(imported.program->block(), imported.program->block()->end());
        RunPirPass(imported, cinn::dialect::ir::CreateConvAddFusionPass(DefaultTestTarget()));
        const auto fused = FindOps(*imported.program, "pd_op.conv2d_im2col_mmt4d_with_binary");
        ASSERT_EQ(fused.size(), 1u);
        EXPECT_EQ(fused.front()->operand_source(9), res);
        EXPECT_EQ(pir::ExactViewRoot(obs->operand_source(0)), res);
    }
    for (bool dyn : { false, true }) {
        auto           src = MakeResidualGraph(false, false, ResidualUse::Normal, dyn ? 1 : 3, dyn);
        OptimizedGraph opt(std::move(src.graph), src.data, /*default_consumer=*/true);
        EXPECT_TRUE(opt.Forward("pd_op.conv2d_im2col_mmt4d_with_binary").empty());
    }
}

TEST(OptimizerConvMatmul, ConstantDynamicAndRuntimeMatmulSpecialization) {
    using namespace core::dtype;

    // 1. DynamicQuantizeMatMul folds private trailing Cast(fp16) unless FP32 is exported; asymmetric weight falls back.
    for (const bool expose_fp32 : { false, true }) {
        SpineGraphTestBuilder b("dq_mm_cast");
        b.AddInput("a", { 2, 3 }, kFloat32);
        b.AddInitializer("b", { 3, 2 }, kInt8);
        b.AddInitializer("s", { 1 }, kFloat32);
        expose_fp32 ? b.AddOutput("real", { 2, 2 }, kFloat32) : b.AddTensor("real", { 2, 2 }, kFloat32);
        b.AddOutput("half", { 2, 2 }, kFloat16);
        auto & node     = b.AddNode("dq_mm", "DynamicQuantizeMatMul", { "a", "b", "s" }, { "real" });
        node.OpDomain() = "com.microsoft";
        node.SetSinceVersion(1);
        b.AddNode("cast", "Cast", { "real" }, { "half" }).AddAttribute("to", 10);
        OptimizedGraph opt(b.Build(),
                           {
                               { "b", Bytes<int8_t>({ 2, -1, 3, 4, 5, -6 }) },
                               { "s", Bytes<float>({ .125f })               }
        },
                           true);
        auto *         prod = opt.imported.outputs.back().defining_op();
        if (expose_fp32) {
            ASSERT_EQ(prod->name(), "pd_op.cast");
            prod = prod->operand_source(0).defining_op();
        }
        ASSERT_EQ(prod->name(), "pd_op.matmul_mmt4d_constant");
        EXPECT_EQ(pir::ValueDtype(prod->result(0)).isa<pir::Float16Type>(), !expose_fp32);
        EXPECT_EQ(opt.Prepared("pd_op.col_sum").size(), 1u);
    }
    {
        SpineGraphTestBuilder b("asymmetric_dq_mm");
        b.AddInput("a", { 2, 3 }, kFloat32);
        b.AddInitializer("b", { 3, 2 }, kInt8);
        b.AddInitializer("scale", { 2 }, kFloat32);
        b.AddInitializer("zero", { 2 }, kInt8);
        b.AddOutput("y", { 2, 2 }, kFloat32);
        auto & node     = b.AddNode("dq_matmul", "DynamicQuantizeMatMul", { "a", "b", "scale", "zero" }, { "y" });
        node.OpDomain() = "com.microsoft";
        node.SetSinceVersion(1);
        const InitializerData data{
            { "b",     Bytes<int8_t>({ -128, 2, 3, 4, 5, 6 }) },
            { "scale", Bytes<float>({ .25f, .125f })          },
            { "zero",  Bytes<int8_t>({ 1, 0 })                }
        };
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        auto *         mm = opt.imported.outputs.at(0).defining_op();
        ASSERT_EQ(mm->name(), "pd_op.matmul_mmt4d_constant");
        EXPECT_TRUE(pir::ValueDtype(mm->operand_source(0)).isa<pir::Float32Type>());
        ASSERT_EQ(opt.Prepared("pd_op.dequantize_linear").size(), 1u);
        EXPECT_EQ(opt.Forward("pd_op.dequantize_linear").size(), 1u);
    }

    // 2. Dequantized [1, N] constant bias fuses and hoists into module_init; runtime residual/RHS/multi-use stay unfused.
    {
        SpineGraphTestBuilder b("mm_dq_bias");
        b.AddInput("x", { core::kSpineDynamicDim, 8 }, kFloat32);
        b.AddInitializer("w", { 8, 4 }, kFloat32);
        b.AddInitializer("bq", { 1, 4 }, kInt8);
        InitializerData data{
            { "w", Bytes(std::vector<float>(32, 0.5f)) },
            { "bq", Bytes<int8_t>({ 2, -4, 6, -8 }) }
        };
        AddEncoding(b, data, "b", 0.25f, 0, {});
        b.AddTensor("mm_out", { core::kSpineDynamicDim, 4 }, kFloat32);
        b.AddTensor("bias_dq", { 1, 4 }, kFloat32);
        b.AddOutput("y", { core::kSpineDynamicDim, 4 }, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        b.AddNode("dq_b", "DequantizeLinear", { "bq", "b_scale", "b_zero" }, { "bias_dq" }).SetSinceVersion(13);
        b.AddNode("add_b", "Add", { "bias_dq", "mm_out" }, { "y" }).SetSinceVersion(13);
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        auto *         fused = opt.imported.outputs[0].defining_op();
        ASSERT_EQ(fused->name(), "pd_op.matmul_mmt4d_constant");
        EXPECT_TRUE(OptimizedGraph::OwnedByInit(fused->operand_source(2)));
        EXPECT_TRUE(opt.Forward("pd_op.add").empty());
        EXPECT_EQ(opt.Prepared("pd_op.squeeze").size(), 1u);
    }
    // Runtime residual must NOT fold into MatMul bias; instead it fuses into matmul_mmt4d_constant_with_binary.
    {
        SpineGraphTestBuilder b("runtime_residual_fuses_binary_not_bias");
        b.AddInput("x", { 4, 8 }, kFloat32);
        b.AddInput("res", { 4, 4 }, kFloat32);
        b.AddInitializer("w", { 8, 4 }, kFloat32);
        b.AddTensor("mm_out", { 4, 4 }, kFloat32);
        b.AddOutput("y", { 4, 4 }, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        b.AddNode("add_r", "Add", { "mm_out", "res" }, { "y" }).SetSinceVersion(13);
        OptimizedGraph opt(b.Build(),
                           {
                               { "w", Bytes(std::vector<float>(32, 0.5f)) }
        },
                           /*default_consumer=*/true);
        const auto     fused = opt.Forward("pd_op.matmul_mmt4d_constant_with_binary");
        ASSERT_EQ(fused.size(), 1u);
        EXPECT_TRUE(opt.Forward("pd_op.add").empty());
        EXPECT_FALSE(static_cast<bool>(fused.front()->operand_source(2)));
        EXPECT_TRUE(static_cast<bool>(fused.front()->operand_source(9)));
    }
    {
        SpineGraphTestBuilder b("runtime_rhs_reject");
        b.AddInput("x", { 4, 8 }, kFloat32);
        b.AddInput("w", { 8, 4 }, kFloat32);
        b.AddInitializer("b", { 4 }, kFloat32);
        b.AddTensor("mm_out", { 4, 4 }, kFloat32);
        b.AddOutput("y", { 4, 4 }, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        b.AddNode("add_b", "Add", { "mm_out", "b" }, { "y" }).SetSinceVersion(13);
        OptimizedGraph opt(b.Build(),
                           {
                               { "b", Bytes(std::vector<float>(4, 0.25f)) }
        },
                           /*default_consumer=*/true);
        EXPECT_EQ(opt.Forward("pd_op.add").size(), 1u);
    }
    {
        SpineGraphTestBuilder b("multi_use_mm_reject");
        b.AddInput("x", { 4, 8 }, kFloat32);
        b.AddInitializer("w", { 8, 4 }, kFloat32);
        b.AddInitializer("b", { 4 }, kFloat32);
        b.AddOutput("mm_out", { 4, 4 }, kFloat32);
        b.AddOutput("y", { 4, 4 }, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" }).SetSinceVersion(13);
        b.AddNode("add_b", "Add", { "mm_out", "b" }, { "y" }).SetSinceVersion(13);
        OptimizedGraph opt(
            b.Build(),
            {
                { "w", Bytes(std::vector<float>(32, 0.5f))  },
                { "b", Bytes(std::vector<float>(4,  0.25f)) }
        },
            /*default_consumer=*/true);
        EXPECT_EQ(opt.Forward("pd_op.add").size(), 1u);
    }

    // 3. Quantized runtime RHS binds on Default; runtime MatMul preserves symbolic and zero broadcast extents.
    {
        SpineGraphTestBuilder b("rt_mm_qdq");
        InitializerData       data;
        b.AddInput("a", { 2, 1, 32, 67 }, kInt8);
        b.AddInput("b", { 1, 3, 67, 32 }, kInt8);
        b.AddTensor("ar", { 2, 1, 32, 67 }, kFloat32);
        b.AddTensor("br", { 1, 3, 67, 32 }, kFloat32);
        b.AddTensor("yr", { 2, 3, 32, 32 }, kFloat32);
        b.AddOutput("y", { 2, 3, 32, 32 }, kInt8);
        AddEncoding(b, data, "a", .125f, 7);
        AddEncoding(b, data, "b", .125f, -5);
        AddEncoding(b, data, "y", .125f, 7);
        b.AddNode("adq", "DequantizeLinear", { "a", "a_scale", "a_zero" }, { "ar" });
        b.AddNode("bdq", "DequantizeLinear", { "b", "b_scale", "b_zero" }, { "br" });
        b.AddNode("mm", "MatMul", { "ar", "br" }, { "yr" });
        b.AddNode("yq", "QuantizeLinear", { "yr", "y_scale", "y_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        ASSERT_EQ(opt.Forward("pd_op.matmul_mmt4d").size(), 1u);
        EXPECT_EQ(opt.PreparedData(opt.Forward("pd_op.matmul_mmt4d").front()->operand_source(6)),
                  (std::vector<double>{ -5 }));
    }
    for (bool symbolic : { false, true }) {
        const int64_t         ext = symbolic ? core::kSpineDynamicDim : 0;
        SpineGraphTestBuilder b("rt_mm_bcast");
        b.AddInput("a", { ext, 32, 67 }, kFloat32);
        b.AddInput("b", { 1, 67, 32 }, kFloat32);
        b.AddOutput("y", { ext, 32, 32 }, kFloat32);
        b.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
        OptimizedGraph opt(b.Build());
        ASSERT_EQ(opt.Forward("pd_op.matmul_mmt4d").size(), 1u);
        EXPECT_EQ(pir::ValueDims(opt.Forward("pd_op.matmul_mmt4d").front()->result(0)),
                  (SpineDims{ symbolic ? ::pir::ShapedTypeInterface::kDynamic : 0, 32, 32 }));
    }
}

TEST(OptimizerConvMatmul, RealOutputMmt4dAddPreservesQuantizationAndRejectsUnsafeFusions) {
    using namespace core::dtype;
    enum class Case { Hp, Ordinary, Broadcast, Shared, InexactClip };
    for (const bool native : { false, true }) {
        for (const auto tc : { Case::Hp, Case::Ordinary, Case::Broadcast, Case::Shared, Case::InexactClip }) {
            SCOPED_TRACE(::testing::Message() << "native=" << native << " case=" << static_cast<int>(tc));
            SpineGraphTestBuilder b("real_output_conv_add");
            InitializerData       data;
            const SpineDims       x{ 1, 3, 5, 3 }, y{ 1, 3, 5, 35 }, w{ 35, 3, 1, 1 };
            b.AddInput("x", x, kInt8);
            b.AddInput("res", tc == Case::Broadcast ? SpineDims{ 1, 1, 5, 35 } : y, kFloat32);
            b.AddInitializer("w", w, kInt8);
            data["w"] = Bytes(std::vector<int8_t>(35 * 3, 2));
            AddEncoding(b, data, "x", .25f, 3, {});
            AddEncoding(b, data, "w", tc == Case::Ordinary ? 0x1p-14f : .125f, 0, {});
            b.AddTensor("xr", x, kFloat32);
            b.AddTensor("wr", w, kFloat32);
            b.AddTensor("raw", y, kFloat32);
            if (tc == Case::Shared) {
                b.AddOutput("clipped", y, kFloat32);
            } else {
                b.AddTensor("clipped", y, kFloat32);
            }
            b.AddOutput("y", y, kFloat32);
            b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xr" });
            b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wr" });
            auto & conv     = b.AddNode("conv", "Conv", { "xr", "wr" }, { "raw" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("kernel_shape", SpineDims{ 1, 1 });
            if (tc == Case::InexactClip) {
                auto & clip = b.AddNode("clip", "Clip", { "raw" }, { "clipped" });
                clip.AddAttribute("min", -1.f);
                clip.AddAttribute("max", .1f);
            } else {
                b.AddNode("relu", "Relu", { "raw" }, { "clipped" });
            }
            b.AddNode("add", "Add", { "res", "clipped" }, { "y" });
            OptimizedGraph opt(b.Build(), data, native);
            const auto     fused = opt.Forward("pd_op.conv2d_im2col_mmt4d_with_binary");
            if (tc == Case::Broadcast || tc == Case::Shared || tc == Case::InexactClip) {
                EXPECT_TRUE(fused.empty());
                EXPECT_EQ(opt.Forward("pd_op.add").size(), 1u);
                if (tc == Case::InexactClip) {
                    EXPECT_EQ(opt.Forward("pd_op.clip").size(), 1u);
                }
                continue;
            }
            ASSERT_EQ(fused.size(), 1u);
            EXPECT_TRUE(opt.Forward("pd_op.add").empty());
            auto *     op = fused.front();
            const bool hp = tc == Case::Hp;
            EXPECT_EQ(pir::IntAttr(op, "epilogue"), hp ? 208 : 138);
            EXPECT_TRUE(pir::ValueDtype(op->operand_source(0)).isa<pir::Int8Type>());
            EXPECT_TRUE(pir::ValueDtype(op->result(0)).isa<pir::Float32Type>());
            EXPECT_EQ(op->operand_source(9).type(), op->result(0).type());
            EXPECT_TRUE(static_cast<bool>(op->operand_source(3)));
            EXPECT_EQ(pir::ValueDtype(op->operand_source(6)).isa<pir::Float16Type>(), hp);
            EXPECT_EQ(static_cast<bool>(op->operand_source(7)), !hp);
            for (auto slot : { 8, 10, 11, 12, 13 }) {
                EXPECT_FALSE(op->operand_source(slot));
            }
        }
    }
}

TEST(OptimizerConvMatmul, PointwiseConvAndConstantMatmulAddFusionAllDtypesAndDynamicShapes) {
    using namespace core::dtype;

    // 1. FP32 & FP16 (HP IC<=256 and non-HP IC>256) pointwise Conv + ReLU + Add fuse on both Default and TileCompiler.
    for (const bool default_consumer : { false, true }) {
        for (const auto dtype : { kFloat32, kFloat16 }) {
            for (const int64_t ic : { 16, 288 }) {
                if (dtype == kFloat32 && ic == 288) {
                    continue;
                }
                SpineGraphTestBuilder b("pw_conv_relu_add");
                InitializerData       data;
                b.AddInput("x", { 1, 4, 4, ic }, dtype);
                b.AddInput("res", { 1, 4, 4, 32 }, dtype);
                b.AddInitializer("w", { 32, ic, 1, 1 }, dtype);
                b.AddInitializer("bias", { 32 }, dtype);
                if (dtype == kFloat32) {
                    data["w"]    = Bytes(std::vector<float>(32 * ic, 0.125f));
                    data["bias"] = Bytes(std::vector<float>(32, 0.25f));
                } else {
                    data["w"]    = Bytes(std::vector<uint16_t>(32 * ic, 0x3000));
                    data["bias"] = Bytes(std::vector<uint16_t>(32, 0x3400));
                }
                b.AddTensor("c_out", { 1, 4, 4, 32 }, dtype);
                b.AddTensor("r_out", { 1, 4, 4, 32 }, dtype);
                b.AddOutput("y", { 1, 4, 4, 32 }, dtype);
                auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "bias" }, { "c_out" });
                conv.OpDomain() = framework::kMSInternalNHWCDomain;
                conv.AddAttribute("kernel_shape", SpineDims{ 1, 1 });
                b.AddNode("relu", "Relu", { "c_out" }, { "r_out" });
                b.AddNode("add", "Add", { "r_out", "res" }, { "y" });
                OptimizedGraph opt(b.Build(), data, default_consumer);
                const auto     fused = opt.Forward("pd_op.conv2d_im2col_mmt4d_with_binary");
                ASSERT_EQ(fused.size(), 1u);
                EXPECT_TRUE(opt.Forward("pd_op.add").empty());
                EXPECT_TRUE(
                    static_cast<bool>(fused.front()->operand_source(3)));  // ReLU min preserved (Clip-before-Add)
                const bool expect_hp = (dtype == kFloat16 && ic <= 256 && DefaultTestCapabilities().HasIme2() &&
                                        DefaultTestCapabilities().VlenBits() == 1024);
                EXPECT_EQ(pir::IntAttr(fused.front(), "epilogue"), expect_hp ? 192 : 136);
            }
        }
    }

    // 2. INT8 constant-RHS MatMul (with null bias -> HP materializes bias) + Add fuses on both Default and TileCompiler.
    for (const bool default_consumer : { false, true }) {
        SpineGraphTestBuilder b("int8_mm_add");
        InitializerData       data;
        b.AddInput("x", { 2, 8, 16 }, kInt8);
        b.AddInput("res_q", { 2, 8, 32 }, kInt8);
        b.AddInitializer("w", { 16, 32 }, kInt8);
        data["w"] = Bytes(std::vector<int8_t>(16 * 32, 1));
        AddEncoding(b, data, "x", .125f, 3, {});
        AddEncoding(b, data, "w", .25f, 0, {});
        AddEncoding(b, data, "m", .5f, -2, {});
        AddEncoding(b, data, "r", .125f, 4, {});
        AddEncoding(b, data, "y", .25f, -5, {});
        b.AddTensor("xdq", { 2, 8, 16 }, kFloat32);
        b.AddTensor("wdq", { 16, 32 }, kFloat32);
        b.AddTensor("mr", { 2, 8, 32 }, kFloat32);
        b.AddTensor("mq", { 2, 8, 32 }, kInt8);
        b.AddTensor("md", { 2, 8, 32 }, kFloat32);
        b.AddTensor("rd", { 2, 8, 32 }, kFloat32);
        b.AddTensor("sum", { 2, 8, 32 }, kFloat32);
        b.AddOutput("y", { 2, 8, 32 }, kInt8);
        b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xdq" });
        b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wdq" });
        b.AddNode("mm", "MatMul", { "xdq", "wdq" }, { "mr" });
        b.AddNode("qm", "QuantizeLinear", { "mr", "m_scale", "m_zero" }, { "mq" });
        b.AddNode("dm", "DequantizeLinear", { "mq", "m_scale", "m_zero" }, { "md" });
        b.AddNode("dr", "DequantizeLinear", { "res_q", "r_scale", "r_zero" }, { "rd" });
        b.AddNode("add", "Add", { "md", "rd" }, { "sum" });
        b.AddNode("qy", "QuantizeLinear", { "sum", "y_scale", "y_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data, default_consumer);
        const auto     fused = opt.Forward("pd_op.matmul_mmt4d_constant_with_binary");
        ASSERT_EQ(fused.size(), 1u);
        EXPECT_TRUE(opt.Forward("pd_op.add").empty());
        const auto caps = DefaultTestCapabilities();
        const bool expect_hp =
            (caps.HasIme2() && caps.VlenBits() == 1024) || (caps.HasIme1() && caps.VlenBits() == 256);
        EXPECT_EQ(pir::IntAttr(fused.front(), "epilogue"), expect_hp ? 224 : 140);
    }

    // 3. Symbolically proven equal dynamic shapes fuse for both Conv1x1+Add and Constant-RHS MatMul+Add;
    //    broadcasting and runtime-RHS MatMul stay unfused.
    {
        // Dynamic skip connection: x [B, H, W, 16] -> conv1x1 -> + x
        SpineGraphTestBuilder b("dyn_sym_equal_conv_add");
        InitializerData       data;
        const SpineDims       dyn{ core::kSpineDynamicDim, core::kSpineDynamicDim, core::kSpineDynamicDim, 16 };
        b.AddInput("x", dyn, kFloat32);
        b.AddInitializer("w", { 16, 16, 1, 1 }, kFloat32);
        data["w"] = Bytes(std::vector<float>(16 * 16, 0.0625f));
        b.AddTensor("c_out", dyn, kFloat32);
        b.AddOutput("y", dyn, kFloat32);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 1, 1 });
        b.AddNode("add", "Add", { "c_out", "x" }, { "y" });
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        ASSERT_EQ(opt.Forward("pd_op.conv2d_im2col_mmt4d_with_binary").size(), 1u);
        EXPECT_TRUE(opt.Forward("pd_op.add").empty());
    }
    {
        // Dynamic residual MatMul: x [B, S, 16] -> matmul -> + x
        SpineGraphTestBuilder b("dyn_sym_equal_mm_add");
        InitializerData       data;
        const SpineDims       dyn{ core::kSpineDynamicDim, core::kSpineDynamicDim, 16 };
        b.AddInput("x", dyn, kFloat32);
        b.AddInitializer("w", { 16, 16 }, kFloat32);
        data["w"] = Bytes(std::vector<float>(16 * 16, 0.0625f));
        b.AddTensor("m_out", dyn, kFloat32);
        b.AddOutput("y", dyn, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "m_out" });
        b.AddNode("add", "Add", { "m_out", "x" }, { "y" });
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        ASSERT_EQ(opt.Forward("pd_op.matmul_mmt4d_constant_with_binary").size(), 1u);
        EXPECT_TRUE(opt.Forward("pd_op.add").empty());
    }
    {
        // Broadcast Add ([1, 4, 4, 16] + [1, 1, 1, 16]) must NOT fuse.
        SpineGraphTestBuilder b("broadcast_conv_add_reject");
        InitializerData       data;
        b.AddInput("x", { 1, 4, 4, 16 }, kFloat32);
        b.AddInput("res", { 1, 1, 1, 16 }, kFloat32);
        b.AddInitializer("w", { 16, 16, 1, 1 }, kFloat32);
        data["w"] = Bytes(std::vector<float>(16 * 16, 0.0625f));
        b.AddTensor("c_out", { 1, 4, 4, 16 }, kFloat32);
        b.AddOutput("y", { 1, 4, 4, 16 }, kFloat32);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 1, 1 });
        b.AddNode("add", "Add", { "c_out", "res" }, { "y" });
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        EXPECT_TRUE(opt.Forward("pd_op.conv2d_im2col_mmt4d_with_binary").empty());
        EXPECT_EQ(opt.Forward("pd_op.add").size(), 1u);
    }
    {
        // Runtime-RHS MatMul + Add must NOT fuse.
        SpineGraphTestBuilder b("runtime_rhs_mm_add_reject");
        b.AddInput("a", { 4, 16 }, kFloat32);
        b.AddInput("b", { 16, 32 }, kFloat32);
        b.AddInput("res", { 4, 32 }, kFloat32);
        b.AddTensor("m_out", { 4, 32 }, kFloat32);
        b.AddOutput("y", { 4, 32 }, kFloat32);
        b.AddNode("mm", "MatMul", { "a", "b" }, { "m_out" });
        b.AddNode("add", "Add", { "m_out", "res" }, { "y" });
        OptimizedGraph opt(b.Build(), {}, /*default_consumer=*/true);
        EXPECT_TRUE(opt.Forward("pd_op.matmul_mmt4d_constant_with_binary").empty());
        EXPECT_EQ(opt.Forward("pd_op.add").size(), 1u);
    }
    // Non-pointwise 1x1 Conv (stride > 1, pad > 0, or group > 1) + Add must NOT fuse.
    for (const int mode : { 0, 1, 2 }) {
        SpineGraphTestBuilder b("non_pw_1x1_conv_add_reject");
        InitializerData       data;
        const int64_t         groups = mode == 2 ? 2 : 1;
        const SpineDims       in_s   = mode == 0 ? SpineDims{ 1, 8, 8, 16 } : SpineDims{ 1, 4, 4, 16 };
        const SpineDims       out_s  = mode == 1 ? SpineDims{ 1, 6, 6, 16 } : SpineDims{ 1, 4, 4, 16 };
        b.AddInput("x", in_s, kFloat32);
        b.AddInput("res", out_s, kFloat32);
        b.AddInitializer("w", { 16, 16 / groups, 1, 1 }, kFloat32);
        data["w"] = Bytes(std::vector<float>(16 * (16 / groups), 0.0625f));
        b.AddTensor("c_out", out_s, kFloat32);
        b.AddOutput("y", out_s, kFloat32);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", SpineDims{ 1, 1 });
        if (mode == 0) {
            conv.AddAttribute("strides", SpineDims{ 2, 2 });
        }
        if (mode == 1) {
            conv.AddAttribute("pads", SpineDims{ 1, 1, 1, 1 });
        }
        if (mode == 2) {
            conv.AddAttribute("group", static_cast<int>(groups));
        }
        b.AddNode("add", "Add", { "c_out", "res" }, { "y" });
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        EXPECT_TRUE(opt.Forward("pd_op.conv2d_im2col_mmt4d_with_binary").empty()) << "mode=" << mode;
        EXPECT_EQ(opt.Forward("pd_op.add").size(), 1u) << "mode=" << mode;
    }
}

TEST(OptimizerConvMatmul, ConstantMatmulClipEpilogueFusionAndGuards) {
    using namespace core::dtype;

    // 1. DynamicQuantizeMatMul (dynamic 3D, with/without bias, FP32 & FP16 output) + constant Clip fuses into
    //    matmul_mmt4d_constant (epilogue=138), eliminating standalone pd_op.clip.
    for (const bool with_bias : { false, true }) {
        for (const bool fp16_out : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "bias=" << with_bias << " f16=" << fp16_out);
            SpineGraphTestBuilder b("dqmm_clip");
            const SpineDims       dyn{ core::kSpineDynamicDim, core::kSpineDynamicDim, 16 };
            const SpineDims       out_s{ core::kSpineDynamicDim, core::kSpineDynamicDim, 32 };
            b.AddInput("a", dyn, kFloat32);
            b.AddInitializer("b", { 16, 32 }, kInt8);
            b.AddInitializer("s", { 32 }, kFloat32);
            InitializerData data{
                { "b", Bytes(std::vector<int8_t>(16 * 32, 2))      },
                { "s", Bytes(std::vector<float>(32,       0.125f)) },
            };
            b.AddTensor("mm", out_s, kFloat32);
            std::vector<std::string> inputs{ "a", "b", "s" };
            if (with_bias) {
                b.AddInitializer("bias", { 32 }, kFloat32);
                data["bias"] = Bytes(std::vector<float>(32, 0.25f));
                inputs.push_back("");
                inputs.push_back("bias");
            }
            auto & node     = b.AddNode("dq_mm", "DynamicQuantizeMatMul", inputs, { "mm" });
            node.OpDomain() = "com.microsoft";
            node.SetSinceVersion(1);

            if (fp16_out) {
                b.AddTensor("mm16", out_s, kFloat16);
                b.AddNode("cast", "Cast", { "mm" }, { "mm16" }).AddAttribute("to", 10);
                b.AddInitializer("lo", {}, kFloat16);
                b.AddInitializer("hi", {}, kFloat16);
                data["lo"] = Bytes<uint16_t>({ 0xc600 });  // -6.0
                data["hi"] = Bytes<uint16_t>({ 0x4600 });  //  6.0
                b.AddOutput("y", out_s, kFloat16);
                b.AddNode("clip", "Clip", { "mm16", "lo", "hi" }, { "y" });
            } else {
                b.AddInitializer("lo", {}, kFloat32);
                b.AddInitializer("hi", {}, kFloat32);
                data["lo"] = Bytes<float>({ -1.5f });
                data["hi"] = Bytes<float>({ 0.1f });  // non-FP16-exact allowed on non-HP DEQUANT
                b.AddOutput("y", out_s, kFloat32);
                b.AddNode("clip", "Clip", { "mm", "lo", "hi" }, { "y" });
            }
            OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
            EXPECT_TRUE(opt.Forward("pd_op.clip").empty());
            const auto mms = opt.Forward("pd_op.matmul_mmt4d_constant");
            ASSERT_EQ(mms.size(), 1u);
            auto * mm = mms.front();
            EXPECT_EQ(pir::IntAttr(mm, "epilogue"), 138);
            EXPECT_EQ(static_cast<bool>(mm->operand_source(2)), with_bias);
            ASSERT_TRUE(static_cast<bool>(mm->operand_source(3)));
            ASSERT_TRUE(static_cast<bool>(mm->operand_source(4)));
            EXPECT_TRUE(OptimizedGraph::OwnedByInit(mm->operand_source(3)));
            EXPECT_TRUE(OptimizedGraph::OwnedByInit(mm->operand_source(4)));
            EXPECT_NEAR(paddle::dialect::ReadAssignValueSplat(OptimizedGraph::PreparedSource(mm->operand_source(3)))
                            ->to<double>(),
                        fp16_out ? -6.0 : -1.5, 1e-6);
            EXPECT_NEAR(paddle::dialect::ReadAssignValueSplat(OptimizedGraph::PreparedSource(mm->operand_source(4)))
                            ->to<double>(),
                        fp16_out ? 6.0 : 0.1, 1e-6);
        }
    }

    // 2. Static QDQ HP DEQUANT MatMul + Clip: exact FP16 bounds fuse; inexact FP16 bound stays standalone.
    for (const bool exact : { true, false }) {
        SpineGraphTestBuilder b("hp_dequant_mm_clip");
        InitializerData       data;
        b.AddInput("x", { 4, 8 }, kInt8);
        b.AddInitializer("w", { 8, 32 }, kInt8);
        data["w"] = Bytes(std::vector<int8_t>(8 * 32, 2));
        AddEncoding(b, data, "x", .25f, 3, {});
        AddEncoding(b, data, "w", .125f, 0, {});
        b.AddTensor("xr", { 4, 8 }, kFloat32);
        b.AddTensor("wr", { 8, 32 }, kFloat32);
        b.AddTensor("raw", { 4, 32 }, kFloat32);
        b.AddOutput("y", { 4, 32 }, kFloat32);
        b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xr" });
        b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wr" });
        b.AddNode("mm", "MatMul", { "xr", "wr" }, { "raw" });
        auto & clip = b.AddNode("clip", "Clip", { "raw" }, { "y" });
        clip.AddAttribute("min", -1.5f);
        clip.AddAttribute("max", exact ? 2.25f : 0.1f);
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        const auto     mms = opt.Forward("pd_op.matmul_mmt4d_constant");
        ASSERT_EQ(mms.size(), 1u);
        if (exact) {
            EXPECT_TRUE(opt.Forward("pd_op.clip").empty());
            EXPECT_TRUE(static_cast<bool>(mms.front()->operand_source(3)));
            EXPECT_TRUE(static_cast<bool>(mms.front()->operand_source(4)));
        } else {
            EXPECT_EQ(opt.Forward("pd_op.clip").size(), 1u);
            EXPECT_FALSE(static_cast<bool>(mms.front()->operand_source(3)));
            EXPECT_FALSE(static_cast<bool>(mms.front()->operand_source(4)));
        }
    }

    // 3. Biasless floating MatMul + Relu/Clip upgrades epilogue from kNone (0) to kAddBiasRelu (136),
    //    never emitting uninstantiated standalone MinMaxClip (128); one-sided Clip leaves max null.
    for (const auto dtype : { kFloat32, kFloat16 }) {
        for (const int kind : { 0, 1, 2 }) {  // 0=Relu, 1=Clip(min,max), 2=Clip(min only)
            SpineGraphTestBuilder b("float_nobias_mm_act");
            InitializerData       data;
            b.AddInput("x", { 4, 16 }, dtype);
            b.AddInitializer("w", { 16, 32 }, dtype);
            data["w"] = dtype == kFloat32 ? Bytes(std::vector<float>(16 * 32, 0.125f)) :
                                            Bytes(std::vector<uint16_t>(16 * 32, 0x3000));
            b.AddTensor("mm_out", { 4, 32 }, dtype);
            b.AddOutput("y", { 4, 32 }, dtype);
            b.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" });
            if (kind == 0) {
                b.AddNode("relu", "Relu", { "mm_out" }, { "y" });
            } else {
                auto & clip = b.AddNode("clip", "Clip", { "mm_out" }, { "y" });
                clip.AddAttribute("min", -2.f);
                if (kind == 1) {
                    clip.AddAttribute("max", 3.f);
                }
            }
            OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
            EXPECT_TRUE(opt.Forward("pd_op.relu").empty());
            EXPECT_TRUE(opt.Forward("pd_op.clip").empty());
            const auto mms = opt.Forward("pd_op.matmul_mmt4d_constant");
            ASSERT_EQ(mms.size(), 1u);
            EXPECT_EQ(pir::IntAttr(mms.front(), "epilogue"), paddle::dialect::SpineEpilogue::kAddBiasRelu);
            EXPECT_FALSE(static_cast<bool>(mms.front()->operand_source(2)));
            EXPECT_TRUE(static_cast<bool>(mms.front()->operand_source(3)));
            EXPECT_EQ(static_cast<bool>(mms.front()->operand_source(4)), kind == 1);
        }
    }

    // 4. Runtime-bounded Clip stays standalone on constant MatMul (and Conv) rather than feeding non-const bounds.
    {
        SpineGraphTestBuilder b("mm_runtime_clip_reject");
        b.AddInput("x", { 4, 16 }, kFloat32);
        b.AddInput("lo", {}, kFloat32);
        b.AddInput("hi", {}, kFloat32);
        b.AddInitializer("w", { 16, 32 }, kFloat32);
        b.AddTensor("mm_out", { 4, 32 }, kFloat32);
        b.AddOutput("y", { 4, 32 }, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" });
        b.AddNode("clip", "Clip", { "mm_out", "lo", "hi" }, { "y" });
        OptimizedGraph opt(b.Build(),
                           {
                               { "w", Bytes(std::vector<float>(16 * 32, 0.125f)) }
        },
                           /*default_consumer=*/true);
        EXPECT_EQ(opt.Forward("pd_op.clip").size(), 1u);
        const auto mms = opt.Forward("pd_op.matmul_mmt4d_constant");
        ASSERT_EQ(mms.size(), 1u);
        EXPECT_EQ(pir::IntAttr(mms.front(), "epilogue"), paddle::dialect::SpineEpilogue::kNone);
        EXPECT_FALSE(static_cast<bool>(mms.front()->operand_source(3)));
        EXPECT_FALSE(static_cast<bool>(mms.front()->operand_source(4)));
    }

    // 5. INT8 requant MatMul + DQ -> Clip -> Q fuses into code-domain bounds on matmul_mmt4d_constant.
    {
        SpineGraphTestBuilder b("int8_mm_clip");
        InitializerData       data;
        b.AddInput("x", { 4, 16 }, kInt8);
        b.AddInitializer("w", { 16, 32 }, kInt8);
        data["w"] = Bytes(std::vector<int8_t>(16 * 32, 1));
        AddEncoding(b, data, "x", .125f, 2, {});
        AddEncoding(b, data, "w", .25f, 0, {});
        AddEncoding(b, data, "y", .5f, -4, {});
        b.AddTensor("xdq", { 4, 16 }, kFloat32);
        b.AddTensor("wdq", { 16, 32 }, kFloat32);
        b.AddTensor("mr", { 4, 32 }, kFloat32);
        b.AddTensor("mq", { 4, 32 }, kInt8);
        b.AddTensor("md", { 4, 32 }, kFloat32);
        b.AddTensor("cl", { 4, 32 }, kFloat32);
        b.AddOutput("y", { 4, 32 }, kInt8);
        b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xdq" });
        b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wdq" });
        b.AddNode("mm", "MatMul", { "xdq", "wdq" }, { "mr" });
        b.AddNode("qm", "QuantizeLinear", { "mr", "y_scale", "y_zero" }, { "mq" });
        b.AddNode("dm", "DequantizeLinear", { "mq", "y_scale", "y_zero" }, { "md" });
        auto & clip = b.AddNode("clip", "Clip", { "md" }, { "cl" });
        clip.AddAttribute("min", 0.f);
        clip.AddAttribute("max", 6.f);
        b.AddNode("qy", "QuantizeLinear", { "cl", "y_scale", "y_zero" }, { "y" });
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        EXPECT_TRUE(opt.Forward("pd_op.clip").empty());
        const auto mms = opt.Forward("pd_op.matmul_mmt4d_constant");
        ASSERT_EQ(mms.size(), 1u);
        EXPECT_EQ(paddle::dialect::ReadAssignValueSplat(OptimizedGraph::PreparedSource(mms.front()->operand_source(3)))
                      ->to<double>(),
                  -4.0);
        EXPECT_EQ(paddle::dialect::ReadAssignValueSplat(OptimizedGraph::PreparedSource(mms.front()->operand_source(4)))
                      ->to<double>(),
                  8.0);
    }

    // 6. Clip-before-Add fuses both into matmul_mmt4d_constant_with_binary; Clip-after-Add keeps Clip standalone.
    for (const bool clip_before_add : { true, false }) {
        SpineGraphTestBuilder b("dqmm_clip_add_order");
        b.AddInput("a", { 4, 16 }, kFloat32);
        b.AddInput("res", { 4, 32 }, kFloat32);
        b.AddInitializer("b", { 16, 32 }, kInt8);
        b.AddInitializer("s", { 32 }, kFloat32);
        InitializerData data{
            { "b", Bytes(std::vector<int8_t>(16 * 32, 2))      },
            { "s", Bytes(std::vector<float>(32,       0.125f)) },
        };
        b.AddTensor("mm", { 4, 32 }, kFloat32);
        b.AddTensor("mid", { 4, 32 }, kFloat32);
        b.AddOutput("y", { 4, 32 }, kFloat32);
        auto & node     = b.AddNode("dq_mm", "DynamicQuantizeMatMul", { "a", "b", "s" }, { "mm" });
        node.OpDomain() = "com.microsoft";
        node.SetSinceVersion(1);
        if (clip_before_add) {
            auto & clip = b.AddNode("clip", "Clip", { "mm" }, { "mid" });
            clip.AddAttribute("min", -2.f);
            clip.AddAttribute("max", 3.f);
            b.AddNode("add", "Add", { "mid", "res" }, { "y" });
        } else {
            b.AddNode("add", "Add", { "mm", "res" }, { "mid" });
            auto & clip = b.AddNode("clip", "Clip", { "mid" }, { "y" });
            clip.AddAttribute("min", -2.f);
            clip.AddAttribute("max", 3.f);
        }
        OptimizedGraph opt(b.Build(), data, /*default_consumer=*/true);
        const auto     fused = opt.Forward("pd_op.matmul_mmt4d_constant_with_binary");
        ASSERT_EQ(fused.size(), 1u);
        EXPECT_TRUE(opt.Forward("pd_op.add").empty());
        if (clip_before_add) {
            EXPECT_TRUE(opt.Forward("pd_op.clip").empty());
            EXPECT_TRUE(static_cast<bool>(fused.front()->operand_source(3)));
            EXPECT_TRUE(static_cast<bool>(fused.front()->operand_source(4)));
        } else {
            EXPECT_EQ(opt.Forward("pd_op.clip").size(), 1u);
            EXPECT_FALSE(static_cast<bool>(fused.front()->operand_source(3)));
            EXPECT_FALSE(static_cast<bool>(fused.front()->operand_source(4)));
        }
    }
}

}  // namespace spacemit::optimizer_test
