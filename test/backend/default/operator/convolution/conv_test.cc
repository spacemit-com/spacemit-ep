// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/spine_default_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "core/core.h"
#include "operator_test_utils.h"
#include "pir_item_fixture.h"
#include "spert_arch_info.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <vector>

namespace spacemit::test {
namespace {
constexpr double kInputScale = 1.0 / 8, kOutputScale = 1.0 / 8;
constexpr int    kInputZeroPoint = 3, kOutputZeroPoint = -9;

bool SupportsDirectConv2dInt8() {
    const auto backend = spert::backend_info(spert::default_backend());
    const auto arch    = SpineCoreArchID(backend.core_arch_id);
    return ((arch == SpineCoreArchID::CoreArchA60 || arch == SpineCoreArchID::CoreArchX100) && backend.vlen == 32) ||
           (arch == SpineCoreArchID::CoreArchA100 && backend.vlen == 128);
}

// ============================================================================
// Dynamic Conv & QDQ Regression Tests
// ============================================================================

TEST(OperatorDynamicConv, PreservesRealOutputWhenAViewFeedsAnExplicitQuantizer) {
    using namespace core::dtype;
    GraphBuilder builder("rounding_boundary");
    TensorMap    initializers;
    const Dims   shape{ 1, 1, 4, 1 }, view_shape{ 1, 4, 1, 1 }, joined_shape{ 1, 5, 1, 1 };
    builder.AddInput("x", shape, kFloat32);
    AddInitializer(builder, initializers, "prefix", kFloat32, { 1, 1, 1, 1 }, { 1 });
    AddInitializer(builder, initializers, "codes", kInt8, { 1, 1, 1, 1 }, { 2 });
    AddInitializer(builder, initializers, "ws", kFloat32, {}, { .5 });
    AddInitializer(builder, initializers, "ys", kFloat32, {}, { .25 });
    AddInitializer(builder, initializers, "zero", kInt8, {}, { 0 });
    builder.AddTensor("weight", { 1, 1, 1, 1 }, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "codes", "ws", "zero" }, { "weight" });
    builder.AddOutput("real", shape, kFloat32);
    builder.AddNode("conv", "Conv", { "x", "weight" }, { "real" }).OpDomain() = framework::kMSInternalNHWCDomain;
    builder.AddTensor("view", view_shape, kFloat32);
    builder.AddNode("permute", "Transpose", { "real" }, { "view" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
    builder.AddTensor("joined", joined_shape, kFloat32);
    builder.AddNode("join", "Concat", { "prefix", "view" }, { "joined" }).AddAttribute("axis", 1);
    builder.AddOutput("q", joined_shape, kInt8);
    builder.AddNode("round", "QuantizeLinear", { "joined", "ys", "zero" }, { "q" });
    const TensorMap frame{
        { "x", MakeTensor(kFloat32, shape, { 0, .25, 1.75, 255 }) }
    };
    const auto result = RunGraph(builder.Build(), frame, initializers, 2, "conv_nd_mmt4d");
    ExpectTensorNear(result.at("real"), kFloat32, shape, { 0, .25, 1.75, 255 }, 0);
    ExpectTensorNear(result.at("q"), kInt8, joined_shape, { 4, 0, 1, 7, 127 }, 0);
}

TEST(OperatorDynamicConv, ReusesOnlyTheMatchingSignedActivationEncoding) {
    using namespace core::dtype;
    for (const bool shared_encoding : { false, true }) {
        SCOPED_TRACE(shared_encoding);
        GraphBuilder builder("live_conv_encoding");
        TensorMap    initializers;
        const Dims   shape{ 1, 1, 4, 1 };
        builder.AddInput("x", shape, kFloat32);
        builder.AddOutput("codes", shape, kInt8);
        builder.AddTensor("xs", {}, kFloat32);
        builder.AddTensor("xz", {}, kInt8);
        builder.AddNode("encode", "DynamicQuantizeLinear", { "x" }, { "codes", "xs", "xz" })
            .AddAttribute("dtype", int(ONNX_NAMESPACE::TensorProto_DataType_INT8));
        if (!shared_encoding) {
            builder.AddInput("alternate_scale", {}, kFloat32);
        }
        builder.AddTensor("real", shape, kFloat32);
        builder.AddNode("decode_x", "DequantizeLinear", { "codes", shared_encoding ? "xs" : "alternate_scale", "xz" },
                        { "real" });
        AddInitializer(builder, initializers, "w", kInt8, { 1, 1, 1, 1 }, { 2 });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { .5 });
        AddInitializer(builder, initializers, "wz", kInt8, {}, { 0 });
        builder.AddTensor("weight", { 1, 1, 1, 1 }, kFloat32);
        builder.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "wz" }, { "weight" });
        builder.AddOutput("y", shape, kFloat32);
        builder.AddNode("conv", "Conv", { "real", "weight" }, { "y" }).OpDomain() = framework::kMSInternalNHWCDomain;
        TensorMap frame{
            { "x", MakeTensor(kFloat32, shape, { 0, .25, 1.75, 255 }) }
        };
        if (!shared_encoding) {
            frame.emplace("alternate_scale", MakeTensor(kFloat32, {}, { .5 }));
        }
        const auto result =
            RunGraph(builder.Build(), frame, initializers, 2, shared_encoding ? "conv_nd_mmt4d_int8" : "conv_nd_mmt4d");
        ExpectTensorNear(result.at("codes"), kInt8, shape, { -128, -128, -126, 127 }, 0);
        const auto expected =
            shared_encoding ? std::vector<double>{ 0, 0, 2, 255 } : std::vector<double>{ 0, 0, 1, 127.5 };
        ExpectTensorNear(result.at("y"), kFloat32, shape, expected, 0);
    }
}

TEST(OperatorDynamicConv, UsesEachFramesActivationEncodingForWeightsBiasAndPadding) {
    using namespace core::dtype;
    GraphBuilder builder("dynamic_conv");
    TensorMap    initializers;
    const Dims   x_shape{ 1, 2, 2, 1 }, y_shape{ 1, 2, 2, 2 }, w_shape{ 2, 1, 3, 3 };
    builder.AddInput("x", x_shape, kFloat32);
    builder.AddOutput("y", y_shape, kFloat32);
    std::vector<double> weights(18, 1);
    std::fill(weights.begin() + 9, weights.end(), -1);
    weights[13] = 3;
    AddInitializer(builder, initializers, "w", kInt8, w_shape, weights);
    AddInitializer(builder, initializers, "scales", kFloat32, { 2 }, { .25, .5 });
    AddInitializer(builder, initializers, "zeros", kInt8, { 2 }, { 0, 0 });
    AddInitializer(builder, initializers, "bias", kFloat32, { 2 }, { .5, -1 });
    builder.AddTensor("weight", w_shape, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "w", "scales", "zeros" }, { "weight" }).AddAttribute("axis", 0);
    auto & conv     = builder.AddNode("conv", "Conv", { "x", "weight", "bias" }, { "y" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims{ 3, 3 });
    conv.AddAttribute("pads", Dims{ 1, 1, 1, 1 });
    const TensorMap first{
        { "x", MakeTensor(kFloat32, x_shape, { 0, .25, 1.75, 255 }) }
    };
    const TensorMap second{
        { "x", MakeTensor(kFloat32, x_shape, { -64, -.125, 1.125, 63.5 }) }
    };
    const auto backend = spert::backend_info(spert::default_backend());
    const auto arch    = SpineCoreArchID(backend.core_arch_id);
    const bool direct =
        ((arch == SpineCoreArchID::CoreArchA60 || arch == SpineCoreArchID::CoreArchX100) && backend.vlen == 32) ||
        (arch == SpineCoreArchID::CoreArchA100 && backend.vlen == 128);
    const auto expected_dispatch = direct ? "conv2d_direct_int8" : "conv_nd_mmt4d_int8";
    const auto dynamic = RunGraphSequence(builder.Build(), { first, second }, initializers, 3, expected_dispatch);
    ExpectTensorNear(dynamic[0].at("y"), kFloat32, y_shape,
                     { 64.75, -129.5, 64.75, -129.5, 64.75, -125.5, 64.75, 380.5 }, 0);
    ExpectTensorNear(dynamic[1].at("y"), kFloat32, y_shape, { .625, -129.25, .625, -1.25, .625, .75, .625, 125.75 }, 0);
}

TEST(OperatorDynamicConv, DequantizesDilatedWindowsInTheDeclaredRealType) {
    using namespace core::dtype;
    const auto backend = spert::backend_info(spert::default_backend());
    const bool k3      = SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchA100 && backend.vlen == 128;
    for (size_t rank : { 1u, 2u, 3u }) {
        for (const auto dtype : { kFloat16, kFloat32 }) {
            SCOPED_TRACE(::testing::Message() << "rank=" << rank << " dtype=" << core::DTypeName(dtype));
            GraphBuilder builder("dynamic_conv_dilated");
            TensorMap    initializers;
            Dims         x(rank + 2, 1), w(rank + 2, 1), y(rank + 2, 1);
            x[rank] = y[rank] = 4;
            x.back() = w[1] = w.back() = 3;
            builder.AddInput("x", x, dtype);
            AddInitializer(builder, initializers, "w", kInt8, w, { 0, 0, 0, 0, 0, 0, 2, 1, -1 });
            AddInitializer(builder, initializers, "scale", dtype, {}, { .5 });
            AddInitializer(builder, initializers, "bias", dtype, { 1 }, { .25 });
            builder.AddTensor("weight", w, dtype);
            builder.AddNode("decode", "DequantizeLinear", { "w", "scale" }, { "weight" }).SetSinceVersion(19);
            builder.AddOutput("y", y, dtype);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "weight", "bias" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            Dims dilations(rank, 1), pads(2 * rank, 0);
            dilations.back() = pads[rank - 1] = pads.back() = 3;
            conv.AddAttribute("dilations", dilations);
            conv.AddAttribute("pads", pads);
            const TensorMap first{
                { "x", MakeTensor(dtype, x, { 0, 0, 0, .25, .25, .25, 1.75, 1.75, 1.75, 255, 255, 255 }) }
            };
            const TensorMap second{
                { "x",
                 MakeTensor(dtype, x, { -64, -64, -64, -.125, -.125, -.125, 1.125, 1.125, 1.125, 63.5, 63.5, 63.5 }) }
            };
            const bool direct = k3 && rank == 1;
            const auto frames = RunGraphSequence(builder.Build(), { first, second }, initializers, 3,
                                                 direct ? "conv1d_direct_int8" : "conv_nd_mmt4d_int8");
            ExpectTensorNear(frames[0].at("y"), dtype, y, { -127.25, .25, 1.25, 127.75 }, 0);
            ExpectTensorNear(frames[1].at("y"), dtype, y, { -63.5, .25, .75, -32 }, 0);
        }
    }
}

TEST(OperatorDynamicConv, Direct1dFixedWidthsAndMmt4dFallback) {
    using namespace core::dtype;
    const auto backend = spert::backend_info(spert::default_backend());
    const bool k3      = SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchA100 && backend.vlen == 128;
    const bool k1      = (SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchA60 ||
                     SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchX100) &&
                    backend.vlen == 32;

    struct Case {
        int64_t    ic, oc, kw, dilation, pad, w1, w2;
        DLDataType out_dtype;
        int        groups = 1;
    };

    // Covers VITS Piper (kw=5 d=2/6, kw=7 d=12), MMT4D fallback (kw=19 d=1),
    // even/small kw (kw=2 d=3), and REQUANT (i8) + DEQUANT (f32 / f16) outputs.
    const std::vector<Case> cases = {
        { 19, 35, 2, 3, 2, 21, 39, kFloat32 },
        { 19, 35, 5, 2, 4, 23, 45, kFloat16 },
        { 17, 33, 5, 16, 32, 41, 77, kFloat32 },
        { 33, 35, 5, 6, 12, 37, 65, kInt8 },
        { 17, 33, 7, 12, 36, 41, 77, kFloat32 },
        { 17, 33, 7, 12, 36, 41, 77, kFloat16 },
        { 17, 33, 19, 1, 9, 25, 53, kInt8 },
        { 17, 17, 11, 1, 5, 54, 236, kFloat32, 17 },
        { 17, 34, 11, 1, 5, 54, 236, kFloat16, 17 },
    };
    for (const auto & tc : cases) {
        const auto icg      = tc.ic / tc.groups;
        const auto ocg      = tc.oc / tc.groups;
        const bool fixed_kw = tc.kw == 3 || tc.kw == 5 || tc.kw == 7 || tc.kw == 11;
        const bool direct   = fixed_kw && (k3 || (k1 && tc.dilation == 1));
        const bool requant  = tc.out_dtype == kInt8;
        const bool half     = tc.out_dtype == kFloat16;
        SCOPED_TRACE(::testing::Message()
                     << "kw=" << tc.kw << " d=" << tc.dilation << " out=" << core::DTypeName(tc.out_dtype));
        GraphBuilder builder("direct1d_fixed_widths");
        TensorMap    initializers;
        const auto   out_dtype = tc.out_dtype;
        const int    x_zp = 3, y_zp = -7;
        const float  x_scale = 0.25f, w_scale = 0.125f, y_scale = 0.5f;

        std::vector<double> w_vals(size_t(tc.oc * icg * tc.kw));
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = double((int(i * 5 + 3) % 7) - 3);
        }
        std::vector<double> b_vals(size_t(tc.oc));
        for (int64_t o = 0; o < tc.oc; ++o) {
            b_vals[size_t(o)] = double((o % 9) - 4) * 0.25;
        }

        const Dims dyn_x{ 1, core::kSpineDynamicDim, tc.ic };
        const Dims dyn_y{ 1, core::kSpineDynamicDim, tc.oc };
        const Dims w_shape{ tc.oc, icg, tc.kw };
        builder.AddInput("x", dyn_x, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, w_shape, w_vals);
        AddInitializer(builder, initializers, "b", kFloat32, { tc.oc }, b_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, {}, { x_scale });
        AddInitializer(builder, initializers, "xz", kInt8, {}, { double(x_zp) });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { w_scale });
        AddInitializer(builder, initializers, "wz", kInt8, {}, { 0.0 });
        builder.AddTensor("xf", dyn_x, kFloat32);
        builder.AddTensor("wf", w_shape, kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xf" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wf" });
        if (requant) {
            AddInitializer(builder, initializers, "ys", kFloat32, {}, { y_scale });
            AddInitializer(builder, initializers, "yz", kInt8, {}, { double(y_zp) });
            builder.AddTensor("yf", dyn_y, kFloat32);
            builder.AddOutput("y", dyn_y, kInt8);
            auto & conv     = builder.AddNode("conv", "Conv", { "xf", "wf", "b" }, { "yf" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", tc.groups);
            conv.AddAttribute("dilations", Dims{ tc.dilation });
            conv.AddAttribute("pads", Dims{ tc.pad, tc.pad });
            builder.AddNode("yq", "QuantizeLinear", { "yf", "ys", "yz" }, { "y" });
        } else if (half) {
            builder.AddTensor("yf", dyn_y, kFloat32);
            builder.AddOutput("y", dyn_y, kFloat16);
            auto & conv     = builder.AddNode("conv", "Conv", { "xf", "wf", "b" }, { "yf" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", tc.groups);
            conv.AddAttribute("dilations", Dims{ tc.dilation });
            conv.AddAttribute("pads", Dims{ tc.pad, tc.pad });
            builder.AddNode("cast", "Cast", { "yf" }, { "y" })
                .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
        } else {
            builder.AddOutput("y", dyn_y, kFloat32);
            auto & conv     = builder.AddNode("conv", "Conv", { "xf", "wf", "b" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", tc.groups);
            conv.AddAttribute("dilations", Dims{ tc.dilation });
            conv.AddAttribute("pads", Dims{ tc.pad, tc.pad });
        }

        auto make_frame = [&](int64_t width, int seed) {
            std::vector<double> x_vals(size_t(width * tc.ic));
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = double((int(i * 11 + seed) % 13) - 6);
            }
            const int64_t       ow = width + 2 * tc.pad - tc.dilation * (tc.kw - 1);
            std::vector<double> ref(size_t(ow * tc.oc));
            for (int64_t ox = 0; ox < ow; ++ox) {
                for (int64_t oc = 0; oc < tc.oc; ++oc) {
                    int32_t acc = 0;
                    for (int64_t t = 0; t < tc.kw; ++t) {
                        const int64_t ix = ox + t * tc.dilation - tc.pad;
                        for (int64_t ic = 0; ic < icg; ++ic) {
                            const auto    channel = (oc / ocg) * icg + ic;
                            const int32_t xv =
                                (ix >= 0 && ix < width) ? int32_t(x_vals[size_t(ix * tc.ic + channel)]) : x_zp;
                            const int32_t wv = int32_t(w_vals[size_t((oc * icg + ic) * tc.kw + t)]);
                            acc += (xv - x_zp) * wv;
                        }
                    }
                    const float val = float(acc) * (x_scale * w_scale) + float(b_vals[size_t(oc)]);
                    if (requant) {
                        const int32_t q = std::clamp(int32_t(std::nearbyintf(val / y_scale)) + y_zp, -128, 127);
                        ref[size_t(ox * tc.oc + oc)] = double(q);
                    } else if (half) {
                        ref[size_t(ox * tc.oc + oc)] = double(float(_spe_fp16_(val)));
                    } else {
                        ref[size_t(ox * tc.oc + oc)] = double(val);
                    }
                }
            }
            return std::make_pair(MakeTensor(kInt8, { 1, width, tc.ic }, x_vals),
                                  std::make_pair(Dims{ 1, ow, tc.oc }, std::move(ref)));
        };

        auto         f1     = make_frame(tc.w1, 1);
        auto         f2     = make_frame(tc.w2, 5);
        auto         frames = RunGraphSequence(builder.Build(),
                                               {
                                           { { "x", f1.first } },
                                           { { "x", f2.first } },
                                       },
                                               initializers, 3, direct ? "conv1d_direct_int8" : "conv_nd_mmt4d_int8");
        const double tol    = requant ? 0.0 : half ? 1e-2 : 1e-4;
        ExpectTensorNear(frames[0].at("y"), out_dtype, f1.second.first, f1.second.second, tol);
        ExpectTensorNear(frames[1].at("y"), out_dtype, f2.second.first, f2.second.second, tol);
    }
}

TEST(OperatorDynamicConv, Direct2dHandlesFp32AndFp16DequantAcrossGeometries) {
    using namespace core::dtype;
    const auto backend = spert::backend_info(spert::default_backend());
    const bool k3      = SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchA100 && backend.vlen == 128;
    const bool k1      = (SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchA60 ||
                     SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchX100) &&
                    backend.vlen == 32;

    struct Case {
        int64_t    ih, iw, ic, oc, k, s, p;
        DLDataType out_dtype;
        bool       relu;
        bool       direct_ime1{ true };
        bool       direct_ime2{ true };
    };

    const std::vector<Case> cases = {
        { 7, 9, 19, 35, 3, 1, 1, kFloat32, false },
        { 7, 9, 19, 35, 3, 1, 1, kFloat16, true },
        { 11, 15, 17, 33, 3, 2, 1, kFloat32, true },
        { 11, 15, 17, 33, 3, 2, 1, kFloat16, false },
        { 9, 12, 17, 33, 5, 1, 2, kFloat32, false },
        { 9, 13, 33, 35, 5, 1, 2, kFloat16, true },
        { 5, 7, 3, 33, 5, 1, 2, kFloat32, false, false, false },
        { 5, 7, 31, 128, 5, 1, 2, kFloat16, true, false, false },
        { 15, 19, 3, 35, 7, 2, 3, kFloat32, false, false, false },
        { 15, 19, 3, 35, 7, 2, 3, kFloat16, true, false, false },
        { 9, 11, 4, 33, 7, 2, 3, kFloat32, false, false, true },
        { 9, 11, 32, 33, 7, 2, 3, kFloat16, true, false, true },
        { 9, 11, 33, 33, 7, 2, 3, kFloat32, false },
        { 9, 11, 33, 33, 7, 2, 3, kFloat16, true },
    };
    for (const auto & tc : cases) {
        const bool half = tc.out_dtype == kFloat16;
        SCOPED_TRACE(::testing::Message() << "k=" << tc.k << " s=" << tc.s << " out=" << core::DTypeName(tc.out_dtype)
                                          << " relu=" << tc.relu);
        const int64_t oh      = (tc.ih + 2 * tc.p - tc.k) / tc.s + 1;
        const int64_t ow      = (tc.iw + 2 * tc.p - tc.k) / tc.s + 1;
        const int     x_zp    = 5;
        const float   x_scale = 0.25f, w_scale = 0.125f;

        std::vector<double> x_vals(size_t(tc.ih * tc.iw * tc.ic));
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = double((int(i * 13 + 7) % 15) - 7);
        }
        std::vector<double> w_vals(size_t(tc.oc * tc.ic * tc.k * tc.k));
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = double((int(i * 5 + 1) % 7) - 3);
        }
        std::vector<double> b_vals(size_t(tc.oc));
        for (int64_t o = 0; o < tc.oc; ++o) {
            b_vals[size_t(o)] = double((o % 7) - 3) * 0.5;
        }

        GraphBuilder builder("direct2d_dequant");
        TensorMap    initializers;
        const Dims   x_shape{ 1, tc.ih, tc.iw, tc.ic };
        const Dims   w_shape{ tc.oc, tc.ic, tc.k, tc.k };
        const Dims   y_shape{ 1, oh, ow, tc.oc };
        builder.AddInput("x", x_shape, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, w_shape, w_vals);
        AddInitializer(builder, initializers, "b", kFloat32, { tc.oc }, b_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, {}, { x_scale });
        AddInitializer(builder, initializers, "xz", kInt8, {}, { double(x_zp) });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { w_scale });
        AddInitializer(builder, initializers, "wz", kInt8, {}, { 0.0 });
        builder.AddTensor("xf", x_shape, kFloat32);
        builder.AddTensor("wf", w_shape, kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xf" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wf" });

        std::string conv_out = (tc.relu || half) ? "yf" : "y";
        if (conv_out != "y") {
            builder.AddTensor(conv_out, y_shape, kFloat32);
        } else {
            builder.AddOutput("y", y_shape, kFloat32);
        }
        auto & conv     = builder.AddNode("conv", "Conv", { "xf", "wf", "b" }, { conv_out });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("strides", Dims{ tc.s, tc.s });
        conv.AddAttribute("pads", Dims{ tc.p, tc.p, tc.p, tc.p });

        std::string cur = conv_out;
        if (tc.relu) {
            std::string relu_out = half ? "yr" : "y";
            if (relu_out != "y") {
                builder.AddTensor(relu_out, y_shape, kFloat32);
            } else {
                builder.AddOutput("y", y_shape, kFloat32);
            }
            builder.AddNode("relu", "Relu", { cur }, { relu_out });
            cur = relu_out;
        }
        if (half) {
            builder.AddOutput("y", y_shape, kFloat16);
            builder.AddNode("cast", "Cast", { cur }, { "y" })
                .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
        }

        std::vector<double> ref(size_t(oh * ow * tc.oc));
        for (int64_t oy = 0; oy < oh; ++oy) {
            for (int64_t ox = 0; ox < ow; ++ox) {
                for (int64_t oc = 0; oc < tc.oc; ++oc) {
                    int32_t acc = 0;
                    for (int64_t ky = 0; ky < tc.k; ++ky) {
                        const int64_t iy = oy * tc.s + ky - tc.p;
                        for (int64_t kx = 0; kx < tc.k; ++kx) {
                            const int64_t ix = ox * tc.s + kx - tc.p;
                            for (int64_t ic = 0; ic < tc.ic; ++ic) {
                                const int32_t xv = (iy >= 0 && iy < tc.ih && ix >= 0 && ix < tc.iw) ?
                                                       int32_t(x_vals[size_t((iy * tc.iw + ix) * tc.ic + ic)]) :
                                                       x_zp;
                                const int32_t wv = int32_t(w_vals[size_t(((oc * tc.ic + ic) * tc.k + ky) * tc.k + kx)]);
                                acc += (xv - x_zp) * wv;
                            }
                        }
                    }
                    float val = float(acc) * (x_scale * w_scale) + float(b_vals[size_t(oc)]);
                    if (tc.relu && val < 0.0f) {
                        val = 0.0f;
                    }
                    ref[size_t((oy * ow + ox) * tc.oc + oc)] = half ? double(float(_spe_fp16_(val))) : double(val);
                }
            }
        }

        const bool expect_direct = (k3 && tc.direct_ime2) || (k1 && tc.direct_ime1);
        const auto result        = RunGraph(builder.Build(),
                                            {
                                         { "x", MakeTensor(kInt8, x_shape, x_vals) }
        },
                                            initializers, 3, expect_direct ? "conv2d_direct_int8" : "conv_nd_mmt4d_int8");
        ExpectTensorNear(result.at("y"), tc.out_dtype, y_shape, ref, half ? 1e-2 : 1e-4);
    }
}

TEST(OperatorDynamicConv, RoundsToHalfAfterApplyingTheDeferredScaleAndBias) {
    using namespace core::dtype;
    GraphBuilder builder("split_dequant_to_half");
    TensorMap    initializers;
    const Dims   shape{ 1, 1, 3, 1 }, weight{ 1, 1, 1, 1 };
    builder.AddInput("x", shape, kFloat32);
    AddInitializer(builder, initializers, "w", kInt8, weight, { 1 });
    AddInitializer(builder, initializers, "scale", kFloat32, {}, { std::ldexp(1.f, -30) });
    AddInitializer(builder, initializers, "bias", kFloat32, { 1 }, { .25 });
    builder.AddTensor("weight", weight, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "w", "scale" }, { "weight" });
    builder.AddTensor("real", shape, kFloat32);
    builder.AddNode("conv", "Conv", { "x", "weight", "bias" }, { "real" }).OpDomain() =
        framework::kMSInternalNHWCDomain;
    builder.AddOutput("y", shape, kFloat16);
    builder.AddNode("round", "Cast", { "real" }, { "y" })
        .AddAttribute("to", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
    const double step   = std::ldexp(1., 22);
    const auto   result = RunGraph(builder.Build(),
                                   {
                                     { "x", MakeTensor(kFloat32, shape, { 0, step, 255 * step }) }
    },
                                   initializers, 2, "conv_nd_mmt4d_int8");
    ExpectTensorNear(result.at("y"), kFloat16, shape, { .25, .25 + 1. / 256, .25 + 255. / 256 }, 0);
}

TEST(OperatorConvolutionQdq, PreservesSubnormalResultsWithFixedInputScales) {
    using namespace core::dtype;
    const Dims  shape{ 1, 1, 1, 1 };
    const float xs = std::ldexp(1.f, -125), ws = std::ldexp(1.f, -30);
    for (const bool transpose : { false, true }) {
        SCOPED_TRACE(transpose);
        GraphBuilder builder("fixed_subnormal_scale");
        TensorMap    initializers;
        builder.AddInput("x", shape, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, shape, { 127 });
        AddInitializer(builder, initializers, "xs", kFloat32, {}, { xs });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { ws });
        AddInitializer(builder, initializers, "zero", kInt8, {}, { 0 });
        builder.AddTensor("xr", shape, kFloat32);
        builder.AddTensor("wr", shape, kFloat32);
        builder.AddNode("decode_x", "DequantizeLinear", { "x", "xs", "zero" }, { "xr" });
        builder.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "zero" }, { "wr" });
        builder.AddOutput("y", shape, kFloat32);
        auto & conv     = builder.AddNode("conv", transpose ? "ConvTranspose" : "Conv", { "xr", "wr" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        const auto result =
            RunGraph(builder.Build(),
                     {
                         { "x", MakeTensor(kInt8, shape, { 127 }) }
        },
                     initializers, 2, transpose ? "conv_transpose_nd_mmt4d_int8" : "conv_nd_mmt4d_int8");
        ExpectTensorNear(result.at("y"), kFloat32, shape, { 252 * std::numeric_limits<float>::denorm_min() }, 0, 0);
    }
}

TEST(OperatorDynamicConv, AppliesSmallWeightScaleBeforeTheRuntimeScaleAndBias) {
    using namespace core::dtype;
    GraphBuilder builder("small_weight_scale");
    TensorMap    initializers;
    builder.AddInput("x", { 1, 1, 3, 1 }, kFloat32);
    builder.AddOutput("y", { 1, 1, 3, 2 }, kFloat32);
    AddInitializer(builder, initializers, "w", kInt8, { 2, 1, 1, 1 }, { 2, 127 });
    const float small_weight_scale = std::ldexp(1.f, -30);
    AddInitializer(builder, initializers, "scales", kFloat32, { 2 }, { .5, small_weight_scale });
    AddInitializer(builder, initializers, "zeros", kInt8, { 2 }, { 0, 0 });
    AddInitializer(builder, initializers, "bias", kFloat32, { 2 }, { .25, 0 });
    builder.AddTensor("weight", { 2, 1, 1, 1 }, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "w", "scales", "zeros" }, { "weight" }).AddAttribute("axis", 0);
    builder.AddNode("conv", "Conv", { "x", "weight", "bias" }, { "y" }).OpDomain() = framework::kMSInternalNHWCDomain;
    const float     tiny                                                           = std::ldexp(1.f, -125);
    const TensorMap first{
        { "x", MakeTensor(kFloat32, { 1, 1, 3, 1 }, { 0, tiny, 255 * tiny }) }
    };
    const TensorMap second{
        { "x", MakeTensor(kFloat32, { 1, 1, 3, 1 }, { -64, -.125, 63.5 }) }
    };
    const auto  outputs   = RunGraphSequence(builder.Build(), { first, second }, initializers, 2, "conv_nd_mmt4d_int8");
    const float projected = 127 * small_weight_scale;
    ExpectTensorNear(outputs[0].at("y"), kFloat32, { 1, 1, 3, 2 },
                     { .25, 0, .25, projected * tiny, .25, (255 * projected) * tiny }, 0);
    ExpectTensorNear(outputs[1].at("y"), kFloat32, { 1, 1, 3, 2 },
                     { -63.75, -64 * projected, .25, 0, 63.75, 63.5 * projected }, 0);
}

TEST(OperatorDynamicConv, HandlesExtremeFiniteActivationRangesOnTwoWorkers) {
    using namespace core::dtype;
    GraphBuilder builder("finite_activation_ranges");
    TensorMap    initializers;
    const Dims   shape{ 1, 1, 3, 2 };
    builder.AddInput("x", shape, kFloat32);
    builder.AddOutput("y", shape, kFloat32);
    AddInitializer(builder, initializers, "w", kInt8, { 2, 2, 1, 1 }, { 1, 0, 1, -1 });
    AddInitializer(builder, initializers, "scales", kFloat32, { 2 }, { .25, 200 });
    AddInitializer(builder, initializers, "zeros", kInt8, { 2 }, { 0, 0 });
    builder.AddTensor("weight", { 2, 2, 1, 1 }, kFloat32);
    builder.AddNode("decode", "DequantizeLinear", { "w", "scales", "zeros" }, { "weight" }).AddAttribute("axis", 0);
    builder.AddNode("conv", "Conv", { "x", "weight" }, { "y" }).OpDomain() = framework::kMSInternalNHWCDomain;
    const float     max                                                    = std::numeric_limits<float>::max();
    const float     step = std::nextafter(1.f / max, std::numeric_limits<float>::infinity());
    const TensorMap tiny{
        { "x", MakeTensor(kFloat32, shape, { 0, 0, step, step, 3 * step, 3 * step }) }
    };
    const TensorMap wide{
        { "x", MakeTensor(kFloat32, shape, { -max, -max, 0, 0, max, max }) }
    };
    const auto outputs = RunGraphSequence(builder.Build(), { tiny, wide }, initializers, 2, "conv_nd_mmt4d_int8");
    ExpectTensorNear(outputs[0].at("y"), kFloat32, shape, { 0, 0, .25f * step, 0, .75f * step, 0 }, 0);
    ExpectTensorNear(outputs[1].at("y"), kFloat32, shape, { -.25f * max, 0, 0, 0, .25f * max, 0 }, 0, .005);
}

// ============================================================================
// Parameterized 1D/2D/3D Conv Matrix (Fast + Full)
// ============================================================================

struct ConvProfile {
    int64_t                batch, input_channels, output_channels, groups;
    std::array<int64_t, 3> spatial;
};

constexpr const char * kSpatialAxes[]{ "D", "H", "W" };

struct ConvCase {
    int         spatial_rank;
    Precision   precision;
    int         kernel;
    int         stride;
    int         pad;
    ConvProfile profile;
    int         dilation          = 1;
    DType       dynamic_output    = core::dtype::kFloat32;
    int64_t     workers           = 3;
    bool        expect_direct     = false;
    bool        successive_inputs = false;
};

int64_t ElementCount(const Dims & shape) {
    int64_t count = 1;
    for (const auto extent : shape) {
        count *= extent;
    }
    return count;
}

Dims Coordinates(int64_t flat, const Dims & shape) {
    Dims coordinates(shape.size());
    for (size_t axis = shape.size(); axis > 0; --axis) {
        coordinates[axis - 1] = flat % shape[axis - 1];
        flat /= shape[axis - 1];
    }
    return coordinates;
}

std::vector<double> ConvReference(const ConvCase &            test,
                                  const Dims &                input_shape,
                                  const Dims &                output_shape,
                                  const std::vector<double> & input,
                                  const std::vector<double> & weight,
                                  const std::vector<double> & bias,
                                  const std::vector<double> & weight_scales) {
    const Dims        input_spatial(input_shape.begin() + 1, input_shape.end() - 1);
    const Dims        output_spatial(output_shape.begin() + 1, output_shape.end() - 1);
    const Dims        kernel_shape(test.spatial_rank, test.kernel);
    const auto        input_volume  = ElementCount(input_spatial);
    const auto        output_volume = ElementCount(output_spatial);
    const auto        kernel_volume = ElementCount(kernel_shape);
    const auto        ic            = input_shape.back();
    const auto        oc            = output_shape.back();
    const auto        group_ic      = ic / test.profile.groups;
    const auto        group_oc      = oc / test.profile.groups;
    const bool        quantized     = StorageType(test.precision) == core::dtype::kInt8;
    std::vector<Dims> kernel_coordinates;
    kernel_coordinates.reserve(kernel_volume);
    for (int64_t tap = 0; tap < kernel_volume; ++tap) {
        kernel_coordinates.push_back(Coordinates(tap, kernel_shape));
    }
    std::vector<double> output(ElementCount(output_shape));
    for (int64_t batch = 0; batch < input_shape[0]; ++batch) {
        for (int64_t position = 0; position < output_volume; ++position) {
            const auto out_coordinate = Coordinates(position, output_spatial);
            for (int64_t channel = 0; channel < oc; ++channel) {
                const auto group = channel / group_oc;
                double     sum   = 0;
                for (int64_t input_channel = 0; input_channel < group_ic; ++input_channel) {
                    for (int64_t tap = 0; tap < kernel_volume; ++tap) {
                        const auto & kernel_coordinate = kernel_coordinates[tap];
                        int64_t      input_position    = 0;
                        bool         inside            = true;
                        for (int axis = 0; axis < test.spatial_rank; ++axis) {
                            const auto coordinate =
                                out_coordinate[axis] * test.stride + kernel_coordinate[axis] * test.dilation - test.pad;
                            if (coordinate < 0 || coordinate >= input_spatial[axis]) {
                                inside = false;
                                break;
                            }
                            input_position = input_position * input_spatial[axis] + coordinate;
                        }
                        if (!inside) {
                            continue;
                        }
                        const auto x =
                            input[(batch * input_volume + input_position) * ic + group * group_ic + input_channel];
                        const auto w = weight[(channel * group_ic + input_channel) * kernel_volume + tap];
                        sum += (quantized ? x - kInputZeroPoint : x) * w;
                    }
                }
                sum += bias[channel];
                if (quantized) {
                    sum *= kInputScale * weight_scales[channel];
                    if (test.precision == Precision::StaticInt8) {
                        sum = std::nearbyint(sum / kOutputScale) + kOutputZeroPoint;
                        sum = std::max(-128.0, std::min(127.0, sum));
                    }
                }
                output[(batch * output_volume + position) * oc + channel] = sum;
            }
        }
    }
    return output;
}

class OperatorConv : public ::testing::TestWithParam<ConvCase> {};

TEST_P(OperatorConv, ExecutesChannelLastGraphWithImmutableWeightsAndBias) {
    const auto test         = GetParam();
    const auto input_dtype  = StorageType(test.precision);
    const auto output_dtype = OutputType(test.precision, test.dynamic_output);
    const bool quantized    = StorageType(test.precision) == core::dtype::kInt8;
    const bool requantized  = test.precision == Precision::StaticInt8;
    const Dims spatial(test.profile.spatial.end() - test.spatial_rank, test.profile.spatial.end());
    const auto ic = test.profile.input_channels, oc = test.profile.output_channels, groups = test.profile.groups;
    ASSERT_GT(groups, 0);
    ASSERT_EQ(ic % groups, 0);
    ASSERT_EQ(oc % groups, 0);
    Dims input_shape{ test.profile.batch };
    input_shape.insert(input_shape.end(), spatial.begin(), spatial.end());
    input_shape.push_back(ic);
    Dims       output_shape{ input_shape[0] };
    const auto effective_kernel = (test.kernel - 1) * test.dilation + 1;
    for (const auto extent : spatial) {
        const auto padded = extent + 2 * test.pad;
        output_shape.push_back(padded < effective_kernel ? 0 : (padded - effective_kernel) / test.stride + 1);
    }
    output_shape.push_back(oc);
    Dims weight_shape{ oc, ic / groups };
    weight_shape.insert(weight_shape.end(), test.spatial_rank, test.kernel);

    std::vector<double> input_values(ElementCount(input_shape));
    std::vector<double> weight_values(ElementCount(weight_shape));
    std::vector<double> bias_values(oc), weight_scales(oc), bias_scales(oc);
    for (size_t i = 0; i < input_values.size(); ++i) {
        const auto index = static_cast<int64_t>(i);
        input_values[i]  = quantized ? kInputZeroPoint + ((index * 7 + index / 11) % 9 - 4) :
                                       ((index * 37 + index / 11 + 11) % 29 - 14) / 16.0;
    }
    for (size_t i = 0; i < weight_values.size(); ++i) {
        const auto index = static_cast<int64_t>(i);
        weight_values[i] = quantized ? (index * 5 + index / 7) % 7 - 3 : ((index * 13 + index / 7 + 7) % 17 - 8) / 32.0;
    }
    for (int64_t channel = 0; channel < oc; ++channel) {
        bias_values[channel]   = quantized ? (channel * 7) % 19 - 9 : ((channel * 5) % 9 - 4) / 64.0;
        weight_scales[channel] = channel % 2 ? 1.0 / 8 : 1.0 / 16;
        bias_scales[channel]   = weight_scales[channel] * kInputScale;
    }

    GraphBuilder builder("operator_conv");
    TensorMap    initializers;
    const auto   input = MakeTensor(input_dtype, input_shape, input_values);
    builder.AddInput("x", input_shape, input_dtype);
    builder.AddOutput("y", output_shape, output_dtype);
    std::string data_name = "x", weight_name = "w", bias_name = "b", output_name = "y";
    AddInitializer(builder, initializers, "w", input_dtype, weight_shape, weight_values);
    if (quantized) {
        AddInitializer(builder, initializers, "x_scale", core::dtype::kFloat32, { 1 }, { kInputScale });
        AddInitializer(builder, initializers, "x_zero", core::dtype::kInt8, { 1 }, { kInputZeroPoint });
        AddInitializer(builder, initializers, "w_scale", core::dtype::kFloat32, { oc }, weight_scales);
        AddInitializer(builder, initializers, "w_zero", core::dtype::kInt8, { oc }, std::vector<double>(oc, 0));
        AddInitializer(builder, initializers, "b", core::dtype::kInt32, { oc }, bias_values);
        AddInitializer(builder, initializers, "b_scale", core::dtype::kFloat32, { oc }, bias_scales);
        AddInitializer(builder, initializers, "b_zero", core::dtype::kInt32, { oc }, std::vector<double>(oc, 0));
        const auto real_dtype = requantized ? core::dtype::kFloat32 : output_dtype;
        builder.AddTensor("x_real", input_shape, real_dtype);
        builder.AddTensor("w_real", weight_shape, real_dtype);
        builder.AddTensor("b_real", { oc }, real_dtype);
        if (requantized) {
            AddInitializer(builder, initializers, "y_scale", core::dtype::kFloat32, { 1 }, { kOutputScale });
            AddInitializer(builder, initializers, "y_zero", core::dtype::kInt8, { 1 }, { kOutputZeroPoint });
            builder.AddTensor("conv_real", output_shape, real_dtype);
        }
        builder.AddNode("input_dq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "x_real" });
        builder.AddNode("weight_dq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "w_real" })
            .AddAttribute("axis", 0);
        builder.AddNode("bias_dq", "DequantizeLinear", { "b", "b_scale", "b_zero" }, { "b_real" })
            .AddAttribute("axis", 0);
        data_name   = "x_real";
        weight_name = "w_real";
        bias_name   = "b_real";
        if (requantized) {
            output_name = "conv_real";
        }
    } else {
        AddInitializer(builder, initializers, "b", input_dtype, { oc }, bias_values);
    }
    auto & conv     = builder.AddNode("conv", "Conv", { data_name, weight_name, bias_name }, { output_name });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", std::vector<int>(test.spatial_rank, test.kernel));
    conv.AddAttribute("strides", std::vector<int>(test.spatial_rank, test.stride));
    conv.AddAttribute("pads", std::vector<int>(test.spatial_rank * 2, test.pad));
    conv.AddAttribute("dilations", std::vector<int>(test.spatial_rank, test.dilation));
    conv.AddAttribute("group", static_cast<int>(groups));
    if (requantized) {
        builder.AddNode("output_q", "QuantizeLinear", { "conv_real", "y_scale", "y_zero" }, { "y" });
    }

    const auto  reference = ConvReference(test, input_shape, output_shape, Values(input), Values(initializers.at("w")),
                                          Values(initializers.at("b")), weight_scales);
    const auto  expected  = Values(MakeTensor(output_dtype, output_shape, reference));
    std::string expected_dispatch;
    if (test.expect_direct && SupportsDirectConv2dInt8()) {
        expected_dispatch = "conv2d_direct_int8";
    } else if (test.workers == 8) {
        expected_dispatch = "conv_nd_mmt4d";
    }
    std::vector<TensorMap>           frames{ { { "x", input } } };
    std::vector<std::vector<double>> references{ expected };
    if (test.successive_inputs) {
        for (const auto multiplier : { 0.0, -1.0 }) {
            auto values = Values(input);
            for (auto & value : values) {
                value *= multiplier;
            }
            frames.push_back({
                { "x", MakeTensor(input_dtype, input_shape, values) }
            });
            auto result = reference;
            for (size_t i = 0; i < result.size(); ++i) {
                result[i] = (reference[i] - bias_values[i % oc]) * multiplier + bias_values[i % oc];
            }
            references.push_back(Values(MakeTensor(output_dtype, output_shape, result)));
        }
    }
    const auto outputs = RunGraphSequence(builder.Build(), frames, initializers, test.workers, expected_dispatch);
    ASSERT_EQ(outputs.size(), frames.size());
    const double atol = output_dtype == core::dtype::kFloat16 ? 2e-3 : requantized ? 1.0 : 1e-5;
    const double rtol = output_dtype == core::dtype::kFloat16 ? 2e-3 : requantized ? 0.0 : 1e-4;
    for (size_t frame = 0; frame < frames.size(); ++frame) {
        SCOPED_TRACE(frame);
        ASSERT_EQ(outputs[frame].size(), 1u);
        ASSERT_TRUE(outputs[frame].count("y"));
        ExpectTensorNear(outputs[frame].at("y"), output_dtype, output_shape, references[frame], atol, rtol);
    }
}

std::string ConvCaseName(const ::testing::TestParamInfo<ConvCase> & info) {
    const auto & test      = info.param;
    std::string  precision = PrecisionName(test.precision);
    if (test.precision == Precision::DynamicInt8) {
        precision += test.dynamic_output == core::dtype::kFloat16 ? "_f16" : "_f32";
    }
    auto name =
        "Conv" + std::to_string(test.spatial_rank) + "D_" + precision + "_B" + std::to_string(test.profile.batch);
    for (size_t axis = 3 - test.spatial_rank; axis < 3; ++axis) {
        name += "_" + std::string(kSpatialAxes[axis]) + std::to_string(test.profile.spatial[axis]);
    }
    name += "_IC" + std::to_string(test.profile.input_channels) + "_OC" + std::to_string(test.profile.output_channels) +
            "_G" + std::to_string(test.profile.groups) + "_K" + std::to_string(test.kernel) + "S" +
            std::to_string(test.stride) + "P" + std::to_string(test.pad) + "_Dil" + std::to_string(test.dilation);
    if (test.workers != 3) {
        name += "_T" + std::to_string(test.workers);
    }
    if (test.successive_inputs) {
        name += "_Seq";
    }
    return name;
}

std::vector<ConvCase> FastConvCases() {
    std::vector<ConvCase> cases;
    // 1. Standard Conv (G=1) across 1D/2D/3D, all 5 precisions, and all window geometries.
    const ConvProfile     std1d{
        2, 17, 33, 1, { 1, 1, 13 }
    };
    const ConvProfile std2d{
        2, 17, 33, 1, { 1, 7, 9 }
    };
    const ConvProfile std3d{
        1, 11, 19, 1, { 3, 5, 7 }
    };
    for (auto p : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        cases.push_back({ 1, p, 1, 1, 0, std1d });
        cases.push_back({ 1, p, 3, 1, 1, std1d });
        cases.push_back({ 1, p, 5, 2, 2, std1d });
        cases.push_back({ 2, p, 1, 1, 0, std2d });
        cases.push_back({ 2, p, 3, 1, 1, std2d });
        cases.push_back({ 2, p, 3, 2, 1, std2d });
        cases.push_back({ 2, p, 5, 1, 2, std2d });
        cases.push_back({ 3, p, 1, 1, 0, std3d });
        cases.push_back({ 3, p, 3, 2, 1, std3d });
    }
    for (auto out_dt : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        cases.push_back({ 1, Precision::DynamicInt8, 3, 1, 1, std1d, 1, out_dt });
        cases.push_back({ 2, Precision::DynamicInt8, 3, 2, 1, std2d, 1, out_dt });
        cases.push_back({ 3, Precision::DynamicInt8, 3, 1, 1, std3d, 1, out_dt });
    }
    cases.push_back({ 2, Precision::F32, 3, 1, 2, std2d, 2 });
    cases.push_back({ 2, Precision::StaticInt8, 5, 2, 2, std2d });

    // 2. Grouped Conv (G > 1, G < IC) across 1D/2D/3D and precisions.
    const ConvProfile grp1d{
        2, 34, 38, 2, { 1, 1, 13 }
    };
    const ConvProfile grp2d{
        2, 32, 48, 16, { 1, 7, 9 }
    };
    const ConvProfile grp3d{
        1, 16, 32, 8, { 3, 5, 7 }
    };
    for (auto p : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        cases.push_back({ 1, p, 3, 2, 1, grp1d });
        cases.push_back({ 2, p, 3, 1, 1, grp2d });
        cases.push_back({ 3, p, 3, 1, 1, grp3d });
    }
    cases.push_back({ 2, Precision::DynamicInt8, 3, 1, 1, grp2d, 1, core::dtype::kFloat32 });
    cases.push_back({ 2, Precision::DynamicInt8, 1, 1, 0, grp2d, 1, core::dtype::kFloat16 });

    // 3. Depthwise Conv (G == IC, including multiplier > 1) across 1D/2D/3D and precisions.
    const ConvProfile dw1d{
        2, 35, 35, 35, { 1, 1, 13 }
    };
    const ConvProfile dw2d{
        2, 35, 35, 35, { 1, 7, 9 }
    };
    const ConvProfile gdw2d{
        1, 19, 38, 19, { 1, 7, 9 }
    };
    const ConvProfile dw3d{
        1, 17, 17, 17, { 3, 5, 7 }
    };
    for (auto p : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        cases.push_back({ 1, p, 3, 1, 1, dw1d });
        cases.push_back({ 2, p, 3, 2, 1, dw2d });
        cases.push_back({ 2, p, 7, 1, 3, dw2d });
        cases.push_back({ 3, p, 3, 1, 1, dw3d });
    }
    cases.push_back({ 2, Precision::DynamicInt8, 3, 1, 1, dw2d, 1, core::dtype::kFloat32 });
    cases.push_back({ 2, Precision::F32, 3, 2, 1, gdw2d });

    // 4. Direct Conv, width tails, idle workers, and successive-input cache safety (compact sizes).
    cases.push_back({
        2, Precision::StaticInt8, 5, 1, 2, { 2, 8, 130, 2, { 1, 9, 13 } },
             1, core::dtype::kFloat32, 3, true
    });
    cases.push_back({
        1, Precision::DynamicInt8, 7, 1, 9, { 2, 38, 66, 2, { 1, 1, 15 } },
             3, core::dtype::kFloat32
    });
    cases.push_back({
        1, Precision::StaticInt8, 5, 1, 2, { 2, 38, 66, 2, { 1, 1, 17 } }
    });
    cases.push_back({
        2, Precision::StaticInt8, 7, 2, 3, { 2, 66, 66, 2, { 1, 9, 13 } },
             1, core::dtype::kFloat32, 3, true
    });
    cases.push_back({
        2, Precision::StaticInt8, 3, 2, 1, { 1, 64, 64, 1, { 1, 7, 7 } },
             1, core::dtype::kFloat32, 4, true
    });
    cases.push_back({
        2, Precision::F16, 3, 1, 1, { 1, 64, 64, 1, { 1, 5, 5 } },
             1, core::dtype::kFloat32, 1, false, true
    });
    cases.push_back({
        1, Precision::F32, 3, 2, 1, { 2, 6, 96, 3, { 1, 1, 1 } },
             1, core::dtype::kFloat32, 8
    });
    return cases;
}

std::vector<ConvCase> FullConvCases() {
    std::vector<ConvCase>            cases;
    // Larger multi-batch/channel profiles across 1D/2D/3D (bounded 3D K5 to stay fast).
    const std::array<ConvProfile, 6> extended_profiles{
        {
         { 4, 16, 16, 16, { 5, 9, 13 } },
         { 1, 16, 128, 16, { 5, 9, 13 } },
         { 2, 64, 64, 64, { 5, 9, 13 } },
         { 1, 64, 128, 16, { 5, 7, 9 } },
         { 2, 128, 64, 16, { 3, 7, 9 } },
         { 2, 64, 64, 1, { 3, 7, 9 } },
         }
    };
    const std::array<std::array<int, 3>, 4> windows{
        { { 1, 1, 0 }, { 3, 1, 1 }, { 3, 2, 1 }, { 5, 2, 2 } }
    };
    for (int rank : { 1, 2 }) {
        for (const auto & profile : extended_profiles) {
            for (auto p : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
                const auto & w = windows[(rank + static_cast<int>(p) + profile.output_channels) % windows.size()];
                cases.push_back({ rank, p, w[0], w[1], w[2], profile });
            }
        }
    }
    // Bounded 3D K5S1/K5S2 and larger 3D channels.
    const ConvProfile bounded_3d_k5{
        1, 16, 32, 16, { 5, 9, 9 }
    };
    const ConvProfile bounded_3d_std{
        1, 32, 32, 1, { 5, 7, 9 }
    };
    for (auto p : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        cases.push_back({ 3, p, 5, 2, 2, bounded_3d_k5 });
        cases.push_back({ 3, p, 3, 1, 1, bounded_3d_std });
    }
    for (auto out_dt : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        cases.push_back({ 1, Precision::DynamicInt8, 5, 2, 2, extended_profiles[3], 1, out_dt });
        cases.push_back({ 2, Precision::DynamicInt8, 5, 1, 2, extended_profiles[2], 1, out_dt });
        cases.push_back({ 3, Precision::DynamicInt8, 3, 2, 1, bounded_3d_k5, 1, out_dt });
    }

    // Direct 1D width-tail sweep (slimmed width=1, IC=2048 to 2 combos instead of 9).
    cases.push_back({
        1, Precision::DynamicInt8, 3, 1, 1, { 2, 2048, 66, 2, { 1, 1, 1 } },
             1, core::dtype::kFloat32
    });
    cases.push_back({
        1, Precision::DynamicInt8, 11, 1, 25, { 2, 2048, 66, 2, { 1, 1, 1 } },
             5, core::dtype::kFloat32
    });
    for (int width : { 15, 16, 17 }) {
        for (int kernel : { 3, 7, 11 }) {
            const int dil = kernel == 3 ? 1 : kernel == 7 ? 3 : 5;
            cases.push_back({
                1,
                Precision::DynamicInt8,
                kernel,
                1,
                (kernel - 1) * dil / 2,
                { 2, 38, 66, 2, { 1, 1, width } },
                dil,
                core::dtype::kFloat32
            });
            cases.push_back({
                1, Precision::StaticInt8, kernel, 1, (kernel - 1) / 2, { 2, 38, 66, 2, { 1, 1, width } }
            });
        }
    }

    // Channel-heavy Direct 2D guard boundaries & large grouped K/N tails.
    cases.push_back({
        2, Precision::StaticInt8, 3, 2, 1, { 1, 512, 512, 1, { 1, 8, 8 } },
             1, core::dtype::kFloat32, 4, true
    });
    cases.push_back({
        2, Precision::F16, 3, 1, 1, { 1, 512, 512, 1, { 1, 3, 3 } },
             1, core::dtype::kFloat32, 1, false, true
    });
    cases.push_back({
        2, Precision::F16, 3, 2, 1, { 1, 512, 512, 1, { 1, 6, 6 } },
             1, core::dtype::kFloat32, 4
    });
    for (int stride : { 1, 2 }) {
        cases.push_back({
            2, Precision::F16, 3, stride, 1, { 2, 514, 130, 2, { 1, 7, 7 } },
                 1, core::dtype::kFloat32, 4
        });
    }
    cases.push_back({
        2, Precision::StaticInt8, 3, 2, 1, { 2, 2050, 34, 2, { 1, 3, 13 } },
             1, core::dtype::kFloat32, 4, true
    });
    cases.push_back({
        1, Precision::F32, 3, 2, 1, { 2, 6, 1536, 3, { 1, 1, 1 } },
             1, core::dtype::kFloat32, 8
    });

    // FastVLM-like 7x7 depthwise multi-block shapes.
    for (auto p : { Precision::F32, Precision::F16, Precision::StaticInt8 }) {
        cases.push_back({
            2, p, 7, 1, 3, { 1, 96, 96, 96, { 1, 16, 16 } },
                 1, core::dtype::kFloat32, 4
        });
        cases.push_back({
            2, p, 7, 1, 3, { 1, 192, 192, 192, { 1, 8, 8 } },
                 1, core::dtype::kFloat32, 4
        });
        cases.push_back({
            2, p, 7, 1, 3, { 1, 128, 128, 128, { 1, 32, 32 } },
                 1, core::dtype::kFloat32, 4
        });
    }
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Fast, OperatorConv, ::testing::ValuesIn(FastConvCases()), ConvCaseName);
INSTANTIATE_TEST_SUITE_P(Full, OperatorConv, ::testing::ValuesIn(FullConvCases()), ConvCaseName);

// ============================================================================
// Single-OC, 1D Depthwise, and Grouped Depthwise (GDW) Regressions
// ============================================================================

TEST(OperatorConvSingleOutput, PointwiseRanksReusePreparedWeightsAcrossShapesAndClipAfterBias) {
    for (int rank : { 1, 2, 3 }) {
        SCOPED_TRACE(rank);
        const int64_t channels = rank == 1 ? 3 : rank == 2 ? 5 : 17;
        Dims          declared(rank + 2, core::kSpineDynamicDim), weight_shape(rank + 2, 1);
        declared.back() = channels;
        weight_shape[1] = channels;
        GraphBuilder builder("single_output_pointwise_shapes");
        TensorMap    initializers;
        builder.AddInput("x", declared, core::dtype::kFloat32);
        std::vector<double> weight(channels);
        for (int64_t c = 0; c < channels; ++c) {
            weight[c] = (c % 5 - 2) * .125;
        }
        AddInitializer(builder, initializers, "w", core::dtype::kFloat32, weight_shape, weight);
        AddInitializer(builder, initializers, "b", core::dtype::kFloat32, { 1 }, { .375 });
        AddInitializer(builder, initializers, "minimum", core::dtype::kFloat32, {}, { -.5 });
        AddInitializer(builder, initializers, "maximum", core::dtype::kFloat32, {}, { .75 });
        declared.back() = 1;
        builder.AddTensor("conv", declared, core::dtype::kFloat32);
        builder.AddOutput("y", declared, core::dtype::kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "conv" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        builder.AddNode("clip", "Clip", { "conv", "minimum", "maximum" }, { "y" });
        std::vector<TensorMap>           batches;
        std::vector<std::vector<double>> references;
        for (int64_t extent : { 2, 5, 3 }) {
            Dims shape(rank + 2, extent);
            shape[0]     = extent == 5 ? 1 : 2;
            shape.back() = channels;
            std::vector<double> input(ElementCount(shape));
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = (int64_t(i % 19) - 9) * .125;
            }
            std::vector<double> expected(input.size() / channels);
            for (size_t m = 0; m < expected.size(); ++m) {
                float value = 0;
                for (int64_t c = 0; c < channels; ++c) {
                    value += float(input[m * channels + c]) * float(weight[c]);
                }
                expected[m] = std::clamp(value + .375f, -.5f, .75f);
            }
            batches.push_back({
                { "x", MakeTensor(core::dtype::kFloat32, shape, input) }
            });
            references.push_back(std::move(expected));
        }
        const auto frames = RunGraphSequence(builder.Build(), batches, initializers, 3);
        ASSERT_EQ(frames.size(), batches.size());
        for (size_t i = 0; i < frames.size(); ++i) {
            auto shape   = batches[i].at("x").shape;
            shape.back() = 1;
            ExpectTensorNear(frames[i].at("y"), core::dtype::kFloat32, shape, references[i], 1e-6);
        }
    }
}

TEST(OperatorConvSingleOutput, BiasIsAddedAfterTheCompleteFp32ChannelReduction) {
    GraphBuilder builder("single_output_bias_order");
    TensorMap    initializers;
    builder.AddInput("x", { 1, 3, 3 }, core::dtype::kFloat32);
    AddInitializer(builder, initializers, "w", core::dtype::kFloat32, { 1, 3, 1 }, { 1, 1, 1 });
    AddInitializer(builder, initializers, "b", core::dtype::kFloat32, { 1 }, { 1 });
    builder.AddOutput("y", { 1, 3, 1 }, core::dtype::kFloat32);
    auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    const auto input =
        MakeTensor(core::dtype::kFloat32, { 1, 3, 3 }, { 16777216, -16777216, 1, -16777216, 16777216, -1, 2, -3, 4 });
    const auto frames = RunGraph(builder.Build(),
                                 {
                                     { "x", input }
    },
                                 initializers, 3);
    ExpectTensorNear(frames.at("y"), core::dtype::kFloat32, { 1, 3, 1 }, { 2, 0, 4 }, 0);
}

TEST(OperatorConvDepthwise1d, SenseVoiceFsmnShapeRunsViaConv2dDwAcrossDynamicLengths) {
    using namespace core::dtype;
    constexpr int64_t channels = 512, kernel = 11, pad = 5;
    for (const auto dtype : { kFloat32, kFloat16 }) {
        for (const bool with_clip : { false, true }) {
            SCOPED_TRACE(::testing::Message() << core::DTypeName(dtype) << " clip=" << with_clip);
            GraphBuilder builder("conv1d_dw_fsmn");
            TensorMap    initializers;
            const Dims   declared{ core::kSpineDynamicDim, core::kSpineDynamicDim, channels };
            const Dims   w_shape{ channels, 1, kernel };
            builder.AddInput("x", declared, dtype);
            std::vector<double> w_vals(channels * kernel), b_vals(channels);
            for (size_t i = 0; i < w_vals.size(); ++i) {
                w_vals[i] = (static_cast<int64_t>(i * 13 + i / 7) % 17 - 8) / 32.0;
            }
            for (int64_t c = 0; c < channels; ++c) {
                b_vals[c] = (c * 5 % 9 - 4) / 64.0;
            }
            AddInitializer(builder, initializers, "w", dtype, w_shape, w_vals);
            AddInitializer(builder, initializers, "b", dtype, { channels }, b_vals);
            const std::string conv_out = with_clip ? "conv_y" : "y";
            if (with_clip) {
                builder.AddTensor(conv_out, declared, dtype);
                AddInitializer(builder, initializers, "lo", dtype, {}, { -0.5 });
                AddInitializer(builder, initializers, "hi", dtype, {}, { 0.75 });
            }
            builder.AddOutput("y", declared, dtype);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { conv_out });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", static_cast<int>(channels));
            conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(kernel) });
            conv.AddAttribute("strides", std::vector<int>{ 1 });
            conv.AddAttribute("dilations", std::vector<int>{ 1 });
            conv.AddAttribute("pads", std::vector<int>{ static_cast<int>(pad), static_cast<int>(pad) });
            if (with_clip) {
                builder.AddNode("clip", "Clip", { conv_out, "lo", "hi" }, { "y" });
            }

            const auto                       w_stored = Values(initializers.at("w"));
            const auto                       b_stored = Values(initializers.at("b"));
            std::vector<TensorMap>           batches;
            std::vector<std::vector<double>> references;
            for (const int64_t length : { 25, 43 }) {
                const Dims          shape{ 1, length, channels };
                std::vector<double> x_vals(length * channels);
                for (size_t i = 0; i < x_vals.size(); ++i) {
                    x_vals[i] = (static_cast<int64_t>(i * 37 + i / 11) % 29 - 14) / 16.0;
                }
                const auto          x_tensor = MakeTensor(dtype, shape, x_vals);
                const auto          x_stored = Values(x_tensor);
                std::vector<double> ref(length * channels);
                for (int64_t t = 0; t < length; ++t) {
                    for (int64_t c = 0; c < channels; ++c) {
                        double acc = b_stored[c];
                        for (int64_t k = 0; k < kernel; ++k) {
                            const int64_t in_t = t + k - pad;
                            if (in_t >= 0 && in_t < length) {
                                acc += x_stored[in_t * channels + c] * w_stored[c * kernel + k];
                            }
                        }
                        if (with_clip) {
                            acc = std::clamp(acc, -0.5, 0.75);
                        }
                        ref[t * channels + c] = acc;
                    }
                }
                batches.push_back({
                    { "x", x_tensor }
                });
                references.push_back(Values(MakeTensor(dtype, shape, ref)));
            }
            const auto outputs = RunGraphSequence(builder.Build(), batches, initializers, 4, "conv_dw");
            ASSERT_EQ(outputs.size(), batches.size());
            const double atol = dtype == kFloat16 ? 2e-3 : 1e-5;
            const double rtol = dtype == kFloat16 ? 2e-3 : 1e-4;
            for (size_t i = 0; i < batches.size(); ++i) {
                ExpectTensorNear(outputs[i].at("y"), dtype, batches[i].at("x").shape, references[i], atol, rtol);
            }
        }
    }
}

TEST(OperatorConvDepthwise1d, StaticInt8AsymmetricPadStrideDilationAndSameUpperRunViaConv2dDw) {
    using namespace core::dtype;
    {
        constexpr int64_t batch = 2, width = 33, channels = 65, kernel = 11, stride = 2, dilation = 2;
        constexpr int64_t pad_l = 3, pad_r = 5;
        constexpr int64_t effective = (kernel - 1) * dilation + 1;
        constexpr int64_t out_w     = (width + pad_l + pad_r - effective) / stride + 1;
        const Dims x_shape{ batch, width, channels }, w_shape{ channels, 1, kernel }, y_shape{ batch, out_w, channels };
        std::vector<double> x_vals(batch * width * channels), w_vals(channels * kernel), b_vals(channels),
            w_scales(channels), b_scales(channels);
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = kInputZeroPoint + (static_cast<int64_t>(i * 7 + i / 11) % 9 - 4);
        }
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = static_cast<int64_t>(i * 5 + i / 7) % 7 - 3;
        }
        for (int64_t c = 0; c < channels; ++c) {
            b_vals[c]   = (c * 7) % 19 - 9;
            w_scales[c] = c % 2 ? 1.0 / 8 : 1.0 / 16;
            b_scales[c] = w_scales[c] * kInputScale;
        }
        GraphBuilder builder("conv1d_dw_int8_asym");
        TensorMap    initializers;
        const auto   x_tensor = MakeTensor(kInt8, x_shape, x_vals);
        builder.AddInput("x", x_shape, kInt8);
        builder.AddOutput("y", y_shape, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, w_shape, w_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, { 1 }, { kInputScale });
        AddInitializer(builder, initializers, "xz", kInt8, { 1 }, { kInputZeroPoint });
        AddInitializer(builder, initializers, "ws", kFloat32, { channels }, w_scales);
        AddInitializer(builder, initializers, "wz", kInt8, { channels }, std::vector<double>(channels, 0));
        AddInitializer(builder, initializers, "b", kInt32, { channels }, b_vals);
        AddInitializer(builder, initializers, "bs", kFloat32, { channels }, b_scales);
        AddInitializer(builder, initializers, "bz", kInt32, { channels }, std::vector<double>(channels, 0));
        AddInitializer(builder, initializers, "ys", kFloat32, { 1 }, { kOutputScale });
        AddInitializer(builder, initializers, "yz", kInt8, { 1 }, { kOutputZeroPoint });
        builder.AddTensor("xr", x_shape, kFloat32);
        builder.AddTensor("wr", w_shape, kFloat32);
        builder.AddTensor("br", { channels }, kFloat32);
        builder.AddTensor("yr", y_shape, kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", 0);
        builder.AddNode("bdq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" }).AddAttribute("axis", 0);
        auto & conv     = builder.AddNode("conv", "Conv", { "xr", "wr", "br" }, { "yr" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(channels));
        conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(kernel) });
        conv.AddAttribute("strides", std::vector<int>{ static_cast<int>(stride) });
        conv.AddAttribute("dilations", std::vector<int>{ static_cast<int>(dilation) });
        conv.AddAttribute("pads", std::vector<int>{ static_cast<int>(pad_l), static_cast<int>(pad_r) });
        builder.AddNode("yq", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });

        std::vector<double> ref(batch * out_w * channels);
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t ow = 0; ow < out_w; ++ow) {
                for (int64_t c = 0; c < channels; ++c) {
                    double acc = b_vals[c];
                    for (int64_t k = 0; k < kernel; ++k) {
                        const int64_t iw = ow * stride + k * dilation - pad_l;
                        if (iw >= 0 && iw < width) {
                            acc += (x_vals[(b * width + iw) * channels + c] - kInputZeroPoint) * w_vals[c * kernel + k];
                        }
                    }
                    acc *= kInputScale * w_scales[c];
                    acc = std::clamp(std::nearbyint(acc / kOutputScale) + kOutputZeroPoint, -128.0, 127.0);
                    ref[(b * out_w + ow) * channels + c] = acc;
                }
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", x_tensor }
        },
                                  initializers, 3, "conv_dw_int8");
        ExpectTensorNear(out.at("y"), kInt8, y_shape, ref, 1.0, 0.0);
    }

    // Dynamic SAME_UPPER 1D depthwise Conv.
    {
        constexpr int64_t channels = 35, kernel = 7, stride = 2;
        GraphBuilder      builder("conv1d_dw_same_upper");
        TensorMap         initializers;
        const Dims        declared{ 1, core::kSpineDynamicDim, channels };
        builder.AddInput("x", declared, kFloat32);
        builder.AddOutput("y", declared, kFloat32);
        std::vector<double> w_vals(channels * kernel);
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = (static_cast<int64_t>(i * 11 + 3) % 13 - 6) / 16.0;
        }
        AddInitializer(builder, initializers, "w", kFloat32, { channels, 1, kernel }, w_vals);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(channels));
        conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(kernel) });
        conv.AddAttribute("strides", std::vector<int>{ static_cast<int>(stride) });
        conv.AddAttribute("auto_pad", std::string("SAME_UPPER"));

        std::vector<TensorMap>           batches;
        std::vector<std::vector<double>> refs;
        std::vector<Dims>                out_shapes;
        for (const int64_t width : { 17, 32 }) {
            const int64_t       out_w = (width + stride - 1) / stride;
            const int64_t       total = std::max<int64_t>(0, (out_w - 1) * stride + kernel - width);
            const int64_t       pad_l = total / 2;
            std::vector<double> x_vals(width * channels), ref(out_w * channels);
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = (static_cast<int64_t>(i * 19 + 5) % 23 - 11) / 8.0;
            }
            for (int64_t ow = 0; ow < out_w; ++ow) {
                for (int64_t c = 0; c < channels; ++c) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < kernel; ++k) {
                        const int64_t iw = ow * stride + k - pad_l;
                        if (iw >= 0 && iw < width) {
                            acc += x_vals[iw * channels + c] * w_vals[c * kernel + k];
                        }
                    }
                    ref[ow * channels + c] = acc;
                }
            }
            batches.push_back({
                { "x", MakeTensor(kFloat32, { 1, width, channels }, x_vals) }
            });
            refs.push_back(std::move(ref));
            out_shapes.push_back({ 1, out_w, channels });
        }
        const auto outputs = RunGraphSequence(builder.Build(), batches, initializers, 3, "conv_dw");
        ASSERT_EQ(outputs.size(), batches.size());
        for (size_t i = 0; i < batches.size(); ++i) {
            ExpectTensorNear(outputs[i].at("y"), kFloat32, out_shapes[i], refs[i], 1e-5, 1e-4);
        }
    }
}

TEST(OperatorConvGroupedDepthwise2d, ExecutesFloat32Float16AndInt8AcrossMultipliersAndTails) {
    using namespace core::dtype;

    struct Case {
        int64_t batch, ih, iw, cin, mult, kh, kw, sh, sw, dh, dw, pt, pl, pb, pr;
        bool    with_clip;
    };

    const std::vector<Case> cases = {
        { 1, 11, 13, 35, 2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true  },
        { 2, 9,  10, 17, 4, 3, 5, 2, 1, 1, 2, 1, 2, 2, 3, true  },
        { 1, 8,  9,  65, 2, 7, 7, 2, 2, 1, 1, 3, 3, 3, 3, false },
    };
    for (const auto dtype : { kFloat32, kFloat16 }) {
        for (const auto & tc : cases) {
            const int64_t cout = tc.cin * tc.mult;
            const int64_t oh   = (tc.ih + tc.pt + tc.pb - ((tc.kh - 1) * tc.dh + 1)) / tc.sh + 1;
            const int64_t ow   = (tc.iw + tc.pl + tc.pr - ((tc.kw - 1) * tc.dw + 1)) / tc.sw + 1;
            const Dims    x_shape{ tc.batch, tc.ih, tc.iw, tc.cin }, w_shape{ cout, 1, tc.kh, tc.kw },
                y_shape{ tc.batch, oh, ow, cout };
            std::vector<double> x_vals(tc.batch * tc.ih * tc.iw * tc.cin), w_vals(cout * tc.kh * tc.kw), b_vals(cout);
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = (static_cast<int64_t>(i * 19 + 5) % 23 - 11) / 16.0;
            }
            for (size_t i = 0; i < w_vals.size(); ++i) {
                w_vals[i] = (static_cast<int64_t>(i * 13 + 7) % 17 - 8) / 32.0;
            }
            for (int64_t c = 0; c < cout; ++c) {
                b_vals[c] = (c * 7 % 11 - 5) / 64.0;
            }
            GraphBuilder builder("conv2d_gdw_float");
            TensorMap    initializers;
            const auto   x_tensor = MakeTensor(dtype, x_shape, x_vals);
            builder.AddInput("x", x_shape, dtype);
            AddInitializer(builder, initializers, "w", dtype, w_shape, w_vals);
            AddInitializer(builder, initializers, "b", dtype, { cout }, b_vals);
            const std::string conv_out = tc.with_clip ? "conv_y" : "y";
            if (tc.with_clip) {
                builder.AddTensor(conv_out, y_shape, dtype);
                AddInitializer(builder, initializers, "lo", dtype, {}, { -0.25 });
                AddInitializer(builder, initializers, "hi", dtype, {}, { 0.75 });
            }
            builder.AddOutput("y", y_shape, dtype);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { conv_out });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", static_cast<int>(tc.cin));
            conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(tc.kh), static_cast<int>(tc.kw) });
            conv.AddAttribute("strides", std::vector<int>{ static_cast<int>(tc.sh), static_cast<int>(tc.sw) });
            conv.AddAttribute("dilations", std::vector<int>{ static_cast<int>(tc.dh), static_cast<int>(tc.dw) });
            conv.AddAttribute("pads", std::vector<int>{ static_cast<int>(tc.pt), static_cast<int>(tc.pl),
                                                        static_cast<int>(tc.pb), static_cast<int>(tc.pr) });
            if (tc.with_clip) {
                builder.AddNode("clip", "Clip", { conv_out, "lo", "hi" }, { "y" });
            }
            const auto x_ref = Values(x_tensor), w_ref = Values(initializers.at("w")),
                       b_ref = Values(initializers.at("b"));
            std::vector<double> ref(tc.batch * oh * ow * cout);
            for (int64_t n = 0; n < tc.batch; ++n) {
                for (int64_t ohi = 0; ohi < oh; ++ohi) {
                    for (int64_t owi = 0; owi < ow; ++owi) {
                        for (int64_t ic = 0; ic < tc.cin; ++ic) {
                            for (int64_t m = 0; m < tc.mult; ++m) {
                                const int64_t oc  = ic * tc.mult + m;
                                double        acc = b_ref[oc];
                                for (int64_t khi = 0; khi < tc.kh; ++khi) {
                                    const int64_t iy = ohi * tc.sh + khi * tc.dh - tc.pt;
                                    if (iy < 0 || iy >= tc.ih) {
                                        continue;
                                    }
                                    for (int64_t kwi = 0; kwi < tc.kw; ++kwi) {
                                        const int64_t ix = owi * tc.sw + kwi * tc.dw - tc.pl;
                                        if (ix >= 0 && ix < tc.iw) {
                                            acc += x_ref[((n * tc.ih + iy) * tc.iw + ix) * tc.cin + ic] *
                                                   w_ref[(oc * tc.kh + khi) * tc.kw + kwi];
                                        }
                                    }
                                }
                                if (tc.with_clip) {
                                    acc = std::clamp(acc, -0.25, 0.75);
                                }
                                ref[((n * oh + ohi) * ow + owi) * cout + oc] = acc;
                            }
                        }
                    }
                }
            }
            const auto   out  = RunGraph(builder.Build(),
                                         {
                                          { "x", x_tensor }
            },
                                         initializers, 4, "conv_gdw");
            const double atol = dtype == kFloat16 ? 3e-3 : 1e-5;
            const double rtol = dtype == kFloat16 ? 3e-3 : 1e-4;
            ExpectTensorNear(out.at("y"), dtype, y_shape, Values(MakeTensor(dtype, y_shape, ref)), atol, rtol);
        }
    }

    // Static INT8 2D GDW with tail C_in, M in {2, 4}.
    for (const int64_t mult : { int64_t(2), int64_t(4) }) {
        constexpr int64_t   batch = 2, ih = 11, iw = 13, cin = 35, kh = 5, kw = 3, sh = 2, sw = 1, dh = 1, dw = 2;
        constexpr int64_t   pt = 2, pl = 1, pb = 1, pr = 3;
        const int64_t       cout = cin * mult;
        const int64_t       oh   = (ih + pt + pb - ((kh - 1) * dh + 1)) / sh + 1;
        const int64_t       ow   = (iw + pl + pr - ((kw - 1) * dw + 1)) / sw + 1;
        const Dims          x_shape{ batch, ih, iw, cin }, w_shape{ cout, 1, kh, kw }, y_shape{ batch, oh, ow, cout };
        std::vector<double> x_vals(batch * ih * iw * cin), w_vals(cout * kh * kw), b_vals(cout), w_scales(cout),
            b_scales(cout);
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = kInputZeroPoint + (static_cast<int64_t>(i * 7 + i / 11) % 9 - 4);
        }
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = static_cast<int64_t>(i * 5 + i / 7) % 7 - 3;
        }
        for (int64_t c = 0; c < cout; ++c) {
            b_vals[c]   = (c * 7) % 19 - 9;
            w_scales[c] = c % 2 ? 1.0 / 8 : 1.0 / 16;
            b_scales[c] = w_scales[c] * kInputScale;
        }
        GraphBuilder builder("conv2d_gdw_int8");
        TensorMap    initializers;
        const auto   x_tensor = MakeTensor(kInt8, x_shape, x_vals);
        builder.AddInput("x", x_shape, kInt8);
        builder.AddOutput("y", y_shape, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, w_shape, w_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, { 1 }, { kInputScale });
        AddInitializer(builder, initializers, "xz", kInt8, { 1 }, { kInputZeroPoint });
        AddInitializer(builder, initializers, "ws", kFloat32, { cout }, w_scales);
        AddInitializer(builder, initializers, "wz", kInt8, { cout }, std::vector<double>(cout, 0));
        AddInitializer(builder, initializers, "b", kInt32, { cout }, b_vals);
        AddInitializer(builder, initializers, "bs", kFloat32, { cout }, b_scales);
        AddInitializer(builder, initializers, "bz", kInt32, { cout }, std::vector<double>(cout, 0));
        AddInitializer(builder, initializers, "ys", kFloat32, { 1 }, { kOutputScale });
        AddInitializer(builder, initializers, "yz", kInt8, { 1 }, { kOutputZeroPoint });
        builder.AddTensor("xr", x_shape, kFloat32);
        builder.AddTensor("wr", w_shape, kFloat32);
        builder.AddTensor("br", { cout }, kFloat32);
        builder.AddTensor("yr", y_shape, kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", 0);
        builder.AddNode("bdq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" }).AddAttribute("axis", 0);
        auto & conv     = builder.AddNode("conv", "Conv", { "xr", "wr", "br" }, { "yr" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(cin));
        conv.AddAttribute("kernel_shape", std::vector<int>{ kh, kw });
        conv.AddAttribute("strides", std::vector<int>{ sh, sw });
        conv.AddAttribute("dilations", std::vector<int>{ dh, dw });
        conv.AddAttribute("pads", std::vector<int>{ pt, pl, pb, pr });
        builder.AddNode("yq", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });

        std::vector<double> ref(batch * oh * ow * cout);
        for (int64_t n = 0; n < batch; ++n) {
            for (int64_t ohi = 0; ohi < oh; ++ohi) {
                for (int64_t owi = 0; owi < ow; ++owi) {
                    for (int64_t ic = 0; ic < cin; ++ic) {
                        for (int64_t m = 0; m < mult; ++m) {
                            const int64_t oc  = ic * mult + m;
                            double        acc = b_vals[oc];
                            for (int64_t khi = 0; khi < kh; ++khi) {
                                const int64_t iy = ohi * sh + khi * dh - pt;
                                if (iy < 0 || iy >= ih) {
                                    continue;
                                }
                                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                                    const int64_t ix = owi * sw + kwi * dw - pl;
                                    if (ix >= 0 && ix < iw) {
                                        acc += (x_vals[((n * ih + iy) * iw + ix) * cin + ic] - kInputZeroPoint) *
                                               w_vals[(oc * kh + khi) * kw + kwi];
                                    }
                                }
                            }
                            acc *= kInputScale * w_scales[oc];
                            acc = std::clamp(std::nearbyint(acc / kOutputScale) + kOutputZeroPoint, -128.0, 127.0);
                            ref[((n * oh + ohi) * ow + owi) * cout + oc] = acc;
                        }
                    }
                }
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", x_tensor }
        },
                                  initializers, 3, "conv_gdw_int8");
        ExpectTensorNear(out.at("y"), kInt8, y_shape, ref, 1.0, 0.0);
    }
}

TEST(OperatorConvGroupedDepthwise1d, Executes1dAndDynamicSameUpperAcrossDtypes) {
    using namespace core::dtype;
    for (const auto dtype : { kFloat32, kFloat16 }) {
        constexpr int64_t cin = 35, mult = 2, kernel = 7, stride = 2, cout = cin * mult;
        GraphBuilder      builder("conv1d_gdw_same_upper");
        TensorMap         initializers;
        const Dims        x_decl{ 1, core::kSpineDynamicDim, cin };
        const Dims        y_decl{ 1, core::kSpineDynamicDim, cout };
        builder.AddInput("x", x_decl, dtype);
        builder.AddOutput("y", y_decl, dtype);
        std::vector<double> w_vals(cout * kernel), b_vals(cout);
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = (static_cast<int64_t>(i * 11 + 3) % 13 - 6) / 16.0;
        }
        for (int64_t c = 0; c < cout; ++c) {
            b_vals[c] = (c * 3 % 7 - 3) / 32.0;
        }
        AddInitializer(builder, initializers, "w", dtype, { cout, 1, kernel }, w_vals);
        AddInitializer(builder, initializers, "b", dtype, { cout }, b_vals);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(cin));
        conv.AddAttribute("kernel_shape", std::vector<int>{ static_cast<int>(kernel) });
        conv.AddAttribute("strides", std::vector<int>{ static_cast<int>(stride) });
        conv.AddAttribute("auto_pad", std::string("SAME_UPPER"));

        const auto                       w_ref = Values(initializers.at("w")), b_ref = Values(initializers.at("b"));
        std::vector<TensorMap>           batches;
        std::vector<std::vector<double>> refs;
        std::vector<Dims>                out_shapes;
        for (const int64_t width : { int64_t(17), int64_t(32) }) {
            const int64_t       out_w = (width + stride - 1) / stride;
            const int64_t       total = std::max<int64_t>(0, (out_w - 1) * stride + kernel - width);
            const int64_t       pad_l = total / 2;
            std::vector<double> x_vals(width * cin), ref(out_w * cout);
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = (static_cast<int64_t>(i * 19 + 5) % 23 - 11) / 8.0;
            }
            const auto x_tensor = MakeTensor(dtype, { 1, width, cin }, x_vals);
            const auto x_ref    = Values(x_tensor);
            for (int64_t owi = 0; owi < out_w; ++owi) {
                for (int64_t ic = 0; ic < cin; ++ic) {
                    for (int64_t m = 0; m < mult; ++m) {
                        const int64_t oc  = ic * mult + m;
                        double        acc = b_ref[oc];
                        for (int64_t k = 0; k < kernel; ++k) {
                            const int64_t iw = owi * stride + k - pad_l;
                            if (iw >= 0 && iw < width) {
                                acc += x_ref[iw * cin + ic] * w_ref[oc * kernel + k];
                            }
                        }
                        ref[owi * cout + oc] = acc;
                    }
                }
            }
            batches.push_back({
                { "x", x_tensor }
            });
            refs.push_back(Values(MakeTensor(dtype, { 1, out_w, cout }, ref)));
            out_shapes.push_back({ 1, out_w, cout });
        }
        const auto   outputs = RunGraphSequence(builder.Build(), batches, initializers, 3, "conv_gdw");
        const double atol    = dtype == kFloat16 ? 3e-3 : 1e-5;
        const double rtol    = dtype == kFloat16 ? 3e-3 : 1e-4;
        ASSERT_EQ(outputs.size(), batches.size());
        for (size_t i = 0; i < batches.size(); ++i) {
            ExpectTensorNear(outputs[i].at("y"), dtype, out_shapes[i], refs[i], atol, rtol);
        }
    }

    // Static INT8 1D GDW with tail C_in = 19, M = 2, asymmetric pads.
    {
        constexpr int64_t   batch = 2, width = 23, cin = 19, mult = 2, kernel = 5, stride = 2, pad_l = 1, pad_r = 2;
        constexpr int64_t   cout = cin * mult, out_w = (width + pad_l + pad_r - kernel) / stride + 1;
        const Dims          x_shape{ batch, width, cin }, w_shape{ cout, 1, kernel }, y_shape{ batch, out_w, cout };
        std::vector<double> x_vals(batch * width * cin), w_vals(cout * kernel), b_vals(cout), w_scales(cout),
            b_scales(cout);
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = kInputZeroPoint + (static_cast<int64_t>(i * 7 + 3) % 9 - 4);
        }
        for (size_t i = 0; i < w_vals.size(); ++i) {
            w_vals[i] = static_cast<int64_t>(i * 5 + 1) % 7 - 3;
        }
        for (int64_t c = 0; c < cout; ++c) {
            b_vals[c]   = (c * 5) % 13 - 6;
            w_scales[c] = c % 2 ? 1.0 / 8 : 1.0 / 16;
            b_scales[c] = w_scales[c] * kInputScale;
        }
        GraphBuilder builder("conv1d_gdw_int8");
        TensorMap    initializers;
        const auto   x_tensor = MakeTensor(kInt8, x_shape, x_vals);
        builder.AddInput("x", x_shape, kInt8);
        builder.AddOutput("y", y_shape, kInt8);
        AddInitializer(builder, initializers, "w", kInt8, w_shape, w_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, { 1 }, { kInputScale });
        AddInitializer(builder, initializers, "xz", kInt8, { 1 }, { kInputZeroPoint });
        AddInitializer(builder, initializers, "ws", kFloat32, { cout }, w_scales);
        AddInitializer(builder, initializers, "wz", kInt8, { cout }, std::vector<double>(cout, 0));
        AddInitializer(builder, initializers, "b", kInt32, { cout }, b_vals);
        AddInitializer(builder, initializers, "bs", kFloat32, { cout }, b_scales);
        AddInitializer(builder, initializers, "bz", kInt32, { cout }, std::vector<double>(cout, 0));
        AddInitializer(builder, initializers, "ys", kFloat32, { 1 }, { kOutputScale });
        AddInitializer(builder, initializers, "yz", kInt8, { 1 }, { kOutputZeroPoint });
        builder.AddTensor("xr", x_shape, kFloat32);
        builder.AddTensor("wr", w_shape, kFloat32);
        builder.AddTensor("br", { cout }, kFloat32);
        builder.AddTensor("yr", y_shape, kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", 0);
        builder.AddNode("bdq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" }).AddAttribute("axis", 0);
        auto & conv     = builder.AddNode("conv", "Conv", { "xr", "wr", "br" }, { "yr" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(cin));
        conv.AddAttribute("kernel_shape", std::vector<int>{ kernel });
        conv.AddAttribute("strides", std::vector<int>{ stride });
        conv.AddAttribute("pads", std::vector<int>{ pad_l, pad_r });
        builder.AddNode("yq", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });

        std::vector<double> ref(batch * out_w * cout);
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t owi = 0; owi < out_w; ++owi) {
                for (int64_t ic = 0; ic < cin; ++ic) {
                    for (int64_t m = 0; m < mult; ++m) {
                        const int64_t oc  = ic * mult + m;
                        double        acc = b_vals[oc];
                        for (int64_t k = 0; k < kernel; ++k) {
                            const int64_t iw = owi * stride + k - pad_l;
                            if (iw >= 0 && iw < width) {
                                acc +=
                                    (x_vals[(b * width + iw) * cin + ic] - kInputZeroPoint) * w_vals[oc * kernel + k];
                            }
                        }
                        acc *= kInputScale * w_scales[oc];
                        acc = std::clamp(std::nearbyint(acc / kOutputScale) + kOutputZeroPoint, -128.0, 127.0);
                        ref[(b * out_w + owi) * cout + oc] = acc;
                    }
                }
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x", x_tensor }
        },
                                  initializers, 3, "conv_gdw_int8");
        ExpectTensorNear(out.at("y"), kInt8, y_shape, ref, 1.0, 0.0);
    }
}

// ============================================================================
// Fused Quantized ConvAdd Residual
// ============================================================================

TEST(OperatorConvAdd, UsesLegacyRealDomainResidualEpilogue) {
    struct Case {
        int64_t channels;
        double  conv_scale, residual, expected;
    };

    const Case cases[]{
        { 3,   .5,        0,    -6 },
        { 3,   1. / 1024, .125, -6 },
        { 257, 1. / 1024, .125, -6 }
    };
    for (const auto & test : cases) {
        for (int64_t workers : { 1, 4 }) {
            GraphBuilder b("operator_conv_add");
            TensorMap    constants;
            const Dims   xshape{ 1, 3, 5, test.channels }, yshape{ 1, 3, 5, 5 };
            b.AddInput("x", xshape, core::dtype::kInt8);
            b.AddInput("residual_real", yshape, core::dtype::kFloat32);
            std::vector<double> weight(5 * test.channels, 0);
            for (int64_t oc = 0; oc < 5; ++oc) {
                weight[oc * test.channels] = 1;
            }
            AddInitializer(b, constants, "w", core::dtype::kInt8, { 5, test.channels, 1, 1 }, weight);
            AddInitializer(b, constants, "bias", core::dtype::kFloat32, { 5 }, std::vector<double>(5, .0625));
            const auto encoding = [&](const std::string & name, double scale, double zero) {
                AddInitializer(b, constants, name + "s", core::dtype::kFloat32, {}, { scale });
                AddInitializer(b, constants, name + "z", core::dtype::kInt8, {}, { zero });
            };
            encoding("x", .125, 3);
            encoding("w", .5, 0);
            encoding("c", test.conv_scale, -3);
            encoding("r", .125, 7);
            encoding("y", .125, -8);
            b.AddTensor("xdq", xshape, core::dtype::kFloat32);
            b.AddTensor("wdq", { 5, test.channels, 1, 1 }, core::dtype::kFloat32);
            for (const auto * name : { "conv_real", "conv_decoded", "residual_decoded", "sum" }) {
                b.AddTensor(name, yshape, core::dtype::kFloat32);
            }
            b.AddTensor("conv_q", yshape, core::dtype::kInt8);
            b.AddTensor("residual_q", yshape, core::dtype::kInt8);
            b.AddOutput("y", yshape, core::dtype::kInt8);
            b.AddNode("decode_x", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
            b.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
            auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "conv_real" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            b.AddNode("encode_conv", "QuantizeLinear", { "conv_real", "cs", "cz" }, { "conv_q" });
            b.AddNode("decode_conv", "DequantizeLinear", { "conv_q", "cs", "cz" }, { "conv_decoded" });
            b.AddNode("encode_residual", "QuantizeLinear", { "residual_real", "rs", "rz" }, { "residual_q" });
            b.AddNode("decode_residual", "DequantizeLinear", { "residual_q", "rs", "rz" }, { "residual_decoded" });
            b.AddNode("add", "Add", { "conv_decoded", "residual_decoded" }, { "sum" });
            b.AddNode("encode_output", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });
            const TensorMap inputs{
                { "x",             MakeTensor(core::dtype::kInt8,    xshape, std::vector<double>(15 * test.channels, 5))             },
                { "residual_real", MakeTensor(core::dtype::kFloat32, yshape, std::vector<double>(75,                 test.residual)) }
            };
            const auto output = RunGraph(b.Build(), inputs, constants, workers);
            ExpectTensorNear(output.at("y"), core::dtype::kInt8, yshape, std::vector<double>(75, test.expected), 0);
        }
    }
}

TEST(OperatorConvAdd, PreservesExportedAndGraphInputResidual) {
    struct Case {
        int64_t h, w, ic, oc;
        bool    self_residual;
    };

    const Case cases[]{
        { 5, 7, 37,  37, true  },
        { 5, 7, 19,  35, false },
        { 4, 5, 257, 35, false }
    };
    for (const auto & test : cases) {
        for (int64_t workers : { 1, 4 }) {
            GraphBuilder  b("operator_conv_add_oop");
            TensorMap     constants;
            const Dims    xshape{ 1, test.h, test.w, test.ic }, yshape{ 1, test.h, test.w, test.oc };
            const int64_t m = test.h * test.w;
            b.AddInput("x", xshape, core::dtype::kInt8);
            if (!test.self_residual) {
                b.AddInput("r", yshape, core::dtype::kInt8);
            }
            std::vector<double> weight(test.oc * test.ic, 0);
            for (int64_t oc = 0; oc < test.oc; ++oc) {
                weight[oc * test.ic + (oc % test.ic)] = 1;
            }
            AddInitializer(b, constants, "w", core::dtype::kInt8, { test.oc, test.ic, 1, 1 }, weight);
            AddInitializer(b, constants, "bias", core::dtype::kFloat32, { test.oc },
                           std::vector<double>(test.oc, .0625));
            const auto encoding = [&](const std::string & name, double scale, double zero) {
                AddInitializer(b, constants, name + "s", core::dtype::kFloat32, {}, { scale });
                AddInitializer(b, constants, name + "z", core::dtype::kInt8, {}, { zero });
            };
            encoding("x", .125, 3);
            encoding("w", .5, 0);
            encoding("c", .5, -3);
            encoding("r", .125, 7);
            encoding("y", .125, -8);
            b.AddTensor("xdq", xshape, core::dtype::kFloat32);
            b.AddTensor("wdq", { test.oc, test.ic, 1, 1 }, core::dtype::kFloat32);
            for (const auto * name : { "conv_real", "conv_decoded", "sum" }) {
                b.AddTensor(name, yshape, core::dtype::kFloat32);
            }
            b.AddTensor("conv_q", yshape, core::dtype::kInt8);
            b.AddOutput("y", yshape, core::dtype::kInt8);
            b.AddOutput("residual_out", yshape, core::dtype::kInt8);
            b.AddNode("decode_x", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
            b.AddNode("decode_w", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
            auto & conv     = b.AddNode("conv", "Conv", { "xdq", "wdq", "bias" }, { "conv_real" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            b.AddNode("encode_conv", "QuantizeLinear", { "conv_real", "cs", "cz" }, { "conv_q" });
            b.AddNode("decode_conv", "DequantizeLinear", { "conv_q", "cs", "cz" }, { "conv_decoded" });
            if (test.self_residual) {
                b.AddNode("add", "Add", { "conv_decoded", "xdq" }, { "sum" });
                b.AddNode("keep_residual", "Identity", { "x" }, { "residual_out" });
            } else {
                b.AddTensor("residual_decoded", yshape, core::dtype::kFloat32);
                b.AddNode("decode_residual", "DequantizeLinear", { "r", "rs", "rz" }, { "residual_decoded" });
                b.AddNode("add", "Add", { "conv_decoded", "residual_decoded" }, { "sum" });
                b.AddNode("keep_residual", "Identity", { "r" }, { "residual_out" });
            }
            b.AddNode("encode_output", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });
            std::vector<double> x_vals(m * test.ic), r_vals(m * test.oc);
            for (size_t i = 0; i < x_vals.size(); ++i) {
                x_vals[i] = static_cast<double>(static_cast<int>(i % 7) - 1);
            }
            for (size_t i = 0; i < r_vals.size(); ++i) {
                r_vals[i] = test.self_residual ? x_vals[i] : static_cast<double>(static_cast<int>(i % 9) + 3);
            }
            TensorMap inputs{
                { "x", MakeTensor(core::dtype::kInt8, xshape, x_vals) }
            };
            if (!test.self_residual) {
                inputs.emplace("r", MakeTensor(core::dtype::kInt8, yshape, r_vals));
            }
            const auto output = RunGraph(b.Build(), inputs, constants, workers);
            ExpectTensorNear(output.at("residual_out"), core::dtype::kInt8, yshape, r_vals, 0);
            std::vector<double> expected(m * test.oc);
            const double        r_zp = test.self_residual ? 3.0 : 7.0;
            for (int64_t row = 0; row < m; ++row) {
                for (int64_t oc = 0; oc < test.oc; ++oc) {
                    const double x_v             = (x_vals[row * test.ic + (oc % test.ic)] - 3.0) * .125;
                    const double c_v             = x_v * .5 + .0625;
                    const double r_v             = (r_vals[row * test.oc + oc] - r_zp) * .125;
                    expected[row * test.oc + oc] = std::clamp(std::nearbyint((c_v + r_v) / .125) - 8.0, -128.0, 127.0);
                }
            }
            ExpectTensorNear(output.at("y"), core::dtype::kInt8, yshape, expected, 1);
        }
    }
}

// ============================================================================
// Captured Transpose + Stride-2 INT8 ConvExpand (Fast + Full)
// ============================================================================

struct ConvExpandCase {
    int64_t batch, height, width, input_channels, output_channels, kernel, pad;
    int64_t workers{ 3 };
};

class OperatorConvExpand : public ::testing::TestWithParam<ConvExpandCase> {};

TEST_P(OperatorConvExpand, CapturesTransposeAndConvAndPreservesQuantizedValues) {
    const auto [batch, height, width, ic, oc, kernel, pad, workers] = GetParam();
    constexpr int64_t   stride                                      = 2;
    const auto          oh                                          = (height + 2 * pad - kernel) / stride + 1;
    const auto          ow                                          = (width + 2 * pad - kernel) / stride + 1;
    const Dims          input_shape{ batch, ic, height, width }, channel_last_shape{ batch, height, width, ic };
    const Dims          weight_shape{ oc, ic, kernel, kernel }, output_shape{ batch, oh, ow, oc };
    std::vector<double> input(batch * ic * height * width), weight(oc * ic * kernel * kernel);
    std::vector<double> bias(oc), weight_scales(oc), bias_scales(oc);
    for (size_t i = 0; i < input.size(); ++i) {
        const auto index = static_cast<int64_t>(i);
        input[i]         = kInputZeroPoint + (index * 7 + index / 11) % 9 - 4;
    }
    for (size_t i = 0; i < weight.size(); ++i) {
        const auto index = static_cast<int64_t>(i);
        weight[i]        = (index * 5 + index / 7) % 7 - 3;
    }
    for (int64_t c = 0; c < oc; ++c) {
        bias[c]          = (c * 7) % 19 - 9;
        weight_scales[c] = c % 2 ? 1.0 / 8 : 1.0 / 16;
        bias_scales[c]   = kInputScale * weight_scales[c];
    }

    GraphBuilder builder("operator_conv_expand");
    TensorMap    initializers;
    builder.AddInput("x", input_shape, core::dtype::kInt8);
    builder.AddOutput("y", output_shape, core::dtype::kInt8);
    AddInitializer(builder, initializers, "w", core::dtype::kInt8, weight_shape, weight);
    AddInitializer(builder, initializers, "b", core::dtype::kInt32, { oc }, bias);
    AddInitializer(builder, initializers, "xs", core::dtype::kFloat32, {}, { kInputScale });
    AddInitializer(builder, initializers, "xz", core::dtype::kInt8, {}, { kInputZeroPoint });
    AddInitializer(builder, initializers, "ws", core::dtype::kFloat32, { oc }, weight_scales);
    AddInitializer(builder, initializers, "wz", core::dtype::kInt8, { oc }, std::vector<double>(oc, 0));
    AddInitializer(builder, initializers, "bs", core::dtype::kFloat32, { oc }, bias_scales);
    AddInitializer(builder, initializers, "bz", core::dtype::kInt32, { oc }, std::vector<double>(oc, 0));
    AddInitializer(builder, initializers, "ys", core::dtype::kFloat32, {}, { kOutputScale });
    AddInitializer(builder, initializers, "yz", core::dtype::kInt8, {}, { kOutputZeroPoint });
    builder.AddTensor("x_real", input_shape, core::dtype::kFloat32);
    builder.AddTensor("x_nhwc", channel_last_shape, core::dtype::kFloat32);
    builder.AddTensor("w_real", weight_shape, core::dtype::kFloat32);
    builder.AddTensor("b_real", { oc }, core::dtype::kFloat32);
    builder.AddTensor("y_real", output_shape, core::dtype::kFloat32);
    builder.AddNode("input_dq", "DequantizeLinear", { "x", "xs", "xz" }, { "x_real" });
    builder.AddNode("layout", "Transpose", { "x_real" }, { "x_nhwc" })
        .AddAttribute("perm", std::vector<int>{ 0, 2, 3, 1 });
    builder.AddNode("weight_dq", "DequantizeLinear", { "w", "ws", "wz" }, { "w_real" }).AddAttribute("axis", 0);
    builder.AddNode("bias_dq", "DequantizeLinear", { "b", "bs", "bz" }, { "b_real" }).AddAttribute("axis", 0);
    auto & conv     = builder.AddNode("conv", "Conv", { "x_nhwc", "w_real", "b_real" }, { "y_real" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", std::vector<int64_t>{ kernel, kernel });
    conv.AddAttribute("strides", std::vector<int64_t>{ stride, stride });
    conv.AddAttribute("pads", std::vector<int64_t>{ pad, pad, pad, pad });
    conv.AddAttribute("dilations", std::vector<int>{ 1, 1 });
    conv.AddAttribute("group", 1);
    builder.AddNode("output_q", "QuantizeLinear", { "y_real", "ys", "yz" }, { "y" });

    std::vector<double> expected(batch * oh * ow * oc);
    for (int64_t n = 0; n < batch; ++n) {
        for (int64_t h = 0; h < oh; ++h) {
            for (int64_t w = 0; w < ow; ++w) {
                for (int64_t c = 0; c < oc; ++c) {
                    double sum = bias[c];
                    for (int64_t i = 0; i < ic; ++i) {
                        for (int64_t kh = 0; kh < kernel; ++kh) {
                            const auto ih = h * stride + kh - pad;
                            if (ih < 0 || ih >= height) {
                                continue;
                            }
                            for (int64_t kw = 0; kw < kernel; ++kw) {
                                const auto iw = w * stride + kw - pad;
                                if (iw >= 0 && iw < width) {
                                    const auto x = input[((n * ic + i) * height + ih) * width + iw];
                                    const auto v = weight[((c * ic + i) * kernel + kh) * kernel + kw];
                                    sum += (x - kInputZeroPoint) * v;
                                }
                            }
                        }
                    }
                    const auto code = std::nearbyint(sum * bias_scales[c] / kOutputScale) + kOutputZeroPoint;
                    expected[((n * oh + h) * ow + w) * oc + c] = std::clamp(code, -128.0, 127.0);
                }
            }
        }
    }

    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "x", MakeTensor(core::dtype::kInt8, input_shape, input) }
    },
                                  initializers, workers, "conv2d_expand_im2col_mmt4d_int8");
    ASSERT_EQ(outputs.size(), 1u);
    ExpectTensorNear(outputs.at("y"), core::dtype::kInt8, output_shape, expected, 1.0);
}

std::string ConvExpandCaseName(const ::testing::TestParamInfo<ConvExpandCase> & info) {
    const auto & t = info.param;
    return "K" + std::to_string(t.kernel) + "S2P" + std::to_string(t.pad) + "_B" + std::to_string(t.batch) + "_H" +
           std::to_string(t.height) + "_W" + std::to_string(t.width) + "_IC" + std::to_string(t.input_channels) +
           "_OC" + std::to_string(t.output_channels) + "_T" + std::to_string(t.workers);
}

INSTANTIATE_TEST_SUITE_P(Fast,
                         OperatorConvExpand,
                         ::testing::Values(ConvExpandCase{ 1, 64, 64, 3, 64, 3, 1, 3 },
                                           ConvExpandCase{ 1, 64, 64, 3, 17, 6, 2, 3 },
                                           ConvExpandCase{ 1, 66, 66, 3, 65, 7, 3, 4 },
                                           ConvExpandCase{ 2, 17, 19, 3, 17, 3, 0, 4 }),
                         ConvExpandCaseName);

INSTANTIATE_TEST_SUITE_P(Full,
                         OperatorConvExpand,
                         ::testing::Values(ConvExpandCase{ 1, 224, 224, 3, 64, 3, 1, 3 },
                                           ConvExpandCase{ 1, 224, 224, 3, 65, 7, 3, 3 },
                                           ConvExpandCase{ 1, 640, 640, 3, 32, 3, 1, 3 }),
                         ConvExpandCaseName);

// ============================================================================
// DeformConv
// ============================================================================

TEST(OperatorDeformConv, FractionalPixelAndZeroPaddingUseTheCurrentBindings) {
    for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        GraphBuilder builder("fractional");
        TensorMap    params;
        const Dims   image{ 2, 1, 2, 2 }, offsets{ 2, 2, 2, 2 };
        builder.AddInput("x", image, dtype);
        builder.AddInput("d", offsets, dtype);
        AddInitializer(builder, params, "w", dtype, { 1, 1, 1, 1 }, { 1 });
        builder.AddOutput("y", image, dtype);
        builder.AddNode("sample", "DeformConv", { "x", "w", "d" }, { "y" }).SetSinceVersion(19);
        const TensorMap first{
            { "x", MakeTensor(dtype, image,   { 1, 3, 5, 7, 4, 8, 12, 16 })                            },
            { "d", MakeTensor(dtype, offsets, { -.5, 0, 0, 0, .25, 0, 0, 0, 0, 0, 0, 1, 0, 0, .5, 0 }) }
        };
        const TensorMap second{
            { "x", MakeTensor(dtype, image,   { 2, 4, 6, 8, 3, 5, 7, 9 }) },
            { "d", MakeTensor(dtype, offsets, std::vector<double>(16))    }
        };
        const auto results =
            RunGraphSequence(builder.Build(), { first, second, first }, params, 4, "deform_conv2d_mmt4d");
        for (size_t i : { 0, 2 }) {
            ExpectTensorNear(results[i].at("y"), dtype, image, { .75, 3, 5, 7, 4, 8, 14, 0 }, 0);
        }
        ExpectTensorNear(results[1].at("y"), dtype, image, { 2, 4, 6, 8, 3, 5, 7, 9 }, 0);
    }
}

TEST(OperatorDeformConv, CrossTapKBlockWithDilationStrideAndOutputTail) {
    for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        GraphBuilder builder("cross_tap");
        TensorMap    params;
        const Dims   image{ 1, 9, 1, 5 }, offsets{ 1, 4, 1, 2 }, output{ 1, 33, 1, 2 };
        builder.AddInput("x", image, dtype);
        builder.AddInput("d", offsets, dtype);
        builder.AddOutput("y", output, dtype);
        std::vector<double> input(45), weight(33 * 18), bias(33), expected;
        for (int i = 0; i < 45; ++i) {
            input[i] = i;
        }
        for (int n = 0; n < 33; ++n) {
            weight[18 * n + 16] = 2;
            weight[18 * n + 1]  = 3;
            bias[n]             = n + .25;
            expected.push_back(2 * 20 + 3 * .75 + bias[n]);
            expected.push_back(2 * 41.5 + 3 * 2.75 + bias[n]);
        }
        AddInitializer(builder, params, "w", dtype, { 33, 9, 1, 2 }, weight);
        AddInitializer(builder, params, "b", dtype, { 33 }, bias);
        auto & node = builder.AddNode("sample", "DeformConv", { "x", "w", "d", "b" }, { "y" });
        node.SetSinceVersion(22);
        node.AddAttribute("strides", Dims{ 1, 2 });
        node.AddAttribute("dilations", Dims{ 1, 2 });
        node.AddAttribute("pads", Dims{ 0, 1, 0, 0 });
        const TensorMap frame{
            { "x", MakeTensor(dtype, image,   input)                              },
            { "d", MakeTensor(dtype, offsets, { 0, 0, .5, .5, 0, 0, -.25, -.25 }) }
        };
        const auto results = RunGraph(builder.Build(), frame, params, 3, "deform_conv2d_mmt4d");
        ExpectTensorNear(results.at("y"), dtype, output, expected, 0);
    }
}

TEST(OperatorDeformConv, AccuracyZeroKeepsFractionalSamplesUntilAfterCancellation) {
    for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        for (const auto level : { 0, 1 }) {
            GraphBuilder builder("cancellation");
            TensorMap    params;
            const Dims   image{ 1, 2, 1, 2 }, output{ 1, 1, 1, 2 };
            builder.AddInput("x", image, dtype);
            builder.AddInput("delta", image, dtype);
            AddInitializer(builder, params, "w", dtype, { 1, 2, 1, 1 }, { 1, -1 });
            builder.AddOutput("y", output, dtype);
            builder.AddOutput("saved", image, dtype);
            builder.AddNode("sample", "DeformConv", { "x", "w", "delta" }, { "y" }).SetSinceVersion(22);
            builder.AddNode("copy", "Identity", { "x" }, { "saved" });
            const std::vector<double> x{ 1000, 1000.5, 1000, 1000 };
            const TensorMap           frame{
                          { "x",     MakeTensor(dtype, image, x)                 },
                          { "delta", MakeTensor(dtype, image, { 0, 0, .5, -.5 }) }
            };
            const auto   result   = RunGraph(builder.Build(), frame, params, 2, "deform_conv2d_mmt4d", level);
            const double expected = dtype == core::dtype::kFloat16 && level == 1 ? 0 : .25;
            ExpectTensorNear(result.at("y"), dtype, output, { expected, expected }, 0);
            ExpectTensorNear(result.at("saved"), dtype, image, x, 0);
        }
    }
}

TEST(OperatorDeformConv, DefaultOnlyAdmissionChecksTheSourceContract) {
    const auto   dtype = core::dtype::kFloat32;
    GraphBuilder builder("admission");
    auto &       x      = builder.AddInput("x", { 1, 4, 5, 6 }, dtype);
    auto &       offset = builder.AddInput("d", { 1, 18, 3, 4 }, dtype);
    builder.AddInitializer("w", { 7, 4, 3, 3 }, dtype);
    auto & mask = builder.AddInput("m", { 1, 9, 3, 4 }, dtype);
    auto & y    = builder.AddOutput("y", { 1, 7, 3, 4 }, dtype);
    auto & node = builder.AddNode("deform", "DeformConv", { "x", "w", "d", "", "" }, { "y" });
    node.SetSinceVersion(22);
    const auto graph     = builder.Build();
    const auto supported = [&] {
        return operator_impl::IsDefaultNodeSupported(node, *graph);
    };
    ASSERT_TRUE(supported());
    EXPECT_FALSE(backend::SpineTileCompilerCapability::Support(node));
    node.Inputs()[4] = &mask;
    EXPECT_FALSE(supported());
    node.Inputs()[4] = nullptr;
    node.Inputs()[3] = &mask;
    EXPECT_FALSE(supported());
    node.Inputs()[3] = nullptr;
    node.SetSinceVersion(18);
    EXPECT_FALSE(supported());
    node.SetSinceVersion(19);
    node.OpDomain() = framework::kMSInternalNHWCDomain;
    EXPECT_FALSE(supported());
    node.OpDomain().clear();
    for (const auto key : { "group", "offset_group" }) {
        node.AddAttribute(key, 2);
        EXPECT_FALSE(supported());
        node.Attributes().erase(key);
    }
    node.AddAttribute("kernel_shape", Dims{ 1, 9 });
    EXPECT_FALSE(supported());
    node.Attributes().clear();
    node.AddAttribute("strides", Dims{ 0, 1 });
    EXPECT_FALSE(supported());
    node.Attributes().clear();
    offset.SetDim({ 1, 17, 3, 4 });
    EXPECT_FALSE(supported());
    offset.SetDim({ 1, 18, 3, 4 });
    x.SetDim({ 1, 4, core::kSpineDynamicDim, 6 });
    EXPECT_FALSE(supported());
    x.SetDim({ 1, 4, 5, 6 });
    y.SetDim({ 1, 7, 4, 3 });
    EXPECT_FALSE(supported());
    y.SetDim({ 1, 7, 3, 4 });
    EXPECT_TRUE(supported());
}

TEST(OperatorDeformConv, PitchedBindingsAndExternalScratchPreserveOutputGaps) {
    const auto dtype  = core::dtype::kFloat32;
    int64_t    dims[] = { 1, 2, 2, 1 }, offsets[] = { 1, 2, 2, 2 }, packed[] = { 1, 1, 1, 8, 32 }, channels[] = { 1 };
    int64_t    sx[] = { 20, 6, 2, 1 }, sd[] = { 24, 10, 4, 1 }, sy[] = { 16, 7, 3, 1 };
    float      x[20]{}, delta[24]{}, weight[256]{}, bias[] = { 1 }, y[16];
    x[0]          = 1;
    x[2]          = 3;
    x[6]          = 5;
    x[8]          = 7;
    delta[10 + 1] = .5;
    weight[0]     = 1;
    std::fill_n(y, 16, -111.f);
    auto                    image = core::MakeTensor(x, dtype, 4, dims, sx);
    auto                    d     = core::MakeTensor(delta, dtype, 4, offsets, sd);
    auto                    w     = core::MakeTensor(weight, dtype, 5, packed);
    auto                    b     = core::MakeTensor(bias, dtype, 1, channels);
    auto                    out   = core::MakeTensor(y, dtype, 4, dims, sy);
    PirItems                ops;
    const pir::AttributeMap attrs{
        { "logical_weight_shape", ops.Ints({ 1, 1, 1, 1 })     },
        { "kernel_size",          ops.Ints({ 1, 1 })           },
        { "strides",              ops.Ints({ 1, 1 })           },
        { "dilations",            ops.Ints({ 1, 1 })           },
        { "paddings",             ops.Ints({ 0, 0, 0, 0 })     },
        { "data_format",          ops.builder.str_attr("NHWC") },
        { "mb",                   ops.builder.int64_attr(8)    },
        { "nb",                   ops.builder.int64_attr(32)   },
        { "kb",                   ops.builder.int64_attr(8)    },
        { "perm_inner",           ops.builder.bool_attr(true)  }
    };
    auto item = ops.Wire("pd_op.deform_conv2d_mmt4d", { &image, &w, &d, &b }, { &out }, { 1, 3 }, attrs);
    operator_impl::NativeKernelOptions options;
    item->KernelDispatch(options);
    alignas(64) uint8_t scratch[8 * 8 * 4 + 32 * 4];
    ASSERT_EQ(item->WorkspaceBytes(), sizeof(scratch));
    item->Predict(0, 1, nullptr, scratch);
    for (int i = 0; i < 16; ++i) {
        EXPECT_EQ(y[i], i == 0 ? 2 : i == 3 ? 4 : i == 7 ? 7 : i == 10 ? 8 : -111) << i;
    }
    out.data = x;
    EXPECT_THROW(item->Predict(0, 1, nullptr, scratch), std::exception);
    out.data = y;
    int64_t wrong_channels[]{ 1, 2, 2, 2 };
    image.shape = wrong_channels;
    EXPECT_THROW(item->KernelReDispatch(options), std::exception);
}

TEST(OperatorConv, PointwiseConvAddFusionClipBeforeAddAllDtypesAndDynamic) {
    using namespace core::dtype;

    // 1. Floating-point (FP32, FP16 HP IC<=256, FP16 non-HP IC>256) pointwise Conv + Relu + Add.
    // Use negative conv outputs and negative residuals so Clip-before-Add is strictly verified.
    struct FloatCase {
        DLDataType dtype;
        int64_t    ic;
        double     tol;
    };

    for (const auto & tc : std::vector<FloatCase>{
             { kFloat32, 16,  1e-4 },
             { kFloat16, 16,  5e-2 },
             { kFloat16, 288, 1e-1 },
    }) {
        const int64_t N = 1, H = 3, W = 5, OC = 35;
        GraphBuilder  builder("pw_conv_relu_add_float");
        TensorMap     initializers;
        builder.AddInput("x", { N, H, W, tc.ic }, tc.dtype);
        builder.AddInput("res", { N, H, W, OC }, tc.dtype);
        std::vector<double> w_vals(OC * tc.ic), b_vals(OC);
        for (int64_t i = 0; i < OC * tc.ic; ++i) {
            w_vals[i] = static_cast<double>(((i * 7) % 11) - 5) * 0.03125;
        }
        for (int64_t c = 0; c < OC; ++c) {
            b_vals[c] = (c % 2 == 0) ? -0.5 : 0.25;
        }
        AddInitializer(builder, initializers, "w", tc.dtype, { OC, tc.ic, 1, 1 }, w_vals);
        AddInitializer(builder, initializers, "b", tc.dtype, { OC }, b_vals);
        builder.AddTensor("c_out", { N, H, W, OC }, tc.dtype);
        builder.AddTensor("r_out", { N, H, W, OC }, tc.dtype);
        builder.AddOutput("y", { N, H, W, OC }, tc.dtype);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
        builder.AddNode("relu", "Relu", { "c_out" }, { "r_out" });
        builder.AddNode("add", "Add", { "r_out", "res" }, { "y" });

        std::vector<double> x_vals(N * H * W * tc.ic), res_vals(N * H * W * OC);
        for (int64_t i = 0; i < static_cast<int64_t>(x_vals.size()); ++i) {
            x_vals[i] = static_cast<double>(((i * 5) % 13) - 6) * 0.125;
        }
        for (int64_t i = 0; i < static_cast<int64_t>(res_vals.size()); ++i) {
            res_vals[i] = (i % 3 == 0) ? -2.0 : static_cast<double>(((i * 3) % 9) - 4) * 0.25;
        }
        auto       tx = MakeTensor(tc.dtype, { N, H, W, tc.ic }, x_vals);
        auto       tr = MakeTensor(tc.dtype, { N, H, W, OC }, res_vals);
        const auto dx = Values(tx), dr = Values(tr), dw = Values(initializers.at("w")),
                   db = Values(initializers.at("b"));
        std::vector<double> expected(N * H * W * OC, 0.0);
        for (int64_t m = 0; m < N * H * W; ++m) {
            for (int64_t oc = 0; oc < OC; ++oc) {
                double acc = db[oc];
                for (int64_t ic = 0; ic < tc.ic; ++ic) {
                    acc += dx[m * tc.ic + ic] * dw[oc * tc.ic + ic];
                }
                expected[m * OC + oc] = std::max(0.0, acc) + dr[m * OC + oc];
            }
        }
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x",   std::move(tx) },
                                      { "res", std::move(tr) }
        },
                                  initializers, 2, "conv_nd_mmt4d_with_binary");
        ExpectTensorNear(out.at("y"), tc.dtype, { N, H, W, OC }, expected, tc.tol);
    }

    // 2. Dynamic skip-connection Conv1x1 + Relu + Add across two runtime shapes.
    {
        const int64_t C = 16;
        GraphBuilder  builder("dyn_pw_conv_add");
        TensorMap     initializers;
        const Dims    dyn{ core::kSpineDynamicDim, core::kSpineDynamicDim, core::kSpineDynamicDim, C };
        builder.AddInput("x", dyn, kFloat32);
        std::vector<double> w_vals(C * C), b_vals(C, -0.25);
        for (int64_t i = 0; i < C * C; ++i) {
            w_vals[i] = static_cast<double>(((i * 3) % 7) - 3) * 0.125;
        }
        AddInitializer(builder, initializers, "w", kFloat32, { C, C, 1, 1 }, w_vals);
        AddInitializer(builder, initializers, "b", kFloat32, { C }, b_vals);
        builder.AddTensor("c_out", dyn, kFloat32);
        builder.AddTensor("r_out", dyn, kFloat32);
        builder.AddOutput("y", dyn, kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "c_out" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
        builder.AddNode("relu", "Relu", { "c_out" }, { "r_out" });
        builder.AddNode("add", "Add", { "r_out", "x" }, { "y" });

        std::vector<Dims> shapes{
            { 1, 2, 3, C },
            { 2, 3, 4, C }
        };
        std::vector<TensorMap>           frames;
        std::vector<std::vector<double>> refs;
        const auto                       dw = Values(initializers.at("w")), db = Values(initializers.at("b"));
        for (const auto & s : shapes) {
            const int64_t       M = s[0] * s[1] * s[2];
            std::vector<double> xv(M * C);
            for (int64_t i = 0; i < M * C; ++i) {
                xv[i] = static_cast<double>(((i * 7 + M) % 11) - 5) * 0.25;
            }
            auto                tx = MakeTensor(kFloat32, s, xv);
            const auto          dx = Values(tx);
            std::vector<double> expected(M * C, 0.0);
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t oc = 0; oc < C; ++oc) {
                    double acc = db[oc];
                    for (int64_t ic = 0; ic < C; ++ic) {
                        acc += dx[m * C + ic] * dw[oc * C + ic];
                    }
                    expected[m * C + oc] = std::max(0.0, acc) + dx[m * C + oc];
                }
            }
            frames.push_back({
                { "x", std::move(tx) }
            });
            refs.push_back(std::move(expected));
        }
        const auto results = RunGraphSequence(builder.Build(), frames, initializers, 2, "conv_nd_mmt4d_with_binary");
        ASSERT_EQ(results.size(), shapes.size());
        for (size_t i = 0; i < shapes.size(); ++i) {
            ExpectTensorNear(results[i].at("y"), kFloat32, shapes[i], refs[i], 1e-4);
        }
    }

    // 3. INT8 HP pointwise Conv + Add with sub-normal real-domain xs*ws (2.5e-5 < 6.1e-5) and active
    //    pre-Add saturation bounds, verifying output-quantization-domain normalization (scale_hp = 0.005)
    //    and Clip-before-Add semantics.
    {
        const int64_t N = 1, H = 3, W = 5, IC = 16, OC = 35;
        const float   xs = 0.005f, ws = 0.005f, os = 0.0005f, rs = 0.005f, ys = 0.005f;
        const int8_t  xz = 3, wz = 0, oz = -4, rz = 5, yz = -2;
        GraphBuilder  builder("int8_pw_conv_add_hp_norm");
        TensorMap     initializers;
        builder.AddInput("x", { N, H, W, IC }, kInt8);
        builder.AddInput("res", { N, H, W, OC }, kInt8);
        std::vector<double> w_vals(OC * IC), b_vals(OC);
        for (int64_t i = 0; i < OC * IC; ++i) {
            w_vals[i] = static_cast<double>(((i * 7) % 17) - 8);
        }
        for (int64_t c = 0; c < OC; ++c) {
            b_vals[c] = (c % 2 == 0) ? -0.10 : 0.10;
        }
        AddInitializer(builder, initializers, "w", kInt8, { OC, IC, 1, 1 }, w_vals);
        AddInitializer(builder, initializers, "b", kFloat32, { OC }, b_vals);
        AddInitializer(builder, initializers, "xs", kFloat32, {}, { xs });
        AddInitializer(builder, initializers, "xz", kInt8, {}, { xz });
        AddInitializer(builder, initializers, "ws", kFloat32, {}, { ws });
        AddInitializer(builder, initializers, "wz", kInt8, {}, { wz });
        AddInitializer(builder, initializers, "os", kFloat32, {}, { os });
        AddInitializer(builder, initializers, "oz", kInt8, {}, { oz });
        AddInitializer(builder, initializers, "rs", kFloat32, {}, { rs });
        AddInitializer(builder, initializers, "rz", kInt8, {}, { rz });
        AddInitializer(builder, initializers, "ys", kFloat32, {}, { ys });
        AddInitializer(builder, initializers, "yz", kInt8, {}, { yz });
        for (const auto * name : { "xdq", "wdq", "cr", "cd", "rd", "sum" }) {
            const Dims dims = std::string(name) == "xdq" ? Dims{ N, H, W, IC } :
                              std::string(name) == "wdq" ? Dims{ OC, IC, 1, 1 } :
                                                           Dims{ N, H, W, OC };
            builder.AddTensor(name, dims, kFloat32);
        }
        builder.AddTensor("cq", { N, H, W, OC }, kInt8);
        builder.AddOutput("y", { N, H, W, OC }, kInt8);
        builder.AddNode("dx", "DequantizeLinear", { "x", "xs", "xz" }, { "xdq" });
        builder.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "wdq" });
        auto & conv     = builder.AddNode("conv", "Conv", { "xdq", "wdq", "b" }, { "cr" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
        builder.AddNode("qc", "QuantizeLinear", { "cr", "os", "oz" }, { "cq" });
        builder.AddNode("dc", "DequantizeLinear", { "cq", "os", "oz" }, { "cd" });
        builder.AddNode("dr", "DequantizeLinear", { "res", "rs", "rz" }, { "rd" });
        builder.AddNode("add", "Add", { "cd", "rd" }, { "sum" });
        builder.AddNode("qy", "QuantizeLinear", { "sum", "ys", "yz" }, { "y" });

        std::vector<double> x_vals(N * H * W * IC), res_vals(N * H * W * OC);
        for (int64_t i = 0; i < static_cast<int64_t>(x_vals.size()); ++i) {
            x_vals[i] = static_cast<double>(((i * 11) % 61) - 30);
        }
        for (int64_t i = 0; i < static_cast<int64_t>(res_vals.size()); ++i) {
            res_vals[i] = static_cast<double>(((i * 3) % 17) - 8);
        }
        auto                tx            = MakeTensor(kInt8, { N, H, W, IC }, x_vals);
        auto                tr            = MakeTensor(kInt8, { N, H, W, OC }, res_vals);
        const double        clip_lo       = static_cast<double>(-128 - oz) * os;
        const double        clip_hi       = static_cast<double>(127 - oz) * os;
        int                 clipped_count = 0;
        std::vector<double> expected(N * H * W * OC, 0.0);
        for (int64_t m = 0; m < N * H * W; ++m) {
            for (int64_t oc = 0; oc < OC; ++oc) {
                double acc = b_vals[oc];
                for (int64_t ic = 0; ic < IC; ++ic) {
                    acc += (x_vals[m * IC + ic] - xz) * xs * (w_vals[oc * IC + ic] - wz) * ws;
                }
                const double clipped = std::clamp(acc, clip_lo, clip_hi);
                if (clipped != acc) {
                    ++clipped_count;
                }
                const double sum      = clipped + (res_vals[m * OC + oc] - rz) * rs;
                expected[m * OC + oc] = std::clamp(std::nearbyint(sum / ys + yz), -128.0, 127.0);
            }
        }
        ASSERT_GT(clipped_count, 0);
        const auto out = RunGraph(builder.Build(),
                                  {
                                      { "x",   std::move(tx) },
                                      { "res", std::move(tr) }
        },
                                  initializers, 2, "conv_nd_mmt4d_int8_with_binary");
        ExpectTensorNear(out.at("y"), kInt8, { N, H, W, OC }, expected, 1.0);
    }
}
}  // namespace
}  // namespace spacemit::test
