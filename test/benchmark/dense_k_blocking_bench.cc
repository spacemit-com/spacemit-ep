// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Real-hardware paired benchmark comparing Baseline (DenseKMode::None) vs
// Auto (None / S1 SeqK / S2 SplitK + Fused 2D K-Slice) across SpacemiT EP
// Default dispatches: Constant MatMul, Runtime MatMul, DirectConv2D, and
// Conv-MMT4D (1x1, dilated 3x3, 5x5).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/operator_item.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/spine_executor_factory.h"
#include "core/core.h"
#include "spert_arch_info.h"
#include "spine_graph_test_builder.h"

namespace {

using namespace spacemit;
using GraphBuilder = ::onnxruntime::spacemit::SpineGraphTestBuilder;
using Dims         = core::SpineDims;

struct BenchTensor {
    DLDataType           dtype;
    Dims                 shape;
    std::vector<uint8_t> bytes;
};

using TensorMap = std::map<std::string, BenchTensor>;

size_t ElemCount(const Dims & s) {
    size_t n = 1;
    for (auto d : s) {
        n *= static_cast<size_t>(d);
    }
    return n;
}

template <typename T>
BenchTensor FillPattern(DLDataType dt, const Dims & shape, double scale, int mod, int bias, int seed) {
    const size_t n = ElemCount(shape);
    BenchTensor  t{ dt, shape, std::vector<uint8_t>(n * sizeof(T)) };
    auto *       ptr = reinterpret_cast<T *>(t.bytes.data());
    for (size_t i = 0; i < n; ++i) {
        ptr[i] = static_cast<T>(static_cast<double>(static_cast<int>((i * 17 + seed * 31) % mod) - bias) * scale);
    }
    return t;
}

BenchTensor MakeScalarF32(float v) {
    BenchTensor t{ core::dtype::kFloat32, {}, std::vector<uint8_t>(sizeof(float)) };
    std::memcpy(t.bytes.data(), &v, sizeof(float));
    return t;
}

BenchTensor MakeScalarI8(int8_t v) {
    BenchTensor t{ core::dtype::kInt8, {}, std::vector<uint8_t>(sizeof(int8_t)) };
    std::memcpy(t.bytes.data(), &v, sizeof(int8_t));
    return t;
}

void AttachInitializers(framework::SpineGraph & graph, const TensorMap & inits) {
    for (const auto & [name, tensor] : inits) {
        auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        data->set_name(name);
        int onnx_dt = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
        if (tensor.dtype == core::dtype::kFloat16) {
            onnx_dt = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
        } else if (tensor.dtype == core::dtype::kInt8) {
            onnx_dt = ONNX_NAMESPACE::TensorProto_DataType_INT8;
        } else if (tensor.dtype == core::dtype::kInt32) {
            onnx_dt = ONNX_NAMESPACE::TensorProto_DataType_INT32;
        }
        data->set_data_type(onnx_dt);
        for (auto d : tensor.shape) {
            data->add_dims(d);
        }
        data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
        graph.AddInitializerData(std::move(data), true);
    }
}

const char * KModeStr(uint8_t m) {
    switch (m) {
        case 0:
            return "None";
        case 1:
            return "SeqK";
        case 2:
            return "SplitK";
        default:
            return "?";
    }
}

struct PreparedCase {
    std::unique_ptr<framework::SpineGraphExecutor>              executor;
    std::vector<std::unique_ptr<framework::SpineGraphIOTensor>> in_views;
    std::vector<std::unique_ptr<framework::SpineGraphIOTensor>> out_views;
    std::vector<std::vector<uint8_t>>                           out_storage;
    std::string                                                 dispatch_name;
    operator_impl::DenseScheduleDebugInfo                       sched;
    size_t                                                      workspace_bytes{ 0 };
};

PreparedCase PrepareExecutor(std::unique_ptr<framework::SpineGraph> graph,
                             const TensorMap &                      inputs,
                             const TensorMap &                      inits,
                             int64_t                                threads,
                             bool                                   enable_k_blocking,
                             bool                                   enable_tiled_split_k = true) {
    operator_impl::detail::SetDenseKBlockingEnabledForTest(enable_k_blocking);
    operator_impl::detail::SetTiledSplitKEnabledForTest(enable_tiled_split_k);
    AttachInitializers(*graph, inits);

    backend::SpineExecutorConfiguration cfg;
    cfg.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
    cfg.runtime.num_threads               = threads;
    cfg.default_impl.dense_accuracy_level = 1;
    const auto arch = SpineCoreArchID(spert::backend_info(cfg.runtime.backend_handle).core_arch_id);
    SpineCoreInfo::GetSpineCoreArchInfo(cfg.runtime.core_arch_info, arch);

    PreparedCase p;
    p.executor = backend::CreateSpineGraphExecutor(std::move(graph), cfg);
    p.executor->Compile();

    std::vector<const DLTensor *> in_bindings;
    for (const auto & name : p.executor->GetOrderedInputs()) {
        const auto & t = inputs.at(name);
        auto view      = std::make_unique<framework::SpineGraphIOTensor>(framework::SpineTensorInfo(t.dtype, t.shape),
                                                                         const_cast<uint8_t *>(t.bytes.data()));
        in_bindings.push_back(&view->View());
        p.in_views.push_back(std::move(view));
    }
    p.executor->BindInputs(in_bindings);
    p.executor->PrepareForRun();

    const auto * comp = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(p.executor.get());
    for (size_t i = 0; i < comp->OperatorCount(); ++i) {
        const auto & op   = comp->OperatorAt(i);
        const auto   name = op.DispatchName();
        if (name.find("matmul") != std::string::npos || name.find("conv") != std::string::npos) {
            p.dispatch_name   = name;
            p.workspace_bytes = op.WorkspaceBytes();
            if (const auto * d = op.DebugDispatch()) {
                p.sched = d->DebugDenseSchedule();
            }
            break;
        }
    }

    std::vector<const DLTensor *> out_bindings;
    for (const auto & name : p.executor->GetOrderedOutputs()) {
        const auto info  = p.executor->GetOutputInfo(name);
        const auto bytes = static_cast<size_t>(info.GetMemSize());
        p.out_storage.emplace_back(bytes, 0);
        auto view = std::make_unique<framework::SpineGraphIOTensor>(info, p.out_storage.back().data());
        out_bindings.push_back(&view->View());
        p.out_views.push_back(std::move(view));
    }
    p.executor->BindOutputs(out_bindings);
    return p;
}

int g_accuracy_failures = 0;

double MaxAbsDiff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b, DLDataType dt) {
    if (a.size() != b.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double max_d = 0.0;
    if (dt == core::dtype::kFloat16) {
        const size_t n  = a.size() / 2;
        const auto * pa = reinterpret_cast<const _spe_fp16_ *>(a.data());
        const auto * pb = reinterpret_cast<const _spe_fp16_ *>(b.data());
        for (size_t i = 0; i < n; ++i) {
            const double va = static_cast<double>(pa[i]);
            const double vb = static_cast<double>(pb[i]);
            if (!std::isfinite(va) || !std::isfinite(vb)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            max_d = std::max(max_d, std::abs(va - vb));
        }
    } else if (dt == core::dtype::kFloat32) {
        const size_t n  = a.size() / 4;
        const auto * pa = reinterpret_cast<const float *>(a.data());
        const auto * pb = reinterpret_cast<const float *>(b.data());
        for (size_t i = 0; i < n; ++i) {
            const double va = static_cast<double>(pa[i]);
            const double vb = static_cast<double>(pb[i]);
            if (!std::isfinite(va) || !std::isfinite(vb)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            max_d = std::max(max_d, std::abs(va - vb));
        }
    } else if (dt == core::dtype::kInt8) {
        const auto * pa = reinterpret_cast<const int8_t *>(a.data());
        const auto * pb = reinterpret_cast<const int8_t *>(b.data());
        for (size_t i = 0; i < a.size(); ++i) {
            max_d = std::max(max_d, std::abs(static_cast<double>(pa[i]) - static_cast<double>(pb[i])));
        }
    }
    return max_d;
}

double AccuracyThreshold(DLDataType dt) {
    if (dt == core::dtype::kInt8) {
        return 0.0;
    }
    if (dt == core::dtype::kFloat32) {
        return 1e-2;
    }
    return 2e-1;
}

struct Stats {
    double median_ms{ 0.0 };
    double iqr_ms{ 0.0 };
};

Stats Summarize(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const size_t n  = samples.size();
    const double q2 = (n % 2 == 1) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    const double q1 = samples[n / 4];
    const double q3 = samples[(3 * n) / 4];
    return { q2, q3 - q1 };
}

template <typename BuilderFn>
void RunPairedBench(const char * name,
                    int64_t      threads,
                    double       flops,
                    DLDataType   out_dt,
                    int          warmup,
                    int          iters,
                    BuilderFn && make_case) {
    auto [g_base, in_base, init_base] = make_case();
    auto [g_auto, in_auto, init_auto] = make_case();

    auto base = PrepareExecutor(std::move(g_base), in_base, init_base, threads, /*enable_k_blocking=*/false);
    auto opt  = PrepareExecutor(std::move(g_auto), in_auto, init_auto, threads, /*enable_k_blocking=*/true);

    // Warmup + mandatory accuracy check BEFORE timing.
    for (int i = 0; i < warmup; ++i) {
        SPINE_EXPECT(base.executor->Predict().ok(), "base Predict failed");
        SPINE_EXPECT(opt.executor->Predict().ok(), "auto Predict failed");
    }
    const double diff      = MaxAbsDiff(base.out_storage.front(), opt.out_storage.front(), out_dt);
    const double threshold = AccuracyThreshold(out_dt);
    if (!std::isfinite(diff) || diff > threshold) {
        ++g_accuracy_failures;
        std::fprintf(stderr, "ACCURACY FAIL: %-34s | diff=%.6g (threshold=%.6g)\n", name, diff, threshold);
        std::fflush(stderr);
        return;
    }

    // Interleaved paired measurement (eliminates thermal/frequency drift bias).
    std::vector<double> base_ms, auto_ms;
    base_ms.reserve(static_cast<size_t>(iters));
    auto_ms.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        if ((i & 1) == 0) {
            const auto t0 = std::chrono::steady_clock::now();
            SPINE_EXPECT(base.executor->Predict().ok(), "base Predict failed");
            const auto t1 = std::chrono::steady_clock::now();
            SPINE_EXPECT(opt.executor->Predict().ok(), "auto Predict failed");
            const auto t2 = std::chrono::steady_clock::now();
            base_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            auto_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            SPINE_EXPECT(opt.executor->Predict().ok(), "auto Predict failed");
            const auto t1 = std::chrono::steady_clock::now();
            SPINE_EXPECT(base.executor->Predict().ok(), "base Predict failed");
            const auto t2 = std::chrono::steady_clock::now();
            auto_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            base_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
    }

    const auto   bs      = Summarize(base_ms);
    const auto   as      = Summarize(auto_ms);
    const double speedup = bs.median_ms / std::max(1e-9, as.median_ms);
    const double base_g  = (flops / 1e9) / (bs.median_ms / 1e3);
    const double auto_g  = (flops / 1e9) / (as.median_ms / 1e3);

    std::printf(
        "%-34s | %-22s | th=%ld | Base=%7.3fms(iqr=%5.3f,%5.1fG,ws=%6zuK) | Auto=%7.3fms(iqr=%5.3f,%5.1fG,ws=%6zuK) "
        "| %5.2fx | %s(m%ld,n%ld,k%ld,%ldx%ldx%ld,mac=%ldx%ld%s) | diff=%.4g\n",
        name, opt.dispatch_name.c_str(), static_cast<long>(threads), bs.median_ms, bs.iqr_ms, base_g,
        base.workspace_bytes / 1024, as.median_ms, as.iqr_ms, auto_g, opt.workspace_bytes / 1024, speedup,
        KModeStr(opt.sched.k_mode), static_cast<long>(opt.sched.m_tile), static_cast<long>(opt.sched.n_tile),
        static_cast<long>(opt.sched.k_tile), static_cast<long>(opt.sched.m_threads),
        static_cast<long>(opt.sched.n_threads), static_cast<long>(opt.sched.split_k),
        static_cast<long>(opt.sched.m_macro), static_cast<long>(opt.sched.n_macro),
        opt.sched.fused_im2col_kslice ? ",FKS" : "", diff);
    std::fflush(stdout);
}

template <typename BuilderFn>
void RunTiledSplitKExperiment(const char * name,
                              int64_t      threads,
                              double       flops,
                              DLDataType   out_dt,
                              int          warmup,
                              int          iters,
                              BuilderFn && make_case) {
    auto [g_base, in_base, init_base] = make_case();
    auto [g_single, in_s, init_s]     = make_case();
    auto [g_tiled, in_t, init_t]      = make_case();

    auto base   = PrepareExecutor(std::move(g_base), in_base, init_base, threads, false, false);
    auto single = PrepareExecutor(std::move(g_single), in_s, init_s, threads, true, false);
    auto tiled  = PrepareExecutor(std::move(g_tiled), in_t, init_t, threads, true, true);

    for (int i = 0; i < warmup; ++i) {
        SPINE_EXPECT(base.executor->Predict().ok(), "base Predict failed");
        SPINE_EXPECT(single.executor->Predict().ok(), "single Predict failed");
        SPINE_EXPECT(tiled.executor->Predict().ok(), "tiled Predict failed");
    }
    const double diff_s = MaxAbsDiff(base.out_storage.front(), single.out_storage.front(), out_dt);
    const double diff_t = MaxAbsDiff(base.out_storage.front(), tiled.out_storage.front(), out_dt);
    const double thr    = AccuracyThreshold(out_dt);
    if (!std::isfinite(diff_s) || diff_s > thr || !std::isfinite(diff_t) || diff_t > thr) {
        ++g_accuracy_failures;
        std::fprintf(stderr, "ACCURACY FAIL (TiledExp): %-30s | diff_s=%.6g diff_t=%.6g\n", name, diff_s, diff_t);
        std::fflush(stderr);
        return;
    }

    std::vector<double> base_ms, single_ms, tiled_ms;
    base_ms.reserve(static_cast<size_t>(iters));
    single_ms.reserve(static_cast<size_t>(iters));
    tiled_ms.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const int order = i % 3;
        auto      run   = [](PreparedCase & p) {
            const auto t0 = std::chrono::steady_clock::now();
            SPINE_EXPECT(p.executor->Predict().ok(), "Predict failed");
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };
        if (order == 0) {
            base_ms.push_back(run(base));
            single_ms.push_back(run(single));
            tiled_ms.push_back(run(tiled));
        } else if (order == 1) {
            single_ms.push_back(run(single));
            tiled_ms.push_back(run(tiled));
            base_ms.push_back(run(base));
        } else {
            tiled_ms.push_back(run(tiled));
            base_ms.push_back(run(base));
            single_ms.push_back(run(single));
        }
    }
    const auto bs = Summarize(base_ms), ss = Summarize(single_ms), ts = Summarize(tiled_ms);
    (void) flops;
    std::printf(
        "[TILED] %-28s | th=%ld | Base=%7.3fms(ws=%5zuK) | NoTile=%7.3fms[%s(%ldx%ldx%ld),ws=%5zuK] "
        "| Tiled=%7.3fms[%s(%ldx%ldx%ld,mac=%ldx%ld),ws=%5zuK] | vsBase=%5.2fx vsNoTile=%5.2fx\n",
        name, static_cast<long>(threads), bs.median_ms, base.workspace_bytes / 1024, ss.median_ms,
        KModeStr(single.sched.k_mode), static_cast<long>(single.sched.m_threads),
        static_cast<long>(single.sched.n_threads), static_cast<long>(single.sched.split_k),
        single.workspace_bytes / 1024, ts.median_ms, KModeStr(tiled.sched.k_mode),
        static_cast<long>(tiled.sched.m_threads), static_cast<long>(tiled.sched.n_threads),
        static_cast<long>(tiled.sched.split_k), static_cast<long>(tiled.sched.m_macro),
        static_cast<long>(tiled.sched.n_macro), tiled.workspace_bytes / 1024,
        bs.median_ms / std::max(1e-9, ts.median_ms), ss.median_ms / std::max(1e-9, ts.median_ms));
    std::fflush(stdout);
}

auto MakeConstGemmF16(int64_t M, int64_t N, int64_t K) {
    return [=]() {
        GraphBuilder b("const_gemm_f16");
        TensorMap    inputs, inits;
        b.AddInput("x", { M, K }, core::dtype::kFloat16);
        b.AddInitializer("w", { K, N }, core::dtype::kFloat16);
        b.AddInitializer("bias", { N }, core::dtype::kFloat16);
        b.AddOutput("y", { M, N }, core::dtype::kFloat16);
        b.AddNode("gemm", "Gemm", { "x", "w", "bias" }, { "y" });
        inputs.emplace("x", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { M, K }, 0.03125, 17, 8, 1));
        inits.emplace("w", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { K, N }, 0.03125, 15, 7, 2));
        inits.emplace("bias", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { N }, 0.125, 9, 4, 3));
        return std::make_tuple(b.Build(), std::move(inputs), std::move(inits));
    };
}

auto MakeConstGemmI8(int64_t M, int64_t N, int64_t K) {
    return [=]() {
        GraphBuilder b("const_gemm_i8");
        TensorMap    inputs, inits;
        b.AddInput("xq", { M, K }, core::dtype::kInt8);
        b.AddInitializer("xs", {}, core::dtype::kFloat32);
        b.AddInitializer("xz", {}, core::dtype::kInt8);
        b.AddInitializer("wq", { K, N }, core::dtype::kInt8);
        b.AddInitializer("ws", {}, core::dtype::kFloat32);
        b.AddInitializer("wz", {}, core::dtype::kInt8);
        b.AddInitializer("ys", {}, core::dtype::kFloat32);
        b.AddInitializer("yz", {}, core::dtype::kInt8);
        b.AddTensor("x", { M, K }, core::dtype::kFloat32);
        b.AddTensor("w", { K, N }, core::dtype::kFloat32);
        b.AddTensor("y", { M, N }, core::dtype::kFloat32);
        b.AddOutput("yq", { M, N }, core::dtype::kInt8);
        b.AddNode("dqx", "DequantizeLinear", { "xq", "xs", "xz" }, { "x" });
        b.AddNode("dqw", "DequantizeLinear", { "wq", "ws", "wz" }, { "w" });
        b.AddNode("mm", "MatMul", { "x", "w" }, { "y" });
        b.AddNode("qy", "QuantizeLinear", { "y", "ys", "yz" }, { "yq" });
        inputs.emplace("xq", FillPattern<int8_t>(core::dtype::kInt8, { M, K }, 1.0, 15, 7, 1));
        inits.emplace("xs", MakeScalarF32(0.05f));
        inits.emplace("xz", MakeScalarI8(3));
        inits.emplace("wq", FillPattern<int8_t>(core::dtype::kInt8, { K, N }, 1.0, 13, 6, 2));
        inits.emplace("ws", MakeScalarF32(0.04f));
        inits.emplace("wz", MakeScalarI8(0));
        inits.emplace("ys", MakeScalarF32(0.5f));
        inits.emplace("yz", MakeScalarI8(-5));
        return std::make_tuple(b.Build(), std::move(inputs), std::move(inits));
    };
}

auto MakeRuntimeMatMulF16(int64_t M, int64_t N, int64_t K) {
    return [=]() {
        GraphBuilder b("rt_mm_f16");
        TensorMap    inputs, inits;
        b.AddInput("a", { M, K }, core::dtype::kFloat16);
        b.AddInput("b", { K, N }, core::dtype::kFloat16);
        b.AddOutput("y", { M, N }, core::dtype::kFloat16);
        b.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
        inputs.emplace("a", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { M, K }, 0.03125, 17, 8, 4));
        inputs.emplace("b", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { K, N }, 0.03125, 15, 7, 5));
        return std::make_tuple(b.Build(), std::move(inputs), std::move(inits));
    };
}

auto MakeConvF16(int64_t H, int64_t W, int64_t IC, int64_t OC, int64_t K, int64_t dil) {
    return [=]() {
        const int64_t pad = ((K - 1) * dil) / 2;
        GraphBuilder  b("conv_f16");
        TensorMap     inputs, inits;
        b.AddInput("x", { 1, H, W, IC }, core::dtype::kFloat16);
        b.AddInitializer("w", { OC, IC, K, K }, core::dtype::kFloat16);
        b.AddInitializer("bias", { OC }, core::dtype::kFloat16);
        b.AddOutput("y", { 1, H, W, OC }, core::dtype::kFloat16);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "bias" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ K, K });
        conv.AddAttribute("dilations", Dims{ dil, dil });
        conv.AddAttribute("pads", Dims{ pad, pad, pad, pad });
        inputs.emplace("x", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { 1, H, W, IC }, 0.03125, 15, 7, 6));
        inits.emplace("w", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { OC, IC, K, K }, 0.015625, 13, 6, 7));
        inits.emplace("bias", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { OC }, 0.125, 9, 4, 8));
        return std::make_tuple(b.Build(), std::move(inputs), std::move(inits));
    };
}

auto MakeConvI8(int64_t H, int64_t W, int64_t IC, int64_t OC, int64_t K, int64_t dil) {
    return [=]() {
        const int64_t pad = ((K - 1) * dil) / 2;
        GraphBuilder  b("conv_i8");
        TensorMap     inputs, inits;
        b.AddInput("xq", { 1, H, W, IC }, core::dtype::kInt8);
        b.AddInitializer("xs", {}, core::dtype::kFloat32);
        b.AddInitializer("xz", {}, core::dtype::kInt8);
        b.AddInitializer("wq", { OC, IC, K, K }, core::dtype::kInt8);
        b.AddInitializer("ws", {}, core::dtype::kFloat32);
        b.AddInitializer("wz", {}, core::dtype::kInt8);
        b.AddInitializer("ys", {}, core::dtype::kFloat32);
        b.AddInitializer("yz", {}, core::dtype::kInt8);
        b.AddTensor("x", { 1, H, W, IC }, core::dtype::kFloat32);
        b.AddTensor("w", { OC, IC, K, K }, core::dtype::kFloat32);
        b.AddTensor("y", { 1, H, W, OC }, core::dtype::kFloat32);
        b.AddOutput("yq", { 1, H, W, OC }, core::dtype::kInt8);
        b.AddNode("dqx", "DequantizeLinear", { "xq", "xs", "xz" }, { "x" });
        b.AddNode("dqw", "DequantizeLinear", { "wq", "ws", "wz" }, { "w" });
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ K, K });
        conv.AddAttribute("dilations", Dims{ dil, dil });
        conv.AddAttribute("pads", Dims{ pad, pad, pad, pad });
        b.AddNode("qy", "QuantizeLinear", { "y", "ys", "yz" }, { "yq" });
        inputs.emplace("xq", FillPattern<int8_t>(core::dtype::kInt8, { 1, H, W, IC }, 1.0, 15, 7, 9));
        inits.emplace("xs", MakeScalarF32(0.05f));
        inits.emplace("xz", MakeScalarI8(2));
        inits.emplace("wq", FillPattern<int8_t>(core::dtype::kInt8, { OC, IC, K, K }, 1.0, 13, 6, 10));
        inits.emplace("ws", MakeScalarF32(0.04f));
        inits.emplace("wz", MakeScalarI8(0));
        inits.emplace("ys", MakeScalarF32(0.5f));
        inits.emplace("yz", MakeScalarI8(-4));
        return std::make_tuple(b.Build(), std::move(inputs), std::move(inits));
    };
}

template <typename T> auto MakeConv1dFloat(DLDataType dt, int64_t W, int64_t IC, int64_t OC, int64_t KW, int64_t dil) {
    return [=]() {
        const int64_t pad = ((KW - 1) * dil) / 2;
        GraphBuilder  b("conv1d_f");
        TensorMap     inputs, inits;
        b.AddInput("x", { 1, W, IC }, dt);
        b.AddInitializer("w", { OC, IC, KW }, dt);
        b.AddInitializer("bias", { OC }, dt);
        b.AddOutput("y", { 1, W, OC }, dt);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "bias" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ KW });
        conv.AddAttribute("dilations", Dims{ dil });
        conv.AddAttribute("pads", Dims{ pad, pad });
        inputs.emplace("x", FillPattern<T>(dt, { 1, W, IC }, 0.03125, 15, 7, 11));
        inits.emplace("w", FillPattern<T>(dt, { OC, IC, KW }, 0.015625, 13, 6, 12));
        inits.emplace("bias", FillPattern<T>(dt, { OC }, 0.125, 9, 4, 13));
        return std::make_tuple(b.Build(), std::move(inputs), std::move(inits));
    };
}

auto MakeConv1dI8(int64_t W, int64_t IC, int64_t OC, int64_t KW, int64_t stride, int64_t dil) {
    return [=]() {
        const int64_t pad = ((KW - 1) * dil) / 2;
        const int64_t ow  = (W + 2 * pad - dil * (KW - 1) - 1) / stride + 1;
        GraphBuilder  b("conv1d_i8");
        TensorMap     inputs, inits;
        b.AddInput("xq", { 1, W, IC }, core::dtype::kInt8);
        b.AddInitializer("xs", {}, core::dtype::kFloat32);
        b.AddInitializer("xz", {}, core::dtype::kInt8);
        b.AddInitializer("wq", { OC, IC, KW }, core::dtype::kInt8);
        b.AddInitializer("ws", {}, core::dtype::kFloat32);
        b.AddInitializer("wz", {}, core::dtype::kInt8);
        b.AddInitializer("ys", {}, core::dtype::kFloat32);
        b.AddInitializer("yz", {}, core::dtype::kInt8);
        b.AddTensor("x", { 1, W, IC }, core::dtype::kFloat32);
        b.AddTensor("w", { OC, IC, KW }, core::dtype::kFloat32);
        b.AddTensor("y", { 1, ow, OC }, core::dtype::kFloat32);
        b.AddOutput("yq", { 1, ow, OC }, core::dtype::kInt8);
        b.AddNode("dqx", "DequantizeLinear", { "xq", "xs", "xz" }, { "x" });
        b.AddNode("dqw", "DequantizeLinear", { "wq", "ws", "wz" }, { "w" });
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ KW });
        conv.AddAttribute("strides", Dims{ stride });
        conv.AddAttribute("dilations", Dims{ dil });
        conv.AddAttribute("pads", Dims{ pad, pad });
        b.AddNode("qy", "QuantizeLinear", { "y", "ys", "yz" }, { "yq" });
        inputs.emplace("xq", FillPattern<int8_t>(core::dtype::kInt8, { 1, W, IC }, 1.0, 15, 7, 14));
        inits.emplace("xs", MakeScalarF32(0.05f));
        inits.emplace("xz", MakeScalarI8(2));
        inits.emplace("wq", FillPattern<int8_t>(core::dtype::kInt8, { OC, IC, KW }, 1.0, 13, 6, 15));
        inits.emplace("ws", MakeScalarF32(0.04f));
        inits.emplace("wz", MakeScalarI8(0));
        inits.emplace("ys", MakeScalarF32(0.5f));
        inits.emplace("yz", MakeScalarI8(-4));
        return std::make_tuple(b.Build(), std::move(inputs), std::move(inits));
    };
}

auto MakeConv3dF16(int64_t D, int64_t H, int64_t W, int64_t IC, int64_t OC, int64_t K) {
    return [=]() {
        const int64_t pad = K / 2;
        GraphBuilder  b("conv3d_f16");
        TensorMap     inputs, inits;
        b.AddInput("x", { 1, D, H, W, IC }, core::dtype::kFloat16);
        b.AddInitializer("w", { OC, IC, K, K, K }, core::dtype::kFloat16);
        b.AddInitializer("bias", { OC }, core::dtype::kFloat16);
        b.AddOutput("y", { 1, D, H, W, OC }, core::dtype::kFloat16);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "bias" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ K, K, K });
        conv.AddAttribute("pads", Dims{ pad, pad, pad, pad, pad, pad });
        inputs.emplace("x", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { 1, D, H, W, IC }, 0.03125, 15, 7, 16));
        inits.emplace("w", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { OC, IC, K, K, K }, 0.015625, 13, 6, 17));
        inits.emplace("bias", FillPattern<_spe_fp16_>(core::dtype::kFloat16, { OC }, 0.125, 9, 4, 18));
        return std::make_tuple(b.Build(), std::move(inputs), std::move(inits));
    };
}

auto MakeConv3dI8(int64_t D, int64_t H, int64_t W, int64_t IC, int64_t OC, int64_t K) {
    return [=]() {
        const int64_t pad = K / 2;
        GraphBuilder  b("conv3d_i8");
        TensorMap     inputs, inits;
        b.AddInput("xq", { 1, D, H, W, IC }, core::dtype::kInt8);
        b.AddInitializer("xs", {}, core::dtype::kFloat32);
        b.AddInitializer("xz", {}, core::dtype::kInt8);
        b.AddInitializer("wq", { OC, IC, K, K, K }, core::dtype::kInt8);
        b.AddInitializer("ws", {}, core::dtype::kFloat32);
        b.AddInitializer("wz", {}, core::dtype::kInt8);
        b.AddInitializer("ys", {}, core::dtype::kFloat32);
        b.AddInitializer("yz", {}, core::dtype::kInt8);
        b.AddTensor("x", { 1, D, H, W, IC }, core::dtype::kFloat32);
        b.AddTensor("w", { OC, IC, K, K, K }, core::dtype::kFloat32);
        b.AddTensor("y", { 1, D, H, W, OC }, core::dtype::kFloat32);
        b.AddOutput("yq", { 1, D, H, W, OC }, core::dtype::kInt8);
        b.AddNode("dqx", "DequantizeLinear", { "xq", "xs", "xz" }, { "x" });
        b.AddNode("dqw", "DequantizeLinear", { "wq", "ws", "wz" }, { "w" });
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ K, K, K });
        conv.AddAttribute("pads", Dims{ pad, pad, pad, pad, pad, pad });
        b.AddNode("qy", "QuantizeLinear", { "y", "ys", "yz" }, { "yq" });
        inputs.emplace("xq", FillPattern<int8_t>(core::dtype::kInt8, { 1, D, H, W, IC }, 1.0, 15, 7, 19));
        inits.emplace("xs", MakeScalarF32(0.05f));
        inits.emplace("xz", MakeScalarI8(2));
        inits.emplace("wq", FillPattern<int8_t>(core::dtype::kInt8, { OC, IC, K, K, K }, 1.0, 13, 6, 20));
        inits.emplace("ws", MakeScalarF32(0.04f));
        inits.emplace("wz", MakeScalarI8(0));
        inits.emplace("ys", MakeScalarF32(0.5f));
        inits.emplace("yz", MakeScalarI8(-4));
        return std::make_tuple(b.Build(), std::move(inputs), std::move(inits));
    };
}

}  // namespace

int main(int argc, char ** argv) {
    int64_t threads = 8;
    int     warmup  = 3;
    int     iters   = 15;
    if (argc >= 2) {
        threads = std::max<int64_t>(1, std::atoi(argv[1]));
    }
    if (argc >= 3) {
        iters = std::max<int>(3, std::atoi(argv[2]));
    }
    const auto info = spert::backend_info();
    std::printf(
        "=== Dense K-Blocking / Split-K Paired Benchmark (threads=%ld, arch_id=%d, tcm=%zu KiB, iters=%d) ===\n",
        static_cast<long>(threads), static_cast<int>(info.core_arch_id),
        static_cast<size_t>(info.shared_mem_size / 1024), iters);

    // 1. Constant MatMul FP16 (SeqK, SplitK, 8 KiB aliasing, & normal-K regression guard)
    RunPairedBench("ConstMM F16 M256 N256 K256 (Reg)", threads, 2.0 * 256 * 256 * 256, core::dtype::kFloat16, warmup,
                   iters, MakeConstGemmF16(256, 256, 256));
    RunPairedBench("ConstMM F16 M128 N896 K896 (Reg)", threads, 2.0 * 128 * 896 * 896, core::dtype::kFloat16, warmup,
                   iters, MakeConstGemmF16(128, 896, 896));
    RunPairedBench("ConstMM F16 M256 N1024 K4096", threads, 2.0 * 256 * 1024 * 4096, core::dtype::kFloat16, warmup,
                   iters, MakeConstGemmF16(256, 1024, 4096));
    RunPairedBench("ConstMM F16 M128 N1024 K8192", threads, 2.0 * 128 * 1024 * 8192, core::dtype::kFloat16, warmup,
                   iters, MakeConstGemmF16(128, 1024, 8192));
    RunPairedBench("ConstMM F16 M16 N256 K4096", threads, 2.0 * 16 * 256 * 4096, core::dtype::kFloat16, warmup, iters,
                   MakeConstGemmF16(16, 256, 4096));
    RunPairedBench("ConstMM F16 M16 N64 K4096", threads, 2.0 * 16 * 64 * 4096, core::dtype::kFloat16, warmup, iters,
                   MakeConstGemmF16(16, 64, 4096));
    RunPairedBench("ConstMM F16 M64 N128 K8192", threads, 2.0 * 64 * 128 * 8192, core::dtype::kFloat16, warmup, iters,
                   MakeConstGemmF16(64, 128, 8192));

    // 2. Constant MatMul INT8
    RunPairedBench("ConstMM I8 M256 N1024 K4096", threads, 2.0 * 256 * 1024 * 4096, core::dtype::kInt8, warmup, iters,
                   MakeConstGemmI8(256, 1024, 4096));
    RunPairedBench("ConstMM I8 M16 N64 K8192", threads, 2.0 * 16 * 64 * 8192, core::dtype::kInt8, warmup, iters,
                   MakeConstGemmI8(16, 64, 8192));

    // 3. Runtime MatMul FP16
    RunPairedBench("RuntimeMM F16 M128 N256 K4096", threads, 2.0 * 128 * 256 * 4096, core::dtype::kFloat16, warmup,
                   iters, MakeRuntimeMatMulF16(128, 256, 4096));
    RunPairedBench("RuntimeMM F16 M16 N64 K4096", threads, 2.0 * 16 * 64 * 4096, core::dtype::kFloat16, warmup, iters,
                   MakeRuntimeMatMulF16(16, 64, 4096));

    // 4. DirectConv2D 3x3 s1 (FP16 & INT8: SeqIC, SplitIC, & 56x56 None retention)
    RunPairedBench("Conv3x3 F16 56x56 IC256 OC256(Reg)", threads, 2.0 * 56 * 56 * 256 * 256 * 9, core::dtype::kFloat16,
                   warmup, iters, MakeConvF16(56, 56, 256, 256, 3, 1));
    RunPairedBench("Conv3x3 F16 14x14 IC1024 OC512", threads, 2.0 * 14 * 14 * 1024 * 512 * 9, core::dtype::kFloat16,
                   warmup, iters, MakeConvF16(14, 14, 1024, 512, 3, 1));
    RunPairedBench("Conv3x3 F16 7x7 IC2048 OC512", threads, 2.0 * 7 * 7 * 2048 * 512 * 9, core::dtype::kFloat16, warmup,
                   iters, MakeConvF16(7, 7, 2048, 512, 3, 1));
    RunPairedBench("Conv3x3 F16 7x7 IC1024 OC64", threads, 2.0 * 7 * 7 * 1024 * 64 * 9, core::dtype::kFloat16, warmup,
                   iters, MakeConvF16(7, 7, 1024, 64, 3, 1));
    RunPairedBench("Conv3x3 I8 14x14 IC1024 OC512", threads, 2.0 * 14 * 14 * 1024 * 512 * 9, core::dtype::kInt8, warmup,
                   iters, MakeConvI8(14, 14, 1024, 512, 3, 1));
    RunPairedBench("Conv3x3 I8 7x7 IC2048 OC64", threads, 2.0 * 7 * 7 * 2048 * 64 * 9, core::dtype::kInt8, warmup,
                   iters, MakeConvI8(7, 7, 2048, 64, 3, 1));

    // 5. Conv-MMT4D: 1x1 large IC + Fused 2D K-Slice (dilated 3x3 & 5x5)
    RunPairedBench("Conv1x1 F16 14x14 IC2048 OC512", threads, 2.0 * 14 * 14 * 2048 * 512, core::dtype::kFloat16, warmup,
                   iters, MakeConvF16(14, 14, 2048, 512, 1, 1));
    RunPairedBench("Conv1x1 F16 4x4 IC4096 OC64", threads, 2.0 * 4 * 4 * 4096 * 64, core::dtype::kFloat16, warmup,
                   iters, MakeConvF16(4, 4, 4096, 64, 1, 1));
    RunPairedBench("Conv3x3d2 F16 14x14 IC256 OC256", threads, 2.0 * 14 * 14 * 256 * 256 * 9, core::dtype::kFloat16,
                   warmup, iters, MakeConvF16(14, 14, 256, 256, 3, 2));
    RunPairedBench("Conv3x3d2 F16 14x14 IC512 OC256", threads, 2.0 * 14 * 14 * 512 * 256 * 9, core::dtype::kFloat16,
                   warmup, iters, MakeConvF16(14, 14, 512, 256, 3, 2));
    RunPairedBench("Conv3x3d2 F16 4x4 IC512 OC64", threads, 2.0 * 4 * 4 * 512 * 64 * 9, core::dtype::kFloat16, warmup,
                   iters, MakeConvF16(4, 4, 512, 64, 3, 2));
    RunPairedBench("Conv5x5 F16 14x14 IC256 OC256", threads, 2.0 * 14 * 14 * 256 * 256 * 25, core::dtype::kFloat16,
                   warmup, iters, MakeConvF16(14, 14, 256, 256, 5, 1));
    RunPairedBench("Conv3x3d2 I8 14x14 IC512 OC256", threads, 2.0 * 14 * 14 * 512 * 256 * 9, core::dtype::kInt8, warmup,
                   iters, MakeConvI8(14, 14, 512, 256, 3, 2));

    // 6. Tiled Double-Buffered Split-K A/B Experiment (Base vs Single-Shot/SeqK vs Tiled Double-Buffered Split-K)
    std::printf("\n--- Tiled Double-Buffered Split-K Experiment ---\n");
    RunTiledSplitKExperiment("ConstMM F16 M48 N992 K8192", threads, 2.0 * 48 * 992 * 8192, core::dtype::kFloat16,
                             warmup, iters, MakeConstGemmF16(48, 992, 8192));
    RunTiledSplitKExperiment("ConstMM F16 M48 N1504 K8192", threads, 2.0 * 48 * 1504 * 8192, core::dtype::kFloat16,
                             warmup, iters, MakeConstGemmF16(48, 1504, 8192));
    RunTiledSplitKExperiment("ConstMM F16 M48 N2976 K16384", threads, 2.0 * 48 * 2976 * 16384, core::dtype::kFloat16,
                             warmup, iters, MakeConstGemmF16(48, 2976, 16384));
    RunTiledSplitKExperiment("ConstMM F16 M32 N1504 K8192", threads, 2.0 * 32 * 1504 * 8192, core::dtype::kFloat16,
                             warmup, iters, MakeConstGemmF16(32, 1504, 8192));
    RunTiledSplitKExperiment("ConstMM F16 M16 N2048 K16384", threads, 2.0 * 16 * 2048 * 16384, core::dtype::kFloat16,
                             warmup, iters, MakeConstGemmF16(16, 2048, 16384));
    RunTiledSplitKExperiment("ConstMM F16 M112 N480 K8192", threads, 2.0 * 112 * 480 * 8192, core::dtype::kFloat16,
                             warmup, iters, MakeConstGemmF16(112, 480, 8192));
    RunTiledSplitKExperiment("ConstMM F16 M112 N992 K8192", threads, 2.0 * 112 * 992 * 8192, core::dtype::kFloat16,
                             warmup, iters, MakeConstGemmF16(112, 992, 8192));
    RunTiledSplitKExperiment("ConstMM F16 M112 N1248 K16384", threads, 2.0 * 112 * 1248 * 16384, core::dtype::kFloat16,
                             warmup, iters, MakeConstGemmF16(112, 1248, 16384));
    RunTiledSplitKExperiment("ConstMM F16 M16 N1024 K8192", threads, 2.0 * 16 * 1024 * 8192, core::dtype::kFloat16,
                             warmup, iters, MakeConstGemmF16(16, 1024, 8192));
    RunTiledSplitKExperiment("ConstMM I8 M48 N992 K16384", threads, 2.0 * 48 * 992 * 16384, core::dtype::kInt8, warmup,
                             iters, MakeConstGemmI8(48, 992, 16384));
    RunTiledSplitKExperiment("ConstMM I8 M24 N992 K8192", threads, 2.0 * 24 * 992 * 8192, core::dtype::kInt8, warmup,
                             iters, MakeConstGemmI8(24, 992, 8192));
    RunTiledSplitKExperiment("ConstMM I8 M24 N1504 K8192", threads, 2.0 * 24 * 1504 * 8192, core::dtype::kInt8, warmup,
                             iters, MakeConstGemmI8(24, 1504, 8192));
    RunTiledSplitKExperiment("RuntimeMM F16 M48 N992 K8192", threads, 2.0 * 48 * 992 * 8192, core::dtype::kFloat16,
                             warmup, iters, MakeRuntimeMatMulF16(48, 992, 8192));

    // 7. 1D Conv (MMT4D FP32/FP16/INT8 + DirectConv1D 1x{3,5,7,11} INT8) & 3D Conv (MMT4D FP16/INT8)
    std::printf("\n--- 1D Conv (MMT4D & Direct) & 3D Conv (MMT4D) ---\n");
    RunPairedBench("Conv1D F32 W256 IC512 OC256 k3", threads, 2.0 * 256 * 512 * 256 * 3, core::dtype::kFloat32, warmup,
                   iters, MakeConv1dFloat<float>(core::dtype::kFloat32, 256, 512, 256, 3, 1));
    RunPairedBench("Conv1D F16 W256 IC1024 OC512 k5", threads, 2.0 * 256 * 1024 * 512 * 5, core::dtype::kFloat16,
                   warmup, iters, MakeConv1dFloat<_spe_fp16_>(core::dtype::kFloat16, 256, 1024, 512, 5, 1));
    RunPairedBench("Conv1D F16 W128 IC512 OC256 k7", threads, 2.0 * 128 * 512 * 256 * 7, core::dtype::kFloat16, warmup,
                   iters, MakeConv1dFloat<_spe_fp16_>(core::dtype::kFloat16, 128, 512, 256, 7, 1));
    RunPairedBench("Conv1D I8 W256 IC1024 OC512 k3s1", threads, 2.0 * 256 * 1024 * 512 * 3, core::dtype::kInt8, warmup,
                   iters, MakeConv1dI8(256, 1024, 512, 3, 1, 1));
    RunPairedBench("Conv1D I8 W256 IC1024 OC512 k5s1", threads, 2.0 * 256 * 1024 * 512 * 5, core::dtype::kInt8, warmup,
                   iters, MakeConv1dI8(256, 1024, 512, 5, 1, 1));
    RunPairedBench("Conv1D I8 W128 IC1024 OC256 k7s1", threads, 2.0 * 128 * 1024 * 256 * 7, core::dtype::kInt8, warmup,
                   iters, MakeConv1dI8(128, 1024, 256, 7, 1, 1));
    RunPairedBench("Conv1D I8 W128 IC1024 OC256 k11s1", threads, 2.0 * 128 * 1024 * 256 * 11, core::dtype::kInt8,
                   warmup, iters, MakeConv1dI8(128, 1024, 256, 11, 1, 1));
    RunPairedBench("Conv1D I8 W128 IC2048 OC256 k7s1", threads, 2.0 * 128 * 2048 * 256 * 7, core::dtype::kInt8, warmup,
                   iters, MakeConv1dI8(128, 2048, 256, 7, 1, 1));
    RunPairedBench("Conv1D I8 W128 IC2048 OC256 k11s1", threads, 2.0 * 128 * 2048 * 256 * 11, core::dtype::kInt8,
                   warmup, iters, MakeConv1dI8(128, 2048, 256, 11, 1, 1));
    RunPairedBench("Conv1D I8 W64 IC2048 OC64 k5s1", threads, 2.0 * 64 * 2048 * 64 * 5, core::dtype::kInt8, warmup,
                   iters, MakeConv1dI8(64, 2048, 64, 5, 1, 1));
    RunPairedBench("Conv1D I8 W256 IC1024 OC256 k3s2", threads, 2.0 * 128 * 1024 * 256 * 3, core::dtype::kInt8, warmup,
                   iters, MakeConv1dI8(256, 1024, 256, 3, 2, 1));
    RunPairedBench("Conv3D F16 4x8x8 IC192 OC128 k3", threads, 2.0 * 256 * 192 * 128 * 27, core::dtype::kFloat16,
                   warmup, iters, MakeConv3dF16(4, 8, 8, 192, 128, 3));
    RunPairedBench("Conv3D F16 8x8x8 IC128 OC128 k3", threads, 2.0 * 512 * 128 * 128 * 27, core::dtype::kFloat16,
                   warmup, iters, MakeConv3dF16(8, 8, 8, 128, 128, 3));
    RunPairedBench("Conv3D I8 4x8x8 IC256 OC128 k3", threads, 2.0 * 256 * 256 * 128 * 27, core::dtype::kInt8, warmup,
                   iters, MakeConv3dI8(4, 8, 8, 256, 128, 3));
    RunPairedBench("Conv3D I8 8x8x8 IC128 OC128 k3", threads, 2.0 * 512 * 128 * 128 * 27, core::dtype::kInt8, warmup,
                   iters, MakeConv3dI8(8, 8, 8, 128, 128, 3));
    return g_accuracy_failures == 0 ? 0 : 1;
}
