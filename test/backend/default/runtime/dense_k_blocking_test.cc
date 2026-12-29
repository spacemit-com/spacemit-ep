// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "backend/default/operator_item.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/spine_executor_factory.h"
#include "core/core.h"
#include "operator_test_utils.h"
#include "spert.hpp"
#include "spert_arch_info.h"

namespace spacemit::test {
namespace {

using operator_impl::DenseScheduleDebugInfo;
using operator_impl::detail::DenseAnalysisOptions;
using operator_impl::detail::DenseKMode;
using operator_impl::detail::IsPackRowStrideAliasing;
using operator_impl::detail::MatMulTileAnalysis;
using operator_impl::detail::MatMulTileConfig;
using operator_impl::detail::PackAliasSafe;
using operator_impl::detail::PackAliasStageBytes;
using operator_impl::detail::PlaceDenseStorageWithAcc;
using operator_impl::detail::SetDenseKBlockingEnabledForTest;

struct ScopedKBlockingToggle {
    explicit ScopedKBlockingToggle(bool enabled) : prev_(operator_impl::detail::IsDenseKBlockingEnabled()) {
        SetDenseKBlockingEnabledForTest(enabled);
    }

    ~ScopedKBlockingToggle() { SetDenseKBlockingEnabledForTest(prev_); }

    bool prev_;
};

struct GraphRunOutput {
    TensorMap              outputs;
    DenseScheduleDebugInfo schedule;
    size_t                 workspace_bytes{ 0 };
    std::string            dispatch_name;
};

GraphRunOutput RunAndInspect(std::unique_ptr<framework::SpineGraph> graph,
                             const TensorMap &                      inputs,
                             const TensorMap &                      initializers,
                             int64_t                                workers,
                             std::string_view                       expected_dispatch,
                             int64_t                                dense_accuracy_level = 1) {
    for (const auto & [name, tensor] : initializers) {
        auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        data->set_name(name);
        const auto onnx_dtype = [&] {
            switch (core::DTypeKey(tensor.dtype)) {
                case core::DTypeKey(core::dtype::kFloat32):
                    return ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
                case core::DTypeKey(core::dtype::kFloat16):
                    return ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
                case core::DTypeKey(core::dtype::kInt8):
                    return ONNX_NAMESPACE::TensorProto_DataType_INT8;
                case core::DTypeKey(core::dtype::kInt32):
                    return ONNX_NAMESPACE::TensorProto_DataType_INT32;
                default:
                    SPINE_THROW_INVALID_ARGUMENT("unsupported initializer dtype");
            }
        }();
        data->set_data_type(onnx_dtype);
        for (auto dim : tensor.shape) {
            data->add_dims(dim);
        }
        data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
        graph->AddInitializerData(std::move(data), true);
    }

    backend::SpineExecutorConfiguration configuration;
    configuration.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
    configuration.runtime.num_threads               = workers;
    configuration.default_impl.dense_accuracy_level = dense_accuracy_level;
    const auto arch = SpineCoreArchID(spert::backend_info(configuration.runtime.backend_handle).core_arch_id);
    SpineCoreInfo::GetSpineCoreArchInfo(configuration.runtime.core_arch_info, arch);

    auto executor = backend::CreateSpineGraphExecutor(std::move(graph), configuration);
    executor->Compile();

    std::map<std::string, std::unique_ptr<framework::SpineGraphIOTensor>> input_views;
    std::vector<const DLTensor *>                                         bindings;
    for (const auto & name : executor->GetOrderedInputs()) {
        const auto it = inputs.find(name);
        if (it == inputs.end()) {
            bindings.push_back(nullptr);
            continue;
        }
        const auto & t = it->second;
        auto view      = std::make_unique<framework::SpineGraphIOTensor>(framework::SpineTensorInfo(t.dtype, t.shape),
                                                                         const_cast<uint8_t *>(t.bytes.data()));
        bindings.push_back(&view->View());
        input_views.emplace(name, std::move(view));
    }
    executor->BindInputs(bindings);
    executor->PrepareForRun();

    GraphRunOutput result;
    const auto *   composite = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(executor.get());
    bool           found     = false;
    for (size_t i = 0; i < composite->OperatorCount(); ++i) {
        const auto & op = composite->OperatorAt(i);
        if (op.DispatchName() == expected_dispatch) {
            found                  = true;
            result.dispatch_name   = op.DispatchName();
            result.workspace_bytes = op.WorkspaceBytes();
            if (const auto * disp = op.DebugDispatch()) {
                result.schedule = disp->DebugDenseSchedule();
            }
            break;
        }
    }
    SPINE_EXPECT(found, "did not find expected dispatch: {}", expected_dispatch);

    constexpr size_t                                            guard = 64;
    std::map<std::string, std::vector<uint8_t>>                 storage;
    std::vector<std::unique_ptr<framework::SpineGraphIOTensor>> output_views;
    std::vector<const DLTensor *>                               output_bindings;
    for (const auto & name : executor->GetOrderedOutputs()) {
        const auto info   = executor->GetOutputInfo(name);
        const auto bytes  = static_cast<size_t>(info.GetMemSize());
        auto &     buffer = storage[name];
        buffer.assign(guard + bytes + guard, 0xa5);
        auto view = std::make_unique<framework::SpineGraphIOTensor>(info, buffer.data() + guard);
        output_bindings.push_back(&view->View());
        output_views.push_back(std::move(view));
        result.outputs.emplace(name, Tensor{ info.dtype, info.shape, std::vector<uint8_t>(bytes) });
    }
    executor->BindOutputs(output_bindings);
    const auto status = executor->Predict();
    SPINE_EXPECT(status.ok(), "Predict failed: {}", status.message());
    for (auto & [name, tensor] : result.outputs) {
        const auto & buffer = storage.at(name);
        SPINE_EXPECT(std::all_of(buffer.begin(), buffer.begin() + guard, [](uint8_t x) { return x == 0xa5; }) &&
                         std::all_of(buffer.end() - guard, buffer.end(), [](uint8_t x) { return x == 0xa5; }),
                     "output wrote outside binding");
        std::copy_n(buffer.begin() + guard, tensor.bytes.size(), tensor.bytes.begin());
    }
    return result;
}

std::vector<double> DeterministicValues(size_t count, double scale, int mod, int bias, int seed = 1) {
    std::vector<double> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = static_cast<double>(static_cast<int>((i * 17 + seed * 31) % mod) - bias) * scale;
    }
    return out;
}

TEST(DenseKBlocking, RooflineSelectsNoneSeqKAndSplitKAcrossTargets) {
    namespace detail = operator_impl::detail;

    // 1. K3 A100 FP16 GEMM (384 KiB TCM, 8 threads, mb=16, nb=32, kb=8).
    auto analyze_k3_gemm = [](int64_t m, int64_t n, int64_t k, int64_t threads) {
        constexpr int64_t mb = 16, nb = 32, kb = 8;
        auto              a_sz = [=](int64_t mt, int64_t kt) {
            return detail::Align(mt * detail::CeilDivide(kt, kb) * kb * 2);
        };
        auto b_sz = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * detail::CeilDivide(kt, kb) * kb * 2);
        };
        auto meta = [=](int64_t, int64_t) {
            return detail::Align(n * 4);
        };

        DenseAnalysisOptions opts;
        opts.element_bytes           = 2;
        opts.allow_2d_grid           = true;
        opts.allow_shared_packed_a   = true;
        opts.allow_a_cache           = true;
        opts.allow_seq_k             = true;
        opts.allow_split_k           = true;
        opts.acc_tile_bytes          = 2048;
        opts.split_k_partials_budget = 4 * 1024 * 1024;
        opts.k_align                 = kb;
        MatMulTileAnalysis analysis(m, n, k, threads, a_sz, b_sz, 384 * 1024, SpineCoreArchID::CoreArchA100, meta, {},
                                    opts);
        MatMulTileConfig   cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
        analysis.BestTileConfig(cfg);
        return cfg;
    };

    // Normal K stays cleanly on None.
    const auto small_k = analyze_k3_gemm(256, 256, 256, 8);
    EXPECT_EQ(small_k.k_mode, DenseKMode::None);

    // Large K + Large M selects SeqK with k_tile < K.
    const auto large_k_large_m = analyze_k3_gemm(256, 1024, 4096, 8);
    EXPECT_EQ(large_k_large_m.k_mode, DenseKMode::SeqK);
    EXPECT_LT(large_k_large_m.k_tile, 4096);
    EXPECT_EQ(large_k_large_m.split_k, 1);

    // Large K + Small M & Small N selects SplitK (utilizing all cores).
    const auto large_k_small_mn = analyze_k3_gemm(16, 64, 4096, 8);
    EXPECT_EQ(large_k_small_mn.k_mode, DenseKMode::SplitK);
    EXPECT_GE(large_k_small_mn.split_k, 2);

    // Huge output matrix exceeds 4 MiB SplitK partial cap -> must stay SeqK, never SplitK.
    const auto huge_out = analyze_k3_gemm(1024, 1024, 4096, 8);
    EXPECT_EQ(huge_out.k_mode, DenseKMode::SeqK);

    // 2. K3 A100 DirectConv2D 3x3 s1 FP16 (512 KiB partial cap!).
    auto analyze_k3_direct = [](int64_t oh, int64_t ow, int64_t ic, int64_t oc, int64_t threads) {
        constexpr int64_t mb = 16, nb = 32, kb = 8;
        const int64_t     wt   = detail::CeilDivide(ow + 2, mb);
        auto              a_sz = [=](int64_t mt, int64_t kt) {
            const int64_t kc = detail::CeilDivide(kt, kb);
            return detail::Align((mt + 2) * wt * mb * kc * kb * 2) + 4096;
        };
        auto b_sz = [=](int64_t nt, int64_t kt) {
            const int64_t kc = detail::CeilDivide(kt, kb);
            return detail::Align(detail::CeilDivide(nt, nb) * nb * kc * kb * 9 * 2);
        };
        auto meta = [=](int64_t, int64_t) {
            return detail::Align(oc * 4);
        };

        DenseAnalysisOptions opts;
        opts.element_bytes           = 2;
        opts.ops_per_mnk             = 2.0 * static_cast<double>(ow) * 9.0;
        opts.b_reuse_per_m_block     = detail::CeilDivide(ow, mb);
        opts.allow_2d_grid           = true;
        opts.allow_a_cache           = true;
        opts.allow_seq_k             = true;
        opts.allow_split_k           = true;
        opts.acc_tile_bytes          = 2048;
        opts.acc_tiles_per_m_block   = detail::CeilDivide(ow, mb);
        opts.split_k_partials_budget = 512 * 1024;
        opts.k_align                 = kb;
        MatMulTileAnalysis analysis(oh, oc, ic, threads, a_sz, b_sz, 384 * 1024, SpineCoreArchID::CoreArchA100, meta,
                                    {}, opts);
        MatMulTileConfig   cfg{ 1, nb, kb, 1, 1, 1, DenseKMode::None, false };
        analysis.BestTileConfig(cfg);
        return cfg;
    };

    // 56x56 IC=256 fits TCM without IC slicing -> retains None!
    const auto conv_56 = analyze_k3_direct(56, 56, 256, 256, 8);
    EXPECT_EQ(conv_56.k_mode, DenseKMode::None);

    // 14x14 IC=1024 OC=512: 1 B panel = 576 KiB > 384 KiB TCM, and 2-split partials = 896 KiB > 512 KiB cap -> SeqIC!
    const auto conv_14 = analyze_k3_direct(14, 14, 1024, 512, 8);
    EXPECT_EQ(conv_14.k_mode, DenseKMode::SeqK);
    EXPECT_LT(conv_14.k_tile, 1024);

    // 7x7 IC=1024 OC=64 at t4 (intra-cluster barrier): small output + H=7 < 8 -> SplitIC!
    const auto conv_7_oc64_t4 = analyze_k3_direct(7, 7, 1024, 64, 4);
    EXPECT_EQ(conv_7_oc64_t4.k_mode, DenseKMode::SplitK);
    EXPECT_GE(conv_7_oc64_t4.split_k, 2);

    // 7x7 IC=2048 OC=64 at t8 (cross-cluster barrier): large IC amortizes 2-cluster sync -> SplitIC!
    const auto conv_7_oc64_t8 = analyze_k3_direct(7, 7, 2048, 64, 8);
    EXPECT_EQ(conv_7_oc64_t8.k_mode, DenseKMode::SplitK);
    EXPECT_GE(conv_7_oc64_t8.split_k, 2);

    // Regression guard (Bug 2): RepVGG 7x7 INT8 (IC=512, OC=512, t8) must NOT trigger cross-cluster SplitK.
    {
        constexpr int64_t mb = 16, nb = 32, kb = 16, ow = 7;
        const int64_t     wt   = detail::CeilDivide(ow + 2, mb);
        auto              a_sz = [=](int64_t mt, int64_t kt) {
            return detail::Align((mt + 2) * wt * mb * detail::CeilDivide(kt, kb) * kb) + 4096;
        };
        auto b_sz = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * detail::CeilDivide(kt, kb) * kb * 9);
        };
        auto meta = [](int64_t, int64_t) {
            return detail::Align(512 * 12);
        };
        DenseAnalysisOptions opts;
        opts.element_bytes           = 1;
        opts.ops_per_mnk             = 2.0 * static_cast<double>(ow) * 9.0;
        opts.b_reuse_per_m_block     = detail::CeilDivide(ow, mb);
        opts.allow_seq_k             = true;
        opts.allow_split_k           = true;
        opts.acc_tile_bytes          = 2048;
        opts.acc_tiles_per_m_block   = detail::CeilDivide(ow, mb);
        opts.split_k_partials_budget = 512 * 1024;
        opts.k_align                 = kb;
        MatMulTileAnalysis analysis(7, 512, 512, 8, a_sz, b_sz, 384 * 1024, SpineCoreArchID::CoreArchA100, meta, {},
                                    opts);
        MatMulTileConfig   cfg{ 1, nb, kb, 1, 1, 1, DenseKMode::None, false };
        analysis.BestTileConfig(cfg);
        EXPECT_NE(cfg.k_mode, DenseKMode::SplitK);
    }

    // Regression guard (Bug 2): Inception-v3 1x1 INT8 (M=64, OC=320, K=2048, t8) must stay None.
    {
        constexpr int64_t mb = 16, nb = 32, kb = 16;
        auto              a_sz = [=](int64_t mt, int64_t kt) {
            return detail::Align(mt * detail::CeilDivide(kt, kb) * kb);
        };
        auto b_sz = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * detail::CeilDivide(kt, kb) * kb);
        };
        auto meta = [](int64_t, int64_t) {
            return detail::Align(320 * 12);
        };
        DenseAnalysisOptions opts;
        opts.element_bytes           = 1;
        opts.allow_2d_grid           = true;
        opts.allow_a_cache           = true;
        opts.allow_seq_k             = true;
        opts.allow_split_k           = true;
        opts.acc_tile_bytes          = 2048;
        opts.split_k_partials_budget = 4 * 1024 * 1024;
        opts.k_align                 = kb;
        MatMulTileAnalysis analysis(64, 320, 2048, 8, a_sz, b_sz, 384 * 1024, SpineCoreArchID::CoreArchA100, meta, {},
                                    opts);
        MatMulTileConfig   cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
        analysis.BestTileConfig(cfg);
        EXPECT_EQ(cfg.k_mode, DenseKMode::None);
    }

    // Regression guard (Bug 1): Inception-v3 1x7 FP16 with L2-resident OutLoop im2col stays None at t1.
    {
        constexpr int64_t mb = 16, nb = 32, kb = 8;
        auto              a_sz = [=](int64_t mt, int64_t kt) {
            return detail::Align(mt * detail::CeilDivide(kt, kb) * kb * 2);
        };
        auto b_sz = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * detail::CeilDivide(kt, kb) * kb * 2);
        };
        auto meta = [](int64_t, int64_t) {
            return detail::Align(192 * 4);
        };
        DenseAnalysisOptions opts;
        opts.element_bytes           = 2;
        opts.with_im2col             = true;
        opts.fused_im2col_kslice     = true;
        opts.allow_2d_grid           = true;
        opts.allow_a_cache           = true;
        opts.allow_seq_k             = true;
        opts.allow_split_k           = false;
        opts.acc_tile_bytes          = 2048;
        opts.split_k_partials_budget = 4 * 1024 * 1024;
        opts.k_align                 = kb;
        MatMulTileAnalysis analysis(289, 192, 1344, 1, a_sz, b_sz, 384 * 1024, SpineCoreArchID::CoreArchA100, meta, {},
                                    opts);
        MatMulTileConfig   cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
        analysis.BestTileConfig(cfg);
        EXPECT_EQ(cfg.k_mode, DenseKMode::None);
    }

    // Unified K1 A60 (128 KiB TCM, 4 cores, IME1 m8n16k8, acc_tile_bytes=512):
    // MMT4D INT8 selects None for small K, SeqK for large K/M, SplitK for large K + tiny M/N;
    // DirectConv 3x3 s1 INT8 selects SeqIC when B overflows 128 KiB TCM.
    {
        constexpr int64_t mb = 8, nb = 16, kb = 8;
        auto              a_sz = [=](int64_t mt, int64_t kt) {
            return detail::Align(mt * detail::CeilDivide(kt, kb) * kb);
        };
        auto b_sz = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * detail::CeilDivide(kt, kb) * kb);
        };
        auto meta = [](int64_t, int64_t) {
            return detail::Align(256 * 12);
        };
        auto run_k1_mm = [&](int64_t m, int64_t n, int64_t k) {
            DenseAnalysisOptions opts;
            opts.element_bytes           = 1;
            opts.allow_2d_grid           = true;
            opts.allow_a_cache           = true;
            opts.allow_seq_k             = true;
            opts.allow_split_k           = true;
            opts.acc_tile_bytes          = 512;
            opts.split_k_partials_budget = 4 * 1024 * 1024;
            opts.k_align                 = kb;
            MatMulTileAnalysis analysis(m, n, k, 4, a_sz, b_sz, 128 * 1024, SpineCoreArchID::CoreArchA60, meta, {},
                                        opts);
            MatMulTileConfig   cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
            analysis.BestTileConfig(cfg);
            return cfg;
        };
        EXPECT_EQ(run_k1_mm(64, 128, 256).k_mode, DenseKMode::None);
        const auto k1_seq = run_k1_mm(128, 256, 8192);
        EXPECT_EQ(k1_seq.k_mode, DenseKMode::SeqK);
        EXPECT_LT(k1_seq.k_tile, 8192);
        const auto k1_split = run_k1_mm(8, 16, 4096);
        EXPECT_EQ(k1_split.k_mode, DenseKMode::SplitK);
        EXPECT_GE(k1_split.split_k, 2);

        // K1 A60 DirectConv 3x3 s1 INT8 (14x14, IC=1024, OC=256): b_panel = 144 KiB > 128 KiB TCM -> SeqIC!
        const int64_t wt    = detail::CeilDivide(14 + 2, mb);
        auto          da_sz = [=](int64_t mt, int64_t kt) {
            return detail::Align((mt + 2) * wt * mb * detail::CeilDivide(kt, kb) * kb) + 4096;
        };
        auto db_sz = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * detail::CeilDivide(kt, kb) * kb * 9);
        };
        DenseAnalysisOptions dopts;
        dopts.element_bytes           = 1;
        dopts.ops_per_mnk             = 2.0 * 14.0 * 9.0;
        dopts.b_reuse_per_m_block     = detail::CeilDivide(14, mb);
        dopts.allow_seq_k             = true;
        dopts.allow_split_k           = true;
        dopts.acc_tile_bytes          = 512;
        dopts.acc_tiles_per_m_block   = detail::CeilDivide(14, mb);
        dopts.split_k_partials_budget = 512 * 1024;
        dopts.k_align                 = kb;
        MatMulTileAnalysis d_analysis(14, 256, 1024, 4, da_sz, db_sz, 128 * 1024, SpineCoreArchID::CoreArchA60, meta,
                                      {}, dopts);
        MatMulTileConfig   d_cfg{ 1, nb, kb, 1, 1, 1, DenseKMode::None, false };
        d_analysis.BestTileConfig(d_cfg);
        EXPECT_EQ(d_cfg.k_mode, DenseKMode::SeqK);
        EXPECT_LT(d_cfg.k_tile, 1024);

        // Regression guards (K1 RVV FP16):
        // - ViT-B/16 FFN (197x768x3072, non-im2col) stays None at both t1 and t4 (avoids strided A repack overhead).
        // - RepVGG 3x3s1 (196x192x1728, fused im2col K-slice) selects SeqK (not SplitK) at t4.
        auto a_f16 = [=](int64_t mt, int64_t kt) {
            return detail::Align(mt * detail::CeilDivide(kt, kb) * kb * 2);
        };
        auto b_f16 = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * detail::CeilDivide(kt, kb) * kb * 2);
        };
        auto meta_f16 = [](int64_t, int64_t) {
            return detail::Align(768 * 4);
        };
        for (const int64_t th : { int64_t{ 1 }, int64_t{ 4 } }) {
            DenseAnalysisOptions vit_opts;
            vit_opts.element_bytes           = 2;
            vit_opts.allow_2d_grid           = true;
            vit_opts.allow_a_cache           = true;
            vit_opts.allow_shared_packed_a   = true;
            vit_opts.allow_seq_k             = true;
            vit_opts.allow_split_k           = true;
            vit_opts.acc_tile_bytes          = 512;
            vit_opts.split_k_partials_budget = 4 * 1024 * 1024;
            vit_opts.k_align                 = kb;
            MatMulTileAnalysis vit_an(197, 768, 3072, th, a_f16, b_f16, 128 * 1024, SpineCoreArchID::CoreArchA60,
                                      meta_f16, {}, vit_opts);
            MatMulTileConfig   vit_cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
            vit_an.BestTileConfig(vit_cfg);
            EXPECT_EQ(vit_cfg.k_mode, DenseKMode::None);
        }
        {
            DenseAnalysisOptions rep_opts;
            rep_opts.element_bytes           = 2;
            rep_opts.with_im2col             = true;
            rep_opts.fused_im2col_kslice     = true;
            rep_opts.allow_2d_grid           = true;
            rep_opts.allow_a_cache           = true;
            rep_opts.allow_seq_k             = true;
            rep_opts.allow_split_k           = true;
            rep_opts.acc_tile_bytes          = 512;
            rep_opts.split_k_partials_budget = 4 * 1024 * 1024;
            rep_opts.k_align                 = kb;
            MatMulTileAnalysis rep_an(196, 192, 1728, 4, a_f16, b_f16, 128 * 1024, SpineCoreArchID::CoreArchA60,
                                      meta_f16, {}, rep_opts);
            MatMulTileConfig   rep_cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
            rep_an.BestTileConfig(rep_cfg);
            EXPECT_EQ(rep_cfg.k_mode, DenseKMode::SeqK);
        }
    }

    // Regression guards (K3 A100 FP16):
    // - EfficientNetV2-S SE (M=1, N=64, K=1536, t4) stays None (2-phase SplitK barrier > op latency).
    // - YOLOv6s 3x3s1 DirectConv (20x20, IC=512, OC=512, t8) selects SeqK with full-TCM kt <= 64.
    {
        constexpr int64_t mb = 16, nb = 32, kb = 8;
        auto              a_f16 = [=](int64_t mt, int64_t kt) {
            return detail::Align(mt * detail::CeilDivide(kt, kb) * kb * 2);
        };
        auto b_f16 = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * detail::CeilDivide(kt, kb) * kb * 2);
        };
        DenseAnalysisOptions se_opts;
        se_opts.element_bytes           = 2;
        se_opts.allow_2d_grid           = true;
        se_opts.allow_a_cache           = true;
        se_opts.allow_shared_packed_a   = true;
        se_opts.allow_seq_k             = true;
        se_opts.allow_split_k           = true;
        se_opts.acc_tile_bytes          = 2048;
        se_opts.split_k_partials_budget = 4 * 1024 * 1024;
        se_opts.k_align                 = kb;
        MatMulTileAnalysis se_an(
            1, 64, 1536, 4, a_f16, b_f16, 384 * 1024, SpineCoreArchID::CoreArchA100,
            [](int64_t, int64_t) { return int64_t{ 0 }; }, {}, se_opts);
        MatMulTileConfig se_cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
        se_an.BestTileConfig(se_cfg);
        EXPECT_EQ(se_cfg.k_mode, DenseKMode::None);

        const auto yolo_direct = analyze_k3_direct(20, 20, 512, 512, 8);
        EXPECT_EQ(yolo_direct.k_mode, DenseKMode::SeqK);
        EXPECT_LE(yolo_direct.k_tile, 64);
    }

    // 3. P0-8 / P0-9: Non-hardware-TCM target (K3 X100) never copies B into cacheable scratch
    // (b_offset == -1), and shrunk TCM cleanly falls back to DDR (-1) without overlap.
    const auto x100_place =
        PlaceDenseStorageWithAcc(32 * 1024, 64 * 1024, 8 * 1024, 4096, 384 * 1024, SpineCoreArchID::CoreArchX100);
    EXPECT_FALSE(x100_place.has_hardware_tcm);
    EXPECT_EQ(x100_place.b_offset, -1);
    EXPECT_GE(x100_place.a_offset, 0);
    EXPECT_GE(x100_place.acc_offset, x100_place.a_offset + 32 * 1024);

    // P0-8: Zero/tiny/partial TCM capacity gracefully falls back to DDR without overlap.
    const auto zero_place =
        PlaceDenseStorageWithAcc(32 * 1024, 32 * 1024, 8 * 1024, 4096, 0, SpineCoreArchID::CoreArchA100);
    EXPECT_EQ(zero_place.a_offset, -1);
    EXPECT_EQ(zero_place.b_offset, -1);
    EXPECT_EQ(zero_place.acc_offset, -1);

    const auto tight_place =
        PlaceDenseStorageWithAcc(32 * 1024, 64 * 1024, 8 * 1024, 4096, 48 * 1024, SpineCoreArchID::CoreArchA100);
    EXPECT_GE(tight_place.a_offset, 0);
    EXPECT_EQ(tight_place.b_offset, -1);
    EXPECT_GE(tight_place.acc_offset, tight_place.a_offset + 32 * 1024);
    EXPECT_LE(tight_place.acc_offset + 8 * 1024, tight_place.data_capacity);
    EXPECT_EQ(tight_place.a_offset % 64, 0);
    EXPECT_EQ(tight_place.acc_offset % 64, 0);

    // K3 X100 small-M/N FP32 picks SplitK to activate all 4 cores.
    {
        constexpr int64_t mb = 8, nb = 16, kb = 8;
        auto              a_sz = [=](int64_t mt, int64_t kt) {
            return detail::Align(mt * kt * 4);
        };
        auto b_sz = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * kt * 4);
        };
        auto meta = [](int64_t, int64_t) {
            return int64_t{ 2048 };
        };

        DenseAnalysisOptions opts;
        opts.element_bytes           = 4;
        opts.allow_2d_grid           = true;
        opts.allow_seq_k             = true;
        opts.allow_split_k           = true;
        opts.acc_tile_bytes          = mb * nb * 4;
        opts.split_k_partials_budget = 4 * 1024 * 1024;
        opts.k_align                 = kb;
        MatMulTileAnalysis analysis(8, 16, 4096, 4, a_sz, b_sz, 384 * 1024, SpineCoreArchID::CoreArchX100, meta, {},
                                    opts);
        MatMulTileConfig   cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
        analysis.BestTileConfig(cfg);
        EXPECT_EQ(cfg.k_mode, DenseKMode::SplitK);
        EXPECT_GE(cfg.split_k, 2);
    }

    // K3 X100 large-K INT8 (120 GOPS/core) selects SeqK to stay inside 64 KiB L1D.
    {
        constexpr int64_t mb = 8, nb = 16, kb = 8;
        auto              a_sz = [=](int64_t mt, int64_t kt) {
            return detail::Align(mt * kt);
        };
        auto b_sz = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * kt);
        };
        auto meta = [](int64_t, int64_t) {
            return int64_t{ 2048 };
        };

        DenseAnalysisOptions opts;
        opts.element_bytes           = 1;
        opts.allow_2d_grid           = true;
        opts.allow_seq_k             = true;
        opts.allow_split_k           = true;
        opts.acc_tile_bytes          = mb * nb * 4;
        opts.split_k_partials_budget = 4 * 1024 * 1024;
        opts.k_align                 = kb;
        MatMulTileAnalysis analysis(64, 512, 8192, 4, a_sz, b_sz, 384 * 1024, SpineCoreArchID::CoreArchX100, meta, {},
                                    opts);
        MatMulTileConfig   cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
        analysis.BestTileConfig(cfg);
        EXPECT_EQ(cfg.k_mode, DenseKMode::SeqK);
        EXPECT_LT(cfg.k_tile, 8192);
    }

    // K1 X60 (no hardware TCM, 32 KiB L1D, 512 KiB L2, 6 GB/s DDR) selects SeqK on large-K FP32.
    {
        constexpr int64_t mb = 8, nb = 16, kb = 8;
        auto              a_sz = [=](int64_t mt, int64_t kt) {
            return detail::Align(mt * kt * 4);
        };
        auto b_sz = [=](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, nb) * nb * kt * 4);
        };
        auto meta = [](int64_t, int64_t) {
            return int64_t{ 2048 };
        };

        DenseAnalysisOptions opts;
        opts.element_bytes           = 4;
        opts.allow_2d_grid           = true;
        opts.allow_seq_k             = true;
        opts.allow_split_k           = true;
        opts.acc_tile_bytes          = mb * nb * 4;
        opts.split_k_partials_budget = 4 * 1024 * 1024;
        opts.k_align                 = kb;
        MatMulTileAnalysis analysis(64, 256, 4096, 4, a_sz, b_sz, 0, SpineCoreArchID::CoreArchX60, meta, {}, opts);
        MatMulTileConfig   cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
        analysis.BestTileConfig(cfg);
        EXPECT_EQ(cfg.k_mode, DenseKMode::SeqK);
        EXPECT_LT(cfg.k_tile, 4096);
    }
}

TEST(DenseKBlocking, PackAliasSafeMatchesRawPackOn8KiBAliasingStride) {
    // Verify arch/stride/row predicate.
    EXPECT_TRUE(IsPackRowStrideAliasing(8192, 2, 16, 16, 2, SpineCoreArchID::CoreArchA100));
    EXPECT_TRUE(IsPackRowStrideAliasing(16384, 1, 19, 16, 1, SpineCoreArchID::CoreArchA200));
    EXPECT_FALSE(IsPackRowStrideAliasing(8192, 2, 8, 16, 2, SpineCoreArchID::CoreArchA100));
    EXPECT_FALSE(IsPackRowStrideAliasing(8192, 2, 16, 8, 2, SpineCoreArchID::CoreArchA100));
    EXPECT_FALSE(IsPackRowStrideAliasing(8128, 2, 16, 16, 2, SpineCoreArchID::CoreArchA100));
    EXPECT_FALSE(IsPackRowStrideAliasing(8192, 2, 16, 16, 2, SpineCoreArchID::CoreArchX100));

    // Bit-exact verification against raw spe_pack on FP16 K=4096 (stride=8192 B) with tail rows (M=19).
    constexpr int64_t M = 19, K = 4096, mb = 16, kb = 8;
    const int64_t     mc = (M + mb - 1) / mb;
    const int64_t     kc = K / kb;

    std::vector<_spe_fp16_> src(M * K);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<_spe_fp16_>(static_cast<float>(static_cast<int>(i * 13 % 29) - 14) * 0.25f);
    }
    std::vector<_spe_fp16_> pad(K, static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_> raw_dst(mc * kc * mb * kb, static_cast<_spe_fp16_>(1.0f));
    std::vector<_spe_fp16_> safe_dst(mc * kc * mb * kb, static_cast<_spe_fp16_>(2.0f));
    std::vector<_spe_fp16_> fallback_dst(mc * kc * mb * kb, static_cast<_spe_fp16_>(3.0f));

    auto pack = mlir::speir::spekernel::get_spe_pack_function_v2(
        0, operator_impl::detail::PackTileLayout(core::dtype::kFloat16, mb, kb));
    ASSERT_TRUE(static_cast<bool>(pack));

    constexpr size_t guard       = 64;
    const size_t     stage_bytes = static_cast<size_t>(PackAliasStageBytes(mb, true));
    ASSERT_GT(stage_bytes, 0u);
    std::vector<uint8_t> stage_buf(guard + stage_bytes + guard, 0xa5);

    const int64_t a_block = mb * kb * 2;
    const int64_t a_row   = kc * a_block;
    pack(src.data(), 0, { K * 2, 2 }, raw_dst.data(), 0, { a_row, a_block }, { M, K }, { mc, kc, mb, kb }, pad.data());
    PackAliasSafe(pack, src.data(), 0, K * 2, 2, safe_dst.data(), 0, a_row, a_block, M, K, mb, kb, 2, pad.data(),
                  SpineCoreArchID::CoreArchA100, stage_buf.data() + guard, stage_bytes);
    EXPECT_TRUE(std::all_of(stage_buf.begin(), stage_buf.begin() + guard, [](uint8_t x) { return x == 0xa5; }));
    EXPECT_TRUE(std::all_of(stage_buf.end() - guard, stage_buf.end(), [](uint8_t x) { return x == 0xa5; }));
    EXPECT_EQ(std::memcmp(raw_dst.data(), safe_dst.data(), raw_dst.size() * 2), 0);

    // Passing null scratch cleanly falls back to direct pack without touching any stack buffer.
    PackAliasSafe(pack, src.data(), 0, K * 2, 2, fallback_dst.data(), 0, a_row, a_block, M, K, mb, kb, 2, pad.data(),
                  SpineCoreArchID::CoreArchA100, nullptr, 0);
    EXPECT_EQ(std::memcmp(raw_dst.data(), fallback_dst.data(), raw_dst.size() * 2), 0);

    // Second branch: mb=32 (runtime RHS nb=32, 576 B staging row-stride, PackAliasStageBytes==18432),
    // with K-tail (cols not a multiple of kb) and non-zero padding for both FP16 (kb=8) and INT8 (kb=16).
    {
        constexpr int64_t       N = 37, stride_elems = 4096, cols = 4091, nb32 = 32, kb8 = 8;
        const int64_t           nc32 = (N + nb32 - 1) / nb32;
        const int64_t           kc8  = (cols + kb8 - 1) / kb8;
        std::vector<_spe_fp16_> rsrc(N * stride_elems, static_cast<_spe_fp16_>(0.0f));
        for (int64_t r = 0; r < N; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                rsrc[r * stride_elems + c] =
                    static_cast<_spe_fp16_>(static_cast<float>(static_cast<int>((r * 31 + c * 13) % 29) - 14) * 0.25f);
            }
        }
        std::vector<_spe_fp16_> nz_pad(cols, static_cast<_spe_fp16_>(-3.5f));
        std::vector<_spe_fp16_> raw32(nc32 * kc8 * nb32 * kb8, static_cast<_spe_fp16_>(1.0f));
        std::vector<_spe_fp16_> safe32(nc32 * kc8 * nb32 * kb8, static_cast<_spe_fp16_>(2.0f));

        auto pack32 = mlir::speir::spekernel::get_spe_pack_function_v2(
            0, operator_impl::detail::PackTileLayout(core::dtype::kFloat16, nb32, kb8));
        ASSERT_TRUE(static_cast<bool>(pack32));

        const size_t st32_bytes = static_cast<size_t>(PackAliasStageBytes(nb32, true));
        EXPECT_EQ(st32_bytes, 18432u);
        std::vector<uint8_t> st32_buf(guard + st32_bytes + guard, 0xa5);

        const int64_t b_block = nb32 * kb8 * 2;
        const int64_t b_row   = kc8 * b_block;
        pack32(rsrc.data(), 0, { stride_elems * 2, 2 }, raw32.data(), 0, { b_row, b_block }, { N, cols },
               { nc32, kc8, nb32, kb8 }, nz_pad.data());
        PackAliasSafe(pack32, rsrc.data(), 0, stride_elems * 2, 2, safe32.data(), 0, b_row, b_block, N, cols, nb32, kb8,
                      2, nz_pad.data(), SpineCoreArchID::CoreArchA100, st32_buf.data() + guard, st32_bytes);
        EXPECT_TRUE(std::all_of(st32_buf.begin(), st32_buf.begin() + guard, [](uint8_t x) { return x == 0xa5; }));
        EXPECT_TRUE(std::all_of(st32_buf.end() - guard, st32_buf.end(), [](uint8_t x) { return x == 0xa5; }));
        EXPECT_EQ(std::memcmp(raw32.data(), safe32.data(), raw32.size() * 2), 0);
    }
    {
        constexpr int64_t   N = 37, stride_elems = 8192, cols = 8187, nb32 = 32, kb16 = 16;
        const int64_t       nc32 = (N + nb32 - 1) / nb32;
        const int64_t       kc16 = (cols + kb16 - 1) / kb16;
        std::vector<int8_t> rsrc(N * stride_elems, 0);
        for (int64_t r = 0; r < N; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                rsrc[r * stride_elems + c] = static_cast<int8_t>(static_cast<int>((r * 23 + c * 17) % 31) - 15);
            }
        }
        std::vector<int8_t> nz_pad(cols, -27);
        std::vector<int8_t> raw32(nc32 * kc16 * nb32 * kb16, 1);
        std::vector<int8_t> safe32(nc32 * kc16 * nb32 * kb16, 2);

        auto pack32 = mlir::speir::spekernel::get_spe_pack_function_v2(
            0, operator_impl::detail::PackTileLayout(core::dtype::kInt8, nb32, kb16));
        ASSERT_TRUE(static_cast<bool>(pack32));

        const size_t st32_bytes = static_cast<size_t>(PackAliasStageBytes(nb32, true));
        EXPECT_EQ(st32_bytes, 18432u);
        std::vector<uint8_t> st32_buf(guard + st32_bytes + guard, 0xa5);

        const int64_t b_block = nb32 * kb16;
        const int64_t b_row   = kc16 * b_block;
        pack32(rsrc.data(), 0, { stride_elems, 1 }, raw32.data(), 0, { b_row, b_block }, { N, cols },
               { nc32, kc16, nb32, kb16 }, nz_pad.data());
        PackAliasSafe(pack32, rsrc.data(), 0, stride_elems, 1, safe32.data(), 0, b_row, b_block, N, cols, nb32, kb16, 1,
                      nz_pad.data(), SpineCoreArchID::CoreArchA100, st32_buf.data() + guard, st32_bytes);
        EXPECT_TRUE(std::all_of(st32_buf.begin(), st32_buf.begin() + guard, [](uint8_t x) { return x == 0xa5; }));
        EXPECT_TRUE(std::all_of(st32_buf.end() - guard, st32_buf.end(), [](uint8_t x) { return x == 0xa5; }));
        EXPECT_EQ(raw32, safe32);
    }

    // End-to-end RuntimeMatMul RHS aliasing path (transB=true, RHS [37, 4096] FP16 -> 8192 B row stride).
    {
        using namespace core::dtype;
        constexpr int64_t M = 19, K_al = 4096, N_al = 37;
        auto              make_graph = [&]() {
            GraphBuilder b("rt_mm_rhs_alias");
            TensorMap    inits;
            b.AddInput("a", { M, K_al }, kFloat16);
            b.AddInput("b", { N_al, K_al }, kFloat16);
            b.AddTensor("bt", { K_al, N_al }, kFloat16);
            b.AddOutput("y", { M, N_al }, kFloat16);
            auto & tr = b.AddNode("tr", "Transpose", { "b" }, { "bt" });
            tr.AddAttribute("perm", Dims{ 1, 0 });
            b.AddNode("mm", "MatMul", { "a", "bt" }, { "y" });
            return std::make_pair(b.Build(), std::move(inits));
        };
        const TensorMap frame{
            { "a", MakeTensor(kFloat16, { M, K_al },    DeterministicValues(M * K_al,    0.03125, 17, 8, 81)) },
            { "b", MakeTensor(kFloat16, { N_al, K_al }, DeterministicValues(N_al * K_al, 0.03125, 15, 7, 82)) },
        };
        GraphRunOutput baseline, auto_res;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            baseline        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d");
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            auto_res        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d");
            EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { M, N_al }, Values(baseline.outputs.at("y")), 3e-2, 1e-2);
    }
}

TEST(DenseKBlocking, ConstantMatMulAutoMatchesForcedNoneAcrossFp16AndInt8) {
    using namespace core::dtype;

    // 1. FP16 large-K (M=19, K=4096, N=67) — exercises tails + 8 KiB aliasing stride!
    {
        constexpr int64_t M = 19, K = 4096, N = 67;
        auto              make_graph = [&]() {
            GraphBuilder builder("const_mm_f16");
            TensorMap    inits;
            builder.AddInput("x", { M, K }, kFloat16);
            AddInitializer(builder, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 17, 8, 1));
            AddInitializer(builder, inits, "b", kFloat16, { N }, DeterministicValues(N, 0.125, 11, 5, 2));
            builder.AddOutput("y", { M, N }, kFloat16);
            builder.AddNode("gemm", "Gemm", { "x", "w", "b" }, { "y" });
            return std::make_pair(builder.Build(), std::move(inits));
        };
        const TensorMap frame{
            { "x", MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.03125, 19, 9, 3)) }
        };

        GraphRunOutput baseline, auto_res;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            baseline        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d_constant");
            EXPECT_EQ(baseline.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            auto_res        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d_constant");
            EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { M, N }, Values(baseline.outputs.at("y")), 2e-2, 1e-2);
    }

    // 2. Static INT8 large-K (M=17, K=8192, N=67) — asserts non-None K-blocking AND BIT-EXACT parity!
    {
        constexpr int64_t M = 17, K = 8192, N = 67;
        auto              make_graph = [&]() {
            GraphBuilder builder("const_mm_i8");
            TensorMap    inits;
            builder.AddInput("xq", { M, K }, kInt8);
            AddInitializer(builder, inits, "xs", kFloat32, {}, { 0.05 });
            AddInitializer(builder, inits, "xz", kInt8, {}, { 3 });
            AddInitializer(builder, inits, "wq", kInt8, { K, N }, DeterministicValues(K * N, 1.0, 13, 6, 4));
            AddInitializer(builder, inits, "ws", kFloat32, {}, { 0.04 });
            AddInitializer(builder, inits, "wz", kInt8, {}, { 0 });
            AddInitializer(builder, inits, "ys", kFloat32, {}, { 0.5 });
            AddInitializer(builder, inits, "yz", kInt8, {}, { -5 });
            builder.AddTensor("x", { M, K }, kFloat32);
            builder.AddTensor("w", { K, N }, kFloat32);
            builder.AddTensor("y", { M, N }, kFloat32);
            builder.AddOutput("yq", { M, N }, kInt8);
            builder.AddNode("dqx", "DequantizeLinear", { "xq", "xs", "xz" }, { "x" });
            builder.AddNode("dqw", "DequantizeLinear", { "wq", "ws", "wz" }, { "w" });
            builder.AddNode("mm", "MatMul", { "x", "w" }, { "y" });
            builder.AddNode("qy", "QuantizeLinear", { "y", "ys", "yz" }, { "yq" });
            return std::make_pair(builder.Build(), std::move(inits));
        };
        const TensorMap frame{
            { "xq", MakeTensor(kInt8, { M, K }, DeterministicValues(M * K, 1.0, 15, 7, 5)) }
        };

        GraphRunOutput baseline, auto_res;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            baseline        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d_constant_int8");
            EXPECT_EQ(baseline.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            auto_res        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d_constant_int8");
            EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        ExpectTensorNear(auto_res.outputs.at("yq"), kInt8, { M, N }, Values(baseline.outputs.at("yq")), 0.0);
    }
}

TEST(DenseKBlocking, RuntimeMatMulAutoMatchesForcedNoneAndPreservesK0) {
    using namespace core::dtype;

    // 1. Runtime FP32 large-K with non-trivial tails and transB.
    {
        constexpr int64_t M = 19, K = 2048, N = 39;
        auto              make_graph = [&]() {
            GraphBuilder builder("rt_mm_f32");
            TensorMap    inits;
            builder.AddInput("a", { M, K }, kFloat32);
            builder.AddInput("b", { K, N }, kFloat32);
            builder.AddOutput("y", { M, N }, kFloat32);
            builder.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
            return std::make_pair(builder.Build(), std::move(inits));
        };
        const TensorMap frame{
            { "a", MakeTensor(kFloat32, { M, K }, DeterministicValues(M * K, 0.0625, 17, 8, 6)) },
            { "b", MakeTensor(kFloat32, { K, N }, DeterministicValues(K * N, 0.0625, 15, 7, 7)) },
        };

        GraphRunOutput baseline, auto_res;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            baseline        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d");
            EXPECT_EQ(baseline.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            auto_res        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d");
            EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat32, { M, N }, Values(baseline.outputs.at("y")), 1e-3, 1e-4);
    }

    // 2. Runtime Static INT8 with non-zero lhs_zp AND non-zero rhs_zp (rows_sum + cols_sum once!).
    {
        constexpr int64_t M = 17, K = 8192, N = 35;
        auto              make_graph = [&]() {
            GraphBuilder builder("rt_mm_i8");
            TensorMap    inits;
            builder.AddInput("aq", { M, K }, kInt8);
            builder.AddInput("bq", { K, N }, kInt8);
            AddInitializer(builder, inits, "as", kFloat32, {}, { 0.05 });
            AddInitializer(builder, inits, "az", kInt8, {}, { 7 });
            AddInitializer(builder, inits, "bs", kFloat32, {}, { 0.04 });
            AddInitializer(builder, inits, "bz", kInt8, {}, { -9 });
            AddInitializer(builder, inits, "ys", kFloat32, {}, { 0.5 });
            AddInitializer(builder, inits, "yz", kInt8, {}, { 4 });
            builder.AddTensor("a", { M, K }, kFloat32);
            builder.AddTensor("b", { K, N }, kFloat32);
            builder.AddTensor("y", { M, N }, kFloat32);
            builder.AddOutput("yq", { M, N }, kInt8);
            builder.AddNode("dqa", "DequantizeLinear", { "aq", "as", "az" }, { "a" });
            builder.AddNode("dqb", "DequantizeLinear", { "bq", "bs", "bz" }, { "b" });
            builder.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
            builder.AddNode("qy", "QuantizeLinear", { "y", "ys", "yz" }, { "yq" });
            return std::make_pair(builder.Build(), std::move(inits));
        };
        const TensorMap frame{
            { "aq", MakeTensor(kInt8, { M, K }, DeterministicValues(M * K, 1.0, 17, 8, 8)) },
            { "bq", MakeTensor(kInt8, { K, N }, DeterministicValues(K * N, 1.0, 15, 7, 9)) },
        };

        GraphRunOutput baseline, auto_res;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            baseline        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d_int8");
            EXPECT_EQ(baseline.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            auto_res        = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d_int8");
            EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        ExpectTensorNear(auto_res.outputs.at("yq"), kInt8, { M, N }, Values(baseline.outputs.at("yq")), 0.0);
    }

    // 3. P0-6: K == 0 empty reduction stays on None and outputs exact zeros.
    {
        GraphBuilder builder("rt_mm_k0");
        TensorMap    inits;
        builder.AddInput("a", { 4, 0 }, kFloat32);
        builder.AddInput("b", { 0, 5 }, kFloat32);
        builder.AddOutput("y", { 4, 5 }, kFloat32);
        builder.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
        const TensorMap frame{
            { "a", MakeTensor(kFloat32, { 4, 0 }, {}) },
            { "b", MakeTensor(kFloat32, { 0, 5 }, {}) },
        };
        ScopedKBlockingToggle on(true);
        const auto            res = RunAndInspect(builder.Build(), frame, inits, 2, "matmul_mmt4d");
        EXPECT_EQ(res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        ExpectTensorNear(res.outputs.at("y"), kFloat32, { 4, 5 }, std::vector<double>(20, 0.0), 0.0);
    }
}

TEST(DenseKBlocking, ConvMmt4dFusedKSlice1x1AndGroupsMatchForcedNone) {
    using namespace core::dtype;

    // 1. 3x3 dilated (d=2) Conv2D with K = 9 * 384 = 3456 (1.77 MiB im2col > 1 MiB L2,
    //    multi-N grid triggers OutLoop im2col in None) -> Fused 2D K-Slice with 0 full-matrix im2col!
    {
        constexpr int64_t H = 16, W = 16, IC = 384, OC = 192;
        auto              make_graph = [&]() {
            GraphBuilder builder("conv_dil_f16");
            TensorMap    inits;
            builder.AddInput("x", { 1, H, W, IC }, kFloat16);
            AddInitializer(builder, inits, "w", kFloat16, { OC, IC, 3, 3 },
                                        DeterministicValues(OC * IC * 9, 0.03125, 13, 6, 10));
            AddInitializer(builder, inits, "b", kFloat16, { OC }, DeterministicValues(OC, 0.125, 9, 4, 11));
            builder.AddOutput("y", { 1, H, W, OC }, kFloat16);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("kernel_shape", Dims{ 3, 3 });
            conv.AddAttribute("dilations", Dims{ 2, 2 });
            conv.AddAttribute("pads", Dims{ 2, 2, 2, 2 });
            return std::make_pair(builder.Build(), std::move(inits));
        };
        const TensorMap frame{
            { "x", MakeTensor(kFloat16, { 1, H, W, IC }, DeterministicValues(H * W * IC, 0.03125, 15, 7, 12)) }
        };

        GraphRunOutput baseline, auto_res;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            baseline        = RunAndInspect(std::move(g), frame, inits, 4, "conv_nd_mmt4d");
            EXPECT_EQ(baseline.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
            EXPECT_FALSE(baseline.schedule.fused_im2col_kslice);
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            auto_res        = RunAndInspect(std::move(g), frame, inits, 4, "conv_nd_mmt4d");
            EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
            EXPECT_TRUE(auto_res.schedule.fused_im2col_kslice);
        }
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { 1, H, W, OC }, Values(baseline.outputs.at("y")), 3e-2,
                         1e-2);
    }

    // 1b. Regression guard (Bug 1): stem Conv with icg < kb (e.g. YOLOv5n 6x6 s=2 IC=3) stays None.
    {
        constexpr int64_t H = 32, W = 32, IC = 3, OC = 16;
        GraphBuilder      builder("conv_stem_ic3_f16");
        TensorMap         inits;
        builder.AddInput("x", { 1, H, W, IC }, kFloat16);
        AddInitializer(builder, inits, "w", kFloat16, { OC, IC, 6, 6 },
                       DeterministicValues(OC * IC * 36, 0.03125, 13, 6, 19));
        AddInitializer(builder, inits, "b", kFloat16, { OC }, DeterministicValues(OC, 0.125, 9, 4, 20));
        builder.AddOutput("y", { 1, H / 2, W / 2, OC }, kFloat16);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 6, 6 });
        conv.AddAttribute("strides", Dims{ 2, 2 });
        conv.AddAttribute("pads", Dims{ 2, 2, 2, 2 });
        const TensorMap frame{
            { "x", MakeTensor(kFloat16, { 1, H, W, IC }, DeterministicValues(H * W * IC, 0.03125, 15, 7, 21)) }
        };
        ScopedKBlockingToggle on(true);
        const auto            res = RunAndInspect(builder.Build(), frame, inits, 4, "conv_nd_mmt4d");
        EXPECT_EQ(res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        EXPECT_FALSE(res.schedule.fused_im2col_kslice);
    }

    // 2. 1x1 large-IC Conv2D (IC=2048, OC=64, H=4, W=4) FP16 + groups=2 verification!
    for (int64_t groups : { int64_t{ 1 }, int64_t{ 2 } }) {
        constexpr int64_t H = 4, W = 4, IC = 2048, OC = 64;
        auto              make_graph = [&]() {
            GraphBuilder builder("conv_1x1_f16");
            TensorMap    inits;
            builder.AddInput("x", { 1, H, W, IC }, kFloat16);
            AddInitializer(builder, inits, "w", kFloat16, { OC, IC / groups, 1, 1 },
                                        DeterministicValues(OC * (IC / groups), 0.03125, 15, 7, 13));
            AddInitializer(builder, inits, "b", kFloat16, { OC }, DeterministicValues(OC, 0.125, 9, 4, 14));
            builder.AddOutput("y", { 1, H, W, OC }, kFloat16);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
            conv.AddAttribute("group", static_cast<int>(groups));
            return std::make_pair(builder.Build(), std::move(inits));
        };
        const TensorMap frame{
            { "x", MakeTensor(kFloat16, { 1, H, W, IC }, DeterministicValues(H * W * IC, 0.03125, 17, 8, 15)) }
        };

        GraphRunOutput baseline, auto_res;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            baseline        = RunAndInspect(std::move(g), frame, inits, 4, "conv_nd_mmt4d");
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            auto_res        = RunAndInspect(std::move(g), frame, inits, 4, "conv_nd_mmt4d");
            if (groups > 1) {
                EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::SplitK));
            }
        }
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { 1, H, W, OC }, Values(baseline.outputs.at("y")), 3e-2,
                         1e-2);
    }

    // 3. 3x3 s1 large-IC Conv2D (exercises DirectConv2D on K3 A100 and Conv-MMT4D Fused K-Slice on host/non-A100).
    for (int64_t W : { int64_t{ 7 }, int64_t{ 15 } }) {
        constexpr int64_t H = 4, IC = 512, OC = 64;
        auto              make_graph = [&]() {
            GraphBuilder builder("conv_3x3_f16");
            TensorMap    inits;
            builder.AddInput("x", { 1, H, W, IC }, kFloat16);
            AddInitializer(builder, inits, "w", kFloat16, { OC, IC, 3, 3 },
                                        DeterministicValues(OC * IC * 9, 0.015625, 13, 6, 16));
            AddInitializer(builder, inits, "b", kFloat16, { OC }, DeterministicValues(OC, 0.125, 9, 4, 17));
            builder.AddOutput("y", { 1, H, W, OC }, kFloat16);
            auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("kernel_shape", Dims{ 3, 3 });
            conv.AddAttribute("pads", Dims{ 1, 1, 1, 1 });
            return std::make_pair(builder.Build(), std::move(inits));
        };
        const TensorMap frame{
            { "x", MakeTensor(kFloat16, { 1, H, W, IC }, DeterministicValues(H * W * IC, 0.03125, 15, 7, 18)) }
        };

        TensorMap baseline, auto_res;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            baseline        = RunGraph(std::move(g), frame, inits, 4);
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            auto_res        = RunGraph(std::move(g), frame, inits, 4);
        }
        ExpectTensorNear(auto_res.at("y"), kFloat16, { 1, H, W, OC }, Values(baseline.at("y")), 5e-2, 2e-2);
    }
}

TEST(DenseKBlocking, ContextNullFallbackAndWorkspaceCanaryIntegrity) {
    using namespace core::dtype;

    auto verify_null_context_and_canary = [](std::unique_ptr<framework::SpineGraph> graph, const TensorMap & inputs,
                                             const TensorMap & initializers, int64_t workers,
                                             std::string_view dispatch_substr) {
        for (const auto & [name, tensor] : initializers) {
            auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            data->set_name(name);
            const auto onnx_dtype = core::DTypeKey(tensor.dtype) == core::DTypeKey(kFloat16) ?
                                        ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 :
                                        ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
            data->set_data_type(onnx_dtype);
            for (auto dim : tensor.shape) {
                data->add_dims(dim);
            }
            data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
            graph->AddInitializerData(std::move(data), true);
        }

        backend::SpineExecutorConfiguration cfg;
        cfg.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
        cfg.runtime.num_threads               = workers;
        cfg.default_impl.dense_accuracy_level = 1;
        const auto arch = SpineCoreArchID(spert::backend_info(cfg.runtime.backend_handle).core_arch_id);
        SpineCoreInfo::GetSpineCoreArchInfo(cfg.runtime.core_arch_info, arch);

        ScopedKBlockingToggle on(true);
        auto                  executor = backend::CreateSpineGraphExecutor(std::move(graph), cfg);
        executor->Compile();

        std::map<std::string, std::unique_ptr<framework::SpineGraphIOTensor>> input_views;
        std::vector<const DLTensor *>                                         in_bindings;
        for (const auto & name : executor->GetOrderedInputs()) {
            const auto & t = inputs.at(name);
            auto view = std::make_unique<framework::SpineGraphIOTensor>(framework::SpineTensorInfo(t.dtype, t.shape),
                                                                        const_cast<uint8_t *>(t.bytes.data()));
            in_bindings.push_back(&view->View());
            input_views.emplace(name, std::move(view));
        }
        executor->BindInputs(in_bindings);
        executor->PrepareForRun();

        const std::string    out_name = executor->GetOrderedOutputs().front();
        const auto           out_info = executor->GetOutputInfo(out_name);
        const auto           out_size = static_cast<size_t>(out_info.GetMemSize());
        std::vector<uint8_t> out_buf(out_size, 0);
        auto                 out_view = std::make_unique<framework::SpineGraphIOTensor>(out_info, out_buf.data());
        executor->BindOutputs({ &out_view->View() });
        ASSERT_TRUE(executor->Predict().ok());
        const Tensor parallel_ref{ out_info.dtype, out_info.shape, out_buf };

        // Locate the dense operator and re-run it directly with context == nullptr + canary-guarded workspace!
        auto * composite = static_cast<operator_impl::SpineDefaultGraphExecutor *>(executor.get());
        bool   found     = false;
        for (size_t i = 0; i < composite->OperatorCount(); ++i) {
            auto & op = const_cast<operator_impl::OperatorItem &>(composite->OperatorAt(i));
            if (op.DispatchName().find(dispatch_substr) == std::string::npos) {
                continue;
            }
            found = true;
            ASSERT_NE(op.DebugDispatch(), nullptr);
            EXPECT_NE(op.DebugDispatch()->DebugDenseSchedule().k_mode, static_cast<uint8_t>(DenseKMode::None))
                << "expected K-blocked schedule for null-context fallback: " << op.DispatchName();
            // Clear the operator's output tensor before context-free replay.
            auto & op_out    = op.GetOutput(0);
            size_t op_out_sz = 1;
            for (int d = 0; d < op_out.ndim; ++d) {
                op_out_sz *= static_cast<size_t>(op_out.shape[d]);
            }
            op_out_sz *= static_cast<size_t>(op_out.dtype.bits / 8);
            std::vector<uint8_t> op_ref(op_out_sz);
            std::memcpy(op_ref.data(), op_out.data, op_out_sz);
            std::memset(op_out.data, 0, op_out_sz);

            constexpr size_t     guard = 64;
            const size_t         ws    = op.WorkspaceBytes();
            std::vector<uint8_t> ws_buf(guard + ws + guard, 0xa5);
            // Execute on a spert worker so target-specific (IME2/A100) instructions run on the
            // matching core while explicitly passing context == nullptr to verify P0-7 fallback.
            spert::Stream        stream{ 1 };
            ASSERT_TRUE(stream.valid());
            auto fut = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) {
                for (int64_t w = 0; w < workers; ++w) {
                    op.Predict(/*worker_id=*/w, /*worker_num=*/workers, /*context=*/nullptr,
                               ws > 0 ? ws_buf.data() + guard : nullptr);
                }
            });
            ASSERT_TRUE(fut.valid());
            ASSERT_EQ(fut.sync(), spert::Status::Ok);

            EXPECT_TRUE(std::all_of(ws_buf.begin(), ws_buf.begin() + guard, [](uint8_t x) { return x == 0xa5; }));
            EXPECT_TRUE(std::all_of(ws_buf.end() - guard, ws_buf.end(), [](uint8_t x) { return x == 0xa5; }));

            // Compare op output vs parallel reference.
            const Tensor op_actual{ out_info.dtype,
                                    { static_cast<int64_t>(op_out_sz / (out_info.dtype.bits / 8)) },
                                    std::vector<uint8_t>(static_cast<uint8_t *>(op_out.data),
                                                         static_cast<uint8_t *>(op_out.data) + op_out_sz) };
            const Tensor op_expected{ out_info.dtype,
                                      { static_cast<int64_t>(op_out_sz / (out_info.dtype.bits / 8)) },
                                      op_ref };
            ExpectTensorNear(op_actual, out_info.dtype, op_actual.shape, Values(op_expected), 3e-2, 1e-2);
            break;
        }
        EXPECT_TRUE(found) << "missing dispatch matching: " << dispatch_substr;
    };

    // 1. ConstantMatMul FP16 large-K (M=8, N=32 <= 2 MN tiles -> SplitK on all targets -> context == nullptr).
    {
        constexpr int64_t M = 8, K = 4096, N = 32;
        GraphBuilder      b("null_ctx_const_mm");
        TensorMap         inits;
        b.AddInput("x", { M, K }, kFloat16);
        AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 17, 8, 21));
        b.AddOutput("y", { M, N }, kFloat16);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "y" });
        const TensorMap frame{
            { "x", MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.03125, 15, 7, 22)) }
        };
        verify_null_context_and_canary(b.Build(), frame, inits, 4, "matmul_mmt4d_constant");
    }

    // 2. RuntimeMatMul FP32 large-K (SplitK / SeqK -> context == nullptr).
    {
        constexpr int64_t M = 16, K = 2048, N = 32;
        GraphBuilder      b("null_ctx_rt_mm");
        TensorMap         inits;
        b.AddInput("a", { M, K }, kFloat32);
        b.AddInput("b", { K, N }, kFloat32);
        b.AddOutput("y", { M, N }, kFloat32);
        b.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
        const TensorMap frame{
            { "a", MakeTensor(kFloat32, { M, K }, DeterministicValues(M * K, 0.0625, 17, 8, 23)) },
            { "b", MakeTensor(kFloat32, { K, N }, DeterministicValues(K * N, 0.0625, 15, 7, 24)) },
        };
        verify_null_context_and_canary(b.Build(), frame, inits, 4, "matmul_mmt4d");
    }

    // 3. Conv-MMT4D Fused 2D K-Slice (3x3 d=2, 1.77 MiB im2col > L2 -> context == nullptr).
    {
        constexpr int64_t H = 16, W = 16, IC = 384, OC = 192;
        GraphBuilder      b("null_ctx_conv_mmt4d");
        TensorMap         inits;
        b.AddInput("x", { 1, H, W, IC }, kFloat16);
        AddInitializer(b, inits, "w", kFloat16, { OC, IC, 3, 3 }, DeterministicValues(OC * IC * 9, 0.03125, 13, 6, 25));
        b.AddOutput("y", { 1, H, W, OC }, kFloat16);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 3, 3 });
        conv.AddAttribute("dilations", Dims{ 2, 2 });
        conv.AddAttribute("pads", Dims{ 2, 2, 2, 2 });
        const TensorMap frame{
            { "x", MakeTensor(kFloat16, { 1, H, W, IC }, DeterministicValues(H * W * IC, 0.03125, 15, 7, 26)) }
        };
        verify_null_context_and_canary(b.Build(), frame, inits, 4, "conv_nd_mmt4d");
    }

    // 4. 3x3 s1 large-IC Conv2D (DirectConv2D on K3 A100, Fused 2D K-Slice on K1/X100/host -> context == nullptr).
    {
        constexpr int64_t H = 8, W = 15, IC = 512, OC = 128;
        GraphBuilder      b("null_ctx_conv_3x3");
        TensorMap         inits;
        b.AddInput("x", { 1, H, W, IC }, kFloat16);
        AddInitializer(b, inits, "w", kFloat16, { OC, IC, 3, 3 },
                       DeterministicValues(OC * IC * 9, 0.015625, 13, 6, 27));
        b.AddOutput("y", { 1, H, W, OC }, kFloat16);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 3, 3 });
        conv.AddAttribute("pads", Dims{ 1, 1, 1, 1 });
        const TensorMap frame{
            { "x", MakeTensor(kFloat16, { 1, H, W, IC }, DeterministicValues(H * W * IC, 0.03125, 15, 7, 28)) }
        };
        verify_null_context_and_canary(b.Build(), frame, inits, 4, "conv");
    }
}

TEST(DenseKBlocking, BatchedTransAConstantMatMulSplitKRespectsBatchBoundary) {
    using namespace core::dtype;

    // Regression test for P0-1: 3D batched transA=true [2, K, 16] x [K, 32] -> [2, 16, 32]
    // under Split-K where `m_tile >= 32` would cross the batch boundary if `rows` were not
    // clamped to `matrix_m - mi % matrix_m`. Distinct values in batch 0 vs batch 1 detect any leak.
    constexpr int64_t B = 2, M = 16, K = 4096, N = 32;
    auto              make_graph = [&]() {
        GraphBuilder b("batched_transa_splitk");
        TensorMap    inits;
        b.AddInput("x", { B, K, M }, kFloat16);
        AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 41));
        b.AddOutput("y", { B, M, N }, kFloat16);
        auto & einsum = b.AddNode("ein", "Einsum", { "x", "w" }, { "y" });
        einsum.AddAttribute("equation", std::string("bkm,kn->bmn"));
        return std::make_pair(b.Build(), std::move(inits));
    };

    std::vector<double> x_vals(static_cast<size_t>(B * K * M));
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t m = 0; m < M; ++m) {
            // Batch 0 strictly positive pattern; batch 1 distinctly negative/shifted pattern.
            x_vals[static_cast<size_t>(k * M + m)]       = 0.0625 * static_cast<double>((k + m) % 7 + 1);
            x_vals[static_cast<size_t>((K + k) * M + m)] = -0.0625 * static_cast<double>((k * 3 + m) % 9 + 1);
        }
    }
    const TensorMap frame{
        { "x", MakeTensor(kFloat16, { B, K, M }, x_vals) }
    };

    GraphRunOutput baseline, auto_res;
    {
        ScopedKBlockingToggle off(false);
        auto [g, inits] = make_graph();
        baseline        = RunAndInspect(std::move(g), frame, inits, 8, "matmul_mmt4d_constant");
        EXPECT_EQ(baseline.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
    }
    {
        ScopedKBlockingToggle on(true);
        auto [g, inits] = make_graph();
        auto_res        = RunAndInspect(std::move(g), frame, inits, 8, "matmul_mmt4d_constant");
        EXPECT_EQ(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::SplitK));
        EXPECT_GE(auto_res.schedule.split_k, 2);
        EXPECT_GE(auto_res.schedule.m_tile, 32);
        EXPECT_EQ(auto_res.schedule.m_threads, 1);
    }
    ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { B, M, N }, Values(baseline.outputs.at("y")), 5e-2, 1e-2);
}

TEST(DenseKBlocking, QuantizedConvWithBinaryResidualAddAppliesResidualOnceUnderKBlocking) {
    using namespace core::dtype;

    // Authentic 1x1 INT8 Conv + Add fusion (`pd_op.conv2d_im2col_mmt4d_with_binary`,
    // out-of-place `out_rhs` with `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT`) with large IC = 8192:
    // asserts dispatch == conv_nd_mmt4d_int8_with_binary, non-None K-blocking, AND bit-exact match!
    constexpr int64_t H = 4, W = 4, IC = 8192, OC = 64;
    const Dims        xshape{ 1, H, W, IC }, yshape{ 1, H, W, OC };
    auto              make_graph = [&]() {
        GraphBuilder b("conv_add_i8");
        TensorMap    inits;
        b.AddInput("x", xshape, kInt8);
        b.AddInput("residual_real", yshape, kFloat32);
        AddInitializer(b, inits, "w", kInt8, { OC, IC, 1, 1 }, DeterministicValues(OC * IC, 1.0, 13, 6, 31));
        AddInitializer(b, inits, "bias", kFloat32, { OC }, DeterministicValues(OC, 0.0625, 9, 4, 32));
        const auto encoding = [&](const std::string & name, double scale, double zero) {
            AddInitializer(b, inits, name + "s", kFloat32, {}, { scale });
            AddInitializer(b, inits, name + "z", kInt8, {}, { zero });
        };
        encoding("x", 0.0625, 3);
        encoding("w", 0.03125, 0);
        encoding("c", 0.25, -4);
        encoding("r", 0.125, 7);
        encoding("y", 0.25, -6);
        b.AddTensor("xdq", xshape, kFloat32);
        b.AddTensor("wdq", { OC, IC, 1, 1 }, kFloat32);
        for (const auto * name : { "conv_real", "conv_decoded", "residual_decoded", "sum" }) {
            b.AddTensor(name, yshape, kFloat32);
        }
        b.AddTensor("conv_q", yshape, kInt8);
        b.AddTensor("residual_q", yshape, kInt8);
        b.AddOutput("y", yshape, kInt8);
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
        return std::make_pair(b.Build(), std::move(inits));
    };
    const TensorMap frame{
        { "x",             MakeTensor(kInt8,    xshape, DeterministicValues(H * W * IC, 1.0,  15, 7, 33)) },
        { "residual_real", MakeTensor(kFloat32, yshape, DeterministicValues(H * W * OC, 0.25, 11, 5, 34)) },
    };

    GraphRunOutput baseline, auto_res;
    {
        ScopedKBlockingToggle off(false);
        auto [g, inits] = make_graph();
        baseline        = RunAndInspect(std::move(g), frame, inits, 4, "conv_nd_mmt4d_int8_with_binary");
        EXPECT_EQ(baseline.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
    }
    {
        ScopedKBlockingToggle on(true);
        auto [g, inits] = make_graph();
        auto_res        = RunAndInspect(std::move(g), frame, inits, 4, "conv_nd_mmt4d_int8_with_binary");
        EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
    }
    ExpectTensorNear(auto_res.outputs.at("y"), kInt8, yshape, Values(baseline.outputs.at("y")), 0.0);

    // Authentic FP16 ConstantMatMul + Residual Add (`pd_op.matmul_mmt4d_constant_with_binary`)
    // with large K = 6144 and small M/N (guaranteed SplitK across K1/K3/host).
    {
        constexpr int64_t M = 8, K = 6144, N = 32;
        auto              make_mm_add = [&]() {
            GraphBuilder b("matmul_add_f16");
            TensorMap    inits;
            b.AddInput("x", { M, K }, kFloat16);
            b.AddInput("res", { M, N }, kFloat16);
            AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 35));
            AddInitializer(b, inits, "bias", kFloat16, { N }, DeterministicValues(N, 0.0625, 9, 4, 36));
            b.AddTensor("mm_out", { M, N }, kFloat16);
            b.AddTensor("mm_bias", { M, N }, kFloat16);
            b.AddOutput("y", { M, N }, kFloat16);
            b.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" });
            b.AddNode("add_b", "Add", { "mm_out", "bias" }, { "mm_bias" });
            b.AddNode("add_r", "Add", { "mm_bias", "res" }, { "y" });
            return std::make_pair(b.Build(), std::move(inits));
        };
        const TensorMap mm_frame{
            { "x",   MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.03125, 17, 8, 37)) },
            { "res", MakeTensor(kFloat16, { M, N }, DeterministicValues(M * N, 0.125,   13, 6, 38)) },
        };
        GraphRunOutput mm_base, mm_auto;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_mm_add();
            mm_base         = RunAndInspect(std::move(g), mm_frame, inits, 4, "matmul_mmt4d_constant_with_binary");
            EXPECT_EQ(mm_base.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_mm_add();
            mm_auto         = RunAndInspect(std::move(g), mm_frame, inits, 4, "matmul_mmt4d_constant_with_binary");
            EXPECT_NE(mm_auto.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        }
        ExpectTensorNear(mm_auto.outputs.at("y"), kFloat16, { M, N }, Values(mm_base.outputs.at("y")), 5e-2, 1e-2);
    }
}

TEST(DenseKBlocking, DynamicShapesRebindAndPitchedViewsUnderKBlocking) {
    using namespace core::dtype;

    auto find_dispatch = [](const framework::SpineGraphExecutor & exec,
                            std::string_view                      name) -> const operator_impl::OperatorItem * {
        const auto * comp = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(&exec);
        for (size_t i = 0; i < comp->OperatorCount(); ++i) {
            const auto & op = comp->OperatorAt(i);
            if (op.DispatchName() == name) {
                return &op;
            }
        }
        return nullptr;
    };

    auto attach_inits = [](framework::SpineGraph & g, const TensorMap & inits) {
        for (const auto & [name, tensor] : inits) {
            auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            data->set_name(name);
            int onnx_dt = ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
            if (tensor.dtype == kFloat16) {
                onnx_dt = ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
            } else if (tensor.dtype == kInt64) {
                onnx_dt = ONNX_NAMESPACE::TensorProto_DataType_INT64;
            }
            data->set_data_type(onnx_dt);
            for (auto dim : tensor.shape) {
                data->add_dims(dim);
            }
            data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
            g.AddInitializerData(std::move(data), true);
        }
    };

    // 1. Dynamic shape A -> B -> A sequence on ConstantMatMul FP16 (asserts k_mode != None & cache consistency).
    {
        constexpr int64_t K = 6144, N = 16;
        auto              make_graph = [&]() {
            GraphBuilder b("dyn_aba_f16");
            TensorMap    inits;
            b.AddInput("x", { -1, K }, kFloat16);
            AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 51));
            b.AddOutput("y", { -1, N }, kFloat16);
            b.AddNode("mm", "MatMul", { "x", "w" }, { "y" });
            return std::make_pair(b.Build(), std::move(inits));
        };
        const std::vector<TensorMap> frames{
            { { "x", MakeTensor(kFloat16, { 8, K }, DeterministicValues(8 * K, 0.03125, 17, 8, 52)) } },
            { { "x", MakeTensor(kFloat16, { 16, K }, DeterministicValues(16 * K, 0.03125, 19, 9, 53)) } },
            { { "x", MakeTensor(kFloat16, { 8, K }, DeterministicValues(8 * K, 0.03125, 13, 6, 54)) } },
        };
        std::vector<TensorMap> base_seq;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            base_seq        = RunGraphSequence(std::move(g), frames, inits, 4, "matmul_mmt4d_constant");
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            attach_inits(*g, inits);
            backend::SpineExecutorConfiguration cfg;
            cfg.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
            cfg.runtime.num_threads               = 4;
            cfg.default_impl.dense_accuracy_level = 1;
            const auto arch = SpineCoreArchID(spert::backend_info(cfg.runtime.backend_handle).core_arch_id);
            SpineCoreInfo::GetSpineCoreArchInfo(cfg.runtime.core_arch_info, arch);
            auto exec = backend::CreateSpineGraphExecutor(std::move(g), cfg);
            exec->Compile();

            std::vector<DenseScheduleDebugInfo> scheds;
            for (size_t i = 0; i < frames.size(); ++i) {
                const auto &                  in_t = frames[i].at("x");
                framework::SpineGraphIOTensor in_v(framework::SpineTensorInfo(in_t.dtype, in_t.shape),
                                                   const_cast<uint8_t *>(in_t.bytes.data()));
                exec->BindInputs({ &in_v.View() });
                exec->PrepareForRun();
                const auto * op = find_dispatch(*exec, "matmul_mmt4d_constant");
                ASSERT_NE(op, nullptr);
                ASSERT_NE(op->DebugDispatch(), nullptr);
                const auto sched = op->DebugDispatch()->DebugDenseSchedule();
                EXPECT_NE(sched.k_mode, static_cast<uint8_t>(DenseKMode::None)) << "step=" << i;
                scheds.push_back(sched);

                const auto                    out_info = exec->GetOutputInfo("y");
                std::vector<uint8_t>          out_bytes(static_cast<size_t>(out_info.GetMemSize()), 0);
                framework::SpineGraphIOTensor out_v(out_info, out_bytes.data());
                exec->BindOutputs({ &out_v.View() });
                ASSERT_TRUE(exec->Predict().ok());
                const Tensor got{ out_info.dtype, out_info.shape, std::move(out_bytes) };
                ExpectTensorNear(got, kFloat16, base_seq[i].at("y").shape, Values(base_seq[i].at("y")), 3e-2, 1e-2);
            }
            ASSERT_EQ(scheds.size(), 3u);
            EXPECT_EQ(scheds[0].k_mode, scheds[2].k_mode);
            EXPECT_EQ(scheds[0].m_tile, scheds[2].m_tile);
            EXPECT_EQ(scheds[0].n_tile, scheds[2].n_tile);
            EXPECT_EQ(scheds[0].k_tile, scheds[2].k_tile);
            EXPECT_EQ(scheds[0].split_k, scheds[2].split_k);
        }
    }

    // 2. Same-shape rebind to a disjoint input/output buffer address on a live executor (asserts k_mode != None).
    {
        constexpr int64_t M = 8, K = 6144, N = 32;
        auto              make_graph = [&]() {
            GraphBuilder b("rebind_addr_f16");
            TensorMap    inits;
            b.AddInput("x", { M, K }, kFloat16);
            AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 61));
            b.AddOutput("y", { M, N }, kFloat16);
            b.AddNode("mm", "MatMul", { "x", "w" }, { "y" });
            return std::make_pair(b.Build(), std::move(inits));
        };
        Tensor t1 = MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.03125, 17, 8, 62));
        Tensor t2 = MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.03125, 19, 9, 63));

        Tensor ref2;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            ref2            = RunGraph(std::move(g),
                                       {
                                { "x", t2 }
            },
                                       inits, 4)
                       .at("y");
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            attach_inits(*g, inits);
            backend::SpineExecutorConfiguration cfg;
            cfg.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
            cfg.runtime.num_threads               = 4;
            cfg.default_impl.dense_accuracy_level = 1;
            const auto arch = SpineCoreArchID(spert::backend_info(cfg.runtime.backend_handle).core_arch_id);
            SpineCoreInfo::GetSpineCoreArchInfo(cfg.runtime.core_arch_info, arch);
            auto exec = backend::CreateSpineGraphExecutor(std::move(g), cfg);
            exec->Compile();

            auto run_once = [&](Tensor & in_t) {
                framework::SpineGraphIOTensor in_v(framework::SpineTensorInfo(in_t.dtype, in_t.shape),
                                                   in_t.bytes.data());
                exec->BindInputs({ &in_v.View() });
                exec->PrepareForRun();
                const auto * op = find_dispatch(*exec, "matmul_mmt4d_constant");
                EXPECT_NE(op, nullptr);
                if (op && op->DebugDispatch()) {
                    EXPECT_NE(op->DebugDispatch()->DebugDenseSchedule().k_mode, static_cast<uint8_t>(DenseKMode::None));
                }
                const auto                    out_info = exec->GetOutputInfo("y");
                std::vector<uint8_t>          out_bytes(static_cast<size_t>(out_info.GetMemSize()), 0);
                framework::SpineGraphIOTensor out_v(out_info, out_bytes.data());
                exec->BindOutputs({ &out_v.View() });
                EXPECT_TRUE(exec->Predict().ok());
                return Tensor{ out_info.dtype, out_info.shape, std::move(out_bytes) };
            };
            (void) run_once(t1);
            const Tensor out2 = run_once(t2);
            ExpectTensorNear(out2, kFloat16, { M, N }, Values(ref2), 3e-2, 1e-2);
        }
    }

    // 3. Non-compact pitched view into large-K ConstantMatMul FP16 (asserts physical stride == K+64 AND k_mode != None).
    {
        constexpr int64_t M = 8, K = 6144, N = 32;
        auto              make_graph = [&]() {
            GraphBuilder b("pitched_k_f16");
            TensorMap    inits;
            b.AddInput("x_wide", { M, K + 64 }, kFloat16);
            AddInitializer(b, inits, "splits", kInt64, { 2 }, { static_cast<double>(K), 64.0 });
            AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 71));
            b.AddTensor("x_main", { M, K }, kFloat16);
            b.AddOutput("x_tail", { M, 64 }, kFloat16);
            b.AddOutput("y", { M, N }, kFloat16);
            auto & split = b.AddNode("split", "Split", { "x_wide", "splits" }, { "x_main", "x_tail" });
            split.AddAttribute("axis", 1);
            b.AddNode("mm", "MatMul", { "x_main", "w" }, { "y" });
            return std::make_pair(b.Build(), std::move(inits));
        };
        const TensorMap frame{
            { "x_wide", MakeTensor(kFloat16, { M, K + 64 }, DeterministicValues(M * (K + 64), 0.03125, 17, 8, 72)) }
        };
        TensorMap baseline;
        {
            ScopedKBlockingToggle off(false);
            auto [g, inits] = make_graph();
            baseline        = RunGraph(std::move(g), frame, inits, 4);
        }
        {
            ScopedKBlockingToggle on(true);
            auto [g, inits] = make_graph();
            attach_inits(*g, inits);
            backend::SpineExecutorConfiguration cfg;
            cfg.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
            cfg.runtime.num_threads               = 4;
            cfg.default_impl.dense_accuracy_level = 1;
            const auto arch = SpineCoreArchID(spert::backend_info(cfg.runtime.backend_handle).core_arch_id);
            SpineCoreInfo::GetSpineCoreArchInfo(cfg.runtime.core_arch_info, arch);
            auto exec = backend::CreateSpineGraphExecutor(std::move(g), cfg);
            exec->Compile();

            const auto &                  in_t = frame.at("x_wide");
            framework::SpineGraphIOTensor in_v(framework::SpineTensorInfo(in_t.dtype, in_t.shape),
                                               const_cast<uint8_t *>(in_t.bytes.data()));
            exec->BindInputs({ &in_v.View() });
            exec->PrepareForRun();

            const auto * op = find_dispatch(*exec, "matmul_mmt4d_constant");
            ASSERT_NE(op, nullptr);
            ASSERT_NE(op->DebugDispatch(), nullptr);
            EXPECT_NE(op->DebugDispatch()->DebugDenseSchedule().k_mode, static_cast<uint8_t>(DenseKMode::None));
            const auto & mm_in = op->GetInput(0);
            ASSERT_NE(mm_in.strides, nullptr);
            EXPECT_EQ(mm_in.strides[0], K + 64);
            EXPECT_EQ(mm_in.strides[1], 1);

            std::map<std::string, std::vector<uint8_t>>                 out_bufs;
            std::vector<std::unique_ptr<framework::SpineGraphIOTensor>> out_views;
            std::vector<const DLTensor *>                               out_bindings;
            for (const auto & name : exec->GetOrderedOutputs()) {
                const auto info = exec->GetOutputInfo(name);
                auto &     buf  = out_bufs[name];
                buf.assign(static_cast<size_t>(info.GetMemSize()), 0);
                auto view = std::make_unique<framework::SpineGraphIOTensor>(info, buf.data());
                out_bindings.push_back(&view->View());
                out_views.push_back(std::move(view));
            }
            exec->BindOutputs(out_bindings);
            ASSERT_TRUE(exec->Predict().ok());
            const Tensor got_y{
                kFloat16, { M, N },
                 out_bufs.at("y")
            };
            ExpectTensorNear(got_y, kFloat16, { M, N }, Values(baseline.at("y")), 3e-2, 1e-2);
        }
    }
}

}  // namespace
}  // namespace spacemit::test
