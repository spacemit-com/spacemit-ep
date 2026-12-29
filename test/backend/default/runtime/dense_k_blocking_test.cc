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

std::vector<double> RefMatMul(const std::vector<double> & a,
                              const std::vector<double> & b,
                              const std::vector<double> & bias,
                              const std::vector<double> & residual,
                              int64_t                     batch,
                              int64_t                     m,
                              int64_t                     k,
                              int64_t                     n,
                              bool                        trans_a = false,
                              bool                        trans_b = false) {
    std::vector<double> out(static_cast<size_t>(batch * m * n), 0.0);
    for (int64_t bi = 0; bi < batch; ++bi) {
        for (int64_t mi = 0; mi < m; ++mi) {
            for (int64_t ni = 0; ni < n; ++ni) {
                double acc = bias.empty() ? 0.0 : bias[static_cast<size_t>(ni)];
                if (!trans_a && !trans_b) {
                    const double * ar = a.data() + (bi * m + mi) * k;
                    for (int64_t ki = 0; ki < k; ++ki) {
                        acc += ar[ki] * b[static_cast<size_t>(ki * n + ni)];
                    }
                } else if (!trans_a && trans_b) {
                    const double * ar = a.data() + (bi * m + mi) * k;
                    const double * br = b.data() + ni * k;
                    for (int64_t ki = 0; ki < k; ++ki) {
                        acc += ar[ki] * br[ki];
                    }
                } else {
                    for (int64_t ki = 0; ki < k; ++ki) {
                        const double av = a[static_cast<size_t>((bi * k + ki) * m + mi)];
                        const double bv =
                            trans_b ? b[static_cast<size_t>(ni * k + ki)] : b[static_cast<size_t>(ki * n + ni)];
                        acc += av * bv;
                    }
                }
                const size_t idx = static_cast<size_t>((bi * m + mi) * n + ni);
                if (!residual.empty()) {
                    acc += residual[idx];
                }
                out[idx] = acc;
            }
        }
    }
    return out;
}

std::vector<double> RefQuantMatMul(const std::vector<double> & a,
                                   const std::vector<double> & b,
                                   int64_t                     m,
                                   int64_t                     k,
                                   int64_t                     n,
                                   double                      a_s,
                                   int64_t                     a_z,
                                   double                      b_s,
                                   int64_t                     b_z,
                                   double                      y_s,
                                   int64_t                     y_z) {
    std::vector<int32_t> aq(a.size()), bq(b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        aq[i] = static_cast<int32_t>(std::llround(a[i]) - a_z);
    }
    for (size_t i = 0; i < b.size(); ++i) {
        bq[i] = static_cast<int32_t>(std::llround(b[i]) - b_z);
    }
    std::vector<double> out(static_cast<size_t>(m * n), 0.0);
    const double        eff_scale = (a_s * b_s) / y_s;
    for (int64_t mi = 0; mi < m; ++mi) {
        const int32_t * ar = aq.data() + mi * k;
        for (int64_t ni = 0; ni < n; ++ni) {
            int64_t acc = 0;
            for (int64_t ki = 0; ki < k; ++ki) {
                acc += static_cast<int64_t>(ar[ki]) * static_cast<int64_t>(bq[static_cast<size_t>(ki * n + ni)]);
            }
            const double q = std::nearbyint(static_cast<double>(acc) * eff_scale) + static_cast<double>(y_z);
            out[static_cast<size_t>(mi * n + ni)] = std::clamp(q, -128.0, 127.0);
        }
    }
    return out;
}

std::vector<double> RefConvND(const std::vector<double> & x,
                              const std::vector<double> & w,
                              const std::vector<double> & bias,
                              const Dims &                in_sp,
                              const Dims &                out_sp,
                              const Dims &                kernel,
                              const Dims &                strides,
                              const Dims &                dils,
                              const Dims &                pads,
                              int64_t                     ic,
                              int64_t                     oc,
                              int64_t                     groups) {
    const size_t  rank = in_sp.size();
    const int64_t icg  = ic / groups;
    const int64_t ocg  = oc / groups;
    auto          pad3 = [&](const Dims & v, int64_t fill) -> std::array<int64_t, 3> {
        std::array<int64_t, 3> r{ fill, fill, fill };
        for (size_t i = 0; i < rank; ++i) {
            r[3 - rank + i] = v[i];
        }
        return r;
    };
    const auto             isp = pad3(in_sp, 1);
    const auto             osp = pad3(out_sp, 1);
    const auto             ksp = pad3(kernel, 1);
    const auto             ssp = pad3(strides, 1);
    const auto             dsp = pad3(dils, 1);
    std::array<int64_t, 3> psp{ 0, 0, 0 };
    for (size_t i = 0; i < rank; ++i) {
        psp[3 - rank + i] = pads[i];
    }
    const int64_t       k_spatial = ksp[0] * ksp[1] * ksp[2];
    const int64_t       out_pts   = osp[0] * osp[1] * osp[2];
    std::vector<double> out(static_cast<size_t>(out_pts * oc), 0.0);
    for (int64_t od = 0; od < osp[0]; ++od) {
        for (int64_t oh = 0; oh < osp[1]; ++oh) {
            for (int64_t ow = 0; ow < osp[2]; ++ow) {
                const int64_t out_base = ((od * osp[1] + oh) * osp[2] + ow) * oc;
                for (int64_t o = 0; o < oc; ++o) {
                    const int64_t g      = o / ocg;
                    const int64_t c_base = g * icg;
                    double        acc    = bias.empty() ? 0.0 : bias[static_cast<size_t>(o)];
                    for (int64_t kd = 0; kd < ksp[0]; ++kd) {
                        const int64_t id = od * ssp[0] + kd * dsp[0] - psp[0];
                        if (id < 0 || id >= isp[0]) {
                            continue;
                        }
                        for (int64_t kh = 0; kh < ksp[1]; ++kh) {
                            const int64_t ih = oh * ssp[1] + kh * dsp[1] - psp[1];
                            if (ih < 0 || ih >= isp[1]) {
                                continue;
                            }
                            for (int64_t kw = 0; kw < ksp[2]; ++kw) {
                                const int64_t iw = ow * ssp[2] + kw * dsp[2] - psp[2];
                                if (iw < 0 || iw >= isp[2]) {
                                    continue;
                                }
                                const int64_t  k_idx  = (kd * ksp[1] + kh) * ksp[2] + kw;
                                const double * x_ptr  = x.data() + ((id * isp[1] + ih) * isp[2] + iw) * ic + c_base;
                                const double * w_base = w.data() + (o * icg) * k_spatial + k_idx;
                                for (int64_t ci = 0; ci < icg; ++ci) {
                                    acc += x_ptr[ci] * w_base[ci * k_spatial];
                                }
                            }
                        }
                    }
                    out[static_cast<size_t>(out_base + o)] = acc;
                }
            }
        }
    }
    return out;
}

std::vector<double> RefQuantConvND(const std::vector<double> & x,
                                   const std::vector<double> & w,
                                   const std::vector<double> & bias,
                                   const Dims &                in_sp,
                                   const Dims &                out_sp,
                                   const Dims &                kernel,
                                   const Dims &                strides,
                                   const Dims &                dils,
                                   const Dims &                pads,
                                   int64_t                     ic,
                                   int64_t                     oc,
                                   double                      xs,
                                   int64_t                     xz,
                                   double                      ws,
                                   int64_t                     wz,
                                   DType                       out_dt,
                                   double                      ys = 1.0,
                                   int64_t                     yz = 0) {
    const size_t rank = in_sp.size();
    auto         pad3 = [&](const Dims & v, int64_t fill) -> std::array<int64_t, 3> {
        std::array<int64_t, 3> r{ fill, fill, fill };
        for (size_t i = 0; i < rank; ++i) {
            r[3 - rank + i] = v[i];
        }
        return r;
    };
    const auto             isp = pad3(in_sp, 1);
    const auto             osp = pad3(out_sp, 1);
    const auto             ksp = pad3(kernel, 1);
    const auto             ssp = pad3(strides, 1);
    const auto             dsp = pad3(dils, 1);
    std::array<int64_t, 3> psp{ 0, 0, 0 };
    for (size_t i = 0; i < rank; ++i) {
        psp[3 - rank + i] = pads[i];
    }
    const int64_t k_spatial = ksp[0] * ksp[1] * ksp[2];
    const int64_t out_pts   = osp[0] * osp[1] * osp[2];

    std::vector<int32_t> xq(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        xq[i] = static_cast<int32_t>(std::llround(x[i]) - xz);
    }
    // Transpose weight [oc, ic, k_spatial] -> [oc, k_spatial, ic] for contiguous inner loop over ic.
    std::vector<int32_t> wq(w.size());
    for (int64_t o = 0; o < oc; ++o) {
        for (int64_t ci = 0; ci < ic; ++ci) {
            for (int64_t k_idx = 0; k_idx < k_spatial; ++k_idx) {
                const size_t src = static_cast<size_t>((o * ic + ci) * k_spatial + k_idx);
                const size_t dst = static_cast<size_t>((o * k_spatial + k_idx) * ic + ci);
                wq[dst]          = static_cast<int32_t>(std::llround(w[src]) - wz);
            }
        }
    }

    std::vector<double> out(static_cast<size_t>(out_pts * oc), 0.0);
    const double        dq_scale = xs * ws;
    for (int64_t od = 0; od < osp[0]; ++od) {
        for (int64_t oh = 0; oh < osp[1]; ++oh) {
            for (int64_t ow = 0; ow < osp[2]; ++ow) {
                const int64_t out_base = ((od * osp[1] + oh) * osp[2] + ow) * oc;
                for (int64_t o = 0; o < oc; ++o) {
                    int64_t acc = 0;
                    for (int64_t kd = 0; kd < ksp[0]; ++kd) {
                        const int64_t id = od * ssp[0] + kd * dsp[0] - psp[0];
                        if (id < 0 || id >= isp[0]) {
                            continue;
                        }
                        for (int64_t kh = 0; kh < ksp[1]; ++kh) {
                            const int64_t ih = oh * ssp[1] + kh * dsp[1] - psp[1];
                            if (ih < 0 || ih >= isp[1]) {
                                continue;
                            }
                            for (int64_t kw = 0; kw < ksp[2]; ++kw) {
                                const int64_t iw = ow * ssp[2] + kw * dsp[2] - psp[2];
                                if (iw < 0 || iw >= isp[2]) {
                                    continue;
                                }
                                const int64_t   k_idx = (kd * ksp[1] + kh) * ksp[2] + kw;
                                const int32_t * xp    = xq.data() + ((id * isp[1] + ih) * isp[2] + iw) * ic;
                                const int32_t * wp    = wq.data() + (o * k_spatial + k_idx) * ic;
                                for (int64_t ci = 0; ci < ic; ++ci) {
                                    acc += static_cast<int64_t>(xp[ci]) * static_cast<int64_t>(wp[ci]);
                                }
                            }
                        }
                    }
                    const double real = static_cast<double>(acc) * dq_scale + (bias.empty() ? 0.0 : bias[o]);
                    if (out_dt == core::dtype::kInt8) {
                        out[static_cast<size_t>(out_base + o)] =
                            std::clamp(std::nearbyint(real / ys) + static_cast<double>(yz), -128.0, 127.0);
                    } else {
                        out[static_cast<size_t>(out_base + o)] = real;
                    }
                }
            }
        }
    }
    return out;
}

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

        // Regression guard (K3 A100 FP16 Qwen3.5-2B/4B MLP-FC2: M=576, N=1024, K=4096):
        // Selects SeqK with full-K shared A pre-packing and keeps A+B+acc all TCM-resident
        // (never spilling an oversized accumulator tile to cluster L2/DDR).
        for (const int64_t th : { int64_t{ 4 }, int64_t{ 8 } }) {
            DenseAnalysisOptions qwen_opts    = se_opts;
            qwen_opts.allow_shared_packed_a   = false;
            qwen_opts.allow_k_shared_packed_a = true;
            MatMulTileAnalysis qwen_an(
                576, 1024, 4096, th, a_f16, b_f16, 384 * 1024, SpineCoreArchID::CoreArchA100,
                [](int64_t, int64_t) { return int64_t{ 1024 * 4 }; }, {}, qwen_opts);
            MatMulTileConfig qwen_cfg{ mb, nb, kb, 1, 1, 1, DenseKMode::None, false };
            qwen_an.BestTileConfig(qwen_cfg);
            EXPECT_EQ(qwen_cfg.k_mode, DenseKMode::SeqK);
            EXPECT_TRUE(qwen_cfg.use_shared_a);
            const int64_t acc_b =
                detail::Align(detail::CeilDivide(qwen_cfg.m_tile, mb) * detail::CeilDivide(qwen_cfg.n_tile, nb) * 2048);
            const auto plc = PlaceDenseStorageWithAcc(a_f16(qwen_cfg.m_tile, qwen_cfg.k_tile),
                                                      b_f16(qwen_cfg.n_tile, qwen_cfg.k_tile), acc_b, 1024 * 4,
                                                      384 * 1024, SpineCoreArchID::CoreArchA100);
            EXPECT_GE(plc.a_offset, 0);
            EXPECT_GE(plc.b_offset, 0);
            EXPECT_GE(plc.acc_offset, 0);
        }

        // Regression guard (K3 A100 FP32 ViT-B/16 MLP-FC2: M=197, N=768, K=3072):
        // Compute-bound RVV FP32 retains None at both t4 and t8.
        auto a_f32 = [](int64_t mt, int64_t kt) {
            return detail::Align(mt * detail::CeilDivide(kt, 8) * 8 * 4);
        };
        auto b_f32 = [](int64_t nt, int64_t kt) {
            return detail::Align(detail::CeilDivide(nt, 32) * 32 * detail::CeilDivide(kt, 8) * 8 * 4);
        };
        for (const int64_t th : { int64_t{ 4 }, int64_t{ 8 } }) {
            DenseAnalysisOptions vit32_opts;
            vit32_opts.element_bytes           = 4;
            vit32_opts.allow_2d_grid           = true;
            vit32_opts.allow_a_cache           = true;
            vit32_opts.allow_shared_packed_a   = true;
            vit32_opts.allow_k_shared_packed_a = true;
            vit32_opts.allow_seq_k             = true;
            vit32_opts.allow_split_k           = true;
            vit32_opts.acc_tile_bytes          = 1024;
            vit32_opts.split_k_partials_budget = 4 * 1024 * 1024;
            vit32_opts.k_align                 = 8;
            MatMulTileAnalysis vit32_an(
                197, 768, 3072, th, a_f32, b_f32, 384 * 1024, SpineCoreArchID::CoreArchA100,
                [](int64_t, int64_t) { return int64_t{ 768 * 4 }; }, {}, vit32_opts);
            MatMulTileConfig vit32_cfg{ 8, 32, 8, 1, 1, 1, DenseKMode::None, false };
            vit32_an.BestTileConfig(vit32_cfg);
            EXPECT_EQ(vit32_cfg.k_mode, DenseKMode::None);
        }
    }

    // 3. Non-hardware-TCM target (K3 X100) never copies B into cacheable scratch
    // (b_offset == -1), and shrunk TCM cleanly falls back to DDR (-1) without overlap.
    const auto x100_place =
        PlaceDenseStorageWithAcc(32 * 1024, 64 * 1024, 8 * 1024, 4096, 384 * 1024, SpineCoreArchID::CoreArchX100);
    EXPECT_FALSE(x100_place.has_hardware_tcm);
    EXPECT_EQ(x100_place.b_offset, -1);
    EXPECT_GE(x100_place.a_offset, 0);
    EXPECT_GE(x100_place.acc_offset, x100_place.a_offset + 32 * 1024);

    // Zero/tiny/partial TCM capacity gracefully falls back to DDR without overlap.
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
    int64_t                                       strip_calls = 0;
    mlir::speir::spekernel::spe_pack_function_def checked_pack =
        [&](void * in, int64_t in_off, std::array<int64_t, 2> in_s, void * out, int64_t out_off,
            std::array<int64_t, 2> out_s, std::array<int64_t, 2> in_sz, std::array<int64_t, 4> out_sz, void * pad_p) {
            // Regression guard: every staged strip must satisfy upstream
            // `is_row_contiguous_pack` (out_stride[0] == out_size[1] * tile_bytes)
            // so IME2/RVV spe_pack_v2 never silently falls back to scalar::spe_pack_v2.
            EXPECT_EQ(out_sz[0], 1);
            EXPECT_EQ(out_s[1], a_block);
            EXPECT_EQ(out_s[0], out_sz[1] * a_block);
            ++strip_calls;
            pack(in, in_off, in_s, out, out_off, out_s, in_sz, out_sz, pad_p);
        };
    PackAliasSafe(checked_pack, src.data(), 0, K * 2, 2, safe_dst.data(), 0, a_row, a_block, M, K, mb, kb, 2,
                  pad.data(), SpineCoreArchID::CoreArchA100, stage_buf.data() + guard, stage_bytes);
    EXPECT_GT(strip_calls, mc);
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
        GraphBuilder      b("rt_mm_rhs_alias");
        TensorMap         inits;
        b.AddInput("a", { M, K_al }, kFloat16);
        b.AddInput("b", { N_al, K_al }, kFloat16);
        b.AddTensor("bt", { K_al, N_al }, kFloat16);
        b.AddOutput("y", { M, N_al }, kFloat16);
        auto & tr = b.AddNode("tr", "Transpose", { "b" }, { "bt" });
        tr.AddAttribute("perm", Dims{ 1, 0 });
        b.AddNode("mm", "MatMul", { "a", "bt" }, { "y" });
        const Tensor a_t = MakeTensor(kFloat16, { M, K_al }, DeterministicValues(M * K_al, 0.03125, 17, 8, 81));
        const Tensor b_t = MakeTensor(kFloat16, { N_al, K_al }, DeterministicValues(N_al * K_al, 0.03125, 15, 7, 82));
        const TensorMap frame{
            { "a", a_t },
            { "b", b_t },
        };
        const auto auto_res = RunAndInspect(b.Build(), frame, inits, 4, "matmul_mmt4d");
        EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        const auto ref = RefMatMul(Values(a_t), Values(b_t), {}, {}, 1, M, K_al, N_al, false, true);
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { M, N_al }, ref, 3e-2, 1e-2);
    }
}

TEST(DenseKBlocking, ConstantMatMulMatchesReferenceAcrossFp16AndInt8) {
    using namespace core::dtype;

    // 1. FP16 large-K (M=19, K=4096, N=67) — exercises tails + 8 KiB aliasing stride.
    {
        constexpr int64_t M = 19, K = 4096, N = 67;
        GraphBuilder      builder("const_mm_f16");
        TensorMap         inits;
        builder.AddInput("x", { M, K }, kFloat16);
        AddInitializer(builder, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 17, 8, 1));
        AddInitializer(builder, inits, "b", kFloat16, { N }, DeterministicValues(N, 0.125, 11, 5, 2));
        builder.AddOutput("y", { M, N }, kFloat16);
        builder.AddNode("gemm", "Gemm", { "x", "w", "b" }, { "y" });
        const Tensor    x_t = MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.03125, 19, 9, 3));
        const TensorMap frame{
            { "x", x_t }
        };
        const auto ref      = RefMatMul(Values(x_t), Values(inits.at("w")), Values(inits.at("b")), {}, 1, M, K, N);
        const auto auto_res = RunAndInspect(builder.Build(), frame, inits, 4, "matmul_mmt4d_constant");
        EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { M, N }, ref, 3e-2, 1e-2);
    }

    // 2. Static INT8 large-K (M=17, K=8192, N=67) — asserts non-None K-blocking and exact quantized output.
    {
        constexpr int64_t M = 17, K = 8192, N = 67;
        GraphBuilder      builder("const_mm_i8");
        TensorMap         inits;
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
        const Tensor    xq_t = MakeTensor(kInt8, { M, K }, DeterministicValues(M * K, 1.0, 15, 7, 5));
        const TensorMap frame{
            { "xq", xq_t }
        };
        const auto ref      = RefQuantMatMul(Values(xq_t), Values(inits.at("wq")), M, K, N, 0.05, 3, 0.04, 0, 0.5, -5);
        const auto auto_res = RunAndInspect(builder.Build(), frame, inits, 4, "matmul_mmt4d_constant_int8");
        EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        ExpectTensorNear(auto_res.outputs.at("yq"), kInt8, { M, N }, ref, 1.0);
    }

    // 3. Large-K FP16 with residual add and 8 KiB row-stride aliasing (M=129, K=4096, N=512):
    // exercises SeqK with full-K shared_a pre-packing + PackAliasSafe + residual add tail rows.
    {
        constexpr int64_t M = 129, K = 4096, N = 512;
        auto              make_graph = [&]() {
            GraphBuilder builder("const_mm_f16_k4096_res");
            TensorMap    inits;
            builder.AddInput("x", { M, K }, kFloat16);
            builder.AddInput("res", { M, N }, kFloat16);
            AddInitializer(builder, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.015625, 17, 8, 9));
            AddInitializer(builder, inits, "b", kFloat16, { N }, DeterministicValues(N, 0.0625, 11, 5, 10));
            builder.AddTensor("mm_out", { M, N }, kFloat16);
            builder.AddTensor("bias_out", { M, N }, kFloat16);
            builder.AddOutput("y", { M, N }, kFloat16);
            builder.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" });
            builder.AddNode("add_b", "Add", { "mm_out", "b" }, { "bias_out" });
            builder.AddNode("add_r", "Add", { "bias_out", "res" }, { "y" });
            return std::make_pair(builder.Build(), std::move(inits));
        };
        const Tensor    x_t   = MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.015625, 19, 9, 11));
        const Tensor    res_t = MakeTensor(kFloat16, { M, N }, DeterministicValues(M * N, 0.0625, 13, 6, 12));
        const TensorMap frame{
            { "x",   x_t   },
            { "res", res_t },
        };
        const auto [g0, inits0] = make_graph();
        const auto ref =
            RefMatMul(Values(x_t), Values(inits0.at("w")), Values(inits0.at("b")), Values(res_t), 1, M, K, N);

        for (const int64_t workers : { int64_t{ 1 }, int64_t{ 4 } }) {
            auto [g, inits] = make_graph();
            const auto auto_res =
                RunAndInspect(std::move(g), frame, inits, workers, "matmul_mmt4d_constant_with_binary");
            EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
            ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { M, N }, ref, 3e-2, 1e-2);
        }
    }
}

TEST(DenseKBlocking, RuntimeMatMulMatchesReferenceAndPreservesK0) {
    using namespace core::dtype;

    // 1. Runtime FP32 large-K with non-trivial tails.
    {
        constexpr int64_t M = 19, K = 2048, N = 39;
        GraphBuilder      builder("rt_mm_f32");
        TensorMap         inits;
        builder.AddInput("a", { M, K }, kFloat32);
        builder.AddInput("b", { K, N }, kFloat32);
        builder.AddOutput("y", { M, N }, kFloat32);
        builder.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
        const Tensor    a_t = MakeTensor(kFloat32, { M, K }, DeterministicValues(M * K, 0.0625, 17, 8, 6));
        const Tensor    b_t = MakeTensor(kFloat32, { K, N }, DeterministicValues(K * N, 0.0625, 15, 7, 7));
        const TensorMap frame{
            { "a", a_t },
            { "b", b_t },
        };
        const auto ref      = RefMatMul(Values(a_t), Values(b_t), {}, {}, 1, M, K, N);
        const auto auto_res = RunAndInspect(builder.Build(), frame, inits, 4, "matmul_mmt4d");
        EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat32, { M, N }, ref, 1e-3, 1e-4);
    }

    // 2. Runtime Static INT8 with non-zero lhs_zp AND non-zero rhs_zp (rows_sum + cols_sum once).
    {
        constexpr int64_t M = 17, K = 8192, N = 35;
        GraphBuilder      builder("rt_mm_i8");
        TensorMap         inits;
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
        const Tensor    aq_t = MakeTensor(kInt8, { M, K }, DeterministicValues(M * K, 1.0, 17, 8, 8));
        const Tensor    bq_t = MakeTensor(kInt8, { K, N }, DeterministicValues(K * N, 1.0, 15, 7, 9));
        const TensorMap frame{
            { "aq", aq_t },
            { "bq", bq_t },
        };
        const auto ref      = RefQuantMatMul(Values(aq_t), Values(bq_t), M, K, N, 0.05, 7, 0.04, -9, 0.5, 4);
        const auto auto_res = RunAndInspect(builder.Build(), frame, inits, 4, "matmul_mmt4d_int8");
        EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        ExpectTensorNear(auto_res.outputs.at("yq"), kInt8, { M, N }, ref, 1.0);
    }

    // 3. K == 0 empty reduction stays on None and outputs exact zeros.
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
        const auto res = RunAndInspect(builder.Build(), frame, inits, 2, "matmul_mmt4d");
        EXPECT_EQ(res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        ExpectTensorNear(res.outputs.at("y"), kFloat32, { 4, 5 }, std::vector<double>(20, 0.0), 0.0);
    }
}

TEST(DenseKBlocking, ConvMmt4dFusedKSlice1x1AndGroupsMatchReference) {
    using namespace core::dtype;

    // 1. 3x3 dilated (d=2) Conv2D with K = 9 * 384 = 3456 -> Fused 2D K-Slice with 0 full-matrix im2col.
    {
        constexpr int64_t H = 16, W = 16, IC = 384, OC = 192;
        GraphBuilder      builder("conv_dil_f16");
        TensorMap         inits;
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
        const Tensor x_t = MakeTensor(kFloat16, { 1, H, W, IC }, DeterministicValues(H * W * IC, 0.03125, 15, 7, 12));
        const TensorMap frame{
            { "x", x_t }
        };
        const auto ref      = RefConvND(Values(x_t), Values(inits.at("w")), Values(inits.at("b")), { H, W }, { H, W },
                                        { 3, 3 }, { 1, 1 }, { 2, 2 }, { 2, 2, 2, 2 }, IC, OC, 1);
        const auto auto_res = RunAndInspect(builder.Build(), frame, inits, 4, "conv_nd_mmt4d");
        EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        EXPECT_TRUE(auto_res.schedule.fused_im2col_kslice);
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { 1, H, W, OC }, ref, 3e-2, 1e-2);
    }

    // 1b. Stem Conv with icg < kb (e.g. YOLOv5n 6x6 s=2 IC=3) stays None.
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
        const auto res = RunAndInspect(builder.Build(), frame, inits, 4, "conv_nd_mmt4d");
        EXPECT_EQ(res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        EXPECT_FALSE(res.schedule.fused_im2col_kslice);
    }

    // 2. 1x1 large-IC Conv2D (IC=2048, OC=64, H=4, W=4) FP16 + groups=2 verification.
    for (int64_t groups : { int64_t{ 1 }, int64_t{ 2 } }) {
        constexpr int64_t H = 4, W = 4, IC = 2048, OC = 64;
        GraphBuilder      builder("conv_1x1_f16");
        TensorMap         inits;
        builder.AddInput("x", { 1, H, W, IC }, kFloat16);
        AddInitializer(builder, inits, "w", kFloat16, { OC, IC / groups, 1, 1 },
                       DeterministicValues(OC * (IC / groups), 0.03125, 15, 7, 13));
        AddInitializer(builder, inits, "b", kFloat16, { OC }, DeterministicValues(OC, 0.125, 9, 4, 14));
        builder.AddOutput("y", { 1, H, W, OC }, kFloat16);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
        conv.AddAttribute("group", static_cast<int>(groups));
        const Tensor x_t = MakeTensor(kFloat16, { 1, H, W, IC }, DeterministicValues(H * W * IC, 0.03125, 17, 8, 15));
        const TensorMap frame{
            { "x", x_t }
        };
        const auto ref      = RefConvND(Values(x_t), Values(inits.at("w")), Values(inits.at("b")), { H, W }, { H, W },
                                        { 1, 1 }, { 1, 1 }, { 1, 1 }, { 0, 0, 0, 0 }, IC, OC, groups);
        const auto auto_res = RunAndInspect(builder.Build(), frame, inits, 4, "conv_nd_mmt4d");
        if (groups > 1) {
            EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::SplitK));
        }
        ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { 1, H, W, OC }, ref, 3e-2, 1e-2);
    }

    // 3. 3x3 s1 large-IC Conv2D (exercises DirectConv2D on K3 A100 and Conv-MMT4D Fused K-Slice on host/non-A100).
    for (int64_t W : { int64_t{ 7 }, int64_t{ 15 } }) {
        constexpr int64_t H = 4, IC = 512, OC = 64;
        GraphBuilder      builder("conv_3x3_f16");
        TensorMap         inits;
        builder.AddInput("x", { 1, H, W, IC }, kFloat16);
        AddInitializer(builder, inits, "w", kFloat16, { OC, IC, 3, 3 },
                       DeterministicValues(OC * IC * 9, 0.015625, 13, 6, 16));
        AddInitializer(builder, inits, "b", kFloat16, { OC }, DeterministicValues(OC, 0.125, 9, 4, 17));
        builder.AddOutput("y", { 1, H, W, OC }, kFloat16);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 3, 3 });
        conv.AddAttribute("pads", Dims{ 1, 1, 1, 1 });
        const Tensor x_t = MakeTensor(kFloat16, { 1, H, W, IC }, DeterministicValues(H * W * IC, 0.03125, 15, 7, 18));
        const TensorMap frame{
            { "x", x_t }
        };
        const auto ref      = RefConvND(Values(x_t), Values(inits.at("w")), Values(inits.at("b")), { H, W }, { H, W },
                                        { 3, 3 }, { 1, 1 }, { 1, 1 }, { 1, 1, 1, 1 }, IC, OC, 1);
        const auto auto_res = RunGraph(builder.Build(), frame, inits, 4);
        ExpectTensorNear(auto_res.at("y"), kFloat16, { 1, H, W, OC }, ref, 5e-2, 2e-2);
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

        auto executor = backend::CreateSpineGraphExecutor(std::move(graph), cfg);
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
            // matching core while explicitly passing context == nullptr to verify the context-free fallback.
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

    // 3D batched transA=true [2, K, 16] x [K, 32] -> [2, 16, 32] under Split-K where `m_tile >= 32`
    // would cross the batch boundary if `rows` were not clamped to `matrix_m - mi % matrix_m`.
    constexpr int64_t B = 2, M = 16, K = 4096, N = 32;
    GraphBuilder      b("batched_transa_splitk");
    TensorMap         inits;
    b.AddInput("x", { B, K, M }, kFloat16);
    AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 41));
    b.AddOutput("y", { B, M, N }, kFloat16);
    auto & einsum = b.AddNode("ein", "Einsum", { "x", "w" }, { "y" });
    einsum.AddAttribute("equation", std::string("bkm,kn->bmn"));

    std::vector<double> x_vals(static_cast<size_t>(B * K * M));
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t m = 0; m < M; ++m) {
            x_vals[static_cast<size_t>(k * M + m)]       = 0.0625 * static_cast<double>((k + m) % 7 + 1);
            x_vals[static_cast<size_t>((K + k) * M + m)] = -0.0625 * static_cast<double>((k * 3 + m) % 9 + 1);
        }
    }
    const Tensor    x_t = MakeTensor(kFloat16, { B, K, M }, x_vals);
    const TensorMap frame{
        { "x", x_t }
    };
    const auto ref      = RefMatMul(Values(x_t), Values(inits.at("w")), {}, {}, B, M, K, N, true, false);
    const auto auto_res = RunAndInspect(b.Build(), frame, inits, 8, "matmul_mmt4d_constant");
    EXPECT_EQ(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::SplitK));
    EXPECT_GE(auto_res.schedule.split_k, 2);
    EXPECT_GE(auto_res.schedule.m_tile, 32);
    EXPECT_EQ(auto_res.schedule.m_threads, 1);
    ExpectTensorNear(auto_res.outputs.at("y"), kFloat16, { B, M, N }, ref, 5e-2, 1e-2);
}

TEST(DenseKBlocking, QuantizedConvWithBinaryResidualAddAppliesResidualOnceUnderKBlocking) {
    using namespace core::dtype;

    // 1x1 INT8 Conv + Add fusion (`pd_op.conv2d_im2col_mmt4d_with_binary`,
    // out-of-place `out_rhs` with `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT`) with large IC = 8192.
    constexpr int64_t H = 4, W = 4, IC = 8192, OC = 64;
    const Dims        xshape{ 1, H, W, IC }, yshape{ 1, H, W, OC };
    GraphBuilder      b("conv_add_i8");
    TensorMap         inits;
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
    const Tensor    x_t   = MakeTensor(kInt8, xshape, DeterministicValues(H * W * IC, 1.0, 15, 7, 33));
    const Tensor    res_t = MakeTensor(kFloat32, yshape, DeterministicValues(H * W * OC, 0.25, 11, 5, 34));
    const TensorMap frame{
        { "x",             x_t   },
        { "residual_real", res_t },
    };
    const auto conv_real_ref =
        RefQuantConvND(Values(x_t), Values(inits.at("w")), Values(inits.at("bias")), { H, W }, { H, W }, { 1, 1 },
                       { 1, 1 }, { 1, 1 }, { 0, 0, 0, 0 }, IC, OC, 0.0625, 3, 0.03125, 0, kFloat32);
    const auto          res_vals = Values(res_t);
    std::vector<double> ref(conv_real_ref.size(), 0.0);
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r_q   = std::clamp(std::nearbyint(res_vals[i] / 0.125) + 7.0, -128.0, 127.0);
        const double r_dec = (r_q - 7.0) * 0.125;
        ref[i]             = std::clamp(std::nearbyint((conv_real_ref[i] + r_dec) / 0.25) - 6.0, -128.0, 127.0);
    }
    const auto auto_res = RunAndInspect(b.Build(), frame, inits, 4, "conv_nd_mmt4d_int8_with_binary");
    EXPECT_NE(auto_res.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
    ExpectTensorNear(auto_res.outputs.at("y"), kInt8, yshape, ref, 1.0);

    // FP16 ConstantMatMul + Residual Add (`pd_op.matmul_mmt4d_constant_with_binary`)
    // with large K = 6144 and small M/N (SplitK across K1/K3/host).
    {
        constexpr int64_t M = 8, K = 6144, N = 32;
        GraphBuilder      mb("matmul_add_f16");
        TensorMap         m_inits;
        mb.AddInput("x", { M, K }, kFloat16);
        mb.AddInput("res", { M, N }, kFloat16);
        AddInitializer(mb, m_inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 35));
        AddInitializer(mb, m_inits, "bias", kFloat16, { N }, DeterministicValues(N, 0.0625, 9, 4, 36));
        mb.AddTensor("mm_out", { M, N }, kFloat16);
        mb.AddTensor("mm_bias", { M, N }, kFloat16);
        mb.AddOutput("y", { M, N }, kFloat16);
        mb.AddNode("mm", "MatMul", { "x", "w" }, { "mm_out" });
        mb.AddNode("add_b", "Add", { "mm_out", "bias" }, { "mm_bias" });
        mb.AddNode("add_r", "Add", { "mm_bias", "res" }, { "y" });
        const Tensor    mx_t = MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.03125, 17, 8, 37));
        const Tensor    mr_t = MakeTensor(kFloat16, { M, N }, DeterministicValues(M * N, 0.125, 13, 6, 38));
        const TensorMap mm_frame{
            { "x",   mx_t },
            { "res", mr_t },
        };
        const auto m_ref =
            RefMatMul(Values(mx_t), Values(m_inits.at("w")), Values(m_inits.at("bias")), Values(mr_t), 1, M, K, N);
        const auto mm_auto = RunAndInspect(mb.Build(), mm_frame, m_inits, 4, "matmul_mmt4d_constant_with_binary");
        EXPECT_NE(mm_auto.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        ExpectTensorNear(mm_auto.outputs.at("y"), kFloat16, { M, N }, m_ref, 5e-2, 1e-2);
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
        GraphBuilder      b("dyn_aba_f16");
        TensorMap         inits;
        b.AddInput("x", { -1, K }, kFloat16);
        AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 51));
        b.AddOutput("y", { -1, N }, kFloat16);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "y" });
        const std::vector<TensorMap> frames{
            { { "x", MakeTensor(kFloat16, { 8, K }, DeterministicValues(8 * K, 0.03125, 17, 8, 52)) } },
            { { "x", MakeTensor(kFloat16, { 16, K }, DeterministicValues(16 * K, 0.03125, 19, 9, 53)) } },
            { { "x", MakeTensor(kFloat16, { 8, K }, DeterministicValues(8 * K, 0.03125, 13, 6, 54)) } },
        };
        const auto w_vals = Values(inits.at("w"));
        auto       g      = b.Build();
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
            const auto   ref = RefMatMul(Values(in_t), w_vals, {}, {}, 1, in_t.shape[0], K, N);
            ExpectTensorNear(got, kFloat16, { in_t.shape[0], N }, ref, 3e-2, 1e-2);
        }
        ASSERT_EQ(scheds.size(), 3u);
        EXPECT_EQ(scheds[0].k_mode, scheds[2].k_mode);
        EXPECT_EQ(scheds[0].m_tile, scheds[2].m_tile);
        EXPECT_EQ(scheds[0].n_tile, scheds[2].n_tile);
        EXPECT_EQ(scheds[0].k_tile, scheds[2].k_tile);
        EXPECT_EQ(scheds[0].split_k, scheds[2].split_k);
    }

    // 2. Same-shape rebind to a disjoint input/output buffer address on a live executor (asserts k_mode != None).
    {
        constexpr int64_t M = 8, K = 6144, N = 32;
        GraphBuilder      b("rebind_addr_f16");
        TensorMap         inits;
        b.AddInput("x", { M, K }, kFloat16);
        AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 61));
        b.AddOutput("y", { M, N }, kFloat16);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "y" });
        Tensor     t1   = MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.03125, 17, 8, 62));
        Tensor     t2   = MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.03125, 19, 9, 63));
        const auto ref2 = RefMatMul(Values(t2), Values(inits.at("w")), {}, {}, 1, M, K, N);

        auto g = b.Build();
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
            framework::SpineGraphIOTensor in_v(framework::SpineTensorInfo(in_t.dtype, in_t.shape), in_t.bytes.data());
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
        ExpectTensorNear(out2, kFloat16, { M, N }, ref2, 3e-2, 1e-2);
    }

    // 3. Non-compact pitched view into large-K ConstantMatMul FP16 (asserts physical stride == K+64 AND k_mode != None).
    {
        constexpr int64_t M = 8, K = 6144, N = 32;
        GraphBuilder      b("pitched_k_f16");
        TensorMap         inits;
        b.AddInput("x_wide", { M, K + 64 }, kFloat16);
        AddInitializer(b, inits, "splits", kInt64, { 2 }, { static_cast<double>(K), 64.0 });
        AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.03125, 15, 7, 71));
        b.AddTensor("x_main", { M, K }, kFloat16);
        b.AddOutput("x_tail", { M, 64 }, kFloat16);
        b.AddOutput("y", { M, N }, kFloat16);
        auto & split = b.AddNode("split", "Split", { "x_wide", "splits" }, { "x_main", "x_tail" });
        split.AddAttribute("axis", 1);
        b.AddNode("mm", "MatMul", { "x_main", "w" }, { "y" });
        const Tensor x_wide =
            MakeTensor(kFloat16, { M, K + 64 }, DeterministicValues(M * (K + 64), 0.03125, 17, 8, 72));
        const auto          xw_vals = Values(x_wide);
        std::vector<double> xm_vals(static_cast<size_t>(M * K));
        for (int64_t m = 0; m < M; ++m) {
            std::copy_n(xw_vals.begin() + m * (K + 64), K, xm_vals.begin() + m * K);
        }
        const auto ref = RefMatMul(xm_vals, Values(inits.at("w")), {}, {}, 1, M, K, N);

        auto g = b.Build();
        attach_inits(*g, inits);
        backend::SpineExecutorConfiguration cfg;
        cfg.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
        cfg.runtime.num_threads               = 4;
        cfg.default_impl.dense_accuracy_level = 1;
        const auto arch = SpineCoreArchID(spert::backend_info(cfg.runtime.backend_handle).core_arch_id);
        SpineCoreInfo::GetSpineCoreArchInfo(cfg.runtime.core_arch_info, arch);
        auto exec = backend::CreateSpineGraphExecutor(std::move(g), cfg);
        exec->Compile();

        framework::SpineGraphIOTensor in_v(framework::SpineTensorInfo(x_wide.dtype, x_wide.shape),
                                           const_cast<uint8_t *>(x_wide.bytes.data()));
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
        ExpectTensorNear(got_y, kFloat16, { M, N }, ref, 3e-2, 1e-2);
    }
}

TEST(DenseKBlocking, TiledDoubleBufferedSplitKMatchesReferenceAndRespectsL2Cap) {
    using namespace core::dtype;
    namespace detail = operator_impl::detail;

    // 1. Roofline verification: when full-output Split-K partials exceed cluster L2 usable capacity,
    //    `allow_tiled_split_k = true` chooses macro-blocked double-buffered SplitK with
    //    `2 * partials_buf <= l2_usable` and `(m_macro < M || n_macro < N)` on both K3 A100 and K1 A60.
    {
        struct TiledRooflineCase {
            SpineCoreArchID arch;
            int64_t         tcm_bytes;
            int64_t         mb, nb, kb, acc_tile_bytes;
            int64_t         M, N, K, threads, elem_bytes, partials_budget;
        };

        const std::vector<TiledRooflineCase> cases = {
            { SpineCoreArchID::CoreArchA100, 384 * 1024, 16, 32, 8, 2048, 112, 480,  8192,  4, 2, 768 * 1024      },
            { SpineCoreArchID::CoreArchA60,  128 * 1024, 8,  16, 8, 512,  48,  992,  16384, 4, 1, 4 * 1024 * 1024 },
            { SpineCoreArchID::CoreArchA60,  128 * 1024, 8,  16, 4, 512,  48,  1504, 8192,  4, 2, 4 * 1024 * 1024 },
        };
        for (size_t idx = 0; idx < cases.size(); ++idx) {
            const auto & tc   = cases[idx];
            auto         a_sz = [=](int64_t mt, int64_t kt) {
                return detail::Align(mt * detail::CeilDivide(kt, tc.kb) * tc.kb * tc.elem_bytes);
            };
            auto b_sz = [=](int64_t nt, int64_t kt) {
                return detail::Align(detail::CeilDivide(nt, tc.nb) * tc.nb * detail::CeilDivide(kt, tc.kb) * tc.kb *
                                     tc.elem_bytes);
            };
            auto meta = [=](int64_t, int64_t) {
                return detail::Align(tc.N * 4);
            };

            DenseAnalysisOptions opts;
            opts.element_bytes           = tc.elem_bytes;
            opts.allow_2d_grid           = true;
            opts.allow_shared_packed_a   = true;
            opts.allow_a_cache           = true;
            opts.allow_seq_k             = true;
            opts.allow_split_k           = true;
            opts.allow_tiled_split_k     = true;
            opts.acc_tile_bytes          = tc.acc_tile_bytes;
            opts.split_k_partials_budget = tc.partials_budget;
            opts.k_align                 = tc.kb;
            MatMulTileAnalysis analysis(tc.M, tc.N, tc.K, tc.threads, a_sz, b_sz, tc.tcm_bytes, tc.arch, meta, {},
                                        opts);
            MatMulTileConfig   cfg{ tc.mb, tc.nb, tc.kb, 1, 1, 1, DenseKMode::None, false };
            analysis.BestTileConfig(cfg);
            EXPECT_EQ(cfg.k_mode, DenseKMode::SplitK) << "case " << idx;
            EXPECT_GE(cfg.split_k, 2) << "case " << idx;
            EXPECT_TRUE(cfg.m_macro < tc.M || cfg.n_macro < tc.N)
                << "case " << idx << ": expected macro-tiled SplitK, got m_macro=" << cfg.m_macro
                << " n_macro=" << cfg.n_macro;
            const int64_t macro_buf = detail::CeilDivide(cfg.m_macro, tc.mb) * detail::CeilDivide(cfg.n_macro, tc.nb) *
                                      tc.acc_tile_bytes * cfg.split_k;
            const int64_t l2_usable = (::spacemit::core::GetTargetHardwareProfile(tc.arch).cluster_l2_bytes * 3) / 4;
            EXPECT_LE(2 * macro_buf, l2_usable) << "case " << idx;

            // With `allow_tiled_split_k = false`, single-shot SplitK retains full (M, N) macro bounds.
            opts.allow_tiled_split_k = false;
            MatMulTileAnalysis no_tile_an(tc.M, tc.N, tc.K, tc.threads, a_sz, b_sz, tc.tcm_bytes, tc.arch, meta, {},
                                          opts);
            MatMulTileConfig   no_tile_cfg{ tc.mb, tc.nb, tc.kb, 1, 1, 1, DenseKMode::None, false };
            no_tile_an.BestTileConfig(no_tile_cfg);
            if (no_tile_cfg.k_mode == DenseKMode::SplitK) {
                EXPECT_EQ(no_tile_cfg.m_macro, tc.M) << "case " << idx;
                EXPECT_EQ(no_tile_cfg.n_macro, tc.N) << "case " << idx;
            }
        }
    }

    // 2. End-to-end ConstantMatMul FP16 (M=112, N=992, K=8192, t=4) — triggers multi-macro double-buffered
    //    Split-K on K3 A100 & K1 A60; verifies match against reference across repeated concurrent runs.
    {
        constexpr int64_t M = 112, N = 992, K = 8192;
        auto              make_f16 = [&]() {
            GraphBuilder b("tiled_splitk_f16");
            TensorMap    inits;
            b.AddInput("x", { M, K }, kFloat16);
            AddInitializer(b, inits, "w", kFloat16, { K, N }, DeterministicValues(K * N, 0.015625, 17, 8, 91));
            AddInitializer(b, inits, "bias", kFloat16, { N }, DeterministicValues(N, 0.125, 11, 5, 92));
            b.AddOutput("y", { M, N }, kFloat16);
            b.AddNode("gemm", "Gemm", { "x", "w", "bias" }, { "y" });
            return std::make_pair(b.Build(), std::move(inits));
        };
        const Tensor    x_t = MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.015625, 15, 7, 93));
        const TensorMap frame{
            { "x", x_t }
        };
        const auto [g0, inits0] = make_f16();
        const auto ref = RefMatMul(Values(x_t), Values(inits0.at("w")), Values(inits0.at("bias")), {}, 1, M, K, N);
        for (int iter = 0; iter < 3; ++iter) {
            auto [g, inits]  = make_f16();
            const auto tiled = RunAndInspect(std::move(g), frame, inits, 4, "matmul_mmt4d_constant");
            EXPECT_NE(tiled.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
            if (tiled.schedule.k_mode == static_cast<uint8_t>(DenseKMode::SplitK)) {
                EXPECT_TRUE(tiled.schedule.m_macro < M || tiled.schedule.n_macro < N)
                    << "m_macro=" << tiled.schedule.m_macro << " n_macro=" << tiled.schedule.n_macro;
            }
            ExpectTensorNear(tiled.outputs.at("y"), kFloat16, { M, N }, ref, 6e-2, 1e-2);
        }
    }

    // 3. End-to-end ConstantMatMul INT8 (M=1008, N=64, K=16384, t=8) — matches quantized reference.
    {
        constexpr int64_t M = 1008, N = 64, K = 16384;
        GraphBuilder      b("tiled_splitk_i8");
        TensorMap         inits;
        b.AddInput("xq", { M, K }, kInt8);
        AddInitializer(b, inits, "xs", kFloat32, {}, { 0.05 });
        AddInitializer(b, inits, "xz", kInt8, {}, { 3.0 });
        AddInitializer(b, inits, "wq", kInt8, { K, N }, DeterministicValues(K * N, 1.0, 13, 6, 94));
        AddInitializer(b, inits, "ws", kFloat32, {}, { 0.04 });
        AddInitializer(b, inits, "wz", kInt8, {}, { 0.0 });
        AddInitializer(b, inits, "ys", kFloat32, {}, { 0.5 });
        AddInitializer(b, inits, "yz", kInt8, {}, { -4.0 });
        b.AddTensor("x", { M, K }, kFloat32);
        b.AddTensor("w", { K, N }, kFloat32);
        b.AddTensor("y", { M, N }, kFloat32);
        b.AddOutput("yq", { M, N }, kInt8);
        b.AddNode("dqx", "DequantizeLinear", { "xq", "xs", "xz" }, { "x" });
        b.AddNode("dqw", "DequantizeLinear", { "wq", "ws", "wz" }, { "w" });
        b.AddNode("mm", "MatMul", { "x", "w" }, { "y" });
        b.AddNode("qy", "QuantizeLinear", { "y", "ys", "yz" }, { "yq" });
        const Tensor    xq_t = MakeTensor(kInt8, { M, K }, DeterministicValues(M * K, 1.0, 15, 7, 95));
        const TensorMap frame{
            { "xq", xq_t }
        };
        const auto ref   = RefQuantMatMul(Values(xq_t), Values(inits.at("wq")), M, K, N, 0.05, 3, 0.04, 0, 0.5, -4);
        const auto tiled = RunAndInspect(b.Build(), frame, inits, 8, "matmul_mmt4d_constant_int8");
        EXPECT_NE(tiled.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        ExpectTensorNear(tiled.outputs.at("yq"), kInt8, { M, N }, ref, 1.0);
    }

    // 4. End-to-end RuntimeMatMul FP16 (M=48, N=992, K=8192, t=4) under Tiled SplitK (N-tiling).
    {
        constexpr int64_t M = 48, N = 992, K = 8192;
        GraphBuilder      b("tiled_splitk_rt_f16");
        TensorMap         inits;
        b.AddInput("a", { M, K }, kFloat16);
        b.AddInput("b", { K, N }, kFloat16);
        b.AddOutput("y", { M, N }, kFloat16);
        b.AddNode("mm", "MatMul", { "a", "b" }, { "y" });
        const Tensor    a_t = MakeTensor(kFloat16, { M, K }, DeterministicValues(M * K, 0.015625, 17, 8, 96));
        const Tensor    b_t = MakeTensor(kFloat16, { K, N }, DeterministicValues(K * N, 0.015625, 15, 7, 97));
        const TensorMap frame{
            { "a", a_t },
            { "b", b_t },
        };
        const auto ref   = RefMatMul(Values(a_t), Values(b_t), {}, {}, 1, M, K, N);
        const auto tiled = RunAndInspect(b.Build(), frame, inits, 4, "matmul_mmt4d");
        EXPECT_NE(tiled.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        ExpectTensorNear(tiled.outputs.at("y"), kFloat16, { M, N }, ref, 6e-2, 1e-2);
    }
}

TEST(DenseKBlocking, Conv1dMmt4dAndDirectKBlockingCoverAllDtypesAndGeometries) {
    using namespace core::dtype;
    const auto backend = spert::backend_info(spert::default_backend());
    const bool k3      = SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchA100 && backend.vlen == 128;
    const bool k1      = (SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchA60 ||
                     SpineCoreArchID(backend.core_arch_id) == SpineCoreArchID::CoreArchX100) &&
                    backend.vlen == 32;

    // 1. Conv1D MMT4D FP32 & FP16 (with_im2col == true, kw=3/5, stride, dilation, pad, groups=2, AND icg < kb -> None).
    struct Float1dCase {
        DLDataType dtype;
        int64_t    w, ic, oc, kw, stride, dil, pad, groups;
        bool       expect_kblock;
    };

    const std::vector<Float1dCase> float_cases = {
        { kFloat32, 24,  512,  48,  3, 1, 1, 1, 1, true  },
        { kFloat16, 256, 1024, 192, 5, 2, 2, 4, 1, true  },
        { kFloat16, 256, 2048, 384, 3, 1, 1, 1, 2, true  },
        { kFloat16, 24,  4,    32,  3, 1, 1, 1, 1, false },
    };
    for (size_t idx = 0; idx < float_cases.size(); ++idx) {
        const auto &  tc  = float_cases[idx];
        const int64_t ow  = (tc.w + 2 * tc.pad - tc.dil * (tc.kw - 1) - 1) / tc.stride + 1;
        const int64_t icg = tc.ic / tc.groups;
        GraphBuilder  b("conv1d_f");
        TensorMap     inits;
        b.AddInput("x", { 1, tc.w, tc.ic }, tc.dtype);
        AddInitializer(
            b, inits, "w", tc.dtype, { tc.oc, icg, tc.kw },
            DeterministicValues(static_cast<size_t>(tc.oc * icg * tc.kw), 0.03125, 15, 7, 100 + static_cast<int>(idx)));
        AddInitializer(b, inits, "bias", tc.dtype, { tc.oc },
                       DeterministicValues(static_cast<size_t>(tc.oc), 0.125, 9, 4, 110 + static_cast<int>(idx)));
        b.AddOutput("y", { 1, ow, tc.oc }, tc.dtype);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "bias" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ tc.kw });
        conv.AddAttribute("strides", Dims{ tc.stride });
        conv.AddAttribute("dilations", Dims{ tc.dil });
        conv.AddAttribute("pads", Dims{ tc.pad, tc.pad });
        conv.AddAttribute("group", static_cast<int>(tc.groups));
        const Tensor x_t = MakeTensor(
            tc.dtype, { 1, tc.w, tc.ic },
            DeterministicValues(static_cast<size_t>(tc.w * tc.ic), 0.03125, 17, 8, 120 + static_cast<int>(idx)));
        const TensorMap frame{
            { "x", x_t }
        };
        const auto ref = RefConvND(Values(x_t), Values(inits.at("w")), Values(inits.at("bias")), { tc.w }, { ow },
                                   { tc.kw }, { tc.stride }, { tc.dil }, { tc.pad, tc.pad }, tc.ic, tc.oc, tc.groups);
        const auto opt = RunAndInspect(b.Build(), frame, inits, 4, "conv_nd_mmt4d");
        if (tc.expect_kblock) {
            EXPECT_NE(opt.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None)) << "float1d case " << idx;
            EXPECT_TRUE(opt.schedule.fused_im2col_kslice) << "float1d case " << idx;
        } else {
            EXPECT_EQ(opt.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None)) << "small icg must stay None";
        }
        const double atol = (tc.dtype == kFloat16) ? 6e-2 : 1e-3;
        const double rtol = (tc.dtype == kFloat16) ? 1e-2 : 1e-4;
        ExpectTensorNear(opt.outputs.at("y"), tc.dtype, { 1, ow, tc.oc }, ref, atol, rtol);
    }

    // 2. Conv1D INT8: covers BOTH `conv1d_direct_int8` (1x{3,5,7,11} s1 on K3/K1, d=1 & d=2, requant + dequant f32/f16)
    //    AND `conv_nd_mmt4d_int8` (s=2 / kw=9 / icg < kb -> None).
    struct Int81dCase {
        int64_t    w, ic, oc, kw, stride, dil, pad;
        DLDataType out_dt;
        bool       expect_kblock;
    };

    const std::vector<Int81dCase> i8_cases = {
        { 19,  1024, 64,  3,  1, 1, 1, kInt8,    true  },
        { 17,  1024, 64,  5,  1, 1, 2, kFloat32, true  },
        { 21,  1024, 64,  7,  1, 1, 3, kFloat16, true  },
        { 23,  1024, 64,  11, 1, 1, 5, kInt8,    true  },
        { 256, 4096, 128, 5,  1, 2, 4, kInt8,    true  },
        { 20,  512,  64,  3,  2, 1, 1, kInt8,    true  },
        { 16,  4,    32,  3,  2, 1, 1, kInt8,    false },
    };
    for (size_t idx = 0; idx < i8_cases.size(); ++idx) {
        const auto &  tc       = i8_cases[idx];
        const int64_t ow       = (tc.w + 2 * tc.pad - tc.dil * (tc.kw - 1) - 1) / tc.stride + 1;
        const bool    fixed_kw = (tc.kw == 3 || tc.kw == 5 || tc.kw == 7 || tc.kw == 11);
        const bool    direct   = fixed_kw && tc.stride == 1 && (k3 || (k1 && tc.dil == 1));
        const char *  disp     = direct ? "conv1d_direct_int8" : "conv_nd_mmt4d_int8";
        GraphBuilder  b("conv1d_i8");
        TensorMap     inits;
        const bool    is_dq = (tc.out_dt != kInt8);
        const Dims    xsh{ 1, tc.w, tc.ic }, ysh{ 1, ow, tc.oc }, wsh{ tc.oc, tc.ic, tc.kw };
        b.AddInput("xq", xsh, kInt8);
        AddInitializer(b, inits, "xs", kFloat32, {}, { 0.0625 });
        AddInitializer(b, inits, "xz", kInt8, {}, { 3.0 });
        AddInitializer(
            b, inits, "wq", kInt8, wsh,
            DeterministicValues(static_cast<size_t>(tc.oc * tc.ic * tc.kw), 1.0, 11, 5, 130 + static_cast<int>(idx)));
        AddInitializer(b, inits, "ws", kFloat32, {}, { 0.03125 });
        AddInitializer(b, inits, "wz", kInt8, {}, { 0.0 });
        AddInitializer(b, inits, "bias", kFloat32, { tc.oc },
                       DeterministicValues(static_cast<size_t>(tc.oc), 0.125, 9, 4, 140 + static_cast<int>(idx)));
        b.AddTensor("x", xsh, kFloat32);
        b.AddTensor("w", wsh, kFloat32);
        b.AddNode("dqx", "DequantizeLinear", { "xq", "xs", "xz" }, { "x" });
        b.AddNode("dqw", "DequantizeLinear", { "wq", "ws", "wz" }, { "w" });
        if (is_dq) {
            if (tc.out_dt == kFloat16) {
                b.AddTensor("y32", ysh, kFloat32);
                b.AddOutput("y", ysh, kFloat16);
                auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "bias" }, { "y32" });
                conv.OpDomain() = framework::kMSInternalNHWCDomain;
                conv.AddAttribute("kernel_shape", Dims{ tc.kw });
                conv.AddAttribute("strides", Dims{ tc.stride });
                conv.AddAttribute("dilations", Dims{ tc.dil });
                conv.AddAttribute("pads", Dims{ tc.pad, tc.pad });
                auto & cast = b.AddNode("cast", "Cast", { "y32" }, { "y" });
                cast.AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
            } else {
                b.AddOutput("y", ysh, kFloat32);
                auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "bias" }, { "y" });
                conv.OpDomain() = framework::kMSInternalNHWCDomain;
                conv.AddAttribute("kernel_shape", Dims{ tc.kw });
                conv.AddAttribute("strides", Dims{ tc.stride });
                conv.AddAttribute("dilations", Dims{ tc.dil });
                conv.AddAttribute("pads", Dims{ tc.pad, tc.pad });
            }
        } else {
            AddInitializer(b, inits, "ys", kFloat32, {}, { 0.5 });
            AddInitializer(b, inits, "yz", kInt8, {}, { -5.0 });
            b.AddTensor("y32", ysh, kFloat32);
            b.AddOutput("y", ysh, kInt8);
            auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "bias" }, { "y32" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("kernel_shape", Dims{ tc.kw });
            conv.AddAttribute("strides", Dims{ tc.stride });
            conv.AddAttribute("dilations", Dims{ tc.dil });
            conv.AddAttribute("pads", Dims{ tc.pad, tc.pad });
            b.AddNode("qy", "QuantizeLinear", { "y32", "ys", "yz" }, { "y" });
        }
        const Tensor xq_t =
            MakeTensor(kInt8, { 1, tc.w, tc.ic },
                       DeterministicValues(static_cast<size_t>(tc.w * tc.ic), 1.0, 15, 7, 150 + static_cast<int>(idx)));
        const TensorMap frame{
            { "xq", xq_t }
        };
        const auto ref = RefQuantConvND(Values(xq_t), Values(inits.at("wq")), Values(inits.at("bias")), { tc.w },
                                        { ow }, { tc.kw }, { tc.stride }, { tc.dil }, { tc.pad, tc.pad }, tc.ic, tc.oc,
                                        0.0625, 3, 0.03125, 0, tc.out_dt, 0.5, -5);
        const auto opt = RunAndInspect(b.Build(), frame, inits, 4, disp);
        if (tc.expect_kblock) {
            EXPECT_NE(opt.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None))
                << "i8 1D case " << idx << " (" << disp << ")";
        } else {
            EXPECT_EQ(opt.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None)) << "small icg must stay None";
        }
        const double atol = (tc.out_dt == kInt8) ? 1.0 : ((tc.out_dt == kFloat16) ? 6e-2 : 1e-3);
        const double rtol = (tc.out_dt == kInt8) ? 0.0 : ((tc.out_dt == kFloat16) ? 1e-2 : 1e-4);
        ExpectTensorNear(opt.outputs.at("y"), tc.out_dt, { 1, ow, tc.oc }, ref, atol, rtol);
    }
}

TEST(DenseKBlocking, Conv3dMmt4dFusedKSliceMatchesReferenceAndKeepsSmallIcgNone) {
    using namespace core::dtype;

    // 1. 3D Conv FP16 (3x3x3, pad=1, large K=27*128=3456) & FP32 (1x3x3, stride=(1,2,2), dil=(1,2,2)) & small icg<kb.
    struct Conv3dFloatCase {
        DLDataType dtype;
        Dims       in_spatial, kernel, strides, dils, pads;
        int64_t    ic, oc, groups;
        bool       expect_kblock;
    };

    const std::vector<Conv3dFloatCase> f3d_cases = {
        { kFloat16, { 4, 8, 8 }, { 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1, 1, 1, 1 }, 192, 192, 1, true  },
        { kFloat32, { 2, 6, 6 }, { 1, 3, 3 }, { 1, 2, 2 }, { 1, 2, 2 }, { 0, 2, 2, 0, 2, 2 }, 256, 64,  1, true  },
        { kFloat16, { 4, 8, 8 }, { 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1, 1, 1, 1 }, 384, 384, 2, true  },
        { kFloat16, { 4, 5, 5 }, { 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1, 1, 1, 1 }, 3,   32,  1, false },
    };
    for (size_t idx = 0; idx < f3d_cases.size(); ++idx) {
        const auto & tc = f3d_cases[idx];
        Dims         out_sp(3);
        for (int d = 0; d < 3; ++d) {
            out_sp[d] =
                (tc.in_spatial[d] + tc.pads[d] + tc.pads[d + 3] - tc.dils[d] * (tc.kernel[d] - 1) - 1) / tc.strides[d] +
                1;
        }
        const int64_t icg = tc.ic / tc.groups;
        const Dims    xsh{ 1, tc.in_spatial[0], tc.in_spatial[1], tc.in_spatial[2], tc.ic };
        const Dims    ysh{ 1, out_sp[0], out_sp[1], out_sp[2], tc.oc };
        const Dims    wsh{ tc.oc, icg, tc.kernel[0], tc.kernel[1], tc.kernel[2] };
        const size_t  w_elems = static_cast<size_t>(tc.oc * icg * tc.kernel[0] * tc.kernel[1] * tc.kernel[2]);
        const size_t  x_elems = static_cast<size_t>(tc.in_spatial[0] * tc.in_spatial[1] * tc.in_spatial[2] * tc.ic);
        GraphBuilder  b("conv3d_f");
        TensorMap     inits;
        b.AddInput("x", xsh, tc.dtype);
        AddInitializer(b, inits, "w", tc.dtype, wsh,
                       DeterministicValues(w_elems, 0.015625, 13, 6, 200 + static_cast<int>(idx)));
        AddInitializer(b, inits, "bias", tc.dtype, { tc.oc },
                       DeterministicValues(static_cast<size_t>(tc.oc), 0.125, 9, 4, 210 + static_cast<int>(idx)));
        b.AddOutput("y", ysh, tc.dtype);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "bias" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", tc.kernel);
        conv.AddAttribute("strides", tc.strides);
        conv.AddAttribute("dilations", tc.dils);
        conv.AddAttribute("pads", tc.pads);
        conv.AddAttribute("group", static_cast<int>(tc.groups));
        const Tensor x_t =
            MakeTensor(tc.dtype, xsh, DeterministicValues(x_elems, 0.03125, 15, 7, 220 + static_cast<int>(idx)));
        const TensorMap frame{
            { "x", x_t }
        };
        const auto ref = RefConvND(Values(x_t), Values(inits.at("w")), Values(inits.at("bias")), tc.in_spatial, out_sp,
                                   tc.kernel, tc.strides, tc.dils, tc.pads, tc.ic, tc.oc, tc.groups);
        const auto opt = RunAndInspect(b.Build(), frame, inits, 4, "conv_nd_mmt4d");
        if (tc.expect_kblock) {
            EXPECT_NE(opt.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None)) << "conv3d case " << idx;
            EXPECT_TRUE(opt.schedule.fused_im2col_kslice) << "conv3d case " << idx;
        } else {
            EXPECT_EQ(opt.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None)) << "icg<kb must stay None";
        }
        const double atol = (tc.dtype == kFloat16) ? 6e-2 : 1e-3;
        const double rtol = (tc.dtype == kFloat16) ? 1e-2 : 1e-4;
        ExpectTensorNear(opt.outputs.at("y"), tc.dtype, ysh, ref, atol, rtol);
    }

    // 2. 3D Conv INT8 requant (3x3x3, IC=384, OC=192 -> K=10368, im2col=2.53 MiB > L2).
    {
        constexpr int64_t D = 4, H = 8, W = 8, IC = 384, OC = 192;
        const Dims        xsh{ 1, D, H, W, IC }, ysh{ 1, D, H, W, OC }, wsh{ OC, IC, 3, 3, 3 };
        GraphBuilder      b("conv3d_i8");
        TensorMap         inits;
        b.AddInput("xq", xsh, kInt8);
        AddInitializer(b, inits, "xs", kFloat32, {}, { 0.05 });
        AddInitializer(b, inits, "xz", kInt8, {}, { 2.0 });
        AddInitializer(b, inits, "wq", kInt8, wsh,
                       DeterministicValues(static_cast<size_t>(OC * IC * 27), 1.0, 11, 5, 230));
        AddInitializer(b, inits, "ws", kFloat32, {}, { 0.04 });
        AddInitializer(b, inits, "wz", kInt8, {}, { 0.0 });
        AddInitializer(b, inits, "ys", kFloat32, {}, { 0.5 });
        AddInitializer(b, inits, "yz", kInt8, {}, { -3.0 });
        b.AddTensor("x", xsh, kFloat32);
        b.AddTensor("w", wsh, kFloat32);
        b.AddTensor("y", ysh, kFloat32);
        b.AddOutput("yq", ysh, kInt8);
        b.AddNode("dqx", "DequantizeLinear", { "xq", "xs", "xz" }, { "x" });
        b.AddNode("dqw", "DequantizeLinear", { "wq", "ws", "wz" }, { "w" });
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 3, 3, 3 });
        conv.AddAttribute("pads", Dims{ 1, 1, 1, 1, 1, 1 });
        b.AddNode("qy", "QuantizeLinear", { "y", "ys", "yz" }, { "yq" });
        const Tensor xq_t =
            MakeTensor(kInt8, xsh, DeterministicValues(static_cast<size_t>(D * H * W * IC), 1.0, 15, 7, 231));
        const TensorMap frame{
            { "xq", xq_t }
        };
        const auto ref =
            RefQuantConvND(Values(xq_t), Values(inits.at("wq")), {}, { D, H, W }, { D, H, W }, { 3, 3, 3 }, { 1, 1, 1 },
                           { 1, 1, 1 }, { 1, 1, 1, 1, 1, 1 }, IC, OC, 0.05, 2, 0.04, 0, kInt8, 0.5, -3);
        const auto opt = RunAndInspect(b.Build(), frame, inits, 4, "conv_nd_mmt4d_int8");
        EXPECT_NE(opt.schedule.k_mode, static_cast<uint8_t>(DenseKMode::None));
        EXPECT_TRUE(opt.schedule.fused_im2col_kslice);
        ExpectTensorNear(opt.outputs.at("yq"), kInt8, ysh, ref, 1.0);
    }
}

}  // namespace
}  // namespace spacemit::test
