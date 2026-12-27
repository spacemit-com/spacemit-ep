// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_ext.h"
#include <algorithm>
#include <array>
#include <benchmark/benchmark.h>
#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

using mlir::speir::spekernel_ext::Panel;

namespace ext    = mlir::speir::spekernel_ext;
namespace kernel = mlir::speir::spekernel;

namespace {
template <typename T> const char * Dtype() {
    return std::is_same_v<T, float> ? "FP32" : "FP16";
}

template <typename T> bool Equal(const std::vector<T> & a, const std::vector<T> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (static_cast<float>(a[i]) != static_cast<float>(b[i])) {
            return false;
        }
    }
    return true;
}

template <typename T, bool RVV, int KH, int KW, int SH, int SW>
void Col2im(benchmark::State & state, int64_t c, bool streaming) {
    constexpr int64_t  H = 8, W = 8, TAPS = KH * KW, OH = (H - 1) * SH + KH, OW = (W - 1) * SW + KW;
    std::vector<T>     col(H * W * TAPS * c, static_cast<T>(0.125f));
    std::vector<float> acc(OH * OW * c, 0.0f), ref = acc;
    ext::scalar::spe_col2im_2d_nc<T, float, KH, KW, SH, SW>(col.data(), ref.data(), { H, W }, { 0, 0 }, { H, W },
                                                            { W * TAPS * c, TAPS * c, c }, 0, TAPS, { 0, 0 },
                                                            { OH, OW }, { OW * c, c }, c, 0, 0);
    auto run = [&]() {
        for (int64_t t = 0; t < TAPS; t += streaming ? 1 : TAPS) {
            const int64_t count = streaming ? 1 : TAPS;
            if constexpr (RVV) {
                ext::rvv::spe_col2im_2d_nc<T, float, KH, KW, SH, SW>(col.data() + t * c, acc.data(), { H, W }, { 0, 0 },
                                                                     { H, W }, { W * TAPS * c, TAPS * c, c }, t, count,
                                                                     { 0, 0 }, { OH, OW }, { OW * c, c }, c, 0, 0);
            } else {
                ext::scalar::spe_col2im_2d_nc<T, float, KH, KW, SH, SW>(
                    col.data() + t * c, acc.data(), { H, W }, { 0, 0 }, { H, W }, { W * TAPS * c, TAPS * c, c }, t,
                    count, { 0, 0 }, { OH, OW }, { OW * c, c }, c, 0, 0);
            }
        }
    };
    run();
    if (!Equal(acc, ref)) {
        state.SkipWithError("col2im correctness gate failed");
        return;
    }
    for (auto _ : state) {
        run();
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * H * W * TAPS * c);
}

template <typename T, bool RVV> void PackWeight(benchmark::State & state, int64_t kh, int64_t kw, int64_t c) {
    constexpr int64_t IC = 67, NB = 32, KB = 8;
    const int64_t     count = kh * kw * ((c + NB - 1) / NB) * ((IC + KB - 1) / KB) * NB * KB;
    std::vector<T>    weight(IC * c * kh * kw, static_cast<T>(0.125f)), packed(count), ref(count);
    ext::scalar::spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, NB, KB, true>>(
        weight.data(), Panel<T, NB, KB, true>(ref.data()), IC, c, kh, kw, 1);
    auto run = [&]() {
        if constexpr (RVV) {
            ext::rvv::spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, NB, KB, true>>(
                weight.data(), Panel<T, NB, KB, true>(packed.data()), IC, c, kh, kw, 1);
        } else {
            ext::scalar::spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, NB, KB, true>>(
                weight.data(), Panel<T, NB, KB, true>(packed.data()), IC, c, kh, kw, 1);
        }
    };
    run();
    if (!Equal(packed, ref)) {
        state.SkipWithError("weight pack correctness gate failed");
        return;
    }
    for (auto _ : state) {
        run();
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * (count + IC * c * kh * kw) * sizeof(T));
}

template <typename T, bool RVV> void LhsPack(benchmark::State & state, int64_t c) {
    constexpr int64_t M = 32, MB = 8, KB                                                        = 8;
    std::vector<T>    in(M * c, static_cast<T>(0.125f)), out(M * ((c + KB - 1) / KB) * KB), ref = out;
    T                 zero          = static_cast<T>(0);
    constexpr int64_t bytes         = sizeof(T);
    const auto        packed_grid   = std::array<int64_t, 2>{ (M + MB - 1) / MB, (c + KB - 1) / KB };
    const auto        packed_stride = std::array<int64_t, 2>{ ((c + KB - 1) / KB) * MB * KB * bytes, MB * KB * bytes };
    using InView                    = mlir::speir::ConstPackedPtr<T, mlir::speir::Tile2D<1, 1>>;
    using OutView                   = mlir::speir::PackedPtr<T, mlir::speir::Tile2D<MB, KB>>;
    kernel::scalar::spe_pack_v2(InView(in.data()), { c * bytes, bytes }, OutView(ref.data()), packed_stride, { M, c },
                                packed_grid, &zero);
    auto run = [&]() {
        if constexpr (RVV) {
            kernel::rvv::spe_pack_v2(InView(in.data()), { c * bytes, bytes }, OutView(out.data()), packed_stride,
                                     { M, c }, packed_grid, &zero);
        } else {
            kernel::scalar::spe_pack_v2(InView(in.data()), { c * bytes, bytes }, OutView(out.data()), packed_stride,
                                        { M, c }, packed_grid, &zero);
        }
    };
    run();
    if (!Equal(out, ref)) {
        state.SkipWithError("lhs pack correctness gate failed");
        return;
    }
    for (auto _ : state) {
        run();
        benchmark::ClobberMemory();
    }
}

template <typename T, bool RVV> void Finalize(benchmark::State & state, int64_t c) {
    std::vector<float> acc(64 * c, 0.5f), bias(c, 0.25f);
    std::vector<T>     out(64 * c), ref = out;
    ext::scalar::spe_conv2d_transpose_finalize<T>(acc.data(), bias.data(), ref.data(), { 8, 8 }, { 8 * c, c },
                                                  { 8 * c, c }, c, -2.0f, 2.0f);
    auto run = [&]() {
        if constexpr (RVV) {
            ext::rvv::spe_conv2d_transpose_finalize<T>(acc.data(), bias.data(), out.data(), { 8, 8 }, { 8 * c, c },
                                                       { 8 * c, c }, c, -2.0f, 2.0f);
        } else {
            ext::scalar::spe_conv2d_transpose_finalize<T>(acc.data(), bias.data(), out.data(), { 8, 8 }, { 8 * c, c },
                                                          { 8 * c, c }, c, -2.0f, 2.0f);
        }
    };
    run();
    if (!Equal(out, ref)) {
        state.SkipWithError("finalize correctness gate failed");
        return;
    }
    for (auto _ : state) {
        run();
        benchmark::ClobberMemory();
    }
}

template <typename T, bool RVV, int KH, int KW, int SH, int SW> void RegisterGeometry(const char * geometry) {
    for (const int c : { 3, 64 }) {
        const std::string suffix = std::string(geometry) + "/" + Dtype<T>() + "/C" + std::to_string(c);
        const std::string arch   = RVV ? "rvv/ConvTranspose/" : "scalar/ConvTranspose/";
        for (const bool streaming : { false, true }) {
            benchmark::RegisterBenchmark(
                (arch + (streaming ? "Col2imStream/" : "Col2imFull/") + suffix).c_str(),
                [=](benchmark::State & s) { Col2im<T, RVV, KH, KW, SH, SW>(s, c, streaming); });
        }
        benchmark::RegisterBenchmark((arch + "WeightPack/" + suffix).c_str(),
                                     [=](benchmark::State & s) { PackWeight<T, RVV>(s, KH, KW, c); });
    }
}

template <typename T, bool RVV> void Register() {
    RegisterGeometry<T, RVV, 2, 2, 2, 2>("K2S2");
    RegisterGeometry<T, RVV, 3, 3, 3, 3>("K3S3");
    RegisterGeometry<T, RVV, 4, 4, 4, 4>("K4S4");
    RegisterGeometry<T, RVV, 8, 8, 8, 8>("K8S8");
    RegisterGeometry<T, RVV, 1, 4, 1, 1>("K1X4S1X1");
    RegisterGeometry<T, RVV, 1, 8, 1, 8>("K1X8S1X8");
    for (const int c : { 3, 64 }) {
        const std::string suffix = std::string(Dtype<T>()) + "/C" + std::to_string(c);
        const std::string arch   = RVV ? "rvv/ConvTranspose/" : "scalar/ConvTranspose/";
        benchmark::RegisterBenchmark((arch + "LhsPack/" + suffix).c_str(),
                                     [=](benchmark::State & s) { LhsPack<T, RVV>(s, c); });
        benchmark::RegisterBenchmark((arch + "Finalize/" + suffix).c_str(),
                                     [=](benchmark::State & s) { Finalize<T, RVV>(s, c); });
    }
}

const bool registered = [] {
    Register<float, false>();
    Register<float, true>();
    Register<_spe_fp16_, false>();
    Register<_spe_fp16_, true>();
    return true;
}();
}  // namespace

BENCHMARK_MAIN();
