// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include "core/core.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"

using mlir::speir::spekernel_ext::Panel;

namespace {

constexpr size_t  kTargetSharedBytes    = 384 * 1024;
constexpr size_t  kBufferAlignment      = 64;
constexpr int64_t kInnerCount           = 100000;
// Scalar baselines are much slower than vector kernels; Google Benchmark
// repeats these bounded batches to meet its requested measurement duration.
constexpr int64_t kComparisonInnerCount = 1000;

size_t RuntimeSharedBytes() {
    const size_t reported = spert::backend_info().shared_mem_size;
    return reported > 0 ? std::min(reported, kTargetSharedBytes) : kTargetSharedBytes;
}

#if defined(SPACEMIT_SPEKERNEL_BENCH_IME2)
bool HasRuntimeIme2Vlen128() {
    const auto       backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, static_cast<SpineCoreArchID>(backend.core_arch_id));
    return backend.vlen == 128 && arch.fields.core_ext_info.fields.ime >= 2;
}
#endif

constexpr size_t AlignUp(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

constexpr size_t SharedFootprint(std::initializer_list<size_t> regions) {
    size_t bytes = kBufferAlignment - 1;
    for (const size_t region : regions) {
        bytes += AlignUp(region, kBufferAlignment);
    }
    return bytes;
}

class SharedArena {
  public:
    explicit SharedArena(spert::SharedBufferView buffer) :
        base_(static_cast<std::byte *>(buffer.data)),
        size_(buffer.size),
        valid_(buffer.data != nullptr) {}

    template <typename T> T * Allocate(size_t count) {
        if (!valid_ || count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            valid_ = false;
            return nullptr;
        }

        const uintptr_t address = reinterpret_cast<uintptr_t>(base_) + offset_;
        const size_t    padding = (kBufferAlignment - address % kBufferAlignment) % kBufferAlignment;
        const size_t    bytes   = count * sizeof(T);
        if (padding > size_ - offset_ || bytes > size_ - offset_ - padding) {
            valid_ = false;
            return nullptr;
        }

        offset_ += padding;
        T * result = reinterpret_cast<T *>(base_ + offset_);
        offset_ += bytes;
        return result;
    }

    bool valid() const { return valid_; }

  private:
    std::byte * base_   = nullptr;
    size_t      size_   = 0;
    size_t      offset_ = 0;
    bool        valid_  = false;
};

template <typename Kernel> void MeasureKernel(std::atomic<int64_t> & elapsed_ns, Kernel kernel) {
    const auto begin = std::chrono::steady_clock::now();
    kernel();
    const auto end = std::chrono::steady_clock::now();
    elapsed_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count(),
                     std::memory_order_relaxed);
}

template <typename Kernel>
void RunBenchmark(benchmark::State & state,
                  double             bytes_per_call,
                  double             flops_per_call,
                  Kernel             kernel,
                  int64_t            inner_count           = kInnerCount,
                  size_t             required_shared_bytes = 0) {
    if (required_shared_bytes > 0) {
        const size_t available = RuntimeSharedBytes();
        if (required_shared_bytes > available) {
            const std::string message = "working set (" + std::to_string(required_shared_bytes) +
                                        " B) exceeds runtime shared memory (" + std::to_string(available) + " B)";
            state.SkipWithError(message.c_str());
            return;
        }
    }

    spert::Stream stream{ 1 };
    if (!stream.valid()) {
        state.SkipWithError("failed to create one-core spert stream");
        return;
    }

    int64_t completed_launches = 0;
    int64_t total_ns           = 0;
    for (auto _ : state) {
        (void) _;
        std::atomic<bool>    allocation_ok{ true };
        std::atomic<int64_t> elapsed_ns{ 0 };
        auto future = stream.launch(spert::Grid{ 1 }, [kernel, &allocation_ok, &elapsed_ns](spert::Context * ctx) {
            SharedArena arena(ctx->shared_buffer());
            kernel(arena, elapsed_ns);
            if (!arena.valid()) {
                allocation_ok.store(false, std::memory_order_relaxed);
            }
        });
        if (!future.valid()) {
            state.SkipWithError("spert launch returned an invalid future");
            break;
        }
        const spert::Status status = future.sync();
        if (status != spert::Status::Ok) {
            const std::string message = std::string("spert launch failed: ") + spert::to_string(status);
            state.SkipWithError(message.c_str());
            break;
        }
        if (!allocation_ok.load(std::memory_order_relaxed)) {
            state.SkipWithError("shared-memory working set exceeds the runtime buffer");
            break;
        }

        const int64_t launch_kernel_ns = elapsed_ns.load(std::memory_order_relaxed);
        if (launch_kernel_ns <= 0) {
            state.SkipWithError("launch did not record kernel time");
            break;
        }
        state.SetIterationTime(static_cast<double>(launch_kernel_ns) * 1.0e-9);
        total_ns += launch_kernel_ns;
        ++completed_launches;
    }

    const double calls = static_cast<double>(completed_launches) * static_cast<double>(inner_count);
    if (calls == 0.0 || total_ns == 0) {
        return;
    }
    state.counters["kernel_ns"] = static_cast<double>(total_ns) / calls;
    state.counters["GB/s"]      = calls * bytes_per_call / static_cast<double>(total_ns);
    if (flops_per_call != 0.0) {
        state.counters["GFLOP/s"] = calls * flops_per_call / static_cast<double>(total_ns);
    }
}

template <typename T, int64_t k> void SpeMv(benchmark::State & state) {
    constexpr int64_t m           = 256;
    constexpr size_t  working_set = SharedFootprint({ k * sizeof(T), m * k * sizeof(T), m * sizeof(T), m * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>((k + m * k + m + m) * sizeof(T)), static_cast<double>(2 * m * k),
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * vec    = arena.Allocate<T>(k);
            T * weight = arena.Allocate<T>(m * k);
            T * bias   = arena.Allocate<T>(m);
            T * out    = arena.Allocate<T>(m);
            if (!arena.valid()) {
                return;
            }
            for (int64_t i = 0; i < k; ++i) {
                vec[i] = static_cast<T>(.25f);
            }
            for (size_t i = 0; i < m * k; ++i) {
                weight[i] = static_cast<T>(.5f);
            }
            for (int64_t i = 0; i < m; ++i) {
                bias[i] = static_cast<T>(.125f);
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kComparisonInnerCount; ++i) {
                    mlir::speir::spekernel_ext::rvv::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T,
                                                               EPILOGUE_TYPE_NONE>(
                        Panel<const T, 1, 1>(vec), Panel<const T, 1, 1>(weight), bias, out, k, m, nullptr);
                }
            });
        },
        kComparisonInnerCount, working_set);
}

#if defined(SPACEMIT_SPEKERNEL_BENCH_IME2)
// Matrix-engine packed variant: nb=32/kb=8 mmt4d-style weights. The packed
// buffer is nc*ceil(k/8)*256 elements (both tails rounded up and zero-filled
// by contract).
template <typename T, int64_t k> void SpeMvIme2Packed(benchmark::State & state) {
    constexpr int64_t m           = 256;
    constexpr int64_t kceil       = (k + 7) / 8;
    constexpr size_t  packed_eles = (m / 32) * kceil * 256;
    constexpr size_t  working_set =
        SharedFootprint({ k * sizeof(T), packed_eles * sizeof(T), m * sizeof(T), m * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>((k + packed_eles + m + m) * sizeof(T)), static_cast<double>(2 * m * k),
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * vec    = arena.Allocate<T>(k);
            T * weight = arena.Allocate<T>(packed_eles);
            T * bias   = arena.Allocate<T>(m);
            T * out    = arena.Allocate<T>(m);
            if (!arena.valid()) {
                return;
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kInnerCount; ++i) {
                    mlir::speir::spekernel_ext::ime2::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 32, 8>, T,
                                                                EPILOGUE_TYPE_NONE>(
                        Panel<const T, 1, 1>(vec), Panel<const T, 32, 8>(weight), bias, out, k, m, nullptr);
                }
            });
        },
        kInnerCount, working_set);
}
#endif

// RVV inner-N layout: FP32 uses NB16, FP16 uses NB32; both use KB8.
template <typename T, int64_t k> void SpeMvRvvPacked(benchmark::State & state) {
    constexpr int64_t nb          = std::is_same_v<T, float> ? 16 : 32;
    constexpr int64_t m           = 256;
    constexpr int64_t kceil       = (k + 7) / 8;
    constexpr size_t  packed_eles = ((m + nb - 1) / nb) * kceil * nb * 8;
    constexpr size_t  working_set =
        SharedFootprint({ k * sizeof(T), packed_eles * sizeof(T), m * sizeof(T), m * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>((k + packed_eles + m + m) * sizeof(T)), static_cast<double>(2 * m * k),
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * vec    = arena.Allocate<T>(k);
            T * weight = arena.Allocate<T>(packed_eles);
            T * bias   = arena.Allocate<T>(m);
            T * out    = arena.Allocate<T>(m);
            if (!arena.valid()) {
                return;
            }
            for (int64_t i = 0; i < k; ++i) {
                vec[i] = static_cast<T>(.25f);
            }
            for (size_t i = 0; i < packed_eles; ++i) {
                weight[i] = static_cast<T>(.5f);
            }
            for (int64_t i = 0; i < m; ++i) {
                bias[i] = static_cast<T>(.125f);
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kComparisonInnerCount; ++i) {
                    mlir::speir::spekernel_ext::rvv::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, nb, 8, true>, T,
                                                               EPILOGUE_TYPE_NONE>(
                        Panel<const T, 1, 1>(vec), Panel<const T, nb, 8, true>(weight), bias, out, k, m, nullptr);
                }
            });
        },
        kComparisonInnerCount, working_set);
}

#if defined(SPACEMIT_SPEKERNEL_BENCH_IME2)
// Matrix-engine row-major variant with the same logical shapes.
template <typename T, int64_t k> void SpeMvIme2(benchmark::State & state) {
    constexpr int64_t m           = 256;
    constexpr size_t  working_set = SharedFootprint({ k * sizeof(T), m * k * sizeof(T), m * sizeof(T), m * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>((k + m * k + m + m) * sizeof(T)), static_cast<double>(2 * m * k),
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * vec    = arena.Allocate<T>(k);
            T * weight = arena.Allocate<T>(m * k);
            T * bias   = arena.Allocate<T>(m);
            T * out    = arena.Allocate<T>(m);
            if (!arena.valid()) {
                return;
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kInnerCount; ++i) {
                    mlir::speir::spekernel_ext::ime2::spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1>, T,
                                                                EPILOGUE_TYPE_NONE>(
                        Panel<const T, 1, 1>(vec), Panel<const T, 1, 1>(weight), bias, out, k, m, nullptr);
                }
            });
        },
        kInnerCount, working_set);
}
#endif

template <typename T> void SpeTileCpyNc(benchmark::State & state) {
    constexpr int64_t height      = std::is_same_v<T, float> ? 12 : 16;
    constexpr int64_t width       = height;
    constexpr int64_t channels    = 257;
    constexpr size_t  elements    = height * width * channels;
    constexpr size_t  working_set = SharedFootprint({ elements * sizeof(T), elements * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>(2 * elements * sizeof(T)), 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * input  = arena.Allocate<T>(elements);
            T * output = arena.Allocate<T>(elements);
            if (!arena.valid()) {
                return;
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kInnerCount; ++i) {
                    mlir::speir::spekernel_ext::rvv::spe_tile_cpy_nc<T, 2>(
                        input, output, nullptr, channels, channels, { height, width }, { width * channels, channels },
                        { 0, 0 }, { height, width });
                }
            });
        },
        kInnerCount, working_set);
}

template <typename T, size_t kh, size_t kw, size_t sh, size_t sw, bool baseline = false>
void SpeIm2col2dNc(benchmark::State & state) {
    static_assert(sh == sw);
    constexpr int64_t inner_count = std::is_same_v<T, int8_t> ? kComparisonInnerCount : kInnerCount;
    constexpr int64_t input_size  = kh == 1 && kw == 1 ? 32 :
                                    kh == 7 && kw == 7 ? 16 :
                                    kh == 5 && kw == 5 ? (sh == 1 ? 8 : 10) :
                                                         16;
    constexpr int64_t channels =
        kh == 7 && kw == 7 ? (std::is_same_v<T, float> ? 25 : 49) :
        kh == 5 && kw == 5 ? (sh == 1 ? (std::is_same_v<T, float> ? 37 : 75) : (std::is_same_v<T, float> ? 97 : 193)) :
        kh == 1 && kw == 1 ? (std::is_same_v<T, float> ? 65 : 129) :
                             (std::is_same_v<T, float> ? 37 : 75);
    constexpr int64_t output_size     = sh == 1 ? input_size : input_size / 2;
    constexpr size_t  input_elements  = input_size * input_size * channels;
    constexpr size_t  output_elements = output_size * output_size * kh * kw * channels;
    constexpr size_t  working_set     = SharedFootprint({ input_elements * sizeof(T), output_elements * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>((input_elements + output_elements) * sizeof(T)), 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * input  = arena.Allocate<T>(input_elements);
            T * output = arena.Allocate<T>(output_elements);
            T   pad_value{};
            if (!arena.valid()) {
                return;
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < inner_count; ++i) {
                    if constexpr (baseline) {
                        mlir::speir::spekernel_ext::scalar::spe_im2col_2d_nc<T, kh, kw, sh, sw>(
                            input, output, { input_size, input_size }, { input_size * channels, channels }, { 0, 0 },
                            { output_size, output_size }, 1, 1, channels, channels, &pad_value);
                    } else {
                        mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<T, kh, kw, sh, sw>(
                            input, output, { input_size, input_size }, { input_size * channels, channels }, { 0, 0 },
                            { output_size, output_size }, 1, 1, channels, channels, &pad_value);
                    }
                }
            });
        },
        inner_count, working_set);
}

// The common ABI is the lowering fallback for dilated convolutions and for
// geometries outside the fixed-template inventory, so its shapes are runtime
// values. The input is sized so the whole dilated window fits (what an interior
// tile sees) with no leading pad: input = output * stride + (kernel - 1) * dilation.
template <typename T,
          int64_t kh,
          int64_t kw,
          int64_t sh,
          int64_t sw,
          int64_t dh,
          int64_t dw,
          bool    baseline  = false,
          int64_t group_div = 1>
void SpeIm2colCommon(benchmark::State & state) {
    constexpr int64_t inner_count     = std::is_same_v<T, int8_t> ? kComparisonInnerCount : kInnerCount;
    constexpr int64_t output_size     = 16;
    constexpr int64_t input_h         = output_size * sh + (kh - 1) * dh;
    constexpr int64_t input_w         = output_size * sw + (kw - 1) * dw;
    constexpr int64_t channels        = std::is_same_v<T, float> ? 33 : std::is_same_v<T, _spe_fp16_> ? 65 : 129;
    // group_div > 1 is a split channel view (group_channels < input_channels):
    // adjacent window columns stop being contiguous, forcing the per-tap gather.
    constexpr int64_t group_channels  = channels / group_div;
    constexpr size_t  input_elements  = input_h * input_w * channels;
    constexpr size_t  output_elements = output_size * output_size * kh * kw * group_channels;
    constexpr size_t  working_set     = SharedFootprint({ input_elements * sizeof(T), output_elements * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>((input_elements + output_elements) * sizeof(T)), 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * input  = arena.Allocate<T>(input_elements);
            T * output = arena.Allocate<T>(output_elements);
            T   pad_value{};
            if (!arena.valid()) {
                return;
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < inner_count; ++i) {
                    if constexpr (baseline) {
                        mlir::speir::spekernel_ext::scalar::spe_im2col_2d_nc_common<T>(
                            input, output, { input_h, input_w }, { input_w * channels, channels }, { 0, 0 },
                            { output_size, output_size }, kh, kw, sh, sw, dh, dw, 0, 0, group_channels, channels,
                            &pad_value);
                    } else {
                        mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc_common<T>(
                            input, output, { input_h, input_w }, { input_w * channels, channels }, { 0, 0 },
                            { output_size, output_size }, kh, kw, sh, sw, dh, dw, 0, 0, group_channels, channels,
                            &pad_value);
                    }
                }
            });
        },
        inner_count, working_set);
}

// Patch extraction: kernel == stride, unit dilation, no padding, single group.
// This is the geometry the rvv body specializes, and the K sweep isolates the
// tap-row length. The input side is fixed at 64 pixels with ~32 bytes per pixel,
// so every K/dtype fits the 384 KB shared arena, the per-call byte count is
// K-independent (262144 B) and the tap-row length in bytes is K * 32 for all
// three dtypes.
template <typename T, int64_t K, bool baseline = false> void SpeIm2colPatchTiles(benchmark::State & state) {
    static_assert(64 % K == 0);
    constexpr int64_t inner_count     = kComparisonInnerCount;
    constexpr int64_t input_side      = 64;
    constexpr int64_t output_size     = input_side / K;
    constexpr int64_t channels        = 32 / sizeof(T);
    constexpr size_t  input_elements  = input_side * input_side * channels;
    constexpr size_t  output_elements = output_size * output_size * K * K * channels;
    static_assert(input_elements == output_elements);
    constexpr size_t working_set = SharedFootprint({ input_elements * sizeof(T), output_elements * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>((input_elements + output_elements) * sizeof(T)), 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * input  = arena.Allocate<T>(input_elements);
            T * output = arena.Allocate<T>(output_elements);
            T   pad_value{};
            if (!arena.valid()) {
                return;
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < inner_count; ++i) {
                    if constexpr (baseline) {
                        mlir::speir::spekernel_ext::scalar::spe_im2col_2d_nc_common<T>(
                            input, output, { input_side, input_side }, { input_side * channels, channels }, { 0, 0 },
                            { output_size, output_size }, K, K, K, K, 1, 1, 0, 0, channels, channels, &pad_value);
                    } else {
                        mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc_common<T>(
                            input, output, { input_side, input_side }, { input_side * channels, channels }, { 0, 0 },
                            { output_size, output_size }, K, K, K, K, 1, 1, 0, 0, channels, channels, &pad_value);
                    }
                }
            });
        },
        inner_count, working_set);
}

// ---- v2 row-table window kernels ----------------------------------------------
//
// The row table makes staging invisible at the kernel boundary: a call from
// the DDR frame path, the DDR line-buffer path, and the TCM direct path is
// the SAME table of row pointers, so the split that matters to the KERNEL is
// interior (every tap of every output position valid) vs edge (null rows /
// clipped W range) — times dtype and channel tail. The staging-side cost of
// the DDR paths (the spe_tile_cpy_nc gather) is measured separately above.
//
// `kInterior` builds a fully valid window (dense rows, valid_w_begin 0,
// valid_w_end == required); otherwise the window sits at the image top-left
// corner with H padding above/below and W padding left (first and last rows
// null, valid_w_begin 1) — the boundary-window shape tile 0 hits. `kOh` is
// the call's output-row count: 16 = the whole tile in one call (v1 shape),
// 1 = the line-buffer call shape the lowering emits today.
template <typename T, bool kInterior, int64_t kCin, int64_t kOh> struct V2Window {
    static constexpr int64_t kOw          = 16;
    static constexpr int64_t kRows        = (kOh - 1) + 3;
    static constexpr int64_t kRequiredW   = (kOw - 1) + 3;
    static constexpr int64_t kImageH      = kInterior ? kRows : kRows - 1;  // edge: one padding row each side
    static constexpr int64_t kImageW      = kRequiredW - 1;                 // edge: one padding column left
    static constexpr int64_t kDataCount   = kImageH * kImageW * kCin;
    static constexpr int64_t kValidWBegin = kInterior ? 0 : 1;
    static constexpr int64_t kValidWEnd   = kInterior ? kRequiredW : kRequiredW - 1;
    static constexpr int64_t kOutCount    = kOh * kOw * kCin;
};

// Row i of the table is LOGICAL window row i: nullptr when its image row is
// padding, else the image row's element at logical column valid_w_begin
// (image column 0 — the +1 column offset is consumed by valid_w_begin itself).
template <typename T, bool kInterior, int64_t kCin, int64_t kRows, int64_t kImageW>
void FillV2Rows(const T * data, const T ** rows) {
    constexpr int64_t kImageH = kInterior ? kRows : kRows - 1;
    if constexpr (kInterior) {
        for (int64_t i = 0; i < kRows; ++i) {
            rows[i] = data + i * kImageW * kCin;
        }
    } else {
        for (int64_t i = 0; i < kRows; ++i) {
            const int64_t h = i - 1;
            rows[i]         = (h < 0 || h >= kImageH) ? nullptr : (data + h * kImageW * kCin);
        }
    }
}

template <typename T, bool kInterior, int64_t kCin, int64_t kOh, bool kAvg> void SpePool2dNc(benchmark::State & state) {
    using W                      = V2Window<T, kInterior, kCin, kOh>;
    constexpr int64_t cin        = kCin;
    constexpr int64_t ow         = W::kOw;
    constexpr size_t  data_size  = W::kDataCount;
    constexpr size_t  out_size   = W::kOutCount;
    constexpr size_t  rows_count = W::kRows;
    constexpr size_t  working_set =
        SharedFootprint({ data_size * sizeof(T), out_size * sizeof(T), rows_count * sizeof(const T *) });
    static_assert(working_set <= kTargetSharedBytes);

    const double bytes_per_call = static_cast<double>((data_size + out_size) * sizeof(T));
    RunBenchmark(
        state, bytes_per_call, 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T *        data = arena.Allocate<T>(data_size);
            T *        out  = arena.Allocate<T>(out_size);
            const T ** rows = arena.Allocate<const T *>(rows_count);
            if (!arena.valid()) {
                return;
            }
            for (std::size_t i = 0; i < data_size; ++i) {
                data[i] = static_cast<T>((static_cast<float>(i % 59) / 8.0f) - 3.0f);
            }
            FillV2Rows<T, kInterior, kCin, W::kRows, W::kImageW>(data, rows);
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kInnerCount; ++i) {
                    if constexpr (kAvg) {
                        mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<T, 32, 3, 3, 1, 1, 1, 1,
                                                                           EPILOGUE_TYPE_MINMAXCLIP>(
                            rows, out, rows_count, W::kValidWBegin, W::kValidWEnd, cin, cin, kOh, ow, ow * cin, cin, 1);
                    } else {
                        mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<T, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>(
                            rows, out, rows_count, W::kValidWBegin, W::kValidWEnd, cin, cin, kOh, ow, ow * cin, cin);
                    }
                }
            });
        },
        kInnerCount, working_set);
}

template <typename T, bool kInterior, int64_t kCin, int64_t kOh, int64_t NB = 32>
void SpeConv2dDwNc(benchmark::State & state) {
    using W                       = V2Window<T, kInterior, kCin, kOh>;
    constexpr int64_t cin         = kCin;
    constexpr int64_t ow          = W::kOw;
    constexpr size_t  data_size   = W::kDataCount;
    constexpr int64_t blocks      = (cin + NB - 1) / NB;
    constexpr size_t  weight_size = 9 * NB * blocks;
    constexpr size_t  out_size    = W::kOutCount;
    constexpr size_t  rows_count  = W::kRows;
    constexpr size_t  working_set =
        SharedFootprint({ data_size * sizeof(T), weight_size * sizeof(T), cin * sizeof(float), out_size * sizeof(T),
                          blocks * rows_count * sizeof(const T *) });
    static_assert(working_set <= kTargetSharedBytes);

    const double bytes_per_call =
        static_cast<double>((data_size + weight_size + out_size) * sizeof(T) + cin * sizeof(float));
    const double flops_per_call = static_cast<double>(kOh * ow * cin * 9 * 2);
    RunBenchmark(
        state, bytes_per_call, flops_per_call,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T *        data   = arena.Allocate<T>(data_size);
            T *        weight = arena.Allocate<T>(weight_size);
            float *    bias   = arena.Allocate<float>(cin);
            T *        out    = arena.Allocate<T>(out_size);
            const T ** rows   = arena.Allocate<const T *>(blocks * rows_count);
            if (!arena.valid()) {
                return;
            }
            for (std::size_t i = 0; i < data_size; ++i) {
                data[i] = static_cast<T>((static_cast<float>(i % 59) / 8.0f) - 3.0f);
            }
            for (std::size_t i = 0; i < weight_size; ++i) {
                const int64_t ch  = (i / (9 * NB)) * NB + i % NB;
                const int64_t tap = (i / NB) % 9;
                weight[i]         = static_cast<T>((static_cast<float>((tap * cin + ch) % 7) - 3.0f) * 0.25f);
            }
            for (int64_t i = 0; i < cin; ++i) {
                bias[i] = 0.5f;
            }
            FillV2Rows<T, kInterior, kCin, W::kRows, W::kImageW>(data, rows);
            std::array<mlir::speir::spekernel::spe_epilogue_params_t<float>, blocks> epis{};
            for (int64_t block = 0; block < blocks; ++block) {
                for (size_t h = 0; h < rows_count; ++h) {
                    rows[block * rows_count + h] = rows[h] ? rows[h] + block * NB : nullptr;
                }
                epis[block].parameters.AddBias.bias           = bias + block * NB;
                epis[block].parameters.MinMaxClip.f_min_value = 0.0f;
                epis[block].parameters.MinMaxClip.f_max_value = mlir::speir::numeric_limits_max<T>();
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kInnerCount; ++i) {
                    for (int64_t block = 0; block < blocks; ++block) {
                        const int64_t live = std::min<int64_t>(NB, cin - block * NB);
                        mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<T, NB, 3, 3, 1, 1, 1, 1,
                                                                          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                            rows + block * rows_count, weight + block * 9 * NB, out + block * NB, rows_count,
                            W::kValidWBegin, W::kValidWEnd, cin, live, kOh, ow, ow * cin, cin, &epis[block], nullptr);
                    }
                }
            });
        },
        kInnerCount, working_set);
}

// ---- resize2d ----------------------------------------------------------------
// The dominant real-world resize shapes: 2x integer upsample (the YOLO/SSD
// export case — nearest runs asymmetric+floor, linear runs half_pixel), 0.5
// downsample, and a 3x upsample that exercises the generic (non-power-of-two)
// coordinate path. GB/s counts input + output bytes (tile_cpy's convention).
template <typename T,
          bool                                                  kLinear,
          int64_t                                               kIh,
          int64_t                                               kIw,
          int64_t                                               kC,
          int64_t                                               kOh,
          int64_t                                               kOw,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode kCoord,
          mlir::speir::spekernel_ext::spe_resize2d_nearest_mode kNearest>
void SpeResize2dExt(benchmark::State & state) {
    constexpr size_t input_elements  = kIh * kIw * kC;
    constexpr size_t output_elements = kOh * kOw * kC;
    constexpr size_t working_set     = SharedFootprint({ input_elements * sizeof(T), output_elements * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>((input_elements + output_elements) * sizeof(T)), 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * input  = arena.Allocate<T>(input_elements);
            T * output = arena.Allocate<T>(output_elements);
            if (!arena.valid()) {
                return;
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kInnerCount; ++i) {
                    if constexpr (kLinear) {
                        mlir::speir::spekernel_ext::rvv::spe_resize2d_linear_nc<T, 32, kCoord>(
                            input, output, kC, { kIh, kIw }, { kOh, kOw }, { kIh, kIw }, { 0, 0 }, { 0, 0 },
                            { kOh, kOw }, { kIw * kC, kC }, { kOw * kC, kC });
                    } else {
                        mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<T, 32, kCoord, kNearest>(
                            input, output, kC, { kIh, kIw }, { kOh, kOw }, { kIh, kIw }, { 0, 0 }, { 0, 0 },
                            { kOh, kOw }, { kIw * kC, kC }, { kOw * kC, kC });
                    }
                }
            });
        },
        kInnerCount, working_set);
}

// The legacy spine-kernel resize (flat-index ABI, pixel byte strides) on the
// same shapes — the performance baseline the ext kernels must beat or match.
template <typename T,
          bool                                                  kLinear,
          int64_t                                               kIh,
          int64_t                                               kIw,
          int64_t                                               kC,
          int64_t                                               kOh,
          int64_t                                               kOw,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode kCoord>
void SpeResizeUpstream(benchmark::State & state) {
    constexpr size_t input_elements  = kIh * kIw * kC;
    constexpr size_t output_elements = kOh * kOw * kC;
    constexpr size_t working_set     = SharedFootprint({ input_elements * sizeof(T), output_elements * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>((input_elements + output_elements) * sizeof(T)), 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * input  = arena.Allocate<T>(input_elements);
            T * output = arena.Allocate<T>(output_elements);
            if (!arena.valid()) {
                return;
            }
            const int64_t     in_shape[2]  = { kIh, kIw };
            const int64_t     out_shape[2] = { kOh, kOw };
            constexpr int64_t pixel_bytes  = kC * static_cast<int64_t>(sizeof(T));
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kInnerCount; ++i) {
                    if constexpr (kLinear) {
                        mlir::speir::spekernel::rvv::spe_resize_linear_nc<T, kCoord, 2>(
                            input, 0, pixel_bytes, output, 0, pixel_bytes, nullptr, kC, in_shape, out_shape, 0,
                            kOh * kOw);
                    } else {
                        mlir::speir::spekernel::rvv::spe_resize_nearest_nc<T, kCoord, 2>(
                            input, 0, pixel_bytes, output, 0, pixel_bytes, nullptr, kC, in_shape, out_shape, 0,
                            kOh * kOw);
                    }
                }
            });
        },
        kInnerCount, working_set);
}

constexpr auto kAsym      = mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC;
constexpr auto kHalfPixel = mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL;
constexpr auto kFloor     = mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR;
constexpr auto kRoundPreferFloor =
    mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR;

template <typename T, int64_t kElements, bool kSwish> void SpeUnaryUpstream(benchmark::State & state) {
    constexpr size_t working_set = SharedFootprint({ kElements * sizeof(T), kElements * sizeof(T) });
    static_assert(working_set <= kTargetSharedBytes);

    RunBenchmark(
        state, static_cast<double>(2 * kElements * sizeof(T)), static_cast<double>(15 * kElements),
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            T * input  = arena.Allocate<T>(kElements);
            T * output = arena.Allocate<T>(kElements);
            if (!arena.valid()) {
                return;
            }
            mlir::speir::spekernel::spe_unary_config config{};
            config.parameters.Swish.alpha = 1.0f;
            void * cfg                    = kSwish ? &config : nullptr;
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kInnerCount; ++i) {
                    if constexpr (kSwish) {
                        mlir::speir::spekernel::rvv::spe_unary<T, T, mlir::speir::spekernel::spe_unary_op::Swish>(
                            input, 0, sizeof(T), output, 0, sizeof(T), kElements, cfg);
                    } else {
                        mlir::speir::spekernel::rvv::spe_unary<T, T, mlir::speir::spekernel::spe_unary_op::Sigmoid>(
                            input, 0, sizeof(T), output, 0, sizeof(T), kElements, cfg);
                    }
                }
            });
        },
        kInnerCount, working_set);
}

// The same matrix is used for both layouts and both reductions. All shapes
// fit the K1 arena even at four bytes per element. The third argument
// distinguishes a tight row from a pitched view without changing useful work.
template <typename I, typename O, typename Fn> void BenchmarkReduction(benchmark::State & state, bool nc, Fn kernel) {
    const int64_t n         = state.range(0);
    const int64_t c         = state.range(1);
    const int64_t pitch     = (nc ? c : n) + state.range(2);
    const int64_t elements  = (nc ? n : c) * pitch;
    const int64_t in_bytes  = sizeof(I);
    const int64_t out_bytes = sizeof(O);
    RunBenchmark(
        state, n * c * in_bytes + c * out_bytes, 0.,
        [=](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            auto * input  = arena.Allocate<I>(elements);
            auto * output = arena.Allocate<O>(c);
            if (!arena.valid()) {
                return;
            }
            for (int64_t i = 0; i < elements; ++i) {
                input[i] = static_cast<I>(i % 127 - 63);
            }
            const std::array<int64_t, 2> src{ pitch * in_bytes, in_bytes };
            const std::array<int64_t, 2> dst{ out_bytes, out_bytes };
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kComparisonInnerCount; ++i) {
                    if constexpr (std::is_same_v<I, int8_t>) {
                        kernel(input, 0, src, output, 0, dst, c, n, .125f, -7, .25f, 3);
                    } else {
                        kernel(input, 0, src, output, 0, dst, c, n);
                    }
                }
            });
        },
        kComparisonInnerCount);
}

template <typename I, typename O, typename Fn> void RegisterReduction(const char * name, bool nc, Fn kernel) {
    benchmark::RegisterBenchmark(
        name, [nc, kernel](benchmark::State & state) { BenchmarkReduction<I, O>(state, nc, kernel); })
        ->ArgNames({ "n", "c", "pad" })
        ->Args({ 1, 129, 0 })
        ->Args({ 3, 7, 0 })
        ->Args({ 5, 257, 0 })
        ->Args({ 49, 24, 0 })
        ->Args({ 196, 129, 0 })
        ->Args({ 257, 31, 3 })
        ->Args({ 784, 32, 0 })
        ->Args({ 1025, 29, 0 })
        ->Args({ 3136, 8, 0 })
        ->Args({ 4096, 1, 0 })
        ->UseManualTime();
}

template <typename I, typename O> void RegisterReductionPair(const std::string & types) {
    using namespace mlir::speir::spekernel_ext::rvv;
    using mlir::speir::spekernel::spe_reduce_op;
    const std::string prefix = "rvv/reduction/" + types;
    if constexpr (std::is_same_v<I, int8_t>) {
        RegisterReduction<I, O>((prefix + "/avg/nc").c_str(), true,
                                spe_reduce_quantize_nc<I, O, spe_reduce_op::ReduceMean>);
        RegisterReduction<I, O>((prefix + "/avg/cn").c_str(), false,
                                spe_reduce_quantize_cn<I, O, spe_reduce_op::ReduceMean>);
        if constexpr (std::is_same_v<O, int8_t>) {
            RegisterReduction<I, O>((prefix + "/sum/nc").c_str(), true,
                                    spe_reduce_quantize_nc<I, O, spe_reduce_op::ReduceSum>);
            RegisterReduction<I, O>((prefix + "/sum/cn").c_str(), false,
                                    spe_reduce_quantize_cn<I, O, spe_reduce_op::ReduceSum>);
        }
    } else {
        RegisterReduction<I, O>((prefix + "/avg/nc").c_str(), true, spe_reduce_nc<I, O, spe_reduce_op::ReduceMean>);
        RegisterReduction<I, O>((prefix + "/avg/cn").c_str(), false, spe_reduce_cn<I, O, spe_reduce_op::ReduceMean>);
        RegisterReduction<I, O>((prefix + "/sum/nc").c_str(), true, spe_reduce_nc<I, O, spe_reduce_op::ReduceSum>);
        RegisterReduction<I, O>((prefix + "/sum/cn").c_str(), false, spe_reduce_cn<I, O, spe_reduce_op::ReduceSum>);
    }
}

const bool kRegisteredReductions = [] {
    RegisterReductionPair<_spe_fp16_, _spe_fp16_>("f16");
    RegisterReductionPair<float, float>("f32");
    RegisterReductionPair<int8_t, int8_t>("i8");
    RegisterReductionPair<int8_t, _spe_fp16_>("i8_f16");
    RegisterReductionPair<int8_t, float>("i8_f32");
    return true;
}();

enum class NcReduction { Max, Mean, QuantizedMean };

template <typename T, bool baseline, NcReduction op, int64_t n = 196, int64_t c = 129>
void SpeReduceNc(benchmark::State & state) {
    RunBenchmark(
        state, (n + 1) * c * sizeof(T), 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            auto * input  = arena.Allocate<T>(n * c);
            auto * output = arena.Allocate<T>(c);
            if (!arena.valid()) {
                return;
            }
            for (int64_t i = 0; i < n * c; ++i) {
                input[i] = static_cast<T>(i % 255 - 128);
            }
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kComparisonInnerCount; ++i) {
                    using mlir::speir::spekernel::spe_reduce_op;
                    if constexpr (op == NcReduction::QuantizedMean) {
                        auto kernel =
                            baseline ?
                                mlir::speir::spekernel_ext::scalar::spe_reduce_quantize_nc<int8_t, T,
                                                                                           spe_reduce_op::ReduceMean> :
                                mlir::speir::spekernel_ext::rvv::spe_reduce_quantize_nc<int8_t, T,
                                                                                        spe_reduce_op::ReduceMean>;
                        kernel(input, 0, { c, 1 }, output, 0, { sizeof(T), sizeof(T) }, c, n, 0.125f, -17, 0.25f, 3);
                    } else if constexpr (op == NcReduction::Mean) {
                        auto kernel =
                            baseline ?
                                mlir::speir::spekernel_ext::scalar::spe_reduce_nc<T, T, spe_reduce_op::ReduceMean> :
                                mlir::speir::spekernel_ext::rvv::spe_reduce_nc<T, T, spe_reduce_op::ReduceMean>;
                        kernel(input, 0, { c * sizeof(T), sizeof(T) }, output, 0, { sizeof(T), sizeof(T) }, c, n);
                    } else {
                        auto kernel =
                            baseline ?
                                mlir::speir::spekernel_ext::scalar::spe_reduce_nc<T, T, spe_reduce_op::ReduceMax> :
                                mlir::speir::spekernel_ext::rvv::spe_reduce_nc<T, T, spe_reduce_op::ReduceMax>;
                        kernel(input, 0, { c * sizeof(T), sizeof(T) }, output, 0, { sizeof(T), sizeof(T) }, c, n);
                    }
                }
            });
        },
        kComparisonInnerCount);
}

template <bool baseline, bool edge, size_t EPI> void SpePoolAvgQuantize(benchmark::State & state) {
    constexpr int64_t c = 129, oh = 1, ow = 16, ih = 3, iw = 18;
    RunBenchmark(
        state, (ih * iw + oh * ow) * c, 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            auto * input  = arena.Allocate<int8_t>(ih * iw * c);
            auto * output = arena.Allocate<int8_t>(oh * ow * c);
            if (!arena.valid()) {
                return;
            }
            for (int64_t i = 0; i < ih * iw * c; ++i) {
                input[i] = static_cast<int8_t>(i % 256 - 128);
            }
            const int8_t * rows[ih] = { edge ? nullptr : input, input + iw * c, input + 2 * iw * c };
            auto           kernel =
                baseline ?
                              mlir::speir::spekernel_ext::scalar::spe_pool2d_avg_quantize_nc<int8_t, 128, 3, 3, 1, 1, 1, 1, EPI> :
                              mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 3, 3, 1, 1, 1, 1, EPI>;
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kComparisonInnerCount; ++i) {
                    kernel(rows, output, ih, edge ? 1 : 0, iw, c, c, oh, ow, ow * c, c, 1, 0.125f, -17, 0.25f, 3);
                }
            });
        },
        kComparisonInnerCount);
}

template <bool baseline> void SpeDirectPackInt8(benchmark::State & state) {
    constexpr int64_t ih = 5, iw = 23, c = 72, kh = 3, mc = 2, kc = (c + 15) / 16;
    if constexpr (!baseline) {
#if defined(SPACEMIT_SPEKERNEL_BENCH_IME2)
        if (!HasRuntimeIme2Vlen128()) {
            state.SkipWithError("requires runtime IME2 and VLEN=128");
            return;
        }
#endif
    }
    RunBenchmark(
        state, ih * iw * c + kh * mc * kc * 16 * 16, 0.0,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            auto * input  = arena.Allocate<int8_t>(ih * iw * c);
            auto * output = arena.Allocate<int8_t>(kh * mc * kc * 16 * 16);
            if (!arena.valid()) {
                return;
            }
            int8_t pad = -17;
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kComparisonInnerCount; ++i) {
                    if constexpr (baseline) {
                        mlir::speir::spekernel_ext::scalar::spe_direct_conv2d_pack<Panel<int8_t, 16, 16>>(
                            input, Panel<int8_t, 16, 16>(output), { ih, iw }, { iw * c, c }, { 0, 0 }, { kh, mc, kc },
                            1, 1, c, &pad);
                    }
#if defined(SPACEMIT_SPEKERNEL_BENCH_IME2)
                    else {
                        mlir::speir::spekernel_ext::ime2::spe_direct_conv2d_pack<Panel<int8_t, 16, 16>>(
                            input, Panel<int8_t, 16, 16>(output), { ih, iw }, { iw * c, c }, { 0, 0 }, { kh, mc, kc },
                            1, 1, c, &pad);
                    }
#endif
                }
            });
        },
        kComparisonInnerCount);
}

template <int KH, int KW, int SH, int SW, int DH, int DW, bool baseline, bool edge, int NB = 32, int C = 0>
void SpeQuantizedDepthwise(benchmark::State & state) {
    constexpr int64_t cin = C > 0 ? C : edge ? 31 : 32, oh = 1, ow = edge ? 15 : 16;
    constexpr int64_t ih = (oh - 1) * SH + (KH - 1) * DH + 1, iw = (ow - 1) * SW + (KW - 1) * DW + 1;
    constexpr int64_t blocks = (cin + NB - 1) / NB;
    RunBenchmark(
        state, ih * iw * cin + KH * KW * NB * blocks + oh * ow * cin, 2.0 * oh * ow * cin * KH * KW,
        [](SharedArena & arena, std::atomic<int64_t> & elapsed_ns) {
            auto * input  = arena.Allocate<int8_t>(ih * iw * cin);
            auto * weight = arena.Allocate<int8_t>(KH * KW * NB * blocks);
            auto * output = arena.Allocate<int8_t>(oh * ow * cin);
            auto * pad    = arena.Allocate<int8_t>(cin);
            auto * colsum = arena.Allocate<int32_t>(cin);
            auto * scale  = arena.Allocate<float>(cin);
            auto * bias   = arena.Allocate<float>(cin);
            if (!arena.valid()) {
                return;
            }
            for (int64_t i = 0; i < ih * iw * cin; ++i) {
                input[i] = static_cast<int8_t>(i % 256 - 128);
            }
            for (int64_t i = 0; i < KH * KW * NB * blocks; ++i) {
                const int64_t ch  = (i / (KH * KW * NB)) * NB + i % NB;
                const int64_t tap = (i / NB) % (KH * KW);
                weight[i]         = static_cast<int8_t>((tap * cin + ch) % 17 - 8);
            }
            for (int64_t c = 0; c < cin; ++c) {
                pad[c]    = -17;
                colsum[c] = 0;
                scale[c]  = 0.001f * (c + 1);
                bias[c]   = 0.5f;
                for (int t = 0; t < KH * KW; ++t) {
                    colsum[c] -= int32_t(pad[c]) * weight[(c / NB * KH * KW + t) * NB + c % NB];
                }
            }
            const int8_t *                                                           rows[blocks][ih];
            std::array<mlir::speir::spekernel::spe_epilogue_params_t<float>, blocks> epis{};
            for (int64_t block = 0; block < blocks; ++block) {
                for (int64_t h = 0; h < ih; ++h) {
                    rows[block][h] = edge && h == 0 ? nullptr : input + h * iw * cin + block * NB;
                }
                auto & epi                                  = epis[block];
                epi.parameters.MMT4D.cols_sum               = colsum + block * NB;
                epi.parameters.ReQuantAndDeQuant.scale      = scale + block * NB;
                epi.parameters.ReQuantAndDeQuant.zero_point = 3;
                epi.parameters.AddBias.bias                 = bias + block * NB;
                epi.parameters.MinMaxClip.min_value         = -101;
                epi.parameters.MinMaxClip.max_value         = 109;
            }
            auto kernel =
                baseline ?
                    mlir::speir::spekernel_ext::scalar::spe_conv2d_dw_nc<int8_t, NB, KH, KW, SH, SW, DH, DW,
                                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT> :
                    mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, NB, KH, KW, SH, SW, DH, DW,
                                                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>;
            MeasureKernel(elapsed_ns, [&] {
                for (int64_t i = 0; i < kComparisonInnerCount; ++i) {
                    for (int64_t block = 0; block < blocks; ++block) {
                        const int64_t live = std::min<int64_t>(NB, cin - block * NB);
                        kernel(rows[block], weight + block * KH * KW * NB, output + block * NB, ih, edge ? 1 : 0, iw,
                               cin, live, oh, ow, ow * cin, cin, &epis[block], pad + block * NB);
                    }
                }
            });
        },
        kComparisonInnerCount);
}

// Compare identical logical work across the two packed channel blocks.
BENCHMARK_TEMPLATE(SpeConv2dDwNc, float, true, 64, 1, 32)
    ->Name("rvv/dw_channel_block/f32/c64/edge_false/nb32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, float, true, 64, 1, 64)
    ->Name("rvv/dw_channel_block/f32/c64/edge_false/nb64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, float, false, 64, 1, 32)
    ->Name("rvv/dw_channel_block/f32/c64/edge_true/nb32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, float, false, 64, 1, 64)
    ->Name("rvv/dw_channel_block/f32/c64/edge_true/nb64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, _spe_fp16_, true, 64, 1, 32)
    ->Name("rvv/dw_channel_block/f16/c64/edge_false/nb32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, _spe_fp16_, true, 64, 1, 64)
    ->Name("rvv/dw_channel_block/f16/c64/edge_false/nb64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, _spe_fp16_, false, 64, 1, 32)
    ->Name("rvv/dw_channel_block/f16/c64/edge_true/nb32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, _spe_fp16_, false, 64, 1, 64)
    ->Name("rvv/dw_channel_block/f16/c64/edge_true/nb64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 1, 1, false, false, 32, 64)
    ->Name("rvv/dw_channel_block/i8/k3s1/c64/edge_false/nb32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 1, 1, false, false, 64, 64)
    ->Name("rvv/dw_channel_block/i8/k3s1/c64/edge_false/nb64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 1, 1, false, true, 32, 64)
    ->Name("rvv/dw_channel_block/i8/k3s1/c64/edge_true/nb32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 1, 1, false, true, 64, 64)
    ->Name("rvv/dw_channel_block/i8/k3s1/c64/edge_true/nb64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 2, 2, 1, 1, false, false, 32, 64)
    ->Name("rvv/dw_channel_block/i8/k5s2/c64/edge_false/nb32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 2, 2, 1, 1, false, false, 64, 64)
    ->Name("rvv/dw_channel_block/i8/k5s2/c64/edge_false/nb64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 2, 2, 1, 1, false, true, 32, 64)
    ->Name("rvv/dw_channel_block/i8/k5s2/c64/edge_true/nb32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 2, 2, 1, 1, false, true, 64, 64)
    ->Name("rvv/dw_channel_block/i8/k5s2/c64/edge_true/nb64")
    ->UseManualTime();

BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 1, 1, true, true)
    ->Name("scalar/spe_dw_quantize/i8/k3s1d1/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 1, 1, true, false)
    ->Name("scalar/spe_dw_quantize/i8/k3s1d1/edge_false")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 1, 1, false, true)
    ->Name("rvv/spe_dw_quantize/i8/k3s1d1/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 1, 1, false, false)
    ->Name("rvv/spe_dw_quantize/i8/k3s1d1/edge_false")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 2, 2, 1, 1, true, true)
    ->Name("scalar/spe_dw_quantize/i8/k3s2d1/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 2, 2, 1, 1, true, false)
    ->Name("scalar/spe_dw_quantize/i8/k3s2d1/edge_false")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 2, 2, 1, 1, false, true)
    ->Name("rvv/spe_dw_quantize/i8/k3s2d1/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 2, 2, 1, 1, false, false)
    ->Name("rvv/spe_dw_quantize/i8/k3s2d1/edge_false")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 1, 1, 1, 1, true, true)
    ->Name("scalar/spe_dw_quantize/i8/k5s1d1/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 1, 1, 1, 1, true, false)
    ->Name("scalar/spe_dw_quantize/i8/k5s1d1/edge_false")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 1, 1, 1, 1, false, true)
    ->Name("rvv/spe_dw_quantize/i8/k5s1d1/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 1, 1, 1, 1, false, false)
    ->Name("rvv/spe_dw_quantize/i8/k5s1d1/edge_false")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 2, 2, 1, 1, true, true)
    ->Name("scalar/spe_dw_quantize/i8/k5s2d1/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 2, 2, 1, 1, true, false)
    ->Name("scalar/spe_dw_quantize/i8/k5s2d1/edge_false")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 2, 2, 1, 1, false, true)
    ->Name("rvv/spe_dw_quantize/i8/k5s2d1/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 5, 5, 2, 2, 1, 1, false, false)
    ->Name("rvv/spe_dw_quantize/i8/k5s2d1/edge_false")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 2, 2, true, true)
    ->Name("scalar/spe_dw_quantize/i8/k3s1d2/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 2, 2, true, false)
    ->Name("scalar/spe_dw_quantize/i8/k3s1d2/edge_false")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 2, 2, false, true)
    ->Name("rvv/spe_dw_quantize/i8/k3s1d2/edge_true")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeQuantizedDepthwise, 3, 3, 1, 1, 2, 2, false, false)
    ->Name("rvv/spe_dw_quantize/i8/k3s1d2/edge_false")
    ->UseManualTime();

BENCHMARK_TEMPLATE(SpeReduceNc, float, true, NcReduction::Max)
    ->Name("scalar/spe_reduce_max_nc/f32/n196_c129")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeReduceNc, _spe_fp16_, true, NcReduction::Max)
    ->Name("scalar/spe_reduce_max_nc/f16/n196_c129")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeReduceNc, int8_t, true, NcReduction::Max)
    ->Name("scalar/spe_reduce_max_nc/i8/n196_c129")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeReduceNc, int8_t, true, NcReduction::QuantizedMean)
    ->Name("scalar/spe_reduce_avg_quantize_nc/i8/n196_c129")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePoolAvgQuantize, true, true, EPILOGUE_TYPE_NONE)
    ->Name("scalar/spe_pool_avg_quantize/i8/edge_true/NONE")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePoolAvgQuantize, true, true, EPILOGUE_TYPE_MINMAXCLIP)
    ->Name("scalar/spe_pool_avg_quantize/i8/edge_true/MINMAXCLIP")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePoolAvgQuantize, true, false, EPILOGUE_TYPE_NONE)
    ->Name("scalar/spe_pool_avg_quantize/i8/edge_false/NONE")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePoolAvgQuantize, true, false, EPILOGUE_TYPE_MINMAXCLIP)
    ->Name("scalar/spe_pool_avg_quantize/i8/edge_false/MINMAXCLIP")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeDirectPackInt8, true)->Name("scalar/spe_direct_pack/i8/m16k16")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 1, 1, 1, 1, true)->Name("scalar/spe_im2col_1x1s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 1, 1, 2, 2, true)->Name("scalar/spe_im2col_1x1s2/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 3, 3, 1, 1, true)->Name("scalar/spe_im2col_3x3s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 3, 3, 2, 2, true)->Name("scalar/spe_im2col_3x3s2/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 5, 5, 1, 1, true)->Name("scalar/spe_im2col_5x5s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 5, 5, 2, 2, true)->Name("scalar/spe_im2col_5x5s2/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 7, 7, 2, 2, true)->Name("scalar/spe_im2col_7x7s2/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 1, 3, 1, 1, true)->Name("scalar/spe_im2col_1x3s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 3, 1, 1, 1, true)->Name("scalar/spe_im2col_3x1s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 1, 7, 1, 1, true)->Name("scalar/spe_im2col_1x7s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 7, 1, 1, 1, true)->Name("scalar/spe_im2col_7x1s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, int8_t, 3, 3, 1, 1, 2, 2, true)
    ->Name("scalar/spe_im2col_common_3x3s1d2/i8")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, float, 2, 2, 1, 1, 1, 1, true)
    ->Name("scalar/spe_im2col_common_2x2s1/f32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, float, 4, true)->Name("scalar/spe_im2col_patch_k4/f32")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, float, 8, true)->Name("scalar/spe_im2col_patch_k8/f32")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, float, 16, true)->Name("scalar/spe_im2col_patch_k16/f32")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, float, 32, true)->Name("scalar/spe_im2col_patch_k32/f32")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, _spe_fp16_, 4, true)->Name("scalar/spe_im2col_patch_k4/f16")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, _spe_fp16_, 8, true)->Name("scalar/spe_im2col_patch_k8/f16")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, _spe_fp16_, 16, true)->Name("scalar/spe_im2col_patch_k16/f16")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, _spe_fp16_, 32, true)->Name("scalar/spe_im2col_patch_k32/f16")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, int8_t, 4, true)->Name("scalar/spe_im2col_patch_k4/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, int8_t, 8, true)->Name("scalar/spe_im2col_patch_k8/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, int8_t, 16, true)->Name("scalar/spe_im2col_patch_k16/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, int8_t, 32, true)->Name("scalar/spe_im2col_patch_k32/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, _spe_fp16_, 3, 3, 1, 1, 1, 2, true)
    ->Name("scalar/spe_im2col_common_3x3s1dw2/f16")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, int8_t, 3, 3, 1, 1, 1, 1, true, 2)
    ->Name("scalar/spe_im2col_common_3x3s1_split/i8")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, int8_t, 3, 3, 1, 1, 1, 1, true, 32)
    ->Name("scalar/spe_im2col_common_3x3s1_split4/i8")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeReduceNc, _spe_fp16_, false, NcReduction::Mean, 784, 144)
    ->Name("rvv/spe_reduce_avg_nc/f16/n784_c144")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeReduceNc, _spe_fp16_, false, NcReduction::Mean)
    ->Name("rvv/spe_reduce_avg_nc/f16/n196_c129")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeReduceNc, float, false, NcReduction::Max)
    ->Name("rvv/spe_reduce_max_nc/f32/n196_c129")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeReduceNc, _spe_fp16_, false, NcReduction::Max)
    ->Name("rvv/spe_reduce_max_nc/f16/n196_c129")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeReduceNc, int8_t, false, NcReduction::Max)
    ->Name("rvv/spe_reduce_max_nc/i8/n196_c129")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeReduceNc, int8_t, false, NcReduction::QuantizedMean)
    ->Name("rvv/spe_reduce_avg_quantize_nc/i8/n196_c129")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePoolAvgQuantize, false, true, EPILOGUE_TYPE_NONE)
    ->Name("rvv/spe_pool_avg_quantize/i8/edge_true/NONE")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePoolAvgQuantize, false, true, EPILOGUE_TYPE_MINMAXCLIP)
    ->Name("rvv/spe_pool_avg_quantize/i8/edge_true/MINMAXCLIP")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePoolAvgQuantize, false, false, EPILOGUE_TYPE_NONE)
    ->Name("rvv/spe_pool_avg_quantize/i8/edge_false/NONE")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePoolAvgQuantize, false, false, EPILOGUE_TYPE_MINMAXCLIP)
    ->Name("rvv/spe_pool_avg_quantize/i8/edge_false/MINMAXCLIP")
    ->UseManualTime();
#if defined(SPACEMIT_SPEKERNEL_BENCH_IME2)
BENCHMARK_TEMPLATE(SpeDirectPackInt8, false)->Name("ime2/spe_direct_pack/i8/m16k16")->UseManualTime();
#endif
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 1, 1, 1, 1, false)->Name("rvv/spe_im2col_1x1s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 1, 1, 2, 2, false)->Name("rvv/spe_im2col_1x1s2/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 3, 3, 1, 1, false)->Name("rvv/spe_im2col_3x3s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 3, 3, 2, 2, false)->Name("rvv/spe_im2col_3x3s2/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 5, 5, 1, 1, false)->Name("rvv/spe_im2col_5x5s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 5, 5, 2, 2, false)->Name("rvv/spe_im2col_5x5s2/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 7, 7, 2, 2, false)->Name("rvv/spe_im2col_7x7s2/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 1, 3, 1, 1, false)->Name("rvv/spe_im2col_1x3s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 3, 1, 1, 1, false)->Name("rvv/spe_im2col_3x1s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 1, 7, 1, 1, false)->Name("rvv/spe_im2col_1x7s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, int8_t, 7, 1, 1, 1, false)->Name("rvv/spe_im2col_7x1s1/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, int8_t, 3, 3, 1, 1, 2, 2, false)
    ->Name("rvv/spe_im2col_common_3x3s1d2/i8")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, float, 2, 2, 1, 1, 1, 1, false)
    ->Name("rvv/spe_im2col_common_2x2s1/f32")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, _spe_fp16_, 3, 3, 1, 1, 1, 2, false)
    ->Name("rvv/spe_im2col_common_3x3s1dw2/f16")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, int8_t, 3, 3, 1, 1, 1, 1, false, 2)
    ->Name("rvv/spe_im2col_common_3x3s1_split/i8")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, float, 4, false)->Name("rvv/spe_im2col_patch_k4/f32")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, float, 8, false)->Name("rvv/spe_im2col_patch_k8/f32")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, float, 16, false)->Name("rvv/spe_im2col_patch_k16/f32")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, float, 32, false)->Name("rvv/spe_im2col_patch_k32/f32")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, _spe_fp16_, 4, false)->Name("rvv/spe_im2col_patch_k4/f16")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, _spe_fp16_, 8, false)->Name("rvv/spe_im2col_patch_k8/f16")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, _spe_fp16_, 16, false)->Name("rvv/spe_im2col_patch_k16/f16")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, _spe_fp16_, 32, false)->Name("rvv/spe_im2col_patch_k32/f16")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, int8_t, 4, false)->Name("rvv/spe_im2col_patch_k4/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, int8_t, 8, false)->Name("rvv/spe_im2col_patch_k8/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, int8_t, 16, false)->Name("rvv/spe_im2col_patch_k16/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colPatchTiles, int8_t, 32, false)->Name("rvv/spe_im2col_patch_k32/i8")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2colCommon, int8_t, 3, 3, 1, 1, 1, 1, false, 32)
    ->Name("rvv/spe_im2col_common_3x3s1_split4/i8")
    ->UseManualTime();

BENCHMARK_TEMPLATE(SpeMvRvvPacked, float, 64)->Name("rvv/spe_mv_packed/f32/k64_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvRvvPacked, float, 128)->Name("rvv/spe_mv_packed/f32/k128_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvRvvPacked, float, 129)->Name("rvv/spe_mv_packed/f32/k129_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvRvvPacked, float, 259)->Name("rvv/spe_mv_packed/f32/k259_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvRvvPacked, _spe_fp16_, 128)->Name("rvv/spe_mv_packed/f16/k128_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvRvvPacked, _spe_fp16_, 256)->Name("rvv/spe_mv_packed/f16/k256_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvRvvPacked, _spe_fp16_, 257)->Name("rvv/spe_mv_packed/f16/k257_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvRvvPacked, _spe_fp16_, 259)->Name("rvv/spe_mv_packed/f16/k259_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMv, float, 64)->Name("rvv/spe_mv/f32/k64_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMv, float, 128)->Name("rvv/spe_mv/f32/k128_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMv, float, 129)->Name("rvv/spe_mv/f32/k129_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMv, float, 259)->Name("rvv/spe_mv/f32/k259_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMv, _spe_fp16_, 128)->Name("rvv/spe_mv/f16/k128_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMv, _spe_fp16_, 256)->Name("rvv/spe_mv/f16/k256_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMv, _spe_fp16_, 257)->Name("rvv/spe_mv/f16/k257_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMv, _spe_fp16_, 259)->Name("rvv/spe_mv/f16/k259_m256")->UseManualTime();
#if defined(SPACEMIT_SPEKERNEL_BENCH_IME2)
BENCHMARK_TEMPLATE(SpeMvIme2, _spe_fp16_, 64)->Name("ime2/spe_mv/f16/k64_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvIme2, _spe_fp16_, 128)->Name("ime2/spe_mv/f16/k128_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvIme2, _spe_fp16_, 256)->Name("ime2/spe_mv/f16/k256_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvIme2, _spe_fp16_, 257)->Name("ime2/spe_mv/f16/k257_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvIme2, _spe_fp16_, 259)->Name("ime2/spe_mv/f16/k259_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvIme2Packed, _spe_fp16_, 64)->Name("ime2/spe_mv_packed/f16/k64_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvIme2Packed, _spe_fp16_, 128)->Name("ime2/spe_mv_packed/f16/k128_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvIme2Packed, _spe_fp16_, 256)->Name("ime2/spe_mv_packed/f16/k256_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvIme2Packed, _spe_fp16_, 257)->Name("ime2/spe_mv_packed/f16/k257_m256")->UseManualTime();
BENCHMARK_TEMPLATE(SpeMvIme2Packed, _spe_fp16_, 259)->Name("ime2/spe_mv_packed/f16/k259_m256")->UseManualTime();
#endif
BENCHMARK_TEMPLATE(SpeTileCpyNc, float)->Name("rvv/spe_tile_cpy_nc/f32/12x12x257")->UseManualTime();
BENCHMARK_TEMPLATE(SpeTileCpyNc, _spe_fp16_)->Name("rvv/spe_tile_cpy_nc/f16/16x16x257")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 1, 1, 2, 2)->Name("rvv/spe_im2col_1x1s2/f32/32x32x65")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 1, 1, 2, 2)->Name("rvv/spe_im2col_1x1s2/f16/32x32x129")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 3, 3, 2, 2)->Name("rvv/spe_im2col_3x3s2/f32/16x16x97")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 3, 3, 2, 2)->Name("rvv/spe_im2col_3x3s2/f16/16x16x193")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 3, 3, 1, 1)->Name("rvv/spe_im2col_3x3s1/f32/16x16x37")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 3, 3, 1, 1)->Name("rvv/spe_im2col_3x3s1/f16/16x16x75")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 7, 7, 2, 2)->Name("rvv/spe_im2col_7x7s2/f32/16x16x25")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 7, 7, 2, 2)->Name("rvv/spe_im2col_7x7s2/f16/16x16x49")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 1, 7, 1, 1)->Name("rvv/spe_im2col_1x7s1/f32/16x16x37")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 1, 7, 1, 1)->Name("rvv/spe_im2col_1x7s1/f16/16x16x75")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 7, 1, 1, 1)->Name("rvv/spe_im2col_7x1s1/f32/16x16x37")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 7, 1, 1, 1)->Name("rvv/spe_im2col_7x1s1/f16/16x16x75")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 1, 3, 1, 1)->Name("rvv/spe_im2col_1x3s1/f32/16x16x37")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 1, 3, 1, 1)->Name("rvv/spe_im2col_1x3s1/f16/16x16x75")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 3, 1, 1, 1)->Name("rvv/spe_im2col_3x1s1/f32/16x16x37")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 3, 1, 1, 1)->Name("rvv/spe_im2col_3x1s1/f16/16x16x75")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 5, 5, 2, 2)->Name("rvv/spe_im2col_5x5s2/f32/10x10x97")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 5, 5, 2, 2)->Name("rvv/spe_im2col_5x5s2/f16/10x10x193")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, float, 5, 5, 1, 1)->Name("rvv/spe_im2col_5x5s1/f32/8x8x37")->UseManualTime();
BENCHMARK_TEMPLATE(SpeIm2col2dNc, _spe_fp16_, 5, 5, 1, 1)->Name("rvv/spe_im2col_5x5s1/f16/8x8x75")->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, float, true, 32, 16, true)
    ->Name("rvv/spe_pool2d_avg_3x3s1/f32/interior/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, float, false, 32, 16, true)
    ->Name("rvv/spe_pool2d_avg_3x3s1/f32/edge/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, _spe_fp16_, true, 32, 16, true)
    ->Name("rvv/spe_pool2d_avg_3x3s1/f16/interior/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, _spe_fp16_, false, 32, 16, true)
    ->Name("rvv/spe_pool2d_avg_3x3s1/f16/edge/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, float, true, 5, 16, true)
    ->Name("rvv/spe_pool2d_avg_3x3s1/f32/interior/tail5")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, float, false, 5, 16, true)
    ->Name("rvv/spe_pool2d_avg_3x3s1/f32/edge/tail5")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, _spe_fp16_, true, 5, 16, true)
    ->Name("rvv/spe_pool2d_avg_3x3s1/f16/interior/tail5")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, _spe_fp16_, false, 5, 16, true)
    ->Name("rvv/spe_pool2d_avg_3x3s1/f16/edge/tail5")
    ->UseManualTime();

BENCHMARK_TEMPLATE(SpePool2dNc, float, true, 32, 16, false)
    ->Name("rvv/spe_pool2d_max_3x3s1/f32/interior/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, float, false, 32, 16, false)
    ->Name("rvv/spe_pool2d_max_3x3s1/f32/edge/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, _spe_fp16_, true, 32, 16, false)
    ->Name("rvv/spe_pool2d_max_3x3s1/f16/interior/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, _spe_fp16_, false, 32, 16, false)
    ->Name("rvv/spe_pool2d_max_3x3s1/f16/edge/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, float, true, 5, 16, false)
    ->Name("rvv/spe_pool2d_max_3x3s1/f32/interior/tail5")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, float, false, 5, 16, false)
    ->Name("rvv/spe_pool2d_max_3x3s1/f32/edge/tail5")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, _spe_fp16_, true, 5, 16, false)
    ->Name("rvv/spe_pool2d_max_3x3s1/f16/interior/tail5")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpePool2dNc, _spe_fp16_, false, 5, 16, false)
    ->Name("rvv/spe_pool2d_max_3x3s1/f16/edge/tail5")
    ->UseManualTime();

BENCHMARK_TEMPLATE(SpeConv2dDwNc, float, true, 32, 16)
    ->Name("rvv/spe_conv2d_dw_3x3s1/f32/interior/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, float, false, 32, 16)->Name("rvv/spe_conv2d_dw_3x3s1/f32/edge/full")->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, _spe_fp16_, true, 32, 16)
    ->Name("rvv/spe_conv2d_dw_3x3s1/f16/interior/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, _spe_fp16_, false, 32, 16)
    ->Name("rvv/spe_conv2d_dw_3x3s1/f16/edge/full")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, float, true, 5, 16)
    ->Name("rvv/spe_conv2d_dw_3x3s1/f32/interior/tail5")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, float, false, 5, 16)->Name("rvv/spe_conv2d_dw_3x3s1/f32/edge/tail5")->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, _spe_fp16_, true, 5, 16)
    ->Name("rvv/spe_conv2d_dw_3x3s1/f16/interior/tail5")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, _spe_fp16_, false, 5, 16)
    ->Name("rvv/spe_conv2d_dw_3x3s1/f16/edge/tail5")
    ->UseManualTime();

BENCHMARK_TEMPLATE(SpePool2dNc, float, true, 32, 1, false)
    ->Name("rvv/spe_pool2d_max_3x3s1/f32/interior/full/call1")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeConv2dDwNc, float, true, 32, 1)
    ->Name("rvv/spe_conv2d_dw_3x3s1/f32/interior/full/call1")
    ->UseManualTime();

// resize2d: 2x upsample / 0.5 downsample / 3x upsample (generic path), each
// against the legacy spine-kernel resize on the same shape.
BENCHMARK_TEMPLATE(SpeResize2dExt, float, false, 16, 16, 64, 32, 32, kAsym, kFloor)
    ->Name("rvv/spe_resize2d_nearest/f32/up2_16x16x64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResize2dExt, _spe_fp16_, false, 16, 16, 128, 32, 32, kAsym, kFloor)
    ->Name("rvv/spe_resize2d_nearest/f16/up2_16x16x128")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResize2dExt, int8_t, false, 16, 16, 256, 32, 32, kAsym, kFloor)
    ->Name("rvv/spe_resize2d_nearest/i8/up2_16x16x256")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResize2dExt, float, false, 32, 32, 64, 16, 16, kAsym, kFloor)
    ->Name("rvv/spe_resize2d_nearest/f32/down0.5_32x32x64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResize2dExt, _spe_fp16_, false, 32, 32, 128, 16, 16, kAsym, kFloor)
    ->Name("rvv/spe_resize2d_nearest/f16/down0.5_32x32x128")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResize2dExt, _spe_fp16_, false, 8, 8, 128, 24, 24, kAsym, kRoundPreferFloor)
    ->Name("rvv/spe_resize2d_nearest/f16/up3_8x8x128")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResize2dExt, float, true, 16, 16, 64, 32, 32, kHalfPixel, kFloor)
    ->Name("rvv/spe_resize2d_linear/f32/up2_16x16x64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResize2dExt, _spe_fp16_, true, 16, 16, 128, 32, 32, kHalfPixel, kFloor)
    ->Name("rvv/spe_resize2d_linear/f16/up2_16x16x128")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResize2dExt, float, true, 32, 32, 64, 16, 16, kHalfPixel, kFloor)
    ->Name("rvv/spe_resize2d_linear/f32/down0.5_32x32x64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResize2dExt, _spe_fp16_, true, 32, 32, 128, 16, 16, kHalfPixel, kFloor)
    ->Name("rvv/spe_resize2d_linear/f16/down0.5_32x32x128")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResizeUpstream, float, false, 16, 16, 64, 32, 32, kAsym)
    ->Name("upstream/spe_resize_nearest/f32/up2_16x16x64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResizeUpstream, _spe_fp16_, false, 16, 16, 128, 32, 32, kAsym)
    ->Name("upstream/spe_resize_nearest/f16/up2_16x16x128")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResizeUpstream, int8_t, false, 16, 16, 256, 32, 32, kAsym)
    ->Name("upstream/spe_resize_nearest/i8/up2_16x16x256")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResizeUpstream, float, false, 32, 32, 64, 16, 16, kAsym)
    ->Name("upstream/spe_resize_nearest/f32/down0.5_32x32x64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResizeUpstream, float, true, 16, 16, 64, 32, 32, kHalfPixel)
    ->Name("upstream/spe_resize_linear/f32/up2_16x16x64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResizeUpstream, _spe_fp16_, true, 16, 16, 128, 32, 32, kHalfPixel)
    ->Name("upstream/spe_resize_linear/f16/up2_16x16x128")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeResizeUpstream, float, true, 32, 32, 64, 16, 16, kHalfPixel)
    ->Name("upstream/spe_resize_linear/f32/down0.5_32x32x64")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeUnaryUpstream, float, 32768, false)
    ->Name("upstream/spe_unary_sigmoid/f32/n32768")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeUnaryUpstream, float, 32768, true)->Name("upstream/spe_unary_swish/f32/n32768")->UseManualTime();
BENCHMARK_TEMPLATE(SpeUnaryUpstream, _spe_fp16_, 65536, false)
    ->Name("upstream/spe_unary_sigmoid/f16/n65536")
    ->UseManualTime();
BENCHMARK_TEMPLATE(SpeUnaryUpstream, _spe_fp16_, 65536, true)
    ->Name("upstream/spe_unary_swish/f16/n65536")
    ->UseManualTime();

}  // namespace

BENCHMARK_MAIN();
