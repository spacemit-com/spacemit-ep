// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT.
//
// spe_resize2d_{linear,nearest}_nc correctness, run on the A100 worker via
// spert launches (the spe_kernel_rvv_copy_test harness shape):
//   1. an independent double-precision ONNX golden reference cross-checks the
//      scalar kernel (two independent formulations of the same semantics);
//   2. the rvv kernel must match the scalar kernel (nearest bit-exact, linear
//      within f32 blend rounding);
//   3. a (h x w x c)-tiled view-decomposed run must be BIT-IDENTICAL to the
//      global single-call run — the contract the future codegen lowering
//      relies on: tiled emission == global semantics, and the input-local
//      frame (staged sub-rectangle + i_origin + staged strides) reproduces
//      the global frame exactly.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "core/core.h"
#include "spe_kernel_cxx.h"

namespace {
namespace sk = mlir::speir::spekernel;

using sk::spe_resize2d_nearest_mode;
using sk::spe_resize_op_coordinate_mode;
namespace scalar = sk::scalar;
namespace rvv    = sk::rvv;

constexpr auto kAsym    = spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC;
constexpr auto kHalf    = spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL;
constexpr auto kFloor   = spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR;
constexpr auto kRoundPf = spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR;

template <typename Fn> void LaunchAndSync(spert::Stream & stream, Fn fn) {
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, std::move(fn));
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
}

// ---- independent golden reference (double, ONNX formulas) ------------------
double RefCoord(int64_t dst, int64_t i_full, int64_t o_full, bool half_pixel) {
    const double scale = static_cast<double>(o_full) / static_cast<double>(i_full);
    return half_pixel ? (static_cast<double>(dst) + 0.5) / scale - 0.5 : static_cast<double>(dst) / scale;
}

int64_t RefRoundHalfDown(double x) {
    const double f = std::floor(x);
    return (x - f > 0.5) ? static_cast<int64_t>(f + 1.0) : static_cast<int64_t>(f);
}

int64_t RefClamp(int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

struct Shape {
    int64_t ih, iw, oh, ow, C;
};

const Shape kShapes[] = {
    { 4, 6,  8,  12, 3  }, // 2x upsample, C < nb tail
    { 5, 5,  15, 15, 40 }, // 3x upsample (round_prefer_floor != floor), C > nb
    { 8, 10, 4,  5,  7  }, // 0.5x downsample even input
    { 5, 7,  3,  4,  9  }, // 0.5x downsample odd input
    { 6, 6,  6,  6,  33 }, // 1x identity, C = nb + 1
};

template <typename T> T TestValue(int64_t index) {
    if constexpr (std::is_same_v<T, int8_t>) {
        return static_cast<int8_t>((index * 37 + 11) % 251 - 125);
    } else {
        // fp16-exactly-representable values so the double golden sees the same
        // stored values the kernel reads.
        return static_cast<T>(static_cast<float>(((index * 13 + 5) % 97) - 48) / 8.0f);
    }
}

template <typename T> std::vector<T> MakeInput(const Shape & s) {
    std::vector<T> v(static_cast<size_t>(s.ih * s.iw * s.C));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = TestValue<T>(static_cast<int64_t>(i));
    }
    return v;
}

double GoldenLinear(const std::vector<double> & in,
                    const Shape &               s,
                    int64_t                     dh,
                    int64_t                     dw,
                    int64_t                     c,
                    bool                        half_pixel) {
    const double  sh = RefCoord(dh, s.ih, s.oh, half_pixel);
    const double  sw = RefCoord(dw, s.iw, s.ow, half_pixel);
    const int64_t qh = static_cast<int64_t>(std::floor(sh));
    const int64_t qw = static_cast<int64_t>(std::floor(sw));
    const double  fh = sh - std::floor(sh);
    const double  fw = sw - std::floor(sw);
    const int64_t h0 = RefClamp(qh, 0, s.ih - 1), h1 = RefClamp(qh + 1, 0, s.ih - 1);
    const int64_t w0 = RefClamp(qw, 0, s.iw - 1), w1 = RefClamp(qw + 1, 0, s.iw - 1);
    const double  p00 = in[(h0 * s.iw + w0) * s.C + c];
    const double  p01 = in[(h0 * s.iw + w1) * s.C + c];
    const double  p10 = in[(h1 * s.iw + w0) * s.C + c];
    const double  p11 = in[(h1 * s.iw + w1) * s.C + c];
    return p00 * (1.0 - fh) * (1.0 - fw) + p01 * (1.0 - fh) * fw + p10 * fh * (1.0 - fw) + p11 * fh * fw;
}

double GoldenNearest(const std::vector<double> & in,
                     const Shape &               s,
                     int64_t                     dh,
                     int64_t                     dw,
                     int64_t                     c,
                     bool                        half_pixel,
                     bool                        round_prefer_floor) {
    const double  sh = RefCoord(dh, s.ih, s.oh, half_pixel);
    const double  sw = RefCoord(dw, s.iw, s.ow, half_pixel);
    const int64_t h =
        RefClamp(round_prefer_floor ? RefRoundHalfDown(sh) : static_cast<int64_t>(std::floor(sh)), 0, s.ih - 1);
    const int64_t w =
        RefClamp(round_prefer_floor ? RefRoundHalfDown(sw) : static_cast<int64_t>(std::floor(sw)), 0, s.iw - 1);
    return in[(h * s.iw + w) * s.C + c];
}

// ---- kernel adapters --------------------------------------------------------
template <typename T>
using ResizeFn = void (*)(void *,
                          void *,
                          int64_t,
                          std::array<int64_t, 2>,
                          std::array<int64_t, 2>,
                          std::array<int64_t, 2>,
                          std::array<int64_t, 2>,
                          std::array<int64_t, 2>,
                          std::array<int64_t, 2>,
                          std::array<int64_t, 2>,
                          std::array<int64_t, 2>);

template <typename T> void RunGlobal(ResizeFn<T> fn, const Shape & s, const std::vector<T> & in, std::vector<T> & out) {
    out.assign(static_cast<size_t>(s.oh * s.ow * s.C), T{ 0 });
    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        fn(const_cast<T *>(in.data()), out.data(), s.C, { s.ih, s.iw }, { s.oh, s.ow }, { s.ih, s.iw }, { 0, 0 },
           { 0, 0 }, { s.oh, s.ow }, { s.iw * s.C, s.C }, { s.ow * s.C, s.C });
    });
}

template <typename T>
void RunTiledFullView(ResizeFn<T> fn, const Shape & s, const std::vector<T> & in, std::vector<T> & out) {
    constexpr int64_t hb = 3, wb = 5, nb = 32;
    out.assign(static_cast<size_t>(s.oh * s.ow * s.C), T{ 0 });
    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        for (int64_t cb = 0; cb < s.C; cb += nb) {
            const int64_t cin = std::min(nb, s.C - cb);
            for (int64_t h0 = 0; h0 < s.oh; h0 += hb) {
                const int64_t ob_h = std::min(hb, s.oh - h0);
                for (int64_t w0 = 0; w0 < s.ow; w0 += wb) {
                    const int64_t ob_w = std::min(wb, s.ow - w0);
                    fn(const_cast<T *>(in.data()) + cb, out.data() + (h0 * s.ow + w0) * s.C + cb, cin, { s.ih, s.iw },
                       { s.oh, s.ow }, { s.ih, s.iw }, { 0, 0 }, { h0, w0 }, { ob_h, ob_w }, { s.iw * s.C, s.C },
                       { s.ow * s.C, s.C });
                }
            }
        }
    });
}

// Tiled over a STAGED dense sub-rectangle per H block: exercises i_view /
// i_origin and the staged buffer's own strides. The staged range is computed
// with the double reference and widened by one row/column so fp boundary
// noise can never under-cover the kernel's exact-int64 gather range.
template <typename T>
void RunTiledStagedView(ResizeFn<T>            fn,
                        const Shape &          s,
                        const std::vector<T> & in,
                        std::vector<T> &       out,
                        bool                   half_pixel) {
    constexpr int64_t hb = 2, wb = 4, nb = 32;
    out.assign(static_cast<size_t>(s.oh * s.ow * s.C), T{ 0 });
    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        for (int64_t cb = 0; cb < s.C; cb += nb) {
            const int64_t cin = std::min(nb, s.C - cb);
            for (int64_t h0 = 0; h0 < s.oh; h0 += hb) {
                const int64_t ob_h = std::min(hb, s.oh - h0);
                const double  s0   = RefCoord(h0, s.ih, s.oh, half_pixel);
                const double  s1   = RefCoord(h0 + ob_h - 1, s.ih, s.oh, half_pixel);
                const int64_t r0   = RefClamp(static_cast<int64_t>(std::floor(s0)) - 1, 0, s.ih - 1);
                const int64_t r1   = RefClamp(static_cast<int64_t>(std::floor(s1)) + 2, r0 + 1, s.ih);
                const int64_t rows = r1 - r0;
                for (int64_t w0 = 0; w0 < s.ow; w0 += wb) {
                    const int64_t  ob_w = std::min(wb, s.ow - w0);
                    const double   t0   = RefCoord(w0, s.iw, s.ow, half_pixel);
                    const double   t1   = RefCoord(w0 + ob_w - 1, s.iw, s.ow, half_pixel);
                    const int64_t  c0   = RefClamp(static_cast<int64_t>(std::floor(t0)) - 1, 0, s.iw - 1);
                    const int64_t  c1   = RefClamp(static_cast<int64_t>(std::floor(t1)) + 2, c0 + 1, s.iw);
                    const int64_t  cols = c1 - c0;
                    std::vector<T> staged(static_cast<size_t>(rows * cols * s.C));
                    for (int64_t r = 0; r < rows; ++r) {
                        std::copy(in.begin() + ((r0 + r) * s.iw + c0) * s.C,
                                  in.begin() + ((r0 + r) * s.iw + c0 + cols) * s.C, staged.begin() + r * cols * s.C);
                    }
                    fn(const_cast<T *>(staged.data()) + cb, out.data() + (h0 * s.ow + w0) * s.C + cb, cin,
                       { s.ih, s.iw }, { s.oh, s.ow }, { rows, cols }, { r0, c0 }, { h0, w0 }, { ob_h, ob_w },
                       { cols * s.C, s.C }, { s.ow * s.C, s.C });
                }
            }
        }
    });
}

// ---- comparisons ------------------------------------------------------------
void ExpectBuffersNear(const std::vector<float> & expected,
                       const std::vector<float> & actual,
                       double                     abs_tol,
                       double                     rel_tol) {
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        const double e = expected[i];
        const double a = actual[i];
        EXPECT_NEAR(e, a, abs_tol + rel_tol * std::abs(e)) << "index=" << i;
    }
}

template <typename T> void ExpectBuffersEqual(const std::vector<T> & expected, const std::vector<T> & actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i], actual[i]) << "index=" << i;
    }
}

template <typename T> std::vector<float> AsFloat(const std::vector<T> & v) {
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        f[i] = static_cast<float>(v[i]);
    }
    return f;
}

// ---- shared per-combo check -------------------------------------------------
// golden + tiled-vs-global for ONE kernel function (scalar or rvv). rvv linear
// uses two-stage f32 blending vs the scalar's fused weights, so those compare
// with tolerance; everything tiled compares bit-exact against the global call
// of the SAME kernel.
template <typename T>
void CheckKernel(const char * tag,
                 ResizeFn<T>  fn,
                 bool         half_pixel,
                 bool         linear,
                 bool         round_prefer_floor,
                 bool         linear_tolerance) {
    for (const Shape & s : kShapes) {
        const std::vector<T> in_t = MakeInput<T>(s);
        std::vector<double>  in_d(in_t.size());
        for (size_t i = 0; i < in_t.size(); ++i) {
            in_d[i] = static_cast<double>(in_t[i]);
        }

        std::vector<T> out_global, out_tiled, out_staged;
        ASSERT_NO_FATAL_FAILURE(RunGlobal(fn, s, in_t, out_global));
        ASSERT_NO_FATAL_FAILURE(RunTiledFullView(fn, s, in_t, out_tiled));
        ASSERT_NO_FATAL_FAILURE(RunTiledStagedView(fn, s, in_t, out_staged, half_pixel));

        // tiled decomposition must reproduce the global call bit-exactly
        ASSERT_NO_FATAL_FAILURE(ExpectBuffersEqual(out_global, out_tiled)) << tag << ": tiled-full-view";
        ASSERT_NO_FATAL_FAILURE(ExpectBuffersEqual(out_global, out_staged)) << tag << ": tiled-staged-view";

        // golden reference
        std::vector<float> expected(out_global.size());
        for (int64_t dh = 0; dh < s.oh; ++dh) {
            for (int64_t dw = 0; dw < s.ow; ++dw) {
                for (int64_t c = 0; c < s.C; ++c) {
                    const size_t idx    = static_cast<size_t>((dh * s.ow + dw) * s.C + c);
                    const double golden = linear ? GoldenLinear(in_d, s, dh, dw, c, half_pixel) :
                                                   GoldenNearest(in_d, s, dh, dw, c, half_pixel, round_prefer_floor);
                    if constexpr (std::is_integral_v<T>) {
                        expected[idx] = linear ? static_cast<float>(std::llround(golden)) :
                                                 static_cast<float>(golden);  // nearest is an exact copy
                    } else {
                        expected[idx] = static_cast<float>(golden);
                    }
                }
            }
        }
        // scalar vs double golden: float accumulation rounding for linear,
        // exact for nearest. int8 linear rounds the f32 acc once — allow 1
        // ulp at .5 boundaries where f32 and f64 disagree.
        const double tol = std::is_integral_v<T> ? (linear ? 1.0 : 0.0) : (std::is_same_v<T, float> ? 1e-4 : 5e-3);
        ASSERT_NO_FATAL_FAILURE(ExpectBuffersNear(expected, AsFloat(out_global), tol, tol)) << tag << ": golden";
        if (linear_tolerance) {
            // rvv linear vs golden covers two rounding layers (two-stage f32
            // blend + the double reference) — widen slightly.
            const double rvv_tol = std::is_same_v<T, float> ? 2e-4 : 6e-3;
            ASSERT_NO_FATAL_FAILURE(ExpectBuffersNear(expected, AsFloat(out_global), rvv_tol, rvv_tol))
                << tag << ": golden (rvv blend)";
        }
    }
}

// The four-frame contract in one place: every registered combo, tiled
// decomposition (full view AND staged view) == global call, bit-exact.
template <typename T> void CheckTiledEqual(const char * tag, ResizeFn<T> fn, bool half_pixel) {
    (void) tag;
    for (const Shape & s : kShapes) {
        const auto     in = MakeInput<T>(s);
        std::vector<T> global, tiled, staged;
        ASSERT_NO_FATAL_FAILURE(RunGlobal(fn, s, in, global));
        ASSERT_NO_FATAL_FAILURE(RunTiledFullView(fn, s, in, tiled));
        ASSERT_NO_FATAL_FAILURE(RunTiledStagedView(fn, s, in, staged, half_pixel));
        ASSERT_NO_FATAL_FAILURE(ExpectBuffersEqual(global, tiled)) << tag;
        ASSERT_NO_FATAL_FAILURE(ExpectBuffersEqual(global, staged)) << tag;
    }
}

}  // namespace

// ---- nearest: rvv matches scalar (bit-exact) + both match golden ------------
TEST(SpeResize2dRvvTest, NearestF32MatchesScalarAndGolden) {
    for (bool half_pixel : { false, true }) {
        for (bool rpf : { false, true }) {
            const auto coord     = half_pixel ? kHalf : kAsym;
            const auto mode      = rpf ? kRoundPf : kFloor;
            const auto scalar_fn = half_pixel ? (rpf ? &scalar::spe_resize2d_nearest_nc<float, 32, kHalf, kRoundPf> :
                                                       &scalar::spe_resize2d_nearest_nc<float, 32, kHalf, kFloor>) :
                                                (rpf ? &scalar::spe_resize2d_nearest_nc<float, 32, kAsym, kRoundPf> :
                                                       &scalar::spe_resize2d_nearest_nc<float, 32, kAsym, kFloor>);
            const auto rvv_fn    = half_pixel ? (rpf ? &rvv::spe_resize2d_nearest_nc<float, 32, kHalf, kRoundPf> :
                                                       &rvv::spe_resize2d_nearest_nc<float, 32, kHalf, kFloor>) :
                                                (rpf ? &rvv::spe_resize2d_nearest_nc<float, 32, kAsym, kRoundPf> :
                                                       &rvv::spe_resize2d_nearest_nc<float, 32, kAsym, kFloor>);
            ASSERT_NO_FATAL_FAILURE(CheckKernel<float>("nearest f32", scalar_fn, half_pixel, false, rpf, false));
            ASSERT_NO_FATAL_FAILURE(CheckKernel<float>("nearest f32 rvv", rvv_fn, half_pixel, false, rpf, false));
            for (const Shape & s : kShapes) {
                const auto         in = MakeInput<float>(s);
                std::vector<float> a, b;
                ASSERT_NO_FATAL_FAILURE(RunGlobal(scalar_fn, s, in, a));
                ASSERT_NO_FATAL_FAILURE(RunGlobal(rvv_fn, s, in, b));
                ASSERT_NO_FATAL_FAILURE(ExpectBuffersEqual(a, b)) << "nearest f32 rvv vs scalar";
            }
        }
    }
}

TEST(SpeResize2dRvvTest, NearestF16MatchesScalarAndGolden) {
    for (bool half_pixel : { false, true }) {
        for (bool rpf : { false, true }) {
            const auto scalar_fn = half_pixel ?
                                       (rpf ? &scalar::spe_resize2d_nearest_nc<_spe_fp16_, 32, kHalf, kRoundPf> :
                                              &scalar::spe_resize2d_nearest_nc<_spe_fp16_, 32, kHalf, kFloor>) :
                                       (rpf ? &scalar::spe_resize2d_nearest_nc<_spe_fp16_, 32, kAsym, kRoundPf> :
                                              &scalar::spe_resize2d_nearest_nc<_spe_fp16_, 32, kAsym, kFloor>);
            const auto rvv_fn    = half_pixel ? (rpf ? &rvv::spe_resize2d_nearest_nc<_spe_fp16_, 32, kHalf, kRoundPf> :
                                                       &rvv::spe_resize2d_nearest_nc<_spe_fp16_, 32, kHalf, kFloor>) :
                                                (rpf ? &rvv::spe_resize2d_nearest_nc<_spe_fp16_, 32, kAsym, kRoundPf> :
                                                       &rvv::spe_resize2d_nearest_nc<_spe_fp16_, 32, kAsym, kFloor>);
            ASSERT_NO_FATAL_FAILURE(CheckKernel<_spe_fp16_>("nearest f16", scalar_fn, half_pixel, false, rpf, false));
            ASSERT_NO_FATAL_FAILURE(CheckKernel<_spe_fp16_>("nearest f16 rvv", rvv_fn, half_pixel, false, rpf, false));
            for (const Shape & s : kShapes) {
                const auto              in = MakeInput<_spe_fp16_>(s);
                std::vector<_spe_fp16_> a, b;
                ASSERT_NO_FATAL_FAILURE(RunGlobal(scalar_fn, s, in, a));
                ASSERT_NO_FATAL_FAILURE(RunGlobal(rvv_fn, s, in, b));
                ASSERT_NO_FATAL_FAILURE(ExpectBuffersEqual(a, b)) << "nearest f16 rvv vs scalar";
            }
        }
    }
}

TEST(SpeResize2dRvvTest, NearestI8MatchesScalarAndGolden) {
    for (bool half_pixel : { false, true }) {
        for (bool rpf : { false, true }) {
            const auto scalar_fn = half_pixel ? (rpf ? &scalar::spe_resize2d_nearest_nc<int8_t, 32, kHalf, kRoundPf> :
                                                       &scalar::spe_resize2d_nearest_nc<int8_t, 32, kHalf, kFloor>) :
                                                (rpf ? &scalar::spe_resize2d_nearest_nc<int8_t, 32, kAsym, kRoundPf> :
                                                       &scalar::spe_resize2d_nearest_nc<int8_t, 32, kAsym, kFloor>);
            const auto rvv_fn    = half_pixel ? (rpf ? &rvv::spe_resize2d_nearest_nc<int8_t, 32, kHalf, kRoundPf> :
                                                       &rvv::spe_resize2d_nearest_nc<int8_t, 32, kHalf, kFloor>) :
                                                (rpf ? &rvv::spe_resize2d_nearest_nc<int8_t, 32, kAsym, kRoundPf> :
                                                       &rvv::spe_resize2d_nearest_nc<int8_t, 32, kAsym, kFloor>);
            ASSERT_NO_FATAL_FAILURE(CheckKernel<int8_t>("nearest i8", scalar_fn, half_pixel, false, rpf, false));
            ASSERT_NO_FATAL_FAILURE(CheckKernel<int8_t>("nearest i8 rvv", rvv_fn, half_pixel, false, rpf, false));
            for (const Shape & s : kShapes) {
                const auto          in = MakeInput<int8_t>(s);
                std::vector<int8_t> a, b;
                ASSERT_NO_FATAL_FAILURE(RunGlobal(scalar_fn, s, in, a));
                ASSERT_NO_FATAL_FAILURE(RunGlobal(rvv_fn, s, in, b));
                ASSERT_NO_FATAL_FAILURE(ExpectBuffersEqual(a, b)) << "nearest i8 rvv vs scalar";
            }
        }
    }
}

// ---- linear: rvv matches scalar (tolerance) + both match golden -------------
TEST(SpeResize2dRvvTest, LinearF32MatchesScalarAndGolden) {
    for (bool half_pixel : { false, true }) {
        const auto scalar_fn = half_pixel ? &scalar::spe_resize2d_linear_nc<float, 32, kHalf> :
                                            &scalar::spe_resize2d_linear_nc<float, 32, kAsym>;
        const auto rvv_fn    = half_pixel ? &rvv::spe_resize2d_linear_nc<float, 32, kHalf> :
                                            &rvv::spe_resize2d_linear_nc<float, 32, kAsym>;
        ASSERT_NO_FATAL_FAILURE(CheckKernel<float>("linear f32", scalar_fn, half_pixel, true, false, false));
        ASSERT_NO_FATAL_FAILURE(CheckKernel<float>("linear f32 rvv", rvv_fn, half_pixel, true, false, true));
        for (const Shape & s : kShapes) {
            const auto         in = MakeInput<float>(s);
            std::vector<float> a, b;
            ASSERT_NO_FATAL_FAILURE(RunGlobal(scalar_fn, s, in, a));
            ASSERT_NO_FATAL_FAILURE(RunGlobal(rvv_fn, s, in, b));
            // two-stage f32 blend vs fused f32 weights: last-ulp differences only
            ASSERT_NO_FATAL_FAILURE(ExpectBuffersNear(AsFloat(a), AsFloat(b), 1e-5, 1e-5))
                << "linear f32 rvv vs scalar";
        }
    }
}

TEST(SpeResize2dRvvTest, LinearF16MatchesScalarAndGolden) {
    for (bool half_pixel : { false, true }) {
        const auto scalar_fn = half_pixel ? &scalar::spe_resize2d_linear_nc<_spe_fp16_, 32, kHalf> :
                                            &scalar::spe_resize2d_linear_nc<_spe_fp16_, 32, kAsym>;
        const auto rvv_fn    = half_pixel ? &rvv::spe_resize2d_linear_nc<_spe_fp16_, 32, kHalf> :
                                            &rvv::spe_resize2d_linear_nc<_spe_fp16_, 32, kAsym>;
        ASSERT_NO_FATAL_FAILURE(CheckKernel<_spe_fp16_>("linear f16", scalar_fn, half_pixel, true, false, false));
        ASSERT_NO_FATAL_FAILURE(CheckKernel<_spe_fp16_>("linear f16 rvv", rvv_fn, half_pixel, true, false, true));
        for (const Shape & s : kShapes) {
            const auto              in = MakeInput<_spe_fp16_>(s);
            std::vector<_spe_fp16_> a, b;
            ASSERT_NO_FATAL_FAILURE(RunGlobal(scalar_fn, s, in, a));
            ASSERT_NO_FATAL_FAILURE(RunGlobal(rvv_fn, s, in, b));
            ASSERT_NO_FATAL_FAILURE(ExpectBuffersNear(AsFloat(a), AsFloat(b), 2e-3, 2e-3))
                << "linear f16 rvv vs scalar";
        }
    }
}

// int8 linear rides the scalar artifact only (no rvv specialization).
TEST(SpeResize2dRvvTest, LinearI8ScalarGolden) {
    for (bool half_pixel : { false, true }) {
        const auto scalar_fn = half_pixel ? &scalar::spe_resize2d_linear_nc<int8_t, 32, kHalf> :
                                            &scalar::spe_resize2d_linear_nc<int8_t, 32, kAsym>;
        ASSERT_NO_FATAL_FAILURE(CheckKernel<int8_t>("linear i8", scalar_fn, half_pixel, true, false, false));
    }
}

TEST(SpeResize2dRvvTest, TiledViewEqualsGlobalAllModes_Full) {
    // scalar: all 18; rvv: all 16 registered shapes.
    CheckTiledEqual<float>("s lin f32 asym", &scalar::spe_resize2d_linear_nc<float, 32, kAsym>, false);
    CheckTiledEqual<float>("s lin f32 half", &scalar::spe_resize2d_linear_nc<float, 32, kHalf>, true);
    CheckTiledEqual<_spe_fp16_>("s lin f16 asym", &scalar::spe_resize2d_linear_nc<_spe_fp16_, 32, kAsym>, false);
    CheckTiledEqual<_spe_fp16_>("s lin f16 half", &scalar::spe_resize2d_linear_nc<_spe_fp16_, 32, kHalf>, true);
    CheckTiledEqual<int8_t>("s lin i8 asym", &scalar::spe_resize2d_linear_nc<int8_t, 32, kAsym>, false);
    CheckTiledEqual<int8_t>("s lin i8 half", &scalar::spe_resize2d_linear_nc<int8_t, 32, kHalf>, true);
    CheckTiledEqual<float>("s nn f32 a f", &scalar::spe_resize2d_nearest_nc<float, 32, kAsym, kFloor>, false);
    CheckTiledEqual<float>("s nn f32 a r", &scalar::spe_resize2d_nearest_nc<float, 32, kAsym, kRoundPf>, false);
    CheckTiledEqual<float>("s nn f32 h f", &scalar::spe_resize2d_nearest_nc<float, 32, kHalf, kFloor>, true);
    CheckTiledEqual<float>("s nn f32 h r", &scalar::spe_resize2d_nearest_nc<float, 32, kHalf, kRoundPf>, true);
    CheckTiledEqual<_spe_fp16_>("s nn f16 a f", &scalar::spe_resize2d_nearest_nc<_spe_fp16_, 32, kAsym, kFloor>, false);
    CheckTiledEqual<_spe_fp16_>("s nn f16 a r", &scalar::spe_resize2d_nearest_nc<_spe_fp16_, 32, kAsym, kRoundPf>,
                                false);
    CheckTiledEqual<_spe_fp16_>("s nn f16 h f", &scalar::spe_resize2d_nearest_nc<_spe_fp16_, 32, kHalf, kFloor>, true);
    CheckTiledEqual<_spe_fp16_>("s nn f16 h r", &scalar::spe_resize2d_nearest_nc<_spe_fp16_, 32, kHalf, kRoundPf>,
                                true);
    CheckTiledEqual<int8_t>("s nn i8 a f", &scalar::spe_resize2d_nearest_nc<int8_t, 32, kAsym, kFloor>, false);
    CheckTiledEqual<int8_t>("s nn i8 a r", &scalar::spe_resize2d_nearest_nc<int8_t, 32, kAsym, kRoundPf>, false);
    CheckTiledEqual<int8_t>("s nn i8 h f", &scalar::spe_resize2d_nearest_nc<int8_t, 32, kHalf, kFloor>, true);
    CheckTiledEqual<int8_t>("s nn i8 h r", &scalar::spe_resize2d_nearest_nc<int8_t, 32, kHalf, kRoundPf>, true);
    CheckTiledEqual<float>("r lin f32 asym", &rvv::spe_resize2d_linear_nc<float, 32, kAsym>, false);
    CheckTiledEqual<float>("r lin f32 half", &rvv::spe_resize2d_linear_nc<float, 32, kHalf>, true);
    CheckTiledEqual<_spe_fp16_>("r lin f16 asym", &rvv::spe_resize2d_linear_nc<_spe_fp16_, 32, kAsym>, false);
    CheckTiledEqual<_spe_fp16_>("r lin f16 half", &rvv::spe_resize2d_linear_nc<_spe_fp16_, 32, kHalf>, true);
    CheckTiledEqual<float>("r nn f32 a f", &rvv::spe_resize2d_nearest_nc<float, 32, kAsym, kFloor>, false);
    CheckTiledEqual<float>("r nn f32 a r", &rvv::spe_resize2d_nearest_nc<float, 32, kAsym, kRoundPf>, false);
    CheckTiledEqual<float>("r nn f32 h f", &rvv::spe_resize2d_nearest_nc<float, 32, kHalf, kFloor>, true);
    CheckTiledEqual<float>("r nn f32 h r", &rvv::spe_resize2d_nearest_nc<float, 32, kHalf, kRoundPf>, true);
    CheckTiledEqual<_spe_fp16_>("r nn f16 a f", &rvv::spe_resize2d_nearest_nc<_spe_fp16_, 32, kAsym, kFloor>, false);
    CheckTiledEqual<_spe_fp16_>("r nn f16 a r", &rvv::spe_resize2d_nearest_nc<_spe_fp16_, 32, kAsym, kRoundPf>, false);
    CheckTiledEqual<_spe_fp16_>("r nn f16 h f", &rvv::spe_resize2d_nearest_nc<_spe_fp16_, 32, kHalf, kFloor>, true);
    CheckTiledEqual<_spe_fp16_>("r nn f16 h r", &rvv::spe_resize2d_nearest_nc<_spe_fp16_, 32, kHalf, kRoundPf>, true);
    CheckTiledEqual<int8_t>("r nn i8 a f", &rvv::spe_resize2d_nearest_nc<int8_t, 32, kAsym, kFloor>, false);
    CheckTiledEqual<int8_t>("r nn i8 a r", &rvv::spe_resize2d_nearest_nc<int8_t, 32, kAsym, kRoundPf>, false);
    CheckTiledEqual<int8_t>("r nn i8 h f", &rvv::spe_resize2d_nearest_nc<int8_t, 32, kHalf, kFloor>, true);
    CheckTiledEqual<int8_t>("r nn i8 h r", &rvv::spe_resize2d_nearest_nc<int8_t, 32, kHalf, kRoundPf>, true);
}
