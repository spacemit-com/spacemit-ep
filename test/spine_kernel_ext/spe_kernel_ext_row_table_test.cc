// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Semantic tests for the v2 row-table window kernels (dwconv / avg pool / max
// pool). The reference is an INDEPENDENT naive implementation over an image
// in GLOBAL coordinates (ONNX pooling/conv semantics, padding excluded from
// reads); each test slices the image into a row table (dense rows, physically
// W-strided rows, ring-ordered rows, nullptr padding rows) and checks the
// kernel reproduces the reference exactly. This pins the ABI contract —
// semantic validity vs physical readability, dilated taps, the avg
// include/exclude-pad divisor, and the max all-negative boundary — that the
// RVV specializations must also honor.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
#include "core/core.h"
#endif

namespace {
namespace sk = mlir::speir::spekernel;

namespace ext = mlir::speir::spekernel_ext;
using sk::spe_epilogue_params_t;

template <typename Fn> void ForEachBackend(Fn fn) {
    {
        SCOPED_TRACE("scalar");
        fn(std::false_type{});
    }
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    {
        SCOPED_TRACE("rvv");
        fn(std::true_type{});
    }
#endif
}

template <bool UseRvv, typename Fn> void RunOnWorker(Fn fn) {
    if constexpr (UseRvv) {
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        spert::Stream stream{ 1 };
        ASSERT_TRUE(stream.valid());
        auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) { fn(); });
        ASSERT_TRUE(future.valid());
        ASSERT_EQ(future.sync(), spert::Status::Ok);
#endif
    } else {
        fn();
    }
}

// The image under test lives in float; every dtype variant converts through
// float at the boundaries, so the expected values are computed once per case
// in float and compared with a dtype-scaled tolerance.
constexpr int64_t kNb = 32;

struct Geometry {
    int64_t kh{ 3 }, kw{ 3 };
    int64_t sh{ 1 }, sw{ 1 };
    int64_t dh{ 1 }, dw{ 1 };
};

int64_t RequiredRows(const Geometry & g, int64_t oh = 1) {
    return (oh - 1) * g.sh + (g.kh - 1) * g.dh + 1;
}

int64_t RequiredW(int64_t ow, const Geometry & g) {
    return (ow - 1) * g.sw + (g.kw - 1) * g.dw + 1;
}

// A dense [H, W, C] float image plus the logical window it is viewed through.
struct WindowCase {
    std::vector<float> image;             // [H, W, C]
    int64_t            H{ 0 }, W{ 0 }, C{ 0 };
    int64_t            h0{ 0 }, w0{ 0 };  // window top-left in IMAGE coords (may be negative)
    Geometry           g;
    int64_t            cin{ 0 };          // channel count of this block (<= C)
};

float ImageAt(const WindowCase & c, int64_t h, int64_t w, int64_t ch) {
    return c.image[(h * c.W + w) * c.C + ch];
}

// --- independent naive references (ONNX global-coordinate semantics) --------

std::vector<float> NaiveAvg(const WindowCase & c, int64_t oh, int64_t ow, bool count_include_pad, bool relu = true) {
    std::vector<float> out(static_cast<std::size_t>(oh * ow * c.cin), 0.0f);
    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (int64_t owi = 0; owi < ow; ++owi) {
            for (int64_t ch = 0; ch < c.cin; ++ch) {
                double  sum     = 0.0;
                int64_t taps    = 0;
                int64_t in_taps = 0;
                for (int64_t khi = 0; khi < c.g.kh; ++khi) {
                    for (int64_t kwi = 0; kwi < c.g.kw; ++kwi) {
                        const int64_t ih = c.h0 + ohi * c.g.sh + khi * c.g.dh;
                        const int64_t iw = c.w0 + owi * c.g.sw + kwi * c.g.dw;
                        ++taps;
                        if (ih < 0 || ih >= c.H || iw < 0 || iw >= c.W) {
                            continue;  // padding tap: contributes 0
                        }
                        sum += ImageAt(c, ih, iw, ch);
                        ++in_taps;
                    }
                }
                const double divisor = count_include_pad ? static_cast<double>(taps) : static_cast<double>(in_taps);
                float        v       = in_taps == 0 ? 0.0f : static_cast<float>(sum / divisor);
                // The avg instantiation carries the MINMAXCLIP (ReLU-on-average)
                // epilogue tag, mirroring the v1 kernel contract.
                if (relu && v < 0.0f) {
                    v = 0.0f;
                }
                out[(ohi * ow + owi) * c.cin + ch] = v;
            }
        }
    }
    return out;
}

std::vector<float> NaiveMax(const WindowCase & c, int64_t oh, int64_t ow) {
    std::vector<float> out(static_cast<std::size_t>(oh * ow * c.cin));
    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (int64_t owi = 0; owi < ow; ++owi) {
            for (int64_t ch = 0; ch < c.cin; ++ch) {
                float acc = -std::numeric_limits<float>::infinity();
                for (int64_t khi = 0; khi < c.g.kh; ++khi) {
                    for (int64_t kwi = 0; kwi < c.g.kw; ++kwi) {
                        const int64_t ih = c.h0 + ohi * c.g.sh + khi * c.g.dh;
                        const int64_t iw = c.w0 + owi * c.g.sw + kwi * c.g.dw;
                        if (ih < 0 || ih >= c.H || iw < 0 || iw >= c.W) {
                            continue;
                        }
                        acc = std::fmax(acc, ImageAt(c, ih, iw, ch));
                    }
                }
                out[(ohi * ow + owi) * c.cin + ch] = acc;
            }
        }
    }
    return out;
}

std::vector<float> NaiveDwConv(const WindowCase &         c,
                               const std::vector<float> & weight,  // [kh, kw, cin]
                               const std::vector<float> & bias,    // [cin] or empty
                               int64_t                    oh,
                               int64_t                    ow,
                               const float *              clip,             // {min, max} or null
                               const std::vector<float> * pad = nullptr) {  // [cin] fill value or null
    std::vector<float> out(static_cast<std::size_t>(oh * ow * c.cin));
    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (int64_t owi = 0; owi < ow; ++owi) {
            for (int64_t ch = 0; ch < c.cin; ++ch) {
                double acc = 0.0;
                for (int64_t khi = 0; khi < c.g.kh; ++khi) {
                    for (int64_t kwi = 0; kwi < c.g.kw; ++kwi) {
                        const int64_t ih = c.h0 + ohi * c.g.sh + khi * c.g.dh;
                        const int64_t iw = c.w0 + owi * c.g.sw + kwi * c.g.dw;
                        if (ih < 0 || ih >= c.H || iw < 0 || iw >= c.W) {
                            if (pad != nullptr) {
                                // Image-padding tap: the fill value contributes
                                // like real input data.
                                acc += static_cast<double>((*pad)[ch]) * weight[(khi * c.g.kw + kwi) * c.cin + ch];
                            }
                            continue;
                        }
                        acc += static_cast<double>(ImageAt(c, ih, iw, ch)) * weight[(khi * c.g.kw + kwi) * c.cin + ch];
                    }
                }
                if (!bias.empty()) {
                    acc += bias[ch];
                }
                float v = static_cast<float>(acc);
                if (clip != nullptr) {
                    v = std::min(std::max(v, clip[0]), clip[1]);
                }
                out[(ohi * ow + owi) * c.cin + ch] = v;
            }
        }
    }
    return out;
}

// --- row-table construction ----------------------------------------------------

// Physical layout variants the row table must survive.
enum class RowLayout {
    kDense,     // rows point into a packed plane, iw_stride == C
    kWStrided,  // rows point into a padded plane, iw_stride > C
    kRing,      // rows are permuted through ring slots (order-independent)
};

// The row table is TYPED: every row pointer points at T elements. The source
// image stays in float; the builder converts once when T is _spe_fp16_.
template <typename T> struct RowTable {
    std::vector<const T *> rows;
    std::vector<T>         storage;
    int64_t                valid_w_begin{ 0 };
    int64_t                valid_w_end{ 0 };
    int64_t                iw_stride{ 0 };
    int64_t                row_count{ 0 };
};

template <typename T> T ToT(float v) {
    return static_cast<T>(v);
}

template <typename T> RowTable<T> BuildRows(const WindowCase & c, int64_t oh, int64_t required_w, RowLayout layout) {
    RowTable<T>   table;
    const int64_t required_rows = RequiredRows(c.g, oh);
    table.valid_w_begin         = std::max<int64_t>(-c.w0, 0);
    table.valid_w_begin         = std::min<int64_t>(table.valid_w_begin, required_w);
    const int64_t end           = c.W - c.w0;
    table.valid_w_end           = std::max<int64_t>(end, table.valid_w_begin);
    table.valid_w_end           = std::min<int64_t>(table.valid_w_end, required_w);
    const int64_t valid_cols    = table.valid_w_end - table.valid_w_begin;

    table.iw_stride      = (layout == RowLayout::kWStrided) ? 2 * c.C : c.C;
    const int64_t stride = table.iw_stride;

    // Pack EVERY layout into per-row storage (dense included): the row base is
    // the logical column `valid_w_begin`, so k < valid_cols is the only
    // populated region; the ring layout additionally permutes the row bases.
    const int64_t row_elems = required_w * stride;
    table.storage.assign(static_cast<std::size_t>(required_rows * row_elems), ToT<T>(-7777.0f));
    table.rows.resize(static_cast<std::size_t>(required_rows), nullptr);
    for (int64_t i = 0; i < required_rows; ++i) {
        const int64_t h = c.h0 + i;
        if (h < 0 || h >= c.H) {
            continue;  // image-padding row -> nullptr
        }
        const int64_t slot = (layout == RowLayout::kRing) ? ((h % required_rows + required_rows) % required_rows) : i;
        T *           dst  = table.storage.data() + slot * row_elems;
        for (int64_t k = 0; k < valid_cols; ++k) {
            const int64_t w = c.w0 + table.valid_w_begin + k;
            for (int64_t ch = 0; ch < c.cin; ++ch) {
                dst[k * stride + ch] = (w < c.W) ? ToT<T>(ImageAt(c, h, w, ch)) : ToT<T>(-7777.0f);
            }
        }
        table.rows[static_cast<std::size_t>(i)] = dst;
    }
    table.row_count = required_rows;
    return table;
}

// Append poisoned extra rows and raise input_row_count above the required
// minimum: the kernel must not touch rows its geometry does not reach.
template <typename T> void AppendPoisonRows(RowTable<T> & table, int64_t extra) {
    // The poison rows live in a process-stable buffer: resizing the table's
    // own storage would reallocate it and dangle every existing row pointer.
    static std::vector<T> poison;
    const int64_t         row_elems = 2048;
    const std::size_t     base      = poison.size();
    poison.resize(base + static_cast<std::size_t>(extra) * row_elems, ToT<T>(66666.0f));
    for (int64_t i = 0; i < extra; ++i) {
        table.rows.push_back(poison.data() + base + static_cast<std::size_t>(i) * row_elems);
    }
    table.row_count += extra;
}

WindowCase MakeCase(int64_t H, int64_t W, int64_t C, int64_t h0, int64_t w0, const Geometry & g, int64_t cin) {
    WindowCase c;
    c.H   = H;
    c.W   = W;
    c.C   = C;
    c.h0  = h0;
    c.w0  = w0;
    c.g   = g;
    c.cin = cin;
    c.image.resize(static_cast<std::size_t>(H * W * C));
    for (std::size_t i = 0; i < c.image.size(); ++i) {
        // Deterministic mixed-sign values: pooling must not assume non-negative
        // inputs (the max all-negative case relies on sign diversity).
        const float v = static_cast<float>((i * 37) % 61) / 7.0f - 4.0f;
        c.image[i]    = v;
    }
    return c;
}

// --- typed run + compare helpers -----------------------------------------------

template <typename T> void Compare(const std::vector<float> & expected, const std::vector<T> & actual, double tol) {
    ASSERT_EQ(expected.size(), actual.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double got = static_cast<double>(static_cast<float>(actual[i]));
        if (std::isinf(expected[i])) {
            ASSERT_TRUE(std::isinf(got) && (got < 0) == (expected[i] < 0)) << "element " << i;
            continue;
        }
        ASSERT_NEAR(got, expected[i], tol) << "element " << i;
    }
}

template <typename T, bool UseRvv, size_t epilogue = EPILOGUE_TYPE_MINMAXCLIP>
void RunAvg(const RowTable<T> &        table,
            const WindowCase &         c,
            int64_t                    oh,
            int64_t                    ow,
            bool                       count_include_pad,
            const std::vector<float> & expected,
            double                     tol) {
    std::vector<T> out(static_cast<std::size_t>(oh * ow * c.cin));
    auto           kernel = &sk::scalar::spe_pool2d_avg_nc<T, kNb, 3, 3, 1, 1, 1, 1, epilogue>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        kernel = &sk::rvv::spe_pool2d_avg_nc<T, kNb, 3, 3, 1, 1, 1, 1, epilogue>;
    }
#endif
    kernel(table.rows.data(), out.data(), table.row_count, table.valid_w_begin, table.valid_w_end, table.iw_stride,
           c.cin, oh, ow, ow * c.cin, c.cin, count_include_pad ? 1 : 0);
    Compare(expected, out, tol);
}

template <typename T, bool UseRvv>
void RunMax(const RowTable<T> &        table,
            const WindowCase &         c,
            int64_t                    oh,
            int64_t                    ow,
            const std::vector<float> & expected,
            double                     tol) {
    std::vector<T> out(static_cast<std::size_t>(oh * ow * c.cin));
    auto           kernel = &sk::scalar::spe_pool2d_max_nc<T, kNb, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        kernel = &sk::rvv::spe_pool2d_max_nc<T, kNb, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
    }
#endif
    kernel(table.rows.data(), out.data(), table.row_count, table.valid_w_begin, table.valid_w_end, table.iw_stride,
           c.cin, oh, ow, ow * c.cin, c.cin);
    Compare(expected, out, tol);
}

template <typename T,
          bool    UseRvv,
          int64_t NB = 16,
          int     KH = 3,
          int     KW = 3,
          int     SH = 1,
          int     SW = 1,
          int     DH = 1,
          int     DW = 1>
void RunDw(const RowTable<T> &        table,
           const WindowCase &         c,
           const std::vector<float> & weight,
           const std::vector<float> & bias,
           const float *              clip,
           int64_t                    oh,
           int64_t                    ow,
           const std::vector<float> & expected,
           double                     tol,
           const std::vector<float> * pad = nullptr) {
    std::vector<T> out(static_cast<std::size_t>(oh * ow * c.cin + 2), static_cast<T>(-99));
    // The kernel's weight ABI is ONE packed channel block in the [KH, KW, NB]
    // layout (zero-padded beyond the real channel count); the naive reference
    // stays compact [KH, KW, cin] — expand here so both read the same taps.
    // A tail-block kernel that strided by cin instead of nb would interleave
    // the taps wrongly (the c_count < nb defect this pins).
    std::vector<T> w(static_cast<std::size_t>(KH * KW * NB), static_cast<T>(0));
    for (int64_t tap = 0; tap < KH * KW; ++tap) {
        for (int64_t ch = 0; ch < c.cin; ++ch) {
            w[static_cast<std::size_t>(tap * NB + ch)] =
                static_cast<T>(weight[static_cast<std::size_t>(tap * c.cin + ch)]);
        }
    }
    std::vector<float>           mutable_bias = bias;  // the epilogue struct takes a non-const float*
    spe_epilogue_params_t<float> epi{};
    epi.parameters.AddBias.bias           = mutable_bias.empty() ? nullptr : mutable_bias.data();
    epi.parameters.AddBias.bias_stride_0  = 0;
    epi.parameters.MinMaxClip.f_min_value = clip ? clip[0] : -std::numeric_limits<float>::infinity();
    epi.parameters.MinMaxClip.f_max_value = clip ? clip[1] : std::numeric_limits<float>::infinity();
    // The per-channel pad fill value rides the trailing pointer (nullptr =
    // literal zero, the state every pad-carrying conv is compiled with today).
    std::vector<T> pad_typed;
    if (pad != nullptr) {
        pad_typed.resize(static_cast<std::size_t>(c.cin));
        for (int64_t ch = 0; ch < c.cin; ++ch) {
            pad_typed[static_cast<std::size_t>(ch)] = static_cast<T>((*pad)[ch]);
        }
    }
    auto kernel = &sk::scalar::spe_conv2d_dw_nc<T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        kernel = &sk::rvv::spe_conv2d_dw_nc<T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
    }
#endif
    RunOnWorker<UseRvv>([&] {
        kernel(table.rows.data(), w.data(), out.data() + 1, table.row_count, table.valid_w_begin, table.valid_w_end,
               table.iw_stride, c.cin, oh, ow, ow * c.cin, c.cin, &epi, pad_typed.empty() ? nullptr : pad_typed.data());
    });
    EXPECT_EQ(out.front(), static_cast<T>(-99));
    EXPECT_EQ(out.back(), static_cast<T>(-99));
    Compare(expected, std::vector<T>(out.begin() + 1, out.end() - 1), tol);
}

// --- fixtures ------------------------------------------------------------------

struct RowTableDtypeParam {
    const char * name;
    double       tol;
    bool         rvv;
};

const RowTableDtypeParam kScalarF32{ "f32", 1e-5, false };
const RowTableDtypeParam kScalarF16{ "f16", 5e-2, false };
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
const RowTableDtypeParam kRvvF32{ "f32", 1e-5, true };
const RowTableDtypeParam kRvvF16{ "f16", 5e-2, true };
#endif

class RowTableKernelTest : public ::testing::TestWithParam<RowTableDtypeParam> {};

class RowTableKernelFullTest : public RowTableKernelTest {};

// Each TEST_P dispatches its typed body once per dtype through these helpers:
// the table builder and the kernel call must see the SAME element type.

template <typename T, bool UseRvv> void AvgIncludeExcludePadAcrossLayouts(const RowTableDtypeParam & p) {
    // 6x8 image, 3x3 s1 window at the top-left corner: left/top padding rows
    // and columns, right/bottom fully inside.
    WindowCase    c           = MakeCase(6, 8, 32, -1, -1, Geometry{}, 32);
    const int64_t ow          = 5;
    const auto    include_pad = NaiveAvg(c, 4, ow, true);
    const auto    exclude_pad = NaiveAvg(c, 4, ow, false);
    ASSERT_NE(include_pad, exclude_pad);  // the two divisors really differ

    for (auto layout : { RowLayout::kDense, RowLayout::kWStrided, RowLayout::kRing }) {
        const auto table = BuildRows<T>(c, 4, RequiredW(ow, c.g), layout);
        ASSERT_NE(table.valid_w_begin, 0);  // left padding really in play
        RunAvg<T, UseRvv>(table, c, 4, ow, true, include_pad, p.tol);
        RunAvg<T, UseRvv>(table, c, 4, ow, false, exclude_pad, p.tol);
    }
}

// Both vector paths and channel tails must preserve negative averages when
// no activation was requested, while the legacy clipped kernel still clips.
template <typename T, bool UseRvv> void AvgEpilogueAcrossInteriorAndEdges(const RowTableDtypeParam & p) {
    for (const int64_t origin : { -1, 0 }) {
        for (const int64_t channels : { 5, 32 }) {
            WindowCase c = MakeCase(6, 8, 32, origin, origin, Geometry{}, channels);
            for (auto & value : c.image) {
                value = -std::fabs(value) - 0.25f;
            }
            for (const bool include_pad : { false, true }) {
                const auto expected = NaiveAvg(c, 2, 4, include_pad, false);
                ASSERT_LT(expected.front(), 0.0f);
                for (auto layout : { RowLayout::kDense, RowLayout::kWStrided, RowLayout::kRing }) {
                    const auto table = BuildRows<T>(c, 2, RequiredW(4, c.g), layout);
                    RunAvg<T, UseRvv, EPILOGUE_TYPE_NONE>(table, c, 2, 4, include_pad, expected, p.tol);
                    RunAvg<T, UseRvv>(table, c, 2, 4, include_pad, NaiveAvg(c, 2, 4, include_pad), p.tol);
                }
            }
        }
    }
}

// Fast interior unrolling may share loads, but each lane must keep ordered
// FP32 additions and division before the single output conversion. The width
// enters Fast8 and its odd tail; channels force complete and partial VL chunks.
template <typename T, bool UseRvv> void AvgInteriorOrderedFp32AndChannelTails(const RowTableDtypeParam &) {
    constexpr int64_t pitch = 37, width = 19, output_width = 17;
    const float       values[] = { 65504.0f, -65504.0f, 0.03125f, -0.0625f, 1.0f, 0.00006103515625f, -2.0f };
    std::vector<T>    input(3 * width * pitch);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = T(values[(i * 13 + i / pitch) % 7]);
    }
    const T * rows[3] = { input.data(), input.data() + width * pitch, input.data() + 2 * width * pitch };
    auto      kernel  = &sk::scalar::spe_pool2d_avg_nc<T, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        kernel = &sk::rvv::spe_pool2d_avg_nc<T, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
    }
#endif
    for (int64_t cin : { 5, 31, 32 }) {
        std::vector<T> out(output_width * pitch + 2, T(-99));
        kernel(rows, out.data() + 1, 3, 0, width, pitch, cin, 1, output_width, output_width * pitch, pitch, 1);
        for (int64_t x = 0; x < output_width; ++x) {
            for (int64_t c = 0; c < cin; ++c) {
                float sum = 0;
                for (int64_t y = 0; y < 3; ++y) {
                    for (int64_t k = 0; k < 3; ++k) {
                        sum += float(rows[y][(x + k) * pitch + c]);
                    }
                }
                EXPECT_EQ(float(out[1 + x * pitch + c]), float(T(sum / 9.0f))) << x << "/" << c;
            }
            for (int64_t c = cin; c < pitch; ++c) {
                EXPECT_EQ(float(out[1 + x * pitch + c]), -99);
            }
        }
        EXPECT_EQ(float(out.front()), -99);
        EXPECT_EQ(float(out.back()), -99);
    }
}

template <typename T, bool UseRvv> void MaxAllNegativeAndInfInputs(const RowTableDtypeParam & p) {
    // All-negative image: a zero-as-padding bug lifts every boundary window
    // to 0; the correct result stays negative.
    WindowCase c = MakeCase(5, 5, 32, -1, -1, Geometry{}, 32);
    for (auto & v : c.image) {
        v = -std::abs(v) - 1.0f;
    }
    const int64_t ow       = 3;
    const auto    expected = NaiveMax(c, 3, ow);
    for (float v : expected) {
        ASSERT_LT(v, 0.0f);
    }
    const auto table = BuildRows<T>(c, 3, RequiredW(ow, c.g), RowLayout::kDense);
    RunMax<T, UseRvv>(table, c, 3, ow, expected, p.tol);

    // A finite negative must win over a -inf tap and never poison the
    // accumulator through the padding path.
    WindowCase inf_case = MakeCase(4, 4, 32, 0, 0, Geometry{}, 32);
    for (auto & v : inf_case.image) {
        v = -1.0f;
    }
    inf_case.image[(1 * 4 + 2) * 32 + 7] = -std::numeric_limits<float>::infinity();
    const auto inf_expected              = NaiveMax(inf_case, 2, 2);
    // -inf is the minimum: it must NOT propagate upward through max (the
    // window's finite -1.0 wins) and must not be replaced by a zero pad.
    ASSERT_FLOAT_EQ(inf_expected[(0 * 2 + 0) * 32 + 7], -1.0f);
    const auto inf_table = BuildRows<T>(inf_case, 2, RequiredW(2, inf_case.g), RowLayout::kDense);
    // fp16 represents -inf; the cast round-trip keeps it.
    RunMax<T, UseRvv>(inf_table, inf_case, 2, 2, inf_expected, p.tol);

    // An ALL -inf window yields the accumulator seed: -inf itself, never the
    // float::lowest seed leaking through an fp16 round-trip mismatch.
    WindowCase all_inf = MakeCase(4, 4, 32, 0, 0, Geometry{}, 32);
    for (auto & v : all_inf.image) {
        v = -std::numeric_limits<float>::infinity();
    }
    const auto all_inf_expected = NaiveMax(all_inf, 2, 2);
    const auto all_inf_table    = BuildRows<T>(all_inf, 2, RequiredW(2, all_inf.g), RowLayout::kDense);
    ASSERT_TRUE(std::isinf(all_inf_expected[0]) && all_inf_expected[0] < 0);
    RunMax<T, UseRvv>(all_inf_table, all_inf, 2, 2, all_inf_expected, p.tol);
}

// The row-table fast path must match ND fmax semantics at every boundary:
// NaN is ignored, +0 wins over -0, and absent/numeric -inf taps stay -inf.
template <typename T, bool UseRvv> void MaxNonfiniteAndSignedZero(const RowTableDtypeParam &) {
    constexpr int64_t channels = 32, width = 11;
    const float       inf = std::numeric_limits<float>::infinity();
    const float       nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<T>    image(3 * width * channels);
    for (int64_t i = 0; i < 3 * width; ++i) {
        for (int64_t c = 0; c < channels; ++c) {
            const float value       = c % 5 == 0 ? -inf :
                                      c % 5 == 1 ? nan :
                                      c % 5 == 2 ? (i % 3 == 2 ? 0.0f : -0.0f) :
                                      c % 5 == 3 ? (i % 3 == 2 ? -0.0f : 0.0f) :
                                                   (i % 3 == 2 ? -2.0f : nan);
            image[i * channels + c] = T(value);
        }
    }
    const T * rows[3] = { image.data(), image.data() + width * channels, image.data() + 2 * width * channels };
    auto      kernel  = &sk::scalar::spe_pool2d_max_nc<T, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        kernel = &sk::rvv::spe_pool2d_max_nc<T, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
    }
#endif
    for (int64_t live : { 5, 32 }) {
        for (int mode : { 0, 1, 2 }) {
            SCOPED_TRACE(::testing::Message() << "live=" << live << " mode=" << mode);
            const T * table[3] = { mode == 2 ? nullptr : rows[0], mode == 1 ? nullptr : rows[1],
                                   mode == 2 ? nullptr : rows[2] };
            if (mode == 2) {
                table[1] = nullptr;
            }
            const int64_t  begin = mode == 1 ? 1 : 0;
            std::vector<T> out(9 * channels + 2, T(-99));
            kernel(table, out.data() + 1, 3, begin, width, channels, live, 1, 9, 9 * channels, channels);
            EXPECT_EQ(float(out.front()), -99);
            EXPECT_EQ(float(out.back()), -99);
            for (int64_t w = 0; w < 9; ++w) {
                for (int64_t c = 0; c < live; ++c) {
                    const float got = float(out[1 + w * channels + c]);
                    if (mode == 2 || c % 5 <= 1) {
                        EXPECT_TRUE(std::isinf(got) && got < 0) << w << "/" << c;
                    } else if (c % 5 <= 3) {
                        EXPECT_EQ(got, 0.0f) << w << "/" << c;
                        EXPECT_FALSE(std::signbit(got)) << w << "/" << c;
                    } else {
                        EXPECT_EQ(got, -2.0f) << w << "/" << c;
                    }
                }
                for (int64_t c = live; c < channels; ++c) {
                    EXPECT_EQ(float(out[1 + w * channels + c]), -99);
                }
            }
        }
    }
}

template <typename T, bool UseRvv> void NullTopAndBottomRows(const RowTableDtypeParam & p) {
    // Window wider than the image vertically: rows -2..-1 are nullptr.
    WindowCase    c            = MakeCase(4, 8, 32, -2, 0, Geometry{}, 32);
    const int64_t ow           = 6;
    const auto    max_expected = NaiveMax(c, 2, ow);
    const auto    avg_expected = NaiveAvg(c, 2, ow, false);
    const auto    table        = BuildRows<T>(c, 2, RequiredW(ow, c.g), RowLayout::kDense);
    ASSERT_EQ(table.rows[0], nullptr);
    ASSERT_EQ(table.rows[1], nullptr);
    RunMax<T, UseRvv>(table, c, 2, ow, max_expected, p.tol);
    RunAvg<T, UseRvv>(table, c, 2, ow, false, avg_expected, p.tol);
}

template <typename T, bool UseRvv> void InputRowCountAboveRequiredIgnored(const RowTableDtypeParam & p) {
    WindowCase    c        = MakeCase(5, 8, 32, 0, 0, Geometry{}, 32);
    const int64_t ow       = 6;
    auto          table    = BuildRows<T>(c, 3, RequiredW(ow, c.g), RowLayout::kDense);
    const auto    expected = NaiveMax(c, 3, ow);
    AppendPoisonRows(table, 4);
    ASSERT_GT(table.row_count, RequiredRows(c.g, 3));
    RunMax<T, UseRvv>(table, c, 3, ow, expected, p.tol);
}

template <typename T, bool UseRvv> void ChannelTail(const RowTableDtypeParam & p) {
    // cin < nb: the kernel computes only the first channels of the block.
    WindowCase     c        = MakeCase(4, 8, 32, 0, 0, Geometry{}, 5);
    const int64_t  ow       = 6;
    const auto     expected = NaiveMax(c, 2, ow);
    const auto     table    = BuildRows<T>(c, 2, RequiredW(ow, c.g), RowLayout::kDense);
    std::vector<T> out(static_cast<std::size_t>(2 * ow * 5), ToT<T>(12345.0f));
    auto           kernel = &sk::scalar::spe_pool2d_max_nc<T, kNb, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        kernel = &sk::rvv::spe_pool2d_max_nc<T, kNb, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
    }
#endif
    kernel(table.rows.data(), out.data(), table.row_count, table.valid_w_begin, table.valid_w_end, table.iw_stride, 5,
           2, ow, ow * 5, 5);
    Compare(expected, out, p.tol);
}

template <typename T, bool UseRvv> void DwConvBiasAndClip(const RowTableDtypeParam & p) {
    WindowCase         c  = MakeCase(6, 8, 16, -1, -1, Geometry{}, 16);
    const int64_t      ow = 6;
    std::vector<float> weight(static_cast<std::size_t>(9 * 16));
    for (std::size_t i = 0; i < weight.size(); ++i) {
        // signed tap: (i*13)%7 is size_t, so the -3 must happen in int domain
        weight[i] = (static_cast<int>(i % 7 * 13 % 7) - 3) * 0.25f;
    }
    const std::vector<float> bias(static_cast<std::size_t>(16), 0.5f);
    const float              clip[2]       = { -1.5f, 2.5f };
    const auto               expected_bias = NaiveDwConv(c, weight, bias, 4, ow, nullptr);
    const auto               expected_clip = NaiveDwConv(c, weight, bias, 4, ow, clip);
    for (auto layout : { RowLayout::kDense, RowLayout::kRing }) {
        const auto table = BuildRows<T>(c, 4, RequiredW(ow, c.g), layout);
        RunDw<T, UseRvv>(table, c, weight, bias, nullptr, 4, ow, expected_bias, p.tol);
        RunDw<T, UseRvv>(table, c, weight, bias, clip, 4, ow, expected_clip, p.tol);
    }
}

template <typename T, bool UseRvv, int KH, int SH, int DH, int64_t nb>
void DwWideChannels(const RowTableDtypeParam & p) {
    constexpr int64_t oh = 3, ow = 9;
    for (int64_t channels : { nb / 4 + 1, nb / 2 + 1, 3 * nb / 4 + 1, nb - 1, nb }) {
        for (bool edge : { false, true }) {
            Geometry geometry;
            geometry.kh = geometry.kw = KH;
            geometry.sh = geometry.sw = SH;
            geometry.dh = geometry.dw = DH;
            auto               c      = MakeCase(24, 32, channels, edge ? -1 : 0, edge ? -1 : 0, geometry, channels);
            std::vector<float> weight(KH * KH * channels), bias(channels), pad(channels);
            for (size_t i = 0; i < weight.size(); ++i) {
                weight[i] = (static_cast<int>(i % 7) - 3) * 0.25f;
            }
            for (int64_t ch = 0; ch < channels; ++ch) {
                bias[ch] = (ch % 5 - 2) * 0.25f;
                pad[ch]  = (ch % 3 - 1) * 0.5f;
            }
            const float clip[2]  = { -3.0f, 5.0f };
            const auto  expected = NaiveDwConv(c, weight, bias, oh, ow, clip, &pad);
            for (auto layout : { RowLayout::kDense, RowLayout::kWStrided, RowLayout::kRing }) {
                const auto table = BuildRows<T>(c, oh, RequiredW(ow, c.g), layout);
                RunDw<T, UseRvv, nb, KH, KH, SH, SH, DH, DH>(table, c, weight, bias, clip, oh, ow, expected, p.tol,
                                                             &pad);
            }
        }
    }
}

template <typename T, bool UseRvv, int NB> void DwGeometriesAndTails(const RowTableDtypeParam & p) {
    DwWideChannels<T, UseRvv, 3, 1, 1, NB>(p);
    DwWideChannels<T, UseRvv, 3, 2, 1, NB>(p);
    DwWideChannels<T, UseRvv, 5, 1, 1, NB>(p);
    DwWideChannels<T, UseRvv, 5, 2, 1, NB>(p);
    DwWideChannels<T, UseRvv, 3, 1, 2, NB>(p);
    DwWideChannels<T, UseRvv, 7, 1, 1, NB>(p);
}

template <typename T, bool UseRvv> void DwTargetBlockAndTails(const RowTableDtypeParam & p) {
    if constexpr (UseRvv) {
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        const auto vlen = spert::backend_info(spert::default_backend()).vlen;
        if (vlen == 32) {
            DwGeometriesAndTails<T, true, sizeof(T) == 4 ? 16 : 32>(p);
        } else {
            DwGeometriesAndTails<T, true, sizeof(T) == 4 ? 64 : 128>(p);
        }
#endif
    } else {
        DwGeometriesAndTails<T, false, 64>(p);
        DwWideChannels<T, false, 7, 1, 1, 32>(p);
    }
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
#define ROW_TABLE_TYPED_BODY(fn)            \
    const auto & p = GetParam();            \
    if (p.rvv) {                            \
        if (std::string(p.name) == "f32") { \
            fn<float, true>(p);             \
        } else {                            \
            fn<_spe_fp16_, true>(p);        \
        }                                   \
    } else {                                \
        if (std::string(p.name) == "f32") { \
            fn<float, false>(p);            \
        } else {                            \
            fn<_spe_fp16_, false>(p);       \
        }                                   \
    }
#else
#define ROW_TABLE_TYPED_BODY(fn)        \
    const auto & p = GetParam();        \
    if (std::string(p.name) == "f32") { \
        fn<float, false>(p);            \
    } else {                            \
        fn<_spe_fp16_, false>(p);       \
    }
#endif

TEST_P(RowTableKernelTest, AvgIncludeExcludePadAcrossLayouts) {
    ROW_TABLE_TYPED_BODY(AvgIncludeExcludePadAcrossLayouts);
}

TEST_P(RowTableKernelTest, AvgEpilogueAcrossInteriorAndEdges) {
    ROW_TABLE_TYPED_BODY(AvgEpilogueAcrossInteriorAndEdges);
}

TEST_P(RowTableKernelTest, AvgInteriorOrderedFp32AndChannelTails) {
    ROW_TABLE_TYPED_BODY(AvgInteriorOrderedFp32AndChannelTails);
}

TEST_P(RowTableKernelTest, MaxAllNegativeAndInfInputs) {
    ROW_TABLE_TYPED_BODY(MaxAllNegativeAndInfInputs);
}

TEST_P(RowTableKernelTest, MaxNonfiniteAndSignedZero) {
    ROW_TABLE_TYPED_BODY(MaxNonfiniteAndSignedZero);
}

TEST_P(RowTableKernelTest, NullTopAndBottomRows) {
    ROW_TABLE_TYPED_BODY(NullTopAndBottomRows);
}

TEST_P(RowTableKernelTest, InputRowCountAboveRequiredIgnored) {
    ROW_TABLE_TYPED_BODY(InputRowCountAboveRequiredIgnored);
}

TEST_P(RowTableKernelTest, ChannelTail) {
    ROW_TABLE_TYPED_BODY(ChannelTail);
}

TEST_P(RowTableKernelFullTest, DwTargetBlockAndTails) {
    ROW_TABLE_TYPED_BODY(DwTargetBlockAndTails);
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(RowTableKernelAbiTest, DwRejectsOversizedBlockWithSingleChannelTail) {
    const auto    vlen = spert::backend_info(spert::default_backend()).vlen;
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [vlen](spert::Context *) {
        const auto expect_invalid = [](auto kernel) {
            EXPECT_THROW(kernel(nullptr, nullptr, nullptr, 0, 0, 0, 1, 1, 0, 0, 1, 1, nullptr, nullptr),
                         std::invalid_argument);
        };
        if (vlen == 32) {
            expect_invalid(sk::rvv::spe_conv2d_dw_nc<float, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>);
            expect_invalid(
                sk::rvv::spe_conv2d_dw_nc<_spe_fp16_, 64, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>);
            expect_invalid(
                sk::rvv::spe_conv2d_dw_nc<int8_t, 128, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);
        } else {
            expect_invalid(sk::rvv::spe_conv2d_dw_nc<float, 128, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>);
        }
    });
    ASSERT_TRUE(future.valid());
    EXPECT_EQ(future.sync(), spert::Status::Ok);
}
#endif

TEST_P(RowTableKernelTest, DwConvBiasAndClip) {
    ROW_TABLE_TYPED_BODY(DwConvBiasAndClip);
}

template <typename T, bool UseRvv> void StridedAndDilatedGeometryFor(const RowTableDtypeParam & p) {
    // Stride 2 and dilation 2, each alone and both riding the same
    // instantiation surface the compiler emits. Every variant cross-checks the
    // three physical row layouts against the naive reference, in BOTH dtypes —
    // stride 2 also drives the interior pair-merge (s = sw/dw = 2 < kw), the
    // shape the ResNet-family strided pool lowers to.
    struct Variant {
        int64_t sh, sw, dh, dw;
        bool    strided;
        bool    dilated;
    };

    auto strided_fn = &sk::scalar::spe_pool2d_max_nc<T, kNb, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>;
    auto dilated_fn = &sk::scalar::spe_pool2d_max_nc<T, kNb, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        strided_fn = &sk::rvv::spe_pool2d_max_nc<T, kNb, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>;
        dilated_fn = &sk::rvv::spe_pool2d_max_nc<T, kNb, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>;
    }
#endif
    const std::vector<Variant> variants = {
        { 2, 2, 1, 1, true,  false },
        { 1, 1, 2, 2, false, true  }
    };
    for (const auto & v : variants) {
        Geometry g;
        g.sh                   = v.sh;
        g.sw                   = v.sw;
        g.dh                   = v.dh;
        g.dw                   = v.dw;
        WindowCase    c        = MakeCase(12, 14, 32, -1, -2, g, 32);
        const int64_t oh       = 4;
        const int64_t ow       = 4;
        const auto    expected = NaiveMax(c, oh, ow);
        for (auto layout : { RowLayout::kDense, RowLayout::kWStrided, RowLayout::kRing }) {
            const auto     table = BuildRows<T>(c, oh, RequiredW(ow, g), layout);
            std::vector<T> out(static_cast<std::size_t>(oh * ow * 32), ToT<T>(0.0f));
            (v.strided ? strided_fn : dilated_fn)(table.rows.data(), out.data(), table.row_count, table.valid_w_begin,
                                                  table.valid_w_end, table.iw_stride, 32, oh, ow, ow * 32, 32);
            Compare(expected, out, p.tol);
        }

        // An all-valid INTERIOR window of the same geometry: the pair-merged
        // fast path with adjacent output columns sharing tap columns.
        WindowCase     interior      = MakeCase(12, 14, 32, 2, 1, g, 32);
        const auto     interior_rect = NaiveMax(interior, oh, ow);
        const auto     interior_rows = BuildRows<T>(interior, oh, RequiredW(ow, g), RowLayout::kDense);
        std::vector<T> interior_out(static_cast<std::size_t>(oh * ow * 32), ToT<T>(0.0f));
        (v.strided ? strided_fn : dilated_fn)(interior_rows.rows.data(), interior_out.data(), interior_rows.row_count,
                                              interior_rows.valid_w_begin, interior_rows.valid_w_end,
                                              interior_rows.iw_stride, 32, oh, ow, ow * 32, 32);
        Compare(interior_rect, interior_out, p.tol);
    }
}

TEST_P(RowTableKernelTest, StridedAndDilatedGeometry) {
    ROW_TABLE_TYPED_BODY(StridedAndDilatedGeometryFor);
}

template <typename T, bool UseRvv> void Max5x5S1For(const RowTableDtypeParam & p) {
    // 5x5 s1 window: the interior pair-merge shares s = sw/dw = 1 of the 5 taps
    // per row between adjacent output columns (4 shared taps), and the edge path
    // resolves the valid kwi range arithmetically over the 5-tap row.
    Geometry g;
    g.kh = 5;
    g.kw = 5;

    auto max5_fn = &sk::scalar::spe_pool2d_max_nc<T, kNb, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        max5_fn = &sk::rvv::spe_pool2d_max_nc<T, kNb, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
    }
#endif
    // Edge window: left/top padding in play, right/bottom inside.
    WindowCase    c        = MakeCase(12, 14, 32, -2, -3, g, 32);
    const int64_t oh       = 4;
    const int64_t ow       = 4;
    const auto    expected = NaiveMax(c, oh, ow);
    for (auto layout : { RowLayout::kDense, RowLayout::kWStrided, RowLayout::kRing }) {
        const auto     table = BuildRows<T>(c, oh, RequiredW(ow, g), layout);
        std::vector<T> out(static_cast<std::size_t>(oh * ow * 32), ToT<T>(0.0f));
        max5_fn(table.rows.data(), out.data(), table.row_count, table.valid_w_begin, table.valid_w_end, table.iw_stride,
                32, oh, ow, ow * 32, 32);
        Compare(expected, out, p.tol);
    }

    // An all-valid INTERIOR window of the same geometry: the pair-merged fast
    // path with adjacent output columns sharing tap columns.
    WindowCase     interior      = MakeCase(12, 14, 32, 2, 3, g, 32);
    const auto     interior_rect = NaiveMax(interior, oh, ow);
    const auto     interior_rows = BuildRows<T>(interior, oh, RequiredW(ow, g), RowLayout::kDense);
    std::vector<T> interior_out(static_cast<std::size_t>(oh * ow * 32), ToT<T>(0.0f));
    max5_fn(interior_rows.rows.data(), interior_out.data(), interior_rows.row_count, interior_rows.valid_w_begin,
            interior_rows.valid_w_end, interior_rows.iw_stride, 32, oh, ow, ow * 32, 32);
    Compare(interior_rect, interior_out, p.tol);
}

TEST_P(RowTableKernelTest, Max5x5S1) {
    ROW_TABLE_TYPED_BODY(Max5x5S1For);
}

TEST(RowTableKernelAbiTest, AvgEpilogueUsesOrderedReluWithoutImplicitUpperBound) {
    EXPECT_FALSE(ext::AveragePoolEpilogue(ext::EpilogueKind::kClamp).has_value());
    // The only nonzero tap is the centre. Division by nine rounds the
    // negative subnormal to -0, observable only if ReLU uses an ordered <.
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv  = decltype(rvv_tag)::value;
        auto           none_fn = &sk::scalar::spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
        auto           clip_fn = &sk::scalar::spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            none_fn = &sk::rvv::spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
            clip_fn = &sk::rvv::spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>;
        }
#endif
        float  image[3][12]{};
        auto * center = image[1] + 4;
        center[0]     = -18.f;
        center[1]     = 27.f;
        center[2]     = std::numeric_limits<float>::quiet_NaN();
        center[3]     = -std::numeric_limits<float>::denorm_min();
        for (const bool edge : { false, true }) {
            const float * rows[] = { edge ? nullptr : image[0], edge ? center : image[1], edge ? nullptr : image[2] };
            const auto check = [&](auto kernel, float negative) {
                float output[4]{};
                kernel(rows, output, 3, edge ? 1 : 0, edge ? 2 : 3, 4, 4, 1, 1, 4, 4, 1);
                EXPECT_EQ(output[0], negative);
                EXPECT_EQ(output[1], 3.f);
                EXPECT_TRUE(std::isnan(output[2]));
                EXPECT_EQ(output[3], 0.f);
                EXPECT_TRUE(std::signbit(output[3]));
            };
            check(none_fn, -2.f);
            check(clip_fn, 0.f);
        }
    });
}

TEST(RowTableKernelAbiTest, OhGreaterThanOneCall) {
    // The ABI does not cap oh at 1: a two-output-row call reads rows
    // [0, (oh-1)*sh + (kh-1)*dh + 1) of the table. The oh/wi macro-stepped
    // dwconv lowering emits exactly this shape (the row table grows beyond
    // the kernel height); the contract is pinned independently here.
    Geometry      g;
    WindowCase    c        = MakeCase(8, 8, 32, 0, 0, g, 32);
    const int64_t oh       = 2;
    const int64_t ow       = 6;
    const auto    expected = NaiveMax(c, oh, ow);
    const auto    table    = BuildRows<float>(c, 2, RequiredW(ow, g), RowLayout::kDense);
    ASSERT_GE(table.row_count, RequiredRows(g, oh));  // the table covers the oh=2 call
    ForEachBackend([&](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        auto           max_fn = &sk::scalar::spe_pool2d_max_nc<float, kNb, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            max_fn = &sk::rvv::spe_pool2d_max_nc<float, kNb, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
        }
#endif
        std::vector<float> out(static_cast<std::size_t>(oh * ow * 32), 0.0f);
        max_fn(table.rows.data(), out.data(), table.row_count, table.valid_w_begin, table.valid_w_end, table.iw_stride,
               32, oh, ow, ow * 32, 32);
        Compare(expected, out, 1e-5);
    });
}

TEST(RowTableKernelAbiTest, InteriorRowsDeriveFromOh) {
    Geometry           g;
    WindowCase         c  = MakeCase(12, 14, 16, 2, 3, g, 16);  // window fully inside the image
    const int64_t      oh = 2;
    const int64_t      ow = 6;
    std::vector<float> weight(3 * 3 * 16);
    for (std::size_t i = 0; i < weight.size(); ++i) {
        weight[i] = static_cast<float>((i * 13) % 17) / 8.0f - 1.0f;
    }
    std::vector<float> bias(16);
    for (std::size_t i = 0; i < bias.size(); ++i) {
        bias[i] = static_cast<float>(i) / 16.0f;
    }
    const auto expected = NaiveDwConv(c, weight, bias, oh, ow, nullptr);
    const auto table    = BuildRows<float>(c, oh, RequiredW(ow, g), RowLayout::kDense);
    ForEachBackend([&](auto rvv_tag) {
        RunDw<float, decltype(rvv_tag)::value>(table, c, weight, bias, nullptr, oh, ow, expected, 1e-5);
    });
}

TEST(RowTableKernelAbiTest, PaddedWindowSplitsDenseMiddleFromEdgeTails) {
    Geometry           g;
    WindowCase         c  = MakeCase(12, 20, 16, -1, -1, g, 16);
    const int64_t      oh = 4;
    const int64_t      ow = 20;
    std::vector<float> weight(3 * 3 * 16);
    for (std::size_t i = 0; i < weight.size(); ++i) {
        weight[i] = static_cast<float>((i * 11) % 19) / 9.0f - 1.0f;
    }
    std::vector<float> bias(16);
    for (std::size_t i = 0; i < bias.size(); ++i) {
        bias[i] = static_cast<float>(i) / 64.0f;
    }
    const auto expected = NaiveDwConv(c, weight, bias, oh, ow, nullptr);
    const auto table    = BuildRows<float>(c, oh, RequiredW(ow, g), RowLayout::kDense);
    ForEachBackend([&](auto rvv_tag) {
        RunDw<float, decltype(rvv_tag)::value>(table, c, weight, bias, nullptr, oh, ow, expected, 1e-5);
    });
}

TEST(RowTableKernelAbiTest, DwPadVectorFillsPaddingTaps) {
    Geometry           g;
    WindowCase         c  = MakeCase(6, 8, 16, -1, -1, g, 16);
    const int64_t      oh = 2;
    const int64_t      ow = 7;
    std::vector<float> weight(3 * 3 * 16);
    for (std::size_t i = 0; i < weight.size(); ++i) {
        weight[i] = static_cast<float>((i * 11) % 19) / 9.0f - 1.0f;
    }
    std::vector<float> bias(16);
    for (std::size_t i = 0; i < bias.size(); ++i) {
        bias[i] = static_cast<float>(i) / 64.0f;
    }
    std::vector<float> pad(16);
    for (std::size_t i = 0; i < pad.size(); ++i) {
        pad[i] = static_cast<float>(i) / 16.0f - 1.0f;  // per-channel, mixed sign
    }
    const auto expected      = NaiveDwConv(c, weight, bias, oh, ow, nullptr, &pad);
    const auto expected_pad0 = NaiveDwConv(c, weight, bias, oh, ow, nullptr, nullptr);
    // Sanity: the non-zero pad must actually change the result somewhere.
    ASSERT_NE(expected, expected_pad0);
    const auto table = BuildRows<float>(c, oh, RequiredW(ow, g), RowLayout::kDense);
    ForEachBackend([&](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        RunDw<float, UseRvv>(table, c, weight, bias, nullptr, oh, ow, expected, 1e-5, &pad);
        // And nullptr keeps the historical zero-fill semantics.
        RunDw<float, UseRvv>(table, c, weight, bias, nullptr, oh, ow, expected_pad0, 1e-5);
    });
}

// Integer-only coverage: float oracle seeds, infinities and out-of-range
// float poison values above must never be converted to int8_t.
enum class SignedMaxBoundary { kInterior, kEdge, kEmptyWidth, kAllNull };

int8_t SignedMaxInput(int64_t h, int64_t w, int64_t channel, bool all_minimum) {
    if (all_minimum || channel % 4 == 2) {
        return std::numeric_limits<int8_t>::lowest();
    }
    if (channel % 4 == 1) {
        return static_cast<int8_t>(-128 + (h * 3 + w * 5 + channel) % 7);
    }
    constexpr int8_t extrema[] = { -128, -127, -1, 0, 1, 127 };
    return extrema[(h * 7 + w * 11 + channel) % 6];
}

template <size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void CheckSignedMaxWindow(int64_t cin, SignedMaxBoundary boundary, bool all_minimum = false) {
    SCOPED_TRACE(::testing::Message() << "nb=" << nb << " kh=" << kh << " kw=" << kw << " sh=" << sh << " sw=" << sw
                                      << " dh=" << dh << " dw=" << dw << " cin=" << cin
                                      << " boundary=" << static_cast<int>(boundary));
    ASSERT_GT(cin, 0);
    ASSERT_LE(cin, static_cast<int64_t>(nb));
    // Odd output width exercises the paired loop's single-column remainder;
    // oh != ow also covers the rectangular, multi-row ABI.
    constexpr int64_t           oh = 2, ow = 5;
    constexpr int64_t           required_rows = (oh - 1) * sh + (kh - 1) * dh + 1;
    constexpr int64_t           required_cols = (ow - 1) * sw + (kw - 1) * dw + 1;
    const bool                  edge          = boundary != SignedMaxBoundary::kInterior;
    const int64_t               h0 = edge ? -1 : 1, w0 = edge ? -1 : 1;
    const int64_t               height         = edge ? required_rows - 2 : required_rows + 2;
    const int64_t               width          = edge ? required_cols - 2 : required_cols + 2;
    const bool                  empty          = boundary == SignedMaxBoundary::kEmptyWidth;
    const bool                  all_null       = boundary == SignedMaxBoundary::kAllNull;
    const int64_t               valid_begin    = edge ? 1 : 0;
    const int64_t               valid_end      = empty ? valid_begin : (edge ? required_cols - 1 : required_cols);
    const int64_t               iw_stride      = cin + (edge ? 5 : 0);
    const int64_t               channel_offset = edge ? 2 : 0;
    constexpr int64_t           guard          = 9;
    const int64_t               row_elements   = (required_cols + 2) * iw_stride + 2 * guard;
    // Positive readable poison exposes accidental use of invalid columns or
    // inactive channels, even when every valid value in a channel is negative.
    std::vector<int8_t>         storage(required_rows * row_elements, 127);
    std::vector<const int8_t *> rows(required_rows + 1, nullptr);
    for (int64_t row = 0; row < required_rows; ++row) {
        const int64_t h = h0 + row;
        if (all_null || h < 0 || h >= height) {
            continue;
        }
        const int64_t slot = edge ? (row + 1) % required_rows : row;
        auto *        dst  = storage.data() + slot * row_elements + guard + iw_stride + channel_offset;
        rows[row]          = dst;  // Already positioned at valid_begin and this channel block.
        for (int64_t col = valid_begin; col < valid_end; ++col) {
            for (int64_t c = 0; c < cin; ++c) {
                dst[(col - valid_begin) * iw_stride + c] = SignedMaxInput(h, w0 + col, c, all_minimum);
            }
        }
    }
    // Extra table entries are outside the geometry, regardless of row_count.
    std::vector<int8_t> poison_row(row_elements, 127);
    rows.back()                          = poison_row.data();
    const auto          original_storage = storage;
    const auto          original_poison  = poison_row;
    const int64_t       ow_stride = cin + 3, oh_stride = ow * ow_stride + 7;
    std::vector<int8_t> actual(2 * guard + oh * oh_stride, 77);
    auto                expected = actual;
    // Independent global-coordinate oracle: no row-table pointer, tap-list or
    // edge-range arithmetic from the kernel participates in this computation.
    for (int64_t h = 0; h < oh; ++h) {
        for (int64_t w = 0; w < ow; ++w) {
            for (int64_t c = 0; c < cin; ++c) {
                int8_t value = std::numeric_limits<int8_t>::lowest();
                for (int64_t y = 0; y < static_cast<int64_t>(kh); ++y) {
                    for (int64_t x = 0; x < static_cast<int64_t>(kw); ++x) {
                        const int64_t ih = h0 + h * static_cast<int64_t>(sh) + y * static_cast<int64_t>(dh);
                        const int64_t iw = w0 + w * static_cast<int64_t>(sw) + x * static_cast<int64_t>(dw);
                        if (!empty && !all_null && ih >= 0 && ih < height && iw >= 0 && iw < width) {
                            value = std::max(value, SignedMaxInput(ih, iw, c, all_minimum));
                        }
                    }
                }
                expected[guard + h * oh_stride + w * ow_stride + c] = value;
            }
        }
    }
    ForEachBackend([&](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        auto           max_fn = &sk::scalar::spe_pool2d_max_nc<int8_t, nb, kh, kw, sh, sw, dh, dw, EPILOGUE_TYPE_NONE>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            max_fn = &sk::rvv::spe_pool2d_max_nc<int8_t, nb, kh, kw, sh, sw, dh, dw, EPILOGUE_TYPE_NONE>;
        }
#endif
        std::vector<int8_t> actual(2 * guard + oh * oh_stride, 77);
        max_fn(rows.data(), actual.data() + guard, rows.size(), valid_begin, valid_end, iw_stride, cin, oh, ow,
               oh_stride, ow_stride);
        EXPECT_EQ(actual, expected);  // Includes prefix/suffix, channel gaps and row gaps.
    });
    EXPECT_EQ(storage, original_storage);
    EXPECT_EQ(poison_row, original_poison);
}

template <size_t nb> void CheckSignedMaxGeometries() {
    for (const auto boundary : { SignedMaxBoundary::kInterior, SignedMaxBoundary::kEdge }) {
        CheckSignedMaxWindow<nb, 2, 2, 2, 2, 1, 1>(nb == 32 ? 1 : 33, boundary);
        CheckSignedMaxWindow<nb, 3, 3, 1, 1, 1, 1>(nb == 32 ? 31 : 64, boundary);
        CheckSignedMaxWindow<nb, 3, 3, 2, 2, 1, 1>(nb == 32 ? 32 : 127, boundary);
        CheckSignedMaxWindow<nb, 5, 5, 1, 1, 1, 1>(nb == 32 ? 5 : 128, boundary);
        CheckSignedMaxWindow<nb, 5, 5, 2, 2, 1, 1>(nb == 32 ? 17 : 65, boundary);
        CheckSignedMaxWindow<nb, 7, 7, 2, 2, 1, 1>(nb == 32 ? 32 : 1, boundary);
        CheckSignedMaxWindow<nb, 3, 3, 1, 1, 2, 2>(nb == 32 ? 31 : 32, boundary);
    }
}

TEST(RowTableKernelAbiTest, SignedInt8MaxPreservesAllRegisteredWindowContracts) {
    // cin stays within NB: the ABI does not promise arbitrary cin > NB.
    // K3 e8m1 can cover 128 lanes; this does not prove multi-VL strip mining.
    CheckSignedMaxGeometries<32>();
    CheckSignedMaxGeometries<128>();
}

TEST(RowTableKernelAbiTest, SignedInt8MaxEmptyAndMinimumWindowsKeepIntegerSeed) {
    CheckSignedMaxWindow<128, 3, 3, 2, 2, 1, 1>(5, SignedMaxBoundary::kEdge, true);
    CheckSignedMaxWindow<128, 3, 3, 2, 2, 1, 1>(5, SignedMaxBoundary::kEmptyWidth);
    CheckSignedMaxWindow<128, 3, 3, 2, 2, 1, 1>(5, SignedMaxBoundary::kAllNull);
}

TEST(RowTableKernelAbiTest, SignedInt8MaxDoesNotReadOrWritePastTailAllocation) {
    // Exactly one valid column and 31 channels end at a protected page. A
    // full-NB load/store or a right-padding read crosses the allocation bound.
    const long page_size = sysconf(_SC_PAGESIZE);
    ASSERT_GT(page_size, 31);
    const size_t page    = static_cast<size_t>(page_size);
    void *       mapping = mmap(nullptr, 4 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapping, MAP_FAILED);
    ASSERT_EQ(mprotect(static_cast<char *>(mapping) + page, page, PROT_NONE), 0);
    ASSERT_EQ(mprotect(static_cast<char *>(mapping) + 3 * page, page, PROT_NONE), 0);
    auto * input  = reinterpret_cast<int8_t *>(mapping) + page - 31;
    auto * output = reinterpret_cast<int8_t *>(mapping) + 3 * page - 31;
    for (int64_t c = 0; c < 31; ++c) {
        input[c]  = static_cast<int8_t>(-128 + c);
        output[c] = 77;
    }
    output[-1]            = 77;
    const int8_t * rows[] = { nullptr, input, nullptr };
    ForEachBackend([&](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        auto           max_fn = &sk::scalar::spe_pool2d_max_nc<int8_t, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            max_fn = &sk::rvv::spe_pool2d_max_nc<int8_t, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>;
        }
#endif
        for (int64_t c = 0; c < 31; ++c) {
            output[c] = 77;
        }
        output[-1] = 77;
        max_fn(rows, output, 3, 1, 2, 31, 31, 1, 1, 31, 31);
        for (int64_t c = 0; c < 31; ++c) {
            EXPECT_EQ(input[c], -128 + c);
            EXPECT_EQ(output[c], input[c]);
        }
        EXPECT_EQ(output[-1], 77);
    });
    EXPECT_EQ(munmap(mapping, 4 * page), 0);
}

template <typename T, bool UseRvv, size_t NB>
void CheckDwConvCommonCase(int64_t kh,
                           int64_t kw,
                           int64_t sh,
                           int64_t sw,
                           int64_t dh,
                           int64_t dw,
                           int64_t oh,
                           int64_t ow,
                           int64_t pad_t,
                           int64_t pad_l,
                           int64_t cin,
                           bool    with_pad) {
    const int64_t ih            = oh * sh;
    const int64_t iw            = ow * sw;
    const int64_t row_count     = (oh - 1) * sh + (kh - 1) * dh + 1;
    const int64_t iw_stride     = cin + 3;
    const int64_t ow_stride     = cin + 2;
    const int64_t oh_stride     = ow * ow_stride + 5;
    const int64_t valid_w_begin = pad_l;
    const int64_t valid_w_end   = pad_l + iw;

    std::vector<T>         input(static_cast<size_t>(ih * iw * iw_stride + cin));
    std::vector<T>         weights(static_cast<size_t>(kh * kw * NB));
    std::vector<T>         pad_vec(static_cast<size_t>(cin));
    std::vector<float>     bias(static_cast<size_t>(cin));
    std::vector<const T *> rows(static_cast<size_t>(row_count), nullptr);

    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<T>(0.03f * static_cast<float>((static_cast<int>(i) * 17) % 29 - 14));
    }
    for (int64_t r = 0; r < row_count; ++r) {
        const int64_t y = r - pad_t;
        rows[r]         = y >= 0 && y < ih ? input.data() + y * iw * iw_stride : nullptr;
    }
    for (int64_t tap = 0; tap < kh * kw; ++tap) {
        for (int64_t c = 0; c < static_cast<int64_t>(NB); ++c) {
            weights[static_cast<size_t>(tap * static_cast<int64_t>(NB) + c)] =
                c < cin ? static_cast<T>(0.05f * static_cast<float>(((tap * 7 + c * 11) % 19) - 9)) : static_cast<T>(0);
        }
    }
    for (int64_t c = 0; c < cin; ++c) {
        pad_vec[c] = static_cast<T>(0.1f * static_cast<float>((c % 5) - 2));
        bias[c]    = 0.15f * static_cast<float>((c % 7) - 3);
    }

    sk::spe_epilogue_params_t<float> epi{};
    epi.parameters.AddBias.bias           = bias.data();
    epi.parameters.MinMaxClip.f_min_value = -2.5f;
    epi.parameters.MinMaxClip.f_max_value = 2.5f;

    std::vector<T> actual(static_cast<size_t>(oh * oh_stride), static_cast<T>(0));
    std::vector<T> expected(actual.size(), static_cast<T>(0));

    auto kernel = &sk::scalar::spe_conv2d_dw_nc_common<T, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        kernel = &sk::rvv::spe_conv2d_dw_nc_common<T, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
    }
#endif
    sk::scalar::spe_conv2d_dw_nc_common<T, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
        rows.data(), weights.data(), expected.data(), row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow,
        oh_stride, ow_stride, kh, kw, sh, sw, dh, dw, &epi, with_pad ? pad_vec.data() : nullptr);
    kernel(rows.data(), weights.data(), actual.data(), row_count, valid_w_begin, valid_w_end, iw_stride, cin, oh, ow,
           oh_stride, ow_stride, kh, kw, sh, sw, dh, dw, &epi, with_pad ? pad_vec.data() : nullptr);

    const float tol = std::is_same_v<T, float> ? 1e-5f : 2e-3f;
    for (int64_t h = 0; h < oh; ++h) {
        for (int64_t w = 0; w < ow; ++w) {
            for (int64_t c = 0; c < cin; ++c) {
                const size_t idx = static_cast<size_t>(h * oh_stride + w * ow_stride + c);
                EXPECT_NEAR(static_cast<float>(actual[idx]), static_cast<float>(expected[idx]), tol)
                    << "h=" << h << " w=" << w << " c=" << c;
            }
        }
    }
}

TEST(RowTableKernelAbiTest, DwConvCommonArbitraryDilationAndAsymmetricGeometry) {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        RunOnWorker<UseRvv>([]() {
            for (bool with_pad : { false, true }) {
                CheckDwConvCommonCase<float, UseRvv, 16>(5, 5, 1, 1, 2, 2, 4, 15, 4, 4, 13, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(3, 3, 1, 1, 6, 6, 4, 17, 6, 6, 16, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(3, 3, 1, 1, 18, 18, 3, 32, 18, 18, 9, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(3, 5, 2, 1, 2, 3, 3, 11, 2, 6, 16, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(5, 5, 1, 1, 2, 2, 4, 32, 4, 4, 32, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(3, 3, 1, 1, 6, 6, 4, 17, 6, 6, 21, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(3, 3, 1, 1, 18, 18, 3, 32, 18, 18, 32, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(3, 5, 1, 2, 3, 2, 3, 11, 3, 4, 19, with_pad);
            }
            if constexpr (UseRvv) {
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
                if (spert::backend_info(spert::default_backend()).vlen >= 64) {
                    CheckDwConvCommonCase<_spe_fp16_, true, 128>(5, 5, 1, 1, 2, 2, 3, 32, 4, 4, 128, false);
                    CheckDwConvCommonCase<_spe_fp16_, true, 128>(3, 3, 1, 1, 18, 18, 3, 32, 18, 18, 97, true);
                }
#endif
            } else {
                CheckDwConvCommonCase<_spe_fp16_, false, 128>(5, 5, 1, 1, 2, 2, 3, 32, 4, 4, 128, false);
                CheckDwConvCommonCase<_spe_fp16_, false, 128>(3, 3, 1, 1, 18, 18, 3, 32, 18, 18, 97, true);
            }
        });
    });
}

TEST(RowTableKernelAbiTest, DwConvCommonStrip1xKAndKx1Geometries) {
    ForEachBackend([](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        RunOnWorker<UseRvv>([]() {
            for (bool with_pad : { false, true }) {
                // 1xK unit-stride unit-dilation: K=1, 7 (<8 tail), 8 (exact cycle),
                // 11 (1 cycle + tail), 21 (2 cycles + tail), plus narrow ow < kw and null rows.
                CheckDwConvCommonCase<float, UseRvv, 16>(1, 1, 1, 1, 1, 1, 2, 19, 0, 0, 13, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(1, 7, 1, 1, 1, 1, 3, 25, 1, 3, 16, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(1, 8, 1, 1, 1, 1, 2, 23, 0, 4, 15, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(1, 11, 1, 1, 1, 1, 2, 29, 0, 5, 16, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(1, 21, 1, 1, 1, 1, 2, 35, 0, 10, 11, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(1, 21, 1, 1, 1, 1, 2, 9, 0, 10, 16, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(1, 7, 1, 1, 1, 1, 3, 35, 1, 3, 32, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(1, 8, 1, 1, 1, 1, 2, 27, 0, 4, 17, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(1, 11, 1, 1, 1, 1, 2, 33, 0, 5, 32, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(1, 21, 1, 1, 1, 1, 2, 41, 0, 10, 32, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(1, 21, 1, 1, 1, 1, 2, 11, 0, 10, 29, with_pad);

                // Kx1 vertical strip: K=7, 11, 21 with top/bottom null rows, sw=1/2,
                // dh=1/2, horizontal pad_l > 0, all-null row, and kh > 64 fallback.
                CheckDwConvCommonCase<float, UseRvv, 16>(7, 1, 1, 1, 1, 1, 5, 35, 3, 0, 16, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(11, 1, 1, 2, 2, 1, 4, 19, 5, 2, 13, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(21, 1, 1, 1, 1, 1, 4, 35, 10, 0, 15, with_pad);
                CheckDwConvCommonCase<float, UseRvv, 16>(65, 1, 1, 1, 1, 1, 2, 19, 32, 0, 16, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(7, 1, 1, 1, 1, 1, 5, 35, 3, 0, 32, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(11, 1, 1, 1, 1, 1, 5, 37, 5, 1, 19, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(21, 1, 1, 1, 1, 1, 5, 39, 10, 0, 32, with_pad);
                CheckDwConvCommonCase<_spe_fp16_, UseRvv, 32>(7, 1, 1, 1, 1, 1, 1, 19, 20, 0, 24, with_pad);
            }
            if constexpr (UseRvv) {
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
                if (spert::backend_info(spert::default_backend()).vlen >= 64) {
                    for (bool with_pad : { false, true }) {
                        // Exercises F32M2Ops, F16M1M2Ops (cin=48/64), and F16M2M4Ops (cin=97/128).
                        CheckDwConvCommonCase<float, true, 64>(1, 21, 1, 1, 1, 1, 2, 35, 0, 10, 48, with_pad);
                        CheckDwConvCommonCase<float, true, 64>(21, 1, 1, 1, 1, 1, 3, 27, 10, 0, 48, with_pad);
                        CheckDwConvCommonCase<_spe_fp16_, true, 64>(1, 11, 1, 1, 1, 1, 2, 35, 0, 5, 64, with_pad);
                        CheckDwConvCommonCase<_spe_fp16_, true, 64>(1, 21, 1, 1, 1, 1, 2, 41, 0, 10, 48, with_pad);
                        CheckDwConvCommonCase<_spe_fp16_, true, 64>(21, 1, 1, 1, 1, 1, 3, 29, 10, 0, 64, with_pad);
                        CheckDwConvCommonCase<_spe_fp16_, true, 128>(1, 7, 1, 1, 1, 1, 2, 23, 0, 3, 128, with_pad);
                        CheckDwConvCommonCase<_spe_fp16_, true, 128>(1, 21, 1, 1, 1, 1, 2, 24, 0, 10, 97, with_pad);
                        CheckDwConvCommonCase<_spe_fp16_, true, 128>(21, 1, 1, 1, 1, 1, 3, 24, 10, 0, 128, with_pad);
                    }
                }
#endif
            } else {
                CheckDwConvCommonCase<_spe_fp16_, false, 64>(1, 21, 1, 1, 1, 1, 2, 41, 0, 10, 48, false);
                CheckDwConvCommonCase<_spe_fp16_, false, 128>(1, 21, 1, 1, 1, 1, 2, 24, 0, 10, 128, true);
                CheckDwConvCommonCase<_spe_fp16_, false, 128>(21, 1, 1, 1, 1, 1, 3, 24, 10, 0, 128, false);
            }
        });
    });
}

TEST(RowTableKernelAbiTest, DwConvCommonStrip1xKDoesNotReadPastRowAllocation) {
    // Place the last valid column of a 1xK input row flush against a PROT_NONE
    // guard page so any speculative ring-buffer over-read or edge over-read
    // faults immediately.
    const long page_size = sysconf(_SC_PAGESIZE);
    ASSERT_GE(page_size, 4096);
    const size_t page    = static_cast<size_t>(page_size);
    void *       mapping = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapping, MAP_FAILED);
    ASSERT_EQ(mprotect(static_cast<char *>(mapping) + page, page, PROT_NONE), 0);

    ForEachBackend([&](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        RunOnWorker<UseRvv>([&]() {
            constexpr size_t  kNb  = 32;
            constexpr int64_t kCin = 32;
            auto kernel = &sk::scalar::spe_conv2d_dw_nc_common<_spe_fp16_, kNb, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
            if constexpr (UseRvv) {
                kernel = &sk::rvv::spe_conv2d_dw_nc_common<_spe_fp16_, kNb, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
            }
#endif
            for (int64_t kw : { int64_t{ 1 }, int64_t{ 7 }, int64_t{ 8 }, int64_t{ 11 }, int64_t{ 21 } }) {
                for (int64_t pad_l : { int64_t{ 0 }, kw / 2 }) {
                    const int64_t iw = 24;
                    const int64_t ow = pad_l == 0 ? (iw - kw + 1) : iw;
                    auto * input     = reinterpret_cast<_spe_fp16_ *>(static_cast<char *>(mapping) + page) - iw * kCin;
                    for (int64_t i = 0; i < iw * kCin; ++i) {
                        input[i] = static_cast<_spe_fp16_>(0.02f * static_cast<float>((i % 13) - 6));
                    }
                    std::vector<_spe_fp16_> weights(static_cast<size_t>(kw * kNb), static_cast<_spe_fp16_>(0.1f));
                    std::vector<_spe_fp16_> actual(static_cast<size_t>(ow * kCin), static_cast<_spe_fp16_>(0));
                    std::vector<_spe_fp16_> expected(static_cast<size_t>(ow * kCin), static_cast<_spe_fp16_>(0));
                    const _spe_fp16_ *      rows[1] = { input };

                    sk::scalar::spe_conv2d_dw_nc_common<_spe_fp16_, kNb, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                        rows, weights.data(), expected.data(), 1, pad_l, pad_l + iw, kCin, kCin, 1, ow, ow * kCin, kCin,
                        1, kw, 1, 1, 1, 1, nullptr, nullptr);
                    kernel(rows, weights.data(), actual.data(), 1, pad_l, pad_l + iw, kCin, kCin, 1, ow, ow * kCin,
                           kCin, 1, kw, 1, 1, 1, 1, nullptr, nullptr);

                    for (size_t i = 0; i < actual.size(); ++i) {
                        EXPECT_NEAR(static_cast<float>(actual[i]), static_cast<float>(expected[i]), 2e-3f)
                            << "kw=" << kw << " pad_l=" << pad_l << " i=" << i;
                    }
                }
            }
        });
    });
    EXPECT_EQ(munmap(mapping, 2 * page), 0);
}

template <typename T, bool UseRvv, int64_t NB, int KH, int KW, int SH, int SW, int DH, int DW>
void CheckDw7x7PadAndWidthMatrix(const RowTableDtypeParam & p, const std::vector<int64_t> & channel_list) {
    Geometry g;
    g.kh                = KH;
    g.kw                = KW;
    g.sh                = SH;
    g.sw                = SW;
    g.dh                = DH;
    g.dw                = DW;
    const int64_t pad_h = ((KH - 1) * DH) / 2;
    const int64_t pad_w = ((KW - 1) * DW) / 2;

    // 1. Small and medium widths covering edge-only, narrow (hi-lo < kMaxOut),
    //    sliding-window + tail + edge, and top/bottom/left/right borders.
    for (int64_t ow : { int64_t{ 1 }, int64_t{ 2 }, int64_t{ 3 }, int64_t{ 5 }, int64_t{ 7 }, int64_t{ 8 },
                        int64_t{ 16 }, int64_t{ 32 } }) {
        const int64_t                iw   = (ow - 1) * SW + 1;
        const int64_t                oh   = (SH == 1) ? 8 : 4;
        const int64_t                ih   = (oh - 1) * SH + 1;
        const std::vector<int64_t> & cins = (ow == 5 || ow == 8 || ow == 16 || ow == 32) ?
                                                channel_list :
                                                std::vector<int64_t>{ channel_list.front(), channel_list.back() };
        for (int64_t cin : cins) {
            SCOPED_TRACE(::testing::Message()
                         << "K=" << KH << "x" << KW << " S=" << SH << " NB=" << NB << " cin=" << cin << " ow=" << ow);
            WindowCase         c = MakeCase(ih, iw, cin, -pad_h, -pad_w, g, cin);
            std::vector<float> weight(static_cast<size_t>(KH * KW * cin));
            for (size_t i = 0; i < weight.size(); ++i) {
                weight[i] = (static_cast<int>((i * 11) % 13) - 6) * 0.125f;
            }
            std::vector<float> bias(static_cast<size_t>(cin));
            std::vector<float> pad_zero(static_cast<size_t>(cin), 0.0f);
            std::vector<float> pad_nonzero(static_cast<size_t>(cin));
            std::vector<float> pad_last_only(static_cast<size_t>(cin), 0.0f);
            for (int64_t ch = 0; ch < cin; ++ch) {
                bias[static_cast<size_t>(ch)]        = (static_cast<int>(ch % 7) - 3) * 0.25f;
                pad_nonzero[static_cast<size_t>(ch)] = (static_cast<int>(ch % 5) - 2) * 0.5f + 0.25f;
            }
            pad_last_only.back() = -1.25f;

            const float clip[2] = { -4.5f, 4.5f };
            const auto  table   = BuildRows<T>(c, oh, RequiredW(ow, g), RowLayout::kDense);

            const auto exp_null     = NaiveDwConv(c, weight, bias, oh, ow, clip, nullptr);
            const auto exp_nonzero  = NaiveDwConv(c, weight, bias, oh, ow, clip, &pad_nonzero);
            const auto exp_lastonly = NaiveDwConv(c, weight, bias, oh, ow, clip, &pad_last_only);
            const auto exp_nobias   = NaiveDwConv(c, weight, {}, oh, ow, nullptr, &pad_nonzero);

            if (pad_h > 0 || pad_w > 0) {
                ASSERT_NE(exp_null, exp_nonzero);
                ASSERT_NE(exp_null, exp_lastonly);
            }

            RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, oh, ow, exp_null, p.tol,
                                                         nullptr);
            RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, oh, ow, exp_null, p.tol,
                                                         &pad_zero);
            RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, oh, ow, exp_nonzero, p.tol,
                                                         &pad_nonzero);
            RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, oh, ow, exp_lastonly, p.tol,
                                                         &pad_last_only);
            RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, {}, nullptr, oh, ow, exp_nobias, p.tol,
                                                         &pad_nonzero);
        }
    }

    // 2. Degenerate boundary cases
    const int64_t      cin = channel_list.back();
    std::vector<float> weight(static_cast<size_t>(KH * KW * cin));
    for (size_t i = 0; i < weight.size(); ++i) {
        weight[i] = (static_cast<int>((i * 5) % 9) - 4) * 0.25f;
    }
    std::vector<float> bias(static_cast<size_t>(cin), 0.375f);
    std::vector<float> pad_nonzero(static_cast<size_t>(cin));
    for (int64_t ch = 0; ch < cin; ++ch) {
        pad_nonzero[static_cast<size_t>(ch)] = (ch % 2 == 0) ? 0.75f : -0.5f;
    }
    const float clip[2] = { -5.0f, 5.0f };

    {
        WindowCase c        = MakeCase(3, 9, cin, -pad_h, -pad_w, g, cin);
        const auto table    = BuildRows<T>(c, 3, RequiredW(9, g), RowLayout::kWStrided);
        const auto exp_zero = NaiveDwConv(c, weight, bias, 3, 9, clip, nullptr);
        const auto exp_pad  = NaiveDwConv(c, weight, bias, 3, 9, clip, &pad_nonzero);
        RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, 3, 9, exp_zero, p.tol, nullptr);
        RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, 3, 9, exp_pad, p.tol, &pad_nonzero);
    }
    {
        WindowCase c        = MakeCase(4, 8, cin, -KH - 2, -pad_w, g, cin);
        const auto table    = BuildRows<T>(c, 2, RequiredW(8, g), RowLayout::kDense);
        const auto exp_zero = NaiveDwConv(c, weight, bias, 2, 8, clip, nullptr);
        const auto exp_pad  = NaiveDwConv(c, weight, bias, 2, 8, clip, &pad_nonzero);
        RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, 2, 8, exp_zero, p.tol, nullptr);
        RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, 2, 8, exp_pad, p.tol, &pad_nonzero);
    }
    {
        const int64_t req_w = RequiredW(5, g);
        for (int64_t w0 : { -req_w - 2, int64_t{ 6 } }) {
            WindowCase c     = MakeCase(8, 4, cin, 0, w0, g, cin);
            const auto table = BuildRows<T>(c, 2, req_w, RowLayout::kDense);
            ASSERT_EQ(table.valid_w_begin, table.valid_w_end);
            const auto exp_zero = NaiveDwConv(c, weight, bias, 2, 5, clip, nullptr);
            const auto exp_pad  = NaiveDwConv(c, weight, bias, 2, 5, clip, &pad_nonzero);
            RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, 2, 5, exp_zero, p.tol, nullptr);
            RunDw<T, UseRvv, NB, KH, KW, SH, SW, DH, DW>(table, c, weight, bias, clip, 2, 5, exp_pad, p.tol,
                                                         &pad_nonzero);
        }
    }
    {
        const int64_t oh_s      = (SH == 1) ? 8 : 4;
        const int64_t ih_s      = (oh_s - 1) * SH + 1;
        const int64_t ow_s      = 19;
        const int64_t iw_s      = (ow_s - 1) * SW + 1;
        const int64_t ow_stride = cin + 5;
        const int64_t oh_stride = ow_s * ow_stride + 7;
        WindowCase    c         = MakeCase(ih_s, iw_s, cin, -pad_h, -pad_w, g, cin);
        const auto    table     = BuildRows<T>(c, oh_s, RequiredW(ow_s, g), RowLayout::kWStrided);
        const auto    expected  = NaiveDwConv(c, weight, bias, oh_s, ow_s, clip, nullptr);

        std::vector<T> w_packed(static_cast<size_t>(KH * KW * NB), static_cast<T>(0));
        for (int64_t tap = 0; tap < KH * KW; ++tap) {
            for (int64_t ch = 0; ch < cin; ++ch) {
                w_packed[static_cast<size_t>(tap * NB + ch)] =
                    static_cast<T>(weight[static_cast<size_t>(tap * cin + ch)]);
            }
        }
        std::vector<float>           mutable_bias = bias;
        spe_epilogue_params_t<float> epi{};
        epi.parameters.AddBias.bias           = mutable_bias.data();
        epi.parameters.MinMaxClip.f_min_value = clip[0];
        epi.parameters.MinMaxClip.f_max_value = clip[1];

        const T        sentinel = ToT<T>(-77.5f);
        std::vector<T> actual(static_cast<size_t>(oh_s * oh_stride + 2), sentinel);
        auto kernel = &sk::scalar::spe_conv2d_dw_nc<T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (UseRvv) {
            kernel = &sk::rvv::spe_conv2d_dw_nc<T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
        }
#endif
        RunOnWorker<UseRvv>([&] {
            kernel(table.rows.data(), w_packed.data(), actual.data() + 1, table.row_count, table.valid_w_begin,
                   table.valid_w_end, table.iw_stride, cin, oh_s, ow_s, oh_stride, ow_stride, &epi, nullptr);
        });
        EXPECT_EQ(static_cast<float>(actual.front()), static_cast<float>(sentinel));
        EXPECT_EQ(static_cast<float>(actual.back()), static_cast<float>(sentinel));
        for (int64_t h = 0; h < oh_s; ++h) {
            for (int64_t w = 0; w < ow_s; ++w) {
                for (int64_t ch = 0; ch < ow_stride; ++ch) {
                    const size_t idx = static_cast<size_t>(1 + h * oh_stride + w * ow_stride + ch);
                    if (ch < cin) {
                        ASSERT_NEAR(static_cast<float>(actual[idx]),
                                    expected[static_cast<size_t>((h * ow_s + w) * cin + ch)], p.tol)
                            << "h=" << h << " w=" << w << " ch=" << ch;
                    } else {
                        ASSERT_EQ(static_cast<float>(actual[idx]), static_cast<float>(sentinel))
                            << "clobbered gap h=" << h << " w=" << w << " ch=" << ch;
                    }
                }
            }
            for (int64_t extra = ow_s * ow_stride; extra < oh_stride; ++extra) {
                const size_t idx = static_cast<size_t>(1 + h * oh_stride + extra);
                ASSERT_EQ(static_cast<float>(actual[idx]), static_cast<float>(sentinel))
                    << "clobbered row pad h=" << h << " extra=" << extra;
            }
        }
    }
}

template <typename T, bool UseRvv> void Dw7x7S1P3ZeroVsNonZeroPadAndSmallWidthsFor(const RowTableDtypeParam & p) {
    if constexpr (UseRvv) {
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        const auto vlen = spert::backend_info(spert::default_backend()).vlen;
        if (vlen == 32) {
            if constexpr (std::is_same_v<T, float>) {
                const std::vector<int64_t> cins = { 1, 7, 8, 9, 15, 16 };
                CheckDw7x7PadAndWidthMatrix<T, true, 16, 7, 7, 1, 1, 1, 1>(p, cins);
                CheckDw7x7PadAndWidthMatrix<T, true, 16, 3, 3, 1, 1, 1, 1>(p, { 1, 8, 16 });
                CheckDw7x7PadAndWidthMatrix<T, true, 16, 5, 5, 1, 1, 1, 1>(p, { 1, 8, 16 });
                CheckDw7x7PadAndWidthMatrix<T, true, 16, 3, 3, 2, 2, 1, 1>(p, { 1, 8, 16 });
            } else {
                const std::vector<int64_t> cins = { 1, 7, 8, 9, 16, 17, 31, 32 };
                CheckDw7x7PadAndWidthMatrix<T, true, 32, 7, 7, 1, 1, 1, 1>(p, cins);
                CheckDw7x7PadAndWidthMatrix<T, true, 32, 3, 3, 1, 1, 1, 1>(p, { 1, 16, 32 });
                CheckDw7x7PadAndWidthMatrix<T, true, 32, 5, 5, 1, 1, 1, 1>(p, { 1, 16, 32 });
                CheckDw7x7PadAndWidthMatrix<T, true, 32, 3, 3, 2, 2, 1, 1>(p, { 1, 16, 32 });
            }
        } else {
            if constexpr (std::is_same_v<T, float>) {
                const std::vector<int64_t> cins = { 1, 31, 32, 33, 64 };
                CheckDw7x7PadAndWidthMatrix<T, true, 64, 7, 7, 1, 1, 1, 1>(p, cins);
                CheckDw7x7PadAndWidthMatrix<T, true, 64, 3, 3, 1, 1, 1, 1>(p, { 1, 32, 64 });
                CheckDw7x7PadAndWidthMatrix<T, true, 64, 5, 5, 1, 1, 1, 1>(p, { 1, 32, 64 });
                CheckDw7x7PadAndWidthMatrix<T, true, 64, 3, 3, 2, 2, 1, 1>(p, { 1, 32, 64 });
            } else {
                const std::vector<int64_t> cins = { 1, 31, 32, 33, 64, 65, 96, 128 };
                CheckDw7x7PadAndWidthMatrix<T, true, 128, 7, 7, 1, 1, 1, 1>(p, cins);
                CheckDw7x7PadAndWidthMatrix<T, true, 128, 3, 3, 1, 1, 1, 1>(p, { 1, 32, 64, 96, 128 });
                CheckDw7x7PadAndWidthMatrix<T, true, 128, 5, 5, 1, 1, 1, 1>(p, { 1, 32, 64, 96, 128 });
                CheckDw7x7PadAndWidthMatrix<T, true, 128, 3, 3, 2, 2, 1, 1>(p, { 1, 32, 64, 96, 128 });
            }
        }
#endif
    } else {
        if constexpr (std::is_same_v<T, float>) {
            const std::vector<int64_t> cins = { 1, 31, 32, 33, 64 };
            CheckDw7x7PadAndWidthMatrix<T, false, 64, 7, 7, 1, 1, 1, 1>(p, cins);
            CheckDw7x7PadAndWidthMatrix<T, false, 64, 3, 3, 1, 1, 1, 1>(p, { 1, 32, 64 });
            CheckDw7x7PadAndWidthMatrix<T, false, 64, 5, 5, 1, 1, 1, 1>(p, { 1, 32, 64 });
            CheckDw7x7PadAndWidthMatrix<T, false, 64, 3, 3, 2, 2, 1, 1>(p, { 1, 32, 64 });
        } else {
            const std::vector<int64_t> cins = { 1, 31, 32, 33, 64, 65, 96, 128 };
            CheckDw7x7PadAndWidthMatrix<T, false, 128, 7, 7, 1, 1, 1, 1>(p, cins);
            CheckDw7x7PadAndWidthMatrix<T, false, 128, 3, 3, 1, 1, 1, 1>(p, { 1, 32, 64, 96, 128 });
            CheckDw7x7PadAndWidthMatrix<T, false, 128, 5, 5, 1, 1, 1, 1>(p, { 1, 32, 64, 96, 128 });
            CheckDw7x7PadAndWidthMatrix<T, false, 128, 3, 3, 2, 2, 1, 1>(p, { 1, 32, 64, 96, 128 });
        }
    }
}

TEST_P(RowTableKernelFullTest, Dw7x7S1P3ZeroVsNonZeroPadAndSmallWidths) {
    ROW_TABLE_TYPED_BODY(Dw7x7S1P3ZeroVsNonZeroPadAndSmallWidthsFor);
}

#undef ROW_TABLE_TYPED_BODY

template <typename T, bool UseRvv, size_t NB, size_t K>
void RunDwGuardPageCheck(char * page_end, int64_t cin, int64_t ow, int64_t pad_w, bool has_null_row) {
    const int64_t iw    = pad_w == 0 ? (ow + static_cast<int64_t>(K) - 1) : ow;
    auto *        input = reinterpret_cast<T *>(page_end) - iw * cin;
    for (int64_t i = 0; i < iw * cin; ++i) {
        input[i] = static_cast<T>(0.02f * static_cast<float>((i % 13) - 6));
    }
    const T * rows[K];
    for (size_t r = 0; r < K; ++r) {
        rows[r] = (has_null_row && (r == 0 || r == K - 1)) ? nullptr : input;
    }
    std::vector<T> weights(K * K * NB, static_cast<T>(0.05f));
    std::vector<T> actual(static_cast<size_t>(ow * cin), static_cast<T>(0));
    std::vector<T> expected(static_cast<size_t>(ow * cin), static_cast<T>(0));

    auto kernel = &sk::scalar::spe_conv2d_dw_nc<T, NB, K, K, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (UseRvv) {
        kernel = &sk::rvv::spe_conv2d_dw_nc<T, NB, K, K, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>;
    }
#endif
    sk::scalar::spe_conv2d_dw_nc<T, NB, K, K, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
        rows, weights.data(), expected.data(), static_cast<int64_t>(K), pad_w, pad_w + iw, cin, cin, 1, ow, ow * cin,
        cin, nullptr, nullptr);
    kernel(rows, weights.data(), actual.data(), static_cast<int64_t>(K), pad_w, pad_w + iw, cin, cin, 1, ow, ow * cin,
           cin, nullptr, nullptr);

    const float tol = std::is_same_v<T, float> ? 1e-5f : 5e-3f;
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(static_cast<float>(actual[i]), static_cast<float>(expected[i]), tol)
            << "K=" << K << " cin=" << cin << " ow=" << ow << " pad_w=" << pad_w << " i=" << i;
    }
}

TEST(RowTableKernelAbiTest, Dw7x7S1SlidingWindowDoesNotReadPastRowAllocation) {
    // Place the last valid column of the input row flush against a PROT_NONE
    // guard page so any speculative over-read in the sliding-window asm, dense
    // tail, or multi-output edge block faults immediately.
    const long page_size = sysconf(_SC_PAGESIZE);
    ASSERT_GE(page_size, 4096);
    const size_t page    = static_cast<size_t>(page_size);
    // Use 4 readable pages so iw=32 * cin=128 * 2 bytes (8 KiB) fits cleanly.
    const size_t rw_size = 4 * page;
    void *       mapping = mmap(nullptr, rw_size + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapping, MAP_FAILED);
    ASSERT_EQ(mprotect(static_cast<char *>(mapping) + rw_size, page, PROT_NONE), 0);
    char * page_end = static_cast<char *>(mapping) + rw_size;

    ForEachBackend([&](auto rvv_tag) {
        constexpr bool UseRvv = decltype(rvv_tag)::value;
        RunOnWorker<UseRvv>([&]() {
            for (int64_t ow : { int64_t{ 1 }, int64_t{ 2 }, int64_t{ 3 }, int64_t{ 5 }, int64_t{ 7 }, int64_t{ 8 },
                                int64_t{ 16 }, int64_t{ 32 } }) {
                for (bool has_null_row : { false, true }) {
                    RunDwGuardPageCheck<float, UseRvv, 16, 7>(page_end, 13, ow, 3, has_null_row);
                    RunDwGuardPageCheck<float, UseRvv, 16, 7>(page_end, 16, ow, 0, has_null_row);
                    RunDwGuardPageCheck<_spe_fp16_, UseRvv, 32, 7>(page_end, 31, ow, 3, has_null_row);
                    RunDwGuardPageCheck<_spe_fp16_, UseRvv, 32, 5>(page_end, 32, ow, 2, has_null_row);
                    RunDwGuardPageCheck<_spe_fp16_, UseRvv, 32, 3>(page_end, 32, ow, 1, has_null_row);
                    if constexpr (UseRvv) {
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
                        if (spert::backend_info(spert::default_backend()).vlen >= 64) {
                            RunDwGuardPageCheck<float, true, 64, 7>(page_end, 33, ow, 3, has_null_row);
                            RunDwGuardPageCheck<float, true, 64, 7>(page_end, 64, ow, 0, has_null_row);
                            RunDwGuardPageCheck<_spe_fp16_, true, 128, 7>(page_end, 64, ow, 3, has_null_row);
                            RunDwGuardPageCheck<_spe_fp16_, true, 128, 7>(page_end, 97, ow, 3, has_null_row);
                            RunDwGuardPageCheck<_spe_fp16_, true, 128, 7>(page_end, 128, ow, 3, has_null_row);
                            RunDwGuardPageCheck<_spe_fp16_, true, 128, 7>(page_end, 128, ow, 0, has_null_row);
                            RunDwGuardPageCheck<_spe_fp16_, true, 128, 5>(page_end, 128, ow, 2, has_null_row);
                            RunDwGuardPageCheck<_spe_fp16_, true, 128, 3>(page_end, 128, ow, 1, has_null_row);
                        }
#endif
                    } else {
                        RunDwGuardPageCheck<float, false, 64, 7>(page_end, 64, ow, 3, has_null_row);
                        RunDwGuardPageCheck<_spe_fp16_, false, 128, 7>(page_end, 97, ow, 3, has_null_row);
                        RunDwGuardPageCheck<_spe_fp16_, false, 128, 7>(page_end, 128, ow, 3, has_null_row);
                    }
                }
            }
        });
    });
    EXPECT_EQ(munmap(mapping, rw_size + page), 0);
}

INSTANTIATE_TEST_SUITE_P(ScalarF32, RowTableKernelTest, ::testing::Values(kScalarF32));
INSTANTIATE_TEST_SUITE_P(ScalarF16, RowTableKernelTest, ::testing::Values(kScalarF16));
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
INSTANTIATE_TEST_SUITE_P(RvvF32, RowTableKernelTest, ::testing::Values(kRvvF32));
INSTANTIATE_TEST_SUITE_P(RvvF16, RowTableKernelTest, ::testing::Values(kRvvF16));
#endif

const RowTableDtypeParam kFullRowTableCases[] = {
    kScalarF32,
    kScalarF16,
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    kRvvF32,
    kRvvF16,
#endif
};

INSTANTIATE_TEST_SUITE_P(Full,
                         RowTableKernelFullTest,
                         ::testing::ValuesIn(kFullRowTableCases),
                         [](const ::testing::TestParamInfo<RowTableDtypeParam> & info) {
                             return std::string(info.param.rvv ? "Rvv_" : "Scalar_") + info.param.name;
                         });

}  // namespace
