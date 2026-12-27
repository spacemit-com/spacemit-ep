// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"
#include "spe_kernel_func_types_v2.h"

namespace mlir::speir::spekernel_ext::pointwise_detail {

// Pointwise view geometry.
inline bool Empty(int64_t rows, int64_t cols) {
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("negative pointwise extent");
    }
    return rows == 0 || cols == 0;
}

inline int64_t BroadcastExtent(int64_t a, int64_t b) {
    if (a < 0 || b < 0) {
        throw std::invalid_argument("negative pointwise extent");
    }
    if (a == b) {
        return a;
    }
    if (a == 1) {
        return b;
    }
    if (b == 1) {
        return a;
    }
    throw std::invalid_argument("incompatible pointwise broadcast");
}

template <typename T> T * Row(void * base, int64_t offset, int64_t stride, int64_t row) {
    return reinterpret_cast<T *>(static_cast<uint8_t *>(base) + offset + row * stride);
}

template <typename T> const T * ConstRow(const void * base, int64_t offset, int64_t stride, int64_t row) {
    return reinterpret_cast<const T *>(static_cast<const uint8_t *>(base) + offset + row * stride);
}

inline bool ValidateNaryGeometry(const void * const * inputs,
                                 const int64_t *      in_offsets,
                                 const int64_t *      in_strides,
                                 const int64_t *      in_rows,
                                 const int64_t *      in_cols,
                                 int64_t              num_inputs,
                                 void *               out,
                                 int64_t              out_rows,
                                 int64_t              out_cols) {
    if (num_inputs <= 0 || !inputs || !in_offsets || !in_strides || !in_rows || !in_cols) {
        throw std::invalid_argument("invalid n-ary pointwise arguments");
    }
    if (out_rows < 0 || out_cols < 0) {
        throw std::invalid_argument("negative pointwise extent");
    }
    for (int64_t k = 0; k < num_inputs; ++k) {
        if (in_rows[k] < 0 || in_cols[k] < 0) {
            throw std::invalid_argument("negative pointwise extent");
        }
        if ((in_rows[k] != out_rows && in_rows[k] != 1) || (in_cols[k] != out_cols && in_cols[k] != 1)) {
            throw std::invalid_argument("incompatible pointwise broadcast");
        }
    }
    if (out_rows == 0 || out_cols == 0) {
        return false;
    }
    if (!out) {
        throw std::invalid_argument("null n-ary pointwise output buffer");
    }
    for (int64_t k = 0; k < num_inputs; ++k) {
        if (!inputs[k]) {
            throw std::invalid_argument("null n-ary pointwise input buffer");
        }
    }
    return true;
}

}  // namespace mlir::speir::spekernel_ext::pointwise_detail

namespace mlir::speir::spekernel_ext {

// Window offsets and resize coordinates.
// Row offset (in elements) of window row `khi` within a staged receptive
// field: linear (`khi * ih_stride`) for a dense frame, or taken from the
// caller's per-row offset table when the field is a CIRCULAR line buffer
// (`row_offsets != nullptr`). The line-buffer mode computes one output row per
// call (`oh == 1`): the H loop lives in the generated code, which folds the
// rotation `((h*sh - pad + khi) mod kh) * row_stride` into the offsets.
inline int64_t WindowRowOffset(int64_t khi, int64_t ih_stride, const int64_t * row_offsets) {
    return row_offsets != nullptr ? row_offsets[khi] : khi * ih_stride;
}

// Floor division rounded toward negative infinity (den > 0). The resize
// coordinate math is exact int64 rational arithmetic; half_pixel produces
// negative numerators at the low edge, where truncation would round up.
inline int64_t ResizeFloorDiv(int64_t num, int64_t den) {
    return num >= 0 ? num / den : -((-num + den - 1) / den);
}

// Exact rational source coordinate of GLOBAL output index `dst` along one
// axis, in the full-image frame: num/den == src.
//   asymmetric : src = dst * i_full / o_full
//   half_pixel : src = ((2*dst + 1) * i_full - o_full) / (2 * o_full)
template <mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
inline void ResizeSrcCoord(int64_t dst, int64_t i_full, int64_t o_full, int64_t * num, int64_t * den) {
    if constexpr (coordinate_mode ==
                  mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
        *num = dst * i_full;
        *den = o_full;
    } else {
        *num = (2 * dst + 1) * i_full - o_full;
        *den = 2 * o_full;
    }
}

// Nearest source index (global frame) under the rounding mode.
// round_prefer_floor == round half down: floor((2*num + den - 1) / (2*den)) —
// ties (frac == 0.5) round to floor, frac > 0.5 rounds up. Correct for
// negative coordinates too (dst=0 half_pixel upsample gives src < 0).
template <spe_resize2d_nearest_mode nearest_mode> inline int64_t ResizeNearestIndex(int64_t num, int64_t den) {
    if constexpr (nearest_mode == spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR) {
        return ResizeFloorDiv(num, den);
    } else {
        return ResizeFloorDiv(2 * num + den - 1, 2 * den);
    }
}

// Incremental exact-rational coordinate walker for the vectorized bodies.
// Walking consecutive output indices advances the source coordinate by an
// exact rational step (i_full per index, 2*i_full for half_pixel), so the
// per-pixel hardware division of ResizeFloorDiv becomes an add + carry —
// on the A100 the division dominates the resize loop (~30 cycles each).
// The scalar reference bodies intentionally keep the division form: they
// are the correctness oracle and stay obviously-matching to the formulas.
struct ResizeCoordStepper {
    int64_t quot;  // floor(num / den)
    int64_t rem;   // num - quot*den, always in [0, den)
    int64_t den;
    int64_t step;  // numerator increment per output index

    static ResizeCoordStepper Init(int64_t num, int64_t den, int64_t step) {
        const int64_t quot = ResizeFloorDiv(num, den);
        return { quot, num - quot * den, den, step };
    }

    void Step() {
        rem += step;
        while (rem >= den) {
            rem -= den;
            ++quot;
        }
    }
};

// Numerator increment per output index for a coordinate mode.
template <mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
constexpr int64_t ResizeCoordStep(int64_t i_full) {
    if constexpr (coordinate_mode ==
                  mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC) {
        return i_full;
    } else {
        return 2 * i_full;
    }
}

// Nearest index from a stepper's (quot, rem, den) decomposition — the
// round_prefer_floor form is floor + (frac > 0.5), ties stay on floor.
template <spe_resize2d_nearest_mode nearest_mode>
inline int64_t ResizeNearestIndexFromQuot(int64_t quot, int64_t rem, int64_t den) {
    if constexpr (nearest_mode == spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR) {
        return quot;
    } else {
        return quot + (2 * rem > den ? 1 : 0);
    }
}

// Clamp a GLOBAL source index into the input view
// [i_origin, i_origin + i_view). Caller contract: the view must cover this
// output block's gather range (linear includes the floor+1 tap); edge blocks
// clip the view origin at the image boundary so local clamp == global clamp.
inline int64_t ResizeClampView(int64_t global_src, int64_t i_origin, int64_t i_view) {
    int64_t local = global_src - i_origin;
    if (local < 0) {
        local = 0;
    }
    if (local >= i_view) {
        local = i_view - 1;
    }
    return local;
}

// 3D resize taps.
struct Resize3dTaps {
    std::array<int64_t, 8> offsets;
    std::array<float, 8>   weights;
};

template <mlir::speir::spekernel::spe_resize_op_coordinate_mode mode>
Resize3dTaps Resize3dLinearTaps(const std::array<int64_t, 3> & at,
                                const std::array<int64_t, 3> & i_full,
                                const std::array<int64_t, 3> & o_full,
                                const std::array<int64_t, 3> & i_view,
                                const std::array<int64_t, 3> & i_origin,
                                const std::array<int64_t, 3> & strides) {
    std::array<std::array<int64_t, 2>, 3> indices;
    std::array<float, 3>                  fraction;
    for (size_t axis = 0; axis < 3; ++axis) {
        int64_t num, den;
        ResizeSrcCoord<mode>(at[axis], i_full[axis], o_full[axis], &num, &den);
        const auto lo  = ResizeFloorDiv(num, den);
        indices[axis]  = { ResizeClampView(lo, i_origin[axis], i_view[axis]),
                           ResizeClampView(lo + 1, i_origin[axis], i_view[axis]) };
        fraction[axis] = float(num - lo * den) / float(den);
    }
    Resize3dTaps result{};
    for (size_t tap = 0; tap < 8; ++tap) {
        float weight = 1;
        for (size_t axis = 0; axis < 3; ++axis) {
            const size_t high = (tap >> (2 - axis)) & 1;
            result.offsets[tap] += indices[axis][high] * strides[axis];
            weight *= high ? fraction[axis] : 1 - fraction[axis];
        }
        result.weights[tap] = weight;
    }
    return result;
}

template <mlir::speir::spekernel::spe_resize_op_coordinate_mode mode, spe_resize2d_nearest_mode nearest>
int64_t Resize3dNearestOffset(const std::array<int64_t, 3> & at,
                              const std::array<int64_t, 3> & i_full,
                              const std::array<int64_t, 3> & o_full,
                              const std::array<int64_t, 3> & i_view,
                              const std::array<int64_t, 3> & i_origin,
                              const std::array<int64_t, 3> & strides) {
    int64_t offset = 0;
    for (size_t axis = 0; axis < 3; ++axis) {
        int64_t num, den;
        ResizeSrcCoord<mode>(at[axis], i_full[axis], o_full[axis], &num, &den);
        offset += ResizeClampView(ResizeNearestIndex<nearest>(num, den), i_origin[axis], i_view[axis]) * strides[axis];
    }
    return offset;
}

// PoolND and reduction final conversion.
// Only the final integer rounding is mode independent. Normalization retains
// the caller's floating environment, as in existing SPE average kernels.
inline int8_t QuantizeInt8Rne(float normalized, int32_t zero_point) {
    if (std::isnan(normalized)) {
        normalized = 0;
    }
    const double value    = std::clamp(static_cast<double>(normalized), -128.0 - zero_point, 127.0 - zero_point);
    const double lower    = std::floor(value);
    const double fraction = value - lower;
    const auto   integer  = static_cast<int32_t>(lower);
    const auto   rounded  = integer + (fraction > .5 || (fraction == .5 && integer % 2 != 0));
    return static_cast<int8_t>(rounded + zero_point);
}

}  // namespace mlir::speir::spekernel_ext

namespace mlir::speir::spekernel_ext::detail {

// Direct convolution packing.
// Each input [width, channel] slice produces one dense [mc, kc, mb, kb] row.
// The extension's H/W pitches count elements; the typed SPE views use byte pitches.
template <typename Src,
          typename Dst,
          spekernel::spe_pack_v2_function_def<Src, Dst> *       pack,
          spekernel::spe_pack_slide_v2_function_def<Src, Dst> * pack_slide,
          auto                                                  fill>
void PackDirectConvRows(const void *                     data_im,
                        void *                           data_col,
                        std::array<int64_t, 2>           i_size,
                        std::array<int64_t, 2>           i_stride,
                        std::array<int64_t, 2>           o_start,
                        std::array<int64_t, 3>           o_size,
                        int64_t                          pad_t,
                        int64_t                          pad_l,
                        int64_t                          input_channels,
                        const typename Dst::raw_elem_t * pad_value) {
    using T                 = typename Dst::raw_elem_t;
    const auto [kh, mc, kc] = o_size;
    if (kh <= 0 || mc <= 0 || kc <= 0) {
        return;
    }

    T                 fill_value = pad_value ? *pad_value : T{};
    T *               pad        = &fill_value;
    constexpr int64_t bytes = sizeof(T), mb = Dst::tile_r, tile_elems = Dst::tile_elems;
    const int64_t     row_elems = mc * kc * tile_elems;
    const int64_t     width     = mc * mb;
    const int64_t     start_w   = o_start[1] - pad_l;
    if (i_size[0] <= 0 || i_size[1] <= 0 || input_channels <= 0 || start_w >= i_size[1] || start_w <= -width) {
        fill(data_col, kh * row_elems, pad);
        return;
    }
    const int64_t                src_w          = std::max<int64_t>(start_w, 0);
    const int64_t                left           = src_w - start_w;
    // Native slide handles a partial tile. Fill any whole leading M blocks separately.
    const int64_t                leading_blocks = left / mb;
    const int64_t                leading_elems  = leading_blocks * kc * tile_elems;
    const int64_t                slide          = left % mb;
    const std::array<int64_t, 2> in_size{ std::min(i_size[1] - src_w, width - left), input_channels };
    const std::array<int64_t, 2> in_stride{ i_stride[1] * bytes, bytes };
    const std::array<int64_t, 2> out_size{ mc - leading_blocks, kc };
    const std::array<int64_t, 2> out_stride{ kc * tile_elems * bytes, tile_elems * bytes };

    for (int64_t y = 0; y < kh; ++y) {
        const int64_t src_h = o_start[0] - pad_t + y;
        auto *        row   = static_cast<T *>(data_col) + y * row_elems;
        if (src_h < 0 || src_h >= i_size[0]) {
            fill(row, row_elems, pad);
            continue;
        }
        if (leading_blocks > 0) {
            fill(row, leading_elems, pad);
        }
        Src src{ static_cast<const T *>(data_im) + src_h * i_stride[0] + src_w * i_stride[1] };
        Dst dst{ row + leading_elems };
        if (slide > 0) {
            pack_slide(src, in_stride, dst, out_stride, in_size, out_size, { slide, 0 }, pad);
        } else {
            pack(src, in_stride, dst, out_stride, in_size, out_size, pad);
        }
    }
}

// Col2im contribution traversal.
// Mathematical ceil division for a positive denominator, including cropped
// windows whose inverse output coordinate is negative.
inline int64_t Col2imCeilDiv(int64_t a, int64_t b) {
    return a / b + (a % b > 0);
}

// Visit only materialized input points whose scatter target belongs to this
// output owner. Taps are visited in increasing order, preserving the FP32
// addition order of the output-gather contract. For K=S the source intervals
// directly enumerate disjoint placements; single-tap calls never scan holes.
template <typename Add>
void Col2imContributions(std::array<int64_t, 2> input_size,
                         std::array<int64_t, 2> col_start,
                         std::array<int64_t, 2> col_size,
                         std::array<int64_t, 3> col_stride,
                         int64_t                tap_start,
                         int64_t                tap_count,
                         std::array<int64_t, 2> output_start,
                         std::array<int64_t, 2> output_size,
                         std::array<int64_t, 2> acc_stride,
                         int64_t                channels,
                         int64_t                kh,
                         int64_t                kw,
                         int64_t                sh,
                         int64_t                sw,
                         int64_t                dh,
                         int64_t                dw,
                         int64_t                pad_t,
                         int64_t                pad_l,
                         Add &&                 add) {
    if (channels <= 0 || tap_count <= 0 || input_size[0] <= 0 || input_size[1] <= 0 || col_size[0] <= 0 ||
        col_size[1] <= 0 || output_size[0] <= 0 || output_size[1] <= 0) {
        return;
    }
    assert(kh > 0 && kw > 0 && sh > 0 && sw > 0 && dh > 0 && dw > 0);
    assert(tap_start >= 0 && tap_start + tap_count <= kh * kw);
    for (int64_t tap = tap_start; tap < tap_start + tap_count; ++tap) {
        const int64_t th = (tap / kw) * dh - pad_t;
        const int64_t tw = (tap % kw) * dw - pad_l;
        const int64_t hb = std::max({ int64_t{ 0 }, col_start[0], Col2imCeilDiv(output_start[0] - th, sh) });
        const int64_t he = std::min(
            { input_size[0], col_start[0] + col_size[0], Col2imCeilDiv(output_start[0] + output_size[0] - th, sh) });
        const int64_t wb = std::max({ int64_t{ 0 }, col_start[1], Col2imCeilDiv(output_start[1] - tw, sw) });
        const int64_t we = std::min(
            { input_size[1], col_start[1] + col_size[1], Col2imCeilDiv(output_start[1] + output_size[1] - tw, sw) });
        for (int64_t h = hb; h < he; ++h) {
            const int64_t oh = h * sh + th - output_start[0];
            for (int64_t w = wb; w < we; ++w) {
                const int64_t ow  = w * sw + tw - output_start[1];
                const int64_t src = (h - col_start[0]) * col_stride[0] + (w - col_start[1]) * col_stride[1] +
                                    (tap - tap_start) * col_stride[2];
                add(src, oh * acc_stride[0] + ow * acc_stride[1]);
            }
        }
    }
}

// Packed weight column preparation.
struct ColsumColscaleHpGeometry {
    int64_t channels;
    int64_t nc_per_group;
    int64_t reduction;
};

inline ColsumColscaleHpGeometry ValidateColsumColscaleHp(const std::array<int64_t, 5> &      shape,
                                                         int64_t                             in_nc_stride,
                                                         int64_t                             groups,
                                                         int64_t                             channels_per_group,
                                                         int64_t                             weight_scale_count,
                                                         const std::array<const void *, 6> & required_buffers) {
    if (groups <= 0 || channels_per_group <= 0 ||
        std::find(required_buffers.begin(), required_buffers.end(), nullptr) != required_buffers.end()) {
        throw std::invalid_argument("colsum_colscale_hp requires nonempty groups and parameter buffers");
    }
    for (const auto extent : shape) {
        if (extent <= 0) {
            throw std::invalid_argument("colsum_colscale_hp requires positive packed extents");
        }
    }
    const auto product = [](int64_t a, int64_t b) {
        if (a > std::numeric_limits<int64_t>::max() / b) {
            throw std::overflow_error("colsum_colscale_hp geometry exceeds int64");
        }
        return a * b;
    };
    const int64_t channels       = product(groups, channels_per_group);
    const int64_t nc_per_group   = 1 + (channels_per_group - 1) / shape[3];
    const int64_t reduction      = product(product(shape[1], shape[2]), shape[4]);
    const int64_t block_elements = product(reduction, shape[3]);
    if (shape[0] != product(groups, nc_per_group) || in_nc_stride < block_elements ||
        (weight_scale_count != 1 && weight_scale_count != channels)) {
        throw std::invalid_argument("colsum_colscale_hp packed groups, stride or scale count mismatch");
    }
    // Bound both positioned block offsets and the signed i64 reduction.
    (void) product(shape[0], in_nc_stride);
    if (reduction > std::numeric_limits<int64_t>::max() / 128) {
        throw std::overflow_error("colsum_colscale_hp reduction exceeds int64");
    }
    return { channels, nc_per_group, reduction };
}

inline const auto & MvQuantParams(const void * epilogue) {
    const auto * ep = static_cast<const spekernel::spe_epilogue_params_t<float> *>(epilogue);
    assert(ep && ep->parameters.ReQuantAndDeQuant.scale);
    return *ep;
}

// Bound a signed-byte dot chunk by 65536 * 128 * 128, then widen
// before accumulating further chunks or applying zero-point corrections.
inline constexpr int64_t kMvDotChunk = 65536;

template <typename Out, size_t Epilogue>
inline Out FinishMv(int64_t                                         dot,
                    int64_t                                         channel,
                    const spekernel::spe_epilogue_params_t<float> & ep,
                    const float *                                   bias) {
    const auto & p   = ep.parameters;
    const auto   acc = dot + (p.MMT4D.rows_sum ? p.MMT4D.rows_sum[0] : 0);
    if constexpr (Epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) {
        static_assert(std::is_same_v<Out, int8_t>);
        return RequantizeAccumulator(acc, channel, ep, bias);
    } else {
        static_assert(Epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT &&
                      (std::is_same_v<Out, float> || std::is_same_v<Out, _spe_fp16_>) );
        const auto  corrected = acc + (p.MMT4D.cols_sum ? p.MMT4D.cols_sum[channel] : 0);
        const float value =
            static_cast<float>(corrected) * p.ReQuantAndDeQuant.scale[channel] + (bias ? bias[channel] : 0.f);
        return static_cast<Out>(std::clamp(value, p.MinMaxClip.f_min_value, p.MinMaxClip.f_max_value));
    }
}

}  // namespace mlir::speir::spekernel_ext::detail

namespace mlir::speir::spekernel_ext::norm_detail {

// Compile-time normalization policies and row views.
enum class NormKind { kLayer, kRms, kSimplified, kSkipSimplified, kInstance, kGroup };

struct NormView {
    void *  data;
    int64_t offset;
    int64_t row_stride;
    int64_t channel_stride;

    int8_t * Row(int64_t row) const { return static_cast<int8_t *>(data) + offset + row * row_stride; }
};

struct NormArgs {
    NormView     input;
    NormView     output;
    const void * gamma;
    int64_t      n;
    int64_t      c;
    float        epsilon;
    const void * beta     = nullptr;
    const void * skip     = nullptr;
    const void * pre_bias = nullptr;
    void *       residual = nullptr;
    float *      mean     = nullptr;
    float *      inverse  = nullptr;
};

struct NormStatistics {
    float mean;
    // Reciprocal standard deviation, except GroupNorm which uses division.
    float normalizer;
};

template <typename T> inline float RoundInput(float value) {
    // Function tensor boundaries must survive contraction and excess precision.
    volatile float stored = float(T(value));
    return stored;
}

template <NormKind kind, typename T, bool input_precision = false> struct NormPolicy;

template <typename T> struct NormPolicy<NormKind::kRms, T> {
    static constexpr bool need_mean         = false;
    static constexpr bool one_pass_moments  = false;
    static constexpr bool fused_squares     = false;
    static constexpr bool centered_variance = false;
    static constexpr bool round_squares     = false;
    static constexpr bool center_value      = false;
    static constexpr bool round_centered    = false;
    static constexpr bool divide            = false;
    static constexpr bool round_normalized  = true;
    static constexpr bool round_affine      = false;
    static constexpr bool skip_input        = false;

    static float Mean(float, int64_t) { return 0.f; }

    static NormStatistics Statistics(float mean, float square, int64_t c, float epsilon) {
        return { mean, 1.f / std::sqrt(square / float(c) + epsilon) };
    }
};

template <typename T> struct NormPolicy<NormKind::kSimplified, T> : NormPolicy<NormKind::kRms, T> {
    static constexpr bool round_normalized = false;
};

template <typename T> struct NormPolicy<NormKind::kSkipSimplified, T> : NormPolicy<NormKind::kSimplified, T> {
    static constexpr bool skip_input = true;
};

template <typename T> struct NormPolicy<NormKind::kInstance, T> : NormPolicy<NormKind::kSimplified, T> {
    static constexpr bool need_mean         = true;
    static constexpr bool centered_variance = true;
    static constexpr bool center_value      = true;

    static float Mean(float sum, int64_t c) { return sum / float(c); }
};

template <typename T> struct NormPolicy<NormKind::kLayer, T> : NormPolicy<NormKind::kInstance, T> {
    static constexpr bool one_pass_moments  = true;
    static constexpr bool fused_squares     = true;
    static constexpr bool centered_variance = false;

    static float Mean(float sum, int64_t c) { return sum * (1.f / float(c)); }

    static NormStatistics Statistics(float mean, float square, int64_t c, float epsilon) {
        const float square_mean = square * (1.f / float(c));
        if (c == 1) {
            // Retain upstream's scalar FP32 subtraction, including epsilon=0.
            volatile float mean_square = mean * mean;
            const float    variance    = square_mean - mean_square;
            return { mean, 1.f / std::sqrt(variance + epsilon) };
        }
        return { mean, float(1.0 / std::sqrt(double(square_mean) - double(mean) * mean + epsilon)) };
    }
};

template <typename T, bool input_precision>
struct NormPolicy<NormKind::kGroup, T, input_precision> : NormPolicy<NormKind::kInstance, T> {
    static constexpr bool one_pass_moments  = true;
    static constexpr bool centered_variance = false;
    static constexpr bool round_squares     = input_precision;
    static constexpr bool round_centered    = input_precision;
    static constexpr bool divide            = true;
    static constexpr bool round_normalized  = true;
    static constexpr bool round_affine      = true;

    static float Mean(float sum, int64_t c) {
        const float mean = sum / float(c);
        if constexpr (input_precision) {
            return RoundInput<T>(mean);
        }
        return mean;
    }

    static NormStatistics Statistics(float mean, float square, int64_t c, float epsilon) {
        float variance = square / float(c);
        if constexpr (input_precision) {
            variance = RoundInput<T>(variance);
        }
        variance -= input_precision ? RoundInput<T>(mean * mean) : mean * mean;
        if constexpr (input_precision) {
            variance = RoundInput<T>(variance);
        }
        float stabilized = variance + (input_precision ? RoundInput<T>(epsilon) : epsilon);
        if constexpr (input_precision) {
            stabilized = RoundInput<T>(stabilized);
        }
        float deviation = std::sqrt(stabilized);
        if constexpr (input_precision) {
            deviation = RoundInput<T>(deviation);
        }
        return { mean, deviation };
    }
};

// Address traversal is independent of the exact tensor narrowing sequence.
template <NormKind kind, typename InT, bool input_precision = false>
inline float NormalizeValue(float value, const NormStatistics & statistics, float gamma, float beta, bool has_beta) {
    using Policy = NormPolicy<kind, InT, input_precision>;
    if constexpr (Policy::center_value) {
        value -= statistics.mean;
    }
    if constexpr (Policy::round_centered) {
        value = RoundInput<InT>(value);
    }
    if constexpr (Policy::divide) {
        value /= statistics.normalizer;
    } else {
        value *= statistics.normalizer;
    }
    if constexpr (Policy::round_normalized) {
        if constexpr (kind == NormKind::kGroup) {
            value = RoundInput<InT>(value);
        } else {
            value = float(InT(value));
        }
    }
    value *= gamma;
    if constexpr (Policy::round_affine) {
        value = RoundInput<InT>(value);
    }
    if (has_beta) {
        value += beta;
    }
    return value;
}

// Spatial normalization geometry.
struct SpatialArgs {
    NormView     input, output;  // Row is the spatial coordinate, channel is C.
    const void * gamma;
    const void * beta;
    int64_t      spatial, channels, groups;
    float        epsilon;
    float *      workspace;
};

struct BatchNormSpatialArgs {
    NormView      input, output;  // Row is the spatial coordinate, channel is C.
    const float * alpha;
    const float * beta;
    int64_t       spatial, channels;
};

template <typename T>
inline bool ValidateSpatialViews(const NormView & input, const NormView & output, int64_t spatial, int64_t channels) {
    for (const auto & view : { input, output }) {
        if (!view.data || view.offset < 0 || view.offset % sizeof(T) || view.row_stride <= 0 ||
            view.channel_stride <= 0 || view.row_stride % sizeof(T) || view.channel_stride % sizeof(T) ||
            reinterpret_cast<uintptr_t>(view.data) % alignof(T)) {
            throw std::invalid_argument("Invalid spatial normalization byte view");
        }
        int64_t remaining = PTRDIFF_MAX - int64_t(sizeof(T));
        if (view.offset > remaining) {
            throw std::overflow_error("Spatial normalization view overflows");
        }
        remaining -= view.offset;
        if (spatial - 1 > remaining / view.row_stride) {
            throw std::overflow_error("Spatial normalization spatial pitch overflows");
        }
        remaining -= (spatial - 1) * view.row_stride;
        if (channels - 1 > remaining / view.channel_stride) {
            throw std::overflow_error("Spatial normalization channel pitch overflows");
        }
    }
    return true;
}

template <typename T> inline bool ValidateSpatial(const SpatialArgs & args) {
    if (args.spatial <= 0 || args.channels <= 0) {
        return false;
    }
    if (args.groups <= 0 || args.channels % args.groups || !std::isfinite(args.epsilon) || args.epsilon < 0 ||
        !args.gamma || !args.workspace || reinterpret_cast<uintptr_t>(args.workspace) % alignof(float)) {
        throw std::invalid_argument("Invalid spatial normalization geometry or workspace");
    }
    (void) SpatialNormWorkspaceElements(args.channels);
    if (args.spatial > INT64_MAX / (args.channels / args.groups)) {
        throw std::overflow_error("Spatial normalization reduction size overflows");
    }
    return ValidateSpatialViews<T>(args.input, args.output, args.spatial, args.channels);
}

template <typename T> inline bool ValidateBatchNormSpatial(const BatchNormSpatialArgs & args) {
    if (args.spatial <= 0 || args.channels <= 0) {
        return false;
    }
    if (!args.alpha || !args.beta || reinterpret_cast<uintptr_t>(args.alpha) % alignof(float) ||
        reinterpret_cast<uintptr_t>(args.beta) % alignof(float)) {
        throw std::invalid_argument("Invalid batch normalization coefficients");
    }
    return ValidateSpatialViews<T>(args.input, args.output, args.spatial, args.channels);
}

}  // namespace mlir::speir::spekernel_ext::norm_detail

#define SPE_MV_INT8_INSTANCES(OP, NS, NB, KB)                             \
    OP(NS, NB, KB, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)     \
    OP(NS, NB, KB, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) \
    OP(NS, NB, KB, float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)

#define SPE_MV_INSTANCE(NS, T, OUT, NB, KB, EPI, PERM)                                          \
    mlir::speir::spekernel_ext::NS::spe_mv_v2<mlir::speir::spekernel_ext::Panel<const T, 1, 1>, \
                                              mlir::speir::spekernel_ext::Panel<const T, NB, KB, PERM>, OUT, EPI>
#define SPE_INSTANTIATE_MV(NS, T, OUT, NB, KB, EPI, PERM) \
    template decltype(SPE_MV_INSTANCE(NS, T, OUT, NB, KB, EPI, PERM)) SPE_MV_INSTANCE(NS, T, OUT, NB, KB, EPI, PERM);
#define SPE_MV_INSTANTIATE_INT8(NS, NB, KB, OUT, EPI) SPE_INSTANTIATE_MV(NS, int8_t, OUT, NB, KB, EPI, false)

// Reductions. N is always the reduced axis. C indexes the result vector.
// NC reads input[ni][ci], CN reads input[ci][ni]. Kernels accept (c, n).
// The implementation and symbol-retention lists share these instantiations.
#define SPE_REDUCE_NUMERIC_TYPES(M, NS) \
    M(NS, _spe_fp16_)                   \
    M(NS, float)                        \
    M(NS, double)                       \
    M(NS, int8_t)                       \
    M(NS, uint8_t)                      \
    M(NS, int16_t)                      \
    M(NS, uint16_t)                     \
    M(NS, int32_t)                      \
    M(NS, uint32_t)                     \
    M(NS, int64_t)                      \
    M(NS, uint64_t)

#define SPE_REDUCE_QUANTIZE_INSTANCES(M, NS)                             \
    M(NS, mlir::speir::spekernel::spe_reduce_op::ReduceMean, int8_t)     \
    M(NS, mlir::speir::spekernel::spe_reduce_op::ReduceMean, float)      \
    M(NS, mlir::speir::spekernel::spe_reduce_op::ReduceMean, _spe_fp16_) \
    M(NS, mlir::speir::spekernel::spe_reduce_op::ReduceSum, int8_t)

namespace mlir::speir::spekernel_ext::reduce_detail {

using Op = spekernel::spe_reduce_op;
enum class Layout { NC, CN };

template <Op op> inline constexpr bool kAdditive = op == Op::ReduceSum || op == Op::ReduceMean;

// Bound each FP32 sum of squares. Merge blocks in FP64 so a large first
// square cannot repeatedly round away an entire block of small values.
constexpr int64_t kL2Block = 256;

// Both layouts have contiguous inner elements. Only the row pitch is dynamic.
template <typename T> struct Input {
    const uint8_t * data;
    int64_t         pitch;

    const T * Row(int64_t row) const { return reinterpret_cast<const T *>(data + row * pitch); }

    template <Layout layout> T At(int64_t ci, int64_t ni) const {
        return layout == Layout::NC ? Row(ni)[ci] : Row(ci)[ni];
    }
};

// A signed 128-bit accumulator covers even INT64_MAX copies of UINT64_MAX.
// RVV shares this reference when the exact sum cannot fit in one vector lane.
template <Layout layout, typename T> void IntegerAverage(Input<T> input, T * output, int64_t c, int64_t n) {
    static_assert(std::is_integral_v<T>);
    for (int64_t ci = 0; ci < c; ++ci) {
        __int128 sum = 0;
        for (int64_t ni = 0; ni < n; ++ni) {
            sum += input.template At<layout>(ci, ni);
        }
        output[ci] = static_cast<T>(sum / n);
    }
}

}  // namespace mlir::speir::spekernel_ext::reduce_detail

#define SPE_INSTANTIATE_REDUCE_OP(NS, T, OP)                                                                      \
    template void mlir::speir::spekernel_ext::NS::spe_reduce_nc<T, T, mlir::speir::spekernel::spe_reduce_op::OP>( \
        MEMREF_ARGDEF_STRIDEN_CXX(T, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(T, out, 2), int64_t, int64_t);             \
    template void mlir::speir::spekernel_ext::NS::spe_reduce_cn<T, T, mlir::speir::spekernel::spe_reduce_op::OP>( \
        MEMREF_ARGDEF_STRIDEN_CXX(T, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(T, out, 2), int64_t, int64_t);

#define SPE_INSTANTIATE_REDUCE(NS, T)            \
    SPE_INSTANTIATE_REDUCE_OP(NS, T, ReduceSum)  \
    SPE_INSTANTIATE_REDUCE_OP(NS, T, ReduceMean) \
    SPE_INSTANTIATE_REDUCE_OP(NS, T, ReduceMin)  \
    SPE_INSTANTIATE_REDUCE_OP(NS, T, ReduceMax)

namespace mlir::speir::spekernel_ext::reduce_detail {

template <typename O>
inline QuantizedAverageParams PrepareQuantizedReduction(int64_t n,
                                                        int64_t divisor,
                                                        float   in_scale,
                                                        int32_t in_zero_point,
                                                        float   out_scale) {
    static_assert(std::is_same_v<O, int8_t> || std::is_same_v<O, float> || std::is_same_v<O, _spe_fp16_>);
    assert(n > 0 && n <= std::numeric_limits<int64_t>::max() / 255);
    return PrepareQuantizedAverage(n, divisor, in_scale, in_zero_point, std::is_same_v<O, int8_t> ? out_scale : 1.0f);
}

template <typename O> inline O ConvertQuantizedReduction(int64_t centered_sum, float scale, int32_t out_zero_point) {
    const float normalized = static_cast<float>(centered_sum) * scale;
    if constexpr (std::is_same_v<O, int8_t>) {
        return QuantizeInt8Rne(normalized, out_zero_point);
    } else {
        return static_cast<O>(normalized);
    }
}
}  // namespace mlir::speir::spekernel_ext::reduce_detail

#define SPE_INSTANTIATE_QUANTIZED_REDUCE(NS, OP, O)                                                              \
    template void mlir::speir::spekernel_ext::NS::spe_reduce_quantize_nc<int8_t, O, OP>(                         \
        MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(O, out, 2), int64_t, int64_t, float, \
        int32_t, float, int32_t);                                                                                \
    template void mlir::speir::spekernel_ext::NS::spe_reduce_quantize_cn<int8_t, O, OP>(                         \
        MEMREF_ARGDEF_STRIDEN_CXX(int8_t, in, 2), MEMREF_ARGDEF_STRIDEN_CXX(O, out, 2), int64_t, int64_t, float, \
        int32_t, float, int32_t);

// Private instance inventory shared by scalar/RVV definitions. Public headers
// retain only primary declarations; dispatch validates this exact geometry set.
#define SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, KH, KW, SH, SW)                                      \
    template void spe_col2im_2d_nc<IN, OUT, KH, KW, SH, SW>(                                       \
        const IN *, OUT *, std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 3>, int64_t, int64_t, std::array<int64_t, 2>, std::array<int64_t, 2>,  \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t);
#define SPE_COL2IM_INSTANTIATE(IN, OUT)                                                            \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 2, 2, 2, 2)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 3, 3, 3, 3)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 4, 4, 4, 4)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 8, 8, 8, 8)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 1, 4, 1, 1)                                              \
    SPE_COL2IM_INSTANTIATE_FIXED(IN, OUT, 1, 8, 1, 8)                                              \
    template void spe_col2im_2d_nc_common<IN, OUT>(                                                \
        const IN *, OUT *, std::array<int64_t, 2>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 3>, int64_t, int64_t, std::array<int64_t, 2>, std::array<int64_t, 2>,  \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
#define SPE_CONVTRANSPOSE_INSTANTIATE_PACK(T, NB, PI)                              \
    template decltype(spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, NB, 8, PI>>) \
        spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, NB, 8, PI>>;
#define SPE_CONVTRANSPOSE_INSTANTIATE_FINALIZE(T)                                                                  \
    template void spe_conv2d_transpose_finalize<T>(const float *, const float *, T *, std::array<int64_t, 2>,      \
                                                   std::array<int64_t, 2>, std::array<int64_t, 2>, int64_t, float, \
                                                   float);

// Smallest kwi with `w + kwi*dw >= bound` (dw > 0), clamped into [0, kw].
inline int64_t DepthwiseTapLower(int64_t bound, int64_t w, int64_t dw, int64_t kw) {
    const int64_t num = bound - w;
    const int64_t k   = num >= 0 ? (num + dw - 1) / dw : -((-num) / dw);
    return k < 0 ? 0 : (k > kw ? kw : k);
}

// First output column strictly after `owi` where DepthwiseTapLower(bound, col*sw, dw, kw)
// can decrease below `k`, clamped to `ow`. When k == 0, it never decreases further.
inline int64_t DepthwiseNextTapChange(int64_t bound, int64_t k, int64_t owi, int64_t sw, int64_t dw, int64_t ow) {
    if (k <= 0) {
        return ow;
    }
    const int64_t max_w = bound - 1 - (k - 1) * dw;
    if (max_w < owi * sw) {
        return owi + 1 < ow ? owi + 1 : ow;
    }
    const int64_t next = max_w / sw + 1;
    return next < ow ? next : ow;
}

// Row-table DWConv exports only square, symmetric geometries.
#define SPE_DEPTHWISE_GEOMETRIES(VISIT, ...) \
    VISIT(__VA_ARGS__, 3, 1, 1)              \
    VISIT(__VA_ARGS__, 3, 2, 1)              \
    VISIT(__VA_ARGS__, 5, 1, 1)              \
    VISIT(__VA_ARGS__, 5, 2, 1)              \
    VISIT(__VA_ARGS__, 3, 1, 2)              \
    VISIT(__VA_ARGS__, 7, 1, 1)

#define SPE_DEPTHWISE_INSTANCES(VISIT, TYPE, EPILOGUE)  \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 16) \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 32) \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 64) \
    SPE_DEPTHWISE_GEOMETRIES(VISIT, TYPE, EPILOGUE, 128)

#define SPE_DEPTHWISE_COMMON_INSTANCES(VISIT, TYPE, EPILOGUE) \
    VISIT(TYPE, EPILOGUE, 16)                                 \
    VISIT(TYPE, EPILOGUE, 32)                                 \
    VISIT(TYPE, EPILOGUE, 64)                                 \
    VISIT(TYPE, EPILOGUE, 128)

// Grouped depthwise (multiplier in {2, 4}) exports a single runtime-geometry
// ABI across FP32 (NB 16/32), FP16 (NB 16/32/64), and INT8 (NB 16/32/64).
#define SPE_GDW_FP32_INSTANCES(VISIT)                      \
    VISIT(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 16, 2) \
    VISIT(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 16, 4) \
    VISIT(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 32, 2) \
    VISIT(float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 32, 4)

#define SPE_GDW_FP16_INSTANCES(VISIT)                           \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 16, 2) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 16, 4) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 32, 2) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 32, 4) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 64, 2) \
    VISIT(_spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 64, 4)

#define SPE_GDW_INT8_INSTANCES(VISIT)                               \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 16, 2) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 16, 4) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 32, 2) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 32, 4) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 64, 2) \
    VISIT(int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 64, 4)
