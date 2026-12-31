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

namespace mlir::speir::spekernel_ext::detail {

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
enum class NormKind { kInstance, kGroup };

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
    const void * beta = nullptr;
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

template <typename T> struct NormPolicy<NormKind::kInstance, T> {
    static constexpr bool need_mean         = true;
    static constexpr bool one_pass_moments  = false;
    static constexpr bool fused_squares     = false;
    static constexpr bool centered_variance = true;
    static constexpr bool round_squares     = false;
    static constexpr bool center_value      = true;
    static constexpr bool round_centered    = false;
    static constexpr bool divide            = false;
    static constexpr bool round_normalized  = false;
    static constexpr bool round_affine      = false;

    static NormStatistics Statistics(float mean, float square, int64_t c, float epsilon) {
        return { mean, 1.f / std::sqrt(square / float(c) + epsilon) };
    }

    static float Mean(float sum, int64_t c) { return sum / float(c); }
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

#define SPE_CONVTRANSPOSE_INSTANTIATE_PACK(T, NB, PI)                              \
    template decltype(spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, NB, 8, PI>>) \
        spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, NB, 8, PI>>;
// Row-table DWConv exports only square, symmetric geometries.
#define SPE_DEPTHWISE_GEOMETRIES(VISIT, ...) \
    VISIT(__VA_ARGS__, 3, 1, 1)              \
    VISIT(__VA_ARGS__, 3, 2, 1)              \
    VISIT(__VA_ARGS__, 5, 1, 1)              \
    VISIT(__VA_ARGS__, 5, 2, 1)              \
    VISIT(__VA_ARGS__, 3, 1, 2)              \
    VISIT(__VA_ARGS__, 7, 1, 1)
