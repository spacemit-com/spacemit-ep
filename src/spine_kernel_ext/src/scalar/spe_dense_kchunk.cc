// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Scalar reference implementations (PackedPtr ABI) for K-chunked dense
// accumulation, single-shot epilogue finalization (SeqK and Split-K), and
// fused 2D NHWC im2col + K-slice LHS packing.

#include "spe_kernel_ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "spe_kernel_def.h"

namespace mlir::speir::spekernel_ext::scalar {
namespace {

using mlir::speir::spekernel::spe_epilogue_params_t;
using mlir::speir::spekernel::spe_epilogue_type;

constexpr bool HasFlag(size_t mask, spe_epilogue_type flag) {
    return (mask & (size_t{ 1 } << static_cast<size_t>(flag))) != 0;
}

inline int32_t AddSatInt32(int32_t a, int32_t b) {
    const int64_t sum = static_cast<int64_t>(a) + static_cast<int64_t>(b);
    return static_cast<int32_t>(
        std::clamp<int64_t>(sum, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()));
}

inline int32_t FloatToInt32Rne(float x) {
    if (std::isnan(x)) {
        return 0;
    }
    const double r = std::nearbyint(static_cast<double>(x));
    if (r >= static_cast<double>(std::numeric_limits<int32_t>::max())) {
        return std::numeric_limits<int32_t>::max();
    }
    if (r <= static_cast<double>(std::numeric_limits<int32_t>::min())) {
        return std::numeric_limits<int32_t>::min();
    }
    return static_cast<int32_t>(r);
}

}  // namespace

template <typename lhs_type, typename rhs_type, typename acc_type>
void spe_mmt4d_kchunk_acc(lhs_type               lhs,
                          std::array<int64_t, 2> lhs_stride,
                          rhs_type               rhs,
                          std::array<int64_t, 2> rhs_stride,
                          acc_type               acc,
                          std::array<int64_t, 2> acc_tile_stride,
                          int64_t                m,
                          int64_t                n,
                          int64_t                kc,
                          bool                   init_zero) {
    using T                    = typename lhs_type::raw_elem_t;
    using AccT                 = typename acc_type::raw_elem_t;
    constexpr int64_t mb       = static_cast<int64_t>(lhs_type::logical_tile_r);
    constexpr int64_t nb       = static_cast<int64_t>(rhs_type::logical_tile_r);
    constexpr int64_t kb       = static_cast<int64_t>(lhs_type::logical_tile_c);
    constexpr bool    perm_rhs = spekernel::is_col_major_tile<rhs_type>;
    static_assert(std::is_same_v<T, typename rhs_type::raw_elem_t>, "LHS/RHS element types must agree");
    static_assert(kb == static_cast<int64_t>(rhs_type::logical_tile_c), "LHS/RHS K tiles must agree");
    static_assert(mb == static_cast<int64_t>(acc_type::tile_r) && nb == static_cast<int64_t>(acc_type::tile_c),
                  "Acc tile geometry must match (mb, nb)");

    if (m <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    using AccTile        = typename acc_type::inner_tile;
    const auto * lhs_ptr = reinterpret_cast<const uint8_t *>(lhs.data());
    const auto * rhs_ptr = reinterpret_cast<const uint8_t *>(rhs.data());
    auto *       acc_ptr = reinterpret_cast<uint8_t *>(acc.data());

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb, ++mc) {
        const int64_t valid_m = std::min<int64_t>(m - mi, mb);
        const auto *  lhs_mc  = lhs_ptr + mc * lhs_stride[0];
        auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc) {
            const int64_t valid_n  = std::min<int64_t>(n - ni, nb);
            const auto *  rhs_nc   = rhs_ptr + nc * rhs_stride[0];
            auto *        tile_acc = reinterpret_cast<AccT *>(acc_mc + nc * acc_tile_stride[1]);
            if (init_zero) {
                std::memset(tile_acc, 0, acc_type::tile_bytes);
            }
            for (int64_t ki = 0; ki < kc; ++ki) {
                const auto * lhs_blk = reinterpret_cast<const T *>(lhs_mc + ki * lhs_stride[1]);
                const auto * rhs_blk = reinterpret_cast<const T *>(rhs_nc + ki * rhs_stride[1]);
                for (int64_t r = 0; r < valid_m; ++r) {
                    const T * lhs_row = lhs_blk + r * kb;
                    for (int64_t kk = 0; kk < kb; ++kk) {
                        const AccT a_val = static_cast<AccT>(lhs_row[kk]);
                        if constexpr (perm_rhs) {
                            const T * rhs_k = rhs_blk + kk * nb;
                            for (int64_t c = 0; c < valid_n; ++c) {
                                tile_acc[AccTile::logical_offset(static_cast<size_t>(r), static_cast<size_t>(c))] +=
                                    a_val * static_cast<AccT>(rhs_k[c]);
                            }
                        } else {
                            for (int64_t c = 0; c < valid_n; ++c) {
                                tile_acc[AccTile::logical_offset(static_cast<size_t>(r), static_cast<size_t>(c))] +=
                                    a_val * static_cast<AccT>(rhs_blk[c * kb + kk]);
                            }
                        }
                    }
                }
            }
        }
    }
}

template <typename feature_type, typename weight_type, typename acc_type, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_direct_conv2d_kchunk_acc(feature_type           feature,
                                  std::array<int64_t, 3> feature_stride,
                                  weight_type            weight,
                                  std::array<int64_t, 4> weight_stride,
                                  acc_type               acc,
                                  std::array<int64_t, 3> acc_tile_stride,
                                  int64_t                h,
                                  int64_t                w,
                                  int64_t                n,
                                  int64_t                kc,
                                  bool                   init_zero) {
    using T              = typename feature_type::raw_elem_t;
    using AccT           = typename acc_type::raw_elem_t;
    constexpr int64_t mb = static_cast<int64_t>(feature_type::logical_tile_r);
    constexpr int64_t nb = static_cast<int64_t>(weight_type::logical_tile_r);
    constexpr int64_t kb = static_cast<int64_t>(feature_type::logical_tile_c);
    static_assert(std::is_same_v<T, typename weight_type::raw_elem_t>, "Feature/Weight element types must agree");
    static_assert(kb == static_cast<int64_t>(weight_type::logical_tile_c), "Feature/Weight K tiles must agree");
    static_assert(mb == static_cast<int64_t>(acc_type::tile_r) && nb == static_cast<int64_t>(acc_type::tile_c),
                  "Acc tile geometry must match (mb, nb)");

    if (h <= 0 || w <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    using AccTile         = typename acc_type::inner_tile;
    const auto * feat_ptr = reinterpret_cast<const uint8_t *>(feature.data());
    const auto * wgt_ptr  = reinterpret_cast<const uint8_t *>(weight.data());
    auto *       acc_ptr  = reinterpret_cast<uint8_t *>(acc.data());

    constexpr int64_t kh_i = static_cast<int64_t>(kh);
    constexpr int64_t kw_i = static_cast<int64_t>(kw);
    constexpr int64_t sh_i = static_cast<int64_t>(sh);
    constexpr int64_t sw_i = static_cast<int64_t>(sw);

    for (int64_t hi = 0; hi < h; ++hi) {
        const auto * feat_h = feat_ptr + hi * sh_i * feature_stride[0];
        auto *       acc_h  = acc_ptr + hi * acc_tile_stride[0];
        for (int64_t mi = 0, mc = 0; mi < w; mi += mb, ++mc) {
            const int64_t valid_m = std::min<int64_t>(w - mi, mb);
            auto *        acc_mc  = acc_h + mc * acc_tile_stride[1];
            for (int64_t ni = 0, nc = 0; ni < n; ni += nb, ++nc) {
                const int64_t valid_n  = std::min<int64_t>(n - ni, nb);
                const auto *  wgt_nc   = wgt_ptr + nc * weight_stride[0];
                auto *        tile_acc = reinterpret_cast<AccT *>(acc_mc + nc * acc_tile_stride[2]);
                if (init_zero) {
                    std::memset(tile_acc, 0, acc_type::tile_bytes);
                }
                for (int64_t ki = 0; ki < kc; ++ki) {
                    const auto * wgt_ki = wgt_nc + ki * weight_stride[1];
                    for (int64_t k_hi = 0; k_hi < kh_i; ++k_hi) {
                        const auto * feat_kh = feat_h + k_hi * feature_stride[0];
                        const auto * wgt_kh  = wgt_ki + k_hi * weight_stride[2];
                        for (int64_t k_wi = 0; k_wi < kw_i; ++k_wi) {
                            const auto * rhs_data = reinterpret_cast<const T *>(wgt_kh + k_wi * weight_stride[3]);
                            for (int64_t r = 0; r < valid_m; ++r) {
                                int64_t      lhs_m = (mi + r) * sw_i + k_wi;
                                const auto * f_mc  = feat_kh + (lhs_m / mb) * feature_stride[1];
                                lhs_m %= mb;
                                const auto * lhs_row =
                                    reinterpret_cast<const T *>(f_mc + ki * feature_stride[2]) + lhs_m * kb;
                                for (int64_t c = 0; c < valid_n; ++c) {
                                    const T *    rhs_col = rhs_data + c * kb;
                                    const size_t acc_idx =
                                        AccTile::logical_offset(static_cast<size_t>(r), static_cast<size_t>(c));
                                    AccT sum = tile_acc[acc_idx];
                                    for (int64_t kk = 0; kk < kb; ++kk) {
                                        sum += static_cast<AccT>(lhs_row[kk]) * static_cast<AccT>(rhs_col[kk]);
                                    }
                                    tile_acc[acc_idx] = sum;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

template <typename acc_type, typename out_type, size_t epilogue_type>
void spe_dense_epilogue_finalize(acc_type                               acc_base,
                                 std::array<int64_t, 2>                 acc_tile_stride,
                                 int64_t                                split_stride,
                                 int64_t                                split_count,
                                 spekernel::spe_mmt4d_input_t<out_type> out_rhs,
                                 std::array<int64_t, 2>                 out_rhs_stride,
                                 out_type                               out,
                                 std::array<int64_t, 2>                 out_stride,
                                 int64_t                                m,
                                 int64_t                                n,
                                 int64_t                                m_start,
                                 int64_t                                n_start,
                                 const void *                           epilogue) {
    using AccT                 = typename acc_type::raw_elem_t;
    using OutT                 = typename out_type::raw_elem_t;
    constexpr int64_t mb_i     = static_cast<int64_t>(acc_type::tile_r);
    constexpr int64_t nb_i     = static_cast<int64_t>(acc_type::tile_c);
    constexpr bool    is_quant = std::is_same_v<AccT, int32_t>;
    constexpr bool    has_bias = HasFlag(epilogue_type, spe_epilogue_type::ADD_BIAS);
    constexpr bool    has_hp_b = HasFlag(epilogue_type, spe_epilogue_type::HP_ADD_BIAS);
    constexpr bool    has_clip = HasFlag(epilogue_type, spe_epilogue_type::MinMaxClip);
    constexpr bool    has_rq   = HasFlag(epilogue_type, spe_epilogue_type::REQUANT);
    constexpr bool    has_dq   = HasFlag(epilogue_type, spe_epilogue_type::DEQUANT);
    constexpr bool    has_hprq = HasFlag(epilogue_type, spe_epilogue_type::HP_REQUANT);
    constexpr bool    has_hpdq = HasFlag(epilogue_type, spe_epilogue_type::HP_DEQUANT);
    constexpr bool    allow_rhs =
        (is_quant && (has_rq || has_dq || has_hprq || has_hpdq)) ||
        (!is_quant && std::is_same_v<OutT, _spe_fp16_> &&
         (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP ||
          epilogue_type == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP)) ||
        (!is_quant && std::is_same_v<OutT, float> && epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    static_assert(spekernel::is_dense_tile<out_type>, "Dense finalize expects dense Tile2D<1, 1> output");
    using AccTile = typename acc_type::inner_tile;

    if (m <= 0 || n <= 0 || split_count <= 0) {
        return;
    }
    if constexpr (!allow_rhs) {
        (void) out_rhs;
        (void) out_rhs_stride;
    }

    const auto *  ep          = static_cast<const spe_epilogue_params_t<float> *>(epilogue);
    const int64_t nci         = n_start / nb_i;
    const int64_t mci         = m_start / mb_i;
    const int64_t bias_stride = (ep && ep->parameters.AddBias.bias) ? ep->parameters.AddBias.bias_stride_0 : 0;
    const auto *  bias_base   = (ep && ep->parameters.AddBias.bias) ?
                                    reinterpret_cast<const uint8_t *>(ep->parameters.AddBias.bias) + nci * bias_stride :
                                    nullptr;
    const int64_t scale_stride =
        (ep && ep->parameters.ReQuantAndDeQuant.scale) ? ep->parameters.ReQuantAndDeQuant.scale_stride_0 : 0;
    const auto * scale_base =
        (ep && ep->parameters.ReQuantAndDeQuant.scale) ?
            reinterpret_cast<const uint8_t *>(ep->parameters.ReQuantAndDeQuant.scale) + nci * scale_stride :
            nullptr;
    const int64_t cols_stride = (ep && ep->parameters.MMT4D.cols_sum) ? ep->parameters.MMT4D.cols_sum_stride_0 : 0;
    const auto *  cols_base   = (ep && ep->parameters.MMT4D.cols_sum) ?
                                    reinterpret_cast<const uint8_t *>(ep->parameters.MMT4D.cols_sum) + nci * cols_stride :
                                    nullptr;
    const int64_t rows_stride = (ep && ep->parameters.MMT4D.rows_sum) ? ep->parameters.MMT4D.rows_sum_stride_0 : 0;
    const auto *  rows_base   = (ep && ep->parameters.MMT4D.rows_sum) ?
                                    reinterpret_cast<const uint8_t *>(ep->parameters.MMT4D.rows_sum) + mci * rows_stride :
                                    nullptr;

    const float   min_f     = ep ? ep->parameters.MinMaxClip.f_min_value : -std::numeric_limits<float>::infinity();
    const float   max_f     = ep ? ep->parameters.MinMaxClip.f_max_value : std::numeric_limits<float>::infinity();
    const int32_t min_i     = ep ? ep->parameters.MinMaxClip.min_value : -128;
    const int32_t max_i     = ep ? ep->parameters.MinMaxClip.max_value : 127;
    const int32_t out_zp    = ep ? ep->parameters.ReQuantAndDeQuant.zero_point : 0;
    const float   rhs_scale = ep ? ep->parameters.InplaceAddOrMul.rhs_scale : 1.0f;
    const int32_t rhs_zp    = ep ? ep->parameters.InplaceAddOrMul.rhs_zero_point : 0;
    const float   ip_oscale = ep ? ep->parameters.InplaceAddOrMul.out_scale : 1.0f;
    const int32_t ip_ozp    = ep ? ep->parameters.InplaceAddOrMul.out_zero_point : 0;

    const auto * acc_root = reinterpret_cast<const uint8_t *>(acc_base.data());
    auto *       out_root = reinterpret_cast<uint8_t *>(out.data());
    const auto * rhs_root = (allow_rhs && out_rhs.data()) ? reinterpret_cast<const uint8_t *>(out_rhs.data()) : nullptr;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const int64_t valid_m  = std::min<int64_t>(m - mi, mb_i);
        auto *        out_mc   = out_root + mc * out_stride[0];
        const auto *  rhs_mc   = rhs_root ? (rhs_root + mc * out_rhs_stride[0]) : nullptr;
        const auto *  rows_ptr = rows_base ? reinterpret_cast<const int32_t *>(rows_base + mc * rows_stride) : nullptr;
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const int64_t valid_n          = std::min<int64_t>(n - ni, nb_i);
            const int64_t tile_off         = mc * acc_tile_stride[0] + nc * acc_tile_stride[1];
            const auto *  bias_ptr         = bias_base ? bias_base + nc * bias_stride : nullptr;
            const auto *  scale_base_bytes = scale_base ? (scale_base + nc * scale_stride) : nullptr;
            const auto *  scale_ptr = scale_base_bytes ? reinterpret_cast<const float *>(scale_base_bytes) : nullptr;
            const auto *  cols_ptr =
                cols_base ? reinterpret_cast<const int32_t *>(cols_base + nc * cols_stride) : nullptr;

            for (int64_t r = 0; r < valid_m; ++r) {
                auto * out_row =
                    reinterpret_cast<OutT *>(out_mc + r * out_stride[1] + ni * static_cast<int64_t>(sizeof(OutT)));
                const auto *  rhs_row  = rhs_mc ?
                                             reinterpret_cast<const OutT *>(rhs_mc + r * out_rhs_stride[1] +
                                                                            ni * static_cast<int64_t>(sizeof(OutT))) :
                                             nullptr;
                const int32_t row_corr = rows_ptr ? rows_ptr[r] : 0;
                for (int64_t c = 0; c < valid_n; ++c) {
                    const size_t acc_idx = AccTile::logical_offset(static_cast<size_t>(r), static_cast<size_t>(c));
                    AccT         sum     = 0;
                    for (int64_t s = 0; s < split_count; ++s) {
                        const auto * tile_acc = reinterpret_cast<const AccT *>(acc_root + s * split_stride + tile_off);
                        sum += tile_acc[acc_idx];
                    }

                    if constexpr (is_quant) {
                        if constexpr (has_hprq || has_hpdq) {
                            // HP quantized path: cols_sum/rows_sum are folded into FP16 bias.
                            const float sc =
                                scale_base_bytes ?
                                    static_cast<float>(reinterpret_cast<const _spe_fp16_ *>(scale_base_bytes)[c]) :
                                    1.0f;
                            volatile float product = static_cast<float>(sum) * sc;
                            _spe_fp16_     h       = static_cast<_spe_fp16_>(product);
                            if (bias_ptr) {
                                h = static_cast<_spe_fp16_>(
                                    static_cast<float>(h) +
                                    static_cast<float>(reinterpret_cast<const _spe_fp16_ *>(bias_ptr)[c]));
                            }
                            if constexpr (has_clip) {
                                const auto clip_lo = (has_hprq && !rhs_row) ? static_cast<_spe_fp16_>(min_i) :
                                                                              static_cast<_spe_fp16_>(min_f);
                                const auto clip_hi = (has_hprq && !rhs_row) ? static_cast<_spe_fp16_>(max_i) :
                                                                              static_cast<_spe_fp16_>(max_f);
                                h                  = std::min(std::max(h, clip_lo), clip_hi);
                            }
                            if constexpr (has_hpdq) {
                                const auto producer = static_cast<OutT>(h);
                                if (rhs_row) {
                                    out_row[c] = static_cast<OutT>(static_cast<float>(producer) +
                                                                   static_cast<float>(rhs_row[c]));
                                } else {
                                    out_row[c] = producer;
                                }
                            } else {
                                if (rhs_row) {
                                    const _spe_fp16_ r_h = static_cast<_spe_fp16_>(static_cast<int8_t>(rhs_row[c]));
                                    const _spe_fp16_ rhs_term =
                                        static_cast<_spe_fp16_>((static_cast<float>(r_h) -
                                                                 static_cast<float>(static_cast<_spe_fp16_>(rhs_zp))) *
                                                                static_cast<float>(static_cast<_spe_fp16_>(rhs_scale)));
                                    h = static_cast<_spe_fp16_>(static_cast<float>(h) + static_cast<float>(rhs_term));
                                    h = static_cast<_spe_fp16_>(static_cast<float>(h) *
                                                                static_cast<float>(static_cast<_spe_fp16_>(ip_oscale)));
                                    h = static_cast<_spe_fp16_>(static_cast<float>(h) +
                                                                static_cast<float>(static_cast<_spe_fp16_>(ip_ozp)));
                                }
                                const int32_t q = FloatToInt32Rne(static_cast<float>(h));
                                out_row[c]      = static_cast<OutT>(std::clamp(q, -128, 127));
                            }
                        } else {
                            const int32_t col_corr = cols_ptr ? cols_ptr[c] : 0;
                            const int32_t total    = static_cast<int32_t>(sum) + col_corr + row_corr;
                            if constexpr (std::is_same_v<OutT, int32_t> && !has_rq && !has_dq) {
                                out_row[c] = total;
                            } else if constexpr (has_dq) {
                                const float    sc      = scale_ptr ? scale_ptr[c] : 1.0f;
                                const float    bv      = bias_ptr ? reinterpret_cast<const float *>(bias_ptr)[c] : 0.0f;
                                // Preserve separate F32 multiply and add under FP contraction (matches upstream scalar/IME2).
                                volatile float product = static_cast<float>(total) * sc;
                                float          val     = product + bv;
                                if constexpr (has_clip) {
                                    val = std::min(std::max(val, min_f), max_f);
                                }
                                const auto producer = static_cast<OutT>(val);
                                if (rhs_row) {
                                    out_row[c] = static_cast<OutT>(static_cast<float>(producer) +
                                                                   static_cast<float>(rhs_row[c]));
                                } else {
                                    out_row[c] = producer;
                                }
                            } else if constexpr (has_rq) {
                                const float    sc      = scale_ptr ? scale_ptr[c] : 1.0f;
                                const float    bv      = bias_ptr ? reinterpret_cast<const float *>(bias_ptr)[c] : 0.0f;
                                volatile float product = static_cast<float>(total) * sc;
                                float          val     = product + bv;
                                if (rhs_row) {
                                    if constexpr (has_clip) {
                                        val = std::min(std::max(val, min_f), max_f);
                                    }
                                    volatile float rhs_term = (static_cast<float>(static_cast<int8_t>(rhs_row[c])) -
                                                               static_cast<float>(rhs_zp)) *
                                                              rhs_scale;
                                    val += rhs_term;
                                    volatile float scaled = val * ip_oscale;
                                    const double   q      = std::nearbyintf(scaled + static_cast<float>(ip_ozp));
                                    out_row[c]            = static_cast<OutT>(std::clamp(q, -128.0, 127.0));
                                } else {
                                    int32_t q = AddSatInt32(FloatToInt32Rne(val), out_zp);
                                    if constexpr (has_clip) {
                                        q = std::clamp(q, min_i, max_i);
                                    }
                                    out_row[c] = static_cast<OutT>(std::clamp(q, -128, 127));
                                }
                            }
                        }
                    } else if constexpr (std::is_same_v<OutT, _spe_fp16_>) {
                        if constexpr (has_hp_b) {
                            _spe_fp16_ h = static_cast<_spe_fp16_>(sum);
                            if (bias_ptr) {
                                h = static_cast<_spe_fp16_>(
                                    static_cast<float>(h) +
                                    static_cast<float>(reinterpret_cast<const _spe_fp16_ *>(bias_ptr)[c]));
                            }
                            if constexpr (has_clip) {
                                const auto min_h = static_cast<_spe_fp16_>(min_f);
                                const auto max_h = static_cast<_spe_fp16_>(max_f);
                                h                = std::min(std::max(h, min_h), max_h);
                            }
                            if (rhs_row) {
                                h = static_cast<_spe_fp16_>(static_cast<float>(h) + static_cast<float>(rhs_row[c]));
                            }
                            out_row[c] = h;
                        } else {
                            float val = sum;
                            if constexpr (has_bias) {
                                if (bias_ptr) {
                                    val += reinterpret_cast<const float *>(bias_ptr)[c];
                                }
                            }
                            _spe_fp16_ h = static_cast<_spe_fp16_>(val);
                            if constexpr (has_clip) {
                                const auto min_h = static_cast<_spe_fp16_>(min_f);
                                const auto max_h = static_cast<_spe_fp16_>(max_f);
                                h                = std::min(std::max(h, min_h), max_h);
                            }
                            if (rhs_row) {
                                h = static_cast<_spe_fp16_>(static_cast<float>(h) + static_cast<float>(rhs_row[c]));
                            }
                            out_row[c] = h;
                        }
                    } else {
                        float val = sum;
                        if constexpr (has_bias) {
                            if (bias_ptr) {
                                val += reinterpret_cast<const float *>(bias_ptr)[c];
                            }
                        }
                        if constexpr (has_clip) {
                            val = std::min(std::max(val, min_f), max_f);
                        }
                        if (rhs_row) {
                            val += rhs_row[c];
                        }
                        out_row[c] = val;
                    }
                }
            }
        }
    }
}

template <typename in_type, typename out_type>
auto spe_im2col_pack_kslice_2d(in_type                data_im,
                               std::array<int64_t, 2> i_stride_bytes,
                               out_type               packed_a,
                               std::array<int64_t, 2> packed_a_stride,
                               std::array<int64_t, 2> i_size,
                               std::array<int64_t, 2> o_size,
                               int64_t                m_start,
                               int64_t                m_count,
                               int64_t                kh,
                               int64_t                kw,
                               int64_t                sh,
                               int64_t                sw,
                               int64_t                dh,
                               int64_t                dw,
                               int64_t                pad_t,
                               int64_t                pad_l,
                               int64_t                icg,
                               int64_t                k_begin,
                               int64_t                k_count,
                               const void * pad) -> std::enable_if_t<spekernel::is_pack_storage<in_type, out_type>> {
    constexpr size_t elem_bytes = sizeof(typename in_type::raw_elem_t);
    using RawElem =
        std::conditional_t<elem_bytes == 1, uint8_t, std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>>;
    constexpr int64_t mb_i = static_cast<int64_t>(out_type::tile_r);
    constexpr int64_t kb_i = static_cast<int64_t>(out_type::tile_c);

    const int64_t ow = o_size[1];
    if (m_count <= 0 || k_count <= 0 || ow <= 0 || icg <= 0 || kw <= 0) {
        return;
    }
    RawElem pad_val = 0;
    if (pad) {
        std::memcpy(&pad_val, pad, elem_bytes);
    }
    const int64_t ih        = i_size[0];
    const int64_t iw        = i_size[1];
    const int64_t ih_stride = i_stride_bytes[0];
    const int64_t iw_stride = i_stride_bytes[1];
    const int64_t kc_chunk  = (k_count + kb_i - 1) / kb_i;
    const int64_t mc_count  = (m_count + mb_i - 1) / mb_i;
    const bool    empty_in  = !data_im.data() || ih <= 0 || iw <= 0;
    const auto *  im_bytes  = reinterpret_cast<const uint8_t *>(data_im.data());
    auto *        dst_root  = reinterpret_cast<uint8_t *>(packed_a.data());

    std::array<int64_t, out_type::tile_r> oh_coords{};
    std::array<int64_t, out_type::tile_r> ow_coords{};

    for (int64_t mc = 0; mc < mc_count; ++mc) {
        const int64_t row_base   = mc * mb_i;
        const int64_t panel_rows = std::min<int64_t>(mb_i, m_count - row_base);
        for (int64_t r = 0; r < panel_rows; ++r) {
            const int64_t pos = m_start + row_base + r;
            oh_coords[r]      = (pos / ow) * sh - pad_t;
            ow_coords[r]      = (pos % ow) * sw - pad_l;
        }
        auto * dst_mc = dst_root + mc * packed_a_stride[0];

        for (int64_t ki = 0; ki < kc_chunk; ++ki) {
            auto *        dst_blk   = reinterpret_cast<RawElem *>(dst_mc + ki * packed_a_stride[1]);
            const int64_t k_off     = ki * kb_i;
            const int64_t k_valid   = std::min<int64_t>(kb_i, k_count - k_off);
            const int64_t k_abs     = k_begin + k_off;
            const int64_t tap0      = k_abs / icg;
            const int64_t c0        = k_abs % icg;
            const bool    single_kb = !empty_in && k_valid == kb_i && (c0 + kb_i <= icg);

            if (single_kb) {
                const int64_t khi   = tap0 / kw;
                const int64_t kwi   = tap0 % kw;
                const int64_t dh_kh = khi * dh;
                const int64_t dw_kw = kwi * dw;
                const int64_t c_off = c0 * static_cast<int64_t>(elem_bytes);
                for (int64_t r = 0; r < panel_rows; ++r) {
                    const int64_t ih_i = oh_coords[r] + dh_kh;
                    const int64_t iw_i = ow_coords[r] + dw_kw;
                    RawElem *     out  = dst_blk + r * kb_i;
                    if (khi < kh && ih_i >= 0 && ih_i < ih && iw_i >= 0 && iw_i < iw) {
                        std::memcpy(out, im_bytes + ih_i * ih_stride + iw_i * iw_stride + c_off,
                                    static_cast<size_t>(kb_i) * elem_bytes);
                    } else {
                        std::fill_n(out, kb_i, pad_val);
                    }
                }
            } else {
                for (int64_t r = 0; r < panel_rows; ++r) {
                    RawElem * out     = dst_blk + r * kb_i;
                    int64_t   kk_done = 0;
                    if (!empty_in) {
                        while (kk_done < k_valid) {
                            const int64_t k_cur = k_abs + kk_done;
                            const int64_t tap   = k_cur / icg;
                            const int64_t c     = k_cur % icg;
                            const int64_t run   = std::min<int64_t>(k_valid - kk_done, icg - c);
                            const int64_t khi   = tap / kw;
                            const int64_t kwi   = tap % kw;
                            const int64_t ih_i  = oh_coords[r] + khi * dh;
                            const int64_t iw_i  = ow_coords[r] + kwi * dw;
                            if (khi < kh && ih_i >= 0 && ih_i < ih && iw_i >= 0 && iw_i < iw) {
                                std::memcpy(out + kk_done,
                                            im_bytes + ih_i * ih_stride + iw_i * iw_stride +
                                                c * static_cast<int64_t>(elem_bytes),
                                            static_cast<size_t>(run) * elem_bytes);
                            } else {
                                std::fill_n(out + kk_done, run, pad_val);
                            }
                            kk_done += run;
                        }
                    }
                    if (kk_done < kb_i) {
                        std::fill_n(out + kk_done, kb_i - kk_done, pad_val);
                    }
                }
            }
            if (panel_rows < mb_i) {
                std::fill_n(dst_blk + panel_rows * kb_i, (mb_i - panel_rows) * kb_i, pad_val);
            }
        }
    }
}

template <typename in_type, typename out_type>
auto spe_im2col_pack_kslice_3d(in_type                data_im,
                               std::array<int64_t, 3> i_stride_bytes,
                               out_type               packed_a,
                               std::array<int64_t, 2> packed_a_stride,
                               std::array<int64_t, 3> i_size,
                               std::array<int64_t, 3> o_size,
                               int64_t                m_start,
                               int64_t                m_count,
                               std::array<int64_t, 3> kernel,
                               std::array<int64_t, 3> strides,
                               std::array<int64_t, 3> dilations,
                               std::array<int64_t, 3> pads,
                               int64_t                icg,
                               int64_t                k_begin,
                               int64_t                k_count,
                               const void * pad) -> std::enable_if_t<spekernel::is_pack_storage<in_type, out_type>> {
    constexpr size_t elem_bytes = sizeof(typename in_type::raw_elem_t);
    using RawElem =
        std::conditional_t<elem_bytes == 1, uint8_t, std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>>;
    constexpr int64_t mb_i = static_cast<int64_t>(out_type::tile_r);
    constexpr int64_t kb_i = static_cast<int64_t>(out_type::tile_c);

    const int64_t oh  = o_size[1];
    const int64_t ow  = o_size[2];
    const int64_t ohw = oh * ow;
    const int64_t kd  = kernel[0];
    const int64_t kh  = kernel[1];
    const int64_t kw  = kernel[2];
    const int64_t khw = kh * kw;
    if (m_count <= 0 || k_count <= 0 || oh <= 0 || ow <= 0 || icg <= 0 || kd <= 0 || kh <= 0 || kw <= 0) {
        return;
    }
    RawElem pad_val = 0;
    if (pad) {
        std::memcpy(&pad_val, pad, elem_bytes);
    }
    const int64_t id        = i_size[0];
    const int64_t ih        = i_size[1];
    const int64_t iw        = i_size[2];
    const int64_t id_stride = i_stride_bytes[0];
    const int64_t ih_stride = i_stride_bytes[1];
    const int64_t iw_stride = i_stride_bytes[2];
    const int64_t kc_chunk  = (k_count + kb_i - 1) / kb_i;
    const int64_t mc_count  = (m_count + mb_i - 1) / mb_i;
    const bool    empty_in  = !data_im.data() || id <= 0 || ih <= 0 || iw <= 0;
    const auto *  im_bytes  = reinterpret_cast<const uint8_t *>(data_im.data());
    auto *        dst_root  = reinterpret_cast<uint8_t *>(packed_a.data());

    std::array<int64_t, out_type::tile_r> od_coords{};
    std::array<int64_t, out_type::tile_r> oh_coords{};
    std::array<int64_t, out_type::tile_r> ow_coords{};

    for (int64_t mc = 0; mc < mc_count; ++mc) {
        const int64_t row_base   = mc * mb_i;
        const int64_t panel_rows = std::min<int64_t>(mb_i, m_count - row_base);
        for (int64_t r = 0; r < panel_rows; ++r) {
            const int64_t pos = m_start + row_base + r;
            const int64_t odi = pos / ohw;
            const int64_t rem = pos % ohw;
            od_coords[r]      = odi * strides[0] - pads[0];
            oh_coords[r]      = (rem / ow) * strides[1] - pads[1];
            ow_coords[r]      = (rem % ow) * strides[2] - pads[2];
        }
        auto * dst_mc = dst_root + mc * packed_a_stride[0];

        for (int64_t ki = 0; ki < kc_chunk; ++ki) {
            auto *        dst_blk   = reinterpret_cast<RawElem *>(dst_mc + ki * packed_a_stride[1]);
            const int64_t k_off     = ki * kb_i;
            const int64_t k_valid   = std::min<int64_t>(kb_i, k_count - k_off);
            const int64_t k_abs     = k_begin + k_off;
            const int64_t tap0      = k_abs / icg;
            const int64_t c0        = k_abs % icg;
            const bool    single_kb = !empty_in && k_valid == kb_i && (c0 + kb_i <= icg);

            if (single_kb) {
                const int64_t kdi   = tap0 / khw;
                const int64_t rem   = tap0 % khw;
                const int64_t khi   = rem / kw;
                const int64_t kwi   = rem % kw;
                const int64_t dd_kd = kdi * dilations[0];
                const int64_t dh_kh = khi * dilations[1];
                const int64_t dw_kw = kwi * dilations[2];
                const int64_t c_off = c0 * static_cast<int64_t>(elem_bytes);
                for (int64_t r = 0; r < panel_rows; ++r) {
                    const int64_t id_i = od_coords[r] + dd_kd;
                    const int64_t ih_i = oh_coords[r] + dh_kh;
                    const int64_t iw_i = ow_coords[r] + dw_kw;
                    RawElem *     out  = dst_blk + r * kb_i;
                    if (kdi < kd && id_i >= 0 && id_i < id && ih_i >= 0 && ih_i < ih && iw_i >= 0 && iw_i < iw) {
                        std::memcpy(out, im_bytes + id_i * id_stride + ih_i * ih_stride + iw_i * iw_stride + c_off,
                                    static_cast<size_t>(kb_i) * elem_bytes);
                    } else {
                        std::fill_n(out, kb_i, pad_val);
                    }
                }
            } else {
                for (int64_t r = 0; r < panel_rows; ++r) {
                    RawElem * out     = dst_blk + r * kb_i;
                    int64_t   kk_done = 0;
                    if (!empty_in) {
                        while (kk_done < k_valid) {
                            const int64_t k_cur = k_abs + kk_done;
                            const int64_t tap   = k_cur / icg;
                            const int64_t c     = k_cur % icg;
                            const int64_t run   = std::min<int64_t>(k_valid - kk_done, icg - c);
                            const int64_t kdi   = tap / khw;
                            const int64_t rem   = tap % khw;
                            const int64_t khi   = rem / kw;
                            const int64_t kwi   = rem % kw;
                            const int64_t id_i  = od_coords[r] + kdi * dilations[0];
                            const int64_t ih_i  = oh_coords[r] + khi * dilations[1];
                            const int64_t iw_i  = ow_coords[r] + kwi * dilations[2];
                            if (kdi < kd && id_i >= 0 && id_i < id && ih_i >= 0 && ih_i < ih && iw_i >= 0 &&
                                iw_i < iw) {
                                std::memcpy(out + kk_done,
                                            im_bytes + id_i * id_stride + ih_i * ih_stride + iw_i * iw_stride +
                                                c * static_cast<int64_t>(elem_bytes),
                                            static_cast<size_t>(run) * elem_bytes);
                            } else {
                                std::fill_n(out + kk_done, run, pad_val);
                            }
                            kk_done += run;
                        }
                    }
                    if (kk_done < kb_i) {
                        std::fill_n(out + kk_done, kb_i - kk_done, pad_val);
                    }
                }
            }
            if (panel_rows < mb_i) {
                std::fill_n(dst_blk + panel_rows * kb_i, (mb_i - panel_rows) * kb_i, pad_val);
            }
        }
    }
}

// Explicit template instantiations for scalar reference kernels.
#define INSTANTIATE_SCALAR_MMT4D_KCHUNK(T, ACC_T, MB, NB, KB, RHS_KIND)                                              \
    template void spe_mmt4d_kchunk_acc<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, RHS_KIND<NB, KB>>,       \
                                       PackedPtr<ACC_T, Tile2D<MB, NB>>>(                                            \
        ConstPackedPtr<T, Tile2D<MB, KB>>, std::array<int64_t, 2>, ConstPackedPtr<T, RHS_KIND<NB, KB>>,              \
        std::array<int64_t, 2>, PackedPtr<ACC_T, Tile2D<MB, NB>>, std::array<int64_t, 2>, int64_t, int64_t, int64_t, \
        bool);

INSTANTIATE_SCALAR_MMT4D_KCHUNK(float, float, 4, 16, 8, Tile2D_T)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(float, float, 8, 16, 8, Tile2D_T)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(float, float, 8, 32, 8, Tile2D_T)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(float, float, 16, 32, 8, Tile2D)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(_spe_fp16_, float, 4, 16, 8, Tile2D_T)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(_spe_fp16_, float, 8, 16, 8, Tile2D_T)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(_spe_fp16_, float, 16, 32, 8, Tile2D)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(int8_t, int32_t, 8, 8, 8, Tile2D)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(int8_t, int32_t, 8, 16, 8, Tile2D)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(int8_t, int32_t, 16, 8, 8, Tile2D)
INSTANTIATE_SCALAR_MMT4D_KCHUNK(int8_t, int32_t, 16, 32, 16, Tile2D)
#undef INSTANTIATE_SCALAR_MMT4D_KCHUNK

#define INSTANTIATE_SCALAR_DIRECT_KCHUNK(T, ACC_T, MB, NB, KB, KH, KW)                                               \
    template void spe_direct_conv2d_kchunk_acc<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D<NB, KB>>, \
                                               PackedPtr<ACC_T, Tile2D<MB, NB>>, KH, KW, 1, 1>(                      \
        ConstPackedPtr<T, Tile2D<MB, KB>>, std::array<int64_t, 3>, ConstPackedPtr<T, Tile2D<NB, KB>>,                \
        std::array<int64_t, 4>, PackedPtr<ACC_T, Tile2D<MB, NB>>, std::array<int64_t, 3>, int64_t, int64_t, int64_t, \
        int64_t, bool);

INSTANTIATE_SCALAR_DIRECT_KCHUNK(_spe_fp16_, float, 16, 32, 8, 3, 3)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 16, 32, 16, 3, 3)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 8, 16, 8, 3, 3)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 16, 32, 16, 1, 3)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 16, 32, 16, 1, 5)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 16, 32, 16, 1, 7)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 16, 32, 16, 1, 11)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 8, 16, 8, 1, 3)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 8, 16, 8, 1, 5)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 8, 16, 8, 1, 7)
INSTANTIATE_SCALAR_DIRECT_KCHUNK(int8_t, int32_t, 8, 16, 8, 1, 11)
#undef INSTANTIATE_SCALAR_DIRECT_KCHUNK

#define INSTANTIATE_SCALAR_FINALIZE(ACC_T, OUT_T, MB, NB, EP)                                               \
    template void                                                                                           \
    spe_dense_epilogue_finalize<ConstPackedPtr<ACC_T, Tile2D<MB, NB>>, PackedPtr<OUT_T, Tile2D<1, 1>>, EP>( \
        ConstPackedPtr<ACC_T, Tile2D<MB, NB>>, std::array<int64_t, 2>, int64_t, int64_t,                    \
        ConstPackedPtr<OUT_T, Tile2D<1, 1>>, std::array<int64_t, 2>, PackedPtr<OUT_T, Tile2D<1, 1>>,        \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, const void *);

#define INSTANTIATE_SCALAR_FLOAT_FINALIZES(OUT_T, MB, NB)                     \
    INSTANTIATE_SCALAR_FINALIZE(float, OUT_T, MB, NB, EPILOGUE_TYPE_NONE)     \
    INSTANTIATE_SCALAR_FINALIZE(float, OUT_T, MB, NB, EPILOGUE_TYPE_ADD_BIAS) \
    INSTANTIATE_SCALAR_FINALIZE(float, OUT_T, MB, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)

INSTANTIATE_SCALAR_FLOAT_FINALIZES(float, 4, 16)
INSTANTIATE_SCALAR_FLOAT_FINALIZES(float, 8, 16)
INSTANTIATE_SCALAR_FLOAT_FINALIZES(float, 8, 32)
INSTANTIATE_SCALAR_FLOAT_FINALIZES(float, 16, 32)
INSTANTIATE_SCALAR_FLOAT_FINALIZES(_spe_fp16_, 4, 16)
INSTANTIATE_SCALAR_FLOAT_FINALIZES(_spe_fp16_, 8, 16)
INSTANTIATE_SCALAR_FLOAT_FINALIZES(_spe_fp16_, 16, 32)
INSTANTIATE_SCALAR_FINALIZE(float, _spe_fp16_, 16, 32, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP)

#define INSTANTIATE_SCALAR_QUANT_FINALIZES(MB, NB)                                                         \
    INSTANTIATE_SCALAR_FINALIZE(int32_t, int8_t, MB, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)        \
    INSTANTIATE_SCALAR_FINALIZE(int32_t, int8_t, MB, NB, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT)     \
    INSTANTIATE_SCALAR_FINALIZE(int32_t, float, MB, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)         \
    INSTANTIATE_SCALAR_FINALIZE(int32_t, float, MB, NB, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT)      \
    INSTANTIATE_SCALAR_FINALIZE(int32_t, _spe_fp16_, MB, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)    \
    INSTANTIATE_SCALAR_FINALIZE(int32_t, _spe_fp16_, MB, NB, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT) \
    INSTANTIATE_SCALAR_FINALIZE(int32_t, int32_t, MB, NB, EPILOGUE_TYPE_NONE)

INSTANTIATE_SCALAR_QUANT_FINALIZES(8, 8)
INSTANTIATE_SCALAR_QUANT_FINALIZES(8, 16)
INSTANTIATE_SCALAR_QUANT_FINALIZES(16, 8)
INSTANTIATE_SCALAR_QUANT_FINALIZES(16, 32)
#undef INSTANTIATE_SCALAR_QUANT_FINALIZES
#undef INSTANTIATE_SCALAR_FLOAT_FINALIZES
#undef INSTANTIATE_SCALAR_FINALIZE

#define INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(BYTES, MB, KB)                                                     \
    template void spe_im2col_pack_kslice_2d<ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>,          \
                                            PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>>(            \
        ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>, std::array<int64_t, 2>,                      \
        PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, int64_t, int64_t, int64_t, const void *);

INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(4, 4, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(4, 8, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(4, 16, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(2, 4, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(2, 8, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(2, 16, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(1, 8, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(1, 16, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE(1, 16, 16)
#undef INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE

#define INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(BYTES, MB, KB)                                                  \
    template void spe_im2col_pack_kslice_3d<ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>,          \
                                            PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>>(            \
        ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>, std::array<int64_t, 3>,                      \
        PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>, std::array<int64_t, 2>, std::array<int64_t, 3>, \
        std::array<int64_t, 3>, int64_t, int64_t, std::array<int64_t, 3>, std::array<int64_t, 3>,                \
        std::array<int64_t, 3>, std::array<int64_t, 3>, int64_t, int64_t, int64_t, const void *);

INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(4, 4, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(4, 8, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(4, 16, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(2, 4, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(2, 8, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(2, 16, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(1, 8, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(1, 16, 8)
INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D(1, 16, 16)
#undef INSTANTIATE_SCALAR_IM2COL_PACK_KSLICE_3D

}  // namespace mlir::speir::spekernel_ext::scalar
