// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Scalar reference micro-kernels for TCM-resident strip-mined FP16
// FlashAttention: online softmax (with optional fused FP16 qk_scale), per-row
// FP32 accumulator rescale, FP32 -> FP16 normalized finalize, typed V pack, and
// fused rescale + PV accumulation.

#include "spe_kernel_ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace mlir::speir::spekernel_ext::scalar {

bool spe_flash_online_softmax_f16(void *  scores_io,
                                  int64_t rows,
                                  int64_t valid_cols,
                                  int64_t cols_pad,
                                  int64_t cols_stride,
                                  float * m_io,
                                  float * l_io,
                                  float * alpha_out,
                                  bool    first_block,
                                  float   qk_scale) {
    if (rows <= 0 || valid_cols <= 0) {
        return false;
    }
    const int64_t    pad_end      = std::min(cols_stride, std::max(valid_cols, cols_pad));
    auto *           scores       = static_cast<_spe_fp16_ *>(scores_io);
    bool             need_rescale = false;
    const float      neg_inf      = -std::numeric_limits<float>::infinity();
    const float      qnan         = std::numeric_limits<float>::quiet_NaN();
    const _spe_fp16_ scale_h      = static_cast<_spe_fp16_>(qk_scale);
    const bool       do_scale     = (scale_h != static_cast<_spe_fp16_>(1.0f));

    for (int64_t r = 0; r < rows; ++r) {
        auto * row     = scores + r * cols_stride;
        float  row_max = neg_inf;
        bool   any_nan = false;
        for (int64_t c = 0; c < valid_cols; ++c) {
            const _spe_fp16_ s_h =
                do_scale ? static_cast<_spe_fp16_>(static_cast<float>(row[c]) * static_cast<float>(scale_h)) : row[c];
            const float val = static_cast<float>(s_h);
            if (std::isnan(val)) {
                any_nan = true;
            } else if (val > row_max) {
                row_max = val;
            }
        }
        if (any_nan) {
            row_max = qnan;
        }

        float m_new = row_max;
        float alpha = 0.0f;
        if (!first_block) {
            const float m_old = m_io[r];
            if (std::isnan(m_old) || std::isnan(row_max)) {
                m_new = qnan;
                alpha = qnan;
            } else {
                m_new = std::max(m_old, row_max);
                if (m_new == m_old) {
                    alpha = 1.0f;
                } else {
                    alpha = std::exp(m_old - m_new);
                }
            }
        }

        float row_sum = 0.0f;
        if (m_new == neg_inf) {
            for (int64_t c = 0; c < pad_end; ++c) {
                row[c] = static_cast<_spe_fp16_>(0.0f);
            }
        } else {
            for (int64_t c = 0; c < valid_cols; ++c) {
                const _spe_fp16_ s_h =
                    do_scale ? static_cast<_spe_fp16_>(static_cast<float>(row[c]) * static_cast<float>(scale_h)) :
                               row[c];
                const float p = std::exp(static_cast<float>(s_h) - m_new);
                row_sum += p;
                row[c] = static_cast<_spe_fp16_>(p);
            }
            for (int64_t c = valid_cols; c < pad_end; ++c) {
                row[c] = static_cast<_spe_fp16_>(0.0f);
            }
        }

        m_io[r]      = m_new;
        l_io[r]      = first_block ? row_sum : (alpha * l_io[r] + row_sum);
        alpha_out[r] = alpha;
        if (!first_block && alpha != 1.0f) {
            need_rescale = true;
        }
    }
    return need_rescale;
}

template <typename AccTile>
void spe_flash_acc_rescale_f32(void * acc, int64_t rows, int64_t n_tiles, const float * alpha) {
    if (rows <= 0 || n_tiles <= 0) {
        return;
    }
    constexpr int64_t kTileR     = static_cast<int64_t>(AccTile::tile_r);
    constexpr int64_t kTileC     = static_cast<int64_t>(AccTile::tile_c);
    constexpr int64_t kTileElems = static_cast<int64_t>(AccTile::tile_elems);
    const int64_t     valid_rows = std::min<int64_t>(rows, kTileR);
    auto *            acc_f32    = static_cast<float *>(acc);

    for (int64_t t = 0; t < n_tiles; ++t) {
        float * tile = acc_f32 + t * kTileElems;
        for (int64_t r = 0; r < valid_rows; ++r) {
            const float a = alpha[r];
            if (a == 1.0f) {
                continue;
            }
            for (int64_t c = 0; c < kTileC; ++c) {
                tile[AccTile::logical_offset(static_cast<size_t>(r), static_cast<size_t>(c))] *= a;
            }
        }
    }
}

template <typename AccTile>
void spe_flash_acc_finalize_f16(const void *  acc,
                                void *        dst,
                                int64_t       dst_row_stride_bytes,
                                int64_t       rows,
                                int64_t       dv,
                                int64_t       n_tiles,
                                const float * l) {
    if (rows <= 0 || dv <= 0 || n_tiles <= 0) {
        return;
    }
    constexpr int64_t kTileR     = static_cast<int64_t>(AccTile::tile_r);
    constexpr int64_t kTileC     = static_cast<int64_t>(AccTile::tile_c);
    constexpr int64_t kTileElems = static_cast<int64_t>(AccTile::tile_elems);
    const int64_t     valid_rows = std::min<int64_t>(rows, kTileR);
    const auto *      acc_f32    = static_cast<const float *>(acc);
    auto *            dst_bytes  = static_cast<uint8_t *>(dst);

    for (int64_t r = 0; r < valid_rows; ++r) {
        const float inv_l   = 1.0f / l[r];
        auto *      out_row = reinterpret_cast<_spe_fp16_ *>(dst_bytes + r * dst_row_stride_bytes);
        for (int64_t t = 0; t < n_tiles; ++t) {
            const int64_t col_base = t * kTileC;
            if (col_base >= dv) {
                break;
            }
            const int64_t valid_c = std::min<int64_t>(kTileC, dv - col_base);
            const float * tile    = acc_f32 + t * kTileElems;
            for (int64_t c = 0; c < valid_c; ++c) {
                const float val       = tile[AccTile::logical_offset(static_cast<size_t>(r), static_cast<size_t>(c))];
                out_row[col_base + c] = static_cast<_spe_fp16_>(val * inv_l);
            }
        }
    }
}

void spe_flash_pack_v_f16(ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>         src,
                          std::array<int64_t, 2>                           src_stride,
                          PackedPtr<_spe_fp16_, Tile2D_T<8, 32>, ColMajor> dst,
                          std::array<int64_t, 2>                           dst_stride,
                          int64_t                                          rows,
                          int64_t                                          cols) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const int64_t dn       = (cols + 31) / 32;
    const int64_t kc       = (rows + 7) / 8;
    const auto *  src_base = reinterpret_cast<const uint8_t *>(src.data());
    auto *        dst_base = reinterpret_cast<uint8_t *>(dst.data());

    for (int64_t nc = 0; nc < dn; ++nc) {
        auto * dst_nc = dst_base + nc * dst_stride[0];
        for (int64_t ki = 0; ki < kc; ++ki) {
            auto * tile = reinterpret_cast<_spe_fp16_ *>(dst_nc + ki * dst_stride[1]);
            for (int64_t nr = 0; nr < 32; ++nr) {
                const int64_t col = nc * 32 + nr;
                for (int64_t kr = 0; kr < 8; ++kr) {
                    const int64_t row = ki * 8 + kr;
                    _spe_fp16_    val = static_cast<_spe_fp16_>(0.0f);
                    if (row < rows && col < cols) {
                        std::memcpy(&val, src_base + row * src_stride[0] + col * src_stride[1], sizeof(_spe_fp16_));
                    }
                    tile[Tile2D_T<8, 32>::logical_offset(static_cast<size_t>(kr), static_cast<size_t>(nr))] = val;
                }
            }
        }
    }
}

template <typename acc_type>
void spe_flash_pv_acc(ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>> lhs,
                      std::array<int64_t, 2>                    lhs_stride,
                      ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>> rhs,
                      std::array<int64_t, 2>                    rhs_stride,
                      acc_type                                  acc,
                      std::array<int64_t, 2>                    acc_tile_stride,
                      const float *                             alpha,
                      int64_t                                   m,
                      int64_t                                   n,
                      int64_t                                   kc,
                      bool                                      init_zero,
                      bool                                      need_rescale) {
    if (m <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    using AccTile        = typename acc_type::inner_tile;
    const auto * lhs_ptr = reinterpret_cast<const uint8_t *>(lhs.data());
    const auto * rhs_ptr = reinterpret_cast<const uint8_t *>(rhs.data());
    auto *       acc_ptr = reinterpret_cast<uint8_t *>(acc.data());

    for (int64_t mi = 0, mc = 0; mi < m; mi += 16, ++mc) {
        const int64_t valid_m = std::min<int64_t>(16, m - mi);
        const auto *  lhs_mc  = lhs_ptr + mc * lhs_stride[0];
        auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
        for (int64_t ni = 0, nc = 0; ni < n; ni += 32, ++nc) {
            const int64_t valid_n  = std::min<int64_t>(32, n - ni);
            const auto *  rhs_nc   = rhs_ptr + nc * rhs_stride[0];
            auto *        tile_acc = reinterpret_cast<float *>(acc_mc + nc * acc_tile_stride[1]);
            if (init_zero) {
                std::memset(tile_acc, 0, acc_type::tile_bytes);
            } else if (need_rescale) {
                for (int64_t r = 0; r < valid_m; ++r) {
                    const float a = alpha[mi + r];
                    if (a == 1.0f) {
                        continue;
                    }
                    for (int64_t c = 0; c < 32; ++c) {
                        tile_acc[AccTile::logical_offset(static_cast<size_t>(r), static_cast<size_t>(c))] *= a;
                    }
                }
            }
            for (int64_t ki = 0; ki < kc; ++ki) {
                const auto * lhs_blk = reinterpret_cast<const _spe_fp16_ *>(lhs_mc + ki * lhs_stride[1]);
                const auto * rhs_blk = reinterpret_cast<const _spe_fp16_ *>(rhs_nc + ki * rhs_stride[1]);
                for (int64_t r = 0; r < valid_m; ++r) {
                    const _spe_fp16_ * lhs_row = lhs_blk + r * 8;
                    for (int64_t kk = 0; kk < 8; ++kk) {
                        const float a_val = static_cast<float>(lhs_row[kk]);
                        for (int64_t c = 0; c < valid_n; ++c) {
                            tile_acc[AccTile::logical_offset(static_cast<size_t>(r), static_cast<size_t>(c))] +=
                                a_val * static_cast<float>(rhs_blk[c * 8 + kk]);
                        }
                    }
                }
            }
        }
    }
}

using Ime2AccTile = TileLayout<R<2>, C<4>, R<8>, C<8>>;

template void spe_flash_acc_rescale_f32<Ime2AccTile>(void *, int64_t, int64_t, const float *);
template void spe_flash_acc_rescale_f32<Tile2D<16, 32>>(void *, int64_t, int64_t, const float *);

template void
spe_flash_acc_finalize_f16<Ime2AccTile>(const void *, void *, int64_t, int64_t, int64_t, int64_t, const float *);
template void
spe_flash_acc_finalize_f16<Tile2D<16, 32>>(const void *, void *, int64_t, int64_t, int64_t, int64_t, const float *);

template void spe_flash_pv_acc<PackedPtr<float, Ime2AccTile>>(ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                                              std::array<int64_t, 2>,
                                                              ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                                              std::array<int64_t, 2>,
                                                              PackedPtr<float, Ime2AccTile>,
                                                              std::array<int64_t, 2>,
                                                              const float *,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              bool,
                                                              bool);
template void spe_flash_pv_acc<PackedPtr<float, Tile2D<16, 32>>>(ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                                                 std::array<int64_t, 2>,
                                                                 ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                                                 std::array<int64_t, 2>,
                                                                 PackedPtr<float, Tile2D<16, 32>>,
                                                                 std::array<int64_t, 2>,
                                                                 const float *,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 bool,
                                                                 bool);

}  // namespace mlir::speir::spekernel_ext::scalar
