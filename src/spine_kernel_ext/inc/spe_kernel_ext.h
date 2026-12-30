// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Public kernel declarations and ABI types for the tile-compiler extensions.
// Shared implementation helpers live under src/. CodeGenCSpine emits the
// declarations it uses directly into generated translation units.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "spe_kernel_data_types.h"
#include "spe_kernel_func_types.h"
#include "spe_kernel_func_types_v2.h"
#include "spe_kernel_op_types.h"

namespace mlir::speir::spekernel_ext {

// A writable pack destination and its read-only consumer share the same inner order.
template <class T, size_t Rows, size_t Cols, bool Transposed = false>
using Panel = PackedPtr<T, std::conditional_t<Transposed, Tile2D_T<Rows, Cols>, Tile2D<Rows, Cols>>>;

// MV currently consumes a dense read-only vector with the same scalar type as W.
// Name the constraint so that GCC and Clang emit the same specialization symbols.
template <class V, class W>
struct MvSignature : std::enable_if<std::is_same_v<V, ConstPackedPtr<typename W::raw_elem_t, Tile2D<1, 1>>> &&
                                    std::is_const_v<typename W::elem_t>> {};

template <class W> struct MvBiasTrait {
    using type = std::conditional_t<std::is_same_v<typename W::raw_elem_t, int8_t>, float, typename W::raw_elem_t>;
};
template <class W> using MvBias = typename MvBiasTrait<W>::type;

// One NHWC image and its NHWC (dy, dx) maps. Spatial pitches are in bytes.
// The caller validates geometry and reserves [ceil(K/KB), MB, KB] for 0 < rows <= MB.
struct DeformPack2D {
    int64_t ih, iw, channels, ow;
    int64_t kh, kw, sh, sw, dh, dw, pad_top, pad_left;
    int64_t x_h_bytes, x_w_bytes, offset_h_bytes, offset_w_bytes;
};

// The reduction axis is always N. NC reduces the rows of [N,C], CN
// reduces the columns of [C,N]. Both accept (c, n) in that order and write
// c results. Offsets and strides are bytes. out_stride[0] steps results.
// Ordinary kernels use contiguous inner rows and contiguous outputs.
// Quantized kernels additionally support positive strided input and output.
// The caller positions the views and supplies positive c and n.
// Quantized kernels center the complete integer sum before one conversion.
// Floating outputs of quantized average ignore out_scale and out_zero_point.
// See declarations in scalar and rvv namespaces below.

// Softmax and LogSoftmax reduce N for each of C independent distributions.
// NC reduces rows of [N,C] and reserves C floats before its staged [N,C] tile.
// CN reduces columns of [C,N] and reuses one N-element row. RVV FP16 Softmax
// keeps one batch of row maxima after this row.
inline constexpr int64_t kSoftmaxCnRowBatch = 8;

inline int64_t SoftmaxWorkspaceElements(bool nc, int64_t c, int64_t n) {
    if (c <= 0 || n <= 0) {
        return 0;
    }
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    const int64_t     extra = nc ? 1 : kSoftmaxCnRowBatch;
    if (n > limit - extra || (nc && c > limit / (n + extra))) {
        throw std::overflow_error("Softmax workspace element count overflows int64_t");
    }
    return nc ? c * (n + extra) : n + extra;
}

// Quantized LayerNorm workspace contains three C-element FP16 segments:
// one data row reused for DQ/LN/Q, then converted gamma and beta. The returned
// FP16 element count is also safe to convert to bytes.
inline int64_t LayernormQuantizeWorkspaceElements(int64_t c) {
    if (c <= 0) {
        return 0;
    }
    constexpr int64_t segments = 3;
    if (c > std::numeric_limits<int64_t>::max() / (segments * static_cast<int64_t>(sizeof(_spe_fp16_)))) {
        throw std::overflow_error("LayerNorm workspace byte size overflows int64_t");
    }
    return segments * c;
}

// Spatial normalization callers reserve two compact-channel FP32 arrays.
// Check through byte conversion so every consumer uses the same safe bound.
inline int64_t SpatialNormWorkspaceElements(int64_t channels) {
    if (channels <= 0) {
        return 0;
    }
    if (channels > std::numeric_limits<int64_t>::max() / (2 * int64_t(sizeof(float)))) {
        throw std::overflow_error("Spatial normalization workspace byte size overflows int64_t");
    }
    return 2 * channels;
}

// Nearest rounding for spe_resize2d_nearest_nc (ONNX nearest_mode semantics;
// only the two modes the SpineGraph resize op accepts are enumerated — see
// SpineResizeOperator::Compile). Values are stable ABI: the kernel ABI
// registry renders them as `spe_resize2d_nearest_mode::*` tokens.
enum class spe_resize2d_nearest_mode : size_t {
    NEAREST_MODE_FLOOR              = 0,
    NEAREST_MODE_ROUND_PREFER_FLOOR = 1,
};

enum class spe_logical_op : int64_t {
    Not = 0,
    And = 1,
    Or  = 2,
    Xor = 3,
};

enum class spe_bitwise_op : int64_t {
    Not        = 0,
    And        = 1,
    Or         = 2,
    Xor        = 3,
    ShiftLeft  = 4,
    ShiftRight = 5,
};

// Erased runtime callable signatures (positioned pointers, byte strides).
// Internal kernels use strongly-typed PackedPtr views (e.g., Tile2D<MB, NB>
// for row-major accumulators and TileLayout<R<2>, C<4>, R<8>, C<8>> for IME2
// 16x32 v16..v31 accumulators); entry adapters construct those views without
// dropping constness.
using spe_mmt4d_kchunk_acc_fn = void (*)(const void *           lhs,
                                         std::array<int64_t, 2> lhs_stride,
                                         const void *           rhs,
                                         std::array<int64_t, 2> rhs_stride,
                                         void *                 acc,
                                         std::array<int64_t, 2> acc_tile_stride,
                                         int64_t                m,
                                         int64_t                n,
                                         int64_t                kc,
                                         bool                   init_zero);

// `feature_stride` is {h_stride, mc_stride, kc_stride} in bytes.
// `acc_tile_stride` is {h_stride, mc_stride, nc_stride} in bytes.
using spe_direct_conv2d_kchunk_acc_fn = void (*)(const void *           feature,
                                                 std::array<int64_t, 3> feature_stride,
                                                 const void *           weight,
                                                 std::array<int64_t, 4> weight_stride,
                                                 void *                 acc,
                                                 std::array<int64_t, 3> acc_tile_stride,
                                                 int64_t                h,
                                                 int64_t                w,
                                                 int64_t                n,
                                                 int64_t                kc,
                                                 bool                   init_zero);

// Reduce `split_count >= 1` tile-local accumulator buffers (spaced by
// `split_stride` bytes), apply the single-shot epilogue (optionally reading a
// residual tensor from `out_rhs` with `out_rhs_stride`, which may alias `out`
// for in-place binary add or point to an independent buffer for out-of-place),
// and store to `out`. Non-binary epilogues ignore `out_rhs` and accept nullptr.
using spe_dense_epilogue_finalize_fn = void (*)(const void *           acc_base,
                                                std::array<int64_t, 2> acc_tile_stride,
                                                int64_t                split_stride,
                                                int64_t                split_count,
                                                const void *           out_rhs,
                                                std::array<int64_t, 2> out_rhs_stride,
                                                void *                 out,
                                                std::array<int64_t, 2> out_stride,
                                                int64_t                m,
                                                int64_t                n,
                                                int64_t                m_start,
                                                int64_t                n_start,
                                                const void *           epilogue);

// Fused 2D NHWC im2col + K-slice LHS pack directly into [mc, kc_chunk, mb, kb].
// `data_im` points to the current (image, group) origin (may be null when
// `i_size[0] == 0 || i_size[1] == 0`). `i_stride_bytes` and `packed_a_stride`
// ({row_stride, block_stride}) are in bytes. `k_begin` must be a multiple of kb.
using spe_im2col_pack_kslice_2d_fn = void (*)(const void *           data_im,
                                              std::array<int64_t, 2> i_stride_bytes,
                                              void *                 packed_a,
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
                                              const void *           pad);

// Fused 3D NDHWC im2col + K-slice LHS pack directly into [mc, kc_chunk, mb, kb].
// `data_im` points to the current (volume, group) origin (may be null when any
// input spatial extent is 0). `i_stride_bytes` ({d, h, w}) and `packed_a_stride`
// ({row_stride, block_stride}) are in bytes. `k_begin` must be a multiple of kb.
using spe_im2col_pack_kslice_3d_fn = void (*)(const void *           data_im,
                                              std::array<int64_t, 3> i_stride_bytes,
                                              void *                 packed_a,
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
                                              const void *           pad);

struct spe_mmt4d_kchunk_acc_artifact {
    spe_mmt4d_kchunk_acc_fn fn{ nullptr };
    int64_t                 acc_tile_bytes{ 0 };
    std::type_index         acc_type{ typeid(void) };  // Canonical ConstPackedPtr<AccT, AccTile>
    uint8_t                 arch{ 0 };                 // Matches cinn::backends::SpeKernelArch
};

struct spe_direct_conv2d_kchunk_acc_artifact {
    spe_direct_conv2d_kchunk_acc_fn fn{ nullptr };
    int64_t                         acc_tile_bytes{ 0 };
    std::type_index                 acc_type{ typeid(void) };
    uint8_t                         arch{ 0 };
};

struct spe_dense_epilogue_finalize_artifact {
    spe_dense_epilogue_finalize_fn fn{ nullptr };
    uint8_t                        arch{ 0 };
};

struct spe_im2col_pack_kslice_2d_artifact {
    spe_im2col_pack_kslice_2d_fn fn{ nullptr };
    uint8_t                      arch{ 0 };
};

struct spe_im2col_pack_kslice_3d_artifact {
    spe_im2col_pack_kslice_3d_fn fn{ nullptr };
    uint8_t                      arch{ 0 };
};

template <typename lhs_type, typename rhs_type, typename acc_type, auto kernel>
inline void spe_mmt4d_kchunk_acc_entry(const void *           lhs,
                                       std::array<int64_t, 2> lhs_stride,
                                       const void *           rhs,
                                       std::array<int64_t, 2> rhs_stride,
                                       void *                 acc,
                                       std::array<int64_t, 2> acc_tile_stride,
                                       int64_t                m,
                                       int64_t                n,
                                       int64_t                kc,
                                       bool                   init_zero) {
    kernel(lhs_type::from_raw(lhs), lhs_stride, rhs_type::from_raw(rhs), rhs_stride, acc_type::from_raw(acc),
           acc_tile_stride, m, n, kc, init_zero);
}

template <typename feature_type, typename weight_type, typename acc_type, auto kernel>
inline void spe_direct_conv2d_kchunk_acc_entry(const void *           feature,
                                               std::array<int64_t, 3> feature_stride,
                                               const void *           weight,
                                               std::array<int64_t, 4> weight_stride,
                                               void *                 acc,
                                               std::array<int64_t, 3> acc_tile_stride,
                                               int64_t                h,
                                               int64_t                w,
                                               int64_t                n,
                                               int64_t                kc,
                                               bool                   init_zero) {
    kernel(feature_type::from_raw(feature), feature_stride, weight_type::from_raw(weight), weight_stride,
           acc_type::from_raw(acc), acc_tile_stride, h, w, n, kc, init_zero);
}

template <typename acc_type, typename out_type, auto kernel>
inline void spe_dense_epilogue_finalize_entry(const void *           acc_base,
                                              std::array<int64_t, 2> acc_tile_stride,
                                              int64_t                split_stride,
                                              int64_t                split_count,
                                              const void *           out_rhs,
                                              std::array<int64_t, 2> out_rhs_stride,
                                              void *                 out,
                                              std::array<int64_t, 2> out_stride,
                                              int64_t                m,
                                              int64_t                n,
                                              int64_t                m_start,
                                              int64_t                n_start,
                                              const void *           epilogue) {
    using out_rhs_type = spekernel::spe_mmt4d_input_t<out_type>;
    kernel(acc_type::from_raw(acc_base), acc_tile_stride, split_stride, split_count, out_rhs_type::from_raw(out_rhs),
           out_rhs_stride, out_type::from_raw(out), out_stride, m, n, m_start, n_start, epilogue);
}

template <typename in_type, typename out_type, auto kernel>
inline void spe_im2col_pack_kslice_2d_entry(const void *           data_im,
                                            std::array<int64_t, 2> i_stride_bytes,
                                            void *                 packed_a,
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
                                            const void *           pad) {
    kernel(in_type::from_raw(data_im), i_stride_bytes, out_type::from_raw(packed_a), packed_a_stride, i_size, o_size,
           m_start, m_count, kh, kw, sh, sw, dh, dw, pad_t, pad_l, icg, k_begin, k_count, pad);
}

template <typename in_type, typename out_type, auto kernel>
inline void spe_im2col_pack_kslice_3d_entry(const void *           data_im,
                                            std::array<int64_t, 3> i_stride_bytes,
                                            void *                 packed_a,
                                            std::array<int64_t, 2> packed_a_stride,
                                            std::array<int64_t, 3> i_size,
                                            std::array<int64_t, 3> o_size,
                                            int64_t                m_start,
                                            int64_t                m_count,
                                            std::array<int64_t, 3> kshape,
                                            std::array<int64_t, 3> strides,
                                            std::array<int64_t, 3> dilations,
                                            std::array<int64_t, 3> pads,
                                            int64_t                icg,
                                            int64_t                k_begin,
                                            int64_t                k_count,
                                            const void *           pad) {
    kernel(in_type::from_raw(data_im), i_stride_bytes, out_type::from_raw(packed_a), packed_a_stride, i_size, o_size,
           m_start, m_count, kshape, strides, dilations, pads, icg, k_begin, k_count, pad);
}

// Runtime artifact getters keyed by canonical PackedPtr view types.
spe_mmt4d_kchunk_acc_artifact get_spe_mmt4d_kchunk_acc_function(uint64_t arch, std::type_index operands);

template <typename lhs_type, typename rhs_type>
inline spe_mmt4d_kchunk_acc_artifact get_spe_mmt4d_kchunk_acc_function(uint64_t arch) {
    return get_spe_mmt4d_kchunk_acc_function(
        arch, typeid(std::tuple<spekernel::spe_mmt4d_input_t<lhs_type>, spekernel::spe_mmt4d_input_t<rhs_type>>));
}

spe_direct_conv2d_kchunk_acc_artifact get_spe_direct_conv2d_kchunk_acc_function(uint64_t                   arch,
                                                                                std::type_index            operands,
                                                                                const std::array<int, 2> & kernel_shape,
                                                                                const std::array<int, 2> & strides);

template <typename feature_type, typename weight_type, int kh, int kw, int sh, int sw>
inline spe_direct_conv2d_kchunk_acc_artifact get_spe_direct_conv2d_kchunk_acc_function(uint64_t arch) {
    return get_spe_direct_conv2d_kchunk_acc_function(
        arch, typeid(std::tuple<spekernel::spe_mmt4d_input_t<feature_type>, spekernel::spe_mmt4d_input_t<weight_type>>),
        { kh, kw }, { sh, sw });
}

spe_dense_epilogue_finalize_artifact get_spe_dense_epilogue_finalize_function(uint64_t        arch,
                                                                              std::type_index acc_type,
                                                                              std::type_index out_type,
                                                                              size_t          epilogue);

template <typename acc_type, typename out_type>
inline spe_dense_epilogue_finalize_artifact get_spe_dense_epilogue_finalize_function(uint64_t arch, size_t epilogue) {
    return get_spe_dense_epilogue_finalize_function(arch, typeid(spekernel::spe_mmt4d_input_t<acc_type>),
                                                    typeid(spekernel::spe_mmt4d_output_t<out_type>), epilogue);
}

spe_im2col_pack_kslice_2d_artifact get_spe_im2col_pack_kslice_2d_function(uint64_t arch, std::type_index layout);

template <typename in_type, typename out_type>
inline spe_im2col_pack_kslice_2d_artifact get_spe_im2col_pack_kslice_2d_function(uint64_t arch) {
    if constexpr (spekernel::is_dense_pack_input<in_type, out_type>) {
        return get_spe_im2col_pack_kslice_2d_function(arch, typeid(spekernel::spe_pack_storage_t<out_type>));
    }
    return {};
}

spe_im2col_pack_kslice_3d_artifact get_spe_im2col_pack_kslice_3d_function(uint64_t arch, std::type_index layout);

// Fused bit-exact non-interleaved RotaryEmbedding row kernel (no FMA
// contraction; matches staged MUL then ADD/SUB rounding).
using spe_rotary_non_interleaved_fn = void (*)(const void * src,
                                               const void * cos_ptr,
                                               const void * sin_ptr,
                                               void *       dst,
                                               int64_t      rows,
                                               int64_t      src_row_stride_bytes,
                                               int64_t      dst_row_stride_bytes,
                                               int64_t      cos_row_stride_bytes,
                                               int64_t      sin_row_stride_bytes,
                                               int64_t      half,
                                               int64_t      tail_bytes);

spe_rotary_non_interleaved_fn get_spe_rotary_non_interleaved_function(uint64_t arch, std::type_index dtype);

template <typename in_type, typename out_type>
inline spe_im2col_pack_kslice_3d_artifact get_spe_im2col_pack_kslice_3d_function(uint64_t arch) {
    if constexpr (spekernel::is_dense_pack_input<in_type, out_type>) {
        return get_spe_im2col_pack_kslice_3d_function(arch, typeid(spekernel::spe_pack_storage_t<out_type>));
    }
    return {};
}

// FlashAttention micro-kernels for TCM-resident strip-mined FP16 SDPA.
// Online softmax optionally multiplies scores by FP16(qk_scale) before max and
// exp, overwrites [0, valid_cols) of each row in-place with unnormalized
// p_tilde = FP16(exp(score - m_new)), and zeroes [valid_cols, cols_pad).
// Returns true iff !first_block and any alpha_out[r] != 1.0f.
using spe_flash_online_softmax_f16_fn = bool (*)(void *  scores_io,
                                                 int64_t rows,
                                                 int64_t valid_cols,
                                                 int64_t cols_pad,
                                                 int64_t cols_stride,
                                                 float * m_io,
                                                 float * l_io,
                                                 float * alpha_out,
                                                 bool    first_block,
                                                 float   qk_scale);

// In-place per-row FP32 rescale of one 16 x (n_tiles * 32) accumulator strip.
using spe_flash_acc_rescale_f32_fn = void (*)(void * acc, int64_t rows, int64_t n_tiles, const float * alpha);

// Unpack one rows x dv (1 <= rows <= 16) strip from n_tiles contiguous 2048 B
// FP32 accumulator tiles, divide logical row r by l[r] in FP32, narrow to FP16,
// and write valid [0, dv) columns to dst with byte row stride dst_row_stride_bytes.
using spe_flash_acc_finalize_f16_fn = void (*)(const void *  acc,
                                               void *        dst,
                                               int64_t       dst_row_stride_bytes,
                                               int64_t       rows,
                                               int64_t       dv,
                                               int64_t       n_tiles,
                                               const float * l);

// Pack [rows, cols] FP16 value matrix into [ceil(cols/32), ceil(rows/8), 32, 8]
// (Tile2D_T<8, 32>, ColMajor) with zero padding for tail rows and columns.
using spe_flash_pack_v_f16_fn = void (*)(const void *           src,
                                         std::array<int64_t, 2> src_stride,
                                         void *                 dst,
                                         std::array<int64_t, 2> dst_stride,
                                         int64_t                rows,
                                         int64_t                cols);

// Fused per-row FP32 accumulator rescale + PV K-chunk accumulation across
// arbitrary m >= 1 (16x32 micro-tiles). When init_zero is true, alpha and
// need_rescale are ignored and accumulators start at zero.
using spe_flash_pv_acc_fn = void (*)(const void *           lhs,
                                     std::array<int64_t, 2> lhs_stride,
                                     const void *           rhs,
                                     std::array<int64_t, 2> rhs_stride,
                                     void *                 acc,
                                     std::array<int64_t, 2> acc_tile_stride,
                                     const float *          alpha,
                                     int64_t                m,
                                     int64_t                n,
                                     int64_t                kc,
                                     bool                   init_zero,
                                     bool                   need_rescale);

struct spe_flash_online_softmax_f16_artifact {
    spe_flash_online_softmax_f16_fn fn{ nullptr };
    uint8_t                         arch{ 0 };
};

struct spe_flash_acc_rescale_f32_artifact {
    spe_flash_acc_rescale_f32_fn fn{ nullptr };
    uint8_t                      arch{ 0 };
};

struct spe_flash_acc_finalize_f16_artifact {
    spe_flash_acc_finalize_f16_fn fn{ nullptr };
    uint8_t                       arch{ 0 };
};

struct spe_flash_pack_v_f16_artifact {
    spe_flash_pack_v_f16_fn fn{ nullptr };
    uint8_t                 arch{ 0 };
};

struct spe_flash_pv_acc_artifact {
    spe_flash_pv_acc_fn fn{ nullptr };
    int64_t             acc_tile_bytes{ 0 };
    std::type_index     acc_type{ typeid(void) };
    uint8_t             arch{ 0 };
};

template <auto kernel>
inline void spe_flash_pack_v_f16_entry(const void *           src,
                                       std::array<int64_t, 2> src_stride,
                                       void *                 dst,
                                       std::array<int64_t, 2> dst_stride,
                                       int64_t                rows,
                                       int64_t                cols) {
    kernel(ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>::from_raw(src), src_stride,
           PackedPtr<_spe_fp16_, Tile2D_T<8, 32>, ColMajor>::from_raw(dst), dst_stride, rows, cols);
}

template <typename acc_type, auto kernel>
inline void spe_flash_pv_acc_entry(const void *           lhs,
                                   std::array<int64_t, 2> lhs_stride,
                                   const void *           rhs,
                                   std::array<int64_t, 2> rhs_stride,
                                   void *                 acc,
                                   std::array<int64_t, 2> acc_tile_stride,
                                   const float *          alpha,
                                   int64_t                m,
                                   int64_t                n,
                                   int64_t                kc,
                                   bool                   init_zero,
                                   bool                   need_rescale) {
    kernel(ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>::from_raw(lhs), lhs_stride,
           ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>::from_raw(rhs), rhs_stride, acc_type::from_raw(acc),
           acc_tile_stride, alpha, m, n, kc, init_zero, need_rescale);
}

spe_flash_online_softmax_f16_artifact get_spe_flash_online_softmax_f16_function(uint64_t arch);
spe_flash_acc_rescale_f32_artifact    get_spe_flash_acc_rescale_f32_function(uint64_t arch, std::type_index acc_type);
spe_flash_acc_finalize_f16_artifact   get_spe_flash_acc_finalize_f16_function(uint64_t arch, std::type_index acc_type);
spe_flash_pack_v_f16_artifact         get_spe_flash_pack_v_f16_function(uint64_t arch);
spe_flash_pv_acc_artifact             get_spe_flash_pv_acc_function(uint64_t arch, std::type_index acc_type);

}  // namespace mlir::speir::spekernel_ext

namespace mlir::speir::spekernel_ext::scalar {

template <class Dst>
void spe_deform_im2col_pack_2d(const typename Dst::raw_elem_t * image,
                               const typename Dst::raw_elem_t * offsets,
                               const DeformPack2D &             geometry,
                               int64_t                          first_pixel,
                               int64_t                          rows,
                               Dst                              dst);

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n);
template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n);
template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_quantize_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                            int64_t c,
                            int64_t n,
                            float   in_scale,
                            int32_t in_zero_point,
                            float   out_scale,
                            int32_t out_zero_point);
template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_quantize_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                            int64_t c,
                            int64_t n,
                            float   in_scale,
                            int32_t in_zero_point,
                            float   out_scale,
                            int32_t out_zero_point);

// Rank-independent compact valid-tap pooling. Counts are elements; every
// active tap addresses `channels` contiguous elements. Padding is omitted.
// No alias, scratch or retained storage. Empty tap tables may be null.
template <typename T>
void spe_poolnd_max_nc(const T * const * input_taps, T * output, int64_t valid_taps, int64_t channels);
template <typename T>
void spe_poolnd_avg_nc(const T * const * input_taps, T * output, int64_t valid_taps, int64_t channels, int64_t divisor);
template <typename T>
void spe_poolnd_avg_quantize_nc(const T * const * input_taps,
                                T *               output,
                                int64_t           valid_taps,
                                int64_t           channels,
                                int64_t           divisor,
                                float             input_scale,
                                int32_t           input_zero_point,
                                float             output_scale,
                                int32_t           output_zero_point);

// Rank-independent output stripe; signed strides are elements, not bytes.
// Index is int32_t/int64_t; element_bytes is 1/2/4/8. Caller proves all
// address arithmetic and reachable spans, with output disjoint from inputs.
// Zero count touches nothing. Invalid geometry/index throws; earlier lanes
// may already have been written. See the OKF Gather contract.
template <size_t element_bytes, typename Index>
void spe_gather(const void * data,
                const void * indices,
                void *       output,
                int64_t      axis_extent,
                int64_t      axis_stride,
                int64_t      data_step,
                int64_t      index_step,
                int64_t      output_step,
                int64_t      count);

// Select opaque 1/2/4/8-byte elements using a byte mask. Each broadcast flag
// fixes that input at element zero. Other inputs and output are contiguous.
// Caller proves the ranges and natural alignment. Output may alias an input
// at the same element positions. Nonpositive count accesses no buffers.
template <size_t ElementBytes>
void spe_where_1d(const uint8_t * condition,
                  const void *    x,
                  const void *    y,
                  void *          output,
                  int64_t         count,
                  bool            condition_broadcast,
                  bool            x_broadcast,
                  bool            y_broadcast);

// Offsets and both strides are bytes. Input and output have independent
// row pitches and contiguous inner axes. NC reduces rows, CN reduces columns.
// Non-null workspace holds SoftmaxWorkspaceElements(nc, c, n) float-aligned
// floats, disjoint from input/output. Empty geometry touches no buffer.
template <typename T>
void spe_log_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                        int64_t c,
                        int64_t n,
                        void *  workspace);
template <typename T>
void spe_log_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                        int64_t c,
                        int64_t n,
                        void *  workspace);
template <typename T>
void spe_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                    int64_t c,
                    int64_t n,
                    void *  workspace);
template <typename T>
void spe_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                    int64_t c,
                    int64_t n,
                    void *  workspace);

// Pointwise 2D views: byte offsets/row pitches, contiguous columns.
// Nonempty geometry and alias obligations are documented in pointwise_2d.md.
template <typename in_type, typename out_type, spekernel::spe_unary_op op>
void spe_unary_2d(void *  in,
                  int64_t in_offset,
                  int64_t in_stride,
                  void *  out,
                  int64_t out_offset,
                  int64_t out_stride,
                  int64_t x0,
                  int64_t x1,
                  void *  config);

template <typename in_type, typename out_type, spekernel::spe_unary_op op>
void spe_unary_2d_quantize(void *  in,
                           int64_t in_offset,
                           int64_t in_stride,
                           void *  out,
                           int64_t out_offset,
                           int64_t out_stride,
                           int64_t x0,
                           int64_t x1,
                           void *  config,
                           float   in_scale,
                           int32_t in_zero_point,
                           float   out_scale,
                           int32_t out_zero_point);

template <typename lhs_type, typename rhs_type, typename out_type, spekernel::spe_binary_op op>
void spe_binary_2d(void *  lhs,
                   int64_t lhs_offset,
                   int64_t lhs_stride,
                   void *  rhs,
                   int64_t rhs_offset,
                   int64_t rhs_stride,
                   void *  out,
                   int64_t out_offset,
                   int64_t out_stride,
                   int64_t x0,
                   int64_t x1,
                   int64_t x2,
                   int64_t x3);

template <typename lhs_type, typename rhs_type, typename out_type, spekernel::spe_binary_op op>
void spe_binary_2d_quantize(void *  lhs,
                            int64_t lhs_offset,
                            int64_t lhs_stride,
                            void *  rhs,
                            int64_t rhs_offset,
                            int64_t rhs_stride,
                            void *  out,
                            int64_t out_offset,
                            int64_t out_stride,
                            int64_t x0,
                            int64_t x1,
                            int64_t x2,
                            int64_t x3,
                            float   lhs_scale,
                            int32_t lhs_zero_point,
                            float   rhs_scale,
                            int32_t rhs_zero_point,
                            float   out_scale,
                            int32_t out_zero_point);

template <typename in_type, typename out_type>
void spe_cast_2d(void *  in,
                 int64_t in_offset,
                 int64_t in_stride,
                 void *  out,
                 int64_t out_offset,
                 int64_t out_stride,
                 int64_t x0,
                 int64_t x1);

template <typename T>
void spe_clip_2d(void *  in,
                 int64_t in_offset,
                 int64_t in_stride,
                 void *  out,
                 int64_t out_offset,
                 int64_t out_stride,
                 int64_t x0,
                 int64_t x1,
                 T       minimum,
                 T       maximum);

template <spe_logical_op op>
void spe_logical_unary_2d(void *  in,
                          int64_t in_offset,
                          int64_t in_stride,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_stride,
                          int64_t x0,
                          int64_t x1);

template <spe_logical_op op>
void spe_logical_binary_2d(void *  lhs,
                           int64_t lhs_offset,
                           int64_t lhs_stride,
                           void *  rhs,
                           int64_t rhs_offset,
                           int64_t rhs_stride,
                           void *  out,
                           int64_t out_offset,
                           int64_t out_stride,
                           int64_t x0,
                           int64_t x1,
                           int64_t x2,
                           int64_t x3);

template <typename T, spe_bitwise_op op>
void spe_bitwise_unary_2d(void *  in,
                          int64_t in_offset,
                          int64_t in_stride,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_stride,
                          int64_t x0,
                          int64_t x1);

template <typename T, spe_bitwise_op op>
void spe_bitwise_binary_2d(void *  lhs,
                           int64_t lhs_offset,
                           int64_t lhs_stride,
                           void *  rhs,
                           int64_t rhs_offset,
                           int64_t rhs_stride,
                           void *  out,
                           int64_t out_offset,
                           int64_t out_stride,
                           int64_t x0,
                           int64_t x1,
                           int64_t x2,
                           int64_t x3);

// Pointwise N-ary 2D views: byte offsets/row pitches, contiguous columns.
// Each input k in [0, num_inputs) broadcasts (in_rows[k], in_cols[k]) to
// (out_rows, out_cols). Sum/Mean support float/_spe_fp16_ (FP32 accumulation);
// Max/Min support float/_spe_fp16_ (PropagateNaN) and 8 integer types.
template <typename T, spekernel::spe_nary_op op>
void spe_nary_2d(const void * const * inputs,
                 const int64_t *      in_offsets,
                 const int64_t *      in_strides,
                 const int64_t *      in_rows,
                 const int64_t *      in_cols,
                 int64_t              num_inputs,
                 void *               out,
                 int64_t              out_offset,
                 int64_t              out_stride,
                 int64_t              out_rows,
                 int64_t              out_cols);

template <typename in_type, typename out_type>
void spe_quantize_2d(void *  in,
                     int64_t in_offset,
                     int64_t in_stride,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_stride,
                     int64_t x0,
                     int64_t x1,
                     float   out_scale,
                     int32_t out_zero_point);

// Explicit ONNX division precision; the two-type overload retains its ABI.
// division_type is float or _spe_fp16_, independent of input storage.
template <typename in_type, typename out_type, typename division_type>
void spe_quantize_2d(void *  in,
                     int64_t in_offset,
                     int64_t in_stride,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_stride,
                     int64_t x0,
                     int64_t x1,
                     float   out_scale,
                     int32_t out_zero_point);

template <typename in_type, typename out_type>
void spe_dequantize_2d(void *  in,
                       int64_t in_offset,
                       int64_t in_stride,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_stride,
                       int64_t x0,
                       int64_t x1,
                       float   in_scale,
                       int32_t in_zero_point);

template <typename in_type, typename out_type>
void spe_requantize_2d(void *  in,
                       int64_t in_offset,
                       int64_t in_stride,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_stride,
                       int64_t x0,
                       int64_t x1,
                       float   in_scale,
                       int32_t in_zero_point,
                       float   out_scale,
                       int32_t out_zero_point);

// --- v2 row-table compute ABI (design: pool2d-dwconv-row-table-abi) -----------
//
// The three window compute kernels share one INPUT CONTRACT (v2):
//
//   input_rows[i]  the LOGICAL input window row i of this call — a pointer to
//                  the row's element at logical column `valid_w_begin` of the
//                  current channel block, or nullptr when the whole row is
//                  image padding. `input_row_count` is the runtime table
//                  length (>= the rows this call's geometry touches; the
//                  kernel only reads rows [0, (oh-1)*sh+(kh-1)*dh+1)).
//   valid_w_begin/end  the SEMANTICALLY valid column range of the logical
//                  input window, [begin, end). Physical readability of staged
//                  data is irrelevant here: an AvgPool exclude-pad divisor and
//                  a MaxPool accumulator must not count padding taps even when
//                  the padding rows/columns are physically materialized as
//                  zeros.
//   iw_stride      the row's element stride between adjacent logical W columns
//                  (a staged frame's c_count, a view's physical W stride).
//
// A tap (ohi, khi, kwi) reads row `ohi*sh + khi*dh`, column `owi*sw + kwi*dw`,
// and is VALID iff that row pointer is non-null AND the column is inside
// [valid_w_begin, valid_w_end). Invalid taps never touch memory:
//   - dwconv contributes `pad == nullptr ? 0 : pad[c]` (the per-input-channel
//     window fill value; nullptr is the literal-zero fast path) times the tap
//     weight;
//   - avg contributes real zero to the sum and enters the divisor only when
//     count_include_pad == 1. NONE preserves the signed mean. The historical
//     MINMAXCLIP template denotes only ReLU, with no runtime bound slots;
//   - max is ignored entirely. Floating max starts at -infinity, ignores NaN
//     against a numeric accumulator and prefers +0 over -0; integer max starts
//     at its dtype minimum. An all-padding/all-NaN floating window yields -inf.
//
// The kernel receives NO residency/staging/global-vs-local information: the
// caller (lowering) normalizes staged frames, circular line buffers and
// direct TCM tiles into the same row table. All strides are in elements.
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_conv2d_dw_nc(const T * const * input_rows,
                      void *            weight,
                      void *            out,
                      int64_t           input_row_count,
                      int64_t           valid_w_begin,
                      int64_t           valid_w_end,
                      int64_t           iw_stride,
                      int64_t           cin,
                      int64_t           oh,
                      int64_t           ow,
                      int64_t           oh_stride,
                      int64_t           ow_stride,
                      void *            epilogue,
                      void *            pad);

template <typename T, size_t nb, size_t epilogue_type>
void spe_conv2d_dw_nc_common(const T * const * input_rows,
                             void *            weight,
                             void *            out,
                             int64_t           input_row_count,
                             int64_t           valid_w_begin,
                             int64_t           valid_w_end,
                             int64_t           iw_stride,
                             int64_t           cin,
                             int64_t           oh,
                             int64_t           ow,
                             int64_t           oh_stride,
                             int64_t           ow_stride,
                             int64_t           kh,
                             int64_t           kw,
                             int64_t           sh,
                             int64_t           sw,
                             int64_t           dh,
                             int64_t           dw,
                             void *            epilogue,
                             void *            pad);

template <typename T, size_t nb, size_t mult, size_t epilogue_type>
void spe_conv2d_gdw_nc(const T * const * input_rows,
                       void *            weight,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride,
                       int64_t           kh,
                       int64_t           kw,
                       int64_t           sh,
                       int64_t           sw,
                       int64_t           dh,
                       int64_t           dw,
                       void *            epilogue,
                       void *            pad);

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_avg_nc(const T * const * input_rows,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride,
                       int64_t           count_include_pad);

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_max_nc(const T * const * input_rows,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride);

template <typename T>
void spe_conv2d_dw_pack_weight(void * weight, void * packed, int64_t ic, int64_t kh, int64_t kw, int64_t nb);

template <typename T>
void spe_conv2d_gdw_pack_weight(void *  weight,
                                void *  packed,
                                int64_t ic,
                                int64_t kh,
                                int64_t kw,
                                int64_t nb,
                                int64_t multiplier);

// A grouped conv is `group` INDEPENDENT problems sharing one weight tensor:
// `ic` is the PER-GROUP input channel count (the weight's own dim 1) and `oc`
// the FULL output channel count, while `nc`/`kc` and the packed group stride
// are per group -- see the scalar source for the exact contract.
template <class Dst>
void spe_conv2d_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,
                                  Dst                              dst,
                                  int64_t                          ic,  // per-group input channels (weight dim 1)
                                  int64_t                          kh,
                                  int64_t                          kw,
                                  int64_t oc,        // full output-channel count (m-tail zero-pad guard)
                                  int64_t group,     // number of groups
                                  int64_t nc_start,  // per-group N block index
                                  int64_t nc_count,
                                  const typename Dst::raw_elem_t * pad);

// Expanded variant for int8 NHWC im2col. The source is OIHW with `ic` input
// channels and `kw` columns; the packed reduction domain uses `ic_expand`
// channels and `kw_expand` columns, with zero/pad values for added lanes.
template <class Dst>
void spe_conv2d_expand_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,
                                         Dst                              dst,
                                         int64_t                          ic,
                                         int64_t                          ic_expand,
                                         int64_t                          kh,
                                         int64_t                          kw,
                                         int64_t                          kw_expand,
                                         int64_t                          oc,
                                         int64_t                          nc_start,
                                         int64_t                          nc_count,
                                         const typename Dst::raw_elem_t * pad);

// See spe_conv2d_mmt4d_pack_weight for the grouped-conv contract: `ic` is the
// per-group input channel count, `oc` the full output channel count.
template <class Dst>
void spe_direct_conv2d_pack_weight(const typename Dst::raw_elem_t * weight,
                                   Dst                              dst,
                                   int64_t oc,  // full output-channel count (m-tail zero-pad guard)
                                   int64_t ic,  // per-group input channels (weight dim 1)
                                   int64_t kh,
                                   int64_t kw,
                                   int64_t group,     // number of groups
                                   int64_t nc_start,  // per-group N block index
                                   int64_t nc_count,
                                   const typename Dst::raw_elem_t * pad);

template <class Dst>
void spe_direct_conv2d_pack(const typename Dst::raw_elem_t * data_im,
                            Dst                              dst,
                            std::array<int64_t, 2>           i_size,
                            std::array<int64_t, 2>           i_stride,
                            std::array<int64_t, 2>           o_start,
                            std::array<int64_t, 3>           o_size,
                            int64_t                          pad_t,
                            int64_t                          pad_l,
                            int64_t                          input_channels,
                            const typename Dst::raw_elem_t * pad);

// ConvTranspose IOHW [ic, oc/group, kh, kw] to
// [group, kh*kw, ceil(oc/group/nb), ceil(ic/group/kb), nb, kb].
// Tile2D_T stores the final tile as [kb, nb]. Both channel counts are
// global; each group and tap has independent zero-padded channel blocks.
template <class Dst>
void spe_conv2d_transpose_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,
                                            Dst                              dst,
                                            int64_t                          ic,
                                            int64_t                          oc,
                                            int64_t                          kh,
                                            int64_t                          kw,
                                            int64_t                          group);

// Partial col contributions accumulated in out_type. Supported pairs: F16/F16,
// F16/F32, F32/F32 and I32/I32. F16 rounds each add; I32 partial sums must fit.
// All pitches are element
// counts; pointers already address the declared spatial/tap/channel origins.
// C is contiguous. Neither initialization nor an epilogue is performed here.
template <typename in_type, typename out_type, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_col2im_2d_nc(const in_type *        data_col,
                      out_type *             data_acc,
                      std::array<int64_t, 2> input_size,
                      std::array<int64_t, 2> col_start,
                      std::array<int64_t, 2> col_size,
                      std::array<int64_t, 3> col_stride,
                      int64_t                tap_start,
                      int64_t                tap_count,
                      std::array<int64_t, 2> output_start,
                      std::array<int64_t, 2> output_size,
                      std::array<int64_t, 2> acc_stride,
                      int64_t                channels,
                      int64_t                pad_t,
                      int64_t                pad_l);

template <typename in_type, typename out_type>
void spe_col2im_2d_nc_common(const in_type *        data_col,
                             out_type *             data_acc,
                             std::array<int64_t, 2> input_size,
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
                             int64_t                pad_l);

// Finalize once in the normalized output domain. Bias is optional bias / y_scale;
// scale is x_scale * w_scale / y_scale. All strides count elements.
void spe_conv2d_transpose_finalize_quantize(const int32_t *        acc,
                                            const float *          bias,
                                            const float *          scale,
                                            int8_t *               output,
                                            std::array<int64_t, 2> output_size,
                                            std::array<int64_t, 2> acc_stride,
                                            std::array<int64_t, 2> output_stride,
                                            int64_t                channels,
                                            int8_t                 output_zero_point);

// Finalize once after every col contribution: FP32 bias/clip then cast to T.
// Bias may be null. All pointers are tile-local and pitches are elements.
template <typename T>
void spe_conv2d_transpose_finalize(const float *          acc,
                                   const float *          bias,
                                   T *                    output,
                                   std::array<int64_t, 2> output_size,
                                   std::array<int64_t, 2> acc_stride,
                                   std::array<int64_t, 2> output_stride,
                                   int64_t                channels,
                                   float                  clip_min,
                                   float                  clip_max);

template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_im2col_2d_nc(void *                 data_im,
                      void *                 data_col,
                      std::array<int64_t, 2> i_size,
                      std::array<int64_t, 2> i_stride,
                      std::array<int64_t, 2> o_start,
                      std::array<int64_t, 2> o_size,
                      int64_t                pad_t,
                      int64_t                pad_l,
                      int64_t                group_channels,
                      int64_t                input_channels,
                      void *                 pad);

template <typename T>
void spe_im2col_2d_nc_common(void *                 data_im,
                             void *                 data_col,
                             std::array<int64_t, 2> i_size,
                             std::array<int64_t, 2> i_stride,
                             std::array<int64_t, 2> o_start,
                             std::array<int64_t, 2> o_size,
                             int64_t                kh,
                             int64_t                kw,
                             int64_t                sh,
                             int64_t                sw,
                             int64_t                dh,
                             int64_t                dw,
                             int64_t                pad_t,
                             int64_t                pad_l,
                             int64_t                group_channels,
                             int64_t                input_channels,
                             void *                 pad);

// Signed INT8 MV uses per-channel FP32 scales and optional FP32 bias (explicit bias takes
// precedence). Correction arrays, if present, start at this invocation's first row/column.
// REQUANT writes INT8. DEQUANT writes FP16 or FP32 after real-domain clipping.
// Tile2D is row-major for nb=kb=1, otherwise [nc,kc,nb,kb].
// Tile2D_T is packed [nc,kc,kb,nb]: FP32 16x8 / FP16 32x8.
template <class V, class W, class Out, size_t epilogue_type>
typename MvSignature<V, W>::type
spe_mv_v2(V vec_view, W weight_view, const MvBias<W> * bias, Out * out, int64_t k, int64_t m, void * epilogue);

template <typename T, size_t rank>
void spe_tile_cpy_nc(void *                    in,
                     void *                    out,
                     void *                    pad,
                     int64_t                   in_channel,
                     int64_t                   out_channel,
                     std::array<int64_t, rank> in_size,
                     std::array<int64_t, rank> in_stride,
                     std::array<int64_t, rank> tile_start,
                     std::array<int64_t, rank> tile_size);

// NHWC 2D resize (linear / nearest) with exact int64 coordinate math. The
// input is a VIEW: base + i_view extents + i_origin (the view's origin in
// GLOBAL source coordinates) + physical i_stride. The output is a BLOCK:
// base + o_size extents + o_start (the block's origin in GLOBAL destination
// coordinates) + physical o_stride. The kernel maps global dst -> global src
// (scale = i_full/o_full, exact rational), clamps the source index into the
// view (ONNX edge semantics: out-of-bound coordinates use the boundary
// value), and never needs padding or staging. One call covers one output
// tile of one image (n rides in the base pointers).
//
//   in    view [i_view[0], i_view[1], cin]  (channel-block offset applied to the base)
//   out   block [o_size[0], o_size[1], cin] (block origin applied to the base)
//
// `cin` is the runtime channel count of this block (<= nb, tail-clamped by
// the caller); `nb` is the channel-block tag like spe_pool2d_*_nc. The four
// tiling frames (input/output x global/scratch) all express through the
// view/block decomposition — see doc/tile_compiler/spe_kernel.md.
// Channel-last 1D view/block Resize. Spatial strides are in elements;
// channel is contiguous, cin <= nb, and batch offsets belong to the caller.
template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize1d_linear_nc(void *                 in,
                            void *                 out,
                            int64_t                cin,
                            std::array<int64_t, 1> i_full,
                            std::array<int64_t, 1> o_full,
                            std::array<int64_t, 1> i_view,
                            std::array<int64_t, 1> i_origin,
                            std::array<int64_t, 1> o_start,
                            std::array<int64_t, 1> o_size,
                            std::array<int64_t, 1> i_stride,
                            std::array<int64_t, 1> o_stride);
template <typename T,
          size_t                                                nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          spe_resize2d_nearest_mode                             nearest_mode>
void spe_resize1d_nearest_nc(void *                 in,
                             void *                 out,
                             int64_t                cin,
                             std::array<int64_t, 1> i_full,
                             std::array<int64_t, 1> o_full,
                             std::array<int64_t, 1> i_view,
                             std::array<int64_t, 1> i_origin,
                             std::array<int64_t, 1> o_start,
                             std::array<int64_t, 1> o_size,
                             std::array<int64_t, 1> i_stride,
                             std::array<int64_t, 1> o_stride);

// Channel-last 3D view/block Resize. Spatial strides are in elements;
// channel is contiguous, cin <= nb, and batch offsets belong to the caller.
template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize3d_linear_nc(void *                 in,
                            void *                 out,
                            int64_t                cin,
                            std::array<int64_t, 3> i_full,
                            std::array<int64_t, 3> o_full,
                            std::array<int64_t, 3> i_view,
                            std::array<int64_t, 3> i_origin,
                            std::array<int64_t, 3> o_start,
                            std::array<int64_t, 3> o_size,
                            std::array<int64_t, 3> i_stride,
                            std::array<int64_t, 3> o_stride);
template <typename T,
          size_t                                                nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          spe_resize2d_nearest_mode                             nearest_mode>
void spe_resize3d_nearest_nc(void *                 in,
                             void *                 out,
                             int64_t                cin,
                             std::array<int64_t, 3> i_full,
                             std::array<int64_t, 3> o_full,
                             std::array<int64_t, 3> i_view,
                             std::array<int64_t, 3> i_origin,
                             std::array<int64_t, 3> o_start,
                             std::array<int64_t, 3> o_size,
                             std::array<int64_t, 3> i_stride,
                             std::array<int64_t, 3> o_stride);

template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize2d_linear_nc(void *                 in,
                            void *                 out,
                            int64_t                cin,
                            std::array<int64_t, 2> i_full,
                            std::array<int64_t, 2> o_full,
                            std::array<int64_t, 2> i_view,
                            std::array<int64_t, 2> i_origin,
                            std::array<int64_t, 2> o_start,
                            std::array<int64_t, 2> o_size,
                            std::array<int64_t, 2> i_stride,
                            std::array<int64_t, 2> o_stride);

template <typename T,
          size_t                                                nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          spe_resize2d_nearest_mode                             nearest_mode>
void spe_resize2d_nearest_nc(void *                 in,
                             void *                 out,
                             int64_t                cin,
                             std::array<int64_t, 2> i_full,
                             std::array<int64_t, 2> o_full,
                             std::array<int64_t, 2> i_view,
                             std::array<int64_t, 2> i_origin,
                             std::array<int64_t, 2> o_start,
                             std::array<int64_t, 2> o_size,
                             std::array<int64_t, 2> i_stride,
                             std::array<int64_t, 2> o_stride);

// Direct spatial [S,C] view. Activation offsets/pitches are positive bytes;
// X/Y pitches are independent. Affine is compact C (Instance/Group21) or G
// (Group18/20), never expanded over S. Complete groups are indivisible.
// Nonempty calls require float-aligned SpatialNormWorkspaceElements(C) scratch,
// disjoint from operands. Exact same-view X/Y alias is allowed; partial overlap
// or output/affine alias is not. Empty S/C touches no buffers. No Q/DQ is owned.
template <typename T>
void spe_batch_norm_spatial(void *        x,
                            int64_t       x_offset,
                            int64_t       x_spatial_stride,
                            int64_t       x_channel_stride,
                            const float * alpha,
                            const float * beta,
                            void *        y,
                            int64_t       y_offset,
                            int64_t       y_spatial_stride,
                            int64_t       y_channel_stride,
                            int64_t       spatial,
                            int64_t       channels);
template <typename T>
void spe_instance_norm_spatial(void *  x,
                               int64_t x_offset,
                               int64_t x_spatial_stride,
                               int64_t x_channel_stride,
                               void *  gamma,
                               void *  beta,
                               void *  y,
                               int64_t y_offset,
                               int64_t y_spatial_stride,
                               int64_t y_channel_stride,
                               int64_t spatial,
                               int64_t channels,
                               float   epsilon,
                               void *  workspace);
template <typename T, bool input_precision, bool group_affine>
void spe_group_norm_spatial(void *  x,
                            int64_t x_offset,
                            int64_t x_spatial_stride,
                            int64_t x_channel_stride,
                            void *  gamma,
                            void *  beta,
                            void *  y,
                            int64_t y_offset,
                            int64_t y_spatial_stride,
                            int64_t y_channel_stride,
                            int64_t spatial,
                            int64_t channels,
                            int64_t groups,
                            float   epsilon,
                            void *  workspace);

// Independent floating normalization entries. All activation offsets and strides
// are bytes. Gamma/beta are contiguous C-element vectors (OutT for mixed types,
// T otherwise). No workspace or Q/DQ is part of these contracts. Exact same-type
// input/output alias is allowed; partial overlap and operand/output alias are not.
// Empty geometry touches no memory.
// RMS casts the FP32 normalized value to InT before the affine product.
template <typename InT, typename OutT>
void spe_rms_norm_nc(void *  in,
                     int64_t in_offset,
                     int64_t in_row_stride,
                     int64_t in_chan_stride,
                     void *  gamma,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_row_stride,
                     int64_t out_chan_stride,
                     int64_t n,
                     int64_t c,
                     float   epsilon);

// SimplifiedLayerNorm keeps FP32 intermediates; optional inverse has N floats.
template <typename InT, typename OutT>
void spe_simplified_layer_norm_nc(void *  in,
                                  int64_t in_offset,
                                  int64_t in_row_stride,
                                  int64_t in_chan_stride,
                                  void *  gamma,
                                  void *  out,
                                  int64_t out_offset,
                                  int64_t out_row_stride,
                                  int64_t out_chan_stride,
                                  float * inverse,
                                  int64_t n,
                                  int64_t c,
                                  float   epsilon);

// Skip/pre_bias/residual are contiguous InT arrays of N*C/C/N*C elements.
// Their sum stays FP32 before statistics and affine; only residual storage narrows.
// Optional mean/inverse have N floats; RMS mean is zero. Optional pointers may
// be null independently, including statistics when residual is omitted.
template <typename InT, typename OutT>
void spe_skip_simplified_layer_norm_nc(void *  in,
                                       int64_t in_offset,
                                       int64_t in_row_stride,
                                       int64_t in_chan_stride,
                                       void *  gamma,
                                       void *  skip,
                                       void *  pre_bias,
                                       void *  out,
                                       int64_t out_offset,
                                       int64_t out_row_stride,
                                       int64_t out_chan_stride,
                                       void *  residual,
                                       float * mean,
                                       float * inverse,
                                       int64_t n,
                                       int64_t c,
                                       float   epsilon);

// InstanceNorm computes centered two-pass variance in FP32; beta may be null.
template <typename T>
void spe_instance_norm_nc(void *  in,
                          int64_t in_offset,
                          int64_t in_row_stride,
                          int64_t in_chan_stride,
                          void *  gamma,
                          void *  beta,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_row_stride,
                          int64_t out_chan_stride,
                          int64_t n,
                          int64_t c,
                          float   epsilon);

// GroupNorm uses raw moments. input_precision preserves Group18/20 function
// tensor rounding; false preserves Group21 FP32 statistics. Beta may be null.
template <typename T, bool input_precision>
void spe_group_norm_nc(void *  in,
                       int64_t in_offset,
                       int64_t in_row_stride,
                       int64_t in_chan_stride,
                       void *  gamma,
                       void *  beta,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_row_stride,
                       int64_t out_chan_stride,
                       int64_t n,
                       int64_t c,
                       float   epsilon);

// Row-wise LayerNorm over one axis of a strided 2-D view: `n` rows of `c`
// channels, each row addressed through `row_stride` and each channel through
// `chan_stride`. All four strides/offsets are bytes; gamma and optional beta
// are dense per-channel vectors of `c` elements shared by every row. Following
// spine-kernel NC LayerNorm, FP32 sum/square-sum give E[x^2]-mean^2; for c>1,
// variance subtraction and reciprocal sqrt use double, then narrow to FP32.
// Large means can lose variance precision or produce NaN. C=1 uses upstream
// scalar FP32 variance arithmetic (zero epsilon can produce NaN). The trailing
// workspace is reserved, unused and may be null. No scratch is required. Exact input/output alias with identical views is supported;
// partial overlap, overlapping rows, and output aliasing gamma/beta are not.
//
// The channel stride is what lets one kernel serve both layouts a transformer
// export produces: channels-last (chan_stride = element size) and
// channels-first (chan_stride = the sequence extent). The kernel never assumes
// which axis is which -- a row is whatever the caller flattened.
template <typename in_type>
void spe_layernorm_nc(void *  in,
                      int64_t in_offset,
                      int64_t in_row_stride,
                      int64_t in_chan_stride,
                      void *  gamma,
                      int64_t gamma_offset,
                      void *  beta,
                      int64_t beta_offset,
                      void *  out,
                      int64_t out_offset,
                      int64_t out_row_stride,
                      int64_t out_chan_stride,
                      int64_t n,
                      int64_t c,
                      float   epsilon,
                      void *  workspace);

// INT8 input/output with independent per-tensor encodings and FP32 gamma/beta.
// Offsets and row/channel strides are bytes. Workspace must hold
// LayernormQuantizeWorkspaceElements(c) half-aligned FP16 elements, disjoint
// from all operands: data[C], gamma[C], beta[C]. Affine is converted once per
// call; the data row is reused for each row. Empty geometry touches no buffers.
// Scales must be finite and positive; zero points must be in [-128,127].
// Exact input/output alias with identical views is supported; partial overlap,
// overlapping rows and output aliasing affine parameters are unsupported.
// S8 -> FP16 DQ -> in-place FP16 LayerNorm -> S8 Q. FP16 LayerNorm retains
// FP32 accumulation; Q uses round-to-nearest-even and signed saturation;
// NaN maps to the output zero point. Scalar requires the default RNE mode.
template <typename in_type>
void spe_layernorm_quantize_nc(void *  in,
                               int64_t in_offset,
                               int64_t in_row_stride,
                               int64_t in_chan_stride,
                               void *  gamma,
                               int64_t gamma_offset,
                               void *  beta,
                               int64_t beta_offset,
                               void *  out,
                               int64_t out_offset,
                               int64_t out_row_stride,
                               int64_t out_chan_stride,
                               int64_t n,
                               int64_t c,
                               float   epsilon,
                               float   in_scale,
                               int32_t in_zero_point,
                               float   out_scale,
                               int32_t out_zero_point,
                               void *  workspace);

}  // namespace mlir::speir::spekernel_ext::scalar

namespace mlir::speir::spekernel_ext::rvv {

template <class Dst>
void spe_deform_im2col_pack_2d(const typename Dst::raw_elem_t * image,
                               const typename Dst::raw_elem_t * offsets,
                               const DeformPack2D &             geometry,
                               int64_t                          first_pixel,
                               int64_t                          rows,
                               Dst                              dst);

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n);
template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n);
template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_quantize_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                            int64_t c,
                            int64_t n,
                            float   in_scale,
                            int32_t in_zero_point,
                            float   out_scale,
                            int32_t out_zero_point);
template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_quantize_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                            int64_t c,
                            int64_t n,
                            float   in_scale,
                            int32_t in_zero_point,
                            float   out_scale,
                            int32_t out_zero_point);

template <class Dst>
void spe_direct_conv2d_pack(const typename Dst::raw_elem_t * data_im,
                            Dst                              dst,
                            std::array<int64_t, 2>           i_size,
                            std::array<int64_t, 2>           i_stride,
                            std::array<int64_t, 2>           o_start,
                            std::array<int64_t, 3>           o_size,
                            int64_t                          pad_t,
                            int64_t                          pad_l,
                            int64_t                          input_channels,
                            const typename Dst::raw_elem_t * pad);

// Rank-independent compact valid-tap pooling. Counts are elements; every
// active tap addresses `channels` contiguous elements. Padding is omitted.
// No alias, scratch or retained storage. Empty tap tables may be null.
template <typename T>
void spe_poolnd_max_nc(const T * const * input_taps, T * output, int64_t valid_taps, int64_t channels);
template <typename T>
void spe_poolnd_avg_nc(const T * const * input_taps, T * output, int64_t valid_taps, int64_t channels, int64_t divisor);
template <typename T>
void spe_poolnd_avg_quantize_nc(const T * const * input_taps,
                                T *               output,
                                int64_t           valid_taps,
                                int64_t           channels,
                                int64_t           divisor,
                                float             input_scale,
                                int32_t           input_zero_point,
                                float             output_scale,
                                int32_t           output_zero_point);

// Same stripe ABI as scalar; contiguous invariant-index stripes use one RVV
// byte copy, with per-element copies for general signed or index-varying strides.
template <size_t element_bytes, typename Index>
void spe_gather(const void * data,
                const void * indices,
                void *       output,
                int64_t      axis_extent,
                int64_t      axis_stride,
                int64_t      data_step,
                int64_t      index_step,
                int64_t      output_step,
                int64_t      count);

template <size_t ElementBytes>
void spe_where_1d(const uint8_t * condition,
                  const void *    x,
                  const void *    y,
                  void *          output,
                  int64_t         count,
                  bool            condition_broadcast,
                  bool            x_broadcast,
                  bool            y_broadcast);

// Offsets and both strides are bytes. Input and output have independent
// row pitches and contiguous inner axes. NC reduces rows, CN reduces columns.
// Non-null workspace holds SoftmaxWorkspaceElements(nc, c, n) float-aligned
// floats, disjoint from input/output. Empty geometry touches no buffer.
template <typename T>
void spe_log_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                        int64_t c,
                        int64_t n,
                        void *  workspace);
template <typename T>
void spe_log_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                        int64_t c,
                        int64_t n,
                        void *  workspace);
template <typename T>
void spe_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                    int64_t c,
                    int64_t n,
                    void *  workspace);
template <typename T>
void spe_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                    int64_t c,
                    int64_t n,
                    void *  workspace);

// Pointwise 2D views: byte offsets/row pitches, contiguous columns.
// Nonempty geometry and alias obligations are documented in pointwise_2d.md.
template <typename in_type, typename out_type, spekernel::spe_unary_op op>
void spe_unary_2d(void *  in,
                  int64_t in_offset,
                  int64_t in_stride,
                  void *  out,
                  int64_t out_offset,
                  int64_t out_stride,
                  int64_t x0,
                  int64_t x1,
                  void *  config);

template <typename in_type, typename out_type, spekernel::spe_unary_op op>
void spe_unary_2d_quantize(void *  in,
                           int64_t in_offset,
                           int64_t in_stride,
                           void *  out,
                           int64_t out_offset,
                           int64_t out_stride,
                           int64_t x0,
                           int64_t x1,
                           void *  config,
                           float   in_scale,
                           int32_t in_zero_point,
                           float   out_scale,
                           int32_t out_zero_point);

template <typename lhs_type, typename rhs_type, typename out_type, spekernel::spe_binary_op op>
void spe_binary_2d(void *  lhs,
                   int64_t lhs_offset,
                   int64_t lhs_stride,
                   void *  rhs,
                   int64_t rhs_offset,
                   int64_t rhs_stride,
                   void *  out,
                   int64_t out_offset,
                   int64_t out_stride,
                   int64_t x0,
                   int64_t x1,
                   int64_t x2,
                   int64_t x3);

template <typename lhs_type, typename rhs_type, typename out_type, spekernel::spe_binary_op op>
void spe_binary_2d_quantize(void *  lhs,
                            int64_t lhs_offset,
                            int64_t lhs_stride,
                            void *  rhs,
                            int64_t rhs_offset,
                            int64_t rhs_stride,
                            void *  out,
                            int64_t out_offset,
                            int64_t out_stride,
                            int64_t x0,
                            int64_t x1,
                            int64_t x2,
                            int64_t x3,
                            float   lhs_scale,
                            int32_t lhs_zero_point,
                            float   rhs_scale,
                            int32_t rhs_zero_point,
                            float   out_scale,
                            int32_t out_zero_point);

template <typename in_type, typename out_type>
void spe_cast_2d(void *  in,
                 int64_t in_offset,
                 int64_t in_stride,
                 void *  out,
                 int64_t out_offset,
                 int64_t out_stride,
                 int64_t x0,
                 int64_t x1);

template <typename T>
void spe_clip_2d(void *  in,
                 int64_t in_offset,
                 int64_t in_stride,
                 void *  out,
                 int64_t out_offset,
                 int64_t out_stride,
                 int64_t x0,
                 int64_t x1,
                 T       minimum,
                 T       maximum);

template <spe_logical_op op>
void spe_logical_unary_2d(void *  in,
                          int64_t in_offset,
                          int64_t in_stride,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_stride,
                          int64_t x0,
                          int64_t x1);

template <spe_logical_op op>
void spe_logical_binary_2d(void *  lhs,
                           int64_t lhs_offset,
                           int64_t lhs_stride,
                           void *  rhs,
                           int64_t rhs_offset,
                           int64_t rhs_stride,
                           void *  out,
                           int64_t out_offset,
                           int64_t out_stride,
                           int64_t x0,
                           int64_t x1,
                           int64_t x2,
                           int64_t x3);

template <typename T, spe_bitwise_op op>
void spe_bitwise_unary_2d(void *  in,
                          int64_t in_offset,
                          int64_t in_stride,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_stride,
                          int64_t x0,
                          int64_t x1);

template <typename T, spe_bitwise_op op>
void spe_bitwise_binary_2d(void *  lhs,
                           int64_t lhs_offset,
                           int64_t lhs_stride,
                           void *  rhs,
                           int64_t rhs_offset,
                           int64_t rhs_stride,
                           void *  out,
                           int64_t out_offset,
                           int64_t out_stride,
                           int64_t x0,
                           int64_t x1,
                           int64_t x2,
                           int64_t x3);

// Pointwise N-ary 2D views: byte offsets/row pitches, contiguous columns.
// Each input k in [0, num_inputs) broadcasts (in_rows[k], in_cols[k]) to
// (out_rows, out_cols). Sum/Mean support float/_spe_fp16_ (FP32 accumulation);
// Max/Min support float/_spe_fp16_ (PropagateNaN) and 8 integer types.
template <typename T, spekernel::spe_nary_op op>
void spe_nary_2d(const void * const * inputs,
                 const int64_t *      in_offsets,
                 const int64_t *      in_strides,
                 const int64_t *      in_rows,
                 const int64_t *      in_cols,
                 int64_t              num_inputs,
                 void *               out,
                 int64_t              out_offset,
                 int64_t              out_stride,
                 int64_t              out_rows,
                 int64_t              out_cols);

template <typename in_type, typename out_type>
void spe_quantize_2d(void *  in,
                     int64_t in_offset,
                     int64_t in_stride,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_stride,
                     int64_t x0,
                     int64_t x1,
                     float   out_scale,
                     int32_t out_zero_point);

// Explicit ONNX division precision; the two-type overload retains its ABI.
// division_type is float or _spe_fp16_, independent of input storage.
template <typename in_type, typename out_type, typename division_type>
void spe_quantize_2d(void *  in,
                     int64_t in_offset,
                     int64_t in_stride,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_stride,
                     int64_t x0,
                     int64_t x1,
                     float   out_scale,
                     int32_t out_zero_point);

template <typename in_type, typename out_type>
void spe_dequantize_2d(void *  in,
                       int64_t in_offset,
                       int64_t in_stride,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_stride,
                       int64_t x0,
                       int64_t x1,
                       float   in_scale,
                       int32_t in_zero_point);

template <typename in_type, typename out_type>
void spe_requantize_2d(void *  in,
                       int64_t in_offset,
                       int64_t in_stride,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_stride,
                       int64_t x0,
                       int64_t x1,
                       float   in_scale,
                       int32_t in_zero_point,
                       float   out_scale,
                       int32_t out_zero_point);

// RVV resize2d primary templates; the view/block contract matches scalar.
// Channel-last 1D view/block Resize. Spatial strides are in elements;
// channel is contiguous, cin <= nb, and batch offsets belong to the caller.
template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize1d_linear_nc(void *                 in,
                            void *                 out,
                            int64_t                cin,
                            std::array<int64_t, 1> i_full,
                            std::array<int64_t, 1> o_full,
                            std::array<int64_t, 1> i_view,
                            std::array<int64_t, 1> i_origin,
                            std::array<int64_t, 1> o_start,
                            std::array<int64_t, 1> o_size,
                            std::array<int64_t, 1> i_stride,
                            std::array<int64_t, 1> o_stride);
template <typename T,
          size_t                                                nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          spe_resize2d_nearest_mode                             nearest_mode>
void spe_resize1d_nearest_nc(void *                 in,
                             void *                 out,
                             int64_t                cin,
                             std::array<int64_t, 1> i_full,
                             std::array<int64_t, 1> o_full,
                             std::array<int64_t, 1> i_view,
                             std::array<int64_t, 1> i_origin,
                             std::array<int64_t, 1> o_start,
                             std::array<int64_t, 1> o_size,
                             std::array<int64_t, 1> i_stride,
                             std::array<int64_t, 1> o_stride);

// Channel-last 3D view/block Resize. Spatial strides are in elements;
// channel is contiguous, cin <= nb, and batch offsets belong to the caller.
template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize3d_linear_nc(void *                 in,
                            void *                 out,
                            int64_t                cin,
                            std::array<int64_t, 3> i_full,
                            std::array<int64_t, 3> o_full,
                            std::array<int64_t, 3> i_view,
                            std::array<int64_t, 3> i_origin,
                            std::array<int64_t, 3> o_start,
                            std::array<int64_t, 3> o_size,
                            std::array<int64_t, 3> i_stride,
                            std::array<int64_t, 3> o_stride);
template <typename T,
          size_t                                                nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          spe_resize2d_nearest_mode                             nearest_mode>
void spe_resize3d_nearest_nc(void *                 in,
                             void *                 out,
                             int64_t                cin,
                             std::array<int64_t, 3> i_full,
                             std::array<int64_t, 3> o_full,
                             std::array<int64_t, 3> i_view,
                             std::array<int64_t, 3> i_origin,
                             std::array<int64_t, 3> o_start,
                             std::array<int64_t, 3> o_size,
                             std::array<int64_t, 3> i_stride,
                             std::array<int64_t, 3> o_stride);

template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize2d_linear_nc(void *                 in,
                            void *                 out,
                            int64_t                cin,
                            std::array<int64_t, 2> i_full,
                            std::array<int64_t, 2> o_full,
                            std::array<int64_t, 2> i_view,
                            std::array<int64_t, 2> i_origin,
                            std::array<int64_t, 2> o_start,
                            std::array<int64_t, 2> o_size,
                            std::array<int64_t, 2> i_stride,
                            std::array<int64_t, 2> o_stride);

template <typename T,
          size_t                                                nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode,
          spe_resize2d_nearest_mode                             nearest_mode>
void spe_resize2d_nearest_nc(void *                 in,
                             void *                 out,
                             int64_t                cin,
                             std::array<int64_t, 2> i_full,
                             std::array<int64_t, 2> o_full,
                             std::array<int64_t, 2> i_view,
                             std::array<int64_t, 2> i_origin,
                             std::array<int64_t, 2> o_start,
                             std::array<int64_t, 2> o_size,
                             std::array<int64_t, 2> i_stride,
                             std::array<int64_t, 2> o_stride);

// --- v2 row-table window compute ABI, RVV (design: pool2d-dwconv-row-table-abi,
// §10). Same contract and instantiation style as the scalar reference in
// spekernel_ext::scalar above: the RVV bodies are primary-template definitions
// with explicit instantiations (not the v1 full-specialization style) so the
// scalar and RVV members of the v2 family stay structurally identical.
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_conv2d_dw_nc(const T * const * input_rows,
                      void *            weight,
                      void *            out,
                      int64_t           input_row_count,
                      int64_t           valid_w_begin,
                      int64_t           valid_w_end,
                      int64_t           iw_stride,
                      int64_t           cin,
                      int64_t           oh,
                      int64_t           ow,
                      int64_t           oh_stride,
                      int64_t           ow_stride,
                      void *            epilogue,
                      void *            pad);

template <typename T, size_t nb, size_t epilogue_type>
void spe_conv2d_dw_nc_common(const T * const * input_rows,
                             void *            weight,
                             void *            out,
                             int64_t           input_row_count,
                             int64_t           valid_w_begin,
                             int64_t           valid_w_end,
                             int64_t           iw_stride,
                             int64_t           cin,
                             int64_t           oh,
                             int64_t           ow,
                             int64_t           oh_stride,
                             int64_t           ow_stride,
                             int64_t           kh,
                             int64_t           kw,
                             int64_t           sh,
                             int64_t           sw,
                             int64_t           dh,
                             int64_t           dw,
                             void *            epilogue,
                             void *            pad);

template <typename T, size_t nb, size_t mult, size_t epilogue_type>
void spe_conv2d_gdw_nc(const T * const * input_rows,
                       void *            weight,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride,
                       int64_t           kh,
                       int64_t           kw,
                       int64_t           sh,
                       int64_t           sw,
                       int64_t           dh,
                       int64_t           dw,
                       void *            epilogue,
                       void *            pad);

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_avg_nc(const T * const * input_rows,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride,
                       int64_t           count_include_pad);

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_max_nc(const T * const * input_rows,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride);

// ConvTranspose IOHW [ic, oc/group, kh, kw] to
// [group, kh*kw, ceil(oc/group/nb), ceil(ic/group/kb), nb, kb].
// Tile2D_T stores the final tile as [kb, nb]. Both channel counts are
// global; each group and tap has independent zero-padded channel blocks.
template <class Dst>
void spe_conv2d_transpose_mmt4d_pack_weight(const typename Dst::raw_elem_t * weight,
                                            Dst                              dst,
                                            int64_t                          ic,
                                            int64_t                          oc,
                                            int64_t                          kh,
                                            int64_t                          kw,
                                            int64_t                          group);

// Partial col contributions accumulated in out_type. Supported pairs: F16/F16,
// F16/F32, F32/F32 and I32/I32. F16 rounds each add; I32 partial sums must fit.
// All pitches are element
// counts; pointers already address the declared spatial/tap/channel origins.
// C is contiguous. Neither initialization nor an epilogue is performed here.
template <typename in_type, typename out_type, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_col2im_2d_nc(const in_type *        data_col,
                      out_type *             data_acc,
                      std::array<int64_t, 2> input_size,
                      std::array<int64_t, 2> col_start,
                      std::array<int64_t, 2> col_size,
                      std::array<int64_t, 3> col_stride,
                      int64_t                tap_start,
                      int64_t                tap_count,
                      std::array<int64_t, 2> output_start,
                      std::array<int64_t, 2> output_size,
                      std::array<int64_t, 2> acc_stride,
                      int64_t                channels,
                      int64_t                pad_t,
                      int64_t                pad_l);

template <typename in_type, typename out_type>
void spe_col2im_2d_nc_common(const in_type *        data_col,
                             out_type *             data_acc,
                             std::array<int64_t, 2> input_size,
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
                             int64_t                pad_l);

// Finalize once in the normalized output domain. Bias is optional bias / y_scale;
// scale is x_scale * w_scale / y_scale. All strides count elements.
void spe_conv2d_transpose_finalize_quantize(const int32_t *        acc,
                                            const float *          bias,
                                            const float *          scale,
                                            int8_t *               output,
                                            std::array<int64_t, 2> output_size,
                                            std::array<int64_t, 2> acc_stride,
                                            std::array<int64_t, 2> output_stride,
                                            int64_t                channels,
                                            int8_t                 output_zero_point);

// Finalize once after every col contribution: FP32 bias/clip then cast to T.
// Bias may be null. All pointers are tile-local and pitches are elements.
template <typename T>
void spe_conv2d_transpose_finalize(const float *          acc,
                                   const float *          bias,
                                   T *                    output,
                                   std::array<int64_t, 2> output_size,
                                   std::array<int64_t, 2> acc_stride,
                                   std::array<int64_t, 2> output_stride,
                                   int64_t                channels,
                                   float                  clip_min,
                                   float                  clip_max);

template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_im2col_2d_nc(void *                 data_im,
                      void *                 data_col,
                      std::array<int64_t, 2> i_size,
                      std::array<int64_t, 2> i_stride,
                      std::array<int64_t, 2> o_start,
                      std::array<int64_t, 2> o_size,
                      int64_t                pad_t,
                      int64_t                pad_l,
                      int64_t                group_channels,
                      int64_t                input_channels,
                      void *                 pad);

// Same contract as spe_im2col_2d_nc with the geometry (dilation included) as
// runtime arguments; the fallback for geometries the fixed ABI does not export.
template <typename T>
void spe_im2col_2d_nc_common(void *                 data_im,
                             void *                 data_col,
                             std::array<int64_t, 2> i_size,
                             std::array<int64_t, 2> i_stride,
                             std::array<int64_t, 2> o_start,
                             std::array<int64_t, 2> o_size,
                             int64_t                kh,
                             int64_t                kw,
                             int64_t                sh,
                             int64_t                sw,
                             int64_t                dh,
                             int64_t                dw,
                             int64_t                pad_t,
                             int64_t                pad_l,
                             int64_t                group_channels,
                             int64_t                input_channels,
                             void *                 pad);

// RVV supports row-major nb=kb=1 with perm_inner=false and packed inner-N
// with perm_inner=true: FP32 16x8 / FP16 32x8. INT8 uses row-major weights only.
template <class V, class W, class Out, size_t epilogue_type>
typename MvSignature<V, W>::type
spe_mv_v2(V vec_view, W weight_view, const MvBias<W> * bias, Out * out, int64_t k, int64_t m, void * epilogue);

template <typename T, size_t rank>
void spe_tile_cpy_nc(void *                    in,
                     void *                    out,
                     void *                    pad,
                     int64_t                   in_channel,
                     int64_t                   out_channel,
                     std::array<int64_t, rank> in_size,
                     std::array<int64_t, rank> in_stride,
                     std::array<int64_t, rank> tile_start,
                     std::array<int64_t, rank> tile_size);

// Direct spatial [S,C] view. Activation offsets/pitches are positive bytes;
// X/Y pitches are independent. Affine is compact C (Instance/Group21) or G
// (Group18/20), never expanded over S. Complete groups are indivisible.
// Nonempty calls require float-aligned SpatialNormWorkspaceElements(C) scratch,
// disjoint from operands. Exact same-view X/Y alias is allowed; partial overlap
// or output/affine alias is not. Empty S/C touches no buffers. No Q/DQ is owned.
template <typename T>
void spe_batch_norm_spatial(void *        x,
                            int64_t       x_offset,
                            int64_t       x_spatial_stride,
                            int64_t       x_channel_stride,
                            const float * alpha,
                            const float * beta,
                            void *        y,
                            int64_t       y_offset,
                            int64_t       y_spatial_stride,
                            int64_t       y_channel_stride,
                            int64_t       spatial,
                            int64_t       channels);
template <typename T>
void spe_instance_norm_spatial(void *  x,
                               int64_t x_offset,
                               int64_t x_spatial_stride,
                               int64_t x_channel_stride,
                               void *  gamma,
                               void *  beta,
                               void *  y,
                               int64_t y_offset,
                               int64_t y_spatial_stride,
                               int64_t y_channel_stride,
                               int64_t spatial,
                               int64_t channels,
                               float   epsilon,
                               void *  workspace);
template <typename T, bool input_precision, bool group_affine>
void spe_group_norm_spatial(void *  x,
                            int64_t x_offset,
                            int64_t x_spatial_stride,
                            int64_t x_channel_stride,
                            void *  gamma,
                            void *  beta,
                            void *  y,
                            int64_t y_offset,
                            int64_t y_spatial_stride,
                            int64_t y_channel_stride,
                            int64_t spatial,
                            int64_t channels,
                            int64_t groups,
                            float   epsilon,
                            void *  workspace);

// Independent floating normalization entries. All activation offsets and strides
// are bytes. Gamma/beta are contiguous C-element vectors (OutT for mixed types,
// T otherwise). No workspace or Q/DQ is part of these contracts. Exact same-type
// input/output alias is allowed; partial overlap and operand/output alias are not.
// Empty geometry touches no memory.
// RMS casts the FP32 normalized value to InT before the affine product.
template <typename InT, typename OutT>
void spe_rms_norm_nc(void *  in,
                     int64_t in_offset,
                     int64_t in_row_stride,
                     int64_t in_chan_stride,
                     void *  gamma,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_row_stride,
                     int64_t out_chan_stride,
                     int64_t n,
                     int64_t c,
                     float   epsilon);

// SimplifiedLayerNorm keeps FP32 intermediates; optional inverse has N floats.
template <typename InT, typename OutT>
void spe_simplified_layer_norm_nc(void *  in,
                                  int64_t in_offset,
                                  int64_t in_row_stride,
                                  int64_t in_chan_stride,
                                  void *  gamma,
                                  void *  out,
                                  int64_t out_offset,
                                  int64_t out_row_stride,
                                  int64_t out_chan_stride,
                                  float * inverse,
                                  int64_t n,
                                  int64_t c,
                                  float   epsilon);

// Skip/pre_bias/residual are contiguous InT arrays of N*C/C/N*C elements.
// Their sum stays FP32 before statistics and affine; only residual storage narrows.
// Optional mean/inverse have N floats; RMS mean is zero. Optional pointers may
// be null independently, including statistics when residual is omitted.
template <typename InT, typename OutT>
void spe_skip_simplified_layer_norm_nc(void *  in,
                                       int64_t in_offset,
                                       int64_t in_row_stride,
                                       int64_t in_chan_stride,
                                       void *  gamma,
                                       void *  skip,
                                       void *  pre_bias,
                                       void *  out,
                                       int64_t out_offset,
                                       int64_t out_row_stride,
                                       int64_t out_chan_stride,
                                       void *  residual,
                                       float * mean,
                                       float * inverse,
                                       int64_t n,
                                       int64_t c,
                                       float   epsilon);

// InstanceNorm computes centered two-pass variance in FP32; beta may be null.
template <typename T>
void spe_instance_norm_nc(void *  in,
                          int64_t in_offset,
                          int64_t in_row_stride,
                          int64_t in_chan_stride,
                          void *  gamma,
                          void *  beta,
                          void *  out,
                          int64_t out_offset,
                          int64_t out_row_stride,
                          int64_t out_chan_stride,
                          int64_t n,
                          int64_t c,
                          float   epsilon);

// GroupNorm uses raw moments. input_precision preserves Group18/20 function
// tensor rounding; false preserves Group21 FP32 statistics. Beta may be null.
template <typename T, bool input_precision>
void spe_group_norm_nc(void *  in,
                       int64_t in_offset,
                       int64_t in_row_stride,
                       int64_t in_chan_stride,
                       void *  gamma,
                       void *  beta,
                       void *  out,
                       int64_t out_offset,
                       int64_t out_row_stride,
                       int64_t out_chan_stride,
                       int64_t n,
                       int64_t c,
                       float   epsilon);

// Row-wise LayerNorm over one axis of a strided 2-D view: `n` rows of `c`
// channels, each row addressed through `row_stride` and each channel through
// `chan_stride`. All four strides/offsets are bytes; gamma and optional beta
// are dense per-channel vectors of `c` elements shared by every row. Following
// spine-kernel NC LayerNorm, FP32 sum/square-sum give E[x^2]-mean^2; for c>1,
// variance subtraction and reciprocal sqrt use double, then narrow to FP32.
// Large means can lose variance precision or produce NaN. C=1 uses upstream
// scalar FP32 variance arithmetic (zero epsilon can produce NaN). The trailing
// workspace is reserved, unused and may be null. No scratch is required. Exact input/output alias with identical views is supported;
// partial overlap, overlapping rows, and output aliasing gamma/beta are not.
//
// The channel stride is what lets one kernel serve both layouts a transformer
// export produces: channels-last (chan_stride = element size) and
// channels-first (chan_stride = the sequence extent). The kernel never assumes
// which axis is which -- a row is whatever the caller flattened.
template <typename in_type>
void spe_layernorm_nc(void *  in,
                      int64_t in_offset,
                      int64_t in_row_stride,
                      int64_t in_chan_stride,
                      void *  gamma,
                      int64_t gamma_offset,
                      void *  beta,
                      int64_t beta_offset,
                      void *  out,
                      int64_t out_offset,
                      int64_t out_row_stride,
                      int64_t out_chan_stride,
                      int64_t n,
                      int64_t c,
                      float   epsilon,
                      void *  workspace);

// INT8 input/output with independent per-tensor encodings and FP32 gamma/beta.
// Offsets and row/channel strides are bytes. Workspace must hold
// LayernormQuantizeWorkspaceElements(c) half-aligned FP16 elements, disjoint
// from all operands: data[C], gamma[C], beta[C]. Affine is converted once per
// call; the data row is reused for each row. Empty geometry touches no buffers.
// Scales must be finite and positive; zero points must be in [-128,127].
// Exact input/output alias with identical views is supported; partial overlap,
// overlapping rows and output aliasing affine parameters are unsupported.
// S8 -> FP16 DQ -> FP32 statistics/affine -> FP16 result -> S8 Q.
// RVV fuses DQ/statistics and affine/Q into two passes, retaining ordered
// reduction and both FP16 rounding boundaries. Q explicitly uses RNE and
// signed saturation; NaN maps to the output zero point.
template <typename in_type>
void spe_layernorm_quantize_nc(void *  in,
                               int64_t in_offset,
                               int64_t in_row_stride,
                               int64_t in_chan_stride,
                               void *  gamma,
                               int64_t gamma_offset,
                               void *  beta,
                               int64_t beta_offset,
                               void *  out,
                               int64_t out_offset,
                               int64_t out_row_stride,
                               int64_t out_chan_stride,
                               int64_t n,
                               int64_t c,
                               float   epsilon,
                               float   in_scale,
                               int32_t in_zero_point,
                               float   out_scale,
                               int32_t out_zero_point,
                               void *  workspace);

}  // namespace mlir::speir::spekernel_ext::rvv

namespace mlir::speir::spekernel_ext {

namespace ime1 {
// INT8 weights use [nc, kc, 16, 8]. Vector, bias and output are unpadded.
template <class V, class W, class Out, size_t epilogue_type>
typename MvSignature<V, W>::type
spe_mv_v2(V vec_view, W weight_view, const MvBias<W> * bias, Out * out, int64_t k, int64_t m, void * epilogue);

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
                          bool                   init_zero);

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
                                  bool                   init_zero);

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
                                 const void *                           epilogue);
}  // namespace ime1

namespace ime2 {

template <class Dst>
void spe_direct_conv2d_pack(const typename Dst::raw_elem_t * data_im,
                            Dst                              dst,
                            std::array<int64_t, 2>           i_size,
                            std::array<int64_t, 2>           i_stride,
                            std::array<int64_t, 2>           o_start,
                            std::array<int64_t, 3>           o_size,
                            int64_t                          pad_t,
                            int64_t                          pad_l,
                            int64_t                          input_channels,
                            const typename Dst::raw_elem_t * pad);

// IME2 uses the row-major inner tile of W to select the weight layout:
//   nb=1, kb=1   row-major [m][k] weights (no packing); the kernel picks its
//                own internal blocking.
//   nb=32, kb=8 (FP16) or kb=16 (INT8) packed weights [nc][kc][nb][kb] with
//                nc = ceil(m/nb) and kc = ceil(k/kb); the packer zero-pads
//                the k tail of every row block and the m tail rows of the
//                last row block. Only the leading m outputs are written.
template <class V, class W, class Out, size_t epilogue_type>
typename MvSignature<V, W>::type
spe_mv_v2(V vec_view, W weight_view, const MvBias<W> * bias, Out * out, int64_t k, int64_t m, void * epilogue);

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
                          bool                   init_zero);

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
                                  bool                   init_zero);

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
                                 const void *                           epilogue);

void spe_flash_acc_finalize_ime2_f16(const void *  acc,
                                     void *        dst,
                                     int64_t       dst_row_stride_bytes,
                                     int64_t       rows,
                                     int64_t       dv,
                                     int64_t       n_tiles,
                                     const float * l);

void spe_flash_pack_v_f16(ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>         src,
                          std::array<int64_t, 2>                           src_stride,
                          PackedPtr<_spe_fp16_, Tile2D_T<8, 32>, ColMajor> dst,
                          std::array<int64_t, 2>                           dst_stride,
                          int64_t                                          rows,
                          int64_t                                          cols);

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
                      bool                                      need_rescale);

template <>
void spe_flash_pv_acc<PackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>>>(
    ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>            lhs,
    std::array<int64_t, 2>                               lhs_stride,
    ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>            rhs,
    std::array<int64_t, 2>                               rhs_stride,
    PackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>> acc,
    std::array<int64_t, 2>                               acc_tile_stride,
    const float *                                        alpha,
    int64_t                                              m,
    int64_t                                              n,
    int64_t                                              kc,
    bool                                                 init_zero,
    bool                                                 need_rescale);

}  // namespace ime2
}  // namespace mlir::speir::spekernel_ext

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
                                  float   qk_scale = 1.0f);

template <typename AccTile>
void spe_flash_acc_rescale_f32(void * acc, int64_t rows, int64_t n_tiles, const float * alpha);

template <typename AccTile>
void spe_flash_acc_finalize_f16(const void *  acc,
                                void *        dst,
                                int64_t       dst_row_stride_bytes,
                                int64_t       rows,
                                int64_t       dv,
                                int64_t       n_tiles,
                                const float * l);

void spe_flash_pack_v_f16(ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>         src,
                          std::array<int64_t, 2>                           src_stride,
                          PackedPtr<_spe_fp16_, Tile2D_T<8, 32>, ColMajor> dst,
                          std::array<int64_t, 2>                           dst_stride,
                          int64_t                                          rows,
                          int64_t                                          cols);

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
                      bool                                      need_rescale);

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
                          bool                   init_zero);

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
                                  bool                   init_zero);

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
                                 const void *                           epilogue);

template <typename in_type, typename out_type>
std::enable_if_t<spekernel::is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_2d(
    in_type                data_im,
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
    const void *           pad);

template <typename in_type, typename out_type>
inline std::enable_if_t<!spekernel::is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_2d(
    in_type                data_im,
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
    const void *           pad) {
    static_assert(spekernel::is_row_major_tile<out_type> && !spekernel::has_col_major_outer<out_type>);
    auto [src, dst] = spekernel::pack_storage_views(data_im, packed_a);
    spe_im2col_pack_kslice_2d(src, i_stride_bytes, dst, packed_a_stride, i_size, o_size, m_start, m_count, kh, kw, sh,
                              sw, dh, dw, pad_t, pad_l, icg, k_begin, k_count, pad);
}

template <typename in_type, typename out_type>
std::enable_if_t<spekernel::is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_3d(
    in_type                data_im,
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
    const void *           pad);

template <typename in_type, typename out_type>
inline std::enable_if_t<!spekernel::is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_3d(
    in_type                data_im,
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
    const void *           pad) {
    static_assert(spekernel::is_row_major_tile<out_type> && !spekernel::has_col_major_outer<out_type>);
    auto [src, dst] = spekernel::pack_storage_views(data_im, packed_a);
    spe_im2col_pack_kslice_3d(src, i_stride_bytes, dst, packed_a_stride, i_size, o_size, m_start, m_count, kernel,
                              strides, dilations, pads, icg, k_begin, k_count, pad);
}

// Contiguous f32 scale preparation. Input/output encoding scales are scalars;
// weight_scale_count is 1 (broadcast) or channels. All pointers are positioned
// bases. The output has channels elements and must not overlap the inputs.
// The registered combination is <float, float>.
template <typename in_type, typename out_type>
void spe_col_scale(void *  in_scale,
                   void *  weight_scale,
                   void *  out_scale,
                   void *  col_scale,
                   int64_t channels,
                   int64_t weight_scale_count);

// Packed i8 weights to logical f16 HP bias/scale; registered <int8_t, _spe_fp16_>.
// shape=[groups*ceil(channels_per_group/NB),K0,K1,NB,K2], dense inside each
// NC block. in_nc_stride is in input elements. Quantization scales and optional
// bias are f32; weight_scale_count is 1 or groups*channels_per_group. Both
// outputs contain groups*channels_per_group elements without group tail pads.
// Pointers are positioned/aligned; outputs must not overlap inputs or each other.
template <typename T, typename C>
void spe_colsum_colscale_hp(void *                 weight,
                            void *                 bias,
                            void *                 in_scale,
                            void *                 weight_scale,
                            void *                 out_scale,
                            void *                 hp_bias,
                            void *                 hp_scale,
                            std::array<int64_t, 5> shape,
                            int64_t                in_nc_stride,
                            int64_t                groups,
                            int64_t                channels_per_group,
                            int64_t                weight_scale_count,
                            T                      in_zp,
                            T                      out_zp);

// Canonical packed weight [NC, K0, K1, NB, K2], contiguous within each NC
// block. Strides are elements of their respective tensor dtype; base pointers
// already include offsets. Output stores -zp*sum(W), including zero-padded NB.
template <typename T, typename C = int32_t>
void spe_colsum(void *                 in,
                void *                 out,
                std::array<int64_t, 5> in_shape,
                int64_t                in_nc_stride,
                int64_t                out_nc_stride,
                int64_t                nb,
                T                      zp);

// Quantized v2 pooling has the same row-table contract as float pooling.
// Geometry strides are elements; parameters describe scalar boundary encodings.
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_avg_quantize_nc(const T * const * input_rows,
                                void *            out,
                                int64_t           input_row_count,
                                int64_t           valid_w_begin,
                                int64_t           valid_w_end,
                                int64_t           iw_stride,
                                int64_t           cin,
                                int64_t           oh,
                                int64_t           ow,
                                int64_t           oh_stride,
                                int64_t           ow_stride,
                                int64_t           count_include_pad,
                                float             in_scale,
                                int32_t           in_zero_point,
                                float             out_scale,
                                int32_t           out_zero_point);

template <typename T>
void spe_rotary_non_interleaved(const void * src,
                                const void * cos_ptr,
                                const void * sin_ptr,
                                void *       dst,
                                int64_t      rows,
                                int64_t      src_row_stride_bytes,
                                int64_t      dst_row_stride_bytes,
                                int64_t      cos_row_stride_bytes,
                                int64_t      sin_row_stride_bytes,
                                int64_t      half,
                                int64_t      tail_bytes);

}  // namespace mlir::speir::spekernel_ext::scalar

namespace mlir::speir::spekernel_ext::rvv {

// Same shapes, positioned pointers and element strides as the scalar kernels.
template <typename in_type, typename out_type>
void spe_col_scale(void *  in_scale,
                   void *  weight_scale,
                   void *  out_scale,
                   void *  col_scale,
                   int64_t channels,
                   int64_t weight_scale_count);

template <typename T, typename C = int32_t>
void spe_colsum(void *                 in,
                void *                 out,
                std::array<int64_t, 5> in_shape,
                int64_t                in_nc_stride,
                int64_t                out_nc_stride,
                int64_t                nb,
                T                      zp);

template <typename T, typename C>
void spe_colsum_colscale_hp(void *                 weight,
                            void *                 bias,
                            void *                 in_scale,
                            void *                 weight_scale,
                            void *                 out_scale,
                            void *                 hp_bias,
                            void *                 hp_scale,
                            std::array<int64_t, 5> shape,
                            int64_t                in_nc_stride,
                            int64_t                groups,
                            int64_t                channels_per_group,
                            int64_t                weight_scale_count,
                            T                      in_zp,
                            T                      out_zp);

// Quantized v2 pooling has the same row-table contract as float pooling.
// Geometry strides are elements; parameters describe scalar boundary encodings.
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_avg_quantize_nc(const T * const * input_rows,
                                void *            out,
                                int64_t           input_row_count,
                                int64_t           valid_w_begin,
                                int64_t           valid_w_end,
                                int64_t           iw_stride,
                                int64_t           cin,
                                int64_t           oh,
                                int64_t           ow,
                                int64_t           oh_stride,
                                int64_t           ow_stride,
                                int64_t           count_include_pad,
                                float             in_scale,
                                int32_t           in_zero_point,
                                float             out_scale,
                                int32_t           out_zero_point);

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
                          bool                   init_zero);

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
                                 const void *                           epilogue);

template <typename in_type, typename out_type>
std::enable_if_t<spekernel::is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_2d(
    in_type                data_im,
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
    const void *           pad);

template <typename in_type, typename out_type>
inline std::enable_if_t<!spekernel::is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_2d(
    in_type                data_im,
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
    const void *           pad) {
    static_assert(spekernel::is_row_major_tile<out_type> && !spekernel::has_col_major_outer<out_type>);
    auto [src, dst] = spekernel::pack_storage_views(data_im, packed_a);
    spe_im2col_pack_kslice_2d(src, i_stride_bytes, dst, packed_a_stride, i_size, o_size, m_start, m_count, kh, kw, sh,
                              sw, dh, dw, pad_t, pad_l, icg, k_begin, k_count, pad);
}

template <typename in_type, typename out_type>
std::enable_if_t<spekernel::is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_3d(
    in_type                data_im,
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
    const void *           pad);

template <typename in_type, typename out_type>
inline std::enable_if_t<!spekernel::is_pack_storage<in_type, out_type>> spe_im2col_pack_kslice_3d(
    in_type                data_im,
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
    const void *           pad) {
    static_assert(spekernel::is_row_major_tile<out_type> && !spekernel::has_col_major_outer<out_type>);
    auto [src, dst] = spekernel::pack_storage_views(data_im, packed_a);
    spe_im2col_pack_kslice_3d(src, i_stride_bytes, dst, packed_a_stride, i_size, o_size, m_start, m_count, kernel,
                              strides, dilations, pads, icg, k_begin, k_count, pad);
}

bool spe_flash_online_softmax_f16(void *  scores_io,
                                  int64_t rows,
                                  int64_t valid_cols,
                                  int64_t cols_pad,
                                  int64_t cols_stride,
                                  float * m_io,
                                  float * l_io,
                                  float * alpha_out,
                                  bool    first_block,
                                  float   qk_scale = 1.0f);

void spe_flash_acc_rescale_ime2_f32(void * acc, int64_t rows, int64_t n_tiles, const float * alpha);

void spe_flash_acc_finalize_ime2_f16(const void *  acc,
                                     void *        dst,
                                     int64_t       dst_row_stride_bytes,
                                     int64_t       rows,
                                     int64_t       dv,
                                     int64_t       n_tiles,
                                     const float * l);

template <typename T>
void spe_rotary_non_interleaved(const void * src,
                                const void * cos_ptr,
                                const void * sin_ptr,
                                void *       dst,
                                int64_t      rows,
                                int64_t      src_row_stride_bytes,
                                int64_t      dst_row_stride_bytes,
                                int64_t      cos_row_stride_bytes,
                                int64_t      sin_row_stride_bytes,
                                int64_t      half,
                                int64_t      tail_bytes);

}  // namespace mlir::speir::spekernel_ext::rvv
