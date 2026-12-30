// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "contrib_ops/patch_embed.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <typeindex>

#if defined(__riscv_v_intrinsic)
#include "riscv_vector.h"
#endif

#include "contrib_ops/tensor_layout.h"
#include "spe_kernel_data_types.h"

namespace mlir::speir::speoperator::patch_embed_detail {
namespace {

using namespace ::mlir::speir;
namespace sk = ::mlir::speir::spekernel;

inline int64_t CeilDiv(int64_t a, int64_t b) {
    return a == 0 ? 0 : (a - 1) / b + 1;
}

inline bool CheckedMul(int64_t a, int64_t b, int64_t * out) {
    if (a < 0 || b < 0 || (a > 0 && b > std::numeric_limits<int64_t>::max() / a)) {
        return false;
    }
    *out = a * b;
    return true;
}

template <typename T, int MB, int NB, int KB>
sk::spe_mmt4d_function_def SelectFloatingMmt4d(uint64_t arch, bool perm_inner, size_t epilogue) {
    if (perm_inner) {
        return sk::get_spe_mmt4d_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D_T<NB, KB>>,
                                             PackedPtr<T, Tile2D<1, 1>>>(arch, epilogue);
    }
    return sk::get_spe_mmt4d_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D<NB, KB>>,
                                         PackedPtr<T, Tile2D<1, 1>>>(arch, epilogue);
}

template <typename T, int MB, int NB, int KB>
sk::spe_mmt4d_add_function_def SelectFloatingMmt4dAdd(uint64_t arch, bool perm_inner, size_t epilogue) {
    if (perm_inner) {
        return sk::get_spe_mmt4d_add_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D_T<NB, KB>>,
                                                 PackedPtr<T, Tile2D<1, 1>>>(arch, epilogue);
    }
    return sk::get_spe_mmt4d_add_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D<NB, KB>>,
                                             PackedPtr<T, Tile2D<1, 1>>>(arch, epilogue);
}

template <int MB, int NB, int KB>
sk::spe_mmt4d_function_def ResolveMmt4dBlock(uint64_t arch, DLDataType dtype, bool perm_inner, size_t epilogue) {
    if (dtype == ::spacemit::core::dtype::kFloat16) {
        return SelectFloatingMmt4d<_spe_fp16_, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    if (dtype == ::spacemit::core::dtype::kFloat32) {
        return SelectFloatingMmt4d<float, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    return nullptr;
}

template <int MB, int NB, int KB>
sk::spe_mmt4d_add_function_def ResolveMmt4dAddBlock(uint64_t arch, DLDataType dtype, bool perm_inner, size_t epilogue) {
    if (dtype == ::spacemit::core::dtype::kFloat16) {
        return SelectFloatingMmt4dAdd<_spe_fp16_, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    if (dtype == ::spacemit::core::dtype::kFloat32) {
        return SelectFloatingMmt4dAdd<float, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    return nullptr;
}

sk::spe_mmt4d_function_def
ResolveMmt4d(uint64_t arch, DLDataType dtype, int64_t mb, int64_t nb, int64_t kb, bool perm_inner, size_t epilogue) {
    if (mb == 16 && nb == 32 && kb == 8) {
        return ResolveMmt4dBlock<16, 32, 8>(arch, dtype, perm_inner, epilogue);
    }
    if (mb == 8 && nb == 32 && kb == 8) {
        return ResolveMmt4dBlock<8, 32, 8>(arch, dtype, perm_inner, epilogue);
    }
    if (mb == 8 && nb == 16 && kb == 8) {
        return ResolveMmt4dBlock<8, 16, 8>(arch, dtype, perm_inner, epilogue);
    }
    return nullptr;
}

sk::spe_mmt4d_add_function_def
ResolveMmt4dAdd(uint64_t arch, DLDataType dtype, int64_t mb, int64_t nb, int64_t kb, bool perm_inner, size_t epilogue) {
    if (mb == 16 && nb == 32 && kb == 8) {
        return ResolveMmt4dAddBlock<16, 32, 8>(arch, dtype, perm_inner, epilogue);
    }
    if (mb == 8 && nb == 32 && kb == 8) {
        return ResolveMmt4dAddBlock<8, 32, 8>(arch, dtype, perm_inner, epilogue);
    }
    if (mb == 8 && nb == 16 && kb == 8) {
        return ResolveMmt4dAddBlock<8, 16, 8>(arch, dtype, perm_inner, epilogue);
    }
    return nullptr;
}

sk::spe_pack_function_def ResolvePackA(uint64_t arch, DLDataType dtype, int64_t mb, int64_t kb) {
    const int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
    if (kb != 8) {
        return nullptr;
    }
    if (mb == 16 && bytes == 2) {
        return sk::get_spe_pack_function_v2(
            arch, typeid(sk::spe_pack_storage_t<PackedPtr<uint16_t, Tile2D<16, 8>, RowMajor>>));
    }
    if (mb == 8 && bytes == 2) {
        return sk::get_spe_pack_function_v2(
            arch, typeid(sk::spe_pack_storage_t<PackedPtr<uint16_t, Tile2D<8, 8>, RowMajor>>));
    }
    if (mb == 8 && bytes == 4) {
        return sk::get_spe_pack_function_v2(
            arch, typeid(sk::spe_pack_storage_t<PackedPtr<uint32_t, Tile2D<8, 8>, RowMajor>>));
    }
    return nullptr;
}

// Compute contiguous byte offset for row `token` and column `col` of a rank-2/3/4
// output or residual tensor (whose innermost axis is unit-stride Cout).
inline int64_t ViewRowOffset(const TensorViewMeta & v, int64_t token, int64_t col, int64_t elem_bytes) {
    if (v.compact) {
        return token * v.row_stride + col * elem_bytes;
    }
    int64_t off = col * elem_bytes;
    int64_t rem = token;
    for (int64_t axis = v.rank - 2; axis >= 0; --axis) {
        const int64_t d   = v.dims[axis];
        const int64_t idx = rem % d;
        rem /= d;
        off += idx * v.strides_bytes[axis];
    }
    return off;
}

// Maximum number of consecutive token rows starting at `start` (bounded by `end`)
// that advance by uniform stride `v.row_stride`.
inline int64_t ViewRowRun(const TensorViewMeta & v, int64_t start, int64_t end) {
    if (v.compact || start >= end) {
        return end - start;
    }
    int64_t       run  = 1;
    const int64_t base = ViewRowOffset(v, start, 0, 1);
    while (start + run < end && ViewRowOffset(v, start + run, 0, 1) == base + run * v.row_stride) {
        ++run;
    }
    return run;
}

bool ParseViewMeta(const DLTensor & t,
                   int64_t          expected_rank,
                   int64_t          oc,
                   int64_t          elem_bytes,
                   bool             is_output,
                   TensorViewMeta * out) {
    if (t.ndim != expected_rank || t.ndim < 2 || t.ndim > 4 || !t.shape) {
        return false;
    }
    int64_t byte_strides[4]{};
    if (!tensor_detail::ReadByteStrides(t, byte_strides, is_output)) {
        return false;
    }
    if (t.shape[t.ndim - 1] != oc || byte_strides[t.ndim - 1] != elem_bytes) {
        return false;
    }
    out->rank               = t.ndim;
    out->row_stride         = byte_strides[t.ndim - 2];
    out->compact            = true;
    int64_t expected_stride = elem_bytes;
    for (int64_t axis = t.ndim - 1; axis >= 0; --axis) {
        out->dims[axis]          = t.shape[axis];
        out->strides_bytes[axis] = byte_strides[axis];
        if (t.shape[axis] > 1 && byte_strides[axis] != expected_stride) {
            out->compact = false;
        }
        expected_stride *= t.shape[axis];
    }
    return true;
}

// Map an intra-image token index `p` (0 <= p < hp * wp) to its 2D patch grid
// coordinate `(r, c)` under optional hierarchical `merge_factors`.
inline void DecodePatchCoord(const Context & ctx, int64_t p, int64_t * r_out, int64_t * c_out) {
    const auto & a = ctx.attributes;
    if (a.merge_depth == 0) {
        *r_out = p / ctx.wp;
        *c_out = p % ctx.wp;
        return;
    }
    const int64_t block_idx = p / ctx.block_area;
    int64_t       rem       = p % ctx.block_area;
    const int64_t hb        = block_idx / ctx.wb;
    const int64_t wb        = block_idx % ctx.wb;
    int64_t       sub_h     = a.mh;
    int64_t       sub_w     = a.mw;
    int64_t       local_r   = 0;
    int64_t       local_c   = 0;
    for (int64_t lvl = 0; lvl < a.merge_depth; ++lvl) {
        const int64_t fh = a.merge_h[lvl];
        const int64_t fw = a.merge_w[lvl];
        sub_h /= fh;
        sub_w /= fw;
        const int64_t sub_area = sub_h * sub_w;
        const int64_t cell     = rem / sub_area;
        rem %= sub_area;
        const int64_t ih = cell / fw;
        const int64_t iw = cell % fw;
        local_r += ih * sub_h;
        local_c += iw * sub_w;
    }
    *r_out = hb * a.mh + local_r;
    *c_out = wb * a.mw + local_c;
}

// Vectorized/scalar conversion helpers for contiguous lines.
inline void ConvertU8LineWithScalarLutFp16(const uint8_t * src, const uint16_t * lut, uint16_t * dst, int64_t count) {
    int64_t i = 0;
#if defined(__riscv_v_intrinsic)
    for (; i < count;) {
        const size_t      vl   = __riscv_vsetvl_e8m1(static_cast<size_t>(count - i));
        const vuint8m1_t  u8   = __riscv_vle8_v_u8m1(src + i, vl);
        const vuint16m2_t idx  = __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(u8, vl), 1, vl);
        const vuint16m2_t vals = __riscv_vluxei16_v_u16m2(lut, idx, vl);
        __riscv_vse16_v_u16m2(dst + i, vals, vl);
        i += static_cast<int64_t>(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = lut[src[i]];
    }
#endif
}

inline void ConvertU8LineWithScalarLutFp32(const uint8_t * src, const float * lut, float * dst, int64_t count) {
    int64_t i = 0;
#if defined(__riscv_v_intrinsic)
    for (; i < count;) {
        const size_t       vl   = __riscv_vsetvl_e8m1(static_cast<size_t>(count - i));
        const vuint8m1_t   u8   = __riscv_vle8_v_u8m1(src + i, vl);
        const vuint32m4_t  idx  = __riscv_vsll_vx_u32m4(__riscv_vzext_vf4_u32m4(u8, vl), 2, vl);
        const vfloat32m4_t vals = __riscv_vluxei32_v_f32m4(lut, idx, vl);
        __riscv_vse32_v_f32m4(dst + i, vals, vl);
        i += static_cast<int64_t>(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = lut[src[i]];
    }
#endif
}

inline void ConvertF32LineToFp16(const float * src, _spe_fp16_ * dst, int64_t count) {
    int64_t i = 0;
#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh)
    auto * out_f16 = reinterpret_cast<_Float16 *>(dst);
    for (; i < count;) {
        const size_t       vl = __riscv_vsetvl_e16m2(static_cast<size_t>(count - i));
        const vfloat32m4_t vf = __riscv_vle32_v_f32m4(src + i, vl);
        const vfloat16m2_t vh = __riscv_vfncvt_f_f_w_f16m2(vf, vl);
        __riscv_vse16_v_f16m2(out_f16 + i, vh, vl);
        i += static_cast<int64_t>(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = static_cast<_spe_fp16_>(src[i]);
    }
#endif
}

template <typename ComputeT>
void GatherPatchRowNhwc(const Context & ctx,
                        const uint8_t * x_base,
                        const void *    lut_ptr,
                        int64_t         token_idx,
                        ComputeT *      dst) {
    const auto &  a     = ctx.attributes;
    const int64_t batch = token_idx / ctx.tokens_per_image;
    const int64_t p     = token_idx % ctx.tokens_per_image;
    int64_t       r = 0, c = 0;
    DecodePatchCoord(ctx, p, &r, &c);

    const int64_t   sx0      = ctx.x_strides_bytes[0];
    const int64_t   sx1      = ctx.x_strides_bytes[1];
    const int64_t   sx2      = ctx.x_strides_bytes[2];
    const int64_t   sx3      = ctx.x_strides_bytes[3];
    const uint8_t * patch_p0 = x_base + batch * sx0 + (r * a.ph) * sx1 + (c * a.pw) * sx2;
    const int64_t   line_len = a.pw * a.ic;

    if (ctx.x_dtype == ::spacemit::core::dtype::kUInt8) {
        const bool contig = (sx3 == 1 && sx2 == a.ic);
        if (a.has_lut) {
            const auto * lut = static_cast<const ComputeT *>(lut_ptr);
            for (int64_t kh = 0; kh < a.ph; ++kh) {
                const uint8_t * row_p = patch_p0 + kh * sx1;
                ComputeT *      out_p = dst + kh * line_len;
                if (contig && ctx.lut_rows == 1) {
                    if constexpr (sizeof(ComputeT) == 2) {
                        ConvertU8LineWithScalarLutFp16(row_p, reinterpret_cast<const uint16_t *>(lut),
                                                       reinterpret_cast<uint16_t *>(out_p), line_len);
                    } else {
                        ConvertU8LineWithScalarLutFp32(row_p, reinterpret_cast<const float *>(lut),
                                                       reinterpret_cast<float *>(out_p), line_len);
                    }
                } else if (contig) {
                    for (int64_t kw = 0; kw < a.pw; ++kw) {
                        const uint8_t * px = row_p + kw * a.ic;
                        ComputeT *      ox = out_p + kw * a.ic;
                        for (int64_t ch = 0; ch < a.ic; ++ch) {
                            ox[ch] = lut[ch * 256 + px[ch]];
                        }
                    }
                } else {
                    for (int64_t kw = 0; kw < a.pw; ++kw) {
                        for (int64_t ch = 0; ch < a.ic; ++ch) {
                            const uint8_t u       = row_p[kw * sx2 + ch * sx3];
                            const int64_t row     = (ctx.lut_rows == 1) ? 0 : ch;
                            out_p[kw * a.ic + ch] = lut[row * 256 + u];
                        }
                    }
                }
            }
        } else {
            for (int64_t kh = 0; kh < a.ph; ++kh) {
                const uint8_t * row_p = patch_p0 + kh * sx1;
                ComputeT *      out_p = dst + kh * line_len;
                if (contig) {
                    for (int64_t i = 0; i < line_len; ++i) {
                        out_p[i] = static_cast<ComputeT>(static_cast<float>(row_p[i]));
                    }
                } else {
                    for (int64_t kw = 0; kw < a.pw; ++kw) {
                        for (int64_t ch = 0; ch < a.ic; ++ch) {
                            out_p[kw * a.ic + ch] =
                                static_cast<ComputeT>(static_cast<float>(row_p[kw * sx2 + ch * sx3]));
                        }
                    }
                }
            }
        }
        return;
    }

    if constexpr (sizeof(ComputeT) == 2) {
        if (ctx.x_dtype == ::spacemit::core::dtype::kFloat32) {
            const bool contig = (sx3 == 4 && sx2 == a.ic * 4);
            for (int64_t kh = 0; kh < a.ph; ++kh) {
                const uint8_t * row_p = patch_p0 + kh * sx1;
                ComputeT *      out_p = dst + kh * line_len;
                if (contig) {
                    ConvertF32LineToFp16(reinterpret_cast<const float *>(row_p), reinterpret_cast<_spe_fp16_ *>(out_p),
                                         line_len);
                } else {
                    for (int64_t kw = 0; kw < a.pw; ++kw) {
                        for (int64_t ch = 0; ch < a.ic; ++ch) {
                            float v;
                            std::memcpy(&v, row_p + kw * sx2 + ch * sx3, sizeof(v));
                            out_p[kw * a.ic + ch] = static_cast<ComputeT>(v);
                        }
                    }
                }
            }
            return;
        }
    }

    // Same dtype NHWC copy (FP16->FP16 or FP32->FP32).
    const int64_t elem_b = static_cast<int64_t>(sizeof(ComputeT));
    const bool    contig = (sx3 == elem_b && sx2 == a.ic * elem_b);
    for (int64_t kh = 0; kh < a.ph; ++kh) {
        const uint8_t * row_p = patch_p0 + kh * sx1;
        ComputeT *      out_p = dst + kh * line_len;
        if (contig) {
            std::memcpy(out_p, row_p, static_cast<size_t>(line_len) * sizeof(ComputeT));
        } else {
            for (int64_t kw = 0; kw < a.pw; ++kw) {
                for (int64_t ch = 0; ch < a.ic; ++ch) {
                    std::memcpy(out_p + kw * a.ic + ch, row_p + kw * sx2 + ch * sx3, sizeof(ComputeT));
                }
            }
        }
    }
}

template <typename ComputeT>
void GatherPatchRowNchw(const Context & ctx,
                        const uint8_t * x_base,
                        const void *    lut_ptr,
                        int64_t         token_idx,
                        ComputeT *      dst) {
    const auto &  a     = ctx.attributes;
    const int64_t batch = token_idx / ctx.tokens_per_image;
    const int64_t p     = token_idx % ctx.tokens_per_image;
    int64_t       r = 0, c = 0;
    DecodePatchCoord(ctx, p, &r, &c);

    const int64_t   sx0        = ctx.x_strides_bytes[0];
    const int64_t   sx1        = ctx.x_strides_bytes[1];
    const int64_t   sx2        = ctx.x_strides_bytes[2];
    const int64_t   sx3        = ctx.x_strides_bytes[3];
    const uint8_t * batch_base = x_base + batch * sx0 + (r * a.ph) * sx2 + (c * a.pw) * sx3;
    const int64_t   patch_area = a.ph * a.pw;

    if (ctx.x_dtype == ::spacemit::core::dtype::kUInt8) {
        const bool contig = (sx3 == 1);
        for (int64_t ch = 0; ch < a.ic; ++ch) {
            const uint8_t * ch_base = batch_base + ch * sx1;
            ComputeT *      ch_dst  = dst + ch * patch_area;
            if (a.has_lut) {
                const int64_t    lut_row = (ctx.lut_rows == 1) ? 0 : ch;
                const ComputeT * lut     = static_cast<const ComputeT *>(lut_ptr) + lut_row * 256;
                for (int64_t kh = 0; kh < a.ph; ++kh) {
                    const uint8_t * row_p = ch_base + kh * sx2;
                    ComputeT *      out_p = ch_dst + kh * a.pw;
                    if (contig) {
                        if constexpr (sizeof(ComputeT) == 2) {
                            ConvertU8LineWithScalarLutFp16(row_p, reinterpret_cast<const uint16_t *>(lut),
                                                           reinterpret_cast<uint16_t *>(out_p), a.pw);
                        } else {
                            ConvertU8LineWithScalarLutFp32(row_p, reinterpret_cast<const float *>(lut),
                                                           reinterpret_cast<float *>(out_p), a.pw);
                        }
                    } else {
                        for (int64_t kw = 0; kw < a.pw; ++kw) {
                            out_p[kw] = lut[row_p[kw * sx3]];
                        }
                    }
                }
            } else {
                for (int64_t kh = 0; kh < a.ph; ++kh) {
                    const uint8_t * row_p = ch_base + kh * sx2;
                    ComputeT *      out_p = ch_dst + kh * a.pw;
                    for (int64_t kw = 0; kw < a.pw; ++kw) {
                        out_p[kw] = static_cast<ComputeT>(static_cast<float>(row_p[kw * sx3]));
                    }
                }
            }
        }
        return;
    }

    if constexpr (sizeof(ComputeT) == 2) {
        if (ctx.x_dtype == ::spacemit::core::dtype::kFloat32) {
            const bool contig = (sx3 == 4);
            for (int64_t ch = 0; ch < a.ic; ++ch) {
                const uint8_t * ch_base = batch_base + ch * sx1;
                ComputeT *      ch_dst  = dst + ch * patch_area;
                for (int64_t kh = 0; kh < a.ph; ++kh) {
                    const uint8_t * row_p = ch_base + kh * sx2;
                    ComputeT *      out_p = ch_dst + kh * a.pw;
                    if (contig) {
                        ConvertF32LineToFp16(reinterpret_cast<const float *>(row_p),
                                             reinterpret_cast<_spe_fp16_ *>(out_p), a.pw);
                    } else {
                        for (int64_t kw = 0; kw < a.pw; ++kw) {
                            float v;
                            std::memcpy(&v, row_p + kw * sx3, sizeof(v));
                            out_p[kw] = static_cast<ComputeT>(v);
                        }
                    }
                }
            }
            return;
        }
    }

    // Same dtype NCHW copy (FP16->FP16 or FP32->FP32).
    const int64_t elem_b = static_cast<int64_t>(sizeof(ComputeT));
    const bool    contig = (sx3 == elem_b);
    for (int64_t ch = 0; ch < a.ic; ++ch) {
        const uint8_t * ch_base = batch_base + ch * sx1;
        ComputeT *      ch_dst  = dst + ch * patch_area;
        for (int64_t kh = 0; kh < a.ph; ++kh) {
            const uint8_t * row_p = ch_base + kh * sx2;
            ComputeT *      out_p = ch_dst + kh * a.pw;
            if (contig) {
                std::memcpy(out_p, row_p, static_cast<size_t>(a.pw) * sizeof(ComputeT));
            } else {
                for (int64_t kw = 0; kw < a.pw; ++kw) {
                    std::memcpy(out_p + kw, row_p + kw * sx3, sizeof(ComputeT));
                }
            }
        }
    }
}

void GatherPatchTile(const Context & ctx,
                     const uint8_t * x_base,
                     const void *    lut_ptr,
                     int64_t         m_start,
                     int64_t         rows,
                     uint8_t *       a_raw) {
    if (ctx.compute_bytes == 2) {
        auto * dst = reinterpret_cast<_spe_fp16_ *>(a_raw);
        if (ctx.attributes.nhwc) {
            for (int64_t r = 0; r < rows; ++r) {
                GatherPatchRowNhwc<_spe_fp16_>(ctx, x_base, lut_ptr, m_start + r, dst + r * ctx.k);
            }
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                GatherPatchRowNchw<_spe_fp16_>(ctx, x_base, lut_ptr, m_start + r, dst + r * ctx.k);
            }
        }
    } else {
        auto * dst = reinterpret_cast<float *>(a_raw);
        if (ctx.attributes.nhwc) {
            for (int64_t r = 0; r < rows; ++r) {
                GatherPatchRowNhwc<float>(ctx, x_base, lut_ptr, m_start + r, dst + r * ctx.k);
            }
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                GatherPatchRowNchw<float>(ctx, x_base, lut_ptr, m_start + r, dst + r * ctx.k);
            }
        }
    }
}

}  // namespace

const char * Select(const Attributes & attributes,
                    DLDataType         compute_dtype,
                    DLDataType         out_dtype,
                    uint64_t           arch,
                    Selection *        out) {
    if (!out) {
        return "null patch_embed selection output";
    }
    if (compute_dtype != out_dtype ||
        (compute_dtype != ::spacemit::core::dtype::kFloat16 && compute_dtype != ::spacemit::core::dtype::kFloat32)) {
        return "Stage-1 patch_embed supports FP16 and FP32 compute/output only";
    }
    if (attributes.ph <= 0 || attributes.pw <= 0 || attributes.ic <= 0 || attributes.oc <= 0 || attributes.mb <= 0 ||
        attributes.nb <= 0 || attributes.kb <= 0 || attributes.mh <= 0 || attributes.mw <= 0 ||
        attributes.merge_depth < 0 || attributes.merge_depth > kMaxMergeDepth || attributes.output_kind < 0 ||
        attributes.output_kind > 2) {
        return "invalid patch_embed attributes";
    }
    Kernels kernels{};
    kernels.pack_a = ResolvePackA(arch, compute_dtype, attributes.mb, attributes.kb);
    if (!kernels.pack_a) {
        return "missing patch_embed pack_a kernel";
    }
    if (attributes.has_residual) {
        kernels.matrix_add = ResolveMmt4dAdd(arch, compute_dtype, attributes.mb, attributes.nb, attributes.kb,
                                             attributes.perm_inner, attributes.epilogue);
        if (!kernels.matrix_add) {
            return "missing patch_embed mmt4d_add kernel";
        }
    } else {
        kernels.matrix = ResolveMmt4d(arch, compute_dtype, attributes.mb, attributes.nb, attributes.kb,
                                      attributes.perm_inner, attributes.epilogue);
        if (!kernels.matrix) {
            return "missing patch_embed mmt4d kernel";
        }
    }
    out->attributes    = attributes;
    out->compute_dtype = compute_dtype;
    out->out_dtype     = out_dtype;
    out->kernels       = kernels;
    return nullptr;
}

const char * BindPlan(const Selection &                     selection,
                      const DLTensor *                      inputs,
                      int64_t                               input_size,
                      const DLTensor &                      output,
                      int64_t                               workers,
                      workspace_detail::Prepared<Context> * result) {
    if (!inputs || !result || workers <= 0) {
        return "invalid patch_embed bind arguments";
    }
    const auto &  a               = selection.attributes;
    const int64_t expected_inputs = 4 + (a.has_lut ? 1 : 0) + (a.has_residual ? 1 : 0);
    if (input_size != expected_inputs) {
        return "patch_embed input count mismatch";
    }

    const DLTensor & x = inputs[0];
    const DLTensor & w = inputs[1];
    const DLTensor & b = inputs[2];
    const DLTensor & p = inputs[3];

    if (x.ndim != 4 || !x.shape) {
        return "patch_embed input x must be rank-4";
    }
    const bool valid_x_dtype =
        x.dtype == selection.compute_dtype || x.dtype == ::spacemit::core::dtype::kUInt8 ||
        (x.dtype == ::spacemit::core::dtype::kFloat32 && selection.compute_dtype == ::spacemit::core::dtype::kFloat16);
    if (!valid_x_dtype || w.dtype != selection.compute_dtype || b.dtype != ::spacemit::core::dtype::kFloat32 ||
        p.dtype != selection.compute_dtype || output.dtype != selection.out_dtype) {
        return "patch_embed tensor dtype mismatch";
    }

    const int64_t n     = x.shape[0];
    const int64_t c     = a.nhwc ? x.shape[3] : x.shape[1];
    const int64_t h     = a.nhwc ? x.shape[1] : x.shape[2];
    const int64_t w_dim = a.nhwc ? x.shape[2] : x.shape[3];
    if (n <= 0 || h <= 0 || w_dim <= 0 || c != a.ic) {
        return "patch_embed input spatial/channel dimensions invalid";
    }
    int64_t stride_h = 0, stride_w = 0;
    if (!CheckedMul(a.ph, a.mh, &stride_h) || !CheckedMul(a.pw, a.mw, &stride_w)) {
        return "patch_embed stride overflow";
    }
    if ((h % stride_h) != 0 || (w_dim % stride_w) != 0) {
        return "patch_embed input height/width not divisible by patch_size * merge_factors";
    }

    const int64_t hp               = h / a.ph;
    const int64_t wp               = w_dim / a.pw;
    int64_t       tokens_per_image = 0, total_tokens = 0, area = 0, k = 0;
    if (!CheckedMul(hp, wp, &tokens_per_image) || !CheckedMul(n, tokens_per_image, &total_tokens) ||
        !CheckedMul(a.ph, a.pw, &area) || !CheckedMul(a.ic, area, &k)) {
        return "patch_embed geometry overflow";
    }
    const int64_t nc     = CeilDiv(a.oc, a.nb);
    const int64_t kc     = CeilDiv(k, a.kb);
    const int64_t inner0 = a.perm_inner ? a.kb : a.nb;
    const int64_t inner1 = a.perm_inner ? a.nb : a.kb;

    if (a.nhwc) {
        if (w.ndim != 5 || !w.shape || w.shape[0] != 1 || w.shape[1] != nc || w.shape[2] != kc ||
            w.shape[3] != inner0 || w.shape[4] != inner1) {
            return "patch_embed NHWC packed weight shape mismatch";
        }
    } else {
        if (w.ndim != 4 || !w.shape || w.shape[0] != nc || w.shape[1] != kc || w.shape[2] != inner0 ||
            w.shape[3] != inner1) {
            return "patch_embed NCHW packed weight shape mismatch";
        }
    }
    if (b.ndim != 1 || !b.shape || b.shape[0] != a.oc) {
        return "patch_embed bias shape mismatch";
    }
    if (p.ndim != 1 || !p.shape || p.shape[0] < 1) {
        return "patch_embed pad shape mismatch";
    }

    Context ctx{};
    ctx.attributes       = a;
    ctx.kernels          = selection.kernels;
    ctx.x_dtype          = x.dtype;
    ctx.compute_dtype    = selection.compute_dtype;
    ctx.out_dtype        = selection.out_dtype;
    ctx.compute_bytes    = ::spacemit::core::DTypeBytes(selection.compute_dtype);
    ctx.out_bytes        = ::spacemit::core::DTypeBytes(selection.out_dtype);
    ctx.batch            = n;
    ctx.height           = h;
    ctx.width            = w_dim;
    ctx.hp               = hp;
    ctx.wp               = wp;
    ctx.hb               = hp / a.mh;
    ctx.wb               = wp / a.mw;
    ctx.block_area       = a.mh * a.mw;
    ctx.tokens_per_image = tokens_per_image;
    ctx.total_tokens     = total_tokens;
    ctx.k                = k;
    ctx.kc               = kc;
    ctx.nc               = nc;

    if (!tensor_detail::ReadByteStrides(x, ctx.x_strides_bytes, /*output=*/false)) {
        return "patch_embed invalid input x strides";
    }

    const int64_t expected_out_rank = (a.output_kind == 1) ? 2 : (a.output_kind == 0 ? 3 : 4);
    if (!ParseViewMeta(output, expected_out_rank, a.oc, ctx.out_bytes, /*is_output=*/true, &ctx.out_view)) {
        return "patch_embed output layout mismatch";
    }
    if (a.output_kind == 0 && (output.shape[0] != n || output.shape[1] != tokens_per_image)) {
        return "patch_embed NLC output shape mismatch";
    }
    if (a.output_kind == 1 && output.shape[0] != total_tokens) {
        return "patch_embed LC output shape mismatch";
    }
    if (a.output_kind == 2 &&
        (a.merge_depth != 0 || output.shape[0] != n || output.shape[1] != hp || output.shape[2] != wp)) {
        return "patch_embed NHWC output shape mismatch";
    }

    int64_t slot = 4;
    if (a.has_lut) {
        if (x.dtype != ::spacemit::core::dtype::kUInt8) {
            return "patch_embed has_lut requires UINT8 x";
        }
        const DLTensor & lut = inputs[slot];
        if (lut.dtype != selection.compute_dtype || lut.ndim != 2 || !lut.shape ||
            (lut.shape[0] != 1 && lut.shape[0] != a.ic) || lut.shape[1] != 256) {
            return "patch_embed norm_lut shape/dtype mismatch";
        }
        ctx.lut_rows = lut.shape[0];
        ctx.lut_slot = slot++;
    }
    if (a.has_residual) {
        const DLTensor & res = inputs[slot];
        if (res.dtype != selection.out_dtype ||
            !ParseViewMeta(res, expected_out_rank, a.oc, ctx.out_bytes, /*is_output=*/false, &ctx.res_view)) {
            return "patch_embed residual layout mismatch";
        }
        for (int64_t axis = 0; axis < expected_out_rank; ++axis) {
            if (res.shape[axis] != output.shape[axis]) {
                return "patch_embed residual shape disagrees with output";
            }
        }
        ctx.residual_slot = slot++;
    }

    ctx.a_block_bytes = a.mb * a.kb * ctx.compute_bytes;
    ctx.a_row_bytes   = kc * ctx.a_block_bytes;
    ctx.b_block_bytes = a.nb * a.kb * ctx.compute_bytes;
    ctx.b_row_bytes   = kc * ctx.b_block_bytes;

    ctx.m_blocks = CeilDiv(total_tokens, a.mb);
    if (ctx.m_blocks > 0 && workers > 1 && ctx.m_blocks < 2 * workers && nc > 1) {
        const int64_t desired = CeilDiv(2 * workers, ctx.m_blocks);
        ctx.n_chunks          = std::min(nc, std::max<int64_t>(2, desired));
    } else {
        ctx.n_chunks = 1;
    }
    ctx.n_blocks_per_chunk = CeilDiv(nc, ctx.n_chunks);
    // Recompute exact non-empty chunk count so no empty N chunks exist.
    ctx.n_chunks           = CeilDiv(nc, ctx.n_blocks_per_chunk);
    ctx.total_tasks        = ctx.m_blocks * ctx.n_chunks;

    size_t cursor    = 0;
    size_t step      = 0;
    ctx.a_raw_offset = cursor;
    if (!workspace_detail::Align(
            static_cast<size_t>(a.mb) * static_cast<size_t>(k) * static_cast<size_t>(ctx.compute_bytes), &step)) {
        return "patch_embed a_raw scratch overflow";
    }
    cursor += step;

    ctx.a_packed_offset = cursor;
    if (!workspace_detail::Align(static_cast<size_t>(ctx.a_row_bytes), &step)) {
        return "patch_embed a_packed scratch overflow";
    }
    cursor += step;

    ctx.bias_offset = cursor;
    if ((a.oc % a.nb) != 0) {
        if (!workspace_detail::Align(static_cast<size_t>(nc * a.nb) * sizeof(float), &step)) {
            return "patch_embed bias pad scratch overflow";
        }
        cursor += step;
    }

    ctx.lut_offset = cursor;
    if (a.has_lut) {
        if (!workspace_detail::Align(static_cast<size_t>(ctx.lut_rows) * 256U * static_cast<size_t>(ctx.compute_bytes),
                                     &step)) {
            return "patch_embed lut scratch overflow";
        }
        cursor += step;
    }

    ctx.worker_bytes     = cursor;
    result->context      = ctx;
    result->worker_bytes = cursor;
    return nullptr;
}

void Forward(const Context &          ctx,
             const DLTensor * const * inputs,
             const DLTensor &         output,
             int64_t                  worker_id,
             int64_t                  worker_num,
             spert::SharedBufferView  shared,
             void *                   workspace) {
    if (ctx.total_tasks == 0) {
        return;
    }
    const auto range = workspace_detail::PartitionWork(ctx.total_tasks, worker_id, worker_num);
    if (range.begin == range.end) {
        return;
    }

    const auto local    = workspace_detail::AlignView(shared);
    uint8_t *  scratch  = (local.size >= ctx.worker_bytes) ?
                              static_cast<uint8_t *>(local.data) :
                              static_cast<uint8_t *>(workspace) + static_cast<size_t>(worker_id) * ctx.worker_bytes;
    uint8_t *  a_raw    = scratch + ctx.a_raw_offset;
    uint8_t *  a_packed = scratch + ctx.a_packed_offset;

    const auto &    a       = ctx.attributes;
    const uint8_t * x_base  = static_cast<const uint8_t *>(inputs[0]->data);
    uint8_t *       b_base  = static_cast<uint8_t *>(inputs[1]->data);
    float *         bias    = static_cast<float *>(inputs[2]->data);
    void *          pad     = inputs[3]->data;
    const void *    lut_ptr = a.has_lut ? inputs[ctx.lut_slot]->data : nullptr;
    uint8_t *       res_ptr = a.has_residual ? static_cast<uint8_t *>(inputs[ctx.residual_slot]->data) : nullptr;
    uint8_t *       out_ptr = static_cast<uint8_t *>(output.data);

    if ((a.oc % a.nb) != 0) {
        auto * padded = reinterpret_cast<float *>(scratch + ctx.bias_offset);
        std::copy_n(bias, a.oc, padded);
        std::fill_n(padded + a.oc, ctx.nc * a.nb - a.oc, 0.0f);
        bias = padded;
    }
    if (a.has_lut && lut_ptr) {
        void * local_lut = scratch + ctx.lut_offset;
        std::memcpy(local_lut, lut_ptr,
                    static_cast<size_t>(ctx.lut_rows) * 256U * static_cast<size_t>(ctx.compute_bytes));
        lut_ptr = local_lut;
    }

    int64_t cached_m_block = -1;
    for (int64_t task = range.begin; task < range.end; ++task) {
        // Order tasks as (m_block outer, n_chunk inner) so a worker holding
        // consecutive n_chunks of the same m_block reuses packed A in TCM!
        const int64_t m_blk = task / ctx.n_chunks;
        const int64_t n_chk = task % ctx.n_chunks;

        const int64_t m0   = m_blk * a.mb;
        const int64_t rows = std::min(a.mb, ctx.total_tokens - m0);

        const int64_t nb_start = n_chk * ctx.n_blocks_per_chunk;
        const int64_t n0       = nb_start * a.nb;
        const int64_t cols     = std::min(ctx.n_blocks_per_chunk * a.nb, a.oc - n0);

        if (m_blk != cached_m_block) {
            GatherPatchTile(ctx, x_base, lut_ptr, m0, rows, a_raw);
            ctx.kernels.pack_a(a_raw, 0, { ctx.k * ctx.compute_bytes, ctx.compute_bytes }, a_packed, 0,
                               { ctx.a_row_bytes, ctx.a_block_bytes }, { rows, ctx.k },
                               { CeilDiv(rows, a.mb), ctx.kc, a.mb, a.kb }, pad);
            cached_m_block = m_blk;
        }

        uint8_t *                        b_chunk = b_base + nb_start * ctx.b_row_bytes;
        sk::spe_epilogue_params_t<float> ep{};
        ep.parameters.AddBias.bias           = bias + n0;
        ep.parameters.AddBias.bias_stride_0  = a.nb * static_cast<int64_t>(sizeof(float));
        ep.parameters.AddBias.bias_stride_1  = static_cast<int64_t>(sizeof(float));
        ep.parameters.MinMaxClip.f_min_value = -std::numeric_limits<float>::infinity();
        ep.parameters.MinMaxClip.f_max_value = std::numeric_limits<float>::infinity();

        const int64_t out_row_stride = ctx.out_view.row_stride;
        const int64_t res_row_stride = ctx.res_view.row_stride;

        // Fast path: uniform row stride across all `rows` tokens.
        int64_t       cur   = m0;
        const int64_t m_end = m0 + rows;
        while (cur < m_end) {
            int64_t run = ViewRowRun(ctx.out_view, cur, m_end);
            if (a.has_residual) {
                run = std::min(run, ViewRowRun(ctx.res_view, cur, m_end));
            }
            uint8_t * a_call = a_packed;
            if (cur != m0 || run != rows) {
                // Non-uniform pitch split across a batch/height boundary: re-pack
                // the sub-run from already-gathered a_raw (no DDR re-read of x!).
                ctx.kernels.pack_a(a_raw, (cur - m0) * ctx.k * ctx.compute_bytes,
                                   { ctx.k * ctx.compute_bytes, ctx.compute_bytes }, a_packed, 0,
                                   { ctx.a_row_bytes, ctx.a_block_bytes }, { run, ctx.k },
                                   { CeilDiv(run, a.mb), ctx.kc, a.mb, a.kb }, pad);
                cached_m_block = -1;
            }
            const int64_t y_off = ViewRowOffset(ctx.out_view, cur, n0, ctx.out_bytes);
            if (a.has_residual) {
                const int64_t r_off = ViewRowOffset(ctx.res_view, cur, n0, ctx.out_bytes);
                ctx.kernels.matrix_add(a_call, 0, { ctx.a_row_bytes, ctx.a_block_bytes }, b_chunk, 0,
                                       { ctx.b_row_bytes, ctx.b_block_bytes }, res_ptr, r_off,
                                       { a.mb * res_row_stride, res_row_stride }, out_ptr, y_off,
                                       { a.mb * out_row_stride, out_row_stride }, run, cols, ctx.k, 0, 0, &ep);
            } else {
                ctx.kernels.matrix(a_call, 0, { ctx.a_row_bytes, ctx.a_block_bytes }, b_chunk, 0,
                                   { ctx.b_row_bytes, ctx.b_block_bytes }, out_ptr, y_off,
                                   { a.mb * out_row_stride, out_row_stride }, run, cols, ctx.k, 0, 0, &ep);
            }
            cur += run;
        }
    }
}

}  // namespace mlir::speir::speoperator::patch_embed_detail
