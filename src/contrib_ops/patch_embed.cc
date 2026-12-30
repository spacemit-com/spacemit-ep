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
#include "core/target_hardware_profile.h"
#include "spe_kernel_cxx_helper.h"
#include "spe_kernel_data_types.h"

namespace mlir::speir::speoperator::patch_embed_detail {
namespace {

using namespace ::mlir::speir;
namespace sk = ::mlir::speir::spekernel;

constexpr size_t  kMaxWorkerACacheBytes = 2U * 1024U * 1024U;
constexpr size_t  kNonTcmATargetBytes   = 64U * 1024U;
constexpr size_t  kNonTcmBTargetBytes   = 192U * 1024U;
constexpr int64_t kMaxMTileBlocks       = 16;

inline int64_t CeilDiv(int64_t a, int64_t b) {
    return a == 0 ? 0 : (a - 1) / b + 1;
}

inline bool CheckedMulI64(int64_t a, int64_t b, int64_t * out) {
    if (a < 0 || b < 0 || (a > 0 && b > std::numeric_limits<int64_t>::max() / a)) {
        return false;
    }
    *out = a * b;
    return true;
}

inline bool CheckedMulSize(size_t a, size_t b, size_t * out) {
    if (a > 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

inline bool CheckedAdvance(size_t * cursor, size_t raw_bytes, size_t * offset_out) {
    size_t step = 0;
    if (!workspace_detail::Align(raw_bytes, &step)) {
        return false;
    }
    if (*cursor > std::numeric_limits<size_t>::max() - step) {
        return false;
    }
    *offset_out = *cursor;
    *cursor += step;
    return true;
}

inline void FastCopy(const Kernels & k, void * dst, const void * src, size_t bytes) {
    if (bytes == 0) {
        return;
    }
    if (k.copy) {
        k.copy(dst, src, bytes);
    } else {
        std::memcpy(dst, src, bytes);
    }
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
    out->compact            = true;
    int64_t expected_stride = elem_bytes;
    for (int64_t axis = t.ndim - 1; axis >= 0; --axis) {
        out->dims[axis]          = t.shape[axis];
        out->strides_bytes[axis] = byte_strides[axis];
        if (t.shape[axis] > 1 && byte_strides[axis] != expected_stride) {
            out->compact = false;
        }
        if (!CheckedMulI64(expected_stride, t.shape[axis], &expected_stride)) {
            return false;
        }
    }
    // For compact views, consecutive tokens always advance by `oc * elem_bytes`,
    // even when the penultimate axis is a singleton carrying an arbitrary stride.
    if (out->compact) {
        if (!CheckedMulI64(oc, elem_bytes, &out->row_stride)) {
            return false;
        }
    } else {
        out->row_stride = byte_strides[t.ndim - 2];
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

// Shared contiguous line leaf helpers (copy / convert / scalar-LUT) reused by
// both NHWC and NCHW gather paths.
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

template <typename ComputeT> inline void ConvertU8LineNoLut(const uint8_t * src, ComputeT * dst, int64_t count) {
    for (int64_t i = 0; i < count; ++i) {
        dst[i] = static_cast<ComputeT>(static_cast<float>(src[i]));
    }
}

template <typename ComputeT>
void GatherPatchAtNhwc(const Context & ctx,
                       const uint8_t * x_base,
                       const void *    lut_ptr,
                       int64_t         batch,
                       int64_t         r,
                       int64_t         c,
                       ComputeT *      dst) {
    const auto &    a        = ctx.attributes;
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
#if defined(__riscv_v_intrinsic)
            if (contig && ctx.lut_rows == 1) {
                const size_t vl_full = __riscv_vsetvl_e8m1(static_cast<size_t>(line_len));
                if (static_cast<int64_t>(vl_full) == line_len) {
                    if constexpr (sizeof(ComputeT) == 2) {
                        const auto * lut16 = reinterpret_cast<const uint16_t *>(lut);
                        for (int64_t kh = 0; kh < a.ph; ++kh) {
                            const vuint8m1_t  u8 = __riscv_vle8_v_u8m1(patch_p0 + kh * sx1, vl_full);
                            const vuint16m2_t idx =
                                __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(u8, vl_full), 1, vl_full);
                            const vuint16m2_t vals = __riscv_vluxei16_v_u16m2(lut16, idx, vl_full);
                            __riscv_vse16_v_u16m2(reinterpret_cast<uint16_t *>(dst + kh * line_len), vals, vl_full);
                        }
                        return;
                    } else {
                        const auto * lut32 = reinterpret_cast<const float *>(lut);
                        for (int64_t kh = 0; kh < a.ph; ++kh) {
                            const vuint8m1_t  u8 = __riscv_vle8_v_u8m1(patch_p0 + kh * sx1, vl_full);
                            const vuint32m4_t idx =
                                __riscv_vsll_vx_u32m4(__riscv_vzext_vf4_u32m4(u8, vl_full), 2, vl_full);
                            const vfloat32m4_t vals = __riscv_vluxei32_v_f32m4(lut32, idx, vl_full);
                            __riscv_vse32_v_f32m4(reinterpret_cast<float *>(dst + kh * line_len), vals, vl_full);
                        }
                        return;
                    }
                }
            }
#endif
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
                    ConvertU8LineNoLut(row_p, out_p, line_len);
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
void GatherPatchAtNchw(const Context & ctx,
                       const uint8_t * x_base,
                       const void *    lut_ptr,
                       int64_t         batch,
                       int64_t         r,
                       int64_t         c,
                       ComputeT *      dst) {
    const auto &    a          = ctx.attributes;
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
                    if (contig) {
                        ConvertU8LineNoLut(row_p, out_p, a.pw);
                    } else {
                        for (int64_t kw = 0; kw < a.pw; ++kw) {
                            out_p[kw] = static_cast<ComputeT>(static_cast<float>(row_p[kw * sx3]));
                        }
                    }
                }
            }
        }
        return;
    }

    if constexpr (sizeof(ComputeT) == 2) {
        if (ctx.x_dtype == ::spacemit::core::dtype::kFloat32) {
            const bool contig = (sx3 == 4);
#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh)
            if (contig) {
                const size_t vl_full = __riscv_vsetvl_e16m1(static_cast<size_t>(a.pw));
                if (static_cast<int64_t>(vl_full) == a.pw) {
                    for (int64_t ch = 0; ch < a.ic; ++ch) {
                        const uint8_t * ch_base = batch_base + ch * sx1;
                        auto *          ch_dst  = reinterpret_cast<_Float16 *>(dst + ch * patch_area);
                        for (int64_t kh = 0; kh < a.ph; ++kh) {
                            const vfloat32m2_t vf =
                                __riscv_vle32_v_f32m2(reinterpret_cast<const float *>(ch_base + kh * sx2), vl_full);
                            const vfloat16m1_t vh = __riscv_vfncvt_f_f_w_f16m1(vf, vl_full);
                            __riscv_vse16_v_f16m1(ch_dst + kh * a.pw, vh, vl_full);
                        }
                    }
                    return;
                }
            }
#endif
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

template <typename ComputeT, bool NHWC>
void GatherPatchRowsImpl(const Context & ctx,
                         const uint8_t * x_base,
                         const void *    lut_ptr,
                         int64_t         m_start,
                         int64_t         rows,
                         ComputeT *      dst) {
    if (ctx.attributes.merge_depth == 0) {
        // Division-free stepping across standard row-major patch coordinates.
        int64_t batch = m_start / ctx.tokens_per_image;
        int64_t rem   = m_start % ctx.tokens_per_image;
        int64_t r     = rem / ctx.wp;
        int64_t c     = rem % ctx.wp;
        for (int64_t i = 0; i < rows; ++i) {
            if constexpr (NHWC) {
                GatherPatchAtNhwc<ComputeT>(ctx, x_base, lut_ptr, batch, r, c, dst + i * ctx.k);
            } else {
                GatherPatchAtNchw<ComputeT>(ctx, x_base, lut_ptr, batch, r, c, dst + i * ctx.k);
            }
            if (++c == ctx.wp) {
                c = 0;
                if (++r == ctx.hp) {
                    r = 0;
                    ++batch;
                }
            }
        }
        return;
    }
    for (int64_t i = 0; i < rows; ++i) {
        const int64_t token_idx = m_start + i;
        const int64_t batch     = token_idx / ctx.tokens_per_image;
        const int64_t p         = token_idx % ctx.tokens_per_image;
        int64_t       r = 0, c = 0;
        DecodePatchCoord(ctx, p, &r, &c);
        if constexpr (NHWC) {
            GatherPatchAtNhwc<ComputeT>(ctx, x_base, lut_ptr, batch, r, c, dst + i * ctx.k);
        } else {
            GatherPatchAtNchw<ComputeT>(ctx, x_base, lut_ptr, batch, r, c, dst + i * ctx.k);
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
            GatherPatchRowsImpl<_spe_fp16_, true>(ctx, x_base, lut_ptr, m_start, rows, dst);
        } else {
            GatherPatchRowsImpl<_spe_fp16_, false>(ctx, x_base, lut_ptr, m_start, rows, dst);
        }
    } else {
        auto * dst = reinterpret_cast<float *>(a_raw);
        if (ctx.attributes.nhwc) {
            GatherPatchRowsImpl<float, true>(ctx, x_base, lut_ptr, m_start, rows, dst);
        } else {
            GatherPatchRowsImpl<float, false>(ctx, x_base, lut_ptr, m_start, rows, dst);
        }
    }
}

// Gather and pack a multi-mb macro-tile [m0, m0 + rows) into contiguous packed
// panels at `a_packed`, staging only 1 mb block at a time in `a_raw` so TCM
// space is maximized for A and B panels.
void GatherAndPackMacroTile(const Context & ctx,
                            const uint8_t * x_base,
                            const void *    lut_ptr,
                            void *          pad,
                            int64_t         m0,
                            int64_t         rows,
                            uint8_t *       a_raw,
                            uint8_t *       a_packed) {
    const auto &  a          = ctx.attributes;
    const int64_t row_stride = ctx.k * ctx.compute_bytes;
    for (int64_t off = 0, panel = 0; off < rows; off += a.mb, ++panel) {
        const int64_t blk_rows = std::min(a.mb, rows - off);
        GatherPatchTile(ctx, x_base, lut_ptr, m0 + off, blk_rows, a_raw);
        ctx.kernels.pack_a(a_raw, 0, { row_stride, ctx.compute_bytes }, a_packed + panel * ctx.a_row_bytes, 0,
                           { ctx.a_row_bytes, ctx.a_block_bytes }, { blk_rows, ctx.k }, { 1, ctx.kc, a.mb, a.kb }, pad);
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
    kernels.copy = sk::get_spe_memcpy_function(arch);

    const auto core_arch = SpineArchInfoDef{ arch }.fields.core_arch_id;
    out->attributes      = attributes;
    out->compute_dtype   = compute_dtype;
    out->out_dtype       = out_dtype;
    out->use_hw_tcm      = ::spacemit::core::GetTargetHardwareProfile(core_arch).has_hardware_tcm;
    out->kernels         = kernels;
    return nullptr;
}

const char * BindPlan(const Selection &                     selection,
                      const DLTensor *                      inputs,
                      int64_t                               input_size,
                      const DLTensor &                      output,
                      int64_t                               workers,
                      workspace_detail::Prepared<Context> * result,
                      size_t                                shared_mem_bytes) {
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
    if (!CheckedMulI64(a.ph, a.mh, &stride_h) || !CheckedMulI64(a.pw, a.mw, &stride_w)) {
        return "patch_embed stride overflow";
    }
    if ((h % stride_h) != 0 || (w_dim % stride_w) != 0) {
        return "patch_embed input height/width not divisible by patch_size * merge_factors";
    }

    const int64_t hp               = h / a.ph;
    const int64_t wp               = w_dim / a.pw;
    int64_t       tokens_per_image = 0, total_tokens = 0, area = 0, k = 0, block_area = 0;
    if (!CheckedMulI64(hp, wp, &tokens_per_image) || !CheckedMulI64(n, tokens_per_image, &total_tokens) ||
        !CheckedMulI64(a.ph, a.pw, &area) || !CheckedMulI64(a.ic, area, &k) ||
        !CheckedMulI64(a.mh, a.mw, &block_area)) {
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
    ctx.use_hw_tcm       = selection.use_hw_tcm;
    ctx.compute_bytes    = ::spacemit::core::DTypeBytes(selection.compute_dtype);
    ctx.out_bytes        = ::spacemit::core::DTypeBytes(selection.out_dtype);
    ctx.batch            = n;
    ctx.height           = h;
    ctx.width            = w_dim;
    ctx.hp               = hp;
    ctx.wp               = wp;
    ctx.hb               = hp / a.mh;
    ctx.wb               = wp / a.mw;
    ctx.block_area       = block_area;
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

    ctx.compact_io = ctx.out_view.compact && (!a.has_residual || ctx.res_view.compact);

    // Checked packed/raw buffer geometry calculations.
    int64_t mb_kb = 0, nb_kb = 0, nc_nb = 0, raw_row_bytes = 0, a_raw_bytes_i64 = 0;
    if (!CheckedMulI64(a.mb, a.kb, &mb_kb) || !CheckedMulI64(mb_kb, ctx.compute_bytes, &ctx.a_block_bytes) ||
        !CheckedMulI64(kc, ctx.a_block_bytes, &ctx.a_row_bytes) || !CheckedMulI64(a.nb, a.kb, &nb_kb) ||
        !CheckedMulI64(nb_kb, ctx.compute_bytes, &ctx.b_block_bytes) ||
        !CheckedMulI64(kc, ctx.b_block_bytes, &ctx.b_row_bytes) || !CheckedMulI64(nc, a.nb, &nc_nb) ||
        !CheckedMulI64(k, ctx.compute_bytes, &raw_row_bytes) || !CheckedMulI64(a.mb, raw_row_bytes, &a_raw_bytes_i64)) {
        return "patch_embed packed stride or raw tile overflow";
    }
    size_t bias_bytes = 0;
    if (!CheckedMulSize(static_cast<size_t>(nc_nb), sizeof(float), &bias_bytes)) {
        return "patch_embed bias buffer size overflow";
    }
    size_t lut_bytes = 0;
    if (a.has_lut) {
        size_t lut_elems = 0;
        if (!CheckedMulSize(static_cast<size_t>(ctx.lut_rows), 256U, &lut_elems) ||
            !CheckedMulSize(lut_elems, static_cast<size_t>(ctx.compute_bytes), &lut_bytes)) {
            return "patch_embed lut buffer size overflow";
        }
    }
    const size_t a_raw_bytes = static_cast<size_t>(a_raw_bytes_i64);
    const size_t a_row_sz    = static_cast<size_t>(ctx.a_row_bytes);
    const size_t b_row_sz    = static_cast<size_t>(ctx.b_row_bytes);

    // 2D (m_threads, n_threads) lock-free worker partitioning.
    ctx.m_blocks = CeilDiv(total_tokens, a.mb);
    if (workers == 1 || nc == 1) {
        ctx.m_threads = std::min(workers, ctx.m_blocks);
        ctx.n_threads = 1;
    } else if (ctx.m_blocks >= workers && CeilDiv(ctx.m_blocks, workers) * workers * 3 <= ctx.m_blocks * 4) {
        ctx.m_threads = workers;
        ctx.n_threads = 1;
    } else {
        int64_t       best_mt   = 1;
        int64_t       best_nt   = 1;
        int64_t       best_cost = std::numeric_limits<int64_t>::max();
        const int64_t max_mt    = std::min(workers, ctx.m_blocks);
        for (int64_t mt = 1; mt <= max_mt; ++mt) {
            const int64_t nt   = std::min(workers / mt, nc);
            const int64_t cost = CeilDiv(ctx.m_blocks, mt) * CeilDiv(nc, nt);
            if (cost < best_cost || (cost == best_cost && mt > best_mt)) {
                best_cost = cost;
                best_mt   = mt;
                best_nt   = nt;
            }
        }
        ctx.m_threads = best_mt;
        ctx.n_threads = best_nt;
    }
    const int64_t max_worker_m_blks = std::max<int64_t>(1, CeilDiv(ctx.m_blocks, ctx.m_threads));
    const int64_t max_worker_n_blks = std::max<int64_t>(1, CeilDiv(nc, ctx.n_threads));

    // Align fixed scratch chunks (used in both TCM sizing and DDR fallback).
    size_t aligned_a_raw = 0, aligned_bias = 0, aligned_lut = 0;
    if (!workspace_detail::Align(a_raw_bytes, &aligned_a_raw) || !workspace_detail::Align(bias_bytes, &aligned_bias) ||
        !workspace_detail::Align(lut_bytes, &aligned_lut)) {
        return "patch_embed scratch alignment overflow";
    }
    if (aligned_a_raw > std::numeric_limits<size_t>::max() - aligned_bias ||
        aligned_a_raw + aligned_bias > std::numeric_limits<size_t>::max() - aligned_lut) {
        return "patch_embed fixed scratch size overflow";
    }
    const size_t fixed_tcm = aligned_a_raw + aligned_bias + aligned_lut;
    const size_t tcm_cap   = (ctx.use_hw_tcm && shared_mem_bytes > 64U) ? (shared_mem_bytes - 64U) : 0U;

    // Choose (m_tile_blocks, n_tile_blocks) and TCM staging layout.
    if (tcm_cap > fixed_tcm + 64U) {
        const size_t ab_cap              = tcm_cap - fixed_tcm;
        size_t       full_worker_n_bytes = 0, full_worker_m_bytes = 0;
        const bool   n_mul_ok = CheckedMulSize(static_cast<size_t>(max_worker_n_blks), b_row_sz, &full_worker_n_bytes);
        const bool   m_mul_ok = CheckedMulSize(static_cast<size_t>(max_worker_m_blks), a_row_sz, &full_worker_m_bytes);
        const size_t min_2b   = std::min<size_t>(static_cast<size_t>(max_worker_n_blks), 2U) * b_row_sz;

        if (!ctx.compact_io) {
            ctx.m_tile_blocks = 1;
            if (a_row_sz + b_row_sz <= ab_cap) {
                ctx.stage_a_in_tcm = true;
                ctx.stage_b_in_tcm = true;
                size_t aligned_a   = 0;
                workspace_detail::Align(a_row_sz, &aligned_a);
                const size_t rem_b = (ab_cap > aligned_a) ? (ab_cap - aligned_a) : 0U;
                ctx.n_tile_blocks  = std::clamp<int64_t>(static_cast<int64_t>(rem_b / b_row_sz), 1, max_worker_n_blks);
            } else if (b_row_sz <= ab_cap) {
                ctx.stage_b_in_tcm = true;
                ctx.n_tile_blocks  = std::clamp<int64_t>(static_cast<int64_t>(ab_cap / b_row_sz), 1, max_worker_n_blks);
            } else if (a_row_sz <= ab_cap) {
                ctx.stage_a_in_tcm = true;
                ctx.n_tile_blocks  = max_worker_n_blks;
            } else {
                ctx.n_tile_blocks = max_worker_n_blks;
            }
        } else if (n_mul_ok && full_worker_n_bytes + a_row_sz <= ab_cap && full_worker_n_bytes <= ab_cap / 2U) {
            // Entire worker B fits easily in TCM (e.g. Swin 9KB / 18KB): pin B once!
            ctx.stage_b_in_tcm = true;
            ctx.stage_a_in_tcm = true;
            ctx.n_tile_blocks  = max_worker_n_blks;
            size_t aligned_b   = 0;
            workspace_detail::Align(full_worker_n_bytes, &aligned_b);
            const size_t rem_a = (ab_cap > aligned_b) ? (ab_cap - aligned_b) : 0U;
            ctx.m_tile_blocks  = std::clamp<int64_t>(static_cast<int64_t>(rem_a / a_row_sz), 1,
                                                     std::min<int64_t>(max_worker_m_blks, kMaxMTileBlocks));
        } else if (m_mul_ok && full_worker_m_bytes <= ab_cap && (ab_cap - full_worker_m_bytes) >= min_2b &&
                   max_worker_m_blks <= kMaxMTileBlocks) {
            // Entire worker A fits in TCM alongside >=2 B blocks (e.g. ViT-FP16 96KB A + 240KB B)!
            ctx.stage_a_in_tcm = true;
            ctx.stage_b_in_tcm = true;
            ctx.m_tile_blocks  = max_worker_m_blks;
            size_t aligned_a   = 0;
            workspace_detail::Align(full_worker_m_bytes, &aligned_a);
            const size_t rem_b = (ab_cap > aligned_a) ? (ab_cap - aligned_a) : 0U;
            ctx.n_tile_blocks  = std::clamp<int64_t>(static_cast<int64_t>(rem_b / b_row_sz), 1, max_worker_n_blks);
        } else if (a_row_sz + b_row_sz <= ab_cap) {
            // General large M & large N (MiniCPM, Qwen, ViT-FP32): ~1/3 A + ~2/3 B in TCM.
            ctx.stage_a_in_tcm    = true;
            ctx.stage_b_in_tcm    = true;
            const size_t a_target = ab_cap / 3U;
            ctx.m_tile_blocks     = std::clamp<int64_t>(static_cast<int64_t>(a_target / a_row_sz), 1,
                                                        std::min<int64_t>(max_worker_m_blks, 8));
            size_t aligned_a      = 0;
            workspace_detail::Align(static_cast<size_t>(ctx.m_tile_blocks) * a_row_sz, &aligned_a);
            const size_t rem_b = (ab_cap > aligned_a) ? (ab_cap - aligned_a) : 0U;
            ctx.n_tile_blocks  = std::clamp<int64_t>(static_cast<int64_t>(rem_b / b_row_sz), 1, max_worker_n_blks);
        } else if (b_row_sz <= ab_cap) {
            ctx.stage_b_in_tcm = true;
            ctx.m_tile_blocks  = std::min<int64_t>(max_worker_m_blks, 4);
            ctx.n_tile_blocks  = std::clamp<int64_t>(static_cast<int64_t>(ab_cap / b_row_sz), 1, max_worker_n_blks);
        } else if (a_row_sz <= ab_cap) {
            ctx.stage_a_in_tcm = true;
            ctx.m_tile_blocks  = std::clamp<int64_t>(static_cast<int64_t>(ab_cap / a_row_sz), 1,
                                                     std::min<int64_t>(max_worker_m_blks, 4));
            ctx.n_tile_blocks  = max_worker_n_blks;
        } else {
            ctx.m_tile_blocks = 1;
            ctx.n_tile_blocks = max_worker_n_blks;
        }
    } else {
        // Non-TCM targets (X100, x86, or shared_mem_bytes==0): tile for L1/L2 reuse without copying B.
        ctx.stage_a_in_tcm = false;
        ctx.stage_b_in_tcm = false;
        ctx.m_tile_blocks =
            ctx.compact_io ?
                std::clamp<int64_t>(static_cast<int64_t>(kNonTcmATargetBytes / std::max<size_t>(1U, a_row_sz)), 1,
                                    std::min<int64_t>(max_worker_m_blks, kMaxMTileBlocks)) :
                1;
        ctx.n_tile_blocks = std::clamp<int64_t>(
            static_cast<int64_t>(kNonTcmBTargetBytes / std::max<size_t>(1U, b_row_sz)), 1, max_worker_n_blks);
    }

    // Decide loop order (NM vs MN) and whether to cache worker packed-A in L2/DDR.
    const int64_t worker_m_tiles = CeilDiv(max_worker_m_blks, ctx.m_tile_blocks);
    const int64_t worker_n_tiles = CeilDiv(max_worker_n_blks, ctx.n_tile_blocks);
    size_t        a_cache_bytes  = 0;
    const bool    a_cache_mul_ok = CheckedMulSize(static_cast<size_t>(max_worker_m_blks), a_row_sz, &a_cache_bytes);
    if (worker_m_tiles == 1) {
        ctx.loop_nm     = false;
        ctx.use_a_cache = false;
    } else if (worker_n_tiles == 1) {
        ctx.loop_nm     = true;
        ctx.use_a_cache = false;
    } else if (ctx.compact_io && a_cache_mul_ok && a_cache_bytes <= kMaxWorkerACacheBytes) {
        ctx.loop_nm     = true;
        ctx.use_a_cache = true;
    } else {
        ctx.loop_nm     = false;
        ctx.use_a_cache = false;
    }

    // Lay out TCM offsets (when any TCM staging is enabled).
    size_t a_tile_bytes = 0, b_tile_bytes = 0;
    if (!CheckedMulSize(static_cast<size_t>(ctx.m_tile_blocks), a_row_sz, &a_tile_bytes) ||
        !CheckedMulSize(static_cast<size_t>(ctx.n_tile_blocks), b_row_sz, &b_tile_bytes)) {
        return "patch_embed macro tile size overflow";
    }
    if (ctx.stage_b_in_tcm || ctx.stage_a_in_tcm) {
        size_t tcm_cursor = 0;
        if (ctx.stage_b_in_tcm && !CheckedAdvance(&tcm_cursor, b_tile_bytes, &ctx.tcm_b_offset)) {
            return "patch_embed tcm b scratch overflow";
        }
        if (ctx.stage_a_in_tcm && !CheckedAdvance(&tcm_cursor, a_tile_bytes, &ctx.tcm_a_offset)) {
            return "patch_embed tcm a scratch overflow";
        }
        if (!CheckedAdvance(&tcm_cursor, a_raw_bytes, &ctx.tcm_a_raw_offset) ||
            !CheckedAdvance(&tcm_cursor, bias_bytes, &ctx.tcm_bias_offset)) {
            return "patch_embed tcm fixed scratch overflow";
        }
        if (a.has_lut && !CheckedAdvance(&tcm_cursor, lut_bytes, &ctx.tcm_lut_offset)) {
            return "patch_embed tcm lut scratch overflow";
        }
        if (tcm_cursor <= tcm_cap) {
            ctx.tcm_bytes = tcm_cursor;
        } else {
            ctx.stage_b_in_tcm = false;
            ctx.stage_a_in_tcm = false;
            ctx.tcm_bytes      = 0;
        }
    }

    // Lay out per-worker DDR workspace (always covers full fallback + optional a_cache).
    size_t ddr_cursor = 0;
    if (!CheckedAdvance(&ddr_cursor, a_raw_bytes, &ctx.ddr_a_raw_offset) ||
        !CheckedAdvance(&ddr_cursor, a_tile_bytes, &ctx.ddr_a_offset) ||
        !CheckedAdvance(&ddr_cursor, bias_bytes, &ctx.ddr_bias_offset)) {
        return "patch_embed ddr scratch overflow";
    }
    if (a.has_lut && !CheckedAdvance(&ddr_cursor, lut_bytes, &ctx.ddr_lut_offset)) {
        return "patch_embed ddr lut scratch overflow";
    }
    if (ctx.use_a_cache && !CheckedAdvance(&ddr_cursor, a_cache_bytes, &ctx.ddr_a_cache_offset)) {
        return "patch_embed ddr a_cache scratch overflow";
    }

    ctx.worker_bytes     = ddr_cursor;
    result->context      = ctx;
    result->worker_bytes = ddr_cursor;
    return nullptr;
}

void Forward(const Context &          ctx,
             const DLTensor * const * inputs,
             const DLTensor &         output,
             int64_t                  worker_id,
             int64_t                  worker_num,
             spert::SharedBufferView  shared,
             void *                   workspace) {
    if (ctx.m_blocks == 0 || worker_id >= ctx.m_threads * ctx.n_threads) {
        return;
    }

    const int64_t m_tid = worker_id % ctx.m_threads;
    const int64_t n_tid = worker_id / ctx.m_threads;
    const auto    m_rng = workspace_detail::PartitionWork(ctx.m_blocks, m_tid, ctx.m_threads);
    const auto    n_rng = workspace_detail::PartitionWork(ctx.nc, n_tid, ctx.n_threads);
    if (m_rng.begin >= m_rng.end || n_rng.begin >= n_rng.end) {
        return;
    }

    const auto local   = workspace_detail::AlignView(shared);
    const bool has_tcm = ctx.use_hw_tcm && ctx.tcm_bytes > 0 && local.data != nullptr && local.size >= ctx.tcm_bytes;
    auto *     tcm     = has_tcm ? static_cast<uint8_t *>(local.data) : nullptr;
    auto *     ddr =
        workspace ? static_cast<uint8_t *>(workspace) + static_cast<size_t>(worker_id) * ctx.worker_bytes : nullptr;

    // Fallback: if workspace is nullptr (e.g. caller provided aligned shared
    // buffer only and no DDR cache), serve all buffers from aligned shared.
    uint8_t * base_scratch = ddr ? ddr : static_cast<uint8_t *>(local.data);
    uint8_t * a_raw        = has_tcm ? (tcm + ctx.tcm_a_raw_offset) : (base_scratch + ctx.ddr_a_raw_offset);
    uint8_t * a_packed = (has_tcm && ctx.stage_a_in_tcm) ? (tcm + ctx.tcm_a_offset) : (base_scratch + ctx.ddr_a_offset);
    uint8_t * b_tcm    = (has_tcm && ctx.stage_b_in_tcm) ? (tcm + ctx.tcm_b_offset) : nullptr;
    uint8_t * a_cache  = (ctx.use_a_cache && ddr) ? (ddr + ctx.ddr_a_cache_offset) : nullptr;

    const auto &    a       = ctx.attributes;
    const uint8_t * x_base  = static_cast<const uint8_t *>(inputs[0]->data);
    uint8_t *       b_base  = static_cast<uint8_t *>(inputs[1]->data);
    const float *   bias_in = static_cast<const float *>(inputs[2]->data);
    void *          pad     = inputs[3]->data;
    const void *    lut_ptr = a.has_lut ? inputs[ctx.lut_slot]->data : nullptr;
    uint8_t *       res_ptr = a.has_residual ? static_cast<uint8_t *>(inputs[ctx.residual_slot]->data) : nullptr;
    uint8_t *       out_ptr = static_cast<uint8_t *>(output.data);

    float * bias = const_cast<float *>(bias_in);
    if (has_tcm || (a.oc % a.nb) != 0) {
        auto * staged_bias =
            reinterpret_cast<float *>(has_tcm ? (tcm + ctx.tcm_bias_offset) : (base_scratch + ctx.ddr_bias_offset));
        std::copy_n(bias_in, a.oc, staged_bias);
        if (ctx.nc * a.nb > a.oc) {
            std::fill_n(staged_bias + a.oc, ctx.nc * a.nb - a.oc, 0.0f);
        }
        bias = staged_bias;
    }
    if (a.has_lut && lut_ptr) {
        void * local_lut = has_tcm ? (tcm + ctx.tcm_lut_offset) : (base_scratch + ctx.ddr_lut_offset);
        FastCopy(ctx.kernels, local_lut, lut_ptr,
                 static_cast<size_t>(ctx.lut_rows) * 256U * static_cast<size_t>(ctx.compute_bytes));
        lut_ptr = local_lut;
    }

    const int64_t out_row_stride = ctx.out_view.row_stride;
    const int64_t res_row_stride = ctx.res_view.row_stride;
    const int64_t raw_row_stride = ctx.k * ctx.compute_bytes;

    int64_t cached_raw_m_blk    = -1;
    int64_t cached_packed_m_blk = -1;
    int64_t cached_b_n_blk      = -1;

    auto run_tile = [&](int64_t m_blk, int64_t n_blk, bool load_from_cache, bool store_to_cache) {
        const int64_t m_blks = std::min(ctx.m_tile_blocks, m_rng.end - m_blk);
        const int64_t m0     = m_blk * a.mb;
        const int64_t rows   = std::min(m_blks * a.mb, ctx.total_tokens - m0);
        const int64_t n_blks = std::min(ctx.n_tile_blocks, n_rng.end - n_blk);
        const int64_t n0     = n_blk * a.nb;
        const int64_t cols   = std::min(n_blks * a.nb, a.oc - n0);

        const size_t tile_a_bytes = static_cast<size_t>(m_blks) * static_cast<size_t>(ctx.a_row_bytes);
        uint8_t *    a_call_base  = a_packed;

        if (m_blk != cached_packed_m_blk) {
            if (load_from_cache && a_cache) {
                uint8_t * src_cache =
                    a_cache + static_cast<size_t>(m_blk - m_rng.begin) * static_cast<size_t>(ctx.a_row_bytes);
                if (has_tcm && ctx.stage_a_in_tcm) {
                    FastCopy(ctx.kernels, a_packed, src_cache, tile_a_bytes);
                } else {
                    a_call_base = src_cache;
                }
            } else if (!ctx.compact_io) {
                // Pitched view (m_tile_blocks == 1): separate raw & packed caches
                // so a pitched sub-run repack never re-reads image pixels from DDR.
                if (m_blk != cached_raw_m_blk) {
                    GatherPatchTile(ctx, x_base, lut_ptr, m0, rows, a_raw);
                    cached_raw_m_blk = m_blk;
                }
                ctx.kernels.pack_a(a_raw, 0, { raw_row_stride, ctx.compute_bytes }, a_packed, 0,
                                   { ctx.a_row_bytes, ctx.a_block_bytes }, { rows, ctx.k }, { 1, ctx.kc, a.mb, a.kb },
                                   pad);
            } else {
                GatherAndPackMacroTile(ctx, x_base, lut_ptr, pad, m0, rows, a_raw, a_packed);
                if (store_to_cache && a_cache) {
                    uint8_t * dst_cache =
                        a_cache + static_cast<size_t>(m_blk - m_rng.begin) * static_cast<size_t>(ctx.a_row_bytes);
                    FastCopy(ctx.kernels, dst_cache, a_packed, tile_a_bytes);
                }
            }
            cached_packed_m_blk = m_blk;
        } else if (load_from_cache && a_cache && !(has_tcm && ctx.stage_a_in_tcm)) {
            a_call_base = a_cache + static_cast<size_t>(m_blk - m_rng.begin) * static_cast<size_t>(ctx.a_row_bytes);
        }

        uint8_t * b_chunk = b_base + n_blk * ctx.b_row_bytes;
        if (b_tcm) {
            if (n_blk != cached_b_n_blk) {
                FastCopy(ctx.kernels, b_tcm, b_chunk,
                         static_cast<size_t>(n_blks) * static_cast<size_t>(ctx.b_row_bytes));
                cached_b_n_blk = n_blk;
            }
            b_chunk = b_tcm;
        }

        sk::spe_epilogue_params_t<float> ep{};
        ep.parameters.AddBias.bias           = bias + n0;
        ep.parameters.AddBias.bias_stride_0  = a.nb * static_cast<int64_t>(sizeof(float));
        ep.parameters.AddBias.bias_stride_1  = static_cast<int64_t>(sizeof(float));
        ep.parameters.MinMaxClip.f_min_value = -std::numeric_limits<float>::infinity();
        ep.parameters.MinMaxClip.f_max_value = std::numeric_limits<float>::infinity();

        int64_t       cur   = m0;
        const int64_t m_end = m0 + rows;
        while (cur < m_end) {
            int64_t run = ViewRowRun(ctx.out_view, cur, m_end);
            if (a.has_residual) {
                run = std::min(run, ViewRowRun(ctx.res_view, cur, m_end));
            }
            uint8_t * a_call = a_call_base;
            if (cur != m0 || run != rows) {
                // Non-uniform pitch split across a batch/height boundary: re-pack
                // sub-run from cached `a_raw` (keeps cached_raw_m_blk intact!).
                ctx.kernels.pack_a(a_raw, (cur - m0) * raw_row_stride, { raw_row_stride, ctx.compute_bytes }, a_packed,
                                   0, { ctx.a_row_bytes, ctx.a_block_bytes }, { run, ctx.k },
                                   { CeilDiv(run, a.mb), ctx.kc, a.mb, a.kb }, pad);
                a_call              = a_packed;
                cached_packed_m_blk = -1;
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
    };

    if (ctx.loop_nm) {
        for (int64_t n_blk = n_rng.begin; n_blk < n_rng.end; n_blk += ctx.n_tile_blocks) {
            const bool first_n = (n_blk == n_rng.begin);
            for (int64_t m_blk = m_rng.begin; m_blk < m_rng.end; m_blk += ctx.m_tile_blocks) {
                run_tile(m_blk, n_blk, /*load_from_cache=*/!first_n && (a_cache != nullptr),
                         /*store_to_cache=*/first_n && (a_cache != nullptr));
            }
        }
    } else {
        for (int64_t m_blk = m_rng.begin; m_blk < m_rng.end; m_blk += ctx.m_tile_blocks) {
            for (int64_t n_blk = n_rng.begin; n_blk < n_rng.end; n_blk += ctx.n_tile_blocks) {
                run_tile(m_blk, n_blk, /*load_from_cache=*/false, /*store_to_cache=*/false);
            }
        }
    }
}

}  // namespace mlir::speir::speoperator::patch_embed_detail
