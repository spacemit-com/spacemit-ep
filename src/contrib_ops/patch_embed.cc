// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "contrib_ops/patch_embed.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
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
constexpr int64_t kMaxPinnedBMTileBlks  = 64;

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

template <typename Out, int MB, int NB, int KB>
sk::spe_mmt4d_function_def SelectQuantizedMmt4d(uint64_t arch, size_t epilogue) {
    return sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<MB, KB>>,
                                                  ConstPackedPtr<int8_t, Tile2D<NB, KB>>, PackedPtr<Out, Tile2D<1, 1>>>(
        arch, epilogue);
}

template <typename Out, int MB, int NB, int KB>
sk::spe_mmt4d_add_function_def SelectQuantizedMmt4dAdd(uint64_t arch, size_t epilogue) {
    return sk::get_spe_mmt4d_add_quantize_function_v2<
        ConstPackedPtr<int8_t, Tile2D<MB, KB>>, ConstPackedPtr<int8_t, Tile2D<NB, KB>>, PackedPtr<Out, Tile2D<1, 1>>>(
        arch, epilogue);
}

template <int MB, int NB, int KB>
sk::spe_mmt4d_function_def ResolveMmt4dBlock(uint64_t   arch,
                                             DLDataType compute_dtype,
                                             DLDataType out_dtype,
                                             bool       perm_inner,
                                             size_t     epilogue) {
    if (compute_dtype == ::spacemit::core::dtype::kInt8 && !perm_inner) {
        if (out_dtype == ::spacemit::core::dtype::kInt8) {
            return SelectQuantizedMmt4d<int8_t, MB, NB, KB>(arch, epilogue);
        }
        if (out_dtype == ::spacemit::core::dtype::kFloat16) {
            return SelectQuantizedMmt4d<_spe_fp16_, MB, NB, KB>(arch, epilogue);
        }
        if (out_dtype == ::spacemit::core::dtype::kFloat32) {
            return SelectQuantizedMmt4d<float, MB, NB, KB>(arch, epilogue);
        }
        return nullptr;
    }
    if (compute_dtype != out_dtype) {
        return nullptr;
    }
    if (compute_dtype == ::spacemit::core::dtype::kFloat16) {
        return SelectFloatingMmt4d<_spe_fp16_, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    if (compute_dtype == ::spacemit::core::dtype::kFloat32) {
        return SelectFloatingMmt4d<float, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    return nullptr;
}

template <int MB, int NB, int KB>
sk::spe_mmt4d_add_function_def ResolveMmt4dAddBlock(uint64_t   arch,
                                                    DLDataType compute_dtype,
                                                    DLDataType out_dtype,
                                                    bool       perm_inner,
                                                    size_t     epilogue) {
    if (compute_dtype == ::spacemit::core::dtype::kInt8 && !perm_inner) {
        if (out_dtype == ::spacemit::core::dtype::kFloat16) {
            return SelectQuantizedMmt4dAdd<_spe_fp16_, MB, NB, KB>(arch, epilogue);
        }
        if (out_dtype == ::spacemit::core::dtype::kFloat32) {
            return SelectQuantizedMmt4dAdd<float, MB, NB, KB>(arch, epilogue);
        }
        return nullptr;
    }
    if (compute_dtype != out_dtype) {
        return nullptr;
    }
    if (compute_dtype == ::spacemit::core::dtype::kFloat16) {
        return SelectFloatingMmt4dAdd<_spe_fp16_, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    if (compute_dtype == ::spacemit::core::dtype::kFloat32) {
        return SelectFloatingMmt4dAdd<float, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    return nullptr;
}

sk::spe_mmt4d_function_def ResolveMmt4d(uint64_t   arch,
                                        DLDataType compute_dtype,
                                        DLDataType out_dtype,
                                        int64_t    mb,
                                        int64_t    nb,
                                        int64_t    kb,
                                        bool       perm_inner,
                                        size_t     epilogue) {
    if (mb == 32 && nb == 32 && kb == 16) {
        return ResolveMmt4dBlock<32, 32, 16>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    if (mb == 16 && nb == 32 && kb == 16) {
        return ResolveMmt4dBlock<16, 32, 16>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    if (mb == 16 && nb == 32 && kb == 8) {
        return ResolveMmt4dBlock<16, 32, 8>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    if (mb == 8 && nb == 32 && kb == 8) {
        return ResolveMmt4dBlock<8, 32, 8>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    if (mb == 8 && nb == 16 && kb == 8) {
        return ResolveMmt4dBlock<8, 16, 8>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    if (mb == 32 && nb == 32 && kb == 32) {
        return ResolveMmt4dBlock<32, 32, 32>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    return nullptr;
}

sk::spe_mmt4d_add_function_def ResolveMmt4dAdd(uint64_t   arch,
                                               DLDataType compute_dtype,
                                               DLDataType out_dtype,
                                               int64_t    mb,
                                               int64_t    nb,
                                               int64_t    kb,
                                               bool       perm_inner,
                                               size_t     epilogue) {
    if (mb == 32 && nb == 32 && kb == 16) {
        return ResolveMmt4dAddBlock<32, 32, 16>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    if (mb == 16 && nb == 32 && kb == 16) {
        return ResolveMmt4dAddBlock<16, 32, 16>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    if (mb == 16 && nb == 32 && kb == 8) {
        return ResolveMmt4dAddBlock<16, 32, 8>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    if (mb == 8 && nb == 32 && kb == 8) {
        return ResolveMmt4dAddBlock<8, 32, 8>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    if (mb == 8 && nb == 16 && kb == 8) {
        return ResolveMmt4dAddBlock<8, 16, 8>(arch, compute_dtype, out_dtype, perm_inner, epilogue);
    }
    return nullptr;
}

sk::spe_pack_function_def ResolvePackA(uint64_t arch, DLDataType dtype, int64_t mb, int64_t kb) {
    const int64_t bytes = ::spacemit::core::DTypeBytes(dtype);
    if (bytes == 1) {
        if (mb == 32 && kb == 16) {
            return sk::get_spe_pack_function_v2(
                arch, typeid(sk::spe_pack_storage_t<PackedPtr<uint8_t, Tile2D<32, 16>, RowMajor>>));
        }
        if (mb == 16 && kb == 16) {
            return sk::get_spe_pack_function_v2(
                arch, typeid(sk::spe_pack_storage_t<PackedPtr<uint8_t, Tile2D<16, 16>, RowMajor>>));
        }
        if (mb == 8 && kb == 8) {
            return sk::get_spe_pack_function_v2(
                arch, typeid(sk::spe_pack_storage_t<PackedPtr<uint8_t, Tile2D<8, 8>, RowMajor>>));
        }
        if (mb == 8 && kb == 16) {
            return sk::get_spe_pack_function_v2(
                arch, typeid(sk::spe_pack_storage_t<PackedPtr<uint8_t, Tile2D<8, 16>, RowMajor>>));
        }
        if (mb == 16 && kb == 8) {
            return sk::get_spe_pack_function_v2(
                arch, typeid(sk::spe_pack_storage_t<PackedPtr<uint8_t, Tile2D<16, 8>, RowMajor>>));
        }
        return nullptr;
    }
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

// Shared contiguous line leaf helpers (copy / convert / direct affine FMA)
// reused by both NHWC and NCHW gather paths.
inline void ConvertU8LineAffineFp16(const uint8_t * src, float scale, float bias, _spe_fp16_ * dst, int64_t count) {
    int64_t i = 0;
#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh)
    auto *         out_f16 = reinterpret_cast<_Float16 *>(dst);
    const _Float16 s16     = static_cast<_Float16>(scale);
    const _Float16 b16     = static_cast<_Float16>(bias);
    for (; i < count;) {
        const size_t       vl  = __riscv_vsetvl_e8m1(static_cast<size_t>(count - i));
        const vuint8m1_t   u8  = __riscv_vle8_v_u8m1(src + i, vl);
        const vfloat16m2_t xf  = __riscv_vfwcvt_f_xu_v_f16m2(u8, vl);
        const vfloat16m2_t vb  = __riscv_vfmv_v_f_f16m2(b16, vl);
        const vfloat16m2_t val = __riscv_vfmacc_vf_f16m2(vb, s16, xf, vl);
        __riscv_vse16_v_f16m2(out_f16 + i, val, vl);
        i += static_cast<int64_t>(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = static_cast<_spe_fp16_>(std::fma(static_cast<float>(src[i]), scale, bias));
    }
#endif
}

inline void ConvertU8LineAffineFp32ToFp16(const uint8_t * src,
                                          float           scale,
                                          float           bias,
                                          _spe_fp16_ *    dst,
                                          int64_t         count) {
    int64_t i = 0;
#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh)
    auto * out_f16 = reinterpret_cast<_Float16 *>(dst);
    for (; i < count;) {
        const size_t       vl   = __riscv_vsetvl_e8m1(static_cast<size_t>(count - i));
        const vuint8m1_t   u8   = __riscv_vle8_v_u8m1(src + i, vl);
        const vuint32m4_t  u32  = __riscv_vzext_vf4_u32m4(u8, vl);
        const vfloat32m4_t xf   = __riscv_vfcvt_f_xu_v_f32m4(u32, vl);
        const vfloat32m4_t vb   = __riscv_vfmv_v_f_f32m4(bias, vl);
        const vfloat32m4_t f32v = __riscv_vfmacc_vf_f32m4(vb, scale, xf, vl);
        const vfloat16m2_t val  = __riscv_vfncvt_f_f_w_f16m2(f32v, vl);
        __riscv_vse16_v_f16m2(out_f16 + i, val, vl);
        i += static_cast<int64_t>(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = static_cast<_spe_fp16_>(std::fma(static_cast<float>(src[i]), scale, bias));
    }
#endif
}

inline void ConvertU8LineAffineFp32(const uint8_t * src, float scale, float bias, float * dst, int64_t count) {
    int64_t i = 0;
#if defined(__riscv_v_intrinsic)
    for (; i < count;) {
        const size_t       vl  = __riscv_vsetvl_e8m1(static_cast<size_t>(count - i));
        const vuint8m1_t   u8  = __riscv_vle8_v_u8m1(src + i, vl);
        const vuint32m4_t  u32 = __riscv_vzext_vf4_u32m4(u8, vl);
        const vfloat32m4_t xf  = __riscv_vfcvt_f_xu_v_f32m4(u32, vl);
        const vfloat32m4_t vb  = __riscv_vfmv_v_f_f32m4(bias, vl);
        const vfloat32m4_t val = __riscv_vfmacc_vf_f32m4(vb, scale, xf, vl);
        __riscv_vse32_v_f32m4(dst + i, val, vl);
        i += static_cast<int64_t>(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = std::fma(static_cast<float>(src[i]), scale, bias);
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

struct InputQuantParams {
    float   inv_scale{ 1.0f };
    float   lower{ -128.0f };
    float   upper{ 127.0f };
    int32_t zp{ 0 };
};

inline InputQuantParams MakeInputQuantParams(float x_scale, int32_t x_zp) noexcept {
    // Match spe_quantize_2d (`const float scale_scalar = 1.0 / out_scale`) bit-for-bit.
    const float inv_scale = static_cast<float>(1.0 / static_cast<double>(x_scale));
    return { inv_scale, -128.0f - static_cast<float>(x_zp), 127.0f - static_cast<float>(x_zp), x_zp };
}

// Explicit ties-to-even rounding independent of the ambient FPU rounding mode.
// Precondition: v is finite and |v| <= 255.0f (guaranteed after clamping to [lower, upper]).
inline int32_t RoundTiesToEvenBounded(float v) noexcept {
    const float f    = std::floor(v);
    const float diff = v - f;
    int32_t     i    = static_cast<int32_t>(f);
    if (diff > 0.5f || (diff == 0.5f && (i & 1) != 0)) {
        ++i;
    }
    return i;
}

inline int8_t QuantizeScalarToI8(float v, const InputQuantParams & qp) noexcept {
    float normalized = v * qp.inv_scale;
    if (std::isnan(normalized)) {
        normalized = 0.0f;
    }
    normalized = std::max(normalized, qp.lower);
    normalized = std::min(normalized, qp.upper);
    return static_cast<int8_t>(RoundTiesToEvenBounded(normalized) + qp.zp);
}

#if defined(__riscv_v_intrinsic)
inline vint8m1_t QuantizeF32VecToI8(vfloat32m4_t v, const InputQuantParams & qp, size_t vl) {
    vfloat32m4_t   norm = __riscv_vfmul_vf_f32m4(v, qp.inv_scale, vl);
    const vbool8_t nan  = __riscv_vmfne_vv_f32m4_b8(norm, norm, vl);
    norm                = __riscv_vfmerge_vfm_f32m4(norm, 0.0f, nan, vl);
    norm                = __riscv_vfmax_vf_f32m4(norm, qp.lower, vl);
    norm                = __riscv_vfmin_vf_f32m4(norm, qp.upper, vl);
    vint32m4_t q32      = __riscv_vfcvt_x_f_v_i32m4_rm(norm, __RISCV_FRM_RNE, vl);
    q32                 = __riscv_vadd_vx_i32m4(q32, qp.zp, vl);
    return __riscv_vncvt_x_x_w_i8m1(__riscv_vncvt_x_x_w_i16m2(q32, vl), vl);
}
#endif

inline void ConvertF32LineToI8(const float * src, int8_t * dst, int64_t count, const InputQuantParams & qp) {
    int64_t i = 0;
#if defined(__riscv_v_intrinsic)
    for (; i < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(count - i));
        __riscv_vse8_v_i8m1(dst + i, QuantizeF32VecToI8(__riscv_vle32_v_f32m4(src + i, vl), qp, vl), vl);
        i += static_cast<int64_t>(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = QuantizeScalarToI8(src[i], qp);
    }
#endif
}

inline void ConvertF16LineToI8(const _spe_fp16_ * src, int8_t * dst, int64_t count, const InputQuantParams & qp) {
    int64_t i = 0;
#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh)
    const auto * src_f16 = reinterpret_cast<const _Float16 *>(src);
    for (; i < count;) {
        const size_t vl   = __riscv_vsetvl_e32m4(static_cast<size_t>(count - i));
        vfloat32m4_t f32v = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(src_f16 + i, vl), vl);
        __riscv_vse8_v_i8m1(dst + i, QuantizeF32VecToI8(f32v, qp, vl), vl);
        i += static_cast<int64_t>(vl);
    }
#else
    for (; i < count; ++i) {
        dst[i] = QuantizeScalarToI8(static_cast<float>(src[i]), qp);
    }
#endif
}

template <typename ComputeT> inline void ConvertU8LineNoNorm(const uint8_t * src, ComputeT * dst, int64_t count) {
    int64_t i = 0;
#if defined(__riscv_v_intrinsic)
    if constexpr (sizeof(ComputeT) == 2) {
#if defined(__riscv_zvfh)
        auto * out_f16 = reinterpret_cast<_Float16 *>(dst);
        for (; i < count;) {
            const size_t       vl = __riscv_vsetvl_e8m1(static_cast<size_t>(count - i));
            const vuint8m1_t   u8 = __riscv_vle8_v_u8m1(src + i, vl);
            const vfloat16m2_t xf = __riscv_vfwcvt_f_xu_v_f16m2(u8, vl);
            __riscv_vse16_v_f16m2(out_f16 + i, xf, vl);
            i += static_cast<int64_t>(vl);
        }
        return;
#endif
    } else if constexpr (sizeof(ComputeT) == 4) {
        auto * out_f32 = reinterpret_cast<float *>(dst);
        for (; i < count;) {
            const size_t       vl  = __riscv_vsetvl_e8m1(static_cast<size_t>(count - i));
            const vuint8m1_t   u8  = __riscv_vle8_v_u8m1(src + i, vl);
            const vuint32m4_t  u32 = __riscv_vzext_vf4_u32m4(u8, vl);
            const vfloat32m4_t xf  = __riscv_vfcvt_f_xu_v_f32m4(u32, vl);
            __riscv_vse32_v_f32m4(out_f32 + i, xf, vl);
            i += static_cast<int64_t>(vl);
        }
        return;
    }
#endif
    for (; i < count; ++i) {
        dst[i] = static_cast<ComputeT>(static_cast<float>(src[i]));
    }
}

template <typename ComputeT>
void GatherPatchAtNhwc(const Context &          ctx,
                       const uint8_t *          x_base,
                       const InputQuantParams & qp,
                       int64_t                  batch,
                       int64_t                  r,
                       int64_t                  c,
                       ComputeT *               dst) {
    const auto &    a        = ctx.attributes;
    const int64_t   sx0      = ctx.x_strides_bytes[0];
    const int64_t   sx1      = ctx.x_strides_bytes[1];
    const int64_t   sx2      = ctx.x_strides_bytes[2];
    const int64_t   sx3      = ctx.x_strides_bytes[3];
    const uint8_t * patch_p0 = x_base + batch * sx0 + (r * a.ph) * sx1 + (c * a.pw) * sx2;
    const int64_t   line_len = a.pw * a.ic;

    if constexpr (std::is_same_v<ComputeT, int8_t>) {
        if (ctx.x_dtype == ::spacemit::core::dtype::kFloat32) {
            const bool contig = (sx3 == 4 && sx2 == a.ic * 4);
            for (int64_t kh = 0; kh < a.ph; ++kh) {
                const uint8_t * row_p = patch_p0 + kh * sx1;
                int8_t *        out_p = dst + kh * line_len;
                if (contig) {
                    ConvertF32LineToI8(reinterpret_cast<const float *>(row_p), out_p, line_len, qp);
                } else {
                    for (int64_t kw = 0; kw < a.pw; ++kw) {
                        for (int64_t ch = 0; ch < a.ic; ++ch) {
                            float v;
                            std::memcpy(&v, row_p + kw * sx2 + ch * sx3, sizeof(v));
                            out_p[kw * a.ic + ch] = QuantizeScalarToI8(v, qp);
                        }
                    }
                }
            }
            return;
        }
        if (ctx.x_dtype == ::spacemit::core::dtype::kFloat16) {
            const bool contig = (sx3 == 2 && sx2 == a.ic * 2);
            for (int64_t kh = 0; kh < a.ph; ++kh) {
                const uint8_t * row_p = patch_p0 + kh * sx1;
                int8_t *        out_p = dst + kh * line_len;
                if (contig) {
                    ConvertF16LineToI8(reinterpret_cast<const _spe_fp16_ *>(row_p), out_p, line_len, qp);
                } else {
                    for (int64_t kw = 0; kw < a.pw; ++kw) {
                        for (int64_t ch = 0; ch < a.ic; ++ch) {
                            _spe_fp16_ h;
                            std::memcpy(&h, row_p + kw * sx2 + ch * sx3, sizeof(h));
                            out_p[kw * a.ic + ch] = QuantizeScalarToI8(static_cast<float>(h), qp);
                        }
                    }
                }
            }
            return;
        }
    }

    if constexpr (!std::is_same_v<ComputeT, int8_t>) {
        if (ctx.x_dtype == ::spacemit::core::dtype::kUInt8) {
            const bool contig = (sx3 == 1 && sx2 == a.ic);
            if (a.norm_count > 0) {
#if defined(__riscv_v_intrinsic)
                if (contig) {
                    const size_t vl_full = __riscv_vsetvl_e8m1(static_cast<size_t>(line_len));
                    if (static_cast<int64_t>(vl_full) == line_len) {
                        if (a.norm_count == 1) {
                            const float sc = a.norm_scale[0];
                            const float bi = a.norm_bias[0];
                            if constexpr (sizeof(ComputeT) == 2) {
#if defined(__riscv_zvfh)
                                if (ctx.use_fp16_norm_fma) {
                                    const _Float16     s16 = static_cast<_Float16>(sc);
                                    const vfloat16m2_t vb  = __riscv_vfmv_v_f_f16m2(static_cast<_Float16>(bi), vl_full);
                                    for (int64_t kh = 0; kh < a.ph; ++kh) {
                                        const vuint8m1_t   u8 = __riscv_vle8_v_u8m1(patch_p0 + kh * sx1, vl_full);
                                        const vfloat16m2_t xf = __riscv_vfwcvt_f_xu_v_f16m2(u8, vl_full);
                                        const vfloat16m2_t v  = __riscv_vfmacc_vf_f16m2(vb, s16, xf, vl_full);
                                        __riscv_vse16_v_f16m2(reinterpret_cast<_Float16 *>(dst + kh * line_len), v,
                                                              vl_full);
                                    }
                                    return;
                                }
                                const vfloat32m4_t vb = __riscv_vfmv_v_f_f32m4(bi, vl_full);
                                for (int64_t kh = 0; kh < a.ph; ++kh) {
                                    const vuint8m1_t   u8   = __riscv_vle8_v_u8m1(patch_p0 + kh * sx1, vl_full);
                                    const vuint32m4_t  u32  = __riscv_vzext_vf4_u32m4(u8, vl_full);
                                    const vfloat32m4_t xf   = __riscv_vfcvt_f_xu_v_f32m4(u32, vl_full);
                                    const vfloat32m4_t f32v = __riscv_vfmacc_vf_f32m4(vb, sc, xf, vl_full);
                                    const vfloat16m2_t v    = __riscv_vfncvt_f_f_w_f16m2(f32v, vl_full);
                                    __riscv_vse16_v_f16m2(reinterpret_cast<_Float16 *>(dst + kh * line_len), v,
                                                          vl_full);
                                }
                                return;
#endif
                            } else {
                                const vfloat32m4_t vb = __riscv_vfmv_v_f_f32m4(bi, vl_full);
                                for (int64_t kh = 0; kh < a.ph; ++kh) {
                                    const vuint8m1_t   u8  = __riscv_vle8_v_u8m1(patch_p0 + kh * sx1, vl_full);
                                    const vuint32m4_t  u32 = __riscv_vzext_vf4_u32m4(u8, vl_full);
                                    const vfloat32m4_t xf  = __riscv_vfcvt_f_xu_v_f32m4(u32, vl_full);
                                    const vfloat32m4_t v   = __riscv_vfmacc_vf_f32m4(vb, sc, xf, vl_full);
                                    __riscv_vse32_v_f32m4(reinterpret_cast<float *>(dst + kh * line_len), v, vl_full);
                                }
                                return;
                            }
                        } else if (line_len <= 128) {
                            if constexpr (sizeof(ComputeT) == 2) {
#if defined(__riscv_zvfh)
                                if (ctx.use_fp16_norm_fma) {
                                    _Float16 s_line[128], b_line[128];
                                    for (int64_t i = 0; i < line_len; ++i) {
                                        const int64_t ch = i % a.ic;
                                        s_line[i]        = static_cast<_Float16>(a.norm_scale[ch]);
                                        b_line[i]        = static_cast<_Float16>(a.norm_bias[ch]);
                                    }
                                    const vfloat16m2_t vs = __riscv_vle16_v_f16m2(s_line, vl_full);
                                    const vfloat16m2_t vb = __riscv_vle16_v_f16m2(b_line, vl_full);
                                    for (int64_t kh = 0; kh < a.ph; ++kh) {
                                        const vuint8m1_t   u8 = __riscv_vle8_v_u8m1(patch_p0 + kh * sx1, vl_full);
                                        const vfloat16m2_t xf = __riscv_vfwcvt_f_xu_v_f16m2(u8, vl_full);
                                        const vfloat16m2_t v  = __riscv_vfmacc_vv_f16m2(vb, vs, xf, vl_full);
                                        __riscv_vse16_v_f16m2(reinterpret_cast<_Float16 *>(dst + kh * line_len), v,
                                                              vl_full);
                                    }
                                    return;
                                }
                                float s_line[128], b_line[128];
                                for (int64_t i = 0; i < line_len; ++i) {
                                    const int64_t ch = i % a.ic;
                                    s_line[i]        = a.norm_scale[ch];
                                    b_line[i]        = a.norm_bias[ch];
                                }
                                const vfloat32m4_t vs = __riscv_vle32_v_f32m4(s_line, vl_full);
                                const vfloat32m4_t vb = __riscv_vle32_v_f32m4(b_line, vl_full);
                                for (int64_t kh = 0; kh < a.ph; ++kh) {
                                    const vuint8m1_t   u8   = __riscv_vle8_v_u8m1(patch_p0 + kh * sx1, vl_full);
                                    const vuint32m4_t  u32  = __riscv_vzext_vf4_u32m4(u8, vl_full);
                                    const vfloat32m4_t xf   = __riscv_vfcvt_f_xu_v_f32m4(u32, vl_full);
                                    const vfloat32m4_t f32v = __riscv_vfmacc_vv_f32m4(vb, vs, xf, vl_full);
                                    const vfloat16m2_t v    = __riscv_vfncvt_f_f_w_f16m2(f32v, vl_full);
                                    __riscv_vse16_v_f16m2(reinterpret_cast<_Float16 *>(dst + kh * line_len), v,
                                                          vl_full);
                                }
                                return;
#endif
                            } else {
                                float s_line[128], b_line[128];
                                for (int64_t i = 0; i < line_len; ++i) {
                                    const int64_t ch = i % a.ic;
                                    s_line[i]        = a.norm_scale[ch];
                                    b_line[i]        = a.norm_bias[ch];
                                }
                                const vfloat32m4_t vs = __riscv_vle32_v_f32m4(s_line, vl_full);
                                const vfloat32m4_t vb = __riscv_vle32_v_f32m4(b_line, vl_full);
                                for (int64_t kh = 0; kh < a.ph; ++kh) {
                                    const vuint8m1_t   u8  = __riscv_vle8_v_u8m1(patch_p0 + kh * sx1, vl_full);
                                    const vuint32m4_t  u32 = __riscv_vzext_vf4_u32m4(u8, vl_full);
                                    const vfloat32m4_t xf  = __riscv_vfcvt_f_xu_v_f32m4(u32, vl_full);
                                    const vfloat32m4_t v   = __riscv_vfmacc_vv_f32m4(vb, vs, xf, vl_full);
                                    __riscv_vse32_v_f32m4(reinterpret_cast<float *>(dst + kh * line_len), v, vl_full);
                                }
                                return;
                            }
                        }
                    }
                }
#endif
                for (int64_t kh = 0; kh < a.ph; ++kh) {
                    const uint8_t * row_p = patch_p0 + kh * sx1;
                    ComputeT *      out_p = dst + kh * line_len;
                    if (contig && a.norm_count == 1) {
                        if constexpr (sizeof(ComputeT) == 2) {
                            if (ctx.use_fp16_norm_fma) {
                                ConvertU8LineAffineFp16(row_p, a.norm_scale[0], a.norm_bias[0],
                                                        reinterpret_cast<_spe_fp16_ *>(out_p), line_len);
                            } else {
                                ConvertU8LineAffineFp32ToFp16(row_p, a.norm_scale[0], a.norm_bias[0],
                                                              reinterpret_cast<_spe_fp16_ *>(out_p), line_len);
                            }
                        } else {
                            ConvertU8LineAffineFp32(row_p, a.norm_scale[0], a.norm_bias[0],
                                                    reinterpret_cast<float *>(out_p), line_len);
                        }
                    } else if (contig) {
                        for (int64_t kw = 0; kw < a.pw; ++kw) {
                            const uint8_t * px = row_p + kw * a.ic;
                            ComputeT *      ox = out_p + kw * a.ic;
                            for (int64_t ch = 0; ch < a.ic; ++ch) {
                                ox[ch] = static_cast<ComputeT>(
                                    std::fma(static_cast<float>(px[ch]), a.norm_scale[ch], a.norm_bias[ch]));
                            }
                        }
                    } else {
                        for (int64_t kw = 0; kw < a.pw; ++kw) {
                            for (int64_t ch = 0; ch < a.ic; ++ch) {
                                const uint8_t u       = row_p[kw * sx2 + ch * sx3];
                                const int64_t idx     = (a.norm_count == 1) ? 0 : ch;
                                out_p[kw * a.ic + ch] = static_cast<ComputeT>(
                                    std::fma(static_cast<float>(u), a.norm_scale[idx], a.norm_bias[idx]));
                            }
                        }
                    }
                }
            } else {
                for (int64_t kh = 0; kh < a.ph; ++kh) {
                    const uint8_t * row_p = patch_p0 + kh * sx1;
                    ComputeT *      out_p = dst + kh * line_len;
                    if (contig) {
                        ConvertU8LineNoNorm(row_p, out_p, line_len);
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

    // Same dtype NHWC copy (INT8->INT8, FP16->FP16 or FP32->FP32).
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
void GatherPatchAtNchw(const Context &          ctx,
                       const uint8_t *          x_base,
                       const InputQuantParams & qp,
                       int64_t                  batch,
                       int64_t                  r,
                       int64_t                  c,
                       ComputeT *               dst) {
    const auto &    a          = ctx.attributes;
    const int64_t   sx0        = ctx.x_strides_bytes[0];
    const int64_t   sx1        = ctx.x_strides_bytes[1];
    const int64_t   sx2        = ctx.x_strides_bytes[2];
    const int64_t   sx3        = ctx.x_strides_bytes[3];
    const uint8_t * batch_base = x_base + batch * sx0 + (r * a.ph) * sx2 + (c * a.pw) * sx3;
    const int64_t   patch_area = a.ph * a.pw;

    if constexpr (std::is_same_v<ComputeT, int8_t>) {
        if (ctx.x_dtype == ::spacemit::core::dtype::kFloat32) {
            const bool contig = (sx3 == 4);
#if defined(__riscv_v_intrinsic)
            if (contig) {
                const size_t vl_full = __riscv_vsetvl_e32m1(static_cast<size_t>(a.pw));
                if (static_cast<int64_t>(vl_full) == a.pw) {
                    for (int64_t ch = 0; ch < a.ic; ++ch) {
                        const uint8_t * ch_base = batch_base + ch * sx1;
                        int8_t *        ch_dst  = dst + ch * patch_area;
                        for (int64_t kh = 0; kh < a.ph; ++kh) {
                            vfloat32m1_t v =
                                __riscv_vle32_v_f32m1(reinterpret_cast<const float *>(ch_base + kh * sx2), vl_full);
                            v                     = __riscv_vfmul_vf_f32m1(v, qp.inv_scale, vl_full);
                            const vbool32_t nan   = __riscv_vmfne_vv_f32m1_b32(v, v, vl_full);
                            v                     = __riscv_vfmerge_vfm_f32m1(v, 0.0f, nan, vl_full);
                            v                     = __riscv_vfmax_vf_f32m1(v, qp.lower, vl_full);
                            v                     = __riscv_vfmin_vf_f32m1(v, qp.upper, vl_full);
                            vint32m1_t q32        = __riscv_vfcvt_x_f_v_i32m1_rm(v, __RISCV_FRM_RNE, vl_full);
                            q32                   = __riscv_vadd_vx_i32m1(q32, qp.zp, vl_full);
                            const vint16mf2_t q16 = __riscv_vncvt_x_x_w_i16mf2(q32, vl_full);
                            __riscv_vse8_v_i8mf4(ch_dst + kh * a.pw, __riscv_vncvt_x_x_w_i8mf4(q16, vl_full), vl_full);
                        }
                    }
                    return;
                }
            }
#endif
            for (int64_t ch = 0; ch < a.ic; ++ch) {
                const uint8_t * ch_base = batch_base + ch * sx1;
                int8_t *        ch_dst  = dst + ch * patch_area;
                for (int64_t kh = 0; kh < a.ph; ++kh) {
                    const uint8_t * row_p = ch_base + kh * sx2;
                    int8_t *        out_p = ch_dst + kh * a.pw;
                    if (contig) {
                        ConvertF32LineToI8(reinterpret_cast<const float *>(row_p), out_p, a.pw, qp);
                    } else {
                        for (int64_t kw = 0; kw < a.pw; ++kw) {
                            float v;
                            std::memcpy(&v, row_p + kw * sx3, sizeof(v));
                            out_p[kw] = QuantizeScalarToI8(v, qp);
                        }
                    }
                }
            }
            return;
        }
        if (ctx.x_dtype == ::spacemit::core::dtype::kFloat16) {
            const bool contig = (sx3 == 2);
            for (int64_t ch = 0; ch < a.ic; ++ch) {
                const uint8_t * ch_base = batch_base + ch * sx1;
                int8_t *        ch_dst  = dst + ch * patch_area;
                for (int64_t kh = 0; kh < a.ph; ++kh) {
                    const uint8_t * row_p = ch_base + kh * sx2;
                    int8_t *        out_p = ch_dst + kh * a.pw;
                    if (contig) {
                        ConvertF16LineToI8(reinterpret_cast<const _spe_fp16_ *>(row_p), out_p, a.pw, qp);
                    } else {
                        for (int64_t kw = 0; kw < a.pw; ++kw) {
                            _spe_fp16_ h;
                            std::memcpy(&h, row_p + kw * sx3, sizeof(h));
                            out_p[kw] = QuantizeScalarToI8(static_cast<float>(h), qp);
                        }
                    }
                }
            }
            return;
        }
    }

    if constexpr (!std::is_same_v<ComputeT, int8_t>) {
        if (ctx.x_dtype == ::spacemit::core::dtype::kUInt8) {
            const bool contig = (sx3 == 1);
            for (int64_t ch = 0; ch < a.ic; ++ch) {
                const uint8_t * ch_base = batch_base + ch * sx1;
                ComputeT *      ch_dst  = dst + ch * patch_area;
                if (a.norm_count > 0) {
                    const int64_t idx = (a.norm_count == 1) ? 0 : ch;
                    const float   sc  = a.norm_scale[idx];
                    const float   bi  = a.norm_bias[idx];
                    for (int64_t kh = 0; kh < a.ph; ++kh) {
                        const uint8_t * row_p = ch_base + kh * sx2;
                        ComputeT *      out_p = ch_dst + kh * a.pw;
                        if (contig) {
                            if constexpr (sizeof(ComputeT) == 2) {
                                if (ctx.use_fp16_norm_fma) {
                                    ConvertU8LineAffineFp16(row_p, sc, bi, reinterpret_cast<_spe_fp16_ *>(out_p), a.pw);
                                } else {
                                    ConvertU8LineAffineFp32ToFp16(row_p, sc, bi, reinterpret_cast<_spe_fp16_ *>(out_p),
                                                                  a.pw);
                                }
                            } else {
                                ConvertU8LineAffineFp32(row_p, sc, bi, reinterpret_cast<float *>(out_p), a.pw);
                            }
                        } else {
                            for (int64_t kw = 0; kw < a.pw; ++kw) {
                                out_p[kw] =
                                    static_cast<ComputeT>(std::fma(static_cast<float>(row_p[kw * sx3]), sc, bi));
                            }
                        }
                    }
                } else {
                    for (int64_t kh = 0; kh < a.ph; ++kh) {
                        const uint8_t * row_p = ch_base + kh * sx2;
                        ComputeT *      out_p = ch_dst + kh * a.pw;
                        if (contig) {
                            ConvertU8LineNoNorm(row_p, out_p, a.pw);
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

    // Same dtype NCHW copy (INT8->INT8, FP16->FP16 or FP32->FP32).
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
void GatherPatchRowsImpl(const Context &          ctx,
                         const uint8_t *          x_base,
                         const InputQuantParams & qp,
                         int64_t                  m_start,
                         int64_t                  rows,
                         ComputeT *               dst) {
    if (ctx.attributes.merge_depth == 0) {
        // Division-free stepping across standard row-major patch coordinates.
        int64_t batch = m_start / ctx.tokens_per_image;
        int64_t rem   = m_start % ctx.tokens_per_image;
        int64_t r     = rem / ctx.wp;
        int64_t c     = rem % ctx.wp;
        for (int64_t i = 0; i < rows; ++i) {
            if constexpr (NHWC) {
                GatherPatchAtNhwc<ComputeT>(ctx, x_base, qp, batch, r, c, dst + i * ctx.k);
            } else {
                GatherPatchAtNchw<ComputeT>(ctx, x_base, qp, batch, r, c, dst + i * ctx.k);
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
            GatherPatchAtNhwc<ComputeT>(ctx, x_base, qp, batch, r, c, dst + i * ctx.k);
        } else {
            GatherPatchAtNchw<ComputeT>(ctx, x_base, qp, batch, r, c, dst + i * ctx.k);
        }
    }
}

void GatherPatchTile(const Context &          ctx,
                     const uint8_t *          x_base,
                     const InputQuantParams & qp,
                     int64_t                  m_start,
                     int64_t                  rows,
                     uint8_t *                a_raw) {
    if (ctx.compute_bytes == 1) {
        auto * dst = reinterpret_cast<int8_t *>(a_raw);
        if (ctx.attributes.nhwc) {
            GatherPatchRowsImpl<int8_t, true>(ctx, x_base, qp, m_start, rows, dst);
        } else {
            GatherPatchRowsImpl<int8_t, false>(ctx, x_base, qp, m_start, rows, dst);
        }
    } else if (ctx.compute_bytes == 2) {
        auto * dst = reinterpret_cast<_spe_fp16_ *>(a_raw);
        if (ctx.attributes.nhwc) {
            GatherPatchRowsImpl<_spe_fp16_, true>(ctx, x_base, qp, m_start, rows, dst);
        } else {
            GatherPatchRowsImpl<_spe_fp16_, false>(ctx, x_base, qp, m_start, rows, dst);
        }
    } else {
        auto * dst = reinterpret_cast<float *>(a_raw);
        if (ctx.attributes.nhwc) {
            GatherPatchRowsImpl<float, true>(ctx, x_base, qp, m_start, rows, dst);
        } else {
            GatherPatchRowsImpl<float, false>(ctx, x_base, qp, m_start, rows, dst);
        }
    }
}

// Direct horizontal-strip fused quantize + pack for contiguous NCHW FP32->INT8
// when each patch line or patch plane aligns with `kb` (e.g. ViT pw==16==kb,
// Swin ph*pw==16==kb). Quantizes a full horizontal run of patches per RVV
// e32m4 pass and writes straight into packed A panels, skipping a_raw & pack_a.
bool TryGatherAndPackNchwF32ToI8Direct(const Context &          ctx,
                                       const uint8_t *          x_base,
                                       const InputQuantParams & qp,
                                       int64_t                  m0,
                                       int64_t                  rows,
                                       uint8_t *                a_packed) {
    const auto & a = ctx.attributes;
    if (ctx.pack_mode == PackMode::kGeneric) {
        return false;
    }
    const bool line_aligned = (ctx.pack_mode == PackMode::kDirectNchwF32ToI8Line);

    const int64_t sx0   = ctx.x_strides_bytes[0];
    const int64_t sx1   = ctx.x_strides_bytes[1];
    const int64_t sx2   = ctx.x_strides_bytes[2];
    const uint8_t zp_u8 = static_cast<uint8_t>(static_cast<int8_t>(qp.zp));
    int64_t       batch = m0 / ctx.tokens_per_image;
    int64_t       rem   = m0 % ctx.tokens_per_image;
    int64_t       r     = rem / ctx.wp;
    int64_t       c     = rem % ctx.wp;

    for (int64_t off = 0, panel = 0; off < rows; off += a.mb, ++panel) {
        const int64_t blk_rows     = std::min(a.mb, rows - off);
        uint8_t *     panel_packed = a_packed + panel * ctx.a_row_bytes;

        for (int64_t row = 0; row < blk_rows;) {
            const int64_t   run        = std::min(blk_rows - row, ctx.wp - c);
            const uint8_t * run_x_base = x_base + batch * sx0 + (r * a.ph) * sx2 + (c * a.pw) * 4;

            if (line_aligned) {
                const int64_t elems = run * a.pw;
                for (int64_t ch = 0; ch < a.ic; ++ch) {
                    const uint8_t * ch_base = run_x_base + ch * sx1;
                    for (int64_t kh = 0; kh < a.ph; ++kh) {
                        const int64_t k_blk = ch * a.ph + kh;
                        auto * dst = reinterpret_cast<int8_t *>(panel_packed + k_blk * ctx.a_block_bytes) + row * a.kb;
                        ConvertF32LineToI8(reinterpret_cast<const float *>(ch_base + kh * sx2), dst, elems, qp);
                    }
                }
            } else {
                // plane_aligned: a.ph * a.pw == a.kb and a.pw == 4 (e.g. Swin 4x4, kb=16).
                for (int64_t ch = 0; ch < a.ic; ++ch) {
                    const uint8_t * ch_base = run_x_base + ch * sx1;
                    uint8_t *       dst_blk = panel_packed + ch * ctx.a_block_bytes;
                    for (int64_t kh = 0; kh < a.ph; ++kh) {
                        const auto * src_f32 = reinterpret_cast<const float *>(ch_base + kh * sx2);
                        uint8_t *    dst_kh  = dst_blk + row * a.kb + kh * 4;
#if defined(__riscv_v_intrinsic)
                        int64_t j = 0;
                        while (j < run) {
                            const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>((run - j) * 4));
                            // Ensure whole 4-element patch rows; fallback scalar if VLEN < 128b.
                            if ((vl & 3U) != 0U) {
                                break;
                            }
                            const vint8m1_t q8 = QuantizeF32VecToI8(__riscv_vle32_v_f32m4(src_f32 + j * 4, vl), qp, vl);
                            const vint32m1_t packed4 = __riscv_vreinterpret_v_i8m1_i32m1(q8);
                            const size_t     patches = vl / 4U;
                            __riscv_vsse32_v_i32m1(reinterpret_cast<int32_t *>(dst_kh + j * a.kb),
                                                   static_cast<ptrdiff_t>(a.kb), packed4, patches);
                            j += static_cast<int64_t>(patches);
                        }
                        for (; j < run; ++j) {
                            auto * dst_p = reinterpret_cast<int8_t *>(dst_kh + j * a.kb);
                            for (int64_t kw = 0; kw < 4; ++kw) {
                                dst_p[kw] = QuantizeScalarToI8(src_f32[j * 4 + kw], qp);
                            }
                        }
#else
                        for (int64_t j = 0; j < run; ++j) {
                            auto * dst_p = reinterpret_cast<int8_t *>(dst_kh + j * a.kb);
                            for (int64_t kw = 0; kw < 4; ++kw) {
                                dst_p[kw] = QuantizeScalarToI8(src_f32[j * 4 + kw], qp);
                            }
                        }
#endif
                    }
                }
            }

            row += run;
            c += run;
            if (c == ctx.wp) {
                c = 0;
                if (++r == ctx.hp) {
                    r = 0;
                    ++batch;
                }
            }
        }

        if (blk_rows < a.mb) {
            const size_t tail_bytes = static_cast<size_t>(a.mb - blk_rows) * static_cast<size_t>(a.kb);
            for (int64_t k_blk = 0; k_blk < ctx.kc; ++k_blk) {
                std::memset(panel_packed + k_blk * ctx.a_block_bytes + blk_rows * a.kb, zp_u8, tail_bytes);
            }
        }
    }
    return true;
}

// Gather and pack a multi-mb macro-tile [m0, m0 + rows) into contiguous packed
// panels at `a_packed`, staging only 1 mb block at a time in `a_raw` so TCM
// space is maximized for A and B panels.
void GatherAndPackMacroTile(const Context &          ctx,
                            const uint8_t *          x_base,
                            const InputQuantParams & qp,
                            void *                   pad,
                            int64_t                  m0,
                            int64_t                  rows,
                            uint8_t *                a_raw,
                            uint8_t *                a_packed) {
    if (TryGatherAndPackNchwF32ToI8Direct(ctx, x_base, qp, m0, rows, a_packed)) {
        return;
    }
    const auto &  a          = ctx.attributes;
    const int64_t row_stride = ctx.k * ctx.compute_bytes;
    for (int64_t off = 0, panel = 0; off < rows; off += a.mb, ++panel) {
        const int64_t blk_rows = std::min(a.mb, rows - off);
        GatherPatchTile(ctx, x_base, qp, m0 + off, blk_rows, a_raw);
        ctx.kernels->pack_a(a_raw, 0, { row_stride, ctx.compute_bytes }, a_packed + panel * ctx.a_row_bytes, 0,
                            { ctx.a_row_bytes, ctx.a_block_bytes }, { blk_rows, ctx.k }, { 1, ctx.kc, a.mb, a.kb },
                            pad);
    }
}

bool IsScalarTensor(const DLTensor & t) {
    if (t.ndim == 0) {
        return true;
    }
    return t.ndim == 1 && t.shape != nullptr && t.shape[0] == 1;
}

bool ReadChannelTensorElems(const DLTensor & t, int64_t oc, int64_t padded_oc, int64_t * elems_out) {
    if (t.ndim < 1 || !t.shape) {
        return false;
    }
    int64_t prod = 1;
    for (int32_t i = 0; i < t.ndim; ++i) {
        if (t.shape[i] <= 0 || !CheckedMulI64(prod, t.shape[i], &prod)) {
            return false;
        }
    }
    if (prod != oc && prod != padded_oc) {
        return false;
    }
    *elems_out = prod;
    return true;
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
    const bool is_int8 = (compute_dtype == ::spacemit::core::dtype::kInt8);
    const bool is_float_out =
        (out_dtype == ::spacemit::core::dtype::kFloat16 || out_dtype == ::spacemit::core::dtype::kFloat32);
    if (is_int8) {
        if (out_dtype != ::spacemit::core::dtype::kInt8 && !is_float_out) {
            return "int8 patch_embed supports INT8, FP16 or FP32 output only";
        }
        if (attributes.perm_inner || attributes.norm_count != 0) {
            return "int8 patch_embed forbids perm_inner and norm_scale/norm_bias";
        }
        if (attributes.has_residual && out_dtype == ::spacemit::core::dtype::kInt8) {
            return "int8-output patch_embed does not support fused residual";
        }
    } else if (compute_dtype != out_dtype || !is_float_out) {
        return "float patch_embed supports FP16 and FP32 compute/output only";
    }
    if (attributes.ph <= 0 || attributes.pw <= 0 || attributes.ic <= 0 || attributes.oc <= 0 || attributes.mb <= 0 ||
        attributes.nb <= 0 || attributes.kb <= 0 || attributes.mh <= 0 || attributes.mw <= 0 ||
        attributes.merge_depth < 0 || attributes.merge_depth > kMaxMergeDepth || attributes.output_kind < 0 ||
        attributes.output_kind > 2 || attributes.norm_count < 0 || attributes.norm_count > kMaxNormChannels ||
        (attributes.norm_count != 0 && attributes.norm_count != 1 && attributes.norm_count != attributes.ic)) {
        return "invalid patch_embed attributes";
    }
    for (int64_t i = 0; i < attributes.norm_count; ++i) {
        if (!std::isfinite(attributes.norm_scale[i]) || !std::isfinite(attributes.norm_bias[i])) {
            return "patch_embed norm_scale/norm_bias must be finite";
        }
    }

    const bool hp_bias = (attributes.epilogue & (1u << sk::spe_epilogue_type::HP_ADD_BIAS)) != 0;
    const bool hp_req  = (attributes.epilogue & (1u << sk::spe_epilogue_type::HP_REQUANT)) != 0;
    const bool hp_deq  = (attributes.epilogue & (1u << sk::spe_epilogue_type::HP_DEQUANT)) != 0;
    const bool ord_req = (attributes.epilogue & (1u << sk::spe_epilogue_type::REQUANT)) != 0;
    const bool ord_deq = (attributes.epilogue & (1u << sk::spe_epilogue_type::DEQUANT)) != 0;
    const bool is_hp   = is_int8 && (hp_req || hp_deq);
    const bool is_deq  = is_int8 && is_float_out;
    if (is_int8) {
        if (is_deq) {
            if (is_hp ? !(hp_deq && hp_bias && !hp_req && !ord_req && !ord_deq) :
                        !(ord_deq && !hp_bias && !hp_req && !hp_deq && !ord_req)) {
                return "real-output int8 patch_embed epilogue mismatch";
            }
        } else {
            if (is_hp ? !(hp_req && hp_bias && !hp_deq && !ord_req && !ord_deq) :
                        !(ord_req && !hp_bias && !hp_req && !hp_deq && !ord_deq)) {
                return "int8-output patch_embed epilogue mismatch";
            }
        }
    } else if (hp_bias || hp_req || hp_deq || ord_req || ord_deq) {
        return "float patch_embed must not carry quantized or HP epilogue flags";
    }

    struct KernelCacheKey {
        uint64_t arch;
        uint32_t compute_key;
        uint32_t out_key;
        int64_t  mb, nb, kb;
        bool     perm_inner;
        size_t   epilogue;
        bool     has_residual;

        bool operator<(const KernelCacheKey & o) const noexcept {
            return std::tie(arch, compute_key, out_key, mb, nb, kb, perm_inner, epilogue, has_residual) <
                   std::tie(o.arch, o.compute_key, o.out_key, o.mb, o.nb, o.kb, o.perm_inner, o.epilogue,
                            o.has_residual);
        }
    };

    const KernelCacheKey key{
        arch,
        ::spacemit::core::DTypeKey(compute_dtype),
        ::spacemit::core::DTypeKey(out_dtype),
        attributes.mb,
        attributes.nb,
        attributes.kb,
        attributes.perm_inner,
        attributes.epilogue,
        attributes.has_residual,
    };
    static std::mutex                          kCacheMu;
    static std::deque<Kernels>                 kCacheStorage;
    static std::map<KernelCacheKey, Kernels *> kCacheMap;

    const Kernels * cached = nullptr;
    {
        std::lock_guard<std::mutex> lock(kCacheMu);
        if (const auto it = kCacheMap.find(key); it != kCacheMap.end()) {
            cached = it->second;
        }
    }
    if (!cached) {
        Kernels kernels{};
        kernels.pack_a = ResolvePackA(arch, compute_dtype, attributes.mb, attributes.kb);
        if (!kernels.pack_a) {
            return "missing patch_embed pack_a kernel";
        }
        if (attributes.has_residual) {
            kernels.matrix_add = ResolveMmt4dAdd(arch, compute_dtype, out_dtype, attributes.mb, attributes.nb,
                                                 attributes.kb, attributes.perm_inner, attributes.epilogue);
            if (!kernels.matrix_add) {
                return "missing patch_embed mmt4d_add kernel";
            }
        } else {
            kernels.matrix = ResolveMmt4d(arch, compute_dtype, out_dtype, attributes.mb, attributes.nb, attributes.kb,
                                          attributes.perm_inner, attributes.epilogue);
            if (!kernels.matrix) {
                return "missing patch_embed mmt4d kernel";
            }
        }
        kernels.copy = sk::get_spe_memcpy_function(arch);
        std::lock_guard<std::mutex> lock(kCacheMu);
        auto &                      slot = kCacheMap[key];
        if (!slot) {
            kCacheStorage.push_back(std::move(kernels));
            slot = &kCacheStorage.back();
        }
        cached = slot;
    }

    const auto core_arch = SpineArchInfoDef{ arch }.fields.core_arch_id;
    out->attributes      = attributes;
    out->compute_dtype   = compute_dtype;
    out->out_dtype       = out_dtype;
    out->is_int8         = is_int8;
    out->is_hp           = is_hp;
    out->is_dequant      = is_deq;
    out->hp_bias         = hp_bias;
    out->use_hw_tcm      = ::spacemit::core::GetTargetHardwareProfile(core_arch).has_hardware_tcm;
    out->kernels         = cached;
    return nullptr;
}

const char * BindPlan(const Selection &                     selection,
                      const DLTensor *                      inputs,
                      int64_t                               input_size,
                      const DLTensor &                      output,
                      int64_t                               workers,
                      workspace_detail::Prepared<Context> * result,
                      size_t                                shared_mem_bytes) {
    if (!inputs || !result || !selection.kernels || workers <= 0 || input_size < 4) {
        return "invalid patch_embed bind arguments";
    }
    const auto &     a = selection.attributes;
    const DLTensor & x = inputs[0];
    const DLTensor & w = inputs[1];
    const DLTensor & b = inputs[2];
    const DLTensor & p = inputs[3];

    if (x.ndim != 4 || !x.shape) {
        return "patch_embed input x must be rank-4";
    }
    const bool fused_input_quant = selection.is_int8 && x.dtype != ::spacemit::core::dtype::kInt8;
    int64_t    expected_inputs   = 4 + (a.has_residual ? 1 : 0);
    if (selection.is_int8) {
        expected_inputs += 1;          // quant_scale
        if (!selection.is_hp) {
            expected_inputs += 1;      // quant_correction
            if (!selection.is_dequant) {
                expected_inputs += 1;  // quant_out_zp
            }
        }
        if (fused_input_quant) {
            expected_inputs += 2;  // x_scale, x_zp
        }
    }
    if (input_size != expected_inputs) {
        return "patch_embed input count mismatch";
    }

    const bool valid_x_dtype =
        selection.is_int8 ?
            (x.dtype == ::spacemit::core::dtype::kInt8 || x.dtype == ::spacemit::core::dtype::kFloat32 ||
             x.dtype == ::spacemit::core::dtype::kFloat16) :
            (x.dtype == selection.compute_dtype || x.dtype == ::spacemit::core::dtype::kUInt8 ||
             (x.dtype == ::spacemit::core::dtype::kFloat32 &&
              selection.compute_dtype == ::spacemit::core::dtype::kFloat16));
    const DLDataType expected_bias_dtype =
        selection.hp_bias ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
    if (!valid_x_dtype || w.dtype != selection.compute_dtype || b.dtype != expected_bias_dtype ||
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
    int64_t       nc_nb  = 0;
    if (!CheckedMulI64(nc, a.nb, &nc_nb)) {
        return "patch_embed padded channels overflow";
    }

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
    int64_t bias_input_elems = 0;
    if (!ReadChannelTensorElems(b, a.oc, nc_nb, &bias_input_elems)) {
        return "patch_embed bias shape mismatch";
    }
    if (p.ndim != 1 || !p.shape || p.shape[0] < 1) {
        return "patch_embed pad shape mismatch";
    }

    Context ctx{};
    ctx.attributes           = a;
    ctx.kernels              = selection.kernels;
    ctx.x_dtype              = x.dtype;
    ctx.compute_dtype        = selection.compute_dtype;
    ctx.out_dtype            = selection.out_dtype;
    ctx.is_int8              = selection.is_int8;
    ctx.is_hp                = selection.is_hp;
    ctx.is_dequant           = selection.is_dequant;
    ctx.hp_bias              = selection.hp_bias;
    ctx.fused_input_quant    = fused_input_quant;
    ctx.use_hw_tcm           = selection.use_hw_tcm;
    ctx.compute_bytes        = ::spacemit::core::DTypeBytes(selection.compute_dtype);
    ctx.out_bytes            = ::spacemit::core::DTypeBytes(selection.out_dtype);
    ctx.bias_bytes_per_elem  = selection.hp_bias ? 2 : 4;
    ctx.scale_bytes_per_elem = selection.is_hp ? 2 : 4;
    ctx.bias_input_elems     = bias_input_elems;
    ctx.batch                = n;
    ctx.height               = h;
    ctx.width                = w_dim;
    ctx.hp                   = hp;
    ctx.wp                   = wp;
    ctx.hb                   = hp / a.mh;
    ctx.wb                   = wp / a.mw;
    ctx.block_area           = block_area;
    ctx.tokens_per_image     = tokens_per_image;
    ctx.total_tokens         = total_tokens;
    ctx.k                    = k;
    ctx.kc                   = kc;
    ctx.nc                   = nc;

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

    ctx.expected_input_count = input_size;
    if (a.norm_count > 0) {
        if (x.dtype != ::spacemit::core::dtype::kUInt8) {
            return "patch_embed norm_scale/norm_bias requires UINT8 x";
        }
        if (selection.compute_dtype == ::spacemit::core::dtype::kFloat16) {
            bool fp16_ok = true;
            for (int64_t i = 0; i < a.norm_count; ++i) {
                const float s_f16 = static_cast<float>(static_cast<_spe_fp16_>(a.norm_scale[i]));
                const float b_f16 = static_cast<float>(static_cast<_spe_fp16_>(a.norm_bias[i]));
                const float e_f16 =
                    static_cast<float>(static_cast<_spe_fp16_>(255.0f * a.norm_scale[i] + a.norm_bias[i]));
                // Require non-zero scales to stay in normal binary16 range (>= 2^-14) so FP16 FMA retains
                // full 11-bit mantissa precision; subnormal or overflowing scales fall back to FP32 FMA.
                if (!std::isfinite(s_f16) || !std::isfinite(b_f16) || !std::isfinite(e_f16) ||
                    (a.norm_scale[i] != 0.0f && std::abs(a.norm_scale[i]) < 6.103515625e-5f)) {
                    fp16_ok = false;
                    break;
                }
            }
            ctx.use_fp16_norm_fma = fp16_ok;
        }
    }
    int64_t slot = 4;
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
    if (ctx.is_int8) {
        const DLTensor & qs = inputs[slot];
        const DLDataType expected_scale_dtype =
            ctx.is_hp ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
        if (qs.dtype != expected_scale_dtype || !ReadChannelTensorElems(qs, a.oc, nc_nb, &ctx.scale_input_elems)) {
            return "patch_embed quant_scale shape/dtype mismatch";
        }
        ctx.quant_scale_slot = slot++;
        if (!ctx.is_hp) {
            const DLTensor & qc = inputs[slot];
            if (qc.dtype != ::spacemit::core::dtype::kInt32 ||
                !ReadChannelTensorElems(qc, a.oc, nc_nb, &ctx.corr_input_elems)) {
                return "patch_embed quant_correction shape/dtype mismatch";
            }
            ctx.quant_corr_slot = slot++;
            if (!ctx.is_dequant) {
                const DLTensor & qoz = inputs[slot];
                if (qoz.dtype != ::spacemit::core::dtype::kInt8 || !IsScalarTensor(qoz)) {
                    return "patch_embed quant_out_zp shape/dtype mismatch";
                }
                ctx.quant_out_zp_slot = slot++;
            }
        }
        if (ctx.fused_input_quant) {
            const DLTensor & xs = inputs[slot++];
            const DLTensor & xz = inputs[slot++];
            if (xs.dtype != ::spacemit::core::dtype::kFloat32 || !IsScalarTensor(xs) ||
                xz.dtype != ::spacemit::core::dtype::kInt8 || !IsScalarTensor(xz)) {
                return "patch_embed x_scale/x_zp shape/dtype mismatch";
            }
            ctx.x_scale_slot = slot - 2;
            ctx.x_zp_slot    = slot - 1;
        }
    }

    ctx.compact_io = ctx.out_view.compact && (!a.has_residual || ctx.res_view.compact);

    // Checked packed/raw buffer geometry calculations.
    int64_t mb_kb = 0, nb_kb = 0, raw_row_bytes = 0, a_raw_bytes_i64 = 0;
    if (!CheckedMulI64(a.mb, a.kb, &mb_kb) || !CheckedMulI64(mb_kb, ctx.compute_bytes, &ctx.a_block_bytes) ||
        !CheckedMulI64(kc, ctx.a_block_bytes, &ctx.a_row_bytes) || !CheckedMulI64(a.nb, a.kb, &nb_kb) ||
        !CheckedMulI64(nb_kb, ctx.compute_bytes, &ctx.b_block_bytes) ||
        !CheckedMulI64(kc, ctx.b_block_bytes, &ctx.b_row_bytes) ||
        !CheckedMulI64(k, ctx.compute_bytes, &raw_row_bytes) || !CheckedMulI64(a.mb, raw_row_bytes, &a_raw_bytes_i64)) {
        return "patch_embed packed stride or raw tile overflow";
    }
    size_t bias_bytes = 0, scale_bytes = 0, corr_bytes = 0;
    if (!CheckedMulSize(static_cast<size_t>(nc_nb), static_cast<size_t>(ctx.bias_bytes_per_elem), &bias_bytes)) {
        return "patch_embed bias buffer size overflow";
    }
    if (ctx.is_int8 &&
        !CheckedMulSize(static_cast<size_t>(nc_nb), static_cast<size_t>(ctx.scale_bytes_per_elem), &scale_bytes)) {
        return "patch_embed quant_scale buffer size overflow";
    }
    if (ctx.is_int8 && !ctx.is_hp && !CheckedMulSize(static_cast<size_t>(nc_nb), sizeof(int32_t), &corr_bytes)) {
        return "patch_embed quant_correction buffer size overflow";
    }
    if (ctx.compact_io && ctx.is_int8 && x.dtype == ::spacemit::core::dtype::kFloat32 && !a.nhwc &&
        a.merge_depth == 0 && ctx.x_strides_bytes[3] == 4) {
        if (a.pw == a.kb) {
            ctx.pack_mode = PackMode::kDirectNchwF32ToI8Line;
        } else if (a.ph * a.pw == a.kb && a.pw == 4) {
            ctx.pack_mode = PackMode::kDirectNchwF32ToI8Plane;
        }
    }
    const size_t a_raw_bytes = (ctx.pack_mode != PackMode::kGeneric) ? 0U : static_cast<size_t>(a_raw_bytes_i64);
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
    size_t fixed_tcm = 0, dummy_off = 0;
    if (!CheckedAdvance(&fixed_tcm, a_raw_bytes, &dummy_off) || !CheckedAdvance(&fixed_tcm, bias_bytes, &dummy_off) ||
        (ctx.is_int8 && !CheckedAdvance(&fixed_tcm, scale_bytes, &dummy_off)) ||
        (ctx.is_int8 && !ctx.is_hp && !CheckedAdvance(&fixed_tcm, corr_bytes, &dummy_off))) {
        return "patch_embed fixed scratch size overflow";
    }
    const size_t tcm_cap = (ctx.use_hw_tcm && shared_mem_bytes > 64U) ? (shared_mem_bytes - 64U) : 0U;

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
            // Entire worker B fits easily in TCM (e.g. Swin 4.5KB / 9KB / 18KB): pin B once!
            ctx.stage_b_in_tcm = true;
            ctx.stage_a_in_tcm = true;
            ctx.n_tile_blocks  = max_worker_n_blks;
            size_t aligned_b   = 0;
            workspace_detail::Align(full_worker_n_bytes, &aligned_b);
            const size_t rem_a = (ab_cap > aligned_b) ? (ab_cap - aligned_b) : 0U;
            ctx.m_tile_blocks  = std::clamp<int64_t>(static_cast<int64_t>(rem_a / a_row_sz), 1,
                                                     std::min<int64_t>(max_worker_m_blks, kMaxPinnedBMTileBlks));
        } else if (m_mul_ok && full_worker_m_bytes <= ab_cap && (ab_cap - full_worker_m_bytes) >= min_2b &&
                   max_worker_m_blks <= kMaxMTileBlocks) {
            // Entire worker A fits in TCM alongside >=2 B blocks (e.g. ViT-FP16 / ViT-INT8)!
            ctx.stage_a_in_tcm = true;
            ctx.stage_b_in_tcm = true;
            ctx.m_tile_blocks  = max_worker_m_blks;
            size_t aligned_a   = 0;
            workspace_detail::Align(full_worker_m_bytes, &aligned_a);
            const size_t rem_b = (ab_cap > aligned_a) ? (ab_cap - aligned_a) : 0U;
            ctx.n_tile_blocks  = std::clamp<int64_t>(static_cast<int64_t>(rem_b / b_row_sz), 1, max_worker_n_blks);
        } else if (m_mul_ok && full_worker_m_bytes <= ab_cap && max_worker_m_blks <= kMaxMTileBlocks) {
            // Entire worker A fits in TCM, while B rows are too large for >=2-block staging
            // (e.g. ViT-FP32: 168KB A + 96KB/B-row): pin all worker A in TCM and stream B in a
            // single full-N mmt4d call without copying B across cores or spilling A to DDR cache.
            ctx.stage_a_in_tcm = true;
            ctx.stage_b_in_tcm = false;
            ctx.m_tile_blocks  = max_worker_m_blks;
            ctx.n_tile_blocks  = max_worker_n_blks;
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
        // Place fixed scratch and A before B so a smaller runtime shared buffer
        // can shrink effective B staging (or stream B from DDR) without moving
        // any fixed/A offsets.
        size_t tcm_cursor = 0;
        if (!CheckedAdvance(&tcm_cursor, a_raw_bytes, &ctx.tcm_a_raw_offset) ||
            !CheckedAdvance(&tcm_cursor, bias_bytes, &ctx.tcm_bias_offset)) {
            return "patch_embed tcm fixed scratch overflow";
        }
        if (ctx.is_int8 && !CheckedAdvance(&tcm_cursor, scale_bytes, &ctx.tcm_scale_offset)) {
            return "patch_embed tcm scale scratch overflow";
        }
        if (ctx.is_int8 && !ctx.is_hp && !CheckedAdvance(&tcm_cursor, corr_bytes, &ctx.tcm_corr_offset)) {
            return "patch_embed tcm corr scratch overflow";
        }
        if (ctx.stage_a_in_tcm && !CheckedAdvance(&tcm_cursor, a_tile_bytes, &ctx.tcm_a_offset)) {
            return "patch_embed tcm a scratch overflow";
        }
        if (ctx.stage_b_in_tcm && !CheckedAdvance(&tcm_cursor, b_tile_bytes, &ctx.tcm_b_offset)) {
            return "patch_embed tcm b scratch overflow";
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
    if (ctx.is_int8 && !CheckedAdvance(&ddr_cursor, scale_bytes, &ctx.ddr_scale_offset)) {
        return "patch_embed ddr scale scratch overflow";
    }
    if (ctx.is_int8 && !ctx.is_hp && !CheckedAdvance(&ddr_cursor, corr_bytes, &ctx.ddr_corr_offset)) {
        return "patch_embed ddr corr scratch overflow";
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
             void *                   worker_workspace) {
    if (ctx.m_blocks == 0) {
        return;
    }
    if (worker_num < ctx.m_threads * ctx.n_threads) {
        std::fprintf(stderr, "PatchEmbedForward: live worker grid (%lld) is smaller than prepared partition (%lld)\n",
                     static_cast<long long>(worker_num), static_cast<long long>(ctx.m_threads * ctx.n_threads));
        std::abort();
    }
    if (worker_id < 0 || worker_id >= ctx.m_threads * ctx.n_threads) {
        return;
    }

    const int64_t m_tid = worker_id % ctx.m_threads;
    const int64_t n_tid = worker_id / ctx.m_threads;
    const auto    m_rng = workspace_detail::PartitionWork(ctx.m_blocks, m_tid, ctx.m_threads);
    const auto    n_rng = workspace_detail::PartitionWork(ctx.nc, n_tid, ctx.n_threads);
    if (m_rng.begin >= m_rng.end || n_rng.begin >= n_rng.end) {
        return;
    }

    const auto local             = workspace_detail::AlignView(shared);
    bool       has_tcm           = false;
    bool       use_b_tcm         = false;
    int64_t    eff_n_tile_blocks = ctx.n_tile_blocks;
    if (ctx.use_hw_tcm && ctx.tcm_bytes > 0 && local.data != nullptr) {
        if (local.size >= ctx.tcm_bytes) {
            has_tcm   = true;
            use_b_tcm = ctx.stage_b_in_tcm;
        } else if (ctx.stage_b_in_tcm && local.size >= ctx.tcm_b_offset) {
            has_tcm             = true;
            const size_t  rem_b = local.size - ctx.tcm_b_offset;
            const int64_t fit_b = static_cast<int64_t>(rem_b / static_cast<size_t>(ctx.b_row_bytes));
            if (fit_b >= 1) {
                use_b_tcm         = true;
                eff_n_tile_blocks = std::min(ctx.n_tile_blocks, fit_b);
            }
        }
    }
    auto * tcm = has_tcm ? static_cast<uint8_t *>(local.data) : nullptr;
    auto * ddr = static_cast<uint8_t *>(worker_workspace);

    // Fallback: if workspace is nullptr (e.g. caller provided aligned shared
    // buffer only and no DDR cache), serve all buffers from aligned shared.
    uint8_t *  base_scratch      = ddr ? ddr : static_cast<uint8_t *>(local.data);
    const bool need_ddr_fallback = !has_tcm || !ctx.stage_a_in_tcm;
    if (need_ddr_fallback && (!base_scratch || (!ddr && local.size < ctx.worker_bytes))) {
        std::fprintf(stderr, "PatchEmbedForward: insufficient scratch buffer\n");
        std::abort();
    }
    uint8_t * a_raw    = has_tcm ? (tcm + ctx.tcm_a_raw_offset) : (base_scratch + ctx.ddr_a_raw_offset);
    uint8_t * a_packed = (has_tcm && ctx.stage_a_in_tcm) ? (tcm + ctx.tcm_a_offset) : (base_scratch + ctx.ddr_a_offset);
    uint8_t * b_tcm    = use_b_tcm ? (tcm + ctx.tcm_b_offset) : nullptr;
    uint8_t * a_cache  = (ctx.use_a_cache && ddr) ? (ddr + ctx.ddr_a_cache_offset) : nullptr;

    const auto &    a       = ctx.attributes;
    const uint8_t * x_base  = static_cast<const uint8_t *>(inputs[0]->data);
    uint8_t *       b_base  = static_cast<uint8_t *>(inputs[1]->data);
    const uint8_t * bias_in = static_cast<const uint8_t *>(inputs[2]->data);
    void *          pad     = inputs[3]->data;
    uint8_t *       res_ptr = a.has_residual ? static_cast<uint8_t *>(inputs[ctx.residual_slot]->data) : nullptr;
    uint8_t *       out_ptr = static_cast<uint8_t *>(output.data);

    const int64_t padded_oc         = ctx.nc * a.nb;
    auto          stage_channel_vec = [&](const uint8_t * src, int64_t src_elems, int64_t elem_bytes, size_t tcm_off,
                                 size_t ddr_off) -> uint8_t * {
        if (!has_tcm && src_elems >= padded_oc) {
            return const_cast<uint8_t *>(src);
        }
        uint8_t *    dst = has_tcm ? (tcm + tcm_off) : (base_scratch + ddr_off);
        const size_t copy_bytes = static_cast<size_t>(std::min(src_elems, padded_oc)) * static_cast<size_t>(elem_bytes);
        FastCopy(*ctx.kernels, dst, src, copy_bytes);
        if (src_elems < padded_oc) {
            std::memset(dst + copy_bytes, 0,
                                 static_cast<size_t>(padded_oc - src_elems) * static_cast<size_t>(elem_bytes));
        }
        return dst;
    };

    uint8_t * bias_buf  = stage_channel_vec(bias_in, ctx.bias_input_elems, ctx.bias_bytes_per_elem, ctx.tcm_bias_offset,
                                            ctx.ddr_bias_offset);
    uint8_t * scale_buf = nullptr;
    uint8_t * corr_buf  = nullptr;
    int32_t   out_zp    = 0;
    InputQuantParams qp{};
    if (ctx.is_int8) {
        scale_buf =
            stage_channel_vec(static_cast<const uint8_t *>(inputs[ctx.quant_scale_slot]->data), ctx.scale_input_elems,
                              ctx.scale_bytes_per_elem, ctx.tcm_scale_offset, ctx.ddr_scale_offset);
        if (!ctx.is_hp) {
            corr_buf =
                stage_channel_vec(static_cast<const uint8_t *>(inputs[ctx.quant_corr_slot]->data), ctx.corr_input_elems,
                                  static_cast<int64_t>(sizeof(int32_t)), ctx.tcm_corr_offset, ctx.ddr_corr_offset);
            if (!ctx.is_dequant) {
                out_zp = static_cast<int32_t>(*static_cast<const int8_t *>(inputs[ctx.quant_out_zp_slot]->data));
            }
        }
        if (ctx.fused_input_quant) {
            const float   x_scale = *static_cast<const float *>(inputs[ctx.x_scale_slot]->data);
            const int32_t x_zp    = static_cast<int32_t>(*static_cast<const int8_t *>(inputs[ctx.x_zp_slot]->data));
            qp                    = MakeInputQuantParams(x_scale, x_zp);
        }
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
        const int64_t n_blks = std::min(eff_n_tile_blocks, n_rng.end - n_blk);
        const int64_t n0     = n_blk * a.nb;
        const int64_t cols   = std::min(n_blks * a.nb, a.oc - n0);

        const size_t tile_a_bytes = static_cast<size_t>(m_blks) * static_cast<size_t>(ctx.a_row_bytes);
        uint8_t *    a_call_base  = a_packed;

        if (m_blk != cached_packed_m_blk) {
            if (load_from_cache && a_cache) {
                uint8_t * src_cache =
                    a_cache + static_cast<size_t>(m_blk - m_rng.begin) * static_cast<size_t>(ctx.a_row_bytes);
                if (has_tcm && ctx.stage_a_in_tcm) {
                    FastCopy(*ctx.kernels, a_packed, src_cache, tile_a_bytes);
                } else {
                    a_call_base = src_cache;
                }
            } else if (!ctx.compact_io) {
                // Pitched view (m_tile_blocks == 1): separate raw & packed caches
                // so a pitched sub-run repack never re-reads image pixels from DDR.
                if (m_blk != cached_raw_m_blk) {
                    GatherPatchTile(ctx, x_base, qp, m0, rows, a_raw);
                    cached_raw_m_blk = m_blk;
                }
                ctx.kernels->pack_a(a_raw, 0, { raw_row_stride, ctx.compute_bytes }, a_packed, 0,
                                    { ctx.a_row_bytes, ctx.a_block_bytes }, { rows, ctx.k }, { 1, ctx.kc, a.mb, a.kb },
                                    pad);
            } else {
                GatherAndPackMacroTile(ctx, x_base, qp, pad, m0, rows, a_raw, a_packed);
                if (store_to_cache && a_cache) {
                    uint8_t * dst_cache =
                        a_cache + static_cast<size_t>(m_blk - m_rng.begin) * static_cast<size_t>(ctx.a_row_bytes);
                    FastCopy(*ctx.kernels, dst_cache, a_packed, tile_a_bytes);
                }
            }
            cached_packed_m_blk = m_blk;
        } else if (load_from_cache && a_cache && !(has_tcm && ctx.stage_a_in_tcm)) {
            a_call_base = a_cache + static_cast<size_t>(m_blk - m_rng.begin) * static_cast<size_t>(ctx.a_row_bytes);
        }

        uint8_t * b_chunk = b_base + n_blk * ctx.b_row_bytes;
        if (b_tcm) {
            if (n_blk != cached_b_n_blk) {
                FastCopy(*ctx.kernels, b_tcm, b_chunk,
                         static_cast<size_t>(n_blks) * static_cast<size_t>(ctx.b_row_bytes));
                cached_b_n_blk = n_blk;
            }
            b_chunk = b_tcm;
        }

        sk::spe_epilogue_params_t<float> ep{};
        ep.parameters.AddBias.bias          = reinterpret_cast<float *>(bias_buf + n0 * ctx.bias_bytes_per_elem);
        ep.parameters.AddBias.bias_stride_0 = a.nb * ctx.bias_bytes_per_elem;
        ep.parameters.AddBias.bias_stride_1 = ctx.bias_bytes_per_elem;
        if (ctx.is_int8) {
            ep.parameters.ReQuantAndDeQuant.scale =
                reinterpret_cast<float *>(scale_buf + n0 * ctx.scale_bytes_per_elem);
            ep.parameters.ReQuantAndDeQuant.scale_stride_0 = a.nb * ctx.scale_bytes_per_elem;
            ep.parameters.ReQuantAndDeQuant.scale_stride_1 = ctx.scale_bytes_per_elem;
            ep.parameters.ReQuantAndDeQuant.zero_point     = out_zp;
            if (!ctx.is_hp) {
                ep.parameters.MMT4D.cols_sum          = reinterpret_cast<int32_t *>(corr_buf) + n0;
                ep.parameters.MMT4D.cols_sum_stride_0 = a.nb * static_cast<int64_t>(sizeof(int32_t));
                ep.parameters.MMT4D.cols_sum_stride_1 = static_cast<int64_t>(sizeof(int32_t));
            }
            ep.parameters.MinMaxClip.min_value = -128;
            ep.parameters.MinMaxClip.max_value = 127;
        }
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
                ctx.kernels->pack_a(a_raw, (cur - m0) * raw_row_stride, { raw_row_stride, ctx.compute_bytes }, a_packed,
                                    0, { ctx.a_row_bytes, ctx.a_block_bytes }, { run, ctx.k },
                                    { CeilDiv(run, a.mb), ctx.kc, a.mb, a.kb }, pad);
                a_call              = a_packed;
                cached_packed_m_blk = -1;
            }
            const int64_t y_off = ViewRowOffset(ctx.out_view, cur, n0, ctx.out_bytes);
            if (a.has_residual) {
                const int64_t r_off = ViewRowOffset(ctx.res_view, cur, n0, ctx.out_bytes);
                ctx.kernels->matrix_add(a_call, 0, { ctx.a_row_bytes, ctx.a_block_bytes }, b_chunk, 0,
                                        { ctx.b_row_bytes, ctx.b_block_bytes }, res_ptr, r_off,
                                        { a.mb * res_row_stride, res_row_stride }, out_ptr, y_off,
                                        { a.mb * out_row_stride, out_row_stride }, run, cols, ctx.k, 0, 0, &ep);
            } else {
                ctx.kernels->matrix(a_call, 0, { ctx.a_row_bytes, ctx.a_block_bytes }, b_chunk, 0,
                                    { ctx.b_row_bytes, ctx.b_block_bytes }, out_ptr, y_off,
                                    { a.mb * out_row_stride, out_row_stride }, run, cols, ctx.k, 0, 0, &ep);
            }
            cur += run;
        }
    };

    if (ctx.loop_nm) {
        for (int64_t n_blk = n_rng.begin; n_blk < n_rng.end; n_blk += eff_n_tile_blocks) {
            const bool first_n = (n_blk == n_rng.begin);
            for (int64_t m_blk = m_rng.begin; m_blk < m_rng.end; m_blk += ctx.m_tile_blocks) {
                run_tile(m_blk, n_blk, /*load_from_cache=*/!first_n && (a_cache != nullptr),
                         /*store_to_cache=*/first_n && (a_cache != nullptr));
            }
        }
    } else {
        for (int64_t m_blk = m_rng.begin; m_blk < m_rng.end; m_blk += ctx.m_tile_blocks) {
            for (int64_t n_blk = n_rng.begin; n_blk < n_rng.end; n_blk += eff_n_tile_blocks) {
                run_tile(m_blk, n_blk, /*load_from_cache=*/false, /*store_to_cache=*/false);
            }
        }
    }
}

}  // namespace mlir::speir::speoperator::patch_embed_detail

namespace mlir::speir::speoperator {
namespace {

[[noreturn]] void PatchEmbedFail(const char * reason) {
    std::fprintf(stderr, "PatchEmbedForward: %s\n", reason);
    std::abort();
}

bool ParseInt64Exact(std::string_view text, int64_t * out) {
    if (text.empty()) {
        return false;
    }
    size_t pos = 0;
    bool   neg = false;
    if (text[0] == '-') {
        neg = true;
        pos = 1;
    } else if (text[0] == '+') {
        pos = 1;
    }
    if (pos >= text.size()) {
        return false;
    }
    uint64_t       acc   = 0;
    const uint64_t limit = neg ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL) :
                                 static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (; pos < text.size(); ++pos) {
        const char ch = text[pos];
        if (ch < '0' || ch > '9') {
            return false;
        }
        const uint64_t d = static_cast<uint64_t>(ch - '0');
        if (acc > (limit - d) / 10ULL) {
            return false;
        }
        acc = acc * 10ULL + d;
    }
    if (neg) {
        *out = acc == (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL) ?
                   std::numeric_limits<int64_t>::min() :
                   -static_cast<int64_t>(acc);
    } else {
        *out = static_cast<int64_t>(acc);
    }
    return true;
}

bool ParseBoolExact(std::string_view text, bool * out) {
    if (text == "true") {
        *out = true;
        return true;
    }
    if (text == "false") {
        *out = false;
        return true;
    }
    return false;
}

bool ParseInt64List(std::string_view text, int64_t * dst, size_t max_elems, size_t * count_out) {
    *count_out = 0;
    if (text.empty()) {
        return true;
    }
    size_t start = 0;
    while (start <= text.size()) {
        const size_t           comma = text.find(',', start);
        const std::string_view token =
            comma == std::string_view::npos ? text.substr(start) : text.substr(start, comma - start);
        if (*count_out >= max_elems || !ParseInt64Exact(token, &dst[*count_out])) {
            return false;
        }
        ++(*count_out);
        if (comma == std::string_view::npos) {
            break;
        }
        start = comma + 1;
    }
    return true;
}

bool ParseFloatExact(std::string_view text, float * out) {
    if (text.empty()) {
        return false;
    }
    for (char ch : text) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            return false;
        }
    }
    std::istringstream iss{ std::string(text) };
    iss.imbue(std::locale::classic());
    float val = 0.0f;
    iss >> val;
    if (iss.fail() || !iss.eof() || !std::isfinite(val)) {
        return false;
    }
    *out = val;
    return true;
}

bool ParseFloatList(std::string_view text, float * dst, size_t max_elems, size_t * count_out) {
    *count_out = 0;
    if (text.empty()) {
        return true;
    }
    size_t start = 0;
    while (start <= text.size()) {
        const size_t           comma = text.find(',', start);
        const std::string_view token =
            comma == std::string_view::npos ? text.substr(start) : text.substr(start, comma - start);
        if (*count_out >= max_elems || !ParseFloatExact(token, &dst[*count_out])) {
            return false;
        }
        ++(*count_out);
        if (comma == std::string_view::npos) {
            break;
        }
        start = comma + 1;
    }
    return true;
}

struct ParsedPatchEmbedAttrs {
    patch_embed_detail::Attributes attrs{};
    bool                           is_int8{ false };
    bool                           has_out_dtype{ false };
    DLDataType                     out_dtype{};
};

const char * ParsePatchEmbedAttributes(const char * text, ParsedPatchEmbedAttrs * parsed) {
    if (!text || !parsed) {
        return "missing patch_embed attributes";
    }
    auto & a              = parsed->attrs;
    a.nhwc                = true;
    a.output_kind         = 0;
    a.mh                  = 1;
    a.mw                  = 1;
    a.epilogue            = 0;
    parsed->is_int8       = false;
    parsed->has_out_dtype = false;

    bool             saw_lws = false, saw_mb = false, saw_nb = false, saw_kb = false;
    size_t           norm_scale_cnt = 0, norm_bias_cnt = 0;
    std::string_view view(text);
    size_t           pos = 0;
    while (pos < view.size()) {
        const size_t           semi  = view.find(';', pos);
        const std::string_view entry = semi == std::string_view::npos ? view.substr(pos) : view.substr(pos, semi - pos);
        const size_t           eq    = entry.find('=');
        if (eq == std::string_view::npos || eq == 0) {
            return "malformed patch_embed attribute entry";
        }
        const std::string_view key = entry.substr(0, eq);
        const std::string_view val = entry.substr(eq + 1);

        if (key == "logical_weight_shape") {
            int64_t lws[4]{};
            size_t  cnt = 0;
            if (!ParseInt64List(val, lws, 4, &cnt) || cnt != 4) {
                return "invalid logical_weight_shape attribute";
            }
            a.oc    = lws[0];
            a.ic    = lws[1];
            a.ph    = lws[2];
            a.pw    = lws[3];
            saw_lws = true;
        } else if (key == "merge_factors") {
            int64_t mf[patch_embed_detail::kMaxMergeDepth * 2]{};
            size_t  cnt = 0;
            if (!ParseInt64List(val, mf, patch_embed_detail::kMaxMergeDepth * 2, &cnt) || (cnt % 2U) != 0U) {
                return "invalid merge_factors attribute";
            }
            a.merge_depth = static_cast<int64_t>(cnt / 2U);
            a.mh          = 1;
            a.mw          = 1;
            for (int64_t d = 0; d < a.merge_depth; ++d) {
                const int64_t fh = mf[static_cast<size_t>(2 * d)];
                const int64_t fw = mf[static_cast<size_t>(2 * d + 1)];
                if (fh <= 0 || fw <= 0 || a.mh > std::numeric_limits<int64_t>::max() / fh ||
                    a.mw > std::numeric_limits<int64_t>::max() / fw) {
                    return "invalid merge_factors extent";
                }
                a.merge_h[d] = fh;
                a.merge_w[d] = fw;
                a.mh *= fh;
                a.mw *= fw;
            }
        } else if (key == "data_format") {
            if (val == "NHWC") {
                a.nhwc = true;
            } else if (val == "NCHW") {
                a.nhwc = false;
            } else {
                return "unsupported data_format attribute";
            }
        } else if (key == "output_format") {
            if (val == "NLC") {
                a.output_kind = 0;
            } else if (val == "LC") {
                a.output_kind = 1;
            } else if (val == "NHWC") {
                a.output_kind = 2;
            } else {
                return "unsupported output_format attribute";
            }
        } else if (key == "mb") {
            if (!ParseInt64Exact(val, &a.mb)) {
                return "invalid mb attribute";
            }
            saw_mb = true;
        } else if (key == "nb") {
            if (!ParseInt64Exact(val, &a.nb)) {
                return "invalid nb attribute";
            }
            saw_nb = true;
        } else if (key == "kb") {
            if (!ParseInt64Exact(val, &a.kb)) {
                return "invalid kb attribute";
            }
            saw_kb = true;
        } else if (key == "perm_inner") {
            if (!ParseBoolExact(val, &a.perm_inner)) {
                return "invalid perm_inner attribute";
            }
        } else if (key == "epilogue") {
            int64_t ep = 0;
            if (!ParseInt64Exact(val, &ep) || ep < 0) {
                return "invalid epilogue attribute";
            }
            a.epilogue = static_cast<size_t>(ep);
        } else if (key == "precision") {
            if (val == "float") {
                parsed->is_int8 = false;
            } else if (val == "int8") {
                parsed->is_int8 = true;
            } else {
                return "unsupported precision attribute";
            }
        } else if (key == "norm_scale") {
            if (!ParseFloatList(val, a.norm_scale, static_cast<size_t>(patch_embed_detail::kMaxNormChannels),
                                &norm_scale_cnt)) {
                return "invalid norm_scale attribute";
            }
        } else if (key == "norm_bias") {
            if (!ParseFloatList(val, a.norm_bias, static_cast<size_t>(patch_embed_detail::kMaxNormChannels),
                                &norm_bias_cnt)) {
                return "invalid norm_bias attribute";
            }
        } else if (key == "has_residual") {
            if (!ParseBoolExact(val, &a.has_residual)) {
                return "invalid has_residual attribute";
            }
        } else if (key == "out_dtype") {
            if (val == "undefined" || val == "UNDEFINED" || val == "Undefined") {
                parsed->has_out_dtype = false;
            } else if (val == "float32" || val == "FLOAT32") {
                parsed->has_out_dtype = true;
                parsed->out_dtype     = ::spacemit::core::dtype::kFloat32;
            } else if (val == "float16" || val == "FLOAT16") {
                parsed->has_out_dtype = true;
                parsed->out_dtype     = ::spacemit::core::dtype::kFloat16;
            } else if (val == "int8" || val == "INT8") {
                parsed->has_out_dtype = true;
                parsed->out_dtype     = ::spacemit::core::dtype::kInt8;
            } else {
                return "unsupported out_dtype attribute";
            }
        } else if (key == "source_name" || key == "source_domain" || key == "source_opset") {
            // Diagnostic provenance metadata only.
        } else {
            return "unknown patch_embed attribute";
        }

        if (semi == std::string_view::npos) {
            break;
        }
        pos = semi + 1;
    }
    if (!saw_lws || !saw_mb || !saw_nb || !saw_kb) {
        return "missing required patch_embed geometry attributes";
    }
    if (norm_scale_cnt != norm_bias_cnt) {
        return "norm_scale and norm_bias attribute lengths disagree";
    }
    a.norm_count = static_cast<int64_t>(norm_scale_cnt);
    return nullptr;
}

bool StridesBytesMatch(const DLTensor & t, const int64_t * expected_bytes, int32_t rank, int64_t elem_bytes) {
    if (t.ndim != rank || !t.shape) {
        return false;
    }
    int64_t expected_compact = elem_bytes;
    for (int32_t i = rank - 1; i >= 0; --i) {
        const int64_t actual = t.strides ? (t.strides[i] * elem_bytes) : expected_compact;
        if (t.shape[i] > 1 && actual != expected_bytes[i]) {
            return false;
        }
        expected_compact *= t.shape[i];
    }
    return true;
}

bool MatchesViewMeta(const DLTensor & t, const patch_embed_detail::TensorViewMeta & meta, int64_t elem_bytes) {
    if (t.ndim != meta.rank || !t.shape) {
        return false;
    }
    for (int64_t i = 0; i < meta.rank; ++i) {
        if (t.shape[i] != meta.dims[i]) {
            return false;
        }
    }
    return StridesBytesMatch(t, meta.strides_bytes, static_cast<int32_t>(meta.rank), elem_bytes);
}

bool IsCompactDescriptor(const DLTensor & t) {
    if (t.ndim < 0 || (t.ndim > 0 && !t.shape)) {
        return false;
    }
    if (!t.strides) {
        return true;
    }
    int64_t expected = 1;
    for (int32_t i = t.ndim - 1; i >= 0; --i) {
        if (t.shape[i] > 1 && t.strides[i] != expected) {
            return false;
        }
        expected *= t.shape[i];
    }
    return true;
}

}  // namespace

int32_t PatchEmbedPrepare(SpineCompilerRuntimeContext * rt_ctx,
                          int64_t                       site,
                          const DLTensor *              inputs,
                          int64_t                       input_size,
                          const DLTensor *              outputs,
                          int64_t                       output_size,
                          const char *                  attributes) {
    if (!workspace_detail::ValidSiteSlot(rt_ctx, site) || !inputs || !outputs || output_size != 1 || input_size < 4 ||
        input_size > 10) {
        std::fprintf(stderr, "PatchEmbedPrepare: invalid runtime slot or descriptor count\n");
        return -1;
    }
    for (int64_t i = 0; i < input_size; ++i) {
        if (inputs[i].data != nullptr) {
            std::fprintf(stderr, "PatchEmbedPrepare: expected metadata-only input descriptors\n");
            return -1;
        }
    }
    if (outputs[0].data != nullptr) {
        std::fprintf(stderr, "PatchEmbedPrepare: expected metadata-only output descriptor\n");
        return -1;
    }

    ParsedPatchEmbedAttrs parsed{};
    if (const char * reason = ParsePatchEmbedAttributes(attributes, &parsed)) {
        std::fprintf(stderr, "PatchEmbedPrepare: %s\n", reason);
        return -1;
    }
    const DLDataType compute_dtype = inputs[1].dtype;
    const DLDataType out_dtype     = outputs[0].dtype;
    if (parsed.is_int8 != (compute_dtype == ::spacemit::core::dtype::kInt8)) {
        std::fprintf(stderr, "PatchEmbedPrepare: precision attribute disagrees with packed_weight dtype\n");
        return -1;
    }
    if (parsed.has_out_dtype && parsed.out_dtype != out_dtype) {
        std::fprintf(stderr, "PatchEmbedPrepare: out_dtype attribute disagrees with output descriptor\n");
        return -1;
    }

    for (int64_t i = 1; i < input_size; ++i) {
        const bool is_residual = parsed.attrs.has_residual && (i == 4);
        if (!is_residual && !IsCompactDescriptor(inputs[i])) {
            std::fprintf(stderr, "PatchEmbedPrepare: constant operand must be compact\n");
            return -1;
        }
    }

    patch_embed_detail::Selection selection{};
    if (const char * reason = patch_embed_detail::Select(parsed.attrs, compute_dtype, out_dtype,
                                                         workspace_detail::DefaultBackendArch(), &selection)) {
        std::fprintf(stderr, "PatchEmbedPrepare: %s\n", reason);
        return -1;
    }

    if (rt_ctx->num_threads == 0) {
        std::fprintf(stderr, "PatchEmbedPrepare: num_threads must be positive\n");
        return -1;
    }
    const int64_t                                           workers = static_cast<int64_t>(rt_ctx->num_threads);
    const size_t                                            shared_mem_bytes = spert::backend_info().shared_mem_size;
    workspace_detail::Prepared<patch_embed_detail::Context> prepared{};
    if (const char * reason = patch_embed_detail::BindPlan(selection, inputs, input_size, outputs[0], workers,
                                                           &prepared, shared_mem_bytes)) {
        std::fprintf(stderr, "PatchEmbedPrepare: %s\n", reason);
        return -1;
    }
    return workspace_detail::Prepare(rt_ctx, site, prepared.context, prepared.worker_bytes);
}

void PatchEmbedForward(spert::Context * ctx,
                       void *           operator_ctx,
                       const DLTensor * inputs,
                       int64_t          input_size,
                       const DLTensor * outputs,
                       int64_t          output_size) {
    const workspace_detail::Site<patch_embed_detail::Context> * site = nullptr;
    int64_t                                                     id = 0, workers = 0;
    if (const char * error = workspace_detail::ValidateSiteForward(ctx, operator_ctx, &site, &id, &workers)) {
        PatchEmbedFail(error);
    }
    const auto & c = site->context;
    if (!c.kernels || !inputs || !outputs || output_size != 1 || input_size != c.expected_input_count ||
        input_size < 4 || input_size > 10) {
        PatchEmbedFail("invalid prepared context or live descriptor count mismatch");
    }
    if (workers < c.m_threads * c.n_threads) {
        PatchEmbedFail("live worker grid is smaller than prepared partition");
    }
    for (int64_t i = 0; i < input_size; ++i) {
        if (!inputs[i].data) {
            PatchEmbedFail("null live input tensor data");
        }
    }
    if (!outputs[0].data) {
        PatchEmbedFail("null live output tensor data");
    }
    if (inputs[0].dtype != c.x_dtype || inputs[1].dtype != c.compute_dtype || outputs[0].dtype != c.out_dtype) {
        PatchEmbedFail("live descriptor dtype mismatch");
    }
    const int64_t x_elem_bytes = static_cast<int64_t>(::spacemit::core::DTypeByteSize(c.x_dtype));
    const int64_t exp_x_dims[4]{
        c.batch,
        c.attributes.nhwc ? c.height : c.attributes.ic,
        c.attributes.nhwc ? c.width : c.height,
        c.attributes.nhwc ? c.attributes.ic : c.width,
    };
    if (inputs[0].ndim != 4 || !inputs[0].shape || inputs[0].shape[0] != exp_x_dims[0] ||
        inputs[0].shape[1] != exp_x_dims[1] || inputs[0].shape[2] != exp_x_dims[2] ||
        inputs[0].shape[3] != exp_x_dims[3] || !StridesBytesMatch(inputs[0], c.x_strides_bytes, 4, x_elem_bytes)) {
        PatchEmbedFail("live input x geometry mismatch");
    }
    if (!MatchesViewMeta(outputs[0], c.out_view, c.out_bytes)) {
        PatchEmbedFail("live output geometry mismatch");
    }
    if (c.attributes.has_residual && (inputs[c.residual_slot].dtype != c.out_dtype ||
                                      !MatchesViewMeta(inputs[c.residual_slot], c.res_view, c.out_bytes))) {
        PatchEmbedFail("live residual geometry mismatch");
    }
    if (c.fused_input_quant) {
        const float x_scale = *static_cast<const float *>(inputs[c.x_scale_slot].data);
        const float inv     = static_cast<float>(1.0 / static_cast<double>(x_scale));
        if (!std::isfinite(x_scale) || x_scale <= 0.0f || !std::isfinite(inv)) {
            PatchEmbedFail("fused input quantization scale must be positive and finite");
        }
    }

    const DLTensor * ptrs[10]{};
    for (int64_t i = 0; i < input_size; ++i) {
        ptrs[i] = &inputs[i];
    }
    const auto worker_ws = workspace_detail::Worker(*site, id);
    if (c.worker_bytes > 0 && (!worker_ws.data || worker_ws.size < c.worker_bytes)) {
        PatchEmbedFail("missing bound worker workspace");
    }
    patch_embed_detail::Forward(c, ptrs, outputs[0], id, workers, ctx->shared_buffer(), worker_ws.data);
}

}  // namespace mlir::speir::speoperator
