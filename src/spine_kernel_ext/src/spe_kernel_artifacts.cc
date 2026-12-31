// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_artifacts.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <tuple>

#include "core/pointwise_ops.h"
#include "scalar/spe_kernel_helper.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_def.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_kernel_ext_utils.h"
#include "spert_arch_info.h"

namespace cinn {
namespace backends {
namespace {

using mlir::speir::spekernel_ext::Panel;
namespace scalar_kernels = mlir::speir::spekernel::scalar;
using mlir::speir::spekernel::spe_binary_op;
using mlir::speir::spekernel::spe_kernel_block_m16n32k8;
using mlir::speir::spekernel::spe_kernel_block_m4n16k8;
using mlir::speir::spekernel::spe_kernel_block_m8n16k8;
using mlir::speir::spekernel::spe_kernel_block_m8n32k8;
using mlir::speir::spekernel::spe_nary_op;
using mlir::speir::spekernel::spe_reduce_op;
using mlir::speir::spekernel::spe_unary_op;

constexpr SpeKernelNs Standard(SpeKernelArch arch = SpeKernelArch::kScalar) {
    return { SpeKernelScope::kSpeKernel, arch };
}

constexpr SpeKernelNs Extension() {
    return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar };
}

constexpr int DType(SpeKernelDType dtype) {
    return static_cast<int>(dtype);
}

SpineArchInfoDef ArchInfo(SpeKernelTarget arch) {
    SpineArchInfoDef info{};
    info.value = arch.arch;
    return info;
}

uint8_t VectorInfo(SpeKernelTarget arch) {
    return ArchInfo(arch).fields.vector_info;
}

bool HasRvv(SpeKernelTarget target) {
    return (target.capabilities & kSpeKernelRvv) && ArchInfo(target).fields.core_ext_info.fields.rvv;
}

bool HasIme2(SpeKernelTarget target) {
    return (target.capabilities & kSpeKernelIme2) && (ArchInfo(target).fields.core_ext_info.fields.ime & 2U);
}

bool HasIme1(SpeKernelTarget target) {
    return (target.capabilities & kSpeKernelIme1) && (ArchInfo(target).fields.core_ext_info.fields.ime & 1U);
}

bool SupportsKernelArch(SpeKernelTarget arch, SpeKernelArch kernel_arch, uint8_t vector_info) {
    const bool matches_vector = vector_info == 0 || VectorInfo(arch) == vector_info;
    switch (kernel_arch) {
        case SpeKernelArch::kRvv:
            return matches_vector && HasRvv(arch);
        case SpeKernelArch::kIme2:
            return matches_vector && HasIme2(arch);
        case SpeKernelArch::kScalar:
            return true;
        case SpeKernelArch::kIme1:
            return matches_vector && HasIme1(arch);
    }
    return false;
}

template <typename... Params> struct KernelArtifact {
    SpeKernelArch         arch;
    uint8_t               vector_info;
    std::tuple<Params...> params;
};

template <typename... Params>
constexpr KernelArtifact<Params...> Artifact(SpeKernelArch arch, uint8_t vector_info, Params... params) {
    return { arch, vector_info, std::make_tuple(params...) };
}

template <typename... Params, size_t N>
SpeKernelNs SelectKernelArtifact(SpeKernelTarget                                  arch,
                                 const std::array<KernelArtifact<Params...>, N> & artifacts,
                                 Params... params) {
    const auto requested = std::make_tuple(params...);
    for (const auto & artifact : artifacts) {
        if (artifact.params == requested && SupportsKernelArch(arch, artifact.arch, artifact.vector_info)) {
            return Standard(artifact.arch);
        }
    }
    return Standard();
}

template <typename... Params, size_t N>
SpeKernelNs SelectExtensionKernelArtifact(SpeKernelTarget                                  arch,
                                          const std::array<KernelArtifact<Params...>, N> & artifacts,
                                          Params... params) {
    const auto requested = std::make_tuple(params...);
    for (const auto & artifact : artifacts) {
        if (artifact.params == requested && SupportsKernelArch(arch, artifact.arch, artifact.vector_info)) {
            return { SpeKernelScope::kSpeKernelExt, artifact.arch };
        }
    }
    return Extension();
}

template <auto Fn> void RetainKernel() {
    static volatile auto retained = Fn;
    (void) retained;
}

#define RETAIN_PACK(ns, bytes, mb, nb, pi, po)                                                                     \
    RetainKernel<&mlir::speir::spekernel::ns::spe_pack_v2<                                                         \
        mlir::speir::ConstPackedPtr<std::array<std::byte, bytes>, mlir::speir::Tile2D<1, 1>>,                      \
        mlir::speir::PackedPtr<std::array<std::byte, bytes>,                                                       \
                               std::conditional_t<pi, mlir::speir::Tile2D_T<mb, nb>, mlir::speir::Tile2D<mb, nb>>, \
                               std::conditional_t<po, mlir::speir::ColMajor, mlir::speir::RowMajor>>>>()

#define RETAIN_IM2COL_PACK_2D(ns, bytes, mb, kb, kh, kw, sh, sw, dh, dw)                      \
    RetainKernel<&mlir::speir::spekernel::ns::spe_im2col_pack_2d_v2<                          \
        mlir::speir::ConstPackedPtr<std::array<std::byte, bytes>, mlir::speir::Tile2D<1, 1>>, \
        mlir::speir::PackedPtr<std::array<std::byte, bytes>, mlir::speir::Tile2D<mb, kb>>, kh, kw, sh, sw, dh, dw>>()

#define RETAIN_MMT4D(ns, L, R, O, mb, nb, kb, transb, epi)                                              \
    RetainKernel<&mlir::speir::spekernel::ns::spe_mmt4d_v2<                                             \
        mlir::speir::ConstPackedPtr<L, mlir::speir::Tile2D<mb, kb>>,                                    \
        mlir::speir::ConstPackedPtr<                                                                    \
            R, std::conditional_t<transb, mlir::speir::Tile2D_T<nb, kb>, mlir::speir::Tile2D<nb, kb>>>, \
        mlir::speir::PackedPtr<O, mlir::speir::Tile2D<1, 1>>, epi>>()

#define RETAIN_MMT4D_QUANTIZE(ns, L, R, O, mb, nb, kb, epi)          \
    RetainKernel<&mlir::speir::spekernel::ns::spe_mmt4d_quantize_v2< \
        mlir::speir::ConstPackedPtr<L, mlir::speir::Tile2D<mb, kb>>, \
        mlir::speir::ConstPackedPtr<R, mlir::speir::Tile2D<nb, kb>>, \
        mlir::speir::PackedPtr<O, mlir::speir::Tile2D<1, 1>>, epi>>()

#define RETAIN_MMT4D_ADD(ns, L, R, O, mb, nb, kb, transb, epi)                                          \
    RetainKernel<&mlir::speir::spekernel::ns::spe_mmt4d_add_v2<                                         \
        mlir::speir::ConstPackedPtr<L, mlir::speir::Tile2D<mb, kb>>,                                    \
        mlir::speir::ConstPackedPtr<                                                                    \
            R, std::conditional_t<transb, mlir::speir::Tile2D_T<nb, kb>, mlir::speir::Tile2D<nb, kb>>>, \
        mlir::speir::PackedPtr<O, mlir::speir::Tile2D<1, 1>>, epi>>()

#define RETAIN_MMT4D_ADD_QUANTIZE(ns, L, R, O, mb, nb, kb, epi)          \
    RetainKernel<&mlir::speir::spekernel::ns::spe_mmt4d_add_quantize_v2< \
        mlir::speir::ConstPackedPtr<L, mlir::speir::Tile2D<mb, kb>>,     \
        mlir::speir::ConstPackedPtr<R, mlir::speir::Tile2D<nb, kb>>,     \
        mlir::speir::PackedPtr<O, mlir::speir::Tile2D<1, 1>>, epi>>()

#define RETAIN_CONVTRANSPOSE(ns, T)                                                                                 \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, 32, 8>>>();       \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, 32, 8, true>>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, 16, 8, true>>>();
#define RETAIN_CONVTRANSPOSE_I32(ns)                                                                                \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<Panel<int8_t, 32, 16>>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<Panel<int8_t, 16, 8>>>();

#define RETAIN_INT8_MV(NS, NB, KB, OUT, EPI) RetainKernel<&SPE_MV_INSTANCE(NS, int8_t, OUT, NB, KB, EPI, false)>();

void RetainScalarKernels() {
    SPE_MV_INT8_INSTANCES(RETAIN_INT8_MV, scalar, 1, 1)
    SPE_MV_INT8_INSTANCES(RETAIN_INT8_MV, scalar, 16, 8)
    SPE_MV_INT8_INSTANCES(RETAIN_INT8_MV, scalar, 32, 8)
    SPE_MV_INT8_INSTANCES(RETAIN_INT8_MV, scalar, 32, 16)
    RETAIN_IM2COL_PACK_2D(scalar, 1, 8, 8, 3, 4, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(scalar, 1, 8, 8, 6, 6, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(scalar, 1, 8, 8, 7, 8, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(scalar, 1, 16, 16, 3, 4, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(scalar, 1, 16, 16, 6, 8, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(scalar, 1, 16, 16, 7, 8, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(scalar, 1, 32, 16, 3, 4, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(scalar, 1, 32, 16, 6, 8, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(scalar, 1, 32, 16, 7, 8, 2, 2, 1, 1);
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_conv2d_expand_mmt4d_pack_weight<Panel<int8_t, 16, 8>>>();
    RETAIN_CONVTRANSPOSE_I32(scalar)
    RETAIN_CONVTRANSPOSE(scalar, float)
    RETAIN_CONVTRANSPOSE(scalar, _spe_fp16_)
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_log_softmax_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_log_softmax_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_log_softmax_cn<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_log_softmax_cn<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_col_scale<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_colsum<int8_t, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>>();
    using namespace mlir::speir::spekernel;

    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, int32_t, 16, 32, 16, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, int32_t, 8, 16, 8, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, int8_t, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, int8_t, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, float, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, _spe_fp16_, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, int8_t, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, int8_t, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, float, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, _spe_fp16_, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);

    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, _spe_fp16_, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, _spe_fp16_, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, _spe_fp16_, 8, 16, 8,
                              EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, float, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, float, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, float, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, _spe_fp16_, 16, 32, 16,
                              EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, _spe_fp16_, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, _spe_fp16_, 32, 32, 16,
                              EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, float, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(scalar, int8_t, int8_t, float, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, float, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, int8_t, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, int8_t, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, int8_t, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(scalar, int8_t, int8_t, int8_t, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    RetainKernel<&scalar::spe_memcpy>();
    RetainKernel<&scalar::spe_memcpy2d<1>>();
    RetainKernel<&scalar::spe_memcpy2d<2>>();
    RetainKernel<&scalar::spe_memcpy2d<4>>();
    RetainKernel<&scalar::spe_memcpy2d<8>>();
    RetainKernel<&scalar::spe_fill_n<1>>();
    RetainKernel<&scalar::spe_fill_n<2>>();
    RetainKernel<&scalar::spe_fill_n<4>>();
    RetainKernel<&scalar::spe_fill_n<8>>();
    RetainKernel<&scalar::spe_permute<1>>();
    RetainKernel<&scalar::spe_permute<2>>();
    RetainKernel<&scalar::spe_permute<4>>();
    RetainKernel<&scalar::spe_permute<8>>();

    RETAIN_PACK(scalar, 1, 8, 8, true, true);
    RETAIN_PACK(scalar, 1, 8, 8, true, false);
    RETAIN_PACK(scalar, 1, 8, 8, false, false);
    RETAIN_PACK(scalar, 1, 8, 8, false, true);
    RETAIN_PACK(scalar, 1, 16, 8, false, false);
    RETAIN_PACK(scalar, 1, 16, 16, false, false);
    RETAIN_PACK(scalar, 1, 16, 16, true, true);
    RETAIN_PACK(scalar, 1, 32, 16, false, false);
    RETAIN_PACK(scalar, 1, 16, 32, true, true);
    RETAIN_PACK(scalar, 2, 8, 8, false, false);
    RETAIN_PACK(scalar, 2, 8, 8, true, false);
    RETAIN_PACK(scalar, 2, 8, 16, false, false);
    RETAIN_PACK(scalar, 2, 16, 8, true, false);
    RETAIN_PACK(scalar, 2, 16, 16, true, false);
    RETAIN_PACK(scalar, 2, 16, 16, false, true);
    RETAIN_PACK(scalar, 2, 16, 8, false, false);
    RETAIN_PACK(scalar, 2, 32, 8, false, false);
    RETAIN_PACK(scalar, 2, 8, 16, true, true);
    RETAIN_PACK(scalar, 2, 8, 32, true, true);
    RETAIN_PACK(scalar, 4, 8, 8, false, false);
    RETAIN_PACK(scalar, 4, 8, 8, true, false);
    RETAIN_PACK(scalar, 4, 8, 16, false, true);
    RETAIN_PACK(scalar, 4, 8, 16, false, false);
    RETAIN_PACK(scalar, 4, 8, 16, true, false);
    RETAIN_PACK(scalar, 4, 8, 16, true, true);
    RETAIN_PACK(scalar, 4, 16, 8, true, false);
    RETAIN_PACK(scalar, 4, 32, 8, true, false);
    RETAIN_PACK(scalar, 4, 16, 8, false, false);

    RETAIN_MMT4D(scalar, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(scalar, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(scalar, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D(scalar, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_MULSCALAR);
    RETAIN_MMT4D(scalar, float, float, float, 16, 32, 8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(scalar, _spe_fp16_, _spe_fp16_, _spe_fp16_, 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(scalar, _spe_fp16_, _spe_fp16_, _spe_fp16_, 8, 16, 8, true, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D(scalar, float, float, float, 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(scalar, float, float, float, 8, 16, 8, true, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D(scalar, float, float, float, 8, 32, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(scalar, float, float, float, 8, 32, 8, true, EPILOGUE_TYPE_NONE);

    RETAIN_MMT4D_ADD(scalar, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D_ADD(scalar, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false,
                     EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D_ADD(scalar, _spe_fp16_, _spe_fp16_, _spe_fp16_, 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D_ADD(scalar, float, float, float, 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D_ADD(scalar, float, float, float, 8, 32, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);

    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_instance_norm_spatial<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<float, false, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<float, false, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<float, true, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<float, true, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_instance_norm_spatial<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<_spe_fp16_, false, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<_spe_fp16_, false, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<_spe_fp16_, true, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<_spe_fp16_, true, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_instance_norm_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_instance_norm_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_nc<float, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_nc<float, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_nc<_spe_fp16_, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_nc<_spe_fp16_, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_layernorm_quantize_nc<int8_t>>();
}

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
void RetainRvvKernels() {
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_log_softmax_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_log_softmax_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_log_softmax_cn<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_log_softmax_cn<_spe_fp16_>>();
    using namespace mlir::speir::spekernel;

    RetainKernel<&rvv::spe_memcpy>();
    RetainKernel<&rvv::spe_memcpy2d<1>>();
    RetainKernel<&rvv::spe_memcpy2d<2>>();
    RetainKernel<&rvv::spe_memcpy2d<4>>();
    RetainKernel<&rvv::spe_memcpy2d<8>>();
    RetainKernel<&rvv::spe_fill_n<1>>();
    RetainKernel<&rvv::spe_fill_n<2>>();
    RetainKernel<&rvv::spe_fill_n<4>>();
    RetainKernel<&rvv::spe_fill_n<8>>();
    RetainKernel<&rvv::spe_permute<1>>();
    RetainKernel<&rvv::spe_permute<2>>();
    RetainKernel<&rvv::spe_permute<4>>();
    RetainKernel<&rvv::spe_permute<8>>();

    RETAIN_PACK(rvv, 1, 8, 8, true, true);
    RETAIN_PACK(rvv, 1, 8, 8, true, false);
    RETAIN_PACK(rvv, 1, 8, 8, false, false);
    RETAIN_PACK(rvv, 1, 8, 8, false, true);
    RETAIN_PACK(rvv, 1, 16, 8, false, false);
    RETAIN_PACK(rvv, 1, 16, 16, false, false);
    RETAIN_PACK(rvv, 2, 8, 8, false, false);
    RETAIN_PACK(rvv, 2, 8, 8, true, false);
    RETAIN_PACK(rvv, 2, 8, 16, false, false);
    RETAIN_PACK(rvv, 2, 16, 16, false, true);
    RETAIN_PACK(rvv, 2, 16, 16, true, false);
    RETAIN_PACK(rvv, 4, 8, 8, false, false);
    RETAIN_PACK(rvv, 4, 8, 8, true, false);
    RETAIN_PACK(rvv, 4, 8, 16, false, true);

    RETAIN_MMT4D(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, 8, 16, 8, true, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, 8, 16, 8, true, EPILOGUE_TYPE_MULSCALAR);
    RETAIN_MMT4D(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, 4, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(rvv, float, float, float, 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(rvv, float, float, float, 8, 16, 8, true, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D(rvv, float, float, float, 8, 16, 8, true, EPILOGUE_TYPE_MULSCALAR);
    RETAIN_MMT4D(rvv, float, float, float, 4, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(rvv, float, float, float, 8, 32, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(rvv, float, float, float, 8, 32, 8, true, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D(rvv, float, float, float, 8, 32, 8, true, EPILOGUE_TYPE_MULSCALAR);

    RETAIN_MMT4D_ADD(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D_ADD(rvv, float, float, float, 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D_ADD(rvv, float, float, float, 8, 32, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);

    RETAIN_IM2COL_PACK_2D(rvv, 1, 8, 8, 3, 4, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(rvv, 1, 8, 8, 6, 6, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(rvv, 1, 8, 8, 7, 8, 2, 2, 1, 1);
}

void RetainRvvExtensionKernels() {
    SPE_MV_INT8_INSTANCES(RETAIN_INT8_MV, rvv, 1, 1)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_col_scale<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_colsum<int8_t, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_colsum_colscale_hp<int8_t, _spe_fp16_>>();
    RETAIN_CONVTRANSPOSE_I32(rvv)
    RETAIN_CONVTRANSPOSE(rvv, float)
    RETAIN_CONVTRANSPOSE(rvv, _spe_fp16_)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_instance_norm_spatial<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<float, false, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<float, false, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<float, true, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<float, true, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_instance_norm_spatial<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<_spe_fp16_, false, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<_spe_fp16_, false, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<_spe_fp16_, true, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<_spe_fp16_, true, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_instance_norm_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_instance_norm_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_nc<float, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_nc<float, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_nc<_spe_fp16_, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_nc<_spe_fp16_, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_layernorm_quantize_nc<int8_t>>();
    RetainKernel<&SPE_MV_INSTANCE(rvv, float, float, 1, 1, EPILOGUE_TYPE_NONE, false)>();
    RetainKernel<&SPE_MV_INSTANCE(rvv, float, float, 16, 8, EPILOGUE_TYPE_NONE, true)>();
    RetainKernel<&SPE_MV_INSTANCE(rvv, float, float, 16, 8, EPILOGUE_TYPE_MINMAXCLIP, true)>();
    RetainKernel<&SPE_MV_INSTANCE(rvv, _spe_fp16_, _spe_fp16_, 32, 8, EPILOGUE_TYPE_NONE, true)>();
    RetainKernel<&SPE_MV_INSTANCE(rvv, _spe_fp16_, _spe_fp16_, 32, 8, EPILOGUE_TYPE_MINMAXCLIP, true)>();
    RetainKernel<&SPE_MV_INSTANCE(rvv, float, float, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false)>();
    RetainKernel<&SPE_MV_INSTANCE(rvv, _spe_fp16_, _spe_fp16_, 1, 1, EPILOGUE_TYPE_NONE, false)>();
    RetainKernel<&SPE_MV_INSTANCE(rvv, _spe_fp16_, _spe_fp16_, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false)>();
}
#endif

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
void RetainIme1Kernels() {
    SPE_MV_INT8_INSTANCES(RETAIN_INT8_MV, ime1, 16, 8)
    using namespace mlir::speir::spekernel;

    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, float, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, _spe_fp16_, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int8_t, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int8_t, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, uint8_t, uint8_t, uint8_t, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, uint8_t, uint8_t, float, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int8_t, 4, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int8_t, 4, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, uint8_t, uint8_t, uint8_t, 4, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int8_t, 8, 8, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, uint8_t, uint8_t, uint8_t, 8, 8, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int8_t, 8, 8, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int8_t, 16, 8, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int8_t, 16, 8, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, uint8_t, uint8_t, uint8_t, 16, 8, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int32_t, 8, 16, 8, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, int32_t, 16, 8, 8, EPILOGUE_TYPE_NONE);

    RETAIN_MMT4D_ADD_QUANTIZE(ime1, int8_t, int8_t, _spe_fp16_, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, _spe_fp16_, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime1, int8_t, int8_t, _spe_fp16_, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime1, int8_t, int8_t, float, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(ime1, int8_t, int8_t, float, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime1, int8_t, int8_t, float, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime1, int8_t, int8_t, int8_t, 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime1, int8_t, int8_t, int8_t, 8, 16, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
}
#endif

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
void RetainIme2Kernels() {
    SPE_MV_INT8_INSTANCES(RETAIN_INT8_MV, ime2, 32, 16)
    using namespace mlir::speir::spekernel;

    RetainKernel<&ime2::spe_permute<1>>();
    RetainKernel<&ime2::spe_permute<2>>();
    RetainKernel<&ime2::spe_permute<4>>();

    // Expanded INT8 convolution uses m16 for ordinary requantization and m32
    // for HP. Both MMT4D instances consume kb == 16 == this pack's nb.
    RETAIN_IM2COL_PACK_2D(ime2, 1, 16, 16, 3, 4, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(ime2, 1, 16, 16, 6, 8, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(ime2, 1, 16, 16, 7, 8, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(ime2, 1, 32, 16, 3, 4, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(ime2, 1, 32, 16, 6, 8, 2, 2, 1, 1);
    RETAIN_IM2COL_PACK_2D(ime2, 1, 32, 16, 7, 8, 2, 2, 1, 1);
    RETAIN_PACK(ime2, 1, 16, 16, false, false);
    RETAIN_PACK(ime2, 1, 16, 16, true, true);
    RETAIN_PACK(ime2, 1, 16, 32, true, true);
    RETAIN_PACK(ime2, 1, 32, 16, false, false);
    RETAIN_PACK(ime2, 2, 16, 8, false, false);
    RETAIN_PACK(ime2, 2, 8, 16, true, true);
    RETAIN_PACK(ime2, 2, 8, 32, true, true);
    RETAIN_PACK(ime2, 2, 32, 8, false, false);
    RetainKernel<&SPE_MV_INSTANCE(ime2, _spe_fp16_, _spe_fp16_, 1, 1, EPILOGUE_TYPE_NONE, false)>();
    RetainKernel<&SPE_MV_INSTANCE(ime2, _spe_fp16_, _spe_fp16_, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false)>();
    RetainKernel<&SPE_MV_INSTANCE(ime2, _spe_fp16_, _spe_fp16_, 32, 8, EPILOGUE_TYPE_NONE, false)>();
    RetainKernel<&SPE_MV_INSTANCE(ime2, _spe_fp16_, _spe_fp16_, 32, 8, EPILOGUE_TYPE_MINMAXCLIP, false)>();

    RETAIN_MMT4D_QUANTIZE(ime2, int8_t, int8_t, int32_t, 16, 32, 16, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D_QUANTIZE(ime2, int8_t, int8_t, _spe_fp16_, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(ime2, int8_t, int8_t, float, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(ime2, int8_t, int8_t, int8_t, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_QUANTIZE(ime2, int8_t, int8_t, int8_t, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);

    RETAIN_MMT4D_ADD_QUANTIZE(ime2, int8_t, int8_t, _spe_fp16_, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(ime2, int8_t, int8_t, _spe_fp16_, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime2, int8_t, int8_t, _spe_fp16_, 32, 32, 16,
                              EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime2, int8_t, int8_t, float, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_QUANTIZE(ime2, int8_t, int8_t, float, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime2, int8_t, int8_t, float, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime2, int8_t, int8_t, int8_t, 16, 32, 16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    RETAIN_MMT4D_ADD_QUANTIZE(ime2, int8_t, int8_t, int8_t, 32, 32, 16, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);

    RETAIN_MMT4D(ime2, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(ime2, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP);
    RETAIN_MMT4D(ime2, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false,
                 EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP);
    RETAIN_MMT4D(ime2, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D(ime2, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_NONE);
    RETAIN_MMT4D(ime2, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_MULSCALAR);

    RETAIN_MMT4D_ADD(ime2, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    RETAIN_MMT4D_ADD(ime2, _spe_fp16_, _spe_fp16_, _spe_fp16_, 16, 32, 8, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP);
}
#endif

#undef RETAIN_INT8_MV
#undef RETAIN_CONVTRANSPOSE
#undef RETAIN_CONVTRANSPOSE_I32
#undef RETAIN_MMT4D_ADD_QUANTIZE
#undef RETAIN_MMT4D_ADD
#undef RETAIN_MMT4D_QUANTIZE
#undef RETAIN_MMT4D
#undef RETAIN_IM2COL_PACK_2D
#undef RETAIN_PACK

}  // namespace

uint32_t NativeSpeKernelCapabilities() {
    uint32_t caps = 0;
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    caps |= kSpeKernelRvv;
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
    caps |= kSpeKernelIme1;
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
    caps |= kSpeKernelIme2;
#endif
    return caps;
}

uint64_t HostArch(uint64_t arch) {
    SpineArchInfoDef info{ .value = arch };
    // Init/Prepare run on the host (GP) cores, which only carry IME1 and rvv
    // (vlen=32); the forward tiles run on the CC cores that add IME2. Drop the
    // IME bits and report the GP rvv vector width so init-side weight packing
    // never selects an ime1/ime2 kernel.
    info.fields.core_ext_info.fields.ime = 0;
    info.fields.vector_info              = 32;
    return info.value;
}

int SpeKernelDTypeId(std::string_view dtype) {
    if (dtype == "int16" || dtype == "int16_t") {
        return DType(SpeKernelDType::kInt16);
    }
    if (dtype == "uint16" || dtype == "uint16_t") {
        return DType(SpeKernelDType::kUInt16);
    }
    if (dtype == "int8_t") {
        return DType(SpeKernelDType::kInt8);
    }
    if (dtype == "uint8_t") {
        return DType(SpeKernelDType::kUInt8);
    }
    if (dtype == "bool") {
        return DType(SpeKernelDType::kBool);
    }
    if (dtype == "int32_t") {
        return DType(SpeKernelDType::kInt32);
    }
    if (dtype == "uint32_t") {
        return DType(SpeKernelDType::kUInt32);
    }
    if (dtype == "int64_t") {
        return DType(SpeKernelDType::kInt64);
    }
    if (dtype == "uint64_t") {
        return DType(SpeKernelDType::kUInt64);
    }
    if (dtype == "_spe_fp16_") {
        return DType(SpeKernelDType::kFloat16);
    }
    if (dtype == "float") {
        return DType(SpeKernelDType::kFloat32);
    }
    if (dtype == "double") {
        return DType(SpeKernelDType::kFloat64);
    }
    return DType(SpeKernelDType::kUnknown);
}

int SpeKernelUnaryOpId(std::string_view semantic) {
    if (semantic == "pd_op.gelu_tanh") {
        return static_cast<int>(spe_unary_op::GeluTanh);
    }
    const auto * descriptor = ::spacemit::core::FindPointwise(semantic);
    if (!descriptor || !descriptor->tile_elementwise) {
        return static_cast<int>(spe_unary_op::UNARY_NONE);
    }
    return ::spacemit::core::UnaryOpcode<spe_unary_op>(semantic);
}

int SpeKernelLogicalOpId(std::string_view semantic) {
    return ::spacemit::core::LogicalOpcode<mlir::speir::spekernel_ext::spe_logical_op>(semantic);
}

int SpeKernelBitwiseOpId(std::string_view semantic) {
    return ::spacemit::core::BitwiseOpcode<mlir::speir::spekernel_ext::spe_bitwise_op>(semantic);
}

int SpeKernelNaryOpId(std::string_view semantic) {
    if (semantic == "pd_op.sum_n") {
        return static_cast<int>(spe_nary_op::Sum);
    }
    if (semantic == "pd_op.mean_n") {
        return static_cast<int>(spe_nary_op::Mean);
    }
    if (semantic == "pd_op.max_n") {
        return static_cast<int>(spe_nary_op::Max);
    }
    if (semantic == "pd_op.min_n") {
        return static_cast<int>(spe_nary_op::Min);
    }
    return static_cast<int>(spe_nary_op::NARY_NONE);
}

int SpeKernelBinaryOpId(std::string_view semantic) {
    if (semantic == "pd_op.geglu_tanh") {
        return static_cast<int>(spe_binary_op::GegluTanh);
    }
    if (semantic == "pd_op.mod_trunc") {
        return static_cast<int>(spe_binary_op::ModTrunc);
    }
    return ::spacemit::core::BinaryOpcode<spe_binary_op>(semantic);
}

int SpeKernelReduceOpId(std::string_view semantic) {
    if (semantic == "pd_op.sum") {
        return static_cast<int>(spe_reduce_op::ReduceSum);
    }
    if (semantic == "pd_op.reduce_l2") {
        return static_cast<int>(spe_reduce_op::ReduceL2);
    }
    if (semantic == "pd_op.mean") {
        return static_cast<int>(spe_reduce_op::ReduceMean);
    }
    if (semantic == "pd_op.max") {
        return static_cast<int>(spe_reduce_op::ReduceMax);
    }
    if (semantic == "pd_op.min") {
        return static_cast<int>(spe_reduce_op::ReduceMin);
    }
    return static_cast<int>(spe_reduce_op::REDUCE_NONE);
}

std::string SpeNs(SpeKernelNs ns) {
    const char * scope = ns.scope == SpeKernelScope::kSpeKernelExt ? "spekernel_ext" : "spekernel";
    const char * arch  = "scalar";
    switch (ns.arch) {
        case SpeKernelArch::kRvv:
            arch = "rvv";
            break;
        case SpeKernelArch::kIme1:
            arch = "ime1";
            break;
        case SpeKernelArch::kIme2:
            arch = "ime2";
            break;
        case SpeKernelArch::kScalar:
            break;
    }
    return std::string("mlir::speir::") + scope + "::" + arch + "::";
}

namespace {
SpeKernelNs SelectFloatingTile(SpeKernelTarget arch, int dtype) {
    if (dtype != DType(SpeKernelDType::kFloat16) && dtype != DType(SpeKernelDType::kFloat32)) {
        throw std::invalid_argument("floating tile kernels require FP16 or FP32");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
                                              Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)) };
    return SelectKernelArtifact(arch, artifacts, dtype);
}
}  // namespace

namespace {
bool IsCol2imTypePair(int in_dtype, int out_dtype) {
    const int f16 = DType(SpeKernelDType::kFloat16), f32 = DType(SpeKernelDType::kFloat32);
    const int i32 = DType(SpeKernelDType::kInt32);
    return (in_dtype == f16 && (out_dtype == f16 || out_dtype == f32)) || (in_dtype == f32 && out_dtype == f32) ||
           (in_dtype == i32 && out_dtype == i32);
}
}  // namespace

bool IsSpeCol2im2dNcSpecialized(int in_dtype, int out_dtype, int kh, int kw, int sh, int sw) {
    if (!IsCol2imTypePair(in_dtype, out_dtype)) {
        return false;
    }
    return (kh == kw && kh == sh && kw == sw && (kh == 2 || kh == 3 || kh == 4 || kh == 8)) ||
           (kh == 1 && kw == 4 && sh == 1 && sw == 1) || (kh == 1 && kw == 8 && sh == 1 && sw == 8);
}

SpeKernelNs SelectSpeCol2im2dNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int kh, int kw, int sh, int sw) {
    if (!IsSpeCol2im2dNcSpecialized(in_dtype, out_dtype, kh, kw, sh, sw)) {
        throw std::invalid_argument("unregistered fixed col2im type pair or geometry");
    }
    return SelectSpeCol2im2dNcCommonNs(arch, in_dtype, out_dtype);
}

SpeKernelNs SelectSpeCol2im2dNcCommonNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    if (!IsCol2imTypePair(in_dtype, out_dtype)) {
        throw std::invalid_argument("unregistered col2im type pair");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpeConv2dTransposeFinalizeQuantizeNs(SpeKernelTarget arch) {
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectKernelArtifact(arch, artifacts);
}

bool SupportsSpeConv2dTransposeMmt4dPackWeight(int dtype, int nb, int kb, bool perm_inner) {
    if (dtype == DType(SpeKernelDType::kInt8)) {
        return !perm_inner && ((nb == 32 && kb == 16) || (nb == 16 && kb == 8));
    }
    return (dtype == DType(SpeKernelDType::kFloat16) || dtype == DType(SpeKernelDType::kFloat32)) && kb == 8 &&
           (nb == 32 || (nb == 16 && perm_inner));
}

SpeKernelNs SelectSpeConv2dTransposeMmt4dPackWeightNs(SpeKernelTarget arch,
                                                      int             dtype,
                                                      int             nb,
                                                      int             kb,
                                                      bool            perm_inner) {
    if (!SupportsSpeConv2dTransposeMmt4dPackWeight(dtype, nb, kb, perm_inner)) {
        throw std::invalid_argument("unregistered ConvTranspose weight block");
    }
    if (dtype == DType(SpeKernelDType::kInt8)) {
        static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
        return SelectExtensionKernelArtifact(arch, artifacts);
    }
    return { SpeKernelScope::kSpeKernelExt, SelectFloatingTile(arch, dtype).arch };
}

SpeKernelNs SelectSpeConv2dTransposeFinalizeNs(SpeKernelTarget arch, int dtype) {
    return SelectFloatingTile(arch, dtype);
}

bool SupportsSpeConv2dMmt4dPackWeight(int dtype, int nb, int kb, bool perm_inner, bool expanded) {
    if (expanded) {
        return dtype == DType(SpeKernelDType::kInt8) && !perm_inner &&
               ((nb == 16 && kb == 8) || (nb == 32 && kb == 16));
    }
    return (dtype == DType(SpeKernelDType::kFloat32) &&
            (((nb == 16 || nb == 32) && kb == 8 && perm_inner) || (nb == 1 && kb == 1 && !perm_inner))) ||
           (dtype == DType(SpeKernelDType::kFloat16) && kb == 8 && ((nb == 16 && perm_inner) || nb == 32)) ||
           (dtype == DType(SpeKernelDType::kInt8) &&
            ((nb == 16 && kb == 8 && !perm_inner) || (nb == 32 && (kb == 8 || kb == 16))));
}

SpeKernelNs SelectSpeConv2dMmt4dPackWeightNs(SpeKernelTarget, int dtype, int nb, int kb, bool perm_inner) {
    if (!SupportsSpeConv2dMmt4dPackWeight(dtype, nb, kb, perm_inner)) {
        throw std::invalid_argument("unregistered Conv2d MMT4D weight block");
    }
    return Extension();
}

SpeKernelNs SelectSpeConv2dExpandMmt4dPackWeightNs(SpeKernelTarget, int dtype, int nb, int kb, bool perm_inner) {
    if (!SupportsSpeConv2dMmt4dPackWeight(dtype, nb, kb, perm_inner, true)) {
        throw std::invalid_argument("unregistered expanded Conv2d weight block");
    }
    return Extension();
}

bool SupportsSpeConv2dDirectPackWeight(int dtype, int nb, int kb) {
    return (dtype == DType(SpeKernelDType::kFloat16) && nb == 32 && kb == 8) ||
           (dtype == DType(SpeKernelDType::kInt8) && ((nb == 32 && kb == 16) || (nb == 16 && kb == 8)));
}

SpeKernelNs SelectSpeConv2dDirectPackWeightNs(SpeKernelTarget, int dtype, int nb, int kb) {
    if (!SupportsSpeConv2dDirectPackWeight(dtype, nb, kb)) {
        throw std::invalid_argument("unregistered DirectConv weight block");
    }
    return Extension();
}

bool SupportsSpeConv2dDirectPack(int dtype, int mb, int kb) {
    return (dtype == DType(SpeKernelDType::kFloat16) && mb == 16 && kb == 8) ||
           (dtype == DType(SpeKernelDType::kInt8) && ((mb == 16 && kb == 16) || (mb == 8 && kb == 8)));
}

SpeKernelNs SelectSpeConv2dDirectPackNs(SpeKernelTarget arch, int dtype, int mb, int kb) {
    if (!SupportsSpeConv2dDirectPack(dtype, mb, kb)) {
        throw std::invalid_argument("unregistered DirectConv feature pack block");
    }

    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kInt8), 16, 16),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), 16, 8),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kInt8), 8, 8),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kInt8), 16, 16),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype, mb, kb);
}

SpeKernelNs SelectSpeDirectConv2dNs(SpeKernelTarget arch, int dtype) {
    // spe_direct_conv2d_v2 lives in thirdparty/spine-kernel: ime2 provides the
    // fp16 16x32c8s3 3x3-s1/s2 specializations on vlen1024 (vector_info 128);
    // everything else falls back to spekernel::scalar. Same dispatch rule as
    // SelectSpeMmt4dNs.
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16)),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype);
}

bool SupportsSpeConv2dDwPackWeight(int dtype) {
    return dtype == DType(SpeKernelDType::kFloat32) || dtype == DType(SpeKernelDType::kFloat16) ||
           dtype == DType(SpeKernelDType::kInt8);
}

SpeKernelNs SelectSpeConv2dDwPackWeightNs(SpeKernelTarget, int dtype) {
    if (!SupportsSpeConv2dDwPackWeight(dtype)) {
        throw std::invalid_argument("unregistered depthwise weight dtype");
    }
    return Standard();
}

bool SupportsSpeConv2dGdwPackWeight(int dtype) {
    return dtype == DType(SpeKernelDType::kFloat32) || dtype == DType(SpeKernelDType::kFloat16) ||
           dtype == DType(SpeKernelDType::kInt8);
}

SpeKernelNs SelectSpeConv2dGdwPackWeightNs(SpeKernelTarget, int dtype) {
    if (!SupportsSpeConv2dGdwPackWeight(dtype)) {
        throw std::invalid_argument("unregistered grouped depthwise weight dtype");
    }
    return Standard();
}

SpeKernelNs SelectSpeIm2col2dNcNs(SpeKernelTarget arch, int dtype, int kh, int kw, int sh, int sw) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 1, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 1, 1, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 3, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 3, 3, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 5, 5, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 5, 5, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 7, 7, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 1, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 3, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 1, 7, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 7, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 1, 1, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 1, 1, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 3, 3, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 3, 3, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 3, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 3, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 7, 7, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 7, 7, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 1, 7, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 1, 7, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 7, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 7, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 1, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 1, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 3, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 3, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 5, 5, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 5, 5, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 5, 5, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 5, 5, 1, 1)
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype, kh, kw, sh, sw);
}

bool IsSpeIm2col2dNcSpecialized(int dtype, int kh, int kw, int sh, int sw) {
    if (dtype != DType(SpeKernelDType::kFloat32) && dtype != DType(SpeKernelDType::kFloat16) &&
        dtype != DType(SpeKernelDType::kInt8)) {
        return false;
    }
    // All three dtypes have these explicit scalar instantiations in
    // scalar/spe_im2col_2d_nc.cc. An architecture selector's scalar
    // fallback alone does not establish that a template symbol exists.
    static constexpr std::array kGeometries = {
        std::array{ 1, 1, 1, 1 },
        std::array{ 1, 1, 2, 2 },
        std::array{ 3, 3, 1, 1 },
        std::array{ 3, 3, 2, 2 },
        std::array{ 5, 5, 1, 1 },
        std::array{ 5, 5, 2, 2 },
        std::array{ 7, 7, 2, 2 },
        std::array{ 1, 3, 1, 1 },
        std::array{ 3, 1, 1, 1 },
        std::array{ 1, 7, 1, 1 },
        std::array{ 7, 1, 1, 1 }
    };
    for (const auto & geometry : kGeometries) {
        if (geometry == std::array{ kh, kw, sh, sw }) {
            return true;
        }
    }
    return false;
}

SpeKernelNs SelectSpeIm2col2dNcCommonNs(SpeKernelTarget arch, int dtype) {
    // Dtype-keyed only: the geometry travels as runtime arguments, so every
    // instance is one artifact. All three dtypes ride rvv, and the kernel picks
    // its body from the runtime geometry: patch extraction (K == S, no dilation,
    // no padding, single group) runs the tiled body, which measured 1.49-1.95x
    // faster than the reference on K3 for K = 4/8/16/32, while the remaining
    // geometries (dilation, overlap, split views) stay within ~10% behind it
    // (`perf_test` rows `scalar|rvv/spe_im2col_{common,patch}_*`, numbers in
    // doc/benchmark.md). A target without rvv falls back to the scalar
    // reference, which exports the same three.
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8)) };
    return SelectKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpePoolNdMaxNcNs(SpeKernelTarget target, int dtype) {
    if (dtype != DType(SpeKernelDType::kFloat32) && dtype != DType(SpeKernelDType::kFloat16) &&
        dtype != DType(SpeKernelDType::kInt8)) {
        throw std::invalid_argument("unregistered ND pooling dtype");
    }
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectKernelArtifact(target, kArtifacts);
}

SpeKernelNs SelectSpePoolNdAvgNcNs(SpeKernelTarget target, int dtype) {
    if (dtype != DType(SpeKernelDType::kFloat32) && dtype != DType(SpeKernelDType::kFloat16)) {
        throw std::invalid_argument("unregistered ND pooling dtype");
    }
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectKernelArtifact(target, kArtifacts);
}

SpeKernelNs SelectSpePoolNdAvgQuantizeNcNs(SpeKernelTarget target, int dtype) {
    if (dtype != DType(SpeKernelDType::kInt8)) {
        throw std::invalid_argument("unregistered ND pooling dtype");
    }
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectKernelArtifact(target, kArtifacts);
}

SpeKernelNs SelectSpeDeformIm2colPack2dNs(SpeKernelTarget target, int dtype, int mb, int kb, int64_t channels) {
    const bool half = dtype == DType(SpeKernelDType::kFloat16);
    if ((!half && dtype != DType(SpeKernelDType::kFloat32)) || kb != 8 || (mb != 8 && !(half && mb == 16)) ||
        channels <= 0) {
        throw std::invalid_argument("unregistered deformable im2col pack");
    }
    if (channels % kb) {
        return Extension();
    }
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(target, kArtifacts);
}

SpeKernelNs SelectSpeGatherNs(SpeKernelTarget target, int element_bytes, int index_dtype) {
    if ((element_bytes != 1 && element_bytes != 2 && element_bytes != 4 && element_bytes != 8) ||
        (index_dtype != DType(SpeKernelDType::kInt32) && index_dtype != DType(SpeKernelDType::kInt64))) {
        throw std::invalid_argument("unregistered Gather element width or index dtype");
    }
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<1, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<2, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<4, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<8, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<1, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<2, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<4, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<8, int64_t>>();
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<1, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<2, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<4, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<8, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<1, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<2, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<4, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<8, int64_t>>();
#endif
    // Capabilities describe the target package, including cross-EPC targets.
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(target, kArtifacts);
}

SpeKernelNs SelectSpeWhere1dNs(SpeKernelTarget target, int element_bytes) {
    if (element_bytes != 1 && element_bytes != 2 && element_bytes != 4 && element_bytes != 8) {
        throw std::invalid_argument("unregistered Where element width");
    }
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_where_1d<1>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_where_1d<2>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_where_1d<4>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_where_1d<8>>();
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_where_1d<1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_where_1d<2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_where_1d<4>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_where_1d<8>>();
#endif
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(target, artifacts);
}

SpeKernelNs SelectSpeTileCpyNcNs(SpeKernelTarget arch, int dtype, int rank) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 2),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 2) };
    return SelectKernelArtifact(arch, kArtifacts, dtype, rank);
}

SpeKernelNs SelectSpeResize1dLinearNcNs(SpeKernelTarget arch, int dtype, int nb, int coordinate_mode) {
    // int8 linear stays scalar: the i8->f32 conversion chain costs more than
    // the blend it serves; revisit with a dedicated integer path if profiling
    // asks. Params tuple: (dtype, nb, coordinate_mode).
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode);
}

SpeKernelNs SelectSpeResize1dNearestNcNs(SpeKernelTarget arch,
                                         int             dtype,
                                         int             nb,
                                         int             coordinate_mode,
                                         int             nearest_mode) {
    // Params tuple: (dtype, nb, coordinate_mode, nearest_mode). All dtypes ride
    // rvv — nearest is a contiguous channel copy.
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 1),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode, nearest_mode);
}

SpeKernelNs SelectSpeResize3dLinearNcNs(SpeKernelTarget arch, int dtype, int nb, int coordinate_mode) {
    // int8 linear stays scalar: the i8->f32 conversion chain costs more than
    // the blend it serves; revisit with a dedicated integer path if profiling
    // asks. Params tuple: (dtype, nb, coordinate_mode).
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode);
}

SpeKernelNs SelectSpeResize3dNearestNcNs(SpeKernelTarget arch,
                                         int             dtype,
                                         int             nb,
                                         int             coordinate_mode,
                                         int             nearest_mode) {
    // Params tuple: (dtype, nb, coordinate_mode, nearest_mode). All dtypes ride
    // rvv — nearest is a contiguous channel copy.
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 1),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode, nearest_mode);
}

SpeKernelNs SelectSpeResize2dLinearNcNs(SpeKernelTarget arch, int dtype, int nb, int coordinate_mode) {
    // int8 linear stays scalar: the i8->f32 conversion chain costs more than
    // the blend it serves; revisit with a dedicated integer path if profiling
    // asks. Params tuple: (dtype, nb, coordinate_mode).
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode);
}

SpeKernelNs SelectSpeResize2dNearestNcNs(SpeKernelTarget arch,
                                         int             dtype,
                                         int             nb,
                                         int             coordinate_mode,
                                         int             nearest_mode) {
    // Params tuple: (dtype, nb, coordinate_mode, nearest_mode). All dtypes ride
    // rvv — nearest is a contiguous channel copy.
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 1),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode, nearest_mode);
}

// --- v2 row-table window kernels ------------------------------------------------
//
// Params tuple: (dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type). The tables
// mirror the RVV instantiation surfaces exactly (design §10); every other
// shape or an arch without RVV falls back to the scalar v2 reference — never a
// v1 dense-frame kernel, whose ABI the compiler no longer emits.
namespace {
int DepthwiseElementBits(int dtype, uint64_t epilogue) {
    if (epilogue == mlir::speir::spekernel_ext::DepthwiseEpilogue(false)) {
        if (dtype == DType(SpeKernelDType::kFloat32)) {
            return 32;
        }
        if (dtype == DType(SpeKernelDType::kFloat16)) {
            return 16;
        }
    } else if (epilogue == mlir::speir::spekernel_ext::DepthwiseEpilogue(true) &&
               dtype == DType(SpeKernelDType::kInt8)) {
        return 8;
    }
    return 0;
}
}  // namespace

bool SupportsSpeConv2dDwNcV2(int dtype, int nb, int kh, int kw, int sh, int sw, int dh, int dw, uint64_t epilogue) {
    if (!IsDepthwiseChannelBlock(nb) || DepthwiseElementBits(dtype, epilogue) == 0 || kh != kw || sh != sw ||
        dh != dw) {
        return false;
    }
    const auto geometry = std::make_tuple(kh, sh, dh);
#define DEPTHWISE_GEOMETRY(_, K, S, D) std::tuple{ K, S, D },
    constexpr std::array supported = { SPE_DEPTHWISE_GEOMETRIES(DEPTHWISE_GEOMETRY, _) };
#undef DEPTHWISE_GEOMETRY
    return std::find(supported.begin(), supported.end(), geometry) != supported.end();
}

bool SupportsSpeConv2dDwNcCommon(int dtype, int nb, int kh, int kw, int sh, int sw, int dh, int dw, uint64_t epilogue) {
    return IsDepthwiseChannelBlock(nb) && DepthwiseElementBits(dtype, epilogue) != 0 && kh > 0 && kw > 0 && sh > 0 &&
           sw > 0 && dh > 0 && dw > 0;
}

SpeKernelNs SelectSpeConv2dDwNcV2Ns(SpeKernelTarget arch,
                                    int             dtype,
                                    int             nb,
                                    int             kh,
                                    int             kw,
                                    int             sh,
                                    int             sw,
                                    int             dh,
                                    int             dw,
                                    uint64_t        epilogue) {
    if (!SupportsSpeConv2dDwNcV2(dtype, nb, kh, kw, sh, sw, dh, dw, epilogue)) {
        throw std::invalid_argument("unsupported depthwise v2 kernel signature");
    }
    if (ArchInfo(arch).fields.core_ext_info.fields.rvv &&
        nb > DepthwiseLmul2Capacity(VectorInfo(arch) * 8, DepthwiseElementBits(dtype, epilogue))) {
        throw std::invalid_argument("depthwise NB exceeds the target LMUL=2 capacity");
    }
    return { SpeKernelScope::kSpeKernel, HasRvv(arch) ? SpeKernelArch::kRvv : SpeKernelArch::kScalar };
}

SpeKernelNs SelectSpeConv2dDwNcCommonNs(SpeKernelTarget arch, int dtype, int nb, uint64_t epilogue) {
    if (!IsDepthwiseChannelBlock(nb) || DepthwiseElementBits(dtype, epilogue) == 0) {
        throw std::invalid_argument("unsupported depthwise common kernel signature");
    }
    if (ArchInfo(arch).fields.core_ext_info.fields.rvv &&
        nb > DepthwiseLmul2Capacity(VectorInfo(arch) * 8, DepthwiseElementBits(dtype, epilogue))) {
        throw std::invalid_argument("depthwise NB exceeds the target LMUL=2 capacity");
    }
    return { SpeKernelScope::kSpeKernel, HasRvv(arch) ? SpeKernelArch::kRvv : SpeKernelArch::kScalar };
}

bool SupportsSpeConv2dGdwNc(int dtype, int nb, int mult, uint64_t epilogue) {
    const int bits = DepthwiseElementBits(dtype, epilogue);
    if (bits == 0 || !IsGdwChannelBlock(nb) || !IsGdwMultiplier(mult)) {
        return false;
    }
    if (bits == 32 && nb > 32) {
        return false;
    }
    return true;
}

SpeKernelNs SelectSpeConv2dGdwNcNs(SpeKernelTarget arch, int dtype, int nb, int mult, uint64_t epilogue) {
    if (!SupportsSpeConv2dGdwNc(dtype, nb, mult, epilogue)) {
        throw std::invalid_argument("unsupported grouped depthwise kernel signature");
    }
    const int bits = DepthwiseElementBits(dtype, epilogue);
    if (ArchInfo(arch).fields.core_ext_info.fields.rvv && nb > GdwChannelCapacity(VectorInfo(arch) * 8, bits)) {
        throw std::invalid_argument("grouped depthwise NB exceeds the target capacity");
    }
    return { SpeKernelScope::kSpeKernel, HasRvv(arch) ? SpeKernelArch::kRvv : SpeKernelArch::kScalar };
}

namespace {
constexpr std::array kPoolAverage = {
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_MINMAXCLIP),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_MINMAXCLIP),
    // Floating K3S2 has scalar exports only, including the legacy ReLU epilogue.
    Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), 64, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kScalar,
             0,
             DType(SpeKernelDType::kFloat32),
             32,
             3,
             3,
             2,
             2,
             1,
             1,
             EPILOGUE_TYPE_MINMAXCLIP),
    Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), 64, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP)
};
constexpr std::array kPoolMaximum = {
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
    Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE)
};
}  // namespace

bool SupportsSpePool2dNcV2(bool     average,
                           int      dtype,
                           int64_t  nb,
                           int64_t  kh,
                           int64_t  kw,
                           int64_t  sh,
                           int64_t  sw,
                           int64_t  dh,
                           int64_t  dw,
                           uint64_t epilogue) {
    // I8 average and max share the same window inventory, with a second
    // epilogue on average only. Compare before narrowing the PIR dimensions.
    if (average && !mlir::speir::spekernel_ext::SupportsAveragePoolEpilogue(epilogue)) {
        return false;
    }
    const bool quantized_average = average && dtype == DType(SpeKernelDType::kInt8);
    if (quantized_average && epilogue == EPILOGUE_TYPE_MINMAXCLIP) {
        epilogue = EPILOGUE_TYPE_NONE;
    }
    const auto requested = std::make_tuple(dtype, nb, kh, kw, sh, sw, dh, dw, epilogue);
    const auto matches   = [&](const auto & artifact) {
        return artifact.params == requested;
    };
    return average && !quantized_average ? std::any_of(kPoolAverage.begin(), kPoolAverage.end(), matches) :
                                           std::any_of(kPoolMaximum.begin(), kPoolMaximum.end(), matches);
}

SpeKernelNs SelectSpePool2dAvgNcV2Ns(SpeKernelTarget arch,
                                     int             dtype,
                                     int             nb,
                                     int             kh,
                                     int             kw,
                                     int             sh,
                                     int             sw,
                                     int             dh,
                                     int             dw,
                                     uint64_t        epilogue_type) {
    if (!mlir::speir::spekernel_ext::SupportsAveragePoolEpilogue(epilogue_type)) {
        throw std::invalid_argument("average pool supports only NONE and legacy ReLU");
    }
    return SelectKernelArtifact(arch, kPoolAverage, dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type);
}

SpeKernelNs SelectSpePool2dMaxNcV2Ns(SpeKernelTarget arch,
                                     int             dtype,
                                     int             nb,
                                     int             kh,
                                     int             kw,
                                     int             sh,
                                     int             sw,
                                     int             dh,
                                     int             dw,
                                     uint64_t        epilogue_type) {
    return SelectKernelArtifact(arch, kPoolMaximum, dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type);
}

bool SupportsSpeMv(int lhs, int rhs, int out, uint64_t epilogue, int nb, int kb, bool perm_inner) {
    if (lhs != rhs) {
        return false;
    }
    if (lhs == DType(SpeKernelDType::kInt8)) {
        const bool requant = out == lhs && epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
        const bool dequant = (out == DType(SpeKernelDType::kFloat16) || out == DType(SpeKernelDType::kFloat32)) &&
                             epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
        return !perm_inner && (requant || dequant) &&
               ((nb == 1 && kb == 1) || (nb == 16 && kb == 8) || (nb == 32 && (kb == 8 || kb == 16)));
    }
    if (out != lhs || (epilogue != EPILOGUE_TYPE_NONE && epilogue != EPILOGUE_TYPE_MINMAXCLIP)) {
        return false;
    }
    const bool half   = lhs == DType(SpeKernelDType::kFloat16);
    const bool single = lhs == DType(SpeKernelDType::kFloat32);
    if (!perm_inner && nb == 1 && kb == 1) {
        return single || half;
    }
    return kb == 8 && ((single && nb == 16 && perm_inner) || (half && nb == 32));
}

SpeKernelNs SelectSpeMvNs(SpeKernelTarget arch,
                          int             dtype,
                          int             rhs,
                          int             out,
                          uint64_t        epilogue_type,
                          int             nb,
                          int             kb,
                          bool            perm_inner) {
    if (!SupportsSpeMv(dtype, rhs, out, epilogue_type, nb, kb, perm_inner)) {
        throw std::invalid_argument("unsupported MV operands, epilogue or weight layout");
    }
    if (dtype == DType(SpeKernelDType::kInt8)) {
        static constexpr std::array kInt8Layouts = { Artifact(SpeKernelArch::kIme1, 32, 16, 8),
                                                     Artifact(SpeKernelArch::kIme2, 128, 32, 16),
                                                     Artifact(SpeKernelArch::kRvv, 0, 1, 1) };
        return SelectExtensionKernelArtifact(arch, kInt8Layouts, nb, kb);
    }
    if (perm_inner) {
        static constexpr std::array kRvvPackedArtifacts = {
            Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_NONE),
            Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_MINMAXCLIP),
            Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_NONE),
            Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_MINMAXCLIP)
        };
        return SelectExtensionKernelArtifact(arch, kRvvPackedArtifacts, dtype, epilogue_type);
    }

    // The nb/kb parameters are the WEIGHT LAYOUT the compiler provides: the
    // mmt4d-style packed layout (nb=32, kb=8) has exactly one artifact — the
    // ime2 vfwmadot kernel that motivated the layout — and falls back to the
    // scalar reference implementation on archs without the matrix engine, so a
    // row-major kernel never silently consumes packed weights. Row-major
    // (nb=1, kb=1) keeps the original table: ime2 for fp16 (also vfwmadot, but
    // on the unpacked weight), rvv otherwise.
    static constexpr std::array kPackedArtifacts = {
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), 32, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), 32, 8, EPILOGUE_TYPE_MINMAXCLIP)
    };
    if (nb != 1 || kb != 1) {
        return SelectExtensionKernelArtifact(arch, kPackedArtifacts, dtype, nb, kb, epilogue_type);
    }
    static constexpr std::array kArtifacts = {
        // The ime2 fp16 kernel runs the K loop on the matrix engine's
        // vfwmadot; it needs the 1024-bit register shape (vector_info 128).
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_MINMAXCLIP)
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, epilogue_type);
}

SpeKernelNs SelectSpeMemcpyNs(SpeKernelTarget arch) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectKernelArtifact(arch, kArtifacts);
}

SpeKernelNs SelectSpeMemcpy2dNs(SpeKernelTarget arch, int bytes) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, 1), Artifact(SpeKernelArch::kRvv, 0, 2),
                                               Artifact(SpeKernelArch::kRvv, 0, 4),
                                               Artifact(SpeKernelArch::kRvv, 0, 8) };
    return SelectKernelArtifact(arch, kArtifacts, bytes);
}

SpeKernelNs SelectSpeFillNNs(SpeKernelTarget arch, int bytes) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, 1), Artifact(SpeKernelArch::kRvv, 0, 2),
                                               Artifact(SpeKernelArch::kRvv, 0, 4),
                                               Artifact(SpeKernelArch::kRvv, 0, 8) };
    return SelectKernelArtifact(arch, kArtifacts, bytes);
}

SpeKernelNs SelectSpePermuteNs(SpeKernelTarget arch, int bytes) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kIme2, 0, 1), Artifact(SpeKernelArch::kIme2, 0, 2),
        Artifact(SpeKernelArch::kIme2, 0, 4), Artifact(SpeKernelArch::kRvv, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, 2),  Artifact(SpeKernelArch::kRvv, 0, 4),
        Artifact(SpeKernelArch::kRvv, 0, 8)
    };
    return SelectKernelArtifact(arch, kArtifacts, bytes);
}

SpeKernelNs SelectSpePackNs(SpeKernelTarget arch,
                            int             bytes,
                            int             mb,
                            int             nb,
                            bool            perm_inner,
                            bool            perm_outer,
                            bool            contiguous_inner) {
    const bool strided_rvv = (bytes == 2 || bytes == 4) && mb == 8 && nb == 8 && !perm_inner && !perm_outer;
    if (!contiguous_inner && !strided_rvv) {
        arch.capabilities = 0;
    }
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kIme2, 128, 1, 16, 16, false, false),
                                               Artifact(SpeKernelArch::kIme2, 128, 1, 16, 16, true, true),
                                               Artifact(SpeKernelArch::kIme2, 128, 1, 16, 32, true, true),
                                               Artifact(SpeKernelArch::kIme2, 128, 1, 32, 16, false, false),
                                               Artifact(SpeKernelArch::kIme2, 128, 2, 16, 8, false, false),
                                               Artifact(SpeKernelArch::kIme2, 128, 2, 8, 16, true, true),
                                               Artifact(SpeKernelArch::kIme2, 128, 2, 8, 32, true, true),
                                               Artifact(SpeKernelArch::kIme2, 128, 2, 32, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 8, 8, true, true),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 8, 8, true, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 8, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 8, 8, false, true),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 16, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 16, 16, false, false),
                                               Artifact(SpeKernelArch::kRvv, 0, 2, 8, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 2, 8, 8, true, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 2, 8, 16, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 2, 16, 16, false, true),
                                               Artifact(SpeKernelArch::kRvv, 32, 2, 16, 16, true, false),
                                               Artifact(SpeKernelArch::kRvv, 0, 4, 8, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 4, 8, 8, true, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 4, 8, 16, false, true) };
    return SelectKernelArtifact(arch, kArtifacts, bytes, mb, nb, perm_inner, perm_outer);
}

namespace {
template <typename Tile, typename Outer> std::type_index PackStorageType(int bytes) {
    using mlir::speir::PackedPtr;
    switch (bytes) {
        case 1:
            return typeid(PackedPtr<std::array<std::byte, 1>, Tile, Outer>);
        case 2:
            return typeid(PackedPtr<std::array<std::byte, 2>, Tile, Outer>);
        case 4:
            return typeid(PackedPtr<std::array<std::byte, 4>, Tile, Outer>);
        default:
            return typeid(void);
    }
}

template <int Rows, int Cols> std::type_index PackTileType(int bytes, bool perm_inner, bool perm_outer) {
    using mlir::speir::ColMajor;
    using mlir::speir::RowMajor;
    using mlir::speir::Tile2D;
    using mlir::speir::Tile2D_T;
    if (perm_outer) {
        return perm_inner ? PackStorageType<Tile2D_T<Rows, Cols>, ColMajor>(bytes) :
                            PackStorageType<Tile2D<Rows, Cols>, ColMajor>(bytes);
    }
    return perm_inner ? PackStorageType<Tile2D_T<Rows, Cols>, RowMajor>(bytes) :
                        PackStorageType<Tile2D<Rows, Cols>, RowMajor>(bytes);
}

std::type_index PackLayoutTypeIndex(int bytes, int mb, int nb, bool perm_inner, bool perm_outer) {
    static constexpr struct {
        int                           r, c;
        decltype(&PackTileType<8, 8>) fn;
    } kTiles[] = {
        { 8,  8,  PackTileType<8,  8>  },
        { 8,  16, PackTileType<8,  16> },
        { 8,  32, PackTileType<8,  32> },
        { 16, 8,  PackTileType<16, 8>  },
        { 16, 16, PackTileType<16, 16> },
        { 16, 32, PackTileType<16, 32> },
        { 32, 8,  PackTileType<32, 8>  },
        { 32, 16, PackTileType<32, 16> },
    };

    for (const auto & tile : kTiles) {
        if (tile.r == mb && tile.c == nb) {
            return tile.fn(bytes, perm_inner, perm_outer);
        }
    }
    return typeid(void);
}
}  // namespace

bool SupportsSpePack(SpeKernelTarget target, int bytes, int mb, int nb, bool perm_inner, bool perm_outer) {
    if (SelectSpePackNs(target, bytes, mb, nb, perm_inner, perm_outer).arch != SpeKernelArch::kScalar) {
        return true;
    }
    const auto layout = PackLayoutTypeIndex(bytes, mb, nb, perm_inner, perm_outer);
    return layout != typeid(void) && scalar_kernels::get_spe_pack_function_v2(0, layout) != nullptr;
}

bool SupportsSpePackSlide(int bytes, int mb, int nb) {
    const auto layout = PackLayoutTypeIndex(bytes, mb, nb, false, false);
    return layout != typeid(void) && scalar_kernels::get_spe_pack_slide_function_v2(0, layout) != nullptr;
}

SpeKernelNs SelectSpeMmt4dNs(SpeKernelTarget arch,
                             int             lhs_dtype,
                             int             rhs_dtype,
                             int             out_dtype,
                             int             mb,
                             int             nb,
                             int             kb,
                             bool            perm_inner,
                             uint64_t        epilogue_type) {
    static constexpr std::array kNormalArtifacts = {
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_MULSCALAR)
    };
    static constexpr std::array kTransbArtifacts = {
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 8, 16, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 8, 16, 8, EPILOGUE_TYPE_MULSCALAR),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 4, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 16, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 16, 8, EPILOGUE_TYPE_MULSCALAR),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 4, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 128, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 32, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 128, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 32, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 128, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 32, 8, EPILOGUE_TYPE_MULSCALAR)
    };
    if (perm_inner) {
        return SelectKernelArtifact(arch, kTransbArtifacts, lhs_dtype, rhs_dtype, out_dtype, mb, nb, kb, epilogue_type);
    }
    return SelectKernelArtifact(arch, kNormalArtifacts, lhs_dtype, rhs_dtype, out_dtype, mb, nb, kb, epilogue_type);
}

SpeKernelNs SelectSpeRmsNormNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
    };
    return SelectKernelArtifact(arch, kArtifacts, in_dtype, out_dtype);
}

SpeKernelNs SelectSpeSimplifiedLayerNormNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
    };
    return SelectKernelArtifact(arch, kArtifacts, in_dtype, out_dtype);
}

SpeKernelNs SelectSpeSkipSimplifiedLayerNormNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
    };
    return SelectKernelArtifact(arch, kArtifacts, in_dtype, out_dtype);
}

SpeKernelNs SelectSpeBatchNormSpatialNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeInstanceNormSpatialNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeGroupNormSpatialNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeInstanceNormNcNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeGroupNormNcNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeLayernormQuantizeNcNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeLayernormNcNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        // The scalar reference is what executes on a target without RVV (the
        // x86 JIT host), so it must stay registered for every supported dtype.
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeSoftmaxNcNs(SpeKernelTarget arch, int dtype) {
    return SelectFloatingTile(arch, dtype);
}

SpeKernelNs SelectSpeSoftmaxCnNs(SpeKernelTarget arch, int dtype) {
    return SelectFloatingTile(arch, dtype);
}

SpeKernelNs SelectSpeLogSoftmaxNcNs(SpeKernelTarget arch, int dtype) {
    return { SpeKernelScope::kSpeKernelExt, SelectFloatingTile(arch, dtype).arch };
}

SpeKernelNs SelectSpeLogSoftmaxCnNs(SpeKernelTarget arch, int dtype) {
    return SelectSpeLogSoftmaxNcNs(arch, dtype);
}

namespace {
namespace sk  = mlir::speir::spekernel;
namespace ske = mlir::speir::spekernel_ext;

// Keep optional RVV symbol references inside the core that owns the inventory.
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
#define SPE_NATIVE(ns, scope, kernel, ...) \
    ((ns).arch == SpeKernelArch::kRvv ? &scope::rvv::kernel<__VA_ARGS__> : &scope::scalar::kernel<__VA_ARGS__>)
#else
#define SPE_NATIVE(ns, scope, kernel, ...) &scope::scalar::kernel<__VA_ARGS__>
#endif

template <class T> SpeUnary2DFn NativeUnary2D([[maybe_unused]] SpeKernelNs ns, spe_unary_op op) {
    switch (op) {
        case spe_unary_op::Relu:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Relu);
        case spe_unary_op::LeakyRelu:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::LeakyRelu);
        case spe_unary_op::Tanh:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Tanh);
        case spe_unary_op::Sigmoid:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Sigmoid);
        case spe_unary_op::HardSigmoid:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::HardSigmoid);
        case spe_unary_op::Swish:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Swish);
        case spe_unary_op::HardSwish:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::HardSwish);
        case spe_unary_op::Elu:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Elu);
        case spe_unary_op::Selu:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Selu);
        case spe_unary_op::GeluTanh:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::GeluTanh);
        case spe_unary_op::GeluErf:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::GeluErf);
        case spe_unary_op::Exp:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Exp);
        case spe_unary_op::Round:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Round);
        case spe_unary_op::Sign:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Sign);
        case spe_unary_op::Mish:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Mish);
        case spe_unary_op::Shrink:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Shrink);
        case spe_unary_op::ThresholdedRelu:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::ThresholdedRelu);
        case spe_unary_op::Sqrt:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Sqrt);
        case spe_unary_op::Reciprocal:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Reciprocal);
        case spe_unary_op::RSqrt:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::RSqrt);
        case spe_unary_op::Abs:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Abs);
        case spe_unary_op::Neg:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Neg);
        case spe_unary_op::Log:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Log);
        case spe_unary_op::Sin:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Sin);
        case spe_unary_op::Cos:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Cos);
        case spe_unary_op::Erf:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Erf);
        case spe_unary_op::Celu:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Celu);
        case spe_unary_op::Softplus:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Softplus);
        case spe_unary_op::Softsign:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Softsign);
        case spe_unary_op::Tan:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Tan);
        case spe_unary_op::Sinh:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Sinh);
        case spe_unary_op::Cosh:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Cosh);
        case spe_unary_op::Floor:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Floor);
        case spe_unary_op::Ceil:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Ceil);
        case spe_unary_op::Expm1:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Expm1);
        case spe_unary_op::Log1p:
            return SPE_NATIVE(ns, sk, spe_unary_2d, T, T, spe_unary_op::Log1p);
        default:
            throw std::invalid_argument("unsupported floating unary 2D operation");
    }
}

template <class T> SpeBinary2DFn NativeBinary2D([[maybe_unused]] SpeKernelNs ns, spe_binary_op op) {
    switch (op) {
        case spe_binary_op::ADD:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::ADD);
        case spe_binary_op::SUB:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::SUB);
        case spe_binary_op::MUL:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::MUL);
        case spe_binary_op::MUL_ADD:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::MUL_ADD);
        case spe_binary_op::DIV:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::DIV);
        case spe_binary_op::POW:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::POW);
        case spe_binary_op::ModTrunc:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::ModTrunc);
        case spe_binary_op::PReLU:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::PReLU);
        case spe_binary_op::GegluErf:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::GegluErf);
        case spe_binary_op::GegluTanh:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::GegluTanh);
        case spe_binary_op::Swiglu:
            return SPE_NATIVE(ns, sk, spe_binary_2d, T, T, T, spe_binary_op::Swiglu);
        default:
            throw std::invalid_argument("unsupported floating binary 2D operation");
    }
}

template <class T> SpeSoftmaxFn NativeSoftmax(SpeKernelNs ns, SpeSoftmaxLayout layout) {
    if (ns.scope == SpeKernelScope::kSpeKernelExt) {
        return layout == SpeSoftmaxLayout::kNc ? SPE_NATIVE(ns, ske, spe_log_softmax_nc, T) :
                                                 SPE_NATIVE(ns, ske, spe_log_softmax_cn, T);
    }
    return layout == SpeSoftmaxLayout::kNc ? SPE_NATIVE(ns, sk, spe_softmax_nc, T) :
                                             SPE_NATIVE(ns, sk, spe_softmax_cn, T);
}

#undef SPE_NATIVE
}  // namespace

SpeUnary2DFn BindSpeFloatUnary2D(uint64_t arch, SpeKernelDType dtype, spe_unary_op op) {
    const auto ns = SelectSpeUnary2DNs(arch, DType(dtype), DType(dtype), static_cast<int>(op));
    switch (dtype) {
        case SpeKernelDType::kFloat32:
            return NativeUnary2D<float>(ns, op);
        case SpeKernelDType::kFloat16:
            return NativeUnary2D<_spe_fp16_>(ns, op);
        default:
            throw std::invalid_argument("floating unary kernels require FP16 or FP32");
    }
}

SpeBinary2DFn BindSpeFloatBinary2D(uint64_t arch, SpeKernelDType dtype, spe_binary_op op) {
    const auto ns = SelectSpeBinary2DNs(arch, DType(dtype), DType(dtype), DType(dtype), static_cast<int>(op));
    switch (dtype) {
        case SpeKernelDType::kFloat32:
            return NativeBinary2D<float>(ns, op);
        case SpeKernelDType::kFloat16:
            return NativeBinary2D<_spe_fp16_>(ns, op);
        default:
            throw std::invalid_argument("floating binary kernels require FP16 or FP32");
    }
}

SpeSoftmaxFn BindSpeSoftmax(uint64_t arch, SpeKernelDType dtype, SpeSoftmaxLayout layout, bool logarithmic) {
    const bool nc     = layout == SpeSoftmaxLayout::kNc;
    const auto select = logarithmic ? (nc ? SelectSpeLogSoftmaxNcNs : SelectSpeLogSoftmaxCnNs) :
                                      (nc ? SelectSpeSoftmaxNcNs : SelectSpeSoftmaxCnNs);
    const auto ns     = select(arch, DType(dtype));
    return dtype == SpeKernelDType::kFloat32 ? NativeSoftmax<float>(ns, layout) : NativeSoftmax<_spe_fp16_>(ns, layout);
}

// Check the explicit 2D instances before choosing an architecture.
bool SupportsSpeUnary2D(int in_dtype, int out_dtype, int op) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype, op);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Selu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Celu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Reciprocal)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::RSqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Neg)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Log)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Softplus)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Softsign)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sin)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Cos)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Tan)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sinh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Cosh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Floor)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Ceil)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Selu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Celu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Reciprocal)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::RSqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Neg)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Log)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Softplus)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Softsign)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sin)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Cos)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Tan)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sinh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Cosh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Floor)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Ceil)),
        std::make_tuple(DType(SpeKernelDType::kFloat64), DType(SpeKernelDType::kFloat64),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Expm1)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Expm1)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Log1p)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Log1p)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Round)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Round)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Mish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Mish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::ThresholdedRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::ThresholdedRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_unary_op::Shrink)),
    };
    return std::find(scalar_instances.begin(), scalar_instances.end(), requested) != scalar_instances.end();
}

SpeKernelNs SelectSpeUnary2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op) {
    const auto requested = std::make_tuple(in_dtype, out_dtype, op);
    if (!SupportsSpeUnary2D(in_dtype, out_dtype, op)) {
        throw std::invalid_argument("unsupported spe_unary_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Selu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Reciprocal)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::RSqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Neg)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Log)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sin)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Cos)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Selu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Reciprocal)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::RSqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Neg)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Log)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sin)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Cos)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kFloat64), DType(SpeKernelDType::kFloat64),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Softplus)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Softplus)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Expm1)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Expm1)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Log1p)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Log1p)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Floor)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Floor)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Ceil)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Ceil)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Softsign)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Softsign)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Celu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Celu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Tan)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Tan)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sinh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sinh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Cosh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Cosh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Round)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Round)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Mish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Mish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::ThresholdedRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::ThresholdedRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_unary_op::Sign)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_unary_op::Shrink)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_unary_op::Shrink)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv };
            }
        }
    }
    return Standard();
}

bool SupportsSpeBinary2D(int lhs_dtype, int rhs_dtype, int out_dtype, int op) {
    const auto                  requested        = std::make_tuple(lhs_dtype, rhs_dtype, out_dtype, op);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::GegluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::GegluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::Swiglu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::GegluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::GegluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::Swiglu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::ModTrunc)),
    };
    return std::find(scalar_instances.begin(), scalar_instances.end(), requested) != scalar_instances.end();
}

SpeKernelNs SelectSpeBinary2DNs(SpeKernelTarget arch, int lhs_dtype, int rhs_dtype, int out_dtype, int op) {
    const auto requested = std::make_tuple(lhs_dtype, rhs_dtype, out_dtype, op);
    if (!SupportsSpeBinary2D(lhs_dtype, rhs_dtype, out_dtype, op)) {
        throw std::invalid_argument("unsupported spe_binary_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::GegluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::GegluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::Swiglu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::GegluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::GegluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::Swiglu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_binary_op::ModFloor)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kInt16),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16), DType(SpeKernelDType::kUInt16),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32), DType(SpeKernelDType::kUInt32),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::ModTrunc)),
        std::make_tuple(DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64), DType(SpeKernelDType::kUInt64),
                        static_cast<int>(spe_binary_op::ModTrunc)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv };
            }
        }
    }
    return Standard();
}

namespace {
constexpr bool IsScalarCastDType(int dtype) {
    return dtype == DType(SpeKernelDType::kBool) || dtype == DType(SpeKernelDType::kInt8) ||
           dtype == DType(SpeKernelDType::kUInt8) || dtype == DType(SpeKernelDType::kInt16) ||
           dtype == DType(SpeKernelDType::kUInt16) || dtype == DType(SpeKernelDType::kInt32) ||
           dtype == DType(SpeKernelDType::kUInt32) || dtype == DType(SpeKernelDType::kInt64) ||
           dtype == DType(SpeKernelDType::kUInt64) || dtype == DType(SpeKernelDType::kFloat16) ||
           dtype == DType(SpeKernelDType::kFloat32) || dtype == DType(SpeKernelDType::kFloat64);
}

constexpr bool IsUnsignedIntegerKernelDType(int dtype) {
    return dtype == DType(SpeKernelDType::kUInt8) || dtype == DType(SpeKernelDType::kUInt16) ||
           dtype == DType(SpeKernelDType::kUInt32) || dtype == DType(SpeKernelDType::kUInt64);
}

constexpr bool IsIntegerKernelDType(int dtype) {
    return dtype == DType(SpeKernelDType::kInt8) || dtype == DType(SpeKernelDType::kUInt8) ||
           dtype == DType(SpeKernelDType::kInt16) || dtype == DType(SpeKernelDType::kUInt16) ||
           dtype == DType(SpeKernelDType::kInt32) || dtype == DType(SpeKernelDType::kUInt32) ||
           dtype == DType(SpeKernelDType::kInt64) || dtype == DType(SpeKernelDType::kUInt64);
}

constexpr bool IsNumericKernelDType(int dtype) {
    return IsIntegerKernelDType(dtype) || dtype == DType(SpeKernelDType::kFloat16) ||
           dtype == DType(SpeKernelDType::kFloat32) || dtype == DType(SpeKernelDType::kFloat64);
}
}  // namespace

// NC and CN differ only in the physical direction of N. Arg reductions
// return indices. Other reductions preserve the input dtype. Reject nonexistent scalar pairs
// before choosing the ISA, including on a target without RVV.
namespace {
SpeKernelNs SelectNumericReduction(SpeKernelTarget target, int input, int output, int op) {
    const auto kind     = static_cast<spe_reduce_op>(op);
    const bool floating = input == DType(SpeKernelDType::kFloat16) || input == DType(SpeKernelDType::kFloat32);
    if (kind == spe_reduce_op::ArgMax || kind == spe_reduce_op::ArgMin) {
        if ((!floating && input != DType(SpeKernelDType::kInt8)) || output != DType(SpeKernelDType::kInt64)) {
            throw std::invalid_argument("Arg reduction requires F16/F32/I8 to I64");
        }
        return Standard(HasRvv(target) ? SpeKernelArch::kRvv : SpeKernelArch::kScalar);
    }
    if (kind == spe_reduce_op::ReduceL2 || kind == spe_reduce_op::ReduceMinMax) {
        if (!floating) {
            throw std::invalid_argument("L2 and MinMax require F16 or F32");
        }
    } else if (kind != spe_reduce_op::ReduceSum && kind != spe_reduce_op::ReduceMean &&
               kind != spe_reduce_op::ReduceMin && kind != spe_reduce_op::ReduceMax) {
        throw std::invalid_argument("unsupported numeric reduction op");
    }
    if (input != output || !IsNumericKernelDType(input)) {
        throw std::invalid_argument("reduction requires matching numeric input and output types");
    }
    return { SpeKernelScope::kSpeKernel, HasRvv(target) ? SpeKernelArch::kRvv : SpeKernelArch::kScalar };
}

SpeKernelNs SelectQuantizedReduction(SpeKernelTarget target, int input, int output, int op) {
    const auto kind = static_cast<spe_reduce_op>(op);
    if (kind != spe_reduce_op::ReduceMean && kind != spe_reduce_op::ReduceSum) {
        throw std::invalid_argument("unsupported quantized reduction op");
    }
    const bool real_average = kind == spe_reduce_op::ReduceMean &&
                              (output == DType(SpeKernelDType::kFloat16) || output == DType(SpeKernelDType::kFloat32));
    if (input != DType(SpeKernelDType::kInt8) || (output != DType(SpeKernelDType::kInt8) && !real_average)) {
        throw std::invalid_argument("unsupported quantized reduction input/output types");
    }
    return { SpeKernelScope::kSpeKernel, HasRvv(target) ? SpeKernelArch::kRvv : SpeKernelArch::kScalar };
}
}  // namespace

SpeKernelNs SelectSpeReduceNcNs(SpeKernelTarget target, int input, int output, int op) {
    return SelectNumericReduction(target, input, output, op);
}

SpeKernelNs SelectSpeReduceCnNs(SpeKernelTarget target, int input, int output, int op) {
    return SelectNumericReduction(target, input, output, op);
}

SpeKernelNs SelectSpeReduceQuantizeNcNs(SpeKernelTarget target, int input, int output, int op) {
    return SelectQuantizedReduction(target, input, output, op);
}

SpeKernelNs SelectSpeReduceQuantizeCnNs(SpeKernelTarget target, int input, int output, int op) {
    return SelectQuantizedReduction(target, input, output, op);
}

SpeKernelNs SelectSpeCast2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    if (!IsScalarCastDType(in_dtype) || !IsScalarCastDType(out_dtype)) {
        throw std::invalid_argument("unsupported spe_cast_2d instance");
    }
    if (HasRvv(arch)) {
        return { SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv };
    }
    return Standard();
}

SpeKernelNs SelectSpeClip2DNs(SpeKernelTarget arch, int dtype) {
    if (!IsNumericKernelDType(dtype)) {
        throw std::invalid_argument("unsupported spe_clip_2d instance");
    }
    if (HasRvv(arch)) {
        return { SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv };
    }
    return Standard();
}

SpeKernelNs SelectSpeLogicalUnary2DNs(SpeKernelTarget arch, int op) {
    using mlir::speir::spekernel_ext::spe_logical_op;
    if (op != static_cast<int>(spe_logical_op::Not)) {
        throw std::invalid_argument("unsupported spe_logical_unary_2d instance");
    }
    if (HasRvv(arch)) {
        return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
    }
    return Extension();
}

SpeKernelNs SelectSpeLogicalBinary2DNs(SpeKernelTarget arch, int op) {
    using mlir::speir::spekernel_ext::spe_logical_op;
    if (op != static_cast<int>(spe_logical_op::And) && op != static_cast<int>(spe_logical_op::Or) &&
        op != static_cast<int>(spe_logical_op::Xor)) {
        throw std::invalid_argument("unsupported spe_logical_binary_2d instance");
    }
    if (HasRvv(arch)) {
        return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
    }
    return Extension();
}

SpeKernelNs SelectSpeBitwiseUnary2DNs(SpeKernelTarget arch, int dtype, int op) {
    using mlir::speir::spekernel_ext::spe_bitwise_op;
    if (!IsIntegerKernelDType(dtype) || op != static_cast<int>(spe_bitwise_op::Not)) {
        throw std::invalid_argument("unsupported spe_bitwise_unary_2d instance");
    }
    if (HasRvv(arch)) {
        return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
    }
    return Extension();
}

SpeKernelNs SelectSpeBitwiseBinary2DNs(SpeKernelTarget arch, int dtype, int op) {
    using mlir::speir::spekernel_ext::spe_bitwise_op;
    const bool is_logic = op == static_cast<int>(spe_bitwise_op::And) || op == static_cast<int>(spe_bitwise_op::Or) ||
                          op == static_cast<int>(spe_bitwise_op::Xor);
    const bool is_shift =
        op == static_cast<int>(spe_bitwise_op::ShiftLeft) || op == static_cast<int>(spe_bitwise_op::ShiftRight);
    if ((is_logic && !IsIntegerKernelDType(dtype)) || (is_shift && !IsUnsignedIntegerKernelDType(dtype)) ||
        (!is_logic && !is_shift)) {
        throw std::invalid_argument("unsupported spe_bitwise_binary_2d instance");
    }
    if (HasRvv(arch)) {
        return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
    }
    return Extension();
}

bool SupportsSpeNary2D(int dtype, int op) {
    const auto kind     = static_cast<spe_nary_op>(op);
    const bool is_float = dtype == DType(SpeKernelDType::kFloat32) || dtype == DType(SpeKernelDType::kFloat16);
    if (kind == spe_nary_op::Sum || kind == spe_nary_op::Mean) {
        return is_float;
    }
    if (kind == spe_nary_op::Max || kind == spe_nary_op::Min) {
        return is_float || IsIntegerKernelDType(dtype);
    }
    return false;
}

SpeKernelNs SelectSpeNary2DNs(SpeKernelTarget arch, int dtype, int op) {
    if (!SupportsSpeNary2D(dtype, op)) {
        throw std::invalid_argument("unsupported spe_nary_2d instance");
    }
    if (HasRvv(arch)) {
        return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
    }
    return Extension();
}

SpeKernelNs SelectSpeUnary2DQuantizeNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype, op);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported spe_unary_2d_quantize instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv };
            }
        }
    }
    return Standard();
}

bool SupportsSpeBinary2DQuantize(int lhs_dtype, int rhs_dtype, int out_dtype, int op) {
    const auto                  requested        = std::make_tuple(lhs_dtype, rhs_dtype, out_dtype, op);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::MUL)),
    };
    return std::find(scalar_instances.begin(), scalar_instances.end(), requested) != scalar_instances.end();
}

SpeKernelNs SelectSpeBinary2DQuantizeNs(SpeKernelTarget arch, int lhs_dtype, int rhs_dtype, int out_dtype, int op) {
    const auto requested = std::make_tuple(lhs_dtype, rhs_dtype, out_dtype, op);
    if (!SupportsSpeBinary2DQuantize(lhs_dtype, rhs_dtype, out_dtype, op)) {
        throw std::invalid_argument("unsupported spe_binary_2d_quantize instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::MUL)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv };
            }
        }
    }
    return Standard();
}

SpeKernelNs SelectSpeQuantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int division_dtype) {
    const bool real =
        division_dtype == DType(SpeKernelDType::kFloat32) || division_dtype == DType(SpeKernelDType::kFloat16);
    if (!real || (out_dtype != DType(SpeKernelDType::kInt8) && out_dtype != DType(SpeKernelDType::kUInt8))) {
        throw std::invalid_argument("unsupported spe_quantize_2d division instance");
    }
    return SelectSpeQuantize2DNs(arch, in_dtype, out_dtype);
}

bool SupportsSpeQuantize2D(int in_dtype, int out_dtype) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt16)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt8)),
    };
    return std::find(scalar_instances.begin(), scalar_instances.end(), requested) != scalar_instances.end();
}

SpeKernelNs SelectSpeQuantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    const auto requested = std::make_tuple(in_dtype, out_dtype);
    if (!SupportsSpeQuantize2D(in_dtype, out_dtype)) {
        throw std::invalid_argument("unsupported spe_quantize_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt16)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt8)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv };
            }
        }
    }
    return Standard();
}

SpeKernelNs SelectSpeDequantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    const auto                  requested = std::make_tuple(in_dtype, out_dtype);
    static constexpr std::array instances = {
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat16)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat16)),
    };
    if (std::find(instances.begin(), instances.end(), requested) == instances.end()) {
        throw std::invalid_argument("unsupported spe_dequantize_2d instance");
    }
    return Standard(HasRvv(arch) ? SpeKernelArch::kRvv : SpeKernelArch::kScalar);
}

SpeKernelNs SelectSpeRequantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported spe_requantize_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv };
            }
        }
    }
    return Standard();
}

namespace {
void RetainPointwise2DKernels() {
#define RETAIN_EXT_NARY_SCALAR(T, OP) \
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_nary_2d<T, spe_nary_op::OP>>();
    RETAIN_EXT_NARY_SCALAR(float, Sum)
    RETAIN_EXT_NARY_SCALAR(_spe_fp16_, Sum)
    RETAIN_EXT_NARY_SCALAR(float, Mean)
    RETAIN_EXT_NARY_SCALAR(_spe_fp16_, Mean)
#define RETAIN_EXT_NARY_EXTREMA_SCALAR(T) \
    RETAIN_EXT_NARY_SCALAR(T, Max)        \
    RETAIN_EXT_NARY_SCALAR(T, Min)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(float)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(_spe_fp16_)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(int8_t)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(uint8_t)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(int16_t)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(uint16_t)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(int32_t)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(uint32_t)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(int64_t)
    RETAIN_EXT_NARY_EXTREMA_SCALAR(uint64_t)
#undef RETAIN_EXT_NARY_EXTREMA_SCALAR
#undef RETAIN_EXT_NARY_SCALAR

    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_logical_unary_2d<mlir::speir::spekernel_ext::spe_logical_op::Not>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_logical_binary_2d<mlir::speir::spekernel_ext::spe_logical_op::And>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_logical_binary_2d<mlir::speir::spekernel_ext::spe_logical_op::Or>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_logical_binary_2d<mlir::speir::spekernel_ext::spe_logical_op::Xor>>();

#define RETAIN_EXT_BITWISE_SCALAR(T)                                         \
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_bitwise_unary_2d<  \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::Not>>();              \
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_bitwise_binary_2d< \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::And>>();              \
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_bitwise_binary_2d< \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::Or>>();               \
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_bitwise_binary_2d< \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::Xor>>();
    RETAIN_EXT_BITWISE_SCALAR(int8_t)
    RETAIN_EXT_BITWISE_SCALAR(uint8_t)
    RETAIN_EXT_BITWISE_SCALAR(int16_t)
    RETAIN_EXT_BITWISE_SCALAR(uint16_t)
    RETAIN_EXT_BITWISE_SCALAR(int32_t)
    RETAIN_EXT_BITWISE_SCALAR(uint32_t)
    RETAIN_EXT_BITWISE_SCALAR(int64_t)
    RETAIN_EXT_BITWISE_SCALAR(uint64_t)
#undef RETAIN_EXT_BITWISE_SCALAR
#define RETAIN_EXT_BITSHIFT_SCALAR(T)                                        \
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_bitwise_binary_2d< \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::ShiftLeft>>();        \
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_bitwise_binary_2d< \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::ShiftRight>>();
    RETAIN_EXT_BITSHIFT_SCALAR(uint8_t)
    RETAIN_EXT_BITSHIFT_SCALAR(uint16_t)
    RETAIN_EXT_BITSHIFT_SCALAR(uint32_t)
    RETAIN_EXT_BITSHIFT_SCALAR(uint64_t)
#undef RETAIN_EXT_BITSHIFT_SCALAR
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
#define RETAIN_EXT_NARY_RVV(T, OP) RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_nary_2d<T, spe_nary_op::OP>>();
    RETAIN_EXT_NARY_RVV(float, Sum)
    RETAIN_EXT_NARY_RVV(_spe_fp16_, Sum)
    RETAIN_EXT_NARY_RVV(float, Mean)
    RETAIN_EXT_NARY_RVV(_spe_fp16_, Mean)
#define RETAIN_EXT_NARY_EXTREMA_RVV(T) \
    RETAIN_EXT_NARY_RVV(T, Max)        \
    RETAIN_EXT_NARY_RVV(T, Min)
    RETAIN_EXT_NARY_EXTREMA_RVV(float)
    RETAIN_EXT_NARY_EXTREMA_RVV(_spe_fp16_)
    RETAIN_EXT_NARY_EXTREMA_RVV(int8_t)
    RETAIN_EXT_NARY_EXTREMA_RVV(uint8_t)
    RETAIN_EXT_NARY_EXTREMA_RVV(int16_t)
    RETAIN_EXT_NARY_EXTREMA_RVV(uint16_t)
    RETAIN_EXT_NARY_EXTREMA_RVV(int32_t)
    RETAIN_EXT_NARY_EXTREMA_RVV(uint32_t)
    RETAIN_EXT_NARY_EXTREMA_RVV(int64_t)
    RETAIN_EXT_NARY_EXTREMA_RVV(uint64_t)
#undef RETAIN_EXT_NARY_EXTREMA_RVV
#undef RETAIN_EXT_NARY_RVV

    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_logical_unary_2d<mlir::speir::spekernel_ext::spe_logical_op::Not>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_logical_binary_2d<mlir::speir::spekernel_ext::spe_logical_op::And>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_logical_binary_2d<mlir::speir::spekernel_ext::spe_logical_op::Or>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_logical_binary_2d<mlir::speir::spekernel_ext::spe_logical_op::Xor>>();

#define RETAIN_EXT_BITWISE_RVV(T)                                                                                      \
    RetainKernel<                                                                                                      \
        &mlir::speir::spekernel_ext::rvv::spe_bitwise_unary_2d<T, mlir::speir::spekernel_ext::spe_bitwise_op::Not>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_bitwise_binary_2d<                                              \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::And>>();                                                        \
    RetainKernel<                                                                                                      \
        &mlir::speir::spekernel_ext::rvv::spe_bitwise_binary_2d<T, mlir::speir::spekernel_ext::spe_bitwise_op::Or>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_bitwise_binary_2d<                                              \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::Xor>>();
    RETAIN_EXT_BITWISE_RVV(int8_t)
    RETAIN_EXT_BITWISE_RVV(uint8_t)
    RETAIN_EXT_BITWISE_RVV(int16_t)
    RETAIN_EXT_BITWISE_RVV(uint16_t)
    RETAIN_EXT_BITWISE_RVV(int32_t)
    RETAIN_EXT_BITWISE_RVV(uint32_t)
    RETAIN_EXT_BITWISE_RVV(int64_t)
    RETAIN_EXT_BITWISE_RVV(uint64_t)
#undef RETAIN_EXT_BITWISE_RVV
#define RETAIN_EXT_BITSHIFT_RVV(T)                                        \
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_bitwise_binary_2d< \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::ShiftLeft>>();     \
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_bitwise_binary_2d< \
        T, mlir::speir::spekernel_ext::spe_bitwise_op::ShiftRight>>();
    RETAIN_EXT_BITSHIFT_RVV(uint8_t)
    RETAIN_EXT_BITSHIFT_RVV(uint16_t)
    RETAIN_EXT_BITSHIFT_RVV(uint32_t)
    RETAIN_EXT_BITSHIFT_RVV(uint64_t)
#undef RETAIN_EXT_BITSHIFT_RVV
#endif
}

void RetainDenseKChunkKernels();
}  // namespace

void InitSpeKernelContext() {
    RetainPointwise2DKernels();
    RetainScalarKernels();
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    RetainRvvKernels();
    RetainRvvExtensionKernels();
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
    RetainIme2Kernels();
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
    RetainIme1Kernels();
#endif
    RetainDenseKChunkKernels();
}

SpeKernelNs SelectSpeColScaleNs(SpeKernelTarget, int in_dtype, int out_dtype) {
    if (in_dtype != DType(SpeKernelDType::kFloat32) || out_dtype != in_dtype) {
        throw std::invalid_argument("col_scale requires f32 input and output scales");
    }
    return Extension();
}

SpeKernelNs SelectSpeColsumColscaleHpNs(SpeKernelTarget, int in_dtype, int out_dtype) {
    if (in_dtype != DType(SpeKernelDType::kInt8) || out_dtype != DType(SpeKernelDType::kFloat16)) {
        throw std::invalid_argument("colsum_colscale_hp requires int8 weights and fp16 parameters");
    }
    return Extension();
}

SpeKernelNs SelectSpeColsumNs(SpeKernelTarget, int dtype) {
    if (dtype != DType(SpeKernelDType::kInt8)) {
        throw std::invalid_argument("colsum requires int8 weights");
    }
    return Extension();
}

SpeKernelNs SelectSpePool2dAvgQuantizeNcV2Ns(SpeKernelTarget arch,
                                             int             dtype,
                                             int             nb,
                                             int             kh,
                                             int             kw,
                                             int             sh,
                                             int             sw,
                                             int             dh,
                                             int             dw,
                                             uint64_t        epilogue) {
    if (dtype != DType(SpeKernelDType::kInt8) ||
        !SupportsSpePool2dNcV2(true, dtype, nb, kh, kw, sh, sw, dh, dw, epilogue)) {
        throw std::invalid_argument("unsupported quantized average-pool geometry");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpeIm2colPack2dNs(SpeKernelTarget arch,
                                    int             bytes,
                                    int             mb,
                                    int             nb,
                                    int             kh,
                                    int             kw,
                                    int             sh,
                                    int             sw,
                                    int             dh,
                                    int             dw) {
    if (bytes != 1 || sh != 2 || sw != 2 || dh != 1 || dw != 1) {
        throw std::invalid_argument("unsupported fused im2col-pack blocking or geometry");
    }
    if (mb == 8 && nb == 8 && ((kh == 3 && kw == 4) || (kh == 6 && kw == 6) || (kh == 7 && kw == 8))) {
        if (kh == 3 || kh == 6) {
            static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
            return SelectKernelArtifact(arch, artifacts);
        }
        // The existing 7x8 implementation is restricted to VLEN256.
        static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 32) };
        return SelectKernelArtifact(arch, artifacts);
    }
    if ((mb != 16 && mb != 32) || nb != 16 || !((kh == 3 && kw == 4) || ((kh == 6 || kh == 7) && kw == 8))) {
        throw std::invalid_argument("unsupported fused im2col-pack kernel shape");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kIme2, 128) };
    return SelectKernelArtifact(arch, artifacts);
}

namespace {
bool SupportsSpeMmt4dQuantize(int lhs, int rhs, int out, int mb, int nb, int kb, uint64_t epilogue) {
    if (lhs != DType(SpeKernelDType::kInt8) || rhs != lhs) {
        return false;
    }
    const bool narrow   = mb == 8 && nb == 16 && kb == 8;
    const bool wide     = nb == 32 && kb == 16;
    const bool ordinary = narrow || (wide && mb == 16);
    const bool hp       = narrow || (wide && mb == 32);
    if (out == DType(SpeKernelDType::kInt32)) {
        return ordinary && epilogue == EPILOGUE_TYPE_NONE;
    }
    if (out == lhs) {
        return (ordinary && epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) ||
               (hp && epilogue == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    }
    return (out == DType(SpeKernelDType::kFloat16) || out == DType(SpeKernelDType::kFloat32)) &&
           ((ordinary && epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) ||
            (hp && epilogue == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT));
}

template <typename L, typename R, typename O, int MB, int NB, int KB>
std::type_index Mmt4dOperandsType(bool perm_inner) {
    using mlir::speir::ConstPackedPtr;
    using mlir::speir::PackedPtr;
    using mlir::speir::Tile2D;
    using mlir::speir::Tile2D_T;
    using mlir::speir::spekernel::spe_mmt4d_operands_t;
    if (perm_inner) {
        return typeid(spe_mmt4d_operands_t<ConstPackedPtr<L, Tile2D<MB, KB>>, ConstPackedPtr<R, Tile2D_T<NB, KB>>,
                                           PackedPtr<O, Tile2D<1, 1>>>);
    }
    return typeid(spe_mmt4d_operands_t<ConstPackedPtr<L, Tile2D<MB, KB>>, ConstPackedPtr<R, Tile2D<NB, KB>>,
                                       PackedPtr<O, Tile2D<1, 1>>>);
}

template <int MB, int NB, int KB> std::type_index Mmt4dBlockOperandsType(int dtype, int out, bool perm_inner) {
    if (dtype == DType(SpeKernelDType::kInt8) && !perm_inner) {
        if (out == DType(SpeKernelDType::kInt8)) {
            return Mmt4dOperandsType<int8_t, int8_t, int8_t, MB, NB, KB>(false);
        }
        if (out == DType(SpeKernelDType::kInt32)) {
            return Mmt4dOperandsType<int8_t, int8_t, int32_t, MB, NB, KB>(false);
        }
        if (out == DType(SpeKernelDType::kFloat16)) {
            return Mmt4dOperandsType<int8_t, int8_t, _spe_fp16_, MB, NB, KB>(false);
        }
        if (out == DType(SpeKernelDType::kFloat32)) {
            return Mmt4dOperandsType<int8_t, int8_t, float, MB, NB, KB>(false);
        }
    }
    if (out == dtype) {
        if (dtype == DType(SpeKernelDType::kFloat16)) {
            return Mmt4dOperandsType<_spe_fp16_, _spe_fp16_, _spe_fp16_, MB, NB, KB>(perm_inner);
        }
        if (dtype == DType(SpeKernelDType::kFloat32)) {
            return Mmt4dOperandsType<float, float, float, MB, NB, KB>(perm_inner);
        }
    }
    return typeid(void);
}

std::type_index Mmt4dOperandsTypeIndex(int dtype, int out, int mb, int nb, int kb, bool perm_inner) {
    static constexpr struct {
        int                                         mb, nb, kb;
        decltype(&Mmt4dBlockOperandsType<8, 16, 8>) fn;
    } kBlocks[] = {
        { 4,  16, 8,  Mmt4dBlockOperandsType<4,  16, 8>  },
        { 8,  8,  8,  Mmt4dBlockOperandsType<8,  8,  8>  },
        { 8,  16, 8,  Mmt4dBlockOperandsType<8,  16, 8>  },
        { 8,  32, 8,  Mmt4dBlockOperandsType<8,  32, 8>  },
        { 16, 8,  8,  Mmt4dBlockOperandsType<16, 8,  8>  },
        { 16, 32, 8,  Mmt4dBlockOperandsType<16, 32, 8>  },
        { 16, 32, 16, Mmt4dBlockOperandsType<16, 32, 16> },
        { 32, 32, 16, Mmt4dBlockOperandsType<32, 32, 16> },
    };

    for (const auto & block : kBlocks) {
        if (block.mb == mb && block.nb == nb && block.kb == kb) {
            return block.fn(dtype, out, perm_inner);
        }
    }
    return typeid(void);
}
}  // namespace

SpeKernelNs
SelectSpeMmt4dQuantizeNs(SpeKernelTarget arch, int lhs, int rhs, int out, int mb, int nb, int kb, uint64_t epilogue) {
    if (!SupportsSpeMmt4dQuantize(lhs, rhs, out, mb, nb, kb, epilogue)) {
        throw std::invalid_argument("unsupported quantized MMT4D artifact");
    }
    if (nb == 16) {
        static constexpr std::array artifacts = { Artifact(SpeKernelArch::kIme1, 32) };
        return SelectKernelArtifact(arch, artifacts);
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kIme2, 128) };
    return SelectKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpeMmt4dAddNs(SpeKernelTarget arch,
                                int             lhs_dtype,
                                int             rhs_dtype,
                                int             out_dtype,
                                int             mb,
                                int             nb,
                                int             kb,
                                bool            perm_inner,
                                uint64_t        epilogue_type) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, false, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 16, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 128, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 32, 8, true, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
    };
    return SelectKernelArtifact(arch, kArtifacts, lhs_dtype, rhs_dtype, out_dtype, mb, nb, kb, perm_inner,
                                epilogue_type);
}

SpeKernelNs SelectSpeMmt4dAddQuantizeNs(SpeKernelTarget arch,
                                        int             lhs,
                                        int             rhs,
                                        int             out,
                                        int             mb,
                                        int             nb,
                                        int             kb,
                                        uint64_t        epilogue) {
    // The residual has the output dtype. Add shares all quantized matrix
    // tuples except the bare INT32 accumulator.
    if (out == DType(SpeKernelDType::kInt32)) {
        throw std::invalid_argument("unsupported quantized MMT4D add artifact");
    }
    return SelectSpeMmt4dQuantizeNs(arch, lhs, rhs, out, mb, nb, kb, epilogue);
}

bool SupportsSpeMmt4d(SpeKernelTarget target,
                      int             dtype,
                      int             out,
                      int             mb,
                      int             nb,
                      int             kb,
                      bool            perm_inner,
                      uint64_t        epilogue) {
    // The device inventory selects accelerated tuples even when compiling on
    // an x86 host. Only a scalar fallback needs the actual scalar factory.
    if (dtype == DType(SpeKernelDType::kInt8)) {
        if (perm_inner || !SupportsSpeMmt4dQuantize(dtype, dtype, out, mb, nb, kb, epilogue)) {
            return false;
        }
        if (SelectSpeMmt4dQuantizeNs(target, dtype, dtype, out, mb, nb, kb, epilogue).arch != SpeKernelArch::kScalar) {
            return true;
        }
        const auto operands = Mmt4dOperandsTypeIndex(dtype, out, mb, nb, kb, false);
        return operands != typeid(void) &&
               scalar_kernels::get_spe_mmt4d_quantize_function_v2(0, operands, epilogue) != nullptr;
    }
    if (out != dtype || (dtype != DType(SpeKernelDType::kFloat16) && dtype != DType(SpeKernelDType::kFloat32))) {
        return false;
    }
    if (SelectSpeMmt4dNs(target, dtype, dtype, out, mb, nb, kb, perm_inner, epilogue).arch != SpeKernelArch::kScalar) {
        return true;
    }
    const auto operands = Mmt4dOperandsTypeIndex(dtype, out, mb, nb, kb, perm_inner);
    return operands != typeid(void) && scalar_kernels::get_spe_mmt4d_function_v2(0, operands, epilogue) != nullptr;
}

bool SupportsSpeMmt4dAdd(SpeKernelTarget target,
                         int             dtype,
                         int             out,
                         int             mb,
                         int             nb,
                         int             kb,
                         bool            perm_inner,
                         uint64_t        epilogue) {
    if (dtype == DType(SpeKernelDType::kInt8)) {
        if (perm_inner || out == DType(SpeKernelDType::kInt32) ||
            !SupportsSpeMmt4dQuantize(dtype, dtype, out, mb, nb, kb, epilogue)) {
            return false;
        }
        if (SelectSpeMmt4dAddQuantizeNs(target, dtype, dtype, out, mb, nb, kb, epilogue).arch !=
            SpeKernelArch::kScalar) {
            return true;
        }
        const auto operands = Mmt4dOperandsTypeIndex(dtype, out, mb, nb, kb, false);
        return operands != typeid(void) &&
               scalar_kernels::get_spe_mmt4d_add_quantize_function_v2(0, operands, epilogue) != nullptr;
    }
    if (out != dtype || (dtype != DType(SpeKernelDType::kFloat16) && dtype != DType(SpeKernelDType::kFloat32))) {
        return false;
    }
    if (SelectSpeMmt4dAddNs(target, dtype, dtype, out, mb, nb, kb, perm_inner, epilogue).arch !=
        SpeKernelArch::kScalar) {
        return true;
    }
    const auto operands = Mmt4dOperandsTypeIndex(dtype, out, mb, nb, kb, perm_inner);
    return operands != typeid(void) && scalar_kernels::get_spe_mmt4d_add_function_v2(0, operands, epilogue) != nullptr;
}

bool SupportsSpeDirectConv2d(SpeKernelTarget target,
                             int             dtype,
                             int             out_dtype,
                             int             mb,
                             int             nb,
                             int             kb,
                             int             kh,
                             int             kw,
                             int             sh,
                             int             sw,
                             uint64_t        epilogue) {
    if (dtype == DType(SpeKernelDType::kFloat16) && out_dtype == dtype) {
        return scalar_kernels::get_spe_direct_conv2d_function_v2(
                   0, Mmt4dOperandsTypeIndex(dtype, out_dtype, mb, nb, kb, false), 1, { kh, kw }, { sh, sw }, { 1, 1 },
                   epilogue) != nullptr;
    }
    const bool requant =
        out_dtype == DType(SpeKernelDType::kInt8) && epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
    const bool dequant =
        (out_dtype == DType(SpeKernelDType::kFloat32) || out_dtype == DType(SpeKernelDType::kFloat16)) &&
        epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    const bool width = kw == 3 || kw == 5 || kw == 7 || kw == 11;
    const bool fixed =
        (kh == 1 && width && sh == 1 && sw == 1) ||
        (kh == kw && sh == sw && ((kw == 3 && (sw == 1 || sw == 2)) || (kw == 5 && sw == 1) || (kw == 7 && sw == 2)));
    const bool k1 = mb == 8 && nb == 16 && kb == 8;
    const bool k3 = mb == 16 && nb == 32 && kb == 16;
    if (dtype != DType(SpeKernelDType::kInt8) || (!k1 && !k3) || !fixed || !(requant || dequant)) {
        return false;
    }
    if ((k1 && SupportsKernelArch(target, SpeKernelArch::kIme1, 32)) ||
        (k3 && SupportsKernelArch(target, SpeKernelArch::kIme2, 128))) {
        return true;
    }
    return scalar_kernels::get_spe_direct_conv2d_quantize_function_v2(
               0, Mmt4dOperandsTypeIndex(dtype, out_dtype, mb, nb, kb, false), 1, { kh, kw }, { sh, sw }, { 1, 1 },
               epilogue) != nullptr;
}

SpeKernelNs SelectSpeDirectConv2dQuantizeNs(SpeKernelTarget arch,
                                            int             dtype,
                                            int             out_dtype,
                                            int             mb,
                                            int             nb,
                                            int             kb,
                                            int             kh,
                                            int             kw,
                                            int             sh,
                                            int             sw,
                                            int             epilogue) {
    if (dtype != DType(SpeKernelDType::kInt8) ||
        !SupportsSpeDirectConv2d(arch, dtype, out_dtype, mb, nb, kb, kh, kw, sh, sw, epilogue)) {
        throw std::invalid_argument("unregistered quantized DirectConv tuple");
    }
    if (nb == 16 && SupportsKernelArch(arch, SpeKernelArch::kIme1, 32)) {
        return Standard(SpeKernelArch::kIme1);
    }
    if (nb == 32 && SupportsKernelArch(arch, SpeKernelArch::kIme2, 128)) {
        return Standard(SpeKernelArch::kIme2);
    }
    return Standard();
}

std::string SpeKernelArtifactsCaps() {
    std::string caps;
    auto        append = [&caps](const char * name) {
        if (!caps.empty()) {
            caps += ",";
        }
        caps += name;
    };
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    append("rvv");
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
    append("ime1");
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
    append("ime2");
#endif
    if (caps.empty()) {
        caps = "scalar";
    }
    return caps;
}

namespace {

using mlir::speir::C;
using mlir::speir::ConstPackedPtr;
using mlir::speir::PackedPtr;
using mlir::speir::R;
using mlir::speir::Tile2D;
using mlir::speir::Tile2D_T;
using mlir::speir::TileLayout;

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
#define KCHUNK_IME2_FN(expr) (expr)
#else
#define KCHUNK_IME2_FN(expr) nullptr
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
#define KCHUNK_IME1_FN(expr) (expr)
#else
#define KCHUNK_IME1_FN(expr) nullptr
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
#define KCHUNK_RVV_FN(expr) (expr)
#else
#define KCHUNK_RVV_FN(expr) nullptr
#endif

struct Mmt4dKChunkAccEntry {
    SpeKernelArch                arch;
    size_t                       vector_info;
    int                          dtype;
    int                          mb, nb, kb;
    bool                         perm_inner;
    std::type_index              operands;
    std::type_index              acc_type;
    int64_t                      acc_tile_bytes;
    ske::spe_mmt4d_kchunk_acc_fn fn;
};

template <typename T, size_t MB, size_t NB, size_t KB, bool PermInner, typename AccTile>
Mmt4dKChunkAccEntry MakeMmt4dKChunkAccEntry(SpeKernelArch                arch,
                                            size_t                       vector_info,
                                            int                          dtype,
                                            ske::spe_mmt4d_kchunk_acc_fn fn) {
    using LhsT = ConstPackedPtr<T, Tile2D<MB, KB>>;
    using RhsT = ConstPackedPtr<T, std::conditional_t<PermInner, Tile2D_T<NB, KB>, Tile2D<NB, KB>>>;
    using AccE = std::conditional_t<std::is_same_v<T, int8_t>, int32_t, float>;
    using AccT = PackedPtr<AccE, AccTile>;
    return {
        arch,
        vector_info,
        dtype,
        static_cast<int>(MB),
        static_cast<int>(NB),
        static_cast<int>(KB),
        PermInner,
        typeid(std::tuple<LhsT, RhsT>),
        typeid(ConstPackedPtr<AccE, AccTile>),
        static_cast<int64_t>(AccT::tile_bytes),
        fn,
    };
}

const std::vector<Mmt4dKChunkAccEntry> & Mmt4dKChunkAccTable() {
    using Ime2AccTile                                    = TileLayout<R<2>, C<4>, R<8>, C<8>>;
    using Ime1AccTile                                    = TileLayout<R<2>, C<4>, R<4>, C<4>>;
    static const std::vector<Mmt4dKChunkAccEntry> kTable = {
        MakeMmt4dKChunkAccEntry<_spe_fp16_, 16, 32, 8, false, Ime2AccTile>(
            SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16),
            KCHUNK_IME2_FN((&ske::spe_mmt4d_kchunk_acc_entry<
                            ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                            PackedPtr<float, Ime2AccTile>,
                            sk::ime2::spe_mmt4d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                                           ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                                           PackedPtr<float, Ime2AccTile>>>) )),
        MakeMmt4dKChunkAccEntry<int8_t, 16, 32, 16, false, Ime2AccTile>(
            SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kInt8),
            KCHUNK_IME2_FN((&ske::spe_mmt4d_kchunk_acc_entry<
                            ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                            PackedPtr<int32_t, Ime2AccTile>,
                            sk::ime2::spe_mmt4d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                           ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                           PackedPtr<int32_t, Ime2AccTile>>>) )),
        MakeMmt4dKChunkAccEntry<int8_t, 8, 16, 8, false, Ime1AccTile>(
            SpeKernelArch::kIme1, 32, DType(SpeKernelDType::kInt8),
            KCHUNK_IME1_FN((
                &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                 ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int32_t, Ime1AccTile>,
                                                 sk::ime1::spe_mmt4d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                                                ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                                                PackedPtr<int32_t, Ime1AccTile>>>) )),
        MakeMmt4dKChunkAccEntry<float, 4, 16, 8, true, Tile2D<4, 16>>(
            SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32),
            KCHUNK_RVV_FN((&ske::spe_mmt4d_kchunk_acc_entry<
                           ConstPackedPtr<float, Tile2D<4, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                           PackedPtr<float, Tile2D<4, 16>>,
                           sk::rvv::spe_mmt4d_kchunk_acc<ConstPackedPtr<float, Tile2D<4, 8>>,
                                                         ConstPackedPtr<float, Tile2D_T<16, 8>>,
                                                         PackedPtr<float, Tile2D<4, 16>>>>) )),
        MakeMmt4dKChunkAccEntry<float, 8, 16, 8, true, Tile2D<8, 16>>(
            SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32),
            KCHUNK_RVV_FN((&ske::spe_mmt4d_kchunk_acc_entry<
                           ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<16, 8>>,
                           PackedPtr<float, Tile2D<8, 16>>,
                           sk::rvv::spe_mmt4d_kchunk_acc<ConstPackedPtr<float, Tile2D<8, 8>>,
                                                         ConstPackedPtr<float, Tile2D_T<16, 8>>,
                                                         PackedPtr<float, Tile2D<8, 16>>>>) )),
        MakeMmt4dKChunkAccEntry<float, 8, 32, 8, true, Tile2D<8, 32>>(
            SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32),
            KCHUNK_RVV_FN((&ske::spe_mmt4d_kchunk_acc_entry<
                           ConstPackedPtr<float, Tile2D<8, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                           PackedPtr<float, Tile2D<8, 32>>,
                           sk::rvv::spe_mmt4d_kchunk_acc<ConstPackedPtr<float, Tile2D<8, 8>>,
                                                         ConstPackedPtr<float, Tile2D_T<32, 8>>,
                                                         PackedPtr<float, Tile2D<8, 32>>>>) )),
        MakeMmt4dKChunkAccEntry<_spe_fp16_, 4, 16, 8, true, Tile2D<4, 16>>(
            SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16),
            KCHUNK_RVV_FN((&ske::spe_mmt4d_kchunk_acc_entry<
                           ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                           PackedPtr<float, Tile2D<4, 16>>,
                           sk::rvv::spe_mmt4d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>,
                                                         ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                                                         PackedPtr<float, Tile2D<4, 16>>>>) )),
        MakeMmt4dKChunkAccEntry<_spe_fp16_, 8, 16, 8, true, Tile2D<8, 16>>(
            SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16),
            KCHUNK_RVV_FN((&ske::spe_mmt4d_kchunk_acc_entry<
                           ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                           PackedPtr<float, Tile2D<8, 16>>,
                           sk::rvv::spe_mmt4d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>,
                                                         ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                                                         PackedPtr<float, Tile2D<8, 16>>>>) )),
        MakeMmt4dKChunkAccEntry<float, 4, 16, 8, true, Tile2D<4, 16>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32),
            &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<float, Tile2D<4, 8>>,
                                             ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<4, 16>>,
                                             sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<float, Tile2D<4, 8>>,
                                                                              ConstPackedPtr<float, Tile2D_T<16, 8>>,
                                                                              PackedPtr<float, Tile2D<4, 16>>>>),
        MakeMmt4dKChunkAccEntry<float, 8, 16, 8, true, Tile2D<8, 16>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32),
            &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<float, Tile2D<8, 8>>,
                                             ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<8, 16>>,
                                             sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<float, Tile2D<8, 8>>,
                                                                              ConstPackedPtr<float, Tile2D_T<16, 8>>,
                                                                              PackedPtr<float, Tile2D<8, 16>>>>),
        MakeMmt4dKChunkAccEntry<float, 8, 32, 8, true, Tile2D<8, 32>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32),
            &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<float, Tile2D<8, 8>>,
                                             ConstPackedPtr<float, Tile2D_T<32, 8>>, PackedPtr<float, Tile2D<8, 32>>,
                                             sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<float, Tile2D<8, 8>>,
                                                                              ConstPackedPtr<float, Tile2D_T<32, 8>>,
                                                                              PackedPtr<float, Tile2D<8, 32>>>>),
        MakeMmt4dKChunkAccEntry<float, 16, 32, 8, false, Tile2D<16, 32>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32),
            &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                                             PackedPtr<float, Tile2D<16, 32>>,
                                             sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<float, Tile2D<16, 8>>,
                                                                              ConstPackedPtr<float, Tile2D<32, 8>>,
                                                                              PackedPtr<float, Tile2D<16, 32>>>>),
        MakeMmt4dKChunkAccEntry<_spe_fp16_, 4, 16, 8, true, Tile2D<4, 16>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16),
            &ske::spe_mmt4d_kchunk_acc_entry<
                ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                PackedPtr<float, Tile2D<4, 16>>,
                sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<4, 8>>,
                                                 ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                                                 PackedPtr<float, Tile2D<4, 16>>>>),
        MakeMmt4dKChunkAccEntry<_spe_fp16_, 8, 16, 8, true, Tile2D<8, 16>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16),
            &ske::spe_mmt4d_kchunk_acc_entry<
                ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                PackedPtr<float, Tile2D<8, 16>>,
                sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<8, 8>>,
                                                 ConstPackedPtr<_spe_fp16_, Tile2D_T<16, 8>>,
                                                 PackedPtr<float, Tile2D<8, 16>>>>),
        MakeMmt4dKChunkAccEntry<_spe_fp16_, 16, 32, 8, false, Tile2D<16, 32>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16),
            &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                             ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                             PackedPtr<float, Tile2D<16, 32>>,
                                             sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                                                              ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                                                              PackedPtr<float, Tile2D<16, 32>>>>),
        MakeMmt4dKChunkAccEntry<int8_t, 8, 8, 8, false, Tile2D<8, 8>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8),
            &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                             PackedPtr<int32_t, Tile2D<8, 8>>,
                                             sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                                              ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                                              PackedPtr<int32_t, Tile2D<8, 8>>>>),
        MakeMmt4dKChunkAccEntry<int8_t, 8, 16, 8, false, Tile2D<8, 16>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8),
            &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                             ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int32_t, Tile2D<8, 16>>,
                                             sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                                              ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                                              PackedPtr<int32_t, Tile2D<8, 16>>>>),
        MakeMmt4dKChunkAccEntry<int8_t, 16, 8, 8, false, Tile2D<16, 8>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8),
            &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                             ConstPackedPtr<int8_t, Tile2D<8, 8>>, PackedPtr<int32_t, Tile2D<16, 8>>,
                                             sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                                              ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                                              PackedPtr<int32_t, Tile2D<16, 8>>>>),
        MakeMmt4dKChunkAccEntry<int8_t, 16, 32, 16, false, Tile2D<16, 32>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8),
            &ske::spe_mmt4d_kchunk_acc_entry<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                             ConstPackedPtr<int8_t, Tile2D<32, 16>>, PackedPtr<int32_t, Tile2D<16, 32>>,
                                             sk::scalar::spe_mmt4d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                                              ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                                              PackedPtr<int32_t, Tile2D<16, 32>>>>),
    };
    return kTable;
}

struct DirectConv2dKChunkAccEntry {
    SpeKernelArch                        arch;
    size_t                               vector_info;
    int                                  dtype;
    int                                  mb, nb, kb;
    std::array<int, 2>                   kernel;
    std::array<int, 2>                   strides;
    std::type_index                      operands;
    std::type_index                      acc_type;
    int64_t                              acc_tile_bytes;
    ske::spe_direct_conv2d_kchunk_acc_fn fn;
};

template <typename T, size_t MB, size_t NB, size_t KB, size_t KH, size_t KW, size_t SH, size_t SW, typename AccTile>
DirectConv2dKChunkAccEntry MakeDirectConv2dKChunkAccEntry(SpeKernelArch                        arch,
                                                          size_t                               vector_info,
                                                          int                                  dtype,
                                                          ske::spe_direct_conv2d_kchunk_acc_fn fn) {
    using FeatT = ConstPackedPtr<T, Tile2D<MB, KB>>;
    using WgtT  = ConstPackedPtr<T, Tile2D<NB, KB>>;
    using AccE  = std::conditional_t<std::is_same_v<T, int8_t>, int32_t, float>;
    using AccT  = PackedPtr<AccE, AccTile>;
    return {
        arch,
        vector_info,
        dtype,
        static_cast<int>(MB),
        static_cast<int>(NB),
        static_cast<int>(KB),
        { static_cast<int>(KH), static_cast<int>(KW) },
        { static_cast<int>(SH), static_cast<int>(SW) },
        typeid(std::tuple<FeatT, WgtT>),
        typeid(ConstPackedPtr<AccE, AccTile>),
        static_cast<int64_t>(AccT::tile_bytes),
        fn,
    };
}

const std::vector<DirectConv2dKChunkAccEntry> & DirectConv2dKChunkAccTable() {
    using Ime2AccTile = TileLayout<R<2>, C<4>, R<8>, C<8>>;
    using Ime1AccTile = TileLayout<R<2>, C<4>, R<4>, C<4>>;
#define DIRECT_CONV_1XN_IME2_ENTRY(KW)                                                                  \
    MakeDirectConv2dKChunkAccEntry<int8_t, 16, 32, 16, 1, KW, 1, 1, Ime2AccTile>(                       \
        SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kInt8),                                        \
        KCHUNK_IME2_FN((&ske::spe_direct_conv2d_kchunk_acc_entry<                                       \
                        ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>, \
                        PackedPtr<int32_t, Ime2AccTile>,                                                \
                        sk::ime2::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 16>>,  \
                                                               ConstPackedPtr<int8_t, Tile2D<32, 16>>,  \
                                                               PackedPtr<int32_t, Ime2AccTile>, 1, KW, 1, 1>>) ))
#define DIRECT_CONV_1XN_IME1_ENTRY(KW)                                                                \
    MakeDirectConv2dKChunkAccEntry<int8_t, 8, 16, 8, 1, KW, 1, 1, Ime1AccTile>(                       \
        SpeKernelArch::kIme1, 32, DType(SpeKernelDType::kInt8),                                       \
        KCHUNK_IME1_FN((&ske::spe_direct_conv2d_kchunk_acc_entry<                                     \
                        ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,  \
                        PackedPtr<int32_t, Ime1AccTile>,                                              \
                        sk::ime1::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>,  \
                                                               ConstPackedPtr<int8_t, Tile2D<16, 8>>, \
                                                               PackedPtr<int32_t, Ime1AccTile>, 1, KW, 1, 1>>) ))
#define DIRECT_CONV_1XN_SCALAR_ENTRIES(KW)                                                               \
    MakeDirectConv2dKChunkAccEntry<int8_t, 16, 32, 16, 1, KW, 1, 1, Tile2D<16, 32>>(                     \
        SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8),                                         \
        &ske::spe_direct_conv2d_kchunk_acc_entry<                                                        \
            ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,              \
            PackedPtr<int32_t, Tile2D<16, 32>>,                                                          \
            sk::scalar::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 16>>,             \
                                                     ConstPackedPtr<int8_t, Tile2D<32, 16>>,             \
                                                     PackedPtr<int32_t, Tile2D<16, 32>>, 1, KW, 1, 1>>), \
        MakeDirectConv2dKChunkAccEntry<int8_t, 8, 16, 8, 1, KW, 1, 1, Tile2D<8, 16>>(                    \
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8),                                     \
            &ske::spe_direct_conv2d_kchunk_acc_entry<                                                    \
                ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,             \
                PackedPtr<int32_t, Tile2D<8, 16>>,                                                       \
                sk::scalar::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>,           \
                                                         ConstPackedPtr<int8_t, Tile2D<16, 8>>,          \
                                                         PackedPtr<int32_t, Tile2D<8, 16>>, 1, KW, 1, 1>>)
    static const std::vector<DirectConv2dKChunkAccEntry> kTable = {
        MakeDirectConv2dKChunkAccEntry<_spe_fp16_, 16, 32, 8, 3, 3, 1, 1, Ime2AccTile>(
            SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16),
            KCHUNK_IME2_FN((&ske::spe_direct_conv2d_kchunk_acc_entry<
                            ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                            PackedPtr<float, Ime2AccTile>,
                            sk::ime2::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                                                   ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                                                   PackedPtr<float, Ime2AccTile>, 3, 3, 1, 1>>) )),
        MakeDirectConv2dKChunkAccEntry<int8_t, 16, 32, 16, 3, 3, 1, 1, Ime2AccTile>(
            SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kInt8),
            KCHUNK_IME2_FN((&ske::spe_direct_conv2d_kchunk_acc_entry<
                            ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                            PackedPtr<int32_t, Ime2AccTile>,
                            sk::ime2::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                                   ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                                   PackedPtr<int32_t, Ime2AccTile>, 3, 3, 1, 1>>) )),
        DIRECT_CONV_1XN_IME2_ENTRY(3),
        DIRECT_CONV_1XN_IME2_ENTRY(5),
        DIRECT_CONV_1XN_IME2_ENTRY(7),
        DIRECT_CONV_1XN_IME2_ENTRY(11),
        MakeDirectConv2dKChunkAccEntry<int8_t, 8, 16, 8, 3, 3, 1, 1, Ime1AccTile>(
            SpeKernelArch::kIme1, 32, DType(SpeKernelDType::kInt8),
            KCHUNK_IME1_FN((&ske::spe_direct_conv2d_kchunk_acc_entry<
                            ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                            PackedPtr<int32_t, Ime1AccTile>,
                            sk::ime1::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                                   ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                                   PackedPtr<int32_t, Ime1AccTile>, 3, 3, 1, 1>>) )),
        DIRECT_CONV_1XN_IME1_ENTRY(3),
        DIRECT_CONV_1XN_IME1_ENTRY(5),
        DIRECT_CONV_1XN_IME1_ENTRY(7),
        DIRECT_CONV_1XN_IME1_ENTRY(11),
        MakeDirectConv2dKChunkAccEntry<_spe_fp16_, 16, 32, 8, 3, 3, 1, 1, Tile2D<16, 32>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16),
            &ske::spe_direct_conv2d_kchunk_acc_entry<
                ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                PackedPtr<float, Tile2D<16, 32>>,
                sk::scalar::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                                         ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                                         PackedPtr<float, Tile2D<16, 32>>, 3, 3, 1, 1>>),
        MakeDirectConv2dKChunkAccEntry<int8_t, 16, 32, 16, 3, 3, 1, 1, Tile2D<16, 32>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8),
            &ske::spe_direct_conv2d_kchunk_acc_entry<
                ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                PackedPtr<int32_t, Tile2D<16, 32>>,
                sk::scalar::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                         ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                         PackedPtr<int32_t, Tile2D<16, 32>>, 3, 3, 1, 1>>),
        MakeDirectConv2dKChunkAccEntry<int8_t, 8, 16, 8, 3, 3, 1, 1, Tile2D<8, 16>>(
            SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8),
            &ske::spe_direct_conv2d_kchunk_acc_entry<
                ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                PackedPtr<int32_t, Tile2D<8, 16>>,
                sk::scalar::spe_direct_conv2d_kchunk_acc<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                         ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                         PackedPtr<int32_t, Tile2D<8, 16>>, 3, 3, 1, 1>>),
        DIRECT_CONV_1XN_SCALAR_ENTRIES(3),
        DIRECT_CONV_1XN_SCALAR_ENTRIES(5),
        DIRECT_CONV_1XN_SCALAR_ENTRIES(7),
        DIRECT_CONV_1XN_SCALAR_ENTRIES(11),
    };
#undef DIRECT_CONV_1XN_SCALAR_ENTRIES
#undef DIRECT_CONV_1XN_IME1_ENTRY
#undef DIRECT_CONV_1XN_IME2_ENTRY
    return kTable;
}

struct DenseFinalizeEntry {
    SpeKernelArch                       arch;
    size_t                              vector_info;
    uint64_t                            epilogue;
    std::type_index                     acc_type;
    std::type_index                     out_type;
    ske::spe_dense_epilogue_finalize_fn fn;
};

template <typename AccType, typename OutT, uint64_t Epilogue>
DenseFinalizeEntry MakeDenseFinalizeEntry(SpeKernelArch                       arch,
                                          size_t                              vector_info,
                                          ske::spe_dense_epilogue_finalize_fn fn) {
    using OutView = PackedPtr<OutT, Tile2D<1, 1>>;
    return {
        arch, vector_info, Epilogue, typeid(AccType), typeid(OutView), fn,
    };
}

template <typename OutT, size_t MB, size_t NB, bool UseRvv>
void AppendFloatFinalizeEntries(std::vector<DenseFinalizeEntry> & out, SpeKernelArch arch, size_t vec_info) {
    using AccT = ConstPackedPtr<float, Tile2D<MB, NB>>;
    using OutV = PackedPtr<OutT, Tile2D<1, 1>>;
    if constexpr (UseRvv) {
        out.push_back(MakeDenseFinalizeEntry<AccT, OutT, EPILOGUE_TYPE_NONE>(
            arch, vec_info,
            KCHUNK_RVV_FN((&ske::spe_dense_epilogue_finalize_entry<
                           AccT, OutV, sk::rvv::spe_dense_epilogue_finalize<AccT, OutV, EPILOGUE_TYPE_NONE>>) )));
        out.push_back(MakeDenseFinalizeEntry<AccT, OutT, EPILOGUE_TYPE_ADD_BIAS>(
            arch, vec_info,
            KCHUNK_RVV_FN((&ske::spe_dense_epilogue_finalize_entry<
                           AccT, OutV, sk::rvv::spe_dense_epilogue_finalize<AccT, OutV, EPILOGUE_TYPE_ADD_BIAS>>) )));
        out.push_back(MakeDenseFinalizeEntry<AccT, OutT, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
            arch, vec_info,
            KCHUNK_RVV_FN((&ske::spe_dense_epilogue_finalize_entry<
                           AccT, OutV,
                           sk::rvv::spe_dense_epilogue_finalize<AccT, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>) )));
    } else {
        out.push_back(MakeDenseFinalizeEntry<AccT, OutT, EPILOGUE_TYPE_NONE>(
            arch, vec_info,
            &ske::spe_dense_epilogue_finalize_entry<
                AccT, OutV, sk::scalar::spe_dense_epilogue_finalize<AccT, OutV, EPILOGUE_TYPE_NONE>>));
        out.push_back(MakeDenseFinalizeEntry<AccT, OutT, EPILOGUE_TYPE_ADD_BIAS>(
            arch, vec_info,
            &ske::spe_dense_epilogue_finalize_entry<
                AccT, OutV, sk::scalar::spe_dense_epilogue_finalize<AccT, OutV, EPILOGUE_TYPE_ADD_BIAS>>));
        out.push_back(MakeDenseFinalizeEntry<AccT, OutT, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
            arch, vec_info,
            &ske::spe_dense_epilogue_finalize_entry<
                AccT, OutV, sk::scalar::spe_dense_epilogue_finalize<AccT, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>));
    }
}

template <size_t MB, size_t NB> void AppendScalarQuantFinalizeEntries(std::vector<DenseFinalizeEntry> & out) {
    using AccT   = ConstPackedPtr<int32_t, Tile2D<MB, NB>>;
    using I8Out  = PackedPtr<int8_t, Tile2D<1, 1>>;
    using F32Out = PackedPtr<float, Tile2D<1, 1>>;
    using F16Out = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;
    using I32Out = PackedPtr<int32_t, Tile2D<1, 1>>;
    out.push_back(MakeDenseFinalizeEntry<AccT, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
        SpeKernelArch::kScalar, 0,
        &ske::spe_dense_epilogue_finalize_entry<
            AccT, I8Out,
            sk::scalar::spe_dense_epilogue_finalize<AccT, I8Out, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>));
    out.push_back(MakeDenseFinalizeEntry<AccT, int8_t, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(
        SpeKernelArch::kScalar, 0,
        &ske::spe_dense_epilogue_finalize_entry<
            AccT, I8Out,
            sk::scalar::spe_dense_epilogue_finalize<AccT, I8Out, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>>));
    out.push_back(MakeDenseFinalizeEntry<AccT, float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
        SpeKernelArch::kScalar, 0,
        &ske::spe_dense_epilogue_finalize_entry<
            AccT, F32Out,
            sk::scalar::spe_dense_epilogue_finalize<AccT, F32Out, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>));
    out.push_back(MakeDenseFinalizeEntry<AccT, float, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
        SpeKernelArch::kScalar, 0,
        &ske::spe_dense_epilogue_finalize_entry<
            AccT, F32Out,
            sk::scalar::spe_dense_epilogue_finalize<AccT, F32Out, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>>));
    out.push_back(MakeDenseFinalizeEntry<AccT, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
        SpeKernelArch::kScalar, 0,
        &ske::spe_dense_epilogue_finalize_entry<
            AccT, F16Out,
            sk::scalar::spe_dense_epilogue_finalize<AccT, F16Out, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>));
    out.push_back(MakeDenseFinalizeEntry<AccT, _spe_fp16_, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
        SpeKernelArch::kScalar, 0,
        &ske::spe_dense_epilogue_finalize_entry<
            AccT, F16Out,
            sk::scalar::spe_dense_epilogue_finalize<AccT, F16Out, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>>));
    out.push_back(MakeDenseFinalizeEntry<AccT, int32_t, EPILOGUE_TYPE_NONE>(
        SpeKernelArch::kScalar, 0,
        &ske::spe_dense_epilogue_finalize_entry<
            AccT, I32Out, sk::scalar::spe_dense_epilogue_finalize<AccT, I32Out, EPILOGUE_TYPE_NONE>>));
}

const std::vector<DenseFinalizeEntry> & DenseFinalizeTable() {
    static const std::vector<DenseFinalizeEntry> kTable = [] {
        std::vector<DenseFinalizeEntry> t;
        {
            using Ime2AccTile = TileLayout<R<2>, C<4>, R<8>, C<8>>;
            using FAccT       = ConstPackedPtr<float, Ime2AccTile>;
            using IAccT       = ConstPackedPtr<int32_t, Ime2AccTile>;
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
            using F16Out = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;
            using I8Out  = PackedPtr<int8_t, Tile2D<1, 1>>;
            using F32Out = PackedPtr<float, Tile2D<1, 1>>;
            using I32Out = PackedPtr<int32_t, Tile2D<1, 1>>;
#endif
            t.push_back(MakeDenseFinalizeEntry<FAccT, _spe_fp16_, EPILOGUE_TYPE_NONE>(
                SpeKernelArch::kIme2, 128,
                KCHUNK_IME2_FN(
                    (&ske::spe_dense_epilogue_finalize_entry<
                        FAccT, F16Out, sk::ime2::spe_dense_epilogue_finalize<FAccT, F16Out, EPILOGUE_TYPE_NONE>>) )));
            t.push_back(MakeDenseFinalizeEntry<FAccT, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS>(
                SpeKernelArch::kIme2, 128,
                KCHUNK_IME2_FN((&ske::spe_dense_epilogue_finalize_entry<
                                FAccT, F16Out,
                                sk::ime2::spe_dense_epilogue_finalize<FAccT, F16Out, EPILOGUE_TYPE_ADD_BIAS>>) )));
            t.push_back(MakeDenseFinalizeEntry<FAccT, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                SpeKernelArch::kIme2, 128,
                KCHUNK_IME2_FN(
                    (&ske::spe_dense_epilogue_finalize_entry<
                        FAccT, F16Out,
                        sk::ime2::spe_dense_epilogue_finalize<FAccT, F16Out, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>) )));
            t.push_back(MakeDenseFinalizeEntry<FAccT, _spe_fp16_, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>(
                SpeKernelArch::kIme2, 128,
                KCHUNK_IME2_FN((&ske::spe_dense_epilogue_finalize_entry<
                                FAccT, F16Out,
                                sk::ime2::spe_dense_epilogue_finalize<FAccT, F16Out,
                                                                      EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>>) )));

            t.push_back(MakeDenseFinalizeEntry<IAccT, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                SpeKernelArch::kIme2, 128,
                KCHUNK_IME2_FN((&ske::spe_dense_epilogue_finalize_entry<
                                IAccT, I8Out,
                                sk::ime2::spe_dense_epilogue_finalize<IAccT, I8Out,
                                                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>) )));
            t.push_back(MakeDenseFinalizeEntry<IAccT, float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                SpeKernelArch::kIme2, 128,
                KCHUNK_IME2_FN((&ske::spe_dense_epilogue_finalize_entry<
                                IAccT, F32Out,
                                sk::ime2::spe_dense_epilogue_finalize<IAccT, F32Out,
                                                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>) )));
            t.push_back(MakeDenseFinalizeEntry<IAccT, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                SpeKernelArch::kIme2, 128,
                KCHUNK_IME2_FN((&ske::spe_dense_epilogue_finalize_entry<
                                IAccT, F16Out,
                                sk::ime2::spe_dense_epilogue_finalize<IAccT, F16Out,
                                                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>) )));
            t.push_back(MakeDenseFinalizeEntry<IAccT, int32_t, EPILOGUE_TYPE_NONE>(
                SpeKernelArch::kIme2, 128,
                KCHUNK_IME2_FN(
                    (&ske::spe_dense_epilogue_finalize_entry<
                        IAccT, I32Out, sk::ime2::spe_dense_epilogue_finalize<IAccT, I32Out, EPILOGUE_TYPE_NONE>>) )));
        }
        {
            using Ime1AccTile = TileLayout<R<2>, C<4>, R<4>, C<4>>;
            using IAccT       = ConstPackedPtr<int32_t, Ime1AccTile>;
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
            using I8Out  = PackedPtr<int8_t, Tile2D<1, 1>>;
            using F32Out = PackedPtr<float, Tile2D<1, 1>>;
            using F16Out = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;
            using I32Out = PackedPtr<int32_t, Tile2D<1, 1>>;
#endif
            t.push_back(MakeDenseFinalizeEntry<IAccT, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                SpeKernelArch::kIme1, 32,
                KCHUNK_IME1_FN((&ske::spe_dense_epilogue_finalize_entry<
                                IAccT, I8Out,
                                sk::ime1::spe_dense_epilogue_finalize<IAccT, I8Out,
                                                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>) )));
            t.push_back(MakeDenseFinalizeEntry<IAccT, int8_t, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(
                SpeKernelArch::kIme1, 32,
                KCHUNK_IME1_FN((&ske::spe_dense_epilogue_finalize_entry<
                                IAccT, I8Out,
                                sk::ime1::spe_dense_epilogue_finalize<
                                    IAccT, I8Out, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>>) )));
            t.push_back(MakeDenseFinalizeEntry<IAccT, float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                SpeKernelArch::kIme1, 32,
                KCHUNK_IME1_FN((&ske::spe_dense_epilogue_finalize_entry<
                                IAccT, F32Out,
                                sk::ime1::spe_dense_epilogue_finalize<IAccT, F32Out,
                                                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>) )));
            t.push_back(MakeDenseFinalizeEntry<IAccT, float, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                SpeKernelArch::kIme1, 32,
                KCHUNK_IME1_FN((&ske::spe_dense_epilogue_finalize_entry<
                                IAccT, F32Out,
                                sk::ime1::spe_dense_epilogue_finalize<
                                    IAccT, F32Out, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>>) )));
            t.push_back(MakeDenseFinalizeEntry<IAccT, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                SpeKernelArch::kIme1, 32,
                KCHUNK_IME1_FN((&ske::spe_dense_epilogue_finalize_entry<
                                IAccT, F16Out,
                                sk::ime1::spe_dense_epilogue_finalize<IAccT, F16Out,
                                                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>) )));
            t.push_back(MakeDenseFinalizeEntry<IAccT, _spe_fp16_, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                SpeKernelArch::kIme1, 32,
                KCHUNK_IME1_FN((&ske::spe_dense_epilogue_finalize_entry<
                                IAccT, F16Out,
                                sk::ime1::spe_dense_epilogue_finalize<
                                    IAccT, F16Out, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>>) )));
            t.push_back(MakeDenseFinalizeEntry<IAccT, int32_t, EPILOGUE_TYPE_NONE>(
                SpeKernelArch::kIme1, 32,
                KCHUNK_IME1_FN(
                    (&ske::spe_dense_epilogue_finalize_entry<
                        IAccT, I32Out, sk::ime1::spe_dense_epilogue_finalize<IAccT, I32Out, EPILOGUE_TYPE_NONE>>) )));
        }
        AppendFloatFinalizeEntries<float, 4, 16, true>(t, SpeKernelArch::kRvv, 0);
        AppendFloatFinalizeEntries<float, 8, 16, true>(t, SpeKernelArch::kRvv, 0);
        AppendFloatFinalizeEntries<float, 8, 32, true>(t, SpeKernelArch::kRvv, 0);
        AppendFloatFinalizeEntries<_spe_fp16_, 4, 16, true>(t, SpeKernelArch::kRvv, 0);
        AppendFloatFinalizeEntries<_spe_fp16_, 8, 16, true>(t, SpeKernelArch::kRvv, 0);

        AppendFloatFinalizeEntries<float, 4, 16, false>(t, SpeKernelArch::kScalar, 0);
        AppendFloatFinalizeEntries<float, 8, 16, false>(t, SpeKernelArch::kScalar, 0);
        AppendFloatFinalizeEntries<float, 8, 32, false>(t, SpeKernelArch::kScalar, 0);
        AppendFloatFinalizeEntries<float, 16, 32, false>(t, SpeKernelArch::kScalar, 0);
        AppendFloatFinalizeEntries<_spe_fp16_, 4, 16, false>(t, SpeKernelArch::kScalar, 0);
        AppendFloatFinalizeEntries<_spe_fp16_, 8, 16, false>(t, SpeKernelArch::kScalar, 0);
        AppendFloatFinalizeEntries<_spe_fp16_, 16, 32, false>(t, SpeKernelArch::kScalar, 0);
        t.push_back(MakeDenseFinalizeEntry<ConstPackedPtr<float, Tile2D<16, 32>>, _spe_fp16_,
                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>(
            SpeKernelArch::kScalar, 0,
            &ske::spe_dense_epilogue_finalize_entry<
                ConstPackedPtr<float, Tile2D<16, 32>>, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                sk::scalar::spe_dense_epilogue_finalize<ConstPackedPtr<float, Tile2D<16, 32>>,
                                                        PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                        EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>>));

        AppendScalarQuantFinalizeEntries<8, 8>(t);
        AppendScalarQuantFinalizeEntries<8, 16>(t);
        AppendScalarQuantFinalizeEntries<16, 8>(t);
        AppendScalarQuantFinalizeEntries<16, 32>(t);
        return t;
    }();
    return kTable;
}

struct Im2colPackKSliceEntry {
    SpeKernelArch                     arch;
    size_t                            vector_info;
    int                               bytes;
    int                               mb, kb;
    std::type_index                   layout;
    ske::spe_im2col_pack_kslice_2d_fn fn;
};

template <size_t Bytes, size_t MB, size_t KB>
Im2colPackKSliceEntry MakeIm2colPackKSliceEntry(SpeKernelArch                     arch,
                                                size_t                            vec_info,
                                                ske::spe_im2col_pack_kslice_2d_fn fn) {
    using StorageElem = std::array<std::byte, Bytes>;
    using OutT        = PackedPtr<StorageElem, Tile2D<MB, KB>>;
    return {
        arch, vec_info, static_cast<int>(Bytes), static_cast<int>(MB), static_cast<int>(KB), typeid(OutT), fn,
    };
}

template <size_t Bytes, size_t MB, size_t KB>
void AppendIm2colPackEntry(std::vector<Im2colPackKSliceEntry> & out, SpeKernelArch arch) {
    using Elem = std::array<std::byte, Bytes>;
    using InT  = ConstPackedPtr<Elem, Tile2D<1, 1>>;
    using OutT = PackedPtr<Elem, Tile2D<MB, KB>>;
    if (arch == SpeKernelArch::kRvv) {
        out.push_back(MakeIm2colPackKSliceEntry<Bytes, MB, KB>(
            arch, 0,
            KCHUNK_RVV_FN(
                (&ske::spe_im2col_pack_kslice_2d_entry<InT, OutT, sk::rvv::spe_im2col_pack_kslice_2d<InT, OutT>>) )));
        return;
    }
    out.push_back(MakeIm2colPackKSliceEntry<Bytes, MB, KB>(
        arch, 0, &ske::spe_im2col_pack_kslice_2d_entry<InT, OutT, sk::scalar::spe_im2col_pack_kslice_2d<InT, OutT>>));
}

const std::vector<Im2colPackKSliceEntry> & Im2colPackKSliceTable() {
    static const std::vector<Im2colPackKSliceEntry> kTable = [] {
        std::vector<Im2colPackKSliceEntry> t;
        for (SpeKernelArch arch : { SpeKernelArch::kRvv, SpeKernelArch::kScalar }) {
            AppendIm2colPackEntry<4, 4, 8>(t, arch);
            AppendIm2colPackEntry<4, 8, 8>(t, arch);
            AppendIm2colPackEntry<4, 16, 8>(t, arch);
            AppendIm2colPackEntry<2, 4, 8>(t, arch);
            AppendIm2colPackEntry<2, 8, 8>(t, arch);
            AppendIm2colPackEntry<2, 16, 8>(t, arch);
            AppendIm2colPackEntry<1, 8, 8>(t, arch);
            AppendIm2colPackEntry<1, 16, 8>(t, arch);
            AppendIm2colPackEntry<1, 16, 16>(t, arch);
        }
        return t;
    }();
    return kTable;
}

struct Im2colPackKSlice3dEntry {
    SpeKernelArch                     arch;
    size_t                            vector_info;
    int                               bytes;
    int                               mb, kb;
    std::type_index                   layout;
    ske::spe_im2col_pack_kslice_3d_fn fn;
};

template <size_t Bytes, size_t MB, size_t KB>
Im2colPackKSlice3dEntry MakeIm2colPackKSlice3dEntry(SpeKernelArch                     arch,
                                                    size_t                            vec_info,
                                                    ske::spe_im2col_pack_kslice_3d_fn fn) {
    using StorageElem = std::array<std::byte, Bytes>;
    using OutT        = PackedPtr<StorageElem, Tile2D<MB, KB>>;
    return {
        arch, vec_info, static_cast<int>(Bytes), static_cast<int>(MB), static_cast<int>(KB), typeid(OutT), fn,
    };
}

template <size_t Bytes, size_t MB, size_t KB>
void AppendIm2colPack3dEntry(std::vector<Im2colPackKSlice3dEntry> & out, SpeKernelArch arch) {
    using Elem = std::array<std::byte, Bytes>;
    using InT  = ConstPackedPtr<Elem, Tile2D<1, 1>>;
    using OutT = PackedPtr<Elem, Tile2D<MB, KB>>;
    if (arch == SpeKernelArch::kRvv) {
        out.push_back(MakeIm2colPackKSlice3dEntry<Bytes, MB, KB>(
            arch, 0,
            KCHUNK_RVV_FN(
                (&ske::spe_im2col_pack_kslice_3d_entry<InT, OutT, sk::rvv::spe_im2col_pack_kslice_3d<InT, OutT>>) )));
        return;
    }
    out.push_back(MakeIm2colPackKSlice3dEntry<Bytes, MB, KB>(
        arch, 0, &ske::spe_im2col_pack_kslice_3d_entry<InT, OutT, sk::scalar::spe_im2col_pack_kslice_3d<InT, OutT>>));
}

const std::vector<Im2colPackKSlice3dEntry> & Im2colPackKSlice3dTable() {
    static const std::vector<Im2colPackKSlice3dEntry> kTable = [] {
        std::vector<Im2colPackKSlice3dEntry> t;
        for (SpeKernelArch arch : { SpeKernelArch::kRvv, SpeKernelArch::kScalar }) {
            AppendIm2colPack3dEntry<4, 4, 8>(t, arch);
            AppendIm2colPack3dEntry<4, 8, 8>(t, arch);
            AppendIm2colPack3dEntry<4, 16, 8>(t, arch);
            AppendIm2colPack3dEntry<2, 4, 8>(t, arch);
            AppendIm2colPack3dEntry<2, 8, 8>(t, arch);
            AppendIm2colPack3dEntry<2, 16, 8>(t, arch);
            AppendIm2colPack3dEntry<1, 8, 8>(t, arch);
            AppendIm2colPack3dEntry<1, 16, 8>(t, arch);
            AppendIm2colPack3dEntry<1, 16, 16>(t, arch);
        }
        return t;
    }();
    return kTable;
}

struct FlashOnlineSoftmaxEntry {
    SpeKernelArch                        arch;
    size_t                               vector_info;
    ske::spe_flash_online_softmax_f16_fn fn;
};

const std::vector<FlashOnlineSoftmaxEntry> & FlashOnlineSoftmaxTable() {
    static const std::vector<FlashOnlineSoftmaxEntry> kTable = {
        { SpeKernelArch::kRvv,    0, KCHUNK_RVV_FN(&ske::rvv::spe_flash_online_softmax_f16) },
        { SpeKernelArch::kScalar, 0, &ske::scalar::spe_flash_online_softmax_f16             },
    };
    return kTable;
}

struct FlashAccRescaleEntry {
    SpeKernelArch                     arch;
    size_t                            vector_info;
    std::type_index                   acc_type;
    ske::spe_flash_acc_rescale_f32_fn fn;
};

const std::vector<FlashAccRescaleEntry> & FlashAccRescaleTable() {
    using Ime2AccTile                                     = TileLayout<R<2>, C<4>, R<8>, C<8>>;
    static const std::vector<FlashAccRescaleEntry> kTable = {
        { SpeKernelArch::kRvv, 0, typeid(ConstPackedPtr<float, Ime2AccTile>),
         KCHUNK_RVV_FN(&ske::rvv::spe_flash_acc_rescale_ime2_f32) },
        { SpeKernelArch::kScalar, 0, typeid(ConstPackedPtr<float, Ime2AccTile>),
         &ske::scalar::spe_flash_acc_rescale_f32<Ime2AccTile> },
        { SpeKernelArch::kScalar, 0, typeid(ConstPackedPtr<float, Tile2D<16, 32>>),
         &ske::scalar::spe_flash_acc_rescale_f32<Tile2D<16, 32>> },
    };
    return kTable;
}

struct FlashAccFinalizeEntry {
    SpeKernelArch                      arch;
    size_t                             vector_info;
    std::type_index                    acc_type;
    ske::spe_flash_acc_finalize_f16_fn fn;
};

const std::vector<FlashAccFinalizeEntry> & FlashAccFinalizeTable() {
    using Ime2AccTile                                      = TileLayout<R<2>, C<4>, R<8>, C<8>>;
    static const std::vector<FlashAccFinalizeEntry> kTable = {
        { SpeKernelArch::kIme2, 128, typeid(ConstPackedPtr<float, Ime2AccTile>),
         KCHUNK_IME2_FN(&ske::ime2::spe_flash_acc_finalize_ime2_f16) },
        { SpeKernelArch::kRvv, 0, typeid(ConstPackedPtr<float, Ime2AccTile>),
         KCHUNK_RVV_FN(&ske::rvv::spe_flash_acc_finalize_ime2_f16) },
        { SpeKernelArch::kScalar, 0, typeid(ConstPackedPtr<float, Ime2AccTile>),
         &ske::scalar::spe_flash_acc_finalize_f16<Ime2AccTile> },
        { SpeKernelArch::kScalar, 0, typeid(ConstPackedPtr<float, Tile2D<16, 32>>),
         &ske::scalar::spe_flash_acc_finalize_f16<Tile2D<16, 32>> },
    };
    return kTable;
}

struct FlashPackVEntry {
    SpeKernelArch                arch;
    size_t                       vector_info;
    ske::spe_flash_pack_v_f16_fn fn;
};

const std::vector<FlashPackVEntry> & FlashPackVTable() {
    static const std::vector<FlashPackVEntry> kTable = {
        { SpeKernelArch::kIme2,   128,
         KCHUNK_IME2_FN((&ske::spe_flash_pack_v_f16_entry<&ske::ime2::spe_flash_pack_v_f16>) )              },
        { SpeKernelArch::kScalar, 0,   &ske::spe_flash_pack_v_f16_entry<&ske::scalar::spe_flash_pack_v_f16> },
    };
    return kTable;
}

struct FlashPvAccEntry {
    SpeKernelArch            arch;
    size_t                   vector_info;
    std::type_index          acc_type;
    int64_t                  acc_tile_bytes;
    ske::spe_flash_pv_acc_fn fn;
};

const std::vector<FlashPvAccEntry> & FlashPvAccTable() {
    using Ime2AccTile                                = TileLayout<R<2>, C<4>, R<8>, C<8>>;
    using ScalarAccTile                              = Tile2D<16, 32>;
    static const std::vector<FlashPvAccEntry> kTable = {
        { SpeKernelArch::kIme2,   128, typeid(ConstPackedPtr<float, Ime2AccTile>),
         static_cast<int64_t>(PackedPtr<float, Ime2AccTile>::tile_bytes),
         KCHUNK_IME2_FN(
              (&ske::spe_flash_pv_acc_entry<PackedPtr<float, Ime2AccTile>,
         &ske::ime2::spe_flash_pv_acc<PackedPtr<float,   Ime2AccTile>>>) ) },
        { SpeKernelArch::kScalar, 0,   typeid(ConstPackedPtr<float, Ime2AccTile>),
         static_cast<int64_t>(PackedPtr<float, Ime2AccTile>::tile_bytes),
         &ske::spe_flash_pv_acc_entry<PackedPtr<float,       Ime2AccTile>,
         &ske::scalar::spe_flash_pv_acc<PackedPtr<float, Ime2AccTile>>>    },
        { SpeKernelArch::kScalar, 0,   typeid(ConstPackedPtr<float, ScalarAccTile>),
         static_cast<int64_t>(PackedPtr<float, ScalarAccTile>::tile_bytes),
         &ske::spe_flash_pv_acc_entry<PackedPtr<float,       ScalarAccTile>,
         &ske::scalar::spe_flash_pv_acc<PackedPtr<float, ScalarAccTile>>>  },
    };
    return kTable;
}

#undef KCHUNK_IME2_FN
#undef KCHUNK_IME1_FN
#undef KCHUNK_RVV_FN

bool MatchesTargetArch(SpeKernelTarget target, SpeKernelArch arch, size_t vector_info) {
    return arch == SpeKernelArch::kScalar || SupportsKernelArch(target, arch, vector_info);
}

int DTypeByteWidth(int dtype) {
    if (dtype == DType(SpeKernelDType::kInt8) || dtype == DType(SpeKernelDType::kUInt8)) {
        return 1;
    }
    if (dtype == DType(SpeKernelDType::kFloat16)) {
        return 2;
    }
    if (dtype == DType(SpeKernelDType::kFloat32) || dtype == DType(SpeKernelDType::kInt32)) {
        return 4;
    }
    return 0;
}

void RetainDenseKChunkKernels() {
    volatile size_t retained = Mmt4dKChunkAccTable().size() + DirectConv2dKChunkAccTable().size() +
                               DenseFinalizeTable().size() + Im2colPackKSliceTable().size() +
                               Im2colPackKSlice3dTable().size() + FlashOnlineSoftmaxTable().size() +
                               FlashAccRescaleTable().size() + FlashAccFinalizeTable().size() +
                               FlashPackVTable().size() + FlashPvAccTable().size();
    (void) retained;
}

}  // namespace

SpeKernelNs SelectSpeMmt4dKChunkAccNs(SpeKernelTarget arch, int dtype, int mb, int nb, int kb, bool perm_inner) {
    for (const auto & entry : Mmt4dKChunkAccTable()) {
        if (entry.dtype == dtype && entry.mb == mb && entry.nb == nb && entry.kb == kb &&
            entry.perm_inner == perm_inner && MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernel, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_mmt4d_kchunk_acc instance");
}

SpeKernelNs SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget arch,
                                             int             dtype,
                                             int             mb,
                                             int             nb,
                                             int             kb,
                                             int             kh,
                                             int             kw,
                                             int             sh,
                                             int             sw) {
    const std::array<int, 2> kernel{ kh, kw };
    const std::array<int, 2> strides{ sh, sw };
    for (const auto & entry : DirectConv2dKChunkAccTable()) {
        if (entry.dtype == dtype && entry.mb == mb && entry.nb == nb && entry.kb == kb && entry.kernel == kernel &&
            entry.strides == strides && MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernel, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_direct_conv2d_kchunk_acc instance");
}

SpeKernelNs SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget arch,
                                             std::type_index acc_type,
                                             std::type_index out_type,
                                             uint64_t        epilogue) {
    for (const auto & entry : DenseFinalizeTable()) {
        if (entry.acc_type == acc_type && entry.out_type == out_type && entry.epilogue == epilogue &&
            MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernel, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_dense_epilogue_finalize instance");
}

SpeKernelNs SelectSpeIm2colPackKSlice2dNs(SpeKernelTarget arch, int dtype, int mb, int kb) {
    const int bytes = DTypeByteWidth(dtype);
    for (const auto & entry : Im2colPackKSliceTable()) {
        if (entry.bytes == bytes && entry.mb == mb && entry.kb == kb &&
            MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernel, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_im2col_pack_kslice_2d instance");
}

SpeKernelNs SelectSpeIm2colPackKSlice3dNs(SpeKernelTarget arch, int dtype, int mb, int kb) {
    const int bytes = DTypeByteWidth(dtype);
    for (const auto & entry : Im2colPackKSlice3dTable()) {
        if (entry.bytes == bytes && entry.mb == mb && entry.kb == kb &&
            MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernel, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_im2col_pack_kslice_3d instance");
}

SpeKernelNs SelectSpeFlashOnlineSoftmaxF16Ns(SpeKernelTarget arch) {
    for (const auto & entry : FlashOnlineSoftmaxTable()) {
        if (MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernelExt, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_flash_online_softmax_f16 instance");
}

SpeKernelNs SelectSpeFlashAccRescaleF32Ns(SpeKernelTarget arch, std::type_index acc_type) {
    for (const auto & entry : FlashAccRescaleTable()) {
        if (entry.acc_type == acc_type && MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernelExt, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_flash_acc_rescale_f32 instance");
}

SpeKernelNs SelectSpeFlashAccFinalizeF16Ns(SpeKernelTarget arch, std::type_index acc_type) {
    for (const auto & entry : FlashAccFinalizeTable()) {
        if (entry.acc_type == acc_type && MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernelExt, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_flash_acc_finalize_f16 instance");
}

SpeKernelNs SelectSpeFlashPackVF16Ns(SpeKernelTarget arch) {
    for (const auto & entry : FlashPackVTable()) {
        if (MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernelExt, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_flash_pack_v_f16 instance");
}

SpeKernelNs SelectSpeFlashPvAccNs(SpeKernelTarget arch, std::type_index acc_type) {
    for (const auto & entry : FlashPvAccTable()) {
        if (entry.acc_type == acc_type && MatchesTargetArch(arch, entry.arch, entry.vector_info)) {
            return { SpeKernelScope::kSpeKernelExt, entry.arch };
        }
    }
    throw std::invalid_argument("unsupported spe_flash_pv_acc instance");
}

}  // namespace backends
}  // namespace cinn

namespace mlir::speir::spekernel_ext {

spe_mmt4d_kchunk_acc_artifact get_spe_mmt4d_kchunk_acc_function(uint64_t arch, std::type_index operands) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::Mmt4dKChunkAccTable()) {
        if (entry.fn != nullptr && entry.operands == operands &&
            cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, entry.acc_tile_bytes, entry.acc_type, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_direct_conv2d_kchunk_acc_artifact get_spe_direct_conv2d_kchunk_acc_function(uint64_t                   arch,
                                                                                std::type_index            operands,
                                                                                const std::array<int, 2> & kernel_shape,
                                                                                const std::array<int, 2> & strides) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::DirectConv2dKChunkAccTable()) {
        if (entry.fn != nullptr && entry.operands == operands && entry.kernel == kernel_shape &&
            entry.strides == strides && cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, entry.acc_tile_bytes, entry.acc_type, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_dense_epilogue_finalize_artifact get_spe_dense_epilogue_finalize_function(uint64_t        arch,
                                                                              std::type_index acc_type,
                                                                              std::type_index out_type,
                                                                              size_t          epilogue) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::DenseFinalizeTable()) {
        if (entry.fn != nullptr && entry.acc_type == acc_type && entry.out_type == out_type &&
            entry.epilogue == epilogue && cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_im2col_pack_kslice_2d_artifact get_spe_im2col_pack_kslice_2d_function(uint64_t arch, std::type_index layout) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::Im2colPackKSliceTable()) {
        if (entry.fn != nullptr && entry.layout == layout &&
            cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_im2col_pack_kslice_3d_artifact get_spe_im2col_pack_kslice_3d_function(uint64_t arch, std::type_index layout) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::Im2colPackKSlice3dTable()) {
        if (entry.fn != nullptr && entry.layout == layout &&
            cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_flash_online_softmax_f16_artifact get_spe_flash_online_softmax_f16_function(uint64_t arch) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::FlashOnlineSoftmaxTable()) {
        if (entry.fn != nullptr && cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_flash_acc_rescale_f32_artifact get_spe_flash_acc_rescale_f32_function(uint64_t arch, std::type_index acc_type) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::FlashAccRescaleTable()) {
        if (entry.fn != nullptr && entry.acc_type == acc_type &&
            cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_flash_acc_finalize_f16_artifact get_spe_flash_acc_finalize_f16_function(uint64_t arch, std::type_index acc_type) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::FlashAccFinalizeTable()) {
        if (entry.fn != nullptr && entry.acc_type == acc_type &&
            cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_flash_pack_v_f16_artifact get_spe_flash_pack_v_f16_function(uint64_t arch) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::FlashPackVTable()) {
        if (entry.fn != nullptr && cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_flash_pv_acc_artifact get_spe_flash_pv_acc_function(uint64_t arch, std::type_index acc_type) {
    const cinn::backends::SpeKernelTarget target(arch);
    for (const auto & entry : cinn::backends::FlashPvAccTable()) {
        if (entry.fn != nullptr && entry.acc_type == acc_type &&
            cinn::backends::MatchesTargetArch(target, entry.arch, entry.vector_info)) {
            return { entry.fn, entry.acc_tile_bytes, entry.acc_type, static_cast<uint8_t>(entry.arch) };
        }
    }
    return {};
}

spe_rotary_non_interleaved_fn get_spe_rotary_non_interleaved_function(uint64_t arch, std::type_index dtype) {
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    const cinn::backends::SpeKernelTarget target(arch);
    if (cinn::backends::HasRvv(target)) {
        if (dtype == typeid(float)) {
            return &spekernel::rvv::spe_rotary_non_interleaved<float>;
        }
        if (dtype == typeid(_spe_fp16_)) {
            return &spekernel::rvv::spe_rotary_non_interleaved<_spe_fp16_>;
        }
    }
#else
    (void) arch;
#endif
    if (dtype == typeid(float)) {
        return &spekernel::scalar::spe_rotary_non_interleaved<float>;
    }
    if (dtype == typeid(_spe_fp16_)) {
        return &spekernel::scalar::spe_rotary_non_interleaved<_spe_fp16_>;
    }
    return nullptr;
}

}  // namespace mlir::speir::spekernel_ext
