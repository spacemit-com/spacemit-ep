// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/spine_compute_packed_kernels.h"

#include <stdexcept>

#include "backend/default/impl/native_kernel_utils.h"
#include "spacemit_ep_core.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl::detail {
namespace {
using namespace mlir::speir;
namespace sk = mlir::speir::spekernel;

template <typename T, int MB, int NB, int KB>
sk::spe_mmt4d_function_def FloatingMatrix(uint64_t arch, bool perm_inner, size_t epilogue) {
    if (perm_inner) {
        return sk::get_spe_mmt4d_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D_T<NB, KB>>,
                                             PackedPtr<T, Tile2D<1, 1>>>(arch, epilogue);
    }
    return sk::get_spe_mmt4d_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D<NB, KB>>,
                                         PackedPtr<T, Tile2D<1, 1>>>(arch, epilogue);
}

template <typename Out, int MB, int NB, int KB>
sk::spe_mmt4d_function_def QuantizedMatrix(uint64_t arch, size_t epilogue) {
    return sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<MB, KB>>,
                                                  ConstPackedPtr<int8_t, Tile2D<NB, KB>>, PackedPtr<Out, Tile2D<1, 1>>>(
        arch, epilogue);
}

template <typename T, int MB, int NB, int KB>
sk::spe_mmt4d_add_function_def FloatingMatrixAdd(uint64_t arch, bool perm_inner, size_t epilogue) {
    if (perm_inner) {
        return sk::get_spe_mmt4d_add_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D_T<NB, KB>>,
                                                 PackedPtr<T, Tile2D<1, 1>>>(arch, epilogue);
    }
    return sk::get_spe_mmt4d_add_function_v2<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D<NB, KB>>,
                                             PackedPtr<T, Tile2D<1, 1>>>(arch, epilogue);
}

template <typename Out, int MB, int NB, int KB>
sk::spe_mmt4d_add_function_def QuantizedMatrixAdd(uint64_t arch, size_t epilogue) {
    return sk::get_spe_mmt4d_add_quantize_function_v2<
        ConstPackedPtr<int8_t, Tile2D<MB, KB>>, ConstPackedPtr<int8_t, Tile2D<NB, KB>>, PackedPtr<Out, Tile2D<1, 1>>>(
        arch, epilogue);
}

template <int MB, int NB, int KB>
sk::spe_mmt4d_add_function_def MatrixAddForBlock(uint64_t   arch,
                                                 DLDataType input_type,
                                                 DLDataType output_type,
                                                 bool       perm_inner,
                                                 size_t     epilogue) {
    if (input_type == core::dtype::kInt8 && !perm_inner) {
        switch (core::DTypeKey(output_type)) {
            case core::DTypeKey(core::dtype::kInt8):
                return QuantizedMatrixAdd<int8_t, MB, NB, KB>(arch, epilogue);
            case core::DTypeKey(core::dtype::kFloat16):
                return QuantizedMatrixAdd<_spe_fp16_, MB, NB, KB>(arch, epilogue);
            case core::DTypeKey(core::dtype::kFloat32):
                return QuantizedMatrixAdd<float, MB, NB, KB>(arch, epilogue);
            default:
                return nullptr;
        }
    }
    if (input_type != output_type) {
        return nullptr;
    }
    if (input_type == core::dtype::kFloat16) {
        return FloatingMatrixAdd<_spe_fp16_, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    if (input_type == core::dtype::kFloat32) {
        return FloatingMatrixAdd<float, MB, NB, KB>(arch, perm_inner, epilogue);
    }
    return nullptr;
}

template <int MB, int NB, int KB>
sk::spe_mmt4d_function_def MatrixForBlock(uint64_t   arch,
                                          DLDataType input_type,
                                          DLDataType output_type,
                                          bool       perm_inner,
                                          size_t     epilogue) {
    if (input_type == core::dtype::kInt8 && !perm_inner) {
        switch (core::DTypeKey(output_type)) {
            case core::DTypeKey(core::dtype::kInt8):
                return QuantizedMatrix<int8_t, MB, NB, KB>(arch, epilogue);
            case core::DTypeKey(core::dtype::kInt32):
                return QuantizedMatrix<int32_t, MB, NB, KB>(arch, epilogue);
            case core::DTypeKey(core::dtype::kFloat16):
                return QuantizedMatrix<_spe_fp16_, MB, NB, KB>(arch, epilogue);
            case core::DTypeKey(core::dtype::kFloat32):
                return QuantizedMatrix<float, MB, NB, KB>(arch, epilogue);
        }
    }
    if (input_type == output_type) {
        if (input_type == core::dtype::kFloat16) {
            return FloatingMatrix<_spe_fp16_, MB, NB, KB>(arch, perm_inner, epilogue);
        }
        if (input_type == core::dtype::kFloat32) {
            return FloatingMatrix<float, MB, NB, KB>(arch, perm_inner, epilogue);
        }
    }
    return nullptr;
}

// Pack copies equal-width storage. Use the same canonical view as the public typed factory.
template <typename Tile, typename Outer> std::type_index PackStorage(int64_t bytes) {
    switch (bytes) {
        case 1:
            return typeid(sk::spe_pack_storage_t<PackedPtr<uint8_t, Tile, Outer>>);
        case 2:
            return typeid(sk::spe_pack_storage_t<PackedPtr<uint16_t, Tile, Outer>>);
        case 4:
            return typeid(sk::spe_pack_storage_t<PackedPtr<uint32_t, Tile, Outer>>);
        default:
            return typeid(void);
    }
}

template <int Rows, int Cols> std::type_index PackTile(int64_t bytes, bool perm_inner, bool perm_outer) {
    if (perm_outer) {
        return perm_inner ? PackStorage<Tile2D_T<Rows, Cols>, ColMajor>(bytes) :
                            PackStorage<Tile2D<Rows, Cols>, ColMajor>(bytes);
    }
    return perm_inner ? PackStorage<Tile2D_T<Rows, Cols>, RowMajor>(bytes) :
                        PackStorage<Tile2D<Rows, Cols>, RowMajor>(bytes);
}

}  // namespace

std::type_index PackTileLayout(DLDataType dtype, int64_t rows, int64_t cols, bool perm_inner, bool perm_outer) {
    static constexpr struct {
        int64_t                   rows, cols;
        decltype(&PackTile<8, 8>) layout;
    } tiles[] = {
        { 8,  8,  PackTile<8,  8>  },
        { 8,  16, PackTile<8,  16> },
        { 8,  32, PackTile<8,  32> },
        { 16, 8,  PackTile<16, 8>  },
        { 16, 16, PackTile<16, 16> },
        { 16, 32, PackTile<16, 32> },
        { 32, 8,  PackTile<32, 8>  },
        { 32, 16, PackTile<32, 16> },
    };

    for (const auto & tile : tiles) {
        if (tile.rows == rows && tile.cols == cols) {
            return tile.layout(core::DTypeBytes(dtype), perm_inner, perm_outer);
        }
    }
    return typeid(void);
}

namespace {
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

template <class V, class W, auto Kernel>
void FloatMvEntry(const void * vec,
                  const void * weight,
                  const void * bias,
                  void *       out,
                  int64_t      k,
                  int64_t      m,
                  void *       epilogue) {
    using T = typename V::raw_elem_t;
    Kernel(V::from_raw(vec), W::from_raw(weight), static_cast<const T *>(bias), static_cast<T *>(out), k, m, epilogue);
}

template <int MB, int NB, int KB> std::type_index DirectInt8Operands(DLDataType output) {
    using A = ConstPackedPtr<int8_t, Tile2D<MB, KB>>;
    using B = ConstPackedPtr<int8_t, Tile2D<NB, KB>>;
    if (output == core::dtype::kInt8) {
        return typeid(sk::spe_mmt4d_operands_t<A, B, PackedPtr<int8_t, Tile2D<1, 1>>>);
    }
    if (output == core::dtype::kFloat16) {
        return typeid(sk::spe_mmt4d_operands_t<A, B, PackedPtr<_spe_fp16_, Tile2D<1, 1>>>);
    }
    if (output == core::dtype::kFloat32) {
        return typeid(sk::spe_mmt4d_operands_t<A, B, PackedPtr<float, Tile2D<1, 1>>>);
    }
    return typeid(void);
}

template <class W> Mv BindFloatMv(artifacts::SpeKernelArch selected) {
    using T = typename W::raw_elem_t;
    using V = ext::Panel<const T, 1, 1>;
#ifdef SPINE_OPERATOR_IMPL_HAS_IME2
    if constexpr (std::is_same_v<T, _spe_fp16_> && sk::is_row_major_tile<W>) {
        if (selected == artifacts::SpeKernelArch::kIme2) {
            return FloatMvEntry<V, W, ext::ime2::spe_mv_v2<V, W, T, EPILOGUE_TYPE_NONE>>;
        }
    }
#endif
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if constexpr (sk::is_dense_tile<W> || sk::is_col_major_tile<W>) {
        if (selected == artifacts::SpeKernelArch::kRvv) {
            return FloatMvEntry<V, W, ext::rvv::spe_mv_v2<V, W, T, EPILOGUE_TYPE_NONE>>;
        }
    }
#endif
    SPINE_EXPECT(selected == artifacts::SpeKernelArch::kScalar, "Default MV artifact unavailable");
    return FloatMvEntry<V, W, ext::scalar::spe_mv_v2<V, W, T, EPILOGUE_TYPE_NONE>>;
}

}  // namespace

Mv SelectFloatMv(uint64_t arch, DLDataType r_dtype, bool packed, int64_t nb, int64_t kb, bool perm_inner) {
    const int  id = static_cast<int>(r_dtype == core::dtype::kFloat16 ? artifacts::SpeKernelDType::kFloat16 :
                                                                        artifacts::SpeKernelDType::kFloat32);
    const auto selected =
        artifacts::SelectSpeMvNs(arch, id, id, id, EPILOGUE_TYPE_NONE, packed ? nb : 1, packed ? kb : 1, perm_inner)
            .arch;
    if (r_dtype == core::dtype::kFloat32) {
        return packed ? BindFloatMv<ext::Panel<const float, 16, 8, true>>(selected) :
                        BindFloatMv<ext::Panel<const float, 1, 1>>(selected);
    }
    return perm_inner ? BindFloatMv<ext::Panel<const _spe_fp16_, 32, 8, true>>(selected) :
           packed     ? BindFloatMv<ext::Panel<const _spe_fp16_, 32, 8>>(selected) :
                        BindFloatMv<ext::Panel<const _spe_fp16_, 1, 1>>(selected);
}

sk::spe_direct_conv2d_function_def SelectDirectKernel(uint64_t                   arch,
                                                      DLDataType                 input,
                                                      DLDataType                 output,
                                                      const std::array<int, 3> & block,
                                                      const std::array<int, 2> & kernel,
                                                      const std::array<int, 2> & strides,
                                                      size_t                     flags) {
    if (input == core::dtype::kFloat16 && output == input && block == std::array<int, 3>{ 16, 32, 8 }) {
        return sk::get_spe_direct_conv2d_function_v2<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                                     ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                                     PackedPtr<_spe_fp16_, Tile2D<1, 1>>>(arch, 1, kernel, strides,
                                                                                          { 1, 1 }, flags);
    }
    if (input != core::dtype::kInt8) {
        return nullptr;
    }
    const std::type_index operands = block == std::array<int, 3>{ 8, 16, 8 } ? DirectInt8Operands<8, 16, 8>(output) :
                                     block == std::array<int, 3>{ 16, 32, 16 } ?
                                                                               DirectInt8Operands<16, 32, 16>(output) :
                                                                               typeid(void);
    return sk::get_spe_direct_conv2d_quantize_function_v2(arch, operands, 1, kernel, strides, { 1, 1 }, flags);
}

// PIR stores block dimensions, including blocks emitted by older planners. The kernel factory
// decides whether the resulting operand types and epilogue are available on this architecture.
sk::spe_mmt4d_function_def SelectMmt4dKernel(uint64_t   arch,
                                             DLDataType input_type,
                                             DLDataType output_type,
                                             int64_t    mb,
                                             int64_t    nb,
                                             int64_t    kb,
                                             bool       perm_inner,
                                             size_t     epilogue) {
    static constexpr struct {
        int64_t                             mb, nb, kb;
        decltype(&MatrixForBlock<8, 16, 8>) select;
    } blocks[] = {
        { 4,  16, 8,  MatrixForBlock<4,  16, 8>  },
        { 8,  8,  8,  MatrixForBlock<8,  8,  8>  },
        { 8,  16, 8,  MatrixForBlock<8,  16, 8>  },
        { 8,  32, 8,  MatrixForBlock<8,  32, 8>  },
        { 16, 8,  8,  MatrixForBlock<16, 8,  8>  },
        { 16, 32, 8,  MatrixForBlock<16, 32, 8>  },
        { 16, 32, 16, MatrixForBlock<16, 32, 16> },
        { 32, 32, 16, MatrixForBlock<32, 32, 16> },
        { 32, 32, 32, MatrixForBlock<32, 32, 32> },
    };

    for (const auto & block : blocks) {
        if (block.mb == mb && block.nb == nb && block.kb == kb) {
            return block.select(arch, input_type, output_type, perm_inner, epilogue);
        }
    }
    return nullptr;
}

sk::spe_mmt4d_add_function_def SelectMmt4dAddKernel(uint64_t   arch,
                                                    DLDataType input_type,
                                                    DLDataType output_type,
                                                    int64_t    mb,
                                                    int64_t    nb,
                                                    int64_t    kb,
                                                    bool       perm_inner,
                                                    size_t     epilogue) {
    static constexpr struct {
        int64_t                                mb, nb, kb;
        decltype(&MatrixAddForBlock<8, 16, 8>) select;
    } blocks[] = {
        { 8,  16, 8,  MatrixAddForBlock<8,  16, 8>  },
        { 8,  32, 8,  MatrixAddForBlock<8,  32, 8>  },
        { 16, 32, 8,  MatrixAddForBlock<16, 32, 8>  },
        { 16, 32, 16, MatrixAddForBlock<16, 32, 16> },
        { 32, 32, 16, MatrixAddForBlock<32, 32, 16> },
    };

    for (const auto & block : blocks) {
        if (block.mb == mb && block.nb == nb && block.kb == kb) {
            return block.select(arch, input_type, output_type, perm_inner, epilogue);
        }
    }
    return nullptr;
}

namespace {

namespace ske = mlir::speir::spekernel_ext;

int ToSpeKernelDType(DLDataType dtype) {
    using cinn::backends::SpeKernelDType;
    if (dtype == core::dtype::kFloat32) {
        return static_cast<int>(SpeKernelDType::kFloat32);
    }
    if (dtype == core::dtype::kFloat16) {
        return static_cast<int>(SpeKernelDType::kFloat16);
    }
    if (dtype == core::dtype::kInt8) {
        return static_cast<int>(SpeKernelDType::kInt8);
    }
    if (dtype == core::dtype::kInt32) {
        return static_cast<int>(SpeKernelDType::kInt32);
    }
    return static_cast<int>(SpeKernelDType::kUnknown);
}

std::type_index DenseOutputViewType(DLDataType dtype) {
    if (dtype == core::dtype::kFloat32) {
        return typeid(PackedPtr<float, Tile2D<1, 1>>);
    }
    if (dtype == core::dtype::kFloat16) {
        return typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>);
    }
    if (dtype == core::dtype::kInt8) {
        return typeid(PackedPtr<int8_t, Tile2D<1, 1>>);
    }
    if (dtype == core::dtype::kInt32) {
        return typeid(PackedPtr<int32_t, Tile2D<1, 1>>);
    }
    return typeid(void);
}

template <typename T, int MB, int NB, int KB>
ske::spe_mmt4d_kchunk_acc_artifact LookupMmt4dKChunkAcc(uint64_t arch, bool perm_inner) {
    if (perm_inner) {
        return ske::get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<T, Tile2D<MB, KB>>,
                                                      ConstPackedPtr<T, Tile2D_T<NB, KB>>>(arch);
    }
    return ske::get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D<NB, KB>>>(
        arch);
}

template <int MB, int NB, int KB>
ske::spe_mmt4d_kchunk_acc_artifact Mmt4dKChunkAccForBlock(uint64_t arch, DLDataType input_type, bool perm_inner) {
    if (input_type == core::dtype::kFloat32) {
        return LookupMmt4dKChunkAcc<float, MB, NB, KB>(arch, perm_inner);
    }
    if (input_type == core::dtype::kFloat16) {
        return LookupMmt4dKChunkAcc<_spe_fp16_, MB, NB, KB>(arch, perm_inner);
    }
    if (input_type == core::dtype::kInt8 && !perm_inner) {
        return LookupMmt4dKChunkAcc<int8_t, MB, NB, KB>(arch, false);
    }
    return {};
}

bool SupportsDenseResidualAddEpilogue(int in_dtype, int out_dtype, size_t epilogue) {
    using cinn::backends::SpeKernelDType;
    if (in_dtype == static_cast<int>(SpeKernelDType::kInt8)) {
        if (out_dtype == static_cast<int>(SpeKernelDType::kInt8)) {
            return epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT ||
                   epilogue == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT;
        }
        if (out_dtype == static_cast<int>(SpeKernelDType::kFloat32) ||
            out_dtype == static_cast<int>(SpeKernelDType::kFloat16)) {
            return epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT ||
                   epilogue == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT;
        }
        return false;
    }
    if (in_dtype == static_cast<int>(SpeKernelDType::kFloat16) && out_dtype == in_dtype) {
        return epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP || epilogue == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP;
    }
    if (in_dtype == static_cast<int>(SpeKernelDType::kFloat32) && out_dtype == in_dtype) {
        return epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    }
    return false;
}

uint8_t BaselineMmt4dArch(uint64_t arch,
                          int      in_dtype,
                          int      out_dtype,
                          int      mb,
                          int      nb,
                          int      kb,
                          bool     perm_inner,
                          size_t   epilogue,
                          bool     residual_add) {
    using cinn::backends::SpeKernelArch;
    using cinn::backends::SpeKernelDType;
    using cinn::backends::SpeKernelTarget;
    const SpeKernelTarget target(arch);
    try {
        if (residual_add) {
            if (in_dtype == static_cast<int>(SpeKernelDType::kInt8)) {
                return static_cast<uint8_t>(cinn::backends::SelectSpeMmt4dAddQuantizeNs(target, in_dtype, in_dtype,
                                                                                        out_dtype, mb, nb, kb, epilogue)
                                                .arch);
            }
            return static_cast<uint8_t>(cinn::backends::SelectSpeMmt4dAddNs(target, in_dtype, in_dtype, out_dtype, mb,
                                                                            nb, kb, perm_inner, epilogue)
                                            .arch);
        }
        if (in_dtype == static_cast<int>(SpeKernelDType::kInt8)) {
            return static_cast<uint8_t>(
                cinn::backends::SelectSpeMmt4dQuantizeNs(target, in_dtype, in_dtype, out_dtype, mb, nb, kb, epilogue)
                    .arch);
        }
        const auto ns =
            cinn::backends::SelectSpeMmt4dNs(target, in_dtype, in_dtype, out_dtype, mb, nb, kb, perm_inner, epilogue);
        return static_cast<uint8_t>(ns.arch);
    } catch (const std::invalid_argument &) {
        return static_cast<uint8_t>(SpeKernelArch::kScalar);
    }
}

uint8_t BaselineDirectConv2dArch(uint64_t arch,
                                 int      in_dtype,
                                 int      out_dtype,
                                 int      mb,
                                 int      nb,
                                 int      kb,
                                 int      kh,
                                 int      kw,
                                 int      sh,
                                 int      sw,
                                 size_t   epilogue) {
    using cinn::backends::SpeKernelArch;
    using cinn::backends::SpeKernelDType;
    using cinn::backends::SpeKernelTarget;
    const SpeKernelTarget target(arch);
    try {
        if (in_dtype == static_cast<int>(SpeKernelDType::kInt8)) {
            return static_cast<uint8_t>(cinn::backends::SelectSpeDirectConv2dQuantizeNs(target, in_dtype, out_dtype, mb,
                                                                                        nb, kb, kh, kw, sh, sw,
                                                                                        static_cast<int>(epilogue))
                                            .arch);
        }
        return static_cast<uint8_t>(cinn::backends::SelectSpeDirectConv2dNs(target, in_dtype).arch);
    } catch (const std::invalid_argument &) {
        return static_cast<uint8_t>(SpeKernelArch::kScalar);
    }
}

}  // namespace

DenseKChunkKernels SelectMmt4dKChunkKernels(uint64_t   arch,
                                            DLDataType input_type,
                                            DLDataType output_type,
                                            int64_t    mb,
                                            int64_t    nb,
                                            int64_t    kb,
                                            bool       perm_inner,
                                            size_t     epilogue,
                                            int        im2col_spatial_rank,
                                            bool       residual_add) {
    DenseKChunkKernels out{};
    const int          in_dt  = ToSpeKernelDType(input_type);
    const int          out_dt = ToSpeKernelDType(output_type);
    if (in_dt == static_cast<int>(cinn::backends::SpeKernelDType::kUnknown) ||
        out_dt == static_cast<int>(cinn::backends::SpeKernelDType::kUnknown)) {
        return out;
    }
    if (residual_add && !SupportsDenseResidualAddEpilogue(in_dt, out_dt, epilogue)) {
        return out;
    }

    static constexpr struct {
        int64_t                                     mb, nb, kb;
        decltype(&Mmt4dKChunkAccForBlock<8, 16, 8>) select;
    } blocks[] = {
        { 4,  16, 8,  Mmt4dKChunkAccForBlock<4,  16, 8>  },
        { 8,  8,  8,  Mmt4dKChunkAccForBlock<8,  8,  8>  },
        { 8,  16, 8,  Mmt4dKChunkAccForBlock<8,  16, 8>  },
        { 8,  32, 8,  Mmt4dKChunkAccForBlock<8,  32, 8>  },
        { 16, 8,  8,  Mmt4dKChunkAccForBlock<16, 8,  8>  },
        { 16, 32, 8,  Mmt4dKChunkAccForBlock<16, 32, 8>  },
        { 16, 32, 16, Mmt4dKChunkAccForBlock<16, 32, 16> },
    };

    ske::spe_mmt4d_kchunk_acc_artifact acc_art{};
    for (const auto & block : blocks) {
        if (block.mb == mb && block.nb == nb && block.kb == kb) {
            acc_art = block.select(arch, input_type, perm_inner);
            break;
        }
    }
    if (!acc_art.fn) {
        return out;
    }
    // Acceleration tier gate: never drop from IME1/IME2/RVV to a lower tier.
    const uint8_t base_arch = BaselineMmt4dArch(arch, in_dt, out_dt, static_cast<int>(mb), static_cast<int>(nb),
                                                static_cast<int>(kb), perm_inner, epilogue, residual_add);
    if (acc_art.arch < base_arch) {
        return out;
    }

    const auto fin_art = ske::get_spe_dense_epilogue_finalize_function(arch, acc_art.acc_type,
                                                                       DenseOutputViewType(output_type), epilogue);
    if (!fin_art.fn) {
        return out;
    }

    if (im2col_spatial_rank == 1 || im2col_spatial_rank == 2) {
        const auto im2col_art = ske::get_spe_im2col_pack_kslice_2d_function(arch, PackTileLayout(input_type, mb, kb));
        if (!im2col_art.fn) {
            return out;
        }
        out.im2col_pack = im2col_art.fn;
    } else if (im2col_spatial_rank == 3) {
        const auto im2col_art = ske::get_spe_im2col_pack_kslice_3d_function(arch, PackTileLayout(input_type, mb, kb));
        if (!im2col_art.fn) {
            return out;
        }
        out.im2col_pack_3d = im2col_art.fn;
    } else if (im2col_spatial_rank != 0) {
        return out;
    }

    out.mmt4d_acc      = acc_art.fn;
    out.finalize       = fin_art.fn;
    out.acc_tile_bytes = acc_art.acc_tile_bytes;
    out.available      = true;
    return out;
}

DenseKChunkKernels SelectDirectConv2dKChunkKernels(uint64_t   arch,
                                                   DLDataType input_type,
                                                   DLDataType output_type,
                                                   int64_t    mb,
                                                   int64_t    nb,
                                                   int64_t    kb,
                                                   int64_t    kh,
                                                   int64_t    kw,
                                                   int64_t    sh,
                                                   int64_t    sw,
                                                   size_t     epilogue) {
    DenseKChunkKernels out{};
    const bool         is_3x3 = (kh == 3 && kw == 3);
    const bool         is_1xn = (kh == 1 && (kw == 3 || kw == 5 || kw == 7 || kw == 11));
    if ((!is_3x3 && !is_1xn) || sh != 1 || sw != 1) {
        return out;
    }
    const int in_dt  = ToSpeKernelDType(input_type);
    const int out_dt = ToSpeKernelDType(output_type);
    if (in_dt == static_cast<int>(cinn::backends::SpeKernelDType::kUnknown) ||
        out_dt == static_cast<int>(cinn::backends::SpeKernelDType::kUnknown)) {
        return out;
    }

    std::type_index operands = typeid(void);
    if (input_type == core::dtype::kFloat16 && mb == 16 && nb == 32 && kb == 8 && is_3x3) {
        operands =
            typeid(std::tuple<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>, ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>>);
    } else if (input_type == core::dtype::kInt8 && mb == 16 && nb == 32 && kb == 16) {
        operands = typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<16, 16>>, ConstPackedPtr<int8_t, Tile2D<32, 16>>>);
    } else if (input_type == core::dtype::kInt8 && mb == 8 && nb == 16 && kb == 8) {
        operands = typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>>);
    }
    if (operands == typeid(void)) {
        return out;
    }
    const auto acc_art = ske::get_spe_direct_conv2d_kchunk_acc_function(
        arch, operands, { static_cast<int>(kh), static_cast<int>(kw) }, { static_cast<int>(sh), static_cast<int>(sw) });
    if (!acc_art.fn) {
        return out;
    }
    const uint8_t base_arch = BaselineDirectConv2dArch(arch, in_dt, out_dt, static_cast<int>(mb), static_cast<int>(nb),
                                                       static_cast<int>(kb), static_cast<int>(kh), static_cast<int>(kw),
                                                       static_cast<int>(sh), static_cast<int>(sw), epilogue);
    if (acc_art.arch < base_arch) {
        return out;
    }

    const auto fin_art = ske::get_spe_dense_epilogue_finalize_function(arch, acc_art.acc_type,
                                                                       DenseOutputViewType(output_type), epilogue);
    if (!fin_art.fn) {
        return out;
    }

    out.direct_acc     = acc_art.fn;
    out.finalize       = fin_art.fn;
    out.acc_tile_bytes = acc_art.acc_tile_bytes;
    out.available      = true;
    return out;
}

}  // namespace spacemit::operator_impl::detail
