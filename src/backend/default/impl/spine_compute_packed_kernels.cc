// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/spine_compute_packed_kernels.h"

#include "spacemit_ep_core.h"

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

}  // namespace spacemit::operator_impl::detail
