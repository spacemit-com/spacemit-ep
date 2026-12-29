// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "dlpack/dlpack.h"
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl::detail {

using Mv = void (*)(const void *, const void *, const void *, void *, int64_t, int64_t, void *);
Mv SelectFloatMv(uint64_t arch, DLDataType dtype, bool packed, int64_t nb, int64_t kb, bool perm_inner);
mlir::speir::spekernel::spe_direct_conv2d_function_def SelectDirectKernel(uint64_t                   arch,
                                                                          DLDataType                 input,
                                                                          DLDataType                 output,
                                                                          const std::array<int, 3> & block,
                                                                          const std::array<int, 2> & kernel,
                                                                          const std::array<int, 2> & strides,
                                                                          size_t                     flags);

struct DenseKChunkKernels {
    mlir::speir::spekernel_ext::spe_mmt4d_kchunk_acc_fn         mmt4d_acc{ nullptr };
    mlir::speir::spekernel_ext::spe_direct_conv2d_kchunk_acc_fn direct_acc{ nullptr };
    mlir::speir::spekernel_ext::spe_dense_epilogue_finalize_fn  finalize{ nullptr };
    mlir::speir::spekernel_ext::spe_im2col_pack_kslice_2d_fn    im2col_pack{ nullptr };
    mlir::speir::spekernel_ext::spe_im2col_pack_kslice_3d_fn    im2col_pack_3d{ nullptr };
    int64_t                                                     acc_tile_bytes{ 0 };
    bool                                                        available{ false };
};

mlir::speir::spekernel::spe_mmt4d_function_def SelectMmt4dKernel(uint64_t   arch,
                                                                 DLDataType input_type,
                                                                 DLDataType output_type,
                                                                 int64_t    mb,
                                                                 int64_t    nb,
                                                                 int64_t    kb,
                                                                 bool       perm_inner,
                                                                 size_t     epilogue);

mlir::speir::spekernel::spe_mmt4d_add_function_def SelectMmt4dAddKernel(uint64_t   arch,
                                                                        DLDataType input_type,
                                                                        DLDataType output_type,
                                                                        int64_t    mb,
                                                                        int64_t    nb,
                                                                        int64_t    kb,
                                                                        bool       perm_inner,
                                                                        size_t     epilogue);

// Select K-chunk accumulation + single-shot finalize (+ optional fused 1D/2D/3D
// im2col+pack K-slice when `im2col_spatial_rank` is 1, 2, or 3) artifacts for
// MMT4D (with optional fused residual add). Applies the zero-regression
// acceleration gate: available is true only when the returned kchunk kernel's
// arch is at least as fast as the baseline MMT4D kernel on `arch`.
DenseKChunkKernels SelectMmt4dKChunkKernels(uint64_t   arch,
                                            DLDataType input_type,
                                            DLDataType output_type,
                                            int64_t    mb,
                                            int64_t    nb,
                                            int64_t    kb,
                                            bool       perm_inner,
                                            size_t     epilogue,
                                            int        im2col_spatial_rank = 0,
                                            bool       residual_add        = false);

// Select IC-chunk accumulation + single-shot finalize artifacts for 3x3 s1
// DirectConv2D and 1x{3,5,7,11} s1 DirectConv1D with the zero-regression gate.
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
                                                   size_t     epilogue);

std::type_index PackTileLayout(DLDataType dtype,
                               int64_t    rows,
                               int64_t    cols,
                               bool       perm_inner = false,
                               bool       perm_outer = false);

}  // namespace spacemit::operator_impl::detail
