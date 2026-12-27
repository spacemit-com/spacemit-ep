// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "dlpack/dlpack.h"
#include "spe_kernel_cxx_v2.h"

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

std::type_index PackTileLayout(DLDataType dtype,
                               int64_t    rows,
                               int64_t    cols,
                               bool       perm_inner = false,
                               bool       perm_outer = false);

}  // namespace spacemit::operator_impl::detail
