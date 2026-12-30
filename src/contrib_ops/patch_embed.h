// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "contrib_ops/whole_operator_workspace.h"
#include "core/core.h"
#include "spe_kernel_cxx_v2.h"

namespace mlir::speir::speoperator::patch_embed_detail {

inline constexpr int64_t kMaxMergeDepth = 8;

struct Attributes {
    int64_t ph{ 0 };
    int64_t pw{ 0 };
    int64_t ic{ 0 };
    int64_t oc{ 0 };
    int64_t mb{ 0 };
    int64_t nb{ 0 };
    int64_t kb{ 0 };
    bool    perm_inner{ false };
    bool    nhwc{ true };           // true = NHWC (K-order HWC), false = NCHW (K-order CHW)
    bool    has_lut{ false };       // UINT8 pixel normalization LUT operand present
    bool    has_residual{ false };  // Fused same-shape residual Add operand present
    int64_t merge_depth{ 0 };       // Number of [mh_i, mw_i] block-merge levels
    int64_t merge_h[kMaxMergeDepth]{};
    int64_t merge_w[kMaxMergeDepth]{};
    int64_t mh{ 1 };
    int64_t mw{ 1 };
    size_t  epilogue{ EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP };
    // Output rank/format: 0 = "NLC" [N, P, OC], 1 = "LC" [N*P, OC], 2 = "NHWC" [N, Hp, Wp, OC]
    int64_t output_kind{ 0 };
};

struct Kernels {
    spekernel::spe_pack_function_def      pack_a;
    spekernel::spe_mmt4d_function_def     matrix;
    spekernel::spe_mmt4d_add_function_def matrix_add;
};

struct Selection {
    Attributes attributes{};
    DLDataType compute_dtype{};
    DLDataType out_dtype{};
    Kernels    kernels{};
};

struct TensorViewMeta {
    int64_t rank{ 0 };
    int64_t dims[4]{};
    int64_t strides_bytes[4]{};
    int64_t row_stride{ 0 };
    bool    compact{ true };
};

struct Context {
    Attributes     attributes{};
    Kernels        kernels{};
    DLDataType     x_dtype{};
    DLDataType     compute_dtype{};
    DLDataType     out_dtype{};
    int64_t        compute_bytes{ 0 };
    int64_t        out_bytes{ 0 };
    int64_t        batch{ 0 };
    int64_t        height{ 0 };
    int64_t        width{ 0 };
    int64_t        hp{ 0 };
    int64_t        wp{ 0 };
    int64_t        hb{ 0 };
    int64_t        wb{ 0 };
    int64_t        block_area{ 1 };
    int64_t        tokens_per_image{ 0 };
    int64_t        total_tokens{ 0 };
    int64_t        k{ 0 };
    int64_t        kc{ 0 };
    int64_t        nc{ 0 };
    int64_t        lut_rows{ 0 };
    int64_t        lut_slot{ -1 };
    int64_t        residual_slot{ -1 };
    int64_t        x_strides_bytes[4]{};
    TensorViewMeta out_view{};
    TensorViewMeta res_view{};
    int64_t        a_row_bytes{ 0 };
    int64_t        a_block_bytes{ 0 };
    int64_t        b_row_bytes{ 0 };
    int64_t        b_block_bytes{ 0 };
    int64_t        m_blocks{ 0 };
    int64_t        n_chunks{ 1 };
    int64_t        n_blocks_per_chunk{ 0 };
    int64_t        total_tasks{ 0 };
    size_t         a_raw_offset{ 0 };
    size_t         a_packed_offset{ 0 };
    size_t         bias_offset{ 0 };
    size_t         lut_offset{ 0 };
    size_t         worker_bytes{ 0 };
};

const char * Select(const Attributes & attributes,
                    DLDataType         compute_dtype,
                    DLDataType         out_dtype,
                    uint64_t           arch,
                    Selection *        out);

const char * BindPlan(const Selection &                     selection,
                      const DLTensor *                      inputs,
                      int64_t                               input_size,
                      const DLTensor &                      output,
                      int64_t                               workers,
                      workspace_detail::Prepared<Context> * result);

void Forward(const Context &          context,
             const DLTensor * const * inputs,
             const DLTensor &         output,
             int64_t                  worker_id,
             int64_t                  worker_num,
             spert::SharedBufferView  shared,
             void *                   workspace);

}  // namespace mlir::speir::speoperator::patch_embed_detail
