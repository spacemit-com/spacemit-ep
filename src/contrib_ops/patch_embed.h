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

inline constexpr int64_t kMaxMergeDepth   = 8;
inline constexpr int64_t kMaxNormChannels = 16;

enum class PackMode : uint8_t {
    kGeneric                = 0,
    kDirectNchwF32ToI8Line  = 1,  // pw == kb
    kDirectNchwF32ToI8Plane = 2,  // ph * pw == kb && pw == 4
};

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
    bool    has_residual{ false };  // Fused same-shape residual Add operand present
    int64_t norm_count{ 0 };        // 0 = none, 1 = scalar affine, C = per-channel affine (UINT8 x only)
    float   norm_scale[kMaxNormChannels]{};
    float   norm_bias[kMaxNormChannels]{};
    int64_t merge_depth{ 0 };  // Number of [mh_i, mw_i] block-merge levels
    int64_t merge_h[kMaxMergeDepth]{};
    int64_t merge_w[kMaxMergeDepth]{};
    int64_t mh{ 1 };
    int64_t mw{ 1 };
    size_t  epilogue{ EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP };
    // Output rank/format: 0 = "NLC" [N, P, OC], 1 = "LC" [N*P, OC], 2 = "NHWC" [N, Hp, Wp, OC]
    int64_t output_kind{ 0 };
};

struct Kernels {
    spekernel::spe_pack_function_def      pack_a{ nullptr };
    spekernel::spe_mmt4d_function_def     matrix{ nullptr };
    spekernel::spe_mmt4d_add_function_def matrix_add{ nullptr };
    spekernel::spe_memcpy_function_def    copy{ nullptr };
};

struct Selection {
    Attributes      attributes{};
    DLDataType      compute_dtype{};
    DLDataType      out_dtype{};
    bool            is_int8{ false };
    bool            is_hp{ false };
    bool            is_dequant{ false };
    bool            hp_bias{ false };
    bool            use_hw_tcm{ false };
    const Kernels * kernels{ nullptr };
};

struct TensorViewMeta {
    int64_t rank{ 0 };
    int64_t dims[4]{};
    int64_t strides_bytes[4]{};
    int64_t row_stride{ 0 };
    bool    compact{ true };
};

struct Context {
    Attributes      attributes{};
    const Kernels * kernels{ nullptr };
    DLDataType      x_dtype{};
    DLDataType      compute_dtype{};
    DLDataType      out_dtype{};
    bool            is_int8{ false };
    bool            is_hp{ false };
    bool            is_dequant{ false };
    bool            hp_bias{ false };
    bool            fused_input_quant{ false };
    bool            use_fp16_norm_fma{ false };
    bool            use_hw_tcm{ false };
    bool            compact_io{ true };
    PackMode        pack_mode{ PackMode::kGeneric };
    int64_t         compute_bytes{ 0 };
    int64_t         out_bytes{ 0 };
    int64_t         bias_bytes_per_elem{ 4 };
    int64_t         scale_bytes_per_elem{ 4 };
    int64_t         bias_input_elems{ 0 };
    int64_t         scale_input_elems{ 0 };
    int64_t         corr_input_elems{ 0 };
    int64_t         batch{ 0 };
    int64_t         height{ 0 };
    int64_t         width{ 0 };
    int64_t         hp{ 0 };
    int64_t         wp{ 0 };
    int64_t         hb{ 0 };
    int64_t         wb{ 0 };
    int64_t         block_area{ 1 };
    int64_t         tokens_per_image{ 0 };
    int64_t         total_tokens{ 0 };
    int64_t         k{ 0 };
    int64_t         kc{ 0 };
    int64_t         nc{ 0 };
    int64_t         expected_input_count{ 0 };
    int64_t         residual_slot{ -1 };
    int64_t         quant_scale_slot{ -1 };
    int64_t         quant_corr_slot{ -1 };
    int64_t         quant_out_zp_slot{ -1 };
    int64_t         x_scale_slot{ -1 };
    int64_t         x_zp_slot{ -1 };
    int64_t         x_strides_bytes[4]{};
    TensorViewMeta  out_view{};
    TensorViewMeta  res_view{};
    int64_t         a_row_bytes{ 0 };
    int64_t         a_block_bytes{ 0 };
    int64_t         b_row_bytes{ 0 };
    int64_t         b_block_bytes{ 0 };
    int64_t         m_blocks{ 0 };
    int64_t         m_threads{ 1 };
    int64_t         n_threads{ 1 };
    int64_t         m_tile_blocks{ 1 };
    int64_t         n_tile_blocks{ 1 };
    bool            loop_nm{ false };
    bool            stage_b_in_tcm{ false };
    bool            stage_a_in_tcm{ false };
    bool            use_a_cache{ false };

    // Per-worker TCM scratch layout (used when use_hw_tcm && aligned shared >= tcm_bytes).
    size_t tcm_b_offset{ 0 };
    size_t tcm_a_offset{ 0 };
    size_t tcm_a_raw_offset{ 0 };
    size_t tcm_bias_offset{ 0 };
    size_t tcm_scale_offset{ 0 };
    size_t tcm_corr_offset{ 0 };
    size_t tcm_bytes{ 0 };

    // Per-worker DDR fallback + optional L2-resident packed-A cache layout.
    size_t ddr_a_offset{ 0 };
    size_t ddr_a_raw_offset{ 0 };
    size_t ddr_bias_offset{ 0 };
    size_t ddr_scale_offset{ 0 };
    size_t ddr_corr_offset{ 0 };
    size_t ddr_a_cache_offset{ 0 };
    size_t worker_bytes{ 0 };
};

static_assert(std::is_standard_layout_v<Context>);
static_assert(std::is_trivially_copyable_v<Context>);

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
                      workspace_detail::Prepared<Context> * result,
                      size_t                                shared_mem_bytes = 0);

void Forward(const Context &          context,
             const DLTensor * const * inputs,
             const DLTensor &         output,
             int64_t                  worker_id,
             int64_t                  worker_num,
             spert::SharedBufferView  shared,
             void *                   worker_workspace);

}  // namespace mlir::speir::speoperator::patch_embed_detail

namespace mlir::speir::speoperator {

int32_t PatchEmbedPrepare(SpineCompilerRuntimeContext * rt_ctx,
                          int64_t                       site,
                          const DLTensor *              inputs,
                          int64_t                       input_size,
                          const DLTensor *              outputs,
                          int64_t                       output_size,
                          const char *                  attributes);

void PatchEmbedForward(spert::Context * ctx,
                       void *           operator_ctx,
                       const DLTensor * inputs,
                       int64_t          input_size,
                       const DLTensor * outputs,
                       int64_t          output_size);

}  // namespace mlir::speir::speoperator
