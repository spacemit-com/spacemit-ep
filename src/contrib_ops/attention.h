// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "contrib_ops/pointwise_kernels.h"
#include "contrib_ops/whole_operator_workspace.h"
#include "core/core.h"
#include "spacemit_epc_core.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_func_types.h"

namespace mlir::speir::speoperator {
namespace attention_detail {
// Shared by the Default and whole-operator paths. Callers own their tensor
// descriptors, prepared metadata and invocation scratch.
struct Attributes {
    int64_t heads{};
    float   q_scale{ 1 }, k_scale{ 1 }, v_scale{ 1 }, qk_scale{ 1 };
};

struct Kernels {
    int64_t                                        mb{}, nb{}, kb{};
    spekernel::spe_pack_function_def               pack_a, pack_k, pack_v;
    spekernel::spe_mmt4d_function_def              gemm;
    pointwise::Softmax                             softmax{};
    pointwise::Binary                              scale{}, add_mask{};
    spekernel::spe_memcpy2d_function_def           copy;
    bool                                           value_nk_view{};
    spekernel_ext::spe_mmt4d_kchunk_acc_fn         pv_acc{ nullptr };
    int64_t                                        acc_tile_bytes{};
    spekernel_ext::spe_flash_online_softmax_f16_fn flash_online_softmax{ nullptr };
    spekernel_ext::spe_flash_acc_rescale_f32_fn    flash_acc_rescale{ nullptr };
    spekernel_ext::spe_flash_acc_finalize_f16_fn   flash_acc_finalize{ nullptr };
    spekernel_ext::spe_flash_pack_v_f16_fn         flash_pack_v{ nullptr };
    spekernel_ext::spe_flash_pv_acc_fn             flash_pv_acc{ nullptr };
};

struct Context {
    Attributes attributes;
    int64_t    rank, batch, sequence, qk_dimension, value_dimension;
    DLDataType dtype;
    int64_t    shapes[4][4];
    int64_t    mask_count, mask_ranks[2], mask_shapes[2][4], mask_strides_bytes[2][4], broadcast_strides_bytes[2][4];
    int64_t    strides_bytes[4][4];
    const Kernels * kernels;
};

// BindPlan copies attributes and the process-lifetime kernel reference into
// the prepared context. The Selection itself may be temporary.
struct Selection {
    Attributes      attributes;
    DLDataType      dtype;
    const Kernels * kernels;
    bool            swin;
};

Selection    Select(const Attributes & attributes, DLDataType dtype, uint64_t arch, int64_t vector_bits, bool swin);
const char * BindPlan(const Selection &                     selection,
                      const DLTensor *                      inputs,
                      int64_t                               input_size,
                      const DLTensor *                      outputs,
                      int64_t                               output_size,
                      bool                                  plan_workspace,
                      workspace_detail::Prepared<Context> * result);

// TCM-resident strip-mined FP16 FlashAttention plan (lock-free, zero shared
// DDR workspace, zero grid barriers). A zero br keeps the existing Packed /
// Cooperative / Reference path.
struct FlashPlan {
    int64_t br{}, bc{}, m_sub{};
    size_t  q_packed{}, o_acc{}, k_tile{}, v_tile{}, scores_sub{}, p_packed_sub{};
    size_t  scale_stage{}, m_buf{}, l_buf{}, alpha_sub{}, pad{}, bytes{};
};

FlashPlan PlanFlash(const Context &, int64_t workers, size_t capacity);
void      ForwardFlash(const Context &,
                       const FlashPlan &,
                       const DLTensor *        inputs,
                       int64_t                 input_size,
                       const DLTensor *        output,
                       int64_t                 worker,
                       int64_t                 workers,
                       spert::SharedBufferView scratch,
                       spert::SharedBufferView external);

// Default can split one head across a synchronized grid. A zero row count
// keeps the independent Forward path, including for the whole-operator ABI.
struct CooperativePlan {
    int64_t rows{};
    size_t  packed_q{}, staged_q{}, softmax{}, packed_p{}, local_bytes{}, pad{}, worker_bytes{};
    size_t  scores{}, shared_bytes{};
};

CooperativePlan PlanCooperative(const Context &, int64_t workers, size_t capacity);
void            ForwardCooperative(const Context &,
                                   const CooperativePlan &,
                                   const DLTensor * inputs,
                                   int64_t          input_size,
                                   const DLTensor * output,
                                   spert::Context &,
                                   void * shared,
                                   void * local);

// Unified metadata, kernel selection, and per-worker workspace preparation
// shared by Default and contrib/EPC entry points.
const char * PreparePlan(const DLTensor *,
                         int64_t,
                         const DLTensor *,
                         int64_t,
                         const char *,
                         bool                                  swin,
                         uint64_t                              arch,
                         int64_t                               vector_bits,
                         bool                                  plan_workspace,
                         workspace_detail::Prepared<Context> * result);

int32_t Prepare(SpineCompilerRuntimeContext *,
                int64_t,
                const DLTensor *,
                int64_t,
                const DLTensor *,
                int64_t,
                const char *,
                bool swin);

void Forward(const Context &,
             const DLTensor *,
             int64_t,
             const DLTensor *,
             int64_t,
             int64_t                 worker,
             int64_t                 workers,
             spert::SharedBufferView shared,
             spert::SharedBufferView external);

void Forward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t, bool swin);
}  // namespace attention_detail

int32_t AttentionPrepare(SpineCompilerRuntimeContext *,
                         int64_t,
                         const DLTensor *,
                         int64_t,
                         const DLTensor *,
                         int64_t,
                         const char *);
void    AttentionForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);

int32_t SwinAttentionPrepare(SpineCompilerRuntimeContext *,
                             int64_t,
                             const DLTensor *,
                             int64_t,
                             const DLTensor *,
                             int64_t,
                             const char *);
void    SwinAttentionForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);
}  // namespace mlir::speir::speoperator
