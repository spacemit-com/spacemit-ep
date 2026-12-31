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
namespace rotary_embedding_detail {
// Shared by the Default and whole-operator paths. Callers own their tensor
// descriptors, prepared metadata and invocation scratch.
struct Attributes {
    int64_t heads{}, interleaved{}, rotary{};
};

struct Geometry {
    int64_t batch, heads, sequence, dimension, rotary;
};

struct Kernels {
    pointwise::Binary                            multiply, add, subtract;
    spekernel::spe_permute_3d_function_def       permute;
    spekernel::spe_memcpy_function_def           copy;
    spekernel_ext::spe_rotary_non_interleaved_fn rotary_non_interleaved;
};

struct Context {
    Attributes      attributes;
    Geometry        geometry;
    DLDataType      dtype;
    int64_t         ranks[4], shapes[4][4], strides_bytes[4][4];
    const Kernels * kernels;
};

// BindPlan copies attributes and the process-lifetime kernel reference into
// the prepared context. The Selection itself may be temporary.
struct Selection {
    Attributes      attributes;
    DLDataType      dtype;
    const Kernels * kernels;
};

Selection    Select(const Attributes & attributes, DLDataType dtype, uint64_t arch);
const char * BindPlan(const Selection &                     selection,
                      const DLTensor *                      inputs,
                      int64_t                               input_size,
                      const DLTensor *                      outputs,
                      int64_t                               output_size,
                      uint32_t                              workers,
                      size_t                                preferred_budget,
                      workspace_detail::Prepared<Context> * result);

// Unified metadata, kernel selection, and per-worker workspace preparation
// shared by Default and contrib/EPC entry points.
const char * PreparePlan(const DLTensor *                      inputs,
                         int64_t                               input_size,
                         const DLTensor *                      outputs,
                         int64_t                               output_size,
                         const Attributes &                    attributes,
                         uint64_t                              arch,
                         uint32_t                              workers,
                         size_t                                preferred_budget,
                         workspace_detail::Prepared<Context> * result);

bool CanUseScratch(const Context & context, size_t aligned_bytes);

void Forward(const Context &          context,
             const DLTensor * const * inputs,
             const DLTensor &         output,
             int64_t                  begin,
             int64_t                  end,
             spert::SharedBufferView  scratch);
}  // namespace rotary_embedding_detail

int32_t RotaryEmbeddingPrepare(SpineCompilerRuntimeContext *,
                               int64_t,
                               const DLTensor *,
                               int64_t,
                               const DLTensor *,
                               int64_t,
                               const char *);
void    RotaryEmbeddingForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);
}  // namespace mlir::speir::speoperator
