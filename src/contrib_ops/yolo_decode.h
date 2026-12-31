// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "core/core.h"
#include "spacemit_epc_core.h"
#include "spe_kernel_artifacts.h"

namespace mlir::speir::speoperator {
namespace yolo_decode_detail {
struct Selection {
    DLDataType                           dtype;
    bool                                 position_major;
    // Points into the process-wide registry. An empty function enables scalar fallback.
    const cinn::backends::SpeUnary2DFn * sigmoid;
};

// Geometry the fused path needs from the validated descriptors.
struct FusedGeometry {
    bool    position_major;  // raw axis order: false = NCW, true = NWC
    int64_t batch;
    int64_t features;        // F
    int64_t half;            // G/2 coordinate pairs, from the offset tensors
    int64_t grid;            // G = 2 * half, box channels of the output
    int64_t bins;            // X projection bins
    int64_t classes;         // C
    int64_t element_bytes;
    int64_t class_channel;   // grid * bins: first class channel in the raw tensor
};

// Geometry and pitches belong to this value, independently of the Selection object.
struct Context {
    bool                                 row_dense;
    FusedGeometry                        geometry;
    DLDataType                           dtype;
    int64_t                              shapes[7][4];
    int64_t                              strides_bytes[7][4];
    const cinn::backends::SpeUnary2DFn * sigmoid;
};

Selection    Select(DLDataType dtype, bool position_major);
const char * BindPlan(const Selection &, const DLTensor *, int64_t, const DLTensor *, int64_t, Context &);
void         Forward(const Context &,
                     const DLTensor *,
                     int64_t,
                     const DLTensor *,
                     int64_t,
                     int64_t                         worker_id,
                     int64_t                         workers,
                     const spert::SharedBufferView & shared);
}  // namespace yolo_decode_detail

// Prepare consumes metadata only (null bases); Forward borrows live storage
// and each worker's Spert shared buffer. The caller owns the prepared site.
int32_t YoloDecodePrepare(SpineCompilerRuntimeContext *,
                          int64_t,
                          const DLTensor *,
                          int64_t,
                          const DLTensor *,
                          int64_t,
                          const char *);
void    YoloDecodeForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);
}  // namespace mlir::speir::speoperator
