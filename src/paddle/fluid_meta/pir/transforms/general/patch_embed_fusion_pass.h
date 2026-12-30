// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace pir {

/// Fuses non-overlapping 2D patch-embedding heads (Conv2d patchify, merged-patch
/// MatMul, and temporal-repeat merged-patch MatMul, together with optional UINT8
/// affine normalization LUT, FP32->FP16 input cast, NCHW->NHWC transpose, and
/// trailing spatial-to-token reshape/transpose) into semantic pd_op.patch_embed.
std::unique_ptr<::pir::Pass> CreatePatchEmbedFusionPass(int64_t * fused_count = nullptr);

}  // namespace pir
