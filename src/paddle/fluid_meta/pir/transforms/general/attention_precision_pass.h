// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace pir {
// Lower precision inside closed quantized Attention boundaries, and optionally
// cast FP32 Attention/SwinAttention operations to FP16 when requested by
// dense accuracy policy (SPACEMIT_EP_DENSE_ACCURACY_LEVEL=1).
// When `expand_fp16_region` is also enabled (Default consumer capability),
// eliminates redundant boundary casts across bit-equivalent layout/view/Split
// chains, immediate private bound real-output INT8 MatMul epilogues, and
// downstream FP16 DynamicQuantizeLinear without crossing arithmetic ops
// (Multiply/Divide/RotaryEmbedding).
class AttentionPrecisionPass : public ::pir::Pass {
  public:
    explicit AttentionPrecisionPass(bool cast_fp32_to_fp16  = false,
                                    bool move_casts         = false,
                                    bool expand_fp16_region = false);
    void Run(::pir::Operation * op) override;

  private:
    bool cast_fp32_to_fp16_{ false };
    bool move_casts_{ false };
    bool expand_fp16_region_{ false };
};

std::unique_ptr<::pir::Pass> CreateAttentionPrecisionPass(bool cast_fp32_to_fp16  = false,
                                                          bool move_casts         = false,
                                                          bool expand_fp16_region = false);

// Post-ExtendedQdq narrow cleanup for Default consumer: folds bit-exact
// `F16 -> Cast(F32) -> [private views] -> DynamicQuantizeLinear` into
// `F16 -> [views(F16)] -> DynamicQuantizeLinear`.
std::unique_ptr<::pir::Pass> CreateHalfDynamicQuantizeCleanPass();
}  // namespace pir
