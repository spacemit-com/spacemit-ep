// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace pir {

// Fuses full half-rotate Rotary Position Embedding subgraphs:
//   Add(Mul(x, cos_full), Mul(Concat(Neg|Mul(-1)(hi), lo, axis=-1), sin_full))
// into native pd_op.rotary_embedding (interleaved=0) after proving bit-exact
// last-axis half duplication on both cos_full and sin_full independently.
class RotaryEmbeddingFusionPass : public ::pir::Pass {
  public:
    RotaryEmbeddingFusionPass();
    bool CanApplyOn(::pir::Operation * op) const override;
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateRotaryEmbeddingFusionPass();

}  // namespace pir
