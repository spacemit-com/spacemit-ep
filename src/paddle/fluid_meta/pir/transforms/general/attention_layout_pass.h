// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace pir {

// Canonicalizes attention and QKV head layouts to eliminate redundant
// intermediate transposes:
//   Rule 1: Reshape([..., N, ...inner...]) -> Transpose(move N to 0) ->
//           Split(axis=0, [1,...]) -> Squeeze/Reshape  ==>
//           Split(axis=-1, [inner_size, ...]) -> per-branch Reshape
//   Rule 2: Unmasked rank-4 pd_op.attention surrounded by head transposes
//           ([B,S,H,D] / [S,H,D] <-> [B,H,S,D]) ==>
//           rank-3 [B, S, H*D] pd_op.attention -> Reshape
class AttentionLayoutPass : public ::pir::Pass {
  public:
    AttentionLayoutPass();
    bool CanApplyOn(::pir::Operation * op) const override;
    void Run(::pir::Operation * op) override;
};

std::unique_ptr<::pir::Pass> CreateAttentionLayoutPass();

}  // namespace pir
