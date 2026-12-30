// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Ported from upstream paddle/fluid/pir/transforms/general/identity_op_clean_pass.cc,
// adapted to the stub pd_op dialect. Removes identity ops: same-dtype cast and
// single-input concat.

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {

/// Removes identity operations (useless cast / concat / 1-output split) that
/// pass their input through unchanged. When `preserve_direct_port_copy` is
/// true (used prior to ExternalPortCopyPass), skips folding single-input
/// Concat and 1-output Split ops that touch a graph input or exported output so
/// ExternalPortCopyPass can materialize the required boundary CopyOp.
class IdentityOpCleanPass : public ::pir::Pass {
  public:
    explicit IdentityOpCleanPass(bool preserve_direct_port_copy = false);

  protected:
    void Run(::pir::Operation * op) override;

  private:
    bool preserve_direct_port_copy_{ false };
};

std::unique_ptr<::pir::Pass> CreateIdentityOpCleanPass(bool preserve_direct_port_copy = false);

}  // namespace pir
