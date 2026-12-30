// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include "paddle/pir/include/pass/pass.h"

namespace pir {

// Push contiguous demand through independent axes of pure operations.
std::unique_ptr<Pass> CreateSlicePropagationPass();

}  // namespace pir
