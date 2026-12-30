// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <set>

namespace pir {

// Optional bindings run after structural rewrites and the requested inference.
// RuntimeMatmul binds an unpacked RHS to an output Q. It does not authorize
// consuming a dynamic activation or inserting a new activation quantizer.
enum class QdqBinding { RealConv, RealMatmul, RuntimeMatmul, Reduction, Normalization, ExtendedPointwise };

struct QdqPolicy {
    bool fuse{true};
    bool transport_max{false};
    // Also controls scaled MatMulInteger legalization when fusion is disabled.
    bool dynamic_matmul{false};
    std::set<QdqBinding> bindings;
    // A fused producer may use its native requantization instead of explicit ONNX division.
    bool allow_native_requantization{false};
};

}  // namespace pir
