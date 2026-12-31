// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Specialize semantic Conv and MatMul operations and prepare packed weights.
// Hardware blocking comes from TargetCapabilities. The policy below determines
// which algorithms and preparation contracts may be used.

#pragma once

#include <memory>

#include "paddle/cinn/common/target.h"
#include "paddle/pir/include/pass/pass.h"

namespace cinn::dialect::ir {

struct OpSpecializationPolicy {
    // The 2D tile schedule needs concrete geometry to size per-core scratch.
    enum class ConvTransposePlan { kStatic2dTcm, kRuntimeNd };
    ConvTransposePlan conv_transpose{ConvTransposePlan::kStatic2dTcm};
    bool real_conv_transpose_output{false};
    bool dynamic_zero_point{false};
    bool fp32_conv_reduction{false};
    enum class DeformConvPlan { kDisabled, kNative, kFloat32 };
    DeformConvPlan deform_conv2d{DeformConvPlan::kDisabled};
    bool patch_embed{false};

    struct Matmul {
        bool promote_vectors{false};
        bool prepacked_transpose_a{false};
        bool require_fixed_positive_rhs{false};
        bool require_quantized_initializer{false};
    } matmul;
};

std::unique_ptr<::pir::Pass> CreateOpSpecializationPass(const common::Target & target,
                                                        bool disable_float16_epilogue = false,
                                                        OpSpecializationPolicy policy = {});

}  // namespace cinn::dialect::ir
