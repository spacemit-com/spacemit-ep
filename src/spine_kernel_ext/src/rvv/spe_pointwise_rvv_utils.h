// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <riscv_vector.h>

namespace mlir::speir::spekernel_ext::rvv::pointwise_detail {

// Half rounding midpoints are 0x1000 in the discarded 13 bits. Shift
// subnormal magnitudes into the first normal binade before testing them.
// The caller chooses the guard in FP32 ulps of the scaled value.
inline vbool16_t HalfRoundingBoundary(vfloat32m2_t magnitude, unsigned guard, size_t vl) {
    const auto scaled   = __riscv_vfadd_vf_f32m2_mu(__riscv_vmflt_vf_f32m2_b16(magnitude, 0x1p-14f, vl), magnitude,
                                                    magnitude, 0x1p-14f, vl);
    const auto low      = __riscv_vand_vx_u32m2(__riscv_vreinterpret_v_f32m2_u32m2(scaled), 0x1fff, vl);
    const auto distance = __riscv_vsub_vx_u32m2(low, 0x1000 - guard, vl);
    return __riscv_vmsleu_vx_u32m2_b16(distance, 2 * guard, vl);
}

}  // namespace mlir::speir::spekernel_ext::rvv::pointwise_detail
