// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <initializer_list>
#include <riscv_vector.h>

namespace mlir::speir::spekernel_ext::rvv::pointwise_detail {

// Chebyshev interpolation in two ranges. Use x + x*P(x*x) near zero
// (no cancellation) and 1 - erfc(x) in the tail. erf(4) rounds to 1.
inline vfloat32m4_t ErfF32(vfloat32m4_t x, size_t vl) {
    const auto a     = __riscv_vfabs_v_f32m4(x, vl);
    const auto small = __riscv_vmflt_vf_f32m4_b8(a, 1.f, vl);
    const auto u     = __riscv_vfmin_vf_f32m4(a, 1.f, vl);
    const auto z     = __riscv_vfmul_vv_f32m4(u, u, vl);
    // P(z) interpolates erf(sqrt(z))/sqrt(z) - 1 on [0, 1].
    auto       p     = __riscv_vfmv_v_f_f32m4(-9.667044571e-06f, vl);
    for (float c : { 0.0001126595903f, -0.0008484080406f, 0.005221031808f, -0.02686543073f, 0.112837825f,
                     -0.3761263847f, 0.1283791671f }) {
        p = __riscv_vfmadd_vv_f32m4(p, z, __riscv_vfmv_v_f_f32m4(c, vl), vl);
    }
    p = __riscv_vfmacc_vv_f32m4(u, u, p, vl);

    // Interpolate erfc(2 + t) on [-1, 2].
    const auto t = __riscv_vfsub_vf_f32m4(__riscv_vfmin_vf_f32m4(a, 4.f, vl), 2.f, vl);
    auto       q = __riscv_vfmv_v_f_f32m4(3.701029459e-07f, vl);
    for (float c : { -3.669206205e-06f, 1.234785384e-05f, -2.0908736e-06f, -0.0001000838642f, 0.0002571662443f,
                     4.914006895e-05f, -0.001586995093f, 0.003378520743f, -0.0004606461343f, -0.01308887854f,
                     0.03444518884f, -0.04822298854f, 0.04133395972f, -0.02066698535f, 0.004677735029f }) {
        q = __riscv_vfmadd_vv_f32m4(q, t, __riscv_vfmv_v_f_f32m4(c, vl), vl);
    }
    auto y = __riscv_vmerge_vvm_f32m4(__riscv_vfrsub_vf_f32m4(q, 1.f, vl), p, small, vl);
    // vfmin discards NaNs. Recover them and the sign bit of negative zero.
    y      = __riscv_vfmerge_vfm_f32m4(y, NAN, __riscv_vmfne_vv_f32m4_b8(x, x, vl), vl);
    return __riscv_vfsgnj_vv_f32m4(y, x, vl);
}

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
