// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spe_mv_quantized.h"

namespace mlir::speir::spekernel_ext::detail {

// IME1 computes 4x4x8, IME2 computes 8x8x16. Load the vector into row zero
// of A, and use four consecutive registers of a packed B panel. Only row
// zero in each accumulator pair is stored, to a full NB-element scratch row.
// The last short K tile reads just the live vector bytes and clears the rest.
template <int64_t NB, int64_t KB>
inline void ImeMvDot(const int8_t * x, const int8_t * w, int64_t k, int64_t, int32_t * out) {
    static_assert((NB == 16 && KB == 8) || (NB == 32 && KB == 16));
    constexpr int64_t lanes = NB / 4;
    __asm__ volatile(
        "vsetvli t0, zero, e32, m2, ta, ma\n\t"
        "vmv.v.i v8,  0\n\t"
        "vmv.v.i v10, 0\n\t"
        "vmv.v.i v12, 0\n\t"
        "vmv.v.i v14, 0\n\t"
        "vsetvli t0, zero, e8, m1, tu, mu\n\t"
        "1:\n\t"
        "li t1, %[kb]\n\t"
        "bge %[k], t1, 2f\n\t"
        "mv t1, %[k]\n\t"
        "vmv.v.i v0, 0\n\t"
        "2:\n\t"
        "vsetvli zero, t1, e8, m1, tu, mu\n\t"
        "vle8.v v0, (%[x])\n\t"
        "add %[x], %[x], t1\n\t"
        "vsetvli t0, zero, e8, m1, tu, mu\n\t"
        "vle8.v v1, (%[w])\n\t"
        "addi %[w], %[w], %[chunk]\n\t"
        "vle8.v v2, (%[w])\n\t"
        "addi %[w], %[w], %[chunk]\n\t"
        "vle8.v v3, (%[w])\n\t"
        "addi %[w], %[w], %[chunk]\n\t"
        "vle8.v v4, (%[w])\n\t"
        "addi %[w], %[w], %[chunk]\n\t"
        ".if %[kb] == 16\n\t"
        "smt.vmadot v8,  v0, v1, i8\n\t"
        "smt.vmadot v10, v0, v2, i8\n\t"
        "smt.vmadot v12, v0, v3, i8\n\t"
        "smt.vmadot v14, v0, v4, i8\n\t"
        ".else\n\t"
        "smt.vmadot v8,  v0, v1\n\t"
        "smt.vmadot v10, v0, v2\n\t"
        "smt.vmadot v12, v0, v3\n\t"
        "smt.vmadot v14, v0, v4\n\t"
        ".endif\n\t"
        "sub %[k], %[k], t1\n\t"
        "bnez %[k], 1b\n\t"
        "vsetivli zero, %[lanes], e32, m1, ta, ma\n\t"
        "vse32.v v8, (%[out])\n\t"
        "addi %[out], %[out], %[pitch]\n\t"
        "vse32.v v10, (%[out])\n\t"
        "addi %[out], %[out], %[pitch]\n\t"
        "vse32.v v12, (%[out])\n\t"
        "addi %[out], %[out], %[pitch]\n\t"
        "vse32.v v14, (%[out])\n\t"
        : [x] "+&r"(x), [w] "+&r"(w), [k] "+&r"(k), [out] "+&r"(out)
        : [kb] "i"(KB), [chunk] "i"(lanes * KB), [lanes] "i"(lanes), [pitch] "i"(lanes * sizeof(int32_t))
        : "memory", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15");
}
}  // namespace mlir::speir::spekernel_ext::detail
