// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// RVV implementations (PackedPtr ABI, zero stack buffers) for K-chunked
// dense accumulation (perm_inner=true FP32/FP16), row-major accumulator
// epilogue finalization, and vectorized 2D NHWC fused im2col + K-slice pack.

#include "spe_kernel_ext.h"

#include <riscv_vector.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "spe_kernel_def.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

using mlir::speir::spekernel::spe_epilogue_params_t;
using mlir::speir::spekernel::spe_epilogue_type;

constexpr bool HasFlag(size_t mask, spe_epilogue_type flag) {
    return (mask & (size_t{ 1 } << static_cast<size_t>(flag))) != 0;
}

// Hand-scheduled VLEN=256 (e32m2 == 16) FP32 m8n16k8 K-chunk accumulation kernel
// mirroring upstream TRANSB_COMPUTE_FP32_M8N16K8 (double-buffered B in v16..v30,
// interleaved flw/vfmacc to hide load-to-use latency on in-order K1 X60/A60).
inline void Mmt4dKChunkAccF32M8N16K8Vlen256(const float * lhs,
                                            const float * rhs,
                                            float *       acc,
                                            int64_t       kc,
                                            bool          init_zero) {
    const int64_t init_z = init_zero ? 1 : 0;
    const void *  a      = lhs;
    const void *  b      = rhs;
    int64_t       k_rem  = kc;
    __asm__ volatile(
        // clang-format off
        "bnez           %[INITZ], 1f                                \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma                   \n\t"
        "vle32.v        v0, (%[ACC])                                \n\t"
        "addi           t0, %[ACC], 256                             \n\t"
        "vle32.v        v8, (t0)                                    \n\t"
        "j              2f                                          \n\t"
        "1:                                                         \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma                   \n\t"
        "vxor.vv        v0, v0, v0                                  \n\t"
        "vxor.vv        v8, v8, v8                                  \n\t"
        "2:                                                         \n\t"
        "vsetvli        t0, zero, e32, m2, ta, ma                   \n\t"
        "vle32.v        v16, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v18, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v20, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v22, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "flw            ft0,   0(%[A])                              \n\t"
        "flw            ft1,  32(%[A])                              \n\t"
        "flw            ft2,  64(%[A])                              \n\t"
        "flw            ft3,  96(%[A])                              \n\t"
        "flw            ft4, 128(%[A])                              \n\t"
        "flw            ft5, 160(%[A])                              \n\t"
        "flw            ft6, 192(%[A])                              \n\t"
        "flw            ft7, 224(%[A])                              \n\t"
        "addi           %[KC], %[KC], -1                            \n\t"
        "blez           %[KC], 4f                                   \n\t"
        "3:                                                         \n\t"
        "flw            fa0,   4(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v16                               \n\t"
        "flw            fa1,  36(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft1, v16                               \n\t"
        "flw            fa2,  68(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft2, v16                               \n\t"
        "flw            fa3, 100(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft3, v16                               \n\t"
        "flw            fa4, 132(%[A])                              \n\t"
        "vfmacc.vf      v8,  ft4, v16                               \n\t"
        "flw            fa5, 164(%[A])                              \n\t"
        "vfmacc.vf      v10, ft5, v16                               \n\t"
        "flw            fa6, 196(%[A])                              \n\t"
        "vfmacc.vf      v12, ft6, v16                               \n\t"
        "flw            fa7, 228(%[A])                              \n\t"
        "vfmacc.vf      v14, ft7, v16                               \n\t"
        "flw            ft0,   8(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v18                               \n\t"
        "flw            ft1,  40(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa1, v18                               \n\t"
        "flw            ft2,  72(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa2, v18                               \n\t"
        "flw            ft3, 104(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa3, v18                               \n\t"
        "flw            ft4, 136(%[A])                              \n\t"
        "vfmacc.vf      v8,  fa4, v18                               \n\t"
        "flw            ft5, 168(%[A])                              \n\t"
        "vfmacc.vf      v10, fa5, v18                               \n\t"
        "flw            ft6, 200(%[A])                              \n\t"
        "vfmacc.vf      v12, fa6, v18                               \n\t"
        "flw            ft7, 232(%[A])                              \n\t"
        "vfmacc.vf      v14, fa7, v18                               \n\t"
        "vle32.v        v24, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v26, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v28, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v30, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "flw            fa0,  12(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v20                               \n\t"
        "flw            fa1,  44(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft1, v20                               \n\t"
        "flw            fa2,  76(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft2, v20                               \n\t"
        "flw            fa3, 108(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft3, v20                               \n\t"
        "flw            fa4, 140(%[A])                              \n\t"
        "vfmacc.vf      v8,  ft4, v20                               \n\t"
        "flw            fa5, 172(%[A])                              \n\t"
        "vfmacc.vf      v10, ft5, v20                               \n\t"
        "flw            fa6, 204(%[A])                              \n\t"
        "vfmacc.vf      v12, ft6, v20                               \n\t"
        "flw            fa7, 236(%[A])                              \n\t"
        "vfmacc.vf      v14, ft7, v20                               \n\t"
        "flw            ft0,  16(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v22                               \n\t"
        "flw            ft1,  48(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa1, v22                               \n\t"
        "flw            ft2,  80(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa2, v22                               \n\t"
        "flw            ft3, 112(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa3, v22                               \n\t"
        "flw            ft4, 144(%[A])                              \n\t"
        "vfmacc.vf      v8,  fa4, v22                               \n\t"
        "flw            ft5, 176(%[A])                              \n\t"
        "vfmacc.vf      v10, fa5, v22                               \n\t"
        "flw            ft6, 208(%[A])                              \n\t"
        "vfmacc.vf      v12, fa6, v22                               \n\t"
        "flw            ft7, 240(%[A])                              \n\t"
        "vfmacc.vf      v14, fa7, v22                               \n\t"
        "flw            fa0,  20(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v24                               \n\t"
        "flw            fa1,  52(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft1, v24                               \n\t"
        "flw            fa2,  84(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft2, v24                               \n\t"
        "flw            fa3, 116(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft3, v24                               \n\t"
        "flw            fa4, 148(%[A])                              \n\t"
        "vfmacc.vf      v8,  ft4, v24                               \n\t"
        "flw            fa5, 180(%[A])                              \n\t"
        "vfmacc.vf      v10, ft5, v24                               \n\t"
        "flw            fa6, 212(%[A])                              \n\t"
        "vfmacc.vf      v12, ft6, v24                               \n\t"
        "flw            fa7, 244(%[A])                              \n\t"
        "vfmacc.vf      v14, ft7, v24                               \n\t"
        "flw            ft0,  24(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v26                               \n\t"
        "flw            ft1,  56(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa1, v26                               \n\t"
        "flw            ft2,  88(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa2, v26                               \n\t"
        "flw            ft3, 120(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa3, v26                               \n\t"
        "flw            ft4, 152(%[A])                              \n\t"
        "vfmacc.vf      v8,  fa4, v26                               \n\t"
        "flw            ft5, 184(%[A])                              \n\t"
        "vfmacc.vf      v10, fa5, v26                               \n\t"
        "flw            ft6, 216(%[A])                              \n\t"
        "vfmacc.vf      v12, fa6, v26                               \n\t"
        "flw            ft7, 248(%[A])                              \n\t"
        "vfmacc.vf      v14, fa7, v26                               \n\t"
        "vle32.v        v16, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v18, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v20, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v22, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "flw            fa0,  28(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v28                               \n\t"
        "flw            fa1,  60(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft1, v28                               \n\t"
        "flw            fa2,  92(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft2, v28                               \n\t"
        "flw            fa3, 124(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft3, v28                               \n\t"
        "flw            fa4, 156(%[A])                              \n\t"
        "vfmacc.vf      v8,  ft4, v28                               \n\t"
        "flw            fa5, 188(%[A])                              \n\t"
        "vfmacc.vf      v10, ft5, v28                               \n\t"
        "flw            fa6, 220(%[A])                              \n\t"
        "vfmacc.vf      v12, ft6, v28                               \n\t"
        "flw            fa7, 252(%[A])                              \n\t"
        "vfmacc.vf      v14, ft7, v28                               \n\t"
        "addi           %[A], %[A], 256                             \n\t"
        "flw            ft0,   0(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v30                               \n\t"
        "flw            ft1,  32(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa1, v30                               \n\t"
        "flw            ft2,  64(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa2, v30                               \n\t"
        "flw            ft3,  96(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa3, v30                               \n\t"
        "flw            ft4, 128(%[A])                              \n\t"
        "vfmacc.vf      v8,  fa4, v30                               \n\t"
        "flw            ft5, 160(%[A])                              \n\t"
        "vfmacc.vf      v10, fa5, v30                               \n\t"
        "flw            ft6, 192(%[A])                              \n\t"
        "vfmacc.vf      v12, fa6, v30                               \n\t"
        "flw            ft7, 224(%[A])                              \n\t"
        "vfmacc.vf      v14, fa7, v30                               \n\t"
        "addi           %[KC], %[KC], -1                            \n\t"
        "bgtz           %[KC], 3b                                   \n\t"
        "4:                                                         \n\t"
        "flw            fa0,   4(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v16                               \n\t"
        "flw            fa1,  36(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft1, v16                               \n\t"
        "flw            fa2,  68(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft2, v16                               \n\t"
        "flw            fa3, 100(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft3, v16                               \n\t"
        "flw            fa4, 132(%[A])                              \n\t"
        "vfmacc.vf      v8,  ft4, v16                               \n\t"
        "flw            fa5, 164(%[A])                              \n\t"
        "vfmacc.vf      v10, ft5, v16                               \n\t"
        "flw            fa6, 196(%[A])                              \n\t"
        "vfmacc.vf      v12, ft6, v16                               \n\t"
        "flw            fa7, 228(%[A])                              \n\t"
        "vfmacc.vf      v14, ft7, v16                               \n\t"
        "flw            ft0,   8(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v18                               \n\t"
        "flw            ft1,  40(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa1, v18                               \n\t"
        "flw            ft2,  72(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa2, v18                               \n\t"
        "flw            ft3, 104(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa3, v18                               \n\t"
        "flw            ft4, 136(%[A])                              \n\t"
        "vfmacc.vf      v8,  fa4, v18                               \n\t"
        "flw            ft5, 168(%[A])                              \n\t"
        "vfmacc.vf      v10, fa5, v18                               \n\t"
        "flw            ft6, 200(%[A])                              \n\t"
        "vfmacc.vf      v12, fa6, v18                               \n\t"
        "flw            ft7, 232(%[A])                              \n\t"
        "vfmacc.vf      v14, fa7, v18                               \n\t"
        "vle32.v        v24, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v26, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v28, (%[B])                                 \n\t"
        "addi           %[B], %[B], 64                              \n\t"
        "vle32.v        v30, (%[B])                                 \n\t"
        "flw            fa0,  12(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v20                               \n\t"
        "flw            fa1,  44(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft1, v20                               \n\t"
        "flw            fa2,  76(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft2, v20                               \n\t"
        "flw            fa3, 108(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft3, v20                               \n\t"
        "flw            fa4, 140(%[A])                              \n\t"
        "vfmacc.vf      v8,  ft4, v20                               \n\t"
        "flw            fa5, 172(%[A])                              \n\t"
        "vfmacc.vf      v10, ft5, v20                               \n\t"
        "flw            fa6, 204(%[A])                              \n\t"
        "vfmacc.vf      v12, ft6, v20                               \n\t"
        "flw            fa7, 236(%[A])                              \n\t"
        "vfmacc.vf      v14, ft7, v20                               \n\t"
        "flw            ft0,  16(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v22                               \n\t"
        "flw            ft1,  48(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa1, v22                               \n\t"
        "flw            ft2,  80(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa2, v22                               \n\t"
        "flw            ft3, 112(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa3, v22                               \n\t"
        "flw            ft4, 144(%[A])                              \n\t"
        "vfmacc.vf      v8,  fa4, v22                               \n\t"
        "flw            ft5, 176(%[A])                              \n\t"
        "vfmacc.vf      v10, fa5, v22                               \n\t"
        "flw            ft6, 208(%[A])                              \n\t"
        "vfmacc.vf      v12, fa6, v22                               \n\t"
        "flw            ft7, 240(%[A])                              \n\t"
        "vfmacc.vf      v14, fa7, v22                               \n\t"
        "flw            fa0,  20(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v24                               \n\t"
        "flw            fa1,  52(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft1, v24                               \n\t"
        "flw            fa2,  84(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft2, v24                               \n\t"
        "flw            fa3, 116(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft3, v24                               \n\t"
        "flw            fa4, 148(%[A])                              \n\t"
        "vfmacc.vf      v8,  ft4, v24                               \n\t"
        "flw            fa5, 180(%[A])                              \n\t"
        "vfmacc.vf      v10, ft5, v24                               \n\t"
        "flw            fa6, 212(%[A])                              \n\t"
        "vfmacc.vf      v12, ft6, v24                               \n\t"
        "flw            fa7, 244(%[A])                              \n\t"
        "vfmacc.vf      v14, ft7, v24                               \n\t"
        "flw            ft0,  24(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v26                               \n\t"
        "flw            ft1,  56(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa1, v26                               \n\t"
        "flw            ft2,  88(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa2, v26                               \n\t"
        "flw            ft3, 120(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa3, v26                               \n\t"
        "flw            ft4, 152(%[A])                              \n\t"
        "vfmacc.vf      v8,  fa4, v26                               \n\t"
        "flw            ft5, 184(%[A])                              \n\t"
        "vfmacc.vf      v10, fa5, v26                               \n\t"
        "flw            ft6, 216(%[A])                              \n\t"
        "vfmacc.vf      v12, fa6, v26                               \n\t"
        "flw            ft7, 248(%[A])                              \n\t"
        "vfmacc.vf      v14, fa7, v26                               \n\t"
        "flw            fa0,  28(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v28                               \n\t"
        "flw            fa1,  60(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft1, v28                               \n\t"
        "flw            fa2,  92(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft2, v28                               \n\t"
        "flw            fa3, 124(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft3, v28                               \n\t"
        "flw            fa4, 156(%[A])                              \n\t"
        "vfmacc.vf      v8,  ft4, v28                               \n\t"
        "flw            fa5, 188(%[A])                              \n\t"
        "vfmacc.vf      v10, ft5, v28                               \n\t"
        "flw            fa6, 220(%[A])                              \n\t"
        "vfmacc.vf      v12, ft6, v28                               \n\t"
        "flw            fa7, 252(%[A])                              \n\t"
        "vfmacc.vf      v14, ft7, v28                               \n\t"
        "vfmacc.vf      v0,  fa0, v30                               \n\t"
        "vfmacc.vf      v2,  fa1, v30                               \n\t"
        "vfmacc.vf      v4,  fa2, v30                               \n\t"
        "vfmacc.vf      v6,  fa3, v30                               \n\t"
        "vfmacc.vf      v8,  fa4, v30                               \n\t"
        "vfmacc.vf      v10, fa5, v30                               \n\t"
        "vfmacc.vf      v12, fa6, v30                               \n\t"
        "vfmacc.vf      v14, fa7, v30                               \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma                   \n\t"
        "vse32.v        v0, (%[ACC])                                \n\t"
        "addi           t0, %[ACC], 256                             \n\t"
        "vse32.v        v8, (t0)                                    \n\t"
        // clang-format on
        : [A] "+&r"(a), [B] "+&r"(b), [KC] "+&r"(k_rem)
        : [ACC] "r"(acc), [INITZ] "r"(init_z)
        : "memory", "t0", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fa0", "fa1", "fa2", "fa3", "fa4",
          "fa5", "fa6", "fa7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

// Hand-scheduled VLEN=1024 (e32m1 == 32) FP32 m8n32k8 K-chunk accumulation kernel
// mirroring upstream TRANSB_COMPUTE_FP32_M8N16K8 under e32m1 (8 contiguous
// accumulators in v0..v7 loaded/stored in one e32m8 vector op, double-buffered B
// in v16..v19 / v24..v27 at 128 B stride, interleaved flw/vfmacc).
inline void Mmt4dKChunkAccF32M8N32K8Vlen1024(const float * lhs,
                                             const float * rhs,
                                             float *       acc,
                                             int64_t       kc,
                                             bool          init_zero) {
    const int64_t init_z = init_zero ? 1 : 0;
    const void *  a      = lhs;
    const void *  b      = rhs;
    int64_t       k_rem  = kc;
    __asm__ volatile(
        // clang-format off
        "bnez           %[INITZ], 1f                                \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma                   \n\t"
        "vle32.v        v0, (%[ACC])                                \n\t"
        "j              2f                                          \n\t"
        "1:                                                         \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma                   \n\t"
        "vxor.vv        v0, v0, v0                                  \n\t"
        "2:                                                         \n\t"
        "vsetvli        t0, zero, e32, m1, ta, ma                   \n\t"
        "vle32.v        v16, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v17, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v18, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v19, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "flw            ft0,   0(%[A])                              \n\t"
        "flw            ft1,  32(%[A])                              \n\t"
        "flw            ft2,  64(%[A])                              \n\t"
        "flw            ft3,  96(%[A])                              \n\t"
        "flw            ft4, 128(%[A])                              \n\t"
        "flw            ft5, 160(%[A])                              \n\t"
        "flw            ft6, 192(%[A])                              \n\t"
        "flw            ft7, 224(%[A])                              \n\t"
        "addi           %[KC], %[KC], -1                            \n\t"
        "blez           %[KC], 4f                                   \n\t"
        "3:                                                         \n\t"
        "flw            fa0,   4(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v16                               \n\t"
        "flw            fa1,  36(%[A])                              \n\t"
        "vfmacc.vf      v1,  ft1, v16                               \n\t"
        "flw            fa2,  68(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft2, v16                               \n\t"
        "flw            fa3, 100(%[A])                              \n\t"
        "vfmacc.vf      v3,  ft3, v16                               \n\t"
        "flw            fa4, 132(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft4, v16                               \n\t"
        "flw            fa5, 164(%[A])                              \n\t"
        "vfmacc.vf      v5,  ft5, v16                               \n\t"
        "flw            fa6, 196(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft6, v16                               \n\t"
        "flw            fa7, 228(%[A])                              \n\t"
        "vfmacc.vf      v7,  ft7, v16                               \n\t"
        "flw            ft0,   8(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v17                               \n\t"
        "flw            ft1,  40(%[A])                              \n\t"
        "vfmacc.vf      v1,  fa1, v17                               \n\t"
        "flw            ft2,  72(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa2, v17                               \n\t"
        "flw            ft3, 104(%[A])                              \n\t"
        "vfmacc.vf      v3,  fa3, v17                               \n\t"
        "flw            ft4, 136(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa4, v17                               \n\t"
        "flw            ft5, 168(%[A])                              \n\t"
        "vfmacc.vf      v5,  fa5, v17                               \n\t"
        "flw            ft6, 200(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa6, v17                               \n\t"
        "flw            ft7, 232(%[A])                              \n\t"
        "vfmacc.vf      v7,  fa7, v17                               \n\t"
        "vle32.v        v24, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v25, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v26, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v27, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "flw            fa0,  12(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v18                               \n\t"
        "flw            fa1,  44(%[A])                              \n\t"
        "vfmacc.vf      v1,  ft1, v18                               \n\t"
        "flw            fa2,  76(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft2, v18                               \n\t"
        "flw            fa3, 108(%[A])                              \n\t"
        "vfmacc.vf      v3,  ft3, v18                               \n\t"
        "flw            fa4, 140(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft4, v18                               \n\t"
        "flw            fa5, 172(%[A])                              \n\t"
        "vfmacc.vf      v5,  ft5, v18                               \n\t"
        "flw            fa6, 204(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft6, v18                               \n\t"
        "flw            fa7, 236(%[A])                              \n\t"
        "vfmacc.vf      v7,  ft7, v18                               \n\t"
        "flw            ft0,  16(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v19                               \n\t"
        "flw            ft1,  48(%[A])                              \n\t"
        "vfmacc.vf      v1,  fa1, v19                               \n\t"
        "flw            ft2,  80(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa2, v19                               \n\t"
        "flw            ft3, 112(%[A])                              \n\t"
        "vfmacc.vf      v3,  fa3, v19                               \n\t"
        "flw            ft4, 144(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa4, v19                               \n\t"
        "flw            ft5, 176(%[A])                              \n\t"
        "vfmacc.vf      v5,  fa5, v19                               \n\t"
        "flw            ft6, 208(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa6, v19                               \n\t"
        "flw            ft7, 240(%[A])                              \n\t"
        "vfmacc.vf      v7,  fa7, v19                               \n\t"
        "flw            fa0,  20(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v24                               \n\t"
        "flw            fa1,  52(%[A])                              \n\t"
        "vfmacc.vf      v1,  ft1, v24                               \n\t"
        "flw            fa2,  84(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft2, v24                               \n\t"
        "flw            fa3, 116(%[A])                              \n\t"
        "vfmacc.vf      v3,  ft3, v24                               \n\t"
        "flw            fa4, 148(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft4, v24                               \n\t"
        "flw            fa5, 180(%[A])                              \n\t"
        "vfmacc.vf      v5,  ft5, v24                               \n\t"
        "flw            fa6, 212(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft6, v24                               \n\t"
        "flw            fa7, 244(%[A])                              \n\t"
        "vfmacc.vf      v7,  ft7, v24                               \n\t"
        "flw            ft0,  24(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v25                               \n\t"
        "flw            ft1,  56(%[A])                              \n\t"
        "vfmacc.vf      v1,  fa1, v25                               \n\t"
        "flw            ft2,  88(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa2, v25                               \n\t"
        "flw            ft3, 120(%[A])                              \n\t"
        "vfmacc.vf      v3,  fa3, v25                               \n\t"
        "flw            ft4, 152(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa4, v25                               \n\t"
        "flw            ft5, 184(%[A])                              \n\t"
        "vfmacc.vf      v5,  fa5, v25                               \n\t"
        "flw            ft6, 216(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa6, v25                               \n\t"
        "flw            ft7, 248(%[A])                              \n\t"
        "vfmacc.vf      v7,  fa7, v25                               \n\t"
        "vle32.v        v16, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v17, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v18, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v19, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "flw            fa0,  28(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v26                               \n\t"
        "flw            fa1,  60(%[A])                              \n\t"
        "vfmacc.vf      v1,  ft1, v26                               \n\t"
        "flw            fa2,  92(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft2, v26                               \n\t"
        "flw            fa3, 124(%[A])                              \n\t"
        "vfmacc.vf      v3,  ft3, v26                               \n\t"
        "flw            fa4, 156(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft4, v26                               \n\t"
        "flw            fa5, 188(%[A])                              \n\t"
        "vfmacc.vf      v5,  ft5, v26                               \n\t"
        "flw            fa6, 220(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft6, v26                               \n\t"
        "flw            fa7, 252(%[A])                              \n\t"
        "vfmacc.vf      v7,  ft7, v26                               \n\t"
        "addi           %[A], %[A], 256                             \n\t"
        "flw            ft0,   0(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v27                               \n\t"
        "flw            ft1,  32(%[A])                              \n\t"
        "vfmacc.vf      v1,  fa1, v27                               \n\t"
        "flw            ft2,  64(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa2, v27                               \n\t"
        "flw            ft3,  96(%[A])                              \n\t"
        "vfmacc.vf      v3,  fa3, v27                               \n\t"
        "flw            ft4, 128(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa4, v27                               \n\t"
        "flw            ft5, 160(%[A])                              \n\t"
        "vfmacc.vf      v5,  fa5, v27                               \n\t"
        "flw            ft6, 192(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa6, v27                               \n\t"
        "flw            ft7, 224(%[A])                              \n\t"
        "vfmacc.vf      v7,  fa7, v27                               \n\t"
        "addi           %[KC], %[KC], -1                            \n\t"
        "bgtz           %[KC], 3b                                   \n\t"
        "4:                                                         \n\t"
        "flw            fa0,   4(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v16                               \n\t"
        "flw            fa1,  36(%[A])                              \n\t"
        "vfmacc.vf      v1,  ft1, v16                               \n\t"
        "flw            fa2,  68(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft2, v16                               \n\t"
        "flw            fa3, 100(%[A])                              \n\t"
        "vfmacc.vf      v3,  ft3, v16                               \n\t"
        "flw            fa4, 132(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft4, v16                               \n\t"
        "flw            fa5, 164(%[A])                              \n\t"
        "vfmacc.vf      v5,  ft5, v16                               \n\t"
        "flw            fa6, 196(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft6, v16                               \n\t"
        "flw            fa7, 228(%[A])                              \n\t"
        "vfmacc.vf      v7,  ft7, v16                               \n\t"
        "flw            ft0,   8(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v17                               \n\t"
        "flw            ft1,  40(%[A])                              \n\t"
        "vfmacc.vf      v1,  fa1, v17                               \n\t"
        "flw            ft2,  72(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa2, v17                               \n\t"
        "flw            ft3, 104(%[A])                              \n\t"
        "vfmacc.vf      v3,  fa3, v17                               \n\t"
        "flw            ft4, 136(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa4, v17                               \n\t"
        "flw            ft5, 168(%[A])                              \n\t"
        "vfmacc.vf      v5,  fa5, v17                               \n\t"
        "flw            ft6, 200(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa6, v17                               \n\t"
        "flw            ft7, 232(%[A])                              \n\t"
        "vfmacc.vf      v7,  fa7, v17                               \n\t"
        "vle32.v        v24, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v25, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v26, (%[B])                                 \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "vle32.v        v27, (%[B])                                 \n\t"
        "flw            fa0,  12(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v18                               \n\t"
        "flw            fa1,  44(%[A])                              \n\t"
        "vfmacc.vf      v1,  ft1, v18                               \n\t"
        "flw            fa2,  76(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft2, v18                               \n\t"
        "flw            fa3, 108(%[A])                              \n\t"
        "vfmacc.vf      v3,  ft3, v18                               \n\t"
        "flw            fa4, 140(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft4, v18                               \n\t"
        "flw            fa5, 172(%[A])                              \n\t"
        "vfmacc.vf      v5,  ft5, v18                               \n\t"
        "flw            fa6, 204(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft6, v18                               \n\t"
        "flw            fa7, 236(%[A])                              \n\t"
        "vfmacc.vf      v7,  ft7, v18                               \n\t"
        "flw            ft0,  16(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v19                               \n\t"
        "flw            ft1,  48(%[A])                              \n\t"
        "vfmacc.vf      v1,  fa1, v19                               \n\t"
        "flw            ft2,  80(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa2, v19                               \n\t"
        "flw            ft3, 112(%[A])                              \n\t"
        "vfmacc.vf      v3,  fa3, v19                               \n\t"
        "flw            ft4, 144(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa4, v19                               \n\t"
        "flw            ft5, 176(%[A])                              \n\t"
        "vfmacc.vf      v5,  fa5, v19                               \n\t"
        "flw            ft6, 208(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa6, v19                               \n\t"
        "flw            ft7, 240(%[A])                              \n\t"
        "vfmacc.vf      v7,  fa7, v19                               \n\t"
        "flw            fa0,  20(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v24                               \n\t"
        "flw            fa1,  52(%[A])                              \n\t"
        "vfmacc.vf      v1,  ft1, v24                               \n\t"
        "flw            fa2,  84(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft2, v24                               \n\t"
        "flw            fa3, 116(%[A])                              \n\t"
        "vfmacc.vf      v3,  ft3, v24                               \n\t"
        "flw            fa4, 148(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft4, v24                               \n\t"
        "flw            fa5, 180(%[A])                              \n\t"
        "vfmacc.vf      v5,  ft5, v24                               \n\t"
        "flw            fa6, 212(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft6, v24                               \n\t"
        "flw            fa7, 244(%[A])                              \n\t"
        "vfmacc.vf      v7,  ft7, v24                               \n\t"
        "flw            ft0,  24(%[A])                              \n\t"
        "vfmacc.vf      v0,  fa0, v25                               \n\t"
        "flw            ft1,  56(%[A])                              \n\t"
        "vfmacc.vf      v1,  fa1, v25                               \n\t"
        "flw            ft2,  88(%[A])                              \n\t"
        "vfmacc.vf      v2,  fa2, v25                               \n\t"
        "flw            ft3, 120(%[A])                              \n\t"
        "vfmacc.vf      v3,  fa3, v25                               \n\t"
        "flw            ft4, 152(%[A])                              \n\t"
        "vfmacc.vf      v4,  fa4, v25                               \n\t"
        "flw            ft5, 184(%[A])                              \n\t"
        "vfmacc.vf      v5,  fa5, v25                               \n\t"
        "flw            ft6, 216(%[A])                              \n\t"
        "vfmacc.vf      v6,  fa6, v25                               \n\t"
        "flw            ft7, 248(%[A])                              \n\t"
        "vfmacc.vf      v7,  fa7, v25                               \n\t"
        "flw            fa0,  28(%[A])                              \n\t"
        "vfmacc.vf      v0,  ft0, v26                               \n\t"
        "flw            fa1,  60(%[A])                              \n\t"
        "vfmacc.vf      v1,  ft1, v26                               \n\t"
        "flw            fa2,  92(%[A])                              \n\t"
        "vfmacc.vf      v2,  ft2, v26                               \n\t"
        "flw            fa3, 124(%[A])                              \n\t"
        "vfmacc.vf      v3,  ft3, v26                               \n\t"
        "flw            fa4, 156(%[A])                              \n\t"
        "vfmacc.vf      v4,  ft4, v26                               \n\t"
        "flw            fa5, 188(%[A])                              \n\t"
        "vfmacc.vf      v5,  ft5, v26                               \n\t"
        "flw            fa6, 220(%[A])                              \n\t"
        "vfmacc.vf      v6,  ft6, v26                               \n\t"
        "flw            fa7, 252(%[A])                              \n\t"
        "vfmacc.vf      v7,  ft7, v26                               \n\t"
        "vfmacc.vf      v0,  fa0, v27                               \n\t"
        "vfmacc.vf      v1,  fa1, v27                               \n\t"
        "vfmacc.vf      v2,  fa2, v27                               \n\t"
        "vfmacc.vf      v3,  fa3, v27                               \n\t"
        "vfmacc.vf      v4,  fa4, v27                               \n\t"
        "vfmacc.vf      v5,  fa5, v27                               \n\t"
        "vfmacc.vf      v6,  fa6, v27                               \n\t"
        "vfmacc.vf      v7,  fa7, v27                               \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma                   \n\t"
        "vse32.v        v0, (%[ACC])                                \n\t"
        // clang-format on
        : [A] "+&r"(a), [B] "+&r"(b), [KC] "+&r"(k_rem)
        : [ACC] "r"(acc), [INITZ] "r"(init_z)
        : "memory", "t0", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fa0", "fa1", "fa2", "fa3", "fa4",
          "fa5", "fa6", "fa7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16", "v17", "v18", "v19", "v24", "v25",
          "v26", "v27");
}

// Hand-scheduled VLEN=256 (e16m1 == 16) FP16 m8n16k8 K-chunk accumulation kernel
// mirroring upstream TRANSB_COMPUTE_FP16_M8N16K8_EXACT (64-bit ld + fmv.h.x + srli
// interleaved with vfwmacc.vf and double-buffered B in v0..v7, zero spills).
inline void Mmt4dKChunkAccF16M8N16K8Vlen256(const _spe_fp16_ * lhs,
                                            const _spe_fp16_ * rhs,
                                            float *            acc,
                                            int64_t            kc,
                                            bool               init_zero) {
    const int64_t init_z = init_zero ? 1 : 0;
    const void *  a      = lhs;
    const void *  b      = rhs;
    int64_t       k_rem  = kc;
    __asm__ volatile(
        // clang-format off
        "bnez           %[INITZ], 1f                                \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma                   \n\t"
        "vle32.v        v16, (%[ACC])                               \n\t"
        "addi           t0, %[ACC], 256                             \n\t"
        "vle32.v        v24, (t0)                                   \n\t"
        "j              2f                                          \n\t"
        "1:                                                         \n\t"
        "vsetvli        t0, zero, e16, m8, ta, ma                   \n\t"
        "vxor.vv        v16, v16, v16                               \n\t"
        "vxor.vv        v24, v24, v24                               \n\t"
        "2:                                                         \n\t"
        "vsetvli        t0, zero, e16, m8, ta, ma                   \n\t"
        "addi           %[KC], %[KC], -1                            \n\t"
        "vle16.v        v0, (%[B])                                  \n\t"
        "addi           %[B], %[B], 256                             \n\t"
        "vsetvli        t0, zero, e16, m1, ta, ma                   \n\t"
        "ld             a0,   0(%[A])                               \n\t"
        "ld             a1,  16(%[A])                               \n\t"
        "ld             a2,  32(%[A])                               \n\t"
        "ld             a3,  48(%[A])                               \n\t"
        "ld             a4,  64(%[A])                               \n\t"
        "ld             a5,  80(%[A])                               \n\t"
        "ld             a6,  96(%[A])                               \n\t"
        "ld             a7, 112(%[A])                               \n\t"
        "ld             t1,   8(%[A])                               \n\t"
        "ld             t2,  24(%[A])                               \n\t"
        "ld             t3,  40(%[A])                               \n\t"
        "ld             t4,  56(%[A])                               \n\t"
        "ld             t5,  72(%[A])                               \n\t"
        "ld             t6,  88(%[A])                               \n\t"
        "ld             s1, 104(%[A])                               \n\t"
        "ld             s2, 120(%[A])                               \n\t"
        "fmv.h.x        fa0, a0                                     \n\t"
        "fmv.h.x        fa1, a1                                     \n\t"
        "fmv.h.x        fa2, a2                                     \n\t"
        "fmv.h.x        fa3, a3                                     \n\t"
        "fmv.h.x        fa4, a4                                     \n\t"
        "fmv.h.x        fa5, a5                                     \n\t"
        "fmv.h.x        fa6, a6                                     \n\t"
        "fmv.h.x        fa7, a7                                     \n\t"
        "fmv.h.x        ft0, t1                                     \n\t"
        "fmv.h.x        ft1, t2                                     \n\t"
        "fmv.h.x        ft2, t3                                     \n\t"
        "fmv.h.x        ft3, t4                                     \n\t"
        "fmv.h.x        ft4, t5                                     \n\t"
        "fmv.h.x        ft5, t6                                     \n\t"
        "fmv.h.x        ft6, s1                                     \n\t"
        "fmv.h.x        ft7, s2                                     \n\t"
        "srli           a0, a0, 16                                  \n\t"
        "srli           a1, a1, 16                                  \n\t"
        "srli           a2, a2, 16                                  \n\t"
        "srli           a3, a3, 16                                  \n\t"
        "srli           a4, a4, 16                                  \n\t"
        "srli           a5, a5, 16                                  \n\t"
        "srli           a6, a6, 16                                  \n\t"
        "srli           a7, a7, 16                                  \n\t"
        "blez           %[KC], 4f                                   \n\t"
        "3:                                                         \n\t"
        "addi           %[KC], %[KC], -1                            \n\t"
        "addi           %[A], %[A], 128                             \n\t"
        "vfwmacc.vf     v16, fa0, v0                                \n\t"
        "srli           t1, t1, 16                                  \n\t"
        "vfwmacc.vf     v18, fa1, v0                                \n\t"
        "srli           t2, t2, 16                                  \n\t"
        "vfwmacc.vf     v20, fa2, v0                                \n\t"
        "srli           t3, t3, 16                                  \n\t"
        "vfwmacc.vf     v22, fa3, v0                                \n\t"
        "srli           t4, t4, 16                                  \n\t"
        "vfwmacc.vf     v24, fa4, v0                                \n\t"
        "srli           t5, t5, 16                                  \n\t"
        "vfwmacc.vf     v26, fa5, v0                                \n\t"
        "srli           t6, t6, 16                                  \n\t"
        "vfwmacc.vf     v28, fa6, v0                                \n\t"
        "srli           s1, s1, 16                                  \n\t"
        "vfwmacc.vf     v30, fa7, v0                                \n\t"
        "srli           s2, s2, 16                                  \n\t"
        "vle16.v        v0, (%[B])                                  \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "fmv.h.x        fa0, a0                                     \n\t"
        "fmv.h.x        fa1, a1                                     \n\t"
        "fmv.h.x        fa2, a2                                     \n\t"
        "fmv.h.x        fa3, a3                                     \n\t"
        "fmv.h.x        fa4, a4                                     \n\t"
        "fmv.h.x        fa5, a5                                     \n\t"
        "fmv.h.x        fa6, a6                                     \n\t"
        "fmv.h.x        fa7, a7                                     \n\t"
        "srli           a0, a0, 16                                  \n\t"
        "vfwmacc.vf     v16, ft0, v4                                \n\t"
        "srli           a1, a1, 16                                  \n\t"
        "vfwmacc.vf     v18, ft1, v4                                \n\t"
        "srli           a2, a2, 16                                  \n\t"
        "vfwmacc.vf     v20, ft2, v4                                \n\t"
        "srli           a3, a3, 16                                  \n\t"
        "vfwmacc.vf     v22, ft3, v4                                \n\t"
        "srli           a4, a4, 16                                  \n\t"
        "vfwmacc.vf     v24, ft4, v4                                \n\t"
        "srli           a5, a5, 16                                  \n\t"
        "vfwmacc.vf     v26, ft5, v4                                \n\t"
        "srli           a6, a6, 16                                  \n\t"
        "vfwmacc.vf     v28, ft6, v4                                \n\t"
        "srli           a7, a7, 16                                  \n\t"
        "vfwmacc.vf     v30, ft7, v4                                \n\t"
        "vle16.v        v4, (%[B])                                  \n\t"
        "addi           %[B], %[B], -96                             \n\t"
        "fmv.h.x        ft0, t1                                     \n\t"
        "fmv.h.x        ft1, t2                                     \n\t"
        "fmv.h.x        ft2, t3                                     \n\t"
        "fmv.h.x        ft3, t4                                     \n\t"
        "fmv.h.x        ft4, t5                                     \n\t"
        "fmv.h.x        ft5, t6                                     \n\t"
        "fmv.h.x        ft6, s1                                     \n\t"
        "fmv.h.x        ft7, s2                                     \n\t"
        "vfwmacc.vf     v16, fa0, v1                                \n\t"
        "srli           t1, t1, 16                                  \n\t"
        "vfwmacc.vf     v18, fa1, v1                                \n\t"
        "srli           t2, t2, 16                                  \n\t"
        "vfwmacc.vf     v20, fa2, v1                                \n\t"
        "srli           t3, t3, 16                                  \n\t"
        "vfwmacc.vf     v22, fa3, v1                                \n\t"
        "srli           t4, t4, 16                                  \n\t"
        "vfwmacc.vf     v24, fa4, v1                                \n\t"
        "srli           t5, t5, 16                                  \n\t"
        "vfwmacc.vf     v26, fa5, v1                                \n\t"
        "srli           t6, t6, 16                                  \n\t"
        "vfwmacc.vf     v28, fa6, v1                                \n\t"
        "srli           s1, s1, 16                                  \n\t"
        "vfwmacc.vf     v30, fa7, v1                                \n\t"
        "srli           s2, s2, 16                                  \n\t"
        "vle16.v        v1, (%[B])                                  \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "fmv.h.x        fa0, a0                                     \n\t"
        "fmv.h.x        fa1, a1                                     \n\t"
        "fmv.h.x        fa2, a2                                     \n\t"
        "fmv.h.x        fa3, a3                                     \n\t"
        "fmv.h.x        fa4, a4                                     \n\t"
        "fmv.h.x        fa5, a5                                     \n\t"
        "fmv.h.x        fa6, a6                                     \n\t"
        "fmv.h.x        fa7, a7                                     \n\t"
        "vfwmacc.vf     v16, ft0, v5                                \n\t"
        "srli           a0, a0, 16                                  \n\t"
        "vfwmacc.vf     v18, ft1, v5                                \n\t"
        "srli           a1, a1, 16                                  \n\t"
        "vfwmacc.vf     v20, ft2, v5                                \n\t"
        "srli           a2, a2, 16                                  \n\t"
        "vfwmacc.vf     v22, ft3, v5                                \n\t"
        "srli           a3, a3, 16                                  \n\t"
        "vfwmacc.vf     v24, ft4, v5                                \n\t"
        "srli           a4, a4, 16                                  \n\t"
        "vfwmacc.vf     v26, ft5, v5                                \n\t"
        "srli           a5, a5, 16                                  \n\t"
        "vfwmacc.vf     v28, ft6, v5                                \n\t"
        "srli           a6, a6, 16                                  \n\t"
        "vfwmacc.vf     v30, ft7, v5                                \n\t"
        "srli           a7, a7, 16                                  \n\t"
        "vle16.v        v5, (%[B])                                  \n\t"
        "addi           %[B], %[B], -96                             \n\t"
        "fmv.h.x        ft0, t1                                     \n\t"
        "fmv.h.x        ft1, t2                                     \n\t"
        "fmv.h.x        ft2, t3                                     \n\t"
        "fmv.h.x        ft3, t4                                     \n\t"
        "fmv.h.x        ft4, t5                                     \n\t"
        "fmv.h.x        ft5, t6                                     \n\t"
        "fmv.h.x        ft6, s1                                     \n\t"
        "fmv.h.x        ft7, s2                                     \n\t"
        "vfwmacc.vf     v16, fa0, v2                                \n\t"
        "srli           t1, t1, 16                                  \n\t"
        "vfwmacc.vf     v18, fa1, v2                                \n\t"
        "srli           t2, t2, 16                                  \n\t"
        "vfwmacc.vf     v20, fa2, v2                                \n\t"
        "srli           t3, t3, 16                                  \n\t"
        "vfwmacc.vf     v22, fa3, v2                                \n\t"
        "srli           t4, t4, 16                                  \n\t"
        "vfwmacc.vf     v24, fa4, v2                                \n\t"
        "srli           t5, t5, 16                                  \n\t"
        "vfwmacc.vf     v26, fa5, v2                                \n\t"
        "srli           t6, t6, 16                                  \n\t"
        "vfwmacc.vf     v28, fa6, v2                                \n\t"
        "srli           s1, s1, 16                                  \n\t"
        "vfwmacc.vf     v30, fa7, v2                                \n\t"
        "srli           s2, s2, 16                                  \n\t"
        "vle16.v        v2, (%[B])                                  \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "fmv.h.x        fa0, a0                                     \n\t"
        "fmv.h.x        fa1, a1                                     \n\t"
        "fmv.h.x        fa2, a2                                     \n\t"
        "fmv.h.x        fa3, a3                                     \n\t"
        "fmv.h.x        fa4, a4                                     \n\t"
        "fmv.h.x        fa5, a5                                     \n\t"
        "fmv.h.x        fa6, a6                                     \n\t"
        "fmv.h.x        fa7, a7                                     \n\t"
        "vfwmacc.vf     v16, ft0, v6                                \n\t"
        "ld             a0,   0(%[A])                               \n\t"
        "vfwmacc.vf     v18, ft1, v6                                \n\t"
        "ld             a1,  16(%[A])                               \n\t"
        "vfwmacc.vf     v20, ft2, v6                                \n\t"
        "ld             a2,  32(%[A])                               \n\t"
        "vfwmacc.vf     v22, ft3, v6                                \n\t"
        "ld             a3,  48(%[A])                               \n\t"
        "vfwmacc.vf     v24, ft4, v6                                \n\t"
        "ld             a4,  64(%[A])                               \n\t"
        "vfwmacc.vf     v26, ft5, v6                                \n\t"
        "ld             a5,  80(%[A])                               \n\t"
        "vfwmacc.vf     v28, ft6, v6                                \n\t"
        "ld             a6,  96(%[A])                               \n\t"
        "vfwmacc.vf     v30, ft7, v6                                \n\t"
        "ld             a7, 112(%[A])                               \n\t"
        "vle16.v        v6, (%[B])                                  \n\t"
        "addi           %[B], %[B], -96                             \n\t"
        "fmv.h.x        ft0, t1                                     \n\t"
        "fmv.h.x        ft1, t2                                     \n\t"
        "fmv.h.x        ft2, t3                                     \n\t"
        "fmv.h.x        ft3, t4                                     \n\t"
        "fmv.h.x        ft4, t5                                     \n\t"
        "fmv.h.x        ft5, t6                                     \n\t"
        "fmv.h.x        ft6, s1                                     \n\t"
        "fmv.h.x        ft7, s2                                     \n\t"
        "vfwmacc.vf     v16, fa0, v3                                \n\t"
        "ld             t1,   8(%[A])                               \n\t"
        "vfwmacc.vf     v18, fa1, v3                                \n\t"
        "ld             t2,  24(%[A])                               \n\t"
        "vfwmacc.vf     v20, fa2, v3                                \n\t"
        "ld             t3,  40(%[A])                               \n\t"
        "vfwmacc.vf     v22, fa3, v3                                \n\t"
        "ld             t4,  56(%[A])                               \n\t"
        "vfwmacc.vf     v24, fa4, v3                                \n\t"
        "ld             t5,  72(%[A])                               \n\t"
        "vfwmacc.vf     v26, fa5, v3                                \n\t"
        "ld             t6,  88(%[A])                               \n\t"
        "vfwmacc.vf     v28, fa6, v3                                \n\t"
        "ld             s1, 104(%[A])                               \n\t"
        "vfwmacc.vf     v30, fa7, v3                                \n\t"
        "ld             s2, 120(%[A])                               \n\t"
        "vle16.v        v3, (%[B])                                  \n\t"
        "addi           %[B], %[B], 128                             \n\t"
        "fmv.h.x        fa0, a0                                     \n\t"
        "fmv.h.x        fa1, a1                                     \n\t"
        "fmv.h.x        fa2, a2                                     \n\t"
        "fmv.h.x        fa3, a3                                     \n\t"
        "fmv.h.x        fa4, a4                                     \n\t"
        "fmv.h.x        fa5, a5                                     \n\t"
        "fmv.h.x        fa6, a6                                     \n\t"
        "fmv.h.x        fa7, a7                                     \n\t"
        "vfwmacc.vf     v16, ft0, v7                                \n\t"
        "srli           a0, a0, 16                                  \n\t"
        "vfwmacc.vf     v18, ft1, v7                                \n\t"
        "srli           a1, a1, 16                                  \n\t"
        "vfwmacc.vf     v20, ft2, v7                                \n\t"
        "srli           a2, a2, 16                                  \n\t"
        "vfwmacc.vf     v22, ft3, v7                                \n\t"
        "srli           a3, a3, 16                                  \n\t"
        "vfwmacc.vf     v24, ft4, v7                                \n\t"
        "srli           a4, a4, 16                                  \n\t"
        "vfwmacc.vf     v26, ft5, v7                                \n\t"
        "srli           a5, a5, 16                                  \n\t"
        "vfwmacc.vf     v28, ft6, v7                                \n\t"
        "srli           a6, a6, 16                                  \n\t"
        "vfwmacc.vf     v30, ft7, v7                                \n\t"
        "srli           a7, a7, 16                                  \n\t"
        "vle16.v        v7, (%[B])                                  \n\t"
        "addi           %[B], %[B], 32                              \n\t"
        "fmv.h.x        ft0, t1                                     \n\t"
        "fmv.h.x        ft1, t2                                     \n\t"
        "fmv.h.x        ft2, t3                                     \n\t"
        "fmv.h.x        ft3, t4                                     \n\t"
        "fmv.h.x        ft4, t5                                     \n\t"
        "fmv.h.x        ft5, t6                                     \n\t"
        "fmv.h.x        ft6, s1                                     \n\t"
        "fmv.h.x        ft7, s2                                     \n\t"
        "bnez           %[KC], 3b                                   \n\t"
        "4:                                                         \n\t"
        "vfwmacc.vf     v16, fa0, v0                                \n\t"
        "srli           t1, t1, 16                                  \n\t"
        "vfwmacc.vf     v18, fa1, v0                                \n\t"
        "srli           t2, t2, 16                                  \n\t"
        "vfwmacc.vf     v20, fa2, v0                                \n\t"
        "srli           t3, t3, 16                                  \n\t"
        "vfwmacc.vf     v22, fa3, v0                                \n\t"
        "srli           t4, t4, 16                                  \n\t"
        "vfwmacc.vf     v24, fa4, v0                                \n\t"
        "srli           t5, t5, 16                                  \n\t"
        "vfwmacc.vf     v26, fa5, v0                                \n\t"
        "srli           t6, t6, 16                                  \n\t"
        "vfwmacc.vf     v28, fa6, v0                                \n\t"
        "srli           s1, s1, 16                                  \n\t"
        "vfwmacc.vf     v30, fa7, v0                                \n\t"
        "srli           s2, s2, 16                                  \n\t"
        "fmv.h.x        fa0, a0                                     \n\t"
        "fmv.h.x        fa1, a1                                     \n\t"
        "fmv.h.x        fa2, a2                                     \n\t"
        "fmv.h.x        fa3, a3                                     \n\t"
        "fmv.h.x        fa4, a4                                     \n\t"
        "fmv.h.x        fa5, a5                                     \n\t"
        "fmv.h.x        fa6, a6                                     \n\t"
        "fmv.h.x        fa7, a7                                     \n\t"
        "vfwmacc.vf     v16, ft0, v4                                \n\t"
        "srli           a0, a0, 16                                  \n\t"
        "vfwmacc.vf     v18, ft1, v4                                \n\t"
        "srli           a1, a1, 16                                  \n\t"
        "vfwmacc.vf     v20, ft2, v4                                \n\t"
        "srli           a2, a2, 16                                  \n\t"
        "vfwmacc.vf     v22, ft3, v4                                \n\t"
        "srli           a3, a3, 16                                  \n\t"
        "vfwmacc.vf     v24, ft4, v4                                \n\t"
        "srli           a4, a4, 16                                  \n\t"
        "vfwmacc.vf     v26, ft5, v4                                \n\t"
        "srli           a5, a5, 16                                  \n\t"
        "vfwmacc.vf     v28, ft6, v4                                \n\t"
        "srli           a6, a6, 16                                  \n\t"
        "vfwmacc.vf     v30, ft7, v4                                \n\t"
        "srli           a7, a7, 16                                  \n\t"
        "fmv.h.x        ft0, t1                                     \n\t"
        "fmv.h.x        ft1, t2                                     \n\t"
        "fmv.h.x        ft2, t3                                     \n\t"
        "fmv.h.x        ft3, t4                                     \n\t"
        "fmv.h.x        ft4, t5                                     \n\t"
        "fmv.h.x        ft5, t6                                     \n\t"
        "fmv.h.x        ft6, s1                                     \n\t"
        "fmv.h.x        ft7, s2                                     \n\t"
        "vfwmacc.vf     v16, fa0, v1                                \n\t"
        "srli           t1, t1, 16                                  \n\t"
        "vfwmacc.vf     v18, fa1, v1                                \n\t"
        "srli           t2, t2, 16                                  \n\t"
        "vfwmacc.vf     v20, fa2, v1                                \n\t"
        "srli           t3, t3, 16                                  \n\t"
        "vfwmacc.vf     v22, fa3, v1                                \n\t"
        "srli           t4, t4, 16                                  \n\t"
        "vfwmacc.vf     v24, fa4, v1                                \n\t"
        "srli           t5, t5, 16                                  \n\t"
        "vfwmacc.vf     v26, fa5, v1                                \n\t"
        "srli           t6, t6, 16                                  \n\t"
        "vfwmacc.vf     v28, fa6, v1                                \n\t"
        "srli           s1, s1, 16                                  \n\t"
        "vfwmacc.vf     v30, fa7, v1                                \n\t"
        "srli           s2, s2, 16                                  \n\t"
        "fmv.h.x        fa0, a0                                     \n\t"
        "fmv.h.x        fa1, a1                                     \n\t"
        "fmv.h.x        fa2, a2                                     \n\t"
        "fmv.h.x        fa3, a3                                     \n\t"
        "fmv.h.x        fa4, a4                                     \n\t"
        "fmv.h.x        fa5, a5                                     \n\t"
        "fmv.h.x        fa6, a6                                     \n\t"
        "fmv.h.x        fa7, a7                                     \n\t"
        "vfwmacc.vf     v16, ft0, v5                                \n\t"
        "srli           a0, a0, 16                                  \n\t"
        "vfwmacc.vf     v18, ft1, v5                                \n\t"
        "srli           a1, a1, 16                                  \n\t"
        "vfwmacc.vf     v20, ft2, v5                                \n\t"
        "srli           a2, a2, 16                                  \n\t"
        "vfwmacc.vf     v22, ft3, v5                                \n\t"
        "srli           a3, a3, 16                                  \n\t"
        "vfwmacc.vf     v24, ft4, v5                                \n\t"
        "srli           a4, a4, 16                                  \n\t"
        "vfwmacc.vf     v26, ft5, v5                                \n\t"
        "srli           a5, a5, 16                                  \n\t"
        "vfwmacc.vf     v28, ft6, v5                                \n\t"
        "srli           a6, a6, 16                                  \n\t"
        "vfwmacc.vf     v30, ft7, v5                                \n\t"
        "srli           a7, a7, 16                                  \n\t"
        "fmv.h.x        ft0, t1                                     \n\t"
        "fmv.h.x        ft1, t2                                     \n\t"
        "fmv.h.x        ft2, t3                                     \n\t"
        "fmv.h.x        ft3, t4                                     \n\t"
        "fmv.h.x        ft4, t5                                     \n\t"
        "fmv.h.x        ft5, t6                                     \n\t"
        "fmv.h.x        ft6, s1                                     \n\t"
        "fmv.h.x        ft7, s2                                     \n\t"
        "vfwmacc.vf     v16, fa0, v2                                \n\t"
        "srli           t1, t1, 16                                  \n\t"
        "vfwmacc.vf     v18, fa1, v2                                \n\t"
        "srli           t2, t2, 16                                  \n\t"
        "vfwmacc.vf     v20, fa2, v2                                \n\t"
        "srli           t3, t3, 16                                  \n\t"
        "vfwmacc.vf     v22, fa3, v2                                \n\t"
        "srli           t4, t4, 16                                  \n\t"
        "vfwmacc.vf     v24, fa4, v2                                \n\t"
        "srli           t5, t5, 16                                  \n\t"
        "vfwmacc.vf     v26, fa5, v2                                \n\t"
        "srli           t6, t6, 16                                  \n\t"
        "vfwmacc.vf     v28, fa6, v2                                \n\t"
        "srli           s1, s1, 16                                  \n\t"
        "vfwmacc.vf     v30, fa7, v2                                \n\t"
        "srli           s2, s2, 16                                  \n\t"
        "fmv.h.x        fa0, a0                                     \n\t"
        "fmv.h.x        fa1, a1                                     \n\t"
        "fmv.h.x        fa2, a2                                     \n\t"
        "fmv.h.x        fa3, a3                                     \n\t"
        "fmv.h.x        fa4, a4                                     \n\t"
        "fmv.h.x        fa5, a5                                     \n\t"
        "fmv.h.x        fa6, a6                                     \n\t"
        "fmv.h.x        fa7, a7                                     \n\t"
        "vfwmacc.vf     v16, ft0, v6                                \n\t"
        "vfwmacc.vf     v18, ft1, v6                                \n\t"
        "vfwmacc.vf     v20, ft2, v6                                \n\t"
        "vfwmacc.vf     v22, ft3, v6                                \n\t"
        "vfwmacc.vf     v24, ft4, v6                                \n\t"
        "vfwmacc.vf     v26, ft5, v6                                \n\t"
        "vfwmacc.vf     v28, ft6, v6                                \n\t"
        "vfwmacc.vf     v30, ft7, v6                                \n\t"
        "vfwmacc.vf     v16, fa0, v3                                \n\t"
        "vfwmacc.vf     v18, fa1, v3                                \n\t"
        "vfwmacc.vf     v20, fa2, v3                                \n\t"
        "vfwmacc.vf     v22, fa3, v3                                \n\t"
        "vfwmacc.vf     v24, fa4, v3                                \n\t"
        "vfwmacc.vf     v26, fa5, v3                                \n\t"
        "vfwmacc.vf     v28, fa6, v3                                \n\t"
        "vfwmacc.vf     v30, fa7, v3                                \n\t"
        "fmv.h.x        ft0, t1                                     \n\t"
        "fmv.h.x        ft1, t2                                     \n\t"
        "fmv.h.x        ft2, t3                                     \n\t"
        "fmv.h.x        ft3, t4                                     \n\t"
        "fmv.h.x        ft4, t5                                     \n\t"
        "fmv.h.x        ft5, t6                                     \n\t"
        "fmv.h.x        ft6, s1                                     \n\t"
        "fmv.h.x        ft7, s2                                     \n\t"
        "vfwmacc.vf     v16, ft0, v7                                \n\t"
        "vfwmacc.vf     v18, ft1, v7                                \n\t"
        "vfwmacc.vf     v20, ft2, v7                                \n\t"
        "vfwmacc.vf     v22, ft3, v7                                \n\t"
        "vfwmacc.vf     v24, ft4, v7                                \n\t"
        "vfwmacc.vf     v26, ft5, v7                                \n\t"
        "vfwmacc.vf     v28, ft6, v7                                \n\t"
        "vfwmacc.vf     v30, ft7, v7                                \n\t"
        "vsetvli        t0, zero, e32, m8, ta, ma                   \n\t"
        "vse32.v        v16, (%[ACC])                               \n\t"
        "addi           t0, %[ACC], 256                             \n\t"
        "vse32.v        v24, (t0)                                   \n\t"
        // clang-format on
        : [A] "+&r"(a), [B] "+&r"(b), [KC] "+&r"(k_rem)
        : [ACC] "r"(acc), [INITZ] "r"(init_z)
        : "memory", "t0", "t1", "t2", "t3", "t4", "t5", "t6", "s1", "s2", "a0", "a1", "a2", "a3", "a4", "a5", "a6",
          "a7", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6",
          "fa7", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30",
          "v31");
}

template <size_t mb, size_t nb, size_t kb>
inline void Mmt4dKChunkAccF32PermInner(const uint8_t *        lhs_ptr,
                                       std::array<int64_t, 2> lhs_stride,
                                       const uint8_t *        rhs_ptr,
                                       std::array<int64_t, 2> rhs_stride,
                                       uint8_t *              acc_ptr,
                                       std::array<int64_t, 2> acc_tile_stride,
                                       int64_t                m,
                                       int64_t                n,
                                       int64_t                kc,
                                       bool                   init_zero) {
    constexpr int64_t mb_i = static_cast<int64_t>(mb);
    constexpr int64_t nb_i = static_cast<int64_t>(nb);
    constexpr int64_t kb_i = static_cast<int64_t>(kb);

    if constexpr (mb == 8 && nb == 16 && kb == 8) {
        if (kc > 0 && lhs_stride[1] == 256 && rhs_stride[1] == 512 && __riscv_vsetvlmax_e32m2() == 16) {
            for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
                const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
                const auto *  lhs_mc  = reinterpret_cast<const float *>(lhs_ptr + mc * lhs_stride[0]);
                auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
                for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
                    const auto * rhs_nc   = reinterpret_cast<const float *>(rhs_ptr + nc * rhs_stride[0]);
                    auto *       tile_acc = reinterpret_cast<float *>(acc_mc + nc * acc_tile_stride[1]);
                    Mmt4dKChunkAccF32M8N16K8Vlen256(lhs_mc, rhs_nc, tile_acc, kc, init_zero);
                    if (init_zero && valid_m < mb_i) {
                        std::memset(tile_acc + valid_m * nb_i, 0,
                                    static_cast<size_t>((mb_i - valid_m) * nb_i) * sizeof(float));
                    }
                }
            }
            return;
        }
    }

    if constexpr (mb == 8 && nb == 32 && kb == 8) {
        if (kc > 0 && lhs_stride[1] == 256 && rhs_stride[1] == 1024 && __riscv_vsetvlmax_e32m1() == 32) {
            for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
                const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
                const auto *  lhs_mc  = reinterpret_cast<const float *>(lhs_ptr + mc * lhs_stride[0]);
                auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
                for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
                    const auto * rhs_nc   = reinterpret_cast<const float *>(rhs_ptr + nc * rhs_stride[0]);
                    auto *       tile_acc = reinterpret_cast<float *>(acc_mc + nc * acc_tile_stride[1]);
                    Mmt4dKChunkAccF32M8N32K8Vlen1024(lhs_mc, rhs_nc, tile_acc, kc, init_zero);
                    if (init_zero && valid_m < mb_i) {
                        std::memset(tile_acc + valid_m * nb_i, 0,
                                    static_cast<size_t>((mb_i - valid_m) * nb_i) * sizeof(float));
                    }
                }
            }
            return;
        }
    }

    // Use e32m1 whenever a single vector register covers an entire nb_i row (e.g. VLEN=1024
    // with nb=16 or nb=32), avoiding 2x LMUL=2 issue overhead on wide-vector cores.
    const bool use_m1 = __riscv_vsetvlmax_e32m1() >= static_cast<size_t>(nb_i);
    if (use_m1) {
        for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
            const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
            const auto *  lhs_mc  = lhs_ptr + mc * lhs_stride[0];
            auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
            for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
                const int64_t valid_n  = std::min<int64_t>(n - ni, nb_i);
                const auto *  rhs_nc   = rhs_ptr + nc * rhs_stride[0];
                auto *        tile_acc = reinterpret_cast<float *>(acc_mc + nc * acc_tile_stride[1]);
                if (init_zero && valid_m < mb_i) {
                    std::memset(tile_acc + valid_m * nb_i, 0,
                                static_cast<size_t>((mb_i - valid_m) * nb_i) * sizeof(float));
                }
                const size_t vl = __riscv_vsetvl_e32m1(static_cast<size_t>(valid_n));
                vfloat32m1_t acc0 =
                    init_zero ? __riscv_vfmv_v_f_f32m1(0.0f, vl) : __riscv_vle32_v_f32m1(tile_acc + 0 * nb_i, vl);
                vfloat32m1_t acc1 = (valid_m > 1) ? (init_zero ? __riscv_vfmv_v_f_f32m1(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m1(tile_acc + 1 * nb_i, vl)) :
                                                    acc0;
                vfloat32m1_t acc2 = (valid_m > 2) ? (init_zero ? __riscv_vfmv_v_f_f32m1(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m1(tile_acc + 2 * nb_i, vl)) :
                                                    acc0;
                vfloat32m1_t acc3 = (valid_m > 3) ? (init_zero ? __riscv_vfmv_v_f_f32m1(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m1(tile_acc + 3 * nb_i, vl)) :
                                                    acc0;
                vfloat32m1_t acc4 = (valid_m > 4) ? (init_zero ? __riscv_vfmv_v_f_f32m1(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m1(tile_acc + 4 * nb_i, vl)) :
                                                    acc0;
                vfloat32m1_t acc5 = (valid_m > 5) ? (init_zero ? __riscv_vfmv_v_f_f32m1(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m1(tile_acc + 5 * nb_i, vl)) :
                                                    acc0;
                vfloat32m1_t acc6 = (valid_m > 6) ? (init_zero ? __riscv_vfmv_v_f_f32m1(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m1(tile_acc + 6 * nb_i, vl)) :
                                                    acc0;
                vfloat32m1_t acc7 = (valid_m > 7) ? (init_zero ? __riscv_vfmv_v_f_f32m1(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m1(tile_acc + 7 * nb_i, vl)) :
                                                    acc0;
                for (int64_t ki = 0; ki < kc; ++ki) {
                    const auto * a_blk = reinterpret_cast<const float *>(lhs_mc + ki * lhs_stride[1]);
                    const auto * b_blk = reinterpret_cast<const float *>(rhs_nc + ki * rhs_stride[1]);
                    for (int64_t kk = 0; kk < kb_i; ++kk) {
                        const vfloat32m1_t b_vec = __riscv_vle32_v_f32m1(b_blk + kk * nb_i, vl);
                        acc0                     = __riscv_vfmacc_vf_f32m1(acc0, a_blk[0 * kb_i + kk], b_vec, vl);
                        if (valid_m > 1) {
                            acc1 = __riscv_vfmacc_vf_f32m1(acc1, a_blk[1 * kb_i + kk], b_vec, vl);
                        }
                        if (valid_m > 2) {
                            acc2 = __riscv_vfmacc_vf_f32m1(acc2, a_blk[2 * kb_i + kk], b_vec, vl);
                        }
                        if (valid_m > 3) {
                            acc3 = __riscv_vfmacc_vf_f32m1(acc3, a_blk[3 * kb_i + kk], b_vec, vl);
                        }
                        if (valid_m > 4) {
                            acc4 = __riscv_vfmacc_vf_f32m1(acc4, a_blk[4 * kb_i + kk], b_vec, vl);
                        }
                        if (valid_m > 5) {
                            acc5 = __riscv_vfmacc_vf_f32m1(acc5, a_blk[5 * kb_i + kk], b_vec, vl);
                        }
                        if (valid_m > 6) {
                            acc6 = __riscv_vfmacc_vf_f32m1(acc6, a_blk[6 * kb_i + kk], b_vec, vl);
                        }
                        if (valid_m > 7) {
                            acc7 = __riscv_vfmacc_vf_f32m1(acc7, a_blk[7 * kb_i + kk], b_vec, vl);
                        }
                    }
                }
                __riscv_vse32_v_f32m1(tile_acc + 0 * nb_i, acc0, vl);
                if (valid_m > 1) {
                    __riscv_vse32_v_f32m1(tile_acc + 1 * nb_i, acc1, vl);
                }
                if (valid_m > 2) {
                    __riscv_vse32_v_f32m1(tile_acc + 2 * nb_i, acc2, vl);
                }
                if (valid_m > 3) {
                    __riscv_vse32_v_f32m1(tile_acc + 3 * nb_i, acc3, vl);
                }
                if (valid_m > 4) {
                    __riscv_vse32_v_f32m1(tile_acc + 4 * nb_i, acc4, vl);
                }
                if (valid_m > 5) {
                    __riscv_vse32_v_f32m1(tile_acc + 5 * nb_i, acc5, vl);
                }
                if (valid_m > 6) {
                    __riscv_vse32_v_f32m1(tile_acc + 6 * nb_i, acc6, vl);
                }
                if (valid_m > 7) {
                    __riscv_vse32_v_f32m1(tile_acc + 7 * nb_i, acc7, vl);
                }
            }
        }
        return;
    }

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
        const auto *  lhs_mc  = lhs_ptr + mc * lhs_stride[0];
        auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const int64_t valid_n  = std::min<int64_t>(n - ni, nb_i);
            const auto *  rhs_nc   = rhs_ptr + nc * rhs_stride[0];
            auto *        tile_acc = reinterpret_cast<float *>(acc_mc + nc * acc_tile_stride[1]);
            if (init_zero && valid_m < mb_i) {
                std::memset(tile_acc + valid_m * nb_i, 0, static_cast<size_t>((mb_i - valid_m) * nb_i) * sizeof(float));
            }
            for (int64_t col = 0; col < valid_n;) {
                const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(valid_n - col));
                vfloat32m2_t acc0 =
                    init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) : __riscv_vle32_v_f32m2(tile_acc + 0 * nb_i + col, vl);
                vfloat32m2_t acc1 = (valid_m > 1) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 1 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc2 = (valid_m > 2) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 2 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc3 = (valid_m > 3) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 3 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc4 = (valid_m > 4) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 4 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc5 = (valid_m > 5) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 5 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc6 = (valid_m > 6) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 6 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc7 = (valid_m > 7) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 7 * nb_i + col, vl)) :
                                                    acc0;

                if (valid_m == 8) {
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        const auto * a_blk = reinterpret_cast<const float *>(lhs_mc + ki * lhs_stride[1]);
                        const auto * b_blk = reinterpret_cast<const float *>(rhs_nc + ki * rhs_stride[1]) + col;
                        for (int64_t kk = 0; kk < kb_i; ++kk) {
                            const vfloat32m2_t b_vec = __riscv_vle32_v_f32m2(b_blk + kk * nb_i, vl);
                            acc0                     = __riscv_vfmacc_vf_f32m2(acc0, a_blk[0 * kb_i + kk], b_vec, vl);
                            acc1                     = __riscv_vfmacc_vf_f32m2(acc1, a_blk[1 * kb_i + kk], b_vec, vl);
                            acc2                     = __riscv_vfmacc_vf_f32m2(acc2, a_blk[2 * kb_i + kk], b_vec, vl);
                            acc3                     = __riscv_vfmacc_vf_f32m2(acc3, a_blk[3 * kb_i + kk], b_vec, vl);
                            acc4                     = __riscv_vfmacc_vf_f32m2(acc4, a_blk[4 * kb_i + kk], b_vec, vl);
                            acc5                     = __riscv_vfmacc_vf_f32m2(acc5, a_blk[5 * kb_i + kk], b_vec, vl);
                            acc6                     = __riscv_vfmacc_vf_f32m2(acc6, a_blk[6 * kb_i + kk], b_vec, vl);
                            acc7                     = __riscv_vfmacc_vf_f32m2(acc7, a_blk[7 * kb_i + kk], b_vec, vl);
                        }
                    }
                    __riscv_vse32_v_f32m2(tile_acc + 0 * nb_i + col, acc0, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 1 * nb_i + col, acc1, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 2 * nb_i + col, acc2, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 3 * nb_i + col, acc3, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 4 * nb_i + col, acc4, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 5 * nb_i + col, acc5, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 6 * nb_i + col, acc6, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 7 * nb_i + col, acc7, vl);
                } else {
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        const auto * a_blk = reinterpret_cast<const float *>(lhs_mc + ki * lhs_stride[1]);
                        const auto * b_blk = reinterpret_cast<const float *>(rhs_nc + ki * rhs_stride[1]) + col;
                        for (int64_t kk = 0; kk < kb_i; ++kk) {
                            const vfloat32m2_t b_vec = __riscv_vle32_v_f32m2(b_blk + kk * nb_i, vl);
                            acc0                     = __riscv_vfmacc_vf_f32m2(acc0, a_blk[0 * kb_i + kk], b_vec, vl);
                            if (valid_m > 1) {
                                acc1 = __riscv_vfmacc_vf_f32m2(acc1, a_blk[1 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 2) {
                                acc2 = __riscv_vfmacc_vf_f32m2(acc2, a_blk[2 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 3) {
                                acc3 = __riscv_vfmacc_vf_f32m2(acc3, a_blk[3 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 4) {
                                acc4 = __riscv_vfmacc_vf_f32m2(acc4, a_blk[4 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 5) {
                                acc5 = __riscv_vfmacc_vf_f32m2(acc5, a_blk[5 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 6) {
                                acc6 = __riscv_vfmacc_vf_f32m2(acc6, a_blk[6 * kb_i + kk], b_vec, vl);
                            }
                        }
                    }
                    __riscv_vse32_v_f32m2(tile_acc + 0 * nb_i + col, acc0, vl);
                    if (valid_m > 1) {
                        __riscv_vse32_v_f32m2(tile_acc + 1 * nb_i + col, acc1, vl);
                    }
                    if (valid_m > 2) {
                        __riscv_vse32_v_f32m2(tile_acc + 2 * nb_i + col, acc2, vl);
                    }
                    if (valid_m > 3) {
                        __riscv_vse32_v_f32m2(tile_acc + 3 * nb_i + col, acc3, vl);
                    }
                    if (valid_m > 4) {
                        __riscv_vse32_v_f32m2(tile_acc + 4 * nb_i + col, acc4, vl);
                    }
                    if (valid_m > 5) {
                        __riscv_vse32_v_f32m2(tile_acc + 5 * nb_i + col, acc5, vl);
                    }
                    if (valid_m > 6) {
                        __riscv_vse32_v_f32m2(tile_acc + 6 * nb_i + col, acc6, vl);
                    }
                }
                col += static_cast<int64_t>(vl);
            }
        }
    }
}

template <size_t mb, size_t nb, size_t kb>
inline void Mmt4dKChunkAccF16PermInner(const uint8_t *        lhs_ptr,
                                       std::array<int64_t, 2> lhs_stride,
                                       const uint8_t *        rhs_ptr,
                                       std::array<int64_t, 2> rhs_stride,
                                       uint8_t *              acc_ptr,
                                       std::array<int64_t, 2> acc_tile_stride,
                                       int64_t                m,
                                       int64_t                n,
                                       int64_t                kc,
                                       bool                   init_zero) {
    constexpr int64_t mb_i = static_cast<int64_t>(mb);
    constexpr int64_t nb_i = static_cast<int64_t>(nb);
    constexpr int64_t kb_i = static_cast<int64_t>(kb);

    if constexpr (mb == 8 && nb == 16 && kb == 8) {
        if (kc > 0 && lhs_stride[1] == 128 && rhs_stride[1] == 256 && __riscv_vsetvlmax_e16m1() == 16) {
            for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
                const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
                const auto *  lhs_mc  = reinterpret_cast<const _spe_fp16_ *>(lhs_ptr + mc * lhs_stride[0]);
                auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
                for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
                    const auto * rhs_nc   = reinterpret_cast<const _spe_fp16_ *>(rhs_ptr + nc * rhs_stride[0]);
                    auto *       tile_acc = reinterpret_cast<float *>(acc_mc + nc * acc_tile_stride[1]);
                    Mmt4dKChunkAccF16M8N16K8Vlen256(lhs_mc, rhs_nc, tile_acc, kc, init_zero);
                    if (init_zero && valid_m < mb_i) {
                        std::memset(tile_acc + valid_m * nb_i, 0,
                                    static_cast<size_t>((mb_i - valid_m) * nb_i) * sizeof(float));
                    }
                }
            }
            return;
        }
    }

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
        const auto *  lhs_mc  = lhs_ptr + mc * lhs_stride[0];
        auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const int64_t valid_n  = std::min<int64_t>(n - ni, nb_i);
            const auto *  rhs_nc   = rhs_ptr + nc * rhs_stride[0];
            auto *        tile_acc = reinterpret_cast<float *>(acc_mc + nc * acc_tile_stride[1]);
            if (init_zero && valid_m < mb_i) {
                std::memset(tile_acc + valid_m * nb_i, 0, static_cast<size_t>((mb_i - valid_m) * nb_i) * sizeof(float));
            }
            for (int64_t col = 0; col < valid_n;) {
                const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(valid_n - col));
                vfloat32m2_t acc0 =
                    init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) : __riscv_vle32_v_f32m2(tile_acc + 0 * nb_i + col, vl);
                vfloat32m2_t acc1 = (valid_m > 1) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 1 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc2 = (valid_m > 2) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 2 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc3 = (valid_m > 3) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 3 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc4 = (valid_m > 4) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 4 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc5 = (valid_m > 5) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 5 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc6 = (valid_m > 6) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 6 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc7 = (valid_m > 7) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 7 * nb_i + col, vl)) :
                                                    acc0;

                if (valid_m == 8) {
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        const auto * a_blk = reinterpret_cast<const _spe_fp16_ *>(lhs_mc + ki * lhs_stride[1]);
                        const auto * b_blk = reinterpret_cast<const _spe_fp16_ *>(rhs_nc + ki * rhs_stride[1]) + col;
                        for (int64_t kk = 0; kk < kb_i; ++kk) {
                            const vfloat16m1_t b_vec = __riscv_vle16_v_f16m1(b_blk + kk * nb_i, vl);
                            acc0                     = __riscv_vfwmacc_vf_f32m2(acc0, a_blk[0 * kb_i + kk], b_vec, vl);
                            acc1                     = __riscv_vfwmacc_vf_f32m2(acc1, a_blk[1 * kb_i + kk], b_vec, vl);
                            acc2                     = __riscv_vfwmacc_vf_f32m2(acc2, a_blk[2 * kb_i + kk], b_vec, vl);
                            acc3                     = __riscv_vfwmacc_vf_f32m2(acc3, a_blk[3 * kb_i + kk], b_vec, vl);
                            acc4                     = __riscv_vfwmacc_vf_f32m2(acc4, a_blk[4 * kb_i + kk], b_vec, vl);
                            acc5                     = __riscv_vfwmacc_vf_f32m2(acc5, a_blk[5 * kb_i + kk], b_vec, vl);
                            acc6                     = __riscv_vfwmacc_vf_f32m2(acc6, a_blk[6 * kb_i + kk], b_vec, vl);
                            acc7                     = __riscv_vfwmacc_vf_f32m2(acc7, a_blk[7 * kb_i + kk], b_vec, vl);
                        }
                    }
                    __riscv_vse32_v_f32m2(tile_acc + 0 * nb_i + col, acc0, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 1 * nb_i + col, acc1, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 2 * nb_i + col, acc2, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 3 * nb_i + col, acc3, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 4 * nb_i + col, acc4, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 5 * nb_i + col, acc5, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 6 * nb_i + col, acc6, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 7 * nb_i + col, acc7, vl);
                } else {
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        const auto * a_blk = reinterpret_cast<const _spe_fp16_ *>(lhs_mc + ki * lhs_stride[1]);
                        const auto * b_blk = reinterpret_cast<const _spe_fp16_ *>(rhs_nc + ki * rhs_stride[1]) + col;
                        for (int64_t kk = 0; kk < kb_i; ++kk) {
                            const vfloat16m1_t b_vec = __riscv_vle16_v_f16m1(b_blk + kk * nb_i, vl);
                            acc0                     = __riscv_vfwmacc_vf_f32m2(acc0, a_blk[0 * kb_i + kk], b_vec, vl);
                            if (valid_m > 1) {
                                acc1 = __riscv_vfwmacc_vf_f32m2(acc1, a_blk[1 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 2) {
                                acc2 = __riscv_vfwmacc_vf_f32m2(acc2, a_blk[2 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 3) {
                                acc3 = __riscv_vfwmacc_vf_f32m2(acc3, a_blk[3 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 4) {
                                acc4 = __riscv_vfwmacc_vf_f32m2(acc4, a_blk[4 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 5) {
                                acc5 = __riscv_vfwmacc_vf_f32m2(acc5, a_blk[5 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 6) {
                                acc6 = __riscv_vfwmacc_vf_f32m2(acc6, a_blk[6 * kb_i + kk], b_vec, vl);
                            }
                        }
                    }
                    __riscv_vse32_v_f32m2(tile_acc + 0 * nb_i + col, acc0, vl);
                    if (valid_m > 1) {
                        __riscv_vse32_v_f32m2(tile_acc + 1 * nb_i + col, acc1, vl);
                    }
                    if (valid_m > 2) {
                        __riscv_vse32_v_f32m2(tile_acc + 2 * nb_i + col, acc2, vl);
                    }
                    if (valid_m > 3) {
                        __riscv_vse32_v_f32m2(tile_acc + 3 * nb_i + col, acc3, vl);
                    }
                    if (valid_m > 4) {
                        __riscv_vse32_v_f32m2(tile_acc + 4 * nb_i + col, acc4, vl);
                    }
                    if (valid_m > 5) {
                        __riscv_vse32_v_f32m2(tile_acc + 5 * nb_i + col, acc5, vl);
                    }
                    if (valid_m > 6) {
                        __riscv_vse32_v_f32m2(tile_acc + 6 * nb_i + col, acc6, vl);
                    }
                }
                col += static_cast<int64_t>(vl);
            }
        }
    }
}

template <typename RawElem> inline void CopyVec(const RawElem * src, RawElem * dst, int64_t count);

template <> inline void CopyVec<uint32_t>(const uint32_t * src, uint32_t * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(count));
        __riscv_vse32_v_u32m4(dst, __riscv_vle32_v_u32m4(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void CopyVec<uint16_t>(const uint16_t * src, uint16_t * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e16m4(static_cast<size_t>(count));
        __riscv_vse16_v_u16m4(dst, __riscv_vle16_v_u16m4(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void CopyVec<uint8_t>(const uint8_t * src, uint8_t * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e8m4(static_cast<size_t>(count));
        __riscv_vse8_v_u8m4(dst, __riscv_vle8_v_u8m4(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <typename RawElem> inline void FillVec(RawElem * dst, int64_t count, RawElem val);

template <> inline void FillVec<uint32_t>(uint32_t * dst, int64_t count, uint32_t val) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(count));
        __riscv_vse32_v_u32m4(dst, __riscv_vmv_v_x_u32m4(val, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void FillVec<uint16_t>(uint16_t * dst, int64_t count, uint16_t val) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e16m4(static_cast<size_t>(count));
        __riscv_vse16_v_u16m4(dst, __riscv_vmv_v_x_u16m4(val, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void FillVec<uint8_t>(uint8_t * dst, int64_t count, uint8_t val) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e8m4(static_cast<size_t>(count));
        __riscv_vse8_v_u8m4(dst, __riscv_vmv_v_x_u8m4(val, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

}  // namespace

template <typename lhs_type, typename rhs_type, typename acc_type>
void spe_mmt4d_kchunk_acc(lhs_type               lhs,
                          std::array<int64_t, 2> lhs_stride,
                          rhs_type               rhs,
                          std::array<int64_t, 2> rhs_stride,
                          acc_type               acc,
                          std::array<int64_t, 2> acc_tile_stride,
                          int64_t                m,
                          int64_t                n,
                          int64_t                kc,
                          bool                   init_zero) {
    using T                   = typename lhs_type::raw_elem_t;
    constexpr size_t mb       = lhs_type::logical_tile_r;
    constexpr size_t nb       = rhs_type::logical_tile_r;
    constexpr size_t kb       = lhs_type::logical_tile_c;
    constexpr bool   perm_rhs = spekernel::is_col_major_tile<rhs_type>;
    static_assert(perm_rhs, "RVV spe_mmt4d_kchunk_acc expects transposed Tile2D_T RHS");
    static_assert(spekernel::is_row_major_tile<acc_type> && std::is_same_v<typename acc_type::raw_elem_t, float>,
                  "RVV spe_mmt4d_kchunk_acc outputs row-major FP32 tiles");

    if (m <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    const auto * lhs_ptr = reinterpret_cast<const uint8_t *>(lhs.data());
    const auto * rhs_ptr = reinterpret_cast<const uint8_t *>(rhs.data());
    auto *       acc_ptr = reinterpret_cast<uint8_t *>(acc.data());

    if constexpr (std::is_same_v<T, float>) {
        Mmt4dKChunkAccF32PermInner<mb, nb, kb>(lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, acc_ptr, acc_tile_stride, m, n,
                                               kc, init_zero);
    } else {
        static_assert(std::is_same_v<T, _spe_fp16_>);
        Mmt4dKChunkAccF16PermInner<mb, nb, kb>(lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, acc_ptr, acc_tile_stride, m, n,
                                               kc, init_zero);
    }
}

template <typename acc_type, typename out_type, size_t epilogue_type>
void spe_dense_epilogue_finalize(acc_type                               acc_base,
                                 std::array<int64_t, 2>                 acc_tile_stride,
                                 int64_t                                split_stride,
                                 int64_t                                split_count,
                                 spekernel::spe_mmt4d_input_t<out_type> out_rhs,
                                 std::array<int64_t, 2>                 out_rhs_stride,
                                 out_type                               out,
                                 std::array<int64_t, 2>                 out_stride,
                                 int64_t                                m,
                                 int64_t                                n,
                                 int64_t                                m_start,
                                 int64_t                                n_start,
                                 const void *                           epilogue) {
    using OutT                  = typename out_type::raw_elem_t;
    constexpr int64_t mb_i      = static_cast<int64_t>(acc_type::tile_r);
    constexpr int64_t nb_i      = static_cast<int64_t>(acc_type::tile_c);
    constexpr bool    has_bias  = HasFlag(epilogue_type, spe_epilogue_type::ADD_BIAS);
    constexpr bool    has_clip  = HasFlag(epilogue_type, spe_epilogue_type::MinMaxClip);
    constexpr bool    allow_rhs = (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    static_assert(std::is_same_v<typename acc_type::raw_elem_t, float> && spekernel::is_row_major_tile<acc_type>,
                  "RVV finalize expects row-major FP32 Tile2D accumulator");
    static_assert(std::is_same_v<OutT, float> || std::is_same_v<OutT, _spe_fp16_>,
                  "RVV finalize supports FP32 and FP16 outputs");
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE || epilogue_type == EPILOGUE_TYPE_ADD_BIAS ||
                      epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  "RVV finalize supports NONE, ADD_BIAS, and ADD_BIAS_MINMAXCLIP");
    if constexpr (!allow_rhs) {
        (void) out_rhs;
        (void) out_rhs_stride;
    }
    (void) m_start;

    if (m <= 0 || n <= 0 || split_count <= 0) {
        return;
    }

    const auto *  ep          = static_cast<const spe_epilogue_params_t<float> *>(epilogue);
    const int64_t nci         = n_start / nb_i;
    const int64_t bias_stride = (ep && ep->parameters.AddBias.bias) ? ep->parameters.AddBias.bias_stride_0 : 0;
    const auto *  bias_base   = (ep && ep->parameters.AddBias.bias) ?
                                    reinterpret_cast<const uint8_t *>(ep->parameters.AddBias.bias) + nci * bias_stride :
                                    nullptr;
    const float   min_f       = ep ? ep->parameters.MinMaxClip.f_min_value : -std::numeric_limits<float>::infinity();
    const float   max_f       = ep ? ep->parameters.MinMaxClip.f_max_value : std::numeric_limits<float>::infinity();

    const auto * acc_root = reinterpret_cast<const uint8_t *>(acc_base.data());
    auto *       out_root = reinterpret_cast<uint8_t *>(out.data());
    const auto * rhs_root = (allow_rhs && out_rhs.data()) ? reinterpret_cast<const uint8_t *>(out_rhs.data()) : nullptr;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
        auto *        out_mc  = out_root + mc * out_stride[0];
        const auto *  rhs_mc  = rhs_root ? (rhs_root + mc * out_rhs_stride[0]) : nullptr;
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const int64_t valid_n  = std::min<int64_t>(n - ni, nb_i);
            const int64_t tile_off = mc * acc_tile_stride[0] + nc * acc_tile_stride[1];
            const auto * bias_ptr = bias_base ? reinterpret_cast<const float *>(bias_base + nc * bias_stride) : nullptr;
            for (int64_t r = 0; r < valid_m; ++r) {
                auto * out_row =
                    reinterpret_cast<OutT *>(out_mc + r * out_stride[1] + ni * static_cast<int64_t>(sizeof(OutT)));
                const auto * rhs_row = rhs_mc ?
                                           reinterpret_cast<const OutT *>(rhs_mc + r * out_rhs_stride[1] +
                                                                          ni * static_cast<int64_t>(sizeof(OutT))) :
                                           nullptr;
                if constexpr (std::is_same_v<OutT, float>) {
                    if (__riscv_vsetvlmax_e32m1() >= static_cast<size_t>(valid_n)) {
                        const size_t vl  = __riscv_vsetvl_e32m1(static_cast<size_t>(valid_n));
                        const auto * t0  = reinterpret_cast<const float *>(acc_root + tile_off);
                        vfloat32m1_t sum = __riscv_vle32_v_f32m1(t0 + r * nb_i, vl);
                        for (int64_t s = 1; s < split_count; ++s) {
                            const auto * ts = reinterpret_cast<const float *>(acc_root + s * split_stride + tile_off);
                            sum             = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(ts + r * nb_i, vl), vl);
                        }
                        if constexpr (has_bias) {
                            if (bias_ptr) {
                                sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(bias_ptr, vl), vl);
                            }
                        }
                        if constexpr (has_clip) {
                            sum = __riscv_vfmin_vf_f32m1(__riscv_vfmax_vf_f32m1(sum, min_f, vl), max_f, vl);
                        }
                        if (rhs_row) {
                            sum = __riscv_vfadd_vv_f32m1(sum, __riscv_vle32_v_f32m1(rhs_row, vl), vl);
                        }
                        __riscv_vse32_v_f32m1(out_row, sum, vl);
                        continue;
                    }
                }
                for (int64_t col = 0; col < valid_n;) {
                    const size_t vl  = __riscv_vsetvl_e32m2(static_cast<size_t>(valid_n - col));
                    const auto * t0  = reinterpret_cast<const float *>(acc_root + tile_off);
                    vfloat32m2_t sum = __riscv_vle32_v_f32m2(t0 + r * nb_i + col, vl);
                    for (int64_t s = 1; s < split_count; ++s) {
                        const auto * ts = reinterpret_cast<const float *>(acc_root + s * split_stride + tile_off);
                        sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vle32_v_f32m2(ts + r * nb_i + col, vl), vl);
                    }
                    if constexpr (has_bias) {
                        if (bias_ptr) {
                            sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vle32_v_f32m2(bias_ptr + col, vl), vl);
                        }
                    }
                    if constexpr (std::is_same_v<OutT, _spe_fp16_>) {
                        vfloat16m1_t h = __riscv_vfncvt_f_f_w_f16m1(sum, vl);
                        if constexpr (has_clip) {
                            h = __riscv_vfmin_vf_f16m1(__riscv_vfmax_vf_f16m1(h, static_cast<_spe_fp16_>(min_f), vl),
                                                       static_cast<_spe_fp16_>(max_f), vl);
                        }
                        if (rhs_row) {
                            h = __riscv_vfadd_vv_f16m1(h, __riscv_vle16_v_f16m1(rhs_row + col, vl), vl);
                        }
                        __riscv_vse16_v_f16m1(out_row + col, h, vl);
                    } else {
                        if constexpr (has_clip) {
                            sum = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(sum, min_f, vl), max_f, vl);
                        }
                        if (rhs_row) {
                            sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vle32_v_f32m2(rhs_row + col, vl), vl);
                        }
                        __riscv_vse32_v_f32m2(out_row + col, sum, vl);
                    }
                    col += static_cast<int64_t>(vl);
                }
            }
        }
    }
}

template <typename in_type, typename out_type>
auto spe_im2col_pack_kslice_2d(in_type                data_im,
                               std::array<int64_t, 2> i_stride_bytes,
                               out_type               packed_a,
                               std::array<int64_t, 2> packed_a_stride,
                               std::array<int64_t, 2> i_size,
                               std::array<int64_t, 2> o_size,
                               int64_t                m_start,
                               int64_t                m_count,
                               int64_t                kh,
                               int64_t                kw,
                               int64_t                sh,
                               int64_t                sw,
                               int64_t                dh,
                               int64_t                dw,
                               int64_t                pad_t,
                               int64_t                pad_l,
                               int64_t                icg,
                               int64_t                k_begin,
                               int64_t                k_count,
                               const void * pad) -> std::enable_if_t<spekernel::is_pack_storage<in_type, out_type>> {
    constexpr size_t elem_bytes = sizeof(typename in_type::raw_elem_t);
    using RawElem =
        std::conditional_t<elem_bytes == 1, uint8_t, std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>>;
    constexpr int64_t mb_i     = static_cast<int64_t>(out_type::tile_r);
    constexpr int64_t kb_i     = static_cast<int64_t>(out_type::tile_c);
    constexpr int64_t kb_bytes = kb_i * static_cast<int64_t>(elem_bytes);

    const int64_t ow = o_size[1];
    if (m_count <= 0 || k_count <= 0 || ow <= 0 || icg <= 0 || kw <= 0) {
        return;
    }

    RawElem pad_val = 0;
    if (pad) {
        std::memcpy(&pad_val, pad, elem_bytes);
    }

    const int64_t ih                    = i_size[0];
    const int64_t iw                    = i_size[1];
    const int64_t ih_stride             = i_stride_bytes[0];
    const int64_t iw_stride             = i_stride_bytes[1];
    const int64_t packed_a_row_stride   = packed_a_stride[0];
    const int64_t packed_a_block_stride = packed_a_stride[1];
    const int64_t kc_chunk              = (k_count + kb_i - 1) / kb_i;
    const int64_t mc_count              = (m_count + mb_i - 1) / mb_i;
    const bool    empty_in              = !data_im.data() || ih <= 0 || iw <= 0;
    const auto *  im_bytes              = reinterpret_cast<const uint8_t *>(data_im.data());
    auto *        dst_root              = reinterpret_cast<uint8_t *>(packed_a.data());

    // Unit-stride e8m1 vector copy/fill for a single kb_bytes chunk (8/16/32 B).
    // Fits in 1 vector register on VLEN >= 256 (K1/K3), avoiding slow power-of-2
    // strided segment stores (vssseg*) and using zero stack buffers.
    const bool   single_reg_kb = (__riscv_vsetvl_e8m1(static_cast<size_t>(kb_bytes)) == static_cast<size_t>(kb_bytes));
    const size_t vl_kb         = static_cast<size_t>(kb_bytes);
    const vuint8m1_t v_pad_kb  = [&]() -> vuint8m1_t {
        if constexpr (elem_bytes == 1) {
            return __riscv_vmv_v_x_u8m1(pad_val, vl_kb);
        } else if constexpr (elem_bytes == 2) {
            const size_t vl_e = __riscv_vsetvl_e16m1(static_cast<size_t>(kb_i));
            return __riscv_vreinterpret_v_u16m1_u8m1(__riscv_vmv_v_x_u16m1(pad_val, vl_e));
        } else {
            static_assert(elem_bytes == 4);
            const size_t vl_e = __riscv_vsetvl_e32m1(static_cast<size_t>(kb_i));
            return __riscv_vreinterpret_v_u32m1_u8m1(__riscv_vmv_v_x_u32m1(pad_val, vl_e));
        }
    }();

    auto copy_blocks_unit = [&](const uint8_t * src_row, uint8_t * dst_row, int64_t n_blks) {
        if (single_reg_kb) {
            int64_t b = 0;
            for (; b + 4 <= n_blks; b += 4) {
                const uint8_t *  s  = src_row + b * kb_bytes;
                const vuint8m1_t v0 = __riscv_vle8_v_u8m1(s + 0 * kb_bytes, vl_kb);
                const vuint8m1_t v1 = __riscv_vle8_v_u8m1(s + 1 * kb_bytes, vl_kb);
                const vuint8m1_t v2 = __riscv_vle8_v_u8m1(s + 2 * kb_bytes, vl_kb);
                const vuint8m1_t v3 = __riscv_vle8_v_u8m1(s + 3 * kb_bytes, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + (b + 0) * packed_a_block_stride, v0, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + (b + 1) * packed_a_block_stride, v1, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + (b + 2) * packed_a_block_stride, v2, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + (b + 3) * packed_a_block_stride, v3, vl_kb);
            }
            for (; b < n_blks; ++b) {
                const vuint8m1_t v = __riscv_vle8_v_u8m1(src_row + b * kb_bytes, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + b * packed_a_block_stride, v, vl_kb);
            }
            return;
        }
        const auto * s_t = reinterpret_cast<const RawElem *>(src_row);
        for (int64_t b = 0; b < n_blks; ++b) {
            CopyVec<RawElem>(s_t + b * kb_i, reinterpret_cast<RawElem *>(dst_row + b * packed_a_block_stride), kb_i);
        }
    };

    auto pad_blocks_unit = [&](uint8_t * dst_row, int64_t n_blks) {
        if (single_reg_kb) {
            for (int64_t b = 0; b < n_blks; ++b) {
                __riscv_vse8_v_u8m1(dst_row + b * packed_a_block_stride, v_pad_kb, vl_kb);
            }
            return;
        }
        for (int64_t b = 0; b < n_blks; ++b) {
            FillVec<RawElem>(reinterpret_cast<RawElem *>(dst_row + b * packed_a_block_stride), kb_i, pad_val);
        }
    };

    for (int64_t mc = 0; mc < mc_count; ++mc) {
        const int64_t row_base   = mc * mb_i;
        const int64_t panel_rows = std::min<int64_t>(mb_i, m_count - row_base);
        const int64_t pos0       = m_start + row_base;
        const int64_t oh_start   = pos0 / ow;
        const int64_t ow_start   = pos0 % ow;
        const bool    same_oh    = (ow_start + panel_rows <= ow);
        auto *        dst_mc     = dst_root + mc * packed_a_row_stride;

        for (int64_t ki = 0; ki < kc_chunk;) {
            const int64_t k_off     = ki * kb_i;
            const int64_t k_valid   = std::min<int64_t>(kb_i, k_count - k_off);
            const int64_t k_abs     = k_begin + k_off;
            const int64_t tap0      = k_abs / icg;
            const int64_t c0        = k_abs % icg;
            const bool    single_kb = !empty_in && k_valid == kb_i && (c0 + kb_i <= icg);

            if (single_kb) {
                const int64_t n_blks   = std::min<int64_t>(icg - c0, k_count - k_off) / kb_i;
                const int64_t khi      = tap0 / kw;
                const int64_t kwi      = tap0 % kw;
                const int64_t dh_kh    = khi * dh - pad_t;
                const int64_t dw_kw    = kwi * dw - pad_l;
                const int64_t c_off    = c0 * static_cast<int64_t>(elem_bytes);
                auto *        dst_base = dst_mc + ki * packed_a_block_stride;

                const int64_t ih0      = oh_start * sh + dh_kh;
                const int64_t iw_first = ow_start * sw + dw_kw;
                const int64_t iw_last  = (ow_start + panel_rows - 1) * sw + dw_kw;

                if (same_oh && (khi >= kh || ih0 < 0 || ih0 >= ih)) {
                    // Entire panel row is outside the input height: contiguous pad fill per block.
                    for (int64_t b = 0; b < n_blks; ++b) {
                        auto * dst_blk = reinterpret_cast<RawElem *>(dst_base + b * packed_a_block_stride);
                        FillVec<RawElem>(dst_blk, mb_i * kb_i, pad_val);
                    }
                    ki += n_blks;
                    continue;
                }

                if (same_oh && single_reg_kb && khi < kh && ih0 >= 0 && ih0 < ih && iw_first >= 0 && iw_last < iw) {
                    // Interior fast path: all panel_rows are valid in-bounds on the same input row.
                    // Group 4 blocks per cache-line read and write sequentially down panel_rows.
                    const uint8_t * src_row0 = im_bytes + ih0 * ih_stride + iw_first * iw_stride + c_off;
                    const int64_t   row_step = sw * iw_stride;
                    int64_t         b        = 0;
                    for (; b + 4 <= n_blks; b += 4) {
                        const uint8_t * s_r = src_row0 + b * kb_bytes;
                        uint8_t *       d0  = dst_base + (b + 0) * packed_a_block_stride;
                        uint8_t *       d1  = dst_base + (b + 1) * packed_a_block_stride;
                        uint8_t *       d2  = dst_base + (b + 2) * packed_a_block_stride;
                        uint8_t *       d3  = dst_base + (b + 3) * packed_a_block_stride;
                        for (int64_t r = 0; r < panel_rows; ++r) {
                            const vuint8m1_t v0 = __riscv_vle8_v_u8m1(s_r + 0 * kb_bytes, vl_kb);
                            const vuint8m1_t v1 = __riscv_vle8_v_u8m1(s_r + 1 * kb_bytes, vl_kb);
                            const vuint8m1_t v2 = __riscv_vle8_v_u8m1(s_r + 2 * kb_bytes, vl_kb);
                            const vuint8m1_t v3 = __riscv_vle8_v_u8m1(s_r + 3 * kb_bytes, vl_kb);
                            __riscv_vse8_v_u8m1(d0 + r * kb_bytes, v0, vl_kb);
                            __riscv_vse8_v_u8m1(d1 + r * kb_bytes, v1, vl_kb);
                            __riscv_vse8_v_u8m1(d2 + r * kb_bytes, v2, vl_kb);
                            __riscv_vse8_v_u8m1(d3 + r * kb_bytes, v3, vl_kb);
                            s_r += row_step;
                        }
                    }
                    for (; b < n_blks; ++b) {
                        const uint8_t * s_r = src_row0 + b * kb_bytes;
                        uint8_t *       d0  = dst_base + b * packed_a_block_stride;
                        for (int64_t r = 0; r < panel_rows; ++r) {
                            __riscv_vse8_v_u8m1(d0 + r * kb_bytes, __riscv_vle8_v_u8m1(s_r, vl_kb), vl_kb);
                            s_r += row_step;
                        }
                    }
                } else {
                    int64_t oh_r = oh_start;
                    int64_t ow_r = ow_start;
                    for (int64_t r = 0; r < panel_rows; ++r) {
                        const int64_t ih_i    = oh_r * sh + dh_kh;
                        const int64_t iw_i    = ow_r * sw + dw_kw;
                        uint8_t *     dst_row = dst_base + r * kb_bytes;
                        if (khi < kh && ih_i >= 0 && ih_i < ih && iw_i >= 0 && iw_i < iw) {
                            copy_blocks_unit(im_bytes + ih_i * ih_stride + iw_i * iw_stride + c_off, dst_row, n_blks);
                        } else {
                            pad_blocks_unit(dst_row, n_blks);
                        }
                        if (++ow_r == ow) {
                            ow_r = 0;
                            ++oh_r;
                        }
                    }
                }
                if (panel_rows < mb_i) {
                    for (int64_t b = 0; b < n_blks; ++b) {
                        auto * dst_blk = reinterpret_cast<RawElem *>(dst_base + b * packed_a_block_stride);
                        FillVec<RawElem>(dst_blk + panel_rows * kb_i, (mb_i - panel_rows) * kb_i, pad_val);
                    }
                }
                ki += n_blks;
            } else {
                auto * dst_blk = reinterpret_cast<RawElem *>(dst_mc + ki * packed_a_block_stride);
                if (empty_in) {
                    FillVec<RawElem>(dst_blk, mb_i * kb_i, pad_val);
                    ++ki;
                    continue;
                }
                // Hoist tap/khi/kwi division outside panel_rows (zero stack arrays).
                int64_t kk_done = 0;
                while (kk_done < k_valid) {
                    const int64_t k_cur = k_abs + kk_done;
                    const int64_t tap   = k_cur / icg;
                    const int64_t c     = k_cur % icg;
                    const int64_t run   = std::min<int64_t>(k_valid - kk_done, icg - c);
                    const int64_t khi   = tap / kw;
                    const int64_t kwi   = tap % kw;
                    const int64_t dh_kh = khi * dh - pad_t;
                    const int64_t dw_kw = kwi * dw - pad_l;
                    const int64_t c_off = c * static_cast<int64_t>(elem_bytes);

                    int64_t oh_r = oh_start;
                    int64_t ow_r = ow_start;
                    for (int64_t r = 0; r < panel_rows; ++r) {
                        const int64_t ih_i = oh_r * sh + dh_kh;
                        const int64_t iw_i = ow_r * sw + dw_kw;
                        RawElem *     out  = dst_blk + r * kb_i + kk_done;
                        if (khi < kh && ih_i >= 0 && ih_i < ih && iw_i >= 0 && iw_i < iw) {
                            CopyVec<RawElem>(reinterpret_cast<const RawElem *>(im_bytes + ih_i * ih_stride +
                                                                               iw_i * iw_stride + c_off),
                                             out, run);
                        } else {
                            FillVec<RawElem>(out, run, pad_val);
                        }
                        if (++ow_r == ow) {
                            ow_r = 0;
                            ++oh_r;
                        }
                    }
                    kk_done += run;
                }
                if (k_valid < kb_i) {
                    for (int64_t r = 0; r < panel_rows; ++r) {
                        FillVec<RawElem>(dst_blk + r * kb_i + k_valid, kb_i - k_valid, pad_val);
                    }
                }
                if (panel_rows < mb_i) {
                    FillVec<RawElem>(dst_blk + panel_rows * kb_i, (mb_i - panel_rows) * kb_i, pad_val);
                }
                ++ki;
            }
        }
    }
}

template <typename in_type, typename out_type>
auto spe_im2col_pack_kslice_3d(in_type                data_im,
                               std::array<int64_t, 3> i_stride_bytes,
                               out_type               packed_a,
                               std::array<int64_t, 2> packed_a_stride,
                               std::array<int64_t, 3> i_size,
                               std::array<int64_t, 3> o_size,
                               int64_t                m_start,
                               int64_t                m_count,
                               std::array<int64_t, 3> kernel,
                               std::array<int64_t, 3> strides,
                               std::array<int64_t, 3> dilations,
                               std::array<int64_t, 3> pads,
                               int64_t                icg,
                               int64_t                k_begin,
                               int64_t                k_count,
                               const void * pad) -> std::enable_if_t<spekernel::is_pack_storage<in_type, out_type>> {
    constexpr size_t elem_bytes = sizeof(typename in_type::raw_elem_t);
    using RawElem =
        std::conditional_t<elem_bytes == 1, uint8_t, std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>>;
    constexpr int64_t mb_i     = static_cast<int64_t>(out_type::tile_r);
    constexpr int64_t kb_i     = static_cast<int64_t>(out_type::tile_c);
    constexpr int64_t kb_bytes = kb_i * static_cast<int64_t>(elem_bytes);

    const int64_t oh  = o_size[1];
    const int64_t ow  = o_size[2];
    const int64_t ohw = oh * ow;
    const int64_t kd  = kernel[0];
    const int64_t kh  = kernel[1];
    const int64_t kw  = kernel[2];
    const int64_t khw = kh * kw;
    if (m_count <= 0 || k_count <= 0 || oh <= 0 || ow <= 0 || icg <= 0 || kd <= 0 || kh <= 0 || kw <= 0) {
        return;
    }

    RawElem pad_val = 0;
    if (pad) {
        std::memcpy(&pad_val, pad, elem_bytes);
    }

    const int64_t id                    = i_size[0];
    const int64_t ih                    = i_size[1];
    const int64_t iw                    = i_size[2];
    const int64_t id_stride             = i_stride_bytes[0];
    const int64_t ih_stride             = i_stride_bytes[1];
    const int64_t iw_stride             = i_stride_bytes[2];
    const int64_t sd                    = strides[0];
    const int64_t sh                    = strides[1];
    const int64_t sw                    = strides[2];
    const int64_t dd                    = dilations[0];
    const int64_t dh                    = dilations[1];
    const int64_t dw                    = dilations[2];
    const int64_t pad_f                 = pads[0];
    const int64_t pad_t                 = pads[1];
    const int64_t pad_l                 = pads[2];
    const int64_t packed_a_row_stride   = packed_a_stride[0];
    const int64_t packed_a_block_stride = packed_a_stride[1];
    const int64_t kc_chunk              = (k_count + kb_i - 1) / kb_i;
    const int64_t mc_count              = (m_count + mb_i - 1) / mb_i;
    const bool    empty_in              = !data_im.data() || id <= 0 || ih <= 0 || iw <= 0;
    const auto *  im_bytes              = reinterpret_cast<const uint8_t *>(data_im.data());
    auto *        dst_root              = reinterpret_cast<uint8_t *>(packed_a.data());

    const bool   single_reg_kb = (__riscv_vsetvl_e8m1(static_cast<size_t>(kb_bytes)) == static_cast<size_t>(kb_bytes));
    const size_t vl_kb         = static_cast<size_t>(kb_bytes);
    const vuint8m1_t v_pad_kb  = [&]() -> vuint8m1_t {
        if constexpr (elem_bytes == 1) {
            return __riscv_vmv_v_x_u8m1(pad_val, vl_kb);
        } else if constexpr (elem_bytes == 2) {
            const size_t vl_e = __riscv_vsetvl_e16m1(static_cast<size_t>(kb_i));
            return __riscv_vreinterpret_v_u16m1_u8m1(__riscv_vmv_v_x_u16m1(pad_val, vl_e));
        } else {
            static_assert(elem_bytes == 4);
            const size_t vl_e = __riscv_vsetvl_e32m1(static_cast<size_t>(kb_i));
            return __riscv_vreinterpret_v_u32m1_u8m1(__riscv_vmv_v_x_u32m1(pad_val, vl_e));
        }
    }();

    auto copy_blocks_unit = [&](const uint8_t * src_row, uint8_t * dst_row, int64_t n_blks) {
        if (single_reg_kb) {
            int64_t b = 0;
            for (; b + 4 <= n_blks; b += 4) {
                const uint8_t *  s  = src_row + b * kb_bytes;
                const vuint8m1_t v0 = __riscv_vle8_v_u8m1(s + 0 * kb_bytes, vl_kb);
                const vuint8m1_t v1 = __riscv_vle8_v_u8m1(s + 1 * kb_bytes, vl_kb);
                const vuint8m1_t v2 = __riscv_vle8_v_u8m1(s + 2 * kb_bytes, vl_kb);
                const vuint8m1_t v3 = __riscv_vle8_v_u8m1(s + 3 * kb_bytes, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + (b + 0) * packed_a_block_stride, v0, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + (b + 1) * packed_a_block_stride, v1, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + (b + 2) * packed_a_block_stride, v2, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + (b + 3) * packed_a_block_stride, v3, vl_kb);
            }
            for (; b < n_blks; ++b) {
                const vuint8m1_t v = __riscv_vle8_v_u8m1(src_row + b * kb_bytes, vl_kb);
                __riscv_vse8_v_u8m1(dst_row + b * packed_a_block_stride, v, vl_kb);
            }
            return;
        }
        const auto * s_t = reinterpret_cast<const RawElem *>(src_row);
        for (int64_t b = 0; b < n_blks; ++b) {
            CopyVec<RawElem>(s_t + b * kb_i, reinterpret_cast<RawElem *>(dst_row + b * packed_a_block_stride), kb_i);
        }
    };

    auto pad_blocks_unit = [&](uint8_t * dst_row, int64_t n_blks) {
        if (single_reg_kb) {
            for (int64_t b = 0; b < n_blks; ++b) {
                __riscv_vse8_v_u8m1(dst_row + b * packed_a_block_stride, v_pad_kb, vl_kb);
            }
            return;
        }
        for (int64_t b = 0; b < n_blks; ++b) {
            FillVec<RawElem>(reinterpret_cast<RawElem *>(dst_row + b * packed_a_block_stride), kb_i, pad_val);
        }
    };

    for (int64_t mc = 0; mc < mc_count; ++mc) {
        const int64_t row_base   = mc * mb_i;
        const int64_t panel_rows = std::min<int64_t>(mb_i, m_count - row_base);
        const int64_t pos0       = m_start + row_base;
        const int64_t od_start   = pos0 / ohw;
        const int64_t rem0       = pos0 % ohw;
        const int64_t oh_start   = rem0 / ow;
        const int64_t ow_start   = rem0 % ow;
        const bool    same_od_oh = (ow_start + panel_rows <= ow);
        auto *        dst_mc     = dst_root + mc * packed_a_row_stride;

        for (int64_t ki = 0; ki < kc_chunk;) {
            const int64_t k_off     = ki * kb_i;
            const int64_t k_valid   = std::min<int64_t>(kb_i, k_count - k_off);
            const int64_t k_abs     = k_begin + k_off;
            const int64_t tap0      = k_abs / icg;
            const int64_t c0        = k_abs % icg;
            const bool    single_kb = !empty_in && k_valid == kb_i && (c0 + kb_i <= icg);

            if (single_kb) {
                const int64_t n_blks   = std::min<int64_t>(icg - c0, k_count - k_off) / kb_i;
                const int64_t kdi      = tap0 / khw;
                const int64_t rem_k    = tap0 % khw;
                const int64_t khi      = rem_k / kw;
                const int64_t kwi      = rem_k % kw;
                const int64_t dd_kd    = kdi * dd - pad_f;
                const int64_t dh_kh    = khi * dh - pad_t;
                const int64_t dw_kw    = kwi * dw - pad_l;
                const int64_t c_off    = c0 * static_cast<int64_t>(elem_bytes);
                auto *        dst_base = dst_mc + ki * packed_a_block_stride;

                const int64_t id0      = od_start * sd + dd_kd;
                const int64_t ih0      = oh_start * sh + dh_kh;
                const int64_t iw_first = ow_start * sw + dw_kw;
                const int64_t iw_last  = (ow_start + panel_rows - 1) * sw + dw_kw;

                if (same_od_oh && (kdi >= kd || id0 < 0 || id0 >= id || ih0 < 0 || ih0 >= ih)) {
                    for (int64_t b = 0; b < n_blks; ++b) {
                        auto * dst_blk = reinterpret_cast<RawElem *>(dst_base + b * packed_a_block_stride);
                        FillVec<RawElem>(dst_blk, mb_i * kb_i, pad_val);
                    }
                    ki += n_blks;
                    continue;
                }

                if (same_od_oh && single_reg_kb && kdi < kd && id0 >= 0 && id0 < id && ih0 >= 0 && ih0 < ih &&
                    iw_first >= 0 && iw_last < iw) {
                    const uint8_t * src_row0 =
                        im_bytes + id0 * id_stride + ih0 * ih_stride + iw_first * iw_stride + c_off;
                    const int64_t row_step = sw * iw_stride;
                    int64_t       b        = 0;
                    for (; b + 4 <= n_blks; b += 4) {
                        const uint8_t * s_r = src_row0 + b * kb_bytes;
                        uint8_t *       d0  = dst_base + (b + 0) * packed_a_block_stride;
                        uint8_t *       d1  = dst_base + (b + 1) * packed_a_block_stride;
                        uint8_t *       d2  = dst_base + (b + 2) * packed_a_block_stride;
                        uint8_t *       d3  = dst_base + (b + 3) * packed_a_block_stride;
                        for (int64_t r = 0; r < panel_rows; ++r) {
                            const vuint8m1_t v0 = __riscv_vle8_v_u8m1(s_r + 0 * kb_bytes, vl_kb);
                            const vuint8m1_t v1 = __riscv_vle8_v_u8m1(s_r + 1 * kb_bytes, vl_kb);
                            const vuint8m1_t v2 = __riscv_vle8_v_u8m1(s_r + 2 * kb_bytes, vl_kb);
                            const vuint8m1_t v3 = __riscv_vle8_v_u8m1(s_r + 3 * kb_bytes, vl_kb);
                            __riscv_vse8_v_u8m1(d0 + r * kb_bytes, v0, vl_kb);
                            __riscv_vse8_v_u8m1(d1 + r * kb_bytes, v1, vl_kb);
                            __riscv_vse8_v_u8m1(d2 + r * kb_bytes, v2, vl_kb);
                            __riscv_vse8_v_u8m1(d3 + r * kb_bytes, v3, vl_kb);
                            s_r += row_step;
                        }
                    }
                    for (; b < n_blks; ++b) {
                        const uint8_t * s_r = src_row0 + b * kb_bytes;
                        uint8_t *       d0  = dst_base + b * packed_a_block_stride;
                        for (int64_t r = 0; r < panel_rows; ++r) {
                            __riscv_vse8_v_u8m1(d0 + r * kb_bytes, __riscv_vle8_v_u8m1(s_r, vl_kb), vl_kb);
                            s_r += row_step;
                        }
                    }
                } else {
                    int64_t od_r = od_start;
                    int64_t oh_r = oh_start;
                    int64_t ow_r = ow_start;
                    for (int64_t r = 0; r < panel_rows; ++r) {
                        const int64_t id_i    = od_r * sd + dd_kd;
                        const int64_t ih_i    = oh_r * sh + dh_kh;
                        const int64_t iw_i    = ow_r * sw + dw_kw;
                        uint8_t *     dst_row = dst_base + r * kb_bytes;
                        if (kdi < kd && id_i >= 0 && id_i < id && ih_i >= 0 && ih_i < ih && iw_i >= 0 && iw_i < iw) {
                            copy_blocks_unit(im_bytes + id_i * id_stride + ih_i * ih_stride + iw_i * iw_stride + c_off,
                                             dst_row, n_blks);
                        } else {
                            pad_blocks_unit(dst_row, n_blks);
                        }
                        if (++ow_r == ow) {
                            ow_r = 0;
                            if (++oh_r == oh) {
                                oh_r = 0;
                                ++od_r;
                            }
                        }
                    }
                }
                if (panel_rows < mb_i) {
                    for (int64_t b = 0; b < n_blks; ++b) {
                        auto * dst_blk = reinterpret_cast<RawElem *>(dst_base + b * packed_a_block_stride);
                        FillVec<RawElem>(dst_blk + panel_rows * kb_i, (mb_i - panel_rows) * kb_i, pad_val);
                    }
                }
                ki += n_blks;
            } else {
                auto * dst_blk = reinterpret_cast<RawElem *>(dst_mc + ki * packed_a_block_stride);
                if (empty_in) {
                    FillVec<RawElem>(dst_blk, mb_i * kb_i, pad_val);
                    ++ki;
                    continue;
                }
                int64_t kk_done = 0;
                while (kk_done < k_valid) {
                    const int64_t k_cur = k_abs + kk_done;
                    const int64_t tap   = k_cur / icg;
                    const int64_t c     = k_cur % icg;
                    const int64_t run   = std::min<int64_t>(k_valid - kk_done, icg - c);
                    const int64_t kdi   = tap / khw;
                    const int64_t rem_k = tap % khw;
                    const int64_t khi   = rem_k / kw;
                    const int64_t kwi   = rem_k % kw;
                    const int64_t dd_kd = kdi * dd - pad_f;
                    const int64_t dh_kh = khi * dh - pad_t;
                    const int64_t dw_kw = kwi * dw - pad_l;
                    const int64_t c_off = c * static_cast<int64_t>(elem_bytes);

                    int64_t od_r = od_start;
                    int64_t oh_r = oh_start;
                    int64_t ow_r = ow_start;
                    for (int64_t r = 0; r < panel_rows; ++r) {
                        const int64_t id_i = od_r * sd + dd_kd;
                        const int64_t ih_i = oh_r * sh + dh_kh;
                        const int64_t iw_i = ow_r * sw + dw_kw;
                        RawElem *     out  = dst_blk + r * kb_i + kk_done;
                        if (kdi < kd && id_i >= 0 && id_i < id && ih_i >= 0 && ih_i < ih && iw_i >= 0 && iw_i < iw) {
                            CopyVec<RawElem>(
                                reinterpret_cast<const RawElem *>(im_bytes + id_i * id_stride + ih_i * ih_stride +
                                                                  iw_i * iw_stride + c_off),
                                out, run);
                        } else {
                            FillVec<RawElem>(out, run, pad_val);
                        }
                        if (++ow_r == ow) {
                            ow_r = 0;
                            if (++oh_r == oh) {
                                oh_r = 0;
                                ++od_r;
                            }
                        }
                    }
                    kk_done += run;
                }
                if (k_valid < kb_i) {
                    for (int64_t r = 0; r < panel_rows; ++r) {
                        FillVec<RawElem>(dst_blk + r * kb_i + k_valid, kb_i - k_valid, pad_val);
                    }
                }
                if (panel_rows < mb_i) {
                    FillVec<RawElem>(dst_blk + panel_rows * kb_i, (mb_i - panel_rows) * kb_i, pad_val);
                }
                ++ki;
            }
        }
    }
}

#define INSTANTIATE_RVV_MMT4D_KCHUNK(T, MB, NB, KB)                                                                  \
    template void spe_mmt4d_kchunk_acc<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D_T<NB, KB>>,       \
                                       PackedPtr<float, Tile2D<MB, NB>>>(                                            \
        ConstPackedPtr<T, Tile2D<MB, KB>>, std::array<int64_t, 2>, ConstPackedPtr<T, Tile2D_T<NB, KB>>,              \
        std::array<int64_t, 2>, PackedPtr<float, Tile2D<MB, NB>>, std::array<int64_t, 2>, int64_t, int64_t, int64_t, \
        bool);

INSTANTIATE_RVV_MMT4D_KCHUNK(float, 4, 16, 8)
INSTANTIATE_RVV_MMT4D_KCHUNK(float, 8, 16, 8)
INSTANTIATE_RVV_MMT4D_KCHUNK(float, 8, 32, 8)
INSTANTIATE_RVV_MMT4D_KCHUNK(_spe_fp16_, 4, 16, 8)
INSTANTIATE_RVV_MMT4D_KCHUNK(_spe_fp16_, 8, 16, 8)
#undef INSTANTIATE_RVV_MMT4D_KCHUNK

#define INSTANTIATE_RVV_FINALIZE(OUT_T, MB, NB, EP)                                                         \
    template void                                                                                           \
    spe_dense_epilogue_finalize<ConstPackedPtr<float, Tile2D<MB, NB>>, PackedPtr<OUT_T, Tile2D<1, 1>>, EP>( \
        ConstPackedPtr<float, Tile2D<MB, NB>>, std::array<int64_t, 2>, int64_t, int64_t,                    \
        ConstPackedPtr<OUT_T, Tile2D<1, 1>>, std::array<int64_t, 2>, PackedPtr<OUT_T, Tile2D<1, 1>>,        \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, const void *);

#define INSTANTIATE_RVV_FLOAT_FINALIZES(OUT_T, MB, NB)              \
    INSTANTIATE_RVV_FINALIZE(OUT_T, MB, NB, EPILOGUE_TYPE_NONE)     \
    INSTANTIATE_RVV_FINALIZE(OUT_T, MB, NB, EPILOGUE_TYPE_ADD_BIAS) \
    INSTANTIATE_RVV_FINALIZE(OUT_T, MB, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)

INSTANTIATE_RVV_FLOAT_FINALIZES(float, 4, 16)
INSTANTIATE_RVV_FLOAT_FINALIZES(float, 8, 16)
INSTANTIATE_RVV_FLOAT_FINALIZES(float, 8, 32)
INSTANTIATE_RVV_FLOAT_FINALIZES(_spe_fp16_, 4, 16)
INSTANTIATE_RVV_FLOAT_FINALIZES(_spe_fp16_, 8, 16)
#undef INSTANTIATE_RVV_FLOAT_FINALIZES
#undef INSTANTIATE_RVV_FINALIZE

#define INSTANTIATE_RVV_IM2COL_PACK_KSLICE(BYTES, MB, KB)                                                        \
    template void spe_im2col_pack_kslice_2d<ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>,          \
                                            PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>>(            \
        ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>, std::array<int64_t, 2>,                      \
        PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, int64_t, int64_t, int64_t, const void *);

INSTANTIATE_RVV_IM2COL_PACK_KSLICE(4, 4, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(4, 8, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(4, 16, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(2, 4, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(2, 8, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(2, 16, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(1, 8, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(1, 16, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(1, 16, 16)
#undef INSTANTIATE_RVV_IM2COL_PACK_KSLICE

#define INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(BYTES, MB, KB)                                                     \
    template void spe_im2col_pack_kslice_3d<ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>,          \
                                            PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>>(            \
        ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>, std::array<int64_t, 3>,                      \
        PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>, std::array<int64_t, 2>, std::array<int64_t, 3>, \
        std::array<int64_t, 3>, int64_t, int64_t, std::array<int64_t, 3>, std::array<int64_t, 3>,                \
        std::array<int64_t, 3>, std::array<int64_t, 3>, int64_t, int64_t, int64_t, const void *);

INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(4, 4, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(4, 8, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(4, 16, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(2, 4, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(2, 8, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(2, 16, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(1, 8, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(1, 16, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D(1, 16, 16)
#undef INSTANTIATE_RVV_IM2COL_PACK_KSLICE_3D

}  // namespace mlir::speir::spekernel_ext::rvv
