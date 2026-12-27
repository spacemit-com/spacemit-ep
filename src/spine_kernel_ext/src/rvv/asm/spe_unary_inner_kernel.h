// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// Migrated from spine-kernel RVV asm; retain its numerical algorithms.
#include "spe_kernel_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv::pointwise_detail {
using namespace mlir::speir::spekernel;

// float 16
SPINE_FORCE_INLINE void _spe_unary_f16f16_relu(const void * in, void * out, int64_t size) {
    const _spe_fp16_ minimum = (_spe_fp16_) 0.0;
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e16, m8, tu, mu     \n\t"
        "sll                    t1, t0, 1                   \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"
        "vfmax.vf               v16, v8, %[minimum]         \n\t"
        "vse16.v                v16, (%[DST])               \n\t"
        "add                    %[DST], %[DST], t1          \n\t"
        "add                    %[SRC], %[SRC], t1          \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [minimum] "f"(minimum)
        : "memory", "cc", "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_leakyrelu(const void * in,
                                                    void *       out,
                                                    int64_t      size,
                                                    _spe_fp16_   min,
                                                    _spe_fp16_   alpha) {
    __asm__ volatile(
        //
        "LOOP%=:                                            \n\t"
        "vsetvli                t0,   %[n], e16, m4, tu, mu \n\t"
        "sub                    %[n], %[n],  t0             \n\t"
        "slli                   t0,   t0,    1              \n\t"
        "vle16.v                v0,   (%[x])                \n\t"
        "add                    %[x], %[x],  t0             \n\t"
        "vfmax.vf               v4,   v0,    %[relu_min]    \n\t"
        "vfmin.vf               v8,   v0,    %[relu_min]    \n\t"
        "vfmul.vf               v8,   v8,    %[relu_alpha]  \n\t"
        "vfadd.vv               v0,   v4,    v8             \n\t"
        "vse16.v                v0,   (%[y])                \n\t"
        "add                    %[y], %[y],  t0             \n\t"
        "bnez                   %[n], LOOP%=                \n\t"
        : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
        : [relu_min] "f"(min), [relu_alpha] "f"(alpha)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_tanh(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t3, %[LEN]                  \n\t"
        "mv                     s1, %[SRC]                  \n\t"
        "mv                     s2, %[DST]                  \n\t"

        ".align 4                                           \n\t"
        "_TANH_LEN_LPST%=:                                    \n\t"

        "vsetvli                t0, t3, e16, m4, tu, mu     \n\t"

        "vle16.v                v8, (s1)                    \n\t"

        "vfwcvt.f.f.v           v0,v8                       \n\t"
        "vsetvli                t0, t3, e32, m8, tu, mu     \n\t"

        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"

        "vfmul.vv               v8, v0, v0                  \n\t"

        "vfmv.v.f               v16, %[alpha_13]            \n\t"
        "vfmv.v.f               v24, %[alpha_11]            \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_9]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_7]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_5]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_3]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_1]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmul.vv               v16, v16, v0                \n\t"  // p = v16

        "vfmv.v.f               v0, %[beta_6]               \n\t"
        "vfmv.v.f               v24, %[beta_4]              \n\t"
        "vfmadd.vv              v0, v8, v24                 \n\t"
        "vfmv.v.f               v24, %[beta_2]              \n\t"
        "vfmadd.vv              v0, v8, v24                 \n\t"
        "vfmv.v.f               v24, %[beta_0]              \n\t"
        "vfmadd.vv              v0, v8, v24                 \n\t"

        // Softmax in ep has a div routine which might be better
        "vfdiv.vv               v16, v16, v0                \n\t"  // v16=v16/v0

        "vsetvli                t0, t3, e16, m4, tu, mu     \n\t"
        "vfncvt.f.f.w           v0, v16                     \n\t"

        "vse16.v                v0, (s2)                    \n\t"

        "sub                    t3, t3, t0                  \n\t"
        "slli                   t0, t0, 1                   \n\t"
        "add                    s1, s1, t0                  \n\t"
        "add                    s2, s2, t0                  \n\t"
        "bgtz                   t3, _TANH_LEN_LPST%=          \n\t"

        "_TANH_LEN_LPND%=:                                    \n\t"

        :
        : [SRC] "r"(in), [DST] "r"(out), [LEN] "r"(size), [LowerRange] "f"((SpeTanhConstants_RVV.LowerRange)),
          [UpperRange] "f"((SpeTanhConstants_RVV.UpperRange)), [alpha_13] "f"((SpeTanhConstants_RVV.alpha_13)),
          [alpha_11] "f"((SpeTanhConstants_RVV.alpha_11)), [alpha_9] "f"((SpeTanhConstants_RVV.alpha_9)),
          [alpha_7] "f"((SpeTanhConstants_RVV.alpha_7)), [alpha_5] "f"((SpeTanhConstants_RVV.alpha_5)),
          [alpha_3] "f"((SpeTanhConstants_RVV.alpha_3)), [alpha_1] "f"((SpeTanhConstants_RVV.alpha_1)),
          [beta_6] "f"((SpeTanhConstants_RVV.beta_6)), [beta_4] "f"((SpeTanhConstants_RVV.beta_4)),
          [beta_2] "f"((SpeTanhConstants_RVV.beta_2)), [beta_0] "f"((SpeTanhConstants_RVV.beta_0))
        : "memory", "cc", "s1", "s2", "t0", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_sigmoid(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "vsetvli                t6,zero,e8, m4, tu, mu      \n\t"
        "LOOP%=:                                            \n\t"
        "vsetvli                t1, %[n], e16, m4, tu, mu   \n\t"

        "vle16.v                v8, (%[x])                  \n\t"
        "vfwcvt.f.f.v           v0,v8                       \n\t"
        "vsetvli                t1, %[n], e32, m8, tu, mu   \n\t"

        "add                    %[x], %[x], t6              \n\t"

        "vfabs.v                v8, v0                      \n\t"
        "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
        "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vsll.vi                v24, v16, 23                \n\t"
        "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
        "vfmacc.vf              v8, %[vln2_lo], v16         \n\t"
        "vfmul.vf               v16, v8, %[vc5]             \n\t"
        "vfadd.vf               v16, v16, %[vc4]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc3]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc2]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc1]            \n\t"
        "vfmul.vv               v8, v24, v8                 \n\t"
        "vfmacc.vv              v24, v8, v16                \n\t"
        "vfadd.vf               v16, v24, %[vone]           \n\t"
        "vfrec7.v               v16, v16                    \n\t"
        // Refine r = 1 / (1 + E), retaining E in v24.
        "vfrsub.vf              v8, v16, %[vone]             \n\t"
        "vfnmsac.vv             v8, v24, v16                 \n\t"
        "vfmacc.vv              v16, v8, v16                 \n\t"
        "vfrsub.vf              v8, v16, %[vone]             \n\t"
        "vfnmsac.vv             v8, v24, v16                 \n\t"
        "vfmacc.vv              v16, v8, v16                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vmfeq.vv               v0, v0, v8                  \n\t"
        "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
        "vsrl.vi                v8, v8, 31                  \n\t"
        "vmul.vv                v24, v24, v8                \n\t"
        "vfrsub.vf              v24, v24, %[vone], v0.t     \n\t"

        "vsetvli                t1, %[n], e16, m4, tu, mu   \n\t"
        "vfncvt.f.f.w           v0, v24                     \n\t"

        "vse16.v                v0, (%[y])                  \n\t"
        "add                    %[y], %[y], t6              \n\t"
        "sub                    %[n], %[n], t1              \n\t"
        "bnez                   %[n], LOOP%=                \n\t"

        : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
        : [vmagic_bias] "f"(SpeSigmoidConstants.vmagic_bias), [vminus_log2e] "f"(SpeSigmoidConstants.vminus_log2e),
          [vln2_hi] "f"(SpeSigmoidConstants.vln2_hi), [vln2_lo] "f"(SpeSigmoidConstants.vln2_lo),
          [vc1] "f"(SpeSigmoidConstants.vc1), [vc2] "f"(SpeSigmoidConstants.vc2), [vc3] "f"(SpeSigmoidConstants.vc3),
          [vc4] "f"(SpeSigmoidConstants.vc4), [vc5] "f"(SpeSigmoidConstants.vc5), [vone] "f"(SpeSigmoidConstants.vone),
          [vdenorm_cutoff] "f"(SpeSigmoidConstants.vdenorm_cutoff)
        : "memory", "cc", "t2", "t1", "t6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_clip(const void * in,
                                               void *       out,
                                               int64_t      size,
                                               _spe_fp16_   min,
                                               _spe_fp16_   max) {
    __asm__ volatile(
        //
        "mv                     t1, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t1, e16, m8, tu, mu     \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"

        "vfmax.vf               v16, v8, %[minimum]         \n\t"
        "vfmin.vf               v24, v16, %[maximum]        \n\t"

        "vse16.v                v24, (%[DST])               \n\t"
        "sh1add                 %[DST], t0, %[DST]          \n\t"
        "sh1add                 %[SRC], t0, %[SRC]          \n\t"
        "sub                    t1, t1, t0                  \n\t"
        "bnez                   t1, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [minimum] "f"(min), [maximum] "f"(max)
        : "memory", "cc", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_hardsigmoid(const void * in,
                                                      void *       out,
                                                      int64_t      size,
                                                      _spe_fp16_   alpha,
                                                      _spe_fp16_   beta,
                                                      _spe_fp16_   min,
                                                      _spe_fp16_   max) {
    __asm__ volatile(
        //
        "mv                     t0, %[size]                 \n\t"
        "mv                     s1, %[in]                   \n\t"
        "mv                     s2, %[out]                  \n\t"
        "LOOP_MAIN%=:                                       \n\t"
        "vsetvli                t1, t0, e16, m2, tu, mu     \n\t"
        "vle16.v                v4, (s1)                    \n\t"
        "vfwcvt.f.f.v           v0, v4                      \n\t"
        "vsetvli                t1, t0, e32, m4, tu, mu     \n\t"
        "vfmul.vf               v0, v0, %[alpha]            \n\t"
        "vfadd.vf               v0, v0, %[beta]             \n\t"
        "vfmin.vf               v0, v0, %[f_max]            \n\t"
        "vfmax.vf               v0, v0, %[f_min]            \n\t"
        "vsetvli                t1, t0, e16, m2, tu, mu     \n\t"
        "vfncvt.f.f.w           v4, v0                      \n\t"
        "vse16.v                v4, (s2)                    \n\t"
        "sub                    t0, t0, t1                  \n\t"
        "sh1add                 s1, t1, s1                  \n\t"
        "sh1add                 s2, t1, s2                  \n\t"
        "bnez                   t0, LOOP_MAIN%=             \n\t"

        :
        : [size] "r"(size), [in] "r"(in), [out] "r"(out), [alpha] "f"((float) alpha), [beta] "f"((float) beta),
          [f_max] "f"((float) max), [f_min] "f"((float) min)
        : "memory", "cc", "t0", "t1", "s1", "s2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_swish(const void * in, void * out, int64_t size, float alpha) {
    __asm__ volatile(
        //
        "vsetvli                t6, zero, e8, m2, tu, mu    \n\t"
        "LOOP%=:                                            \n\t"
        "vsetvli                t1, %[n], e16, m2, tu, mu   \n\t"
        "vle16.v                v0, (%[x])                  \n\t"
        "vfwcvt.f.f.v           v4, v0                      \n\t"
        "vsetvli                t1, %[n], e32, m4, tu, mu   \n\t"

        "add                    %[x], %[x], t6              \n\t"
        "vfmul.vf               v0, v4, %[alpha]            \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
        "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vsll.vi                v24, v16, 23                \n\t"
        "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
        "vfmacc.vf              v8, %[vln2_lo], v16         \n\t"
        "vfmul.vf               v16, v8, %[vc5]             \n\t"
        "vfadd.vf               v16, v16, %[vc4]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc3]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc2]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc1]            \n\t"
        "vfmul.vv               v8, v24, v8                 \n\t"
        "vfmacc.vv              v24, v8, v16                \n\t"
        "vfadd.vf               v16, v24, %[vone]           \n\t"
        "vfrec7.v               v16, v16                    \n\t"
        // Refine r = 1 / (1 + E), retaining E in v24.
        "vfrsub.vf              v8, v16, %[vone]             \n\t"
        "vfnmsac.vv             v8, v24, v16                 \n\t"
        "vfmacc.vv              v16, v8, v16                 \n\t"
        "vfrsub.vf              v8, v16, %[vone]             \n\t"
        "vfnmsac.vv             v8, v24, v16                 \n\t"
        "vfmacc.vv              v16, v8, v16                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vmfeq.vv               v0, v0, v8                  \n\t"
        "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
        "vsrl.vi                v8, v8, 31                  \n\t"
        "vmul.vv                v24, v24, v8                \n\t"
        "vfrsub.vf              v24, v24, %[vone], v0.t     \n\t"
        "vfmul.vv               v28, v24, v4                \n\t"

        "vfmax.vf               v28, v28, %[fp16min]        \n\t"
        "vfmin.vf               v28, v28, %[fp16max]        \n\t"

        "vsetvli                t1, %[n], e16, m2, tu, mu   \n\t"
        "vfncvt.f.f.w           v0, v28                     \n\t"
        "vse16.v                v0, (%[y])                  \n\t"
        "add                    %[y], %[y], t6              \n\t"

        "sub                    %[n], %[n], t1              \n\t"
        "bnez                   %[n], LOOP%=                \n\t"

        : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
        : [alpha] "f"(alpha), [vmagic_bias] "f"((SpeSigmoidConstants.vmagic_bias)),
          [vminus_log2e] "f"((SpeSigmoidConstants.vminus_log2e)), [vln2_hi] "f"((SpeSigmoidConstants.vln2_hi)),
          [vln2_lo] "f"((SpeSigmoidConstants.vln2_lo)), [vc1] "f"((SpeSigmoidConstants.vc1)),
          [vc2] "f"((SpeSigmoidConstants.vc2)), [vc3] "f"((SpeSigmoidConstants.vc3)),
          [vc4] "f"((SpeSigmoidConstants.vc4)), [vc5] "f"((SpeSigmoidConstants.vc5)),
          [vone] "f"((SpeSigmoidConstants.vone)), [vdenorm_cutoff] "f"((SpeSigmoidConstants.vdenorm_cutoff)),
          [fp16max] "f"(65504.0f), [fp16min] "f"(-65504.0f)
        : "memory", "cc", "t2", "t1", "t6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_quickgelu(const void * in, void * out, int64_t size) {
    constexpr float kQuickGeluAlpha = 1.702f;
    _spe_unary_f16f16_swish(in, out, size, kQuickGeluAlpha);
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_hardswish(const void * in,
                                                    void *       out,
                                                    int64_t      size,
                                                    float        alpha,
                                                    float        beta) {
    __asm__ volatile(
        //
        "mv                     t0, %[size]                 \n\t"
        "mv                     s1, %[in]                   \n\t"
        "mv                     s2, %[out]                  \n\t"
        "LOOP_MAIN%=:                                       \n\t"
        "vsetvli                t1, t0, e16, m2, tu, mu     \n\t"
        "vle16.v                v0, (s1)                    \n\t"
        "vfwcvt.f.f.v           v4, v0                      \n\t"
        "vsetvli                t1, t0, e32, m4, tu, mu     \n\t"
        "vfmul.vf               v0, v4, %[alpha]            \n\t"
        "vfadd.vf               v0, v0, %[beta]             \n\t"
        "vfmax.vf               v0, v0, %[f_min]            \n\t"
        "vfmin.vf               v0, v0, %[f_max]            \n\t"
        "vfmul.vv               v0, v4, v0                  \n\t"
        "vsetvli                t1, t0, e16, m2, tu, mu     \n\t"
        "vfncvt.f.f.w           v4, v0                      \n\t"
        "vse16.v                v4, (s2)                    \n\t"
        "sub                    t0, t0, t1                  \n\t"
        "sh1add                 s1, t1, s1                  \n\t"
        "sh1add                 s2, t1, s2                  \n\t"
        "bnez                   t0, LOOP_MAIN%=             \n\t"
        :
        : [size] "r"(size), [in] "r"(in), [out] "r"(out), [alpha] "f"(alpha), [beta] "f"(beta),
          [f_max] "f"((float) 1.0f), [f_min] "f"((float) 0.0f)
        : "memory", "cc", "t0", "t1", "s1", "s2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_elu(const void * in, void * out, int64_t size, float alpha) {
    const float   LowerRange      = -103.9720840454f;
    const float   UpperRange      = 88.7762626647950f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_0          = 0x1.694000p-10;
    const float   poly_1          = 0x1.125edcp-7;
    const float   poly_2          = 0x1.555b5ap-5;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);

    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"
        "vfwcvt.f.f.v           v0, v8                      \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"

        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_0]              \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_1]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_2]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_3]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfsub.vf               v24, v24, %[poly_56]        \n\t"
        "vfmul.vf               v24, v24, %[alpha]          \n\t"
        "vmv.v.x                v8, zero                    \n\t"
        "vfcvt.f.x.v            v16, v8                     \n\t"

        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vle16.v                v0, (%[SRC])                \n\t"
        "vfwcvt.f.f.v           v8, v0                      \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"

        "vmflt.vv               v0, v8, v16                 \n\t"
        "vmerge.vvm             v16, v8, v24, v0            \n\t"

        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vfncvt.f.f.w           v0, v16                     \n\t"
        "vse16.v                v0, (%[DST])                \n\t"
        "sh1add                 %[DST], t0, %[DST]          \n\t"
        "sh1add                 %[SRC], t0, %[SRC]          \n\t"

        "sub                    t2, t2, t0                  \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_0] "f"(poly_0),
          [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3), [poly_4] "f"(poly_4),
          [poly_56] "f"(poly_56), [alpha] "f"(alpha)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_selu(const void * in, void * out, int64_t size, float alpha, float gamma) {
    const float   LowerRange      = -103.9720840454f;
    const float   UpperRange      = 88.7762626647950f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_0          = 0x1.694000p-10;
    const float   poly_1          = 0x1.125edcp-7;
    const float   poly_2          = 0x1.555b5ap-5;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const float   alpha_gamma     = alpha * gamma;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);

    // SELU is gamma-scaled ELU; keep the branch mask based on the original input.
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"
        "vfwcvt.f.f.v           v0, v8                      \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"

        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_0]              \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_1]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_2]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_3]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfsub.vf               v24, v24, %[poly_56]        \n\t"
        "vfmul.vf               v24, v24, %[alpha_gamma]    \n\t"
        "vmv.v.x                v8, zero                    \n\t"
        "vfcvt.f.x.v            v16, v8                     \n\t"

        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vle16.v                v0, (%[SRC])                \n\t"
        "vfwcvt.f.f.v           v8, v0                      \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"

        "vmflt.vv               v0, v8, v16                 \n\t"
        "vfmul.vf               v8, v8, %[gamma]            \n\t"
        "vmerge.vvm             v16, v8, v24, v0            \n\t"

        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vfncvt.f.f.w           v0, v16                     \n\t"
        "vse16.v                v0, (%[DST])                \n\t"
        "sh1add                 %[DST], t0, %[DST]          \n\t"
        "sh1add                 %[SRC], t0, %[SRC]          \n\t"

        "sub                    t2, t2, t0                  \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_0] "f"(poly_0),
          [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3), [poly_4] "f"(poly_4),
          [poly_56] "f"(poly_56), [alpha_gamma] "f"(alpha_gamma), [gamma] "f"(gamma)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_gelutanh(const void * in, void * out, int64_t size) {
    const float output_min      = -256.0f;
    const float output_max      = 256.0f;
    const float alpha_13        = (float) (SpeGeluTanhConstants.alpha_13);
    const float alpha_11        = (float) (SpeGeluTanhConstants.alpha_11);
    const float alpha_9         = (float) (SpeGeluTanhConstants.alpha_9);
    const float alpha_7         = (float) (SpeGeluTanhConstants.alpha_7);
    const float alpha_5         = (float) (SpeGeluTanhConstants.alpha_5);
    const float alpha_3         = (float) (SpeGeluTanhConstants.alpha_3);
    const float alpha_1         = (float) (SpeGeluTanhConstants.alpha_1);
    const float beta_6          = (float) (SpeGeluTanhConstants.beta_6);
    const float beta_4          = (float) (SpeGeluTanhConstants.beta_4);
    const float beta_2          = (float) (SpeGeluTanhConstants.beta_2);
    const float beta_0          = (float) (SpeGeluTanhConstants.beta_0);
    const float GELU_COEF_A     = (float) (SpeGeluTanhConstants.GELU_COEF_A);
    const float GELU_QUICK_COEF = (float) (SpeGeluTanhConstants.GELU_QUICK_COEF);
    const float SQRT_2_OVER_PI  = (float) (SpeGeluTanhConstants.SQRT_2_OVER_PI);

    __asm__ volatile(
        //
        "vsetvli                t1, zero, e32, m2, tu, mu   \n\t"
        "mv                     t0, %[size]                 \n\t"
        "mv                     s1, %[in]                   \n\t"
        "mv                     s2, %[out]                  \n\t"
        "vfmv.v.f               v12, %[alpha_11]            \n\t"
        "vfmv.v.f               v14, %[alpha_9]             \n\t"
        "vfmv.v.f               v16, %[alpha_7]             \n\t"
        "vfmv.v.f               v18, %[alpha_5]             \n\t"
        "vfmv.v.f               v20, %[alpha_3]             \n\t"
        "vfmv.v.f               v22, %[alpha_1]             \n\t"

        "vfmv.v.f               v24, %[beta_4]              \n\t"
        "vfmv.v.f               v26, %[beta_2]              \n\t"
        "vfmv.v.f               v28, %[beta_0]              \n\t"
        "LOOP_MAIN%=:                                       \n\t"
        "vsetvli                t1, t0, e16, m1, tu, mu     \n\t"
        "vle16.v                v30, (s1)                   \n\t"
        "vfwcvt.f.f.v           v0, v30                     \n\t"
        "vsetvli                t1, t0, e32, m2, tu, mu     \n\t"
        "vfmul.vv               v2, v0, v0                  \n\t"  // src_tmp
        "vfmul.vf               v2, v2, %[GELU_COEF_A]      \n\t"
        "vfadd.vf               v2, v2, %[one]              \n\t"
        "vfmul.vv               v2, v2, v0                  \n\t"
        "vfmul.vf               v2, v2, %[SQRT_2_OVER_PI]   \n\t"
        "vfmax.vf               v2, v2, %[f_min]            \n\t"
        "vfmin.vf               v2, v2, %[f_max]            \n\t"

        "vfmul.vv               v4, v2, v2                  \n\t"  // square_src:
                                                                   // v4
        "vmv.v.v                v6, v4                      \n\t"  // p;
        "vfmadd.vf              v6, %[alpha_13],  v12       \n\t"
        "vfmadd.vv              v6, v4,  v14                \n\t"
        "vfmadd.vv              v6, v4,  v16                \n\t"
        "vfmadd.vv              v6, v4,  v18                \n\t"
        "vfmadd.vv              v6, v4,  v20                \n\t"
        "vfmadd.vv              v6, v4,  v22                \n\t"

        "vfmul.vv               v6, v6, v2                  \n\t"  // q

        "vmv.v.v                v8, v4                      \n\t"
        "vfmadd.vf              v8, %[beta_6],  v24         \n\t"
        "vfmadd.vv              v8, v4,  v26                \n\t"
        "vfmadd.vv              v8, v4,  v28                \n\t"

        "vfdiv.vv               v10, v6, v8                 \n\t"  // result
        "vfadd.vf               v10, v10, %[one]            \n\t"
        "vfmul.vv               v10, v10, v0                \n\t"
        "vfmul.vf               v10, v10, %[zero_point_five]\n\t"
        "vfmax.vf               v10, v10, %[o_min]          \n\t"
        "vfmin.vf               v10, v10, %[o_max]          \n\t"

        "vsetvli                t1, t0, e16, m1, tu, mu     \n\t"
        "vfncvt.f.f.w           v30, v10                    \n\t"
        "vse16.v                v30, (s2)                   \n\t"
        "sub                    t0, t0, t1                  \n\t"
        "sh1add                 s1, t1, s1                  \n\t"
        "sh1add                 s2, t1, s2                  \n\t"
        "bnez                   t0, LOOP_MAIN%=             \n\t"

        :
        : [size] "r"(size), [in] "r"(in), [out] "r"(out), [GELU_COEF_A] "f"(GELU_COEF_A), [one] "f"((float) 1.0f),
          [SQRT_2_OVER_PI] "f"(SQRT_2_OVER_PI), [f_min] "f"((float) -9.0f), [f_max] "f"((float) 9.0f),
          [alpha_11] "f"(alpha_11), [alpha_9] "f"(alpha_9), [alpha_7] "f"(alpha_7), [alpha_5] "f"(alpha_5),
          [alpha_3] "f"(alpha_3), [alpha_1] "f"(alpha_1), [beta_4] "f"(beta_4), [beta_2] "f"(beta_2),
          [beta_0] "f"(beta_0), [alpha_13] "f"(alpha_13), [beta_6] "f"(beta_6), [zero_point_five] "f"((float) 0.5f),
          [o_min] "f"(output_min), [o_max] "f"(output_max)
        : "memory", "cc", "t0", "t1", "s1", "s2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

// For a = |x|, Q(a) = erfc(a / sqrt(2)) / 2. Evaluate the small positive
// tail directly, avoiding cancellation in 1 + erf(x / sqrt(2)) for x < 0.
// Both input types share the same FP32 approximation.
SPINE_FORCE_INLINE vfloat32m4_t GeluErfF32(vfloat32m4_t x, size_t vl) {
    // Limit a before squaring to keep range reduction safe for any input.
    auto       a   = __riscv_vfmin_vf_f32m4(__riscv_vfabs_v_f32m4(x, vl), 13.5f, vl);
    auto       d   = __riscv_vfadd_vf_f32m4(a, 2.5f, vl);
    // Two Newton steps refine the 7-bit reciprocal to FP32 accuracy.
    auto       inv = __riscv_vfrec7_v_f32m4(d, vl);
    const auto one = __riscv_vfmv_v_f_f32m4(1.0f, vl);
    for (int step = 0; step < 2; ++step) {
        auto error = __riscv_vfnmsac_vv_f32m4(one, d, inv, vl);
        inv        = __riscv_vfmacc_vv_f32m4(inv, inv, error, vl);
    }

    // Degree-9 Chebyshev interpolant of (a + 2.5) * erfcx(a/sqrt(2)) / 2
    // on t = (a - 2.5)/(a + 2.5) in [-1, 11/16], in the power basis.
    auto t     = __riscv_vfmul_vv_f32m4(__riscv_vfsub_vf_f32m4(a, 2.5f, vl), inv, vl);
    auto p     = __riscv_vfmv_v_f_f32m4(0.7066566606f, vl);
    p          = __riscv_vfmacc_vf_f32m4(p, -0.4336919965f, t, vl);
    // Accumulating successive powers with vector-scalar FMAs avoids
    // materializing a vector register group for each coefficient.
    auto power = t;
    for (float c : { 0.1319869307f, 0.009235658617f, -0.01638569205f, -0.001599918495f, 0.002522282649f,
                     0.0006825439112f, -0.0003098273434f, -0.0001559488953f }) {
        power = __riscv_vfmul_vv_f32m4(power, t, vl);
        p     = __riscv_vfmacc_vf_f32m4(p, c, power, vl);
    }
    p = __riscv_vfmul_vv_f32m4(p, inv, vl);

    // Keep GCC from interleaving the two polynomials and spilling m4
    // groups to the stack. This register constraint emits no instructions.
    asm volatile("" : "+vr"(a), "+vr"(p), "+vr"(x));

    // Reuse the erf exponential on the reduced argument r = -a*a/2 - n*ln(2).
    // Exp_C rounds the base-2 exponent and leaves n in the low mantissa
    // bits. Clamp n at -127 so the scale becomes zero instead of wrapping.
    const auto & k      = SpeErfConstants_RVV;
    auto         z      = __riscv_vfmul_vf_f32m4(__riscv_vfmul_vv_f32m4(a, a, vl), -0.5f, vl);
    auto         biased = __riscv_vfmacc_vf_f32m4(__riscv_vfmv_v_f_f32m4(k.Exp_C, vl), k.Exp_Log2Reciprocal, z, vl);
    biased              = __riscv_vfmax_vf_f32m4(biased, k.Exp_C - 127.f, vl);
    auto n              = __riscv_vfsub_vf_f32m4(biased, k.Exp_C, vl);
    auto r              = __riscv_vfmacc_vf_f32m4(z, k.Exp_log2_hi, n, vl);
    r                   = __riscv_vfmacc_vf_f32m4(r, k.Exp_log2_lo, n, vl);
    auto bits           = __riscv_vadd_vx_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(biased), k.Exp_X7F, vl);
    auto scale          = __riscv_vreinterpret_v_i32m4_f32m4(__riscv_vsll_vx_i32m4(bits, 23, vl));
    auto y              = __riscv_vfadd_vf_f32m4(r, 1.0f, vl);
    power               = r;
    for (float c : { k.Exp_P4, k.Exp_P3, k.Exp_P2, k.Exp_P1, k.Exp_P0 }) {
        power = __riscv_vfmul_vv_f32m4(power, r, vl);
        y     = __riscv_vfmacc_vf_f32m4(y, c, power, vl);
    }
    auto q        = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(p, y, vl), scale, vl);
    auto positive = __riscv_vmfgt_vf_f32m4_b8(x, 0.f, vl);
    q             = __riscv_vfrsub_vf_f32m4_mu(positive, q, q, 1.f, vl);
    return __riscv_vfmul_vv_f32m4(x, q, vl);
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_geluerf(const void * in, void * out, int64_t size) {
    auto * src = static_cast<const _Float16 *>(in);
    auto * dst = static_cast<_Float16 *>(out);
    for (size_t vl; size > 0; size -= vl, src += vl, dst += vl) {
        vl     = __riscv_vsetvl_e16m2(size);
        auto x = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(src, vl), vl);
        __riscv_vse16_v_f16m2(dst, __riscv_vfncvt_f_f_w_f16m2(GeluErfF32(x, vl), vl), vl);
    }
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_exp_hp(const void * in, void * out, int64_t size) {
    const float   LowerRange      = -16.6355323334f;  //=ln(fp_16_min)
    const float   UpperRange      = 11.0898664885f;   //=ln(fp_16_max)
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_0          = 0x1.694000p-10;
    const float   poly_1          = 0x1.125edcp-7;
    const float   poly_2          = 0x1.555b5ap-5;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"

        "vfwcvt.f.f.v           v0, v8                      \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"

        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_0]              \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_1]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_2]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_3]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"

        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vfncvt.f.f.w           v0, v24                     \n\t"

        "vse16.v                v0, (%[DST])                \n\t"
        "sh1add                 %[DST], t0, %[DST]          \n\t"
        "sh1add                 %[SRC], t0, %[SRC]          \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_0] "f"(poly_0),
          [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3), [poly_4] "f"(poly_4), [poly_56] "f"(poly_56)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_exp_lp(const void * in, void * out, int64_t size) {
    const float   LowerRange      = -16.6355323334f;  //=ln(fp_16_min)
    const float   UpperRange      = 11.0898664885f;   //=ln(fp_16_max)
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"

        "vfwcvt.f.f.v           v0, v8                      \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"

        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_3]              \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"

        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vfncvt.f.f.w           v0, v24                     \n\t"

        "vse16.v                v0, (%[DST])                \n\t"
        "sh1add                 %[DST], t0, %[DST]          \n\t"
        "sh1add                 %[SRC], t0, %[SRC]          \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_3] "f"(poly_3),
          [poly_4] "f"(poly_4), [poly_56] "f"(poly_56)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_sqrt(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t1, t2, e16, m4, tu, mu     \n\t"
        "sub                    t2, t2, t1                  \n\t"
        "vle16.v                v4, (%[SRC])                \n\t"
        "vfsqrt.v               v4, v4                      \n\t"
        "vse16.v                v4, (%[DST])                \n\t"
        "sh1add                 %[DST], t1, %[DST]          \n\t"
        "sh1add                 %[SRC], t1, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size)
        : "memory", "cc", "t2", "ft0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_reciprocal(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"
        "vfwcvt.f.f.v           v0, v8                      \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"

        /* better estimate of (1 / v28) Start*/
        "vfrec7.v               v8, v0                      \n\t"  // v8 = 1
                                                                   // / v0
        "li                     t1, 0x40000000              \n\t"
        "vmv.v.x                v16, t1                     \n\t"  // Splat 2.0
        "vfnmsac.vv             v16, v0, v8                 \n\t"  // 2.0 -
                                                                   // v2 *
                                                                   // est(1/v2)
        "vfmul.vv               v8, v8, v16                 \n\t"  // Better
                                                                   // estimate
                                                                   // of 1/v2
        "vmv.v.x                v16, t1                     \n\t"  // Splat 2.0
        "vfnmsac.vv             v16, v0, v8                 \n\t"  // 2.0 -
                                                                   // v2 *
                                                                   // est(1/v2)
        "vfmul.vv               v8, v8, v16                 \n\t"  // Better
                                                                   // estimate
                                                                   // of 1/v2
        /* better estimate of (1 / v28) End*/
        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vfncvt.f.f.w           v0, v8                      \n\t"  // Convert
                                                                   // back to
                                                                   // fp16

        "vse16.v                v0, (%[DST])                \n\t"
        "sh1add                 %[DST], t0, %[DST]          \n\t"
        "sh1add                 %[SRC], t0, %[SRC]          \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size)
        : "memory", "cc", "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_rsqrt(const void * in, void * out, int64_t size) {
    const int        lns_inv_inf = 0xef800000;
    const _spe_fp16_ lns_nan     = NAN;
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "fmv.w.x                ft0, zero                   \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t1, t2, e16, m8, tu, mu     \n\t"
        "sub                    t2, t2, t1                  \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"
        "vmfne.vf               v0, v8, ft0                 \n\t"
        "vfrsqrt7.v             v16, v8, v0.t               \n\t"
        "vmfeq.vf               v0, v8, ft0                 \n\t"
        "vfmerge.vfm            v16, v16, %[lns_nan], v0    \n\t"
        "vse16.v                v16, (%[DST])               \n\t"
        "sh1add                 %[DST], t1, %[DST]          \n\t"
        "sh1add                 %[SRC], t1, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [lns_nan] "f"(lns_nan)
        : "memory", "cc", "ft0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_abs(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t1, t2, e16, m8, tu, mu     \n\t"
        "sub                    t2, t2, t1                  \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"
        "vfsgnjx.vv             v16, v8, v8                 \n\t"
        "vse16.v                v16, (%[DST])               \n\t"
        "sh1add                 %[DST], t1, %[DST]          \n\t"
        "sh1add                 %[SRC], t1, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size)
        : "memory", "cc", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_neg(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t1, t2, e16, m8, tu, mu     \n\t"
        "sub                    t2, t2, t1                  \n\t"
        "vle16.v                v8, (%[SRC])                \n\t"
        "vfsgnjn.vv             v16, v8, v8                 \n\t"
        "vse16.v                v16, (%[DST])               \n\t"
        "sh1add                 %[DST], t1, %[DST]          \n\t"
        "sh1add                 %[SRC], t1, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size)
        : "memory", "cc", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_log(const void * in, void * out, int64_t size) {
    const float SQRTHF = 0.707106781186547524f;
    const float log_p0 = 7.0376836292E-2f;
    const float log_p1 = -1.1514610310E-1f;
    const float log_p2 = 1.1676998740E-1f;
    const float log_p3 = -1.2420140846E-1f;
    const float log_p4 = 1.4249322787E-1f;
    const float log_p5 = -1.6668057665E-1f;
    const float log_p6 = 2.0000714765E-1f;
    const float log_p7 = -2.4999993993E-1f;
    const float log_p8 = 3.3333331174E-1f;
    const float log_q1 = -2.12194440e-4f;
    const float log_q2 = 0.693359375f;

    const uint32_t log_0x7f      = 0x7f;
    const int32_t  min_norm_pos  = 0x00800000;
    const int32_t  inv_mant_mask = ~0xff800000;
    const int32_t  lns_inv_inf   = 0xff800000;
    const int32_t  lns_nan       = 0x7fffffff;

    __asm__ volatile(
        "LOOP_K%=:                                          \n\t"
        "vsetvli            t0, %[N], e16, m2               \n\t"
        "vle16.v            v4, (%[SRC])                    \n\t"
        "vfwcvt.f.f.v       v0, v4                          \n\t"
        "sh1add             %[SRC], t0, %[SRC]              \n\t"
        "sub                %[N], %[N], t0                  \n\t"
        "vsetvli            t1, t0, e32, m4                 \n\t"
        "vmv.v.v            v4, v0                          \n\t"
        "vmv.v.x            v8, %[min_norm_pos]             \n\t"
        "vfmv.v.f           v16, %[fhalf]                   \n\t"
        "vfmax.vv           v8, v4, v8                      \n\t"
        "vsrl.vi            v12, v8, 23                     \n\t"
        "vand.vx            v8, v8, %[inv_mant_mask]        \n\t"
        "vor.vv             v8, v8, v16                     \n\t"
        "vsub.vx            v12, v12, %[log_0x7f]           \n\t"
        "vfcvt.f.x.v        v12, v12                        \n\t"
        "vmflt.vf           v0, v8, %[SQRTHF]               \n\t"
        "vfadd.vf           v12, v12, %[fone]               \n\t"
        "vfadd.vv           v8, v8, v8, v0.t                \n\t"
        "vfsub.vf           v8, v8, %[fone]                 \n\t"
        "vfsub.vf           v12, v12, %[fone], v0.t         \n\t"
        "vfmul.vv           v20, v8, v8                     \n\t"
        "vfmv.v.f           v28, %[log_p0]                  \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfadd.vf           v24, v24, %[log_p1]             \n\t"
        "vfmul.vv           v28, v24, v8                    \n\t"
        "vfadd.vf           v28, v28, %[log_p2]             \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfadd.vf           v24, v24, %[log_p3]             \n\t"
        "vfmul.vv           v28, v24, v8                    \n\t"
        "vfadd.vf           v28, v28, %[log_p4]             \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfadd.vf           v24, v24, %[log_p5]             \n\t"
        "vfmul.vv           v28, v24, v8                    \n\t"
        "vfadd.vf           v28, v28, %[log_p6]             \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfadd.vf           v24, v24, %[log_p7]             \n\t"
        "vfmul.vv           v28, v24, v8                    \n\t"
        "vfadd.vf           v28, v28, %[log_p8]             \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfmul.vv           v28, v24, v20                   \n\t"
        "vfmacc.vf          v28, %[log_q1], v12             \n\t"
        "vfmul.vf           v24, v20, %[fhalf]              \n\t"
        "vfsub.vv           v28, v28, v24                   \n\t"
        "vfadd.vv           v28, v28, v8                    \n\t"
        "vfmacc.vf          v28, %[log_q2], v12             \n\t"
        "vmfeq.vf           v0, v4, %[fzero]                \n\t"
        "vmerge.vxm         v24, v28, %[lns_inv_inf], v0    \n\t"
        "vmflt.vf           v0, v4, %[fzero]                \n\t"
        "vmerge.vxm         v28, v24, %[lns_nan], v0        \n\t"
        "vsetvli            t1, t0, e16, m2                 \n\t"
        "vfncvt.f.f.w       v0, v28                         \n\t"
        "vse16.v            v0, (%[DST])                    \n\t"
        "sh1add             %[DST], t0, %[DST]              \n\t"
        "bnez               %[N], LOOP_K%=                  \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out), [N] "+&r"(size)
        : [SQRTHF] "f"(SQRTHF), [fhalf] "f"(0.5f), [fone] "f"(1.0f), [fzero] "f"(0.0f), [log_p0] "f"(log_p0),
          [log_p1] "f"(log_p1), [log_p2] "f"(log_p2), [log_p3] "f"(log_p3), [log_p4] "f"(log_p4), [log_p5] "f"(log_p5),
          [log_p6] "f"(log_p6), [log_p7] "f"(log_p7), [log_p8] "f"(log_p8), [log_q1] "f"(log_q1), [log_q2] "f"(log_q2),
          [log_0x7f] "r"(log_0x7f), [min_norm_pos] "r"(min_norm_pos), [inv_mant_mask] "r"(inv_mant_mask),
          [lns_inv_inf] "r"(lns_inv_inf), [lns_nan] "r"(lns_nan)
        : "memory", "cc", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_sin(const void * in, void * out, int64_t size) {
    const float sin_minus_dp1 = -0.78515625f;
    const float sin_minus_dp2 = -2.4187564849853515625e-4f;
    const float sin_minus_dp3 = -3.77489497744594108e-8f;

    const float sincof_p0 = -1.9515295891E-4f;
    const float sincof_p1 = 8.3321608736E-3f;
    const float sincof_p2 = -1.6666654611E-1f;

    const float coscof_p0   = 2.443315711809948E-005f;
    const float coscof_p1   = -1.388731625493765E-003f;
    const float coscof_p2   = 4.166664568298827E-002f;
    const float sin_4div_pi = 1.27323954473516f;

    const int32_t sin_sign_mask = 0x80000000;
    __asm__ volatile(
        "LOOP_K%=:                                      \n\t"
        "vsetvli      t0, %[N], e16, m2                 \n\t"
        "vle16.v      v4, (%[SRC])                      \n\t"
        "vfwcvt.f.f.v v0, v4                            \n\t"
        "sh1add       %[SRC], t0, %[SRC]                \n\t"
        "sub          %[N], %[N], t0                    \n\t"
        "vsetvli      t1, t0, e32, m4                   \n\t"
        "vand.vx      v4, v0, %[sin_sign_mask]          \n\t"
        "vfabs.v      v0, v0                            \n\t"
        "vfmul.vf     v8, v0, %[sin_4div_pi]            \n\t"
        "vfcvt.x.f.v  v12, v8                           \n\t"
        "vadd.vi      v12, v12, 1                       \n\t"
        "vand.vi      v12, v12, -2                      \n\t"
        "vfcvt.f.x.v  v8, v12                           \n\t"
        "vfmacc.vf    v0, %[sin_minus_dp1], v8          \n\t"
        "vfmacc.vf    v0, %[sin_minus_dp2], v8          \n\t"
        "vfmacc.vf    v0, %[sin_minus_dp3], v8          \n\t"
        "vfmul.vv     v20, v0, v0                       \n\t"
        "vfmv.v.f     v24, %[coscof_p0]                 \n\t"
        "vfmv.v.f     v28, %[sincof_p0]                 \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vand.vi      v16, v12, 4                       \n\t"
        "vfadd.vf     v24, v24, %[coscof_p1]            \n\t"
        "vfadd.vf     v28, v28, %[sincof_p1]            \n\t"
        "vsll.vi      v16, v16, 29                      \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vsrl.vi      v12, v12, 1                       \n\t"
        "vfadd.vf     v24, v24, %[coscof_p2]            \n\t"
        "vfadd.vf     v28, v28, %[sincof_p2]            \n\t"
        "vand.vi      v12, v12, 1                       \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vadd.vi      v12, v12, -1                      \n\t"
        "vfmadd.vv    v28, v0, v0                       \n\t"
        "vxor.vv      v4, v4, v16                       \n\t"
        "vfmacc.vf    v24, %[fhalf], v20                \n\t"
        "vfadd.vf     v24, v24, %[fone]                 \n\t"
        "vand.vv      v28, v28, v12                     \n\t"
        "vxor.vi      v12, v12, -1                      \n\t"
        "vand.vv      v24, v24, v12                     \n\t"
        "vfadd.vv     v28, v28, v24                     \n\t"
        "vxor.vv      v28, v28, v4                      \n\t"
        "vsetvli      t1, t0, e16, m2                   \n\t"
        "vfncvt.f.f.w v0, v28                           \n\t"
        "vse16.v      v0, (%[DST])                      \n\t"
        "sh1add       %[DST], t0, %[DST]                \n\t"
        "bnez         %[N], LOOP_K%=                    \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out), [N] "+&r"(size)
        : [sin_minus_dp1] "f"(sin_minus_dp1), [sin_minus_dp2] "f"(sin_minus_dp2), [sin_minus_dp3] "f"(sin_minus_dp3),
          [sincof_p0] "f"(sincof_p0), [sincof_p1] "f"(sincof_p1), [sincof_p2] "f"(sincof_p2),
          [coscof_p0] "f"(coscof_p0), [coscof_p1] "f"(coscof_p1), [coscof_p2] "f"(coscof_p2),
          [sin_4div_pi] "f"(sin_4div_pi), [sin_sign_mask] "r"(sin_sign_mask), [fhalf] "f"(-0.5f), [fone] "f"(1.0f)
        : "memory", "cc", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f16_cos(const void * in, void * out, int64_t size) {
    const float cos_minus_dp1 = -0.78515625f;
    const float cos_minus_dp2 = -2.4187564849853515625e-4f;
    const float cos_minus_dp3 = -3.77489497744594108e-8f;

    const float sincof_p0 = -1.9515295891E-4f;
    const float sincof_p1 = 8.3321608736E-3f;
    const float sincof_p2 = -1.6666654611E-1f;

    const float coscof_p0   = 2.443315711809948E-005f;
    const float coscof_p1   = -1.388731625493765E-003f;
    const float coscof_p2   = 4.166664568298827E-002f;
    const float cos_4div_pi = 1.27323954473516f;

    __asm__ volatile(
        "LOOP_K%=:                                      \n\t"
        "vsetvli      t0, %[N], e16, m2                 \n\t"
        "vle16.v      v4, (%[SRC])                      \n\t"
        "vfwcvt.f.f.v v0, v4                            \n\t"
        "sh1add       %[SRC], t0, %[SRC]                \n\t"
        "sub          %[N], %[N], t0                    \n\t"
        "vsetvli      t1, t0, e32, m4                   \n\t"
        "vfabs.v      v0, v0                            \n\t"
        "vfmul.vf     v8, v0, %[cos_4div_pi]            \n\t"
        "vfcvt.x.f.v  v12, v8                           \n\t"
        "vadd.vi      v12, v12, 1                       \n\t"
        "vand.vi      v12, v12, -2                      \n\t"
        "vfcvt.f.x.v  v8, v12                           \n\t"
        "vfmacc.vf    v0, %[cos_minus_dp1], v8          \n\t"
        "vfmacc.vf    v0, %[cos_minus_dp2], v8          \n\t"
        "vfmacc.vf    v0, %[cos_minus_dp3], v8          \n\t"
        "vfmul.vv     v20, v0, v0                       \n\t"
        "vfmv.v.f     v24, %[coscof_p0]                 \n\t"
        "vfmv.v.f     v28, %[sincof_p0]                 \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vadd.vi      v16, v12, -2                      \n\t"
        "vfadd.vf     v24, v24, %[coscof_p1]            \n\t"
        "vfadd.vf     v28, v28, %[sincof_p1]            \n\t"
        "vxor.vi      v16, v16, -1                      \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vand.vi      v16, v16, 4                       \n\t"
        "vfadd.vf     v24, v24, %[coscof_p2]            \n\t"
        "vfadd.vf     v28, v28, %[sincof_p2]            \n\t"
        "vsll.vi      v16, v16, 29                      \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vsrl.vi      v12, v12, 1                       \n\t"
        "vfmadd.vv    v28, v0, v0                       \n\t"
        "vfmacc.vf    v24, %[fhalf], v20                \n\t"
        "vand.vi      v12, v12, 1                       \n\t"
        "vfadd.vf     v24, v24, %[fone]                 \n\t"
        "vadd.vi      v12, v12, -1                      \n\t"
        "vand.vv      v24, v24, v12                     \n\t"
        "vxor.vi      v12, v12, -1                      \n\t"
        "vand.vv      v28, v28, v12                     \n\t"
        "vfadd.vv     v28, v28, v24                     \n\t"
        "vxor.vv      v28, v28, v16                     \n\t"
        "vsetvli      t1, t0, e16, m2                   \n\t"
        "vfncvt.f.f.w v0, v28                           \n\t"
        "vse16.v      v0, (%[DST])                      \n\t"
        "sh1add       %[DST], t0, %[DST]                \n\t"
        "bnez         %[N], LOOP_K%=                    \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out), [N] "+&r"(size)
        : [cos_minus_dp1] "f"(cos_minus_dp1), [cos_minus_dp2] "f"(cos_minus_dp2), [cos_minus_dp3] "f"(cos_minus_dp3),
          [sincof_p0] "f"(sincof_p0), [sincof_p1] "f"(sincof_p1), [sincof_p2] "f"(sincof_p2),
          [coscof_p0] "f"(coscof_p0), [coscof_p1] "f"(coscof_p1), [coscof_p2] "f"(coscof_p2),
          [cos_4div_pi] "f"(cos_4div_pi), [fhalf] "f"(-0.5f), [fone] "f"(1.0f)
        : "memory", "cc", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

// float

SPINE_FORCE_INLINE void _spe_unary_f32f32_relu(const void * in, void * out, int64_t size) {
    const float minimum = 0.0;
    __asm__ volatile(
        //
        "mv                 t2, %[N]                        \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli            t0, t2, e32, m8, tu, mu         \n\t"
        "sll                t1, t0, 2                       \n\t"
        "vle32.v            v8, (%[SRC])                    \n\t"
        "vfmax.vf           v16, v8, %[minimum]             \n\t"
        "vse32.v            v16, (%[DST])                   \n\t"
        "add                %[DST], %[DST], t1              \n\t"
        "add                %[SRC], %[SRC], t1              \n\t"
        "sub                t2, t2, t0                      \n\t"
        "bnez               t2, LOOP_N%=                    \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [minimum] "f"(minimum)
        : "memory", "cc", "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_leakyrelu(const void * in, void * out, int64_t size, float min, float alpha) {
    __asm__ volatile(
        //
        "LOOP%=:                                            \n\t"
        "vsetvli              t0,   %[n], e32, m4, tu, mu   \n\t"
        "sub                  %[n], %[n],  t0               \n\t"
        "slli                 t0,   t0,    2                \n\t"
        "vle32.v              v0,   (%[x])                  \n\t"
        "add                  %[x], %[x],  t0               \n\t"
        "vfmax.vf             v4,   v0,    %[relu_min]      \n\t"
        "vfmin.vf             v8,   v0,    %[relu_min]      \n\t"
        "vfmul.vf             v8,   v8,    %[relu_alpha]    \n\t"
        "vfadd.vv             v0,   v4,    v8               \n\t"
        "vse32.v              v0,   (%[y])                  \n\t"
        "add                  %[y], %[y],  t0               \n\t"
        "bnez                 %[n], LOOP%=                  \n\t"
        : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
        : [relu_min] "f"(min), [relu_alpha] "f"(alpha)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_tanh(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t3, %[LEN]                  \n\t"
        "mv                     s1, %[SRC]                  \n\t"
        "mv                     s2, %[DST]                  \n\t"

        ".align 4                                           \n\t"
        "_TANH_LEN_LPST%=:                                    \n\t"

        "vsetvli                t0, t3, e32, m8, tu, mu     \n\t"

        "vle32.v                v0, (s1)                    \n\t"

        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"

        "vfmul.vv               v8, v0, v0                  \n\t"

        "vfmv.v.f               v16, %[alpha_13]            \n\t"
        "vfmv.v.f               v24, %[alpha_11]            \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_9]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_7]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_5]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_3]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmv.v.f               v24, %[alpha_1]             \n\t"
        "vfmadd.vv              v16, v8, v24                \n\t"
        "vfmul.vv               v16, v16, v0                \n\t"  // p = v16

        "vfmv.v.f               v0, %[beta_6]               \n\t"
        "vfmv.v.f               v24, %[beta_4]              \n\t"
        "vfmadd.vv              v0, v8, v24                 \n\t"
        "vfmv.v.f               v24, %[beta_2]              \n\t"
        "vfmadd.vv              v0, v8, v24                 \n\t"
        "vfmv.v.f               v24, %[beta_0]              \n\t"
        "vfmadd.vv              v0, v8, v24                 \n\t"

        // Softmax in ep has a div routine which might be better
        "vfdiv.vv               v16, v16, v0                \n\t"  // v16=v16/v0

        "vse32.v                v16, (s2)                   \n\t"

        "sub                    t3, t3, t0                  \n\t"
        "slli                   t0, t0, 2                   \n\t"
        "add                    s1, s1, t0                  \n\t"
        "add                    s2, s2, t0                  \n\t"
        "bgtz                   t3, _TANH_LEN_LPST%=          \n\t"

        "_TANH_LEN_LPND%=:                                    \n\t"

        :
        : [SRC] "r"(in), [DST] "r"(out), [LEN] "r"(size), [LowerRange] "f"(SpeTanhConstants_RVV.LowerRange),
          [UpperRange] "f"(SpeTanhConstants_RVV.UpperRange), [alpha_13] "f"(SpeTanhConstants_RVV.alpha_13),
          [alpha_11] "f"(SpeTanhConstants_RVV.alpha_11), [alpha_9] "f"(SpeTanhConstants_RVV.alpha_9),
          [alpha_7] "f"(SpeTanhConstants_RVV.alpha_7), [alpha_5] "f"(SpeTanhConstants_RVV.alpha_5),
          [alpha_3] "f"(SpeTanhConstants_RVV.alpha_3), [alpha_1] "f"(SpeTanhConstants_RVV.alpha_1),
          [beta_6] "f"(SpeTanhConstants_RVV.beta_6), [beta_4] "f"(SpeTanhConstants_RVV.beta_4),
          [beta_2] "f"(SpeTanhConstants_RVV.beta_2), [beta_0] "f"(SpeTanhConstants_RVV.beta_0)
        : "memory", "cc", "s1", "s2", "t0", "t3", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_sigmoid(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "vsetvli                t6, zero, e8, m8, tu, mu    \n\t"
        "LOOP%=:                                            \n\t"
        "vsetvli                t1, %[n], e32, m8, tu, mu   \n\t"
        "vle32.v                v0, (%[x])                  \n\t"
        "add                    %[x], %[x], t6              \n\t"
        "sub                    %[n], %[n], t1              \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
        "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vsll.vi                v24, v16, 23                \n\t"
        "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
        "vfmacc.vf              v8, %[vln2_lo], v16         \n\t"
        "vfmul.vf               v16, v8, %[vc5]             \n\t"
        "vfadd.vf               v16, v16, %[vc4]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc3]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc2]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc1]            \n\t"
        "vfmul.vv               v8, v24, v8                 \n\t"
        "vfmacc.vv              v24, v8, v16                \n\t"
        "vfadd.vf               v16, v24, %[vone]           \n\t"
        "vfrec7.v               v16, v16                    \n\t"
        // Refine r = 1 / (1 + E), retaining E in v24.
        "vfrsub.vf              v8, v16, %[vone]             \n\t"
        "vfnmsac.vv             v8, v24, v16                 \n\t"
        "vfmacc.vv              v16, v8, v16                 \n\t"
        "vfrsub.vf              v8, v16, %[vone]             \n\t"
        "vfnmsac.vv             v8, v24, v16                 \n\t"
        "vfmacc.vv              v16, v8, v16                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vmfeq.vv               v0, v0, v8                  \n\t"
        "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
        "vsrl.vi                v8, v8, 31                  \n\t"
        "vmul.vv                v24, v24, v8                \n\t"
        "vfrsub.vf              v24, v24, %[vone], v0.t     \n\t"
        "vse32.v                v24, (%[y])                 \n\t"
        "add                    %[y], %[y], t6              \n\t"
        "bnez                   %[n], LOOP%=                \n\t"

        : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
        : [vmagic_bias] "f"(SpeSigmoidConstants.vmagic_bias), [vminus_log2e] "f"(SpeSigmoidConstants.vminus_log2e),
          [vln2_hi] "f"(SpeSigmoidConstants.vln2_hi), [vln2_lo] "f"(SpeSigmoidConstants.vln2_lo),
          [vc1] "f"(SpeSigmoidConstants.vc1), [vc2] "f"(SpeSigmoidConstants.vc2), [vc3] "f"(SpeSigmoidConstants.vc3),
          [vc4] "f"(SpeSigmoidConstants.vc4), [vc5] "f"(SpeSigmoidConstants.vc5), [vone] "f"(SpeSigmoidConstants.vone),
          [vdenorm_cutoff] "f"(SpeSigmoidConstants.vdenorm_cutoff)
        : "memory", "cc", "t2", "t1", "t6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_clip(void * in, void * out, int64_t size, float min, float max) {
    __asm__ volatile(
        //
        "mv                     t1, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t1, e32, m8, tu, mu     \n\t"
        "vle32.v                v8, (%[SRC])                \n\t"

        "vfmax.vf               v16, v8, %[minimum]         \n\t"
        "vfmin.vf               v24, v16, %[maximum]        \n\t"

        "vse32.v                v24, (%[DST])               \n\t"
        "sh2add                 %[DST], t0, %[DST]          \n\t"
        "sh2add                 %[SRC], t0, %[SRC]          \n\t"
        "sub                    t1, t1, t0                  \n\t"
        "bnez                   t1, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [minimum] "f"(min), [maximum] "f"(max)
        : "memory", "cc", "t0", "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_hardsigmoid(const float * in,
                                                      float *       out,
                                                      int64_t       size,
                                                      float         alpha,
                                                      float         beta) {
    const float temp_min = 0.0f;
    const float temp_max = 1.0f;
    for (size_t vl; size > 0; size -= vl, in += vl, out += vl) {
        vl                   = __riscv_vsetvl_e32m4(size);
        vfloat32m4_t vec_f32 = __riscv_vle32_v_f32m4(in, vl);
        vec_f32              = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(vec_f32, alpha, vl), beta, vl);
        vec_f32              = __riscv_vfmin_vf_f32m4(vec_f32, temp_max, vl);
        vec_f32              = __riscv_vfmax_vf_f32m4(vec_f32, temp_min, vl);
        __riscv_vse32_v_f32m4(out, vec_f32, vl);
    }
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_swish(const void * in, void * out, int64_t size, float alpha) {
    __asm__ volatile(
        //
        "vsetvli                t6, zero, e8, m4, tu, mu    \n\t"
        "LOOP%=:                                            \n\t"
        "vsetvli                t1, %[n], e32, m4, tu, mu   \n\t"
        "vle32.v                v4, (%[x])                  \n\t"
        "add                    %[x], %[x], t6              \n\t"
        "sub                    %[n], %[n], t1              \n\t"
        "vfmul.vf               v0, v4, %[alpha]            \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vfmul.vf               v16, v8, %[vminus_log2e]    \n\t"
        "vfadd.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vsll.vi                v24, v16, 23                \n\t"
        "vfsub.vf               v16, v16, %[vmagic_bias]    \n\t"
        "vfmacc.vf              v8, %[vln2_hi], v16         \n\t"
        "vfmacc.vf              v8, %[vln2_lo], v16         \n\t"
        "vfmul.vf               v16, v8, %[vc5]             \n\t"
        "vfadd.vf               v16, v16, %[vc4]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc3]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc2]            \n\t"
        "vfmul.vv               v16, v8, v16                \n\t"
        "vfadd.vf               v16, v16, %[vc1]            \n\t"
        "vfmul.vv               v8, v24, v8                 \n\t"
        "vfmacc.vv              v24, v8, v16                \n\t"
        "vfadd.vf               v16, v24, %[vone]           \n\t"
        "vfrec7.v               v16, v16                    \n\t"
        // Refine r = 1 / (1 + E), retaining E in v24.
        "vfrsub.vf              v8, v16, %[vone]             \n\t"
        "vfnmsac.vv             v8, v24, v16                 \n\t"
        "vfmacc.vv              v16, v8, v16                 \n\t"
        "vfrsub.vf              v8, v16, %[vone]             \n\t"
        "vfnmsac.vv             v8, v24, v16                 \n\t"
        "vfmacc.vv              v16, v8, v16                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfabs.v                v8, v0                      \n\t"
        "vmfeq.vv               v0, v0, v8                  \n\t"
        "vfsub.vf               v8, v8, %[vdenorm_cutoff]   \n\t"
        "vsrl.vi                v8, v8, 31                  \n\t"
        "vmul.vv                v24, v24, v8                \n\t"
        "vfrsub.vf              v24, v24, %[vone], v0.t     \n\t"
        "vfmul.vv               v28, v24, v4                \n\t"
        "vse32.v                v28, (%[y])                 \n\t"
        "add                    %[y], %[y], t6              \n\t"
        "bnez                   %[n], LOOP%=                \n\t"

        : [n] "+&r"(size), [x] "+&r"(in), [y] "+&r"(out)
        : [alpha] "f"(alpha), [vmagic_bias] "f"(SpeSigmoidConstants.vmagic_bias),
          [vminus_log2e] "f"(SpeSigmoidConstants.vminus_log2e), [vln2_hi] "f"(SpeSigmoidConstants.vln2_hi),
          [vln2_lo] "f"(SpeSigmoidConstants.vln2_lo), [vc1] "f"(SpeSigmoidConstants.vc1),
          [vc2] "f"(SpeSigmoidConstants.vc2), [vc3] "f"(SpeSigmoidConstants.vc3), [vc4] "f"(SpeSigmoidConstants.vc4),
          [vc5] "f"(SpeSigmoidConstants.vc5), [vone] "f"(SpeSigmoidConstants.vone),
          [vdenorm_cutoff] "f"(SpeSigmoidConstants.vdenorm_cutoff)
        : "memory", "cc", "t2", "t1", "t6", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_quickgelu(const void * in, void * out, int64_t size) {
    constexpr float kQuickGeluAlpha = 1.702f;
    _spe_unary_f32f32_swish(in, out, size, kQuickGeluAlpha);
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_hardswish(const float * in,
                                                    float *       out,
                                                    int64_t       size,
                                                    float         alpha,
                                                    float         beta) {
    for (size_t vl; size > 0; size -= vl, in += vl, out += vl) {
        vl                       = __riscv_vsetvl_e32m4(size);
        vfloat32m4_t vec_f32_src = __riscv_vle32_v_f32m4(in, vl);
        // hardsigmoid
        vfloat32m4_t vec_f32     = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vf_f32m4(vec_f32_src, alpha, vl), beta, vl);
        vec_f32                  = __riscv_vfmax_vf_f32m4(vec_f32, 0.0f, vl);
        vec_f32                  = __riscv_vfmin_vf_f32m4(vec_f32, 1.0f, vl);
        // hardswish(x) = x * hardsigmoid(x)
        vec_f32                  = __riscv_vfmul_vv_f32m4(vec_f32_src, vec_f32, vl);

        __riscv_vse32_v_f32m4(out, vec_f32, vl);
    }
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_elu(const void * in, void * out, int64_t size, float alpha) {
    const float   LowerRange      = -103.9720840454f;
    const float   UpperRange      = 88.7762626647950f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_0          = 0x1.694000p-10;
    const float   poly_1          = 0x1.125edcp-7;
    const float   poly_2          = 0x1.555b5ap-5;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);

    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
        "vle32.v                v0, (%[SRC])                \n\t"
        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_0]              \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_1]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_2]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_3]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfsub.vf               v24, v24, %[poly_56]        \n\t"
        "vfmul.vf               v24, v24, %[alpha]          \n\t"
        "vmv.v.x                v8, zero                    \n\t"
        "vfcvt.f.x.v            v16, v8                     \n\t"
        "vle32.v                v8, (%[SRC])                \n\t"
        "vmflt.vv               v0, v8, v16                 \n\t"
        "vmerge.vvm             v16, v8, v24, v0            \n\t"
        "vse32.v                v16, (%[DST])               \n\t"
        "sh2add                 %[DST], t0, %[DST]          \n\t"
        "sh2add                 %[SRC], t0, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_0] "f"(poly_0),
          [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3), [poly_4] "f"(poly_4),
          [poly_56] "f"(poly_56), [alpha] "f"(alpha)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_selu(const void * in, void * out, int64_t size, float alpha, float gamma) {
    const float   LowerRange      = -103.9720840454f;
    const float   UpperRange      = 88.7762626647950f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_0          = 0x1.694000p-10;
    const float   poly_1          = 0x1.125edcp-7;
    const float   poly_2          = 0x1.555b5ap-5;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const float   alpha_gamma     = alpha * gamma;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);

    // SELU is gamma-scaled ELU; keep the branch mask based on the original input.
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
        "vle32.v                v0, (%[SRC])                \n\t"
        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_0]              \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_1]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_2]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_3]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vfsub.vf               v24, v24, %[poly_56]        \n\t"
        "vfmul.vf               v24, v24, %[alpha_gamma]    \n\t"
        "vmv.v.x                v8, zero                    \n\t"
        "vfcvt.f.x.v            v16, v8                     \n\t"
        "vle32.v                v8, (%[SRC])                \n\t"
        "vmflt.vv               v0, v8, v16                 \n\t"
        "vfmul.vf               v8, v8, %[gamma]            \n\t"
        "vmerge.vvm             v16, v8, v24, v0            \n\t"
        "vse32.v                v16, (%[DST])               \n\t"
        "sh2add                 %[DST], t0, %[DST]          \n\t"
        "sh2add                 %[SRC], t0, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_0] "f"(poly_0),
          [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3), [poly_4] "f"(poly_4),
          [poly_56] "f"(poly_56), [alpha_gamma] "f"(alpha_gamma), [gamma] "f"(gamma)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_gelutanh(const float * in, float * out, int64_t size) {
    const float output_min      = -256.0f;
    const float output_max      = 256.0f;
    const float alpha_13        = SpeGeluTanhConstants.alpha_13;
    const float alpha_11        = SpeGeluTanhConstants.alpha_11;
    const float alpha_9         = SpeGeluTanhConstants.alpha_9;
    const float alpha_7         = SpeGeluTanhConstants.alpha_7;
    const float alpha_5         = SpeGeluTanhConstants.alpha_5;
    const float alpha_3         = SpeGeluTanhConstants.alpha_3;
    const float alpha_1         = SpeGeluTanhConstants.alpha_1;
    const float beta_6          = SpeGeluTanhConstants.beta_6;
    const float beta_4          = SpeGeluTanhConstants.beta_4;
    const float beta_2          = SpeGeluTanhConstants.beta_2;
    const float beta_0          = SpeGeluTanhConstants.beta_0;
    const float GELU_COEF_A     = SpeGeluTanhConstants.GELU_COEF_A;
    const float GELU_QUICK_COEF = SpeGeluTanhConstants.GELU_QUICK_COEF;
    const float SQRT_2_OVER_PI  = SpeGeluTanhConstants.SQRT_2_OVER_PI;

    size_t       length     = size;
    size_t       gvl        = __riscv_vsetvlmax_e32m1();
    // vfloat32m1_t v_alpha_13 = vfmv_v_f_f32m1(alpha_13, gvl);
    vfloat32m1_t v_alpha_11 = __riscv_vfmv_v_f_f32m1(alpha_11, gvl);
    vfloat32m1_t v_alpha_9  = __riscv_vfmv_v_f_f32m1(alpha_9, gvl);
    vfloat32m1_t v_alpha_7  = __riscv_vfmv_v_f_f32m1(alpha_7, gvl);
    vfloat32m1_t v_alpha_5  = __riscv_vfmv_v_f_f32m1(alpha_5, gvl);
    vfloat32m1_t v_alpha_3  = __riscv_vfmv_v_f_f32m1(alpha_3, gvl);
    vfloat32m1_t v_alpha_1  = __riscv_vfmv_v_f_f32m1(alpha_1, gvl);

    // vfloat32m1_t v_beta_6  = vfmv_v_f_f32m1(beta_6, gvl);
    vfloat32m1_t v_beta_4 = __riscv_vfmv_v_f_f32m1(beta_4, gvl);
    vfloat32m1_t v_beta_2 = __riscv_vfmv_v_f_f32m1(beta_2, gvl);
    vfloat32m1_t v_beta_0 = __riscv_vfmv_v_f_f32m1(beta_0, gvl);

    while (length > 0) {
        gvl = __riscv_vsetvl_e32m1(length);

        // SQRT_2_OVER_PI*x*(1.0f + GELU_COEF_A*x*x
        vfloat32m1_t src_data = __riscv_vle32_v_f32m1(in, gvl);

        vfloat32m1_t src_tmp = __riscv_vfmul_vv_f32m1(src_data, src_data, gvl);
        src_tmp              = __riscv_vfmul_vf_f32m1(src_tmp, GELU_COEF_A, gvl);
        src_tmp              = __riscv_vfadd_vf_f32m1(src_tmp, 1.0f, gvl);
        src_tmp              = __riscv_vfmul_vv_f32m1(src_tmp, src_data, gvl);
        src_tmp              = __riscv_vfmul_vf_f32m1(src_tmp, SQRT_2_OVER_PI, gvl);

        // Clamp the inputs to the range [-9, 9] since anything outside
        // this range is -/+1.0f in single-precision.

        src_tmp = __riscv_vfmax_vf_f32m1(src_tmp, -9.0f, gvl);
        src_tmp = __riscv_vfmin_vf_f32m1(src_tmp, 9.0f, gvl);

        vfloat32m1_t square_src = __riscv_vfmul_vv_f32m1(src_tmp, src_tmp, gvl);

        vfloat32m1_t p = square_src;

        p = __riscv_vfmadd_vf_f32m1(p, alpha_13, v_alpha_11, gvl);
        p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_9, gvl);
        p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_7, gvl);
        p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_5, gvl);
        p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_3, gvl);
        p = __riscv_vfmadd_vv_f32m1(p, square_src, v_alpha_1, gvl);

        p = __riscv_vfmul_vv_f32m1(p, src_tmp, gvl);

        vfloat32m1_t q = square_src;
        q              = __riscv_vfmadd_vf_f32m1(q, beta_6, v_beta_4, gvl);
        q              = __riscv_vfmadd_vv_f32m1(q, square_src, v_beta_2, gvl);
        q              = __riscv_vfmadd_vv_f32m1(q, square_src, v_beta_0, gvl);

        vfloat32m1_t result = __riscv_vfdiv_vv_f32m1(p, q, gvl);

        result = __riscv_vfadd_vf_f32m1(result, 1.0f, gvl);
        result = __riscv_vfmul_vv_f32m1(result, src_data, gvl);
        result = __riscv_vfmul_vf_f32m1(result, 0.5f, gvl);

        result = __riscv_vfmax_vf_f32m1(result, output_min, gvl);
        result = __riscv_vfmin_vf_f32m1(result, output_max, gvl);

        __riscv_vse32_v_f32m1(out, result, gvl);

        in += gvl;
        out += gvl;
        length -= gvl;
    }
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_geluerf(const float * in, float * out, int64_t size) {
    for (size_t vl; size > 0; size -= vl, in += vl, out += vl) {
        vl     = __riscv_vsetvl_e32m4(size);
        auto x = __riscv_vle32_v_f32m4(in, vl);
        __riscv_vse32_v_f32m4(out, GeluErfF32(x, vl), vl);
    }
}

SPINE_FORCE_INLINE void _spe_unary_f16f32_exp_hp(const void * in, void * out, int64_t size) {
    const float   LowerRange      = -103.9720840454f;
    const float   UpperRange      = 88.7762626647950f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_0          = 0x1.694000p-10;
    const float   poly_1          = 0x1.125edcp-7;
    const float   poly_2          = 0x1.555b5ap-5;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vle16.v                v4, (%[SRC])                \n\t"
        "vfwcvt.f.f.v           v0, v4                      \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_0]              \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_1]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_2]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_3]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vse32.v                v24, (%[DST])               \n\t"
        "sh2add                 %[DST], t0, %[DST]          \n\t"
        "sh1add                 %[SRC], t0, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_0] "f"(poly_0),
          [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3), [poly_4] "f"(poly_4), [poly_56] "f"(poly_56)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f16f32_exp_lp(const void * in, void * out, int64_t size) {
    const float   LowerRange      = -103.9720840454f;
    const float   UpperRange      = 88.7762626647950f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e16, m4, tu, mu     \n\t"
        "vle16.v                v4, (%[SRC])                \n\t"
        "vfwcvt.f.f.v           v0, v4                      \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_3]              \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vse32.v                v24, (%[DST])               \n\t"
        "sh2add                 %[DST], t0, %[DST]          \n\t"
        "sh1add                 %[SRC], t0, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_3] "f"(poly_3),
          [poly_4] "f"(poly_4), [poly_56] "f"(poly_56)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_exp_hp(const void * in, void * out, int64_t size) {
    const float   LowerRange      = -85.0f;
    const float   UpperRange      = 85.0f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_0          = 0x1.694000p-10;
    const float   poly_1          = 0x1.125edcp-7;
    const float   poly_2          = 0x1.555b5ap-5;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
        "vle32.v                v0, (%[SRC])                \n\t"
        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_0]              \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_1]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_2]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_3]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vse32.v                v24, (%[DST])               \n\t"
        "sh2add                 %[DST], t0, %[DST]          \n\t"
        "sh2add                 %[SRC], t0, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_0] "f"(poly_0),
          [poly_1] "f"(poly_1), [poly_2] "f"(poly_2), [poly_3] "f"(poly_3), [poly_4] "f"(poly_4), [poly_56] "f"(poly_56)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_exp_lp(const void * in, void * out, int64_t size) {
    const float   LowerRange      = -85.0f;
    const float   UpperRange      = 85.0f;
    const float   RoundingBias    = SPINE_ROUNDING_BIAS_MAGIC;
    const float   Log2Reciprocal  = 1.44269504088896341f;
    const float   Log2High        = -6.93145752e-1f;
    const float   Log2Low         = -1.42860677e-6f;
    const float   poly_3          = 0x1.555450p-3;
    const float   poly_4          = 0x1.fffff6p-2;
    const float   poly_56         = 0x1.000000p+0;
    const int32_t MinimumExponent = int32_t(0xC1000000);
    const int32_t MaximumExponent = int32_t(0x3F800000);
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
        "vle32.v                v0, (%[SRC])                \n\t"
        "vfmv.v.f               v8, %[RoundingBias]         \n\t"
        "vfmv.v.f               v24, %[poly_3]              \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vfmax.vf               v0, v0, %[LowerRange]       \n\t"
        "vfmin.vf               v0, v0, %[UpperRange]       \n\t"
        "vfmacc.vf              v8, %[Log2Reciprocal], v0   \n\t"
        "vfsub.vf               v16, v8, %[RoundingBias]    \n\t"
        "vfmacc.vf              v0, %[Log2High], v16        \n\t"
        "vfmacc.vf              v0, %[Log2Low], v16         \n\t"
        "vfmv.v.f               v16, %[poly_4]              \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vfmv.v.f               v16, %[poly_56]             \n\t"
        "vfmadd.vv              v24, v0, v16                \n\t"
        "vsll.vi                v8, v8, 23                  \n\t"
        "vmin.vx                v16, v8, %[MaximumExponent] \n\t"
        "vmax.vx                v16, v16, %[MinimumExponent]\n\t"
        "vsub.vv                v8, v8, v16                 \n\t"
        "vadd.vx                v8, v8, %[MaximumExponent]  \n\t"
        "vadd.vx                v16, v16, %[MaximumExponent]\n\t"
        "vfmul.vv               v0, v0, v8                  \n\t"
        "vfmadd.vv              v24, v0, v8                 \n\t"
        "vfmul.vv               v24, v24, v16               \n\t"
        "vse32.v                v24, (%[DST])               \n\t"
        "sh2add                 %[DST], t0, %[DST]          \n\t"
        "sh2add                 %[SRC], t0, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [LowerRange] "f"(LowerRange), [UpperRange] "f"(UpperRange), [RoundingBias] "f"(RoundingBias),
          [Log2Reciprocal] "f"(Log2Reciprocal), [Log2High] "f"(Log2High), [Log2Low] "f"(Log2Low),
          [MaximumExponent] "r"(MaximumExponent), [MinimumExponent] "r"(MinimumExponent), [poly_3] "f"(poly_3),
          [poly_4] "f"(poly_4), [poly_56] "f"(poly_56)
        : "memory", "cc", "t2", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_sqrt(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t1, t2, e32, m4, tu, mu     \n\t"
        "sub                    t2, t2, t1                  \n\t"
        "vle32.v                v4, (%[SRC])                \n\t"
        "vfsqrt.v               v4, v4                      \n\t"
        "vse32.v                v4, (%[DST])                \n\t"
        "sh2add                 %[DST], t1, %[DST]          \n\t"
        "sh2add                 %[SRC], t1, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size)
        : "memory", "cc", "t2", "ft0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
          "v26", "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_reciprocal(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t0, t2, e32, m8, tu, mu     \n\t"
        "sub                    t2, t2, t0                  \n\t"
        "vle32.v                v0, (%[SRC])                \n\t"
        /* better estimate of (1 / v28) Start*/
        "vfrec7.v               v8, v0                      \n\t"  // v8 = 1
                                                                   // / v0
        "li                     t1, 0x40000000              \n\t"
        "vmv.v.x                v16, t1                     \n\t"  // Splat 2.0
        "vfnmsac.vv             v16, v0, v8                 \n\t"  // 2.0 -
                                                                   // v2 *
                                                                   // est(1/v2)
        "vfmul.vv               v8, v8, v16                 \n\t"  // Better
                                                                   // estimate
                                                                   // of 1/v2
        "vmv.v.x                v16, t1                     \n\t"  // Splat 2.0
        "vfnmsac.vv             v16, v0, v8                 \n\t"  // 2.0 -
                                                                   // v2 *
                                                                   // est(1/v2)
        "vfmul.vv               v8, v8, v16                 \n\t"  // Better
                                                                   // estimate
                                                                   // of 1/v2
        /* better estimate of (1 / v28) End*/
        "vse32.v                v8, (%[DST])                \n\t"
        "sh2add                 %[DST], t0, %[DST]          \n\t"
        "sh2add                 %[SRC], t0, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size)
        : "memory", "cc", "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_rsqrt(const void * in, void * out, int64_t size) {
    const int   lns_inv_inf = 0xef800000;
    const float lns_nan     = NAN;
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "fmv.w.x                ft0, zero                   \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t1, t2, e32, m8, tu, mu     \n\t"
        "sub                    t2, t2, t1                  \n\t"
        "vle32.v                v8, (%[SRC])                \n\t"
        "vmfne.vf               v0, v8, ft0                 \n\t"
        "vfrsqrt7.v             v16, v8, v0.t               \n\t"
        "vmfeq.vf               v0, v8, ft0                 \n\t"
        "vfmerge.vfm            v16, v16, %[lns_nan], v0    \n\t"
        "vse32.v                v16, (%[DST])               \n\t"
        "sh2add                 %[DST], t1, %[DST]          \n\t"
        "sh2add                 %[SRC], t1, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size), [lns_nan] "f"(lns_nan)
        : "memory", "cc", "ft0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
          "v27", "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_abs(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t1, t2, e32, m8, tu, mu     \n\t"
        "sub                    t2, t2, t1                  \n\t"
        "vle32.v                v8, (%[SRC])                \n\t"
        "vfsgnjx.vv             v16, v8, v8                 \n\t"
        "vse32.v                v16, (%[DST])               \n\t"
        "sh2add                 %[DST], t1, %[DST]          \n\t"
        "sh2add                 %[SRC], t1, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size)
        : "memory", "cc", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_neg(const void * in, void * out, int64_t size) {
    __asm__ volatile(
        //
        "mv                     t2, %[N]                    \n\t"
        "LOOP_N%=:                                          \n\t"
        "vsetvli                t1, t2, e32, m8, tu, mu     \n\t"
        "sub                    t2, t2, t1                  \n\t"
        "vle32.v                v8, (%[SRC])                \n\t"
        "vfsgnjn.vv             v16, v8, v8                 \n\t"
        "vse32.v                v16, (%[DST])               \n\t"
        "sh2add                 %[DST], t1, %[DST]          \n\t"
        "sh2add                 %[SRC], t1, %[SRC]          \n\t"
        "bnez                   t2, LOOP_N%=                \n\t"
        : [SRC] "+&r"(in), [DST] "+&r"(out)
        : [N] "r"(size)
        : "memory", "cc", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",
          "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
          "v28", "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_log(const void * in, void * out, int64_t size) {
    const float SQRTHF = 0.707106781186547524f;
    const float log_p0 = 7.0376836292E-2f;
    const float log_p1 = -1.1514610310E-1f;
    const float log_p2 = 1.1676998740E-1f;
    const float log_p3 = -1.2420140846E-1f;
    const float log_p4 = 1.4249322787E-1f;
    const float log_p5 = -1.6668057665E-1f;
    const float log_p6 = 2.0000714765E-1f;
    const float log_p7 = -2.4999993993E-1f;
    const float log_p8 = 3.3333331174E-1f;
    const float log_q1 = -2.12194440e-4f;
    const float log_q2 = 0.693359375f;

    const uint32_t log_0x7f      = 0x7f;
    const int32_t  min_norm_pos  = 0x00800000;
    const int32_t  inv_mant_mask = ~0xff800000;
    const int32_t  lns_inv_inf   = 0xff800000;
    const int32_t  lns_nan       = 0x7fffffff;

    __asm__ volatile(
        "LOOP_K%=:                                          \n\t"
        "vsetvli            t0, %[N], e32, m4               \n\t"
        "vle32.v            v4, (%[SRC])                    \n\t"
        "sh2add             %[SRC], t0, %[SRC]              \n\t"
        "vmv.v.x            v8, %[min_norm_pos]             \n\t"
        "vfmv.v.f           v16, %[fhalf]                   \n\t"
        "sub                %[N], %[N], t0                  \n\t"
        "vfmax.vv           v8, v4, v8                      \n\t"
        "vsrl.vi            v12, v8, 23                     \n\t"
        "vand.vx            v8, v8, %[inv_mant_mask]        \n\t"
        "vor.vv             v8, v8, v16                     \n\t"
        "vsub.vx            v12, v12, %[log_0x7f]           \n\t"
        "vfcvt.f.x.v        v12, v12                        \n\t"
        "vmflt.vf           v0, v8, %[SQRTHF]               \n\t"
        "vfadd.vf           v12, v12, %[fone]               \n\t"
        "vfadd.vv           v8, v8, v8, v0.t                \n\t"
        "vfsub.vf           v8, v8, %[fone]                 \n\t"
        "vfsub.vf           v12, v12, %[fone], v0.t         \n\t"
        "vfmul.vv           v20, v8, v8                     \n\t"
        "vfmv.v.f           v28, %[log_p0]                  \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfadd.vf           v24, v24, %[log_p1]             \n\t"
        "vfmul.vv           v28, v24, v8                    \n\t"
        "vfadd.vf           v28, v28, %[log_p2]             \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfadd.vf           v24, v24, %[log_p3]             \n\t"
        "vfmul.vv           v28, v24, v8                    \n\t"
        "vfadd.vf           v28, v28, %[log_p4]             \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfadd.vf           v24, v24, %[log_p5]             \n\t"
        "vfmul.vv           v28, v24, v8                    \n\t"
        "vfadd.vf           v28, v28, %[log_p6]             \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfadd.vf           v24, v24, %[log_p7]             \n\t"
        "vfmul.vv           v28, v24, v8                    \n\t"
        "vfadd.vf           v28, v28, %[log_p8]             \n\t"
        "vfmul.vv           v24, v28, v8                    \n\t"
        "vfmul.vv           v28, v24, v20                   \n\t"
        "vfmacc.vf          v28, %[log_q1], v12             \n\t"
        "vfmul.vf           v24, v20, %[fhalf]              \n\t"
        "vfsub.vv           v28, v28, v24                   \n\t"
        "vfadd.vv           v28, v28, v8                    \n\t"
        "vfmacc.vf          v28, %[log_q2], v12             \n\t"
        "vmfeq.vf           v0, v4, %[fzero]                \n\t"
        "vmerge.vxm         v24, v28, %[lns_inv_inf], v0    \n\t"
        "vmflt.vf           v0, v4, %[fzero]                \n\t"
        "vmerge.vxm         v28, v24, %[lns_nan], v0        \n\t"
        "vse32.v            v28, (%[DST])                   \n\t"
        "sh2add             %[DST], t0, %[DST]              \n\t"
        "bnez               %[N], LOOP_K%=                  \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out), [N] "+&r"(size)
        : [SQRTHF] "f"(SQRTHF), [fhalf] "f"(0.5f), [fone] "f"(1.0f), [fzero] "f"(0.0f), [log_p0] "f"(log_p0),
          [log_p1] "f"(log_p1), [log_p2] "f"(log_p2), [log_p3] "f"(log_p3), [log_p4] "f"(log_p4), [log_p5] "f"(log_p5),
          [log_p6] "f"(log_p6), [log_p7] "f"(log_p7), [log_p8] "f"(log_p8), [log_q1] "f"(log_q1), [log_q2] "f"(log_q2),
          [log_0x7f] "r"(log_0x7f), [min_norm_pos] "r"(min_norm_pos), [inv_mant_mask] "r"(inv_mant_mask),
          [lns_inv_inf] "r"(lns_inv_inf), [lns_nan] "r"(lns_nan)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_sin(const void * in, void * out, int64_t size) {
    const float sin_minus_dp1 = -0.78515625f;
    const float sin_minus_dp2 = -2.4187564849853515625e-4f;
    const float sin_minus_dp3 = -3.77489497744594108e-8f;

    const float sincof_p0 = -1.9515295891E-4f;
    const float sincof_p1 = 8.3321608736E-3f;
    const float sincof_p2 = -1.6666654611E-1f;

    const float coscof_p0   = 2.443315711809948E-005f;
    const float coscof_p1   = -1.388731625493765E-003f;
    const float coscof_p2   = 4.166664568298827E-002f;
    const float sin_4div_pi = 1.27323954473516f;

    const int32_t sin_sign_mask = 0x80000000;
    __asm__ volatile(
        "LOOP_K%=:                                      \n\t"
        "vsetvli      t0, %[N], e32, m4                 \n\t"
        "vle32.v      v0, (%[SRC])                      \n\t"
        "sh2add       %[SRC], t0, %[SRC]                \n\t"
        "sub          %[N], %[N], t0                    \n\t"
        "vand.vx      v4, v0, %[sin_sign_mask]          \n\t"
        "vfabs.v      v0, v0                            \n\t"
        "vfmul.vf     v8, v0, %[sin_4div_pi]            \n\t"
        "vfcvt.x.f.v  v12, v8                           \n\t"
        "vadd.vi      v12, v12, 1                       \n\t"
        "vand.vi      v12, v12, -2                      \n\t"
        "vfcvt.f.x.v  v8, v12                           \n\t"
        "vfmacc.vf    v0, %[sin_minus_dp1], v8          \n\t"
        "vfmacc.vf    v0, %[sin_minus_dp2], v8          \n\t"
        "vfmacc.vf    v0, %[sin_minus_dp3], v8          \n\t"
        "vfmul.vv     v20, v0, v0                       \n\t"
        "vfmv.v.f     v24, %[coscof_p0]                 \n\t"
        "vfmv.v.f     v28, %[sincof_p0]                 \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vand.vi      v16, v12, 4                       \n\t"
        "vfadd.vf     v24, v24, %[coscof_p1]            \n\t"
        "vfadd.vf     v28, v28, %[sincof_p1]            \n\t"
        "vsll.vi      v16, v16, 29                      \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vsrl.vi      v12, v12, 1                       \n\t"
        "vfadd.vf     v24, v24, %[coscof_p2]            \n\t"
        "vfadd.vf     v28, v28, %[sincof_p2]            \n\t"
        "vand.vi      v12, v12, 1                       \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vadd.vi      v12, v12, -1                      \n\t"
        "vfmadd.vv    v28, v0, v0                       \n\t"
        "vxor.vv      v4, v4, v16                       \n\t"
        "vfmacc.vf    v24, %[fhalf], v20                \n\t"
        "vfadd.vf     v24, v24, %[fone]                 \n\t"
        "vand.vv      v28, v28, v12                     \n\t"
        "vxor.vi      v12, v12, -1                      \n\t"
        "vand.vv      v24, v24, v12                     \n\t"
        "vfadd.vv     v28, v28, v24                     \n\t"
        "vxor.vv      v28, v28, v4                      \n\t"
        "vse32.v      v28, (%[DST])                     \n\t"
        "sh2add       %[DST], t0, %[DST]                \n\t"
        "bnez         %[N], LOOP_K%=                    \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out), [N] "+&r"(size)
        : [sin_minus_dp1] "f"(sin_minus_dp1), [sin_minus_dp2] "f"(sin_minus_dp2), [sin_minus_dp3] "f"(sin_minus_dp3),
          [sincof_p0] "f"(sincof_p0), [sincof_p1] "f"(sincof_p1), [sincof_p2] "f"(sincof_p2),
          [coscof_p0] "f"(coscof_p0), [coscof_p1] "f"(coscof_p1), [coscof_p2] "f"(coscof_p2),
          [sin_4div_pi] "f"(sin_4div_pi), [sin_sign_mask] "r"(sin_sign_mask), [fhalf] "f"(-0.5f), [fone] "f"(1.0f)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

SPINE_FORCE_INLINE void _spe_unary_f32f32_cos(const void * in, void * out, int64_t size) {
    const float cos_minus_dp1 = -0.78515625f;
    const float cos_minus_dp2 = -2.4187564849853515625e-4f;
    const float cos_minus_dp3 = -3.77489497744594108e-8f;

    const float sincof_p0 = -1.9515295891E-4f;
    const float sincof_p1 = 8.3321608736E-3f;
    const float sincof_p2 = -1.6666654611E-1f;

    const float coscof_p0   = 2.443315711809948E-005f;
    const float coscof_p1   = -1.388731625493765E-003f;
    const float coscof_p2   = 4.166664568298827E-002f;
    const float cos_4div_pi = 1.27323954473516f;

    __asm__ volatile(
        "LOOP_K%=:                                      \n\t"
        "vsetvli      t0, %[N], e32, m4                 \n\t"
        "vle32.v      v0, (%[SRC])                      \n\t"
        "sh2add       %[SRC], t0, %[SRC]                \n\t"
        "sub          %[N], %[N], t0                    \n\t"
        "vfabs.v      v0, v0                            \n\t"
        "vfmul.vf     v8, v0, %[cos_4div_pi]            \n\t"
        "vfcvt.x.f.v  v12, v8                           \n\t"
        "vadd.vi      v12, v12, 1                       \n\t"
        "vand.vi      v12, v12, -2                      \n\t"
        "vfcvt.f.x.v  v8, v12                           \n\t"
        "vfmacc.vf    v0, %[cos_minus_dp1], v8          \n\t"
        "vfmacc.vf    v0, %[cos_minus_dp2], v8          \n\t"
        "vfmacc.vf    v0, %[cos_minus_dp3], v8          \n\t"
        "vfmul.vv     v20, v0, v0                       \n\t"
        "vfmv.v.f     v24, %[coscof_p0]                 \n\t"
        "vfmv.v.f     v28, %[sincof_p0]                 \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vadd.vi      v16, v12, -2                      \n\t"
        "vfadd.vf     v24, v24, %[coscof_p1]            \n\t"
        "vfadd.vf     v28, v28, %[sincof_p1]            \n\t"
        "vxor.vi      v16, v16, -1                      \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vand.vi      v16, v16, 4                       \n\t"
        "vfadd.vf     v24, v24, %[coscof_p2]            \n\t"
        "vfadd.vf     v28, v28, %[sincof_p2]            \n\t"
        "vsll.vi      v16, v16, 29                      \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v24, v24, v20                     \n\t"
        "vfmul.vv     v28, v28, v20                     \n\t"
        "vsrl.vi      v12, v12, 1                       \n\t"
        "vfmadd.vv    v28, v0, v0                       \n\t"
        "vfmacc.vf    v24, %[fhalf], v20                \n\t"
        "vand.vi      v12, v12, 1                       \n\t"
        "vfadd.vf     v24, v24, %[fone]                 \n\t"
        "vadd.vi      v12, v12, -1                      \n\t"
        "vand.vv      v24, v24, v12                     \n\t"
        "vxor.vi      v12, v12, -1                      \n\t"
        "vand.vv      v28, v28, v12                     \n\t"
        "vfadd.vv     v28, v28, v24                     \n\t"
        "vxor.vv      v28, v28, v16                     \n\t"
        "vse32.v      v28, (%[DST])                     \n\t"
        "sh2add       %[DST], t0, %[DST]                \n\t"
        "bnez         %[N], LOOP_K%=                    \n\t"

        : [SRC] "+&r"(in), [DST] "+&r"(out), [N] "+&r"(size)
        : [cos_minus_dp1] "f"(cos_minus_dp1), [cos_minus_dp2] "f"(cos_minus_dp2), [cos_minus_dp3] "f"(cos_minus_dp3),
          [sincof_p0] "f"(sincof_p0), [sincof_p1] "f"(sincof_p1), [sincof_p2] "f"(sincof_p2),
          [coscof_p0] "f"(coscof_p0), [coscof_p1] "f"(coscof_p1), [coscof_p2] "f"(coscof_p2),
          [cos_4div_pi] "f"(cos_4div_pi), [fhalf] "f"(-0.5f), [fone] "f"(1.0f)
        : "memory", "cc", "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28",
          "v29", "v30", "v31");
}

}  // namespace mlir::speir::spekernel_ext::rvv::pointwise_detail
