// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Migrated from spine-kernel spe_binary.cc. The public vector/scalar template
// dimension becomes row-local broadcast geometry; row math stays architecture specific.

#include "asm/spe_binary_inner_kernel.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"
#include "spe_pointwise_rvv_utils.h"

#include <cstdint>
#include <riscv_vector.h>
#include <stdexcept>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
using namespace mlir::speir::spekernel;
using namespace pointwise_detail;

namespace {
// Widening normalizes even the smallest nonzero half. Split a = 2^n * (1 + r)
// around 1 so that log2(a) keeps its relative accuracy for large exponents.
inline vfloat32m2_t PowMagnitude(vfloat32m2_t a, vfloat32m2_t y, size_t vl) {
    const auto bits     = __riscv_vreinterpret_v_f32m2_i32m2(a);
    const auto n        = __riscv_vsra_vx_i32m2(__riscv_vsub_vx_i32m2(bits, 0x3f3504f3, vl), 23, vl);  // sqrt(0.5)
    const auto mantissa = __riscv_vsub_vv_i32m2(bits, __riscv_vsll_vx_i32m2(n, 23, vl), vl);
    const auto r        = __riscv_vfsub_vf_f32m2(__riscv_vreinterpret_v_i32m2_f32m2(mantissa), 1.f, vl);
    // Chebyshev interpolants for log2(1+r)/r on [sqrt(0.5)-1, sqrt(2)-1]
    // and exp2(t) on [-0.5, 0.5].
    auto       p        = __riscv_vfmv_v_f_f32m2(-0.1074978942f, vl);
    for (float c : { 0.1847603337f, -0.1913883766f, 0.2048576478f, -0.2396081219f, 0.2885525614f, -0.3606965418f,
                     0.4808985203f, -0.7213473545f, 1.44269504f }) {
        p = __riscv_vfmadd_vv_f32m2(p, r, __riscv_vfmv_v_f_f32m2(c, vl), vl);
    }
    auto log2a   = __riscv_vfmacc_vv_f32m2(__riscv_vfcvt_f_x_v_f32m2(n, vl), r, p, vl);
    // Outside this range the final half is already zero or infinity.
    auto z       = __riscv_vfmul_vv_f32m2(log2a, y, vl);
    z            = __riscv_vfmax_vf_f32m2(__riscv_vfmin_vf_f32m2(z, 16.f, vl), -26.f, vl);
    const auto k = __riscv_vfcvt_x_f_v_i32m2_rm(z, __RISCV_FRM_RNE, vl);
    const auto t = __riscv_vfsub_vv_f32m2(z, __riscv_vfcvt_f_x_v_f32m2(k, vl), vl);
    auto       q = __riscv_vfmv_v_f_f32m2(0.000154614447f, vl);
    for (float c : { 0.001340042818f, 0.009618056679f, 0.05550327227f, 0.2402265092f, 0.6931472067f, 1.f }) {
        q = __riscv_vfmadd_vv_f32m2(q, t, __riscv_vfmv_v_f_f32m2(c, vl), vl);
    }
    return __riscv_vreinterpret_v_i32m2_f32m2(
        __riscv_vadd_vv_i32m2(__riscv_vreinterpret_v_f32m2_i32m2(q), __riscv_vsll_vx_i32m2(k, 23, vl), vl));
}

void PowHalfRow(const _spe_fp16_ * lhs,
                const _spe_fp16_ * rhs,
                _spe_fp16_ *       out,
                int64_t            lhs_cols,
                int64_t            rhs_cols,
                int64_t            cols) {
    // A half product needs at most 22 significant bits, so squaring
    // directly in half gives the same single rounding as the widened square.
    if (rhs_cols == 1 && rhs[0] == 2.f) {
        _spe_binary_f16f16f16_mul_vv(cols, lhs, lhs, out);
        return;
    }
    for (int64_t i = 0; i < cols;) {
        const size_t vl        = __riscv_vsetvl_e16m1(cols - i);
        const auto   x         = lhs_cols == 1 ? __riscv_vfmv_v_f_f32m2(lhs[0], vl) :
                                                 __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(lhs + i, vl), vl);
        const auto   y         = rhs_cols == 1 ? __riscv_vfmv_v_f_f32m2(rhs[0], vl) :
                                                 __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(rhs + i, vl), vl);
        const auto   a         = __riscv_vfabs_v_f32m2(x, vl);
        auto         magnitude = PowMagnitude(a, y, vl);

        // Allow for the log2/exp2 approximation and error amplified by the exponent.
        auto       repair  = HalfRoundingBoundary(magnitude, 64, vl);
        // vfclass bits 0/7 are infinities, 8/9 NaNs. Delegate identities
        // such as 1^NaN and NaN^0 to the original implementation.
        const auto classes = __riscv_vor_vv_u32m2(__riscv_vfclass_v_u32m2(x, vl), __riscv_vfclass_v_u32m2(y, vl), vl);
        repair             = __riscv_vmor_mm_b16(repair,
                                                 __riscv_vmsne_vx_u32m2_b16(__riscv_vand_vx_u32m2(classes, 0x381, vl), 0, vl), vl);

        if (__riscv_vfirst_m_b16(__riscv_vmfle_vf_f32m2_b16(x, 0.f, vl), vl) >= 0) {
            const auto zero       = __riscv_vmfeq_vf_f32m2_b16(x, 0.f, vl);
            auto       zero_power = __riscv_vfmerge_vfm_f32m2(__riscv_vfmv_v_f_f32m2(0.f, vl), INFINITY,
                                                              __riscv_vmflt_vf_f32m2_b16(y, 0.f, vl), vl);
            zero_power = __riscv_vfmerge_vfm_f32m2(zero_power, 1.f, __riscv_vmfeq_vf_f32m2_b16(y, 0.f, vl), vl);
            magnitude  = __riscv_vmerge_vvm_f32m2(magnitude, zero_power, zero, vl);

            // Only odd integer powers inherit the base sign, including -0.
            const auto exponent = __riscv_vfcvt_rtz_x_f_v_i32m2(y, vl);
            const auto integral = __riscv_vmfeq_vv_f32m2_b16(__riscv_vfcvt_f_x_v_f32m2(exponent, vl), y, vl);
            const auto odd      = __riscv_vmsne_vx_i32m2_b16(__riscv_vand_vx_i32m2(exponent, 1, vl), 0, vl);
            magnitude =
                __riscv_vfsgnj_vv_f32m2_mu(__riscv_vmand_mm_b16(integral, odd, vl), magnitude, magnitude, x, vl);
            const auto invalid = __riscv_vmandn_mm_b16(__riscv_vmflt_vf_f32m2_b16(x, 0.f, vl), integral, vl);
            magnitude          = __riscv_vfmerge_vfm_f32m2(magnitude, NAN, invalid, vl);
        }
        // Preserve both original operands for the exceptional lanes even if
        // the destination aliases either non-broadcast input.
        const auto result = __riscv_vfncvt_f_f_w_f16m1(magnitude, vl);
        __riscv_vse16_v_f16m1_m(__riscv_vmnot_m_b16(repair, vl), out + i, result, vl);
        for (auto j = __riscv_vfirst_m_b16(repair, vl); j >= 0; j = __riscv_vfirst_m_b16(repair, vl)) {
            repair     = __riscv_vmandn_mm_b16(repair, __riscv_vmsif_m_b16(repair, vl), vl);
            out[i + j] = static_cast<_spe_fp16_>(
                std::pow(float(lhs[lhs_cols == 1 ? 0 : i + j]), float(rhs[rhs_cols == 1 ? 0 : i + j])));
        }
        i += vl;
    }
}

// Commutative operations can share the vector/scalar path. SUB, DIV, POW and
// PReLU select a distinct scalar/vector body, never exchanging operand roles.
#define COMMUTATIVE_ROW(PREFIX, NAME)                 \
    if (lhs_cols == rhs_cols) {                       \
        PREFIX##_##NAME##_vv(cols, lhs, rhs, out);    \
    } else if (rhs_cols == 1) {                       \
        PREFIX##_##NAME##_vf(cols, lhs, rhs[0], out); \
    } else {                                          \
        PREFIX##_##NAME##_vf(cols, rhs, lhs[0], out); \
    }
#define ORDERED_ROW(PREFIX, NAME)                     \
    if (lhs_cols == rhs_cols) {                       \
        PREFIX##_##NAME##_vv(cols, lhs, rhs, out);    \
    } else if (rhs_cols == 1) {                       \
        PREFIX##_##NAME##_vf(cols, lhs, rhs[0], out); \
    } else {                                          \
        PREFIX##_##NAME##_fv(cols, lhs[0], rhs, out); \
    }

// Divide magnitudes toward zero so that a quotient just below an integer
// never rounds up to that integer. For q >= 2^23 every FP32 value is
// already integral. Each fused subtraction then removes an integer multiple
// of the divisor without rounding the product separately.
template <typename T> inline vfloat32m4_t FloatMod(vfloat32m4_t x, vfloat32m4_t y, size_t vl) {
    auto       r = __riscv_vfabs_v_f32m4(x, vl);
    const auto d = __riscv_vfabs_v_f32m4(y, vl);
    // A finite dividend modulo infinity is unchanged. Zero divisors,
    // non-finite dividends and NaN divisors produce NaN.
    const auto valid =
        __riscv_vmand_mm_b8(__riscv_vmflt_vf_f32m4_b8(r, INFINITY, vl), __riscv_vmfgt_vf_f32m4_b8(d, 0.f, vl), vl);
    auto active = __riscv_vmand_mm_b8(valid, __riscv_vmfle_vv_f32m4_b8(d, r, vl), vl);
    while (__riscv_vfirst_m_b8(active, vl) >= 0) {
        auto step = d;
        if constexpr (std::is_same_v<T, float>) {
            // Limit the encoded exponent gap to 101. Even a subnormal
            // divisor needs at most 23 more bits, so r/step stays finite.
            // Each scale is an exact integer multiple no larger than r.
            const auto limit = __riscv_vsub_vx_i32m4(__riscv_vreinterpret_v_f32m4_i32m4(r), 101 << 23, vl);
            for (int k = 0; k < 2; ++k) {
                const auto scale = __riscv_vmand_mm_b8(
                    active, __riscv_vmslt_vv_i32m4_b8(__riscv_vreinterpret_v_f32m4_i32m4(step), limit, vl), vl);
                if (__riscv_vfirst_m_b8(scale, vl) < 0) {
                    break;
                }
                step = __riscv_vfmul_vf_f32m4_mu(scale, step, step, 0x1p100f, vl);
            }
        }
        auto q = __riscv_vfdiv_vv_f32m4_rm_mu(active, __riscv_vfmv_v_f_f32m4(0.f, vl), r, step, __RISCV_FRM_RTZ, vl);
        const auto small = __riscv_vmflt_vf_f32m4_b8(q, 0x1p23f, vl);
        const auto whole = __riscv_vfcvt_rtz_x_f_v_i32m4_m(small, q, vl);
        q                = __riscv_vfcvt_f_x_v_f32m4_mu(small, q, whole, vl);
        r                = __riscv_vfnmsac_vv_f32m4_mu(active, r, q, step, vl);
        active           = __riscv_vmand_mm_b8(active, __riscv_vmfle_vv_f32m4_b8(d, r, vl), vl);
    }
    const auto signed_result = __riscv_vfsgnj_vv_f32m4(r, x, vl);
    return __riscv_vfmerge_vfm_f32m4(signed_result, NAN, __riscv_vmnot_m_b8(valid, vl), vl);
}

template <typename T> inline vfloat32m4_t LoadModInput(const T * data, int64_t cols, int64_t col, size_t vl) {
    if (cols == 1) {
        return __riscv_vfmv_v_f_f32m4(static_cast<float>(data[0]), vl);
    }
    if constexpr (std::is_same_v<T, float>) {
        return __riscv_vle32_v_f32m4(data + col, vl);
    } else {
        return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(data + col, vl), vl);
    }
}

template <typename T>
void FloatModRow(const T * lhs, const T * rhs, T * out, int64_t lhs_cols, int64_t rhs_cols, int64_t cols) {
    for (int64_t col = 0; col < cols;) {
        const size_t vl     = __riscv_vsetvl_e32m4(cols - col);
        const auto   a      = LoadModInput(lhs, lhs_cols, col, vl);
        const auto   b      = LoadModInput(rhs, rhs_cols, col, vl);
        const auto   result = FloatMod<T>(a, b, vl);
        if constexpr (std::is_same_v<T, float>) {
            __riscv_vse32_v_f32m4(out + col, result, vl);
        } else {
            __riscv_vse16_v_f16m2(out + col, __riscv_vfncvt_f_f_w_f16m2(result, vl), vl);
        }
        col += static_cast<int64_t>(vl);
    }
}

template <typename T, spe_binary_op op>
void BinaryRow(const T * lhs, const T * rhs, T * out, int64_t lhs_cols, int64_t rhs_cols, int64_t cols) {
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (op == spe_binary_op::ADD) {
            COMMUTATIVE_ROW(_spe_binary_f32f32f32, add)
        } else if constexpr (op == spe_binary_op::SUB) {
            ORDERED_ROW(_spe_binary_f32f32f32, sub)
        } else if constexpr (op == spe_binary_op::MUL) {
            COMMUTATIVE_ROW(_spe_binary_f32f32f32, mul)
        } else if constexpr (op == spe_binary_op::DIV) {
            if (lhs_cols == rhs_cols) {
                _spe_binary_f32f32f32_div_vv(cols, lhs, rhs, out);
            } else if (rhs_cols == 1) {
                const float reciprocal = 1.0 / rhs[0];
                _spe_binary_f32f32f32_div_vf(cols, lhs, reciprocal, out);
            } else {
                _spe_binary_f32f32f32_div_fv(cols, lhs[0], rhs, out);
            }
        } else if constexpr (op == spe_binary_op::MUL_ADD) {
            COMMUTATIVE_ROW(_spe_binary_f32f32f32, muladd)
        } else if constexpr (op == spe_binary_op::POW) {
            ORDERED_ROW(_spe_binary_f32f32f32, pow)
        } else if constexpr (op == spe_binary_op::PReLU) {
            ORDERED_ROW(_spe_binary_f32f32f32, prelu)
        }
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        if constexpr (op == spe_binary_op::ADD) {
            COMMUTATIVE_ROW(_spe_binary_f16f16f16, add)
        } else if constexpr (op == spe_binary_op::SUB) {
            ORDERED_ROW(_spe_binary_f16f16f16, sub)
        } else if constexpr (op == spe_binary_op::MUL) {
            COMMUTATIVE_ROW(_spe_binary_f16f16f16, mul)
        } else if constexpr (op == spe_binary_op::DIV) {
            if (lhs_cols == rhs_cols) {
                _spe_binary_f16f16f16_div_vv(cols, lhs, rhs, out);
            } else if (rhs_cols == 1) {
                const _spe_fp16_ reciprocal = static_cast<_spe_fp16_>(1.0) / rhs[0];
                _spe_binary_f16f16f16_div_vf(cols, lhs, reciprocal, out);
            } else {
                _spe_binary_f16f16f16_div_fv(cols, lhs[0], rhs, out);
            }
        } else if constexpr (op == spe_binary_op::MUL_ADD) {
            COMMUTATIVE_ROW(_spe_binary_f16f16f16, muladd)
        } else if constexpr (op == spe_binary_op::POW) {
            PowHalfRow(lhs, rhs, out, lhs_cols, rhs_cols, cols);
        } else if constexpr (op == spe_binary_op::PReLU) {
            ORDERED_ROW(_spe_binary_f16f16f16, prelu)
        }
    }
}

#undef COMMUTATIVE_ROW
#undef ORDERED_ROW

// The overloaded intrinsics select vv or vx from the right operand.
// Keep the dividend and subtrahend in their original positions.
template <spe_binary_op Op, typename V, typename B> inline V IntegerOp(V a, B b, size_t vl) {
    if constexpr (Op == spe_binary_op::ADD) {
        return __riscv_vadd(a, b, vl);
    } else if constexpr (Op == spe_binary_op::SUB) {
        return __riscv_vsub(a, b, vl);
    } else if constexpr (Op == spe_binary_op::MUL) {
        return __riscv_vmul(a, b, vl);
    } else {
        static_assert(Op == spe_binary_op::DIV);
        // The divisor was checked before any store. vdiv truncates toward
        // zero and returns the dividend for INT_MIN / -1.
        return __riscv_vdiv(a, b, vl);
    }
}

template <typename T> inline auto LoadInteger(const T * data, size_t vl) {
    if constexpr (std::is_same_v<T, int32_t>) {
        return __riscv_vle32_v_i32m4(data, vl);
    } else {
        static_assert(std::is_same_v<T, int64_t>);
        return __riscv_vle64_v_i64m4(data, vl);
    }
}

// A left scalar can use vx for commutative ops and vrsub for subtraction.
// There is no reverse integer division, so broadcast only the dividend.
template <spe_binary_op Op, typename T, typename V> inline V IntegerLeftScalar(T a, V b, size_t vl) {
    if constexpr (Op == spe_binary_op::SUB) {
        return __riscv_vrsub(b, a, vl);
    } else if constexpr (Op == spe_binary_op::DIV) {
        // Keep the dividend in a register. GCC 15 otherwise folds the load
        // and vmv into a zero-stride vlse for every vector chunk on K3.
        asm("" : "+r"(a));
        if constexpr (std::is_same_v<T, int32_t>) {
            return __riscv_vdiv(__riscv_vmv_v_x_i32m4(a, vl), b, vl);
        } else {
            return __riscv_vdiv(__riscv_vmv_v_x_i64m4(a, vl), b, vl);
        }
    } else {
        return IntegerOp<Op>(b, a, vl);
    }
}

template <typename T, spe_binary_op Op>
void IntegerRow(const T * lhs, const T * rhs, T * out, int64_t lhs_cols, int64_t rhs_cols, int64_t cols) {
    for (int64_t col = 0; col < cols;) {
        const size_t vl = sizeof(T) == 4 ? __riscv_vsetvl_e32m4(cols - col) : __riscv_vsetvl_e64m4(cols - col);
        const auto   y  = lhs_cols == 1 ? IntegerLeftScalar<Op>(lhs[0], LoadInteger(rhs + col, vl), vl) :
                          rhs_cols == 1 ? IntegerOp<Op>(LoadInteger(lhs + col, vl), rhs[0], vl) :
                                          IntegerOp<Op>(LoadInteger(lhs + col, vl), LoadInteger(rhs + col, vl), vl);
        if constexpr (std::is_same_v<T, int32_t>) {
            __riscv_vse32_v_i32m4(out + col, y, vl);
        } else {
            __riscv_vse64_v_i64m4(out + col, y, vl);
        }
        col += static_cast<int64_t>(vl);
    }
}

template <typename T> void CheckNonZeroDivisorRowRvv(const T * rhs, int64_t count, const char * error) {
    if (count == 1) {
        if (rhs[0] == 0) {
            throw std::invalid_argument(error);
        }
        return;
    }
#define CHECK_ZERO_ROW(TYPE, BITS, SUFFIX, MASK)                                 \
    if constexpr (std::is_same_v<T, TYPE>) {                                     \
        for (int64_t col = 0; col < count;) {                                    \
            const size_t vl = __riscv_vsetvl_e##BITS##m4(count - col);           \
            const auto   vb = __riscv_vle##BITS##_v_##SUFFIX##m4(rhs + col, vl); \
            const auto   zr = __riscv_vmseq_vx_##SUFFIX##m4_##MASK(vb, 0, vl);   \
            if (__riscv_vfirst_m_##MASK(zr, vl) >= 0) {                          \
                throw std::invalid_argument(error);                              \
            }                                                                    \
            col += static_cast<int64_t>(vl);                                     \
        }                                                                        \
    }
    CHECK_ZERO_ROW(int8_t, 8, i8, b2)
    else CHECK_ZERO_ROW(uint8_t, 8, u8, b2) else CHECK_ZERO_ROW(int16_t, 16, i16, b4) else CHECK_ZERO_ROW(
        uint16_t, 16, u16, b4) else CHECK_ZERO_ROW(int32_t, 32, i32,
                                                   b8) else CHECK_ZERO_ROW(uint32_t, 32, u32,
                                                                           b8) else CHECK_ZERO_ROW(int64_t, 64, i64,
                                                                                                   b16) else {
        static_assert(std::is_same_v<T, uint64_t>);
        for (int64_t col = 0; col < count;) {
            const size_t vl = __riscv_vsetvl_e64m4(count - col);
            const auto   vb = __riscv_vle64_v_u64m4(rhs + col, vl);
            const auto   zr = __riscv_vmseq_vx_u64m4_b16(vb, 0, vl);
            if (__riscv_vfirst_m_b16(zr, vl) >= 0) {
                throw std::invalid_argument(error);
            }
            col += static_cast<int64_t>(vl);
        }
    }
#undef CHECK_ZERO_ROW
}

template <typename T, spe_binary_op op>
void ModIntRowRvv(const T * lhs, const T * rhs, T * out, int64_t lhs_cols, int64_t rhs_cols, int64_t cols) {
#define MOD_SIGNED_ROW(TYPE, BITS, SUFFIX, MASK)                                                                 \
    if constexpr (std::is_same_v<T, TYPE>) {                                                                     \
        for (int64_t col = 0; col < cols;) {                                                                     \
            const size_t     vl = __riscv_vsetvl_e##BITS##m4(cols - col);                                        \
            const auto       va = lhs_cols == 1 ? __riscv_vmv_v_x_##SUFFIX##m4(lhs[0], vl) :                     \
                                                  __riscv_vle##BITS##_v_##SUFFIX##m4(lhs + col, vl);             \
            vint##BITS##m4_t vr;                                                                                 \
            if (rhs_cols == 1) {                                                                                 \
                const TYPE b = rhs[0];                                                                           \
                vr           = __riscv_vrem_vx_##SUFFIX##m4(va, b, vl);                                          \
                if constexpr (op == spe_binary_op::ModFloor) {                                                   \
                    const auto nz = __riscv_vmsne_vx_##SUFFIX##m4_##MASK(vr, 0, vl);                             \
                    const auto diff_sg =                                                                         \
                        __riscv_vmslt_vx_##SUFFIX##m4_##MASK(__riscv_vxor_vx_##SUFFIX##m4(vr, b, vl), 0, vl);    \
                    const auto fix = __riscv_vmand_mm_##MASK(nz, diff_sg, vl);                                   \
                    vr = __riscv_vmerge_vvm_##SUFFIX##m4(vr, __riscv_vadd_vx_##SUFFIX##m4(vr, b, vl), fix, vl);  \
                }                                                                                                \
            } else {                                                                                             \
                const auto vb = __riscv_vle##BITS##_v_##SUFFIX##m4(rhs + col, vl);                               \
                vr            = __riscv_vrem_vv_##SUFFIX##m4(va, vb, vl);                                        \
                if constexpr (op == spe_binary_op::ModFloor) {                                                   \
                    const auto nz = __riscv_vmsne_vx_##SUFFIX##m4_##MASK(vr, 0, vl);                             \
                    const auto diff_sg =                                                                         \
                        __riscv_vmslt_vx_##SUFFIX##m4_##MASK(__riscv_vxor_vv_##SUFFIX##m4(vr, vb, vl), 0, vl);   \
                    const auto fix = __riscv_vmand_mm_##MASK(nz, diff_sg, vl);                                   \
                    vr = __riscv_vmerge_vvm_##SUFFIX##m4(vr, __riscv_vadd_vv_##SUFFIX##m4(vr, vb, vl), fix, vl); \
                }                                                                                                \
            }                                                                                                    \
            __riscv_vse##BITS##_v_##SUFFIX##m4(out + col, vr, vl);                                               \
            col += static_cast<int64_t>(vl);                                                                     \
        }                                                                                                        \
    }
#define MOD_UNSIGNED_ROW(TYPE, BITS, SUFFIX)                                                          \
    if constexpr (std::is_same_v<T, TYPE>) {                                                          \
        for (int64_t col = 0; col < cols;) {                                                          \
            const size_t      vl = __riscv_vsetvl_e##BITS##m4(cols - col);                            \
            const auto        va = lhs_cols == 1 ? __riscv_vmv_v_x_##SUFFIX##m4(lhs[0], vl) :         \
                                                   __riscv_vle##BITS##_v_##SUFFIX##m4(lhs + col, vl); \
            vuint##BITS##m4_t vr;                                                                     \
            if (rhs_cols == 1) {                                                                      \
                vr = __riscv_vremu_vx_##SUFFIX##m4(va, rhs[0], vl);                                   \
            } else {                                                                                  \
                const auto vb = __riscv_vle##BITS##_v_##SUFFIX##m4(rhs + col, vl);                    \
                vr            = __riscv_vremu_vv_##SUFFIX##m4(va, vb, vl);                            \
            }                                                                                         \
            __riscv_vse##BITS##_v_##SUFFIX##m4(out + col, vr, vl);                                    \
            col += static_cast<int64_t>(vl);                                                          \
        }                                                                                             \
    }

    MOD_SIGNED_ROW(int8_t, 8, i8, b2)
    else MOD_UNSIGNED_ROW(uint8_t, 8, u8) else MOD_SIGNED_ROW(int16_t, 16, i16, b4) else MOD_UNSIGNED_ROW(
        uint16_t, 16,
        u16) else MOD_SIGNED_ROW(int32_t, 32, i32,
                                 b8) else MOD_UNSIGNED_ROW(uint32_t, 32,
                                                           u32) else MOD_SIGNED_ROW(int64_t, 64, i64,
                                                                                    b16) else MOD_UNSIGNED_ROW(uint64_t,
                                                                                                               64, u64)

#undef MOD_UNSIGNED_ROW
#undef MOD_SIGNED_ROW
}

}  // namespace

template <typename L, typename R, typename O, spe_binary_op op>
void spe_binary_2d(void *  lhs,
                   int64_t lhs_offset,
                   int64_t lhs_stride,
                   void *  rhs,
                   int64_t rhs_offset,
                   int64_t rhs_stride,
                   void *  out,
                   int64_t out_offset,
                   int64_t out_stride,
                   int64_t x0,
                   int64_t x1,
                   int64_t x2,
                   int64_t x3) {
    if constexpr (op == spe_binary_op::GegluErf || op == spe_binary_op::GegluTanh || op == spe_binary_op::Swiglu) {
        if (x0 < 0 || x1 < 0 || x2 < 0 || x3 < 0) {
            throw std::invalid_argument("negative pointwise extent");
        }
        if (x0 != x2 || x1 != x3) {
            if constexpr (op == spe_binary_op::Swiglu) {
                throw std::invalid_argument("SwiGLU requires identical input shapes without broadcasting");
            } else {
                throw std::invalid_argument("GeGLU requires identical input shapes without broadcasting");
            }
        }
        if (spekernel_ext::pointwise_detail::Empty(x0, x1)) {
            return;
        }
        const auto * lhs_ptr = spekernel_ext::pointwise_detail::Row<L>(lhs, lhs_offset, lhs_stride, 0);
        const auto * rhs_ptr = spekernel_ext::pointwise_detail::Row<R>(rhs, rhs_offset, rhs_stride, 0);
        auto *       out_ptr = spekernel_ext::pointwise_detail::Row<O>(out, out_offset, out_stride, 0);
        if constexpr (std::is_same_v<L, float>) {
            if constexpr (op == spe_binary_op::GegluErf) {
                _spe_binary_f32f32f32_geglu_erf_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr,
                                                   out_stride);
            } else if constexpr (op == spe_binary_op::GegluTanh) {
                _spe_binary_f32f32f32_geglu_tanh_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr,
                                                    out_stride);
            } else {
                _spe_binary_f32f32f32_swiglu_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr, out_stride);
            }
        } else {
            static_assert(std::is_same_v<L, _spe_fp16_>);
            if constexpr (op == spe_binary_op::GegluErf) {
                _spe_binary_f16f16f16_geglu_erf_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr,
                                                   out_stride);
            } else if constexpr (op == spe_binary_op::GegluTanh) {
                _spe_binary_f16f16f16_geglu_tanh_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr,
                                                    out_stride);
            } else {
                _spe_binary_f16f16f16_swiglu_2d(x0, x1, lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, out_ptr, out_stride);
            }
        }
        return;
    }
    const int64_t rows = spekernel_ext::pointwise_detail::BroadcastExtent(x0, x2);
    const int64_t cols = spekernel_ext::pointwise_detail::BroadcastExtent(x1, x3);
    if (spekernel_ext::pointwise_detail::Empty(rows, cols)) {
        return;
    }
    constexpr bool integer = std::is_integral_v<L> && std::is_same_v<L, R> && std::is_same_v<L, O>;
    constexpr bool modulo  = op == spe_binary_op::ModFloor || op == spe_binary_op::ModTrunc;
    if constexpr (integer && (modulo || op == spe_binary_op::DIV)) {
        for (int64_t r = 0; r < x2; ++r) {
            const auto * rhs_ptr = spekernel_ext::pointwise_detail::Row<R>(rhs, rhs_offset, rhs_stride, r);
            CheckNonZeroDivisorRowRvv(rhs_ptr, x3, modulo ? "Integer modulo by zero" : "Integer division by zero");
        }
    }
    for (int64_t row = 0; row < rows; ++row) {
        const auto * lhs_ptr = spekernel_ext::pointwise_detail::Row<L>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
        const auto * rhs_ptr = spekernel_ext::pointwise_detail::Row<R>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
        auto *       out_ptr = spekernel_ext::pointwise_detail::Row<O>(out, out_offset, out_stride, row);
        if constexpr (integer && modulo) {
            ModIntRowRvv<L, op>(lhs_ptr, rhs_ptr, out_ptr, x1, x3, cols);
        } else if constexpr (integer) {
            IntegerRow<L, op>(lhs_ptr, rhs_ptr, out_ptr, x1, x3, cols);
        } else if constexpr (std::is_same_v<L, R> && std::is_same_v<L, O>) {
            if constexpr (op == spe_binary_op::ModTrunc) {
                FloatModRow(lhs_ptr, rhs_ptr, out_ptr, x1, x3, cols);
            } else {
                BinaryRow<L, op>(lhs_ptr, rhs_ptr, out_ptr, x1, x3, cols);
            }
        } else {
            static_assert(std::is_same_v<L, float> && std::is_same_v<R, float> && std::is_same_v<O, _spe_fp16_> &&
                          op == spe_binary_op::MUL);
            if (x3 == 1) {
                _spe_binary_f32f32f16_mul_vf(cols, lhs_ptr, rhs_ptr[0], out_ptr);
            } else if (x1 == 1) {
                _spe_binary_f32f32f16_mul_vf(cols, rhs_ptr, lhs_ptr[0], out_ptr);
            } else {
                // Legacy has no mixed-type vv kernel. Use the ext scalar
                // semantics (double intermediate) for this missing direction.
                for (int64_t col = 0; col < cols; ++col) {
                    out_ptr[col] =
                        static_cast<O>(static_cast<double>(lhs_ptr[col]) * static_cast<double>(rhs_ptr[col]));
                }
            }
        }
    }
}

#define INSTANTIATE_BINARY(L, R, O, OP)                                                                          \
    template void spe_binary_2d<L, R, O, spe_binary_op::OP>(void *, int64_t, int64_t, void *, int64_t, int64_t,  \
                                                            void *, int64_t, int64_t, int64_t, int64_t, int64_t, \
                                                            int64_t);
#define INSTANTIATE_ARITHMETIC(T)    \
    INSTANTIATE_BINARY(T, T, T, ADD) \
    INSTANTIATE_BINARY(T, T, T, SUB) \
    INSTANTIATE_BINARY(T, T, T, MUL) \
    INSTANTIATE_BINARY(T, T, T, DIV)

INSTANTIATE_ARITHMETIC(int32_t)
INSTANTIATE_ARITHMETIC(int64_t)

#define INSTANTIATE_SAME(T)                \
    INSTANTIATE_ARITHMETIC(T)              \
    INSTANTIATE_BINARY(T, T, T, ModTrunc)  \
    INSTANTIATE_BINARY(T, T, T, MUL_ADD)   \
    INSTANTIATE_BINARY(T, T, T, POW)       \
    INSTANTIATE_BINARY(T, T, T, PReLU)     \
    INSTANTIATE_BINARY(T, T, T, GegluErf)  \
    INSTANTIATE_BINARY(T, T, T, GegluTanh) \
    INSTANTIATE_BINARY(T, T, T, Swiglu)

INSTANTIATE_SAME(float)
INSTANTIATE_SAME(_spe_fp16_)
INSTANTIATE_BINARY(float, float, _spe_fp16_, MUL)

#define INSTANTIATE_MOD_INT(T)            \
    INSTANTIATE_BINARY(T, T, T, ModFloor) \
    INSTANTIATE_BINARY(T, T, T, ModTrunc)

INSTANTIATE_MOD_INT(int8_t)
INSTANTIATE_MOD_INT(uint8_t)
INSTANTIATE_MOD_INT(int16_t)
INSTANTIATE_MOD_INT(uint16_t)
INSTANTIATE_MOD_INT(int32_t)
INSTANTIATE_MOD_INT(uint32_t)
INSTANTIATE_MOD_INT(int64_t)
INSTANTIATE_MOD_INT(uint64_t)

#undef INSTANTIATE_MOD_INT
#undef INSTANTIATE_SAME
#undef INSTANTIATE_ARITHMETIC
#undef INSTANTIATE_BINARY

}  // namespace mlir::speir::spekernel_ext::rvv
