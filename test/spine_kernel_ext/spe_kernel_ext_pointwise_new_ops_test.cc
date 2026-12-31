// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace mlir::speir::spekernel;
namespace ext = mlir::speir::spekernel_ext;
using namespace cinn::backends;

template <auto Fn, SpeKernelScope scope = SpeKernelScope::kSpeKernel>
void VerifyExported(SpeKernelNs ns, SpeKernelArch expected_arch) {
    EXPECT_EQ(ns.scope, scope);
    EXPECT_EQ(ns.arch, expected_arch);
    EXPECT_NE(reinterpret_cast<uintptr_t>(Fn), uintptr_t{ 0 });
}

template <typename T> void ExpectExactValue(T expected, T actual) {
    if constexpr (std::is_integral_v<T>) {
        EXPECT_EQ(expected, actual);
    } else {
        const double e = static_cast<double>(expected);
        const double a = static_cast<double>(actual);
        if (std::isnan(e)) {
            EXPECT_TRUE(std::isnan(a));
        } else {
            EXPECT_EQ(e, a);
        }
    }
}

template <typename T> void ExpectExactWithSign(T expected, T actual) {
    const double e = static_cast<double>(expected);
    const double a = static_cast<double>(actual);
    if (std::isnan(e)) {
        EXPECT_TRUE(std::isnan(a));
    } else {
        EXPECT_EQ(e, a);
        if (e == 0.0) {
            EXPECT_EQ(std::signbit(e), std::signbit(a));
        }
    }
}

double RefRoundRne(double x) {
    if (!std::isfinite(x) || x == 0.0) {
        return x;
    }
    const double ax = std::fabs(x);
    if (ax >= 4503599627370496.0) {
        return x;
    }
    const double fl = std::floor(ax);
    const double fr = ax - fl;
    double       r  = fl;
    if (fr > 0.5 || (fr == 0.5 && (static_cast<uint64_t>(fl) & 1ULL) != 0ULL)) {
        r += 1.0;
    }
    return std::copysign(r, x);
}

template <typename T> T RefShrink(T x, float bias, float lambd) {
    const float v = static_cast<float>(x);
    if (v < -lambd) {
        return static_cast<T>(v + bias);
    }
    if (v > lambd) {
        return static_cast<T>(v - bias);
    }
    return static_cast<T>(0.0f);
}

template <typename T> T RefSign(T x) {
    if constexpr (std::is_integral_v<T>) {
        if constexpr (std::is_unsigned_v<T>) {
            return x > 0 ? T{ 1 } : T{ 0 };
        } else {
            return x > 0 ? T{ 1 } : (x < 0 ? T{ -1 } : T{ 0 });
        }
    } else {
        const double d = static_cast<double>(x);
        return static_cast<T>(d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0));
    }
}

template <typename T, spe_binary_op op> T RefIntMod(T a, T b) {
    if constexpr (std::is_signed_v<T>) {
        if (a == std::numeric_limits<T>::min() && b == T{ -1 }) {
            return T{ 0 };
        }
        T r = static_cast<T>(a % b);
        if constexpr (op == spe_binary_op::ModFloor) {
            if (r != 0 && ((r < 0) != (b < 0))) {
                r = static_cast<T>(r + b);
            }
        }
        return r;
    } else {
        return static_cast<T>(a % b);
    }
}

template <typename T, spe_nary_op op> T RefExtremum(T a, T b) {
    if constexpr (std::is_integral_v<T>) {
        return op == spe_nary_op::Max ? (a > b ? a : b) : (a < b ? a : b);
    } else {
        const float fa = static_cast<float>(a);
        const float fb = static_cast<float>(b);
        if (std::isnan(fa)) {
            return a;
        }
        if (std::isnan(fb)) {
            return b;
        }
        if (fa == fb) {
            return op == spe_nary_op::Max ? (std::signbit(fa) ? b : a) : (std::signbit(fa) ? a : b);
        }
        return op == spe_nary_op::Max ? (fa > fb ? a : b) : (fa < fb ? a : b);
    }
}

template <spe_unary_op Op> double UnaryMathReference(double x, double alpha = 1.0) {
    if constexpr (Op == spe_unary_op::Softplus) {
        return std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
    } else if constexpr (Op == spe_unary_op::Celu) {
        return std::max(0.0, x) + std::min(0.0, alpha * (std::exp(x / alpha) - 1.0));
    } else if constexpr (Op == spe_unary_op::Tan) {
        return std::tan(x);
    } else if constexpr (Op == spe_unary_op::Sinh) {
        return std::sinh(x);
    } else if constexpr (Op == spe_unary_op::Cosh) {
        return std::cosh(x);
    } else if constexpr (Op == spe_unary_op::Log1p) {
        return std::log1p(x);
    } else if constexpr (Op == spe_unary_op::Expm1) {
        return std::expm1(x);
    } else if constexpr (Op == spe_unary_op::Round) {
        return RefRoundRne(x);
    } else if constexpr (Op == spe_unary_op::Floor) {
        return std::floor(x);
    } else if constexpr (Op == spe_unary_op::Ceil) {
        return std::ceil(x);
    } else {
        static_assert(Op == spe_unary_op::Softsign);
        return x / (1.0 + std::abs(x));
    }
}

template <typename T, bool RVV, spe_unary_op Op = spe_unary_op::Round> void RunRoundTest() {
    SCOPED_TRACE(static_cast<int>(Op));
    auto fn = &scalar::spe_unary_2d<T, T, Op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_unary_2d<T, T, Op>;
    }
#endif
    const float    inf = std::numeric_limits<float>::infinity();
    const float    nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<T> specials{
        static_cast<T>(-3.5f),  static_cast<T>(-2.5f), static_cast<T>(-1.5f),   static_cast<T>(-0.5f),
        static_cast<T>(-0.25f), static_cast<T>(-0.0f), static_cast<T>(0.0f),    static_cast<T>(0.25f),
        static_cast<T>(0.5f),   static_cast<T>(1.5f),  static_cast<T>(2.5f),    static_cast<T>(3.5f),
        static_cast<T>(4.5f),   static_cast<T>(-4.5f), static_cast<T>(1023.5f), static_cast<T>(-1023.5f),
        static_cast<T>(inf),    static_cast<T>(-inf),  static_cast<T>(nan),
    };
    if constexpr (std::is_same_v<T, float>) {
        specials.push_back(-0x1p-149f);
        specials.push_back(0x1p-149f);
        specials.push_back(-8388607.5f);
        specials.push_back(8388607.5f);
        specials.push_back(8388608.0f);
        specials.push_back(-8388608.0f);
        specials.push_back(16777216.0f);
        specials.push_back(1e20f);
    } else {
        specials.push_back(static_cast<T>(-0x1p-24f));
        specials.push_back(static_cast<T>(0x1p-24f));
        specials.push_back(static_cast<T>(65504.0f));
        specials.push_back(static_cast<T>(-65504.0f));
    }
    constexpr int64_t rows = 3, cols = 137, ip = cols + 5, opitch = cols + 9;
    const T           sentinel = static_cast<T>(42.0f);
    std::vector<T>    in(rows * ip + 7, sentinel);
    std::vector<T>    out(rows * opitch + 11, sentinel);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            if (static_cast<size_t>(c) < specials.size()) {
                in[3 + r * ip + c] = specials[static_cast<size_t>(c)];
            } else {
                in[3 + r * ip + c] = static_cast<T>(-32.0f + static_cast<float>(c) * 0.25f);
            }
        }
    }

    const int saved_round = std::fegetround();
    for (int mode : { FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO }) {
        std::fesetround(mode);
        std::fill(out.begin(), out.end(), sentinel);
        fn(in.data(), 3 * sizeof(T), ip * sizeof(T), out.data(), 5 * sizeof(T), opitch * sizeof(T), rows, cols,
           nullptr);
        EXPECT_EQ(std::fegetround(), mode);
        std::fesetround(FE_TONEAREST);
        for (size_t idx = 0; idx < out.size(); ++idx) {
            const int64_t off = static_cast<int64_t>(idx) - 5;
            if (off >= 0 && off / opitch < rows && off % opitch < cols) {
                const int64_t r   = off / opitch;
                const int64_t c   = off % opitch;
                const T       exp = static_cast<T>(UnaryMathReference<Op>(static_cast<double>(in[3 + r * ip + c])));
                ExpectExactWithSign(exp, out[idx]);
            } else {
                ExpectExactValue(sentinel, out[idx]);
            }
        }
    }
    std::fesetround(saved_round);

    // In-place alias test.
    std::vector<T> inplace = in;
    fn(inplace.data(), 3 * sizeof(T), ip * sizeof(T), inplace.data(), 3 * sizeof(T), ip * sizeof(T), rows, cols,
       nullptr);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const T exp = static_cast<T>(UnaryMathReference<Op>(static_cast<double>(in[3 + r * ip + c])));
            ExpectExactWithSign(exp, inplace[3 + r * ip + c]);
        }
    }
}

template <typename T, bool RVV> void RunSignTest() {
    auto fn = &scalar::spe_unary_2d<T, T, spe_unary_op::Sign>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_unary_2d<T, T, spe_unary_op::Sign>;
    }
#endif
    constexpr int64_t rows = 2, cols = 131, ip = cols + 5, opitch = cols + 7;
    const T           sentinel = static_cast<T>(77);
    std::vector<T>    in(rows * ip + 9, sentinel);
    std::vector<T>    out(rows * opitch + 9, sentinel);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            T v{};
            if constexpr (std::is_integral_v<T>) {
                if (c == 0) {
                    v = std::numeric_limits<T>::min();
                } else if (c == 1) {
                    v = std::numeric_limits<T>::max();
                } else if (c == 2) {
                    v = T{ 0 };
                } else if (c == 3) {
                    v = T{ 1 };
                } else if constexpr (std::is_signed_v<T>) {
                    v = static_cast<T>((c % 11) - 5);
                } else {
                    v = static_cast<T>(c % 7);
                }
            } else {
                const float inf = std::numeric_limits<float>::infinity();
                const float nan = std::numeric_limits<float>::quiet_NaN();
                if (c == 0) {
                    v = static_cast<T>(0.0f);
                } else if (c == 1) {
                    v = static_cast<T>(-0.0f);
                } else if (c == 2) {
                    v = static_cast<T>(nan);
                } else if (c == 3) {
                    v = static_cast<T>(inf);
                } else if (c == 4) {
                    v = static_cast<T>(-inf);
                } else {
                    v = static_cast<T>((c % 9) - 4) * static_cast<T>(0.5f);
                }
            }
            in[2 + r * ip + c] = v;
        }
    }
    fn(in.data(), 2 * sizeof(T), ip * sizeof(T), out.data(), 4 * sizeof(T), opitch * sizeof(T), rows, cols, nullptr);
    for (size_t idx = 0; idx < out.size(); ++idx) {
        const int64_t off = static_cast<int64_t>(idx) - 4;
        if (off >= 0 && off / opitch < rows && off % opitch < cols) {
            const int64_t r = off / opitch;
            const int64_t c = off % opitch;
            ExpectExactValue(RefSign(in[2 + r * ip + c]), out[idx]);
        } else {
            ExpectExactValue(sentinel, out[idx]);
        }
    }
}

template <typename T, bool RVV> void RunThresholdedReluTest() {
    auto fn = &scalar::spe_unary_2d<T, T, spe_unary_op::ThresholdedRelu>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_unary_2d<T, T, spe_unary_op::ThresholdedRelu>;
    }
#endif
    constexpr int64_t rows = 2, cols = 139, ip = cols + 3, opitch = cols + 5;
    const T           sentinel = static_cast<T>(19.0f);
    std::vector<T>    in(rows * ip + 8, sentinel);
    std::vector<T>    out(rows * opitch + 8, sentinel);
    const float       inf = std::numeric_limits<float>::infinity();
    const float       nan = std::numeric_limits<float>::quiet_NaN();
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            T v = static_cast<T>(-3.0f + static_cast<float>(c % 25) * 0.25f);
            if (c == 0) {
                v = static_cast<T>(1.0f);
            } else if (c == 1) {
                v = static_cast<T>(nan);
            } else if (c == 2) {
                v = static_cast<T>(inf);
            } else if (c == 3) {
                v = static_cast<T>(-inf);
            }
            in[2 + r * ip + c] = v;
        }
    }
    // Check default config == nullptr (alpha = 1.0f) and explicit configs.
    for (const float alpha : { 1.0f, -0.5f, 0.0f, 2.25f }) {
        spe_unary_config cfg{};
        cfg.parameters.ThresholdedRelu.alpha = alpha;
        void * cfg_ptr                       = (alpha == 1.0f) ? nullptr : &cfg;
        std::fill(out.begin(), out.end(), sentinel);
        fn(in.data(), 2 * sizeof(T), ip * sizeof(T), out.data(), 3 * sizeof(T), opitch * sizeof(T), rows, cols,
           cfg_ptr);
        for (size_t idx = 0; idx < out.size(); ++idx) {
            const int64_t off = static_cast<int64_t>(idx) - 3;
            if (off >= 0 && off / opitch < rows && off % opitch < cols) {
                const int64_t r   = off / opitch;
                const int64_t c   = off % opitch;
                const T       x   = in[2 + r * ip + c];
                const T       exp = static_cast<float>(x) > alpha ? x : static_cast<T>(0.0f);
                ExpectExactValue(exp, out[idx]);
            } else {
                ExpectExactValue(sentinel, out[idx]);
            }
        }
    }
}

template <typename T, bool RVV> void RunShrinkTest() {
    auto fn = &scalar::spe_unary_2d<T, T, spe_unary_op::Shrink>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_unary_2d<T, T, spe_unary_op::Shrink>;
    }
#endif
    constexpr int64_t rows = 2, cols = 133, ip = cols + 5, opitch = cols + 7;
    const T           sentinel = static_cast<T>(55);
    std::vector<T>    in(rows * ip + 9, sentinel);
    std::vector<T>    out(rows * opitch + 9, sentinel);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            if constexpr (std::is_integral_v<T>) {
                if constexpr (std::is_signed_v<T>) {
                    in[2 + r * ip + c] = static_cast<T>((c % 19) - 9);
                } else {
                    in[2 + r * ip + c] = static_cast<T>(c % 15);
                }
            } else {
                if (c == 0) {
                    in[2 + r * ip + c] = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
                } else if (c == 1) {
                    in[2 + r * ip + c] = static_cast<T>(std::numeric_limits<float>::infinity());
                } else if (c == 2) {
                    in[2 + r * ip + c] = static_cast<T>(-std::numeric_limits<float>::infinity());
                } else {
                    in[2 + r * ip + c] = static_cast<T>(-4.0f + static_cast<float>(c % 33) * 0.25f);
                }
            }
        }
    }
    const std::array<std::pair<float, float>, 3> cases{
        std::make_pair(0.0f, 0.5f),
        std::make_pair(1.0f, 2.0f),
        std::make_pair(0.5f, 1.5f),
    };
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const float      bias  = std::is_unsigned_v<T> ? std::min(cases[ci].first, cases[ci].second) : cases[ci].first;
        const float      lambd = cases[ci].second;
        spe_unary_config cfg{};
        cfg.parameters.Shrink.bias  = bias;
        cfg.parameters.Shrink.lambd = lambd;
        void * cfg_ptr              = (ci == 0) ? nullptr : &cfg;
        std::fill(out.begin(), out.end(), sentinel);
        fn(in.data(), 2 * sizeof(T), ip * sizeof(T), out.data(), 3 * sizeof(T), opitch * sizeof(T), rows, cols,
           cfg_ptr);
        for (size_t idx = 0; idx < out.size(); ++idx) {
            const int64_t off = static_cast<int64_t>(idx) - 3;
            if (off >= 0 && off / opitch < rows && off % opitch < cols) {
                const int64_t r = off / opitch;
                const int64_t c = off % opitch;
                ExpectExactValue(RefShrink(in[2 + r * ip + c], bias, lambd), out[idx]);
            } else {
                ExpectExactValue(sentinel, out[idx]);
            }
        }
    }
}

template <typename T, bool RVV> void RunMishTest() {
    auto fn = &scalar::spe_unary_2d<T, T, spe_unary_op::Mish>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_unary_2d<T, T, spe_unary_op::Mish>;
    }
#endif
    const float    inf = std::numeric_limits<float>::infinity();
    const float    nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<T> vals{
        static_cast<T>(0.0f),    static_cast<T>(-0.0f),    static_cast<T>(1e-4f), static_cast<T>(-1e-4f),
        static_cast<T>(0.5f),    static_cast<T>(-0.5f),    static_cast<T>(1.0f),  static_cast<T>(-1.0f),
        static_cast<T>(2.0f),    static_cast<T>(-2.0f),    static_cast<T>(10.0f), static_cast<T>(-10.0f),
        static_cast<T>(20.0f),   static_cast<T>(-20.0f),   static_cast<T>(50.0f), static_cast<T>(-50.0f),
        static_cast<T>(87.0f),   static_cast<T>(-87.0f),   static_cast<T>(90.0f), static_cast<T>(-90.0f),
        static_cast<T>(1000.0f), static_cast<T>(-1000.0f), static_cast<T>(inf),   static_cast<T>(-inf),
        static_cast<T>(nan),
    };
    for (int i = -120; i <= 120; ++i) {
        vals.push_back(static_cast<T>(static_cast<float>(i) * 0.125f));
    }
    const int64_t  cols = static_cast<int64_t>(vals.size()), ip = cols + 5, opitch = cols + 7;
    const T        sentinel = static_cast<T>(99.0f);
    std::vector<T> in(2 * ip + 6, sentinel);
    std::vector<T> out(2 * opitch + 6, sentinel);
    for (int64_t r = 0; r < 2; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            in[2 + r * ip + c] = vals[static_cast<size_t>(c)];
        }
    }
    fn(in.data(), 2 * sizeof(T), ip * sizeof(T), out.data(), 3 * sizeof(T), opitch * sizeof(T), 2, cols, nullptr);
    for (size_t idx = 0; idx < out.size(); ++idx) {
        const int64_t off = static_cast<int64_t>(idx) - 3;
        if (off >= 0 && off / opitch < 2 && off % opitch < cols) {
            const int64_t r   = off / opitch;
            const int64_t c   = off % opitch;
            const double  x   = static_cast<double>(in[2 + r * ip + c]);
            const double  sp  = std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
            const double  exp = static_cast<double>(static_cast<T>(x * std::tanh(sp)));
            const double  act = static_cast<double>(out[idx]);
            if (std::isnan(exp)) {
                EXPECT_TRUE(std::isnan(act));
            } else if (std::isinf(exp)) {
                EXPECT_EQ(exp, act);
            } else {
                const double tol = std::is_same_v<T, float> ? (1e-5 * std::max(1.0, std::abs(exp))) :
                                                              (2e-3 * std::max(1.0, std::abs(exp)));
                EXPECT_NEAR(exp, act, tol);
            }
        } else {
            ExpectExactValue(sentinel, out[idx]);
        }
    }
}

template <typename T, spe_binary_op Op> T RefIntegerBinary(T a, T b) {
    if constexpr (Op == spe_binary_op::ModFloor || Op == spe_binary_op::ModTrunc) {
        return RefIntMod<T, Op>(a, b);
    } else {
        // Evaluate in a wider signed type before reducing to the destination width.
        const __int128     x = a, y = b;
        const __int128     wide  = Op == spe_binary_op::ADD ? x + y :
                                   Op == spe_binary_op::SUB ? x - y :
                                   Op == spe_binary_op::MUL ? x * y :
                                                              x / y;
        constexpr __int128 range = __int128{ 1 } << (sizeof(T) * 8);
        const auto         low   = wide % range;
        return static_cast<T>(low >= range / 2 ? low - range : low < -range / 2 ? low + range : low);
    }
}

template <typename T, spe_binary_op op, bool RVV> void RunIntBinaryTest() {
    SCOPED_TRACE(static_cast<int>(op));
    auto fn = &scalar::spe_binary_2d<T, T, T, op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_binary_2d<T, T, T, op>;
    }
#endif
    constexpr int64_t rows = 3, cols = 135, lp = cols + 5, rp = cols + 7, opitch = cols + 9;
    const T           sentinel = static_cast<T>(33);
    std::vector<T>    lhs(rows * lp + 9, sentinel);
    std::vector<T>    rhs(rows * rp + 9, sentinel);
    std::vector<T>    out(rows * opitch + 9, sentinel);

    const auto fill_inputs = [&](int64_t lr, int64_t lc, int64_t rr, int64_t rc) {
        std::fill(lhs.begin(), lhs.end(), sentinel);
        std::fill(rhs.begin(), rhs.end(), sentinel);
        for (int64_t r = 0; r < lr; ++r) {
            for (int64_t c = 0; c < lc; ++c) {
                if constexpr (std::is_signed_v<T>) {
                    if (r == 0 && c == 0) {
                        lhs[2 + r * lp + c] = std::numeric_limits<T>::min();
                    } else if (r == 0 && c == 1) {
                        lhs[2 + r * lp + c] = std::numeric_limits<T>::max();
                    } else if (sizeof(T) == 8 && c == 2) {
                        lhs[2 + r * lp + c] = static_cast<T>((int64_t{ 1 } << 53) + 1);
                    } else {
                        lhs[2 + r * lp + c] = static_cast<T>(((c + 3 * r) % 23) - 11);
                    }
                } else {
                    lhs[2 + r * lp + c] = static_cast<T>((c + 5 * r) % 29);
                }
            }
        }
        for (int64_t r = 0; r < rr; ++r) {
            for (int64_t c = 0; c < rc; ++c) {
                if constexpr (std::is_signed_v<T>) {
                    if (r == 0 && c == 0) {
                        rhs[3 + r * rp + c] = T{ -1 };
                    } else {
                        int v               = static_cast<int>(((c + 2 * r) % 9) - 4);
                        rhs[3 + r * rp + c] = static_cast<T>(v == 0 ? 3 : v);
                    }
                } else {
                    rhs[3 + r * rp + c] = static_cast<T>(1 + ((c + 2 * r) % 7));
                }
            }
        }
    };

    const std::array<std::array<int64_t, 4>, 5> shapes{
        std::array<int64_t, 4>{ rows, cols, rows, cols },
         std::array<int64_t, 4>{ rows, cols, rows, 1    },
        std::array<int64_t, 4>{ rows, 1,    rows, cols },
         std::array<int64_t, 4>{ rows, 1,    1,    cols },
        std::array<int64_t, 4>{ 1,    cols, rows, 1    },
    };
    for (const auto [lr, lc, rr, rc] : shapes) {
        fill_inputs(lr, lc, rr, rc);
        std::fill(out.begin(), out.end(), sentinel);
        fn(lhs.data(), 2 * sizeof(T), lp * sizeof(T), rhs.data(), 3 * sizeof(T), rp * sizeof(T), out.data(),
           4 * sizeof(T), opitch * sizeof(T), lr, lc, rr, rc);
        for (size_t idx = 0; idx < out.size(); ++idx) {
            const int64_t off = static_cast<int64_t>(idx) - 4;
            if (off >= 0 && off / opitch < rows && off % opitch < cols) {
                const int64_t r   = off / opitch;
                const int64_t c   = off % opitch;
                const T       a   = lhs[2 + (lr == 1 ? 0 : r) * lp + (lc == 1 ? 0 : c)];
                const T       b   = rhs[3 + (rr == 1 ? 0 : r) * rp + (rc == 1 ? 0 : c)];
                const T       exp = RefIntegerBinary<T, op>(a, b);
                EXPECT_EQ(exp, out[idx]);
            } else {
                EXPECT_EQ(sentinel, out[idx]);
            }
        }

        // Either complete, unbroadcast operand may alias the output.
        for (const bool left : { true, false }) {
            if (left ? (lr != rows || lc != cols) : (rr != rows || rc != cols)) {
                continue;
            }
            auto          alias    = left ? lhs : rhs;
            auto          expected = alias;
            const int64_t offset = left ? 2 : 3, pitch = left ? lp : rp;
            for (int64_t r = 0; r < rows; ++r) {
                std::copy_n(out.data() + 4 + r * opitch, cols, expected.data() + offset + r * pitch);
            }
            fn(left ? alias.data() : lhs.data(), 2 * sizeof(T), lp * sizeof(T), left ? rhs.data() : alias.data(),
               3 * sizeof(T), rp * sizeof(T), alias.data(), offset * sizeof(T), pitch * sizeof(T), lr, lc, rr, rc);
            EXPECT_EQ(expected, alias);
        }
    }
    std::fill(out.begin(), out.end(), sentinel);
    if constexpr (op == spe_binary_op::DIV || op == spe_binary_op::ModFloor || op == spe_binary_op::ModTrunc) {
        // Even a zero at the end of the last row must be found before writing.
        for (int64_t width : { cols, int64_t{ 1 } }) {
            fill_inputs(rows, cols, rows, width);
            rhs[3 + (rows - 1) * rp + width - 1] = T{ 0 };
            const auto original                  = lhs;
            EXPECT_THROW(fn(lhs.data(), 2 * sizeof(T), lp * sizeof(T), rhs.data(), 3 * sizeof(T), rp * sizeof(T),
                            lhs.data(), 2 * sizeof(T), lp * sizeof(T), rows, cols, rows, width),
                         std::invalid_argument);
            EXPECT_EQ(original, lhs);
        }
    }

    // Empty geometry touches nothing.
    fn(lhs.data(), 2 * sizeof(T), lp * sizeof(T), rhs.data(), 3 * sizeof(T), rp * sizeof(T), out.data(), 4 * sizeof(T),
       opitch * sizeof(T), 0, cols, 1, cols);
    for (const T v : out) {
        EXPECT_EQ(sentinel, v);
    }
}

template <typename U, ext::spe_bitwise_op op, bool RVV> void RunBitShiftTest() {
    auto fn = &ext::scalar::spe_bitwise_binary_2d<U, op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &ext::rvv::spe_bitwise_binary_2d<U, op>;
    }
#endif
    constexpr U       kBitWidth = static_cast<U>(sizeof(U) * 8);
    constexpr int64_t rows = 3, cols = 139, lp = cols + 5, rp = cols + 7, opitch = cols + 9;
    const U           sentinel = static_cast<U>(0xA5);
    std::vector<U>    lhs(rows * lp + 9, sentinel);
    std::vector<U>    rhs(rows * rp + 9, sentinel);
    std::vector<U>    out(rows * opitch + 9, sentinel);

    const std::array<U, 8> shift_samples{
        U{ 0 },
        U{ 1 },
        static_cast<U>(kBitWidth / 2),
        static_cast<U>(kBitWidth - 1),
        kBitWidth,
        static_cast<U>(kBitWidth + 1),
        static_cast<U>(kBitWidth + 7),
        std::numeric_limits<U>::max(),
    };

    const auto run_shape = [&](int64_t lr, int64_t lc, int64_t rr, int64_t rc, U fixed_shift) {
        std::fill(lhs.begin(), lhs.end(), sentinel);
        std::fill(rhs.begin(), rhs.end(), sentinel);
        for (int64_t r = 0; r < lr; ++r) {
            for (int64_t c = 0; c < lc; ++c) {
                lhs[2 + r * lp + c] = static_cast<U>(
                    (static_cast<uint64_t>(0x123456789ABCDEF1ULL) ^ static_cast<uint64_t>(c * 37 + r * 13)));
            }
        }
        for (int64_t r = 0; r < rr; ++r) {
            for (int64_t c = 0; c < rc; ++c) {
                rhs[3 + r * rp + c] =
                    rc == 1 ? fixed_shift : shift_samples[static_cast<size_t>((c + r) % shift_samples.size())];
            }
        }
        std::fill(out.begin(), out.end(), sentinel);
        fn(lhs.data(), 2 * sizeof(U), lp * sizeof(U), rhs.data(), 3 * sizeof(U), rp * sizeof(U), out.data(),
           4 * sizeof(U), opitch * sizeof(U), lr, lc, rr, rc);
        for (size_t idx = 0; idx < out.size(); ++idx) {
            const int64_t off = static_cast<int64_t>(idx) - 4;
            if (off >= 0 && off / opitch < rows && off % opitch < cols) {
                const int64_t r   = off / opitch;
                const int64_t c   = off % opitch;
                const U       a   = lhs[2 + (lr == 1 ? 0 : r) * lp + (lc == 1 ? 0 : c)];
                const U       b   = rhs[3 + (rr == 1 ? 0 : r) * rp + (rc == 1 ? 0 : c)];
                const U       exp = b >= kBitWidth ? U{ 0 } :
                                                     (op == ext::spe_bitwise_op::ShiftLeft ? static_cast<U>(a << b) :
                                                                                             static_cast<U>(a >> b));
                EXPECT_EQ(exp, out[idx]);
            } else {
                EXPECT_EQ(sentinel, out[idx]);
            }
        }
    };

    run_shape(rows, cols, rows, cols, U{ 0 });
    run_shape(rows, cols, rows, 1, U{ 3 });
    run_shape(rows, cols, rows, 1, kBitWidth);
    run_shape(rows, 1, rows, cols, U{ 0 });
    run_shape(rows, 1, 1, cols, U{ 0 });
    run_shape(1, cols, rows, 1, static_cast<U>(kBitWidth - 1));
}

template <typename T, spe_nary_op op, bool RVV> void RunNaryTest() {
    auto fn = &ext::scalar::spe_nary_2d<T, op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &ext::rvv::spe_nary_2d<T, op>;
    }
#endif
    constexpr int64_t rows = 3, cols = 131, opitch = cols + 9;
    const T           sentinel = static_cast<T>(42);

    // Test N = 1, 2, 5 (mixed 2D broadcast), and 19 (> 16 inline stack buffer).
    for (const int64_t num_inputs : { int64_t{ 1 }, int64_t{ 2 }, int64_t{ 5 }, int64_t{ 19 } }) {
        std::vector<std::vector<T>> buffers(static_cast<size_t>(num_inputs));
        std::vector<const void *>   ptrs(static_cast<size_t>(num_inputs));
        std::vector<int64_t>        offsets(static_cast<size_t>(num_inputs));
        std::vector<int64_t>        strides(static_cast<size_t>(num_inputs));
        std::vector<int64_t>        in_rows(static_cast<size_t>(num_inputs));
        std::vector<int64_t>        in_cols(static_cast<size_t>(num_inputs));

        for (int64_t k = 0; k < num_inputs; ++k) {
            const int64_t r_k     = (num_inputs == 1 || k == 0 || k % 4 == 1) ? rows : 1;
            const int64_t c_k     = (num_inputs == 1 || k == 0 || k % 4 == 2) ? cols : 1;
            const int64_t pitch_k = c_k + 3 + (k % 4);
            const int64_t off_k   = 1 + (k % 3);
            buffers[static_cast<size_t>(k)].assign(static_cast<size_t>(r_k * pitch_k + off_k + 4), sentinel);
            for (int64_t r = 0; r < r_k; ++r) {
                for (int64_t c = 0; c < c_k; ++c) {
                    T v{};
                    if constexpr (std::is_integral_v<T>) {
                        if constexpr (std::is_signed_v<T>) {
                            v = static_cast<T>(((c + 3 * r + 7 * k) % 29) - 14);
                        } else {
                            v = static_cast<T>((c + 3 * r + 7 * k) % 29);
                        }
                    } else {
                        v = static_cast<T>(-4.0f + static_cast<float>((c + 5 * r + 3 * k) % 33) * 0.25f);
                    }
                    buffers[static_cast<size_t>(k)][static_cast<size_t>(off_k + r * pitch_k + c)] = v;
                }
            }
            ptrs[static_cast<size_t>(k)]    = buffers[static_cast<size_t>(k)].data();
            offsets[static_cast<size_t>(k)] = off_k * static_cast<int64_t>(sizeof(T));
            strides[static_cast<size_t>(k)] = pitch_k * static_cast<int64_t>(sizeof(T));
            in_rows[static_cast<size_t>(k)] = r_k;
            in_cols[static_cast<size_t>(k)] = c_k;
        }

        std::vector<T> out(static_cast<size_t>(rows * opitch + 11), sentinel);
        fn(ptrs.data(), offsets.data(), strides.data(), in_rows.data(), in_cols.data(), num_inputs, out.data(),
           5 * static_cast<int64_t>(sizeof(T)), opitch * static_cast<int64_t>(sizeof(T)), rows, cols);

        for (size_t idx = 0; idx < out.size(); ++idx) {
            const int64_t off = static_cast<int64_t>(idx) - 5;
            if (off >= 0 && off / opitch < rows && off % opitch < cols) {
                const int64_t r = off / opitch;
                const int64_t c = off % opitch;
                if constexpr (op == spe_nary_op::Sum || op == spe_nary_op::Mean) {
                    float acc = 0.0f;
                    for (int64_t k = 0; k < num_inputs; ++k) {
                        const int64_t pk = strides[static_cast<size_t>(k)] / static_cast<int64_t>(sizeof(T));
                        const int64_t ok = offsets[static_cast<size_t>(k)] / static_cast<int64_t>(sizeof(T));
                        const int64_t rr = in_rows[static_cast<size_t>(k)] == 1 ? 0 : r;
                        const int64_t cc = in_cols[static_cast<size_t>(k)] == 1 ? 0 : c;
                        acc +=
                            static_cast<float>(buffers[static_cast<size_t>(k)][static_cast<size_t>(ok + rr * pk + cc)]);
                    }
                    if constexpr (op == spe_nary_op::Mean) {
                        acc /= static_cast<float>(num_inputs);
                    }
                    ExpectExactValue(static_cast<T>(acc), out[idx]);
                } else {
                    const int64_t p0 = strides[0] / static_cast<int64_t>(sizeof(T));
                    const int64_t o0 = offsets[0] / static_cast<int64_t>(sizeof(T));
                    T             acc =
                        buffers[0]
                               [static_cast<size_t>(o0 + (in_rows[0] == 1 ? 0 : r) * p0 + (in_cols[0] == 1 ? 0 : c))];
                    for (int64_t k = 1; k < num_inputs; ++k) {
                        const int64_t pk = strides[static_cast<size_t>(k)] / static_cast<int64_t>(sizeof(T));
                        const int64_t ok = offsets[static_cast<size_t>(k)] / static_cast<int64_t>(sizeof(T));
                        const int64_t rr = in_rows[static_cast<size_t>(k)] == 1 ? 0 : r;
                        const int64_t cc = in_cols[static_cast<size_t>(k)] == 1 ? 0 : c;
                        acc              = RefExtremum<T, op>(
                            acc, buffers[static_cast<size_t>(k)][static_cast<size_t>(ok + rr * pk + cc)]);
                    }
                    ExpectExactValue(acc, out[idx]);
                }
            } else {
                ExpectExactValue(sentinel, out[idx]);
            }
        }

        // Exact in-place alias with inputs[0] (non-broadcast).
        if (num_inputs == 5) {
            std::vector<T> inplace = buffers[0];
            ptrs[0]                = inplace.data();
            fn(ptrs.data(), offsets.data(), strides.data(), in_rows.data(), in_cols.data(), num_inputs, inplace.data(),
               offsets[0], strides[0], rows, cols);
            const int64_t p0 = strides[0] / static_cast<int64_t>(sizeof(T));
            const int64_t o0 = offsets[0] / static_cast<int64_t>(sizeof(T));
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    ExpectExactValue(out[static_cast<size_t>(5 + r * opitch + c)],
                                     inplace[static_cast<size_t>(o0 + r * p0 + c)]);
                }
            }
        }
    }

    // Empty geometry touches nothing, invalid arguments throw.
    std::vector<T> dummy(4, sentinel);
    const void *   ptrs_1[1]    = { dummy.data() };
    const int64_t  offsets_1[1] = { 0 };
    const int64_t  strides_1[1] = { static_cast<int64_t>(4 * sizeof(T)) };
    const int64_t  rows_0[1]    = { 0 };
    const int64_t  cols_4[1]    = { 4 };
    const int64_t  rows_bad[1]  = { 2 };
    fn(ptrs_1, offsets_1, strides_1, rows_0, cols_4, 1, dummy.data(), 0, 4 * sizeof(T), 0, 4);
    for (const T v : dummy) {
        ExpectExactValue(sentinel, v);
    }
    EXPECT_THROW(fn(ptrs_1, offsets_1, strides_1, rows_bad, cols_4, 1, dummy.data(), 0, 4 * sizeof(T), 3, 4),
                 std::invalid_argument);
    EXPECT_THROW(fn(ptrs_1, offsets_1, strides_1, rows_0, cols_4, 0, dummy.data(), 0, 4 * sizeof(T), 1, 4),
                 std::invalid_argument);
    EXPECT_THROW(fn(nullptr, offsets_1, strides_1, rows_0, cols_4, 1, dummy.data(), 0, 4 * sizeof(T), 1, 4),
                 std::invalid_argument);
}

template <typename T, spe_nary_op op, bool RVV> void RunFloatExtremumNanAndSignedZeroTest() {
    auto fn = &ext::scalar::spe_nary_2d<T, op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &ext::rvv::spe_nary_2d<T, op>;
    }
#endif
    const T        nan = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
    const T        inf = static_cast<T>(std::numeric_limits<float>::infinity());
    std::vector<T> a{ nan, static_cast<T>(1.0f), static_cast<T>(-0.0f), static_cast<T>(0.0f),
                      inf, static_cast<T>(-inf), static_cast<T>(2.0f),  static_cast<T>(-3.0f) };
    std::vector<T> b{ static_cast<T>(5.0f), nan,
                      static_cast<T>(0.0f), static_cast<T>(-0.0f),
                      static_cast<T>(1.0f), static_cast<T>(1.0f),
                      static_cast<T>(3.0f), static_cast<T>(-2.0f) };
    std::vector<T> c{ static_cast<T>(2.0f),
                      static_cast<T>(2.0f),
                      static_cast<T>(-0.0f),
                      static_cast<T>(0.0f),
                      static_cast<T>(0.0f),
                      static_cast<T>(0.0f),
                      nan,
                      static_cast<T>(-4.0f) };
    std::vector<T> out(a.size(), static_cast<T>(0.0f));
    const void *   ptrs[3]    = { a.data(), b.data(), c.data() };
    const int64_t  offsets[3] = { 0, 0, 0 };
    const int64_t strides[3] = { static_cast<int64_t>(a.size() * sizeof(T)), static_cast<int64_t>(b.size() * sizeof(T)),
                                 static_cast<int64_t>(c.size() * sizeof(T)) };
    const int64_t in_rows[3] = { 1, 1, 1 };
    const int64_t in_cols[3] = { static_cast<int64_t>(a.size()), static_cast<int64_t>(b.size()),
                                 static_cast<int64_t>(c.size()) };
    fn(ptrs, offsets, strides, in_rows, in_cols, 3, out.data(), 0, strides[0], 1, static_cast<int64_t>(a.size()));
    for (size_t i = 0; i < a.size(); ++i) {
        const T exp = RefExtremum<T, op>(RefExtremum<T, op>(a[i], b[i]), c[i]);
        ExpectExactWithSign(exp, out[i]);
    }

    // Broadcast scalar NaN must propagate across every lane.
    std::vector<T> scalar_nan{ nan };
    const void *   ptrs_b[2]    = { a.data(), scalar_nan.data() };
    const int64_t  offsets_b[2] = { 0, 0 };
    const int64_t  strides_b[2] = { strides[0], static_cast<int64_t>(sizeof(T)) };
    const int64_t  rows_b[2]    = { 1, 1 };
    const int64_t  cols_b[2]    = { static_cast<int64_t>(a.size()), 1 };
    fn(ptrs_b, offsets_b, strides_b, rows_b, cols_b, 2, out.data(), 0, strides[0], 1, static_cast<int64_t>(a.size()));
    for (const T v : out) {
        EXPECT_TRUE(std::isnan(static_cast<double>(v)));
    }
}

TEST(Pointwise2DScalar, NewOpsArtifactSelectionAndSymbolRetention) {
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    const SpeKernelTarget rvv_target(rvv_arch.value, kSpeKernelRvv);
    const SpeKernelTarget cap0_target(rvv_arch.value, 0);

    // N-ary semantic IDs.
    EXPECT_EQ(SpeKernelNaryOpId("pd_op.sum_n"), static_cast<int>(spe_nary_op::Sum));
    EXPECT_EQ(SpeKernelNaryOpId("pd_op.mean_n"), static_cast<int>(spe_nary_op::Mean));
    EXPECT_EQ(SpeKernelNaryOpId("pd_op.max_n"), static_cast<int>(spe_nary_op::Max));
    EXPECT_EQ(SpeKernelNaryOpId("pd_op.min_n"), static_cast<int>(spe_nary_op::Min));
    EXPECT_EQ(SpeKernelNaryOpId("pd_op.sum"), static_cast<int>(spe_nary_op::NARY_NONE));

    // Keep the scalar fallback when the target or the build lacks RVV.
    for (const auto op :
         { spe_unary_op::Softplus, spe_unary_op::Expm1, spe_unary_op::Log1p, spe_unary_op::Round, spe_unary_op::Floor,
           spe_unary_op::Ceil, spe_unary_op::Softsign, spe_unary_op::Celu, spe_unary_op::Tan, spe_unary_op::Sinh,
           spe_unary_op::Cosh, spe_unary_op::Mish, spe_unary_op::ThresholdedRelu }) {
        for (const auto dt : { SpeKernelDType::kFloat32, SpeKernelDType::kFloat16 }) {
            EXPECT_TRUE(SupportsSpeUnary2D(int(dt), int(dt), int(op)));
            EXPECT_EQ(SelectSpeUnary2DNs(0, int(dt), int(dt), int(op)).arch, SpeKernelArch::kScalar);
            EXPECT_EQ(SelectSpeUnary2DNs(cap0_target, int(dt), int(dt), int(op)).arch, SpeKernelArch::kScalar);
            EXPECT_EQ(SelectSpeUnary2DNs(rvv_target, int(dt), int(dt), int(op)).arch, SpeKernelArch::kRvv);
        }
        EXPECT_FALSE(SupportsSpeUnary2D(int(SpeKernelDType::kFloat64), int(SpeKernelDType::kFloat64), int(op)));
        EXPECT_THROW(SelectSpeUnary2DNs(0, int(SpeKernelDType::kInt32), int(SpeKernelDType::kInt32), int(op)),
                     std::invalid_argument);
    }

    for (const auto op : { spe_unary_op::Abs, spe_unary_op::Erf }) {
        for (const auto dtype : { SpeKernelDType::kInt8, SpeKernelDType::kUInt8 }) {
            const int dt = int(dtype);
            EXPECT_EQ(SelectSpeUnary2DQuantizeNs(0, dt, dt, int(op)).arch, SpeKernelArch::kScalar);
            EXPECT_EQ(SelectSpeUnary2DQuantizeNs(cap0_target, dt, dt, int(op)).arch, SpeKernelArch::kScalar);
            EXPECT_EQ(SelectSpeUnary2DQuantizeNs(rvv_target, dt, dt, int(op)).arch, SpeKernelArch::kRvv);
        }
        EXPECT_THROW(
            SelectSpeUnary2DQuantizeNs(rvv_target, int(SpeKernelDType::kInt8), int(SpeKernelDType::kUInt8), int(op)),
            std::invalid_argument);
    }

    // 10-type unary ops: Sign, Shrink (scalar + RVV).
    const std::array<SpeKernelDType, 10> ten_types{
        SpeKernelDType::kFloat32, SpeKernelDType::kFloat16, SpeKernelDType::kInt8,  SpeKernelDType::kUInt8,
        SpeKernelDType::kInt16,   SpeKernelDType::kUInt16,  SpeKernelDType::kInt32, SpeKernelDType::kUInt32,
        SpeKernelDType::kInt64,   SpeKernelDType::kUInt64,
    };
    for (const auto op : { spe_unary_op::Sign, spe_unary_op::Shrink }) {
        for (const auto dt : ten_types) {
            EXPECT_TRUE(SupportsSpeUnary2D(int(dt), int(dt), int(op)));
            EXPECT_EQ(SelectSpeUnary2DNs(0, int(dt), int(dt), int(op)).arch, SpeKernelArch::kScalar);
            EXPECT_EQ(SelectSpeUnary2DNs(rvv_target, int(dt), int(dt), int(op)).arch, SpeKernelArch::kRvv);
        }
        EXPECT_FALSE(SupportsSpeUnary2D(int(SpeKernelDType::kFloat64), int(SpeKernelDType::kFloat64), int(op)));
        EXPECT_FALSE(SupportsSpeUnary2D(int(SpeKernelDType::kBool), int(SpeKernelDType::kBool), int(op)));
    }

    for (const auto dt : { SpeKernelDType::kInt32, SpeKernelDType::kInt64 }) {
        const auto select = [dt](SpeKernelTarget target, spe_binary_op op) {
            return SelectSpeBinary2DNs(target, int(dt), int(dt), int(dt), int(op)).arch;
        };
        for (const auto op : { spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL, spe_binary_op::DIV }) {
            EXPECT_EQ(select(rvv_target, op), SpeKernelArch::kRvv);
            EXPECT_EQ(select(cap0_target, op), SpeKernelArch::kScalar);
            EXPECT_EQ(select(0, op), SpeKernelArch::kScalar);
        }
        EXPECT_EQ(select(rvv_target, spe_binary_op::MUL_ADD), SpeKernelArch::kScalar);
        EXPECT_EQ(select(rvv_target, spe_binary_op::POW), SpeKernelArch::kScalar);
    }

    // ModFloor is integer-only. ModTrunc also supports same-type FP16/FP32.
    const std::array<SpeKernelDType, 8> int_types{
        SpeKernelDType::kInt8,  SpeKernelDType::kUInt8,  SpeKernelDType::kInt16, SpeKernelDType::kUInt16,
        SpeKernelDType::kInt32, SpeKernelDType::kUInt32, SpeKernelDType::kInt64, SpeKernelDType::kUInt64,
    };
    for (const auto dt : int_types) {
        EXPECT_TRUE(SupportsSpeBinary2D(int(dt), int(dt), int(dt), int(spe_binary_op::ModFloor)));
        EXPECT_EQ(SelectSpeBinary2DNs(rvv_target, int(dt), int(dt), int(dt), int(spe_binary_op::ModFloor)).arch,
                  SpeKernelArch::kRvv);
        EXPECT_TRUE(SupportsSpeBinary2D(int(dt), int(dt), int(dt), int(spe_binary_op::ModTrunc)));
        EXPECT_EQ(SelectSpeBinary2DNs(rvv_target, int(dt), int(dt), int(dt), int(spe_binary_op::ModTrunc)).arch,
                  SpeKernelArch::kRvv);
    }
    for (const auto dt : { SpeKernelDType::kFloat32, SpeKernelDType::kFloat16 }) {
        EXPECT_FALSE(SupportsSpeBinary2D(int(dt), int(dt), int(dt), int(spe_binary_op::ModFloor)));
        EXPECT_THROW(SelectSpeBinary2DNs(0, int(dt), int(dt), int(dt), int(spe_binary_op::ModFloor)),
                     std::invalid_argument);
        EXPECT_TRUE(SupportsSpeBinary2D(int(dt), int(dt), int(dt), int(spe_binary_op::ModTrunc)));
        EXPECT_EQ(SelectSpeBinary2DNs(rvv_target, int(dt), int(dt), int(dt), int(spe_binary_op::ModTrunc)).arch,
                  SpeKernelArch::kRvv);
        EXPECT_EQ(SelectSpeBinary2DNs(cap0_target, int(dt), int(dt), int(dt), int(spe_binary_op::ModTrunc)).arch,
                  SpeKernelArch::kScalar);
        EXPECT_EQ(SelectSpeBinary2DNs(0, int(dt), int(dt), int(dt), int(spe_binary_op::ModTrunc)).arch,
                  SpeKernelArch::kScalar);
    }
    EXPECT_FALSE(SupportsSpeBinary2D(int(SpeKernelDType::kFloat64), int(SpeKernelDType::kFloat64),
                                     int(SpeKernelDType::kFloat64), int(spe_binary_op::ModTrunc)));

    // BitShift (4 unsigned ints only, scalar + RVV).
    for (const auto op : { ext::spe_bitwise_op::ShiftLeft, ext::spe_bitwise_op::ShiftRight }) {
        for (const auto dt :
             { SpeKernelDType::kUInt8, SpeKernelDType::kUInt16, SpeKernelDType::kUInt32, SpeKernelDType::kUInt64 }) {
            EXPECT_EQ(SelectSpeBitwiseBinary2DNs(0, int(dt), int(op)).arch, SpeKernelArch::kScalar);
            EXPECT_EQ(SelectSpeBitwiseBinary2DNs(rvv_target, int(dt), int(op)).arch, SpeKernelArch::kRvv);
        }
        for (const auto bad_dt : { SpeKernelDType::kInt8, SpeKernelDType::kInt16, SpeKernelDType::kInt32,
                                   SpeKernelDType::kInt64, SpeKernelDType::kFloat32, SpeKernelDType::kBool }) {
            EXPECT_THROW(SelectSpeBitwiseBinary2DNs(0, int(bad_dt), int(op)), std::invalid_argument);
        }
    }

    // N-ary (Sum/Mean: f16/f32; Max/Min: 10 types; scalar + RVV).
    for (const auto op : { spe_nary_op::Sum, spe_nary_op::Mean }) {
        for (const auto dt : { SpeKernelDType::kFloat32, SpeKernelDType::kFloat16 }) {
            EXPECT_TRUE(SupportsSpeNary2D(int(dt), int(op)));
            EXPECT_EQ(SelectSpeNary2DNs(0, int(dt), int(op)).arch, SpeKernelArch::kScalar);
            EXPECT_EQ(SelectSpeNary2DNs(rvv_target, int(dt), int(op)).arch, SpeKernelArch::kRvv);
        }
        EXPECT_FALSE(SupportsSpeNary2D(int(SpeKernelDType::kInt32), int(op)));
        EXPECT_FALSE(SupportsSpeNary2D(int(SpeKernelDType::kFloat64), int(op)));
        EXPECT_THROW(SelectSpeNary2DNs(0, int(SpeKernelDType::kInt32), int(op)), std::invalid_argument);
    }
    for (const auto op : { spe_nary_op::Max, spe_nary_op::Min }) {
        for (const auto dt : ten_types) {
            EXPECT_TRUE(SupportsSpeNary2D(int(dt), int(op)));
            EXPECT_EQ(SelectSpeNary2DNs(0, int(dt), int(op)).arch, SpeKernelArch::kScalar);
            EXPECT_EQ(SelectSpeNary2DNs(rvv_target, int(dt), int(op)).arch, SpeKernelArch::kRvv);
        }
        EXPECT_FALSE(SupportsSpeNary2D(int(SpeKernelDType::kFloat64), int(op)));
        EXPECT_FALSE(SupportsSpeNary2D(int(SpeKernelDType::kBool), int(op)));
    }
    EXPECT_THROW(SelectSpeNary2DNs(0, int(SpeKernelDType::kFloat32), int(spe_nary_op::NARY_NONE)),
                 std::invalid_argument);

    // Verify scalar symbols are retained in libspacemit_core.
    VerifyExported<&scalar::spe_unary_2d<float, float, spe_unary_op::Expm1>>(
        SelectSpeUnary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32), int(spe_unary_op::Expm1)),
        SpeKernelArch::kScalar);
    VerifyExported<&scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Log1p>>(
        SelectSpeUnary2DNs(0, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16), int(spe_unary_op::Log1p)),
        SpeKernelArch::kScalar);
    VerifyExported<&scalar::spe_binary_2d<float, float, float, spe_binary_op::ModTrunc>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::ModTrunc)),
        SpeKernelArch::kScalar);
    VerifyExported<&ext::scalar::spe_bitwise_binary_2d<uint64_t, ext::spe_bitwise_op::ShiftLeft>,
                   SpeKernelScope::kSpeKernelExt>(
        SelectSpeBitwiseBinary2DNs(0, int(SpeKernelDType::kUInt64), int(ext::spe_bitwise_op::ShiftLeft)),
        SpeKernelArch::kScalar);
    VerifyExported<&ext::scalar::spe_nary_2d<float, spe_nary_op::Sum>, SpeKernelScope::kSpeKernelExt>(
        SelectSpeNary2DNs(0, int(SpeKernelDType::kFloat32), int(spe_nary_op::Sum)), SpeKernelArch::kScalar);
    VerifyExported<&ext::scalar::spe_nary_2d<int64_t, spe_nary_op::Max>, SpeKernelScope::kSpeKernelExt>(
        SelectSpeNary2DNs(0, int(SpeKernelDType::kInt64), int(spe_nary_op::Max)), SpeKernelArch::kScalar);
}

TEST(Pointwise2DScalar, Expm1AndLog1pAccuracyAndBoundaries) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    {
        std::array<float, 10> in{ -1e-7f, 1e-7f, -0.0f, 0.0f, 1.0f, -1.0f, 10.0f, inf, -inf, nan };
        std::array<float, 10> out{};
        scalar::spe_unary_2d<float, float, spe_unary_op::Expm1>(in.data(), 0, sizeof(in), out.data(), 0, sizeof(out), 1,
                                                                in.size(), nullptr);
        for (size_t i = 0; i < in.size(); ++i) {
            ExpectExactWithSign(static_cast<float>(std::expm1(static_cast<double>(in[i]))), out[i]);
        }
        // Small |x| must avoid exp(x)-1 cancellation.
        EXPECT_NEAR(out[0], -1e-7f, 1e-13f);
        EXPECT_NEAR(out[1], 1e-7f, 1e-13f);
    }
    {
        std::array<float, 10> in{ -1e-7f, 1e-7f, -0.0f, 0.0f, 1.0f, -0.5f, -1.0f, -2.0f, inf, nan };
        std::array<float, 10> out{};
        scalar::spe_unary_2d<float, float, spe_unary_op::Log1p>(in.data(), 0, sizeof(in), out.data(), 0, sizeof(out), 1,
                                                                in.size(), nullptr);
        for (size_t i = 0; i < in.size(); ++i) {
            ExpectExactWithSign(static_cast<float>(std::log1p(static_cast<double>(in[i]))), out[i]);
        }
        EXPECT_NEAR(out[0], -1e-7f, 1e-13f);
        EXPECT_NEAR(out[1], 1e-7f, 1e-13f);
    }
    {
        std::array<_spe_fp16_, 6> in{ static_cast<_spe_fp16_>(1e-3f), static_cast<_spe_fp16_>(-1e-3f),
                                      static_cast<_spe_fp16_>(0.0f),  static_cast<_spe_fp16_>(-0.0f),
                                      static_cast<_spe_fp16_>(2.0f),  static_cast<_spe_fp16_>(nan) };
        std::array<_spe_fp16_, 6> out_e, out_l;
        out_e.fill(static_cast<_spe_fp16_>(0.0f));
        out_l.fill(static_cast<_spe_fp16_>(0.0f));
        scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Expm1>(in.data(), 0, sizeof(in), out_e.data(), 0,
                                                                          sizeof(out_e), 1, in.size(), nullptr);
        scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Log1p>(in.data(), 0, sizeof(in), out_l.data(), 0,
                                                                          sizeof(out_l), 1, in.size(), nullptr);
        for (size_t i = 0; i < in.size(); ++i) {
            ExpectExactWithSign(static_cast<_spe_fp16_>(std::expm1(static_cast<double>(in[i]))), out_e[i]);
            ExpectExactWithSign(static_cast<_spe_fp16_>(std::log1p(static_cast<double>(in[i]))), out_l[i]);
        }
    }
}

TEST(Pointwise2DScalar, NewUnaryKernels) {
    RunRoundTest<float, false>();
    RunRoundTest<_spe_fp16_, false>();
    RunThresholdedReluTest<float, false>();
    RunThresholdedReluTest<_spe_fp16_, false>();
    RunMishTest<float, false>();
    RunMishTest<_spe_fp16_, false>();

    RunSignTest<float, false>();
    RunSignTest<_spe_fp16_, false>();
    RunSignTest<int8_t, false>();
    RunSignTest<uint8_t, false>();
    RunSignTest<int16_t, false>();
    RunSignTest<uint16_t, false>();
    RunSignTest<int32_t, false>();
    RunSignTest<uint32_t, false>();
    RunSignTest<int64_t, false>();
    RunSignTest<uint64_t, false>();

    RunShrinkTest<float, false>();
    RunShrinkTest<_spe_fp16_, false>();
    RunShrinkTest<int8_t, false>();
    RunShrinkTest<uint8_t, false>();
    RunShrinkTest<int16_t, false>();
    RunShrinkTest<uint16_t, false>();
    RunShrinkTest<int32_t, false>();
    RunShrinkTest<uint32_t, false>();
    RunShrinkTest<int64_t, false>();
    RunShrinkTest<uint64_t, false>();
}

template <typename T, bool RVV> void RunSignedArithmetic() {
    RunIntBinaryTest<T, spe_binary_op::ADD, RVV>();
    RunIntBinaryTest<T, spe_binary_op::SUB, RVV>();
    RunIntBinaryTest<T, spe_binary_op::MUL, RVV>();
    RunIntBinaryTest<T, spe_binary_op::DIV, RVV>();
}

TEST(Pointwise2DScalar, SignedArithmetic) {
    RunSignedArithmetic<int32_t, false>();
    RunSignedArithmetic<int64_t, false>();
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, SignedArithmetic) {
    RunSignedArithmetic<int32_t, true>();
    RunSignedArithmetic<int64_t, true>();
}
#endif

TEST(Pointwise2DScalar, ModAndBitShiftKernels) {
    RunIntBinaryTest<int8_t, spe_binary_op::ModFloor, false>();
    RunIntBinaryTest<uint8_t, spe_binary_op::ModFloor, false>();
    RunIntBinaryTest<int16_t, spe_binary_op::ModFloor, false>();
    RunIntBinaryTest<uint16_t, spe_binary_op::ModFloor, false>();
    RunIntBinaryTest<int32_t, spe_binary_op::ModFloor, false>();
    RunIntBinaryTest<uint32_t, spe_binary_op::ModFloor, false>();
    RunIntBinaryTest<int64_t, spe_binary_op::ModFloor, false>();
    RunIntBinaryTest<uint64_t, spe_binary_op::ModFloor, false>();

    RunIntBinaryTest<int8_t, spe_binary_op::ModTrunc, false>();
    RunIntBinaryTest<uint8_t, spe_binary_op::ModTrunc, false>();
    RunIntBinaryTest<int16_t, spe_binary_op::ModTrunc, false>();
    RunIntBinaryTest<uint16_t, spe_binary_op::ModTrunc, false>();
    RunIntBinaryTest<int32_t, spe_binary_op::ModTrunc, false>();
    RunIntBinaryTest<uint32_t, spe_binary_op::ModTrunc, false>();
    RunIntBinaryTest<int64_t, spe_binary_op::ModTrunc, false>();
    RunIntBinaryTest<uint64_t, spe_binary_op::ModTrunc, false>();

    // Float ModTrunc (fmod=1).
    const float          inf = std::numeric_limits<float>::infinity();
    std::array<float, 8> fa{ 5.3f, -5.3f, 5.3f, -5.3f, 2.0f, inf, 2.0f, -0.0f };
    std::array<float, 8> fb{ 2.0f, 2.0f, -2.0f, -2.0f, 0.0f, 2.0f, inf, 2.0f };
    std::array<float, 8> fo{};
    scalar::spe_binary_2d<float, float, float, spe_binary_op::ModTrunc>(
        fa.data(), 0, sizeof(fa), fb.data(), 0, sizeof(fb), fo.data(), 0, sizeof(fo), 1, fa.size(), 1, fb.size());
    for (size_t i = 0; i < fa.size(); ++i) {
        ExpectExactWithSign(std::fmod(fa[i], fb[i]), fo[i]);
    }
    std::array<_spe_fp16_, 4> ha{ static_cast<_spe_fp16_>(5.5f), static_cast<_spe_fp16_>(-5.5f),
                                  static_cast<_spe_fp16_>(5.5f), static_cast<_spe_fp16_>(-5.5f) };
    std::array<_spe_fp16_, 4> hb{ static_cast<_spe_fp16_>(2.0f), static_cast<_spe_fp16_>(2.0f),
                                  static_cast<_spe_fp16_>(-2.0f), static_cast<_spe_fp16_>(-2.0f) };
    std::array<_spe_fp16_, 4> ho;
    ho.fill(static_cast<_spe_fp16_>(0.0f));
    scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::ModTrunc>(
        ha.data(), 0, sizeof(ha), hb.data(), 0, sizeof(hb), ho.data(), 0, sizeof(ho), 1, ha.size(), 1, hb.size());
    for (size_t i = 0; i < ha.size(); ++i) {
        ExpectExactWithSign(static_cast<_spe_fp16_>(std::fmod(static_cast<float>(ha[i]), static_cast<float>(hb[i]))),
                            ho[i]);
    }

    RunBitShiftTest<uint8_t, ext::spe_bitwise_op::ShiftLeft, false>();
    RunBitShiftTest<uint16_t, ext::spe_bitwise_op::ShiftLeft, false>();
    RunBitShiftTest<uint32_t, ext::spe_bitwise_op::ShiftLeft, false>();
    RunBitShiftTest<uint64_t, ext::spe_bitwise_op::ShiftLeft, false>();
    RunBitShiftTest<uint8_t, ext::spe_bitwise_op::ShiftRight, false>();
    RunBitShiftTest<uint16_t, ext::spe_bitwise_op::ShiftRight, false>();
    RunBitShiftTest<uint32_t, ext::spe_bitwise_op::ShiftRight, false>();
    RunBitShiftTest<uint64_t, ext::spe_bitwise_op::ShiftRight, false>();
}

TEST(Pointwise2DScalar, NaryKernels) {
    RunNaryTest<float, spe_nary_op::Sum, false>();
    RunNaryTest<_spe_fp16_, spe_nary_op::Sum, false>();
    RunNaryTest<float, spe_nary_op::Mean, false>();
    RunNaryTest<_spe_fp16_, spe_nary_op::Mean, false>();

    RunNaryTest<float, spe_nary_op::Max, false>();
    RunNaryTest<_spe_fp16_, spe_nary_op::Max, false>();
    RunNaryTest<int8_t, spe_nary_op::Max, false>();
    RunNaryTest<uint8_t, spe_nary_op::Max, false>();
    RunNaryTest<int16_t, spe_nary_op::Max, false>();
    RunNaryTest<uint16_t, spe_nary_op::Max, false>();
    RunNaryTest<int32_t, spe_nary_op::Max, false>();
    RunNaryTest<uint32_t, spe_nary_op::Max, false>();
    RunNaryTest<int64_t, spe_nary_op::Max, false>();
    RunNaryTest<uint64_t, spe_nary_op::Max, false>();

    RunNaryTest<float, spe_nary_op::Min, false>();
    RunNaryTest<_spe_fp16_, spe_nary_op::Min, false>();
    RunNaryTest<int8_t, spe_nary_op::Min, false>();
    RunNaryTest<uint8_t, spe_nary_op::Min, false>();
    RunNaryTest<int16_t, spe_nary_op::Min, false>();
    RunNaryTest<uint16_t, spe_nary_op::Min, false>();
    RunNaryTest<int32_t, spe_nary_op::Min, false>();
    RunNaryTest<uint32_t, spe_nary_op::Min, false>();
    RunNaryTest<int64_t, spe_nary_op::Min, false>();
    RunNaryTest<uint64_t, spe_nary_op::Min, false>();

    RunFloatExtremumNanAndSignedZeroTest<float, spe_nary_op::Max, false>();
    RunFloatExtremumNanAndSignedZeroTest<_spe_fp16_, spe_nary_op::Max, false>();
    RunFloatExtremumNanAndSignedZeroTest<float, spe_nary_op::Min, false>();
    RunFloatExtremumNanAndSignedZeroTest<_spe_fp16_, spe_nary_op::Min, false>();

    // FP16 Mean accumulates in FP32 so intermediate sum > 65504 does not overflow.
    std::array<_spe_fp16_, 4> big_h{ static_cast<_spe_fp16_>(20000.0f), static_cast<_spe_fp16_>(20000.0f),
                                     static_cast<_spe_fp16_>(20000.0f), static_cast<_spe_fp16_>(20000.0f) };
    std::array<_spe_fp16_, 4> out_h;
    out_h.fill(static_cast<_spe_fp16_>(0.0f));
    const void *  ptrs[5]    = { big_h.data(), big_h.data(), big_h.data(), big_h.data(), big_h.data() };
    const int64_t offsets[5] = { 0, 0, 0, 0, 0 };
    const int64_t strides[5] = { 8, 8, 8, 8, 8 };
    const int64_t rows[5]    = { 1, 1, 1, 1, 1 };
    const int64_t cols[5]    = { 4, 4, 4, 4, 4 };
    ext::scalar::spe_nary_2d<_spe_fp16_, spe_nary_op::Mean>(ptrs, offsets, strides, rows, cols, 5, out_h.data(), 0, 8,
                                                            1, 4);
    for (const auto v : out_h) {
        EXPECT_EQ(static_cast<float>(v), 20000.0f);
    }
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
template <typename T, spe_unary_op Op> void CheckFloatUnaryRows(float alpha = 1.f) {
    SCOPED_TRACE(static_cast<int>(Op));
    SCOPED_TRACE(alpha);
    spe_unary_config config{};
    config.op                    = Op;
    config.parameters.Celu.alpha = alpha;
    constexpr int64_t rows = 3, cols = 259, ip = cols + 3, op = cols + 7;
    const float       probes[] = { -INFINITY, -104.f, -103.9f, -100.f, -87.5f, -20.f, -17.33f, -17.328f, -2.f,
                                   std::nextafter(-1.f, -INFINITY), -1.f, std::nextafter(-1.f, 0.f), -0x1p-24f, -0x1p-149f,
                                   -0.f, 0.f, 0x1p-149f, 0x1p-24f, 0.34657359f, 0.41421356f, 1.f, 10.f, 88.72283f, 88.72284f,
                                   89.41598f, 89.41599f, -89.41598f, -89.41599f, 90.f, std::numeric_limits<float>::max(),
                                   INFINITY, NAN,
                                   // Adjacent floats around pi/2, distant poles and the reduction cutoff.
                                   0x1.921fb4p0f, 0x1.921fb6p0f, 0x1.921fb8p0f, -0x1.fb225p+15f, 0x1.f9cbe2p+7f,
                                   0x1.9a48dep+15f, 0x1.f9cbe2p+8f, 0x1.fffffep30f, 0x1p31f, 0x1.000002p31f, -0x1.000002p31f,
                                   -0x1p-25f, -0x1p-54f, -0x1p-55f,
                                   // Softsign rounds these to the same value with a widened denominator.
                                   16777216.f, 16777218.f, -16777216.f, -16777218.f,
                                   // Half inputs that can cross a rounding midpoint after FP32 evaluation.
                                   0x1.efp-10f, -0x1.0cp-14f, 0x1.80cp-8f, -0x1.7f4p-8f, 0x1.6ap-11f };
    std::vector<T>    input(1 + rows * ip, T(17));
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < cols; ++col) {
            const float x             = (col - 128) * (row == 0 ? 0.0078125f : row == 1 ? 0.125f : 0.75f);
            input[1 + row * ip + col] = T(x);
        }
    }
    std::copy(std::begin(probes), std::end(probes), input.begin() + 1);
    for (bool inplace : { false, true }) {
        const int64_t offset = inplace ? 1 : 2, pitch = inplace ? ip : op;
        auto          output = inplace ? input : std::vector<T>(offset + rows * pitch, T(17));
        rvv::spe_unary_2d<T, T, Op>(inplace ? output.data() : input.data(), sizeof(T), ip * sizeof(T), output.data(),
                                    offset * sizeof(T), pitch * sizeof(T), rows, cols,
                                    Op == spe_unary_op::Celu ? &config : nullptr);
        for (int64_t i = 0; i < static_cast<int64_t>(output.size()); ++i) {
            if (i < offset || (i - offset) % pitch >= cols) {
                ExpectExactValue(T(17), output[i]);
                continue;
            }
            const double x        = input[1 + (i - offset) / pitch * ip + (i - offset) % pitch];
            const T      ref      = T(UnaryMathReference<Op>(x, alpha));
            const bool   fallback = (Op == spe_unary_op::Tan && std::abs(x) > 0x1p31) ||
                                  (Op == spe_unary_op::Celu && (!(alpha > 0.f) || !std::isfinite(alpha)));
            if (fallback || Op == spe_unary_op::Softsign || sizeof(T) == 2 || !std::isfinite(double(ref)) || ref == 0) {
                ExpectExactWithSign(ref, output[i]);
            } else {
                const float lo = std::nextafter(float(ref), -INFINITY);
                const float hi = std::nextafter(float(ref), INFINITY);
                EXPECT_TRUE(std::isfinite(float(output[i]))) << x;
                EXPECT_GE(float(output[i]), std::nextafter(lo, -INFINITY)) << x;
                EXPECT_LE(float(output[i]), std::nextafter(hi, INFINITY)) << x;
            }
        }
    }
}

TEST(Pointwise2DRvv, SoftplusAvoidsDoubleRoundingInSubnormalTail) {
    float       x   = -0x1.63333ep+6f;
    const float ref = static_cast<float>(UnaryMathReference<spe_unary_op::Softplus>(x));
    rvv::spe_unary_2d<float, float, spe_unary_op::Softplus>(&x, 0, sizeof(x), &x, 0, sizeof(x), 1, 1, nullptr);
    EXPECT_EQ(ref, x);
}

template <spe_unary_op Op> void CheckAllHalfInputs(float alpha = 1.f) {
    SCOPED_TRACE(static_cast<int>(Op));
    SCOPED_TRACE(alpha);
    spe_unary_config config{};
    config.op                     = Op;
    config.parameters.Celu.alpha  = alpha;
    constexpr int64_t       count = 1 << 16;
    std::vector<_spe_fp16_> values(count);
    for (int64_t i = 0; i < count; ++i) {
        const auto bits = static_cast<uint16_t>(i);
        std::memcpy(&values[i], &bits, sizeof(bits));
    }
    const auto        input = values;
    constexpr int64_t pitch = count * sizeof(_spe_fp16_);
    rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, Op>(values.data(), 0, pitch, values.data(), 0, pitch, 1, count,
                                                  Op == spe_unary_op::Celu ? &config : nullptr);
    for (int64_t i = 0; i < count; ++i) {
        const auto ref = static_cast<_spe_fp16_>(UnaryMathReference<Op>(input[i], alpha));
        ExpectExactWithSign(ref, values[i]);
    }
}

TEST(Pointwise2DRvv, ExpLogHalfAllEncodings_Full) {
    CheckAllHalfInputs<spe_unary_op::Softplus>();
    CheckAllHalfInputs<spe_unary_op::Expm1>();
    CheckAllHalfInputs<spe_unary_op::Log1p>();
}

TEST(Pointwise2DRvv, ExpLogRangesAndInPlaceTails) {
    CheckFloatUnaryRows<float, spe_unary_op::Softplus>();
    CheckFloatUnaryRows<_spe_fp16_, spe_unary_op::Softplus>();
    CheckFloatUnaryRows<float, spe_unary_op::Expm1>();
    CheckFloatUnaryRows<_spe_fp16_, spe_unary_op::Expm1>();
    CheckFloatUnaryRows<float, spe_unary_op::Log1p>();
    CheckFloatUnaryRows<_spe_fp16_, spe_unary_op::Log1p>();
}

TEST(Pointwise2DRvv, FloorCeilRoundingModesAndSoftsignTails) {
    RunRoundTest<float, true, spe_unary_op::Floor>();
    RunRoundTest<_spe_fp16_, true, spe_unary_op::Floor>();
    RunRoundTest<float, true, spe_unary_op::Ceil>();
    RunRoundTest<_spe_fp16_, true, spe_unary_op::Ceil>();
    CheckFloatUnaryRows<float, spe_unary_op::Softsign>();
    CheckFloatUnaryRows<_spe_fp16_, spe_unary_op::Softsign>();
}

TEST(Pointwise2DRvv, FloorCeilSoftsignHalfAllEncodings_Full) {
    CheckAllHalfInputs<spe_unary_op::Floor>();
    CheckAllHalfInputs<spe_unary_op::Ceil>();
    // A denominator rounded to 1 would make the smallest nonzero inputs
    // survive truncation instead of rounding toward zero.
    const int saved = std::fegetround();
    for (int mode : { FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO }) {
        SCOPED_TRACE(mode);
        EXPECT_EQ(std::fesetround(mode), 0);
        CheckAllHalfInputs<spe_unary_op::Softsign>();
        EXPECT_EQ(std::fegetround(), mode);
    }
    std::fesetround(saved);
}

TEST(Pointwise2DRvv, CeluAndTrigRangesAndInPlaceTails) {
    for (const float alpha : { 1.f, .75f, .1f, 0x1p-100f, 0x1p60f, -1.f, 0.f, INFINITY, NAN }) {
        CheckFloatUnaryRows<float, spe_unary_op::Celu>(alpha);
        CheckFloatUnaryRows<_spe_fp16_, spe_unary_op::Celu>(alpha);
    }
    CheckFloatUnaryRows<float, spe_unary_op::Tan>();
    CheckFloatUnaryRows<_spe_fp16_, spe_unary_op::Tan>();
    CheckFloatUnaryRows<float, spe_unary_op::Sinh>();
    CheckFloatUnaryRows<_spe_fp16_, spe_unary_op::Sinh>();
    CheckFloatUnaryRows<float, spe_unary_op::Cosh>();
    CheckFloatUnaryRows<_spe_fp16_, spe_unary_op::Cosh>();
}

TEST(Pointwise2DRvv, CeluAndTrigHalfAllEncodings_Full) {
    for (const float alpha : { 1.f, .75f, .1f, 2.f }) {
        CheckAllHalfInputs<spe_unary_op::Celu>(alpha);
    }
    CheckAllHalfInputs<spe_unary_op::Tan>();
    CheckAllHalfInputs<spe_unary_op::Sinh>();
    CheckAllHalfInputs<spe_unary_op::Cosh>();
}

template <typename T, spe_unary_op Op> void CheckByteLookup() {
    constexpr int lo = std::numeric_limits<T>::lowest(), hi = std::numeric_limits<T>::max();
    const auto    fn = &rvv::spe_unary_2d_quantize<T, T, Op>;

    struct Encoding {
        float in_scale;
        int   in_zero;
        float out_scale;
        int   out_zero;
    };

    // Adding an odd zero point after rounding would change exact ties.
    // At code 25 the second case distinguishes erff from its vector approximation.
    const Encoding cases[] = {
        { .125f,                                    lo + 9,   .25f,                                     lo + 3   },
        { .03125f,                                  0,        0x1.ab9beep-3f,                           1        },
        { .0625f,                                   0,        .4f,                                      1        },
        { .03125f,                                  lo + 125, .0078125f,                                lo + 133 },
        { .1f,                                      hi,       .01f,                                     hi       },
        { 2.f,                                      lo,       1.e-30f,                                  lo       },
        { 1.e-36f,                                  hi,       1.e-36f,                                  hi       },
        { std::numeric_limits<float>::denorm_min(), lo,       std::numeric_limits<float>::denorm_min(), lo       }
    };
    constexpr int64_t rows = 3;
    for (int64_t cols : { 1, 17, 255, 256, 257, 517 }) {
        SCOPED_TRACE(cols);
        const int64_t  ip = cols + 7;
        std::vector<T> input(3 + rows * ip, T(41));
        for (int64_t r = 0; r < rows; ++r) {
            // Every 256 consecutive bytes visit every code, including signed -128.
            for (int64_t c = 0; c < cols; ++c) {
                input[3 + r * ip + c] = static_cast<T>(255 - 127 * r + 137 * c);
            }
        }
        for (const auto & e : cases) {
            SCOPED_TRACE(e.out_scale);
            for (bool inplace : { false, true }) {
                const int64_t offset = inplace ? 3 : 5, pitch = inplace ? ip : cols + 11;
                auto          output   = inplace ? input : std::vector<T>(offset + rows * pitch, T(27));
                auto          expected = output;
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < cols; ++c) {
                        const double x    = (double(input[3 + r * ip + c]) - e.in_zero) * e.in_scale;
                        const double y    = Op == spe_unary_op::Abs ? std::abs(x) : double(std::erff(float(x)));
                        const float  code = std::nearbyintf(float(y / e.out_scale + e.out_zero));
                        expected[offset + r * pitch + c] = static_cast<T>(std::clamp(code, float(lo), float(hi)));
                    }
                }
                fn(inplace ? output.data() : input.data(), 3, ip, output.data(), offset, pitch, rows, cols, nullptr,
                   e.in_scale, e.in_zero, e.out_scale, e.out_zero);
                EXPECT_EQ(output, expected);
            }
        }
    }
    fn(nullptr, 0, 0, nullptr, 0, 0, 0, 256, nullptr, 1.f, 0, 1.f, 0);
    const int saved = std::fegetround();
    for (int mode : { FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO }) {
        std::array<T, 256> input, expected, actual;
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<T>(i);
        }
        EXPECT_EQ(std::fesetround(mode), 0);
        scalar::spe_unary_2d_quantize<T, T, Op>(input.data(), 0, 256, expected.data(), 0, 256, 1, 256, nullptr, .125f,
                                                lo + 9, .25f, lo + 3);
        fn(input.data(), 0, 256, actual.data(), 0, 256, 1, 256, nullptr, .125f, lo + 9, .25f, lo + 3);
        EXPECT_EQ(std::fegetround(), mode);
        std::fesetround(saved);
        EXPECT_EQ(actual, expected);
    }
}

TEST(Pointwise2DRvv, QuantizedAbsErfAllCodesAndPitchedTails) {
    CheckByteLookup<int8_t, spe_unary_op::Abs>();
    CheckByteLookup<uint8_t, spe_unary_op::Abs>();
    CheckByteLookup<int8_t, spe_unary_op::Erf>();
    CheckByteLookup<uint8_t, spe_unary_op::Erf>();
}

TEST(Pointwise2DRvv, NewUnaryKernels) {
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    VerifyExported<&rvv::spe_unary_2d<float, float, spe_unary_op::Round>>(
        SelectSpeUnary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                           int(spe_unary_op::Round)),
        SpeKernelArch::kRvv);
    VerifyExported<&rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Mish>>(
        SelectSpeUnary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                           int(spe_unary_op::Mish)),
        SpeKernelArch::kRvv);
    VerifyExported<&rvv::spe_unary_2d<int64_t, int64_t, spe_unary_op::Sign>>(
        SelectSpeUnary2DNs(rvv_arch.value, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt64),
                           int(spe_unary_op::Sign)),
        SpeKernelArch::kRvv);
    VerifyExported<&rvv::spe_unary_2d<uint64_t, uint64_t, spe_unary_op::Shrink>>(
        SelectSpeUnary2DNs(rvv_arch.value, int(SpeKernelDType::kUInt64), int(SpeKernelDType::kUInt64),
                           int(spe_unary_op::Shrink)),
        SpeKernelArch::kRvv);

    RunRoundTest<float, true>();
    RunRoundTest<_spe_fp16_, true>();
    RunThresholdedReluTest<float, true>();
    RunThresholdedReluTest<_spe_fp16_, true>();
    RunMishTest<float, true>();
    RunMishTest<_spe_fp16_, true>();

    RunSignTest<float, true>();
    RunSignTest<_spe_fp16_, true>();
    RunSignTest<int8_t, true>();
    RunSignTest<uint8_t, true>();
    RunSignTest<int16_t, true>();
    RunSignTest<uint16_t, true>();
    RunSignTest<int32_t, true>();
    RunSignTest<uint32_t, true>();
    RunSignTest<int64_t, true>();
    RunSignTest<uint64_t, true>();

    RunShrinkTest<float, true>();
    RunShrinkTest<_spe_fp16_, true>();
    RunShrinkTest<int8_t, true>();
    RunShrinkTest<uint8_t, true>();
    RunShrinkTest<int16_t, true>();
    RunShrinkTest<uint16_t, true>();
    RunShrinkTest<int32_t, true>();
    RunShrinkTest<uint32_t, true>();
    RunShrinkTest<int64_t, true>();
    RunShrinkTest<uint64_t, true>();
}

// Include quotients that round up to an integer (1.f / .1f), exceed the
// precision of FP32, or overflow an unscaled division. Mix these with lanes
// that need no reduction so a long-running lane cannot disturb its neighbors.
template <typename T> void CheckFloatModRows() {
    constexpr int64_t rows = 3, cols = 259, lp = cols + 5, rp = cols + 9, pitch = cols + 11;
    const float       tiny       = sizeof(T) == 2 ? 0x1p-24f : 0x1p-149f;
    const float       limit      = sizeof(T) == 2 ? 65504.f : std::numeric_limits<float>::max();
    const float       cases[][2] = {
        { 1.f, .1f },
        { -1.f, -.1f },
        { 5.3f, -2.f },
        { -5.3f, 2.f },
        { -6.f, 3.f },
        { -0.f, 2.f },
        { +0.f, -2.f },
        { -tiny, 1.f },
        { limit, tiny },
        { -limit, 3 * tiny },
        { limit, -0x1p-14f },
        { 0x1p23f, 1.25f },
        { 0x1p100f, 1.5f },
        { 0x1p120f, 1.75f },
        { 0x1p120f, 0x1.8p-120f },
        { std::nextafter(6.f, 0.f), 2.f },
        { std::nextafter(6.f, INFINITY), 2.f },
        { 2.f, 0.f },
        { -2.f, -0.f },
        { 0.f, 0.f },
        { INFINITY, 1.f },
        { -INFINITY, -INFINITY },
        { -1.f, INFINITY },
        { -0.f, -INFINITY },
        { NAN, 1.f },
        { 1.f, NAN }
    };
    const auto fn    = &rvv::spe_binary_2d<T, T, T, spe_binary_op::ModTrunc>;
    const int  saved = std::fegetround();
    for (const auto [lr, lc, rr, rc] : std::array<std::array<int64_t, 4>, 5>{
             { { rows, cols, rows, cols },
              { rows, cols, rows, 1 },
              { rows, 1, rows, cols },
              { rows, 1, 1, cols },
              { 1, cols, rows, 1 } }
    }) {
        std::vector<T> lhs(rows * lp + 2, T(33)), rhs(rows * rp + 3, T(33));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const auto & pair   = cases[(r + c) % std::size(cases)];
                lhs[2 + r * lp + c] = T(pair[0]);
                rhs[3 + r * rp + c] = T(pair[1]);
            }
        }
        lhs[2 + cols - 1] = T(-limit);
        rhs[3 + cols - 1] = T(3 * tiny);
        for (int alias : { 0, 1, 2 }) {
            if ((alias == 1 && (lr != rows || lc != cols)) || (alias == 2 && (rr != rows || rc != cols))) {
                continue;
            }
            const int64_t offset   = alias == 1 ? 2 : alias == 2 ? 3 : 4;
            const int64_t stride   = alias == 1 ? lp : alias == 2 ? rp : pitch;
            const auto    initial  = alias == 1 ? lhs : alias == 2 ? rhs : std::vector<T>(rows * pitch + 4, T(33));
            auto          expected = initial;
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    const double x                    = lhs[2 + (lr == 1 ? 0 : r) * lp + (lc == 1 ? 0 : c)];
                    const double y                    = rhs[3 + (rr == 1 ? 0 : r) * rp + (rc == 1 ? 0 : c)];
                    expected[offset + r * stride + c] = T(std::fmod(x, y));
                }
            }
            for (int mode : { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO }) {
                SCOPED_TRACE(mode);
                auto actual = initial;
                EXPECT_EQ(std::fesetround(mode), 0);
                fn(alias == 1 ? actual.data() : lhs.data(), 2 * sizeof(T), lp * sizeof(T),
                   alias == 2 ? actual.data() : rhs.data(), 3 * sizeof(T), rp * sizeof(T), actual.data(),
                   offset * sizeof(T), stride * sizeof(T), lr, lc, rr, rc);
                EXPECT_EQ(std::fegetround(), mode);
                std::fesetround(saved);
                for (size_t i = 0; i < actual.size(); ++i) {
                    ExpectExactWithSign(expected[i], actual[i]);
                }
            }
        }
    }
    fn(nullptr, 0, 0, nullptr, 0, 0, nullptr, 0, 0, 1, cols, 0, cols);
}

TEST(Pointwise2DRvv, FloatModTruncHandlesBroadcastAliasesAndExtremeQuotients) {
    CheckFloatModRows<float>();
    CheckFloatModRows<_spe_fp16_>();
}

TEST(Pointwise2DRvv, ModAndBitShiftKernels) {
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    VerifyExported<&rvv::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::ModFloor>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kInt64), int(SpeKernelDType::kInt64),
                            int(SpeKernelDType::kInt64), int(spe_binary_op::ModFloor)),
        SpeKernelArch::kRvv);
    VerifyExported<&ext::rvv::spe_bitwise_binary_2d<uint64_t, ext::spe_bitwise_op::ShiftRight>,
                   SpeKernelScope::kSpeKernelExt>(
        SelectSpeBitwiseBinary2DNs(rvv_arch.value, int(SpeKernelDType::kUInt64), int(ext::spe_bitwise_op::ShiftRight)),
        SpeKernelArch::kRvv);

    RunIntBinaryTest<int8_t, spe_binary_op::ModFloor, true>();
    RunIntBinaryTest<uint8_t, spe_binary_op::ModFloor, true>();
    RunIntBinaryTest<int16_t, spe_binary_op::ModFloor, true>();
    RunIntBinaryTest<uint16_t, spe_binary_op::ModFloor, true>();
    RunIntBinaryTest<int32_t, spe_binary_op::ModFloor, true>();
    RunIntBinaryTest<uint32_t, spe_binary_op::ModFloor, true>();
    RunIntBinaryTest<int64_t, spe_binary_op::ModFloor, true>();
    RunIntBinaryTest<uint64_t, spe_binary_op::ModFloor, true>();

    RunIntBinaryTest<int8_t, spe_binary_op::ModTrunc, true>();
    RunIntBinaryTest<uint8_t, spe_binary_op::ModTrunc, true>();
    RunIntBinaryTest<int16_t, spe_binary_op::ModTrunc, true>();
    RunIntBinaryTest<uint16_t, spe_binary_op::ModTrunc, true>();
    RunIntBinaryTest<int32_t, spe_binary_op::ModTrunc, true>();
    RunIntBinaryTest<uint32_t, spe_binary_op::ModTrunc, true>();
    RunIntBinaryTest<int64_t, spe_binary_op::ModTrunc, true>();
    RunIntBinaryTest<uint64_t, spe_binary_op::ModTrunc, true>();

    RunBitShiftTest<uint8_t, ext::spe_bitwise_op::ShiftLeft, true>();
    RunBitShiftTest<uint16_t, ext::spe_bitwise_op::ShiftLeft, true>();
    RunBitShiftTest<uint32_t, ext::spe_bitwise_op::ShiftLeft, true>();
    RunBitShiftTest<uint64_t, ext::spe_bitwise_op::ShiftLeft, true>();
    RunBitShiftTest<uint8_t, ext::spe_bitwise_op::ShiftRight, true>();
    RunBitShiftTest<uint16_t, ext::spe_bitwise_op::ShiftRight, true>();
    RunBitShiftTest<uint32_t, ext::spe_bitwise_op::ShiftRight, true>();
    RunBitShiftTest<uint64_t, ext::spe_bitwise_op::ShiftRight, true>();
}

TEST(Pointwise2DRvv, NaryKernels) {
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    VerifyExported<&ext::rvv::spe_nary_2d<float, spe_nary_op::Sum>, SpeKernelScope::kSpeKernelExt>(
        SelectSpeNary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat32), int(spe_nary_op::Sum)), SpeKernelArch::kRvv);
    VerifyExported<&ext::rvv::spe_nary_2d<_spe_fp16_, spe_nary_op::Mean>, SpeKernelScope::kSpeKernelExt>(
        SelectSpeNary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat16), int(spe_nary_op::Mean)), SpeKernelArch::kRvv);
    VerifyExported<&ext::rvv::spe_nary_2d<int64_t, spe_nary_op::Min>, SpeKernelScope::kSpeKernelExt>(
        SelectSpeNary2DNs(rvv_arch.value, int(SpeKernelDType::kInt64), int(spe_nary_op::Min)), SpeKernelArch::kRvv);

    RunNaryTest<float, spe_nary_op::Sum, true>();
    RunNaryTest<_spe_fp16_, spe_nary_op::Sum, true>();
    RunNaryTest<float, spe_nary_op::Mean, true>();
    RunNaryTest<_spe_fp16_, spe_nary_op::Mean, true>();

    RunNaryTest<float, spe_nary_op::Max, true>();
    RunNaryTest<_spe_fp16_, spe_nary_op::Max, true>();
    RunNaryTest<int8_t, spe_nary_op::Max, true>();
    RunNaryTest<uint8_t, spe_nary_op::Max, true>();
    RunNaryTest<int16_t, spe_nary_op::Max, true>();
    RunNaryTest<uint16_t, spe_nary_op::Max, true>();
    RunNaryTest<int32_t, spe_nary_op::Max, true>();
    RunNaryTest<uint32_t, spe_nary_op::Max, true>();
    RunNaryTest<int64_t, spe_nary_op::Max, true>();
    RunNaryTest<uint64_t, spe_nary_op::Max, true>();

    RunNaryTest<float, spe_nary_op::Min, true>();
    RunNaryTest<_spe_fp16_, spe_nary_op::Min, true>();
    RunNaryTest<int8_t, spe_nary_op::Min, true>();
    RunNaryTest<uint8_t, spe_nary_op::Min, true>();
    RunNaryTest<int16_t, spe_nary_op::Min, true>();
    RunNaryTest<uint16_t, spe_nary_op::Min, true>();
    RunNaryTest<int32_t, spe_nary_op::Min, true>();
    RunNaryTest<uint32_t, spe_nary_op::Min, true>();
    RunNaryTest<int64_t, spe_nary_op::Min, true>();
    RunNaryTest<uint64_t, spe_nary_op::Min, true>();

    RunFloatExtremumNanAndSignedZeroTest<float, spe_nary_op::Max, true>();
    RunFloatExtremumNanAndSignedZeroTest<_spe_fp16_, spe_nary_op::Max, true>();
    RunFloatExtremumNanAndSignedZeroTest<float, spe_nary_op::Min, true>();
    RunFloatExtremumNanAndSignedZeroTest<_spe_fp16_, spe_nary_op::Min, true>();

    std::array<_spe_fp16_, 4> big_h{ static_cast<_spe_fp16_>(20000.0f), static_cast<_spe_fp16_>(20000.0f),
                                     static_cast<_spe_fp16_>(20000.0f), static_cast<_spe_fp16_>(20000.0f) };
    std::array<_spe_fp16_, 4> out_h;
    out_h.fill(static_cast<_spe_fp16_>(0.0f));
    const void *  ptrs[5]    = { big_h.data(), big_h.data(), big_h.data(), big_h.data(), big_h.data() };
    const int64_t offsets[5] = { 0, 0, 0, 0, 0 };
    const int64_t strides[5] = { 8, 8, 8, 8, 8 };
    const int64_t rows[5]    = { 1, 1, 1, 1, 1 };
    const int64_t cols[5]    = { 4, 4, 4, 4, 4 };
    ext::rvv::spe_nary_2d<_spe_fp16_, spe_nary_op::Mean>(ptrs, offsets, strides, rows, cols, 5, out_h.data(), 0, 8, 1,
                                                         4);
    for (const auto v : out_h) {
        EXPECT_EQ(static_cast<float>(v), 20000.0f);
    }
}
#endif

}  // namespace
