// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
#include <riscv_vector.h>
#endif

namespace {
using namespace mlir::speir::spekernel;
namespace ext = mlir::speir::spekernel_ext;
using namespace cinn::backends;

template <typename T> void Same(T expected, T actual) {
    if constexpr (std::is_integral_v<T>) {
        EXPECT_EQ(expected, actual);
    } else {
        if (std::isnan(static_cast<double>(expected))) {
            EXPECT_TRUE(std::isnan(static_cast<double>(actual)));
        } else {
            EXPECT_EQ(static_cast<double>(expected), static_cast<double>(actual));
        }
    }
}

// Arithmetic references for the bounded inputs below. Keep these independent
// of the kernel's row addressing, broadcasting and lookup-table implementation.
double UnaryReference(spe_unary_op op, double x, double alpha, double beta, bool fast_gelu) {
    using U = spe_unary_op;
    switch (op) {
        case U::Relu:
            return std::max(0., x);
        case U::LeakyRelu:
            return x < 0 ? alpha * x : x;
        case U::Sigmoid:
            return 1 / (1 + std::exp(-x));
        case U::HardSigmoid:
            return std::clamp(alpha * x + beta, 0., 1.);
        case U::Swish:
            return x / (1 + std::exp(-alpha * x));
        case U::HardSwish:
            return x * std::clamp(alpha * x + beta, 0., 1.);
        case U::Elu:
            return x < 0 ? alpha * std::expm1(x) : x;
        case U::Selu:
            return beta * (x < 0 ? alpha * std::expm1(x) : x);
        case U::GeluTanh:
            return .5 * x * (1 + std::tanh(std::sqrt(2 / std::acos(-1.)) * (x + .044715 * x * x * x)));
        case U::GeluErf:
            return fast_gelu ? x / (1 + std::exp(-1.702 * x)) : .5 * x * std::erfc(-x / std::sqrt(2.));
        case U::Exp:
            return std::exp(x);
        case U::Sqrt:
            return std::sqrt(x);
        case U::Reciprocal:
            return 1 / x;
        case U::RSqrt:
            return 1 / std::sqrt(x);
        case U::Abs:
            return std::abs(x);
        case U::Neg:
            return -x;
        case U::Log:
            return std::log(x);
        case U::Erf:
            return std::erf(static_cast<float>(x));
        case U::Softplus:
            return std::log1p(std::exp(x));
        case U::Softsign:
            return x / (1 + std::abs(x));
        case U::Sin:
            return std::sin(x);
        case U::Cos:
            return std::cos(x);
        case U::Tan:
            return std::tan(x);
        case U::Sinh:
            return std::sinh(x);
        case U::Cosh:
            return std::cosh(x);
        case U::Tanh:
            return std::tanh(x);
        case U::Floor:
            return std::floor(x);
        case U::Ceil:
            return std::ceil(x);
        case U::Clip:
            return std::clamp(x, alpha, beta);
        default:
            throw std::invalid_argument("missing unary reference");
    }
}

double BinaryReference(spe_binary_op op, double x, double y, double previous) {
    using B = spe_binary_op;
    switch (op) {
        case B::ADD:
            return x + y;
        case B::SUB:
            return x - y;
        case B::MUL:
            return x * y;
        case B::DIV:
            return x / y;
        case B::MUL_ADD:
            return x * y + previous;
        case B::POW:
            return std::pow(x, y);
        case B::PReLU:
            return x < 0 ? x * y : x;
        default:
            throw std::invalid_argument("missing binary reference");
    }
}

// Both quantized fixtures use an odd output zero point to distinguish
// integer zero-point addition from rounding the already shifted value.
template <typename T> T QuantizedReference(double value, float scale, bool round_first) {
    const float code = round_first ? std::nearbyintf(float(value) / scale) + 5 : std::nearbyintf(value / scale + 5);
    return static_cast<T>(std::clamp(code, float(std::numeric_limits<T>::min()), float(std::numeric_limits<T>::max())));
}

// Only logical elements may use an approximation bound. Every gap, prefix
// and suffix must still contain the original sentinel (also the MUL_ADD seed).
constexpr int kPitchedSentinel = 27;

template <class T, class Check>
void CheckPitchedOutput(const std::vector<T> & actual,
                        int64_t                start,
                        int64_t                pitch,
                        int64_t                rows,
                        int64_t                cols,
                        Check                  check) {
    for (int64_t i = 0; i < static_cast<int64_t>(actual.size()); ++i) {
        const auto pos = i - start;
        if (pos < 0 || pos / pitch >= rows || pos % pitch >= cols) {
            Same(static_cast<T>(kPitchedSentinel), actual[i]);
        } else {
            check(pos / pitch, pos % pitch, actual[i]);
        }
    }
}

template <typename I, typename O, spe_unary_op op, bool RVV = false> void UnaryPitchedRows(int mode = 1) {
    constexpr int64_t rows = 3, cols = 517, ip = cols + 7, opitch = cols + 11;
    std::vector<I>    input(rows * ip + 9, static_cast<I>(3));
    std::vector<O>    actual(rows * opitch + 13, static_cast<O>(kPitchedSentinel));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            double x = .125 + ((c + 7 * r) % 31) * .0625;
            if constexpr (op == spe_unary_op::Relu || op == spe_unary_op::LeakyRelu || op == spe_unary_op::Abs ||
                          op == spe_unary_op::HardSigmoid || op == spe_unary_op::HardSwish) {
                if (c % 2) {
                    x = -x;
                }
            }
            input[3 + r * ip + c] = static_cast<I>(x);
        }
    }
    spe_unary_config config{};
    config.parameters.Selu.alpha = 0.5f;
    config.parameters.Selu.gamma = 1.25f;
    config.precision_mode        = mode;

    auto candidate = &scalar::spe_unary_2d<I, O, op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        candidate = &rvv::spe_unary_2d<I, O, op>;
    }
#endif
    candidate(input.data(), 3 * sizeof(I), ip * sizeof(I), actual.data(), 5 * sizeof(O), opitch * sizeof(O), rows, cols,
              &config);
    CheckPitchedOutput(actual, 5, opitch, rows, cols, [&](int64_t r, int64_t c, O result) {
        const double x   = input[3 + r * ip + c];
        const auto   ref = static_cast<O>(UnaryReference(op, x, .5, 1.25, mode == 1));
        if constexpr (!RVV || op == spe_unary_op::Relu || op == spe_unary_op::LeakyRelu || op == spe_unary_op::Abs ||
                      op == spe_unary_op::Neg || op == spe_unary_op::HardSigmoid || op == spe_unary_op::HardSwish ||
                      op == spe_unary_op::Floor || op == spe_unary_op::Ceil) {
            Same(ref, result);
        } else {
            // Mode 1 selects the low-precision Exp polynomial even for FP32 output.
            double relative = sizeof(O) == 2 ? 1e-3 : 1e-6;
            if (op == spe_unary_op::Exp && mode == 1) {
                relative = 1e-3;
            }
            if (op == spe_unary_op::RSqrt && sizeof(O) == 4) {
                relative = 2e-7;
            }
            const double absolute = op == spe_unary_op::Sin || op == spe_unary_op::Cos ? 1e-5 : 0.;
            EXPECT_NEAR(double(ref), double(result), absolute + relative * std::abs(double(ref))) << "x = " << x;
        }
    });
}

// Quantized bridges must see the same IEEE domain boundaries as floating
// execution: a zero input is an infinity, not the legacy estimate's NaN.
template <typename T, bool RVV> void RsqrtDomainBoundaries() {
    const float      infinity = std::numeric_limits<float>::infinity();
    std::array<T, 8> input{ T(0.0f),      T(-0.0f), T(infinity),
                            T(-infinity), T(-1),    T(std::numeric_limits<float>::quiet_NaN()),
                            T(.25f),      T(4) };
    std::array<T, 8> output;
    output.fill(T(0));
    auto kernel = &scalar::spe_unary_2d<T, T, spe_unary_op::RSqrt>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        kernel = &rvv::spe_unary_2d<T, T, spe_unary_op::RSqrt>;
    }
#endif
    kernel(input.data(), 0, sizeof(input), output.data(), 0, sizeof(output), 1, input.size(), nullptr);
    for (size_t i = 0; i < input.size(); ++i) {
        const T expected = T(1.0 / std::sqrt(double(input[i])));
        Same(expected, output[i]);
        if (!std::isnan(double(expected))) {
            EXPECT_EQ(std::signbit(double(expected)), std::signbit(double(output[i])));
        }
    }
}

template <typename T, bool RVV> void GeluErfDefaultConfig() {
    auto kernel = &scalar::spe_unary_2d<T, T, spe_unary_op::GeluErf>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        kernel = &rvv::spe_unary_2d<T, T, spe_unary_op::GeluErf>;
    }
#endif
    std::array<T, 4> input{ T(-2), T(-1), T(1), T(2) }, output;
    spe_unary_config config{};
    for (int mode : { 0, 1 }) {
        config.precision_mode = mode;
        // Previously compiled EPCs can request mode 1 explicitly.
        kernel(input.data(), 0, sizeof(input), output.data(), 0, sizeof(output), 1, input.size(),
               mode ? &config : nullptr);
        for (size_t i = 0; i < input.size(); ++i) {
            const double x   = input[i];
            const double ref = mode ? x / (1 + std::exp(-1.702 * x)) : 0.5 * x * std::erfc(-x / std::sqrt(2.0));
            EXPECT_NEAR(ref, double(output[i]), sizeof(T) == 2 ? 1e-3 : 1e-6) << "mode = " << mode << ", x = " << x;
        }
    }
}

TEST(Pointwise2DScalar, GeluErfDefaultConfig) {
    GeluErfDefaultConfig<float, false>();
    GeluErfDefaultConfig<_spe_fp16_, false>();
}
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, GeluErfDefaultConfig) {
    GeluErfDefaultConfig<float, true>();
    GeluErfDefaultConfig<_spe_fp16_, true>();
}
#endif

TEST(Pointwise2DScalar, RsqrtPreservesIeeeDomainBoundaries) {
    RsqrtDomainBoundaries<float, false>();
    RsqrtDomainBoundaries<_spe_fp16_, false>();
}
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, RsqrtPreservesIeeeDomainBoundaries) {
    RsqrtDomainBoundaries<float, true>();
    RsqrtDomainBoundaries<_spe_fp16_, true>();
}

template <typename T> void CheckErfInPlace() {
    constexpr int64_t rows = 2, cols = 259, pitch = cols + 3;
    std::vector<T>    data(1 + rows * pitch, T(17));
    for (int64_t i = 0; i < rows * cols; ++i) {
        data[1 + i / cols * pitch + i % cols] = T(-4.5f + 9.f * i / (rows * cols - 1));
    }
    const float probes[] = { 0.f,
                             -0.f,
                             INFINITY,
                             -INFINITY,
                             NAN,
                             0x1p-149f,
                             -0x1p-24f,
                             std::nextafter(1.f, 0.f),
                             1.f,
                             std::nextafter(1.f, 2.f),
                             std::nextafter(4.f, 0.f),
                             4.f,
                             std::nextafter(4.f, 5.f) };
    std::copy(std::begin(probes), std::end(probes), data.begin() + 1);
    const auto input = data;
    rvv::spe_unary_2d<T, T, spe_unary_op::Erf>(data.data(), sizeof(T), pitch * sizeof(T), data.data(), sizeof(T),
                                               pitch * sizeof(T), rows, cols, nullptr);
    for (size_t i = 0; i < data.size(); ++i) {
        if (i == 0 || (i - 1) % pitch >= cols) {
            Same(input[i], data[i]);
            continue;
        }
        const float x = input[i], actual = data[i];
        if constexpr (std::is_same_v<T, float>) {
            const float ref = static_cast<float>(std::erf(double(x)));
            if (std::isnan(x)) {
                EXPECT_TRUE(std::isnan(actual));
            } else {
                EXPECT_GE(actual, std::nextafter(ref, -INFINITY)) << x;
                EXPECT_LE(actual, std::nextafter(ref, INFINITY)) << x;
            }
        } else {
            Same(T(std::erf(x)), data[i]);
        }
        if (x == 0) {
            EXPECT_EQ(actual, 0.f);
            EXPECT_EQ(std::signbit(actual), std::signbit(x));
        }
    }
}

TEST(Pointwise2DRvv, ErfInPlaceAtRangeBoundaries) {
    CheckErfInPlace<float>();
    CheckErfInPlace<_spe_fp16_>();
}

TEST(Pointwise2DRvv, PowHalfPreservesAliasedOperandsForExceptionalLanes) {
    using T                = _spe_fp16_;
    // Repeat across multiple VL chunks and a tail. Adjacent values around 1
    // stress range reduction; -25 and -24 straddle the half underflow boundary.
    const float pairs[][2] = {
        { -0.f,           3         },
        { 0,              -2        },
        { -0.f,           -3        },
        { -0.f,           1.5f      },
        { -0.f,           -1.5f     },
        { 1.5625f,        2.5f      },
        { 0,              0         },
        { -2,             -3        },
        { -2,             4         },
        { -2,             1.5f      },
        { -1,             65504     },
        { -1,             2047      },
        { -1,             INFINITY  },
        { 1,              NAN       },
        { NAN,            0         },
        { NAN,            1         },
        { -INFINITY,      -3        },
        { -INFINITY,      3         },
        { 0.5f,           -INFINITY },
        { 2,              -25       },
        { 2,              -24       },
        { 2,              16        },
        { 0x1p-24f,       0.5f      },
        { 1.0009765625f,  10000     },
        { 0.99951171875f, 30000     },
        { -0.5f,          25        },
        { 1.25f,          -1.5f     }
    };
    constexpr int64_t count = 259;
    for (int alias : { 0, 1 }) {
        std::vector<T> lhs(count + 2, T(17)), rhs(lhs), expected(lhs);
        for (int64_t i = 0; i < count; ++i) {
            const auto & pair = pairs[i % std::size(pairs)];
            lhs[i + 1]        = T(pair[0]);
            rhs[i + 1]        = T(pair[1]);
            expected[i + 1]   = T(std::pow(float(lhs[i + 1]), float(rhs[i + 1])));
        }
        auto & out = alias ? rhs : lhs;
        rvv::spe_binary_2d<T, T, T, spe_binary_op::POW>(lhs.data(), sizeof(T), count * sizeof(T), rhs.data(), sizeof(T),
                                                        count * sizeof(T), out.data(), sizeof(T), count * sizeof(T), 1,
                                                        count, 1, count);
        for (size_t i = 0; i < out.size(); ++i) {
            Same(expected[i], out[i]);
            if (expected[i] == 0) {
                EXPECT_EQ(std::signbit(float(expected[i])), std::signbit(float(out[i])));
            }
        }
    }
}

TEST(Pointwise2DRvv, PowHalfScalarSquareInPlace) {
    using T                       = _spe_fp16_;
    T                    exponent = 2;
    T                    values[] = { T(-0.f), T(0.f), T(-1.125f), T(0x1p-12f), T(65504.f), T(-INFINITY), T(NAN) };
    constexpr int64_t    n        = std::size(values);
    const std::vector<T> input(values, values + n);
    rvv::spe_binary_2d<T, T, T, spe_binary_op::POW>(values, 0, sizeof(values), &exponent, 0, sizeof(T), values, 0,
                                                    sizeof(values), 1, n, 1, 1);
    for (int64_t i = 0; i < n; ++i) {
        Same(T(std::pow(float(input[i]), 2.f)), values[i]);
    }
    EXPECT_FALSE(std::signbit(float(values[0])));
}

template <typename T> void GeluErfInPlace() {
    // Nonzero byte offset, row padding, a partial vector and exact aliasing.
    constexpr int64_t rows = 3, cols = 257, pitch = cols + 5;
    const float       infinity = std::numeric_limits<float>::infinity();
    const float       limit    = sizeof(T) == 2 ? 65504.f : std::numeric_limits<float>::max();
    const float       probes[] = { 0.f,     -0.f,   -1.f,  -5.f,     -6.f,      -10.f,
                                   -13.25f, -limit, limit, infinity, -infinity, std::numeric_limits<float>::quiet_NaN() };
    std::vector<T>    data(rows * pitch + 1, T(17));
    for (int64_t i = 0; i < rows * cols; ++i) {
        data[1 + i / cols * pitch + i % cols] = T(-7.f + i * (14.f / (rows * cols - 1)));
    }
    std::copy(std::begin(probes), std::end(probes), data.begin() + 1);
    const auto       input = data;
    spe_unary_config config{};
    config.precision_mode = 0;
    rvv::spe_unary_2d<T, T, spe_unary_op::GeluErf>(data.data(), sizeof(T), pitch * sizeof(T), data.data(), sizeof(T),
                                                   pitch * sizeof(T), rows, cols, &config);

    for (size_t i = 0; i < data.size(); ++i) {
        if (i == 0 || (i - 1) % pitch >= cols) {
            Same(input[i], data[i]);
            continue;
        }
        const double x = input[i], actual = data[i];
        const double ref = x * 0.5 * std::erfc(-x / std::sqrt(2.0));
        if (!std::isfinite(ref) || x == 0) {
            Same(T(ref), data[i]);
            if (x == 0) {
                EXPECT_EQ(std::signbit(x), std::signbit(actual));
            }
        } else {
            const double tolerance = sizeof(T) == 2 ? 5e-4 * std::abs(ref) + 3e-8 : 8e-6 * std::abs(ref) + 1e-37;
            EXPECT_NEAR(ref, actual, tolerance) << "x = " << x;
        }
    }
}

TEST(Pointwise2DRvv, GeluErfPreservesNegativeTailsInPlace) {
    GeluErfInPlace<float>();
    GeluErfInPlace<_spe_fp16_>();
}
#endif

// Large finite inputs must not overflow inside exp, and negative tails must
// survive cancellation before the final output dtype conversion.
template <typename T> void SoftplusFiniteExtremes() {
    std::array<T, 12> input{ T(-1000),
                             T(-100),
                             T(-20),
                             T(-10),
                             T(0),
                             T(10),
                             T(20),
                             T(100),
                             T(1000),
                             T(std::numeric_limits<float>::infinity()),
                             T(-std::numeric_limits<float>::infinity()),
                             T(std::numeric_limits<float>::quiet_NaN()) };
    std::array<T, 12> actual;
    actual.fill(T(0));
    spe_unary_config config{};
    scalar::spe_unary_2d<T, T, spe_unary_op::Softplus>(input.data(), 0, input.size() * sizeof(T), actual.data(), 0,
                                                       input.size() * sizeof(T), 1, input.size(), &config);
    for (size_t i = 0; i < 9; ++i) {
        // long double exp has range beyond the finite regression inputs.
        const T expected = static_cast<T>(
            static_cast<double>(std::log1p(std::exp(static_cast<long double>(static_cast<double>(input[i]))))));
        EXPECT_TRUE(std::isfinite(static_cast<double>(actual[i])));
        Same(expected, actual[i]);
    }
    for (const auto & output : { actual }) {
        EXPECT_EQ(static_cast<double>(output[9]), std::numeric_limits<double>::infinity());
        EXPECT_EQ(static_cast<double>(output[10]), 0.0);
        EXPECT_FALSE(std::signbit(static_cast<double>(output[10])));
        EXPECT_TRUE(std::isnan(static_cast<double>(output[11])));
    }
}

TEST(Pointwise2DScalar, SoftplusFiniteExtremesF32) {
    SoftplusFiniteExtremes<float>();
}

TEST(Pointwise2DScalar, SoftplusFiniteExtremesF16) {
    SoftplusFiniteExtremes<_spe_fp16_>();
}

template <typename I, typename O, spe_unary_op op, bool RVV = false> void QuantizedUnaryPitchedRows() {
    for (int64_t cols : { 17, 517 }) {
        constexpr int64_t rows = 3;
        const int64_t     ip = cols + 7, opitch = cols + 11;
        std::vector<I>    input(rows * ip + 9, static_cast<I>(3));
        std::vector<O>    actual(rows * opitch + 13, static_cast<O>(kPitchedSentinel));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const auto code       = (c + 37 * r) % 256;
                input[3 + r * ip + c] = static_cast<I>(std::is_signed_v<I> ? code - 128 : code);
            }
        }
        spe_unary_config config{};
        config.parameters.HardSigmoid.alpha = 0.25f;
        config.parameters.HardSigmoid.beta  = 0.5f;
        config.precision_mode               = 1;
        auto candidate                      = &scalar::spe_unary_2d_quantize<I, O, op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &rvv::spe_unary_2d_quantize<I, O, op>;
        }
#endif
        candidate(input.data(), 3 * sizeof(I), ip * sizeof(I), actual.data(), 5 * sizeof(O), opitch * sizeof(O), rows,
                  cols, &config, 0.03125f, 3, 0.125f, 5);
        CheckPitchedOutput(actual, 5, opitch, rows, cols, [&](int64_t r, int64_t c, O result) {
            using U            = spe_unary_op;
            const double x     = (double(input[3 + r * ip + c]) - 3) * .03125;
            const double value = UnaryReference(op, x, .25, .5, false);
            if constexpr (std::is_same_v<O, float>) {
                if constexpr (RVV) {
                    EXPECT_NEAR(value, result, 1e-6 * std::abs(value)) << "x = " << x;
                } else {
                    Same(float(value), result);
                }
            } else if constexpr (RVV && op == U::Swish && std::is_same_v<O, int8_t>) {
                // vfrec7 estimates the smaller sigmoid branch to 7 bits.
                // A different code is legal only within that error of a tie.
                const double small = 1. / (1. + std::exp(std::abs(.25 * x)));
                const double error = std::abs(x) * small / (128 * .125);
                EXPECT_NEAR(double(result) - 5, value / .125, .5 + error) << "x = " << x;
            } else {
                constexpr bool round_first =
                    std::is_same_v<O, int8_t> && (op == U::Clip || op == U::Sigmoid ||
                                                  (RVV && (op == U::LeakyRelu || op == U::Tanh || op == U::Elu)));
                Same(QuantizedReference<O>(value, .125f, round_first), result);
            }
        });
    }
}

TEST(Pointwise2DScalar, QuantizedClipRoundsBeforeOddZeroPoint) {
    std::array<int8_t, 7> input{ -128, -3, -2, -1, 0, 1, 127 };
    std::array<int8_t, 7> actual{};
    spe_unary_config      config{};
    config.parameters.Clip.minimum = -.5f;
    config.parameters.Clip.maximum = 1.5f;
    scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>(input.data(), 0, 7, actual.data(), 0, 7, 1, 7,
                                                                      &config, .5f, -2, 1.0f, 3);
    EXPECT_EQ(actual, (std::array<int8_t, 7>{ 3, 3, 3, 3, 4, 5, 5 }));
}

template <typename I, typename O, bool RVV = false> void CastPitchedRows() {
    constexpr bool    rvv = RVV;
    std::array<I, 51> input;
    std::array<O, 67> actual, expected;
    actual.fill(static_cast<O>(27));
    expected = actual;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<I>(i % 13 + 0.5);
    }
    auto candidate = &scalar::spe_cast_2d<I, O>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        candidate = &rvv::spe_cast_2d<I, O>;
    }
#endif
    candidate(input.data(), 3 * sizeof(I), 15 * sizeof(I), actual.data(), 5 * sizeof(O), 19 * sizeof(O), 3, 11);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 11; ++c) {
            expected[5 + r * 19 + c] = static_cast<O>(input[3 + r * 15 + c]);
        }
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        Same(expected[i], actual[i]);
    }
}

// ONNX rounds the normalized value before adding zero point. Odd zero points
// and exact halfway inputs distinguish this from legacy public Q arithmetic.
// Pitched rows wider than a K3 f32m4 vector also exercise repeated VL and tails.
template <typename I, typename O, bool RVV = false> void QuantizeOnnxRows() {
    constexpr int                         rows = 3, width = 137, input_pitch = 141, output_pitch = 145;
    std::array<I, 3 + rows * input_pitch> input;
    for (size_t i = 0; i < input.size(); ++i) {
        const float value = i % 19 == 0 ? (i % 2 ? -1000.f : 1000.f) : (static_cast<int>(i % 13) - 5) * 0.125f;
        input[i]          = static_cast<I>(value);
    }
    auto candidate = &scalar::spe_quantize_2d<I, O>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        candidate = &rvv::spe_quantize_2d<I, O>;
    }
#endif
    for (const float scale : { 0.25f, 0.24997f }) {
        std::array<O, 5 + rows * output_pitch> actual, expected;
        actual.fill(static_cast<O>(27));
        expected             = actual;
        constexpr int32_t zp = 5;
        candidate(input.data(), 3 * sizeof(I), input_pitch * sizeof(I), actual.data(), 5 * sizeof(O),
                  output_pitch * sizeof(O), rows, width, scale, zp);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < width; ++c) {
                const double normalized = static_cast<float>(input[3 + r * input_pitch + c]) / double(scale);
                const double lower      = std::floor(normalized);
                const double fraction   = normalized - lower;
                const double rounded =
                    lower + (fraction > 0.5 || (fraction == 0.5 && static_cast<int64_t>(lower) % 2 != 0));
                expected[5 + r * output_pitch + c] = static_cast<O>(std::clamp(
                    rounded + zp, double(std::numeric_limits<O>::lowest()), double(std::numeric_limits<O>::max())));
            }
        }
        EXPECT_EQ(actual, expected);
    }
}

template <typename I, typename O, bool RVV = false> void DequantizePitchedRows() {
    constexpr bool    rvv = RVV;
    std::array<I, 51> input;
    std::array<O, 67> actual, expected;
    actual.fill(static_cast<O>(27));
    expected = actual;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<I>(i % 31);
    }
    float                  scale = 0.037f;
    I                      zp    = 5;
    std::array<int64_t, 2> is = { 15 * sizeof(I), sizeof(I) }, os = { 19 * sizeof(O), sizeof(O) };
    auto                   candidate = &scalar::spe_dequantize_2d<I, O>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        candidate = &rvv::spe_dequantize_2d<I, O>;
    }
#endif
    candidate(input.data(), 3 * sizeof(I), is[0], actual.data(), 5 * sizeof(O), os[0], 3, 11, scale, zp);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 11; ++c) {
            expected[5 + r * 19 + c] = static_cast<O>((static_cast<int32_t>(input[3 + r * 15 + c]) - zp) * scale);
        }
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        Same(expected[i], actual[i]);
    }
}

template <typename I, typename O, bool RVV = false> void RequantizePitchedRows() {
    constexpr bool rvv = RVV;
    for (int64_t rows : { 1, 3, 4, 5, 8 }) {
        const int64_t  cols = 517, ip = cols + 7, op = cols + 11;
        std::vector<I> input(rows * ip + 9, static_cast<I>(3));
        std::vector<O> actual(rows * op + 13, static_cast<O>(27)), expected = actual;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                input[3 + r * ip + c] = static_cast<I>(c % 255);
            }
        }
        auto candidate = &scalar::spe_requantize_2d<I, O>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &rvv::spe_requantize_2d<I, O>;
        }
#endif
        candidate(input.data(), 3, ip, actual.data(), 5, op, rows, cols, 0.125f, 3, 0.25f, 5);
        // Add the output zero point before rounding. This encoding is exact in FP16 and FP32.
        const float minimum = static_cast<float>(std::numeric_limits<O>::lowest());
        const float maximum = static_cast<float>(std::numeric_limits<O>::max());
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const float value =
                    std::clamp(static_cast<float>(input[3 + r * ip + c]) * 0.5f + 3.5f, minimum, maximum);
                expected[5 + r * op + c] = static_cast<O>(std::nearbyintf(value));
            }
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            Same(expected[i], actual[i]);
        }
    }
}

// Both broadcast axes and both operand directions must preserve SUB/DIV/POW
// ordering. Row and column broadcasts are indexed independently.
template <typename I, typename O, spe_binary_op op, bool RVV = false> void BinaryPitchedRows() {
    const int64_t cols = 517, rows = 3, ip = cols + 7, rp = cols + 9, opitch = cols + 11;
    for (auto shape : std::array<std::array<int64_t, 4>, 6>{
             { { rows, cols, 1, cols },
              { rows, cols, rows, 1 },
              { rows, 1, 1, cols },
              { 1, cols, rows, 1 },
              { rows, cols, rows, cols },
              { rows, 1, rows, 1 } }
    }) {
        std::vector<I> lhs(rows * ip + 9), rhs(rows * rp + 9);
        std::vector<O> actual(rows * opitch + 13, static_cast<O>(kPitchedSentinel));
        for (size_t i = 0; i < lhs.size(); ++i) {
            // PReLU must exercise its slope branch; positive data alone would
            // let an accidental identity implementation pass every broadcast.
            lhs[i] = static_cast<I>(op == spe_binary_op::PReLU ? static_cast<int>(i % 9) - 4.f : i % 7 + 1.25f);
        }
        for (size_t i = 0; i < rhs.size(); ++i) {
            rhs[i] = static_cast<I>(i % 3 + 1.5f);
        }
        auto candidate = &scalar::spe_binary_2d<I, I, O, op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &rvv::spe_binary_2d<I, I, O, op>;
        }
#endif
        candidate(lhs.data(), 3 * sizeof(I), ip * sizeof(I), rhs.data(), 5 * sizeof(I), rp * sizeof(I), actual.data(),
                  7 * sizeof(O), opitch * sizeof(O), shape[0], shape[1], shape[2], shape[3]);
        CheckPitchedOutput(actual, 7, opitch, rows, std::max(shape[1], shape[3]), [&](int64_t r, int64_t c, O result) {
            const double x     = lhs[3 + (shape[0] == 1 ? 0 : r * ip) + (shape[1] == 1 ? 0 : c)];
            const double y     = rhs[5 + (shape[2] == 1 ? 0 : r * rp) + (shape[3] == 1 ? 0 : c)];
            double       value = BinaryReference(op, x, y, kPitchedSentinel);
            if constexpr (RVV && op == spe_binary_op::DIV) {
                // A broadcast divisor is inverted at input precision before multiplication.
                if (shape[3] == 1 && shape[1] != 1) {
                    value = x * double(static_cast<I>(1. / y));
                }
            }
            if constexpr (RVV && op == spe_binary_op::POW && std::is_same_v<O, float>) {
                EXPECT_NEAR(value, result, 1e-6 * std::abs(value)) << x << " ^ " << y;
            } else {
                Same(static_cast<O>(value), result);
            }
        });
    }
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
// Preserve the executing worker's fixed-point rounding mode. Add intentionally
// inherits vxrm; rearranging rows must neither force a mode nor change tie codes.
class ScopedVxrm {
  public:
    explicit ScopedVxrm(unsigned mode) {
        __asm__ volatile("csrr %0, vxrm" : "=r"(saved_));
        __asm__ volatile("csrw vxrm, %0" : : "r"(mode));
    }

    ~ScopedVxrm() { __asm__ volatile("csrw vxrm, %0" : : "r"(saved_)); }

    static unsigned Read() {
        unsigned value;
        __asm__ volatile("csrr %0, vxrm" : "=r"(value));
        return value;
    }

  private:
    unsigned saved_;
};
#endif

template <typename T, spe_binary_op op, bool RVV = false>
void QuantizedBinaryRows(int64_t cols = 517, int64_t rows = 3) {
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    ScopedVxrm mode(1);  // RNE for narrowing fixed-point products.
#endif
    const int64_t ip = cols + 7, rp = cols + 9, opitch = cols + 11;
    for (auto shape : std::array<std::array<int64_t, 4>, 4>{
             { { rows, cols, 1, cols }, { rows, cols, rows, 1 }, { rows, 1, 1, cols }, { rows, cols, rows, cols } }
    }) {
        std::vector<T> lhs(rows * ip + 9), rhs(rows * rp + 9),
            actual(rows * opitch + 13, static_cast<T>(kPitchedSentinel));
        for (size_t i = 0; i < lhs.size(); ++i) {
            lhs[i] = static_cast<T>(i % 31);
        }
        for (size_t i = 0; i < rhs.size(); ++i) {
            rhs[i] = static_cast<T>(i % 7);
        }
        auto candidate = &scalar::spe_binary_2d_quantize<T, T, T, op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &rvv::spe_binary_2d_quantize<T, T, T, op>;
        }
#endif
        candidate(lhs.data(), 3, ip, rhs.data(), 5, rp, actual.data(), 7, opitch, shape[0], shape[1], shape[2],
                  shape[3], 0.125f, 17, 0.25f, 3, 0.0625f, 5);
        // A scalar data input with vector slopes uses scalar PReLU rounding.
        const bool round_first =
            RVV && std::is_same_v<T, int8_t> && !(op == spe_binary_op::PReLU && shape[1] == 1 && shape[3] != 1);
        CheckPitchedOutput(actual, 7, opitch, rows, cols, [&](int64_t r, int64_t c, T result) {
            const double x = (int(lhs[3 + (shape[0] == 1 ? 0 : r * ip) + (shape[1] == 1 ? 0 : c)]) - 17) * .125;
            const double y = (int(rhs[5 + (shape[2] == 1 ? 0 : r * rp) + (shape[3] == 1 ? 0 : c)]) - 3) * .25;
            Same(QuantizedReference<T>(BinaryReference(op, x, y, 0), .0625f, round_first), result);
        });
    }
}

TEST(Pointwise2DArtifacts, PReluSemanticSelectsTheOrderedBinaryOperation) {
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.prelu"), static_cast<int>(spe_binary_op::PReLU));
}

TEST(Pointwise2DGeometry, EmptyViewsDoNotTouchNullStorage) {
    scalar::spe_unary_2d<float, float, spe_unary_op::Relu>(nullptr, 0, 4, nullptr, 0, 4, 0, 11, nullptr);
    scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(nullptr, 0, 1, nullptr, 0, 1, 3, 0, nullptr, 1,
                                                                         0, 1, 0);
    scalar::spe_binary_2d<float, float, float, spe_binary_op::SUB>(nullptr, 0, 4, nullptr, 0, 4, nullptr, 0, 4, 0, 11,
                                                                   1, 11);
    scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL>(nullptr, 0, 1, nullptr, 0, 1, nullptr, 0,
                                                                               1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0);
    scalar::spe_cast_2d<float, _spe_fp16_>(nullptr, 0, 4, nullptr, 0, 2, 0, 11);
    scalar::spe_quantize_2d<float, int8_t>(nullptr, 0, 4, nullptr, 0, 1, 0, 11, 1, 0);
    scalar::spe_dequantize_2d<int8_t, float>(nullptr, 0, 1, nullptr, 0, 4, 3, 0, 1, 0);
    scalar::spe_requantize_2d<int8_t, int8_t>(nullptr, 0, 1, nullptr, 0, 1, 0, 11, 1, 0, 1, 0);
}

TEST(Pointwise2DGeometry, AssignmentDoesNotConsumeOldOutputAndExactAliasWorks) {
    std::array<float, 12> lhs{ 1, 2, 3, 90, 90, 90, 4, 5, 6, 90, 90, 90 },
        rhs{ 7, 8, 9, 90, 90, 90, 10, 11, 12, 90, 90, 90 }, out;
    out.fill(std::numeric_limits<float>::quiet_NaN());
    scalar::spe_binary_2d<float, float, float, spe_binary_op::ADD>(lhs.data(), 0, 24, rhs.data(), 0, 24, out.data(), 0,
                                                                   24, 2, 3, 2, 3);
    EXPECT_EQ(out[0], 8);
    EXPECT_EQ(out[8], 18);
    EXPECT_TRUE(std::isnan(out[3]));
    scalar::spe_binary_2d<float, float, float, spe_binary_op::MUL_ADD>(lhs.data(), 0, 24, rhs.data(), 0, 24, out.data(),
                                                                       0, 24, 2, 3, 2, 3);
    EXPECT_EQ(out[0], 15);
    EXPECT_EQ(out[8], 90);
    scalar::spe_binary_2d<float, float, float, spe_binary_op::SUB>(lhs.data(), 0, 24, rhs.data(), 0, 24, lhs.data(), 0,
                                                                   24, 2, 3, 2, 3);
    EXPECT_EQ(lhs[0], -6);
    EXPECT_EQ(lhs[8], -6);
    EXPECT_EQ(lhs[3], 90);
}

TEST(Pointwise2DArtifacts, UnsupportedInstancesDoNotFallBackToThePublicABI) {
    EXPECT_THROW(SelectSpeUnary2DNs(0, int(SpeKernelDType::kInt8), int(SpeKernelDType::kInt8), int(spe_unary_op::Relu)),
                 std::invalid_argument);
    EXPECT_FALSE(
        SupportsSpeUnary2D(int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32), int(spe_unary_op::Clip)));
    EXPECT_FALSE(
        SupportsSpeUnary2D(int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16), int(spe_unary_op::Clip)));
    EXPECT_THROW(
        SelectSpeUnary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32), int(spe_unary_op::Clip)),
        std::invalid_argument);
    EXPECT_THROW(
        SelectSpeUnary2DNs(0, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16), int(spe_unary_op::Clip)),
        std::invalid_argument);
    EXPECT_THROW(SelectSpeCast2DNs(0, int(SpeKernelDType::kUnknown), int(SpeKernelDType::kFloat16)),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeCast2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kUnknown)),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeClip2DNs(0, int(SpeKernelDType::kBool)), std::invalid_argument);
    EXPECT_THROW(SelectSpeBitwiseUnary2DNs(0, int(SpeKernelDType::kFloat32), int(ext::spe_bitwise_op::Not)),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeRequantize2DNs(0, int(SpeKernelDType::kInt8), int(SpeKernelDType::kUInt8)),
                 std::invalid_argument);
}

template <typename T> constexpr int DTypeId() {
    if constexpr (std::is_same_v<T, float>) {
        return int(SpeKernelDType::kFloat32);
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        return int(SpeKernelDType::kFloat16);
    } else if constexpr (std::is_same_v<T, int8_t>) {
        return int(SpeKernelDType::kInt8);
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return int(SpeKernelDType::kUInt8);
    } else if constexpr (std::is_same_v<T, int16_t>) {
        return int(SpeKernelDType::kInt16);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return int(SpeKernelDType::kInt32);
    } else if constexpr (std::is_same_v<T, int64_t>) {
        return int(SpeKernelDType::kInt64);
    } else {
        static_assert(std::is_same_v<T, float>, "Unsupported pointwise 2D test dtype");
    }
}

template <typename T> constexpr const char * TypeName() {
    if constexpr (std::is_same_v<T, float>) {
        return "float";
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        return "_spe_fp16_";
    } else if constexpr (std::is_same_v<T, int8_t>) {
        return "int8_t";
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return "uint8_t";
    } else if constexpr (std::is_same_v<T, int16_t>) {
        return "int16_t";
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return "int32_t";
    } else if constexpr (std::is_same_v<T, int64_t>) {
        return "int64_t";
    } else {
        return "unknown";
    }
}

const char * UnaryOpName(spe_unary_op op) {
    switch (op) {
        case spe_unary_op::Relu:
            return "Relu";
        case spe_unary_op::LeakyRelu:
            return "LeakyRelu";
        case spe_unary_op::Sigmoid:
            return "Sigmoid";
        case spe_unary_op::HardSigmoid:
            return "HardSigmoid";
        case spe_unary_op::Swish:
            return "Swish";
        case spe_unary_op::HardSwish:
            return "HardSwish";
        case spe_unary_op::Elu:
            return "Elu";
        case spe_unary_op::Selu:
            return "Selu";
        case spe_unary_op::Celu:
            return "Celu";
        case spe_unary_op::GeluTanh:
            return "GeluTanh";
        case spe_unary_op::GeluErf:
            return "GeluErf";
        case spe_unary_op::Exp:
            return "Exp";
        case spe_unary_op::Sqrt:
            return "Sqrt";
        case spe_unary_op::Reciprocal:
            return "Reciprocal";
        case spe_unary_op::RSqrt:
            return "RSqrt";
        case spe_unary_op::Abs:
            return "Abs";
        case spe_unary_op::Neg:
            return "Neg";
        case spe_unary_op::Log:
            return "Log";
        case spe_unary_op::Erf:
            return "Erf";
        case spe_unary_op::Softplus:
            return "Softplus";
        case spe_unary_op::Softsign:
            return "Softsign";
        case spe_unary_op::Sin:
            return "Sin";
        case spe_unary_op::Cos:
            return "Cos";
        case spe_unary_op::Tan:
            return "Tan";
        case spe_unary_op::Sinh:
            return "Sinh";
        case spe_unary_op::Cosh:
            return "Cosh";
        case spe_unary_op::Tanh:
            return "Tanh";
        case spe_unary_op::Floor:
            return "Floor";
        case spe_unary_op::Ceil:
            return "Ceil";
        case spe_unary_op::Clip:
            return "Clip";
        default:
            return "UnknownUnaryOp";
    }
}

const char * BinaryOpName(spe_binary_op op) {
    switch (op) {
        case spe_binary_op::ADD:
            return "ADD";
        case spe_binary_op::SUB:
            return "SUB";
        case spe_binary_op::MUL:
            return "MUL";
        case spe_binary_op::DIV:
            return "DIV";
        case spe_binary_op::MUL_ADD:
            return "MUL_ADD";
        case spe_binary_op::POW:
            return "POW";
        case spe_binary_op::PReLU:
            return "PReLU";
        default:
            return "UnknownBinaryOp";
    }
}

template <typename I, typename O, bool RVV, spe_unary_op... Ops> void RunUnaryOps() {
    (([&] {
         SCOPED_TRACE(::testing::Message()
                      << "unary<" << TypeName<I>() << ", " << TypeName<O>() << ", " << UnaryOpName(Ops) << ">");
         UnaryPitchedRows<I, O, Ops, RVV>();
         if constexpr (RVV && Ops == spe_unary_op::Exp) {
             UnaryPitchedRows<I, O, Ops, RVV>(0);
         }
     }()),
     ...);
}

template <typename I, typename O, bool RVV, spe_unary_op... Ops> void RunQuantizedUnaryOps() {
    (([&] {
         SCOPED_TRACE(::testing::Message() << "unary_quantize<" << TypeName<I>() << ", " << TypeName<O>() << ", "
                                           << UnaryOpName(Ops) << ">");
         QuantizedUnaryPitchedRows<I, O, Ops, RVV>();
     }()),
     ...);
}

template <typename I, typename O, bool RVV, spe_binary_op... Ops> void RunBinaryOps() {
    (([&] {
         SCOPED_TRACE(::testing::Message()
                      << "binary<" << TypeName<I>() << ", " << TypeName<O>() << ", " << BinaryOpName(Ops) << ">");
         BinaryPitchedRows<I, O, Ops, RVV>();
     }()),
     ...);
}

template <typename T, bool RVV, spe_binary_op... Ops> void RunQuantizedBinaryOps() {
    (([&] {
         SCOPED_TRACE(::testing::Message() << "binary_quantize<" << TypeName<T>() << ", " << BinaryOpName(Ops) << ">");
         QuantizedBinaryRows<T, Ops, RVV>();
     }()),
     ...);
}

template <typename I, typename O, bool RVV> void RunCastPair() {
    SCOPED_TRACE(::testing::Message() << "cast<" << TypeName<I>() << ", " << TypeName<O>() << ">");
    CastPitchedRows<I, O, RVV>();
}

template <typename I, typename O, bool RVV> void RunQuantizePair() {
    SCOPED_TRACE(::testing::Message() << "quantize<" << TypeName<I>() << ", " << TypeName<O>() << ">");
    QuantizeOnnxRows<I, O, RVV>();
}

template <typename I, typename O, bool RVV> void RunDequantizePair() {
    SCOPED_TRACE(::testing::Message() << "dequantize<" << TypeName<I>() << ", " << TypeName<O>() << ">");
    DequantizePitchedRows<I, O, RVV>();
}

template <typename I, typename O, bool RVV> void RunRequantizePair() {
    SCOPED_TRACE(::testing::Message() << "requantize<" << TypeName<I>() << ", " << TypeName<O>() << ">");
    RequantizePitchedRows<I, O, RVV>();
}

template <bool RVV> void RunCorePointwiseSmoke() {
    RunUnaryOps<float, float, RVV, spe_unary_op::Relu, spe_unary_op::Sigmoid, spe_unary_op::Swish,
                spe_unary_op::GeluErf, spe_unary_op::Exp, spe_unary_op::RSqrt>();
    RunUnaryOps<_spe_fp16_, _spe_fp16_, RVV, spe_unary_op::Relu, spe_unary_op::GeluErf, spe_unary_op::Exp>();
    RunUnaryOps<_spe_fp16_, float, RVV, spe_unary_op::Exp>();
    RunQuantizedUnaryOps<int8_t, int8_t, RVV, spe_unary_op::Relu, spe_unary_op::Sigmoid, spe_unary_op::Swish>();
    RunQuantizedUnaryOps<uint8_t, uint8_t, RVV, spe_unary_op::Relu, spe_unary_op::Clip>();
    RunQuantizedUnaryOps<int8_t, float, RVV, spe_unary_op::Exp>();
    RunBinaryOps<float, float, RVV, spe_binary_op::ADD, spe_binary_op::MUL, spe_binary_op::DIV, spe_binary_op::PReLU>();
    RunBinaryOps<_spe_fp16_, _spe_fp16_, RVV, spe_binary_op::ADD, spe_binary_op::MUL, spe_binary_op::PReLU>();
    if constexpr (!RVV) {
        RunBinaryOps<int32_t, int32_t, false, spe_binary_op::ADD, spe_binary_op::MUL>();
    }
    RunQuantizedBinaryOps<int8_t, RVV, spe_binary_op::ADD, spe_binary_op::MUL, spe_binary_op::PReLU>();
    RunCastPair<float, _spe_fp16_, RVV>();
    RunCastPair<_spe_fp16_, float, RVV>();
    RunCastPair<int32_t, float, RVV>();
    RunQuantizePair<float, int8_t, RVV>();
    RunDequantizePair<int8_t, float, RVV>();
    RunDequantizePair<uint8_t, _spe_fp16_, RVV>();
    RunRequantizePair<int8_t, int8_t, RVV>();
}

TEST(Pointwise2DScalar, CoreUnaryBinaryCastAndQdqSmoke) {
    RunCorePointwiseSmoke<false>();
}

TEST(Pointwise2DScalar, UnaryFloatMatrix_Full) {
    RunUnaryOps<float, float, false, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Sigmoid,
                spe_unary_op::HardSigmoid, spe_unary_op::Swish, spe_unary_op::HardSwish, spe_unary_op::Elu,
                spe_unary_op::Selu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf, spe_unary_op::Exp,
                spe_unary_op::Sqrt, spe_unary_op::Reciprocal, spe_unary_op::RSqrt, spe_unary_op::Abs, spe_unary_op::Neg,
                spe_unary_op::Log, spe_unary_op::Erf, spe_unary_op::Softplus, spe_unary_op::Softsign, spe_unary_op::Sin,
                spe_unary_op::Cos, spe_unary_op::Tan, spe_unary_op::Sinh, spe_unary_op::Cosh, spe_unary_op::Tanh,
                spe_unary_op::Floor, spe_unary_op::Ceil>();
    RunUnaryOps<_spe_fp16_, float, false, spe_unary_op::Exp>();
    RunUnaryOps<_spe_fp16_, _spe_fp16_, false, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                spe_unary_op::Sigmoid, spe_unary_op::HardSigmoid, spe_unary_op::Swish, spe_unary_op::HardSwish,
                spe_unary_op::Elu, spe_unary_op::Selu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf, spe_unary_op::Exp,
                spe_unary_op::Sqrt, spe_unary_op::Reciprocal, spe_unary_op::RSqrt, spe_unary_op::Abs, spe_unary_op::Neg,
                spe_unary_op::Log, spe_unary_op::Erf, spe_unary_op::Softplus, spe_unary_op::Softsign, spe_unary_op::Sin,
                spe_unary_op::Cos, spe_unary_op::Tan, spe_unary_op::Sinh, spe_unary_op::Cosh, spe_unary_op::Floor,
                spe_unary_op::Ceil>();
}

TEST(Pointwise2DScalar, UnaryQuantizedMatrix_Full) {
    RunQuantizedUnaryOps<int8_t, int8_t, false, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                         spe_unary_op::Sigmoid, spe_unary_op::Clip, spe_unary_op::HardSigmoid, spe_unary_op::Swish,
                         spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf,
                         spe_unary_op::Abs, spe_unary_op::Erf>();
    RunQuantizedUnaryOps<uint8_t, uint8_t, false, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                         spe_unary_op::Sigmoid, spe_unary_op::Clip, spe_unary_op::HardSigmoid, spe_unary_op::Swish,
                         spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf,
                         spe_unary_op::Abs, spe_unary_op::Erf>();
    RunQuantizedUnaryOps<int8_t, float, false, spe_unary_op::Exp>();
}

TEST(Pointwise2DScalar, BinaryMatrix_Full) {
    RunBinaryOps<float, float, false, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL, spe_binary_op::DIV,
                 spe_binary_op::MUL_ADD, spe_binary_op::POW, spe_binary_op::PReLU>();
    RunBinaryOps<float, _spe_fp16_, false, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                 spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW>();
    RunBinaryOps<_spe_fp16_, _spe_fp16_, false, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                 spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW, spe_binary_op::PReLU>();
    RunBinaryOps<_spe_fp16_, float, false, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                 spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW>();
    RunBinaryOps<int64_t, int64_t, false, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                 spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW>();
    RunBinaryOps<int32_t, int32_t, false, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                 spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW>();
    RunQuantizedBinaryOps<int8_t, false, spe_binary_op::ADD, spe_binary_op::MUL, spe_binary_op::PReLU>();
    RunQuantizedBinaryOps<uint8_t, false, spe_binary_op::ADD, spe_binary_op::MUL>();
}

TEST(Pointwise2DScalar, CastAndQdqMatrix_Full) {
    RunCastPair<uint8_t, float, false>();
    RunCastPair<uint8_t, int32_t, false>();
    RunCastPair<uint8_t, int64_t, false>();
    RunCastPair<int32_t, float, false>();
    RunCastPair<int64_t, _spe_fp16_, false>();
    RunCastPair<int32_t, uint8_t, false>();
    RunCastPair<int32_t, int64_t, false>();
    RunCastPair<int64_t, float, false>();
    RunCastPair<int64_t, uint8_t, false>();
    RunCastPair<int64_t, int32_t, false>();
    RunCastPair<float, _spe_fp16_, false>();
    RunCastPair<float, int32_t, false>();
    RunCastPair<float, int64_t, false>();
    RunCastPair<_spe_fp16_, float, false>();
    RunCastPair<_spe_fp16_, int32_t, false>();
    RunCastPair<_spe_fp16_, int64_t, false>();
    RunQuantizePair<float, int16_t, false>();
    RunQuantizePair<float, int32_t, false>();
    RunQuantizePair<float, uint8_t, false>();
    RunQuantizePair<float, int8_t, false>();
    RunQuantizePair<_spe_fp16_, uint8_t, false>();
    RunQuantizePair<_spe_fp16_, int8_t, false>();
    RunDequantizePair<int16_t, float, false>();
    RunDequantizePair<int32_t, float, false>();
    RunDequantizePair<uint8_t, float, false>();
    RunDequantizePair<int8_t, float, false>();
    RunRequantizePair<int8_t, int8_t, false>();
    RunRequantizePair<uint8_t, uint8_t, false>();
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, CoreUnaryBinaryCastAndQdqSmoke) {
    RunCorePointwiseSmoke<true>();
}

TEST(Pointwise2DRvv, UnaryFloatMatrix_Full) {
    RunUnaryOps<float, float, true, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                spe_unary_op::Sigmoid, spe_unary_op::HardSigmoid, spe_unary_op::Swish, spe_unary_op::HardSwish,
                spe_unary_op::Elu, spe_unary_op::Selu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf, spe_unary_op::Exp,
                spe_unary_op::Sqrt, spe_unary_op::Reciprocal, spe_unary_op::RSqrt, spe_unary_op::Abs, spe_unary_op::Neg,
                spe_unary_op::Log, spe_unary_op::Sin, spe_unary_op::Cos, spe_unary_op::Erf>();
    RunUnaryOps<_spe_fp16_, float, true, spe_unary_op::Exp>();
    RunUnaryOps<_spe_fp16_, _spe_fp16_, true, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                spe_unary_op::Sigmoid, spe_unary_op::HardSigmoid, spe_unary_op::Swish, spe_unary_op::HardSwish,
                spe_unary_op::Elu, spe_unary_op::Selu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf, spe_unary_op::Exp,
                spe_unary_op::Sqrt, spe_unary_op::Reciprocal, spe_unary_op::RSqrt, spe_unary_op::Abs, spe_unary_op::Neg,
                spe_unary_op::Log, spe_unary_op::Sin, spe_unary_op::Cos, spe_unary_op::Erf>();
}

TEST(Pointwise2DRvv, UnaryQuantizedMatrix_Full) {
    RunQuantizedUnaryOps<int8_t, int8_t, true, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                         spe_unary_op::Sigmoid, spe_unary_op::Clip, spe_unary_op::HardSigmoid, spe_unary_op::Swish,
                         spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf>();
    RunQuantizedUnaryOps<uint8_t, uint8_t, true, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                         spe_unary_op::Sigmoid, spe_unary_op::Clip, spe_unary_op::HardSigmoid, spe_unary_op::Swish,
                         spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf>();
    RunQuantizedUnaryOps<int8_t, float, true, spe_unary_op::Exp>();
}

TEST(Pointwise2DRvv, BinaryMatrix_Full) {
    RunBinaryOps<float, float, true, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL, spe_binary_op::DIV,
                 spe_binary_op::MUL_ADD, spe_binary_op::POW, spe_binary_op::PReLU>();
    RunBinaryOps<_spe_fp16_, _spe_fp16_, true, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                 spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW, spe_binary_op::PReLU>();
    RunQuantizedBinaryOps<int8_t, true, spe_binary_op::PReLU, spe_binary_op::ADD, spe_binary_op::MUL>();
    RunQuantizedBinaryOps<uint8_t, true, spe_binary_op::ADD, spe_binary_op::MUL>();
}

TEST(Pointwise2DRvv, CastAndQdqMatrix_Full) {
    RunCastPair<uint8_t, float, true>();
    RunCastPair<uint8_t, int32_t, true>();
    RunCastPair<uint8_t, int64_t, true>();
    RunCastPair<int32_t, float, true>();
    RunCastPair<int32_t, uint8_t, true>();
    RunCastPair<int32_t, int64_t, true>();
    RunCastPair<int64_t, float, true>();
    RunCastPair<int64_t, uint8_t, true>();
    RunCastPair<int64_t, int32_t, true>();
    RunCastPair<float, _spe_fp16_, true>();
    RunCastPair<float, int32_t, true>();
    RunCastPair<float, int64_t, true>();
    RunCastPair<_spe_fp16_, float, true>();
    RunCastPair<_spe_fp16_, int32_t, true>();
    RunCastPair<_spe_fp16_, int64_t, true>();
    RunQuantizePair<float, int16_t, true>();
    RunQuantizePair<float, int32_t, true>();
    RunQuantizePair<float, uint8_t, true>();
    RunQuantizePair<float, int8_t, true>();
    RunQuantizePair<_spe_fp16_, uint8_t, true>();
    RunQuantizePair<_spe_fp16_, int8_t, true>();
    RunDequantizePair<int16_t, float, true>();
    RunDequantizePair<int32_t, float, true>();
    RunDequantizePair<uint8_t, float, true>();
    RunDequantizePair<int8_t, float, true>();
    RunRequantizePair<int8_t, int8_t, true>();
    RunRequantizePair<uint8_t, uint8_t, true>();
}

// Distinct signed row data makes reading a previous row or an ungenerated lane
// observable; complete allocations also expose stores into row gaps or guards.
void CheckDequantizeS8RowBatch(int64_t rows, int64_t cols, int64_t output_gap) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows << " cols=" << cols << " gap=" << output_gap);
    const int64_t output_pitch = cols + output_gap;
    for (int phase = 0; phase < 2; ++phase) {
        std::vector<int8_t> input(7 + rows * cols + 16, int8_t{ -101 });
        std::vector<float>  actual(3 + rows * output_pitch + 16, 27.25f), expected = actual;
        const int32_t       zero_point = phase == 0 ? -113 : 109;
        const float         scale      = phase == 0 ? 0.037f : 0.123f;
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < cols; ++col) {
                const int8_t value          = static_cast<int8_t>((row * 73 + col * 31 + phase * 67) % 256 - 128);
                input[7 + row * cols + col] = value;
                expected[3 + row * output_pitch + col] = static_cast<float>(int(value) - zero_point) * scale;
            }
        }
        const auto original = input;
        rvv::spe_dequantize_2d<int8_t, float>(input.data(), 7, cols, actual.data(), 3 * sizeof(float),
                                              output_pitch * sizeof(float), rows, cols, scale, zero_point);
        EXPECT_EQ(input, original);
        EXPECT_EQ(actual, expected);
    }
}

TEST(Pointwise2DRvv, DequantizeS8RowBatchPreservesSourceAndPitchGaps) {
    const int64_t capacity   = __riscv_vsetvlmax_e8m1();
    const int64_t cols       = capacity / 5 + 1;
    const int64_t batch_rows = capacity / cols;
    ASSERT_GE(batch_rows, 2);
    // Multiple batches, then a partial batch with >=2 rows. Later rows read
    // source lanes above the reduced row VL, including across m4 registers.
    CheckDequantizeS8RowBatch(2 * batch_rows + 2, cols, 9);
    CheckDequantizeS8RowBatch(9, 7, 13);
}

TEST(Pointwise2DRvv, DequantizeS8RowBatchTailAndEligibilityBoundaries) {
    const int64_t capacity = __riscv_vsetvlmax_e8m1();
    CheckDequantizeS8RowBatch(2, capacity / 2, 5);      // exactly two rows fit
    CheckDequantizeS8RowBatch(3, capacity / 2, 5);      // singleton resumes old VL loop
    CheckDequantizeS8RowBatch(3, capacity / 2 + 1, 5);  // only one row fits
    CheckDequantizeS8RowBatch(1, 7, 5);                 // single-row call
    CheckDequantizeS8RowBatch(3, capacity + 3, 5);      // original full-VL + tail loop
    CheckDequantizeS8RowBatch(3, capacity / 3, 0);      // dense output stays dense
}
#endif

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, MixedMultiplyCoversVectorVectorAndBothScalarDirections) {
    std::array<float, 20>      a, b;
    std::array<_spe_fp16_, 20> out;
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = 0.25f * (i + 1);
        b[i] = 0.5f * (i + 1);
    }
    for (auto shape : std::array<std::array<int64_t, 4>, 3>{
             { { 2, 3, 2, 3 }, { 2, 3, 2, 1 }, { 2, 1, 2, 3 } }
    }) {
        out.fill(static_cast<_spe_fp16_>(27));
        rvv::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL>(a.data(), 4, 24, b.data(), 8, 28, out.data(),
                                                                         2, 16, shape[0], shape[1], shape[2], shape[3]);
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 3; ++c) {
                Same(static_cast<_spe_fp16_>(a[1 + r * 6 + (shape[1] == 1 ? 0 : c)] *
                                             b[2 + r * 7 + (shape[3] == 1 ? 0 : c)]),
                     out[1 + r * 8 + c]);
            }
        }
        Same(static_cast<_spe_fp16_>(27), out[4]);
    }
}
#endif

template <auto Fn> void ExportedArtifact(SpeKernelNs selected, SpeKernelArch expected) {
    static volatile auto retained = Fn;
    EXPECT_NE(retained, nullptr);
    EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernel);
    EXPECT_EQ(selected.arch, expected);
}

template <typename I, auto Fn> void CheckBooleanCastRows() {
    constexpr int64_t      rows = 2, cols = 517, input_pitch = cols + 3, output_pitch = cols + 7;
    constexpr I            high = sizeof(I) == 8 ? static_cast<I>(int64_t{ 1 } << 40) : I{ 256 };
    const std::array<I, 7> values{ 0, 1, -1, 256, -256, high, std::numeric_limits<I>::min() };
    std::vector<I>         input(1 + rows * input_pitch, 0);
    std::vector<uint8_t>   output(2 + rows * output_pitch, 0xa5), expected = output;
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < cols; ++col) {
            const auto value                       = values[(row + col) % values.size()];
            input[1 + row * input_pitch + col]     = value;
            expected[2 + row * output_pitch + col] = value != 0;
        }
    }

    Fn(input.data(), sizeof(I), input_pitch * sizeof(I), output.data(), 2, output_pitch, rows, cols);
    EXPECT_EQ(output, expected);
}

template <typename F, auto Fn> void CheckFloatBooleanCastRows() {
    constexpr int64_t          rows = 2, cols = 517, input_pitch = cols + 3, output_pitch = cols + 7;
    const std::array<float, 8> raw{ 0.0f,
                                    -0.0f,
                                    1.0f,
                                    -0.25f,
                                    1e-4f,
                                    std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity(),
                                    std::numeric_limits<float>::quiet_NaN() };
    std::vector<F>             input(1 + rows * input_pitch, static_cast<F>(0.0f));
    std::vector<uint8_t>       output(2 + rows * output_pitch, 0xa5), expected = output;
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < cols; ++col) {
            const float value                      = raw[(row + col) % raw.size()];
            input[1 + row * input_pitch + col]     = static_cast<F>(value);
            expected[2 + row * output_pitch + col] = (value != 0.0f) ? 1u : 0u;
        }
    }

    Fn(input.data(), sizeof(F), input_pitch * sizeof(F), output.data(), 2, output_pitch, rows, cols);
    EXPECT_EQ(output, expected);
}

TEST(Pointwise2DBooleanCast, ScalarPreservesNonzeroSemanticsAndRowGaps) {
    const auto output_dtype = SpeKernelDTypeId("bool");
    ExportedArtifact<&scalar::spe_cast_2d<int32_t, bool>>(
        SelectSpeCast2DNs(0, int(SpeKernelDType::kInt32), output_dtype), SpeKernelArch::kScalar);
    ExportedArtifact<&scalar::spe_cast_2d<int64_t, bool>>(
        SelectSpeCast2DNs(0, int(SpeKernelDType::kInt64), output_dtype), SpeKernelArch::kScalar);
    ExportedArtifact<&scalar::spe_cast_2d<float, bool>>(
        SelectSpeCast2DNs(0, int(SpeKernelDType::kFloat32), output_dtype), SpeKernelArch::kScalar);
    ExportedArtifact<&scalar::spe_cast_2d<_spe_fp16_, bool>>(
        SelectSpeCast2DNs(0, int(SpeKernelDType::kFloat16), output_dtype), SpeKernelArch::kScalar);
    CheckBooleanCastRows<int32_t, &scalar::spe_cast_2d<int32_t, bool>>();
    CheckBooleanCastRows<int64_t, &scalar::spe_cast_2d<int64_t, bool>>();
    CheckFloatBooleanCastRows<float, &scalar::spe_cast_2d<float, bool>>();
    CheckFloatBooleanCastRows<_spe_fp16_, &scalar::spe_cast_2d<_spe_fp16_, bool>>();
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DBooleanCast, RvvPreservesNonzeroSemanticsAndVectorTails) {
    SpineArchInfoDef arch{};
    arch.fields.core_ext_info.fields.rvv = 1;
    const auto output_dtype              = SpeKernelDTypeId("bool");
    ExportedArtifact<&rvv::spe_cast_2d<int32_t, bool>>(
        SelectSpeCast2DNs(arch.value, int(SpeKernelDType::kInt32), output_dtype), SpeKernelArch::kRvv);
    ExportedArtifact<&rvv::spe_cast_2d<int64_t, bool>>(
        SelectSpeCast2DNs(arch.value, int(SpeKernelDType::kInt64), output_dtype), SpeKernelArch::kRvv);
    ExportedArtifact<&rvv::spe_cast_2d<float, bool>>(
        SelectSpeCast2DNs(arch.value, int(SpeKernelDType::kFloat32), output_dtype), SpeKernelArch::kRvv);
    ExportedArtifact<&rvv::spe_cast_2d<_spe_fp16_, bool>>(
        SelectSpeCast2DNs(arch.value, int(SpeKernelDType::kFloat16), output_dtype), SpeKernelArch::kRvv);
    CheckBooleanCastRows<int32_t, &rvv::spe_cast_2d<int32_t, bool>>();
    CheckBooleanCastRows<int64_t, &rvv::spe_cast_2d<int64_t, bool>>();
    CheckFloatBooleanCastRows<float, &rvv::spe_cast_2d<float, bool>>();
    CheckFloatBooleanCastRows<_spe_fp16_, &rvv::spe_cast_2d<_spe_fp16_, bool>>();
}
#endif

template <typename I, typename O, spe_unary_op... Ops> void ExportScalarUnary(uint64_t arch) {
    (ExportedArtifact<&scalar::spe_unary_2d<I, O, Ops>>(SelectSpeUnary2DNs(arch, DTypeId<I>(), DTypeId<O>(), int(Ops)),
                                                        SpeKernelArch::kScalar),
     ...);
}

template <typename I, typename O, spe_unary_op... Ops> void ExportScalarQuantizedUnary(uint64_t arch) {
    (ExportedArtifact<&scalar::spe_unary_2d_quantize<I, O, Ops>>(
         SelectSpeUnary2DQuantizeNs(arch, DTypeId<I>(), DTypeId<O>(), int(Ops)), SpeKernelArch::kScalar),
     ...);
}

template <typename I, typename O, spe_binary_op... Ops> void ExportScalarBinary(uint64_t arch) {
    (ExportedArtifact<&scalar::spe_binary_2d<I, I, O, Ops>>(
         SelectSpeBinary2DNs(arch, DTypeId<I>(), DTypeId<I>(), DTypeId<O>(), int(Ops)), SpeKernelArch::kScalar),
     ...);
}

template <typename T, spe_binary_op... Ops> void ExportScalarQuantizedBinary(uint64_t arch) {
    (ExportedArtifact<&scalar::spe_binary_2d_quantize<T, T, T, Ops>>(
         SelectSpeBinary2DQuantizeNs(arch, DTypeId<T>(), DTypeId<T>(), DTypeId<T>(), int(Ops)), SpeKernelArch::kScalar),
     ...);
}

template <typename I, typename O> void ExportScalarCast(uint64_t arch) {
    ExportedArtifact<&scalar::spe_cast_2d<I, O>>(SelectSpeCast2DNs(arch, DTypeId<I>(), DTypeId<O>()),
                                                 SpeKernelArch::kScalar);
}

template <typename I, typename O> void ExportScalarQuantize(uint64_t arch) {
    ExportedArtifact<&scalar::spe_quantize_2d<I, O>>(SelectSpeQuantize2DNs(arch, DTypeId<I>(), DTypeId<O>()),
                                                     SpeKernelArch::kScalar);
}

template <typename I, typename O> void ExportScalarDequantize(uint64_t arch) {
    ExportedArtifact<&scalar::spe_dequantize_2d<I, O>>(SelectSpeDequantize2DNs(arch, DTypeId<I>(), DTypeId<O>()),
                                                       SpeKernelArch::kScalar);
}

template <typename I, typename O> void ExportScalarRequantize(uint64_t arch) {
    ExportedArtifact<&scalar::spe_requantize_2d<I, O>>(SelectSpeRequantize2DNs(arch, DTypeId<I>(), DTypeId<O>()),
                                                       SpeKernelArch::kScalar);
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
template <typename I, typename O, spe_unary_op... Ops> void ExportRvvUnary(uint64_t arch) {
    (ExportedArtifact<&rvv::spe_unary_2d<I, O, Ops>>(SelectSpeUnary2DNs(arch, DTypeId<I>(), DTypeId<O>(), int(Ops)),
                                                     SpeKernelArch::kRvv),
     ...);
}

template <typename I, typename O, spe_unary_op... Ops> void ExportRvvQuantizedUnary(uint64_t arch) {
    (ExportedArtifact<&rvv::spe_unary_2d_quantize<I, O, Ops>>(
         SelectSpeUnary2DQuantizeNs(arch, DTypeId<I>(), DTypeId<O>(), int(Ops)), SpeKernelArch::kRvv),
     ...);
}

template <typename I, typename O, spe_binary_op... Ops> void ExportRvvBinary(uint64_t arch) {
    (ExportedArtifact<&rvv::spe_binary_2d<I, I, O, Ops>>(
         SelectSpeBinary2DNs(arch, DTypeId<I>(), DTypeId<I>(), DTypeId<O>(), int(Ops)), SpeKernelArch::kRvv),
     ...);
}

template <typename T, spe_binary_op... Ops> void ExportRvvQuantizedBinary(uint64_t arch) {
    (ExportedArtifact<&rvv::spe_binary_2d_quantize<T, T, T, Ops>>(
         SelectSpeBinary2DQuantizeNs(arch, DTypeId<T>(), DTypeId<T>(), DTypeId<T>(), int(Ops)), SpeKernelArch::kRvv),
     ...);
}

template <typename I, typename O> void ExportRvvCast(uint64_t arch) {
    ExportedArtifact<&rvv::spe_cast_2d<I, O>>(SelectSpeCast2DNs(arch, DTypeId<I>(), DTypeId<O>()), SpeKernelArch::kRvv);
}

template <typename I, typename O> void ExportRvvQuantize(uint64_t arch) {
    ExportedArtifact<&rvv::spe_quantize_2d<I, O>>(SelectSpeQuantize2DNs(arch, DTypeId<I>(), DTypeId<O>()),
                                                  SpeKernelArch::kRvv);
}

template <typename I, typename O> void ExportRvvDequantize(uint64_t arch) {
    ExportedArtifact<&rvv::spe_dequantize_2d<I, O>>(SelectSpeDequantize2DNs(arch, DTypeId<I>(), DTypeId<O>()),
                                                    SpeKernelArch::kRvv);
}

template <typename I, typename O> void ExportRvvRequantize(uint64_t arch) {
    ExportedArtifact<&rvv::spe_requantize_2d<I, O>>(SelectSpeRequantize2DNs(arch, DTypeId<I>(), DTypeId<O>()),
                                                    SpeKernelArch::kRvv);
}
#endif

TEST(Pointwise2DArtifacts, EveryRegisteredInstanceLinksToItsDeclaredScope) {
    constexpr uint64_t scalar_arch = 0;
    ExportScalarDequantize<uint8_t, _spe_fp16_>(scalar_arch);
    ExportScalarUnary<
        float, float, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Sigmoid, spe_unary_op::HardSigmoid,
        spe_unary_op::Swish, spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::Selu, spe_unary_op::Celu,
        spe_unary_op::GeluTanh, spe_unary_op::GeluErf, spe_unary_op::Exp, spe_unary_op::Sqrt, spe_unary_op::Reciprocal,
        spe_unary_op::RSqrt, spe_unary_op::Abs, spe_unary_op::Neg, spe_unary_op::Log, spe_unary_op::Erf,
        spe_unary_op::Softplus, spe_unary_op::Softsign, spe_unary_op::Sin, spe_unary_op::Cos, spe_unary_op::Tan,
        spe_unary_op::Sinh, spe_unary_op::Cosh, spe_unary_op::Tanh, spe_unary_op::Floor, spe_unary_op::Ceil>(
        scalar_arch);
    ExportScalarUnary<_spe_fp16_, float, spe_unary_op::Exp>(scalar_arch);
    ExportScalarUnary<
        _spe_fp16_, _spe_fp16_, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh, spe_unary_op::Sigmoid,
        spe_unary_op::HardSigmoid, spe_unary_op::Swish, spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::Selu,
        spe_unary_op::Celu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf, spe_unary_op::Exp, spe_unary_op::Sqrt,
        spe_unary_op::Reciprocal, spe_unary_op::RSqrt, spe_unary_op::Abs, spe_unary_op::Neg, spe_unary_op::Log,
        spe_unary_op::Erf, spe_unary_op::Softplus, spe_unary_op::Softsign, spe_unary_op::Sin, spe_unary_op::Cos,
        spe_unary_op::Tan, spe_unary_op::Sinh, spe_unary_op::Cosh, spe_unary_op::Floor, spe_unary_op::Ceil>(
        scalar_arch);
    ExportScalarQuantizedUnary<int8_t, int8_t, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                               spe_unary_op::Sigmoid, spe_unary_op::Clip, spe_unary_op::HardSigmoid,
                               spe_unary_op::Swish, spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::GeluTanh,
                               spe_unary_op::GeluErf, spe_unary_op::Abs, spe_unary_op::Erf>(scalar_arch);
    ExportScalarQuantizedUnary<uint8_t, uint8_t, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                               spe_unary_op::Sigmoid, spe_unary_op::Clip, spe_unary_op::HardSigmoid,
                               spe_unary_op::Swish, spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::GeluTanh,
                               spe_unary_op::GeluErf, spe_unary_op::Abs, spe_unary_op::Erf>(scalar_arch);
    ExportScalarQuantizedUnary<int8_t, float, spe_unary_op::Exp>(scalar_arch);
    ExportScalarQuantizedBinary<int8_t, spe_binary_op::ADD, spe_binary_op::MUL, spe_binary_op::PReLU>(scalar_arch);
    ExportScalarQuantizedBinary<uint8_t, spe_binary_op::ADD, spe_binary_op::MUL>(scalar_arch);
    ExportScalarCast<int8_t, int32_t>(scalar_arch);
    {
        std::array<int8_t, 4>  in{ -128, -1, 0, 127 };
        std::array<int32_t, 4> out{};
        scalar::spe_cast_2d<int8_t, int32_t>(in.data(), 0, 4, out.data(), 0, 16, 1, 4);
        EXPECT_EQ(out, (std::array<int32_t, 4>{ -128, -1, 0, 127 }));
    }
    ExportScalarCast<uint8_t, float>(scalar_arch);
    ExportScalarCast<uint8_t, _spe_fp16_>(scalar_arch);
    ExportScalarCast<uint8_t, int32_t>(scalar_arch);
    ExportScalarCast<uint8_t, int64_t>(scalar_arch);
    ExportScalarCast<int32_t, float>(scalar_arch);
    ExportScalarCast<int32_t, _spe_fp16_>(scalar_arch);
    ExportScalarCast<int64_t, _spe_fp16_>(scalar_arch);
    ExportScalarCast<int32_t, uint8_t>(scalar_arch);
    ExportScalarCast<int32_t, int64_t>(scalar_arch);
    ExportScalarCast<int64_t, float>(scalar_arch);
    ExportScalarCast<int64_t, uint8_t>(scalar_arch);
    ExportScalarCast<int64_t, int32_t>(scalar_arch);
    ExportScalarCast<float, _spe_fp16_>(scalar_arch);
    ExportScalarCast<float, int32_t>(scalar_arch);
    ExportScalarCast<float, int64_t>(scalar_arch);
    ExportScalarCast<_spe_fp16_, float>(scalar_arch);
    ExportScalarCast<_spe_fp16_, int32_t>(scalar_arch);
    ExportScalarCast<_spe_fp16_, int64_t>(scalar_arch);
    ExportScalarBinary<float, float, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL, spe_binary_op::DIV,
                       spe_binary_op::MUL_ADD, spe_binary_op::POW, spe_binary_op::PReLU>(scalar_arch);
    ExportScalarBinary<float, _spe_fp16_, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                       spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW>(scalar_arch);
    ExportScalarBinary<_spe_fp16_, _spe_fp16_, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                       spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW, spe_binary_op::PReLU>(
        scalar_arch);
    ExportScalarBinary<_spe_fp16_, float, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                       spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW>(scalar_arch);
    ExportScalarBinary<int64_t, int64_t, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL, spe_binary_op::DIV,
                       spe_binary_op::MUL_ADD, spe_binary_op::POW>(scalar_arch);
    ExportScalarBinary<int32_t, int32_t, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL, spe_binary_op::DIV,
                       spe_binary_op::MUL_ADD, spe_binary_op::POW>(scalar_arch);
    ExportScalarQuantize<float, int16_t>(scalar_arch);
    ExportScalarQuantize<float, int32_t>(scalar_arch);
    ExportScalarQuantize<float, uint8_t>(scalar_arch);
    ExportScalarQuantize<float, int8_t>(scalar_arch);
    ExportScalarQuantize<_spe_fp16_, uint8_t>(scalar_arch);
    ExportScalarQuantize<_spe_fp16_, int8_t>(scalar_arch);
    ExportScalarDequantize<int16_t, float>(scalar_arch);
    ExportScalarDequantize<int32_t, float>(scalar_arch);
    ExportScalarDequantize<uint8_t, float>(scalar_arch);
    ExportScalarDequantize<int8_t, float>(scalar_arch);
    ExportScalarRequantize<int8_t, int8_t>(scalar_arch);
    ExportScalarRequantize<uint8_t, uint8_t>(scalar_arch);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    SpineArchInfoDef info{};
    info.fields.core_ext_info.fields.rvv = 1;
    const uint64_t rvv_arch              = info.value;
    ExportRvvUnary<float, float, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh, spe_unary_op::Sigmoid,
                   spe_unary_op::HardSigmoid, spe_unary_op::Swish, spe_unary_op::HardSwish, spe_unary_op::Elu,
                   spe_unary_op::Selu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf, spe_unary_op::Exp,
                   spe_unary_op::Sqrt, spe_unary_op::Reciprocal, spe_unary_op::RSqrt, spe_unary_op::Abs,
                   spe_unary_op::Neg, spe_unary_op::Log, spe_unary_op::Sin, spe_unary_op::Cos, spe_unary_op::Erf,
                   spe_unary_op::Softplus, spe_unary_op::Expm1, spe_unary_op::Log1p, spe_unary_op::Floor,
                   spe_unary_op::Ceil, spe_unary_op::Softsign, spe_unary_op::Celu, spe_unary_op::Tan,
                   spe_unary_op::Sinh, spe_unary_op::Cosh>(rvv_arch);
    ExportRvvUnary<_spe_fp16_, float, spe_unary_op::Exp>(rvv_arch);
    ExportRvvUnary<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                   spe_unary_op::Sigmoid, spe_unary_op::HardSigmoid, spe_unary_op::Swish, spe_unary_op::HardSwish,
                   spe_unary_op::Elu, spe_unary_op::Selu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf,
                   spe_unary_op::Exp, spe_unary_op::Sqrt, spe_unary_op::Reciprocal, spe_unary_op::RSqrt,
                   spe_unary_op::Abs, spe_unary_op::Neg, spe_unary_op::Log, spe_unary_op::Sin, spe_unary_op::Cos,
                   spe_unary_op::Erf, spe_unary_op::Softplus, spe_unary_op::Expm1, spe_unary_op::Log1p,
                   spe_unary_op::Floor, spe_unary_op::Ceil, spe_unary_op::Softsign, spe_unary_op::Celu,
                   spe_unary_op::Tan, spe_unary_op::Sinh, spe_unary_op::Cosh>(rvv_arch);
    ExportRvvQuantizedUnary<int8_t, int8_t, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                            spe_unary_op::Sigmoid, spe_unary_op::Clip, spe_unary_op::HardSigmoid, spe_unary_op::Swish,
                            spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf,
                            spe_unary_op::Abs, spe_unary_op::Erf>(rvv_arch);
    ExportRvvQuantizedUnary<uint8_t, uint8_t, spe_unary_op::Relu, spe_unary_op::LeakyRelu, spe_unary_op::Tanh,
                            spe_unary_op::Sigmoid, spe_unary_op::Clip, spe_unary_op::HardSigmoid, spe_unary_op::Swish,
                            spe_unary_op::HardSwish, spe_unary_op::Elu, spe_unary_op::GeluTanh, spe_unary_op::GeluErf,
                            spe_unary_op::Abs, spe_unary_op::Erf>(rvv_arch);
    ExportRvvQuantizedUnary<int8_t, float, spe_unary_op::Exp>(rvv_arch);
    ExportRvvQuantizedBinary<int8_t, spe_binary_op::PReLU, spe_binary_op::ADD, spe_binary_op::MUL>(rvv_arch);
    ExportRvvQuantizedBinary<uint8_t, spe_binary_op::ADD, spe_binary_op::MUL>(rvv_arch);
    ExportRvvCast<uint8_t, float>(rvv_arch);
    ExportRvvCast<uint8_t, _spe_fp16_>(rvv_arch);
    ExportRvvCast<int8_t, int32_t>(rvv_arch);
    ExportRvvCast<uint8_t, int32_t>(rvv_arch);
    ExportRvvCast<uint8_t, int64_t>(rvv_arch);
    ExportRvvCast<int32_t, float>(rvv_arch);
    ExportRvvCast<int32_t, _spe_fp16_>(rvv_arch);
    ExportRvvCast<int32_t, uint8_t>(rvv_arch);
    ExportRvvCast<int32_t, int64_t>(rvv_arch);
    ExportRvvCast<int64_t, float>(rvv_arch);
    ExportRvvCast<int64_t, uint8_t>(rvv_arch);
    ExportRvvCast<int64_t, int32_t>(rvv_arch);
    ExportRvvCast<float, _spe_fp16_>(rvv_arch);
    ExportRvvCast<float, int32_t>(rvv_arch);
    ExportRvvCast<float, int64_t>(rvv_arch);
    ExportRvvCast<_spe_fp16_, float>(rvv_arch);
    ExportRvvCast<_spe_fp16_, int32_t>(rvv_arch);
    ExportRvvCast<_spe_fp16_, int64_t>(rvv_arch);
    ExportRvvBinary<int32_t, int32_t, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL, spe_binary_op::DIV>(
        rvv_arch);
    ExportRvvBinary<int64_t, int64_t, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL, spe_binary_op::DIV>(
        rvv_arch);
    ExportRvvBinary<float, float, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL, spe_binary_op::DIV,
                    spe_binary_op::MUL_ADD, spe_binary_op::POW, spe_binary_op::PReLU, spe_binary_op::ModTrunc>(
        rvv_arch);
    ExportRvvBinary<_spe_fp16_, _spe_fp16_, spe_binary_op::ADD, spe_binary_op::SUB, spe_binary_op::MUL,
                    spe_binary_op::DIV, spe_binary_op::MUL_ADD, spe_binary_op::POW, spe_binary_op::PReLU,
                    spe_binary_op::ModTrunc>(rvv_arch);
    ExportRvvBinary<float, _spe_fp16_, spe_binary_op::MUL>(rvv_arch);
    ExportRvvQuantize<float, int16_t>(rvv_arch);
    ExportRvvQuantize<float, int32_t>(rvv_arch);
    ExportRvvQuantize<float, uint8_t>(rvv_arch);
    ExportRvvQuantize<float, int8_t>(rvv_arch);
    ExportRvvQuantize<_spe_fp16_, uint8_t>(rvv_arch);
    ExportRvvQuantize<_spe_fp16_, int8_t>(rvv_arch);
    ExportRvvDequantize<int16_t, float>(rvv_arch);
    ExportRvvDequantize<int32_t, float>(rvv_arch);
    ExportRvvDequantize<uint8_t, float>(rvv_arch);
    ExportRvvDequantize<uint8_t, _spe_fp16_>(rvv_arch);
    ExportRvvDequantize<int8_t, float>(rvv_arch);
    ExportRvvRequantize<int8_t, int8_t>(rvv_arch);
    ExportRvvRequantize<uint8_t, uint8_t>(rvv_arch);
#endif
}

template <bool RVV> void QuantizeI32SaturatesAfterZeroPoint() {
    // Normalized values can exceed i32 yet become representable after zp.
    std::array<float, 6> input{ 0.5f, -0.5f, 3e9f, -3e9f, 1e30f, -1e30f };
    for (const int32_t zp : { 1000000001, -1000000001 }) {
        std::array<int32_t, 6> output;
        auto                   candidate = &scalar::spe_quantize_2d<float, int32_t>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &rvv::spe_quantize_2d<float, int32_t>;
        }
#endif
        candidate(input.data(), 0, sizeof(input), output.data(), 0, sizeof(output), 1, input.size(), 1.f, zp);
        for (size_t i = 0; i < input.size(); ++i) {
            const double expected =
                std::clamp(std::nearbyint(double(input[i])) + zp, double(INT32_MIN), double(INT32_MAX));
            EXPECT_EQ(output[i], static_cast<int32_t>(expected));
        }
    }
}

TEST(Pointwise2DScalar, QuantizeI32SaturatesAfterZeroPoint) {
    QuantizeI32SaturatesAfterZeroPoint<false>();
}
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, QuantizeI32SaturatesAfterZeroPoint) {
    QuantizeI32SaturatesAfterZeroPoint<true>();
}
#endif

template <bool RVV> void RequantizeExactInPlace() {
    for (auto encoding : std::array<std::array<float, 2>, 3>{
             { { 0.125f, 0.25f }, { 1.0f, 0.125f }, { 65536.0f, 1.0f } }
    }) {
        constexpr int64_t   rows = 5, cols = 517, pitch = cols + 9;
        std::vector<int8_t> actual(rows * pitch + 13, 29), expected;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                actual[3 + r * pitch + c] = static_cast<int8_t>(c % 255 - 127);
            }
        }
        expected       = actual;
        auto candidate = &scalar::spe_requantize_2d<int8_t, int8_t>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &rvv::spe_requantize_2d<int8_t, int8_t>;
        }
#endif
        candidate(actual.data(), 3, pitch, actual.data(), 3, pitch, rows, cols, encoding[0], 3, encoding[1], 5);
        const float ratio = encoding[0] / encoding[1];
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const size_t idx   = 3 + r * pitch + c;
                // These power-of-two scales are exact for both scalar and RVV.
                const float  value = (static_cast<float>(expected[idx]) - 3.0f) * ratio + 5.0f;
                expected[idx]      = static_cast<int8_t>(std::nearbyintf(std::clamp(value, -128.0f, 127.0f)));
            }
        }
        EXPECT_EQ(actual, expected);
    }
}

TEST(Pointwise2DScalar, RequantizeAliasSaturatesLargeRatios) {
    RequantizeExactInPlace<false>();
}
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, RequantizeAliasSaturatesLargeRatios) {
    RequantizeExactInPlace<true>();
}

TEST(Pointwise2DRvv, SignedRequantizeIsIndependentOfRowGrouping) {
    // With these scales, -112 maps to -97.48042 in FP32 but rounds to -97.5 after the FP16 FMA.
    constexpr float   in_scale = 0.050138872f, out_scale = 0.03798511f;
    constexpr int64_t cols = 517, in_pitch = cols + 7, out_pitch = cols + 11;
    for (int64_t rows : { 1, 3, 4, 5, 8 }) {
        SCOPED_TRACE(rows);
        std::vector<int8_t> input(3 + rows * in_pitch, 42);
        std::vector<int8_t> grouped(5 + rows * out_pitch, 27), single = grouped, expected = grouped;
        const float         ratio = static_cast<_Float16>(in_scale / out_scale);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                input[3 + r * in_pitch + c] = static_cast<int8_t>(c % 256 - 128);
            }
        }
        auto requantize = [&](int64_t row, int64_t count, std::vector<int8_t> & output) {
            rvv::spe_requantize_2d<int8_t, int8_t>(input.data(), 3 + row * in_pitch, in_pitch, output.data(),
                                                   5 + row * out_pitch, out_pitch, count, cols, in_scale, -123,
                                                   out_scale, -112);
        };
        requantize(0, rows, grouped);
        for (int64_t r = 0; r < rows; ++r) {
            requantize(r, 1, single);
            for (int64_t c = 0; c < cols; ++c) {
                const float centered = input[3 + r * in_pitch + c] + 123;
                const float scaled   = static_cast<_Float16>(std::fma(centered, ratio, -112.f));
                expected[5 + r * out_pitch + c] =
                    static_cast<int8_t>(std::nearbyintf(std::clamp(scaled, -128.f, 127.f)));
            }
            EXPECT_EQ(grouped[5 + r * out_pitch + 16], -98);
        }
        EXPECT_EQ(grouped, single);
        EXPECT_EQ(grouped, expected);
    }
}

TEST(Pointwise2DRvv, SignedRequantizePreservesZeroAndSaturation) {
    std::array<int8_t, 3> input{ 125, 126, 127 }, output{};
    for (float scale : { 256.f, 300.125f, 65536.f, std::numeric_limits<float>::max() }) {
        for (int zero : { -128, 1, 127 }) {
            rvv::spe_requantize_2d<int8_t, int8_t>(input.data(), 0, 3, output.data(), 0, 3, 1, 3, scale, 126, 1.f,
                                                   zero);
            EXPECT_EQ(output, (std::array<int8_t, 3>{ -128, static_cast<int8_t>(zero), 127 }));
        }
    }
}
#endif

// A finite tiny output scale can saturate the f32->i32 conversion. Adding
// a positive zero point must not wrap that value negative before I8 clipping.
template <bool RVV> void UnarySaturatedConversionKeepsZeroPoint() {
    for (const int64_t cols : { 257, 517 }) {
        constexpr int64_t   rows  = 2;
        const int64_t       pitch = cols + 7;
        std::vector<int8_t> input(rows * pitch, 0), output(rows * pitch + 1, 29);
        spe_unary_config    config{};
        config.op             = spe_unary_op::Sigmoid;
        config.precision_mode = 1;
        auto candidate        = &scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (RVV) {
            candidate = &rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>;
        }
#endif
        candidate(input.data(), 0, pitch, output.data(), 0, pitch, rows, cols, &config, 1e-20f, 0, 1e-20f, 17);
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < pitch; ++col) {
                ASSERT_EQ(output[row * pitch + col], col < cols ? 127 : 29) << cols << ":" << row << ":" << col;
            }
        }
        EXPECT_EQ(output.back(), 29);
    }
}

TEST(Pointwise2DScalar, UnarySaturatedConversionKeepsZeroPoint) {
    UnarySaturatedConversionKeepsZeroPoint<false>();
}
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, UnarySaturatedConversionKeepsZeroPoint) {
    UnarySaturatedConversionKeepsZeroPoint<true>();
}
#endif

// Fusion must preserve DQ -> F32 Sigmoid -> Q even at output-code
// boundaries; a one-code unary tolerance can accumulate through SE gates.
TEST(Pointwise2DScalar, SignedSigmoidRoundsBeforeOddZeroPoint) {
    std::array<int8_t, 256> input{}, fused{}, expected{};
    std::array<float, 256>  decoded{}, sigmoid{};
    for (int i = 0; i < 256; ++i) {
        input[i]   = static_cast<int8_t>(i - 128);
        decoded[i] = (input[i] - 3) * .125f;
    }
    scalar::spe_unary_2d<float, float, spe_unary_op::Sigmoid>(decoded.data(), 0, sizeof(decoded), sigmoid.data(), 0,
                                                              sizeof(sigmoid), 1, 256, nullptr);
    for (int zero : { -3, 1 }) {
        scalar::spe_quantize_2d<float, int8_t>(sigmoid.data(), 0, sizeof(sigmoid), expected.data(), 0, 256, 1, 256, 1.f,
                                               zero);
        scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(input.data(), 0, 256, fused.data(), 0, 256,
                                                                             1, 256, nullptr, .125f, 3, 1.f, zero);
        EXPECT_EQ(fused[131], zero);  // Sigmoid(0) = 0.5 rounds to even zero.
        EXPECT_EQ(fused, expected);
    }
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, SignedSigmoidPreservesExplicitQdqRounding) {
    spe_unary_config config{};
    config.op = spe_unary_op::Sigmoid;
    for (int mode : { 0, 1 }) {
        config.precision_mode = mode;
        for (int64_t cols : { 257, 517 }) {
            constexpr int64_t   rows  = 2;
            const int64_t       pitch = cols + 7;
            std::vector<int8_t> input(rows * pitch + 5, 29), actual(rows * pitch + 5, 29), expected = actual;
            std::vector<float>  decoded(cols), sigmoid(cols);
            for (int64_t row = 0; row < rows; ++row) {
                for (int64_t col = 0; col < cols; ++col) {
                    input[3 + row * pitch + col] = static_cast<int8_t>(col % 256 - 128);
                }
            }
            for (const float in_scale : { 0.02f, 0.125f, 1.f }) {
                for (const int in_zero : { -48, 51 }) {
                    constexpr float out_scale = 1.f / 255.f;
                    constexpr int   out_zero  = -128;
                    actual.assign(actual.size(), 29);
                    for (int64_t row = 0; row < rows; ++row) {
                        for (int64_t col = 0; col < cols; ++col) {
                            decoded[col] = (float(input[3 + row * pitch + col]) - in_zero) * in_scale;
                        }
                        rvv::spe_unary_2d<float, float, spe_unary_op::Sigmoid>(decoded.data(), 0, cols * sizeof(float),
                                                                               sigmoid.data(), 0, cols * sizeof(float),
                                                                               1, cols, &config);
                        for (int64_t col = 0; col < cols; ++col) {
                            const float code = std::nearbyintf(sigmoid[col] * (1.f / out_scale)) + out_zero;
                            expected[3 + row * pitch + col] = static_cast<int8_t>(std::clamp(code, -128.f, 127.f));
                        }
                    }
                    rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(
                        input.data(), 3, pitch, actual.data(), 3, pitch, rows, cols, &config, in_scale, in_zero,
                        out_scale, out_zero);
                    ASSERT_EQ(actual, expected) << mode << ":" << cols << ":" << in_scale << ":" << in_zero;
                }
            }
        }
    }
}
#endif

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
void CheckPitchedAdd(int64_t              rows,
                     int64_t              cols,
                     int64_t              lp,
                     int64_t              rp,
                     int64_t              op,
                     int                  alias,
                     std::array<float, 3> scales    = { 0.125f, 0.0625f, 0.25f },
                     bool                 all_pairs = false) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows << " cols=" << cols << " pitches=" << lp << "," << rp << ","
                                      << op << " alias=" << alias << " scale=" << scales[0]);
    const int64_t lo = 3, ro = alias == 3 ? lo : 5, oo = alias == 1 || alias == 3 ? lo : alias == 2 ? ro : 7;
    if (alias == 1 || alias == 3) {
        op = lp;
    }
    if (alias == 2) {
        op = rp;
    }
    if (alias == 3) {
        rp = lp;
    }
    std::vector<int8_t> lhs(lo + rows * lp + 19, -101), rhs(ro + rows * rp + 19, 83);
    std::vector<int8_t> out(oo + rows * op + 19, 27);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t index  = r * cols + c;
            lhs[lo + r * lp + c] = static_cast<int8_t>((all_pairs ? index / 256 : index * 73) % 256 - 128);
            rhs[ro + r * rp + c] = static_cast<int8_t>((all_pairs ? index : index * 31 + 97) % 256 - 128);
        }
    }
    const auto before_lhs = lhs, before_rhs = rhs;
    auto *     actual   = alias == 1 || alias == 3 ? &lhs : alias == 2 ? &rhs : &out;
    auto       expected = *actual;
    for (int64_t r = 0; r < rows; ++r) {
        rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>(
            lhs.data(), lo + r * lp, 1, alias == 3 ? lhs.data() : rhs.data(), ro + r * rp, 1, expected.data(),
            oo + r * op, op, 1, cols, 1, cols, scales[0], -17, scales[1], 9, scales[2], 3);
    }
    const auto rounding = ScopedVxrm::Read();
    rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>(
        lhs.data(), lo, lp, alias == 3 ? lhs.data() : rhs.data(), ro, rp, actual->data(), oo, op, rows, cols, rows,
        cols, scales[0], -17, scales[1], 9, scales[2], 3);
    EXPECT_EQ(ScopedVxrm::Read(), rounding);
    EXPECT_EQ(*actual, expected);
    if (actual != &lhs) {
        EXPECT_EQ(lhs, before_lhs);
    }
    if (actual != &rhs) {
        EXPECT_EQ(rhs, before_rhs);
    }
}

TEST(Pointwise2DRvv, AddRowBatchIndependentPitchesAndCapacityTails) {
    const int64_t capacity = __riscv_vsetvlmax_e8m2();
    CheckPitchedAdd(67, 16, 32, 16, 48, 0);
    for (const int64_t cols :
         { int64_t{ 7 }, int64_t{ 31 }, capacity / 2 - 1, capacity / 2, capacity / 2 + 1, capacity + 3 }) {
        const int64_t batch = std::max<int64_t>(1, capacity / cols);
        CheckPitchedAdd(2 * batch + 1, cols, cols + 13, cols + 7, cols + 29, 0);
        CheckPitchedAdd(2 * batch + 2, cols, cols, cols, cols, 0);
    }
    // Large independent pitches must not be narrowed while packing rows.
    CheckPitchedAdd(3, 7, 70001, 70003, 70005, 0);
}

TEST(Pointwise2DRvv, AddRowBatchBroadcastPreservesRepeatedInputs) {
    QuantizedBinaryRows<int8_t, spe_binary_op::ADD, true>(7, 37);
    QuantizedBinaryRows<int8_t, spe_binary_op::ADD, true>(16, 37);
}

TEST(Pointwise2DRvv, AddRowBatchExactAliasesPreserveNeighbouringSlices) {
    for (int alias : { 1, 2, 3 }) {
        CheckPitchedAdd(37, 16, 32, 16, 48, alias);
        CheckPitchedAdd(19, 7, 20, 16, 36, alias);
    }
}

TEST(Pointwise2DRvv, AddRowBatchAllInputPairsPreserveVxrmAndShiftFallbacks_Full) {
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
        ScopedVxrm mode(rounding);
        // Every signed input pair, including half ties and output saturation.
        for (const auto scales : {
                 std::array<float, 3>{ .125f, .0625f, .25f  },
                  std::array<float, 3>{ .037f, .091f,  .123f }
        }) {
            CheckPitchedAdd(4096, 16, 32, 16, 48, 0, scales, true);
        }
        // Shift 31 and 0 are eligible; 32 and -1 retain floating fallback.
        for (int exponent : { -11, -10, 21, 22 }) {
            const float scale = std::ldexp(1.f, exponent);
            CheckPitchedAdd(7, 7, 20, 16, 36, 0, { scale, scale * .5f, 1.f });
        }
    }
}

TEST(Pointwise2DRvv, SwishRectangleTablePreservesAllCodesAndPitchGaps_Full) {
    for (const int64_t cols : { 7, 16, 31, 32, 64, 128, 256, 517 }) {
        for (const int64_t rows : { 1, 3, 4, 7, 8, 9, 257 }) {
            for (int encoding = 0; encoding < 3; ++encoding) {
                SCOPED_TRACE(::testing::Message() << rows << ":" << cols << ":" << encoding);
                const int64_t    ip = cols + 13, op = cols + 29;
                const float      in_scale  = encoding == 0 ? .125f : encoding == 1 ? .02f : .75f;
                const float      out_scale = encoding == 0 ? .0625f : encoding == 1 ? .037f : .25f;
                const int        in_zp = encoding == 1 ? 51 : -17, out_zp = encoding == 2 ? -29 : 5;
                spe_unary_config config{};
                config.parameters.Swish.alpha = encoding == 0 ? 1.f : encoding == 1 ? .5f : 1.75f;
                std::vector<int8_t> input(3 + rows * ip + 19, -101), actual(7 + rows * op + 19, 27);
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < cols; ++c) {
                        input[3 + r * ip + c] = static_cast<int8_t>((r * cols + c) % 256 - 128);
                    }
                }
                const auto original   = input;
                auto       expected   = actual;
                config.precision_mode = 0;
                rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(input.data(), 3, ip, expected.data(), 7,
                                                                                op, rows, cols, &config, in_scale,
                                                                                in_zp, out_scale, out_zp);
                config.precision_mode = 1;
                rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(
                    input.data(), 3, ip, actual.data(), 7, op, rows, cols, &config, in_scale, in_zp, out_scale, out_zp);
                ASSERT_EQ(actual, expected);
                ASSERT_EQ(input, original);
                auto inplace_expected = input;
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < cols; ++c) {
                        inplace_expected[3 + r * ip + c] = expected[7 + r * op + c];
                    }
                }
                rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(
                    input.data(), 3, ip, input.data(), 3, ip, rows, cols, &config, in_scale, in_zp, out_scale, out_zp);
                ASSERT_EQ(input, inplace_expected);
            }
        }
    }
}
#endif

// Independent arithmetic oracle: operand casts, division rounded to Division,
// then ties-to-even, zero-point addition and saturation. Row gaps must survive.
template <typename I, typename O, typename Division, bool RVV> void QuantizeDivisionRows() {
    constexpr int64_t rows = 3, cols = 517, ip = cols + 7, op = cols + 13;
    auto              candidate = [] {
        if constexpr (std::is_void_v<Division>) {
            return &scalar::spe_quantize_2d<I, O>;
        } else {
            return &scalar::spe_quantize_2d<I, O, Division>;
        }
    }();
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        if constexpr (std::is_void_v<Division>) {
            candidate = &rvv::spe_quantize_2d<I, O>;
        } else {
            candidate = &rvv::spe_quantize_2d<I, O, Division>;
        }
    }
#endif
    for (const float scale : { .1f, .912125289440155f, .25f }) {
        for (const int zero : { 0, 5 }) {
            std::vector<I> input(3 + rows * ip + 11, static_cast<I>(0));
            std::vector<O> actual(5 + rows * op + 17, static_cast<O>(27)), expected = actual;
            const float    pattern[] = { .25f,
                                         -.25f,
                                         -25.99557113647461f,
                                         1.0004f,
                                         -1.0004f,
                                         15.75f,
                                         -15.75f,
                                         1000.f,
                                         -1000.f,
                                         std::numeric_limits<float>::quiet_NaN(),
                                         std::numeric_limits<float>::infinity(),
                                         -std::numeric_limits<float>::infinity() };
            for (int64_t row = 0; row < rows; ++row) {
                for (int64_t col = 0; col < cols; ++col) {
                    const I stored            = static_cast<I>(pattern[(row * cols + col) % std::size(pattern)]);
                    input[3 + row * ip + col] = stored;
                    const double quotient     = [&] {
                        if constexpr (std::is_void_v<Division>) {
                            return double(float(stored) * (1.f / scale));
                        } else {
                            const double lhs = static_cast<double>(static_cast<Division>(stored));
                            const double rhs = static_cast<double>(static_cast<Division>(scale));
                            return static_cast<double>(static_cast<Division>(lhs / rhs));
                        }
                    }();
                    // A composed norm/Q bridge must preserve the old wrapper's
                    // NaN -> zero point rule, including a nonzero zero point.
                    const double rounded = std::isnan(quotient) ? 0 : std::nearbyint(quotient);
                    expected[5 + row * op + col] =
                        static_cast<O>(std::clamp(rounded + zero, double(std::numeric_limits<O>::lowest()),
                                                  double(std::numeric_limits<O>::max())));
                }
            }
            const auto original = input;
            candidate(input.data(), 3 * sizeof(I), ip * sizeof(I), actual.data(), 5 * sizeof(O), op * sizeof(O), rows,
                      cols, scale, zero);
            EXPECT_EQ(actual, expected);
            EXPECT_EQ(std::memcmp(input.data(), original.data(), input.size() * sizeof(I)), 0);
        }
    }
}

template <bool RVV> void ExplicitQuantizeDivisionMatrix() {
    QuantizeDivisionRows<_spe_fp16_, int8_t, void, RVV>();
    QuantizeDivisionRows<float, int8_t, float, RVV>();
    QuantizeDivisionRows<float, uint8_t, float, RVV>();
    QuantizeDivisionRows<_spe_fp16_, int8_t, float, RVV>();
    QuantizeDivisionRows<_spe_fp16_, uint8_t, float, RVV>();
    QuantizeDivisionRows<float, int8_t, _spe_fp16_, RVV>();
    QuantizeDivisionRows<float, uint8_t, _spe_fp16_, RVV>();
    QuantizeDivisionRows<_spe_fp16_, int8_t, _spe_fp16_, RVV>();
    QuantizeDivisionRows<_spe_fp16_, uint8_t, _spe_fp16_, RVV>();
}

TEST(Pointwise2DScalar, ExplicitQuantizeDivisionPreservesDeclaredRoundingAndPitches) {
    ExplicitQuantizeDivisionMatrix<false>();
    EXPECT_THROW(SelectSpeQuantize2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kInt32),
                                       int(SpeKernelDType::kFloat16)),
                 std::invalid_argument);
}
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, ExplicitQuantizeDivisionPreservesDeclaredRoundingAndPitches) {
    ExplicitQuantizeDivisionMatrix<true>();
}
#endif

template <typename I, typename O, bool RVV> void CheckCastPair() {
    constexpr int64_t rows = 2, cols = 19, ip = 23, op = 25;
    using IStore = std::conditional_t<std::is_same_v<I, bool>, uint8_t, I>;
    using OStore = std::conditional_t<std::is_same_v<O, bool>, uint8_t, O>;
    std::vector<IStore> input(2 + rows * ip + 7, static_cast<IStore>(0));
    std::vector<OStore> actual(3 + rows * op + 9, static_cast<OStore>(0x5a)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t idx = r * cols + c;
            IStore        raw{};
            if constexpr (std::is_same_v<I, bool>) {
                raw = static_cast<uint8_t>(idx % 4 == 0 ? 0 : (idx % 4 == 1 ? 1 : (idx % 4 == 2 ? 2 : 255)));
            } else if constexpr (std::is_signed_v<I> && std::is_integral_v<I>) {
                // Keep values representable in all target types when casting to unsigned/narrow.
                const int64_t v = std::is_unsigned_v<O> ? (idx % 17) : ((idx % 23) - 11);
                raw             = static_cast<IStore>(v);
            } else if constexpr (std::is_unsigned_v<I>) {
                raw = static_cast<IStore>(idx % 19);
            } else {
                const double v = std::is_unsigned_v<O> ? static_cast<double>(idx % 17) + 0.25 :
                                                         static_cast<double>((idx % 23) - 11) + 0.25;
                raw            = static_cast<IStore>(v);
            }
            input[2 + r * ip + c] = raw;

            OStore ref{};
            if constexpr (std::is_same_v<I, bool> && std::is_same_v<O, bool>) {
                ref = raw != 0 ? 1 : 0;
            } else if constexpr (std::is_same_v<I, bool>) {
                ref = static_cast<OStore>(raw != 0 ? 1 : 0);
            } else if constexpr (std::is_same_v<O, bool>) {
                if constexpr (std::is_same_v<I, _spe_fp16_>) {
                    ref = static_cast<float>(raw) != 0.0f ? 1 : 0;
                } else {
                    ref = raw != static_cast<I>(0) ? 1 : 0;
                }
            } else if constexpr (std::is_same_v<I, _spe_fp16_>) {
                ref = static_cast<OStore>(static_cast<float>(raw));
            } else if constexpr (std::is_same_v<O, _spe_fp16_>) {
                ref = static_cast<_spe_fp16_>(static_cast<float>(raw));
            } else {
                ref = static_cast<OStore>(raw);
            }
            expected[3 + r * op + c] = ref;
        }
    }
    auto fn = &scalar::spe_cast_2d<I, O>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_cast_2d<I, O>;
    }
#endif
    fn(input.data(), 2 * sizeof(IStore), ip * sizeof(IStore), actual.data(), 3 * sizeof(OStore), op * sizeof(OStore),
       rows, cols);
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(OStore)), 0);
}

template <typename I, bool RVV> void CheckCastFromAll() {
    CheckCastPair<I, bool, RVV>();
    CheckCastPair<I, int8_t, RVV>();
    CheckCastPair<I, uint8_t, RVV>();
    CheckCastPair<I, int16_t, RVV>();
    CheckCastPair<I, uint16_t, RVV>();
    CheckCastPair<I, int32_t, RVV>();
    CheckCastPair<I, uint32_t, RVV>();
    CheckCastPair<I, int64_t, RVV>();
    CheckCastPair<I, uint64_t, RVV>();
    CheckCastPair<I, _spe_fp16_, RVV>();
    CheckCastPair<I, float, RVV>();
    CheckCastPair<I, double, RVV>();
}

template <bool RVV> void CheckFullCast2DMatrix() {
    CheckCastFromAll<bool, RVV>();
    CheckCastFromAll<int8_t, RVV>();
    CheckCastFromAll<uint8_t, RVV>();
    CheckCastFromAll<int16_t, RVV>();
    CheckCastFromAll<uint16_t, RVV>();
    CheckCastFromAll<int32_t, RVV>();
    CheckCastFromAll<uint32_t, RVV>();
    CheckCastFromAll<int64_t, RVV>();
    CheckCastFromAll<uint64_t, RVV>();
    CheckCastFromAll<_spe_fp16_, RVV>();
    CheckCastFromAll<float, RVV>();
    CheckCastFromAll<double, RVV>();
}

template <typename T, bool RVV> void CheckExtendedAbs() {
    constexpr int64_t rows = 2, cols = 21, ip = 25, op = 27;
    std::vector<T>    input(2 + rows * ip + 5, static_cast<T>(0));
    std::vector<T>    actual(3 + rows * op + 5, static_cast<T>(42)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t idx = r * cols + c;
            T             v{};
            if constexpr (std::is_same_v<T, double>) {
                v = idx == 0 ? -0.0 : (idx == 1 ? -std::numeric_limits<double>::infinity() : (idx - 10) * 1.25);
                expected[3 + r * op + c] = std::abs(v);
            } else if constexpr (std::is_signed_v<T>) {
                v       = idx == 0 ? std::numeric_limits<T>::lowest() : static_cast<T>((idx % 29) - 14);
                using U = std::make_unsigned_t<T>;
                expected[3 + r * op + c] = v < 0 ? static_cast<T>(U{ 0 } - static_cast<U>(v)) : v;
            } else {
                v                        = static_cast<T>(idx * 3 + 1);
                expected[3 + r * op + c] = v;
            }
            input[2 + r * ip + c] = v;
        }
    }
    auto fn = &scalar::spe_unary_2d<T, T, spe_unary_op::Abs>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_unary_2d<T, T, spe_unary_op::Abs>;
    }
#endif
    fn(input.data(), 2 * sizeof(T), ip * sizeof(T), actual.data(), 3 * sizeof(T), op * sizeof(T), rows, cols, nullptr);
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T)), 0);
}

template <typename T, bool RVV> void CheckClip2D(T lo, T hi) {
    constexpr int64_t rows = 2, cols = 19, ip = 23, op = 25;
    std::vector<T>    input(2 + rows * ip + 5, static_cast<T>(0));
    std::vector<T>    actual(3 + rows * op + 5, static_cast<T>(19)), expected = actual;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const int64_t idx = r * cols + c;
            T             v{};
            if constexpr (std::is_same_v<T, _spe_fp16_> || std::is_floating_point_v<T>) {
                v               = idx == 0 ? static_cast<T>(std::numeric_limits<double>::quiet_NaN()) :
                                             static_cast<T>((idx % 25) - 12);
                const double dv = static_cast<double>(v);
                if (std::isnan(dv)) {
                    expected[3 + r * op + c] = v;
                } else {
                    const double dlo         = static_cast<double>(lo);
                    const double dhi         = static_cast<double>(hi);
                    expected[3 + r * op + c] = static_cast<T>(std::min(std::max(dv, dlo), dhi));
                }
            } else if constexpr (std::is_signed_v<T>) {
                v                        = static_cast<T>((idx % 25) - 12);
                expected[3 + r * op + c] = std::min(std::max(v, lo), hi);
            } else {
                v                        = static_cast<T>(idx * 2);
                expected[3 + r * op + c] = std::min(std::max(v, lo), hi);
            }
            input[2 + r * ip + c] = v;
        }
    }
    auto fn = &scalar::spe_clip_2d<T>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_clip_2d<T>;
    }
#endif
    fn(input.data(), 2 * sizeof(T), ip * sizeof(T), actual.data(), 3 * sizeof(T), op * sizeof(T), rows, cols, lo, hi);
    for (size_t i = 0; i < actual.size(); ++i) {
        if constexpr (std::is_same_v<T, _spe_fp16_> || std::is_floating_point_v<T>) {
            if (std::isnan(static_cast<double>(expected[i]))) {
                EXPECT_TRUE(std::isnan(static_cast<double>(actual[i])));
            } else {
                EXPECT_EQ(static_cast<double>(actual[i]), static_cast<double>(expected[i]));
            }
        } else {
            EXPECT_EQ(actual[i], expected[i]);
        }
    }
}

template <bool RVV> void CheckLogical2DFamily() {
    constexpr int64_t    rows = 3, cols = 21, lp = 25, rp = 27, op = 29;
    std::vector<uint8_t> lhs(2 + rows * lp + 5, 0), rhs(4 + rows * rp + 5, 0);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            lhs[2 + r * lp + c] = static_cast<uint8_t>((r * cols + c) % 4 == 0 ? 0 : ((r + c) % 3 == 0 ? 7 : 1));
            rhs[4 + r * rp + c] = static_cast<uint8_t>((r * 5 + c) % 3 == 0 ? 0 : 255);
        }
    }
    // Unary Not
    {
        std::vector<uint8_t> actual(3 + rows * op + 5, 0xaa), expected = actual;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                expected[3 + r * op + c] = lhs[2 + r * lp + c] == 0 ? 1 : 0;
            }
        }
        auto fn = &ext::scalar::spe_logical_unary_2d<ext::spe_logical_op::Not>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (RVV) {
            fn = &ext::rvv::spe_logical_unary_2d<ext::spe_logical_op::Not>;
        }
#endif
        fn(lhs.data(), 2, lp, actual.data(), 3, op, rows, cols);
        EXPECT_EQ(actual, expected);
    }
    // Binary And / Or / Xor across broadcast modes
    auto check_bin = [&](auto fn, auto eval) {
        for (const auto [lr, lc, rr, rc] : std::vector<std::array<int64_t, 4>>{
                 { rows, cols, rows, cols },
                 { rows, cols, rows, 1    },
                 { rows, 1,    rows, cols },
                 { 1,    cols, rows, 1    },
        }) {
            std::vector<uint8_t> actual(3 + rows * op + 5, 0xaa), expected = actual;
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    const bool a             = lhs[2 + (lr == 1 ? 0 : r) * lp + (lc == 1 ? 0 : c)] != 0;
                    const bool b             = rhs[4 + (rr == 1 ? 0 : r) * rp + (rc == 1 ? 0 : c)] != 0;
                    expected[3 + r * op + c] = eval(a, b) ? 1 : 0;
                }
            }
            fn(lhs.data(), 2, lp, rhs.data(), 4, rp, actual.data(), 3, op, lr, lc, rr, rc);
            EXPECT_EQ(actual, expected);
        }
    };
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        check_bin(&ext::rvv::spe_logical_binary_2d<ext::spe_logical_op::And>, [](bool a, bool b) { return a && b; });
        check_bin(&ext::rvv::spe_logical_binary_2d<ext::spe_logical_op::Or>, [](bool a, bool b) { return a || b; });
        check_bin(&ext::rvv::spe_logical_binary_2d<ext::spe_logical_op::Xor>, [](bool a, bool b) { return a != b; });
        return;
    }
#endif
    check_bin(&ext::scalar::spe_logical_binary_2d<ext::spe_logical_op::And>, [](bool a, bool b) { return a && b; });
    check_bin(&ext::scalar::spe_logical_binary_2d<ext::spe_logical_op::Or>, [](bool a, bool b) { return a || b; });
    check_bin(&ext::scalar::spe_logical_binary_2d<ext::spe_logical_op::Xor>, [](bool a, bool b) { return a != b; });
}

template <typename T, bool RVV> void CheckBitwise2DType() {
    constexpr int64_t rows = 3, cols = 19, lp = 23, rp = 25, op = 27;
    using U = std::make_unsigned_t<T>;
    std::vector<T> lhs(2 + rows * lp + 5, static_cast<T>(0)), rhs(4 + rows * rp + 5, static_cast<T>(0));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            lhs[2 + r * lp + c] = static_cast<T>(static_cast<U>(0x5a5a5a5a5a5a5a5aULL ^ (r * 31 + c * 17)));
            rhs[4 + r * rp + c] = static_cast<T>(static_cast<U>(0x3c3c3c3c3c3c3c3cULL ^ (r * 13 + c * 7)));
        }
    }
    // BitwiseNot
    {
        std::vector<T> actual(3 + rows * op + 5, static_cast<T>(0x33)), expected = actual;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                expected[3 + r * op + c] = static_cast<T>(~static_cast<U>(lhs[2 + r * lp + c]));
            }
        }
        auto fn = &ext::scalar::spe_bitwise_unary_2d<T, ext::spe_bitwise_op::Not>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if constexpr (RVV) {
            fn = &ext::rvv::spe_bitwise_unary_2d<T, ext::spe_bitwise_op::Not>;
        }
#endif
        fn(lhs.data(), 2 * sizeof(T), lp * sizeof(T), actual.data(), 3 * sizeof(T), op * sizeof(T), rows, cols);
        EXPECT_EQ(actual, expected);
    }
    // BitwiseAnd / BitwiseOr / BitwiseXor
    auto check_bin = [&](auto fn, auto eval) {
        for (const auto [lr, lc, rr, rc] : std::vector<std::array<int64_t, 4>>{
                 { rows, cols, rows, cols },
                 { rows, cols, rows, 1    },
                 { rows, 1,    rows, cols },
                 { 1,    cols, rows, 1    },
        }) {
            std::vector<T> actual(3 + rows * op + 5, static_cast<T>(0x33)), expected = actual;
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    const U a                = static_cast<U>(lhs[2 + (lr == 1 ? 0 : r) * lp + (lc == 1 ? 0 : c)]);
                    const U b                = static_cast<U>(rhs[4 + (rr == 1 ? 0 : r) * rp + (rc == 1 ? 0 : c)]);
                    expected[3 + r * op + c] = static_cast<T>(eval(a, b));
                }
            }
            fn(lhs.data(), 2 * sizeof(T), lp * sizeof(T), rhs.data(), 4 * sizeof(T), rp * sizeof(T), actual.data(),
               3 * sizeof(T), op * sizeof(T), lr, lc, rr, rc);
            EXPECT_EQ(actual, expected);
        }
    };
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        check_bin(&ext::rvv::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::And>, [](U a, U b) { return a & b; });
        check_bin(&ext::rvv::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::Or>, [](U a, U b) { return a | b; });
        check_bin(&ext::rvv::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::Xor>, [](U a, U b) { return a ^ b; });
        return;
    }
#endif
    check_bin(&ext::scalar::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::And>, [](U a, U b) { return a & b; });
    check_bin(&ext::scalar::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::Or>, [](U a, U b) { return a | b; });
    check_bin(&ext::scalar::spe_bitwise_binary_2d<T, ext::spe_bitwise_op::Xor>, [](U a, U b) { return a ^ b; });
}

template <bool RVV> void CheckAllExtendedPointwise2DKernels() {
    CheckFullCast2DMatrix<RVV>();
    CheckExtendedAbs<double, RVV>();
    CheckExtendedAbs<int8_t, RVV>();
    CheckExtendedAbs<uint8_t, RVV>();
    CheckExtendedAbs<int16_t, RVV>();
    CheckExtendedAbs<uint16_t, RVV>();
    CheckExtendedAbs<int32_t, RVV>();
    CheckExtendedAbs<uint32_t, RVV>();
    CheckExtendedAbs<int64_t, RVV>();
    CheckExtendedAbs<uint64_t, RVV>();
    CheckClip2D<int8_t, RVV>(-5, 6);
    CheckClip2D<int8_t, RVV>(6, -5);  // min > max => max
    CheckClip2D<uint8_t, RVV>(4, 20);
    CheckClip2D<int16_t, RVV>(-7, 8);
    CheckClip2D<uint16_t, RVV>(3, 18);
    CheckClip2D<int32_t, RVV>(-6, 7);
    CheckClip2D<uint32_t, RVV>(5, 22);
    CheckClip2D<int64_t, RVV>(-8, 9);
    CheckClip2D<uint64_t, RVV>(2, 16);
    CheckClip2D<_spe_fp16_, RVV>(static_cast<_spe_fp16_>(-3.0f), static_cast<_spe_fp16_>(4.0f));
    CheckClip2D<_spe_fp16_, RVV>(static_cast<_spe_fp16_>(4.0f), static_cast<_spe_fp16_>(-3.0f));
    CheckClip2D<float, RVV>(-3.5f, 4.5f);
    CheckClip2D<float, RVV>(4.5f, -3.5f);
    CheckClip2D<double, RVV>(-4.5, 5.5);
    CheckClip2D<double, RVV>(5.5, -4.5);
    CheckLogical2DFamily<RVV>();
    CheckBitwise2DType<int8_t, RVV>();
    CheckBitwise2DType<uint8_t, RVV>();
    CheckBitwise2DType<int16_t, RVV>();
    CheckBitwise2DType<uint16_t, RVV>();
    CheckBitwise2DType<int32_t, RVV>();
    CheckBitwise2DType<uint32_t, RVV>();
    CheckBitwise2DType<int64_t, RVV>();
    CheckBitwise2DType<uint64_t, RVV>();
}

template <typename T, spe_binary_op op, bool RVV> void CheckGLU2D() {
    constexpr double kInvSqrt2    = 0.70710678118654752440;
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    constexpr double kGeluCoefA   = 0.044715;
    auto             ref_glu      = [](T lx, T rx) -> T {
        const float xf  = static_cast<float>(lx);
        const float gf  = static_cast<float>(rx);
        float       act = 0.0f;
        if constexpr (op == spe_binary_op::GegluErf) {
            act = (0.5f * xf) * (1.0f + static_cast<float>(std::erf(xf * kInvSqrt2)));
        } else if constexpr (op == spe_binary_op::GegluTanh) {
            act = (0.5f * xf) * (1.0f + static_cast<float>(std::tanh(kSqrt2OverPi * (xf + kGeluCoefA * xf * xf * xf))));
        } else {
            static_assert(op == spe_binary_op::Swiglu);
            act = xf * (1.0f / (1.0f + std::exp(-xf)));
        }
        return static_cast<T>(act * gf);
    };

    auto fn = &scalar::spe_binary_2d<T, T, T, op>;
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    if constexpr (RVV) {
        fn = &rvv::spe_binary_2d<T, T, T, op>;
    }
#endif

    const double atol = std::is_same_v<T, float> ? (RVV ? 5e-5 : 1e-6) : 2e-3;
    const double rtol = std::is_same_v<T, float> ? (RVV ? 1e-5 : 1e-6) : 2e-3;

    // Cover rows==1, cols==1, non-aligned tails, and cols>128 (exercises f32m4
    // multi-iteration loop back-edge even at VLEN=1024).
    for (const auto [rows, cols] : std::vector<std::pair<int64_t, int64_t>>{
             { 1, 1   },
             { 1, 7   },
             { 1, 16  },
             { 5, 71  },
             { 3, 257 },
    }) {
        SCOPED_TRACE("rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));
        const int64_t  lp = cols + 5, rp = cols + 9, opitch = cols + 11;
        std::vector<T> lhs(3 + rows * lp + 7, static_cast<T>(0.0f));
        std::vector<T> rhs(5 + rows * rp + 7, static_cast<T>(0.0f));
        std::vector<T> actual(4 + rows * opitch + 9, static_cast<T>(19.5f));
        std::vector<T> expected = actual;

        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const int64_t idx = r * cols + c;
                // Sweep across [-6.5, +6.5] straddling ErfUpperAbsRange * sqrt(2) ~= 5.55.
                float         xv  = -6.5f + static_cast<float>(idx % 131) * 0.1f;
                float         gv  = -2.5f + static_cast<float>((idx * 7) % 51) * 0.1f;
                // Probe large magnitudes beyond legacy +/-256 gelu_tanh clamp.
                if (r == rows - 1 && c < 4 && cols >= 4) {
                    const float large_x = std::is_same_v<T, float> ? 300.0f : 12.0f;
                    xv                  = (c % 2 == 0) ? large_x : -large_x;
                    gv                  = (c < 2) ? 1.5f : -2.0f;
                }
                const T lx                   = static_cast<T>(xv);
                const T rx                   = static_cast<T>(gv);
                lhs[3 + r * lp + c]          = lx;
                rhs[5 + r * rp + c]          = rx;
                expected[4 + r * opitch + c] = ref_glu(lx, rx);
            }
        }

        fn(lhs.data(), 3 * sizeof(T), lp * sizeof(T), rhs.data(), 5 * sizeof(T), rp * sizeof(T), actual.data(),
           4 * sizeof(T), opitch * sizeof(T), rows, cols, rows, cols);

        for (size_t i = 0; i < actual.size(); ++i) {
            const auto offset  = static_cast<int64_t>(i) - 4;
            const bool written = offset >= 0 && offset / opitch < rows && offset % opitch < cols;
            if (written) {
                const double exp_v = static_cast<double>(expected[i]);
                const double act_v = static_cast<double>(actual[i]);
                EXPECT_NEAR(act_v, exp_v, atol + rtol * std::abs(exp_v)) << "index " << i;
            } else {
                Same(expected[i], actual[i]);
            }
        }
    }

    // In-place aliasing (out==lhs, out==rhs, lhs==rhs) and shared Split->GeGLU
    // strided view (lhs at offset 0, rhs at offset D*sizeof(T), stride 2*D*sizeof(T)).
    {
        constexpr int64_t rows = 4, cols = 137;
        std::vector<T>    a(rows * cols), b(rows * cols), expected(rows * cols);
        for (int64_t i = 0; i < rows * cols; ++i) {
            a[static_cast<size_t>(i)]        = static_cast<T>(-3.0f + static_cast<float>(i % 61) * 0.1f);
            b[static_cast<size_t>(i)]        = static_cast<T>(-1.5f + static_cast<float>((i * 5) % 31) * 0.1f);
            expected[static_cast<size_t>(i)] = ref_glu(a[static_cast<size_t>(i)], b[static_cast<size_t>(i)]);
        }
        const int64_t  pitch      = cols * static_cast<int64_t>(sizeof(T));
        // out == lhs
        std::vector<T> in_out_lhs = a;
        fn(in_out_lhs.data(), 0, pitch, b.data(), 0, pitch, in_out_lhs.data(), 0, pitch, rows, cols, rows, cols);
        // out == rhs
        std::vector<T> in_out_rhs = b;
        fn(a.data(), 0, pitch, in_out_rhs.data(), 0, pitch, in_out_rhs.data(), 0, pitch, rows, cols, rows, cols);
        for (size_t i = 0; i < expected.size(); ++i) {
            const double exp_v = static_cast<double>(expected[i]);
            EXPECT_NEAR(static_cast<double>(in_out_lhs[i]), exp_v, atol + rtol * std::abs(exp_v));
            EXPECT_NEAR(static_cast<double>(in_out_rhs[i]), exp_v, atol + rtol * std::abs(exp_v));
        }
        // lhs == rhs
        std::vector<T> same_out(rows * cols);
        fn(a.data(), 0, pitch, a.data(), 0, pitch, same_out.data(), 0, pitch, rows, cols, rows, cols);
        for (size_t i = 0; i < same_out.size(); ++i) {
            const double exp_v = static_cast<double>(ref_glu(a[i], a[i]));
            EXPECT_NEAR(static_cast<double>(same_out[i]), exp_v, atol + rtol * std::abs(exp_v));
        }
        // Split->GeGLU shared buffer [rows, 2*cols]
        std::vector<T> packed(rows * 2 * cols);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                packed[static_cast<size_t>(r * 2 * cols + c)]        = a[static_cast<size_t>(r * cols + c)];
                packed[static_cast<size_t>(r * 2 * cols + cols + c)] = b[static_cast<size_t>(r * cols + c)];
            }
        }
        std::vector<T> split_out(rows * cols);
        fn(packed.data(), 0, 2 * pitch, packed.data(), pitch, 2 * pitch, split_out.data(), 0, pitch, rows, cols, rows,
           cols);
        for (size_t i = 0; i < split_out.size(); ++i) {
            const double exp_v = static_cast<double>(expected[i]);
            EXPECT_NEAR(static_cast<double>(split_out[i]), exp_v, atol + rtol * std::abs(exp_v));
        }
    }

    // Special & extreme floating-point values (including x > FLT_MAX/2 in FP32
    // so GegluTanh does not spuriously overflow x * (1 + tanh(t)) before * 0.5).
    {
        const float                          inf      = std::numeric_limits<float>::infinity();
        const float                          nan      = std::numeric_limits<float>::quiet_NaN();
        std::vector<std::pair<float, float>> specials = {
            { 0.0f,   1.0f  },
            { -0.0f,  1.0f  },
            { 0.0f,   -0.0f },
            { 1e-4f,  1.0f  },
            { -1e-4f, 1.0f  },
            { 5.55f,  1.0f  },
            { -5.55f, 1.0f  },
            { 10.0f,  1.0f  },
            { -10.0f, 1.0f  },
            { inf,    1.0f  },
            { -inf,   1.0f  },
            { inf,    0.0f  },
            { -inf,   0.0f  },
            { nan,    1.0f  },
            { -nan,   1.0f  },
            { 1.0f,   nan   },
        };
        if constexpr (std::is_same_v<T, float>) {
            specials.push_back({ 87.0f, 1.0f });
            specials.push_back({ -87.0f, 1.0f });
            specials.push_back({ 0x1.5D589Ep+6f, 1.0f });  // exact Swiglu vdenorm_cutoff
            specials.push_back({ -0x1.5D589Ep+6f, 1.0f });
            specials.push_back({ 87.33653f, 1.0f });
            specials.push_back({ -87.33653f, 1.0f });
            specials.push_back({ 88.0f, 1.0f });
            specials.push_back({ -88.0f, 1.0f });
            specials.push_back({ 2.0e38f, 1.0f });
            specials.push_back({ 2.0e38f, 0.0f });
            specials.push_back({ -2.0e38f, 1.0f });
            specials.push_back({ 1e-40f, 1.0f });  // subnormal
        } else {
            specials.push_back({ 65504.0f, 1.0f });
            specials.push_back({ -65504.0f, 1.0f });
            specials.push_back({ 65504.0f, 0.0f });
            specials.push_back({ 1e-6f, 1.0f });  // fp16 subnormal
        }
        const int64_t  n = static_cast<int64_t>(specials.size());
        std::vector<T> lx(n), rx(n), act(n), exp_scalar(n);
        for (int64_t i = 0; i < n; ++i) {
            lx[static_cast<size_t>(i)] = static_cast<T>(specials[static_cast<size_t>(i)].first);
            rx[static_cast<size_t>(i)] = static_cast<T>(specials[static_cast<size_t>(i)].second);
        }
        const int64_t stride = n * static_cast<int64_t>(sizeof(T));
        scalar::spe_binary_2d<T, T, T, op>(lx.data(), 0, stride, rx.data(), 0, stride, exp_scalar.data(), 0, stride, 1,
                                           n, 1, n);
        fn(lx.data(), 0, stride, rx.data(), 0, stride, act.data(), 0, stride, 1, n, 1, n);
        for (int64_t i = 0; i < n; ++i) {
            const float ev = static_cast<float>(exp_scalar[static_cast<size_t>(i)]);
            const float av = static_cast<float>(act[static_cast<size_t>(i)]);
            if (std::isnan(ev)) {
                EXPECT_TRUE(std::isnan(av)) << "special idx " << i;
            } else if (std::isinf(ev)) {
                EXPECT_TRUE(std::isinf(av) && std::signbit(av) == std::signbit(ev)) << "special idx " << i;
            } else {
                EXPECT_TRUE(std::isfinite(av)) << "special idx " << i << " exp=" << ev << " act=" << av;
                EXPECT_NEAR(av, ev, atol + rtol * std::abs(static_cast<double>(ev))) << "special idx " << i;
            }
        }
    }

    // Empty same-shape rectangles return without mutating output.
    constexpr int64_t rows = 5, cols = 71;
    std::vector<T>    dummy_l(rows * cols, static_cast<T>(1.0f));
    std::vector<T>    dummy_r(rows * cols, static_cast<T>(1.0f));
    std::vector<T>    untouched(4, static_cast<T>(7.5f));
    const auto        snapshot = untouched;
    const int64_t     stride   = cols * static_cast<int64_t>(sizeof(T));
    fn(dummy_l.data(), 0, stride, dummy_r.data(), 0, stride, untouched.data(), 0, 4 * sizeof(T), 0, cols, 0, cols);
    fn(dummy_l.data(), 0, stride, dummy_r.data(), 0, stride, untouched.data(), 0, 4 * sizeof(T), rows, 0, rows, 0);
    EXPECT_EQ(untouched, snapshot);

    // Broadcasted (including empty-with-broadcast) or negative shapes must be rejected.
    std::vector<T> dummy_out(rows * cols, static_cast<T>(0.0f));
    for (const auto [lr, lc, rr, rc] : std::vector<std::array<int64_t, 4>>{
             { rows, cols, rows, 1    },
             { rows, 1,    rows, cols },
             { 1,    cols, rows, cols },
             { rows, cols, 1,    cols },
             { 0,    cols, 1,    cols },
             { rows, 0,    rows, 1    },
             { -1,   cols, -1,   cols },
             { -1,   cols, rows, cols },
             { rows, -1,   rows, cols },
             { rows, cols, -1,   cols },
             { rows, cols, rows, -1   },
    }) {
        EXPECT_THROW(
            fn(dummy_l.data(), 0, stride, dummy_r.data(), 0, stride, dummy_out.data(), 0, stride, lr, lc, rr, rc),
            std::invalid_argument);
    }
}

TEST(Pointwise2DScalar, ExtendedCastAbsClipLogicalAndBitwiseKernels) {
    CheckAllExtendedPointwise2DKernels<false>();
}

TEST(Pointwise2DScalar, GeGLUKernelsAndArtifactSelection) {
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.geglu"), static_cast<int>(spe_binary_op::GegluErf));
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.geglu_tanh"), static_cast<int>(spe_binary_op::GegluTanh));
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.geglu_erf"), static_cast<int>(spe_binary_op::BINARY_NONE));
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    for (const auto op : { spe_binary_op::GegluErf, spe_binary_op::GegluTanh }) {
        const int op_id = static_cast<int>(op);
        for (const auto dt : { SpeKernelDType::kFloat32, SpeKernelDType::kFloat16 }) {
            const int d = static_cast<int>(dt);
            EXPECT_TRUE(SupportsSpeBinary2D(d, d, d, op_id));
            const auto scalar_ns = SelectSpeBinary2DNs(0, d, d, d, op_id);
            EXPECT_EQ(scalar_ns.scope, SpeKernelScope::kSpeKernel);
            EXPECT_EQ(scalar_ns.arch, SpeKernelArch::kScalar);
            const auto cap0_ns = SelectSpeBinary2DNs(SpeKernelTarget(rvv_arch.value, 0), d, d, d, op_id);
            EXPECT_EQ(cap0_ns.scope, SpeKernelScope::kSpeKernel);
            EXPECT_EQ(cap0_ns.arch, SpeKernelArch::kScalar);
            const auto rvv_ns = SelectSpeBinary2DNs(SpeKernelTarget(rvv_arch.value, kSpeKernelRvv), d, d, d, op_id);
            EXPECT_EQ(rvv_ns.scope, SpeKernelScope::kSpeKernel);
            EXPECT_EQ(rvv_ns.arch, SpeKernelArch::kRvv);
        }
        // Unsupported dtypes & mixed dtypes must be rejected.
        for (const auto bad_dt : { SpeKernelDType::kFloat64, SpeKernelDType::kInt32, SpeKernelDType::kInt64,
                                   SpeKernelDType::kInt8, SpeKernelDType::kUInt8 }) {
            const int d = static_cast<int>(bad_dt);
            EXPECT_FALSE(SupportsSpeBinary2D(d, d, d, op_id));
            EXPECT_THROW(SelectSpeBinary2DNs(0, d, d, d, op_id), std::invalid_argument);
            EXPECT_FALSE(SupportsSpeBinary2DQuantize(d, d, d, op_id));
            EXPECT_THROW(SelectSpeBinary2DQuantizeNs(0, d, d, d, op_id), std::invalid_argument);
        }
        EXPECT_FALSE(SupportsSpeBinary2D(static_cast<int>(SpeKernelDType::kFloat32),
                                         static_cast<int>(SpeKernelDType::kFloat32),
                                         static_cast<int>(SpeKernelDType::kFloat16), op_id));
        EXPECT_THROW(SelectSpeBinary2DNs(0, static_cast<int>(SpeKernelDType::kFloat32),
                                         static_cast<int>(SpeKernelDType::kFloat16),
                                         static_cast<int>(SpeKernelDType::kFloat32), op_id),
                     std::invalid_argument);
        EXPECT_THROW(SelectSpeBinary2DNs(0, static_cast<int>(SpeKernelDType::kFloat16),
                                         static_cast<int>(SpeKernelDType::kFloat16),
                                         static_cast<int>(SpeKernelDType::kFloat32), op_id),
                     std::invalid_argument);
    }
    ExportedArtifact<&scalar::spe_binary_2d<float, float, float, spe_binary_op::GegluErf>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::GegluErf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&scalar::spe_binary_2d<float, float, float, spe_binary_op::GegluTanh>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::GegluTanh)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluErf>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::GegluErf)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluTanh>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::GegluTanh)),
        SpeKernelArch::kScalar);
    CheckGLU2D<float, spe_binary_op::GegluErf, false>();
    CheckGLU2D<float, spe_binary_op::GegluTanh, false>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::GegluErf, false>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::GegluTanh, false>();
}

TEST(Pointwise2DScalar, SwiGLUKernelsAndArtifactSelection) {
    EXPECT_EQ(SpeKernelBinaryOpId("pd_op.swiglu"), static_cast<int>(spe_binary_op::Swiglu));
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    const int op_id                          = static_cast<int>(spe_binary_op::Swiglu);
    for (const auto dt : { SpeKernelDType::kFloat32, SpeKernelDType::kFloat16 }) {
        const int d = static_cast<int>(dt);
        EXPECT_TRUE(SupportsSpeBinary2D(d, d, d, op_id));
        const auto scalar_ns = SelectSpeBinary2DNs(0, d, d, d, op_id);
        EXPECT_EQ(scalar_ns.scope, SpeKernelScope::kSpeKernel);
        EXPECT_EQ(scalar_ns.arch, SpeKernelArch::kScalar);
        const auto cap0_ns = SelectSpeBinary2DNs(SpeKernelTarget(rvv_arch.value, 0), d, d, d, op_id);
        EXPECT_EQ(cap0_ns.scope, SpeKernelScope::kSpeKernel);
        EXPECT_EQ(cap0_ns.arch, SpeKernelArch::kScalar);
        const auto rvv_ns = SelectSpeBinary2DNs(SpeKernelTarget(rvv_arch.value, kSpeKernelRvv), d, d, d, op_id);
        EXPECT_EQ(rvv_ns.scope, SpeKernelScope::kSpeKernel);
        EXPECT_EQ(rvv_ns.arch, SpeKernelArch::kRvv);
    }
    for (const auto bad_dt : { SpeKernelDType::kFloat64, SpeKernelDType::kInt32, SpeKernelDType::kInt64,
                               SpeKernelDType::kInt8, SpeKernelDType::kUInt8 }) {
        const int d = static_cast<int>(bad_dt);
        EXPECT_FALSE(SupportsSpeBinary2D(d, d, d, op_id));
        EXPECT_THROW(SelectSpeBinary2DNs(0, d, d, d, op_id), std::invalid_argument);
        EXPECT_FALSE(SupportsSpeBinary2DQuantize(d, d, d, op_id));
        EXPECT_THROW(SelectSpeBinary2DQuantizeNs(0, d, d, d, op_id), std::invalid_argument);
    }
    EXPECT_FALSE(SupportsSpeBinary2D(static_cast<int>(SpeKernelDType::kFloat32),
                                     static_cast<int>(SpeKernelDType::kFloat32),
                                     static_cast<int>(SpeKernelDType::kFloat16), op_id));
    EXPECT_THROW(
        SelectSpeBinary2DNs(0, static_cast<int>(SpeKernelDType::kFloat32), static_cast<int>(SpeKernelDType::kFloat16),
                            static_cast<int>(SpeKernelDType::kFloat32), op_id),
        std::invalid_argument);
    ExportedArtifact<&scalar::spe_binary_2d<float, float, float, spe_binary_op::Swiglu>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::Swiglu)),
        SpeKernelArch::kScalar);
    ExportedArtifact<&scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::Swiglu>>(
        SelectSpeBinary2DNs(0, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::Swiglu)),
        SpeKernelArch::kScalar);
    CheckGLU2D<float, spe_binary_op::Swiglu, false>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::Swiglu, false>();
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(Pointwise2DRvv, ExtendedCastAbsClipLogicalAndBitwiseKernels) {
    CheckAllExtendedPointwise2DKernels<true>();
}

TEST(Pointwise2DRvv, GeGLUKernels) {
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    ExportedArtifact<&rvv::spe_binary_2d<float, float, float, spe_binary_op::GegluErf>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::GegluErf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&rvv::spe_binary_2d<float, float, float, spe_binary_op::GegluTanh>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::GegluTanh)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluErf>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::GegluErf)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluTanh>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::GegluTanh)),
        SpeKernelArch::kRvv);
    CheckGLU2D<float, spe_binary_op::GegluErf, true>();
    CheckGLU2D<float, spe_binary_op::GegluTanh, true>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::GegluErf, true>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::GegluTanh, true>();
}

TEST(Pointwise2DRvv, SwiGLUKernels) {
    SpineArchInfoDef rvv_arch{};
    rvv_arch.fields.core_ext_info.fields.rvv = 1;
    ExportedArtifact<&rvv::spe_binary_2d<float, float, float, spe_binary_op::Swiglu>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat32), int(SpeKernelDType::kFloat32),
                            int(SpeKernelDType::kFloat32), int(spe_binary_op::Swiglu)),
        SpeKernelArch::kRvv);
    ExportedArtifact<&rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::Swiglu>>(
        SelectSpeBinary2DNs(rvv_arch.value, int(SpeKernelDType::kFloat16), int(SpeKernelDType::kFloat16),
                            int(SpeKernelDType::kFloat16), int(spe_binary_op::Swiglu)),
        SpeKernelArch::kRvv);
    CheckGLU2D<float, spe_binary_op::Swiglu, true>();
    CheckGLU2D<_spe_fp16_, spe_binary_op::Swiglu, true>();
}
#endif

}  // namespace
