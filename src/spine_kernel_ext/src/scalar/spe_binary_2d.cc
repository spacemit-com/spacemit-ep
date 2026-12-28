// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.

#include "spe_kernel_common_inner.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {
using namespace mlir::speir::spekernel;

namespace {
// Avoid double rounding above 2^53 and signed overflow. The low N bits
// match the same-width RVV operations, including multiplication.
template <spe_binary_op Op, typename T> T IntegerOp(T a, T b) {
    if constexpr (Op == spe_binary_op::DIV) {
        // Zero divisors were rejected for the entire rectangle.
        return a == std::numeric_limits<T>::min() && b == T{ -1 } ? a : a / b;
    } else {
        using U = std::make_unsigned_t<T>;
        U bits;
        if constexpr (Op == spe_binary_op::ADD) {
            bits = U(a) + U(b);
        } else if constexpr (Op == spe_binary_op::SUB) {
            bits = U(a) - U(b);
        } else {
            static_assert(Op == spe_binary_op::MUL);
            bits = U(a) * U(b);
        }
        T result;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    }
}
}  // namespace

template <typename lhs_type, typename rhs_type, typename out_type, spekernel::spe_binary_op op>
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
    }
    const int64_t rows = pointwise_detail::BroadcastExtent(x0, x2);
    const int64_t cols = pointwise_detail::BroadcastExtent(x1, x3);
    if (pointwise_detail::Empty(rows, cols)) {
        return;
    }
    constexpr bool integer =
        std::is_integral_v<lhs_type> && std::is_same_v<lhs_type, rhs_type> && std::is_same_v<lhs_type, out_type>;
    constexpr bool modulo = op == spe_binary_op::ModFloor || op == spe_binary_op::ModTrunc;
    if constexpr (integer && (modulo || op == spe_binary_op::DIV)) {
        const int64_t rhs_rows = (x2 == 1) ? 1 : rows;
        for (int64_t r = 0; r < rhs_rows; ++r) {
            const auto * rhs_ptr = pointwise_detail::Row<rhs_type>(rhs, rhs_offset, rhs_stride, r);
            for (int64_t c = 0; c < x3; ++c) {
                if (rhs_ptr[c] == rhs_type{ 0 }) {
                    throw std::invalid_argument(modulo ? "Integer modulo by zero" : "Integer division by zero");
                }
            }
        }
    }
    if constexpr (integer && modulo) {
        for (int64_t row = 0; row < rows; ++row) {
            const auto * lhs_ptr = pointwise_detail::Row<lhs_type>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
            const auto * rhs_ptr = pointwise_detail::Row<rhs_type>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
            auto *       out_ptr = pointwise_detail::Row<out_type>(out, out_offset, out_stride, row);
            for (int64_t i = 0; i < cols; ++i) {
                const lhs_type a = lhs_ptr[x1 == 1 ? 0 : i];
                const rhs_type b = rhs_ptr[x3 == 1 ? 0 : i];
                if constexpr (std::is_signed_v<lhs_type>) {
                    if (a == std::numeric_limits<lhs_type>::min() && b == rhs_type{ -1 }) {
                        out_ptr[i] = out_type{ 0 };
                    } else {
                        out_type res = static_cast<out_type>(a % b);
                        if constexpr (op == spe_binary_op::ModFloor) {
                            if (res != 0 && ((res < 0) != (b < 0))) {
                                res = static_cast<out_type>(res + b);
                            }
                        }
                        out_ptr[i] = res;
                    }
                } else {
                    out_ptr[i] = static_cast<out_type>(a % b);
                }
            }
        }
        return;
    }
    if constexpr (op == spe_binary_op::ModTrunc && !std::is_integral_v<lhs_type>) {
        for (int64_t row = 0; row < rows; ++row) {
            const auto * lhs_ptr = pointwise_detail::Row<lhs_type>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
            const auto * rhs_ptr = pointwise_detail::Row<rhs_type>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
            auto *       out_ptr = pointwise_detail::Row<out_type>(out, out_offset, out_stride, row);
            for (int64_t i = 0; i < cols; ++i) {
                const float a = static_cast<float>(lhs_ptr[x1 == 1 ? 0 : i]);
                const float b = static_cast<float>(rhs_ptr[x3 == 1 ? 0 : i]);
                out_ptr[i]    = static_cast<out_type>(std::fmod(a, b));
            }
        }
        return;
    }
    for (int64_t row = 0; row < rows; ++row) {
        auto * lhs_ptr = pointwise_detail::Row<lhs_type>(lhs, lhs_offset, lhs_stride, x0 == 1 ? 0 : row);
        auto * rhs_ptr = pointwise_detail::Row<rhs_type>(rhs, rhs_offset, rhs_stride, x2 == 1 ? 0 : row);
        auto * out_ptr = pointwise_detail::Row<out_type>(out, out_offset, out_stride, row);
        if constexpr (op == spe_binary_op::GegluErf || op == spe_binary_op::GegluTanh || op == spe_binary_op::Swiglu) {
            constexpr float kInvSqrt2 = 0.70710678118654752440f;
            for (int64_t i = 0; i < cols; ++i) {
                const float x    = static_cast<float>(lhs_ptr[i]);
                const float gate = static_cast<float>(rhs_ptr[i]);
                float       act  = 0.0f;
                if constexpr (op == spe_binary_op::GegluErf) {
                    act = 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
                } else if constexpr (op == spe_binary_op::GegluTanh) {
                    const float inner =
                        SpeGeluTanhConstants.SQRT_2_OVER_PI * (x + SpeGeluTanhConstants.GELU_COEF_A * x * x * x);
                    act = 0.5f * x * (1.0f + std::tanh(inner));
                } else {
                    act = x * (1.0f / (1.0f + std::exp(-x)));
                }
                out_ptr[i] = static_cast<out_type>(act * gate);
            }
            continue;
        }
        if constexpr (integer && (op == spe_binary_op::ADD || op == spe_binary_op::SUB || op == spe_binary_op::MUL ||
                                  op == spe_binary_op::DIV)) {
            for (int64_t i = 0; i < cols; ++i) {
                out_ptr[i] = IntegerOp<op>(lhs_ptr[x1 == 1 ? 0 : i], rhs_ptr[x3 == 1 ? 0 : i]);
            }
            continue;
        }
        for (int64_t i = 0; i < cols; i++) {
            double out_val, lhs_val, rhs_val;
            lhs_val = static_cast<double>(lhs_ptr[x1 == 1 ? 0 : i]);
            rhs_val = static_cast<double>(rhs_ptr[x3 == 1 ? 0 : i]);

            if constexpr (op == spe_binary_op::ADD) {
                out_val = lhs_val + rhs_val;
            } else if constexpr (op == spe_binary_op::SUB) {
                out_val = lhs_val - rhs_val;
            } else if constexpr (op == spe_binary_op::MUL) {
                out_val = lhs_val * rhs_val;
            } else if constexpr (op == spe_binary_op::DIV) {
                out_val = lhs_val / rhs_val;
            } else if constexpr (op == spe_binary_op::MUL_ADD) {
                out_val = lhs_val * rhs_val + static_cast<double>(out_ptr[i]);
            } else if constexpr (op == spe_binary_op::POW) {
                out_val = std::pow(lhs_val, rhs_val);
            } else if constexpr (op == spe_binary_op::PReLU) {
                // lhs is the data, rhs is the slope (per-element for vv, scalar for vf).
                out_val = (lhs_val > 0.0) ? lhs_val : lhs_val * rhs_val;
            }
            out_ptr[i] = static_cast<out_type>(out_val);
        }
    }
}

template void spe_binary_2d<float, float, float, spe_binary_op::ADD>(void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t);
template void spe_binary_2d<float, float, float, spe_binary_op::SUB>(void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t);
template void spe_binary_2d<float, float, float, spe_binary_op::MUL>(void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t);
template void spe_binary_2d<float, float, float, spe_binary_op::DIV>(void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t);
template void spe_binary_2d<float, float, float, spe_binary_op::MUL_ADD>(void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t);
template void spe_binary_2d<float, float, float, spe_binary_op::POW>(void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     void *,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t,
                                                                     int64_t);
template void spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::ADD>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t);
template void spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::SUB>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t);
template void spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t);
template void spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::DIV>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t);
template void spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL_ADD>(void *,
                                                                              int64_t,
                                                                              int64_t,
                                                                              void *,
                                                                              int64_t,
                                                                              int64_t,
                                                                              void *,
                                                                              int64_t,
                                                                              int64_t,
                                                                              int64_t,
                                                                              int64_t,
                                                                              int64_t,
                                                                              int64_t);
template void spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::POW>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::ADD>(void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::SUB>(void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL>(void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::DIV>(void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL_ADD>(void *,
                                                                                        int64_t,
                                                                                        int64_t,
                                                                                        void *,
                                                                                        int64_t,
                                                                                        int64_t,
                                                                                        void *,
                                                                                        int64_t,
                                                                                        int64_t,
                                                                                        int64_t,
                                                                                        int64_t,
                                                                                        int64_t,
                                                                                        int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::POW>(void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    void *,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t,
                                                                                    int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::ADD>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::SUB>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::MUL>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::DIV>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::MUL_ADD>(void *,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   void *,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   void *,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t,
                                                                                   int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::POW>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t);
template void spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::ADD>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::SUB>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::MUL>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::DIV>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::MUL_ADD>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t);
template void spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::POW>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::ADD>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::SUB>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::MUL>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::DIV>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::MUL_ADD>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t);
template void spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::POW>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<float, float, float, spe_binary_op::PReLU>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU>(void *,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      void *,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      void *,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t,
                                                                                      int64_t);
template void spe_binary_2d<float, float, float, spe_binary_op::GegluErf>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t);
template void spe_binary_2d<float, float, float, spe_binary_op::GegluTanh>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluErf>(void *,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         void *,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         void *,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         int64_t,
                                                                                         int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::GegluTanh>(void *,
                                                                                          int64_t,
                                                                                          int64_t,
                                                                                          void *,
                                                                                          int64_t,
                                                                                          int64_t,
                                                                                          void *,
                                                                                          int64_t,
                                                                                          int64_t,
                                                                                          int64_t,
                                                                                          int64_t,
                                                                                          int64_t,
                                                                                          int64_t);
template void spe_binary_2d<float, float, float, spe_binary_op::Swiglu>(void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t);
template void spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::Swiglu>(void *,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       void *,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       void *,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t,
                                                                                       int64_t);

#define INSTANTIATE_BINARY_SAME(T, OP)                                                                           \
    template void spe_binary_2d<T, T, T, spe_binary_op::OP>(void *, int64_t, int64_t, void *, int64_t, int64_t,  \
                                                            void *, int64_t, int64_t, int64_t, int64_t, int64_t, \
                                                            int64_t);

#define INSTANTIATE_BINARY_INTEGERS(OP)   \
    INSTANTIATE_BINARY_SAME(int8_t, OP)   \
    INSTANTIATE_BINARY_SAME(uint8_t, OP)  \
    INSTANTIATE_BINARY_SAME(int16_t, OP)  \
    INSTANTIATE_BINARY_SAME(uint16_t, OP) \
    INSTANTIATE_BINARY_SAME(int32_t, OP)  \
    INSTANTIATE_BINARY_SAME(uint32_t, OP) \
    INSTANTIATE_BINARY_SAME(int64_t, OP)  \
    INSTANTIATE_BINARY_SAME(uint64_t, OP)

INSTANTIATE_BINARY_INTEGERS(ModFloor)
INSTANTIATE_BINARY_INTEGERS(ModTrunc)
INSTANTIATE_BINARY_SAME(float, ModTrunc)
INSTANTIATE_BINARY_SAME(_spe_fp16_, ModTrunc)

#undef INSTANTIATE_BINARY_INTEGERS
#undef INSTANTIATE_BINARY_SAME

}  // namespace mlir::speir::spekernel_ext::scalar
