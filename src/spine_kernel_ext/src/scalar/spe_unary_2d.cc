// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.

#include "spe_kernel_common_inner.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace mlir::speir::spekernel_ext::scalar {
using namespace mlir::speir::spekernel;

namespace {
inline double RoundHalfToEven(double x) {
    if (!std::isfinite(x) || x == 0.0) {
        return x;
    }
    const double ax = std::fabs(x);
    if (ax >= 4503599627370496.0) {
        return x;
    }
    const double floor_ax = std::floor(ax);
    const double frac     = ax - floor_ax;
    double       rounded  = floor_ax;
    if (frac > 0.5 || (frac == 0.5 && (static_cast<uint64_t>(floor_ax) & 1ULL) != 0ULL)) {
        rounded += 1.0;
    }
    return std::copysign(rounded, x);
}
}  // namespace

template <typename in_type, typename out_type, spekernel::spe_unary_op op>
void spe_unary_2d(void *  in,
                  int64_t in_offset,
                  int64_t in_stride,
                  void *  out,
                  int64_t out_offset,
                  int64_t out_stride,
                  int64_t x0,
                  int64_t x1,
                  void *  config) {
    if (pointwise_detail::Empty(x0, x1)) {
        return;
    }
    const auto * unary_cfg = static_cast<const spe_unary_config *>(config);
    for (int64_t row = 0; row < x0; ++row) {
        auto * in_ptr  = pointwise_detail::Row<in_type>(in, in_offset, in_stride, row);
        auto * out_ptr = pointwise_detail::Row<out_type>(out, out_offset, out_stride, row);
        if constexpr (op == spe_unary_op::Abs && std::is_same_v<in_type, out_type> && std::is_integral_v<in_type>) {
            if constexpr (std::is_unsigned_v<in_type>) {
                std::memcpy(out_ptr, in_ptr, static_cast<size_t>(x1) * sizeof(in_type));
            } else {
                using U = std::make_unsigned_t<in_type>;
                for (int64_t i = 0; i < x1; ++i) {
                    const in_type v = in_ptr[i];
                    out_ptr[i]      = v < 0 ? static_cast<in_type>(U{ 0 } - static_cast<U>(v)) : v;
                }
            }
            continue;
        }
        if constexpr (op == spe_unary_op::Sign && std::is_same_v<in_type, out_type> && std::is_integral_v<in_type>) {
            for (int64_t i = 0; i < x1; ++i) {
                const in_type v = in_ptr[i];
                if constexpr (std::is_unsigned_v<in_type>) {
                    out_ptr[i] = v > 0 ? out_type{ 1 } : out_type{ 0 };
                } else {
                    out_ptr[i] = v > 0 ? out_type{ 1 } : (v < 0 ? out_type{ -1 } : out_type{ 0 });
                }
            }
            continue;
        }
        if constexpr (op == spe_unary_op::Shrink) {
            const float bias  = unary_cfg ? unary_cfg->parameters.Shrink.bias : 0.0f;
            const float lambd = unary_cfg ? unary_cfg->parameters.Shrink.lambd : 0.5f;
            for (int64_t i = 0; i < x1; ++i) {
                const float val = static_cast<float>(in_ptr[i]);
                float       res = 0.0f;
                if (val < -lambd) {
                    res = val + bias;
                } else if (val > lambd) {
                    res = val - bias;
                }
                out_ptr[i] = static_cast<out_type>(res);
            }
            continue;
        }
        if constexpr (op == spe_unary_op::ThresholdedRelu) {
            const float alpha = unary_cfg ? unary_cfg->parameters.ThresholdedRelu.alpha : 1.0f;
            for (int64_t i = 0; i < x1; ++i) {
                const float val = static_cast<float>(in_ptr[i]);
                out_ptr[i]      = val > alpha ? static_cast<out_type>(in_ptr[i]) : static_cast<out_type>(0.0f);
            }
            continue;
        }
        if constexpr (op == spe_unary_op::Round && std::is_same_v<in_type, out_type>) {
            for (int64_t i = 0; i < x1; ++i) {
                if constexpr (std::is_same_v<in_type, _spe_fp16_>) {
                    uint16_t raw = 0;
                    std::memcpy(&raw, &in_ptr[i], sizeof(raw));
                    if ((raw & 0x7FFFu) == 0u) {
                        out_ptr[i] = in_ptr[i];
                        continue;
                    }
                }
                out_ptr[i] = static_cast<out_type>(RoundHalfToEven(static_cast<double>(in_ptr[i])));
            }
            continue;
        }
        for (int64_t i = 0; i < x1; i++) {
            double out_val, in_val;

            in_val = static_cast<double>(in_ptr[i]);
            if constexpr (op == spe_unary_op::Relu) {
                out_val = std::max(0.0, in_val);
            } else if constexpr (op == spe_unary_op::LeakyRelu) {
                const float alpha = unary_cfg->parameters.LeakyRelu.alpha;

                out_val = (in_val >= 0.0) ? in_val : in_val * alpha;
            } else if constexpr (op == spe_unary_op::Tanh) {
                out_val = std::tanh(in_val);
            } else if constexpr (op == spe_unary_op::Sigmoid) {
                out_val = 1.0 / (1.0 + std::exp(-in_val));

            } else if constexpr (op == spe_unary_op::HardSigmoid) {
                const float alpha = unary_cfg->parameters.HardSigmoid.alpha;
                const float beta  = unary_cfg->parameters.HardSigmoid.beta;

                out_val = std::max(0.0, std::min(1.0, alpha * in_val + beta));

            } else if constexpr (op == spe_unary_op::Swish) {
                const float alpha = unary_cfg->parameters.Swish.alpha;

                out_val = 1.0 / (1.0 + std::exp(-(alpha * in_val))) * in_val;

            } else if constexpr (op == spe_unary_op::HardSwish) {
                const float alpha = unary_cfg->parameters.HardSigmoid.alpha;
                const float beta  = unary_cfg->parameters.HardSigmoid.beta;

                double temp_ = in_val * alpha + beta;
                temp_        = temp_ >= 0.0f ? temp_ : 0.0f;
                temp_        = temp_ <= 1.0f ? temp_ : 1.0f;
                out_val      = temp_ * in_val;

            } else if constexpr (op == spe_unary_op::Elu) {
                const float alpha = unary_cfg->parameters.Elu.alpha;

                out_val = in_val;
                if ((float) in_ptr[i] < 0.0f) {
                    out_val = alpha * (std::exp(in_val) - 1);
                }

            } else if constexpr (op == spe_unary_op::GeluTanh) {
                out_val =
                    0.5 * in_val *
                    (1 + std::tanh(SpeGeluTanhConstants.SQRT_2_OVER_PI * (in_val + 0.044715 * std::pow(in_val, 3))));

            } else if constexpr (op == spe_unary_op::GeluErf) {
                if (unary_cfg && unary_cfg->precision_mode == 1) {
                    out_val = in_val / (1.0 + std::exp(-1.702 * in_val));
                } else {
                    out_val = 0.5f * in_val * (1.0f + std::erff(in_val / std::sqrt(2.0)));
                }

            } else if constexpr (op == spe_unary_op::Celu) {
                const float alpha = unary_cfg->parameters.Celu.alpha;

                out_val = std::max(0.0, in_val) + std::min(0.0, alpha * (std::exp(in_val / alpha) - 1.0));

            } else if constexpr (op == spe_unary_op::Selu) {
                const float alpha = unary_cfg->parameters.Selu.alpha;
                const float gamma = unary_cfg->parameters.Selu.gamma;

                out_val = in_val > 0.0 ? gamma * in_val : gamma * alpha * (std::exp(in_val) - 1.0);

            } else if constexpr (op == spe_unary_op::Exp) {
                out_val = std::exp(in_val);
            } else if constexpr (op == spe_unary_op::Sqrt) {
                out_val = std::sqrt(in_val);
            } else if constexpr (op == spe_unary_op::Reciprocal) {
                out_val = 1.0 / in_val;
            } else if constexpr (op == spe_unary_op::RSqrt) {
                out_val = 1.0 / std::sqrt(in_val);
            } else if constexpr (op == spe_unary_op::Abs) {
                out_val = std::abs(in_val);
            } else if constexpr (op == spe_unary_op::Neg) {
                out_val = -1.0 * (in_val);
            } else if constexpr (op == spe_unary_op::Log) {
                out_val = std::log(in_val);
            } else if constexpr (op == spe_unary_op::Erf) {
                out_val = std::erff(in_val);
            } else if constexpr (op == spe_unary_op::Softplus) {
                out_val = std::max(in_val, 0.0) + std::log1p(std::exp(-std::abs(in_val)));
            } else if constexpr (op == spe_unary_op::Softsign) {
                out_val = in_val / (1.0 + std::abs(in_val));
            } else if constexpr (op == spe_unary_op::Sin) {
                out_val = std::sin(in_val);
            } else if constexpr (op == spe_unary_op::Cos) {
                out_val = std::cos(in_val);
            } else if constexpr (op == spe_unary_op::Tan) {
                out_val = std::tan(in_val);
            } else if constexpr (op == spe_unary_op::Sinh) {
                out_val = std::sinh(in_val);
            } else if constexpr (op == spe_unary_op::Cosh) {
                out_val = std::cosh(in_val);
            } else if constexpr (op == spe_unary_op::Tanh) {
                out_val = std::tanh(in_val);
            } else if constexpr (op == spe_unary_op::Floor) {
                out_val = std::floor(in_val);
            } else if constexpr (op == spe_unary_op::Ceil) {
                out_val = std::ceil(in_val);
            } else if constexpr (op == spe_unary_op::Expm1) {
                out_val = std::expm1(in_val);
            } else if constexpr (op == spe_unary_op::Log1p) {
                out_val = std::log1p(in_val);
            } else if constexpr (op == spe_unary_op::Round) {
                out_val = RoundHalfToEven(in_val);
            } else if constexpr (op == spe_unary_op::Sign) {
                out_val = (in_val > 0.0) ? 1.0 : ((in_val < 0.0) ? -1.0 : 0.0);
            } else if constexpr (op == spe_unary_op::Mish) {
                const double sp = std::max(in_val, 0.0) + std::log1p(std::exp(-std::abs(in_val)));
                out_val         = in_val * std::tanh(sp);
            }
            out_ptr[i] = static_cast<out_type>(out_val);
        }
    }
}

template void spe_unary_2d<float, float, spe_unary_op::Relu>(void *,
                                                             int64_t,
                                                             int64_t,
                                                             void *,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             void *);
template void spe_unary_2d<float, float, spe_unary_op::LeakyRelu>(void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *);
template void spe_unary_2d<float, float, spe_unary_op::Sigmoid>(void *,
                                                                int64_t,
                                                                int64_t,
                                                                void *,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                void *);
template void spe_unary_2d<float, float, spe_unary_op::HardSigmoid>(void *,
                                                                    int64_t,
                                                                    int64_t,
                                                                    void *,
                                                                    int64_t,
                                                                    int64_t,
                                                                    int64_t,
                                                                    int64_t,
                                                                    void *);
template void spe_unary_2d<float, float, spe_unary_op::Swish>(void *,
                                                              int64_t,
                                                              int64_t,
                                                              void *,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              void *);
template void spe_unary_2d<float, float, spe_unary_op::HardSwish>(void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *);
template void spe_unary_2d<float, float, spe_unary_op::Elu>(void *,
                                                            int64_t,
                                                            int64_t,
                                                            void *,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            void *);
template void spe_unary_2d<float, float, spe_unary_op::Selu>(void *,
                                                             int64_t,
                                                             int64_t,
                                                             void *,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             void *);
template void spe_unary_2d<float, float, spe_unary_op::Celu>(void *,
                                                             int64_t,
                                                             int64_t,
                                                             void *,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             void *);
template void spe_unary_2d<float, float, spe_unary_op::GeluTanh>(void *,
                                                                 int64_t,
                                                                 int64_t,
                                                                 void *,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 void *);
template void spe_unary_2d<float, float, spe_unary_op::GeluErf>(void *,
                                                                int64_t,
                                                                int64_t,
                                                                void *,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                void *);
template void spe_unary_2d<float, float, spe_unary_op::Exp>(void *,
                                                            int64_t,
                                                            int64_t,
                                                            void *,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            void *);
template void spe_unary_2d<float, float, spe_unary_op::Sqrt>(void *,
                                                             int64_t,
                                                             int64_t,
                                                             void *,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             void *);
template void spe_unary_2d<float, float, spe_unary_op::Reciprocal>(void *,
                                                                   int64_t,
                                                                   int64_t,
                                                                   void *,
                                                                   int64_t,
                                                                   int64_t,
                                                                   int64_t,
                                                                   int64_t,
                                                                   void *);
template void spe_unary_2d<float, float, spe_unary_op::RSqrt>(void *,
                                                              int64_t,
                                                              int64_t,
                                                              void *,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              void *);
template void spe_unary_2d<float, float, spe_unary_op::Abs>(void *,
                                                            int64_t,
                                                            int64_t,
                                                            void *,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            void *);
template void spe_unary_2d<float, float, spe_unary_op::Neg>(void *,
                                                            int64_t,
                                                            int64_t,
                                                            void *,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            void *);
template void spe_unary_2d<float, float, spe_unary_op::Log>(void *,
                                                            int64_t,
                                                            int64_t,
                                                            void *,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            void *);
template void spe_unary_2d<float, float, spe_unary_op::Erf>(void *,
                                                            int64_t,
                                                            int64_t,
                                                            void *,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            void *);
template void spe_unary_2d<float, float, spe_unary_op::Softplus>(void *,
                                                                 int64_t,
                                                                 int64_t,
                                                                 void *,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 void *);
template void spe_unary_2d<float, float, spe_unary_op::Softsign>(void *,
                                                                 int64_t,
                                                                 int64_t,
                                                                 void *,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 void *);
template void spe_unary_2d<float, float, spe_unary_op::Sin>(void *,
                                                            int64_t,
                                                            int64_t,
                                                            void *,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            void *);
template void spe_unary_2d<float, float, spe_unary_op::Cos>(void *,
                                                            int64_t,
                                                            int64_t,
                                                            void *,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            void *);
template void spe_unary_2d<float, float, spe_unary_op::Tan>(void *,
                                                            int64_t,
                                                            int64_t,
                                                            void *,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            int64_t,
                                                            void *);
template void spe_unary_2d<float, float, spe_unary_op::Sinh>(void *,
                                                             int64_t,
                                                             int64_t,
                                                             void *,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             void *);
template void spe_unary_2d<float, float, spe_unary_op::Cosh>(void *,
                                                             int64_t,
                                                             int64_t,
                                                             void *,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             void *);
template void spe_unary_2d<float, float, spe_unary_op::Tanh>(void *,
                                                             int64_t,
                                                             int64_t,
                                                             void *,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             void *);
template void spe_unary_2d<float, float, spe_unary_op::Floor>(void *,
                                                              int64_t,
                                                              int64_t,
                                                              void *,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              void *);
template void spe_unary_2d<float, float, spe_unary_op::Ceil>(void *,
                                                             int64_t,
                                                             int64_t,
                                                             void *,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             void *);
template void spe_unary_2d<_spe_fp16_, float, spe_unary_op::Exp>(void *,
                                                                 int64_t,
                                                                 int64_t,
                                                                 void *,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 int64_t,
                                                                 void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu>(void *,
                                                                            int64_t,
                                                                            int64_t,
                                                                            void *,
                                                                            int64_t,
                                                                            int64_t,
                                                                            int64_t,
                                                                            int64_t,
                                                                            void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid>(void *,
                                                                              int64_t,
                                                                              int64_t,
                                                                              void *,
                                                                              int64_t,
                                                                              int64_t,
                                                                              int64_t,
                                                                              int64_t,
                                                                              void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish>(void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish>(void *,
                                                                            int64_t,
                                                                            int64_t,
                                                                            void *,
                                                                            int64_t,
                                                                            int64_t,
                                                                            int64_t,
                                                                            int64_t,
                                                                            void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Celu>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal>(void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt>(void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Log>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Softplus>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Softsign>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tan>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sinh>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cosh>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Floor>(void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *);
template void spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Ceil>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *);
template void spe_unary_2d<double, double, spe_unary_op::Abs>(void *,
                                                              int64_t,
                                                              int64_t,
                                                              void *,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              void *);
template void spe_unary_2d<int8_t, int8_t, spe_unary_op::Abs>(void *,
                                                              int64_t,
                                                              int64_t,
                                                              void *,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              int64_t,
                                                              void *);
template void spe_unary_2d<uint8_t, uint8_t, spe_unary_op::Abs>(void *,
                                                                int64_t,
                                                                int64_t,
                                                                void *,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                void *);
template void spe_unary_2d<int16_t, int16_t, spe_unary_op::Abs>(void *,
                                                                int64_t,
                                                                int64_t,
                                                                void *,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                void *);
template void spe_unary_2d<uint16_t, uint16_t, spe_unary_op::Abs>(void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *);
template void spe_unary_2d<int32_t, int32_t, spe_unary_op::Abs>(void *,
                                                                int64_t,
                                                                int64_t,
                                                                void *,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                void *);
template void spe_unary_2d<uint32_t, uint32_t, spe_unary_op::Abs>(void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *);
template void spe_unary_2d<int64_t, int64_t, spe_unary_op::Abs>(void *,
                                                                int64_t,
                                                                int64_t,
                                                                void *,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                int64_t,
                                                                void *);
template void spe_unary_2d<uint64_t, uint64_t, spe_unary_op::Abs>(void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void *);

#define INSTANTIATE_UNARY_SAME(T, OP)                                                                               \
    template void spe_unary_2d<T, T, spe_unary_op::OP>(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, \
                                                       int64_t, void *);

#define INSTANTIATE_UNARY_FLOAT(OP)   \
    INSTANTIATE_UNARY_SAME(float, OP) \
    INSTANTIATE_UNARY_SAME(_spe_fp16_, OP)

#define INSTANTIATE_UNARY_TEN_TYPES(OP)  \
    INSTANTIATE_UNARY_FLOAT(OP)          \
    INSTANTIATE_UNARY_SAME(int8_t, OP)   \
    INSTANTIATE_UNARY_SAME(uint8_t, OP)  \
    INSTANTIATE_UNARY_SAME(int16_t, OP)  \
    INSTANTIATE_UNARY_SAME(uint16_t, OP) \
    INSTANTIATE_UNARY_SAME(int32_t, OP)  \
    INSTANTIATE_UNARY_SAME(uint32_t, OP) \
    INSTANTIATE_UNARY_SAME(int64_t, OP)  \
    INSTANTIATE_UNARY_SAME(uint64_t, OP)

INSTANTIATE_UNARY_FLOAT(Expm1)
INSTANTIATE_UNARY_FLOAT(Log1p)
INSTANTIATE_UNARY_FLOAT(Round)
INSTANTIATE_UNARY_FLOAT(Mish)
INSTANTIATE_UNARY_FLOAT(ThresholdedRelu)
INSTANTIATE_UNARY_TEN_TYPES(Sign)
INSTANTIATE_UNARY_TEN_TYPES(Shrink)

#undef INSTANTIATE_UNARY_TEN_TYPES
#undef INSTANTIATE_UNARY_FLOAT
#undef INSTANTIATE_UNARY_SAME

}  // namespace mlir::speir::spekernel_ext::scalar
