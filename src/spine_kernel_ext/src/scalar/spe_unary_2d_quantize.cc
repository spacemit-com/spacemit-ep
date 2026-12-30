// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Arithmetic migrated from thirdparty/spine-kernel; see pointwise_2d.md.

#include "spe_kernel_common_inner.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::scalar {
using namespace mlir::speir::spekernel;

template <typename in_type, typename out_type, spekernel::spe_unary_op op>
void spe_unary_2d_quantize(void *  in,
                           int64_t in_offset,
                           int64_t in_stride,
                           void *  out,
                           int64_t out_offset,
                           int64_t out_stride,
                           int64_t x0,
                           int64_t x1,
                           void *  config,
                           float   in_scale,
                           int32_t in_zero_point,
                           float   out_scale,
                           int32_t out_zero_point) {
    if (pointwise_detail::Empty(x0, x1)) {
        return;
    }

    const spe_unary_config * unary_cfg    = (spe_unary_config *) config;
    constexpr auto           MinimumValue = numeric_limits_min<out_type>();
    constexpr auto           MaximumValue = numeric_limits_max<out_type>();
    float                    alpha = 0, beta = 0;

    if (unary_cfg) {
        alpha = unary_cfg->parameters.HardSigmoid.alpha;
        beta  = unary_cfg->parameters.HardSigmoid.beta;
    }

    constexpr bool explicit_f32_qdq = (op == spe_unary_op::Clip || op == spe_unary_op::Sigmoid) &&
                                      std::is_same_v<in_type, int8_t> && std::is_same_v<out_type, int8_t>;
    auto operator_impl = [&](double in_val) {
        double out_val;
        if constexpr (explicit_f32_qdq) {
            in_val = (static_cast<float>(in_val) - static_cast<float>(in_zero_point)) * in_scale;
        } else {
            in_val = (in_val - in_zero_point) * in_scale;
        }
        if constexpr (op == spe_unary_op::Relu) {
            out_val = std::max(0.0, in_val);
        } else if constexpr (op == spe_unary_op::LeakyRelu) {
            out_val = (in_val >= 0.0) ? in_val : in_val * alpha;
        } else if constexpr (op == spe_unary_op::Tanh) {
            out_val = std::tanh(in_val);
        } else if constexpr (op == spe_unary_op::Sigmoid) {
            out_val = 1.0 / (1.0 + std::exp(-in_val));
        } else if constexpr (op == spe_unary_op::Clip) {
            out_val = in_val;
            if (in_val < alpha) {
                out_val = alpha;
            }
            if (in_val > beta) {
                out_val = beta;
            }
        } else if constexpr (op == spe_unary_op::HardSigmoid) {
            out_val = std::max(0.0, std::min(1.0, alpha * in_val + beta));
        } else if constexpr (op == spe_unary_op::Swish) {
            out_val = 1.0 / (1.0 + std::exp(-(alpha * in_val))) * in_val;
        } else if constexpr (op == spe_unary_op::HardSwish) {
            double temp_ = in_val * alpha + beta;
            temp_        = temp_ >= 0.0f ? temp_ : 0.0f;
            temp_        = temp_ <= 1.0f ? temp_ : 1.0f;
            out_val      = temp_ * in_val;
        } else if constexpr (op == spe_unary_op::Elu) {
            out_val = in_val;
            if (in_val < 0) {
                out_val = alpha * (std::exp(in_val) - 1);
            }
        } else if constexpr (op == spe_unary_op::GeluTanh) {
            out_val = 0.5 * in_val *
                      (1 + std::tanh(SpeGeluTanhConstants.SQRT_2_OVER_PI * (in_val + 0.044715 * std::pow(in_val, 3))));
        } else if constexpr (op == spe_unary_op::GeluErf) {
            out_val = 0.5f * in_val * (1.0f + std::erff(in_val / std::sqrt(2.0)));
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
        } else if constexpr (op == spe_unary_op::Erf) {
            out_val = std::erff(in_val);
        } else if constexpr (true) {
            throw std::runtime_error("Unsupported spe_unary_op in spe_unary_quantize.");
        }
        if (typeid(float) != typeid(out_type)) {
            if constexpr (explicit_f32_qdq) {
                // Match explicit Q by rounding before adding the integer zero point.
                const float normalized = static_cast<float>(out_val) * (1.0f / out_scale);
                out_val                = static_cast<double>(std::nearbyintf(normalized)) + out_zero_point;
            } else {
                out_val = std::nearbyintf((out_val / out_scale) + out_zero_point);
            }
            out_val = std::max(out_val, (double) MinimumValue);
            out_val = std::min(out_val, (double) MaximumValue);
        }
        return out_val;
    };

    if constexpr (std::is_integral_v<in_type> && std::is_integral_v<out_type>) {
        // Use lookup table for integral input and output types
        constexpr int64_t table_size = numeric_limits_max<out_type>() - numeric_limits_min<out_type>() + 1;
        out_type          out_val_table[table_size];
        for (int64_t i = 0; i < table_size; i++) {
            double out_val, in_val;
            in_val           = static_cast<double>(i + numeric_limits_min<out_type>());
            out_val_table[i] = static_cast<out_type>(operator_impl(in_val));
        }

        for (int64_t row = 0; row < x0; ++row) {
            auto * in_ptr  = pointwise_detail::Row<in_type>(in, in_offset, in_stride, row);
            auto * out_ptr = pointwise_detail::Row<out_type>(out, out_offset, out_stride, row);
            for (int64_t i = 0; i < x1; i++) {
                out_ptr[i] = out_val_table[static_cast<int64_t>(in_ptr[i]) - numeric_limits_min<out_type>()];
            }
        }
    } else {
        for (int64_t row = 0; row < x0; ++row) {
            auto * in_ptr  = pointwise_detail::Row<in_type>(in, in_offset, in_stride, row);
            auto * out_ptr = pointwise_detail::Row<out_type>(out, out_offset, out_stride, row);
            for (int64_t i = 0; i < x1; i++) {
                double in_val  = static_cast<double>(in_ptr[i]);
                double out_val = operator_impl(in_val);
                out_ptr[i]     = static_cast<out_type>(out_val);
            }
        }
    }
}

template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Relu>(void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        float,
                                                                        int32_t,
                                                                        float,
                                                                        int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu>(void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *,
                                                                             float,
                                                                             int32_t,
                                                                             float,
                                                                             int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Tanh>(void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        float,
                                                                        int32_t,
                                                                        float,
                                                                        int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           float,
                                                                           int32_t,
                                                                           float,
                                                                           int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>(void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        int64_t,
                                                                        void *,
                                                                        float,
                                                                        int32_t,
                                                                        float,
                                                                        int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               float,
                                                                               int32_t,
                                                                               float,
                                                                               int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>(void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         float,
                                                                         int32_t,
                                                                         float,
                                                                         int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSwish>(void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *,
                                                                             float,
                                                                             int32_t,
                                                                             float,
                                                                             int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Elu>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       float,
                                                                       int32_t,
                                                                       float,
                                                                       int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluTanh>(void *,
                                                                            int64_t,
                                                                            int64_t,
                                                                            void *,
                                                                            int64_t,
                                                                            int64_t,
                                                                            int64_t,
                                                                            int64_t,
                                                                            void *,
                                                                            float,
                                                                            int32_t,
                                                                            float,
                                                                            int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluErf>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           float,
                                                                           int32_t,
                                                                           float,
                                                                           int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Abs>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       float,
                                                                       int32_t,
                                                                       float,
                                                                       int32_t);
template void spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Erf>(void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       int64_t,
                                                                       void *,
                                                                       float,
                                                                       int32_t,
                                                                       float,
                                                                       int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Relu>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          float,
                                                                          int32_t,
                                                                          float,
                                                                          int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               float,
                                                                               int32_t,
                                                                               float,
                                                                               int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Tanh>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          float,
                                                                          int32_t,
                                                                          float,
                                                                          int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid>(void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *,
                                                                             float,
                                                                             int32_t,
                                                                             float,
                                                                             int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Clip>(void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          int64_t,
                                                                          void *,
                                                                          float,
                                                                          int32_t,
                                                                          float,
                                                                          int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid>(void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 void *,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 int64_t,
                                                                                 void *,
                                                                                 float,
                                                                                 int32_t,
                                                                                 float,
                                                                                 int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Swish>(void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           int64_t,
                                                                           void *,
                                                                           float,
                                                                           int32_t,
                                                                           float,
                                                                           int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish>(void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               int64_t,
                                                                               void *,
                                                                               float,
                                                                               int32_t,
                                                                               float,
                                                                               int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Elu>(void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         float,
                                                                         int32_t,
                                                                         float,
                                                                         int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh>(void *,
                                                                              int64_t,
                                                                              int64_t,
                                                                              void *,
                                                                              int64_t,
                                                                              int64_t,
                                                                              int64_t,
                                                                              int64_t,
                                                                              void *,
                                                                              float,
                                                                              int32_t,
                                                                              float,
                                                                              int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf>(void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             int64_t,
                                                                             void *,
                                                                             float,
                                                                             int32_t,
                                                                             float,
                                                                             int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Abs>(void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         float,
                                                                         int32_t,
                                                                         float,
                                                                         int32_t);
template void spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Erf>(void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         int64_t,
                                                                         void *,
                                                                         float,
                                                                         int32_t,
                                                                         float,
                                                                         int32_t);
template void spe_unary_2d_quantize<int8_t, float, spe_unary_op::Exp>(void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      int64_t,
                                                                      void *,
                                                                      float,
                                                                      int32_t,
                                                                      float,
                                                                      int32_t);

}  // namespace mlir::speir::spekernel_ext::scalar
