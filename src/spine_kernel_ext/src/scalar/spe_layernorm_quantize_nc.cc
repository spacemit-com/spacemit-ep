// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"

namespace mlir::speir::spekernel_ext::scalar {

template <typename in_type>
void spe_layernorm_quantize_nc(void *  in,
                               int64_t in_offset,
                               int64_t in_row_stride,
                               int64_t in_chan_stride,
                               void *  gamma,
                               int64_t gamma_offset,
                               void *  beta,
                               int64_t beta_offset,
                               void *  out,
                               int64_t out_offset,
                               int64_t out_row_stride,
                               int64_t out_chan_stride,
                               int64_t n,
                               int64_t c,
                               float   epsilon,
                               float   in_scale,
                               int32_t in_zero_point,
                               float   out_scale,
                               int32_t out_zero_point,
                               void *  workspace) {
    static_assert(std::is_same_v<in_type, int8_t>, "quantized LayerNorm supports INT8 only");
    if (n <= 0 || c <= 0) {
        return;
    }
    assert(workspace != nullptr && reinterpret_cast<uintptr_t>(workspace) % alignof(_spe_fp16_) == 0);
    assert(in_chan_stride > 0 && out_chan_stride > 0);
    assert(std::isfinite(in_scale) && in_scale > 0 && std::isfinite(out_scale) && out_scale > 0);
    assert(in_zero_point >= -128 && in_zero_point <= 127 && out_zero_point >= -128 && out_zero_point <= 127);
    (void) LayernormQuantizeWorkspaceElements(c);
    const int64_t row_bytes  = c * sizeof(_spe_fp16_);
    auto *        values     = static_cast<_spe_fp16_ *>(workspace);
    auto *        half_gamma = values + c;
    auto *        half_beta  = values + 2 * c;
    // Affine parameters retain their external FP32 ABI, but the internal LN
    // operates on FP16 data and affine. Convert only once across all rows.
    spekernel::scalar::spe_cast_2d<float, _spe_fp16_>(gamma, gamma_offset, c * sizeof(float), half_gamma, 0, row_bytes,
                                                      1, c);
    if (beta != nullptr) {
        spekernel::scalar::spe_cast_2d<float, _spe_fp16_>(beta, beta_offset, c * sizeof(float), half_beta, 0, row_bytes,
                                                          1, c);
    }
    const auto * input         = static_cast<const int8_t *>(in) + in_offset;
    auto *       output        = static_cast<int8_t *>(out) + out_offset;
    const float  inverse_scale = 1.0f / out_scale;
    for (int64_t row = 0; row < n; ++row) {
        const auto * input_row  = input + row * in_row_stride;
        auto *       output_row = output + row * out_row_stride;
        for (int64_t ci = 0; ci < c; ++ci) {
            values[ci] = static_cast<_spe_fp16_>(
                static_cast<float>(static_cast<int32_t>(input_row[ci * in_chan_stride]) - in_zero_point) * in_scale);
        }
        spekernel::scalar::spe_layernorm_nc<_spe_fp16_>(values, 0, row_bytes, sizeof(_spe_fp16_), half_gamma, 0,
                                                        beta == nullptr ? nullptr : half_beta, 0, values, 0, row_bytes,
                                                        sizeof(_spe_fp16_), 1, c, epsilon, nullptr);
        for (int64_t ci = 0; ci < c; ++ci) {
            output_row[ci * out_chan_stride] =
                QuantizeInt8(static_cast<float>(values[ci]) * inverse_scale, out_zero_point);
        }
    }
}

template void spe_layernorm_quantize_nc<int8_t>(void *,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                void *,
                                                int64_t,
                                                void *,
                                                int64_t,
                                                void *,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                int64_t,
                                                float,
                                                float,
                                                int32_t,
                                                float,
                                                int32_t,
                                                void *);

}  // namespace mlir::speir::spekernel_ext::scalar
