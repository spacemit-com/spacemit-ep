// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <type_traits>

namespace mlir::speir::spekernel_ext::detail {

// Dot kernels consume a single [KC, NB, KB] weight panel. The vector has exactly
// K elements. Neither the epilogue nor the result needs extra channels for tails.
template <typename Out, int64_t NB, int64_t KB, size_t Epilogue, typename Dot>
inline void
QuantizedMv(void * vec, void * weight, void * bias, void * out, int64_t k, int64_t m, void * epilogue, Dot dot) {
    constexpr bool requant = Epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
    static_assert((requant && std::is_same_v<Out, int8_t>) ||
                  (Epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT &&
                   (std::is_same_v<Out, float> || std::is_same_v<Out, _spe_fp16_>) ));
    if (m <= 0) {
        return;
    }
    const auto * ep = static_cast<const spekernel::spe_epilogue_params_t<float> *>(epilogue);
    assert(ep && ep->parameters.ReQuantAndDeQuant.scale);
    const auto &      p     = ep->parameters;
    const auto *      b     = bias ? static_cast<const float *>(bias) : p.AddBias.bias;
    const int64_t     row   = p.MMT4D.rows_sum ? p.MMT4D.rows_sum[0] : 0;
    const int64_t     kc    = (k + KB - 1) / KB;
    auto *            dst   = static_cast<Out *>(out);
    // Worst-case signed byte products are 16384. Keep each partial dot
    // within INT32, then combine in INT64 before applying corrections.
    constexpr int64_t chunk = 65536;
    static_assert(chunk % KB == 0);
    for (int64_t n = 0; n < m; n += NB) {
        const auto count = std::min(NB, m - n);
        int64_t    sums[NB]{};
        for (int64_t i = 0; i < k; i += chunk) {
            int32_t partial[NB];
            dot(static_cast<const int8_t *>(vec) + i, static_cast<const int8_t *>(weight) + n * kc * KB + i * NB,
                std::min(k - i, chunk), count, partial);
            for (int64_t j = 0; j < count; ++j) {
                sums[j] += partial[j];
            }
        }
        for (int64_t j = 0; j < count; ++j) {
            const auto c   = n + j;
            const auto acc = sums[j] + row;
            if constexpr (requant) {
                dst[c] = RequantizeAccumulator(acc, c, *ep, b);
            } else {
                const auto corrected = acc + (p.MMT4D.cols_sum ? p.MMT4D.cols_sum[c] : 0);
                const auto value     = static_cast<float>(corrected) * p.ReQuantAndDeQuant.scale[c] + (b ? b[c] : 0.f);
                dst[c] = static_cast<Out>(std::clamp(value, p.MinMaxClip.f_min_value, p.MinMaxClip.f_max_value));
            }
        }
    }
}

}  // namespace mlir::speir::spekernel_ext::detail

#define SPE_MV_INT8_INSTANCES(OP, NS, NB, KB)                             \
    OP(NS, NB, KB, int8_t, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)     \
    OP(NS, NB, KB, _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT) \
    OP(NS, NB, KB, float, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)

#define SPE_MV_INSTANTIATE_INT8(NS, NB, KB, OUT, EPI)                                              \
    template void mlir::speir::spekernel_ext::NS::spe_mv<int8_t, int8_t, OUT, NB, KB, EPI, false>( \
        void *, void *, void *, void *, int64_t, int64_t, void *);
