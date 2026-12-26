// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Matrix-vector multiply for the SE (squeeze-and-excitation) module's two 1x1
// FC layers: `out[j] = bias[j] + sum_i vec[i] * weight[j*K + i]`.
// Both FC layers share this shape — the squeeze FC is [c0, c] -> [c0] and the
// excite FC is [c, c0] -> [c] — so a single kernel covers the whole module.
//
// nb=kb=1 with perm_inner=false reads row-major [m,k] weights.
// Packed false reads [nc,kc,nb,kb]; packed true reads [nc,kc,kb,nb].
// Weight tails are padded at init; input, bias and output keep logical sizes.
// Scalar preserves each layout's accumulation order as the arch reference.
//
// Floating MV accumulates in float and casts back to T on the store, matching spe_mmt4d /
// spe_conv2d_dw_nc. `bias` is `const T*` and may be nullptr (bias-less FC);
// unlike the mmt4d epilogue (which reads bias as f32) this kernel keeps bias in
// the tile dtype, so a fp16 SE module needs no bias cast.

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <class W, class Out, size_t epilogue_type>
void spe_mv_v2(ConstPackedPtr<typename W::raw_elem_t, Tile2D<1, 1>> vec_view,
               W                                                    weight_view,
               const MvBias<W> *                                    bias,
               Out *                                                out,
               int64_t                                              k,
               int64_t                                              m,
               void *                                               epilogue) {
    using Lhs           = typename W::raw_elem_t;
    using Rhs           = Lhs;
    constexpr size_t nb = W::logical_tile_r, kb = W::logical_tile_c;
    constexpr bool   perm_inner = !spekernel::is_row_major_tile<W>;
    const auto *     vec        = vec_view.data();
    const auto *     weight     = weight_view.data();
    using T                     = Lhs;
    static_assert(std::is_same_v<T, Rhs>);
    if constexpr (std::is_same_v<T, int8_t>) {
        static_assert(!perm_inner &&
                      ((nb == 1 && kb == 1) || (nb == 16 && kb == 8) || (nb == 32 && (kb == 8 || kb == 16))));
        if (m <= 0) {
            return;
        }
        const auto &  ep  = detail::MvQuantParams(epilogue);
        const auto *  b   = bias ? static_cast<const float *>(bias) : ep.parameters.AddBias.bias;
        const auto *  x   = static_cast<const int8_t *>(vec);
        const auto *  w   = static_cast<const int8_t *>(weight);
        auto *        dst = static_cast<Out *>(out);
        const int64_t kc  = (k + kb - 1) / kb;
        for (int64_t j = 0; j < m; ++j) {
            int64_t dot = 0;
            for (int64_t i = 0; i < k; ++i) {
                const auto offset = ((j / nb * kc + i / kb) * nb + j % nb) * kb + i % kb;
                dot += static_cast<int32_t>(x[i]) * w[offset];
            }
            dst[j] = detail::FinishMv<Out, epilogue_type>(dot, j, ep, b);
        }
    } else if constexpr (perm_inner) {
        static_assert(std::is_same_v<T, Out>);
        static_assert(perm_inner && nb == (std::is_same_v<T, float> ? 16 : 32) && kb == 8);
        static_assert(epilogue_type == EPILOGUE_TYPE_NONE || epilogue_type == EPILOGUE_TYPE_MINMAXCLIP);
        const auto *  v      = static_cast<const T *>(vec);
        const auto *  w      = static_cast<const T *>(weight);
        const auto *  b      = static_cast<const T *>(bias);
        auto *        output = static_cast<T *>(out);
        const auto *  params = static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
        const int64_t kc     = (k + kb - 1) / kb;
        for (int64_t n = 0; n < m; ++n) {
            float value = 0.f;
            for (int64_t i = 0; i < k; ++i) {
                const auto offset = (((n / nb) * kc + i / kb) * kb + i % kb) * nb + n % nb;
                value += static_cast<float>(v[i]) * static_cast<float>(w[offset]);
            }
            if (b) {
                value += static_cast<float>(b[n]);
            }
            if constexpr (epilogue_type == EPILOGUE_TYPE_MINMAXCLIP) {
                const float lo = params ? params->parameters.MinMaxClip.f_min_value : numeric_limits_min<T>();
                const float hi = params ? params->parameters.MinMaxClip.f_max_value : numeric_limits_max<T>();
                value          = std::min(std::max(value, lo), hi);
            }
            output[n] = static_cast<T>(value);
        }
    } else {
        static_assert(std::is_same_v<T, Out>);
        static_assert(epilogue_type == EPILOGUE_TYPE_NONE || epilogue_type == EPILOGUE_TYPE_MINMAXCLIP);
        static_assert((nb == 1 && kb == 1) || (nb == 32 && kb == 8));
        const T * v = static_cast<const T *>(vec);
        const T * w = static_cast<const T *>(weight);
        const T * b = static_cast<const T *>(bias);
        T *       o = static_cast<T *>(out);

        const auto * epilogue_params =
            static_cast<const mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
        const float min_value =
            epilogue_params == nullptr ? numeric_limits_min<T>() : epilogue_params->parameters.MinMaxClip.f_min_value;
        const float max_value =
            epilogue_params == nullptr ? numeric_limits_max<T>() : epilogue_params->parameters.MinMaxClip.f_max_value;

        if constexpr (nb == 1 && kb == 1) {
            for (int64_t j = 0; j < m; ++j) {
                float acc = (b != nullptr) ? static_cast<float>(b[j]) : 0.0f;
                for (int64_t i = 0; i < k; ++i) {
                    acc += static_cast<float>(v[i]) * static_cast<float>(w[j * k + i]);
                }
                if constexpr (epilogue_type == EPILOGUE_TYPE_MINMAXCLIP) {
                    acc = std::min(std::max(acc, min_value), max_value);
                }
                o[j] = static_cast<T>(acc);
            }
        } else {
            // Packed [nc][kc][nb][kb], zero-padded tails: the pad rows/lanes
            // contribute zero to the accumulation, so the padded weight extent is
            // read unconditionally; the VECTOR side is not padded, so the k tail
            // guards the read.
            const int64_t kceil = (k + kb - 1) / kb;
            for (int64_t j = 0; j < m; ++j) {
                const T * row = w + (j / nb) * kceil * (nb * kb) + (j % nb) * kb;
                float     acc = (b != nullptr) ? static_cast<float>(b[j]) : 0.0f;
                for (int64_t kc = 0; kc < kceil; ++kc) {
                    const T * chunk = row + kc * (nb * kb);
                    for (int64_t i = 0; i < kb; ++i) {
                        const int64_t idx = kc * kb + i;
                        acc += (idx < k ? static_cast<float>(v[idx]) : 0.0f) * static_cast<float>(chunk[i]);
                    }
                }
                if constexpr (epilogue_type == EPILOGUE_TYPE_MINMAXCLIP) {
                    acc = std::min(std::max(acc, min_value), max_value);
                }
                o[j] = static_cast<T>(acc);
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

#define INSTANTIATE_SCALAR_MV(type, nbv, kbv, epi, perm)                                                             \
    template decltype(mlir::speir::spekernel_ext::scalar::spe_mv_v2<                                                 \
                      mlir::speir::spekernel_ext::Panel<const type, nbv, kbv, perm>, type, epi>)                     \
        mlir::speir::spekernel_ext::scalar::spe_mv_v2<mlir::speir::spekernel_ext::Panel<const type, nbv, kbv, perm>, \
                                                      type, epi>;

INSTANTIATE_SCALAR_MV(float, 1, 1, EPILOGUE_TYPE_NONE, false)
INSTANTIATE_SCALAR_MV(float, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false)
INSTANTIATE_SCALAR_MV(_spe_fp16_, 1, 1, EPILOGUE_TYPE_NONE, false)
INSTANTIATE_SCALAR_MV(_spe_fp16_, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false)
INSTANTIATE_SCALAR_MV(_spe_fp16_, 32, 8, EPILOGUE_TYPE_NONE, false)
INSTANTIATE_SCALAR_MV(_spe_fp16_, 32, 8, EPILOGUE_TYPE_MINMAXCLIP, false)
SPE_MV_INT8_INSTANCES(SPE_MV_INSTANTIATE_INT8, scalar, 1, 1)
SPE_MV_INT8_INSTANCES(SPE_MV_INSTANTIATE_INT8, scalar, 16, 8)
SPE_MV_INT8_INSTANCES(SPE_MV_INSTANTIATE_INT8, scalar, 32, 8)
SPE_MV_INT8_INSTANCES(SPE_MV_INSTANTIATE_INT8, scalar, 32, 16)
INSTANTIATE_SCALAR_MV(float, 16, 8, EPILOGUE_TYPE_NONE, true)
INSTANTIATE_SCALAR_MV(float, 16, 8, EPILOGUE_TYPE_MINMAXCLIP, true)
INSTANTIATE_SCALAR_MV(_spe_fp16_, 32, 8, EPILOGUE_TYPE_NONE, true)
INSTANTIATE_SCALAR_MV(_spe_fp16_, 32, 8, EPILOGUE_TYPE_MINMAXCLIP, true)

#undef INSTANTIATE_SCALAR_MV
