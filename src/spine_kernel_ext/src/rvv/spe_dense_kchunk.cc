// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// RVV implementations (PackedPtr ABI, zero stack buffers) for K-chunked
// dense accumulation (perm_inner=true FP32/FP16), row-major accumulator
// epilogue finalization, and vectorized 2D NHWC fused im2col + K-slice pack.

#include "spe_kernel_ext.h"

#include <riscv_vector.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "spe_kernel_def.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

using mlir::speir::spekernel::spe_epilogue_params_t;
using mlir::speir::spekernel::spe_epilogue_type;

constexpr bool HasFlag(size_t mask, spe_epilogue_type flag) {
    return (mask & (size_t{ 1 } << static_cast<size_t>(flag))) != 0;
}

template <size_t mb, size_t nb, size_t kb>
inline void Mmt4dKChunkAccF32PermInner(const uint8_t *        lhs_ptr,
                                       std::array<int64_t, 2> lhs_stride,
                                       const uint8_t *        rhs_ptr,
                                       std::array<int64_t, 2> rhs_stride,
                                       uint8_t *              acc_ptr,
                                       std::array<int64_t, 2> acc_tile_stride,
                                       int64_t                m,
                                       int64_t                n,
                                       int64_t                kc,
                                       bool                   init_zero) {
    constexpr int64_t mb_i = static_cast<int64_t>(mb);
    constexpr int64_t nb_i = static_cast<int64_t>(nb);
    constexpr int64_t kb_i = static_cast<int64_t>(kb);

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
        const auto *  lhs_mc  = lhs_ptr + mc * lhs_stride[0];
        auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const int64_t valid_n  = std::min<int64_t>(n - ni, nb_i);
            const auto *  rhs_nc   = rhs_ptr + nc * rhs_stride[0];
            auto *        tile_acc = reinterpret_cast<float *>(acc_mc + nc * acc_tile_stride[1]);
            if (init_zero && valid_m < mb_i) {
                std::memset(tile_acc + valid_m * nb_i, 0, static_cast<size_t>((mb_i - valid_m) * nb_i) * sizeof(float));
            }
            for (int64_t col = 0; col < valid_n;) {
                const size_t vl = __riscv_vsetvl_e32m2(static_cast<size_t>(valid_n - col));
                vfloat32m2_t acc0 =
                    init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) : __riscv_vle32_v_f32m2(tile_acc + 0 * nb_i + col, vl);
                vfloat32m2_t acc1 = (valid_m > 1) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 1 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc2 = (valid_m > 2) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 2 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc3 = (valid_m > 3) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 3 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc4 = (valid_m > 4) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 4 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc5 = (valid_m > 5) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 5 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc6 = (valid_m > 6) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 6 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc7 = (valid_m > 7) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 7 * nb_i + col, vl)) :
                                                    acc0;

                if (valid_m == 8) {
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        const auto * a_blk = reinterpret_cast<const float *>(lhs_mc + ki * lhs_stride[1]);
                        const auto * b_blk = reinterpret_cast<const float *>(rhs_nc + ki * rhs_stride[1]) + col;
                        for (int64_t kk = 0; kk < kb_i; ++kk) {
                            const vfloat32m2_t b_vec = __riscv_vle32_v_f32m2(b_blk + kk * nb_i, vl);
                            acc0                     = __riscv_vfmacc_vf_f32m2(acc0, a_blk[0 * kb_i + kk], b_vec, vl);
                            acc1                     = __riscv_vfmacc_vf_f32m2(acc1, a_blk[1 * kb_i + kk], b_vec, vl);
                            acc2                     = __riscv_vfmacc_vf_f32m2(acc2, a_blk[2 * kb_i + kk], b_vec, vl);
                            acc3                     = __riscv_vfmacc_vf_f32m2(acc3, a_blk[3 * kb_i + kk], b_vec, vl);
                            acc4                     = __riscv_vfmacc_vf_f32m2(acc4, a_blk[4 * kb_i + kk], b_vec, vl);
                            acc5                     = __riscv_vfmacc_vf_f32m2(acc5, a_blk[5 * kb_i + kk], b_vec, vl);
                            acc6                     = __riscv_vfmacc_vf_f32m2(acc6, a_blk[6 * kb_i + kk], b_vec, vl);
                            acc7                     = __riscv_vfmacc_vf_f32m2(acc7, a_blk[7 * kb_i + kk], b_vec, vl);
                        }
                    }
                    __riscv_vse32_v_f32m2(tile_acc + 0 * nb_i + col, acc0, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 1 * nb_i + col, acc1, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 2 * nb_i + col, acc2, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 3 * nb_i + col, acc3, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 4 * nb_i + col, acc4, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 5 * nb_i + col, acc5, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 6 * nb_i + col, acc6, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 7 * nb_i + col, acc7, vl);
                } else {
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        const auto * a_blk = reinterpret_cast<const float *>(lhs_mc + ki * lhs_stride[1]);
                        const auto * b_blk = reinterpret_cast<const float *>(rhs_nc + ki * rhs_stride[1]) + col;
                        for (int64_t kk = 0; kk < kb_i; ++kk) {
                            const vfloat32m2_t b_vec = __riscv_vle32_v_f32m2(b_blk + kk * nb_i, vl);
                            acc0                     = __riscv_vfmacc_vf_f32m2(acc0, a_blk[0 * kb_i + kk], b_vec, vl);
                            if (valid_m > 1) {
                                acc1 = __riscv_vfmacc_vf_f32m2(acc1, a_blk[1 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 2) {
                                acc2 = __riscv_vfmacc_vf_f32m2(acc2, a_blk[2 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 3) {
                                acc3 = __riscv_vfmacc_vf_f32m2(acc3, a_blk[3 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 4) {
                                acc4 = __riscv_vfmacc_vf_f32m2(acc4, a_blk[4 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 5) {
                                acc5 = __riscv_vfmacc_vf_f32m2(acc5, a_blk[5 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 6) {
                                acc6 = __riscv_vfmacc_vf_f32m2(acc6, a_blk[6 * kb_i + kk], b_vec, vl);
                            }
                        }
                    }
                    __riscv_vse32_v_f32m2(tile_acc + 0 * nb_i + col, acc0, vl);
                    if (valid_m > 1) {
                        __riscv_vse32_v_f32m2(tile_acc + 1 * nb_i + col, acc1, vl);
                    }
                    if (valid_m > 2) {
                        __riscv_vse32_v_f32m2(tile_acc + 2 * nb_i + col, acc2, vl);
                    }
                    if (valid_m > 3) {
                        __riscv_vse32_v_f32m2(tile_acc + 3 * nb_i + col, acc3, vl);
                    }
                    if (valid_m > 4) {
                        __riscv_vse32_v_f32m2(tile_acc + 4 * nb_i + col, acc4, vl);
                    }
                    if (valid_m > 5) {
                        __riscv_vse32_v_f32m2(tile_acc + 5 * nb_i + col, acc5, vl);
                    }
                    if (valid_m > 6) {
                        __riscv_vse32_v_f32m2(tile_acc + 6 * nb_i + col, acc6, vl);
                    }
                }
                col += static_cast<int64_t>(vl);
            }
        }
    }
}

template <size_t mb, size_t nb, size_t kb>
inline void Mmt4dKChunkAccF16PermInner(const uint8_t *        lhs_ptr,
                                       std::array<int64_t, 2> lhs_stride,
                                       const uint8_t *        rhs_ptr,
                                       std::array<int64_t, 2> rhs_stride,
                                       uint8_t *              acc_ptr,
                                       std::array<int64_t, 2> acc_tile_stride,
                                       int64_t                m,
                                       int64_t                n,
                                       int64_t                kc,
                                       bool                   init_zero) {
    constexpr int64_t mb_i = static_cast<int64_t>(mb);
    constexpr int64_t nb_i = static_cast<int64_t>(nb);
    constexpr int64_t kb_i = static_cast<int64_t>(kb);

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
        const auto *  lhs_mc  = lhs_ptr + mc * lhs_stride[0];
        auto *        acc_mc  = acc_ptr + mc * acc_tile_stride[0];
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const int64_t valid_n  = std::min<int64_t>(n - ni, nb_i);
            const auto *  rhs_nc   = rhs_ptr + nc * rhs_stride[0];
            auto *        tile_acc = reinterpret_cast<float *>(acc_mc + nc * acc_tile_stride[1]);
            if (init_zero && valid_m < mb_i) {
                std::memset(tile_acc + valid_m * nb_i, 0, static_cast<size_t>((mb_i - valid_m) * nb_i) * sizeof(float));
            }
            for (int64_t col = 0; col < valid_n;) {
                const size_t vl = __riscv_vsetvl_e16m1(static_cast<size_t>(valid_n - col));
                vfloat32m2_t acc0 =
                    init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) : __riscv_vle32_v_f32m2(tile_acc + 0 * nb_i + col, vl);
                vfloat32m2_t acc1 = (valid_m > 1) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 1 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc2 = (valid_m > 2) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 2 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc3 = (valid_m > 3) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 3 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc4 = (valid_m > 4) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 4 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc5 = (valid_m > 5) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 5 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc6 = (valid_m > 6) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 6 * nb_i + col, vl)) :
                                                    acc0;
                vfloat32m2_t acc7 = (valid_m > 7) ? (init_zero ? __riscv_vfmv_v_f_f32m2(0.0f, vl) :
                                                                 __riscv_vle32_v_f32m2(tile_acc + 7 * nb_i + col, vl)) :
                                                    acc0;

                if (valid_m == 8) {
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        const auto * a_blk = reinterpret_cast<const _spe_fp16_ *>(lhs_mc + ki * lhs_stride[1]);
                        const auto * b_blk = reinterpret_cast<const _spe_fp16_ *>(rhs_nc + ki * rhs_stride[1]) + col;
                        for (int64_t kk = 0; kk < kb_i; ++kk) {
                            const vfloat16m1_t b_vec = __riscv_vle16_v_f16m1(b_blk + kk * nb_i, vl);
                            acc0                     = __riscv_vfwmacc_vf_f32m2(acc0, a_blk[0 * kb_i + kk], b_vec, vl);
                            acc1                     = __riscv_vfwmacc_vf_f32m2(acc1, a_blk[1 * kb_i + kk], b_vec, vl);
                            acc2                     = __riscv_vfwmacc_vf_f32m2(acc2, a_blk[2 * kb_i + kk], b_vec, vl);
                            acc3                     = __riscv_vfwmacc_vf_f32m2(acc3, a_blk[3 * kb_i + kk], b_vec, vl);
                            acc4                     = __riscv_vfwmacc_vf_f32m2(acc4, a_blk[4 * kb_i + kk], b_vec, vl);
                            acc5                     = __riscv_vfwmacc_vf_f32m2(acc5, a_blk[5 * kb_i + kk], b_vec, vl);
                            acc6                     = __riscv_vfwmacc_vf_f32m2(acc6, a_blk[6 * kb_i + kk], b_vec, vl);
                            acc7                     = __riscv_vfwmacc_vf_f32m2(acc7, a_blk[7 * kb_i + kk], b_vec, vl);
                        }
                    }
                    __riscv_vse32_v_f32m2(tile_acc + 0 * nb_i + col, acc0, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 1 * nb_i + col, acc1, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 2 * nb_i + col, acc2, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 3 * nb_i + col, acc3, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 4 * nb_i + col, acc4, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 5 * nb_i + col, acc5, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 6 * nb_i + col, acc6, vl);
                    __riscv_vse32_v_f32m2(tile_acc + 7 * nb_i + col, acc7, vl);
                } else {
                    for (int64_t ki = 0; ki < kc; ++ki) {
                        const auto * a_blk = reinterpret_cast<const _spe_fp16_ *>(lhs_mc + ki * lhs_stride[1]);
                        const auto * b_blk = reinterpret_cast<const _spe_fp16_ *>(rhs_nc + ki * rhs_stride[1]) + col;
                        for (int64_t kk = 0; kk < kb_i; ++kk) {
                            const vfloat16m1_t b_vec = __riscv_vle16_v_f16m1(b_blk + kk * nb_i, vl);
                            acc0                     = __riscv_vfwmacc_vf_f32m2(acc0, a_blk[0 * kb_i + kk], b_vec, vl);
                            if (valid_m > 1) {
                                acc1 = __riscv_vfwmacc_vf_f32m2(acc1, a_blk[1 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 2) {
                                acc2 = __riscv_vfwmacc_vf_f32m2(acc2, a_blk[2 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 3) {
                                acc3 = __riscv_vfwmacc_vf_f32m2(acc3, a_blk[3 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 4) {
                                acc4 = __riscv_vfwmacc_vf_f32m2(acc4, a_blk[4 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 5) {
                                acc5 = __riscv_vfwmacc_vf_f32m2(acc5, a_blk[5 * kb_i + kk], b_vec, vl);
                            }
                            if (valid_m > 6) {
                                acc6 = __riscv_vfwmacc_vf_f32m2(acc6, a_blk[6 * kb_i + kk], b_vec, vl);
                            }
                        }
                    }
                    __riscv_vse32_v_f32m2(tile_acc + 0 * nb_i + col, acc0, vl);
                    if (valid_m > 1) {
                        __riscv_vse32_v_f32m2(tile_acc + 1 * nb_i + col, acc1, vl);
                    }
                    if (valid_m > 2) {
                        __riscv_vse32_v_f32m2(tile_acc + 2 * nb_i + col, acc2, vl);
                    }
                    if (valid_m > 3) {
                        __riscv_vse32_v_f32m2(tile_acc + 3 * nb_i + col, acc3, vl);
                    }
                    if (valid_m > 4) {
                        __riscv_vse32_v_f32m2(tile_acc + 4 * nb_i + col, acc4, vl);
                    }
                    if (valid_m > 5) {
                        __riscv_vse32_v_f32m2(tile_acc + 5 * nb_i + col, acc5, vl);
                    }
                    if (valid_m > 6) {
                        __riscv_vse32_v_f32m2(tile_acc + 6 * nb_i + col, acc6, vl);
                    }
                }
                col += static_cast<int64_t>(vl);
            }
        }
    }
}

template <typename RawElem> inline void CopyVec(const RawElem * src, RawElem * dst, int64_t count);

template <> inline void CopyVec<uint32_t>(const uint32_t * src, uint32_t * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(count));
        __riscv_vse32_v_u32m4(dst, __riscv_vle32_v_u32m4(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void CopyVec<uint16_t>(const uint16_t * src, uint16_t * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e16m4(static_cast<size_t>(count));
        __riscv_vse16_v_u16m4(dst, __riscv_vle16_v_u16m4(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void CopyVec<uint8_t>(const uint8_t * src, uint8_t * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e8m4(static_cast<size_t>(count));
        __riscv_vse8_v_u8m4(dst, __riscv_vle8_v_u8m4(src, vl), vl);
        src += vl;
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <typename RawElem> inline void FillVec(RawElem * dst, int64_t count, RawElem val);

template <> inline void FillVec<uint32_t>(uint32_t * dst, int64_t count, uint32_t val) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(count));
        __riscv_vse32_v_u32m4(dst, __riscv_vmv_v_x_u32m4(val, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void FillVec<uint16_t>(uint16_t * dst, int64_t count, uint16_t val) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e16m4(static_cast<size_t>(count));
        __riscv_vse16_v_u16m4(dst, __riscv_vmv_v_x_u16m4(val, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

template <> inline void FillVec<uint8_t>(uint8_t * dst, int64_t count, uint8_t val) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e8m4(static_cast<size_t>(count));
        __riscv_vse8_v_u8m4(dst, __riscv_vmv_v_x_u8m4(val, vl), vl);
        dst += vl;
        count -= static_cast<int64_t>(vl);
    }
}

}  // namespace

template <typename lhs_type, typename rhs_type, typename acc_type>
void spe_mmt4d_kchunk_acc(lhs_type               lhs,
                          std::array<int64_t, 2> lhs_stride,
                          rhs_type               rhs,
                          std::array<int64_t, 2> rhs_stride,
                          acc_type               acc,
                          std::array<int64_t, 2> acc_tile_stride,
                          int64_t                m,
                          int64_t                n,
                          int64_t                kc,
                          bool                   init_zero) {
    using T                   = typename lhs_type::raw_elem_t;
    constexpr size_t mb       = lhs_type::logical_tile_r;
    constexpr size_t nb       = rhs_type::logical_tile_r;
    constexpr size_t kb       = lhs_type::logical_tile_c;
    constexpr bool   perm_rhs = spekernel::is_col_major_tile<rhs_type>;
    static_assert(perm_rhs, "RVV spe_mmt4d_kchunk_acc expects transposed Tile2D_T RHS");
    static_assert(spekernel::is_row_major_tile<acc_type> && std::is_same_v<typename acc_type::raw_elem_t, float>,
                  "RVV spe_mmt4d_kchunk_acc outputs row-major FP32 tiles");

    if (m <= 0 || n <= 0 || kc <= 0) {
        return;
    }
    const auto * lhs_ptr = reinterpret_cast<const uint8_t *>(lhs.data());
    const auto * rhs_ptr = reinterpret_cast<const uint8_t *>(rhs.data());
    auto *       acc_ptr = reinterpret_cast<uint8_t *>(acc.data());

    if constexpr (std::is_same_v<T, float>) {
        Mmt4dKChunkAccF32PermInner<mb, nb, kb>(lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, acc_ptr, acc_tile_stride, m, n,
                                               kc, init_zero);
    } else {
        static_assert(std::is_same_v<T, _spe_fp16_>);
        Mmt4dKChunkAccF16PermInner<mb, nb, kb>(lhs_ptr, lhs_stride, rhs_ptr, rhs_stride, acc_ptr, acc_tile_stride, m, n,
                                               kc, init_zero);
    }
}

template <typename acc_type, typename out_type, size_t epilogue_type>
void spe_dense_epilogue_finalize(acc_type                               acc_base,
                                 std::array<int64_t, 2>                 acc_tile_stride,
                                 int64_t                                split_stride,
                                 int64_t                                split_count,
                                 spekernel::spe_mmt4d_input_t<out_type> out_rhs,
                                 std::array<int64_t, 2>                 out_rhs_stride,
                                 out_type                               out,
                                 std::array<int64_t, 2>                 out_stride,
                                 int64_t                                m,
                                 int64_t                                n,
                                 int64_t                                m_start,
                                 int64_t                                n_start,
                                 const void *                           epilogue) {
    using OutT                  = typename out_type::raw_elem_t;
    constexpr int64_t mb_i      = static_cast<int64_t>(acc_type::tile_r);
    constexpr int64_t nb_i      = static_cast<int64_t>(acc_type::tile_c);
    constexpr bool    has_bias  = HasFlag(epilogue_type, spe_epilogue_type::ADD_BIAS);
    constexpr bool    has_clip  = HasFlag(epilogue_type, spe_epilogue_type::MinMaxClip);
    constexpr bool    allow_rhs = (epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
    static_assert(std::is_same_v<typename acc_type::raw_elem_t, float> && spekernel::is_row_major_tile<acc_type>,
                  "RVV finalize expects row-major FP32 Tile2D accumulator");
    static_assert(std::is_same_v<OutT, float> || std::is_same_v<OutT, _spe_fp16_>,
                  "RVV finalize supports FP32 and FP16 outputs");
    static_assert(epilogue_type == EPILOGUE_TYPE_NONE || epilogue_type == EPILOGUE_TYPE_ADD_BIAS ||
                      epilogue_type == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP,
                  "RVV finalize supports NONE, ADD_BIAS, and ADD_BIAS_MINMAXCLIP");
    if constexpr (!allow_rhs) {
        (void) out_rhs;
        (void) out_rhs_stride;
    }
    (void) m_start;

    if (m <= 0 || n <= 0 || split_count <= 0) {
        return;
    }

    const auto *  ep          = static_cast<const spe_epilogue_params_t<float> *>(epilogue);
    const int64_t nci         = n_start / nb_i;
    const int64_t bias_stride = (ep && ep->parameters.AddBias.bias) ? ep->parameters.AddBias.bias_stride_0 : 0;
    const auto *  bias_base   = (ep && ep->parameters.AddBias.bias) ?
                                    reinterpret_cast<const uint8_t *>(ep->parameters.AddBias.bias) + nci * bias_stride :
                                    nullptr;
    const float   min_f       = ep ? ep->parameters.MinMaxClip.f_min_value : -std::numeric_limits<float>::infinity();
    const float   max_f       = ep ? ep->parameters.MinMaxClip.f_max_value : std::numeric_limits<float>::infinity();

    const auto * acc_root = reinterpret_cast<const uint8_t *>(acc_base.data());
    auto *       out_root = reinterpret_cast<uint8_t *>(out.data());
    const auto * rhs_root = (allow_rhs && out_rhs.data()) ? reinterpret_cast<const uint8_t *>(out_rhs.data()) : nullptr;

    for (int64_t mi = 0, mc = 0; mi < m; mi += mb_i, ++mc) {
        const int64_t valid_m = std::min<int64_t>(m - mi, mb_i);
        auto *        out_mc  = out_root + mc * out_stride[0];
        const auto *  rhs_mc  = rhs_root ? (rhs_root + mc * out_rhs_stride[0]) : nullptr;
        for (int64_t ni = 0, nc = 0; ni < n; ni += nb_i, ++nc) {
            const int64_t valid_n  = std::min<int64_t>(n - ni, nb_i);
            const int64_t tile_off = mc * acc_tile_stride[0] + nc * acc_tile_stride[1];
            const auto * bias_ptr = bias_base ? reinterpret_cast<const float *>(bias_base + nc * bias_stride) : nullptr;
            for (int64_t r = 0; r < valid_m; ++r) {
                auto * out_row =
                    reinterpret_cast<OutT *>(out_mc + r * out_stride[1] + ni * static_cast<int64_t>(sizeof(OutT)));
                const auto * rhs_row = rhs_mc ?
                                           reinterpret_cast<const OutT *>(rhs_mc + r * out_rhs_stride[1] +
                                                                          ni * static_cast<int64_t>(sizeof(OutT))) :
                                           nullptr;
                for (int64_t col = 0; col < valid_n;) {
                    const size_t vl  = __riscv_vsetvl_e32m2(static_cast<size_t>(valid_n - col));
                    const auto * t0  = reinterpret_cast<const float *>(acc_root + tile_off);
                    vfloat32m2_t sum = __riscv_vle32_v_f32m2(t0 + r * nb_i + col, vl);
                    for (int64_t s = 1; s < split_count; ++s) {
                        const auto * ts = reinterpret_cast<const float *>(acc_root + s * split_stride + tile_off);
                        sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vle32_v_f32m2(ts + r * nb_i + col, vl), vl);
                    }
                    if constexpr (has_bias) {
                        if (bias_ptr) {
                            sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vle32_v_f32m2(bias_ptr + col, vl), vl);
                        }
                    }
                    if constexpr (std::is_same_v<OutT, _spe_fp16_>) {
                        vfloat16m1_t h = __riscv_vfncvt_f_f_w_f16m1(sum, vl);
                        if constexpr (has_clip) {
                            h = __riscv_vfmin_vf_f16m1(__riscv_vfmax_vf_f16m1(h, static_cast<_spe_fp16_>(min_f), vl),
                                                       static_cast<_spe_fp16_>(max_f), vl);
                        }
                        if (rhs_row) {
                            h = __riscv_vfadd_vv_f16m1(h, __riscv_vle16_v_f16m1(rhs_row + col, vl), vl);
                        }
                        __riscv_vse16_v_f16m1(out_row + col, h, vl);
                    } else {
                        if constexpr (has_clip) {
                            sum = __riscv_vfmin_vf_f32m2(__riscv_vfmax_vf_f32m2(sum, min_f, vl), max_f, vl);
                        }
                        if (rhs_row) {
                            sum = __riscv_vfadd_vv_f32m2(sum, __riscv_vle32_v_f32m2(rhs_row + col, vl), vl);
                        }
                        __riscv_vse32_v_f32m2(out_row + col, sum, vl);
                    }
                    col += static_cast<int64_t>(vl);
                }
            }
        }
    }
}

template <typename in_type, typename out_type>
auto spe_im2col_pack_kslice_2d(in_type                data_im,
                               std::array<int64_t, 2> i_stride_bytes,
                               out_type               packed_a,
                               std::array<int64_t, 2> packed_a_stride,
                               std::array<int64_t, 2> i_size,
                               std::array<int64_t, 2> o_size,
                               int64_t                m_start,
                               int64_t                m_count,
                               int64_t                kh,
                               int64_t                kw,
                               int64_t                sh,
                               int64_t                sw,
                               int64_t                dh,
                               int64_t                dw,
                               int64_t                pad_t,
                               int64_t                pad_l,
                               int64_t                icg,
                               int64_t                k_begin,
                               int64_t                k_count,
                               const void * pad) -> std::enable_if_t<spekernel::is_pack_storage<in_type, out_type>> {
    constexpr size_t elem_bytes = sizeof(typename in_type::raw_elem_t);
    using RawElem =
        std::conditional_t<elem_bytes == 1, uint8_t, std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>>;
    constexpr int64_t mb_i     = static_cast<int64_t>(out_type::tile_r);
    constexpr int64_t kb_i     = static_cast<int64_t>(out_type::tile_c);
    constexpr int64_t kb_bytes = kb_i * static_cast<int64_t>(elem_bytes);

    const int64_t ow = o_size[1];
    if (m_count <= 0 || k_count <= 0 || ow <= 0 || icg <= 0 || kw <= 0) {
        return;
    }

    RawElem pad_val = 0;
    if (pad) {
        std::memcpy(&pad_val, pad, elem_bytes);
    }
    uint64_t pad64 = 0;
    if constexpr (elem_bytes == 1) {
        pad64 = static_cast<uint64_t>(pad_val) * 0x0101010101010101ULL;
    } else if constexpr (elem_bytes == 2) {
        pad64 = static_cast<uint64_t>(pad_val) * 0x0001000100010001ULL;
    } else {
        static_assert(elem_bytes == 4);
        pad64 = (static_cast<uint64_t>(pad_val) << 32) | static_cast<uint64_t>(pad_val);
    }

    const int64_t ih                    = i_size[0];
    const int64_t iw                    = i_size[1];
    const int64_t ih_stride             = i_stride_bytes[0];
    const int64_t iw_stride             = i_stride_bytes[1];
    const int64_t packed_a_row_stride   = packed_a_stride[0];
    const int64_t packed_a_block_stride = packed_a_stride[1];
    const int64_t kc_chunk              = (k_count + kb_i - 1) / kb_i;
    const int64_t mc_count              = (m_count + mb_i - 1) / mb_i;
    const bool    empty_in              = !data_im.data() || ih <= 0 || iw <= 0;
    const auto *  im_bytes              = reinterpret_cast<const uint8_t *>(data_im.data());
    auto *        dst_root              = reinterpret_cast<uint8_t *>(packed_a.data());

    auto scatter_blocks = [&](const uint8_t * src_row, uint8_t * dst_row, int64_t n_blks) {
        const bool aligned8 = ((reinterpret_cast<uintptr_t>(src_row) & 7U) == 0) &&
                              ((reinterpret_cast<uintptr_t>(dst_row) & 7U) == 0) && ((packed_a_block_stride & 7) == 0);
        if constexpr (kb_bytes == 16) {
            if (aligned8) {
                const auto * s64 = reinterpret_cast<const uint64_t *>(src_row);
                for (int64_t b = 0; b < n_blks;) {
                    const size_t        vl = __riscv_vsetvl_e64m4(static_cast<size_t>(n_blks - b));
                    const vuint64m4x2_t v  = __riscv_vlseg2e64_v_u64m4x2(s64 + b * 2, vl);
                    __riscv_vssseg2e64_v_u64m4x2(reinterpret_cast<uint64_t *>(dst_row + b * packed_a_block_stride),
                                                 static_cast<ptrdiff_t>(packed_a_block_stride), v, vl);
                    b += static_cast<int64_t>(vl);
                }
                return;
            }
        } else if constexpr (kb_bytes == 32) {
            if (aligned8) {
                const auto * s64 = reinterpret_cast<const uint64_t *>(src_row);
                for (int64_t b = 0; b < n_blks;) {
                    const size_t        vl = __riscv_vsetvl_e64m2(static_cast<size_t>(n_blks - b));
                    const vuint64m2x4_t v  = __riscv_vlseg4e64_v_u64m2x4(s64 + b * 4, vl);
                    __riscv_vssseg4e64_v_u64m2x4(reinterpret_cast<uint64_t *>(dst_row + b * packed_a_block_stride),
                                                 static_cast<ptrdiff_t>(packed_a_block_stride), v, vl);
                    b += static_cast<int64_t>(vl);
                }
                return;
            }
        } else if constexpr (kb_bytes == 8) {
            if (aligned8) {
                const auto * s64 = reinterpret_cast<const uint64_t *>(src_row);
                for (int64_t b = 0; b < n_blks;) {
                    const size_t      vl = __riscv_vsetvl_e64m8(static_cast<size_t>(n_blks - b));
                    const vuint64m8_t v  = __riscv_vle64_v_u64m8(s64 + b, vl);
                    __riscv_vsse64_v_u64m8(reinterpret_cast<uint64_t *>(dst_row + b * packed_a_block_stride),
                                           static_cast<ptrdiff_t>(packed_a_block_stride), v, vl);
                    b += static_cast<int64_t>(vl);
                }
                return;
            }
        }
        const auto * s_t = reinterpret_cast<const RawElem *>(src_row);
        for (int64_t b = 0; b < n_blks; ++b) {
            CopyVec<RawElem>(s_t + b * kb_i, reinterpret_cast<RawElem *>(dst_row + b * packed_a_block_stride), kb_i);
        }
    };

    auto scatter_pad = [&](uint8_t * dst_row, int64_t n_blks) {
        const bool aligned8 = ((reinterpret_cast<uintptr_t>(dst_row) & 7U) == 0) && ((packed_a_block_stride & 7) == 0);
        if constexpr (kb_bytes == 16) {
            if (aligned8) {
                for (int64_t b = 0; b < n_blks;) {
                    const size_t        vl = __riscv_vsetvl_e64m4(static_cast<size_t>(n_blks - b));
                    const vuint64m4_t   p  = __riscv_vmv_v_x_u64m4(pad64, vl);
                    const vuint64m4x2_t v  = __riscv_vcreate_v_u64m4x2(p, p);
                    __riscv_vssseg2e64_v_u64m4x2(reinterpret_cast<uint64_t *>(dst_row + b * packed_a_block_stride),
                                                 static_cast<ptrdiff_t>(packed_a_block_stride), v, vl);
                    b += static_cast<int64_t>(vl);
                }
                return;
            }
        } else if constexpr (kb_bytes == 32) {
            if (aligned8) {
                for (int64_t b = 0; b < n_blks;) {
                    const size_t        vl = __riscv_vsetvl_e64m2(static_cast<size_t>(n_blks - b));
                    const vuint64m2_t   p  = __riscv_vmv_v_x_u64m2(pad64, vl);
                    const vuint64m2x4_t v  = __riscv_vcreate_v_u64m2x4(p, p, p, p);
                    __riscv_vssseg4e64_v_u64m2x4(reinterpret_cast<uint64_t *>(dst_row + b * packed_a_block_stride),
                                                 static_cast<ptrdiff_t>(packed_a_block_stride), v, vl);
                    b += static_cast<int64_t>(vl);
                }
                return;
            }
        } else if constexpr (kb_bytes == 8) {
            if (aligned8) {
                for (int64_t b = 0; b < n_blks;) {
                    const size_t      vl = __riscv_vsetvl_e64m8(static_cast<size_t>(n_blks - b));
                    const vuint64m8_t p  = __riscv_vmv_v_x_u64m8(pad64, vl);
                    __riscv_vsse64_v_u64m8(reinterpret_cast<uint64_t *>(dst_row + b * packed_a_block_stride),
                                           static_cast<ptrdiff_t>(packed_a_block_stride), p, vl);
                    b += static_cast<int64_t>(vl);
                }
                return;
            }
        }
        for (int64_t b = 0; b < n_blks; ++b) {
            FillVec<RawElem>(reinterpret_cast<RawElem *>(dst_row + b * packed_a_block_stride), kb_i, pad_val);
        }
    };

    for (int64_t mc = 0; mc < mc_count; ++mc) {
        const int64_t row_base   = mc * mb_i;
        const int64_t panel_rows = std::min<int64_t>(mb_i, m_count - row_base);
        const int64_t pos0       = m_start + row_base;
        const int64_t oh_start   = pos0 / ow;
        const int64_t ow_start   = pos0 % ow;
        auto *        dst_mc     = dst_root + mc * packed_a_row_stride;

        for (int64_t ki = 0; ki < kc_chunk;) {
            const int64_t k_off     = ki * kb_i;
            const int64_t k_valid   = std::min<int64_t>(kb_i, k_count - k_off);
            const int64_t k_abs     = k_begin + k_off;
            const int64_t tap0      = k_abs / icg;
            const int64_t c0        = k_abs % icg;
            const bool    single_kb = !empty_in && k_valid == kb_i && (c0 + kb_i <= icg);

            if (single_kb) {
                const int64_t n_blks   = std::min<int64_t>(icg - c0, k_count - k_off) / kb_i;
                const int64_t khi      = tap0 / kw;
                const int64_t kwi      = tap0 % kw;
                const int64_t dh_kh    = khi * dh - pad_t;
                const int64_t dw_kw    = kwi * dw - pad_l;
                const int64_t c_off    = c0 * static_cast<int64_t>(elem_bytes);
                auto *        dst_base = dst_mc + ki * packed_a_block_stride;

                int64_t oh_r = oh_start;
                int64_t ow_r = ow_start;
                for (int64_t r = 0; r < panel_rows; ++r) {
                    const int64_t ih_i    = oh_r * sh + dh_kh;
                    const int64_t iw_i    = ow_r * sw + dw_kw;
                    uint8_t *     dst_row = dst_base + r * kb_bytes;
                    if (khi < kh && ih_i >= 0 && ih_i < ih && iw_i >= 0 && iw_i < iw) {
                        scatter_blocks(im_bytes + ih_i * ih_stride + iw_i * iw_stride + c_off, dst_row, n_blks);
                    } else {
                        scatter_pad(dst_row, n_blks);
                    }
                    if (++ow_r == ow) {
                        ow_r = 0;
                        ++oh_r;
                    }
                }
                if (panel_rows < mb_i) {
                    for (int64_t b = 0; b < n_blks; ++b) {
                        auto * dst_blk = reinterpret_cast<RawElem *>(dst_base + b * packed_a_block_stride);
                        FillVec<RawElem>(dst_blk + panel_rows * kb_i, (mb_i - panel_rows) * kb_i, pad_val);
                    }
                }
                ki += n_blks;
            } else {
                auto *  dst_blk = reinterpret_cast<RawElem *>(dst_mc + ki * packed_a_block_stride);
                int64_t oh_r    = oh_start;
                int64_t ow_r    = ow_start;
                for (int64_t r = 0; r < panel_rows; ++r) {
                    const int64_t base_ih = oh_r * sh - pad_t;
                    const int64_t base_iw = ow_r * sw - pad_l;
                    RawElem *     out     = dst_blk + r * kb_i;
                    int64_t       kk_done = 0;
                    if (!empty_in) {
                        while (kk_done < k_valid) {
                            const int64_t k_cur = k_abs + kk_done;
                            const int64_t tap   = k_cur / icg;
                            const int64_t c     = k_cur % icg;
                            const int64_t run   = std::min<int64_t>(k_valid - kk_done, icg - c);
                            const int64_t khi   = tap / kw;
                            const int64_t kwi   = tap % kw;
                            const int64_t ih_i  = base_ih + khi * dh;
                            const int64_t iw_i  = base_iw + kwi * dw;
                            if (khi < kh && ih_i >= 0 && ih_i < ih && iw_i >= 0 && iw_i < iw) {
                                CopyVec<RawElem>(
                                    reinterpret_cast<const RawElem *>(im_bytes + ih_i * ih_stride + iw_i * iw_stride +
                                                                      c * static_cast<int64_t>(elem_bytes)),
                                    out + kk_done, run);
                            } else {
                                FillVec<RawElem>(out + kk_done, run, pad_val);
                            }
                            kk_done += run;
                        }
                    }
                    if (kk_done < kb_i) {
                        FillVec<RawElem>(out + kk_done, kb_i - kk_done, pad_val);
                    }
                    if (++ow_r == ow) {
                        ow_r = 0;
                        ++oh_r;
                    }
                }
                if (panel_rows < mb_i) {
                    FillVec<RawElem>(dst_blk + panel_rows * kb_i, (mb_i - panel_rows) * kb_i, pad_val);
                }
                ++ki;
            }
        }
    }
}

#define INSTANTIATE_RVV_MMT4D_KCHUNK(T, MB, NB, KB)                                                                  \
    template void spe_mmt4d_kchunk_acc<ConstPackedPtr<T, Tile2D<MB, KB>>, ConstPackedPtr<T, Tile2D_T<NB, KB>>,       \
                                       PackedPtr<float, Tile2D<MB, NB>>>(                                            \
        ConstPackedPtr<T, Tile2D<MB, KB>>, std::array<int64_t, 2>, ConstPackedPtr<T, Tile2D_T<NB, KB>>,              \
        std::array<int64_t, 2>, PackedPtr<float, Tile2D<MB, NB>>, std::array<int64_t, 2>, int64_t, int64_t, int64_t, \
        bool);

INSTANTIATE_RVV_MMT4D_KCHUNK(float, 4, 16, 8)
INSTANTIATE_RVV_MMT4D_KCHUNK(float, 8, 16, 8)
INSTANTIATE_RVV_MMT4D_KCHUNK(float, 8, 32, 8)
INSTANTIATE_RVV_MMT4D_KCHUNK(_spe_fp16_, 4, 16, 8)
INSTANTIATE_RVV_MMT4D_KCHUNK(_spe_fp16_, 8, 16, 8)
#undef INSTANTIATE_RVV_MMT4D_KCHUNK

#define INSTANTIATE_RVV_FINALIZE(OUT_T, MB, NB, EP)                                                         \
    template void                                                                                           \
    spe_dense_epilogue_finalize<ConstPackedPtr<float, Tile2D<MB, NB>>, PackedPtr<OUT_T, Tile2D<1, 1>>, EP>( \
        ConstPackedPtr<float, Tile2D<MB, NB>>, std::array<int64_t, 2>, int64_t, int64_t,                    \
        ConstPackedPtr<OUT_T, Tile2D<1, 1>>, std::array<int64_t, 2>, PackedPtr<OUT_T, Tile2D<1, 1>>,        \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, const void *);

#define INSTANTIATE_RVV_FLOAT_FINALIZES(OUT_T, MB, NB)              \
    INSTANTIATE_RVV_FINALIZE(OUT_T, MB, NB, EPILOGUE_TYPE_NONE)     \
    INSTANTIATE_RVV_FINALIZE(OUT_T, MB, NB, EPILOGUE_TYPE_ADD_BIAS) \
    INSTANTIATE_RVV_FINALIZE(OUT_T, MB, NB, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)

INSTANTIATE_RVV_FLOAT_FINALIZES(float, 4, 16)
INSTANTIATE_RVV_FLOAT_FINALIZES(float, 8, 16)
INSTANTIATE_RVV_FLOAT_FINALIZES(float, 8, 32)
INSTANTIATE_RVV_FLOAT_FINALIZES(_spe_fp16_, 4, 16)
INSTANTIATE_RVV_FLOAT_FINALIZES(_spe_fp16_, 8, 16)
#undef INSTANTIATE_RVV_FLOAT_FINALIZES
#undef INSTANTIATE_RVV_FINALIZE

#define INSTANTIATE_RVV_IM2COL_PACK_KSLICE(BYTES, MB, KB)                                                        \
    template void spe_im2col_pack_kslice_2d<ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>,          \
                                            PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>>(            \
        ConstPackedPtr<std::array<std::byte, BYTES>, Tile2D<1, 1>>, std::array<int64_t, 2>,                      \
        PackedPtr<std::array<std::byte, BYTES>, Tile2D<MB, KB>>, std::array<int64_t, 2>, std::array<int64_t, 2>, \
        std::array<int64_t, 2>, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t, int64_t, int64_t, int64_t, const void *);

INSTANTIATE_RVV_IM2COL_PACK_KSLICE(4, 4, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(4, 8, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(4, 16, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(2, 4, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(2, 8, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(2, 16, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(1, 8, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(1, 16, 8)
INSTANTIATE_RVV_IM2COL_PACK_KSLICE(1, 16, 16)
#undef INSTANTIATE_RVV_IM2COL_PACK_KSLICE

}  // namespace mlir::speir::spekernel_ext::rvv
