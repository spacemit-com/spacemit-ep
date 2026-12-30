// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_def.h"
#include "spe_kernel_ext.h"
#include "spert.hpp"
#include "spert_arch_info.h"
#if defined(__riscv)
#include "core/core.h"
#endif

namespace {

using cinn::backends::kSpeKernelIme2;
using cinn::backends::kSpeKernelRvv;
using cinn::backends::SelectSpeFlashAccFinalizeF16Ns;
using cinn::backends::SelectSpeFlashAccRescaleF32Ns;
using cinn::backends::SelectSpeFlashOnlineSoftmaxF16Ns;
using cinn::backends::SelectSpeFlashPackVF16Ns;
using cinn::backends::SelectSpeFlashPvAccNs;
using cinn::backends::SpeKernelArch;
using cinn::backends::SpeKernelScope;
using cinn::backends::SpeKernelTarget;

using mlir::speir::C;
using mlir::speir::ColMajor;
using mlir::speir::ConstPackedPtr;
using mlir::speir::PackedPtr;
using mlir::speir::R;
using mlir::speir::Tile2D;
using mlir::speir::Tile2D_T;
using mlir::speir::TileLayout;
using mlir::speir::spekernel::spe_epilogue_params_t;

using Ime2AccTile   = TileLayout<R<2>, C<4>, R<8>, C<8>>;
using ScalarAccTile = Tile2D<16, 32>;

using namespace mlir::speir::spekernel_ext;

uint64_t MakeArch(bool has_rvv, uint8_t ime_bits, uint8_t vector_info) {
    SpineArchInfoDef info{};
    info.fields.core_ext_info.fields.rvv = has_rvv ? 1U : 0U;
    info.fields.core_ext_info.fields.ime = ime_bits;
    info.fields.vector_info              = vector_info;
    return info.value;
}

template <typename T>
void PackMatrixA(const std::vector<T> & src, int64_t m, int64_t k, int64_t mb, int64_t kb, std::vector<T> & dst) {
    const int64_t mc = (m + mb - 1) / mb;
    const int64_t kc = (k + kb - 1) / kb;
    dst.assign(static_cast<size_t>(mc * kc * mb * kb), T{ 0 });
    for (int64_t mci = 0; mci < mc; ++mci) {
        for (int64_t kci = 0; kci < kc; ++kci) {
            for (int64_t mr = 0; mr < mb; ++mr) {
                const int64_t row = mci * mb + mr;
                if (row >= m) {
                    continue;
                }
                for (int64_t kr = 0; kr < kb; ++kr) {
                    const int64_t col = kci * kb + kr;
                    if (col >= k) {
                        continue;
                    }
                    dst[static_cast<size_t>(((mci * kc + kci) * mb + mr) * kb + kr)] =
                        src[static_cast<size_t>(row * k + col)];
                }
            }
        }
    }
}

template <typename T>
void PackMatrixB(const std::vector<T> & src_nk, int64_t n, int64_t k, int64_t nb, int64_t kb, std::vector<T> & dst) {
    const int64_t nc = (n + nb - 1) / nb;
    const int64_t kc = (k + kb - 1) / kb;
    dst.assign(static_cast<size_t>(nc * kc * nb * kb), T{ 0 });
    for (int64_t nci = 0; nci < nc; ++nci) {
        for (int64_t kci = 0; kci < kc; ++kci) {
            for (int64_t nr = 0; nr < nb; ++nr) {
                const int64_t row = nci * nb + nr;
                if (row >= n) {
                    continue;
                }
                for (int64_t kr = 0; kr < kb; ++kr) {
                    const int64_t col = kci * kb + kr;
                    if (col >= k) {
                        continue;
                    }
                    dst[static_cast<size_t>(((nci * kc + kci) * nb + nr) * kb + kr)] =
                        src_nk[static_cast<size_t>(row * k + col)];
                }
            }
        }
    }
}

TEST(SpeFlashAttentionTest, ArtifactSelectorsAndGettersMatchCapabilities) {
    const SpeKernelTarget scalar_t{ 0, 0 };
    const SpeKernelTarget rvv32_t{ MakeArch(true, 0, 32), kSpeKernelRvv };
    const SpeKernelTarget ime2_t{ MakeArch(true, 2, 128), kSpeKernelRvv | kSpeKernelIme2 };

    const auto ime2_acc   = std::type_index(typeid(ConstPackedPtr<float, Ime2AccTile>));
    const auto scalar_acc = std::type_index(typeid(ConstPackedPtr<float, ScalarAccTile>));
    const auto bad_acc    = std::type_index(typeid(ConstPackedPtr<float, Tile2D<8, 16>>));

    EXPECT_EQ(SelectSpeFlashOnlineSoftmaxF16Ns(scalar_t).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashOnlineSoftmaxF16Ns(rvv32_t).arch, SpeKernelArch::kRvv);
    EXPECT_EQ(SelectSpeFlashOnlineSoftmaxF16Ns(ime2_t).arch, SpeKernelArch::kRvv);
    EXPECT_EQ(SelectSpeFlashOnlineSoftmaxF16Ns(ime2_t).scope, SpeKernelScope::kSpeKernelExt);

    EXPECT_EQ(SelectSpeFlashAccRescaleF32Ns(scalar_t, ime2_acc).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashAccRescaleF32Ns(scalar_t, scalar_acc).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashAccRescaleF32Ns(rvv32_t, ime2_acc).arch, SpeKernelArch::kRvv);
    EXPECT_EQ(SelectSpeFlashAccRescaleF32Ns(ime2_t, ime2_acc).arch, SpeKernelArch::kRvv);
    EXPECT_THROW(SelectSpeFlashAccRescaleF32Ns(ime2_t, bad_acc), std::invalid_argument);

    EXPECT_EQ(SelectSpeFlashAccFinalizeF16Ns(scalar_t, ime2_acc).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashAccFinalizeF16Ns(scalar_t, scalar_acc).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashAccFinalizeF16Ns(rvv32_t, ime2_acc).arch, SpeKernelArch::kRvv);
    EXPECT_EQ(SelectSpeFlashAccFinalizeF16Ns(ime2_t, ime2_acc).arch, SpeKernelArch::kIme2);
    EXPECT_THROW(SelectSpeFlashAccFinalizeF16Ns(ime2_t, bad_acc), std::invalid_argument);

    EXPECT_EQ(SelectSpeFlashPackVF16Ns(scalar_t).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashPackVF16Ns(rvv32_t).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashPackVF16Ns(ime2_t).arch, SpeKernelArch::kIme2);
    EXPECT_EQ(SelectSpeFlashPackVF16Ns(ime2_t).scope, SpeKernelScope::kSpeKernelExt);

    EXPECT_EQ(SelectSpeFlashPvAccNs(scalar_t, ime2_acc).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashPvAccNs(scalar_t, scalar_acc).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashPvAccNs(rvv32_t, ime2_acc).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeFlashPvAccNs(ime2_t, ime2_acc).arch, SpeKernelArch::kIme2);
    EXPECT_EQ(SelectSpeFlashPvAccNs(ime2_t, ime2_acc).scope, SpeKernelScope::kSpeKernelExt);
    EXPECT_THROW(SelectSpeFlashPvAccNs(ime2_t, bad_acc), std::invalid_argument);

    // Runtime getters for scalar always succeed.
    EXPECT_NE(get_spe_flash_online_softmax_f16_function(0).fn, nullptr);
    EXPECT_NE(get_spe_flash_acc_rescale_f32_function(0, ime2_acc).fn, nullptr);
    EXPECT_NE(get_spe_flash_acc_rescale_f32_function(0, scalar_acc).fn, nullptr);
    EXPECT_NE(get_spe_flash_acc_finalize_f16_function(0, ime2_acc).fn, nullptr);
    EXPECT_NE(get_spe_flash_acc_finalize_f16_function(0, scalar_acc).fn, nullptr);
    EXPECT_NE(get_spe_flash_pack_v_f16_function(0).fn, nullptr);
    EXPECT_NE(get_spe_flash_pv_acc_function(0, ime2_acc).fn, nullptr);
    EXPECT_EQ(get_spe_flash_pv_acc_function(0, ime2_acc).acc_tile_bytes, 2048);
    EXPECT_NE(get_spe_flash_pv_acc_function(0, scalar_acc).fn, nullptr);
    EXPECT_EQ(get_spe_flash_acc_rescale_f32_function(0, bad_acc).fn, nullptr);
    EXPECT_EQ(get_spe_flash_acc_finalize_f16_function(0, bad_acc).fn, nullptr);
    EXPECT_EQ(get_spe_flash_pv_acc_function(0, bad_acc).fn, nullptr);
}

void VerifyOnlineSoftmaxImpl(spe_flash_online_softmax_f16_fn fn, bool check_rvv_ref) {
    // 1. Multi-block online softmax across 3 K-blocks with cross-block max shifts,
    //    unaligned tail cols (73), padding zeroing, larger m_sub (37, 64), and
    //    optional fused positive/negative FP16 qk_scale.
    for (float qk_scale : { 1.0f, 0.125f, -0.25f }) {
        const _spe_fp16_ scale_h  = static_cast<_spe_fp16_>(qk_scale);
        const bool       do_scale = (scale_h != static_cast<_spe_fp16_>(1.0f));
        for (int64_t rows : { int64_t{ 1 }, int64_t{ 5 }, int64_t{ 16 }, int64_t{ 37 }, int64_t{ 64 } }) {
            constexpr int64_t            kColsStride = 256;
            const std::array<int64_t, 3> kBlockCols  = { 256, 256, 73 };
            const int64_t                total_cols  = kBlockCols[0] + kBlockCols[1] + kBlockCols[2];
            std::vector<_spe_fp16_>      full_scores(static_cast<size_t>(rows * total_cols));
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < total_cols; ++c) {
                    float base = static_cast<float>(static_cast<int>((r * 37 + c * 13) % 41) - 20) * 0.125f;
                    // Force block 1 to strictly dominate block 0 on even rows, and block 0 to dominate on odd rows.
                    if (c >= 256 && c < 512 && (r % 2 == 0)) {
                        base += 4.5f;
                    } else if (c < 256 && (r % 2 == 1)) {
                        base += 5.0f;
                    }
                    // Force underflow (< -87) on selected columns when scale >= 0.
                    if (qk_scale > 0.0f && c % 29 == 0 && r % 3 == 0) {
                        base = -120.0f / qk_scale;
                    }
                    full_scores[static_cast<size_t>(r * total_cols + c)] = static_cast<_spe_fp16_>(base);
                }
            }

            std::vector<float> m_io(static_cast<size_t>(rows), 999.0f);
            std::vector<float> l_io(static_cast<size_t>(rows), -999.0f);
            std::vector<float> alpha(static_cast<size_t>(rows), -1.0f);
            std::vector<float> acc_p(static_cast<size_t>(rows * total_cols), 0.0f);

            int64_t col_off = 0;
            for (size_t blk = 0; blk < kBlockCols.size(); ++blk) {
                const int64_t           valid_cols = kBlockCols[blk];
                const int64_t           cols_pad   = ((valid_cols + 7) / 8) * 8;
                std::vector<_spe_fp16_> tile(static_cast<size_t>(rows * kColsStride),
                                             static_cast<_spe_fp16_>(std::numeric_limits<float>::quiet_NaN()));
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < valid_cols; ++c) {
                        tile[static_cast<size_t>(r * kColsStride + c)] =
                            full_scores[static_cast<size_t>(r * total_cols + col_off + c)];
                    }
                }
                const bool need_rescale = fn(tile.data(), rows, valid_cols, cols_pad, kColsStride, m_io.data(),
                                             l_io.data(), alpha.data(), blk == 0, qk_scale);
                if (blk == 0) {
                    EXPECT_FALSE(need_rescale);
                    for (int64_t r = 0; r < rows; ++r) {
                        EXPECT_EQ(alpha[static_cast<size_t>(r)], 0.0f);
                    }
                }
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = valid_cols; c < cols_pad; ++c) {
                        EXPECT_EQ(static_cast<float>(tile[static_cast<size_t>(r * kColsStride + c)]), 0.0f)
                            << "Padding not zeroed at r=" << r << " c=" << c;
                    }
                }
                if (need_rescale) {
                    for (int64_t r = 0; r < rows; ++r) {
                        for (int64_t c = 0; c < col_off; ++c) {
                            acc_p[static_cast<size_t>(r * total_cols + c)] *= alpha[static_cast<size_t>(r)];
                        }
                    }
                }
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t c = 0; c < valid_cols; ++c) {
                        acc_p[static_cast<size_t>(r * total_cols + col_off + c)] =
                            static_cast<float>(tile[static_cast<size_t>(r * kColsStride + c)]);
                    }
                }
                col_off += valid_cols;
            }

            for (int64_t r = 0; r < rows; ++r) {
                float ref_max = -std::numeric_limits<float>::infinity();
                for (int64_t c = 0; c < total_cols; ++c) {
                    const _spe_fp16_ raw = full_scores[static_cast<size_t>(r * total_cols + c)];
                    const float      sv  = static_cast<float>(
                        do_scale ? static_cast<_spe_fp16_>(static_cast<float>(raw) * static_cast<float>(scale_h)) :
                                   raw);
                    ref_max = std::max(ref_max, sv);
                }
                EXPECT_FLOAT_EQ(m_io[static_cast<size_t>(r)], ref_max) << "scale=" << qk_scale << " r=" << r;
                double ref_sum = 0.0;
                for (int64_t c = 0; c < total_cols; ++c) {
                    const _spe_fp16_ raw = full_scores[static_cast<size_t>(r * total_cols + c)];
                    const double     sv  = static_cast<double>(
                        do_scale ? static_cast<_spe_fp16_>(static_cast<float>(raw) * static_cast<float>(scale_h)) :
                                   raw);
                    ref_sum += std::exp(sv - ref_max);
                }
                EXPECT_NEAR(l_io[static_cast<size_t>(r)], static_cast<float>(ref_sum),
                            static_cast<float>(ref_sum) * (check_rvv_ref ? 1e-4f : 1e-5f));
                for (int64_t c = 0; c < total_cols; ++c) {
                    const _spe_fp16_ raw = full_scores[static_cast<size_t>(r * total_cols + c)];
                    const double     sv  = static_cast<double>(
                        do_scale ? static_cast<_spe_fp16_>(static_cast<float>(raw) * static_cast<float>(scale_h)) :
                                   raw);
                    const float ref_p = static_cast<float>(std::exp(sv - ref_max) / ref_sum);
                    const float got_p = acc_p[static_cast<size_t>(r * total_cols + c)] / l_io[static_cast<size_t>(r)];
                    EXPECT_NEAR(got_p, ref_p, 1e-3f) << "scale=" << qk_scale << " r=" << r << " c=" << c;
                }
            }
        }
    }

    // 2. Edge cases:
    //    - Row 0: all -inf in block 0, finite in block 1 -> finite exact result (no NaN poisoning!).
    //    - Row 1: all -inf in both blocks -> m == -inf, l == 0.0f.
    //    - Row 2: NaN in block 0 -> propagates NaN through block 1.
    //    - Row 3: +inf in block 0 -> produces NaN.
    {
        constexpr int64_t       kRows = 4, kCols = 16;
        const _spe_fp16_        neg_inf = static_cast<_spe_fp16_>(-std::numeric_limits<float>::infinity());
        const _spe_fp16_        pos_inf = static_cast<_spe_fp16_>(std::numeric_limits<float>::infinity());
        const _spe_fp16_        qnan    = static_cast<_spe_fp16_>(std::numeric_limits<float>::quiet_NaN());
        std::vector<_spe_fp16_> b0(kRows * kCols, neg_inf);
        std::vector<_spe_fp16_> b1(kRows * kCols, neg_inf);
        for (int64_t c = 0; c < kCols; ++c) {
            b1[0 * kCols + c] = static_cast<_spe_fp16_>(0.0f);  // Row 0 finite in block 1
            b0[2 * kCols + c] = static_cast<_spe_fp16_>(1.0f);
            b1[2 * kCols + c] = static_cast<_spe_fp16_>(1.0f);
            b0[3 * kCols + c] = static_cast<_spe_fp16_>(0.0f);
            b1[3 * kCols + c] = static_cast<_spe_fp16_>(0.0f);
        }
        b0[2 * kCols + 5] = qnan;
        b0[3 * kCols + 7] = pos_inf;

        std::array<float, kRows> m_io{}, l_io{}, alpha{};
        EXPECT_FALSE(fn(b0.data(), kRows, kCols, kCols, kCols, m_io.data(), l_io.data(), alpha.data(), true, 1.0f));
        EXPECT_TRUE(std::isinf(m_io[0]) && m_io[0] < 0);
        EXPECT_EQ(l_io[0], 0.0f);
        EXPECT_TRUE(std::isnan(m_io[2]));
        EXPECT_TRUE(std::isnan(l_io[2]));
        EXPECT_TRUE(std::isnan(l_io[3]));

        const bool need_rescale =
            fn(b1.data(), kRows, kCols, kCols, kCols, m_io.data(), l_io.data(), alpha.data(), false, 1.0f);
        EXPECT_TRUE(need_rescale);
        EXPECT_FLOAT_EQ(m_io[0], 0.0f);
        EXPECT_FLOAT_EQ(alpha[0], 0.0f);
        EXPECT_NEAR(l_io[0], static_cast<float>(kCols), 1e-4f);
        EXPECT_TRUE(std::isinf(m_io[1]) && m_io[1] < 0);
        EXPECT_EQ(l_io[1], 0.0f);
        EXPECT_TRUE(std::isnan(m_io[2]));
        EXPECT_TRUE(std::isnan(l_io[2]));
        EXPECT_TRUE(std::isnan(l_io[3]));
    }

    // 3. Codex P2 edge-case matrix:
    //    (a) Rows {7, 8, 9} x cols {17, 65, 131, 255, 256, 257} with exact +0.0
    //        padding in [valid_cols, pad_end) and untouched sentinel in [pad_end, cols_stride).
    for (int64_t rows : { int64_t{ 7 }, int64_t{ 8 }, int64_t{ 9 } }) {
        for (int64_t valid_cols :
             { int64_t{ 17 }, int64_t{ 65 }, int64_t{ 131 }, int64_t{ 255 }, int64_t{ 256 }, int64_t{ 257 } }) {
            const int64_t  cols_pad    = ((valid_cols + 7) / 8) * 8;
            const int64_t  cols_stride = cols_pad + 13;
            const uint16_t kSentinel   = 0x7eff;
            _spe_fp16_     sentinel_h{};
            std::memcpy(&sentinel_h, &kSentinel, sizeof(sentinel_h));
            std::vector<_spe_fp16_> buf(static_cast<size_t>(rows * cols_stride), sentinel_h);
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < valid_cols; ++c) {
                    buf[static_cast<size_t>(r * cols_stride + c)] =
                        static_cast<_spe_fp16_>(static_cast<float>((r * 19 + c * 11) % 31 - 15) * 0.25f);
                }
            }
            auto               ref_buf = buf;
            std::vector<float> m_got(rows), l_got(rows), a_got(rows);
            std::vector<float> m_ref(rows), l_ref(rows), a_ref(rows);
            const bool rs_got = fn(buf.data(), rows, valid_cols, cols_pad, cols_stride, m_got.data(), l_got.data(),
                                   a_got.data(), true, 0.125f);
            const bool rs_ref =
                scalar::spe_flash_online_softmax_f16(ref_buf.data(), rows, valid_cols, cols_pad, cols_stride,
                                                     m_ref.data(), l_ref.data(), a_ref.data(), true, 0.125f);
            EXPECT_EQ(rs_got, rs_ref);
            for (int64_t r = 0; r < rows; ++r) {
                EXPECT_FLOAT_EQ(m_got[r], m_ref[r]) << "rows=" << rows << " cols=" << valid_cols << " r=" << r;
                EXPECT_NEAR(l_got[r], l_ref[r], std::max(1e-4f, l_ref[r] * 1e-4f))
                    << "rows=" << rows << " cols=" << valid_cols << " r=" << r;
                for (int64_t c = 0; c < valid_cols; ++c) {
                    EXPECT_NEAR(static_cast<float>(buf[r * cols_stride + c]),
                                static_cast<float>(ref_buf[r * cols_stride + c]), 2e-3f);
                }
                for (int64_t c = valid_cols; c < cols_pad; ++c) {
                    uint16_t bits = 0;
                    std::memcpy(&bits, &buf[r * cols_stride + c], sizeof(bits));
                    EXPECT_EQ(bits, 0x0000u) << "Padding must be exact +0.0 at r=" << r << " c=" << c;
                }
                for (int64_t c = cols_pad; c < cols_stride; ++c) {
                    uint16_t bits = 0;
                    std::memcpy(&bits, &buf[r * cols_stride + c], sizeof(bits));
                    EXPECT_EQ(bits, kSentinel) << "Trailing sentinel corrupted at r=" << r << " c=" << c;
                }
            }
        }
    }

    //    (b) Single-row NaN / -Inf / +Inf isolation across rows 0, 7, 8 of a 9-row batch,
    //        multi-strip cols {33, 257}, first_block {true, false}, and sentinel padding checks:
    //        prove finite sibling rows match a clean all-finite hot-path run BIT-FOR-BIT!
    for (int64_t valid_cols : { int64_t{ 33 }, int64_t{ 257 } }) {
        const int64_t  kRows     = 9;
        const int64_t  kPad      = ((valid_cols + 7) / 8) * 8;
        const int64_t  kStride   = kPad + 13;
        const uint16_t kSentinel = 0x7eff;
        _spe_fp16_     sentinel_h{};
        std::memcpy(&sentinel_h, &kSentinel, sizeof(sentinel_h));
        std::vector<_spe_fp16_> base_buf(static_cast<size_t>(kRows * kStride), sentinel_h);
        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t c = 0; c < valid_cols; ++c) {
                base_buf[static_cast<size_t>(r * kStride + c)] =
                    static_cast<_spe_fp16_>(static_cast<float>((r * 5 + c * 3) % 13 - 6) * 0.25f);
            }
        }
        for (bool first_block : { true, false }) {
            std::vector<float> m_init(kRows), l_init(kRows);
            for (int64_t r = 0; r < kRows; ++r) {
                m_init[r] = 0.25f * static_cast<float>(r % 4) - 0.5f;
                l_init[r] = 1.5f + 0.25f * static_cast<float>(r);
            }
            // Clean all-finite hot-path baseline run using the exact same kernel `fn`.
            auto               clean_buf = base_buf;
            auto               m_clean   = m_init;
            auto               l_clean   = l_init;
            std::vector<float> a_clean(kRows, -1.0f);
            fn(clean_buf.data(), kRows, valid_cols, kPad, kStride, m_clean.data(), l_clean.data(), a_clean.data(),
               first_block, 0.25f);

            for (int kind = 0; kind < 3; ++kind) {  // 0=NaN, 1=all -Inf, 2=+Inf
                for (int64_t sp_row : { int64_t{ 0 }, int64_t{ 7 }, int64_t{ 8 } }) {
                    auto buf = base_buf;
                    if (kind == 0) {
                        buf[static_cast<size_t>(sp_row * kStride + 17)] =
                            static_cast<_spe_fp16_>(std::numeric_limits<float>::quiet_NaN());
                    } else if (kind == 1) {
                        for (int64_t c = 0; c < valid_cols; ++c) {
                            buf[static_cast<size_t>(sp_row * kStride + c)] =
                                static_cast<_spe_fp16_>(-std::numeric_limits<float>::infinity());
                        }
                    } else {
                        buf[static_cast<size_t>(sp_row * kStride + valid_cols - 1)] =
                            static_cast<_spe_fp16_>(std::numeric_limits<float>::infinity());
                    }
                    auto               m_got = m_init;
                    auto               l_got = l_init;
                    std::vector<float> a_got(kRows, -1.0f);
                    fn(buf.data(), kRows, valid_cols, kPad, kStride, m_got.data(), l_got.data(), a_got.data(),
                       first_block, 0.25f);

                    for (int64_t r = 0; r < kRows; ++r) {
                        for (int64_t c = valid_cols; c < kPad; ++c) {
                            uint16_t bits = 0;
                            std::memcpy(&bits, &buf[static_cast<size_t>(r * kStride + c)], sizeof(bits));
                            EXPECT_EQ(bits, 0x0000u)
                                << "Padding not exact +0.0: cols=" << valid_cols << " kind=" << kind << " r=" << r;
                        }
                        for (int64_t c = kPad; c < kStride; ++c) {
                            uint16_t bits = 0;
                            std::memcpy(&bits, &buf[static_cast<size_t>(r * kStride + c)], sizeof(bits));
                            EXPECT_EQ(bits, kSentinel)
                                << "Sentinel corrupted: cols=" << valid_cols << " kind=" << kind << " r=" << r;
                        }
                        if (r != sp_row) {
                            EXPECT_EQ(std::memcmp(&m_got[r], &m_clean[r], sizeof(float)), 0)
                                << "Sibling m mismatch: cols=" << valid_cols << " fb=" << first_block
                                << " kind=" << kind << " sp=" << sp_row << " r=" << r;
                            EXPECT_EQ(std::memcmp(&l_got[r], &l_clean[r], sizeof(float)), 0)
                                << "Sibling l mismatch: cols=" << valid_cols << " fb=" << first_block
                                << " kind=" << kind << " sp=" << sp_row << " r=" << r;
                            EXPECT_EQ(std::memcmp(&a_got[r], &a_clean[r], sizeof(float)), 0)
                                << "Sibling alpha mismatch: cols=" << valid_cols << " fb=" << first_block
                                << " kind=" << kind << " sp=" << sp_row << " r=" << r;
                            EXPECT_EQ(std::memcmp(&buf[static_cast<size_t>(r * kStride)],
                                                  &clean_buf[static_cast<size_t>(r * kStride)],
                                                  static_cast<size_t>(kStride) * sizeof(_spe_fp16_)),
                                      0)
                                << "Sibling scores not bit-exact: cols=" << valid_cols << " fb=" << first_block
                                << " kind=" << kind << " sp=" << sp_row << " r=" << r;
                        } else if (kind == 0) {
                            EXPECT_TRUE(std::isnan(m_got[r]));
                            EXPECT_TRUE(std::isnan(l_got[r]));
                            for (int64_t c = 0; c < valid_cols; ++c) {
                                EXPECT_TRUE(std::isnan(static_cast<float>(buf[static_cast<size_t>(r * kStride + c)])));
                            }
                        } else if (kind == 1) {
                            if (first_block) {
                                EXPECT_TRUE(std::isinf(m_got[r]) && m_got[r] < 0);
                                EXPECT_EQ(l_got[r], 0.0f);
                            } else {
                                EXPECT_FLOAT_EQ(m_got[r], m_init[r]);
                                EXPECT_FLOAT_EQ(a_got[r], 1.0f);
                                EXPECT_FLOAT_EQ(l_got[r], l_init[r]);
                            }
                            for (int64_t c = 0; c < valid_cols; ++c) {
                                uint16_t bits = 0;
                                std::memcpy(&bits, &buf[static_cast<size_t>(r * kStride + c)], sizeof(bits));
                                EXPECT_EQ(bits, 0x0000u);
                            }
                        } else {
                            EXPECT_TRUE(std::isinf(m_got[r]) && m_got[r] > 0);
                            EXPECT_TRUE(std::isnan(l_got[r]));
                            EXPECT_TRUE(
                                std::isnan(static_cast<float>(buf[static_cast<size_t>(r * kStride + valid_cols - 1)])));
                            for (int64_t c = 0; c < valid_cols - 1; ++c) {
                                uint16_t bits = 0;
                                std::memcpy(&bits, &buf[static_cast<size_t>(r * kStride + c)], sizeof(bits));
                                EXPECT_EQ(bits, 0x0000u);
                            }
                        }
                    }
                }
            }
        }
    }

    //    (c) FP16 scale rounding contract & edge-case scale_h values:
    //        - +0.1 on [2048, 2050]: RN16(2048*0.1)=204.75, RN16(2050*0.1)=205.0 -> diff=-0.25!
    //        - -0.5 on [1, 2]
    //        - 0.0 on [-Inf, 1] -> NaN!
    //        - +Inf on [0, 1] -> NaN!
    //        - NaN on [0, 1] -> NaN!
    {
        const _spe_fp16_ neg_inf = static_cast<_spe_fp16_>(-std::numeric_limits<float>::infinity());

        struct ScaleEdgeCase {
            float      scale;
            _spe_fp16_ v0, v1;
            bool       expect_nan;
        };

        const std::vector<ScaleEdgeCase> edge_cases = {
            { 1.0f,                                    static_cast<_spe_fp16_>(2.0f),    static_cast<_spe_fp16_>(2.0f),    false },
            { 0.1f,                                    static_cast<_spe_fp16_>(2048.0f), static_cast<_spe_fp16_>(2050.0f), false },
            { -0.5f,                                   static_cast<_spe_fp16_>(1.0f),    static_cast<_spe_fp16_>(2.0f),    false },
            { 0.0f,                                    neg_inf,                          static_cast<_spe_fp16_>(1.0f),    true  },
            { std::numeric_limits<float>::infinity(),  static_cast<_spe_fp16_>(0.0f),    static_cast<_spe_fp16_>(1.0f),
             true                                                                                                                },
            { std::numeric_limits<float>::quiet_NaN(), static_cast<_spe_fp16_>(0.0f),    static_cast<_spe_fp16_>(1.0f),
             true                                                                                                                },
        };
        for (const auto & ec : edge_cases) {
            std::vector<_spe_fp16_> got_row(8, static_cast<_spe_fp16_>(0.0f));
            std::vector<_spe_fp16_> ref_row(8, static_cast<_spe_fp16_>(0.0f));
            got_row[0] = ref_row[0] = ec.v0;
            got_row[1] = ref_row[1] = ec.v1;
            float m_got = 0, l_got = 0, a_got = 0;
            float m_ref = 0, l_ref = 0, a_ref = 0;
            fn(got_row.data(), 1, 2, 8, 8, &m_got, &l_got, &a_got, true, ec.scale);
            scalar::spe_flash_online_softmax_f16(ref_row.data(), 1, 2, 8, 8, &m_ref, &l_ref, &a_ref, true, ec.scale);
            if (ec.expect_nan) {
                EXPECT_TRUE(std::isnan(m_got)) << "scale=" << ec.scale;
                EXPECT_TRUE(std::isnan(l_got)) << "scale=" << ec.scale;
            } else {
                EXPECT_FLOAT_EQ(m_got, m_ref) << "scale=" << ec.scale;
                EXPECT_NEAR(l_got, l_ref, 1e-4f) << "scale=" << ec.scale;
                EXPECT_NEAR(static_cast<float>(got_row[0]), static_cast<float>(ref_row[0]), 2e-3f)
                    << "scale=" << ec.scale;
                EXPECT_NEAR(static_cast<float>(got_row[1]), static_cast<float>(ref_row[1]), 2e-3f)
                    << "scale=" << ec.scale;
                if (ec.scale == 0.1f) {
                    // Verify FP16 rounding boundary: exp(-0.25) ~= 0.7788, NOT exp(-0.20) ~= 0.8187!
                    EXPECT_NEAR(static_cast<float>(got_row[0]), std::exp(-0.25f), 2e-3f);
                }
            }
            for (int c = 2; c < 8; ++c) {
                EXPECT_EQ(static_cast<float>(got_row[c]), 0.0f);
            }
        }
    }

    //    (d) Exact subnormal FP16 bit patterns for x in {-15, -16, -17}, FP32 pre-narrowing
    //        denominator accumulation (1 x 0.0 + 255 x -18.0 -> l_io ~= 1.0 + 255*exp(-18) within 1e-6!),
    //        and exact integer denominator for all-equal scores (c0 == 1.0f exact!).
    {
        constexpr int64_t          kCols = 16;
        std::vector<_spe_fp16_>    got_row(kCols, static_cast<_spe_fp16_>(0.0f));
        std::vector<_spe_fp16_>    ref_row(kCols, static_cast<_spe_fp16_>(0.0f));
        const std::array<float, 8> xs = { 0.0f, -15.0f, -16.0f, -17.0f, -18.0f, -24.0f, -86.0f, -100.0f };
        for (int64_t c = 0; c < kCols; ++c) {
            const _spe_fp16_ val = static_cast<_spe_fp16_>(xs[static_cast<size_t>(c % 8)]);
            got_row[c]           = val;
            ref_row[c]           = val;
        }
        float m_got = 0, l_got = 0, a_got = 0;
        float m_ref = 0, l_ref = 0, a_ref = 0;
        fn(got_row.data(), 1, kCols, kCols, kCols, &m_got, &l_got, &a_got, true, 1.0f);
        scalar::spe_flash_online_softmax_f16(ref_row.data(), 1, kCols, kCols, kCols, &m_ref, &l_ref, &a_ref, true,
                                             1.0f);
        EXPECT_FLOAT_EQ(m_got, 0.0f);
        EXPECT_FLOAT_EQ(static_cast<float>(got_row[0]), 1.0f);
        auto bits_of = [](_spe_fp16_ v) {
            uint16_t b = 0;
            std::memcpy(&b, &v, sizeof(b));
            return b;
        };
        // Exact IEEE-754 FP16 subnormal encodings: 5*2^-24, 2*2^-24, 1*2^-24, and 0 for -18/-24.
        EXPECT_EQ(bits_of(got_row[1]), 0x0005u);
        EXPECT_EQ(bits_of(got_row[2]), 0x0002u);
        EXPECT_EQ(bits_of(got_row[3]), 0x0001u);
        EXPECT_EQ(bits_of(got_row[4]), 0x0000u);
        EXPECT_EQ(bits_of(got_row[5]), 0x0000u);
        EXPECT_NEAR(l_got, l_ref, 1e-6f);

        // 256-col pre-narrowing FP32 sum check: 255 elements at -18.0 + 1 max element at 0.0
        // placed last so neither scalar nor vector reduction absorbs exp(-18) into 1.0f ULP
        // (all 255 elements narrow to FP16 0x0000, yet contribute 255*exp(-18) ~= 3.88e-6 to FP32 l_io).
        constexpr int64_t       kSubCols = 256;
        std::vector<_spe_fp16_> sub_row(kSubCols, static_cast<_spe_fp16_>(-18.0f));
        sub_row[kSubCols - 1] = static_cast<_spe_fp16_>(0.0f);
        float m_sub = 0.0f, l_sub = 0.0f, a_sub = 0.0f;
        fn(sub_row.data(), 1, kSubCols, kSubCols, kSubCols, &m_sub, &l_sub, &a_sub, true, 1.0f);
        EXPECT_FLOAT_EQ(m_sub, 0.0f);
        EXPECT_EQ(bits_of(sub_row[kSubCols - 1]), 0x3c00u);
        for (int64_t c = 0; c < kSubCols - 1; ++c) {
            EXPECT_EQ(bits_of(sub_row[c]), 0x0000u);
        }
        const double ref_sub_l = 1.0 + 255.0 * std::exp(-18.0);
        EXPECT_NEAR(static_cast<double>(l_sub), ref_sub_l, 1e-6);

        // All-equal scores must yield exact integer denominator (c0 == 1.0f exact!).
        std::vector<_spe_fp16_> eq_row(kCols, static_cast<_spe_fp16_>(3.5f));
        float                   m_eq = 0, l_eq = 0, a_eq = 0;
        fn(eq_row.data(), 1, kCols, kCols, kCols, &m_eq, &l_eq, &a_eq, true, 1.0f);
        EXPECT_FLOAT_EQ(m_eq, 3.5f);
        EXPECT_FLOAT_EQ(l_eq, static_cast<float>(kCols));
    }
}

void VerifyPackVImpl(spe_flash_pack_v_f16_fn fn) {
    for (int64_t dv : { int64_t{ 1 }, int64_t{ 8 }, int64_t{ 24 }, int64_t{ 32 }, int64_t{ 40 }, int64_t{ 64 },
                        int64_t{ 72 }, int64_t{ 96 }, int64_t{ 128 } }) {
        for (int64_t valid_k :
             { int64_t{ 1 }, int64_t{ 7 }, int64_t{ 8 }, int64_t{ 13 }, int64_t{ 128 }, int64_t{ 256 } }) {
            const int64_t           dn       = (dv + 31) / 32;
            const int64_t           kc       = (valid_k + 7) / 8;
            const int64_t           src_cols = dv + 17;  // Pitched source rows (e.g., packed QKV / rank-3 H*Dv).
            std::vector<_spe_fp16_> src(static_cast<size_t>(valid_k * src_cols), static_cast<_spe_fp16_>(-33.0f));
            std::vector<_spe_fp16_> src_nk(static_cast<size_t>(dv * valid_k));
            for (int64_t r = 0; r < valid_k; ++r) {
                for (int64_t c = 0; c < dv; ++c) {
                    const _spe_fp16_ val =
                        static_cast<_spe_fp16_>(static_cast<float>((r * 37 + c * 13) % 89 - 44) * 0.125f);
                    src[static_cast<size_t>(r * src_cols + c)]   = val;
                    src_nk[static_cast<size_t>(c * valid_k + r)] = val;
                }
            }
            std::vector<_spe_fp16_> expected;
            PackMatrixB(src_nk, dv, valid_k, 32, 8, expected);

            constexpr size_t        kGuard = 64;
            const _spe_fp16_        canary = static_cast<_spe_fp16_>(-77.5f);
            std::vector<_spe_fp16_> dst_buf(expected.size() + 2 * kGuard, canary);
            _spe_fp16_ *            dst = dst_buf.data() + kGuard;

            fn(src.data(), { src_cols * 2, 2 }, dst, { kc * 512, 512 }, valid_k, dv);

            for (size_t g = 0; g < kGuard; ++g) {
                EXPECT_EQ(std::memcmp(&dst_buf[g], &canary, sizeof(_spe_fp16_)), 0)
                    << "Front guard corrupted for dv=" << dv << " k=" << valid_k;
                EXPECT_EQ(std::memcmp(&dst_buf[kGuard + expected.size() + g], &canary, sizeof(_spe_fp16_)), 0)
                    << "Back guard corrupted for dv=" << dv << " k=" << valid_k;
            }
            EXPECT_EQ(std::memcmp(dst, expected.data(), expected.size() * sizeof(_spe_fp16_)), 0)
                << "PackV mismatch for dv=" << dv << " k=" << valid_k;
        }
    }
}

template <typename AccTile> void VerifyFusedPvAccImpl(spe_flash_pv_acc_fn pv_fn, spe_flash_acc_finalize_f16_fn fin_fn) {
    for (int64_t M : { int64_t{ 1 }, int64_t{ 13 }, int64_t{ 16 }, int64_t{ 32 }, int64_t{ 37 }, int64_t{ 64 } }) {
        for (int64_t N : { int64_t{ 1 }, int64_t{ 32 }, int64_t{ 64 }, int64_t{ 72 }, int64_t{ 96 } }) {
            constexpr int64_t       K0 = 24, K1 = 16, K2 = 32;
            const int64_t           mc = (M + 15) / 16;
            const int64_t           nc = (N + 31) / 32;
            std::vector<_spe_fp16_> p0(M * K0), p1(M * K1), p2(M * K2);
            std::vector<_spe_fp16_> v0(N * K0), v1(N * K1), v2(N * K2);
            for (size_t i = 0; i < p0.size(); ++i) {
                p0[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 5 % 17) - 8) * 0.0625f);
            }
            for (size_t i = 0; i < p1.size(); ++i) {
                p1[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 7 % 19) - 9) * 0.0625f);
            }
            for (size_t i = 0; i < p2.size(); ++i) {
                p2[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 3 % 13) - 6) * 0.0625f);
            }
            for (size_t i = 0; i < v0.size(); ++i) {
                v0[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 11 % 15) - 7) * 0.125f);
            }
            for (size_t i = 0; i < v1.size(); ++i) {
                v1[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 13 % 23) - 11) * 0.125f);
            }
            for (size_t i = 0; i < v2.size(); ++i) {
                v2[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 17 % 19) - 9) * 0.125f);
            }
            std::vector<_spe_fp16_> p0_pack, p1_pack, p2_pack, v0_pack, v1_pack, v2_pack;
            PackMatrixA(p0, M, K0, 16, 8, p0_pack);
            PackMatrixA(p1, M, K1, 16, 8, p1_pack);
            PackMatrixA(p2, M, K2, 16, 8, p2_pack);
            PackMatrixB(v0, N, K0, 32, 8, v0_pack);
            PackMatrixB(v1, N, K1, 32, 8, v1_pack);
            PackMatrixB(v2, N, K2, 32, 8, v2_pack);

            // Second 16-row strip (rows 16..31) has all alpha == 1.0f to exercise the per-strip skip fast path.
            std::vector<float> alpha(static_cast<size_t>(M)), l(static_cast<size_t>(M));
            for (int64_t r = 0; r < M; ++r) {
                if (r >= 16 && r < 32) {
                    alpha[static_cast<size_t>(r)] = 1.0f;
                } else {
                    alpha[static_cast<size_t>(r)] = (r % 4 == 0) ? 0.0f : (r % 4 == 1) ? 1.0f : 0.25f * float(r % 4);
                }
                l[static_cast<size_t>(r)] = 1.75f + 0.125f * float(r % 11);
            }

            constexpr size_t             kGuard    = 64;
            const size_t                 acc_bytes = static_cast<size_t>(mc * nc * 2048);
            std::vector<uint8_t>         acc_buf(acc_bytes + 2 * kGuard, 0xCC);
            uint8_t *                    acc        = acc_buf.data() + kGuard;
            const std::array<int64_t, 2> acc_stride = { nc * 2048, 2048 };

            // Chunk 0: init_zero = true (must ignore 0xCC garbage and alpha).
            pv_fn(p0_pack.data(), { (K0 / 8) * 256, 256 }, v0_pack.data(), { (K0 / 8) * 512, 512 }, acc, acc_stride,
                  nullptr, M, N, K0 / 8, true, false);
            // Chunk 1: continue without rescale.
            pv_fn(p1_pack.data(), { (K1 / 8) * 256, 256 }, v1_pack.data(), { (K1 / 8) * 512, 512 }, acc, acc_stride,
                  alpha.data(), M, N, K1 / 8, false, false);
            // Chunk 2: fused rescale + accumulate.
            pv_fn(p2_pack.data(), { (K2 / 8) * 256, 256 }, v2_pack.data(), { (K2 / 8) * 512, 512 }, acc, acc_stride,
                  alpha.data(), M, N, K2 / 8, false, true);

            for (size_t g = 0; g < kGuard; ++g) {
                EXPECT_EQ(acc_buf[g], 0xCC);
                EXPECT_EQ(acc_buf[kGuard + acc_bytes + g], 0xCC);
            }

            std::vector<_spe_fp16_> got(static_cast<size_t>(M * N));
            for (int64_t r0 = 0; r0 < M; r0 += 16) {
                const int64_t sub = std::min<int64_t>(16, M - r0);
                fin_fn(acc + (r0 / 16) * nc * 2048, got.data() + r0 * N, N * 2, sub, N, nc, l.data() + r0);
            }

            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < N; ++c) {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                    for (int64_t k = 0; k < K0; ++k) {
                        s0 += static_cast<float>(p0[r * K0 + k]) * static_cast<float>(v0[c * K0 + k]);
                    }
                    for (int64_t k = 0; k < K1; ++k) {
                        s1 += static_cast<float>(p1[r * K1 + k]) * static_cast<float>(v1[c * K1 + k]);
                    }
                    for (int64_t k = 0; k < K2; ++k) {
                        s2 += static_cast<float>(p2[r * K2 + k]) * static_cast<float>(v2[c * K2 + k]);
                    }
                    const float expected = static_cast<float>(static_cast<_spe_fp16_>(
                        ((s0 + s1) * alpha[static_cast<size_t>(r)] + s2) / l[static_cast<size_t>(r)]));
                    EXPECT_NEAR(static_cast<float>(got[r * N + c]), expected, 5e-3f)
                        << "M=" << M << " N=" << N << " r=" << r << " c=" << c;
                }
            }
        }
    }
}

template <typename AccTile>
void VerifyRescaleAndFinalizeImpl(spe_flash_acc_rescale_f32_fn rescale_fn, spe_flash_acc_finalize_f16_fn finalize_fn) {
    for (int64_t rows : { int64_t{ 1 }, int64_t{ 5 }, int64_t{ 8 }, int64_t{ 9 }, int64_t{ 16 } }) {
        for (int64_t dv : { int64_t{ 1 }, int64_t{ 17 }, int64_t{ 32 }, int64_t{ 63 }, int64_t{ 64 }, int64_t{ 72 },
                            int64_t{ 96 } }) {
            const int64_t      n_tiles = (dv + 31) / 32;
            const int64_t      total_f = n_tiles * 512;
            // Guard floats before/after accumulator tiles to detect any OOB write.
            std::vector<float> acc_buf(static_cast<size_t>(total_f + 32), -777.0f);
            float *            acc = acc_buf.data() + 16;
            std::vector<float> logical(static_cast<size_t>(rows * dv), 0.0f);
            for (int64_t t = 0; t < n_tiles; ++t) {
                for (int64_t r = 0; r < 16; ++r) {
                    for (int64_t c = 0; c < 32; ++c) {
                        const float v = static_cast<float>((r * 31 + t * 19 + c * 7) % 53 - 26) * 0.25f;
                        acc[t * 512 + static_cast<int64_t>(
                                          AccTile::logical_offset(static_cast<size_t>(r), static_cast<size_t>(c)))] = v;
                        if (r < rows && t * 32 + c < dv) {
                            logical[static_cast<size_t>(r * dv + t * 32 + c)] = v;
                        }
                    }
                }
            }
            std::vector<float> alpha(static_cast<size_t>(rows));
            std::vector<float> l(static_cast<size_t>(rows));
            for (int64_t r = 0; r < rows; ++r) {
                alpha[static_cast<size_t>(r)] = (r % 4 == 0) ? 1.0f :
                                                (r % 4 == 1) ? 0.0f :
                                                               0.25f * static_cast<float>(r % 4);
                l[static_cast<size_t>(r)]     = 1.5f + 0.375f * static_cast<float>(r);
            }

            rescale_fn(acc, rows, n_tiles, alpha.data());
            for (int i = 0; i < 16; ++i) {
                EXPECT_EQ(acc_buf[static_cast<size_t>(i)], -777.0f);
                EXPECT_EQ(acc_buf[static_cast<size_t>(16 + total_f + i)], -777.0f);
            }
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t d = 0; d < dv; ++d) {
                    logical[static_cast<size_t>(r * dv + d)] *= alpha[static_cast<size_t>(r)];
                }
            }

            // Use pitched output row stride (e.g., rank-3 H*Dv layout with sentinels in gap).
            const int64_t           pitch_elems = dv + 13;
            const _spe_fp16_        sentinel    = static_cast<_spe_fp16_>(-99.0f);
            std::vector<_spe_fp16_> dst_buf(static_cast<size_t>(rows * pitch_elems + 16), sentinel);
            _spe_fp16_ *            dst = dst_buf.data() + 8;

            finalize_fn(acc, dst, pitch_elems * 2, rows, dv, n_tiles, l.data());

            for (int i = 0; i < 8; ++i) {
                EXPECT_EQ(static_cast<float>(dst_buf[static_cast<size_t>(i)]), -99.0f);
                EXPECT_EQ(static_cast<float>(dst_buf[static_cast<size_t>(8 + rows * pitch_elems + i)]), -99.0f);
            }
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t d = 0; d < dv; ++d) {
                    const _spe_fp16_ expected = static_cast<_spe_fp16_>(logical[static_cast<size_t>(r * dv + d)] *
                                                                        (1.0f / l[static_cast<size_t>(r)]));
                    EXPECT_EQ(std::memcmp(&dst[r * pitch_elems + d], &expected, sizeof(_spe_fp16_)), 0)
                        << "rows=" << rows << " dv=" << dv << " r=" << r << " d=" << d;
                }
                for (int64_t d = dv; d < pitch_elems; ++d) {
                    EXPECT_EQ(static_cast<float>(dst[r * pitch_elems + d]), -99.0f)
                        << "Sentinel overwritten at r=" << r << " d=" << d;
                }
            }
        }
    }
}

TEST(SpeFlashAttentionTest, ScalarOnlineSoftmaxAndAccumulatorRoundTrip) {
    VerifyOnlineSoftmaxImpl(&scalar::spe_flash_online_softmax_f16, false);
    VerifyRescaleAndFinalizeImpl<Ime2AccTile>(&scalar::spe_flash_acc_rescale_f32<Ime2AccTile>,
                                              &scalar::spe_flash_acc_finalize_f16<Ime2AccTile>);
    VerifyRescaleAndFinalizeImpl<ScalarAccTile>(&scalar::spe_flash_acc_rescale_f32<ScalarAccTile>,
                                                &scalar::spe_flash_acc_finalize_f16<ScalarAccTile>);
    VerifyPackVImpl(get_spe_flash_pack_v_f16_function(0).fn);
    VerifyFusedPvAccImpl<Ime2AccTile>(get_spe_flash_pv_acc_function(0, typeid(ConstPackedPtr<float, Ime2AccTile>)).fn,
                                      &scalar::spe_flash_acc_finalize_f16<Ime2AccTile>);
    VerifyFusedPvAccImpl<ScalarAccTile>(
        get_spe_flash_pv_acc_function(0, typeid(ConstPackedPtr<float, ScalarAccTile>)).fn,
        &scalar::spe_flash_acc_finalize_f16<ScalarAccTile>);

    // Verify exact round-trip compatibility with spe_mmt4d_kchunk_acc + spe_dense_epilogue_finalize.
    constexpr int64_t       M = 13, N = 72, K0 = 24, K1 = 16;
    const int64_t           nc = (N + 31) / 32;
    std::vector<_spe_fp16_> p0(M * K0), p1(M * K1), v0(N * K0), v1(N * K1);
    for (size_t i = 0; i < p0.size(); ++i) {
        p0[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 5 % 17) - 8) * 0.0625f);
    }
    for (size_t i = 0; i < p1.size(); ++i) {
        p1[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 7 % 19) - 9) * 0.0625f);
    }
    for (size_t i = 0; i < v0.size(); ++i) {
        v0[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 11 % 15) - 7) * 0.125f);
    }
    for (size_t i = 0; i < v1.size(); ++i) {
        v1[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 13 % 23) - 11) * 0.125f);
    }
    std::vector<_spe_fp16_> p0_pack, p1_pack, v0_pack, v1_pack;
    PackMatrixA(p0, M, K0, 16, 8, p0_pack);
    PackMatrixA(p1, M, K1, 16, 8, p1_pack);
    PackMatrixB(v0, N, K0, 32, 8, v0_pack);
    PackMatrixB(v1, N, K1, 32, 8, v1_pack);

    const auto acc_art = get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                                           ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>>(0);
    ASSERT_NE(acc_art.fn, nullptr);
    const auto rs_art  = get_spe_flash_acc_rescale_f32_function(0, acc_art.acc_type);
    const auto fin_art = get_spe_flash_acc_finalize_f16_function(0, acc_art.acc_type);
    const auto ep_art  = get_spe_dense_epilogue_finalize_function(
        0, acc_art.acc_type, typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
    ASSERT_NE(rs_art.fn, nullptr);
    ASSERT_NE(fin_art.fn, nullptr);
    ASSERT_NE(ep_art.fn, nullptr);

    std::vector<uint8_t>         acc_buf(static_cast<size_t>(nc * acc_art.acc_tile_bytes), 0xCC);
    const std::array<int64_t, 2> acc_stride = { nc * acc_art.acc_tile_bytes, acc_art.acc_tile_bytes };
    acc_art.fn(p0_pack.data(), { (K0 / 8) * 256, 256 }, v0_pack.data(), { (K0 / 8) * 512, 512 }, acc_buf.data(),
               acc_stride, M, N, K0 / 8, true);

    // With alpha=1 and l=1, flash_acc_finalize must match spe_dense_epilogue_finalize(NONE) bit-for-bit!
    std::vector<float>      ones(M, 1.0f);
    std::vector<_spe_fp16_> out_flash_id(M * N), out_ep_none(M * N);
    fin_art.fn(acc_buf.data(), out_flash_id.data(), N * 2, M, N, nc, ones.data());
    ep_art.fn(acc_buf.data(), acc_stride, 0, 1, nullptr, { 0, 0 }, out_ep_none.data(), { 16 * N * 2, N * 2 }, M, N, 0,
              0, nullptr);
    EXPECT_EQ(std::memcmp(out_flash_id.data(), out_ep_none.data(), out_ep_none.size() * 2), 0);

    // Now rescale + accumulate second chunk + finalize with non-unit l.
    std::vector<float> alpha(M), l(M);
    for (int64_t r = 0; r < M; ++r) {
        alpha[static_cast<size_t>(r)] = 0.25f + 0.05f * static_cast<float>(r);
        l[static_cast<size_t>(r)]     = 2.0f + 0.25f * static_cast<float>(r);
    }
    rs_art.fn(acc_buf.data(), M, nc, alpha.data());
    acc_art.fn(p1_pack.data(), { (K1 / 8) * 256, 256 }, v1_pack.data(), { (K1 / 8) * 512, 512 }, acc_buf.data(),
               acc_stride, M, N, K1 / 8, false);
    std::vector<_spe_fp16_> got(M * N);
    fin_art.fn(acc_buf.data(), got.data(), N * 2, M, N, nc, l.data());

    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < N; ++c) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int64_t k = 0; k < K0; ++k) {
                s0 += static_cast<float>(p0[r * K0 + k]) * static_cast<float>(v0[c * K0 + k]);
            }
            for (int64_t k = 0; k < K1; ++k) {
                s1 += static_cast<float>(p1[r * K1 + k]) * static_cast<float>(v1[c * K1 + k]);
            }
            const float expected = static_cast<float>(
                static_cast<_spe_fp16_>((s0 * alpha[static_cast<size_t>(r)] + s1) / l[static_cast<size_t>(r)]));
            EXPECT_NEAR(static_cast<float>(got[r * N + c]), expected, 2e-3f) << "r=" << r << " c=" << c;
        }
    }
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(SpeFlashAttentionTest, RvvOnlineSoftmaxAndIme2LayoutHelpersMatchScalar) {
    VerifyOnlineSoftmaxImpl(&rvv::spe_flash_online_softmax_f16, true);
    VerifyRescaleAndFinalizeImpl<Ime2AccTile>(&rvv::spe_flash_acc_rescale_ime2_f32,
                                              &rvv::spe_flash_acc_finalize_ime2_f16);
}
#endif

#if defined(SPACEMIT_SPEKERNEL_TEST_IME2)
TEST(SpeFlashAttentionTest, Ime2KChunkAccRescaleAndFinalizeRoundTrip) {
    const auto       backend = spert::default_backend();
    const auto       info    = spert::backend_info(backend);
    SpineArchInfoDef arch_info{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(info.core_arch_id));
    if (!(arch_info.fields.core_ext_info.fields.ime & 2) || info.vlen != 128) {
        GTEST_SKIP() << "Requires IME2 and VLEN=1024";
    }
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto run_on_ime2 = [&](auto && fn) {
        auto fut = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) { fn(); });
        ASSERT_TRUE(fut.valid());
        ASSERT_EQ(fut.sync(), spert::Status::Ok);
    };

    const uint64_t ime2_arch = MakeArch(true, 2U, 128);
    const auto     acc_art   = get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                                                 ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>>(ime2_arch);
    ASSERT_NE(acc_art.fn, nullptr);
    EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kIme2));
    const auto rs_art  = get_spe_flash_acc_rescale_f32_function(ime2_arch, acc_art.acc_type);
    const auto fin_art = get_spe_flash_acc_finalize_f16_function(ime2_arch, acc_art.acc_type);
    const auto pv_art  = get_spe_flash_pv_acc_function(ime2_arch, acc_art.acc_type);
    const auto pv_pack = get_spe_flash_pack_v_f16_function(ime2_arch);
    const auto ep_art  = get_spe_dense_epilogue_finalize_function(
        ime2_arch, acc_art.acc_type, typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
    ASSERT_NE(rs_art.fn, nullptr);
    ASSERT_NE(fin_art.fn, nullptr);
    ASSERT_NE(pv_art.fn, nullptr);
    ASSERT_NE(pv_pack.fn, nullptr);
    ASSERT_NE(ep_art.fn, nullptr);
    EXPECT_EQ(rs_art.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));
    EXPECT_EQ(fin_art.arch, static_cast<uint8_t>(SpeKernelArch::kIme2));
    EXPECT_EQ(pv_art.arch, static_cast<uint8_t>(SpeKernelArch::kIme2));
    EXPECT_EQ(pv_pack.arch, static_cast<uint8_t>(SpeKernelArch::kIme2));

    run_on_ime2([&]() {
        VerifyRescaleAndFinalizeImpl<Ime2AccTile>(rs_art.fn, fin_art.fn);
        VerifyPackVImpl(pv_pack.fn);
        VerifyFusedPvAccImpl<Ime2AccTile>(pv_art.fn, fin_art.fn);
    });

    for (int64_t M : { int64_t{ 1 }, int64_t{ 7 }, int64_t{ 16 } }) {
        for (int64_t N : { int64_t{ 64 }, int64_t{ 72 } }) {
            constexpr int64_t       K0 = 32, K1 = 24;
            const int64_t           nc = (N + 31) / 32;
            std::vector<_spe_fp16_> p0(M * K0), p1(M * K1), v0(N * K0), v1(N * K1);
            for (size_t i = 0; i < p0.size(); ++i) {
                p0[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 5 % 17) - 8) * 0.0625f);
            }
            for (size_t i = 0; i < p1.size(); ++i) {
                p1[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 7 % 19) - 9) * 0.0625f);
            }
            for (size_t i = 0; i < v0.size(); ++i) {
                v0[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 11 % 15) - 7) * 0.125f);
            }
            for (size_t i = 0; i < v1.size(); ++i) {
                v1[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 13 % 23) - 11) * 0.125f);
            }
            std::vector<_spe_fp16_> p0_pack, p1_pack, v0_pack, v1_pack;
            PackMatrixA(p0, M, K0, 16, 8, p0_pack);
            PackMatrixA(p1, M, K1, 16, 8, p1_pack);
            PackMatrixB(v0, N, K0, 32, 8, v0_pack);
            PackMatrixB(v1, N, K1, 32, 8, v1_pack);

            std::vector<uint8_t>         acc_buf(static_cast<size_t>(nc * 2048), 0xCC);
            const std::array<int64_t, 2> acc_stride = { nc * 2048, 2048 };
            std::vector<float>           ones(static_cast<size_t>(M), 1.0f);
            std::vector<float>           alpha(static_cast<size_t>(M)), l(static_cast<size_t>(M));
            for (int64_t r = 0; r < M; ++r) {
                alpha[static_cast<size_t>(r)] = 0.25f + 0.04f * static_cast<float>(r);
                l[static_cast<size_t>(r)]     = 2.0f + 0.25f * static_cast<float>(r);
            }
            std::vector<_spe_fp16_> out_flash_id(static_cast<size_t>(M * N)), out_ep_none(static_cast<size_t>(M * N)),
                got(static_cast<size_t>(M * N));

            run_on_ime2([&]() {
                acc_art.fn(p0_pack.data(), { (K0 / 8) * 256, 256 }, v0_pack.data(), { (K0 / 8) * 512, 512 },
                           acc_buf.data(), acc_stride, M, N, K0 / 8, true);
                fin_art.fn(acc_buf.data(), out_flash_id.data(), N * 2, M, N, nc, ones.data());
                ep_art.fn(acc_buf.data(), acc_stride, 0, 1, nullptr, { 0, 0 }, out_ep_none.data(),
                          { 16 * N * 2, N * 2 }, M, N, 0, 0, nullptr);
                rs_art.fn(acc_buf.data(), M, nc, alpha.data());
                acc_art.fn(p1_pack.data(), { (K1 / 8) * 256, 256 }, v1_pack.data(), { (K1 / 8) * 512, 512 },
                           acc_buf.data(), acc_stride, M, N, K1 / 8, false);
                fin_art.fn(acc_buf.data(), got.data(), N * 2, M, N, nc, l.data());
            });

            EXPECT_EQ(std::memcmp(out_flash_id.data(), out_ep_none.data(), out_ep_none.size() * 2), 0);
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < N; ++c) {
                    float s0 = 0.0f, s1 = 0.0f;
                    for (int64_t k = 0; k < K0; ++k) {
                        s0 += static_cast<float>(p0[r * K0 + k]) * static_cast<float>(v0[c * K0 + k]);
                    }
                    for (int64_t k = 0; k < K1; ++k) {
                        s1 += static_cast<float>(p1[r * K1 + k]) * static_cast<float>(v1[c * K1 + k]);
                    }
                    const float expected = static_cast<float>(
                        static_cast<_spe_fp16_>((s0 * alpha[static_cast<size_t>(r)] + s1) / l[static_cast<size_t>(r)]));
                    EXPECT_NEAR(static_cast<float>(got[r * N + c]), expected, 5e-3f)
                        << "M=" << M << " N=" << N << " r=" << r << " c=" << c;
                }
            }
        }
    }
}
#endif

}  // namespace
