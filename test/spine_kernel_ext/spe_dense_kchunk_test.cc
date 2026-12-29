// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_def.h"
#include "spe_kernel_ext.h"
#include "spert.hpp"
#include "spert_arch_info.h"
#if defined(__riscv)
#include "core/core.h"
#include <riscv_vector.h>
#endif

namespace {

using cinn::backends::kSpeKernelIme1;
using cinn::backends::kSpeKernelIme2;
using cinn::backends::kSpeKernelRvv;
using cinn::backends::SelectSpeDenseEpilogueFinalizeNs;
using cinn::backends::SelectSpeDirectConv2dKChunkAccNs;
using cinn::backends::SelectSpeIm2colPackKSlice2dNs;
using cinn::backends::SelectSpeIm2colPackKSlice3dNs;
using cinn::backends::SelectSpeMmt4dKChunkAccNs;
using cinn::backends::SpeKernelArch;
using cinn::backends::SpeKernelDType;
using cinn::backends::SpeKernelTarget;

using mlir::speir::C;
using mlir::speir::ConstPackedPtr;
using mlir::speir::PackedPtr;
using mlir::speir::R;
using mlir::speir::RowMajor;
using mlir::speir::Tile2D;
using mlir::speir::Tile2D_T;
using mlir::speir::TileLayout;
using mlir::speir::spekernel::spe_epilogue_params_t;

using Ime1AccTile = TileLayout<R<2>, C<4>, R<4>, C<4>>;
using Ime2AccTile = TileLayout<R<2>, C<4>, R<8>, C<8>>;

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

// Pack B [n, k] (row-major by output channel n) into [nc, kc, nb, kb] (perm_inner=false)
// or [nc, kc, kb, nb] (perm_inner=true).
template <typename T>
void PackMatrixB(const std::vector<T> & src_nk,
                 int64_t                n,
                 int64_t                k,
                 int64_t                nb,
                 int64_t                kb,
                 bool                   perm_inner,
                 std::vector<T> &       dst) {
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
                    const int64_t inner = perm_inner ? (kr * nb + nr) : (nr * kb + kr);
                    dst[static_cast<size_t>((nci * kc + kci) * nb * kb + inner)] =
                        src_nk[static_cast<size_t>(row * k + col)];
                }
            }
        }
    }
}

// Extract a K-chunk [kci_begin, kci_begin + kc_local) from packed [outer, kc_total, inner_elems].
template <typename T>
std::vector<T> SlicePackedKChunk(const std::vector<T> & full,
                                 int64_t                outer_blocks,
                                 int64_t                kc_total,
                                 int64_t                kci_begin,
                                 int64_t                kc_local,
                                 int64_t                block_elems) {
    std::vector<T> chunk(static_cast<size_t>(outer_blocks * kc_local * block_elems), T{ 0 });
    for (int64_t o = 0; o < outer_blocks; ++o) {
        std::memcpy(chunk.data() + o * kc_local * block_elems, full.data() + (o * kc_total + kci_begin) * block_elems,
                    static_cast<size_t>(kc_local * block_elems) * sizeof(T));
    }
    return chunk;
}

template <typename T>
void PackDirectConvInputs(const std::vector<T> & feat_nhwc,
                          const std::vector<T> & w_ohwi,
                          int64_t                ih,
                          int64_t                iw,
                          int64_t                ic,
                          int64_t                oc,
                          int64_t                mb,
                          int64_t                nb,
                          int64_t                kb,
                          std::vector<T> &       feat_packed,
                          std::vector<T> &       w_packed) {
    const int64_t kc     = ic / kb;
    const int64_t wtiles = (iw + mb - 1) / mb;
    const int64_t nc     = (oc + nb - 1) / nb;
    feat_packed.assign(static_cast<size_t>(ih * wtiles * kc * mb * kb), T{ 0 });
    for (int64_t h = 0; h < ih; ++h) {
        for (int64_t wt = 0; wt < wtiles; ++wt) {
            for (int64_t kci = 0; kci < kc; ++kci) {
                for (int64_t mr = 0; mr < mb; ++mr) {
                    const int64_t iw_i = wt * mb + mr;
                    if (iw_i >= iw) {
                        continue;
                    }
                    for (int64_t kr = 0; kr < kb; ++kr) {
                        feat_packed[static_cast<size_t>((((h * wtiles + wt) * kc + kci) * mb + mr) * kb + kr)] =
                            feat_nhwc[static_cast<size_t>((h * iw + iw_i) * ic + kci * kb + kr)];
                    }
                }
            }
        }
    }
    w_packed.assign(static_cast<size_t>(nc * kc * 9 * nb * kb), T{ 0 });
    for (int64_t nci = 0; nci < nc; ++nci) {
        for (int64_t kci = 0; kci < kc; ++kci) {
            for (int64_t kh = 0; kh < 3; ++kh) {
                for (int64_t kw = 0; kw < 3; ++kw) {
                    for (int64_t nr = 0; nr < nb; ++nr) {
                        const int64_t oc_i = nci * nb + nr;
                        if (oc_i >= oc) {
                            continue;
                        }
                        for (int64_t kr = 0; kr < kb; ++kr) {
                            w_packed[static_cast<size_t>(
                                (((((nci * kc + kci) * 3 + kh) * 3 + kw) * nb + nr) * kb + kr))] =
                                w_ohwi[static_cast<size_t>(((oc_i * 3 + kh) * 3 + kw) * ic + kci * kb + kr)];
                        }
                    }
                }
            }
        }
    }
}

template <typename T>
std::vector<T> SliceDirectFeatureKChunk(const std::vector<T> & feat_packed,
                                        int64_t                ih,
                                        int64_t                wtiles,
                                        int64_t                kc_total,
                                        int64_t                kci_begin,
                                        int64_t                kc_local,
                                        int64_t                mb,
                                        int64_t                kb) {
    std::vector<T> out(static_cast<size_t>(ih * wtiles * kc_local * mb * kb), T{ 0 });
    for (int64_t h = 0; h < ih; ++h) {
        for (int64_t wt = 0; wt < wtiles; ++wt) {
            std::memcpy(out.data() + (h * wtiles + wt) * kc_local * mb * kb,
                        feat_packed.data() + ((h * wtiles + wt) * kc_total + kci_begin) * mb * kb,
                        static_cast<size_t>(kc_local * mb * kb) * sizeof(T));
        }
    }
    return out;
}

template <typename T>
void PackDirectConv1xNInputs(const std::vector<T> & feat_wc,
                             const std::vector<T> & w_owi,
                             int64_t                ow,
                             int64_t                kw,
                             int64_t                ic,
                             int64_t                oc,
                             int64_t                mb,
                             int64_t                nb,
                             int64_t                kb,
                             std::vector<T> &       feat_packed,
                             std::vector<T> &       w_packed,
                             int64_t &              wtiles_out) {
    const int64_t iw        = ow + kw - 1;
    const int64_t kc        = ic / kb;
    const int64_t out_wt    = (ow + mb - 1) / mb;
    const int64_t lookahead = (kw - 1 + mb - 1) / mb;
    const int64_t wtiles    = out_wt + lookahead;
    const int64_t nc        = (oc + nb - 1) / nb;
    wtiles_out              = wtiles;
    feat_packed.assign(static_cast<size_t>(wtiles * kc * mb * kb), T{ 0 });
    for (int64_t wt = 0; wt < wtiles; ++wt) {
        for (int64_t kci = 0; kci < kc; ++kci) {
            for (int64_t mr = 0; mr < mb; ++mr) {
                const int64_t iw_i = wt * mb + mr;
                if (iw_i >= iw) {
                    continue;
                }
                for (int64_t kr = 0; kr < kb; ++kr) {
                    feat_packed[static_cast<size_t>(((wt * kc + kci) * mb + mr) * kb + kr)] =
                        feat_wc[static_cast<size_t>(iw_i * ic + kci * kb + kr)];
                }
            }
        }
    }
    w_packed.assign(static_cast<size_t>(nc * kc * kw * nb * kb), T{ 0 });
    for (int64_t nci = 0; nci < nc; ++nci) {
        for (int64_t kci = 0; kci < kc; ++kci) {
            for (int64_t kwi = 0; kwi < kw; ++kwi) {
                for (int64_t nr = 0; nr < nb; ++nr) {
                    const int64_t oc_i = nci * nb + nr;
                    if (oc_i >= oc) {
                        continue;
                    }
                    for (int64_t kr = 0; kr < kb; ++kr) {
                        w_packed[static_cast<size_t>((((nci * kc + kci) * kw + kwi) * nb + nr) * kb + kr)] =
                            w_owi[static_cast<size_t>((oc_i * kw + kwi) * ic + kci * kb + kr)];
                    }
                }
            }
        }
    }
}

template <int64_t MB, int64_t NB, int64_t KB, typename Runner>
void VerifyDirectConv1xNI8(uint64_t                     arch,
                           SpeKernelArch                expected_arch,
                           const std::vector<int64_t> & widths,
                           Runner &&                    run_fn) {
    for (int64_t kw : { int64_t{ 3 }, int64_t{ 5 }, int64_t{ 7 }, int64_t{ 11 } }) {
        const auto acc_art = get_spe_direct_conv2d_kchunk_acc_function(
            arch, typeid(std::tuple<ConstPackedPtr<int8_t, Tile2D<MB, KB>>, ConstPackedPtr<int8_t, Tile2D<NB, KB>>>),
            { 1, static_cast<int>(kw) }, { 1, 1 });
        ASSERT_NE(acc_art.fn, nullptr) << "kw=" << kw;
        EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(expected_arch)) << "kw=" << kw;
        const auto fin_art = get_spe_dense_epilogue_finalize_function(
            arch, acc_art.acc_type, typeid(PackedPtr<int32_t, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
        ASSERT_NE(fin_art.fn, nullptr) << "kw=" << kw;

        for (int64_t W : widths) {
            constexpr int64_t OC     = NB + 5;
            const int64_t     kc     = 6;
            const int64_t     IC     = kc * KB;
            const int64_t     iw     = W + kw - 1;
            const int64_t     out_wt = (W + MB - 1) / MB;
            const int64_t     nc     = (OC + NB - 1) / NB;

            std::vector<int8_t> feat_wc(static_cast<size_t>(iw * IC)), w_owi(static_cast<size_t>(OC * kw * IC));
            for (size_t i = 0; i < feat_wc.size(); ++i) {
                feat_wc[i] = static_cast<int8_t>(static_cast<int>((i * 5 + kw) % 19) - 9);
            }
            for (size_t i = 0; i < w_owi.size(); ++i) {
                w_owi[i] = static_cast<int8_t>(static_cast<int>((i * 7 + kw * 3) % 17) - 8);
            }
            std::vector<int32_t> cols_sum(static_cast<size_t>(nc * NB), 0);
            for (int64_t oc = 0; oc < OC; ++oc) {
                cols_sum[static_cast<size_t>(oc)] = static_cast<int32_t>((oc % 7) * 11 - 21);
            }
            std::vector<int8_t> feat_packed, w_packed;
            int64_t             wtiles = 0;
            PackDirectConv1xNInputs(feat_wc, w_owi, W, kw, IC, OC, MB, NB, KB, feat_packed, w_packed, wtiles);

            const int64_t                tile_bytes   = acc_art.acc_tile_bytes;
            const std::array<int64_t, 3> acc_stride   = { out_wt * nc * tile_bytes, nc * tile_bytes, tile_bytes };
            const int64_t                split_stride = out_wt * nc * tile_bytes;
            const std::array<int64_t, 3> splits       = { 1, 2, 3 };
            std::vector<uint8_t>         partials(static_cast<size_t>(splits.size() * split_stride), 0);
            std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCD);
            spe_epilogue_params_t<float> ep{};
            ep.parameters.MMT4D.cols_sum          = cols_sum.data();
            ep.parameters.MMT4D.cols_sum_stride_0 = NB * 4;
            std::vector<int32_t> got_split(static_cast<size_t>(W * OC), 0), got_seq(static_cast<size_t>(W * OC), 0);

            run_fn([&]() {
                int64_t k_off = 0;
                for (size_t s = 0; s < splits.size(); ++s) {
                    const int64_t kc_l = splits[s];
                    auto          f_c  = SliceDirectFeatureKChunk(feat_packed, 1, wtiles, kc, k_off, kc_l, MB, KB);
                    auto          w_c  = SlicePackedKChunk(w_packed, nc, kc, k_off, kc_l, kw * NB * KB);
                    const std::array<int64_t, 3> f_st = { wtiles * kc_l * MB * KB, kc_l * MB * KB, MB * KB };
                    const std::array<int64_t, 4> w_st = { kc_l * kw * NB * KB, kw * NB * KB, kw * NB * KB, NB * KB };
                    acc_art.fn(f_c.data(), f_st, w_c.data(), w_st,
                               partials.data() + static_cast<int64_t>(s) * split_stride, acc_stride, 1, W, OC, kc_l,
                               true);
                    acc_art.fn(f_c.data(), f_st, w_c.data(), w_st, seq_acc.data(), acc_stride, 1, W, OC, kc_l, s == 0);
                    k_off += kc_l;
                }
                fin_art.fn(partials.data(), { acc_stride[1], acc_stride[2] }, split_stride,
                           static_cast<int64_t>(splits.size()), nullptr, { 0, 0 }, got_split.data(),
                           { MB * OC * 4, OC * 4 }, W, OC, 0, 0, &ep);
                fin_art.fn(seq_acc.data(), { acc_stride[1], acc_stride[2] }, 0, 1, nullptr, { 0, 0 }, got_seq.data(),
                           { MB * OC * 4, OC * 4 }, W, OC, 0, 0, &ep);
            });

            for (int64_t w = 0; w < W; ++w) {
                for (int64_t oc = 0; oc < OC; ++oc) {
                    int32_t expected = cols_sum[static_cast<size_t>(oc)];
                    for (int64_t kwi = 0; kwi < kw; ++kwi) {
                        for (int64_t ic = 0; ic < IC; ++ic) {
                            expected += static_cast<int32_t>(feat_wc[static_cast<size_t>((w + kwi) * IC + ic)]) *
                                        static_cast<int32_t>(w_owi[static_cast<size_t>((oc * kw + kwi) * IC + ic)]);
                        }
                    }
                    EXPECT_EQ(got_split[static_cast<size_t>(w * OC + oc)], expected)
                        << "Direct1D SplitIC kw=" << kw << " W=" << W << " w=" << w << " oc=" << oc;
                    EXPECT_EQ(got_seq[static_cast<size_t>(w * OC + oc)], expected)
                        << "Direct1D SeqIC kw=" << kw << " W=" << W << " w=" << w << " oc=" << oc;
                }
            }
        }
    }
}

TEST(SpeDenseKChunkTest, InventorySelectorsCoverTargetsAndRejectPrunedEpilogues) {
    const uint64_t k3_a100 = MakeArch(true, 2U, 128);
    const uint64_t k3_x100 = MakeArch(true, 1U, 32);
    const uint64_t k1_a60  = MakeArch(true, 1U, 32);
    const uint64_t k1_x60  = MakeArch(true, 0U, 32);
    const uint64_t scalar  = MakeArch(false, 0U, 0);

    const uint32_t all_caps = kSpeKernelRvv | kSpeKernelIme1 | kSpeKernelIme2;

    // IME2 selected on K3 A100 (VLEN=1024, ime=2).
    EXPECT_EQ(SelectSpeMmt4dKChunkAccNs(SpeKernelTarget(k3_a100, all_caps), static_cast<int>(SpeKernelDType::kFloat16),
                                        16, 32, 8, false)
                  .arch,
              SpeKernelArch::kIme2);
    EXPECT_EQ(SelectSpeMmt4dKChunkAccNs(SpeKernelTarget(k3_a100, all_caps), static_cast<int>(SpeKernelDType::kInt8), 16,
                                        32, 16, false)
                  .arch,
              SpeKernelArch::kIme2);
    EXPECT_EQ(SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget(k3_a100, all_caps),
                                               static_cast<int>(SpeKernelDType::kFloat16), 16, 32, 8, 3, 3, 1, 1)
                  .arch,
              SpeKernelArch::kIme2);
    EXPECT_EQ(SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget(k3_a100, all_caps),
                                               static_cast<int>(SpeKernelDType::kInt8), 16, 32, 16, 3, 3, 1, 1)
                  .arch,
              SpeKernelArch::kIme2);
    using Ime1I32Acc = ConstPackedPtr<int32_t, Ime1AccTile>;
    using Ime2F32Acc = ConstPackedPtr<float, Ime2AccTile>;
    using Ime2I32Acc = ConstPackedPtr<int32_t, Ime2AccTile>;
    using F16Out     = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;
    using F32Out     = PackedPtr<float, Tile2D<1, 1>>;
    using I8Out      = PackedPtr<int8_t, Tile2D<1, 1>>;
    using I32Out     = PackedPtr<int32_t, Tile2D<1, 1>>;
    static_assert(mlir::speir::is_layout_equivalent_v<Ime1AccTile, TileLayout<R<2>, C<4>, R<2>, R<2>, C<4>>>);
    static_assert(Ime1I32Acc::tile_r == 8 && Ime1I32Acc::tile_c == 16 && Ime1I32Acc::tile_bytes == 512);
    static_assert(mlir::speir::is_layout_equivalent_v<Ime2AccTile, TileLayout<R<2>, C<4>, R<2>, R<4>, C<8>>>);
    static_assert(Ime2F32Acc::tile_r == 16 && Ime2F32Acc::tile_c == 32 && Ime2F32Acc::tile_bytes == 2048);

    EXPECT_EQ(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(k3_a100, all_caps), typeid(Ime2F32Acc), typeid(F16Out),
                                               EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP)
                  .arch,
              SpeKernelArch::kIme2);

    // IME1 selected on K1 A60 & K3 X100 (VLEN=256, ime=1) for INT8 m8n16k8 MMT4D, DirectConv2D, and all 7 finalizes.
    for (uint64_t ime1_arch : { k1_a60, k3_x100 }) {
        EXPECT_EQ(SelectSpeMmt4dKChunkAccNs(SpeKernelTarget(ime1_arch, all_caps),
                                            static_cast<int>(SpeKernelDType::kInt8), 8, 16, 8, false)
                      .arch,
                  SpeKernelArch::kIme1);
        EXPECT_EQ(SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget(ime1_arch, all_caps),
                                                   static_cast<int>(SpeKernelDType::kInt8), 8, 16, 8, 3, 3, 1, 1)
                      .arch,
                  SpeKernelArch::kIme1);
        EXPECT_EQ(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(ime1_arch, all_caps), typeid(Ime1I32Acc),
                                                   typeid(I8Out), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
                      .arch,
                  SpeKernelArch::kIme1);
        EXPECT_EQ(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(ime1_arch, all_caps), typeid(Ime1I32Acc),
                                                   typeid(I8Out), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT)
                      .arch,
                  SpeKernelArch::kIme1);
        EXPECT_EQ(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(ime1_arch, all_caps), typeid(Ime1I32Acc),
                                                   typeid(F32Out), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
                      .arch,
                  SpeKernelArch::kIme1);
        EXPECT_EQ(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(ime1_arch, all_caps), typeid(Ime1I32Acc),
                                                   typeid(F32Out), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT)
                      .arch,
                  SpeKernelArch::kIme1);
        EXPECT_EQ(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(ime1_arch, all_caps), typeid(Ime1I32Acc),
                                                   typeid(F16Out), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
                      .arch,
                  SpeKernelArch::kIme1);
        EXPECT_EQ(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(ime1_arch, all_caps), typeid(Ime1I32Acc),
                                                   typeid(F16Out), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT)
                      .arch,
                  SpeKernelArch::kIme1);
        EXPECT_EQ(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(ime1_arch, all_caps), typeid(Ime1I32Acc),
                                                   typeid(I32Out), EPILOGUE_TYPE_NONE)
                      .arch,
                  SpeKernelArch::kIme1);
    }

    // RVV selected on K3 X100 / K1 X60 for FP32/FP16 perm_inner=true and fused im2col.
    EXPECT_EQ(SelectSpeMmt4dKChunkAccNs(SpeKernelTarget(k3_x100, all_caps), static_cast<int>(SpeKernelDType::kFloat32),
                                        8, 16, 8, true)
                  .arch,
              SpeKernelArch::kRvv);
    EXPECT_EQ(SelectSpeMmt4dKChunkAccNs(SpeKernelTarget(k1_x60, all_caps), static_cast<int>(SpeKernelDType::kFloat16),
                                        8, 16, 8, true)
                  .arch,
              SpeKernelArch::kRvv);
    EXPECT_EQ(SelectSpeIm2colPackKSlice2dNs(SpeKernelTarget(k3_a100, all_caps),
                                            static_cast<int>(SpeKernelDType::kFloat16), 16, 8)
                  .arch,
              SpeKernelArch::kRvv);
    EXPECT_EQ(SelectSpeIm2colPackKSlice3dNs(SpeKernelTarget(k3_a100, all_caps),
                                            static_cast<int>(SpeKernelDType::kFloat16), 16, 8)
                  .arch,
              SpeKernelArch::kRvv);
    EXPECT_EQ(
        SelectSpeIm2colPackKSlice3dNs(SpeKernelTarget(scalar, 0U), static_cast<int>(SpeKernelDType::kInt8), 16, 16)
            .arch,
        SpeKernelArch::kScalar);

    // 1x{3,5,7,11} s1 DirectConv1D INT8 selectors across IME2 (16x32x16), IME1 (8x16x8), and Scalar.
    for (int kw : { 3, 5, 7, 11 }) {
        EXPECT_EQ(SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget(k3_a100, all_caps),
                                                   static_cast<int>(SpeKernelDType::kInt8), 16, 32, 16, 1, kw, 1, 1)
                      .arch,
                  SpeKernelArch::kIme2);
        EXPECT_EQ(SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget(k1_a60, all_caps),
                                                   static_cast<int>(SpeKernelDType::kInt8), 8, 16, 8, 1, kw, 1, 1)
                      .arch,
                  SpeKernelArch::kIme1);
        EXPECT_EQ(SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget(scalar, 0U), static_cast<int>(SpeKernelDType::kInt8),
                                                   16, 32, 16, 1, kw, 1, 1)
                      .arch,
                  SpeKernelArch::kScalar);
        EXPECT_EQ(SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget(scalar, 0U), static_cast<int>(SpeKernelDType::kInt8),
                                                   8, 16, 8, 1, kw, 1, 1)
                      .arch,
                  SpeKernelArch::kScalar);
    }

    // K1 X60 (no IME1) falls back cleanly to scalar for INT8 m8n16k8.
    EXPECT_EQ(SelectSpeMmt4dKChunkAccNs(SpeKernelTarget(k1_x60, all_caps), static_cast<int>(SpeKernelDType::kInt8), 8,
                                        16, 8, false)
                  .arch,
              SpeKernelArch::kScalar);

    // Scalar fallback when capabilities omit RVV/IME1/IME2.
    EXPECT_EQ(SelectSpeMmt4dKChunkAccNs(SpeKernelTarget(scalar, 0U), static_cast<int>(SpeKernelDType::kFloat16), 16, 32,
                                        8, false)
                  .arch,
              SpeKernelArch::kScalar);

    // Unsupported DirectConv geometry rejected.
    EXPECT_THROW(SelectSpeDirectConv2dKChunkAccNs(SpeKernelTarget(k3_a100, all_caps),
                                                  static_cast<int>(SpeKernelDType::kFloat16), 16, 32, 8, 5, 5, 1, 1),
                 std::invalid_argument);
    // Finalize layout mismatch rejected (both selector and type-safe getter).
    EXPECT_THROW(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(scalar, 0U), typeid(Ime2F32Acc), typeid(F16Out),
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(scalar, 0U), typeid(Ime1I32Acc), typeid(I8Out),
                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                 std::invalid_argument);
    EXPECT_NE(std::type_index(typeid(Ime1I32Acc)), std::type_index(typeid(ConstPackedPtr<int32_t, Tile2D<8, 16>>)));
    EXPECT_NE(std::type_index(typeid(Ime2F32Acc)), std::type_index(typeid(ConstPackedPtr<float, Tile2D<16, 32>>)));
    EXPECT_EQ(
        (get_spe_dense_epilogue_finalize_function<Ime2F32Acc, F16Out>(scalar, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP).fn),
        nullptr);
    EXPECT_EQ(
        (get_spe_dense_epilogue_finalize_function<Ime1I32Acc, I8Out>(scalar, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
             .fn),
        nullptr);
    // Physically equivalent folded spellings canonicalize to the same finalize entry.
    EXPECT_EQ(
        (get_spe_dense_epilogue_finalize_function<
             PackedPtr<float, TileLayout<R<2>, C<4>, R<2>, R<4>, C<8>>, RowMajor, 64>, F16Out>(
             k3_a100, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP)
             .fn),
        (get_spe_dense_epilogue_finalize_function<Ime2F32Acc, F16Out>(k3_a100, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP).fn));
    EXPECT_EQ(
        (get_spe_dense_epilogue_finalize_function<
             PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<2>, R<2>, C<4>>, RowMajor, 64>, I8Out>(
             k1_a60, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
             .fn),
        (get_spe_dense_epilogue_finalize_function<Ime1I32Acc, I8Out>(k1_a60, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT)
             .fn));

    // Pruned epilogues must be rejected across scalar, RVV, IME1, and IME2.
    for (uint64_t pruned_f : { EPILOGUE_TYPE_MULSCALAR, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP,
                               EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP }) {
        EXPECT_THROW(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(k3_a100, all_caps), typeid(Ime2F32Acc),
                                                      typeid(F16Out), pruned_f),
                     std::invalid_argument);
        EXPECT_THROW(
            SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(scalar, 0U), typeid(ConstPackedPtr<float, Tile2D<16, 32>>),
                                             typeid(F16Out), pruned_f),
            std::invalid_argument);
        EXPECT_EQ(
            (get_spe_dense_epilogue_finalize_function<ConstPackedPtr<float, Tile2D<16, 32>>, F16Out>(scalar, pruned_f)
                 .fn),
            nullptr);
    }
    for (uint64_t pruned_q :
         { EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP_REQUANT, EPILOGUE_TYPE_ADD_BIAS_SWISH_MINMAXCLIP_REQUANT }) {
        EXPECT_THROW(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(k3_a100, all_caps), typeid(Ime2I32Acc),
                                                      typeid(I8Out), pruned_q),
                     std::invalid_argument);
        EXPECT_THROW(SelectSpeDenseEpilogueFinalizeNs(SpeKernelTarget(k1_a60, all_caps), typeid(Ime1I32Acc),
                                                      typeid(I8Out), pruned_q),
                     std::invalid_argument);
        EXPECT_EQ(
            (get_spe_dense_epilogue_finalize_function<ConstPackedPtr<int32_t, Tile2D<16, 32>>, I8Out>(scalar, pruned_q)
                 .fn),
            nullptr);
    }
}

TEST(SpeDenseKChunkTest, ScalarMmt4dFp32SeqKAndSplitKMatchUpstream) {
    constexpr int64_t M = 19, N = 37, K = 73;
    constexpr int64_t mb = 8, nb = 16, kb = 8;
    const int64_t     mc = (M + mb - 1) / mb;
    const int64_t     nc = (N + nb - 1) / nb;
    const int64_t     kc = (K + kb - 1) / kb;

    std::vector<float> a_raw(M * K), b_raw(N * K), bias(nc * nb, 0.0f);
    for (size_t i = 0; i < a_raw.size(); ++i) {
        a_raw[i] = static_cast<float>(static_cast<int>(i * 17 % 23) - 11) * 0.125f;
    }
    for (size_t i = 0; i < b_raw.size(); ++i) {
        b_raw[i] = static_cast<float>(static_cast<int>(i * 13 % 19) - 9) * 0.0625f;
    }
    for (int64_t i = 0; i < N; ++i) {
        bias[i] = -0.3f + 0.05f * static_cast<float>(i % 7);
    }

    std::vector<float> a_pack, b_pack;
    PackMatrixA(a_raw, M, K, mb, kb, a_pack);
    PackMatrixB(b_raw, N, K, nb, kb, true, b_pack);

    std::vector<float>           ref(M * N, 0.0f);
    spe_epilogue_params_t<float> ep{};
    ep.parameters.AddBias.bias           = bias.data();
    ep.parameters.AddBias.bias_stride_0  = nb * static_cast<int64_t>(sizeof(float));
    ep.parameters.MinMaxClip.f_min_value = -1.5f;
    ep.parameters.MinMaxClip.f_max_value = 2.5f;

    using LhsV = ConstPackedPtr<float, Tile2D<mb, kb>>;
    using RhsV = ConstPackedPtr<float, Tile2D_T<nb, kb>>;
    using AccV = PackedPtr<float, Tile2D<mb, nb>>;
    using CAcc = ConstPackedPtr<float, Tile2D<mb, nb>>;
    using OutV = PackedPtr<float, Tile2D<1, 1>>;

    const std::array<int64_t, 2> out_stride = { mb * N * static_cast<int64_t>(sizeof(float)),
                                                N * static_cast<int64_t>(sizeof(float)) };
    mlir::speir::spekernel::scalar::spe_mmt4d_v2<LhsV, RhsV, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
        LhsV(a_pack.data()),
        { kc * mb * kb * static_cast<int64_t>(sizeof(float)), mb * kb * static_cast<int64_t>(sizeof(float)) },
        RhsV(b_pack.data()),
        { kc * nb * kb * static_cast<int64_t>(sizeof(float)), nb * kb * static_cast<int64_t>(sizeof(float)) },
        OutV(ref.data()), out_stride, M, N, K, 0, 0, &ep);

    // SeqK across 4 uneven chunks: kc = 10 -> [3, 3, 2, 2].
    const int64_t                tile_bytes      = mb * nb * static_cast<int64_t>(sizeof(float));
    const std::array<int64_t, 2> acc_tile_stride = { nc * tile_bytes, tile_bytes };
    std::vector<uint8_t>         acc(static_cast<size_t>(mc * nc * tile_bytes), 0xCC);
    const std::array<int64_t, 4> chunks = { 3, 3, 2, 2 };
    int64_t                      k_off  = 0;
    for (size_t c = 0; c < chunks.size(); ++c) {
        auto a_c = SlicePackedKChunk(a_pack, mc, kc, k_off, chunks[c], mb * kb);
        auto b_c = SlicePackedKChunk(b_pack, nc, kc, k_off, chunks[c], nb * kb);
        scalar::spe_mmt4d_kchunk_acc(LhsV(a_c.data()), { chunks[c] * mb * kb * 4, mb * kb * 4 }, RhsV(b_c.data()),
                                     { chunks[c] * nb * kb * 4, nb * kb * 4 },
                                     AccV::from_raw(static_cast<void *>(acc.data())), acc_tile_stride, M, N, chunks[c],
                                     c == 0);
        k_off += chunks[c];
    }
    std::vector<float> seq_out(M * N, -99.0f);
    scalar::spe_dense_epilogue_finalize<CAcc, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
        CAcc::from_raw(static_cast<const void *>(acc.data())), acc_tile_stride, 0, 1,
        ConstPackedPtr<float, Tile2D<1, 1>>(nullptr), { 0, 0 }, OutV(seq_out.data()), out_stride, M, N, 0, 0, &ep);
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(seq_out[i], ref[i], 1e-5f) << "SeqK mismatch at " << i;
    }

    // SplitK with 4 splits.
    const int64_t        split_stride = mc * nc * tile_bytes;
    std::vector<uint8_t> partials(static_cast<size_t>(chunks.size() * split_stride), 0xAB);
    k_off = 0;
    for (size_t s = 0; s < chunks.size(); ++s) {
        auto a_c = SlicePackedKChunk(a_pack, mc, kc, k_off, chunks[s], mb * kb);
        auto b_c = SlicePackedKChunk(b_pack, nc, kc, k_off, chunks[s], nb * kb);
        scalar::spe_mmt4d_kchunk_acc(
            LhsV(a_c.data()), { chunks[s] * mb * kb * 4, mb * kb * 4 }, RhsV(b_c.data()),
            { chunks[s] * nb * kb * 4, nb * kb * 4 },
            AccV::from_raw(static_cast<void *>(partials.data() + static_cast<int64_t>(s) * split_stride)),
            acc_tile_stride, M, N, chunks[s], true);
        k_off += chunks[s];
    }
    std::vector<float> split_out(M * N, -99.0f);
    scalar::spe_dense_epilogue_finalize<CAcc, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
        CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
        static_cast<int64_t>(chunks.size()), ConstPackedPtr<float, Tile2D<1, 1>>(nullptr), { 0, 0 },
        OutV(split_out.data()), out_stride, M, N, 0, 0, &ep);
    for (size_t i = 0; i < ref.size(); ++i) {
        EXPECT_NEAR(split_out[i], ref[i], 1e-5f) << "SplitK mismatch at " << i;
    }

    // Residual add (both in-place out_rhs==out and out-of-place pitched out_rhs!=out) vs upstream spe_mmt4d_add_v2.
    {
        const int64_t      rhs_pitch = N + 9;
        std::vector<float> ref_add(M * N, 0.0f), got_ip(M * N, 0.0f), got_oop(M * N, -77.0f);
        std::vector<float> rhs_pitched(static_cast<size_t>(M * rhs_pitch), 99.0f);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                const float v                  = static_cast<float>(static_cast<int>((r * N + c) * 5 % 19) - 9) * 0.25f;
                got_ip[r * N + c]              = v;
                rhs_pitched[r * rhs_pitch + c] = v;
            }
        }
        const std::vector<float>     rhs_orig   = rhs_pitched;
        const std::array<int64_t, 2> rhs_stride = { mb * rhs_pitch * 4, rhs_pitch * 4 };
        mlir::speir::spekernel::scalar::spe_mmt4d_add_v2<LhsV, RhsV, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
            LhsV(a_pack.data()), { kc * mb * kb * 4, mb * kb * 4 }, RhsV(b_pack.data()),
            { kc * nb * kb * 4, nb * kb * 4 }, ConstPackedPtr<float, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
            OutV(ref_add.data()), out_stride, M, N, K, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(chunks.size()), ConstPackedPtr<float, Tile2D<1, 1>>(got_ip.data()), out_stride,
            OutV(got_ip.data()), out_stride, M, N, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(chunks.size()), ConstPackedPtr<float, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
            OutV(got_oop.data()), out_stride, M, N, 0, 0, &ep);
        for (size_t i = 0; i < ref_add.size(); ++i) {
            EXPECT_NEAR(got_ip[i], ref_add[i], 1e-5f) << "Scalar FP32 in-place add mismatch at " << i;
            EXPECT_NEAR(got_oop[i], ref_add[i], 1e-5f) << "Scalar FP32 out-of-place add mismatch at " << i;
        }
        EXPECT_EQ(rhs_pitched, rhs_orig);
    }
}

template <typename Runner>
void VerifyFp16CancellationAndHpBias(uint64_t arch, SpeKernelArch expected_arch, Runner && run_fn) {
    // Part 1: Partials +4097.0 and -4096.0 (4097 is NOT representable in FP16, where ULP=4 -> 4096).
    // Intermediate FP16 rounding would cancel to 0.0 instead of exact 1.0!
    constexpr int64_t M = 17, N = 35, K = 32;
    constexpr int64_t mb = 16, nb = 32, kb = 8;
    const int64_t     mc = (M + mb - 1) / mb;
    const int64_t     nc = (N + nb - 1) / nb;
    const int64_t     kc = K / kb;  // 4

    std::vector<_spe_fp16_> a_raw(M * K, static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_> b_raw(N * K, static_cast<_spe_fp16_>(0.0f));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < 15; ++k) {
            a_raw[m * K + k] = static_cast<_spe_fp16_>(16.0f);
        }
        a_raw[m * K + 15] = static_cast<_spe_fp16_>(257.0f);  // exact in FP16
        for (int64_t k = 16; k < 32; ++k) {
            a_raw[m * K + k] = static_cast<_spe_fp16_>(-16.0f);
        }
    }
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < 15; ++k) {
            b_raw[n * K + k] = static_cast<_spe_fp16_>(16.0f);  // 15 * 256 = 3840
        }
        b_raw[n * K + 15] = static_cast<_spe_fp16_>(1.0f);      // +257 => split 0 = +4097.0
        for (int64_t k = 16; k < 32; ++k) {
            b_raw[n * K + k] = static_cast<_spe_fp16_>(16.0f);  // 16 * -256 => split 1 = -4096.0
        }
    }
    std::vector<_spe_fp16_> a_pack, b_pack;
    PackMatrixA(a_raw, M, K, mb, kb, a_pack);
    PackMatrixB(b_raw, N, K, nb, kb, false, b_pack);

    using LhsV         = ConstPackedPtr<_spe_fp16_, Tile2D<mb, kb>>;
    using RhsV         = ConstPackedPtr<_spe_fp16_, Tile2D<nb, kb>>;
    const auto acc_art = get_spe_mmt4d_kchunk_acc_function<LhsV, RhsV>(arch);
    ASSERT_NE(acc_art.fn, nullptr);
    EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(expected_arch));
    const int64_t                tile_bytes      = acc_art.acc_tile_bytes;
    const std::array<int64_t, 2> acc_tile_stride = { nc * tile_bytes, tile_bytes };
    const int64_t                split_stride    = mc * nc * tile_bytes;

    const auto fin_none = get_spe_dense_epilogue_finalize_function(
        arch, acc_art.acc_type, typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
    ASSERT_NE(fin_none.fn, nullptr);
    EXPECT_EQ(fin_none.arch, static_cast<uint8_t>(expected_arch));

    // Part 1: 2 splits of kc=2 each (+4097.0 and -4096.0 -> exact +1.0) AND SeqK (init_zero=false).
    std::vector<uint8_t>         partials(static_cast<size_t>(2 * split_stride), 0);
    std::vector<uint8_t>         seq_cancel(static_cast<size_t>(split_stride), 0xCC);
    std::vector<_spe_fp16_>      out_cancel(M * N, static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_>      out_seq_cancel(M * N, static_cast<_spe_fp16_>(0.0f));
    const std::array<int64_t, 2> out_stride = { mb * N * 2, N * 2 };

    auto a_s0 = SlicePackedKChunk(a_pack, mc, kc, 0, 2, mb * kb);
    auto b_s0 = SlicePackedKChunk(b_pack, nc, kc, 0, 2, nb * kb);
    auto a_s1 = SlicePackedKChunk(a_pack, mc, kc, 2, 2, mb * kb);
    auto b_s1 = SlicePackedKChunk(b_pack, nc, kc, 2, 2, nb * kb);

    // Part 2 inputs: HP bias rounding boundary (`EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP`).
    // FP32 acc = 2048.75f narrows to FP16 2048.0h FIRST, then +0.75h -> 2048.75 -> 2048.0h.
    // (Adding bias in FP32 before narrowing would yield 2048.75 + 0.75 = 2049.5 -> 2050.0h!)
    std::vector<_spe_fp16_> a_hp_raw(M * K, static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_> b_hp_raw(N * K, static_cast<_spe_fp16_>(0.0f));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < 8; ++k) {
            a_hp_raw[m * K + k] = static_cast<_spe_fp16_>(16.0f);
        }
        a_hp_raw[m * K + 8] = static_cast<_spe_fp16_>(0.75f);
    }
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < 8; ++k) {
            b_hp_raw[n * K + k] = static_cast<_spe_fp16_>(16.0f);  // 8 * 256 = 2048.0
        }
        b_hp_raw[n * K + 8] = static_cast<_spe_fp16_>(1.0f);       // +0.75 => 2048.75f
    }
    std::vector<_spe_fp16_> a_hp_pack, b_hp_pack;
    PackMatrixA(a_hp_raw, M, K, mb, kb, a_hp_pack);
    PackMatrixB(b_hp_raw, N, K, nb, kb, false, b_hp_pack);
    auto a0 = SlicePackedKChunk(a_hp_pack, mc, kc, 0, 1, mb * kb);
    auto b0 = SlicePackedKChunk(b_hp_pack, nc, kc, 0, 1, nb * kb);
    auto a1 = SlicePackedKChunk(a_hp_pack, mc, kc, 1, 1, mb * kb);
    auto b1 = SlicePackedKChunk(b_hp_pack, nc, kc, 1, 1, nb * kb);

    std::vector<_spe_fp16_>      hp_bias(nc * nb, static_cast<_spe_fp16_>(0.75f));
    spe_epilogue_params_t<float> ep_hp{};
    ep_hp.parameters.AddBias.bias           = reinterpret_cast<float *>(hp_bias.data());
    ep_hp.parameters.AddBias.bias_stride_0  = nb * static_cast<int64_t>(sizeof(_spe_fp16_));
    ep_hp.parameters.MinMaxClip.f_min_value = -4096.0f;
    ep_hp.parameters.MinMaxClip.f_max_value = 4096.0f;

    const auto fin_hp = get_spe_dense_epilogue_finalize_function(
        arch, acc_art.acc_type, typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>), EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP);
    ASSERT_NE(fin_hp.fn, nullptr);
    EXPECT_EQ(fin_hp.arch, static_cast<uint8_t>(expected_arch));

    std::vector<uint8_t>    acc_hp(static_cast<size_t>(split_stride), 0);
    std::vector<uint8_t>    partials_hp(static_cast<size_t>(2 * split_stride), 0);
    std::vector<_spe_fp16_> out_hp_seq(M * N, static_cast<_spe_fp16_>(0.0f));
    std::vector<_spe_fp16_> out_hp_split(M * N, static_cast<_spe_fp16_>(0.0f));

    run_fn([&]() {
        // Cancellation: SplitK + SeqK.
        acc_art.fn(a_s0.data(), { 2 * mb * kb * 2, mb * kb * 2 }, b_s0.data(), { 2 * nb * kb * 2, nb * kb * 2 },
                   partials.data(), acc_tile_stride, M, N, 2, true);
        acc_art.fn(a_s1.data(), { 2 * mb * kb * 2, mb * kb * 2 }, b_s1.data(), { 2 * nb * kb * 2, nb * kb * 2 },
                   partials.data() + split_stride, acc_tile_stride, M, N, 2, true);
        fin_none.fn(partials.data(), acc_tile_stride, split_stride, 2, nullptr, { 0, 0 }, out_cancel.data(), out_stride,
                    M, N, 0, 0, nullptr);

        acc_art.fn(a_s0.data(), { 2 * mb * kb * 2, mb * kb * 2 }, b_s0.data(), { 2 * nb * kb * 2, nb * kb * 2 },
                   seq_cancel.data(), acc_tile_stride, M, N, 2, true);
        acc_art.fn(a_s1.data(), { 2 * mb * kb * 2, mb * kb * 2 }, b_s1.data(), { 2 * nb * kb * 2, nb * kb * 2 },
                   seq_cancel.data(), acc_tile_stride, M, N, 2, false);
        fin_none.fn(seq_cancel.data(), acc_tile_stride, 0, 1, nullptr, { 0, 0 }, out_seq_cancel.data(), out_stride, M,
                    N, 0, 0, nullptr);

        // HP bias boundary: SeqK (init_zero=false) + SplitK (split_count=2).
        acc_art.fn(a0.data(), { mb * kb * 2, mb * kb * 2 }, b0.data(), { nb * kb * 2, nb * kb * 2 }, acc_hp.data(),
                   acc_tile_stride, M, N, 1, true);
        acc_art.fn(a1.data(), { mb * kb * 2, mb * kb * 2 }, b1.data(), { nb * kb * 2, nb * kb * 2 }, acc_hp.data(),
                   acc_tile_stride, M, N, 1, false);
        fin_hp.fn(acc_hp.data(), acc_tile_stride, 0, 1, nullptr, { 0, 0 }, out_hp_seq.data(), out_stride, M, N, 0, 0,
                  &ep_hp);

        acc_art.fn(a0.data(), { mb * kb * 2, mb * kb * 2 }, b0.data(), { nb * kb * 2, nb * kb * 2 }, partials_hp.data(),
                   acc_tile_stride, M, N, 1, true);
        acc_art.fn(a1.data(), { mb * kb * 2, mb * kb * 2 }, b1.data(), { nb * kb * 2, nb * kb * 2 },
                   partials_hp.data() + split_stride, acc_tile_stride, M, N, 1, true);
        fin_hp.fn(partials_hp.data(), acc_tile_stride, split_stride, 2, nullptr, { 0, 0 }, out_hp_split.data(),
                  out_stride, M, N, 0, 0, &ep_hp);
    });

    for (int64_t i = 0; i < M * N; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(out_cancel[i]), 1.0f);
        EXPECT_FLOAT_EQ(static_cast<float>(out_seq_cancel[i]), 1.0f);
        EXPECT_FLOAT_EQ(static_cast<float>(out_hp_seq[i]), 2048.0f);
        EXPECT_FLOAT_EQ(static_cast<float>(out_hp_split[i]), 2048.0f);
    }
}

TEST(SpeDenseKChunkTest, Fp16CancellationAndHpBiasRoundingPreserveSingleShotSemantics) {
    VerifyFp16CancellationAndHpBias(0, SpeKernelArch::kScalar, [](auto && f) { f(); });
}

TEST(SpeDenseKChunkTest, ScalarMmt4dInt8AllRetainedEpiloguesMatchUpstreamBitExact) {
    constexpr int64_t M = 19, N = 39, K = 80;
    constexpr int64_t mb = 16, nb = 32, kb = 16;
    const int64_t     mc = (M + mb - 1) / mb;
    const int64_t     nc = (N + nb - 1) / nb;
    const int64_t     kc = K / kb;  // 5

    std::vector<int8_t> a_raw(M * K), b_raw(N * K);
    for (size_t i = 0; i < a_raw.size(); ++i) {
        a_raw[i] = static_cast<int8_t>(static_cast<int>(i * 7 % 29) - 14);
    }
    for (size_t i = 0; i < b_raw.size(); ++i) {
        b_raw[i] = static_cast<int8_t>(static_cast<int>(i * 11 % 23) - 11);
    }
    std::vector<int8_t> a_pack, b_pack;
    PackMatrixA(a_raw, M, K, mb, kb, a_pack);
    PackMatrixB(b_raw, N, K, nb, kb, false, b_pack);

    std::vector<int32_t> cols_sum(nc * nb, 0), rows_sum(mc * mb, 0);
    std::vector<float>   scales(nc * nb, 0.0f), bias(nc * nb, 0.0f);
    for (int64_t i = 0; i < N; ++i) {
        cols_sum[i] = static_cast<int32_t>((i % 9) * 13 - 40);
        scales[i]   = 0.004f + 0.0003f * static_cast<float>(i % 7);
        bias[i]     = -0.5f + 0.1f * static_cast<float>(i % 11);
    }
    for (int64_t i = 0; i < M; ++i) {
        rows_sum[i] = static_cast<int32_t>((i % 5) * 17 - 30);
    }

    using LhsV = ConstPackedPtr<int8_t, Tile2D<mb, kb>>;
    using RhsV = ConstPackedPtr<int8_t, Tile2D<nb, kb>>;
    using AccV = PackedPtr<int32_t, Tile2D<mb, nb>>;
    using CAcc = ConstPackedPtr<int32_t, Tile2D<mb, nb>>;

    // Accumulate BOTH SplitK (3 splits: [2, 2, 1]) and SeqK (init_zero=true, false, false).
    const int64_t                tile_bytes      = mb * nb * 4;
    const std::array<int64_t, 2> acc_tile_stride = { nc * tile_bytes, tile_bytes };
    const int64_t                split_stride    = mc * nc * tile_bytes;
    const std::array<int64_t, 3> splits          = { 2, 2, 1 };
    std::vector<uint8_t>         partials(static_cast<size_t>(splits.size() * split_stride), 0);
    std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCC);
    int64_t                      k_off = 0;
    for (size_t s = 0; s < splits.size(); ++s) {
        auto a_c = SlicePackedKChunk(a_pack, mc, kc, k_off, splits[s], mb * kb);
        auto b_c = SlicePackedKChunk(b_pack, nc, kc, k_off, splits[s], nb * kb);
        scalar::spe_mmt4d_kchunk_acc(
            LhsV(a_c.data()), { splits[s] * mb * kb, mb * kb }, RhsV(b_c.data()), { splits[s] * nb * kb, nb * kb },
            AccV::from_raw(static_cast<void *>(partials.data() + static_cast<int64_t>(s) * split_stride)),
            acc_tile_stride, M, N, splits[s], true);
        scalar::spe_mmt4d_kchunk_acc(
            LhsV(a_c.data()), { splits[s] * mb * kb, mb * kb }, RhsV(b_c.data()), { splits[s] * nb * kb, nb * kb },
            AccV::from_raw(static_cast<void *>(seq_acc.data())), acc_tile_stride, M, N, splits[s], s == 0);
        k_off += splits[s];
    }

    spe_epilogue_params_t<float> ep{};
    ep.parameters.MMT4D.cols_sum                   = cols_sum.data();
    ep.parameters.MMT4D.cols_sum_stride_0          = nb * 4;
    ep.parameters.MMT4D.rows_sum                   = rows_sum.data();
    ep.parameters.MMT4D.rows_sum_stride_0          = mb * 4;
    ep.parameters.ReQuantAndDeQuant.scale          = scales.data();
    ep.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * 4;
    ep.parameters.ReQuantAndDeQuant.zero_point     = -7;
    ep.parameters.AddBias.bias                     = bias.data();
    ep.parameters.AddBias.bias_stride_0            = nb * 4;
    ep.parameters.MinMaxClip.min_value             = -120;
    ep.parameters.MinMaxClip.max_value             = 120;
    ep.parameters.MinMaxClip.f_min_value           = -3.0f;
    ep.parameters.MinMaxClip.f_max_value           = 4.0f;
    ep.parameters.InplaceAddOrMul.rhs_scale        = 0.05f;
    ep.parameters.InplaceAddOrMul.rhs_zero_point   = 3;
    ep.parameters.InplaceAddOrMul.out_scale        = 8.0f;
    ep.parameters.InplaceAddOrMul.out_zero_point   = -5;

    // 1. REQUANT -> int8_t (SeqK + SplitK bit-exact vs upstream).
    {
        std::vector<int8_t>          ref(M * N, 0), got_split(M * N, 0), got_seq(M * N, 0);
        const std::array<int64_t, 2> out_stride = { mb * N, N };
        mlir::speir::spekernel::scalar::spe_mmt4d_quantize_v2<LhsV, RhsV, PackedPtr<int8_t, Tile2D<1, 1>>,
                                                              EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
            PackedPtr<int8_t, Tile2D<1, 1>>(ref.data()), out_stride, M, N, K, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<int8_t, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<int8_t, Tile2D<1, 1>>(nullptr), { 0, 0 },
            PackedPtr<int8_t, Tile2D<1, 1>>(got_split.data()), out_stride, M, N, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<int8_t, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            CAcc::from_raw(static_cast<const void *>(seq_acc.data())), acc_tile_stride, 0, 1,
            ConstPackedPtr<int8_t, Tile2D<1, 1>>(nullptr), { 0, 0 }, PackedPtr<int8_t, Tile2D<1, 1>>(got_seq.data()),
            out_stride, M, N, 0, 0, &ep);
        EXPECT_EQ(got_split, ref);
        EXPECT_EQ(got_seq, ref);
    }

    // 2. REQUANT + residual add -> int8_t (both in-place out_rhs==out AND out-of-place pitched out_rhs!=out).
    {
        std::vector<int8_t> ref(M * N, -77), got_inplace(M * N), got_oop(M * N, -77);
        const int64_t       rhs_pitch = N + 13;
        std::vector<int8_t> rhs_pitched(static_cast<size_t>(M * rhs_pitch), 99);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                const auto v                   = static_cast<int8_t>(static_cast<int>((r * N + c) * 3 % 31) - 15);
                got_inplace[r * N + c]         = v;
                rhs_pitched[r * rhs_pitch + c] = v;
            }
        }
        const std::vector<int8_t>    rhs_pitched_orig = rhs_pitched;
        const std::array<int64_t, 2> out_stride       = { mb * N, N };
        const std::array<int64_t, 2> rhs_stride       = { mb * rhs_pitch, rhs_pitch };
        mlir::speir::spekernel::scalar::spe_mmt4d_add_quantize_v2<LhsV, RhsV, PackedPtr<int8_t, Tile2D<1, 1>>,
                                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
            ConstPackedPtr<int8_t, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
            PackedPtr<int8_t, Tile2D<1, 1>>(ref.data()), out_stride, M, N, K, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<int8_t, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<int8_t, Tile2D<1, 1>>(got_inplace.data()), out_stride,
            PackedPtr<int8_t, Tile2D<1, 1>>(got_inplace.data()), out_stride, M, N, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<int8_t, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<int8_t, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
            PackedPtr<int8_t, Tile2D<1, 1>>(got_oop.data()), out_stride, M, N, 0, 0, &ep);
        EXPECT_EQ(got_inplace, ref);
        EXPECT_EQ(got_oop, ref);
        EXPECT_EQ(rhs_pitched, rhs_pitched_orig);
    }

    // 3. DEQUANT -> float (plain + in-place/out-of-place residual add, exact vs upstream).
    {
        std::vector<float>           ref(M * N, 0.0f), got(M * N, 0.0f);
        const std::array<int64_t, 2> out_stride = { mb * N * 4, N * 4 };
        mlir::speir::spekernel::scalar::spe_mmt4d_quantize_v2<LhsV, RhsV, PackedPtr<float, Tile2D<1, 1>>,
                                                              EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
            PackedPtr<float, Tile2D<1, 1>>(ref.data()), out_stride, M, N, K, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<float, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<float, Tile2D<1, 1>>(nullptr), { 0, 0 },
            PackedPtr<float, Tile2D<1, 1>>(got.data()), out_stride, M, N, 0, 0, &ep);
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_FLOAT_EQ(got[i], ref[i]);
        }

        const int64_t      rhs_pitch = N + 7;
        std::vector<float> ref_add(M * N, 0.0f), got_ip(M * N, 0.0f), got_oop(M * N, -77.0f);
        std::vector<float> rhs_pitched(static_cast<size_t>(M * rhs_pitch), 99.0f);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                const float v     = static_cast<float>(static_cast<int>((r * N + c) * 5 % 23) - 11) * 0.25f;
                got_ip[r * N + c] = v;
                rhs_pitched[r * rhs_pitch + c] = v;
            }
        }
        const std::vector<float>     rhs_orig   = rhs_pitched;
        const std::array<int64_t, 2> rhs_stride = { mb * rhs_pitch * 4, rhs_pitch * 4 };
        mlir::speir::spekernel::scalar::spe_mmt4d_add_quantize_v2<LhsV, RhsV, PackedPtr<float, Tile2D<1, 1>>,
                                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
            ConstPackedPtr<float, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
            PackedPtr<float, Tile2D<1, 1>>(ref_add.data()), out_stride, M, N, K, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<float, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<float, Tile2D<1, 1>>(got_ip.data()), out_stride,
            PackedPtr<float, Tile2D<1, 1>>(got_ip.data()), out_stride, M, N, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<float, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<float, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
            PackedPtr<float, Tile2D<1, 1>>(got_oop.data()), out_stride, M, N, 0, 0, &ep);
        EXPECT_EQ(got_ip, ref_add);
        EXPECT_EQ(got_oop, ref_add);
        EXPECT_EQ(rhs_pitched, rhs_orig);
    }

    // 4. DEQUANT -> _spe_fp16_ (plain + in-place/out-of-place residual add, bit-exact vs upstream).
    {
        std::vector<_spe_fp16_> ref(M * N, static_cast<_spe_fp16_>(0.0f)), got(M * N, static_cast<_spe_fp16_>(0.0f));
        const std::array<int64_t, 2> out_stride = { mb * N * 2, N * 2 };
        mlir::speir::spekernel::scalar::spe_mmt4d_quantize_v2<LhsV, RhsV, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                              EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
            PackedPtr<_spe_fp16_, Tile2D<1, 1>>(ref.data()), out_stride, M, N, K, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(nullptr), { 0, 0 },
            PackedPtr<_spe_fp16_, Tile2D<1, 1>>(got.data()), out_stride, M, N, 0, 0, &ep);
        EXPECT_EQ(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(_spe_fp16_)), 0);

        const int64_t           rhs_pitch = N + 7;
        std::vector<_spe_fp16_> ref_add(M * N, static_cast<_spe_fp16_>(0.0f));
        std::vector<_spe_fp16_> got_ip(M * N, static_cast<_spe_fp16_>(0.0f));
        std::vector<_spe_fp16_> got_oop(M * N, static_cast<_spe_fp16_>(-77.0f));
        std::vector<_spe_fp16_> rhs_pitched(static_cast<size_t>(M * rhs_pitch), static_cast<_spe_fp16_>(99.0f));
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                const auto v =
                    static_cast<_spe_fp16_>(static_cast<float>(static_cast<int>((r * N + c) * 5 % 23) - 11) * 0.25f);
                got_ip[r * N + c]              = v;
                rhs_pitched[r * rhs_pitch + c] = v;
            }
        }
        const std::vector<_spe_fp16_> rhs_orig   = rhs_pitched;
        const std::array<int64_t, 2>  rhs_stride = { mb * rhs_pitch * 2, rhs_pitch * 2 };
        mlir::speir::spekernel::scalar::spe_mmt4d_add_quantize_v2<LhsV, RhsV, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
            ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
            PackedPtr<_spe_fp16_, Tile2D<1, 1>>(ref_add.data()), out_stride, M, N, K, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(got_ip.data()), out_stride,
            PackedPtr<_spe_fp16_, Tile2D<1, 1>>(got_ip.data()), out_stride, M, N, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(rhs_pitched.data()),
            rhs_stride, PackedPtr<_spe_fp16_, Tile2D<1, 1>>(got_oop.data()), out_stride, M, N, 0, 0, &ep);
        EXPECT_EQ(std::memcmp(got_ip.data(), ref_add.data(), ref_add.size() * sizeof(_spe_fp16_)), 0);
        EXPECT_EQ(std::memcmp(got_oop.data(), ref_add.data(), ref_add.size() * sizeof(_spe_fp16_)), 0);
        EXPECT_EQ(std::memcmp(rhs_pitched.data(), rhs_orig.data(), rhs_orig.size() * sizeof(_spe_fp16_)), 0);
    }

    // 5. Diagnostic INT32 NONE -> int32_t (bit-exact vs upstream).
    {
        std::vector<int32_t>         ref(M * N, 0), got(M * N, 0);
        const std::array<int64_t, 2> out_stride = { mb * N * 4, N * 4 };
        mlir::speir::spekernel::scalar::spe_mmt4d_quantize_v2<LhsV, RhsV, PackedPtr<int32_t, Tile2D<1, 1>>,
                                                              EPILOGUE_TYPE_NONE>(
            LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
            PackedPtr<int32_t, Tile2D<1, 1>>(ref.data()), out_stride, M, N, K, 0, 0, &ep);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<int32_t, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<int32_t, Tile2D<1, 1>>(nullptr), { 0, 0 },
            PackedPtr<int32_t, Tile2D<1, 1>>(got.data()), out_stride, M, N, 0, 0, &ep);
        EXPECT_EQ(got, ref);
    }

    // 6. HP quantized epilogues (HP_REQUANT, HP_DEQUANT f32/f16, plain + residual add).
    {
        std::vector<_spe_fp16_> hp_scales(nc * nb, static_cast<_spe_fp16_>(0.0f));
        std::vector<_spe_fp16_> hp_bias(nc * nb, static_cast<_spe_fp16_>(0.0f));
        for (int64_t i = 0; i < N; ++i) {
            hp_scales[i] = static_cast<_spe_fp16_>(0.0078125f + 0.001953125f * static_cast<float>(i % 4));
            hp_bias[i]   = static_cast<_spe_fp16_>(-1.5f + 0.25f * static_cast<float>(i % 7));
        }
        spe_epilogue_params_t<float> ep_hp                = ep;
        ep_hp.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(hp_scales.data());
        ep_hp.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * 2;
        ep_hp.parameters.AddBias.bias                     = reinterpret_cast<float *>(hp_bias.data());
        ep_hp.parameters.AddBias.bias_stride_0            = nb * 2;

        std::vector<int8_t>     got_hprq(M * N, 0), got_hprq_add(M * N, 0);
        std::vector<float>      got_hpdq32(M * N, 0.0f), got_hpdq32_add(M * N, 0.0f);
        std::vector<_spe_fp16_> got_hpdq16(M * N, static_cast<_spe_fp16_>(0.0f));
        std::vector<_spe_fp16_> got_hpdq16_add(M * N, static_cast<_spe_fp16_>(0.0f));
        std::vector<int8_t>     rhs_i8(M * N, 0);
        std::vector<float>      rhs_f32(M * N, 0.0f);
        std::vector<_spe_fp16_> rhs_f16(M * N, static_cast<_spe_fp16_>(0.0f));
        for (int64_t i = 0; i < M * N; ++i) {
            rhs_i8[i]  = static_cast<int8_t>(static_cast<int>(i * 3 % 25) - 12);
            rhs_f32[i] = static_cast<float>(static_cast<int>(i * 5 % 19) - 9) * 0.25f;
            rhs_f16[i] = static_cast<_spe_fp16_>(rhs_f32[i]);
        }

        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<int8_t, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<int8_t, Tile2D<1, 1>>(nullptr), { 0, 0 },
            PackedPtr<int8_t, Tile2D<1, 1>>(got_hprq.data()), { mb * N, N }, M, N, 0, 0, &ep_hp);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<int8_t, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<int8_t, Tile2D<1, 1>>(rhs_i8.data()), { mb * N, N },
            PackedPtr<int8_t, Tile2D<1, 1>>(got_hprq_add.data()), { mb * N, N }, M, N, 0, 0, &ep_hp);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<float, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<float, Tile2D<1, 1>>(nullptr), { 0, 0 },
            PackedPtr<float, Tile2D<1, 1>>(got_hpdq32.data()), { mb * N * 4, N * 4 }, M, N, 0, 0, &ep_hp);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<float, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<float, Tile2D<1, 1>>(rhs_f32.data()),
            { mb * N * 4, N * 4 }, PackedPtr<float, Tile2D<1, 1>>(got_hpdq32_add.data()), { mb * N * 4, N * 4 }, M, N,
            0, 0, &ep_hp);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(nullptr), { 0, 0 },
            PackedPtr<_spe_fp16_, Tile2D<1, 1>>(got_hpdq16.data()), { mb * N * 2, N * 2 }, M, N, 0, 0, &ep_hp);
        scalar::spe_dense_epilogue_finalize<CAcc, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                            EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
            CAcc::from_raw(static_cast<const void *>(partials.data())), acc_tile_stride, split_stride,
            static_cast<int64_t>(splits.size()), ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(rhs_f16.data()),
            { mb * N * 2, N * 2 }, PackedPtr<_spe_fp16_, Tile2D<1, 1>>(got_hpdq16_add.data()), { mb * N * 2, N * 2 }, M,
            N, 0, 0, &ep_hp);

        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                int32_t dot = 0;
                for (int64_t k = 0; k < K; ++k) {
                    dot += static_cast<int32_t>(a_raw[r * K + k]) * static_cast<int32_t>(b_raw[c * K + k]);
                }
                const _spe_fp16_ scaled =
                    static_cast<_spe_fp16_>(static_cast<float>(dot) * static_cast<float>(hp_scales[c]));
                const _spe_fp16_ biased =
                    static_cast<_spe_fp16_>(static_cast<float>(scaled) + static_cast<float>(hp_bias[c]));
                const _spe_fp16_ h_rq =
                    std::min(std::max(biased, static_cast<_spe_fp16_>(ep_hp.parameters.MinMaxClip.min_value)),
                             static_cast<_spe_fp16_>(ep_hp.parameters.MinMaxClip.max_value));
                const int8_t exp_hprq = static_cast<int8_t>(
                    std::clamp<int>(static_cast<int>(std::nearbyint(static_cast<float>(h_rq))), -128, 127));
                EXPECT_EQ(got_hprq[r * N + c], exp_hprq);

                const _spe_fp16_ h_dq =
                    std::min(std::max(biased, static_cast<_spe_fp16_>(ep_hp.parameters.MinMaxClip.f_min_value)),
                             static_cast<_spe_fp16_>(ep_hp.parameters.MinMaxClip.f_max_value));
                EXPECT_FLOAT_EQ(got_hpdq32[r * N + c], static_cast<float>(h_dq));
                EXPECT_FLOAT_EQ(got_hpdq32_add[r * N + c], static_cast<float>(h_dq) + rhs_f32[r * N + c]);
                EXPECT_FLOAT_EQ(static_cast<float>(got_hpdq16[r * N + c]), static_cast<float>(h_dq));
                EXPECT_FLOAT_EQ(static_cast<float>(got_hpdq16_add[r * N + c]),
                                static_cast<float>(static_cast<_spe_fp16_>(static_cast<float>(h_dq) +
                                                                           static_cast<float>(rhs_f16[r * N + c]))));
                const _spe_fp16_ rhs_h = static_cast<_spe_fp16_>(
                    (static_cast<float>(static_cast<_spe_fp16_>(rhs_i8[r * N + c])) -
                     static_cast<float>(static_cast<_spe_fp16_>(ep_hp.parameters.InplaceAddOrMul.rhs_zero_point))) *
                    static_cast<float>(static_cast<_spe_fp16_>(ep_hp.parameters.InplaceAddOrMul.rhs_scale)));
                _spe_fp16_ sum_h = static_cast<_spe_fp16_>(static_cast<float>(h_dq) + static_cast<float>(rhs_h));
                sum_h            = static_cast<_spe_fp16_>(
                    static_cast<float>(sum_h) *
                    static_cast<float>(static_cast<_spe_fp16_>(ep_hp.parameters.InplaceAddOrMul.out_scale)));
                sum_h = static_cast<_spe_fp16_>(
                    static_cast<float>(sum_h) +
                    static_cast<float>(static_cast<_spe_fp16_>(ep_hp.parameters.InplaceAddOrMul.out_zero_point)));
                const int8_t exp_add = static_cast<int8_t>(
                    std::clamp<int>(static_cast<int>(std::nearbyint(static_cast<float>(sum_h))), -128, 127));
                EXPECT_EQ(got_hprq_add[r * N + c], exp_add);
            }
        }
    }
}

TEST(SpeDenseKChunkTest, ScalarDirectConv2d3x3S1SeqICAndSplitICMatchNaive) {
    // Cover boundary widths W = 13, 14, 15, 16, 17, 21 for both FP16 and INT8, SeqIC + SplitIC.
    for (int64_t W : { int64_t{ 13 }, int64_t{ 14 }, int64_t{ 15 }, int64_t{ 16 }, int64_t{ 17 }, int64_t{ 21 } }) {
        constexpr int64_t H = 3, OC = 37;
        // FP16 m16n32k8, IC = 40 (kc = 5 -> chunks [2, 2, 1]).
        {
            constexpr int64_t mb = 16, nb = 32, kb = 8, IC = 40;
            const int64_t     kc     = IC / kb;
            const int64_t     ih     = H + 2;
            const int64_t     iw     = W + 2;
            const int64_t     wtiles = (iw + mb - 1) / mb;
            const int64_t     out_wt = (W + mb - 1) / mb;
            const int64_t     nc     = (OC + nb - 1) / nb;

            std::vector<_spe_fp16_> feat_nhwc(ih * iw * IC), w_ohwi(OC * 9 * IC);
            for (size_t i = 0; i < feat_nhwc.size(); ++i) {
                feat_nhwc[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 5 % 17) - 8) * 0.125f);
            }
            for (size_t i = 0; i < w_ohwi.size(); ++i) {
                w_ohwi[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 9 % 19) - 9) * 0.0625f);
            }
            std::vector<float> bias(nc * nb, 0.0f);
            for (int64_t oc = 0; oc < OC; ++oc) {
                bias[oc] = -0.2f + 0.03f * static_cast<float>(oc % 9);
            }

            std::vector<_spe_fp16_> ref(H * W * OC);
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    for (int64_t oc = 0; oc < OC; ++oc) {
                        float acc = bias[oc];
                        for (int64_t kh = 0; kh < 3; ++kh) {
                            for (int64_t kw = 0; kw < 3; ++kw) {
                                for (int64_t ic = 0; ic < IC; ++ic) {
                                    acc += static_cast<float>(feat_nhwc[((h + kh) * iw + (w + kw)) * IC + ic]) *
                                           static_cast<float>(w_ohwi[((oc * 3 + kh) * 3 + kw) * IC + ic]);
                                }
                            }
                        }
                        ref[(h * W + w) * OC + oc] = static_cast<_spe_fp16_>(std::clamp(acc, -2.0f, 3.0f));
                    }
                }
            }

            std::vector<_spe_fp16_> feat_packed, w_packed;
            PackDirectConvInputs(feat_nhwc, w_ohwi, ih, iw, IC, OC, mb, nb, kb, feat_packed, w_packed);

            using FeatV = ConstPackedPtr<_spe_fp16_, Tile2D<mb, kb>>;
            using WgtV  = ConstPackedPtr<_spe_fp16_, Tile2D<nb, kb>>;
            using AccV  = PackedPtr<float, Tile2D<mb, nb>>;
            using CAcc  = ConstPackedPtr<float, Tile2D<mb, nb>>;
            using OutV  = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;

            const int64_t                tile_bytes   = mb * nb * 4;
            const std::array<int64_t, 3> acc_stride   = { out_wt * nc * tile_bytes, nc * tile_bytes, tile_bytes };
            const int64_t                split_stride = H * out_wt * nc * tile_bytes;
            const std::array<int64_t, 3> chunks       = { 2, 2, 1 };
            std::vector<uint8_t>         partials(static_cast<size_t>(chunks.size() * split_stride), 0);
            std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCD);

            int64_t k_off = 0;
            for (size_t s = 0; s < chunks.size(); ++s) {
                const int64_t kc_l = chunks[s];
                auto          f_c  = SliceDirectFeatureKChunk(feat_packed, ih, wtiles, kc, k_off, kc_l, mb, kb);
                auto          w_c  = SlicePackedKChunk(w_packed, nc, kc, k_off, kc_l, 9 * nb * kb);
                const std::array<int64_t, 3> f_st = { wtiles * kc_l * mb * kb * 2, kc_l * mb * kb * 2, mb * kb * 2 };
                const std::array<int64_t, 4> w_st = { kc_l * 9 * nb * kb * 2, 9 * nb * kb * 2, 3 * nb * kb * 2,
                                                      nb * kb * 2 };
                scalar::spe_direct_conv2d_kchunk_acc<FeatV, WgtV, AccV, 3, 3, 1, 1>(
                    FeatV(f_c.data()), f_st, WgtV(w_c.data()), w_st,
                    AccV::from_raw(static_cast<void *>(partials.data() + static_cast<int64_t>(s) * split_stride)),
                    acc_stride, H, W, OC, kc_l, true);
                scalar::spe_direct_conv2d_kchunk_acc<FeatV, WgtV, AccV, 3, 3, 1, 1>(
                    FeatV(f_c.data()), f_st, WgtV(w_c.data()), w_st,
                    AccV::from_raw(static_cast<void *>(seq_acc.data())), acc_stride, H, W, OC, kc_l, s == 0);
                k_off += kc_l;
            }

            spe_epilogue_params_t<float> ep{};
            ep.parameters.AddBias.bias           = bias.data();
            ep.parameters.AddBias.bias_stride_0  = nb * 4;
            ep.parameters.MinMaxClip.f_min_value = -2.0f;
            ep.parameters.MinMaxClip.f_max_value = 3.0f;

            std::vector<_spe_fp16_> got_split(H * W * OC), got_seq(H * W * OC);
            for (int64_t h = 0; h < H; ++h) {
                scalar::spe_dense_epilogue_finalize<CAcc, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                    CAcc::from_raw(static_cast<const void *>(partials.data() + h * acc_stride[0])),
                    { acc_stride[1], acc_stride[2] }, split_stride, static_cast<int64_t>(chunks.size()),
                    ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(nullptr), { 0, 0 }, OutV(got_split.data() + h * W * OC),
                    { mb * OC * 2, OC * 2 }, W, OC, 0, 0, &ep);
                scalar::spe_dense_epilogue_finalize<CAcc, OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                    CAcc::from_raw(static_cast<const void *>(seq_acc.data() + h * acc_stride[0])),
                    { acc_stride[1], acc_stride[2] }, 0, 1, ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(nullptr), { 0, 0 },
                    OutV(got_seq.data() + h * W * OC), { mb * OC * 2, OC * 2 }, W, OC, 0, 0, &ep);
            }
            for (size_t i = 0; i < ref.size(); ++i) {
                EXPECT_NEAR(static_cast<float>(got_split[i]), static_cast<float>(ref[i]), 5e-3f)
                    << "FP16 SplitIC W=" << W << " i=" << i;
                EXPECT_NEAR(static_cast<float>(got_seq[i]), static_cast<float>(ref[i]), 5e-3f)
                    << "FP16 SeqIC W=" << W << " i=" << i;
            }
        }
    }
}

TEST(SpeDenseKChunkTest, FusedIm2colPackKSlice2dMatchesReferenceByteExact) {
    // Non-trivial geometry: kh=3, kw=3, sh=2, sw=1, dh=2, dw=1, pad_t=1, pad_l=2,
    // icg=13 (NOT a multiple of kb=16 -> crosses tap boundaries!), non-compact iw_stride=17.
    constexpr int64_t ih = 7, iw = 9, icg = 13, iw_stride_elems = 17;
    constexpr int64_t kh = 3, kw = 3, sh = 2, sw = 1, dh = 2, dw = 1, pad_t = 1, pad_l = 2;
    const int64_t     oh = (ih + 2 * pad_t - dh * (kh - 1) - 1) / sh + 1;
    const int64_t     ow = (iw + 2 * pad_l - dw * (kw - 1) - 1) / sw + 1;
    const int64_t     K  = kh * kw * icg;

    std::vector<int8_t> im(ih * iw * iw_stride_elems);
    for (size_t i = 0; i < im.size(); ++i) {
        im[i] = static_cast<int8_t>(static_cast<int>(i * 19 % 127) - 63);
    }
    const int8_t pad_val = -37;

    std::vector<int8_t> im2col_full(oh * ow * K, pad_val);
    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        for (int64_t owi = 0; owi < ow; ++owi) {
            const int64_t m = ohi * ow + owi;
            for (int64_t khi = 0; khi < kh; ++khi) {
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    const int64_t ihi = ohi * sh + khi * dh - pad_t;
                    const int64_t iwi = owi * sw + kwi * dw - pad_l;
                    if (ihi >= 0 && ihi < ih && iwi >= 0 && iwi < iw) {
                        std::memcpy(im2col_full.data() + m * K + (khi * kw + kwi) * icg,
                                    im.data() + (ihi * iw + iwi) * iw_stride_elems, static_cast<size_t>(icg));
                    }
                }
            }
        }
    }

    constexpr int64_t mb = 16, kb = 16;
    const int64_t     m_start = 5;
    const int64_t     m_count = oh * ow - m_start;
    const int64_t     mc      = (m_count + mb - 1) / mb;
    const auto        art =
        get_spe_im2col_pack_kslice_2d_function<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<mb, kb>>>(
            0);
    ASSERT_NE(art.fn, nullptr);

    for (int64_t k_begin = 0; k_begin < K; k_begin += 32) {
        const int64_t       k_count = std::min<int64_t>(32, K - k_begin);
        const int64_t       kc_c    = (k_count + kb - 1) / kb;
        std::vector<int8_t> got(mc * kc_c * mb * kb, 0x55);
        art.fn(im.data(), { iw * iw_stride_elems, iw_stride_elems }, got.data(), { kc_c * mb * kb, mb * kb },
               { ih, iw }, { oh, ow }, m_start, m_count, kh, kw, sh, sw, dh, dw, pad_t, pad_l, icg, k_begin, k_count,
               &pad_val);

        std::vector<int8_t> expected(mc * kc_c * mb * kb, pad_val);
        for (int64_t mci = 0; mci < mc; ++mci) {
            for (int64_t kci = 0; kci < kc_c; ++kci) {
                for (int64_t mr = 0; mr < mb; ++mr) {
                    const int64_t m_local = mci * mb + mr;
                    if (m_local >= m_count) {
                        continue;
                    }
                    for (int64_t kr = 0; kr < kb; ++kr) {
                        const int64_t k_local = kci * kb + kr;
                        if (k_local >= k_count) {
                            continue;
                        }
                        expected[((mci * kc_c + kci) * mb + mr) * kb + kr] =
                            im2col_full[(m_start + m_local) * K + k_begin + k_local];
                    }
                }
            }
        }
        EXPECT_EQ(got, expected) << "Mismatch at k_begin=" << k_begin;
    }

    // Empty input image fills entirely with pad_val without dereferencing data_im.
    std::vector<int8_t> empty_out(mc * mb * kb, 0);
    art.fn(nullptr, { 0, 0 }, empty_out.data(), { mb * kb, mb * kb }, { 0, 0 }, { oh, ow }, 0, m_count, kh, kw, sh, sw,
           dh, dw, pad_t, pad_l, icg, 0, kb, &pad_val);
    EXPECT_TRUE(std::all_of(empty_out.begin(), empty_out.end(), [pad_val](int8_t v) { return v == pad_val; }));
}

TEST(SpeDenseKChunkTest, ScalarDirectConv1d1xNS1SeqICAndSplitICMatchNaive) {
    VerifyDirectConv1xNI8<16, 32, 16>(0, SpeKernelArch::kScalar, { 5, 16, 21 }, [](auto && f) { f(); });
    VerifyDirectConv1xNI8<8, 16, 8>(0, SpeKernelArch::kScalar, { 5, 8, 13 }, [](auto && f) { f(); });
}

TEST(SpeDenseKChunkTest, FusedIm2colPackKSlice3dMatchesReferenceByteExact) {
    // Non-trivial 3D geometry: k=(3,2,3), s=(1,2,1), d=(1,1,2), pad=(1,0,1),
    // icg=11 (not multiple of kb=16 -> crosses tap boundaries), non-compact w_stride=15.
    constexpr int64_t            id = 4, ih = 5, iw = 6, icg = 11, w_stride = 15;
    constexpr int64_t            h_stride = iw * w_stride + 7;
    constexpr int64_t            d_stride = ih * h_stride + 11;
    const std::array<int64_t, 3> k3{ 3, 2, 3 }, s3{ 1, 2, 1 }, d3{ 1, 1, 2 }, p3{ 1, 0, 1 };
    const int64_t                od = (id + 2 * p3[0] - d3[0] * (k3[0] - 1) - 1) / s3[0] + 1;
    const int64_t                oh = (ih + 2 * p3[1] - d3[1] * (k3[1] - 1) - 1) / s3[1] + 1;
    const int64_t                ow = (iw + 2 * p3[2] - d3[2] * (k3[2] - 1) - 1) / s3[2] + 1;
    const int64_t                K  = k3[0] * k3[1] * k3[2] * icg;

    std::vector<int8_t> im(static_cast<size_t>(id * d_stride), 0);
    for (int64_t d = 0; d < id; ++d) {
        for (int64_t h = 0; h < ih; ++h) {
            for (int64_t w = 0; w < iw; ++w) {
                for (int64_t c = 0; c < icg; ++c) {
                    const int64_t idx            = d * d_stride + h * h_stride + w * w_stride + c;
                    im[static_cast<size_t>(idx)] = static_cast<int8_t>(static_cast<int>((idx * 17 + c * 5) % 127) - 63);
                }
            }
        }
    }
    const int8_t pad_val = -29;

    std::vector<int8_t> im2col_full(static_cast<size_t>(od * oh * ow * K), pad_val);
    for (int64_t odi = 0; odi < od; ++odi) {
        for (int64_t ohi = 0; ohi < oh; ++ohi) {
            for (int64_t owi = 0; owi < ow; ++owi) {
                const int64_t m = (odi * oh + ohi) * ow + owi;
                for (int64_t kdi = 0; kdi < k3[0]; ++kdi) {
                    for (int64_t khi = 0; khi < k3[1]; ++khi) {
                        for (int64_t kwi = 0; kwi < k3[2]; ++kwi) {
                            const int64_t idi = odi * s3[0] + kdi * d3[0] - p3[0];
                            const int64_t ihi = ohi * s3[1] + khi * d3[1] - p3[1];
                            const int64_t iwi = owi * s3[2] + kwi * d3[2] - p3[2];
                            if (idi >= 0 && idi < id && ihi >= 0 && ihi < ih && iwi >= 0 && iwi < iw) {
                                const int64_t tap = (kdi * k3[1] + khi) * k3[2] + kwi;
                                std::memcpy(im2col_full.data() + m * K + tap * icg,
                                            im.data() + idi * d_stride + ihi * h_stride + iwi * w_stride,
                                            static_cast<size_t>(icg));
                            }
                        }
                    }
                }
            }
        }
    }

    constexpr int64_t mb = 16, kb = 16;
    const int64_t     m_start = 7;
    const int64_t     m_count = od * oh * ow - m_start;
    const int64_t     mc      = (m_count + mb - 1) / mb;
    const auto        art =
        get_spe_im2col_pack_kslice_3d_function<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<mb, kb>>>(
            0);
    ASSERT_NE(art.fn, nullptr);
    for (int64_t k_begin = 0; k_begin < K; k_begin += 48) {
        const int64_t       k_count = std::min<int64_t>(48, K - k_begin);
        const int64_t       kc_c    = (k_count + kb - 1) / kb;
        std::vector<int8_t> got(static_cast<size_t>(mc * kc_c * mb * kb), 0x55);
        art.fn(im.data(), { d_stride, h_stride, w_stride }, got.data(), { kc_c * mb * kb, mb * kb }, { id, ih, iw },
               { od, oh, ow }, m_start, m_count, k3, s3, d3, p3, icg, k_begin, k_count, &pad_val);

        std::vector<int8_t> expected(static_cast<size_t>(mc * kc_c * mb * kb), pad_val);
        for (int64_t mci = 0; mci < mc; ++mci) {
            for (int64_t kci = 0; kci < kc_c; ++kci) {
                for (int64_t mr = 0; mr < mb; ++mr) {
                    const int64_t m_local = mci * mb + mr;
                    if (m_local >= m_count) {
                        continue;
                    }
                    for (int64_t kr = 0; kr < kb; ++kr) {
                        const int64_t k_local = kci * kb + kr;
                        if (k_local >= k_count) {
                            continue;
                        }
                        expected[static_cast<size_t>(((mci * kc_c + kci) * mb + mr) * kb + kr)] =
                            im2col_full[static_cast<size_t>((m_start + m_local) * K + k_begin + k_local)];
                    }
                }
            }
        }
        EXPECT_EQ(got, expected) << "3D im2col mismatch at k_begin=" << k_begin;
    }

    // Empty 3D input fills with pad_val without dereferencing data_im.
    std::vector<int8_t> empty_out(static_cast<size_t>(mc * mb * kb), 0);
    art.fn(nullptr, { 0, 0, 0 }, empty_out.data(), { mb * kb, mb * kb }, { 0, 0, 0 }, { od, oh, ow }, 0, m_count, k3,
           s3, d3, p3, icg, 0, kb, &pad_val);
    EXPECT_TRUE(std::all_of(empty_out.begin(), empty_out.end(), [pad_val](int8_t v) { return v == pad_val; }));
}

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(SpeDenseKChunkTest, RvvKChunkAccFinalizeAndIm2colMatchScalar) {
    const uint64_t rvv_arch = MakeArch(true, 0U, 32);

    // 1. FP32 m8n16k8 perm_inner=true (SeqK + SplitK, NONE/ADD_BIAS/ADD_BIAS_MINMAXCLIP).
    {
        constexpr int64_t M = 19, N = 35, K = 64;
        constexpr int64_t mb = 8, nb = 16, kb = 8;
        const int64_t     mc = (M + mb - 1) / mb;
        const int64_t     nc = (N + nb - 1) / nb;
        const int64_t     kc = K / kb;

        std::vector<float> a_raw(M * K), b_raw(N * K), bias(nc * nb, 0.25f);
        for (size_t i = 0; i < a_raw.size(); ++i) {
            a_raw[i] = static_cast<float>(static_cast<int>(i * 11 % 19) - 9) * 0.125f;
        }
        for (size_t i = 0; i < b_raw.size(); ++i) {
            b_raw[i] = static_cast<float>(static_cast<int>(i * 7 % 17) - 8) * 0.0625f;
        }
        std::vector<float> a_pack, b_pack;
        PackMatrixA(a_raw, M, K, mb, kb, a_pack);
        PackMatrixB(b_raw, N, K, nb, kb, true, b_pack);

        const auto acc_art = get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<float, Tile2D<mb, kb>>,
                                                               ConstPackedPtr<float, Tile2D_T<nb, kb>>>(rvv_arch);
        ASSERT_NE(acc_art.fn, nullptr);
        EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));

        const int64_t                tile_bytes      = acc_art.acc_tile_bytes;
        const std::array<int64_t, 2> acc_tile_stride = { nc * tile_bytes, tile_bytes };
        const int64_t                split_stride    = mc * nc * tile_bytes;
        std::vector<uint8_t>         partials(static_cast<size_t>(2 * split_stride), 0);
        std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCC);
        for (int64_t s = 0; s < 2; ++s) {
            auto a_c = SlicePackedKChunk(a_pack, mc, kc, s * 4, 4, mb * kb);
            auto b_c = SlicePackedKChunk(b_pack, nc, kc, s * 4, 4, nb * kb);
            acc_art.fn(a_c.data(), { 4 * mb * kb * 4, mb * kb * 4 }, b_c.data(), { 4 * nb * kb * 4, nb * kb * 4 },
                       partials.data() + s * split_stride, acc_tile_stride, M, N, 4, true);
            acc_art.fn(a_c.data(), { 4 * mb * kb * 4, mb * kb * 4 }, b_c.data(), { 4 * nb * kb * 4, nb * kb * 4 },
                       seq_acc.data(), acc_tile_stride, M, N, 4, s == 0);
        }
        spe_epilogue_params_t<float> ep{};
        ep.parameters.AddBias.bias           = bias.data();
        ep.parameters.AddBias.bias_stride_0  = nb * 4;
        ep.parameters.MinMaxClip.f_min_value = -2.0f;
        ep.parameters.MinMaxClip.f_max_value = 3.0f;

        const auto fin_art = get_spe_dense_epilogue_finalize_function(
            rvv_arch, acc_art.acc_type, typeid(PackedPtr<float, Tile2D<1, 1>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
        ASSERT_NE(fin_art.fn, nullptr);
        EXPECT_EQ(fin_art.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));

        std::vector<float>           got_split(M * N, 0.0f), got_seq(M * N, 0.0f), ref(M * N, 0.0f);
        const std::array<int64_t, 2> out_stride = { mb * N * 4, N * 4 };
        fin_art.fn(partials.data(), acc_tile_stride, split_stride, 2, nullptr, { 0, 0 }, got_split.data(), out_stride,
                   M, N, 0, 0, &ep);
        fin_art.fn(seq_acc.data(), acc_tile_stride, 0, 1, nullptr, { 0, 0 }, got_seq.data(), out_stride, M, N, 0, 0,
                   &ep);
        mlir::speir::spekernel::scalar::spe_mmt4d_v2<ConstPackedPtr<float, Tile2D<mb, kb>>,
                                                     ConstPackedPtr<float, Tile2D_T<nb, kb>>,
                                                     PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
            ConstPackedPtr<float, Tile2D<mb, kb>>(a_pack.data()), { kc * mb * kb * 4, mb * kb * 4 },
            ConstPackedPtr<float, Tile2D_T<nb, kb>>(b_pack.data()), { kc * nb * kb * 4, nb * kb * 4 },
            PackedPtr<float, Tile2D<1, 1>>(ref.data()), out_stride, M, N, K, 0, 0, &ep);
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(got_split[i], ref[i], 1e-5f) << "RVV FP32 SplitK mismatch at " << i;
            EXPECT_NEAR(got_seq[i], ref[i], 1e-5f) << "RVV FP32 SeqK mismatch at " << i;
        }

        // RVV FP32 residual add (in-place + out-of-place pitched) vs upstream scalar spe_mmt4d_add_v2.
        const int64_t      rhs_pitch = N + 9;
        std::vector<float> ref_add(M * N, 0.0f), got_ip(M * N, 0.0f), got_oop(M * N, -77.0f);
        std::vector<float> rhs_pitched(static_cast<size_t>(M * rhs_pitch), 99.0f);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                const float v                  = static_cast<float>(static_cast<int>((r * N + c) * 5 % 19) - 9) * 0.25f;
                got_ip[r * N + c]              = v;
                rhs_pitched[r * rhs_pitch + c] = v;
            }
        }
        const std::vector<float>     rhs_orig   = rhs_pitched;
        const std::array<int64_t, 2> rhs_stride = { mb * rhs_pitch * 4, rhs_pitch * 4 };
        mlir::speir::spekernel::scalar::spe_mmt4d_add_v2<
            ConstPackedPtr<float, Tile2D<mb, kb>>, ConstPackedPtr<float, Tile2D_T<nb, kb>>,
            PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
            ConstPackedPtr<float, Tile2D<mb, kb>>(a_pack.data()), { kc * mb * kb * 4, mb * kb * 4 },
            ConstPackedPtr<float, Tile2D_T<nb, kb>>(b_pack.data()), { kc * nb * kb * 4, nb * kb * 4 },
            ConstPackedPtr<float, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
            PackedPtr<float, Tile2D<1, 1>>(ref_add.data()), out_stride, M, N, K, 0, 0, &ep);
        fin_art.fn(partials.data(), acc_tile_stride, split_stride, 2, got_ip.data(), out_stride, got_ip.data(),
                   out_stride, M, N, 0, 0, &ep);
        fin_art.fn(partials.data(), acc_tile_stride, split_stride, 2, rhs_pitched.data(), rhs_stride, got_oop.data(),
                   out_stride, M, N, 0, 0, &ep);
        for (size_t i = 0; i < ref_add.size(); ++i) {
            EXPECT_NEAR(got_ip[i], ref_add[i], 1e-5f) << "RVV FP32 in-place add mismatch at " << i;
            EXPECT_NEAR(got_oop[i], ref_add[i], 1e-5f) << "RVV FP32 out-of-place add mismatch at " << i;
        }
        EXPECT_EQ(rhs_pitched, rhs_orig);
    }

    // 1b. FP32 m8n32k8 perm_inner=true (K3 A100 VLEN=1024 e32m1 hand-scheduled asm & generic fallback):
    // Cover kc=1 (tail-only), kc=2 (1 loop + tail), and kc=9 multi-chunk SeqK/SplitK + residual add
    // with both full and tail M/N tiles.
    for (const int64_t K : { int64_t{ 8 }, int64_t{ 16 }, int64_t{ 72 } }) {
        constexpr int64_t M = 13, N = 59;
        constexpr int64_t mb = 8, nb = 32, kb = 8;
        const int64_t     mc = (M + mb - 1) / mb;
        const int64_t     nc = (N + nb - 1) / nb;
        const int64_t     kc = K / kb;

        std::vector<float> a_raw(M * K), b_raw(N * K), bias(nc * nb, 0.25f);
        for (size_t i = 0; i < a_raw.size(); ++i) {
            a_raw[i] = static_cast<float>(static_cast<int>((i * 11 + 3) % 23) - 11) * 0.125f;
        }
        for (size_t i = 0; i < b_raw.size(); ++i) {
            b_raw[i] = static_cast<float>(static_cast<int>((i * 7 + 5) % 19) - 9) * 0.0625f;
        }
        std::vector<float> a_pack, b_pack;
        PackMatrixA(a_raw, M, K, mb, kb, a_pack);
        PackMatrixB(b_raw, N, K, nb, kb, true, b_pack);

        const auto acc_art = get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<float, Tile2D<mb, kb>>,
                                                               ConstPackedPtr<float, Tile2D_T<nb, kb>>>(rvv_arch);
        ASSERT_NE(acc_art.fn, nullptr);
        EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));

        const int64_t                tile_bytes      = acc_art.acc_tile_bytes;
        const std::array<int64_t, 2> acc_tile_stride = { nc * tile_bytes, tile_bytes };
        const int64_t                split_stride    = mc * nc * tile_bytes;
        const int64_t                splits          = kc >= 3 ? 3 : (kc >= 2 ? 2 : 1);
        std::vector<uint8_t>         partials(static_cast<size_t>(splits * split_stride), 0xAB);
        std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCC);
        for (int64_t s = 0; s < splits; ++s) {
            const int64_t k0  = (s * kc) / splits;
            const int64_t k1  = ((s + 1) * kc) / splits;
            const int64_t lk  = k1 - k0;
            auto          a_c = SlicePackedKChunk(a_pack, mc, kc, k0, lk, mb * kb);
            auto          b_c = SlicePackedKChunk(b_pack, nc, kc, k0, lk, nb * kb);
            acc_art.fn(a_c.data(), { lk * mb * kb * 4, mb * kb * 4 }, b_c.data(), { lk * nb * kb * 4, nb * kb * 4 },
                       partials.data() + s * split_stride, acc_tile_stride, M, N, lk, true);
            acc_art.fn(a_c.data(), { lk * mb * kb * 4, mb * kb * 4 }, b_c.data(), { lk * nb * kb * 4, nb * kb * 4 },
                       seq_acc.data(), acc_tile_stride, M, N, lk, s == 0);
        }

        spe_epilogue_params_t<float> ep{};
        ep.parameters.AddBias.bias           = bias.data();
        ep.parameters.AddBias.bias_stride_0  = nb * 4;
        ep.parameters.MinMaxClip.f_min_value = -2.5f;
        ep.parameters.MinMaxClip.f_max_value = 3.5f;

        const auto fin_art = get_spe_dense_epilogue_finalize_function(
            rvv_arch, acc_art.acc_type, typeid(PackedPtr<float, Tile2D<1, 1>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
        ASSERT_NE(fin_art.fn, nullptr);
        EXPECT_EQ(fin_art.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));

        std::vector<float>           got_split(M * N, 0.0f), got_seq(M * N, 0.0f), ref(M * N, 0.0f);
        const std::array<int64_t, 2> out_stride = { mb * N * 4, N * 4 };
        fin_art.fn(partials.data(), acc_tile_stride, split_stride, splits, nullptr, { 0, 0 }, got_split.data(),
                   out_stride, M, N, 0, 0, &ep);
        fin_art.fn(seq_acc.data(), acc_tile_stride, 0, 1, nullptr, { 0, 0 }, got_seq.data(), out_stride, M, N, 0, 0,
                   &ep);
        mlir::speir::spekernel::scalar::spe_mmt4d_v2<ConstPackedPtr<float, Tile2D<mb, kb>>,
                                                     ConstPackedPtr<float, Tile2D_T<nb, kb>>,
                                                     PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
            ConstPackedPtr<float, Tile2D<mb, kb>>(a_pack.data()), { kc * mb * kb * 4, mb * kb * 4 },
            ConstPackedPtr<float, Tile2D_T<nb, kb>>(b_pack.data()), { kc * nb * kb * 4, nb * kb * 4 },
            PackedPtr<float, Tile2D<1, 1>>(ref.data()), out_stride, M, N, K, 0, 0, &ep);
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(got_split[i], ref[i], 1e-5f) << "RVV FP32 m8n32k8 SplitK mismatch K=" << K << " at " << i;
            EXPECT_NEAR(got_seq[i], ref[i], 1e-5f) << "RVV FP32 m8n32k8 SeqK mismatch K=" << K << " at " << i;
        }

        // Residual add check (out-of-place pitched)
        const int64_t      rhs_pitch = N + 7;
        std::vector<float> ref_add(M * N, 0.0f), got_oop(M * N, -77.0f);
        std::vector<float> rhs_pitched(static_cast<size_t>(M * rhs_pitch), 99.0f);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                rhs_pitched[r * rhs_pitch + c] = static_cast<float>(static_cast<int>((r * N + c) * 3 % 17) - 8) * 0.25f;
            }
        }
        const std::array<int64_t, 2> rhs_stride = { mb * rhs_pitch * 4, rhs_pitch * 4 };
        mlir::speir::spekernel::scalar::spe_mmt4d_add_v2<
            ConstPackedPtr<float, Tile2D<mb, kb>>, ConstPackedPtr<float, Tile2D_T<nb, kb>>,
            PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
            ConstPackedPtr<float, Tile2D<mb, kb>>(a_pack.data()), { kc * mb * kb * 4, mb * kb * 4 },
            ConstPackedPtr<float, Tile2D_T<nb, kb>>(b_pack.data()), { kc * nb * kb * 4, nb * kb * 4 },
            ConstPackedPtr<float, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
            PackedPtr<float, Tile2D<1, 1>>(ref_add.data()), out_stride, M, N, K, 0, 0, &ep);
        fin_art.fn(partials.data(), acc_tile_stride, split_stride, splits, rhs_pitched.data(), rhs_stride,
                   got_oop.data(), out_stride, M, N, 0, 0, &ep);
        for (size_t i = 0; i < ref_add.size(); ++i) {
            EXPECT_NEAR(got_oop[i], ref_add[i], 1e-5f) << "RVV FP32 m8n32k8 add mismatch K=" << K << " at " << i;
        }
    }

    // 2. FP16 m8n16k8 perm_inner=true (native RVV finalize, SeqK init_zero=false + SplitK vs independent reference).
    {
        constexpr int64_t M = 13, N = 29, K = 48;
        constexpr int64_t mb = 8, nb = 16, kb = 8;
        const int64_t     mc = (M + mb - 1) / mb;
        const int64_t     nc = (N + nb - 1) / nb;
        const int64_t     kc = K / kb;

        std::vector<_spe_fp16_> a_raw(M * K), b_raw(N * K);
        std::vector<float>      bias(nc * nb, -0.15f);
        for (size_t i = 0; i < a_raw.size(); ++i) {
            a_raw[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 7 % 17) - 8) * 0.125f);
        }
        for (size_t i = 0; i < b_raw.size(); ++i) {
            b_raw[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 5 % 15) - 7) * 0.0625f);
        }
        std::vector<_spe_fp16_> a_pack, b_pack;
        PackMatrixA(a_raw, M, K, mb, kb, a_pack);
        PackMatrixB(b_raw, N, K, nb, kb, true, b_pack);

        const auto acc_art = get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<_spe_fp16_, Tile2D<mb, kb>>,
                                                               ConstPackedPtr<_spe_fp16_, Tile2D_T<nb, kb>>>(rvv_arch);
        ASSERT_NE(acc_art.fn, nullptr);
        EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));
        const auto fin_art = get_spe_dense_epilogue_finalize_function(
            rvv_arch, acc_art.acc_type, typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>), EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
        ASSERT_NE(fin_art.fn, nullptr);
        EXPECT_EQ(fin_art.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));

        const int64_t                tile_bytes      = acc_art.acc_tile_bytes;
        const std::array<int64_t, 2> acc_tile_stride = { nc * tile_bytes, tile_bytes };
        const int64_t                split_stride    = mc * nc * tile_bytes;
        std::vector<uint8_t>         partials(static_cast<size_t>(3 * split_stride), 0);
        std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCC);
        for (int64_t s = 0; s < 3; ++s) {
            auto a_c = SlicePackedKChunk(a_pack, mc, kc, s * 2, 2, mb * kb);
            auto b_c = SlicePackedKChunk(b_pack, nc, kc, s * 2, 2, nb * kb);
            acc_art.fn(a_c.data(), { 2 * mb * kb * 2, mb * kb * 2 }, b_c.data(), { 2 * nb * kb * 2, nb * kb * 2 },
                       partials.data() + s * split_stride, acc_tile_stride, M, N, 2, true);
            acc_art.fn(a_c.data(), { 2 * mb * kb * 2, mb * kb * 2 }, b_c.data(), { 2 * nb * kb * 2, nb * kb * 2 },
                       seq_acc.data(), acc_tile_stride, M, N, 2, s == 0);
        }
        spe_epilogue_params_t<float> ep{};
        ep.parameters.AddBias.bias           = bias.data();
        ep.parameters.AddBias.bias_stride_0  = nb * 4;
        ep.parameters.MinMaxClip.f_min_value = -1.5f;
        ep.parameters.MinMaxClip.f_max_value = 2.0f;

        std::vector<_spe_fp16_>      got_split(M * N, static_cast<_spe_fp16_>(0.0f));
        std::vector<_spe_fp16_>      got_seq(M * N, static_cast<_spe_fp16_>(0.0f));
        const std::array<int64_t, 2> out_stride = { mb * N * 2, N * 2 };
        fin_art.fn(partials.data(), acc_tile_stride, split_stride, 3, nullptr, { 0, 0 }, got_split.data(), out_stride,
                   M, N, 0, 0, &ep);
        fin_art.fn(seq_acc.data(), acc_tile_stride, 0, 1, nullptr, { 0, 0 }, got_seq.data(), out_stride, M, N, 0, 0,
                   &ep);

        // Compute independent reference directly from raw A/B (does NOT share RVV partials).
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                float sum = bias[n];
                for (int64_t k = 0; k < K; ++k) {
                    sum += static_cast<float>(a_raw[m * K + k]) * static_cast<float>(b_raw[n * K + k]);
                }
                const float expected = static_cast<float>(static_cast<_spe_fp16_>(std::clamp(sum, -1.5f, 2.0f)));
                EXPECT_NEAR(static_cast<float>(got_split[m * N + n]), expected, 5e-3f)
                    << "RVV FP16 SplitK mismatch at (" << m << "," << n << ")";
                EXPECT_NEAR(static_cast<float>(got_seq[m * N + n]), expected, 5e-3f)
                    << "RVV FP16 SeqK mismatch at (" << m << "," << n << ")";
            }
        }

        // 2a. RVV FP16 residual add (in-place + out-of-place pitched) vs upstream scalar spe_mmt4d_add_v2.
        {
            const int64_t           rhs_pitch = N + 7;
            std::vector<_spe_fp16_> ref_add(M * N, static_cast<_spe_fp16_>(0.0f));
            std::vector<_spe_fp16_> got_ip(M * N, static_cast<_spe_fp16_>(0.0f));
            std::vector<_spe_fp16_> got_oop(M * N, static_cast<_spe_fp16_>(-77.0f));
            std::vector<_spe_fp16_> rhs_pitched(static_cast<size_t>(M * rhs_pitch), static_cast<_spe_fp16_>(99.0f));
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < N; ++c) {
                    const auto v =
                        static_cast<_spe_fp16_>(static_cast<float>(static_cast<int>((r * N + c) * 3 % 17) - 8) * 0.25f);
                    got_ip[r * N + c]              = v;
                    rhs_pitched[r * rhs_pitch + c] = v;
                }
            }
            const std::vector<_spe_fp16_> rhs_orig   = rhs_pitched;
            const std::array<int64_t, 2>  rhs_stride = { mb * rhs_pitch * 2, rhs_pitch * 2 };
            mlir::speir::spekernel::scalar::spe_mmt4d_add_v2<
                ConstPackedPtr<_spe_fp16_, Tile2D<mb, kb>>, ConstPackedPtr<_spe_fp16_, Tile2D_T<nb, kb>>,
                PackedPtr<_spe_fp16_, Tile2D<1, 1>>, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                ConstPackedPtr<_spe_fp16_, Tile2D<mb, kb>>(a_pack.data()), { kc * mb * kb * 2, mb * kb * 2 },
                ConstPackedPtr<_spe_fp16_, Tile2D_T<nb, kb>>(b_pack.data()), { kc * nb * kb * 2, nb * kb * 2 },
                ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(rhs_pitched.data()), rhs_stride,
                PackedPtr<_spe_fp16_, Tile2D<1, 1>>(ref_add.data()), out_stride, M, N, K, 0, 0, &ep);
            fin_art.fn(partials.data(), acc_tile_stride, split_stride, 3, got_ip.data(), out_stride, got_ip.data(),
                       out_stride, M, N, 0, 0, &ep);
            fin_art.fn(partials.data(), acc_tile_stride, split_stride, 3, rhs_pitched.data(), rhs_stride,
                       got_oop.data(), out_stride, M, N, 0, 0, &ep);
            for (size_t i = 0; i < ref_add.size(); ++i) {
                EXPECT_NEAR(static_cast<float>(got_ip[i]), static_cast<float>(ref_add[i]), 5e-3f)
                    << "RVV FP16 in-place add mismatch at " << i;
                EXPECT_NEAR(static_cast<float>(got_oop[i]), static_cast<float>(ref_add[i]), 5e-3f)
                    << "RVV FP16 out-of-place add mismatch at " << i;
            }
            EXPECT_EQ(std::memcmp(rhs_pitched.data(), rhs_orig.data(), rhs_orig.size() * 2), 0);
        }

        // 2b. RVV FP16 +4097/-4096 cancellation (verifies FP32 partial accumulation + reduction before FP16 narrowing).
        {
            constexpr int64_t       cM = 9, cN = 19, cK = 32;
            const int64_t           c_mc = (cM + mb - 1) / mb;
            const int64_t           c_nc = (cN + nb - 1) / nb;
            const int64_t           c_kc = cK / kb;
            std::vector<_spe_fp16_> ca(cM * cK, static_cast<_spe_fp16_>(0.0f));
            std::vector<_spe_fp16_> cb(cN * cK, static_cast<_spe_fp16_>(0.0f));
            for (int64_t m = 0; m < cM; ++m) {
                for (int64_t k = 0; k < 15; ++k) {
                    ca[m * cK + k] = static_cast<_spe_fp16_>(16.0f);
                }
                ca[m * cK + 15] = static_cast<_spe_fp16_>(257.0f);
                for (int64_t k = 16; k < 32; ++k) {
                    ca[m * cK + k] = static_cast<_spe_fp16_>(-16.0f);
                }
            }
            for (int64_t n = 0; n < cN; ++n) {
                for (int64_t k = 0; k < 15; ++k) {
                    cb[n * cK + k] = static_cast<_spe_fp16_>(16.0f);
                }
                cb[n * cK + 15] = static_cast<_spe_fp16_>(1.0f);
                for (int64_t k = 16; k < 32; ++k) {
                    cb[n * cK + k] = static_cast<_spe_fp16_>(16.0f);
                }
            }
            std::vector<_spe_fp16_> ca_p, cb_p;
            PackMatrixA(ca, cM, cK, mb, kb, ca_p);
            PackMatrixB(cb, cN, cK, nb, kb, true, cb_p);

            const auto fin_none = get_spe_dense_epilogue_finalize_function(
                rvv_arch, acc_art.acc_type, typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
            ASSERT_NE(fin_none.fn, nullptr);
            EXPECT_EQ(fin_none.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));

            const std::array<int64_t, 2> c_acc_st = { c_nc * tile_bytes, tile_bytes };
            const int64_t                c_sp_st  = c_mc * c_nc * tile_bytes;
            std::vector<uint8_t>         c_part(static_cast<size_t>(2 * c_sp_st), 0);
            std::vector<uint8_t>         c_seq(static_cast<size_t>(c_sp_st), 0xCC);
            for (int64_t s = 0; s < 2; ++s) {
                auto a_c = SlicePackedKChunk(ca_p, c_mc, c_kc, s * 2, 2, mb * kb);
                auto b_c = SlicePackedKChunk(cb_p, c_nc, c_kc, s * 2, 2, nb * kb);
                acc_art.fn(a_c.data(), { 2 * mb * kb * 2, mb * kb * 2 }, b_c.data(), { 2 * nb * kb * 2, nb * kb * 2 },
                           c_part.data() + s * c_sp_st, c_acc_st, cM, cN, 2, true);
                acc_art.fn(a_c.data(), { 2 * mb * kb * 2, mb * kb * 2 }, b_c.data(), { 2 * nb * kb * 2, nb * kb * 2 },
                           c_seq.data(), c_acc_st, cM, cN, 2, s == 0);
            }
            std::vector<_spe_fp16_> c_out_sp(cM * cN), c_out_sq(cM * cN);
            fin_none.fn(c_part.data(), c_acc_st, c_sp_st, 2, nullptr, { 0, 0 }, c_out_sp.data(),
                        { mb * cN * 2, cN * 2 }, cM, cN, 0, 0, nullptr);
            fin_none.fn(c_seq.data(), c_acc_st, 0, 1, nullptr, { 0, 0 }, c_out_sq.data(), { mb * cN * 2, cN * 2 }, cM,
                        cN, 0, 0, nullptr);
            for (int64_t i = 0; i < cM * cN; ++i) {
                EXPECT_FLOAT_EQ(static_cast<float>(c_out_sp[i]), 1.0f);
                EXPECT_FLOAT_EQ(static_cast<float>(c_out_sq[i]), 1.0f);
            }
        }
    }

    // 3. RVV fused im2col+pack matches scalar byte-exact for FP16 (2B) and INT8 (1B) with non-zero pad!
    {
        const auto rvv_im2col = get_spe_im2col_pack_kslice_2d_function<ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                                       PackedPtr<_spe_fp16_, Tile2D<16, 8>>>(rvv_arch);
        ASSERT_NE(rvv_im2col.fn, nullptr);
        EXPECT_EQ(rvv_im2col.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));
        std::vector<_spe_fp16_> im(6 * 7 * 13);
        for (size_t i = 0; i < im.size(); ++i) {
            im[i] = static_cast<_spe_fp16_>(static_cast<float>(i % 29) * 0.25f);
        }
        const _spe_fp16_        pad_h = static_cast<_spe_fp16_>(-1.25f);
        std::vector<_spe_fp16_> out_rvv(2 * 4 * 16 * 8), out_sc(2 * 4 * 16 * 8);
        rvv_im2col.fn(im.data(), { 7 * 13 * 2, 13 * 2 }, out_rvv.data(), { 4 * 16 * 8 * 2, 16 * 8 * 2 }, { 6, 7 },
                      { 6, 7 }, 3, 21, 3, 3, 1, 1, 1, 1, 1, 1, 13, 16, 32, &pad_h);
        scalar::spe_im2col_pack_kslice_2d(ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(im.data()), { 7 * 13 * 2, 13 * 2 },
                                          PackedPtr<_spe_fp16_, Tile2D<16, 8>>(out_sc.data()),
                                          { 4 * 16 * 8 * 2, 16 * 8 * 2 }, { 6, 7 }, { 6, 7 }, 3, 21, 3, 3, 1, 1, 1, 1,
                                          1, 1, 13, 16, 32, &pad_h);
        EXPECT_EQ(std::memcmp(out_rvv.data(), out_sc.data(), out_rvv.size() * 2), 0);

        // Non-zero INT8 pad verifies zero-stack 1-byte bit replication.
        const auto rvv_im2col_i8 = get_spe_im2col_pack_kslice_2d_function<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                                          PackedPtr<int8_t, Tile2D<16, 16>>>(rvv_arch);
        ASSERT_NE(rvv_im2col_i8.fn, nullptr);
        std::vector<int8_t> im_i8(6 * 7 * 13);
        for (size_t i = 0; i < im_i8.size(); ++i) {
            im_i8[i] = static_cast<int8_t>(static_cast<int>(i * 7 % 97) - 48);
        }
        const int8_t        pad_i8 = -39;
        std::vector<int8_t> out_rvv_i8(2 * 2 * 16 * 16), out_sc_i8(2 * 2 * 16 * 16);
        rvv_im2col_i8.fn(im_i8.data(), { 7 * 13, 13 }, out_rvv_i8.data(), { 2 * 16 * 16, 16 * 16 }, { 6, 7 }, { 6, 7 },
                         3, 21, 3, 3, 1, 1, 1, 1, 1, 1, 13, 16, 32, &pad_i8);
        scalar::spe_im2col_pack_kslice_2d(ConstPackedPtr<int8_t, Tile2D<1, 1>>(im_i8.data()), { 7 * 13, 13 },
                                          PackedPtr<int8_t, Tile2D<16, 16>>(out_sc_i8.data()), { 2 * 16 * 16, 16 * 16 },
                                          { 6, 7 }, { 6, 7 }, 3, 21, 3, 3, 1, 1, 1, 1, 1, 1, 13, 16, 32, &pad_i8);
        EXPECT_EQ(out_rvv_i8, out_sc_i8);
    }

    // 4. RVV fused 3D im2col+pack matches scalar byte-exact for FP16 (2B, interior coalesced + boundary) and INT8 (1B).
    {
        const auto rvv_3d_f16 = get_spe_im2col_pack_kslice_3d_function<ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                                       PackedPtr<_spe_fp16_, Tile2D<16, 8>>>(rvv_arch);
        ASSERT_NE(rvv_3d_f16.fn, nullptr);
        EXPECT_EQ(rvv_3d_f16.arch, static_cast<uint8_t>(SpeKernelArch::kRvv));
        // Wide ow=20 exercises interior `same_od_oh` 4-block coalesced RVV fast path + boundary tails!
        constexpr int64_t       id = 4, ih = 4, iw = 20, icg = 16;
        std::vector<_spe_fp16_> im3d(static_cast<size_t>(id * ih * iw * icg));
        for (size_t i = 0; i < im3d.size(); ++i) {
            im3d[i] = static_cast<_spe_fp16_>(static_cast<float>(i % 31) * 0.25f);
        }
        const _spe_fp16_             pad_h = static_cast<_spe_fp16_>(-0.75f);
        const std::array<int64_t, 3> st    = { ih * iw * icg * 2, iw * icg * 2, icg * 2 };
        std::vector<_spe_fp16_>      out_rvv(3 * 6 * 16 * 8), out_sc(3 * 6 * 16 * 8);
        rvv_3d_f16.fn(im3d.data(), st, out_rvv.data(), { 6 * 16 * 8 * 2, 16 * 8 * 2 }, { id, ih, iw }, { id, ih, iw },
                      20, 41, { 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1 }, icg, 24, 48, &pad_h);
        scalar::spe_im2col_pack_kslice_3d(ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(im3d.data()), st,
                                          PackedPtr<_spe_fp16_, Tile2D<16, 8>>(out_sc.data()),
                                          { 6 * 16 * 8 * 2, 16 * 8 * 2 }, { id, ih, iw }, { id, ih, iw }, 20, 41,
                                          { 3, 3, 3 }, { 1, 1, 1 }, { 1, 1, 1 }, { 1, 1, 1 }, icg, 24, 48, &pad_h);
        EXPECT_EQ(std::memcmp(out_rvv.data(), out_sc.data(), out_rvv.size() * 2), 0);

        const auto rvv_3d_i8 = get_spe_im2col_pack_kslice_3d_function<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                                      PackedPtr<int8_t, Tile2D<16, 16>>>(rvv_arch);
        ASSERT_NE(rvv_3d_i8.fn, nullptr);
        std::vector<int8_t> im3d_i8(static_cast<size_t>(4 * 5 * 6 * 13));
        for (size_t i = 0; i < im3d_i8.size(); ++i) {
            im3d_i8[i] = static_cast<int8_t>(static_cast<int>(i * 7 % 97) - 48);
        }
        const int8_t        pad_i8 = -41;
        std::vector<int8_t> out_rvv_i8(2 * 3 * 16 * 16), out_sc_i8(2 * 3 * 16 * 16);
        rvv_3d_i8.fn(im3d_i8.data(), { 5 * 6 * 13, 6 * 13, 13 }, out_rvv_i8.data(), { 3 * 16 * 16, 16 * 16 },
                     { 4, 5, 6 }, { 4, 5, 6 }, 5, 25, { 3, 3, 3 }, { 1, 1, 1 }, { 1, 2, 1 }, { 1, 2, 1 }, 13, 16, 48,
                     &pad_i8);
        scalar::spe_im2col_pack_kslice_3d(
            ConstPackedPtr<int8_t, Tile2D<1, 1>>(im3d_i8.data()), { 5 * 6 * 13, 6 * 13, 13 },
            PackedPtr<int8_t, Tile2D<16, 16>>(out_sc_i8.data()), { 3 * 16 * 16, 16 * 16 }, { 4, 5, 6 }, { 4, 5, 6 }, 5,
            25, { 3, 3, 3 }, { 1, 1, 1 }, { 1, 2, 1 }, { 1, 2, 1 }, 13, 16, 48, &pad_i8);
        EXPECT_EQ(out_rvv_i8, out_sc_i8);
    }
}
#endif

#if defined(SPACEMIT_SPEKERNEL_TEST_IME1)
TEST(SpeDenseKChunkTest, Ime1Mmt4dAndDirectConvInt8MatchUpstream) {
    auto backend = spert::default_backend();
    if (backend.valid() && spert::backend_info(backend).vlen == 128) {
        backend = spert::backend("spacemit-k3-x100");
    }
    if (!backend.valid()) {
        GTEST_SKIP() << "No IME1 worker";
    }
    const auto       info = spert::backend_info(backend);
    SpineArchInfoDef arch_info{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(info.core_arch_id));
    if (!(arch_info.fields.core_ext_info.fields.ime & 1) || info.vlen != 32) {
        GTEST_SKIP() << "Requires IME1 and VLEN=256";
    }
    spert::Stream stream{ backend, 1 };
    ASSERT_TRUE(stream.valid());
    auto run_on_ime1_worker = [&](auto && fn) {
        auto fut = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) {
            ASSERT_EQ(__riscv_vlenb(), size_t{ 32 });
            fn();
        });
        ASSERT_TRUE(fut.valid());
        ASSERT_EQ(fut.sync(), spert::Status::Ok);
    };
    const uint64_t ime1_arch = MakeArch(true, 1U, 32);

    // 1. IME1 INT8 MMT4D m8n16k8 (SeqK init_zero=false + SplitK, all 7 epilogues + in-place/out-of-place add).
    {
        constexpr int64_t M = 19, N = 37, K = 56;
        constexpr int64_t mb = 8, nb = 16, kb = 8;
        const int64_t     mc = (M + mb - 1) / mb;
        const int64_t     nc = (N + nb - 1) / nb;
        const int64_t     kc = K / kb;  // 7

        std::vector<int8_t> a_raw(M * K), b_raw(N * K);
        for (size_t i = 0; i < a_raw.size(); ++i) {
            a_raw[i] = static_cast<int8_t>(static_cast<int>(i * 7 % 25) - 12);
        }
        for (size_t i = 0; i < b_raw.size(); ++i) {
            b_raw[i] = static_cast<int8_t>(static_cast<int>(i * 11 % 21) - 10);
        }
        std::vector<int8_t> a_pack, b_pack;
        PackMatrixA(a_raw, M, K, mb, kb, a_pack);
        PackMatrixB(b_raw, N, K, nb, kb, false, b_pack);

        std::vector<int32_t>    cols_sum(nc * nb, 0), rows_sum(mc * mb, 0);
        std::vector<float>      scales(nc * nb, 0.005f), bias(nc * nb, 0.1f);
        std::vector<_spe_fp16_> hp_scales(nc * nb, static_cast<_spe_fp16_>(0.0078125f));
        std::vector<_spe_fp16_> hp_bias(nc * nb, static_cast<_spe_fp16_>(0.25f));
        for (int64_t i = 0; i < N; ++i) {
            cols_sum[i]  = static_cast<int32_t>((i % 7) * 19 - 50);
            scales[i]    = 0.005f + 0.0005f * static_cast<float>(i % 5);
            bias[i]      = -0.3f + 0.07f * static_cast<float>(i % 9);
            hp_scales[i] = static_cast<_spe_fp16_>(0.0078125f + 0.001953125f * static_cast<float>(i % 4));
            hp_bias[i]   = static_cast<_spe_fp16_>(-1.5f + 0.25f * static_cast<float>(i % 7));
        }
        for (int64_t i = 0; i < M; ++i) {
            rows_sum[i] = static_cast<int32_t>((i % 5) * 13 - 25);
        }

        spe_epilogue_params_t<float> ep{};
        ep.parameters.MMT4D.cols_sum                   = cols_sum.data();
        ep.parameters.MMT4D.cols_sum_stride_0          = nb * 4;
        ep.parameters.MMT4D.rows_sum                   = rows_sum.data();
        ep.parameters.MMT4D.rows_sum_stride_0          = mb * 4;
        ep.parameters.ReQuantAndDeQuant.scale          = scales.data();
        ep.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * 4;
        ep.parameters.ReQuantAndDeQuant.zero_point     = -3;
        ep.parameters.AddBias.bias                     = bias.data();
        ep.parameters.AddBias.bias_stride_0            = nb * 4;
        ep.parameters.MinMaxClip.min_value             = -120;
        ep.parameters.MinMaxClip.max_value             = 120;
        ep.parameters.MinMaxClip.f_min_value           = -3.0f;
        ep.parameters.MinMaxClip.f_max_value           = 4.0f;
        ep.parameters.InplaceAddOrMul.rhs_scale        = 0.04f;
        ep.parameters.InplaceAddOrMul.rhs_zero_point   = 2;
        ep.parameters.InplaceAddOrMul.out_scale        = 10.0f;
        ep.parameters.InplaceAddOrMul.out_zero_point   = -6;

        spe_epilogue_params_t<float> ep_hp                = ep;
        ep_hp.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(hp_scales.data());
        ep_hp.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * 2;
        ep_hp.parameters.AddBias.bias                     = reinterpret_cast<float *>(hp_bias.data());
        ep_hp.parameters.AddBias.bias_stride_0            = nb * 2;

        const auto acc_art = get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<int8_t, Tile2D<mb, kb>>,
                                                               ConstPackedPtr<int8_t, Tile2D<nb, kb>>>(ime1_arch);
        ASSERT_NE(acc_art.fn, nullptr);
        EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kIme1));
        EXPECT_EQ(acc_art.acc_tile_bytes, 512);
        EXPECT_EQ(acc_art.acc_type, std::type_index(typeid(ConstPackedPtr<int32_t, Ime1AccTile>)));

        const auto fin_rq     = get_spe_dense_epilogue_finalize_function(ime1_arch, acc_art.acc_type,
                                                                         typeid(PackedPtr<int8_t, Tile2D<1, 1>>),
                                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
        const auto fin_hprq   = get_spe_dense_epilogue_finalize_function(ime1_arch, acc_art.acc_type,
                                                                         typeid(PackedPtr<int8_t, Tile2D<1, 1>>),
                                                                         EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
        const auto fin_dq32   = get_spe_dense_epilogue_finalize_function(ime1_arch, acc_art.acc_type,
                                                                         typeid(PackedPtr<float, Tile2D<1, 1>>),
                                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
        const auto fin_hpdq32 = get_spe_dense_epilogue_finalize_function(ime1_arch, acc_art.acc_type,
                                                                         typeid(PackedPtr<float, Tile2D<1, 1>>),
                                                                         EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
        const auto fin_dq16   = get_spe_dense_epilogue_finalize_function(ime1_arch, acc_art.acc_type,
                                                                         typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>),
                                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
        const auto fin_hpdq16 = get_spe_dense_epilogue_finalize_function(ime1_arch, acc_art.acc_type,
                                                                         typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>),
                                                                         EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT);
        const auto fin_i32    = get_spe_dense_epilogue_finalize_function(
            ime1_arch, acc_art.acc_type, typeid(PackedPtr<int32_t, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
        ASSERT_NE(fin_rq.fn, nullptr);
        ASSERT_NE(fin_hprq.fn, nullptr);
        ASSERT_NE(fin_dq32.fn, nullptr);
        ASSERT_NE(fin_hpdq32.fn, nullptr);
        ASSERT_NE(fin_dq16.fn, nullptr);
        ASSERT_NE(fin_hpdq16.fn, nullptr);
        ASSERT_NE(fin_i32.fn, nullptr);

        const int64_t       rhs_pitch = N + 9;
        std::vector<int8_t> ref_rq(M * N), got_rq_split(M * N), got_rq_seq(M * N);
        std::vector<int8_t> ref_rq_add(M * N), got_rq_ip(M * N), got_rq_oop(M * N, -77);
        std::vector<int8_t> ref_hprq(M * N), got_hprq(M * N), ref_hprq_add(M * N), got_hprq_ip(M * N),
            got_hprq_oop(M * N, -77);
        std::vector<int8_t> rhs_i8_pitched(static_cast<size_t>(M * rhs_pitch), 99);
        std::vector<float>  ref_dq32(M * N), got_dq32(M * N), ref_dq32_add(M * N), got_dq32_ip(M * N),
            got_dq32_oop(M * N, -77.0f);
        std::vector<float> ref_hpdq32(M * N), got_hpdq32(M * N), ref_hpdq32_add(M * N), got_hpdq32_ip(M * N),
            got_hpdq32_oop(M * N, -77.0f);
        std::vector<float>      rhs_f32_pitched(static_cast<size_t>(M * rhs_pitch), 99.0f);
        std::vector<_spe_fp16_> ref_dq16(M * N), got_dq16(M * N), ref_dq16_add(M * N), got_dq16_ip(M * N),
            got_dq16_oop(M * N, static_cast<_spe_fp16_>(-77.0f));
        std::vector<_spe_fp16_> ref_hpdq16(M * N), got_hpdq16(M * N), ref_hpdq16_add(M * N), got_hpdq16_ip(M * N),
            got_hpdq16_oop(M * N, static_cast<_spe_fp16_>(-77.0f));
        std::vector<_spe_fp16_> rhs_f16_pitched(static_cast<size_t>(M * rhs_pitch), static_cast<_spe_fp16_>(99.0f));
        std::vector<int32_t>    ref_i32(M * N), got_i32(M * N);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                const auto  vi         = static_cast<int8_t>(static_cast<int>((r * N + c) * 3 % 27) - 13);
                const float vf         = static_cast<float>(static_cast<int>((r * N + c) * 5 % 21) - 10) * 0.25f;
                const auto  vh         = static_cast<_spe_fp16_>(vf);
                got_rq_ip[r * N + c]   = vi;
                got_hprq_ip[r * N + c] = vi;
                rhs_i8_pitched[r * rhs_pitch + c]  = vi;
                got_dq32_ip[r * N + c]             = vf;
                got_hpdq32_ip[r * N + c]           = vf;
                rhs_f32_pitched[r * rhs_pitch + c] = vf;
                got_dq16_ip[r * N + c]             = vh;
                got_hpdq16_ip[r * N + c]           = vh;
                rhs_f16_pitched[r * rhs_pitch + c] = vh;
            }
        }
        const auto rhs_i8_orig  = rhs_i8_pitched;
        const auto rhs_f32_orig = rhs_f32_pitched;
        const auto rhs_f16_orig = rhs_f16_pitched;

        const int64_t                tile_bytes      = acc_art.acc_tile_bytes;
        const std::array<int64_t, 2> acc_tile_stride = { nc * tile_bytes, tile_bytes };
        const int64_t                split_stride    = mc * nc * tile_bytes;
        const std::array<int64_t, 3> splits          = { 3, 2, 2 };
        std::vector<uint8_t>         partials(static_cast<size_t>(splits.size() * split_stride), 0);
        std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCC);
        using I8LhsV = ConstPackedPtr<int8_t, Tile2D<mb, kb>>;
        using I8RhsV = ConstPackedPtr<int8_t, Tile2D<nb, kb>>;

        run_on_ime1_worker([&]() {
            mlir::speir::spekernel::ime1::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<int8_t, Tile2D<1, 1>>,
                                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<int8_t, Tile2D<1, 1>>(ref_rq.data()), { mb * N, N }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime1::spe_mmt4d_add_quantize_v2<I8LhsV, I8RhsV, PackedPtr<int8_t, Tile2D<1, 1>>,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                ConstPackedPtr<int8_t, Tile2D<1, 1>>(rhs_i8_pitched.data()), { mb * rhs_pitch, rhs_pitch },
                PackedPtr<int8_t, Tile2D<1, 1>>(ref_rq_add.data()), { mb * N, N }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime1::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<int8_t, Tile2D<1, 1>>,
                                                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<int8_t, Tile2D<1, 1>>(ref_hprq.data()), { mb * N, N }, M, N, K, 0, 0, &ep_hp);
            mlir::speir::spekernel::ime1::spe_mmt4d_add_quantize_v2<I8LhsV, I8RhsV, PackedPtr<int8_t, Tile2D<1, 1>>,
                                                                    EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                ConstPackedPtr<int8_t, Tile2D<1, 1>>(rhs_i8_pitched.data()), { mb * rhs_pitch, rhs_pitch },
                PackedPtr<int8_t, Tile2D<1, 1>>(ref_hprq_add.data()), { mb * N, N }, M, N, K, 0, 0, &ep_hp);
            mlir::speir::spekernel::ime1::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<float, Tile2D<1, 1>>,
                                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<float, Tile2D<1, 1>>(ref_dq32.data()), { mb * N * 4, N * 4 }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime1::spe_mmt4d_add_quantize_v2<I8LhsV, I8RhsV, PackedPtr<float, Tile2D<1, 1>>,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                ConstPackedPtr<float, Tile2D<1, 1>>(rhs_f32_pitched.data()), { mb * rhs_pitch * 4, rhs_pitch * 4 },
                PackedPtr<float, Tile2D<1, 1>>(ref_dq32_add.data()), { mb * N * 4, N * 4 }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime1::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<float, Tile2D<1, 1>>,
                                                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<float, Tile2D<1, 1>>(ref_hpdq32.data()), { mb * N * 4, N * 4 }, M, N, K, 0, 0, &ep_hp);
            mlir::speir::spekernel::ime1::spe_mmt4d_add_quantize_v2<I8LhsV, I8RhsV, PackedPtr<float, Tile2D<1, 1>>,
                                                                    EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                ConstPackedPtr<float, Tile2D<1, 1>>(rhs_f32_pitched.data()), { mb * rhs_pitch * 4, rhs_pitch * 4 },
                PackedPtr<float, Tile2D<1, 1>>(ref_hpdq32_add.data()), { mb * N * 4, N * 4 }, M, N, K, 0, 0, &ep_hp);
            mlir::speir::spekernel::ime1::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<_spe_fp16_, Tile2D<1, 1>>(ref_dq16.data()), { mb * N * 2, N * 2 }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime1::spe_mmt4d_add_quantize_v2<I8LhsV, I8RhsV, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(rhs_f16_pitched.data()), { mb * rhs_pitch * 2, rhs_pitch * 2 },
                PackedPtr<_spe_fp16_, Tile2D<1, 1>>(ref_dq16_add.data()), { mb * N * 2, N * 2 }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime1::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                                EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<_spe_fp16_, Tile2D<1, 1>>(ref_hpdq16.data()), { mb * N * 2, N * 2 }, M, N, K, 0, 0, &ep_hp);
            mlir::speir::spekernel::ime1::spe_mmt4d_add_quantize_v2<I8LhsV, I8RhsV, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                                    EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(rhs_f16_pitched.data()), { mb * rhs_pitch * 2, rhs_pitch * 2 },
                PackedPtr<_spe_fp16_, Tile2D<1, 1>>(ref_hpdq16_add.data()), { mb * N * 2, N * 2 }, M, N, K, 0, 0,
                &ep_hp);
            mlir::speir::spekernel::scalar::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<int32_t, Tile2D<1, 1>>,
                                                                  EPILOGUE_TYPE_NONE>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<int32_t, Tile2D<1, 1>>(ref_i32.data()), { mb * N * 4, N * 4 }, M, N, K, 0, 0, &ep);

            int64_t k_off = 0;
            for (size_t s = 0; s < splits.size(); ++s) {
                auto a_c = SlicePackedKChunk(a_pack, mc, kc, k_off, splits[s], mb * kb);
                auto b_c = SlicePackedKChunk(b_pack, nc, kc, k_off, splits[s], nb * kb);
                acc_art.fn(a_c.data(), { splits[s] * mb * kb, mb * kb }, b_c.data(), { splits[s] * nb * kb, nb * kb },
                           partials.data() + static_cast<int64_t>(s) * split_stride, acc_tile_stride, M, N, splits[s],
                           true);
                acc_art.fn(a_c.data(), { splits[s] * mb * kb, mb * kb }, b_c.data(), { splits[s] * nb * kb, nb * kb },
                           seq_acc.data(), acc_tile_stride, M, N, splits[s], s == 0);
                k_off += splits[s];
            }
            const int64_t n_sp = static_cast<int64_t>(splits.size());
            fin_rq.fn(partials.data(), acc_tile_stride, split_stride, n_sp, nullptr, { 0, 0 }, got_rq_split.data(),
                      { mb * N, N }, M, N, 0, 0, &ep);
            fin_rq.fn(seq_acc.data(), acc_tile_stride, 0, 1, nullptr, { 0, 0 }, got_rq_seq.data(), { mb * N, N }, M, N,
                      0, 0, &ep);
            fin_rq.fn(partials.data(), acc_tile_stride, split_stride, n_sp, got_rq_ip.data(), { mb * N, N },
                      got_rq_ip.data(), { mb * N, N }, M, N, 0, 0, &ep);
            fin_rq.fn(partials.data(), acc_tile_stride, split_stride, n_sp, rhs_i8_pitched.data(),
                      { mb * rhs_pitch, rhs_pitch }, got_rq_oop.data(), { mb * N, N }, M, N, 0, 0, &ep);

            fin_hprq.fn(partials.data(), acc_tile_stride, split_stride, n_sp, nullptr, { 0, 0 }, got_hprq.data(),
                        { mb * N, N }, M, N, 0, 0, &ep_hp);
            fin_hprq.fn(partials.data(), acc_tile_stride, split_stride, n_sp, got_hprq_ip.data(), { mb * N, N },
                        got_hprq_ip.data(), { mb * N, N }, M, N, 0, 0, &ep_hp);
            fin_hprq.fn(partials.data(), acc_tile_stride, split_stride, n_sp, rhs_i8_pitched.data(),
                        { mb * rhs_pitch, rhs_pitch }, got_hprq_oop.data(), { mb * N, N }, M, N, 0, 0, &ep_hp);

            fin_dq32.fn(partials.data(), acc_tile_stride, split_stride, n_sp, nullptr, { 0, 0 }, got_dq32.data(),
                        { mb * N * 4, N * 4 }, M, N, 0, 0, &ep);
            fin_dq32.fn(partials.data(), acc_tile_stride, split_stride, n_sp, got_dq32_ip.data(), { mb * N * 4, N * 4 },
                        got_dq32_ip.data(), { mb * N * 4, N * 4 }, M, N, 0, 0, &ep);
            fin_dq32.fn(partials.data(), acc_tile_stride, split_stride, n_sp, rhs_f32_pitched.data(),
                        { mb * rhs_pitch * 4, rhs_pitch * 4 }, got_dq32_oop.data(), { mb * N * 4, N * 4 }, M, N, 0, 0,
                        &ep);

            fin_hpdq32.fn(partials.data(), acc_tile_stride, split_stride, n_sp, nullptr, { 0, 0 }, got_hpdq32.data(),
                          { mb * N * 4, N * 4 }, M, N, 0, 0, &ep_hp);
            fin_hpdq32.fn(partials.data(), acc_tile_stride, split_stride, n_sp, got_hpdq32_ip.data(),
                          { mb * N * 4, N * 4 }, got_hpdq32_ip.data(), { mb * N * 4, N * 4 }, M, N, 0, 0, &ep_hp);
            fin_hpdq32.fn(partials.data(), acc_tile_stride, split_stride, n_sp, rhs_f32_pitched.data(),
                          { mb * rhs_pitch * 4, rhs_pitch * 4 }, got_hpdq32_oop.data(), { mb * N * 4, N * 4 }, M, N, 0,
                          0, &ep_hp);

            fin_dq16.fn(partials.data(), acc_tile_stride, split_stride, n_sp, nullptr, { 0, 0 }, got_dq16.data(),
                        { mb * N * 2, N * 2 }, M, N, 0, 0, &ep);
            fin_dq16.fn(partials.data(), acc_tile_stride, split_stride, n_sp, got_dq16_ip.data(), { mb * N * 2, N * 2 },
                        got_dq16_ip.data(), { mb * N * 2, N * 2 }, M, N, 0, 0, &ep);
            fin_dq16.fn(partials.data(), acc_tile_stride, split_stride, n_sp, rhs_f16_pitched.data(),
                        { mb * rhs_pitch * 2, rhs_pitch * 2 }, got_dq16_oop.data(), { mb * N * 2, N * 2 }, M, N, 0, 0,
                        &ep);

            fin_hpdq16.fn(partials.data(), acc_tile_stride, split_stride, n_sp, nullptr, { 0, 0 }, got_hpdq16.data(),
                          { mb * N * 2, N * 2 }, M, N, 0, 0, &ep_hp);
            fin_hpdq16.fn(partials.data(), acc_tile_stride, split_stride, n_sp, got_hpdq16_ip.data(),
                          { mb * N * 2, N * 2 }, got_hpdq16_ip.data(), { mb * N * 2, N * 2 }, M, N, 0, 0, &ep_hp);
            fin_hpdq16.fn(partials.data(), acc_tile_stride, split_stride, n_sp, rhs_f16_pitched.data(),
                          { mb * rhs_pitch * 2, rhs_pitch * 2 }, got_hpdq16_oop.data(), { mb * N * 2, N * 2 }, M, N, 0,
                          0, &ep_hp);

            fin_i32.fn(partials.data(), acc_tile_stride, split_stride, n_sp, nullptr, { 0, 0 }, got_i32.data(),
                       { mb * N * 4, N * 4 }, M, N, 0, 0, &ep);
        });
        EXPECT_EQ(got_rq_split, ref_rq);
        EXPECT_EQ(got_rq_seq, ref_rq);
        EXPECT_EQ(got_rq_ip, ref_rq_add);
        EXPECT_EQ(got_rq_oop, ref_rq_add);
        EXPECT_EQ(got_hprq, ref_hprq);
        EXPECT_EQ(got_hprq_ip, ref_hprq_add);
        EXPECT_EQ(got_hprq_oop, ref_hprq_add);
        EXPECT_EQ(rhs_i8_pitched, rhs_i8_orig);
        EXPECT_EQ(got_dq32, ref_dq32);
        EXPECT_EQ(got_dq32_ip, ref_dq32_add);
        EXPECT_EQ(got_dq32_oop, ref_dq32_add);
        EXPECT_EQ(got_hpdq32, ref_hpdq32);
        EXPECT_EQ(got_hpdq32_ip, ref_hpdq32_add);
        EXPECT_EQ(got_hpdq32_oop, ref_hpdq32_add);
        EXPECT_EQ(rhs_f32_pitched, rhs_f32_orig);
        EXPECT_EQ(std::memcmp(got_dq16.data(), ref_dq16.data(), ref_dq16.size() * 2), 0);
        EXPECT_EQ(std::memcmp(got_dq16_ip.data(), ref_dq16_add.data(), ref_dq16_add.size() * 2), 0);
        EXPECT_EQ(std::memcmp(got_dq16_oop.data(), ref_dq16_add.data(), ref_dq16_add.size() * 2), 0);
        EXPECT_EQ(std::memcmp(got_hpdq16.data(), ref_hpdq16.data(), ref_hpdq16.size() * 2), 0);
        EXPECT_EQ(std::memcmp(got_hpdq16_ip.data(), ref_hpdq16_add.data(), ref_hpdq16_add.size() * 2), 0);
        EXPECT_EQ(std::memcmp(got_hpdq16_oop.data(), ref_hpdq16_add.data(), ref_hpdq16_add.size() * 2), 0);
        EXPECT_EQ(std::memcmp(rhs_f16_pitched.data(), rhs_f16_orig.data(), rhs_f16_orig.size() * 2), 0);
        EXPECT_EQ(got_i32, ref_i32);

        // Verify raw v16..v31 dump matches standard PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>> bit-for-bit.
        std::vector<int32_t> unpacked_i32(static_cast<size_t>(M * N), 0);
        mlir::speir::unpack_matrix_ref(
            ConstPackedPtr<int32_t, Ime1AccTile>(reinterpret_cast<const int32_t *>(seq_acc.data())),
            static_cast<size_t>(M), static_cast<size_t>(N), static_cast<size_t>(N), unpacked_i32.data());
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                int32_t ref_dot = 0;
                for (int64_t k = 0; k < K; ++k) {
                    ref_dot += static_cast<int32_t>(a_raw[r * K + k]) * static_cast<int32_t>(b_raw[c * K + k]);
                }
                EXPECT_EQ(unpacked_i32[r * N + c], ref_dot)
                    << "IME1 INT8 TileLayout<R<2>,C<4>,R<4>,C<4>> unpack mismatch at (" << r << "," << c << ")";
            }
        }
    }

    // 2. IME1 DirectConv2D 3x3 s1 INT8 m8n16k8 across W = 5, 7, 8, 9, 13 (SeqIC + SplitIC, BIT-EXACT!).
    for (int64_t W : { int64_t{ 5 }, int64_t{ 7 }, int64_t{ 8 }, int64_t{ 9 }, int64_t{ 13 } }) {
        constexpr int64_t H = 3, OC = 21, mb = 8, nb = 16, kb = 8, IC = 48;
        const int64_t     kc     = IC / kb;  // 6
        const int64_t     ih     = H + 2;
        const int64_t     iw     = W + 2;
        const int64_t     wtiles = (iw + mb - 1) / mb;
        const int64_t     out_wt = (W + mb - 1) / mb;
        const int64_t     nc     = (OC + nb - 1) / nb;

        std::vector<int8_t> feat_nhwc(ih * iw * IC), w_ohwi(OC * 9 * IC);
        for (size_t i = 0; i < feat_nhwc.size(); ++i) {
            feat_nhwc[i] = static_cast<int8_t>(static_cast<int>(i * 5 % 17) - 8);
        }
        for (size_t i = 0; i < w_ohwi.size(); ++i) {
            w_ohwi[i] = static_cast<int8_t>(static_cast<int>(i * 9 % 19) - 9);
        }
        std::vector<int32_t> cols_sum(nc * nb, 7);
        std::vector<int8_t>  feat_packed, w_packed;
        PackDirectConvInputs(feat_nhwc, w_ohwi, ih, iw, IC, OC, mb, nb, kb, feat_packed, w_packed);

        const auto acc_art =
            get_spe_direct_conv2d_kchunk_acc_function<ConstPackedPtr<int8_t, Tile2D<mb, kb>>,
                                                      ConstPackedPtr<int8_t, Tile2D<nb, kb>>, 3, 3, 1, 1>(ime1_arch);
        ASSERT_NE(acc_art.fn, nullptr);
        EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kIme1));
        const auto fin_art = get_spe_dense_epilogue_finalize_function(
            ime1_arch, acc_art.acc_type, typeid(PackedPtr<int32_t, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
        ASSERT_NE(fin_art.fn, nullptr);

        const int64_t                tile_bytes   = acc_art.acc_tile_bytes;
        const std::array<int64_t, 3> acc_stride   = { out_wt * nc * tile_bytes, nc * tile_bytes, tile_bytes };
        const int64_t                split_stride = H * out_wt * nc * tile_bytes;
        const std::array<int64_t, 3> splits       = { 1, 2, 3 };
        std::vector<uint8_t>         partials(static_cast<size_t>(splits.size() * split_stride), 0);
        std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCD);
        spe_epilogue_params_t<float> ep{};
        ep.parameters.MMT4D.cols_sum          = cols_sum.data();
        ep.parameters.MMT4D.cols_sum_stride_0 = nb * 4;
        std::vector<int32_t> got_split(H * W * OC, 0), got_seq(H * W * OC, 0);
        run_on_ime1_worker([&]() {
            int64_t k_off = 0;
            for (size_t s = 0; s < splits.size(); ++s) {
                const int64_t kc_l = splits[s];
                auto          f_c  = SliceDirectFeatureKChunk(feat_packed, ih, wtiles, kc, k_off, kc_l, mb, kb);
                auto          w_c  = SlicePackedKChunk(w_packed, nc, kc, k_off, kc_l, 9 * nb * kb);
                const std::array<int64_t, 3> f_st = { wtiles * kc_l * mb * kb, kc_l * mb * kb, mb * kb };
                const std::array<int64_t, 4> w_st = { kc_l * 9 * nb * kb, 9 * nb * kb, 3 * nb * kb, nb * kb };
                acc_art.fn(f_c.data(), f_st, w_c.data(), w_st, partials.data() + static_cast<int64_t>(s) * split_stride,
                           acc_stride, H, W, OC, kc_l, true);
                acc_art.fn(f_c.data(), f_st, w_c.data(), w_st, seq_acc.data(), acc_stride, H, W, OC, kc_l, s == 0);
                k_off += kc_l;
            }
            for (int64_t h = 0; h < H; ++h) {
                fin_art.fn(partials.data() + h * acc_stride[0], { acc_stride[1], acc_stride[2] }, split_stride,
                           static_cast<int64_t>(splits.size()), nullptr, { 0, 0 }, got_split.data() + h * W * OC,
                           { mb * OC * 4, OC * 4 }, W, OC, 0, 0, &ep);
                fin_art.fn(seq_acc.data() + h * acc_stride[0], { acc_stride[1], acc_stride[2] }, 0, 1, nullptr,
                           { 0, 0 }, got_seq.data() + h * W * OC, { mb * OC * 4, OC * 4 }, W, OC, 0, 0, &ep);
            }
        });

        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                for (int64_t oc = 0; oc < OC; ++oc) {
                    int32_t expected = cols_sum[oc];
                    for (int64_t kh = 0; kh < 3; ++kh) {
                        for (int64_t kw = 0; kw < 3; ++kw) {
                            for (int64_t ic = 0; ic < IC; ++ic) {
                                expected += static_cast<int32_t>(feat_nhwc[((h + kh) * iw + (w + kw)) * IC + ic]) *
                                            static_cast<int32_t>(w_ohwi[((oc * 3 + kh) * 3 + kw) * IC + ic]);
                            }
                        }
                    }
                    EXPECT_EQ(got_split[(h * W + w) * OC + oc], expected)
                        << "IME1 DirectConv INT8 SplitIC W=" << W << " h=" << h << " w=" << w << " oc=" << oc;
                    EXPECT_EQ(got_seq[(h * W + w) * OC + oc], expected)
                        << "IME1 DirectConv INT8 SeqIC W=" << W << " h=" << h << " w=" << w << " oc=" << oc;
                }
            }
        }
    }

    // 3. IME1 DirectConv1D 1x{3,5,7,11} s1 INT8 m8n16k8 across W = 5, 8, 13 (SeqIC + SplitIC, BIT-EXACT!).
    VerifyDirectConv1xNI8<8, 16, 8>(ime1_arch, SpeKernelArch::kIme1, { 5, 8, 13 }, run_on_ime1_worker);
}
#endif

#if defined(SPACEMIT_SPEKERNEL_TEST_IME2)
TEST(SpeDenseKChunkTest, Ime2Mmt4dAndDirectConvFp16AndInt8MatchUpstream) {
    const auto       backend = spert::default_backend();
    const auto       info    = spert::backend_info(backend);
    SpineArchInfoDef arch_info{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info, static_cast<SpineCoreArchID>(info.core_arch_id));
    if (!(arch_info.fields.core_ext_info.fields.ime & 2) || info.vlen != 128) {
        GTEST_SKIP() << "Requires IME2 and VLEN=1024";
    }
    // K3 A100 IME2 cores are managed by spert; execute IME2 instructions on a spert worker.
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto run_on_ime2_worker = [&](auto && fn) {
        auto fut = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) { fn(); });
        ASSERT_TRUE(fut.valid());
        ASSERT_EQ(fut.sync(), spert::Status::Ok);
    };
    const uint64_t ime2_arch = MakeArch(true, 2U, 128);

    // 0. IME2 FP16 +4097/-4096 cancellation & HP bias rounding boundary on real fused IME2 asm!
    VerifyFp16CancellationAndHpBias(ime2_arch, SpeKernelArch::kIme2, run_on_ime2_worker);

    // 1. IME2 FP16 MMT4D m16n32k8 (BOTH SeqK init_zero=false AND SplitK, all 4 retained epilogues).
    {
        constexpr int64_t M = 35, N = 67, K = 96;
        constexpr int64_t mb = 16, nb = 32, kb = 8;
        const int64_t     mc = (M + mb - 1) / mb;
        const int64_t     nc = (N + nb - 1) / nb;
        const int64_t     kc = K / kb;  // 12

        std::vector<_spe_fp16_> a_raw(M * K), b_raw(N * K);
        for (size_t i = 0; i < a_raw.size(); ++i) {
            a_raw[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 7 % 17) - 8) * 0.0625f);
        }
        for (size_t i = 0; i < b_raw.size(); ++i) {
            b_raw[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 11 % 19) - 9) * 0.0625f);
        }
        std::vector<_spe_fp16_> a_pack, b_pack;
        PackMatrixA(a_raw, M, K, mb, kb, a_pack);
        PackMatrixB(b_raw, N, K, nb, kb, false, b_pack);

        std::vector<float>      bias(nc * nb, 0.0f);
        std::vector<_spe_fp16_> hp_bias(nc * nb, static_cast<_spe_fp16_>(0.0f));
        for (int64_t i = 0; i < N; ++i) {
            bias[i]    = -0.25f + 0.05f * static_cast<float>(i % 7);
            hp_bias[i] = static_cast<_spe_fp16_>(bias[i]);
        }
        spe_epilogue_params_t<float> ep{};
        ep.parameters.AddBias.bias           = bias.data();
        ep.parameters.AddBias.bias_stride_0  = nb * 4;
        ep.parameters.MinMaxClip.f_min_value = -2.0f;
        ep.parameters.MinMaxClip.f_max_value = 3.0f;

        spe_epilogue_params_t<float> ep_hp{};
        ep_hp.parameters.AddBias.bias           = reinterpret_cast<float *>(hp_bias.data());
        ep_hp.parameters.AddBias.bias_stride_0  = nb * 2;
        ep_hp.parameters.MinMaxClip.f_min_value = -2.0f;
        ep_hp.parameters.MinMaxClip.f_max_value = 3.0f;

        const auto acc_art = get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<_spe_fp16_, Tile2D<mb, kb>>,
                                                               ConstPackedPtr<_spe_fp16_, Tile2D<nb, kb>>>(ime2_arch);
        ASSERT_NE(acc_art.fn, nullptr);
        EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kIme2));
        EXPECT_EQ(acc_art.acc_tile_bytes, 2048);
        EXPECT_EQ(acc_art.acc_type, std::type_index(typeid(ConstPackedPtr<float, Ime2AccTile>)));

        const auto fin_clip = get_spe_dense_epilogue_finalize_function(ime2_arch, acc_art.acc_type,
                                                                       typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>),
                                                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
        const auto fin_hp   = get_spe_dense_epilogue_finalize_function(ime2_arch, acc_art.acc_type,
                                                                       typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>),
                                                                       EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP);
        const auto fin_none = get_spe_dense_epilogue_finalize_function(
            ime2_arch, acc_art.acc_type, typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
        ASSERT_NE(fin_clip.fn, nullptr);
        ASSERT_NE(fin_hp.fn, nullptr);
        ASSERT_NE(fin_none.fn, nullptr);

        const std::array<int64_t, 2> out_stride = { mb * N * 2, N * 2 };
        const int64_t                rhs_pitch  = N + 11;
        const std::array<int64_t, 2> rhs_stride = { mb * rhs_pitch * 2, rhs_pitch * 2 };
        std::vector<_spe_fp16_>      ref(M * N), got_split(M * N), got_seq(M * N), ref_hp(M * N), got_hp(M * N);
        std::vector<_spe_fp16_> ref_add(M * N), got_add_ip(M * N), got_add_oop(M * N, static_cast<_spe_fp16_>(-77.0f));
        std::vector<_spe_fp16_> ref_hp_add(M * N), got_hp_add_ip(M * N),
            got_hp_add_oop(M * N, static_cast<_spe_fp16_>(-77.0f));
        std::vector<_spe_fp16_> rhs_pitched(static_cast<size_t>(M * rhs_pitch), static_cast<_spe_fp16_>(99.0f));
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                const auto v =
                    static_cast<_spe_fp16_>(static_cast<float>(static_cast<int>((r * N + c) * 3 % 17) - 8) * 0.25f);
                got_add_ip[r * N + c]          = v;
                got_hp_add_ip[r * N + c]       = v;
                rhs_pitched[r * rhs_pitch + c] = v;
            }
        }
        const std::vector<_spe_fp16_> rhs_orig        = rhs_pitched;
        const int64_t                 tile_bytes      = acc_art.acc_tile_bytes;
        const std::array<int64_t, 2>  acc_tile_stride = { nc * tile_bytes, tile_bytes };
        const int64_t                 split_stride    = mc * nc * tile_bytes;
        const std::array<int64_t, 3>  splits          = { 5, 4, 3 };
        std::vector<uint8_t>          partials(static_cast<size_t>(splits.size() * split_stride), 0);
        std::vector<uint8_t>          seq_acc(static_cast<size_t>(split_stride), 0xCC);
        using F16LhsV = ConstPackedPtr<_spe_fp16_, Tile2D<mb, kb>>;
        using F16RhsV = ConstPackedPtr<_spe_fp16_, Tile2D<nb, kb>>;
        using F16OutV = PackedPtr<_spe_fp16_, Tile2D<1, 1>>;
        run_on_ime2_worker([&]() {
            mlir::speir::spekernel::ime2::spe_mmt4d_v2<F16LhsV, F16RhsV, F16OutV, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                F16LhsV(a_pack.data()), { kc * mb * kb * 2, mb * kb * 2 }, F16RhsV(b_pack.data()),
                { kc * nb * kb * 2, nb * kb * 2 }, F16OutV(ref.data()), out_stride, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime2::spe_mmt4d_v2<F16LhsV, F16RhsV, F16OutV, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>(
                F16LhsV(a_pack.data()), { kc * mb * kb * 2, mb * kb * 2 }, F16RhsV(b_pack.data()),
                { kc * nb * kb * 2, nb * kb * 2 }, F16OutV(ref_hp.data()), out_stride, M, N, K, 0, 0, &ep_hp);
            mlir::speir::spekernel::ime2::spe_mmt4d_add_v2<F16LhsV, F16RhsV, F16OutV,
                                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                F16LhsV(a_pack.data()), { kc * mb * kb * 2, mb * kb * 2 }, F16RhsV(b_pack.data()),
                { kc * nb * kb * 2, nb * kb * 2 }, ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(rhs_pitched.data()),
                rhs_stride, F16OutV(ref_add.data()), out_stride, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime2::spe_mmt4d_add_v2<F16LhsV, F16RhsV, F16OutV,
                                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>(
                F16LhsV(a_pack.data()), { kc * mb * kb * 2, mb * kb * 2 }, F16RhsV(b_pack.data()),
                { kc * nb * kb * 2, nb * kb * 2 }, ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(rhs_pitched.data()),
                rhs_stride, F16OutV(ref_hp_add.data()), out_stride, M, N, K, 0, 0, &ep_hp);

            int64_t k_off = 0;
            for (size_t s = 0; s < splits.size(); ++s) {
                auto a_c = SlicePackedKChunk(a_pack, mc, kc, k_off, splits[s], mb * kb);
                auto b_c = SlicePackedKChunk(b_pack, nc, kc, k_off, splits[s], nb * kb);
                acc_art.fn(a_c.data(), { splits[s] * mb * kb * 2, mb * kb * 2 }, b_c.data(),
                           { splits[s] * nb * kb * 2, nb * kb * 2 },
                           partials.data() + static_cast<int64_t>(s) * split_stride, acc_tile_stride, M, N, splits[s],
                           true);
                // SeqK continuation (init_zero=false for s > 0).
                acc_art.fn(a_c.data(), { splits[s] * mb * kb * 2, mb * kb * 2 }, b_c.data(),
                           { splits[s] * nb * kb * 2, nb * kb * 2 }, seq_acc.data(), acc_tile_stride, M, N, splits[s],
                           s == 0);
                k_off += splits[s];
            }
            fin_clip.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()), nullptr,
                        { 0, 0 }, got_split.data(), out_stride, M, N, 0, 0, &ep);
            fin_clip.fn(seq_acc.data(), acc_tile_stride, 0, 1, nullptr, { 0, 0 }, got_seq.data(), out_stride, M, N, 0,
                        0, &ep);
            fin_hp.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()), nullptr,
                      { 0, 0 }, got_hp.data(), out_stride, M, N, 0, 0, &ep_hp);
            // Residual add: in-place and out-of-place pitched for BOTH ADD_BIAS_MINMAXCLIP and HP_ADD_BIAS_MINMAXCLIP.
            fin_clip.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                        got_add_ip.data(), out_stride, got_add_ip.data(), out_stride, M, N, 0, 0, &ep);
            fin_clip.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                        rhs_pitched.data(), rhs_stride, got_add_oop.data(), out_stride, M, N, 0, 0, &ep);
            fin_hp.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                      got_hp_add_ip.data(), out_stride, got_hp_add_ip.data(), out_stride, M, N, 0, 0, &ep_hp);
            fin_hp.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                      rhs_pitched.data(), rhs_stride, got_hp_add_oop.data(), out_stride, M, N, 0, 0, &ep_hp);
        });
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(static_cast<float>(got_split[i]), static_cast<float>(ref[i]), 5e-3f)
                << "IME2 FP16 SplitK mismatch at " << i;
            EXPECT_NEAR(static_cast<float>(got_seq[i]), static_cast<float>(ref[i]), 5e-3f)
                << "IME2 FP16 SeqK mismatch at " << i;
            EXPECT_NEAR(static_cast<float>(got_hp[i]), static_cast<float>(ref_hp[i]), 5e-3f)
                << "IME2 FP16 HP mismatch at " << i;
            EXPECT_NEAR(static_cast<float>(got_add_ip[i]), static_cast<float>(ref_add[i]), 5e-3f)
                << "IME2 FP16 in-place add mismatch at " << i;
            EXPECT_NEAR(static_cast<float>(got_add_oop[i]), static_cast<float>(ref_add[i]), 5e-3f)
                << "IME2 FP16 out-of-place add mismatch at " << i;
            EXPECT_NEAR(static_cast<float>(got_hp_add_ip[i]), static_cast<float>(ref_hp_add[i]), 5e-3f)
                << "IME2 FP16 HP in-place add mismatch at " << i;
            EXPECT_NEAR(static_cast<float>(got_hp_add_oop[i]), static_cast<float>(ref_hp_add[i]), 5e-3f)
                << "IME2 FP16 HP out-of-place add mismatch at " << i;
        }
        EXPECT_EQ(std::memcmp(rhs_pitched.data(), rhs_orig.data(), rhs_orig.size() * 2), 0);
        // Verify hardware v16..v31 dump matches standard PackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>>.
        std::vector<float> unpacked_acc(static_cast<size_t>(M * N), 0.0f);
        mlir::speir::unpack_matrix_ref(
            ConstPackedPtr<float, Ime2AccTile>(reinterpret_cast<const float *>(seq_acc.data())), static_cast<size_t>(M),
            static_cast<size_t>(N), static_cast<size_t>(N), unpacked_acc.data());
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                float ref_dot = 0.0f;
                for (int64_t k = 0; k < K; ++k) {
                    ref_dot += static_cast<float>(a_raw[r * K + k]) * static_cast<float>(b_raw[c * K + k]);
                }
                EXPECT_NEAR(unpacked_acc[r * N + c], ref_dot, 5e-3f)
                    << "IME2 FP16 TileLayout<R<2>,C<4>,R<8>,C<8>> unpack mismatch at (" << r << "," << c << ")";
            }
        }
    }

    // 2. IME2 INT8 MMT4D m16n32k16 (BOTH SeqK init_zero=false AND SplitK, all 5 retained epilogues BIT-EXACT!).
    {
        constexpr int64_t M = 35, N = 67, K = 112;
        constexpr int64_t mb = 16, nb = 32, kb = 16;
        const int64_t     mc = (M + mb - 1) / mb;
        const int64_t     nc = (N + nb - 1) / nb;
        const int64_t     kc = K / kb;  // 7

        std::vector<int8_t> a_raw(M * K), b_raw(N * K);
        for (size_t i = 0; i < a_raw.size(); ++i) {
            a_raw[i] = static_cast<int8_t>(static_cast<int>(i * 7 % 25) - 12);
        }
        for (size_t i = 0; i < b_raw.size(); ++i) {
            b_raw[i] = static_cast<int8_t>(static_cast<int>(i * 11 % 21) - 10);
        }
        std::vector<int8_t> a_pack, b_pack;
        PackMatrixA(a_raw, M, K, mb, kb, a_pack);
        PackMatrixB(b_raw, N, K, nb, kb, false, b_pack);

        std::vector<int32_t> cols_sum(nc * nb, 0), rows_sum(mc * mb, 0);
        std::vector<float>   scales(nc * nb, 0.005f), bias(nc * nb, 0.1f);
        for (int64_t i = 0; i < N; ++i) {
            cols_sum[i] = static_cast<int32_t>((i % 7) * 19 - 50);
        }
        for (int64_t i = 0; i < M; ++i) {
            rows_sum[i] = static_cast<int32_t>((i % 5) * 13 - 25);
        }

        spe_epilogue_params_t<float> ep{};
        ep.parameters.MMT4D.cols_sum                   = cols_sum.data();
        ep.parameters.MMT4D.cols_sum_stride_0          = nb * 4;
        ep.parameters.MMT4D.rows_sum                   = rows_sum.data();
        ep.parameters.MMT4D.rows_sum_stride_0          = mb * 4;
        ep.parameters.ReQuantAndDeQuant.scale          = scales.data();
        ep.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * 4;
        ep.parameters.ReQuantAndDeQuant.zero_point     = -3;
        ep.parameters.AddBias.bias                     = bias.data();
        ep.parameters.AddBias.bias_stride_0            = nb * 4;
        ep.parameters.MinMaxClip.min_value             = -125;
        ep.parameters.MinMaxClip.max_value             = 125;
        ep.parameters.MinMaxClip.f_min_value           = -3.0f;
        ep.parameters.MinMaxClip.f_max_value           = 4.0f;
        ep.parameters.InplaceAddOrMul.rhs_scale        = 0.05f;
        ep.parameters.InplaceAddOrMul.rhs_zero_point   = 3;
        ep.parameters.InplaceAddOrMul.out_scale        = 8.0f;
        ep.parameters.InplaceAddOrMul.out_zero_point   = -5;

        const auto acc_art = get_spe_mmt4d_kchunk_acc_function<ConstPackedPtr<int8_t, Tile2D<mb, kb>>,
                                                               ConstPackedPtr<int8_t, Tile2D<nb, kb>>>(ime2_arch);
        ASSERT_NE(acc_art.fn, nullptr);
        EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kIme2));

        const auto fin_rq   = get_spe_dense_epilogue_finalize_function(ime2_arch, acc_art.acc_type,
                                                                       typeid(PackedPtr<int8_t, Tile2D<1, 1>>),
                                                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
        const auto fin_dq32 = get_spe_dense_epilogue_finalize_function(ime2_arch, acc_art.acc_type,
                                                                       typeid(PackedPtr<float, Tile2D<1, 1>>),
                                                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
        const auto fin_dq16 = get_spe_dense_epilogue_finalize_function(ime2_arch, acc_art.acc_type,
                                                                       typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>),
                                                                       EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
        const auto fin_i32  = get_spe_dense_epilogue_finalize_function(
            ime2_arch, acc_art.acc_type, typeid(PackedPtr<int32_t, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
        ASSERT_NE(fin_rq.fn, nullptr);
        ASSERT_NE(fin_dq32.fn, nullptr);
        ASSERT_NE(fin_dq16.fn, nullptr);
        ASSERT_NE(fin_i32.fn, nullptr);

        std::vector<int8_t>     ref_rq(M * N), got_rq_split(M * N), got_rq_seq(M * N);
        std::vector<int8_t>     ref_ip(M * N), got_ip(M * N), got_oop(M * N, -77);
        const int64_t           rhs_pitch = N + 13;
        std::vector<int8_t>     rhs_pitched(static_cast<size_t>(M * rhs_pitch), 99);
        std::vector<float>      ref_dq32(M * N), got_dq32(M * N);
        std::vector<float>      ref_dq32_add(M * N), got_dq32_ip(M * N), got_dq32_oop(M * N, -77.0f);
        std::vector<float>      rhs_f32_pitched(static_cast<size_t>(M * rhs_pitch), 99.0f);
        std::vector<_spe_fp16_> ref_dq16(M * N), got_dq16(M * N);
        std::vector<_spe_fp16_> ref_dq16_add(M * N), got_dq16_ip(M * N),
            got_dq16_oop(M * N, static_cast<_spe_fp16_>(-77.0f));
        std::vector<_spe_fp16_> rhs_f16_pitched(static_cast<size_t>(M * rhs_pitch), static_cast<_spe_fp16_>(99.0f));
        std::vector<int32_t>    ref_i32(M * N), got_i32(M * N);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                const auto  v                      = static_cast<int8_t>(static_cast<int>((r * N + c) * 3 % 31) - 15);
                const float vf                     = static_cast<float>(v) * 0.25f;
                got_ip[r * N + c]                  = v;
                rhs_pitched[r * rhs_pitch + c]     = v;
                got_dq32_ip[r * N + c]             = vf;
                rhs_f32_pitched[r * rhs_pitch + c] = vf;
                got_dq16_ip[r * N + c]             = static_cast<_spe_fp16_>(vf);
                rhs_f16_pitched[r * rhs_pitch + c] = static_cast<_spe_fp16_>(vf);
            }
        }
        const std::vector<int8_t>     rhs_pitched_orig = rhs_pitched;
        const std::vector<float>      rhs_f32_orig     = rhs_f32_pitched;
        const std::vector<_spe_fp16_> rhs_f16_orig     = rhs_f16_pitched;

        const int64_t                tile_bytes      = acc_art.acc_tile_bytes;
        const std::array<int64_t, 2> acc_tile_stride = { nc * tile_bytes, tile_bytes };
        const int64_t                split_stride    = mc * nc * tile_bytes;
        const std::array<int64_t, 3> splits          = { 3, 2, 2 };
        std::vector<uint8_t>         partials(static_cast<size_t>(splits.size() * split_stride), 0);
        std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCC);
        using I8LhsV = ConstPackedPtr<int8_t, Tile2D<mb, kb>>;
        using I8RhsV = ConstPackedPtr<int8_t, Tile2D<nb, kb>>;
        run_on_ime2_worker([&]() {
            mlir::speir::spekernel::ime2::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<int8_t, Tile2D<1, 1>>,
                                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<int8_t, Tile2D<1, 1>>(ref_rq.data()), { mb * N, N }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime2::spe_mmt4d_add_quantize_v2<I8LhsV, I8RhsV, PackedPtr<int8_t, Tile2D<1, 1>>,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                ConstPackedPtr<int8_t, Tile2D<1, 1>>(rhs_pitched.data()), { mb * rhs_pitch, rhs_pitch },
                PackedPtr<int8_t, Tile2D<1, 1>>(ref_ip.data()), { mb * N, N }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime2::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<float, Tile2D<1, 1>>,
                                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<float, Tile2D<1, 1>>(ref_dq32.data()), { mb * N * 4, N * 4 }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime2::spe_mmt4d_add_quantize_v2<I8LhsV, I8RhsV, PackedPtr<float, Tile2D<1, 1>>,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                ConstPackedPtr<float, Tile2D<1, 1>>(rhs_f32_pitched.data()), { mb * rhs_pitch * 4, rhs_pitch * 4 },
                PackedPtr<float, Tile2D<1, 1>>(ref_dq32_add.data()), { mb * N * 4, N * 4 }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime2::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<_spe_fp16_, Tile2D<1, 1>>(ref_dq16.data()), { mb * N * 2, N * 2 }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::ime2::spe_mmt4d_add_quantize_v2<I8LhsV, I8RhsV, PackedPtr<_spe_fp16_, Tile2D<1, 1>>,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>(rhs_f16_pitched.data()), { mb * rhs_pitch * 2, rhs_pitch * 2 },
                PackedPtr<_spe_fp16_, Tile2D<1, 1>>(ref_dq16_add.data()), { mb * N * 2, N * 2 }, M, N, K, 0, 0, &ep);
            mlir::speir::spekernel::scalar::spe_mmt4d_quantize_v2<I8LhsV, I8RhsV, PackedPtr<int32_t, Tile2D<1, 1>>,
                                                                  EPILOGUE_TYPE_NONE>(
                I8LhsV(a_pack.data()), { kc * mb * kb, mb * kb }, I8RhsV(b_pack.data()), { kc * nb * kb, nb * kb },
                PackedPtr<int32_t, Tile2D<1, 1>>(ref_i32.data()), { mb * N * 4, N * 4 }, M, N, K, 0, 0, &ep);

            int64_t k_off = 0;
            for (size_t s = 0; s < splits.size(); ++s) {
                auto a_c = SlicePackedKChunk(a_pack, mc, kc, k_off, splits[s], mb * kb);
                auto b_c = SlicePackedKChunk(b_pack, nc, kc, k_off, splits[s], nb * kb);
                acc_art.fn(a_c.data(), { splits[s] * mb * kb, mb * kb }, b_c.data(), { splits[s] * nb * kb, nb * kb },
                           partials.data() + static_cast<int64_t>(s) * split_stride, acc_tile_stride, M, N, splits[s],
                           true);
                acc_art.fn(a_c.data(), { splits[s] * mb * kb, mb * kb }, b_c.data(), { splits[s] * nb * kb, nb * kb },
                           seq_acc.data(), acc_tile_stride, M, N, splits[s], s == 0);
                k_off += splits[s];
            }
            fin_rq.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()), nullptr,
                      { 0, 0 }, got_rq_split.data(), { mb * N, N }, M, N, 0, 0, &ep);
            fin_rq.fn(seq_acc.data(), acc_tile_stride, 0, 1, nullptr, { 0, 0 }, got_rq_seq.data(), { mb * N, N }, M, N,
                      0, 0, &ep);
            // Residual add (REQUANT, DEQUANT F32, DEQUANT F16): in-place (out_rhs==out) AND out-of-place pitched.
            fin_rq.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                      got_ip.data(), { mb * N, N }, got_ip.data(), { mb * N, N }, M, N, 0, 0, &ep);
            fin_rq.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                      rhs_pitched.data(), { mb * rhs_pitch, rhs_pitch }, got_oop.data(), { mb * N, N }, M, N, 0, 0,
                      &ep);
            fin_dq32.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()), nullptr,
                        { 0, 0 }, got_dq32.data(), { mb * N * 4, N * 4 }, M, N, 0, 0, &ep);
            fin_dq32.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                        got_dq32_ip.data(), { mb * N * 4, N * 4 }, got_dq32_ip.data(), { mb * N * 4, N * 4 }, M, N, 0,
                        0, &ep);
            fin_dq32.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                        rhs_f32_pitched.data(), { mb * rhs_pitch * 4, rhs_pitch * 4 }, got_dq32_oop.data(),
                        { mb * N * 4, N * 4 }, M, N, 0, 0, &ep);
            fin_dq16.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()), nullptr,
                        { 0, 0 }, got_dq16.data(), { mb * N * 2, N * 2 }, M, N, 0, 0, &ep);
            fin_dq16.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                        got_dq16_ip.data(), { mb * N * 2, N * 2 }, got_dq16_ip.data(), { mb * N * 2, N * 2 }, M, N, 0,
                        0, &ep);
            fin_dq16.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()),
                        rhs_f16_pitched.data(), { mb * rhs_pitch * 2, rhs_pitch * 2 }, got_dq16_oop.data(),
                        { mb * N * 2, N * 2 }, M, N, 0, 0, &ep);
            fin_i32.fn(partials.data(), acc_tile_stride, split_stride, static_cast<int64_t>(splits.size()), nullptr,
                       { 0, 0 }, got_i32.data(), { mb * N * 4, N * 4 }, M, N, 0, 0, &ep);
        });
        EXPECT_EQ(got_rq_split, ref_rq);
        EXPECT_EQ(got_rq_seq, ref_rq);
        EXPECT_EQ(got_ip, ref_ip);
        EXPECT_EQ(got_oop, ref_ip);
        EXPECT_EQ(rhs_pitched, rhs_pitched_orig);
        EXPECT_EQ(got_dq32, ref_dq32);
        EXPECT_EQ(got_dq32_ip, ref_dq32_add);
        EXPECT_EQ(got_dq32_oop, ref_dq32_add);
        EXPECT_EQ(rhs_f32_pitched, rhs_f32_orig);
        EXPECT_EQ(std::memcmp(got_dq16.data(), ref_dq16.data(), ref_dq16.size() * 2), 0);
        EXPECT_EQ(std::memcmp(got_dq16_ip.data(), ref_dq16_add.data(), ref_dq16_add.size() * 2), 0);
        EXPECT_EQ(std::memcmp(got_dq16_oop.data(), ref_dq16_add.data(), ref_dq16_add.size() * 2), 0);
        EXPECT_EQ(std::memcmp(rhs_f16_pitched.data(), rhs_f16_orig.data(), rhs_f16_orig.size() * 2), 0);
        EXPECT_EQ(got_i32, ref_i32);
        // Verify hardware v16..v31 dump matches standard PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>> bit-for-bit.
        std::vector<int32_t> unpacked_i32(static_cast<size_t>(M * N), 0);
        mlir::speir::unpack_matrix_ref(
            ConstPackedPtr<int32_t, Ime2AccTile>(reinterpret_cast<const int32_t *>(seq_acc.data())),
            static_cast<size_t>(M), static_cast<size_t>(N), static_cast<size_t>(N), unpacked_i32.data());
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                int32_t ref_dot = 0;
                for (int64_t k = 0; k < K; ++k) {
                    ref_dot += static_cast<int32_t>(a_raw[r * K + k]) * static_cast<int32_t>(b_raw[c * K + k]);
                }
                EXPECT_EQ(unpacked_i32[r * N + c], ref_dot)
                    << "IME2 INT8 TileLayout<R<2>,C<4>,R<8>,C<8>> unpack mismatch at (" << r << "," << c << ")";
            }
        }
    }

    // 3. IME2 DirectConv2D 3x3 s1: BOTH FP16 AND INT8, across W = 13, 14, 15, 16, 17, 21, SeqIC + SplitIC!
    for (int64_t W : { int64_t{ 13 }, int64_t{ 14 }, int64_t{ 15 }, int64_t{ 16 }, int64_t{ 17 }, int64_t{ 21 } }) {
        constexpr int64_t H = 3, OC = 37;
        // 3a. FP16 m16n32k8, kc = 6 split into [1, 2, 3] (covers kc==1, kc==2, kc>=3, SeqIC + SplitIC!).
        {
            constexpr int64_t mb = 16, nb = 32, kb = 8, IC = 48;
            const int64_t     kc     = IC / kb;
            const int64_t     ih     = H + 2;
            const int64_t     iw     = W + 2;
            const int64_t     wtiles = (iw + mb - 1) / mb;
            const int64_t     out_wt = (W + mb - 1) / mb;
            const int64_t     nc     = (OC + nb - 1) / nb;

            std::vector<_spe_fp16_> feat_nhwc(ih * iw * IC), w_ohwi(OC * 9 * IC);
            for (size_t i = 0; i < feat_nhwc.size(); ++i) {
                feat_nhwc[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 5 % 17) - 8) * 0.125f);
            }
            for (size_t i = 0; i < w_ohwi.size(); ++i) {
                w_ohwi[i] = static_cast<_spe_fp16_>((static_cast<int>(i * 9 % 19) - 9) * 0.0625f);
            }
            std::vector<float> bias(nc * nb, 0.0f);
            for (int64_t oc = 0; oc < OC; ++oc) {
                bias[oc] = -0.2f + 0.03f * static_cast<float>(oc % 9);
            }

            std::vector<_spe_fp16_> feat_packed, w_packed;
            PackDirectConvInputs(feat_nhwc, w_ohwi, ih, iw, IC, OC, mb, nb, kb, feat_packed, w_packed);

            const auto acc_art =
                get_spe_direct_conv2d_kchunk_acc_function<ConstPackedPtr<_spe_fp16_, Tile2D<mb, kb>>,
                                                          ConstPackedPtr<_spe_fp16_, Tile2D<nb, kb>>, 3, 3, 1, 1>(
                    ime2_arch);
            ASSERT_NE(acc_art.fn, nullptr);
            EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kIme2));
            const auto fin_art = get_spe_dense_epilogue_finalize_function(ime2_arch, acc_art.acc_type,
                                                                          typeid(PackedPtr<_spe_fp16_, Tile2D<1, 1>>),
                                                                          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
            ASSERT_NE(fin_art.fn, nullptr);

            const int64_t                tile_bytes   = acc_art.acc_tile_bytes;
            const std::array<int64_t, 3> acc_stride   = { out_wt * nc * tile_bytes, nc * tile_bytes, tile_bytes };
            const int64_t                split_stride = H * out_wt * nc * tile_bytes;
            const std::array<int64_t, 3> splits       = { 1, 2, 3 };
            std::vector<uint8_t>         partials(static_cast<size_t>(splits.size() * split_stride), 0);
            std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCD);
            spe_epilogue_params_t<float> ep{};
            ep.parameters.AddBias.bias           = bias.data();
            ep.parameters.AddBias.bias_stride_0  = nb * 4;
            ep.parameters.MinMaxClip.f_min_value = -2.0f;
            ep.parameters.MinMaxClip.f_max_value = 3.0f;
            std::vector<_spe_fp16_> got_split(H * W * OC), got_seq(H * W * OC);
            run_on_ime2_worker([&]() {
                int64_t k_off = 0;
                for (size_t s = 0; s < splits.size(); ++s) {
                    const int64_t kc_l = splits[s];
                    auto          f_c  = SliceDirectFeatureKChunk(feat_packed, ih, wtiles, kc, k_off, kc_l, mb, kb);
                    auto          w_c  = SlicePackedKChunk(w_packed, nc, kc, k_off, kc_l, 9 * nb * kb);
                    const std::array<int64_t, 3> f_st = { wtiles * kc_l * mb * kb * 2, kc_l * mb * kb * 2,
                                                          mb * kb * 2 };
                    const std::array<int64_t, 4> w_st = { kc_l * 9 * nb * kb * 2, 9 * nb * kb * 2, 3 * nb * kb * 2,
                                                          nb * kb * 2 };
                    acc_art.fn(f_c.data(), f_st, w_c.data(), w_st,
                               partials.data() + static_cast<int64_t>(s) * split_stride, acc_stride, H, W, OC, kc_l,
                               true);
                    acc_art.fn(f_c.data(), f_st, w_c.data(), w_st, seq_acc.data(), acc_stride, H, W, OC, kc_l, s == 0);
                    k_off += kc_l;
                }
                for (int64_t h = 0; h < H; ++h) {
                    fin_art.fn(partials.data() + h * acc_stride[0], { acc_stride[1], acc_stride[2] }, split_stride,
                               static_cast<int64_t>(splits.size()), nullptr, { 0, 0 }, got_split.data() + h * W * OC,
                               { mb * OC * 2, OC * 2 }, W, OC, 0, 0, &ep);
                    fin_art.fn(seq_acc.data() + h * acc_stride[0], { acc_stride[1], acc_stride[2] }, 0, 1, nullptr,
                               { 0, 0 }, got_seq.data() + h * W * OC, { mb * OC * 2, OC * 2 }, W, OC, 0, 0, &ep);
                }
            });
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    for (int64_t oc = 0; oc < OC; ++oc) {
                        float acc = bias[oc];
                        for (int64_t kh = 0; kh < 3; ++kh) {
                            for (int64_t kw = 0; kw < 3; ++kw) {
                                for (int64_t ic = 0; ic < IC; ++ic) {
                                    acc += static_cast<float>(feat_nhwc[((h + kh) * iw + (w + kw)) * IC + ic]) *
                                           static_cast<float>(w_ohwi[((oc * 3 + kh) * 3 + kw) * IC + ic]);
                                }
                            }
                        }
                        const float expected =
                            static_cast<float>(static_cast<_spe_fp16_>(std::clamp(acc, -2.0f, 3.0f)));
                        EXPECT_NEAR(static_cast<float>(got_split[(h * W + w) * OC + oc]), expected, 5e-3f)
                            << "IME2 DirectConv FP16 SplitIC W=" << W << " h=" << h << " w=" << w << " oc=" << oc;
                        EXPECT_NEAR(static_cast<float>(got_seq[(h * W + w) * OC + oc]), expected, 5e-3f)
                            << "IME2 DirectConv FP16 SeqIC W=" << W << " h=" << h << " w=" << w << " oc=" << oc;
                    }
                }
            }
        }

        // 3b. INT8 m16n32k16, kc = 6 split into [1, 2, 3] (SeqIC + SplitIC, BIT-EXACT!).
        {
            constexpr int64_t mb = 16, nb = 32, kb = 16, IC = 96;
            const int64_t     kc     = IC / kb;
            const int64_t     ih     = H + 2;
            const int64_t     iw     = W + 2;
            const int64_t     wtiles = (iw + mb - 1) / mb;
            const int64_t     out_wt = (W + mb - 1) / mb;
            const int64_t     nc     = (OC + nb - 1) / nb;

            std::vector<int8_t> feat_nhwc(ih * iw * IC), w_ohwi(OC * 9 * IC);
            for (size_t i = 0; i < feat_nhwc.size(); ++i) {
                feat_nhwc[i] = static_cast<int8_t>(static_cast<int>(i * 5 % 17) - 8);
            }
            for (size_t i = 0; i < w_ohwi.size(); ++i) {
                w_ohwi[i] = static_cast<int8_t>(static_cast<int>(i * 9 % 19) - 9);
            }
            std::vector<int32_t> cols_sum(nc * nb, 7);

            std::vector<int8_t> feat_packed, w_packed;
            PackDirectConvInputs(feat_nhwc, w_ohwi, ih, iw, IC, OC, mb, nb, kb, feat_packed, w_packed);

            const auto acc_art = get_spe_direct_conv2d_kchunk_acc_function<
                ConstPackedPtr<int8_t, Tile2D<mb, kb>>, ConstPackedPtr<int8_t, Tile2D<nb, kb>>, 3, 3, 1, 1>(ime2_arch);
            ASSERT_NE(acc_art.fn, nullptr);
            EXPECT_EQ(acc_art.arch, static_cast<uint8_t>(SpeKernelArch::kIme2));
            const auto fin_art = get_spe_dense_epilogue_finalize_function(
                ime2_arch, acc_art.acc_type, typeid(PackedPtr<int32_t, Tile2D<1, 1>>), EPILOGUE_TYPE_NONE);
            ASSERT_NE(fin_art.fn, nullptr);

            const int64_t                tile_bytes   = acc_art.acc_tile_bytes;
            const std::array<int64_t, 3> acc_stride   = { out_wt * nc * tile_bytes, nc * tile_bytes, tile_bytes };
            const int64_t                split_stride = H * out_wt * nc * tile_bytes;
            const std::array<int64_t, 3> splits       = { 1, 2, 3 };
            std::vector<uint8_t>         partials(static_cast<size_t>(splits.size() * split_stride), 0);
            std::vector<uint8_t>         seq_acc(static_cast<size_t>(split_stride), 0xCD);
            spe_epilogue_params_t<float> ep{};
            ep.parameters.MMT4D.cols_sum          = cols_sum.data();
            ep.parameters.MMT4D.cols_sum_stride_0 = nb * 4;
            std::vector<int32_t> got_split(H * W * OC, 0), got_seq(H * W * OC, 0);
            run_on_ime2_worker([&]() {
                int64_t k_off = 0;
                for (size_t s = 0; s < splits.size(); ++s) {
                    const int64_t kc_l = splits[s];
                    auto          f_c  = SliceDirectFeatureKChunk(feat_packed, ih, wtiles, kc, k_off, kc_l, mb, kb);
                    auto          w_c  = SlicePackedKChunk(w_packed, nc, kc, k_off, kc_l, 9 * nb * kb);
                    const std::array<int64_t, 3> f_st = { wtiles * kc_l * mb * kb, kc_l * mb * kb, mb * kb };
                    const std::array<int64_t, 4> w_st = { kc_l * 9 * nb * kb, 9 * nb * kb, 3 * nb * kb, nb * kb };
                    acc_art.fn(f_c.data(), f_st, w_c.data(), w_st,
                               partials.data() + static_cast<int64_t>(s) * split_stride, acc_stride, H, W, OC, kc_l,
                               true);
                    acc_art.fn(f_c.data(), f_st, w_c.data(), w_st, seq_acc.data(), acc_stride, H, W, OC, kc_l, s == 0);
                    k_off += kc_l;
                }
                for (int64_t h = 0; h < H; ++h) {
                    fin_art.fn(partials.data() + h * acc_stride[0], { acc_stride[1], acc_stride[2] }, split_stride,
                               static_cast<int64_t>(splits.size()), nullptr, { 0, 0 }, got_split.data() + h * W * OC,
                               { mb * OC * 4, OC * 4 }, W, OC, 0, 0, &ep);
                    fin_art.fn(seq_acc.data() + h * acc_stride[0], { acc_stride[1], acc_stride[2] }, 0, 1, nullptr,
                               { 0, 0 }, got_seq.data() + h * W * OC, { mb * OC * 4, OC * 4 }, W, OC, 0, 0, &ep);
                }
            });

            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    for (int64_t oc = 0; oc < OC; ++oc) {
                        int32_t expected = cols_sum[oc];
                        for (int64_t kh = 0; kh < 3; ++kh) {
                            for (int64_t kw = 0; kw < 3; ++kw) {
                                for (int64_t ic = 0; ic < IC; ++ic) {
                                    expected += static_cast<int32_t>(feat_nhwc[((h + kh) * iw + (w + kw)) * IC + ic]) *
                                                static_cast<int32_t>(w_ohwi[((oc * 3 + kh) * 3 + kw) * IC + ic]);
                                }
                            }
                        }
                        EXPECT_EQ(got_split[(h * W + w) * OC + oc], expected)
                            << "IME2 DirectConv INT8 SplitIC W=" << W << " h=" << h << " w=" << w << " oc=" << oc;
                        EXPECT_EQ(got_seq[(h * W + w) * OC + oc], expected)
                            << "IME2 DirectConv INT8 SeqIC W=" << W << " h=" << h << " w=" << w << " oc=" << oc;
                    }
                }
            }
        }
    }

    // 4. IME2 DirectConv1D 1x{3,5,7,11} s1 INT8 m16n32k16 across W = 13, 16, 21 (SeqIC + SplitIC, BIT-EXACT!).
    VerifyDirectConv1xNI8<16, 32, 16>(ime2_arch, SpeKernelArch::kIme2, { 13, 16, 21 }, run_on_ime2_worker);
}
#endif

}  // namespace
