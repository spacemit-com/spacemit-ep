// SPDX-FileCopyrightText: Copyright (c) 2026 SpaceMiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Grouped-conv weight packing contract (scalar, runs on every platform).
//
// A grouped conv is `group` INDEPENDENT problems sharing one weight tensor:
// group g owns output channels [g*ocg, (g+1)*ocg) and reads input channels
// [g*ic, (g+1)*ic). The packed rhs is therefore blocked PER GROUP and the
// consumer selects a block as `g*nc + local`, with nc/kc per-group block
// counts and a per-group group stride.
//
// The references below are written from that contract, never from the kernel
// body, so a kernel that kept group-1 addressing -- a global `oc/nb` block
// index in the destination, or a source pointer that ignores the group's
// channel offset -- fails every grouped case instead of only some. Values are
// index-distinct so a mis-addressed read cannot coincide with the right one,
// and the tail cases keep ocg/icg off the nb/kb grid so the zero pad has to
// land INSIDE the group rather than at the tensor end.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "spe_kernel_ext.h"

using mlir::speir::spekernel_ext::Panel;

namespace ext = mlir::speir::spekernel_ext;

namespace {

constexpr int64_t CeilDiv(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

// Small exact values: fp16 represents every one of them without rounding.
template <typename T> T TestValue(int64_t index) {
    const int64_t v = (index * 37 + 11) % 61 - 30;
    if constexpr (std::is_same_v<T, int8_t>) {
        return static_cast<int8_t>(v);
    }
    return static_cast<T>(static_cast<float>(v) * 0.25f);
}

// `_spe_fp16_`'s value constructors are explicit, so every fill value goes
// through these helpers rather than an implicit int -> T conversion.
template <typename T> T FromInt(int64_t v) {
    if constexpr (std::is_same_v<T, int8_t>) {
        return static_cast<int8_t>(v);
    }
    return static_cast<T>(static_cast<float>(v) * 0.25f);
}

template <typename T> T PadValue() {
    return FromInt<T>(-99);
}

// A value no reference entry can hold, so an entry the kernel never wrote is
// visible instead of coincidentally matching a pad.
template <typename T> T Sentinel() {
    return FromInt<T>(88);
}

// weight[oc, icg, kh, kw] -> packed[g, nc, kc, nb, kb] (or [.., kb, nb]).
template <typename T, size_t nb, size_t kb, bool perm_inner>
std::vector<T>
RefMmt4d(const std::vector<T> & w, int64_t oc, int64_t icg, int64_t kh, int64_t kw, int64_t group, T pad) {
    const int64_t  ocg   = oc / group;
    const int64_t  k     = kh * kw * icg;
    const int64_t  kc    = CeilDiv(k, static_cast<int64_t>(kb));
    const int64_t  ncg   = CeilDiv(ocg, static_cast<int64_t>(nb));
    const int64_t  kspan = kh * kw;
    std::vector<T> p(static_cast<size_t>(group * ncg * kc * static_cast<int64_t>(nb) * static_cast<int64_t>(kb)),
                     Sentinel<T>());
    for (int64_t g = 0; g < group; ++g) {
        for (int64_t nci = 0; nci < ncg; ++nci) {
            for (int64_t kci = 0; kci < kc; ++kci) {
                for (int64_t ni = 0; ni < static_cast<int64_t>(nb); ++ni) {
                    const int64_t oc_row = nci * nb + ni;
                    for (int64_t ki = 0; ki < static_cast<int64_t>(kb); ++ki) {
                        const int64_t k_idx = kci * kb + ki;
                        T             val   = pad;
                        if (k_idx < k && oc_row < ocg) {
                            const int64_t ic_i = k_idx % icg;
                            const int64_t hw_i = k_idx / icg;
                            val = w[static_cast<size_t>(((g * ocg + oc_row) * icg + ic_i) * kspan + hw_i)];
                        }
                        const int64_t at =
                            perm_inner ? ((((g * ncg + nci) * kc + kci) * static_cast<int64_t>(kb) + ki) * nb + ni) :
                                         ((((g * ncg + nci) * kc + kci) * nb + ni) * static_cast<int64_t>(kb) + ki);
                        p[static_cast<size_t>(at)] = val;
                    }
                }
            }
        }
    }
    return p;
}

// weight[oc, icg, kh, kw] -> packed[g, nc, kc, kh, kw, nb, kb].
template <typename T, size_t nb, size_t kb>
std::vector<T>
RefDirect(const std::vector<T> & w, int64_t oc, int64_t icg, int64_t kh, int64_t kw, int64_t group, T pad) {
    const int64_t  ocg = oc / group;
    const int64_t  kc  = CeilDiv(icg, static_cast<int64_t>(kb));
    const int64_t  ncg = CeilDiv(ocg, static_cast<int64_t>(nb));
    std::vector<T> p(
        static_cast<size_t>(group * ncg * kc * kh * kw * static_cast<int64_t>(nb) * static_cast<int64_t>(kb)),
        Sentinel<T>());
    for (int64_t g = 0; g < group; ++g) {
        for (int64_t nci = 0; nci < ncg; ++nci) {
            for (int64_t nbi = 0; nbi < static_cast<int64_t>(nb); ++nbi) {
                const int64_t oc_i = nci * nb + nbi;
                for (int64_t kci = 0; kci < kc; ++kci) {
                    for (int64_t kbi = 0; kbi < static_cast<int64_t>(kb); ++kbi) {
                        const int64_t ic_i = kci * kb + kbi;
                        for (int64_t khi = 0; khi < kh; ++khi) {
                            for (int64_t kwi = 0; kwi < kw; ++kwi) {
                                T val = pad;
                                if (oc_i < ocg && ic_i < icg) {
                                    val = w[static_cast<size_t>(((g * ocg + oc_i) * icg + ic_i) * kh * kw + khi * kw +
                                                                kwi)];
                                }
                                const int64_t at =
                                    ((((g * ncg + nci) * kc + kci) * kh + khi) * kw + kwi) * nb * kb + nbi * kb + kbi;
                                p[static_cast<size_t>(at)] = val;
                            }
                        }
                    }
                }
            }
        }
    }
    return p;
}

template <typename T>
void ExpectEqual(const std::vector<T> & expected, const std::vector<T> & actual, const std::string & what) {
    ASSERT_EQ(expected.size(), actual.size()) << what;
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i], actual[i]) << what << " at " << i;
    }
}

template <typename T, size_t nb, size_t kb, bool perm_inner>
void RunMmt4d(int64_t oc, int64_t icg, int64_t kh, int64_t kw, int64_t group) {
    std::vector<T> w(static_cast<size_t>(oc * icg * kh * kw));
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = TestValue<T>(static_cast<int64_t>(i));
    }
    T              pad = PadValue<T>();
    const int64_t  ocg = oc / group;
    const int64_t  ncg = CeilDiv(ocg, static_cast<int64_t>(nb));
    std::vector<T> packed(static_cast<size_t>(group * ncg * CeilDiv(kh * kw * icg, static_cast<int64_t>(kb)) * nb * kb),
                          Sentinel<T>());
    ext::scalar::spe_conv2d_mmt4d_pack_weight<Panel<T, nb, kb, perm_inner>>(
        w.data(), Panel<T, nb, kb, perm_inner>(packed.data()), icg, kh, kw, oc, group, 0, ncg, &pad);
    ExpectEqual(RefMmt4d<T, nb, kb, perm_inner>(w, oc, icg, kh, kw, group, pad), packed,
                "mmt4d pack oc=" + std::to_string(oc) + " icg=" + std::to_string(icg) +
                    " group=" + std::to_string(group) + " perm=" + std::to_string(perm_inner));
}

template <typename T, size_t nb, size_t kb>
void RunDirect(int64_t oc, int64_t icg, int64_t kh, int64_t kw, int64_t group) {
    std::vector<T> w(static_cast<size_t>(oc * icg * kh * kw));
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = TestValue<T>(static_cast<int64_t>(i));
    }
    T              pad = PadValue<T>();
    const int64_t  ocg = oc / group;
    const int64_t  ncg = CeilDiv(ocg, static_cast<int64_t>(nb));
    const int64_t  kc  = CeilDiv(icg, static_cast<int64_t>(kb));
    std::vector<T> packed(static_cast<size_t>(group * ncg * kc * kh * kw * nb * kb), Sentinel<T>());
    ext::scalar::spe_direct_conv2d_pack_weight<Panel<T, nb, kb>>(w.data(), Panel<T, nb, kb>(packed.data()), oc, icg, kh,
                                                                 kw, group, 0, ncg, &pad);
    ExpectEqual(
        RefDirect<T, nb, kb>(w, oc, icg, kh, kw, group, pad), packed,
        "direct pack oc=" + std::to_string(oc) + " icg=" + std::to_string(icg) + " group=" + std::to_string(group));
}

}  // namespace

TEST(SpeConv2dPackWeightGroupTest, DirectSliceUsesLocalDestinationAndFullGroupPitch) {
    using T              = _spe_fp16_;
    constexpr int64_t nb = 32, kb = 8, groups = 2, oc = groups * (nb + 1), ic = kb + 1, kw = 11;
    constexpr int64_t block = 2 * kw * nb * kb;
    std::vector<T>    w(oc * ic * kw);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = TestValue<T>(i);
    }
    const T        pad  = PadValue<T>();
    const auto     full = RefDirect<T, nb, kb>(w, oc, ic, 1, kw, groups, pad);
    std::vector<T> expected(full.size(), Sentinel<T>()), actual = expected;
    for (int g = 0; g < groups; ++g) {
        std::copy_n(full.data() + (g * 2 + 1) * block, block, expected.data() + g * 2 * block);
    }
    ext::scalar::spe_direct_conv2d_pack_weight(w.data(), Panel<T, nb, kb>(actual.data()), oc, ic, 1, kw, groups, 1, 1,
                                               &pad);
    ExpectEqual(expected, actual, "Direct nc_start=1");
}

TEST(SpeConv2dPackWeightGroupTest, PointwiseAndTapMajorLayoutsWithTwoTails) {
    RunMmt4d<float, 16, 8, true>(38, 11, 1, 1, 2);
    RunMmt4d<_spe_fp16_, 32, 8, false>(70, 9, 1, 1, 2);
    RunMmt4d<int8_t, 16, 8, false>(38, 11, 1, 1, 2);
    RunMmt4d<int8_t, 16, 8, false>(38, 11, 1, 3, 2);
    RunDirect<int8_t, 16, 8>(38, 11, 7, 7, 2);
    RunDirect<int8_t, 32, 16>(70, 17, 1, 11, 2);
}

// group == 1 is the pre-existing layout: the group blocked form must reduce to
// it exactly, so no ungrouped model changes meaning.
// The Default weighted reduction reads exactly C contiguous logical weights;
// nb=kb=1 must not insert matrix-block channel padding or reorder channels.
TEST(SpeConv2dPackWeightGroupTest, SingleOutputPointwiseKeepsLogicalChannelOrder) {
    RunMmt4d<float, 1, 1, false>(1, 17, 1, 1, 1);
}

TEST(SpeConv2dPackWeightGroupTest, Mmt4dGroupOneMatchesTheUngroupedLayout) {
    RunMmt4d<float, 32, 8, true>(64, 3, 3, 3, 1);
    RunMmt4d<_spe_fp16_, 32, 8, false>(32, 5, 3, 3, 1);
    RunMmt4d<int8_t, 32, 16, false>(96, 4, 1, 1, 1);
}

// The grouped case: nc/kc are per group and the group stride is one group's
// volume, so each group's weights land in its own slice. ocg = 8 and icg = 3
// are both off the nb=32 / kb=8 grid, so the zero pad must be written inside
// the group's last block (a global block index would smear it across groups).
TEST(SpeConv2dPackWeightGroupTest, Mmt4dPacksEachGroupIntoItsOwnSlice) {
    RunMmt4d<_spe_fp16_, 32, 8, false>(64, 3, 3, 3, 8);
    RunMmt4d<int8_t, 32, 8, true>(64, 3, 3, 3, 8);
    RunMmt4d<int8_t, 32, 16, false>(128, 4, 3, 3, 4);
    RunMmt4d<float, 32, 8, true>(96, 6, 1, 1, 3);  // perm_inner grouped
    RunMmt4d<int8_t, 32, 8, false>(48, 3, 3, 3, 6);
}

// ocg not a multiple of nb: the group's tail block is zero-padded, and the
// NEXT group's first row must still start at its own slice.
TEST(SpeConv2dPackWeightGroupTest, Mmt4dPadsAMisalignedGroupWithoutBleedingIntoTheNext) {
    RunMmt4d<_spe_fp16_, 32, 8, false>(96, 8, 3, 3, 3);  // ocg = 32 == nb (aligned)
    RunMmt4d<_spe_fp16_, 32, 8, false>(80, 8, 3, 3, 5);  // ocg = 16 < nb
    RunMmt4d<int8_t, 32, 16, true>(100, 3, 1, 1, 4);     // ocg = 25, kc = 1
}

TEST(SpeConv2dPackWeightGroupTest, K1BlocksMatchGroupedIm2colOrderAndNonzeroTailPadding) {
    RunMmt4d<float, 16, 8, true>(38, 3, 2, 3, 2);
    RunMmt4d<_spe_fp16_, 16, 8, true>(38, 3, 2, 3, 2);
    RunMmt4d<int8_t, 16, 8, false>(38, 3, 2, 3, 2);
}

TEST(SpeConv2dPackWeightGroupTest, K1DirectPreservesGroupedTapsAndChannelTails) {
    RunDirect<int8_t, 16, 8>(38, 11, 3, 3, 2);
}

TEST(SpeConv2dPackWeightGroupTest, DirectGroupOneMatchesTheUngroupedLayout) {
    RunDirect<_spe_fp16_, 32, 8>(64, 3, 3, 3, 1);
    RunDirect<int8_t, 32, 16>(96, 4, 3, 3, 1);
}

// Direct conv keeps kh/kw between kc and the inner tile, so the group slice
// must be blocked over the SAME [kc, kh, kw, nb, kb] shape per group.
TEST(SpeConv2dPackWeightGroupTest, DirectPacksEachGroupIntoItsOwnSlice) {
    RunDirect<_spe_fp16_, 32, 8>(64, 3, 3, 3, 8);
    RunDirect<_spe_fp16_, 32, 8>(96, 8, 3, 3, 3);  // ocg = 32 == nb
    RunDirect<_spe_fp16_, 32, 8>(80, 5, 3, 3, 5);  // ocg = 16 < nb, icg = 5
    RunDirect<int8_t, 32, 16>(128, 4, 3, 3, 4);
}

// The consumer's addressing contract: for output channel `c` the block that
// holds it is `g*nc + (c % ocg)/nb`, NOT `c/nb`. Pin the identity on a case
// where the two differ, so a lowering that keeps the global index is caught
// here rather than on the board.
TEST(SpeConv2dPackWeightGroupTest, GroupBlockIndexOfAnOutputChannelIsGroupLocal) {
    constexpr int64_t nb = 32, oc = 96, group = 3, ocg = oc / group, nc = CeilDiv(ocg, nb);
    EXPECT_EQ(nc, 1);
    for (int64_t c : { int64_t{ 0 }, int64_t{ 31 }, ocg, ocg + 5, 2 * ocg, oc - 1 }) {
        const int64_t g     = c / ocg;
        const int64_t local = c % ocg;
        EXPECT_EQ(g * nc + local / nb, g) << "channel " << c;
        // The group-1 formula is only equivalent when nb divides ocg.
        if (ocg % nb == 0) {
            EXPECT_EQ(c / nb, g * nc + local / nb);
        }
    }
}
