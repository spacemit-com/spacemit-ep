// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"
#include <gtest/gtest.h>
#include <limits>
#include <vector>

using mlir::speir::spekernel_ext::Panel;

namespace {
namespace ext = mlir::speir::spekernel_ext;

template <typename T, int MB> void CheckPackedSamples(int64_t channels) {
    constexpr int           KB    = 8;
    const int64_t           pixel = channels + 3, stride = 3 * pixel + 5;
    const ext::DeformPack2D g{ 2,
                               3,
                               channels,
                               3,
                               1,
                               1,
                               1,
                               1,
                               1,
                               1,
                               0,
                               0,
                               stride * int64_t(sizeof(T)),
                               pixel * int64_t(sizeof(T)),
                               11 * int64_t(sizeof(T)),
                               3 * int64_t(sizeof(T)) };
    std::vector<T>          x(stride * 2, T(-5.f)), d(22, T(0.f));
    for (int p = 0; p < 6; ++p) {
        for (int c = 0; c < channels; ++c) {
            x[(p / 3) * stride + (p % 3) * pixel + c] = T(float(p * 4 + c));
        }
    }
    // Start at pixel 1. Cross a row boundary and exercise a partial edge,
    // a fractional interior, an excluded edge and a non-finite coordinate.
    d[3]                 = T(-.5f);
    d[4]                 = T(.25f);
    d[6]                 = T(.5f);
    d[7]                 = T(-.5f);
    d[11]                = T(-2.f);
    d[14]                = T(std::numeric_limits<float>::quiet_NaN());
    const int64_t blocks = (channels + KB - 1) / KB;
    const auto    check  = [&](auto pack) {
        std::vector<T> actual(blocks * MB * KB + 2, T(-99.f));
        pack(x.data(), d.data(), g, 1, 5, Panel<T, MB, KB>(actual.data() + 1));
        EXPECT_EQ(float(actual.front()), -99.f);
        EXPECT_EQ(float(actual.back()), -99.f);
        for (int r = 0; r < MB; ++r) {
            for (int c = 0; c < blocks * KB; ++c) {
                float expected = 0;
                if (c < channels) {
                    if (r == 0) {
                        expected = (c + 5) * .5f;
                    }
                    if (r == 1) {
                        expected = c + 12;
                    }
                    if (r == 4) {
                        expected = c + 20;
                    }
                }
                const auto index = 1 + ((c / KB) * MB + r) * KB + c % KB;
                ASSERT_EQ(float(actual[index]), expected) << "row " << r << " channel " << c;
            }
        }
    };
    check(ext::scalar::spe_deform_im2col_pack_2d<Panel<T, MB, KB>>);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    check(ext::rvv::spe_deform_im2col_pack_2d<Panel<T, MB, KB>>);
#endif
}

TEST(DeformIm2colPack, PixelPitchesPartialBordersAndVectorTails) {
    for (int c : { 1, 8, 9, 16, 32, 64, 72 }) {
        SCOPED_TRACE(c);
        CheckPackedSamples<float, 8>(c);
        CheckPackedSamples<_spe_fp16_, 8>(c);
        CheckPackedSamples<_spe_fp16_, 16>(c);
    }
}

TEST(DeformIm2colPack, OnlyRegisteredTilesAndWholeChannelBlocksSelectRvv) {
    using namespace cinn::backends;
    SpineArchInfoDef arch{};
    arch.fields.core_ext_info.fields.rvv = 1;
    const auto            type           = static_cast<int>(SpeKernelDType::kFloat32);
    const SpeKernelTarget target(arch.value, kSpeKernelRvv);
    EXPECT_EQ(SelectSpeDeformIm2colPack2dNs(target, type, 8, 8, 72).arch, SpeKernelArch::kRvv);
    EXPECT_EQ(SelectSpeDeformIm2colPack2dNs(target, type, 8, 8, 9).arch, SpeKernelArch::kScalar);
    EXPECT_EQ(SelectSpeDeformIm2colPack2dNs({ arch.value, 0 }, type, 8, 8, 8).arch, SpeKernelArch::kScalar);
    EXPECT_THROW(SelectSpeDeformIm2colPack2dNs(target, type, 16, 8, 8), std::invalid_argument);
}
}  // namespace
