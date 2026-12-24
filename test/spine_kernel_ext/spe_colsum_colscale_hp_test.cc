// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_cxx_v2.h"
#include "spe_kernel_def.h"
#include "spe_kernel_ext.h"

namespace {
namespace scalar = mlir::speir::spekernel_ext::scalar;

TEST(SpeColsumColscaleHpTest, ScalarDenseConsumersPreserveFractionalHalfBias) {
    using namespace mlir::speir;
    using namespace mlir::speir::spekernel;
    using Lhs = ConstPackedPtr<int8_t, Tile2D<32, 16>>;
    using Rhs = ConstPackedPtr<int8_t, Tile2D<32, 16>>;
    using Out = PackedPtr<int8_t, Tile2D<1, 1>>;
    using Res = ConstPackedPtr<int8_t, Tile2D<1, 1>>;
    // Zero dot products isolate the prepared fractional bias from packing and
    // accumulation. Integer promotion of the host half class would erase it.
    std::array<int8_t, 32 * 16> lhs{}, rhs{};
    std::array<_spe_fp16_, 32>  scale, bias;
    scale.fill(_spe_fp16_(1.f));
    bias.fill(_spe_fp16_(0.f));
    bias[0] = _spe_fp16_(0.75f);
    bias[1] = _spe_fp16_(-0.75f);
    spe_epilogue_params_t<float> params{};
    params.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(scale.data());
    params.parameters.ReQuantAndDeQuant.scale_stride_0 = 32 * sizeof(_spe_fp16_);
    params.parameters.MinMaxClip.min_value             = -128;
    params.parameters.MinMaxClip.max_value             = 127;
    params.parameters.MinMaxClip.f_min_value           = -128.f;
    params.parameters.MinMaxClip.f_max_value           = 127.f;
    params.parameters.InplaceAddOrMul.rhs_scale        = 1.f;
    params.parameters.InplaceAddOrMul.out_scale        = 1.f;
    for (bool with_add : { false, true }) {
        for (bool has_bias : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "with_add=" << with_add << " bias=" << has_bias);
            std::array<int8_t, 64> residual{ 2, -2 };
            std::array<int8_t, 64> output{ 2, -2 };
            params.parameters.AddBias.bias          = has_bias ? reinterpret_cast<float *>(bias.data()) : nullptr;
            params.parameters.AddBias.bias_stride_0 = has_bias ? 32 * sizeof(_spe_fp16_) : 0;
            if (!with_add) {
                mlir::speir::spekernel::scalar::spe_mmt4d_quantize_v2<Lhs, Rhs, Out,
                                                                      EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(
                    Lhs(lhs.data()), { 512, 512 }, Rhs(rhs.data()), { 512, 512 }, Out(output.data()), { 64, 2 }, 1, 2,
                    16, 0, 0, &params);
            } else {
                mlir::speir::spekernel::scalar::spe_mmt4d_add_quantize_v2<Lhs, Rhs, Out,
                                                                          EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>(
                    Lhs(lhs.data()), { 512, 512 }, Rhs(rhs.data()), { 512, 512 }, Res(residual.data()), { 64, 2 },
                    Out(output.data()), { 64, 2 }, 1, 2, 16, 0, 0, &params);
            }
            const int expected = (with_add ? 2 : 0) + (has_bias ? 1 : 0);
            EXPECT_EQ(output[0], expected);
            EXPECT_EQ(output[1], -expected);
        }
    }
}

TEST(SpeColsumColscaleHpTest, GroupTailsProduceDenseLogicalParametersFromPaddedPackedWeights) {
    constexpr int64_t            groups = 2, ocg = 5, nb = 4, logical_k = 9;
    constexpr int64_t            blocks = groups * 2, block_elements = 2 * 2 * nb * 3, stride = block_elements + 7;
    const std::array<int64_t, 5> shape{ blocks, 2, 2, nb, 3 };
    // Poison group channel tails and stride gaps. Only actual channels contain
    // zero K-padding; an accidental physical-to-logical channel mapping fails.
    std::vector<int8_t>          packed(blocks * stride, 101);
    std::vector<int64_t>         logical_sums(groups * ocg, 0);
    std::vector<float>           bias(groups * ocg), weight_scale(groups * ocg);
    for (int64_t c = 0; c < groups * ocg; ++c) {
        bias[c]            = -0.75f + static_cast<float>(c) * 0.17f;
        weight_scale[c]    = 0.03f * (c + 1);
        const int64_t nc   = (c / ocg) * 2 + (c % ocg) / nb;
        const int64_t lane = (c % ocg) % nb;
        for (int64_t k = 0; k < 12; ++k) {
            const int8_t  value = k < logical_k ? static_cast<int8_t>((c * 7 + k * 3) % 11 - 5) : int8_t{ 0 };
            const int64_t k0 = k / 6, k1 = (k / 3) % 2, k2 = k % 3;
            packed[nc * stride + ((k0 * 2 + k1) * nb + lane) * 3 + k2] = value;
            if (k < logical_k) {
                logical_sums[c] += value;
            }
        }
    }
    const auto              original = packed;
    const auto              guard    = static_cast<_spe_fp16_>(77.f);
    std::vector<_spe_fp16_> hp_bias(groups * ocg + 2, guard), hp_scale(groups * ocg + 2, guard);
    float                   input_scale = 0.37f, output_scale = 0.13f;
    constexpr int8_t        input_zp = -7, output_zp = 11;
    scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(packed.data(), bias.data(), &input_scale, weight_scale.data(),
                                                       &output_scale, hp_bias.data() + 1, hp_scale.data() + 1, shape,
                                                       stride, groups, ocg, weight_scale.size(), input_zp, output_zp);
    for (int64_t c = 0; c < groups * ocg; ++c) {
        const float          product         = input_scale * weight_scale[c];
        const float          scale           = product / output_scale;
        const volatile float scaled_sum      = static_cast<float>(-input_zp * logical_sums[c]) * scale;
        const float          normalized_bias = bias[c] / output_scale;
        const float          biased          = scaled_sum + normalized_bias;
        EXPECT_EQ(static_cast<float>(hp_bias[c + 1]), static_cast<float>(static_cast<_spe_fp16_>(biased + output_zp)));
        EXPECT_EQ(static_cast<float>(hp_scale[c + 1]), static_cast<float>(static_cast<_spe_fp16_>(scale)));
    }
    EXPECT_EQ(packed, original);
    EXPECT_EQ(hp_bias.front(), guard);
    EXPECT_EQ(hp_bias.back(), guard);
    EXPECT_EQ(hp_scale.front(), guard);
    EXPECT_EQ(hp_scale.back(), guard);
}

TEST(SpeColsumColscaleHpTest, NullBiasAndScalarScaleStillFoldBothZeroPoints) {
    std::array<int8_t, 8>     weight{ 1, 2, -3, 4, 5, -6, 99, 99 };
    std::array<_spe_fp16_, 3> bias, scale;
    float                     input_scale = 0.5f, weight_scale = 0.25f, output_scale = 0.125f;
    scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(weight.data(), nullptr, &input_scale, &weight_scale,
                                                       &output_scale, bias.data(), scale.data(), { 1, 1, 1, 4, 2 }, 8,
                                                       1, 3, 1, int8_t{ 3 }, int8_t{ -5 });
    // Logical weight sums are 3, 1, -1; the physical fourth channel is ignored.
    for (int c = 0; c < 3; ++c) {
        EXPECT_EQ(static_cast<float>(bias[c]), -14.f + c * 6.f);
        EXPECT_EQ(static_cast<float>(scale[c]), 1.f);
    }
}

TEST(SpeColsumColscaleHpTest, RejectsMismatchedGeometryAndCorrectionOverflow) {
    int8_t weight = 1;
    float  one    = 1.f;
    auto   bias = static_cast<_spe_fp16_>(77.f), scale = bias;
    EXPECT_THROW((scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(&weight, nullptr, &one, &one, &one, &bias, &scale,
                                                                     { 1, 1, 1, 1, 1 }, 1, 2, 1, 1, 0, 0)),
                 std::invalid_argument);
    EXPECT_THROW((scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(&weight, nullptr, &one, &one, &one, &bias, &scale,
                                                                     { 1, 1, 1, 1, 1 }, 1, 1, 1, 2, 0, 0)),
                 std::invalid_argument);
    std::vector<int8_t> overflowing(132105, 127);
    EXPECT_THROW((scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>(
                     overflowing.data(), nullptr, &one, &one, &one, &bias, &scale,
                     { 1, 1, 1, 1, static_cast<int64_t>(overflowing.size()) }, overflowing.size(), 1, 1, 1,
                     int8_t{ -128 }, int8_t{ 0 })),
                 std::overflow_error);
    EXPECT_EQ(static_cast<float>(bias), 77.f);
    EXPECT_EQ(static_cast<float>(scale), 77.f);
    using namespace cinn::backends;
    const int i8 = SpeKernelDTypeId("int8_t"), f16 = SpeKernelDTypeId("_spe_fp16_"), f32 = SpeKernelDTypeId("float");
    EXPECT_EQ(SelectSpeColsumColscaleHpNs(0, i8, f16).scope, SpeKernelScope::kSpeKernelExt);
    EXPECT_EQ(SelectSpeColsumColscaleHpNs(0, i8, f16).arch, SpeKernelArch::kScalar);
    EXPECT_THROW(SelectSpeColsumColscaleHpNs(0, f32, f16), std::invalid_argument);
    EXPECT_THROW(SelectSpeColsumColscaleHpNs(0, i8, f32), std::invalid_argument);
}
}  // namespace
