// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>
#include <utility>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_data_types.h"
#include "spe_kernel_op_types.h"
#include "spert_arch_info.h"

namespace {

using namespace cinn::backends;

SpineArchInfoDef MakeArch(uint8_t vector_bytes, uint8_t rvv, uint8_t ime = 0) {
    SpineArchInfoDef arch{ .value = 0 };
    arch.fields.vector_info              = vector_bytes;
    arch.fields.core_ext_info.fields.rvv = rvv;
    arch.fields.core_ext_info.fields.ime = ime;
    return arch;
}

SpeKernelTarget ScalarTarget() {
    return SpeKernelTarget{ 0, 0 };
}

SpeKernelTarget RvvTarget(uint8_t vector_bytes = 32, uint32_t caps = kSpeKernelRvv) {
    return SpeKernelTarget{ MakeArch(vector_bytes, 1).value, caps };
}

SpeKernelTarget Ime1Target() {
    return SpeKernelTarget{ MakeArch(32, 1, 1).value, kSpeKernelRvv | kSpeKernelIme1 };
}

SpeKernelTarget Ime2Target(uint32_t caps = kSpeKernelRvv | kSpeKernelIme2) {
    return SpeKernelTarget{ MakeArch(128, 1, 2).value, caps };
}

void ExpectNs(SpeKernelNs selected, SpeKernelScope scope, SpeKernelArch arch) {
    EXPECT_EQ(selected.scope, scope);
    EXPECT_EQ(selected.arch, arch);
}

TEST(SpeKernelArtifactsTest, NativeCapabilitiesMatchBuildConfiguration) {
    const uint32_t caps = NativeSpeKernelCapabilities();
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    EXPECT_NE(caps & kSpeKernelRvv, 0u);
#else
    EXPECT_EQ(caps & kSpeKernelRvv, 0u);
#endif
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV) && defined(SPACEMIT_SPEKERNEL_TEST_IME2)
    EXPECT_NE(caps & kSpeKernelIme2, 0u);
#else
    EXPECT_EQ(caps & kSpeKernelIme2, 0u);
#endif
}

TEST(SpeKernelArtifactsTest, PoolAndDepthwiseDispatchAndValidation) {
    const int  f32 = SpeKernelDTypeId("float"), f16 = SpeKernelDTypeId("_spe_fp16_"), i8 = SpeKernelDTypeId("int8_t");
    const auto rvv32 = RvvTarget(32), rvv128 = RvvTarget(128), scalar = ScalarTarget();

    // Average pool (floating & quantized)
    for (int dt : { f32, f16 }) {
        for (auto epi : { EPILOGUE_TYPE_NONE, EPILOGUE_TYPE_MINMAXCLIP }) {
            ExpectNs(SelectSpePool2dAvgNcV2Ns(rvv32, dt, 32, 3, 3, 1, 1, 1, 1, epi), SpeKernelScope::kSpeKernelExt,
                     SpeKernelArch::kRvv);
            ExpectNs(SelectSpePool2dAvgNcV2Ns(scalar, dt, 32, 3, 3, 1, 1, 1, 1, epi), SpeKernelScope::kSpeKernelExt,
                     SpeKernelArch::kScalar);
        }
    }
    EXPECT_THROW(SelectSpePool2dAvgNcV2Ns(rvv32, f32, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                 std::invalid_argument);
    for (int nb : { 32, 128 }) {
        ExpectNs(SelectSpePool2dAvgQuantizeNcV2Ns(rvv32, i8, nb, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_MINMAXCLIP),
                 SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
        ExpectNs(SelectSpePool2dAvgQuantizeNcV2Ns(scalar, i8, nb, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_MINMAXCLIP),
                 SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
    }

    // Max pool (floating & signed int8 + unsupported fallback)
    for (int nb : { 32, 128 }) {
        ExpectNs(SelectSpePool2dMaxNcV2Ns(rvv128, i8, nb, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
                 SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
        ExpectNs(SelectSpePool2dMaxNcV2Ns(scalar, i8, nb, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
                 SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
    }
    ExpectNs(SelectSpePool2dMaxNcV2Ns(rvv32, f16, 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
             SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
    ExpectNs(SelectSpePool2dMaxNcV2Ns(rvv32, SpeKernelDTypeId("uint8_t"), 128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
             SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
    ExpectNs(SelectSpePool2dMaxNcV2Ns(rvv32, i8, 128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP),
             SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);

    // Depthwise conv fixed + common (LMUL=2 block limits per target VLEN)
    struct DwLimit {
        int      dt, k1_max, k3_max;
        uint64_t epi;
    };

    const DwLimit limits[] = {
        { f32, 16, 64,  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP         },
        { f16, 32, 128, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP         },
        { i8,  64, 128, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT },
    };
    for (const auto & l : limits) {
        ExpectNs(SelectSpeConv2dDwNcV2Ns(rvv32, l.dt, l.k1_max, 3, 3, 1, 1, 1, 1, l.epi), SpeKernelScope::kSpeKernelExt,
                 SpeKernelArch::kRvv);
        ExpectNs(SelectSpeConv2dDwNcV2Ns(rvv128, l.dt, l.k3_max, 7, 7, 1, 1, 1, 1, l.epi),
                 SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
        ExpectNs(SelectSpeConv2dDwNcV2Ns(scalar, l.dt, l.k3_max, 3, 3, 1, 1, 1, 1, l.epi),
                 SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
        if (l.k1_max < l.k3_max) {
            EXPECT_THROW(SelectSpeConv2dDwNcV2Ns(rvv32, l.dt, l.k3_max, 3, 3, 1, 1, 1, 1, l.epi),
                         std::invalid_argument);
        }
    }
    EXPECT_THROW(SelectSpeConv2dDwNcV2Ns(rvv128, i8, 256, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeConv2dDwNcV2Ns(rvv128, i8, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                 std::invalid_argument);
    EXPECT_TRUE(SupportsSpeConv2dDwNcCommon(f16, 128, 5, 5, 1, 1, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_FALSE(SupportsSpeConv2dDwNcCommon(f16, 32, 3, 3, 1, 1, 0, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    ExpectNs(SelectSpeConv2dDwNcCommonNs(rvv128, i8, 128, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
             SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
    EXPECT_THROW(SelectSpeConv2dDwNcCommonNs(rvv32, f16, 64, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP), std::invalid_argument);
}

TEST(SpeKernelArtifactsTest, MvQuantizedLayoutsAndFallback) {
    const auto i8 = SpeKernelDTypeId("int8_t"), f16 = SpeKernelDTypeId("_spe_fp16_"), f32 = SpeKernelDTypeId("float");
    for (int out : { i8, f16, f32 }) {
        const auto flags =
            out == i8 ? EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT : EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
        const auto select = [&](SpeKernelTarget target, int nb, int kb) {
            return SelectSpeMvNs(target, i8, i8, out, flags, nb, kb, false);
        };
        ExpectNs(select(RvvTarget(), 1, 1), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
        ExpectNs(select(Ime1Target(), 16, 8), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kIme1);
        ExpectNs(select(Ime2Target(), 32, 16), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kIme2);
        ExpectNs(select(Ime2Target(), 32, 8), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
        ExpectNs(select(Ime2Target(kSpeKernelRvv), 32, 16), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
        ExpectNs(select(Ime1Target(), 32, 16), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
        EXPECT_FALSE(SupportsSpeMv(i8, i8, out, flags, 16, 8, true));
        EXPECT_FALSE(SupportsSpeMv(i8, f32, out, flags, 16, 8, false));
        EXPECT_FALSE(SupportsSpeMv(i8, i8, out, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT, 32, 16, false));
        EXPECT_THROW(select(Ime2Target(), 16, 16), std::invalid_argument);
    }
    EXPECT_FALSE(SupportsSpeMv(i8, i8, i8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT, 32, 16, false));
    EXPECT_FALSE(SupportsSpeMv(i8, i8, f16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT, 32, 16, false));
}

TEST(SpeKernelArtifactsTest, MvIm2colTileCopyAndResizeDispatch) {
    const int  f32 = SpeKernelDTypeId("float"), f16 = SpeKernelDTypeId("_spe_fp16_"), i8 = SpeKernelDTypeId("int8_t");
    const auto rvv = RvvTarget(32), ime2 = Ime2Target(), scalar = ScalarTarget();

    // MV: row-major RVV, transposed inner-N RVV, packed IME2 vs non-IME2 scalar fallback
    ExpectNs(SelectSpeMvNs(rvv, f32, f32, f32, EPILOGUE_TYPE_NONE, 1, 1, false), SpeKernelScope::kSpeKernelExt,
             SpeKernelArch::kRvv);
    EXPECT_THROW(SelectSpeMvNs(rvv, i8, i8, i8, EPILOGUE_TYPE_NONE, 1, 1, false), std::invalid_argument);
    ExpectNs(SelectSpeMvNs(rvv, f32, f32, f32, EPILOGUE_TYPE_MINMAXCLIP, 16, 8, true), SpeKernelScope::kSpeKernelExt,
             SpeKernelArch::kRvv);
    ExpectNs(SelectSpeMvNs(rvv, f16, f16, f16, EPILOGUE_TYPE_NONE, 32, 8, true), SpeKernelScope::kSpeKernelExt,
             SpeKernelArch::kRvv);
    EXPECT_THROW(SelectSpeMvNs(rvv, f32, f32, f32, EPILOGUE_TYPE_NONE, 32, 8, true), std::invalid_argument);
    ExpectNs(SelectSpeMvNs(ime2, f16, f16, f16, EPILOGUE_TYPE_NONE, 32, 8, false), SpeKernelScope::kSpeKernelExt,
             SpeKernelArch::kIme2);
    ExpectNs(SelectSpeMvNs(rvv, f16, f16, f16, EPILOGUE_TYPE_NONE, 32, 8, false), SpeKernelScope::kSpeKernelExt,
             SpeKernelArch::kScalar);

    // TileCopy, Im2col (fixed + common), Resize2D
    ExpectNs(SelectSpeTileCpyNcNs(rvv, f32, 2), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeTileCpyNcNs(rvv, f32, 3), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
    for (int dt : { f32, f16, i8 }) {
        ExpectNs(SelectSpeIm2col2dNcNs(rvv, dt, 3, 3, 1, 1), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
        ExpectNs(SelectSpeIm2col2dNcNs(rvv, dt, 7, 7, 1, 1), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
        ExpectNs(SelectSpeIm2col2dNcCommonNs(rvv, dt), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
        ExpectNs(SelectSpeIm2col2dNcCommonNs(scalar, dt), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
    }
    ExpectNs(SelectSpeResize2dLinearNcNs(rvv, f16, 32, 1), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeResize2dLinearNcNs(rvv, i8, 32, 0), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
    ExpectNs(SelectSpeResize2dNearestNcNs(rvv, i8, 32, 1, 1), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeResize2dNearestNcNs(rvv, f32, 16, 0, 0), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
}

TEST(SpeKernelArtifactsTest, ReductionUnaryQuantizeAndPermuteDispatch) {
    using mlir::speir::spekernel::spe_binary_op;
    using mlir::speir::spekernel::spe_reduce_op;
    using mlir::speir::spekernel::spe_unary_op;
    const int  f32 = SpeKernelDTypeId("float"), f16 = SpeKernelDTypeId("_spe_fp16_"), i8 = SpeKernelDTypeId("int8_t");
    const auto rvv = RvvTarget(32), scalar = ScalarTarget();

    // Numeric & L2 reductions
    EXPECT_EQ(SpeKernelReduceOpId("pd_op.sum"), static_cast<int>(spe_reduce_op::ReduceSum));
    EXPECT_EQ(SpeKernelReduceOpId("pd_op.reduce_l2"), static_cast<int>(spe_reduce_op::ReduceL2));
    EXPECT_EQ(SpeKernelReduceOpId("pd_op.l2"), static_cast<int>(spe_reduce_op::REDUCE_NONE));
    for (auto selector : { SelectSpeReduceNcExtNs, SelectSpeReduceCnExtNs }) {
        for (const char * name : { "float", "_spe_fp16_", "double", "int8_t", "uint64_t" }) {
            const int dt = SpeKernelDTypeId(name);
            ExpectNs(selector(rvv, dt, dt, static_cast<int>(spe_reduce_op::ReduceMean)), SpeKernelScope::kSpeKernelExt,
                     SpeKernelArch::kRvv);
            ExpectNs(selector(scalar, dt, dt, static_cast<int>(spe_reduce_op::ReduceMean)),
                     SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
        }
        ExpectNs(selector(rvv, f16, f16, static_cast<int>(spe_reduce_op::ReduceL2)), SpeKernelScope::kSpeKernelExt,
                 SpeKernelArch::kRvv);
        EXPECT_THROW(selector(rvv, SpeKernelDTypeId("bool"), SpeKernelDTypeId("bool"),
                              static_cast<int>(spe_reduce_op::ReduceSum)),
                     std::invalid_argument);
        EXPECT_THROW(selector(rvv, SpeKernelDTypeId("double"), SpeKernelDTypeId("double"),
                              static_cast<int>(spe_reduce_op::ReduceL2)),
                     std::invalid_argument);
    }

    // Quantized reductions
    for (auto selector : { SelectSpeReduceQuantizeNcNs, SelectSpeReduceQuantizeCnNs }) {
        ExpectNs(selector(rvv, i8, f32, static_cast<int>(spe_reduce_op::ReduceMean)), SpeKernelScope::kSpeKernelExt,
                 SpeKernelArch::kRvv);
        ExpectNs(selector(rvv, i8, i8, static_cast<int>(spe_reduce_op::ReduceSum)), SpeKernelScope::kSpeKernelExt,
                 SpeKernelArch::kRvv);
        EXPECT_THROW(selector(scalar, i8, f32, static_cast<int>(spe_reduce_op::ReduceSum)), std::invalid_argument);
        EXPECT_THROW(selector(rvv, f32, i8, static_cast<int>(spe_reduce_op::ReduceMean)), std::invalid_argument);
    }

    // Public unary, quantized unary/binary, and permute
    ExpectNs(SelectSpeUnaryNs(rvv, f32, f32, static_cast<int>(spe_unary_op::Swish)), SpeKernelScope::kSpeKernel,
             SpeKernelArch::kRvv);
    ExpectNs(SelectSpeUnaryQuantizeNs(rvv, i8, i8, static_cast<int>(spe_unary_op::Sigmoid)), SpeKernelScope::kSpeKernel,
             SpeKernelArch::kRvv);
    ExpectNs(SelectSpeBinaryQuantizeNs(rvv, i8, i8, i8, static_cast<int>(spe_binary_op::ADD), true),
             SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
    ExpectNs(SelectSpePermuteNs(rvv, 8), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
    ExpectNs(SelectSpePermuteNs(scalar, 8), SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
}

TEST(SpeKernelArtifactsTest, ConvPackAndDirectConvDispatch) {
    const int  f32 = SpeKernelDTypeId("float"), f16 = SpeKernelDTypeId("_spe_fp16_"), i8 = SpeKernelDTypeId("int8_t");
    const auto rvv = RvvTarget(32), ime1 = Ime1Target(), ime2 = Ime2Target(), scalar = ScalarTarget();

    // Weight pack common-core tuples
    ExpectNs(SelectSpeConv2dMmt4dPackWeightNs(rvv, f32, 1, 1, false), SpeKernelScope::kSpeKernelExt,
             SpeKernelArch::kScalar);
    ExpectNs(SelectSpeConv2dMmt4dPackWeightNs(rvv, f16, 16, 8, true), SpeKernelScope::kSpeKernelExt,
             SpeKernelArch::kScalar);
    ExpectNs(SelectSpeConv2dMmt4dPackWeightNs(rvv, i8, 16, 8, false), SpeKernelScope::kSpeKernelExt,
             SpeKernelArch::kScalar);
    EXPECT_THROW(SelectSpeConv2dMmt4dPackWeightNs(rvv, f32, 1, 1, true), std::invalid_argument);
    ExpectNs(SelectSpeConv2dDirectPackWeightNs(rvv, i8, 16, 8), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
    EXPECT_THROW(SelectSpeConv2dDirectPackWeightNs(rvv, i8, 16, 16), std::invalid_argument);

    // Direct feature pack (IME2 vs RVV/scalar) & quantized direct conv (IME1/IME2/scalar)
    ExpectNs(SelectSpeConv2dDirectPackNs(ime2, f16, 16, 8), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kIme2);
    ExpectNs(SelectSpeConv2dDirectPackNs(ime2, i8, 16, 16), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kIme2);
    ExpectNs(SelectSpeConv2dDirectPackNs(rvv, f16, 16, 8), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar);
    EXPECT_THROW(SelectSpeConv2dDirectPackNs(ime2, f32, 16, 8), std::invalid_argument);

    ExpectNs(
        SelectSpeDirectConv2dQuantizeNs(ime1, i8, f32, 8, 16, 8, 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
        SpeKernelScope::kSpeKernel, SpeKernelArch::kIme1);
    ExpectNs(
        SelectSpeDirectConv2dQuantizeNs(ime1, i8, f16, 8, 16, 8, 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
        SpeKernelScope::kSpeKernel, SpeKernelArch::kIme1);
    ExpectNs(
        SelectSpeDirectConv2dQuantizeNs(ime1, i8, f16, 8, 16, 8, 1, 5, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
        SpeKernelScope::kSpeKernel, SpeKernelArch::kIme1);
    ExpectNs(SelectSpeDirectConv2dQuantizeNs(ime2, i8, i8, 16, 32, 16, 5, 5, 1, 1,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
             SpeKernelScope::kSpeKernel, SpeKernelArch::kIme2);
    for (int out_dt : { f32, f16 }) {
        for (auto [k, s] : std::vector<std::pair<int, int>>{
                 { 3, 1 },
                 { 3, 2 },
                 { 5, 1 },
                 { 7, 2 }
        }) {
            ExpectNs(SelectSpeDirectConv2dQuantizeNs(ime2, i8, out_dt, 16, 32, 16, k, k, s, s,
                                                     EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
                     SpeKernelScope::kSpeKernel, SpeKernelArch::kIme2);
            ExpectNs(SelectSpeDirectConv2dQuantizeNs(scalar, i8, out_dt, 16, 32, 16, k, k, s, s,
                                                     EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
                     SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
        }
    }
    ExpectNs(SelectSpeDirectConv2dQuantizeNs(scalar, i8, f32, 8, 16, 8, 3, 3, 2, 2,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
             SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    ExpectNs(SelectSpeDirectConv2dQuantizeNs(scalar, i8, f16, 8, 16, 8, 3, 3, 2, 2,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
             SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    ExpectNs(SelectSpeDirectConv2dQuantizeNs(scalar, i8, i8, 16, 32, 16, 5, 5, 1, 1,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
             SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    EXPECT_THROW(SelectSpeDirectConv2dQuantizeNs(scalar, i8, f32, 16, 32, 16, 3, 3, 1, 1, EPILOGUE_TYPE_NONE),
                 std::invalid_argument);

    // Fixed K3 1xKW DirectConv supports DEQUANT (FP32/FP16) and REQUANT via 2D interface,
    // and pack-slide inventory checks v2 layouts without a separate shuffle artifact.
    EXPECT_TRUE(SupportsSpePackSlide(1, 8, 8));
    EXPECT_TRUE(SupportsSpePackSlide(1, 16, 16));
    EXPECT_FALSE(SupportsSpePackSlide(1, 16, 32));
    for (int kw : { 2, 4, 13, 19 }) {
        for (auto target : { ime2, scalar }) {
            EXPECT_FALSE(SupportsSpeDirectConv2d(target, i8, f32, 16, 32, 16, 1, kw, 1, 1,
                                                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT));
        }
    }
    for (int kw : { 3, 5, 7, 11 }) {
        for (int out_dt : { f32, f16 }) {
            ExpectNs(SelectSpeDirectConv2dQuantizeNs(ime2, i8, out_dt, 16, 32, 16, 1, kw, 1, 1,
                                                     EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
                     SpeKernelScope::kSpeKernel, SpeKernelArch::kIme2);
            ExpectNs(SelectSpeDirectConv2dQuantizeNs(scalar, i8, out_dt, 16, 32, 16, 1, kw, 1, 1,
                                                     EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
                     SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
        }
        ExpectNs(SelectSpeDirectConv2dQuantizeNs(ime2, i8, i8, 16, 32, 16, 1, kw, 1, 1,
                                                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                 SpeKernelScope::kSpeKernel, SpeKernelArch::kIme2);
        ExpectNs(SelectSpeDirectConv2dQuantizeNs(scalar, i8, i8, 16, 32, 16, 1, kw, 1, 1,
                                                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                 SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    }
    EXPECT_FALSE(
        SupportsSpeDirectConv2d(ime2, i8, f32, 16, 32, 16, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT));
}

TEST(SpeKernelArtifactsTest, ConvTransposeDispatchAndCol2imPairs) {
    const int  f32 = SpeKernelDTypeId("float"), f16 = SpeKernelDTypeId("_spe_fp16_");
    const int  i8 = SpeKernelDTypeId("int8_t"), i32 = SpeKernelDTypeId("int32_t");
    const auto rvv = RvvTarget(128), ime2 = Ime2Target(), scalar = ScalarTarget();

    // Floating & integer ConvTranspose kernels
    for (int dt : { f32, f16 }) {
        EXPECT_TRUE(IsSpeCol2im2dNcSpecialized(dt, f32, 2, 2, 2, 2));
        ExpectNs(SelectSpeCol2im2dNcNs(rvv, dt, f32, 4, 4, 4, 4), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
        ExpectNs(SelectSpeConv2dTransposeMmt4dPackWeightNs(rvv, dt, 32, 8, true), SpeKernelScope::kSpeKernelExt,
                 SpeKernelArch::kRvv);
        ExpectNs(SelectSpeConv2dTransposeFinalizeNs(rvv, dt), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
    }
    ExpectNs(SelectSpeCol2im2dNcNs(ime2, i32, i32, 2, 2, 2, 2), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeConv2dTransposeFinalizeQuantizeNs(ime2), SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeConv2dTransposeMmt4dPackWeightNs(ime2, i8, 32, 16, false), SpeKernelScope::kSpeKernelExt,
             SpeKernelArch::kRvv);
    ExpectNs(SelectSpeMmt4dQuantizeNs(ime2, i8, i8, i32, 16, 32, 16, EPILOGUE_TYPE_NONE), SpeKernelScope::kSpeKernel,
             SpeKernelArch::kIme2);
    ExpectNs(SelectSpeMmt4dQuantizeNs(scalar, i8, i8, i32, 16, 32, 16, EPILOGUE_TYPE_NONE), SpeKernelScope::kSpeKernel,
             SpeKernelArch::kScalar);

    // Col2im supports exactly 4 (in, out) pairs: (f16,f16), (f16,f32), (f32,f32), (i32,i32)
    for (int in : { f16, f32, i8, i32, -1 }) {
        for (int out : { f16, f32, i8, i32, -1 }) {
            const bool supported =
                (in == f16 && (out == f16 || out == f32)) || (in == f32 && out == f32) || (in == i32 && out == i32);
            EXPECT_EQ(IsSpeCol2im2dNcSpecialized(in, out, 2, 2, 2, 2), supported);
            if (supported) {
                ExpectNs(SelectSpeCol2im2dNcNs(rvv, in, out, 2, 2, 2, 2), SpeKernelScope::kSpeKernelExt,
                         SpeKernelArch::kRvv);
                ExpectNs(SelectSpeCol2im2dNcCommonNs(scalar, in, out), SpeKernelScope::kSpeKernelExt,
                         SpeKernelArch::kScalar);
            } else {
                EXPECT_THROW(SelectSpeCol2im2dNcNs(rvv, in, out, 2, 2, 2, 2), std::invalid_argument);
                EXPECT_THROW(SelectSpeCol2im2dNcCommonNs(rvv, in, out), std::invalid_argument);
            }
        }
    }
    EXPECT_THROW(SelectSpeCol2im2dNcNs(scalar, f32, f32, 3, 3, 1, 1), std::invalid_argument);
    EXPECT_THROW(SelectSpeConv2dTransposeMmt4dPackWeightNs(scalar, i8, 32, 16, true), std::invalid_argument);
    EXPECT_THROW(SelectSpeMmt4dQuantizeNs(scalar, i8, i8, i32, 32, 32, 16, EPILOGUE_TYPE_NONE), std::invalid_argument);
}

TEST(SpeKernelArtifactsTest, RealMmt4dAddSharesMatrixTilesAndExcludesBareAccumulators) {
    const int      i8 = SpeKernelDTypeId("int8_t"), i32 = SpeKernelDTypeId("int32_t");
    constexpr auto hp = EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT, dq = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    for (const auto out : { SpeKernelDTypeId("float"), SpeKernelDTypeId("_spe_fp16_") }) {
        for (const auto flags : { hp, dq }) {
            const int m = flags == hp ? 32 : 16;
            for (bool add : { false, true }) {
                const auto supports = add ? SupportsSpeMmt4dAdd : SupportsSpeMmt4d;
                EXPECT_TRUE(supports(ScalarTarget(), i8, out, m, 32, 16, false, flags));
                EXPECT_TRUE(supports(ScalarTarget(), i8, out, 8, 16, 8, false, flags));
                EXPECT_FALSE(supports(Ime2Target(), i8, out, 48 - m, 32, 16, false, flags));
                EXPECT_FALSE(supports(Ime1Target(), i8, out, 8, 16, 8, true, flags));
            }
            ExpectNs(SelectSpeMmt4dAddQuantizeNs(Ime2Target(), i8, i8, out, m, 32, 16, flags),
                     SpeKernelScope::kSpeKernel, SpeKernelArch::kIme2);
            ExpectNs(SelectSpeMmt4dAddQuantizeNs(Ime1Target(), i8, i8, out, 8, 16, 8, flags),
                     SpeKernelScope::kSpeKernel, SpeKernelArch::kIme1);
        }
    }
    EXPECT_FALSE(SupportsSpeMmt4dAdd(ScalarTarget(), i8, i32, 16, 32, 16, false, EPILOGUE_TYPE_NONE));
}

TEST(SpeKernelArtifactsTest, GatherDispatchFollowsCapabilities) {
    const auto rvv_arch = MakeArch(32, 1, 2).value;
    for (const auto target : {
             SpeKernelTarget{ 0,        0                              },
             SpeKernelTarget{ 0,        kSpeKernelRvv                  },
             SpeKernelTarget{ rvv_arch, 0                              },
             SpeKernelTarget{ rvv_arch, kSpeKernelRvv | kSpeKernelIme2 }
    }) {
        const auto expected = (target.arch == rvv_arch && (target.capabilities & kSpeKernelRvv)) ?
                                  SpeKernelArch::kRvv :
                                  SpeKernelArch::kScalar;
        for (int width : { 1, 2, 4, 8 }) {
            for (const auto dtype : { SpeKernelDType::kInt32, SpeKernelDType::kInt64 }) {
                ExpectNs(SelectSpeGatherNs(target, width, static_cast<int>(dtype)), SpeKernelScope::kSpeKernelExt,
                         expected);
            }
        }
        EXPECT_THROW(SelectSpeGatherNs(target, 3, static_cast<int>(SpeKernelDType::kInt32)), std::invalid_argument);
        EXPECT_THROW(SelectSpeGatherNs(target, 4, static_cast<int>(SpeKernelDType::kFloat32)), std::invalid_argument);
    }
}

}  // namespace
