// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <stdexcept>
#include <utility>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_data_types.h"
#include "spe_kernel_ext.h"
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

template <class T> void CheckNativeBindings(SpeKernelDType dtype) {
    namespace sk  = mlir::speir::spekernel;
    namespace ext = mlir::speir::spekernel_ext;
    using B       = sk::spe_binary_op;
    using U       = sk::spe_unary_op;
    using Layout  = SpeSoftmaxLayout;
    for (const uint64_t arch : { ScalarTarget().arch, RvvTarget(128).arch }) {
        SCOPED_TRACE(arch);
        const auto sigmoid = BindSpeFloatUnary2D(arch, dtype, U::Sigmoid);
        const auto add     = BindSpeFloatBinary2D(arch, dtype, B::ADD);
        const auto sub     = BindSpeFloatBinary2D(arch, dtype, B::SUB);
        const auto mul     = BindSpeFloatBinary2D(arch, dtype, B::MUL);
        const auto cn      = BindSpeSoftmax(arch, dtype, Layout::kCn);
        const auto nc      = BindSpeSoftmax(arch, dtype, Layout::kNc);
        const auto log_cn  = BindSpeSoftmax(arch, dtype, Layout::kCn, true);
        const auto log_nc  = BindSpeSoftmax(arch, dtype, Layout::kNc, true);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
        if (arch != 0) {
            EXPECT_EQ(sigmoid, (&sk::rvv::spe_unary_2d<T, T, U::Sigmoid>) );
            EXPECT_EQ(add, (&sk::rvv::spe_binary_2d<T, T, T, B::ADD>) );
            EXPECT_EQ(sub, (&sk::rvv::spe_binary_2d<T, T, T, B::SUB>) );
            EXPECT_EQ(mul, (&sk::rvv::spe_binary_2d<T, T, T, B::MUL>) );
            EXPECT_EQ(cn, &sk::rvv::spe_softmax_cn<T>);
            EXPECT_EQ(nc, &sk::rvv::spe_softmax_nc<T>);
            EXPECT_EQ(log_cn, &ext::rvv::spe_log_softmax_cn<T>);
            EXPECT_EQ(log_nc, &ext::rvv::spe_log_softmax_nc<T>);
            continue;
        }
#endif
        EXPECT_EQ(sigmoid, (&sk::scalar::spe_unary_2d<T, T, U::Sigmoid>) );
        EXPECT_EQ(add, (&sk::scalar::spe_binary_2d<T, T, T, B::ADD>) );
        EXPECT_EQ(sub, (&sk::scalar::spe_binary_2d<T, T, T, B::SUB>) );
        EXPECT_EQ(mul, (&sk::scalar::spe_binary_2d<T, T, T, B::MUL>) );
        EXPECT_EQ(cn, &sk::scalar::spe_softmax_cn<T>);
        EXPECT_EQ(nc, &sk::scalar::spe_softmax_nc<T>);
        EXPECT_EQ(log_cn, &ext::scalar::spe_log_softmax_cn<T>);
        EXPECT_EQ(log_nc, &ext::scalar::spe_log_softmax_nc<T>);
    }
}

TEST(SpeKernelArtifactsTest, NativeFloatBindingsRespectLinkedCapabilitiesAndLayout) {
    CheckNativeBindings<float>(SpeKernelDType::kFloat32);
    CheckNativeBindings<_spe_fp16_>(SpeKernelDType::kFloat16);
}

TEST(SpeKernelArtifactsTest, NativeFloatBindingsRejectOtherFamilies) {
    using namespace mlir::speir::spekernel;
    const auto arch = RvvTarget().arch;
    // Valid integer instances belong to the integer dispatch path.
    EXPECT_THROW(BindSpeFloatUnary2D(arch, SpeKernelDType::kInt8, spe_unary_op::Abs), std::invalid_argument);
    EXPECT_THROW(BindSpeFloatBinary2D(arch, SpeKernelDType::kInt32, spe_binary_op::ADD), std::invalid_argument);
    EXPECT_THROW(BindSpeSoftmax(arch, SpeKernelDType::kInt8, SpeSoftmaxLayout::kCn), std::invalid_argument);
    EXPECT_THROW(BindSpeFloatUnary2D(arch, SpeKernelDType::kFloat32, spe_unary_op::UNARY_NONE), std::invalid_argument);
    EXPECT_THROW(BindSpeFloatBinary2D(arch, SpeKernelDType::kFloat16, spe_binary_op::BINARY_NONE),
                 std::invalid_argument);
}

TEST(SpeKernelArtifactsTest, PoolAndDepthwiseDispatchAndValidation) {
    const int  f32 = SpeKernelDTypeId("float"), f16 = SpeKernelDTypeId("_spe_fp16_"), i8 = SpeKernelDTypeId("int8_t");
    const auto rvv32 = RvvTarget(32), rvv128 = RvvTarget(128), scalar = ScalarTarget();

    // Average pool (floating & quantized)
    for (int dt : { f32, f16 }) {
        for (auto epi : { EPILOGUE_TYPE_NONE, EPILOGUE_TYPE_MINMAXCLIP }) {
            ExpectNs(SelectSpePool2dAvgNcV2Ns(rvv32, dt, 32, 3, 3, 1, 1, 1, 1, epi), SpeKernelScope::kSpeKernel,
                     SpeKernelArch::kRvv);
            ExpectNs(SelectSpePool2dAvgNcV2Ns(scalar, dt, 32, 3, 3, 1, 1, 1, 1, epi), SpeKernelScope::kSpeKernel,
                     SpeKernelArch::kScalar);
        }
    }
    EXPECT_THROW(SelectSpePool2dAvgNcV2Ns(rvv32, f32, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                 std::invalid_argument);
    for (int nb : { 32, 128 }) {
        ExpectNs(SelectSpePool2dAvgQuantizeNcV2Ns(rvv32, i8, nb, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_MINMAXCLIP),
                 SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
        ExpectNs(SelectSpePool2dAvgQuantizeNcV2Ns(scalar, i8, nb, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_MINMAXCLIP),
                 SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    }

    // Max pool (floating & signed int8 + unsupported fallback)
    for (int nb : { 32, 128 }) {
        ExpectNs(SelectSpePool2dMaxNcV2Ns(rvv128, i8, nb, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
                 SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
        ExpectNs(SelectSpePool2dMaxNcV2Ns(scalar, i8, nb, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
                 SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    }
    ExpectNs(SelectSpePool2dMaxNcV2Ns(rvv32, f16, 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE), SpeKernelScope::kSpeKernel,
             SpeKernelArch::kRvv);
    ExpectNs(SelectSpePool2dMaxNcV2Ns(rvv32, SpeKernelDTypeId("uint8_t"), 128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
             SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    ExpectNs(SelectSpePool2dMaxNcV2Ns(rvv32, i8, 128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP),
             SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);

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
        ExpectNs(SelectSpeConv2dDwNcV2Ns(rvv32, l.dt, l.k1_max, 3, 3, 1, 1, 1, 1, l.epi), SpeKernelScope::kSpeKernel,
                 SpeKernelArch::kRvv);
        ExpectNs(SelectSpeConv2dDwNcV2Ns(rvv128, l.dt, l.k3_max, 7, 7, 1, 1, 1, 1, l.epi), SpeKernelScope::kSpeKernel,
                 SpeKernelArch::kRvv);
        ExpectNs(SelectSpeConv2dDwNcV2Ns(scalar, l.dt, l.k3_max, 3, 3, 1, 1, 1, 1, l.epi), SpeKernelScope::kSpeKernel,
                 SpeKernelArch::kScalar);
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
             SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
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
    ExpectNs(SelectSpeTileCpyNcNs(rvv, f32, 2), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeTileCpyNcNs(rvv, f32, 3), SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    for (int dt : { f32, f16, i8 }) {
        ExpectNs(SelectSpeIm2col2dNcNs(rvv, dt, 3, 3, 1, 1), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
        ExpectNs(SelectSpeIm2col2dNcNs(rvv, dt, 7, 7, 1, 1), SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
        ExpectNs(SelectSpeIm2col2dNcCommonNs(rvv, dt), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
        ExpectNs(SelectSpeIm2col2dNcCommonNs(scalar, dt), SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    }
    ExpectNs(SelectSpeResize2dLinearNcNs(rvv, f16, 32, 1), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeResize2dLinearNcNs(rvv, i8, 32, 0), SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
    ExpectNs(SelectSpeResize2dNearestNcNs(rvv, i8, 32, 1, 1), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeResize2dNearestNcNs(rvv, f32, 16, 0, 0), SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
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
    for (auto selector : { SelectSpeReduceNcNs, SelectSpeReduceCnNs }) {
        for (const char * name : { "float", "_spe_fp16_", "double", "int8_t", "uint64_t" }) {
            const int dt = SpeKernelDTypeId(name);
            ExpectNs(selector(rvv, dt, dt, static_cast<int>(spe_reduce_op::ReduceMean)), SpeKernelScope::kSpeKernel,
                     SpeKernelArch::kRvv);
            ExpectNs(selector(scalar, dt, dt, static_cast<int>(spe_reduce_op::ReduceMean)), SpeKernelScope::kSpeKernel,
                     SpeKernelArch::kScalar);
        }
        ExpectNs(selector(rvv, f16, f16, static_cast<int>(spe_reduce_op::ReduceL2)), SpeKernelScope::kSpeKernel,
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
        ExpectNs(selector(rvv, i8, f32, static_cast<int>(spe_reduce_op::ReduceMean)), SpeKernelScope::kSpeKernel,
                 SpeKernelArch::kRvv);
        ExpectNs(selector(rvv, i8, i8, static_cast<int>(spe_reduce_op::ReduceSum)), SpeKernelScope::kSpeKernel,
                 SpeKernelArch::kRvv);
        EXPECT_THROW(selector(scalar, i8, f32, static_cast<int>(spe_reduce_op::ReduceSum)), std::invalid_argument);
        EXPECT_THROW(selector(rvv, f32, i8, static_cast<int>(spe_reduce_op::ReduceMean)), std::invalid_argument);
    }

    // Public unary, quantized unary/binary, and permute
    ExpectNs(SelectSpeUnary2DNs(rvv, f32, f32, static_cast<int>(spe_unary_op::Swish)), SpeKernelScope::kSpeKernel,
             SpeKernelArch::kRvv);
    ExpectNs(SelectSpeUnary2DQuantizeNs(rvv, i8, i8, static_cast<int>(spe_unary_op::Sigmoid)),
             SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeBinary2DQuantizeNs(rvv, i8, i8, i8, static_cast<int>(spe_binary_op::ADD)),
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
    ExpectNs(SelectSpeConv2dDirectPackNs(ime2, f16, 16, 8), SpeKernelScope::kSpeKernel, SpeKernelArch::kIme2);
    ExpectNs(SelectSpeConv2dDirectPackNs(ime2, i8, 16, 16), SpeKernelScope::kSpeKernel, SpeKernelArch::kIme2);
    ExpectNs(SelectSpeConv2dDirectPackNs(rvv, f16, 16, 8), SpeKernelScope::kSpeKernel, SpeKernelArch::kScalar);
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
        ExpectNs(SelectSpeCol2im2dNcNs(rvv, dt, f32, 4, 4, 4, 4), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
        ExpectNs(SelectSpeConv2dTransposeMmt4dPackWeightNs(rvv, dt, 32, 8, true), SpeKernelScope::kSpeKernelExt,
                 SpeKernelArch::kRvv);
        ExpectNs(SelectSpeConv2dTransposeFinalizeNs(rvv, dt), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
    }
    ExpectNs(SelectSpeCol2im2dNcNs(ime2, i32, i32, 2, 2, 2, 2), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
    ExpectNs(SelectSpeConv2dTransposeFinalizeQuantizeNs(ime2), SpeKernelScope::kSpeKernel, SpeKernelArch::kRvv);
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
                ExpectNs(SelectSpeCol2im2dNcNs(rvv, in, out, 2, 2, 2, 2), SpeKernelScope::kSpeKernel,
                         SpeKernelArch::kRvv);
                ExpectNs(SelectSpeCol2im2dNcCommonNs(scalar, in, out), SpeKernelScope::kSpeKernel,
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
