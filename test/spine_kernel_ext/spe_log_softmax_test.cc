// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {
namespace sk  = mlir::speir::spekernel;
namespace ext = mlir::speir::spekernel_ext;
using Kernel  = decltype(&sk::scalar::spe_softmax_nc<float>);

struct Implementation {
    const char * name;
    Kernel       nc;
    Kernel       cn;
};

template <class T, bool logarithmic = true> std::vector<Implementation> Implementations() {
    if constexpr (!logarithmic) {
        return {
            { "scalar", sk::scalar::spe_softmax_nc<T>, sk::scalar::spe_softmax_cn<T> }
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
            ,
            { "rvv",    sk::rvv::spe_softmax_nc<T>,    sk::rvv::spe_softmax_cn<T>    }
#endif
        };
    }
    return {
        { "scalar", ext::scalar::spe_log_softmax_nc<T>, ext::scalar::spe_log_softmax_cn<T> }
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
        ,
        { "rvv",    ext::rvv::spe_log_softmax_nc<T>,    ext::rvv::spe_log_softmax_cn<T>    }
#endif
    };
}

template <class T> T Read(const std::vector<unsigned char> & bytes, size_t offset) {
    T value;
    std::memcpy(&value, bytes.data() + offset, sizeof(T));
    return value;
}

template <class T> void Write(std::vector<unsigned char> & bytes, size_t offset, T value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(T));
}

// Verify logical distributions, not a copy of either vector loop. Pitched
// storage and sentinel bytes expose tail stores and byte/element confusion.
template <class T, bool logarithmic = true>
void Check(bool    nc,
           int64_t c,
           int64_t n,
           bool    in_place,
           bool    unaligned,
           bool    exceptional      = false,
           int64_t input_direction  = 1,
           int64_t output_direction = 1) {
    const int64_t rows = nc ? n : c, columns = nc ? c : n;
    const int64_t input_row_bytes  = (columns + 3) * sizeof(T) + (unaligned ? 1 : 0);
    const int64_t output_row_bytes = in_place ? input_row_bytes : (columns + 7) * sizeof(T) + (unaligned ? 1 : 0);
    const int64_t input_pitch      = input_direction * input_row_bytes;
    const int64_t output_pitch     = in_place ? input_pitch : output_direction * output_row_bytes;
    const int64_t guard            = unaligned ? 3 : 16;
    // Negative pitches start at the last physical row. Input and output may
    // have different row gaps and independent traversal directions.
    const int64_t input_offset     = guard + (input_pitch < 0 ? (rows - 1) * input_row_bytes : 0);
    const int64_t output_offset    = guard + (output_pitch < 0 ? (rows - 1) * output_row_bytes : 0);
    std::vector<unsigned char> source(guard + rows * input_row_bytes + 32, 0xA5);
    const auto                 address = [&](int64_t distribution, int64_t reduction, int64_t pitch, int64_t offset) {
        return offset + (nc ? reduction : distribution) * pitch +
               (nc ? distribution : reduction) * static_cast<int64_t>(sizeof(T));
    };
    for (int64_t i = 0; i < c; ++i) {
        for (int64_t k = 0; k < n; ++k) {
            // Values far below the maximum must have finite log probabilities even
            // though a materialized FP16 Softmax probability would underflow.
            double x = (static_cast<int>((i * 17 + k * 31) % 103) - 51) * 1.75;
            if constexpr (!logarithmic) {
                x = 100 + x / 32;
            }
            if (exceptional) {
                if (i == 0 && k == 0) {
                    x = std::numeric_limits<double>::quiet_NaN();
                }
                if (i == 1 && k == 0) {
                    x = std::numeric_limits<double>::infinity();
                }
                if (i == 2 || (i == 3 && k == 0)) {
                    x = -std::numeric_limits<double>::infinity();
                }
            }
            Write(source, address(i, k, input_pitch, input_offset), static_cast<T>(x));
        }
    }
    for (bool use_workspace : { false, true }) {
        for (const auto implementation : Implementations<T, logarithmic>()) {
            SCOPED_TRACE(implementation.name);
            SCOPED_TRACE(use_workspace);
            SCOPED_TRACE(nc);
            SCOPED_TRACE(sizeof(T));
            SCOPED_TRACE(input_pitch);
            SCOPED_TRACE(output_pitch);
            auto                       input = source;
            std::vector<unsigned char> output(guard + rows * output_row_bytes + 32, 0xA5);
            auto &                     result             = in_place ? input : output;
            auto                       expected_bytes     = result;
            const int64_t              workspace_elements = sk::SoftmaxWorkspaceElements(nc, c, n);
            constexpr float            workspace_guard    = -12345.5f;
            std::vector<float>         workspace(workspace_elements + 2, workspace_guard);
            (nc ? implementation.nc : implementation.cn)(input.data(), input_offset, { input_pitch, sizeof(T) },
                                                         result.data(), output_offset, { output_pitch, sizeof(T) }, c,
                                                         n, use_workspace ? workspace.data() + 1 : nullptr);
            EXPECT_EQ(workspace.front(), workspace_guard);
            EXPECT_EQ(workspace.back(), workspace_guard);
            if (use_workspace) {
                EXPECT_NE(workspace[1 + (nc ? c : 0)], workspace_guard);
            }
            for (int64_t i = 0; i < c; ++i) {
                double maximum = -std::numeric_limits<double>::infinity();
                for (int64_t k = 0; k < n; ++k) {
                    maximum = std::max(maximum, double(Read<T>(source, address(i, k, input_pitch, input_offset))));
                }
                double sum = 0;
                for (int64_t k = 0; k < n; ++k) {
                    sum += std::exp(double(Read<T>(source, address(i, k, input_pitch, input_offset))) - maximum);
                }
                for (int64_t k = 0; k < n; ++k) {
                    const double shifted = double(Read<T>(source, address(i, k, input_pitch, input_offset))) - maximum;
                    const T expected = static_cast<T>(logarithmic ? shifted - std::log(sum) : std::exp(shifted) / sum);
                    const size_t at  = address(i, k, output_pitch, output_offset);
                    const double actual = double(Read<T>(result, at));
                    if (std::isnan(double(expected))) {
                        EXPECT_TRUE(std::isnan(actual));
                    } else if (std::isinf(double(expected))) {
                        EXPECT_EQ(actual, double(expected));
                    } else {
                        const double tolerance = sizeof(T) == 2 ? std::max(0.0005, std::abs(double(expected)) * 0.001) :
                                                                  (logarithmic ? 2e-5 : 1e-4);
                        EXPECT_NEAR(actual, double(expected), tolerance) << "distribution=" << i << " reduction=" << k;
                    }
                    // Ignore payload values here; every padding/guard byte must
                    // retain its original value, including exact in-place runs.
                    std::memcpy(expected_bytes.data() + at, result.data() + at, sizeof(T));
                }
            }
            EXPECT_EQ(result, expected_bytes);
            if (!in_place) {
                EXPECT_EQ(input, source);
            }
        }
    }
}

template <class T, bool logarithmic> void CheckSingleColumn() {
    constexpr int64_t n = 259, bytes = sizeof(T);
    constexpr float   guard = -12345.5f;
    for (const auto & impl : Implementations<T, logarithmic>()) {
        // A contiguous column must take the same reduction order as a CN row.
        // The NC caller still supplies only one reserved float plus n values.
        std::vector<T> row(n), reference(n);
        for (int64_t i = 0; i < n; ++i) {
            row[i] = static_cast<T>(((i * 37) % 97 - 48) / 16.0);
        }
        std::vector<float> scratch(sk::SoftmaxWorkspaceElements(false, 1, n));
        impl.cn(row.data(), 0, { n * bytes, bytes }, reference.data(), 0, { n * bytes, bytes }, 1, n, scratch.data());
        for (auto input_step : { 1, 2 }) {
            for (auto output_step : { 1, 2 }) {
                SCOPED_TRACE(::testing::Message() << impl.name << "/" << input_step << "/" << output_step);
                std::vector<T> input(n * input_step, T{ -9 }), output(n * output_step, T{ -9 });
                for (int64_t i = 0; i < n; ++i) {
                    input[i * input_step] = row[i];
                }
                std::vector<float> workspace(n + 3, guard);
                impl.nc(input.data(), 0, { input_step * bytes, bytes }, output.data(), 0,
                        { output_step * bytes, bytes }, 1, n, workspace.data() + 1);
                EXPECT_EQ(workspace.front(), guard);
                EXPECT_EQ(workspace[1], guard);
                EXPECT_EQ(workspace.back(), guard);
                if (input_step == 1 && output_step == 1) {
                    EXPECT_EQ(output, reference);
                } else {
                    for (int64_t i = 0; i < n; ++i) {
                        EXPECT_NEAR(double(output[i * output_step]), double(reference[i]),
                                    sizeof(T) == 2 ? 1e-2 : 1e-4);
                        if (output_step > 1) {
                            EXPECT_EQ(double(output[i * output_step + 1]), -9);
                        }
                    }
                }
            }
        }
    }
}

TEST(SoftmaxExtensionTest, SingleColumnReusesRowOnlyWhenBothPitchesAreContiguous) {
    CheckSingleColumn<float, false>();
    CheckSingleColumn<_spe_fp16_, false>();
    CheckSingleColumn<float, true>();
    CheckSingleColumn<_spe_fp16_, true>();
}

TEST(LogSoftmaxTest, PitchedReductionAndColumnTailsStayStable) {
    for (bool nc : { false, true }) {
        for (int64_t input_direction : { -1, 1 }) {
            for (int64_t output_direction : { -1, 1 }) {
                Check<float>(nc, 19, 1031, false, false, false, input_direction, output_direction);
                Check<_spe_fp16_>(nc, 19, 1031, false, false, false, input_direction, output_direction);
            }
        }
    }
}

TEST(SoftmaxExtensionTest, PitchedLayoutsAndVectorTailsMatchStableReference) {
    for (bool nc : { false, true }) {
        const int64_t c = nc ? 521 : 9;
        const int64_t n = nc ? 13 : 521;
        Check<float, false>(nc, c, n, false, false);
        Check<_spe_fp16_, false>(nc, c, n, false, false);
    }
}

TEST(SoftmaxExtensionTest, ExactInPlaceAndUnalignedRowsRespectTheStorageContract) {
    for (bool nc : { false, true }) {
        Check<float, false>(nc, 9, 19, true, false);
        Check<_spe_fp16_, false>(nc, 9, 19, false, true);
    }
}

TEST(LogSoftmaxTest, ExactInPlacePreservesUnreadReductionValues) {
    for (bool nc : { false, true }) {
        for (int64_t direction : { -1, 1 }) {
            Check<float>(nc, 37, 67, true, false, false, direction, direction);
            Check<_spe_fp16_>(nc, 37, 67, true, false, false, direction, direction);
        }
    }
}

TEST(LogSoftmaxTest, UnalignedByteGeometryRetainsScalarContract) {
    for (bool nc : { false, true }) {
        Check<float>(nc, 7, 13, false, true);
        Check<_spe_fp16_>(nc, 7, 13, true, true);
    }
}

TEST(LogSoftmaxTest, NonfiniteDistributionsMatchReferenceClassification) {
    for (bool nc : { false, true }) {
        Check<float>(nc, 5, 13, false, false, true);
        Check<_spe_fp16_>(nc, 5, 13, false, false, true);
    }
}

TEST(LogSoftmaxTest, EmptyGeometryNeverDereferencesBuffers) {
    for (const auto & implementations : { Implementations<float>(), Implementations<_spe_fp16_>(),
                                          Implementations<float, false>(), Implementations<_spe_fp16_, false>() }) {
        for (const auto implementation : implementations) {
            for (auto kernel : { implementation.nc, implementation.cn }) {
                for (int64_t empty : { 0, -1 }) {
                    kernel(nullptr, 0, {}, nullptr, 0, {}, empty, 13, nullptr);
                    kernel(nullptr, 0, {}, nullptr, 0, {}, 13, empty, nullptr);
                    float untouched = 123.0f;
                    kernel(nullptr, 0, {}, nullptr, 0, {}, empty, 13, &untouched);
                    kernel(nullptr, 0, {}, nullptr, 0, {}, 13, empty, &untouched);
                    EXPECT_EQ(untouched, 123.0f);
                }
            }
        }
    }
}

TEST(LogSoftmaxTest, DispatchUsesTargetCapabilityAndRejectsIntegerStorage) {
    using namespace cinn::backends;
    SpineArchInfoDef target{ .value = 0 };
    target.fields.vector_info              = 128;
    target.fields.core_ext_info.fields.rvv = 1;
    for (const auto dtype : { SpeKernelDTypeId("float"), SpeKernelDTypeId("_spe_fp16_") }) {
        for (auto selector :
             { SelectSpeLogSoftmaxNcNs, SelectSpeLogSoftmaxCnNs, SelectSpeSoftmaxNcNs, SelectSpeSoftmaxCnNs }) {
            // Cross-compilation describes the deployed library's capabilities,
            // independently of the host executing this selection test.
            EXPECT_EQ(selector(SpeKernelTarget{ 0, kSpeKernelRvv }, dtype).arch, SpeKernelArch::kScalar);
            EXPECT_EQ(selector(SpeKernelTarget{ target.value, 0 }, dtype).arch, SpeKernelArch::kScalar);
            const auto selected = selector(SpeKernelTarget{ target.value, kSpeKernelRvv }, dtype);
            EXPECT_EQ(selected.scope, selector == SelectSpeLogSoftmaxNcNs || selector == SelectSpeLogSoftmaxCnNs ?
                                          SpeKernelScope::kSpeKernelExt :
                                          SpeKernelScope::kSpeKernel);
            EXPECT_EQ(selected.arch, SpeKernelArch::kRvv);
        }
    }
    EXPECT_THROW(SelectSpeLogSoftmaxNcNs(target.value, SpeKernelDTypeId("int8_t")), std::invalid_argument);
    EXPECT_THROW(SelectSpeSoftmaxCnNs(target.value, SpeKernelDTypeId("int8_t")), std::invalid_argument);
}

TEST(SoftmaxWorkspaceTest, SharedAllocationContractRejectsOverflow) {
    const int64_t limit = std::numeric_limits<int64_t>::max();
    EXPECT_EQ(sk::SoftmaxWorkspaceElements(false, 9, 131), 139);
    EXPECT_EQ(sk::SoftmaxWorkspaceElements(true, 7, 13), 98);
    EXPECT_EQ(sk::SoftmaxWorkspaceElements(false, 0, limit), 0);
    EXPECT_EQ(sk::SoftmaxWorkspaceElements(true, limit, -1), 0);
    EXPECT_EQ(sk::SoftmaxWorkspaceElements(false, 1, limit - 8), limit);
    EXPECT_THROW(sk::SoftmaxWorkspaceElements(false, 1, limit - 7), std::overflow_error);
    EXPECT_THROW(sk::SoftmaxWorkspaceElements(true, 1, limit), std::overflow_error);
    EXPECT_EQ(sk::SoftmaxWorkspaceElements(true, limit / 2, 1), limit - 1);
    EXPECT_THROW(sk::SoftmaxWorkspaceElements(true, limit / 2 + 1, 1), std::overflow_error);
}

using PublicKernel = decltype(&sk::scalar::spe_softmax_cn<float>);

// Compact inputs and independently pitched outputs ensure the NC fast path
// respects output geometry. Exact scratch capacity guards the RVV CN row-max
// batch and its remainder without relying on allocator padding.
template <class T> void CheckSoftmaxWorkspace(PublicKernel kernel, bool nc, int64_t n, int64_t c) {
    const int64_t  rows = nc ? n : c, columns = nc ? c : n;
    const int64_t  output_pitch = columns + 5;
    const T        output_guard = static_cast<T>(-6.0f);
    std::vector<T> input(rows * columns);
    std::vector<T> output(rows * output_pitch + 1, output_guard);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t k = 0; k < c; ++k) {
            input[nc ? i * c + k : k * n + i] = static_cast<T>(((i * 7 + k * 3) % 17 - 8) / 32.0);
        }
    }
    const auto         source          = input;
    constexpr float    workspace_guard = -12345.5f;
    std::vector<float> workspace(sk::SoftmaxWorkspaceElements(!nc, n, c) + 2, workspace_guard);
    kernel(input.data(), 0, { columns * int64_t(sizeof(T)), sizeof(T) }, output.data(), 0,
           { output_pitch * int64_t(sizeof(T)), sizeof(T) }, n, c, workspace.data() + 1);
    EXPECT_EQ(workspace.front(), workspace_guard);
    EXPECT_EQ(workspace.back(), workspace_guard);
    EXPECT_EQ(input, source);
    for (int64_t i = 0; i < n; ++i) {
        double sum = 0;
        for (int64_t k = 0; k < c; ++k) {
            sum += std::exp(static_cast<double>(source[nc ? i * c + k : k * n + i]));
        }
        for (int64_t k = 0; k < c; ++k) {
            const double expected = std::exp(static_cast<double>(source[nc ? i * c + k : k * n + i])) / sum;
            const double actual   = static_cast<double>(output[nc ? i * output_pitch + k : k * output_pitch + i]);
            EXPECT_NEAR(actual, expected, sizeof(T) == 2 ? 0.002 : 1e-5);
        }
    }
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t column = columns; column < output_pitch; ++column) {
            EXPECT_EQ(output[row * output_pitch + column], output_guard);
        }
    }
    EXPECT_EQ(output.back(), output_guard);
}

TEST(SoftmaxWorkspaceTest, ScalarNcCompactInputRespectsOutputPitch) {
    CheckSoftmaxWorkspace<float>(sk::scalar::spe_softmax_nc<float>, false, 7, 13);
    CheckSoftmaxWorkspace<_spe_fp16_>(sk::scalar::spe_softmax_nc<_spe_fp16_>, false, 7, 13);
}

TEST(SoftmaxWorkspaceTest, Fp16CnRowBatchAndTailFitSharedCapacity) {
    std::vector<PublicKernel> kernels{ sk::scalar::spe_softmax_cn<_spe_fp16_> };
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
    kernels.push_back(sk::rvv::spe_softmax_cn<_spe_fp16_>);
#endif
    for (auto kernel : kernels) {
        for (int64_t n : { 8, 9 }) {
            SCOPED_TRACE(n);
            CheckSoftmaxWorkspace<_spe_fp16_>(kernel, true, n, 131);
        }
    }
}
}  // namespace
