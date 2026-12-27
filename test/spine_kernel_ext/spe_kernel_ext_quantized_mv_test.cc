// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"
#if defined(__riscv)
#include "core/core.h"
#include <riscv_vector.h>

#endif

using mlir::speir::spekernel_ext::Panel;

namespace {
namespace ext = mlir::speir::spekernel_ext;
using Params  = mlir::speir::spekernel::spe_epilogue_params_t<float>;
using Vec     = Panel<const int8_t, 1, 1>;

// Isolate the epilogue from the dot. The first correction needs 33 bits,
// the other channels cancel exactly before applying bias and rounding.
template <typename T, typename W, typename Kernel> void VerifyMvEpilogue(Kernel kernel) {
    constexpr auto max     = std::numeric_limits<int32_t>::max();
    constexpr auto inf     = std::numeric_limits<float>::infinity();
    int32_t        row     = max;
    int32_t        cols[]  = { max, -max, -max, -max, -max, -max, -max, -max };
    float          scale[] = { 0x1p-30f, 1, 1, 1, 1, 1, 1, 1 };
    float          bias[]  = { 0, .5f, 1.5f, -.5f, -1.5f, inf, -inf, std::numeric_limits<float>::quiet_NaN() };
    Params         ep{};
    auto &         p               = ep.parameters;
    p.ReQuantAndDeQuant.scale      = scale;
    p.ReQuantAndDeQuant.zero_point = -7;
    p.MMT4D.rows_sum               = &row;
    p.MMT4D.cols_sum               = cols;
    p.MinMaxClip.f_min_value       = -12.5f;
    p.MinMaxClip.f_max_value       = 11.25f;
    p.MinMaxClip.min_value         = -35;
    p.MinMaxClip.max_value         = 27;
    T y[8];
    kernel(Vec(nullptr), W(nullptr), bias, y, 0, 8, &ep);
    if constexpr (std::is_same_v<T, int8_t>) {
        const int8_t expected[] = { -3, -7, -5, -7, -9, 27, -35, -7 };
        for (int i = 0; i < 8; ++i) {
            EXPECT_EQ(y[i], expected[i]) << i;
        }
    } else {
        const float expected[] = { 4, .5f, 1.5f, -.5f, -1.5f, 11.25f, -12.5f };
        for (int i = 0; i < 7; ++i) {
            EXPECT_EQ(float(y[i]), expected[i]) << i;
        }
        EXPECT_TRUE(std::isnan(float(y[7])));
    }
    // 5 * (1 + 2^-23) rounds to 5 + 2^-21. A fused multiply-add
    // would retain another 2^-23 and move the result above the tie.
    row      = 0;
    cols[0]  = 5;
    scale[0] = 0x1.000002p0f;
    bias[0]  = -4.5f - 0x1p-21f;
    kernel(Vec(nullptr), W(nullptr), bias, y, 0, 1, &ep);
    EXPECT_EQ(float(y[0]), (std::is_same_v<T, int8_t> ? -7.f : .5f));
}

template <typename T, int64_t NB, int64_t KB, typename Kernel> void VerifyMv(Kernel kernel) {
    using W = Panel<const int8_t, NB, KB>;
    kernel(Vec(nullptr), W(nullptr), nullptr, nullptr, 3, 0, nullptr);
    VerifyMvEpilogue<T, W>(kernel);
    for (const int64_t k : { 0, 1, 7, 8, 9, 15, 16, 17, 32, 33, 128, 129, 259, 131073 }) {
        // With -128 on both sides, the final case overflows a single int32 accumulator.
        const bool           large = k == 131073;
        const int64_t        m     = large ? 1 : NB + 5;
        const int64_t        kc    = (k + KB - 1) / KB;
        std::vector<int8_t>  x(k), w(((m + NB - 1) / NB) * kc * NB * KB, 67);
        std::vector<int64_t> ref(m);
        std::vector<int32_t> cols(m);
        std::vector<float>   scale(m), bias(m), override_bias(m);
        for (int64_t i = 0; i < k; ++i) {
            x[i] = large ? -128 : (i * 7 + 2) % 17 - 8;
        }
        for (int64_t j = 0; j < m; ++j) {
            for (int64_t i = 0; i < k; ++i) {
                const int8_t v                                          = large ? -128 : (i * 5 + j * 3) % 13 - 6;
                w[((j / NB * kc + i / KB) * NB + j % NB) * KB + i % KB] = v;
                ref[j] += static_cast<int64_t>(x[i]) * v;
            }
            cols[j]          = j % 7 - 4;
            scale[j]         = (1 + j % 5) * .125f;
            bias[j]          = (j % 5 - 2) * .5f;
            override_bias[j] = (j % 7 - 3) * .125f;
        }
        for (int mode : { 0, 1, 2 }) {
            SCOPED_TRACE(::testing::Message() << "NB=" << NB << " KB=" << KB << " K=" << k << " mode=" << mode);
            int32_t row = 5;
            Params  ep{};
            auto &  p                      = ep.parameters;
            p.ReQuantAndDeQuant.scale      = scale.data();
            p.ReQuantAndDeQuant.zero_point = -7;
            p.AddBias.bias                 = mode ? bias.data() : nullptr;
            p.MMT4D.cols_sum               = mode ? cols.data() : nullptr;
            p.MMT4D.rows_sum               = mode == 2 ? &row : nullptr;
            p.MinMaxClip.f_min_value       = -12.5f;
            p.MinMaxClip.f_max_value       = 11.25f;
            p.MinMaxClip.min_value         = -35;
            p.MinMaxClip.max_value         = 27;
            const auto     guard           = static_cast<T>(93.f);
            std::vector<T> y(m + 2, guard);
            kernel(Vec(x.data()), W(w.data()), mode == 2 ? override_bias.data() : nullptr, y.data() + 1, k, m, &ep);
            EXPECT_EQ(float(y.front()), 93.f);
            EXPECT_EQ(float(y.back()), 93.f);
            for (int64_t j = 0; j < m; ++j) {
                const auto  corrected = ref[j] + (mode ? cols[j] : 0) + (mode == 2 ? row : 0);
                const float real      = static_cast<float>(corrected) * scale[j] + (mode == 2 ? override_bias[j] :
                                                                                    mode == 1 ? bias[j] :
                                                                                                0.f);
                const float expected  = std::is_same_v<T, int8_t> ?
                                            std::clamp(std::nearbyint(real) - 7.f, -35.f, 27.f) :
                                            float(static_cast<T>(std::clamp(real, -12.5f, 11.25f)));
                ASSERT_EQ(float(y[j + 1]), expected) << "column " << j;
            }
        }
    }
}

#define VERIFY_MV(NS, NB, KB)                                                                                   \
    VerifyMv<int8_t, NB, KB>(ext::NS::spe_mv_v2<Panel<const int8_t, 1, 1>, Panel<const int8_t, NB, KB>, int8_t, \
                                                EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>);                    \
    VerifyMv<float, NB, KB>(ext::NS::spe_mv_v2<Panel<const int8_t, 1, 1>, Panel<const int8_t, NB, KB>, float,   \
                                               EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>);                     \
    VerifyMv<_spe_fp16_, NB, KB>(ext::NS::spe_mv_v2<Panel<const int8_t, 1, 1>, Panel<const int8_t, NB, KB>,     \
                                                    _spe_fp16_, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>)

TEST(QuantizedMV, ScalarLayouts) {
    VERIFY_MV(scalar, 1, 1);
    VERIFY_MV(scalar, 16, 8);
    VERIFY_MV(scalar, 32, 8);
    VERIFY_MV(scalar, 32, 16);
}

#if defined(__riscv)
template <typename Fn> void RunOnWorker(spert::BackendHandle backend, int bytes, Fn run) {
    ASSERT_TRUE(backend.valid());
    spert::Stream stream{ backend, 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) {
        ASSERT_EQ(__riscv_vlenb(), static_cast<size_t>(bytes));
        run();
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
}
#endif

#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
TEST(QuantizedMV, RvvRowMajor) {
    const auto backend = spert::default_backend();
    RunOnWorker(backend, spert::backend_info(backend).vlen, [] { VERIFY_MV(rvv, 1, 1); });
}
#endif

#if defined(SPACEMIT_SPEKERNEL_TEST_IME1)
TEST(QuantizedMV, Ime1Packed) {
    auto backend = spert::default_backend();
    if (spert::backend_info(backend).vlen == 128) {
        backend = spert::backend("spacemit-k3-x100");
    }
    if (!backend.valid()) {
        GTEST_SKIP() << "No IME1 worker";
    }
    const auto       info = spert::backend_info(backend);
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, static_cast<SpineCoreArchID>(info.core_arch_id));
    if (!(arch.fields.core_ext_info.fields.ime & 1) || info.vlen != 32) {
        GTEST_SKIP() << "Requires IME1 and VLEN=256";
    }
    RunOnWorker(backend, 32, [] { VERIFY_MV(ime1, 16, 8); });
}
#endif

#if defined(SPACEMIT_SPEKERNEL_TEST_IME2)
TEST(QuantizedMV, Ime2Packed) {
    const auto       backend = spert::default_backend();
    const auto       info    = spert::backend_info(backend);
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, static_cast<SpineCoreArchID>(info.core_arch_id));
    if (!(arch.fields.core_ext_info.fields.ime & 2) || info.vlen != 128) {
        GTEST_SKIP() << "Requires IME2 and VLEN=1024";
    }
    RunOnWorker(backend, 128, [] { VERIFY_MV(ime2, 32, 16); });
}
#endif
#undef VERIFY_MV
}  // namespace
