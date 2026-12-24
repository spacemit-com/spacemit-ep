// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <type_traits>
#include <vector>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx_helper.h"
#include "spe_kernel_cxx_v2.h"
#include "spert_arch_info.h"
#if defined(__riscv)
#include "core/core.h"
#endif

namespace {
namespace sk = mlir::speir::spekernel;
using namespace mlir::speir;

// A direct call gets K and the output block exclusively from its three pointer types.
template <typename Lhs, typename Rhs, typename Out, typename = void> inline constexpr bool accepts_matrix_tiles = false;
template <typename Lhs, typename Rhs, typename Out>
inline constexpr bool
    accepts_matrix_tiles<Lhs, Rhs, Out, std::void_t<decltype(&sk::spe_mmt4d_v2<Lhs, Rhs, Out, EPILOGUE_TYPE_NONE>)>> =
        true;

static_assert(accepts_matrix_tiles<ConstPackedPtr<float, Tile2D<8, 8>>,
                                   ConstPackedPtr<float, Tile2D_T<16, 8>>,
                                   PackedPtr<float, Tile2D<8, 16>>>);
static_assert(!accepts_matrix_tiles<ConstPackedPtr<float, Tile2D<8, 8>>,
                                    ConstPackedPtr<float, Tile2D_T<16, 7>>,
                                    PackedPtr<float, Tile2D<8, 16>>>);
static_assert(!accepts_matrix_tiles<ConstPackedPtr<float, Tile2D<8, 8>>,
                                    ConstPackedPtr<float, Tile2D_T<16, 8>>,
                                    PackedPtr<float, Tile2D<8, 8>>>);

template <typename Run> void OnComputeCore(Run run) {
#if defined(__riscv)
    SpineArchInfoDef arch{};
    const auto       backend = spert::backend_info(spert::default_backend());
    SpineCoreInfo::GetSpineCoreArchInfo(arch, static_cast<SpineCoreArchID>(backend.core_arch_id));
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) { run(arch); });
    ASSERT_EQ(future.sync(), spert::Status::Ok);
#else
    run(SpineArchInfoDef{});
#endif
}

template <typename... Args> auto Target(const std::function<void(Args...)> & kernel) {
    const auto * target = kernel.template target<void (*)(Args...)>();
    EXPECT_NE(target, nullptr);
    return target ? *target : nullptr;
}

template <typename Function, typename... Params, typename... Args>
void CheckDispatch(Function (*get)(uint64_t, Params...), uint64_t arch, bool accelerated, const Args &... args) {
    const auto scalar = get(0, args...);
    const auto chosen = get(arch, args...);
    ASSERT_TRUE(scalar);
    ASSERT_TRUE(chosen);
    EXPECT_EQ(Target(chosen) != Target(scalar), accelerated);
}

TEST(Mmt4dPackV2Test, SelectorsRespectIsaAndVectorLength) {
    using namespace cinn::backends;

    constexpr size_t fp = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, requant = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
    const auto       caps = NativeSpeKernelCapabilities();
    // Synthetic profiles query dispatch only. Numeric tests execute on the actual worker.
    for (auto id : { SpineCoreArchID::CoreArchA60, SpineCoreArchID::CoreArchA100 }) {
        SpineArchInfoDef arch{};
        SpineCoreInfo::GetSpineCoreArchInfo(arch, id);
        const bool ime1 = id == SpineCoreArchID::CoreArchA60 && (caps & kSpeKernelIme1);
        const bool ime2 = id == SpineCoreArchID::CoreArchA100 && (caps & kSpeKernelIme2);
        const bool rvv  = caps & kSpeKernelRvv;
        for (int vlen : { 32, 64, 128 }) {
            SCOPED_TRACE(::testing::Message() << "core=" << static_cast<int>(id) << " vlenb=" << vlen);
            arch.fields.vector_info = vlen;
            CheckDispatch<sk::spe_mmt4d_function_def>(
                sk::get_spe_mmt4d_function_v2<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                              ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                              PackedPtr<_spe_fp16_, Tile2D<1, 1>>>,
                arch.value, ime2, fp);
            CheckDispatch<sk::spe_mmt4d_function_def>(
                sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<8, 8>>,
                                              ConstPackedPtr<float, Tile2D_T<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>,
                arch.value, rvv && vlen == 128, fp);
            CheckDispatch<sk::spe_mmt4d_quantize_function_def>(
                sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                       ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                       PackedPtr<int8_t, Tile2D<1, 1>>>,
                arch.value, ime1, requant);
            CheckDispatch<sk::spe_mmt4d_quantize_function_def>(
                sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                       ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                       PackedPtr<int8_t, Tile2D<1, 1>>>,
                arch.value, ime2, requant);
            CheckDispatch<sk::spe_pack_function_def>(
                sk::get_spe_pack_function_v2<ConstPackedPtr<int16_t, Tile2D<1, 1>>,
                                             PackedPtr<int16_t, Tile2D_T<8, 32>, ColMajor>>,
                arch.value, ime2 && vlen == 128);
            CheckDispatch<sk::spe_pack_function_def>(
                sk::get_spe_pack_function_v2<ConstPackedPtr<int32_t, Tile2D<1, 1>>,
                                             PackedPtr<int32_t, TileLayout<R<2>, R<4>, C<2>, C<4>>, RowMajor, 64>>,
                arch.value, rvv);
            CheckDispatch<sk::spe_pack_slide_function_def>(
                sk::get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                   PackedPtr<int8_t, Tile2D<16, 16>>>,
                arch.value, ime2 || rvv);
            CheckDispatch<sk::spe_im2col_pack_2d_function_def>(
                sk::get_spe_im2col_pack_2d_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                       PackedPtr<int8_t, Tile2D<8, 8>>, 3, 4, 2, 2, 1, 1>,
                arch.value, rvv);
            CheckDispatch<sk::spe_im2col_pack_2d_function_def>(
                sk::get_spe_im2col_pack_2d_function_v2<int8_t, PackedPtr<int8_t, Tile2D<16, 16>>, 3, 4, 2, 2, 1, 1>,
                arch.value, ime2 && vlen == 128);
        }
        if (ime2 && rvv) {
            auto ime_only = arch, rvv_only = arch;
            ime_only.fields.core_ext_info.fields.rvv = 0;
            rvv_only.fields.core_ext_info.fields.ime = 0;
            auto get = sk::get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                          PackedPtr<int8_t, Tile2D<16, 16>>>;
            EXPECT_EQ(Target(get(arch.value)), Target(get(ime_only.value)));
            EXPECT_NE(Target(get(arch.value)), Target(get(rvv_only.value)));
        }
    }
}

TEST(Mmt4dPackV2Test, MatrixSelectionDistinguishesPhysicalOrderDtypeAndOutputLayout) {
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, SpineCoreArchID::CoreArchA100);
    constexpr size_t fp = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, requant = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;

    EXPECT_TRUE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                                       PackedPtr<float, Tile2D<1, 1>>>(arch.value, fp)));
    EXPECT_FALSE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D_T<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                                       PackedPtr<float, Tile2D<1, 1>>>(arch.value, fp)));
    EXPECT_FALSE((sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 8>>,
                                                ConstPackedPtr<float, TileLayout<R<4>, C<8>, R<8>>>,
                                                PackedPtr<float, Tile2D<1, 1>>>(arch.value, fp)));
    // A physically valid M3N5K7 layout has no compiled scalar instance.
    EXPECT_FALSE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<3, 7>>, ConstPackedPtr<float, Tile2D_T<5, 7>>,
                                       PackedPtr<float, Tile2D<3, 5>>>(0, EPILOGUE_TYPE_NONE)));
    // These M16N32K8 registrations differ only in RHS order. Only the transposed row supports NONE.
    EXPECT_TRUE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D_T<32, 8>>,
                                       PackedPtr<float, Tile2D<1, 1>>>(0, EPILOGUE_TYPE_NONE)));
    EXPECT_FALSE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                                       PackedPtr<float, Tile2D<1, 1>>>(0, EPILOGUE_TYPE_NONE)));
    EXPECT_FALSE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<int32_t, Tile2D<32, 8>>,
                                       PackedPtr<float, Tile2D<1, 1>>>(arch.value, fp)));
    EXPECT_FALSE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                                       PackedPtr<int32_t, Tile2D<1, 1>>>(arch.value, fp)));
    EXPECT_FALSE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                                       PackedPtr<const float, Tile2D<1, 1>>>(arch.value, fp)));
    EXPECT_FALSE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                                       PackedPtr<float, Tile2D<1, 1>>>(arch.value, requant)));
    EXPECT_FALSE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 8>>, ConstPackedPtr<float, Tile2D<32, 8>>,
                                       PackedPtr<float, Tile2D<16, 32>>>(arch.value, fp)));
    EXPECT_FALSE(
        (sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<16, 7>>, ConstPackedPtr<float, Tile2D<32, 7>>,
                                       PackedPtr<float, Tile2D<1, 1>>>(arch.value, fp)));
    // Both RHS types describe 32x16 logical weights, but the mixed x8/x4 kernel pairs N in each byte.

    EXPECT_TRUE((sk::get_spe_mmt4d_quantize_function_v2<
                 ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                 ConstPackedPtr<int4x2_t, Tile2D<16, 16>, RowMajor, alignof(int4x2_t), Axis::R>,
                 PackedPtr<int8_t, Tile2D<1, 1>>>(arch.value, requant)));
    EXPECT_FALSE((sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                         ConstPackedPtr<int4x2_t, Tile2D<32, 8>>,
                                                         PackedPtr<int8_t, Tile2D<1, 1>>>(arch.value, requant)));
    EXPECT_FALSE((sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                         ConstPackedPtr<int8_t, Tile2D_T<32, 16>>,
                                                         PackedPtr<int8_t, Tile2D<1, 1>>>(arch.value, requant)));
}

TEST(Mmt4dPackV2Test, PackSelectorsRejectUnregisteredSourceLayoutStorageWidthAndGeometry) {
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, SpineCoreArchID::CoreArchA100);
    EXPECT_FALSE((
        sk::get_spe_pack_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D_T<3, 5>, ColMajor>>(
            arch.value)));
    EXPECT_FALSE((sk::get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                     PackedPtr<int8_t, Tile2D_T<3, 5>, ColMajor>>(arch.value)));
    EXPECT_FALSE(
        (sk::get_spe_pack_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>, ColMajor>, PackedPtr<int8_t, Tile2D<8, 8>>>(
            arch.value)));
    EXPECT_FALSE((sk::get_spe_pack_function_v2<ConstPackedPtr<int16_t, Tile2D<1, 1>>, PackedPtr<int32_t, Tile2D<8, 8>>>(
        arch.value)));
    EXPECT_FALSE(
        (sk::get_spe_pack_slide_function_v2<ConstPackedPtr<int16_t, Tile2D<1, 1>>, PackedPtr<int32_t, Tile2D<8, 8>>>(
            arch.value)));
    EXPECT_FALSE(
        (sk::get_spe_im2col_pack_2d_function_v2<ConstPackedPtr<int8_t, Tile2D<2, 2>>, PackedPtr<int8_t, Tile2D<8, 8>>,
                                                3, 4, 2, 2, 1, 1>(arch.value)));
    EXPECT_FALSE((
        sk::get_spe_im2col_pack_2d_function_v2<int8_t, PackedPtr<int8_t, Tile2D<8, 8>>, 3, 4, 3, 2, 1, 1>(arch.value)));
}

TEST(Mmt4dPackV2Test, DirectMatrixAndMemrefEntryProduceTheSameBlockedOutput) {
    const sk::spe_pack_function_def pack =
        &sk::spe_pack_entry_v2<ConstPackedPtr<float, Tile2D<1, 1>>, PackedPtr<float, Tile2D_T<16, 8>>>;
    constexpr sk::spe_mmt4d_v2_function_def<ConstPackedPtr<float, TileLayout<R<2>, R<4>, C<8>>, RowMajor, 64>,
                                            ConstPackedPtr<float, TileLayout<C<2>, C<4>, R<16>>>,
                                            PackedPtr<float, Tile2D<8, 16>>> * kernel =
        sk::spe_mmt4d_v2<ConstPackedPtr<float, TileLayout<R<2>, R<4>, C<8>>, RowMajor, 64>,
                         ConstPackedPtr<float, TileLayout<C<2>, C<4>, R<16>>>, PackedPtr<float, Tile2D<8, 16>>,
                         EPILOGUE_TYPE_NONE>;
    const sk::spe_mmt4d_function_def entry =
        &sk::spe_mmt4d_entry_v2<ConstPackedPtr<float, TileLayout<R<2>, R<4>, C<8>>, RowMajor, 64>,
                                ConstPackedPtr<float, TileLayout<C<2>, C<4>, R<16>>>, PackedPtr<float, Tile2D<8, 16>>,
                                kernel>;
    constexpr int n = 19, k = 5, source_pitch = 2 * k + 3, rhs_pitch = 16 * 8 + 5, out_pitch = 8 * 16 + 7;
    std::array<float, 2 + n * source_pitch> weights{};
    for (int c = 0; c < n; ++c) {
        for (int d = 0; d < k; ++d) {
            weights[2 + c * source_pitch + 2 * d] = float(10 * c + d);
        }
    }
    std::array<float, 2 * rhs_pitch + 3> rhs{};
    float                                pad = 0;
    pack(weights.data(), 2 * sizeof(float), { source_pitch * sizeof(float), 2 * sizeof(float) }, rhs.data(),
         3 * sizeof(float), { rhs_pitch * sizeof(float), 128 * sizeof(float) }, { n, k }, { 2, 1, 16, 8 }, &pad);
    // Identity rows expose the packed weights across the output tile boundary.
    alignas(64) std::array<float, 8 * 8> lhs{};
    for (int r = 0; r < k; ++r) {
        lhs[r * 8 + r] = 1;
    }
    // A dense-output entry would use the N-tile pitch as a row pitch. Reserve its span as guards.
    std::array<float, 2 + k * out_pitch> expected;
    expected.fill(-77);
    for (int r = 0; r < k; ++r) {
        for (int c = 0; c < n; ++c) {
            expected[2 + c / 16 * out_pitch + r * 16 + c % 16] = float(10 * c + r);
        }
    }
    sk::spe_epilogue_params_t<float> ep{};
    decltype(expected)               actual;
    actual.fill(-77);
    kernel(ConstPackedPtr<float, TileLayout<R<2>, R<4>, C<8>>, RowMajor, 64>(lhs.data()),
           { 64 * sizeof(float), 64 * sizeof(float) },
           ConstPackedPtr<float, TileLayout<C<2>, C<4>, R<16>>>(rhs.data() + 3),
           { rhs_pitch * sizeof(float), 128 * sizeof(float) }, PackedPtr<float, Tile2D<8, 16>>(actual.data() + 2),
           { 2 * out_pitch * sizeof(float), out_pitch * sizeof(float) }, k, n, k, 0, 0, &ep);
    EXPECT_EQ(expected, actual);

    // The same two RHS tiles can arrive in reverse storage order through a legacy memref.
    std::swap_ranges(rhs.begin() + 3, rhs.begin() + 3 + 128, rhs.begin() + 3 + rhs_pitch);
    constexpr int64_t rhs_pitch_bytes = rhs_pitch * sizeof(float);
    for (const auto & compute :
         { entry, sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, TileLayout<R<2>, R<4>, C<8>>, RowMajor, 64>,
                                                ConstPackedPtr<float, TileLayout<C<2>, C<4>, R<16>>>,
                                                PackedPtr<float, Tile2D<8, 16>>>(0, EPILOGUE_TYPE_NONE) }) {
        ASSERT_TRUE(compute);
        actual.fill(-77);
        compute(lhs.data(), 0, { 64 * sizeof(float), 64 * sizeof(float) }, rhs.data(), (3 + rhs_pitch) * sizeof(float),
                { -rhs_pitch_bytes, 128 * sizeof(float) }, actual.data(), 2 * sizeof(float),
                { 2 * out_pitch * sizeof(float), out_pitch * sizeof(float) }, k, n, k, 0, 0, &ep);
        EXPECT_EQ(expected, actual);
    }
}

TEST(Mmt4dPackV2Test, DirectScalarMatrixUsesBothKTilePitches) {
    constexpr int64_t                     lhs_pitch = 16 * 8 + 5, rhs_pitch = 32 * 8 + 7, bytes = sizeof(float);
    std::array<float, lhs_pitch + 16 * 8> lhs{};
    std::array<float, rhs_pitch + 32 * 8> rhs{};
    lhs[lhs_pitch]        = 2;
    rhs[0]                = 3;
    lhs[0]                = 4;
    rhs[rhs_pitch]        = 5;
    float          output = 0;
    auto           a      = ConstPackedPtr<float, Tile2D<16, 8>>(lhs.data() + lhs_pitch);
    auto           b      = ConstPackedPtr<float, Tile2D<32, 8>>(rhs.data());
    auto           c      = PackedPtr<float, Tile2D<1, 1>>(&output);
    constexpr auto direct = &sk::scalar::spe_mmt4d_v2<decltype(a), decltype(b), decltype(c), EPILOGUE_TYPE_ADD_BIAS>;
    const auto     selected =
        sk::get_spe_mmt4d_function_v2<decltype(a), decltype(b), decltype(c)>(0, EPILOGUE_TYPE_ADD_BIAS);
    ASSERT_TRUE(selected);
    direct(a, { sizeof(lhs), -lhs_pitch * bytes }, b, { sizeof(rhs), rhs_pitch * bytes }, c, { bytes, bytes }, 1, 1, 9,
           0, 0, nullptr);
    EXPECT_FLOAT_EQ(output, 26.0f);
    output = 0;
    selected(lhs.data(), lhs_pitch * bytes, { sizeof(lhs), -lhs_pitch * bytes }, rhs.data(), 0,
             { sizeof(rhs), rhs_pitch * bytes }, &output, 0, { bytes, bytes }, 1, 1, 9, 0, 0, nullptr);
    EXPECT_FLOAT_EQ(output, 26.0f);
}

TEST(Mmt4dPackV2Test, DirectQuantizedMatrixHonorsReversedRhsTilesAndOutputRows) {
    constexpr int64_t                      lhs_pitch = 8 * 8 + 5, rhs_pitch = 16 * 8 + 11, out_bytes = sizeof(int32_t);
    std::array<int8_t, lhs_pitch + 8 * 8>  lhs{};
    std::array<int8_t, rhs_pitch + 16 * 8> rhs{};
    lhs[0]             = 2;
    lhs[8]             = -1;
    lhs[lhs_pitch]     = 4;
    lhs[lhs_pitch + 8] = 3;
    rhs[rhs_pitch]     = 3;
    rhs[0]             = 5;
    std::array<int32_t, 2>           rows{ -1, 2 };
    int32_t                          col = 7;
    sk::spe_epilogue_params_t<float> ep{};
    ep.parameters.MMT4D.rows_sum = rows.data();
    ep.parameters.MMT4D.cols_sum = &col;

    std::array<int32_t, 6> out;
    out.fill(-99);
    const std::array<int64_t, 2> lhs_stride{ sizeof(lhs), lhs_pitch }, rhs_stride{ sizeof(rhs), -rhs_pitch },
        out_stride{ sizeof(out), -3 * out_bytes };
    sk::spe_mmt4d_quantize_v2<ConstPackedPtr<int8_t, Tile2D<8, 8>>, ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                              PackedPtr<int32_t, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>(
        ConstPackedPtr<int8_t, Tile2D<8, 8>>(lhs.data()), lhs_stride,
        ConstPackedPtr<int8_t, Tile2D<16, 8>>(rhs.data() + rhs_pitch), rhs_stride,
        PackedPtr<int32_t, Tile2D<1, 1>>(out.data() + 4), out_stride, 2, 1, 9, 0, 0, &ep);
    // Row 0 lands in slot 4, row 1 in slot 1. The gap and both guards must survive.
    EXPECT_EQ(out, (std::array<int32_t, 6>{ -99, 21, -99, -99, 32, -99 }));
}

template <typename T, int64_t mb, int64_t nb, int64_t kb, bool transb, typename Expected>
void CheckMatrix(const sk::spe_mmt4d_function_def & typed,
                 sk::spe_epilogue_params_t<float> & ep,
                 Expected                           expected_value) {
    const int64_t     m = 2 * mb + 3, n = 2 * nb + 5, k = 2 * kb - 3;
    constexpr int64_t bytes = sizeof(T), lhs_offset = 8, rhs_offset = 12, out_offset = 4;
    const int64_t     lhs_pitch = 2 * mb * kb + 16, rhs_pitch = 2 * nb * kb;
    std::vector<T>    lhs(m * k), rhs(n * k);
    for (int64_t j = 0; j < m * k; ++j) {
        lhs[j] = T(float((j * 5 + j / k) % 11 - 5));
    }
    for (int64_t j = 0; j < n * k; ++j) {
        rhs[j] = T(float((j * 3 + j / k) % 7 - 3));
    }

    auto pack_lhs = sk::get_spe_pack_function_v2<ConstPackedPtr<T, Tile2D<1, 1>>, PackedPtr<T, Tile2D<mb, kb>>>(0);
    auto pack_rhs =
        sk::get_spe_pack_function_v2<ConstPackedPtr<T, Tile2D<1, 1>>,
                                     PackedPtr<T, std::conditional_t<transb, Tile2D_T<nb, kb>, Tile2D<nb, kb>>>>(0);
    ASSERT_TRUE(pack_lhs);
    ASSERT_TRUE(pack_rhs);
    std::vector<T>               packed_lhs(lhs_offset + 3 * lhs_pitch), packed_rhs(rhs_offset + 3 * rhs_pitch);
    T                            pad = T(0.0f);
    const std::array<int64_t, 2> a_strides{ lhs_pitch * bytes, mb * kb * bytes };
    const std::array<int64_t, 2> b_strides{ rhs_pitch * bytes, nb * kb * bytes };
    pack_lhs(lhs.data(), 0, { k * bytes, bytes }, packed_lhs.data(), lhs_offset * bytes, a_strides, { m, k },
             { 3, 2, mb, kb }, &pad);
    pack_rhs(rhs.data(), 0, { k * bytes, bytes }, packed_rhs.data(), rhs_offset * bytes, b_strides, { n, k },
             { 3, 2, nb, kb }, &pad);

    const int64_t  row_pitch = n + 7, out_pitch = mb * row_pitch + 8;
    const T        guard = T(101.0f);
    std::vector<T> expected(out_offset + 3 * out_pitch, guard);
    for (int64_t r = 0; r < m; ++r) {
        for (int64_t c = 0; c < n; ++c) {
            float dot = 0;
            for (int64_t d = 0; d < k; ++d) {
                dot += float(lhs[r * k + d]) * float(rhs[c * k + d]);
            }
            expected[out_offset + r / mb * out_pitch + r % mb * row_pitch + c] = T(expected_value(dot, mb + r, nb + c));
        }
    }
    ASSERT_TRUE(typed);
    std::vector<T> actual(expected.size(), guard);
    typed(packed_lhs.data(), lhs_offset * bytes, a_strides, packed_rhs.data(), rhs_offset * bytes, b_strides,
          actual.data(), out_offset * bytes, { out_pitch * bytes, row_pitch * bytes }, m, n, k, mb, nb, &ep);
    EXPECT_EQ(expected, actual);
}

TEST(Mmt4dPackV2Test, FloatingMatmulConsumesBothPackedRhsLayouts) {
    OnComputeCore([](SpineArchInfoDef arch) {
        const int          nb = arch.fields.vector_info == 32 ? 16 : 32;
        std::vector<float> bias(4 * 32);
        for (size_t c = 0; c < bias.size(); ++c) {
            bias[c] = float(int(c % 11) - 5);
        }
        sk::spe_epilogue_params_t<float> ep{};
        ep.parameters.AddBias.bias           = bias.data();
        ep.parameters.MinMaxClip.f_min_value = -23.0f;
        ep.parameters.MinMaxClip.f_max_value = 21.0f;
        const auto expected                  = [&](float dot, int64_t, int64_t c) {
            return std::clamp(dot + bias[c], -23.0f, 21.0f);
        };
        constexpr size_t           flags = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
        sk::spe_mmt4d_function_def compute =
            sk::get_spe_mmt4d_function_v2<ConstPackedPtr<_spe_fp16_, Tile2D<16, 8>>,
                                          ConstPackedPtr<_spe_fp16_, Tile2D<32, 8>>,
                                          PackedPtr<_spe_fp16_, Tile2D<1, 1>>>(arch.value, flags);
        ep.parameters.AddBias.bias_stride_0 = 32 * sizeof(float);
        CheckMatrix<_spe_fp16_, 16, 32, 8, false>(compute, ep, expected);
        // The executor's function slot also holds a different block and a transposed, FP32 RHS.

        ep.parameters.AddBias.bias_stride_0 = nb * sizeof(float);
        if (nb == 16) {
            compute =
                sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<8, 8>>,
                                              ConstPackedPtr<float, Tile2D_T<16, 8>>, PackedPtr<float, Tile2D<1, 1>>>(
                    arch.value, flags);
            CheckMatrix<float, 8, 16, 8, true>(compute, ep, expected);
        } else {
            compute =
                sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<8, 8>>,
                                              ConstPackedPtr<float, Tile2D_T<32, 8>>, PackedPtr<float, Tile2D<1, 1>>>(
                    arch.value, flags);
            CheckMatrix<float, 8, 32, 8, true>(compute, ep, expected);
        }
    });
}

TEST(Mmt4dPackV2Test, RequantizationUsesGlobalRowAndColumnMetadata) {
    OnComputeCore([](SpineArchInfoDef arch) {
        const std::array<int, 3> block =
            arch.fields.vector_info == 32 ? std::array<int, 3>{ 8, 16, 8 } : std::array<int, 3>{ 16, 32, 16 };
        const int            mb = block[0], nb = block[1];
        std::vector<int32_t> rows(4 * mb), cols(4 * nb);
        std::vector<float>   scale(4 * nb), bias(4 * nb);
        for (int i = 0; i < 4 * mb; ++i) {
            rows[i] = i % 7 - 4;
        }
        for (int i = 0; i < 4 * nb; ++i) {
            cols[i]  = i % 5 - 2;
            scale[i] = (i % 2 + 1) * 0.25f;
            bias[i]  = (i % 11 - 5) * 0.25f;
        }
        sk::spe_epilogue_params_t<float> ep{};
        ep.parameters.MMT4D.rows_sum                   = rows.data();
        ep.parameters.MMT4D.rows_sum_stride_0          = mb * sizeof(int32_t);
        ep.parameters.MMT4D.cols_sum                   = cols.data();
        ep.parameters.MMT4D.cols_sum_stride_0          = nb * sizeof(int32_t);
        ep.parameters.AddBias.bias                     = bias.data();
        ep.parameters.AddBias.bias_stride_0            = nb * sizeof(float);
        ep.parameters.ReQuantAndDeQuant.scale          = scale.data();
        ep.parameters.ReQuantAndDeQuant.scale_stride_0 = nb * sizeof(float);
        ep.parameters.ReQuantAndDeQuant.zero_point     = -6;
        ep.parameters.MinMaxClip.min_value             = -15;
        ep.parameters.MinMaxClip.max_value             = 12;
        constexpr size_t flags                         = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
        const auto       expected                      = [&](float dot, int64_t r, int64_t c) {
            const float scaled = (dot + rows[r] + cols[c]) * scale[c] + bias[c];
            return std::clamp(int(std::nearbyint(scaled)) - 6, -15, 12);
        };
        if (mb == 8) {
            const auto typed =
                sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                                       ConstPackedPtr<int8_t, Tile2D<16, 8>>,
                                                       PackedPtr<int8_t, Tile2D<1, 1>>>(arch.value, flags);
            CheckMatrix<int8_t, 8, 16, 8, false>(typed, ep, expected);
        } else {
            const auto typed =
                sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<16, 16>>,
                                                       ConstPackedPtr<int8_t, Tile2D<32, 16>>,
                                                       PackedPtr<int8_t, Tile2D<1, 1>>>(arch.value, flags);
            CheckMatrix<int8_t, 16, 32, 16, false>(typed, ep, expected);
        }
    });
}

template <typename T, int64_t mb, int64_t nb, bool inner, bool outer>
void CheckPack(uint64_t arch, int64_t column_step) {
    constexpr int64_t            bytes = sizeof(T), src_offset = 8, dst_offset = 4;
    const int64_t                m = 2 * mb - 3, n = 3 * nb - 5, row_pitch = n * column_step + 6;
    const int64_t                panel_pitch = mb * nb + 4, outer_pitch = (outer ? 2 : 3) * panel_pitch + 8;
    const std::array<int64_t, 2> grid{ outer ? 3 : 2, outer ? 2 : 3 };
    const std::array<int64_t, 4> shape{ grid[0], grid[1], inner ? nb : mb, inner ? mb : nb };
    const T                      guard = 103, pad = -17;
    std::vector<T> input(src_offset + m * row_pitch, guard), expected(dst_offset + shape[0] * outer_pitch, guard);
    for (int64_t r = 0; r < 2 * mb; ++r) {
        for (int64_t c = 0; c < 3 * nb; ++c) {
            const int64_t tile =
                outer ? c / nb * outer_pitch + r / mb * panel_pitch : r / mb * outer_pitch + c / nb * panel_pitch;
            const int64_t lane = inner ? c % nb * mb + r % mb : r % mb * nb + c % nb;
            auto &        dst  = expected[dst_offset + tile + lane];
            dst                = pad;
            if (r < m && c < n) {
                dst                                                 = T((r * 7 + c * 11) % 97);
                input[src_offset + r * row_pitch + c * column_step] = dst;
            }
        }
    }
    std::vector<T> pad_row(3 * nb, pad);
    std::vector<T> direct(expected.size(), guard);
    sk::spe_pack_v2(ConstPackedPtr<T, Tile2D<1, 1>>(input.data() + src_offset),
                    { row_pitch * bytes, column_step * bytes },
                    PackedPtr<T, std::conditional_t<inner, Tile2D_T<mb, nb>, Tile2D<mb, nb>>,
                              std::conditional_t<outer, ColMajor, RowMajor>>(direct.data() + dst_offset),
                    { outer_pitch * bytes, panel_pitch * bytes }, { m, n }, grid, pad_row.data());
    EXPECT_EQ(expected, direct);
    const auto pack =
        sk::get_spe_pack_function_v2<ConstPackedPtr<T, Tile2D<1, 1>>,
                                     PackedPtr<T, std::conditional_t<inner, Tile2D_T<mb, nb>, Tile2D<mb, nb>>,
                                               std::conditional_t<outer, ColMajor, RowMajor>>>(arch);
    ASSERT_TRUE(pack);
    std::vector<T> actual(expected.size(), guard);
    pack(input.data(), src_offset * bytes, { row_pitch * bytes, column_step * bytes }, actual.data(),
         dst_offset * bytes, { outer_pitch * bytes, panel_pitch * bytes }, { m, n }, shape, pad_row.data());
    EXPECT_EQ(expected, actual);
}

TEST(Mmt4dPackV2Test, PackPreservesPermutationsBytePitchesAndPadding) {
    OnComputeCore([](SpineArchInfoDef arch) {
        CheckPack<int32_t, 8, 8, false, false>(arch.value, 2);
        CheckPack<int16_t, 8, 32, true, true>(arch.value, 1);
        CheckPack<int8_t, 8, 8, false, true>(0, 2);
        CheckPack<int8_t, 8, 8, true, false>(0, 2);
    });
}

TEST(Mmt4dPackV2Test, SlidePadsTheWholeRequestedTileGrid) {
    OnComputeCore([](SpineArchInfoDef arch) {
        constexpr int64_t            mb = 16, kb = 16, rows = 17, channels = 21, left = 5, offset = 8;
        constexpr int8_t             guard = 103, pad = -17;
        const std::array<int64_t, 2> grid{ 3, 2 }, in_stride{ channels, 1 }, out_stride{ 2 * mb * kb, mb * kb };
        std::array<int8_t, offset + rows * channels> input{};
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = int8_t(i % 91);
        }
        std::array<int8_t, 2 * kb> pad_row;
        pad_row.fill(pad);
        std::vector<int8_t> expected(offset + grid[0] * out_stride[0] + offset, guard);
        for (int64_t r = 0; r < grid[0] * mb; ++r) {
            for (int64_t c = 0; c < grid[1] * kb; ++c) {
                const int64_t dst = offset + r / mb * out_stride[0] + c / kb * out_stride[1] + r % mb * kb + c % kb;
                expected[dst] =
                    r >= left && r < left + rows && c < channels ? input[offset + (r - left) * channels + c] : pad;
            }
        }
        std::vector<int8_t> actual(expected.size(), guard);
        sk::spe_pack_slide_v2(ConstPackedPtr<int8_t, Tile2D<1, 1>>(input.data() + offset), in_stride,
                              PackedPtr<int8_t, Tile2D<mb, kb>>(actual.data() + offset), out_stride, { rows, channels },
                              grid, { left, 0 }, pad_row.data());
        EXPECT_EQ(expected, actual);
        const auto pack =
            sk::get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<mb, kb>>>(
                arch.value);
        ASSERT_TRUE(pack);
        std::fill(actual.begin(), actual.end(), guard);
        pack(input.data(), offset, in_stride, actual.data(), offset, out_stride, { rows, channels },
             { grid[0], grid[1], mb, kb }, { left, 0 }, pad_row.data());
        EXPECT_EQ(expected, actual);
    });
}

TEST(Mmt4dPackV2Test, EmptyOuterGridLeavesDestinationUntouched) {
    OnComputeCore([](SpineArchInfoDef arch) {
        const auto pack =
            sk::get_spe_pack_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<16, 16>>>(
                arch.value);
        const auto slide =
            sk::get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<16, 16>>>(
                arch.value);
        ASSERT_TRUE(pack);
        ASSERT_TRUE(slide);
        int8_t guard = 42;
        for (const std::array<int64_t, 2> grid : {
                 std::array<int64_t, 2>{ 0, 1 },
                  { 1, 0 }
        }) {
            // Neither zero extent supplies a destination tile or a readable input/padding value.
            const std::array<int64_t, 4> shape{ grid[0], grid[1], 16, 16 };
            pack(nullptr, 0, { 1, 1 }, &guard, 0, { 256, 256 }, { 1, 1 }, shape, nullptr);
            slide(nullptr, 0, { 1, 1 }, &guard, 0, { 256, 256 }, { 1, 1 }, shape, { 2, 0 }, nullptr);
            EXPECT_EQ(guard, 42);
        }
    });
}

template <int64_t mb, int64_t kb>
void CheckPaddedWindows(std::initializer_list<sk::spe_im2col_pack_2d_function_def> kernels) {
    constexpr int64_t            channels = 4, row_pitch = 11 * channels + 5, panel_pitch = mb * kb + 5;
    constexpr int64_t            start = 2, count = 18, offset = 7, mc = (count + mb - 1) / mb;
    constexpr int8_t             guard = 101, pad = -19;
    const std::array<int64_t, 2> in_shape{ 7, 11 }, out_shape{ 4, 5 };
    // Reserve enough guard panels to catch a mistaken 7x8 fallback without writing past the allocation.
    const std::array<int64_t, 2> dst_stride{ (7 * 8 * channels / kb) * panel_pitch + 9, panel_pitch };
    std::vector<int8_t> input(offset + in_shape[0] * row_pitch), expected(offset + mc * dst_stride[0] + 7, guard);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = int8_t(i % 97);
    }
    for (int64_t m = 0; m < mc * mb; ++m) {
        for (int64_t k = 0; k < 3 * 4 * channels; ++k) {
            const int64_t y   = (start + m) / out_shape[1] * 2 + k / (4 * channels) - 1;
            const int64_t x   = (start + m) % out_shape[1] * 2 + k / channels % 4 - 1;
            const auto    dst = offset + m / mb * dst_stride[0] + k / kb * dst_stride[1] + m % mb * kb + k % kb;
            expected[dst]     = m < count && y >= 0 && x >= 0 && y < in_shape[0] && x < in_shape[1] ?
                                    input[offset + y * row_pitch + x * channels + k % channels] :
                                    pad;
        }
    }
    int8_t              pad_value = pad;
    std::vector<int8_t> actual(expected.size(), guard);
    sk::spe_im2col_pack_2d_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<mb, kb>>, 3, 4, 2, 2, 1,
                              1>(ConstPackedPtr<int8_t, Tile2D<1, 1>>(input.data() + offset), { row_pitch, channels },
                                 PackedPtr<int8_t, Tile2D<mb, kb>>(actual.data() + offset), dst_stride, in_shape,
                                 out_shape, 1, 0, 1, 1, start, count, &pad_value);
    EXPECT_EQ(expected, actual);
    for (const auto & pack : kernels) {
        ASSERT_TRUE(pack);
        std::fill(actual.begin(), actual.end(), guard);
        pack(input.data(), offset, { row_pitch, channels }, actual.data(), offset, dst_stride, in_shape.data(),
             out_shape.data(), 1, 0, 1, 1, start, count, &pad_value);
        EXPECT_EQ(expected, actual);
    }
}

TEST(Mmt4dPackV2Test, FusedIm2colPackKeepsPitchedWindowSubrange) {
    OnComputeCore([](SpineArchInfoDef arch) {
        CheckPaddedWindows<16, 16>({
            sk::get_spe_im2col_pack_2d_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>,
                                                   PackedPtr<int8_t, Tile2D<16, 16>>, 3, 4, 2, 2, 1, 1>(arch.value),
        });
    });
}

TEST(Mmt4dPackV2Test, NarrowPaddedIm2colWritesOnlyThreeByFourWindows) {
    OnComputeCore([](SpineArchInfoDef arch) {
        CheckPaddedWindows<8, 8>({
            sk::get_spe_im2col_pack_2d_function_v2<int8_t, PackedPtr<int8_t, Tile2D<8, 8>>, 3, 4, 2, 2, 1, 1>(
                arch.value),
        });
    });
}

// Panel gaps must survive both a vectorized whole block and a partial block.
template <typename element_type, int kh, int kw, int step, int channels>
void CheckUnpaddedIm2colPanels(SpineArchInfoDef arch) {
    constexpr int64_t                mb = 16, kb = 8, depth = kh * kw * channels, panels = (depth + kb - 1) / kb;
    constexpr int64_t                start = 3, count = 37, blocks = (count + mb - 1) / mb;
    constexpr std::array<int64_t, 2> out_shape{ 3, 20 }, in_shape{ 2 * step + kh, 19 * step + kw };
    constexpr int64_t                row_pitch = in_shape[1] * channels + 5, panel_pitch = mb * kb + 7;
    constexpr int64_t                block_pitch = panels * panel_pitch + 9, offset = 3, bytes = sizeof(element_type);
    const auto kernel = sk::get_spe_im2col_pack_2d_function_v2<element_type, PackedPtr<element_type, Tile2D<mb, kb>>,
                                                               kh, kw, step, step, 1, 1>(arch.value);
    ASSERT_TRUE(kernel);
    const auto                guard = static_cast<element_type>(101.f);
    auto                      pad   = static_cast<element_type>(-17.f);
    std::vector<element_type> input(offset + in_shape[0] * row_pitch);
    std::vector<element_type> expected(offset + blocks * block_pitch, guard), actual(expected);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<element_type>(static_cast<float>(i % 97));
    }
    for (int64_t m = 0; m < blocks * mb; ++m) {
        for (int64_t k = 0; k < depth; ++k) {
            const auto y   = (start + m) / out_shape[1] * step + k / (kw * channels);
            const auto x   = (start + m) % out_shape[1] * step + k / channels % kw;
            const auto dst = offset + m / mb * block_pitch + k / kb * panel_pitch + m % mb * kb + k % kb;
            expected[dst]  = m < count ? input[offset + y * row_pitch + x * channels + k % channels] : pad;
        }
    }
    kernel(input.data(), offset * bytes, { row_pitch * bytes, channels * bytes }, actual.data(), offset * bytes,
           { block_pitch * bytes, panel_pitch * bytes }, in_shape.data(), out_shape.data(), 0, 0, 0, 0, start, count,
           &pad);
    EXPECT_EQ(actual, expected);
}

TEST(Mmt4dPackV2Test, UnpaddedFloatPatchKeepsGapsBetweenKPanels_Full) {
    OnComputeCore([](SpineArchInfoDef arch) { CheckUnpaddedIm2colPanels<float, 8, 8, 8, 2>(arch); });
}

TEST(Mmt4dPackV2Test, UnpaddedHalfIc4HandlesSameRowAndCrossRowVectorGroups_Full) {
    OnComputeCore([](SpineArchInfoDef arch) { CheckUnpaddedIm2colPanels<_spe_fp16_, 3, 4, 2, 4>(arch); });
}

// When two large integer terms almost cancel, rounding either term to FP32 first loses the residual.
TEST(Mmt4dPackV2Test, DequantizationAppliesZeroPointCorrectionBeforeConvertingToFloat_Full) {
    constexpr int64_t   k = 1043, kc = (k + 7) / 8;
    std::vector<int8_t> lhs(kc * 64), rhs(kc * 128);
    int32_t             column_sum = 0;
    for (int64_t i = 0; i < k; ++i) {
        const int8_t a           = i + 1 == k ? 126 : 127;
        const int8_t b           = i + 1 == k ? -1 : 127;
        lhs[i / 8 * 64 + i % 8]  = a;
        rhs[i / 8 * 128 + i % 8] = b;
        column_sum -= 127 * b;
    }
    float                            scale = 1.f, result = -1.f;
    sk::spe_epilogue_params_t<float> ep{};
    ep.parameters.MMT4D.cols_sum          = &column_sum;
    ep.parameters.ReQuantAndDeQuant.scale = &scale;
    ep.parameters.MinMaxClip.f_min_value  = -10.f;
    ep.parameters.MinMaxClip.f_max_value  = 10.f;
    auto kernel =
        sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                               ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<float, Tile2D<1, 1>>>(
            0, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT);
    ASSERT_TRUE(kernel);
    kernel(lhs.data(), 0, { kc * 64, 64 }, rhs.data(), 0, { kc * 128, 128 }, &result, 0,
           { sizeof(float), sizeof(float) }, 1, 1, k, 0, 0, &ep);
    EXPECT_EQ(result, 1.f);
}

TEST(Mmt4dPackV2Test, RequantizationSaturatesLargeFiniteValuesBeforeNarrowing) {
    std::array<int8_t, 64>  lhs{ 1 };
    std::array<int8_t, 128> rhs{ 1 };
    rhs[8] = -1;
    std::array<int32_t, 2>           cols{};
    std::array<float, 2>             scales{ 3.e9f, 3.e9f };
    std::array<int8_t, 2>            out{};
    sk::spe_epilogue_params_t<float> ep{};
    ep.parameters.MMT4D.cols_sum          = cols.data();
    ep.parameters.ReQuantAndDeQuant.scale = scales.data();
    ep.parameters.MinMaxClip.min_value    = -128;
    ep.parameters.MinMaxClip.max_value    = 127;
    auto kernel =
        sk::get_spe_mmt4d_quantize_function_v2<ConstPackedPtr<int8_t, Tile2D<8, 8>>,
                                               ConstPackedPtr<int8_t, Tile2D<16, 8>>, PackedPtr<int8_t, Tile2D<1, 1>>>(
            0, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT);
    ASSERT_TRUE(kernel);
    kernel(lhs.data(), 0, { 64, 64 }, rhs.data(), 0, { 128, 128 }, out.data(), 0, { 2, 2 }, 1, 2, 1, 0, 0, &ep);
    EXPECT_EQ(out, (std::array<int8_t, 2>{ 127, -128 }));
}

TEST(Mmt4dPackV2Test, TransposedMatrixUsesRhsPitchAcrossTwoNPanels) {
    OnComputeCore([](SpineArchInfoDef arch) {
        constexpr int64_t            mb = 8, nb = 32, kb = 8, n = nb + 3, panel = nb * kb;
        std::array<float, mb * kb>   lhs{ 1 };
        std::array<float, 3 * panel> rhs{};
        std::array<float, n>         out{};
        // The logical first N panel is the middle physical panel. The last one is a guard.
        for (int j = 0; j < n; ++j) {
            rhs[(1 - j / nb) * panel + j % nb] = static_cast<float>(10 + j);
        }
        auto kernel =
            sk::get_spe_mmt4d_function_v2<ConstPackedPtr<float, Tile2D<mb, kb>>,
                                          ConstPackedPtr<float, Tile2D_T<nb, kb>>, PackedPtr<float, Tile2D<1, 1>>>(
                arch.value, EPILOGUE_TYPE_NONE);
        ASSERT_TRUE(kernel);
        constexpr int64_t bytes = sizeof(float);
        kernel(lhs.data(), 0, { mb * kb * bytes, mb * kb * bytes }, rhs.data(), panel * bytes,
               { -panel * bytes, panel * bytes }, out.data(), 0, { n * bytes, n * bytes }, 1, n, kb, 0, 0, nullptr);
        for (int j = 0; j < n; ++j) {
            EXPECT_EQ(out[j], 10 + j) << j;
        }
    });
}

TEST(Mmt4dPackV2Test, PackKeepsTheGapBetweenTwoKPanels) {
    OnComputeCore([](SpineArchInfoDef arch) {
        constexpr int                   mb = 16, kb = 16, pitch = mb * kb + 16;
        std::array<int8_t, mb * 2 * kb> input;
        std::array<int8_t, 2 * pitch>   output, expected;
        int8_t                          pad = -7;
        output.fill(103);
        expected = output;
        for (int i = 0; i < mb; ++i) {
            for (int j = 0; j < 2 * kb; ++j) {
                input[i * 2 * kb + j]                      = static_cast<int8_t>((i + j) % 97);
                expected[j / kb * pitch + i * kb + j % kb] = input[i * 2 * kb + j];
            }
        }
        auto kernel =
            sk::get_spe_pack_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<mb, kb>>>(
                arch.value);
        ASSERT_TRUE(kernel);
        kernel(input.data(), 0, { 2 * kb, 1 }, output.data(), 0, { 2 * pitch, pitch }, { mb, 2 * kb }, { 1, 2, mb, kb },
               &pad);
        EXPECT_EQ(expected, output);
    });
}

TEST(Mmt4dPackV2Test, TransposedPackFillsExtraPhysicalBlocks) {
    OnComputeCore([](SpineArchInfoDef arch) {
        constexpr int64_t              mb = 8, kb = 32, elems = mb * kb, bytes = sizeof(int16_t);
        std::array<int16_t, elems>     input;
        std::array<int16_t, 2 * elems> output, expected;
        int16_t                        pad = -7;
        input.fill(4);
        output.fill(103);
        expected.fill(pad);
        std::fill_n(expected.begin(), elems, 4);
        auto kernel = sk::get_spe_pack_function_v2<ConstPackedPtr<int16_t, Tile2D<1, 1>>,
                                                   PackedPtr<int16_t, Tile2D_T<mb, kb>, ColMajor>>(arch.value);
        ASSERT_TRUE(kernel);
        kernel(input.data(), 0, { kb * bytes, bytes }, output.data(), 0, { elems * bytes, elems * bytes }, { mb, kb },
               { 2, 1, kb, mb }, &pad);
        EXPECT_EQ(expected, output);
    });
}

TEST(Mmt4dPackV2Test, SlideAppliesColumnOffsetOnNativeCores) {
    OnComputeCore([](SpineArchInfoDef arch) {
        std::array<int8_t, 16 * 16> input, output, expected;
        int8_t                      pad = -7;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                input[i * 16 + j]    = static_cast<int8_t>(i + j);
                expected[i * 16 + j] = j == 0 ? pad : input[i * 16 + j - 1];
            }
        }
        auto kernel =
            sk::get_spe_pack_slide_function_v2<ConstPackedPtr<int8_t, Tile2D<1, 1>>, PackedPtr<int8_t, Tile2D<16, 16>>>(
                arch.value);
        ASSERT_TRUE(kernel);
        output.fill(103);
        kernel(input.data(), 0, { 16, 1 }, output.data(), 0, { 256, 256 }, { 16, 16 }, { 1, 1, 16, 16 }, { 0, 1 },
               &pad);
        EXPECT_EQ(expected, output);
    });
}

template <int mb, int kb> void CheckOneIm2colPosition(uint64_t arch) {
    constexpr int                     channels = 4, width = 32, row_pitch = (2 * (width - 1) + 8) * channels;
    constexpr int                     depth = 7 * 8 * channels, block = mb * depth;
    std::array<int8_t, 7 * row_pitch> input;
    std::array<int8_t, width * depth> out, expected;
    int8_t                            pad = -71;
    std::array<int64_t, 2>            in_shape{ 7, row_pitch / channels }, out_shape{ 1, width };
    auto                              kernel =
        sk::get_spe_im2col_pack_2d_function_v2<int8_t, PackedPtr<int8_t, Tile2D<mb, kb>>, 7, 8, 2, 2, 1, 1>(arch);
    ASSERT_TRUE(kernel);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<int8_t>(static_cast<int>(i % 113) - 56);
    }
    out.fill(104);
    expected = out;
    kernel(input.data(), 0, { row_pitch, channels }, out.data(), 0, { block, mb * kb }, in_shape.data(),
           out_shape.data(), 0, 0, 0, 0, 1, 0, &pad);
    EXPECT_EQ(expected, out);
    // Only the first M lane contains a window. A full row's allocation guards the following panels.
    for (int i = 0; i < mb; ++i) {
        for (int k = 0; k < depth; ++k) {
            expected[k / kb * mb * kb + i * kb + k % kb] =
                i == 0 ? input[k / (8 * channels) * row_pitch + 2 * channels + k % (8 * channels)] : pad;
        }
    }
    kernel(input.data(), 0, { row_pitch, channels }, out.data(), 0, { block, mb * kb }, in_shape.data(),
           out_shape.data(), 0, 0, 0, 0, 1, 1, &pad);
    EXPECT_EQ(expected, out);
}

TEST(Mmt4dPackV2Test, Im2colSubrangeWritesOneMBlock_Full) {
    OnComputeCore([](SpineArchInfoDef arch) {
        CheckOneIm2colPosition<8, 8>(arch.value);
        CheckOneIm2colPosition<16, 16>(arch.value);
    });
}

}  // namespace
