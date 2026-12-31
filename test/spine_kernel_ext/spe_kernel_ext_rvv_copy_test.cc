// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>
#include <riscv_vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

#include "core/core.h"
#include "spe_kernel_cxx.h"
#include "spe_kernel_def.h"
#include "spe_kernel_ext.h"
#include "spert_arch_info.h"

using mlir::speir::spekernel_ext::Panel;

namespace {
namespace sk = mlir::speir::spekernel;

template <typename Fn> void LaunchAndSync(spert::Stream & stream, Fn fn) {
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, std::move(fn));
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
}

template <typename T> T TestValue(int64_t index) {
    if constexpr (std::is_same_v<T, int8_t>) {
        return static_cast<int8_t>((index * 13 + 3) % 256 - 128);
    }
    return static_cast<T>(static_cast<float>((index * 13 + 3) % 31 - 15) / 8.0f);
}

template <typename T> void ExpectExact(const std::vector<T> & expected, const std::vector<T> & actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i], actual[i]) << "index=" << i;
    }
}

template <typename T>
void RunTileCopyCase(std::array<int64_t, 2> in_size,
                     int64_t                input_channels,
                     int64_t                output_channels,
                     int64_t                channel_offset,
                     int64_t                row_padding,
                     std::array<int64_t, 2> tile_start,
                     std::array<int64_t, 2> tile_size,
                     T                      pad) {
    const int64_t  row_stride = in_size[1] * input_channels + row_padding;
    std::vector<T> input(in_size[0] * row_stride);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = TestValue<T>(static_cast<int64_t>(i));
    }
    const int64_t  output_count = tile_size[0] * tile_size[1] * output_channels;
    std::vector<T> expected(output_count);
    std::vector<T> actual(output_count);
    T *            input_base = input.data() + channel_offset;

    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::scalar::spe_tile_cpy_nc<T, 2>(input_base, expected.data(), &pad, input_channels, output_channels, in_size,
                                          { row_stride, input_channels }, tile_start, tile_size);
    });
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::rvv::spe_tile_cpy_nc<T, 2>(input_base, actual.data(), &pad, input_channels, output_channels, in_size,
                                       { row_stride, input_channels }, tile_start, tile_size);
    });
    ExpectExact(expected, actual);
}

template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void RunIm2colCase(std::array<int64_t, 2> in_size,
                   int64_t                input_channels,
                   int64_t                group_channels,
                   int64_t                channel_offset,
                   int64_t                row_padding,
                   std::array<int64_t, 2> o_start,
                   std::array<int64_t, 2> o_size,
                   int64_t                pad_t,
                   int64_t                pad_l,
                   T                      pad_value = T{ 0 }) {
    const int64_t  row_stride = in_size[1] * input_channels + row_padding;
    std::vector<T> input(in_size[0] * row_stride);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = TestValue<T>(static_cast<int64_t>(i));
    }
    const int64_t  output_count = o_size[0] * o_size[1] * kh * kw * group_channels;
    std::vector<T> expected(output_count);
    std::vector<T> actual(output_count);
    T *            input_base = input.data() + channel_offset;

    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::scalar::spe_im2col_2d_nc<T, kh, kw, sh, sw>(input_base, expected.data(), in_size,
                                                        { row_stride, input_channels }, o_start, o_size, pad_t, pad_l,
                                                        group_channels, input_channels, &pad_value);
    });
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::rvv::spe_im2col_2d_nc<T, kh, kw, sh, sw>(input_base, actual.data(), in_size, { row_stride, input_channels },
                                                     o_start, o_size, pad_t, pad_l, group_channels, input_channels,
                                                     &pad_value);
    });
    ExpectExact(expected, actual);
}

// Runtime-geometry counterpart of RunIm2colCase: the common ABI carries the
// geometry (dilation included) as runtime arguments, so one call covers every
// case below and the scalar reference is the semantic contract it must match.
template <typename T>
void RunCommonIm2colCase(std::array<int64_t, 2> in_size,
                         int64_t                input_channels,
                         int64_t                group_channels,
                         int64_t                channel_offset,
                         int64_t                row_padding,
                         std::array<int64_t, 2> o_start,
                         std::array<int64_t, 2> o_size,
                         int64_t                kh,
                         int64_t                kw,
                         int64_t                sh,
                         int64_t                sw,
                         int64_t                dh,
                         int64_t                dw,
                         int64_t                pad_t,
                         int64_t                pad_l,
                         T                      pad_value = T{ 0 }) {
    const int64_t  row_stride = in_size[1] * input_channels + row_padding;
    std::vector<T> input(in_size[0] * row_stride);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = TestValue<T>(static_cast<int64_t>(i));
    }
    const int64_t  output_count = o_size[0] * o_size[1] * kh * kw * group_channels;
    std::vector<T> expected(output_count);
    std::vector<T> actual(output_count);
    T *            input_base = input.data() + channel_offset;

    spert::Stream stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::scalar::spe_im2col_2d_nc_common<T>(input_base, expected.data(), in_size, { row_stride, input_channels },
                                               o_start, o_size, kh, kw, sh, sw, dh, dw, pad_t, pad_l, group_channels,
                                               input_channels, &pad_value);
    });
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::rvv::spe_im2col_2d_nc_common<T>(input_base, actual.data(), in_size, { row_stride, input_channels }, o_start,
                                            o_size, kh, kw, sh, sw, dh, dw, pad_t, pad_l, group_channels,
                                            input_channels, &pad_value);
    });
    ExpectExact(expected, actual);
}

TEST(SpePackPadTest, Mmt4dWeightUsesExplicitPadForKTail) {
    std::vector<float> weight(32 * 3);
    for (size_t i = 0; i < weight.size(); ++i) {
        weight[i] = static_cast<float>(i + 1);
    }
    std::vector<float> packed(32 * 8, 0.0f);
    float              pad = 7.0f;
    mlir::speir::spekernel_ext::scalar::spe_conv2d_mmt4d_pack_weight<Panel<float, 32, 8, true>>(
        weight.data(), Panel<float, 32, 8, true>(packed.data()), 3, 1, 1, 32, /*group=*/1, 0, 1, &pad);
    for (int ni = 0; ni < 32; ++ni) {
        for (int ki = 0; ki < 8; ++ki) {
            const float expected = ki < 3 ? weight[ni * 3 + ki] : pad;
            EXPECT_EQ(packed[ki * 32 + ni], expected) << "ni=" << ni << " ki=" << ki;
        }
    }
}

TEST(SpePackPadTest, ExpandedMmt4dWeightZeroExtendsChannelsAndWidth) {
    // OIHW [32,3,1,3] with ic_expand=4 / kw_expand=4, packed at the library's
    // registered nb=32 / kb=16 blocking for wide targets.
    // The packed K axis must be the one the fused im2col emits -- kh, then
    // window column, then channel with the CHANNEL INNERMOST (spe_im2col_pack_2d
    // reads the input row as `input_w_data[wb_ic_i * kb + kbi]`, one element per
    // channel step). Each output channel carries the same w[c][x] map, so rows
    // differ only by ni.
    //
    // The lanes the expansion adds are ZERO for every `pad`: they are absent
    // reduction terms, not padding, so a non-zero fill value must not leak a
    // spurious product into the accumulator. The pad argument only covers the
    // k/m tails, which this fully-covered domain does not contain.
    std::vector<int8_t> weight(32 * 3 * 1 * 3);
    for (int64_t oc = 0; oc < 32; ++oc) {
        for (int64_t c = 0; c < 3; ++c) {
            for (int64_t x = 0; x < 3; ++x) {
                weight[static_cast<size_t>((oc * 3 + c) * 3 + x)] = static_cast<int8_t>(c * 3 + x + 1);
            }
        }
    }
    const int8_t expected[16] = { 1, 4, 7, 0, 2, 5, 8, 0, 3, 6, 9, 0, 0, 0, 0, 0 };
    for (const int8_t fill : { int8_t{ 0 }, int8_t{ -7 } }) {
        // The kernel takes a mutable `void* pad`; keep a named local so the
        // argument is a non-const object on every toolchain.
        int8_t              pad = fill;
        std::vector<int8_t> packed(32 * 16, 99);
        mlir::speir::spekernel_ext::scalar::spe_conv2d_expand_mmt4d_pack_weight<Panel<int8_t, 32, 16>>(
            weight.data(), Panel<int8_t, 32, 16>(packed.data()), 3, 4, 1, 3, 4, 32, 0, 1, &pad);
        for (int64_t ni = 0; ni < 32; ++ni) {
            for (int64_t ki = 0; ki < 16; ++ki) {
                EXPECT_EQ(packed[static_cast<size_t>(ni * 16 + ki)], expected[ki])
                    << "pad=" << static_cast<int>(pad) << " ni=" << ni << " ki=" << ki;
            }
        }
    }
}

TEST(SpePackPadTest, DirectWeightUsesExplicitPadForOcAndIcTails) {
    std::vector<_spe_fp16_> weight{ static_cast<_spe_fp16_>(1.0f), static_cast<_spe_fp16_>(2.0f),
                                    static_cast<_spe_fp16_>(3.0f), static_cast<_spe_fp16_>(4.0f),
                                    static_cast<_spe_fp16_>(5.0f), static_cast<_spe_fp16_>(6.0f),
                                    static_cast<_spe_fp16_>(7.0f), static_cast<_spe_fp16_>(8.0f),
                                    static_cast<_spe_fp16_>(9.0f) };
    std::vector<_spe_fp16_> packed(32 * 8, static_cast<_spe_fp16_>(0.0f));
    _spe_fp16_              pad = static_cast<_spe_fp16_>(-3.0f);
    mlir::speir::spekernel_ext::scalar::spe_direct_conv2d_pack_weight<Panel<_spe_fp16_, 32, 8>>(
        weight.data(), Panel<_spe_fp16_, 32, 8>(packed.data()), 3, 3, 1, 1, /*group=*/1, 0, 1, &pad);
    for (int nbi = 0; nbi < 32; ++nbi) {
        for (int kbi = 0; kbi < 8; ++kbi) {
            const _spe_fp16_ expected = nbi < 3 && kbi < 3 ? weight[nbi * 3 + kbi] : pad;
            EXPECT_EQ(packed[nbi * 8 + kbi], expected) << "nbi=" << nbi << " kbi=" << kbi;
        }
    }
}

TEST(SpePackPadTest, DirectFeatureUsesExplicitPadForSpatialAndChannelTails) {
    std::vector<_spe_fp16_> input{ static_cast<_spe_fp16_>(1.0f), static_cast<_spe_fp16_>(2.0f),
                                   static_cast<_spe_fp16_>(3.0f) };
    std::vector<_spe_fp16_> packed(3 * 16 * 8, static_cast<_spe_fp16_>(0.0f));
    _spe_fp16_              pad = static_cast<_spe_fp16_>(5.0f);
    sk::scalar::spe_direct_conv2d_pack<Panel<_spe_fp16_, 16, 8>>(input.data(), Panel<_spe_fp16_, 16, 8>(packed.data()),
                                                                 { 1, 1 }, { 3, 3 }, { 0, 0 }, { 3, 1, 1 }, 1, 1, 3,
                                                                 &pad);
    for (int khi = 0; khi < 3; ++khi) {
        for (int mi = 0; mi < 16; ++mi) {
            for (int ki = 0; ki < 8; ++ki) {
                const _spe_fp16_ expected = khi == 1 && mi == 1 && ki < 3 ? input[ki] : pad;
                EXPECT_EQ(packed[(khi * 16 + mi) * 8 + ki], expected) << "khi=" << khi << " mi=" << mi << " ki=" << ki;
            }
        }
    }
}

TEST(SpePackPadTest, DirectFeatureUsesPackForInteriorAndRightTail) {
    constexpr int64_t iw        = 20;
    constexpr int64_t ic        = 3;
    constexpr int64_t iw_stride = 5;
    constexpr int64_t ih_stride = iw * iw_stride + 7;

    std::vector<_spe_fp16_> input(ih_stride, static_cast<_spe_fp16_>(-99.0f));
    for (int64_t wi = 0; wi < iw; ++wi) {
        for (int64_t ci = 0; ci < ic; ++ci) {
            input[wi * iw_stride + ci] = static_cast<_spe_fp16_>(wi * 10 + ci + 1);
        }
    }

    std::vector<_spe_fp16_> packed(2 * 16 * 8, static_cast<_spe_fp16_>(-1.0f));
    sk::scalar::spe_direct_conv2d_pack<Panel<_spe_fp16_, 16, 8>>(input.data(), Panel<_spe_fp16_, 16, 8>(packed.data()),
                                                                 { 1, iw }, { ih_stride, iw_stride }, { 0, 2 },
                                                                 { 1, 2, 1 }, 0, 0, ic, nullptr);

    for (int64_t mci = 0; mci < 2; ++mci) {
        for (int64_t mi = 0; mi < 16; ++mi) {
            const int64_t wi = 2 + mci * 16 + mi;
            for (int64_t ki = 0; ki < 8; ++ki) {
                const _spe_fp16_ expected =
                    wi < iw && ki < ic ? input[wi * iw_stride + ki] : static_cast<_spe_fp16_>(0.0f);
                EXPECT_EQ(packed[(mci * 16 + mi) * 8 + ki], expected) << "mci=" << mci << " mi=" << mi << " ki=" << ki;
            }
        }
    }
}

template <typename T, int64_t mb, int64_t kb, typename Pack>
void CheckDirectFeatureOnWorker(spert::Stream & stream, Pack pack, std::initializer_list<int64_t> channels) {
    constexpr int64_t ih = 2, iw = 23, kh = 4, mc = 2;

    struct Window {
        int64_t start_w, pixel_gap, extra_kc;
    };

    // The first two starts require a whole leading M panel. The last leaves
    // one readable pixel followed by complete padding across the physical tail.
    constexpr Window windows[] = {
        { -mb - 2, 3, 1 },
        { -mb,     0, 0 },
        { -3,      0, 0 },
        { -1,      0, 0 },
        { 0,       0, 0 },
        { 2,       3, 0 },
        { iw - 1,  0, 1 }
    };
    for (int64_t ic : channels) {
        for (const auto & window : windows) {
            const int64_t  kc      = (ic + kb - 1) / kb + window.extra_kc;
            const int64_t  w_pitch = ic + window.pixel_gap, h_pitch = iw * w_pitch + 7;
            std::vector<T> input((ih - 1) * h_pitch + (iw - 1) * w_pitch + ic);
            for (size_t i = 0; i < input.size(); ++i) {
                input[i] = TestValue<T>(i);
            }
            for (bool explicit_pad : { false, true }) {
                SCOPED_TRACE(::testing::Message() << "mb=" << mb << " kb=" << kb << " ic=" << ic
                                                  << " start_w=" << window.start_w << " explicit_pad=" << explicit_pad);
                T              pad     = static_cast<T>(-17.5f);
                T *            pad_ptr = explicit_pad ? &pad : nullptr;
                std::vector<T> expected(kh * mc * kc * mb * kb, explicit_pad ? pad : T{ 0 });
                for (int64_t h = 0; h < ih; ++h) {
                    for (int64_t w = 0; w < iw; ++w) {
                        const int64_t x = w - window.start_w;
                        if (x < 0 || x >= mc * mb) {
                            continue;
                        }
                        for (int64_t c = 0; c < ic; ++c) {
                            const int64_t tile                           = ((h + 1) * mc + x / mb) * kc + c / kb;
                            expected[(tile * mb + x % mb) * kb + c % kb] = input[h * h_pitch + w * w_pitch + c];
                        }
                    }
                }
                std::vector<T> actual(expected.size(), static_cast<T>(119.0f));
                sk::scalar::spe_direct_conv2d_pack<Panel<T, mb, kb>>(
                    input.data(), Panel<T, mb, kb>(actual.data()), { ih, iw }, { h_pitch, w_pitch },
                    { 0, window.start_w }, { kh, mc, kc }, 1, 0, ic, pad_ptr);
                ASSERT_EQ(actual, expected);
                std::fill(actual.begin(), actual.end(), static_cast<T>(119.0f));
                LaunchAndSync(stream, [&](spert::Context *) {
                    pack(input.data(), Panel<T, mb, kb>(actual.data()), { ih, iw }, { h_pitch, w_pitch },
                         { 0, window.start_w }, { kh, mc, kc }, 1, 0, ic, pad_ptr);
                });
                ASSERT_EQ(actual, expected);
            }
        }
    }
}

TEST(SpePackPadTest, RvvInt8DirectFeatureMatchesScalarOnWorker) {
    auto backend = spert::default_backend();
    if (spert::backend_info(backend).vlen == 128) {
        backend = spert::backend("spacemit-k3-x100");
    }
    spert::Stream stream{ backend, 1 };
    size_t        vlenb = 0;
    LaunchAndSync(stream, [&](spert::Context *) { vlenb = __riscv_vlenb(); });
    ASSERT_EQ(vlenb, 32u);
    CheckDirectFeatureOnWorker<int8_t, 8, 8>(stream, sk::rvv::spe_direct_conv2d_pack<Panel<int8_t, 8, 8>>, { 11, 32 });
    CheckDirectFeatureOnWorker<int8_t, 16, 16>(stream, sk::rvv::spe_direct_conv2d_pack<Panel<int8_t, 16, 16>>,
                                               { 17, 64 });
}

#if defined(SPACEMIT_SPEKERNEL_TEST_IME2)
bool HasRuntimeIme2Vlen128() {
    const auto       backend = spert::backend_info(spert::default_backend());
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, static_cast<SpineCoreArchID>(backend.core_arch_id));
    return backend.vlen == 128 && arch.fields.core_ext_info.fields.ime >= 2;
}

// Exercise the wide packer's spatial and channel tails with a single padding element.
TEST(SpePackPadTest, Ime2DirectFeatureWideChannelPaddingMatchesScalarOnWorker) {
    if (!HasRuntimeIme2Vlen128()) {
        GTEST_SKIP() << "Requires runtime IME2 and VLEN=128";
    }
    spert::Stream stream{ 1 };
    CheckDirectFeatureOnWorker<_spe_fp16_, 16, 8>(stream, sk::ime2::spe_direct_conv2d_pack<Panel<_spe_fp16_, 16, 8>>,
                                                  { 64, 72, 128 });
}

TEST(SpePackPadTest, Ime2Int8DirectFeatureM16K16MatchesScalarOnWorker) {
    if (!HasRuntimeIme2Vlen128()) {
        GTEST_SKIP() << "Requires runtime IME2 and VLEN=128";
    }
    spert::Stream stream{ 1 };
    CheckDirectFeatureOnWorker<int8_t, 16, 16>(stream, sk::ime2::spe_direct_conv2d_pack<Panel<int8_t, 16, 16>>,
                                               { 3, 16, 17, 64, 72, 128 });
}

// Compact rows may be read across a row boundary only by invalid output
// lanes. An initialized extra row protects the final load; PROT_NONE after
// that allocation catches any underestimated physical read footprint.
TEST(SpePackPadTest, Ime2CompactDirectRowsKeepValidOutputsIndependentOfGuard_Full) {
    if (!HasRuntimeIme2Vlen128()) {
        GTEST_SKIP() << "Requires runtime IME2 and VLEN=128";
    }
    spert::Stream stream{ 1 };
    const size_t  page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    for (const int64_t stride : { 1, 2 }) {
        for (const int64_t width : { 1, 7, 14 }) {
            if (width > 16 / stride || (width - 1) * stride + 3 > 16) {
                continue;
            }
            for (const int64_t ic : { 8, 16, 24, 64 }) {
                SCOPED_TRACE(::testing::Message() << "stride=" << stride << " width=" << width << " ic=" << ic);
                constexpr int64_t oh = 3, oc = 32;
                const int64_t     ih = oh * stride, iw = width * stride, kc = ic / 8;
                const int64_t     logical_rows = 3 + (oh - 1) * stride;
                const int64_t     row_elements = kc * 16 * 8;
                const size_t      pack_bytes   = (logical_rows + 1) * row_elements * sizeof(_spe_fp16_);
                const size_t      mapped_bytes = ((pack_bytes + page - 1) / page + 1) * page;
                void *            mapping =
                    mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                ASSERT_NE(mapping, MAP_FAILED);
                ASSERT_EQ(mprotect(static_cast<char *>(mapping) + mapped_bytes - page, page, PROT_NONE), 0);
                auto * packed =
                    reinterpret_cast<_spe_fp16_ *>(static_cast<char *>(mapping) + mapped_bytes - page - pack_bytes);
                std::vector<_spe_fp16_> input(ih * iw * ic), weights(oc * ic * 3 * 3);
                for (size_t i = 0; i < input.size(); ++i) {
                    input[i] = TestValue<_spe_fp16_>(i);
                }
                for (size_t i = 0; i < weights.size(); ++i) {
                    weights[i] = TestValue<_spe_fp16_>(i + 7);
                }
                std::vector<_spe_fp16_> packed_weights(kc * 3 * 3 * 32 * 8);
                mlir::speir::spekernel_ext::scalar::spe_direct_conv2d_pack_weight<Panel<_spe_fp16_, 32, 8>>(
                    weights.data(), Panel<_spe_fp16_, 32, 8>(packed_weights.data()), oc, ic, 3, 3, /*group=*/1, 0, 1,
                    nullptr);
                sk::scalar::spe_direct_conv2d_pack<Panel<_spe_fp16_, 16, 8>>(
                    input.data(), Panel<_spe_fp16_, 16, 8>(packed), { ih, iw }, { iw * ic, ic }, { 0, 0 },
                    { logical_rows + 1, 1, kc }, 1, 1, ic, nullptr);
                std::vector<_spe_fp16_>          expected(oh * width * oc), actual(expected.size());
                sk::spe_epilogue_params_t<float> epi{};
                epi.parameters.MinMaxClip.f_min_value = -65504.0f;
                epi.parameters.MinMaxClip.f_max_value = 65504.0f;
                const std::array<int64_t, 4> as{ 0, row_elements * 2, row_elements * 2, 16 * 8 * 2 };
                const std::array<int64_t, 4> bs{ kc * 3 * 3 * 32 * 8 * 2, 3 * 3 * 32 * 8 * 2, 3 * 32 * 8 * 2,
                                                 32 * 8 * 2 };
                const std::array<int64_t, 3> os{ oh * width * oc * 2, width * oc * 2, oc * 2 };
                // Instantiate each supported stride at compile time while
                // sharing the exact input/weight/output layouts.
                const auto                   run = [&](auto stride_tag, bool reference) {
                    constexpr int s = decltype(stride_tag)::value;
                    if (reference) {
                        sk::scalar::spe_direct_conv2d_v2<Panel<const _spe_fp16_, 16, 8>, Panel<const _spe_fp16_, 32, 8>,
                                                                           Panel<_spe_fp16_, 1, 1>, 1, 3, 3, s, s, 1, 1,
                                                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                            Panel<const _spe_fp16_, 16, 8>(packed), as,
                            Panel<const _spe_fp16_, 32, 8>(packed_weights.data()), bs,
                            Panel<_spe_fp16_, 1, 1>(expected.data()), os, 1, oh, width, oc, ic, 0, 0, &epi);
                    } else {
                        LaunchAndSync(stream, [&](spert::Context *) {
                            sk::ime2::spe_direct_conv2d_v2<Panel<const _spe_fp16_, 16, 8>,
                                                                             Panel<const _spe_fp16_, 32, 8>, Panel<_spe_fp16_, 1, 1>, 1,
                                                                             3, 3, s, s, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
                                Panel<const _spe_fp16_, 16, 8>(packed), as,
                                Panel<const _spe_fp16_, 32, 8>(packed_weights.data()), bs,
                                Panel<_spe_fp16_, 1, 1>(actual.data()), os, 1, oh, width, oc, ic, 0, 0, &epi);
                        });
                    }
                };
                for (const float guard : { -13.0f, std::numeric_limits<float>::quiet_NaN() }) {
                    std::fill(packed + logical_rows * row_elements, packed + (logical_rows + 1) * row_elements,
                              static_cast<_spe_fp16_>(guard));
                    if (stride == 1) {
                        run(std::integral_constant<int, 1>{}, true);
                        run(std::integral_constant<int, 1>{}, false);
                    } else {
                        run(std::integral_constant<int, 2>{}, true);
                        run(std::integral_constant<int, 2>{}, false);
                    }
                    for (size_t i = 0; i < actual.size(); ++i) {
                        EXPECT_NEAR(static_cast<float>(expected[i]), static_cast<float>(actual[i]), 0.05f)
                            << "output=" << i;
                    }
                }
                ASSERT_EQ(munmap(mapping, mapped_bytes), 0);
            }
        }
    }
}

TEST(SpePackPadTest, Ime2DirectFeatureUsesPackSlideAndPack) {
    if (!HasRuntimeIme2Vlen128()) {
        GTEST_SKIP() << "Requires runtime IME2 and VLEN=128";
    }
    std::vector<_spe_fp16_> input(1 * 20 * 3, static_cast<_spe_fp16_>(0.0f));
    for (int64_t wi = 0; wi < 20; ++wi) {
        for (int64_t ci = 0; ci < 3; ++ci) {
            input[wi * 3 + ci] = static_cast<_spe_fp16_>(wi * 10 + ci + 1);
        }
    }

    std::vector<_spe_fp16_> packed(2 * 16 * 8, static_cast<_spe_fp16_>(-1.0f));
    _spe_fp16_              pad = static_cast<_spe_fp16_>(7.0f);
    spert::Stream           stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::ime2::spe_direct_conv2d_pack<Panel<_spe_fp16_, 16, 8>>(input.data(),
                                                                   Panel<_spe_fp16_, 16, 8>(packed.data()), { 1, 20 },
                                                                   { 60, 3 }, { 0, -2 }, { 1, 2, 1 }, 0, 0, 3, &pad);
    });

    for (int64_t mci = 0; mci < 2; ++mci) {
        for (int64_t mi = 0; mi < 16; ++mi) {
            const int64_t wi = -2 + mci * 16 + mi;
            for (int64_t ki = 0; ki < 8; ++ki) {
                const _spe_fp16_ expected = wi >= 0 && wi < 20 && ki < 3 ? input[wi * 3 + ki] : pad;
                EXPECT_EQ(packed[(mci * 16 + mi) * 8 + ki], expected) << "mci=" << mci << " mi=" << mi << " ki=" << ki;
            }
        }
    }
}

TEST(SpePackPadTest, Ime2DirectFeatureUsesPackForInteriorAndRightTail) {
    if (!HasRuntimeIme2Vlen128()) {
        GTEST_SKIP() << "Requires runtime IME2 and VLEN=128";
    }
    constexpr int64_t       iw = 20;
    constexpr int64_t       ic = 3;
    std::vector<_spe_fp16_> input(iw * ic, static_cast<_spe_fp16_>(0.0f));
    for (int64_t wi = 0; wi < iw; ++wi) {
        for (int64_t ci = 0; ci < ic; ++ci) {
            input[wi * ic + ci] = static_cast<_spe_fp16_>(wi * 10 + ci + 1);
        }
    }

    std::vector<_spe_fp16_> packed(2 * 16 * 8, static_cast<_spe_fp16_>(-1.0f));
    spert::Stream           stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::ime2::spe_direct_conv2d_pack<Panel<_spe_fp16_, 16, 8>>(
            input.data(), Panel<_spe_fp16_, 16, 8>(packed.data()), { 1, iw }, { iw * ic, ic }, { 0, 2 }, { 1, 2, 1 }, 0,
            0, ic, nullptr);
    });

    for (int64_t mci = 0; mci < 2; ++mci) {
        for (int64_t mi = 0; mi < 16; ++mi) {
            const int64_t wi = 2 + mci * 16 + mi;
            for (int64_t ki = 0; ki < 8; ++ki) {
                const _spe_fp16_ expected = wi < iw && ki < ic ? input[wi * ic + ki] : static_cast<_spe_fp16_>(0.0f);
                EXPECT_EQ(packed[(mci * 16 + mi) * 8 + ki], expected) << "mci=" << mci << " mi=" << mi << " ki=" << ki;
            }
        }
    }
}
#endif

TEST(SpePackPadTest, CommonIm2colUsesExplicitPadForBoundary) {
    std::vector<float> input{ 1.0f, 2.0f, 3.0f, 4.0f };
    std::vector<float> output(2 * 2, 0.0f);
    float              pad = 9.0f;
    sk::scalar::spe_im2col_2d_nc_common<float>(input.data(), output.data(), { 2, 2 }, { 2, 1 }, { 0, 0 }, { 1, 1 }, 2,
                                               2, 1, 1, 1, 1, 1, 1, 1, 1, &pad);
    const std::vector<float> expected{ pad, pad, pad, 1.0f };
    ExpectExact(expected, output);
}

TEST(SpePackPadTest, Im2colPreservesStridedChannelSections) {
    const auto check = [](auto zero) {
        using T = decltype(zero);
        // A two-channel split view starts halfway through a four-channel
        // allocation. Logical C equals group C, but adjacent pixels have gaps.
        std::vector<T> input(3 * 3 * 4);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<T>(i + 1);
        }
        T              pad = static_cast<T>(-3);
        std::vector<T> expected;
        for (int h = 0; h < 3; ++h) {
            for (int w = 0; w < 3; ++w) {
                for (int kh = 0; kh < 3; ++kh) {
                    for (int kw = 0; kw < 3; ++kw) {
                        for (int c = 0; c < 2; ++c) {
                            const int ih = h + kh - 1, iw = w + kw - 1;
                            expected.push_back(
                                ih < 0 || ih >= 3 || iw < 0 || iw >= 3 ? pad : input[(ih * 3 + iw) * 4 + 2 + c]);
                        }
                    }
                }
            }
        }
        std::vector<T> actual(expected.size());
        sk::scalar::spe_im2col_2d_nc<T, 3, 3, 1, 1>(input.data() + 2, actual.data(), { 3, 3 }, { 12, 4 }, { 0, 0 },
                                                    { 3, 3 }, 1, 1, 2, 2, &pad);
        ExpectExact(expected, actual);
        sk::scalar::spe_im2col_2d_nc_common<T>(input.data() + 2, actual.data(), { 3, 3 }, { 12, 4 }, { 0, 0 }, { 3, 3 },
                                               3, 3, 1, 1, 1, 1, 1, 1, 2, 2, &pad);
        ExpectExact(expected, actual);
        spert::Stream stream{ 1 };
        LaunchAndSync(stream, [&](spert::Context *) {
            sk::rvv::spe_im2col_2d_nc<T, 3, 3, 1, 1>(input.data() + 2, actual.data(), { 3, 3 }, { 12, 4 }, { 0, 0 },
                                                     { 3, 3 }, 1, 1, 2, 2, &pad);
        });
        ExpectExact(expected, actual);
    };
    check(float{});
    check(_spe_fp16_{});
    check(int8_t{});
}

TEST(SpeTileCpyNcRvvTest, F32MatchesScalarForInteriorAndChannelTail) {
    RunTileCopyCase<float>({ 5, 6 }, 37, 35, 1, 5, { 1, 1 }, { 3, 4 }, 2.0f);
}

TEST(SpeTileCpyNcRvvTest, F16MatchesScalarForPaddingAndCustomStride) {
    RunTileCopyCase<_spe_fp16_>({ 3, 4 }, 23, 19, 2, 7, { -1, 2 }, { 5, 4 }, static_cast<_spe_fp16_>(-2.0f));
}

TEST(SpeIm2col2dNcRvvTest, F32OneByOneStrideTwoMatchesScalar) {
    RunIm2colCase<float, 1, 1, 2, 2>({ 7, 8 }, 35, 35, 0, 5, { 0, 0 }, { 4, 5 }, 1, 1, 1.5f);
    RunIm2colCase<float, 1, 1, 2, 2>({ 7, 8 }, 32, 32, 0, 0, { 1, 1 }, { 2, 3 }, 0, 0);
}

TEST(SpeIm2col2dNcRvvTest, F16OneByOneStrideTwoMatchesScalarWithGroups) {
    RunIm2colCase<_spe_fp16_, 1, 1, 2, 2>({ 5, 7 }, 23, 11, 7, 9, { 0, 0 }, { 4, 5 }, 1, 1,
                                          static_cast<_spe_fp16_>(1.5f));
}

TEST(SpeIm2col2dNcRvvTest, F32ThreeByThreeStrideTwoMatchesScalarForFourOutputReuseAndBoundary) {
    RunIm2colCase<float, 3, 3, 2, 2>({ 7, 15 }, 35, 35, 0, 3, { 0, 0 }, { 4, 8 }, 1, 1);
}

TEST(SpeIm2col2dNcRvvTest, F16ThreeByThreeStrideTwoMatchesScalarWithGroups) {
    RunIm2colCase<_spe_fp16_, 3, 3, 2, 2>({ 6, 15 }, 23, 9, 5, 11, { 1, 0 }, { 3, 7 }, 1, 1);
}

TEST(SpeIm2col2dNcRvvTest, F32ThreeByThreeStrideOneMatchesScalarForSevenOutputReuseAndBoundary) {
    RunIm2colCase<float, 3, 3, 1, 1>({ 7, 12 }, 37, 37, 0, 5, { 0, 0 }, { 7, 12 }, 1, 1);
}

TEST(SpeIm2col2dNcRvvTest, F16ThreeByThreeStrideOneMatchesScalarWithGroupsAndCustomStride) {
    RunIm2colCase<_spe_fp16_, 3, 3, 1, 1>({ 7, 12 }, 23, 9, 5, 11, { 1, 1 }, { 5, 9 }, 1, 1);
}

TEST(SpeIm2col2dNcRvvTest, F32SevenBySevenStrideTwoMatchesScalarForInteriorReuseAndBoundary) {
    RunIm2colCase<float, 7, 7, 2, 2>({ 17, 23 }, 35, 35, 0, 3, { 0, 0 }, { 6, 10 }, 3, 3);
}

TEST(SpeIm2col2dNcRvvTest, F16SevenBySevenStrideTwoMatchesScalarWithGroupsAndTail) {
    RunIm2colCase<_spe_fp16_, 7, 7, 2, 2>({ 15, 21 }, 37, 19, 7, 5, { 1, 1 }, { 5, 8 }, 2, 3);
}

TEST(SpeIm2col2dNcRvvTest, NewRequestedGeometriesMatchScalar) {
    RunIm2colCase<float, 1, 7, 1, 1>({ 9, 15 }, 35, 17, 3, 5, { 0, 0 }, { 5, 9 }, 1, 2);
    RunIm2colCase<_spe_fp16_, 1, 7, 1, 1>({ 9, 15 }, 37, 19, 5, 7, { 1, 1 }, { 4, 8 }, 2, 1);
    RunIm2colCase<float, 7, 1, 1, 1>({ 15, 9 }, 35, 17, 3, 5, { 0, 0 }, { 9, 5 }, 2, 1);
    RunIm2colCase<_spe_fp16_, 7, 1, 1, 1>({ 15, 9 }, 37, 19, 5, 7, { 1, 1 }, { 8, 4 }, 1, 2);
    RunIm2colCase<float, 1, 3, 1, 1>({ 7, 13 }, 35, 17, 3, 5, { 0, 0 }, { 5, 9 }, 1, 2);
    RunIm2colCase<_spe_fp16_, 1, 3, 1, 1>({ 7, 13 }, 37, 19, 5, 7, { 1, 1 }, { 4, 8 }, 2, 1);
    RunIm2colCase<float, 3, 1, 1, 1>({ 13, 7 }, 35, 17, 3, 5, { 0, 0 }, { 9, 5 }, 2, 1);
    RunIm2colCase<_spe_fp16_, 3, 1, 1, 1>({ 13, 7 }, 37, 19, 5, 7, { 1, 1 }, { 8, 4 }, 1, 2);
    RunIm2colCase<float, 5, 5, 2, 2>({ 13, 15 }, 35, 17, 3, 5, { 0, 0 }, { 5, 6 }, 2, 2);
    RunIm2colCase<_spe_fp16_, 5, 5, 2, 2>({ 13, 15 }, 37, 19, 5, 7, { 1, 1 }, { 4, 5 }, 1, 3);
    RunIm2colCase<float, 5, 5, 1, 1>({ 11, 13 }, 35, 17, 3, 5, { 0, 0 }, { 5, 7 }, 2, 1);
    RunIm2colCase<_spe_fp16_, 5, 5, 1, 1>({ 11, 13 }, 37, 19, 5, 7, { 1, 1 }, { 4, 6 }, 1, 2);
}

TEST(SpeIm2col2dNcRvvTest, Int8K1x1S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 1, 1, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 1, 1, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K1x1S2x2InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 1, 1, 2, 2>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 1, 1, 2, 2>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K3x3S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 3, 3, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 3, 3, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K3x3S2x2InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 3, 3, 2, 2>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 3, 3, 2, 2>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K5x5S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 5, 5, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 5, 5, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K5x5S2x2InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 5, 5, 2, 2>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 5, 5, 2, 2>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K7x7S2x2InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 7, 7, 2, 2>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 7, 7, 2, 2>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K1x3S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 1, 3, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 1, 3, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K3x1S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 3, 1, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 3, 1, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K1x7S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 1, 7, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 1, 7, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8K7x1S1x1InteriorBoundaryAndGroups) {
    RunIm2colCase<int8_t, 7, 1, 1, 1>({ 17, 23 }, 129, 129, 0, 5, { 0, 0 }, { 9, 12 }, 3, 3, -17);
    RunIm2colCase<int8_t, 7, 1, 1, 1>({ 17, 23 }, 43, 19, 7, 9, { 1, 1 }, { 8, 11 }, 2, 3, 23);
}

TEST(SpeIm2col2dNcRvvTest, Int8VerticalPaddingSpansMultipleVectors) {
    // One more channel than e8,m8 VLMAX on K3. Exercise both padded edges and an unpaired last row.
    RunIm2colCase<int8_t, 7, 1, 1, 1>({ 9, 2 }, 1025, 1025, 0, 0, { 0, 0 }, { 9, 2 }, 3, 0, -113);
}

// The common ABI is the lowering fallback for dilated convolutions and for
// geometries the fixed-template inventory does not export. These cases pin the
// rvv body to the scalar reference over the whole runtime-geometry surface:
// dilation on either or both axes, strides that differ per axis, split channel
// views, vector-lane and window tails, and the implicit zero pad.
TEST(SpeIm2col2dNcCommonRvvTest, DilationGeometriesMatchScalar) {
    // Vertical dilation only: the horizontal taps stay coalesced (dw == 1).
    RunCommonIm2colCase<float>({ 9, 13 }, 37, 37, 0, 5, { 0, 0 }, { 5, 7 }, 3, 3, 1, 1, 2, 1, 1, 1, 1.5f);
    // Horizontal dilation only: one vector copy per tap.
    RunCommonIm2colCase<_spe_fp16_>({ 9, 13 }, 37, 37, 0, 5, { 1, 1 }, { 4, 6 }, 3, 3, 1, 1, 1, 2, 2, 3,
                                    static_cast<_spe_fp16_>(1.5f));
    // Both axes dilated, with a strided output tile.
    RunCommonIm2colCase<int8_t>({ 9, 13 }, 43, 43, 0, 5, { 0, 0 }, { 4, 6 }, 3, 3, 2, 2, 2, 2, 2, 2, -17);
}

TEST(SpeIm2col2dNcCommonRvvTest, UnlistedGeometriesAndAxisStridesMatchScalar) {
    // 2x2 s1 and 4x4 s3 have no fixed-geometry instance, and the common ABI is
    // the only form that can carry sh != sw at all.
    RunCommonIm2colCase<float>({ 11, 14 }, 37, 37, 0, 5, { 0, 0 }, { 6, 8 }, 2, 2, 1, 1, 1, 1, 1, 1, 2.5f);
    RunCommonIm2colCase<_spe_fp16_>({ 13, 15 }, 35, 35, 0, 3, { 1, 1 }, { 4, 5 }, 4, 4, 3, 3, 1, 1, 2, 2,
                                    static_cast<_spe_fp16_>(-1.5f));
    RunCommonIm2colCase<int8_t>({ 11, 14 }, 129, 129, 0, 5, { 0, 0 }, { 6, 8 }, 4, 4, 2, 2, 1, 1, 2, 2, 23);
    RunCommonIm2colCase<float>({ 13, 15 }, 35, 35, 0, 3, { 0, 0 }, { 5, 7 }, 3, 2, 2, 1, 1, 1, 1, 2, 1.5f);
}

TEST(SpeIm2col2dNcCommonRvvTest, StridedChannelViewsMatchScalar) {
    // group_channels below the input channel count with a physical pixel stride
    // wider than the block: adjacent window columns are NOT contiguous, so the
    // run merge must stay off and the gather follow the physical stride.
    RunCommonIm2colCase<float>({ 9, 12 }, 43, 19, 7, 9, { 0, 0 }, { 5, 7 }, 3, 3, 1, 1, 1, 1, 2, 1, 3.5f);
    RunCommonIm2colCase<_spe_fp16_>({ 9, 12 }, 43, 19, 7, 9, { 1, 1 }, { 4, 6 }, 3, 3, 1, 1, 1, 2, 1, 3,
                                    static_cast<_spe_fp16_>(2.5f));
    RunCommonIm2colCase<int8_t>({ 9, 12 }, 45, 21, 9, 11, { 0, 0 }, { 5, 7 }, 3, 3, 2, 2, 2, 2, 1, 1, -23);
}

TEST(SpeIm2col2dNcCommonRvvTest, ChannelAndWindowTailsMatchScalar) {
    // Channel blocks that are not a whole number of vector registers, and a
    // window wider than the image so every tap column of the last outputs is
    // out of range.
    RunCommonIm2colCase<float>({ 5, 3 }, 37, 37, 0, 1, { 0, 0 }, { 3, 2 }, 3, 5, 1, 1, 1, 1, 1, 1, 0.5f);
    RunCommonIm2colCase<int8_t>({ 5, 3 }, 129, 129, 0, 1, { 0, 0 }, { 3, 2 }, 5, 7, 1, 1, 1, 1, 2, 2, 31);
}

// Kernel == stride with unit dilation and no padding: the windows tile the
// input exactly, which is the geometry the rvv body specializes into a
// source-sequential walk. Multi-pixel tiles, a nonzero tile origin, channel
// tails and the K == 1 whole-plane copy go through that body; the near misses
// below (padding, overlapping strides, a tile running past the plane, a split
// channel view) must stay on the guarded path and still match.
TEST(SpeIm2col2dNcCommonRvvTest, TiledPatchGeometriesMatchScalar) {
    RunCommonIm2colCase<float>({ 8, 8 }, 3, 3, 0, 0, { 0, 0 }, { 4, 4 }, 2, 2, 2, 2, 1, 1, 0, 0);
    RunCommonIm2colCase<float>({ 8, 8 }, 8, 8, 0, 3, { 0, 0 }, { 2, 2 }, 4, 4, 4, 4, 1, 1, 0, 0);
    // Tile origin inside the plane: the production case, one tile of a bigger
    // output plane, still walks its own rows sequentially.
    RunCommonIm2colCase<_spe_fp16_>({ 12, 12 }, 3, 3, 0, 0, { 1, 1 }, { 4, 4 }, 2, 2, 2, 2, 1, 1, 0, 0);
    // Channel tail above one vector register.
    RunCommonIm2colCase<int8_t>({ 9, 9 }, 33, 33, 0, 5, { 0, 0 }, { 3, 3 }, 3, 3, 3, 3, 1, 1, 0, 0);
    // K == 1 degenerates to one contiguous whole-plane copy.
    RunCommonIm2colCase<float>({ 5, 5 }, 37, 37, 0, 3, { 0, 0 }, { 5, 5 }, 1, 1, 1, 1, 1, 1, 0, 0);

    // Near misses: a single padding element, a stride pair that no longer
    // tiles, a tile that runs past the plane, and a split channel view.
    RunCommonIm2colCase<float>({ 8, 8 }, 3, 3, 0, 0, { 0, 0 }, { 4, 4 }, 2, 2, 2, 2, 1, 1, 1, 1);
    RunCommonIm2colCase<_spe_fp16_>({ 8, 8 }, 3, 3, 0, 0, { 0, 0 }, { 4, 5 }, 2, 2, 2, 3, 1, 1, 0, 0);
    RunCommonIm2colCase<int8_t>({ 8, 8 }, 33, 19, 0, 0, { 0, 0 }, { 4, 4 }, 2, 2, 2, 2, 1, 1, 0, 0);
}

// The runtime geometry is exactly what the scalar reference and the rvv body
// could agree on while both being wrong, so pin the dilated tap arithmetic to
// an independent expectation: row = local_row * sh + khi * dh - pad_t,
// col = local_col * sw + kwi * dw - pad_l.
TEST(SpeIm2col2dNcCommonRvvTest, DilatedTapsMatchNaiveReference) {
    constexpr int64_t  ih = 5, iw = 6, ic = 3;
    constexpr int64_t  kh = 3, kw = 2, dh = 2, dw = 3, pad_t = 1, pad_l = 2;
    std::vector<float> input(ih * iw * ic);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i) + 0.5f;
    }
    float                        pad = -7.0f;
    const std::array<int64_t, 2> o_size{ 5, 6 };
    std::vector<float>           expected(o_size[0] * o_size[1] * kh * kw * ic);
    size_t                       at = 0;
    for (int64_t lh = 0; lh < o_size[0]; ++lh) {
        for (int64_t lw = 0; lw < o_size[1]; ++lw) {
            for (int64_t khi = 0; khi < kh; ++khi) {
                const int64_t row = lh + khi * dh - pad_t;
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    const int64_t col = lw + kwi * dw - pad_l;
                    for (int64_t c = 0; c < ic; ++c) {
                        expected[at++] =
                            row < 0 || row >= ih || col < 0 || col >= iw ? pad : input[(row * iw + col) * ic + c];
                    }
                }
            }
        }
    }
    std::vector<float> actual(expected.size(), 0.0f);
    spert::Stream      stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::rvv::spe_im2col_2d_nc_common<float>(input.data(), actual.data(), { ih, iw }, { iw * ic, ic }, { 0, 0 },
                                                o_size, kh, kw, 1, 1, dh, dw, pad_t, pad_l, ic, ic, &pad);
    });
    ExpectExact(expected, actual);
}

// A null pad pointer means zero fill, matching the scalar reference's default.
TEST(SpeIm2col2dNcCommonRvvTest, NullPadFillsZeroAtBoundaries) {
    std::vector<float>       input{ 1.0f, 2.0f, 3.0f, 4.0f };
    const std::vector<float> expected{ 0.0f, 0.0f, 0.0f, 1.0f };
    std::vector<float>       actual(4, -1.0f);
    spert::Stream            stream{ 1 };
    LaunchAndSync(stream, [&](spert::Context *) {
        sk::rvv::spe_im2col_2d_nc_common<float>(input.data(), actual.data(), { 2, 2 }, { 2, 1 }, { 0, 0 }, { 1, 1 }, 2,
                                                2, 1, 1, 1, 1, 1, 1, 1, 1, nullptr);
    });
    ExpectExact(expected, actual);
}

}  // namespace
