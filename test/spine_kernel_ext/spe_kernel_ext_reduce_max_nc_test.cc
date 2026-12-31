// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "spe_kernel_cxx.h"
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
#include "core/core.h"
#endif

namespace {

template <typename T> void CheckSpatialReduction(int64_t rows) {
    // Multiple vectors and a channel tail, padded rows, byte offsets, and
    // maxima from different spatial rows expose layout/stride confusion.
    constexpr int64_t channels = 1025, pitch = channels + 3;
    std::vector<T>    input(1 + rows * pitch, static_cast<T>(127));
    std::vector<T>    expected(channels);
    for (int64_t channel = 0; channel < channels; ++channel) {
        expected[channel] = static_cast<T>(-128 + channel % 31);
        for (int64_t row = 0; row < rows; ++row) {
            input[1 + row * pitch + channel] = row == channel % rows ? expected[channel] : static_cast<T>(-128);
        }
    }
    if constexpr (!std::is_same_v<T, int8_t>) {
        // All -inf, all NaN, and isolated NaN exercise fmax semantics after
        // splitting the spatial reduction into independent vector chains.
        for (int64_t row = 0; row < rows; ++row) {
            input[1 + row * pitch] = static_cast<T>(-std::numeric_limits<float>::infinity());
            input[2 + row * pitch] = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
            input[3 + row * pitch] = static_cast<T>(row == rows - 1 ? 3.0f : std::numeric_limits<float>::quiet_NaN());
        }
        expected[0] = input[1];
        expected[1] = input[2];
        expected[2] = static_cast<T>(3.0f);
    }
    const auto check = [&](auto kernel) {
        std::vector<T> output(channels + 2, static_cast<T>(77));
        kernel(input.data(), sizeof(T), std::array<int64_t, 2>{ pitch * sizeof(T), sizeof(T) }, output.data(),
               sizeof(T), std::array<int64_t, 2>{ sizeof(T), sizeof(T) }, channels, rows);
        EXPECT_EQ(output.front(), static_cast<T>(77));
        EXPECT_EQ(output.back(), static_cast<T>(77));
        for (int64_t channel = 0; channel < channels; ++channel) {
            if (std::isnan(static_cast<float>(expected[channel]))) {
                EXPECT_TRUE(std::isnan(static_cast<float>(output[1 + channel])));
            } else {
                EXPECT_EQ(output[1 + channel], expected[channel]) << channel;
            }
        }
    };
    using mlir::speir::spekernel::spe_reduce_op;
    check(mlir::speir::spekernel::scalar::spe_reduce_nc<T, T, spe_reduce_op::ReduceMax>);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    spert::Stream stream{ 1 };
    ASSERT_TRUE(stream.valid());
    auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context *) {
        check(mlir::speir::spekernel::rvv::spe_reduce_nc<T, T, spe_reduce_op::ReduceMax>);
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
#endif
}

TEST(SpeReduceMaxNcTest, F32PreservesSpatialRowsAndChannelTail) {
    for (int64_t rows : { 1, 2, 7, 8 }) {
        CheckSpatialReduction<float>(rows);
    }
}

TEST(SpeReduceMaxNcTest, F16PreservesSpatialRowsAndChannelTail) {
    for (int64_t rows : { 1, 2, 7, 8 }) {
        CheckSpatialReduction<_spe_fp16_>(rows);
    }
}

TEST(SpeReduceMaxNcTest, Int8ComparesNegativeCodesWithoutRequantization) {
    for (int64_t rows : { 1, 2, 7, 8 }) {
        CheckSpatialReduction<int8_t>(rows);
    }
}

}  // namespace
