// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "spe_kernel_cxx.h"

namespace {

template <typename T> void RunContractCase() {
    constexpr int64_t kReduceSize = 3;
    constexpr int64_t kChannels   = 5;
    constexpr int64_t kRowPitch   = 7;

    // Three logical NHWC spatial rows, each with five contiguous channels.
    // Padding and byte offsets make a swapped axis/stride interpretation fail.
    std::vector<T>                                   input(1 + kReduceSize * kRowPitch, static_cast<T>(-99.0f));
    const std::array<float, kReduceSize * kChannels> logical_input{
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    };
    for (int64_t row = 0; row < kReduceSize; ++row) {
        for (int64_t channel = 0; channel < kChannels; ++channel) {
            input[1 + row * kRowPitch + channel] = static_cast<T>(logical_input[row * kChannels + channel]);
        }
    }

    const std::array<float, kChannels> expected{ 6.0f, 7.0f, 8.0f, 9.0f, 10.0f };

    const auto check = [&](auto kernel) {
        std::vector<T> output(kChannels + 2, static_cast<T>(-77.0f));
        kernel(input.data(), sizeof(T), std::array<int64_t, 2>{ kRowPitch * sizeof(T), sizeof(T) }, output.data(),
               sizeof(T), std::array<int64_t, 2>{ sizeof(T), sizeof(T) }, kChannels, kReduceSize);
        EXPECT_FLOAT_EQ(static_cast<float>(output.front()), -77.0f);
        EXPECT_FLOAT_EQ(static_cast<float>(output.back()), -77.0f);
        for (int64_t channel = 0; channel < kChannels; ++channel) {
            const float tolerance = std::is_same_v<T, float> ? 1.0e-6f : 1.0e-3f;
            EXPECT_NEAR(static_cast<float>(output[1 + channel]), expected[channel], tolerance) << "channel=" << channel;
        }
    };
    using mlir::speir::spekernel::spe_reduce_op;
    check(mlir::speir::spekernel::scalar::spe_reduce_nc<T, T, spe_reduce_op::ReduceMean>);
#if defined(SPACEMIT_SPEKERNEL_TEST_RVV)
    check(mlir::speir::spekernel::rvv::spe_reduce_nc<T, T, spe_reduce_op::ReduceMean>);
#endif
}

TEST(SpeReduceAvgNcTest, F32ReducesSpatialRowsForEachChannel) {
    RunContractCase<float>();
}

TEST(SpeReduceAvgNcTest, F16ReducesSpatialRowsWithChannelTail) {
    RunContractCase<_spe_fp16_>();
}

}  // namespace
