// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spe_kernel_cxx.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>

namespace {
namespace sk                       = mlir::speir::spekernel;
using Coord                        = sk::spe_resize_op_coordinate_mode;
using Nearest                      = sk::spe_resize2d_nearest_mode;
template <size_t Rank> using Shape = std::array<int64_t, Rank>;
template <size_t Rank>
using Function = void (*)(void *,
                          void *,
                          int64_t,
                          Shape<Rank>,
                          Shape<Rank>,
                          Shape<Rank>,
                          Shape<Rank>,
                          Shape<Rank>,
                          Shape<Rank>,
                          Shape<Rank>,
                          Shape<Rank>);

template <size_t Rank, typename T, Coord coordinate, Nearest nearest, bool Linear>
std::vector<Function<Rank>> Implementations() {
    std::vector<Function<Rank>> result;
    if constexpr (Rank == 1) {
        if constexpr (Linear) {
            result.push_back(sk::scalar::spe_resize1d_linear_nc<T, 32, coordinate>);
        } else {
            result.push_back(sk::scalar::spe_resize1d_nearest_nc<T, 32, coordinate, nearest>);
        }
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
        if constexpr (Linear) {
            if constexpr (!std::is_same_v<T, int8_t>) {
                result.push_back(sk::rvv::spe_resize1d_linear_nc<T, 32, coordinate>);
            }
        } else {
            result.push_back(sk::rvv::spe_resize1d_nearest_nc<T, 32, coordinate, nearest>);
        }
#endif
    }
    if constexpr (Rank == 3) {
        if constexpr (Linear) {
            result.push_back(sk::scalar::spe_resize3d_linear_nc<T, 32, coordinate>);
        } else {
            result.push_back(sk::scalar::spe_resize3d_nearest_nc<T, 32, coordinate, nearest>);
        }
#ifdef SPACEMIT_SPEKERNEL_TEST_RVV
        if constexpr (Linear) {
            if constexpr (!std::is_same_v<T, int8_t>) {
                result.push_back(sk::rvv::spe_resize3d_linear_nc<T, 32, coordinate>);
            }
        } else {
            result.push_back(sk::rvv::spe_resize3d_nearest_nc<T, 32, coordinate, nearest>);
        }
#endif
    }
    return result;
}

// Independent double-precision ONNX interpolation oracle. Gaps and guards
// expose element/byte pitch confusion, tail stores and incorrect view origins.
template <size_t Rank, typename T, Coord coordinate, Nearest nearest, bool Linear>
void Check(bool cropped, int64_t channels) {
    Shape<Rank> full{}, output{}, view{}, origin{}, start{}, size{}, in_stride{}, out_stride{};
    int64_t     in_elements = channels + 5, out_elements = channels + 7, count = 1;
    for (size_t rev = 0; rev < Rank; ++rev) {
        const auto axis  = Rank - 1 - rev;
        full[axis]       = 5 + axis;
        output[axis]     = full[axis] * 2;
        view[axis]       = cropped ? 3 : full[axis];
        origin[axis]     = cropped ? 1 : 0;
        start[axis]      = cropped ? 3 : 0;
        size[axis]       = cropped ? 2 : output[axis];
        in_stride[axis]  = in_elements;
        out_stride[axis] = out_elements;
        in_elements *= view[axis] + 1;
        out_elements *= size[axis] + 1;
        count *= size[axis];
    }
    constexpr int64_t guard    = 17;
    const T           sentinel = T(-101);
    std::vector<T>    input(in_elements + guard * 2, sentinel);
    int64_t           input_pixels = 1;
    for (const auto extent : view) {
        input_pixels *= extent;
    }
    for (int64_t pixel = 0; pixel < input_pixels; ++pixel) {
        auto    left   = pixel;
        int64_t offset = guard, global = 0, multiplier = 1;
        for (size_t rev = 0; rev < Rank; ++rev) {
            const auto axis = Rank - 1 - rev;
            const auto at   = left % view[axis];
            left /= view[axis];
            offset += at * in_stride[axis];
            global += (at + origin[axis]) * multiplier;
            multiplier *= full[axis];
        }
        for (int64_t c = 0; c < channels; ++c) {
            // Integers far from half-way round ties keep I8 checks exact across
            // valid FP32 accumulation orders; floating cases also use fractions.
            input[offset + c] = T(std::is_same_v<T, int8_t> ? (global * 7 + c * 3) % 41 - 20 :
                                                              double((global * 7 + c * 3) % 101 - 50) / 16);
        }
    }
    const auto source = input;
    for (const auto kernel : Implementations<Rank, T, coordinate, nearest, Linear>()) {
        std::vector<T> actual(out_elements + guard * 2, sentinel);
        auto           untouched = actual;
        kernel(input.data() + guard, actual.data() + guard, channels, full, output, view, origin, start, size,
               in_stride, out_stride);
        for (int64_t pixel = 0; pixel < count; ++pixel) {
            int64_t                  left = pixel, offset = guard;
            Shape<Rank>              lower{}, upper{};
            std::array<double, Rank> fraction{};
            for (size_t rev = 0; rev < Rank; ++rev) {
                const auto axis  = Rank - 1 - rev;
                const auto local = left % size[axis];
                left /= size[axis];
                offset += local * out_stride[axis];
                const auto   dst = local + start[axis];
                const double src = coordinate == Coord::COORDINATE_MODE_HALF_PIXEL ?
                                       (double(dst) + .5) * full[axis] / output[axis] - .5 :
                                       double(dst) * full[axis] / output[axis];
                auto         lo  = int64_t(std::floor(src));
                fraction[axis]   = src - lo;
                const auto clamp = [&](int64_t x) {
                    return std::clamp<int64_t>(x, 0, full[axis] - 1) - origin[axis];
                };
                lower[axis] = clamp(Linear || nearest == Nearest::NEAREST_MODE_FLOOR ? lo : lo + (fraction[axis] > .5));
                upper[axis] = clamp(lo + 1);
            }
            for (int64_t c = 0; c < channels; ++c) {
                double    expected = 0;
                const int taps     = Linear ? 1 << Rank : 1;
                for (int tap = 0; tap < taps; ++tap) {
                    int64_t at     = guard + c;
                    double  weight = 1;
                    for (size_t axis = 0; axis < Rank; ++axis) {
                        const bool high = Linear && ((tap >> (Rank - axis - 1)) & 1);
                        at += (high ? upper[axis] : lower[axis]) * in_stride[axis];
                        if constexpr (Linear) {
                            weight *= high ? fraction[axis] : 1 - fraction[axis];
                        }
                    }
                    expected += weight * double(input[at]);
                }
                if constexpr (Linear && std::is_same_v<T, int8_t>) {
                    expected = std::round(expected);
                }
                const double tolerance = std::is_same_v<T, _spe_fp16_> ? .003 : std::is_same_v<T, int8_t> ? 0 : 2e-5;
                ASSERT_NEAR(double(actual[offset + c]), double(T(expected)), tolerance) << pixel << ":" << c;
                untouched[offset + c] = actual[offset + c];
            }
        }
        EXPECT_EQ(std::memcmp(actual.data(), untouched.data(), actual.size() * sizeof(T)), 0);
        EXPECT_EQ(std::memcmp(input.data(), source.data(), input.size() * sizeof(T)), 0);
    }
}

template <size_t Rank, typename T, Coord coordinate> void CheckModes() {
    for (bool cropped : { false, true }) {
        for (int64_t channels : { 1, 17, 32 }) {
            Check<Rank, T, coordinate, Nearest::NEAREST_MODE_FLOOR, true>(cropped, channels);
            Check<Rank, T, coordinate, Nearest::NEAREST_MODE_FLOOR, false>(cropped, channels);
            Check<Rank, T, coordinate, Nearest::NEAREST_MODE_ROUND_PREFER_FLOOR, false>(cropped, channels);
        }
    }
}

template <size_t Rank, typename T> void CheckCoordinates() {
    CheckModes<Rank, T, Coord::COORDINATE_MODE_ASYMMETRIC>();
    CheckModes<Rank, T, Coord::COORDINATE_MODE_HALF_PIXEL>();
}

TEST(ResizeNdKernel, Resize1DF32PitchedViewsAndTails) {
    CheckCoordinates<1, float>();
}

TEST(ResizeNdKernel, Resize1DF16PitchedViewsAndTails) {
    CheckCoordinates<1, _spe_fp16_>();
}

TEST(ResizeNdKernel, Resize1DI8PitchedViewsAndTails) {
    CheckCoordinates<1, int8_t>();
}

TEST(ResizeNdKernel, Resize3DF32PitchedViewsAndTails) {
    CheckCoordinates<3, float>();
}

TEST(ResizeNdKernel, Resize3DF16PitchedViewsAndTails) {
    CheckCoordinates<3, _spe_fp16_>();
}

TEST(ResizeNdKernel, Resize3DI8PitchedViewsAndTails) {
    CheckCoordinates<3, int8_t>();
}
}  // namespace
