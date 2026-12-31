// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"

namespace spacemit::operator_impl::detail {
class StridedIm2col {
  public:
    void Initialize(DLDataType dtype, uint64_t arch, const ConvKernelConfig & config) {
        switch (core::DTypeKey(dtype)) {
            case core::DTypeKey(core::dtype::kFloat32):
                Initialize<float>(arch, config);
                break;
            case core::DTypeKey(core::dtype::kFloat16):
                Initialize<_spe_fp16_>(arch, config);
                break;
            case core::DTypeKey(core::dtype::kInt8):
                Initialize<int8_t>(arch, config);
                break;
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported im2col dtype");
        }
    }

  private:
    template <typename T> static constexpr int DTypeId() {
        using D = cinn::backends::SpeKernelDType;
        return int(std::is_same_v<T, float> ? D::kFloat32 : std::is_same_v<T, int8_t> ? D::kInt8 : D::kFloat16);
    }

    using FixedFunction = decltype(&mlir::speir::spekernel::scalar::spe_im2col_2d_nc<float, 3, 3, 1, 1>);

    template <typename T, size_t KH, size_t KW, size_t SH, size_t SW> static FixedFunction Select(uint64_t arch) {
        namespace artifacts = cinn::backends;
        const auto ns       = artifacts::SelectSpeIm2col2dNcNs(arch, DTypeId<T>(), KH, KW, SH, SW);
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (ns.arch == artifacts::SpeKernelArch::kRvv) {
            return mlir::speir::spekernel::rvv::spe_im2col_2d_nc<T, KH, KW, SH, SW>;
        }
#endif
        SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "specialized im2col artifact unavailable");
        return mlir::speir::spekernel::scalar::spe_im2col_2d_nc<T, KH, KW, SH, SW>;
    }

    template <typename T> void Initialize(uint64_t arch, const ConvKernelConfig & config) {
        namespace artifacts = cinn::backends;
        const auto ns       = artifacts::SelectSpeIm2col2dNcCommonNs(arch, DTypeId<T>());
        common_             = mlir::speir::spekernel::scalar::spe_im2col_2d_nc_common<T>;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (ns.arch == artifacts::SpeKernelArch::kRvv) {
            common_ = mlir::speir::spekernel::rvv::spe_im2col_2d_nc_common<T>;
        } else
#endif
            SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "strided im2col artifact unavailable");
        if (config.kernel.size() != 2 || config.dilations != core::SpineDims{ 1, 1 }) {
            return;
        }
        const std::array<int64_t, 4> geometry{ config.kernel[0], config.kernel[1], config.strides[0],
                                               config.strides[1] };
        if (!artifacts::IsSpeIm2col2dNcSpecialized(DTypeId<T>(), geometry[0], geometry[1], geometry[2], geometry[3])) {
            return;
        }
#define SPINE_SELECT_IM2COL(KH, KW, SH, SW)                     \
    if (geometry == std::array<int64_t, 4>{ KH, KW, SH, SW }) { \
        fixed_ = Select<T, KH, KW, SH, SW>(arch);               \
        return;                                                 \
    }
        if constexpr (std::is_same_v<T, int8_t>) {
            SPINE_SELECT_IM2COL(1, 1, 1, 1)
        }
        SPINE_SELECT_IM2COL(1, 1, 2, 2)
        SPINE_SELECT_IM2COL(3, 3, 1, 1)
        SPINE_SELECT_IM2COL(3, 3, 2, 2)
        SPINE_SELECT_IM2COL(5, 5, 1, 1)
        SPINE_SELECT_IM2COL(5, 5, 2, 2)
        SPINE_SELECT_IM2COL(7, 7, 2, 2)
        SPINE_SELECT_IM2COL(1, 3, 1, 1)
        SPINE_SELECT_IM2COL(3, 1, 1, 1)
        SPINE_SELECT_IM2COL(1, 7, 1, 1)
        SPINE_SELECT_IM2COL(7, 1, 1, 1)
#undef SPINE_SELECT_IM2COL
    }

  public:
    void Run(void *                   source,
             const TensorLayout &     input,
             const core::SpineDims &  output,
             const ConvKernelConfig & config,
             const core::SpineDims &  paddings,
             int64_t                  group_channels,
             int64_t                  first,
             int64_t                  rows,
             void *                   destination,
             void *                   pad,
             bool                     scalar_pad) const {
        const auto rank   = config.kernel.size();
        const auto bytes  = input.element_bytes;
        const auto k      = Product(config.kernel) * group_channels;
        auto *     result = static_cast<uint8_t *>(destination);
        if (rank <= 2) {
            const bool one   = rank == 1;
            const auto width = output.back();
            for (int64_t done = 0; done < rows;) {
                const auto position = first + done;
                const auto column   = position % width;
                // A linear M range is at most a head partial row, a full-width
                // rectangle and a tail. Keep full rows together for reuse.
                const auto height   = !one && column == 0 && rows - done >= width ? (rows - done) / width : 1;
                const auto count    = std::min(rows - done, width - column);
                const std::array<int64_t, 2> size{ one ? 1 : input.shape[1], input.shape[rank] };
                const std::array<int64_t, 2> stride{ input.strides[1] / bytes, input.strides[rank] / bytes };
                const std::array<int64_t, 2> start{ one ? 0 : position / width, column }, extent{ height, count };
                auto *                       destination_row = result + done * k * bytes;
                if (fixed_) {
                    fixed_(source, destination_row, size, stride, start, extent, paddings[0], paddings[1],
                           group_channels, input.shape.back(), pad);
                } else {
                    common_(source, destination_row, size, stride, start, extent, one ? 1 : config.kernel[0],
                            config.kernel.back(), one ? 1 : config.strides[0], config.strides.back(),
                            one ? 1 : config.dilations[0], config.dilations.back(), one ? 0 : paddings[0],
                            paddings[rank - 1], group_channels, input.shape.back(), pad);
                }
                done += height * count;
            }
            return;
        }
        // Each row owns [KD,KH,KW,Cg] in that exact order. A repeated 2D
        // im2col cannot express the full-K destination row pitch.
        for (int64_t row = 0; row < rows; ++row) {
            std::array<int64_t, 3> coordinate{};
            auto                   cursor = first + row;
            for (size_t axis = rank; axis-- > 0;) {
                coordinate[axis] = cursor % output[axis];
                cursor /= output[axis];
            }
            for (int64_t tap = 0; tap < k / group_channels; ++tap) {
                auto    tap_cursor = tap;
                int64_t offset     = 0;
                bool    inside     = true;
                for (size_t axis = rank; axis-- > 0;) {
                    const auto point = coordinate[axis] * config.strides[axis] - paddings[axis] +
                                       (tap_cursor % config.kernel[axis]) * config.dilations[axis];
                    tap_cursor /= config.kernel[axis];
                    inside = inside && point >= 0 && point < input.shape[axis + 1];
                    if (point >= 0 && point < input.shape[axis + 1]) {
                        offset += point * input.strides[axis + 1];
                    }
                }
                auto * dst = result + (row * k + tap * group_channels) * bytes;
                if (!inside && scalar_pad) {
                    std::memset(dst, *static_cast<const uint8_t *>(pad), group_channels);
                } else {
                    spe_memcpy(dst, inside ? static_cast<const uint8_t *>(source) + offset : pad,
                               group_channels * bytes);
                }
            }
        }
    }

  private:
    decltype(&mlir::speir::spekernel::scalar::spe_im2col_2d_nc_common<float>) common_{ nullptr };
    FixedFunction                                                             fixed_{ nullptr };
};
}  // namespace spacemit::operator_impl::detail
