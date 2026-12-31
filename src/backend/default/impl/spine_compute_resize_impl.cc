// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "core/core.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_cxx.h"

namespace spacemit::operator_impl {
namespace sk        = mlir::speir::spekernel;
namespace artifacts = cinn::backends;

namespace {
using Coord                 = sk::spe_resize_op_coordinate_mode;
using Nearest               = sk::spe_resize2d_nearest_mode;
constexpr int64_t kChannels = 32;

template <size_t Rank> class SpineResizeDispatch final : public ComputeDispatch {
    using Shape    = std::array<int64_t, Rank>;
    using Function = void (*)(void *, void *, int64_t, Shape, Shape, Shape, Shape, Shape, Shape, Shape, Shape);

    template <typename T, Coord coordinate, Nearest nearest, bool Linear> static Function Select(uint64_t arch) {
        const int dtype = static_cast<int>(std::is_same_v<T, float>  ? artifacts::SpeKernelDType::kFloat32 :
                                           std::is_same_v<T, int8_t> ? artifacts::SpeKernelDType::kInt8 :
                                                                       artifacts::SpeKernelDType::kFloat16);
        if constexpr (Rank == 1) {
            const auto ns =
                Linear ? artifacts::SelectSpeResize1dLinearNcNs(arch, dtype, kChannels, int(coordinate)) :
                         artifacts::SelectSpeResize1dNearestNcNs(arch, dtype, kChannels, int(coordinate), int(nearest));
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
            if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                if constexpr (Linear) {
                    if constexpr (!std::is_same_v<T, int8_t>) {
                        return &sk::rvv::spe_resize1d_linear_nc<T, kChannels, coordinate>;
                    }
                } else {
                    return &sk::rvv::spe_resize1d_nearest_nc<T, kChannels, coordinate, nearest>;
                }
            }
#endif
            SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "Resize kernel artifact is unavailable");
            if constexpr (Linear) {
                return &sk::scalar::spe_resize1d_linear_nc<T, kChannels, coordinate>;
            } else {
                return &sk::scalar::spe_resize1d_nearest_nc<T, kChannels, coordinate, nearest>;
            }
        }
        if constexpr (Rank == 2) {
            const auto ns =
                Linear ? artifacts::SelectSpeResize2dLinearNcNs(arch, dtype, kChannels, int(coordinate)) :
                         artifacts::SelectSpeResize2dNearestNcNs(arch, dtype, kChannels, int(coordinate), int(nearest));
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
            if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                if constexpr (Linear) {
                    if constexpr (!std::is_same_v<T, int8_t>) {
                        return &sk::rvv::spe_resize2d_linear_nc<T, kChannels, coordinate>;
                    }
                } else {
                    return &sk::rvv::spe_resize2d_nearest_nc<T, kChannels, coordinate, nearest>;
                }
            }
#endif
            SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "Resize kernel artifact is unavailable");
            if constexpr (Linear) {
                return &sk::scalar::spe_resize2d_linear_nc<T, kChannels, coordinate>;
            } else {
                return &sk::scalar::spe_resize2d_nearest_nc<T, kChannels, coordinate, nearest>;
            }
        }
        if constexpr (Rank == 3) {
            const auto ns =
                Linear ? artifacts::SelectSpeResize3dLinearNcNs(arch, dtype, kChannels, int(coordinate)) :
                         artifacts::SelectSpeResize3dNearestNcNs(arch, dtype, kChannels, int(coordinate), int(nearest));
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
            if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                if constexpr (Linear) {
                    if constexpr (!std::is_same_v<T, int8_t>) {
                        return &sk::rvv::spe_resize3d_linear_nc<T, kChannels, coordinate>;
                    }
                } else {
                    return &sk::rvv::spe_resize3d_nearest_nc<T, kChannels, coordinate, nearest>;
                }
            }
#endif
            SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "Resize kernel artifact is unavailable");
            if constexpr (Linear) {
                return &sk::scalar::spe_resize3d_linear_nc<T, kChannels, coordinate>;
            } else {
                return &sk::scalar::spe_resize3d_nearest_nc<T, kChannels, coordinate, nearest>;
            }
        }
    }

    template <typename T, Coord coordinate> static Function SelectMode(uint64_t arch, bool linear, bool floor) {
        if (linear) {
            return Select<T, coordinate, Nearest::NEAREST_MODE_FLOOR, true>(arch);
        }
        return floor ? Select<T, coordinate, Nearest::NEAREST_MODE_FLOOR, false>(arch) :
                       Select<T, coordinate, Nearest::NEAREST_MODE_ROUND_PREFER_FLOOR, false>(arch);
    }

    template <typename T> static Function SelectType(uint64_t arch, bool linear, bool half, bool floor) {
        return half ? SelectMode<T, Coord::COORDINATE_MODE_HALF_PIXEL>(arch, linear, floor) :
                      SelectMode<T, Coord::COORDINATE_MODE_ASYMMETRIC>(arch, linear, floor);
    }

    struct Selection {
        Function                      resize;
        sk::spe_memcpy2d_function_def copy;
    };

    static Selection SelectKernels(const OperatorItem & item, DLDataType dtype, uint64_t arch) {
        ValidateDataSlots(item, 1);
        const auto   mode       = item.GetStringAttribute("mode", "nearest");
        const auto   coordinate = item.GetStringAttribute("coordinate_transformation_mode", "half_pixel");
        const auto   nearest    = item.GetStringAttribute("nearest_mode", "round_prefer_floor");
        const char * format     = Rank == 1 ? "NWC" : Rank == 2 ? "NHWC" : "NDHWC";
        SPINE_EXPECT(
            (mode == "linear" || mode == "nearest") && (coordinate == "asymmetric" || coordinate == "half_pixel") &&
                (mode == "linear" || nearest == "floor" || nearest == "round_prefer_floor") &&
                item.GetStringAttribute("data_format", format) == format && !item.GetIntAttribute("antialias", 0) &&
                !item.GetIntAttribute("exclude_outside", 0) && !item.HasAttribute("axes") &&
                item.GetStringAttribute("keep_aspect_ratio_policy", "stretch") == "stretch",
            "unsupported Default Resize interpolation semantics");
        const bool linear = mode == "linear", half = coordinate == "half_pixel", floor = nearest == "floor";
        Selection  selection{};
        switch (core::DTypeKey(dtype)) {
            case core::DTypeKey(core::dtype::kFloat32):
                selection.resize = SelectType<float>(arch, linear, half, floor);
                break;
            case core::DTypeKey(core::dtype::kFloat16):
                selection.resize = SelectType<_spe_fp16_>(arch, linear, half, floor);
                break;
            case core::DTypeKey(core::dtype::kInt8):
                selection.resize = SelectType<int8_t>(arch, linear, half, floor);
                break;
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported Default Resize dtype");
        }
        if (Rank == 2 && !linear && !half && floor) {
            selection.copy = sk::get_spe_memcpy2d_function(arch, 1);
            SPINE_EXPECT(selection.copy, "Resize input staging copy is unavailable");
        }
        return selection;
    }

  public:
    SpineResizeDispatch(const OperatorItem &        item,
                        const SpineTensorInfo &     output,
                        const NativeKernelOptions & options) :
        bytes_(core::DTypeBytes(output.dtype)),
        selection_(SelectKernels(item, output.dtype, options.arch)) {}

    std::string_view Name() const override { return Rank == 1 ? "resize1d" : Rank == 2 ? "resize2d" : "resize3d"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 1 && inputs[0].shape.size() == Rank + 2 && output.shape.size() == Rank + 2,
                     "Resize redispatch must preserve rank");
        const auto & in  = inputs[0].shape;
        const auto & out = output.shape;
        SPINE_EXPECT(in.front() == out.front() && in.back() == out.back() && in.front() > 0 && in.back() > 0 &&
                         item.GetIntsAttribute("out_shape") == out,
                     "Resize requires fixed output geometry with unchanged batch/channels");
        TensorBytes(inputs[0]);
        TensorBytes(output);
        input_layout_     = detail::Layout(inputs[0]);
        output_layout_    = detail::Layout(output);
        int64_t out_pitch = out.back();
        for (size_t rev = 0; rev < Rank; ++rev) {
            const auto axis = Rank - 1 - rev;
            input_[axis]    = in[axis + 1];
            output_[axis]   = out[axis + 1];
            SPINE_EXPECT(input_[axis] > 0 && output_[axis] >= input_[axis] && output_[axis] % input_[axis] == 0,
                         "Resize supports integral spatial upsampling");
            // Bound every intermediate in the rational coordinate map, nearest
            // tie handling, floor division and the final incremental step.
            detail::Multiply(detail::Multiply(4, detail::Add(output_[axis], 1)), detail::Add(input_[axis], 1));
            input_stride_[axis]  = input_layout_.strides[axis + 1] / bytes_;
            output_stride_[axis] = output_layout_.strides[axis + 1] / bytes_;
            out_pitch            = detail::Multiply(out_pitch, output_[axis]);
        }
        input_batch_ = input_layout_.strides[0] / bytes_;
        channels_    = in.back();
        blocks_      = detail::CeilDivide(channels_, kChannels);
        rows_        = out_pitch / channels_ / output_.back();
        tasks_ = detail::Multiply(detail::Multiply(detail::Multiply(out.front(), rows_), blocks_), output_.back());
        detail::Multiply(detail::Product(in), bytes_);
        detail::Multiply(detail::Product(out), bytes_);
        workers_      = options.workers;
        fanout_scale_ = 0;
        if constexpr (Rank == 2) {
            const auto scale = output_[0] / input_[0];
            if (selection_.copy && scale >= 2 && scale <= 16 && output_[1] / input_[1] == scale) {
                SPINE_EXPECT(options.shared_mem_bytes <= size_t(INT64_MAX), "Resize TCM capacity overflows");
                fanout_scale_          = scale;
                tcm_bytes_             = options.shared_mem_bytes;
                const auto source_rows = detail::Multiply(out.front(), input_[0]);
                const auto elements    = tcm_bytes_ / bytes_;
                width_tiles_ = channel_parts_ = 1;
                if (elements >= std::min(kChannels, channels_)) {
                    // Stage all channels together when possible; split only
                    // for capacity or parallelism, keeping kernel calls NB32.
                    const auto blocks_per_tile = std::max<int64_t>(1, elements / kChannels);
                    channel_parts_ = channels_ <= elements ? 1 : detail::CeilDivide(blocks_, blocks_per_tile);
                    const auto tile_channels =
                        std::min(channels_, detail::Multiply(detail::CeilDivide(blocks_, channel_parts_), kChannels));
                    width_tiles_ = detail::CeilDivide(input_[1], elements / tile_channels);
                }
                width_tiles_ = std::max(
                    width_tiles_,
                    std::min(input_[1], detail::CeilDivide(workers_, detail::Multiply(source_rows, channel_parts_))));
                channel_parts_ = std::max(
                    channel_parts_,
                    std::min(blocks_, detail::CeilDivide(workers_, detail::Multiply(source_rows, width_tiles_))));
                max_height_ = std::min(input_[0], detail::CeilDivide(source_rows, workers_));
                const auto tile_channels =
                    std::min(channels_, detail::Multiply(detail::CeilDivide(blocks_, channel_parts_), kChannels));
                const auto row_elements = detail::Multiply(detail::CeilDivide(input_[1], width_tiles_), tile_channels);
                max_height_             = std::min(max_height_, std::max<int64_t>(1, elements / row_elements));
                tasks_                  = detail::Multiply(detail::Multiply(source_rows, width_tiles_), channel_parts_);
            }
        }
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        auto       task = detail::PartitionStart(tasks_, worker_id, worker_num);
        const auto end  = detail::PartitionStart(tasks_, worker_id + 1, worker_num);
        if constexpr (Rank == 2) {
            if (fanout_scale_) {
                // A worker owns a complete source rectangle and channel
                // section. Copy it once, then consume all NB32 slices in TCM.
                while (task < end) {
                    const auto part = task % channel_parts_, spatial = task / channel_parts_;
                    const auto tile = spatial % width_tiles_, row = spatial / width_tiles_;
                    const auto y = row % input_[0], batch = row / input_[0];
                    const auto x       = detail::PartitionStart(input_[1], tile, width_tiles_);
                    const auto width   = detail::PartitionStart(input_[1], tile + 1, width_tiles_) - x;
                    const auto height  = width_tiles_ == 1 && channel_parts_ == 1 ?
                                             std::min({ max_height_, input_[0] - y, end - task }) :
                                             1;
                    const auto channel = detail::PartitionStart(blocks_, part, channel_parts_) * kChannels;
                    const auto channel_end =
                        std::min(channels_, detail::PartitionStart(blocks_, part + 1, channel_parts_) * kChannels);
                    const auto  count = channel_end - channel, pixel_bytes = count * bytes_;
                    const Shape start{ y * fanout_scale_, x * fanout_scale_ };
                    auto *      input =
                        static_cast<uint8_t *>(detail::BufferData(inputs[0])) +
                        input_layout_.Offset(((batch * input_[0] + y) * input_[1] + x) * channels_ + channel);
                    auto * output =
                        static_cast<uint8_t *>(detail::BufferData(outputs[0])) +
                        output_layout_.Offset(((batch * output_[0] + start[0]) * output_[1] + start[1]) * channels_ +
                                              channel);
                    auto       pitch       = input_stride_;
                    const auto stage_bytes = detail::Multiply(detail::Multiply(height, width), pixel_bytes);
                    if (context && stage_bytes <= tcm_bytes_) {
                        const auto shared = context->shared_buffer();
                        if (shared.data && size_t(stage_bytes) <= shared.size) {
                            auto * staged = static_cast<uint8_t *>(shared.data);
                            for (int64_t h = 0; h < height; ++h) {
                                auto * source = input + h * input_layout_.strides[1];
                                auto * target = staged + h * width * pixel_bytes;
                                if (input_layout_.strides[2] == pixel_bytes) {
                                    spe_memcpy(target, source, width * pixel_bytes);
                                } else {
                                    selection_.copy(source, 0, input_layout_.strides[2], target, 0, pixel_bytes, width,
                                                    pixel_bytes);
                                }
                            }
                            input = staged;
                            pitch = { width * count, count };
                        }
                    }
                    // Finish each source row's channels before moving on, so
                    // output cache lines are reused across adjacent NB32 slices.
                    for (int64_t h = 0; h < height; ++h) {
                        const Shape origin{ y + h, x }, view{ 1, width };
                        const Shape row_start{ (y + h) * fanout_scale_, start[1] };
                        const Shape size{ fanout_scale_, width * fanout_scale_ };
                        for (int64_t c = 0; c < count; c += kChannels) {
                            selection_.resize(input + (h * pitch[0] + c) * bytes_,
                                              output + (h * fanout_scale_ * output_stride_[0] + c) * bytes_,
                                              std::min(kChannels, count - c), input_, output_, view, origin, row_start,
                                              size, pitch, output_stride_);
                        }
                    }
                    task += height;
                }
                return;
            }
        }
        while (task < end) {
            const auto x = task % output_.back(), block = task / output_.back();
            const auto channel = (block % blocks_) * kChannels, row = block / blocks_;
            const auto count = std::min(end - task, output_.back() - x);
            Shape      start{}, size{}, origin{};
            size.fill(1);
            size.back()  = count;
            start.back() = x;
            auto outer   = row % rows_;
            for (size_t rev = 1; rev < Rank; ++rev) {
                const auto axis = Rank - 1 - rev;
                start[axis]     = outer % output_[axis];
                outer /= output_[axis];
            }
            auto * input = static_cast<uint8_t *>(detail::BufferData(inputs[0])) +
                           ((row / rows_) * input_batch_ + channel) * bytes_;
            auto * output = static_cast<uint8_t *>(detail::BufferData(outputs[0])) +
                            output_layout_.Offset((row * output_.back() + x) * channels_ + channel);
            selection_.resize(input, output, std::min(kChannels, channels_ - channel), input_, output_, input_, origin,
                              start, size, input_stride_, output_stride_);
            task += count;
        }
    }

  private:
    const int64_t   bytes_;
    const Selection selection_;

    TensorLayout input_layout_, output_layout_;
    Shape        input_{}, output_{}, input_stride_{}, output_stride_{};
    int64_t      fanout_scale_{ 0 }, width_tiles_{ 1 }, channel_parts_{ 1 }, max_height_{ 1 }, tcm_bytes_{ 0 };
    int64_t      channels_{ 0 }, blocks_{ 0 }, rows_{ 0 }, tasks_{ 0 }, input_batch_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateResizeDispatch(const OperatorItem & item,
                                                      const std::vector<SpineTensorInfo> &,
                                                      const SpineTensorInfo &     output,
                                                      const NativeKernelOptions & options) {
    if (item.OpType() == "pd_op.resize1d") {
        return std::make_unique<SpineResizeDispatch<1>>(item, output, options);
    }
    if (item.OpType() == "pd_op.resize2d") {
        return std::make_unique<SpineResizeDispatch<2>>(item, output, options);
    }
    if (item.OpType() == "pd_op.resize3d") {
        return std::make_unique<SpineResizeDispatch<3>>(item, output, options);
    }
    SPINE_THROW_INVALID_ARGUMENT("expected a concrete Resize1D/Resize2D/Resize3D operation");
}
}  // namespace spacemit::operator_impl
