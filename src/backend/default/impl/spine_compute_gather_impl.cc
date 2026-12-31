// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

namespace {
using GatherKernel = decltype(&ext::scalar::spe_gather<1, int32_t>);

template <size_t bytes, typename Index> GatherKernel SelectGather(uint64_t arch, artifacts::SpeKernelDType dtype) {
    const auto ns = artifacts::SelectSpeGatherNs(arch, bytes, static_cast<int>(dtype));
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (ns.arch == artifacts::SpeKernelArch::kRvv) {
        return ext::rvv::spe_gather<bytes, Index>;
    }
#endif
    SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "Gather artifact unavailable");
    return ext::scalar::spe_gather<bytes, Index>;
}

template <typename Index> GatherKernel SelectWidth(uint64_t arch, int64_t bytes, artifacts::SpeKernelDType dtype) {
    switch (bytes) {
        case 1:
            return SelectGather<1, Index>(arch, dtype);
        case 2:
            return SelectGather<2, Index>(arch, dtype);
        case 4:
            return SelectGather<4, Index>(arch, dtype);
        case 8:
            return SelectGather<8, Index>(arch, dtype);
        default:
            SPINE_THROW_INVALID_ARGUMENT("Gather data width must be 1, 2, 4 or 8 bytes");
    }
}

class SpineGatherDispatch final : public ComputeDispatch {
  public:
    SpineGatherDispatch(const OperatorItem &                 item,
                        const std::vector<SpineTensorInfo> & inputs,
                        const SpineTensorInfo &              output,
                        const NativeKernelOptions &          options) :
        index_dtype_(inputs.at(1).dtype),
        axis_(item.GetIntAttribute("axis", 0)),
        scalar_(item.GetBoolAttribute("index_is_scalar")),
        bytes_(core::DTypeBytes(output.dtype)),
        index_bytes_(core::DTypeBytes(index_dtype_)),
        kernel_(index_dtype_ == core::dtype::kInt32 ?
                    SelectWidth<int32_t>(options.arch, bytes_, artifacts::SpeKernelDType::kInt32) :
                index_dtype_ == core::dtype::kInt64 ?
                    SelectWidth<int64_t>(options.arch, bytes_, artifacts::SpeKernelDType::kInt64) :
                    nullptr) {
        SPINE_EXPECT(inputs.size() == 2 && item.HasInput(0) && item.HasInput(1),
                     "Gather requires data and index inputs");
        if (!kernel_) {
            SPINE_THROW_INVALID_ARGUMENT("Gather indices must be INT32 or INT64");
        }
    }

    std::string_view Name() const override { return "gather"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        for (const auto & input : inputs) {
            TensorBytes(input);
        }
        TensorBytes(output);
        const auto & shape = inputs[0].shape;
        const auto   rank  = static_cast<int64_t>(shape.size());
        const auto   axis  = axis_ < 0 ? axis_ + rank : axis_;
        SPINE_EXPECT(axis >= 0 && axis < rank, "Gather axis out of range");
        auto expected = shape;
        expected.erase(expected.begin() + axis);
        if (!scalar_) {
            expected.insert(expected.begin() + axis, inputs[1].shape.begin(), inputs[1].shape.end());
        }
        SPINE_EXPECT(expected == output.shape, "Gather output must preserve logical index rank");
        const auto indices = detail::Product(inputs[1].shape);
        SPINE_EXPECT(!scalar_ || indices == 1, "Gather scalar index requires one element");
        input_layout_  = detail::Layout(inputs[0]);
        index_layout_  = detail::Layout(inputs[1]);
        output_layout_ = detail::Layout(output);
        axis_pitch_    = input_layout_.strides[axis] / bytes_;
        axis_extent_   = shape[axis];
        outer_         = detail::Product(core::SpineDims(shape.begin(), shape.begin() + axis));
        suffix_        = detail::Product(core::SpineDims(shape.begin() + axis + 1, shape.end()));
        indices_       = indices;
        count_         = detail::Multiply(detail::Multiply(outer_, indices_), suffix_);
        SPINE_EXPECT(count_ == 0 || axis_extent_ > 0, "Gather requires positive axis extent for nonempty output");
        if (count_ > 0 && item.IsConstantInput(1)) {
            const auto * data = static_cast<const uint8_t *>(item.GetInput(1).data);
            SPINE_EXPECT(data, "Gather constant indices are unavailable");
            // Validate immutable controls once for each resolved geometry, before launching workers.
            for (int64_t i = 0; i < indices_; ++i) {
                const auto *  ptr   = data + index_layout_.Offset(i);
                const int64_t index = index_dtype_ == core::dtype::kInt64 ? *reinterpret_cast<const int64_t *>(ptr) :
                                                                            *reinterpret_cast<const int32_t *>(ptr);
                SPINE_EXPECT(index >= -axis_extent_ && index < axis_extent_, "Gather index out of bounds");
            }
        }
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        auto       begin = detail::PartitionStart(count_, worker_id, worker_num);
        const auto end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        const auto * data    = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        const auto * indices = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        auto *       output  = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        if (suffix_ == 1 && input_layout_.Compact() && index_layout_.Compact() && output_layout_.Compact()) {
            // A worker's first and last rows can cover only part of the index tensor.
            auto index = begin % indices_;
            for (auto row = begin / indices_; begin < end; ++row) {
                const auto width = std::min(end - begin, indices_ - index);
                kernel_(data + row * axis_extent_ * bytes_, indices + index * index_bytes_, output + begin * bytes_,
                        axis_extent_, axis_pitch_, 0, 1, 1, width);
                begin += width;
                index = 0;
            }
            return;
        }
        while (begin < end) {
            const auto column = begin % suffix_;
            const auto index  = (begin / suffix_) % indices_;
            const auto outer  = begin / suffix_ / indices_;
            const auto source = outer * axis_extent_ * suffix_ + column;
            const auto width =
                std::min({ end - begin, suffix_ - column, input_layout_.Run(source, source + suffix_ - column),
                           output_layout_.Run(begin, end) });
            kernel_(data + input_layout_.Offset(source), indices + index_layout_.Offset(index),
                    output + output_layout_.Offset(begin), axis_extent_, axis_pitch_, 1, 0, 1, width);
            begin += width;
        }
    }

  private:
    const DLDataType   index_dtype_;
    const int64_t      axis_;
    const bool         scalar_;
    const int64_t      bytes_, index_bytes_;
    const GatherKernel kernel_;

    TensorLayout input_layout_, index_layout_, output_layout_;
    int64_t      axis_pitch_{ 0 };
    int64_t      axis_extent_{ 0 }, outer_{ 0 }, suffix_{ 0 }, indices_{ 0 }, count_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateGatherDispatch(const OperatorItem &                 item,
                                                      const std::vector<SpineTensorInfo> & inputs,
                                                      const SpineTensorInfo &              output,
                                                      const NativeKernelOptions &          options) {
    return std::make_unique<SpineGatherDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
