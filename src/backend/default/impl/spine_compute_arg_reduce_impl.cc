// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_reduce_kernels.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;

class ArgReductionDispatch final : public ComputeDispatch {
  public:
    ArgReductionDispatch(const OperatorItem &                 item,
                         const std::vector<SpineTensorInfo> & inputs,
                         const NativeKernelOptions &          options) :
        axis_(item.GetIntAttribute("axis", 0)),
        keep_(item.GetBoolAttribute("keepdims", false)),
        last_(item.GetBoolAttribute("select_last_index", false)),
        kernel_(detail::SelectExtrema(
            options.arch,
            inputs.at(0).dtype,
            item.OpType() == "pd_op.argmax" ? sk::spe_reduce_op::ArgMax : sk::spe_reduce_op::ArgMin)),
        copy_(sk::get_spe_memcpy_function(options.arch)) {
        SPINE_EXPECT(kernel_ && copy_, "Arg reduction kernels unavailable");
    }

    std::string_view Name() const override { return "arg_reduce"; }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 1);
        SPINE_EXPECT(item.GetIntAttribute("axis", 0) == axis_ && item.GetBoolAttribute("keepdims", false) == keep_ &&
                         item.GetBoolAttribute("select_last_index", false) == last_ &&
                         !item.GetBoolAttribute("flatten", false),
                     "Arg redispatch changed its immutable contract");
        input_          = detail::Layout(inputs[0]);
        output_         = detail::Layout(output);
        const auto rank = int64_t(input_.shape.size());
        SPINE_EXPECT(axis_ >= -rank && axis_ < rank, "Arg axis outside input rank");
        const auto axis = axis_ < 0 ? axis_ + rank : axis_;
        extent_         = input_.shape[axis];
        SPINE_EXPECT(extent_ > 0, "Arg cannot reduce an empty axis");
        inner_        = detail::Product(core::SpineDims(input_.shape.begin() + axis + 1, input_.shape.end()));
        auto expected = input_.shape;
        if (keep_) {
            expected[axis] = 1;
        } else {
            expected.erase(expected.begin() + axis);
        }
        SPINE_EXPECT(output.shape == expected, "Arg output shape mismatch");
        contiguous_   = input_.strides[axis] == input_.element_bytes;
        workers_      = options.workers;
        worker_bytes_ = (!contiguous_ || last_) && output_.count ?
                            detail::Align(detail::Multiply(extent_, input_.element_bytes)) :
                            0;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        auto * input  = detail::BufferData(inputs[0]);
        auto * output = detail::BufferData(outputs[0]);
        if (!bindings_validated_) {
            input_.ValidateBase(input);
            output_.ValidateBase(output);
            SPINE_EXPECT(!LayoutsOverlap(input, input_.span, output, output_.span),
                         "Arg requires distinct output storage");
        }
        const auto begin = detail::PartitionStart(output_.count, worker_id, worker_num);
        const auto end   = detail::PartitionStart(output_.count, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        SPINE_EXPECT(!worker_bytes_ || workspace, "Arg requires external gather workspace");
        auto * scratch = workspace ? static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_ : nullptr;
        for (auto position = begin; position < end; ++position) {
            const auto logical = (position / inner_) * extent_ * inner_ + position % inner_;
            void *     source  = input;
            int64_t    offset  = input_.Offset(logical);
            if (worker_bytes_) {
                for (int64_t i = 0; i < extent_; ++i) {
                    const auto index = last_ ? extent_ - 1 - i : i;
                    copy_(scratch + i * input_.element_bytes,
                          static_cast<const uint8_t *>(input) + input_.Offset(logical + index * inner_),
                          input_.element_bytes);
                }
                source = scratch;
                offset = 0;
            }
            int64_t result;
            kernel_(source, offset, { input_.element_bytes, input_.element_bytes }, &result, 0,
                    { sizeof(result), sizeof(result) }, 1, extent_);
            if (last_) {
                result = extent_ - 1 - result;
            }
            copy_(static_cast<uint8_t *>(output) + output_.Offset(position), &result, sizeof(result));
        }
    }

  private:
    const int64_t                     axis_;
    const bool                        keep_, last_;
    const detail::ReduceFunction      kernel_;
    const sk::spe_memcpy_function_def copy_;

    TensorLayout input_, output_;
    bool         contiguous_{ false };
    int64_t      extent_{ 0 }, inner_{ 0 }, workers_{ 1 }, worker_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateArgReduceDispatch(const OperatorItem &                 item,
                                                         const std::vector<SpineTensorInfo> & inputs,
                                                         const SpineTensorInfo &              output,
                                                         const NativeKernelOptions &          options) {
    SPINE_EXPECT(output.dtype == core::dtype::kInt64, "Arg reduction requires INT64 output");
    return std::make_unique<ArgReductionDispatch>(item, inputs, options);
}
}  // namespace spacemit::operator_impl
