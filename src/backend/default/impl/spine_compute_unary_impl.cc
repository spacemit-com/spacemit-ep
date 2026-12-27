// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/impl/spine_unary_utils.h"

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_tcm.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace sk = mlir::speir::spekernel;

namespace {
class SpineUnaryDispatch final : public ComputeDispatch {
  public:
    SpineUnaryDispatch(const OperatorItem & item, DLDataType dtype, const NativeKernelOptions & options) :
        dtype_(dtype),
        bytes_(core::DTypeBytes(dtype)),
        config_(detail::UnaryConfig(item, false)),
        function_(detail::SelectUnary2D(options.arch, dtype_, config_.op)),
        staging_(dtype_, options) {
        if (!function_) {
            SPINE_THROW_INVALID_ARGUMENT("Default unary kernel unavailable: {}", item.OpType());
        }
    }

    std::string_view Name() const override { return "unary"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 1);
        if (inputs.empty() || inputs[0].shape != output.shape) {
            SPINE_THROW_INVALID_ARGUMENT("Default unary requires matching input/output shapes");
        }
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        rows_.Schedule(input_layout_, output_layout_);
        staging_.Schedule(options);
        count_   = TensorBytes(output) / bytes_;
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        void * input  = detail::BufferData(inputs[0]);
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const int64_t begin = detail::PartitionStart(count_, worker_id, worker_num);
        const int64_t end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!input || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing unary binding");
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(input, input_layout_, output, output_layout_, dtype_);
        }
        auto config = config_;
        for (auto pos = begin; pos < end;) {
            const auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end);
            staging_.ComputeUnary(function_, rectangle, input, output, context, &config);
            pos += rectangle.Count();
        }
    }

  private:
    const DLDataType              dtype_;
    const int64_t                 bytes_;
    const sk::spe_unary_config    config_;
    const detail::Unary2DFunction function_;

    TensorLayout                input_layout_, output_layout_;
    detail::PhysicalRowSchedule rows_;
    detail::PointwiseTcmStaging staging_;
    int64_t                     count_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateUnaryDispatch(const OperatorItem &                 item,
                                                     const std::vector<SpineTensorInfo> & inputs,
                                                     const SpineTensorInfo &              output,
                                                     const NativeKernelOptions &          options) {
    if (inputs.empty() || !item.HasInput(0) || inputs[0].dtype != output.dtype) {
        SPINE_THROW_INVALID_ARGUMENT("Default unary requires an input with matching dtype");
    }
    return std::make_unique<SpineUnaryDispatch>(item, output.dtype, options);
}
}  // namespace spacemit::operator_impl
