// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_binary_broadcast_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_tcm.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {

class SpineBinaryDispatch final : public ComputeDispatch {
  public:
    SpineBinaryDispatch(const std::string & kind, DLDataType dtype, const NativeKernelOptions & options) :
        dtype_(dtype),
        fp16_divide_(dtype == core::dtype::kFloat16 && kind == "pd_op.divide"),
        function_(detail::SelectBinary2D(options.arch, dtype_, detail::BinaryOperation(kind))),
        staging_(dtype_,
                 options,
                 (dtype_ != core::dtype::kInt32 && dtype_ != core::dtype::kInt64) || kind == "pd_op.mod" ||
                     kind == "pd_op.mod_trunc") {
        if (!function_) {
            SPINE_THROW_INVALID_ARGUMENT("native binary kernel unavailable");
        }
    }

    std::string_view Name() const override { return "binary"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        ValidateBinaryGeometry(item, inputs, output);
        ValidateDataSlots(item, 2);
        SPINE_EXPECT(inputs.size() >= 2, "Default binary requires two data operands");
        Schedule(inputs[0], inputs[1], output, options);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        // RVV FP16 row division multiplies by a rounded reciprocal. Keep that
        // path even at worker boundaries, where a single lane would use vv division.
        auto       begin = schedule_.WorkerStart(worker_id, worker_num, fp16_divide_);
        const auto end   = schedule_.WorkerStart(worker_id + 1, worker_num, fp16_divide_);
        if (begin == end) {
            return;
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(inputs[1]) || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing native binary binding");
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(detail::BufferData(inputs[0]), lhs_layout_, output, output_layout_,
                                             dtype_);
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(detail::BufferData(inputs[1]), rhs_layout_, output, output_layout_,
                                             dtype_);
        }
        while (begin < end) {
            const auto rectangle = schedule_.Slice(begin, end);
            staging_.ComputeBinary(function_, rectangle, detail::BufferData(inputs[0]), detail::BufferData(inputs[1]),
                                   output, context);
            begin += rectangle.rows * rectangle.cols;
        }
    }

  private:
    void Schedule(const SpineTensorInfo &     lhs,
                  const SpineTensorInfo &     rhs,
                  const SpineTensorInfo &     output,
                  const NativeKernelOptions & options) {
        detail::ValidateOptions(options);
        TensorBytes(lhs);
        TensorBytes(rhs);
        workers_ = options.workers;
        TensorBytes(output);
        lhs_layout_    = detail::Layout(lhs);
        rhs_layout_    = detail::Layout(rhs);
        output_layout_ = detail::Layout(output);
        schedule_.ScheduleTensors(lhs, rhs, output);
        staging_.Schedule(options, lhs.shape == rhs.shape);
    }

    const DLDataType               dtype_;
    const bool                     fp16_divide_;
    const detail::Binary2DFunction function_;

    TensorLayout                    lhs_layout_, rhs_layout_, output_layout_;
    detail::BinaryBroadcastSchedule schedule_;
    detail::PointwiseTcmStaging     staging_;
    int64_t                         workers_{ 1 };
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreateBinaryDispatch(const std::string &         kind,
                                                      const SpineTensorInfo &     lhs,
                                                      const SpineTensorInfo &     rhs,
                                                      const SpineTensorInfo &     output,
                                                      const NativeKernelOptions & options) {
    if (lhs.dtype != output.dtype || rhs.dtype != output.dtype) {
        SPINE_THROW_INVALID_ARGUMENT("native binary dispatch dtype mismatch");
    }
    return std::make_unique<SpineBinaryDispatch>(kind, output.dtype, options);
}

}  // namespace spacemit::operator_impl
