// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "core/core.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
namespace {
namespace sk        = mlir::speir::spekernel;
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;
using SoftmaxKernel = decltype(&sk::scalar::spe_softmax_cn<float>);

template <typename T> SoftmaxKernel SelectSoftmax(artifacts::SpeKernelNs ns, bool logarithmic, bool nc) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (ns.arch == artifacts::SpeKernelArch::kRvv) {
        return logarithmic ? (nc ? ext::rvv::spe_log_softmax_nc<T> : ext::rvv::spe_log_softmax_cn<T>) :
                             (nc ? sk::rvv::spe_softmax_nc<T> : sk::rvv::spe_softmax_cn<T>);
    }
#else
    UNUSED_PARAMETER(ns);
#endif
    return logarithmic ? (nc ? ext::scalar::spe_log_softmax_nc<T> : ext::scalar::spe_log_softmax_cn<T>) :
                         (nc ? sk::scalar::spe_softmax_nc<T> : sk::scalar::spe_softmax_cn<T>);
}

class SpineSoftmaxDispatch final : public ComputeDispatch {
  public:
    SpineSoftmaxDispatch(const OperatorItem &        item,
                         const SpineTensorInfo &     output,
                         const NativeKernelOptions & options) :
        logarithmic_(item.OpType() == "pd_op.log_softmax"),
        axis_(item.GetIntAttribute("axis", -1)),
        nc_mode_(axis_ != -1 && axis_ != static_cast<int64_t>(output.shape.size()) - 1),
        bytes_(core::DTypeBytes(output.dtype)) {
        const auto fp32         = output.dtype == core::dtype::kFloat32;
        const auto kernel_dtype = fp32 ? artifacts::SpeKernelDType::kFloat32 : artifacts::SpeKernelDType::kFloat16;
        const auto ns           = (logarithmic_ ? artifacts::SelectSpeLogSoftmaxCnNs : artifacts::SelectSpeSoftmaxCnNs)(
            options.arch, int(kernel_dtype));
        kernel_ = fp32 ? SelectSoftmax<float>(ns, logarithmic_, nc_mode_) :
                         SelectSoftmax<_spe_fp16_>(ns, logarithmic_, nc_mode_);
    }

    std::string_view Name() const override { return logarithmic_ ? "log_softmax" : "softmax"; }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 1);
        SPINE_EXPECT(inputs[0].shape == output.shape && item.GetIntAttribute("axis", -1) == axis_ &&
                         (item.OpType() == "pd_op.log_softmax") == logarithmic_,
                     "Default Softmax redispatch must preserve its kernel contract");
        TensorBytes(output);
        const auto &  shape = output.shape;
        const int64_t axis  = axis_ < 0 ? axis_ + static_cast<int64_t>(shape.size()) : axis_;
        SPINE_EXPECT(axis >= 0 && axis < static_cast<int64_t>(shape.size()), "Default Softmax axis out of range");
        SPINE_EXPECT(nc_mode_ == (axis + 1 < static_cast<int64_t>(shape.size())),
                     "Softmax redispatch cannot change the reduction layout");
        reduction_     = shape[axis];
        outer_         = detail::Product(core::SpineDims(shape.begin(), shape.begin() + axis));
        inner_         = detail::Product(core::SpineDims(shape.begin() + axis + 1, shape.end()));
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        workers_       = options.workers;
        distributions_ = detail::Multiply(outer_, inner_);
        columns_ = worker_bytes_ = 0;
        if (!distributions_ || !reduction_) {
            return;
        }

        // NC reduces [N,C] by column, including a singleton C. Pitch only
        // locates rows and never changes the axis selected by the graph.
        const auto row_axis  = nc_mode_ ? axis : axis - 1;
        const auto row_bytes = detail::Multiply(reduction_, bytes_);
        input_stride_        = { row_axis < 0 ? row_bytes : input_layout_.strides[row_axis], bytes_ };
        output_stride_       = { row_axis < 0 ? row_bytes : output_layout_.strides[row_axis], bytes_ };
        columns_             = 1;
        if (nc_mode_) {
            SPINE_EXPECT(options.shared_mem_bytes <= size_t(INT64_MAX), "Softmax shared-memory capacity overflow");
            const auto column_bytes =
                detail::Multiply(sk::SoftmaxWorkspaceElements(true, 1, reduction_), sizeof(float));
            const int64_t budget = (int64_t(options.shared_mem_bytes) / SPINE_CACHE_LINE) * SPINE_CACHE_LINE;
            columns_             = std::min(
                { inner_, detail::CeilDivide(distributions_, workers_), std::max<int64_t>(1, budget / column_bytes) });
        }
        worker_bytes_ = detail::Align(
            detail::Multiply(sk::SoftmaxWorkspaceElements(nc_mode_, columns_, reduction_), sizeof(float)));
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (!distributions_ || !reduction_) {
            return;
        }
        uint8_t * scratch = nullptr;
        if (context) {
            const auto shared = context->shared_buffer();
            if (shared.data && shared.size >= static_cast<size_t>(worker_bytes_) &&
                reinterpret_cast<uintptr_t>(shared.data) % alignof(float) == 0) {
                scratch = static_cast<uint8_t *>(shared.data);
            }
        }
        if (!scratch) {
            SPINE_EXPECT(workspace, "Default Softmax requires planned workspace when shared memory is unavailable");
            scratch = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        }
        void * input  = detail::BufferData(inputs[0]);
        void * output = detail::BufferData(outputs[0]);
        if (!nc_mode_) {
            const auto begin = detail::PartitionStart(outer_, worker_id, worker_num);
            const auto end   = detail::PartitionStart(outer_, worker_id + 1, worker_num);
            if (input_layout_.Compact() && output_layout_.Compact()) {
                if (begin < end) {
                    kernel_(input, begin * input_stride_[0], input_stride_, output, begin * output_stride_[0],
                            output_stride_, end - begin, reduction_, scratch);
                }
            } else {
                for (auto row = begin; row < end; ++row) {
                    kernel_(input, input_layout_.Offset(row * reduction_), input_stride_, output,
                            output_layout_.Offset(row * reduction_), output_stride_, 1, reduction_, scratch);
                }
            }
            return;
        }
        const auto end = detail::PartitionStart(distributions_, worker_id + 1, worker_num);
        for (auto position = detail::PartitionStart(distributions_, worker_id, worker_num); position < end;) {
            const auto column  = position % inner_;
            const auto logical = (position / inner_) * reduction_ * inner_ + column;
            const auto length  = std::min({ end - position, inner_ - column, columns_,
                                            input_layout_.Run(logical, logical + inner_ - column),
                                            output_layout_.Run(logical, logical + inner_ - column) });
            kernel_(input, input_layout_.Offset(logical), input_stride_, output, output_layout_.Offset(logical),
                    output_stride_, length, reduction_, scratch);
            position += length;
        }
    }

  private:
    const bool    logarithmic_;
    const int64_t axis_;
    const bool    nc_mode_;
    const int64_t bytes_;
    SoftmaxKernel kernel_;

    TensorLayout           input_layout_, output_layout_;
    std::array<int64_t, 2> input_stride_{}, output_stride_{};
    int64_t                reduction_{ 0 }, outer_{ 0 }, inner_{ 0 }, workers_{ 1 };
    int64_t                columns_{ 0 }, distributions_{ 0 }, worker_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateSoftmaxDispatch(const OperatorItem & item,
                                                       const std::vector<SpineTensorInfo> &,
                                                       const SpineTensorInfo &     output,
                                                       const NativeKernelOptions & options) {
    SPINE_EXPECT(output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16,
                 "Default Softmax requires FP32 or FP16");
    return std::make_unique<SpineSoftmaxDispatch>(item, output, options);
}
}  // namespace spacemit::operator_impl
