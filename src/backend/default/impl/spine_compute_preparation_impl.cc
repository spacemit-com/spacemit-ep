// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {

class SpinePreparationDispatch final : public ComputeDispatch {
  public:
    SpinePreparationDispatch(std::string kind, DLDataType dtype, std::vector<uint8_t> literal) :
        kind_(std::move(kind)),
        output_dtype_(dtype),
        bytes_(core::DTypeBytes(dtype)),
        literal_(std::move(literal)) {
        if (literal_.size() == static_cast<size_t>(bytes_)) {
            SPINE_EXPECT(literal_.size() <= sizeof(fill_), "Default assign_value element is too large");
            spe_memcpy(&fill_, literal_.data(), literal_.size());
        }
    }

    std::string_view Name() const override { return std::string_view(kind_).substr(6); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const std::vector<SpineTensorInfo> & outputs,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(outputs.size() == 1, "Default preparation result arity mismatch");
        workers_       = options.workers;
        output_layout_ = detail::Layout(outputs[0]);
        count_         = output_layout_.count;
        if (kind_ == "pd_op.copy") {
            SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0) && inputs[0].shape == outputs[0].shape,
                         "Default copy requires matching shapes");
            input_layout_ = detail::Layout(inputs[0]);
        } else {
            SPINE_EXPECT(kind_ == "pd_op.assign_value" && inputs.empty() &&
                             (literal_.size() == static_cast<size_t>(bytes_) ||
                              literal_.size() == static_cast<size_t>(detail::Multiply(count_, bytes_))),
                         "Default assign_value geometry differs from its literal");
        }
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
        if (!count_) {
            return;
        }
        if (!bindings_validated_) {
            auto * output = detail::BufferData(outputs[0]);
            SPINE_EXPECT(output, "Default preparation output is unbound");
            if (kind_ == "pd_op.copy") {
                const auto * input = detail::BufferData(inputs[0]);
                SPINE_EXPECT(input, "Default preparation input is unbound");
                SPINE_EXPECT((input == output && input_layout_.SameMapping(output_layout_, output_dtype_)) ||
                                 !LayoutsOverlap(output, output_layout_.span, input, input_layout_.span),
                             "Default preparation output overlaps an input");
            }
        }
        const auto begin       = detail::PartitionStart(count_, worker_id, worker_num);
        const auto end         = detail::PartitionStart(count_, worker_id + 1, worker_num);
        void *     destination = detail::BufferData(outputs[0]);
        if (kind_ == "pd_op.copy") {
            if (begin != end && detail::BufferData(inputs[0]) != detail::BufferData(outputs[0])) {
                detail::CopyPhysicalRange(detail::BufferData(inputs[0]), input_layout_, begin, destination,
                                          output_layout_, begin, end - begin);
            }
        } else if (kind_ == "pd_op.assign_value") {
            const bool broadcast = literal_.size() == static_cast<size_t>(bytes_);
            for (auto position = begin; position < end;) {
                const auto length = output_layout_.Run(position, end);
                auto *     start  = static_cast<uint8_t *>(destination) + output_layout_.Offset(position);
                if (broadcast) {
                    switch (bytes_) {
                        case 1:
                            spe_fill_n<1>(start, length, &fill_);
                            break;
                        case 2:
                            spe_fill_n<2>(start, length, &fill_);
                            break;
                        case 4:
                            spe_fill_n<4>(start, length, &fill_);
                            break;
                        case 8:
                            spe_fill_n<8>(start, length, &fill_);
                            break;
                        default:
                            SPINE_THROW_LOGIC_ERROR("Default invalid assign_value element size");
                    }
                } else {
                    spe_memcpy(start, literal_.data() + position * bytes_, length * bytes_);
                }
                position += length;
            }
        }
    }

  private:
    const std::string          kind_;
    const DLDataType           output_dtype_;
    const int64_t              bytes_;
    const std::vector<uint8_t> literal_;
    uint64_t                   fill_{ 0 };

    TensorLayout input_layout_, output_layout_;
    int64_t      workers_{ 1 }, count_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePreparationDispatch(const std::string &  kind,
                                                           DLDataType           dtype,
                                                           std::vector<uint8_t> literal) {
    return std::make_unique<SpinePreparationDispatch>(kind, dtype, std::move(literal));
}
}  // namespace spacemit::operator_impl
