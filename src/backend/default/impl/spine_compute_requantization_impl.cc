// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/impl/spine_pointwise_quant_utils.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
namespace {
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

class SpineRequantizationDispatch final : public ComputeDispatch {
  public:
    SpineRequantizationDispatch(const OperatorItem &        item,
                                const SpineTensorInfo &     output,
                                const NativeKernelOptions & options) :
        function_(SelectKernel(output.dtype, options.arch)),
        copy_(detail::SelectTensorCopy(output.dtype, options.arch)) {
        input_scale_  = *static_cast<const float *>(item.GetInput(1).data);
        output_scale_ = *static_cast<const float *>(item.GetInput(3).data);
        if (output.dtype == core::dtype::kInt8) {
            input_zero_  = *static_cast<const int8_t *>(item.GetInput(2).data);
            output_zero_ = *static_cast<const int8_t *>(item.GetInput(4).data);
        } else {
            input_zero_  = *static_cast<const uint8_t *>(item.GetInput(2).data);
            output_zero_ = *static_cast<const uint8_t *>(item.GetInput(4).data);
        }
        const float ratio = input_scale_ / output_scale_;
        SPINE_EXPECT(std::isfinite(input_scale_) && input_scale_ > 0 && std::isfinite(output_scale_) &&
                         output_scale_ > 0 && std::isfinite(ratio) && ratio > 0 && std::isfinite(input_zero_ * ratio),
                     "Default requantization encoding is outside finite SPE arithmetic");
    }

    std::string_view Name() const override { return "requantization"; }

    size_t WorkspaceBytes() const override { return scratch_.WorkspaceBytes(); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 5 && item.HasInput(0) && inputs[0].shape == output.shape,
                     "Default requantization requires matching shapes");
        TensorBytes(inputs[0]);
        TensorBytes(output);
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        rows_.Schedule(input_layout_, output_layout_);
        count_   = detail::Product(output.shape);
        workers_ = options.workers;
        staging_ = !input_layout_.Compact() || !output_layout_.Compact();
        scratch_.Schedule(staging_ ? count_ : 0, options, 2, 1);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const auto begin = detail::PartitionStart(count_, worker_id, worker_num),
                   end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        SPINE_EXPECT(detail::BufferData(inputs[0]) && detail::BufferData(outputs[0]),
                     "Default requantization has unbound data");
        input_layout_.ValidateBase(detail::BufferData(inputs[0]));
        output_layout_.ValidateBase(detail::BufferData(outputs[0]));
        const auto * source      = detail::BufferData(inputs[0]);
        const auto * destination = detail::BufferData(outputs[0]);
        const bool   exact       = source == destination && input_layout_.strides == output_layout_.strides;
        SPINE_EXPECT(bindings_validated_ || exact ||
                         !LayoutsOverlap(source, input_layout_.span, destination, output_layout_.span),
                     "Default requantization permits only exact in-place alias");
        auto * storage = staging_ ? scratch_.Storage(workspace, worker_id, context) : nullptr;
        for (auto pos = begin; pos < end;) {
            auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end);
            if (staging_) {
                rectangle.rows =
                    std::min(rectangle.rows, std::max<int64_t>(1, scratch_.Capacity() / rectangle.columns));
            }
            const auto length = rectangle.Count();
            if (rectangle.rows == 1) {
                function_(detail::BufferData(inputs[0]), rectangle.input_offset, length, detail::BufferData(outputs[0]),
                          rectangle.output_offset, length, 1, length, input_scale_, input_zero_, output_scale_,
                          output_zero_);
            } else {
                auto * gathered  = scratch_.Buffer(storage, 0);
                auto * converted = scratch_.Buffer(storage, 1);
                copy_(detail::BufferData(inputs[0]), rectangle.input_offset, rectangle.input_pitch, gathered, 0,
                      rectangle.columns, rectangle.rows, rectangle.columns);
                // Gathered rows are contiguous in both scratch buffers.
                function_(gathered, 0, length, converted, 0, length, 1, length, input_scale_, input_zero_,
                          output_scale_, output_zero_);
                copy_(converted, 0, rectangle.columns, detail::BufferData(outputs[0]), rectangle.output_offset,
                      rectangle.output_pitch, rectangle.rows, rectangle.columns);
            }
            pos += length;
        }
    }

  private:
    using Function =
        void (*)(void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, float, int32_t, float, int32_t);

    static Function SelectKernel(DLDataType dtype, uint64_t arch) {
        const bool signed_type = dtype == core::dtype::kInt8;
        const auto type        = signed_type ? artifacts::SpeKernelDType::kInt8 : artifacts::SpeKernelDType::kUInt8;
        const auto ns = artifacts::SelectSpeRequantize2DNs(arch, static_cast<int>(type), static_cast<int>(type));
#ifdef __riscv_v
        if (ns.arch == artifacts::SpeKernelArch::kRvv) {
            return signed_type ? ext::rvv::spe_requantize_2d<int8_t, int8_t> :
                                 ext::rvv::spe_requantize_2d<uint8_t, uint8_t>;
        }
#else
        SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "Default requantization RVV artifact unavailable");
#endif
        return signed_type ? ext::scalar::spe_requantize_2d<int8_t, int8_t> :
                             ext::scalar::spe_requantize_2d<uint8_t, uint8_t>;
    }

    const Function                                          function_;
    const mlir::speir::spekernel::spe_memcpy2d_function_def copy_;
    float                                                   input_scale_, output_scale_;
    int32_t                                                 input_zero_, output_zero_;

    TensorLayout                input_layout_, output_layout_;
    detail::PhysicalRowSchedule rows_;
    detail::PointwiseQdqScratch scratch_;
    bool                        staging_{ false };
    int64_t                     count_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateRequantizationDispatch(const OperatorItem &                 item,
                                                              const std::vector<SpineTensorInfo> & inputs,
                                                              const SpineTensorInfo &              output,
                                                              const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() == 5 && item.HasInput(0) && inputs[0].dtype == output.dtype &&
                     (output.dtype == core::dtype::kInt8 || output.dtype == core::dtype::kUInt8),
                 "Default requantization requires five inputs and I8/U8 output");
    for (size_t i = 1; i < inputs.size(); ++i) {
        SPINE_EXPECT(item.IsConstantInput(i) && item.GetInput(i).data &&
                         inputs[i].dtype == (i % 2 ? core::dtype::kFloat32 : output.dtype) &&
                         detail::Product(inputs[i].shape) == 1,
                     "Default requantization requires immutable scalar encodings");
    }
    return std::make_unique<SpineRequantizationDispatch>(item, output, options);
}
}  // namespace spacemit::operator_impl
