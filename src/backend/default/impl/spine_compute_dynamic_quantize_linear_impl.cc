// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_reduce_kernels.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;

class DynamicQuantizeDispatch final : public ComputeDispatch {
  public:
    DynamicQuantizeDispatch(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const std::vector<SpineTensorInfo> & outputs,
                            const NativeKernelOptions &          options) :
        input_dtype_(inputs.at(0).dtype),
        dtype_(outputs.at(0).dtype),
        min_scale_(item.GetFloatAttribute("min_scale", 0.f)),
        minmax_(detail::SelectExtrema(options.arch, input_dtype_, sk::spe_reduce_op::ReduceMinMax)),
        quantize_(detail::SelectQuantize2D(options.arch, input_dtype_, dtype_)),
        copy_(sk::get_spe_memcpy_function(options.arch)) {
        SPINE_EXPECT(minmax_ && quantize_ && copy_, "DynamicQuantizeLinear kernels unavailable");
    }

    std::string_view Name() const override { return "dynamic_quantize_linear"; }

    size_t WorkspaceBytes() const override { return detail::Multiply(slot_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const std::vector<SpineTensorInfo> & outputs,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0) && outputs.size() == 3 &&
                         outputs[0].shape == inputs[0].shape && outputs[1].shape.empty() && outputs[2].shape.empty(),
                     "DynamicQuantizeLinear output geometry mismatch");
        input_ = detail::Layout(inputs[0]);
        SPINE_EXPECT(input_.count > 0, "DynamicQuantizeLinear requires nonempty input");
        for (size_t i = 0; i < output_.size(); ++i) {
            output_[i] = detail::Layout(outputs[i]);
        }
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(workspace && (worker_num == 1 || context),
                     "DynamicQuantizeLinear requires workspace and its worker context");
        auto * input = detail::BufferData(inputs[0]);
        if (!bindings_validated_) {
            input_.ValidateBase(input);
            for (size_t i = 0; i < output_.size(); ++i) {
                auto * output = detail::BufferData(outputs[i]);
                output_[i].ValidateBase(output);
                SPINE_EXPECT(!LayoutsOverlap(input, input_.span, output, output_[i].span),
                             "DynamicQuantizeLinear output aliases input");
                for (size_t j = 0; j < i; ++j) {
                    SPINE_EXPECT(
                        !LayoutsOverlap(output, output_[i].span, detail::BufferData(outputs[j]), output_[j].span),
                        "DynamicQuantizeLinear outputs overlap");
                }
            }
        }
        const auto slot = [&](int64_t worker) -> Summary & {
            return *reinterpret_cast<Summary *>(static_cast<uint8_t *>(workspace) + worker * slot_bytes_);
        };
        auto & local     = slot(worker_id);
        local            = { std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), true };
        const auto begin = detail::PartitionStart(input_.count, worker_id, worker_num);
        const auto end   = detail::PartitionStart(input_.count, worker_id + 1, worker_num);
        for (auto position = begin; position < end;) {
            const auto count = input_.Run(position, end);
            float      extrema[2];
            if (input_dtype_ == core::dtype::kFloat16) {
                _spe_fp16_ half[2];
                minmax_(input, input_.Offset(position), { sizeof(_spe_fp16_), sizeof(_spe_fp16_) }, half, 0,
                        { 2 * sizeof(_spe_fp16_), sizeof(_spe_fp16_) }, 1, count);
                extrema[0] = float(half[0]);
                extrema[1] = float(half[1]);
            } else {
                minmax_(input, input_.Offset(position), { sizeof(float), sizeof(float) }, extrema, 0,
                        { 2 * sizeof(float), sizeof(float) }, 1, count);
            }
            local.valid &= std::isfinite(extrema[0]) && std::isfinite(extrema[1]);
            local.low  = std::min(local.low, extrema[0]);
            local.high = std::max(local.high, extrema[1]);
            position += count;
        }
        // Empty chunks publish neutral extrema and participate in both phases.
        // Prerun uses one worker and no Context, so it needs no barrier.
        if (worker_num > 1) {
            context->sync();
        }
        if (worker_id == 0) {
            float low = 0, high = 0;
            bool  valid = true;
            for (int64_t worker = 0; worker < worker_num; ++worker) {
                const auto & value = slot(worker);
                valid &= value.valid;
                low  = std::min(low, value.low);
                high = std::max(high, value.high);
            }
            float scale = low == high ? 1.f : (high - low) / 255.f;
            if (min_scale_ > 0.f) {
                // An implicit dense encoding must keep a finite reciprocal even
                // for subnormal activations. Preserve ordinary FP32 rounding.
                if (valid && !std::isfinite(scale)) {
                    scale = static_cast<float>((static_cast<double>(high) - low) / 255.0);
                }
                scale = std::max(scale, min_scale_);
            }
            const bool  scale_ok  = std::isfinite(scale) && scale > 0.f;
            const float inv_scale = scale_ok ? static_cast<float>(1.0 / static_cast<double>(scale)) : 0.f;
            valid &= scale_ok && std::isfinite(inv_scale);
            slot(0).valid = valid;
            if (valid) {
                // Rebase the rounded U8 encoding to I8 using the same reciprocal
                // factor as spe_quantize_2d so the minimum endpoint maps consistently
                // to qmin and avoids half-integer tie drift vs element quantization.
                const auto unsigned_zero = int32_t(std::nearbyintf(std::clamp(-low * inv_scale, 0.f, 255.f)));
                const auto zero          = unsigned_zero - (dtype_ == core::dtype::kInt8 ? 128 : 0);
                copy_(detail::BufferData(outputs[1]), &scale, sizeof(scale));
                if (dtype_ == core::dtype::kInt8) {
                    const auto value = static_cast<int8_t>(zero);
                    copy_(detail::BufferData(outputs[2]), &value, sizeof(value));
                } else {
                    const auto value = static_cast<uint8_t>(zero);
                    copy_(detail::BufferData(outputs[2]), &value, sizeof(value));
                }
            }
        }
        if (worker_num > 1) {
            context->sync();
        }
        SPINE_EXPECT(slot(0).valid, "DynamicQuantizeLinear extrema do not produce a finite representable encoding");
        float scale;
        copy_(&scale, detail::BufferData(outputs[1]), sizeof(scale));
        int32_t zero;
        if (dtype_ == core::dtype::kInt8) {
            int8_t value;
            copy_(&value, detail::BufferData(outputs[2]), sizeof(value));
            zero = value;
        } else {
            uint8_t value;
            copy_(&value, detail::BufferData(outputs[2]), sizeof(value));
            zero = value;
        }
        for (auto position = begin; position < end;) {
            const auto count = std::min(input_.Run(position, end), output_[0].Run(position, end));
            quantize_(input, input_.Offset(position), count * input_.element_bytes, detail::BufferData(outputs[0]),
                      output_[0].Offset(position), count, 1, count, scale, zero);
            position += count;
        }
    }

  private:
    struct Summary {
        float low, high;
        bool  valid;
    };

    const DLDataType                  input_dtype_, dtype_;
    const float                       min_scale_;
    const detail::ReduceFunction      minmax_;
    const detail::Quantize2DFunction  quantize_;
    const sk::spe_memcpy_function_def copy_;
    const int64_t                     slot_bytes_{ detail::Align(sizeof(Summary)) };

    TensorLayout                input_;
    std::array<TensorLayout, 3> output_;
    int64_t                     workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateDynamicQuantizeDispatch(const OperatorItem &                 item,
                                                               const std::vector<SpineTensorInfo> & inputs,
                                                               const std::vector<SpineTensorInfo> & outputs,
                                                               const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() == 1 && item.HasInput(0) && outputs.size() == 3 &&
                     (outputs[0].dtype == core::dtype::kInt8 || outputs[0].dtype == core::dtype::kUInt8) &&
                     outputs[1].dtype == core::dtype::kFloat32 && outputs[2].dtype == outputs[0].dtype,
                 "DynamicQuantizeLinear requires U8/I8 data, F32 scale and matching zero point");
    return std::make_unique<DynamicQuantizeDispatch>(item, inputs, outputs, options);
}
}  // namespace spacemit::operator_impl
