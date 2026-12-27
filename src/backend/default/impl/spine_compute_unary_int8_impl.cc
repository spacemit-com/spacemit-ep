// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_quant_utils.h"
#include "backend/default/impl/spine_pointwise_tcm.h"
#include "backend/default/impl/spine_unary_utils.h"
#include "spe_kernel_ext_utils.h"

#include <cstring>

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;

class SpineUnaryInt8Dispatch final : public ComputeDispatch {
  public:
    SpineUnaryInt8Dispatch(const OperatorItem &                 item,
                           const std::vector<SpineTensorInfo> & inputs,
                           const SpineTensorInfo &              output,
                           const NativeKernelOptions &          options) :
        compute_dtype_(detail::PointwiseComputeDtype(item)),
        quantize_dtype_(detail::QuantizeDivisionDtype(item)),
        compute_bytes_(core::DTypeBytes(compute_dtype_)),
        vector_bytes_(options.vector_bits / 8),
        encoding_(detail::ReadPointwiseEncoding(item, inputs, output, false)),
        kernels_(SelectKernels(item, options.arch)),
        staging_(core::dtype::kInt8, options, kernels_.native != nullptr) {}

    std::string_view Name() const override { return "unary_int8"; }

    size_t WorkspaceBytes() const override { return scratch_.WorkspaceBytes(); }

    void ReDispatch(const OperatorItem &,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(!inputs.empty() && inputs[0].shape == output.shape, "Default unary requires matching shapes");
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        rows_.Schedule(input_layout_, output_layout_);
        count_   = TensorBytes(output);
        workers_ = options.workers;
        if (kernels_.native) {
            staging_.Schedule(options);
        } else {
            scratch_.Schedule(count_, options, 2, compute_bytes_);
        }
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        void * input  = detail::BufferData(inputs[0]);
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const int64_t begin = detail::PartitionStart(count_, worker_id, worker_num),
                      end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!input || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing INT8 unary binding");
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(input, input_layout_, output, output_layout_, core::dtype::kInt8);
        }
        auto config = kernels_.config;
        if (kernels_.native) {
            const auto precision_mode = config.precision_mode;
            for (auto pos = begin; pos < end;) {
                const auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end);
                const bool staged =
                    staging_.RunUnary(rectangle, output, context, [&](int64_t offset, void * scratch, int64_t count) {
                        if (offset == rectangle.input_offset &&
                            precision_mode == detail::ext::kUnaryQuantizeAutoLookup) {
                            // Freeze the original rectangle's arithmetic or LUT choice for all compact chunks.
                            config.precision_mode =
                                detail::ext::UnaryQuantizeUsesLookup(config.op, precision_mode, rectangle.rows,
                                                                     rectangle.columns, vector_bytes_) ?
                                    detail::ext::kUnaryQuantizeForceLookup :
                                    detail::ext::kUnaryQuantizeArithmetic;
                        }
                        kernels_.native(input, offset, count, scratch, 0, count, 1, count, &config, encoding_.lhs_scale,
                                        encoding_.lhs_zero, encoding_.output_scale, encoding_.output_zero);
                    });
                if (staged) {
                    config.precision_mode = precision_mode;
                } else {
                    kernels_.native(input, rectangle.input_offset, rectangle.input_pitch, output,
                                    rectangle.output_offset, rectangle.output_pitch, rectangle.rows, rectangle.columns,
                                    &config, encoding_.lhs_scale, encoding_.lhs_zero, encoding_.output_scale,
                                    encoding_.output_zero);
                }
                pos += rectangle.Count();
            }
            return;
        }
        auto * storage  = scratch_.Storage(workspace, worker_id, context);
        auto * decoded  = scratch_.Buffer(storage, 0);
        auto * computed = scratch_.Buffer(storage, 1);
        for (int64_t pos = begin; pos < end;) {
            const auto rectangle = rows_.Slice(input_layout_, output_layout_, pos, end, scratch_.Capacity());
            const auto length    = rectangle.Count();
            const auto bytes     = length * compute_bytes_;
            const auto pitch     = rectangle.columns * compute_bytes_;
            kernels_.decode(input, rectangle.input_offset, rectangle.input_pitch, decoded, 0, pitch, rectangle.rows,
                            rectangle.columns, encoding_.lhs_scale, encoding_.lhs_zero);
            if (kernels_.clip) {
                kernels_.clip(decoded, 0, bytes, computed, 0, bytes, 1, length, &kernels_.clip_min_bits,
                              &kernels_.clip_max_bits);
            } else {
                kernels_.floating(decoded, 0, bytes, computed, 0, bytes, 1, length, &config);
            }
            kernels_.encode(computed, 0, pitch, output, rectangle.output_offset, rectangle.output_pitch, rectangle.rows,
                            rectangle.columns, encoding_.output_scale, encoding_.output_zero);
            pos += length;
        }
    }

  private:
    struct Kernels {
        sk::spe_unary_config         config{};
        detail::UnaryInt8_2DFunction native{};
        detail::Unary2DFunction      floating{};
        detail::Clip2DFunction       clip{};
        uint64_t                     clip_min_bits{ 0 }, clip_max_bits{ 0 };
        detail::Dequantize2DFunction decode{};
        detail::Quantize2DFunction   encode{};
    };

    Kernels SelectKernels(const OperatorItem & item, uint64_t arch) const {
        Kernels result;
        result.config = detail::UnaryConfig(item, true);
        if (item.OpType() == "pd_op.clip") {
            detail::NormalizeClipBounds(result.config);
        }
        // Native integer arithmetic cannot elide the source FP16 DQ/op roundings.
        if (compute_dtype_ == core::dtype::kFloat32 && quantize_dtype_ == core::dtype::kUndefined &&
            detail::NativePointwiseEncodingSupported(item, encoding_)) {
            result.native = detail::SelectUnaryInt8_2D(arch, result.config.op);
        }
        if (!result.native) {
            // Keep quantized QDQ Gelu fallback exact (precision_mode = 0) to
            // match the native INT8 lookup table semantics.
            result.config = detail::UnaryConfig(item, false);
            if (item.OpType() == "pd_op.clip") {
                detail::NormalizeClipBounds(result.config);
                result.clip = detail::SelectClip2D(arch, compute_dtype_);
                if (compute_dtype_ == core::dtype::kFloat16) {
                    const auto lo = static_cast<_spe_fp16_>(result.config.parameters.Clip.minimum);
                    const auto hi = static_cast<_spe_fp16_>(result.config.parameters.Clip.maximum);
                    std::memcpy(&result.clip_min_bits, &lo, sizeof(lo));
                    std::memcpy(&result.clip_max_bits, &hi, sizeof(hi));
                } else {
                    std::memcpy(&result.clip_min_bits, &result.config.parameters.Clip.minimum, sizeof(float));
                    std::memcpy(&result.clip_max_bits, &result.config.parameters.Clip.maximum, sizeof(float));
                }
            } else {
                result.floating = detail::SelectUnary2D(arch, compute_dtype_, result.config.op);
            }
            result.decode = detail::SelectDequantize2D(arch, core::dtype::kInt8, compute_dtype_);
            result.encode = detail::SelectQuantize2D(arch, compute_dtype_, core::dtype::kInt8, quantize_dtype_);
        }
        return result;
    }

    const DLDataType                compute_dtype_, quantize_dtype_;
    const int64_t                   compute_bytes_, vector_bytes_;
    const detail::PointwiseEncoding encoding_;
    const Kernels                   kernels_;

    TensorLayout                input_layout_, output_layout_;
    detail::PhysicalRowSchedule rows_;
    detail::PointwiseTcmStaging staging_;
    detail::PointwiseQdqScratch scratch_;
    int64_t                     count_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateUnaryInt8Dispatch(const OperatorItem &                 item,
                                                         const std::vector<SpineTensorInfo> & inputs,
                                                         const SpineTensorInfo &              output,
                                                         const NativeKernelOptions &          options) {
    return std::make_unique<SpineUnaryInt8Dispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
