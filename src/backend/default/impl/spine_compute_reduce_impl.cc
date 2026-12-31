// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_reduce_kernels.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"

namespace spacemit::operator_impl {
namespace detail {
namespace sk = mlir::speir::spekernel;

namespace {
namespace artifacts = cinn::backends;
using DType         = artifacts::SpeKernelDType;

template <typename Kernel> Kernel BindReduce(artifacts::SpeKernelNs ns, Kernel scalar, Kernel rvv = nullptr) {
    if (ns.arch == artifacts::SpeKernelArch::kRvv && rvv) {
        return rvv;
    }
    SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "Default reduction artifact unavailable");
    return scalar;
}

#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
#define SPINE_REDUCE_KERNEL(name, ...) &sk::scalar::name<__VA_ARGS__>, &sk::rvv::name<__VA_ARGS__>
#else
#define SPINE_REDUCE_KERNEL(name, ...) &sk::scalar::name<__VA_ARGS__>
#endif

template <typename T> ReduceFunction SelectTypedReduce(uint64_t arch, DType type, ReduceOp op, ReduceLayout layout) {
    const int  dtype = static_cast<int>(type);
    const int  op_id = static_cast<int>(op);
    const bool rows  = layout == ReduceLayout::kNC;
    const auto ns    = rows ? artifacts::SelectSpeReduceNcNs(arch, dtype, dtype, op_id) :
                              artifacts::SelectSpeReduceCnNs(arch, dtype, dtype, op_id);
    if (op == ReduceOp::ReduceSum) {
        return rows ? BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_nc, T, T, ReduceOp::ReduceSum)) :
                      BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_cn, T, T, ReduceOp::ReduceSum));
    }
    // Keep the Default operator's admitted types independent of the broader kernel inventory.
    constexpr bool floating = std::is_same_v<T, float> || std::is_same_v<T, _spe_fp16_>;
    if constexpr (floating) {
        if (op == ReduceOp::ReduceL2) {
            return rows ? BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_nc, T, T, ReduceOp::ReduceL2)) :
                          BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_cn, T, T, ReduceOp::ReduceL2));
        }
        if (op == ReduceOp::ReduceMean) {
            return rows ? BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_nc, T, T, ReduceOp::ReduceMean)) :
                          BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_cn, T, T, ReduceOp::ReduceMean));
        }
    }
    if constexpr (floating || std::is_same_v<T, int8_t>) {
        if (op == ReduceOp::ReduceMax) {
            return rows ? BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_nc, T, T, ReduceOp::ReduceMax)) :
                          BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_cn, T, T, ReduceOp::ReduceMax));
        }
    }
    SPINE_THROW_INVALID_ARGUMENT("unsupported Default reduction op or dtype");
}

template <typename T> ReduceFunction SelectTypedExtrema(uint64_t arch, DType type, ReduceOp op) {
    constexpr bool floating = std::is_same_v<T, float> || std::is_same_v<T, _spe_fp16_>;
    const int      input    = static_cast<int>(type);
    const int      output   = op == ReduceOp::ReduceMinMax ? input : static_cast<int>(DType::kInt64);
    const auto     ns       = artifacts::SelectSpeReduceCnNs(arch, input, output, static_cast<int>(op));
    if (op == ReduceOp::ArgMax) {
        return BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_cn, T, int64_t, ReduceOp::ArgMax));
    }
    if (op == ReduceOp::ArgMin) {
        return BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_cn, T, int64_t, ReduceOp::ArgMin));
    }
    if constexpr (floating) {
        if (op == ReduceOp::ReduceMinMax) {
            return BindReduce(ns, SPINE_REDUCE_KERNEL(spe_reduce_cn, T, T, ReduceOp::ReduceMinMax));
        }
    }
    SPINE_THROW_INVALID_ARGUMENT("unsupported extrema operation");
}

template <typename T> QuantizedReduceFunction SelectQuantizedAvg(uint64_t arch, DType output, ReduceLayout layout) {
    const auto in    = static_cast<int>(DType::kInt8);
    const auto out   = static_cast<int>(output);
    const int  op_id = static_cast<int>(ReduceOp::ReduceMean);
    return layout == ReduceLayout::kNC ?
               BindReduce(artifacts::SelectSpeReduceQuantizeNcNs(arch, in, out, op_id),
                          SPINE_REDUCE_KERNEL(spe_reduce_quantize_nc, int8_t, T, ReduceOp::ReduceMean)) :
               BindReduce(artifacts::SelectSpeReduceQuantizeCnNs(arch, in, out, op_id),
                          SPINE_REDUCE_KERNEL(spe_reduce_quantize_cn, int8_t, T, ReduceOp::ReduceMean));
}
}  // namespace

ReduceFunction SelectExtrema(uint64_t arch, DLDataType dtype, ReduceOp op) {
    if (dtype == core::dtype::kFloat32) {
        return SelectTypedExtrema<float>(arch, DType::kFloat32, op);
    }
    if (dtype == core::dtype::kFloat16) {
        return SelectTypedExtrema<_spe_fp16_>(arch, DType::kFloat16, op);
    }
    if (dtype == core::dtype::kInt8) {
        return SelectTypedExtrema<int8_t>(arch, DType::kInt8, op);
    }
    SPINE_THROW_INVALID_ARGUMENT("unsupported extrema dtype");
}

ReduceFunction SelectReduce(uint64_t arch, DLDataType dtype, ReduceOp op, ReduceLayout layout) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return SelectTypedReduce<float>(arch, DType::kFloat32, op, layout);
        case core::DTypeKey(core::dtype::kFloat16):
            return SelectTypedReduce<_spe_fp16_>(arch, DType::kFloat16, op, layout);
        case core::DTypeKey(core::dtype::kFloat64):
            return SelectTypedReduce<double>(arch, DType::kFloat64, op, layout);
        case core::DTypeKey(core::dtype::kInt8):
            return SelectTypedReduce<int8_t>(arch, DType::kInt8, op, layout);
        case core::DTypeKey(core::dtype::kUInt8):
            return SelectTypedReduce<uint8_t>(arch, DType::kUInt8, op, layout);
        case core::DTypeKey(core::dtype::kInt16):
            return SelectTypedReduce<int16_t>(arch, DType::kInt16, op, layout);
        case core::DTypeKey(core::dtype::kUInt16):
            return SelectTypedReduce<uint16_t>(arch, DType::kUInt16, op, layout);
        case core::DTypeKey(core::dtype::kInt32):
            return SelectTypedReduce<int32_t>(arch, DType::kInt32, op, layout);
        case core::DTypeKey(core::dtype::kUInt32):
            return SelectTypedReduce<uint32_t>(arch, DType::kUInt32, op, layout);
        case core::DTypeKey(core::dtype::kInt64):
            return SelectTypedReduce<int64_t>(arch, DType::kInt64, op, layout);
        case core::DTypeKey(core::dtype::kUInt64):
            return SelectTypedReduce<uint64_t>(arch, DType::kUInt64, op, layout);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported reduction dtype");
    }
}

QuantizedReduceFunction SelectQuantizedReduce(uint64_t arch, DLDataType output, ReduceOp op, ReduceLayout layout) {
    if (op == ReduceOp::ReduceMean) {
        switch (core::DTypeKey(output)) {
            case core::DTypeKey(core::dtype::kInt8):
                return SelectQuantizedAvg<int8_t>(arch, DType::kInt8, layout);
            case core::DTypeKey(core::dtype::kFloat16):
                return SelectQuantizedAvg<_spe_fp16_>(arch, DType::kFloat16, layout);
            case core::DTypeKey(core::dtype::kFloat32):
                return SelectQuantizedAvg<float>(arch, DType::kFloat32, layout);
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported quantized average output");
        }
    }
    SPINE_EXPECT(op == ReduceOp::ReduceSum && output == core::dtype::kInt8, "expected quantized INT8 sum");
    const int  d     = static_cast<int>(DType::kInt8);
    const int  op_id = static_cast<int>(ReduceOp::ReduceSum);
    const bool rows  = layout == ReduceLayout::kNC;
    return rows ? BindReduce(artifacts::SelectSpeReduceQuantizeNcNs(arch, d, d, op_id),
                             SPINE_REDUCE_KERNEL(spe_reduce_quantize_nc, int8_t, int8_t, ReduceOp::ReduceSum)) :
                  BindReduce(artifacts::SelectSpeReduceQuantizeCnNs(arch, d, d, op_id),
                             SPINE_REDUCE_KERNEL(spe_reduce_quantize_cn, int8_t, int8_t, ReduceOp::ReduceSum));
}

#undef SPINE_REDUCE_KERNEL
}  // namespace detail

namespace {
namespace sk = mlir::speir::spekernel;
using detail::ReduceLayout;
using detail::ReduceOp;

class ReductionDispatch final : public ComputeDispatch {
  public:
    ReductionDispatch(const OperatorItem &                 item,
                      const std::vector<SpineTensorInfo> & inputs,
                      const SpineTensorInfo &              output,
                      const NativeKernelOptions &          options) :
        axes_(item.GetIntsAttribute("axis")),
        keep_(item.GetBoolAttribute("keepdim", false)),
        selection_(SelectKernels(item, inputs, output.dtype, options.arch)) {}

    std::string_view Name() const override { return selection_.int8_path ? "reduce_int8" : "reduce"; }

  private:
    struct Selection {
        bool                            int8_path{};
        detail::ReduceFunction          nc{}, cn{}, gathered{};
        detail::QuantizedReduceFunction quantized_nc{}, quantized_cn{};
        float                           input_scale{ 1 }, output_scale{ 1 };
        int32_t                         input_zero{}, output_zero{};
        sk::spe_memcpy_function_def     copy{};
        detail::Cast2DFunction          decode{}, encode{};
    };

    static Selection SelectKernels(const OperatorItem &                 item,
                                   const std::vector<SpineTensorInfo> & inputs,
                                   DLDataType                           dtype,
                                   uint64_t                             arch) {
        Selection  selected;
        const auto op = static_cast<ReduceOp>(cinn::backends::SpeKernelReduceOpId(item.OpType()));
        SPINE_EXPECT(op == ReduceOp::ReduceMean || op == ReduceOp::ReduceMax || op == ReduceOp::ReduceSum ||
                         op == ReduceOp::ReduceL2,
                     "unknown reduction kind");
        const bool is_quantized = dtype == core::dtype::kInt8 &&
                                  (op == ReduceOp::ReduceSum || op == ReduceOp::ReduceMean) &&
                                  (item.GetStringAttribute("precision") == "int8" || inputs.size() == 5);
        if (is_quantized) {
            ValidateDataSlots(item, 5);
            for (size_t slot = 1; slot < 5; ++slot) {
                SPINE_EXPECT(item.IsConstantInput(slot) && item.GetInput(slot).data &&
                                 inputs[slot].dtype == (slot % 2 ? core::dtype::kFloat32 : core::dtype::kInt8) &&
                                 (inputs[slot].shape.empty() || inputs[slot].shape == core::SpineDims{ 1 }),
                             "INT8 reduction requires immutable scalar encodings");
            }
            selected.input_scale  = *static_cast<const float *>(item.GetInput(1).data);
            selected.output_scale = *static_cast<const float *>(item.GetInput(3).data);
            selected.input_zero   = *static_cast<const int8_t *>(item.GetInput(2).data);
            selected.output_zero  = *static_cast<const int8_t *>(item.GetInput(4).data);
            SPINE_EXPECT(std::isfinite(selected.input_scale) && selected.input_scale > 0 &&
                             std::isfinite(selected.output_scale) && selected.output_scale > 0,
                         "INT8 reduction requires positive finite scales");
            selected.quantized_nc = detail::SelectQuantizedReduce(arch, dtype, op, ReduceLayout::kNC);
            selected.quantized_cn = detail::SelectQuantizedReduce(arch, dtype, op, ReduceLayout::kCN);
        } else {
            selected.nc       = detail::SelectReduce(arch, dtype, op, ReduceLayout::kNC);
            selected.cn       = detail::SelectReduce(arch, dtype, op, ReduceLayout::kCN);
            selected.gathered = dtype == core::dtype::kFloat16 ?
                                    detail::SelectReduce(arch, core::dtype::kFloat32, op, ReduceLayout::kCN) :
                                    selected.cn;
        }
        selected.int8_path = is_quantized || (dtype == core::dtype::kInt8 && op == ReduceOp::ReduceMax);
        selected.copy      = sk::get_spe_memcpy_function(arch);
        if (dtype == core::dtype::kFloat16) {
            selected.decode = detail::SelectCast2D(arch, dtype, core::dtype::kFloat32);
            selected.encode = detail::SelectCast2D(arch, core::dtype::kFloat32, dtype);
        }
        SPINE_EXPECT(
            ((selected.nc && selected.cn && selected.gathered) || (selected.quantized_nc && selected.quantized_cn)) &&
                selected.copy,
            "reduction kernels unavailable");
        return selected;
    }

  public:
    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, selection_.quantized_nc ? 5 : 1);
        SPINE_EXPECT(item.GetIntsAttribute("axis") == axes_ && item.GetBoolAttribute("keepdim", false) == keep_,
                     "reduction redispatch changed its immutable contract");
        input_  = detail::Layout(inputs[0]);
        output_ = detail::Layout(output);
        logical_strides_.resize(input_.shape.size());
        int64_t logical_pitch = 1;
        for (size_t axis = input_.shape.size(); axis-- > 0;) {
            logical_strides_[axis] = logical_pitch;
            logical_pitch          = detail::Multiply(logical_pitch, input_.shape[axis]);
        }
        reduced_.clear();
        retained_.clear();
        auto normalized = axes_;
        if (normalized.empty()) {
            normalized.resize(input_.shape.size());
            std::iota(normalized.begin(), normalized.end(), 0);
        }
        for (auto & axis : normalized) {
            if (axis < 0) {
                axis += int64_t(input_.shape.size());
            }
            SPINE_EXPECT(axis >= 0 && axis < int64_t(input_.shape.size()), "reduction axis outside rank");
        }
        std::sort(normalized.begin(), normalized.end());
        SPINE_EXPECT(std::adjacent_find(normalized.begin(), normalized.end()) == normalized.end(),
                     "duplicate reduction axis");
        core::SpineDims expected;
        reduction_count_ = 1;
        for (size_t axis = 0; axis < input_.shape.size(); ++axis) {
            if (std::binary_search(normalized.begin(), normalized.end(), int64_t(axis))) {
                SPINE_EXPECT(input_.shape[axis] > 0, "empty reduction domain");
                reduced_.push_back(axis);
                reduction_count_ = detail::Multiply(reduction_count_, input_.shape[axis]);
                if (keep_) {
                    expected.push_back(1);
                }
            } else {
                retained_.push_back(axis);
                expected.push_back(input_.shape[axis]);
            }
        }
        SPINE_EXPECT(!selection_.quantized_nc || reduction_count_ <= INT64_MAX / 255,
                     "INT8 reduction sum overflows int64");
        SPINE_EXPECT(output.shape == expected, "reduction output shape mismatch");
        workers_   = options.workers;
        affine_    = !reduced_.empty();
        inner_     = 1;
        row_pitch_ = input_.element_bytes;
        if (affine_) {
            row_pitch_   = input_.strides[reduced_.back()];
            int64_t rows = 1;
            for (size_t i = reduced_.size(); i-- > 0;) {
                const auto axis = reduced_[i];
                affine_ &= (i + 1 == reduced_.size() || reduced_[i + 1] == axis + 1) &&
                           input_.strides[axis] == detail::Multiply(rows, row_pitch_);
                rows = detail::Multiply(rows, input_.shape[axis]);
            }
            for (size_t axis = reduced_.back() + 1; axis < input_.shape.size(); ++axis) {
                inner_ = detail::Multiply(inner_, input_.shape[axis]);
            }
        }
        // A contiguous suffix forms [c,n] for both plain and quantized reductions.
        trailing_ = affine_ && inner_ == 1 && row_pitch_ == input_.element_bytes;
        if (trailing_) {
            row_pitch_ = detail::Multiply(reduction_count_, input_.element_bytes);
        }
        const int64_t scratch_elem_bytes =
            selection_.decode ? static_cast<int64_t>(sizeof(float)) : input_.element_bytes;
        worker_bytes_ =
            affine_ || !output_.count ? 0 : detail::Align(detail::Multiply(reduction_count_, scratch_elem_bytes));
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
                         "reduction requires distinct output storage");
        }
        const auto begin = detail::PartitionStart(output_.count, worker_id, worker_num);
        const auto end   = detail::PartitionStart(output_.count, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (affine_) {
            const auto plain     = trailing_ ? selection_.cn : selection_.nc;
            const auto quantized = trailing_ ? selection_.quantized_cn : selection_.quantized_nc;
            for (auto position = begin; position < end;) {
                const auto logical = InputIndex(position);
                const auto base    = input_.Offset(logical);
                int64_t    channels;
                if (trailing_) {
                    const auto out_run  = output_.Run(position, end);
                    const auto in_elems = input_.Run(logical, logical + detail::Multiply(out_run, reduction_count_));
                    channels            = std::max<int64_t>(1, std::min(out_run, in_elems / reduction_count_));
                } else {
                    const auto remaining = std::min(end - position, inner_ - position % inner_);
                    channels             = std::min({ remaining, output_.Run(position, position + remaining),
                                                      input_.Run(logical, logical + remaining) });
                }
                if (quantized) {
                    quantized(input, base, { row_pitch_, 1 }, output, output_.Offset(position), { 1, 1 }, channels,
                              reduction_count_, selection_.input_scale, selection_.input_zero, selection_.output_scale,
                              selection_.output_zero);
                } else {
                    plain(input, base, { row_pitch_, input_.element_bytes }, output, output_.Offset(position),
                          { output_.element_bytes, output_.element_bytes }, channels, reduction_count_);
                }
                position += channels;
            }
            return;
        }
        SPINE_EXPECT(workspace, "reduction requires external gather workspace");
        auto * scratch = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        for (auto position = begin; position < end; ++position) {
            const auto base = input_.Offset(InputIndex(position));
            for (int64_t index = 0; index < reduction_count_; ++index) {
                auto coordinate = index, offset = base;
                for (size_t i = reduced_.size(); i-- > 0;) {
                    const auto axis = reduced_[i];
                    offset += (coordinate % input_.shape[axis]) * input_.strides[axis];
                    coordinate /= input_.shape[axis];
                }
                if (selection_.decode) {
                    selection_.decode(input, offset, input_.element_bytes, scratch, index * sizeof(float),
                                      sizeof(float), 1, 1);
                } else {
                    selection_.copy(scratch + index * input_.element_bytes,
                                    static_cast<const uint8_t *>(input) + offset, input_.element_bytes);
                }
            }
            if (selection_.quantized_cn) {
                selection_.quantized_cn(scratch, 0, { reduction_count_, 1 }, output, output_.Offset(position), { 1, 1 },
                                        1, reduction_count_, selection_.input_scale, selection_.input_zero,
                                        selection_.output_scale, selection_.output_zero);
                continue;
            }
            if (selection_.encode) {
                float value;
                selection_.gathered(scratch, 0,
                                    { detail::Multiply(reduction_count_, static_cast<int64_t>(sizeof(float))),
                                      static_cast<int64_t>(sizeof(float)) },
                                    &value, 0, { sizeof(float), sizeof(float) }, 1, reduction_count_);
                selection_.encode(&value, 0, sizeof(float), output, output_.Offset(position), output_.element_bytes, 1,
                                  1);
                continue;
            }
            selection_.gathered(
                scratch, 0, { detail::Multiply(reduction_count_, input_.element_bytes), input_.element_bytes }, output,
                output_.Offset(position), { output_.element_bytes, output_.element_bytes }, 1, reduction_count_);
        }
    }

  private:
    int64_t InputIndex(int64_t output_index) const {
        int64_t offset = 0;
        for (size_t i = retained_.size(); i-- > 0;) {
            const auto axis = retained_[i];
            offset += (output_index % input_.shape[axis]) * logical_strides_[axis];
            output_index /= input_.shape[axis];
        }
        return offset;
    }

    const core::SpineDims axes_;
    const bool            keep_;
    const Selection       selection_;

    core::SpineDims     logical_strides_;
    bool                affine_{ false }, trailing_{ false };
    std::vector<size_t> reduced_, retained_;
    TensorLayout        input_, output_;
    int64_t             reduction_count_{ 1 }, row_pitch_{ 0 }, inner_{ 1 }, workers_{ 1 }, worker_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateReduceDispatch(const OperatorItem &                 item,
                                                      const std::vector<SpineTensorInfo> & inputs,
                                                      const SpineTensorInfo &              output,
                                                      const NativeKernelOptions &          options) {
    return std::make_unique<ReductionDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
