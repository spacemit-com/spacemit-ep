// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_reduction.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_reduce_kernels.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"

namespace spacemit::operator_impl {
namespace ext       = mlir::speir::spekernel_ext;
namespace sk        = mlir::speir::spekernel;
namespace artifacts = cinn::backends;

namespace {
using Arch       = artifacts::SpeKernelArch;
using MVFunction = decltype(&ext::scalar::spe_mv<float, float, float, 1, 1, EPILOGUE_TYPE_NONE, false>);

sk::spe_unary_config ActivationConfig(const std::string & kind) {
    sk::spe_unary_config config{};
    if (kind == "relu") {
        config.op = sk::spe_unary_op::Relu;
    } else if (kind == "sigmoid") {
        config.op = sk::spe_unary_op::Sigmoid;
    } else if (kind == "swish") {
        config.op                     = sk::spe_unary_op::Swish;
        config.parameters.Swish.alpha = 1.f;
    } else {
        SPINE_THROW_INVALID_ARGUMENT("unsupported Default SE activation: {}", kind);
    }
    return config;
}

// Packing belongs to the shared prerun sequence. Kernel selection consumes
// that layout as-is; the transposed inner pack has a separate RVV contract.
template <typename T, int NB, int KB> MVFunction SelectMV(Arch arch) {
#ifdef SPINE_OPERATOR_IMPL_HAS_IME2
    if constexpr (std::is_same_v<T, _spe_fp16_>) {
        if (arch == Arch::kIme2) {
            return ext::ime2::spe_mv<T, T, T, NB, KB, EPILOGUE_TYPE_NONE, false>;
        }
    }
#endif
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if constexpr (NB == 1 && KB == 1) {
        if (arch == Arch::kRvv) {
            return ext::rvv::spe_mv<T, T, T, NB, KB, EPILOGUE_TYPE_NONE, false>;
        }
    }
#endif
    SPINE_EXPECT(arch == Arch::kScalar, "Default SE matrix-vector artifact unavailable");
    return ext::scalar::spe_mv<T, T, T, NB, KB, EPILOGUE_TYPE_NONE, false>;
}

template <typename T> MVFunction SelectPermutedMV(Arch arch) {
    constexpr int NB = std::is_same_v<T, float> ? 16 : 32;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (arch == Arch::kRvv) {
        return ext::rvv::spe_mv<T, T, T, NB, 8, EPILOGUE_TYPE_NONE, true>;
    }
#endif
    SPINE_EXPECT(arch == Arch::kScalar, "Default SE permuted MV artifact unavailable");
    return ext::scalar::spe_mv<T, T, T, NB, 8, EPILOGUE_TYPE_NONE, true>;
}

class SpineSEModuleDispatch final : public ComputeDispatch {
  public:
    SpineSEModuleDispatch(const OperatorItem &                 item,
                          const std::vector<SpineTensorInfo> & inputs,
                          const SpineTensorInfo &              output,
                          DLDataType                           compute_dtype,
                          const NativeKernelOptions &          options) :
        quantized_(output.dtype == core::dtype::kInt8),
        hidden_(item.GetIntAttribute("c0")),
        channels_(item.GetIntAttribute("c1")),
        nb_(compute_dtype == core::dtype::kFloat32 ? 16 : 32),
        activation0_(item.GetStringAttribute("activation0", "swish")),
        activation1_(item.GetStringAttribute("activation1", "sigmoid")),
        packed_(inputs.at(1).shape.size() == 5),
        perm_inner_(packed_ && inputs[1].shape[3] == 8),
        bytes_(core::DTypeBytes(compute_dtype)) {
        physical_.Initialize(output.dtype, options.arch, compute_dtype);
        if (quantized_) {
            for (size_t i = 0; i < 3; ++i) {
                const size_t slot = 5 + 2 * i;
                SPINE_EXPECT(item.IsConstantInput(slot) && item.IsConstantInput(slot + 1) &&
                                 inputs[slot].shape == inputs[slot + 1].shape &&
                                 (inputs[slot].shape.empty() || inputs[slot].shape == core::SpineDims{ 1 }) &&
                                 item.GetInput(slot).data && item.GetInput(slot + 1).data,
                             "Default SE requires immutable per-tensor F32/I8 encoding");
                scales_[i] = *static_cast<const float *>(item.GetInput(slot).data);
                zeros_[i]  = *static_cast<const int8_t *>(item.GetInput(slot + 1).data);
                SPINE_EXPECT(std::isfinite(scales_[i]) && scales_[i] > 0 && std::isfinite(1.f / scales_[i]),
                             "Default SE requires finite positive scales");
            }
        }
        SPINE_EXPECT(hidden_ > 0 && channels_ > 0, "Default SE requires positive FC dimensions");
        SPINE_EXPECT(!packed_ || perm_inner_ || compute_dtype == core::dtype::kFloat16,
                     "Default SE packed FP32 weights require the permuted layout");
        const int  id = static_cast<int>(compute_dtype == core::dtype::kFloat32 ? artifacts::SpeKernelDType::kFloat32 :
                                                                                  artifacts::SpeKernelDType::kFloat16);
        const auto mv = artifacts::SelectSpeMvNs(options.arch, id, id, id, EPILOGUE_TYPE_NONE, packed_ ? nb_ : 1,
                                                 packed_ ? 8 : 1, perm_inner_)
                            .arch;
        if (compute_dtype == core::dtype::kFloat32) {
            mv_ = packed_ ? SelectPermutedMV<float>(mv) : SelectMV<float, 1, 1>(mv);
        } else {
            mv_ = perm_inner_ ? SelectPermutedMV<_spe_fp16_>(mv) :
                  packed_     ? SelectMV<_spe_fp16_, 32, 8>(mv) :
                                SelectMV<_spe_fp16_, 1, 1>(mv);
        }
        config0_ = ActivationConfig(activation0_);
        config1_ = ActivationConfig(activation1_);
        unary0_  = detail::SelectUnary2D(options.arch, compute_dtype, config0_.op);
        unary1_  = detail::SelectUnary2D(options.arch, compute_dtype, config1_.op);
        if (quantized_) {
            quantized_reduce_ = detail::SelectQuantizedReduce(options.arch, compute_dtype, detail::ReduceOp::ReduceMean,
                                                              detail::ReduceLayout::kNC);
            quantize_         = detail::SelectQuantize2D(options.arch, core::dtype::kFloat16, core::dtype::kInt8);
            quantized_multiply_ = detail::SelectBinaryInt8_2D(options.arch, sk::spe_binary_op::MUL);
        } else {
            reduce_   = detail::SelectReduce(options.arch, compute_dtype, detail::ReduceOp::ReduceMean,
                                             detail::ReduceLayout::kNC);
            multiply_ = detail::SelectBinary2D(options.arch, compute_dtype, sk::spe_binary_op::MUL);
        }
    }

    std::string_view Name() const override { return "se_module"; }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(item.GetIntAttribute("c0") == hidden_ && item.GetIntAttribute("c1") == channels_ &&
                         item.GetStringAttribute("activation0", "swish") == activation0_ &&
                         item.GetStringAttribute("activation1", "sigmoid") == activation1_ &&
                         item.GetStringAttribute("data_format", "NHWC") == "NHWC" &&
                         item.GetStringAttribute("precision", "float") == (quantized_ ? "int8" : "float"),
                     "Default SE redispatch must preserve its NHWC kernel contract");
        SPINE_EXPECT(inputs[0].shape == output.shape && output.shape.size() == 4 && output.shape[3] == channels_,
                     "Default SE input/output geometry mismatch");
        for (size_t i = 1; i < 5; ++i) {
            TensorBytes(inputs[i]);
        }
        for (int slot : { 1, 3 }) {
            const auto            m = slot == 1 ? hidden_ : channels_, k = slot == 1 ? channels_ : hidden_;
            const core::SpineDims expected =
                packed_ ? core::SpineDims{ 1, detail::CeilDivide(m, nb_), detail::CeilDivide(k, 8),
                                           perm_inner_ ? 8 : nb_, perm_inner_ ? nb_ : 8 } :
                          core::SpineDims{ m, k, 1, 1 };
            SPINE_EXPECT(inputs[slot].shape == expected && inputs[slot + 1].shape == core::SpineDims{ m },
                         "Default SE FC parameter layout mismatch");
        }
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        batch_         = output.shape[0];
        spatial_       = detail::Multiply(output.shape[1], output.shape[2]);
        SPINE_EXPECT(spatial_ > 0, "Default SE cannot average an empty spatial plane");
        workers_          = options.workers;
        hidden_offset_    = detail::Align(detail::Multiply(channels_, bytes_));
        gate_offset_      = detail::Add(hidden_offset_, detail::Align(detail::Multiply(hidden_, bytes_)));
        reduction_offset_ = detail::Add(gate_offset_, quantized_ ? detail::Align(channels_) : 0);
        worker_bytes_     = detail::Add(reduction_offset_, detail::PhysicalRowReduction::WorkspaceBytes(nb_));
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const auto begin = detail::PartitionStart(batch_, worker_id, worker_num);
        const auto end   = detail::PartitionStart(batch_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        auto *     vector        = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        auto *     hidden        = vector + hidden_offset_;
        auto *     gate          = vector + gate_offset_;
        const auto channel_bytes = channels_ * bytes_, hidden_bytes = hidden_ * bytes_;
        auto       config0 = config0_, config1 = config1_;
        for (auto batch = begin; batch < end; ++batch) {
            const auto offset = input_layout_.Offset(batch * spatial_ * channels_);
            if (input_layout_.RowRun(batch * spatial_, (batch + 1) * spatial_) == spatial_) {
                if (quantized_) {
                    quantized_reduce_(detail::BufferData(inputs[0]), offset, { input_layout_.RowStride(), 1 }, vector,
                                      0, { bytes_, bytes_ }, channels_, spatial_, scales_[0], zeros_[0], 1.f, 0);
                } else {
                    reduce_(detail::BufferData(inputs[0]), offset, { input_layout_.RowStride(), bytes_ }, vector, 0,
                            { bytes_, bytes_ }, channels_, spatial_);
                }
            } else {
                for (int64_t channel = 0; channel < channels_; channel += nb_) {
                    physical_.Run(detail::BufferData(inputs[0]), input_layout_, batch, spatial_, channels_, channel,
                                  std::min(nb_, channels_ - channel), true, vector + channel * bytes_,
                                  vector + reduction_offset_, scales_[0], zeros_[0]);
                }
            }
            mv_(vector, detail::BufferData(inputs[1]), detail::BufferData(inputs[2]), hidden, channels_, hidden_,
                nullptr);
            unary0_(hidden, 0, hidden_bytes, hidden, 0, hidden_bytes, 1, hidden_, &config0);
            mv_(hidden, detail::BufferData(inputs[3]), detail::BufferData(inputs[4]), vector, hidden_, channels_,
                nullptr);
            unary1_(vector, 0, channel_bytes, vector, 0, channel_bytes, 1, channels_, &config1);
            if (quantized_) {
                quantize_(vector, 0, channel_bytes, gate, 0, channels_, 1, channels_, scales_[1], zeros_[1]);
            }
            for (int64_t row = 0; row < spatial_;) {
                const auto position = batch * spatial_ + row;
                const auto stop     = (batch + 1) * spatial_;
                const auto length =
                    std::min(input_layout_.RowRun(position, stop), output_layout_.RowRun(position, stop));
                const auto logical = position * channels_;
                if (quantized_) {
                    quantized_multiply_(gate, 0, channels_, detail::BufferData(inputs[0]),
                                        input_layout_.Offset(logical), input_layout_.RowStride(),
                                        detail::BufferData(outputs[0]), output_layout_.Offset(logical),
                                        output_layout_.RowStride(), 1, channels_, length, channels_, scales_[1],
                                        zeros_[1], scales_[0], zeros_[0], scales_[2], zeros_[2]);
                } else {
                    multiply_(vector, 0, channel_bytes, detail::BufferData(inputs[0]), input_layout_.Offset(logical),
                              input_layout_.RowStride(), detail::BufferData(outputs[0]), output_layout_.Offset(logical),
                              output_layout_.RowStride(), 1, channels_, length, channels_);
                }
                row += length;
            }
        }
    }

  private:
    detail::PhysicalRowReduction    physical_;
    const bool                      quantized_;
    const int64_t                   hidden_, channels_, nb_;
    const std::string               activation0_, activation1_;
    const bool                      packed_, perm_inner_;
    const int64_t                   bytes_;
    MVFunction                      mv_{ nullptr };
    detail::ReduceFunction          reduce_{ nullptr };
    detail::QuantizedReduceFunction quantized_reduce_{ nullptr };
    detail::Quantize2DFunction      quantize_{ nullptr };
    detail::BinaryInt8_2DFunction   quantized_multiply_{ nullptr };
    std::array<float, 3>            scales_{ 1, 1, 1 };
    std::array<int32_t, 3>          zeros_{};
    detail::Unary2DFunction         unary0_{ nullptr }, unary1_{ nullptr };
    detail::Binary2DFunction        multiply_{ nullptr };
    sk::spe_unary_config            config0_{}, config1_{};

    TensorLayout input_layout_, output_layout_;
    int64_t batch_{}, spatial_{}, workers_{}, hidden_offset_{}, gate_offset_{}, reduction_offset_{}, worker_bytes_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateSEModuleDispatch(const OperatorItem &                 item,
                                                        const std::vector<SpineTensorInfo> & inputs,
                                                        const SpineTensorInfo &              output,
                                                        const NativeKernelOptions &          options) {
    const bool quantized     = output.dtype == core::dtype::kInt8;
    const auto compute_dtype = quantized ? core::dtype::kFloat16 : output.dtype;
    detail::FloatingType(compute_dtype);
    ValidateDataSlots(item, quantized ? 11 : 5);
    SPINE_EXPECT(inputs.size() >= (quantized ? 11 : 5) && inputs[0].dtype == output.dtype,
                 "Default SE requires matching input/output types");
    for (size_t slot = 1; slot < 5; ++slot) {
        SPINE_EXPECT(inputs[slot].dtype == compute_dtype, "Default SE weights and biases must use the compute dtype");
    }
    if (quantized) {
        for (size_t slot = 5; slot < 11; slot += 2) {
            SPINE_EXPECT(inputs[slot].dtype == core::dtype::kFloat32 && inputs[slot + 1].dtype == core::dtype::kInt8,
                         "Default SE requires F32/I8 encodings");
        }
    }
    return std::make_unique<SpineSEModuleDispatch>(item, inputs, output, compute_dtype, options);
}
}  // namespace spacemit::operator_impl
