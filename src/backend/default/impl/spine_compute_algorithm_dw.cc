// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"

namespace spacemit::operator_impl {
namespace {
namespace sk        = mlir::speir::spekernel;
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

template <typename T> constexpr int DwEpilogue() {
    return ext::DepthwiseEpilogue(std::is_same_v<T, int8_t>);
}

template <typename T>
using DwKernel = decltype(&sk::scalar::spe_conv2d_dw_nc<T, 32, 3, 3, 1, 1, 1, 1, DwEpilogue<T>()>);

template <typename T> using DwCommonKernel = decltype(&sk::scalar::spe_conv2d_dw_nc_common<T, 32, DwEpilogue<T>()>);

template <typename T, int NB> DwCommonKernel<T> DwCommonArtifact(artifacts::SpeKernelArch arch) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (arch == artifacts::SpeKernelArch::kRvv) {
        return sk::rvv::spe_conv2d_dw_nc_common<T, NB, DwEpilogue<T>()>;
    }
#endif
    SPINE_EXPECT(arch == artifacts::SpeKernelArch::kScalar, "depthwise common artifact unavailable");
    return sk::scalar::spe_conv2d_dw_nc_common<T, NB, DwEpilogue<T>()>;
}

template <typename T> DwCommonKernel<T> SelectDwCommon(artifacts::SpeKernelArch arch, int64_t nb) {
    switch (nb) {
        case 16:
            return DwCommonArtifact<T, 16>(arch);
        case 32:
            return DwCommonArtifact<T, 32>(arch);
        case 64:
            return DwCommonArtifact<T, 64>(arch);
        case 128:
            return DwCommonArtifact<T, 128>(arch);
        default:
            SPINE_THROW_INVALID_ARGUMENT("depthwise NB must be 16, 32, 64 or 128");
    }
}

template <typename T, int NB, int K, int S, int Dil> DwKernel<T> DwArtifact(artifacts::SpeKernelArch arch) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (arch == artifacts::SpeKernelArch::kRvv) {
        return sk::rvv::spe_conv2d_dw_nc<T, NB, K, K, S, S, Dil, Dil, DwEpilogue<T>()>;
    }
#endif
    SPINE_EXPECT(arch == artifacts::SpeKernelArch::kScalar, "depthwise artifact unavailable");
    return sk::scalar::spe_conv2d_dw_nc<T, NB, K, K, S, S, Dil, Dil, DwEpilogue<T>()>;
}

template <typename T, int NB> DwKernel<T> SelectDw(artifacts::SpeKernelArch arch, const ConvKernelConfig & config) {
    const auto k = config.kernel[0], s = config.strides[0], d = config.dilations[0];
    if (config.kernel[1] != k || config.strides[1] != s || config.dilations[1] != d) {
        SPINE_THROW_INVALID_ARGUMENT("unsupported asymmetric depthwise geometry");
    }
    if (k == 3 && s == 1 && d == 1) {
        return DwArtifact<T, NB, 3, 1, 1>(arch);
    }
    if (k == 3 && s == 2 && d == 1) {
        return DwArtifact<T, NB, 3, 2, 1>(arch);
    }
    if (k == 5 && s == 1 && d == 1) {
        return DwArtifact<T, NB, 5, 1, 1>(arch);
    }
    if (k == 5 && s == 2 && d == 1) {
        return DwArtifact<T, NB, 5, 2, 1>(arch);
    }
    if (k == 7 && s == 1 && d == 1) {
        return DwArtifact<T, NB, 7, 1, 1>(arch);
    }
    if (k == 3 && s == 1 && d == 2) {
        return DwArtifact<T, NB, 3, 1, 2>(arch);
    }
    SPINE_THROW_INVALID_ARGUMENT("unsupported depthwise geometry");
}

template <typename T> class SpineAlgorithmDepthwiseDispatch final : public ComputeDispatch {
  public:
    SpineAlgorithmDepthwiseDispatch(const OperatorItem &                 item,
                                    const std::vector<SpineTensorInfo> & inputs,
                                    const SpineTensorInfo &              output,
                                    const NativeKernelOptions &          options) :
        config_(detail::AlgorithmConvConfig(item)),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")) {
        detail::ValidateOptions(options);
        if (inputs.size() < 6 || inputs[0].shape.size() != 4 || output.shape.size() != 4 ||
            config_.kernel.size() != 2 || item.GetIntAttribute("epilogue") != DwEpilogue<T>()) {
            SPINE_THROW_INVALID_ARGUMENT("invalid Stage2 depthwise contract");
        }
        if (!artifacts::IsDepthwiseChannelBlock(config_.nb)) {
            SPINE_THROW_INVALID_ARGUMENT("depthwise NB must be 16, 32, 64 or 128");
        }
        const SpineArchInfoDef arch{ options.arch };
        if (arch.fields.core_ext_info.fields.rvv && options.vector_bits > 0 &&
            config_.nb > artifacts::DepthwiseLmul2Capacity(options.vector_bits, sizeof(T) * 8)) {
            SPINE_THROW_INVALID_ARGUMENT("depthwise NB exceeds the device LMUL=2 capacity");
        }
        channels_ = inputs[0].shape[3];
        blocks_   = detail::CeilDivide(channels_, config_.nb);
        if (channels_ <= 0 ||
            inputs[1].shape != core::SpineDims{ blocks_, config_.kernel[0], config_.kernel[1], config_.nb }) {
            SPINE_THROW_INVALID_ARGUMENT("depthwise weight must retain NC/KH/KW/NB packing");
        }
        if (item.HasInput(5) && detail::Product(inputs[5].shape) < detail::Multiply(blocks_, config_.nb)) {
            SPINE_THROW_INVALID_ARGUMENT("depthwise pad must cover padded channels");
        }
        epilogue_.Initialize(item, inputs, channels_, 1, config_.nb);
        row_count_       = detail::Add(detail::Multiply(config_.kernel[0] - 1, config_.dilations[0]), 1);
        const auto dtype = std::is_same_v<T, float>  ? artifacts::SpeKernelDType::kFloat32 :
                           std::is_same_v<T, int8_t> ? artifacts::SpeKernelDType::kInt8 :
                                                       artifacts::SpeKernelDType::kFloat16;
        const bool fixed = artifacts::SupportsSpeConv2dDwNcV2(
            int(dtype), config_.nb, config_.kernel[0], config_.kernel[1], config_.strides[0], config_.strides[1],
            config_.dilations[0], config_.dilations[1], DwEpilogue<T>());
        if (fixed) {
            const auto ns = artifacts::SelectSpeConv2dDwNcV2Ns(
                options.arch, int(dtype), config_.nb, config_.kernel[0], config_.kernel[1], config_.strides[0],
                config_.strides[1], config_.dilations[0], config_.dilations[1], DwEpilogue<T>());
            switch (config_.nb) {
                case 16:
                    kernel_ = SelectDw<T, 16>(ns.arch, config_);
                    break;
                case 32:
                    kernel_ = SelectDw<T, 32>(ns.arch, config_);
                    break;
                case 64:
                    kernel_ = SelectDw<T, 64>(ns.arch, config_);
                    break;
                case 128:
                    kernel_ = SelectDw<T, 128>(ns.arch, config_);
                    break;
                default:
                    SPINE_THROW_INVALID_ARGUMENT("depthwise NB must be 16, 32, 64 or 128");
            }
        } else {
            const auto ns =
                artifacts::SelectSpeConv2dDwNcCommonNs(options.arch, int(dtype), config_.nb, DwEpilogue<T>());
            common_kernel_ = SelectDwCommon<T>(ns.arch, config_.nb);
        }
    }

    std::string_view Name() const override { return std::is_same_v<T, int8_t> ? "conv_dw_int8" : "conv_dw"; }

    size_t WorkspaceBytes() const override { return size_t(detail::Multiply(worker_bytes_, workers_)); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        const auto config = detail::AlgorithmConfigForShape(item, inputs.at(0));
        if (inputs[0].shape.size() != 4 || output.shape.size() != 4 || inputs[0].shape[3] != channels_ ||
            output.shape[3] != channels_ || inputs[0].shape[0] != output.shape[0] ||
            item.GetIntAttribute("epilogue") != epilogue_.flags ||
            padding_algorithm_ != item.GetStringAttribute("padding_algorithm", "EXPLICIT") ||
            !detail::SameAlgorithmConfig(config_, config, detail::AlgorithmRuntimePadding(item))) {
            SPINE_THROW_INVALID_ARGUMENT("depthwise redispatch changes immutable selection");
        }
        epilogue_.CheckPreparedOperands(inputs, output);
        TensorBytes(inputs[0]);
        TensorBytes(output);
        for (size_t d = 0; d < 2; ++d) {
            const auto effective = detail::Add(detail::Multiply(config.kernel[d] - 1, config.dilations[d]), 1);
            const auto padded =
                detail::Add(detail::Add(inputs[0].shape[d + 1], config.paddings[d]), config.paddings[d + 2]);
            const auto expected = padded < effective ? 0 : (padded - effective) / config.strides[d] + 1;
            if (output.shape[d + 1] != expected) {
                SPINE_THROW_INVALID_ARGUMENT("depthwise output shape mismatch");
            }
        }
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        ph_            = config.paddings[0];
        pw_            = config.paddings[1];
        workers_       = options.workers;
        tasks_         = detail::Multiply(detail::Multiply(inputs[0].shape[0], output.shape[1]), blocks_);
        rows_bytes_    = detail::Align(detail::Multiply(row_count_, sizeof(void *)));
        worker_bytes_  = detail::Align(detail::Add(rows_bytes_, epilogue_.MetadataBytes()));
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const auto & in    = input_layout_.shape;
        const auto & out   = output_layout_.shape;
        const auto   begin = detail::PartitionStart(tasks_, worker_id, worker_num),
                   end     = detail::PartitionStart(tasks_, worker_id + 1, worker_num);
        if (begin == end || out[2] == 0) {
            return;
        }
        SPINE_EXPECT(workspace && detail::BufferData(inputs[0]) && detail::BufferData(outputs[0]) &&
                         detail::BufferData(inputs[1]) && detail::BufferData(inputs[5]),
                     "missing depthwise binding/preparation");
        auto *  scratch  = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        auto ** rows     = reinterpret_cast<const T **>(scratch);
        void *  metadata = scratch + rows_bytes_;
        epilogue_.CopyGroup(metadata, 0, inputs);
        for (auto task = begin; task < end; ++task) {
            const auto block = task % blocks_, channel = block * config_.nb;
            const auto row = task / blocks_ % out[1], batch = task / blocks_ / out[1];
            const auto top = row * config_.strides[0] - ph_;
            for (int64_t h = 0; h < row_count_; ++h) {
                const auto y = top + h;
                rows[h]      = y >= 0 && y < in[1] ?
                                   static_cast<const T *>(detail::BufferData(inputs[0])) +
                                  (batch * input_layout_.strides[0] + y * input_layout_.strides[1]) / sizeof(T) +
                                  channel :
                                   nullptr;
            }
            auto   ep         = epilogue_.Bind(inputs, channel, config_.nb, metadata);
            auto * weight_ptr = static_cast<T *>(detail::BufferData(inputs[1])) +
                                block * config_.kernel[0] * config_.kernel[1] * config_.nb;
            auto * out_ptr = static_cast<T *>(detail::BufferData(outputs[0])) +
                             (batch * output_layout_.strides[0] + row * output_layout_.strides[1]) / sizeof(T) +
                             channel;
            const auto live_cin = std::min(config_.nb, channels_ - channel);
            auto *     pad_ptr  = static_cast<T *>(detail::BufferData(inputs[5])) + channel;
            if (kernel_ != nullptr) {
                kernel_(rows, weight_ptr, out_ptr, row_count_, pw_, pw_ + in[2], input_layout_.strides[2] / sizeof(T),
                        live_cin, 1, out[2], output_layout_.strides[1] / sizeof(T),
                        output_layout_.strides[2] / sizeof(T), &ep, pad_ptr);
            } else {
                common_kernel_(rows, weight_ptr, out_ptr, row_count_, pw_, pw_ + in[2],
                               input_layout_.strides[2] / sizeof(T), live_cin, 1, out[2],
                               output_layout_.strides[1] / sizeof(T), output_layout_.strides[2] / sizeof(T),
                               config_.kernel[0], config_.kernel[1], config_.strides[0], config_.strides[1],
                               config_.dilations[0], config_.dilations[1], &ep, pad_ptr);
            }
        }
    }

  private:
    const ConvKernelConfig    config_;
    const std::string         padding_algorithm_;
    detail::AlgorithmEpilogue epilogue_;
    DwKernel<T>               kernel_{};
    DwCommonKernel<T>         common_kernel_{};
    int64_t                   channels_{}, blocks_{}, row_count_{};

    TensorLayout input_layout_, output_layout_;
    int64_t      ph_{}, pw_{}, workers_{}, tasks_{}, rows_bytes_{}, worker_bytes_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateAlgorithmDepthwiseDispatch(const OperatorItem &                 item,
                                                                  const std::vector<SpineTensorInfo> & inputs,
                                                                  const SpineTensorInfo &              output,
                                                                  const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() >= 6 && inputs[1].dtype == inputs[0].dtype && output.dtype == inputs[0].dtype &&
                     (!item.HasInput(5) || inputs[5].dtype == inputs[0].dtype),
                 "depthwise activation, weight, padding and output types must match");
    switch (core::DTypeKey(inputs[0].dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return std::make_unique<SpineAlgorithmDepthwiseDispatch<float>>(item, inputs, output, options);
        case core::DTypeKey(core::dtype::kFloat16):
            return std::make_unique<SpineAlgorithmDepthwiseDispatch<_spe_fp16_>>(item, inputs, output, options);
        case core::DTypeKey(core::dtype::kInt8):
            return std::make_unique<SpineAlgorithmDepthwiseDispatch<int8_t>>(item, inputs, output, options);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported Stage2 depthwise dtype");
    }
}
}  // namespace spacemit::operator_impl
