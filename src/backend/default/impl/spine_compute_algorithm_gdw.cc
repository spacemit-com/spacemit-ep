// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace spacemit::operator_impl {
namespace {
namespace ext       = mlir::speir::spekernel_ext;
namespace sk        = mlir::speir::spekernel;
namespace artifacts = cinn::backends;

template <typename T> constexpr int GdwEpilogue() {
    return ext::DepthwiseEpilogue(std::is_same_v<T, int8_t>);
}

template <typename T> using GdwKernel = decltype(&sk::scalar::spe_conv2d_gdw_nc<T, 16, 2, GdwEpilogue<T>()>);

template <typename T, size_t NB, size_t Mult> GdwKernel<T> GdwArtifact(artifacts::SpeKernelArch arch) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (arch == artifacts::SpeKernelArch::kRvv) {
        return sk::rvv::spe_conv2d_gdw_nc<T, NB, Mult, GdwEpilogue<T>()>;
    }
#endif
    SPINE_EXPECT(arch == artifacts::SpeKernelArch::kScalar, "grouped depthwise artifact unavailable");
    return sk::scalar::spe_conv2d_gdw_nc<T, NB, Mult, GdwEpilogue<T>()>;
}

template <typename T, size_t NB> GdwKernel<T> SelectGdwMult(artifacts::SpeKernelArch arch, int64_t mult) {
    if (mult == 2) {
        return GdwArtifact<T, NB, 2>(arch);
    }
    if (mult == 4) {
        return GdwArtifact<T, NB, 4>(arch);
    }
    SPINE_THROW_INVALID_ARGUMENT("grouped depthwise multiplier must be 2 or 4");
}

template <typename T> GdwKernel<T> SelectGdw(artifacts::SpeKernelArch arch, int64_t nb, int64_t mult) {
    switch (nb) {
        case 16:
            return SelectGdwMult<T, 16>(arch, mult);
        case 32:
            return SelectGdwMult<T, 32>(arch, mult);
        case 64:
            if constexpr (!std::is_same_v<T, float>) {
                return SelectGdwMult<T, 64>(arch, mult);
            }
            SPINE_THROW_INVALID_ARGUMENT("grouped depthwise fp32 does not support NB=64");
        default:
            SPINE_THROW_INVALID_ARGUMENT("grouped depthwise NB must be 16, 32 or 64");
    }
}

template <typename T> class SpineAlgorithmGdwDispatch final : public ComputeDispatch {
  public:
    SpineAlgorithmGdwDispatch(const OperatorItem &                 item,
                              const std::vector<SpineTensorInfo> & inputs,
                              const SpineTensorInfo &              output,
                              const NativeKernelOptions &          options) :
        config_(detail::AlgorithmConvConfig(item)),
        multiplier_(item.GetIntAttribute("multiplier")),
        epilogue_flags_(item.GetIntAttribute("epilogue")),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")) {
        detail::ValidateOptions(options);
        SPINE_EXPECT(item.GetStringAttribute("data_format", "NHWC") == "NHWC",
                     "grouped depthwise requires NHWC data_format");
        SPINE_EXPECT(inputs.size() >= 6 && inputs[0].shape.size() == 4 && output.shape.size() == 4 &&
                         config_.kernel.size() == 2 && epilogue_flags_ == GdwEpilogue<T>(),
                     "invalid Stage2 grouped depthwise contract");
        SPINE_EXPECT(artifacts::IsGdwMultiplier(static_cast<int>(multiplier_)),
                     "grouped depthwise multiplier must be 2 or 4");
        SPINE_EXPECT(artifacts::IsGdwChannelBlock(static_cast<int>(config_.nb)),
                     "grouped depthwise NB must be 16, 32 or 64");
        const SpineArchInfoDef arch{ options.arch };
        if (arch.fields.core_ext_info.fields.rvv && options.vector_bits > 0 &&
            config_.nb > artifacts::GdwChannelCapacity(options.vector_bits, sizeof(T) * 8)) {
            SPINE_THROW_INVALID_ARGUMENT("grouped depthwise NB exceeds target capacity");
        }
        in_channels_  = inputs[0].shape[3];
        out_channels_ = detail::Multiply(in_channels_, multiplier_);
        blocks_       = detail::CeilDivide(in_channels_, config_.nb);
        SPINE_EXPECT(in_channels_ > 0 && output.shape[3] == out_channels_,
                     "grouped depthwise output channels must equal input channels * multiplier");
        const core::SpineDims expected_weight{ blocks_, config_.kernel[0], config_.kernel[1], multiplier_, config_.nb };
        SPINE_EXPECT(inputs[1].shape == expected_weight,
                     "grouped depthwise weight must retain [NC,KH,KW,M,NB] packing");
        has_pad_ = item.HasInput(5);
        if (has_pad_) {
            SPINE_EXPECT(detail::Product(inputs[5].shape) >= detail::Multiply(blocks_, config_.nb),
                         "grouped depthwise pad must cover padded input channels");
        }

        // Record fixed parameter shapes and validate prepared operands (bypassing
        // AlgorithmEpilogue::CopyGroup, which would truncate tail [M, NB] cols_sum).
        parameters_.resize(inputs.size());
        for (size_t i = 1; i < inputs.size(); ++i) {
            parameters_[i] = { inputs[i].dtype, inputs[i].shape };
            if (item.HasInput(i)) {
                SPINE_EXPECT(item.IsConstantInput(i) || i == 2, "grouped depthwise parameter {} must be prepared", i);
                TensorBytes(inputs[i]);
            }
        }
        const int64_t padded_out_channels = detail::Multiply(detail::Multiply(blocks_, multiplier_), config_.nb);
        has_bias_                         = item.HasInput(2);
        if (has_bias_) {
            const int64_t bias_elems = detail::Product(inputs[2].shape);
            SPINE_EXPECT(inputs[2].dtype == core::dtype::kFloat32 &&
                             (bias_elems == out_channels_ || bias_elems == padded_out_channels),
                         "grouped depthwise bias must be f32[out_channels]");
        }
        for (size_t slot : { size_t(3), size_t(4) }) {
            if (slot < inputs.size() && item.HasInput(slot)) {
                SPINE_EXPECT(detail::Product(inputs[slot].shape) == 1,
                             "grouped depthwise clip bound at {} must be scalar", slot);
                const auto dt = inputs[slot].dtype;
                SPINE_EXPECT(dt == core::dtype::kFloat32 || dt == core::dtype::kFloat16 || dt == core::dtype::kInt8 ||
                                 dt == core::dtype::kInt32,
                             "grouped depthwise clip bound dtype unsupported");
            }
        }
        has_min_ = inputs.size() > 3 && item.HasInput(3);
        has_max_ = inputs.size() > 4 && item.HasInput(4);
        if constexpr (std::is_same_v<T, int8_t>) {
            SPINE_EXPECT(inputs.size() >= 9 && item.HasInput(6) && item.HasInput(7) && item.HasInput(8),
                         "int8 grouped depthwise requires scale, col_sum and out_zp");
            const int64_t scale_elems = detail::Product(inputs[6].shape);
            SPINE_EXPECT(inputs[6].dtype == core::dtype::kFloat32 &&
                             (scale_elems == out_channels_ || scale_elems == padded_out_channels),
                         "int8 grouped depthwise scale must be f32[out_channels]");
            const core::SpineDims expected_colsum{ blocks_, detail::Multiply(multiplier_, config_.nb) };
            SPINE_EXPECT(inputs[7].dtype == core::dtype::kInt32 && inputs[7].shape == expected_colsum,
                         "int8 grouped depthwise col_sum must be i32[NC, M*NB]");
            SPINE_EXPECT(inputs[8].dtype == core::dtype::kInt8 && detail::Product(inputs[8].shape) == 1,
                         "int8 grouped depthwise out_zp must be scalar i8");
        } else {
            for (size_t slot : { size_t(6), size_t(7), size_t(8) }) {
                SPINE_EXPECT(slot >= inputs.size() || !item.HasInput(slot),
                             "float grouped depthwise cannot carry quantization parameters");
            }
        }

        row_count_       = detail::Add(detail::Multiply(config_.kernel[0] - 1, config_.dilations[0]), 1);
        const auto dtype = std::is_same_v<T, float>  ? artifacts::SpeKernelDType::kFloat32 :
                           std::is_same_v<T, int8_t> ? artifacts::SpeKernelDType::kInt8 :
                                                       artifacts::SpeKernelDType::kFloat16;
        const auto ns =
            artifacts::SelectSpeConv2dGdwNcNs(options.arch, static_cast<int>(dtype), static_cast<int>(config_.nb),
                                              static_cast<int>(multiplier_), static_cast<uint64_t>(epilogue_flags_));
        kernel_ = SelectGdw<T>(ns.arch, config_.nb, multiplier_);
    }

    std::string_view Name() const override { return std::is_same_v<T, int8_t> ? "conv_gdw_int8" : "conv_gdw"; }

    size_t WorkspaceBytes() const override { return static_cast<size_t>(detail::Multiply(worker_bytes_, workers_)); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        const auto config = detail::AlgorithmConfigForShape(item, inputs.at(0));
        SPINE_EXPECT(item.GetStringAttribute("data_format", "NHWC") == "NHWC" &&
                         item.GetIntAttribute("multiplier") == multiplier_ && inputs.size() == parameters_.size() &&
                         inputs[0].dtype == inputs[1].dtype && output.dtype == inputs[0].dtype &&
                         inputs[0].shape.size() == 4 && output.shape.size() == 4 &&
                         inputs[0].shape[3] == in_channels_ && output.shape[3] == out_channels_ &&
                         inputs[0].shape[0] == output.shape[0] && item.GetIntAttribute("epilogue") == epilogue_flags_ &&
                         padding_algorithm_ == item.GetStringAttribute("padding_algorithm", "EXPLICIT") &&
                         detail::SameAlgorithmConfig(config_, config, detail::AlgorithmRuntimePadding(item)),
                     "grouped depthwise redispatch changes immutable selection");
        for (size_t i = 1; i < inputs.size(); ++i) {
            SPINE_EXPECT(inputs[i].shape == parameters_[i].shape && inputs[i].dtype == parameters_[i].dtype,
                         "grouped depthwise redispatch changes prepared operand {}", i);
        }
        input_bytes_  = TensorBytes(inputs[0]);
        output_bytes_ = TensorBytes(output);
        for (size_t d = 0; d < 2; ++d) {
            const auto effective = detail::Add(detail::Multiply(config.kernel[d] - 1, config.dilations[d]), 1);
            const auto padded =
                detail::Add(detail::Add(inputs[0].shape[d + 1], config.paddings[d]), config.paddings[d + 2]);
            const auto expected = padded < effective ? 0 : (padded - effective) / config.strides[d] + 1;
            SPINE_EXPECT(output.shape[d + 1] == expected, "grouped depthwise output shape mismatch");
        }
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        SPINE_EXPECT(input_layout_.strides[3] == static_cast<int64_t>(sizeof(T)) &&
                         output_layout_.strides[3] == static_cast<int64_t>(sizeof(T)),
                     "grouped depthwise requires unit channel stride");
        for (int axis = 0; axis < 3; ++axis) {
            SPINE_EXPECT(input_layout_.strides[axis] % static_cast<int64_t>(sizeof(T)) == 0 &&
                             output_layout_.strides[axis] % static_cast<int64_t>(sizeof(T)) == 0,
                         "grouped depthwise tensor stride must be element-aligned");
        }
        ph_           = config.paddings[0];
        pw_           = config.paddings[1];
        workers_      = options.workers;
        tasks_        = detail::Multiply(detail::Multiply(inputs[0].shape[0], output.shape[1]), blocks_);
        worker_bytes_ = detail::Align(detail::Multiply(row_count_, sizeof(void *)));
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
        const void * in_buf  = detail::BufferData(inputs[0]);
        void *       out_buf = detail::BufferData(outputs[0]);
        void *       w_buf   = detail::BufferData(inputs[1]);
        void *       pad_buf = has_pad_ ? detail::BufferData(inputs[5]) : nullptr;
        SPINE_EXPECT(workspace && in_buf && out_buf && w_buf && (!has_pad_ || pad_buf),
                     "missing grouped depthwise binding/preparation");
        const auto src_addr = reinterpret_cast<uintptr_t>(in_buf);
        const auto dst_addr = reinterpret_cast<uintptr_t>(out_buf);
        SPINE_EXPECT(src_addr <= dst_addr ? dst_addr - src_addr >= input_bytes_ : src_addr - dst_addr >= output_bytes_,
                     "grouped depthwise input and output buffers must not overlap");

        float *   bias_base    = has_bias_ ? static_cast<float *>(detail::BufferData(inputs[2])) : nullptr;
        float *   scale_base   = nullptr;
        int32_t * colsum_base  = nullptr;
        int32_t   out_zp_value = 0;
        if (has_bias_) {
            SPINE_EXPECT(bias_base != nullptr, "missing grouped depthwise bias buffer");
        }
        if constexpr (std::is_same_v<T, int8_t>) {
            scale_base          = static_cast<float *>(detail::BufferData(inputs[6]));
            colsum_base         = static_cast<int32_t *>(detail::BufferData(inputs[7]));
            const auto * zp_ptr = static_cast<const int8_t *>(detail::BufferData(inputs[8]));
            SPINE_EXPECT(scale_base && colsum_base && zp_ptr, "missing int8 grouped depthwise quantization buffers");
            out_zp_value = static_cast<int32_t>(*zp_ptr);
        }

        const float clip_min = has_min_ ? ReadRequiredScalar(inputs, 3) : -std::numeric_limits<float>::infinity();
        const float clip_max = has_max_ ? ReadRequiredScalar(inputs, 4) : std::numeric_limits<float>::infinity();
        SPINE_EXPECT(!std::isnan(clip_min) && !std::isnan(clip_max) && clip_min <= clip_max,
                     "invalid grouped depthwise clipping bounds");

        auto *  scratch = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        auto ** rows    = reinterpret_cast<const T **>(scratch);

        const int64_t elem_size        = static_cast<int64_t>(sizeof(T));
        const int64_t in_s0            = input_layout_.strides[0] / elem_size;
        const int64_t in_s1            = input_layout_.strides[1] / elem_size;
        const int64_t in_s2            = input_layout_.strides[2] / elem_size;
        const int64_t out_s0           = output_layout_.strides[0] / elem_size;
        const int64_t out_s1           = output_layout_.strides[1] / elem_size;
        const int64_t out_s2           = output_layout_.strides[2] / elem_size;
        const int64_t kh               = config_.kernel[0];
        const int64_t kw               = config_.kernel[1];
        const int64_t sh               = config_.strides[0];
        const int64_t sw               = config_.strides[1];
        const int64_t dh               = config_.dilations[0];
        const int64_t dw               = config_.dilations[1];
        const int64_t w_block_elems    = kh * kw * multiplier_ * config_.nb;
        const int64_t col_block_stride = multiplier_ * config_.nb;

        for (auto task = begin; task < end; ++task) {
            const int64_t block  = task % blocks_;
            const int64_t in_ch  = block * config_.nb;
            const int64_t out_ch = in_ch * multiplier_;
            const int64_t row    = task / blocks_ % out[1];
            const int64_t batch  = task / blocks_ / out[1];
            const int64_t top    = row * sh - ph_;
            for (int64_t h = 0; h < row_count_; ++h) {
                const int64_t y = top + h;
                rows[h] = (y >= 0 && y < in[1]) ? static_cast<const T *>(in_buf) + batch * in_s0 + y * in_s1 + in_ch :
                                                  nullptr;
            }

            sk::spe_epilogue_params_t<float> ep{};
            ep.parameters.AddBias.bias                 = bias_base ? bias_base + out_ch : nullptr;
            ep.parameters.MinMaxClip.f_min_value       = clip_min;
            ep.parameters.MinMaxClip.f_max_value       = clip_max;
            ep.parameters.MinMaxClip.min_value         = static_cast<int32_t>(std::clamp(clip_min, -128.0f, 127.0f));
            ep.parameters.MinMaxClip.max_value         = static_cast<int32_t>(std::clamp(clip_max, -128.0f, 127.0f));
            ep.parameters.ReQuantAndDeQuant.scale      = scale_base ? scale_base + out_ch : nullptr;
            ep.parameters.ReQuantAndDeQuant.zero_point = out_zp_value;
            ep.parameters.MMT4D.cols_sum               = colsum_base ? colsum_base + block * col_block_stride : nullptr;

            auto *        weight_ptr = static_cast<T *>(w_buf) + block * w_block_elems;
            auto *        out_ptr    = static_cast<T *>(out_buf) + batch * out_s0 + row * out_s1 + out_ch;
            const int64_t live_cin   = std::min(config_.nb, in_channels_ - in_ch);
            auto *        pad_ptr    = pad_buf ? static_cast<T *>(pad_buf) + in_ch : nullptr;

            kernel_(rows, weight_ptr, out_ptr, row_count_, pw_, pw_ + in[2], in_s2, live_cin, 1, out[2], out_s1, out_s2,
                    kh, kw, sh, sw, dh, dw, &ep, pad_ptr);
        }
    }

  private:
    struct Parameter {
        DLDataType      dtype;
        core::SpineDims shape;
    };

    float ReadRequiredScalar(const std::vector<DLTensor *> & inputs, size_t slot) const {
        SPINE_EXPECT(slot < inputs.size() && detail::BufferData(inputs[slot]) != nullptr,
                     "missing grouped depthwise scalar bound at slot {}", slot);
        switch (core::DTypeKey(parameters_.at(slot).dtype)) {
            case core::DTypeKey(core::dtype::kFloat32):
                return *static_cast<const float *>(detail::BufferData(inputs[slot]));
            case core::DTypeKey(core::dtype::kFloat16):
                return static_cast<float>(*static_cast<const _spe_fp16_ *>(detail::BufferData(inputs[slot])));
            case core::DTypeKey(core::dtype::kInt8):
                return static_cast<float>(*static_cast<const int8_t *>(detail::BufferData(inputs[slot])));
            case core::DTypeKey(core::dtype::kInt32):
                return static_cast<float>(*static_cast<const int32_t *>(detail::BufferData(inputs[slot])));
            default:
                SPINE_THROW_INVALID_ARGUMENT("grouped depthwise scalar dtype unsupported");
        }
    }

    const ConvKernelConfig config_;
    const int64_t          multiplier_;
    const int64_t          epilogue_flags_;
    const std::string      padding_algorithm_;
    std::vector<Parameter> parameters_;
    bool                   has_bias_{ false };
    bool                   has_min_{ false };
    bool                   has_max_{ false };
    bool                   has_pad_{ false };
    GdwKernel<T>           kernel_{};
    int64_t                in_channels_{}, out_channels_{}, blocks_{}, row_count_{};

    TensorLayout input_layout_, output_layout_;
    size_t       input_bytes_{ 0 }, output_bytes_{ 0 };
    int64_t      ph_{}, pw_{}, workers_{}, tasks_{}, worker_bytes_{};
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreateAlgorithmGdwDispatch(const OperatorItem &                 item,
                                                            const std::vector<SpineTensorInfo> & inputs,
                                                            const SpineTensorInfo &              output,
                                                            const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() >= 6 && inputs[1].dtype == inputs[0].dtype && output.dtype == inputs[0].dtype &&
                     (!item.HasInput(5) || inputs[5].dtype == inputs[0].dtype),
                 "grouped depthwise activation, weight, padding and output types must match");
    switch (core::DTypeKey(inputs[0].dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return std::make_unique<SpineAlgorithmGdwDispatch<float>>(item, inputs, output, options);
        case core::DTypeKey(core::dtype::kFloat16):
            return std::make_unique<SpineAlgorithmGdwDispatch<_spe_fp16_>>(item, inputs, output, options);
        case core::DTypeKey(core::dtype::kInt8):
            return std::make_unique<SpineAlgorithmGdwDispatch<int8_t>>(item, inputs, output, options);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported Stage2 grouped depthwise dtype");
    }
}

}  // namespace spacemit::operator_impl
