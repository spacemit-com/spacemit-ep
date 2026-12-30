// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl::detail {
namespace sk = mlir::speir::spekernel;

// Spatial items require explicit channels-last PIR layout. SpineTensorInfo mirrors
// the shared descriptor shape; no binding-time layout conversion is performed.
inline ConvKernelConfig AlgorithmConvConfig(const OperatorItem & item) {
    ConvKernelConfig c;
    c.mb = item.GetIntAttribute("mb");
    c.nb = item.GetIntAttribute("nb");
    c.kb =
        item.GetIntAttribute("kb", (item.OpType() == "pd_op.conv2d_dw" || item.OpType() == "pd_op.conv2d_gdw") ? 1 : 0);
    c.groups          = item.GetIntAttribute("group", 1);
    c.perm_inner      = item.GetBoolAttribute("perm_inner");
    c.kernel          = item.GetIntsAttribute("kernel_size", { 1 });
    c.strides         = item.GetIntsAttribute("strides", core::SpineDims(c.kernel.size(), 1));
    c.dilations       = item.GetIntsAttribute("dilations", core::SpineDims(c.kernel.size(), 1));
    c.paddings        = item.GetIntsAttribute("paddings", core::SpineDims(c.kernel.size() * 2, 0));
    const auto format = item.GetStringAttribute("data_format", "NHWC");
    if (c.mb <= 0 || c.nb <= 0 || c.kb <= 0 || c.groups <= 0 || c.kernel.empty() || c.kernel.size() > 3 ||
        c.strides.size() != c.kernel.size() || c.dilations.size() != c.kernel.size() ||
        c.paddings.size() != c.kernel.size() * 2 ||
        (format != "NWC" && format != "NHWC" && format != "NDHWC" && format != "NCW" && format != "NCHW" &&
         format != "NCDHW")) {
        SPINE_THROW_INVALID_ARGUMENT("invalid native algorithm geometry/packed blocks");
    }
    for (size_t d = 0; d < c.kernel.size(); ++d) {
        if (c.kernel[d] <= 0 || c.strides[d] <= 0 || c.dilations[d] <= 0 || c.paddings[d] < 0 ||
            c.paddings[d + c.kernel.size()] < 0) {
            SPINE_THROW_INVALID_ARGUMENT("invalid native algorithm spatial geometry");
        }
    }
    if (item.GetStringAttribute("padding_algorithm", "EXPLICIT") == "VALID") {
        c.paddings.assign(c.kernel.size() * 2, 0);
    }
    return c;
}

inline bool AlgorithmRuntimePadding(const OperatorItem & item) {
    const auto padding = item.GetStringAttribute("padding_algorithm", "EXPLICIT");
    return padding == "SAME" || padding == "SAME_UPPER" || padding == "SAME_LOWER";
}

inline ConvKernelConfig AlgorithmConfigForShape(const OperatorItem & item, const SpineTensorInfo & input) {
    if (input.shape.empty()) {
        SPINE_THROW_INVALID_ARGUMENT("algorithm input requires at least one axis");
    }
    auto       config  = AlgorithmConvConfig(item);
    const auto padding = item.GetStringAttribute("padding_algorithm", "EXPLICIT");
    if (item.HasAttribute("logical_weight_shape")) {
        const auto weight = item.GetIntsAttribute("logical_weight_shape");
        const auto kind   = item.OpType();
        if (kind == "pd_op.matmul_mmt4d_constant" || kind == "pd_op.matmul_mmt4d_constant_with_binary") {
            const auto trans_b = item.GetBoolAttribute("transB");
            if (weight.size() != 2 || input.shape.size() < 2 ||
                input.shape[input.shape.size() - (item.GetBoolAttribute("transA") ? 2 : 1)] !=
                    weight[trans_b ? 1 : 0]) {
                SPINE_THROW_INVALID_ARGUMENT("algorithm activation contraction differs from immutable weight");
            }
        } else if (kind == "pd_op.conv2d_dw") {
            if (weight.size() != 4 || weight[1] != 1 || input.shape.back() != weight[0]) {
                SPINE_THROW_INVALID_ARGUMENT("depthwise activation channels differ from immutable weight");
            }
        } else if (kind == "pd_op.conv2d_gdw") {
            const auto mult = item.GetIntAttribute("multiplier");
            if ((mult != 2 && mult != 4) || weight.size() != 4 || weight[1] != 1 ||
                weight[0] != Multiply(input.shape.back(), mult)) {
                SPINE_THROW_INVALID_ARGUMENT("grouped depthwise activation channels differ from immutable weight");
            }
        } else if (kind != "pd_op.conv2d_expand_im2col_mmt4d" &&
                   (weight.size() != config.kernel.size() + 2 ||
                    input.shape.back() != Multiply(weight[1], config.groups))) {
            SPINE_THROW_INVALID_ARGUMENT("algorithm activation channels differ from immutable weight");
        }
    }
    if (item.HasAttribute("input_channels") && item.GetIntAttribute("input_channels") != input.shape.back()) {
        SPINE_THROW_INVALID_ARGUMENT("algorithm activation changes immutable input channels");
    }
    if (!AlgorithmRuntimePadding(item)) {
        return config;
    }
    if (input.shape.size() != config.kernel.size() + 2) {
        SPINE_THROW_INVALID_ARGUMENT("algorithm input rank mismatch");
    }
    for (size_t d = 0; d < config.kernel.size(); ++d) {
        const auto extent = input.shape[d + 1];
        if (extent < 0) {
            SPINE_THROW_INVALID_ARGUMENT("unresolved native algorithm spatial extent");
        }
        const auto output    = CeilDivide(extent, config.strides[d]);
        const auto effective = Add(Multiply(config.kernel[d] - 1, config.dilations[d]), 1);
        const auto covered   = output ? Add(Multiply(output - 1, config.strides[d]), effective) : 0;
        const auto total     = std::max<int64_t>(0, covered - extent);
        config.paddings[d]   = (total + (padding == "SAME_LOWER")) / 2;
        config.paddings[d + config.kernel.size()] = total - config.paddings[d];
    }
    return config;
}

inline bool SameAlgorithmConfig(const ConvKernelConfig & a, const ConvKernelConfig & b, bool runtime_padding = false) {
    return a.mb == b.mb && a.nb == b.nb && a.kb == b.kb && a.groups == b.groups && a.perm_inner == b.perm_inner &&
           a.kernel == b.kernel && a.strides == b.strides && a.dilations == b.dilations &&
           (runtime_padding || a.paddings == b.paddings);
}

inline bool IsDenseDequant(int64_t flags) {
    return (flags & ((1u << sk::spe_epilogue_type::DEQUANT) | (1u << sk::spe_epilogue_type::HP_DEQUANT))) != 0;
}

// Common selection contract for packed MMT4D and direct convolutions.
inline void ValidatePackedDenseTypes(const OperatorItem &                 item,
                                     const std::vector<SpineTensorInfo> & inputs,
                                     const SpineTensorInfo &              output) {
    if (inputs.size() < 6 || !item.HasInput(0) || !item.HasInput(1) || inputs[1].dtype != inputs[0].dtype ||
        inputs[5].dtype != inputs[0].dtype ||
        (inputs[0].dtype != core::dtype::kInt8 && output.dtype != inputs[0].dtype)) {
        SPINE_THROW_INVALID_ARGUMENT("packed dense activation, weight, padding or output type mismatch");
    }
    if (inputs[0].dtype == core::dtype::kInt8 && IsDenseDequant(item.GetIntAttribute("epilogue"))) {
        SPINE_EXPECT(output.dtype == core::dtype::kFloat16 || output.dtype == core::dtype::kFloat32,
                     "DEQUANT requires a real output");
    }
    if (item.OpType() == "pd_op.conv2d_im2col_mmt4d_with_binary" ||
        item.OpType() == "pd_op.matmul_mmt4d_constant_with_binary") {
        SPINE_EXPECT(inputs.size() == 14 && inputs[9].dtype == output.dtype &&
                         (output.dtype == core::dtype::kInt8 || output.dtype == core::dtype::kFloat16 ||
                          output.dtype == core::dtype::kFloat32),
                     "MMT4D Add requires matching INT8/FP16/FP32 residual and output dtypes");
    }
}

inline bool ValidDenseConvPad(const SpineTensorInfo & input,
                              const SpineTensorInfo & pad,
                              int64_t                 epilogue,
                              int64_t                 aligned_elements) {
    const bool scalar_dequant = input.dtype == core::dtype::kInt8 && pad.shape.empty() && IsDenseDequant(epilogue);
    return pad.ElementCount() >= (scalar_dequant ? 1 : aligned_elements);
}

// A prepacked RHS fixes N, K and all packed byte strides. Only the row
// count, activation/output layouts and schedule depend on the current frame.
struct PackedMatrixLayout {
    enum class Source { Convolution, DeformConv, Matmul, TransposedMatmul };

    PackedMatrixLayout(const ConvKernelConfig &             config,
                       const std::vector<SpineTensorInfo> & inputs,
                       const SpineTensorInfo &              output,
                       Source                               source) {
        const bool convolution = source == Source::Convolution || source == Source::DeformConv;
        const bool trans_a     = source == Source::TransposedMatmul;
        if (source == Source::DeformConv ? inputs.size() != 4 : inputs.size() < 6) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense operand count mismatch");
        }
        rank = inputs[0].shape.size();
        if (rank < 2 || output.shape.size() != rank || (convolution && rank != config.kernel.size() + 2)) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense activation rank mismatch");
        }
        bytes = core::DTypeBytes(inputs[0].dtype);
        ic    = inputs[0].shape[rank - (trans_a ? 2 : 1)];
        oc    = output.shape.back();
        if (ic <= 0 || oc <= 0 || ic % config.groups || oc % config.groups || (!convolution && config.groups != 1)) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense channel/group mismatch");
        }
        icg           = ic / config.groups;
        n             = oc / config.groups;
        k             = convolution ? Multiply(icg, Product(config.kernel)) : ic;
        const auto nc = CeilDivide(n, config.nb);
        kc            = CeilDivide(k, config.kb);
        core::SpineDims expected{ nc, kc, config.perm_inner ? config.kb : config.nb,
                                  config.perm_inner ? config.nb : config.kb };
        if (convolution) {
            expected.insert(expected.begin(), config.groups);
        }
        if (inputs[1].shape != expected) {
            SPINE_THROW_INVALID_ARGUMENT("native dense packed tensor layout mismatch");
        }
        a_block = Multiply(Multiply(config.mb, config.kb), bytes);
        b_block = Multiply(Multiply(config.nb, config.kb), bytes);
        a_row   = Multiply(kc, a_block);
        b_row   = Multiply(kc, b_block);
        b_group = convolution ? Multiply(nc, b_row) : 0;
    }

    size_t  rank;
    int64_t bytes, ic, oc, icg, n, k, kc;
    int64_t a_block, b_block, a_row, b_row, b_group;
};

// Binds epilogue values prepared by module_init or by earlier forward ops.
class AlgorithmEpilogue {
  public:
    void Initialize(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    int64_t                              channels,
                    int64_t                              groups,
                    int64_t                              nb,
                    bool                                 runtime_dequant_parameters = false) {
        flags      = item.GetIntAttribute("epilogue");
        half_bias_ = (flags & (1u << sk::spe_epilogue_type::HP_ADD_BIAS)) != 0;
        half_scale_ =
            (flags & ((1u << sk::spe_epilogue_type::HP_DEQUANT) | (1u << sk::spe_epilogue_type::HP_REQUANT))) != 0;
        if (flags & (1u << sk::spe_epilogue_type::HP_DEQUANT)) {
            SPINE_EXPECT(flags == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT &&
                             inputs[0].dtype == core::dtype::kInt8 && item.HasInput(2) && item.HasInput(6) &&
                             !item.HasInput(7) && !item.HasInput(8),
                         "HP DEQUANT requires scale and folded bias without column correction or output zero point");
            for (const size_t slot : { 3u, 4u }) {
                SPINE_EXPECT(!item.HasInput(slot) ||
                                 (inputs[slot].dtype == core::dtype::kFloat32 && Product(inputs[slot].shape) == 1),
                             "HP DEQUANT clip bounds must be FP32 scalars");
            }
        }
        residual_add = item.OpType() == "pd_op.conv2d_im2col_mmt4d_with_binary" ||
                       item.OpType() == "pd_op.matmul_mmt4d_constant_with_binary";
        if (residual_add) {
            SPINE_EXPECT(inputs.size() == 14 && item.HasInput(9) && item.GetStringAttribute("binary_type") == "add",
                         "native MMT4D Add has an invalid operand contract");
            if (inputs[0].dtype == core::dtype::kInt8 && !IsDenseDequant(flags)) {
                SPINE_EXPECT(item.HasInput(10) && item.HasInput(11) && item.HasInput(12) && item.HasInput(13) &&
                                 inputs[10].dtype == core::dtype::kFloat32 && inputs[11].dtype == core::dtype::kInt8 &&
                                 inputs[12].dtype == core::dtype::kFloat32 && inputs[13].dtype == core::dtype::kInt8 &&
                                 Product(inputs[10].shape) == 1 && Product(inputs[11].shape) == 1 &&
                                 Product(inputs[12].shape) == 1 && Product(inputs[13].shape) == 1,
                             "native INT8 MMT4D Add requires scalar residual and output quantization operands");
            } else {
                SPINE_EXPECT(!item.HasInput(10) && !item.HasInput(11) && !item.HasInput(12) && !item.HasInput(13),
                             "real-output MMT4D Add must not bind residual or output encodings");
            }
        }
        const int64_t per_group = Multiply(CeilDivide(channels / groups, nb), nb);
        padded_channels         = Multiply(groups, per_group);
        group_channels          = per_group;
        logical_group_channels  = channels / groups;
        // The activation and residual follow the bound shape. Keep only the
        // fixed parameter shapes and the scalar types used by the epilogue.
        parameters_.resize(inputs.size());
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (!(residual_add && i == 9)) {
                parameters_[i] = { inputs[i].dtype, inputs[i].shape };
            }
            if (item.HasInput(i)) {
                const bool runtime_quant_param =
                    runtime_dequant_parameters && (i == 5 || i == scale_.slot || i == cols_sum_.slot);
                if (!item.IsConstantInput(i) && i != 2 && !(residual_add && i == 9) && !runtime_quant_param) {
                    SPINE_THROW_INVALID_ARGUMENT("native algorithm parameter {} must be prepared", i);
                }
                TensorBytes(inputs[i]);
            }
        }
        for (size_t i : { size_t(2), size_t(6), size_t(7) }) {
            if (!item.HasInput(i)) {
                continue;
            }
            const bool half  = i == 2 ? half_bias_ : half_scale_;
            const auto dtype = i == 7 ? core::dtype::kInt32 : half ? core::dtype::kFloat16 : core::dtype::kFloat32;
            if (inputs[i].dtype != dtype ||
                (Product(inputs[i].shape) != channels && Product(inputs[i].shape) != padded_channels)) {
                SPINE_THROW_INVALID_ARGUMENT("native algorithm prepared epilogue layout mismatch at {}", i);
            }
        }
        metadata_bytes_ = 0;
        auto field      = [&](size_t slot, int64_t bytes, bool used) {
            MetadataField result{ slot, -1, bytes };
            if (used && item.HasInput(slot)) {
                result.offset   = metadata_bytes_;
                metadata_bytes_ = Align(Add(metadata_bytes_, Multiply(group_channels, bytes)));
            }
            return result;
        };
        const bool bias =
            (flags & ((1u << sk::spe_epilogue_type::ADD_BIAS) | (1u << sk::spe_epilogue_type::HP_ADD_BIAS))) != 0;
        const bool ordinary_quant =
            (flags & ((1u << sk::spe_epilogue_type::DEQUANT) | (1u << sk::spe_epilogue_type::REQUANT))) != 0;
        bias_     = field(2, half_bias_ ? 2 : 4, bias);
        scale_    = field(6, half_scale_ ? 2 : 4, ordinary_quant || half_scale_);
        cols_sum_ = field(7, sizeof(int32_t), ordinary_quant);
    }

    // The residual is the only operand after X whose shape follows the output.
    void CheckPreparedOperands(const std::vector<SpineTensorInfo> & inputs, const SpineTensorInfo & output) const {
        if (inputs.size() != parameters_.size()) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense operand count mismatch");
        }
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (residual_add && i == 9) {
                SPINE_EXPECT(inputs[i].shape == output.shape && inputs[i].dtype == output.dtype,
                             "native MMT4D Add requires equal residual/output shapes and dtypes");
            } else if (inputs[i].shape != parameters_[i].shape) {
                SPINE_THROW_INVALID_ARGUMENT("packed dense redispatch changes prepared operand");
            }
        }
    }

    static void CheckRuntimeDequantLayouts(const OperatorItem & item, const std::vector<SpineTensorInfo> & inputs) {
        for (const size_t slot : { 5, 6, 7 }) {
            if (slot < inputs.size() && item.HasInput(slot) && !item.IsConstantInput(slot)) {
                SPINE_EXPECT(Layout(inputs[slot]).Compact(), "runtime dequant parameters must be compact");
            }
        }
    }

    float Scalar(const std::vector<DLTensor *> & inputs, size_t i, float fallback) const {
        if (i >= inputs.size() || !detail::BufferData(inputs[i])) {
            return fallback;
        }
        switch (core::DTypeKey(parameters_.at(i).dtype)) {
            case core::DTypeKey(core::dtype::kFloat32):
                return *static_cast<const float *>(detail::BufferData(inputs[i]));
            case core::DTypeKey(core::dtype::kFloat16):
                return float(*static_cast<const _spe_fp16_ *>(detail::BufferData(inputs[i])));
            case core::DTypeKey(core::dtype::kInt8):
                return *static_cast<const int8_t *>(detail::BufferData(inputs[i]));
            case core::DTypeKey(core::dtype::kInt32):
                return *static_cast<const int32_t *>(detail::BufferData(inputs[i]));
            default:
                SPINE_THROW_INVALID_ARGUMENT("native algorithm scalar dtype unsupported");
        }
    }

    int64_t MetadataBytes() const { return metadata_bytes_; }

    // This is transient kernel-ABI staging, never retained tensor state. Each
    // operand has its own logical/padded group stride in the shared PIR ABI.
    void CopyGroup(void * buffer, int64_t group, const std::vector<DLTensor *> & inputs) const {
        if (!metadata_bytes_) {
            return;
        }
        auto * dst = static_cast<uint8_t *>(buffer);
        std::memset(dst, 0, MetadataBytes());
        auto copy = [&](const MetadataField & field) {
            if (field.offset < 0) {
                return;
            }
            const auto slot = field.slot;
            const auto stride =
                Product(parameters_[slot].shape) == padded_channels ? group_channels : logical_group_channels;
            const auto * source = static_cast<const uint8_t *>(detail::BufferData(inputs[slot]));
            SPINE_EXPECT(source, "missing prepared algorithm parameter {}", slot);
            spe_memcpy(dst + field.offset, source + group * stride * field.bytes, logical_group_channels * field.bytes);
        };
        copy(bias_);
        copy(scale_);
        copy(cols_sum_);
    }

    // Validate epilogue parameter pointers and scalar bounds in O(1) without
    // copying channel metadata, so cooperative dispatches fail before any sync.
    void Validate(const std::vector<DLTensor *> & inputs) const {
        auto check = [&](const MetadataField & field) {
            if (field.offset >= 0) {
                SPINE_EXPECT(detail::BufferData(inputs[field.slot]), "missing prepared algorithm parameter {}",
                             field.slot);
            }
        };
        check(bias_);
        check(scale_);
        check(cols_sum_);
        (void) Bind(inputs, 0, 1, nullptr);
    }

    sk::spe_epilogue_params_t<float> Bind(const std::vector<DLTensor *> & inputs,
                                          int64_t                         channel,
                                          int64_t                         nb,
                                          void *                          metadata) const {
        sk::spe_epilogue_params_t<float> ep{};
        auto *                           meta    = static_cast<uint8_t *>(metadata);
        auto                             address = [&](const MetadataField & field) -> uint8_t * {
            return (field.offset < 0 || !meta) ? nullptr : meta + field.offset + channel * field.bytes;
        };
        ep.parameters.AddBias.bias                     = reinterpret_cast<float *>(address(bias_));
        ep.parameters.AddBias.bias_stride_0            = bias_.offset < 0 ? 0 : nb * bias_.bytes;
        ep.parameters.AddBias.bias_stride_1            = bias_.offset < 0 ? 0 : bias_.bytes;
        ep.parameters.MMT4D.cols_sum                   = reinterpret_cast<int32_t *>(address(cols_sum_));
        ep.parameters.MMT4D.cols_sum_stride_0          = cols_sum_.offset < 0 ? 0 : nb * cols_sum_.bytes;
        ep.parameters.MMT4D.cols_sum_stride_1          = cols_sum_.offset < 0 ? 0 : cols_sum_.bytes;
        ep.parameters.ReQuantAndDeQuant.scale          = reinterpret_cast<float *>(address(scale_));
        ep.parameters.ReQuantAndDeQuant.scale_stride_0 = scale_.offset < 0 ? 0 : nb * scale_.bytes;
        ep.parameters.ReQuantAndDeQuant.scale_stride_1 = scale_.offset < 0 ? 0 : scale_.bytes;
        ep.parameters.ReQuantAndDeQuant.zero_point     = half_scale_ ? 0 : static_cast<int32_t>(Scalar(inputs, 8, 0));
        const auto min                                 = Scalar(inputs, 3, -std::numeric_limits<float>::infinity());
        const auto max                                 = Scalar(inputs, 4, std::numeric_limits<float>::infinity());
        SPINE_EXPECT(!std::isnan(min) && !std::isnan(max) && min <= max, "invalid algorithm clipping bounds");
        ep.parameters.MinMaxClip.f_min_value = min;
        ep.parameters.MinMaxClip.f_max_value = max;
        ep.parameters.MinMaxClip.min_value =
            residual_add ? -128 : static_cast<int32_t>(std::clamp(min, -128.0f, 127.0f));
        ep.parameters.MinMaxClip.max_value =
            residual_add ? 127 : static_cast<int32_t>(std::clamp(max, -128.0f, 127.0f));
        if (residual_add && inputs.size() >= 14 && detail::BufferData(inputs[10])) {
            const float out_scale = Scalar(inputs, 12, 1);
            SPINE_EXPECT(std::isfinite(out_scale) && out_scale > 0.0f && std::isfinite(1.0f / out_scale),
                         "invalid native MMT4D Add output scale");
            ep.parameters.InplaceAddOrMul.rhs_scale      = Scalar(inputs, 10, 1);
            ep.parameters.InplaceAddOrMul.rhs_zero_point = static_cast<int32_t>(Scalar(inputs, 11, 0));
            ep.parameters.InplaceAddOrMul.out_scale      = 1.0f / out_scale;
            ep.parameters.InplaceAddOrMul.out_zero_point = static_cast<int32_t>(Scalar(inputs, 13, 0));
        }
        return ep;
    }

    int64_t flags{ 0 }, padded_channels{ 0 }, group_channels{ 0 };
    int64_t logical_group_channels{ 0 };
    bool    residual_add{ false };

    bool HasScalarPad() const { return parameters_[5].shape.empty(); }

  private:
    struct Parameter {
        DLDataType      dtype;
        core::SpineDims shape;
    };

    std::vector<Parameter> parameters_;

    struct MetadataField {
        size_t  slot;
        int64_t offset{ -1 }, bytes{ 0 };
    };

    MetadataField bias_{ 2 }, scale_{ 6 }, cols_sum_{ 7 };
    int64_t       metadata_bytes_{ 0 };
    bool          half_bias_{ false }, half_scale_{ false };
};
}  // namespace spacemit::operator_impl::detail
