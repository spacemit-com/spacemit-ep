// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_conv_direct_common.h"

namespace spacemit::operator_impl {
namespace sk = mlir::speir::spekernel;

namespace {

// The same DirectConv scheduling and TCM placement as the semantic native path;
// the Stage2 contract already supplies [G,NC,KC,KH,KW,NB,KB] weights.
class SpineConv2dDirectDispatch final : public detail::SpineConvDirectCommonDispatch {
  public:
    static detail::DirectSelection Select(const OperatorItem &                 item,
                                          const std::vector<SpineTensorInfo> & inputs,
                                          const SpineTensorInfo &              output,
                                          const NativeKernelOptions &          options) {
        SPINE_EXPECT(inputs.size() == 9, "Conv2D Direct requires nine operand slots");
        detail::DirectSelection selected;
        auto &                  c = selected.config;
        c                         = detail::AlgorithmConvConfig(item);
        if (inputs.size() < 6 || inputs[0].shape.size() != 4 || output.shape.size() != 4 || c.kernel.size() != 2 ||
            inputs[0].shape.back() <= 0 || output.shape.back() <= 0 || inputs[0].shape.back() % c.groups ||
            output.shape.back() % c.groups || c.dilations != core::SpineDims{ 1, 1 } || c.perm_inner) {
            SPINE_THROW_INVALID_ARGUMENT("unsupported native Stage2 DirectConv geometry/layout");
        }
        const auto            n = output.shape.back() / c.groups, k = inputs[0].shape.back() / c.groups;
        const core::SpineDims packed{
            c.groups, detail::CeilDivide(n, c.nb), detail::CeilDivide(k, c.kb), c.kernel[0], c.kernel[1], c.nb, c.kb
        };
        if (inputs[1].shape != packed) {
            SPINE_THROW_INVALID_ARGUMENT("Stage2 direct packed weight shape mismatch");
        }
        TensorBytes(inputs[1]);
        const auto &             type = detail::PointwiseType(inputs[0].dtype);
        const std::array<int, 3> block{ int(c.mb), int(c.nb), int(c.kb) };
        const std::array<int, 2> kernel{ int(c.kernel[0]), int(c.kernel[1]) };
        const std::array<int, 2> strides{ int(c.strides[0]), int(c.strides[1]) };
        const auto               flags = item.GetIntAttribute("epilogue");
        const SpineArchInfoDef   arch{ options.arch };
        const bool               narrow = (arch.fields.core_arch_id == SpineCoreArchID::CoreArchA60 ||
                             arch.fields.core_arch_id == SpineCoreArchID::CoreArchX100) &&
                            options.vector_bits == 256;
        const bool wide      = arch.fields.core_arch_id == SpineCoreArchID::CoreArchA100 && options.vector_bits == 1024;
        const bool k3        = c.kernel == core::SpineDims{ 3, 3 };
        const bool s1        = c.strides == core::SpineDims{ 1, 1 };
        const bool s2        = c.strides == core::SpineDims{ 2, 2 };
        const bool quantized = inputs[0].dtype == core::dtype::kInt8;
        const bool dequant_output = (output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16) &&
                                    flags == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
        const bool output_supported =
            quantized ? ((output.dtype == core::dtype::kInt8 && flags == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) ||
                         dequant_output) :
                        inputs[0].dtype == core::dtype::kFloat16 && flags == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
        const bool geometry_supported =
            narrow ? quantized && k3 && (s1 || s2) :
                     wide && ((k3 && (s1 || s2)) ||
                              (quantized && c.kernel == core::SpineDims{ 5, 5 } && s1 && c.groups == 1 && k > 1) ||
                              (quantized && c.kernel == core::SpineDims{ 7, 7 } && s2));
        const std::array<int, 3> expected_block = narrow    ? std::array<int, 3>{ 8, 16, 8 } :
                                                  quantized ? std::array<int, 3>{ 16, 32, 16 } :
                                                              std::array<int, 3>{ 16, 32, 8 };
        SPINE_EXPECT(output_supported && geometry_supported && block == expected_block,
                     "Stage2 Conv2D Direct tuple is outside the legacy kernel contract");
        selected.compact_rows = (narrow && quantized && k3 && s2) || (wide && !quantized && k3 && (s1 || s2));
        if (quantized) {
            SPINE_EXPECT(item.HasInput(6) && item.HasInput(7), "Conv2D Direct requires prepared scale and correction");
            selected.kernel = sk::get_spe_direct_conv2d_quantize_channel_function(
                options.arch, type, type, detail::PointwiseType(output.dtype), block, 1, kernel, strides, { 1, 1 },
                flags);
        } else {
            selected.kernel = sk::get_spe_direct_conv2d_function(options.arch, type, type, type, block, 1, kernel,
                                                                 strides, { 1, 1 }, flags);
        }
        if (!selected.kernel || !detail::ResolveDirectPacking(inputs[0], options, selected)) {
            SPINE_THROW_INVALID_ARGUMENT("Stage2 direct artifact unavailable");
        }
        return selected;
    }

    SpineConv2dDirectDispatch(const OperatorItem &                 item,
                              const std::vector<SpineTensorInfo> & inputs,
                              const SpineTensorInfo &              output,
                              const NativeKernelOptions &          options) :
        SpineConvDirectCommonDispatch(item, inputs, output, Select(item, inputs, output, options)),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")) {}

    std::string_view Name() const override { return quantized_ ? "conv2d_direct_int8" : "conv2d_direct"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        // IME2 slide advances by (mb - left padding) rows after its first panel.
        const auto next_config = detail::AlgorithmConfigForShape(item, inputs.at(0));
        if (padding_algorithm_ != item.GetStringAttribute("padding_algorithm", "EXPLICIT") ||
            !detail::SameAlgorithmConfig(selection_.config, next_config, detail::AlgorithmRuntimePadding(item)) ||
            next_config.paddings[1] > next_config.mb || item.GetIntAttribute("epilogue") != epilogue_.flags ||
            inputs.size() != 9 || inputs[0].shape.size() != 4 || output.shape.size() != 4 ||
            inputs[0].shape.back() != ic_ || output.shape.back() != oc_ || inputs[0].shape[0] != output.shape[0]) {
            SPINE_THROW_INVALID_ARGUMENT("Stage2 DirectConv redispatch changes immutable selection");
        }
        epilogue_.CheckPreparedOperands(inputs, output);
        TensorBytes(inputs[0]);
        TensorBytes(output);
        epilogue_.CheckRuntimeDequantLayouts(item, inputs);
        const auto & c = next_config;
        for (size_t d = 0; d < 2; ++d) {
            const auto padded   = detail::Add(detail::Add(inputs[0].shape[d + 1], c.paddings[d]), c.paddings[d + 2]);
            const auto expected = padded < c.kernel[d] ? 0 : (padded - c.kernel[d]) / c.strides[d] + 1;
            if (output.shape[d + 1] != expected) {
                SPINE_THROW_INVALID_ARGUMENT("Stage2 direct output shape mismatch");
            }
        }
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        ih_            = inputs[0].shape[1];
        iw_            = inputs[0].shape[2];
        oh_            = output.shape[1];
        ow_            = output.shape[2];
        ph_            = c.paddings[0];
        pw_            = c.paddings[1];
        MakeSchedule(options);
    }

  protected:
    void ConfigureEpilogue(const std::vector<DLTensor *> &    inputs,
                           int64_t                            group,
                           uint8_t *                          metadata,
                           sk::spe_epilogue_params_t<float> & ep) const override {
        epilogue_.CopyGroup(metadata, group, inputs);
        ep = epilogue_.Bind(inputs, 0, selection_.config.nb, metadata);
    }

  private:
    std::string padding_algorithm_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateConv2dDirectDispatch(const OperatorItem &                 item,
                                                            const std::vector<SpineTensorInfo> & inputs,
                                                            const SpineTensorInfo &              output,
                                                            const NativeKernelOptions &          options) {
    detail::ValidatePackedDenseTypes(item, inputs, output);
    return std::make_unique<SpineConv2dDirectDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
