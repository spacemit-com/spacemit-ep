// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/operator_item.h"
#include "core/pointwise_ops.h"

namespace spacemit::operator_impl::detail {
namespace sk = mlir::speir::spekernel;

inline sk::spe_unary_op UnaryOperation(const OperatorItem & item) {
    const auto   kind       = item.OpType();
    const auto * descriptor = core::FindPointwise(kind);
    if (!descriptor || !descriptor->default_elementwise || descriptor->family != core::PointwiseFamily::kUnary) {
        SPINE_THROW_INVALID_ARGUMENT("Default unary operator is not registered: {}", kind);
    }
    if (kind == "pd_op.gelu") {
        const auto approximate = item.GetStringAttribute("approximate", "none");
        if (approximate == "tanh") {
            return sk::spe_unary_op::GeluTanh;
        }
        if (approximate != "none") {
            SPINE_THROW_INVALID_ARGUMENT("Default Gelu approximate must be none or tanh");
        }
    }
    return static_cast<sk::spe_unary_op>(core::UnaryOpcode<sk::spe_unary_op>(kind));
}

inline sk::spe_unary_config UnaryConfig(const OperatorItem & item, bool quantized) {
    sk::spe_unary_config config{};
    config.op       = UnaryOperation(item);
    const auto kind = item.OpType();
    if (kind == "pd_op.leaky_relu") {
        config.parameters.LeakyRelu.alpha = item.GetFloatAttribute("negative_slope", .01f);
    } else if (kind == "pd_op.hard_sigmoid") {
        config.parameters.HardSigmoid.alpha = item.GetFloatAttribute("slope", .2f);
        config.parameters.HardSigmoid.beta  = item.GetFloatAttribute("offset", .5f);
    } else if (kind == "pd_op.hard_swish") {
        config.parameters.HardSigmoid.alpha = 1.f / 6;
        config.parameters.HardSigmoid.beta  = .5f;
    } else if (kind == "pd_op.swish") {
        config.parameters.Swish.alpha = item.GetFloatAttribute("beta", 1.f);
    } else if (kind == "pd_op.elu") {
        config.parameters.Elu.alpha = item.GetFloatAttribute("alpha", 1.f);
    } else if (kind == "pd_op.celu") {
        config.parameters.Celu.alpha = item.GetFloatAttribute("alpha", 1.f);
    } else if (kind == "pd_op.selu") {
        config.parameters.Selu.alpha = item.GetFloatAttribute("alpha", 1.67326f);
        config.parameters.Selu.gamma = item.GetFloatAttribute("scale", 1.0507f);
    } else if (kind == "pd_op.clip") {
        config.parameters.Clip.minimum = item.GetFloatAttribute("min", -INFINITY);
        config.parameters.Clip.maximum = item.GetFloatAttribute("max", INFINITY);
    } else if (kind == "pd_op.shrink") {
        config.parameters.Shrink.bias  = item.GetFloatAttribute("bias", 0.0f);
        config.parameters.Shrink.lambd = item.GetFloatAttribute("lambd", 0.5f);
    } else if (kind == "pd_op.thresholded_relu") {
        config.parameters.ThresholdedRelu.alpha = item.GetFloatAttribute("alpha", 1.0f);
    }
    // Quantized sigmoid-family kernels use their table implementation.
    if (quantized && (kind == "pd_op.gelu" || kind == "pd_op.sigmoid" || kind == "pd_op.swish")) {
        config.precision_mode = 1;
    }
    return config;
}

inline void NormalizeClipBounds(sk::spe_unary_config & config) {
    // ONNX Clip defines min > max as a constant max interval. SPE's floating
    // implementation uses std::clamp, which requires ordered bounds. Normalize
    // the interval before calling it; runtime values must not throw on workers.
    auto & clip = config.parameters.Clip;
    if (clip.minimum > clip.maximum) {
        clip.minimum = clip.maximum;
    }
}

}  // namespace spacemit::operator_impl::detail
