// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_rule_functions.h"

#include <initializer_list>
#include <unordered_map>

#include "core/pointwise_ops.h"
#include "core/spine_exception.h"

namespace paddle::dialect {
namespace {

namespace meta = infer_meta;
namespace sym = infer_symbolic;
using Rules = std::unordered_map<std::string_view, OpInferRule>;

Rules MakeRules() {
    Rules rules;
    // All keys refer to string literals, including the pointwise descriptors.
    const auto add = [&](std::initializer_list<std::string_view> names, InferMetaFn * meta_fn,
                         InferSymbolicFn * symbolic_fn, BuildPolicy policy) {
        for (auto name : names) {
            if (policy != BuildPolicy::kGeneric && !meta_fn)
                SPINE_THROW_LOGIC_ERROR("Build policy requires InferMeta for {}", name);
            if (!rules.emplace(name, OpInferRule{meta_fn, symbolic_fn, policy}).second)
                SPINE_THROW_LOGIC_ERROR("Duplicate PIR inference rule for {}", name);
        }
    };

    // Only the pointwise unary family has a uniform inference and Build
    // contract. For example, Glu must reject broadcasting, and Mod and Add
    // share inference but use different Build policies.
    for (const auto & op : ::spacemit::core::kPointwiseOps) {
        if (op.family == ::spacemit::core::PointwiseFamily::kUnary)
            add({op.pir_name}, meta::Unary, sym::Unary, BuildPolicy::kGeneric);
    }
    add({"pd_op.is_nan", "pd_op.softmax", "pd_op.log_softmax", "pd_op.batch_norm", "pd_op.scatter_nd"},
        meta::Unary, sym::Unary, BuildPolicy::kGeneric);
    add({"pd_op.bitwise_not"}, meta::Unary, sym::Unary, BuildPolicy::kMetaFirst);
    add({"pd_op.logical_not"}, meta::LogicalNot, sym::Unary, BuildPolicy::kMetaFirst);
    add({"pd_op.add", "pd_op.subtract", "pd_op.multiply", "pd_op.divide", "pd_op.pow", "pd_op.prelu",
         "pd_op.bitwise_and", "pd_op.bitwise_or", "pd_op.bitwise_xor"},
        meta::Binary, sym::Binary, BuildPolicy::kMetaFirst);
    add({"pd_op.mod", "pd_op.elementwise_pow", "pd_op.bitwise_left_shift", "pd_op.bitwise_right_shift"},
        meta::Binary, sym::Binary, BuildPolicy::kGeneric);
    add({"pd_op.equal", "pd_op.greater_than", "pd_op.greater_equal", "pd_op.less_than", "pd_op.less_equal"},
        meta::Compare, sym::Binary, BuildPolicy::kGeneric);
    add({"pd_op.logical_and", "pd_op.logical_or", "pd_op.logical_xor"},
        meta::Compare, sym::Binary, BuildPolicy::kMetaFirst);
    add({"pd_op.geglu", "pd_op.swiglu"}, meta::Glu, sym::Glu, BuildPolicy::kMetaFirst);
    add({"pd_op.where"}, meta::Where, sym::Where, BuildPolicy::kGeneric);
    add({"pd_op.sum_n", "pd_op.mean_n", "pd_op.max_n", "pd_op.min_n"},
        meta::Nary, sym::Nary, BuildPolicy::kGeneric);
    add({"pd_op.mean", "pd_op.sum", "pd_op.max", "pd_op.reduce_l2"},
        meta::Reduce, sym::Reduce, BuildPolicy::kMetaFirst);
    add({"pd_op.min"}, meta::Reduce, sym::Reduce, BuildPolicy::kGeneric);
    add({"pd_op.argmax", "pd_op.argmin"}, meta::ArgReduce, sym::ArgReduce, BuildPolicy::kMetaFirst);

    add({"pd_op.layer_norm"}, meta::LayerNorm, sym::LayerNorm, BuildPolicy::kGeneric);
    add({"pd_op.rms_norm", "pd_op.simplified_layer_norm", "pd_op.skip_simplified_layer_norm",
         "pd_op.instance_norm", "pd_op.group_norm"},
        meta::Normalization, sym::Normalization, BuildPolicy::kGeneric);
    add({"pd_op.attention", "pd_op.swin_attention"}, meta::Attention, sym::Attention, BuildPolicy::kMetaFirst);
    add({"pd_op.lstm_recurrence"}, meta::Lstm, sym::Lstm, BuildPolicy::kMetaFirst);
    add({"pd_op.grid_sample"}, meta::GridSample, sym::GridSample, BuildPolicy::kMetaFirst);
    add({"pd_op.rotary_embedding"}, meta::RotaryEmbedding, sym::RotaryEmbedding, BuildPolicy::kGeneric);
    add({"pd_op.yolo_decode"}, meta::YoloDecode, sym::YoloDecode, BuildPolicy::kMetaFirst);
    add({"pd_op.einsum"}, meta::Einsum, sym::Einsum, BuildPolicy::kMetaFirst);
    add({"pd_op.matmul"}, meta::Matmul, sym::Matmul, BuildPolicy::kGeneric);
    add({"pd_op.matmul_integer"}, meta::Matmul, sym::Matmul, BuildPolicy::kMetaFirst);
    add({"pd_op.conv1d", "pd_op.conv2d", "pd_op.conv2d_expand", "pd_op.conv3d"},
        meta::Conv, sym::Conv, BuildPolicy::kMetaFirst);
    add({"pd_op.conv1d_transpose", "pd_op.conv2d_transpose", "pd_op.conv3d_transpose"},
        meta::ConvTranspose, sym::ConvTranspose, BuildPolicy::kMetaFirst);
    add({"pd_op.deform_conv2d", "pd_op.deform_conv2d_mmt4d"},
        meta::DeformConv, sym::DeformConv, BuildPolicy::kMetaFirst);
    add({"pd_op.patch_embed", "pd_op.patch_embed_mmt4d"},
        meta::PatchEmbed, sym::PatchEmbed, BuildPolicy::kMetaFirst);
    // Handwritten Pool ops also have callers of the name-based inference APIs.
    add({"pd_op.pool1d_avg", "pd_op.pool2d_avg", "pd_op.pool3d_avg", "pd_op.poolnd_global_avg",
         "pd_op.pool1d_max", "pd_op.pool2d_max", "pd_op.pool3d_max", "pd_op.poolnd_global_max"},
        meta::Pool, sym::Pool, BuildPolicy::kGeneric);

    add({"pd_op.assign"}, meta::Unary, sym::View, BuildPolicy::kViewMeta);
    add({"pd_op.reshape"}, meta::Reshape, sym::Reshape, BuildPolicy::kViewMeta);
    add({"pd_op.flatten"}, meta::Flatten, sym::Flatten, BuildPolicy::kViewMeta);
    add({"pd_op.squeeze"}, meta::Squeeze, sym::SqueezeOrUnsqueeze, BuildPolicy::kViewMeta);
    add({"pd_op.unsqueeze"}, meta::Unsqueeze, sym::SqueezeOrUnsqueeze, BuildPolicy::kViewMeta);
    add({"pd_op.shape64"}, meta::Shape, sym::Shape, BuildPolicy::kGeneric);
    add({"pd_op.concat"}, meta::Concat, sym::Concat, BuildPolicy::kGeneric);
    add({"pd_op.split"}, meta::Split, sym::Split, BuildPolicy::kGeneric);
    add({"pd_op.transpose"}, meta::Transpose, sym::Transpose, BuildPolicy::kGeneric);
    add({"pd_op.slice"}, meta::Slice, sym::Slice, BuildPolicy::kGeneric);
    add({"pd_op.gather"}, meta::Gather, sym::Gather, BuildPolicy::kMetaFirst);
    add({"pd_op.gather_elements"}, meta::GatherElements, sym::GatherElements, BuildPolicy::kMetaFirst);
    add({"pd_op.pad"}, meta::Pad, sym::Pad, BuildPolicy::kMetaFirst);
    add({"pd_op.tile"}, meta::Tile, sym::Tile, BuildPolicy::kMetaFirst);
    add({"pd_op.resize1d", "pd_op.resize2d", "pd_op.resize3d", "pd_op.depth_to_space"},
        meta::Resize, sym::OutShape, BuildPolicy::kGeneric);

    add({"pd_op.cast"}, meta::Cast, sym::View, BuildPolicy::kGeneric);
    add({"pd_op.quantize_linear", "pd_op.dequantize_linear"}, meta::Quantize, sym::Unary, BuildPolicy::kGeneric);
    add({"pd_op.dynamic_quantize_linear"}, meta::DynamicQuantize, sym::DynamicQuantize, BuildPolicy::kMetaFirst);
    add({"pd_op.requantize_linear"}, nullptr, sym::Unary, BuildPolicy::kGeneric);
    add({"pd_op.full"}, nullptr, sym::Literal, BuildPolicy::kGeneric);
    add({"pd_op.assign_value"}, meta::AssignValue, sym::Literal, BuildPolicy::kMetaFirst);

    // These generated ops have a generic Build but no inference implementation.
    add({"pd_op.accuracy_check", "pd_op.all", "pd_op.arange", "pd_op.assign_value_", "pd_op.atan2",
         "pd_op.data", "pd_op.empty", "pd_op.feed", "pd_op.flip", "pd_op.floor_divide", "pd_op.full_with_tensor",
         "pd_op.gather_nd", "pd_op.isclose", "pd_op.maximum", "pd_op.minimum", "pd_op.not_equal", "pd_op.prod",
         "pd_op.reduce_as", "pd_op.remainder", "pd_op.reshape_", "pd_op.scale", "pd_op.share_data_",
         "pd_op.split_with_num", "pd_op.uniform", "pd_op.variance", "pd_op.window_partition", "pd_op.window_reverse"},
        nullptr, nullptr, BuildPolicy::kGeneric);
    return rules;
}

}  // namespace

const OpInferRule * FindOpInferRule(std::string_view name) {
    static const Rules rules = MakeRules();
    const auto it = rules.find(name);
    return it == rules.end() ? nullptr : &it->second;
}

}  // namespace paddle::dialect
