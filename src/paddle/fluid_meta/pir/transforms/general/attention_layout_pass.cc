// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/attention_layout_pass.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <unordered_set>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/glu_fusion_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

using static_tensor::Dims;

bool AnyResultExported(Operation * op, const std::vector<Value> * outputs) {
    for (uint32_t i = 0; i < op->num_results(); ++i) {
        if (static_tensor::Exported(op->result(i), outputs)) {
            return true;
        }
    }
    return false;
}

bool EraseIfDead(Operation * op, const std::vector<Value> * outputs) {
    if (op != nullptr && op->GetParent() != nullptr && op->use_empty() && !AnyResultExported(op, outputs)) {
        op->Erase();
        return true;
    }
    return false;
}

bool PlainSplitAttributes(const Operation * op) {
    for (const auto & [name, attr] : op->attributes()) {
        if (glu_detail::IsNonSemanticAttr(name)) {
            continue;
        }
        if (name != "axis" && name != "split" && name != "sections" && name != "num" && name != "num_outputs" &&
            name != "num_or_sections") {
            return false;
        }
    }
    return true;
}

bool ProvenSqueeze(Operation * op, const Dims & expected_out) {
    if (!IsNamed(op, "pd_op.squeeze") || op->num_operands() != 1 || op->num_results() != 1) {
        return false;
    }
    const Value src = op->operand_source(0);
    const Value dst = op->result(0);
    if (!src || !dst || ValueDtype(src) != ValueDtype(dst) || ValueDims(dst) != expected_out) {
        return false;
    }
    try {
        const auto inferred = paddle::dialect::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
        return inferred.size() == 1 && inferred.front() == dst.type();
    } catch (const std::invalid_argument &) {
        return false;
    }
}

bool IsUnitAxisOnlyTranspose(Operation * op, const Dims & in_dims) {
    Dims perm;
    if (!static_tensor::Permutation(op, &perm) || perm.size() != in_dims.size()) {
        return false;
    }
    int64_t prev_nonunit = -1;
    for (int64_t axis : perm) {
        if (axis < 0 || axis >= static_cast<int64_t>(in_dims.size())) {
            return false;
        }
        if (in_dims[static_cast<size_t>(axis)] != 1) {
            if (axis <= prev_nonunit) {
                return false;
            }
            prev_nonunit = axis;
        }
    }
    return true;
}

bool ProvenUnsqueezeAxis0(Operation * op, const Dims & expected_in) {
    if (!IsNamed(op, "pd_op.unsqueeze") || op->num_operands() != 1 || op->num_results() != 1) {
        return false;
    }
    const Value src = op->operand_source(0);
    const Value dst = op->result(0);
    if (!src || !dst || ValueDtype(src) != ValueDtype(dst) || ValueDims(src) != expected_in) {
        return false;
    }
    try {
        const auto inferred = paddle::dialect::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
        return inferred.size() == 1 && inferred.front() == dst.type();
    } catch (const std::invalid_argument &) {
        return false;
    }
}

Operation * EmitReshapeBefore(Operation *             anchor,
                              Block &                 block,
                              Value                   input,
                              const Dims &            target_dims,
                              const DenseTensorType & like_type) {
    auto *                 ctx = anchor->ir_context();
    std::vector<Attribute> shape_attrs;
    shape_attrs.reserve(target_dims.size());
    for (int64_t d : target_dims) {
        shape_attrs.push_back(Int64Attribute::get(ctx, d));
    }
    const auto out_type = DenseTensorType::get(ctx, like_type.dtype(), ::common::make_ddim(target_dims),
                                               like_type.data_layout(), like_type.lod(), like_type.offset());
    return CreateOpBefore(anchor, block, "pd_op.reshape",
                          {
                              input
    },
                          { { "shape", ArrayAttribute::get(ctx, shape_attrs) } }, out_type);
}

// -----------------------------------------------------------------------------
// Rule 1: QKV Reshape -> [Transpose] -> Split -> [unit-Transpose] -> Squeeze/Reshape
//         ==>  Split(x, axis=-1, sections=[inner_size, ...]) -> Reshape
// Supports both:
//   (A) Reshape([...prefix..., N, ...inner...]) -> Transpose(N -> axis 0)
//       -> Split(axis=0, [1,...,1])
//   (B) Reshape([...prefix..., N, ...inner...]) -> Split(axis=prefix_len, [1,...,1])
// -----------------------------------------------------------------------------
bool TryRewriteQkvSplit(Operation *                 split,
                        Block &                     block,
                        std::vector<Value> *        outputs,
                        const TensorDataContext *   constants,
                        ShapeConstraintIRAnalysis * shape_analysis) {
    if (!IsNamed(split, "pd_op.split") || split->GetParent() != &block || split->num_results() < 2 ||
        !PlainSplitAttributes(split)) {
        return false;
    }
    const int64_t N = static_cast<int64_t>(split->num_results());
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        if (static_tensor::Exported(split->result(i), outputs)) {
            return false;
        }
    }

    const Value split_in = split->operand_source(0);
    if (!split_in || !static_tensor::Private(split_in, outputs)) {
        return false;
    }
    auto * producer = split_in.defining_op();
    if (!producer || producer->GetParent() != &block) {
        return false;
    }

    Operation * transpose = nullptr;
    Operation * reshape1  = nullptr;
    Dims        perm;
    if (static_tensor::Permutation(producer, &perm)) {
        Dims sections;
        if (!static_tensor::Sections(split, /*expected_axis=*/0, constants, &sections)) {
            return false;
        }
        for (int64_t s : sections) {
            if (s != 1) {
                return false;
            }
        }
        transpose          = producer;
        const Value r1_out = transpose->operand_source(0);
        if (!r1_out || !static_tensor::Private(r1_out, outputs)) {
            return false;
        }
        reshape1 = r1_out.defining_op();
    } else {
        reshape1 = producer;
    }

    if (!reshape1 || reshape1->GetParent() != &block || !static_tensor::Reshape(reshape1, constants) ||
        paddle::dialect::GetReshapeResultRoles(reshape1).has_value()) {
        return false;
    }

    const Value x      = reshape1->operand_source(0);
    const auto  x_type = AsTensorType(x);
    if (!x_type) {
        return false;
    }
    const Dims x_dims  = ValueDims(x);
    const Dims r1_dims = ValueDims(reshape1->result(0));
    int64_t    x_count = 0;
    if (x_dims.size() < 2 || r1_dims.size() <= x_dims.size() || !static_tensor::Product(x_dims, &x_count)) {
        return false;
    }

    // Verify prefix axes match exactly: x_dims = [...prefix..., C],
    // r1_dims = [...prefix..., N, ...inner...], where N * prod(inner) == C.
    const size_t prefix_len = x_dims.size() - 1;
    for (size_t i = 0; i < prefix_len; ++i) {
        if (r1_dims[i] != x_dims[i]) {
            return false;
        }
    }
    const size_t split_dim_in_r1 = prefix_len;
    if (r1_dims[split_dim_in_r1] != N) {
        return false;
    }
    int64_t inner_size = 1;
    for (size_t i = split_dim_in_r1 + 1; i < r1_dims.size(); ++i) {
        if (r1_dims[i] <= 0 || inner_size > std::numeric_limits<int64_t>::max() / r1_dims[i]) {
            return false;
        }
        inner_size *= r1_dims[i];
    }
    if (inner_size <= 0 || N > std::numeric_limits<int64_t>::max() / inner_size || N * inner_size != x_dims.back()) {
        return false;
    }

    Dims natural_branch_dims;
    natural_branch_dims.reserve(r1_dims.size() - 1);
    if (transpose != nullptr) {
        // Form A: verify transpose moves `split_dim_in_r1` to axis 0 while
        // preserving the relative order of all remaining non-unit axes.
        if (perm.empty() || perm[0] != static_cast<int64_t>(split_dim_in_r1)) {
            return false;
        }
        int64_t prev_nonunit = -1;
        for (size_t i = 1; i < perm.size(); ++i) {
            const int64_t src_axis = perm[i];
            if (src_axis == static_cast<int64_t>(split_dim_in_r1)) {
                return false;
            }
            if (r1_dims[static_cast<size_t>(src_axis)] != 1) {
                if (src_axis <= prev_nonunit) {
                    return false;
                }
                prev_nonunit = src_axis;
            }
            natural_branch_dims.push_back(r1_dims[static_cast<size_t>(src_axis)]);
        }
    } else {
        // Form B: direct Split(axis=split_dim_in_r1, sections=[1, ..., 1]).
        Dims sections;
        if (!static_tensor::Sections(split, /*expected_axis=*/static_cast<int64_t>(split_dim_in_r1), constants,
                                     &sections)) {
            return false;
        }
        for (int64_t s : sections) {
            if (s != 1) {
                return false;
            }
        }
        for (size_t i = 0; i < r1_dims.size(); ++i) {
            if (i != split_dim_in_r1) {
                natural_branch_dims.push_back(r1_dims[i]);
            }
        }
    }

    // Collect optional per-branch Squeeze / Reshape (optionally preceded by a
    // private unit-axis-only Transpose such as [S, 1, H, D] -> [1, S, H, D]).
    struct BranchConsumer {
        Operation * terminal       = nullptr;
        Operation * unit_transpose = nullptr;
    };

    const auto is_branch_view = [&](Operation * op) {
        return ProvenSqueeze(op, natural_branch_dims) ||
               (static_tensor::Reshape(op, constants) && !paddle::dialect::GetReshapeResultRoles(op).has_value());
    };
    std::vector<BranchConsumer> branch_consumers(static_cast<size_t>(N));
    for (int64_t k = 0; k < N; ++k) {
        const Value part = split->result(static_cast<uint32_t>(k));
        if (!static_tensor::Private(part, outputs)) {
            continue;
        }
        auto * consumer = part.use_begin()->owner();
        if (!consumer || consumer->GetParent() != &block || part.use_begin()->index() != 0) {
            continue;
        }
        if (is_branch_view(consumer)) {
            branch_consumers[static_cast<size_t>(k)].terminal = consumer;
            continue;
        }
        if (IsUnitAxisOnlyTranspose(consumer, ValueDims(part))) {
            const Value tr_v = consumer->result(0);
            if (static_tensor::Private(tr_v, outputs)) {
                auto * next = tr_v.use_begin()->owner();
                if (next && next->GetParent() == &block && tr_v.use_begin()->index() == 0 && is_branch_view(next)) {
                    branch_consumers[static_cast<size_t>(k)] = { next, consumer };
                    continue;
                }
            }
            branch_consumers[static_cast<size_t>(k)].terminal = consumer;
        }
    }

    // All guards passed: emit Split(x, axis=-1, sections=[inner_size, ...]).
    auto * ctx        = split->ir_context();
    auto   split_info = ctx->GetRegisteredOpInfo("pd_op.split");
    if (!split_info) {
        return false;
    }
    Dims new_part_dims               = x_dims;
    new_part_dims.back()             = inner_size;
    const auto             part_type = DenseTensorType::get(ctx, x_type.dtype(), ::common::make_ddim(new_part_dims),
                                                            x_type.data_layout(), x_type.lod(), x_type.offset());
    std::vector<Attribute> sec_attrs;
    std::vector<Type>      res_types;
    sec_attrs.reserve(static_cast<size_t>(N));
    res_types.reserve(static_cast<size_t>(N));
    for (int64_t k = 0; k < N; ++k) {
        sec_attrs.push_back(Int64Attribute::get(ctx, inner_size));
        res_types.push_back(part_type);
    }
    AttributeMap split_attrs{
        {"axis",   Int64Attribute::get(ctx, static_cast<int64_t>(x_dims.size()) - 1)},
        { "split", ArrayAttribute::get(ctx, sec_attrs)                              },
    };
    auto * new_split = Operation::Create({ x }, split_attrs, res_types, split_info);
    if (!new_split) {
        return false;
    }
    block.insert(Block::Iterator(*split), new_split);

    for (int64_t k = 0; k < N; ++k) {
        const Value new_part    = new_split->result(static_cast<uint32_t>(k));
        const auto  branch      = branch_consumers[static_cast<size_t>(k)];
        Operation * consumer    = branch.terminal;
        const Value target_v    = consumer ? consumer->result(0) : split->result(static_cast<uint32_t>(k));
        const Dims  dst_dims    = ValueDims(target_v);
        Value       replacement = new_part;
        if (dst_dims != new_part_dims) {
            auto * reshape =
                EmitReshapeBefore(consumer ? consumer : split, block, new_part, dst_dims, AsTensorType(target_v));
            if (!reshape) {
                return false;
            }
            replacement = reshape->result(0);
        }
        if (shape_analysis != nullptr) {
            shape_analysis->ShareShapeOrData(target_v, replacement);
        }
        ReplaceValueAndOutputs(target_v, replacement, outputs);
        if (consumer != nullptr) {
            consumer->Erase();
        }
        if (branch.unit_transpose != nullptr) {
            EraseIfDead(branch.unit_transpose, outputs);
        }
    }

    split->Erase();
    if (transpose != nullptr) {
        EraseIfDead(transpose, outputs);
    }
    EraseIfDead(reshape1, outputs);
    return true;
}

// -----------------------------------------------------------------------------
// Rule 2: Unmasked Rank-4 pd_op.attention surrounded by head transposes
//         ==>  Rank-3 [B, S, H*D] pd_op.attention -> Reshape
// -----------------------------------------------------------------------------
// Merging (H, Di) into H*Di requires H and Di to be contiguous. If `src` is a
// direct last-axis Split output (or view of one) whose split axis has extent Di
// while H > 1, then H is pitched by the parent row stride and reshaping to
// [B, S, H*Di] would break zero-copy Split aliasing.
bool BreaksLastAxisSplitAliasing(Value src, int64_t H, int64_t Di, const TensorDataContext * constants) {
    if (H <= 1) {
        return false;
    }
    Value cur = src;
    for (int depth = 0; depth < 8 && cur; ++depth) {
        auto * op = cur.defining_op();
        if (!op) {
            return false;
        }
        if (IsNamed(op, "pd_op.split")) {
            Dims sections;
            if (!static_tensor::ColumnSections(op, constants, &sections)) {
                return false;
            }
            const auto dims = ValueDims(cur);
            return !dims.empty() && dims.back() == Di;
        }
        if (IsNamed(op, "pd_op.assign") || IsNamed(op, "pd_op.squeeze") || IsNamed(op, "pd_op.unsqueeze") ||
            (IsNamed(op, "pd_op.reshape") && static_tensor::Reshape(op, constants))) {
            const auto in_dims = ValueDims(op->operand_source(0));
            if (!in_dims.empty() && in_dims.back() >= H * Di) {
                return false;
            }
            cur = op->operand_source(0);
            continue;
        }
        return false;
    }
    return false;
}

struct InputLayoutMatch {
    Value                    bshd_source;  // [B, S, H, Di] or [S, H, Di] (when B == 1)
    std::vector<Operation *> matched_ops;  // ordered consumer -> producer for dead cleanup
};

// Match `[B, S, H, Di] -> Transpose([0,2,1,3]) -> [B, H, S, Di]` OR (when B==1)
// `[S, H, Di] -> Transpose([1,0,2]) -> Unsqueeze(0)/Reshape([1,H,S,Di])` OR
// `[S, H, Di] -> Unsqueeze(0)/Reshape([1,S,H,Di]) -> Transpose([0,2,1,3])`.
bool MatchHeadTransposeInput(Value                     edge,
                             int64_t                   B,
                             int64_t                   H,
                             int64_t                   S,
                             int64_t                   Di,
                             Block &                   block,
                             const TensorDataContext * constants,
                             InputLayoutMatch *        out) {
    out->matched_ops.clear();
    Value cur = edge;

    // Optional outer Unsqueeze(0) / Reshape([1, H, S, Di]) from [H, S, Di] when B == 1.
    if (B == 1) {
        if (auto * op = cur.defining_op(); op != nullptr && op->GetParent() == &block) {
            const Dims hsd{ H, S, Di };
            if (ProvenUnsqueezeAxis0(op, hsd) ||
                (static_tensor::Reshape(op, constants) && ValueDims(op->operand_source(0)) == hsd)) {
                out->matched_ops.push_back(op);
                cur = op->operand_source(0);
            }
        }
    }

    auto * tr = cur.defining_op();
    Dims   perm;
    if (!tr || tr->GetParent() != &block || !static_tensor::Permutation(tr, &perm)) {
        return false;
    }
    const Value src      = tr->operand_source(0);
    const Dims  src_dims = ValueDims(src);
    if (perm == Dims{ 0, 2, 1, 3 } && src_dims == Dims{ B, S, H, Di }) {
        out->matched_ops.push_back(tr);
        // Unwrap optional Unsqueeze(0) on [S, H, Di] when B == 1.
        Value base = src;
        if (B == 1) {
            if (auto * unsq = base.defining_op();
                unsq != nullptr && unsq->GetParent() == &block && ProvenUnsqueezeAxis0(unsq, Dims{ S, H, Di })) {
                out->matched_ops.push_back(unsq);
                base = unsq->operand_source(0);
            }
        }
        out->bshd_source = base;
        return true;
    }
    if (B == 1 && perm == Dims{ 1, 0, 2 } && src_dims == Dims{ S, H, Di }) {
        out->matched_ops.push_back(tr);
        out->bshd_source = src;
        return true;
    }
    return false;
}

struct OutputLayoutMatch {
    Operation * terminal_transpose = nullptr;
    Operation * pre_squeeze        = nullptr;  // optional Squeeze(0)/Reshape([H,S,Dv]) before 3D transpose
    Dims        terminal_dims;                 // [B, S, H, Dv] or [S, H, Dv]
};

// Match private `[B, H, S, Dv] -> Transpose([0,2,1,3]) -> [B, S, H, Dv]` OR
// (when B == 1) `[1, H, S, Dv] -> Squeeze(0)/Reshape([H,S,Dv]) -> Transpose([1,0,2]) -> [S, H, Dv]`.
bool MatchHeadUntransposeOutput(Value                      attn_out,
                                int64_t                    B,
                                int64_t                    H,
                                int64_t                    S,
                                int64_t                    Dv,
                                Block &                    block,
                                const std::vector<Value> * outputs,
                                const TensorDataContext *  constants,
                                OutputLayoutMatch *        out) {
    if (!static_tensor::Private(attn_out, outputs) || attn_out.use_begin()->index() != 0) {
        return false;
    }
    auto * first = attn_out.use_begin()->owner();
    if (!first || first->GetParent() != &block) {
        return false;
    }
    Dims perm;
    if (static_tensor::Permutation(first, &perm) && perm == Dims{ 0, 2, 1, 3 } &&
        ValueDims(first->result(0)) == Dims{ B, S, H, Dv }) {
        out->terminal_transpose = first;
        out->pre_squeeze        = nullptr;
        out->terminal_dims      = Dims{ B, S, H, Dv };
        return true;
    }
    if (B == 1) {
        const Dims hsd{ H, S, Dv };
        if (ProvenSqueeze(first, hsd) ||
            (static_tensor::Reshape(first, constants) && ValueDims(first->result(0)) == hsd)) {
            const Value mid = first->result(0);
            if (!static_tensor::Private(mid, outputs) || mid.use_begin()->index() != 0) {
                return false;
            }
            auto * second = mid.use_begin()->owner();
            if (second && second->GetParent() == &block && static_tensor::Permutation(second, &perm) &&
                perm == Dims{ 1, 0, 2 } && ValueDims(second->result(0)) == Dims{ S, H, Dv }) {
                out->pre_squeeze        = first;
                out->terminal_transpose = second;
                out->terminal_dims      = Dims{ S, H, Dv };
                return true;
            }
        }
    }
    return false;
}

bool TryRewriteAttention4DTo3D(Operation *                 attn,
                               Block &                     block,
                               std::vector<Value> *        outputs,
                               const TensorDataContext *   constants,
                               ShapeConstraintIRAnalysis * shape_analysis) {
    // Strictly unmasked pd_op.attention only: reject 4-input masked attention and swin_attention.
    if (!IsNamed(attn, "pd_op.attention") || attn->GetParent() != &block || attn->num_operands() != 3 ||
        attn->num_results() != 1) {
        return false;
    }
    const Value out_4d   = attn->result(0);
    const auto  out_type = AsTensorType(out_4d);
    if (!out_type || !glu_detail::IsFloatOrHalf(out_type.dtype())) {
        return false;
    }

    std::vector<Type> in_types;
    in_types.reserve(3);
    for (uint32_t i = 0; i < 3; ++i) {
        const Value v = attn->operand_source(i);
        if (!v || !AsTensorType(v) || ValueDtype(v) != out_type.dtype()) {
            return false;
        }
        in_types.push_back(v.type());
    }
    Dims validated_4d;
    try {
        validated_4d = paddle::dialect::ValidateAttention(in_types, attn->attributes(), /*require_static=*/true);
    } catch (const std::invalid_argument &) {
        return false;
    }
    if (validated_4d.size() != 4 || ValueDims(out_4d) != validated_4d) {
        return false;
    }

    const Dims    q_dims = ValueDims(attn->operand_source(0));
    const Dims    k_dims = ValueDims(attn->operand_source(1));
    const Dims    v_dims = ValueDims(attn->operand_source(2));
    const int64_t B = q_dims[0], H = q_dims[1], S = q_dims[2], D = q_dims[3], Dv = v_dims[3];
    if (k_dims != q_dims || v_dims[0] != B || v_dims[1] != H || v_dims[2] != S) {
        return false;
    }
    if (H > std::numeric_limits<int64_t>::max() / D || H > std::numeric_limits<int64_t>::max() / Dv) {
        return false;
    }

    std::array<InputLayoutMatch, 3> in_matches;
    const std::array<int64_t, 3>    depths{ D, D, Dv };
    for (size_t i = 0; i < 3; ++i) {
        if (!MatchHeadTransposeInput(attn->operand_source(static_cast<uint32_t>(i)), B, H, S, depths[i], block,
                                     constants, &in_matches[i]) ||
            BreaksLastAxisSplitAliasing(in_matches[i].bshd_source, H, depths[i], constants)) {
            return false;
        }
    }

    OutputLayoutMatch out_match;
    if (!MatchHeadUntransposeOutput(out_4d, B, H, S, Dv, block, outputs, constants, &out_match)) {
        return false;
    }

    // Validate target rank-3 Attention contract BEFORE mutating IR.
    auto *     ctx          = attn->ir_context();
    const auto make_3d_type = [&](int64_t depth) {
        return DenseTensorType::get(ctx, out_type.dtype(), ::common::make_ddim({ B, S, H * depth }),
                                    out_type.data_layout(), out_type.lod(), out_type.offset());
    };
    const Type qk_3d_type = make_3d_type(D);
    const Type v_3d_type  = make_3d_type(Dv);
    auto       attrs_3d   = attn->attributes();
    attrs_3d.erase("sym_shape_str");
    try {
        const auto validated_3d = paddle::dialect::ValidateAttention({ qk_3d_type, qk_3d_type, v_3d_type }, attrs_3d,
                                                                     /*require_static=*/true);
        if (validated_3d != Dims{ B, S, H * Dv }) {
            return false;
        }
    } catch (const std::invalid_argument &) {
        return false;
    }

    // All checks passed: emit rank-3 inputs, rank-3 Attention, and output Reshape.
    std::vector<Value> args_3d;
    args_3d.reserve(3);
    for (size_t i = 0; i < 3; ++i) {
        const Value src = in_matches[i].bshd_source;
        const Dims  target_dims{ B, S, H * depths[i] };
        if (ValueDims(src) == target_dims) {
            args_3d.push_back(src);
        } else {
            auto * r = EmitReshapeBefore(attn, block, src, target_dims, AsTensorType(src));
            if (!r) {
                return false;
            }
            args_3d.push_back(r->result(0));
        }
    }

    auto * attn_3d = CreateOpBefore(attn, block, "pd_op.attention", args_3d, attrs_3d, v_3d_type);
    if (!attn_3d) {
        return false;
    }
    CopySourceProvenance(out_4d, attn_3d->result(0));

    const Value old_terminal = out_match.terminal_transpose->result(0);
    Value       replacement  = attn_3d->result(0);
    if (out_match.terminal_dims != Dims{ B, S, H * Dv }) {
        auto * post = EmitReshapeBefore(out_match.terminal_transpose, block, replacement, out_match.terminal_dims,
                                        AsTensorType(old_terminal));
        if (!post) {
            return false;
        }
        replacement = post->result(0);
    }
    if (shape_analysis != nullptr) {
        shape_analysis->ShareShapeOrData(old_terminal, replacement);
    }
    ReplaceValueAndOutputs(old_terminal, replacement, outputs);
    out_match.terminal_transpose->Erase();
    if (out_match.pre_squeeze != nullptr) {
        out_match.pre_squeeze->Erase();
    }
    attn->Erase();

    // Deduplicate input-side layout ops (Q/K/V may share an input view or
    // transpose) and erase iteratively until fixpoint so shared producers whose
    // consumers become dead in another branch are cleaned up without double-free.
    std::vector<Operation *>        dead_candidates;
    std::unordered_set<Operation *> seen_candidates;
    for (const auto & match : in_matches) {
        for (Operation * dead_cand : match.matched_ops) {
            if (dead_cand != nullptr && seen_candidates.insert(dead_cand).second) {
                dead_candidates.push_back(dead_cand);
            }
        }
    }
    bool erased_any = true;
    while (erased_any) {
        erased_any = false;
        for (Operation *& dead_cand : dead_candidates) {
            if (dead_cand != nullptr && EraseIfDead(dead_cand, outputs)) {
                dead_cand  = nullptr;
                erased_any = true;
            }
        }
    }
    return true;
}

}  // namespace

AttentionLayoutPass::AttentionLayoutPass() : ::pir::Pass("attention_layout_pass", 2) {}

bool AttentionLayoutPass::CanApplyOn(::pir::Operation * op) const {
    return op != nullptr && op->isa<::pir::ModuleOp>();
}

void AttentionLayoutPass::Run(::pir::Operation * op) {
    auto module_op = op ? op->dyn_cast<::pir::ModuleOp>() : ::pir::ModuleOp{};
    if (!module_op) {
        return;
    }
    Block &                     block          = module_op.block();
    auto *                      outputs        = ::pir::GraphOutputs(*this);
    const auto *                constants      = ::pir::GraphTensors(*this);
    ShapeConstraintIRAnalysis * shape_analysis = nullptr;
    if (auto * program = op->GetParentProgram()) {
        shape_analysis = &ShapeAnalysisManager::Instance().Get(program);
    }

    // Rule 1 first: canonicalize QKV Reshape->Transpose->Split into last-axis Split.
    std::vector<Operation *> splits;
    for (auto & candidate : block) {
        if (IsNamed(&candidate, "pd_op.split")) {
            splits.push_back(&candidate);
        }
    }
    for (auto * split : splits) {
        if (split == nullptr || split->GetParent() != &block) {
            continue;
        }
        TryRewriteQkvSplit(split, block, outputs, constants, shape_analysis);
    }

    // Rule 2: lower unmasked rank-4 Attention with head transposes to rank-3 [B,S,H*D].
    std::vector<Operation *> attentions;
    for (auto & candidate : block) {
        if (IsNamed(&candidate, "pd_op.attention")) {
            attentions.push_back(&candidate);
        }
    }
    for (auto * attn : attentions) {
        if (attn == nullptr || attn->GetParent() != &block) {
            continue;
        }
        TryRewriteAttention4DTo3D(attn, block, outputs, constants, shape_analysis);
    }
}

std::unique_ptr<::pir::Pass> CreateAttentionLayoutPass() {
    return std::make_unique<AttentionLayoutPass>();
}

}  // namespace pir

REGISTER_IR_PASS(attention_layout_pass, pir::AttentionLayoutPass);
