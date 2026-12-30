// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/attention_precision_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/transpose_rewrite_pass.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

bool Boundary(Operation * op, bool quantize, const TensorDataContext & constants) {
    if (!IsNamed(op, quantize ? "pd_op.quantize_linear" : "pd_op.dequantize_linear") || op->num_operands() != 3 ||
        op->num_results() != 1 || !op->operand_source(0)) {
        return false;
    }
    const auto real    = quantize ? op->operand_source(0) : op->result(0);
    const auto integer = quantize ? op->result(0) : op->operand_source(0);
    if (!ValueDtype(real).isa<Float32Type>() || !ValueDtype(integer).isa<Int8Type>() ||
        ValueDims(real) != ValueDims(integer)) {
        return false;
    }
    for (const auto & item : op->attributes()) {
        const auto & key = item.first;
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) {
            continue;
        }
        if (key == "dtype" && !quantize) {
            if (paddle::dialect::DequantizeResultDtype(op->attributes(), Float32Type::get(op->ir_context())) !=
                ValueDtype(real)) {
                return false;
            }
        } else if (key == "quantize_type") {
            const auto type = item.second.dyn_cast<StrAttribute>();
            if (!type || type.AsString() != "pertensor") {
                return false;
            }
        } else if (key == "axis" || key == "quant_axis" || key == "block_size") {
            const auto i64 = item.second.dyn_cast<Int64Attribute>();
            const auto i32 = item.second.dyn_cast<Int32Attribute>();
            if (!i64 && !i32) {
                return false;
            }
            const auto    value = i64 ? i64.data() : i32.data();
            const int64_t rank  = ValueDims(real).size();
            if (key == "block_size" ? value != 0 : (value < -rank || value >= rank)) {
                return false;
            }
        } else {
            return false;
        }
    }
    const auto scale = op->operand_source(1), zp = op->operand_source(2);
    if (!scale || !zp || !ValueDtype(scale).isa<Float32Type>() || !ValueDtype(zp).isa<Int8Type>() ||
        ValueDims(scale) != ValueDims(zp) ||
        (!ValueDims(scale).empty() && ValueDims(scale) != std::vector<int64_t>{ 1 }) ||
        !constants.IsInitializer(scale) || !constants.IsInitializer(zp) ||
        paddle::dialect::QuantizationType(op) != "pertensor") {
        return false;
    }
    const auto scales = constants.Read(scale), zps = constants.Read(zp);
    return scales.size() == 1 && zps.size() == 1 && std::isfinite(scales[0]) && scales[0] > 0;
}

DenseTensorType HalfType(Value value) {
    const auto type = AsTensorType(value);
    return DenseTensorType::get(type.ir_context(), Float16Type::get(type.ir_context()), type.dims(), type.data_layout(),
                                type.lod(), type.offset());
}

bool ConvertClosedQuantized(Operation *                attention,
                            const TensorDataContext &  constants,
                            const std::vector<Value> & outputs) {
    if (!IsNamed(attention, "pd_op.attention") || attention->num_operands() != 3 || attention->num_results() != 1 ||
        !ValueDtype(attention->result(0)).isa<Float32Type>() ||
        !static_tensor::Private(attention->result(0), &outputs)) {
        return false;
    }
    auto use = attention->result(0).use_begin();
    if (use->index() != 0 || !Boundary(use->owner(), true, constants)) {
        return false;
    }
    std::vector<Operation *> dqs;
    std::vector<Type>        half_types;
    for (uint32_t i = 0; i < 3; ++i) {
        const auto input = attention->operand_source(i);
        if (!input) {
            return false;
        }
        auto * dq = input.defining_op();
        if (!Boundary(dq, false, constants) || static_tensor::Exported(input, &outputs)) {
            return false;
        }
        // Repeated Q/K/V edges may share a DQ, but no outside real observer may.
        for (auto edge = input.use_begin(); edge != input.use_end(); ++edge) {
            if (edge->owner() != attention) {
                return false;
            }
        }
        if (std::find(dqs.begin(), dqs.end(), dq) == dqs.end()) {
            dqs.push_back(dq);
        }
        half_types.push_back(HalfType(input));
    }
    const auto shape = paddle::dialect::ValidateAttention(half_types, attention->attributes(), false);
    if (shape != ValueDims(attention->result(0))) {
        return false;
    }
    // All boundaries and observers are checked before changing any SSA type.
    const auto dtype = paddle::dialect::DataTypeAttribute::get(attention->ir_context(), phi::DataType::FLOAT16);
    for (auto * dq : dqs) {
        dq->set_attribute("dtype", dtype);
        dq->result(0).set_type(HalfType(dq->result(0)));
    }
    attention->result(0).set_type(HalfType(attention->result(0)));
    return true;
}

// Dominance-safe cached F32 -> F16 Cast: inserted immediately after
// `src.defining_op()` (or at `block.begin()` for block arguments/initializers)
// so every use in `block` is dominated and shared values (masks, cos/sin
// caches) are cast once. Constant initializers hoist cleanly into module_init.
Value GetOrCreateHalfCast(Value                              src,
                          Block &                            block,
                          std::unordered_map<Value, Value> * cache,
                          ShapeConstraintIRAnalysis *        shape_analysis) {
    if (auto it = cache->find(src); it != cache->end()) {
        return it->second;
    }
    auto * ctx  = src.type().ir_context();
    auto * cast = Operation::Create(
        {
            src
    },
        { { "dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::FLOAT16) } }, { HalfType(src) },
        ctx->GetRegisteredOpInfo("pd_op.cast"));
    if (auto * def = src.defining_op(); def != nullptr && def->GetParent() == &block) {
        block.insert(std::next(Block::Iterator(*def)), cast);
    } else {
        block.insert(block.begin(), cast);
    }
    const Value half_val = cast->result(0);
    if (shape_analysis) {
        shape_analysis->ShareShapeOrData(src, half_val);
    }
    cache->emplace(src, half_val);
    return half_val;
}

bool StaticSingletonView(Operation * op, const TensorDataContext * constants) {
    if (IsNamed(op, "pd_op.reshape")) {
        if (!static_tensor::Reshape(op, constants)) {
            return false;
        }
        const auto non_unit = [](Value value) {
            auto dims = ValueDims(value);
            dims.erase(std::remove(dims.begin(), dims.end(), 1), dims.end());
            return dims;
        };
        return non_unit(op->operand_source(0)) == non_unit(op->result(0));
    }
    if (!IsNamed(op, "pd_op.squeeze") && !IsNamed(op, "pd_op.unsqueeze")) {
        return false;
    }
    // Imported constant axes are canonical attributes. Never rely on a declared
    // result shape to prove a runtime axis or an unresolved singleton.
    int64_t count;
    if (op->num_operands() != 1 || !static_tensor::Product(ValueDims(op->operand_source(0)), &count)) {
        return false;
    }
    try {
        const auto types = paddle::dialect::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
        return types.size() == 1 && types.front() == op->result(0).type();
    } catch (const std::invalid_argument &) {
        return false;
    }
}

// Proven view op for FP16 region boundary expansion, including H/D merge/split
// reshapes (not restricted to singleton views).
bool ProvenFp16RegionView(Operation * op, const TensorDataContext * constants) {
    if (!op || op->num_operands() == 0 || !op->operand_source(0) || op->num_results() != 1) {
        return false;
    }
    if (!ValueDtype(op->operand_source(0)).isa<Float32Type>() || !ValueDtype(op->result(0)).isa<Float32Type>()) {
        return false;
    }
    if (IsNamed(op, "pd_op.reshape")) {
        return static_tensor::Reshape(op, constants);
    }
    if (IsNamed(op, "pd_op.assign") && op->num_operands() == 1) {
        return ValueDims(op->operand_source(0)) == ValueDims(op->result(0));
    }
    if (IsNamed(op, "pd_op.squeeze") || IsNamed(op, "pd_op.unsqueeze")) {
        return StaticSingletonView(op, constants);
    }
    return false;
}

bool SafeSingleOuterAxisTranspose(Operation * op) {
    if (!op || op->num_operands() != 1 || op->num_results() != 1 || !op->operand_source(0) ||
        !ValueDtype(op->operand_source(0)).isa<Float32Type>() || !ValueDtype(op->result(0)).isa<Float32Type>()) {
        return false;
    }
    static_tensor::Dims perm;
    return static_tensor::Permutation(op, &perm) && IsSingleOuterAxisMove(perm) && ValueDims(op->result(0)).back() > 1;
}

bool IsDynamicQuantizeLinearAcceptingFp16(Operation * op) {
    if (!IsNamed(op, "pd_op.dynamic_quantize_linear") || op->num_operands() != 1 || op->num_results() != 3) {
        return false;
    }
    const Value in = op->operand_source(0);
    if (!in || !ValueDtype(in).isa<Float32Type>()) {
        return false;
    }
    const Value codes = op->result(0);
    const Value scale = op->result(1);
    const Value zp    = op->result(2);
    if (!codes || !scale || !zp) {
        return false;
    }
    const Type q_dtype = ValueDtype(codes);
    if ((!q_dtype.isa<Int8Type>() && !q_dtype.isa<UInt8Type>()) || !ValueDtype(scale).isa<Float32Type>() ||
        ValueDtype(zp) != q_dtype) {
        return false;
    }
    return ValueDims(codes) == ValueDims(in) && ValueDims(scale).empty() && ValueDims(zp).empty();
}

// Check if `mm` is an already-bound real-output INT8 MatMul whose immediate
// result can be narrowed from FP32 to FP16 without crossing any deferred
// Multiply/Add.
bool CanAbsorbFp16IntoBoundInt8Matmul(Operation * mm, Block & block, const std::vector<Value> & outputs) {
    if (!IsNamed(mm, "pd_op.matmul") || mm->GetParent() != &block || mm->num_operands() != 9 ||
        mm->num_results() != 1) {
        return false;
    }
    const Value res = mm->result(0);
    if (!ValueDtype(res).isa<Float32Type>() || !static_tensor::Private(res, &outputs)) {
        return false;
    }
    const auto precision = mm->attribute("precision").dyn_cast<StrAttribute>();
    if (!precision || precision.AsString() != "int8") {
        return false;
    }
    if (!mm->operand_source(0) || !mm->operand_source(1) || !ValueDtype(mm->operand_source(0)).isa<Int8Type>() ||
        !ValueDtype(mm->operand_source(1)).isa<Int8Type>() || mm->operand_source(7) || mm->operand_source(8)) {
        return false;
    }
    if (mm->HasAttribute("quantize_type_out") || mm->HasAttribute("quant_axis_out")) {
        return false;
    }
    auto test_attrs         = mm->attributes();
    test_attrs["out_dtype"] = paddle::dialect::DataTypeAttribute::get(mm->ir_context(), phi::DataType::FLOAT16);
    try {
        return paddle::dialect::MatmulResultDtype(mm->operands_source(), test_attrs).isa<Float16Type>();
    } catch (const std::invalid_argument &) {
        return false;
    }
}

// Walk outwards from Attention. Only move as far as the last permutation:
// views by themselves save no traffic and may belong to the packed path.
std::vector<Operation *> PrivateLayout(Value                      edge,
                                       bool                       input,
                                       Block &                    block,
                                       const std::vector<Value> & outputs,
                                       const TensorDataContext *  constants) {
    std::vector<Operation *> path;
    size_t                   end = 0;
    while (static_tensor::Private(edge, &outputs)) {
        if (!input && edge.use_begin()->index() != 0) {
            break;
        }
        auto * op = input ? edge.defining_op() : edge.use_begin()->owner();
        if (!op || op->GetParent() != &block || op->num_operands() == 0 || !op->operand_source(0) ||
            op->num_results() != 1 || !ValueDtype(op->operand_source(0)).isa<Float32Type>() ||
            !ValueDtype(op->result(0)).isa<Float32Type>()) {
            break;
        }
        static_tensor::Dims perm;
        if (static_tensor::Permutation(op, &perm)) {
            // Keep matrix transposes in their original dtype. A multi-step
            // decomposition can move the last axis even when the final perm does not.
            if (!IsSingleOuterAxisMove(perm) || ValueDims(op->result(0)).back() <= 1) {
                break;
            }
            end = path.size() + 1;
        } else if (!StaticSingletonView(op, constants)) {
            break;
        }
        path.push_back(op);
        edge = input ? op->operand_source(0) : op->result(0);
    }
    path.resize(end);
    return path;
}

struct UpstreamRegionPlan {
    // Ops whose results will be converted to FP16 (in consumer->producer order
    // per branch, plus optional shared split and pre-split private views).
    // Strictly limited to bit-equivalent view/transpose/Split ops — never
    // crosses arithmetic ops (Multiply/Divide/RotaryEmbedding) so FP32->FP16
    // conversion cannot amplify or overflow pre-scale/pre-RoPE magnitudes.
    std::array<std::vector<Operation *>, 3> branch_ops;
    Operation *                             shared_split = nullptr;
    std::vector<Operation *>                pre_split_views;
    // Boundary inputs to convert to FP16:
    //  - If shared_split != nullptr: single boundary `shared_boundary`, optional
    //    `shared_bound_int8_mm` to narrow directly.
    //  - Otherwise: per-branch `branch_boundaries[i]` and optional
    //    `branch_bound_int8_mm[i]`.
    Value                                   shared_boundary;
    Operation *                             shared_bound_int8_mm = nullptr;
    std::array<Value, 3>                    branch_boundaries;
    std::array<Operation *, 3>              branch_bound_int8_mm{ nullptr, nullptr, nullptr };
};

// Collect and validate the upstream Q/K/V FP16 cast-hoisting region before
// mutating any SSA edge. Only crosses strictly bit-equivalent views,
// single-outer-axis transposes, and closed 3-output QKV Splits, and optionally
// absorbs the boundary Cast(F32->F16) into an immediately adjacent private
// bound real-output INT8 MatMul epilogue. Never crosses Multiply/Divide or
// RotaryEmbedding.
bool CollectUpstreamFp16Region(Operation *                attention,
                               Block &                    block,
                               const std::vector<Value> & outputs,
                               const TensorDataContext *  constants,
                               UpstreamRegionPlan *       plan) {
    if (!IsNamed(attention, "pd_op.attention") || (attention->num_operands() != 3 && attention->num_operands() != 4)) {
        return false;
    }

    for (size_t i = 0; i < 3; ++i) {
        Value edge = attention->operand_source(static_cast<uint32_t>(i));
        while (static_tensor::Private(edge, &outputs)) {
            auto * op = edge.defining_op();
            if (!op || op->GetParent() != &block || op->num_operands() == 0 || !op->operand_source(0) ||
                op->num_results() != 1) {
                break;
            }
            if (ProvenFp16RegionView(op, constants) || SafeSingleOuterAxisTranspose(op)) {
                plan->branch_ops[i].push_back(op);
                edge = op->operand_source(0);
                continue;
            }
            break;
        }
        plan->branch_boundaries[i] = edge;
    }

    // Check if any branch boundary comes from a pd_op.split.
    Operation * seen_split = nullptr;
    for (size_t i = 0; i < 3; ++i) {
        auto * def = plan->branch_boundaries[i].defining_op();
        if (IsNamed(def, "pd_op.split")) {
            seen_split = def;
            break;
        }
    }

    if (seen_split != nullptr) {
        // Every Q/K/V branch must come from a distinct result of this exact
        // 3-output Split, and NO sibling may have an external FP32 observer or
        // graph output export.
        if (seen_split->GetParent() != &block || seen_split->num_operands() < 1 || !seen_split->operand_source(0) ||
            !ValueDtype(seen_split->operand_source(0)).isa<Float32Type>() || seen_split->num_results() != 3) {
            return false;
        }
        std::unordered_set<Value> claimed;
        for (size_t i = 0; i < 3; ++i) {
            const Value b = plan->branch_boundaries[i];
            if (b.defining_op() != seen_split || !claimed.insert(b).second) {
                return false;
            }
        }
        for (uint32_t r = 0; r < seen_split->num_results(); ++r) {
            const Value res = seen_split->result(r);
            if (!ValueDtype(res).isa<Float32Type>() || !claimed.count(res) || !static_tensor::Private(res, &outputs)) {
                return false;
            }
        }

        // Walk through strictly private views between QKV producer and Split.
        Value                    src = seen_split->operand_source(0);
        std::vector<Operation *> pre_views;
        while (static_tensor::Private(src, &outputs)) {
            auto * op = src.defining_op();
            if (!op || op->GetParent() != &block || !ProvenFp16RegionView(op, constants)) {
                break;
            }
            pre_views.push_back(op);
            src = op->operand_source(0);
        }
        plan->shared_split    = seen_split;
        plan->pre_split_views = std::move(pre_views);
        plan->shared_boundary = src;
        if (CanAbsorbFp16IntoBoundInt8Matmul(src.defining_op(), block, outputs)) {
            plan->shared_bound_int8_mm = src.defining_op();
        }
        return true;
    }

    // Separate Q/K/V projections (no shared split): narrow distinct immediately
    // adjacent private bound real-output INT8 MatMul producers to FP16 epilogue.
    bool                            has_benefit = false;
    std::unordered_set<Operation *> absorbed_mms;
    for (size_t i = 0; i < 3; ++i) {
        const Value b = plan->branch_boundaries[i];
        if (static_tensor::Private(b, &outputs)) {
            auto * def = b.defining_op();
            if (CanAbsorbFp16IntoBoundInt8Matmul(def, block, outputs) && absorbed_mms.insert(def).second) {
                plan->branch_bound_int8_mm[i] = def;
                has_benefit                   = true;
            }
        }
    }
    return has_benefit;
}

// Walk downstream from Attention output to check if it feeds ONLY a
// `pd_op.dynamic_quantize_linear` through private views / single-outer-axis
// transposes (no external FP32 observer).
bool MatchDownstreamDynamicQuantize(Value                      attn_out,
                                    Block &                    block,
                                    const std::vector<Value> & outputs,
                                    const TensorDataContext *  constants,
                                    std::vector<Operation *> * view_chain) {
    view_chain->clear();
    Value edge = attn_out;
    while (static_tensor::Private(edge, &outputs)) {
        if (edge.use_begin()->index() != 0) {
            return false;
        }
        auto * op = edge.use_begin()->owner();
        if (!op || op->GetParent() != &block) {
            return false;
        }
        if (IsDynamicQuantizeLinearAcceptingFp16(op)) {
            return true;
        }
        if (ProvenFp16RegionView(op, constants) || SafeSingleOuterAxisTranspose(op)) {
            view_chain->push_back(op);
            edge = op->result(0);
            continue;
        }
        return false;
    }
    return false;
}

bool ConvertFloatingToHalf(Operation *                        attention,
                           Block &                            block,
                           std::vector<Value> *               outputs,
                           bool                               move_casts,
                           bool                               expand_fp16_region,
                           const TensorDataContext *          constants,
                           std::unordered_map<Value, Value> * f32_to_f16_cache,
                           ShapeConstraintIRAnalysis *        shape_analysis) {
    const bool swin = IsNamed(attention, "pd_op.swin_attention");
    if (!swin && !IsNamed(attention, "pd_op.attention")) {
        return false;
    }
    const uint32_t n_in = attention->num_operands();
    if ((swin ? n_in != 5 : (n_in != 3 && n_in != 4)) || attention->num_results() != 1) {
        return false;
    }
    Value result = attention->result(0);
    if (!ValueDtype(result).isa<Float32Type>()) {
        return false;
    }

    std::vector<Type> half_types;
    half_types.reserve(n_in);
    for (uint32_t i = 0; i < n_in; ++i) {
        const Value input = attention->operand_source(i);
        if (!input || !ValueDtype(input).isa<Float32Type>()) {
            return false;
        }
        half_types.push_back(HalfType(input));
    }
    try {
        const auto shape = swin ? paddle::dialect::ValidateSwinAttention(half_types, attention->attributes(), false) :
                                  paddle::dialect::ValidateAttention(half_types, attention->attributes(), false);
        if (shape != ValueDims(result)) {
            return false;
        }
    } catch (const std::invalid_argument &) {
        return false;
    }

    // All operands and the FP16 contract are validated before mutating IR.
    UpstreamRegionPlan upstream_plan;
    const bool         use_upstream_region = expand_fp16_region && outputs != nullptr && !swin &&
                                     CollectUpstreamFp16Region(attention, block, *outputs, constants, &upstream_plan);

    if (use_upstream_region) {
        // Rewrite the validated upstream Q/K/V bit-equivalent layout/Split region as a single atomic unit.
        if (upstream_plan.shared_split != nullptr) {
            if (upstream_plan.shared_bound_int8_mm != nullptr) {
                auto * mm = upstream_plan.shared_bound_int8_mm;
                mm->set_attribute("out_dtype",
                                  paddle::dialect::DataTypeAttribute::get(mm->ir_context(), phi::DataType::FLOAT16));
                mm->result(0).set_type(HalfType(mm->result(0)));
            } else {
                const Value half_src =
                    GetOrCreateHalfCast(upstream_plan.shared_boundary, block, f32_to_f16_cache, shape_analysis);
                Operation * entry = upstream_plan.pre_split_views.empty() ? upstream_plan.shared_split :
                                                                            upstream_plan.pre_split_views.back();
                entry->operand(0).set_source(half_src);
            }
            for (auto * view : upstream_plan.pre_split_views) {
                view->result(0).set_type(HalfType(view->result(0)));
            }
            for (uint32_t r = 0; r < upstream_plan.shared_split->num_results(); ++r) {
                upstream_plan.shared_split->result(r).set_type(HalfType(upstream_plan.shared_split->result(r)));
            }
        } else {
            for (size_t i = 0; i < 3; ++i) {
                if (upstream_plan.branch_bound_int8_mm[i] != nullptr) {
                    auto * mm = upstream_plan.branch_bound_int8_mm[i];
                    mm->set_attribute(
                        "out_dtype", paddle::dialect::DataTypeAttribute::get(mm->ir_context(), phi::DataType::FLOAT16));
                    mm->result(0).set_type(HalfType(mm->result(0)));
                } else {
                    const Value half_src = GetOrCreateHalfCast(upstream_plan.branch_boundaries[i], block,
                                                               f32_to_f16_cache, shape_analysis);
                    if (upstream_plan.branch_ops[i].empty()) {
                        attention->operand(static_cast<uint32_t>(i)).set_source(half_src);
                    } else {
                        upstream_plan.branch_ops[i].back()->operand(0).set_source(half_src);
                    }
                }
            }
        }
        // Convert branch ops (views, single-axis transposes) to FP16.
        for (size_t i = 0; i < 3; ++i) {
            for (auto * op : upstream_plan.branch_ops[i]) {
                op->result(0).set_type(HalfType(op->result(0)));
            }
        }
        // Optional mask operand (slot 3) uses the same cached cast.
        for (uint32_t i = 3; i < n_in; ++i) {
            const Value half_mask =
                GetOrCreateHalfCast(attention->operand_source(i), block, f32_to_f16_cache, shape_analysis);
            attention->operand(i).set_source(half_mask);
        }
    } else {
        for (uint32_t i = 0; i < n_in; ++i) {
            const Value src = attention->operand_source(i);
            if (move_casts && i < 3) {
                const auto path = PrivateLayout(src, true, block, *outputs, constants);
                if (!path.empty()) {
                    auto *     first = path.back();
                    const auto raw   = first->operand_source(0);
                    const auto half  = GetOrCreateHalfCast(raw, block, f32_to_f16_cache, shape_analysis);
                    first->operand(0).set_source(half);
                    for (auto * op : path) {
                        op->result(0).set_type(HalfType(op->result(0)));
                    }
                    continue;
                }
            }
            const Value half_val = GetOrCreateHalfCast(src, block, f32_to_f16_cache, shape_analysis);
            attention->operand(i).set_source(half_val);
        }
    }

    // Downstream FP16 boundary: if Default FP16 region expansion is enabled and
    // Attention feeds exclusively a DynamicQuantizeLinear through private views/
    // single-axis transposes, feed DQL directly in FP16 with zero F16->F32 Cast.
    if (expand_fp16_region && outputs != nullptr) {
        std::vector<Operation *> down_views;
        if (MatchDownstreamDynamicQuantize(result, block, *outputs, constants, &down_views)) {
            result.set_type(HalfType(result));
            for (auto * op : down_views) {
                op->result(0).set_type(HalfType(op->result(0)));
            }
            return true;
        }
    }

    auto * anchor = attention;
    if (move_casts) {
        for (auto * op : PrivateLayout(result, false, block, *outputs, constants)) {
            result.set_type(HalfType(result));
            anchor = op;
            result = op->result(0);
        }
    }
    std::vector<OpOperand> old_uses;
    for (auto it = result.use_begin(); it != result.use_end(); ++it) {
        old_uses.push_back(*it);
    }
    const Type original_type = result.type();
    result.set_type(HalfType(result));

    auto * ctx      = attention->ir_context();
    auto * out_cast = Operation::Create(
        {
            result
    },
        { { "dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::FLOAT32) } }, { original_type },
        ctx->GetRegisteredOpInfo("pd_op.cast"));
    block.insert(std::next(Block::Iterator(*anchor)), out_cast);
    const Value restored = out_cast->result(0);
    if (shape_analysis) {
        shape_analysis->ShareShapeOrData(result, restored);
    }
    for (auto & use : old_uses) {
        use.set_source(restored);
    }
    if (outputs != nullptr) {
        for (auto & out : *outputs) {
            if (out == result) {
                out = restored;
            }
        }
    }
    return true;
}

class HalfDynamicQuantizeCleanPass : public Pass {
  public:
    HalfDynamicQuantizeCleanPass() : Pass("half_dynamic_quantize_clean_pass", 1) {}

    void Run(Operation * op) override {
        auto module_op = op ? op->dyn_cast<ModuleOp>() : ModuleOp{};
        if (!module_op) {
            return;
        }
        auto &       block     = module_op.block();
        auto *       outputs   = ::pir::GraphOutputs(*this);
        const auto * constants = ::pir::GraphTensors(*this);

        std::vector<Operation *> dqls;
        for (auto & candidate : block) {
            if (IsDynamicQuantizeLinearAcceptingFp16(&candidate)) {
                dqls.push_back(&candidate);
            }
        }
        for (auto * dql : dqls) {
            if (!dql || dql->GetParent() != &block) {
                continue;
            }
            // Walk upstream from DQL through strictly private FP32 views to an
            // F16 -> F32 pd_op.cast. F16 -> F32 -> DQL is bit-identical to F16 -> DQL.
            std::vector<Operation *> views;
            Value                    edge = dql->operand_source(0);
            while (edge && edge.defining_op() && edge.defining_op()->GetParent() == &block) {
                auto * def = edge.defining_op();
                if (IsNamed(def, "pd_op.cast") && def->num_operands() == 1 && def->num_results() == 1 &&
                    def->operand_source(0) && ValueDtype(def->operand_source(0)).isa<Float16Type>() &&
                    ValueDims(def->operand_source(0)) == ValueDims(edge)) {
                    const Value f16_src = def->operand_source(0);
                    if (views.empty()) {
                        dql->operand(0).set_source(f16_src);
                    } else {
                        views.back()->operand(0).set_source(f16_src);
                        for (auto * view : views) {
                            view->result(0).set_type(HalfType(view->result(0)));
                        }
                    }
                    if (def->use_empty() && !static_tensor::Exported(def->result(0), outputs)) {
                        def->Erase();
                    }
                    break;
                }
                if (!outputs || !static_tensor::Private(edge, outputs) || !ProvenFp16RegionView(def, constants)) {
                    break;
                }
                views.push_back(def);
                edge = def->operand_source(0);
            }
        }
    }
};

}  // namespace

AttentionPrecisionPass::AttentionPrecisionPass(bool cast_fp32_to_fp16, bool move_casts, bool expand_fp16_region) :
    Pass("attention_precision_pass", 1),
    cast_fp32_to_fp16_(cast_fp32_to_fp16),
    move_casts_(move_casts),
    expand_fp16_region_(expand_fp16_region) {}

void AttentionPrecisionPass::Run(Operation * op) {
    const auto * constants = ::pir::GraphTensors(*this);
    auto *       outputs   = ::pir::GraphOutputs(*this);
    if (!cast_fp32_to_fp16_ && (!constants || !outputs)) {
        return;
    }

    Block &                  block = op->dyn_cast<ModuleOp>().block();
    std::vector<Operation *> candidates;
    for (auto & candidate : block) {
        if (IsNamed(&candidate, "pd_op.attention") || IsNamed(&candidate, "pd_op.swin_attention")) {
            candidates.push_back(&candidate);
        }
    }
    if (candidates.empty()) {
        return;
    }

    ShapeConstraintIRAnalysis * shape_analysis = nullptr;
    if (auto * program = op->GetParentProgram()) {
        shape_analysis = &ShapeAnalysisManager::Instance().Get(program);
    }
    std::unordered_map<Value, Value> f32_to_f16_cache;
    for (auto * candidate : candidates) {
        if (constants && outputs && ConvertClosedQuantized(candidate, *constants, *outputs)) {
            continue;
        }
        if (cast_fp32_to_fp16_) {
            ConvertFloatingToHalf(candidate, block, outputs, move_casts_ && outputs, expand_fp16_region_ && outputs,
                                  constants, &f32_to_f16_cache, shape_analysis);
        }
    }
}

std::unique_ptr<Pass> CreateAttentionPrecisionPass(bool cast_fp32_to_fp16, bool move_casts, bool expand_fp16_region) {
    return std::make_unique<AttentionPrecisionPass>(cast_fp32_to_fp16, move_casts, expand_fp16_region);
}

std::unique_ptr<Pass> CreateHalfDynamicQuantizeCleanPass() {
    return std::make_unique<HalfDynamicQuantizeCleanPass>();
}

}  // namespace pir

REGISTER_IR_PASS(attention_precision_pass, pir::AttentionPrecisionPass);
REGISTER_IR_PASS(half_dynamic_quantize_clean_pass, pir::HalfDynamicQuantizeCleanPass);
