// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {
using Dims = std::vector<int64_t>;

bool MatmulWithTranspose(Operation * op, bool trans_b) {
    if (!IsNamed(op, "pd_op.matmul") || op->num_operands() < 2 || op->num_results() != 1) return false;
    // Gemm shares the PIR name with MatMul. Do not erase scaling or any
    // unsupported epilogue/quantization semantics before specialization checks.
    for (const auto & item : op->attributes()) {
        const auto & key = item.first;
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0 ||
            key == "transA" || key == "transB") continue;
        if (key == "precision") {
            auto value = item.second.dyn_cast<StrAttribute>();
            if (!value || value.AsString() != "float") return false;
        } else if (key == "alpha" || key == "beta") {
            auto value = item.second.dyn_cast<FloatAttribute>();
            if (!value || value.data() != 1.0f) return false;
        } else {
            return false;
        }
    }
    for (const char * name : {"transA", "transB"}) {
        auto attr = op->attribute(name);
        const bool expected = std::string(name) == "transB" && trans_b;
        if (attr ? (!attr.isa<BoolAttribute>() || attr.dyn_cast<BoolAttribute>().data() != expected) : expected) return false;
    }
    for (uint32_t i = 2; i < op->num_operands(); ++i) if (op->operand_source(i)) return false;
    return true;
}

bool PlainMatmul(Operation * op) { return MatmulWithTranspose(op, false); }

bool SoftmaxOnLastAxis(Operation * op, int64_t rank) {
    const auto attr = op->attribute("axis");
    if (!attr) return true;  // The PIR Softmax default is -1.
    const auto axis = ReadIntegerAttr(attr);
    return axis == -1 || axis == rank - 1;
}

bool Transpose(Operation * op, const Dims & perm) {
    return IsNamed(op, "pd_op.transpose") && ReadIntegerArrayAttr(op->attribute("perm")) == perm;
}

bool Private(Value value, const std::vector<Value> * outputs) {
    return value && value.HasOneUse() &&
           (!outputs || std::find(outputs->begin(), outputs->end(), value) == outputs->end());
}

bool OneElement(Value value) {
    if (!value || !value.type().isa<DenseTensorType>()) return false;
    const auto dims = ValueDims(value);
    return std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim == 1; });
}

// Scalar broadcasting views change no bytes. Prove their axes/shape rather than
// treating an arbitrary producer with a one-element result as a constant.
bool ScalarView(Operation * op, const TensorDataContext * constants) {
    if (!op || op->num_results() != 1 || op->num_operands() < 1 || op->num_operands() > 2 ||
        !OneElement(op->operand_source(0)) || !OneElement(op->result(0)) ||
        ValueDtype(op->operand_source(0)) != ValueDtype(op->result(0))) return false;
    if (IsNamed(op, "pd_op.reshape")) return static_tensor::Reshape(op, constants);
    const bool squeeze = IsNamed(op, "pd_op.squeeze");
    if (!squeeze && !IsNamed(op, "pd_op.unsqueeze")) return false;
    Dims axes;
    // Canonical pd_op uses axis; accept older shared-PIR producers during migration.
    const auto attr = op->HasAttribute("axis") ? op->attribute("axis") : op->attribute("axes");
    if (attr) {
        const auto array = ReadIntegerArrayAttr(attr);
        if (!array) return false;
        axes = *array;
    }
    if (op->num_operands() > 1 && op->operand_source(1)) {
        Dims values;
        if (!static_tensor::Integers(op->operand_source(1), constants, &values) ||
            (attr && axes != values)) return false;
        axes = std::move(values);
    } else if (!squeeze && !attr) return false;
    const auto input_rank = ValueDims(op->operand_source(0)).size();
    const auto output_rank = ValueDims(op->result(0)).size();
    if (squeeze && axes.empty()) return output_rank == 0;
    const int64_t rank = squeeze ? input_rank : output_rank;
    std::vector<bool> seen(rank);
    for (auto axis : axes) {
        if (axis < -rank || axis >= rank) return false;
        if (axis < 0) axis += rank;
        if (seen[axis]) return false;
        seen[axis] = true;
    }
    return squeeze ? input_rank == output_rank + axes.size() : output_rank == input_rank + axes.size();
}

Value ScalarInitializer(Value value, const TensorDataContext * constants) {
    if (!constants || !OneElement(value)) return {};
    while (!constants->IsInitializer(value)) {
        auto * view = value.defining_op();
        if (!ScalarView(view, constants)) return {};
        value = view->operand_source(0);
    }
    return value;
}

// Only exact power-of-two divisors may move from Div into a multiply scale.
// General reciprocal rounding is an observable arithmetic change.
bool MatchScale(Value * value, float * scale, std::vector<Operation *> * chain,
                const TensorDataContext * constants) {
    auto * op = value->defining_op();
    const bool divide = IsNamed(op, "pd_op.divide");
    if (!divide && !IsNamed(op, "pd_op.multiply")) return true;
    if (!constants || op->num_results() != 1 || op->num_operands() < 2 ||
        !op->operand_source(0) || !op->operand_source(1)) return false;
    for (uint32_t i = 2; i < op->num_operands(); ++i) if (op->operand_source(i)) return false;
    for (const auto & item : op->attributes()) {
        if (item.first == "sym_shape_str" || item.first.rfind("spine.",0) == 0) continue;
        if (item.first != "precision" || !item.second.isa<StrAttribute>() ||
            item.second.dyn_cast<StrAttribute>().AsString() != "float") return false;
    }
    for (int side = 1; side >= (divide ? 1 : 0); --side) {
        const auto c = ScalarInitializer(op->operand_source(side), constants);
        if (!c || ValueDtype(c) != ValueDtype(*value)) continue;
        const auto input = op->operand_source(1-side);
        // A one-element initializer is scalar only when broadcasting preserves
        // the data operand's layout and dtype; do not infer a reshape here.
        if (ValueDims(input) != ValueDims(*value) || ValueDtype(input) != ValueDtype(*value)) continue;
        const auto data = constants->Read(c);
        if (data.size() != 1 || !std::isfinite(data[0])) continue;
        double factor = data[0];
        if (divide) {
            int exponent = 0;
            if (std::frexp(std::abs(factor), &exponent) != 0.5) continue;
            factor = 1.0 / factor;
        }
        const float rounded = static_cast<float>(factor);
        if (!std::isfinite(rounded) || static_cast<double>(rounded) != factor) continue;
        // Attention narrows the scalar to the input dtype before multiplying.
        // A reciprocal that overflows FP16 would change even zero / divisor.
        if (divide && ValueDtype(*value).isa<Float16Type>() &&
            static_cast<float>(phi::dtype::float16(rounded)) != rounded) continue;
        *scale = rounded;
        *value = op->operand_source(1-side);
        chain->push_back(op);
        return true;
    }
    return false;
}

Dims HeadPermutation(bool key, bool collapsed) {
    return collapsed ? (key ? Dims{1,2,0} : Dims{1,0,2}) :
                       (key ? Dims{0,2,3,1} : Dims{0,2,1,3});
}

// Shared split proof for direct floating views and views separated by retained
// scalar pointwise boundaries. Equal element counts alone do not prove heads.
bool PackedSplitInput(Value split, bool collapsed, int64_t B, int64_t H, int64_t S, int64_t D,
                       Value * raw, const TensorDataContext * constants) {
    if (!static_tensor::Reshape(split.defining_op(), constants)) return false;
    if (ValueDims(split) != (collapsed ? Dims{S,H,D} : Dims{B,S,H,D})) return false;
    *raw = split.defining_op()->operand_source(0);
    const auto shape = ValueDims(*raw);
    return shape == Dims{B,S,H*D} || shape == Dims{B*S,H*D} ||
           (collapsed && shape == Dims{S,1,H*D});
}

// Recognize only a proved split-head permutation. In the collapsed exporter
// form, B=1 makes [S,1,E] and [1,S,E] order-preserving views of the same bytes.
bool PackedInput(Value value, bool key, bool collapsed, int64_t B, int64_t H, int64_t S, int64_t D,
                 Value * raw, float * scale, bool scaled_after_transpose,
                 std::vector<Operation *> * chain, const TensorDataContext * constants) {
    auto * trans = value.defining_op();
    if (!Transpose(trans, HeadPermutation(key, collapsed))) return false;
    auto split = trans->operand_source(0);
    // A permutation commutes with one same-dtype scalar multiplication, but
    // two scales on opposite sides still have two observable rounding stages.
    if (scaled_after_transpose &&
        (IsNamed(split.defining_op(), "pd_op.multiply") || IsNamed(split.defining_op(), "pd_op.divide"))) return false;
    if (!MatchScale(&split, scale, chain, constants)) return false;
    if (!PackedSplitInput(split, collapsed, B, H, S, D, raw, constants)) return false;
    chain->push_back(trans);
    chain->push_back(split.defining_op());
    return true;
}

AttributeMap ShapeAttrs(IrContext * ctx, const Dims & shape) {
    std::vector<Attribute> dims;
    for (auto d : shape) dims.push_back(Int64Attribute::get(ctx,d));
    return {{"shape", ArrayAttribute::get(ctx,dims)}};
}

// Per-tensor encoding validation is shared by internal QDQ omission and exact
// relocation of external boundaries through proved head-layout permutations.
bool ScalarEncoding(Operation * op, const TensorDataContext * constants, std::vector<double> * encoding) {
    const bool quantize = IsNamed(op, "pd_op.quantize_linear");
    if ((!quantize && !IsNamed(op, "pd_op.dequantize_linear")) || !constants ||
        op->num_operands() != 3 || op->num_results() != 1 || !op->operand_source(0)) return false;
    const auto real = quantize ? op->operand_source(0) : op->result(0);
    const auto integer = quantize ? op->result(0) : op->operand_source(0);
    if ((!ValueDtype(real).isa<Float32Type>() && !ValueDtype(real).isa<Float16Type>()) ||
        !ValueDtype(integer).isa<Int8Type>() || ValueDims(real) != ValueDims(integer)) return false;
    for (const auto & item : op->attributes()) {
        const auto & key = item.first;
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0) continue;
        if (key == "quantize_type") {
            const auto type = item.second.dyn_cast<StrAttribute>();
            if (!type || type.AsString() != "pertensor") return false;
        } else if (key == "axis" || key == "quant_axis" || key == "block_size") {
            const auto i64 = item.second.dyn_cast<Int64Attribute>();
            const auto i32 = item.second.dyn_cast<Int32Attribute>();
            if ((!i64 && !i32) || (key == "block_size" && (i64 ? i64.data() : i32.data()) != 0)) return false;
        } else return false;
    }
    const auto scale = op->operand_source(1), zp = op->operand_source(2);
    if (!OneElement(scale) || !OneElement(zp) || !constants->IsInitializer(scale) ||
        !constants->IsInitializer(zp) || !ValueDtype(scale).isa<Float32Type>() ||
        !ValueDtype(zp).isa<Int8Type>() || ValueDims(scale) != ValueDims(zp) ||
        (!ValueDims(scale).empty() && ValueDims(scale) != Dims{1}) ||
        paddle::dialect::QuantizationType(op) != "pertensor") return false;
    const auto s = constants->Read(scale), z = constants->Read(zp);
    if (s.size() != 1 || z.size() != 1 || !std::isfinite(s[0]) || s[0] <= 0 ||
        !std::isfinite(z[0]) || z[0] < -128 || z[0] > 127 || std::trunc(z[0]) != z[0]) return false;
    *encoding = {s[0], z[0]};
    return true;
}

// Only the private score/probability pairs are deliberately omitted. This is
// the Attention approximation policy, not a general QDQ identity rule.
bool InternalQdq(Value value, Value * source, std::vector<Operation *> * chain,
                 const std::vector<Value> * outputs, const TensorDataContext * constants) {
    if (!value || !Private(value, outputs)) return false;
    auto * dq = value.defining_op();
    std::vector<double> dq_encoding, q_encoding;
    if (!IsNamed(dq, "pd_op.dequantize_linear") || !ScalarEncoding(dq, constants, &dq_encoding)) return false;
    auto * q = dq->operand_source(0).defining_op();
    if (!IsNamed(q, "pd_op.quantize_linear") || !ScalarEncoding(q, constants, &q_encoding) ||
        !Private(q->result(0), outputs) || q_encoding != dq_encoding ||
        ValueDtype(q->operand_source(0)) != ValueDtype(value)) return false;
    *source = q->operand_source(0);
    chain->push_back(dq);
    chain->push_back(q);
    return true;
}

struct QdqCore {
    Operation * pv{};
    std::vector<Value> inputs;
    std::vector<Operation *> chain;
    Dims shape;
    bool collapsed{};
    int64_t batch{}, heads{}, sequence{}, depth{};
};

bool MatchQdqCore(Operation * pv, const std::vector<Value> * outputs,
                  const TensorDataContext * constants, QdqCore * core) {
    if (!PlainMatmul(pv)) return false;
    Value probability;
    if (!InternalQdq(pv->operand_source(0), &probability, &core->chain, outputs, constants)) return false;
    auto * softmax = probability.defining_op();
    if (!IsNamed(softmax, "pd_op.softmax") || softmax->num_operands() != 1 || softmax->num_results() != 1 ||
        !Private(probability, outputs)) return false;
    for (const auto & item : softmax->attributes()) {
        if (item.first == "sym_shape_str" || item.first.rfind("spine.", 0) == 0) continue;
        if (item.first != "axis") return false;
    }
    Value score;
    if (!InternalQdq(softmax->operand_source(0), &score, &core->chain, outputs, constants)) return false;
    auto * qk = score.defining_op();
    if (!PlainMatmul(qk) || !Private(score, outputs)) return false;
    const auto q = qk->operand_source(0), k = qk->operand_source(1), v = pv->operand_source(1);
    if (!q || !k || !v) return false;
    const auto qs = ValueDims(q);
    if (qs.size() != 3 && qs.size() != 4) return false;
    const bool collapsed = qs.size() == 3;
    const int64_t B = collapsed ? 1 : qs[0], H = qs[qs.size()-3], S = qs[qs.size()-2], D = qs.back();
    if (B <= 0 || H <= 0 || S <= 0 || D <= 0 || H > INT64_MAX / D || B > INT64_MAX / S) return false;
    const Dims ks = collapsed ? Dims{H,D,S} : Dims{B,H,D,S};
    const Dims scores = collapsed ? Dims{H,S,S} : Dims{B,H,S,S};
    if (ValueDims(k) != ks || ValueDims(v) != qs || ValueDims(pv->result(0)) != qs ||
        ValueDims(score) != scores || ValueDims(probability) != scores) return false;
    if (!SoftmaxOnLastAxis(softmax, scores.size())) return false;
    const auto dtype = ValueDtype(q);
    if ((!dtype.isa<Float32Type>() && !dtype.isa<Float16Type>()) || ValueDtype(k) != dtype ||
        ValueDtype(v) != dtype || ValueDtype(score) != dtype || ValueDtype(probability) != dtype ||
        ValueDtype(pv->result(0)) != dtype) return false;
    core->pv = pv;
    core->inputs = {q, k, v};
    core->shape = qs;
    core->collapsed = collapsed;
    core->batch = B; core->heads = H; core->sequence = S; core->depth = D;
    core->chain.insert(core->chain.begin() + 2, softmax);
    core->chain.push_back(qk);
    return true;
}

// Recorded from consumers to producers; emission reverses this order. Scalar
// arithmetic keeps its original scalar SSA producer (including scalar DQ).
struct PointwiseBoundary {
    Operation * op;
    uint32_t data_slot;
};

bool PointwiseBoundaryOp(Operation * op) {
    return IsNamed(op, "pd_op.quantize_linear") || IsNamed(op, "pd_op.dequantize_linear") ||
           IsNamed(op, "pd_op.multiply") || IsNamed(op, "pd_op.divide");
}

// Validation is independent of ownership. Ordinary peeling still requires a
// private chain; the channel-major matcher separately proves every shared use.
bool MatchPointwiseBoundary(Value value, PointwiseBoundary * boundary,
                             const TensorDataContext * constants) {
    auto * op = value.defining_op();
    uint32_t slot = 0;
    if (IsNamed(op, "pd_op.quantize_linear") || IsNamed(op, "pd_op.dequantize_linear")) {
        std::vector<double> encoding;
        if (!ScalarEncoding(op, constants, &encoding)) return false;
        for (const char * key : {"axis", "quant_axis"}) {
            const auto attr = op->attribute(key);
            if (!attr) continue;
            const auto axis = ReadIntegerAttr(attr);
            const auto rank = static_cast<int64_t>(ValueDims(value).size());
            // Scalar encodings do not use the axis. Still keep a retained
            // attribute valid for both its original and packed ranks.
            if (!axis || *axis < -rank || *axis >= rank || *axis < -3 || *axis >= 3) return false;
        }
    } else if (IsNamed(op, "pd_op.multiply") || IsNamed(op, "pd_op.divide")) {
        if (op->num_operands() < 2 || op->num_results() != 1) return false;
        for (uint32_t i = 2; i < op->num_operands(); ++i) if (op->operand_source(i)) return false;
        for (const auto & item : op->attributes()) {
            if (item.first == "sym_shape_str" || item.first.rfind("spine.", 0) == 0) continue;
            if (item.first != "precision" || !item.second.isa<StrAttribute>() ||
                item.second.dyn_cast<StrAttribute>().AsString() != "float") return false;
        }
        const bool left_scalar = OneElement(op->operand_source(0));
        const bool right_scalar = OneElement(op->operand_source(1));
        if (left_scalar == right_scalar) return false;
        slot = left_scalar ? 1 : 0;
        const auto scalar = op->operand_source(1-slot), data = op->operand_source(slot);
        // Rank-three packed broadcasting must not acquire an extra axis.
        if (!data || ValueDims(scalar).size() > 3 || ValueDims(data) != ValueDims(value) ||
            ValueDtype(data) != ValueDtype(value) || ValueDtype(scalar) != ValueDtype(value) ||
            (!ValueDtype(value).isa<Float32Type>() && !ValueDtype(value).isa<Float16Type>())) return false;
    } else return false;
    *boundary = {op, slot};
    return true;
}

bool PeelPointwiseBoundary(Value * value, std::vector<PointwiseBoundary> * boundary,
                           const std::vector<Value> * outputs, const TensorDataContext * constants) {
    if (!*value) return false;
    while (PointwiseBoundaryOp(value->defining_op())) {
        PointwiseBoundary item;
        if (!MatchPointwiseBoundary(*value, &item, constants) || !Private(*value, outputs)) return false;
        boundary->push_back(item);
        *value = item.op->operand_source(item.data_slot);
    }
    return true;
}

// Evaluate the same scalar initializer/DQ policy for input and score scales.
bool ConstantScale(Value scalar, const TensorDataContext * constants, float * result) {
    if (!constants) return false;
    float real;
    if (constants->IsInitializer(scalar)) {
        const auto values = constants->Read(scalar);
        if (values.size() != 1) return false;
        real = static_cast<float>(values[0]);
    } else {
        auto * dq = scalar.defining_op();
        std::vector<double> encoding;
        if (!IsNamed(dq, "pd_op.dequantize_linear") || !ScalarEncoding(dq, constants, &encoding) ||
            !constants->IsInitializer(dq->operand_source(0))) return false;
        const auto values = constants->Read(dq->operand_source(0));
        if (values.size() != 1) return false;
        const float centered = static_cast<float>(values[0]) - static_cast<float>(encoding[1]);
        real = centered * static_cast<float>(encoding[0]);
        if (ValueDtype(scalar).isa<Float16Type>()) real = static_cast<float>(phi::dtype::float16(real));
    }
    if (!std::isfinite(real)) return false;
    *result = real;
    return true;
}

// The input-scale approximation is narrower than general boundary replay:
// one constant Multiply and its complete private post-scale QDQ pairs only.
bool AbsorbInputScale(std::vector<PointwiseBoundary> * boundary, float * scale,
                      const TensorDataContext * constants) {
    if (!constants) return false;
    size_t multiply = boundary->size();
    for (size_t i = 0; i < boundary->size(); ++i) {
        auto * op = (*boundary)[i].op;
        if (IsNamed(op, "pd_op.divide")) return false;
        if (IsNamed(op, "pd_op.multiply")) {
            if (multiply != boundary->size()) return false;
            multiply = i;
        }
    }
    if (multiply == boundary->size() || multiply % 2) return false;
    for (size_t i = 0; i < multiply; i += 2) {
        auto * dq = (*boundary)[i].op;
        auto * q = (*boundary)[i+1].op;
        std::vector<double> ds, qs;
        if (!IsNamed(dq, "pd_op.dequantize_linear") || !IsNamed(q, "pd_op.quantize_linear") ||
            !ScalarEncoding(dq, constants, &ds) || !ScalarEncoding(q, constants, &qs) || ds != qs ||
            dq->operand_source(0) != q->result(0) ||
            ValueDtype(dq->result(0)) != ValueDtype(q->operand_source(0))) return false;
    }
    const auto & item = (*boundary)[multiply];
    const auto scalar = item.op->operand_source(1-item.data_slot);
    float real;
    if (!ConstantScale(scalar, constants, &real)) return false;
    *scale = real;
    boundary->erase(boundary->begin(), boundary->begin()+multiply+1);
    return true;
}

Value ReplayBoundary(Value value, const std::vector<PointwiseBoundary> & boundary, const Dims & shape,
                      Operation * before, Block & block) {
    for (auto it = boundary.rbegin(); it != boundary.rend(); ++it) {
        auto operands = it->op->operands_source();
        operands[it->data_slot] = value;
        auto attrs = it->op->attributes();
        attrs.erase("sym_shape_str");
        value = CreateOpBefore(before, block, it->op->name(), operands, attrs,
            MakeTensorType(before->ir_context(), ValueDtype(it->op->result(0)), shape))->result(0);
    }
    return value;
}

void EraseDeadChain(std::vector<Operation *> chain) {
    // Inputs are independent branches, so the match list is not topological.
    while (!chain.empty()) {
        bool erased = false;
        for (auto it = chain.begin(); it != chain.end();) {
            if ((*it)->use_empty()) { (*it)->Erase(); it = chain.erase(it); erased = true; }
            else ++it;
        }
        if (!erased) break;
    }
}

bool TryFuseQdqPacked(Operation * candidate, Block & block, std::vector<Value> * outputs,
                      const TensorDataContext * constants) {
    if (!IsNamed(candidate, "pd_op.reshape") || !static_tensor::Reshape(candidate, constants)) return false;
    auto merged = candidate->operand_source(0);
    std::vector<PointwiseBoundary> output_boundary;
    if (!PeelPointwiseBoundary(&merged, &output_boundary, outputs, constants)) return false;
    auto * merge = merged.defining_op();
    Dims merge_permutation;
    if (!IsNamed(merge, "pd_op.transpose") || merge->num_operands() != 1 || merge->num_results() != 1 ||
        !Private(merge->result(0), outputs) || !static_tensor::Permutation(merge, &merge_permutation)) return false;
    auto core_output = merge->operand_source(0);
    if (!PeelPointwiseBoundary(&core_output, &output_boundary, outputs, constants)) return false;
    QdqCore core;
    if (!MatchQdqCore(core_output.defining_op(), outputs, constants, &core) || !Private(core_output, outputs))
        return false;
    const auto B = core.batch, H = core.heads, S = core.sequence, D = core.depth;
    const Dims packed{B,S,H*D};
    const auto result_shape = ValueDims(candidate->result(0));
    if (!Transpose(merge, core.collapsed ? Dims{1,0,2} : Dims{0,2,1,3}) ||
        ValueDims(merge->result(0)) != (core.collapsed ? Dims{S,H,D} : Dims{B,S,H,D}) ||
        (result_shape != packed && result_shape != Dims{B*S,H*D} &&
         !(core.collapsed && result_shape == Dims{S,1,H*D}))) return false;
    std::vector<Value> raw_inputs;
    std::vector<std::vector<PointwiseBoundary>> input_boundaries(3);
    auto chain = core.chain;
    chain.push_back(core.pv);
    chain.push_back(merge);
    for (const auto & item : output_boundary) chain.push_back(item.op);
    for (size_t i = 0; i < core.inputs.size(); ++i) {
        auto value = core.inputs[i];
        if (!PeelPointwiseBoundary(&value, &input_boundaries[i], outputs, constants)) return false;
        auto * transpose = value.defining_op();
        Dims permutation;
        if (!Transpose(transpose, HeadPermutation(i == 1, core.collapsed)) ||
            !static_tensor::Permutation(transpose, &permutation)) return false;
        auto split = transpose->operand_source(0);
        if (!PeelPointwiseBoundary(&split, &input_boundaries[i], outputs, constants)) return false;
        Value raw;
        if (!PackedSplitInput(split, core.collapsed, B, H, S, D, &raw, constants)) return false;
        for (auto * view : {transpose, split.defining_op()}) {
            if (!Private(view->result(0), outputs)) return false;
            chain.push_back(view);
        }
        for (const auto & item : input_boundaries[i]) chain.push_back(item.op);
        raw_inputs.push_back(raw);
    }
    auto * ctx = candidate->ir_context();
    const auto fused_type = MakeTensorType(ctx, ValueDtype(core.inputs[0]), packed);
    AttributeMap attrs{{"q_num_heads", Int64Attribute::get(ctx, H)}};
    const char * scale_names[] = {"q_scale", "k_scale", "v_scale"};
    for (size_t i = 0; i < input_boundaries.size(); ++i) {
        float scale;
        if (AbsorbInputScale(&input_boundaries[i], &scale, constants))
            attrs[scale_names[i]] = FloatAttribute::get(ctx, scale);
    }
    paddle::dialect::ValidateAttention({fused_type, fused_type, fused_type}, attrs);
    // Layout and scalar policy are proved before mutation. Replay the retained
    // pre-scale boundaries using their own encoding, never the removed output map.
    for (size_t i = 0; i < raw_inputs.size(); ++i) {
        auto & value = raw_inputs[i];
        if (ValueDims(value) != packed) {
            auto * view = CreateOpBefore(candidate, block, "pd_op.reshape", {value}, ShapeAttrs(ctx, packed),
                MakeTensorType(ctx, ValueDtype(value), packed));
            if (ValueDims(value).size() == 2) {
                using Role = paddle::dialect::AxisRole;
                paddle::dialect::SetReshapeResultRoles(view, {Role::kBatch, Role::kSpatial, Role::kChannel});
            }
            value = view->result(0);
        }
        value = ReplayBoundary(value, input_boundaries[i], packed, candidate, block);
    }
    auto result = CreateOpBefore(candidate, block, "pd_op.attention", raw_inputs, attrs, fused_type)->result(0);
    result = ReplayBoundary(result, output_boundary, packed, candidate, block);
    if (result_shape != packed) {
        auto * view = CreateOpBefore(candidate, block, "pd_op.reshape", {result}, ShapeAttrs(ctx, result_shape),
                                    candidate->result(0).type());
        if (result_shape.size() == 2) {
            using Role = paddle::dialect::AxisRole;
            paddle::dialect::SetReshapeResultRoles(view, {Role::kSpatial, Role::kChannel});
        }
        result = view->result(0);
    }
    ReplaceValueAndOutputs(candidate->result(0), result, outputs);
    candidate->Erase();
    EraseDeadChain(std::move(chain));
    return true;
}

bool TryFuseQdqCore(Operation * pv, Block & block, std::vector<Value> * outputs,
                    const TensorDataContext * constants) {
    QdqCore core;
    if (!MatchQdqCore(pv, outputs, constants, &core)) return false;
    auto * ctx = pv->ir_context();
    const auto dtype = ValueDtype(core.inputs[0]);
    const Dims headed{core.batch,core.heads,core.sequence,core.depth};
    const auto fused_type = MakeTensorType(ctx, dtype, headed);
    AttributeMap attrs{{"q_num_heads", Int64Attribute::get(ctx, core.heads)}};
    paddle::dialect::ValidateAttention({fused_type, fused_type, fused_type}, attrs);
    std::vector<Attribute> permutation_axes;
    for (auto axis : core.collapsed ? Dims{0,2,1} : Dims{0,1,3,2})
        permutation_axes.push_back(Int64Attribute::get(ctx, axis));
    const AttributeMap permutation{{"perm", ArrayAttribute::get(ctx, permutation_axes)}};
    auto args = core.inputs;
    args[1] = CreateOpBefore(pv, block, "pd_op.transpose", {args[1]}, permutation,
                            MakeTensorType(ctx, dtype, core.shape))->result(0);
    if (core.collapsed) for (auto & arg : args) {
        arg = CreateOpBefore(pv, block, "pd_op.reshape", {arg}, ShapeAttrs(ctx, headed), fused_type)->result(0);
    }
    auto result = CreateOpBefore(pv, block, "pd_op.attention", args, attrs, fused_type)->result(0);
    if (core.collapsed) {
        result = CreateOpBefore(pv, block, "pd_op.reshape", {result}, ShapeAttrs(ctx, core.shape), pv->result(0).type())->result(0);
    }
    ReplaceValueAndOutputs(pv->result(0), result, outputs);
    pv->Erase();
    EraseDeadChain(std::move(core.chain));
    return true;
}

// Optional pairs are omitted only at the explicitly authorized internal
// score/probability boundaries. A malformed DQ must not look like no boundary.
bool OptionalInternalQdq(Value * value, std::vector<Operation *> * chain,
                         const std::vector<Value> * outputs, const TensorDataContext * constants) {
    if (!IsNamed(value->defining_op(), "pd_op.dequantize_linear")) return true;
    Value source;
    if (!InternalQdq(*value, &source, chain, outputs, constants)) return false;
    *value = source;
    return true;
}

struct TransposedCore {
    Operation * pv{};
    std::vector<Value> inputs;
    std::vector<Operation *> chain;
    int64_t batch{}, heads{}, sequence{}, query_depth{}, value_depth{};
    float scale{1.0f};
};

// Mathematical proof shared by packed-layout absorption and a headed fallback.
// Source values and the PV result may be observed; only omitted internals are private.
bool MatchTransposedCore(Operation * pv, const std::vector<Value> * outputs,
                         const TensorDataContext * constants, TransposedCore * core) {
    Dims permutation;
    std::vector<Operation *> chain;
    const bool trans_b = MatmulWithTranspose(pv, true);
    if (!trans_b && !PlainMatmul(pv)) return false;
    auto probability = pv->operand_source(1);
    if (!OptionalInternalQdq(&probability, &chain, outputs, constants)) return false;
    if (!trans_b) {
        auto * transpose = probability.defining_op();
        if (!Transpose(transpose, {0,1,3,2}) || !static_tensor::Permutation(transpose, &permutation)) return false;
        chain.push_back(transpose);
        probability = transpose->operand_source(0);
        if (!OptionalInternalQdq(&probability, &chain, outputs, constants)) return false;
    }
    auto * softmax = probability.defining_op();
    if (!IsNamed(softmax, "pd_op.softmax") || softmax->num_operands() != 1 || softmax->num_results() != 1) return false;
    for (const auto & item : softmax->attributes()) {
        if (item.first == "sym_shape_str" || item.first.rfind("spine.", 0) == 0) continue;
        if (item.first != "axis") return false;
    }
    if (!SoftmaxOnLastAxis(softmax, 4)) return false;
    auto score = softmax->operand_source(0);
    if (!OptionalInternalQdq(&score, &chain, outputs, constants)) return false;
    float qk_scale = 1.0f;
    // Score Multiply stays after QK. Private QDQ immediately before and after
    // this one arithmetic stage follows the documented floating approximation.
    if (IsNamed(score.defining_op(), "pd_op.multiply")) {
        auto * multiply = score.defining_op();
        std::vector<PointwiseBoundary> boundary;
        auto source = score;
        if (!PeelPointwiseBoundary(&source, &boundary, outputs, constants) || boundary.empty()) return false;
        const auto scalar = multiply->operand_source(1-boundary.front().data_slot);
        if (!ConstantScale(scalar, constants, &qk_scale)) return false;
        score = multiply->operand_source(boundary.front().data_slot);
        chain.push_back(multiply);
        if (!OptionalInternalQdq(&score, &chain, outputs, constants)) return false;
    }
    auto * qk = score.defining_op();
    if (!PlainMatmul(qk)) return false;
    const auto q = qk->operand_source(0), k = qk->operand_source(1), v = pv->operand_source(0);
    if (!q || !k || !v) return false;
    const auto qs = ValueDims(q);
    if (qs.size() != 4) return false;
    const int64_t B = qs[0], H = qs[1], S = qs[2], D = qs[3];
    if (B <= 0 || H <= 0 || S <= 0 || D <= 0 || H > INT64_MAX / D) return false;
    const auto vs = ValueDims(v);
    if (vs.size() != 4 || vs[2] <= 0 || H > INT64_MAX / vs[2]) return false;
    const int64_t Dv = vs[2];
    const Dims transposed{B,H,D,S}, transposed_v{B,H,Dv,S}, scores{B,H,S,S};
    if (ValueDims(k) != transposed || vs != transposed_v || ValueDims(pv->result(0)) != transposed_v ||
        ValueDims(score) != scores || ValueDims(probability) != scores) return false;
    const auto dtype = ValueDtype(q);
    if ((!dtype.isa<Float32Type>() && !dtype.isa<Float16Type>()) || ValueDtype(k) != dtype ||
        ValueDtype(v) != dtype || ValueDtype(score) != dtype || ValueDtype(probability) != dtype ||
        ValueDtype(pv->result(0)) != dtype) return false;
    chain.push_back(softmax);
    chain.push_back(qk);
    for (auto * op : chain) if (op->num_results() != 1 || !Private(op->result(0), outputs)) return false;
    core->pv = pv;
    core->inputs = {q,k,v};
    core->chain = std::move(chain);
    core->batch = B; core->heads = H; core->sequence = S;
    core->query_depth = D; core->value_depth = Dv;
    core->scale = qk_scale;
    return true;
}

bool TryFuseTransposedOutput(Operation * candidate, Block & block, std::vector<Value> * outputs,
                              const TensorDataContext * constants) {
    Dims permutation;
    if (!Transpose(candidate, {0,3,1,2}) || !static_tensor::Permutation(candidate, &permutation)) return false;
    std::vector<PointwiseBoundary> output_boundary;
    auto core_output = candidate->operand_source(0);
    if (!PeelPointwiseBoundary(&core_output, &output_boundary, outputs, constants)) return false;
    TransposedCore core;
    if (!MatchTransposedCore(core_output.defining_op(), outputs, constants, &core)) return false;
    const int64_t B=core.batch, H=core.heads, S=core.sequence;
    const Dims split{B,S,H,core.value_depth}, packed{B,S,H*core.value_depth};
    if (ValueDims(candidate->result(0)) != split) return false;
    const auto dtype = ValueDtype(core.inputs[0]);
    auto chain = core.chain;
    auto inputs = core.inputs;
    std::vector<std::vector<PointwiseBoundary>> input_boundaries(3);
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto & source = inputs[i];
        if (!PeelPointwiseBoundary(&source, &input_boundaries[i], outputs, constants)) return false;
        auto * transpose = source.defining_op();
        if (!Transpose(transpose, i == 0 ? Dims{0,2,1,3} : Dims{0,2,3,1}) ||
            !static_tensor::Permutation(transpose, &permutation)) return false;
        source = transpose->operand_source(0);
        const Dims input_split{B,S,H,i == 2 ? core.value_depth : core.query_depth};
        if (ValueDims(source) != input_split || ValueDtype(source) != ValueDtype(transpose->result(0))) return false;
        chain.push_back(transpose);
        for (const auto & boundary : input_boundaries[i]) chain.push_back(boundary.op);
    }
    chain.push_back(core.pv);
    for (const auto & boundary : output_boundary) chain.push_back(boundary.op);
    for (auto * op : chain) if (op->num_results() != 1 || !Private(op->result(0), outputs)) return false;
    auto * ctx = candidate->ir_context();
    AttributeMap attrs{{"q_num_heads", Int64Attribute::get(ctx, H)}, {"qk_scale", FloatAttribute::get(ctx, core.scale)}};
    const auto fused_type = MakeTensorType(ctx, dtype, packed);
    const Dims query_packed{B,S,H*core.query_depth};
    const auto query_type = MakeTensorType(ctx, dtype, query_packed);
    paddle::dialect::ValidateAttention({query_type, query_type, fused_type}, attrs);
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto & input = inputs[i];
        const auto & input_shape = i == 2 ? packed : query_packed;
        input = CreateOpBefore(candidate, block, "pd_op.reshape", {input}, ShapeAttrs(ctx, input_shape),
            MakeTensorType(ctx, ValueDtype(input), input_shape))->result(0);
        input = ReplayBoundary(input, input_boundaries[i], input_shape, candidate, block);
    }
    auto result = CreateOpBefore(candidate, block, "pd_op.attention", inputs, attrs, fused_type)->result(0);
    result = ReplayBoundary(result, output_boundary, packed, candidate, block);
    result = CreateOpBefore(candidate, block, "pd_op.reshape", {result}, ShapeAttrs(ctx, split),
                            candidate->result(0).type())->result(0);
    ReplaceValueAndOutputs(candidate->result(0), result, outputs);
    candidate->Erase();
    EraseDeadChain(std::move(chain));
    return true;
}

struct ChannelMajorClosure {
    // Producer-before-consumer data edges. Reshape and terminal Transpose
    // entries describe proved layout changes; other entries retain pointwise
    // semantics. Shared prefixes occur once because each op has one data edge.
    std::vector<PointwiseBoundary> operations;
    size_t restorations{};
};

bool ChannelMajorUses(Value source, Operation * core_use, const TransposedCore & core,
                       const TensorDataContext * constants, const std::vector<Value> * outputs,
                       ChannelMajorClosure * closure) {
    if (outputs && std::find(outputs->begin(),outputs->end(),source)!=outputs->end()) return false;
    if (source.use_empty()) return false;
    using Role=paddle::dialect::AxisRole;
    for (auto use=source.use_begin(); use!=source.use_end(); ++use) {
        auto * op=use->owner();
        if (op==core_use && use->index()==0) continue;
        if (PointwiseBoundaryOp(op)) {
            PointwiseBoundary boundary;
            if (op->num_results()!=1 || !MatchPointwiseBoundary(op->result(0),&boundary,constants) ||
                boundary.data_slot!=use->index()) return false;
            closure->operations.push_back(boundary);
            if (!ChannelMajorUses(op->result(0),core_use,core,constants,outputs,closure)) return false;
            continue;
        }
        if (use->index()!=0 || !static_tensor::Reshape(op,constants) || !Private(op->result(0),outputs)) return false;
        const auto shape=ValueDims(op->result(0));
        int64_t sequence;
        if (shape.size()<3 || shape[0]!=core.batch || shape[1]!=core.heads*core.value_depth ||
            !static_tensor::Product(Dims(shape.begin()+2,shape.end()),&sequence) || sequence!=core.sequence) return false;
        std::vector<Role> roles(shape.size(),Role::kSpatial);
        roles[0]=Role::kBatch; roles[1]=Role::kChannel;
        const auto declared=paddle::dialect::GetReshapeResultRoles(op);
        if (declared && *declared!=roles) return false;
        closure->operations.push_back({op,0});
        auto current=op->result(0);
        // Boundaries on either side of the restoration view have the same
        // packed representation, but their original rounding order remains.
        while (PointwiseBoundaryOp(current.use_begin()->owner())) {
            auto * next=current.use_begin()->owner();
            PointwiseBoundary boundary;
            if (next->num_results()!=1 || !MatchPointwiseBoundary(next->result(0),&boundary,constants) ||
                boundary.data_slot!=current.use_begin()->index() || !Private(next->result(0),outputs)) return false;
            closure->operations.push_back(boundary);
            current=next->result(0);
        }
        auto * transpose=current.use_begin()->owner();
        Dims permutation, expected{0};
        for (size_t i=2; i<shape.size(); ++i) expected.push_back(i);
        expected.push_back(1);
        if (current.use_begin()->index()!=0 || !static_tensor::Permutation(transpose,&permutation) ||
            permutation!=expected) return false;
        closure->operations.push_back({transpose,0});
        ++closure->restorations;
    }
    return true;
}

// Move a proved channel-major QKV/layout closure to per-head channel-last
// splits. Unknown observers retain the existing headed fallback instead.
bool TryFuseChannelMajorPacked(Operation * pv, Block & block, std::vector<Value> * outputs,
                                const TensorDataContext * constants) {
    TransposedCore core;
    if (!MatchTransposedCore(pv,outputs,constants,&core)) return false;
    Dims permutation;
    auto inputs=core.inputs;
    std::vector<PointwiseBoundary> q_boundary,k_boundary,source_boundary;
    if (!PeelPointwiseBoundary(&inputs[0],&q_boundary,outputs,constants) ||
        !PeelPointwiseBoundary(&inputs[1],&k_boundary,outputs,constants)) return false;
    auto * qt=inputs[0].defining_op();
    if (!Transpose(qt,{0,1,3,2}) || !static_tensor::Permutation(qt,&permutation) ||
        !Private(qt->result(0),outputs)) return false;
    inputs[0]=qt->operand_source(0);
    if (!PeelPointwiseBoundary(&inputs[0],&q_boundary,outputs,constants)) return false;
    // V may have shared encoded prefixes. Find its raw Split first, then prove
    // all uses forward; this does not relax ordinary private-chain matching.
    while (PointwiseBoundaryOp(inputs[2].defining_op())) {
        PointwiseBoundary boundary;
        if (!MatchPointwiseBoundary(inputs[2],&boundary,constants)) return false;
        inputs[2]=boundary.op->operand_source(boundary.data_slot);
    }
    auto * split=inputs[0].defining_op();
    if (!IsNamed(split,"pd_op.split") || split->num_results()!=3 || split->num_operands()>2 ||
        inputs[0]!=split->result(0) || inputs[1]!=split->result(1) || inputs[2]!=split->result(2) ||
        !Private(split->result(0),outputs) || !Private(split->result(1),outputs)) return false;
    for (const auto & item:split->attributes()) {
        if (item.first!="axis" && item.first!="split" && item.first!="sym_shape_str" &&
            item.first.rfind("spine.",0)!=0) return false;
    }
    Dims sections;
    if (!static_tensor::Sections(split,2,constants,&sections) ||
        sections!=Dims{core.query_depth,core.query_depth,core.value_depth}) return false;
    const auto split_shape=ValueDims(split->operand_source(0));
    if (split_shape.size()!=4 || split_shape[0]!=core.batch || split_shape[1]!=core.heads ||
        split_shape[3]!=core.sequence) return false;
    // Sections validates the sum and Product bounds before these products.
    const int64_t width=split_shape[2], hidden=core.heads*width;
    auto viewed=split->operand_source(0);
    if (!PeelPointwiseBoundary(&viewed,&source_boundary,outputs,constants)) return false;
    auto * view=viewed.defining_op();
    if (!static_tensor::Reshape(view,constants) || !Private(view->result(0),outputs)) return false;
    using Role=paddle::dialect::AxisRole;
    const auto declared=paddle::dialect::GetReshapeResultRoles(view);
    if (declared && *declared!=std::vector<Role>{Role::kBatch,Role::kChannel,Role::kChannel,Role::kSpatial}) return false;
    auto transposed=view->operand_source(0);
    if (!PeelPointwiseBoundary(&transposed,&source_boundary,outputs,constants)) return false;
    auto * transpose=transposed.defining_op();
    if (!static_tensor::Permutation(transpose,&permutation) || !Private(transpose->result(0),outputs)) return false;
    auto source=transpose->operand_source(0);
    const auto source_shape=ValueDims(source);
    if (source_shape.size()<3 || source_shape.front()!=core.batch || source_shape.back()!=hidden) return false;
    Dims expected{0,static_cast<int64_t>(source_shape.size()-1)};
    for (size_t i=1; i+1<source_shape.size(); ++i) expected.push_back(i);
    int64_t sequence;
    if (permutation!=expected ||
        !static_tensor::Product(Dims(source_shape.begin()+1,source_shape.end()-1),&sequence) ||
        sequence!=core.sequence) return false;
    ChannelMajorClosure value_closure,output_closure;
    if (!ChannelMajorUses(inputs[2],pv,core,constants,outputs,&value_closure) ||
        !ChannelMajorUses(pv->result(0),nullptr,core,constants,outputs,&output_closure) ||
        output_closure.restorations==0) return false;

    auto * ctx=pv->ir_context();
    const auto dtype=ValueDtype(core.inputs[0]);
    const Dims query_shape{core.batch,core.sequence,core.heads*core.query_depth};
    const Dims value_shape{core.batch,core.sequence,core.heads*core.value_depth};
    AttributeMap attrs{{"q_num_heads",Int64Attribute::get(ctx,core.heads)},
                       {"kv_num_heads",Int64Attribute::get(ctx,core.heads)},
                       {"qk_scale",FloatAttribute::get(ctx,core.scale)}};
    const auto query_type=MakeTensorType(ctx,dtype,query_shape), value_type=MakeTensorType(ctx,dtype,value_shape);
    paddle::dialect::ValidateAttention({query_type,query_type,value_type},attrs);
    const auto reshape=[&](Operation * anchor,Value input,const Dims & shape,const std::vector<Role> & roles) {
        auto * op=CreateOpBefore(anchor,block,"pd_op.reshape",{input},ShapeAttrs(ctx,shape),
                                 MakeTensorType(ctx,ValueDtype(input),shape));
        paddle::dialect::SetReshapeResultRoles(op,roles);
        return op->result(0);
    };
    // Only raw views move before Split. Each V/PV pointwise stage is replayed
    // at its original position, preserving late scalar SSA dependencies.
    const Dims channel_last{core.batch,core.sequence,core.heads,width};
    auto packed_source=reshape(split,source,channel_last,{Role::kBatch,Role::kSpatial,Role::kChannel,Role::kChannel});
    packed_source=ReplayBoundary(packed_source,source_boundary,channel_last,split,block);
    auto operands=split->operands_source();
    operands[0]=packed_source;
    AttributeMap split_attrs{{"axis",Int64Attribute::get(ctx,3)}};
    if (split->HasAttribute("split")) split_attrs["split"]=split->attribute("split");
    std::vector<Type> result_types;
    for (auto depth:sections) result_types.push_back(MakeTensorType(ctx,ValueDtype(packed_source),
                                                                  {core.batch,core.sequence,core.heads,depth}));
    auto * packed_split=Operation::Create(operands,split_attrs,result_types,ctx->GetRegisteredOpInfo("pd_op.split"));
    block.insert(Block::Iterator(*split),packed_split);
    for (size_t i=0; i<3; ++i) inputs[i]=reshape(split,packed_split->result(i),i==2?value_shape:query_shape,
                                                {Role::kBatch,Role::kSpatial,Role::kChannel});
    inputs[0]=ReplayBoundary(inputs[0],q_boundary,query_shape,pv,block);
    inputs[1]=ReplayBoundary(inputs[1],k_boundary,query_shape,pv,block);
    const auto replay_closure=[&](const ChannelMajorClosure & closure,Value original,Value packed) {
        std::unordered_map<Value,Value> values{{original,packed}};
        for (const auto & entry:closure.operations) {
            auto * op=entry.op;
            auto input=values.at(op->operand_source(entry.data_slot));
            Value result;
            if (IsNamed(op,"pd_op.reshape")) {
                result=input;
            } else if (IsNamed(op,"pd_op.transpose")) {
                const auto shape=ValueDims(op->result(0));
                std::vector<Role> roles(shape.size(),Role::kSpatial);
                roles.front()=Role::kBatch; roles.back()=Role::kChannel;
                result=reshape(op,input,shape,roles);
                ReplaceValueAndOutputs(op->result(0),result,outputs);
            } else {
                result=ReplayBoundary(input,{entry},value_shape,op,block);
            }
            values.emplace(op->result(0),result);
            core.chain.push_back(op);
        }
        return values;
    };
    auto values=replay_closure(value_closure,split->result(2),inputs[2]);
    inputs[2]=values.at(core.inputs[2]);
    auto result=CreateOpBefore(pv,block,"pd_op.attention",inputs,attrs,value_type)->result(0);
    replay_closure(output_closure,pv->result(0),result);
    for (const auto & boundaries:{q_boundary,k_boundary,source_boundary})
        for (const auto & entry:boundaries) core.chain.push_back(entry.op);
    core.chain.insert(core.chain.end(),{pv,qt,split,view,transpose});
    EraseDeadChain(std::move(core.chain));
    return true;
}

bool TryFuseTransposedCore(Operation * pv, Block & block, std::vector<Value> * outputs,
                            const TensorDataContext * constants) {
    TransposedCore core;
    if (!MatchTransposedCore(pv, outputs, constants, &core)) return false;
    auto * ctx = pv->ir_context();
    const auto dtype = ValueDtype(core.inputs[0]);
    const Dims query_shape{core.batch,core.heads,core.sequence,core.query_depth};
    const Dims value_shape{core.batch,core.heads,core.sequence,core.value_depth};
    const auto query_type = MakeTensorType(ctx,dtype,query_shape);
    const auto value_type = MakeTensorType(ctx,dtype,value_shape);
    AttributeMap attrs{{"q_num_heads",Int64Attribute::get(ctx,core.heads)},
                       {"qk_scale",FloatAttribute::get(ctx,core.scale)}};
    paddle::dialect::ValidateAttention({query_type,query_type,value_type},attrs);
    // BHDS head merging re-establishes channels; H is a batch axis only
    // inside headed Attention. Prove this semantic boundary without weakening
    // generic mixed-role reshapes or reinterpreting the original B/S axes.
    using Role = paddle::dialect::AxisRole;
    std::vector<std::pair<Operation *,std::vector<Role>>> restorations;
    for (auto use = pv->result(0).use_begin(); use != pv->result(0).use_end(); ++use) {
        auto * view = use->owner();
        if (use->index() != 0 || !static_tensor::Reshape(view,constants)) continue;
        const auto shape = ValueDims(view->result(0));
        if (shape.size() < 3 || shape[0] != core.batch || shape[1] != core.heads*core.value_depth) continue;
        int64_t sequence;
        if (!static_tensor::Product(Dims(shape.begin()+2,shape.end()),&sequence) || sequence != core.sequence) continue;
        std::vector<Role> roles(shape.size(),Role::kSpatial);
        roles[0] = Role::kBatch;
        roles[1] = Role::kChannel;
        const auto declared = paddle::dialect::GetReshapeResultRoles(view);
        if (declared && *declared != roles) return false;
        restorations.emplace_back(view,std::move(roles));
    }
    for (const auto & restoration : restorations)
        paddle::dialect::SetReshapeResultRoles(restoration.first,restoration.second);
    const AttributeMap permutation{{"perm",ArrayAttribute::get(ctx,{Int64Attribute::get(ctx,0),
        Int64Attribute::get(ctx,1),Int64Attribute::get(ctx,3),Int64Attribute::get(ctx,2)})}};
    auto inputs = core.inputs;
    inputs[1] = CreateOpBefore(pv,block,"pd_op.transpose",{inputs[1]},permutation,query_type)->result(0);
    inputs[2] = CreateOpBefore(pv,block,"pd_op.transpose",{inputs[2]},permutation,value_type)->result(0);
    auto result = CreateOpBefore(pv,block,"pd_op.attention",inputs,attrs,value_type)->result(0);
    result = CreateOpBefore(pv,block,"pd_op.transpose",{result},permutation,pv->result(0).type())->result(0);
    ReplaceValueAndOutputs(pv->result(0),result,outputs);
    pv->Erase();
    EraseDeadChain(std::move(core.chain));
    return true;
}

// The masks retain their original addition order. A shape entry differs from
// the SSA type only for a proved removable leading singleton mask dimension.
struct AttentionScores {
    Value score;
    float scale{1.0f};
    std::vector<Value> masks;
    std::vector<Dims> mask_shapes;
    std::vector<Operation *> chain;
};

bool FloatingAdd(Operation * op) {
    if (!IsNamed(op,"pd_op.add") || op->num_operands() < 2 || op->num_results() != 1 ||
        !op->operand_source(0) || !op->operand_source(1)) return false;
    for (uint32_t i = 2; i < op->num_operands(); ++i) if (op->operand_source(i)) return false;
    for (const auto & item : op->attributes()) {
        if (item.first == "sym_shape_str" || item.first.rfind("spine.",0) == 0) continue;
        if (item.first != "precision" || !item.second.isa<StrAttribute>() ||
            item.second.dyn_cast<StrAttribute>().AsString() != "float") return false;
    }
    return true;
}

bool MaskRespectsStaticSingletons(const Dims & mask_shape, const Dims & score_shape) {
    if (mask_shape.size() > score_shape.size()) return false;
    const size_t offset = score_shape.size() - mask_shape.size();
    for (size_t i = 0; i < mask_shape.size(); ++i) {
        if (score_shape[offset + i] == 1 && mask_shape[i] != 1) return false;
    }
    return true;
}

bool ReadSymbolicShape(ShapeConstraintIRAnalysis & analysis, Value value, std::vector<symbol::DimExpr> * out) {
    if (!value) return false;
    try {
        const auto & entry = analysis.GetShapeOrDataForValue(value);
        if (!entry.isa<symbol::TensorShapeOrDataDimExprs>()) return false;
        *out = entry.shape();
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

bool StaticDimEquals(const symbol::DimExpr & expr, int64_t expected) {
    return expr.isa<int64_t>() && expr.Get<int64_t>() == expected;
}

void CollectBroadcastAtoms(const symbol::DimExpr & expr, std::vector<symbol::DimExpr> * atoms) {
    if (expr.isa<symbol::Broadcast<symbol::DimExpr>>()) {
        for (const auto & item : *expr.Get<symbol::Broadcast<symbol::DimExpr>>().operands) {
            CollectBroadcastAtoms(item, atoms);
        }
        return;
    }
    atoms->push_back(expr);
}

// If `analysis.IsEqual(upper_broadcast, target)` holds (e.g. MatMul contracts
// `prob[..., S]` with `V[..., S, Dv]`), and `target_atoms <= expr_atoms <=
// upper_atoms` under broadcast inclusion, then target <= expr <= upper == target
// proves `expr == target`.
bool BroadcastSqueezeEquals(ShapeConstraintIRAnalysis & analysis,
                            const symbol::DimExpr &     expr,
                            const symbol::DimExpr &     target,
                            const symbol::DimExpr &     upper_broadcast) {
    if (analysis.IsEqual(expr, target)) return true;
    if (!analysis.IsEqual(upper_broadcast, target)) return false;
    std::vector<symbol::DimExpr> target_atoms, expr_atoms, upper_atoms;
    CollectBroadcastAtoms(target, &target_atoms);
    CollectBroadcastAtoms(expr, &expr_atoms);
    CollectBroadcastAtoms(upper_broadcast, &upper_atoms);
    const auto subset_of = [&](const std::vector<symbol::DimExpr> & sub,
                               const std::vector<symbol::DimExpr> & sup) {
        for (const auto & a : sub) {
            bool found = false;
            for (const auto & b : sup) {
                if (analysis.IsEqual(a, b)) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    };
    return subset_of(target_atoms, expr_atoms) && subset_of(expr_atoms, upper_atoms);
}

bool MatchDynamicNativeSymbolicShapes(ShapeConstraintIRAnalysis & analysis,
                                      Value q, Value k, Value v, Value score, Value prob, Value pv_out,
                                      bool trans_b, int64_t H, int64_t D, int64_t Dv, bool masked) {
    std::vector<symbol::DimExpr> sym_q, sym_k, sym_v, sym_score, sym_prob, sym_pv;
    if (!ReadSymbolicShape(analysis, q, &sym_q) || !ReadSymbolicShape(analysis, k, &sym_k) ||
        !ReadSymbolicShape(analysis, v, &sym_v) || !ReadSymbolicShape(analysis, score, &sym_score) ||
        !ReadSymbolicShape(analysis, prob, &sym_prob) || !ReadSymbolicShape(analysis, pv_out, &sym_pv)) {
        return false;
    }
    if (sym_q.size() != 4 || sym_k.size() != 4 || sym_v.size() != 4 ||
        sym_score.size() != 4 || sym_prob.size() != 4 || sym_pv.size() != 4) {
        return false;
    }
    const auto & sym_B  = sym_q[0];
    const auto   seq_eq = [&](const symbol::DimExpr & expr) {
        return BroadcastSqueezeEquals(analysis, expr, sym_v[2], sym_prob[3]);
    };
    if (!StaticDimEquals(sym_q[1], H) || !seq_eq(sym_q[2]) || !StaticDimEquals(sym_q[3], D)) return false;
    if (trans_b) {
        if (!analysis.IsEqual(sym_k[0], sym_B) || !StaticDimEquals(sym_k[1], H) ||
            !seq_eq(sym_k[2]) || !StaticDimEquals(sym_k[3], D)) {
            return false;
        }
    } else {
        if (!analysis.IsEqual(sym_k[0], sym_B) || !StaticDimEquals(sym_k[1], H) ||
            !StaticDimEquals(sym_k[2], D) || !seq_eq(sym_k[3])) {
            return false;
        }
    }
    if (!analysis.IsEqual(sym_v[0], sym_B) || !StaticDimEquals(sym_v[1], H) ||
        !StaticDimEquals(sym_v[3], Dv)) {
        return false;
    }
    if (!analysis.IsEqual(sym_score[0], sym_B) || !StaticDimEquals(sym_score[1], H) ||
        !seq_eq(sym_score[2]) || !seq_eq(sym_score[3])) {
        return false;
    }
    if (!StaticDimEquals(sym_prob[1], H) || !seq_eq(sym_prob[3]) ||
        !StaticDimEquals(sym_pv[1], H) || !StaticDimEquals(sym_pv[3], Dv)) {
        return false;
    }
    if (!masked) {
        return analysis.IsEqual(sym_prob[0], sym_B) && seq_eq(sym_prob[2]) &&
               analysis.IsEqual(sym_pv[0], sym_B) && seq_eq(sym_pv[2]);
    }
    return analysis.IsEqual(sym_pv[0], sym_prob[0]) && analysis.IsEqual(sym_pv[2], sym_prob[2]);
}

// This bounded score walk reuses the existing core matcher. Only an exact
// leading singleton insertion/Add/removal may bridge a five-dimensional view.
bool MatchAttentionScores(Value value, int remaining, const TensorDataContext * constants,
                          AttentionScores * result) {
    const auto shape = ValueDims(value);
    if (shape.size() != 4) return false;
    const auto dtype = ValueDtype(value);
    auto * add = value.defining_op();
    Operation * restore = nullptr;
    if (IsNamed(add,"pd_op.reshape")) {
        restore = add;
        if (!static_tensor::Reshape(restore,constants)) return false;
        auto expanded_shape = shape;
        expanded_shape.insert(expanded_shape.begin(),1);
        if (ValueDims(restore->operand_source(0)) != expanded_shape) return false;
        add = restore->operand_source(0).defining_op();
    }
    if (!FloatingAdd(add)) {
        if (restore) return false;
        AttentionScores base;
        base.score = value;
        if (!MatchScale(&base.score,&base.scale,&base.chain,constants)) return false;
        if (!PlainMatmul(base.score.defining_op()) && !MatmulWithTranspose(base.score.defining_op(),true)) return false;
        *result = std::move(base);
        return true;
    }
    if (remaining == 0) return false;
    bool matched = false;
    for (uint32_t side = 0; side < 2; ++side) {
        auto previous = add->operand_source(side);
        const auto mask = add->operand_source(1-side);
        auto mask_shape = ValueDims(mask);
        Operation * expand = nullptr;
        if (restore) {
            expand = previous.defining_op();
            if (!static_tensor::Reshape(expand,constants) || ValueDims(previous) != ValueDims(add->result(0))) continue;
            previous = expand->operand_source(0);
            if (mask_shape.size() == 5) {
                if (mask_shape.front() != 1) continue;
                mask_shape.erase(mask_shape.begin());
            }
        }
        if (ValueDims(previous) != shape || ValueDtype(previous) != dtype ||
            ValueDtype(add->result(0)) != dtype) continue;
        const bool dynamic_scores = shape[0] < 0 || shape[2] < 0 || shape[3] < 0;
        if (restore && dynamic_scores) continue;
        if (!MaskRespectsStaticSingletons(mask_shape, shape)) continue;
        try {
            paddle::dialect::ValidateAttentionMask(mask.type(), dtype, ValueDims(add->result(0)), !dynamic_scores);
            paddle::dialect::ValidateAttentionMask(MakeTensorType(add->ir_context(), dtype, mask_shape), dtype, shape,
                                                   !dynamic_scores);
        } catch (const std::invalid_argument &) { continue; }
        AttentionScores candidate;
        if (!MatchAttentionScores(previous,remaining-1,constants,&candidate)) continue;
        if (matched) return false;  // A full-shape tensor alone cannot identify the score branch.
        candidate.masks.push_back(mask);
        candidate.mask_shapes.push_back(std::move(mask_shape));
        candidate.chain.push_back(add);
        if (restore) {
            candidate.chain.push_back(expand);
            candidate.chain.push_back(restore);
        }
        *result = std::move(candidate);
        matched = true;
    }
    return matched;
}

bool TryFuse(Operation * candidate, Block & block, std::vector<Value> * outputs,
             const TensorDataContext * constants) {
    Operation * pv = candidate;
    Operation * merge_transpose = nullptr;
    const bool packed = IsNamed(candidate, "pd_op.reshape");
    std::vector<Operation *> chain;
    if (packed) {
        if (!static_tensor::Reshape(candidate,constants)) return false;
        merge_transpose = candidate->operand_source(0).defining_op();
        if (!IsNamed(merge_transpose,"pd_op.transpose")) return false;
        pv = merge_transpose->operand_source(0).defining_op();
        chain.push_back(merge_transpose);
        chain.push_back(pv);
    }
    if (!PlainMatmul(pv)) return false;
    auto * softmax = pv->operand_source(0).defining_op();
    if (!IsNamed(softmax,"pd_op.softmax")) return false;
    auto score = softmax->operand_source(0);
    float q_scale = 1.0f, k_scale = 1.0f, v_scale = 1.0f, qk_scale = 1.0f;
    AttentionScores scores;
    if (packed) {
        if (!MatchScale(&score, &qk_scale, &chain, constants)) return false;
    } else {
        if (!MatchAttentionScores(score,2,constants,&scores)) return false;
        score = scores.score;
        qk_scale = scores.scale;
        chain.insert(chain.end(),scores.chain.begin(),scores.chain.end());
    }
    auto * qk = score.defining_op();
    const bool trans_b = !packed && MatmulWithTranspose(qk,true);
    if (!PlainMatmul(qk) && !trans_b) return false;
    Value q = qk->operand_source(0), k = qk->operand_source(1), v = pv->operand_source(1);
    // Masked input scales are considered independently after structural fusion.
    if (scores.masks.empty() && (!MatchScale(&q, &q_scale, &chain, constants) ||
        !MatchScale(&k, &k_scale, &chain, constants) ||
        !MatchScale(&v, &v_scale, &chain, constants))) return false;
    const bool query_scaled_after_transpose = q != qk->operand_source(0);
    const bool key_scaled_after_transpose = k != qk->operand_source(1);
    const bool value_scaled_after_transpose = v != pv->operand_source(1);
    const auto qs = ValueDims(q);
    const bool collapsed = qs.size() == 3;
    if (qs.size() != 4 && !(packed && collapsed)) return false;
    const int64_t B = collapsed ? 1 : qs[0], H = qs[qs.size()-3], S = qs[qs.size()-2], D = qs.back();
    const bool dynamic_4d = !packed && qs.size() == 4 && (B < 0 || S < 0);
    if (H <= 0 || D <= 0 || H > INT64_MAX / D) return false;
    if (!dynamic_4d) {
        if (B <= 0 || S <= 0 || B > INT64_MAX / S) return false;
    } else if (B == 0 || S == 0) {
        return false;
    }
    const Dims key_shape = trans_b ? qs : collapsed ? Dims{H,D,S} : Dims{B,H,D,S};
    const Dims score_shape = collapsed ? Dims{H,S,S} : Dims{B,H,S,S};
    const auto vs = ValueDims(v);
    if (vs.size() != qs.size() || !std::equal(qs.begin(),qs.end()-1,vs.begin()) || vs.back() <= 0 ||
        (packed && vs != qs)) return false;
    if (ValueDims(k) != key_shape || ValueDims(pv->result(0)) != vs ||
        ValueDims(score) != score_shape || ValueDims(softmax->result(0)) != score_shape) return false;
    if (!SoftmaxOnLastAxis(softmax, score_shape.size())) return false;
    ShapeConstraintIRAnalysis * shape_analysis = nullptr;
    if (dynamic_4d) {
        auto * program = candidate->GetParentProgram();
        if (!program) return false;
        shape_analysis = &ShapeAnalysisManager::Instance().Get(program);
        if (!MatchDynamicNativeSymbolicShapes(*shape_analysis, q, k, v, score, softmax->result(0), pv->result(0),
                                              trans_b, H, D, vs.back(), !scores.masks.empty())) {
            return false;
        }
    }
    chain.push_back(softmax);
    chain.push_back(qk);
    Value raw_q=q, raw_k, raw_v=v;
    bool transpose_native_key = false;
    if (packed) {
        if (!Transpose(merge_transpose,collapsed ? Dims{1,0,2} : Dims{0,2,1,3}) ||
            ValueDims(merge_transpose->result(0)) != (collapsed ? Dims{S,H,D} : Dims{B,S,H,D})) return false;
        const auto result_shape = ValueDims(candidate->result(0));
        if (result_shape != Dims{B,S,H*D} && result_shape != Dims{B*S,H*D} &&
            !(collapsed && result_shape == Dims{S,1,H*D})) return false;
        if (!PackedInput(q,false,collapsed,B,H,S,D,&raw_q,&q_scale,query_scaled_after_transpose,&chain,constants) ||
            !PackedInput(k,true,collapsed,B,H,S,D,&raw_k,&k_scale,key_scaled_after_transpose,&chain,constants) ||
            !PackedInput(v,false,collapsed,B,H,S,D,&raw_v,&v_scale,value_scaled_after_transpose,&chain,constants)) return false;
    } else if (trans_b) {
        raw_k = k;
    } else {
        auto * trans = k.defining_op();
        if (Transpose(trans,{0,1,3,2})) {
            raw_k = trans->operand_source(0);
            // Preserve the existing single-scale absorption and rounding boundary.
            if (scores.masks.empty() && !key_scaled_after_transpose &&
                !MatchScale(&raw_k, &k_scale, &chain, constants)) return false;
            if (ValueDims(raw_k) != qs) return false;
            if (shape_analysis) {
                std::vector<symbol::DimExpr> sym_q, sym_raw_k, sym_v, sym_prob;
                if (!ReadSymbolicShape(*shape_analysis, q, &sym_q) ||
                    !ReadSymbolicShape(*shape_analysis, raw_k, &sym_raw_k) ||
                    !ReadSymbolicShape(*shape_analysis, v, &sym_v) ||
                    !ReadSymbolicShape(*shape_analysis, softmax->result(0), &sym_prob) || sym_raw_k.size() != 4 ||
                    !shape_analysis->IsEqual(sym_raw_k[0], sym_q[0]) || !StaticDimEquals(sym_raw_k[1], H) ||
                    !BroadcastSqueezeEquals(*shape_analysis, sym_raw_k[2], sym_v[2], sym_prob[3]) ||
                    !StaticDimEquals(sym_raw_k[3], D)) {
                    return false;
                }
            }
            chain.push_back(trans);
        } else {
            // MatMul already proves K is [B,H,D,S]. Its producer need not
            // be a particular transpose: adapt the value without erasing it.
            raw_k = k;
            transpose_native_key = true;
        }
    }
    const auto dtype = ValueDtype(raw_q);
    if ((!dtype.isa<Float16Type>() && !dtype.isa<Float32Type>()) || ValueDtype(raw_k)!=dtype ||
        ValueDtype(raw_v)!=dtype || ValueDtype(candidate->result(0))!=dtype) return false;
    for (auto * op : chain) {
        if (!op || op->num_results()!=1 || !Private(op->result(0),outputs) || ValueDtype(op->result(0))!=dtype)
            return false;
    }
    auto * ctx = candidate->ir_context();
    AttributeMap attrs{{"q_num_heads",Int64Attribute::get(ctx,H)},
                       {"q_scale",FloatAttribute::get(ctx,q_scale)},
                       {"k_scale",FloatAttribute::get(ctx,k_scale)},
                       {"v_scale",FloatAttribute::get(ctx,v_scale)},
                       {"qk_scale",FloatAttribute::get(ctx,qk_scale)}};
    const Dims fused_shape = packed ? Dims{B,S,H*D} : vs;
    auto fused_type = MakeTensorType(ctx,dtype,fused_shape);
    std::vector<Type> input_types = packed ? std::vector<Type>{fused_type,fused_type,fused_type} :
        std::vector<Type>{raw_q.type(),raw_k.type(),raw_v.type()};
    if (transpose_native_key) input_types[1] = MakeTensorType(ctx,dtype,qs);
    for (const auto & shape : scores.mask_shapes) input_types.push_back(MakeTensorType(ctx,dtype,shape));
    const bool swin = scores.masks.size() == 2;
    // Validate before creating mask views or replacing any observable value.
    try {
        if (swin) paddle::dialect::ValidateSwinAttention(input_types, attrs, !dynamic_4d);
        else paddle::dialect::ValidateAttention(input_types, attrs, !dynamic_4d);
    } catch (const std::invalid_argument &) { return false; }
    std::vector<Value> args{raw_q,raw_k,raw_v};
    if (transpose_native_key) {
        AttributeMap permutation{{"perm",ArrayAttribute::get(ctx,{Int64Attribute::get(ctx,0),
            Int64Attribute::get(ctx,1),Int64Attribute::get(ctx,3),Int64Attribute::get(ctx,2)})}};
        args[1] = CreateOpBefore(candidate,block,"pd_op.transpose",{raw_k},permutation,input_types[1])->result(0);
        if (shape_analysis) {
            std::vector<symbol::DimExpr> sym_q;
            if (ReadSymbolicShape(*shape_analysis, q, &sym_q)) {
                shape_analysis->SetShapeOrDataForValue(args[1], symbol::TensorShapeOrDataDimExprs(std::move(sym_q)));
            }
        }
    }
    for (auto & arg : args) {
        if (packed && ValueDims(arg)!=fused_shape) {
            auto * view=CreateOpBefore(candidate,block,"pd_op.reshape",{arg},ShapeAttrs(ctx,fused_shape),fused_type);
            if (ValueDims(arg).size() == 2) {
                // The matched split-head layout proves the packed batch and
                // sequence roles that the flattened row axis no longer carries.
                using Role = paddle::dialect::AxisRole;
                paddle::dialect::SetReshapeResultRoles(view, {Role::kBatch, Role::kSpatial, Role::kChannel});
            }
            arg=view->result(0);
        }
    }
    for (size_t i = 0; i < scores.masks.size(); ++i) {
        auto mask = scores.masks[i];
        if (ValueDims(mask) != scores.mask_shapes[i]) {
            mask = CreateOpBefore(candidate,block,"pd_op.reshape",{mask},ShapeAttrs(ctx,scores.mask_shapes[i]),
                                  input_types[3+i])->result(0);
        }
        args.push_back(mask);
    }
    auto * fused=CreateOpBefore(candidate,block,swin ? "pd_op.swin_attention" : "pd_op.attention",args,attrs,fused_type);
    Value result=fused->result(0);
    if (shape_analysis) {
        std::vector<symbol::DimExpr> sym_v;
        if (ReadSymbolicShape(*shape_analysis, raw_v, &sym_v)) {
            shape_analysis->SetShapeOrDataForValue(result, symbol::TensorShapeOrDataDimExprs(std::move(sym_v)));
        }
    }
    if (ValueDims(candidate->result(0))!=fused_shape) {
        auto * view=CreateOpBefore(candidate,block,"pd_op.reshape",{result},
                                   ShapeAttrs(ctx,ValueDims(candidate->result(0))),candidate->result(0).type());
        if (ValueDims(candidate->result(0)).size() == 2) {
            // A proved merge to [B*S,H*D] establishes independent packed rows;
            // generic reshape analysis must still reject arbitrary B/S folds.
            using Role = paddle::dialect::AxisRole;
            paddle::dialect::SetReshapeResultRoles(view, {Role::kSpatial, Role::kChannel});
        }
        result=view->result(0);
    }
    ReplaceValueAndOutputs(candidate->result(0),result,outputs);
    candidate->Erase();
    // The matched list is not topological (Q/K/V are independent branches).
    // Erase consumers first without dereferencing an already-erased operation.
    while (!chain.empty()) {
        bool erased=false;
        for (auto it=chain.begin();it!=chain.end();) {
            if ((*it)->use_empty()) { (*it)->Erase(); it=chain.erase(it); erased=true; }
            else ++it;
        }
        if (!erased) break;
    }
    return true;
}
// A native head tensor has an explicit head/channel boundary. Its exact
// transpose + merge establishes packed rows even when those views are shared.
void DeclareNativeHeadMergeRoles(Operation * view, const TensorDataContext * constants) {
    if (!static_tensor::Reshape(view, constants)) return;
    auto * transpose = view->operand_source(0).defining_op();
    Dims permutation;
    if (!Transpose(transpose,{0,2,1,3}) || !static_tensor::Permutation(transpose,&permutation)) return;
    auto * attention = transpose->operand_source(0).defining_op();
    if (!IsNamed(attention,"pd_op.attention") && !IsNamed(attention,"pd_op.swin_attention")) return;
    std::vector<Type> types;
    for (const auto value : attention->operands_source()) types.push_back(value ? value.type() : Type());
    Dims dims;
    try {
        dims = IsNamed(attention,"pd_op.attention") ? paddle::dialect::ValidateAttention(types,attention->attributes()) :
                                                    paddle::dialect::ValidateSwinAttention(types,attention->attributes());
    } catch (const std::invalid_argument &) { return; }
    if (dims.size()!=4 || attention->num_results()!=1 || ValueDims(attention->result(0))!=dims ||
        ValueDtype(attention->result(0))!=ValueDtype(attention->operand_source(0)) ||
        ValueDtype(view->result(0))!=ValueDtype(attention->result(0))) return;
    const int64_t B=dims[0], H=dims[1], S=dims[2], Dv=dims[3];
    if (B>INT64_MAX/S || H>INT64_MAX/Dv || ValueDims(transpose->result(0))!=Dims{B,S,H,Dv}) return;
    using Role = paddle::dialect::AxisRole;
    std::vector<Role> roles;
    if (ValueDims(view->result(0))==Dims{B*S,H*Dv}) roles={Role::kSpatial,Role::kChannel};
    else if (ValueDims(view->result(0))==Dims{B,S,H*Dv}) roles={Role::kBatch,Role::kSpatial,Role::kChannel};
    else return;
    const auto existing=paddle::dialect::GetReshapeResultRoles(view);
    if (existing) return; // Never overwrite a previously declared semantic frame.
    paddle::dialect::SetReshapeResultRoles(view,roles);
}

// Native Attention inputs are already canonical Q/K/V. Try one private scalar
// stage (only when the corresponding scale attribute is absent or 1.0 so two
// rounding stages are never merged) without rejecting an otherwise valid core.
// For 3-input unmasked Attention, only absorb when already FP16; an FP32 3-input
// Attention may later be lowered by AttentionPrecisionPass, and moving Cast(F16)
// ahead of an external FP32 scale could overflow large inputs (e.g. 1e5 * 1e-5).
// Closed Default FP16 regions absorb internal scales inside AttentionPrecisionPass.
void AbsorbInputScales(Operation * op, const std::vector<Value> * outputs, const TensorDataContext * constants) {
    const bool is_unmasked_fp16 = IsNamed(op, "pd_op.attention") && op->num_operands() == 3 &&
                                  op->num_results() == 1 && ValueDtype(op->result(0)).isa<Float16Type>();
    const bool is_masked_or_swin = (IsNamed(op, "pd_op.attention") && op->num_operands() == 4) ||
                                   (IsNamed(op, "pd_op.swin_attention") && op->num_operands() == 5);
    if (!is_unmasked_fp16 && !is_masked_or_swin) {
        return;
    }
    const char * names[] = {"q_scale","k_scale","v_scale"};
    for (uint32_t i = 0; i < 3; ++i) {
        const auto attr = op->attribute(names[i]);
        if (attr && (!attr.isa<FloatAttribute>() || attr.dyn_cast<FloatAttribute>().data() != 1.0f)) continue;
        // Walk through private transpose ops (scalar multiplication commutes
        // bit-for-bit with pure element permutation).
        Operation * consumer = op;
        uint32_t    slot     = i;
        Value       input    = op->operand_source(i);
        for (int depth = 0; depth < 2; ++depth) {
            if (!Private(input, outputs)) break;
            auto * producer = input.defining_op();
            if (IsNamed(producer, "pd_op.transpose") && producer->GetParent() == op->GetParent() &&
                producer->num_operands() == 1 && producer->operand_source(0)) {
                consumer = producer;
                slot     = 0;
                input    = producer->operand_source(0);
                continue;
            }
            break;
        }
        if (!Private(input, outputs)) continue;
        float scale = 1.0f;
        std::vector<Operation *> matched;
        if (!MatchScale(&input, &scale, &matched, constants) || matched.size() != 1 || scale == 1.0f ||
            matched[0]->GetParent() != op->GetParent()) {
            continue;
        }
        // A nonunit attribute records this independent rounding stage. Leave
        // unit factors in SSA so another invocation cannot peel a second one.
        consumer->operand(slot).set_source(input);
        op->set_attribute(names[i],FloatAttribute::get(op->ir_context(),scale));
        matched[0]->Erase();
    }
}
}  // namespace

AttentionFusionPass::AttentionFusionPass() : ::pir::Pass("attention_fusion_pass",2) {}
void AttentionFusionPass::Run(Operation * op) {
    auto & block=op->dyn_cast<ModuleOp>().block();
    auto * outputs=::pir::GraphOutputs(*this);
    auto * constants=::pir::GraphTensors(*this);
    bool changed;
    do {
        changed=false;
        for (auto & item:block) if (TryFuseQdqPacked(&item,block,outputs,constants)) {
            changed=true;break;
        }
        if (changed) continue;
        for (auto & item:block) if (TryFuseQdqCore(&item,block,outputs,constants)) {
            changed=true;break;
        }
        if (changed) continue;
        // Prefer the outer merge-head boundary before considering rank-four cores.
        for (auto & item:block) if (IsNamed(&item,"pd_op.reshape") && TryFuse(&item,block,outputs,constants)) {
            changed=true;break;
        }
        if (changed) continue;
        for (auto & item:block) if (PlainMatmul(&item) && TryFuse(&item,block,outputs,constants)) {
            changed=true;break;
        }
        if (changed) continue;
        for (auto & item:block) if (TryFuseTransposedOutput(&item,block,outputs,constants)) {
            changed=true;break;
        }
        if (changed) continue;
        for (auto & item:block) if (TryFuseChannelMajorPacked(&item,block,outputs,constants)) {
            changed=true; break;
        }
        if (changed) continue;
        for (auto & item:block) if (TryFuseTransposedCore(&item,block,outputs,constants)) {
            changed=true;break;
        }
    } while(changed);
    for (auto & item : block) {
        AbsorbInputScales(&item, outputs, constants);
    }
    for (auto & item : block) DeclareNativeHeadMergeRoles(&item,constants);
}
std::unique_ptr<::pir::Pass> CreateAttentionFusionPass() { return std::make_unique<AttentionFusionPass>(); }
}  // namespace pir
REGISTER_IR_PASS(attention_fusion_pass,pir::AttentionFusionPass);
