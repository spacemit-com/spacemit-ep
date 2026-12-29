// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/slice_propagation_pass.h"

#include <map>
#include <unordered_map>

#include "core/pointwise_ops.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/slice_candidate.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {
using static_tensor::Dims;

struct Region {
    size_t  axis;
    int64_t start, end;

    bool operator==(const Region & other) const {
        return axis == other.axis && start == other.start && end == other.end;
    }
};

struct InputCut {
    uint32_t slot;
    Region   region;
};

struct Plan {
    Operation *           op;
    Region                output;
    std::vector<InputCut> inputs;
};

// Only identical requests can share a narrowed producer. Unaccounted uses
// (including parameter slots) always require the original full value.
struct Demand {
    Region region{};
    size_t uses     = 0;
    bool   conflict = false;

    void Add(Region r) {
        if (uses && !(region == r)) {
            conflict = true;
        }
        ++uses;
        region = r;
    }
};

bool StaticShape(Value v) {
    int64_t count;
    return v && AsTensorType(v) && static_tensor::Product(ValueDims(v), &count);
}

bool ScalarParameters(Operation * op, uint32_t first, const TensorDataContext & constants) {
    for (const auto * key : { "quantize_type_0", "quantize_type_1", "quantize_type_out" }) {
        if (IsNamed(op, "pd_op.matmul") && std::string_view(key) == "quantize_type_1") {
            continue;
        }
        if (auto attr = op->attribute(key)) {
            auto mode = attr.dyn_cast<StrAttribute>();
            if (!mode || mode.AsString() != "pertensor") {
                return false;
            }
        }
    }
    for (uint32_t i = first; i < op->num_operands(); ++i) {
        auto v = op->operand_source(i);
        if (!v) {
            continue;
        }
        // Weight encodings belong to the unchanged contraction, not the rows.
        if (IsNamed(op, "pd_op.matmul") && (i == 5 || i == 6)) {
            continue;
        }
        if (!constants.IsInitializer(v) || (!ValueDims(v).empty() && ValueDims(v) != Dims{ 1 })) {
            return false;
        }
    }
    return true;
}

// An equal-shape join can give a graph input (or a free axis of a
// runtime MatMul) its channel role. Inserting a Slice on that path cuts
// the constraint. Slicing an initializer also loses its broadcast exemption.
// Look through unary chains and views to the source of the coordinates.
bool HasInternalRowSource(Value value, const TensorDataContext & constants) {
    while (auto * op = value.defining_op()) {
        if (IsNamed(op, "pd_op.matmul")) {
            return op->num_operands() >= 2 && constants.IsInitializer(op->operand_source(1));
        }
        if (IsNamed(op, "pd_op.attention") || IsNamed(op, "pd_op.layer_norm")) return true;
        const auto * point = spacemit::core::FindPointwise(op->name());
        if (point && point->axis_rule == spacemit::core::AxisRule::kBroadcast) return true;
        if (!IsNamed(op, "pd_op.reshape") && !IsNamed(op, "pd_op.transpose") &&
            (!point || point->axis_rule != spacemit::core::AxisRule::kPreserve)) return false;
        value = op->operand_source(0);
    }
    return false;
}

// Multi-row results may expose a changed row role to a later join.
// A terminal conversion chain, including the DQ after a sliced INT8
// projection, observes only the values and their shape.
bool EndsInPointwiseChain(Value value) {
    while (!value.use_empty()) {
        if (!value.HasOneUse()) return false;
        auto * user = value.use_begin()->owner();
        const auto * point = spacemit::core::FindPointwise(user->name());
        if (!point || point->axis_rule != spacemit::core::AxisRule::kPreserve ||
            user->num_results() != 1 || user->operand_source(0) != value) return false;
        value = user->result(0);
    }
    return true;
}

bool MapInputs(Plan & plan, const TensorDataContext & constants) {
    auto * op = plan.op;
    if (!op->num_operands() || !StaticShape(op->operand_source(0))) {
        return false;
    }
    auto       r    = plan.output;
    const auto out  = ValueDims(op->result(0));
    const auto in   = ValueDims(op->operand_source(0));
    const auto same = [&]() {
        if (in != out) {
            return false;
        }
        plan.inputs.push_back({ 0, r });
        return true;
    };
    if (IsNamed(op, "pd_op.transpose")) {
        Dims perm;
        if (!static_tensor::Permutation(op, &perm)) {
            return false;
        }
        r.axis = perm[r.axis];
    } else if (IsNamed(op, "pd_op.reshape")) {
        if (!static_tensor::Reshape(op, &constants)) {
            return false;
        }
        // Matching extent and inner stride preserve the same interval in
        // every outer row. Static reshape already proves equal element count.
        int64_t stride = 1;
        for (size_t i = r.axis + 1; i < out.size(); ++i) {
            stride *= out[i];
        }
        int64_t inner = 1;
        for (size_t i = in.size(); i-- > 0;) {
            if (inner == stride && in[i] == out[r.axis]) {
                r.axis = i;
                plan.inputs.push_back({ 0, r });
                return true;
            }
            inner *= in[i];
        }
        return false;
    } else if (IsNamed(op, "pd_op.matmul")) {
        // Keep K, weight packing and column bias unchanged. In particular a
        // DQ(weight) is not an initializer: later passes may quantize X dynamically.
        if (op->num_operands() < 2 || in.size() < 2 || in.size() != out.size() || r.axis + 1 >= in.size() ||
            !std::equal(in.begin(), in.end() - 1, out.begin())) {
            return false;
        }
        // Shortening M can newly trigger MatmulRows. A Slice producer
        // cannot supply the external layout proof for folding batch and
        // spatial axes together. Keep the original projection in that case.
        auto rows = in;
        rows[r.axis] = r.end - r.start;
        if (std::count_if(rows.begin(), rows.end() - 1, [](int64_t n) { return n > 1; }) > 1) return false;
        const auto tx = op->attribute("transA");
        if (tx && (!tx.isa<BoolAttribute>() || tx.dyn_cast<BoolAttribute>().data())) {
            return false;
        }
        auto rhs = op->operand_source(1);
        if (!rhs || !constants.IsInitializer(rhs) || !StaticShape(rhs) || ValueDims(rhs).size() != 2) {
            return false;
        }
        if (op->num_operands() > 2 && op->operand_source(2) && ValueDims(op->operand_source(2)) != Dims{ out.back() }) {
            return false;
        }
        if (!ScalarParameters(op, 3, constants)) {
            return false;
        }
    } else if (IsNamed(op, "pd_op.layer_norm") || IsNamed(op, "pd_op.softmax")) {
        auto axis = ReadIntegerAttr(op->attribute("axis"));
        if (IsNamed(op, "pd_op.layer_norm") && !op->HasAttribute("axis")) {
            axis = -1;
        }
        if (!axis) {
            return false;
        }
        const auto rank = static_cast<int64_t>(out.size());
        auto       a    = *axis < 0 ? *axis + rank : *axis;
        if (a < 0 || a >= rank || static_cast<int64_t>(r.axis) == a) {
            return false;
        }
        if (IsNamed(op, "pd_op.layer_norm") &&
            (static_cast<int64_t>(r.axis) > a || !ScalarParameters(op, 3, constants))) {
            return false;
        }
        return same();
    } else if (IsNamed(op, "pd_op.quantize_linear") || IsNamed(op, "pd_op.dequantize_linear") ||
               IsNamed(op, "pd_op.requantize_linear")) {
        if (!ScalarParameters(op, 1, constants)) {
            return false;
        }
        if (!IsNamed(op, "pd_op.requantize_linear") && paddle::dialect::QuantizationType(op) != "pertensor") {
            return false;
        }
        return same();
    } else {
        const auto * point = spacemit::core::FindPointwise(op->name());
        if (!point || point->axis_rule == spacemit::core::AxisRule::kSpecial ||
            point->family == spacemit::core::PointwiseFamily::kCopy || op->num_operands() < point->data_arity ||
            !ScalarParameters(op, point->data_arity, constants)) {
            return false;
        }
        if (point->axis_rule == spacemit::core::AxisRule::kPreserve) {
            return same();
        }
        for (uint32_t slot = 0; slot < point->data_arity; ++slot) {
            auto v = op->operand_source(slot);
            if (!StaticShape(v)) {
                return false;
            }
            auto dims = ValueDims(v);
            if (dims.size() > out.size()) {
                return false;
            }
            const auto offset = out.size() - dims.size();
            if (r.axis < offset || dims[r.axis - offset] == 1) {
                continue;
            }
            if (dims[r.axis - offset] != out[r.axis]) {
                return false;
            }
            plan.inputs.push_back({
                slot, { r.axis - offset, r.start, r.end }
            });
        }
        // Check before propagating demand to either producer. A shared
        // projection may remain full on one side, so a multi-row interval
        // could acquire different row roles on the two sides of the join.
        if (point->data_arity == 2 && op->operand_source(0) != op->operand_source(1)) {
            if (plan.inputs.size() == 2 && r.end - r.start != 1) return false;
            for (auto cut : plan.inputs) {
                if (!HasInternalRowSource(op->operand_source(cut.slot), constants)) return false;
            }
        }
        return !plan.inputs.empty();
    }
    plan.inputs.push_back({ 0, r });
    return true;
}

ArrayAttribute Array(IrContext * ctx, const Dims & dims) {
    std::vector<Attribute> attrs;
    for (auto d : dims) {
        attrs.push_back(Int64Attribute::get(ctx, d));
    }
    return ArrayAttribute::get(ctx, attrs);
}

DenseTensorType Narrow(Value value, Region r) {
    auto type    = AsTensorType(value);
    auto dims    = ValueDims(value);
    dims[r.axis] = r.end - r.start;
    return DenseTensorType::get(type.ir_context(), type.dtype(), common::make_ddim(dims), type.data_layout(),
                                type.lod(), type.offset());
}

class SlicePropagationPass : public Pass {
  public:
    SlicePropagationPass() : Pass("slice_propagation_pass", 2) {}

    void Run(Operation * module) override {
        auto & block     = module->dyn_cast<ModuleOp>().block();
        auto * outputs   = GraphOutputs(*this);
        auto * constants = GraphTensors(*this);
        if (!outputs || !constants) {
            return;
        }
        std::vector<Operation *>          slices;
        std::unordered_map<Value, Demand> demand;
        for (auto & op : block) {
            SliceCandidate s;
            if (!ExtractSliceCandidate(&op, 0, &s) || !StaticShape(s.source) || !StaticShape(op.result(0)) ||
                s.end - s.start == ValueDims(s.source)[s.axis]) {
                continue;
            }
            if (s.end - s.start > 1 && !EndsInPointwiseChain(op.result(0))) {
                continue;
            }
            slices.push_back(&op);
            demand[s.source].Add({ static_cast<size_t>(s.axis), s.start, s.end });
        }
        if (slices.empty()) {
            return;
        }

        std::vector<Plan> plans;
        for (auto it = block.rbegin(); it != block.rend(); ++it) {
            auto * op = &*it;
            if (op->num_results() != 1) {
                continue;
            }
            auto result = op->result(0);
            auto found  = demand.find(result);
            if (found == demand.end() || found->second.conflict || found->second.uses != result.use_count() ||
                static_tensor::Exported(result, outputs)) {
                continue;
            }
            Plan plan{ op, found->second.region, {} };
            if (!MapInputs(plan, *constants)) {
                continue;
            }
            for (auto cut : plan.inputs) {
                demand[op->operand_source(cut.slot)].Add(cut.region);
            }
            plans.push_back(std::move(plan));
        }

        // Emit in dominance order. A full producer can feed different cuts on
        // separate edges. Identical boundary slices share the earliest copy.
        std::unordered_map<Value, Value>                 narrowed;
        std::unordered_map<Value, std::map<Dims, Value>> boundaries;
        for (auto it = plans.rbegin(); it != plans.rend(); ++it) {
            auto * op   = it->op;
            auto   args = op->operands_source();
            // A view alone saves no work. Avoid creating multiple boundary
            // copies for a broadcast op unless it also shrinks a producer.
            if (IsNamed(op, "pd_op.reshape") && !narrowed.count(args[0])) {
                continue;
            }
            if (it->inputs.size() == 2 && args[0] != args[1] && !narrowed.count(args[0]) && !narrowed.count(args[1])) {
                continue;
            }
            auto * ctx = op->ir_context();
            for (auto cut : it->inputs) {
                auto & arg      = args[cut.slot];
                auto   producer = narrowed.find(arg);
                if (producer != narrowed.end()) {
                    arg = producer->second;
                    continue;
                }
                const auto r     = cut.region;
                const auto axis  = static_cast<int64_t>(r.axis);
                auto &     slice = boundaries[arg][{ axis, r.start, r.end }];
                if (!slice) {
                    slice = CreateOpBefore(op, block, "pd_op.slice", { arg },
                                           { { "axes", Array(ctx, { axis }) },
                                             { "starts", Array(ctx, { r.start }) },
                                             { "ends", Array(ctx, { r.end }) },
                                             { "strides", Array(ctx, { 1 }) } },
                                           Narrow(arg, r))
                                ->result(0);
                }
                arg = slice;
            }
            auto attrs = op->attributes();
            attrs.erase("sym_shape_str");
            auto type = Narrow(op->result(0), it->output);
            if (IsNamed(op, "pd_op.reshape")) {
                args.resize(1);
                attrs["shape"] = Array(ctx, common::vectorize<int64_t>(type.dims()));
            }
            auto replacement = CreateOpBefore(op, block, op->name(), args, attrs, type)->result(0);
            CopySourceProvenance(op->result(0), replacement);
            narrowed.emplace(op->result(0), replacement);
        }
        for (auto * slice : slices) {
            auto found = narrowed.find(slice->operand_source(0));
            if (found == narrowed.end()) {
                continue;
            }
            ReplaceValueAndOutputs(slice->result(0), found->second, outputs);
            slice->Erase();
        }
        for (auto & plan : plans) {
            if (narrowed.count(plan.op->result(0))) {
                plan.op->Erase();
            }
        }
    }
};
}  // namespace

std::unique_ptr<Pass> CreateSlicePropagationPass() {
    return std::make_unique<SlicePropagationPass>();
}
}  // namespace pir
