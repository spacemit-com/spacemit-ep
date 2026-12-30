// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/tensor_layout_plan.h"

#include "backend/default/ir_adapter.h"
#include "backend/default/operator_item.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"

namespace spacemit::operator_impl {
namespace {
constexpr uint32_t kNoValue = UINT32_MAX;

core::SpineDims Shape(pir::Value value) {
    return common::vectorize<int64_t>(value.type().dyn_cast<pir::DenseTensorType>().dims());
}

DLDataType DType(pir::Value value) {
    return cinn::tile_compiler::PirTypeToDType(value.type().dyn_cast<pir::DenseTensorType>().dtype());
}

bool Concrete(pir::Value value) {
    const auto shape = Shape(value);
    return std::all_of(shape.begin(), shape.end(), [](int64_t d) { return d >= 0; });
}

bool SingletonViewPath(pir::Value source, pir::Value destination) {
    // Placeholder -1 extents do not establish dimension equality. Only these
    // operation semantics guarantee that dynamic nonunit axes are preserved.
    auto value = destination;
    while (value != source) {
        const auto * op = value.defining_op();
        if (!op || (op->name() != "pd_op.assign" && op->name() != "pd_op.squeeze" && op->name() != "pd_op.unsqueeze")) {
            return false;
        }
        value = op->operand_source(0);
    }
    const auto from = Shape(source), to = Shape(destination);
    return from.empty() || to.empty() || from.back() == to.back();
}

bool ReadImmutableReshapeShape(const pir::Operation * op, core::SpineDims * target) {
    if (!op || op->name() != "pd_op.reshape" || op->num_operands() != 1 || op->num_results() != 1 ||
        !op->HasAttribute("shape")) {
        return false;
    }
    bool allow_zero = false;
    if (const auto allow_attr = op->attribute("allowzero")) {
        if (allow_attr.isa<pir::BoolAttribute>()) {
            allow_zero = allow_attr.dyn_cast<pir::BoolAttribute>().data();
        } else if (allow_attr.isa<pir::Int64Attribute>()) {
            allow_zero = allow_attr.dyn_cast<pir::Int64Attribute>().data() != 0;
        } else if (allow_attr.isa<pir::Int32Attribute>()) {
            allow_zero = allow_attr.dyn_cast<pir::Int32Attribute>().data() != 0;
        } else {
            return false;
        }
    }
    const auto shape_attr = op->attribute("shape").dyn_cast<pir::ArrayAttribute>();
    if (!shape_attr) {
        return false;
    }
    target->clear();
    target->reserve(shape_attr.size());
    int  inferred_count = 0;
    bool has_zero       = false;
    for (size_t i = 0; i < shape_attr.size(); ++i) {
        int64_t dim = 0;
        if (const auto i64 = shape_attr.at(i).dyn_cast<pir::Int64Attribute>()) {
            dim = i64.data();
        } else if (const auto i32 = shape_attr.at(i).dyn_cast<pir::Int32Attribute>()) {
            dim = i32.data();
        } else {
            return false;
        }
        if (dim < -1) {
            return false;
        }
        if (dim == 0) {
            has_zero = true;
        }
        if (dim == -1 && ++inferred_count > 1) {
            return false;
        }
        target->push_back(dim);
    }
    // `allowzero=1` only changes target semantics when a literal `0` appears.
    if (allow_zero && has_zero) {
        return false;
    }
    return true;
}

bool SplitSuffixProduct(const core::SpineDims & dims, int64_t suffix_elems, size_t * split_pos) {
    if (suffix_elems <= 0 || dims.empty()) {
        return false;
    }
    if (suffix_elems == 1) {
        if (dims.back() != 1) {
            return false;
        }
        *split_pos = dims.size() - 1;
        return true;
    }
    size_t  pos  = dims.size();
    int64_t prod = 1;
    while (pos > 0 && prod < suffix_elems) {
        const int64_t d = dims[pos - 1];
        if (d <= 0 || suffix_elems % d != 0 || prod > suffix_elems / d) {
            return false;
        }
        prod *= d;
        --pos;
    }
    if (prod != suffix_elems) {
        return false;
    }
    *split_pos = pos;
    return true;
}

// Prove that a single immutable shape-attribute Reshape preserves every outer
// non-unit axis (modulo unit axes) and only refactors a guaranteed contiguous
// static suffix `suffix_elems`, guaranteeing TensorLayout::TryReshape succeeds
// for every valid non-negative runtime assignment of dynamic extents.
bool DynamicReshapePreservesSuffix(pir::Value source, pir::Value destination, int64_t suffix_elems) {
    if (suffix_elems <= 0) {
        return false;
    }
    const auto * op = destination.defining_op();
    if (!op) {
        return false;
    }
    if (op->name() == "pd_op.assign" || op->name() == "pd_op.squeeze" || op->name() == "pd_op.unsqueeze") {
        return op->operand_source(0) == source && SingletonViewPath(source, destination);
    }
    core::SpineDims target;
    if (!ReadImmutableReshapeShape(op, &target) || op->operand_source(0) != source) {
        return false;
    }
    const auto src = Shape(source);
    const auto dst = Shape(destination);
    if (target.size() != dst.size() || std::any_of(src.begin(), src.end(), [](int64_t d) { return d == 0; }) ||
        std::any_of(dst.begin(), dst.end(), [](int64_t d) { return d == 0; })) {
        return false;
    }
    size_t src_split = 0;
    size_t dst_split = 0;
    if (!SplitSuffixProduct(src, suffix_elems, &src_split) || !SplitSuffixProduct(dst, suffix_elems, &dst_split)) {
        return false;
    }
    // Every axis in inner_dst must be statically fixed by `target`.
    for (size_t j = dst_split; j < dst.size(); ++j) {
        const bool fixed_pos  = target[j] > 0 && target[j] == dst[j];
        const bool copied_pos = target[j] == 0 && j < src.size() && src[j] == dst[j];
        if (!fixed_pos && !copied_pos) {
            return false;
        }
    }
    // Match outer non-unit axes 1-to-1 in exact order. Dynamic outer axes are
    // proven equal via aligned `target[j] == 0` copy or (at most one) `-1`
    // inferred from exact static-suffix and static-outer element conservation.
    std::vector<std::pair<size_t, int64_t>> src_nonunit;
    std::vector<std::pair<size_t, int64_t>> dst_nonunit;
    for (size_t i = 0; i < src_split; ++i) {
        if (src[i] != 1) {
            src_nonunit.emplace_back(i, src[i]);
        }
    }
    for (size_t j = 0; j < dst_split; ++j) {
        if (dst[j] == 1) {
            const bool fixed_one  = target[j] == 1;
            const bool copied_one = target[j] == 0 && j < src.size() && src[j] == 1;
            if (!fixed_one && !copied_one) {
                return false;
            }
            continue;
        }
        dst_nonunit.emplace_back(j, dst[j]);
    }
    if (src_nonunit.size() != dst_nonunit.size()) {
        return false;
    }
    int inferred_dyn = 0;
    for (size_t k = 0; k < src_nonunit.size(); ++k) {
        const auto [si, sd] = src_nonunit[k];
        const auto [dj, dd] = dst_nonunit[k];
        if ((sd < 0) != (dd < 0)) {
            return false;
        }
        if (sd > 0) {
            if (sd != dd) {
                return false;
            }
            const bool fixed_pos  = target[dj] == dd;
            const bool copied_pos = target[dj] == 0 && dj < src.size() && src[dj] == dd;
            if (!fixed_pos && !copied_pos) {
                return false;
            }
        } else {
            if (target[dj] == 0) {
                if (dj != si) {
                    return false;
                }
            } else if (target[dj] == -1) {
                if (++inferred_dyn > 1) {
                    return false;
                }
            } else {
                return false;
            }
        }
    }
    return true;
}
}  // namespace

pir::Value TensorLayoutPlan::Root(pir::Value value) const {
    if (analyzed_) {
        return values_.at(root_ids_.at(value_index_.at(value)));
    }
    while (recipes_.at(value).parent) {
        value = recipes_.at(value).parent;
    }
    return value;
}

bool TensorLayoutPlan::Exact(pir::Value a, pir::Value b) const {
    const auto exact_root = [&](pir::Value value) {
        while (recipes_.at(value).parent && recipes_.at(value).axis < 0) {
            value = recipes_.at(value).parent;
        }
        return value;
    };
    return exact_root(a) == exact_root(b);
}

bool TensorLayoutPlan::Disjoint(pir::Value a, pir::Value b) const {
    if (Root(a) != Root(b)) {
        return true;
    }
    // Different children of the same admitted partition have disjoint logical
    // coordinates even when their enclosing physical address spans intersect.
    for (auto x = a; recipes_.at(x).parent; x = recipes_.at(x).parent) {
        const auto & left = recipes_.at(x);
        if (left.axis < 0) {
            continue;
        }
        for (auto y = b; recipes_.at(y).parent; y = recipes_.at(y).parent) {
            const auto & right = recipes_.at(y);
            if (left.partition_id != SIZE_MAX && left.partition_id == right.partition_id &&
                left.section != right.section) {
                return true;
            }
        }
    }
    return false;
}

bool TensorLayoutPlan::Compact(pir::Value value) const {
    const auto & recipe = recipes_.at(value);
    if (!recipe.parent) {
        return true;
    }
    if (!Compact(recipe.parent)) {
        return false;
    }
    if (recipe.axis <= 0) {
        return true;
    }
    const auto shape = Shape(recipe.parent);
    return std::all_of(shape.begin(), shape.end() - 1, [](int64_t d) { return d == 1; });
}

int64_t TensorLayoutPlan::GuaranteedContiguousSuffix(pir::Value                       value,
                                                     std::unordered_set<pir::Value> & visiting) const {
    if (!visiting.insert(value).second) {
        return 0;
    }
    const auto & recipe = recipes_.at(value);
    const auto   dims   = Shape(value);
    if (dims.empty() || std::any_of(dims.begin(), dims.end(), [](int64_t d) { return d == 0; })) {
        return 0;
    }
    if (!recipe.parent) {
        int64_t prod = 1;
        for (size_t i = dims.size(); i-- > 0;) {
            if (dims[i] <= 0 || prod > INT64_MAX / dims[i]) {
                break;
            }
            prod *= dims[i];
        }
        return prod;
    }
    if (recipe.axis >= 0) {
        if (recipe.slice_shape != value) {
            return 0;
        }
        if (recipe.axis == static_cast<int64_t>(dims.size()) - 1) {
            return dims.back() > 0 ? dims.back() : 0;
        }
        // An axis-0 Split on a pitched parent preserves any contiguous inner
        // suffix that lies strictly inside axes 1..rank-1.
        if (recipe.axis == 0 && dims.size() >= 2) {
            const int64_t parent_suffix = GuaranteedContiguousSuffix(recipe.parent, visiting);
            size_t        split_pos     = 0;
            if (parent_suffix > 0 && SplitSuffixProduct(dims, parent_suffix, &split_pos) && split_pos >= 1) {
                return parent_suffix;
            }
        }
        return 0;
    }
    const int64_t parent_suffix = GuaranteedContiguousSuffix(recipe.parent, visiting);
    if (parent_suffix <= 0) {
        return 0;
    }
    if (recipe.is_full_rejoin) {
        return parent_suffix;
    }
    return DynamicReshapePreservesSuffix(recipe.parent, value, parent_suffix) ? parent_suffix : 0;
}

bool TensorLayoutPlan::Reshapeable(pir::Value source, pir::Value destination) const {
    if (DType(source) != DType(destination)) {
        return false;
    }
    if (Compact(source)) {
        return true;
    }
    // Inserting/removing statically unit axes preserves every physical chunk
    // for all accepted dynamic extents.
    if (SingletonViewPath(source, destination)) {
        return true;
    }
    // Immutable shape-attribute Reshapes that refactor only a guaranteed
    // contiguous static suffix while preserving outer non-unit axes remain
    // valid views for every accepted dynamic extent.
    std::unordered_set<pir::Value> visiting;
    const int64_t                  suffix = GuaranteedContiguousSuffix(source, visiting);
    if (suffix > 0) {
        if (const auto it = recipes_.find(destination);
            it != recipes_.end() && it->second.parent == source && it->second.is_full_rejoin) {
            return true;
        }
        if (DynamicReshapePreservesSuffix(source, destination, suffix)) {
            return true;
        }
    }
    if (!Concrete(source) || !Concrete(destination)) {
        return false;
    }
    try {
        std::unordered_map<pir::Value, Resolved> cache;
        TensorLayout                             mapped;
        return ResolveOne(source, cache).layout.TryReshape(Shape(destination), DType(destination), mapped);
    } catch (const std::exception &) {
        return false;
    }
}

bool TensorLayoutPlan::Valid() const {
    // Validate fixed external ownership and physical-view representability
    // before committing a candidate, so valid graphs keep their copy fallback.
    std::unordered_map<pir::Value, pir::Value> boundary;
    for (auto value : values_) {
        std::unordered_set<pir::Value> seen;
        for (auto p = value; p; p = recipes_.at(p).parent) {
            if (!seen.insert(p).second) {
                return false;
            }
        }
    }
    for (auto value : borrowed_) {
        if (Root(value) != value) {
            return false;
        }
    }
    for (auto value : outputs_) {
        const auto root = Root(value);
        if (borrowed_.count(root) || !Compact(value) || !Exact(value, root)) {
            return false;
        }
        if (!boundary.emplace(root, value).second) {
            return false;
        }
    }
    for (const auto & [value, recipe] : recipes_) {
        if (!recipe.parent) {
            continue;
        }
        if (recipe.axis < 0 && !Reshapeable(recipe.parent, value)) {
            return false;
        }
        if (recipe.axis >= 0 && recipe.slice_shape != value) {
            // Relocating an exact-view producer is legal only if its shape
            // preserves the assigned slice mapping for every accepted shape.
            if (recipe.axis == 0 && Compact(recipe.parent)) {
                continue;
            }
            if (SingletonViewPath(value, recipe.slice_shape)) {
                continue;
            }
            if (!Concrete(recipe.slice_shape) || !Concrete(value)) {
                return false;
            }
            try {
                std::unordered_map<pir::Value, Resolved> cache;
                ResolveOne(value, cache);
            } catch (const std::exception &) {
                return false;
            }
        }
    }
    // Every real write must be disjoint from other reads in that item;
    // ordinary operations never acquire in-place storage as a side effect of
    // joining groups.
    for (auto * operation : operations_) {
        if (AliasOnly(operation)) {
            continue;
        }
        for (auto output : operation->results()) {
            for (uint32_t i = 0; i < operation->num_operands(); ++i) {
                const auto input = operation->operand_source(i);
                if (!input || Disjoint(input, output)) {
                    continue;
                }
                return false;
            }
        }
    }
    return true;
}

void TensorLayoutPlan::Analyze(const cinn::tile_compiler::SpineGraphImportResult & imported, bool parallel_stages) {
    SPINE_EXPECT(!analyzed_, "Default tensor layouts are analyzed once");
    outputs_       = imported.outputs;
    const auto add = [&](pir::Value value) {
        if (value && recipes_.emplace(value, Recipe{}).second) {
            values_.push_back(value);
        }
    };
    for (auto value : imported.inputs) {
        add(value);
        borrowed_.insert(value);
    }
    for (auto value : imported.tensor_data.Initializers()) {
        add(value);
        borrowed_.insert(value);
    }
    for (auto & op : *imported.program->block()) {
        for (auto value : op.operands_source()) {
            add(value);
        }
        for (auto value : op.results()) {
            add(value);
        }
        if (op.isa<paddle::dialect::ModuleInitOp>()) {
            for (auto value : op.results()) {
                borrowed_.insert(value);
            }
        } else {
            operations_.push_back(&op);
        }
    }
    // Preserve the established exact view contract first. New slice candidates
    // are transactional and cannot invalidate those views.
    for (auto * op : operations_) {
        if (pir::IsBufferView(op)) {
            if (Reshapeable(op->operand_source(0), op->result(0))) {
                recipes_.at(op->result(0)).parent = op->operand_source(0);
                aliases_.insert(op);
            }
        }
    }
    SPINE_EXPECT(Valid(), "Default invalid existing view lifetime");
    for (auto * op : operations_) {
        const bool split = op->name() == "pd_op.split", concat = op->name() == "pd_op.concat";
        if (!split && !concat) {
            continue;
        }
        auto       value = split ? op->operand_source(0) : op->result(0);
        const auto rank  = int64_t(Shape(value).size());
        int64_t    axis  = IRAdapter(*op).Int("axis", 0);
        if (axis < 0) {
            axis += rank;
        }
        if (!rank || (axis != 0 && axis != rank - 1)) {
            continue;
        }
        const size_t                               saved_partitions = partition_specs_.size();
        std::vector<std::pair<pir::Value, Recipe>> saved;
        const auto                                 assign = [&](pir::Value changed, Recipe next) {
            auto & current = recipes_.at(changed);
            saved.emplace_back(changed, std::move(current));
            current = std::move(next);
        };
        bool admitted = true;
        if (split) {
            const size_t  pid = partition_specs_.size();
            PartitionSpec spec{ op, axis, {} };
            spec.sections.reserve(op->num_results());
            for (uint32_t i = 0; i < op->num_results(); ++i) {
                const auto output = op->result(i);
                spec.sections.push_back(output);
                assign(output, { value, output, pid, axis, i });
            }
            partition_specs_.push_back(std::move(spec));
        } else {
            // Rejoining an existing complete partition needs no relocation or new PartitionSpec.
            const auto & first  = recipes_.at(op->operand_source(0));
            bool         rejoin = first.axis == axis && first.section == 0 && first.partition_id != SIZE_MAX &&
                          partition_specs_[first.partition_id].op->name() == "pd_op.split" &&
                          partition_specs_[first.partition_id].sections.size() == op->num_operands();
            for (uint32_t i = 0; rejoin && i < op->num_operands(); ++i) {
                const auto & part = recipes_.at(op->operand_source(i));
                rejoin            = part.partition_id == first.partition_id && part.section == i;
            }
            if (rejoin) {
                auto next           = recipes_.at(value);
                next.parent         = first.parent;
                next.is_full_rejoin = true;
                assign(value, std::move(next));
            } else {
                const size_t  pid = partition_specs_.size();
                PartitionSpec spec{ op, axis, {} };
                spec.sections.reserve(op->num_operands());
                std::unordered_set<pir::Value> moved;
                for (uint32_t i = 0; i < op->num_operands(); ++i) {
                    const auto input = op->operand_source(i), root = Root(input);
                    if (!Exact(input, root) || borrowed_.count(root) || !moved.insert(root).second ||
                        root == Root(value)) {
                        admitted = false;
                        break;
                    }
                    spec.sections.push_back(input);
                    assign(root, { value, input, pid, axis, i });
                }
                if (admitted) {
                    partition_specs_.push_back(std::move(spec));
                }
            }
        }
        aliases_.insert(op);
        if (!admitted || !Valid()) {
            for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
                recipes_.at(it->first) = std::move(it->second);
            }
            aliases_.erase(op);
            partition_specs_.resize(saved_partitions);
        }
    }
    std::unordered_map<pir::Value, size_t> indices;
    for (auto value : values_) {
        const auto root           = Root(value);
        const auto [it, inserted] = indices.emplace(root, groups_.size());
        if (inserted) {
            groups_.push_back({ root });
        }
        groups_[it->second].members.push_back(value);
    }
    BuildStages();
    // A last-use input stays live through every write in its epoch (stage when
    // parallel_stages, sequential op index when workers == 1).
    op_epochs_.assign(operations_.size(), SIZE_MAX);
    size_t next_epoch = 0;
    for (size_t stage = 0; stage < stages_.size(); ++stage) {
        for (auto index : stages_[stage]) {
            const size_t epoch = parallel_stages ? stage : next_epoch++;
            op_epochs_[index]  = epoch;
            const auto * op    = operations_[index];
            for (auto value : op->operands_source()) {
                if (value) {
                    auto & group = groups_[indices.at(Root(value))];
                    group.end    = std::max(group.end, epoch + 1);
                }
            }
            for (auto value : op->results()) {
                auto & group = groups_[indices.at(Root(value))];
                group.begin  = std::min(group.begin, epoch);
                group.end    = std::max(group.end, epoch + 1);
            }
        }
    }
    lifetime_epochs_ = parallel_stages ? stages_.size() : next_epoch;
    FreezeRecipes();
}

void TensorLayoutPlan::FreezeRecipes() {
    SPINE_EXPECT(values_.size() < kNoValue && partition_specs_.size() < kNoValue,
                 "Default tensor layout index exceeds 32-bit range");
    const size_t n = values_.size();
    value_index_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        value_index_.emplace(values_[i], static_cast<uint32_t>(i));
    }

    // Parent-only topological order: slice_shape supplies PIR dimensions only,
    // never a physical layout dependency.
    std::vector<uint32_t> parent_ids(n, kNoValue);
    for (size_t i = 0; i < n; ++i) {
        const auto & recipe = recipes_.at(values_[i]);
        if (recipe.parent) {
            parent_ids[i] = value_index_.at(recipe.parent);
        }
    }
    std::vector<uint8_t>  visited(n, 0);
    std::vector<uint32_t> order;
    order.reserve(n);
    std::vector<uint32_t> chain;
    for (uint32_t i = 0; i < n; ++i) {
        if (visited[i]) {
            continue;
        }
        chain.clear();
        for (uint32_t cur = i; cur != kNoValue && !visited[cur]; cur = parent_ids[cur]) {
            chain.push_back(cur);
        }
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            visited[*it] = 1;
            order.push_back(*it);
        }
    }

    root_ids_.resize(n);
    std::vector<uint32_t> partition_remap(partition_specs_.size(), kNoValue);
    compiled_recipes_.reserve(n);
    for (uint32_t id : order) {
        const uint32_t pid = parent_ids[id];
        root_ids_[id]      = (pid == kNoValue) ? id : root_ids_[pid];
        const auto & src   = recipes_.at(values_[id]);

        CompiledRecipe compiled;
        compiled.value_id  = id;
        compiled.parent_id = pid;
        compiled.root_id   = root_ids_[id];
        compiled.axis      = src.axis;
        if (src.parent && src.axis >= 0) {
            compiled.slice_shape_id = value_index_.at(src.slice_shape);
            compiled.section_index  = static_cast<uint32_t>(src.section);
            uint32_t & mapped       = partition_remap[src.partition_id];
            if (mapped == kNoValue) {
                mapped                 = static_cast<uint32_t>(compiled_partitions_.size());
                const auto &      spec = partition_specs_[src.partition_id];
                CompiledPartition cp;
                cp.axis = spec.axis;
                cp.section_value_ids.reserve(spec.sections.size());
                for (auto sec_val : spec.sections) {
                    cp.section_value_ids.push_back(value_index_.at(sec_val));
                }
                compiled_partitions_.push_back(std::move(cp));
            }
            compiled.partition_id = mapped;
        }
        compiled_recipes_.push_back(compiled);
    }

    analyzed_ = true;
    recipes_.clear();
    partition_specs_.clear();
}

void TensorLayoutPlan::BuildStages() {
    using Batch = std::vector<size_t>;
    std::unordered_map<const pir::Operation *, size_t> indices;
    std::vector<Batch>                                 successors(operations_.size()), pending;
    std::vector<size_t>                                remaining(operations_.size());
    for (size_t i = 0; i < operations_.size(); ++i) {
        auto * op = operations_[i];
        // Count each operand edge, including repeated uses of a value.
        for (auto input : op->operands_source()) {
            if (input && !borrowed_.count(input)) {
                successors[indices.at(input.defining_op())].push_back(i);
                ++remaining[i];
            }
        }
        indices.emplace(op, i);
        if (!remaining[i]) {
            // Inputs and initializers are not producer operations.
            pending.push_back({ i });
        }
    }

    // Visit the first PIR branch first. Each producer releases its own batch
    // of ready children, so independent branches stay separate after a fork.
    std::reverse(pending.begin(), pending.end());
    while (!pending.empty()) {
        auto batch = std::move(pending.back());
        pending.pop_back();
        const auto start = pending.size();
        for (auto index : batch) {
            Batch children;
            for (auto child : successors[index]) {
                if (--remaining[child] == 0) {
                    children.push_back(child);
                }
            }
            if (!children.empty()) {
                pending.push_back(std::move(children));
            }
        }
        std::reverse(pending.begin() + start, pending.end());

        // A zero-copy Split can release siblings, but never needs a barrier.
        batch.erase(std::remove_if(batch.begin(), batch.end(), [&](size_t i) { return AliasOnly(operations_[i]); }),
                    batch.end());
        if (!batch.empty()) {
            stages_.push_back(std::move(batch));
        }
    }
}

const TensorLayoutPlan::Resolved & TensorLayoutPlan::ResolveOne(
    pir::Value                                 value,
    std::unordered_map<pir::Value, Resolved> & cache) const {
    const auto found = cache.find(value);
    if (found != cache.end()) {
        return found->second;
    }
    const auto & recipe = recipes_.at(value);
    Resolved     result{ value, TensorLayout(Shape(value), DType(value)), 0 };
    if (recipe.parent) {
        const auto & parent = ResolveOne(recipe.parent, cache);
        result.root         = parent.root;
        result.offset       = parent.offset;
        if (recipe.axis < 0) {
            SPINE_EXPECT(parent.layout.TryReshape(Shape(value), DType(value), result.layout),
                         "Default resolved view violates its compiled mapping");
        } else {
            const auto & sections = partition_specs_[recipe.partition_id].sections;
            int64_t      start    = 0;
            for (size_t i = 0; i < recipe.section; ++i) {
                start = TensorLayout::Add(start, Shape(sections[i]).at(recipe.axis));
            }
            const auto pitch = parent.layout.strides.at(recipe.axis);
            result.offset    = TensorLayout::Add(result.offset, TensorLayout::Multiply(start, pitch));
            TensorLayout slice(Shape(recipe.slice_shape), DType(value), parent.layout.strides.data());
            SPINE_EXPECT(slice.TryReshape(Shape(value), DType(value), result.layout),
                         "Default producer cannot represent its compiled destination slice");
        }
    }
    return cache.emplace(value, std::move(result)).first->second;
}

void TensorLayoutPlan::Resolve(std::vector<Resolved> & out) const {
    SPINE_EXPECT(analyzed_, "Default tensor layouts must be analyzed before resolving");
    out.resize(values_.size());

    // Precompute exclusive prefix sums once per admitted Split/Concat partition.
    std::vector<std::vector<int64_t>> prefixes(compiled_partitions_.size());
    for (size_t p = 0; p < compiled_partitions_.size(); ++p) {
        const auto & cp = compiled_partitions_[p];
        auto &       px = prefixes[p];
        px.resize(cp.section_value_ids.size());
        int64_t acc = 0;
        for (size_t i = 0; i < cp.section_value_ids.size(); ++i) {
            px[i] = acc;
            acc   = TensorLayout::Add(acc, Shape(values_[cp.section_value_ids[i]]).at(cp.axis));
        }
    }

    for (const auto & r : compiled_recipes_) {
        const auto value = values_[r.value_id];
        const auto dtype = DType(value);
        const auto shape = Shape(value);
        auto &     dst   = out[r.value_id];
        if (r.parent_id == kNoValue) {
            dst = { value, TensorLayout(shape, dtype), 0 };
            continue;
        }
        const auto & parent = out[r.parent_id];
        dst.root            = parent.root;
        dst.offset          = parent.offset;
        if (r.axis < 0) {
            SPINE_EXPECT(parent.layout.TryReshape(shape, dtype, dst.layout),
                         "Default resolved view violates its compiled mapping");
        } else {
            const auto start = prefixes[r.partition_id][r.section_index];
            const auto pitch = parent.layout.strides.at(r.axis);
            dst.offset       = TensorLayout::Add(dst.offset, TensorLayout::Multiply(start, pitch));
            TensorLayout slice(Shape(values_[r.slice_shape_id]), dtype, parent.layout.strides.data());
            SPINE_EXPECT(slice.TryReshape(shape, dtype, dst.layout),
                         "Default producer cannot represent its compiled destination slice");
        }
    }

    for (const auto & r : compiled_recipes_) {
        const auto & result = out[r.value_id];
        const auto & owner  = out[r.root_id];
        SPINE_EXPECT(
            result.layout.span == 0 || TensorLayout::Add(result.offset, result.layout.span) <= owner.layout.span,
            "Default tensor slice exceeds its storage owner");
    }
}
}  // namespace spacemit::operator_impl
