// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_graph_executor.h"
#include "core/core.h"

#include <atomic>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/tensor_layout.h"
#include "framework/constant_buffer.h"
#include "spacemit_ep_core.h"

#include "backend/default/native_kernel.h"
#include "backend/default/operator_item.h"
#include "backend/default/operator_manager.h"
#include "backend/default/runtime_memory_plan.h"
#include "backend/default/tensor_layout_plan.h"
#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_constant_preparation.h"
#include "paddle/common/shape_expression.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/frontend_optimize.h"
#include "paddle/frontend/passes_infer_shape.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/block_argument.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_mapping.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"

namespace spacemit::operator_impl {
namespace {
using core::SpineDims;
using framework::SpineGraphIOTensor;
using framework::SpineTensorInfo;
namespace frontend = cinn::tile_compiler;

// Owns metadata borrowed by DLTensor. Records never move after graph edges are wired.
struct BufferRecord {
    TensorLayout         layout;
    SpineDims            strides_elements;
    DLTensor             view{};
    int64_t              offset{ 0 };
    bool                 constant{ false };
    bool                 input{ false };
    bool                 prepared{ false };
    SpineGraphIOTensor * external_output{ nullptr };

    size_t Bytes() const { return static_cast<size_t>(layout.count * layout.element_bytes); }

    void Update(pir::Value value, TensorLayout next, int64_t next_offset = 0) {
        const auto next_dtype = frontend::PirTypeToDType(value.type().dyn_cast<pir::DenseTensorType>().dtype());
        SPINE_EXPECT(!prepared || (layout.shape == next.shape && view.dtype == next_dtype),
                     "Default immutable preparation metadata changed");
        layout     = std::move(next);
        offset     = next_offset;
        view.dtype = next_dtype;
        strides_elements.resize(layout.strides.size());
        std::transform(layout.strides.begin(), layout.strides.end(), strides_elements.begin(),
                       [&](int64_t stride) { return core::StrideInElements(stride, layout.element_bytes); });
        view =
            core::MakeTensor(view.data, next_dtype, layout.shape.size(), layout.shape.data(), strides_elements.data());
    }
};

// Forward owns the slices through its constant table. Index the full
// allocations, including alignment gaps, once for all executor replicas.
struct ConstantMemory {
    std::map<uintptr_t, size_t> ranges;
    size_t                      adopted_bytes{ 0 };

    void Track(const framework::OwnedSlice & slice) {
        if (!slice.Capacity()) {
            return;
        }
        const auto [it, added] = ranges.emplace(reinterpret_cast<uintptr_t>(slice.Base()), slice.Capacity());
        SPINE_EXPECT(it->second == slice.Capacity(), "Inconsistent constant block extent");
        if (added && slice.IsStandalone()) {
            adopted_bytes += slice.View().size();
        }
    }

    bool Overlaps(const void * base, size_t span) const {
        if (!span) {
            return false;
        }
        const auto address = reinterpret_cast<uintptr_t>(base);
        auto       next    = ranges.upper_bound(address);
        if (next != ranges.end() && next->first - address < span) {
            return true;
        }
        if (next == ranges.begin()) {
            return false;
        }
        const auto & previous = *std::prev(next);
        return address - previous.first < previous.second;
    }
};

using ConstantSlices = std::unordered_map<BufferRecord *, framework::OwnedSlice>;

// Group new outputs in program order. Keep each slice's true block owner
// so an adopted fold and a newly packed tensor can coexist in one program.
void AllocateConstants(const std::vector<BufferRecord *> & records,
                       ConstantSlices &                    slices,
                       size_t                              first_stagger_slot = 0) {
    constexpr size_t group_bytes = 8 * 1024 * 1024;
    constexpr size_t alignment   = SPINE_CACHE_LINE;

    struct BlockPlan {
        size_t capacity{ 0 };
        bool   has_large{ false };
    };

    struct Slot {
        BufferRecord * record;
        size_t         block;
        size_t         offset;
    };

    std::vector<BlockPlan> block_plans;
    std::vector<Slot>      slots;
    size_t                 large_index = first_stagger_slot;
    for (auto * record : records) {
        const auto bytes = record->Bytes();
        if (!bytes) {
            record->view.data = nullptr;
            slices.emplace(record, framework::OwnedSlice(nullptr, 0, 0, 0));
            continue;
        }
        const bool   is_large = bytes >= framework::kLargeConstantStaggerThreshold;
        const size_t reserve  = is_large ? framework::kConstantStaggerPeriod : 0;
        SPINE_EXPECT(bytes <= static_cast<size_t>(INT64_MAX) - alignment + 1 - 2 * reserve,
                     "Default memory size overflow");
        const size_t aligned    = (bytes + alignment - 1) / alignment * alignment;
        const size_t target_mod = is_large ? framework::ConstantStaggerTargetMod(large_index++) : 0;
        const auto   pad_for    = [&](size_t offset) -> size_t {
            return is_large ? framework::ConstantStaggerPadding(offset, target_mod) : 0;
        };
        const size_t tail_reserve = (is_large || (!block_plans.empty() && block_plans.back().has_large)) ?
                                        framework::kConstantStaggerPeriod :
                                        0;
        bool         new_block = block_plans.empty() || aligned > group_bytes || tail_reserve > group_bytes - aligned;
        if (!new_block) {
            const size_t cur     = block_plans.back().capacity;
            const size_t pad     = pad_for(cur);
            const size_t max_cur = group_bytes - aligned - tail_reserve;
            new_block            = pad > max_cur || cur > max_cur - pad;
        }
        if (new_block) {
            block_plans.push_back({});
        }
        auto &       plan   = block_plans.back();
        const size_t pad    = pad_for(plan.capacity);
        const size_t offset = plan.capacity + pad;
        plan.capacity       = offset + aligned;
        plan.has_large |= is_large;
        slots.push_back({ record, block_plans.size() - 1, offset });
    }

    struct AllocatedBlock {
        std::shared_ptr<uint8_t> storage;
        size_t                   capacity{ 0 };
        size_t                   base_shift{ 0 };
    };

    std::vector<AllocatedBlock> blocks;
    blocks.reserve(block_plans.size());
    for (const auto & plan : block_plans) {
        // Reserve one stagger period on blocks carrying large constants so the
        // logical base can be anchored to 0 mod kConstantStaggerPeriod even when
        // the allocator returns a pointer not aligned to kConstantStaggerPeriod.
        const size_t capacity = plan.capacity + (plan.has_large ? framework::kConstantStaggerPeriod : 0);
        auto *       ptr      = static_cast<uint8_t *>(spert::Alloc(capacity));
        SPINE_EXPECT(ptr, "Default memory allocation failed");
        const size_t base_shift =
            plan.has_large ? framework::ConstantStaggerPadding(reinterpret_cast<uintptr_t>(ptr), 0) : 0;
        blocks.push_back({ std::shared_ptr<uint8_t>(ptr, &spert::Free), capacity, base_shift });
    }
    for (const auto & slot : slots) {
        const auto & block     = blocks[slot.block];
        const size_t offset    = block.base_shift + slot.offset;
        slot.record->view.data = block.storage.get() + offset;
        slices.emplace(slot.record, framework::OwnedSlice(block.storage, block.capacity, offset, slot.record->Bytes()));
    }
}

void ReadRuntimeIntInput(const SpineGraphIOTensor & tensor, std::vector<int64_t> * values) {
    SPINE_EXPECT(tensor.IsPresent(), "Default runtime shape input is missing");
    const auto & info = tensor.Info();
    SPINE_EXPECT((info.dtype == core::dtype::kInt64 || info.dtype == core::dtype::kInt32) && info.shape.size() <= 1,
                 "Default runtime shape input must be a scalar or 1D INT32/INT64 tensor");
    const int64_t count = info.ElementCount();
    SPINE_EXPECT(count >= 0 && static_cast<size_t>(count) <= ::common::shape_expr::kMaxElements,
                 "Default runtime shape input exceeds supported length");
    const size_t elem_bytes = info.dtype == core::dtype::kInt64 ? sizeof(int64_t) : sizeof(int32_t);
    const size_t byte_size  = static_cast<size_t>(count) * elem_bytes;
    const void * raw        = tensor.GetBufferRaw();
    SPINE_EXPECT(count == 0 || (raw != nullptr && tensor.GetBufferRawSize() >= byte_size),
                 "Default runtime shape input has no storage or is undersized");
    values->resize(static_cast<size_t>(count));
    const auto * bytes = static_cast<const uint8_t *>(raw);
    for (int64_t i = 0; i < count; ++i) {
        if (info.dtype == core::dtype::kInt64) {
            int64_t v = 0;
            std::memcpy(&v, bytes + static_cast<size_t>(i) * sizeof(int64_t), sizeof(int64_t));
            (*values)[static_cast<size_t>(i)] = v;
        } else {
            int32_t v = 0;
            std::memcpy(&v, bytes + static_cast<size_t>(i) * sizeof(int32_t), sizeof(int32_t));
            (*values)[static_cast<size_t>(i)] = v;
        }
    }
}

}  // namespace

// The template has no init region or borrowed source bytes. Its results
// retain diagnostic properties pointing into the stripped source graph.
struct SpineDefaultGraphExecutor::CompiledPartition {
    std::unique_ptr<framework::SpineGraph> source;
    ConstantMemory                         storage;
    frontend::SpineGraphImportResult       forward;
    std::vector<size_t>                    shape_value_inputs;
    bool                                   is_static = false;
};

struct SpineDefaultGraphExecutor::Impl {
    // Declaration order keeps IR and buffer records alive through item destruction.
    frontend::SpineGraphImportResult                              imported;
    RuntimeMemoryPlan                                             runtime_memory;
    std::unordered_map<pir::Value, std::unique_ptr<BufferRecord>> buffers;
    std::vector<std::unique_ptr<OperatorItem>>                    items;
    std::vector<std::pair<pir::Value, SpineGraphIOTensor *>>      inputs;
    std::vector<std::pair<pir::Value, SpineGraphIOTensor *>>      outputs;

    struct OutputSlot {
        pir::Value           value;
        BufferRecord *       record;
        SpineGraphIOTensor * port;
    };

    struct OutputSource {
        pir::Value root;
        size_t     copy_index{ SIZE_MAX };
    };

    struct Binding {
        BufferRecord * member;
        BufferRecord * owner;
    };

    // Dynamic-only planning state; released after static partitions bind once.
    struct PlanningState {
        RuntimeMemoryPlan::Topology             topology;
        std::vector<BufferRecord *>             owners;
        std::vector<DLTensor *>                 owner_views;
        std::vector<size_t>                     workspace_items;
        std::vector<Binding>                    internal_aliases;
        std::vector<size_t>                     sizes;
        std::vector<TensorLayoutPlan::Resolved> resolved;
    };

    std::vector<OutputSlot>        output_slots;
    std::vector<OutputSource>      output_sources;
    std::vector<uint8_t>           skip_copy;
    TensorLayoutPlan               layout_plan;
    std::vector<Binding>           external_aliases;
    std::vector<BufferRecord *>    readonly_boundaries;
    std::vector<void *>            item_workspaces;
    size_t                         active_workspace_bytes{ 0 };
    std::unique_ptr<PlanningState> planning;
    int64_t                        topology_workers{ 0 };
    int64_t                        prepared_workers{ 0 };
    bool                           dispatched{ false };
    bool                           ready{ false };

    // The active plan lends its metadata and dispatches to the stable SSA records
    // and items. Inactive plans never retain physical storage or caller addresses.
    struct TensorState {
        pir::Type    type;
        TensorLayout layout;
        SpineDims    strides;
        DLDataType   dtype{};
        int64_t      offset{ 0 };
    };

    struct ShapePlan {
        std::vector<int64_t>                          signature;
        std::vector<TensorState>                      tensors;
        std::vector<pir::Attribute>                   paddings;
        std::vector<std::unique_ptr<ComputeDispatch>> dispatches;
        RuntimeMemoryPlan::Placement                  placement;
        size_t                                        workspace_bytes{ 0 };
        size_t                                        last_used{ 0 };
    };

    std::vector<std::pair<pir::Value, BufferRecord *>>    runtime_values;
    std::vector<std::pair<pir::Operation *, std::string>> padding_attrs;
    std::vector<ShapePlan>                                plans{ 1 };
    size_t                                                active{ 0 }, generation{ 0 }, cache_hits{ 0 };

    void IndexShapeState() {
        for (auto value : layout_plan.Values()) {
            auto & record = Record(value);
            if (!record.prepared) {
                runtime_values.emplace_back(value, &record);
            }
        }
        // Bound inference writes concrete pads on semantic and specialized convolutions.
        for (auto & op : *imported.program->block()) {
            if (op.HasAttribute("padding_algorithm") || op.HasAttribute("logical_paddings")) {
                padding_attrs.emplace_back(&op, "paddings");
                padding_attrs.emplace_back(&op, "pads");
            }
        }
    }

    void SaveShape(ShapePlan & plan) {
        plan.tensors.clear();
        plan.tensors.reserve(runtime_values.size());
        for (auto & [value, record] : runtime_values) {
            plan.tensors.push_back({ value.type(), std::move(record->layout), std::move(record->strides_elements),
                                     record->view.dtype, record->offset });
            record->view = {};
        }
        plan.paddings.clear();
        for (const auto & [op, key] : padding_attrs) {
            plan.paddings.push_back(op->attribute(key));
        }
    }

    void RestoreShape(ShapePlan & plan) {
        for (size_t i = 0; i < runtime_values.size(); ++i) {
            auto & [value, record] = runtime_values[i];
            auto & saved           = plan.tensors[i];
            value.set_type(saved.type);
            record->layout           = std::move(saved.layout);
            record->strides_elements = std::move(saved.strides);
            record->offset           = saved.offset;
            record->view             = core::MakeTensor(nullptr, saved.dtype, record->layout.shape.size(),
                                                        record->layout.shape.data(), record->strides_elements.data());
        }
        for (size_t i = 0; i < padding_attrs.size(); ++i) {
            const auto & [op, key] = padding_attrs[i];
            if (plan.paddings[i]) {
                op->set_attribute(key, plan.paddings[i]);
            } else {
                op->erase_attribute(key);
            }
        }
    }

    void SwapDispatches(ShapePlan & plan) {
        plan.dispatches.resize(items.size());
        for (const auto & stage : layout_plan.Stages()) {
            for (auto index : stage) {
                items[index]->SwapDispatch(plan.dispatches[index]);
            }
        }
    }

    bool SwitchPlan(const std::vector<int64_t> & key, size_t capacity, const NativeKernelOptions & options) {
        ready = false;
        if (plans.size() == 1) {
            IndexShapeState();
        }
        auto & previous = plans[active];
        SaveShape(previous);
        SwapDispatches(previous);

        auto target =
            std::find_if(plans.begin(), plans.end(), [&](const auto & plan) { return plan.signature == key; });
        const bool hit = target != plans.end();
        if (!hit && plans.size() < capacity) {
            // Until the first eviction, slot zero still contains the original binding.
            // Select under the original kernel contract without scheduling
            // that shape. BindForwardPlan will bind the requested shape once.
            RestoreShape(plans.front());
            for (const auto & stage : layout_plan.Stages()) {
                for (auto index : stage) {
                    items[index]->SelectForNewPlan(options);
                }
            }
            SaveShape(plans.front());
            active = plans.size();
            plans.emplace_back();
            return false;
        }
        if (hit) {
            RestoreShape(*target);
            ++cache_hits;
        } else {
            target = std::min_element(plans.begin(), plans.end(),
                                      [](const auto & a, const auto & b) { return a.last_used < b.last_used; });
            target->tensors.clear();
        }
        active = static_cast<size_t>(target - plans.begin());
        SwapDispatches(*target);
        return hit;
    }

    BufferRecord & Record(pir::Value value) {
        auto it = buffers.find(value);
        SPINE_EXPECT(it != buffers.end(), "Default operand has no buffer record");
        return *it->second;
    }

    BufferRecord & DefineConstant(pir::Value value) {
        const auto type = value.type().dyn_cast<pir::DenseTensorType>();
        SPINE_EXPECT(type && type.dims().size() >= 0, "Default constant requires a known rank");
        auto & record = buffers[value];
        record        = std::make_unique<BufferRecord>();
        record->Update(value,
                       TensorLayout(common::vectorize<int64_t>(type.dims()), frontend::PirTypeToDType(type.dtype())));
        record->constant = true;
        return *record;
    }

    void UpdateRecords() {
        SPINE_EXPECT(planning, "Default planning state is unavailable");
        layout_plan.Resolve(planning->resolved);
        const auto & values = layout_plan.Values();
        for (size_t i = 0; i < values.size(); ++i) {
            auto & resolved = planning->resolved[i];
            auto & record   = Record(values[i]);
            record.Update(values[i], std::move(resolved.layout), resolved.offset);
            // Clear all non-constant addresses so dispatch/redispatch never observes stale pointers.
            if (!record.prepared) {
                record.view.data = nullptr;
            }
        }
    }

    std::unique_ptr<OperatorItem> CreateItem(const pir::Operation & operation) {
        auto                    item = OperatorManager::CreateOperator(operation);
        std::vector<DLTensor *> input_views, output_views;
        std::vector<bool>       constants;
        for (uint32_t i = 0; i < operation.num_operands(); ++i) {
            const auto value = operation.operand_source(i);
            input_views.push_back(value ? &Record(value).view : nullptr);
            constants.push_back(value && Record(value).constant);
        }
        for (uint32_t i = 0; i < operation.num_results(); ++i) {
            output_views.push_back(&Record(operation.result(i)).view);
        }
        item->GetInputs()         = std::move(input_views);
        item->GetOutputs()        = std::move(output_views);
        item->GetConstantInputs() = std::move(constants);
        return item;
    }

    void MaterializeOutputAliases() {
        output_sources.resize(imported.outputs.size());
        std::unordered_set<pir::Value>       seen;
        const std::unordered_set<pir::Value> graph_inputs(imported.inputs.begin(), imported.inputs.end());
        pir::Builder builder(imported.program->module_op().ir_context(), imported.program->block());
        builder.SetInsertionPointToBlockEnd(imported.program->block());
        for (size_t i = 0; i < imported.outputs.size(); ++i) {
            auto &     output      = imported.outputs[i];
            const auto root        = pir::ExactViewRoot(output);
            output_sources[i].root = root;
            auto * producer        = root.defining_op();
            if (!seen.insert(root).second || graph_inputs.count(root) || imported.tensor_data.Find(root) ||
                (producer && producer->isa<paddle::dialect::ModuleInitOp>())) {
                output_sources[i].copy_index = imported.program->block()->size();
                output                       = builder.Build<paddle::dialect::CopyOp>(output).result(0);
            }
        }
    }

    void BindConstants(const std::vector<pir::Value> & values) {
        for (auto value : values) {
            auto &     record = DefineConstant(value);
            const auto data   = imported.tensor_data.Find(value);
            SPINE_EXPECT(data && data->size() == record.Bytes(), "Default initializer payload size mismatch");
            record.view.data = const_cast<uint8_t *>(data->data());
            record.prepared  = true;
        }
    }

    void CreateItems() {
        BindConstants(imported.tensor_data.Initializers());
        for (auto value : layout_plan.Values()) {
            if (!buffers.count(value)) {
                buffers.emplace(value, std::make_unique<BufferRecord>());
            }
        }
        for (const auto & input : inputs) {
            Record(input.first).input = true;
        }
        for (auto & op : *imported.program->block()) {
            SPINE_EXPECT(op.num_regions() == 0, "Unexpected region in Default forward: {}", op.name());
            items.push_back(CreateItem(op));
            items.back()->SetBindingsValidated();
        }
        skip_copy.resize(items.size());
    }

    void BuildRuntimeMemoryIndex() {
        planning = std::make_unique<PlanningState>();
        std::vector<RuntimeMemoryPlan::Lifetime> owner_lifetimes;
        for (const auto & group : layout_plan.Groups()) {
            auto &         root     = Record(group.root);
            const bool     borrowed = root.constant || root.input;
            BufferRecord * anchor   = &root;
            for (auto value : group.members) {
                if (Record(value).external_output) {
                    anchor = &Record(value);
                }
            }
            const bool external = borrowed || anchor->external_output != nullptr;
            auto &     bindings = external ? external_aliases : planning->internal_aliases;
            if (borrowed) {
                readonly_boundaries.push_back(&root);
            }
            for (auto value : group.members) {
                auto & member = Record(value);
                if (&member != anchor) {
                    bindings.push_back({ &member, anchor });
                }
            }
            if (!external && group.begin != SIZE_MAX) {
                planning->owners.push_back(anchor);
                planning->owner_views.push_back(&anchor->view);
                owner_lifetimes.push_back({ group.begin, group.end });
            }
        }

        item_workspaces.assign(items.size(), nullptr);
        std::vector<RuntimeMemoryPlan::Lifetime> workspace_lifetimes;
        for (const auto & stage : layout_plan.Stages()) {
            for (auto index : stage) {
                planning->workspace_items.push_back(index);
                const size_t epoch = layout_plan.OperationEpoch(index);
                workspace_lifetimes.push_back({ epoch, epoch + 1 });
            }
        }

        planning->topology = RuntimeMemoryPlan::Analyze(owner_lifetimes, workspace_lifetimes);
        planning->sizes.assign(planning->topology.SlotCount(), 0);
        planning->resolved.resize(layout_plan.ValueCount());
    }

    struct ConstantSlot {
        pir::Value            value;
        framework::OwnedSlice buffer;
    };

    // An ORT borrow cannot be passed to this interface.
    static frontend::SpineGraphImportResult CloneForward(const frontend::SpineGraphImportResult & source,
                                                         const std::vector<ConstantSlot> &        slots) {
        frontend::SpineGraphImportResult result;
        result.program            = std::make_unique<pir::Program>(source.program->module_op().ir_context());
        result.input_names        = source.input_names;
        result.output_names       = source.output_names;
        result.symbolic_dim_names = source.symbolic_dim_names;
        auto &         block      = *result.program->block();
        pir::IrMapping mapping;
        for (auto input : source.inputs) {
            auto argument = block.AddArg(input.type());
            for (const auto & [key, attr] : input.dyn_cast<pir::BlockArgument>().attributes()) {
                argument.dyn_cast<pir::BlockArgument>().set_attribute(key, attr);
            }
            result.inputs.push_back(argument);
            mapping.Add(input, argument);
        }
        for (const auto & slot : slots) {
            const auto type = slot.value.type().dyn_cast<pir::DenseTensorType>();
            const auto name = source.tensor_data.IsInitializer(slot.value) ? source.tensor_data.SourceName(slot.value) :
                                                                             std::string{};
            mapping.Add(slot.value, result.tensor_data.RegisterBuffer(block, type, slot.buffer, name));
        }
        for (auto & op : *source.program->block()) {
            if (op.isa<paddle::dialect::ModuleInitOp>()) {
                continue;
            }
            auto * copy = op.Clone(mapping, pir::CloneOptions::All());
            block.push_back(copy);
            for (uint32_t i = 0; i < op.num_results(); ++i) {
                pir::CopySourceProvenance(op.result(i), copy->result(i));
            }
        }
        for (auto value : source.outputs) {
            result.outputs.push_back(mapping.Lookup(value));
        }
        return result;
    }

    void PrepareConstants(CompiledPartition & partition, const NativeKernelOptions & options) {
        const auto & bindings = imported.constant_bindings;
        BindConstants(bindings.sources);
        std::unordered_set<pir::Value> constants(bindings.sources.begin(), bindings.sources.end());
        ConstantSlices                 slices;
        std::vector<BufferRecord *>    persistent;
        const auto                     adopt = [&](pir::Value source, BufferRecord & output) {
            const auto * buffer = imported.tensor_data.LookupBuffer(source);
            const auto * owned  = buffer ? std::get_if<framework::OwnedSlice>(buffer) : nullptr;
            if (!owned || !owned->IsStandalone() || owned->View().size() != output.Bytes() ||
                reinterpret_cast<uintptr_t>(owned->View().data()) % SPINE_CACHE_LINE != 0) {
                return false;
            }
            output.view.data = const_cast<uint8_t *>(owned->View().data());
            slices.emplace(&output, *owned);
            return true;
        };
        std::vector<pir::Value> copies;
        for (auto value : bindings.direct) {
            auto & record = Record(value);
            if (!adopt(value, record)) {
                copies.push_back(value);
                persistent.push_back(&record);
            }
        }
        std::unordered_map<pir::Value, size_t>     last_read;
        std::vector<std::unique_ptr<OperatorItem>> preparation;
        std::vector<RuntimeMemoryPlan::Allocation> temporary;
        std::unordered_map<pir::Value, size_t>     temporary_slots;
        if (bindings.init) {
            auto * body  = bindings.init->dyn_cast<paddle::dialect::ModuleInitOp>().body();
            auto & yield = body->back();
            std::unordered_map<pir::Value, pir::Value> exports;
            for (const auto & [outer, inner] : bindings.exports) {
                exports.emplace(inner, outer);
            }
            for (auto & op : *body) {
                if (&op == &yield) {
                    break;
                }
                SPINE_EXPECT(cinn::dialect::ir::HasConstantPreparationInputs(&op, constants),
                             "Impure or nonconstant preparation: {}", op.name());
                for (auto value : op.results()) {
                    DefineConstant(value);
                    constants.insert(value);
                }
                // Only a read-only, layout-preserving initialization Copy can
                // inherit the source allocation. Forward output writes stay explicit.
                if (op.isa<paddle::dialect::CopyOp>() && exports.count(op.result(0)) &&
                    op.operand_source(0).type() == op.result(0).type() &&
                    imported.tensor_data.IsInitializer(op.operand_source(0)) &&
                    adopt(op.operand_source(0), Record(op.result(0)))) {
                    continue;
                }
                const size_t step = preparation.size();
                for (auto input : op.operands_source()) {
                    if (input && imported.tensor_data.IsInitializer(input)) {
                        last_read[input] = step;
                    }
                    if (auto it = temporary_slots.find(input); it != temporary_slots.end()) {
                        temporary[it->second].end = step + 1;
                    }
                }
                for (auto value : op.results()) {
                    auto & record = Record(value);
                    if (exports.count(value)) {
                        persistent.push_back(&record);
                    } else {
                        temporary_slots.emplace(value, temporary.size());
                        temporary.push_back({ &record.view, record.Bytes(), step, step + 1 });
                    }
                }
                preparation.push_back(CreateItem(op));
            }
        }
        AllocateConstants(persistent, slices, imported.tensor_data.LargeStaggerSlotsUsed());
        for (auto value : copies) {
            auto & record = Record(value);
            if (record.Bytes()) {
                std::memcpy(record.view.data, imported.tensor_data.Find(value)->data(), record.Bytes());
            }
        }
        RuntimeMemoryPlan scratch;
        scratch.Plan(temporary);
        for (size_t i = 0; i < preparation.size(); ++i) {
            auto & item = preparation[i];
            item->Prerun(options);
            const auto inputs_used = item->Operation().operands_source();
            item.reset();
            for (auto value : inputs_used) {
                auto it = last_read.find(value);
                if (it != last_read.end() && it->second == i) {
                    imported.tensor_data.ReleasePayload(value);
                    Record(value).view.data = nullptr;
                    last_read.erase(it);
                }
            }
        }
        std::vector<ConstantSlot> slots;
        const auto                publish = [&](pir::Value value, pir::Value source) {
            const auto & slice = slices.at(&Record(source));
            partition.storage.Track(slice);
            slots.push_back({ value, slice });
        };
        for (auto value : bindings.direct) {
            publish(value, value);
        }
        for (const auto & [value, source] : bindings.exports) {
            publish(value, source);
        }
        partition.forward = CloneForward(imported, slots);
    }

    void ApplyUnifiedMemory(bool build, bool is_static) {
        SPINE_EXPECT(planning, "Default planning state is unavailable");
        auto &       plan        = plans[active];
        const size_t owner_count = planning->owners.size();
        for (size_t i = 0; i < owner_count; ++i) {
            planning->sizes[i] = static_cast<size_t>(planning->owners[i]->layout.span);
        }
        for (size_t i = 0; i < planning->workspace_items.size(); ++i) {
            planning->sizes[owner_count + i] = items[planning->workspace_items[i]]->WorkspaceBytes();
        }
        if (build) {
            plan.placement = RuntimeMemoryPlan::BuildFromTopology(planning->topology, planning->sizes, { is_static });
        } else {
            SPINE_EXPECT(plan.placement.Bytes() <= runtime_memory.Capacity(),
                         "Default cached arena exceeds retained high-water capacity");
        }
        std::fill(item_workspaces.begin(), item_workspaces.end(), nullptr);
        const auto policy =
            is_static ? RuntimeMemoryPlan::GrowthPolicy::kExact : RuntimeMemoryPlan::GrowthPolicy::kGeometric;
        runtime_memory.ApplyFromTopology(planning->topology, planning->owner_views, planning->sizes, plan.placement,
                                         policy);
        auto * arena = static_cast<uint8_t *>(runtime_memory.Data());
        for (size_t i = 0; i < planning->workspace_items.size(); ++i) {
            const size_t slot                             = owner_count + i;
            const size_t bytes                            = plan.placement.SlotBytes(slot);
            item_workspaces[planning->workspace_items[i]] = bytes ? (arena + plan.placement.Offset(slot)) : nullptr;
        }
        BindAliases(planning->internal_aliases);
        for (const auto & binding : planning->internal_aliases) {
            binding.member->layout.ValidateBase(binding.member->view.data);
        }
    }

    static void BindAliases(const std::vector<Binding> & bindings) {
        for (const auto & binding : bindings) {
            binding.member->view.data = binding.member->layout.span == 0 ?
                                            nullptr :
                                            static_cast<uint8_t *>(binding.owner->view.data) + binding.member->offset;
        }
    }
};

SpineDefaultGraphExecutor::SpineDefaultGraphExecutor(std::unique_ptr<framework::SpineGraph>  graph,
                                                     const framework::SpineExecutorOptions & options,
                                                     const SpineDefaultExecutorOptions &     compile_options) :
    framework::SpineGraphExecutor(std::move(graph), options),
    compile_options_(compile_options) {
#ifndef SPACEMIT_HAS_TRITON
    SPINE_EXPECT(!compile_options_.use_triton, "SPACEMIT_EP_USE_TRITON requires a build with SPACEMIT_TRITON_AOT_DIR");
#else
    if (compile_options_.use_triton) {
        ValidateTritonOperatorPlans();
    }
#endif
    SPINE_EXPECT(compile_options_.shape_bucket_size > 0, "Default shape bucket size must be positive");
}

SpineDefaultGraphExecutor::~SpineDefaultGraphExecutor() = default;

NativeKernelOptions SpineDefaultGraphExecutor::KernelOptions() const {
    NativeKernelOptions options;
    options.arch             = GetCoreInfoU64();
    options.vector_bits      = spert::backend_info(GetBackendHandle()).vlen * 8;
    options.workers          = GetThreadNum();
    options.shared_mem_bytes = GetSharedMemSize();
#ifdef SPACEMIT_HAS_TRITON
    options.use_triton = compile_options_.use_triton && options.vector_bits == 1024 &&
                         SpineArchInfoDef{ options.arch }.fields.core_arch_id == SpineCoreArchID::CoreArchA100;
#endif
    return options;
}

void SpineDefaultGraphExecutor::Compile() {
    SPINE_EXPECT(!partition_, "Default partition was already compiled");
    auto partition = std::make_shared<CompiledPartition>();
    {
        Impl compiler;
        compiler.imported = frontend::SpineGraphImporter::Import(*subgraph_);
        frontend::FrontendOptimizer::Optimize(
            compiler.imported, cinn::common::MakeSpacemiTTarget(GetBackendHandle(), cinn::common::Target::OS::Linux),
            compile_options_.disable_float16_epilogue, compile_options_.dense_accuracy_level);
        compiler.PrepareConstants(*partition, KernelOptions());
    }
    const auto &                           forward = partition->forward;
    std::unordered_map<pir::Value, size_t> input_index;
    bool                                   fixed = true;
    for (size_t i = 0; i < forward.inputs.size(); ++i) {
        input_index.emplace(forward.inputs[i], i);
        fixed &= !subgraph_->GetSpineTensor(forward.input_names.at(i))->IsDynamic();
    }
    std::unordered_set<size_t> shape_input_indices;
    for (auto & op : *forward.program->block()) {
        if (op.name() != "pd_op.reshape" || op.HasAttribute("shape") || op.num_operands() != 2 ||
            !op.operand_source(1)) {
            continue;
        }
        std::vector<pir::Value>        stack{ op.operand_source(1) };
        std::unordered_set<pir::Value> visited;
        while (!stack.empty()) {
            const auto value = stack.back();
            stack.pop_back();
            if (!value || !visited.insert(value).second) {
                continue;
            }
            if (const auto it = input_index.find(value); it != input_index.end()) {
                shape_input_indices.insert(it->second);
                continue;
            }
            auto * prod = value.defining_op();
            if (!prod || prod->name() == "pd_op.shape64") {
                continue;
            }
            for (auto operand : prod->operands_source()) {
                if (operand) {
                    stack.push_back(operand);
                }
            }
        }
    }
    partition->shape_value_inputs.assign(shape_input_indices.begin(), shape_input_indices.end());
    std::sort(partition->shape_value_inputs.begin(), partition->shape_value_inputs.end());
    partition->is_static = fixed && partition->shape_value_inputs.empty();

    partition_ = partition;
    try {
        Instantiate();
        MaybeDumpSubgraph();
        auto runtime_graph = std::make_unique<framework::SpineGraph>(*subgraph_);
        subgraph_->ReleaseCompileTimeInitializerData();
        runtime_graph->ReleaseCompileTimeInitializerData();
        partition->source = std::move(subgraph_);
        subgraph_         = std::move(runtime_graph);
    } catch (...) {
        ResetCompiledState();
        partition_.reset();
        throw;
    }
}

std::unique_ptr<SpineDefaultGraphExecutor> SpineDefaultGraphExecutor::CreateReplica(
    const std::string &                     name,
    const framework::SpineExecutorOptions & options) const {
    SPINE_EXPECT(partition_, "Cannot replicate an uncompiled Default partition");
    auto graph = std::make_unique<framework::SpineGraph>(*partition_->source);
    graph->SetName(name);
    auto executor = std::make_unique<SpineDefaultGraphExecutor>(std::move(graph), options, compile_options_);
    executor->SetOrderedInputs(ordered_inputs_);
    executor->SetOrderedOutputs(ordered_outputs_);
    executor->partition_ = partition_;
    executor->Instantiate();
    return executor;
}

void SpineDefaultGraphExecutor::Instantiate() {
    const auto &                    forward = partition_->forward;
    std::vector<Impl::ConstantSlot> slots;
    for (auto value : forward.tensor_data.Initializers()) {
        const auto * buffer = forward.tensor_data.LookupBuffer(value);
        SPINE_EXPECT(buffer && std::holds_alternative<framework::OwnedSlice>(*buffer), "Missing persistent constant");
        slots.push_back({ value, std::get<framework::OwnedSlice>(*buffer) });
    }
    auto next      = std::make_unique<Impl>();
    next->imported = Impl::CloneForward(forward, slots);
    next->MaterializeOutputAliases();
    next->topology_workers = GetThreadNum();
    SPINE_EXPECT(next->topology_workers > 0 && next->topology_workers <= static_cast<int64_t>(UINT32_MAX),
                 "Default worker count out of range");
    next->layout_plan.Analyze(next->imported, /*parallel_stages=*/next->topology_workers > 1);
    for (size_t i = 0; i < next->imported.inputs.size(); ++i) {
        next->inputs.emplace_back(next->imported.inputs[i], &Input(next->imported.input_names.at(i)));
    }
    next->CreateItems();
    next->output_slots.reserve(next->imported.outputs.size());
    for (size_t i = 0; i < next->imported.outputs.size(); ++i) {
        const auto value  = next->imported.outputs[i];
        auto &     record = next->Record(value);
        auto &     port   = Output(next->imported.output_names.at(i));
        SPINE_EXPECT(!record.constant && !record.input && !record.external_output,
                     "Default output must have a distinct materialized SSA value");
        record.external_output = &port;
        next->output_slots.push_back({ value, &record, &port });
    }
    next->BuildRuntimeMemoryIndex();
    impl_ = std::move(next);
    if (partition_->is_static) {
        PrepareShape({}, true);
        // Static partitions never replan; release topology, planning buffers, and cached placements.
        impl_->planning.reset();
        impl_->plans.clear();
    }
}

void SpineDefaultGraphExecutor::PrepareForRun() {
    SPINE_EXPECT(partition_, "Default partition must be compiled before binding inputs");
    if (partition_->is_static) {
        for (const auto & binding : impl_->inputs) {
            const auto & record = impl_->Record(binding.first);
            SPINE_EXPECT(binding.second->IsPresent() && binding.second->Info().shape == record.layout.shape &&
                             binding.second->Info().dtype == record.view.dtype,
                         "Default input differs from the compiled static shape");
        }
        return;
    }

    // Non-destructive input validation before mutating plans or growing the arena.
    // Rejecting a borrowed-arena input keeps the old arena intact so retrying without
    // rebinding still fails cleanly instead of reading freed memory.
    if (!impl_) {
        Instantiate();
    }
    const bool had_active_plan = impl_->dispatched;
    impl_->ready               = false;
    SPINE_EXPECT(GetThreadNum() == impl_->topology_workers, "Default worker count changed after instantiation");
    for (const auto & binding : impl_->inputs) {
        const auto * port = binding.second;
        SPINE_EXPECT(port->IsPresent(), "Default runtime input missing");
        const size_t bytes = static_cast<size_t>(port->Info().GetMemSize());
        if (bytes > 0) {
            const void * data = port->GetBufferRaw();
            SPINE_EXPECT(data && port->GetBufferRawSize() >= bytes, "Default input is unbound or undersized");
            SPINE_EXPECT(!impl_->runtime_memory.Overlaps(data, bytes) && !partition_->storage.Overlaps(data, bytes),
                         "Default input overlaps executor-owned storage");
        }
    }
    auto                   key = InputSignature();
    // Capture only the value-dependent shape ports. Shape inference must use
    // the same bytes that determined this invocation's signature.
    std::vector<SpineDims> snapshot(partition_->shape_value_inputs.size());
    for (size_t i = 0; i < snapshot.size(); ++i) {
        auto & values = snapshot[i];
        ReadRuntimeIntInput(*impl_->inputs[partition_->shape_value_inputs[i]].second, &values);
        key.push_back(static_cast<int64_t>(values.size()));
        key.insert(key.end(), values.begin(), values.end());
    }
    if (had_active_plan && key == impl_->plans[impl_->active].signature) {
        impl_->ready = true;
        return;
    }

    try {
        if (had_active_plan && compile_options_.shape_bucket_size > 1 &&
            impl_->SwitchPlan(key, compile_options_.shape_bucket_size, KernelOptions())) {
            RefreshOutputs();
            impl_->ApplyUnifiedMemory(/*build=*/false, /*is_static=*/false);
            impl_->active_workspace_bytes = impl_->plans[impl_->active].workspace_bytes;
            impl_->ready                  = true;
        } else {
            PrepareShape(snapshot, false);
        }
        auto & plan    = impl_->plans[impl_->active];
        plan.signature = std::move(key);
        plan.last_used = ++impl_->generation;
    } catch (const std::exception & error) {
        ResetCompiledState();
        SPINE_THROW_EX("Default shape preparation failed for graph {}: {}", GetGraphName(), error.what());
    } catch (...) {
        ResetCompiledState();
        throw;
    }
}

void SpineDefaultGraphExecutor::ResetCompiledState() {
    // A failed shape pass may have mutated types and pads. Rebuild only
    // this replica from the frozen forward template on the next request.
    impl_.reset();
    for (const auto & name : GetOrderedOutputs()) {
        Output(name).Clear();
    }
}

void SpineDefaultGraphExecutor::PrepareShape(const std::vector<core::SpineDims> & snapshot, bool use_declared_shapes) {
    SPINE_EXPECT(impl_, "Default is not compiled");
    impl_->ready   = false;
    auto * context = impl_->imported.program->module_op().ir_context();
    for (size_t i = 0; i < impl_->inputs.size(); ++i) {
        const auto & binding = impl_->inputs[i];
        const auto * port    = subgraph_->GetSpineTensor(impl_->imported.input_names[i]);
        const auto   info  = use_declared_shapes ? SpineTensorInfo(port->Type(), port->Dim()) : binding.second->Info();
        auto         value = binding.first;
        const auto   elem_type = frontend::DTypeToPirType(info.dtype, context);
        value.set_type(pir::DenseTensorType::get(context, elem_type, common::make_ddim(info.shape)));
    }
    {
        auto runtime = impl_->imported.tensor_data.ScopeRuntimeData();
        for (size_t i = 0; i < snapshot.size(); ++i) {
            runtime.BindInt64(impl_->inputs[partition_->shape_value_inputs[i]].first, snapshot[i]);
        }
        frontend::RunPassesInferShape(impl_->imported, frontend::ShapePhase::kBound, &runtime);
    }
    impl_->UpdateRecords();
    RefreshOutputs();
    BindForwardPlan();
}

void SpineDefaultGraphExecutor::RefreshOutputs() {
    impl_->outputs.clear();
    for (const auto & slot : impl_->output_slots) {
        auto & record = *slot.record;
        slot.port->Reset(SpineTensorInfo(record.view.dtype, record.layout.shape));
        record.view.data = nullptr;
        impl_->outputs.emplace_back(slot.value, slot.port);
    }
}

void SpineDefaultGraphExecutor::BindForwardPlan() {
    impl_->ready       = false;
    const auto options = KernelOptions();
    SPINE_EXPECT(options.workers == impl_->topology_workers, "Default worker count changed after instantiation");
    const bool       first       = !impl_->dispatched;
    constexpr size_t max_aligned = static_cast<size_t>(INT64_MAX) - (SPINE_CACHE_LINE - 1);
    size_t           ws_peak     = 0;
    for (const auto & stage : impl_->layout_plan.Stages()) {
        size_t stage_bytes = 0;
        for (auto index : stage) {
            auto & item = impl_->items[index];
            if (first) {
                item->KernelDispatch(options);
            } else {
                item->KernelReDispatch(options);
            }
            const auto bytes   = item->WorkspaceBytes();
            const auto aligned = utils::ceil_align<size_t>(bytes, SPINE_CACHE_LINE);
            if (options.workers > 1) {
                SPINE_EXPECT(bytes <= max_aligned && aligned <= max_aligned - stage_bytes,
                             "Default stage workspace size overflow");
                stage_bytes += aligned;
            } else {
                SPINE_EXPECT(bytes <= max_aligned, "Default workspace size overflow");
                ws_peak = std::max(ws_peak, aligned);
            }
        }
        if (options.workers > 1) {
            ws_peak = std::max(ws_peak, stage_bytes);
        }
    }
    impl_->ApplyUnifiedMemory(/*build=*/true, partition_->is_static);
    impl_->plans[impl_->active].workspace_bytes = ws_peak;
    impl_->active_workspace_bytes               = ws_peak;
    impl_->prepared_workers                     = options.workers;
    impl_->dispatched                           = true;
    impl_->ready                                = true;
}

void SpineDefaultGraphExecutor::BindRuntimeBuffers(uint32_t num_threads) {
    SPINE_EXPECT(impl_ && impl_->ready, "Default preparation did not complete");
    SPINE_EXPECT(impl_->prepared_workers == static_cast<int64_t>(num_threads) &&
                     impl_->topology_workers == static_cast<int64_t>(num_threads),
                 "Default worker count changed without redispatch");
    for (const auto & binding : impl_->inputs) {
        auto &       record = impl_->Record(binding.first);
        const auto & info   = binding.second->Info();
        SPINE_EXPECT(info.shape == record.layout.shape && info.dtype == record.view.dtype,
                     "Default input metadata changed without redispatch");
        auto * data = binding.second->GetBufferRaw();
        SPINE_EXPECT(record.Bytes() == 0 || (data && binding.second->GetBufferRawSize() >= record.Bytes()),
                     "Default input is unbound or undersized");
        record.layout.ValidateBase(data);
        SPINE_EXPECT(!impl_->runtime_memory.Overlaps(data, record.layout.span) &&
                         !partition_->storage.Overlaps(data, record.layout.span),
                     "Default input overlaps executor-owned storage");
        record.view.data = data;
    }
    for (const auto & binding : impl_->outputs) {
        auto & record = impl_->Record(binding.first);
        SPINE_EXPECT(record.Bytes() == 0 ||
                         (binding.second->GetBufferRaw() && binding.second->GetBufferRawSize() >= record.Bytes()),
                     "Default output is unbound or undersized");
        SPINE_EXPECT(record.external_output == binding.second,
                     "Default output must have a distinct materialized SSA value");
        const auto & info = binding.second->Info();
        SPINE_EXPECT(info.shape == record.layout.shape && info.dtype == record.view.dtype,
                     "Default output metadata changed without redispatch");
        auto * data = binding.second->GetBufferRaw();
        record.layout.ValidateBase(data);
        SPINE_EXPECT(!impl_->runtime_memory.Overlaps(data, record.layout.span) &&
                         !partition_->storage.Overlaps(data, record.layout.span),
                     "Default output overlaps executor-owned storage");
        record.view.data = data;
    }
    // Preserve exact aliases of the same original output value. Explicit copy
    // results have distinct SSA identities, so overlap checks use provenance.
    for (size_t i = 0; i < impl_->outputs.size(); ++i) {
        const auto & binding     = impl_->outputs[i];
        const auto & record      = impl_->Record(binding.first);
        const auto & source      = impl_->output_sources[i];
        const void * destination = binding.second->GetBufferRaw();
        if (source.copy_index != SIZE_MAX) {
            impl_->skip_copy[source.copy_index] = false;
        }
        for (size_t j = 0; j < i; ++j) {
            const auto & other             = impl_->outputs[j];
            const void * other_destination = other.second->GetBufferRaw();
            if (source.root == impl_->output_sources[j].root && destination == other_destination &&
                record.layout.SameMapping(impl_->Record(other.first).layout, record.view.dtype)) {
                // Repeated exports have explicit terminal copies. Only one
                // writer may publish to a shared destination on this run.
                SPINE_EXPECT(source.copy_index != SIZE_MAX, "Missing duplicate output copy");
                impl_->skip_copy[source.copy_index] = true;
                continue;
            }
            SPINE_EXPECT(!LayoutsOverlap(destination, record.layout.span, other_destination,
                                         impl_->Record(other.first).layout.span),
                         "Default output destinations overlap");
        }
        for (const auto * other : impl_->readonly_boundaries) {
            if (destination == other->view.data && &impl_->Record(source.root) == other &&
                record.layout.SameMapping(other->layout, record.view.dtype)) {
                continue;
            }
            SPINE_EXPECT(!LayoutsOverlap(destination, record.layout.span, other->view.data, other->layout.span),
                         "Default output overlaps another live boundary or constant");
        }
    }
    Impl::BindAliases(impl_->external_aliases);
}

absl::Status SpineDefaultGraphExecutor::Predict() {
    SPINE_EXPECT(impl_ && impl_->ready, "Default is not ready");
    const auto workers = static_cast<uint32_t>(GetThreadNum());
    BindRuntimeBuffers(workers);
    const auto &  stages     = impl_->layout_plan.Stages();
    const auto &  workspaces = impl_->item_workspaces;
    spert::Stream stream(GetBackendHandle(), workers);
    const auto    start =
        options_.profile ? options_.profile->StartPoint(options_.profile_thread_offset) : core::GetTimeNow();
    std::atomic<size_t> failed_stage{ SIZE_MAX };
    std::mutex          error_mutex;
    std::exception_ptr  first_error;
    auto                future = stream.launch(spert::Grid(workers), [&](spert::Context * context) {
        const auto worker = static_cast<int64_t>(context->program_id(0));
        for (size_t i = 0; i < stages.size(); ++i) {
            for (auto index : stages[i]) {
                if (impl_->skip_copy[index]) {
                    continue;
                }
                const auto & item = impl_->items[index];
                try {
                    const auto lane = options_.profile_thread_offset + worker;
                    const auto begin = options_.profile ? options_.profile->StartPoint(lane) : core::GetTimeNow();
                    item->Predict(worker, workers, context, workspaces[index]);
                    if (options_.profile) {
                        options_.profile->EndPoint(core::SpineEventCategory::NODE_EVENT, item->Name(), begin, {}, lane);
                    }
                } catch (...) {
                    // Other independent items may have internal collectives.
                    // All workers must still enter them in the same order.
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!first_error) {
                        first_error = std::current_exception();
                        failed_stage.store(i, std::memory_order_release);
                    }
                }
            }
            if (i + 1 == stages.size()) {
                break;  // The launch future joins the final stage.
            }
            if (workers > 1 && context->sync() != spert::Status::Ok) {
                failed_stage.store(i, std::memory_order_release);
                break;
            }
            // A faster worker may already have failed in the next stage.
            if (failed_stage.load(std::memory_order_acquire) == i) {
                break;
            }
        }
    });
    SPINE_EXPECT(future.valid() && future.sync() == spert::Status::Ok, "Default launch failed");
    if (first_error) {
        std::rethrow_exception(first_error);
    }
    SPINE_EXPECT(failed_stage.load(std::memory_order_acquire) == SIZE_MAX, "Default stage synchronization failed");
    if (options_.profile) {
        // One entry per logical item, in execution order, only after all workers have succeeded.
        std::string dispatches;
        for (const auto & stage : stages) {
            for (auto index : stage) {
                if (impl_->skip_copy[index]) {
                    continue;
                }
                if (!dispatches.empty()) {
                    dispatches += ',';
                }
                dispatches += impl_->items[index]->DispatchName();
            }
        }
        options_.profile->EndPoint(core::SpineEventCategory::SESSION_EVENT, GetGraphName(), start,
                                   {
                                       { "dispatches", dispatches                     },
                                       { "workers",    std::to_string(GetThreadNum()) }
        },
                                   options_.profile_thread_offset);
    }
    return absl::OkStatus();
}

std::string SpineDefaultGraphExecutor::DumpProgram() const {
    std::ostringstream out;
    if (impl_ && impl_->imported.program) {
        impl_->imported.program->Print(out);
    }
    return out.str();
}

const OperatorItem & SpineDefaultGraphExecutor::OperatorAt(size_t index) const {
    SPINE_EXPECT(impl_, "Default is not compiled");
    return *impl_->items.at(index);
}

size_t SpineDefaultGraphExecutor::OperatorCount() const {
    return impl_ ? impl_->items.size() : 0;
}

const std::vector<std::vector<size_t>> & SpineDefaultGraphExecutor::ExecutionStages() const {
    SPINE_EXPECT(impl_, "Default is not compiled");
    return impl_->layout_plan.Stages();
}

size_t SpineDefaultGraphExecutor::PreparedConstantCount() const {
    return partition_ ? partition_->forward.tensor_data.Initializers().size() : 0;
}

const void * SpineDefaultGraphExecutor::PreparedConstantData(size_t index) const {
    SPINE_EXPECT(partition_, "Default is not compiled");
    const auto & data = partition_->forward.tensor_data;
    return data.Find(data.Initializers().at(index)).value().data();
}

size_t SpineDefaultGraphExecutor::AdoptedConstantBytes() const {
    return partition_ ? partition_->storage.adopted_bytes : 0;
}

size_t SpineDefaultGraphExecutor::TemporaryBytes() const {
    return impl_ && impl_->ready ? impl_->runtime_memory.Bytes() : 0;
}

size_t SpineDefaultGraphExecutor::ArenaCapacityBytes() const {
    return impl_ ? impl_->runtime_memory.Capacity() : 0;
}

size_t SpineDefaultGraphExecutor::WorkspaceBytes() const {
    return impl_ && impl_->ready ? impl_->active_workspace_bytes : 0;
}

size_t SpineDefaultGraphExecutor::ShapeCacheHits() const {
    return impl_ ? impl_->cache_hits : 0;
}

}  // namespace spacemit::operator_impl
