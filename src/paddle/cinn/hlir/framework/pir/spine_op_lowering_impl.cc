// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Self-contained SPMD op lowerer for the Spine tile-compiler path. See the
// header for the rationale; the schedule differs from upstream
// `OpLowererImpl` by keeping the channel axis untiled.

#include "paddle/cinn/hlir/framework/pir/spine_op_lowering_impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "paddle/cinn/ast_gen_ius/tensor_group.h"
#include "paddle/cinn/common/dim_expr_converter.h"
#include "paddle/cinn/hlir/framework/pir/op_lowering_util.h"
#include "paddle/cinn/hlir/framework/pir/trivial_op_impl.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spine_group_window_plan.h"
#include "paddle/cinn/hlir/framework/spine_group_execution_plan.h"
#include "paddle/cinn/hlir/framework/spine_tile_geometry.h"
#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/framework/spine_loop_schedule_analysis.h"
#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/hlir/spe/tile_access_lowering.h"
#include "paddle/cinn/ir/dim.h"
#include "paddle/cinn/ir/ir_analyzer/ir_analyzer.h"
#include "paddle/cinn/ir/utils/stmt_converter.h"
#include "paddle/cinn/lang/lower.h"
#include "paddle/cinn/lang/placeholder.h"
#include "paddle/cinn/operator_fusion/fusion_interface.h"
#include "paddle/cinn/optim/ir_simplify.h"
#include "paddle/cinn/optim/optimize.h"
#include "paddle/cinn/optim/schedule_block_dce.h"
#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/pir/include/core/builtin_type.h"

namespace cinn::hlir::framework::pir {

using cinn::common::Type;
using framework::OpPatternKind;
using framework::StrategyFunction;

namespace details {

static NodeAttr CollectAttrs(const ::pir::Operation & op) {
    NodeAttr node_attrs;
    auto     attrs        = CompatibleInfo::ConvertAttributes(op);
    node_attrs.node_name  = CompatibleInfo::OpName(op);
    node_attrs.attr_store = std::move(attrs);
    return node_attrs;
}

static std::optional<std::vector<ir::Expr>> GetTensorValueFromShapeOrData(
    const symbol::ShapeOrDataDimExprs & shape_or_data) {
    if (!shape_or_data.data()) {
        return std::nullopt;
    }
    std::vector<ir::Expr> result;
    result.reserve(shape_or_data.data()->size());
    for (const auto & data : *shape_or_data.data()) {
        result.push_back(common::DimExprConverter().ConvertToIrExpr(data));
    }
    return result;
}

}  // namespace details

namespace {

spe::TileStorageView BindCopyDestination(const SpineBufferView & destination,
                                         const SpineCopyAction & copy,
                                         const TensorRegion & domain) {
    std::vector<ir::Expr> origin(domain.axes.size(), ir::Expr(int64_t(0)));
    for (size_t axis = 0; axis < copy.destination_start.size(); ++axis)
        origin[axis] = ir::Expr(-copy.destination_start[axis]);
    return spe::BindTileStorageView(destination.tensor, spe::Residency::kDdr, domain, origin, domain);
}

std::string NormalizedTensorName(const std::string & name) {
    return !name.empty() && name.front() == '_' ? name.substr(1) : name;
}


static std::unordered_set<std::string> CollectStoreBufferNames(const std::vector<ir::Expr> & func_bodies) {
    std::unordered_set<std::string> buffer_names;
    for (const ir::Expr & body : func_bodies) {
        // Scalar writes: every Store's tensor buffer is a written buffer.
        const auto stores = ir::ir_utils::CollectIRNodesWithoutTensor(
            body, [](const ir::Expr * x) { return x->As<ir::Store>() != nullptr; }, /*uniq_target=*/true);
        for (const ir::Expr & store : stores) {
            const ir::_Tensor_ * tensor = store.As<ir::Store>()->tensor.as_tensor();
            if (tensor != nullptr && tensor->buffer.defined()) {
                buffer_names.insert(tensor->buffer->name);
            }
        }
        // Kernel writes: a spe.kernel ir::Call writes its write_args buffers.
        const auto calls = ir::ir_utils::CollectIRNodesWithoutTensor(
            body,
            [](const ir::Expr * x) {
                const auto * call = x->As<ir::Call>();
                return call != nullptr && call->attrs.count("spe.kernel") != 0;
            },
            /*uniq_target=*/true);
        for (const ir::Expr & call_expr : calls) {
            for (const ir::Expr & write : call_expr.As<ir::Call>()->write_args) {
                const ir::_Tensor_ * tensor = write.as_tensor();
                if (tensor != nullptr && tensor->buffer.defined()) {
                    buffer_names.insert(tensor->buffer->name);
                }
            }
        }
    }
    return buffer_names;
}

struct DeviceArguments {
    std::vector<ir::Tensor> tensors, outputs;
    std::vector<ir::Argument> args;
    std::vector<std::string> input_names, output_names;
};

DeviceArguments PrepareDeviceArguments(const OpLoweringGroupPtr & group,
    const std::unordered_map<::pir::Value, ir::Tensor> & tensor_map,
    const std::vector<ir::Tensor> & inputs, const std::vector<ir::Expr> & bodies,
    const SpineBufferizationResult & buffers) {
    DeviceArguments result;
    result.tensors = inputs;
    const auto writes = CollectStoreBufferNames(bodies);
    std::unordered_set<std::string> names;
    for (const auto & tensor : inputs) {
        const bool is_written = writes.count(tensor->buffer->name) != 0;
        result.input_names.push_back(tensor->name);
        result.args.emplace_back(tensor->buffer, is_written ?
                                    ir::Argument::IO::kOutput : ir::Argument::IO::kInput);
        names.insert(tensor->buffer->name);
        if (is_written) {
            result.outputs.push_back(tensor);
            result.output_names.push_back(tensor->name);
        }
    }
    for (auto value : group->output_values()) {
        const auto found = tensor_map.find(value);
        if (found == tensor_map.end()) continue;
        // An active group whose logical output was replaced by WriteSegments
        // already has its physical destination leaves registered above as
        // outputs. Omit its dead unmaterialized logical view so it never
        // leaks into spine_region; empty view groups keep their placeholder
        // output for LoweredFunc::Make and are pruned by RegionLoweredFuncComposer.
        if (!writes.empty() && buffers.Contains(value) &&
            buffers.Buffer(buffers.View(buffers.ViewId(value)).buffer_id).owner == SpineBufferOwner::kUnmaterialized) {
            continue;
        }
        const auto tensor = found->second;
        if (names.insert(tensor->buffer->name).second) {
            result.outputs.push_back(tensor);
            result.tensors.push_back(tensor);
            result.output_names.push_back(tensor->name);
            result.args.emplace_back(tensor->buffer, ir::Argument::IO::kOutput);
        } else {
            for (auto & arg : result.args) if (arg.name() == tensor->buffer->name) arg.io = ir::Argument::IO::kOutput;
            if (std::none_of(result.outputs.begin(), result.outputs.end(),
                             [&](const ir::Tensor & out) { return out->buffer->name == tensor->buffer->name; })) {
                result.outputs.push_back(tensor);
                result.output_names.push_back(tensor->name);
            }
        }
    }
    return result;
}

ir::LoweredFunc BuildSpineDeviceFunc(const std::string & name, ir::Expr body,
                                    const std::vector<std::string> & output_names,
                                    const std::vector<ir::Tensor> & tensors,
                                    const std::vector<ir::Argument> & args,
                                    const common::Target & target) {
    optim::EliminateDeadScheduleBlock(&body, output_names);
    auto temp_buffers = lang::GetTempBuffers(tensors, body);
    auto func = ir::_LoweredFunc_::Make(name, args, body, temp_buffers);
    func = optim::Optimize(func, target, false);
    auto pre_load = lang::GetPreLoadTempBufferAfterVectorize(func->body);
    func->temp_bufs.insert(func->temp_bufs.end(), pre_load.begin(), pre_load.end());
    return func;
}



}  // namespace

void SpineOpLowererImpl::SetParallelTileSizes(const std::vector<int64_t> & parallel_tile_sizes) {
    parallel_tile_sizes_ = parallel_tile_sizes;
}

void SpineOpLowererImpl::SetOutputFullValues(const std::unordered_map<::pir::Value, ::pir::Value> & output_full_values,
                                             ::pir::Value                                          primary_output) {
    output_full_values_ = output_full_values;
    primary_output_ = primary_output;
}

void SpineOpLowererImpl::SetNumThreads(uint32_t num_threads) {
    PADDLE_ENFORCE_GT(num_threads, 0U, ::common::errors::InvalidArgument("num_threads must be positive"));
    num_threads_ = num_threads;
}

void SpineOpLowererImpl::SetParallelLoopSize(int64_t parallel_loop_size) {
    PADDLE_ENFORCE_GT(parallel_loop_size, 0,
                      ::common::errors::InvalidArgument("parallel_loop_size must be positive"));
    parallel_loop_size_ = parallel_loop_size;
}

void SpineOpLowererImpl::SetScheduleBudget(std::size_t schedule_budget) {
    const auto capacity = static_cast<std::size_t>(spert::backend_info(target_.backend_handle()).shared_mem_size);
    PADDLE_ENFORCE_LE(schedule_budget, capacity,
                      ::common::errors::InvalidArgument("schedule budget exceeds target capacity"));
    schedule_budget_ = schedule_budget;
}

void SpineOpLowererImpl::SetOperationScheduleBudgets(
    std::unordered_map<const ::pir::Operation *, int64_t> budgets) {
    const auto capacity = spert::backend_info(target_.backend_handle()).shared_mem_size;
    for (const auto & [op, budget] : budgets) {
        PADDLE_ENFORCE_NOT_NULL(op,
                                ::common::errors::InvalidArgument("operation schedule budget has no operation"));
        PADDLE_ENFORCE_GE(budget, 0,
                          ::common::errors::InvalidArgument("operation schedule budget must be nonnegative"));
        PADDLE_ENFORCE_LE(budget, capacity,
                          ::common::errors::InvalidArgument("operation schedule budget exceeds target capacity"));
    }
    operation_schedule_budgets_ = std::move(budgets);
}

void SpineOpLowererImpl::SetPrepareCapacity(std::size_t prepare_capacity) {
    prepare_capacity_ = prepare_capacity;
}

bool SpineOpLowererImpl::IsZeroCopyViewOp(const std::string & op_name) {
    return op_name == "pd_op.flatten" || op_name == "pd_op.reshape" || op_name == "pd_op.squeeze" ||
           op_name == "pd_op.unsqueeze";
}

bool SpineOpLowererImpl::LowersToEmptyBody(const std::string & op_name) {
    return IsZeroCopyViewOp(op_name) || op_name == "pd_op.split" || op_name == "pd_op.concat" ||
           op_name == "pd_op.slice";
}

bool SpineOpLowererImpl::AllowsEmptyBody(const ::pir::Operation & op) const {
    return LowersToEmptyBody(op.name()) && !buffers_.IsGroupLocalConcat(op);
}

bool SpineOpLowererImpl::LoweredBodyIsEmpty(const ir::LoweredFunc & function) {
    return !AnalyzeSpineGroupEffects(function).has_work;
}

BucketLoweredFuncsWrapper SpineOpLowererImpl::BucketLower(const OpLoweringGroupPtr & group) {
    const auto & ops = group->ops();

    tile_op_metadata_.clear();
    const ir::Var dispatch_iter("iter");
    const ir::Var inner("tile_inner");
    const ir::Expr tile_id = ir::Expr(dispatch_iter) * ir::Expr(parallel_loop_size_) + ir::Expr(inner);

    // Replay frozen search decisions and instantiate their shared logical
    // windows before creating scratch tensors. Logical types do not encode
    // physical capacity or another member's execution window.
    std::vector<OperationTilePlan> plans;
    std::unordered_map<const ::pir::Operation *, OperationTilePlan> plans_by_op;
    std::vector<::pir::Operation *> members;
    std::vector<::pir::Value> escaping;
    LogicalShapeTable logical_shapes;
    for (auto * op : ops) {
        members.push_back(op);
        plans.push_back(ReadOperationTilePlan(*op));
        plans_by_op.emplace(op, plans.back());
        for (const auto value : op->results()) {
            if (!value.type().isa<paddle::dialect::DenseTensorType>()) continue;
            logical_shapes.emplace(value, ReadLogicalShape(value));
            if (output_full_values_.count(value)) escaping.push_back(value);
        }
        for (const auto value : op->operands_source()) {
            if (value && value.type().isa<paddle::dialect::DenseTensorType>())
                logical_shapes.emplace(value, ReadLogicalShape(value));
        }
    }
    PADDLE_ENFORCE_GT(escaping.size(), 0UL,
                      ::common::errors::InvalidArgument("group has no escaping result"));
    const auto primary = std::find_if(escaping.begin(), escaping.end(), [&](::pir::Value value) {
        return output_full_values_.at(value) == primary_output_;
    });
    PADDLE_ENFORCE_NE(primary, escaping.end(),
                      ::common::errors::InvalidArgument("group primary output has no producer"));
    std::iter_swap(escaping.begin(), primary);
    const auto & canonical = plans_by_op.at(escaping.front().defining_op());
    const bool atomic = members.size() == 1 &&
                        GetSpmdParallelInterface(CompatibleInfo::OpName(*members.front()))->RequiresAtomicExecutionWhenStandalone();
    PADDLE_ENFORCE_EQ(canonical.parallel_grid, atomic ? 1U : num_threads_,
                      ::common::errors::InvalidArgument("frozen worker grid differs from dispatch"));
    PADDLE_ENFORCE_EQ(canonical.parallel_loop_size, parallel_loop_size_,
                      ::common::errors::InvalidArgument("frozen worker loop differs from dispatch"));
    PADDLE_ENFORCE_EQ(BuildNominalTileShape(canonical) == parallel_tile_sizes_, true,
                      ::common::errors::InvalidArgument("frozen nominal output differs from dispatch"));
    const auto windows = AnalyzeGroupWindows(members, logical_shapes, plans_by_op, escaping,
                                             WindowPlanOptions{ axis_role_map_, std::getenv("SPINE_DISABLE_HALO") == nullptr });
    PADDLE_ENFORCE_EQ(windows.tile_count, canonical.tile_count,
                      ::common::errors::InvalidArgument("frozen group window differs from dispatch tile domain"));
    const auto instantiate = [&](const TensorRegion & region) {
        return InstantiateTileRegion(region, windows.tile_id, tile_id);
    };

    std::vector<ir::Tensor>                      group_func_arg_tensors;
    std::unordered_map<::pir::Value, ir::Tensor> tensor_map;
    std::vector<SpineLoweredOp>                  lowered_ops = LowerOps(group, ops, windows, &group_func_arg_tensors, &tensor_map);
    // Bind each group output (pd.result) to its producer's tensor (the output
    // producer's tensor is already named after the full output via
    // output_full_values_), so PostProcess finds the output arg under the full
    // output value rather than the region-local compute result.
    for (const auto & [producer, output] : output_full_values_) {
        const auto producer_it = tensor_map.find(producer);
        if (producer_it != tensor_map.end()) {
            tensor_map[output] = producer_it->second;
        }
    }

    // --- group_prepare plan (per-worker constants, the kTcmPrepared tier) ----
    //
    // Each op whose weight is whole-staged (the declarer's own capacity rule,
    // via DerivePreparePlan — never a per-op name list) stages its level-A set
    // (whole weight + bias) into TCM ONCE per worker, before the tile loop.
    // This is the k=1/k>1-uniform structure: with k>1 the copy no longer runs
    // k times per worker, and with k=1 it degenerates to the same single copy.
    // The copies live OUTSIDE every tile guard and reference no iter/tile_inner
    // variable; the lifetime walker gives their buffers [prepare, compute]
    // intervals, matching the level-A [0, N-1] pricing conservatively.
    std::vector<ir::stmt::StmtRef>             prepare_stmts;
    // Whole-window copies partitioned across the group's workers (see
    // CopyWorkerPartition). They must live OUTSIDE every tile guard: an atomic
    // group owns exactly ONE tile, so the guard would admit only that tile's
    // worker and every other worker's range would silently never be copied. The
    // statements run after the group's tile body — the order the gated copy had
    // — and each worker executes its own slice exactly once, because an atomic
    // group's inner loop has a single iteration.
    std::vector<ir::stmt::StmtRef>             partitioned_copy_stmts;
    std::unordered_map<const ::pir::Operation *, std::unordered_map<uint32_t, ir::Tensor>> prepared_operands;
    for (std::size_t op_index = 0; op_index < lowered_ops.size(); ++op_index) {
        const auto & lowered_op = lowered_ops[op_index];
        if (lowered_op.source_op->num_results() == 0) {
            continue;
        }
        const auto prepare_plan =
            cinn::hlir::framework::DerivePreparePlan(*lowered_op.source_op, plans[op_index], prepare_capacity_);
        if (!prepare_plan.prepared) {
            continue;
        }
        const std::size_t n_args = lowered_op.argument_tensors.size() - lowered_op.outputs.size();
        for (const auto & candidate : prepare_plan.candidates) {
            // Prepare binds a specific original operand use, even when another
            // slot references the same SSA value or earlier slots are constants.
            PADDLE_ENFORCE_LT(candidate.operand_index, lowered_op.operand_argument_indices.size(),
                              ::common::errors::InvalidArgument("prepare candidate operand slot is outside the op"));
            const auto argument_index = lowered_op.operand_argument_indices[candidate.operand_index];
            PADDLE_ENFORCE_EQ(argument_index.has_value(), true,
                              ::common::errors::InvalidArgument("prepare candidate operand {} binds no runtime tensor",
                                                                candidate.operand_index));
            PADDLE_ENFORCE_LT(
                *argument_index, n_args,
                ::common::errors::InvalidArgument("prepare candidate operand {} is outside the lowered argument list",
                                                  candidate.operand_index));
            const ir::Tensor & src       = lowered_op.argument_tensors[*argument_index];
            // The prepared buffer's RESIDENT layout: a conv bias with OC not
            // nb-aligned is staged PADDED ([ceil(oc/nb)*nb]) so the epilogue's
            // nb-wide reads stay in-bounds — the pad is built here, once per
            // worker, instead of per tile in the body. The copy still moves
            // the operand's real bytes; the pad tail is readable garbage, the
            // same contract the per-tile bias_pad staging had (only lanes the
            // kernel clamps at store ever read it).
            auto dst_shape = src->shape;
            if (candidate.resident_bytes > candidate.bytes && src->shape.size() == 1) {
                const int64_t elem = src->type().bits() / 8;
                PADDLE_ENFORCE_EQ(candidate.bytes % elem, 0,
                                  ::common::errors::InvalidArgument("prepare candidate bytes must be element-sized"));
                dst_shape = { ir::Expr(candidate.resident_bytes / elem) };
            }
            const ir::Tensor dst = spe::MakeTempTensor(
                spe::TempName("tcm_prepared_" + std::to_string(candidate.operand_index), lowered_op.source_op),
                dst_shape, src->type());
            const ir::Expr copy_call =
                spe::MakeSpeCall("spe_memcpy", { ir::Expr(dst), ir::Expr(src), ir::Expr(candidate.bytes) },
                                 { ir::Expr(dst) },
                                 { { "spe.name_space", "spekernel" }, { "spe.dtype", spe::SpeDtypeName(src->type()) } });
            prepare_stmts.push_back(ir::stmt::Evaluate(copy_call));
            prepared_operands[lowered_op.source_op].emplace(candidate.operand_index, dst);
        }
    }

    // Bufferization has already bound DDR view offsets. Storage origins below
    // are logical element coordinates relative to those existing view bases;
    // offset_bytes is never applied a second time.
    auto bind_storage = [&](::pir::Value value, const ir::Tensor & tensor,
                            spe::Residency residency) {
        const auto shape = ReadLogicalShape(value);
        const auto domain  = LogicalDomain(shape);
        auto       view    = spe::BindTileStorageView(tensor, residency, domain,
                                                      std::vector<ir::Expr>(shape.size(), ir::Expr(int64_t(0))), domain);
        const auto planned = windows.values.find(value);
        if (residency == spe::Residency::kTcmScratch) {
            PADDLE_ENFORCE_NE(planned, windows.values.end(),
                              ::common::errors::InvalidArgument("scratch storage has no group window"));
            PADDLE_ENFORCE_EQ(view.capacity_shape == planned->second.capacity_shape, true,
                              ::common::errors::InvalidArgument("frozen scratch capacity differs from group window"));
            const auto materialized = instantiate(planned->second.materialized_region);
            for (size_t axis = 0; axis < shape.size(); ++axis) view.origin[axis] = materialized.axes[axis].begin;
            view.available_region = instantiate(planned->second.defined_region);
        } else if (residency == spe::Residency::kDdr && planned != windows.values.end() && planned->second.owned_region) {
            // An escaping output read inside this group contains only this
            // worker's completed writes, even though the DDR allocation is full.
            view.available_region = instantiate(planned->second.defined_region);
        }
        return view;
    };
    auto bind_output = [&](::pir::Value value, const ir::Tensor & tensor) {
        const auto & plan = windows.values.at(value);
        spe::TileOutput output;
        output.storage = bind_storage(value, tensor, buffers_.Contains(value) ? spe::Residency::kDdr
                                                                            : spe::Residency::kTcmScratch);
        output.iteration_region = instantiate(plan.iteration_region);
        output.defined_region = instantiate(plan.defined_region);
        // Output availability describes this invocation's writes, including
        // inactive workers and non-escaping results backed by an existing view.
        output.storage.available_region = output.defined_region;
        if (plan.owned_region) output.owned_region = instantiate(*plan.owned_region);
        return output;
    };

    std::vector<LoweredTileOp> lowered_tile_ops;
    lowered_tile_ops.reserve(lowered_ops.size());
    for (std::size_t op_index = 0; op_index < lowered_ops.size(); ++op_index) {
        const auto & lowered_op = lowered_ops[op_index];
        const auto & plan       = plans[op_index];

        // The kernel-only lowering: emit the spine-kernel ir::Call sequence via
        // spe::LowerOp with the per-tensor tile description (offset + symbolic
        // shape). There is no scalar fallback and no TileView index rewrite —
        // the kernel call owns its own indexing, and the gather kernels handle
        // padding (bounds-check + zero-fill) themselves.
        spe::TileLoweringContext tile_ctx;
        tile_ctx.target             = target_;
        tile_ctx.schedule_budget    = schedule_budget_;
        if (!operation_schedule_budgets_.empty()) {
            const auto budget = operation_schedule_budgets_.find(lowered_op.source_op);
            PADDLE_ENFORCE_NE(budget, operation_schedule_budgets_.end(),
                              ::common::errors::InvalidArgument("lowered operation is missing its frozen schedule budget"));
            tile_ctx.schedule_budget = static_cast<std::size_t>(budget->second);
        }
        // Replay the search's converged decision for this op when one was
        // stamped (§2.1); ops without an entry re-solve below in their lowering.
        const auto schedule_it = external_loop_schedules_.find(lowered_op.source_op);
        if (schedule_it != external_loop_schedules_.end()) {
            tile_ctx.external_loop_schedule = schedule_it->second;
        }
        // Replay the search's stamped feature plan (window ops only): the
        // source/staging pair the search priced this group under (§8.1).
        if (const auto plan_it = external_feature_plans_.find(lowered_op.source_op);
            plan_it != external_feature_plans_.end()) {
            tile_ctx.external_feature_plan = plan_it->second;
        }

        const size_t n_inputs = lowered_op.argument_tensors.size() - lowered_op.outputs.size();
        std::vector<spe::TileStorageView> inputs(n_inputs);
        for (uint32_t slot = 0; slot < lowered_op.operand_argument_indices.size(); ++slot) {
            const auto argument = lowered_op.operand_argument_indices[slot];
            if (!argument) continue;
            const auto value = lowered_op.source_op->operand_source(slot);
            auto tensor = lowered_op.argument_tensors[*argument];
            auto residency = buffers_.Contains(value) ? spe::Residency::kDdr : spe::Residency::kTcmScratch;
            if (const auto prepared = prepared_operands.find(lowered_op.source_op); prepared != prepared_operands.end()) {
                if (const auto replacement = prepared->second.find(slot); replacement != prepared->second.end()) {
                    tensor = replacement->second;
                    residency = spe::Residency::kTcmPrepared;
                }
            }
            inputs[*argument] = bind_storage(value, tensor, residency);
        }
        std::vector<spe::TileOutput> outputs;
        for (uint32_t result = 0; result < lowered_op.outputs.size(); ++result)
            outputs.push_back(bind_output(lowered_op.source_op->result(result), lowered_op.outputs[result]));
        const auto accesses = GetSpmdParallelInterface(CompatibleInfo::OpName(*lowered_op.source_op))
                                  ->DescribeTileAccess(*lowered_op.source_op, logical_shapes);
        auto invocation = spe::MakeOpTileInvocation(lowered_op.source_op, lowered_op.operand_argument_indices,
                                                    inputs, outputs, accesses);
        // A segmented read is attached to an implemented copy consumer only;
        // the logical descriptor is never emitted as a data source in that case.
        for (auto & operand : invocation.operands) {
            for (const auto & segment : buffers_.ReadSegments(lowered_op.source_op, operand.operand_index)) {
                PADDLE_ENFORCE_EQ(operand.tensor.has_value(), true,
                                  ::common::errors::InvalidArgument("segmented read requires a bound tensor operand"));
                const auto & leaf = buffers_.View(segment.source);
                const auto domain = operand.tensor->logical_domain;
                PADDLE_ENFORCE_EQ(segment.origin.size() == leaf.shape.size() &&
                                      segment.origin.size() == domain.axes.size(),
                                  true, ::common::errors::InvalidArgument("segmented read rank mismatch"));
                auto available = domain;
                std::vector<ir::Expr> origin;
                for (size_t axis = 0; axis < segment.origin.size(); ++axis) {
                    origin.emplace_back(segment.origin[axis]);
                    available.axes[axis] = { origin.back(), ir::Expr(leaf.shape[axis]) };
                }
                operand.copy_sources.push_back(spe::BindTileStorageView(leaf.tensor, spe::Residency::kDdr,
                                                                        domain, origin, available));
            }
        }
        // A segmented write replaces the logical result with physical DDR
        // destination leaves for an implemented copy producer.
        for (uint32_t result = 0; result < invocation.outputs.size(); ++result) {
            auto & out = invocation.outputs[result];
            for (const auto & segment : buffers_.WriteSegments(lowered_op.source_op, result)) {
                const auto & leaf   = buffers_.View(segment.destination);
                const auto   domain = out.storage.logical_domain;
                PADDLE_ENFORCE_EQ(segment.origin.size() == leaf.shape.size() &&
                                      segment.origin.size() == domain.axes.size(),
                                  true, ::common::errors::InvalidArgument("segmented write rank mismatch"));
                auto         available = domain;
                std::vector<ir::Expr> origin;
                for (size_t axis = 0; axis < segment.origin.size(); ++axis) {
                    origin.emplace_back(segment.origin[axis]);
                    available.axes[axis] = { origin.back(), ir::Expr(leaf.shape[axis]) };
                }
                out.copy_destinations.push_back(spe::BindTileStorageView(leaf.tensor, spe::Residency::kDdr,
                                                                         domain, origin, available));
            }
        }
        spe::VerifyInvocationCoverage(&invocation, { dispatch_iter, inner },
                                       { static_cast<int64_t>(num_threads_), parallel_loop_size_ });
        std::vector<ir::stmt::StmtRef> computed_prepare;
        bool entry_inputs = true;
        for (const auto & operand : lowered_op.source_op->operands_source()) {
            if (!operand) continue;
            const auto source = ResolveTensorViewSource(operand);
            for (const auto & producer : lowered_ops) {
                if (source.defining_op() == producer.source_op) entry_inputs = false;
            }
        }
        if (entry_inputs) {
            tile_ctx.worker_prepare = &computed_prepare;
            tile_ctx.worker_batches = BuildWorkerBatchRange(canonical, ir::Expr(dispatch_iter));
        }
        ir::stmt::BlockRef body = spe::LowerOpMulti(invocation, tile_ctx);
        spe::VerifyTileOrdinalScopes(body);
        // Storage materialization is a planned effect, independent of view-op
        // kernel dispatch. Auxiliary views never enter TCM or change tile plans.
        const auto & copies = buffers_.Copies(lowered_op.source_op);
        // A materialized view may feed an extra exported-output copy. Such
        // dependencies require the original single-worker order; hoisting a
        // subset would move its writes after a dependent read, while splitting
        // all copies would require a new cross-worker barrier.
        const bool independent_copies = std::none_of(copies.begin(), copies.end(), [&](const auto & read) {
            return std::any_of(copies.begin(), copies.end(), [&](const auto & write) {
                const auto & source = buffers_.View(read.source);
                const auto & destination = buffers_.View(write.destination);
                // Frozen views share an arena buffer id even for distinct
                // allocations. Compare their verified byte spans as well.
                const auto source_span = source.SpanBytes();
                const auto destination_span = destination.SpanBytes();
                return source.buffer_id == destination.buffer_id && source_span > 0 && destination_span > 0 &&
                       source.offset_bytes < destination.offset_bytes + destination_span &&
                       destination.offset_bytes < source.offset_bytes + source_span;
            });
        });
        for (const auto & copy : copies) {
            const auto & source_view = buffers_.View(copy.source);
            const auto & destination_view = buffers_.View(copy.destination);
            auto         full_view        = [](const SpineBufferView & buffer) {
                const auto domain = LogicalDomain(buffer.shape);
                return spe::BindTileStorageView(buffer.tensor, spe::Residency::kDdr, domain,
                                                               std::vector<ir::Expr>(buffer.shape.size(), ir::Expr(int64_t(0))),
                                                               domain);
            };
            auto source = full_view(source_view);
            spe::TileOutput destination;
            destination.storage = BindCopyDestination(destination_view, copy, source.logical_domain);
            destination.iteration_region = source.logical_domain;
            if (!copy.full_window) {
                const auto found = windows.values.find(source_view.value);
                PADDLE_ENFORCE_NE(found, windows.values.end(),
                                  ::common::errors::InvalidArgument("partial copy has no producer window"));
                destination.iteration_region = instantiate(found->second.defined_region);
                source.available_region = destination.iteration_region;
            }
            destination.defined_region = destination.iteration_region;
            destination.owned_region = destination.iteration_region;
            destination.storage.available_region = destination.defined_region;
            spe::VerifyStorageCopyCoverage(source, destination, { dispatch_iter, inner },
                                            { static_cast<int64_t>(num_threads_), parallel_loop_size_ });
            // An atomic group (one merge-forbidden op) is launched on every
            // worker but planned as ONE tile, so its whole-window copy used to
            // run on the single worker that owns tile 0 while the others idled.
            // A contiguous span or pitched rectangle covers disjoint elements
            // or rows per worker. Each worker moves its own range, and existing
            // storage-conflict barriers order its consumers. The tile-0 gate
            // stays the fallback unless one static copy call is proved.
            ir::stmt::BlockRef copied;
            bool               worker_partitioned = false;
            // The hoist is only safe while the group's own body writes nothing:
            // for an empty-body view op (reshape/flatten/squeeze/unsqueeze/
            // split/concat/slice) the copy IS the group's whole effect, so it
            // cannot race a kernel call on another worker. A copy that
            // bufferization attached to an op with a real kernel keeps the
            // gated single-worker form.
            const bool partitionable = copy.full_window && atomic && parallel_loop_size_ == 1 && num_threads_ > 1 &&
                                       AllowsEmptyBody(*lowered_op.source_op) && independent_copies;
            if (partitionable) {
                const spe::CopyWorkerPartition partition{ ir::Expr(dispatch_iter), static_cast<int64_t>(num_threads_) };
                auto partitioned = spe::LowerWorkerPartitionedStorageCopy(source, destination, tile_ctx, partition);
                copied              = std::move(partitioned.body);
                worker_partitioned  = partitioned.worker_partitioned;
            } else {
                copied = spe::LowerStorageCopy(source, destination, tile_ctx);
            }
            spe::VerifyTileOrdinalScopes(copied);
            std::vector<ir::stmt::StmtRef> statements(body->stmts().begin(), body->stmts().end());
            if (copy.full_window && !worker_partitioned) {
                statements.push_back(ir::stmt::IfThenElse(ir::EQ::Make(tile_id, ir::Expr(0)), copied));
            } else if (worker_partitioned) {
                for (const auto & statement : copied->stmts()) {
                    partitioned_copy_stmts.push_back(statement);
                }
            } else {
                statements.insert(statements.end(), copied->stmts().begin(), copied->stmts().end());
            }
            body = ir::stmt::BlockRef(std::move(statements));
        }
        if (!computed_prepare.empty()) {
            prepare_stmts.push_back(ir::stmt::IfThenElse(
                ir::LT::Make(ir::Expr(dispatch_iter) * ir::Expr(parallel_loop_size_), ir::Expr(windows.tile_count)),
                ir::stmt::BlockRef(std::move(computed_prepare))));
        }

        std::vector<ir::stmt::StmtRef> tile_stmts(body->stmts().begin(), body->stmts().end());
        // An op that lowers to an empty body — a zero-copy view (its output
        // aliases its input), a zero-copy split (a strided view the host folds
        // into the source slot), or a concat whose every input was redirected
        // to a producer (a write-side view) — legitimately emits nothing.
        // Everything else must emit at least one statement: a MATERIALIZING
        // concat must emit its section copies, and an empty body there would
        // silently drop them.
        const bool empty_body_legal =
            AllowsEmptyBody(*lowered_op.source_op) && !HasCopies(lowered_op.source_op);
        // A materializing copy may be hoisted out of the guard (a row-
        // partitioned one); it still counts as this op's emitted work.
        PADDLE_ENFORCE_EQ(empty_body_legal || !tile_stmts.empty() || !partitioned_copy_stmts.empty(), true,
                          ::common::errors::InvalidArgument("spine kernel body must contain statements (op '%s')",
                                                            lowered_op.source_op->name()));
        // Tail workers idle: guard `iter < tile_count` so only owning workers run
        // the tile body (iter < tile_count <= num_threads).
        const auto tile_guard = ir::stmt::IfThenElse(ir::LT::Make(tile_id, ir::Expr(windows.tile_count)),
                                                     ir::stmt::BlockRef(std::move(tile_stmts)));

        TileOpLoweringMetadata metadata;
        metadata.source_op         = lowered_op.source_op;
        metadata.allows_empty_body = AllowsEmptyBody(*lowered_op.source_op);
        metadata.plan              = plan;
        metadata.worker_begin      = ir::Expr(0);
        metadata.worker_end        = ir::Expr(windows.tile_count);
        // Diagnostic core geometry belongs to this member's frozen plan;
        // actual iteration/storage windows are carried by the invocation.
        metadata.tile_origins      = BuildTileOrigins(plan, BuildTileCoordinates(plan, tile_id));
        metadata.actual_extents    = BuildActualTileExtents(plan, metadata.tile_origins);
        metadata.tile_id_name      = inner->name;
        metadata.store_tensor_names = lowered_op.write_tensor_names;
        metadata.body_kinds.assign(lowered_op.write_tensor_names.size(), "kernel");
        tile_op_metadata_.push_back(std::move(metadata));
        lowered_tile_ops.push_back(LoweredTileOp{ lowered_op.source_op, plan, ir::stmt::BlockRef({ tile_guard }) });
    }

    std::vector<ir::stmt::StmtRef> shared_stmts;
    for (const auto & lowered_op : lowered_tile_ops) {
        for (const auto & stmt : lowered_op.body->stmts()) {
            shared_stmts.push_back(stmt);
        }
    }
    // Row-partitioned copies are siblings of the tile guards, not members of
    // one: the guard exists to idle the workers that own no tile, and a
    // partitioned copy has work for every worker.
    for (const auto & stmt : partitioned_copy_stmts) {
        shared_stmts.push_back(stmt);
    }
    // A group made entirely of empty-body ops (zero-copy views / splits /
    // fully-redirected concats) has an empty tile body — every op aliases or
    // redirects its data, no kernel call. Any other group must emit work: a
    // group containing a MATERIALIZING concat must emit its section copies,
    // and an empty body would silently drop them.
    const bool all_empty_body =
        !lowered_ops.empty() && std::all_of(lowered_ops.begin(), lowered_ops.end(), [this](const SpineLoweredOp & lo) {
            return lo.source_op != nullptr && AllowsEmptyBody(*lo.source_op) &&
                   !HasCopies(lo.source_op);
        });
    PADDLE_ENFORCE_EQ(all_empty_body || !shared_stmts.empty(), true,
                      ::common::errors::InvalidArgument("Spine group produced an empty tile body"));
    const ir::stmt::For inner_loop(inner, ir::Expr(0), ir::Expr(parallel_loop_size_), ir::ForType::Serial,
                                   ir::DeviceAPI::Host, ir::stmt::BlockRef(shared_stmts));
    // The per-worker prepare segment runs BEFORE the tile loop (§3): outside
    // every tile guard, so it executes once per worker regardless of the
    // inner-loop factor k. The composer's fold flattens the shared loop's body
    // statements, which keeps each group's prepare copies ahead of its own
    // tile loop in the merged region.
    std::vector<ir::stmt::StmtRef> worker_body_stmts = prepare_stmts;
    worker_body_stmts.push_back(inner_loop);
    const ir::stmt::For shared_loop(dispatch_iter, ir::Expr(0), ir::Expr(static_cast<int64_t>(num_threads_)),
                                    ir::ForType::Parallel, ir::DeviceAPI::Host,
                                    ir::stmt::BlockRef(worker_body_stmts));
    const ir::stmt::BlockRef shared_body({ shared_loop });
    // Includes worker preparation and the real frozen-grid loops. Per-op
    // checks cannot prove their outer scope or detect a borrowed grid name.
    spe::VerifyTileLoopBounds(shared_body);
    std::vector<ir::Expr> func_bodies{ir::ConvertStmtBlockToExprBlock(shared_body)};

    std::vector<ir::SymbolicPredicate> predicates{ ir::Expr(true) };
    std::vector<int>                   priorities{ 0 };

    // =========== Post-process ============
    std::vector<ir::Tensor>           group_func_arg_tensors_copy = group_func_arg_tensors;
    std::vector<ir::Argument>         group_func_args;
    std::vector<ir::Tensor>           infer_shape_tensor_args;
    std::vector<CondFuncPriorWrapper> warps_processed =
        PostProcess(group, tensor_map, func_bodies, predicates, priorities,
                    &group_func_arg_tensors_copy, &group_func_args, &infer_shape_tensor_args);

    BucketLoweredFuncsWrapper funcs_wrapper;
    for (auto & warp : warps_processed) {
        funcs_wrapper.predicate2funcs.emplace_back(warp);
    }
    return funcs_wrapper;
}


ir::LoweredFunc SpineOpLowererImpl::LowerInit(
    const ::pir::Operation *                          init_op,
    std::vector<std::pair<std::string, ::pir::Value>> * argument_values) {
    auto init = init_op->dyn_cast<paddle::dialect::ModuleInitOp>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(init), true,
                      ::common::errors::InvalidArgument("LowerInit expects a pd_op.module_init"));

    // Build one tensor per init value the same way the forward path does, so
    // the packed output's name matches the forward conv's input name (both are
    // ValueName(packed_value)) and the raw weight gets a stable name the host
    // binds to its initializer table. Init values are constant-fed, so their
    // DenseTensorType dims are static and no shape-or-data lookup is needed.
    auto make_tensor = [&](::pir::Value value) { return buffers_.Tensor(value); };

    std::vector<ir::Argument>       args;
    std::vector<ir::stmt::StmtRef>  body_stmts;
    std::unordered_set<std::string> arg_names;
    std::vector<ir::Tensor>         packed_outputs;

    std::unordered_map<::pir::Value, ir::Tensor> value_tensors;
    std::unordered_map<::pir::Value, ::pir::Value> exported_values;
    PADDLE_ENFORCE_EQ(init.body()->empty(), false, ::common::errors::InvalidArgument("init body is empty"));
    auto yield = init.body()->back().dyn_cast<::pir::YieldOp>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(yield), true, ::common::errors::InvalidArgument("init must end in yield"));
    PADDLE_ENFORCE_EQ(yield->num_operands(), init->num_results(),
                      ::common::errors::InvalidArgument("init yield/result count mismatch"));
    for (uint32_t index = 0; index < init->num_results(); ++index) {
        exported_values.emplace(yield->operand_source(index), init.result(index));
    }
    auto bind_untiled = [](const ir::Tensor & tensor, ::pir::Value value) {
        const auto domain = LogicalDomain(ReadLogicalShape(value));
        return spe::BindTileStorageView(tensor, spe::Residency::kDdr, domain,
                                        std::vector<ir::Expr>(domain.axes.size(), ir::Expr(int64_t(0))), domain);
    };
    for (auto * sub_op : buffers_.init_ops()) {
        auto & sub = *sub_op;
        PADDLE_ENFORCE_GT(sub.num_results(), 0U,
                          ::common::errors::InvalidArgument("init preparation requires tensor results"));
        std::vector<spe::TileStorageView> bound_inputs;
        std::vector<std::optional<size_t>> input_slots(sub.num_operands());
        LogicalShapeTable shapes;
        for (const auto value : sub.operands_source()) {
            if (value && value.type().isa<paddle::dialect::DenseTensorType>())
                shapes.emplace(value, ReadLogicalShape(value));
        }
        for (const auto slot : CompatibleInfo::RuntimeOperandIndices(sub)) {
            const auto source = sub.operand_source(slot);
            auto found = value_tensors.find(source);
            if (found == value_tensors.end()) {
                PADDLE_ENFORCE_EQ(source.defining_op() == nullptr, true,
                                  ::common::errors::InvalidArgument("init operand producer does not precede consumer"));
                auto tensor = make_tensor(source);
                found = value_tensors.emplace(source, tensor).first;
                if (arg_names.insert(tensor->buffer->name).second) {
                    args.emplace_back(tensor->buffer, ir::Argument::IO::kInput);
                    if (argument_values) { argument_values->emplace_back(tensor->buffer->name, source); }
                }
            }
            input_slots[slot] = bound_inputs.size();
            bound_inputs.push_back(bind_untiled(found->second, source));
        }
        spe::TileLoweringContext tile_ctx;
        tile_ctx.target             = target_;
        std::vector<spe::TileOutput> outputs;
        for (uint32_t i = 0; i < sub.num_results(); ++i) {
            const auto result = sub.result(i);
            const auto exported = exported_values.find(result);
            const auto allocation_value = exported != exported_values.end() ? exported->second : result;
            const auto tensor = make_tensor(allocation_value);
            value_tensors.emplace(result, tensor);
            spe::TileOutput output;
            output.storage = bind_untiled(tensor, result);
            output.iteration_region = output.storage.logical_domain;
            output.defined_region = output.storage.logical_domain;
            outputs.push_back(std::move(output));
            shapes.emplace(result, ReadLogicalShape(result));
            if (arg_names.insert(tensor->buffer->name).second) {
                args.emplace_back(tensor->buffer, ir::Argument::IO::kOutput);
                packed_outputs.push_back(tensor);
                if (argument_values) { argument_values->emplace_back(tensor->buffer->name, allocation_value); }
            }
        }
        const auto access = GetSpmdParallelInterface(CompatibleInfo::OpName(sub))->DescribeTileAccess(sub, shapes);
        auto invocation = spe::MakeOpTileInvocation(sub_op, input_slots, bound_inputs, outputs, access);
        spe::VerifyInvocationCoverage(&invocation, {}, {});
        auto body = spe::LowerOpMulti(invocation, tile_ctx);
        const auto & copies = buffers_.Copies(sub_op);
        auto statements = body->stmts();
        const bool has_body = !statements.empty();
        for (const auto & copy : copies) {
            const auto & input = buffers_.View(copy.source);
            const auto & output = buffers_.View(copy.destination);
            const auto domain = LogicalDomain(input.shape);
            std::vector<ir::Expr> origin(input.shape.size(), ir::Expr(int64_t(0)));
            const auto source = spe::BindTileStorageView(input.tensor, spe::Residency::kDdr, domain, origin, domain);
            spe::TileOutput destination;
            destination.storage = BindCopyDestination(output, copy, domain);
            destination.iteration_region = destination.defined_region = domain;
            destination.owned_region = domain;
            spe::VerifyStorageCopyCoverage(source, destination, {}, {});
            const auto copied = spe::LowerStorageCopy(source, destination, tile_ctx);
            statements.insert(statements.end(), copied->stmts().begin(), copied->stmts().end());
        }
        body->set_stmts(std::move(statements));
        spe::VerifyTileLoopBounds(body);
        if (!copies.empty()) {
            // One logical preparation producer can require several section
            // copies. Its output becomes readable only after the whole group.
            auto whole_buffer = [](const ir::Tensor & tensor) {
                return ir::_BufferRange_::Make(ir::Expr(tensor->buffer),
                    {ir::Var(ir::Expr(int64_t(0)), ir::Expr(tensor->buffer->numel()), "init_range")});
            };
            std::vector<ir::Expr> reads, writes;
            for (const auto & input : bound_inputs) reads.push_back(whole_buffer(input.tensor));
            std::unordered_set<std::string> written_buffers;
            const auto write = [&](const ir::Tensor & tensor) {
                if (written_buffers.insert(tensor->buffer->name).second) writes.push_back(whole_buffer(tensor));
            };
            if (has_body) {
                for (const auto & output : outputs) write(output.storage.tensor);
            }
            // Shape materialization can write a source-rank view of the result
            // buffer. Declare that actual descriptor, not an unwritten alias.
            for (const auto & copy : copies) write(buffers_.View(copy.destination).tensor);
            body_stmts.push_back(ir::stmt::Schedule({}, {}, reads, writes, "init_preparation", body));
        } else {
            body_stmts.insert(body_stmts.end(), body->stmts().begin(), body->stmts().end());
        }

    }

    if (body_stmts.empty()) {
        return ir::LoweredFunc{};
    }

    // No worker tile loop or Optimize pass: ordered host preparation may
    // contain serial loops. Preparation allocates no tile scratch buffers.
    auto func = ir::_LoweredFunc_::Make("spine_init", args, ir::stmt::BlockRef(std::move(body_stmts)), {});
    func->num_output_tensors = static_cast<int>(packed_outputs.size());
    return func;
}

std::vector<CondFuncPriorWrapper> SpineOpLowererImpl::PostProcess(
    const OpLoweringGroupPtr &                           group,
    const std::unordered_map<::pir::Value, ir::Tensor> & tensor_map,
    std::vector<ir::Expr>                                func_bodies,
    std::vector<ir::SymbolicPredicate>                   predicates,
    std::vector<int>                                     priorities,
    std::vector<ir::Tensor> *                            group_func_arg_tensors,
    std::vector<ir::Argument> *                          group_func_args,
    std::vector<ir::Tensor> *                            infer_shape_arg_tensor) {
    auto arguments = PrepareDeviceArguments(group, tensor_map, *group_func_arg_tensors, func_bodies, buffers_);
    group->mut_input_names() = std::move(arguments.input_names);
    group->mut_output_names() = std::move(arguments.output_names);
    *group_func_arg_tensors = std::move(arguments.tensors);
    *group_func_args = std::move(arguments.args);
    *infer_shape_arg_tensor = std::move(arguments.outputs);

    // 3. Build the device func(s).
    std::vector<ir::LoweredFunc>       ret_lowered_funcs;
    std::vector<ir::SymbolicPredicate> ret_predicates;
    std::vector<int>                   ret_priorities;
    for (int i = 0; i < static_cast<int>(func_bodies.size()); ++i) {
        auto func = BuildSpineDeviceFunc(group->FuncName(), func_bodies[i], group->output_names(),
                                          *group_func_arg_tensors, *group_func_args, target_);
        func->num_output_tensors = infer_shape_arg_tensor->size();
        ret_predicates.push_back(std::move(predicates[i]));
        ret_lowered_funcs.push_back(std::move(func));
        ret_priorities.push_back(std::move(priorities[i]));
    }

    UnifyTempSpaceArgs(&ret_lowered_funcs);
    group->mut_temp_space_sizes() = CollectTempSpaceSizes(ret_lowered_funcs);

    std::vector<CondFuncPriorWrapper> ret;
    for (size_t i = 0; i < ret_lowered_funcs.size(); ++i) {
        ret.emplace_back(std::move(ret_predicates[i]), std::move(ret_lowered_funcs[i]), std::move(ret_priorities[i]));
    }
    return ret;
}

std::vector<SpineLoweredOp> SpineOpLowererImpl::LowerOps(const OpLoweringGroupPtr &              group,
                                                         const std::vector<::pir::Operation *> & ops,
                                                         const GroupWindowPlan & windows,
                                                         std::vector<ir::Tensor> *               group_func_arg_tensors,
                                                         std::unordered_map<::pir::Value, ir::Tensor> * tensor_map) {
    std::vector<SpineLoweredOp> lowered_ops;
    lowered_ops.reserve(ops.size());
    for (auto * op : ops) {
        // CollectInputTensor names the input tensors after their ultimate DDR
        // source (resolving through any extract_tensor view) and registers them
        // in tensor_map / group_func_arg_tensors. The output tensor(s) are named
        // after the result value (or the FULL output via output_full_values_)
        // and appended after the inputs. A multi-output op (pd_op.split) records
        // one tensor per section, each named after its own result.
        SpineLoweredOp lowered_op;
        std::vector<ir::Tensor> op_func_arg_tensors =
            CollectInputTensor(group, op, windows, group_func_arg_tensors, tensor_map, &lowered_op.operand_argument_indices);

        std::vector<ir::Tensor> outputs;
        outputs.reserve(op->num_results());

        for (uint32_t r = 0; r < op->num_results(); ++r) {
            ir::Tensor output          = GetTensor(group, op->result(r), windows);
            (*tensor_map)[op->result(r)] = output;
            op_func_arg_tensors.push_back(output);
            outputs.push_back(output);
        }

        // The op is lowered later in BucketLower via spe::LowerOp (once the tile
        // window has been planned). LowerOps only records the source op + bound tensors;
        // there is NO legacy CINN fallback — LowerOp throws for an unknown op.
        lowered_op.source_op        = op;
        lowered_op.argument_tensors = op_func_arg_tensors;
        lowered_op.output           = outputs[0];
        lowered_op.outputs          = std::move(outputs);
        // A zero-copy view op, zero-copy split, or zero-copy concat writes nothing
        // (its output buffer IS its input buffer, a strided view of it, or a
        // write-side view filled by upstream producers), so it records no store
        // tensor. ValidateKernelWrites then early-returns for it. A MATERIALIZING
        // concat (sections without a producer to re-aim) does write its output.
        for (const auto & copy : buffers_.Copies(op)) {
            for (auto id : { copy.source, copy.destination }) {
                const auto & tensor = buffers_.View(id).tensor;
                const auto present = std::any_of(group_func_arg_tensors->begin(), group_func_arg_tensors->end(),
                    [&](const ir::Tensor & arg) { return arg->name == tensor->name; });
                if (!present) group_func_arg_tensors->push_back(tensor);
            }
        }
        // Physical segmented sources are DDR arguments too. Without these
        // bindings GetTempBuffers would misclassify the leaves as TCM scratch.
        for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
            for (const auto & segment : buffers_.ReadSegments(op, slot)) {
                const auto & tensor = buffers_.View(segment.source).tensor;
                const auto present = std::any_of(group_func_arg_tensors->begin(), group_func_arg_tensors->end(),
                    [&](const ir::Tensor & arg) { return arg->name == tensor->name; });
                if (!present) group_func_arg_tensors->push_back(tensor);
            }
        }
        // Physical segmented destinations are DDR arguments too.
        for (uint32_t slot = 0; slot < op->num_results(); ++slot) {
            for (const auto & segment : buffers_.WriteSegments(op, slot)) {
                const auto & tensor = buffers_.View(segment.destination).tensor;
                const auto present = std::any_of(group_func_arg_tensors->begin(), group_func_arg_tensors->end(),
                    [&](const ir::Tensor & arg) { return arg->name == tensor->name; });
                if (!present) group_func_arg_tensors->push_back(tensor);
            }
        }
        if (!AllowsEmptyBody(*op)) {
            for (uint32_t slot = 0; slot < lowered_op.outputs.size(); ++slot) {
                const auto & wsegs = buffers_.WriteSegments(op, slot);
                if (wsegs.empty()) {
                    lowered_op.write_tensor_names.push_back(lowered_op.outputs[slot]->name);
                } else {
                    for (const auto & segment : wsegs) {
                        lowered_op.write_tensor_names.push_back(buffers_.View(segment.destination).tensor->name);
                    }
                }
            }
        }
        for (const auto & copy : buffers_.Copies(op)) {
            lowered_op.write_tensor_names.push_back(buffers_.View(copy.destination).tensor->name);
        }
        lowered_ops.push_back(std::move(lowered_op));
    }
    return lowered_ops;
}

ir::Tensor SpineOpLowererImpl::GetTensor(const OpLoweringGroupPtr & group, const ::pir::Value & value,
                                          const GroupWindowPlan & windows) {
    // Bufferization owns full DDR and alias geometry, including init constants
    // and unused atomic outputs. Only group-local scratch needs a capacity.
    if (buffers_.Contains(value)) return buffers_.Tensor(value);
    const auto type_info = value.type().cast<paddle::dialect::DenseTensorType>();
    const auto dtype = type_info.dtype();
    const auto input_id = ValueName(value);
    const auto planned = windows.values.find(value);
    PADDLE_ENFORCE_NE(planned, windows.values.end(),
                     ::common::errors::InvalidArgument("unbufferized runtime value has no group window capacity"));
    std::vector<ir::Dim> sym_shape;
    for (const int64_t dim : planned->second.capacity_shape)
        sym_shape.emplace_back(input_id, symbol::DimExpr{ dim });
    if (sym_shape.empty()) {
        // CINN allocation compatibility only. BindTileStorageView restores the
        // explicit rank-zero logical geometry from ReadLogicalShape(value).
        sym_shape.emplace_back(input_id, symbol::DimExpr{ 1 });
    }
    auto tensor    = lang::CreatePlaceHolder(sym_shape, CompatibleInfo::ConvertIRType(dtype), input_id);
    auto IsIntType = [](const ::pir::Type & t) {
        return t.isa<::pir::Int32Type>() || t.isa<::pir::Int64Type>();
    };
    if (IsIntType(dtype) && group->HasShapeOrDataExprs(value)) {
        const auto & tensor_value = details::GetTensorValueFromShapeOrData(group->GetShapeOrDataExprs(value));
        if (tensor_value.has_value()) {
            tensor->set_value(*tensor_value);
        }
    }
    return tensor;
}

std::vector<ir::Tensor> SpineOpLowererImpl::CollectInputTensor(
    const OpLoweringGroupPtr &                     group,
    const ::pir::Operation *                       op,
    const GroupWindowPlan &                        windows,
    std::vector<ir::Tensor> *                      func_args,
    std::unordered_map<::pir::Value, ir::Tensor> * tensor_map,
    std::vector<std::optional<std::size_t>> *      operand_argument_indices) {
    std::vector<ir::Tensor> tensors;
    if (operand_argument_indices != nullptr) {
        operand_argument_indices->assign(op->num_operands(), std::nullopt);
    }
    for (auto slot : CompatibleInfo::RuntimeOperandIndices(*op)) {
        const auto in_value = op->operand_source(slot);
        // Bufferized descriptors preserve their full alias geometry. Scratch
        // capacity comes from this group's plan; the map stays keyed by SSA value.
        ir::Tensor tensor = GetTensor(group, in_value, windows);
        const auto [it, inserted] = tensor_map->emplace(in_value, tensor);
        if (!inserted && it->second.get() != tensor.get()) {
            // A fresh, group-private placeholder: re-shape it to this operand's
            // view. GetTensor is a pure function of (group, value), so a repeated
            // operand yields the SAME node and the assignment above would be a
            // self-assignment — which is exactly why this branch is guarded. For
            // a bufferized value that node is the bufferization's shared
            // descriptor, and writing it from several group lowerers at once is a
            // data race: the value written is identical, but the race is UB.
            it->second->sym_shape  = tensor->sym_shape;
            it->second->shape      = tensor->shape;
            it->second->sym_domain = tensor->sym_domain;
            it->second->domain     = tensor->domain;
        }
        const bool bufferized     = buffers_.Contains(in_value);
        const bool unmaterialized = bufferized &&
                                    buffers_.Buffer(buffers_.View(buffers_.ViewId(in_value)).buffer_id).owner ==
                                        SpineBufferOwner::kUnmaterialized;
        // A segmented operand uses its physical leaves (registered in LowerOps)
        // rather than the logical view; unmaterialized logical views are
        // metadata only and must never enter runtime device arguments. Group-local
        // TCM values (`!bufferized`) already live in `tensor_map` from their
        // producer op (`inserted == false`) and must stay temp buffers, not args.
        if (func_args != nullptr && (inserted || bufferized) && buffers_.ReadSegments(op, slot).empty() &&
            !unmaterialized) {
            const bool present = std::any_of(func_args->begin(), func_args->end(),
                                             [&](const ir::Tensor & arg) { return arg->name == tensor->name; });
            if (!present) {
                func_args->push_back(tensor);
            }
        }
        if (operand_argument_indices != nullptr) {
            (*operand_argument_indices)[slot] = tensors.size();
        }
        tensors.push_back(tensor);
    }
    return tensors;
}

std::string SpineOpLowererImpl::ValueName(::pir::Value value) {
    // Bufferized values already carry the descriptor name the composer stitches
    // by; everything else (group-local TCM tiles) comes from the program-wide,
    // read-only table built before the fan-out — never from a per-group counter,
    // which would restart in every group and give two distinct values one name.
    if (buffers_.Contains(value)) return buffers_.Tensor(value)->name;
    PADDLE_ENFORCE_NOT_NULL(names_,
                            ::common::errors::InvalidArgument(
                                "SpineOpLowererImpl::ValueName requires SetValueNames before lowering"));
    return names_->Name(value);
}

}  // namespace cinn::hlir::framework::pir
