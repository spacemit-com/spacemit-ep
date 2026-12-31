// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/spine_group_lowering.h"

#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "paddle/cinn/common/integer_set.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/lowering_pass/utils.h"
#include "paddle/cinn/hlir/framework/op_lowering.h"
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/cinn/hlir/framework/pir/spine_op_lowering_impl.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spine_loop_schedule_analysis.h"
#include "paddle/cinn/ir/ir.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/cinn/ir/ir_analyzer/ir_analyzer.h"
#include "paddle/cinn/ir/utils/ir_compare.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/cinn/ir/utils/stmt_converter.h"
#include "paddle/cinn/optim/ir_simplify.h"
#include "paddle/cinn/optim/replace_var_with_expr.h"
#include "paddle/cinn/optim/spmd_alloc_temp_buffers_pass.h"
#include "paddle/cinn/optim/pointwise_execution_pass.h"
#include "paddle/cinn/pass/pass_manager.h"
#include "paddle/cinn/utils/string.h"
#include "paddle/common/enforce.h"
#include "paddle/common/ddim.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"

namespace cinn::hlir::framework {
namespace {

using ::cinn::ir::Expr;


}  // namespace

void ValidateSpineGroupParallelStructure(const ir::LoweredFunc & function) {
    PADDLE_ENFORCE_EQ(function.defined(), true, ::common::errors::InvalidArgument("Spine group function is undefined"));
    PADDLE_ENFORCE_EQ(function->body_block.defined(), true,
                      ::common::errors::InvalidArgument("Spine group function has no statement body"));

    std::size_t                                           top_level_parallel = 0;
    std::size_t                                           nested_parallel    = 0;
    std::function<void(const ir::stmt::BlockRef &, bool)> visit_block        = [&](const ir::stmt::BlockRef & block,
                                                                            bool                       direct) {
        if (!block.defined()) {
            return;
        }
        for (const auto & stmt : block->stmts()) {
            if (stmt.isa<ir::stmt::For>()) {
                const auto loop = stmt.as<ir::stmt::For>();
                if (loop->is_parallel()) {
                    if (direct) {
                        ++top_level_parallel;
                    } else {
                        ++nested_parallel;
                    }
                }
                visit_block(loop->body(), false);
            } else {
                for (const auto & child : stmt->block_fields()) {
                    visit_block(child, false);
                }
            }
        }
    };
    visit_block(function->body_block, true);
    PADDLE_ENFORCE_EQ(top_level_parallel, 1UL,
                      ::common::errors::InvalidArgument(
                          "Spine group must have exactly one top-level parallel loop, got {}", top_level_parallel));
    PADDLE_ENFORCE_EQ(nested_parallel, 0UL,
                      ::common::errors::InvalidArgument("Spine group must not contain nested parallel loops, got {}",
                                                        nested_parallel));
}

void ValidateOperationTilePlanCoverage(const OperationTilePlan & plan) {
    PADDLE_ENFORCE_NOT_NULL(plan.source_op, ::common::errors::InvalidArgument("tile plan has no source operation"));
    PADDLE_ENFORCE_GT(plan.parallel_grid, 0U,
                      ::common::errors::InvalidArgument("tile plan parallel grid must be positive"));
    PADDLE_ENFORCE_GT(plan.tile_count, 0, ::common::errors::InvalidArgument("tile plan tile count must be positive"));
    PADDLE_ENFORCE_GT(plan.output_shape.size(), 0UL,
                      ::common::errors::InvalidArgument("tile plan output rank must be positive"));
    for (const auto extent : plan.output_shape) {
        PADDLE_ENFORCE_GT(extent, 0, ::common::errors::InvalidArgument("tile plan output extents must be positive"));
    }

    std::unordered_set<std::size_t> axes;
    int64_t                         product = 1;
    for (const auto & axis : plan.tile_axes) {
        PADDLE_ENFORCE_LT(
            axis.output_axis, plan.output_shape.size(),
            ::common::errors::InvalidArgument("tile plan axis {} is outside output rank", axis.output_axis));
        PADDLE_ENFORCE_EQ(
            axes.insert(axis.output_axis).second, true,
            ::common::errors::InvalidArgument("tile plan contains a duplicate output axis {}", axis.output_axis));
        PADDLE_ENFORCE_EQ(
            axis.full_extent, plan.output_shape[axis.output_axis],
            ::common::errors::InvalidArgument("tile plan axis {} has inconsistent full extent", axis.output_axis));
        PADDLE_ENFORCE_GT(axis.nominal_tile, 0,
                          ::common::errors::InvalidArgument("tile plan nominal tile must be positive"));
        PADDLE_ENFORCE_LE(axis.nominal_tile, axis.full_extent,
                          ::common::errors::InvalidArgument("tile plan nominal tile exceeds full extent"));
        PADDLE_ENFORCE_GT(axis.tile_count, 0,
                          ::common::errors::InvalidArgument("tile plan axis tile count must be positive"));
        PADDLE_ENFORCE_LE(product, std::numeric_limits<int64_t>::max() / axis.tile_count,
                          ::common::errors::InvalidArgument("tile plan tile-count product overflows"));
        product *= axis.tile_count;
    }
    PADDLE_ENFORCE_EQ(product, plan.tile_count,
                      ::common::errors::InvalidArgument("tile plan tile count does not match tile-grid product"));

    // The tile id is `iter * k + inner` (worker id times the parallel-loop
    // factor): the tile domain is k × num_threads, not the worker grid alone —
    // a k > 1 strategy legitimately produces tile_count > num_threads, with
    // tail tiles idling behind the `tile_id < tile_count` guard. This matches
    // BucketLower's own tile-domain check; the worker-grid-only bound was a
    // k = 1 era leftover that rejected every k > 1 plan.
    PADDLE_ENFORCE_LE(plan.tile_count, plan.parallel_loop_size * static_cast<int64_t>(plan.parallel_grid),
                      ::common::errors::InvalidArgument("tile plan tile count {} exceeds the tile domain {} (k={} x grid={})",
                                                        plan.tile_count,
                                                        plan.parallel_loop_size * static_cast<int64_t>(plan.parallel_grid),
                                                        plan.parallel_loop_size, plan.parallel_grid));
}

namespace {

std::string NormalizeBufferName(std::string name) {
    if (!name.empty() && name.front() == '_') {
        name.erase(name.begin());
    }
    return name;
}

std::string NormalizeStoreName(std::string name) {
    name                                     = NormalizeBufferName(std::move(name));
    constexpr const char * kReduceInitSuffix = "__reduce_init";
    if (name.size() >= std::char_traits<char>::length(kReduceInitSuffix) &&
        name.compare(name.size() - std::char_traits<char>::length(kReduceInitSuffix),
                     std::char_traits<char>::length(kReduceInitSuffix), kReduceInitSuffix) == 0) {
        name.erase(name.size() - std::char_traits<char>::length(kReduceInitSuffix));
    }
    return name;
}

common::cas_intervals_t MergeAccessIntervals(const ir::Expr &                expression,
                                             const common::cas_intervals_t & active_intervals) {
    auto intervals = common::CollectVarIntervalsOfExprs({ expression }, false);
    for (const auto & item : active_intervals) {
        auto it = intervals.find(item.first);
        if (it == intervals.end()) {
            intervals.emplace(item.first, item.second);
        } else {
            it->second = item.second;
        }
    }
    return intervals;
}

bool IsStructurallyNonNegative(const ir::Expr & expression) {
    if (expression.is_constant()) {
        return expression.as_int64() >= 0;
    }
    if (const auto * maximum = expression.As<ir::Max>()) {
        return IsStructurallyNonNegative(maximum->a()) || IsStructurallyNonNegative(maximum->b());
    }
    if (const auto * minimum = expression.As<ir::Min>()) {
        return IsStructurallyNonNegative(minimum->a()) && IsStructurallyNonNegative(minimum->b());
    }
    return false;
}

bool IsStructurallyBelow(const ir::Expr & expression, int64_t upper_bound) {
    if (expression.is_constant()) {
        return expression.as_int64() < upper_bound;
    }
    if (const auto * minimum = expression.As<ir::Min>()) {
        return IsStructurallyBelow(minimum->a(), upper_bound) || IsStructurallyBelow(minimum->b(), upper_bound);
    }
    if (const auto * maximum = expression.As<ir::Max>()) {
        return IsStructurallyBelow(maximum->a(), upper_bound) && IsStructurallyBelow(maximum->b(), upper_bound);
    }
    return false;
}

bool DependsOnVariable(const ir::Expr & expression, const std::string & name) {
    const auto vars = ir::ir_utils::CollectIRNodesInOrder(expression, [&](const ir::Expr * node) {
        const auto * var = node->As<ir::_Var_>();
        return var != nullptr && var->name == name;
    });
    return !vars.empty();
}

struct ActiveLoopBound {
    ir::Var  var;
    ir::Expr min;
    ir::Expr extent;
};

bool ProveBelowWithTailLoopBound(const ir::Expr &                     expression,
                                 const ir::Expr &                     extent,
                                 const common::cas_intervals_t &      intervals,
                                 const std::vector<ActiveLoopBound> & active_loops) {
    const auto vars = ir::ir_utils::CollectIRNodesInOrder(
        expression, [](const ir::Expr * node) { return node->As<ir::_Var_>() != nullptr; });
    std::unordered_set<std::string> visited;
    for (const auto & var_expr : vars) {
        const auto * var = var_expr.As<ir::_Var_>();
        if (var == nullptr || !visited.insert(var->name).second) {
            continue;
        }
        const auto loop = std::find_if(active_loops.begin(), active_loops.end(),
                                       [&](const auto & item) { return item.var->name == var->name; });
        if (loop == active_loops.end()) {
            continue;
        }
        const auto loop_min = optim::ArithSimplify(loop->min, ir::IndexExpr::OptLevel::kLevel4);
        if (!loop_min.is_constant() || loop_min.as_int64() != 0) {
            continue;
        }
        const auto   loop_extent = optim::ArithSimplify(loop->extent, ir::IndexExpr::OptLevel::kLevel4);
        const auto * tail        = loop_extent.As<ir::Min>();
        if (tail == nullptr) {
            continue;
        }
        ir::Expr step;
        ir::Expr remaining;
        if (tail->a().is_constant() && tail->a().as_int64() > 0) {
            step      = tail->a();
            remaining = tail->b();
        } else if (tail->b().is_constant() && tail->b().as_int64() > 0) {
            step      = tail->b();
            remaining = tail->a();
        } else {
            continue;
        }
        const auto index_without_local =
            optim::ArithSimplify(ir::Sub::Make(expression, var_expr), ir::IndexExpr::OptLevel::kLevel4);
        if (DependsOnVariable(index_without_local, var->name)) {
            continue;
        }
        const auto reconstructed =
            optim::ArithSimplify(ir::Add::Make(index_without_local, var_expr), ir::IndexExpr::OptLevel::kLevel4);
        if (!ir::ir_utils::IRCompare(reconstructed, expression)) {
            continue;
        }
        const auto remaining_vars = ir::ir_utils::CollectIRNodesInOrder(
            remaining, [](const ir::Expr * node) { return node->As<ir::_Var_>() != nullptr; });
        bool matches_micro_tail = false;
        for (const auto & micro_expr : remaining_vars) {
            const auto * micro_var = micro_expr.As<ir::_Var_>();
            if (micro_var == nullptr || micro_var->name.rfind("micro_", 0) != 0) {
                continue;
            }
            const auto micro_term =
                optim::ArithSimplify(ir::Mul::Make(micro_expr, step), ir::IndexExpr::OptLevel::kLevel4);
            const auto actual_extent =
                optim::ArithSimplify(ir::Add::Make(remaining, micro_term), ir::IndexExpr::OptLevel::kLevel4);
            const auto expected_base =
                optim::ArithSimplify(ir::Sub::Make(actual_extent, remaining), ir::IndexExpr::OptLevel::kLevel4);
            if (ir::ir_utils::IRCompare(index_without_local, expected_base)) {
                matches_micro_tail = true;
                break;
            }
        }
        if (!matches_micro_tail) {
            continue;
        }
        const auto covered_extent =
            optim::ArithSimplify(ir::Add::Make(index_without_local, remaining), ir::IndexExpr::OptLevel::kLevel4);
        const auto                         covered_intervals = MergeAccessIntervals(covered_extent, intervals);
        const common::SymbolicExprAnalyzer analyzer(covered_intervals);
        if (analyzer.ProveLE(covered_extent, extent).value_or(false) ||
            ir::ir_utils::IRCompare(covered_extent, extent)) {
            return true;
        }
    }
    return false;
}

void ValidatePhysicalIndex(const ir::Expr &                     index,
                           const ir::Expr &                     extent,
                           const std::string &                  tensor_name,
                           const common::cas_intervals_t &      active_intervals,
                           const std::vector<ActiveLoopBound> & active_loops) {
    PADDLE_ENFORCE_EQ(extent.is_constant(), true,
                      ::common::errors::InvalidArgument("scratch extent for {} is not static", tensor_name));
    PADDLE_ENFORCE_GE(extent.as_int64(), 0,
                      ::common::errors::InvalidArgument("scratch extent for {} is negative", tensor_name));
    const ir::Expr simplified = optim::ArithSimplify(index, ir::IndexExpr::OptLevel::kLevel4);
    if (!simplified.is_constant()) {
        const auto                         intervals = MergeAccessIntervals(simplified, active_intervals);
        const common::SymbolicExprAnalyzer analyzer(intervals);
        const bool                         non_negative =
            analyzer.ProveGE(simplified, ir::Expr(0)).value_or(false) || IsStructurallyNonNegative(simplified);
        const bool below_extent = analyzer.ProveLT(simplified, extent).value_or(false) ||
                                  IsStructurallyBelow(simplified, extent.as_int64()) ||
                                  ProveBelowWithTailLoopBound(simplified, extent, intervals, active_loops);
        PADDLE_ENFORCE_EQ(non_negative, true,
                          ::common::errors::InvalidArgument("cannot prove non-negative scratch index for {}: {}",
                                                            tensor_name, simplified));
        PADDLE_ENFORCE_EQ(below_extent, true,
                          ::common::errors::InvalidArgument("cannot prove scratch index bound for {}: {} < {}",
                                                            tensor_name, simplified, extent));
        return;
    }
    PADDLE_ENFORCE_GE(simplified.as_int64(), 0,
                      ::common::errors::InvalidArgument("scratch index for {} is negative", tensor_name));
    PADDLE_ENFORCE_LT(
        simplified.as_int64(), extent.as_int64(),
        ::common::errors::InvalidArgument("scratch index for {} exceeds its physical extent", tensor_name));
}

void ValidateScratchBounds(const ir::LoweredFunc & function) {
    if (function->temp_bufs.empty()) {
        return;
    }
    std::unordered_map<std::string, ir::Buffer> buffers;
    for (const auto & buffer : function->temp_bufs) {
        PADDLE_ENFORCE_NOT_NULL(buffer.get(), ::common::errors::InvalidArgument("null scratch buffer"));
        PADDLE_ENFORCE_EQ(buffer->elem_offset.is_constant(), true,
                          ::common::errors::InvalidArgument("scratch buffer {} has a symbolic offset", buffer->name));
        PADDLE_ENFORCE_EQ(buffer->elem_offset.as_int64(), 0,
                          ::common::errors::InvalidArgument("scratch buffer {} has a logical offset", buffer->name));
        for (const auto & extent : buffer->shape) {
            PADDLE_ENFORCE_EQ(
                extent.is_constant(), true,
                ::common::errors::InvalidArgument("scratch buffer {} has a symbolic extent", buffer->name));
            PADDLE_ENFORCE_GE(
                extent.as_int64(), 0,
                ::common::errors::InvalidArgument("scratch buffer {} has a negative extent", buffer->name));
        }
        buffers.emplace(buffer->name, buffer);
        buffers.emplace(NormalizeBufferName(buffer->name), buffer);
    }

    auto validate_tensor_access = [&](const ir::Expr & tensor_expr, const std::vector<ir::Expr> & indices,
                                      const common::cas_intervals_t &      intervals,
                                      const std::vector<ActiveLoopBound> & active_loops, const char * access_kind) {
        const auto * tensor = tensor_expr.as_tensor();
        if (tensor == nullptr) {
            return;
        }
        auto buffer_it = buffers.find(tensor->name);
        if (buffer_it == buffers.end()) {
            buffer_it = buffers.find(NormalizeBufferName(tensor->name));
        }
        if (buffer_it == buffers.end()) {
            return;
        }
        PADDLE_ENFORCE_EQ(
            indices.size(), buffer_it->second->shape.size(),
            ::common::errors::InvalidArgument("scratch {} rank mismatch for {}", access_kind, tensor->name));
        for (std::size_t axis = 0; axis < indices.size(); ++axis) {
            ValidatePhysicalIndex(indices[axis], buffer_it->second->shape[axis], tensor->name, intervals, active_loops);
        }
    };

    std::function<void(const ir::Expr &, const common::cas_intervals_t &, const std::vector<ActiveLoopBound> &)>
        validate_expr;
    validate_expr = [&](const ir::Expr & expression, const common::cas_intervals_t & intervals,
                        const std::vector<ActiveLoopBound> & active_loops) {
        const auto loads = ir::ir_utils::CollectIRNodesInOrder(
            expression, [](const ir::Expr * node) { return node->As<ir::Load>() != nullptr; });
        for (const auto & load_expr : loads) {
            const auto * load = load_expr.As<ir::Load>();
            validate_tensor_access(load->tensor, load->indices, intervals, active_loops, "load");
        }
    };

    std::function<void(const ir::stmt::BlockRef &, const common::cas_intervals_t &,
                       const std::vector<ActiveLoopBound> &)>
        visit_block;
    visit_block = [&](const ir::stmt::BlockRef & block, const common::cas_intervals_t & intervals,
                      const std::vector<ActiveLoopBound> & active_loops) {
        for (const auto & stmt : block->stmts()) {
            if (stmt.isa<ir::stmt::For>()) {
                const auto loop = stmt.as<ir::stmt::For>();
                const auto shadows_active_loop =
                    std::any_of(active_loops.begin(), active_loops.end(),
                                [&](const auto & active) { return active.var->name == loop->loop_var()->name; });
                PADDLE_ENFORCE_EQ(
                    shadows_active_loop, false,
                    ::common::errors::InvalidArgument("duplicate active loop variable {} in scratch-bound proof",
                                                      loop->loop_var()->name));
                auto       child         = MergeAccessIntervals(loop->min(), intervals);
                const auto extent_end    = ir::Sub::Make(ir::Add::Make(loop->min(), loop->extent()), ir::Expr(1));
                const auto loop_interval = common::CasInterval(loop->min(), extent_end);
                auto       loop_it       = child.find(loop->loop_var()->name);
                if (loop_it == child.end()) {
                    child.emplace(loop->loop_var()->name, loop_interval);
                } else {
                    loop_it->second = loop_interval;
                }
                auto child_loops = active_loops;
                child_loops.push_back(ActiveLoopBound{ loop->loop_var(), loop->min(), loop->extent() });
                visit_block(loop->body(), child, child_loops);
            } else if (stmt.isa<ir::stmt::IfThenElse>()) {
                const auto conditional = stmt.as<ir::stmt::IfThenElse>();
                validate_expr(conditional->condition(), intervals, active_loops);
                visit_block(conditional->true_case(), intervals, active_loops);
                if (conditional->false_case().defined()) {
                    visit_block(conditional->false_case(), intervals, active_loops);
                }
            } else if (stmt.isa<ir::stmt::Schedule>()) {
                visit_block(stmt.as<ir::stmt::Schedule>()->body(), intervals, active_loops);
            } else if (stmt.isa<ir::stmt::Store>()) {
                const auto store = stmt.as<ir::stmt::Store>();
                validate_tensor_access(store->tensor(), store->indices(), intervals, active_loops, "store");
                validate_expr(store->value(), intervals, active_loops);
            } else if (stmt.isa<ir::stmt::Let>()) {
                const auto let = stmt.as<ir::stmt::Let>();
                validate_expr(let->symbol(), intervals, active_loops);
                validate_expr(let->body(), intervals, active_loops);
            } else if (stmt.isa<ir::stmt::Evaluate>()) {
                validate_expr(stmt.as<ir::stmt::Evaluate>()->value(), intervals, active_loops);
            }
        }
    };
    visit_block(function->body_block, {}, {});
}

bool ContainsTileVariable(const ir::Expr & expr) {
    // The worker/tile variable is the `iter` loop var (ctx->program_id(0)); a
    // tiled axis's origin is `coord(iter) * tile_stride`, so it must reference
    // `iter`.
    const auto vars = ir::ir_utils::CollectIRNodesInOrder(expr, [](const ir::Expr * node) {
        const auto * var = node->As<ir::_Var_>();
        return var != nullptr && var->name == "iter";
    });
    return !vars.empty();
}


struct KernelWriteFacts {
    std::unordered_set<std::string> loop_names;
    std::unordered_set<std::string> written;
};

KernelWriteFacts CollectKernelWriteFacts(const ir::LoweredFunc & function) {
    KernelWriteFacts facts;
    std::function<void(const ir::stmt::BlockRef &)> visit_block;
    visit_block = [&](const ir::stmt::BlockRef & block) {
        if (!block.defined()) {
            return;
        }
        for (const auto & stmt : block->stmts()) {
            if (stmt.isa<ir::stmt::For>()) {
                const auto loop = stmt.as<ir::stmt::For>();
                facts.loop_names.insert(loop->loop_var()->name);
                visit_block(loop->body());
            } else if (stmt.isa<ir::stmt::IfThenElse>()) {
                const auto conditional = stmt.as<ir::stmt::IfThenElse>();
                visit_block(conditional->true_case());
                if (conditional->false_case().defined()) {
                    visit_block(conditional->false_case());
                }
            } else if (stmt.isa<ir::stmt::Evaluate>()) {
                // Kernel write: a spe.kernel ir::Call writes its write_args tensors
                // directly (no scalar Store). The kernel call owns its own
                // indexing, so there is no per-axis index/origin check here.
                const auto  eval = stmt.as<ir::stmt::Evaluate>();
                const auto *call = eval->value().As<ir::Call>();
                if (call != nullptr && call->attrs.count("spe.kernel") != 0) {
                    for (const auto & write : call->write_args) {
                        const auto *tensor = write.as_tensor();
                        if (tensor != nullptr) {
                            facts.written.insert(NormalizeStoreName(tensor->name));
                        }
                    }
                }
            } else {
                for (const auto & child : stmt->block_fields()) {
                    visit_block(child);
                }
            }
        }
    };
    visit_block(function->body_block);
    return facts;
}

void ValidateKernelWrites(const pir::TileOpLoweringMetadata & metadata, const ir::LoweredFunc & function,
                          std::optional<KernelWriteFacts> * facts) {
    if (metadata.tile_id_name.empty() || metadata.store_tensor_names.empty()) {
        return;
    }
    std::unordered_set<std::string> output_names;
    for (const auto & name : metadata.store_tensor_names) {
        output_names.insert(NormalizeStoreName(name));
    }
    // Metadata validation does not mutate the group IR. Collect its actual
    // writes once, at the first op that needs them, preserving error order and
    // the no-write fast path without deriving any facts from the metadata.
    if (!facts->has_value()) {
        *facts = CollectKernelWriteFacts(function);
    }
    const auto & written = facts->value().written;
    const bool found_tile_loop = facts->value().loop_names.count(metadata.tile_id_name) != 0;
    PADDLE_ENFORCE_EQ(found_tile_loop, true,
                      ::common::errors::InvalidArgument("missing operation tile loop {}", metadata.tile_id_name));
    for (const auto & name : output_names) {
        if (written.count(name) == 0UL) {
            std::string written_list;
            for (const auto & w : written) {
                written_list += (written_list.empty() ? "" : ", ") + w;
            }
            std::string expected_list;
            for (const auto & e : output_names) {
                expected_list += (expected_list.empty() ? "" : ", ") + e;
            }
            const std::string op_name = metadata.source_op != nullptr ? metadata.source_op->name() : "<null>";
            PADDLE_THROW(::common::errors::InvalidArgument(
                "output tensor '" + name + "' is not written by a spine-kernel call (op '" + op_name +
                "', tile loop '" + metadata.tile_id_name + "'); expected outputs [" + expected_list +
                "], kernel-written [" + written_list + "]"));
        }
    }
}


}  // namespace

void ValidateSpineTileLowering(const std::vector<::pir::Operation *> & compute_ops,
                               const SpineGroupLoweringResult &        lowered_group) {
    PADDLE_ENFORCE_EQ(compute_ops.size(), lowered_group.tile_ops.size(),
                      ::common::errors::InvalidArgument("tile metadata does not cover every group operation"));
    ValidateSpineGroupParallelStructure(lowered_group.device_func);

    std::optional<KernelWriteFacts> kernel_write_facts;
    for (std::size_t op_index = 0; op_index < compute_ops.size(); ++op_index) {
        const auto & metadata = lowered_group.tile_ops[op_index];
        PADDLE_ENFORCE_EQ(metadata.source_op, compute_ops[op_index],
                          ::common::errors::InvalidArgument("tile metadata operation order does not match group"));
        ValidateOperationTilePlanCoverage(metadata.plan);
        PADDLE_ENFORCE_EQ(metadata.tile_origins.size(), metadata.plan.output_shape.size(),
                          ::common::errors::InvalidArgument("tile origin rank does not match operation output"));
        PADDLE_ENFORCE_EQ(metadata.actual_extents.size(), metadata.plan.output_shape.size(),
                          ::common::errors::InvalidArgument("actual extent rank does not match operation output"));
        for (std::size_t axis = 0; axis < metadata.plan.output_shape.size(); ++axis) {
            const bool tiled = std::any_of(metadata.plan.tile_axes.begin(), metadata.plan.tile_axes.end(),
                                           [&](const auto & tile_axis) { return tile_axis.output_axis == axis; });
            if (!tiled) {
                PADDLE_ENFORCE_EQ(
                    metadata.tile_origins[axis], ir::Expr(0),
                    ::common::errors::InvalidArgument("untiled output axis {} has a non-zero origin", axis));
                PADDLE_ENFORCE_EQ(metadata.actual_extents[axis], ir::Expr(metadata.plan.output_shape[axis]),
                                  ::common::errors::InvalidArgument("untiled output axis {} changed extent", axis));
            } else {
                PADDLE_ENFORCE_EQ(ContainsTileVariable(metadata.tile_origins[axis]), true,
                                  ::common::errors::InvalidArgument("tiled output axis {} has no tile origin", axis));
            }
            if (metadata.actual_extents[axis].is_constant()) {
                PADDLE_ENFORCE_GT(metadata.actual_extents[axis].as_int64(), 0,
                                  ::common::errors::InvalidArgument("operation actual extent must be positive"));
            }
        }
        // Kernel-only lowering: each body is a spine-kernel call and the kernel
        // owns its reduction, so there is no per-stage reduction metadata to
        // check — only that every body kind is a kernel. The store check keys
        // on the op's EMPTY-BODY FACTS, not on a shape identity: an op that
        // can lower to an empty body (a zero-copy view / split / concat)
        // records no store tensor, while every other op MUST record at least
        // one (a real kernel, or a MATERIALIZING concat whose sections have no
        // producer to re-aim). An op outside the empty-body set with no
        // recorded store silently emits nothing — the dropped-write shape the
        // composer's zero-copy assertion would otherwise only catch later.
        const std::string op_name = metadata.source_op != nullptr ? metadata.source_op->name() : "<null>";
        PADDLE_ENFORCE_EQ(metadata.allows_empty_body || !metadata.store_tensor_names.empty(),
                          true,
                          ::common::errors::InvalidArgument(
                              "op '{}' records no store tensor but does not lower to an empty body; its tile body "
                              "would silently drop every write",
                              op_name));
        for (const auto & kind : metadata.body_kinds) {
            PADDLE_ENFORCE_EQ(kind, std::string("kernel"),
                              ::common::errors::InvalidArgument("tile body kind {} is not a kernel", kind));
        }
        ValidateKernelWrites(metadata, lowered_group.device_func, &kernel_write_facts);
    }
    ValidateScratchBounds(lowered_group.device_func);
}


namespace {

void VerifyWholeOperatorStorage(const std::vector<const SpineBufferView *> & inputs,
                                 const std::vector<const SpineBufferView *> & outputs) {
    const auto overlap = [](const SpineBufferView & a, const SpineBufferView & b) {
        return a.buffer_id == b.buffer_id && a.offset_bytes < b.offset_bytes + b.SpanBytes() &&
               b.offset_bytes < a.offset_bytes + a.SpanBytes();
    };
    for (size_t index = 0; index < outputs.size(); ++index) {
        const auto & output = *outputs[index];
        std::vector<std::pair<int64_t, int64_t>> axes;
        for (size_t axis = 0; axis < output.shape.size(); ++axis) {
            if (output.shape[axis] > 1) axes.emplace_back(output.strides_elements[axis], output.shape[axis]);
        }
        std::sort(axes.begin(), axes.end());
        int64_t span = 1;
        for (auto [stride, extent] : axes) {
            PADDLE_ENFORCE_GE(stride, span,
                              ::common::errors::InvalidArgument("whole-operator output elements may overlap"));
            PADDLE_ENFORCE_LE(extent - 1, (std::numeric_limits<int64_t>::max() - span) / stride,
                              ::common::errors::InvalidArgument("whole-operator output span overflows"));
            span += (extent - 1) * stride;
        }
        for (const auto * input : inputs) {
            PADDLE_ENFORCE_EQ(overlap(output, *input), false,
                              ::common::errors::InvalidArgument("whole-operator output aliases an input"));
        }
        for (size_t previous = 0; previous < index; ++previous) {
            PADDLE_ENFORCE_EQ(overlap(output, *outputs[previous]), false,
                              ::common::errors::InvalidArgument("whole-operator outputs overlap"));
        }
    }
}

// Bufferization deliberately binds boundary markers to full storage views.
// Unlike tiled groups, whole operators have no later window binding step, so
// prove here that those marker geometries are exactly the full logical views.
void VerifyWholeOperatorBoundary(const SpineGroupBufferInterface & interface,
                                  const SpineBufferizationResult & buffers,
                                  const ::pir::Operation & compute) {
    const auto require = [](bool condition, const char * message) {
        PADDLE_ENFORCE_EQ(condition, true, ::common::errors::InvalidArgument(message));
    };
    auto dispatch = const_cast<::pir::Operation *>(interface.dispatch)
                        ->dyn_cast<paddle::dialect::ParallelDispatchOp>();
    require(static_cast<bool>(dispatch), "whole-operator interface requires a parallel dispatch");
    auto * body = dispatch.body();
    require(body && !body->empty() && body->args_size() == dispatch.num_results() + 1 &&
                dispatch.num_results() == compute.num_results() &&
                interface.outputs.size() == dispatch.num_results(),
            "whole-operator boundary/result arity mismatch");
    auto yield = body->back().dyn_cast<::pir::YieldOp>();
    require(yield && yield.num_operands() == dispatch.num_results(),
            "whole-operator dispatch must yield all output destinations");
    const auto worker = body->arg(0);
    std::unordered_map<::pir::Value, uint32_t> destinations;
    for (uint32_t i = 0; i < dispatch.num_results(); ++i) {
        require(yield.operand_source(i) == body->arg(i + 1) &&
                    body->arg(i + 1).type() == dispatch.result(i).type() &&
                    interface.outputs[i] == dispatch.result(i),
                "whole-operator yield/output mapping differs from its buffer interface");
        destinations.emplace(body->arg(i + 1), i);
    }
    const auto geometry = [&](::pir::Value full, ::pir::Value part,
                                const std::vector<int64_t> & sizes, const std::vector<int64_t> & origin) {
        const auto type = full.type().dyn_cast<::pir::DenseTensorType>();
        require(type && full.type() == part.type(), "whole-operator boundary must preserve the full tensor type");
        const auto shape = ::common::vectorize(type.dims());
        require(sizes == shape && origin.size() == shape.size() &&
                    std::all_of(origin.begin(), origin.end(), [](int64_t value) { return value == 0; }),
                "whole-operator boundary requires full sizes and zero origin");
        require(buffers.Contains(full) && buffers.Contains(part) &&
                    buffers.ViewId(full) == buffers.ViewId(part) &&
                    buffers.View(buffers.ViewId(part)).shape == shape,
                "whole-operator boundary differs from its bufferized full view");
    };
    std::unordered_set<::pir::Value> captures, input_sources, inserted_outputs;
    bool saw_compute = false;
    for (auto & marker : *body) {
        if (&marker == &compute) {
            require(!saw_compute, "whole-operator compute appears more than once");
            saw_compute = true;
            for (auto input : compute.operands_source()) {
                if (!input) continue;
                require(captures.count(input) != 0, "whole-operator input must use a preceding full-view extract");
            }
        } else if (auto extract = marker.dyn_cast<paddle::dialect::ExtractTensorOp>()) {
            require(!saw_compute && extract.num_operands() == 2 && extract.num_results() == 1 &&
                        extract.operand_source(1) == worker,
                    "whole-operator extract has invalid ordering, arity or worker binding");
            const auto source = extract.operand_source(0);
            require(!source.defining_op() || source.defining_op()->GetParent() != body,
                    "whole-operator extract must capture external storage");
            geometry(source, extract.result(0), extract.sizes(), extract.origin());
            require(input_sources.insert(source).second, "whole-operator input has duplicate captures");
            captures.insert(extract.result(0));
            for (auto use = extract.result(0).use_begin(); use != extract.result(0).use_end(); ++use) {
                require(use->owner() == &compute, "whole-operator extract escapes its compute call");
            }
            require(!extract.result(0).use_empty(), "whole-operator extract is unused");
        } else if (auto insert = marker.dyn_cast<paddle::dialect::InsertTensorOp>()) {
            require(saw_compute && insert.num_operands() == 3 && insert.num_results() == 0 &&
                        insert.operand_source(1) == worker,
                    "whole-operator insert has invalid ordering, arity or worker binding");
            const auto destination = destinations.find(insert.operand_source(0));
            require(destination != destinations.end(), "whole-operator insert has an unknown destination");
            const auto output = insert.operand_source(2);
            require(output == compute.result(destination->second) && inserted_outputs.insert(output).second,
                    "whole-operator result must map to exactly one ordered output destination");
            const auto full = dispatch.result(destination->second);
            geometry(full, output, insert.sizes(), insert.origin());
            const auto mapped = interface.output_full_values.find(output);
            require(mapped != interface.output_full_values.end() && mapped->second == full,
                    "whole-operator insert differs from its frozen output mapping");
        } else {
            require(&marker == yield.operation(), "unexpected operation inside whole-operator dispatch");
        }
    }
    require(saw_compute && inserted_outputs.size() == compute.num_results() &&
                interface.output_full_values.size() == compute.num_results() &&
                input_sources.size() == interface.inputs.size(),
            "whole-operator boundary does not cover its complete buffer interface");
    for (auto input : interface.inputs) {
        require(input_sources.count(input) != 0, "whole-operator input mapping differs from its buffer interface");
    }
}

SpineGroupLoweringResult LowerWholeOperatorGroup(const SpineGroupBufferInterface & interface,
                                                 const SpineBufferizationResult & buffers,
                                                 uint32_t num_threads, size_t group_index,
                                                 int64_t operator_ordinal) {
    PADDLE_ENFORCE_EQ(interface.compute_ops.size(), 1UL,
                      ::common::errors::InvalidArgument("whole-operator dispatch must contain one compute op"));
    const auto * op = interface.compute_ops.front();
    ValidateWholeOperator(*op);
    VerifyWholeOperatorBoundary(interface, buffers, *op);
    PADDLE_ENFORCE_EQ(buffers.Copies(op).empty(), true,
                      ::common::errors::InvalidArgument("whole-operator group has unexpected materialization copies"));
    std::vector<const SpineBufferView *> inputs, outputs;
    for (auto value : op->operands_source()) {
        if (value) inputs.push_back(&buffers.View(buffers.ViewId(value)));
    }
    for (auto value : op->results()) outputs.push_back(&buffers.View(buffers.ViewId(value)));
    VerifyWholeOperatorStorage(inputs, outputs);
    const std::string prefix = "operator_group_" + std::to_string(group_index);
    auto body = BuildWholeOperatorCallBody(*op, inputs, outputs, prefix, operator_ordinal);
    ir::Var worker(prefix + "_worker", common::Int(32));
    const ir::stmt::For loop(worker, ir::Expr(0), ir::Expr(static_cast<int64_t>(num_threads)),
                             ir::ForType::Parallel, ir::DeviceAPI::Host, body);
    std::vector<ir::Argument> arguments;
    std::unordered_map<std::string, size_t> slots;
    SpineGroupLoweringResult lowered;
    const auto add = [&](const SpineBufferView & view, bool output) {
        const auto name = view.tensor->buffer->name;
        const auto [it, inserted] = slots.emplace(name, arguments.size());
        if (inserted) {
            arguments.emplace_back(view.tensor->buffer, output ? ir::Argument::IO::kOutput : ir::Argument::IO::kInput);
            lowered.argument_values.emplace_back(view.tensor->name, view.value);
        } else if (output) {
            arguments[it->second].io = ir::Argument::IO::kOutput;
        }
    };
    for (const auto * view : inputs) add(*view, false);
    for (const auto * view : outputs) add(*view, true);
    lowered.group_index = group_index;
    lowered.inputs = interface.inputs;
    lowered.outputs = interface.outputs;
    lowered.predicate = lowered.device_predicate = ir::Expr(true);
    lowered.device_func = ir::_LoweredFunc_::Make(prefix, arguments, ir::stmt::BlockRef({loop}));
    lowered.device_func->body = ir::ConvertStmtBlockToExprBlock(lowered.device_func->body_block);
    lowered.funcs.predicate2funcs.emplace_back(lowered.device_predicate, lowered.device_func, 0);
    lowered.is_zero_copy = false;
    ValidateSpineGroupParallelStructure(lowered.device_func);
    return lowered;
}

}  // namespace

SpineGroupLoweringResult SpineGroupLoweringDriver::LowerOneGroup(std::size_t index,
                                                                      const SpineGroupBufferInterface & interface,
                                                                      const SpineBufferizationResult & buffers,
                                                                      const SpineValueNames &          names,
                                                                      int64_t operator_ordinal) const {
    // ONE lowerer per group. Every Set* state lives on it, so nothing has to be
    // reset between groups and no "forgot to reset" hazard exists. Its axis-role
    // and value→name tables are BORROWED — from this driver and from the
    // caller's serial prefix — and both outlive the lowerer.
    pir::SpineOpLowererImpl op_lowerer(target_, num_threads_, buffers);
    op_lowerer.SetAxisRoleMap(&axis_role_map_);
    op_lowerer.SetValueNames(&names);
    auto * op = const_cast<::pir::Operation *>(interface.dispatch);
    auto pd = op->dyn_cast<paddle::dialect::ParallelDispatchOp>();
    const auto & compute_ops = interface.compute_ops;
    const auto & inputs = interface.inputs;
    const auto & outputs = interface.outputs;
    const auto & output_full_values = interface.output_full_values;
    if (const auto kind = op->attribute("execution_kind")) {
        PADDLE_ENFORCE_EQ(kind.isa<::pir::StrAttribute>() &&
                              kind.dyn_cast<::pir::StrAttribute>().AsString() == "whole_operator", true,
                          ::common::errors::InvalidArgument("unknown group execution kind"));
        PADDLE_ENFORCE_EQ(pd.num_threads(), num_threads_,
                          ::common::errors::InvalidArgument("whole-operator worker grid differs from region"));
        // A mandatory singleton: its own boundary contract, its own result.
        PADDLE_ENFORCE_GE(operator_ordinal, 0,
                          ::common::errors::InvalidArgument("whole-operator group has no site ordinal"));
        return LowerWholeOperatorGroup(interface, buffers, num_threads_, index, operator_ordinal);
    }

    auto group = std::make_shared<pir::OpLoweringGroup>(
        compute_ops, "spine_group_" + std::to_string(index), nullptr);
    group->mut_output_values() = outputs;
    // Scratch capacities are static group-window facts. Existing symbolic
    // analysis remains available for dynamic groups and integer data payloads;
    // avoid eagerly querying specialized values without inference entries.
    const bool group_has_dynamic_dim = [&compute_ops] {
        for (auto * op : compute_ops) {
            for (uint32_t i = 0; i < op->num_results(); ++i) {
                const auto type = op->result(i).type().dyn_cast<paddle::dialect::DenseTensorType>();
                if (type && ::common::contain_unknown_dim(type.dims())) {
                    return true;
                }
            }
        }
        return false;
    }();
    if (group_has_dynamic_dim) {
        dialect::ir::details::UpdateGroupShapeOrDataExprs(group);
    }

    // The tile decision lives in the IR: read the group's canonical output
    // tile straight off `pd_op.parallel_dispatch`'s parallel_tile_sizes attr.
    // BucketLower replays member plans once to derive all physical windows.
    op_lowerer.SetNumThreads(pd.num_threads());
    PADDLE_ENFORCE_EQ(op->HasAttribute("parallel_loop_size"), true,
                      ::common::errors::InvalidArgument("parallel_dispatch is missing parallel_loop_size"));
    PADDLE_ENFORCE_EQ(op->HasAttribute("schedule_budget"), true,
                      ::common::errors::InvalidArgument("parallel_dispatch is missing schedule_budget"));
    PADDLE_ENFORCE_EQ(op->HasAttribute("prepare_capacity"), true,
                      ::common::errors::InvalidArgument("parallel_dispatch is missing prepare_capacity"));
    const int64_t parallel_loop_size =
        op->attribute("parallel_loop_size").dyn_cast<::pir::Int64Attribute>().data();
    const auto schedule_budget_attr = op->attribute("schedule_budget").dyn_cast<::pir::Int64Attribute>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(schedule_budget_attr), true,
                      ::common::errors::InvalidArgument("schedule_budget attribute is not int64"));
    const int64_t schedule_budget = schedule_budget_attr.data();
    const int64_t capacity = MakeTargetCapabilities(target_).PerCoreTcmBytes();
    PADDLE_ENFORCE_GE(schedule_budget, 0,
                      ::common::errors::InvalidArgument("schedule_budget must be nonnegative"));
    PADDLE_ENFORCE_LE(schedule_budget, capacity,
                      ::common::errors::InvalidArgument("schedule_budget exceeds target capacity"));
    const int64_t prepare_capacity = op->attribute("prepare_capacity").dyn_cast<::pir::Int64Attribute>().data();
    op_lowerer.SetParallelLoopSize(parallel_loop_size);
    op_lowerer.SetScheduleBudget(static_cast<std::size_t>(schedule_budget));
    op_lowerer.SetOperationScheduleBudgets(DecodeOperationScheduleBudgets(*op, compute_ops, capacity));
    op_lowerer.SetPrepareCapacity(static_cast<std::size_t>(prepare_capacity));
    // §2.1: replay the search's converged per-op loop-schedule decisions.
    // Each stamped budget is its operation's solver headroom, so
    // the declarer-side staging rules (weight_full_fits) also agree.
    {
        auto external = cinn::hlir::framework::DecodeLoopSchedules(*op, compute_ops);
        std::unordered_map<const ::pir::Operation *, cinn::hlir::spe::LoopScheduleDecision> keyed;
        for (auto & [op_key, decision] : external) {
            keyed.emplace(op_key, std::move(decision));
        }
        op_lowerer.SetExternalLoopSchedules(std::move(keyed));
    }
    // The window ops' feature plans ride the SAME attribute (trailing
    // source/staging fields); replay them so the lowering emits exactly the
    // variant the search priced.
    op_lowerer.SetExternalFeaturePlans(cinn::hlir::framework::DecodeFeaturePlans(*op, compute_ops));
    op_lowerer.SetParallelTileSizes(pd.parallel_tile_sizes());
    // `parallel_tile_sizes` is the group.outputs[0] producer's nominal tile,
    // so the canonical full shape for the tile plan must come from the SAME
    // output (outputs[0] = pd.result(0)), not an arbitrary map entry.
    op_lowerer.SetOutputFullValues(output_full_values, outputs.empty() ? ::pir::Value() : outputs[0]);
    auto funcs = op_lowerer.BucketLower(group);
    PADDLE_ENFORCE_EQ(funcs.predicate2funcs.size(), 1UL,
                      ::common::errors::InvalidArgument(
                          "SpineGroupLoweringDriver requires exactly one device function for group {}, got {}",
                          index, funcs.predicate2funcs.size()));

    SpineGroupLoweringResult lowered;
    lowered.group_index      = index;
    lowered.inputs           = inputs;
    lowered.outputs          = outputs;
    lowered.device_predicate = std::get<0>(funcs.predicate2funcs.front());
    lowered.predicate        = lowered.device_predicate;
    lowered.device_func      = std::get<1>(funcs.predicate2funcs.front());
    lowered.funcs            = std::move(funcs);
    for (auto value : inputs) {
        lowered.argument_values.emplace_back(op_lowerer.ValueName(value), value);
    }
    for (auto value : outputs) {
        lowered.argument_values.emplace_back(op_lowerer.ValueName(value), value);
    }
    lowered.tile_ops = op_lowerer.GetTileOpMetadata();
    // Report the per-worker peak from the same layout that stamps physical
    // byte offsets, after the pass manager's Expr-to-Stmt conversion.
    class ValidateGroupPass final : public optim::FuncPass {
      public:
        ValidateGroupPass(const std::vector<::pir::Operation *> & ops, const SpineGroupLoweringResult & result)
            : FuncPass("validate_spine_group"), ops_(ops), result_(result) {}
        optim::LogicalResult Run(ir::LoweredFunc) override {
            ValidateSpineTileLowering(ops_, result_);
            return optim::LogicalResult::success();
        }
      private:
        const std::vector<::pir::Operation *> & ops_;
        const SpineGroupLoweringResult & result_;
    };
    std::optional<SpmdAllocationPlan> approved_layout;
    optim::FuncPassManager alloc_pm;
    alloc_pm.AddPass(optim::CreatePointwiseExecutionPass(MakeTargetCapabilities(target_), buffers, &approved_layout));
    alloc_pm.AddPass(std::make_unique<ValidateGroupPass>(compute_ops, lowered));
    alloc_pm.AddPass(optim::CreateSpmdAllocTempBuffersPass(&lowered.local_scratch_bytes, &approved_layout));
    alloc_pm.Run(lowered.device_func);

    // Classify the complete post-allocation body, including prepare, copies
    // and scalar effects. The execution planner owns all synchronization.
    lowered.is_zero_copy = pir::SpineOpLowererImpl::LoweredBodyIsEmpty(lowered.device_func);

    return lowered;
}

SpineGroupLoweringResults SpineGroupLoweringDriver::Run(const ::pir::Program * program,
                                                        const SpineBufferizationResult & buffers,
                                                        const SpineValueNames &          names) const {
    PADDLE_ENFORCE_NOT_NULL(program,
                            ::common::errors::InvalidArgument("SpineGroupLoweringDriver::Run requires a program"));
    const auto & interfaces = buffers.groups();
    PADDLE_ENFORCE_GT(interfaces.size(), 0UL,
                      ::common::errors::InvalidArgument("SpineGroupLoweringDriver::Run has no bufferized group"));

    // One task per group, in program order. A task writes ONLY its own slot, so
    // which worker runs it cannot influence the result and the group->result
    // association is fixed by the index — the composer's `groups[i].group_index
    // == i` invariant then holds by construction.
    // Whole-operator site ordinals are assigned HERE, serially and in program
    // order, before the parallel fan-out. The ordinal is the call site's identity
    // in the generated unit (context slot index, Forward local name, site count
    // check), so it must not depend on which worker lowers which group.
    std::vector<int64_t> operator_ordinals(interfaces.size(), -1);
    int64_t              next_operator_ordinal = 0;
    for (std::size_t index = 0; index < interfaces.size(); ++index) {
        const auto * dispatch = interfaces[index].dispatch;
        const auto   kind     = dispatch != nullptr ? dispatch->attribute("execution_kind") : ::pir::Attribute();
        if (kind && kind.isa<::pir::StrAttribute>() &&
            kind.dyn_cast<::pir::StrAttribute>().AsString() == "whole_operator") {
            operator_ordinals[index] = next_operator_ordinal++;
        }
    }
    std::vector<SpineGroupLoweringResult> groups(interfaces.size());
    const auto                            fanout_start = std::chrono::steady_clock::now();
    utils::ParallelFor(pool_, interfaces.size(), [&](std::size_t index) {
        groups[index] = LowerOneGroup(index, interfaces[index], buffers, names, operator_ordinals[index]);
    });
    VLOG(3) << "spine_group_lowering groups=" << interfaces.size()
            << " pool_workers=" << (pool_ != nullptr ? pool_->size() : 0) << " ms="
            << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - fanout_start)
                   .count();

    SpineGroupLoweringResults result;
    result.groups = std::move(groups);

    // Stage-7b: lower the init region (pd_op.module_init) into the standalone
    // `spine_init` function. There is exactly ONE such region, so it stays
    // serial and writes the single `init_func` slot; it gets its own lowerer
    // because the per-group ones live only inside the fan-out above. The pack
    // ops inside go through the SAME `spe::LowerOp` dispatch as the forward path
    // (Conv2dMmt4dPackWeightOp → spe_conv2d_mmt4d_pack_weight), so the pack
    // geometry lives in the init function's ir::Call — CodeGenCSpine recognizes
    // `spine_init` by name and emits SpineTileCompilerInit straight from it (no
    // side-channel).
    pir::SpineOpLowererImpl init_lowerer(target_, num_threads_, buffers);
    init_lowerer.SetAxisRoleMap(&axis_role_map_);
    init_lowerer.SetValueNames(&names);
    for (auto it = program->block()->begin(); it != program->block()->end(); ++it) {
        auto * op = &(*it);
        if (!op->isa<paddle::dialect::ModuleInitOp>()) {
            continue;
        }
        PADDLE_ENFORCE_EQ(result.init_func.defined(), false,
                          ::common::errors::InvalidArgument("multiple pd_op.module_init regions are not supported"));
        result.init_func = init_lowerer.LowerInit(op, &result.init_argument_values);
    }
    return result;
}


}  // namespace cinn::hlir::framework
