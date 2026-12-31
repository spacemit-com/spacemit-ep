// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.h"

#include "paddle/cinn/hlir/framework/op.h"
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/framework/spine_fusion_search.h"
#include "paddle/cinn/hlir/framework/spine_group_window_plan.h"
#include "paddle/cinn/hlir/framework/spine_loop_schedule_analysis.h"
#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"
#include "paddle/cinn/hlir/framework/spmd_temp_buffer_analysis.h"
#include "paddle/cinn/hlir/framework/spmd_temp_buffer_interface.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/spe/loop_schedule.h"
#include "paddle/cinn/utils/task_pool.h"
#include "paddle/cinn/operator_fusion/fusion_tracker/tracker.h"
#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/builtin_type_interfaces.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_dialect.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"

namespace cinn::dialect::ir {
namespace {

using ::pir::Operation;
using ::pir::Value;

void ValidateStaticValue(const Value & value, const Operation * owner) {
    if (!value || !value.type()) {
        return;
    }
    const auto tensor_type = value.type().dyn_cast<::pir::DenseTensorType>();
    if (!tensor_type) {
        return;
    }
    PADDLE_ENFORCE_EQ(::common::contain_unknown_dim(tensor_type.dims()), false,
                      ::common::errors::InvalidArgument("RunGroupCluster only supports static tensor shapes; "
                                                        "operation {} has an unknown dimension",
                                                        owner == nullptr ? "<graph input>" : owner->name()));
}

void ValidateStaticShapes(const std::vector<Operation *> & ops, const std::vector<Value> & graph_outputs) {
    for (const auto * op : ops) {
        PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("RunGroupCluster received a null operation"));
        for (const auto & operand : op->operands_source()) {
            ValidateStaticValue(operand, op);
        }
        for (const auto & result : op->results()) {
            ValidateStaticValue(result, op);
        }
    }
    for (const auto & output : graph_outputs) {
        ValidateStaticValue(output, output ? output.defining_op() : nullptr);
    }
}

std::vector<Operation *> CollectTopLevelOps(::pir::Program * program) {
    PADDLE_ENFORCE_NOT_NULL(program, ::common::errors::InvalidArgument("RunGroupCluster requires a non-null PIR program"));
    std::vector<Operation *> ops;
    for (auto it = program->block()->begin(); it != program->block()->end(); ++it) {
        auto * op = &(*it);
        // Skip the terminator, init-phase carriers, any already-materialized
        // parallel region, and scalar-constant pd_op.full ops (relu/clip min/max
        // bounds). A full never participates in grouping: it carries no tile
        // ownership and is folded into its consumer at lowering via its "value"
        // attribute. View shape literals already reside in the consumer attributes.
        if (op->name() != "cf.yield" && op->name() != "pd_op.module_init" &&
            op->name() != "pd_op.parallel_dispatch" && !::cinn::hlir::framework::pir::CompatibleInfo::IsMetadataOnlyOp(*op)) {
            ops.push_back(op);
        }
    }
    PADDLE_ENFORCE_GT(ops.size(), 0UL, ::common::errors::InvalidArgument("RunGroupCluster cannot cluster an empty PIR program"));
    return ops;
}

int64_t GroupChannelAlignment(const std::vector<Operation *> & ops) {
    int64_t alignment = 1;
    for (const auto * op : ops) {
        if (!op->HasAttribute("nb") || op->name() == "pd_op.matmul_mmt4d") {
            continue;
        }
        const auto attr = op->attribute("nb");
        int64_t    nb   = 0;
        if (attr.isa<::pir::Int32Attribute>()) {
            nb = attr.dyn_cast<::pir::Int32Attribute>().data();
        } else if (attr.isa<::pir::Int64Attribute>()) {
            nb = attr.dyn_cast<::pir::Int64Attribute>().data();
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("operation '%s' has a non-integer nb attribute",
                                                            op->name().c_str()));
        }
        PADDLE_ENFORCE_GT(nb, 0, ::common::errors::InvalidArgument("operation '%s' has non-positive nb=%lld",
                                                                   op->name().c_str(), nb));
        int64_t member_align = nb;
        if (const auto gdw = op->dyn_cast<::paddle::dialect::Conv2dGdwOp>()) {
            const int64_t mult = gdw.multiplier();
            PADDLE_ENFORCE_GT(mult, 0, ::common::errors::InvalidArgument("conv2d_gdw multiplier must be positive"));
            PADDLE_ENFORCE_LE(member_align, std::numeric_limits<int64_t>::max() / mult,
                              ::common::errors::InvalidArgument("group channel alignment overflows int64"));
            member_align *= mult;
        }
        const int64_t divisor = std::gcd(alignment, member_align);
        PADDLE_ENFORCE_LE(alignment / divisor, std::numeric_limits<int64_t>::max() / member_align,
                          ::common::errors::InvalidArgument("group channel alignment overflows int64"));
        alignment = alignment / divisor * member_align;
    }
    return alignment;
}

std::vector<Operation *> SortAndUniqueByProgramOrder(const std::vector<Operation *> &                     candidates,
                                                     const std::unordered_map<Operation *, std::size_t> & order) {
    std::vector<Operation *> result = candidates;
    std::sort(result.begin(), result.end(),
              [&order](Operation * lhs, Operation * rhs) { return order.at(lhs) < order.at(rhs); });
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

// Lowering shares one element-space tile origin across all DDR outputs.
// Internal scratch may use affine/halo mappings, but escaping outputs have no
// per-output coordinate transform. Compare only axes that are actually split:
// different untiled channel counts remain legal.
bool HasCompatibleBoundaryTileDomain(
    const cinn::hlir::framework::OperationTilePlan & anchor,
    const cinn::hlir::framework::OperationTilePlan & member,
    const std::vector<::paddle::dialect::AxisRole> & anchor_roles,
    const std::vector<::paddle::dialect::AxisRole> & member_roles) {
    PADDLE_ENFORCE_EQ(anchor_roles.size(), anchor.output_shape.size(),
                      ::common::errors::InvalidArgument("boundary anchor axis-role rank mismatch"));
    PADDLE_ENFORCE_EQ(member_roles.size(), member.output_shape.size(),
                      ::common::errors::InvalidArgument("boundary member axis-role rank mismatch"));
    if (anchor.output_shape.size() != member.output_shape.size() || anchor.parallel_grid != member.parallel_grid ||
        anchor.parallel_loop_size != member.parallel_loop_size || anchor.tile_count != member.tile_count ||
        anchor.tile_axes.size() != member.tile_axes.size()) {
        return false;
    }
    for (std::size_t i = 0; i < anchor.tile_axes.size(); ++i) {
        const auto & lhs = anchor.tile_axes[i];
        const auto & rhs = member.tile_axes[i];
        if (std::tie(lhs.output_axis, lhs.full_extent, lhs.nominal_tile, lhs.tile_count) !=
                std::tie(rhs.output_axis, rhs.full_extent, rhs.nominal_tile, rhs.tile_count) ||
            anchor_roles.at(lhs.output_axis) != member_roles.at(rhs.output_axis)) {
            return false;
        }
    }
    return true;
}

// Attribute-only producers carry no tile ownership or DDR boundary input.
bool IsConstantOperand(const Operation & op) {
    return ::cinn::hlir::framework::pir::CompatibleInfo::IsMetadataOnlyOp(op);
}

// ONE caliber for "is this operand tensor traffic": a null optional slot (an
// absent bias / clip bound) and the scalar-constant producers carry no bytes
// and no tile ownership. Every operand walk in this pass — the predecessor
// graph, the group-input collection, the cost accounting — filters through
// this predicate instead of re-deriving its own rule (the cost walk used to
// feed null / full operands straight into GetValueShape and die there).
bool IsTensorOperand(const Value & operand) {
    if (!operand) {
        return false;
    }
    const auto * producer = operand.defining_op();
    return producer == nullptr || !IsConstantOperand(*producer);
}

// Constants materialized by module_init are shared DDR values, but every
// worker that executes a group stages/reads its own copy. Activations and group
// outputs, in contrast, are partitioned across workers and contribute one
// system-total tensor traversal. Keep those two traffic calibers explicit.
bool IsReplicatedConstant(const Value & value) {
    const auto * producer = value ? value.defining_op() : nullptr;
    return producer != nullptr &&
           (IsConstantOperand(*producer) || producer->name() == "pd_op.module_init");
}

// Atomic ops (transpose / reshape / flatten) must occupy their own
// group and run untiled on a single worker. They are sync boundaries: the
// downstream op reads its own tensor layout without reverse-mapping the
// producer's perm / rank change.
bool IsWholeOperator(const Operation & op) {
    const auto * spec = cinn::hlir::framework::FindOperatorCallSpec(op.name());
    return spec && spec->execution == cinn::hlir::framework::GroupExecutionKind::kWholeOperator;
}

bool ForbidsGroupMerge(const Operation & op) {
    auto * iface = cinn::hlir::framework::GetSpmdParallelInterface(
        cinn::hlir::framework::pir::CompatibleInfo::OpName(op));
    return iface != nullptr && iface->ForbidsGroupMerge();
}

// RULE: a LAYOUT-CHANGING op (permute_single_axis) may not be APPENDED to a
// group either — its input must be a group boundary tensor.
//
// The halo analysis hands every consumer its output tile in the GROUP GRID's
// axis order; a layout-changing consumer re-interprets that tile in its OWN
// output layout, so its PropagateInputTiles produces a garbage input tile (an
// inception_resnet_v2 group [pool s2, conv1x1 x3, permute] widened the pool's
// 9-row scratch by a phantom 26-row halo = the whole 35-row plane, and the
// cross-check failed loud). Anchored as its own group the permute reads a
// materialised boundary instead. A permute that STARTS a group (the stem
// [permute, conv]) stays legal: its scratch tile is then derived by the
// consumer's propagation, which speaks the producer's layout.
bool RequiresBoundaryFeatureInput(const Operation & op) {
    auto * iface = cinn::hlir::framework::GetSpmdParallelInterface(
        cinn::hlir::framework::pir::CompatibleInfo::OpName(op));
    return iface != nullptr && iface->RequiresBoundaryFeatureInput(op);
}

template <typename T> void AppendUnique(std::vector<T> * values, std::unordered_set<T> * seen, const T & value) {
    if (seen->insert(value).second) {
        values->push_back(value);
    }
}

// Single SPINE_DISABLE_HALO lever for BOTH the search scoring and the
// materialization path (they must flip together — a score computed with halo
// while materialization skips widening, or the reverse, silently prices a
// different group than it emits). Read once, cached: getenv is not free and the
// score lambda runs per candidate.
bool HaloDisabled() {
    static const bool disabled = std::getenv("SPINE_DISABLE_HALO") != nullptr;
    return disabled;
}

std::vector<int64_t> GetValueShape(const Value & value) {
    const auto tensor_type = value.type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(tensor_type), true,
                      ::common::errors::InvalidArgument("group boundary value must be a dense tensor"));
    return ::common::vectorize<int64_t>(tensor_type.dims());
}

// The channel tile ALIGNMENT every grouped member of a candidate group needs,
// or 0 when no member is grouped.
//
// The rule is "a tile's channel window is a whole number of groups for EVERY
// grouped member", and the least common multiple is exactly that: with the
// alignment a multiple of each member's own per-group extent, every tile (the
// tail one included) covers whole groups of every member. Two members with
// DIFFERENT per-group counts therefore still fuse -- the aggregate is their
// lcm, not an error, because each member's lowering runs its own group loop
// over its own groups inside the shared window (see conv_group.h).
//
// The extent is a GROUP-level fact rather than a per-op one: the tile is one
// rectangle over the group's output, so members must tile the channel axis
// identically, and this single number is what makes them.
int64_t GroupChannelExtent(const std::vector<Operation *> & ops) {
    int64_t extent = 0;
    for (const auto * op : ops) {
        if (cinn::hlir::framework::ReadOperationConvGroup(*op) <= 1) {
            continue;
        }
        const auto roles = op->dyn_cast<::paddle::dialect::AxisRoleInterface>()
                               ? op->dyn_cast<::paddle::dialect::AxisRoleInterface>().OutputRoles(
                                     const_cast<Operation *>(op))
                               : std::vector<::paddle::dialect::AxisRole>{};
        if (roles.empty()) {
            continue;
        }
        const auto    shape         = GetValueShape(op->result(0));
        const int64_t member_extent = cinn::hlir::framework::DeriveChannelGroupExtent(*op, shape, roles);
        if (extent == 0) {
            extent = member_extent;
            continue;
        }
        if (extent == member_extent) {
            continue;
        }
        // Different per-group counts in ONE group: legal, and the alignment is
        // their lcm (see the comment above). Worth a VLOG because it is the
        // case a reader would expect to be rejected.
        VLOG(1) << "fusion group mixes per-group channel extents " << extent << " and " << member_extent << " ('"
                << op->name() << "'); the tile alignment takes their lcm";
        const int64_t divisor = std::gcd(extent, member_extent);
        PADDLE_ENFORCE_LE(extent / divisor, std::numeric_limits<int64_t>::max() / member_extent,
                          ::common::errors::InvalidArgument("group channel extent overflows int64"));
        extent = extent / divisor * member_extent;
    }
    return extent;
}

// The channel tile alignment of a candidate group: the existing per-op `nb`
// alignment, widened by every grouped conv's per-group channel extent so that a
// channel tile is always a WHOLE number of groups. Without the second term a
// tile could straddle a group boundary and one kernel call would read two
// groups' weights with a single activation window.
int64_t GroupChannelTileAlignment(const std::vector<Operation *> & ops) {
    int64_t alignment = GroupChannelAlignment(ops);
    const int64_t group_extent = GroupChannelExtent(ops);
    if (group_extent <= 0) {
        return alignment;
    }
    const int64_t divisor = std::gcd(alignment, group_extent);
    PADDLE_ENFORCE_LE(alignment / divisor, std::numeric_limits<int64_t>::max() / group_extent,
                      ::common::errors::InvalidArgument("group channel alignment overflows int64"));
    return alignment / divisor * group_extent;
}

int64_t GetValueElemBytes(const Value & value) {
    const auto tensor_type = value.type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(tensor_type), true,
                      ::common::errors::InvalidArgument("cost value must be a dense tensor"));
    // Element size comes from the single dtype→bytes table (ConvertIRType), not
    // a hand-written if-chain over dtype tags.
    return cinn::hlir::framework::pir::CompatibleInfo::ConvertIRType(tensor_type.dtype()).bytes();
}

// Whether `value` escapes the member set: it is a graph output or has any
// consumer outside the set. The append candidate is passed as a member — a
// result whose only outside consumer is the candidate itself stays internal.
bool EscapesGroup(const Value &                                 value,
                  const std::unordered_set<const Operation *> & members,
                  const std::unordered_set<Value> &             graph_outputs) {
    if (!value) {
        return false;
    }
    if (graph_outputs.count(value) != 0) {
        return true;
    }
    for (auto use = value.use_begin(); use != value.use_end(); ++use) {
        if (members.count(use->owner()) == 0) {
            return true;
        }
    }
    return false;
}

}  // namespace

// The search's converged decision for one group, frozen before any PIR is
// built. The materialization (and nothing else) consumes this struct: ops in
// program order, the frozen tile plans / loop-schedule decisions / feature
// plans, the strategy scalars, and the DDR boundary outputs. Immutable by
// construction — built once from the search result, verified, then only read.
struct GroupPlan {
    std::vector<Operation *> ops;  // program order
    std::vector<Value>       outputs;  // DDR boundary values (see the builder note)
    bool                     atomic{ false };  // single-worker (untiled) group
    bool                     whole_operator{ false };  // operator owns worker partitioning
    cinn::hlir::framework::TileSlicingOrder slicing_order{
        cinn::hlir::framework::TileSlicingOrder::kSpatialFirst
    };
    int64_t                  channel_alignment{ 1 };
    int64_t                  parallel_loop_size{ 1 };
    int64_t                  schedule_budget{ 0 };
    int64_t                  prepare_capacity{ 0 };
    std::unordered_map<const Operation *, cinn::hlir::framework::OperationTilePlan> plans;
    std::unordered_map<const Operation *, cinn::hlir::spe::LoopScheduleDecision>    loop_schedules;
    std::unordered_map<const Operation *, cinn::hlir::spe::ScheduledOpPlan>         feature_plans;
    std::unordered_map<const Operation *, int64_t> operation_schedule_budgets;
};

// Structural invariants the materialization relies on. A violation is a search
// or wiring bug: fail loud HERE, not as a malformed parallel_dispatch region
// (or a lowering-time crash) far from the cause.
void VerifyGroupPlan(const GroupPlan & plan, const cinn::dialect::ir::AxisRoleMap & axis_roles) {
    PADDLE_ENFORCE_EQ(plan.ops.empty(), false,
                      ::common::errors::InvalidArgument("GroupPlan has no operations"));
    PADDLE_ENFORCE_EQ(plan.outputs.empty(), false,
                      ::common::errors::InvalidArgument("GroupPlan has no boundary outputs"));
    if (plan.whole_operator) {
        PADDLE_ENFORCE_EQ(plan.ops.size(), 1UL,
                          ::common::errors::InvalidArgument("whole operator requires a singleton group"));
        cinn::hlir::framework::ValidateWholeOperator(*plan.ops.front());
        PADDLE_ENFORCE_EQ(plan.plans.empty() && plan.loop_schedules.empty() && plan.feature_plans.empty() &&
                              plan.operation_schedule_budgets.empty(), true,
                          ::common::errors::InvalidArgument("whole operator must not carry compiler tile schedules"));
        return;
    }
    PADDLE_ENFORCE_GE(plan.parallel_loop_size, 1,
                      ::common::errors::InvalidArgument("GroupPlan parallel_loop_size must be >= 1"));
    PADDLE_ENFORCE_GE(plan.schedule_budget, 0,
                      ::common::errors::InvalidArgument("GroupPlan schedule_budget must be >= 0"));
    PADDLE_ENFORCE_GE(plan.prepare_capacity, 0,
                      ::common::errors::InvalidArgument("GroupPlan prepare_capacity must be >= 0"));
    PADDLE_ENFORCE_GT(plan.channel_alignment, 0,
                      ::common::errors::InvalidArgument("GroupPlan channel_alignment must be positive"));
    PADDLE_ENFORCE_EQ(plan.operation_schedule_budgets.size(), plan.ops.size(),
                      ::common::errors::InvalidArgument("GroupPlan requires one schedule budget per operation"));
    for (const auto * op : plan.ops) {
        const auto budget = plan.operation_schedule_budgets.find(op);
        PADDLE_ENFORCE_NE(budget, plan.operation_schedule_budgets.end(),
                          ::common::errors::InvalidArgument("GroupPlan operation schedule budget is missing"));
        PADDLE_ENFORCE_GE(budget->second, 0,
                          ::common::errors::InvalidArgument("GroupPlan operation schedule budget must be nonnegative"));
    }
    // Every result-producing op carries a frozen tile plan; the materialization
    // stamps parallel_tile_sizes from the output producer's plan and derives
    // every input's extract window from its consumer's plan.
    for (const auto * op : plan.ops) {
        if (op->num_results() != 0) {
            const auto stored = plan.plans.find(op);
            PADDLE_ENFORCE_NE(stored, plan.plans.end(),
                              ::common::errors::InvalidArgument("GroupPlan op '%s' has no tile plan", op->name().c_str()));
            PADDLE_ENFORCE_EQ(stored->second.slicing_order, plan.slicing_order,
                              ::common::errors::InvalidArgument(
                                  "GroupPlan op '%s' has a mismatched slicing order", op->name().c_str()));
            PADDLE_ENFORCE_EQ(stored->second.channel_alignment, plan.channel_alignment,
                              ::common::errors::InvalidArgument(
                                  "GroupPlan op '%s' has channel alignment %lld, expected %lld",
                                  op->name().c_str(), stored->second.channel_alignment, plan.channel_alignment));
        }
    }
    const Operation * output_producer = plan.outputs[0].defining_op();
    PADDLE_ENFORCE_NE(output_producer, nullptr,
                      ::common::errors::InvalidArgument("GroupPlan boundary output has no producer"));
    PADDLE_ENFORCE_NE(plan.plans.find(output_producer), plan.plans.end(),
                      ::common::errors::InvalidArgument("GroupPlan output producer '%s' has no tile plan",
                                                        output_producer->name().c_str()));
    // Multiple outputs share actual tiled steps; untiled extents stay local to
    // each output's tensor view. Verify the same strategy invariant as search.
    for (const auto & value : plan.outputs) {
        const auto * producer = value.defining_op();
        PADDLE_ENFORCE_EQ(
            HasCompatibleBoundaryTileDomain(plan.plans.at(output_producer), plan.plans.at(producer),
                                            axis_roles.at(output_producer), axis_roles.at(producer)),
            true, ::common::errors::InvalidArgument("GroupPlan boundary outputs have incompatible tile domains"));
    }
    // The atomic hard cut guarantees single-op atomic groups; a multi-op atomic
    // plan would mean the cut logic failed and the untiled/one-worker semantics
    // no longer hold.
    if (plan.atomic) {
        PADDLE_ENFORCE_EQ(plan.ops.size(), 1U,
                          ::common::errors::InvalidArgument("GroupPlan is atomic but holds %zu operations",
                                                            plan.ops.size()));
    }
    // The stamped decisions must be keyed by this group's ops (an entry for an
    // op outside the group would desynchronize the encode/decode keying, which
    // is by group program order).
    for (const auto & [op, decision] : plan.loop_schedules) {
        PADDLE_ENFORCE_EQ(std::count(plan.ops.begin(), plan.ops.end(), op), 1,
                          ::common::errors::InvalidArgument("GroupPlan loop-schedule decision keyed by an op "
                                                            "outside the group"));
    }
    for (const auto & [op, stamped] : plan.feature_plans) {
        PADDLE_ENFORCE_EQ(std::count(plan.ops.begin(), plan.ops.end(), op), 1,
                          ::common::errors::InvalidArgument("GroupPlan feature plan keyed by an op outside "
                                                            "the group"));
    }
}

void RunGroupCluster(::pir::Program *                      program,
                     std::vector<::pir::Value> &           graph_outputs,
                     const common::Target &                 target,
                     uint32_t                               num_threads,
                     const cinn::dialect::ir::AxisRoleMap & axis_roles,
                     cinn::utils::TaskPool *                pool) {
    // cf.yield terminates each parallel_dispatch region; register its dialect
    // so Builder::Build<YieldOp> resolves a real OpInfo (an unregistered op
    // would materialize with an empty name and break lowering).
    ::pir::IrContext::Instance()->GetOrRegisterDialect<::pir::ControlFlowDialect>();

    auto backend_handle = target.backend_handle();
    auto backend_info = spert::backend_info(backend_handle);

    const int64_t  tcm_buffer_size = backend_info.shared_mem_size;

    const std::vector<Operation *> ops = CollectTopLevelOps(program);
    ValidateStaticShapes(ops, graph_outputs);
    auto logical_shapes = cinn::hlir::framework::ReadLogicalShapes(*program);

    std::unordered_map<Operation *, std::size_t> op_order;
    op_order.reserve(ops.size());
    for (std::size_t i = 0; i < ops.size(); ++i) {
        op_order.emplace(ops[i], i);
    }

    // Program order must BE a topological order: the temp-buffer lifetime
    // analysis (birth/death intervals), the halo propagation and
    // SortAndUniqueByProgramOrder all index ops by program order and assume a
    // producer always appears before its consumer — a violation would produce
    // negative intervals and corrupted delta arrays. Enforce it up front.
    for (auto * op : ops) {
        for (const auto & operand : op->operands_source()) {
            auto * producer = operand ? operand.defining_op() : nullptr;
            if (producer == nullptr) {
                continue;
            }
            const auto producer_it = op_order.find(producer);
            if (producer_it == op_order.end()) {
                continue;  // constant (pd_op.full...) or graph input — not in this list
            }
            PADDLE_ENFORCE_LT(producer_it->second, op_order.at(op),
                              ::common::errors::InvalidArgument(
                                  "RunGroupCluster requires program order to be a topological order: "
                                  "operation '{}' (index {}) is consumed by '{}' (index {})",
                                  producer->name(), producer_it->second, op->name(), op_order.at(op)));
        }
    }

    // Phase 1: rule-driven BFS search. Hard correctness cuts are evaluated
    // before scoring; otherwise compare fused against unfused group costs.
    const auto caps = cinn::hlir::framework::MakeTargetCapabilities(target);
    auto predecessors = [](Operation * op) {
        std::vector<Operation *> result;
        for (const auto & operand : op->operands_source()) {
            if (operand && operand.defining_op() != nullptr && !IsConstantOperand(*operand.defining_op())) {
                result.push_back(operand.defining_op());
            }
        }
        return result;
    };
    const std::unordered_set<Value> graph_output_set(graph_outputs.begin(), graph_outputs.end());
    auto hard_cut = [&](const std::vector<Operation *> & current, Operation * op) {
        if (IsWholeOperator(*op) || std::any_of(current.begin(), current.end(),
                                               [](const Operation * item) { return IsWholeOperator(*item); })) {
            return true;
        }
        return std::any_of(current.begin(), current.end(), [](const Operation * item) { return ForbidsGroupMerge(*item); }) ||
               ForbidsGroupMerge(*op) || RequiresBoundaryFeatureInput(*op);
    };

    // One scorer per worker task, reused across candidate rows. The five memo tables are
    // scorer-local: two tasks can never observe each other's cache, and the
    // search keeps exactly the results it would have produced with one shared
    // scorer (the tables are pure memo over the same keys).
    //
    // `make_scorer` gives each task a private scorer. The three
    // helper lambdas are therefore declared INSIDE the returned closure, not
    // out here: their bodies close over the tables, and a helper declared in
    // this scope would dangle the moment `make_scorer` returned.
    auto make_scorer = [&]() -> cinn::hlir::framework::FusionScore {
        // §6.1: a tile plan is pure in (op, k, slicing order, group channel
        // alignment). Cache that complete key instead of letting a plan from one
        // strategy leak into another candidate's score.
        using PlanCacheKey = std::tuple<int64_t, cinn::hlir::framework::TileSlicingOrder, int64_t, uint32_t>;
        std::unordered_map<const Operation *,
                           std::map<PlanCacheKey, cinn::hlir::framework::OperationTilePlan>>
            plan_cache;
        // GetBudget consumes only the immutable operation and the complete nominal
        // output shape. Reuse that fact across residency choices and overlapping
        // candidates in this run; no group, halo, capacity or solver state enters
        // this query. Materialization starts after the search and these caches end.
        std::unordered_map<const Operation *, std::map<std::vector<int64_t>, cinn::hlir::framework::SpmdTempBufferBudget>>
             budget_cache;
        // Separate from raw GetBudget: only the static analyzer's calibrated A/B
        // query is reused. Its last use is in search, before Phase 3 mutates PIR.
        cinn::hlir::framework::SpmdTempBufferCalibrationCache calibration_cache;
        // DerivePreparePlan depends only on the operation and its nominal tile
        // shape. Its monotonic capacity threshold is shared by all fusion intervals
        // using that tile, independent of group membership, halo and feature source.
        struct PrepareThreshold {
            cinn::hlir::framework::SpinePreparePlan plan;
            int64_t min_capacity{ 0 };
        };
        std::unordered_map<const Operation *, std::map<std::vector<int64_t>, PrepareThreshold>> prepare_cache;
        // A schedule is pure in these declaration/solve inputs for one immutable
        // operation and target. Reuse decisions across overlapping fusion intervals
        // without sharing decisions between different residency or halo contexts.
        using ScheduleCacheKey = std::tuple<std::vector<int64_t>, std::optional<cinn::hlir::spe::FeatureSource>,
                                            int64_t, std::vector<int64_t>, std::vector<int64_t>, int64_t, int64_t>;
        struct CachedSchedule {
            int64_t min_budget{ 0 };
            bool declared{ false };
            cinn::hlir::spe::SolvedSchedule result;
            cinn::hlir::spe::ScheduledOpPhases scratch_phases;
            int64_t setup_tcm_write_bytes{ 0 };
            std::vector<std::size_t> scheduled_read_operands;
            std::optional<cinn::hlir::spe::ScheduledOpPlan> feature_plan;
        };
        using BudgetSchedules = std::map<int64_t, CachedSchedule>;
        std::unordered_map<const Operation *, std::map<ScheduleCacheKey, BudgetSchedules>> schedule_cache;
        // `mutable` because the closure OWNS the memo tables and fills them as it
        // scores; the read-only facts are still captured by reference.
        return [&,
                plan_cache        = std::move(plan_cache),
                budget_cache      = std::move(budget_cache),
                prepare_cache     = std::move(prepare_cache),
                schedule_cache    = std::move(schedule_cache),
                calibration_cache = std::move(calibration_cache)](
                   const std::vector<Operation *> & bfs_candidate) mutable
            -> cinn::hlir::framework::FusionCandidateScore {

            if (bfs_candidate.size() > 1) {
                const std::unordered_set<const Operation *> members(bfs_candidate.begin(), bfs_candidate.end());
                for (const auto * op : bfs_candidate) {
                    if (op->name() == "pd_op.concat" && EscapesGroup(op->result(0), members, graph_output_set)) {
                        cinn::hlir::framework::FusionCandidateScore rejected;
                        rejected.cost.total = std::numeric_limits<double>::infinity();
                        return rejected;
                    }
                }
            }

            auto build_plan = [&](const Operation *                         candidate_op,
                                  int64_t                                   k,
                                  cinn::hlir::framework::TileSlicingOrder order,
                                  int64_t                                   channel_alignment)
                -> const cinn::hlir::framework::OperationTilePlan & {
                const bool atomic = bfs_candidate.size() == 1 &&
                    cinn::hlir::framework::GetSpmdParallelInterface(
                        cinn::hlir::framework::pir::CompatibleInfo::OpName(*candidate_op))
                        ->RequiresAtomicExecutionWhenStandalone();
                if (atomic) {
                    k = 1;
                    order = cinn::hlir::framework::TileSlicingOrder::kSpatialFirst;
                    channel_alignment = 1;
                }
                auto & op_cache = plan_cache[candidate_op];
                const PlanCacheKey key{ k, order, channel_alignment, atomic ? 1U : num_threads };
                auto               it = op_cache.find(key);
                if (it == op_cache.end()) {
                    const auto roles = axis_roles.find(candidate_op);
                    PADDLE_ENFORCE_NE(roles, axis_roles.end(),
                                      ::common::errors::InvalidArgument("operation '%s' has no axis-role entry",
                                                                        candidate_op->name().c_str()));
                    const auto * role_override = candidate_op->dyn_cast<::paddle::dialect::AxisRoleInterface>()
                                                     ? nullptr
                                                     : &roles->second;
                    it = op_cache.emplace(key, cinn::hlir::framework::BuildOperationTilePlan(
                                                   *candidate_op, atomic ? 1U : num_threads, target, k, order, channel_alignment,
                                                   role_override))
                             .first;
                }
                return it->second;
            };
            auto nominal_budget =
                [&](const Operation *            op,
                    const std::vector<int64_t> & nominal) -> const cinn::hlir::framework::SpmdTempBufferBudget & {
                auto & cache = budget_cache[op];
                auto   it    = cache.find(nominal);
                if (it == cache.end()) {
                    it = cache
                             .emplace(nominal, cinn::hlir::framework::GetSpmdTempBufferInterface(
                                                   cinn::hlir::framework::pir::CompatibleInfo::OpName(*op))
                                                   ->GetBudget(nominal, *op))
                             .first;
                }
                return it->second;
            };
            auto prepare_threshold = [&](const cinn::hlir::framework::OperationTilePlan & plan)
                -> const PrepareThreshold & {
                auto & cache = prepare_cache[plan.source_op];
                const auto shape = cinn::hlir::framework::BuildNominalTileShape(plan);
                auto it = cache.find(shape);
                if (it == cache.end()) {
                    PrepareThreshold entry;
                    entry.plan = cinn::hlir::framework::DerivePreparePlan(*plan.source_op, plan, tcm_buffer_size);
                    if (entry.plan.prepared) {
                        int64_t lo = 0;
                        int64_t hi = tcm_buffer_size;
                        while (lo < hi) {
                            const int64_t mid = lo + (hi - lo) / 2;
                            if (cinn::hlir::framework::DerivePreparePlan(*plan.source_op, plan, mid).prepared) {
                                hi = mid;
                            } else {
                                lo = mid + 1;
                            }
                        }
                        entry.min_capacity = lo;
                    }
                    it = cache.emplace(shape, std::move(entry)).first;
                }
                return it->second;
            };
            cinn::hlir::framework::FusionCandidateScore best;
            if (bfs_candidate.size() == 1 && IsWholeOperator(*bfs_candidate.front())) {
                cinn::hlir::framework::ValidateWholeOperator(*bfs_candidate.front());
                // A mandatory singleton has no competing schedule. Its fixed cost
                // cancels from every partition; never invent a tile strategy for it.
                return best;
            }
            best.cost.total = std::numeric_limits<double>::infinity();
            std::size_t strategy_count = 0;
            std::size_t complete_candidates = 0;
            std::size_t resident_rejections = 0;
            std::size_t ownership_rejections = 0;
            std::size_t window_rejections = 0;
            std::size_t capacity_rejections = 0;
            std::size_t schedule_cache_hits = 0;
            std::size_t schedule_declarations = 0;
            std::size_t solver_calls = 0;
            auto log_search = [&]() {
                VLOG(3) << "fusion_strategy_search ops=" << bfs_candidate.size()
                        << " strategies=" << strategy_count << " complete=" << complete_candidates
                        << " resident_rejected=" << resident_rejections
                        << " ownership_rejected=" << ownership_rejections << " window_rejected=" << window_rejections
                        << " capacity_rejected=" << capacity_rejections
                        << " schedule_cache_hits=" << schedule_cache_hits
                        << " declarations=" << schedule_declarations << " solves=" << solver_calls;
            };
            std::size_t best_strategy_rank = std::numeric_limits<std::size_t>::max();
            // Tie-break bookkeeping for the exact-cost chain below (prepared bytes
            // and the all-prepared flag of the current best candidate).
            int64_t best_prepared_total          = 0;
            bool    best_all_preparable_prepared = false;
            PADDLE_ENFORCE_NE(bfs_candidate.front()->num_results(), 0U,
                              ::common::errors::InvalidArgument("fusion score requires a result-producing operation"));
            // The candidate arrives in the search's BFS visit order, but EVERY
            // consumer of the score — the interval construction inside
            // AnalyzeTempBuffers / EvaluateUnifiedFootprint, the per-op plan vector,
            // the stamping — indexes ops by the order it is given, and the
            // materialization emits PROGRAM order. On a multi-branch graph (an
            // inception mixed layer) the two orders differ, so a value's death
            // slot moved and the priced peak drifted from the physical layout
            // (inception_v3 f16: priced 355328, materialized 393728 — the 38400
            // pack slot the BFS order freed early). Re-order ONCE, up front, into
            // the same program order the freeze and the lowering use.
            const std::vector<Operation *> candidate = SortAndUniqueByProgramOrder(bfs_candidate, op_order);
            // Anchor the search space on the group's OUTPUT producer: the first op
            // (program order) whose result feeds an outside consumer or is a graph
            // output — the SAME op Phase 3a derives the group's parallel_tile_sizes
            // from (group.outputs[0]). Anchoring candidate.front() instead silently
            // tiles a different producer's shape whenever the first op's result is
            // purely internal to the group.
            const Operation * anchor = candidate.front();
            {
                std::unordered_set<const Operation *> members(candidate.begin(), candidate.end());
                std::unordered_set<Value>             output_set(graph_outputs.begin(), graph_outputs.end());
                for (auto * item : candidate) {
                    if (item->num_results() == 0) {
                        continue;
                    }
                    bool external = false;
                    for (const auto & value : item->results()) {
                        external = output_set.count(value) != 0;
                        for (auto use = value.use_begin(); use != value.use_end() && !external; ++use) {
                            external = members.count(use->owner()) == 0;
                        }
                        if (external) {
                            break;
                        }
                    }
                    if (external) {
                        anchor = item;
                        break;
                    }
                }
            }
            const bool atomic = candidate.size() == 1 &&
                cinn::hlir::framework::GetSpmdParallelInterface(
                    cinn::hlir::framework::pir::CompatibleInfo::OpName(*candidate.front()))
                    ->RequiresAtomicExecutionWhenStandalone();
            const uint32_t active_workers = atomic ? 1U : num_threads;
            const int64_t group_channel_alignment = atomic ? 1 : GroupChannelTileAlignment(candidate);
            cinn::hlir::framework::TileStrategySearchSpace search_space;
            search_space.output_shape = GetValueShape(anchor->result(0));
            // The anchor's output roles come from the program-level analysis table
            // (§: one source of facts for search and lowering). The old path read
            // the per-op AxisRoleInterface — implemented only by the algorithm ops
            // — and silently assigned ALL-kSpatial to anything else, so an
            // elementwise/reshape anchor offered the strategy search batch and
            // channel as sliceable spatial axes. The analysis is total over the
            // program: a miss here is a wiring bug and fails loud.
            const auto roles_it = axis_roles.find(anchor);
            PADDLE_ENFORCE_NE(roles_it, axis_roles.end(),
                              ::common::errors::InvalidArgument(
                                  "group anchor '%s' has no axis-role entry: RunAxisRoleAnalysis must cover every op "
                                  "the search anchors on",
                                  anchor->name().c_str()));
            search_space.axis_roles = roles_it->second;
            search_space.axis_alignments = cinn::hlir::framework::OperationAxisAlignments(*anchor);
            search_space.full_output_axes =
                cinn::hlir::framework::GetSpmdParallelInterface(
                    cinn::hlir::framework::pir::CompatibleInfo::OpName(*anchor))->FullOutputAxes(*anchor);
            search_space.num_threads = active_workers;
            search_space.channel_alignment = group_channel_alignment;
            // A grouped conv partitions its channel axis into groups: one tile
            // is exactly one group. The plan builder derives the same extent
            // from the op, so the enumeration below and the plan it prices
            // cannot disagree on the tile shape.

            // Search every distinct H partition down to one output row per tile.
            // A fixed max_k=4 made otherwise-profitable fused groups infeasible
            // solely because their intermediate halo window did not fit at that
            // coarse tile (the ResNet stem at one worker needs k>4). The strategy
            // enumerator deduplicates equal tile shapes, so this shape-derived bound
            // expands legality without repeatedly scoring the same partition.
            search_space.max_parallel_loop_size = atomic ? 1 : caps.max_parallel_loop_size;
            for (std::size_t axis = 0; !atomic && axis < search_space.axis_roles.size(); ++axis) {
                if (std::find(search_space.full_output_axes.begin(), search_space.full_output_axes.end(), axis) !=
                    search_space.full_output_axes.end()) continue;
                if (search_space.axis_roles[axis] != ::paddle::dialect::AxisRole::kSpatial) continue;
                const int64_t h_k =
                    (search_space.output_shape[axis] + static_cast<int64_t>(num_threads) - 1) /
                    static_cast<int64_t>(num_threads);
                search_space.max_parallel_loop_size =
                    std::max(search_space.max_parallel_loop_size, h_k);
                break;
            }
            const std::unordered_set<const Operation *> candidate_members(candidate.begin(), candidate.end());
            for (const auto & strategy : cinn::hlir::framework::EnumerateTileStrategies(search_space)) {
                const std::size_t strategy_rank = strategy_count++;
                const int64_t k = strategy.parallel_loop_size;
                std::vector<cinn::hlir::framework::OperationTilePlan> plans;
                std::unordered_map<const Operation *, cinn::hlir::framework::OperationTilePlan> plans_by_op;
                plans.reserve(candidate.size());
                std::size_t anchor_plan_index = 0;
                for (const auto * candidate_op : candidate) {
                    if (candidate_op->num_results() != 0) {
                        const auto & plan =
                            build_plan(candidate_op, k, strategy.slicing_order, strategy.channel_alignment);
                        if (candidate_op == anchor) {
                            anchor_plan_index = plans.size();
                        }
                        plans_by_op.emplace(candidate_op, plan);
                        plans.push_back(plan);
                    }
                }
                PADDLE_ENFORCE_GT(active_workers, 0U,
                                  ::common::errors::InvalidArgument("schedule cost requires active workers"));
                const int64_t tile_count       = std::max<int64_t>(1, plans[anchor_plan_index].tile_count);
                const int64_t tiles_per_worker = tile_count / active_workers + (tile_count % active_workers != 0);
                // The anchor matches group.outputs[0]. Every other escaping
                // result must share its actual tiled-axis domain, including k > 1
                // with one worker. Reject this strategy before pricing or PIR
                // materialization; never repair incompatible domains in a kernel.
                bool boundary_domain_compatible = true;
                for (const auto * member : candidate) {
                    for (const auto & result : member->results()) {
                        if (!EscapesGroup(result, candidate_members, graph_output_set)) {
                            continue;
                        }
                        const auto member_roles = axis_roles.find(member);
                        PADDLE_ENFORCE_NE(member_roles, axis_roles.end(),
                                          ::common::errors::InvalidArgument("boundary output '%s' has no axis-role entry",
                                                                            member->name().c_str()));
                        if (!HasCompatibleBoundaryTileDomain(plans_by_op.at(anchor), plans_by_op.at(member),
                                                              roles_it->second, member_roles->second)) {
                            boundary_domain_compatible = false;
                            break;
                        }
                    }
                    if (!boundary_domain_compatible) {
                        break;
                    }
                }
                if (!boundary_domain_compatible) {
                    ++ownership_rejections;
                    continue;
                }
                // Computed worker residents survive the complete tile phase,
                // independent of optional initializer preparation. Their sum is
                // already a necessary bound before window propagation. Reuse the
                // exact per-plan setup ledger across all residency capacities.
                std::vector<cinn::hlir::framework::SpmdWorkerPreparation> worker_preparations;
                worker_preparations.reserve(plans.size());
                int64_t computed_resident_total = 0;
                bool computed_resident_fits = true;
                for (const auto & plan : plans) {
                    auto prep = cinn::hlir::framework::GetSpmdTempBufferInterface(
                        cinn::hlir::framework::pir::CompatibleInfo::OpName(*plan.source_op))
                        ->GetWorkerPreparation(plan, *plan.source_op);
                    for (const int64_t bytes : prep.resident_buffers) {
                        PADDLE_ENFORCE_GE(bytes, 0,
                                          ::common::errors::InvalidArgument("worker resident bytes must be nonnegative"));
                        if (bytes > tcm_buffer_size - computed_resident_total) {
                            computed_resident_fits = false;
                            break;
                        }
                        computed_resident_total += bytes;
                    }
                    if (!computed_resident_fits) break;
                    worker_preparations.push_back(std::move(prep));
                }
                if (!computed_resident_fits) {
                    ++resident_rejections;
                    continue;
                }
                // The common static moving-frame analysis owns capacity, boundary
                // reads and ownership. Search consumes only its constant footprint;
                // symbolic per-worker regions are instantiated later by lowering.
                // Only explicit legality rejections are recoverable by search.
                std::vector<Value> boundary_outputs;
                for (auto * member : candidate) {
                    for (const auto & result : member->results()) {
                        if (EscapesGroup(result, candidate_members, graph_output_set)) boundary_outputs.push_back(result);
                    }
                }
                if (boundary_outputs.empty()) boundary_outputs.push_back(candidate.back()->result(0));
                std::optional<cinn::hlir::framework::GroupWindowFootprint> analyzed_windows;
                try {
                    analyzed_windows = cinn::hlir::framework::AnalyzeGroupWindowFootprint(
                        candidate, logical_shapes, plans_by_op, boundary_outputs, { &axis_roles, !HaloDisabled() });
                } catch (const cinn::hlir::framework::WindowPlanRejection & rejected) {
                    ++window_rejections;
                    if (rejected.reason() == cinn::hlir::framework::WindowPlanRejectReason::kIncompatibleTileOwnership ||
                        rejected.reason() == cinn::hlir::framework::WindowPlanRejectReason::kConflictingOwnedDomain) {
                        ++ownership_rejections;
                    }
                    VLOG(4) << "fusion window rejection: " << rejected.what();
                    continue;
                }
                const auto & windows = *analyzed_windows;
                const auto & halos = windows.halos;
                const auto analysis =
                    cinn::hlir::framework::AnalyzeTempBuffers(candidate, plans, tcm_buffer_size, &halos, &calibration_cache);
                // Residency is a group-level decision, independent from the
                // post-residency schedule headroom. Enumerate every capacity
                // threshold at which some op's monotonic prepare rule flips, plus
                // the two endpoints. This explores the distinct prepared-op sets
                // without a model-specific pattern or a 2^N subset scan.
                std::set<int64_t> prepare_capacities{ 0, tcm_buffer_size };
                // Ops whose constants CAN be whole-staged at full capacity — the
                // "every preparable weight/bias is prepared" gate for the
                // tie-break below. Tracked alongside the thresholds.
                std::unordered_set<const Operation *> preparable_ops;
                for (const auto & plan : plans) {
                    const auto & prepared = prepare_threshold(plan);
                    if (prepared.plan.prepared) {
                        preparable_ops.insert(plan.source_op);
                        prepare_capacities.insert(prepared.min_capacity);
                    }
                }
                // Start with all capacity, then retain the canonical ascending
                // order for the remaining thresholds. Equal-score comparison
                // below keeps the original numeric capacity rank.
                std::vector<int64_t> ordered_capacities{ tcm_buffer_size };
                for (const int64_t capacity : prepare_capacities) {
                    if (capacity != tcm_buffer_size) ordered_capacities.push_back(capacity);
                }
                PADDLE_ENFORCE_EQ(analysis.intermediate_live_by_op.size(), candidate.size(),
                                  ::common::errors::InvalidArgument("live intermediate bytes must follow operation order"));
                const bool distinct_local_budgets = std::any_of(
                    analysis.intermediate_live_by_op.begin(), analysis.intermediate_live_by_op.end(),
                    [&](int64_t live) { return live != analysis.intermediate_peak; });
                // Retain the complete old uniform-budget alternative: larger
                // local winners can fragment the physical allocator even when
                // every op fits in isolation. Both alternatives are solved,
                // priced and gated by the same authoritative unified layout.
                // Uniform runs first, retaining existing behavior on cost ties.
                std::vector<std::pair<int64_t, bool>> budget_strategies;
                for (const int64_t capacity : ordered_capacities) {
                    budget_strategies.emplace_back(capacity, false);
                    if (distinct_local_budgets) budget_strategies.emplace_back(capacity, true);
                }
                for (const auto & [prepare_capacity, local_budgets] : budget_strategies) {
                    cinn::hlir::framework::GroupCostFacts facts;
                    facts.active_workers           = active_workers;
                    int64_t prepared_total         = 0;
                    int64_t prepared_aligned_total = 0;
                    std::vector<std::vector<int64_t>> prepared_buffers_by_plan;
                    prepared_buffers_by_plan.reserve(plans.size());
                    // Whether every op that COULD stage its constants at full
                    // capacity has them staged at THIS capacity.
                    bool all_preparable_prepared = true;
                    for (std::size_t plan_index = 0; plan_index < plans.size(); ++plan_index) {
                        const auto & plan = plans[plan_index];
                        const auto & prep = worker_preparations[plan_index];
                        facts.ddr_read_bytes += prep.ddr_read_bytes;
                        facts.setup_tcm_read_bytes += prep.tcm_read_bytes;
                        facts.setup_tcm_write_bytes += prep.tcm_write_bytes;
                        facts.setup_compute_ops += prep.compute_ops;
                        const auto &         prepared = prepare_threshold(plan);
                        std::vector<int64_t> prepared_buffers;
                        if (prepared.plan.prepared && prepare_capacity >= prepared.min_capacity) {
                            prepared_buffers.reserve(prepared.plan.candidates.size());
                            for (const auto & operand : prepared.plan.candidates) {
                                // Level-A occupancy: per-candidate prepared resident
                                // buffers (matching lowering's 64B per-buffer alignment).
                                if (operand.resident_bytes > 0) {
                                    prepared_buffers.push_back(operand.resident_bytes);
                                    prepared_total += operand.resident_bytes;
                                    prepared_aligned_total += ((operand.resident_bytes + 63) / 64) * 64;
                                }
                            }
                        } else if (preparable_ops.count(plan.source_op) != 0) {
                            all_preparable_prepared = false;
                        }
                        prepared_buffers_by_plan.push_back(std::move(prepared_buffers));
                    }
                    // Level A and C cannot shrink in the inner loop solver. Reject
                    // this residency strategy before constructing/solving level B;
                    // keep searching other tiles, prepare sets and larger groups.
                    const int64_t resident_bytes =
                        prepared_aligned_total + computed_resident_total + analysis.intermediate_peak;
                    if (resident_bytes > tcm_buffer_size) {
                        ++capacity_rejections;
                        continue;
                    }
                    const int64_t schedule_budget = tcm_buffer_size - resident_bytes;
                    std::unordered_map<const Operation *, int64_t> operation_schedule_budgets;
                    for (std::size_t i = 0; i < candidate.size(); ++i) {
                        const int64_t live = analysis.intermediate_live_by_op[i];
                        PADDLE_ENFORCE_GE(live, 0,
                                          ::common::errors::InvalidArgument("live intermediate bytes must be nonnegative"));
                        PADDLE_ENFORCE_LE(live, analysis.intermediate_peak,
                                          ::common::errors::InvalidArgument("live intermediate bytes exceed their peak"));
                        const int64_t budget = local_budgets ?
                            tcm_buffer_size - prepared_aligned_total - computed_resident_total - live : schedule_budget;
                        operation_schedule_budgets.emplace(candidate[i], budget);
                    }
                    int64_t schedule_ddr_read_bytes_per_tile       = 0;
                    int64_t schedule_tcm_read_bytes_per_tile       = 0;
                    int64_t schedule_tcm_write_bytes_per_tile      = 0;
                    int64_t schedule_operation_cost_bytes_per_tile = 0;
                    double  schedule_compute_seconds_per_tile      = 0;
                    int64_t setup_tcm_write_bytes_per_worker       = 0;
                    std::unordered_map<const Operation *, std::unordered_set<std::size_t>> scheduled_read_operands;
                    std::unordered_set<const Operation *>                                  modeled_compute_ops;
                    // Per-plan rule-derived multi-phase scratch structure under
                    // the SOLVED macro step (a 1-phase entry for undeclarable
                    // families), matching lowering's per-tensor and preamble-vs-
                    // loop epoch granularity.
                    std::vector<cinn::hlir::spe::ScheduledOpPhases>                        solved_scratch_phases;
                    solved_scratch_phases.reserve(plans.size());
                    // The per-op decisions this strategy converged on — carried to the
                    // materialization so the lowering replays them (§2.1: the decision
                    // source is the search; a re-solve under a drifted budget is what
                    // used to desynchronize the three capacity views).
                    std::unordered_map<const Operation *, cinn::hlir::spe::LoopScheduleDecision> solved;
                    // The window ops' full feature plans (design §8.1): source +
                    // staging, stamped alongside the decisions.
                    std::unordered_map<const Operation *, cinn::hlir::spe::ScheduledOpPlan>      feature_plans;
                    for (const auto & plan : plans) {
                        const int64_t operation_budget = operation_schedule_budgets.at(plan.source_op);
                        const auto nominal = cinn::hlir::framework::BuildNominalTileShape(plan);
                        const auto & budget  = nominal_budget(plan.source_op, nominal);
                        // The feature-source RESIDENCY FACT (design §8.2): a window
                        // op's operand 0 produced INSIDE the candidate is a group-local
                        // TCM scratch (read in place); a boundary producer means DDR
                        // (staged). This must mirror the LOWERING's boundary rule
                        // exactly (spine_op_lowering_impl builds boundary_names from
                        // group inputs AND every value that escapes the group): a
                        // producer whose result leaks to an outside consumer or a graph
                        // output writes the full DDR output buffer, so its in-group
                        // consumer reads DDR too — stamping kTcmScratch there is what
                        // desynchronized the search from the lowering (the window op
                        // then replays a direct-read plan the materialization cannot
                        // provide). Non-window ops pass nullopt. OpName strips the
                        // dialect prefix ("pd_op.conv2d_dw" -> "conv2d_dw").
                        std::optional<cinn::hlir::spe::FeatureSource> feature_source;
                        const std::string & op_name = cinn::hlir::framework::pir::CompatibleInfo::OpName(*plan.source_op);
                        if (op_name == "conv2d_transpose_mmt4d" || op_name == "conv2d_im2col_mmt4d" ||
                            op_name == "conv2d_im2col_mmt4d_with_binary" || op_name == "conv2d_direct" ||
                            op_name == "conv2d_dw" || op_name == "conv2d_gdw" || op_name == "pool2d_avg" ||
                            op_name == "pool2d_max" || op_name == "permute_single_axis" ||
                            op_name == "matmul_mmt4d_constant" || op_name == "matmul_mmt4d_constant_with_binary" ||
                            op_name == "layer_norm") {
                            const auto  feature  = plan.source_op->operand_source(0);
                            Operation * producer = feature.defining_op();
                            bool        internal = producer != nullptr && candidate_members.count(producer) != 0;
                            if (internal) {
                                if (graph_output_set.count(feature) != 0) {
                                    internal = false;
                                } else {
                                    for (auto use = feature.use_begin(); use != feature.use_end(); ++use) {
                                        if (candidate_members.count(use->owner()) == 0) {
                                            internal = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            feature_source = internal ? cinn::hlir::spe::FeatureSource::kTcmScratch :
                                                        cinn::hlir::spe::FeatureSource::kDdr;
                        }
                        // The consumer halo reaches the declarer directly: a
                        // 2D-materialized problem has no oh/wi axis for the
                        // post-declare widening below to touch, so its gate and
                        // footprints must price nominal ⊕ halo inside the declare.
                        const std::vector<int64_t> * halo_before = nullptr;
                        const std::vector<int64_t> * halo_after  = nullptr;
                        if (!HaloDisabled()) {
                            const auto halo_it = halos.find(const_cast<Operation *>(plan.source_op));
                            if (halo_it != halos.end()) {
                                halo_before = &halo_it->second.before;
                                halo_after  = &halo_it->second.after;
                            }
                        }
                        const ScheduleCacheKey schedule_key{ nominal,
                                                             feature_source,
                                                             prepare_capacity,
                                                             halo_before ? *halo_before : std::vector<int64_t>{},
                                                             halo_after ? *halo_after : std::vector<int64_t>{},
                                                             tile_count,
                                                             tiles_per_worker };
                        auto & budget_schedules = schedule_cache[plan.source_op][schedule_key];
                        auto schedule_it = budget_schedules.lower_bound(operation_budget);
                        if (schedule_it == budget_schedules.end() || schedule_it->second.min_budget > operation_budget) {
                            ++schedule_declarations;
                            CachedSchedule cached;
                            const auto     declared = cinn::hlir::framework::DeclareLoopSchedule(
                                *plan.source_op, plan, feature_source, static_cast<std::size_t>(prepare_capacity),
                                static_cast<std::size_t>(operation_budget), caps.KernelTarget(), halo_before,
                                halo_after);
                            int64_t cache_budget = operation_budget;
                            if (!declared) {
                                // Declaration absence is budget-independent. Keep
                                // the explicit static fallback without rebuilding it.
                                if (budget.temp_buffer_size > 0) {
                                    cached.scratch_phases.buffers.push_back({ budget.temp_buffer_size, 0, 0 });
                                }
                                cache_budget = std::numeric_limits<int64_t>::max();
                            } else {
                                cached.declared = true;
                                std::vector<cinn::hlir::spe::LoopScheduleProblem> problems{ declared->problem };
                                problems.insert(problems.end(), declared->alternatives.begin(),
                                                declared->alternatives.end());
                                if (!HaloDisabled()) {
                                    const auto halo = halos.find(const_cast<Operation *>(plan.source_op));
                                    PADDLE_ENFORCE_NE(halo, halos.end(),
                                        ::common::errors::InvalidArgument("loop schedule halo is missing an operation"));
                                    for (auto & problem : problems) {
                                        cinn::hlir::spe::WidenLoopScheduleForOutputHalo(&problem, halo->second.before,
                                                                                        halo->second.after);
                                    }
                                }
                                const auto schedule_cost_model = cinn::hlir::framework::GroupTileScheduleCostModel(
                                    caps, caps.ComputeFlopsPerSecond(*plan.source_op), tile_count, tiles_per_worker);
                                ++solver_calls;
                                auto selected = cinn::hlir::spe::SolveLoopScheduleCandidates(problems, operation_budget,
                                                                                             schedule_cost_model);
                                const auto & problem = problems[selected.problem_index];
                                cached.result        = std::move(selected.result);
                                auto & decision = cached.result.decision;
                                // The encoded entry identifies a 2D materialized
                                // declaration even when its order is the identity.
                                if (decision.axis_order.empty() &&
                                    (op_name == "permute_single_axis" ||
                                     std::none_of(
                                         problem.axes.begin(), problem.axes.end(),
                                         [](const cinn::hlir::spe::LoopAxis & ax) { return ax.var->name == "oh"; }))) {
                                    for (const auto & ax : problem.axes) decision.axis_order.push_back(ax.var);
                                }
                                cached.scratch_phases = cinn::hlir::spe::EvaluateScratchPhases(problem, decision);
                                int64_t prefix_bytes  = 0;
                                for (const auto & buf : cached.scratch_phases.buffers) {
                                    if (cached.result.solved) {
                                        prefix_bytes += buf.bytes;
                                        cached.min_budget = std::max(cached.min_budget, prefix_bytes);
                                    }
                                }
                                cached.setup_tcm_write_bytes = declared->setup_tcm_write_bytes;
                                cached.scheduled_read_operands = declared->scheduled_read_operands;
                                if (op_name == "conv2d_dw" || op_name == "conv2d_gdw" || op_name == "pool2d_avg" ||
                                    op_name == "pool2d_max") {
                                    cached.feature_plan = declared->plan;
                                    cached.feature_plan->loop = decision;
                                }
                            }
                            // A solved winner remains optimal at smaller budgets
                            // that fit its prefix peak. Unsolved fallback remains
                            // identical at all smaller budgets. Keep no call IR.
                            schedule_it = budget_schedules.emplace(cache_budget, std::move(cached)).first;
                        } else {
                            ++schedule_cache_hits;
                        }
                        const auto & cached = schedule_it->second;
                        solved_scratch_phases.push_back(cached.scratch_phases);
                        if (!cached.declared) continue;
                        const auto & scored = cached.result;
                        // Suppressing the ordinary operand read is legal only
                        // when the schedule provides a complete static ledger.
                        PADDLE_ENFORCE_EQ(std::isfinite(scored.cost), true,
                            ::common::errors::InvalidArgument("declared loop schedule traffic is not statically known"));
                        const auto & decision = scored.decision;
                        schedule_ddr_read_bytes_per_tile += scored.traffic.ddr_read_bytes;
                        schedule_tcm_read_bytes_per_tile += scored.traffic.tcm_read_bytes;
                        schedule_tcm_write_bytes_per_tile += scored.traffic.tcm_write_bytes;
                        schedule_operation_cost_bytes_per_tile += scored.traffic.operation_cost_bytes;
                        schedule_compute_seconds_per_tile +=
                            scored.traffic.compute_ops / caps.ComputeFlopsPerSecond(*plan.source_op);
                        if (scored.traffic.compute_ops > 0) {
                            modeled_compute_ops.insert(plan.source_op);
                        }
                        setup_tcm_write_bytes_per_worker += cached.setup_tcm_write_bytes;
                        if (!cached.scheduled_read_operands.empty()) {
                            auto & operands = scheduled_read_operands[plan.source_op];
                            operands.insert(cached.scheduled_read_operands.begin(), cached.scheduled_read_operands.end());
                        }
                        solved.emplace(plan.source_op, decision);
                        if (cached.feature_plan) feature_plans.emplace(plan.source_op, *cached.feature_plan);
                    }
                    // Unified budget view (§4.2): one lifetime-reuse simulation over
                    // per-tensor level A + multi-phase SOLVED level B + level C —
                    // the same construction AnalyzeTempBuffers and the alloc pass
                    // use, keeping search and lowering on one simulator, one
                    // per-tensor granularity, and one multi-phase epoch model.
                    const int64_t unified_total = cinn::hlir::framework::EvaluateUnifiedFootprint(
                        candidate, plans, solved_scratch_phases, tcm_buffer_size, &halos, prepare_capacity,
                        &prepared_buffers_by_plan);
                    // The fits predicate is NON-STRICT, matching the two checks this
                    // gate mirrors: the solver's own budget predicate (FitsInSharedMem,
                    // `total > size` fails) and the dispatch-time physical check
                    // (`scratch_bytes <= shared_bytes`). A strict `<` rejected layouts
                    // that fill TCM exactly — the solver legally lands its footprint
                    // ON the derived budget (tcm - A - C), so a single-op group with
                    // A = C = 0 was rejected at precisely full budget.
                    facts.fits                                                    = unified_total <= tcm_buffer_size;
                    // Capacity and traffic are different quantities. The unified peak
                    // above is used only by `fits`; schedule traffic comes from the
                    // solved call access ledger, never from resident bytes.
                    facts.setup_tcm_write_bytes                                  += setup_tcm_write_bytes_per_worker;
                    facts.tile_tcm_read_bytes                                     = schedule_tcm_read_bytes_per_tile;
                    facts.tile_tcm_write_bytes                                    = schedule_tcm_write_bytes_per_tile;
                    facts.tile_operation_cost_bytes                               = schedule_operation_cost_bytes_per_tile;
                    double                          fallback_compute_ops_per_tile = 0.0;
                    std::unordered_set<Operation *> members(candidate.begin(), candidate.end());
                    for (auto * item : candidate) {
                        const auto item_operands = item->operands_source();
                        for (std::size_t operand_index = 0; operand_index < item_operands.size(); ++operand_index) {
                            const auto & operand = item_operands[operand_index];
                            if (!IsTensorOperand(operand)) {
                                continue;  // null slot / scalar constant: no tensor traffic
                            }
                            const auto shape = GetValueShape(operand);
                            int64_t    numel = 1;
                            for (int64_t extent : shape) {
                                numel *= extent;
                            }
                            if (members.count(operand.defining_op()) == 0) {
                                const auto scheduled = scheduled_read_operands.find(item);
                                if (scheduled != scheduled_read_operands.end() &&
                                    scheduled->second.count(operand_index) != 0) {
                                    continue;  // the loop access ledger owns this operand
                                }
                                const int64_t copies = IsReplicatedConstant(operand) ? active_workers : 1;
                                facts.ddr_read_bytes += numel * GetValueElemBytes(operand) * copies;
                            }
                        }
                        for (const auto & result : item->results()) {
                            const auto shape = GetValueShape(result);
                            int64_t    numel = 1;
                            for (int64_t extent : shape) {
                                numel *= extent;
                            }
                            bool external = result.use_empty();
                            for (auto use = result.use_begin(); use != result.use_end(); ++use) {
                                external |= members.count(use->owner()) == 0;
                            }
                            if (external) {
                                facts.ddr_write_bytes += numel * GetValueElemBytes(result);
                            }
                        }
                        if (item->num_results() != 0 && modeled_compute_ops.count(item) == 0) {
                            // Undeclared data movement uses one operation per
                            // produced element. Atomic split results have their own
                            // complete extents, never result(0)'s extent multiplied
                            // by the number of result slots.
                            for (const auto value : item->results()) {
                                int64_t tile_numel = 1;
                                for (const auto extent : windows.capacity_shapes.at(value)) tile_numel *= extent;
                                fallback_compute_ops_per_tile += static_cast<double>(tile_numel);
                            }
                        }
                    }
                    // Level-C traffic: every internal value is written once by its
                    // producer and read once per in-group consumer. Price its actual
                    // materialized nominal+halo window. The old model priced only the
                    // allocation peak, which loses execution count and confuses bytes
                    // resident with bytes transferred.
                    for (auto * producer : candidate) {
                        if (producer->num_results() == 0) {
                            continue;
                        }
                        const auto & widened = windows.capacity_shapes.at(producer->result(0));
                        int64_t in_group_edges    = 0;
                        int64_t unscheduled_reads = 0;
                        bool    external          = graph_output_set.count(producer->result(0)) != 0;
                        for (auto use = producer->result(0).use_begin(); use != producer->result(0).use_end(); ++use) {
                            if (members.count(use->owner()) != 0) {
                                ++in_group_edges;
                                const auto scheduled = scheduled_read_operands.find(use->owner());
                                if (scheduled == scheduled_read_operands.end() ||
                                    scheduled->second.count(use->index()) == 0) {
                                    ++unscheduled_reads;
                                }
                            } else {
                                external = true;
                            }
                        }
                        if (external || in_group_edges == 0) {
                            continue;
                        }
                        int64_t numel = 1;
                        for (int64_t extent : widened) {
                            numel *= extent;
                        }
                        const int64_t bytes = numel * GetValueElemBytes(producer->result(0));
                        facts.tile_tcm_write_bytes += bytes;
                        facts.tile_tcm_read_bytes += bytes * unscheduled_reads;
                    }
                    facts.tile_compute_ops     = fallback_compute_ops_per_tile;
                    facts.tile_compute_seconds = schedule_compute_seconds_per_tile;
                    // The group's tile count is the ANCHOR producer's (the same op whose
                    // nominal tile becomes parallel_tile_sizes), not the first plan's.
                    // For undeclared operand-0 families, charge the extra DDR halo that
                    // repeated tile windows read beyond one full tensor traversal.
                    // Families with an exact scheduled feature-read fact skip this
                    // fallback entirely.
                    for (const auto * item : candidate) {
                        if (item->num_results() == 0) {
                            continue;
                        }
                        const auto operands = item->operands_source();
                        if (operands.empty() || !operands[0]) {
                            continue;
                        }
                        auto * producer = operands[0].defining_op();
                        if (producer != nullptr && members.count(producer) != 0) {
                            continue;  // in-group producer: Level-C/scheduled TCM reads own it
                        }
                        const auto scheduled = scheduled_read_operands.find(item);
                        if (scheduled != scheduled_read_operands.end() && scheduled->second.count(0) != 0) {
                            continue;  // exact scheduled access owns operand 0
                        }
                        const auto plan_it = plans_by_op.find(item);
                        if (plan_it == plans_by_op.end()) {
                            continue;
                        }
                        const auto shape = GetValueShape(operands[0]);
                        if (shape.size() < 4) {
                            continue;
                        }
                        const auto & reads = windows.operands.at(item);
                        const auto feature = std::find_if(reads.begin(), reads.end(), [](const auto & read) {
                            return read.operand_index == 0 && read.output_index == 0;
                        });
                        // Preserve the existing nominal-read surcharge policy.
                        // The actual materialized request still owns coverage and
                        // extraction, but must not silently change this cost term.
                        if (feature == reads.end() || feature->nominal_requested_shape.size() < 4) continue;
                        int64_t per_tile = 1;
                        for (const auto extent : feature->nominal_requested_shape) per_tile *= extent;
                        int64_t core = 1;
                        for (const int64_t extent : shape) {
                            core *= extent;
                        }
                        const int64_t extra = std::max<int64_t>(0, plan_it->second.tile_count * per_tile - core);
                        facts.ddr_read_bytes += extra * GetValueElemBytes(operands[0]);
                    }
                    facts.tiles_per_worker = tiles_per_worker;
                    facts.ddr_read_bytes += schedule_ddr_read_bytes_per_tile * tile_count;
                    const auto cost = cinn::hlir::framework::EvaluateGroupCost(facts, caps);
                    ++complete_candidates;
                    const bool has_lower_cost = cost.total < best.cost.total;
                    // Tie-break chain on an EXACT cost tie. The frozen strategy
                    // always belongs to a FINAL group membership — the fusion
                    // search only freezes a membership it will not extend, and
                    // growth decisions compare cost totals alone — so no separate
                    // finality gate is needed here:
                    //   1. MORE prepared weight/bias bytes. A tie means the traffic
                    //      model found no difference, and the prepared form is the
                    //      canonical hoist (a staged constant is paid once per
                    //      worker, its per-block form once per tile — equal at
                    //      k == 1, strictly worse for any k > 1).
                    //   2. Once EVERY preparable weight/bias is prepared, the
                    //      LARGEST schedule_budget (smallest intermediate peak):
                    //      leftover capacity has no reservation value for a final
                    //      group, so keep the most solver headroom. Scoped to
                    //      groups that HAVE preparable constants — a constant-free
                    //      group keeps the layout canonicalization below (its
                    //      equal-cost tie is about access shape, not staging).
                    //   3. The cross-order canonicalization (kSpatialFirst over
                    //      kChannelFirst) keeps k-enumeration deterministic.
                    //   4. First-win stability.
                    const bool breaks_equal_cost_tie = cost.total == best.cost.total && [&] {
                        if (prepared_total != best_prepared_total) {
                            return prepared_total > best_prepared_total;
                        }
                        if (!preparable_ops.empty() && all_preparable_prepared && best_all_preparable_prepared &&
                            schedule_budget != best.strategy.schedule_budget) {
                            return schedule_budget > best.strategy.schedule_budget;
                        }
                        if (strategy.slicing_order != best.strategy.slicing_order) {
                            return strategy.slicing_order == cinn::hlir::framework::TileSlicingOrder::kSpatialFirst;
                        }
                        return strategy_rank < best_strategy_rank ||
                               (strategy_rank == best_strategy_rank && prepare_capacity < best.strategy.prepare_capacity);
                    }();
                    if (has_lower_cost || breaks_equal_cost_tie) {
                        best.cost                      = cost;
                        best.strategy                  = strategy;
                        best.strategy.tile_count       = plans[anchor_plan_index].tile_count;
                        // Scalar budget retains the uniform baseline; the per-op map
                        // stamps each solver's actual headroom. The
                        // solved level-B is NOT subtracted: the replayed decision already
                        // accounts for it, and subtracting it here made the lowering-side
                        // declarer (weight_full_fits) see a smaller capacity than the
                        // search did — the macro step was taxed twice.
                        best.strategy.schedule_budget  = schedule_budget;
                        best.strategy.prepare_capacity = prepare_capacity;
                        best.loop_schedules            = std::move(solved);
                        best.feature_plans             = std::move(feature_plans);
                        best.operation_schedule_budgets = std::move(operation_schedule_budgets);
                        best_prepared_total            = prepared_total;
                        best_all_preparable_prepared   = all_preparable_prepared;
                        best_strategy_rank             = strategy_rank;
                    }
                    // Full constant residency does not bound the cost of later
                    // tile shapes: smaller halo windows can leave more space for
                    // the kernel schedule. Compare every distinct candidate.
                }
            }
            log_search();
            return best;
        };
    };
    const auto searched_groups =
        cinn::hlir::framework::SearchFusionGroups(ops, predecessors, hard_cut, make_scorer, pool);

    // Phase 1+2: freeze the search's converged result for each group into ONE
    // immutable plan (design pipeline: AnalysisFacts -> Search -> GroupPlan ->
    // Verify -> PIR materialize -> lowering replay). Everything the
    // materialization needs lives on the plan; the old path instead scattered
    // the same facts over five parallel structures (raw group lists keyed by
    // index, per-op side-channel maps for parallel_loop_size / schedule_budget,
    // and per-group plan rebuilds) that could drift independently.
    const std::vector<GroupPlan> group_plans = [&] {
        std::vector<GroupPlan> plans;
        plans.reserve(searched_groups.size());
        for (const auto & searched : searched_groups) {
            GroupPlan plan;
            plan.ops                = SortAndUniqueByProgramOrder(searched.ops, op_order);
            plan.whole_operator = plan.ops.size() == 1 && IsWholeOperator(*plan.ops.front());
            plan.parallel_loop_size = searched.strategy.parallel_loop_size;
            plan.schedule_budget    = searched.strategy.schedule_budget;
            plan.prepare_capacity   = searched.strategy.prepare_capacity;
            plan.loop_schedules     = searched.loop_schedules;
            plan.feature_plans      = searched.feature_plans;
            plan.operation_schedule_budgets = searched.operation_schedule_budgets;
            // An atomic group (transpose / reshape / flatten) is
            // planned at grid 1 — the op reads its FULL input and writes its
            // FULL output on one worker, so no axis is tiled. The dispatch keeps
            // the global num_threads (all groups' top-level loops must share one
            // extent); only the plan is degenerate.
            plan.atomic = !plan.whole_operator && plan.ops.size() == 1 &&
                cinn::hlir::framework::GetSpmdParallelInterface(
                    cinn::hlir::framework::pir::CompatibleInfo::OpName(*plan.ops.front()))
                    ->RequiresAtomicExecutionWhenStandalone();
            plan.slicing_order = plan.atomic ? cinn::hlir::framework::TileSlicingOrder::kSpatialFirst :
                                               searched.strategy.slicing_order;
            plan.channel_alignment = plan.atomic ? 1 : searched.strategy.channel_alignment;
            // The frozen group's channel partition travels with the plan, so
            // every member's frozen plan is rebuilt with the SAME one the search
            // scored (see GroupChannelExtent).
            const uint32_t plan_num_threads = plan.atomic ? 1U : num_threads;
            const int64_t  plan_k           = plan.atomic ? 1 : plan.parallel_loop_size;
            for (auto * op : plan.ops) {
                if (!plan.whole_operator && op->num_results() != 0) {
                    const auto roles = axis_roles.find(op);
                    PADDLE_ENFORCE_NE(roles, axis_roles.end(),
                                      ::common::errors::InvalidArgument("operation '%s' has no axis-role entry",
                                                                        op->name().c_str()));
                    const auto * role_override = op->dyn_cast<::paddle::dialect::AxisRoleInterface>()
                                                     ? nullptr
                                                     : &roles->second;
                    plan.plans.emplace(op, cinn::hlir::framework::BuildOperationTilePlan(
                                               *op, plan_num_threads, target, plan_k, plan.slicing_order,
                                               plan.channel_alignment, role_override));
                }
            }
            // DDR boundary outputs (values consumed outside the group or graph
            // outputs). Boundary INPUTS are deliberately NOT frozen here: an
            // earlier group's materialization rewires values (ReplaceUsesWith),
            // so inputs are derived at materialization time from the ops' then
            // -current operands. Outputs are safe to freeze: only each value's
            // USES are rewired; the defining op, the type, and the value's own
            // identity stay stable for the producer/type lookups below.
            std::unordered_set<Operation *> group_op_set(plan.ops.begin(), plan.ops.end());
            std::unordered_set<Value>       seen_outputs;
            for (auto * op : plan.ops) {
                for (const auto & value : op->results()) {
                    bool used_outside_group = false;
                    for (auto use = value.use_begin(); use != value.use_end(); ++use) {
                        if (group_op_set.count(use->owner()) == 0) {
                            used_outside_group = true;
                            break;
                        }
                    }
                    if (used_outside_group || graph_output_set.count(value) != 0) {
                        AppendUnique(&plan.outputs, &seen_outputs, value);
                    }
                }
            }
            plans.push_back(std::move(plan));
        }
        return plans;
    }();

    // Phase 2b: VERIFY the frozen plan before any PIR is built. Every check is a
    // structural invariant the materialization silently relies on; a violation
    // here is a search bug and must fail loud at the source, not as a malformed
    // region downstream.
    for (const auto & plan : group_plans) {
        VerifyGroupPlan(plan, axis_roles);
    }

    // Tracks graph output value → parallel_dispatch result as groups are
    // materialized, so the caller's `graph_outputs` handles can be refreshed at
    // the end (ReplaceAllUsesWith rewires uses but leaves the caller's handles
    // pointing at the now-dangling original value).
    std::unordered_map<::pir::Value, ::pir::Value> rewired_outputs;

    // Phase 3: materialize one `pd_op.parallel_dispatch` per group. The group
    // becomes a closure extract_tensor -> compute -> insert_tensor. The region
    // entry block carries an `iter` argument (= ctx->program_id(0) at lowering).
    // extract_tensor/insert_tensor carry the worker's real subview {sizes,
    // origin}: the read/write window plus the per-axis halo base, derived from
    // the consumer's SpmdParallelInterface. Boundary clamping of the tail tile
    // and the per-axis grid stride (from parallel_tile_sizes) are applied at
    // lowering.
    ::pir::Builder builder(::pir::IrContext::Instance(), program->block());
    // Phase 3: materialize one `pd_op.parallel_dispatch` per group from the
    // FROZEN plan (the group becomes a closure extract_tensor -> compute ->
    // insert_tensor; the region entry block carries an `iter` argument =
    // ctx->program_id(0) at lowering). The atomic plan's tile_count stays 1 and
    // the `iter < tile_count` tail guard idles every worker but worker 0 —
    // exactly the single-worker semantics.
    for (std::size_t group_index = 0; group_index < group_plans.size(); ++group_index) {
        const auto & group = group_plans[group_index];
        if (group.whole_operator) {
            auto * compute = group.ops.front();
            std::vector<::pir::Type> output_types;
            for (auto value : group.outputs) output_types.push_back(value.type());
            builder.SetInsertionPointToBlockEnd(program->block());
            auto pd = builder.Build<paddle::dialect::ParallelDispatchOp>(
                num_threads, GetValueShape(group.outputs.front()), output_types);
            pd.operation()->set_attribute("execution_kind", ::pir::StrAttribute::get(compute->ir_context(), "whole_operator"));
            auto * body = pd.body();
            const auto iter_type = ::pir::DenseTensorType::get(
                compute->ir_context(), ::pir::Int64Type::get(compute->ir_context()), ::common::make_ddim({1}));
            const auto iter = body->AddArg(iter_type);
            std::vector<Value> destinations;
            for (size_t i = 0; i < group.outputs.size(); ++i) {
                destinations.push_back(body->AddArg(output_types[i]));
                logical_shapes.emplace(pd.result(i), logical_shapes.at(group.outputs[i]));
            }
            std::unordered_map<Value, Value> captures;
            const auto operands = compute->operands_source();
            for (auto input : operands) {
                if (!input || captures.count(input)) continue;
                builder.SetInsertionPointToBlockEnd(body);
                const auto shape = GetValueShape(input);
                auto extract = builder.Build<paddle::dialect::ExtractTensorOp>(
                    input, iter, shape, std::vector<int64_t>(shape.size(), 0));
                captures.emplace(input, extract.result(0));
            }
            compute->MoveTo(body, body->end());
            for (size_t i = 0; i < operands.size(); ++i) {
                if (operands[i]) compute->operand(i).set_source(captures.at(operands[i]));
            }
            for (size_t i = 0; i < group.outputs.size(); ++i) {
                group.outputs[i].ReplaceUsesWithIf(pd.result(i), [&](::pir::OpOperand use) {
                    return use.owner() != compute;
                });
                if (graph_output_set.count(group.outputs[i])) rewired_outputs[group.outputs[i]] = pd.result(i);
                builder.SetInsertionPointToBlockEnd(body);
                const auto shape = GetValueShape(group.outputs[i]);
                builder.Build<paddle::dialect::InsertTensorOp>(
                    destinations[i], iter, group.outputs[i], shape, std::vector<int64_t>(shape.size(), 0));
            }
            builder.Build<::pir::YieldOp>(destinations);
            continue;
        }
        const int64_t parallel_loop_size = group.parallel_loop_size;
        const int64_t schedule_budget = group.schedule_budget;
        const int64_t              prepare_capacity   = group.prepare_capacity;
        const auto & plan_by_op = group.plans;
        const auto windows = cinn::hlir::framework::AnalyzeGroupWindowFootprint(
            group.ops, logical_shapes, plan_by_op, group.outputs, { &axis_roles, !HaloDisabled() });
        for (auto * op : group.ops) {
            cinn::hlir::framework::WriteOperationTilePlan(op, plan_by_op.at(op));
        }
        // 3a. parallel_tile_sizes is the output producer's nominal tile from the
        // frozen plan; each input's extract carries its halo'd slice
        // (sizes/step/origin) from the same plan propagation. NOTE: only the
        // TILE PLAN uses grid 1 for an atomic group — the dispatch keeps the
        // global `num_threads` so every group's top-level parallel loop has the
        // same extent (RegionLoweredFuncComposer folds all groups into one
        // parallel loop and rejects differing extents).
        const std::vector<int64_t> parallel_tile_sizes =
            cinn::hlir::framework::BuildNominalTileShape(plan_by_op.at(group.outputs[0].defining_op()));

        // 3b. Build the op with full output types and add the `iter` block arg.
        std::vector<::pir::Type> output_types;
        output_types.reserve(group.outputs.size());
        for (const auto & value : group.outputs) {
            output_types.push_back(value.type());
        }
        builder.SetInsertionPointToBlockEnd(program->block());
        auto pd = builder.Build<paddle::dialect::ParallelDispatchOp>(num_threads, parallel_tile_sizes, output_types);
        for (size_t i = 0; i < group.outputs.size(); ++i) {
            logical_shapes.emplace(pd.result(i), logical_shapes.at(group.outputs[i]));
        }
        pd.operation()->set_attribute(
            "parallel_loop_size",
            ::pir::Int64Attribute::get(::pir::IrContext::Instance(), parallel_loop_size));
        pd.operation()->set_attribute(
            "schedule_budget",
            ::pir::Int64Attribute::get(::pir::IrContext::Instance(), schedule_budget));
        pd.operation()->set_attribute("prepare_capacity",
                                      ::pir::Int64Attribute::get(::pir::IrContext::Instance(), prepare_capacity));
        // §2.1: stamp the search's converged per-op loop-schedule decisions so
        // the lowering REPLAYS them (same macro step / axis order the search
        // priced) instead of re-solving under a budget that subtracted level-B
        // a second time.
        pd.operation()->set_attribute("external_loop_schedule",
                                      cinn::hlir::framework::EncodeLoopSchedules(group.ops, group.loop_schedules,
                                                                                group.feature_plans));
        pd.operation()->set_attribute("operation_schedule_budgets",
                                      cinn::hlir::framework::EncodeOperationScheduleBudgets(
                                          group.ops, group.operation_schedule_budgets, tcm_buffer_size));
        auto * body = pd.body();
        // iter = ctx->program_id(0): a rank-1 int64 scalar. It is a dense tensor
        // (not IndexType) so the PIR shape analysis accepts a static shape for it
        // when it walks the extract op's operands.
        const auto iter_type =
            ::pir::DenseTensorType::get(::pir::IrContext::Instance(), ::pir::Int64Type::get(::pir::IrContext::Instance()),
                                        ::common::make_ddim({ 1 }));
        ::pir::Value iter = body->AddArg(iter_type);

        // The full group outputs are also region block args (one per op result).
        // Workers write their owned windows into these full buffers through
        // insert_tensor; cf.yield exposes the buffers as dispatch results.
        // Both the region compute values and dispatch results stay logical-typed.
        std::vector<::pir::Value> output_block_args;
        output_block_args.reserve(output_types.size());
        for (const auto & type : output_types) {
            output_block_args.push_back(body->AddArg(type));
        }

        // 3c. Re-derive the group's DDR inputs from the ops' current operands
        // (prior groups have rewired their outputs to parallel_dispatch results).
        std::unordered_set<const Operation *> group_op_set(group.ops.begin(), group.ops.end());
        std::unordered_set<::pir::Value>      seen_inputs;
        std::vector<::pir::Value>             inputs;
        for (const auto * op : group.ops) {
            const auto operands = op->operands_source();
            for (std::size_t k = 0; k < operands.size(); ++k) {
                const auto & operand = operands[k];
                if (!operand || group_op_set.count(operand.defining_op()) != 0) {
                    continue;  // intra-group edge
                }
                // A pd_op.full operand is a scalar constant (relu/clip bound), not
                // a DDR input: it is never extracted/inserted and is folded into
                // its consumer at lowering.
                if (operand.defining_op() != nullptr &&
                    IsConstantOperand(*operand.defining_op())) {
                    continue;
                }
                if (seen_inputs.insert(operand).second) {
                    inputs.push_back(operand);
                }
            }
        }

        // The accepted shared plan already proved all input read frames.
        // Extract markers project its envelope; they do not restrict DDR's
        // complete logical available domain or any per-access semantics.
        std::vector<::pir::Value> extract_results;
        extract_results.reserve(inputs.size());
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto & slice = windows.boundary_inputs.at(inputs[i]);
            builder.SetInsertionPointToBlockEnd(body);
            auto ext = builder.Build<paddle::dialect::ExtractTensorOp>(inputs[i], iter, slice.sizes, slice.origin);
            extract_results.push_back(ext.result(0));
            logical_shapes.emplace(ext.result(0), logical_shapes.at(inputs[i]));
        }

        // 3e. Move the compute ops after the extract markers.
        for (auto * op : group.ops) {
            op->MoveTo(body, body->end());
        }

        // 3f. Rewire this group's compute ops from the raw DDR value to the
        // extract result (other groups keep their own extract markers).
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            inputs[i].ReplaceUsesWithIf(extract_results[i], [&](::pir::OpOperand use) {
                return group_op_set.count(use.owner()) != 0;
            });
        }

        // 3f2. Compute results retain full logical types but are region-local; their
        // external consumers (later groups / graph outputs) must read the op's
        // FULL result instead. Rewire them to pd.result(i) — this also removes
        // the SSA dominance violation where a region-local value leaked outside
        // its own region.
        for (std::size_t i = 0; i < group.outputs.size(); ++i) {
            group.outputs[i].ReplaceUsesWithIf(pd.result(i), [&](::pir::OpOperand use) {
                return group_op_set.count(use.owner()) == 0;
            });
            if (graph_output_set.count(group.outputs[i]) != 0) {
                rewired_outputs[group.outputs[i]] = pd.result(i);
            }
        }

        // 3g. Subview write-back per output: insert_tensor writes the worker's
        // owned window of value into the full output block arg (dest) at
        // `origin`, then cf.yield the full block args into the op results.
        builder.SetInsertionPointToBlockEnd(body);
        for (std::size_t i = 0; i < group.outputs.size(); ++i) {
            const auto & tile = windows.capacity_shapes.at(group.outputs[i]);
            std::vector<int64_t>       origin(tile.size(), 0);
            builder.Build<paddle::dialect::InsertTensorOp>(output_block_args[i], iter, group.outputs[i], tile, origin);
        }
        builder.Build<::pir::YieldOp>(output_block_args);
    }

    // Refresh the caller's graph output handles: each original output value was
    // superseded by a parallel_dispatch result (ReplaceAllUsesWith above). The
    // caller (TileCompilerLowerWithMetadata → dispatch) needs the new handle so
    // the external output slot binds to the value the lowered function actually
    // writes, not a dangling pre-grouping value.
    for (auto & output : graph_outputs) {
        const auto it = rewired_outputs.find(output);
        if (it != rewired_outputs.end()) {
            output = it->second;
        }
    }
}

}  // namespace cinn::dialect::ir
