// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Self-contained SPMD op lowerer for the Spine tile-compiler path.
//
// Unlike upstream `pir::OpLowererImpl` (op_lowering_impl.{h,cc}), this lowerer
// performs the spert-specific schedule: it tiles the group's *spatial* loops
// (keeping the channel axis full) according to `parallel_tile_sizes`, instead
// of flattening every output axis and strip-mining by num_threads. The compute
// and post-process stages mirror upstream, but are reimplemented here so that
// the upstream files stay untouched.

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/cinn/hlir/framework/op_lowering_impl_base.h"
#include "paddle/cinn/hlir/framework/op_strategy.h"
#include "paddle/cinn/hlir/framework/pir/op_lowering_group.h"
#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/framework/spine_bufferization.h"
#include "paddle/cinn/hlir/framework/spine_group_window_plan.h"
#include "paddle/cinn/hlir/framework/spine_value_names.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/group_schedule/base_group_scheduler.h"
#include "paddle/cinn/ir/lowered_func.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::framework::pir {

using OpLoweringGroupPtr   = std::shared_ptr<OpLoweringGroup>;
using CondFuncPriorWrapper = std::tuple<ir::SymbolicPredicate, ir::LoweredFunc, int>;

/// Diagnostic metadata emitted alongside each materialized operation body.
/// This is deliberately ordinary lowering metadata rather than a new CINN IR
/// node; it lets the verifier and IR dump explain the already-materialized
/// loops without teaching codegen about Tile semantics.
///
/// The kernel-only lowering emits no scalar reduction loops and no TileView
/// index rewrite, so `body_kinds` is uniformly "kernel" and there is no
/// per-view or per-stage reduction metadata.
struct TileOpLoweringMetadata {
    const ::pir::Operation * source_op{ nullptr };
    OperationTilePlan        plan;
    ir::Expr                 worker_begin;
    ir::Expr                 worker_end;
    std::vector<ir::Expr>    tile_origins;
    std::vector<ir::Expr>    actual_extents;
    std::string              tile_id_name;
    std::vector<std::string> store_tensor_names;
    std::vector<std::string> body_kinds;
    bool allows_empty_body{ false };
};

/// Per-op lowering product consumed by `BucketLower`. Every compute op lowers to
/// a non-null `output` tensor (there is no legacy CINN fallback); the driver
/// `PADDLE_ENFORCE`s that invariant when it dispatches `spe::LowerOp`.
struct SpineLoweredOp {
    const ::pir::Operation * source_op{ nullptr };
    std::vector<ir::Tensor>      argument_tensors;    // inputs + output(s)
    std::vector<std::string>     write_tensor_names;  // store targets (scratch or output)
    ir::Tensor                   output;              // the op's first output tensor
    std::vector<ir::Tensor>      outputs;             // ALL output tensors (>= 1; multi-output split)
    /// Original PIR slot -> index into argument_tensors' INPUT section.
    /// Absent and attribute slots are nullopt; repeated SSA values retain each
    /// slot independently, including prepare replacements for only one use.
    std::vector<std::optional<std::size_t>> operand_argument_indices;
};

/// SPMD lowerer producing exactly one device function per group, whose body is
/// a single outermost `parallel` tile loop. SpmdAllocTempBuffers and
/// CodeGenCSpine consume that shape, so this lowerer keeps the channel axis
/// untiled.
class SpineOpLowererImpl : public OpLowererImplBase<OpLoweringGroupPtr> {
  public:
    // The compute phase (LowerOps / DoOpLower / Optimize) dispatches on the
    // target arch, so use the device target (x86 host in this build). The SPMD
    // grid size is captured separately in num_threads_ because it must survive
    // the compute phase's arch-agnostic lowering.
    explicit SpineOpLowererImpl(const Target & target, int64_t num_threads, const SpineBufferizationResult & buffers) :
        target_(target),
        num_threads_(num_threads), buffers_(buffers) {}

    BucketLoweredFuncsWrapper BucketLower(const OpLoweringGroupPtr & group) override;

    /// Feed the group's canonical per-axis output tile (read off the PIR:
    /// `pd_op.parallel_dispatch`'s `parallel_tile_sizes` attribute) so
    /// BucketLower splits each op's spatial axes to that size instead of
    /// re-deriving the tile decision from the thread count.
    void SetParallelTileSizes(const std::vector<int64_t> & parallel_tile_sizes);

    /// Feed the group's worker grid size (read off `pd_op.parallel_dispatch`'s
    /// `num_threads` attr) so the lowered parallel loop's extent matches the IR's
    /// grid instead of the target captured at construction.
    void SetNumThreads(uint32_t num_threads);
    void SetParallelLoopSize(int64_t parallel_loop_size);
    void SetScheduleBudget(std::size_t schedule_budget);
    void SetOperationScheduleBudgets(std::unordered_map<const ::pir::Operation *, int64_t> budgets);
    void SetPrepareCapacity(std::size_t prepare_capacity);

    /// Feed the search's converged per-op loop-schedule decisions (decoded off
    /// `pd_op.parallel_dispatch`'s `external_loop_schedule` attribute). Each op's
    /// lowering REPLAYS its decision instead of re-solving: the search priced the
    /// group under `tcm - A - C`, and a re-solve here would see a different
    /// capacity (the level-B the search already solved, subtracted again).
    /// Ops absent from the map re-solve in their lowering as before — the
    /// declarer and budget are shared, so the answer is the same.
    void SetExternalLoopSchedules(
        std::unordered_map<const ::pir::Operation *, cinn::hlir::spe::LoopScheduleDecision> schedules) {
        external_loop_schedules_ = std::move(schedules);
    }

    /// Feed the search's stamped per-op FEATURE plans (window ops only, decoded
    /// off the same `external_loop_schedule` attribute's trailing fields). A
    /// window op's lowering replays its plan (source + staging) instead of
    /// re-deriving it, and cross-validates the stamped source against the input
    /// tensor's residency — the search priced the group under that topology, a
    /// re-derivation here could pick the other family.
    void SetExternalFeaturePlans(
        std::unordered_map<const ::pir::Operation *, cinn::hlir::spe::ScheduledOpPlan> plans) {
        external_feature_plans_ = std::move(plans);
    }

    /// Feed the producer→full-output mapping (read off each
    /// `pd_op.insert_tensor`: its `value` operand is the logical producer,
    /// its `dest` is the FULL output block arg). Keyed by the producing compute
    /// result value, mapped to the group's full output value (pd.result). This
    /// identifies escaping producers and rebinds dispatch outputs after lowering.
    /// Bufferization supplies their shared names and full storage geometry.
    void SetOutputFullValues(const std::unordered_map<::pir::Value, ::pir::Value> & output_full_values,
                             ::pir::Value                                          primary_output);

    /// Whether `op_name` is a reshape-like view candidate (flatten / reshape /
    /// squeeze / unsqueeze). Bufferization decides aliasing or materialization.
    /// Transpose is data movement and is excluded.
    static bool IsZeroCopyViewOp(const std::string & op_name);

    /// Whether the op name permits an empty body. Views, split and concat may
    /// still have planned copies: consumers pair this prediction with HasCopies
    /// or use the post-lowering fact LoweredBodyIsEmpty.
    static bool LowersToEmptyBody(const std::string & op_name);
    bool AllowsEmptyBody(const ::pir::Operation & op) const;

    /// Whether final executable IR has no runtime work. The shared execution
    /// effect analysis includes nested scalar loads/calls and planned copies;
    /// unknown statements are conservatively nonempty. This is a fact about
    /// the lowered body, independent of the source operation's name.
    static bool LoweredBodyIsEmpty(const ir::LoweredFunc & function);

    /// Borrow the program-level axis-role table (run once before group cluster).
    /// The isolation map derives each op's reduce axes from this table instead
    /// of re-computing them from the out==1 && in>1 shape rule. BORROWED, not
    /// copied: the owner must outlive this lowerer (the group lowering driver
    /// owns it for the whole fan-out, so every per-group lowerer sees one
    /// immutable table instead of deep-copying it once per group).
    void SetAxisRoleMap(const cinn::dialect::ir::AxisRoleMap * axis_role_map) { axis_role_map_ = axis_role_map; }

    /// Borrow the program-wide value→name table (SpineValueNames), built once
    /// before the fan-out. Read-only: every worker shares this one table, so a
    /// value keeps the same name in every group.
    void SetValueNames(const SpineValueNames * names) { names_ = names; }

    /// Per-op lowering metadata (kernel writes, scratch views) used by the
    /// validation passes.
    const std::vector<TileOpLoweringMetadata> & GetTileOpMetadata() const { return tile_op_metadata_; }

    /// Lower the init-phase region (pd_op.module_init) into the standalone
    /// `spine_init` device function. Constant-folded weight packs (the only init
    /// op today) lower through the SAME `spe::LowerOp` dispatch as the forward
    /// path (Conv2dMmt4dPackWeightOp → spe_conv2d_mmt4d_pack_weight), so the
    /// pack geometry and kernel selection live in the init function's ir::Call
    /// attrs — never a side-channel struct. `argument_values` (when non-null)
    /// receives (buffer-name, pir::Value) bindings for every init argument so
    /// the host can map the init args to its initializer/slot tables. Returns an
    /// undefined LoweredFunc when the region has nothing to lower.
    ir::LoweredFunc LowerInit(const ::pir::Operation *                          init_op,
                              std::vector<std::pair<std::string, ::pir::Value>> * argument_values);

    struct LoweredTileOp {
        const ::pir::Operation * source_op{ nullptr };
        OperationTilePlan        plan;
        ir::stmt::BlockRef       body;
    };

  private:
    std::vector<SpineLoweredOp> LowerOps(const OpLoweringGroupPtr &                     group,
                                         const std::vector<::pir::Operation *> &        ops,
                                         const GroupWindowPlan &                        windows,
                                         std::vector<ir::Tensor> *                      group_func_arg_tensors,
                                         std::unordered_map<::pir::Value, ir::Tensor> * tensor_map);

    std::vector<CondFuncPriorWrapper> PostProcess(const OpLoweringGroupPtr &                           group,
                                                  const std::unordered_map<::pir::Value, ir::Tensor> & tensor_map,
                                                  std::vector<ir::Expr>                    func_bodies,
                                                  std::vector<ir::SymbolicPredicate>       predicates,
                                                  std::vector<int>                         priorities,
                                                  std::vector<ir::Tensor> *                group_func_arg_tensors,
                                                  std::vector<ir::Argument> *              group_func_args,
                                                  std::vector<ir::Tensor> *                infer_shape_arg_tensor);

    std::vector<ir::Tensor> CollectInputTensor(
        const OpLoweringGroupPtr &                     group,
        const ::pir::Operation *                       op,
        const GroupWindowPlan &                        windows,
        std::vector<ir::Tensor> *                      func_args,
        std::unordered_map<::pir::Value, ir::Tensor> * tensor_map,
        std::vector<std::optional<std::size_t>> *      operand_argument_indices = nullptr);

    ir::Tensor GetTensor(const OpLoweringGroupPtr & group, const ::pir::Value & value,
                         const GroupWindowPlan & windows);

    bool HasCopies(const ::pir::Operation * op) const { return !buffers_.Copies(op).empty(); }

  public:
    std::string ValueName(::pir::Value value);

  private:
    Target                                                 target_;
    uint32_t                                               num_threads_{ 1 };
    // Borrowed, read-only, shared by every group's lowerer; see SetValueNames.
    const SpineValueNames *                                names_{ nullptr };
    // Group-level canonical output tile (read from the PIR parallel_tile_sizes
    // attr; set once per group before BucketLower and consumed as the nominal
    // tile override for every op's tile plan).
    std::vector<int64_t>                                   parallel_tile_sizes_;
    int64_t                                                parallel_loop_size_{ 1 };
    std::optional<std::size_t>                              schedule_budget_;
    std::unordered_map<const ::pir::Operation *, int64_t> operation_schedule_budgets_;
    std::size_t                                                                         prepare_capacity_{ 0 };
    // Search-converged loop-schedule decisions to replay (see
    // SetExternalLoopSchedules); empty for groups whose search did not stamp.
    std::unordered_map<const ::pir::Operation *, cinn::hlir::spe::LoopScheduleDecision> external_loop_schedules_;
    // Search-stamped window feature plans (see SetExternalFeaturePlans); empty
    // for groups whose search did not stamp any plan.
    std::unordered_map<const ::pir::Operation *, cinn::hlir::spe::ScheduledOpPlan> external_feature_plans_;
    // Producer compute result → full output value (read from the PIR
    // insert_tensor value/dest operands); GetTensor uses it to name/size the
    // output producer's tensor after the FULL output.
    std::unordered_map<::pir::Value, ::pir::Value>         output_full_values_;
    // Select the same escaping producer used by the frozen group plan.
    ::pir::Value primary_output_;
    const SpineBufferizationResult & buffers_;
    // Program-level per-op output-axis role table (run once before group
    // cluster). The isolation map reads each op's reduce axes from it instead of
    // re-deriving them from the out==1 && in>1 shape rule.
    // Borrowed; see SetAxisRoleMap. Promoting this lowerer to a reusable member
    // of the driver would invalidate it.
    const cinn::dialect::ir::AxisRoleMap *                  axis_role_map_{ nullptr };
    // Per-store-tensor tiling (which axis is tiled and its extent), recorded by
    // the SPMD schedule for the later temp-buffer shrink.
    std::vector<TileOpLoweringMetadata>                    tile_op_metadata_;
};

}  // namespace cinn::hlir::framework::pir
