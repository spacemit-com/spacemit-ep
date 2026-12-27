// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/cinn/hlir/framework/op_lowering_impl_base.h"
#include "paddle/cinn/hlir/framework/pir/op_lowering_group.h"
#include "paddle/cinn/hlir/framework/pir/spine_op_lowering_impl.h"
#include "paddle/cinn/utils/task_pool.h"

namespace cinn::hlir::framework {

/// The lowered representation of one immutable Spine group.
///
/// The complete wrapper is retained because a target may also emit an x86
/// fallback function. `device_func` and `device_predicate` expose the single
/// device entry point consumed by the Spine region composer.
struct SpineGroupLoweringResult {
    std::size_t                                       group_index{ 0 };
    std::vector<::pir::Value>                         inputs;
    std::vector<::pir::Value>                         outputs;
    BucketLoweredFuncsWrapper                         funcs;
    ir::SymbolicPredicate                             device_predicate;
    ir::LoweredFunc                                   device_func;
    ir::SymbolicPredicate                             predicate;
    std::size_t                                       local_scratch_bytes{ 0 };
    std::vector<std::pair<std::string, ::pir::Value>> argument_values;
    std::vector<pir::TileOpLoweringMetadata>          tile_ops;
    // Derived from final executable IR, including prepare/copy and nested
    // scalar effects. Metadata-only groups keep bindings but emit no body.
    bool                                              is_zero_copy{ false };
};

struct SpineGroupLoweringResults {
    std::vector<SpineGroupLoweringResult> groups;

    /// The standalone `spine_init` device function lowered from the program's
    /// `pd_op.module_init` region (constant-folded weight packs). Undefined when
    /// the program has no init region. It lives beside the composed region
    /// function in the module — the codegen recognizes it by name.
    ir::LoweredFunc init_func;

    /// (buffer-name, pir::Value) bindings for every init argument, mirroring the
    /// per-group `argument_values`. The host uses these to map init args to its
    /// initializer / slot tables.
    std::vector<std::pair<std::string, ::pir::Value>> init_argument_values;

};

/// Enforce the group-loop contract: one top-level parallel loop and no nested
/// parallel loop anywhere in its body.
void ValidateSpineGroupParallelStructure(const ir::LoweredFunc & function);

/// Validate static tile-plan coverage and the metadata/IR invariants required
/// by the first ScalarBody TileCompiler implementation.
void ValidateOperationTilePlanCoverage(const OperationTilePlan & plan);

void ValidateSpineTileLowering(const std::vector<::pir::Operation *> & compute_ops,
                               const SpineGroupLoweringResult &        lowered_group);

class SpineGroupLoweringDriver {
  public:
    /// `pool` is the TEMPORARY compile pool owned by the caller
    /// (TileCompilerLowerWithMetadata); nullptr runs the fan-out inline. The
    /// pool never outlives the compile and is never shared between regions.
    explicit SpineGroupLoweringDriver(const common::Target & target, uint32_t num_threads = 1,
                                      utils::TaskPool * pool = nullptr)
        : target_(target), num_threads_(num_threads), pool_(pool) {}

    /// Feed the program-level axis-role table (produced by RunAxisRoleAnalysis
    /// before group cluster). Lowering reads each op's reduce axes from it. The
    /// table is OWNED here and only BORROWED by each per-group lowerer, so the
    /// fan-out deep-copies it once instead of once per group.
    void SetAxisRoleMap(cinn::dialect::ir::AxisRoleMap axis_role_map) {
        axis_role_map_ = std::move(axis_role_map);
    }

    /// Lower a clustered program: walk the top-level `pd_op.parallel_dispatch`
    /// ops and lower each region. The program is the single source of truth — no
    /// de-sugared group struct crosses this boundary. Final graph outputs retain
    /// their caller-owned storage when used as concat inputs.
    ///
    /// `names` is the program-wide, read-only value→name table built before this
    /// call (SpineValueNames); every worker reads it, none writes it.
    SpineGroupLoweringResults Run(const ::pir::Program * program,
                                  const SpineBufferizationResult & buffers,
                                  const SpineValueNames &          names) const;

    uint32_t num_threads() const { return num_threads_; }

  private:
    /// Lower ONE bufferized group. Pure in (index, interface, buffers, names,
    /// operator_ordinal): it writes no state the caller can observe except its
    /// own return value, so the groups of a program may be lowered concurrently.
    /// `operator_ordinal` is -1 for every group that is not a whole operator, and
    /// otherwise the 0-based, contiguous whole-operator ordinal the caller
    /// computed serially in program order (see the comment on `Run`).
    SpineGroupLoweringResult LowerOneGroup(std::size_t                       index,
                                           const SpineGroupBufferInterface & interface,
                                           const SpineBufferizationResult &  buffers,
                                           const SpineValueNames &           names,
                                           int64_t                           operator_ordinal) const;

    common::Target                 target_;
    uint32_t                       num_threads_{ 1 };
    utils::TaskPool *              pool_{ nullptr };  // borrowed; owned by the caller
    cinn::dialect::ir::AxisRoleMap axis_role_map_;
};

}  // namespace cinn::hlir::framework
