// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/frontend/passes_target_specialization.h"
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/gather_utils.h"

#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/lowering_pass/utils.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_prepack_hoist_pass.h"
#include "paddle/cinn/hlir/framework/op_lowering.h"
#include "paddle/cinn/hlir/framework/pir/op_lowering_group.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/framework/pir_compiler.h"
#include "paddle/cinn/hlir/framework/region_lowered_func_composer.h"
#include "paddle/cinn/hlir/framework/spine_group_lowering.h"
#include "paddle/cinn/hlir/framework/spine_tile_geometry.h"
#include "paddle/cinn/hlir/framework/spine_value_names.h"
#include "paddle/cinn/hlir/op/use_ops.h"
#include "paddle/cinn/hlir/spe/tile_scalar_sharing.h"
#include "paddle/cinn/ir/ir_printer.h"
#include "paddle/cinn/optim/spmd_alloc_temp_buffers_pass.h"
#include "paddle/cinn/optim/spmd_merge_tile_loops_pass.h"
#include "paddle/cinn/pass/pass_manager.h"
#include "paddle/cinn/utils/task_pool.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/program.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_dialect.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace cinn {
namespace hlir {
namespace framework {

namespace {

// Validate whole-operator contracts before Stage 2 can mutate their inputs.
void ValidateNativeOperations(const ::pir::Block & block) {
    for (const auto & op : block) {
        if (FindOperatorCallSpec(op.name())) ValidateWholeOperator(op);
        if (op.name() == "pd_op.gather") ::paddle::dialect::ValidateGatherOperation(op);
        if (op.name() == "pd_op.gather_elements") ::paddle::dialect::ValidateGatherElementsOperation(op);
        for (uint32_t r = 0; r < op.num_regions(); ++r) {
            for (const auto & nested : op.region(r)) ValidateNativeOperations(nested);
        }
    }
}

}  // namespace

void RunPassesTargetSpecialization(tile_compiler::SpineGraphImportResult & imported, const TileCompilerOption & option) {
    RunPassesTargetSpecialization(imported, option.target,
                                  TileSpecializationOptions(option.disable_float16_epilogue, option.dump_ir_prefix));
}

TileCompilerLowerResult TileCompilerLowerWithMetadata(tile_compiler::SpineGraphImportResult & imported,
                                                      const TileCompilerOption &              option) {
    PADDLE_ENFORCE_NOT_NULL(imported.program.get(), ::common::errors::InvalidArgument("TileCompilerLower: null program"));
    dialect::ir::FoldAssignValueViewParameters(*imported.program->block(), &imported.outputs);
    ValidateNativeOperations(*imported.program->block());
    VerifyLogicalShapes(*imported.program);
    RunPassesTargetSpecialization(imported, option);

    auto *       program = imported.program.get();
    auto &       outputs = imported.outputs;
    const auto & target  = option.target;

    // Stage-3 pipeline: the grouping decision is materialized into the PIR
    // graph (pd_op.parallel_dispatch regions); the lowering driver walks that
    // program directly, so the IR is the single source of truth between passes.
    // The per-op axis-role table is computed once here, before group cluster
    // reparents the algorithm ops into parallel_dispatch regions, and is fed to
    // the lowering driver (the Operation* keys stay stable across reparenting).
    // ONE temporary pool for this region compile: created before the first
    // parallel stage and destroyed before this function returns. It is never a
    // static, never shared across regions/graphs/executors, and lives on this
    // stack frame. A `compile_threads` of 1 resolves to no workers at all.
    cinn::utils::TaskPool pool(option.compile_threads);
    VLOG(3) << "tile_compiler compile_threads requested=" << option.compile_threads
            << " resolved=" << pool.threads();

    cinn::dialect::ir::AxisRoleMap axis_role_map = cinn::dialect::ir::RunAxisRoleAnalysis(program);
    dialect::ir::RunGroupCluster(program, outputs, target, option.num_threads, axis_role_map, &pool);
    VerifyLogicalShapes(*program);

    // Stage-3 dump: one pd_op.parallel_dispatch region per group — its body
    // holds the group's compute ops (with extract_tensor/insert_tensor boundary
    // markers), so this snapshot shows exactly how the planner distributed ops.
    if (!option.dump_ir_prefix.empty()) {
        std::ofstream dump(option.dump_ir_prefix + "_3_pir.txt");
        program->Print(dump);
    }

    auto bufferized = RunSpineBufferization(*program, imported.inputs, imported.constant_bindings.sources, outputs, axis_role_map,
                                            option.enable_group_dump);
    if (!option.dump_ir_prefix.empty()) {
        std::ofstream dump(option.dump_ir_prefix + "_3_bufferization.txt");
        bufferized.Dump(dump);
    }

    // Serial prefix: the program-wide value->name table, built once over the
    // bufferized program and read-only from here on. It must precede the Stage-4
    // fan-out (every worker names through it) and it needs bufferization's
    // output, so it cannot move any earlier.
    const SpineValueNames names(bufferized, *program);

    // Stage-4: SpineGroupLowering lowers each parallel_dispatch region into a
    // device function — one parallel task per group — and the region composer
    // merges them into the single entry point. The built module is dumped with
    // both forward and init functions.
    SpineGroupLoweringDriver driver(target, option.num_threads, &pool);
    driver.SetAxisRoleMap(std::move(axis_role_map));
    auto                     lowered_groups = driver.Run(program, bufferized, names);
    RegionLoweredFuncComposer composer;
    const auto execution_plan = BuildSpineGroupExecutionPlan(lowered_groups, bufferized, option.enable_group_dump);
    if (!option.dump_ir_prefix.empty()) {
        std::ofstream dump(option.dump_ir_prefix + "_4_execution_plan.txt");
        execution_plan.Dump(dump);
    }
    auto composed = composer.ComposeWithMetadata(lowered_groups, execution_plan, option.enable_group_profiling);
    auto                      region_func = composed.func;
    spe::ShareTileScalars(region_func, target);

    ir::Module::Builder builder(common::UniqName("tile_compiler_module"), target);
    builder.AddFunctionWithoutOptim(region_func);
    if (lowered_groups.init_func.defined()) {
        builder.AddFunctionWithoutOptim(lowered_groups.init_func);
    }
    TileCompilerLowerResult result(builder.Build());
    if (!option.dump_ir_prefix.empty()) {
        std::ofstream dump(option.dump_ir_prefix + "_4_ir.txt");
        dump << result.module;
    }
    result.local_scratch_bytes = composed.local_scratch_bytes;
    result.group_dump_plan     = std::move(composed.group_dump_plan);

    // Every descriptor has a stable ViewId, including copy-only write views.
    // The composer may clone names, but never rediscovers storage identity.
    for (std::size_t id = 0; id < bufferized.views().size(); ++id) {
        const auto & view = bufferized.View(id);
        const auto & buffer = bufferized.Buffer(view.buffer_id);
        TileCompilerArgumentBinding binding;
        binding.name = view.tensor->name;
        binding.value = view.value;
        binding.view_id = id;
        binding.external_index = buffer.external_index;
        switch (buffer.owner) {
            case SpineBufferOwner::kInput: binding.role = TileCompilerArgumentRole::kInput; break;
            case SpineBufferOwner::kOutput: binding.role = TileCompilerArgumentRole::kOutput; break;
            case SpineBufferOwner::kInitializer: binding.role = TileCompilerArgumentRole::kInitializer; break;
            default: break;
        }
        result.argument_bindings.push_back(std::move(binding));
    }
    result.bufferization = std::move(bufferized);
    return result;
}

// Stub for the retained reference in lowering_pass/utils.cc (GetJitKernelAttr).
// The TileCompiler path uses TileCompilerLowerWithMetadata directly and never
// drives the pass-pipeline PirCompiler; this only keeps the excluded
// pir_compiler.cc symbol linkable for executables.
std::vector<pir::CINNKernelInfo> PirCompiler::Build(const std::vector<pir::OpLoweringGroupPtr> & /*groups*/) {
    throw std::runtime_error("PirCompiler::Build is unavailable on the TileCompiler path; use TileCompilerLowerWithMetadata");
}

}  // namespace framework
}  // namespace hlir
}  // namespace cinn
