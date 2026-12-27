// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// TileCompiler-specific CINN lowering driver.
//
// This is the integration point the SpacemiT TileCompiler uses to lower a PIR
// program (pd_op ops produced by SpineGraphImporter) into CINN IR. It reuses the
// op-lowering core (OpLowererImpl -> lang::LowerToAst -> IRSchedule ->
// GroupScheduler) directly, bypassing PirCompiler / CompilationCache /
// BackendCompiler (which depend on the removed LLVM-JIT Compiler::Create).

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/framework/region_lowered_func_composer.h"
#include "paddle/cinn/ir/module.h"
#include "paddle/pir/include/core/value.h"

namespace cinn::tile_compiler {
struct SpineGraphImportResult;
}

namespace cinn {
namespace hlir {
namespace framework {

/// Lowering options for TileCompilerLower.
struct TileCompilerOption {
    // SPMD target (grid size and per-thread TCM capacity).
    common::Target target{ common::MakeSpacemiTTarget() };
    // When non-empty, dump the prepared PIR (_2_pir.txt), grouped PIR
    // (_3_pir.txt), storage plan (_3_bufferization.txt), and built CINN module
    // including forward/init (_4_ir.txt) under this file-name prefix.
    std::string    dump_ir_prefix;

    uint32_t num_threads{ 1 };

    // Shared Stage-2 policy; selects ordinary epilogues and matching tiles.
    bool disable_float16_epilogue{ false };

    // Host-side compile fan-out for the tile compiler's OWN stages, served by
    // ONE temporary pool per region compile. NOT the runtime SPMD grid above.
    //   0 (default) = auto = max(1, hardware_concurrency() / 4)
    //   1           = serial (no pool worker is ever created)
    //   n > 1       = n, clamped to hardware_concurrency()
    // The resolved value never changes the compiled result: the stages it
    // parallelizes are pure in their inputs and each task writes only its own
    // result slot, so serial and parallel runs produce the same grouping, tile
    // plans, scratch layout, argument table, kernel ABI and numerics.
    uint32_t compile_threads{ 0 };

    // Group-boundary instrumentation. When set, the region composer stamps
    // `spe_profile_group` / `spe_dump_group` intrinsics between fusion groups,
    // which the EmitC codegen renders into the graph-executor ABI hooks
    // (spine_profile_group / spine_dump_tensor). Off by default — no compute is
    // affected and the generated source stays identical when both are false.
    bool enable_group_profiling{ false };
    bool enable_group_dump{ false };
};

enum class TileCompilerArgumentRole { kInternal, kInput, kInitializer, kOutput };

struct TileCompilerArgumentBinding {
    std::string              name;
    ::pir::Value             value;
    TileCompilerArgumentRole role{ TileCompilerArgumentRole::kInternal };
    int64_t                  external_index{ -1 };
    SpineBufferViewId        view_id{ 0 };
};

struct TileCompilerLowerResult {
    explicit TileCompilerLowerResult(ir::Module lowered_module) : module(std::move(lowered_module)) {}

    ir::Module                                                    module;
    std::vector<TileCompilerArgumentBinding> argument_bindings;
    std::size_t                              local_scratch_bytes{ 0 };
    SpineBufferizationResult                bufferization;
    // Per-group DDR output tensors, for the compile-option-gated group dump.
    std::vector<GroupDumpPlan>                group_dump_plan;
};

// Materialize algorithm ops and module_init; stop before axis analysis and grouping.
void RunPassesTargetSpecialization(tile_compiler::SpineGraphImportResult & imported, const TileCompilerOption & option = {});

TileCompilerLowerResult TileCompilerLowerWithMetadata(tile_compiler::SpineGraphImportResult & imported,
                                                      const TileCompilerOption &               option);

}  // namespace framework
}  // namespace hlir
}  // namespace cinn
