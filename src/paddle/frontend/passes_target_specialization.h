// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include <string>
#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.h"
namespace cinn::tile_compiler { struct SpineGraphImportResult; }
namespace cinn::hlir::framework {
struct TargetSpecializationOptions {
    std::string dump_ir_prefix;
    bool disable_float16_epilogue{false};
    bool enable_conv_add_fusion{true};
    dialect::ir::OpSpecializationPolicy algorithms;
};

TargetSpecializationOptions DefaultSpecializationOptions(bool disable_float16_epilogue = false);
TargetSpecializationOptions TileSpecializationOptions(bool disable_float16_epilogue, const std::string & dump_ir_prefix);

// Shared target-specific specialization and constant preparation. Symbolic
// dimensions remain legal; static-only rules skip ineligible operations.
void RunPassesTargetSpecialization(tile_compiler::SpineGraphImportResult & imported,
                                   const common::Target & target,
                                   const TargetSpecializationOptions & options = {});
}  // namespace cinn::hlir::framework
