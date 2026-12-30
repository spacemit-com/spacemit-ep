// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/frontend/passes_target_specialization.h"
#include <fstream>
#include <unordered_set>
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/gather_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_epilogue_fusion_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_conv_add_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_dead_code_elimination_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_matmul_rows_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_prepack_hoist_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_weight_copy_pass.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/common_subexpression_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_dialect.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace cinn::hlir::framework {
namespace {

// Validate semantic contracts before mutation. Unknown dimensions remain legal;
// TileCompiler's lowering consumer separately requires concrete storage.
void ValidateOperationContracts(const ::pir::Block & block) {
    for (const auto & op : block) {
        if (FindOperatorCallSpec(op.name())) ValidateWholeOperator(op, false);
        if (op.name() == "pd_op.gather") ::paddle::dialect::ValidateGatherOperation(op, false);
        if (op.name() == "pd_op.patch_embed" || op.name() == "pd_op.patch_embed_mmt4d") {
            std::vector<::pir::Type> types;
            types.reserve(op.num_operands());
            for (uint32_t i = 0; i < op.num_operands(); ++i) {
                const auto v = op.operand_source(i);
                types.push_back(v ? v.type() : ::pir::Type{});
            }
            if (op.name() == "pd_op.patch_embed") {
                ::paddle::dialect::ValidatePatchEmbed(types, op.attributes(), false);
            } else {
                ::paddle::dialect::ValidatePatchEmbedMmt4d(types, op.attributes(), false);
            }
        }
        if (op.name() == "pd_op.quantize_linear" || op.name() == "pd_op.dequantize_linear") {
            PADDLE_ENFORCE_EQ(op.num_operands() == 3 && op.num_results() == 1 &&
                              op.operand_source(0) && op.operand_source(1) && op.operand_source(2), true,
                              ::common::errors::InvalidArgument("Q/DQ requires data, scale, zero point and one result"));
            const auto integer = op.name() == "pd_op.quantize_linear" ? op.result(0) : op.operand_source(0);
            PADDLE_ENFORCE_EQ(::pir::ValueDtype(integer) == ::pir::ValueDtype(op.operand_source(2)), true,
                              ::common::errors::InvalidArgument("Q/DQ integer data and zero point dtypes must match"));
            PADDLE_ENFORCE_EQ(::pir::ValueDims(op.operand_source(1)) == ::pir::ValueDims(op.operand_source(2)), true,
                              ::common::errors::InvalidArgument("Q/DQ scale and zero point shapes must match"));
        }
        for (uint32_t r = 0; r < op.num_regions(); ++r)
            for (const auto & nested : op.region(r)) ValidateOperationContracts(nested);
    }
}

// Check SSA dominance, graph output visibility and the type constraints of
// module_init and copy. An init result is visible only after its body.
void VerifyValueDominanceAndTypes(::pir::Block *                    block,
                                  std::unordered_set<::pir::Value>  available,
                                  const std::vector<::pir::Value> * outputs = nullptr) {
    for (auto arg : block->args()) {
        available.insert(arg);
    }
    for (auto & op : *block) {
        for (uint32_t i = 0; i < op.num_operands(); ++i) {
            auto input = op.operand_source(i);
            PADDLE_ENFORCE_EQ(!input || available.count(input) != 0, true,
                              ::common::errors::InvalidArgument("Stage-2 operand does not dominate %s", op.name()));
        }
        for (uint32_t r = 0; r < op.num_regions(); ++r) {
            for (auto & nested : op.region(r)) {
                VerifyValueDominanceAndTypes(&nested, available);
            }
        }
        if (auto init = op.dyn_cast<::paddle::dialect::ModuleInitOp>()) {
            PADDLE_ENFORCE_EQ(!init.body()->empty() && init.body()->back().isa<::pir::YieldOp>(), true,
                              ::common::errors::InvalidArgument("Stage-2 module_init requires cf.yield"));
            auto & yield = init.body()->back();
            PADDLE_ENFORCE_EQ(yield.num_operands(), init.num_results(),
                              ::common::errors::InvalidArgument("Stage-2 init yield/result count mismatch"));
            for (uint32_t i = 0; i < init.num_results(); ++i) {
                PADDLE_ENFORCE_EQ(yield.operand_source(i).type() == init.result(i).type(), true,
                                  ::common::errors::InvalidArgument("Stage-2 init yield/result type mismatch"));
            }
        }
        if (op.isa<::paddle::dialect::CopyOp>()) {
            PADDLE_ENFORCE_EQ(op.num_operands() == 1 && op.num_results() == 1, true,
                              ::common::errors::InvalidArgument("Stage-2 copy requires one input and output"));
            const auto input = op.operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
            const auto output = op.result(0).type().dyn_cast<::pir::DenseTensorType>();
            PADDLE_ENFORCE_EQ(input && output && input.dims() == output.dims() && input.dtype() == output.dtype(), true,
                              ::common::errors::InvalidArgument("Stage-2 copy must preserve logical shape and dtype"));
        }
        for (uint32_t i = 0; i < op.num_results(); ++i) {
            available.insert(op.result(i));
        }
    }
    if (outputs) {
        for (auto output : *outputs) {
            PADDLE_ENFORCE_EQ(output && available.count(output) != 0, true,
                              ::common::errors::InvalidArgument("Stage-2 graph output is not a live top-level value"));
        }
    }
}

void FinalizeConstantBindings(tile_compiler::SpineGraphImportResult & imported) {
    tile_compiler::ConstantBindings bindings;
    std::unordered_set<::pir::Value> forward(imported.outputs.begin(), imported.outputs.end());
    for (auto & op : *imported.program->block()) {
        if (auto init = op.dyn_cast<::paddle::dialect::ModuleInitOp>()) {
            PADDLE_ENFORCE_EQ(bindings.init == nullptr, true,
                              ::common::errors::InvalidArgument("Expected at most one module_init"));
            bindings.init = &op;
            const auto & yield = init.body()->back();
            for (uint32_t i = 0; i < init.num_results(); ++i) {
                const auto source = yield.operand_source(i);
                PADDLE_ENFORCE_EQ(source && source.defining_op() && source.defining_op()->GetParent() == init.body(),
                                  true, ::common::errors::InvalidArgument("Unmaterialized module_init result"));
                bindings.exports.emplace_back(init.result(i), source);
            }
        } else {
            for (auto input : op.operands_source()) {
                if (input && imported.tensor_data.IsInitializer(input)) forward.insert(input);
            }
        }
    }
    // Uses include captures in module_init. Outputs, however, are not SSA
    // users. Preserve registration order and permit metadata-only lowering.
    for (auto value : imported.tensor_data.Initializers()) {
        if (forward.count(value)) {
            bindings.direct.push_back(value);
        } else if (value.use_empty()) {
            imported.tensor_data.ReleasePayload(value);
            continue;
        }
        bindings.sources.push_back(value);
    }
    imported.constant_bindings = std::move(bindings);
}

}  // namespace

TargetSpecializationOptions DefaultSpecializationOptions(bool disable_float16_epilogue) {
    TargetSpecializationOptions options;
    options.disable_float16_epilogue = disable_float16_epilogue;
    options.enable_conv_add_fusion = true;
    auto & policy = options.algorithms;
    policy.conv_transpose = dialect::ir::OpSpecializationPolicy::ConvTransposePlan::kRuntimeNd;
    policy.real_conv_transpose_output = true;
    policy.dynamic_zero_point = true;
    policy.fp32_conv_reduction = true;
    policy.deform_conv2d = dialect::ir::OpSpecializationPolicy::DeformConvPlan::kNative;
    policy.patch_embed = true;
    policy.matmul.promote_vectors = true;
    policy.matmul.prepacked_transpose_a = true;
    policy.matmul.require_fixed_positive_rhs = true;
    policy.matmul.require_quantized_initializer = true;
    return options;
}

TargetSpecializationOptions TileSpecializationOptions(bool disable_float16_epilogue, const std::string & dump_ir_prefix) {
    TargetSpecializationOptions options;
    options.disable_float16_epilogue = disable_float16_epilogue;
    options.enable_conv_add_fusion   = true;
    options.dump_ir_prefix           = dump_ir_prefix;
    return options;
}

void RunPassesTargetSpecialization(tile_compiler::SpineGraphImportResult & imported, const common::Target & target,
                                   const TargetSpecializationOptions & options) {
    ::pir::Program *            program = imported.program.get();
    std::vector<::pir::Value> & outputs = imported.outputs;
    PADDLE_ENFORCE_NOT_NULL(program, ::common::errors::InvalidArgument("Shared Stage2: null program"));
    ::paddle::dialect::VerifyShapeDeclarations(program->module_op().operation());
    ValidateOperationContracts(*program->block());

    // Stage-2 pass pipeline: normalize shared matrix rows only when the target
    // block geometry proves padding savings, then specialize generic conv2d / matmul into
    // the mmt4d algorithm-family ops (mb/nb/kb/epilogue materialized as op
    // attrs), fold a trailing relu into the epilogue, deduplicate the
    // identical pure ops those two passes materialize (each relu/relu6 conv
    // emits its own zero/limit pd_op.full bound), copy external initializers
    // into internally-owned buffers (pd_op.copy), then hoist the constant-fed
    // weight packs and copies into a pd_op.module_init region. These run BEFORE
    // grouping so the grouping/lowering layer sees only algorithm ops +
    // elementwise.
    // The prepack-hoist pass materializes a cf.yield (module_init region), so the
    // control-flow dialect must be registered first (same rule as RunGroupCluster).
    ::pir::IrContext::Instance()->GetOrRegisterDialect<::pir::ControlFlowDialect>();
    {
        ::pir::PassManager pm(::pir::IrContext::Instance());
        ::pir::PirGraphContext graph{outputs, &imported.tensor_data, &imported.inputs};
        pm.AddPass(graph.Bind(dialect::ir::CreateMatmulRowsPass(target)));
        pm.AddPass(graph.Bind(dialect::ir::CreateOpSpecializationPass(
            target, options.disable_float16_epilogue, options.algorithms)));
        pm.AddPass(graph.Bind(dialect::ir::CreateEpilogueFusionPass()));
        if (options.enable_conv_add_fusion)
            pm.AddPass(graph.Bind(dialect::ir::CreateConvAddFusionPass(target, options.disable_float16_epilogue)));
        pm.AddPass(graph.Bind(::pir::CreateGraphDeadCodeEliminationPass()));
        pm.AddPass(graph.Bind(::pir::CreateCommonSubexpressionEliminationPass()));
        const auto & initializers = imported.tensor_data.Initializers();
        pm.AddPass(graph.Bind(dialect::ir::CreateWeightCopyPass(initializers)));
        pm.AddPass(graph.Bind(dialect::ir::CreatePrepackHoistPass(initializers)));
        PADDLE_ENFORCE_EQ(pm.Run(program), true,
                          ::common::errors::Fatal("spine stage-2 pass pipeline failed"));
    }

    VerifyValueDominanceAndTypes(program->block(), {}, &outputs);
    FinalizeConstantBindings(imported);
    // Only fusion and specialization consume these exact proof statistics.
    imported.tensor_data.ClearInt8Statistics();

    // Stage-2 dump: the algorithm ops (conv2d_im2col_mmt4d / conv2d_dw /
    // matmul_mmt4d_constant) and the hoisted module_init are materialized, but
    // grouping has not run yet — this is the pre-grouping PIR snapshot.
    if (!options.dump_ir_prefix.empty()) {
        std::ofstream dump(options.dump_ir_prefix + "_2_pir.txt");
        program->Print(dump);
    }
}

}  // namespace cinn::hlir::framework
