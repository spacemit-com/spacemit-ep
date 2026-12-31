// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/fluid_meta/pir/transforms/general/einsum_legalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_integer_legalize_pass.h"
#include "paddle/frontend/passes_infer_shape.h"

#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"

#include "paddle/fluid_meta/pir/transforms/general/attention_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_layout_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/attention_precision_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_dequant_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/patch_embed_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/rotary_embedding_fusion_pass.h"

#include "paddle/fluid_meta/pir/transforms/general/constant_folding_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/external_port_copy_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_dead_code_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/identity_op_clean_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_propagate_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/pool_global_canonicalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/adjacent_reduction_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/remove_redundant_transpose_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/se_module_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/gelu_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/geglu_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/swiglu_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/layernorm_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/matmul_canonicalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_inference_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shape_reshape_fold_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_view_canonicalize_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/concat_slice_elimination_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/slice_propagation_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/slice_to_split_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/scalar_gather_to_slice_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/shared_weight_batch_merge_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/swish_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/yolo_decode_transpose_elimination_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace cinn {
namespace tile_compiler {

FrontendPassOptions DefaultFrontendOptions(int64_t dense_accuracy_level) {
    using ::pir::QdqBinding;
    FrontendPassOptions options;
    options.fp32_attention_to_fp16 = dense_accuracy_level == 1;
    options.move_attention_casts = options.fp32_attention_to_fp16;
    options.expand_attention_fp16_region = options.fp32_attention_to_fp16;
    options.fuse_patch_embed = true;
    options.qdq.allow_native_requantization = dense_accuracy_level != 0;
    options.qdq.transport_max = true;
    options.qdq.dynamic_matmul = true;
    options.qdq.bindings = {QdqBinding::RealConv, QdqBinding::RealMatmul, QdqBinding::RuntimeMatmul,
                            QdqBinding::Reduction, QdqBinding::Normalization, QdqBinding::ExtendedPointwise};
    return options;
}

FrontendPassOptions TileFrontendOptions(int64_t dense_accuracy_level) {
    FrontendPassOptions options{ FrontendPassOptions::Inference::kDeferred, dense_accuracy_level == 1, {} };
    options.fuse_patch_embed = true;
    return options;
}

static void RunStructure(::pir::Program * program, ::pir::PirGraphContext & graph,
                         const FrontendPassOptions & frontend,
                         bool fold_shapes, ::pir::ShapeInputData * shape_inputs = nullptr) {
    const auto & options = frontend.qdq;
    ::paddle::dialect::VerifyShapeDeclarations(program->module_op().operation());
    ::pir::PassManager pm(program->module_op().ir_context());

    const auto * graph_inputs = graph.inputs;
    // Fold Shape/Slice/Concat-derived Reshape targets before composite matching
    // so downstream passes observe concrete head/channel extents.
    if (fold_shapes) pm.AddPass(graph.Bind(pir::CreateShapeReshapeFoldPass(nullptr, shape_inputs)));

    // Lower source contractions before composite matching and QDQ binding.
    pm.AddPass(graph.Bind(pir::CreateEinsumLegalizePass()));
    pm.AddPass(graph.Bind(pir::CreateMatmulIntegerLegalizePass(options.dynamic_matmul)));

    // Expose global reductions before composite matching and QDQ binding.
    pm.AddPass(graph.Bind(pir::CreateAdjacentReductionFusionPass()));
    pm.AddPass(graph.Bind(pir::CreatePoolGlobalCanonicalizePass()));

    // Composite matchers may cross internal QDQ. Bind only their final
    // boundaries afterward; ordinary QDQ round trips remain observable.
    pm.AddPass(graph.Bind(pir::CreateSwishFusionPass()));
    pm.AddPass(graph.Bind(pir::CreateGeluFusionPass()));
    pm.AddPass(graph.Bind(pir::CreateLayerNormFusionPass()));
    pm.AddPass(graph.Bind(pir::CreateAttentionFusionPass()));
    pm.AddPass(graph.Bind(pir::CreateSEModuleFusionPass(options.fuse)));
    pm.AddPass(graph.Bind(pir::CreateYoloDecodeFusionPass()));
    // DISABLED, deliberately. The decoder exists from here on, so its branches
    // can give up the layout transpose the EP inserted for a channel-major raw,
    // and the rewrite itself is verified (TileCompilerFrontendYoloDecodeLayoutTest
    // drives it directly). But it moves the decoder to a position-major raw, and
    // on K3 that costs the operator more than the three i8 transposes it removes:
    // measured on yolov8n.q at [1,144,8400], the decode goes 0.54ms -> 0.96ms
    // (f32, 8 cores) while the whole model goes 13.54ms -> 14.2ms. Keep the pass
    // and its tests; enable both again only with a position-major decoder that
    // does not reorder in the operator. See doc/tile_compiler/operator_call.md.
    // pm.AddPass(graph.Bind(pir::CreateYoloDecodeTransposeEliminationPass()));
    pm.AddPass(graph.Bind(pir::CreateQdqLegalizePass()));
    pm.AddPass(graph.Bind(pir::CreateQdqPropagatePass()));
    // Fuse trailing constant bias Add into constant-RHS MatMul before QDQ
    // binding so Q(MatMul + bias) binds as a single quantized dense op.
    pm.AddPass(graph.Bind(pir::CreateMatmulBiasFusionPass()));
    if (options.fuse) {
        pm.AddPass(graph.Bind(pir::CreateQdqFusionPass(options.allow_native_requantization)));
    }
    pm.AddPass(graph.Bind(pir::CreateConstantFoldingPass()));
    pm.AddPass(graph.Bind(pir::CreateRemoveRedundantTransposePass()));
    pm.AddPass(graph.Bind(pir::CreateMatmulTransposeFoldPass()));
    // Catch MatMul+Add exposed by RHS transpose folding before view folding.
    pm.AddPass(graph.Bind(pir::CreateMatmulBiasFusionPass()));
    // Preserve native Gather through attention matching and scale absorption.
    pm.AddPass(graph.Bind(pir::CreateScalarGatherToSlicePass()));
    pm.AddPass(graph.Bind(pir::CreateTensorViewCanonicalizePass()));
    pm.AddPass(graph.Bind(pir::CreateSliceToSplitPass()));
    pm.AddPass(graph.Bind(pir::CreateConcatSliceEliminationPass()));
    pm.AddPass(graph.Bind(pir::CreateGraphDeadCodeEliminationPass()));
    // Remove orphaned DQ edges before counting the consumers of each value.
    pm.AddPass(graph.Bind(pir::CreateSlicePropagationPass()));
    // Bias fusion exposes terminal Split views for whole-chain folding.
    pm.AddPass(graph.Bind(pir::CreateMatmulSplitBiasPass()));
    pm.AddPass(graph.Bind(pir::CreateMatmulViewFoldPass()));
    pm.AddPass(graph.Bind(pir::CreateTensorViewCanonicalizePass()));
    // Fuse GELU/Swish + gate Multiply into GeGLU/SwiGLU after Slice->Split and
    // MatMul split-bias/view canonicalization so split outputs carry refined shapes.
    pm.AddPass(graph.Bind(pir::CreateGeGLUFusionPass()));
    pm.AddPass(graph.Bind(pir::CreateSwiGLUFusionPass()));
    // Clean internal identity ops (including 1-output Split, Assign, no-op
    // Cast, and 1-input Concat) before RoPE fusion and Attention layout
    // canonicalization so identity Splits between head transposes and Attention
    // do not block rank-4 -> rank-3 lowering. Preserve Concat/Split ops that
    // directly touch graph ports so ExternalPortCopyPass still materializes
    // boundary CopyOps on degenerate pass-through graphs.
    pm.AddPass(graph.Bind(pir::CreateIdentityOpCleanPass(/*preserve_direct_port_copy=*/true)));
    // Fuse half-rotate RoPE subgraphs and canonicalize QKV/Attention head
    // layouts before external-port copies, identity cleanup, and precision passes.
    pm.AddPass(graph.Bind(pir::CreateRotaryEmbeddingFusionPass()));
    pm.AddPass(graph.Bind(pir::CreateAttentionLayoutPass()));
    pm.AddPass(graph.Bind(pir::CreateTensorViewCanonicalizePass()));
    pm.AddPass(graph.Bind(pir::CreateRemoveRedundantTransposePass()));
    pm.AddPass(graph.Bind(pir::CreateGraphDeadCodeEliminationPass()));
    // Atomic view ops (concat / split) must never straddle a caller port: an
    // edge that is a graph input or a graph output gets its own pd_op.copy so
    // the view op stays a pure alias and the data movement becomes an ordinary
    // tileable group. Runs after every fusion/legalize pass has fixed the
    // operand set and before identity clean, which still folds a single-operand
    // concat onto its (already copied) operand. See external_port_copy_pass.h.
    if (graph_inputs != nullptr) {
        pm.AddPass(graph.Bind(pir::CreateExternalPortCopyPass(*graph_inputs)));
    }
    pm.AddPass(graph.Bind(pir::CreateIdentityOpCleanPass()));
    // Precision policy follows structural/QDQ binding, before the final shape pass.
    pm.AddPass(graph.Bind(pir::CreateAttentionPrecisionPass(
        frontend.fp32_attention_to_fp16, frontend.move_attention_casts, frontend.expand_attention_fp16_region)));
    pm.AddPass(graph.Bind(pir::CreateMatmulDequantFusionPass()));
    // Catch MatMul+Add exposed by transpose folding, view folding, or real-output dequant fusion.
    pm.AddPass(graph.Bind(pir::CreateMatmulBiasFusionPass()));
    // Real-output MatMul fusion can expose a new floating Split at a caller port.
    if (graph_inputs != nullptr) {
        pm.AddPass(graph.Bind(pir::CreateExternalPortCopyPass(*graph_inputs)));
    }
    pm.AddPass(graph.Bind(pir::CreateGraphDeadCodeEliminationPass()));

    pm.Run(program);
}

void RunPassesFrontendStructure(::pir::Program * program, ::pir::PirGraphContext graph,
                                const ::pir::QdqPolicy & options, bool fp32_attention_to_fp16) {
    FrontendPassOptions frontend;
    frontend.qdq = options;
    frontend.fp32_attention_to_fp16 = fp32_attention_to_fp16;
    RunStructure(program, graph, frontend, true);
}

void RunPassesFrontendCommon(SpineGraphImportResult & imported, const FrontendPassOptions & options) {
    auto * program = imported.program.get();
    ::pir::PirGraphContext graph{imported.outputs, &imported.tensor_data, &imported.inputs};
    const bool infer = options.inference == FrontendPassOptions::Inference::kAroundStructure;
    const auto & qdq = options.qdq;
    {
        // Fold Shape/Slice/Gather/Concat-derived Reshape targets before the initial
        // symbolic shape pass so copied dynamic axes keep their original symbols
        // instead of minting fresh Broadcast trees across deep residual chains.
        bool folded_shapes = false;
        ::pir::ShapeInputData inputs;
        ::pir::PassManager pm(program->module_op().ir_context());
        auto fold = pir::CreateShapeReshapeFoldPass(&folded_shapes, infer ? &inputs : nullptr);
        pm.AddPass(graph.Bind(std::move(fold)));
        pm.Run(program);
        if (infer) RunPassesInferShape(imported, inputs);
        // A successful fold changes SSA producers, and inference can refine
        // dimensions. Without either change a second fold sees the identical IR.
        RunStructure(program, graph, options, infer || folded_shapes, infer ? &inputs : nullptr);
    }
    // Structural passes can replace constants and remove the origin of an equality.
    // Rebuild the complete analysis from the current block at every later prepare.
    if (infer) RunPassesInferShape(imported, ShapePhase::kPrepare);

    const bool extended_fusion = qdq.fuse && (qdq.dynamic_matmul || !qdq.bindings.empty());

    if (qdq.transport_max || extended_fusion) {
        // Bind after the second inference. Structural rewrites can expose new
        // QDQ boundaries and refine the dimensions used by the matchers.
        ::pir::PassManager pm(program->module_op().ir_context());
        if (qdq.transport_max) {
            pm.AddPass(graph.Bind(pir::CreateQdqPropagatePass(qdq.transport_max)));
        }
        if (extended_fusion) {
            pm.AddPass(graph.Bind(pir::CreateExtendedQdqFusionPass(
                qdq.bindings, qdq.dynamic_matmul, qdq.allow_native_requantization)));
        }
        // Max transport may expose a different output encoding; the ordinary
        // binder folds that DQ/Q to requantize without widening its compute set.
        if (qdq.fuse) pm.AddPass(graph.Bind(pir::CreateQdqFusionPass(qdq.allow_native_requantization)));
        if (options.expand_attention_fp16_region) {
            pm.AddPass(graph.Bind(pir::CreateHalfDynamicQuantizeCleanPass()));
        }
        pm.AddPass(graph.Bind(pir::CreateGraphDeadCodeEliminationPass()));
        pm.Run(program);
    }

    if (options.fuse_patch_embed) {
        int64_t            fused_patch_embeds = 0;
        ::pir::PassManager patch_pm(program->module_op().ir_context());
        patch_pm.AddPass(graph.Bind(pir::CreatePatchEmbedFusionPass(&fused_patch_embeds)));
        patch_pm.Run(program);
        if (fused_patch_embeds > 0) {
            ::pir::PassManager cleanup_pm(program->module_op().ir_context());
            cleanup_pm.AddPass(graph.Bind(pir::CreateRemoveRedundantTransposePass()));
            cleanup_pm.AddPass(graph.Bind(pir::CreateGraphDeadCodeEliminationPass()));
            cleanup_pm.Run(program);
            if (infer) RunPassesInferShape(imported, ShapePhase::kPrepare);
        }
    }

    // Run shared-weight batch merge after every QDQ propagation/fusion round
    // (both structural and Default consumer-specific) so inserted axis-0
    // Concat/Split views never block Q/DQ binding or demote INT8 ops to float.
    // AttentionPrecisionPass and MatmulDequantFusionPass already ran in
    // RunPassesFrontendStructure before batch merge and need not re-run: batch
    // merge only combines already-fused ops in its batch-independent whitelist
    // (which excludes Attention) and does not expose new MatMul+DQ patterns.
    int64_t            merged_regions = 0;
    ::pir::PassManager merge_pm(program->module_op().ir_context());
    merge_pm.AddPass(graph.Bind(pir::CreateSharedWeightBatchMergePass({}, &merged_regions)));
    merge_pm.Run(program);

    if (merged_regions > 0) {
        ::pir::PassManager cleanup_pm(program->module_op().ir_context());
        cleanup_pm.AddPass(graph.Bind(pir::CreateConcatSliceEliminationPass()));
        cleanup_pm.AddPass(graph.Bind(pir::CreateGraphDeadCodeEliminationPass()));
        cleanup_pm.AddPass(graph.Bind(pir::CreateExternalPortCopyPass(imported.inputs)));
        cleanup_pm.AddPass(graph.Bind(pir::CreateIdentityOpCleanPass()));
        cleanup_pm.AddPass(graph.Bind(pir::CreateGraphDeadCodeEliminationPass()));
        cleanup_pm.Run(program);
        if (infer) RunPassesInferShape(imported, ShapePhase::kPrepare);
    }
}

}  // namespace tile_compiler
}  // namespace cinn
