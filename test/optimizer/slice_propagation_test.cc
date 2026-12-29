// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer_test_utils.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/fluid_meta/pir/transforms/general/slice_propagation_pass.h"
#include "paddle/frontend/passes_infer_shape.h"

namespace spacemit::optimizer_test {
namespace {
namespace fe = cinn::tile_compiler;
using namespace core::dtype;

void Slice(SpineGraphTestBuilder & b,
           InitializerData &       data,
           const std::string &     input,
           const std::string &     output,
           int64_t                 axis,
           int64_t                 start,
           int64_t                 end,
           int64_t                 step = 1) {
    AddI64Init(b, data, output + "s", { start });
    AddI64Init(b, data, output + "e", { end });
    AddI64Init(b, data, output + "a", { axis });
    AddI64Init(b, data, output + "d", { step });
    b.AddNode(output + "_slice", "Slice", { input, output + "s", output + "e", output + "a", output + "d" }, { output })
        .SetSinceVersion(13);
}

TEST(SlicePropagation, SharedRowsBroadcastAndScalarGather) {
    for (bool tile : { false, true }) {
        SpineGraphTestBuilder b("shared_rows");
        InitializerData       data;
        b.AddInput("x", { 2, 7, 5 }, kFloat32);
        b.AddInput("bias", { 1, 1, 3 }, kFloat32);
        b.AddInitializer("w", { 5, 3 }, kFloat32);
        data["w"] = Bytes<float>(std::vector<float>(15, 0.5f));
        b.AddInitializer("idx", {}, kInt64);
        data["idx"] = Bytes<int64_t>({ -2 });
        for (auto name : { "m", "a", "r", "sum" }) {
            b.AddTensor(name, { 2, 7, 3 }, kFloat32);
        }
        b.AddOutput("y", { 2, 3 }, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "m" });
        b.AddNode("add", "Add", { "m", "bias" }, { "a" });
        b.AddNode("act", "Relu", { "a" }, { "r" });
        b.AddNode("residual", "Add", { "r", "m" }, { "sum" });
        b.AddNode("select", "Gather", { "sum", "idx" }, { "y" }).AddAttribute("axis", 1);
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        ASSERT_EQ(FindOps(*ir.program, "pd_op.gather").size(), 1u);
        fe::RunPassesFrontendCommon(ir, tile ? fe::TileFrontendOptions(0) : fe::DefaultFrontendOptions(0));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
        const auto mm = FindOps(*ir.program, "pd_op.matmul");
        ASSERT_EQ(mm.size(), 1u);
        EXPECT_EQ(pir::ValueDims(mm[0]->result(0)), (SpineDims{ 2, 1, 3 }));
        EXPECT_EQ(mm[0]->result(0).use_count(), 2u);
        const auto slices = FindOps(*ir.program, "pd_op.slice");
        ASSERT_EQ(slices.size(), 1u);
        EXPECT_EQ(mm[0]->operand_source(0), slices[0]->result(0));
        EXPECT_EQ(pir::IntArrayAttr(slices[0], "starts"), (SpineDims{ 5 }));
        EXPECT_EQ(pir::ValueDims(ir.outputs.at(0)), (SpineDims{ 2, 3 }));
    }
}

TEST(SlicePropagation, MapsStaticViewAndPermutation) {
    SpineGraphTestBuilder b("views");
    InitializerData       data;
    b.AddInput("x", { 6, 2, 4 }, kFloat32);
    b.AddTensor("x1", { 6, 2, 4 }, kFloat32);
    b.AddTensor("t", { 2, 6, 4 }, kFloat32);
    b.AddTensor("v", { 2, 6, 2, 2 }, kFloat32);
    b.AddOutput("y", { 2, 3, 2, 2 }, kFloat32);
    AddI64Init(b, data, "shape", { 2, 6, 2, 2 });
    b.AddNode("relu", "Relu", { "x" }, { "x1" });
    b.AddNode("transpose", "Transpose", { "x1" }, { "t" }).AddAttribute("perm", std::vector<int>{ 1, 0, 2 });
    b.AddNode("reshape", "Reshape", { "t", "shape" }, { "v" });
    Slice(b, data, "v", "y", -3, 2, 5);
    auto graph = b.Build();
    auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    fe::RunPassesFrontendCommon(ir);
    ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
    const auto slices = FindOps(*ir.program, "pd_op.slice");
    ASSERT_EQ(slices.size(), 1u);
    EXPECT_EQ(slices[0]->operand_source(0), ir.inputs[0]);
    EXPECT_EQ(pir::IntArrayAttr(slices[0], "axes"), (SpineDims{ 0 }));
    EXPECT_EQ(pir::ValueDims(slices[0]->result(0)), (SpineDims{ 3, 2, 4 }));
    EXPECT_EQ(pir::ValueDims(ir.outputs[0]), (SpineDims{ 2, 3, 2, 2 }));
}

TEST(SlicePropagation, ExplicitFeatureQdqPreservesEncoding) {
    SpineGraphTestBuilder b("explicit_qdq");
    InitializerData       data;
    b.AddInput("x", { 7, 3 }, kFloat32);
    AddEncoding(b, data, "q", 0.125f, -7);
    AddEncoding(b, data, "d", 0.25f, 4);
    b.AddTensor("codes", { 7, 3 }, kInt8);
    b.AddTensor("decoded", { 7, 3 }, kFloat32);
    b.AddOutput("y", { 2, 3 }, kFloat32);
    b.AddNode("q", "QuantizeLinear", { "x", "q_scale", "q_zero" }, { "codes" });
    b.AddNode("dq", "DequantizeLinear", { "codes", "d_scale", "d_zero" }, { "decoded" });
    Slice(b, data, "decoded", "y", 0, 1, 3);
    auto   graph = b.Build();
    auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    auto * old   = FindOps(*ir.program, "pd_op.quantize_linear").at(0);
    auto   scale = old->operand_source(1), zero = old->operand_source(2);
    auto   dscale = ir.outputs[0].defining_op()->operand_source(0).defining_op()->operand_source(1);
    RunPirPass(ir, pir::CreateSlicePropagationPass());
    auto * dq = ir.outputs[0].defining_op();
    ASSERT_EQ(dq->name(), "pd_op.dequantize_linear");
    auto * q = dq->operand_source(0).defining_op();
    ASSERT_EQ(q->name(), "pd_op.quantize_linear");
    EXPECT_EQ(pir::ValueDims(q->result(0)), (SpineDims{ 2, 3 }));
    EXPECT_EQ(q->operand_source(0).defining_op()->name(), "pd_op.slice");
    EXPECT_EQ(q->operand_source(1), scale);
    EXPECT_EQ(q->operand_source(2), zero);
    EXPECT_EQ(dq->operand_source(1), dscale);
    EXPECT_NE(dscale, scale);
}

TEST(SlicePropagation, NormalizationAndSharedOutputBarriers) {
    enum Case { DefaultAxis, Exported, NormalizedAxis, Strided, Conflicting };

    for (auto mode : { DefaultAxis, Exported, NormalizedAxis, Strided, Conflicting }) {
        SCOPED_TRACE(mode);
        SpineGraphTestBuilder b("norm");
        InitializerData       data;
        b.AddInput("x", { 6, 4 }, kFloat32);
        b.AddInput("g", { 4 }, kFloat32);
        if (mode == Exported) {
            b.AddOutput("n", { 6, 4 }, kFloat32);
        } else {
            b.AddTensor("n", { 6, 4 }, kFloat32);
        }
        auto & ln = b.AddNode("ln", "LayerNormalization", { "x", "g" }, { "n" });
        if (mode != DefaultAxis) {
            ln.AddAttribute("axis", -1);
        }
        b.AddOutput("y", mode == NormalizedAxis ? SpineDims{ 6, 2 } : SpineDims{ 2, 4 }, kFloat32);
        Slice(b, data, "n", "y", mode == NormalizedAxis ? 1 : 0, 0, mode == Strided ? 4 : 2, mode == Strided ? 2 : 1);
        if (mode == Conflicting) {
            b.AddOutput("z", { 2, 4 }, kFloat32);
            Slice(b, data, "n", "z", 0, 3, 5);
        }
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        fe::RunPassesFrontendCommon(ir);
        const auto norms = FindOps(*ir.program, "pd_op.layer_norm");
        ASSERT_EQ(norms.size(), 1u);
        EXPECT_EQ(pir::ValueDims(norms[0]->result(0)), mode == DefaultAxis ? (SpineDims{ 2, 4 }) : (SpineDims{ 6, 4 }));
        ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
    }
}

TEST(SlicePropagation, BoundInt8MatmulKeepsWeightsAndFeatureScales) {
    SpineGraphTestBuilder b("bound_int8");
    InitializerData       data;
    b.AddInput("x", { 9, 5 }, kInt8);
    b.AddInitializer("w", { 5, 11 }, kInt8);
    data["w"] = Bytes(std::vector<int8_t>(55, 3));
    AddEncoding(b, data, "x", .25f, 2);
    AddEncoding(b, data, "w", .125f, 0);
    AddEncoding(b, data, "o", .5f, -1);
    b.AddTensor("dx", { 9, 5 }, kFloat32);
    b.AddTensor("dw", { 5, 11 }, kFloat32);
    b.AddTensor("m", { 9, 11 }, kFloat32);
    b.AddTensor("q", { 9, 11 }, kInt8);
    b.AddTensor("deq", { 9, 11 }, kFloat32);
    b.AddOutput("y", { 2, 11 }, kFloat32);
    b.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "dx" });
    b.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "dw" });
    b.AddNode("mm", "MatMul", { "dx", "dw" }, { "m" });
    b.AddNode("enc", "QuantizeLinear", { "m", "o_scale", "o_zero" }, { "q" });
    b.AddNode("dec", "DequantizeLinear", { "q", "o_scale", "o_zero" }, { "deq" });
    Slice(b, data, "deq", "y", 0, 3, 5);
    auto   graph = b.Build();
    auto   ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    auto * dx    = FindOps(*ir.program, "pd_op.matmul").at(0)->operand_source(0).defining_op();
    auto   scale = dx->operand_source(1), zero = dx->operand_source(2);
    fe::RunPassesFrontendCommon(ir, fe::TileFrontendOptions(0));
    ASSERT_TRUE(HasValidSsaOrder(*ir.program->block()));
    auto mm = FindOps(*ir.program, "pd_op.matmul");
    ASSERT_EQ(mm.size(), 1u);
    EXPECT_EQ(mm[0]->attribute<pir::StrAttribute>("precision").AsString(), "int8");
    EXPECT_EQ(pir::ValueDims(mm[0]->operand_source(0)), (SpineDims{ 2, 5 }));
    EXPECT_EQ(pir::ValueDims(mm[0]->operand_source(1)), (SpineDims{ 5, 11 }));
    EXPECT_EQ(mm[0]->operand_source(3), scale);
    EXPECT_EQ(mm[0]->operand_source(4), zero);
    EXPECT_EQ(pir::ValueDims(mm[0]->result(0)), (SpineDims{ 2, 11 }));
}

TEST(SlicePropagation, KeepsDynamicQuantizationStatistics) {
    SpineGraphTestBuilder b("dynamic_quant");
    InitializerData       data;
    b.AddInput("x", { 7, 3 }, kFloat32);
    b.AddTensor("q", { 7, 3 }, kUInt8);
    b.AddOutput("s", {}, kFloat32);
    b.AddOutput("z", {}, kUInt8);
    b.AddOutput("y", { 2, 3 }, kUInt8);
    b.AddNode("dyn", "DynamicQuantizeLinear", { "x" }, { "q", "s", "z" }).SetSinceVersion(11);
    Slice(b, data, "q", "y", 0, 1, 3);
    auto graph = b.Build();
    auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    RunPirPass(ir, pir::CreateSlicePropagationPass());
    auto * op = FindOps(*ir.program, "pd_op.dynamic_quantize_linear").at(0);
    EXPECT_EQ(op->operand_source(0), ir.inputs[0]);
    EXPECT_EQ(pir::ValueDims(op->result(0)), (SpineDims{ 7, 3 }));
    EXPECT_EQ(FindOps(*ir.program, "pd_op.slice").at(0)->operand_source(0), op->result(0));
}

TEST(SlicePropagation, MatmulColumnAndRowBiasBarriers) {
    for (bool row_bias : { false, true }) {
        SpineGraphTestBuilder b("keep_gemm");
        InitializerData       data;
        b.AddInput("x", { 7, 5 }, kFloat32);
        b.AddInitializer("w", { 5, 3 }, kFloat32);
        data["w"] = Bytes(std::vector<float>(15, 1.f));
        b.AddInput("bias", row_bias ? SpineDims{ 7, 1 } : SpineDims{ 3 }, kFloat32);
        b.AddTensor("m", { 7, 3 }, kFloat32);
        b.AddOutput("y", row_bias ? SpineDims{ 2, 3 } : SpineDims{ 7, 2 }, kFloat32);
        b.AddNode("mm", "Gemm", { "x", "w", "bias" }, { "m" });
        Slice(b, data, "m", "y", row_bias ? 0 : 1, 1, 3);
        auto graph = b.Build();
        auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
        RunPirPass(ir, pir::CreateSlicePropagationPass());
        auto * op = FindOps(*ir.program, "pd_op.matmul").at(0);
        EXPECT_EQ(pir::ValueDims(op->result(0)), (SpineDims{ 7, 3 }));
        EXPECT_EQ(ir.outputs.at(0).defining_op()->name(), "pd_op.slice");
    }
}

// The shared frontend can produce well-typed PIR which fails only after
// target specialization assigns channel and spatial roles to the operands.
void CheckTileRoles(SpineGraphTestBuilder & b, const InitializerData & data, const SpineDims & expected) {
    auto graph = b.Build();
    auto ir    = fe::SpineGraphImporter::ImportForAnalysis(*graph, data);
    fe::RunPassesFrontendCommon(ir, fe::TileFrontendOptions(1));
    const auto matrices = FindOps(*ir.program, "pd_op.matmul");
    ASSERT_FALSE(matrices.empty());
    auto projection = std::find_if(matrices.begin(), matrices.end(), [&](auto * mm) {
        return mm->operand_source(0) == ir.inputs[0] || mm->operand_source(0).defining_op();
    });
    ASSERT_NE(projection, matrices.end());
    EXPECT_EQ(pir::ValueDims((*projection)->result(0)), expected);
    fe::RunPassesInferShape(ir, fe::ShapePhase::kBound);
    cinn::hlir::framework::RunPassesTargetSpecialization(ir, cinn::common::SpacemiTK3Target{},
                                                         cinn::hlir::framework::TileSpecializationOptions(false, {}));
    EXPECT_TRUE(HasValidSsaOrder(*ir.program->block()));
    EXPECT_NO_THROW(cinn::dialect::ir::RunAxisRoleAnalysis(ir.program.get()));
}

TEST(SlicePropagation, PreservesTileJoinRoles) {
    enum Source { External, Unary, Initializer, RuntimeMatrix };

    for (auto source : { External, Unary, Initializer, RuntimeMatrix }) {
        SCOPED_TRACE(source);
        SpineGraphTestBuilder b("tile_join");
        InitializerData       data;
        const SpineDims       matrix{ 1, source == Initializer ? 1 : 5, 4 }, full{ 1, 5, 4 };
        b.AddInput("x", { 1, matrix[1], 3 }, kFloat32);
        b.AddInitializer("w", { 3, 4 }, kFloat32);
        data["w"] = Bytes(std::vector<float>(12, 1.f));
        b.AddTensor("m", matrix, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "m" });
        if (source == External) {
            b.AddInput("skip", full, kFloat32);
        } else if (source == Initializer) {
            b.AddInitializer("skip", full, kFloat32);
            data["skip"] = Bytes(std::vector<float>(20, 1.f));
        } else if (source == Unary) {
            b.AddInput("a", full, kFloat32);
            b.AddTensor("skip", full, kFloat32);
            b.AddNode("relu", "Relu", { "a" }, { "skip" });
        } else {
            b.AddInput("a", { 1, 5, 3 }, kFloat32);
            b.AddInput("b", { 1, 3, 4 }, kFloat32);
            b.AddTensor("skip", full, kFloat32);
            b.AddNode("rhs", "MatMul", { "a", "b" }, { "skip" });
        }
        b.AddTensor("r", full, kFloat32);
        b.AddOutput("y", { 1, 1, 4 }, kFloat32);
        b.AddNode("join", "Sub", { "m", "skip" }, { "r" });
        Slice(b, data, "r", "y", 1, 1, 2);
        CheckTileRoles(b, data, matrix);
    }
}

TEST(SlicePropagation, KeepsIndependentBatchAndRowAxes) {
    for (int rows : { 1, 2 }) {
        SCOPED_TRACE(rows);
        SpineGraphTestBuilder b("batched_rows");
        InitializerData       data;
        b.AddInput("x", { 2, 16, 8 }, kFloat32);
        b.AddInitializer("w", { 8, 16 }, kFloat32);
        data["w"] = Bytes(std::vector<float>(128, 1.f));
        b.AddTensor("m", { 2, 16, 16 }, kFloat32);
        b.AddOutput("y", { 2, rows, 16 }, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "m" });
        Slice(b, data, "m", "y", 1, 1, 1 + rows);
        CheckTileRoles(b, data, { 2, rows == 1 ? 1 : 16, 16 });
    }
}

TEST(SlicePropagation, PreservesPartialRowsAtJoinWithExportedProjection) {
    SpineGraphTestBuilder b("exported_projection");
    InitializerData       data;
    for (std::string name : { "left", "right" }) {
        b.AddInput(name + "x", { 5, 3 }, kFloat32);
        b.AddInitializer(name + "w", { 3, 4 }, kFloat32);
        data[name + "w"] = Bytes(std::vector<float>(12, name == "left" ? 1.f : 2.f));
        b.AddTensor(name, { 5, 4 }, kFloat32);
        b.AddNode(name, "MatMul", { name + "x", name + "w" }, { name });
    }
    b.MarkOutput("right");
    b.AddTensor("r", { 5, 4 }, kFloat32);
    b.AddOutput("y", { 2, 4 }, kFloat32);
    b.AddNode("join", "Sub", { "left", "right" }, { "r" });
    Slice(b, data, "r", "y", 0, 1, 3);
    CheckTileRoles(b, data, { 5, 4 });
}

TEST(SlicePropagation, KeepsRowRoleAtDownstreamJoin) {
    for (int rows : { 1, 2 }) {
        SCOPED_TRACE(rows);
        SpineGraphTestBuilder b("downstream_join");
        InitializerData       data;
        b.AddInput("x", { 5, 3 }, kFloat32);
        b.AddInput("z", { rows, 3 }, kFloat32);
        b.AddInitializer("b", { 3, 4 }, kFloat32);
        data["b"] = Bytes(std::vector<float>(12, 2.f));
        b.AddTensor("skip", { rows, 4 }, kFloat32);
        b.AddInitializer("w", { 3, 4 }, kFloat32);
        data["w"] = Bytes(std::vector<float>(12, 1.f));
        b.AddTensor("m", { 5, 4 }, kFloat32);
        b.AddTensor("cut", { rows, 4 }, kFloat32);
        b.AddOutput("y", { rows, 4 }, kFloat32);
        b.AddNode("mm", "MatMul", { "x", "w" }, { "m" });
        Slice(b, data, "m", "cut", 0, 1, 1 + rows);
        b.AddNode("skip_mm", "MatMul", { "z", "b" }, { "skip" });
        b.AddNode("join", "Sub", { "cut", "skip" }, { "y" });
        CheckTileRoles(b, data, { rows == 1 ? 1 : 5, 4 });
    }
}
}  // namespace
}  // namespace spacemit::optimizer_test
