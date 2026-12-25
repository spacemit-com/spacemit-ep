// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "backend/spine_graph_validation.h"
#include "paddle/common/einsum_contraction.h"
#include "paddle/common/matmul_integer.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/frontend/op_utils.h"
#include "paddle/phi_meta/core/dim_utils.h"
#include "utils/spine_node_attributes.h"

namespace spacemit::operator_impl {
namespace {

using NodeSupportFn = bool (*)(const framework::SpineNode &, const framework::SpineGraph &);

enum class DomainPolicy {
    kCustom,        // Handler validates domain and I/O ports itself.
    kStandard,      // "", "ai.onnx", or "com.ms.internal.nhwc".
    kStandardOrMs,  // Standard domains plus "com.microsoft".
};

struct OpCapabilitySpec {
    NodeSupportFn check;
    DomainPolicy  domain = DomainPolicy::kStandard;
};

bool IsScalarDType(DLDataType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kBool):
        case core::DTypeKey(core::dtype::kInt8):
        case core::DTypeKey(core::dtype::kUInt8):
        case core::DTypeKey(core::dtype::kInt16):
        case core::DTypeKey(core::dtype::kUInt16):
        case core::DTypeKey(core::dtype::kInt32):
        case core::DTypeKey(core::dtype::kUInt32):
        case core::DTypeKey(core::dtype::kInt64):
        case core::DTypeKey(core::dtype::kUInt64):
        case core::DTypeKey(core::dtype::kFloat16):
        case core::DTypeKey(core::dtype::kFloat32):
        case core::DTypeKey(core::dtype::kFloat64):
            return true;
        default:
            return false;
    }
}

bool IsNumericDType(DLDataType dtype) {
    return IsScalarDType(dtype) && dtype != core::dtype::kBool;
}

bool IsFloatDType(DLDataType dtype) {
    return dtype == core::dtype::kFloat32 || dtype == core::dtype::kFloat16;
}

bool IsWidthBackedScalarDType(DLDataType dtype) {
    const auto width = core::DTypeBytes(dtype);
    return IsScalarDType(dtype) && (width == 1 || width == 2 || width == 4 || width == 8);
}

bool MatchesDomainPolicy(const std::string & domain, DomainPolicy policy) {
    if (policy == DomainPolicy::kCustom) {
        return true;
    }
    if (domain.empty() || domain == framework::kOnnxDomainAlias || domain == framework::kMSInternalNHWCDomain) {
        return true;
    }
    return policy == DomainPolicy::kStandardOrMs && domain == framework::kMSDomain;
}

bool HasLegacyBinaryBroadcast(const framework::SpineNode & node) {
    const auto & attrs = node.Attributes();
    return attrs.count("axis") || attrs.count("broadcast") ||
           (node.OpType() != "PRelu" && node.SinceVersion() > 0 && node.SinceVersion() < 7);
}

bool HasConstantControlInputs(const framework::SpineNode & node, const framework::SpineGraph & graph, size_t start) {
    for (size_t i = start; i < node.InputCount(); ++i) {
        if (node.Input(i).Exists() && !graph.IsConstantInitializer(node.Input(i).Name())) {
            return false;
        }
    }
    return true;
}

bool ConstantInput(const framework::SpineNode & node, size_t index, const framework::SpineGraph & graph) {
    const auto * weight = index < node.InputCount() ? node.InputPtr(index) : nullptr;
    const bool   gemm   = node.OpType() == "Gemm";
    while (weight && !graph.IsConstantInitializer(weight->Name())) {
        const auto * producer = weight->GetProducer().GetNode();
        if (!producer || !producer->Input(0).Exists() ||
            (!producer->OpDomain().empty() && producer->OpDomain() != framework::kOnnxDomainAlias)) {
            return false;
        }
        if (producer->OpType() == "DequantizeLinear") {
            if (!producer->Input(1).Exists()) {
                return false;
            }
        } else if (!gemm || producer->OpType() != "Unsqueeze") {
            return false;
        }
        // A vector initializer can be presented to ONNX Gemm as a matrix
        // through Unsqueeze. Its axes and any DQ parameters must be immutable.
        for (size_t slot = 1; slot < producer->InputCount(); ++slot) {
            const auto * parameter = producer->InputPtr(slot);
            if (parameter && parameter->Exists() && !graph.IsConstantInitializer(parameter->Name())) {
                return false;
            }
        }
        weight = producer->InputPtr(0);
        if (!gemm) {
            return graph.IsConstantInitializer(weight->Name());
        }
    }
    return weight != nullptr;
}

// -----------------------------------------------------------------------------
// Custom-domain / self-validating frontend resolver adapters
// -----------------------------------------------------------------------------

bool SupportsEinsum(const framework::SpineNode & node, const framework::SpineGraph &) {
    namespace dtype = core::dtype;
    if (node.OpType() != "Einsum" || (!node.OpDomain().empty() && node.OpDomain() != "ai.onnx") ||
        (node.SinceVersion() > 0 && node.SinceVersion() < 12) || node.InputCount() != 2 || node.OutputCount() != 1 ||
        !node.Input(0).Exists() || !node.Input(1).Exists() || !node.OutputPtr(0)) {
        return false;
    }
    const auto float_width = [](const framework::SpineTensor & tensor) {
        const auto type = onnxruntime::spacemit::DTypeForCapability(tensor);
        return type == dtype::kFloat32 ? 4 : type == dtype::kFloat16 ? 2 : 0;
    };
    const auto width = float_width(node.Input(0));
    if (!width || float_width(node.Input(1)) != width || !node.Output(0).Exists() ||
        float_width(node.Output(0)) != width) {
        return false;
    }
    const auto attr = node.Attributes().find("equation");
    if (node.Attributes().size() != 1 || attr == node.Attributes().end() ||
        attr->second.type() != ONNX_NAMESPACE::AttributeProto::STRING) {
        return false;
    }
    auto plan = ::common::PlanEinsumContraction(attr->second.s(), { node.Input(0).Dim(), node.Input(1).Dim() }, width);
    return plan && node.Output(0).HasKnownRank() &&
           onnxruntime::spacemit::MatchesLogicalShape(node.Output(0), plan->output_shape);
}

bool SupportsYoloDecode(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::IsYoloDecodeSource(node) && onnxruntime::spacemit::ResolveYoloDecode(node);
}

bool SupportsWhere(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveWhere(node);
}

bool SupportsGlu(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveGlu(node);
}

bool SupportsCompare(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveCompare(node);
}

bool SupportsLogical(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveLogical(node);
}

bool SupportsBitwise(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveBitwise(node);
}

bool SupportsConstantOfShape(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    return onnxruntime::spacemit::ResolveConstantOfShape(node, graph);
}

bool SupportsGatherElements(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveGatherElements(node, nullptr, /*allow_dynamic=*/true);
}

bool SupportsGridSample(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveGridSample(node);
}

bool SupportsLstm(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    return onnxruntime::spacemit::IsLstmSource(node) && onnxruntime::spacemit::ResolveDefaultLstm(node, graph);
}

bool SupportsDynamicQuantizeMatMul(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::SupportsDefaultDynamicQuantizeMatMul(node);
}

// Admit a node independently of its consumers when the PIR legalization has an exact fallback.
bool SupportsMatMulInteger(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    namespace dtype = core::dtype;
    if (node.OpType() != "MatMulInteger" ||
        (!node.OpDomain().empty() && node.OpDomain() != framework::kOnnxDomainAlias) ||
        (node.SinceVersion() > 0 && node.SinceVersion() < 10) || !node.Attributes().empty() || node.InputCount() < 2 ||
        node.InputCount() > 4 || !node.Input(0).Exists() || !node.Input(1).Exists() || node.OutputCount() != 1 ||
        !node.OutputPtr(0) || !node.Output(0).Exists() || node.Output(0).Type() != dtype::kInt32) {
        return false;
    }

    const auto lhs = node.Input(0).Dim(), rhs = node.Input(1).Dim();
    if (lhs.size() < 2 || lhs.size() > ::common::DDim::kMaxRank || rhs.size() != 2 || rhs[0] <= 0 || rhs[1] <= 0 ||
        (lhs.back() >= 0 && lhs.back() != rhs[0])) {
        return false;
    }
    auto result   = lhs;
    result.back() = rhs[1];
    if (!onnxruntime::spacemit::MatchesLogicalShape(node.Output(0), result)) {
        return false;
    }

    const auto constant_bytes = [&](const std::string & name) -> std::string_view {
        // SpineGraph normalizes TensorProto's typed fields to raw bytes.
        const auto * initializer = graph.GetConstantInitializer(name);
        return initializer ? std::string_view(initializer->raw_data()) : std::string_view{};
    };

    int max_product = 1;
    for (int slot = 0; slot < 2; ++slot) {
        const auto type = node.Input(slot).Type();
        if (type != dtype::kUInt8 && type != dtype::kInt8) {
            return false;
        }
        const auto &     zero = node.Input(slot + 2);
        std::string_view bytes;
        if (zero.Exists()) {
            if (zero.Type() != type || !zero.HasKnownRank()) {
                return false;
            }
            const auto shape    = zero.Dim();
            const bool constant = graph.IsConstantInitializer(zero.Name());
            // The DQ dispatch accepts runtime scalar and immutable per-column encodings.
            if (shape.size() > 1 ||
                (!shape.empty() && shape[0] != 1 && (slot == 0 || shape[0] != rhs[1] || !constant))) {
                return false;
            }
            bytes = constant ? constant_bytes(zero.Name()) : std::string_view{};
            if (!bytes.empty() && bytes.size() != static_cast<uint64_t>(shape.empty() ? 1 : shape.front())) {
                return false;
            }
        }
        max_product *= ::common::matmul_integer::Magnitude(type == dtype::kInt8, zero.Exists(), bytes);
    }
    if (::common::matmul_integer::ExactInFloat(rhs[0], max_product)) {
        return true;
    }
    // Larger K exceeds FP32 exact integer fallback, so admit only the dynamic
    // quantized pattern that MatmulIntegerLegalizePass::FuseScaledDot lowers to
    // exact INT32 accumulation (DynamicQuantizeLinear -> MatMulInteger(const I8 W)
    // -> Cast(f32) -> Mul(Mul(act_scale, const weight_scale))).
    constexpr int64_t kMaxSafeInt32K = std::numeric_limits<int32_t>::max() / (255 * 128);
    if (rhs[0] > kMaxSafeInt32K || node.Input(1).Type() != dtype::kInt8 ||
        !graph.IsConstantInitializer(node.Input(1).Name()) || !node.Input(2).Exists()) {
        return false;
    }
    if (node.Input(3).Exists()) {
        const auto zero_bytes = constant_bytes(node.Input(3).Name());
        if (zero_bytes.empty() || !std::all_of(zero_bytes.begin(), zero_bytes.end(), [](char c) { return c == 0; })) {
            return false;
        }
    }
    const auto & lhs_prod = node.Input(0).GetProducer();
    const auto & zp_prod  = node.Input(2).GetProducer();
    const auto * dql      = lhs_prod.GetNode();
    if (!dql || dql != zp_prod.GetNode() || lhs_prod.GetIndex() != 0 || zp_prod.GetIndex() != 2 ||
        dql->OpType() != "DynamicQuantizeLinear" ||
        (!dql->OpDomain().empty() && dql->OpDomain() != framework::kOnnxDomainAlias) || dql->OutputCount() != 3 ||
        !dql->Output(1).Exists() || dql->Output(1).Type() != dtype::kFloat32) {
        return false;
    }
    auto * dot_out = node.Outputs()[0];
    if (!dot_out || dot_out->IsGraphOutput() || dot_out->GetConsumers().size() != 1) {
        return false;
    }
    const auto * cast = dot_out->GetConsumers()[0].GetNode();
    if (!cast || cast->OpType() != "Cast" ||
        (!cast->OpDomain().empty() && cast->OpDomain() != framework::kOnnxDomainAlias) || cast->InputCount() != 1 ||
        cast->OutputCount() != 1 || !cast->Output(0).Exists() || cast->Output(0).Type() != dtype::kFloat32) {
        return false;
    }
    auto * cast_out = cast->Outputs()[0];
    if (!cast_out || cast_out->IsGraphOutput() || cast_out->GetConsumers().size() != 1) {
        return false;
    }
    const auto other_mul_input = [&](const framework::SpineNode *   op,
                                     const framework::SpineTensor * known) -> const framework::SpineTensor * {
        if (!op || op->OpType() != "Mul" ||
            (!op->OpDomain().empty() && op->OpDomain() != framework::kOnnxDomainAlias) || op->InputCount() != 2 ||
            op->OutputCount() != 1 || !op->Output(0).Exists() || op->Output(0).Type() != dtype::kFloat32) {
            return nullptr;
        }
        if (op->InputPtr(0) == known) {
            return op->InputPtr(1);
        }
        if (op->InputPtr(1) == known) {
            return op->InputPtr(0);
        }
        return nullptr;
    };
    const auto * scaled     = cast_out->GetConsumers()[0].GetNode();
    const auto * multiplier = other_mul_input(scaled, cast_out);
    if (!multiplier || !onnxruntime::spacemit::MatchesLogicalShape(scaled->Output(0), result)) {
        return false;
    }
    const auto * w_scale = other_mul_input(multiplier->GetProducer().GetNode(), dql->OutputPtr(1));
    if (!w_scale || w_scale->Type() != dtype::kFloat32 || !graph.IsConstantInitializer(w_scale->Name())) {
        return false;
    }
    const auto scale_shape = w_scale->Dim();
    return scale_shape.empty() || (scale_shape.size() == 1 && (scale_shape[0] == 1 || scale_shape[0] == rhs[1]));
}

// -----------------------------------------------------------------------------
// Standard-domain operator family predicates
// -----------------------------------------------------------------------------

bool SupportsUnaryFloat(const framework::SpineNode & node, const framework::SpineGraph &) {
    return node.InputCount() == 1 && node.OutputCount() == 1 && IsFloatDType(node.Input(0).Type()) &&
           node.Output(0).Type() == node.Input(0).Type();
}

bool SupportsNaryElementwise(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveNaryElementwise(node);
}

bool SupportsRound(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveRound(node);
}

bool SupportsSign(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveSign(node);
}

bool SupportsMish(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveMish(node);
}

bool SupportsShrink(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveShrink(node);
}

bool SupportsThresholdedRelu(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveThresholdedRelu(node);
}

bool SupportsMod(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveMod(node);
}

bool SupportsBitShift(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveBitShift(node);
}

bool SupportsExpm1(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveExpm1(node);
}

bool SupportsLog1p(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveLog1p(node);
}

bool SupportsBinaryArithmetic(const framework::SpineNode & node, const framework::SpineGraph &) {
    if (HasLegacyBinaryBroadcast(node) || node.InputCount() != 2 || !node.Input(1).Exists() ||
        node.OutputCount() != 1) {
        return false;
    }
    const auto dtype = node.Output(0).Type();
    return node.Input(0).Type() == dtype && node.Input(1).Type() == dtype &&
           (dtype == core::dtype::kFloat32 || dtype == core::dtype::kFloat16 || dtype == core::dtype::kInt32 ||
            dtype == core::dtype::kInt64);
}

bool SupportsBinaryFloat(const framework::SpineNode & node, const framework::SpineGraph &) {
    if (HasLegacyBinaryBroadcast(node) || node.InputCount() != 2 || !node.Input(1).Exists() ||
        node.OutputCount() != 1) {
        return false;
    }
    const auto dtype = node.Input(0).Type();
    return IsFloatDType(dtype) && node.Input(1).Type() == dtype && node.Output(0).Type() == dtype;
}

bool SupportsAbs(const framework::SpineNode & node, const framework::SpineGraph &) {
    const auto dtype = node.Input(0).Type();
    return node.InputCount() == 1 && node.OutputCount() == 1 && IsNumericDType(dtype) && node.Output(0).Type() == dtype;
}

bool SupportsClip(const framework::SpineNode & node, const framework::SpineGraph &) {
    const auto dtype = node.Input(0).Type();
    if (node.InputCount() > 3 || node.OutputCount() != 1 || !IsNumericDType(dtype) || node.Output(0).Type() != dtype) {
        return false;
    }
    for (size_t i = 1; i < node.InputCount(); ++i) {
        if (!node.Input(i).Exists()) {
            continue;
        }
        if (node.Input(i).Type() != dtype || !node.Input(i).HasKnownRank()) {
            return false;
        }
        const auto shape = node.Input(i).Dim();
        if (!shape.empty() && shape != core::SpineDims{ 1 }) {
            return false;
        }
    }
    return true;
}

bool SupportsCastNode(const framework::SpineNode & node, const framework::SpineGraph &) {
    return node.OutputCount() == 1 && IsScalarDType(node.Input(0).Type()) && IsScalarDType(node.Output(0).Type());
}

bool SupportsIdentity(const framework::SpineNode & node, const framework::SpineGraph &) {
    return node.InputCount() == 1 && node.OutputCount() == 1 && IsScalarDType(node.Input(0).Type()) &&
           node.Output(0).Type() == node.Input(0).Type();
}

bool SupportsTranspose(const framework::SpineNode & node, const framework::SpineGraph &) {
    const auto width = core::DTypeBytes(node.Input(0).Type());
    return node.InputCount() == 1 && node.OutputCount() == 1 && node.Input(0).Type() == node.Output(0).Type() &&
           (width == 1 || width == 2 || width == 4 || width == 8);
}

bool SupportsShape(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveShape(node);
}

bool SupportsReduction(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    return onnxruntime::spacemit::ResolveReduction(node, nullptr, &graph);
}

bool SupportsArgReduction(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveArgReduction(node);
}

bool SupportsSoftmax(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveSoftmaxAxis(node);
}

bool SupportsQdqNode(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::SupportsQdq(node, onnxruntime::spacemit::kDefaultQdqFormat);
}

bool SupportsDynamicQuantizeLinear(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveDynamicQuantizeLinear(node);
}

bool SupportsDepthToSpace(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveDepthToSpace(node);
}

bool SupportsRotaryEmbedding(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveRotaryEmbedding(node);
}

bool SupportsConvTranspose(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    return onnxruntime::spacemit::ResolveConvTranspose(node, nullptr, &graph, /*allow_half_weight_scale=*/true,
                                                       /*allow_dynamic=*/true);
}

bool SupportsFlatten(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveFlatten(node);
}

bool SupportsGather(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::ResolveGather(node, nullptr, /*allow_dynamic=*/true);
}

bool SupportsExtendedNorm(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::SupportsExtendedNormalization(node);
}

bool SupportsBatchNorm(const framework::SpineNode & node, const framework::SpineGraph &) {
    return onnxruntime::spacemit::SupportsBatchNormalization(node);
}

bool SupportsPad(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    return onnxruntime::spacemit::ResolvePad(node, graph);
}

bool SupportsTileOrExpand(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    return onnxruntime::spacemit::ResolveTile(node, graph);
}

bool SupportsPool(const framework::SpineNode & node, const framework::SpineGraph &) {
    const auto rank = node.Input(0).Dim().size();
    return node.InputCount() == 1 && node.OutputCount() == 1 && rank >= 3 && rank <= 5 &&
           IsFloatDType(node.Input(0).Type()) && node.Output(0).Type() == node.Input(0).Type();
}

bool SupportsMatMul(const framework::SpineNode & node, const framework::SpineGraph &) {
    if (node.InputCount() != 2 || !node.Input(1).Exists() || node.OutputCount() != 1) {
        return false;
    }
    const auto dtype = node.Input(0).Type();
    if (!IsFloatDType(dtype) || node.Input(1).Type() != dtype || node.Output(0).Type() != dtype) {
        return false;
    }
    try {
        const auto output = phi::MatMulOutputDims(node.Input(0).Dim(), node.Input(1).Dim(), false, false);
        return onnxruntime::spacemit::MatchesLogicalShape(node.Output(0), output);
    } catch (const std::invalid_argument &) {
        return false;
    }
}

bool SupportsDeformConv(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    return onnxruntime::spacemit::ResolveDeformConv(node, graph);
}

bool SupportsConv(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    if (node.InputCount() < 2 || !node.Input(1).Exists() || node.OutputCount() != 1 || !ConstantInput(node, 1, graph)) {
        return false;
    }
    const auto dtype = node.Input(0).Type();
    if (!IsFloatDType(dtype) || node.Input(1).Type() != dtype || node.Output(0).Type() != dtype) {
        return false;
    }
    if (node.InputCount() >= 3 && node.Input(2).Exists() && node.Input(2).Type() != dtype) {
        return false;
    }
    const auto input_rank = node.Input(0).Dim().size();
    return input_rank >= 3 && input_rank <= 5 && node.Input(1).Dim().size() == input_rank;
}

bool SupportsGemm(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    if (node.InputCount() < 2 || !node.Input(1).Exists() || node.OutputCount() != 1 || !ConstantInput(node, 1, graph)) {
        return false;
    }
    const auto dtype = node.Input(0).Type();
    if (!IsFloatDType(dtype) || node.Input(1).Type() != dtype || node.Output(0).Type() != dtype) {
        return false;
    }
    if (node.InputCount() >= 3 && node.Input(2).Exists() && node.Input(2).Type() != dtype) {
        return false;
    }
    const auto weight = node.Input(1).Dim();
    const auto input  = node.Input(0).Dim();
    if (weight.size() != 2 || input.size() < 2) {
        return false;
    }
    const auto & attrs   = node.Attributes();
    const auto   trans_a = attrs.find("transA");
    if (trans_a != attrs.end() && trans_a->second.i() != 0) {
        return false;
    }
    for (const char * scale_attr : { "alpha", "beta" }) {
        const auto it = attrs.find(scale_attr);
        if (it != attrs.end() &&
            (it->second.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || it->second.f() != 1.0f)) {
            return false;
        }
    }
    const auto trans_b = attrs.find("transB");
    const auto columns = weight[trans_b != attrs.end() && trans_b->second.i() ? 0 : 1];
    return !node.Input(2).Exists() || node.Input(2).Dim() == core::SpineDims{ columns };
}

bool SupportsResize(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    const auto & attrs = node.Attributes();
    const auto & in    = node.Input(0).Dim();
    const auto & out   = node.Output(0).Dim();
    const auto   rank  = in.size();
    if (rank < 3 || rank > 5 || out.size() != rank || node.InputCount() < 3 || node.InputCount() > 4 ||
        node.OutputCount() != 1 || node.Input(0).Type() != node.Output(0).Type() ||
        (node.Input(0).Type() != core::dtype::kFloat32 && node.Input(0).Type() != core::dtype::kFloat16 &&
         node.Input(0).Type() != core::dtype::kInt8) ||
        in.front() != out.front() || in.back() != out.back()) {
        return false;
    }
    const auto is_empty_optional = [&](size_t index) {
        return index >= node.InputCount() || !node.Input(index).Exists() ||
               (graph.IsConstantInitializer(node.Input(index).Name()) &&
                node.Input(index).Dim() == core::SpineDims{ 0 });
    };
    const bool has_scales = !is_empty_optional(2);
    const bool has_sizes  = !is_empty_optional(3);
    if (has_scales == has_sizes) {
        return false;
    }
    if (has_scales) {
        if (!graph.IsConstantInitializer(node.Input(2).Name()) || node.Input(2).Type() != core::dtype::kFloat32 ||
            node.Input(2).Dim() != core::SpineDims{ int64_t(rank) }) {
            return false;
        }
    } else {
        if (!graph.IsConstantInitializer(node.Input(3).Name()) || node.Input(3).Type() != core::dtype::kInt64 ||
            node.Input(3).Dim() != core::SpineDims{ int64_t(rank) }) {
            return false;
        }
    }
    for (size_t axis = 0; axis < rank; ++axis) {
        if (in[axis] <= 0 || out[axis] < in[axis] || out[axis] % in[axis]) {
            return false;
        }
    }
    const auto text = [&](const char * key, const char * fallback) -> std::string {
        const auto it = attrs.find(key);
        return it == attrs.end()                                           ? fallback :
               it->second.type() == ONNX_NAMESPACE::AttributeProto::STRING ? it->second.s() :
                                                                             "";
    };
    const auto mode    = text("mode", "nearest");
    const auto coord   = text("coordinate_transformation_mode", "half_pixel");
    const auto nearest = text("nearest_mode", "round_prefer_floor");
    const auto fmt     = rank == 3 ? "NWC" : rank == 4 ? "NHWC" : "NDHWC";
    if ((mode != "nearest" && mode != "linear") || (coord != "asymmetric" && coord != "half_pixel") ||
        (mode == "nearest" && nearest != "floor" && nearest != "round_prefer_floor") ||
        text("data_format", fmt) != fmt || attrs.count("axes") ||
        text("keep_aspect_ratio_policy", "stretch") != "stretch") {
        return false;
    }
    for (const char * key : { "antialias", "exclude_outside" }) {
        const auto it = attrs.find(key);
        if (it != attrs.end() && (it->second.type() != ONNX_NAMESPACE::AttributeProto::INT || it->second.i())) {
            return false;
        }
    }
    // The capability view reorders shapes before layout propagation; scales and
    // sizes still have their ONNX axis order. The importer validates their bytes
    // after layout propagation has transformed the constant as well.
    return true;
}

bool SupportsLayerNormalization(const framework::SpineNode & node, const framework::SpineGraph &) {
    const auto & attrs = node.Attributes();
    if (node.InputCount() < 2 || node.InputCount() > 3 || !node.Input(1).Exists() || node.OutputCount() != 1 ||
        !IsFloatDType(node.Input(0).Type()) || node.Output(0).Type() != node.Input(0).Type()) {
        return false;
    }
    const auto & shape     = node.Input(0).Dim();
    const auto & out_shape = node.Output(0).Dim();
    if (shape.size() != out_shape.size()) {
        return false;
    }
    for (size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == 0 || out_shape[d] == 0 || (shape[d] > 0 && out_shape[d] > 0 && shape[d] != out_shape[d])) {
            return false;
        }
    }
    int64_t axis = -1;
    for (const auto & [key, attr] : attrs) {
        if (key == "axis" || key == "stash_type") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::INT) {
                return false;
            }
            if (key == "axis") {
                axis = attr.i();
            } else if (attr.i() != 0 && attr.i() != 1) {
                return false;
            }
        } else if (key == "epsilon") {
            if (attr.type() != ONNX_NAMESPACE::AttributeProto::FLOAT || !std::isfinite(attr.f()) || attr.f() < 0) {
                return false;
            }
        } else {
            return false;
        }
    }
    const auto rank = static_cast<int64_t>(shape.size());
    if (axis < -rank || axis >= rank) {
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }
    int64_t known_channels = 1;
    for (int64_t d = axis; d < rank; ++d) {
        if (shape[d] > 0) {
            if (known_channels > INT64_MAX / shape[d]) {
                return false;
            }
            known_channels *= shape[d];
        }
    }
    core::SpineDims first_suffix;
    for (size_t slot = 1; slot < node.InputCount(); ++slot) {
        if (!node.Input(slot).Exists()) {
            continue;
        }
        if (node.Input(slot).Type() != node.Input(0).Type()) {
            return false;
        }
        const auto & affine_dim = node.Input(slot).Dim();
        if (!paddle::dialect::LayerNormAffineMatches(shape, axis, affine_dim, /*require_static=*/false)) {
            return false;
        }
        int64_t count = 1;
        for (auto extent : affine_dim) {
            if (extent <= 0 || count > INT64_MAX / extent) {
                return false;
            }
            count *= extent;
        }
        const auto            suffix_rank = static_cast<size_t>(rank - axis);
        const core::SpineDims affine_suffix(affine_dim.end() - suffix_rank, affine_dim.end());
        if (first_suffix.empty()) {
            first_suffix = affine_suffix;
        } else if (affine_suffix != first_suffix) {
            return false;
        }
    }
    return true;
}

bool SupportsReshape(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    if (node.OutputCount() != 1 || !IsScalarDType(node.Input(0).Type()) ||
        node.Output(0).Type() != node.Input(0).Type()) {
        return false;
    }
    const bool runtime_shape_input =
        node.InputCount() == 2 && node.Input(1).Exists() && !node.Input(1).GetProducer().Exists() &&
        (node.Input(1).Type() == core::dtype::kInt64 || node.Input(1).Type() == core::dtype::kInt32) &&
        node.Input(1).Dim().size() == 1 && node.Input(1).Dim()[0] >= 0 &&
        node.Input(1).Dim()[0] <= ::common::DDim::kMaxRank;
    if (runtime_shape_input ||
        onnxruntime::spacemit::ResolveShapeDerivedReshape(node, graph, nullptr, /*allow_runtime_shape=*/true)) {
        return HasConstantControlInputs(node, graph, 2);
    }
    return HasConstantControlInputs(node, graph, 1);
}

bool SupportsSqueezeOrUnsqueeze(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    return node.OutputCount() == 1 && IsScalarDType(node.Input(0).Type()) &&
           node.Output(0).Type() == node.Input(0).Type() && HasConstantControlInputs(node, graph, 1);
}

bool SupportsSplit(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    const auto dtype = node.Input(0).Type();
    if (!IsWidthBackedScalarDType(dtype) || !HasConstantControlInputs(node, graph, 1)) {
        return false;
    }
    for (size_t i = 0; i < node.OutputCount(); ++i) {
        if (node.Output(i).Exists() && node.Output(i).Type() != dtype) {
            return false;
        }
    }
    return true;
}

bool SupportsConcat(const framework::SpineNode & node, const framework::SpineGraph &) {
    const auto dtype = node.Input(0).Type();
    if (node.OutputCount() != 1 || !IsWidthBackedScalarDType(dtype) || node.Output(0).Type() != dtype) {
        return false;
    }
    for (size_t i = 1; i < node.InputCount(); ++i) {
        if (!node.Input(i).Exists() || node.Input(i).Type() != dtype) {
            return false;
        }
    }
    return true;
}

bool SupportsSlice(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    if ((node.SinceVersion() > 0 && node.SinceVersion() < 10) || node.InputCount() < 3 || node.InputCount() > 5 ||
        node.OutputCount() != 1) {
        return false;
    }
    const auto dtype = node.Input(0).Type();
    if (!IsWidthBackedScalarDType(dtype) || node.Output(0).Type() != dtype) {
        return false;
    }
    return onnxruntime::spacemit::ResolveShapeDerivedSlice(node, graph) || HasConstantControlInputs(node, graph, 1);
}

const std::unordered_map<std::string_view, OpCapabilitySpec> & DefaultCapabilityRegistry() {
    static const std::unordered_map<std::string_view, OpCapabilitySpec> kRegistry = {
        // Custom-domain / self-validating frontend resolvers
        { "Einsum",                           { &SupportsEinsum, DomainPolicy::kCustom }                },
        { "YoloDecode",                       { &SupportsYoloDecode, DomainPolicy::kCustom }            },
        { "Where",                            { &SupportsWhere, DomainPolicy::kCustom }                 },
        { "Sum",                              { &SupportsNaryElementwise, DomainPolicy::kCustom }       },
        { "Mean",                             { &SupportsNaryElementwise, DomainPolicy::kCustom }       },
        { "Max",                              { &SupportsNaryElementwise, DomainPolicy::kCustom }       },
        { "Min",                              { &SupportsNaryElementwise, DomainPolicy::kCustom }       },
        { "Round",                            { &SupportsRound, DomainPolicy::kCustom }                 },
        { "Sign",                             { &SupportsSign, DomainPolicy::kCustom }                  },
        { "Mish",                             { &SupportsMish, DomainPolicy::kCustom }                  },
        { "Shrink",                           { &SupportsShrink, DomainPolicy::kCustom }                },
        { "ThresholdedRelu",                  { &SupportsThresholdedRelu, DomainPolicy::kCustom }       },
        { "Mod",                              { &SupportsMod, DomainPolicy::kCustom }                   },
        { "BitShift",                         { &SupportsBitShift, DomainPolicy::kCustom }              },
        { "Expm1",                            { &SupportsExpm1, DomainPolicy::kCustom }                 },
        { "Log1p",                            { &SupportsLog1p, DomainPolicy::kCustom }                 },
        { "SwiGLU",                           { &SupportsGlu, DomainPolicy::kCustom }                   },
        { "GeGLU",                            { &SupportsGlu, DomainPolicy::kCustom }                   },
        { "Equal",                            { &SupportsCompare, DomainPolicy::kCustom }               },
        { "Greater",                          { &SupportsCompare, DomainPolicy::kCustom }               },
        { "GreaterOrEqual",                   { &SupportsCompare, DomainPolicy::kCustom }               },
        { "Less",                             { &SupportsCompare, DomainPolicy::kCustom }               },
        { "LessOrEqual",                      { &SupportsCompare, DomainPolicy::kCustom }               },
        { "Not",                              { &SupportsLogical, DomainPolicy::kCustom }               },
        { "And",                              { &SupportsLogical, DomainPolicy::kCustom }               },
        { "Or",                               { &SupportsLogical, DomainPolicy::kCustom }               },
        { "Xor",                              { &SupportsLogical, DomainPolicy::kCustom }               },
        { "BitwiseNot",                       { &SupportsBitwise, DomainPolicy::kCustom }               },
        { "BitwiseAnd",                       { &SupportsBitwise, DomainPolicy::kCustom }               },
        { "BitwiseOr",                        { &SupportsBitwise, DomainPolicy::kCustom }               },
        { "BitwiseXor",                       { &SupportsBitwise, DomainPolicy::kCustom }               },
        { "ConstantOfShape",                  { &SupportsConstantOfShape, DomainPolicy::kCustom }       },
        { "GatherElements",                   { &SupportsGatherElements, DomainPolicy::kCustom }        },
        { "GridSample",                       { &SupportsGridSample, DomainPolicy::kCustom }            },
        { "LSTM",                             { &SupportsLstm, DomainPolicy::kCustom }                  },
        { "DynamicQuantizeLSTM",              { &SupportsLstm, DomainPolicy::kCustom }                  },
        { "DynamicQuantizeMatMul",            { &SupportsDynamicQuantizeMatMul, DomainPolicy::kCustom } },
        { "MatMulInteger",                    { &SupportsMatMulInteger, DomainPolicy::kCustom }         },

        // Binary arithmetic & float pointwise
        { "Add",                              { &SupportsBinaryArithmetic }                             },
        { "Sub",                              { &SupportsBinaryArithmetic }                             },
        { "Mul",                              { &SupportsBinaryArithmetic }                             },
        { "Div",                              { &SupportsBinaryArithmetic }                             },
        { "Pow",                              { &SupportsBinaryFloat }                                  },
        { "PRelu",                            { &SupportsBinaryFloat }                                  },

        // Unary floating-point elementwise
        { "Relu",                             { &SupportsUnaryFloat }                                   },
        { "LeakyRelu",                        { &SupportsUnaryFloat }                                   },
        { "HardSigmoid",                      { &SupportsUnaryFloat }                                   },
        { "HardSwish",                        { &SupportsUnaryFloat }                                   },
        { "Sigmoid",                          { &SupportsUnaryFloat }                                   },
        { "Swish",                            { &SupportsUnaryFloat }                                   },
        { "Gelu",                             { &SupportsUnaryFloat, DomainPolicy::kStandardOrMs }      },
        { "Elu",                              { &SupportsUnaryFloat }                                   },
        { "Celu",                             { &SupportsUnaryFloat }                                   },
        { "Selu",                             { &SupportsUnaryFloat }                                   },
        { "Sqrt",                             { &SupportsUnaryFloat }                                   },
        { "Neg",                              { &SupportsUnaryFloat }                                   },
        { "Exp",                              { &SupportsUnaryFloat }                                   },
        { "Log",                              { &SupportsUnaryFloat }                                   },
        { "Erf",                              { &SupportsUnaryFloat }                                   },
        { "Reciprocal",                       { &SupportsUnaryFloat }                                   },
        { "Softplus",                         { &SupportsUnaryFloat }                                   },
        { "Softsign",                         { &SupportsUnaryFloat }                                   },
        { "Sin",                              { &SupportsUnaryFloat }                                   },
        { "Cos",                              { &SupportsUnaryFloat }                                   },
        { "Tan",                              { &SupportsUnaryFloat }                                   },
        { "Sinh",                             { &SupportsUnaryFloat }                                   },
        { "Cosh",                             { &SupportsUnaryFloat }                                   },
        { "Tanh",                             { &SupportsUnaryFloat }                                   },
        { "Floor",                            { &SupportsUnaryFloat }                                   },
        { "Ceil",                             { &SupportsUnaryFloat }                                   },

        // Numeric pointwise & type conversion
        { "Abs",                              { &SupportsAbs }                                          },
        { "Clip",                             { &SupportsClip }                                         },
        { "Cast",                             { &SupportsCastNode }                                     },

        // Reductions & Softmax
        { "ReduceMean",                       { &SupportsReduction }                                    },
        { "ReduceL2",                         { &SupportsReduction }                                    },
        { "ReduceMax",                        { &SupportsReduction }                                    },
        { "ReduceSum",                        { &SupportsReduction }                                    },
        { "ArgMax",                           { &SupportsArgReduction }                                 },
        { "ArgMin",                           { &SupportsArgReduction }                                 },
        { "Softmax",                          { &SupportsSoftmax }                                      },
        { "LogSoftmax",                       { &SupportsSoftmax }                                      },

        // Quantization
        { "QuantizeLinear",                   { &SupportsQdqNode }                                      },
        { "DequantizeLinear",                 { &SupportsQdqNode }                                      },
        { "DynamicQuantizeLinear",            { &SupportsDynamicQuantizeLinear }                        },

        // Convolution, Matrix & Pooling
        { "DeformConv",                       { &SupportsDeformConv }                                   },
        { "Conv",                             { &SupportsConv }                                         },
        { "ConvTranspose",                    { &SupportsConvTranspose }                                },
        { "MatMul",                           { &SupportsMatMul }                                       },
        { "Gemm",                             { &SupportsGemm }                                         },
        { "MaxPool",                          { &SupportsPool }                                         },
        { "AveragePool",                      { &SupportsPool }                                         },
        { "GlobalAveragePool",                { &SupportsPool }                                         },
        { "GlobalMaxPool",                    { &SupportsPool }                                         },

        // Normalization
        { "LayerNormalization",               { &SupportsLayerNormalization }                           },
        { "RMSNormalization",                 { &SupportsExtendedNorm }                                 },
        { "SimplifiedLayerNormalization",     { &SupportsExtendedNorm }                                 },
        { "SkipSimplifiedLayerNormalization", { &SupportsExtendedNorm, DomainPolicy::kStandardOrMs }    },
        { "InstanceNormalization",            { &SupportsExtendedNorm }                                 },
        { "GroupNormalization",               { &SupportsExtendedNorm }                                 },
        { "BatchNormalization",               { &SupportsBatchNorm }                                    },

        // Spatial & Attention
        { "DepthToSpace",                     { &SupportsDepthToSpace }                                 },
        { "RotaryEmbedding",                  { &SupportsRotaryEmbedding }                              },
        { "Resize",                           { &SupportsResize }                                       },

        // Data movement & Shape
        { "Shape",                            { &SupportsShape }                                        },
        { "Flatten",                          { &SupportsFlatten }                                      },
        { "Reshape",                          { &SupportsReshape }                                      },
        { "Squeeze",                          { &SupportsSqueezeOrUnsqueeze }                           },
        { "Unsqueeze",                        { &SupportsSqueezeOrUnsqueeze }                           },
        { "Identity",                         { &SupportsIdentity }                                     },
        { "Transpose",                        { &SupportsTranspose }                                    },
        { "Split",                            { &SupportsSplit }                                        },
        { "Concat",                           { &SupportsConcat }                                       },
        { "Slice",                            { &SupportsSlice }                                        },
        { "Pad",                              { &SupportsPad }                                          },
        { "Tile",                             { &SupportsTileOrExpand }                                 },
        { "Expand",                           { &SupportsTileOrExpand }                                 },
        { "Gather",                           { &SupportsGather }                                       },
    };
    return kRegistry;
}

}  // namespace

bool IsDefaultNodeSupported(const framework::SpineNode & node, const framework::SpineGraph & graph) {
    const auto & registry = DefaultCapabilityRegistry();
    const auto   it       = registry.find(node.OpType());
    if (it == registry.end()) {
        return false;
    }
    const auto & spec = it->second;
    if (node.Attributes().count("activation") || node.Attributes().count("fused_activation")) {
        return false;
    }
    if (!MatchesDomainPolicy(node.OpDomain(), spec.domain)) {
        return false;
    }
    if (spec.domain != DomainPolicy::kCustom &&
        (node.InputCount() == 0 || !node.Input(0).Exists() || node.OutputCount() == 0 || !node.Output(0).Exists())) {
        return false;
    }
    return spec.check(node, graph);
}

void CheckAndLegalizeDefaultGraph(framework::SpineGraph & graph) {
    backend::detail::CheckGraphNodes(graph, "default", [&](const framework::SpineNode & node) {
        return backend::detail::IsNodeSupportedInChannelLast(
            node, [&](const framework::SpineNode & view) { return IsDefaultNodeSupported(view, graph); });
    });
}
}  // namespace spacemit::operator_impl
