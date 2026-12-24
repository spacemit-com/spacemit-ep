// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "core/spine_exception.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/frontend/op_utils.h"
#include "paddle/frontend/spine_graph_importer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "framework/spine_graph.h"
#include "paddle/common/ddim.h"
#include "paddle/common/shape_expression.h"
#include "paddle/common/slice_geometry.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/utils/utils.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace cinn {
namespace tile_compiler {

using ::spacemit::framework::NodeAttributes;
using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;

::pir::Type DTypeToPirType(DLDataType dtype, ::pir::IrContext * ctx) {
    switch (::spacemit::core::DTypeKey(dtype)) {
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat32):
            return ::pir::Float32Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat64):
            return ::pir::Float64Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat16):
            return ::pir::Float16Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt32):
            return ::pir::Int32Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kUInt32):
            return ::pir::UInt32Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt8):
            return ::pir::Int8Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kUInt8):
            return ::pir::UInt8Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt16):
            return ::pir::Int16Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kUInt16):
            return ::pir::UInt16Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt64):
            return ::pir::Int64Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kUInt64):
            return ::pir::UInt64Type::get(ctx);
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kBool):
            return ::pir::BoolType::get(ctx);
        default:
            throw std::invalid_argument("SpineGraphImporter: unsupported data type " +
                                        ::spacemit::core::DTypeName(dtype));
    }
}

DLDataType PirTypeToDType(::pir::Type dtype) {
    if (dtype.isa<::pir::Float32Type>()) {
        return ::spacemit::core::dtype::kFloat32;
    }
    if (dtype.isa<::pir::Float64Type>()) {
        return ::spacemit::core::dtype::kFloat64;
    }
    if (dtype.isa<::pir::Float16Type>()) {
        return ::spacemit::core::dtype::kFloat16;
    }
    if (dtype.isa<::pir::Int32Type>()) {
        return ::spacemit::core::dtype::kInt32;
    }
    if (dtype.isa<::pir::UInt32Type>()) {
        return ::spacemit::core::dtype::kUInt32;
    }
    if (dtype.isa<::pir::Int8Type>()) {
        return ::spacemit::core::dtype::kInt8;
    }
    if (dtype.isa<::pir::UInt8Type>()) {
        return ::spacemit::core::dtype::kUInt8;
    }
    if (dtype.isa<::pir::Int16Type>()) {
        return ::spacemit::core::dtype::kInt16;
    }
    if (dtype.isa<::pir::UInt16Type>()) {
        return ::spacemit::core::dtype::kUInt16;
    }
    if (dtype.isa<::pir::Int64Type>()) {
        return ::spacemit::core::dtype::kInt64;
    }
    if (dtype.isa<::pir::UInt64Type>()) {
        return ::spacemit::core::dtype::kUInt64;
    }
    if (dtype.isa<::pir::BoolType>()) {
        return ::spacemit::core::dtype::kBool;
    }
    throw std::invalid_argument("Unsupported PIR element type for DLDataType");
}

namespace {

// ---------------------------------------------------------------------------
// Shared PIR type / attribute / emission helpers
// ---------------------------------------------------------------------------

::pir::DenseTensorType ConvertTensorType(const SpineTensor & tensor, ::pir::IrContext * ctx) {
    const auto elem_type = DTypeToPirType(tensor.Type(), ctx);
    if (!tensor.HasKnownRank()) {
        return ::pir::DenseTensorType::get(ctx, elem_type, ::common::DDim());
    }
    auto raw_dims = tensor.Dim();
    for (auto & d : raw_dims) {
        if (d < 0) d = ::pir::ShapedTypeInterface::kDynamic;
    }
    return ::pir::DenseTensorType::get(ctx, elem_type, ::common::make_ddim(raw_dims));
}

::pir::ArrayAttribute MakeInt64ArrayAttr(const std::vector<int64_t> & values, ::pir::IrContext * ctx) {
    std::vector<::pir::Attribute> items;
    items.reserve(values.size());
    for (int64_t v : values) {
        items.push_back(::pir::Int64Attribute::get(ctx, v));
    }
    return ::pir::ArrayAttribute::get(ctx, std::move(items));
}

::pir::ArrayAttribute ReadIntegerParameter(::pir::Value                      value,
                                           const ::pir::TensorDataContext &  tensor_data,
                                           ::pir::IrContext *                ctx) {
    const auto           type = value.type().dyn_cast<::pir::DenseTensorType>();
    std::vector<int64_t> decoded;
    if (!type || type.dims().size() != 1 || !tensor_data.ReadInt64(value, &decoded)) {
        SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: shape/axis parameter must be a constant integer vector");
    }
    return MakeInt64ArrayAttr(decoded, ctx);
}

::pir::Operation * EmitInferredOp(const char *                       name,
                                  const std::vector<::pir::Value> &  inputs,
                                  const ::pir::AttributeMap &        attributes,
                                  ::pir::Block *                     block,
                                  ::pir::IrContext *                 ctx) {
    const auto types = paddle::dialect::InferMetaForOp(name, inputs, attributes);
    auto *     op    = ::pir::Operation::Create(inputs, attributes, types, ctx->GetRegisteredOpInfo(name));
    block->push_back(op);
    return op;
}

::pir::Value CastValueTo(::pir::Value value, ::pir::Type dtype, ::pir::Block * block, ::pir::IrContext * ctx) {
    if (!value) {
        return value;
    }
    const auto type = value.type().cast<::pir::DenseTensorType>();
    if (type.dtype() == dtype) {
        return value;
    }
    auto * cast = ::pir::Operation::Create(
        { value },
        { { "dtype", paddle::dialect::DataTypeAttribute::get(ctx, paddle::dialect::TransToPhiDataType(dtype)) } },
        { ::pir::DenseTensorType::get(ctx, dtype, type.dims()) }, ctx->GetRegisteredOpInfo("pd_op.cast"));
    block->push_back(cast);
    return cast->result(0);
}

::pir::AttributeMap ConvertAttributes(const SpineNode & node, ::pir::IrContext * ctx) {
    ::pir::AttributeMap   attrs;
    const NodeAttributes & onnx_attrs = node.Attributes();

    for (const auto & [name, proto] : onnx_attrs) {
        switch (proto.type()) {
            case ONNX_NAMESPACE::AttributeProto::INT:
                attrs[name] = ::pir::Int64Attribute::get(ctx, proto.i());
                break;
            case ONNX_NAMESPACE::AttributeProto::FLOAT:
                attrs[name] = ::pir::FloatAttribute::get(ctx, static_cast<float>(proto.f()));
                break;
            case ONNX_NAMESPACE::AttributeProto::STRING:
                attrs[name] = ::pir::StrAttribute::get(ctx, proto.s());
                break;
            case ONNX_NAMESPACE::AttributeProto::INTS:
                {
                    std::vector<::pir::Attribute> int_attrs;
                    int_attrs.reserve(proto.ints_size());
                    for (int64_t v : proto.ints()) {
                        int_attrs.push_back(::pir::Int64Attribute::get(ctx, v));
                    }
                    attrs[name] = ::pir::ArrayAttribute::get(ctx, int_attrs);
                    break;
                }
            case ONNX_NAMESPACE::AttributeProto::FLOATS:
                {
                    std::vector<::pir::Attribute> float_attrs;
                    float_attrs.reserve(proto.floats_size());
                    for (float v : proto.floats()) {
                        float_attrs.push_back(::pir::FloatAttribute::get(ctx, v));
                    }
                    attrs[name] = ::pir::ArrayAttribute::get(ctx, float_attrs);
                    break;
                }
            default:
                // Unsupported attribute kind: leave it out rather than fail the
                // whole graph (matches the frontend's best-effort contract).
                break;
        }
    }
    return attrs;
}

void RenameFloatAttribute(::pir::AttributeMap * attrs,
                          const std::string &   op_type,
                          const char *          source,
                          const char *          target,
                          float                 fallback,
                          ::pir::IrContext *    ctx) {
    const auto it    = attrs->find(source);
    float      value = fallback;
    if (it != attrs->end()) {
        const auto attr = it->second.dyn_cast<::pir::FloatAttribute>();
        SPINE_EXPECT(attr, "SpineGraphImporter: {} attribute {} must be float", op_type, source);
        value = attr.data();
        attrs->erase(it);
    }
    (*attrs)[target] = ::pir::FloatAttribute::get(ctx, value);
}

void ApplyDefaultSpatialDataFormat(const SpineNode & node, ::pir::IrContext * ctx, ::pir::AttributeMap * attrs) {
    // ORT's transformed domain takes priority. Standard-domain nodes may
    // specify a layout explicitly. Both execution paths default to channels-last.
    const size_t rank           = node.Input(0).Dim().size();
    const char * last_formats[] = { "NWC", "NHWC", "NDHWC" };
    if (node.OpDomain() == ::spacemit::framework::kMSInternalNHWCDomain || !attrs->count("data_format")) {
        (*attrs)["data_format"] = ::pir::StrAttribute::get(ctx, last_formats[rank - 3]);
    }
}

void ImportPadValue(const ONNX_NAMESPACE::TensorProto & value,
                    DLDataType                          type,
                    ::pir::IrContext *                  ctx,
                    ::pir::AttributeMap *               attrs) {
    using namespace ::spacemit::core;
    const auto read = [&](auto scalar) {
        std::memcpy(&scalar, value.raw_data().data(), sizeof(scalar));
        return scalar;
    };
    if (type == dtype::kFloat32 || type == dtype::kFloat16) {
        // Preserve the fill bytes, including signed zero, through attribute uniquing.
        const int64_t bits       = type == dtype::kFloat32 ? read(uint32_t{}) : read(uint16_t{});
        (*attrs)["pad_value_bits"] = ::pir::Int64Attribute::get(ctx, bits);
        return;
    }
    int64_t integer;
    if (type == dtype::kInt64) integer = read(int64_t{});
    else if (type == dtype::kInt32) integer = read(int32_t{});
    else if (type == dtype::kInt8) integer = read(int8_t{});
    else integer = read(uint8_t{});
    (*attrs)["pad_value"] = ::pir::Int64Attribute::get(ctx, integer);
}

void CheckConstantIndices(const ::pir::TensorDataContext & data,
                          ::pir::Value                     indices,
                          int64_t                          extent,
                          const std::string &              op) {
    if (!data.IsInitializer(indices)) return;
    std::vector<int64_t> values;
    if (!data.ReadInt64(indices, &values))
        throw std::invalid_argument(op + " requires the complete constant index payload");
    if (extent > 0 && std::any_of(values.begin(), values.end(),
                                  [extent](int64_t index) { return index < -extent || index >= extent; }))
        throw std::invalid_argument(op + " constant index is out of bounds");
}

// ---------------------------------------------------------------------------
// Staged dispatch types and forward declaration
// ---------------------------------------------------------------------------

struct NodeImportContext {
    SpineNode &                                           node;
    const SpineGraph &                                    graph;
    ::pir::Block *                                        block;
    ::pir::IrContext *                                    ctx;
    const std::unordered_map<std::string, ::pir::Value> & value_map;
    SpineGraphImportResult *                              imported;

    std::string               pd_op_name;
    ::pir::OpInfo             op_info;
    ::pir::AttributeMap       attrs;
    std::vector<::pir::Value> operands;
    std::vector<::pir::Type>  result_types;
};

enum class OperandPolicy : uint8_t {
    kAll,                // Collect every input slot in order.
    kNone,               // Skip generic attribute conversion and operand collection (ConstantOfShape).
    kFirstOnly,          // Collect only operand 0 (Pad, Tile, Expand).
    kDropSecondIfShape,  // Drop slot 1 when attrs already carries "shape" (Reshape).
    kDropSecondIfAxis,   // Drop slot 1 when attrs already carries "axis" (Squeeze, Unsqueeze).
};

enum class ResultTypePolicy : uint8_t {
    kDeclared,      // Derive result types from node's declared output SpineTensors.
    kExtendedNorm,  // Infer multi-output types via InferExtendedNormalization after Stage 5a.
    kFirstOperand,  // Single output matching operands[0].type() (BatchNormalization).
};

using ResolveOpFn    = std::string (*)(const SpineNode &);
using ConvertAttrsFn = void (*)(const SpineNode &, const SpineGraph &, ::pir::IrContext *, ::pir::AttributeMap *);
using PrepareOpFn    = void (*)(NodeImportContext *);
using EmitOpFn       = ::pir::Operation * (*)(NodeImportContext *);

struct ImportOpRule {
    std::string      pd_op;
    ResolveOpFn      resolve_op     = nullptr;
    ConvertAttrsFn   convert_attrs  = nullptr;
    OperandPolicy    operand_policy = OperandPolicy::kAll;
    PrepareOpFn      prepare        = nullptr;
    EmitOpFn         emit_direct    = nullptr;
    ResultTypePolicy result_policy  = ResultTypePolicy::kDeclared;
    EmitOpFn         finalize       = nullptr;
};

::pir::Operation * ConvertNode(SpineNode &                                           node,
                               const SpineGraph &                                    graph,
                               ::pir::Block *                                        block,
                               ::pir::IrContext *                                    ctx,
                               const std::unordered_map<std::string, ::pir::Value> & value_map,
                               SpineGraphImportResult *                              imported);

// ---------------------------------------------------------------------------
// Stage 1: Dynamic target pd_op resolution
// ---------------------------------------------------------------------------

std::string ResolveBitShiftOp(const SpineNode & node) {
    std::string direction;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveBitShift(node, &direction),
                 "SpineGraphImporter: unsupported BitShift schema or geometry at {}", node.Name());
    return direction == "LEFT" ? "pd_op.bitwise_left_shift" : "pd_op.bitwise_right_shift";
}

std::string ResolveLocalPoolOp(const SpineNode & node, const char * suffix) {
    const auto rank = node.Input(0).Dim().size();
    SPINE_EXPECT(rank >= 3 && rank <= 5, "SpineGraphImporter: local Pool requires rank 3/4/5");
    return "pd_op.pool" + std::to_string(rank - 2) + suffix;
}

std::string ResolveAveragePoolOp(const SpineNode & node) { return ResolveLocalPoolOp(node, "d_avg"); }
std::string ResolveMaxPoolOp(const SpineNode & node) { return ResolveLocalPoolOp(node, "d_max"); }

std::string ResolveResizeOp(const SpineNode & node) {
    const auto rank = node.Input(0).Dim().size();
    SPINE_EXPECT(rank >= 3 && rank <= 5, "SpineGraphImporter: Resize requires rank 3/4/5");
    return "pd_op.resize" + std::to_string(rank - 2) + "d";
}

std::string ResolveConvTransposeOp(const SpineNode & node) {
    return "pd_op.conv" + std::to_string(node.Input(0).Dim().size() - 2) + "d_transpose";
}

std::string ResolveConvOp(const SpineNode & node) {
    const auto rank = node.Input(0).Dim().size();
    if (rank < 3 || rank > 5) throw std::invalid_argument("SpineGraphImporter: unsupported Conv rank");
    return "pd_op.conv" + std::to_string(rank - 2) + "d";
}

// ---------------------------------------------------------------------------
// Stage 2: Op-specific attribute normalization and validation
// ---------------------------------------------------------------------------

void ConvertExtendedNormBase(const SpineNode & node, ::pir::IrContext * ctx, ::pir::AttributeMap * attrs,
                             float default_epsilon) {
    SPINE_EXPECT(onnxruntime::spacemit::SupportsExtendedNormalization(node), "Unsupported normalization schema");
    if (!attrs->count("epsilon")) (*attrs)["epsilon"] = ::pir::FloatAttribute::get(ctx, default_epsilon);
    (*attrs)["stash_type"] = ::pir::Int64Attribute::get(ctx, 1);
}

void AttachNormOutputMask(const SpineNode & node, ::pir::IrContext * ctx, ::pir::AttributeMap * attrs) {
    int64_t mask = 0;
    for (size_t i = 0; i < node.OutputCount(); ++i) {
        if (node.OutputPtr(i) && !node.Output(i).Name().empty()) mask |= int64_t(1) << i;
    }
    (*attrs)["output_mask"] = ::pir::Int64Attribute::get(ctx, mask);
}

void ConvertRmsNormAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                              ::pir::AttributeMap * attrs) {
    ConvertExtendedNormBase(node, ctx, attrs, 1e-5f);
}

void ConvertSimplifiedLayerNormAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                          ::pir::AttributeMap * attrs) {
    ConvertExtendedNormBase(node, ctx, attrs, 1e-5f);
    AttachNormOutputMask(node, ctx, attrs);
}

void ConvertSkipSimplifiedLayerNormAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                              ::pir::AttributeMap * attrs) {
    ConvertExtendedNormBase(node, ctx, attrs, 1e-12f);
    AttachNormOutputMask(node, ctx, attrs);
}

void ConvertInstanceNormAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                   ::pir::AttributeMap * attrs) {
    ConvertExtendedNormBase(node, ctx, attrs, 1e-5f);
    (*attrs)["channel_axis"] = ::pir::Int64Attribute::get(ctx, onnxruntime::spacemit::NormalizationChannelAxis(node));
    attrs->erase("data_format");
}

void ConvertGroupNormAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                ::pir::AttributeMap * attrs) {
    ConvertExtendedNormBase(node, ctx, attrs, 1e-5f);
    (*attrs)["channel_axis"] = ::pir::Int64Attribute::get(ctx, onnxruntime::spacemit::NormalizationChannelAxis(node));
    attrs->erase("data_format");
    (*attrs)["groups"] = attrs->at("num_groups");
    attrs->erase("num_groups");
    const bool legacy_affine     = node.SinceVersion() > 0 && node.SinceVersion() < 21;
    (*attrs)["group_affine"]     = ::pir::Int64Attribute::get(ctx, legacy_affine ? 1 : 0);
    (*attrs)["round_normalized"] = ::pir::Int64Attribute::get(ctx, legacy_affine ? 0 : 1);
}

void ConvertBatchNormAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                ::pir::AttributeMap * attrs) {
    SPINE_EXPECT(onnxruntime::spacemit::SupportsBatchNormalization(node),
                 "Unsupported BatchNormalization schema");
    if (!attrs->count("epsilon")) (*attrs)["epsilon"] = ::pir::FloatAttribute::get(ctx, 1e-5f);
    (*attrs)["channel_axis"] = ::pir::Int64Attribute::get(ctx, onnxruntime::spacemit::BatchNormChannelAxis(node));
    attrs->erase("training_mode");
    attrs->erase("spatial");
    attrs->erase("data_format");
}

void ConvertSqueezeUnsqueezeAttributes(const SpineNode &, const SpineGraph &, ::pir::IrContext *,
                                       ::pir::AttributeMap * attrs) {
    const auto axes = attrs->find("axes");
    if (axes != attrs->end()) {
        (*attrs)["axis"] = axes->second;
        attrs->erase(axes);
    }
}

void ValidatePReluAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext *, ::pir::AttributeMap *) {
    if (node.InputCount() < 2 || !node.InputPtr(0) || !node.InputPtr(1))
        SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: PRelu requires input and slope");
    const auto input = node.Input(0).Dim();
    const auto slope = node.Input(1).Dim();
    // The imported pd_op.prelu always broadcasts slope into X. Source
    // diagnostic provenance must not change that operation's semantics.
    // Runtime dimensions are checked again after shape binding.
    if (slope.size() > input.size())
        SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: PRelu slope rank exceeds input rank");
    for (size_t i = 0; i < slope.size(); ++i) {
        const auto x = input[input.size() - slope.size() + i];
        const auto a = slope[i];
        if (x >= 0 && a >= 0 && a != 1 && a != x)
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: PRelu slope must broadcast into input without expansion");
    }
}

void ConvertArgReductionAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                   ::pir::AttributeMap * attrs) {
    onnxruntime::spacemit::ArgReductionConfig config;
    if (!onnxruntime::spacemit::ResolveArgReduction(node, &config))
        SPINE_THROW_INVALID_ARGUMENT("Unsupported Arg reduction schema");
    (*attrs)["axis"]              = ::pir::Int64Attribute::get(ctx, config.axis);
    (*attrs)["keepdims"]          = ::pir::BoolAttribute::get(ctx, config.keepdims);
    (*attrs)["select_last_index"] = ::pir::BoolAttribute::get(ctx, config.select_last_index);
    (*attrs)["flatten"]           = ::pir::BoolAttribute::get(ctx, false);
    (*attrs)["dtype"]             = paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::INT64);
}

void ConvertDynamicQuantizeLinearAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                            ::pir::AttributeMap * attrs) {
    if (!onnxruntime::spacemit::ResolveDynamicQuantizeLinear(node))
        SPINE_THROW_INVALID_ARGUMENT("Unsupported DynamicQuantizeLinear schema");
    (*attrs)["dtype"] = paddle::dialect::DataTypeAttribute::get(
        ctx, node.Output(0).Type() == ::spacemit::core::dtype::kInt8 ? phi::DataType::INT8 : phi::DataType::UINT8);
}

void ConvertHardSigmoidAttributes(const SpineNode &, const SpineGraph &, ::pir::IrContext * ctx,
                                  ::pir::AttributeMap * attrs) {
    // ONNX HardSigmoid spells the parameters alpha/beta, while pd_op uses
    // slope/offset. Materialize the ONNX defaults as well: generic PIR ops do
    // not inherit the source dialect's optional-attribute defaults.
    const auto read_float = [attrs](const char * name, float fallback) {
        const auto it = attrs->find(name);
        if (it == attrs->end()) {
            return fallback;
        }
        const auto value = it->second.dyn_cast<::pir::FloatAttribute>();
        if (!value) {
            throw std::invalid_argument(std::string("SpineGraphImporter: HardSigmoid attribute '") + name +
                                        "' must be float");
        }
        return value.data();
    };
    (*attrs)["slope"]  = ::pir::FloatAttribute::get(ctx, read_float("alpha", 0.2f));
    (*attrs)["offset"] = ::pir::FloatAttribute::get(ctx, read_float("beta", 0.5f));
    attrs->erase("alpha");
    attrs->erase("beta");
}

// Preserve ONNX defaults while publishing only the pd_op attribute names.
void ConvertLeakyReluAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                ::pir::AttributeMap * attrs) {
    RenameFloatAttribute(attrs, node.OpType(), "alpha", "negative_slope", 0.01f, ctx);
}

void ConvertSwishAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                            ::pir::AttributeMap * attrs) {
    RenameFloatAttribute(attrs, node.OpType(), "alpha", "beta", 1.f, ctx);
}

void ConvertSeluAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                           ::pir::AttributeMap * attrs) {
    RenameFloatAttribute(attrs, node.OpType(), "gamma", "scale", 1.0507f, ctx);
}

void ConvertHardSwishAttributes(const SpineNode &, const SpineGraph &, ::pir::IrContext *,
                                ::pir::AttributeMap * attrs) {
    // pd_op.hard_swish has fixed 1/6, 0.5 semantics and no attributes. Legacy
    // graph fusion may copy the source HardSigmoid's ONNX attrs onto the fused
    // node; do not leak those foreign attrs into the Paddle op.
    attrs->erase("alpha");
    attrs->erase("beta");
}

void ConvertCastAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                           ::pir::AttributeMap * attrs) {
    if (node.OutputCount() != 1U || node.OutputPtr(0) == nullptr) {
        SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: Cast '{}' must have one typed output", node.Name());
    }
    const auto output = node.Output(0).Type();
    if (const auto to = node.Attributes().find("to");
        to != node.Attributes().end() &&
        (to->second.type() != ONNX_NAMESPACE::AttributeProto::INT ||
         to->second.i() != SpineTensor::ConvertToOnnxDataType(output))) {
        SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: Cast '{}' target disagrees with output '{}'",
                                     node.Name(), node.Output(0).Name());
    }
    const ::pir::Type output_dtype = DTypeToPirType(output, ctx);
    (*attrs)["dtype"] =
        paddle::dialect::DataTypeAttribute::get(ctx, paddle::dialect::TransToPhiDataType(output_dtype));
    attrs->erase("to");
}

void ConvertPoolAttributesImpl(const SpineNode & node, ::pir::IrContext * ctx, ::pir::AttributeMap * attrs,
                               bool is_global, bool is_average) {
    const size_t rank = node.Input(0).Dim().size();
    SPINE_EXPECT(rank >= 3 && rank <= 5, "SpineGraphImporter: Pool requires rank 3/4/5");
    const size_t spatial = rank - 2;
    SPINE_EXPECT(node.OutputCount() == 1, "SpineGraphImporter: Pool indices outputs are unsupported");
    if (!is_global) {
        for (const auto * key : { "storage_order", "adaptive" }) {
            const auto found = attrs->find(key);
            if (found != attrs->end()) {
                const auto value = found->second.dyn_cast<::pir::Int64Attribute>();
                SPINE_EXPECT(value && value.data() == 0, "SpineGraphImporter: unsupported Pool {}", key);
            }
        }
        const auto array = [&](const char * source, const char * target, size_t count, int64_t fallback) {
            const auto found = attrs->find(source);
            const auto value = found == attrs->end()
                                   ? ::pir::ArrayAttribute::get(
                                         ctx, std::vector<::pir::Attribute>(count, ::pir::Int64Attribute::get(ctx, fallback)))
                                   : found->second.dyn_cast<::pir::ArrayAttribute>();
            SPINE_EXPECT(value && value.size() == count, "SpineGraphImporter: invalid Pool {}", source);
            for (const auto item : value.AsVector()) {
                const auto integer = item.dyn_cast<::pir::Int64Attribute>();
                SPINE_EXPECT(integer && (std::string(source) == "pads" ? integer.data() >= 0 : integer.data() > 0),
                             "SpineGraphImporter: invalid Pool {} element", source);
            }
            (*attrs)[target] = value;
            if (std::string(source) != target) attrs->erase(source);
        };
        SPINE_EXPECT(attrs->count("kernel_shape"), "SpineGraphImporter: local Pool requires kernel_shape");
        array("kernel_shape", "kernel_size", spatial, 1);
        array("strides", "strides", spatial, 1);
        array("pads", "paddings", spatial * 2, 0);
        array("dilations", "dilations", spatial, 1);
        const auto integer = [&](const char * name, int64_t fallback) {
            const auto it    = attrs->find(name);
            const auto value = it == attrs->end() ? ::pir::Int64Attribute::get(ctx, fallback)
                                                  : it->second.dyn_cast<::pir::Int64Attribute>();
            SPINE_EXPECT(value && (value.data() == 0 || value.data() == 1),
                         "SpineGraphImporter: Pool {} must be zero or one", name);
            (*attrs)[name] = value;
        };
        integer("ceil_mode", 0);
        if (is_average) integer("count_include_pad", 0);
        (*attrs)["padding_algorithm"] =
            attrs->count("auto_pad") ? attrs->at("auto_pad") : ::pir::StrAttribute::get(ctx, "NOTSET");
        const auto mode = attrs->at("padding_algorithm").dyn_cast<::pir::StrAttribute>();
        SPINE_EXPECT(mode && (mode.AsString() == "NOTSET" || mode.AsString() == "EXPLICIT" ||
                              mode.AsString() == "VALID" || mode.AsString() == "SAME_UPPER" ||
                              mode.AsString() == "SAME_LOWER"),
                     "SpineGraphImporter: unsupported Pool auto_pad");
        attrs->erase("auto_pad");
    }
    // Avg/max and local/global semantics are carried by the operation type.
    attrs->erase("pool_type");
    attrs->erase("global_pooling");
    ApplyDefaultSpatialDataFormat(node, ctx, attrs);
}

void ConvertLocalMaxPoolAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                   ::pir::AttributeMap * attrs) {
    ConvertPoolAttributesImpl(node, ctx, attrs, /*is_global=*/false, /*is_average=*/false);
}

void ConvertLocalAveragePoolAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                       ::pir::AttributeMap * attrs) {
    ConvertPoolAttributesImpl(node, ctx, attrs, /*is_global=*/false, /*is_average=*/true);
}

void ConvertGlobalPoolAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                                 ::pir::AttributeMap * attrs) {
    ConvertPoolAttributesImpl(node, ctx, attrs, /*is_global=*/true, /*is_average=*/false);
}

void ConvertConvAttributes(const SpineNode & node, const SpineGraph &, ::pir::IrContext * ctx,
                           ::pir::AttributeMap * attrs) {
    const size_t rank = node.Input(0).Dim().size();
    if (rank < 3 || rank > 5 || node.Input(1).Dim().size() != rank)
        throw std::invalid_argument("SpineGraphImporter: Conv requires matching rank 3, 4, or 5 tensors");
    const size_t spatial          = rank - 2;
    const char * weight_formats[] = { "OIW", "OIHW", "OIDHW" };
    (*attrs)["weight_format"]     = ::pir::StrAttribute::get(ctx, weight_formats[spatial - 1]);
    const auto array              = [&](const char * name, size_t count, int64_t fallback) {
        if (attrs->count(name)) return;
        (*attrs)[name] = ::pir::ArrayAttribute::get(
            ctx, std::vector<::pir::Attribute>(count, ::pir::Int64Attribute::get(ctx, fallback)));
    };
    array("strides", spatial, 1);
    array("dilations", spatial, 1);
    array("pads", spatial * 2, 0);
    const auto ints = [&](const char * name) {
        std::vector<int64_t> values;
        auto                 arr = attrs->at(name).dyn_cast<::pir::ArrayAttribute>();
        if (!arr) throw std::invalid_argument("SpineGraphImporter: Conv geometry must be integer arrays");
        for (auto value : arr.AsVector()) {
            auto integer = value.dyn_cast<::pir::Int64Attribute>();
            if (!integer) throw std::invalid_argument("SpineGraphImporter: Conv geometry must be integer arrays");
            values.push_back(integer.data());
        }
        return values;
    };
    if (attrs->count("kernel_shape")) {
        const auto kernel = ints("kernel_shape");
        const auto weight = node.Input(1).Dim();
        if (kernel.size() != spatial)
            throw std::invalid_argument("SpineGraphImporter: Conv kernel_shape rank conflicts with weight");
        for (size_t axis = 0; axis < spatial; ++axis) {
            if (kernel[axis] <= 0 || (weight[axis + 2] >= 0 && kernel[axis] != weight[axis + 2]))
                throw std::invalid_argument("SpineGraphImporter: Conv kernel_shape conflicts with weight");
        }
    }
    auto strides = ints("strides"), dilations = ints("dilations"), pads = ints("pads");
    if (strides.size() != spatial || dilations.size() != spatial || pads.size() != spatial * 2)
        throw std::invalid_argument("SpineGraphImporter: Conv geometry rank mismatch");
    (*attrs)["padding_algorithm"] =
        attrs->count("auto_pad") ? attrs->at("auto_pad") : ::pir::StrAttribute::get(ctx, "NOTSET");
    const auto algorithm_attr = attrs->at("padding_algorithm").dyn_cast<::pir::StrAttribute>();
    if (!algorithm_attr) throw std::invalid_argument("SpineGraphImporter: Conv auto_pad must be a string");
    const auto algorithm = algorithm_attr.AsString();
    if (algorithm != "NOTSET" && algorithm != "EXPLICIT" && algorithm != "VALID" &&
        algorithm != "SAME_UPPER" && algorithm != "SAME_LOWER")
        throw std::invalid_argument("SpineGraphImporter: unsupported Conv auto_pad");
    for (size_t axis = 0; axis < spatial; ++axis) {
        if (strides[axis] <= 0 || dilations[axis] <= 0)
            throw std::invalid_argument("SpineGraphImporter: Conv stride/dilation must be positive");
    }
    // Auto padding is materialized after shared shape inference has updated
    // SSA operand types. Source graph intermediate metadata may be stale
    // when a new runtime input shape is specialized.
    // Keep ONNX aliases for the existing 2D TileCompiler consumers.
    (*attrs)["paddings"] = attrs->at("pads");
    (*attrs)["groups"]   = attrs->count("group") ? attrs->at("group") : ::pir::Int64Attribute::get(ctx, 1);
    (*attrs)["group"]    = attrs->at("groups");
    ApplyDefaultSpatialDataFormat(node, ctx, attrs);
}

void ConvertConvTransposeAttributes(const SpineNode & node, const SpineGraph & graph, ::pir::IrContext * ctx,
                                    ::pir::AttributeMap * attrs) {
    ::common::ConvTransposeGeometry geometry;
    if (!::onnxruntime::spacemit::ResolveConvTranspose(node, &geometry, &graph, /*allow_half_weight_scale=*/true,
                                                       /*allow_dynamic=*/true)) {
        throw std::invalid_argument("SpineGraphImporter: unsupported ConvTranspose geometry or operand schema");
    }
    (*attrs)["data_format"] = ::pir::StrAttribute::get(
        ctx, geometry.kernel.size() == 1 ? "NWC" : geometry.kernel.size() == 3 ? "NDHWC" : "NHWC");
    (*attrs)["weight_format"] = ::pir::StrAttribute::get(
        ctx, geometry.kernel.size() == 1 ? "IOW" : geometry.kernel.size() == 3 ? "IODHW" : "IOHW");
    (*attrs)["groups"]            = ::pir::Int64Attribute::get(ctx, geometry.groups);
    const auto pad                = attrs->find("auto_pad");
    (*attrs)["padding_algorithm"] = pad == attrs->end() ? ::pir::StrAttribute::get(ctx, "NOTSET") : pad->second;
    (*attrs)["kernel_shape"]      = MakeInt64ArrayAttr(geometry.kernel, ctx);
    (*attrs)["strides"]           = MakeInt64ArrayAttr(geometry.strides, ctx);
    (*attrs)["dilations"]         = MakeInt64ArrayAttr(geometry.dilations, ctx);
    (*attrs)["paddings"]          = MakeInt64ArrayAttr(geometry.pads, ctx);
    (*attrs)["output_padding"]    = MakeInt64ArrayAttr(geometry.output_padding, ctx);
    if (const auto it = attrs->find("output_shape"); it != attrs->end()) {
        (*attrs)["output_size"] = it->second;
        attrs->erase("output_shape");
    }
    attrs->erase("pads");
    attrs->erase("group");
    attrs->erase("auto_pad");
}

void ConvertMatrixAttributes(const SpineNode &, const SpineGraph &, ::pir::IrContext * ctx,
                             ::pir::AttributeMap * attrs) {
    // Matrix flags keep the same transA/transB names across SpineGraph and PIR.
    // Only their representation changes from integer attributes to booleans.
    for (const char * name : { "transA", "transB" }) {
        const auto it   = attrs->find(name);
        bool       flag = false;
        if (it != attrs->end()) {
            const auto value = it->second.dyn_cast<::pir::Int64Attribute>();
            if (!value) {
                throw std::invalid_argument(std::string("SpineGraphImporter: matrix flag '") + name +
                                            "' must be an integer");
            }
            flag = value.data() != 0;
        }
        (*attrs)[name] = ::pir::BoolAttribute::get(ctx, flag);
    }
}

void ConvertGemmAttributes(const SpineNode & node, const SpineGraph & graph, ::pir::IrContext * ctx,
                           ::pir::AttributeMap * attrs) {
    if (node.Input(1).Dim().size() != 2) {
        throw std::invalid_argument("Gemm requires a rank-two B operand");
    }
    ConvertMatrixAttributes(node, graph, ctx, attrs);
}

void ConvertPadAttributes(const SpineNode & node, const SpineGraph & graph, ::pir::IrContext * ctx,
                          ::pir::AttributeMap * attrs) {
    onnxruntime::spacemit::PadConfig config;
    SPINE_EXPECT(onnxruntime::spacemit::ResolvePad(node, graph, &config),
                 "SpineGraphImporter: Pad requires supported immutable parameters");
    std::vector<::pir::Attribute> paddings;
    for (auto value : config.paddings) paddings.push_back(::pir::Int32Attribute::get(ctx, value));
    (*attrs)["paddings"] = ::pir::ArrayAttribute::get(ctx, paddings);
    (*attrs)["mode"]     = ::pir::StrAttribute::get(ctx, config.mode);
    if (config.value) ImportPadValue(*config.value, node.Input(0).Type(), ctx, attrs);
}

void ConvertTileAttributes(const SpineNode & node, const SpineGraph & graph, ::pir::IrContext * ctx,
                           ::pir::AttributeMap * attrs) {
    std::vector<int64_t> repeats;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveTile(node, graph, &repeats),
                 "SpineGraphImporter: {} requires supported immutable parameters", node.OpType());
    (*attrs)["repeat_times"] = MakeInt64ArrayAttr(repeats, ctx);
}

void ConvertBitShiftAttributes(const SpineNode &, const SpineGraph &, ::pir::IrContext *,
                               ::pir::AttributeMap * attrs) {
    attrs->erase("direction");
}

// ---------------------------------------------------------------------------
// Stage 3: Operand collection
// ---------------------------------------------------------------------------

std::vector<::pir::Value> CollectOperands(const NodeImportContext & state, OperandPolicy policy) {
    if (policy == OperandPolicy::kNone) {
        return {};
    }
    // A Reshape / Squeeze / Unsqueeze whose shape / axes initializer was folded
    // into an attribute (FoldShapeOpConstantAttrs) must not ALSO emit that
    // initializer as a tensor operand — pd_op.reshape carries shape as an
    // IntArray attribute OR a tensor operand, never both.
    const bool drop_second =
        (policy == OperandPolicy::kDropSecondIfShape && state.attrs.count("shape") != 0) ||
        (policy == OperandPolicy::kDropSecondIfAxis && state.attrs.count("axis") != 0);
    const size_t operand_count = policy == OperandPolicy::kFirstOnly ? 1U : state.node.InputCount();

    std::vector<::pir::Value> operands;
    operands.reserve(operand_count);
    for (size_t i = 0; i < operand_count; ++i) {
        if (drop_second && i == 1) {
            // shape/axes already carried as an attribute — drop the operand.
            continue;
        }
        const SpineTensor * input_tensor = state.node.InputPtr(i);
        if (input_tensor == nullptr || input_tensor->Name().empty()) {
            operands.push_back(::pir::Value());
            continue;
        }
        auto it = state.value_map.find(input_tensor->Name());
        if (it == state.value_map.end()) {
            throw std::invalid_argument("SpineGraphImporter: input tensor '" + input_tensor->Name() +
                                        "' not found in value map for op '" + state.pd_op_name + "'");
        }
        operands.push_back(it->second);
    }
    return operands;
}

// ---------------------------------------------------------------------------
// Stage 4a: Pre-quantization preparation hooks
// ---------------------------------------------------------------------------

void PrepareSoftmax(NodeImportContext * state) {
    int64_t axis;
    if (!onnxruntime::spacemit::ResolveSoftmaxAxis(state->node, &axis)) {
        SPINE_THROW_INVALID_ARGUMENT("{} requires matching floating tensors, known rank and valid axis",
                                     state->node.OpType());
    }
    state->attrs["axis"] = ::pir::Int32Attribute::get(state->ctx, axis);
}

void PrepareReductionImpl(NodeImportContext * state, const char * noop_pd_op) {
    std::vector<int64_t>         decoded;
    const std::vector<int64_t> * payload = nullptr;
    if (state->operands.size() == 2 && state->operands[1]) {
        const auto values = ReadIntegerParameter(state->operands[1], state->imported->tensor_data, state->ctx);
        for (auto value : values.AsVector()) decoded.push_back(value.dyn_cast<::pir::Int64Attribute>().data());
        payload = &decoded;
    }
    onnxruntime::spacemit::ReductionConfig config;
    if (!onnxruntime::spacemit::ResolveReduction(state->node, &config, nullptr, payload))
        SPINE_THROW_INVALID_ARGUMENT("Reduction requires valid axes and complete immutable initializer payload");
    state->attrs.erase("axes");
    state->attrs.erase("keepdims");
    state->attrs.erase("noop_with_empty_axes");
    state->attrs["axis"]    = MakeInt64ArrayAttr(config.axes, state->ctx);
    state->attrs["keepdim"] = ::pir::BoolAttribute::get(state->ctx, config.keepdims);
    state->operands.resize(1);
    if (config.noop) {
        // An empty axis list skips only the reduction in sqrt(sum(x*x)).
        state->pd_op_name = noop_pd_op;
        state->op_info    = state->ctx->GetRegisteredOpInfo(state->pd_op_name);
        state->attrs.clear();
    }
}

void PrepareReduction(NodeImportContext * state) { PrepareReductionImpl(state, "pd_op.copy"); }
void PrepareReduceL2(NodeImportContext * state) { PrepareReductionImpl(state, "pd_op.abs"); }

void PrepareReshape(NodeImportContext * state) {
    if (state->operands.size() == 2 && state->operands[1] &&
        state->imported->tensor_data.IsInitializer(state->operands[1]) &&
        state->imported->tensor_data.Find(state->operands[1])) {
        state->attrs["shape"] = ReadIntegerParameter(state->operands[1], state->imported->tensor_data, state->ctx);
        state->operands.resize(1);
    }
}

void PrepareSqueezeUnsqueezeImpl(NodeImportContext * state, bool require_axes) {
    const auto & node = state->node;
    if (state->operands.empty() || !state->operands[0] || state->operands.size() > 2 || node.OutputCount() != 1 ||
        node.Input(0).Type() != node.Output(0).Type()) {
        SPINE_THROW_INVALID_ARGUMENT(
            "SpineGraphImporter: shape view requires one data tensor and optional constant axes");
    }
    if (state->operands.size() == 2 && state->operands[1]) {
        state->attrs["axis"] = ReadIntegerParameter(state->operands[1], state->imported->tensor_data, state->ctx);
    }
    state->operands.resize(1);
    if (!state->attrs.count("axis")) {
        if (require_axes)
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: Unsqueeze requires axes");
        state->attrs["axis"] = ::pir::ArrayAttribute::get(state->ctx, std::vector<::pir::Attribute>{});
    }
    if (!state->attrs.at("axis").isa<::pir::ArrayAttribute>()) {
        SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: shape-view axes must be an integer array");
    }
    // Use the same axis checks as inference. Omitted Squeeze axes can
    // leave the rank unresolved until symbolic extents are bound.
    if (node.Input(0).HasKnownRank()) {
        const auto inferred = paddle::dialect::InferMetaForOp(state->pd_op_name, state->operands, state->attrs);
        if (!inferred.empty() && !onnxruntime::spacemit::MatchesLogicalShape(
                                     node.Output(0),
                                     ::common::vectorize(inferred[0].cast<::pir::DenseTensorType>().dims()))) {
            SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: shape view '{}' disagrees with its axes", node.Name());
        }
    }
}

void PrepareSqueeze(NodeImportContext * state) { PrepareSqueezeUnsqueezeImpl(state, /*require_axes=*/false); }
void PrepareUnsqueeze(NodeImportContext * state) { PrepareSqueezeUnsqueezeImpl(state, /*require_axes=*/true); }

void PrepareSplit(NodeImportContext * state) {
    const auto & node = state->node;
    SPINE_EXPECT(!state->operands.empty() && state->operands.size() <= 2 && state->operands[0] &&
                     node.OutputCount() > 0,
                 "Split requires data, optional constant sections and outputs");
    const bool section_input = state->operands.size() == 2 && state->operands[1];
    if (section_input) {
        SPINE_EXPECT(!state->attrs.count("split") && !state->attrs.count("num_outputs"),
                     "Split has conflicting section specifications");
        // Symbolic-only imports may not load initializer payloads. Keep that
        // operand and the declared output shapes until executable import.
        if (state->imported->tensor_data.Find(state->operands[1])) {
            state->attrs["split"] = ReadIntegerParameter(state->operands[1], state->imported->tensor_data, state->ctx);
            state->operands.resize(1);
        }
    }
    if (state->attrs.count("split")) {
        SPINE_EXPECT(!state->attrs.count("num_outputs"), "Split cannot combine sections and num_outputs");
        const auto sections = state->attrs.at("split").dyn_cast<::pir::ArrayAttribute>();
        SPINE_EXPECT(sections && sections.size() == node.OutputCount(), "Split section/result counts differ");
        for (auto value : sections.AsVector()) {
            const auto integer = value.dyn_cast<::pir::Int64Attribute>();
            SPINE_EXPECT(integer && integer.data() >= 0, "Split sections must be nonnegative integers");
        }
    } else if (!section_input) {
        const auto count = static_cast<int64_t>(node.OutputCount());
        if (state->attrs.count("num_outputs")) {
            const auto declared = state->attrs.at("num_outputs").dyn_cast<::pir::Int64Attribute>();
            SPINE_EXPECT(declared && declared.data() == count, "Split num_outputs does not match result count");
        } else {
            // The implicit legacy split requires equal parts. num_outputs
            // is reserved for ONNX's ceil-sized parts and smaller last part.
            state->attrs["num"] = ::pir::Int64Attribute::get(state->ctx, count);
        }
        state->operands.resize(1);
    }
}

void PrepareSlice(NodeImportContext * state) {
    SPINE_EXPECT(!state->operands.empty() && state->operands[0], "Slice requires data");
    std::vector<int64_t> starts, ends, axes, steps;
    if (!onnxruntime::spacemit::ResolveShapeDerivedSlice(state->node, state->graph, &starts, &ends, &axes, &steps)) {
        const auto read = [&](size_t index, const char * name) {
            ::pir::ArrayAttribute array;
            if (index < state->operands.size() && state->operands[index]) {
                array = ReadIntegerParameter(state->operands[index], state->imported->tensor_data, state->ctx);
            } else if (state->attrs.count(name)) {
                array = state->attrs.at(name).dyn_cast<::pir::ArrayAttribute>();
            }
            std::vector<int64_t> values;
            if (array) {
                for (auto value : array.AsVector()) {
                    const auto integer = value.dyn_cast<::pir::Int64Attribute>();
                    SPINE_EXPECT(integer, "Slice parameters must be integer vectors");
                    values.push_back(integer.data());
                }
            }
            return values;
        };
        starts = read(1, "starts");
        ends   = read(2, "ends");
        axes   = read(3, "axes");
        steps  = read(4, "steps");
    }
    if (axes.empty())
        for (size_t i = 0; i < starts.size(); ++i) axes.push_back(i);
    if (steps.empty()) steps.assign(starts.size(), 1);
    SPINE_EXPECT(starts.size() == ends.size() && axes.size() == starts.size() && steps.size() == starts.size(),
                 "Slice parameter length mismatch");
    const auto                  shape  = state->node.Input(0).Dim();
    auto                        output = shape;
    std::unordered_set<int64_t> seen;
    for (size_t i = 0; i < axes.size(); ++i) {
        auto & axis = axes[i];
        if (axis < 0) axis += shape.size();
        SPINE_EXPECT(axis >= 0 && axis < static_cast<int64_t>(shape.size()) && seen.insert(axis).second &&
                         steps[i] != 0,
                     "Slice requires unique axes and nonzero steps");
        if (shape[axis] >= 0) {
            const auto range = ::common::NormalizeSliceRange(shape[axis], starts[i], ends[i], steps[i]);
            output[axis]     = range.size;
            // Retain the established canonical contract for TC views and
            // frontend fusion. Negative/dynamic ranges stay raw so their
            // lower-end sentinel or shape-relative bounds are not lost.
            if (steps[i] > 0) {
                starts[i] = range.start;
                ends[i]   = std::max(range.start, range.end);
            }
        } else {
            output[axis] = -1;
        }
    }
    const auto declared = state->node.Output(0).Dim();
    SPINE_EXPECT(output.size() == declared.size(), "Slice result rank mismatch");
    for (size_t d = 0; d < output.size(); ++d) {
        SPINE_EXPECT(output[d] < 0 || declared[d] < 0 || output[d] == declared[d],
                     "Slice output shape disagrees with parameters");
    }
    state->attrs["axes"]    = MakeInt64ArrayAttr(axes, state->ctx);
    state->attrs["starts"]  = MakeInt64ArrayAttr(starts, state->ctx);
    state->attrs["ends"]    = MakeInt64ArrayAttr(ends, state->ctx);
    state->attrs["strides"] = MakeInt64ArrayAttr(steps, state->ctx);
    state->attrs.erase("steps");
    state->operands.resize(1);
}

void PrepareRound(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveRound(state->node), "Unsupported Round schema or geometry at {}",
                 state->node.Name());
}

void PrepareSign(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveSign(state->node), "Unsupported Sign schema or geometry at {}",
                 state->node.Name());
}

void PrepareMish(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveMish(state->node), "Unsupported Mish schema or geometry at {}",
                 state->node.Name());
}

void PrepareShrink(NodeImportContext * state) {
    float bias  = 0.0f;
    float lambd = 0.5f;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveShrink(state->node, &bias, &lambd),
                 "Unsupported Shrink schema or geometry at {}", state->node.Name());
    state->attrs["bias"]  = ::pir::FloatAttribute::get(state->ctx, bias);
    state->attrs["lambd"] = ::pir::FloatAttribute::get(state->ctx, lambd);
}

void PrepareThresholdedRelu(NodeImportContext * state) {
    float alpha = 1.0f;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveThresholdedRelu(state->node, &alpha),
                 "Unsupported ThresholdedRelu schema or geometry at {}", state->node.Name());
    state->attrs["alpha"] = ::pir::FloatAttribute::get(state->ctx, alpha);
}

void PrepareExpm1(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveExpm1(state->node), "Unsupported Expm1 schema or geometry at {}",
                 state->node.Name());
}

void PrepareLog1p(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveLog1p(state->node), "Unsupported Log1p schema or geometry at {}",
                 state->node.Name());
}

void PrepareMod(NodeImportContext * state) {
    int64_t fmod = 0;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveMod(state->node, &fmod),
                 "SpineGraphImporter: unsupported Mod schema or geometry at {}", state->node.Name());
    state->attrs["fmod"] = ::pir::Int64Attribute::get(state->ctx, fmod);
}

void PrepareNaryElementwise(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveNaryElementwise(state->node),
                 "Unsupported {} schema or geometry at {}", state->node.OpType(), state->node.Name());
}

void PrepareGlu(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveGlu(state->node), "Unsupported {} schema or geometry at {}",
                 state->node.OpType(), state->node.Name());
    // pd_op.swiglu has no alpha attribute. ResolveGlu has already checked the unit value.
    state->attrs.erase("alpha");
}

void PrepareWhere(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveWhere(state->node), "Unsupported Where schema or geometry at {}",
                 state->node.Name());
}

void PrepareCompare(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveCompare(state->node), "Unsupported compare schema or geometry at {}",
                 state->node.Name());
}

void PrepareLogical(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveLogical(state->node), "Unsupported logical schema or geometry at {}",
                 state->node.Name());
}

void PrepareBitwise(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::ResolveBitwise(state->node), "Unsupported bitwise schema or geometry at {}",
                 state->node.Name());
}

void PrepareGridSample(NodeImportContext * state) {
    onnxruntime::spacemit::GridSampleConfig config;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveGridSample(state->node, &config),
                 "Unsupported GridSample schema or geometry");
    state->attrs["mode"]          = ::pir::StrAttribute::get(state->ctx, config.mode);
    state->attrs["padding_mode"]  = ::pir::StrAttribute::get(state->ctx, "zeros");
    state->attrs["align_corners"] = ::pir::BoolAttribute::get(state->ctx, config.align_corners);
    state->attrs["data_format"]   = ::pir::StrAttribute::get(state->ctx, config.channels_last ? "NHWC" : "NCHW");
}

void PrepareDepthToSpace(NodeImportContext * state) {
    onnxruntime::spacemit::DepthToSpaceConfig config;
    if (!onnxruntime::spacemit::ResolveDepthToSpace(state->node, &config)) {
        throw std::invalid_argument(
            "DepthToSpace requires static rank-four geometry, supported dtype and DCR/CRD mode");
    }
    state->attrs["blocksize"]   = ::pir::Int64Attribute::get(state->ctx, config.blocksize);
    state->attrs["mode"]        = ::pir::StrAttribute::get(state->ctx, config.mode);
    state->attrs["data_format"] = ::pir::StrAttribute::get(state->ctx, config.data_format);
    state->attrs["out_shape"]   = MakeInt64ArrayAttr(state->node.Output(0).Dim(), state->ctx);
}

void PrepareResize(NodeImportContext * state) {
    const auto & node = state->node;
    const auto   in = node.Input(0).Dim(), out = node.Output(0).Dim();
    const auto   rank = in.size();
    SPINE_EXPECT(rank >= 3 && rank <= 5 && out.size() == rank && state->operands.size() >= 3 &&
                     state->operands.size() <= 4 && state->operands[0],
                 "Resize requires rank 3/4/5 and three or four inputs");
    const auto is_empty_optional = [&](size_t index) {
        return index >= state->operands.size() || !state->operands[index] ||
               (state->imported->tensor_data.IsInitializer(state->operands[index]) &&
                node.Input(index).Dim() == ::spacemit::core::SpineDims{ 0 });
    };
    const bool has_scales = !is_empty_optional(2);
    const bool has_sizes  = !is_empty_optional(3);
    SPINE_EXPECT(has_scales != has_sizes, "Resize requires exactly one of constant scales or sizes");
    std::vector<::pir::Attribute> shape;
    if (has_scales) {
        SPINE_EXPECT(node.Input(2).Type() == ::spacemit::core::dtype::kFloat32 &&
                         state->imported->tensor_data.IsInitializer(state->operands[2]),
                     "Resize requires a constant channels-last scales input");
        const auto scales = state->imported->tensor_data.Read(state->operands[2]);
        SPINE_EXPECT(scales.size() == rank && scales.front() == 1 && scales.back() == 1,
                     "Resize supports spatial-only channels-last scales");
        for (size_t i = 0; i < rank; ++i) {
            // Keep explicit ONNX scales equal to the ratio-based kernel map.
            SPINE_EXPECT(in[i] > 0 && std::isfinite(scales[i]) && scales[i] >= 1 &&
                             scales[i] == std::floor(scales[i]) && double(in[i]) * scales[i] == double(out[i]),
                         "Resize requires integral upsampling scales matching its output shape");
            shape.push_back(::pir::Int64Attribute::get(state->ctx, out[i]));
        }
    } else {
        SPINE_EXPECT(node.Input(3).Type() == ::spacemit::core::dtype::kInt64 &&
                         state->imported->tensor_data.IsInitializer(state->operands[3]),
                     "Resize requires a constant channels-last sizes input");
        std::vector<int64_t> sizes;
        SPINE_EXPECT(state->imported->tensor_data.ReadInt64(state->operands[3], &sizes) && sizes.size() == rank &&
                         sizes.front() == in.front() && sizes.back() == in.back(),
                     "Resize supports spatial-only channels-last sizes");
        for (size_t i = 0; i < rank; ++i) {
            SPINE_EXPECT(in[i] > 0 && sizes[i] == out[i] && sizes[i] >= in[i] && sizes[i] % in[i] == 0,
                         "Resize requires integral upsampling sizes matching its output shape");
            shape.push_back(::pir::Int64Attribute::get(state->ctx, out[i]));
        }
    }
    state->attrs["out_shape"] = ::pir::ArrayAttribute::get(state->ctx, shape);
    const char * formats[]    = { "NWC", "NHWC", "NDHWC" };
    for (const auto & [key, value] : std::vector<std::pair<std::string, std::string>>{
             { "data_format", formats[rank - 3] },
             { "mode", "nearest" },
             { "coordinate_transformation_mode", "half_pixel" },
             { "nearest_mode", "round_prefer_floor" } }) {
        if (!state->attrs.count(key)) state->attrs[key] = ::pir::StrAttribute::get(state->ctx, value);
    }
    // Geometry is immutable IR metadata, not a runtime scale/ROI buffer.
    state->operands.resize(1);
}

void PrepareMatMulInteger(NodeImportContext * state) {
    const auto & node = state->node;
    SPINE_EXPECT((node.OpDomain().empty() || node.OpDomain() == ::spacemit::framework::kOnnxDomainAlias) &&
                     (node.SinceVersion() <= 0 || node.SinceVersion() >= 10) && node.Attributes().empty() &&
                     state->operands.size() >= 2 && state->operands.size() <= 4 && state->operands[0] &&
                     state->operands[1] && node.OutputCount() == 1,
                 "SpineGraphImporter: invalid ONNX MatMulInteger signature");
    state->operands.resize(4);
}

void PrepareDynamicQuantizeMatMul(NodeImportContext * state) {
    auto & node = state->node;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveDynamicQuantizeMatMul(node),
                 "SpineGraphImporter: unsupported DynamicQuantizeMatMul schema at {}", node.Name());
    const auto                lhs        = state->operands[0];
    const char *              dynq_name  = "pd_op.dynamic_quantize_linear";
    const ::pir::AttributeMap dynq_attrs{
        { "dtype", paddle::dialect::DataTypeAttribute::get(state->ctx, phi::DataType::INT8) }
    };
    const auto dynq_types = paddle::dialect::InferMetaForOp(dynq_name, { lhs }, dynq_attrs);
    auto * dynq = ::pir::Operation::Create({ lhs }, dynq_attrs, dynq_types, state->ctx->GetRegisteredOpInfo(dynq_name));
    state->block->push_back(dynq);
    auto * lhs_dq = ::pir::Operation::Create(
        { dynq->result(0), dynq->result(1), dynq->result(2) },
        { { "quantize_type", ::pir::StrAttribute::get(state->ctx, "pertensor") } }, { lhs.type() },
        state->ctx->GetRegisteredOpInfo("pd_op.dequantize_linear"));
    state->block->push_back(lhs_dq);

    SpineTensor weight(node.Name() + "_dequant_b_output");
    weight.SetDim(node.Input(1).Dim());
    weight.SetType(::spacemit::core::dtype::kFloat32);
    SpineNode dequantize;
    dequantize.Name()   = node.Name() + "_dequant_b";
    dequantize.OpType() = "DequantizeLinear";
    dequantize.AddAttribute("axis", -1);
    dequantize.Inputs() = { node.Inputs()[1], node.Inputs()[2] };
    if (node.InputCount() > 3) {
        dequantize.Inputs().push_back(node.Inputs()[3]);
    }
    dequantize.Outputs().push_back(&weight);
    auto * rhs_dq   = ConvertNode(dequantize, state->graph, state->block, state->ctx, state->value_map, state->imported);
    const auto bias = state->operands.size() == 5 ? state->operands[4] : ::pir::Value{};
    state->operands = { lhs_dq->result(0), rhs_dq->result(0), bias };
}

void PrepareQdqAttributes(NodeImportContext * state) {
    SPINE_EXPECT(onnxruntime::spacemit::SupportsQdqAttributes(state->node),
                 "SpineGraphImporter: unsupported ONNX QDQ precision, output dtype or blocked encoding");
    // ORT materializes schema defaults. Consume ONNX-only attributes before
    // PIR interprets its unrelated string-valued computation precision.
    // The declared result type below carries output_dtype through InferMeta.
    const auto division = onnxruntime::spacemit::QuantizeDivisionDtype(state->node);
    if (division != ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED) {
        state->attrs["quantize_dtype"] = ::pir::StrAttribute::get(
            state->ctx, division == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 ? "float16" : "float32");
    }
    state->attrs.erase("precision");
    state->attrs.erase("output_dtype");
    state->attrs.erase("saturate");
}

// ---------------------------------------------------------------------------
// Stage 4b: Direct emission hooks (bypass Stage 5/6 when returning non-null)
// ---------------------------------------------------------------------------

::pir::Operation * EmitConstantOfShape(NodeImportContext * state) {
    onnxruntime::spacemit::ConstantOfShapeConfig config;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveConstantOfShape(state->node, state->graph, &config),
                 "SpineGraphImporter: ConstantOfShape requires constant INT64 shape and valid value at {}",
                 state->node.Name());
    const ::pir::Type elem_type = DTypeToPirType(config.dtype, state->ctx);
    const auto        phi_dtype = paddle::dialect::TransToPhiDataType(elem_type);
    ::pir::AttributeMap literal_attrs{
        { "shape", MakeInt64ArrayAttr(config.shape, state->ctx) },
        { "dtype", paddle::dialect::DataTypeAttribute::get(state->ctx, phi_dtype) },
        { "values", ::pir::ArrayAttribute::get(
                        state->ctx, { paddle::dialect::MakeAssignValueScalarAttribute(state->ctx, config.value) }) },
        { "place", paddle::dialect::PlaceAttribute::get(state->ctx, ::phi::CPUPlace()) },
    };
    const auto result_type = ::pir::DenseTensorType::get(state->ctx, elem_type, ::common::make_ddim(config.shape));
    auto *     op          = ::pir::Operation::Create({}, std::move(literal_attrs), { result_type }, state->op_info);
    state->block->push_back(op);
    return op;
}

::pir::Operation * EmitShape(NodeImportContext * state) {
    int64_t start = 0, end = 0;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveShape(state->node, &start, &end),
                 "SpineGraphImporter: unsupported Shape schema");
    const auto rank = static_cast<int64_t>(state->node.Input(0).Dim().size());
    state->attrs.erase("start");
    state->attrs.erase("end");
    const auto full_type =
        ::pir::DenseTensorType::get(state->ctx, ::pir::Int64Type::get(state->ctx), ::common::make_ddim({ rank }));
    auto * shape_op = ::pir::Operation::Create({ state->operands[0] }, state->attrs, { full_type }, state->op_info);
    state->block->push_back(shape_op);
    if (start == 0 && end == rank) {
        return shape_op;
    }
    const auto single = [&](int64_t v) { return MakeInt64ArrayAttr({ v }, state->ctx); };
    ::pir::AttributeMap slice_attrs{
        { "axes", single(0) },
        { "starts", single(start) },
        { "ends", single(end) },
        { "strides", single(1) },
    };
    auto * slice_op = ::pir::Operation::Create({ shape_op->result(0) }, slice_attrs,
                                               { ConvertTensorType(state->node.Output(0), state->ctx) },
                                               state->ctx->GetRegisteredOpInfo("pd_op.slice"));
    state->block->push_back(slice_op);
    return slice_op;
}

::pir::Operation * EmitGather(NodeImportContext * state) {
    int64_t axis;
    if (!onnxruntime::spacemit::ResolveGather(state->node, &axis, /*allow_dynamic=*/true)) {
        throw std::invalid_argument("Gather requires valid geometry and integer indices");
    }
    const auto index_shape = state->node.Input(1).Dim();
    CheckConstantIndices(state->imported->tensor_data, state->operands[1], state->node.Input(0).Dim().at(axis),
                         "Gather");
    ::pir::AttributeMap attrs{ { "axis", ::pir::Int64Attribute::get(state->ctx, axis) },
                               { "index_is_scalar", ::pir::BoolAttribute::get(state->ctx, index_shape.empty()) } };
    const auto          output_type = ConvertTensorType(state->node.Output(0), state->ctx);
    auto *              result      = ::pir::Operation::Create({ state->operands[0], state->operands[1] }, attrs,
                                                               { output_type }, state->op_info);
    state->block->push_back(result);
    return result;
}

::pir::Operation * EmitGatherElements(NodeImportContext * state) {
    int64_t axis;
    if (!onnxruntime::spacemit::ResolveGatherElements(state->node, &axis, /*allow_dynamic=*/true)) {
        throw std::invalid_argument("GatherElements requires valid geometry and integer indices");
    }
    CheckConstantIndices(state->imported->tensor_data, state->operands[1], state->node.Input(0).Dim().at(axis),
                         "GatherElements");
    ::pir::AttributeMap attrs{ { "axis", ::pir::Int64Attribute::get(state->ctx, axis) } };
    const auto          output_type = ConvertTensorType(state->node.Output(0), state->ctx);
    auto *              result      = ::pir::Operation::Create({ state->operands[0], state->operands[1] }, attrs,
                                                               { output_type }, state->op_info);
    state->block->push_back(result);
    return result;
}

::pir::Operation * EmitDeformConv(NodeImportContext * state) {
    ::common::DeformConvGeometry geometry;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveDeformConv(state->node, state->graph, &geometry),
                 "Unsupported DeformConv schema or geometry");
    // ORT leaves DeformConv in its source layout. Convert both feature
    // inputs locally so other consumers still see the original tensors.
    const auto to_nhwc = [&](::pir::Value value) {
        return EmitInferredOp("pd_op.transpose", { value },
                              { { "perm", MakeInt64ArrayAttr({ 0, 2, 3, 1 }, state->ctx) } }, state->block, state->ctx)
            ->result(0);
    };
    const int64_t channels = state->node.Input(1).Dim()[0];
    const auto    bias     = state->operands.size() > 3 && state->operands[3]
                                 ? CastValueTo(state->operands[3], ::pir::Float32Type::get(state->ctx), state->block,
                                               state->ctx)
                                 : state->imported->tensor_data.RegisterF32(state->block, { channels },
                                                                            std::vector<float>(channels, 0.f));
    auto *        conv     = EmitInferredOp(
        "pd_op.deform_conv2d", { to_nhwc(state->operands[0]), state->operands[1], to_nhwc(state->operands[2]), bias },
        { { "kernel_size", MakeInt64ArrayAttr(geometry.kernel, state->ctx) },
          { "strides", MakeInt64ArrayAttr(geometry.strides, state->ctx) },
          { "paddings", MakeInt64ArrayAttr(geometry.pads, state->ctx) },
          { "dilations", MakeInt64ArrayAttr(geometry.dilations, state->ctx) },
          { "data_format", ::pir::StrAttribute::get(state->ctx, "NHWC") } },
        state->block, state->ctx);
    ::pir::SetSource(*conv, state->node);
    return EmitInferredOp("pd_op.transpose", { conv->result(0) },
                          { { "perm", MakeInt64ArrayAttr({ 0, 3, 1, 2 }, state->ctx) } }, state->block, state->ctx);
}

::pir::Operation * EmitYoloDecode(NodeImportContext * state) {
    if (!onnxruntime::spacemit::IsYoloDecodeSource(state->node)) {
        return nullptr;
    }
    SPINE_EXPECT(onnxruntime::spacemit::ResolveYoloDecode(state->node),
                 "SpineGraphImporter: unsupported YoloDecode schema at {}", state->node.Name());
    const auto dtype = state->operands[0].type().cast<::pir::DenseTensorType>().dtype();
    for (size_t i = 1; i < state->operands.size(); ++i) {
        state->operands[i] = CastValueTo(state->operands[i], dtype, state->block, state->ctx);
    }
    const auto bins    = state->attrs.at("reg_max").dyn_cast<::pir::Int64Attribute>().data();
    state->operands[1] = EmitInferredOp("pd_op.reshape", { state->operands[1] },
                                        { { "shape", MakeInt64ArrayAttr({ 1, bins, 1, 1 }, state->ctx) } },
                                        state->block, state->ctx)
                             ->result(0);
    auto &     constants = state->imported->tensor_data;
    const auto divisor   = dtype.isa<::pir::Float16Type>()
                               ? constants.RegisterF16(state->block, { 1 }, { phi::dtype::float16(2.f) })
                               : constants.RegisterF32(state->block, { 1 }, { 2.f });
    state->operands.insert(state->operands.begin() + 4, divisor);
    return EmitInferredOp("pd_op.yolo_decode", state->operands,
                          { { "classnum", state->attrs.at("num_class") },
                            { "gridnum", ::pir::Int64Attribute::get(state->ctx, 4) },
                            { "data_format", ::pir::StrAttribute::get(state->ctx, "NCW") },
                            { "out_format", ::pir::StrAttribute::get(state->ctx, "NCW") } },
                          state->block, state->ctx);
}

// LSTM lowers to independent ops: the input projection X*W is an ordinary
// matmul (so weight preparation reuses the matmul pipeline) and only the
// recurrence is the LSTM-specific op.
::pir::Operation * EmitLstmImpl(NodeImportContext * state, bool dynamic_quantized) {
    const auto & node = state->node;
    SPINE_EXPECT(onnxruntime::spacemit::ResolveDefaultLstm(node, state->graph),
                 "SpineGraphImporter: unsupported LSTM schema at {}", node.Name());
    auto *     ctx               = state->ctx;
    auto *     block             = state->block;
    const auto squeeze_direction = [&](::pir::Value value) {
        return EmitInferredOp("pd_op.squeeze", { value }, { { "axis", MakeInt64ArrayAttr({ 0 }, ctx) } }, block, ctx)
            ->result(0);
    };
    const auto rank_of = [](::pir::Value value) {
        return value.type().dyn_cast<::pir::DenseTensorType>().dims().size();
    };
    // The importer declares the input-projection weight and its encoding
    // without the unit direction axis (see DirectionFreeLstmWeights); any
    // operand that still carries it loses it here.
    const auto without_direction = [&](::pir::Value value, size_t onnx_rank) {
        return static_cast<size_t>(rank_of(value)) == onnx_rank ? squeeze_direction(value) : value;
    };
    // Dequantizes an encoded weight with the encoding the ONNX schema carries.
    // The result has the weight's own rank: a weight declared without the
    // direction axis stays a matrix, so matmul can fuse the dequantization.
    const auto dequantize_weight = [&](size_t slot, size_t scale_slot,
                                       phi::DataType out_dtype = phi::DataType::FLOAT32) {
        const bool per_gate = node.Input(scale_slot).Dim().size() == 2;
        const auto scale    = per_gate ? without_direction(state->operands[scale_slot], 2) : state->operands[scale_slot];
        const auto zero =
            per_gate ? without_direction(state->operands[scale_slot + 1], 2) : state->operands[scale_slot + 1];
        const auto          weight = state->operands[slot];
        ::pir::AttributeMap dequantize{
            { "quantize_type", ::pir::StrAttribute::get(ctx, per_gate ? "perchannel" : "pertensor") },
            { "dtype", paddle::dialect::DataTypeAttribute::get(ctx, out_dtype) },
        };
        // Gates run along the last axis of both [K,4H] and [1,K,4H].
        if (per_gate) dequantize["axis"] = ::pir::Int64Attribute::get(ctx, rank_of(weight) - 1);
        return EmitInferredOp("pd_op.dequantize_linear", { weight, scale, zero }, dequantize, block, ctx)->result(0);
    };
    const auto optional = [&](size_t slot) {
        return slot < state->operands.size() ? state->operands[slot] : ::pir::Value{};
    };

    // Input projection. The ONNX layouts are W [1,4H,K] and, when encoded, [1,K,4H];
    // matmul transB absorbs the former, so no transpose op is needed here.
    ::pir::Value activation = state->operands[0];
    if (dynamic_quantized) {
        // Same activation encoding as DynamicQuantizeMatMul. INT8 is the
        // UINT8 encoding of ONNX with the zero point shifted by 128 and the
        // same scale, so every dequantized value is identical, and an INT8
        // weight lets QDQ fusion run the projection as an integer matmul.
        const auto quantize = EmitInferredOp(
            "pd_op.dynamic_quantize_linear", { activation },
            { { "dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::INT8) } }, block, ctx);
        activation = EmitInferredOp(
                         "pd_op.dequantize_linear",
                         { quantize->result(0), quantize->result(1), quantize->result(2) },
                         { { "quantize_type", ::pir::StrAttribute::get(ctx, "pertensor") },
                           { "dtype", paddle::dialect::DataTypeAttribute::get(ctx, phi::DataType::FLOAT32) } },
                         block, ctx)
                         ->result(0);
    }
    const ::pir::Value input_weight =
        without_direction(dynamic_quantized ? dequantize_weight(1, 8) : state->operands[1], 3);
    std::vector<::pir::Value> projection_operands{ activation, input_weight };
    ::pir::AttributeMap       projection_attrs{
        { "transA", ::pir::BoolAttribute::get(ctx, false) },
        { "transB", ::pir::BoolAttribute::get(ctx, !dynamic_quantized) },
    };
    paddle::dialect::NormalizeQuantizationOperands("pd_op.matmul", &projection_operands, &projection_attrs, ctx);
    const ::pir::Value projection =
        EmitInferredOp("pd_op.matmul", projection_operands, projection_attrs, block, ctx)->result(0);

    // Recurrent weight: canonical row-major FP32 or FP16 [4H,H].
    // FP16 LSTM keeps its native FP16 R; DynamicQuantizeLSTM decodes 8-bit R
    // to FP16 when every encoded value fits in normal FP16 range, cutting R
    // bandwidth in half and enabling the IME2 FP16 MV kernel.
    const auto r_dtype = dynamic_quantized && onnxruntime::spacemit::CanDecodeLstmRecurrentWeightAsFp16(node, state->graph)
                             ? phi::DataType::FLOAT16
                             : phi::DataType::FLOAT32;
    ::pir::Value recurrent_weight =
        squeeze_direction(dynamic_quantized ? dequantize_weight(2, 10, r_dtype) : state->operands[2]);
    if (dynamic_quantized) {
        recurrent_weight = EmitInferredOp("pd_op.transpose", { recurrent_weight },
                                          { { "perm", MakeInt64ArrayAttr({ 1, 0 }, ctx) } }, block, ctx)
                               ->result(0);
    }
    return EmitInferredOp(
        "pd_op.lstm_recurrence",
        { projection, recurrent_weight, CastValueTo(optional(3), ::pir::Float32Type::get(ctx), block, ctx), optional(5),
          optional(6) },
        {}, block, ctx);
}

::pir::Operation * EmitLstm(NodeImportContext * state) { return EmitLstmImpl(state, /*dynamic_quantized=*/false); }

::pir::Operation * EmitDynamicQuantizeLstm(NodeImportContext * state) {
    return EmitLstmImpl(state, /*dynamic_quantized=*/true);
}

// ---------------------------------------------------------------------------
// Stage 5: Result type construction
// ---------------------------------------------------------------------------

std::vector<::pir::Type> BuildResultTypes(const NodeImportContext & state, ResultTypePolicy policy) {
    switch (policy) {
        case ResultTypePolicy::kExtendedNorm:
            {
                std::vector<::pir::Type> input_types;
                input_types.reserve(state.operands.size());
                for (auto input : state.operands) input_types.push_back(input ? input.type() : ::pir::Type{});
                return paddle::dialect::InferExtendedNormalization(state.pd_op_name, input_types, state.attrs);
            }
        case ResultTypePolicy::kFirstOperand:
            return { state.operands[0].type() };
        case ResultTypePolicy::kDeclared:
            {
                std::vector<::pir::Type> result_types;
                result_types.reserve(state.node.OutputCount());
                for (size_t i = 0; i < state.node.OutputCount(); ++i) {
                    const SpineTensor * out_tensor = state.node.OutputPtr(i);
                    if (out_tensor == nullptr || out_tensor->Name().empty()) {
                        result_types.push_back(::pir::UndefinedType::get(state.ctx));
                    } else {
                        result_types.push_back(ConvertTensorType(*out_tensor, state.ctx));
                    }
                }
                return result_types;
            }
    }
    SPINE_THROW_LOGIC_ERROR("SpineGraphImporter: unhandled ResultTypePolicy");
}

// ---------------------------------------------------------------------------
// Stage 6: Post-result finalization hooks (return non-null to override emit)
// ---------------------------------------------------------------------------

::pir::Operation * FinalizeQdqImpl(NodeImportContext * state, bool is_dequantize) {
    auto * ctx = state->ctx;
    // ONNX result precision is independent from the scale storage precision.
    // Preserve it explicitly before InferMeta applies scale-derived defaults.
    if (is_dequantize && !state->result_types.empty()) {
        const auto type  = state->result_types[0].dyn_cast<::pir::DenseTensorType>();
        const auto scale = state->operands.size() > 1 && state->operands[1]
                               ? state->operands[1].type().dyn_cast<::pir::DenseTensorType>()
                               : ::pir::DenseTensorType{};
        if (type && (!scale || type.dtype() != scale.dtype() || state->attrs.count("dtype"))) {
            state->attrs["dtype"] =
                paddle::dialect::DataTypeAttribute::get(ctx, paddle::dialect::TransToPhiDataType(type.dtype()));
        }
    }

    const auto block_size = state->attrs.find("block_size");
    if (block_size != state->attrs.end() &&
        (!block_size->second.isa<::pir::Int64Attribute>() ||
         block_size->second.dyn_cast<::pir::Int64Attribute>().data() != 0)) {
        throw std::invalid_argument("SpineGraphImporter: blocked QDQ is not supported");
    }
    if (is_dequantize && (state->operands.size() == 2 || (state->operands.size() == 3 && !state->operands[2])) &&
        state->operands[0] && state->operands[1]) {
        const auto integer = state->operands[0].type().dyn_cast<::pir::DenseTensorType>().dtype();
        const auto scale   = state->operands[1].type().dyn_cast<::pir::DenseTensorType>();
        const auto dims    = ::common::vectorize(scale.dims());
        if ((!integer.isa<::pir::Int8Type>() && !integer.isa<::pir::UInt8Type>() &&
             !integer.isa<::pir::Int16Type>() && !integer.isa<::pir::Int32Type>()) ||
            dims.size() > 1 || (!dims.empty() && dims[0] <= 0)) {
            throw std::invalid_argument(
                "SpineGraphImporter: implicit DQ zero point requires i8/u8/i16/i32 and scalar/vector scale");
        }
        // Keep PIR's explicit three-operand contract. Append an owned
        // initializer, just like region-local folded bias constants; never
        // promote a parent runtime buffer based on its current contents.
        const size_t count = dims.empty() ? 1 : static_cast<size_t>(dims[0]);
        const size_t width = integer.isa<::pir::Int32Type>()   ? sizeof(int32_t)
                             : integer.isa<::pir::Int16Type>() ? sizeof(int16_t)
                                                               : sizeof(int8_t);
        if (count > std::numeric_limits<size_t>::max() / width) {
            throw std::invalid_argument("SpineGraphImporter: implicit DQ zero point size overflows");
        }
        auto zero = state->imported->tensor_data.RegisterConstant(
            *state->block, ::pir::DenseTensorType::get(ctx, integer, scale.dims()),
            std::vector<uint8_t>(count * width, 0));
        state->operands.resize(3);
        state->operands[2] = zero;
    }
    if (state->operands.size() != 3 || !state->operands[0] || !state->operands[1] || !state->operands[2]) {
        throw std::invalid_argument("SpineGraphImporter: static QDQ requires three explicit operands");
    }
    const auto data_type  = state->operands[0].type().dyn_cast<::pir::DenseTensorType>();
    const auto scale_type = state->operands[1].type().dyn_cast<::pir::DenseTensorType>();
    const auto zp_type    = state->operands[2].type().dyn_cast<::pir::DenseTensorType>();
    const auto scale_dims = ::common::vectorize(scale_type.dims());
    if (scale_dims != ::common::vectorize(zp_type.dims()) || scale_dims.size() > 1 ||
        (!scale_dims.empty() && scale_dims[0] <= 0)) {
        throw std::invalid_argument("SpineGraphImporter: QDQ parameters must be matching scalar or vector tensors");
    }
    const auto quantize_type =
        paddle::dialect::QuantizationType(state->attrs, scale_dims.empty() || scale_dims[0] == 1);
    state->attrs["quantize_type"] = ::pir::StrAttribute::get(ctx, quantize_type);
    if (quantize_type == "perblock") {
        throw std::invalid_argument("SpineGraphImporter: blocked QDQ is not supported");
    }
    if (quantize_type == "perchannel") {
        int64_t    axis = paddle::dialect::QuantizationAxis(state->attrs);
        const auto dims = ::common::vectorize(data_type.dims());
        if (axis < 0) {
            axis += static_cast<int64_t>(dims.size());
        }
        if (scale_dims.size() != 1 || axis < 0 || axis >= static_cast<int64_t>(dims.size()) ||
            (dims[axis] >= 0 && dims[axis] != scale_dims[0])) {
            throw std::invalid_argument("SpineGraphImporter: QDQ axis does not match the parameter vector for " +
                                        state->node.Name());
        }
        state->attrs["axis"] = ::pir::Int64Attribute::get(ctx, axis);
    } else {
        if (!scale_dims.empty() && scale_dims[0] != 1) {
            throw std::invalid_argument("SpineGraphImporter: per-tensor QDQ requires scalar parameters; "
                                        "per-channel QDQ requires an explicit axis for " +
                                        state->node.Name());
        }
        state->attrs.erase("axis");
        state->attrs.erase("quant_axis");
    }
    return nullptr;
}

::pir::Operation * FinalizeQuantizeLinear(NodeImportContext * state) {
    return FinalizeQdqImpl(state, /*is_dequantize=*/false);
}

::pir::Operation * FinalizeDequantizeLinear(NodeImportContext * state) {
    return FinalizeQdqImpl(state, /*is_dequantize=*/true);
}

::pir::Operation * FinalizeSoftmax(NodeImportContext * state) {
    if (state->node.SinceVersion() <= 0 || state->node.SinceVersion() >= 13) {
        return nullptr;
    }
    // Old ONNX schemas reduce the complete suffix. When axis is already the
    // last dimension, single-axis semantics match directly without wrapping
    // in redundant identity views (which would otherwise block downstream
    // Attention fusion before identity cleanup runs).
    const auto source       = state->operands[0];
    const auto source_type  = source.type().dyn_cast<::pir::DenseTensorType>();
    const auto source_shape = ::common::vectorize(source_type.dims());
    const auto axis         = state->attrs.at("axis").dyn_cast<::pir::Int32Attribute>().data();
    if (axis + 1 >= static_cast<int64_t>(source_shape.size())) {
        return nullptr;
    }
    auto *     ctx    = state->ctx;
    auto *     block  = state->block;
    const auto append = [&](const char * name, const std::vector<::pir::Value> & inputs,
                            const ::pir::AttributeMap & attributes) {
        const auto types = paddle::dialect::InferMetaForOp(name, inputs, attributes);
        SPINE_EXPECT(types.size() == 1, "Softmax canonicalization requires one inferred result");
        auto * op = ::pir::Operation::Create(inputs, attributes, types, ctx->GetRegisteredOpInfo(name));
        block->push_back(op);
        return op;
    };
    std::vector<int64_t> collapsed(axis, 0);
    collapsed.push_back(-1);
    auto * reshape = append("pd_op.reshape", { source }, { { "shape", MakeInt64ArrayAttr(collapsed, ctx) } });
    auto * softmax = append(state->pd_op_name.c_str(), { reshape->result(0) },
                            { { "axis", ::pir::Int32Attribute::get(ctx, -1) } });
    if (std::all_of(source_shape.begin(), source_shape.end(), [](int64_t dim) { return dim >= 0; })) {
        return append("pd_op.reshape", { softmax->result(0) },
                      { { "shape", MakeInt64ArrayAttr(source_shape, ctx) },
                        { "allowzero", ::pir::Int64Attribute::get(ctx, 1) } });
    }
    auto * shape = append("pd_op.shape64", { source }, {});
    return append("pd_op.reshape", { softmax->result(0), shape->result(0) },
                  { { "allowzero", ::pir::Int64Attribute::get(ctx, 1) } });
}

::pir::Operation * FinalizeFlatten(NodeImportContext * state) {
    // ONNX Flatten forms two products around axis; Paddle Flatten collapses
    // an inclusive axis range. Express the two products with real Paddle
    // operations so symbolic extents retain their correct dependencies.
    if (state->operands.size() != 1 || !state->operands[0] || state->result_types.size() != 1)
        SPINE_THROW_INVALID_ARGUMENT("SpineGraphImporter: Flatten requires one input and output");
    int64_t axis = 0, rank = 0;
    if (!onnxruntime::spacemit::ResolveFlatten(state->node, &axis, &rank))
        SPINE_THROW_INVALID_ARGUMENT(
            "SpineGraphImporter: Flatten requires known input rank and axis in [-rank, rank]");
    ::pir::Value       current = state->operands[0];
    ::pir::Operation * last    = nullptr;
    const auto         append  = [&](const char * name, ::pir::AttributeMap attributes) {
        last    = EmitInferredOp(name, { current }, attributes, state->block, state->ctx);
        current = last->result(0);
    };
    const auto flatten = [&](int64_t first, int64_t final) {
        append("pd_op.flatten", { { "start_axis", ::pir::Int32Attribute::get(state->ctx, first) },
                                  { "stop_axis", ::pir::Int32Attribute::get(state->ctx, final) } });
    };
    const auto unsqueeze = [&](const std::vector<int64_t> & axes) {
        append("pd_op.unsqueeze", { { "axis", MakeInt64ArrayAttr(axes, state->ctx) } });
    };
    if (rank == 0) {
        unsqueeze({ 0, 1 });
    } else if (axis == 0 || axis == rank) {
        flatten(0, rank - 1);
        unsqueeze({ axis == 0 ? 0 : 1 });
    } else {
        flatten(axis, rank - 1);
        if (axis > 1) flatten(0, axis - 1);
    }
    return last;
}

// ---------------------------------------------------------------------------
// Unified source_op -> ImportOpRule staged dispatch registry
// ---------------------------------------------------------------------------

struct RuleSpec {
    ImportOpRule rule;

    explicit RuleSpec(const char * pd_op) { rule.pd_op = pd_op; }
    RuleSpec & Resolve(ResolveOpFn fn) { rule.resolve_op = fn; return *this; }
    RuleSpec & Attrs(ConvertAttrsFn fn) { rule.convert_attrs = fn; return *this; }
    RuleSpec & Operands(OperandPolicy policy) { rule.operand_policy = policy; return *this; }
    RuleSpec & Prepare(PrepareOpFn fn) { rule.prepare = fn; return *this; }
    RuleSpec & EmitDirect(EmitOpFn fn) { rule.emit_direct = fn; return *this; }
    RuleSpec & Results(ResultTypePolicy policy) { rule.result_policy = policy; return *this; }
    RuleSpec & Finalize(EmitOpFn fn) { rule.finalize = fn; return *this; }
};

std::unordered_map<std::string, ImportOpRule> MakeImportOpRules() {
    std::unordered_map<std::string, ImportOpRule> rules;
    rules.reserve(160);

    auto add = [&](const char * source_op, RuleSpec spec) {
        if (source_op == nullptr || source_op[0] == '\0' || spec.rule.pd_op.empty()) {
            SPINE_THROW_LOGIC_ERROR("SpineGraphImporter: import rule requires non-empty source and pd_op names");
        }
        const auto & r = spec.rule;
        if (r.operand_policy == OperandPolicy::kNone &&
            (r.emit_direct == nullptr || r.convert_attrs != nullptr || r.prepare != nullptr ||
             r.finalize != nullptr || r.result_policy != ResultTypePolicy::kDeclared)) {
            SPINE_THROW_LOGIC_ERROR("SpineGraphImporter: OperandPolicy::kNone rule '{}' must only set emit_direct",
                                    source_op);
        }
        if (r.emit_direct != nullptr &&
            (r.finalize != nullptr || r.result_policy != ResultTypePolicy::kDeclared)) {
            SPINE_THROW_LOGIC_ERROR("SpineGraphImporter: direct-emit rule '{}' cannot configure Stage 5/6 hooks",
                                    source_op);
        }
        const auto [it, inserted] = rules.emplace(source_op, std::move(spec.rule));
        if (!inserted) {
            SPINE_THROW_LOGIC_ERROR("SpineGraphImporter: duplicate import rule for '{}'", source_op);
        }
    };

    // Binary
    add("Add", RuleSpec("pd_op.add"));
    add("Sub", RuleSpec("pd_op.subtract"));
    add("Mul", RuleSpec("pd_op.multiply"));
    add("Div", RuleSpec("pd_op.divide"));
    add("Mod", RuleSpec("pd_op.mod").Prepare(PrepareMod));
    add("Pow", RuleSpec("pd_op.pow"));
    add("Sum", RuleSpec("pd_op.sum_n").Prepare(PrepareNaryElementwise));
    add("Mean", RuleSpec("pd_op.mean_n").Prepare(PrepareNaryElementwise));
    add("Max", RuleSpec("pd_op.max_n").Prepare(PrepareNaryElementwise));
    add("Min", RuleSpec("pd_op.min_n").Prepare(PrepareNaryElementwise));
    add("PRelu", RuleSpec("pd_op.prelu").Attrs(ValidatePReluAttributes));
    add("SwiGLU", RuleSpec("pd_op.swiglu").Prepare(PrepareGlu));
    add("GeGLU", RuleSpec("pd_op.geglu").Prepare(PrepareGlu));

    // Unary
    add("Relu", RuleSpec("pd_op.relu"));
    add("Sigmoid", RuleSpec("pd_op.sigmoid"));
    add("Tanh", RuleSpec("pd_op.tanh"));
    add("Exp", RuleSpec("pd_op.exp"));
    add("Expm1", RuleSpec("pd_op.expm1").Prepare(PrepareExpm1));
    add("Log", RuleSpec("pd_op.log"));
    add("Log1p", RuleSpec("pd_op.log1p").Prepare(PrepareLog1p));
    add("RSqrt", RuleSpec("pd_op.rsqrt"));
    add("Sqrt", RuleSpec("pd_op.sqrt"));
    add("Abs", RuleSpec("pd_op.abs"));
    add("Neg", RuleSpec("pd_op.neg"));
    add("Reciprocal", RuleSpec("pd_op.reciprocal"));
    add("Sin", RuleSpec("pd_op.sin"));
    add("Cos", RuleSpec("pd_op.cos"));
    add("Tan", RuleSpec("pd_op.tan"));
    add("Sinh", RuleSpec("pd_op.sinh"));
    add("Cosh", RuleSpec("pd_op.cosh"));
    add("Erf", RuleSpec("pd_op.erf"));
    add("Floor", RuleSpec("pd_op.floor"));
    add("Ceil", RuleSpec("pd_op.ceil"));
    add("Round", RuleSpec("pd_op.round").Prepare(PrepareRound));
    add("Sign", RuleSpec("pd_op.sign").Prepare(PrepareSign));
    add("Mish", RuleSpec("pd_op.mish").Prepare(PrepareMish));
    add("Shrink", RuleSpec("pd_op.shrink").Prepare(PrepareShrink));
    add("ThresholdedRelu", RuleSpec("pd_op.thresholded_relu").Prepare(PrepareThresholdedRelu));
    add("Clip", RuleSpec("pd_op.clip"));
    add("Gelu", RuleSpec("pd_op.gelu"));
    add("LeakyRelu", RuleSpec("pd_op.leaky_relu").Attrs(ConvertLeakyReluAttributes));
    add("Swish", RuleSpec("pd_op.swish").Attrs(ConvertSwishAttributes));
    add("HardSigmoid", RuleSpec("pd_op.hard_sigmoid").Attrs(ConvertHardSigmoidAttributes));
    add("HardSwish", RuleSpec("pd_op.hard_swish").Attrs(ConvertHardSwishAttributes));
    add("Elu", RuleSpec("pd_op.elu"));
    add("Celu", RuleSpec("pd_op.celu"));
    add("Selu", RuleSpec("pd_op.selu").Attrs(ConvertSeluAttributes));
    add("Softplus", RuleSpec("pd_op.softplus"));
    add("Softsign", RuleSpec("pd_op.softsign"));
    add("Softmax", RuleSpec("pd_op.softmax").Prepare(PrepareSoftmax).Finalize(FinalizeSoftmax));
    add("LogSoftmax", RuleSpec("pd_op.log_softmax").Prepare(PrepareSoftmax).Finalize(FinalizeSoftmax));
    add("IsNaN", RuleSpec("pd_op.is_nan"));

    // Reduce
    add("ReduceMean", RuleSpec("pd_op.mean").Prepare(PrepareReduction));
    add("ReduceL2", RuleSpec("pd_op.reduce_l2").Prepare(PrepareReduceL2));
    add("ReduceSum", RuleSpec("pd_op.sum").Prepare(PrepareReduction));
    add("ReduceMax", RuleSpec("pd_op.max").Prepare(PrepareReduction));
    add("ArgMax", RuleSpec("pd_op.argmax").Attrs(ConvertArgReductionAttributes));
    add("ArgMin", RuleSpec("pd_op.argmin").Attrs(ConvertArgReductionAttributes));

    // Compare
    add("Equal", RuleSpec("pd_op.equal").Prepare(PrepareCompare));
    add("Greater", RuleSpec("pd_op.greater_than").Prepare(PrepareCompare));
    add("GreaterOrEqual", RuleSpec("pd_op.greater_equal").Prepare(PrepareCompare));
    add("Less", RuleSpec("pd_op.less_than").Prepare(PrepareCompare));
    add("LessOrEqual", RuleSpec("pd_op.less_equal").Prepare(PrepareCompare));
    add("Where", RuleSpec("pd_op.where").Prepare(PrepareWhere));

    // Logical & Bitwise
    add("Not", RuleSpec("pd_op.logical_not").Prepare(PrepareLogical));
    add("And", RuleSpec("pd_op.logical_and").Prepare(PrepareLogical));
    add("Or", RuleSpec("pd_op.logical_or").Prepare(PrepareLogical));
    add("Xor", RuleSpec("pd_op.logical_xor").Prepare(PrepareLogical));
    add("BitwiseNot", RuleSpec("pd_op.bitwise_not").Prepare(PrepareBitwise));
    add("BitwiseAnd", RuleSpec("pd_op.bitwise_and").Prepare(PrepareBitwise));
    add("BitwiseOr", RuleSpec("pd_op.bitwise_or").Prepare(PrepareBitwise));
    add("BitwiseXor", RuleSpec("pd_op.bitwise_xor").Prepare(PrepareBitwise));
    add("BitShift", RuleSpec("pd_op.bitwise_left_shift").Resolve(ResolveBitShiftOp).Attrs(ConvertBitShiftAttributes));

    // Normalization
    add("LayerNormalization", RuleSpec("pd_op.layer_norm"));
    add("RMSNormalization",
        RuleSpec("pd_op.rms_norm").Attrs(ConvertRmsNormAttributes).Results(ResultTypePolicy::kExtendedNorm));
    add("SimplifiedLayerNormalization", RuleSpec("pd_op.simplified_layer_norm")
                                            .Attrs(ConvertSimplifiedLayerNormAttributes)
                                            .Results(ResultTypePolicy::kExtendedNorm));
    add("SkipSimplifiedLayerNormalization", RuleSpec("pd_op.skip_simplified_layer_norm")
                                                .Attrs(ConvertSkipSimplifiedLayerNormAttributes)
                                                .Results(ResultTypePolicy::kExtendedNorm));
    add("BatchNormalization",
        RuleSpec("pd_op.batch_norm").Attrs(ConvertBatchNormAttributes).Results(ResultTypePolicy::kFirstOperand));
    add("GroupNormalization",
        RuleSpec("pd_op.group_norm").Attrs(ConvertGroupNormAttributes).Results(ResultTypePolicy::kExtendedNorm));
    add("InstanceNormalization",
        RuleSpec("pd_op.instance_norm").Attrs(ConvertInstanceNormAttributes).Results(ResultTypePolicy::kExtendedNorm));

    // MatMul / Gemm / Conv
    add("MatMul", RuleSpec("pd_op.matmul").Attrs(ConvertMatrixAttributes));
    add("Einsum", RuleSpec("pd_op.einsum"));
    add("MatMulInteger", RuleSpec("pd_op.matmul_integer").Prepare(PrepareMatMulInteger));
    add("LSTM", RuleSpec("pd_op.lstm_recurrence").EmitDirect(EmitLstm));
    add("DynamicQuantizeLSTM", RuleSpec("pd_op.lstm_recurrence").EmitDirect(EmitDynamicQuantizeLstm));
    add("DynamicQuantizeMatMul",
        RuleSpec("pd_op.matmul").Attrs(ConvertMatrixAttributes).Prepare(PrepareDynamicQuantizeMatMul));
    add("Gemm", RuleSpec("pd_op.matmul").Attrs(ConvertGemmAttributes));
    add("BatchGemm", RuleSpec("pd_op.matmul").Attrs(ConvertMatrixAttributes));
    add("Conv", RuleSpec("pd_op.conv2d").Resolve(ResolveConvOp).Attrs(ConvertConvAttributes));
    add("ConvTranspose",
        RuleSpec("pd_op.conv2d_transpose").Resolve(ResolveConvTransposeOp).Attrs(ConvertConvTransposeAttributes));

    // Pooling
    add("MaxPool", RuleSpec("pd_op.pool2d_max").Resolve(ResolveMaxPoolOp).Attrs(ConvertLocalMaxPoolAttributes));
    add("AveragePool",
        RuleSpec("pd_op.pool2d_avg").Resolve(ResolveAveragePoolOp).Attrs(ConvertLocalAveragePoolAttributes));
    add("GlobalMaxPool", RuleSpec("pd_op.poolnd_global_max").Attrs(ConvertGlobalPoolAttributes));
    add("GlobalAveragePool", RuleSpec("pd_op.poolnd_global_avg").Attrs(ConvertGlobalPoolAttributes));

    // Tensor
    add("Shape", RuleSpec("pd_op.shape64").EmitDirect(EmitShape));
    add("Cast", RuleSpec("pd_op.cast").Attrs(ConvertCastAttributes));
    add("Concat", RuleSpec("pd_op.concat"));
    add("Split", RuleSpec("pd_op.split").Prepare(PrepareSplit));
    add("Transpose", RuleSpec("pd_op.transpose"));
    add("Reshape", RuleSpec("pd_op.reshape").Operands(OperandPolicy::kDropSecondIfShape).Prepare(PrepareReshape));
    add("Flatten", RuleSpec("pd_op.flatten").Finalize(FinalizeFlatten));
    add("Unsqueeze", RuleSpec("pd_op.unsqueeze")
                         .Attrs(ConvertSqueezeUnsqueezeAttributes)
                         .Operands(OperandPolicy::kDropSecondIfAxis)
                         .Prepare(PrepareUnsqueeze));
    add("Squeeze", RuleSpec("pd_op.squeeze")
                       .Attrs(ConvertSqueezeUnsqueezeAttributes)
                       .Operands(OperandPolicy::kDropSecondIfAxis)
                       .Prepare(PrepareSqueeze));
    add("Identity", RuleSpec("pd_op.assign"));
    add("Gather", RuleSpec("pd_op.gather").EmitDirect(EmitGather));
    add("GatherElements", RuleSpec("pd_op.gather_elements").EmitDirect(EmitGatherElements));
    add("ConstantOfShape",
        RuleSpec("pd_op.assign_value").Operands(OperandPolicy::kNone).EmitDirect(EmitConstantOfShape));
    add("GatherND", RuleSpec("pd_op.gather_nd"));
    add("ScatterND", RuleSpec("pd_op.scatter_nd"));
    add("Slice", RuleSpec("pd_op.slice").Prepare(PrepareSlice));
    add("Pad", RuleSpec("pd_op.pad").Attrs(ConvertPadAttributes).Operands(OperandPolicy::kFirstOnly));
    add("Tile", RuleSpec("pd_op.tile").Attrs(ConvertTileAttributes).Operands(OperandPolicy::kFirstOnly));
    add("Expand", RuleSpec("pd_op.tile").Attrs(ConvertTileAttributes).Operands(OperandPolicy::kFirstOnly));
    add("GridSample", RuleSpec("pd_op.grid_sample").Prepare(PrepareGridSample));
    add("DeformConv", RuleSpec("pd_op.deform_conv2d").EmitDirect(EmitDeformConv));
    add("DepthToSpace", RuleSpec("pd_op.depth_to_space").Prepare(PrepareDepthToSpace));
    add("Resize", RuleSpec("pd_op.resize2d").Resolve(ResolveResizeOp).Prepare(PrepareResize));

    // Quantize / Dequantize
    add("QuantizeLinear",
        RuleSpec("pd_op.quantize_linear").Prepare(PrepareQdqAttributes).Finalize(FinalizeQuantizeLinear));
    add("DequantizeLinear",
        RuleSpec("pd_op.dequantize_linear").Prepare(PrepareQdqAttributes).Finalize(FinalizeDequantizeLinear));
    add("DynamicQuantizeLinear",
        RuleSpec("pd_op.dynamic_quantize_linear").Attrs(ConvertDynamicQuantizeLinearAttributes));

    // Custom
    add("RotaryEmbedding", RuleSpec("pd_op.rotary_embedding"));
    add("Attention", RuleSpec("pd_op.attention"));
    add("spacemit_functions.WindowPartition", RuleSpec("pd_op.window_partition"));
    add("spacemit_functions.WindowReverse", RuleSpec("pd_op.window_reverse"));
    add("spacemit_functions.YoloDecode", RuleSpec("pd_op.yolo_decode").EmitDirect(EmitYoloDecode));

    return rules;
}

const ImportOpRule * FindImportOpRule(const std::string & source_op) {
    static const auto kRules = MakeImportOpRules();
    const auto        it     = kRules.find(source_op);
    return it == kRules.end() ? nullptr : &it->second;
}

::pir::Operation * ConvertNode(SpineNode &                                           node,
                               const SpineGraph &                                    graph,
                               ::pir::Block *                                        block,
                               ::pir::IrContext *                                    ctx,
                               const std::unordered_map<std::string, ::pir::Value> & value_map,
                               SpineGraphImportResult *                              imported) {
    const std::string source_op = onnxruntime::spacemit::IsYoloDecodeSource(node)
                                      ? node.OpDomain() + "." + node.OpType()
                                      : node.OpType();
    const ImportOpRule * rule = FindImportOpRule(source_op);
    if (rule == nullptr) {
        throw std::invalid_argument("SpineGraphImporter: unsupported op type '" + source_op + "'");
    }

    NodeImportContext state{ node, graph, block, ctx, value_map, imported };

    // Stage 1: resolve target pd_op name and registered OpInfo.
    state.pd_op_name = rule->resolve_op ? rule->resolve_op(node) : rule->pd_op;
    state.op_info    = ctx->GetRegisteredOpInfo(state.pd_op_name);
    if (!state.op_info) {
        throw std::invalid_argument("SpineGraphImporter: pd_op '" + state.pd_op_name + "' is not registered");
    }

    // Stage 2: convert generic ONNX attributes and op-specific attribute normalization.
    if (rule->operand_policy != OperandPolicy::kNone) {
        state.attrs = ConvertAttributes(node, ctx);
        if (rule->convert_attrs != nullptr) {
            rule->convert_attrs(node, graph, ctx, &state.attrs);
        }
    }

    // Stage 3: collect tensor operands according to operand policy.
    state.operands = CollectOperands(state, rule->operand_policy);

    // Stage 4: pre-quantization preparation or direct emission.
    if (rule->prepare != nullptr) {
        rule->prepare(&state);
    }
    if (rule->emit_direct != nullptr) {
        if (auto * emitted = rule->emit_direct(&state)) {
            return emitted;
        }
    }

    // Stage 5: shared quantization slot normalization and result typing.
    paddle::dialect::NormalizeQuantizationOperands(state.pd_op_name, &state.operands, &state.attrs, ctx);
    state.result_types = BuildResultTypes(state, rule->result_policy);

    // Stage 6: post-result finalization or default single-op creation.
    if (rule->finalize != nullptr) {
        if (auto * emitted = rule->finalize(&state)) {
            return emitted;
        }
    }

    ::pir::Operation * op = ::pir::Operation::Create(state.operands, state.attrs, state.result_types, state.op_info);
    block->push_back(op);
    return op;
}

// DynamicQuantizeLSTM stores the input-projection weight W [1,K,4H] and its
// per-gate encoding [1,4H] with a unit direction axis. Declaring those
// initializers without it lets the projection's DequantizeLinear feed matmul
// directly, which is what QDQ fusion needs to run an INT8 W as an integer
// matmul; a squeeze between them would block it. The stored bytes are the same.
// An initializer qualifies only if every consumer reads it in one of those roles.
std::unordered_set<std::string> DirectionFreeLstmWeights(const SpineGraph & graph) {
    constexpr int kWeight = 1, kWeightScale = 8, kWeightZeroPoint = 9;
    std::unordered_set<std::string> candidates, others;
    for (auto index : graph.GetSpineNodesInTopologicalOrder()) {
        const auto * node = graph.GetSpineNode(index);
        if (node == nullptr) {
            continue;
        }
        const bool lstm = node->OpType() == "DynamicQuantizeLSTM" &&
                          onnxruntime::spacemit::ResolveDefaultLstm(*node, graph);
        for (size_t slot = 0; slot < node->InputCount(); ++slot) {
            const auto * input = node->InputPtr(static_cast<int>(slot));
            if (input == nullptr || input->Name().empty()) {
                continue;
            }
            const bool role = lstm && (slot == kWeight || slot == kWeightScale || slot == kWeightZeroPoint);
            const auto dims = input->Dim();
            (role && dims.size() >= 2 && dims.front() == 1 ? candidates : others).insert(input->Name());
        }
    }
    for (const auto & name : others) {
        candidates.erase(name);
    }
    return candidates;
}

::pir::DenseTensorType DropLeadingUnitAxis(::pir::DenseTensorType type, ::pir::IrContext * ctx) {
    auto dims = ::common::vectorize(type.dims());
    dims.erase(dims.begin());
    return ::pir::DenseTensorType::get(ctx, type.dtype(), ::common::make_ddim(dims));
}

bool IsSemanticOnnxDimParam(const std::string & param) {
    return !param.empty() && param != "?" && param != "*" && param != "None";
}

void SeedInputSymbolicShape(const SpineTensor &                            tensor,
                            ::pir::Value                                   arg,
                            ::pir::ShapeConstraintIRAnalysis &             shape_analysis,
                            std::unordered_map<std::string, std::string> & param_to_sym,
                            std::unordered_map<std::string, std::string> & sym_to_param) {
    const auto type = arg.type().dyn_cast<::pir::DenseTensorType>();
    if (!type || !tensor.HasKnownRank()) {
        return;
    }
    const auto *                 declared_shape = tensor.GetShape();
    const int                    rank           = type.dims().size();
    std::vector<symbol::DimExpr> sym_dims;
    sym_dims.reserve(static_cast<size_t>(rank));
    for (int i = 0; i < rank; ++i) {
        const int64_t dim = type.dims()[i];
        if (dim >= 0) {
            sym_dims.emplace_back(dim);
            continue;
        }
        std::string param;
        if (declared_shape != nullptr && declared_shape->dim_size() == rank &&
            declared_shape->dim(i).has_dim_param()) {
            param = declared_shape->dim(i).dim_param();
        }
        if (IsSemanticOnnxDimParam(param)) {
            auto [it, inserted] = param_to_sym.emplace(param, std::string{});
            if (inserted) {
                it->second               = shape_analysis.GetNextSymName();
                sym_to_param[it->second] = param;
            }
            sym_dims.emplace_back(it->second);
        } else {
            sym_dims.emplace_back(shape_analysis.GetNextSymName());
        }
    }
    shape_analysis.SetShapeOrDataForValue(arg, symbol::TensorShapeOrDataDimExprs(std::move(sym_dims)));
}

void SeedSmallIntInitializerData(const ::pir::TensorDataContext &   constants,
                                 ::pir::Value                       arg,
                                 ::pir::ShapeConstraintIRAnalysis & shape_analysis) {
    const auto           type = arg.type().dyn_cast<::pir::DenseTensorType>();
    std::vector<int64_t> values;
    if (!type || type.dims().size() > 1 || !constants.ReadInt64(arg, &values, ::common::shape_expr::kMaxElements))
        return;
    std::vector<symbol::DimExpr> shape;
    for (int i = 0; i < type.dims().size(); ++i) {
        if (type.dims()[i] < 0) return;
        shape.emplace_back(type.dims()[i]);
    }
    std::vector<symbol::DimExpr> data;
    data.reserve(values.size());
    for (int64_t v : values) {
        data.emplace_back(v);
    }
    shape_analysis.SetShapeOrDataForValue(arg, symbol::TensorShapeOrDataDimExprs(std::move(shape), std::move(data)));
}

SpineGraphImportResult ImportGraph(const SpineGraph &                          graph,
                                   const SpineGraphImporter::InitializerData * sidecar) {
    paddle::dialect::RegisterOperatorDialect();

    auto *         ctx     = ::pir::IrContext::Instance();
    auto           program = std::make_unique<::pir::Program>(ctx);
    ::pir::Block * block   = program->block();

    std::unordered_map<std::string, ::pir::Value> value_map;
    SpineGraphImportResult                        result;
    // Runtime defaults are inputs. Only the graph's immutable list becomes
    // initializer arguments, in its original (not map iteration) order.
    auto & shape_analysis = ::pir::ShapeAnalysisManager::Instance().Get(program.get());
    std::unordered_map<std::string, std::string> onnx_param_to_sym;
    std::unordered_map<std::string, std::string> sym_to_onnx_param;
    for (auto * tensor : graph.GetGraphInputs()) {
        if (tensor == nullptr || tensor->Name().empty() || graph.IsConstantInitializer(tensor->Name())) {
            continue;
        }
        auto arg = block->AddArg(ConvertTensorType(*tensor, ctx));
        result.inputs.push_back(arg);
        result.input_names.push_back(tensor->Name());
        value_map[tensor->Name()] = arg;
        SeedInputSymbolicShape(*tensor, arg, shape_analysis, onnx_param_to_sym, sym_to_onnx_param);
    }
    const auto direction_free = DirectionFreeLstmWeights(graph);
    for (auto * tensor : graph.GetGraphInitializers()) {
        if (tensor == nullptr || tensor->Name().empty()) {
            continue;
        }
        auto type = ConvertTensorType(*tensor, ctx);
        if (direction_free.count(tensor->Name()) != 0) {
            type = DropLeadingUnitAxis(type, ctx);
        }
        const auto & name = tensor->Name();
        ::pir::Value arg;
        const auto * source = graph.GetInitializer(name);
        if (sidecar && sidecar->count(name)) {
            arg = result.tensor_data.RegisterConstant(*block, type, sidecar->at(name), name);
        } else if (source && source->is_constant && source->data) {
            arg = result.tensor_data.RegisterBuffer(*block, type, source->Buffer(), name);
        } else if (sidecar) {
            arg = block->AddArg(type);
            result.tensor_data.DeclareInitializer(arg, name);
        } else {
            throw std::invalid_argument("SpineGraphImporter: missing constant payload for " + name);
        }
        value_map[name] = arg;
        SeedSmallIntInitializerData(result.tensor_data, arg, shape_analysis);
    }
    result.program            = std::move(program);
    result.symbolic_dim_names = std::move(sym_to_onnx_param);

    // Graph normalization can append producers after an existing consumer.
    for (auto index : graph.GetSpineNodesInTopologicalOrder()) {
        auto * node = graph.GetSpineNode(index);
        if (node == nullptr) {
            continue;
        }
        ::pir::Operation * op = ConvertNode(*node, graph, block, ctx, value_map, &result);
        ::pir::SetSource(*op, *node);
        for (size_t i = 0; i < node->OutputCount(); ++i) {
            const auto * out = node->OutputPtr(i);
            if (out && !out->Name().empty()) {
                value_map[out->Name()] = op->result(i);
            }
        }
    }

    for (auto * tensor : graph.GetGraphOutputs()) {
        if (tensor != nullptr && !tensor->Name().empty()) {
            result.outputs.push_back(value_map.at(tensor->Name()));
            result.output_names.push_back(tensor->Name());
        }
    }
    return result;
}

}  // namespace

const std::string * SpineGraphImporter::LookupPdOp(const std::string & onnx_op_type) {
    const ImportOpRule * rule = FindImportOpRule(onnx_op_type);
    return rule == nullptr ? nullptr : &rule->pd_op;
}

SpineGraphImportResult SpineGraphImporter::Import(const SpineGraph & graph) {
    return ImportGraph(graph, nullptr);
}

SpineGraphImportResult SpineGraphImporter::ImportForAnalysis(const SpineGraph &      graph,
                                                             const InitializerData & data) {
    return ImportGraph(graph, &data);
}

}  // namespace tile_compiler
}  // namespace cinn
