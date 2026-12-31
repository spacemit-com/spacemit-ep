// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/rotary_embedding_utils.h"

#include <cctype>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <limits>
#include <stdexcept>
#include <utility>

#include "paddle/cinn/ir/utils/ir_compare.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/grid_sample_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/permute_expand_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/yolo_decode_utils.h"

namespace cinn::hlir::framework {
namespace {

constexpr OperatorCallSpec kOperators[] = {
    { "pd_op.grid_sample", "mlir::speir::speoperator", "GridSampleForward", "GridSamplePrepare",
      4, 2, 2, 1, GroupExecutionKind::kWholeOperator },
    { "pd_op.rotary_embedding",           "mlir::speir::speoperator", "RotaryEmbeddingForward",         "RotaryEmbeddingPrepare", 4, 3, 3,
     1,                                                                                                                                       GroupExecutionKind::kWholeOperator },
    { "pd_op.attention",                  "mlir::speir::speoperator", "AttentionForward",               "AttentionPrepare",       4, 3, 4, 1,
     GroupExecutionKind::kWholeOperator                                                                                                                                          },
    { "pd_op.swin_attention",             "mlir::speir::speoperator", "SwinAttentionForward",           "SwinAttentionPrepare",   4, 5, 5, 1,
     GroupExecutionKind::kWholeOperator                                                                                                                                          },
    { "pd_op.yolo_decode",                "mlir::speir::speoperator", "YoloDecodeForward",              "YoloDecodePrepare",      4, 6, 6, 1,
     GroupExecutionKind::kWholeOperator                                                                                                                                          },
    // NCHW int8 -> padded, channel-aligned NHWC int8. Two descriptors: the
    // feature and the fill value (the activation zero point).
    { "pd_op.permute_expand_single_axis", "mlir::speir::speoperator", "PermuteExpandSingleAxisForward",
     "PermuteExpandSingleAxisPrepare",                                                                                            4, 2, 2, 1, GroupExecutionKind::kWholeOperator },
    // Target-specialized fused patch embedding (4 required + up to 6 optional
    // non-null compacted descriptors).
    { "pd_op.patch_embed_mmt4d",          "mlir::speir::speoperator", "PatchEmbedForward",              "PatchEmbedPrepare",
      4, 4, 10, 1, GroupExecutionKind::kWholeOperator },
};

void Require(bool condition, const char * reason) {
    if (!condition) {
        throw std::invalid_argument(reason);
    }
}

// The descriptor dtypes this ABI carries. One definition for construction and
// validation: a dtype accepted when a memref is built must also survive the
// round-trip check, and vice versa.
bool IsOperatorDType(DLDataType dtype) {
    using namespace ::spacemit::core::dtype;
    return dtype == kFloat16 || dtype == kFloat32 || dtype == kInt8 || dtype == kUInt8 || dtype == kInt32;
}

ir::Expr Call(const char *                      name,
              std::vector<ir::Expr>             reads,
              std::map<std::string, ir::attr_t> attrs  = {},
              std::vector<ir::Expr>             writes = {}) {
    for (const auto & value : reads) {
        Require(value.defined(), "undefined contrib read operand");
    }
    for (const auto & value : writes) {
        Require(value.defined(), "undefined contrib write operand");
    }
    return ir::Call::Make(common::Void(), name, std::move(reads), std::move(writes), ir::CallType::CINN,
                          ir::FunctionRef(), 0, std::move(attrs));
}

std::string StringAttr(const ir::Call & call, const char * key) {
    const auto found = call.attrs.find(key);
    Require(found != call.attrs.end() && std::holds_alternative<std::string>(found->second),
            "missing contrib string attribute");
    return std::get<std::string>(found->second);
}

int Rank(const ir::Call & call) {
    const auto found = call.attrs.find("contrib.rank");
    Require(found != call.attrs.end() && std::holds_alternative<int>(found->second), "missing contrib rank");
    return std::get<int>(found->second);
}

bool IsMemref(const ir::Call * call) {
    return call && (call->name == "spine.make_memref" || call->name == "spine.memref_update");
}

int ArraySize(const ir::Expr & expression) {
    const auto * call = expression.As<ir::Call>();
    Require(call && call->name == "spine.memref_array", "operator argument must be a memref array");
    Require(call->read_args.size() <= static_cast<size_t>(std::numeric_limits<int>::max()),
            "memref array size overflows");
    return static_cast<int>(call->read_args.size());
}

void ValidateLocalName(const std::string & name) {
    Require(!name.empty() && (std::isalpha(static_cast<unsigned char>(name[0])) || name[0] == '_'),
            "invalid memref local name");
    for (const unsigned char ch : name) {
        Require(std::isalnum(ch) || ch == '_', "invalid memref local name");
    }
}

void ValidateMetadata(const ir::Expr & value, int rank) {
    const auto * array = value.As<ir::Call>();
    Require(array && array->name == "spine.metadata_array" && array->write_args.empty() &&
                array->read_args.size() == static_cast<size_t>(rank),
            "invalid memref metadata");
    for (const auto & entry : array->read_args) {
        Require(entry.defined() && entry.type().is_int() && entry.type().bits() == 64 && entry.type().lanes() == 1,
                "memref metadata must be scalar int64");
    }
}

ir::Expr ValidateMemref(const ir::Expr & value) {
    const auto * call = value.As<ir::Call>();
    Require(IsMemref(call) && call->write_args.empty(), "invalid memref descriptor");
    ValidateLocalName(StringAttr(*call, "contrib.local_name"));
    const int rank = Rank(*call);
    Require(rank >= 0, "invalid memref rank");
    if (call->name == "spine.make_memref") {
        Require(call->read_args.size() == 5, "invalid make_memref operands");
        const auto * rank_value = call->read_args[3].As<ir::IntImm>();
        Require(rank_value && rank_value->value == rank, "memref rank metadata mismatch");
        ValidateMetadata(call->read_args[1], rank);
        ValidateMetadata(call->read_args[2], rank);
        DecodeOperatorDType(call->read_args[4]);
        Require(call->read_args[0].as_tensor() != nullptr, "memref base must identify a tensor");
        return call->read_args[0];
    }
    Require(call->read_args.size() == 2, "invalid memref_update operands");
    auto         base     = ValidateMemref(call->read_args[0]);
    const auto * previous = call->read_args[0].As<ir::Call>();
    Require(Rank(*previous) == rank &&
                StringAttr(*previous, "contrib.local_name") == StringAttr(*call, "contrib.local_name"),
            "memref update changes root identity");
    const auto field = StringAttr(*call, "contrib.field");
    if (field == "base") {
        Require(call->read_args[1].as_tensor() != nullptr, "memref base update must identify a tensor");
        return call->read_args[1];
    }
    Require(field == "shape" || field == "strides", "unsupported memref field");
    ValidateMetadata(call->read_args[1], rank);
    return base;
}

// One attribute as `key=value`. The kernel parses this text, so the value forms
// are the narrow set a whole operator can carry: finite FP32, integers, booleans,
// strings and integer arrays.
// Anything else fails loudly here rather than reaching a kernel that cannot read
// it.
std::string SerializeAttribute(const std::string & key, const ::pir::Attribute & value) {
    if (auto real = value.dyn_cast<::pir::FloatAttribute>()) {
        Require(std::isfinite(real.data()), "whole-operator float attributes must be finite");
        std::ostringstream text;
        text.imbue(std::locale::classic());
        text << std::setprecision(std::numeric_limits<float>::max_digits10) << real.data();
        return key + "=" + text.str();
    }
    if (auto integer = value.dyn_cast<::pir::Int64Attribute>()) {
        return key + "=" + std::to_string(integer.data());
    }
    if (auto boolean = value.dyn_cast<::pir::BoolAttribute>()) {
        return key + "=" + (boolean.data() ? "true" : "false");
    }
    if (auto text = value.dyn_cast<::pir::StrAttribute>()) {
        return key + "=" + text.AsString();
    }
    if (auto dtype = value.dyn_cast<::paddle::dialect::DataTypeAttribute>()) {
        return key + "=" + ::phi::DataTypeToString(dtype.data());
    }
    // One-dimensional integer or finite float arrays are part of the same
    // contract: comma-separated, so the `;` separator stays unambiguous.
    if (auto array = value.dyn_cast<::pir::ArrayAttribute>()) {
        std::ostringstream text;
        text.imbue(std::locale::classic());
        text << key << "=";
        if (array.size() > 0 && array.at(0).isa<::pir::FloatAttribute>()) {
            text << std::setprecision(std::numeric_limits<float>::max_digits10);
            for (size_t i = 0; i < array.size(); ++i) {
                auto element = array.at(i).dyn_cast<::pir::FloatAttribute>();
                Require(static_cast<bool>(element) && std::isfinite(element.data()),
                        ("whole-operator attribute '" + key + "' array must hold finite float32 elements").c_str());
                if (i) {
                    text << ",";
                }
                text << element.data();
            }
        } else {
            for (size_t i = 0; i < array.size(); ++i) {
                auto element = array.at(i).dyn_cast<::pir::Int64Attribute>();
                Require(static_cast<bool>(element),
                        ("whole-operator attribute '" + key + "' array must hold int64 or float32 elements").c_str());
                if (i) {
                    text << ",";
                }
                text << element.data();
            }
        }
        return text.str();
    }
    Require(false,
            ("whole-operator attribute '" + key + "' must be float32, int64, bool, string or an int64/float32 array")
                .c_str());
    return std::string();
}

}  // namespace

ir::Expr ResolveTensorDescriptorBase(const ir::Expr & descriptor) {
    return ValidateMemref(descriptor);
}

std::string SerializeOperatorAttributes(const ::pir::Operation & op) {
    std::vector<std::pair<std::string, std::string>> entries;
    entries.reserve(op.attributes().size());
    for (const auto & item : op.attributes()) {
        // `spine.*` and `sym_shape_str` belong to the compiler (bookkeeping and analysis
        // results), not to the operator's call contract: it is neither sent to
        // the kernel nor allowed to fail the serialization.
        if (item.first == "sym_shape_str" || item.first.rfind("spine.", 0) == 0) {
            continue;
        }
        entries.emplace_back(item.first, SerializeAttribute(item.first, item.second));
    }
    // Sorted, so the baked-in text is a function of the op alone: two compiles
    // of the same graph emit byte-identical code, and a kernel can compare what
    // it parsed against what it saw last time.
    std::sort(entries.begin(), entries.end());
    std::string text;
    for (const auto & entry : entries) {
        if (!text.empty()) {
            text += ";";
        }
        text += entry.second;
    }
    return text;
}

ir::Expr MakeOperatorAttributes(const ::pir::Operation & op) {
    return ir::Call::Make(common::Void(), "spine.operator_attributes", {}, {}, ir::CallType::CINN, ir::FunctionRef(),
                          0, { { "contrib.value", SerializeOperatorAttributes(op) } });
}

const OperatorCallSpec * FindOperatorCallSpec(const std::string & pir_name) {
    for (const auto & spec : kOperators) {
        if (pir_name == spec.pir_name) {
            return &spec;
        }
    }
    return nullptr;
}

void ValidateWholeOperator(const ::pir::Operation & op, bool require_static) {
    const auto * spec = FindOperatorCallSpec(op.name());
    Require(spec && op.num_operands() >= static_cast<uint32_t>(spec->min_input_count) &&
                op.num_operands() <= static_cast<uint32_t>(spec->max_input_count) &&
                op.num_results() == static_cast<uint32_t>(spec->output_count),
            "invalid whole-operator PIR arity");
    const bool               allow_optional_nulls = (op.name() == "pd_op.patch_embed_mmt4d");
    std::vector<::pir::Type> inputs;
    for (uint32_t i = 0; i < op.num_operands(); ++i) {
        const auto value = op.operand_source(i);
        if (!value) {
            Require(allow_optional_nulls, "whole-operator input is missing");
            inputs.push_back(::pir::Type{});
        } else {
            inputs.push_back(value.type());
        }
    }
    // Semantic validation belongs beside the registry, before dispatch planning.
    std::vector<int64_t> shape;
    ::pir::Type          expected_output_dtype;
    if (op.name() == "pd_op.grid_sample") {
        shape                 = paddle::dialect::ValidateGridSample(inputs, op.attributes(), require_static);
        expected_output_dtype = inputs[0].cast<::pir::DenseTensorType>().dtype();
    } else if (op.name() == "pd_op.rotary_embedding") {
        shape                 = paddle::dialect::ValidateRotaryEmbedding(inputs, op.attributes(), require_static);
        expected_output_dtype = inputs[0].cast<::pir::DenseTensorType>().dtype();
    } else if (op.name() == "pd_op.attention") {
        shape                 = paddle::dialect::ValidateAttention(inputs, op.attributes(), require_static);
        expected_output_dtype = inputs[0].cast<::pir::DenseTensorType>().dtype();
    } else if (op.name() == "pd_op.swin_attention") {
        shape                 = paddle::dialect::ValidateSwinAttention(inputs, op.attributes(), require_static);
        expected_output_dtype = inputs[0].cast<::pir::DenseTensorType>().dtype();
    } else if (op.name() == "pd_op.yolo_decode") {
        shape                 = paddle::dialect::ValidateYoloDecode(inputs, op.attributes(), require_static);
        expected_output_dtype = inputs[0].cast<::pir::DenseTensorType>().dtype();
    } else if (op.name() == "pd_op.permute_expand_single_axis") {
        shape                 = paddle::dialect::ValidatePermuteExpandSingleAxis(inputs, op.attributes(), require_static);
        expected_output_dtype = inputs[0].cast<::pir::DenseTensorType>().dtype();
    } else if (op.name() == "pd_op.patch_embed_mmt4d") {
        const auto schema     = paddle::dialect::ValidatePatchEmbedMmt4d(inputs, op.attributes(), require_static);
        shape                 = schema.out_dims;
        expected_output_dtype = schema.out_dtype;
    } else {
        Require(false, "whole operator has no PIR validator");
    }
    const auto output = op.result(0).type().dyn_cast<::pir::DenseTensorType>();
    Require(output && output.dims().size() == static_cast<int>(shape.size()) &&
                output.dtype() == expected_output_dtype,
            "whole-operator result rank or dtype violates its schema");
    for (size_t i = 0; i < shape.size(); ++i)
        Require((!require_static && (output.dims()[i] < 0 || shape[i] < 0)) || output.dims()[i] == shape[i],
                "whole-operator result has inconsistent known dimensions");
}

ir::Expr MakeMetadataArray(std::vector<ir::Expr> values) {
    for (const auto & value : values) {
        Require(value.defined() && value.type().is_int() && value.type().bits() == 64,
                "memref metadata must contain int64 expressions");
    }
    return Call("spine.metadata_array", std::move(values));
}

DLDataType DecodeOperatorDType(const ir::Expr & expression) {
    const auto * imm = expression.As<ir::IntImm>();
    Require(imm && imm->value >= 0 && imm->value <= UINT32_MAX, "invalid memref dtype key");
    const auto dtype = ::spacemit::core::DTypeFromKey(static_cast<uint32_t>(imm->value));
    Require(IsOperatorDType(dtype), "unsupported memref dtype");
    return dtype;
}

ir::Expr MakeTensorDescriptor(ir::Expr              base,
                              std::vector<ir::Expr> shape,
                              std::vector<ir::Expr> strides_elements,
                              DLDataType            dtype,
                              std::string           local_name) {
    Require(shape.size() == strides_elements.size(), "memref shape/stride rank mismatch");
    ValidateLocalName(local_name);
    Require(shape.size() <= static_cast<size_t>(INT32_MAX), "rank overflows");
    Require(IsOperatorDType(dtype), "unsupported dtype");
    const int rank = static_cast<int>(shape.size());
    return Call(
        "spine.make_memref",
        {
            std::move(base), MakeMetadataArray(std::move(shape)), MakeMetadataArray(std::move(strides_elements)),
            ir::Expr(int64_t(rank)), ir::Expr(int64_t(::spacemit::core::DTypeKey(dtype)))
    },
        { { "contrib.local_name", std::move(local_name) }, { "contrib.rank", rank } });
}

ir::Expr MakeTensorDescriptorFromView(const SpineBufferView & view, std::string local_name) {
    Require(view.dtype == common::F16() || view.dtype == common::F32() || view.dtype == common::I8() ||
                view.dtype == common::UI8() || view.dtype == common::I32(),
            "unsupported view dtype");
    Require(view.shape.size() == view.strides_elements.size(), "invalid bufferized view rank");
    std::vector<ir::Expr> shape;
    std::vector<ir::Expr> strides;
    const int64_t         bytes = view.dtype.bytes();
    for (size_t i = 0; i < view.shape.size(); ++i) {
        Require(view.shape[i] >= 0, "dynamic view requires a runtime shape binding");
        const int64_t stride = view.strides_elements[i];
        Require(stride <= std::numeric_limits<int64_t>::max() / bytes &&
                    stride >= std::numeric_limits<int64_t>::min() / bytes,
                "byte stride overflows");
        shape.emplace_back(view.shape[i]);
        strides.emplace_back(stride);
    }
    const auto dtype = view.dtype == common::F16() ? ::spacemit::core::dtype::kFloat16 :
                       view.dtype == common::I8()  ? ::spacemit::core::dtype::kInt8 :
                       view.dtype == common::UI8() ? ::spacemit::core::dtype::kUInt8 :
                       view.dtype == common::I32() ? ::spacemit::core::dtype::kInt32 :
                                                     ::spacemit::core::dtype::kFloat32;
    return MakeTensorDescriptor(ir::Expr(view.tensor), std::move(shape), std::move(strides), dtype,
                                std::move(local_name));
}

ir::Expr MakeTensorDescriptorUpdate(const ir::Expr & previous, MemrefField field, ir::Expr value) {
    const auto * call = previous.As<ir::Call>();
    Require(IsMemref(call), "memref update must reference a memref chain");
    Require(value.defined(), "memref update value is undefined");
    const char * name = nullptr;
    switch (field) {
        case MemrefField::kBase:
            name = "base";
            break;
        case MemrefField::kShape:
            name = "shape";
            break;
        case MemrefField::kStrides:
            name = "strides";
            break;
    }
    Require(name != nullptr, "unsupported memref field");
    if (field == MemrefField::kShape || field == MemrefField::kStrides) {
        const auto * array = value.As<ir::Call>();
        Require(array && array->name == "spine.metadata_array" &&
                    array->read_args.size() == static_cast<size_t>(Rank(*call)),
                "update changes memref rank");
    }
    return Call("spine.memref_update",
                {
                    previous, std::move(value)
    },
                { { "contrib.local_name", StringAttr(*call, "contrib.local_name") },
                  { "contrib.rank", Rank(*call) },
                  { "contrib.field", std::string(name) } });
}

ir::Expr MakeTensorDescriptorArray(std::vector<ir::Expr> values, std::string local_name) {
    ValidateLocalName(local_name);
    for (const auto & value : values) {
        Require(IsMemref(value.As<ir::Call>()), "invalid memref array entry");
    }
    return Call("spine.memref_array", std::move(values),
                {
                    {"contrib.local_name", std::move(local_name)}
    });
}

ir::Expr MakeOperatorContext() {
    return Call("spine.operator_context", {});
}

ir::Expr MakeOperatorCtxSlot(int64_t site_ordinal) {
    Require(site_ordinal >= 0, "negative whole-operator site ordinal");
    return Call("spine.operator_ctx_slot", { ir::Expr(site_ordinal) });
}

ir::Expr MakeOperatorCall(const OperatorCallSpec & spec,
                          ir::Expr                 context,
                          ir::Expr                 ctx_slot,
                          ir::Expr                 inputs,
                          ir::Expr                 outputs,
                          ir::Expr                 attributes,
                          std::vector<ir::Expr>    written_tensors) {
    const int64_t input_count = ArraySize(inputs);
    Require(input_count >= spec.min_input_count && input_count <= spec.max_input_count &&
                ArraySize(outputs) == spec.output_count,
            "operator descriptor count mismatch");
    Require(written_tensors.size() == static_cast<size_t>(spec.output_count), "operator write set mismatch");
    for (const auto & tensor : written_tensors) {
        Require(tensor.as_tensor() != nullptr, "write must identify a tensor");
    }
    const auto * ctx = context.As<ir::Call>();
    Require(ctx && ctx->name == "spine.operator_context" && ctx->read_args.empty(), "invalid operator context");
    const auto * slot = ctx_slot.As<ir::Call>();
    Require(slot && slot->name == "spine.operator_ctx_slot" && slot->read_args.size() == 1 &&
                slot->write_args.empty() && slot->read_args[0].is_constant(),
            "invalid operator context slot");
    const auto * attribute_text = attributes.As<ir::Call>();
    Require(attribute_text && attribute_text->name == "spine.operator_attributes" && attribute_text->read_args.empty() &&
                attribute_text->write_args.empty(),
            "invalid operator attribute string");
    auto result = Call("spine.operator_call",
                       {
                           std::move(context), std::move(ctx_slot), std::move(inputs),
                           ir::Expr(input_count), std::move(outputs),
                           ir::Expr(int64_t(spec.output_count)), std::move(attributes)
    },
                       { { "contrib.op", std::string(spec.pir_name) },
                         { "contrib.namespace", std::string(spec.name_space) },
                         { "contrib.function", std::string(spec.func_name) },
                         { "contrib.abi_version", spec.abi_version },
                         { "contrib.effectful", true } },
                       std::move(written_tensors));
    ValidateOperatorCall(*result.As<ir::Call>());
    return result;
}

const OperatorCallSpec & ValidateOperatorCall(const ir::Call & call) {
    Require(call.name == "spine.operator_call" && !call.attrs.count("spe.kernel"), "invalid whole-operator call kind");
    const auto * spec = FindOperatorCallSpec(StringAttr(call, "contrib.op"));
    Require(spec != nullptr && spec->execution == GroupExecutionKind::kWholeOperator, "unregistered whole operator");
    const auto abi    = call.attrs.find("contrib.abi_version");
    const auto effect = call.attrs.find("contrib.effectful");
    Require(StringAttr(call, "contrib.namespace") == spec->name_space &&
                StringAttr(call, "contrib.function") == spec->func_name && abi != call.attrs.end() &&
                std::holds_alternative<int>(abi->second) && std::get<int>(abi->second) == spec->abi_version &&
                effect != call.attrs.end() && std::holds_alternative<bool>(effect->second) &&
                std::get<bool>(effect->second),
            "operator registry metadata mismatch");
    Require(call.read_args.size() == 7 && call.write_args.size() == static_cast<size_t>(spec->output_count),
            "operator ABI operand count mismatch");
    const auto * attributes = call.read_args[6].As<ir::Call>();
    Require(attributes && attributes->name == "spine.operator_attributes" && attributes->read_args.empty() &&
                attributes->write_args.empty() && attributes->attrs.count("contrib.value"),
            "operator ABI attribute string mismatch");
    const auto * context = call.read_args[0].As<ir::Call>();
    Require(context && context->name == "spine.operator_context" && context->read_args.empty() &&
                context->write_args.empty(),
            "invalid operator context");
    // The site's context slot carries the lowering-assigned ordinal. It is an
    // operand, not an attribute: the generated unit derives the table index, the
    // Forward local name and the site count from it, so it must stay explicit.
    const auto * slot = call.read_args[1].As<ir::Call>();
    Require(slot && slot->name == "spine.operator_ctx_slot" && slot->write_args.empty() &&
                slot->read_args.size() == 1 && slot->read_args[0].is_constant() &&
                slot->read_args[0].as_int64() >= 0,
            "invalid operator context slot");
    for (int i = 0; i < 2; ++i) {
        const auto & array_value = call.read_args[2 + 2 * i];
        const int64_t count = ArraySize(array_value);
        Require(i == 0 ? (count >= spec->min_input_count && count <= spec->max_input_count) :
                         count == spec->output_count, "operator descriptor count mismatch");
        const auto * array = array_value.As<ir::Call>();
        ValidateLocalName(StringAttr(*array, "contrib.local_name"));
        Require(array->write_args.empty(), "memref array cannot carry writes");
        const auto * count_value = call.read_args[3 + 2 * i].As<ir::IntImm>();
        Require(count_value && count_value->value == count, "operator ABI count mismatch");
        for (int entry = 0; entry < count; ++entry) {
            const auto base = ValidateMemref(array->read_args[entry]);
            if (i == 1) {
                Require(call.write_args[entry].as_tensor() != nullptr &&
                            ir::ir_utils::IRCompare(base, call.write_args[entry]),
                        "operator write set differs from output descriptor storage");
            }
        }
    }
    return *spec;
}

ir::stmt::BlockRef BuildWholeOperatorCallBody(const ::pir::Operation &                     op,
                                              const std::vector<const SpineBufferView *> & inputs,
                                              const std::vector<const SpineBufferView *> & outputs,
                                              const std::string &                          local_prefix,
                                              int64_t                                      site_ordinal) {
    const auto * spec = FindOperatorCallSpec(op.name());
    if (!spec || spec->execution != GroupExecutionKind::kWholeOperator ||
        (inputs.size() < static_cast<size_t>(spec->min_input_count) ||
         inputs.size() > static_cast<size_t>(spec->max_input_count)) ||
        outputs.size() != static_cast<size_t>(spec->output_count) || local_prefix.empty()) {
        throw std::invalid_argument("invalid whole-operator invocation");
    }
    std::vector<ir::stmt::StmtRef> statements;
    std::vector<ir::Expr>          input_memrefs;
    std::vector<ir::Expr>          output_memrefs;
    std::vector<ir::Expr>          writes;
    auto                           append = [&](const auto & views, const std::string & kind, auto * memrefs) {
        for (size_t index = 0; index < views.size(); ++index) {
            const auto * view = views[index];
            if (!view || !view->tensor.defined()) {
                throw std::invalid_argument("missing whole-operator view");
            }
            auto memref = MakeTensorDescriptorFromView(*view, local_prefix + "_" + kind + std::to_string(index));
            statements.emplace_back(ir::stmt::Evaluate(memref));
            memrefs->push_back(memref);
        }
    };
    append(inputs, "input", &input_memrefs);
    append(outputs, "output", &output_memrefs);
    for (const auto * view : outputs) {
        writes.emplace_back(view->tensor);
    }
    auto input_array  = MakeTensorDescriptorArray(std::move(input_memrefs), local_prefix + "_inputs");
    auto output_array = MakeTensorDescriptorArray(std::move(output_memrefs), local_prefix + "_outputs");
    statements.emplace_back(ir::stmt::Evaluate(input_array));
    statements.emplace_back(ir::stmt::Evaluate(output_array));
    statements.emplace_back(ir::stmt::Evaluate(MakeOperatorCall(*spec, MakeOperatorContext(),
                                                               MakeOperatorCtxSlot(site_ordinal), input_array,
                                                               output_array, MakeOperatorAttributes(op),
                                                               std::move(writes))));
    return ir::stmt::BlockRef(statements);
}

}  // namespace cinn::hlir::framework
