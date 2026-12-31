#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Lightweight generic-op codegen for the Paddle operator dialects used by the
# CINN lowering (pd_op in paddle::dialect, cinn_op in cinn::dialect).
#
# Reads each dialect's ops.yaml and emits the header and type IDs beside it:
#   pd_op:   pd_op.h   / pd_op_type_ids.cc
#   cinn_op: cinn_op.h / cinn_op_type_ids.cc
#
# The generated ops are *generic*: every op carries a uniform Build() that
# routes attribute materialization and output-type inference through the shared
# helpers below, so the CINN lowering can consume any op via op.attributes() /
# op.operand_source() without per-op typed accessors. This is intentionally not
# Paddle's full op_gen.py output (which references the complete phi/fluid API).
#
# Regenerate with: python3 gen_generic_op.py

import pathlib
import sys

import yaml

def to_pascal_case(s):
    """snake_case -> PascalCase, preserving a trailing underscore (upstream rule)."""
    words = s.split("_")
    if s[-1] == "_":
        return "".join(word.capitalize() for word in words) + "_"
    return "".join(word.capitalize() for word in words)


def class_name(op_name):
    return to_pascal_case(op_name) + "Op"


# Upstream args type token -> PdAttributeKind enum name. Scalar/IntArray are
# handled separately (they are the "mutable" attribute kinds, materialized as
# inputs for pd_op).
TYPE_TO_KIND = {
    "int": "kInt32",
    "int32_t": "kInt32",
    "int64_t": "kInt64",
    "long": "kInt64",
    "int[]": "kInt32Array",
    "int64_t[]": "kInt64Array",
    "float[]": "kFloatArray",
    "float": "kFloat",
    "double": "kDouble",
    "bool": "kBool",
    "str": "kString",
    "Place": "kPlace",
    "DataType": "kDataType",
    "IntArray": "kIntArray",
    "Scalar[]": "kScalarArray",
}


def attr_kind(typ):
    if typ == "Scalar[]":
        return "kScalarArray"
    if typ.startswith("Scalar"):
        return "kScalar"
    if typ.startswith("IntArray"):
        return "kIntArray"
    return TYPE_TO_KIND[typ]


def is_mutable(typ, materialize):
    """Scalar / IntArray attributes are materialized as inputs when enabled."""
    if not materialize:
        return False
    if typ == "Scalar[]":
        return False
    return typ.startswith("Scalar") or typ.startswith("IntArray")


def load_ops(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_top_level(s):
    """Split a string by top-level commas (ignore those inside () [] {})."""
    parts = []
    depth = 0
    cur = []
    for ch in s:
        if ch in "([{":
            depth += 1
            cur.append(ch)
        elif ch in ")]}":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_args(args_str):
    """Parse an upstream `args` string into (regular_input_count, [(type, name)])."""
    s = args_str.strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    inputs = 0
    attrs = []
    for arg in split_top_level(s):
        arg = arg.strip()
        idx = 0
        while idx < len(arg) and not arg[idx].isspace():
            idx += 1
        typ = arg[:idx]
        rest = arg[idx:].strip()
        name = rest.split("=")[0].strip()
        if typ.startswith("Tensor"):
            inputs += 1
        else:
            attrs.append((typ, name))
    return inputs, attrs


def gen_op_schemas(ops, prefix):
    """Sort only the lookup table. Registration and type IDs retain YAML order."""
    lines = []
    materialize = prefix == "pd_op"
    previous = None
    for op in sorted(ops, key=lambda entry: entry["op"]):
        op_name = f'{prefix}.{op["op"]}'
        if op_name == previous:
            raise ValueError(f"Duplicate operator schema: {op_name}")
        previous = op_name
        inputs, attrs = parse_args(op["args"])
        # CINN never materializes attributes. Its shared argument collector
        # has always used the default input threshold, regardless of arity.
        if not materialize:
            inputs = 1
        specs = []
        for typ, name in attrs:
            kind = attr_kind(typ)
            # Pad consumes its fill as an attribute in both import and typed builds.
            mat = is_mutable(typ, materialize) and (prefix, op["op"], name) != (
                "pd_op", "pad", "pad_value"
            )
            specs.append('{{"{}", Kind::{}{}}}'.format(
                name, kind, ", true" if mat else ""))
        start = f'    {{"{op_name}", {inputs}, {{'
        row = start + ", ".join(specs) + "}},"
        if len(row) <= 100:
            lines.append(row)
        else:
            lines.append(start)
            lines.extend(f"      {spec}," for spec in specs)
            lines.append("    }},")
    return "\n".join(lines)


def gen_op_list(ops, macro_name, prefix):
    lines = []
    for op in ops:
        lines.append('{}({}, "{}");'.format(macro_name, class_name(op["op"]), op["op"]))
    return "\n".join(lines)


def gen_op_xmacro(ops):
    lines = ["#define SPACEMIT_PD_OP_LIST(X) \\"]
    for i, op in enumerate(ops):
        sep = " \\" if i < len(ops) - 1 else ""
        lines.append("  X({}){}".format(class_name(op["op"]), sep))
    return "\n".join(lines)


def gen_type_ids(ops, namespace):
    return "\n".join(
        "IR_DEFINE_EXPLICIT_TYPE_ID({}::{})".format(namespace, class_name(op["op"]))
        for op in ops
    )


def gen_decl_type_ids(ops, namespace):
    return "\n".join(
        "IR_DECLARE_EXPLICIT_TYPE_ID({}::{})".format(namespace, class_name(op["op"]))
        for op in ops
    )


PD_OP_H_TEMPLATE = r"""// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// GENERATED by gen_generic_op.py from ops.yaml — do not edit.

#pragma once

#include <algorithm>
#include <initializer_list>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_type.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/operation_utils.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/op_base.h"
#include "paddle/pir/include/dialect/shape/interface/infer_symbolic_shape/infer_symbolic_shape.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_rule.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape.h"
#include "paddle/common/layout.h"

namespace paddle::dialect {

enum class PdAttributeKind {
  kBool,
  kInt32,
  kInt64,
  kFloat,
  kDouble,
  kString,
  kScalar,
  kIntArray,
  kInt32Array,
  kInt64Array,
  kFloatArray,
  kScalarArray,
  kDataType,
  kPlace,
};

struct PdAttributeSpec {
  const char* name;
  PdAttributeKind kind;
  bool materialize_as_input{false};
};

// Construction metadata only. Inference and output selection use OpInferRule.
struct PdOpSchema {
  std::string_view name;
  std::size_t regular_input_count;
  std::initializer_list<PdAttributeSpec> attributes;
};

template <std::size_t N>
inline const PdOpSchema& LookupOpSchema(const PdOpSchema (&schemas)[N],
                                        std::string_view op_name) {
  const auto* end = schemas + N;
  const auto* it = std::lower_bound(
      schemas, end, op_name, [](const PdOpSchema& schema, std::string_view name) {
        return schema.name < name;
      });
  // Handwritten ops can use the generic builder without a YAML entry.
  static constexpr PdOpSchema fallback{"", 1, {}};
  return it != end && it->name == op_name ? *it : fallback;
}

inline const PdOpSchema& GetPdOpSchema(std::string_view op_name) {
  using Kind = PdAttributeKind;
  static constexpr PdOpSchema schemas[] = {
@@OP_SCHEMAS@@
  };
  return LookupOpSchema(schemas, op_name);
}

inline std::size_t GetPdRegularInputCount(std::string_view op_name) {
  return GetPdOpSchema(op_name).regular_input_count;
}

inline std::vector<PdAttributeSpec> GetPdAttributeSpecs(
    std::string_view op_name) {
  return GetPdOpSchema(op_name).attributes;
}

inline ::pir::Attribute MakePdAttribute(PdAttributeKind kind, bool value) {
  if (kind == PdAttributeKind::kBool)
    return ::pir::BoolAttribute::get(::pir::IrContext::Instance(), value);
  throw std::invalid_argument("PD attribute kind does not match bool value");
}

inline ::pir::Attribute MakePdAttribute(PdAttributeKind kind, int32_t value) {
  auto* ctx = ::pir::IrContext::Instance();
  if (kind == PdAttributeKind::kInt32)
    return ::pir::Int32Attribute::get(ctx, value);
  if (kind == PdAttributeKind::kInt64)
    return ::pir::Int64Attribute::get(ctx, static_cast<int64_t>(value));
  throw std::invalid_argument("PD attribute kind does not match int32 value");
}

inline ::pir::Attribute MakePdAttribute(PdAttributeKind kind, int64_t value) {
  auto* ctx = ::pir::IrContext::Instance();
  if (kind == PdAttributeKind::kInt64)
    return ::pir::Int64Attribute::get(ctx, value);
  if (kind == PdAttributeKind::kInt32)
    return ::pir::Int32Attribute::get(ctx, static_cast<int32_t>(value));
  throw std::invalid_argument("PD attribute kind does not match int64 value");
}

inline ::pir::Attribute MakePdAttribute(PdAttributeKind kind, float value) {
  if (kind == PdAttributeKind::kFloat)
    return ::pir::FloatAttribute::get(::pir::IrContext::Instance(), value);
  throw std::invalid_argument("PD attribute kind does not match float value");
}

inline ::pir::Attribute MakePdAttribute(PdAttributeKind kind, double value) {
  if (kind == PdAttributeKind::kDouble)
    return ::pir::DoubleAttribute::get(::pir::IrContext::Instance(), value);
  if (kind == PdAttributeKind::kFloat)
    return ::pir::FloatAttribute::get(::pir::IrContext::Instance(),
                                      static_cast<float>(value));
  throw std::invalid_argument("PD attribute kind does not match double value");
}

inline ::pir::Attribute MakePdAttribute(PdAttributeKind kind,
                                        const std::string& value) {
  if (kind == PdAttributeKind::kString)
    return ::pir::StrAttribute::get(::pir::IrContext::Instance(), value);
  throw std::invalid_argument("PD attribute kind does not match string value");
}

inline ::pir::Attribute MakePdAttribute(PdAttributeKind kind,
                                        ::phi::DataType value) {
  if (kind == PdAttributeKind::kDataType)
    return DataTypeAttribute::get(::pir::IrContext::Instance(), value);
  throw std::invalid_argument("PD attribute kind does not match dtype value");
}

inline ::pir::Attribute MakePdAttribute(PdAttributeKind kind,
                                        ::phi::Place value) {
  if (kind == PdAttributeKind::kPlace)
    return PlaceAttribute::get(::pir::IrContext::Instance(), value);
  throw std::invalid_argument("PD attribute kind does not match place value");
}

inline ::pir::Attribute MakePdAttribute(PdAttributeKind kind,
                                        const ::phi::Scalar& value) {
  if (kind == PdAttributeKind::kScalar)
    return ScalarAttribute::get(::pir::IrContext::Instance(), value);
  throw std::invalid_argument("PD attribute kind does not match scalar value");
}

inline ::pir::Attribute MakePdAttribute(
    PdAttributeKind kind, const std::vector<int64_t>& values) {
  auto* ctx = ::pir::IrContext::Instance();
  if (kind == PdAttributeKind::kIntArray)
    return IntArrayAttribute::get(ctx, ::phi::IntArray(values));
  if (kind == PdAttributeKind::kInt64Array) {
    std::vector<::pir::Attribute> attributes;
    attributes.reserve(values.size());
    for (const auto value : values)
      attributes.push_back(::pir::Int64Attribute::get(ctx, value));
    return ::pir::ArrayAttribute::get(ctx, std::move(attributes));
  }
  if (kind == PdAttributeKind::kInt32Array) {
    std::vector<::pir::Attribute> attributes;
    attributes.reserve(values.size());
    for (const auto value : values)
      attributes.push_back(
          ::pir::Int32Attribute::get(ctx, static_cast<int32_t>(value)));
    return ::pir::ArrayAttribute::get(ctx, std::move(attributes));
  }
  if (kind == PdAttributeKind::kScalarArray) {
    std::vector<::pir::Attribute> attributes;
    attributes.reserve(values.size());
    for (const auto value : values)
      attributes.push_back(
          ScalarAttribute::get(ctx, ::phi::Scalar(value)));
    return ::pir::ArrayAttribute::get(ctx, std::move(attributes));
  }
  throw std::invalid_argument("array value does not match PD attribute");
}

inline ::pir::Attribute MakePdAttribute(
    PdAttributeKind kind, const std::vector<int>& values) {
  std::vector<int64_t> int64_values(values.begin(), values.end());
  return MakePdAttribute(kind, int64_values);
}

inline ::pir::Attribute MakePdAttribute(
    PdAttributeKind kind, const std::vector<float>& values) {
  auto* ctx = ::pir::IrContext::Instance();
  if (kind == PdAttributeKind::kFloatArray) {
    std::vector<::pir::Attribute> attributes;
    attributes.reserve(values.size());
    for (const auto value : values)
      attributes.push_back(::pir::FloatAttribute::get(ctx, value));
    return ::pir::ArrayAttribute::get(ctx, std::move(attributes));
  }
  throw std::invalid_argument("float array value does not match PD attribute");
}

inline ::pir::Attribute MakePdAttribute(
    PdAttributeKind kind, const std::vector<::phi::Scalar>& values) {
  auto* ctx = ::pir::IrContext::Instance();
  if (kind == PdAttributeKind::kScalarArray) {
    std::vector<::pir::Attribute> attributes;
    attributes.reserve(values.size());
    for (const auto& value : values)
      attributes.push_back(MakeAssignValueScalarAttribute(ctx, value));
    return ::pir::ArrayAttribute::get(ctx, std::move(attributes));
  }
  throw std::invalid_argument("array value does not match PD attribute");
}

inline std::vector<int64_t> GetPdIntegerArray(
    const ::pir::Attribute& attribute) {
  if (const auto value = attribute.dyn_cast<IntArrayAttribute>())
    return value.data().GetData();
  if (const auto value = attribute.dyn_cast<::pir::ArrayAttribute>()) {
    std::vector<int64_t> result;
    result.reserve(value.size());
    for (std::size_t idx = 0; idx < value.size(); ++idx) {
      const auto& element = value.at(idx);
      if (const auto item = element.dyn_cast<::pir::Int64Attribute>())
        result.push_back(item.data());
      else if (const auto item = element.dyn_cast<::pir::Int32Attribute>())
        result.push_back(item.data());
      else
        throw std::invalid_argument("PD integer array has a non-integer item");
    }
    return result;
  }
  throw std::invalid_argument("PD attribute is not an integer array");
}

inline std::string GetPdOpName(const ::pir::OperationArgument& argument) {
  return argument.info.name();
}

inline ::pir::Value MaterializePdScalarInput(
    ::pir::Builder& builder, const ::pir::Attribute& attribute);
inline ::pir::Value MaterializePdIntArrayInput(
    ::pir::Builder& builder, const ::pir::Attribute& attribute);
inline ::pir::Value MaterializePdAttributeInput(
    ::pir::Builder& builder,
    const PdAttributeSpec& specification,
    const ::pir::Attribute& attribute);

struct PdBuildState {
  ::pir::Builder& builder;
  ::pir::OperationArgument& argument;
  const std::string& op_name;
  const PdOpSchema& schema;
  std::size_t attribute_index{0};
  std::size_t value_input_count{0};
};

inline void CollectPdBuildArgument(PdBuildState& state, ::pir::Value value) {
  const auto& attrs = state.schema.attributes;
  if (state.value_input_count >= state.schema.regular_input_count &&
      state.attribute_index < attrs.size() &&
      attrs.begin()[state.attribute_index].materialize_as_input) {
    ++state.attribute_index;
  }
  ++state.value_input_count;
  state.argument.AddInput(std::move(value));
}

inline void CollectPdBuildArgument(
    PdBuildState& state, const std::vector<::pir::Value>& values) {
  if (!state.op_name.rfind("pd_op.", 0) == 0) {
    state.argument.AddInputs(values);
    state.value_input_count += values.size();
    return;
  }
  std::vector<::pir::Type> element_types;
  element_types.reserve(values.size());
  for (const auto& value : values) element_types.push_back(value.type());
  ::pir::OperationArgument combine_arg(state.builder.ir_context(), "builtin.combine");
  combine_arg.AddInputs(values);
  combine_arg.AddOutput(::pir::VectorType::get(::pir::IrContext::Instance(),
                                                std::move(element_types)));
  auto* inserted = state.builder.Build(std::move(combine_arg));
  state.argument.AddInput(inserted->result(0));
  ++state.value_input_count;
}

inline void CollectPdBuildArgument(PdBuildState& state,
                                   const ::pir::AttributeMap& attributes) {
  // Encoded Clip and reductions keep bounds/axes as attributes. Their
  // remaining operand slots carry encodings, not mutable scalar/axis inputs.
  if (state.op_name == "pd_op.clip" || state.op_name == "pd_op.mean" || state.op_name == "pd_op.sum") {
    const auto it = attributes.find("precision");
    const auto precision = it == attributes.end() ? ::pir::StrAttribute{} : it->second.dyn_cast<::pir::StrAttribute>();
    if (precision && precision.AsString() == "int8") {
      state.argument.AddAttributes(attributes);
      return;
    }
  }
  auto remaining = attributes;
  for (const auto& specification : state.schema.attributes) {
    if (!specification.materialize_as_input) continue;
    const auto iterator = remaining.find(specification.name);
    if (iterator == remaining.end()) continue;
    state.argument.AddInput(MaterializePdAttributeInput(
        state.builder, specification, iterator->second));
    remaining.erase(iterator);
  }
  state.argument.AddAttributes(remaining);
}

inline void CollectPdBuildArgument(PdBuildState& state, ::pir::Type type) {
  state.argument.AddOutput(std::move(type));
}

inline void CollectPdBuildArgument(PdBuildState& state,
                                   const std::vector<::pir::Type>& types) {
  state.argument.AddOutputs(types);
}

template <typename T>
inline void CollectPdBuildArgument(PdBuildState& state, const T& value) {
  if (state.attribute_index >= state.schema.attributes.size()) {
    throw std::invalid_argument("unexpected attribute argument for " +
                                state.op_name);
  }
  const auto& specification =
      state.schema.attributes.begin()[state.attribute_index++];
  auto attribute = MakePdAttribute(specification.kind, value);
  if (specification.materialize_as_input) {
    state.argument.AddInput(MaterializePdAttributeInput(
        state.builder, specification, attribute));
  } else {
    state.argument.AddAttribute(specification.name, std::move(attribute));
  }
}

inline std::optional<std::vector<int64_t>> GetPdIntegerInput(
    const ::pir::OperationArgument& argument, std::size_t input_index) {
  if (input_index >= argument.inputs.size()) return std::nullopt;
  const auto input = argument.inputs[input_index];
  if (auto values = ReadAssignValueIntegers(input)) return values;
  const auto* generator = input ? input.defining_op() : nullptr;
  if (generator == nullptr) return std::nullopt;
  const auto value = generator->attribute("value");
  if (!value) return std::nullopt;
  return GetPdIntegerArray(value);
}

inline std::optional<int64_t> GetPdScalarIntegerInput(
    const ::pir::OperationArgument& argument, std::size_t input_index) {
  if (input_index >= argument.inputs.size()) return std::nullopt;
  const auto* generator = argument.inputs[input_index].defining_op();
  if (generator == nullptr) return std::nullopt;
  const auto attr = generator->attribute("value");
  if (!attr) return std::nullopt;
  const auto value = attr.dyn_cast<ScalarAttribute>();
  if (!value) return std::nullopt;
  return value.data().to<int64_t>();
}

inline ::pir::Type InferPdOutputTypeImpl(
    const ::pir::OperationArgument& argument,
    const std::string& op_name,
    const OpInferRule* rule) {
  ::pir::Type source_type = argument.inputs.empty()
                                ? ::pir::Type()
                                : argument.inputs.front().type();
  if (const auto vector_type = source_type.dyn_cast<::pir::VectorType>()) {
    if (!vector_type.data().empty()) source_type = vector_type.data().front();
  }

  auto* ctx = ::pir::IrContext::Instance();
  ::pir::Type dtype = ::pir::Float32Type::get(ctx);
  ::phi::DDim dimensions;
  ::common::DataLayout layout = ::common::DataLayout::kNCHW;
  std::vector<std::vector<std::size_t>> lod;
  std::size_t offset = 0;
  if (const auto tensor = source_type.dyn_cast<::pir::DenseTensorType>()) {
    dtype = tensor.dtype();
    dimensions = tensor.dims();
    layout = tensor.data_layout();
    lod = tensor.lod();
    offset = tensor.offset();
  }
  if (const auto iterator = argument.attributes.find("dtype");
      iterator != argument.attributes.end() &&
      iterator->second.isa<DataTypeAttribute>()) {
    const auto requested =
        iterator->second.dyn_cast<DataTypeAttribute>().data();
    if (requested != ::phi::DataType::UNDEFINED)
      dtype = TransToIrDataType(requested);
  }
  if (op_name == "pd_op.matmul") dtype = MatmulResultDtype(argument.inputs, argument.attributes);
  if (op_name == "pd_op.matmul_integer") dtype = ::pir::Int32Type::get(ctx);
  // Q produces the zero-point storage type. DQ may explicitly select its
  // real result precision independently of its scale's dtype.
  if ((op_name == "pd_op.quantize_linear" ||
       op_name == "pd_op.dequantize_linear") && argument.inputs.size() >= 3) {
    const auto parameter = argument.inputs[op_name == "pd_op.quantize_linear" ? 2 : 1]
                               .type().dyn_cast<::pir::DenseTensorType>();
    if (parameter) dtype = op_name == "pd_op.dequantize_linear" ?
        DequantizeResultDtype(argument.attributes, parameter.dtype()) : parameter.dtype();
  }
  if (rule && rule->build_policy == BuildPolicy::kViewMeta) {
    auto attributes = argument.attributes;
    const auto parameter = GetPdIntegerInput(argument, 1);
    if (parameter && op_name != "pd_op.flatten" && op_name != "pd_op.assign") {
      std::vector<::pir::Attribute> elements;
      for (const auto value : *parameter)
        elements.push_back(::pir::Int64Attribute::get(ctx, value));
      attributes[op_name == "pd_op.reshape" ? "shape" : "axis"] =
          ::pir::ArrayAttribute::get(ctx, elements);
    }
    const auto inferred = rule->meta(op_name, argument.inputs, attributes, nullptr);
    if (!inferred.empty()) return inferred.front();
  }
  if (const auto iterator = argument.attributes.find("shape");
      iterator != argument.attributes.end()) {
    dimensions = ::phi::make_ddim(GetPdIntegerArray(iterator->second));
  }
  if (op_name == "pd_op.empty" ||
      op_name == "pd_op.uniform") {
    if (const auto shape = GetPdIntegerInput(argument, 0))
      dimensions = ::phi::make_ddim(*shape);
  } else if (op_name == "pd_op.reshape") {
    if (const auto shape = GetPdIntegerInput(argument, 1))
      dimensions = ::phi::make_ddim(*shape);
  }
  if (op_name == "pd_op.shape64") {
    const auto tensor = source_type.dyn_cast<::pir::DenseTensorType>();
    dimensions = ::phi::make_ddim(
        {tensor ? static_cast<int64_t>(tensor.dims().size()) : int64_t{0}});
    dtype = ::pir::Int64Type::get(ctx);
  } else if (op_name == "pd_op.transpose") {
    const auto iterator = argument.attributes.find("perm");
    if (iterator != argument.attributes.end()) {
      const auto permutation = GetPdIntegerArray(iterator->second);
      std::vector<int64_t> transposed;
      transposed.reserve(permutation.size());
      for (const auto axis : permutation)
        transposed.push_back(dimensions.at(static_cast<std::size_t>(axis)));
      dimensions = ::phi::make_ddim(transposed);
    }
  } else if (op_name == "pd_op.concat" && !argument.inputs.empty()) {
    const auto* combine = argument.inputs.front().defining_op();
    const auto axis = GetPdScalarIntegerInput(argument, 1);
    if (combine != nullptr && axis.has_value() && combine->num_operands() != 0) {
      auto concatenated = ::phi::vectorize(
          combine->operand_source(0)
              .type()
              .dyn_cast<::pir::DenseTensorType>()
              .dims());
      auto normalized_axis = *axis;
      if (normalized_axis < 0)
        normalized_axis += static_cast<int64_t>(concatenated.size());
      if (normalized_axis >= 0 &&
          normalized_axis < static_cast<int64_t>(concatenated.size())) {
        for (std::uint32_t index = 1; index < combine->num_operands(); ++index) {
          const auto input_dimensions = ::phi::vectorize(
              combine->operand_source(index)
                  .type()
                  .dyn_cast<::pir::DenseTensorType>()
                  .dims());
          concatenated[static_cast<std::size_t>(normalized_axis)] +=
              input_dimensions.at(
                  static_cast<std::size_t>(normalized_axis));
        }
        dimensions = ::phi::make_ddim(concatenated);
      }
    }
  } else if (op_name == "pd_op.sum" ||
             op_name == "pd_op.max" ||
             op_name == "pd_op.min" ||
             op_name == "pd_op.prod") {
    if (auto axes = GetPdIntegerInput(argument, 1)) {
      auto reduced = ::phi::vectorize(dimensions);
      for (auto& axis : *axes) {
        if (axis < 0) axis += static_cast<int64_t>(reduced.size());
      }
      const auto keepdim_iterator = argument.attributes.find("keepdim");
      const bool keep_dimensions =
          keepdim_iterator != argument.attributes.end() &&
          keepdim_iterator->second.dyn_cast<::pir::BoolAttribute>().data();
      if (keep_dimensions) {
        for (const auto axis : *axes) {
          if (axis >= 0 && axis < static_cast<int64_t>(reduced.size()))
            reduced[static_cast<std::size_t>(axis)] = 1;
        }
      } else {
        std::sort(axes->rbegin(), axes->rend());
        axes->erase(std::unique(axes->begin(), axes->end()), axes->end());
        for (const auto axis : *axes) {
          if (axis >= 0 && axis < static_cast<int64_t>(reduced.size()))
            reduced.erase(reduced.begin() + axis);
        }
      }
      dimensions = ::phi::make_ddim(reduced);
    }
  }
  if (op_name == "pd_op.equal" ||
      op_name == "pd_op.not_equal" ||
      op_name == "pd_op.less_than" ||
      op_name == "pd_op.less_equal" ||
      op_name == "pd_op.greater_than" ||
      op_name == "pd_op.greater_equal" ||
      op_name == "pd_op.logical_not" ||
      op_name == "pd_op.logical_and" ||
      op_name == "pd_op.logical_or" ||
      op_name == "pd_op.logical_xor" ||
      op_name == "pd_op.isclose") {
    dtype = ::pir::BoolType::get(ctx);
  } else if (op_name == "pd_op.all") {
    dtype = ::pir::BoolType::get(ctx);
    dimensions = ::phi::make_ddim({});
  }
  return ::pir::DenseTensorType::get(ctx,
                                     dtype,
                                     dimensions,
                                     layout,
                                     std::move(lod),
                                     offset);
}

inline ::pir::Type InferPdOutputType(
    const ::pir::OperationArgument& argument) {
  const auto op_name = GetPdOpName(argument);
  return InferPdOutputTypeImpl(argument, op_name, FindOpInferRule(op_name));
}

inline void AddPdDefaultAttributes(::pir::Builder& builder,
                                   ::pir::OperationArgument& argument) {
  const auto op_name = GetPdOpName(argument);
  const auto add_if_missing = [&](const std::string& name,
                                  ::pir::Attribute attribute) {
    if (!argument.attributes.count(name) != 0)
      argument.AddAttribute(name, std::move(attribute));
  };
  const auto scalar = [](double value) {
    return ScalarAttribute::get(::pir::IrContext::Instance(),
                                ::phi::Scalar(value));
  };
  const auto scalar_input = [&](double value) {
    return MaterializePdScalarInput(builder, scalar(value));
  };
  const auto boolean = [](bool value) {
    return ::pir::BoolAttribute::get(::pir::IrContext::Instance(), value);
  };
  const auto dtype = [](::phi::DataType value) {
    return DataTypeAttribute::get(::pir::IrContext::Instance(), value);
  };
  const auto place = [] {
    return PlaceAttribute::get(::pir::IrContext::Instance(),
                               ::phi::CPUPlace());
  };

  if (op_name == "pd_op.yolo_decode") {
    add_if_missing("gridnum", ::pir::Int64Attribute::get(builder.ir_context(), 4));
    add_if_missing("data_format", ::pir::StrAttribute::get(builder.ir_context(), "NCW"));
    // The output layout is pinned to the channel-major one the model declares;
    // only the raw input's axis order is free to move.
    add_if_missing("out_format", ::pir::StrAttribute::get(builder.ir_context(), "NCW"));
  }

  if (op_name == "pd_op.gather") {
    add_if_missing("axis", ::pir::Int64Attribute::get(builder.ir_context(), 0));
    add_if_missing("index_is_scalar", boolean(false));
  } else if (op_name == "pd_op.gather_elements") {
    add_if_missing("axis", ::pir::Int64Attribute::get(builder.ir_context(), 0));
  } else if (op_name == "pd_op.concat") {
    if (argument.inputs.size() < 2) argument.AddInput(scalar_input(0.0));
  } else if (op_name == "pd_op.empty" ||
             op_name == "pd_op.full") {
    add_if_missing("dtype", dtype(::phi::DataType::FLOAT32));
    add_if_missing("place", place());
  } else if (op_name == "pd_op.assign_value") {
    add_if_missing("place", PlaceAttribute::get(builder.ir_context(), ::phi::Place{}));
  } else if (op_name == "pd_op.scale") {
    if (argument.inputs.size() < 2) argument.AddInput(scalar_input(1.0));
    add_if_missing(
        "bias",
        ::pir::FloatAttribute::get(::pir::IrContext::Instance(), 0.0f));
    add_if_missing("bias_after_scale", boolean(true));
  } else if (op_name == "pd_op.accuracy_check") {
    add_if_missing(
        "rtol",
        ::pir::DoubleAttribute::get(::pir::IrContext::Instance(), 1e-5));
    add_if_missing(
        "atol",
        ::pir::DoubleAttribute::get(::pir::IrContext::Instance(), 1e-8));
    add_if_missing("equal_nan", boolean(false));
  } else if (op_name == "pd_op.geglu") {
    add_if_missing("approximate", ::pir::StrAttribute::get(builder.ir_context(), "none"));
  } else if (op_name == "pd_op.isclose") {
    if (argument.inputs.size() < 3) argument.AddInput(scalar_input(1e-5));
    if (argument.inputs.size() < 4) argument.AddInput(scalar_input(1e-8));
    add_if_missing("equal_nan", boolean(false));
  }
}

inline void AddPdOutputTypes(::pir::OperationArgument& argument) {
  if (!argument.output_types.empty()) return;
  const auto op_name = GetPdOpName(argument);
  // Handwritten ops using BuildPdOperation may have no name-based rule.
  const auto* rule = FindOpInferRule(op_name);
  if (rule && rule->build_policy == BuildPolicy::kMetaFirst) {
    const auto types = rule->meta(op_name, argument.inputs, argument.attributes, nullptr);
    if (!types.empty()) {
      argument.AddOutputs(types);
      return;
    }
  }
  const auto output_type = InferPdOutputTypeImpl(argument, op_name, rule);
  if (op_name == "pd_op.split") {
    std::size_t result_count = 1;
    const auto iterator = argument.attributes.find("sections");
    if (iterator != argument.attributes.end())
      result_count = GetPdIntegerArray(iterator->second).size();
    else if (const auto sections = GetPdIntegerInput(argument, 1))
      result_count = sections->size();
    argument.AddOutput(::pir::VectorType::get(
        ::pir::IrContext::Instance(),
        std::vector<::pir::Type>(result_count, output_type)));
    return;
  }
  argument.AddOutput(output_type);
}

template <typename... Args>
inline void BuildPdOperation(::pir::Builder& builder,
                             ::pir::OperationArgument& argument,
                             const Args&... args) {
  const auto op_name = GetPdOpName(argument);
  PdBuildState state{builder, argument, op_name, GetPdOpSchema(op_name)};
  (CollectPdBuildArgument(state, args), ...);
  AddPdDefaultAttributes(builder, argument);
  NormalizeQuantizationOperands(op_name, &argument.inputs,
                                &argument.attributes, builder.ir_context());
  AddPdOutputTypes(argument);
  if (op_name == "pd_op.reshape") {
    if (argument.output_types.size() != 1)
      throw std::invalid_argument("reshape requires one result");
    (void)GetReshapeResultRoles(argument.attributes, argument.output_types.front());
  }
}

inline ::pir::Value InsertPdGenerator(
    ::pir::Builder& builder,
    const std::string& name,
    ::pir::AttributeMap attributes,
    ::pir::Type output_type) {
  ::pir::OperationArgument argument(builder.ir_context(), name);
  argument.AddOutput(std::move(output_type));
  for (auto& [key, value] : attributes)
    argument.AddAttribute(key, std::move(value));
  return builder.Build(std::move(argument))->result(0);
}

inline ::pir::Value MaterializePdIntArrayInput(
    ::pir::Builder& builder, const ::pir::Attribute& attribute) {
  const auto values = GetPdIntegerArray(attribute);
  const std::vector<int64_t> shape{static_cast<int64_t>(values.size())};
  auto* ctx = ::pir::IrContext::Instance();
  ::pir::AttributeMap attributes;
  attributes.emplace(
      "shape", MakePdAttribute(PdAttributeKind::kInt64Array, shape));
  attributes.emplace(
      "values", MakePdAttribute(PdAttributeKind::kScalarArray, values));
  attributes.emplace(
      "dtype",
      DataTypeAttribute::get(ctx, ::phi::DataType::INT64));
  attributes.emplace(
      "place",
      PlaceAttribute::get(ctx, ::phi::CPUPlace()));
  return InsertPdGenerator(
      builder,
      "pd_op.assign_value",
      std::move(attributes),
      ::pir::DenseTensorType::get(
          ctx,
          ::pir::Int64Type::get(ctx),
          ::phi::make_ddim(shape)));
}

inline ::pir::Value MaterializePdScalarInput(
    ::pir::Builder& builder, const ::pir::Attribute& attribute) {
  auto* ctx = ::pir::IrContext::Instance();
  ::pir::Attribute scalar_attr = attribute;
  if (!attribute.dyn_cast<ScalarAttribute>()) {
    if (const auto value = attribute.dyn_cast<::pir::Int32Attribute>())
      scalar_attr = ScalarAttribute::get(ctx, ::phi::Scalar(value.data()));
    else if (const auto value = attribute.dyn_cast<::pir::Int64Attribute>())
      scalar_attr = ScalarAttribute::get(ctx, ::phi::Scalar(value.data()));
    else if (const auto value = attribute.dyn_cast<::pir::FloatAttribute>())
      scalar_attr = ScalarAttribute::get(ctx, ::phi::Scalar(value.data()));
    else if (const auto value = attribute.dyn_cast<::pir::DoubleAttribute>())
      scalar_attr = ScalarAttribute::get(ctx, ::phi::Scalar(value.data()));
  }
  if (!scalar_attr)
    throw std::invalid_argument("PD mutable scalar is not a ScalarAttribute");
  const auto scalar_attribute = scalar_attr.dyn_cast<ScalarAttribute>();
  if (!scalar_attribute)
    throw std::invalid_argument("PD mutable scalar is not a ScalarAttribute");
  const auto scalar = scalar_attribute.data();
  const auto dtype = scalar.dtype() == ::phi::DataType::UNDEFINED
                         ? ::phi::DataType::FLOAT32
                         : scalar.dtype();
  ::pir::AttributeMap attributes;
  attributes.emplace(
      "shape",
      IntArrayAttribute::get(ctx, ::phi::IntArray(std::vector<int64_t>{})));
  attributes.emplace("value", scalar_attribute);
  attributes.emplace(
      "dtype", DataTypeAttribute::get(ctx, dtype));
  attributes.emplace(
      "place",
      PlaceAttribute::get(ctx, ::phi::CPUPlace()));
  return InsertPdGenerator(
      builder,
      "pd_op.full",
      std::move(attributes),
      ::pir::DenseTensorType::get(ctx, TransToIrDataType(dtype),
                                  ::phi::make_ddim({})));
}

inline ::pir::Value MaterializePdAttributeInput(
    ::pir::Builder& builder,
    const PdAttributeSpec& specification,
    const ::pir::Attribute& attribute) {
  if (specification.kind == PdAttributeKind::kScalar)
    return MaterializePdScalarInput(builder, attribute);
  if (specification.kind == PdAttributeKind::kIntArray ||
      specification.kind == PdAttributeKind::kInt32Array ||
      specification.kind == PdAttributeKind::kInt64Array) {
    return MaterializePdIntArrayInput(builder, attribute);
  }
  throw std::invalid_argument("unsupported PD mutable attribute kind");
}

#define PD_DEFINE_GENERIC_OP(op_type, op_name)                             \
  class op_type : public ::pir::Op<op_type,                               \
                                   ::paddle::dialect::InferMetaInterface,  \
                                   ::pir::InferSymbolicShapeInterface> {   \
   public:                                                                 \
    using Op::Op;                                                          \
    static const char* name() { return "pd_op." op_name; }                \
    static constexpr uint32_t attributes_num = 0;                         \
    static constexpr const char** attributes_name = nullptr;              \
    template <typename... Args>                                            \
    static void Build(::pir::Builder& builder,                            \
                      ::pir::OperationArgument& argument,                 \
                      const Args&... args) {                               \
      BuildPdOperation(builder, argument, args...);                       \
    }                                                                      \
    void VerifySig() {                                                     \
      if constexpr (std::string_view(op_name) == "assign_value")            \
        VerifyAssignValue(*operation());                                   \
    }                                                                      \
    static void InferMeta(::phi::InferMetaContext* infer_meta) {}          \
    static std::vector<::pir::Type> InferMeta(                             \
        const std::vector<::pir::Value>& input_values,                     \
        ::pir::AttributeMap* p_attributes) {                               \
      return paddle::dialect::InferMetaForOp(                              \
          name(), input_values, *p_attributes, p_attributes);              \
    }                                                                      \
    bool InferSymbolicShape(::pir::InferSymbolicShapeContext* ctx) {       \
      return paddle::dialect::RunInferSymbolicShape(operation(), ctx);    \
    }                                                                      \
    ::pir::Value out() const { return result(0); }                         \
    ::pir::Value x() const { return operand_source(0); }                   \
    ::pir::Value y() const { return operand_source(1); }                   \
    ::pir::Value input() const { return operand_source(0); }               \
    ::pir::Value axis() const { return operand_source(1); }                \
    ::pir::Value filter() const { return operand_source(1); }              \
  }

@@OP_LIST@@

#undef PD_DEFINE_GENERIC_OP

}  // namespace paddle::dialect

// The manual ops (manual_op.h), control-flow ops (control_flow_op.h) and the
// OpYamlInfo / InplaceTrait interfaces are bundled here (as the real upstream
// pd_op.h did) so consumers of pd_op.h can dyn_cast them. They are included
// after BuildPdOperation so their Build methods can use the generic machinery.
#include "paddle/fluid_meta/pir/dialect/operator/ir/manual_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/control_flow_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/trait/inplace.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/op_yaml_info.h"

@@TYPE_ID_DECLS@@

@@OP_XMACRO@@
"""

PD_TYPE_IDS_TEMPLATE = r"""// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// GENERATED by gen_generic_op.py from ops.yaml — do not edit.

#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"

@@TYPE_IDS@@
"""

CINN_OP_H_TEMPLATE = r"""// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// GENERATED by gen_generic_op.py from ops.yaml — do not edit.

#pragma once

#include <string_view>

#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"

namespace cinn::dialect {

inline const paddle::dialect::PdOpSchema& GetCinnOpSchema(
    std::string_view op_name) {
  using Kind = paddle::dialect::PdAttributeKind;
  static constexpr paddle::dialect::PdOpSchema schemas[] = {
@@OP_SCHEMAS@@
  };
  return paddle::dialect::LookupOpSchema(schemas, op_name);
}

inline std::vector<paddle::dialect::PdAttributeSpec> GetCinnAttributeSpecs(
    std::string_view op_name) {
  return GetCinnOpSchema(op_name).attributes;
}

inline bool GetCinnBooleanAttribute(const ::pir::OperationArgument& argument,
                                    std::string_view name,
                                    bool default_value = false) {
  const auto iterator = argument.attributes.find(std::string(name));
  if (iterator == argument.attributes.end()) return default_value;
  const auto attribute = iterator->second.dyn_cast<::pir::BoolAttribute>();
  if (!attribute)
    throw std::invalid_argument("CINN attribute is not boolean: " +
                                std::string(name));
  return attribute.data();
}

inline ::pir::DenseTensorType MakeCinnTensorType(
    const ::pir::DenseTensorType& source,
    ::pir::Type dtype,
    const std::vector<int64_t>& dimensions) {
  return ::pir::DenseTensorType::get(
      ::pir::IrContext::Instance(),
      dtype,
      ::phi::make_ddim(dimensions),
      source ? source.data_layout() : ::common::DataLayout::kNCHW,
      source ? source.lod() : std::vector<std::vector<std::size_t>>{},
      source ? source.offset() : 0);
}

inline ::pir::Type InferCinnOutputType(
    const ::pir::OperationArgument& argument) {
  const auto op_name = paddle::dialect::GetPdOpName(argument);
  const auto source = argument.inputs.empty()
                          ? ::pir::DenseTensorType()
                          : argument.inputs.front()
                                .type()
                                .dyn_cast<::pir::DenseTensorType>();
  ::pir::Type dtype = source ? source.dtype() : ::pir::Float32Type::get(::pir::IrContext::Instance());
  std::vector<int64_t> dimensions =
      source ? ::phi::vectorize(source.dims()) : std::vector<int64_t>{};

  if (const auto iterator = argument.attributes.find("dtype");
      iterator != argument.attributes.end() &&
      iterator->second.isa<paddle::dialect::DataTypeAttribute>()) {
    const auto requested =
        iterator->second.dyn_cast<paddle::dialect::DataTypeAttribute>().data();
    if (requested != ::phi::DataType::UNDEFINED)
      dtype = paddle::dialect::TransToIrDataType(requested);
  }

  const auto set_dimensions_from = [&](std::string_view name) {
    const auto iterator = argument.attributes.find(std::string(name));
    if (iterator == argument.attributes.end()) return false;
    dimensions = paddle::dialect::GetPdIntegerArray(iterator->second);
    return true;
  };
  if (op_name == "cinn_op.reshape" ||
      op_name == "cinn_op.uniform_random") {
    set_dimensions_from("shape");
  } else if (op_name == "cinn_op.broadcast") {
    set_dimensions_from("out_shape");
  } else if (op_name == "cinn_op.arange") {
    dimensions = {-1};
  } else if (op_name == "cinn_op.isclose") {
    dtype = ::pir::BoolType::get(::pir::IrContext::Instance());
  } else if (op_name == "cinn_op.gather" && source &&
             argument.inputs.size() > 1) {
    const auto index = argument.inputs[1]
                           .type()
                           .dyn_cast<::pir::DenseTensorType>();
    const auto axis_iterator = argument.attributes.find("axis");
    if (index && axis_iterator != argument.attributes.end()) {
      auto axis = static_cast<int64_t>(
          axis_iterator->second.dyn_cast<::pir::Int32Attribute>().data());
      if (axis < 0) axis += static_cast<int64_t>(dimensions.size());
      if (axis >= 0 && axis < static_cast<int64_t>(dimensions.size())) {
        const auto index_dimensions = ::phi::vectorize(index.dims());
        dimensions.erase(dimensions.begin() + axis);
        dimensions.insert(dimensions.begin() + axis,
                          index_dimensions.begin(),
                          index_dimensions.end());
      }
    }
  } else if ((op_name == "cinn_op.argmax" ||
              op_name == "cinn_op.argmin" ||
              op_name.rfind("cinn_op.reduce_", 0) == 0) &&
             source) {
    const auto axis_iterator = argument.attributes.find("axis");
    if (axis_iterator != argument.attributes.end()) {
      auto axes = paddle::dialect::GetPdIntegerArray(axis_iterator->second);
      for (auto& axis : axes) {
        if (axis < 0) axis += static_cast<int64_t>(dimensions.size());
      }
      const bool keep_dimensions =
          GetCinnBooleanAttribute(argument, "keepdim");
      if (keep_dimensions) {
        for (const auto axis : axes) {
          if (axis >= 0 && axis < static_cast<int64_t>(dimensions.size()))
            dimensions[static_cast<std::size_t>(axis)] = 1;
        }
      } else {
        std::sort(axes.rbegin(), axes.rend());
        axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
        for (const auto axis : axes) {
          if (axis >= 0 && axis < static_cast<int64_t>(dimensions.size()))
            dimensions.erase(dimensions.begin() + axis);
        }
      }
    }
    if (op_name == "cinn_op.argmax" ||
        op_name == "cinn_op.argmin") {
      const auto dtype_iterator = argument.attributes.find("dtype");
      if (dtype_iterator == argument.attributes.end())
        dtype = ::pir::Int64Type::get(::pir::IrContext::Instance());
    }
  }
  return MakeCinnTensorType(source, dtype, dimensions);
}

inline void AddCinnDefaultAttributes(::pir::OperationArgument& argument) {
  const auto op_name = paddle::dialect::GetPdOpName(argument);
  const auto add_if_missing = [&](const std::string& name,
                                  ::pir::Attribute attribute) {
    if (!argument.attributes.count(name) != 0)
      argument.AddAttribute(name, std::move(attribute));
  };
  const auto boolean = [](bool value) {
    return ::pir::BoolAttribute::get(::pir::IrContext::Instance(), value);
  };
  const auto integer = [](int32_t value) {
    return ::pir::Int32Attribute::get(::pir::IrContext::Instance(), value);
  };
  const auto floating_point = [](float value) {
    return ::pir::FloatAttribute::get(::pir::IrContext::Instance(), value);
  };
  const auto dtype = [](::phi::DataType value) {
    return paddle::dialect::DataTypeAttribute::get(
        ::pir::IrContext::Instance(), value);
  };

  if (op_name == "cinn_op.arange" ||
      op_name == "cinn_op.argmax" ||
      op_name == "cinn_op.argmin") {
    add_if_missing("dtype", dtype(::phi::DataType::INT64));
  }
  if (op_name == "cinn_op.argmax" ||
      op_name == "cinn_op.argmin") {
    add_if_missing("keepdim", boolean(false));
  } else if (op_name == "cinn_op.isclose") {
    add_if_missing("rtol", floating_point(1e-5f));
    add_if_missing("atol", floating_point(1e-8f));
    add_if_missing("equal_nan", boolean(false));
  } else if (op_name == "cinn_op.scale") {
    add_if_missing("scale", floating_point(1.0f));
    add_if_missing("bias", floating_point(0.0f));
    add_if_missing("bias_after_scale", boolean(true));
  } else if (op_name == "cinn_op.reduce_sum") {
    add_if_missing("dtype", dtype(::phi::DataType::UNDEFINED));
  } else if (op_name == "cinn_op.uniform_random") {
    add_if_missing("diag_num", integer(0));
    add_if_missing("diag_step", integer(0));
    add_if_missing("diag_val", floating_point(1.0f));
    add_if_missing(
        "place",
        paddle::dialect::PlaceAttribute::get(::pir::IrContext::Instance(),
                                             ::phi::Place()));
  }
}

template <typename... Args>
inline void BuildCinnOperation(::pir::Builder& builder,
                               ::pir::OperationArgument& argument,
                               const Args&... args) {
  const auto op_name = paddle::dialect::GetPdOpName(argument);
  paddle::dialect::PdBuildState state{builder, argument, op_name,
                                      GetCinnOpSchema(op_name)};
  (paddle::dialect::CollectPdBuildArgument(state, args), ...);
  AddCinnDefaultAttributes(argument);
  if (argument.output_types.empty())
    argument.AddOutput(InferCinnOutputType(argument));
}

#define CINN_DEFINE_GENERATED_OP(op_type, op_name)                         \
  class op_type : public ::pir::Op<op_type> {                             \
   public:                                                                 \
    using Op::Op;                                                          \
    static const char* name() { return "cinn_op." op_name; }              \
    static constexpr uint32_t attributes_num = 0;                         \
    static constexpr const char** attributes_name = nullptr;              \
    template <typename... Args>                                            \
    static void Build(::pir::Builder& builder,                            \
                      ::pir::OperationArgument& argument,                 \
                      const Args&... args) {                               \
      BuildCinnOperation(builder, argument, args...);                      \
    }                                                                      \
    ::pir::Value out() const { return result(0); }                         \
    ::pir::Value x() const { return operand_source(0); }                   \
    ::pir::Value y() const { return operand_source(1); }                   \
  }

@@OP_LIST@@

#undef CINN_DEFINE_GENERATED_OP

}  // namespace cinn::dialect

@@TYPE_ID_DECLS@@
"""


def render(template, **subs):
    for key, value in subs.items():
        template = template.replace("@@" + key + "@@", value)
    return template


def main():
    here = pathlib.Path(__file__).resolve().parent
    paddle_root = here.parents[4]  # .../ir -> operator -> dialect -> pir -> fluid_meta -> paddle

    pd_yaml = here / "ops.yaml"
    cinn_yaml = paddle_root / "cinn" / "hlir" / "dialect" / "operator" / "ir" / "ops.yaml"

    pd_ops = load_ops(pd_yaml)
    pd_h = render(
        PD_OP_H_TEMPLATE,
        OP_SCHEMAS=gen_op_schemas(pd_ops, "pd_op"),
        OP_LIST=gen_op_list(pd_ops, "PD_DEFINE_GENERIC_OP", "pd_op."),
        TYPE_ID_DECLS=gen_decl_type_ids(pd_ops, "paddle::dialect"),
        OP_XMACRO=gen_op_xmacro(pd_ops),
    )
    (here / "pd_op.h").write_text(pd_h, encoding="utf-8")

    pd_type_ids = render(
        PD_TYPE_IDS_TEMPLATE,
        TYPE_IDS=gen_type_ids(pd_ops, "paddle::dialect"),
    )
    (here / "pd_op_type_ids.cc").write_text(pd_type_ids, encoding="utf-8")

    cinn_ops = load_ops(cinn_yaml)
    cinn_dir = cinn_yaml.parent
    cinn_h = render(
        CINN_OP_H_TEMPLATE,
        OP_SCHEMAS=gen_op_schemas(cinn_ops, "cinn_op"),
        OP_LIST=gen_op_list(cinn_ops, "CINN_DEFINE_GENERATED_OP", "cinn_op."),
        TYPE_ID_DECLS=gen_decl_type_ids(cinn_ops, "cinn::dialect"),
    )
    (cinn_dir / "cinn_op.h").write_text(cinn_h, encoding="utf-8")

    cinn_type_ids = render(
        PD_TYPE_IDS_TEMPLATE.replace('paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h', 'paddle/cinn/hlir/dialect/operator/ir/cinn_op.h'),
        TYPE_IDS=gen_type_ids(cinn_ops, "cinn::dialect"),
    )
    (cinn_dir / "cinn_op_type_ids.cc").write_text(cinn_type_ids, encoding="utf-8")

    print("wrote", here / "pd_op.h")
    print("wrote", here / "pd_op_type_ids.cc")
    print("wrote", cinn_dir / "cinn_op.h")
    print("wrote", cinn_dir / "cinn_op_type_ids.cc")


if __name__ == "__main__":
    sys.exit(main())
