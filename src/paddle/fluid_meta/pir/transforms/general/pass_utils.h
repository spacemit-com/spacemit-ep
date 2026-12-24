// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Shared helpers for the frontend optimization passes.

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/value.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"

namespace spacemit::framework { class SpineNode; }

namespace pir {

// Diagnostic provenance is non-semantic and must not affect matcher attribute
// schemas or CSE. The source graph owns this pointer for the program lifetime.
inline constexpr char kSourceNodeProperty[] = "spine.source_node";
inline void SetSource(Operation & op, ::spacemit::framework::SpineNode & node) {
    for (auto value : op.results()) value.set_property(kSourceNodeProperty, {&node, [](void *) {}});
}

inline const ::spacemit::framework::SpineNode * SourceOf(const Operation & op) {
    for (uint32_t i = 0; i < op.num_results(); ++i) {
        if (auto * source = op.result(i).property(kSourceNodeProperty))
            return static_cast<const ::spacemit::framework::SpineNode *>(source);
    }
    return nullptr;
}

inline void CopySourceProvenance(::pir::Value from, ::pir::Value to) {
    if (from && to && to.defining_op() && !to.property(kSourceNodeProperty)) {
        if (auto * source = from.property(kSourceNodeProperty)) {
            to.set_property(kSourceNodeProperty, { source, [](void *) {} });
        }
    }
}

inline void CopySymbolicShape(::pir::Value from, ::pir::Value to) {
    if (!from || !to || from == to) {
        return;
    }
    auto * op      = from.defining_op() ? from.defining_op() : to.defining_op();
    auto * program = op ? op->GetParentProgram() : nullptr;
    if (program == nullptr) {
        return;
    }
    auto & shape_analysis = ::pir::ShapeAnalysisManager::Instance().Get(program);
    if (shape_analysis.TryGetShapeOrDataForValue(from) != nullptr) {
        shape_analysis.ShareShapeOrData(from, to);
    }
}

/// Replace all uses of `from` with `to` and re-point any graph output that
/// referenced `from`. `outputs` is the optimizer's graph-output list (may be
/// nullptr when the pass runs without one); `Value::ReplaceAllUsesWith` only
/// rewires IR uses, so the external output handles must be updated here to keep
/// them consistent with the rewritten graph — otherwise a later pass (DCE)
/// seeded from those handles sees a dangling value and erases the whole graph.
inline void ReplaceValueAndOutputs(::pir::Value            from,
                                   ::pir::Value            to,
                                   std::vector<::pir::Value> * outputs) {
    CopySourceProvenance(from, to);
    CopySymbolicShape(from, to);
    from.ReplaceAllUsesWith(to);
    if (outputs != nullptr) {
        for (auto & v : *outputs) {
            if (v == from) {
                v = to;
            }
        }
    }
}

/// A dimension is dynamic when it is negative (Paddle uses -1; the Spine
/// graph uses kSpineDynamicDim == INT64_MIN).
inline bool IsDynamicDim(int64_t dim) {
    return dim < 0;
}

inline ::pir::DenseTensorType AsTensorType(::pir::Value v) {
    return v.type().dyn_cast<::pir::DenseTensorType>();
}

inline std::vector<int64_t> ValueDims(::pir::Value v) {
    auto dt = AsTensorType(v);
    return dt ? ::common::vectorize(dt.dims()) : std::vector<int64_t>{};
}

inline ::pir::Type ValueDtype(::pir::Value v) {
    auto dt = AsTensorType(v);
    return dt ? dt.dtype() : ::pir::Type();
}

inline ::pir::DenseTensorType MakeTensorType(::pir::IrContext *           ctx,
                                             ::pir::Type                  dtype,
                                             const std::vector<int64_t> & dims) {
    return ::pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(dims));
}

/// Imported and builder-created PIR can use different widths for the same integer.
inline std::optional<int64_t> ReadIntegerAttr(::pir::Attribute attr) {
    if (auto value = attr.dyn_cast<::pir::Int64Attribute>()) return value.data();
    if (auto value = attr.dyn_cast<::pir::Int32Attribute>()) return value.data();
    return std::nullopt;
}

inline std::optional<std::vector<int64_t>> ReadIntegerArrayAttr(::pir::Attribute attr) {
    if (auto values = attr.dyn_cast<::paddle::dialect::IntArrayAttribute>()) return values.data().GetData();
    const auto arr = attr.dyn_cast<::pir::ArrayAttribute>();
    if (!arr) {
        return std::nullopt;
    }
    std::vector<int64_t> out;
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        const auto value = ReadIntegerAttr(arr.at(i));
        if (!value) return std::nullopt;
        out.push_back(*value);
    }
    return out;
}

/// Read an integer array; an absent attribute returns an empty vector.
inline std::vector<int64_t> IntArrayAttr(::pir::Operation * op, const std::string & key) {
    const auto attr = op->attribute(key);
    if (!attr) return {};
    if (auto values = ReadIntegerArrayAttr(attr)) return std::move(*values);
    throw std::invalid_argument(op->name() + " attribute " + key + " must be an integer array");
}

/// Read an integer scalar attribute; returns `default_value` only when absent.
inline int64_t IntAttr(::pir::Operation * op, const std::string & key, int64_t default_value = 0) {
    const auto attr = op->attribute(key);
    if (!attr) {
        return default_value;
    }
    if (const auto value = ReadIntegerAttr(attr)) return *value;
    throw std::invalid_argument(op->name() + " attribute " + key + " must be an integer");
}

}  // namespace pir
