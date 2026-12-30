// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/attention_layout_pass.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <unordered_set>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/glu_fusion_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

using static_tensor::Dims;
using SymDims = std::vector<symbol::DimExpr>;

bool HasPositiveOrDynamicDims(const Dims & dims, bool * is_dynamic = nullptr) {
    bool    dyn         = false;
    int64_t static_prod = 1;
    for (int64_t d : dims) {
        if (d == 0) {
            return false;
        }
        if (d < 0) {
            dyn = true;
            continue;
        }
        if (static_prod > std::numeric_limits<int64_t>::max() / d) {
            return false;
        }
        static_prod *= d;
    }
    if (is_dynamic != nullptr) {
        *is_dynamic = dyn;
    }
    return true;
}

bool ReadSymbolicShape(ShapeConstraintIRAnalysis * analysis, Value value, SymDims * out) {
    if (analysis == nullptr || !value) {
        return false;
    }
    const auto type = AsTensorType(value);
    if (!type || type.dims().size() < 0) {
        return false;
    }
    const Dims dims = ValueDims(value);
    try {
        const auto & entry = analysis->GetShapeOrDataForValue(value);
        if (!entry.isa<symbol::TensorShapeOrDataDimExprs>()) {
            return false;
        }
        const auto & shape = entry.shape();
        if (shape.size() != dims.size()) {
            return false;
        }
        for (size_t i = 0; i < dims.size(); ++i) {
            if (dims[i] >= 0 && !analysis->IsEqual(shape[i], symbol::DimExpr{ dims[i] })) {
                return false;
            }
        }
        *out = shape;
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

bool SameSymbolicDims(ShapeConstraintIRAnalysis * analysis, const SymDims & lhs, const SymDims & rhs) {
    if (analysis == nullptr || lhs.size() != rhs.size()) {
        return false;
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (!analysis->IsEqual(lhs[i], rhs[i])) {
            return false;
        }
    }
    return true;
}

bool AnyResultExported(Operation * op, const std::vector<Value> * outputs) {
    for (uint32_t i = 0; i < op->num_results(); ++i) {
        if (static_tensor::Exported(op->result(i), outputs)) {
            return true;
        }
    }
    return false;
}

bool EraseIfDead(Operation * op, const std::vector<Value> * outputs) {
    if (op != nullptr && op->GetParent() != nullptr && op->use_empty() && !AnyResultExported(op, outputs)) {
        op->Erase();
        return true;
    }
    return false;
}

bool PlainSplitAttributes(const Operation * op) {
    for (const auto & [name, attr] : op->attributes()) {
        if (glu_detail::IsNonSemanticAttr(name)) {
            continue;
        }
        if (name != "axis" && name != "split" && name != "sections" && name != "num" && name != "num_outputs" &&
            name != "num_or_sections") {
            return false;
        }
    }
    return true;
}

bool ProvenReshape(Operation * op, const TensorDataContext * constants, bool allow_dynamic) {
    if (!allow_dynamic) {
        return static_tensor::Reshape(op, constants);
    }
    if (!IsNamed(op, "pd_op.reshape") || op->num_results() != 1 || op->num_operands() < 1) {
        return false;
    }
    const auto src_type = AsTensorType(op->operand_source(0));
    const auto dst_type = AsTensorType(op->result(0));
    if (!src_type || !dst_type || src_type.dims().size() < 0 || dst_type.dims().size() < 0) {
        return false;
    }
    const auto input  = ValueDims(op->operand_source(0));
    const auto output = ValueDims(op->result(0));
    if (ValueDtype(op->operand_source(0)) != ValueDtype(op->result(0))) {
        return false;
    }
    const auto shape_attr = op->attribute("shape");
    auto       target     = ReadIntegerArrayAttr(shape_attr);
    if (shape_attr && !target) {
        return false;
    }
    if (op->num_operands() > 1 && op->operand_source(1)) {
        Dims values;
        if (!static_tensor::Integers(op->operand_source(1), constants, &values) || (target && *target != values)) {
            return false;
        }
        target = std::move(values);
    }
    if (!target || target->size() != output.size()) {
        return false;
    }
    const auto attr      = op->attribute("allowzero");
    const auto allowzero = !attr ? std::optional<int64_t>{ 0 } :
                           attr.isa<BoolAttribute>() ?
                                   std::optional<int64_t>{ attr.dyn_cast<BoolAttribute>().data() } :
                                   ReadIntegerAttr(attr);
    if (allowzero != 0 && allowzero != 1) {
        return false;
    }
    if (!HasPositiveOrDynamicDims(input) || !HasPositiveOrDynamicDims(output)) {
        return false;
    }
    phi::MetaTensor source, inferred;
    source.set_dims(src_type.dims());
    try {
        phi::ReshapeInferMeta(source, *target, &inferred, *allowzero != 0);
    } catch (const std::invalid_argument &) {
        return false;
    } catch (const std::overflow_error &) {
        return false;
    }
    return inferred.dims() == dst_type.dims();
}

bool ReadPermutation(Operation *                 op,
                     Dims *                      perm,
                     bool                        allow_dynamic,
                     ShapeConstraintIRAnalysis * shape_analysis) {
    if (!allow_dynamic) {
        return static_tensor::Permutation(op, perm);
    }
    if (!IsNamed(op, "pd_op.transpose") || op->num_operands() != 1 || op->num_results() != 1) {
        return false;
    }
    const auto src_type = AsTensorType(op->operand_source(0));
    const auto dst_type = AsTensorType(op->result(0));
    if (!src_type || !dst_type || src_type.dims().size() < 0 || dst_type.dims().size() < 0) {
        return false;
    }
    const auto input  = ValueDims(op->operand_source(0));
    const auto output = ValueDims(op->result(0));
    bool       is_dyn = false;
    if (!HasPositiveOrDynamicDims(input, &is_dyn) || !HasPositiveOrDynamicDims(output) ||
        ValueDtype(op->operand_source(0)) != ValueDtype(op->result(0))) {
        return false;
    }
    auto permutation = ReadIntegerArrayAttr(op->attribute("perm"));
    if (!permutation) {
        return false;
    }
    *perm = std::move(*permutation);
    if (perm->size() != input.size() || output.size() != input.size()) {
        return false;
    }
    std::vector<bool> seen(input.size(), false);
    for (size_t i = 0; i < perm->size(); ++i) {
        const auto axis = (*perm)[i];
        if (axis < 0 || axis >= static_cast<int64_t>(input.size()) || seen[static_cast<size_t>(axis)] ||
            output[i] != input[static_cast<size_t>(axis)]) {
            return false;
        }
        seen[static_cast<size_t>(axis)] = true;
    }
    if (is_dyn) {
        SymDims sym_in, sym_out;
        if (!ReadSymbolicShape(shape_analysis, op->operand_source(0), &sym_in) ||
            !ReadSymbolicShape(shape_analysis, op->result(0), &sym_out)) {
            return false;
        }
        for (size_t i = 0; i < perm->size(); ++i) {
            if (!shape_analysis->IsEqual(sym_out[i], sym_in[static_cast<size_t>((*perm)[i])])) {
                return false;
            }
        }
    }
    return true;
}

bool ReadSplitSections(Operation *                 split,
                       int64_t                     expected_axis,
                       const TensorDataContext *   constants,
                       bool                        allow_dynamic,
                       ShapeConstraintIRAnalysis * shape_analysis,
                       Dims *                      sections) {
    if (!allow_dynamic) {
        return static_tensor::Sections(split, expected_axis, constants, sections);
    }
    if (!IsNamed(split, "pd_op.split") || split->num_operands() < 1 || split->num_results() < 2) {
        return false;
    }
    const auto input = split->operand_source(0);
    if (!input || !AsTensorType(input)) {
        return false;
    }
    const auto shape  = ValueDims(input);
    bool       is_dyn = false;
    if (shape.size() < 2 || expected_axis < 0 || expected_axis >= static_cast<int64_t>(shape.size()) ||
        shape[static_cast<size_t>(expected_axis)] <= 0 || !HasPositiveOrDynamicDims(shape, &is_dyn)) {
        return false;
    }
    const auto axis_attr = split->attribute("axis");
    const auto axis      = axis_attr ? ReadIntegerAttr(axis_attr) : std::optional<int64_t>{ 0 };
    if (axis != expected_axis && axis != expected_axis - static_cast<int64_t>(shape.size())) {
        return false;
    }
    const auto split_attr = split->attribute("split");
    if (!split_attr && (split->HasAttribute("sections") || split->HasAttribute("num_or_sections"))) {
        return false;
    }
    if (const auto num_attr = split->attribute("num")) {
        if (ReadIntegerAttr(num_attr) != static_cast<int64_t>(split->num_results())) {
            return false;
        }
    }
    if (split_attr) {
        auto values = ReadIntegerArrayAttr(split_attr);
        if (!values) {
            return false;
        }
        *sections = std::move(*values);
    } else {
        sections->clear();
    }
    if (split->num_operands() > 1 && split->operand_source(1)) {
        Dims operand_sections;
        if (!static_tensor::Integers(split->operand_source(1), constants, &operand_sections) ||
            (split_attr && *sections != operand_sections)) {
            return false;
        }
        *sections = std::move(operand_sections);
    }
    if (sections->empty() && (split_attr || (split->num_operands() > 1 && split->operand_source(1)))) {
        return false;
    }
    phi::MetaTensor source;
    source.set_dims(AsTensorType(input).dims());
    std::vector<phi::TensorMeta> inferred(split->num_results());
    try {
        phi::SplitInferMeta(source, *sections, expected_axis, &inferred, split->HasAttribute("num_outputs"));
    } catch (const std::invalid_argument &) {
        return false;
    }
    SymDims sym_in;
    if (is_dyn && !ReadSymbolicShape(shape_analysis, input, &sym_in)) {
        return false;
    }
    sections->clear();
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        const Value res  = split->result(i);
        const auto  type = AsTensorType(res);
        if (!type || type.dims() != inferred[i].dims || type.dtype() != ValueDtype(input) ||
            type.dims()[static_cast<int>(expected_axis)] <= 0) {
            return false;
        }
        if (is_dyn) {
            SymDims sym_out;
            if (!ReadSymbolicShape(shape_analysis, res, &sym_out)) {
                return false;
            }
            for (size_t j = 0; j < shape.size(); ++j) {
                if (j == static_cast<size_t>(expected_axis)) {
                    continue;
                }
                if (!shape_analysis->IsEqual(sym_out[j], sym_in[j])) {
                    return false;
                }
            }
        }
        sections->push_back(type.dims()[static_cast<int>(expected_axis)]);
    }
    return true;
}

bool ProvenSqueeze(Operation *                 op,
                   const Dims &                expected_out,
                   bool                        allow_dynamic,
                   ShapeConstraintIRAnalysis * shape_analysis,
                   const SymDims *             expected_sym_out) {
    if (!IsNamed(op, "pd_op.squeeze") || op->num_operands() != 1 || op->num_results() != 1) {
        return false;
    }
    const Value src = op->operand_source(0);
    const Value dst = op->result(0);
    if (!src || !dst || ValueDtype(src) != ValueDtype(dst) || ValueDims(dst) != expected_out) {
        return false;
    }
    const Dims src_dims = ValueDims(src);
    bool       is_dyn   = false;
    if (!HasPositiveOrDynamicDims(src_dims, &is_dyn) || !HasPositiveOrDynamicDims(expected_out)) {
        return false;
    }
    if (!allow_dynamic && is_dyn) {
        return false;
    }
    if (is_dyn) {
        // Dynamic Squeeze must explicitly list statically-unit axes (verified in
        // both declared type and symbolic input shape) so we never drop a
        // runtime dim==1 assertion or squeeze a dynamic axis that becomes 1.
        SymDims sym_src;
        if (!ReadSymbolicShape(shape_analysis, src, &sym_src) || sym_src.size() != src_dims.size()) {
            return false;
        }
        const auto axes_attr = op->HasAttribute("axis") ? op->attribute("axis") : op->attribute("axes");
        const auto axes      = ReadIntegerArrayAttr(axes_attr);
        if (!axes || axes->empty()) {
            return false;
        }
        const int64_t rank = static_cast<int64_t>(src_dims.size());
        for (int64_t axis : *axes) {
            if (axis < 0) {
                axis += rank;
            }
            if (axis < 0 || axis >= rank || src_dims[static_cast<size_t>(axis)] != 1 ||
                !sym_src[static_cast<size_t>(axis)].isa<int64_t>() ||
                sym_src[static_cast<size_t>(axis)].Get<int64_t>() != 1) {
                return false;
            }
        }
    }
    try {
        const auto inferred = paddle::dialect::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
        if (inferred.size() != 1 || inferred.front() != dst.type()) {
            return false;
        }
    } catch (const std::invalid_argument &) {
        return false;
    }
    if (is_dyn) {
        SymDims sym_dst;
        if (expected_sym_out == nullptr || !ReadSymbolicShape(shape_analysis, dst, &sym_dst) ||
            !SameSymbolicDims(shape_analysis, sym_dst, *expected_sym_out)) {
            return false;
        }
    }
    return true;
}

bool IsUnitAxisOnlyTranspose(Operation *                 op,
                             const Dims &                in_dims,
                             bool                        allow_dynamic,
                             ShapeConstraintIRAnalysis * shape_analysis) {
    Dims perm;
    if (!ReadPermutation(op, &perm, allow_dynamic, shape_analysis) || perm.size() != in_dims.size()) {
        return false;
    }
    int64_t prev_nonunit = -1;
    for (int64_t axis : perm) {
        if (axis < 0 || axis >= static_cast<int64_t>(in_dims.size())) {
            return false;
        }
        if (in_dims[static_cast<size_t>(axis)] != 1) {
            if (axis <= prev_nonunit) {
                return false;
            }
            prev_nonunit = axis;
        }
    }
    return true;
}

bool ProvenUnsqueezeAxis0(Operation *                 op,
                          const Dims &                expected_in,
                          bool                        allow_dynamic,
                          ShapeConstraintIRAnalysis * shape_analysis,
                          const SymDims *             expected_sym_in) {
    if (!IsNamed(op, "pd_op.unsqueeze") || op->num_operands() != 1 || op->num_results() != 1) {
        return false;
    }
    const Value src = op->operand_source(0);
    const Value dst = op->result(0);
    if (!src || !dst || ValueDtype(src) != ValueDtype(dst) || ValueDims(src) != expected_in) {
        return false;
    }
    bool is_dyn = false;
    if (!HasPositiveOrDynamicDims(expected_in, &is_dyn)) {
        return false;
    }
    if (!allow_dynamic && is_dyn) {
        return false;
    }
    const Dims dst_dims = ValueDims(dst);
    if (dst_dims.size() != expected_in.size() + 1 || dst_dims[0] != 1 ||
        !std::equal(expected_in.begin(), expected_in.end(), dst_dims.begin() + 1)) {
        return false;
    }
    try {
        const auto inferred = paddle::dialect::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
        if (inferred.size() != 1 || inferred.front() != dst.type()) {
            return false;
        }
    } catch (const std::invalid_argument &) {
        return false;
    }
    if (is_dyn) {
        SymDims sym_src, sym_dst;
        if (expected_sym_in == nullptr || !ReadSymbolicShape(shape_analysis, src, &sym_src) ||
            !ReadSymbolicShape(shape_analysis, dst, &sym_dst) ||
            !SameSymbolicDims(shape_analysis, sym_src, *expected_sym_in) ||
            !shape_analysis->IsEqual(sym_dst[0], symbol::DimExpr{ 1 })) {
            return false;
        }
        for (size_t i = 0; i < sym_src.size(); ++i) {
            if (!shape_analysis->IsEqual(sym_dst[i + 1], sym_src[i])) {
                return false;
            }
        }
    }
    return true;
}

// Compute a valid `pd_op.reshape` `shape` attribute (with allowzero=false) that
// maps `(src_dims, src_sym)` to `(dst_dims, dst_sym)` for every accepted runtime
// shape, using `0` to copy aligned dynamic axes and at most one `-1`.
bool BuildReshapeShapeAttr(const Dims &                src_dims,
                           const SymDims *             src_sym,
                           const Dims &                dst_dims,
                           const SymDims *             dst_sym,
                           ShapeConstraintIRAnalysis * shape_analysis,
                           Dims *                      out_shape_attr) {
    bool src_dyn = false;
    bool dst_dyn = false;
    if (!HasPositiveOrDynamicDims(src_dims, &src_dyn) || !HasPositiveOrDynamicDims(dst_dims, &dst_dyn)) {
        return false;
    }
    Dims attr(dst_dims.size());
    if (!src_dyn && !dst_dyn) {
        attr = dst_dims;
        phi::MetaTensor source, inferred;
        source.set_dims(::common::make_ddim(src_dims));
        try {
            phi::ReshapeInferMeta(source, attr, &inferred, /*allow_zero=*/false);
        } catch (const std::invalid_argument &) {
            return false;
        } catch (const std::overflow_error &) {
            return false;
        }
        if (inferred.dims() != ::common::make_ddim(dst_dims)) {
            return false;
        }
        *out_shape_attr = std::move(attr);
        return true;
    }

    if (shape_analysis == nullptr || src_sym == nullptr || dst_sym == nullptr || src_sym->size() != src_dims.size() ||
        dst_sym->size() != dst_dims.size()) {
        return false;
    }
    std::vector<bool> copied(dst_dims.size(), false);
    int64_t           inferred_idx = -1;
    for (size_t i = 0; i < dst_dims.size(); ++i) {
        if (dst_dims[i] > 0) {
            attr[i] = dst_dims[i];
            continue;
        }
        if (i < src_dims.size() && shape_analysis->IsEqual((*src_sym)[i], (*dst_sym)[i])) {
            attr[i]   = 0;
            copied[i] = true;
            continue;
        }
        if (inferred_idx >= 0) {
            return false;
        }
        inferred_idx = static_cast<int64_t>(i);
        attr[i]      = -1;
    }

    phi::MetaTensor source, inferred;
    source.set_dims(::common::make_ddim(src_dims));
    try {
        phi::ReshapeInferMeta(source, attr, &inferred, /*allow_zero=*/false);
    } catch (const std::invalid_argument &) {
        return false;
    } catch (const std::overflow_error &) {
        return false;
    }
    if (inferred.dims() != ::common::make_ddim(dst_dims)) {
        return false;
    }

    symbol::DimExpr numerator{ 1 };
    symbol::DimExpr denominator{ 1 };
    for (size_t i = 0; i < src_sym->size(); ++i) {
        if (i >= copied.size() || !copied[i]) {
            numerator = numerator * (*src_sym)[i];
        }
    }
    for (size_t j = 0; j < dst_sym->size(); ++j) {
        if (static_cast<int64_t>(j) != inferred_idx && !copied[j]) {
            denominator = denominator * (*dst_sym)[j];
        }
    }
    if (inferred_idx >= 0) {
        const auto & expected_inferred = (*dst_sym)[static_cast<size_t>(inferred_idx)];
        if (!shape_analysis->IsEqual(numerator, expected_inferred * denominator) &&
            !(denominator != symbol::DimExpr{ 0 } &&
              shape_analysis->IsEqual(numerator / denominator, expected_inferred))) {
            return false;
        }
    } else if (!shape_analysis->IsEqual(numerator, denominator)) {
        return false;
    }

    *out_shape_attr = std::move(attr);
    return true;
}

Operation * EmitReshapeBefore(Operation *             anchor,
                              Block &                 block,
                              Value                   input,
                              const Dims &            shape_attr_vals,
                              const Dims &            result_dims,
                              const DenseTensorType & like_type) {
    auto *                 ctx = anchor->ir_context();
    std::vector<Attribute> shape_attrs;
    shape_attrs.reserve(shape_attr_vals.size());
    for (int64_t d : shape_attr_vals) {
        shape_attrs.push_back(Int64Attribute::get(ctx, d));
    }
    const auto out_type = DenseTensorType::get(ctx, like_type.dtype(), ::common::make_ddim(result_dims),
                                               like_type.data_layout(), like_type.lod(), like_type.offset());
    return CreateOpBefore(anchor, block, "pd_op.reshape",
                          {
                              input
    },
                          { { "shape", ArrayAttribute::get(ctx, shape_attrs) } }, out_type);
}

// -----------------------------------------------------------------------------
// Rule 1: QKV Reshape -> [Transpose] -> Split -> [unit-Transpose] -> Squeeze/Reshape
//         ==>  Split(x, axis=-1, sections=[inner_size, ...]) -> Reshape
// Supports both:
//   (A) Reshape([...prefix..., N, ...inner...]) -> Transpose(N -> axis 0)
//       -> Split(axis=0, [1,...,1])
//   (B) Reshape([...prefix..., N, ...inner...]) -> Split(axis=prefix_len, [1,...,1])
// Supports dynamic prefix dimensions when ShapeConstraintIRAnalysis proves
// symbolic dimension equality across Reshape / Transpose / Split / branch views.
// -----------------------------------------------------------------------------
bool TryRewriteQkvSplit(Operation *                 split,
                        Block &                     block,
                        std::vector<Value> *        outputs,
                        const TensorDataContext *   constants,
                        ShapeConstraintIRAnalysis * shape_analysis) {
    if (!IsNamed(split, "pd_op.split") || split->GetParent() != &block || split->num_results() < 2 ||
        !PlainSplitAttributes(split)) {
        return false;
    }
    const int64_t N = static_cast<int64_t>(split->num_results());
    for (uint32_t i = 0; i < split->num_results(); ++i) {
        if (static_tensor::Exported(split->result(i), outputs)) {
            return false;
        }
    }

    const Value split_in = split->operand_source(0);
    if (!split_in || !static_tensor::Private(split_in, outputs)) {
        return false;
    }
    auto * producer = split_in.defining_op();
    if (!producer || producer->GetParent() != &block) {
        return false;
    }

    Operation * transpose = nullptr;
    Operation * reshape1  = nullptr;
    Dims        perm;
    if (ReadPermutation(producer, &perm, /*allow_dynamic=*/true, shape_analysis)) {
        Dims sections;
        if (!ReadSplitSections(split, /*expected_axis=*/0, constants, /*allow_dynamic=*/true, shape_analysis,
                               &sections)) {
            return false;
        }
        for (int64_t s : sections) {
            if (s != 1) {
                return false;
            }
        }
        transpose          = producer;
        const Value r1_out = transpose->operand_source(0);
        if (!r1_out || !static_tensor::Private(r1_out, outputs)) {
            return false;
        }
        reshape1 = r1_out.defining_op();
    } else {
        reshape1 = producer;
    }

    if (!reshape1 || reshape1->GetParent() != &block || !ProvenReshape(reshape1, constants, /*allow_dynamic=*/true) ||
        paddle::dialect::GetReshapeResultRoles(reshape1).has_value()) {
        return false;
    }

    const Value x      = reshape1->operand_source(0);
    const auto  x_type = AsTensorType(x);
    if (!x_type) {
        return false;
    }
    const Dims x_dims  = ValueDims(x);
    const Dims r1_dims = ValueDims(reshape1->result(0));
    bool       x_dyn   = false;
    bool       r1_dyn  = false;
    if (x_dims.size() < 2 || r1_dims.size() <= x_dims.size() || !HasPositiveOrDynamicDims(x_dims, &x_dyn) ||
        !HasPositiveOrDynamicDims(r1_dims, &r1_dyn) || x_dims.back() <= 0) {
        return false;
    }
    const bool is_dynamic = x_dyn || r1_dyn;

    SymDims sym_x, sym_r1;
    if (is_dynamic && (!ReadSymbolicShape(shape_analysis, x, &sym_x) ||
                       !ReadSymbolicShape(shape_analysis, reshape1->result(0), &sym_r1))) {
        return false;
    }

    // Verify prefix axes match exactly (statically and symbolically):
    // x_dims = [...prefix..., C], r1_dims = [...prefix..., N, ...inner...],
    // where N * prod(inner) == C and C, N, inner are all static positive.
    const size_t prefix_len = x_dims.size() - 1;
    for (size_t i = 0; i < prefix_len; ++i) {
        if (r1_dims[i] != x_dims[i]) {
            return false;
        }
        if (is_dynamic && !shape_analysis->IsEqual(sym_r1[i], sym_x[i])) {
            return false;
        }
    }
    const size_t split_dim_in_r1 = prefix_len;
    if (r1_dims[split_dim_in_r1] != N) {
        return false;
    }
    int64_t inner_size = 1;
    for (size_t i = split_dim_in_r1 + 1; i < r1_dims.size(); ++i) {
        if (r1_dims[i] <= 0 || inner_size > std::numeric_limits<int64_t>::max() / r1_dims[i]) {
            return false;
        }
        inner_size *= r1_dims[i];
    }
    if (inner_size <= 0 || N > std::numeric_limits<int64_t>::max() / inner_size || N * inner_size != x_dims.back()) {
        return false;
    }

    Dims    natural_branch_dims;
    SymDims natural_branch_sym;
    natural_branch_dims.reserve(r1_dims.size() - 1);
    if (is_dynamic) {
        natural_branch_sym.reserve(r1_dims.size() - 1);
    }
    if (transpose != nullptr) {
        // Form A: verify transpose moves `split_dim_in_r1` to axis 0 while
        // preserving the relative order of all remaining non-unit axes.
        if (perm.empty() || perm[0] != static_cast<int64_t>(split_dim_in_r1)) {
            return false;
        }
        int64_t prev_nonunit = -1;
        for (size_t i = 1; i < perm.size(); ++i) {
            const int64_t src_axis = perm[i];
            if (src_axis == static_cast<int64_t>(split_dim_in_r1)) {
                return false;
            }
            if (r1_dims[static_cast<size_t>(src_axis)] != 1) {
                if (src_axis <= prev_nonunit) {
                    return false;
                }
                prev_nonunit = src_axis;
            }
            natural_branch_dims.push_back(r1_dims[static_cast<size_t>(src_axis)]);
            if (is_dynamic) {
                natural_branch_sym.push_back(sym_r1[static_cast<size_t>(src_axis)]);
            }
        }
    } else {
        // Form B: direct Split(axis=split_dim_in_r1, sections=[1, ..., 1]).
        Dims sections;
        if (!ReadSplitSections(split, /*expected_axis=*/static_cast<int64_t>(split_dim_in_r1), constants,
                               /*allow_dynamic=*/true, shape_analysis, &sections)) {
            return false;
        }
        for (int64_t s : sections) {
            if (s != 1) {
                return false;
            }
        }
        for (size_t i = 0; i < r1_dims.size(); ++i) {
            if (i != split_dim_in_r1) {
                natural_branch_dims.push_back(r1_dims[i]);
                if (is_dynamic) {
                    natural_branch_sym.push_back(sym_r1[i]);
                }
            }
        }
    }

    // Collect optional per-branch Squeeze / Reshape (optionally preceded by a
    // private unit-axis-only Transpose such as [S, 1, H, D] -> [1, S, H, D]).
    struct BranchPlan {
        Operation * terminal       = nullptr;
        Operation * unit_transpose = nullptr;
        Value       target_v;
        Dims        dst_dims;
        SymDims     dst_sym;
        bool        needs_reshape = false;
        Dims        reshape_attr;
    };

    const auto is_branch_view = [&](Operation * op) {
        return ProvenSqueeze(op, natural_branch_dims, is_dynamic, shape_analysis,
                             is_dynamic ? &natural_branch_sym : nullptr) ||
               (ProvenReshape(op, constants, is_dynamic) && !paddle::dialect::GetReshapeResultRoles(op).has_value());
    };

    Dims new_part_dims   = x_dims;
    new_part_dims.back() = inner_size;
    SymDims new_part_sym;
    if (is_dynamic) {
        new_part_sym        = sym_x;
        new_part_sym.back() = symbol::DimExpr{ inner_size };
    }

    std::vector<BranchPlan> branch_plans(static_cast<size_t>(N));
    for (int64_t k = 0; k < N; ++k) {
        auto &      plan = branch_plans[static_cast<size_t>(k)];
        const Value part = split->result(static_cast<uint32_t>(k));
        if (static_tensor::Private(part, outputs)) {
            auto * consumer = part.use_begin()->owner();
            if (consumer && consumer->GetParent() == &block && part.use_begin()->index() == 0) {
                if (is_branch_view(consumer)) {
                    plan.terminal = consumer;
                } else if (IsUnitAxisOnlyTranspose(consumer, ValueDims(part), is_dynamic, shape_analysis)) {
                    const Value tr_v = consumer->result(0);
                    if (static_tensor::Private(tr_v, outputs)) {
                        auto * next = tr_v.use_begin()->owner();
                        if (next && next->GetParent() == &block && tr_v.use_begin()->index() == 0 &&
                            is_branch_view(next)) {
                            plan.terminal       = next;
                            plan.unit_transpose = consumer;
                        } else {
                            plan.terminal = consumer;
                        }
                    } else {
                        plan.terminal = consumer;
                    }
                }
            }
        }

        plan.target_v = plan.terminal ? plan.terminal->result(0) : part;
        if (!AsTensorType(plan.target_v)) {
            return false;
        }
        plan.dst_dims = ValueDims(plan.target_v);
        if (is_dynamic && !ReadSymbolicShape(shape_analysis, plan.target_v, &plan.dst_sym)) {
            return false;
        }
        const bool same_shape =
            plan.dst_dims == new_part_dims && (!is_dynamic || SameSymbolicDims(shape_analysis, plan.dst_sym, new_part_sym));
        if (!same_shape) {
            plan.needs_reshape = true;
            if (!BuildReshapeShapeAttr(new_part_dims, is_dynamic ? &new_part_sym : nullptr, plan.dst_dims,
                                       is_dynamic ? &plan.dst_sym : nullptr, shape_analysis, &plan.reshape_attr)) {
                return false;
            }
        }
    }

    // All guards and target reshapes passed BEFORE mutating IR:
    // emit Split(x, axis=-1, sections=[inner_size, ...]).
    auto * ctx        = split->ir_context();
    auto   split_info = ctx->GetRegisteredOpInfo("pd_op.split");
    if (!split_info) {
        return false;
    }
    const auto             part_type = DenseTensorType::get(ctx, x_type.dtype(), ::common::make_ddim(new_part_dims),
                                                            x_type.data_layout(), x_type.lod(), x_type.offset());
    std::vector<Attribute> sec_attrs;
    std::vector<Type>      res_types;
    sec_attrs.reserve(static_cast<size_t>(N));
    res_types.reserve(static_cast<size_t>(N));
    for (int64_t k = 0; k < N; ++k) {
        sec_attrs.push_back(Int64Attribute::get(ctx, inner_size));
        res_types.push_back(part_type);
    }
    AttributeMap split_attrs{
        {"axis",   Int64Attribute::get(ctx, static_cast<int64_t>(x_dims.size()) - 1)},
        { "split", ArrayAttribute::get(ctx, sec_attrs)                              },
    };
    auto * new_split = Operation::Create({ x }, split_attrs, res_types, split_info);
    if (!new_split) {
        return false;
    }
    block.insert(Block::Iterator(*split), new_split);

    std::vector<Operation *> created_ops{ new_split };
    std::vector<Value>       replacements(static_cast<size_t>(N));
    const auto               rollback = [&]() {
        for (auto it = created_ops.rbegin(); it != created_ops.rend(); ++it) {
            (*it)->Erase();
        }
    };
    for (int64_t k = 0; k < N; ++k) {
        const Value new_part = new_split->result(static_cast<uint32_t>(k));
        const auto & plan     = branch_plans[static_cast<size_t>(k)];
        Operation *  consumer = plan.terminal;
        Value        replacement = new_part;
        if (plan.needs_reshape) {
            auto * reshape = EmitReshapeBefore(consumer ? consumer : split, block, new_part, plan.reshape_attr,
                                               plan.dst_dims, AsTensorType(plan.target_v));
            if (!reshape) {
                rollback();
                return false;
            }
            created_ops.push_back(reshape);
            replacement = reshape->result(0);
        }
        replacements[static_cast<size_t>(k)] = replacement;
    }

    for (int64_t k = 0; k < N; ++k) {
        const Value new_part = new_split->result(static_cast<uint32_t>(k));
        if (shape_analysis != nullptr && is_dynamic) {
            shape_analysis->SetShapeOrDataForValue(new_part, symbol::TensorShapeOrDataDimExprs(new_part_sym));
        }
        const auto & plan        = branch_plans[static_cast<size_t>(k)];
        Operation *  consumer    = plan.terminal;
        const Value  replacement = replacements[static_cast<size_t>(k)];
        if (shape_analysis != nullptr) {
            shape_analysis->ShareShapeOrData(plan.target_v, replacement);
        }
        ReplaceValueAndOutputs(plan.target_v, replacement, outputs);
        if (consumer != nullptr) {
            consumer->Erase();
        }
        if (plan.unit_transpose != nullptr) {
            EraseIfDead(plan.unit_transpose, outputs);
        }
    }

    split->Erase();
    if (transpose != nullptr) {
        EraseIfDead(transpose, outputs);
    }
    EraseIfDead(reshape1, outputs);
    return true;
}

// -----------------------------------------------------------------------------
// Rule 2: Unmasked Rank-4 pd_op.attention surrounded by head transposes
//         ==>  Rank-3 [B, S, H*D] pd_op.attention -> Reshape
// -----------------------------------------------------------------------------
// Merging (H, Di) into H*Di requires H and Di to be contiguous. If `src` is a
// direct last-axis Split output (or view of one) whose split axis has extent <
// H*Di while H > 1, then H is pitched by the parent row stride and reshaping to
// [B, S, H*Di] would break zero-copy Split aliasing.
bool BreaksLastAxisSplitAliasing(Value                       src,
                                 int64_t                     H,
                                 int64_t                     Di,
                                 const TensorDataContext *   constants,
                                 ShapeConstraintIRAnalysis * shape_analysis) {
    if (H <= 1) {
        return false;
    }
    Value cur = src;
    for (int depth = 0; depth < 8 && cur; ++depth) {
        auto * op = cur.defining_op();
        if (!op) {
            return false;
        }
        if (IsNamed(op, "pd_op.split")) {
            const auto in_dims = ValueDims(op->operand_source(0));
            if (in_dims.empty()) {
                return false;
            }
            const auto rank = static_cast<int64_t>(in_dims.size());
            Dims       sections;
            bool       is_last_axis =
                ReadSplitSections(op, rank - 1, constants, /*allow_dynamic=*/true, shape_analysis, &sections);
            if (!is_last_axis) {
                const auto axis_attr = op->attribute("axis");
                const auto axis      = axis_attr ? ReadIntegerAttr(axis_attr) : std::optional<int64_t>{ 0 };
                is_last_axis         = axis && (*axis == rank - 1 || *axis == -1);
            }
            if (!is_last_axis) {
                return false;
            }
            const auto dims = ValueDims(cur);
            return !dims.empty() && dims.back() < H * Di;
        }
        if (IsNamed(op, "pd_op.assign") || IsNamed(op, "pd_op.squeeze") || IsNamed(op, "pd_op.unsqueeze") ||
            (IsNamed(op, "pd_op.reshape") && ProvenReshape(op, constants, /*allow_dynamic=*/true))) {
            const auto in_dims = ValueDims(op->operand_source(0));
            if (!in_dims.empty() && in_dims.back() >= H * Di) {
                return false;
            }
            cur = op->operand_source(0);
            continue;
        }
        return false;
    }
    return false;
}

struct InputLayoutMatch {
    Value                    bshd_source;  // [B, S, H, Di] or [S, H, Di] (when B == 1)
    SymDims                  bshd_sym;     // symbolic shape of bshd_source when dynamic
    std::vector<Operation *> matched_ops;  // ordered consumer -> producer for dead cleanup
};

// Match `[B, S, H, Di] -> Transpose([0,2,1,3]) -> [B, H, S, Di]` OR (when B==1)
// `[S, H, Di] -> Transpose([1,0,2]) -> Unsqueeze(0)/Reshape([1,H,S,Di])` OR
// `[S, H, Di] -> Unsqueeze(0)/Reshape([1,S,H,Di]) -> Transpose([0,2,1,3])`.
bool MatchHeadTransposeInput(Value                       edge,
                             int64_t                     B,
                             int64_t                     H,
                             int64_t                     S,
                             int64_t                     Di,
                             bool                        allow_dynamic,
                             Block &                     block,
                             const TensorDataContext *   constants,
                             ShapeConstraintIRAnalysis * shape_analysis,
                             const SymDims *             edge_sym,
                             InputLayoutMatch *          out) {
    out->matched_ops.clear();
    out->bshd_sym.clear();
    Value cur = edge;

    // Optional outer Unsqueeze(0) / Reshape([1, H, S, Di]) from [H, S, Di] when B == 1.
    if (B == 1) {
        if (auto * op = cur.defining_op(); op != nullptr && op->GetParent() == &block) {
            const Dims hsd{ H, S, Di };
            SymDims    hsd_sym;
            if (allow_dynamic) {
                if (edge_sym == nullptr || edge_sym->size() != 4) {
                    return false;
                }
                hsd_sym = { (*edge_sym)[1], (*edge_sym)[2], (*edge_sym)[3] };
            }
            const bool matched_unsq =
                ProvenUnsqueezeAxis0(op, hsd, allow_dynamic, shape_analysis, allow_dynamic ? &hsd_sym : nullptr);
            bool matched_reshape = false;
            if (!matched_unsq && ProvenReshape(op, constants, allow_dynamic) &&
                ValueDims(op->operand_source(0)) == hsd) {
                if (!allow_dynamic) {
                    matched_reshape = true;
                } else {
                    SymDims sym_pre;
                    matched_reshape = ReadSymbolicShape(shape_analysis, op->operand_source(0), &sym_pre) &&
                                      SameSymbolicDims(shape_analysis, sym_pre, hsd_sym);
                }
            }
            if (matched_unsq || matched_reshape) {
                out->matched_ops.push_back(op);
                cur = op->operand_source(0);
            }
        }
    }

    auto * tr = cur.defining_op();
    Dims   perm;
    if (!tr || tr->GetParent() != &block || !ReadPermutation(tr, &perm, allow_dynamic, shape_analysis)) {
        return false;
    }
    const Value src      = tr->operand_source(0);
    const Dims  src_dims = ValueDims(src);
    if (perm == Dims{ 0, 2, 1, 3 } && src_dims == Dims{ B, S, H, Di }) {
        SymDims bshd_sym;
        if (allow_dynamic) {
            if (edge_sym == nullptr || edge_sym->size() != 4 || !ReadSymbolicShape(shape_analysis, src, &bshd_sym)) {
                return false;
            }
            const SymDims expected_bshd{ (*edge_sym)[0], (*edge_sym)[2], (*edge_sym)[1], (*edge_sym)[3] };
            if (!SameSymbolicDims(shape_analysis, bshd_sym, expected_bshd)) {
                return false;
            }
        }
        out->matched_ops.push_back(tr);
        // Unwrap optional Unsqueeze(0) on [S, H, Di] when B == 1.
        Value base = src;
        if (B == 1) {
            SymDims shd_sym;
            if (allow_dynamic) {
                shd_sym = { (*edge_sym)[2], (*edge_sym)[1], (*edge_sym)[3] };
            }
            if (auto * unsq = base.defining_op();
                unsq != nullptr && unsq->GetParent() == &block &&
                ProvenUnsqueezeAxis0(unsq, Dims{ S, H, Di }, allow_dynamic, shape_analysis,
                                     allow_dynamic ? &shd_sym : nullptr)) {
                out->matched_ops.push_back(unsq);
                base = unsq->operand_source(0);
                if (allow_dynamic) {
                    bshd_sym = std::move(shd_sym);
                }
            }
        }
        out->bshd_source = base;
        out->bshd_sym    = std::move(bshd_sym);
        return true;
    }
    if (B == 1 && perm == Dims{ 1, 0, 2 } && src_dims == Dims{ S, H, Di }) {
        SymDims shd_sym;
        if (allow_dynamic) {
            if (edge_sym == nullptr || edge_sym->size() != 4 || !ReadSymbolicShape(shape_analysis, src, &shd_sym)) {
                return false;
            }
            const SymDims expected_shd{ (*edge_sym)[2], (*edge_sym)[1], (*edge_sym)[3] };
            if (!SameSymbolicDims(shape_analysis, shd_sym, expected_shd)) {
                return false;
            }
        }
        out->matched_ops.push_back(tr);
        out->bshd_source = src;
        out->bshd_sym    = std::move(shd_sym);
        return true;
    }
    return false;
}

struct OutputLayoutMatch {
    Operation * terminal_transpose = nullptr;
    Operation * pre_squeeze        = nullptr;  // optional Squeeze(0)/Reshape([H,S,Dv]) before 3D transpose
    Dims        terminal_dims;                 // [B, S, H, Dv] or [S, H, Dv]
    SymDims     terminal_sym;
};

// Match private `[B, H, S, Dv] -> Transpose([0,2,1,3]) -> [B, S, H, Dv]` OR
// (when B == 1) `[1, H, S, Dv] -> Squeeze(0)/Reshape([H,S,Dv]) -> Transpose([1,0,2]) -> [S, H, Dv]`.
bool MatchHeadUntransposeOutput(Value                       attn_out,
                                int64_t                     B,
                                int64_t                     H,
                                int64_t                     S,
                                int64_t                     Dv,
                                bool                        allow_dynamic,
                                Block &                     block,
                                const std::vector<Value> *  outputs,
                                const TensorDataContext *   constants,
                                ShapeConstraintIRAnalysis * shape_analysis,
                                const SymDims *             out_sym,
                                OutputLayoutMatch *         out) {
    if (!static_tensor::Private(attn_out, outputs) || attn_out.use_begin()->index() != 0) {
        return false;
    }
    auto * first = attn_out.use_begin()->owner();
    if (!first || first->GetParent() != &block) {
        return false;
    }
    Dims perm;
    if (ReadPermutation(first, &perm, allow_dynamic, shape_analysis) && perm == Dims{ 0, 2, 1, 3 } &&
        ValueDims(first->result(0)) == Dims{ B, S, H, Dv }) {
        if (allow_dynamic) {
            SymDims term_sym;
            if (out_sym == nullptr || out_sym->size() != 4 ||
                !ReadSymbolicShape(shape_analysis, first->result(0), &term_sym)) {
                return false;
            }
            const SymDims expected_term{ (*out_sym)[0], (*out_sym)[2], (*out_sym)[1], (*out_sym)[3] };
            if (!SameSymbolicDims(shape_analysis, term_sym, expected_term)) {
                return false;
            }
            out->terminal_sym = std::move(term_sym);
        }
        out->terminal_transpose = first;
        out->pre_squeeze        = nullptr;
        out->terminal_dims      = Dims{ B, S, H, Dv };
        return true;
    }
    if (B == 1) {
        const Dims hsd{ H, S, Dv };
        SymDims    hsd_sym;
        if (allow_dynamic) {
            if (out_sym == nullptr || out_sym->size() != 4) {
                return false;
            }
            hsd_sym = { (*out_sym)[1], (*out_sym)[2], (*out_sym)[3] };
        }
        const bool matched_sq =
            ProvenSqueeze(first, hsd, allow_dynamic, shape_analysis, allow_dynamic ? &hsd_sym : nullptr);
        bool matched_reshape = false;
        if (!matched_sq && ProvenReshape(first, constants, allow_dynamic) && ValueDims(first->result(0)) == hsd) {
            if (!allow_dynamic) {
                matched_reshape = true;
            } else {
                SymDims mid_sym;
                matched_reshape = ReadSymbolicShape(shape_analysis, first->result(0), &mid_sym) &&
                                  SameSymbolicDims(shape_analysis, mid_sym, hsd_sym);
            }
        }
        if (matched_sq || matched_reshape) {
            const Value mid = first->result(0);
            if (!static_tensor::Private(mid, outputs) || mid.use_begin()->index() != 0) {
                return false;
            }
            auto * second = mid.use_begin()->owner();
            if (second && second->GetParent() == &block &&
                ReadPermutation(second, &perm, allow_dynamic, shape_analysis) && perm == Dims{ 1, 0, 2 } &&
                ValueDims(second->result(0)) == Dims{ S, H, Dv }) {
                if (allow_dynamic) {
                    SymDims term_sym;
                    if (!ReadSymbolicShape(shape_analysis, second->result(0), &term_sym)) {
                        return false;
                    }
                    const SymDims expected_term{ (*out_sym)[2], (*out_sym)[1], (*out_sym)[3] };
                    if (!SameSymbolicDims(shape_analysis, term_sym, expected_term)) {
                        return false;
                    }
                    out->terminal_sym = std::move(term_sym);
                }
                out->pre_squeeze        = first;
                out->terminal_transpose = second;
                out->terminal_dims      = Dims{ S, H, Dv };
                return true;
            }
        }
    }
    return false;
}

bool TryRewriteAttention4DTo3D(Operation *                 attn,
                               Block &                     block,
                               std::vector<Value> *        outputs,
                               const TensorDataContext *   constants,
                               ShapeConstraintIRAnalysis * shape_analysis) {
    // Strictly unmasked pd_op.attention only: reject 4-input masked attention and swin_attention.
    if (!IsNamed(attn, "pd_op.attention") || attn->GetParent() != &block || attn->num_operands() != 3 ||
        attn->num_results() != 1) {
        return false;
    }
    const Value out_4d   = attn->result(0);
    const auto  out_type = AsTensorType(out_4d);
    if (!out_type || !glu_detail::IsFloatOrHalf(out_type.dtype())) {
        return false;
    }

    std::vector<Type> in_types;
    in_types.reserve(3);
    for (uint32_t i = 0; i < 3; ++i) {
        const Value v = attn->operand_source(i);
        if (!v || !AsTensorType(v) || ValueDtype(v) != out_type.dtype()) {
            return false;
        }
        in_types.push_back(v.type());
    }
    Dims validated_4d;
    try {
        validated_4d = paddle::dialect::ValidateAttention(in_types, attn->attributes(), /*require_static=*/false);
    } catch (const std::invalid_argument &) {
        return false;
    }
    if (validated_4d.size() != 4 || ValueDims(out_4d) != validated_4d) {
        return false;
    }

    const Dims    q_dims = ValueDims(attn->operand_source(0));
    const Dims    k_dims = ValueDims(attn->operand_source(1));
    const Dims    v_dims = ValueDims(attn->operand_source(2));
    const int64_t B = q_dims[0], H = q_dims[1], S = q_dims[2], D = q_dims[3], Dv = v_dims[3];
    if (B == 0 || S == 0 || H <= 0 || D <= 0 || Dv <= 0) {
        return false;
    }
    if (k_dims != q_dims || v_dims[0] != B || v_dims[1] != H || v_dims[2] != S) {
        return false;
    }
    if (H > std::numeric_limits<int64_t>::max() / D || H > std::numeric_limits<int64_t>::max() / Dv) {
        return false;
    }
    const bool is_dynamic = (B < 0 || S < 0);

    std::array<SymDims, 3> sym_in;
    SymDims                sym_out;
    if (is_dynamic) {
        for (size_t i = 0; i < 3; ++i) {
            if (!ReadSymbolicShape(shape_analysis, attn->operand_source(static_cast<uint32_t>(i)), &sym_in[i])) {
                return false;
            }
        }
        if (!ReadSymbolicShape(shape_analysis, out_4d, &sym_out)) {
            return false;
        }
    }

    std::array<InputLayoutMatch, 3> in_matches;
    const std::array<int64_t, 3>    depths{ D, D, Dv };
    for (size_t i = 0; i < 3; ++i) {
        if (!MatchHeadTransposeInput(attn->operand_source(static_cast<uint32_t>(i)), B, H, S, depths[i], is_dynamic,
                                     block, constants, shape_analysis, is_dynamic ? &sym_in[i] : nullptr,
                                     &in_matches[i]) ||
            BreaksLastAxisSplitAliasing(in_matches[i].bshd_source, H, depths[i], constants, shape_analysis)) {
            return false;
        }
    }

    OutputLayoutMatch out_match;
    if (!MatchHeadUntransposeOutput(out_4d, B, H, S, Dv, is_dynamic, block, outputs, constants, shape_analysis,
                                    is_dynamic ? &sym_out : nullptr, &out_match)) {
        return false;
    }

    // Validate target rank-3 Attention contract and all input/output reshapes
    // BEFORE mutating IR.
    auto *     ctx          = attn->ir_context();
    const auto make_3d_type = [&](int64_t depth) {
        return DenseTensorType::get(ctx, out_type.dtype(), ::common::make_ddim({ B, S, H * depth }),
                                    out_type.data_layout(), out_type.lod(), out_type.offset());
    };
    const Type qk_3d_type = make_3d_type(D);
    const Type v_3d_type  = make_3d_type(Dv);
    auto       attrs_3d   = attn->attributes();
    attrs_3d.erase("sym_shape_str");
    try {
        const auto validated_3d = paddle::dialect::ValidateAttention({ qk_3d_type, qk_3d_type, v_3d_type }, attrs_3d,
                                                                     /*require_static=*/!is_dynamic);
        if (validated_3d != Dims{ B, S, H * Dv }) {
            return false;
        }
    } catch (const std::invalid_argument &) {
        return false;
    }

    std::array<bool, 3>    input_needs_reshape{ false, false, false };
    std::array<Dims, 3>    input_reshape_attrs;
    std::array<SymDims, 3> input_3d_syms;
    for (size_t i = 0; i < 3; ++i) {
        const Value src = in_matches[i].bshd_source;
        const Dims  src_dims = ValueDims(src);
        const Dims  target_dims{ B, S, H * depths[i] };
        if (is_dynamic) {
            input_3d_syms[i] = { sym_in[i][0], sym_in[i][2], symbol::DimExpr{ H * depths[i] } };
        }
        const bool same_shape =
            src_dims == target_dims &&
            (!is_dynamic || SameSymbolicDims(shape_analysis, in_matches[i].bshd_sym, input_3d_syms[i]));
        if (!same_shape) {
            input_needs_reshape[i] = true;
            if (!BuildReshapeShapeAttr(src_dims, is_dynamic ? &in_matches[i].bshd_sym : nullptr, target_dims,
                                       is_dynamic ? &input_3d_syms[i] : nullptr, shape_analysis,
                                       &input_reshape_attrs[i])) {
                return false;
            }
        }
    }

    const Dims attn_3d_dims{ B, S, H * Dv };
    SymDims    attn_3d_sym;
    if (is_dynamic) {
        attn_3d_sym = { sym_out[0], sym_out[2], symbol::DimExpr{ H * Dv } };
    }
    const bool output_needs_reshape =
        out_match.terminal_dims != attn_3d_dims ||
        (is_dynamic && !SameSymbolicDims(shape_analysis, out_match.terminal_sym, attn_3d_sym));
    Dims output_reshape_attr;
    if (output_needs_reshape &&
        !BuildReshapeShapeAttr(attn_3d_dims, is_dynamic ? &attn_3d_sym : nullptr, out_match.terminal_dims,
                               is_dynamic ? &out_match.terminal_sym : nullptr, shape_analysis, &output_reshape_attr)) {
        return false;
    }

    // All checks passed: emit rank-3 inputs, rank-3 Attention, and output Reshape
    // transactionally before replacing any uses or erasing old ops.
    std::vector<Operation *> created_ops;
    const auto               rollback = [&]() {
        for (auto it = created_ops.rbegin(); it != created_ops.rend(); ++it) {
            (*it)->Erase();
        }
    };
    std::vector<Value> args_3d;
    args_3d.reserve(3);
    std::array<Operation *, 3> input_reshapes{ nullptr, nullptr, nullptr };
    for (size_t i = 0; i < 3; ++i) {
        const Value src = in_matches[i].bshd_source;
        const Dims  target_dims{ B, S, H * depths[i] };
        if (!input_needs_reshape[i]) {
            args_3d.push_back(src);
        } else {
            auto * r = EmitReshapeBefore(attn, block, src, input_reshape_attrs[i], target_dims, AsTensorType(src));
            if (!r) {
                rollback();
                return false;
            }
            created_ops.push_back(r);
            input_reshapes[i] = r;
            args_3d.push_back(r->result(0));
        }
    }

    auto * attn_3d = CreateOpBefore(attn, block, "pd_op.attention", args_3d, attrs_3d, v_3d_type);
    if (!attn_3d) {
        rollback();
        return false;
    }
    created_ops.push_back(attn_3d);

    const Value old_terminal = out_match.terminal_transpose->result(0);
    Value       replacement  = attn_3d->result(0);
    if (output_needs_reshape) {
        auto * post = EmitReshapeBefore(out_match.terminal_transpose, block, replacement, output_reshape_attr,
                                        out_match.terminal_dims, AsTensorType(old_terminal));
        if (!post) {
            rollback();
            return false;
        }
        created_ops.push_back(post);
        replacement = post->result(0);
    }

    CopySourceProvenance(out_4d, attn_3d->result(0));
    if (shape_analysis != nullptr && is_dynamic) {
        for (size_t i = 0; i < 3; ++i) {
            if (input_reshapes[i] != nullptr) {
                shape_analysis->SetShapeOrDataForValue(input_reshapes[i]->result(0),
                                                       symbol::TensorShapeOrDataDimExprs(input_3d_syms[i]));
            }
        }
        shape_analysis->SetShapeOrDataForValue(attn_3d->result(0), symbol::TensorShapeOrDataDimExprs(attn_3d_sym));
    }
    if (shape_analysis != nullptr) {
        shape_analysis->ShareShapeOrData(old_terminal, replacement);
    }
    ReplaceValueAndOutputs(old_terminal, replacement, outputs);
    out_match.terminal_transpose->Erase();
    if (out_match.pre_squeeze != nullptr) {
        out_match.pre_squeeze->Erase();
    }
    attn->Erase();

    // Deduplicate input-side layout ops (Q/K/V may share an input view or
    // transpose) and erase iteratively until fixpoint so shared producers whose
    // consumers become dead in another branch are cleaned up without double-free.
    std::vector<Operation *>        dead_candidates;
    std::unordered_set<Operation *> seen_candidates;
    for (const auto & match : in_matches) {
        for (Operation * dead_cand : match.matched_ops) {
            if (dead_cand != nullptr && seen_candidates.insert(dead_cand).second) {
                dead_candidates.push_back(dead_cand);
            }
        }
    }
    bool erased_any = true;
    while (erased_any) {
        erased_any = false;
        for (Operation *& dead_cand : dead_candidates) {
            if (dead_cand != nullptr && EraseIfDead(dead_cand, outputs)) {
                dead_cand  = nullptr;
                erased_any = true;
            }
        }
    }
    return true;
}

}  // namespace

AttentionLayoutPass::AttentionLayoutPass() : ::pir::Pass("attention_layout_pass", 2) {}

bool AttentionLayoutPass::CanApplyOn(::pir::Operation * op) const {
    return op != nullptr && op->isa<::pir::ModuleOp>();
}

void AttentionLayoutPass::Run(::pir::Operation * op) {
    auto module_op = op ? op->dyn_cast<::pir::ModuleOp>() : ::pir::ModuleOp{};
    if (!module_op) {
        return;
    }
    Block &                     block          = module_op.block();
    auto *                      outputs        = ::pir::GraphOutputs(*this);
    const auto *                constants      = ::pir::GraphTensors(*this);
    ShapeConstraintIRAnalysis * shape_analysis = nullptr;
    if (auto * program = op->GetParentProgram()) {
        shape_analysis = &ShapeAnalysisManager::Instance().Get(program);
    }

    // Rule 1 first: canonicalize QKV Reshape->Transpose->Split into last-axis Split.
    std::vector<Operation *> splits;
    for (auto & candidate : block) {
        if (IsNamed(&candidate, "pd_op.split")) {
            splits.push_back(&candidate);
        }
    }
    for (auto * split : splits) {
        if (split == nullptr || split->GetParent() != &block) {
            continue;
        }
        TryRewriteQkvSplit(split, block, outputs, constants, shape_analysis);
    }

    // Rule 2: lower unmasked rank-4 Attention with head transposes to rank-3 [B,S,H*D].
    std::vector<Operation *> attentions;
    for (auto & candidate : block) {
        if (IsNamed(&candidate, "pd_op.attention")) {
            attentions.push_back(&candidate);
        }
    }
    for (auto * attn : attentions) {
        if (attn == nullptr || attn->GetParent() != &block) {
            continue;
        }
        TryRewriteAttention4DTo3D(attn, block, outputs, constants, shape_analysis);
    }
}

std::unique_ptr<::pir::Pass> CreateAttentionLayoutPass() {
    return std::make_unique<AttentionLayoutPass>();
}

}  // namespace pir

REGISTER_IR_PASS(attention_layout_pass, pir::AttentionLayoutPass);
