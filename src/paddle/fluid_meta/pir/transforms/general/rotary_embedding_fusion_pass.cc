// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/rotary_embedding_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "paddle/common/slice_geometry.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/rotary_embedding_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/glu_fusion_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/phi_meta/common/float16.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

using static_tensor::Dims;

bool AnyResultExported(Operation * op, const std::vector<Value> * outputs) {
    for (uint32_t i = 0; i < op->num_results(); ++i) {
        if (static_tensor::Exported(op->result(i), outputs)) {
            return true;
        }
    }
    return false;
}

void EraseIfDead(Operation * op, const std::vector<Value> * outputs) {
    if (op != nullptr && op->GetParent() != nullptr && op->use_empty() && !AnyResultExported(op, outputs)) {
        op->Erase();
    }
}

Block::Iterator InsertionPointAfterValue(Value value, Block & block) {
    if (auto * def = value.defining_op(); def != nullptr && def->GetParent() == &block) {
        return std::next(Block::Iterator(*def));
    }
    return block.begin();
}

Operation * InsertOpAt(Block &                    block,
                       Block::Iterator            pos,
                       const std::string &        name,
                       const std::vector<Value> & operands,
                       const AttributeMap &       attrs,
                       Type                       result_type) {
    auto * ctx  = result_type.ir_context();
    auto   info = ctx->GetRegisteredOpInfo(name);
    if (!info) {
        return nullptr;
    }
    auto normalized_operands = operands;
    auto normalized_attrs    = attrs;
    paddle::dialect::NormalizeQuantizationOperands(name, &normalized_operands, &normalized_attrs, ctx);
    auto * op = Operation::Create(normalized_operands, normalized_attrs, { result_type }, info);
    block.insert(pos, op);
    return op;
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

bool PlainConcatAttributes(const Operation * op) {
    for (const auto & [name, attr] : op->attributes()) {
        if (glu_detail::IsNonSemanticAttr(name)) {
            continue;
        }
        if (name != "axis") {
            return false;
        }
    }
    return true;
}

bool PlainTileAttributes(const Operation * op) {
    for (const auto & [name, attr] : op->attributes()) {
        if (glu_detail::IsNonSemanticAttr(name)) {
            continue;
        }
        if (name != "repeat_times") {
            return false;
        }
    }
    return true;
}

bool PlainCastAttributes(const Operation * op) {
    for (const auto & [name, attr] : op->attributes()) {
        if (glu_detail::IsNonSemanticAttr(name)) {
            continue;
        }
        if (name != "dtype") {
            return false;
        }
    }
    return true;
}

// Verify op is a proven singleton-axis view (preserving element count and last
// axis extent) so cache deduplication can safely look through Unsqueeze/Reshape.
bool PreservesLastAxisSingletonView(Operation * op, const TensorDataContext * constants) {
    if (!op || op->num_operands() < 1 || !op->operand_source(0) || op->num_results() != 1) {
        return false;
    }
    const Value src = op->operand_source(0);
    const Value dst = op->result(0);
    if (ValueDtype(src) != ValueDtype(dst)) {
        return false;
    }
    const Dims src_dims  = ValueDims(src);
    const Dims dst_dims  = ValueDims(dst);
    int64_t    src_count = 0, dst_count = 0;
    if (src_dims.empty() || dst_dims.empty() || src_dims.back() != dst_dims.back() ||
        !static_tensor::Product(src_dims, &src_count) || !static_tensor::Product(dst_dims, &dst_count) ||
        src_count != dst_count) {
        return false;
    }
    const auto non_unit_prefix = [](const Dims & dims) {
        Dims out;
        for (size_t i = 0; i + 1 < dims.size(); ++i) {
            if (dims[i] != 1) {
                out.push_back(dims[i]);
            }
        }
        return out;
    };
    if (non_unit_prefix(src_dims) != non_unit_prefix(dst_dims)) {
        return false;
    }
    if (IsNamed(op, "pd_op.assign") || IsNamed(op, "pd_op.copy")) {
        return op->num_operands() == 1 && src_dims == dst_dims;
    }
    if (IsNamed(op, "pd_op.reshape")) {
        return static_tensor::Reshape(op, constants);
    }
    if (IsNamed(op, "pd_op.squeeze") || IsNamed(op, "pd_op.unsqueeze")) {
        if (op->num_operands() != 1) {
            return false;
        }
        try {
            const auto inferred = paddle::dialect::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
            return inferred.size() == 1 && inferred.front() == dst.type();
        } catch (const std::invalid_argument &) {
            return false;
        }
    }
    return false;
}

Value StripLastAxisSingletonViews(Value value, const TensorDataContext * constants) {
    for (int depth = 0; depth < 8 && value; ++depth) {
        auto * op = value.defining_op();
        if (!PreservesLastAxisSingletonView(op, constants)) {
            break;
        }
        value = op->operand_source(0);
    }
    return value;
}

bool IsExactScalarNegOne(Value value, Type expected_dtype, size_t max_rank, const TensorDataContext * constants) {
    if (!value || ValueDtype(value) != expected_dtype) {
        return false;
    }
    const Dims dims = ValueDims(value);
    if (dims.size() > max_rank) {
        return false;
    }
    for (int64_t d : dims) {
        if (d != 1) {
            return false;
        }
    }
    // Strip trivial singleton views over a constant -1.0 scalar.
    Value cur = value;
    for (int depth = 0; depth < 4 && cur; ++depth) {
        auto * op = cur.defining_op();
        if (!op) {
            break;
        }
        if ((IsNamed(op, "pd_op.reshape") && static_tensor::Reshape(op, constants)) ||
            ((IsNamed(op, "pd_op.squeeze") || IsNamed(op, "pd_op.unsqueeze") || IsNamed(op, "pd_op.assign")) &&
             op->num_operands() == 1 && op->num_results() == 1 &&
             ValueDtype(op->operand_source(0)) == expected_dtype)) {
            cur = op->operand_source(0);
            continue;
        }
        break;
    }
    if (const auto splat = paddle::dialect::ReadAssignValueSplat(cur)) {
        if (expected_dtype.isa<Float32Type>()) {
            return splat->to<float>() == -1.0f;
        }
        if (expected_dtype.isa<Float16Type>()) {
            return static_cast<float>(phi::dtype::float16(splat->to<float>())) == -1.0f;
        }
        return false;
    }
    if (constants != nullptr && constants->IsInitializer(cur)) {
        const auto bytes = constants->Find(cur);
        if (!bytes) {
            return false;
        }
        if (expected_dtype.isa<Float32Type>() && bytes->size() == sizeof(float)) {
            float v = 0.0f;
            std::memcpy(&v, bytes->data(), sizeof(float));
            return v == -1.0f;
        }
        if (expected_dtype.isa<Float16Type>() && bytes->size() == sizeof(phi::dtype::float16)) {
            phi::dtype::float16 h;
            std::memcpy(&h, bytes->data(), sizeof(h));
            return static_cast<float>(h) == -1.0f;
        }
    }
    return false;
}

struct HalfSliceMatch {
    Value       source;
    Operation * op    = nullptr;
    int64_t     start = 0;
    int64_t     end   = 0;
};

// Match either `pd_op.split` (sections == [D/2, D/2], last axis) or
// `pd_op.slice` (normalized [start, end) on last axis, unit stride).
bool MatchLastAxisHalfExtract(Value                     value,
                              int64_t                   half,
                              int64_t                   full_d,
                              Block &                   block,
                              const TensorDataContext * constants,
                              HalfSliceMatch *          out) {
    auto * op = value.defining_op();
    if (!op || op->GetParent() != &block) {
        return false;
    }
    if (IsNamed(op, "pd_op.split")) {
        if (op->num_results() != 2 || !PlainSplitAttributes(op)) {
            return false;
        }
        Dims sections;
        if (!static_tensor::ColumnSections(op, constants, &sections) || sections.size() != 2 || sections[0] != half ||
            sections[1] != half) {
            return false;
        }
        const Value src      = op->operand_source(0);
        const Dims  src_dims = ValueDims(src);
        if (src_dims.empty() || src_dims.back() != full_d) {
            return false;
        }
        const auto idx = glu_detail::ResultIndexOf(op, value);
        if (!idx) {
            return false;
        }
        out->source = src;
        out->op     = op;
        out->start  = (*idx == 0) ? 0 : half;
        out->end    = (*idx == 0) ? half : full_d;
        return true;
    }
    if (IsNamed(op, "pd_op.slice")) {
        if (op->num_operands() != 1 || op->num_results() != 1 || !glu_detail::PlainSliceAttributes(op)) {
            return false;
        }
        const Value src      = op->operand_source(0);
        const auto  src_type = AsTensorType(src);
        const auto  dst_type = AsTensorType(value);
        if (!src_type || !dst_type || !glu_detail::SameMetadata(src_type, dst_type)) {
            return false;
        }
        const Dims src_dims  = ValueDims(src);
        const Dims dst_dims  = ValueDims(value);
        int64_t    src_count = 0, dst_count = 0;
        if (src_dims.empty() || src_dims.size() != dst_dims.size() || src_dims.back() != full_d ||
            !static_tensor::Product(src_dims, &src_count) || !static_tensor::Product(dst_dims, &dst_count)) {
            return false;
        }
        const auto starts = ReadIntegerArrayAttr(op->attribute("starts"));
        const auto ends   = ReadIntegerArrayAttr(op->attribute("ends"));
        const auto axes   = ReadIntegerArrayAttr(op->attribute("axes"));
        if (!starts || !ends || !axes || starts->size() != 1 || ends->size() != 1 || axes->size() != 1) {
            return false;
        }
        if (op->HasAttribute("strides")) {
            const auto strides = ReadIntegerArrayAttr(op->attribute("strides"));
            if (!strides || strides->size() != 1 || (*strides)[0] != 1) {
                return false;
            }
        }
        const int64_t rank = static_cast<int64_t>(src_dims.size());
        int64_t       axis = (*axes)[0];
        if (axis < -rank || axis >= rank) {
            return false;
        }
        if (axis < 0) {
            axis += rank;
        }
        if (axis != rank - 1) {
            return false;
        }
        const auto range = ::common::NormalizeSliceRange(full_d, (*starts)[0], (*ends)[0], 1);
        if (range.size != half || range.start < 0 || range.end > full_d || range.end - range.start != half) {
            return false;
        }
        Dims expected_dims   = src_dims;
        expected_dims.back() = half;
        if (dst_dims != expected_dims) {
            return false;
        }
        out->source = src;
        out->op     = op;
        out->start  = range.start;
        out->end    = range.end;
        return true;
    }
    return false;
}

struct RotateHalfMatch {
    Value       x;
    Operation * concat_op = nullptr;
    Operation * neg_op    = nullptr;
    Operation * hi_op     = nullptr;
    Operation * lo_op     = nullptr;
};

// Match `Concat(Neg|Mul(-1)(x[..., D/2:D]), x[..., 0:D/2], axis=-1)`.
bool MatchRotateHalf(Value value, Block & block, const TensorDataContext * constants, RotateHalfMatch * out) {
    auto * concat = value.defining_op();
    if (!IsNamed(concat, "pd_op.concat") || concat->GetParent() != &block || concat->num_operands() != 2 ||
        concat->num_results() != 1 || !PlainConcatAttributes(concat)) {
        return false;
    }
    const auto out_type = AsTensorType(value);
    if (!out_type || !glu_detail::IsFloatOrHalf(out_type.dtype())) {
        return false;
    }
    const Dims dims  = ValueDims(value);
    int64_t    count = 0;
    if ((dims.size() != 3 && dims.size() != 4) || !static_tensor::Product(dims, &count)) {
        return false;
    }
    const int64_t rank = static_cast<int64_t>(dims.size());
    const int64_t D    = dims.back();
    if (D <= 0 || (D % 2) != 0) {
        return false;
    }
    const int64_t half      = D / 2;
    const auto    axis_attr = concat->attribute("axis");
    const auto    axis_opt  = axis_attr ? ReadIntegerAttr(axis_attr) : std::optional<int64_t>{ 0 };
    if (!axis_opt) {
        return false;
    }
    int64_t axis = *axis_opt;
    if (axis < -rank || axis >= rank) {
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }
    if (axis != rank - 1) {
        return false;
    }

    const Value neg_hi = concat->operand_source(0);
    const Value lo     = concat->operand_source(1);
    if (!neg_hi || !lo || ValueDtype(neg_hi) != out_type.dtype() || ValueDtype(lo) != out_type.dtype()) {
        return false;
    }
    Dims expected_half   = dims;
    expected_half.back() = half;
    if (ValueDims(neg_hi) != expected_half || ValueDims(lo) != expected_half) {
        return false;
    }

    // Match Neg(hi) or Mul(hi, -1) / Mul(-1, hi).
    auto * neg_op = neg_hi.defining_op();
    if (!neg_op || neg_op->GetParent() != &block || neg_op->num_results() != 1 ||
        !glu_detail::PlainFloatOpAttributes(neg_op)) {
        return false;
    }
    Value hi;
    if (IsNamed(neg_op, "pd_op.neg") && neg_op->num_operands() == 1) {
        hi = neg_op->operand_source(0);
    } else if (IsNamed(neg_op, "pd_op.multiply") && neg_op->num_operands() == 2) {
        const Value lhs = neg_op->operand_source(0);
        const Value rhs = neg_op->operand_source(1);
        if (lhs && rhs) {
            if (IsExactScalarNegOne(rhs, out_type.dtype(), dims.size(), constants)) {
                hi = lhs;
            } else if (IsExactScalarNegOne(lhs, out_type.dtype(), dims.size(), constants)) {
                hi = rhs;
            }
        }
    }
    if (!hi || ValueDtype(hi) != out_type.dtype() || ValueDims(hi) != expected_half) {
        return false;
    }

    HalfSliceMatch hi_match, lo_match;
    if (!MatchLastAxisHalfExtract(hi, half, D, block, constants, &hi_match) ||
        !MatchLastAxisHalfExtract(lo, half, D, block, constants, &lo_match)) {
        return false;
    }
    if (hi_match.source != lo_match.source || hi_match.start != half || hi_match.end != D || lo_match.start != 0 ||
        lo_match.end != half) {
        return false;
    }
    if (ValueDims(hi_match.source) != dims || ValueDtype(hi_match.source) != out_type.dtype()) {
        return false;
    }

    out->x         = hi_match.source;
    out->concat_op = concat;
    out->neg_op    = neg_op;
    out->hi_op     = hi_match.op;
    out->lo_op     = lo_match.op;
    return true;
}

enum class DataLayoutKind {
    kRank3SHD,   // [S, H, D] -> reshape [1, S, H*D] -> rotary -> reshape [S, H, D]
    kRank4BHSD,  // [B, H, S, D] -> direct 4D rotary
    kRank4BSHD,  // [B, S, H, D] -> reshape [B, S, H*D] -> rotary -> reshape [B, S, H, D]
};

struct LayoutInfo {
    DataLayoutKind kind;
    int64_t        B = 0;
    int64_t        H = 0;
    int64_t        S = 0;
    int64_t        D = 0;
};

// Right-align pad `dims` with leading 1s to `target_rank`.
std::optional<Dims> PadLeadingOnes(const Dims & dims, size_t target_rank) {
    if (dims.size() > target_rank) {
        return std::nullopt;
    }
    Dims padded(target_rank - dims.size(), 1);
    padded.insert(padded.end(), dims.begin(), dims.end());
    return padded;
}

// Determine the RoPE (B, H, S, D) layout and prove both cos_full and sin_full
// broadcast cleanly to `x` without varying across heads.
std::optional<LayoutInfo> MatchLayoutAndCacheBroadcast(const Dims & x_dims,
                                                       const Dims & cos_dims,
                                                       const Dims & sin_dims) {
    int64_t cos_count = 0, sin_count = 0;
    if (!static_tensor::Product(cos_dims, &cos_count) || !static_tensor::Product(sin_dims, &sin_count)) {
        return std::nullopt;
    }
    const auto cos_pad = PadLeadingOnes(cos_dims, x_dims.size());
    const auto sin_pad = PadLeadingOnes(sin_dims, x_dims.size());
    if (!cos_pad || !sin_pad) {
        return std::nullopt;
    }
    if (x_dims.size() == 3) {
        const int64_t S = x_dims[0], H = x_dims[1], D = x_dims[2];
        const Dims    expected{ S, 1, D };
        if (*cos_pad == expected && *sin_pad == expected) {
            return LayoutInfo{ DataLayoutKind::kRank3SHD, 1, H, S, D };
        }
        return std::nullopt;
    }
    if (x_dims.size() == 4) {
        const int64_t d0 = x_dims[0], d1 = x_dims[1], d2 = x_dims[2], d3 = x_dims[3];
        // Prefer [B, H, S, D] when cache is [B, 1, S, D].
        const Dims    bhsd_expected{ d0, 1, d2, d3 };
        if (*cos_pad == bhsd_expected && *sin_pad == bhsd_expected) {
            return LayoutInfo{ DataLayoutKind::kRank4BHSD, d0, d1, d2, d3 };
        }
        // Support [B, S, H, D] when cache is [B, S, 1, D].
        const Dims bshd_expected{ d0, d1, 1, d3 };
        if (*cos_pad == bshd_expected && *sin_pad == bshd_expected) {
            return LayoutInfo{ DataLayoutKind::kRank4BSHD, d0, d2, d1, d3 };
        }
    }
    return std::nullopt;
}

bool VerifyConstantHalfDuplicate(Value value, int64_t rows, int64_t half, const TensorDataContext * constants) {
    if (!constants || !constants->IsInitializer(value)) {
        return false;
    }
    const auto dtype  = ValueDtype(value);
    const bool is_f32 = dtype.isa<Float32Type>();
    const bool is_f16 = dtype.isa<Float16Type>();
    if (!is_f32 && !is_f16) {
        return false;
    }
    const size_t elem_bytes = is_f32 ? sizeof(float) : sizeof(phi::dtype::float16);
    const auto   bytes      = constants->Find(value);
    if (!bytes) {
        return false;
    }
    const size_t row_elems = static_cast<size_t>(2 * half);
    if (rows <= 0 || half <= 0 || static_cast<size_t>(rows) > std::numeric_limits<size_t>::max() / row_elems ||
        static_cast<size_t>(rows) * row_elems > std::numeric_limits<size_t>::max() / elem_bytes ||
        bytes->size() != static_cast<size_t>(rows) * row_elems * elem_bytes) {
        return false;
    }
    const size_t half_bytes = static_cast<size_t>(half) * elem_bytes;
    const size_t row_bytes  = 2 * half_bytes;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t * row_ptr = bytes->data() + static_cast<size_t>(r) * row_bytes;
        if (std::memcmp(row_ptr, row_ptr + half_bytes, half_bytes) != 0) {
            return false;
        }
        for (int64_t i = 0; i < half; ++i) {
            if (is_f32) {
                float v = 0.0f;
                std::memcpy(&v, row_ptr + static_cast<size_t>(i) * sizeof(float), sizeof(float));
                if (!std::isfinite(v)) {
                    return false;
                }
            } else {
                phi::dtype::float16 h;
                std::memcpy(&h, row_ptr + static_cast<size_t>(i) * sizeof(h), sizeof(h));
                if (!std::isfinite(static_cast<float>(h))) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool SameBaseTensor(Value a, Value b, const TensorDataContext * constants) {
    if (a == b) {
        return true;
    }
    return a && b && a.type() == b.type() &&
           StripLastAxisSingletonViews(a, constants) == StripLastAxisSingletonViews(b, constants);
}

// Pure read-only verification that `cache_val` is provably duplicated along its
// last axis [0..D/2) == [D/2..D). Must perform ZERO IR or constant mutations.
bool CanProveDuplicateHalfCache(Value                     cache_val,
                                int64_t                   rows,
                                int64_t                   D,
                                Block &                   block,
                                const TensorDataContext * constants,
                                int                       depth = 0) {
    if (depth > 8 || !cache_val) {
        return false;
    }
    const Value base      = StripLastAxisSingletonViews(cache_val, constants);
    const auto  base_type = AsTensorType(base);
    if (!base_type || !glu_detail::IsFloatOrHalf(base_type.dtype())) {
        return false;
    }
    const Dims dims  = ValueDims(base);
    int64_t    count = 0;
    if (dims.empty() || dims.back() != D || (D % 2) != 0 || !static_tensor::Product(dims, &count) ||
        count != rows * D) {
        return false;
    }
    const int64_t half = D / 2;

    // Case A: Constant initializer with bit-exact finite duplicate halves.
    if (constants != nullptr && constants->IsInitializer(base)) {
        return VerifyConstantHalfDuplicate(base, rows, half, constants);
    }

    auto * op = base.defining_op();
    if (!op || op->GetParent() != &block) {
        return false;
    }

    // Case B1: Concat(u, u, axis=-1) with provably identical SSA value `u`.
    if (IsNamed(op, "pd_op.concat") && op->num_operands() == 2 && op->num_results() == 1 && PlainConcatAttributes(op)) {
        const int64_t rank      = static_cast<int64_t>(dims.size());
        const auto    axis_attr = op->attribute("axis");
        const auto    axis_opt  = axis_attr ? ReadIntegerAttr(axis_attr) : std::optional<int64_t>{ 0 };
        if (!axis_opt) {
            return false;
        }
        int64_t axis = *axis_opt;
        if (axis < 0) {
            axis += rank;
        }
        if (axis != rank - 1) {
            return false;
        }
        const Value u0      = op->operand_source(0);
        const Value u1      = op->operand_source(1);
        int64_t     u_count = 0;
        return u0 && u1 && ValueDtype(u0) == base_type.dtype() && SameBaseTensor(u0, u1, constants) &&
               !ValueDims(u0).empty() && ValueDims(u0).back() == half &&
               static_tensor::Product(ValueDims(u0), &u_count) && u_count == rows * half;
    }

    // Case B2: Tile(u, repeat_times=[1, ..., 1, 2]).
    if (IsNamed(op, "pd_op.tile") && op->num_operands() == 1 && op->num_results() == 1 && PlainTileAttributes(op)) {
        const auto  repeats = ReadIntegerArrayAttr(op->attribute("repeat_times"));
        const Value u       = op->operand_source(0);
        int64_t     u_count = 0;
        if (!repeats || repeats->size() != dims.size() || repeats->back() != 2 || !u ||
            ValueDtype(u) != base_type.dtype() || ValueDims(u).empty() || ValueDims(u).back() != half ||
            !static_tensor::Product(ValueDims(u), &u_count) || u_count != rows * half) {
            return false;
        }
        for (size_t i = 0; i + 1 < repeats->size(); ++i) {
            if ((*repeats)[i] != 1) {
                return false;
            }
        }
        return true;
    }

    // Case B3: Cos/Sin(arg) where `arg` has provably duplicate halves.
    if ((IsNamed(op, "pd_op.cos") || IsNamed(op, "pd_op.sin")) && op->num_operands() == 1 && op->num_results() == 1 &&
        glu_detail::PlainFloatOpAttributes(op)) {
        const Value arg = op->operand_source(0);
        return arg && ValueDtype(arg) == base_type.dtype() && ValueDims(arg) == dims &&
               CanProveDuplicateHalfCache(arg, rows, D, block, constants, depth + 1);
    }

    // Case B4: Cast(arg, dtype) where `arg` is FP32/FP16 with duplicate halves.
    if (IsNamed(op, "pd_op.cast") && op->num_operands() == 1 && op->num_results() == 1 && PlainCastAttributes(op)) {
        const Value arg = op->operand_source(0);
        return arg && glu_detail::IsFloatOrHalf(ValueDtype(arg)) && ValueDims(arg) == dims &&
               CanProveDuplicateHalfCache(arg, rows, D, block, constants, depth + 1);
    }

    return false;
}

using HalfCacheKey = std::tuple<Value, int64_t, int64_t, int64_t>;
using HalfCacheMap = std::map<HalfCacheKey, Value>;

Value EnsureCacheShape(Value value, int64_t B, int64_t S, int64_t half, Block & block) {
    const Dims target{ B, S, half };
    if (ValueDims(value) == target) {
        return value;
    }
    auto *                 ctx = value.type().ir_context();
    std::vector<Attribute> shape_attrs;
    shape_attrs.reserve(3);
    for (int64_t d : target) {
        shape_attrs.push_back(Int64Attribute::get(ctx, d));
    }
    const auto out_type = MakeTensorType(ctx, ValueDtype(value), target);
    auto *     reshape  = InsertOpAt(block, InsertionPointAfterValue(value, block), "pd_op.reshape",
                                     {
                                    value
    },
                                     { { "shape", ArrayAttribute::get(ctx, shape_attrs) } }, out_type);
    return reshape ? reshape->result(0) : Value{};
}

// Materialize the compact `[B, S, D/2]` half cache after CanProveDuplicateHalfCache
// has succeeded. Cached per `(base, B, S, D/2)` so Q and K (and layers) share one cache.
Value EmitHalfCache(Value               cache_val,
                    int64_t             B,
                    int64_t             S,
                    int64_t             D,
                    Block &             block,
                    TensorDataContext * constants,
                    HalfCacheMap *      cache_map) {
    const int64_t      half = D / 2;
    const HalfCacheKey orig_key{ cache_val, B, S, half };
    if (auto it = cache_map->find(orig_key); it != cache_map->end()) {
        return it->second;
    }
    const Value        base = StripLastAxisSingletonViews(cache_val, constants);
    const HalfCacheKey base_key{ base, B, S, half };
    if (auto it = cache_map->find(base_key); it != cache_map->end()) {
        cache_map->emplace(orig_key, it->second);
        return it->second;
    }

    const Type    dtype = ValueDtype(base);
    auto *        ctx   = dtype.ir_context();
    const int64_t rows  = B * S;
    Value         result;

    // Case A: Constant initializer -> compact [B, S, D/2] constant buffer.
    if (constants != nullptr && constants->IsInitializer(base)) {
        const size_t elem_bytes = dtype.isa<Float32Type>() ? sizeof(float) : sizeof(phi::dtype::float16);
        const size_t half_bytes = static_cast<size_t>(half) * elem_bytes;
        const size_t row_bytes  = 2 * half_bytes;
        const auto   src_bytes  = constants->Find(base);
        auto         writer     = constants->CreateConstantWriter(static_cast<size_t>(rows) * half_bytes);
        for (int64_t r = 0; r < rows; ++r) {
            std::memcpy(writer.data() + static_cast<size_t>(r) * half_bytes,
                        src_bytes->data() + static_cast<size_t>(r) * row_bytes, half_bytes);
        }
        const auto compact_type = MakeTensorType(ctx, dtype, { B, S, half });
        result                  = constants->RegisterBuffer(block, compact_type, std::move(writer).Finish());
    } else {
        auto * op = base.defining_op();
        if (IsNamed(op, "pd_op.concat") || IsNamed(op, "pd_op.tile")) {
            result = EnsureCacheShape(op->operand_source(0), B, S, half, block);
        } else if (IsNamed(op, "pd_op.cos") || IsNamed(op, "pd_op.sin")) {
            const Value arg_half = EmitHalfCache(op->operand_source(0), B, S, D, block, constants, cache_map);
            if (!arg_half) {
                return Value{};
            }
            const auto out_type = MakeTensorType(ctx, dtype, { B, S, half });
            auto *     trig =
                InsertOpAt(block, InsertionPointAfterValue(arg_half, block), op->name(), { arg_half }, {}, out_type);
            result = trig ? trig->result(0) : Value{};
        } else if (IsNamed(op, "pd_op.cast")) {
            const Value arg_half = EmitHalfCache(op->operand_source(0), B, S, D, block, constants, cache_map);
            if (!arg_half) {
                return Value{};
            }
            const auto target_phi = dtype.isa<Float16Type>() ? phi::DataType::FLOAT16 : phi::DataType::FLOAT32;
            const auto out_type   = MakeTensorType(ctx, dtype, { B, S, half });
            auto *     cast =
                InsertOpAt(block, InsertionPointAfterValue(arg_half, block), "pd_op.cast",
                           {
                               arg_half
            },
                           { { "dtype", paddle::dialect::DataTypeAttribute::get(ctx, target_phi) } }, out_type);
            result = cast ? cast->result(0) : Value{};
        }
    }

    if (result) {
        cache_map->emplace(base_key, result);
        cache_map->emplace(orig_key, result);
    }
    return result;
}

bool TryFuseRotaryEmbedding(Operation *                 add,
                            Block &                     block,
                            std::vector<Value> *        outputs,
                            TensorDataContext *         constants,
                            HalfCacheMap *              cache_map,
                            ShapeConstraintIRAnalysis * shape_analysis) {
    if (!IsNamed(add, "pd_op.add") || add->num_operands() != 2 || add->num_results() != 1 ||
        !glu_detail::PlainFloatOpAttributes(add)) {
        return false;
    }
    const Value add_out  = add->result(0);
    const auto  out_type = AsTensorType(add_out);
    if (!out_type || !glu_detail::IsFloatOrHalf(out_type.dtype())) {
        return false;
    }
    const Dims out_dims  = ValueDims(add_out);
    int64_t    out_count = 0;
    if ((out_dims.size() != 3 && out_dims.size() != 4) || !static_tensor::Product(out_dims, &out_count)) {
        return false;
    }

    for (int add_side = 0; add_side < 2; ++add_side) {
        const Value sin_term = add->operand_source(add_side);
        const Value cos_term = add->operand_source(1 - add_side);
        if (!sin_term || !cos_term) {
            continue;
        }
        auto * mul_sin = sin_term.defining_op();
        auto * mul_cos = cos_term.defining_op();
        if (!IsNamed(mul_sin, "pd_op.multiply") || !IsNamed(mul_cos, "pd_op.multiply") ||
            mul_sin->GetParent() != &block || mul_cos->GetParent() != &block || mul_sin->num_operands() != 2 ||
            mul_sin->num_results() != 1 || mul_cos->num_operands() != 2 || mul_cos->num_results() != 1 ||
            !glu_detail::PlainFloatOpAttributes(mul_sin) || !glu_detail::PlainFloatOpAttributes(mul_cos)) {
            continue;
        }
        if (ValueDtype(sin_term) != out_type.dtype() || ValueDtype(cos_term) != out_type.dtype() ||
            ValueDims(sin_term) != out_dims || ValueDims(cos_term) != out_dims) {
            continue;
        }

        for (int sin_side = 0; sin_side < 2; ++sin_side) {
            const Value     rot_x    = mul_sin->operand_source(sin_side);
            const Value     sin_full = mul_sin->operand_source(1 - sin_side);
            RotateHalfMatch rot_match;
            if (!rot_x || !sin_full || ValueDtype(sin_full) != out_type.dtype() ||
                !MatchRotateHalf(rot_x, block, constants, &rot_match)) {
                continue;
            }
            if (ValueDims(rot_match.x) != out_dims) {
                continue;
            }

            // Find the matching `x` operand on the cos branch (commutatively).
            Value cos_full;
            if (mul_cos->operand_source(0) == rot_match.x) {
                cos_full = mul_cos->operand_source(1);
            } else if (mul_cos->operand_source(1) == rot_match.x) {
                cos_full = mul_cos->operand_source(0);
            } else {
                continue;
            }
            if (!cos_full || ValueDtype(cos_full) != out_type.dtype()) {
                continue;
            }

            const auto layout = MatchLayoutAndCacheBroadcast(out_dims, ValueDims(cos_full), ValueDims(sin_full));
            if (!layout) {
                continue;
            }
            const int64_t rows = layout->B * layout->S;
            if (!CanProveDuplicateHalfCache(cos_full, rows, layout->D, block, constants) ||
                !CanProveDuplicateHalfCache(sin_full, rows, layout->D, block, constants)) {
                continue;
            }

            // Validate the target pd_op.rotary_embedding contract BEFORE mutating IR.
            auto *       ctx       = add->ir_context();
            const bool   direct_4d = layout->kind == DataLayoutKind::kRank4BHSD;
            const Dims   rot_dims  = direct_4d ? out_dims : Dims{ layout->B, layout->S, layout->H * layout->D };
            const Type   rot_type  = DenseTensorType::get(ctx, out_type.dtype(), ::common::make_ddim(rot_dims),
                                                          out_type.data_layout(), out_type.lod(), out_type.offset());
            const Type   cache_t   = MakeTensorType(ctx, out_type.dtype(), { layout->B, layout->S, layout->D / 2 });
            AttributeMap rot_attrs{
                {"num_heads",             Int64Attribute::get(ctx, layout->H)},
                { "interleaved",          Int64Attribute::get(ctx, 0)        },
                { "rotary_embedding_dim", Int64Attribute::get(ctx, layout->D)},
            };
            try {
                const auto validated = paddle::dialect::ValidateRotaryEmbedding({ rot_type, cache_t, cache_t },
                                                                                rot_attrs, /*require_static=*/true);
                if (validated != rot_dims) {
                    continue;
                }
            } catch (const std::invalid_argument &) {
                continue;
            }

            // All checks passed: commit the fusion atomically.
            const Value cos_half =
                EmitHalfCache(cos_full, layout->B, layout->S, layout->D, block, constants, cache_map);
            const Value sin_half =
                EmitHalfCache(sin_full, layout->B, layout->S, layout->D, block, constants, cache_map);
            if (!cos_half || !sin_half) {
                continue;
            }

            Value rot_input = rot_match.x;
            if (!direct_4d) {
                std::vector<Attribute> in_shape;
                for (int64_t d : rot_dims) {
                    in_shape.push_back(Int64Attribute::get(ctx, d));
                }
                auto * pre = CreateOpBefore(add, block, "pd_op.reshape",
                                            {
                                                rot_match.x
                },
                                            { { "shape", ArrayAttribute::get(ctx, in_shape) } }, rot_type);
                if (!pre) {
                    continue;
                }
                rot_input = pre->result(0);
            }

            auto * rotary = CreateOpBefore(add, block, "pd_op.rotary_embedding", { rot_input, cos_half, sin_half },
                                           rot_attrs, rot_type);
            if (!rotary) {
                continue;
            }

            Value fused_out = rotary->result(0);
            if (!direct_4d) {
                std::vector<Attribute> out_shape;
                for (int64_t d : out_dims) {
                    out_shape.push_back(Int64Attribute::get(ctx, d));
                }
                auto * post = CreateOpBefore(add, block, "pd_op.reshape",
                                             {
                                                 fused_out
                },
                                             { { "shape", ArrayAttribute::get(ctx, out_shape) } }, out_type);
                if (!post) {
                    continue;
                }
                fused_out = post->result(0);
            }

            if (shape_analysis != nullptr) {
                shape_analysis->ShareShapeOrData(add_out, fused_out);
            }
            ReplaceValueAndOutputs(add_out, fused_out, outputs);
            add->Erase();

            // Clean up matched internal ops in reverse topological order ONLY if dead
            // and not exported. Shared intermediates remain untouched.
            EraseIfDead(mul_cos, outputs);
            EraseIfDead(mul_sin, outputs);
            EraseIfDead(rot_match.concat_op, outputs);
            EraseIfDead(rot_match.neg_op, outputs);
            EraseIfDead(rot_match.hi_op, outputs);
            if (rot_match.lo_op != rot_match.hi_op) {
                EraseIfDead(rot_match.lo_op, outputs);
            }
            return true;
        }
    }
    return false;
}

}  // namespace

RotaryEmbeddingFusionPass::RotaryEmbeddingFusionPass() : ::pir::Pass("rotary_embedding_fusion_pass", 2) {}

bool RotaryEmbeddingFusionPass::CanApplyOn(::pir::Operation * op) const {
    return op != nullptr && op->isa<::pir::ModuleOp>();
}

void RotaryEmbeddingFusionPass::Run(::pir::Operation * op) {
    auto module_op = op ? op->dyn_cast<::pir::ModuleOp>() : ::pir::ModuleOp{};
    if (!module_op) {
        return;
    }
    Block &                     block          = module_op.block();
    auto *                      outputs        = ::pir::GraphOutputs(*this);
    auto *                      constants      = ::pir::GraphTensors(*this);
    ShapeConstraintIRAnalysis * shape_analysis = nullptr;
    if (auto * program = op->GetParentProgram()) {
        shape_analysis = &ShapeAnalysisManager::Instance().Get(program);
    }

    // Snapshot candidate Add ops so insertions and safe dead-op erasures cannot
    // invalidate block iteration.
    std::vector<Operation *> candidates;
    for (auto & candidate : block) {
        if (IsNamed(&candidate, "pd_op.add")) {
            candidates.push_back(&candidate);
        }
    }

    HalfCacheMap cache_map;
    for (auto * add : candidates) {
        if (add == nullptr || add->GetParent() != &block) {
            continue;
        }
        TryFuseRotaryEmbedding(add, block, outputs, constants, &cache_map, shape_analysis);
    }
}

std::unique_ptr<::pir::Pass> CreateRotaryEmbeddingFusionPass() {
    return std::make_unique<RotaryEmbeddingFusionPass>();
}

}  // namespace pir

REGISTER_IR_PASS(rotary_embedding_fusion_pass, pir::RotaryEmbeddingFusionPass);
