// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "paddle/common/slice_geometry.h"
#include "paddle/fluid_meta/pir/transforms/general/glu_fusion_utils.h"

namespace pir {

struct SliceCandidate {
    Operation * op    = nullptr;
    size_t      order = 0;
    Value       source;
    int64_t     axis  = 0;
    int64_t     start = 0;
    int64_t     end   = 0;
};

// Match a canonical single-operand, single-axis, unit-stride pd_op.slice whose
// sliced axis has a statically known positive extent. Unsliced axes may remain
// dynamic (-1).
inline bool ExtractSliceCandidate(Operation * op, size_t order, SliceCandidate * out) {
    if (!IsNamed(op, "pd_op.slice") || op->num_operands() != 1 || op->num_results() != 1 ||
        !glu_detail::PlainSliceAttributes(op)) {
        return false;
    }
    const Value source = op->operand_source(0);
    const Value result = op->result(0);
    if (!source || !result) {
        return false;
    }
    const auto src_type = source.type().dyn_cast<DenseTensorType>();
    const auto dst_type = result.type().dyn_cast<DenseTensorType>();
    if (!src_type || !dst_type || !glu_detail::SameMetadata(src_type, dst_type) || src_type.dims().size() <= 0 ||
        dst_type.dims().size() <= 0) {
        return false;
    }
    const std::vector<int64_t> src_dims = ::common::vectorize<int64_t>(src_type.dims());
    const std::vector<int64_t> dst_dims = ::common::vectorize<int64_t>(dst_type.dims());
    if (src_dims.empty() || src_dims.size() != dst_dims.size()) {
        return false;
    }

    const auto starts = ReadIntegerArrayAttr(op->attribute("starts"));
    const auto ends   = ReadIntegerArrayAttr(op->attribute("ends"));
    const auto axes   = ReadIntegerArrayAttr(op->attribute("axes"));
    if (!starts || !ends || !axes || axes->size() != 1 || starts->size() != 1 || ends->size() != 1) {
        return false;
    }
    if (op->HasAttribute("strides")) {
        const auto strides = ReadIntegerArrayAttr(op->attribute("strides"));
        if (!strides || strides->size() != 1 || (*strides)[0] != 1) {
            return false;
        }
    }

    const auto rank = static_cast<int64_t>(src_dims.size());
    int64_t    axis = (*axes)[0];
    if (axis < -rank || axis >= rank) {
        return false;
    }
    if (axis < 0) {
        axis += rank;
    }

    const int64_t extent = src_dims[static_cast<size_t>(axis)];
    if (extent <= 0) {
        return false;
    }

    const auto range = ::common::NormalizeSliceRange(extent, (*starts)[0], (*ends)[0], 1);
    if (range.size <= 0 || range.start < 0 || range.end > extent || range.end - range.start != range.size) {
        return false;
    }

    // Verify result dimensions agree with the sliced input; pre-inference -1
    // placeholders on the sliced axis or unsliced axes are allowed when the
    // source dimension is already static, but never weaken a static output dim.
    for (size_t d = 0; d < src_dims.size(); ++d) {
        const int64_t expected = static_cast<int64_t>(d) == axis ? range.size : src_dims[d];
        if (expected >= 0) {
            if (dst_dims[d] >= 0 && dst_dims[d] != expected) {
                return false;
            }
        } else if (dst_dims[d] >= 0) {
            return false;
        }
    }

    out->op     = op;
    out->order  = order;
    out->source = source;
    out->axis   = axis;
    out->start  = range.start;
    out->end    = range.end;
    return true;
}

}  // namespace pir
