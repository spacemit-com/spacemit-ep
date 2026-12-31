// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "core/spine_exception.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_rule_functions.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/gather_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/grid_sample_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/rotary_embedding_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/common/conv_transpose_geometry.h"
#include "paddle/common/ddim.h"
#include "paddle/common/einsum_shape.h"
#include "paddle/common/pad_geometry.h"
#include "paddle/common/shape_expression.h"
#include "paddle/common/tile_geometry.h"
#include "paddle/phi_meta/core/dim_utils.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/yolo_decode_utils.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/dialect/shape/utils/dim_expr.h"
#include "paddle/pir/include/dialect/shape/utils/dim_expr_builder.h"
#include "paddle/pir/include/dialect/shape/utils/shape_or_data_expr.h"

namespace paddle {
namespace dialect {

namespace {

using symbol::DimExpr;
namespace expr = ::common::shape_expr;

DimExpr C(int64_t v) {
    return DimExpr{ v };
}

std::vector<DimExpr> GetShape(::pir::InferSymbolicShapeContext * ctx, ::pir::Value v) {
    if (ctx->HasShapeOrDataForValue(v)) {
        return ctx->GetShapeOrDataForValue(v).shape();
    }
    ctx->SetSymbolForValueByStaticShape(v);
    return ctx->GetShapeOrDataForValue(v).shape();
}

void SetShape(::pir::InferSymbolicShapeContext * ctx, ::pir::Value v, const std::vector<DimExpr> & dims) {
    ctx->SetShapeOrDataForValue(v, symbol::TensorShapeOrDataDimExprs(dims));
}

std::optional<std::vector<DimExpr>> GetData(::pir::InferSymbolicShapeContext * ctx, ::pir::Value v) {
    if (!v || !ctx->HasShapeOrDataForValue(v)) {
        return std::nullopt;
    }
    const auto & entry = ctx->GetShapeOrDataForValue(v);
    if (!entry.isa<symbol::TensorShapeOrDataDimExprs>() || !entry.data() ||
        entry.shape().size() > 1 || entry.data()->size() > expr::kMaxElements) {
        return std::nullopt;
    }
    return entry.data().value();
}

std::optional<int64_t> Integer(const DimExpr & term) {
    if (!term.isa<int64_t>()) return std::nullopt;
    return term.Get<int64_t>();
}

void SetViewShape(::pir::InferSymbolicShapeContext * ctx, ::pir::Operation * op, const std::vector<DimExpr> & dims) {
    const auto input = op->operand_source(0);
    const auto result = op->result(0);
    const auto type = result.type().dyn_cast<::pir::DenseTensorType>();
    if (type && (type.dtype().isa<::pir::Int32Type>() || type.dtype().isa<::pir::Int64Type>()) && dims.size() <= 1) {
        if (auto values = GetData(ctx, input)) {
            const bool narrow = type.dtype().isa<::pir::Int32Type>() &&
                                input.type().cast<::pir::DenseTensorType>().dtype().isa<::pir::Int64Type>();
            const bool fits = !narrow || std::all_of(values->begin(), values->end(), [](const DimExpr & d) {
                return d.isa<int64_t>() && expr::FitsInt32(d.Get<int64_t>());
            });
            const auto count = dims.empty() ? std::optional<int64_t>{1} : Integer(dims[0]);
            if (fits && count == static_cast<int64_t>(values->size())) {
                ctx->SetShapeOrDataForValue(result, symbol::TensorShapeOrDataDimExprs(dims, *values));
                return;
            }
        }
    }
    SetShape(ctx, result, dims);
}

bool PreserveDeclaredShape(::pir::Operation * op, ::pir::InferSymbolicShapeContext * ctx) {
    auto type = op->result(0).type().dyn_cast<::pir::DenseTensorType>();
    if (!type) {
        return false;
    }
    std::vector<DimExpr> dims;
    for (int i = 0; i < type.dims().size(); ++i) {
        const auto dim = type.dims()[i];
        // Runtime shape values are unavailable: retain known dimensions and
        // assign independent symbols to unknown ones, without inventing an
        // equality with the corresponding input axis.
        dims.push_back(dim >= 0 ? C(dim) : DimExpr{ ctx->GetNextSymName() });
    }
    SetShape(ctx, op->result(0), dims);
    return true;
}

DimExpr OutputSize(const DimExpr & in, const DimExpr & k, int64_t s, int64_t p, int64_t d) {
    // `p` is the TOTAL padding along the axis (begin + end). ONNX spells conv /
    // pool padding as [top, left, bottom, right] (4 entries) or a symmetric
    // [ph, pw] pair (2 entries). A 224->112 3x3 s2 conv uses the asymmetric
    // [0,0,1,1] (total 1); reading half the padding ("2 * pads[0]") under-counts
    // by one and shrinks every downsampled feature map.
    return (in + C(p) - C(d) * (k - C(1)) - C(1)) / C(s) + C(1);
}

// Total padding along one spatial axis from an ONNX pads vector.
// begin/end index the [begin, end] entries of the 4-entry form; a 2-entry
// vector is symmetric ([ph, pw]) so the total is 2 * the single entry.
inline int64_t PadTotal(const std::vector<int64_t> & pads, size_t begin, size_t end) {
    if (pads.size() > end) {
        return pads[begin] + pads[end];
    }
    if (pads.size() > begin) {
        return 2 * pads[begin];
    }
    return 0;
}

DimExpr BroadcastDim(const DimExpr & a, const DimExpr & b) {
    if (a == b) return a;
    if (a == C(1)) return b;
    if (b == C(1)) return a;
    symbol::DimExprBuilder builder;
    return builder.Broadcast(a, b);
}

// Right-aligned broadcast of two rank-1 dim lists.
std::vector<DimExpr> BroadcastDims(const std::vector<DimExpr> & a, const std::vector<DimExpr> & b) {
    const size_t         n = std::max(a.size(), b.size());
    std::vector<DimExpr> out(n);
    for (size_t i = 0; i < n; ++i) {
        const DimExpr & da = (i < a.size()) ? a[a.size() - 1 - i] : C(1);
        const DimExpr & db = (i < b.size()) ? b[b.size() - 1 - i] : C(1);
        out[n - 1 - i] = BroadcastDim(da, db);
    }
    return out;
}

std::vector<int64_t> IntArrayAttr(::pir::Operation * op, const std::string & key) {
    auto attr = op->attribute(key);
    if (!attr) {
        return {};
    }
    if (auto array = attr.dyn_cast<IntArrayAttribute>()) {
        return array.data().GetData();
    }
    auto arr = attr.dyn_cast<::pir::ArrayAttribute>();
    if (!arr) {
        return {};
    }
    std::vector<int64_t> out;
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        if (auto value = arr.at(i).dyn_cast<::pir::Int64Attribute>()) {
            out.push_back(value.data());
        } else {
            out.push_back(arr.at(i).dyn_cast<::pir::Int32Attribute>().data());
        }
    }
    return out;
}

std::optional<std::vector<int64_t>> ViewArgument(::pir::Operation * op, const std::string & name) {
    if (op->attribute(name)) {
        return IntArrayAttr(op, name);
    }
    if (op->num_operands() > 1) return ReadAssignValueIntegers(op->operand_source(1));
    return std::nullopt;
}

int64_t IntAttr(::pir::Operation * op, const std::string & key, int64_t def = 0) {
    auto attr = op->attribute(key);
    if (!attr) {
        return def;
    }
    if (auto value = attr.dyn_cast<::pir::Int64Attribute>()) return value.data();
    if (auto value = attr.dyn_cast<::pir::Int32Attribute>()) return value.data();
    throw std::invalid_argument("PIR shape attribute requires an integer");
}

std::string StrAttr(::pir::Operation * op, const std::string & key, const std::string & def = "") {
    auto attr = op->attribute(key);
    if (!attr) {
        return def;
    }
    return attr.dyn_cast<::pir::StrAttribute>().AsString();
}

bool BoolAttr(::pir::Operation * op, const std::string & key, bool def = false) {
    auto attr = op->attribute(key);
    if (!attr) {
        return def;
    }
    return attr.dyn_cast<::pir::BoolAttribute>().data();
}

}  // namespace

namespace infer_symbolic {

using Context = ::pir::InferSymbolicShapeContext;

bool Einsum(::pir::Operation * op, Context * ctx, const std::string &) {
    const auto equation = op->attribute<::pir::StrAttribute>("equation");
    if (!equation || !op->num_operands() || op->num_results() != 1) return false;
    std::vector<std::vector<DimExpr>> shapes;
    for (auto input : op->operands_source()) {
        if (!input) return false;
        shapes.push_back(GetShape(ctx, input));
    }
    auto dims = ::common::EinsumOutputShape(equation.AsString(), shapes,
        [ctx](const DimExpr & a, const DimExpr & b) {
            ctx->AddBroadcastableCstr(a, b);
            return symbol::DimExprBuilder().Broadcast(a, b);
        },
        [ctx](const DimExpr & a, const DimExpr & b) {
            ctx->AddEqualCstr(a, b);
            return b.isa<int64_t>() ? b : a;
        });
    if (!dims) return PreserveDeclaredShape(op, ctx);
    const auto declared = op->result(0).type().dyn_cast<::pir::DenseTensorType>();
    if (declared && dims->size() == static_cast<size_t>(declared.dims().size())) {
        for (size_t i = 0; i < dims->size(); ++i) {
            if (declared.dims()[i] >= 0) {
                ctx->AddEqualCstr((*dims)[i], C(declared.dims()[i]));
                (*dims)[i] = C(declared.dims()[i]);
            }
        }
    }
    SetShape(ctx, op->result(0), *dims);
    return true;
}

bool Normalization(::pir::Operation * op, Context * ctx, const std::string & name) {
    const auto types = InferenceInputTypes(op->operands_source());
    InferExtendedNormalization(name, types, op->attributes());
    auto shape = GetShape(ctx, op->operand_source(0));
    SetShape(ctx, op->result(0), shape);
    int64_t axis = NormalizationInteger(op->attributes(), "axis", -1);
    if (axis < 0) axis += shape.size();
    auto stats = shape;
    for (size_t i = axis; i < stats.size(); ++i) stats[i] = C(1);
    for (uint32_t i = 1; i < op->num_results(); ++i) SetShape(ctx, op->result(i), i == 3 ? shape : stats);
    return true;
}

bool LayerNorm(::pir::Operation * op, Context * ctx, const std::string &) {
    const auto types = InferenceInputTypes(op->operands_source());
    ValidateLayerNorm(types, op->attributes());
    SetShape(ctx, op->result(0), GetShape(ctx, op->operand_source(0)));
    return true;
}

bool DeformConv(::pir::Operation * op, Context * ctx, const std::string & name) {
    const auto result = InferMetaForOp(name, op->operands_source(), op->attributes());
    const auto dims = result.at(0).cast<::pir::DenseTensorType>().dims();
    SetShape(ctx, op->result(0), {C(dims[0]), C(dims[1]), C(dims[2]), C(dims[3])});
    return true;
}

bool PatchEmbed(::pir::Operation * op, Context * ctx, const std::string & name) {
    const auto types  = InferenceInputTypes(op->operands_source());
    const auto schema = name == "pd_op.patch_embed_mmt4d" ? ValidatePatchEmbedMmt4d(types, op->attributes(), false) :
                                                            ValidatePatchEmbed(types, op->attributes(), false);
    const auto x      = GetShape(ctx, op->operand_source(0));
    if (x.size() != 4) {
        return false;
    }
    const bool    nhwc = (schema.data_format == "NHWC");
    const DimExpr n    = x[0];
    const DimExpr h    = nhwc ? x[1] : x[2];
    const DimExpr w    = nhwc ? x[2] : x[3];
    const DimExpr c    = nhwc ? x[3] : x[1];
    ctx->AddEqualCstr(c, C(schema.ic));

    const DimExpr hp = h / C(schema.ph);
    const DimExpr wp = w / C(schema.pw);
    const DimExpr p  = hp * wp;

    std::vector<DimExpr> out;
    if (schema.output_format == "NLC") {
        out = { n, p, C(schema.oc) };
    } else if (schema.output_format == "LC") {
        out = { (n.isa<int64_t>() && n.Get<int64_t>() == 1) ? p : (n * p), C(schema.oc) };
    } else {
        out = { n, hp, wp, C(schema.oc) };
    }
    for (size_t i = 0; i < out.size() && i < schema.out_dims.size(); ++i) {
        if (schema.out_dims[i] >= 0) {
            out[i] = C(schema.out_dims[i]);
        }
    }
    if (name == "pd_op.patch_embed_mmt4d") {
        const auto has_res = op->attribute("has_residual").dyn_cast<::pir::BoolAttribute>();
        if (has_res && has_res.data() && op->num_operands() > 5 && op->operand_source(5)) {
            const auto res = GetShape(ctx, op->operand_source(5));
            if (res.size() == out.size()) {
                for (size_t i = 0; i < out.size(); ++i) {
                    ctx->AddEqualCstr(out[i], res[i]);
                }
            }
        }
    }
    SetShape(ctx, op->result(0), out);
    return true;
}

bool GridSample(::pir::Operation * op, Context * ctx, const std::string &) {
    const auto types = InferenceInputTypes(op->operands_source());
    ValidateGridSample(types, op->attributes(), false);
    const auto x = GetShape(ctx, op->operand_source(0));
    const auto grid = GetShape(ctx, op->operand_source(1));
    if (x.size() != 4 || grid.size() != 4) return false;
    ctx->AddEqualCstr(x[0], grid[0]);
    ctx->AddEqualCstr(grid[3], C(2));
    const bool channels_last = StrAttr(op, "data_format", "NCHW") == "NHWC";
    SetShape(ctx, op->result(0), ::common::GridSampleOutputShape(x, grid, channels_last));
    return true;
}

bool RotaryEmbedding(::pir::Operation * op, Context * ctx, const std::string &) {
    const auto types = InferenceInputTypes(op->operands_source());
    ValidateRotaryEmbedding(types, op->attributes(), false);
    SetShape(ctx, op->result(0), GetShape(ctx, op->operand_source(0)));
    return true;
}

bool Attention(::pir::Operation * op, Context * ctx, const std::string & name) {
    const auto types = InferenceInputTypes(op->operands_source());
    const auto dims = name == "pd_op.swin_attention" ? ValidateSwinAttention(types, op->attributes(), false) :
                                                       ValidateAttention(types, op->attributes(), false);
    auto result = GetShape(ctx, op->operand_source(2));
    for (size_t i = 0; i < result.size(); ++i) if (dims[i] >= 0) result[i] = C(dims[i]);
    SetShape(ctx, op->result(0), result);
    return true;
}

bool YoloDecode(::pir::Operation * op, Context * ctx, const std::string &) {
    const auto types = InferenceInputTypes(op->operands_source());
    auto dims = ValidateYoloDecode(types, op->attributes(), false);
    auto raw  = GetShape(ctx, op->operand_source(0));
    // The result is channel major whichever layout the raw declares: its
    // position axis is raw[2] for NCW and raw[1] for NWC.
    const size_t position = YoloDecodePositionMajor(op->attributes()) ? 1 : 2;
    SetShape(ctx, op->result(0), {dims[0] >= 0 ? C(dims[0]) : raw[0], C(dims[1]),
                                 dims[2] >= 0 ? C(dims[2]) : raw[position]});
    return true;
}

bool Glu(::pir::Operation * op, Context * ctx, const std::string & name) {
    if (op->num_operands() != 2 || op->num_results() != 1 || !op->operand_source(0) || !op->operand_source(1)) {
        return false;
    }
    if (const auto prec = op->attribute("precision")) {
        const auto str = prec.dyn_cast<::pir::StrAttribute>();
        if (!str || str.AsString() != "float") {
            return false;
        }
    }
    const auto x_type    = op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
    const auto gate_type = op->operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
    if (!x_type || !gate_type || x_type.dims().size() < 0 || gate_type.dims().size() < 0 ||
        x_type.dtype() != gate_type.dtype() ||
        (!x_type.dtype().isa<::pir::Float32Type>() && !x_type.dtype().isa<::pir::Float16Type>())) {
        return false;
    }
    if (name == "pd_op.geglu") {
        if (const auto approx = op->attribute("approximate")) {
            const auto str = approx.dyn_cast<::pir::StrAttribute>();
            if (!str || (str.AsString() != "none" && str.AsString() != "tanh")) {
                return false;
            }
        }
    }
    auto x    = GetShape(ctx, op->operand_source(0));
    auto gate = GetShape(ctx, op->operand_source(1));
    if (x.size() != gate.size()) {
        return false;
    }
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i].isa<int64_t>() && gate[i].isa<int64_t>() && x[i].Get<int64_t>() != gate[i].Get<int64_t>()) {
            return false;
        }
    }
    std::vector<DimExpr> out;
    out.reserve(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        ctx->AddEqualCstr(x[i], gate[i]);
        out.push_back(gate[i].isa<int64_t>() ? gate[i] : x[i]);
    }
    SetShape(ctx, op->result(0), out);
    return true;
}

bool Unary(::pir::Operation * op, Context * ctx, const std::string &) {
    SetShape(ctx, op->result(0), GetShape(ctx, op->operand_source(0)));
    return true;
}

bool Binary(::pir::Operation * op, Context * ctx, const std::string & name) {
    auto x = GetShape(ctx, op->operand_source(0));
    auto y = GetShape(ctx, op->operand_source(1));
    auto result = BroadcastDims(x, y);
    const auto type = op->result(0).type().dyn_cast<::pir::DenseTensorType>();
    if (type && result.size() <= 1 && (type.dtype().isa<::pir::Int32Type>() || type.dtype().isa<::pir::Int64Type>()) &&
        (name == "pd_op.add" || name == "pd_op.subtract" || name == "pd_op.multiply" || name == "pd_op.divide")) {
        const auto lhs = GetData(ctx, op->operand_source(0)), rhs = GetData(ctx, op->operand_source(1));
        if (lhs && rhs) {
            if (auto values = expr::BroadcastBinary(name, *lhs, *rhs, type.dtype().isa<::pir::Int32Type>(), Integer)) {
                std::vector<DimExpr> data(values->begin(), values->end());
                ctx->SetShapeOrDataForValue(op->result(0), symbol::TensorShapeOrDataDimExprs(result, data));
                return true;
            }
        }
    }
    SetShape(ctx, op->result(0), result);
    return true;
}

bool Nary(::pir::Operation * op, Context * ctx, const std::string &) {
    if (op->num_operands() == 0 || op->num_results() != 1) {
        return false;
    }
    for (uint32_t i = 0; i < op->num_operands(); ++i) {
        if (!op->operand_source(i)) {
            return false;
        }
    }
    auto result = GetShape(ctx, op->operand_source(0));
    for (uint32_t i = 1; i < op->num_operands(); ++i) {
        result = BroadcastDims(result, GetShape(ctx, op->operand_source(i)));
    }
    SetShape(ctx, op->result(0), result);
    return true;
}

bool Where(::pir::Operation * op, Context * ctx, const std::string &) {
    if (op->num_operands() < 3) return false;
    const auto condition = GetShape(ctx, op->operand_source(0));
    const auto x = GetShape(ctx, op->operand_source(1));
    const auto y = GetShape(ctx, op->operand_source(2));
    const auto rank = std::max({condition.size(), x.size(), y.size()});
    std::vector<DimExpr> output(rank, C(1));
    symbol::DimExprBuilder builder;
    for (const auto * shape : {&condition, &x, &y}) {
        const auto leading = rank - shape->size();
        for (size_t i = 0; i < shape->size(); ++i) {
            auto & dim = output[leading + i];
            dim = builder.Broadcast(dim, (*shape)[i]);
        }
    }
    SetShape(ctx, op->result(0), output);
    return true;
}

bool DynamicQuantize(::pir::Operation * op, Context * ctx, const std::string &) {
    if (op->num_operands() != 1 || op->num_results() != 3)
        SPINE_THROW_INVALID_ARGUMENT("DynamicQuantizeLinear requires three results");
    SetShape(ctx, op->result(0), GetShape(ctx, op->operand_source(0)));
    SetShape(ctx, op->result(1), {});
    SetShape(ctx, op->result(2), {});
    return true;
}

bool Lstm(::pir::Operation * op, Context * ctx, const std::string &) {
    SPINE_EXPECT(op->num_operands() >= 2 && op->operand_source(0) && op->operand_source(1) && op->num_results() == 3,
                 "pd_op.lstm_recurrence requires xw, r and three results");
    const auto xw = GetShape(ctx, op->operand_source(0));
    const auto r = GetShape(ctx, op->operand_source(1));
    SPINE_EXPECT(xw.size() == 3 && (r.size() == 2 || r.size() == 5),
                 "pd_op.lstm_recurrence requires rank-3 xw and rank-2 or packed rank-5 r");
    DimExpr hidden;
    if (r.size() == 2) {
        hidden = r[1];
    } else {
        const auto gate = Integer(xw[2]);
        SPINE_EXPECT(gate && *gate > 0 && *gate % 4 == 0,
                     "pd_op.lstm_recurrence with packed r requires static positive xw[2] divisible by 4");
        const auto r_type = op->operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
        SPINE_EXPECT(r_type && (r_type.dtype().isa<::pir::Float32Type>() || r_type.dtype().isa<::pir::Float16Type>()),
                     "pd_op.lstm_recurrence packed r requires FP32 or FP16");
        const int64_t h = *gate / 4;
        const bool r_f32 = r_type.dtype().isa<::pir::Float32Type>();
        const int64_t nb = r_f32 ? 16 : 32;
        const int64_t kb = 8;
        const auto g = Integer(r[0]), nc = Integer(r[1]), kc = Integer(r[2]),
                   inner0 = Integer(r[3]), inner1 = Integer(r[4]);
        const bool valid_inner = r_f32 ? (inner0 == kb && inner1 == nb)
                                       : ((inner0 == nb && inner1 == kb) || (inner0 == kb && inner1 == nb));
        SPINE_EXPECT(g == 4 && valid_inner && nc == (h + nb - 1) / nb && kc == (h + kb - 1) / kb,
                     "pd_op.lstm_recurrence packed r shape mismatch");
        hidden = C(h);
    }
    for (uint32_t slot : {3, 4}) {
        if (slot < op->num_operands() && op->operand_source(slot)) {
            const auto state = GetShape(ctx, op->operand_source(slot));
            SPINE_EXPECT(state.size() == 3, "pd_op.lstm_recurrence requires rank-3 initial states");
            ctx->AddEqualCstr(xw[1], state[1]);
            ctx->AddEqualCstr(hidden, state[2]);
        }
    }
    SetShape(ctx, op->result(0), {xw[0], C(1), xw[1], hidden});
    SetShape(ctx, op->result(1), {C(1), xw[1], hidden});
    SetShape(ctx, op->result(2), {C(1), xw[1], hidden});
    return true;
}

bool ArgReduce(::pir::Operation * op, Context * ctx, const std::string &) {
    auto out = GetShape(ctx, op->operand_source(0));
    auto axis = IntAttr(op, "axis", 0);
    const auto rank = static_cast<int64_t>(out.size());
    if (axis < -rank || axis >= rank) SPINE_THROW_INVALID_ARGUMENT("Arg reduction axis out of range");
    if (axis < 0) axis += rank;
    if (BoolAttr(op, "keepdims")) out[axis] = C(1);
    else out.erase(out.begin() + axis);
    SetShape(ctx, op->result(0), out);
    return true;
}

bool Reduce(::pir::Operation * op, Context * ctx, const std::string &) {
    auto       in      = GetShape(ctx, op->operand_source(0));
    const auto parameter = ViewArgument(op, "axis");
    if (!parameter && op->num_operands() > 1 && op->operand_source(1))
        SPINE_THROW_INVALID_ARGUMENT("Reduction axes must be a constant integer array");
    auto axes = parameter.value_or(std::vector<int64_t>{});
    const bool keepdim = BoolAttr(op, "keepdim");
    for (auto & a : axes) {
        if (a < 0) {
            a += static_cast<int64_t>(in.size());
        }
    }
    std::vector<DimExpr> out = in;
    if (axes.empty()) {
        out = keepdim ? std::vector<DimExpr>(in.size(), C(1)) : std::vector<DimExpr>{};
    } else if (keepdim) {
        for (auto a : axes) {
            out[a] = C(1);
        }
    } else {
        std::sort(axes.rbegin(), axes.rend());
        axes.erase(std::unique(axes.begin(), axes.end()), axes.end());
        for (auto a : axes) {
            out.erase(out.begin() + a);
        }
    }
    SetShape(ctx, op->result(0), out);
    return true;
}

bool Matmul(::pir::Operation * op, Context * ctx, const std::string &) {
    const auto trans_a = op->attribute<::pir::BoolAttribute>("transA");
    const auto trans_b = op->attribute<::pir::BoolAttribute>("transB");
    SetShape(ctx, op->result(0), phi::MatMulOutputDims(
        GetShape(ctx, op->operand_source(0)), GetShape(ctx, op->operand_source(1)),
        trans_a && trans_a.data(), trans_b && trans_b.data(), BroadcastDims,
        [ctx](const DimExpr & a, const DimExpr & b) { ctx->AddEqualCstr(a, b); }));
    return true;
}

bool ConvTranspose(::pir::Operation * op, Context * ctx, const std::string &) {
    if (op->num_operands() < 2) return false;
    const auto x_sym = GetShape(ctx, op->operand_source(0));
    const auto w_type = op->operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
    if (!w_type || x_sym.size() < 3 || x_sym.size() > 5 ||
        static_cast<size_t>(w_type.dims().size()) != x_sym.size()) return false;
    const auto w = ::common::vectorize<int64_t>(w_type.dims());
    const size_t spatial = x_sym.size() - 2;
    const auto format = StrAttr(op, "data_format", "NCHW");
    const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
    const auto strides = IntArrayAttr(op, "strides");
    const auto dilations = IntArrayAttr(op, "dilations");
    const auto pads = IntArrayAttr(op, "paddings");
    const auto output_padding = IntArrayAttr(op, "output_padding");
    const auto output_size = IntArrayAttr(op, "output_size");
    const int64_t groups = IntAttr(op, "groups", 1);
    const auto algorithm = StrAttr(op, "padding_algorithm", "NOTSET");
    std::vector<int64_t> x_static(x_sym.size());
    for (size_t i = 0; i < x_sym.size(); ++i) {
        x_static[i] = x_sym[i].isa<int64_t>() ? x_sym[i].dyn_cast<int64_t>() : -1;
    }
    auto x_cl = x_static;
    if (!last) {
        const auto channels = x_cl[1];
        x_cl.erase(x_cl.begin() + 1);
        x_cl.push_back(channels);
    }
    ::common::ConvTransposeGeometry geometry;
    if (!::common::ResolveConvTransposeGeometry(x_cl, w, strides, dilations, pads, output_padding, output_size,
                                                groups, algorithm, &geometry, /*allow_dynamic=*/true)) return false;
    std::vector<DimExpr> shape(x_sym.size());
    shape.front() = x_sym.front();
    const size_t ch_axis = last ? x_sym.size() - 1 : 1;
    shape[ch_axis] = C(geometry.output_shape.back());
    const bool same = algorithm == "SAME_UPPER" || algorithm == "SAME_LOWER";
    for (size_t axis = 0; axis < spatial; ++axis) {
        const size_t idx = last ? axis + 1 : axis + 2;
        if (geometry.output_shape[axis + 1] > 0) {
            shape[idx] = C(geometry.output_shape[axis + 1]);
        } else if (same) {
            shape[idx] = x_sym[idx] * C(geometry.strides[axis]);
        } else {
            const int64_t delta = (geometry.kernel[axis] - 1) * geometry.dilations[axis] + 1 +
                                  geometry.output_padding[axis] - geometry.pads[axis] -
                                  geometry.pads[axis + spatial];
            shape[idx] = (x_sym[idx] - C(1)) * C(geometry.strides[axis]) + C(delta);
        }
    }
    SetShape(ctx, op->result(0), shape);
    return true;
}

bool Conv(::pir::Operation * op, Context * ctx, const std::string & name) {
    auto x = GetShape(ctx, op->operand_source(0));
    auto w = GetShape(ctx, op->operand_source(1));
    const size_t expected_rank = name == "pd_op.conv1d" ? 3 : name == "pd_op.conv3d" ? 5 : 4;
    if (x.size() != expected_rank || w.size() != expected_rank)
        throw std::invalid_argument("Conv operand ranks must match the semantic op's spatial rank");
    const size_t spatial = x.size() - 2;
    auto strides = IntArrayAttr(op, "strides");
    auto pads = IntArrayAttr(op, op->HasAttribute("paddings") ? "paddings" : "pads");
    auto dilations = IntArrayAttr(op, "dilations");
    const auto format = StrAttr(op, "data_format", "NCHW");
    const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
    const auto algorithm = StrAttr(op, "padding_algorithm", "NOTSET");
    if ((!strides.empty() && strides.size() != spatial) || (!dilations.empty() && dilations.size() != spatial) ||
        (!pads.empty() && pads.size() != spatial && pads.size() != spatial * 2))
        throw std::invalid_argument("Conv symbolic shape geometry rank mismatch");
    auto result = x;
    result[last ? x.size() - 1 : 1] = w[0];
    for (size_t i = 0; i < spatial; ++i) {
        const size_t axis = last ? i + 1 : i + 2;
        const auto stride = strides.empty() ? 1 : strides[i];
        const auto dilation = dilations.empty() ? 1 : dilations[i];
        if (stride <= 0 || dilation <= 0) throw std::invalid_argument("Conv symbolic shape nonpositive stride/dilation");
        auto pad = pads.empty() ? 0 : pads[i] + pads[pads.size() == spatial ? i : i + spatial];
        if (algorithm == "SAME_UPPER" || algorithm == "SAME_LOWER" || algorithm == "SAME")
            result[axis] = (x[axis] + C(stride - 1)) / C(stride);
        else {
            if (algorithm == "VALID") pad = 0;
            result[axis] = OutputSize(x[axis], w[i + 2], stride, pad, dilation);
        }
    }
    SetShape(ctx, op->result(0), result);
    return true;
}

bool Pool(::pir::Operation * op, Context * ctx, const std::string & name) {
    auto x = GetShape(ctx, op->operand_source(0));
    const bool global = name == "pd_op.poolnd_global_avg" || name == "pd_op.poolnd_global_max";
    const auto format = StrAttr(op, "data_format", "NCHW");
    if (global) {
        if (x.size() < 3 || x.size() > 5) return false;
        const bool last = format == "NWC" || format == "NHWC" || format == "NDHWC";
        const bool first = format == "NCW" || format == "NCHW" || format == "NCDHW";
        if (!last && !first) return false;
        for (size_t axis = last ? 1 : 2; axis < x.size() - (last ? 1 : 0); ++axis) x[axis] = C(1);
        SetShape(ctx, op->result(0), x);
        return true;
    }
    if (x.size() < 3 || x.size() > 5) return false;
    const size_t spatial = x.size() - 2;
    auto out_shape = x;
    auto kernel = IntArrayAttr(op, "kernel_size");
    auto strides = IntArrayAttr(op, "strides");
    auto pads = IntArrayAttr(op, "paddings");
    auto dilations = IntArrayAttr(op, "dilations");
    const bool nhwc = format == "NWC" || format == "NHWC" || format == "NDHWC";
    const auto ceil = IntAttr(op, "ceil_mode", 0);
    const auto algorithm = StrAttr(op, "padding_algorithm", "NOTSET");
    if (ceil != 0 && ceil != 1) throw std::invalid_argument("Pool ceil_mode must be zero or one");
    symbol::DimExprBuilder builder;
    for (size_t i = 0; i < spatial; ++i) {
        const auto axis = nhwc ? i + 1 : i + 2;
        const auto k = kernel.empty() ? 1 : kernel[i], stride = strides.empty() ? 1 : strides[i];
        const auto dilation = dilations.empty() ? 1 : dilations[i];
        if (algorithm == "SAME" || algorithm == "SAME_UPPER" || algorithm == "SAME_LOWER") {
            out_shape[axis] = (x[axis] + C(stride - 1)) / C(stride);
            continue;
        }
        const auto total = algorithm == "VALID" ? 0 : (pads.empty() ? 0 : pads[i] + pads[pads.size() == spatial ? i : i + spatial]);
        const auto begin = algorithm == "VALID" || pads.empty() ? 0 : pads[i];
        const auto numerator = x[axis] + C(total - (k - 1) * dilation - 1) + C(stride) +
                               C(ceil ? stride - 1 : 0);
        // Clamp before division: negative integer division truncates
        // toward zero and must not turn an empty floor/ceil window into one.
        auto size = builder.Max(numerator, C(0)) / C(stride);
        if (ceil) size = builder.Min(size, (x[axis] + C(begin + stride - 1)) / C(stride));
        out_shape[axis] = builder.Max(size, C(0));
    }
    SetShape(ctx, op->result(0), out_shape);
    return true;
}

bool Concat(::pir::Operation * op, Context * ctx, const std::string &) {
    std::vector<DimExpr> out = GetShape(ctx, op->operand_source(0));
    const int64_t axis = IntAttr(op, "axis", 0) < 0 ? IntAttr(op, "axis", 0) + static_cast<int64_t>(out.size()) :
                                                      IntAttr(op, "axis", 0);
    if (axis < 0 || axis >= static_cast<int64_t>(out.size())) {
        return false;
    }
    DimExpr sum = C(0);
    for (uint32_t i = 0; i < op->num_operands(); ++i) {
        auto dims = GetShape(ctx, op->operand_source(i));
        sum       = sum + dims[axis];
    }
    out[axis] = sum;
    if (out.size() == 1 && axis == 0) {
        std::vector<DimExpr> out_data;
        bool                 all_have_data = true;
        for (uint32_t i = 0; i < op->num_operands(); ++i) {
            auto part = GetData(ctx, op->operand_source(i));
            if (!part || out_data.size() + part->size() > expr::kMaxElements) {
                all_have_data = false;
                break;
            }
            out_data.insert(out_data.end(), part->begin(), part->end());
        }
        if (all_have_data) {
            ctx->SetShapeOrDataForValue(
                op->result(0), symbol::TensorShapeOrDataDimExprs(std::move(out), std::move(out_data)));
            return true;
        }
    }
    SetShape(ctx, op->result(0), out);
    return true;
}

bool Split(::pir::Operation * op, Context * ctx, const std::string &) {
    auto          in   = GetShape(ctx, op->operand_source(0));
    const int64_t axis = IntAttr(op, "axis", 0) < 0 ? IntAttr(op, "axis", 0) + static_cast<int64_t>(in.size()) :
                                                      IntAttr(op, "axis", 0);
    if (axis < 0 || axis >= static_cast<int64_t>(in.size())) {
        return false;
    }
    const uint32_t n = op->num_results();
    if (n == 0) return false;
    auto sections = ViewArgument(op, "sections");
    if (!sections) sections = ViewArgument(op, "split");  // ONNX attribute spelling.
    if (sections && sections->size() != n) return false;
    const bool section_operand = op->num_operands() > 1 && op->operand_source(1);
    std::vector<std::vector<DimExpr>> out_shapes;
    out_shapes.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        auto dims = in;
        if (sections) {
            if ((*sections)[i] < 0) return false;
            dims[axis] = C((*sections)[i]);
        } else if (section_operand) {
            // An initializer/runtime section tensor is not necessarily
            // available to shape analysis. Its presence never implies an
            // equal split: retain declared lengths (e.g. YOLO's 64/80),
            // while propagating input symbols on all nonsplit axes.
            const auto type = op->result(i).type().dyn_cast<::pir::DenseTensorType>();
            if (!type || type.dims().size() != static_cast<int>(in.size())) return false;
            const int64_t length = type.dims()[axis];
            dims[axis] = length >= 0 ? C(length) : DimExpr{ctx->GetNextSymName()};
        } else {
            const auto count = static_cast<int64_t>(n);
            const bool smaller_last = op->HasAttribute("num_outputs");
            if (in[axis].isa<int64_t>()) {
                const auto extent = in[axis].dyn_cast<int64_t>();
                if (!smaller_last && extent % count) throw std::invalid_argument("Split equal parts require divisibility");
                const auto chunk = extent / count + (smaller_last && extent % count != 0);
                if (chunk && count - 1 > extent / chunk) throw std::invalid_argument("Split final section is negative");
                dims[axis] = C(i + 1 == n ? extent - chunk * (count - 1) : chunk);
            } else {
                const auto chunk = smaller_last ? (in[axis] + C(count - 1)) / C(count) : in[axis] / C(count);
                dims[axis] = smaller_last && i + 1 == n ? in[axis] - chunk * C(count - 1) : chunk;
            }
        }
        out_shapes.push_back(std::move(dims));
    }

    // Propagate 1D symbolic shape-vector data across split outputs (mirroring
    // pd_op.slice) so Shape -> Gather/Slice -> Split -> Reshape keeps data().
    if (in.size() == 1 && axis == 0) {
        if (auto in_data = GetData(ctx, op->operand_source(0))) {
            int64_t total = 0;
            bool    concrete = true;
            for (const auto & dims : out_shapes) {
                if (!dims[0].isa<int64_t>()) {
                    concrete = false;
                    break;
                }
                const int64_t len = dims[0].dyn_cast<int64_t>();
                if (len < 0) {
                    concrete = false;
                    break;
                }
                total += len;
            }
            if (concrete && total == static_cast<int64_t>(in_data->size())) {
                size_t cursor = 0;
                for (uint32_t i = 0; i < n; ++i) {
                    const auto len = static_cast<size_t>(out_shapes[i][0].dyn_cast<int64_t>());
                    std::vector<DimExpr> out_data(in_data->begin() + static_cast<ptrdiff_t>(cursor),
                                                  in_data->begin() + static_cast<ptrdiff_t>(cursor + len));
                    cursor += len;
                    ctx->SetShapeOrDataForValue(
                        op->result(i),
                        symbol::TensorShapeOrDataDimExprs(std::move(out_shapes[i]), std::move(out_data)));
                }
                return true;
            }
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        SetShape(ctx, op->result(i), out_shapes[i]);
    }
    return true;
}

bool Transpose(::pir::Operation * op, Context * ctx, const std::string &) {
    auto in   = GetShape(ctx, op->operand_source(0));
    auto perm = IntArrayAttr(op, "perm");
    if (perm.empty()) {
        for (size_t i = in.size(); i > 0; --i) {
            perm.push_back(static_cast<int64_t>(i - 1));
        }
    }
    std::vector<DimExpr> out(in.size());
    for (size_t i = 0; i < perm.size(); ++i) {
        out[i] = in[perm[i]];
    }
    SetShape(ctx, op->result(0), out);
    return true;
}

bool Shape(::pir::Operation * op, Context * ctx, const std::string &) {
    const auto shape = GetShape(ctx, op->operand_source(0));
    ctx->SetShapeOrDataForValue(op->result(0), symbol::TensorShapeOrDataDimExprs(
        {C(static_cast<int64_t>(shape.size()))}, shape));
    return true;
}

bool Reshape(::pir::Operation * op, Context * ctx, const std::string &) {
    (void)GetReshapeResultRoles(op);
    const auto input = GetShape(ctx, op->operand_source(0));
    std::vector<DimExpr> target;
    if (op->HasAttribute("shape")) {
        for (auto value : IntArrayAttr(op, "shape")) target.emplace_back(value);
    } else if (op->num_operands() == 2 && op->operand_source(1)) {
        auto data = GetData(ctx, op->operand_source(1));
        if (!data || data->size() > ::common::DDim::kMaxRank) {
            // No proof for this frame. Old bound extents may still be on
            // the result type and cannot be used to fold another target.
            const auto shape = GetShape(ctx, op->operand_source(1));
            const auto length = shape.size() == 1 ? Integer(shape[0]) : std::nullopt;
            const int rank = length && *length >= 0 && *length <= ::common::DDim::kMaxRank ?
                             static_cast<int>(*length) : op->result(0).type().cast<::pir::DenseTensorType>().dims().size();
            if (rank < 0) return true;
            std::vector<DimExpr> unresolved;
            for (int i = 0; i < rank; ++i) unresolved.emplace_back(ctx->GetNextSymName());
            SetShape(ctx, op->result(0), unresolved);
            return true;
        }
        target = std::move(*data);
    } else return false;
    if (target.size() > ::common::DDim::kMaxRank) return false;

    const auto attr = op->attribute("allowzero");
    const bool literal_zero = attr && (attr.isa<::pir::BoolAttribute>() ?
        attr.dyn_cast<::pir::BoolAttribute>().data() : IntAttr(op, "allowzero") != 0);
    std::vector<DimExpr> out = target;
    std::vector<bool> copied(target.size());
    std::optional<size_t> infer;
    bool has_unresolved_axis = false;
    for (size_t i = 0; i < target.size(); ++i) {
        if (const auto d = Integer(target[i])) {
            if (*d < -1 || (*d == -1 && infer)) return false;
            if (*d == -1) infer = i;
            if (*d == 0 && !literal_zero) {
                if (i >= input.size()) return false;
                out[i] = input[i];
                copied[i] = true;
            }
        } else {
            const bool same = i < input.size() && ctx->IsEqual(target[i], input[i]);
            if (!expr::PreservesDimension(literal_zero, same)) {
                out[i] = DimExpr(ctx->GetNextSymName());
                has_unresolved_axis = true;
            }
            copied[i] = same && !literal_zero;
        }
    }
    if (infer) {
        for (size_t i = 0; i < out.size(); ++i) {
            if (i != *infer && !copied[i] && out[i] == C(0)) return false;
        }
        if (has_unresolved_axis) {
            // An unconstrained fresh symbol in the denominator can never cancel
            // against input dims; avoid embedding irreducible Div(Mul(...), S_new)
            // trees that double in size across deep residual Broadcast chains.
            out[*infer] = DimExpr(ctx->GetNextSymName());
        } else {
            // Remove copied axes before division, even for a copied zero.
            DimExpr numerator = C(1), denominator = C(1);
            for (size_t i = 0; i < input.size(); ++i)
                if (i >= copied.size() || !copied[i]) numerator = numerator * input[i];
            for (size_t i = 0; i < out.size(); ++i)
                if (i != *infer && !copied[i]) denominator = denominator * out[i];
            if (denominator == C(0)) return false;
            out[*infer] = numerator / denominator;
        }
    }
    SetViewShape(ctx, op, out);
    return true;
}

bool SqueezeOrUnsqueeze(::pir::Operation * op, Context * ctx, const std::string & name) {
    auto in       = GetShape(ctx, op->operand_source(0));
    auto argument = ViewArgument(op, "axis");
    if (!argument && op->num_operands() > 1 && op->operand_source(1)) {
        return PreserveDeclaredShape(op, ctx);
    }
    auto axes = argument.value_or(std::vector<int64_t>{});
    if (name == "pd_op.squeeze" && axes.empty()) {
        for (size_t i = 0; i < in.size(); ++i) {
            if (!in[i].isa<int64_t>()) {
                return PreserveDeclaredShape(op, ctx);
            }
            if (in[i] == C(1)) {
                axes.push_back(static_cast<int64_t>(i));
            }
        }
    }
    const int64_t rank = static_cast<int64_t>(in.size() + (name == "pd_op.unsqueeze" ? axes.size() : 0));
    for (auto & axis : axes) {
        if (axis < 0) {
            axis += rank;
        }
        if (axis < 0 || axis >= rank) {
            return false;
        }
    }
    std::sort(axes.begin(), axes.end());
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end()) {
        return false;
    }
    auto out = in;
    if (name == "pd_op.unsqueeze") {
        for (auto axis : axes) {
            out.insert(out.begin() + axis, C(1));
        }
    } else {
        for (auto it = axes.rbegin(); it != axes.rend(); ++it) {
            if (in[*it].isa<int64_t>() && in[*it] != C(1)) {
                return false;
            }
            ctx->AddEqualCstr(in[*it], C(1));
            out.erase(out.begin() + *it);
        }
    }
    SetViewShape(ctx, op, out);
    return true;
}

bool Flatten(::pir::Operation * op, Context * ctx, const std::string &) {
    const auto in = GetShape(ctx, op->operand_source(0));
    auto start = IntAttr(op, "start_axis", 0), stop = IntAttr(op, "stop_axis", -1);
    const auto rank = static_cast<int64_t>(in.size());
    if (rank == 0) {
        if ((start != 0 && start != -1) || (stop != 0 && stop != -1)) return false;
        SetShape(ctx, op->result(0), {C(1)});
        return true;
    }
    if (start < 0) start += rank;
    if (stop < 0) stop += rank;
    if (start < 0 || stop < start || stop >= rank) return false;
    DimExpr product = C(1);
    for (auto axis = start; axis <= stop; ++axis) product = product * in[axis];
    std::vector<DimExpr> out(in.begin(), in.begin() + start);
    out.push_back(product);
    out.insert(out.end(), in.begin() + stop + 1, in.end());
    SetShape(ctx, op->result(0), out);
    return true;
}

bool View(::pir::Operation * op, Context * ctx, const std::string &) {
    SetViewShape(ctx, op, GetShape(ctx, op->operand_source(0)));
    return true;
}

// These literals have no runtime-shaped inputs. The result type supplies the static shape.
bool Literal(::pir::Operation * op, Context * ctx, const std::string & name) {
    if (name == "pd_op.assign_value") {
        const auto type = op->result(0).type().dyn_cast<::pir::DenseTensorType>();
        if (type && (type.dims().size() == 0 ||
                     (type.dims().size() == 1 && type.dims()[0] >= 0 &&
                      type.dims()[0] <= static_cast<int64_t>(expr::kMaxElements)))) {
            if (auto ints = ReadAssignValueIntegers(op->result(0), /*allow_scalar=*/true)) {
                std::vector<DimExpr> shape;
                if (type.dims().size() == 1) shape.emplace_back(type.dims()[0]);
                std::vector<DimExpr> data(ints->begin(), ints->end());
                ctx->SetShapeOrDataForValue(op->result(0), symbol::TensorShapeOrDataDimExprs(shape, data));
                return true;
            }
        }
    }
    ctx->SetSymbolForValueByStaticShape(op->result(0));
    return true;
}

bool OutShape(::pir::Operation * op, Context * ctx, const std::string &) {
    if (!op->HasAttribute("out_shape")) return false;
    ctx->SetSymbolForValueByStaticShape(op->result(0));
    return true;
}

bool Slice(::pir::Operation * op, Context * ctx, const std::string &) {
    auto       shape = GetShape(ctx, op->operand_source(0));
    const auto axes = IntArrayAttr(op, "axes"), starts = IntArrayAttr(op, "starts"),
               ends    = IntArrayAttr(op, "ends");
    const auto strides = IntArrayAttr(op, "strides");
    if (axes.size() != starts.size() || axes.size() != ends.size() ||
        (!strides.empty() && strides.size() != axes.size())) {
        return false;
    }
    std::vector<bool> seen(shape.size());
    for (size_t i = 0; i < axes.size(); ++i) {
        const auto axis = axes[i] < 0 ? axes[i] + static_cast<int64_t>(shape.size()) : axes[i];
        const auto step = strides.empty() ? 1 : strides[i];
        if (axis < 0 || axis >= static_cast<int64_t>(shape.size()) || seen[axis] || step == 0) return false;
        seen[axis] = true;
        shape[axis] = shape[axis].isa<int64_t>() ?
            C(common::NormalizeSliceRange(shape[axis].dyn_cast<int64_t>(), starts[i], ends[i], step).size) :
            DimExpr{ctx->GetNextSymName()};
    }
    if (shape.size() == 1 && axes.size() == 1) {
        if (auto in_data = GetData(ctx, op->operand_source(0))) {
            const auto step  = strides.empty() ? 1 : strides[0];
            std::vector<DimExpr> out_data;
            if (!expr::AppendSlice(*in_data, starts[0], ends[0], step, out_data)) return false;
            ctx->SetShapeOrDataForValue(
                op->result(0), symbol::TensorShapeOrDataDimExprs(std::move(shape), std::move(out_data)));
            return true;
        }
    }
    SetShape(ctx, op->result(0), shape);
    return true;
}

// Native Gather retains all index axes except an explicitly logical scalar in unit storage.
bool Gather(::pir::Operation * op, Context * ctx, const std::string &) {
    if (op->num_operands() != 2) throw std::invalid_argument("Gather requires data and index operands");
    const auto index_type = op->operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
    if (!index_type || (!index_type.dtype().isa<::pir::Int32Type>() &&
                        !index_type.dtype().isa<::pir::Int64Type>())) {
        throw std::invalid_argument("Gather indices must be an INT32 or INT64 tensor");
    }
    const bool scalar = GatherIndexIsScalar(op->attributes(), ::common::vectorize<int64_t>(index_type.dims()));
    auto shape = GetShape(ctx, op->operand_source(0));
    auto indices = GetShape(ctx, op->operand_source(1));
    if (scalar) indices.clear();
    const auto axis = GatherAxis(op->attributes(), static_cast<int64_t>(shape.size()));
    std::vector<DimExpr> result(shape.begin(), shape.begin() + axis);
    result.insert(result.end(), indices.begin(), indices.end());
    result.insert(result.end(), shape.begin() + axis + 1, shape.end());
    if (shape.size() == 1 && axis == 0 && indices.size() <= 1) {
        auto in_data  = GetData(ctx, op->operand_source(0));
        auto idx_data = GetData(ctx, op->operand_source(1));
        if (in_data && idx_data) {
            std::vector<DimExpr> out_data;
            out_data.reserve(idx_data->size());
            bool ok = true;
            for (const DimExpr & idx_expr : *idx_data) {
                if (!idx_expr.isa<int64_t>()) {
                    ok = false;
                    break;
                }
                const auto idx = expr::Index(idx_expr.Get<int64_t>(), in_data->size());
                if (!idx) {
                    ok = false;
                    break;
                }
                out_data.push_back((*in_data)[*idx]);
            }
            if (ok) {
                ctx->SetShapeOrDataForValue(
                    op->result(0), symbol::TensorShapeOrDataDimExprs(std::move(result), std::move(out_data)));
                return true;
            }
        }
    }
    SetShape(ctx, op->result(0), result);
    return true;
}

bool GatherElements(::pir::Operation * op, Context * ctx, const std::string &) {
    if (op->num_operands() != 2 || !op->operand_source(0) || !op->operand_source(1))
        throw std::invalid_argument("GatherElements requires data and index operands");
    const auto index_type = op->operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
    if (!index_type || (!index_type.dtype().isa<::pir::Int32Type>() &&
                        !index_type.dtype().isa<::pir::Int64Type>())) {
        throw std::invalid_argument("GatherElements indices must be an INT32 or INT64 tensor");
    }
    const auto data_shape  = GetShape(ctx, op->operand_source(0));
    const auto index_shape = GetShape(ctx, op->operand_source(1));
    if (data_shape.empty() || data_shape.size() != index_shape.size()) {
        throw std::invalid_argument("GatherElements requires matching rank >= 1");
    }
    (void) GatherAxis(op->attributes(), static_cast<int64_t>(data_shape.size()));
    SetShape(ctx, op->result(0), index_shape);
    return true;
}

bool Pad(::pir::Operation * op, Context * ctx, const std::string &) {
    auto shape = GetShape(ctx, op->operand_source(0));
    const auto pads = IntArrayAttr(op, "paddings");
    const auto mode = common::ParsePadMode(StrAttr(op, "mode", "constant"));
    if (shape.empty() || pads.size() != 2 * shape.size()) return false;
    for (size_t d = 0; d < shape.size(); ++d) {
        const auto extent = shape[d].isa<int64_t>() ? shape[d].dyn_cast<int64_t>() : -1;
        common::PadAxis axis;
        if (!common::ResolvePadAxis(extent, pads[2 * d], pads[2 * d + 1], mode, axis)) return false;
        shape[d] = axis.output >= 0 ? C(axis.output) : shape[d] + C(pads[2 * d] + pads[2 * d + 1]);
    }
    SetShape(ctx, op->result(0), shape);
    return true;
}

bool Tile(::pir::Operation * op, Context * ctx, const std::string &) {
    auto shape = GetShape(ctx, op->operand_source(0));
    const auto repeats = IntArrayAttr(op, "repeat_times");
    if (shape.size() != repeats.size()) return false;
    for (size_t d = 0; d < shape.size(); ++d) {
        const auto extent = shape[d].isa<int64_t>() ? shape[d].dyn_cast<int64_t>() : -1;
        int64_t output;
        if (!common::ResolveTileExtent(extent, repeats[d], output)) return false;
        shape[d] = output >= 0 ? C(output) : shape[d] * C(repeats[d]);
    }
    SetShape(ctx, op->result(0), shape);
    return true;
}

}  // namespace infer_symbolic

bool RunInferSymbolicShape(::pir::Operation * op, ::pir::InferSymbolicShapeContext * ctx) {
    const auto name = op->name();
    const auto * rule = FindOpInferRule(name);
    return rule && rule->symbolic && rule->symbolic(op, ctx, name);
}

}  // namespace dialect
}  // namespace paddle
