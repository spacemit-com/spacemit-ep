// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/patch_embed_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/tensor_data_context.h"
#include "paddle/phi_meta/common/float16.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

using ::paddle::dialect::DenseTensorType;

bool IsNamed(::pir::Operation * op, const char * name) {
    return op != nullptr && op->name() == name;
}

bool IsGraphOutput(::pir::Value value, const std::vector<::pir::Value> * outputs) {
    return outputs != nullptr && std::find(outputs->begin(), outputs->end(), value) != outputs->end();
}

bool IsSingleInternalUse(::pir::Value value, const std::vector<::pir::Value> * outputs) {
    return value && value.use_count() == 1 && !IsGraphOutput(value, outputs);
}

std::string ReadStrAttr(::pir::Operation * op, const char * key, const std::string & fallback) {
    if (!op->HasAttribute(key)) {
        return fallback;
    }
    const auto attr = op->attribute(key).dyn_cast<::pir::StrAttribute>();
    return attr ? attr.AsString() : fallback;
}

int64_t ReadIntAttr(::pir::Operation * op, const char * key, int64_t fallback) {
    if (!op->HasAttribute(key)) {
        return fallback;
    }
    const auto v = ReadIntegerAttr(op->attribute(key));
    return v ? *v : fallback;
}

bool ReadBoolAttr(::pir::Operation * op, const char * key, bool fallback) {
    if (!op->HasAttribute(key)) {
        return fallback;
    }
    const auto attr = op->attribute(key).dyn_cast<::pir::BoolAttribute>();
    return attr ? attr.data() : fallback;
}

::pir::ArrayAttribute MakeInt64ArrayAttr(::pir::IrContext * ctx, const std::vector<int64_t> & values) {
    std::vector<::pir::Attribute> elems;
    elems.reserve(values.size());
    for (int64_t v : values) {
        elems.push_back(::pir::Int64Attribute::get(ctx, v));
    }
    return ::pir::ArrayAttribute::get(ctx, elems);
}

bool IsFloatOrHalf(::pir::Type t) {
    return t && (t.isa<::pir::Float16Type>() || t.isa<::pir::Float32Type>());
}

::phi::DataType ToPhiDataType(::pir::Type t) {
    if (t.isa<::pir::Float16Type>()) {
        return ::phi::DataType::FLOAT16;
    }
    if (t.isa<::pir::Float32Type>()) {
        return ::phi::DataType::FLOAT32;
    }
    if (t.isa<::pir::Int8Type>()) {
        return ::phi::DataType::INT8;
    }
    return ::phi::DataType::UNDEFINED;
}

bool PlainFloatElementwise(::pir::Operation * op) {
    if (!op || op->num_results() != 1) {
        return false;
    }
    const std::string prec = ReadStrAttr(op, "precision", "float");
    if (prec != "float") {
        return false;
    }
    if (op->HasAttribute("activation") || op->HasAttribute("fused_activation")) {
        return false;
    }
    for (uint32_t i = 2; i < op->num_operands(); ++i) {
        if (op->operand_source(i)) {
            return false;
        }
    }
    return true;
}

// Read constant tensor values as either scalar (size 1) or per-channel vector
// (size C) aligned with `data_format` ("NHWC" or "NCHW").
bool ReadScalarOrChannelConstant(::pir::Value              value,
                                 const TensorDataContext & constants,
                                 const std::string &       data_format,
                                 int64_t                   channels,
                                 std::vector<double> *     out,
                                 bool *                    is_per_channel) {
    if (!value || !constants.IsInitializer(value)) {
        return false;
    }
    const auto dims = ValueDims(value);
    const auto data = constants.Read(value);
    if (data.empty()) {
        return false;
    }
    if (data.size() == 1) {
        const bool all_unit = std::all_of(dims.begin(), dims.end(), [](int64_t d) { return d == 1; });
        if (!all_unit) {
            return false;
        }
        *out            = data;
        *is_per_channel = false;
        return true;
    }
    if (static_cast<int64_t>(data.size()) != channels) {
        return false;
    }
    bool valid_channel_shape = false;
    if (dims.size() == 1 && dims[0] == channels) {
        valid_channel_shape = (data_format == "NHWC");
    } else if (dims.size() == 4) {
        if (data_format == "NHWC") {
            valid_channel_shape = (dims[0] == 1 && dims[1] == 1 && dims[2] == 1 && dims[3] == channels);
        } else {
            valid_channel_shape = (dims[0] == 1 && dims[1] == channels && dims[2] == 1 && dims[3] == 1);
        }
    }
    if (!valid_channel_shape) {
        return false;
    }
    *out            = data;
    *is_per_channel = true;
    return true;
}

struct AffineStep {
    enum class Kind { kAdd, kSubRhs, kSubLhs, kMul, kDivRhs };
    Kind                kind;
    std::vector<double> rhs;
    bool                per_channel{ false };
};

float RoundCompute(float v, bool is_fp16) {
    return is_fp16 ? static_cast<float>(::phi::dtype::float16(v)) : v;
}

// Attempt to trace backwards from a floating 4D tensor through an optional
// UINT8 -> Cast -> affine normalization chain and materialize an exact
// 256-entry [1, 256] or [C, 256] LUT in `constants`.
struct UpstreamPreprocess {
    ::pir::Value                  x;
    ::pir::Value                  norm_lut;
    std::string                   data_format;
    bool                          absorbed_any{ false };
    std::vector<::pir::Operation *> ops_to_cleanup;
};

bool TryMatchUint8NormChain(::pir::Value                      cur,
                            ::pir::Block &                    block,
                            const std::string &               data_format,
                            int64_t                           channels,
                            ::pir::Type                       compute_dtype,
                            const std::vector<::pir::Value> * outputs,
                            TensorDataContext &               constants,
                            ::pir::Value *                    u8_input,
                            ::pir::Value *                    lut_value,
                            std::vector<::pir::Operation *> * consumed) {
    std::vector<AffineStep>         rev_steps;
    std::vector<::pir::Operation *> chain_ops;
    ::pir::Value                    probe = cur;
    bool                            any_per_channel = false;

    for (int depth = 0; depth < 8; ++depth) {
        if (!IsSingleInternalUse(probe, outputs)) {
            return false;
        }
        auto * op = probe.defining_op();
        if (!op || op->GetParent() != &block) {
            return false;
        }
        if (IsNamed(op, "pd_op.cast") && op->num_operands() == 1 && op->num_results() == 1) {
            const ::pir::Value src = op->operand_source(0);
            if (!src || !ValueDtype(src).isa<::pir::UInt8Type>() || ValueDims(src) != ValueDims(cur)) {
                return false;
            }
            chain_ops.push_back(op);
            *u8_input = src;
            break;
        }
        if (!PlainFloatElementwise(op) || op->num_operands() < 2) {
            return false;
        }
        const std::string name = op->name();
        if (name != "pd_op.add" && name != "pd_op.subtract" && name != "pd_op.multiply" && name != "pd_op.divide") {
            return false;
        }
        const ::pir::Value lhs = op->operand_source(0);
        const ::pir::Value rhs = op->operand_source(1);
        if (!lhs || !rhs || ValueDtype(lhs) != compute_dtype || ValueDtype(rhs) != compute_dtype) {
            return false;
        }
        std::vector<double> cvals;
        bool                per_ch = false;
        AffineStep          step;
        if (ReadScalarOrChannelConstant(rhs, constants, data_format, channels, &cvals, &per_ch) &&
            ValueDims(lhs) == ValueDims(cur)) {
            if (name == "pd_op.add") {
                step.kind = AffineStep::Kind::kAdd;
            } else if (name == "pd_op.subtract") {
                step.kind = AffineStep::Kind::kSubRhs;
            } else if (name == "pd_op.multiply") {
                step.kind = AffineStep::Kind::kMul;
            } else {
                step.kind = AffineStep::Kind::kDivRhs;
            }
            probe = lhs;
        } else if ((name == "pd_op.add" || name == "pd_op.subtract" || name == "pd_op.multiply") &&
                   ReadScalarOrChannelConstant(lhs, constants, data_format, channels, &cvals, &per_ch) &&
                   ValueDims(rhs) == ValueDims(cur)) {
            if (name == "pd_op.add") {
                step.kind = AffineStep::Kind::kAdd;
            } else if (name == "pd_op.subtract") {
                step.kind = AffineStep::Kind::kSubLhs;
            } else {
                step.kind = AffineStep::Kind::kMul;
            }
            probe = rhs;
        } else {
            return false;
        }
        step.rhs         = std::move(cvals);
        step.per_channel = per_ch;
        any_per_channel |= per_ch;
        rev_steps.push_back(std::move(step));
        chain_ops.push_back(op);
    }
    if (!*u8_input) {
        return false;
    }

    const bool    is_fp16 = compute_dtype.isa<::pir::Float16Type>();
    const int64_t rows    = any_per_channel ? channels : 1;
    std::vector<uint8_t> lut_bytes(static_cast<size_t>(rows) * 256U * (is_fp16 ? sizeof(::phi::dtype::float16) : sizeof(float)));
    for (int64_t r = 0; r < rows; ++r) {
        for (int u = 0; u < 256; ++u) {
            float val = RoundCompute(static_cast<float>(u), is_fp16);
            for (auto it = rev_steps.rbegin(); it != rev_steps.rend(); ++it) {
                const float c = RoundCompute(static_cast<float>(it->rhs[it->per_channel ? static_cast<size_t>(r) : 0]), is_fp16);
                switch (it->kind) {
                    case AffineStep::Kind::kAdd:
                        val = RoundCompute(val + c, is_fp16);
                        break;
                    case AffineStep::Kind::kSubRhs:
                        val = RoundCompute(val - c, is_fp16);
                        break;
                    case AffineStep::Kind::kSubLhs:
                        val = RoundCompute(c - val, is_fp16);
                        break;
                    case AffineStep::Kind::kMul:
                        val = RoundCompute(val * c, is_fp16);
                        break;
                    case AffineStep::Kind::kDivRhs:
                        if (c == 0.0f) {
                            return false;
                        }
                        val = RoundCompute(val / c, is_fp16);
                        break;
                }
            }
            if (!std::isfinite(val)) {
                return false;
            }
            const size_t idx = static_cast<size_t>(r) * 256U + static_cast<size_t>(u);
            if (is_fp16) {
                const ::phi::dtype::float16 h(val);
                std::memcpy(lut_bytes.data() + idx * sizeof(h), &h, sizeof(h));
            } else {
                std::memcpy(lut_bytes.data() + idx * sizeof(val), &val, sizeof(val));
            }
        }
    }

    auto * ctx  = ::pir::IrContext::Instance();
    auto   type = DenseTensorType::get(ctx, compute_dtype, ::common::make_ddim({ rows, 256 }));
    *lut_value  = constants.RegisterConstant(block, type, std::move(lut_bytes), "patch_embed_norm_lut");
    consumed->insert(consumed->end(), chain_ops.begin(), chain_ops.end());
    return true;
}

UpstreamPreprocess AbsorbUpstream(::pir::Value                      input,
                                  const std::string &               init_format,
                                  int64_t                           channels,
                                  ::pir::Type                       compute_dtype,
                                  ::pir::Block &                    block,
                                  const std::vector<::pir::Value> * outputs,
                                  TensorDataContext &               constants) {
    UpstreamPreprocess res;
    res.x           = input;
    res.data_format = init_format;

    // Step 1: Absorb leading NHWC-conversion Transpose([0, 2, 3, 1]).
    if (res.data_format == "NHWC" && IsSingleInternalUse(res.x, outputs)) {
        auto * t = res.x.defining_op();
        if (IsNamed(t, "pd_op.transpose") && t->GetParent() == &block && t->num_operands() == 1) {
            const auto perm = ReadIntegerArrayAttr(t->attribute("perm"));
            if (perm && *perm == std::vector<int64_t>{ 0, 2, 3, 1 } && ValueDims(t->operand_source(0)).size() == 4) {
                res.ops_to_cleanup.push_back(t);
                res.x            = t->operand_source(0);
                res.data_format  = "NCHW";
                res.absorbed_any = true;
            }
        }
    }

    // Step 2: Absorb UINT8 affine norm chain -> 256-entry LUT.
    ::pir::Value u8_in;
    ::pir::Value lut;
    std::vector<::pir::Operation *> lut_ops;
    if (TryMatchUint8NormChain(res.x, block, res.data_format, channels, compute_dtype, outputs, constants, &u8_in, &lut,
                               &lut_ops)) {
        res.x            = u8_in;
        res.norm_lut     = lut;
        res.absorbed_any = true;
        res.ops_to_cleanup.insert(res.ops_to_cleanup.end(), lut_ops.begin(), lut_ops.end());
        return res;
    }

    // Step 3: Absorb FP32 -> FP16 input Cast (e.g., ViT/Swin/DINOv2 FP16 stems).
    if (compute_dtype.isa<::pir::Float16Type>() && IsSingleInternalUse(res.x, outputs)) {
        auto * c = res.x.defining_op();
        if (IsNamed(c, "pd_op.cast") && c->GetParent() == &block && c->num_operands() == 1 &&
            ValueDtype(c->operand_source(0)).isa<::pir::Float32Type>() &&
            ValueDims(c->operand_source(0)) == ValueDims(res.x)) {
            res.ops_to_cleanup.push_back(c);
            res.x            = c->operand_source(0);
            res.absorbed_any = true;
        }
    }

    // Step 4: Also handle Transpose([0, 2, 3, 1]) placed before Cast(f32->f16).
    if (res.data_format == "NHWC" && IsSingleInternalUse(res.x, outputs)) {
        auto * t = res.x.defining_op();
        if (IsNamed(t, "pd_op.transpose") && t->GetParent() == &block && t->num_operands() == 1) {
            const auto perm = ReadIntegerArrayAttr(t->attribute("perm"));
            if (perm && *perm == std::vector<int64_t>{ 0, 2, 3, 1 } && ValueDims(t->operand_source(0)).size() == 4) {
                res.ops_to_cleanup.push_back(t);
                res.x            = t->operand_source(0);
                res.data_format  = "NCHW";
                res.absorbed_any = true;
            }
        }
    }
    return res;
}

::pir::Operation * BuildPatchEmbedOp(::pir::Operation *            anchor,
                                     ::pir::Block &                block,
                                     ::pir::Value                  x,
                                     ::pir::Value                  weight,
                                     ::pir::Value                  bias,
                                     ::pir::Value                  norm_lut,
                                     const std::vector<int64_t> &  patch_size,
                                     const std::vector<int64_t> &  merge_factors,
                                     int64_t                       temporal_repeat,
                                     const std::string &           data_format,
                                     const std::string &           weight_format,
                                     const std::string &           output_format,
                                     ::pir::Type                   out_dtype) {
    auto * ctx = anchor->ir_context();
    std::vector<::pir::Value> operands(10);
    operands[0] = x;
    operands[1] = weight;
    operands[2] = bias;
    operands[9] = norm_lut;

    ::pir::AttributeMap attrs;
    attrs["patch_size"]      = MakeInt64ArrayAttr(ctx, patch_size);
    attrs["strides"]         = MakeInt64ArrayAttr(ctx, patch_size);
    attrs["merge_factors"]   = MakeInt64ArrayAttr(ctx, merge_factors);
    attrs["temporal_repeat"] = ::pir::Int64Attribute::get(ctx, temporal_repeat);
    attrs["data_format"]     = ::pir::StrAttribute::get(ctx, data_format);
    attrs["weight_format"]   = ::pir::StrAttribute::get(ctx, weight_format);
    attrs["output_format"]   = ::pir::StrAttribute::get(ctx, output_format);
    attrs["precision"]       = ::pir::StrAttribute::get(ctx, "float");
    attrs["out_dtype"]       = ::paddle::dialect::DataTypeAttribute::get(ctx, ToPhiDataType(out_dtype));

    std::vector<::pir::Type> in_types;
    in_types.reserve(operands.size());
    for (const auto & v : operands) {
        in_types.push_back(v ? v.type() : ::pir::Type{});
    }
    const auto schema = ::paddle::dialect::ValidatePatchEmbed(in_types, attrs, /*require_static=*/false);
    const auto result_type =
        DenseTensorType::get(ctx, schema.out_dtype, ::common::make_ddim(schema.out_dims));
    return CreateOpBefore(anchor, block, "pd_op.patch_embed", operands, attrs, result_type);
}

void EraseIfDead(::pir::Operation * op, const std::vector<::pir::Value> * outputs) {
    if (!op || !op->GetParent()) {
        return;
    }
    for (uint32_t i = 0; i < op->num_results(); ++i) {
        if (!op->result(i).use_empty() || IsGraphOutput(op->result(i), outputs)) {
            return;
        }
    }
    op->Erase();
}

// ============================================================================
// Pattern 1: Non-overlapping Conv2d patchify (ViT-B/16, Swin, DINOv2, etc.)
// ============================================================================
bool TryFuseConv2dPatchEmbed(::pir::Operation *          conv,
                             ::pir::Block &              block,
                             std::vector<::pir::Value> * outputs,
                             TensorDataContext &         constants) {
    if (!IsNamed(conv, "pd_op.conv2d") || conv->num_operands() < 2 || conv->num_results() != 1) {
        return false;
    }
    if (ReadStrAttr(conv, "precision", "float") != "float") {
        return false;
    }
    const std::string activation = ReadStrAttr(conv, "activation", "");
    if (!activation.empty() && activation != "None") {
        return false;
    }
    const int64_t group = ReadIntAttr(conv, "groups", ReadIntAttr(conv, "group", 1));
    if (group != 1) {
        return false;
    }
    const std::string pad_algo = ReadStrAttr(conv, "padding_algorithm", "EXPLICIT");
    if (!pad_algo.empty() && pad_algo != "EXPLICIT" && pad_algo != "NOTSET" && pad_algo != "VALID") {
        return false;
    }
    const std::string data_format = ReadStrAttr(conv, "data_format", "NHWC");
    if (data_format != "NHWC" && data_format != "NCHW") {
        return false;
    }

    const ::pir::Value x_in = conv->operand_source(0);
    const ::pir::Value w_in = conv->operand_source(1);
    const ::pir::Value bias = conv->num_operands() > 2 ? conv->operand_source(2) : ::pir::Value{};
    if (!x_in || !w_in || !constants.IsInitializer(w_in)) {
        return false;
    }
    const ::pir::Type compute_dtype = ValueDtype(w_in);
    if (!IsFloatOrHalf(compute_dtype) || ValueDtype(x_in) != compute_dtype ||
        ValueDtype(conv->result(0)) != compute_dtype) {
        return false;
    }
    const auto w_dims = ValueDims(w_in);
    if (w_dims.size() != 4 || w_dims[0] <= 0 || w_dims[1] <= 0 || w_dims[2] < 2 || w_dims[3] < 2) {
        return false;
    }
    const int64_t oc = w_dims[0];
    const int64_t ic = w_dims[1];
    const int64_t ph = w_dims[2];
    const int64_t pw = w_dims[3];

    if (bias && (!IsFloatOrHalf(ValueDtype(bias)) || ValueDims(bias) != std::vector<int64_t>{ oc })) {
        return false;
    }

    const auto strides = ReadIntegerArrayAttr(conv->attribute("strides"));
    if (!strides || *strides != std::vector<int64_t>{ ph, pw }) {
        return false;
    }
    if (const auto dilations = ReadIntegerArrayAttr(conv->attribute("dilations"))) {
        if (*dilations != std::vector<int64_t>{ 1, 1 }) {
            return false;
        }
    }
    if (const auto pads = ReadIntegerArrayAttr(conv->attribute("paddings"))) {
        if (!std::all_of(pads->begin(), pads->end(), [](int64_t p) { return p == 0; })) {
            return false;
        }
    }
    if (const auto pads = ReadIntegerArrayAttr(conv->attribute("pads"))) {
        if (!std::all_of(pads->begin(), pads->end(), [](int64_t p) { return p == 0; })) {
            return false;
        }
    }

    // Check spatial divisibility on static dimensions (if input isn't divisible,
    // Conv2d truncates trailing pixels whereas PatchEmbed requires exact tiles).
    const auto x_dims = ValueDims(x_in);
    if (x_dims.size() != 4) {
        return false;
    }
    const int64_t h = (data_format == "NHWC") ? x_dims[1] : x_dims[2];
    const int64_t w = (data_format == "NHWC") ? x_dims[2] : x_dims[3];
    if ((h > 0 && (h % ph) != 0) || (w > 0 && (w % pw) != 0)) {
        return false;
    }
    // Dynamic Conv2d only guarantees exact divisibility if downstream proves or
    // input is already exact; allow static dims or absorbed NHWC/token patterns.
    if (h == 0 || w == 0 || x_dims[0] == 0) {
        return false;
    }

    // Inspect downstream token-flatten pattern before committing upstream LUT.
    std::string                     output_format       = "NHWC";
    ::pir::Operation *              replace_anchor      = conv;
    bool                            emit_trailing_trans = false;
    std::vector<::pir::Operation *> downstream_ops;

    if (data_format == "NHWC" && IsSingleInternalUse(conv->result(0), outputs)) {
        ::pir::Operation * user = conv->result(0).use_begin()->owner();
        if (user && user->GetParent() == &block && user->num_results() == 1) {
            if (IsNamed(user, "pd_op.reshape") && user->num_operands() >= 1) {
                const auto r_dims = ValueDims(user->result(0));
                const auto c_dims = ValueDims(conv->result(0));
                if (r_dims.size() == 3 && r_dims[0] == c_dims[0] && r_dims[2] == oc &&
                    (r_dims[1] < 0 || (c_dims[1] > 0 && c_dims[2] > 0 && r_dims[1] == c_dims[1] * c_dims[2]))) {
                    output_format  = "NLC";
                    replace_anchor = user;
                    downstream_ops.push_back(user);
                } else if (r_dims.size() == 2 && r_dims[1] == oc &&
                           (r_dims[0] < 0 ||
                            (c_dims[0] > 0 && c_dims[1] > 0 && c_dims[2] > 0 &&
                             r_dims[0] == c_dims[0] * c_dims[1] * c_dims[2]))) {
                    output_format  = "LC";
                    replace_anchor = user;
                    downstream_ops.push_back(user);
                }
            } else if (IsNamed(user, "pd_op.transpose") && user->num_operands() == 1) {
                const auto p1 = ReadIntegerArrayAttr(user->attribute("perm"));
                if (p1 && *p1 == std::vector<int64_t>{ 0, 3, 1, 2 } && IsSingleInternalUse(user->result(0), outputs)) {
                    ::pir::Operation * r = user->result(0).use_begin()->owner();
                    if (IsNamed(r, "pd_op.reshape") && r->GetParent() == &block && r->num_results() == 1) {
                        const auto r_dims = ValueDims(r->result(0));
                        const auto c_dims = ValueDims(conv->result(0));
                        if (r_dims.size() == 3 && r_dims[0] == c_dims[0] && r_dims[1] == oc &&
                            (r_dims[2] < 0 || (c_dims[1] > 0 && c_dims[2] > 0 && r_dims[2] == c_dims[1] * c_dims[2]))) {
                            // Check for trailing Transpose([0, 2, 1]) -> [N, P, Cout]
                            if (IsSingleInternalUse(r->result(0), outputs)) {
                                ::pir::Operation * t2 = r->result(0).use_begin()->owner();
                                const auto p2 = IsNamed(t2, "pd_op.transpose") ? ReadIntegerArrayAttr(t2->attribute("perm")) :
                                                                                 std::nullopt;
                                if (t2 && t2->GetParent() == &block && p2 && *p2 == std::vector<int64_t>{ 0, 2, 1 }) {
                                    output_format  = "NLC";
                                    replace_anchor = t2;
                                    downstream_ops = { t2, r, user };
                                }
                            }
                            if (downstream_ops.empty()) {
                                // ViT/Swin FP32 post-ORT case: Conv(NHWC)->Transpose[0,3,1,2]->Reshape[N,C,P]
                                // simplifies to PatchEmbed("NLC")->Transpose[0,2,1].
                                output_format       = "NLC";
                                replace_anchor      = r;
                                emit_trailing_trans = true;
                                downstream_ops      = { r, user };
                            }
                        }
                    }
                }
            }
        }
    }

    // Do not steal mid-network high-channel NHWC CNN convolutions that benefit
    // from conv2d_im2col_mmt4d K-slice/SplitK unless we absorb an upstream
    // transpose/cast/LUT or a downstream token flatten, or C < 8.
    const bool has_downstream_flatten = !downstream_ops.empty();
    // Peek whether upstream has something to absorb (without mutating constants yet).
    bool will_absorb_upstream = false;
    if (IsSingleInternalUse(x_in, outputs)) {
        auto * prev = x_in.defining_op();
        if (prev && prev->GetParent() == &block) {
            if (IsNamed(prev, "pd_op.transpose") || IsNamed(prev, "pd_op.cast") || IsNamed(prev, "pd_op.add") ||
                IsNamed(prev, "pd_op.subtract") || IsNamed(prev, "pd_op.multiply") || IsNamed(prev, "pd_op.divide")) {
                will_absorb_upstream = true;
            }
        }
    }
    if (!will_absorb_upstream && !has_downstream_flatten && ic >= 8) {
        return false;
    }
    // Avoid fusing dynamic Conv2d where H/W divisibility cannot be known unless
    // upstream is an explicit patchify/NCHW stem (ViT/Swin/etc.).
    if ((h < 0 || w < 0) && !has_downstream_flatten) {
        return false;
    }

    const auto up = AbsorbUpstream(x_in, data_format, ic, compute_dtype, block, outputs, constants);
    if (!up.absorbed_any && !has_downstream_flatten && ic >= 8) {
        return false;
    }

    auto * pe = BuildPatchEmbedOp(replace_anchor, block, up.x, w_in, bias, up.norm_lut, { ph, pw }, {},
                                  /*temporal_repeat=*/1, up.data_format, "OIHW", output_format, compute_dtype);
    ::pir::Value replacement = pe->result(0);
    if (emit_trailing_trans) {
        auto * ctx = conv->ir_context();
        ::pir::AttributeMap t_attrs;
        t_attrs["perm"] = MakeInt64ArrayAttr(ctx, { 0, 2, 1 });
        auto * trans =
            CreateOpBefore(replace_anchor, block, "pd_op.transpose", { replacement }, t_attrs, replace_anchor->result(0).type());
        replacement = trans->result(0);
    }
    CopySourceProvenance(conv->result(0), pe->result(0));
    ReplaceValueAndOutputs(replace_anchor->result(0), replacement, outputs);

    for (auto * dop : downstream_ops) {
        EraseIfDead(dop, outputs);
    }
    EraseIfDead(conv, outputs);
    for (auto * uop : up.ops_to_cleanup) {
        EraseIfDead(uop, outputs);
    }
    return true;
}

// ============================================================================
// Pattern 2: Merged-Patch MatMul (MiniCPM-o-5.5, Qwen3.5-0.8B, and general
// NHWC block-merge / Z-order / temporal-repeat linear patch embedding)
// ============================================================================
bool NormalizeWeightToOithw(::pir::Value                      rhs,
                            bool                              trans_b,
                            bool                              inner_chw,
                            int64_t                           oc,
                            int64_t                           ic,
                            int64_t                           temporal_repeat,
                            int64_t                           ph,
                            int64_t                           pw,
                            ::pir::Block &                    block,
                            TensorDataContext &               constants,
                            ::pir::Value *                    out_weight,
                            std::vector<::pir::Operation *> * weight_ops) {
    // Fast path: rhs is a reshape of an existing OIHW/OITHW initializer with transB=true & CHW inner order.
    if (trans_b && inner_chw && !constants.IsInitializer(rhs)) {
        auto * r = rhs.defining_op();
        if (IsNamed(r, "pd_op.reshape") && r->GetParent() == &block && r->num_operands() >= 1 &&
            constants.IsInitializer(r->operand_source(0))) {
            const ::pir::Value orig = r->operand_source(0);
            const auto         dims = ValueDims(orig);
            const std::vector<int64_t> want =
                temporal_repeat == 1 ? std::vector<int64_t>{ oc, ic, ph, pw } :
                                       std::vector<int64_t>{ oc, ic, temporal_repeat, ph, pw };
            if (dims == want) {
                *out_weight = orig;
                weight_ops->push_back(r);
                return true;
            }
        }
    }

    ::pir::Value src_val = rhs;
    if (!constants.IsInitializer(src_val)) {
        auto * r = src_val.defining_op();
        if (IsNamed(r, "pd_op.reshape") && r->GetParent() == &block && r->num_operands() >= 1 &&
            constants.IsInitializer(r->operand_source(0))) {
            src_val = r->operand_source(0);
            weight_ops->push_back(r);
        } else {
            return false;
        }
    }
    const auto raw = constants.Find(src_val);
    if (!raw) {
        return false;
    }
    const ::pir::Type dtype      = ValueDtype(src_val);
    const size_t      elem_bytes = dtype.isa<::pir::Float16Type>() ? 2U : 4U;
    const int64_t     k          = ic * temporal_repeat * ph * pw;
    const size_t      total      = static_cast<size_t>(oc) * static_cast<size_t>(k);
    if (raw->size() != total * elem_bytes) {
        return false;
    }

    std::vector<uint8_t> out_bytes(raw->size());
    if (trans_b && inner_chw) {
        // Logical [oc, ic, (T,) ph, pw] is already identical in memory!
        std::memcpy(out_bytes.data(), raw->data(), raw->size());
    } else {
        // Source is [oc, k] if trans_b else [k, oc].
        // Inner k order is either CHW: ((c*T + t)*ph + kh)*pw + kw
        // or HWC (only when T==1): (kh*pw + kw)*ic + c.
        for (int64_t o = 0; o < oc; ++o) {
            for (int64_t c = 0; c < ic; ++c) {
                for (int64_t t = 0; t < temporal_repeat; ++t) {
                    for (int64_t kh = 0; kh < ph; ++kh) {
                        for (int64_t kw = 0; kw < pw; ++kw) {
                            const int64_t dst_k   = ((c * temporal_repeat + t) * ph + kh) * pw + kw;
                            const int64_t src_k   = inner_chw ? dst_k : ((kh * pw + kw) * ic + c);
                            const size_t  src_idx = trans_b ? (static_cast<size_t>(o) * static_cast<size_t>(k) +
                                                              static_cast<size_t>(src_k)) :
                                                              (static_cast<size_t>(src_k) * static_cast<size_t>(oc) +
                                                               static_cast<size_t>(o));
                            const size_t  dst_idx =
                                static_cast<size_t>(o) * static_cast<size_t>(k) + static_cast<size_t>(dst_k);
                            std::memcpy(out_bytes.data() + dst_idx * elem_bytes,
                                        raw->data() + src_idx * elem_bytes, elem_bytes);
                        }
                    }
                }
            }
        }
    }

    auto * ctx = ::pir::IrContext::Instance();
    const std::vector<int64_t> target_dims =
        temporal_repeat == 1 ? std::vector<int64_t>{ oc, ic, ph, pw } :
                               std::vector<int64_t>{ oc, ic, temporal_repeat, ph, pw };
    auto type   = DenseTensorType::get(ctx, dtype, ::common::make_ddim(target_dims));
    *out_weight = constants.RegisterConstant(block, type, std::move(out_bytes), "patch_embed_weight");
    return true;
}

bool TryFuseMatmulPatchEmbed(::pir::Operation *          mm,
                             ::pir::Block &              block,
                             std::vector<::pir::Value> * outputs,
                             TensorDataContext &         constants) {
    if (!IsNamed(mm, "pd_op.matmul") || mm->num_operands() < 2 || mm->num_results() != 1) {
        return false;
    }
    if (ReadStrAttr(mm, "precision", "float") != "float" || ReadBoolAttr(mm, "transA", false)) {
        return false;
    }
    const bool trans_b = ReadBoolAttr(mm, "transB", false);

    const ::pir::Value lhs  = mm->operand_source(0);
    const ::pir::Value rhs  = mm->operand_source(1);
    const ::pir::Value bias = mm->num_operands() > 2 ? mm->operand_source(2) : ::pir::Value{};
    if (!lhs || !rhs) {
        return false;
    }
    const ::pir::Type compute_dtype = ValueDtype(rhs);
    if (!IsFloatOrHalf(compute_dtype) || ValueDtype(lhs) != compute_dtype ||
        ValueDtype(mm->result(0)) != compute_dtype) {
        return false;
    }
    const auto lhs_dims = ValueDims(lhs);
    const auto rhs_dims = ValueDims(rhs);
    if (lhs_dims.size() != 2 || rhs_dims.size() != 2) {
        return false;
    }
    const int64_t k_total = trans_b ? rhs_dims[1] : rhs_dims[0];
    const int64_t oc      = trans_b ? rhs_dims[0] : rhs_dims[1];
    if (k_total <= 0 || oc <= 0 || lhs_dims[1] != k_total) {
        return false;
    }
    if (bias && (!IsFloatOrHalf(ValueDtype(bias)) || ValueDims(bias) != std::vector<int64_t>{ oc })) {
        return false;
    }

    // Walk backwards from lhs: [-1, k_total]
    std::vector<::pir::Operation *> chain_ops;
    ::pir::Value                    cur = lhs;
    if (!IsSingleInternalUse(cur, outputs)) {
        return false;
    }
    auto * final_reshape = cur.defining_op();
    if (!IsNamed(final_reshape, "pd_op.reshape") || final_reshape->GetParent() != &block ||
        final_reshape->num_operands() < 1) {
        return false;
    }
    chain_ops.push_back(final_reshape);
    cur = final_reshape->operand_source(0);

    // Optional Step A: Temporal repeat Concat(%v, %v, ..., axis=1) (e.g., Qwen3.5 T=2).
    int64_t temporal_repeat = 1;
    if (IsSingleInternalUse(cur, outputs) && IsNamed(cur.defining_op(), "pd_op.concat")) {
        auto * concat = cur.defining_op();
        if (concat->GetParent() != &block || concat->num_operands() < 2) {
            return false;
        }
        const ::pir::Value first = concat->operand_source(0);
        const auto         fdims = ValueDims(first);
        if (fdims.size() != 2 || fdims[1] <= 0) {
            return false;
        }
        int64_t axis = ReadIntAttr(concat, "axis", 0);
        if (axis < 0) {
            axis += 2;
        }
        if (axis != 1) {
            return false;
        }
        for (uint32_t i = 1; i < concat->num_operands(); ++i) {
            if (concat->operand_source(i) != first) {
                return false;
            }
        }
        // `first` must be used ONLY by this Concat (use_count == T) and not exported.
        if (first.use_count() != concat->num_operands() || IsGraphOutput(first, outputs)) {
            return false;
        }
        auto * pre_concat_reshape = first.defining_op();
        if (!IsNamed(pre_concat_reshape, "pd_op.reshape") || pre_concat_reshape->GetParent() != &block ||
            pre_concat_reshape->num_operands() < 1) {
            return false;
        }
        temporal_repeat = static_cast<int64_t>(concat->num_operands());
        chain_ops.push_back(concat);
        chain_ops.push_back(pre_concat_reshape);
        cur = pre_concat_reshape->operand_source(0);
    }

    // Optional Step B: Intra-block Z-order sub-merge (e.g., MiniCPM 4x4 -> 2x2x2x2).
    // Shape: [-1, mh0, mh1, mw0, mw1, K_patch] -> Transpose([0, 1, 3, 2, 4, 5])
    std::vector<int64_t> z_merge_factors;
    if (temporal_repeat == 1 && IsSingleInternalUse(cur, outputs) && IsNamed(cur.defining_op(), "pd_op.transpose")) {
        auto * t_z = cur.defining_op();
        const auto p_z = ReadIntegerArrayAttr(t_z->attribute("perm"));
        if (t_z->GetParent() == &block && p_z && *p_z == std::vector<int64_t>{ 0, 1, 3, 2, 4, 5 }) {
            const ::pir::Value r_z_val = t_z->operand_source(0);
            if (!IsSingleInternalUse(r_z_val, outputs) || !IsNamed(r_z_val.defining_op(), "pd_op.reshape")) {
                return false;
            }
            auto *     r_z    = r_z_val.defining_op();
            const auto r_dims = ValueDims(r_z_val);
            if (r_z->GetParent() != &block || r_dims.size() != 6 || r_dims[1] < 2 || r_dims[2] < 2 || r_dims[3] < 2 ||
                r_dims[4] < 2 || r_dims[5] != k_total) {
                return false;
            }
            z_merge_factors = { r_dims[1], r_dims[3], r_dims[2], r_dims[4] };
            chain_ops.push_back(t_z);
            chain_ops.push_back(r_z);
            cur = r_z->operand_source(0);
        }
    }

    // Core Step C: 7D block-patchify Transpose on [N*Hb, Mh, Ph, Wb, Mw, Pw, C]
    if (!IsSingleInternalUse(cur, outputs) || !IsNamed(cur.defining_op(), "pd_op.transpose")) {
        return false;
    }
    auto *     t_patch = cur.defining_op();
    const auto p_patch = ReadIntegerArrayAttr(t_patch->attribute("perm"));
    if (t_patch->GetParent() != &block || !p_patch) {
        return false;
    }
    const bool inner_chw = (*p_patch == std::vector<int64_t>{ 0, 3, 1, 4, 6, 2, 5 });
    const bool inner_hwc = (*p_patch == std::vector<int64_t>{ 0, 3, 1, 4, 2, 5, 6 });
    if (!inner_chw && !(inner_hwc && temporal_repeat == 1)) {
        return false;
    }
    chain_ops.push_back(t_patch);

    const ::pir::Value split7_val = t_patch->operand_source(0);
    if (!IsSingleInternalUse(split7_val, outputs) || !IsNamed(split7_val.defining_op(), "pd_op.reshape")) {
        return false;
    }
    auto *     r7     = split7_val.defining_op();
    const auto dims7  = ValueDims(split7_val);
    if (r7->GetParent() != &block || dims7.size() != 7) {
        return false;
    }
    const int64_t mh = dims7[1];
    const int64_t ph = dims7[2];
    const int64_t mw = dims7[4];
    const int64_t pw = dims7[5];
    const int64_t ic = dims7[6];
    if (mh < 1 || mw < 1 || ph < 1 || pw < 1 || ic < 1) {
        return false;
    }
    if (ic * temporal_repeat * ph * pw != k_total) {
        return false;
    }
    // If temporal_repeat > 1, pre_concat_reshape must have grouped exactly [P*C, Ph*Pw].
    if (temporal_repeat > 1) {
        const auto pre_dims = ValueDims(chain_ops[2]->result(0));
        if (pre_dims.size() != 2 || pre_dims[1] != ph * pw) {
            return false;
        }
    }
    std::vector<int64_t> merge_factors;
    if (!z_merge_factors.empty()) {
        if (z_merge_factors[0] * z_merge_factors[2] != mh || z_merge_factors[1] * z_merge_factors[3] != mw) {
            return false;
        }
        merge_factors = z_merge_factors;
    } else if (mh >= 2 && mw >= 2) {
        merge_factors = { mh, mw };
    } else if (mh != 1 || mw != 1) {
        // Asymmetric single-axis merge (e.g. mh=2, mw=1) is not valid in ParseMergeFactors.
        return false;
    }

    // Trace r7's input back to the 4D NHWC tensor [N, H, W, C]:
    //   Form 1 (static canonicalized): directly 4D [N, H, W, C] with
    //     dims7[0] * mh * ph == N * H && dims7[3] * mw * pw == W.
    //   Form 2 (dynamic/unfolded): intermediate 4D Reshape([d0, mh*ph, d2, C])
    //     from [N, H, W, C] with r7.shape == [0|d0, mh, ph, -1|wb, mw, pw, C].
    ::pir::Value x_nhwc;
    const ::pir::Value r7_in = r7->operand_source(0);
    const auto         r7_in_dims = ValueDims(r7_in);
    if (r7_in_dims.size() != 4 || r7_in_dims[3] != ic) {
        return false;
    }
    const auto r7_shape_attr = ReadIntegerArrayAttr(r7->attribute("shape"));

    // Try Form 2 first when r7_in is a single-use Reshape([-1|N*Hb, mh*ph, 0|W, C]).
    bool matched_form = false;
    if (r7_in_dims[1] == mh * ph && IsSingleInternalUse(r7_in, outputs) && IsNamed(r7_in.defining_op(), "pd_op.reshape")) {
        auto *     r4     = r7_in.defining_op();
        const auto x4     = r4->operand_source(0);
        const auto x4dims = ValueDims(x4);
        const auto r4_shape_attr = ReadIntegerArrayAttr(r4->attribute("shape"));
        if (r4->GetParent() == &block && x4dims.size() == 4 && x4dims[3] == ic && r4_shape_attr &&
            r4_shape_attr->size() == 4 && (*r4_shape_attr)[1] == mh * ph && (*r4_shape_attr)[3] == ic &&
            ((*r4_shape_attr)[2] == 0 || (x4dims[2] > 0 && (*r4_shape_attr)[2] == x4dims[2])) &&
            r7_shape_attr && r7_shape_attr->size() == 7 && (*r7_shape_attr)[1] == mh && (*r7_shape_attr)[2] == ph &&
            (*r7_shape_attr)[4] == mw && (*r7_shape_attr)[5] == pw && (*r7_shape_attr)[6] == ic &&
            ((*r7_shape_attr)[0] == 0 || (r7_in_dims[0] > 0 && (*r7_shape_attr)[0] == r7_in_dims[0]))) {
            // Verify static divisibility when H/W are known.
            if ((x4dims[1] < 0 || (x4dims[1] > 0 && (x4dims[1] % (mh * ph)) == 0)) &&
                (x4dims[2] < 0 || (x4dims[2] > 0 && (x4dims[2] % (mw * pw)) == 0))) {
                chain_ops.push_back(r7);
                chain_ops.push_back(r4);
                x_nhwc       = x4;
                matched_form = true;
            }
        }
    }
    // Try Form 1: static single-Reshape [N, H, W, C] -> [N*Hb, Mh, Ph, Wb, Mw, Pw, C].
    if (!matched_form && r7_in_dims[0] > 0 && r7_in_dims[1] > 0 && r7_in_dims[2] > 0 && dims7[0] > 0 &&
        dims7[3] > 0 && (r7_in_dims[1] % (mh * ph)) == 0 && (r7_in_dims[2] % (mw * pw)) == 0 &&
        dims7[0] == r7_in_dims[0] * (r7_in_dims[1] / (mh * ph)) && dims7[3] == r7_in_dims[2] / (mw * pw)) {
        chain_ops.push_back(r7);
        x_nhwc       = r7_in;
        matched_form = true;
    }
    if (!matched_form) {
        return false;
    }

    // Normalize weight to OIHW / OITHW (checked before mutating IR or LUT).
    ::pir::Value                    norm_weight;
    std::vector<::pir::Operation *> weight_ops;
    if (!NormalizeWeightToOithw(rhs, trans_b, inner_chw, oc, ic, temporal_repeat, ph, pw, block, constants,
                                &norm_weight, &weight_ops)) {
        return false;
    }

    // Absorb optional upstream UINT8 norm LUT / FP32->FP16 Cast / NCHW Transpose.
    const auto up = AbsorbUpstream(x_nhwc, "NHWC", ic, compute_dtype, block, outputs, constants);

    const std::string weight_format = (temporal_repeat > 1) ? "OITHW" : "OIHW";
    auto * pe = BuildPatchEmbedOp(mm, block, up.x, norm_weight, bias, up.norm_lut, { ph, pw }, merge_factors,
                                  temporal_repeat, up.data_format, weight_format, "LC", compute_dtype);
    CopySourceProvenance(mm->result(0), pe->result(0));
    ReplaceValueAndOutputs(mm->result(0), pe->result(0), outputs);

    EraseIfDead(mm, outputs);
    for (auto * op : chain_ops) {
        EraseIfDead(op, outputs);
    }
    for (auto * op : weight_ops) {
        EraseIfDead(op, outputs);
    }
    for (auto * op : up.ops_to_cleanup) {
        EraseIfDead(op, outputs);
    }
    return true;
}

class PatchEmbedFusionPass final : public ::pir::Pass {
  public:
    explicit PatchEmbedFusionPass(int64_t * fused_count = nullptr) :
        Pass("patch_embed_fusion_pass", /*opt_level=*/2),
        fused_count_(fused_count) {}

    bool CanApplyOn(::pir::Operation * op) const override { return op->isa<::pir::ModuleOp>(); }

    void Run(::pir::Operation * op) override {
        auto * constants = ::pir::GraphTensors(*this);
        if (constants == nullptr) {
            return;
        }
        auto & block   = op->dyn_cast<::pir::ModuleOp>().block();
        auto * outputs = ::pir::GraphOutputs(*this);

        std::vector<::pir::Operation *> candidates;
        for (auto & candidate : block) {
            if (candidate.name() == "pd_op.conv2d" || candidate.name() == "pd_op.matmul") {
                candidates.push_back(&candidate);
            }
        }
        int64_t count = 0;
        for (auto * candidate : candidates) {
            if (!candidate || !candidate->GetParent()) {
                continue;
            }
            const bool fused = candidate->name() == "pd_op.conv2d" ?
                                   TryFuseConv2dPatchEmbed(candidate, block, outputs, *constants) :
                                   TryFuseMatmulPatchEmbed(candidate, block, outputs, *constants);
            if (fused) {
                ++count;
            }
        }
        if (fused_count_ != nullptr) {
            *fused_count_ += count;
        }
    }

  private:
    int64_t * fused_count_{ nullptr };
};

}  // namespace

std::unique_ptr<::pir::Pass> CreatePatchEmbedFusionPass(int64_t * fused_count) {
    return std::make_unique<PatchEmbedFusionPass>(fused_count);
}

}  // namespace pir

REGISTER_IR_PASS(patch_embed_fusion_pass, pir::PatchEmbedFusionPass);
