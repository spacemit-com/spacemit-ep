// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "paddle/common/ddim.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_attribute.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"

namespace paddle::dialect {

struct PatchEmbedSchemaResult {
    std::vector<int64_t> out_dims;
    ::pir::Type          out_dtype;
    ::pir::Type          compute_dtype;
    int64_t              ph{ 0 };
    int64_t              pw{ 0 };
    int64_t              mh{ 1 };
    int64_t              mw{ 1 };
    int64_t              ic{ 0 };
    int64_t              oc{ 0 };
    int64_t              temporal_repeat{ 1 };
    std::string          data_format;
    std::string          output_format;
};

namespace patch_embed_detail {

inline int64_t CheckedMul(int64_t a, int64_t b, const char * prefix, const char * why) {
    if (a < 0 || b < 0 || (a > 0 && b > std::numeric_limits<int64_t>::max() / a)) {
        throw std::invalid_argument(std::string(prefix) + why);
    }
    return a * b;
}

inline std::vector<int64_t> ReadIntArray(const ::pir::AttributeMap & attrs,
                                         const char *                key,
                                         bool                        required,
                                         const char *                prefix) {
    const auto it = attrs.find(key);
    if (it == attrs.end() || !it->second) {
        if (required) {
            throw std::invalid_argument(std::string(prefix) + "missing required attribute '" + key + "'");
        }
        return {};
    }
    const auto arr = it->second.dyn_cast<::pir::ArrayAttribute>();
    if (!arr) {
        throw std::invalid_argument(std::string(prefix) + "attribute '" + key + "' must be an integer array");
    }
    std::vector<int64_t> out;
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        if (const auto v = arr.at(i).dyn_cast<::pir::Int64Attribute>()) {
            out.push_back(v.data());
        } else if (const auto v = arr.at(i).dyn_cast<::pir::Int32Attribute>()) {
            out.push_back(v.data());
        } else {
            throw std::invalid_argument(std::string(prefix) + "attribute '" + key + "' contains non-integer element");
        }
    }
    return out;
}

inline std::vector<float> ReadFloatArray(const ::pir::AttributeMap & attrs,
                                         const char *                key,
                                         const char *                prefix) {
    const auto it = attrs.find(key);
    if (it == attrs.end() || !it->second) {
        return {};
    }
    const auto arr = it->second.dyn_cast<::pir::ArrayAttribute>();
    if (!arr) {
        throw std::invalid_argument(std::string(prefix) + "attribute '" + key + "' must be a float array");
    }
    std::vector<float> out;
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        float val = 0.0f;
        if (const auto f = arr.at(i).dyn_cast<::pir::FloatAttribute>()) {
            val = f.data();
        } else if (const auto d = arr.at(i).dyn_cast<::pir::DoubleAttribute>()) {
            val = static_cast<float>(d.data());
        } else {
            throw std::invalid_argument(std::string(prefix) + "attribute '" + key + "' contains non-float element");
        }
        if (!std::isfinite(val)) {
            throw std::invalid_argument(std::string(prefix) + "attribute '" + key + "' must contain finite floats");
        }
        out.push_back(val);
    }
    return out;
}

inline void ValidateNormAffineAttrs(const ::pir::AttributeMap & attrs,
                                    const std::string &         precision,
                                    ::pir::Type                 x_dtype,
                                    int64_t                     ic,
                                    const char *                prefix) {
    constexpr size_t kMaxNormChannels = 16U;
    const auto       norm_scale       = ReadFloatArray(attrs, "norm_scale", prefix);
    const auto       norm_bias        = ReadFloatArray(attrs, "norm_bias", prefix);
    if (norm_scale.size() != norm_bias.size()) {
        throw std::invalid_argument(std::string(prefix) + "norm_scale and norm_bias must have identical lengths");
    }
    if (norm_scale.empty()) {
        return;
    }
    if (precision != "float" || !x_dtype.isa<::pir::UInt8Type>()) {
        throw std::invalid_argument(std::string(prefix) + "norm_scale/norm_bias requires float precision and UINT8 x");
    }
    if ((norm_scale.size() != 1U && static_cast<int64_t>(norm_scale.size()) != ic) ||
        norm_scale.size() > kMaxNormChannels) {
        throw std::invalid_argument(std::string(prefix) +
                                    "norm_scale/norm_bias length must be 1 or C (at most 16)");
    }
}

inline int64_t ReadInt(const ::pir::AttributeMap & attrs,
                       const char *                key,
                       int64_t                     fallback,
                       bool                        required,
                       const char *                prefix) {
    const auto it = attrs.find(key);
    if (it == attrs.end() || !it->second) {
        if (required) {
            throw std::invalid_argument(std::string(prefix) + "missing required attribute '" + key + "'");
        }
        return fallback;
    }
    if (const auto v = it->second.dyn_cast<::pir::Int64Attribute>()) {
        return v.data();
    }
    if (const auto v = it->second.dyn_cast<::pir::Int32Attribute>()) {
        return v.data();
    }
    throw std::invalid_argument(std::string(prefix) + "attribute '" + key + "' must be an integer");
}

inline bool ReadBool(const ::pir::AttributeMap & attrs, const char * key, bool fallback, const char * prefix) {
    const auto it = attrs.find(key);
    if (it == attrs.end() || !it->second) {
        return fallback;
    }
    const auto v = it->second.dyn_cast<::pir::BoolAttribute>();
    if (!v) {
        throw std::invalid_argument(std::string(prefix) + "attribute '" + key + "' must be a bool");
    }
    return v.data();
}

inline std::string ReadStr(const ::pir::AttributeMap & attrs,
                           const char *                key,
                           const std::string &         fallback,
                           const char *                prefix) {
    const auto it = attrs.find(key);
    if (it == attrs.end() || !it->second) {
        return fallback;
    }
    const auto v = it->second.dyn_cast<::pir::StrAttribute>();
    if (!v) {
        throw std::invalid_argument(std::string(prefix) + "attribute '" + key + "' must be a string");
    }
    return v.AsString();
}

inline ::pir::Type ResolveOutDtype(const ::pir::AttributeMap & attrs,
                                   ::pir::Type                 default_dtype,
                                   const char *                prefix) {
    const auto it = attrs.find("out_dtype");
    if (it == attrs.end() || !it->second) {
        return default_dtype;
    }
    const auto attr = it->second.dyn_cast<paddle::dialect::DataTypeAttribute>();
    if (!attr) {
        throw std::invalid_argument(std::string(prefix) + "out_dtype must be a DataTypeAttribute");
    }
    auto * ctx = ::pir::IrContext::Instance();
    switch (attr.data()) {
        case ::phi::DataType::UNDEFINED:
            return default_dtype;
        case ::phi::DataType::FLOAT16:
            return ::pir::Float16Type::get(ctx);
        case ::phi::DataType::FLOAT32:
            return ::pir::Float32Type::get(ctx);
        case ::phi::DataType::INT8:
            return ::pir::Int8Type::get(ctx);
        default:
            throw std::invalid_argument(std::string(prefix) + "unsupported out_dtype");
    }
}

inline bool IsFloatOrHalf(::pir::Type t) {
    return t && (t.isa<::pir::Float16Type>() || t.isa<::pir::Float32Type>());
}

inline void ParseMergeFactors(const std::vector<int64_t> & merge_factors,
                              int64_t *                    mh_out,
                              int64_t *                    mw_out,
                              const char *                 prefix) {
    if ((merge_factors.size() % 2) != 0) {
        throw std::invalid_argument(std::string(prefix) + "merge_factors must contain [mh, mw] pairs");
    }
    int64_t mh = 1;
    int64_t mw = 1;
    for (size_t i = 0; i < merge_factors.size(); i += 2) {
        const int64_t fh = merge_factors[i];
        const int64_t fw = merge_factors[i + 1];
        if (fh < 1 || fw < 1 || (fh == 1 && fw == 1)) {
            throw std::invalid_argument(std::string(prefix) +
                                        "merge_factors pairs must have positive entries with at least one > 1");
        }
        mh = CheckedMul(mh, fh, prefix, "merge_factors height product overflows");
        mw = CheckedMul(mw, fw, prefix, "merge_factors width product overflows");
    }
    *mh_out = mh;
    *mw_out = mw;
}

inline std::vector<int64_t> DeriveOutputDims(const std::vector<int64_t> & x_dims,
                                             const std::string &          data_format,
                                             const std::string &          output_format,
                                             int64_t                      ph,
                                             int64_t                      pw,
                                             int64_t                      mh,
                                             int64_t                      mw,
                                             int64_t                      ic,
                                             int64_t                      oc,
                                             bool                         require_static,
                                             const char *                 prefix) {
    if (x_dims.size() != 4) {
        throw std::invalid_argument(std::string(prefix) + "input x must be rank-4");
    }
    const bool    nhwc = (data_format == "NHWC");
    const int64_t n    = x_dims[0];
    const int64_t c    = nhwc ? x_dims[3] : x_dims[1];
    const int64_t h    = nhwc ? x_dims[1] : x_dims[2];
    const int64_t w    = nhwc ? x_dims[2] : x_dims[3];

    if (c >= 0 && c != ic) {
        throw std::invalid_argument(std::string(prefix) + "input channels disagree with weight channels");
    }
    if (require_static && (n <= 0 || h <= 0 || w <= 0 || c <= 0)) {
        throw std::invalid_argument(std::string(prefix) + "static dimensions must be positive");
    }
    if ((n == 0) || (h == 0) || (w == 0) || (c == 0)) {
        throw std::invalid_argument(std::string(prefix) + "zero dimensions are unsupported");
    }
    const int64_t stride_h = CheckedMul(ph, mh, prefix, "patch height stride overflows");
    const int64_t stride_w = CheckedMul(pw, mw, prefix, "patch width stride overflows");
    if (h > 0 && (h % stride_h) != 0) {
        throw std::invalid_argument(std::string(prefix) + "input height must be divisible by patch_h * merge_h");
    }
    if (w > 0 && (w % stride_w) != 0) {
        throw std::invalid_argument(std::string(prefix) + "input width must be divisible by patch_w * merge_w");
    }
    const int64_t hp = h > 0 ? (h / ph) : -1;
    const int64_t wp = w > 0 ? (w / pw) : -1;
    const int64_t p  = (hp > 0 && wp > 0) ? CheckedMul(hp, wp, prefix, "patch token count overflows") : -1;

    if (output_format == "NLC") {
        return { n, p, oc };
    }
    if (output_format == "LC") {
        const int64_t m = (n > 0 && p > 0) ? CheckedMul(n, p, prefix, "flattened token count overflows") : -1;
        return { m, oc };
    }
    if (output_format == "NHWC") {
        if (mh != 1 || mw != 1) {
            throw std::invalid_argument(std::string(prefix) + "NHWC output_format requires empty merge_factors");
        }
        return { n, hp, wp, oc };
    }
    throw std::invalid_argument(std::string(prefix) + "unsupported output_format: " + output_format);
}

}  // namespace patch_embed_detail

// Semantic pd_op.patch_embed validation (9-slot dense QDQ schema: x, weight,
// bias?, x_scale?, x_zp?, weight_scale?, weight_zp?, out_scale?, out_zp?).
// Optional UINT8 affine pixel normalization is carried via norm_scale/norm_bias.
inline PatchEmbedSchemaResult ValidatePatchEmbed(const std::vector<::pir::Type> & inputs,
                                                 const ::pir::AttributeMap &      attrs,
                                                 bool                             require_static = true) {
    constexpr const char * kPrefix = "pd_op.patch_embed: ";
    const auto             require = [&](bool ok, const char * why) {
        if (!ok) {
            throw std::invalid_argument(std::string(kPrefix) + why);
        }
    };
    require(inputs.size() == 2 || inputs.size() == 3 || inputs.size() == 9,
            "requires (x, weight[, bias[, qdq_slots...]])");

    const auto x_type = inputs[0].dyn_cast<::pir::DenseTensorType>();
    const auto w_type = inputs[1].dyn_cast<::pir::DenseTensorType>();
    require(static_cast<bool>(x_type) && static_cast<bool>(w_type), "x and weight must be dense tensors");

    const std::string data_format   = patch_embed_detail::ReadStr(attrs, "data_format", "NHWC", kPrefix);
    const std::string weight_format = patch_embed_detail::ReadStr(attrs, "weight_format", "OIHW", kPrefix);
    const std::string output_format = patch_embed_detail::ReadStr(attrs, "output_format", "NLC", kPrefix);
    const std::string precision     = patch_embed_detail::ReadStr(attrs, "precision", "float", kPrefix);
    require(data_format == "NHWC" || data_format == "NCHW", "data_format must be NHWC or NCHW");
    require(weight_format == "OIHW" || weight_format == "OITHW", "weight_format must be OIHW or OITHW");
    require(precision == "float" || precision == "int8", "precision must be float or int8");

    const auto patch_size    = patch_embed_detail::ReadIntArray(attrs, "patch_size", /*required=*/true, kPrefix);
    const auto strides       = patch_embed_detail::ReadIntArray(attrs, "strides", /*required=*/false, kPrefix);
    const auto merge_factors = patch_embed_detail::ReadIntArray(attrs, "merge_factors", /*required=*/false, kPrefix);
    const int64_t temporal_repeat =
        patch_embed_detail::ReadInt(attrs, "temporal_repeat", /*fallback=*/1, /*required=*/false, kPrefix);
    require(patch_size.size() == 2 && patch_size[0] >= 1 && patch_size[1] >= 1,
            "patch_size must be a 2-element positive array [Ph, Pw]");
    require(strides.empty() || strides == patch_size, "strides must be empty or equal to patch_size");
    require(temporal_repeat >= 1, "temporal_repeat must be >= 1");

    int64_t mh = 1;
    int64_t mw = 1;
    patch_embed_detail::ParseMergeFactors(merge_factors, &mh, &mw, kPrefix);

    const auto w_dims = ::common::vectorize(w_type.dims());
    int64_t    oc = 0, ic = 0, w_ph = 0, w_pw = 0;
    if (temporal_repeat == 1) {
        require(weight_format == "OIHW" && w_dims.size() == 4,
                "temporal_repeat==1 requires OIHW rank-4 weight [Cout, C, Ph, Pw]");
        oc   = w_dims[0];
        ic   = w_dims[1];
        w_ph = w_dims[2];
        w_pw = w_dims[3];
    } else {
        require(weight_format == "OITHW" && w_dims.size() == 5 && w_dims[2] == temporal_repeat,
                "temporal_repeat>1 requires OITHW rank-5 weight [Cout, C, T, Ph, Pw]");
        oc   = w_dims[0];
        ic   = w_dims[1];
        w_ph = w_dims[3];
        w_pw = w_dims[4];
    }
    require(oc > 0 && ic > 0 && w_ph == patch_size[0] && w_pw == patch_size[1],
            "weight dimensions must be positive and match patch_size");

    const ::pir::Type x_dtype       = x_type.dtype();
    const ::pir::Type compute_dtype = w_type.dtype();
    const ::pir::Type out_dtype     = patch_embed_detail::ResolveOutDtype(attrs, compute_dtype, kPrefix);
    if (precision == "float") {
        require(patch_embed_detail::IsFloatOrHalf(compute_dtype), "float patch_embed requires FP16 or FP32 weight");
        require(out_dtype == compute_dtype, "float patch_embed out_dtype must match weight dtype");
        const bool valid_x =
            x_dtype == compute_dtype || x_dtype.isa<::pir::UInt8Type>() ||
            (x_dtype.isa<::pir::Float32Type>() && compute_dtype.isa<::pir::Float16Type>());
        require(valid_x, "unsupported input x dtype for float patch_embed");
        for (size_t slot = 3; slot < std::min<size_t>(inputs.size(), 9); ++slot) {
            require(!inputs[slot], "float patch_embed must have null QDQ slots");
        }
    } else {
        require(inputs.size() == 9, "int8 patch_embed requires full 9-slot QDQ schema");
        require(temporal_repeat == 1, "int8 patch_embed requires temporal_repeat == 1");
        require(compute_dtype.isa<::pir::Int8Type>(), "int8 patch_embed requires INT8 weight");
        require(x_dtype.isa<::pir::Int8Type>() || x_dtype.isa<::pir::Float32Type>() || x_dtype.isa<::pir::Float16Type>(),
                "int8 patch_embed requires INT8, FLOAT32 or FLOAT16 input x");
        require(out_dtype.isa<::pir::Int8Type>() || patch_embed_detail::IsFloatOrHalf(out_dtype),
                "int8 patch_embed requires INT8, FP16 or FP32 output");

        const auto check_qparam = [&](size_t s_slot, size_t z_slot, bool allow_per_channel, int64_t ch_len,
                                      const char * label) {
            const auto st = inputs[s_slot].dyn_cast<::pir::DenseTensorType>();
            const auto zt = inputs[z_slot].dyn_cast<::pir::DenseTensorType>();
            require(static_cast<bool>(st) && static_cast<bool>(zt), label);
            require(st.dtype().isa<::pir::Float32Type>() && zt.dtype().isa<::pir::Int8Type>(), label);
            const auto sd = ::common::vectorize(st.dims());
            const auto zd = ::common::vectorize(zt.dims());
            const auto valid_qdim = [&](const std::vector<int64_t> & d) {
                if (d.empty() || (d.size() == 1 && d[0] == 1)) {
                    return true;
                }
                return allow_per_channel && d.size() == 1 && d[0] == ch_len;
            };
            require(valid_qdim(sd) && valid_qdim(zd) && sd == zd, label);
        };
        check_qparam(3, 4, /*allow_per_channel=*/false, 1,
                     "int8 patch_embed requires scalar FP32/INT8 x_scale and x_zp");
        check_qparam(5, 6, /*allow_per_channel=*/true, oc,
                     "int8 patch_embed requires scalar or per-Cout FP32/INT8 weight_scale and weight_zp");
        if (out_dtype.isa<::pir::Int8Type>()) {
            check_qparam(7, 8, /*allow_per_channel=*/false, 1,
                         "int8-output patch_embed requires scalar FP32/INT8 out_scale and out_zp");
        } else {
            require(!inputs[7] && !inputs[8], "real-output int8 patch_embed must have null out_scale/out_zp");
        }
    }

    if (inputs.size() >= 3 && inputs[2]) {
        const auto b_type = inputs[2].dyn_cast<::pir::DenseTensorType>();
        const bool valid_bias_dtype =
            (precision == "int8") ? (b_type && b_type.dtype().isa<::pir::Float32Type>()) :
                                    (b_type && patch_embed_detail::IsFloatOrHalf(b_type.dtype()));
        require(valid_bias_dtype && b_type.dims().size() == 1 && b_type.dims()[0] == oc,
                "bias must be a 1D vector of length Cout (FP32 for int8, FP16/FP32 for float)");
    }
    patch_embed_detail::ValidateNormAffineAttrs(attrs, precision, x_dtype, ic, kPrefix);

    const auto out_dims = patch_embed_detail::DeriveOutputDims(
        ::common::vectorize(x_type.dims()), data_format, output_format, patch_size[0], patch_size[1], mh, mw, ic, oc,
        require_static, kPrefix);
    return { out_dims, out_dtype, compute_dtype, patch_size[0], patch_size[1], mh, mw, ic, oc, temporal_repeat,
             data_format, output_format };
}

// Specialized pd_op.patch_embed_mmt4d validation. Uses 10 fixed positional
// operands matching ops.yaml / PatchEmbedMmt4dOp:
//   [0]=x, [1]=packed_weight, [2]=bias, [3]=pad,
//   [4]=residual (nullable, present iff has_residual),
//   [5]=quant_scale (nullable, present iff precision=="int8"),
//   [6]=quant_correction (nullable, present iff non-HP precision=="int8"),
//   [7]=quant_out_zp (nullable, present iff non-HP requant precision=="int8"),
//   [8]=x_scale (nullable, present iff precision=="int8" && x is float),
//   [9]=x_zp (nullable, present iff precision=="int8" && x is float).
// logical_weight_shape = [Cout, C, Ph, Pw] is the single source of truth for
// channel counts and patch geometry (no redundant patch_size attribute).
inline PatchEmbedSchemaResult ValidatePatchEmbedMmt4d(const std::vector<::pir::Type> & inputs,
                                                      const ::pir::AttributeMap &      attrs,
                                                      bool                             require_static = true) {
    constexpr const char * kPrefix = "pd_op.patch_embed_mmt4d: ";
    const auto             require = [&](bool ok, const char * why) {
        if (!ok) {
            throw std::invalid_argument(std::string(kPrefix) + why);
        }
    };
    const std::string data_format   = patch_embed_detail::ReadStr(attrs, "data_format", "NHWC", kPrefix);
    const std::string output_format = patch_embed_detail::ReadStr(attrs, "output_format", "NLC", kPrefix);
    const std::string precision     = patch_embed_detail::ReadStr(attrs, "precision", "float", kPrefix);
    require(data_format == "NHWC" || data_format == "NCHW", "data_format must be NHWC or NCHW");
    require(precision == "float" || precision == "int8", "precision must be float or int8");

    const bool has_residual = patch_embed_detail::ReadBool(attrs, "has_residual", false, kPrefix);
    require(inputs.size() == 10U,
            "requires 10 fixed positional operands (x, packed_weight, bias, pad, residual?, quant_scale?, "
            "quant_correction?, quant_out_zp?, x_scale?, x_zp?)");
    for (size_t i = 0; i < 4U; ++i) {
        require(static_cast<bool>(inputs[i].dyn_cast<::pir::DenseTensorType>()),
                "operands 0..3 (x, packed_weight, bias, pad) must be non-null dense tensors");
    }
    require(static_cast<bool>(inputs[4]) == has_residual, "slot 4 (residual) presence disagrees with has_residual");

    const auto x_type = inputs[0].cast<::pir::DenseTensorType>();
    const auto w_type = inputs[1].cast<::pir::DenseTensorType>();
    const auto b_type = inputs[2].cast<::pir::DenseTensorType>();
    const auto p_type = inputs[3].cast<::pir::DenseTensorType>();

    const auto merge_factors =
        patch_embed_detail::ReadIntArray(attrs, "merge_factors", /*required=*/false, kPrefix);
    const auto logical_w =
        patch_embed_detail::ReadIntArray(attrs, "logical_weight_shape", /*required=*/true, kPrefix);
    const int64_t mb       = patch_embed_detail::ReadInt(attrs, "mb", 0, /*required=*/true, kPrefix);
    const int64_t nb       = patch_embed_detail::ReadInt(attrs, "nb", 0, /*required=*/true, kPrefix);
    const int64_t kb       = patch_embed_detail::ReadInt(attrs, "kb", 0, /*required=*/true, kPrefix);
    const int64_t epilogue = patch_embed_detail::ReadInt(attrs, "epilogue", 0, /*required=*/false, kPrefix);
    const bool    perm_inner = patch_embed_detail::ReadBool(attrs, "perm_inner", false, kPrefix);
    require(mb > 0 && nb > 0 && kb > 0, "mb, nb and kb must be positive");
    require(logical_w.size() == 4 && logical_w[0] > 0 && logical_w[1] > 0 && logical_w[2] >= 1 && logical_w[3] >= 1,
            "logical_weight_shape must be positive [Cout, C, Ph, Pw]");

    int64_t mh = 1;
    int64_t mw = 1;
    patch_embed_detail::ParseMergeFactors(merge_factors, &mh, &mw, kPrefix);

    const int64_t oc = logical_w[0];
    const int64_t ic = logical_w[1];
    const int64_t ph = logical_w[2];
    const int64_t pw = logical_w[3];
    const int64_t k  = patch_embed_detail::CheckedMul(
        ic, patch_embed_detail::CheckedMul(ph, pw, kPrefix, "patch area overflows"), kPrefix,
        "patch reduction K overflows");
    const int64_t nc              = (oc - 1) / nb + 1;
    const int64_t kc              = (k - 1) / kb + 1;
    const int64_t padded_channels = patch_embed_detail::CheckedMul(nc, nb, kPrefix, "padded channels overflow");

    const ::pir::Type compute_dtype = w_type.dtype();
    const ::pir::Type out_dtype     = patch_embed_detail::ResolveOutDtype(attrs, compute_dtype, kPrefix);
    const ::pir::Type x_dtype       = x_type.dtype();

    const auto is_scalar_tensor = [](const ::pir::DenseTensorType & t) {
        const auto d = ::common::vectorize(t.dims());
        return d.empty() || (d.size() == 1 && d[0] == 1);
    };
    const auto is_channel_vec = [&](const ::pir::DenseTensorType & t) {
        const auto d = ::common::vectorize(t.dims());
        if (d.empty()) {
            return false;
        }
        int64_t p = 1;
        for (int64_t v : d) {
            if (v <= 0) {
                return false;
            }
            p = patch_embed_detail::CheckedMul(p, v, kPrefix, "channel parameter size overflows");
        }
        return p == oc || p == padded_channels;
    };

    if (precision == "float") {
        require(patch_embed_detail::IsFloatOrHalf(compute_dtype) && out_dtype == compute_dtype,
                "float patch_embed_mmt4d requires FP16 or FP32 packed weight and matching output dtype");
        require((epilogue & (SpineEpilogue::kRequant | SpineEpilogue::kDequant | SpineEpilogue::kHpRequant |
                             SpineEpilogue::kHpDequant | SpineEpilogue::kHpAddBias)) == 0,
                "float patch_embed_mmt4d must not carry quantized or HP epilogue flags");
        require(x_dtype == compute_dtype || x_dtype.isa<::pir::UInt8Type>() ||
                    (x_dtype.isa<::pir::Float32Type>() && compute_dtype.isa<::pir::Float16Type>()),
                "unsupported input x dtype for float patch_embed_mmt4d");
        require(b_type.dtype().isa<::pir::Float32Type>() && b_type.dims().size() == 1 && b_type.dims()[0] == oc,
                "prepared bias must be 1D FP32 vector of length Cout");
        for (size_t slot = 5; slot < 10U; ++slot) {
            require(!inputs[slot], "float patch_embed_mmt4d must have null quantization slots 5..9");
        }
    } else {
        require(compute_dtype.isa<::pir::Int8Type>(), "int8 patch_embed_mmt4d requires INT8 packed weight");
        require(!perm_inner, "int8 patch_embed_mmt4d requires perm_inner == false");
        require(x_dtype.isa<::pir::Int8Type>() || x_dtype.isa<::pir::Float32Type>() || x_dtype.isa<::pir::Float16Type>(),
                "int8 patch_embed_mmt4d requires INT8, FLOAT32 or FLOAT16 input x");
        require(out_dtype.isa<::pir::Int8Type>() || patch_embed_detail::IsFloatOrHalf(out_dtype),
                "int8 patch_embed_mmt4d requires INT8, FP16 or FP32 output");

        const bool is_dequant = out_dtype.isa<::pir::Float16Type>() || out_dtype.isa<::pir::Float32Type>();
        const bool hp_requant = (epilogue & SpineEpilogue::kHpRequant) != 0;
        const bool hp_dequant = (epilogue & SpineEpilogue::kHpDequant) != 0;
        const bool hp_bias    = (epilogue & SpineEpilogue::kHpAddBias) != 0;
        const bool requant    = (epilogue & SpineEpilogue::kRequant) != 0;
        const bool dequant    = (epilogue & SpineEpilogue::kDequant) != 0;
        const bool add_bias   = (epilogue & SpineEpilogue::kAddBias) != 0;
        const bool is_hp      = hp_requant || hp_dequant;

        if (is_dequant) {
            require((is_hp ? (hp_dequant && hp_bias && !hp_requant && !requant && !dequant && !add_bias)
                           : (dequant && add_bias && !hp_bias && !hp_requant && !hp_dequant && !requant)),
                    "real-output int8 patch_embed_mmt4d requires DEQUANT or HP_DEQUANT epilogue");
        } else {
            require(!has_residual, "int8-output patch_embed_mmt4d does not support fused residual");
            require((is_hp ? (hp_requant && hp_bias && !hp_dequant && !requant && !dequant && !add_bias)
                           : (requant && add_bias && !hp_bias && !hp_requant && !hp_dequant && !dequant)),
                    "int8-output patch_embed_mmt4d requires REQUANT or HP_REQUANT epilogue");
        }

        const bool bias_dtype_ok =
            is_hp ? b_type.dtype().isa<::pir::Float16Type>() : b_type.dtype().isa<::pir::Float32Type>();
        require(bias_dtype_ok && is_channel_vec(b_type),
                "int8 patch_embed_mmt4d prepared bias dtype/length mismatch");

        const auto s_type = inputs[5].dyn_cast<::pir::DenseTensorType>();
        require(static_cast<bool>(s_type) &&
                    (is_hp ? s_type.dtype().isa<::pir::Float16Type>() : s_type.dtype().isa<::pir::Float32Type>()) &&
                    is_channel_vec(s_type),
                "int8 patch_embed_mmt4d requires prepared quant_scale (FP16 for HP, FP32 otherwise)");

        if (is_hp) {
            require(!inputs[6] && !inputs[7],
                    "HP int8 patch_embed_mmt4d must have null quant_correction and quant_out_zp");
        } else {
            const auto c_type = inputs[6].dyn_cast<::pir::DenseTensorType>();
            require(static_cast<bool>(c_type) && c_type.dtype().isa<::pir::Int32Type>() && is_channel_vec(c_type),
                    "ordinary int8 patch_embed_mmt4d requires INT32 quant_correction");
            if (is_dequant) {
                require(!inputs[7], "dequant int8 patch_embed_mmt4d must have null quant_out_zp");
            } else {
                const auto oz_type = inputs[7].dyn_cast<::pir::DenseTensorType>();
                require(static_cast<bool>(oz_type) && oz_type.dtype().isa<::pir::Int8Type>() &&
                            is_scalar_tensor(oz_type),
                        "ordinary requant int8 patch_embed_mmt4d requires scalar INT8 quant_out_zp");
            }
        }

        const bool fused_input_quant = !x_dtype.isa<::pir::Int8Type>();
        if (fused_input_quant) {
            const auto xs_type = inputs[8].dyn_cast<::pir::DenseTensorType>();
            const auto xz_type = inputs[9].dyn_cast<::pir::DenseTensorType>();
            require(static_cast<bool>(xs_type) && xs_type.dtype().isa<::pir::Float32Type>() &&
                        is_scalar_tensor(xs_type) && static_cast<bool>(xz_type) &&
                        xz_type.dtype().isa<::pir::Int8Type>() && is_scalar_tensor(xz_type),
                    "fused-quant int8 patch_embed_mmt4d requires scalar FP32 x_scale and INT8 x_zp");
        } else {
            require(!inputs[8] && !inputs[9], "direct int8-input patch_embed_mmt4d must have null x_scale/x_zp");
        }
    }

    patch_embed_detail::ValidateNormAffineAttrs(attrs, precision, x_dtype, ic, kPrefix);

    require(p_type.dtype() == compute_dtype && p_type.dims().size() == 1 && p_type.dims()[0] >= 1,
            "pad must be a non-empty 1D tensor of compute_dtype");

    const int64_t        inner0 = perm_inner ? kb : nb;
    const int64_t        inner1 = perm_inner ? nb : kb;
    std::vector<int64_t> expected_w =
        data_format == "NHWC" ? std::vector<int64_t>{ 1, nc, kc, inner0, inner1 } :
                                std::vector<int64_t>{ nc, kc, inner0, inner1 };
    require(::common::vectorize(w_type.dims()) == expected_w, "packed_weight shape disagrees with data_format/nb/kb");

    const auto out_dims = patch_embed_detail::DeriveOutputDims(
        ::common::vectorize(x_type.dims()), data_format, output_format, ph, pw, mh, mw, ic, oc,
        require_static, kPrefix);

    if (has_residual) {
        const auto r_type = inputs[4].dyn_cast<::pir::DenseTensorType>();
        require(static_cast<bool>(r_type), "residual must be a dense tensor");
        const auto r_dims = ::common::vectorize(r_type.dims());
        require(r_type.dtype() == out_dtype && r_dims.size() == out_dims.size(),
                "residual must match output dtype and rank");
        for (size_t i = 0; i < out_dims.size(); ++i) {
            require(r_dims[i] < 0 || out_dims[i] < 0 || r_dims[i] == out_dims[i],
                    "residual shape disagrees with output shape");
        }
    }
    return { out_dims, out_dtype, compute_dtype, ph, pw, mh, mw, ic, oc, 1,
             data_format, output_format };
}

}  // namespace paddle::dialect
