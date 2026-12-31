// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_conv_add_fusion_pass.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_constant_preparation.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_dense_quantization.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/phi_meta/common/float16.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "spe_kernel_artifacts.h"
#include "utils/node_helper.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace cinn::dialect::ir {
namespace {
using ::paddle::dialect::CastOp;
using ::paddle::dialect::Conv2dIm2colMmt4dOp;
using ::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp;
using ::paddle::dialect::MatmulMmt4dConstantOp;
using ::paddle::dialect::MatmulMmt4dConstantWithBinaryOp;
using ::paddle::dialect::SpineEpilogue;

std::optional<double> ReadScalar(::pir::Value value, const ::pir::TensorDataContext & constants) {
    if (!value) {
        return {};
    }
    const auto dims = ::pir::ValueDims(value);
    if (!std::all_of(dims.begin(), dims.end(), [](int64_t d) { return d == 1; })) {
        return {};
    }
    const auto data = constants.Read(value);
    if (data.size() == 1) {
        return data[0];
    }
    if (const auto literal = ::paddle::dialect::ReadAssignValueSplat(value)) {
        return literal->to<double>();
    }
    return {};
}

bool SameEncoding(::pir::Value                     scale,
                  ::pir::Value                     zero,
                  const DenseOutputEncoding &      other,
                  const ::pir::TensorDataContext & constants) {
    const auto a = ReadScalar(scale, constants), b = ReadScalar(zero, constants);
    const auto c = ReadScalar(other.scale, constants), d = ReadScalar(other.zero_point, constants);
    return a && b && c && d && *a == *c && *b == *d;
}

bool PositiveScalar(::pir::Value value, const ::pir::TensorDataContext & constants) {
    const auto scalar = ReadScalar(value, constants);
    return ::pir::ValueDtype(value).isa<::pir::Float32Type>() && scalar && std::isfinite(*scalar) && *scalar > 0 &&
           std::isfinite(1.f / static_cast<float>(*scalar));
}

bool IntegerZero(::pir::Value value, const ::pir::TensorDataContext & constants) {
    const auto scalar = ReadScalar(value, constants);
    return ::pir::ValueDtype(value).isa<::pir::Int8Type>() && scalar && *scalar >= -128 && *scalar <= 127 &&
           std::trunc(*scalar) == *scalar;
}

std::vector<double> ReadBiasValues(::pir::Value value, int64_t channels, const ::pir::TensorDataContext & context) {
    if (!value) {
        return std::vector<double>(static_cast<size_t>(channels), 0.0);
    }
    if (const auto literal = ::paddle::dialect::ReadAssignValueSplat(value)) {
        return std::vector<double>(static_cast<size_t>(channels), literal->to<double>());
    }
    auto values = context.Read(value);
    if (!values.empty()) {
        return values;
    }
    auto * producer = value.defining_op();
    if (!producer) {
        return {};
    }
    if ((producer->name() == "pd_op.cast" || producer->name() == "pd_op.copy") && producer->num_operands() == 1) {
        values          = ReadBiasValues(producer->operand_source(0), channels, context);
        const auto type = value.type().dyn_cast<::paddle::dialect::DenseTensorType>();
        if (!type || (!type.dtype().isa<::pir::Float32Type>() && !type.dtype().isa<::pir::Float16Type>())) {
            return {};
        }
        for (auto & scalar : values) {
            scalar = type.dtype().isa<::pir::Float16Type>()
                         ? static_cast<float>(phi::dtype::float16(static_cast<float>(scalar)))
                         : static_cast<float>(scalar);
        }
        return values;
    }
    if ((producer->name() == "pd_op.squeeze" || producer->name() == "pd_op.reshape") && producer->num_operands() >= 1) {
        const auto inner = producer->operand_source(0);
        if (inner && inner.defining_op() && inner.defining_op()->name() == "pd_op.dequantize_linear") {
            try {
                ::pir::Value       direct;
                std::vector<float> folded;
                if (!::pir::EvaluateBias(value, context, &direct, &folded, true)) {
                    return {};
                }
                return direct ? context.Read(direct) : std::vector<double>(folded.begin(), folded.end());
            } catch (const std::invalid_argument &) {
                return {};
            }
        }
        return ReadBiasValues(inner, channels, context);
    }
    if (producer->name() == "pd_op.dequantize_linear") {
        try {
            ::pir::Value       direct;
            std::vector<float> folded;
            if (!::pir::EvaluateBias(value, context, &direct, &folded, true)) {
                return {};
            }
            return direct ? context.Read(direct) : std::vector<double>(folded.begin(), folded.end());
        } catch (const std::invalid_argument &) {
            return {};
        }
    }
    return {};
}

// Prove that the quantized fused HP epilogue (normalized into the final output
// quantization domain by 1 / ys) stays finite and accurate in binary16:
//   - scale_hp[c]    = half(xs * ws[c] / ys) passes IsInt8HpRequantScaleSafe
//   - bias_hp[c]     = half((-xz * sum(W[c])) * scale + bias[c] / ys) is finite
//   - norm_rhs_scale = half(rs / ys) is finite normal binary16 (> 0) and
//     (residual - rz) * norm_rhs_scale stays finite across int8 [-128, 127]
//   - norm_min/max   = half(((lo/hi - oz) * os) / ys) are finite and ordered
bool IsFusedInt8HpSafe(const QuantizedDenseRecipe &     recipe,
                       const ::pir::TensorDataContext & context,
                       int64_t                          input_channels,
                       bool                             is_matmul,
                       bool                             trans_b,
                       double                           xs,
                       double                           xz,
                       const std::vector<double> &      ws,
                       double                           os,
                       double                           oz,
                       double                           lo,
                       double                           hi,
                       double                           rs,
                       double                           rz,
                       double                           ys) {
    const int64_t channels = recipe.channels;
    if (channels <= 0 || input_channels <= 0 || input_channels > std::numeric_limits<int64_t>::max() / 128 ||
        input_channels > std::numeric_limits<int64_t>::max() / channels) {
        return false;
    }
    if (ws.size() != 1u && ws.size() != static_cast<size_t>(channels)) {
        return false;
    }
    const float     norm_rhs_scale     = static_cast<float>(rs) / static_cast<float>(ys);
    const float     half_rhs_scale     = static_cast<float>(phi::dtype::float16(norm_rhs_scale));
    constexpr float kMinNormalBinary16 = 0x1p-14f;
    if (!std::isfinite(norm_rhs_scale) || !std::isfinite(half_rhs_scale) || half_rhs_scale < kMinNormalBinary16) {
        return false;
    }
    const float max_rhs_delta = static_cast<float>(std::max(std::abs(-128.0 - rz), std::abs(127.0 - rz)));
    if (!std::isfinite(static_cast<float>(phi::dtype::float16(max_rhs_delta * half_rhs_scale)))) {
        return false;
    }
    const float norm_min = (static_cast<float>(lo - oz) * static_cast<float>(os)) / static_cast<float>(ys);
    const float norm_max = (static_cast<float>(hi - oz) * static_cast<float>(os)) / static_cast<float>(ys);
    const float half_min = static_cast<float>(phi::dtype::float16(norm_min));
    const float half_max = static_cast<float>(phi::dtype::float16(norm_max));
    if (!std::isfinite(norm_min) || !std::isfinite(norm_max) || !std::isfinite(half_min) || !std::isfinite(half_max) ||
        half_min > half_max) {
        return false;
    }
    const auto weights = context.Int8Data(recipe.logical_weight);
    if (weights.size() != static_cast<size_t>(input_channels * channels)) {
        return false;
    }
    const auto bias_vals = ReadBiasValues(recipe.bias, channels, context);
    if (bias_vals.size() != static_cast<size_t>(channels)) {
        return false;
    }
    ::pir::TensorDataContext::Int8Statistics statistics;
    for (int64_t channel = 0; channel < channels; ++channel) {
        const double w_scale = ws[ws.size() == 1 ? 0 : static_cast<size_t>(channel)];
        if (!std::isfinite(w_scale) || w_scale <= 0) {
            return false;
        }
        const float scale = static_cast<float>(xs) * static_cast<float>(w_scale) / static_cast<float>(ys);
        if (!::spacemit::utils::IsInt8HpRequantScaleSafe(scale, input_channels)) {
            return false;
        }
        const auto fits = [&](int64_t sum) {
            const double column = -xz * static_cast<double>(sum);
            if (!std::isfinite(column) || column < std::numeric_limits<int32_t>::min() ||
                column > std::numeric_limits<int32_t>::max()) {
                return false;
            }
            const volatile float scaled_column = static_cast<float>(column) * scale;
            const float          real_bias = static_cast<float>(bias_vals[static_cast<size_t>(channel)]) /
                                    static_cast<float>(ys);
            const float corrected = scaled_column + real_bias;
            return std::isfinite(static_cast<float>(phi::dtype::float16(corrected)));
        };
        if (fits(-128 * input_channels) && fits(127 * input_channels)) {
            continue;
        }
        if (!statistics) {
            const size_t axis = is_matmul && !trans_b ? 1 : 0;
            statistics        = context.ReduceInt8(recipe.logical_weight, axis);
        }
        if (!fits((*statistics)[static_cast<size_t>(channel)].sum)) {
            return false;
        }
    }
    return true;
}

bool SameStaticRowsAndN(const std::vector<int64_t> & a, const std::vector<int64_t> & b) {
    if (a.size() < 2 || b.size() < 2 || a.back() <= 0 || a.back() != b.back()) {
        return false;
    }
    int64_t rows_a = 1;
    for (size_t i = 0; i + 1 < a.size(); ++i) {
        if (a[i] <= 0 || a[i] > std::numeric_limits<int64_t>::max() / rows_a) {
            return false;
        }
        rows_a *= a[i];
    }
    int64_t rows_b = 1;
    for (size_t i = 0; i + 1 < b.size(); ++i) {
        if (b[i] <= 0 || b[i] > std::numeric_limits<int64_t>::max() / rows_b) {
            return false;
        }
        rows_b *= b[i];
    }
    return rows_a == rows_b;
}

// Verify exact same shape with no broadcasting across result, residual, and
// add_out. Dynamic dimensions are permitted only when symbolic shape analysis
// proves per-axis equality across all three values.
bool HasProvenEqualShape(::pir::Value                          result,
                         ::pir::Value                          residual,
                         ::pir::Value                          add_out,
                         size_t                                min_rank,
                         size_t                                max_rank,
                         const ::pir::ShapeConstraintIRAnalysis * shape_analysis) {
    const auto res_dims = ::pir::ValueDims(result);
    const auto rhs_dims = ::pir::ValueDims(residual);
    const auto out_dims = ::pir::ValueDims(add_out);
    if (res_dims.size() < min_rank || res_dims.size() > max_rank || rhs_dims != res_dims || out_dims != res_dims) {
        return false;
    }
    bool has_dynamic = false;
    for (int64_t d : res_dims) {
        if (d == 0) {
            return false;
        }
        if (d < 0) {
            has_dynamic = true;
        }
    }
    if (!has_dynamic) {
        return true;
    }
    if (shape_analysis == nullptr) {
        return false;
    }
    const auto * s_res = shape_analysis->TryGetShapeOrDataForValue(result);
    const auto * s_rhs = shape_analysis->TryGetShapeOrDataForValue(residual);
    const auto * s_out = shape_analysis->TryGetShapeOrDataForValue(add_out);
    if (!s_res || !s_rhs || !s_out || !s_res->isa<symbol::TensorShapeOrDataDimExprs>() ||
        !s_rhs->isa<symbol::TensorShapeOrDataDimExprs>() || !s_out->isa<symbol::TensorShapeOrDataDimExprs>()) {
        return false;
    }
    const auto & a = s_res->shape();
    const auto & b = s_rhs->shape();
    const auto & c = s_out->shape();
    if (a.size() != res_dims.size() || b.size() != res_dims.size() || c.size() != res_dims.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!shape_analysis->IsEqual(a[i], b[i]) || !shape_analysis->IsEqual(a[i], c[i])) {
            return false;
        }
    }
    return true;
}

class ConvAddFusionPass final : public ::pir::Pass {
  public:
    ConvAddFusionPass(const common::Target & target, bool disable_hp) :
        Pass("spine_conv_add_fusion_pass", 2),
        caps_(hlir::framework::MakeTargetCapabilities(target)),
        disable_hp_(disable_hp) {}

    bool CanApplyOn(::pir::Operation * op) const override { return op->isa<::pir::ModuleOp>(); }

    void Run(::pir::Operation * module) override {
        if (!::pir::GraphOutputs(*this) || !::pir::GraphTensors(*this) || !::pir::GraphInitializers(*this)) {
            return;
        }
        auto &       block        = module->dyn_cast<::pir::ModuleOp>().block();
        auto &       outputs      = *::pir::GraphOutputs(*this);
        auto &       context      = *::pir::GraphTensors(*this);
        const auto & initializers = *::pir::GraphInitializers(*this);
        auto *       program      = module->GetParentProgram();
        const ::pir::ShapeConstraintIRAnalysis * shape_analysis =
            program ? &::pir::ShapeAnalysisManager::Instance().Get(program) : nullptr;
        std::unordered_set<::pir::Value> constants(initializers.begin(), initializers.end());
        for (auto & op : block) {
            if (HasConstantPreparationInputs(&op, constants)) {
                for (auto result : op.results()) {
                    constants.insert(result);
                }
            }
        }
        std::vector<::pir::Operation *> adds;
        for (auto & op : block) {
            if (op.name() == "pd_op.add") {
                adds.push_back(&op);
            }
        }
        for (auto * add : adds) {
            if (TryFusePatchEmbedAdd(add, 0, block, outputs, shape_analysis) ||
                TryFusePatchEmbedAdd(add, 1, block, outputs, shape_analysis)) {
                continue;
            }
            if (!TryFuse(add, 0, block, outputs, context, constants, shape_analysis)) {
                TryFuse(add, 1, block, outputs, context, constants, shape_analysis);
            }
        }
    }

  private:
    bool TryFusePatchEmbedAdd(::pir::Operation *                       add,
                              size_t                                   side,
                              ::pir::Block &                           block,
                              std::vector<::pir::Value> &              outputs,
                              const ::pir::ShapeConstraintIRAnalysis * shape_analysis) const {
        if (add->num_results() != 1 || add->num_operands() < 2 || add->HasAttribute("activation") ||
            add->HasAttribute("fused_activation")) {
            return false;
        }
        const auto add_prec = add->attribute<::pir::StrAttribute>("precision");
        if (add_prec && add_prec.AsString() != "float") {
            return false;
        }
        for (uint32_t i = 2; i < add->num_operands(); ++i) {
            if (add->operand_source(i)) {
                return false;
            }
        }
        const auto result   = add->operand_source(side);
        const auto residual = add->operand_source(1 - side);
        auto *     producer = result ? result.defining_op() : nullptr;
        if (!producer || producer->name() != "pd_op.patch_embed_mmt4d" || !residual || result.use_count() != 1 ||
            std::find(outputs.begin(), outputs.end(), result) != outputs.end()) {
            return false;
        }
        const auto        has_res    = producer->attribute<::pir::BoolAttribute>("has_residual");
        const auto        prec       = producer->attribute<::pir::StrAttribute>("precision");
        const std::string prec_str   = prec ? prec.AsString() : "float";
        const bool        is_int8    = (prec_str == "int8");
        if ((has_res && has_res.data()) || (prec_str != "float" && !is_int8)) {
            return false;
        }
        const auto dtype = ::pir::ValueDtype(add->result(0));
        if ((!dtype.isa<::pir::Float16Type>() && !dtype.isa<::pir::Float32Type>()) ||
            ::pir::ValueDtype(result) != dtype || ::pir::ValueDtype(residual) != dtype) {
            return false;
        }
        if (!HasProvenEqualShape(result, residual, add->result(0), 2, 4, shape_analysis)) {
            return false;
        }
        const int64_t mb         = ::pir::IntAttr(producer, "mb");
        const int64_t nb         = ::pir::IntAttr(producer, "nb");
        const int64_t kb         = ::pir::IntAttr(producer, "kb");
        const bool    perm_inner = producer->attribute<::pir::BoolAttribute>("perm_inner") &&
                                producer->attribute<::pir::BoolAttribute>("perm_inner").data();
        const int64_t epilogue = ::pir::IntAttr(producer, "epilogue");
        const int     out_kind = static_cast<int>(dtype.isa<::pir::Float16Type>() ? backends::SpeKernelDType::kFloat16 :
                                                                                    backends::SpeKernelDType::kFloat32);
        const int     in_kind  = is_int8 ? static_cast<int>(backends::SpeKernelDType::kInt8) : out_kind;
        if (!backends::SupportsSpeMmt4dAdd(caps_.KernelTarget(), in_kind, out_kind, mb, nb, kb, perm_inner, epilogue)) {
            return false;
        }

        auto * ctx      = add->ir_context();
        auto   operands = producer->operands_source();
        if (operands.size() != 10U) {
            return false;
        }
        operands[4] = residual;
        const auto read_int_vec = [&](const char * key) {
            std::vector<int64_t> out;
            if (const auto arr = producer->attribute<::pir::ArrayAttribute>(key)) {
                out.reserve(arr.size());
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (const auto v = arr.at(i).dyn_cast<::pir::Int64Attribute>()) {
                        out.push_back(v.data());
                    } else if (const auto v32 = arr.at(i).dyn_cast<::pir::Int32Attribute>()) {
                        out.push_back(v32.data());
                    }
                }
            }
            return out;
        };
        const auto read_float_vec = [&](const char * key) {
            std::vector<float> out;
            if (const auto arr = producer->attribute<::pir::ArrayAttribute>(key)) {
                out.reserve(arr.size());
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (const auto f = arr.at(i).dyn_cast<::pir::FloatAttribute>()) {
                        out.push_back(f.data());
                    } else if (const auto d = arr.at(i).dyn_cast<::pir::DoubleAttribute>()) {
                        out.push_back(static_cast<float>(d.data()));
                    }
                }
            }
            return out;
        };
        const auto read_str = [&](const char * key, const std::string & def) {
            const auto s = producer->attribute<::pir::StrAttribute>(key);
            return s ? s.AsString() : def;
        };
        ::phi::DataType out_phi_dtype = ::phi::DataType::UNDEFINED;
        if (const auto od = producer->attribute<::paddle::dialect::DataTypeAttribute>("out_dtype")) {
            out_phi_dtype = od.data();
        }
        ::pir::Builder builder(ctx, &block);
        builder.set_insertion_point(add);
        auto fused = builder.Build<::paddle::dialect::PatchEmbedMmt4dOp>(
            operands[0], operands[1], operands[2], operands[3], operands[4], operands[5], operands[6], operands[7],
            operands[8], operands[9], read_int_vec("logical_weight_shape"), read_int_vec("merge_factors"),
            read_str("data_format", "NHWC"), read_str("output_format", "NLC"), mb, nb, kb, perm_inner, epilogue,
            prec_str, /*has_residual=*/true, read_float_vec("norm_scale"), read_float_vec("norm_bias"), out_phi_dtype);
        ::pir::CopySourceProvenance(add->result(0), fused.result(0));
        ::pir::ReplaceValueAndOutputs(add->result(0), fused.result(0), &outputs);
        add->Erase();
        producer->Erase();
        return true;
    }
    bool TryFuse(::pir::Operation *                       add,
                 size_t                                   side,
                 ::pir::Block &                           block,
                 std::vector<::pir::Value> &              outputs,
                 const ::pir::TensorDataContext &         context,
                 const std::unordered_set<::pir::Value> & constants,
                 const ::pir::ShapeConstraintIRAnalysis * shape_analysis) const {
        if (add->num_results() != 1 || add->HasAttribute("activation") || add->HasAttribute("fused_activation")) {
            return false;
        }
        const auto add_prec_attr = add->attribute<::pir::StrAttribute>("precision");
        const bool is_int8       = add_prec_attr && add_prec_attr.AsString() == "int8";
        const bool is_float      = !add_prec_attr || add_prec_attr.AsString() == "float";
        if (is_int8) {
            if (add->num_operands() != 8) {
                return false;
            }
        } else if (is_float) {
            if (add->num_operands() < 2) {
                return false;
            }
            for (uint32_t i = 2; i < add->num_operands(); ++i) {
                if (add->operand_source(i)) {
                    return false;
                }
            }
        } else {
            return false;
        }

        const auto result   = add->operand_source(side);
        const auto residual = add->operand_source(1 - side);
        auto *     producer = result ? result.defining_op() : nullptr;
        if (!producer || !residual || result.use_count() != 1 ||
            std::find(outputs.begin(), outputs.end(), result) != outputs.end()) {
            return false;
        }

        // Look through a row-restoring Reshape (e.g., from MatmulRowsPass or
        // flattened [B*S, N] -> [B, S, N] projections) between constant MatMul
        // and same-shape residual Add.
        ::pir::Operation * restore_reshape = nullptr;
        ::pir::Value       mm_result       = result;
        if (producer->isa<::paddle::dialect::ReshapeOp>() && producer->num_operands() >= 1 &&
            producer->num_operands() <= 2 && producer->num_results() == 1) {
            const auto inner    = producer->operand_source(0);
            auto *     inner_op = inner ? inner.defining_op() : nullptr;
            if (inner_op && inner_op->isa<MatmulMmt4dConstantOp>() && inner.use_count() == 1 &&
                std::find(outputs.begin(), outputs.end(), inner) == outputs.end() &&
                SameStaticRowsAndN(::pir::ValueDims(inner), ::pir::ValueDims(result))) {
                restore_reshape = producer;
                mm_result       = inner;
                producer        = inner_op;
            }
        }

        const bool is_conv   = producer->isa<Conv2dIm2colMmt4dOp>();
        const bool is_matmul = producer->isa<MatmulMmt4dConstantOp>();
        if (!is_conv && !is_matmul) {
            return false;
        }

        const auto dtype = ::pir::ValueDtype(add->result(0));
        if (is_int8) {
            if (!dtype.isa<::pir::Int8Type>()) {
                return false;
            }
        } else if (!dtype.isa<::pir::Float16Type>() && !dtype.isa<::pir::Float32Type>()) {
            return false;
        }
        const auto input_dtype = ::pir::ValueDtype(producer->operand_source(0));
        const bool dequant = is_float && input_dtype.isa<::pir::Int8Type>();
        if (::pir::ValueDtype(result) != dtype || ::pir::ValueDtype(mm_result) != dtype ||
            ::pir::ValueDtype(residual) != dtype || (!dequant && input_dtype != dtype)) {
            return false;
        }

        const std::string expected_prec = (is_int8 || dequant) ? "int8" : "float";
        int64_t           old_nb = 0, old_kb = 0, input_channels = 0;
        bool              old_perm_inner = false;
        if (is_conv) {
            auto old = producer->dyn_cast<Conv2dIm2colMmt4dOp>();
            if (old.precision() != expected_prec || old.data_format() != "NHWC" || old.group() != 1 ||
                old.kernel_size() != std::vector<int64_t>{ 1, 1 } || old.strides() != std::vector<int64_t>{ 1, 1 } ||
                old.dilations() != std::vector<int64_t>{ 1, 1 } ||
                old.paddings() != std::vector<int64_t>{ 0, 0, 0, 0 }) {
                return false;
            }
            if (!HasProvenEqualShape(result, residual, add->result(0), 4, 4, shape_analysis)) {
                return false;
            }
            old_nb         = old.nb();
            old_kb         = old.kb();
            old_perm_inner = old.perm_inner();
            const auto lws = ::pir::IntArrayAttr(producer, "logical_weight_shape");
            if (lws.size() == 4 && lws[1] > 0) {
                input_channels = lws[1];
            } else {
                const auto in_dims = ::pir::ValueDims(producer->operand_source(0));
                if (in_dims.size() == 4 && in_dims[3] > 0) {
                    input_channels = in_dims[3];
                }
            }
        } else {
            auto old = producer->dyn_cast<MatmulMmt4dConstantOp>();
            if (old.precision() != expected_prec) {
                return false;
            }
            if (!HasProvenEqualShape(result, residual, add->result(0), 2, std::numeric_limits<size_t>::max(),
                                     shape_analysis)) {
                return false;
            }
            old_nb         = old.nb();
            old_kb         = old.kb();
            old_perm_inner = old.perm_inner();
            const auto lws = ::pir::IntArrayAttr(producer, "logical_weight_shape");
            if (lws.size() == 2) {
                input_channels = lws[old.transB() ? 1 : 0];
            } else {
                const auto in_dims = ::pir::ValueDims(producer->operand_source(0));
                const bool trans_a = producer->HasAttribute("transA") &&
                                     producer->attribute<::pir::BoolAttribute>("transA").data();
                if (in_dims.size() >= 2) {
                    input_channels = in_dims[in_dims.size() - (trans_a ? 2 : 1)];
                }
            }
        }
        if (input_channels <= 0) {
            return false;
        }

        if (is_int8) {
            if (old_perm_inner) {
                return false;
            }
            auto recipe =
                is_conv ? ReadQuantizedConvRecipe(producer, context) : ReadQuantizedMatmulRecipe(producer, context);
            if (!recipe) {
                return false;
            }
            const size_t lhs_scale = 2 + 2 * side, rhs_scale = 2 + 2 * (1 - side);
            if (!SameEncoding(add->operand_source(lhs_scale), add->operand_source(lhs_scale + 1),
                              { recipe->output_scale, recipe->output_zero }, context)) {
                return false;
            }
            for (auto slot : { size_t(2), size_t(4), size_t(6) }) {
                if (!constants.count(add->operand_source(slot)) || !constants.count(add->operand_source(slot + 1)) ||
                    !PositiveScalar(add->operand_source(slot), context) ||
                    !IntegerZero(add->operand_source(slot + 1), context)) {
                    return false;
                }
            }
            for (auto value : { recipe->feature_scale, recipe->weight_scale, recipe->feature_zero,
                                recipe->output_scale, recipe->output_zero, recipe->packed_weight }) {
                if (!constants.count(value)) {
                    return false;
                }
            }
            if (recipe->bias && !constants.count(recipe->bias)) {
                return false;
            }
            if (!PositiveScalar(recipe->feature_scale, context) || !IntegerZero(recipe->feature_zero, context)) {
                return false;
            }
            const auto xs = ReadScalar(recipe->feature_scale, context);
            const auto xz = ReadScalar(recipe->feature_zero, context);
            const auto ys = ReadScalar(add->operand_source(6), context);
            const auto rs = ReadScalar(add->operand_source(rhs_scale), context);
            const auto rz = ReadScalar(add->operand_source(rhs_scale + 1), context);
            const auto ws = context.Read(recipe->weight_scale);
            const auto os = ReadScalar(recipe->output_scale, context);
            const auto oz = ReadScalar(recipe->output_zero, context);
            const auto lo = producer->operand_source(3) ? ReadScalar(producer->operand_source(3), context)
                                                        : std::optional<double>(-128);
            const auto hi = producer->operand_source(4) ? ReadScalar(producer->operand_source(4), context)
                                                        : std::optional<double>(127);
            if (!xs || !xz || !ys || !rs || !rz || ws.empty() || !os || !oz || !lo || !hi || !std::isfinite(*lo) ||
                !std::isfinite(*hi) || *lo < -128 || *hi > 127 || *lo > *hi || std::trunc(*lo) != *lo ||
                std::trunc(*hi) != *hi) {
                return false;
            }
            for (auto scale : ws) {
                if (!std::isfinite(scale) || scale <= 0) {
                    return false;
                }
            }
            const bool trans_b = is_matmul && producer->dyn_cast<MatmulMmt4dConstantOp>().transB();
            const bool hp_safe = IsFusedInt8HpSafe(*recipe, context, input_channels, is_matmul, trans_b, *xs, *xz, ws,
                                                   *os, *oz, *lo, *hi, *rs, *rz, *ys);
            const auto tile =
                hlir::framework::DecideMmt4dAddTile(caps_, dtype, input_channels, is_matmul, hp_safe, disable_hp_);
            if (!tile || tile->nb != old_nb || tile->kb != old_kb || tile->perm_inner != old_perm_inner) {
                return false;
            }

            ::pir::Builder builder(add->ir_context(), &block);
            builder.set_insertion_point(add);
            const auto scalar = [&](double value, ::pir::Type t) {
                return ::paddle::dialect::BuildAssignValue(builder, value, { 1 }, t);
            };
            const auto   f32 = ::pir::Float32Type::get(add->ir_context());
            const auto   i8  = ::pir::Int8Type::get(add->ir_context());
            ::pir::Value minimum;
            ::pir::Value maximum;
            ::pir::Value fused_rhs_scale;
            ::pir::Value fused_out_scale;
            if (tile->hp_epilogue) {
                if (!recipe->bias) {
                    recipe->bias = ::paddle::dialect::BuildAssignValue(builder, 0.0, { recipe->channels }, f32);
                }
                // Normalize the fused HP epilogue into the final output quantization
                // domain (1 / ys) so ColSumColScaleHpOp produces scale_hp = xs*ws/ys
                // and bias_hp = (-xz*colsum*xs*ws + bias)/ys directly in binary16,
                // avoiding xs*ws subnormal underflow and 1/ys overflow.
                minimum =
                    scalar((static_cast<float>(*lo - *oz) * static_cast<float>(*os)) / static_cast<float>(*ys), f32);
                maximum =
                    scalar((static_cast<float>(*hi - *oz) * static_cast<float>(*os)) / static_cast<float>(*ys), f32);
                recipe->output_scale = add->operand_source(6);
                recipe->output_zero  = scalar(0, i8);
                fused_rhs_scale      = scalar(static_cast<float>(*rs) / static_cast<float>(*ys), f32);
                fused_out_scale      = scalar(1.0, f32);
            } else {
                minimum              = scalar(static_cast<float>(*lo - *oz) * static_cast<float>(*os), f32);
                maximum              = scalar(static_cast<float>(*hi - *oz) * static_cast<float>(*os), f32);
                recipe->output_scale = scalar(1, f32);
                recipe->output_zero  = scalar(0, i8);
                fused_rhs_scale      = add->operand_source(rhs_scale);
                fused_out_scale      = add->operand_source(6);
            }
            const auto prepared  = BuildDenseQuantization(builder, *recipe, tile->hp_epilogue, false);
            auto       attrs     = producer->attributes();
            attrs["mb"]          = ::pir::Int64Attribute::get(add->ir_context(), tile->mb);
            attrs["binary_type"] = ::pir::StrAttribute::get(add->ir_context(), "add");
            const auto flags     = (tile->hp_epilogue ? SpineEpilogue::kHpAddBias | SpineEpilogue::kHpRequant
                                                      : SpineEpilogue::kAddBias | SpineEpilogue::kRequant) |
                               SpineEpilogue::kRelu;
            attrs["epilogue"] = ::pir::Int64Attribute::get(add->ir_context(), flags);
            ::pir::Value fused_residual = residual;
            ::pir::Type  fused_type     = add->result(0).type();
            if (restore_reshape != nullptr) {
                fused_residual =
                    builder.Build<::paddle::dialect::ReshapeOp>(residual, ::pir::ValueDims(mm_result)).result(0);
                fused_type = mm_result.type();
            }
            std::vector<::pir::Value> operands{ producer->operand_source(0),
                                                recipe->packed_weight,
                                                prepared.bias,
                                                minimum,
                                                maximum,
                                                producer->operand_source(5),
                                                prepared.scale,
                                                prepared.correction,
                                                prepared.output_zero,
                                                fused_residual,
                                                fused_rhs_scale,
                                                add->operand_source(rhs_scale + 1),
                                                fused_out_scale,
                                                add->operand_source(7) };
            ::pir::Value fused_result;
            if (is_conv) {
                fused_result = builder.Build<Conv2dIm2colMmt4dWithBinaryOp>(operands, attrs, fused_type).result(0);
            } else {
                fused_result =
                    builder.Build<MatmulMmt4dConstantWithBinaryOp>(operands, attrs, fused_type).result(0);
            }
            if (restore_reshape != nullptr) {
                auto restored =
                    builder.Build<::paddle::dialect::ReshapeOp>(fused_result, ::pir::ValueDims(add->result(0)));
                if (const auto roles = ::paddle::dialect::GetReshapeResultRoles(restore_reshape)) {
                    ::paddle::dialect::SetReshapeResultRoles(restored.operation(), *roles);
                }
                fused_result = restored.result(0);
            }
            ::pir::ReplaceValueAndOutputs(add->result(0), fused_result, &outputs);
            add->Erase();
            if (restore_reshape != nullptr) {
                restore_reshape->Erase();
            }
            producer->Erase();
            return true;
        }

        // A real-valued Add has no quantization tail. A DEQUANT producer
        // already owns its checked tile, scales, bias and zero-point correction.
        auto attrs = producer->attributes();
        attrs["binary_type"] = ::pir::StrAttribute::get(add->ir_context(), "add");
        auto operands = producer->operands_source();
        ::pir::Builder builder(add->ir_context(), &block);
        builder.set_insertion_point(add);
        if (dequant) {
            const auto flags = ::pir::IntAttr(producer, "epilogue");
            const auto mb = ::pir::IntAttr(producer, "mb");
            using backends::SpeKernelDType;
            const auto out = dtype.isa<::pir::Float16Type>() ? SpeKernelDType::kFloat16 : SpeKernelDType::kFloat32;
            if (!(flags & (SpineEpilogue::kDequant | SpineEpilogue::kHpDequant)) ||
                !backends::SupportsSpeMmt4dAdd(caps_.KernelTarget(), static_cast<int>(SpeKernelDType::kInt8),
                                               static_cast<int>(out), mb, old_nb, old_kb, old_perm_inner, flags)) {
                return false;
            }
        } else {
            const auto tile = hlir::framework::DecideMmt4dAddTile(caps_, dtype, input_channels, is_matmul,
                                                                  /*hp_scale_safe=*/false, disable_hp_);
            if (!tile || tile->nb != old_nb || tile->kb != old_kb || tile->perm_inner != old_perm_inner) {
                return false;
            }
            auto & bias = operands[2];
            if (tile->hp_epilogue) {
                if (!bias) {
                    const int64_t oc = ::pir::ValueDims(result).back();
                    if (oc <= 0) {
                        return false;
                    }
                    bias = ::paddle::dialect::BuildAssignValue(builder, 0.0, { oc },
                                                               ::pir::Float16Type::get(add->ir_context()));
                } else if (!::pir::ValueDtype(bias).isa<::pir::Float16Type>()) {
                    bias = builder.Build<CastOp>(bias, ::phi::DataType::FLOAT16).result(0);
                }
            } else if (bias && !::pir::ValueDtype(bias).isa<::pir::Float32Type>()) {
                bias = builder.Build<CastOp>(bias, ::phi::DataType::FLOAT32).result(0);
            }
            attrs["mb"] = ::pir::Int64Attribute::get(add->ir_context(), tile->mb);
            const auto flags =
                (tile->hp_epilogue ? SpineEpilogue::kHpAddBias : SpineEpilogue::kAddBias) | SpineEpilogue::kRelu;
            attrs["epilogue"] = ::pir::Int64Attribute::get(add->ir_context(), flags);
        }
        ::pir::Value fused_residual = residual;
        ::pir::Type  fused_type     = add->result(0).type();
        if (restore_reshape != nullptr) {
            fused_residual =
                builder.Build<::paddle::dialect::ReshapeOp>(residual, ::pir::ValueDims(mm_result)).result(0);
            fused_type = mm_result.type();
        }
        operands.resize(Conv2dIm2colMmt4dWithBinaryOp::kOperandCount);
        operands[Conv2dIm2colMmt4dWithBinaryOp::kResidual] = fused_residual;
        ::pir::Value fused_result;
        if (is_conv) {
            fused_result = builder.Build<Conv2dIm2colMmt4dWithBinaryOp>(operands, attrs, fused_type).result(0);
        } else {
            fused_result = builder.Build<MatmulMmt4dConstantWithBinaryOp>(operands, attrs, fused_type).result(0);
        }
        if (restore_reshape != nullptr) {
            auto restored =
                builder.Build<::paddle::dialect::ReshapeOp>(fused_result, ::pir::ValueDims(add->result(0)));
            if (const auto roles = ::paddle::dialect::GetReshapeResultRoles(restore_reshape)) {
                ::paddle::dialect::SetReshapeResultRoles(restored.operation(), *roles);
            }
            fused_result = restored.result(0);
        }
        ::pir::ReplaceValueAndOutputs(add->result(0), fused_result, &outputs);
        add->Erase();
        if (restore_reshape != nullptr) {
            restore_reshape->Erase();
        }
        producer->Erase();
        return true;
    }

    hlir::framework::TargetCapabilities caps_;
    bool                                disable_hp_;
};
}  // namespace

std::unique_ptr<::pir::Pass> CreateConvAddFusionPass(const common::Target & target, bool disable_hp) {
    return std::make_unique<ConvAddFusionPass>(target, disable_hp);
}
}  // namespace cinn::dialect::ir
