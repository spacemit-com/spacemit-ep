// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Ported from upstream paddle/fluid/pir/transforms/general/identity_op_clean_pass.cc.

#include "paddle/fluid_meta/pir/transforms/general/identity_op_clean_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/operation.h"

namespace pir {

namespace {

void FoldToInput(::pir::Operation * op, ::pir::Value input, std::vector<::pir::Value> * outputs) {
    ReplaceValueAndOutputs(op->result(0), input, outputs);
    op->Erase();
}

std::optional<int64_t> PoolInteger(Attribute attr) {
    if (auto value = attr.dyn_cast<Int64Attribute>()) {
        return value.data();
    }
    if (auto value = attr.dyn_cast<Int32Attribute>()) {
        return value.data();
    }
    if (auto value = attr.dyn_cast<BoolAttribute>()) {
        return value.data() ? 1 : 0;
    }
    return {};
}

bool IsIdentityPool(Operation * op) {
    if ((op->name() != "pd_op.pool2d_avg" && op->name() != "pd_op.pool2d_max") || op->num_operands() != 6 ||
        op->num_results() != 1 || !op->operand_source(0) || op->operand_source(1)) {
        return false;
    }
    const auto input  = AsTensorType(op->operand_source(0));
    const auto output = AsTensorType(op->result(0));
    // Exact tensor metadata preserves rank, layout and symbolic dimensions.
    if (!input || input.dims().size() != 4 || input != output) {
        return false;
    }
    const auto format = op->attribute("data_format").dyn_cast<StrAttribute>();
    if (!format || (format.AsString() != "NHWC" && format.AsString() != "NCHW") || !op->attribute("kernel_size")) {
        return false;
    }

    // A one-point window with unit stride and no padding is identity for both
    // reductions. Shape equality alone is insufficient (e.g. padded 3x3).
    for (const auto & [key, attr] : op->attributes()) {
        if (key == "sym_shape_str" || key.rfind("spine.", 0) == 0 || key == "data_format") {
            continue;
        }
        if (key == "kernel_shape" || key == "kernel_size" || key == "strides" || key == "pads" || key == "paddings" ||
            key == "dilations") {
            const auto array = attr.dyn_cast<ArrayAttribute>();
            const bool pad   = key == "pads" || key == "paddings";
            if (!array || (array.size() != 2 && !(pad && array.size() == 4))) {
                return false;
            }
            for (const auto element : array.AsVector()) {
                if (!element.isa<Int64Attribute>() && !element.isa<Int32Attribute>()) {
                    return false;
                }
                const auto value = PoolInteger(element);
                if (!value || (key == "dilations" ? *value <= 0 : *value != (pad ? 0 : 1))) {
                    return false;
                }
            }
            continue;
        }
        if (key == "ceil_mode" || key == "count_include_pad" || key == "exclusive" || key == "adaptive" ||
            key == "storage_order") {
            const auto value = PoolInteger(attr);
            if (!value || (*value != 0 && *value != 1) || (key == "adaptive" && *value != 0) ||
                (key == "storage_order" && op->name() != "pd_op.pool2d_max")) {
                return false;
            }
            continue;
        }
        const auto text = attr.dyn_cast<StrAttribute>();
        if (!text) {
            return false;
        }
        const auto value = text.AsString();
        if (key == "auto_pad" || key == "padding_algorithm") {
            // All admitted automatic modes also have zero pad for this window,
            // including symbolic spatial extents.
            if (value != "NOTSET" && value != "EXPLICIT" && value != "VALID" && value != "SAME" &&
                value != "SAME_UPPER" && value != "SAME_LOWER") {
                return false;
            }
        } else if (key == "precision") {
            if (value != "float" && value != "int8") {
                return false;
            }
        } else if (key == "quantize_type_0" || key == "quantize_type_out") {
            if (value != "pertensor") {
                return false;
            }
        } else {
            return false;  // Do not discard an unknown semantic attribute.
        }
    }
    return true;
}

bool FoldIdentityPool(Operation * op, std::vector<Value> * outputs, const TensorDataContext * constants) {
    if (!IsIdentityPool(op)) {
        return false;
    }
    size_t encoded = 0;
    for (uint32_t slot = 2; slot < op->num_operands(); ++slot) {
        encoded += bool(op->operand_source(slot));
    }
    const auto precision = op->attribute("precision").dyn_cast<StrAttribute>();
    if (encoded == 0) {
        if ((precision && precision.AsString() != "float") || op->attribute("quantize_type_0") ||
            op->attribute("quantize_type_out")) {
            return false;
        }
        FoldToInput(op, op->operand_source(0), outputs);
        return true;
    }
    if (encoded != 4 || !constants || !precision || precision.AsString() != "int8" ||
        !ValueDtype(op->operand_source(0)).isa<Int8Type>()) {
        return false;
    }
    std::vector<float> scales;
    float              input_zero = 0;
    for (uint32_t slot : { 2u, 4u }) {
        const auto scale = op->operand_source(slot), zero = op->operand_source(slot + 1);
        const auto shape = ValueDims(scale);
        if (!constants->IsInitializer(scale) || !constants->IsInitializer(zero) ||
            !ValueDtype(scale).isa<Float32Type>() || !ValueDtype(zero).isa<Int8Type>() || shape != ValueDims(zero) ||
            !(shape.empty() || shape == std::vector<int64_t>{ 1 })) {
            return false;
        }
        const auto values = constants->Read(scale), zeros = constants->Read(zero);
        if (values.size() != 1 || zeros.size() != 1 || !std::isfinite(values[0]) || values[0] <= 0) {
            return false;
        }
        scales.push_back(static_cast<float>(values[0]));
        if (slot == 2) {
            input_zero = static_cast<float>(zeros[0]);
        }
    }
    const float ratio = scales[0] / scales[1];
    if (!std::isfinite(ratio) || ratio <= 0 || !std::isfinite(input_zero * ratio)) {
        return false;
    }
    // The reduction disappears, but both encodings remain observable. Reuse
    // the same five-slot representation as the general DQ -> Q rewrite.
    auto * requantize = CreateOpBefore(op, *op->GetParent(), "pd_op.requantize_linear",
                                       { op->operand_source(0), op->operand_source(2), op->operand_source(3),
                                         op->operand_source(4), op->operand_source(5) },
                                       {}, op->result(0).type());
    FoldToInput(op, requantize->result(0), outputs);
    return true;
}

bool TryRewrite(::pir::Operation *          op,
                std::vector<::pir::Value> * outputs,
                const TensorDataContext *   constants,
                bool                        preserve_direct_port_copy) {
    const std::string & name = op->name();

    if (name == "pd_op.pool2d_avg" || name == "pd_op.pool2d_max") {
        return FoldIdentityPool(op, outputs, constants);
    }

    // Assign is the canonical imported Identity. Preserve graph-output aliases
    // here; the later external-port materialization owns any required copy.
    if (name == "pd_op.assign" && op->num_operands() == 1 && op->num_results() == 1) {
        FoldToInput(op, op->operand_source(0), outputs);
        return true;
    }

    // cast that does not change dtype -> input
    if (name == "pd_op.cast") {
        if (ValueDtype(op->operand_source(0)) == ValueDtype(op->result(0))) {
            FoldToInput(op, op->operand_source(0), outputs);
            return true;
        }
        return false;
    }

    // concat of a single tensor -> that tensor
    if (name == "pd_op.concat" && op->num_operands() == 1) {
        const Value src = op->operand_source(0);
        if (preserve_direct_port_copy && (!src.defining_op() || static_tensor::Exported(src, outputs))) {
            return false;
        }
        FoldToInput(op, src, outputs);
        return true;
    }

    // 1-output split whose sole output matches the input tensor type -> input
    if (name == "pd_op.split" && op->num_operands() >= 1 && op->num_results() == 1 && op->operand_source(0)) {
        if (preserve_direct_port_copy && static_tensor::Exported(op->result(0), outputs)) {
            return false;
        }
        const auto in_type  = AsTensorType(op->operand_source(0));
        const auto out_type = AsTensorType(op->result(0));
        if (!in_type || in_type != out_type) {
            return false;
        }
        for (const auto & [key, attr] : op->attributes()) {
            if (key == "sym_shape_str" || key == "source_name" || key == "source_domain" || key == "source_opset" ||
                key.rfind("spine.", 0) == 0 || key == "axis" || key == "split" || key == "sections" || key == "num" ||
                key == "num_outputs" || key == "num_or_sections") {
                continue;
            }
            return false;
        }
        const auto dims      = ValueDims(op->operand_source(0));
        const auto rank      = static_cast<int64_t>(dims.size());
        const auto axis_attr = op->attribute("axis");
        const auto axis_opt  = axis_attr ? ReadIntegerAttr(axis_attr) : std::optional<int64_t>{ 0 };
        if (!axis_opt || rank <= 0 || *axis_opt < -rank || *axis_opt >= rank) {
            return false;
        }
        const int64_t axis   = *axis_opt < 0 ? *axis_opt + rank : *axis_opt;
        const int64_t extent = dims[static_cast<size_t>(axis)];
        for (const char * key : { "split", "sections" }) {
            if (const auto attr = op->attribute(key)) {
                const auto secs = ReadIntegerArrayAttr(attr);
                if (!secs || secs->size() != 1 || (extent >= 0 && (*secs)[0] != extent) ||
                    (extent < 0 && (*secs)[0] >= 0)) {
                    return false;
                }
            }
        }
        for (const char * key : { "num", "num_outputs", "num_or_sections" }) {
            if (const auto attr = op->attribute(key)) {
                const auto count = ReadIntegerAttr(attr);
                if (!count || *count != 1) {
                    return false;
                }
            }
        }
        if (op->num_operands() > 1 && op->operand_source(1)) {
            static_tensor::Dims secs;
            if (!static_tensor::Integers(op->operand_source(1), constants, &secs) || secs.size() != 1 || extent < 0 ||
                secs[0] != extent) {
                return false;
            }
        }
        FoldToInput(op, op->operand_source(0), outputs);
        return true;
    }

    return false;
}

}  // namespace

IdentityOpCleanPass::IdentityOpCleanPass(bool preserve_direct_port_copy) :
    ::pir::Pass("identity_op_clean_pass", 2),
    preserve_direct_port_copy_(preserve_direct_port_copy) {}

void IdentityOpCleanPass::Run(::pir::Operation * op) {
    auto           module_op = op->dyn_cast<::pir::ModuleOp>();
    ::pir::Block & block     = module_op.block();
    auto *         outputs   = ::pir::GraphOutputs(*this);
    const auto *   constants = ::pir::GraphTensors(*this);

    std::vector<::pir::Operation *> ops;
    for (auto & o : block) {
        ops.push_back(&o);
    }
    for (auto * o : ops) {
        if (o == nullptr || o->GetParent() == nullptr) {
            continue;
        }
        TryRewrite(o, outputs, constants, preserve_direct_port_copy_);
    }
}

std::unique_ptr<::pir::Pass> CreateIdentityOpCleanPass(bool preserve_direct_port_copy) {
    return std::make_unique<IdentityOpCleanPass>(preserve_direct_port_copy);
}

}  // namespace pir

REGISTER_IR_PASS(identity_op_clean_pass, pir::IdentityOpCleanPass);
