// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/tile_op_strategy.h"

#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/pointwise_ops.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"
#include "paddle/cinn/lang/placeholder.h"
#include "paddle/common/ddim.h"
#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::hlir::spe {

const LoweringOperand & RequireTensorOperand(const OpTileInvocation & invocation, uint32_t slot) {
    PADDLE_ENFORCE_LT(slot, invocation.operands.size(),
                      ::common::errors::InvalidArgument("invocation operand slot is out of range"));
    const auto & operand = invocation.operands[slot];
    PADDLE_ENFORCE_EQ(operand.operand_index, slot,
                      ::common::errors::InvalidArgument("invocation operand slots are not aligned"));
    PADDLE_ENFORCE_EQ(operand.kind == OperandSlotKind::kTensor && operand.tensor.has_value(), true,
                      ::common::errors::InvalidArgument("invocation operand slot does not bind a tensor"));
    return operand;
}

const TileOutput & RequireOutput(const OpTileInvocation & invocation, uint32_t result) {
    PADDLE_ENFORCE_LT(result, invocation.outputs.size(),
                      ::common::errors::InvalidArgument("invocation result slot is out of range"));
    return invocation.outputs[result];
}

const framework::OperandAccess & RequireOperandAccess(const LoweringOperand & operand, uint32_t access_id) {
    const framework::OperandAccess * found = nullptr;
    for (const auto & access : operand.accesses) {
        if (access.access_id != access_id) {
            continue;
        }
        PADDLE_ENFORCE_EQ(found == nullptr, true, ::common::errors::InvalidArgument("operand access ID is ambiguous"));
        PADDLE_ENFORCE_EQ(access.operand_index, operand.operand_index,
                          ::common::errors::InvalidArgument("operand access belongs to another PIR slot"));
        found = &access;
    }
    PADDLE_ENFORCE_NOT_NULL(found, ::common::errors::InvalidArgument("operand access ID is missing"));
    return *found;
}

namespace {

void VerifyStorageIdentity(const TileStorageView & storage, const ::pir::Value & value) {
    PADDLE_ENFORCE_EQ(storage.tensor.defined(), true,
                      ::common::errors::InvalidArgument("invocation binds an undefined tensor"));
    const auto type = value.type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(type), true,
                      ::common::errors::InvalidArgument("invocation tensor slot requires a dense PIR value"));
    const auto rank = static_cast<std::size_t>(type.dims().size());
    PADDLE_ENFORCE_EQ(storage.origin.size() == rank && storage.strides_elements.size() == rank &&
                          storage.capacity_shape.size() == rank && storage.logical_domain.axes.size() == rank &&
                          storage.available_region.axes.size() == rank,
                      true, ::common::errors::InvalidArgument("invocation storage rank does not match its PIR slot"));
    // Validate owns the explicit scalar/CINN backing compatibility boundary.
    // Its symbolic coverage predicate is proved later by invocation binding.
    (void) storage.Validate();
    PADDLE_ENFORCE_EQ(storage.tensor->type() == framework::pir::CompatibleInfo::ConvertIRType(type.dtype()), true,
                      ::common::errors::InvalidArgument("invocation tensor dtype does not match its PIR slot"));
}

}  // namespace

void VerifyOpTileInvocation(const OpTileInvocation & invocation) {
    const auto * op = invocation.op;
    PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("invocation requires a source operation"));
    PADDLE_ENFORCE_EQ(invocation.operands.size(), op->num_operands(),
                      ::common::errors::InvalidArgument("invocation must preserve every original operand slot"));
    PADDLE_ENFORCE_EQ(invocation.outputs.size(), op->num_results(),
                      ::common::errors::InvalidArgument("invocation must preserve every original result slot"));
    PADDLE_ENFORCE_EQ(!invocation.legacy_access || !invocation.legacy_reason.empty(), true,
                      ::common::errors::InvalidArgument("legacy access requires an explicit reason"));
    std::vector<bool> runtime(op->num_operands(), false);
    for (auto slot : framework::pir::CompatibleInfo::RuntimeOperandIndices(*op)) {
        runtime[slot] = true;
    }
    std::unordered_set<uint32_t> access_ids;
    for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
        const auto & operand  = invocation.operands[slot];
        const auto   value    = op->operand_source(slot);
        const auto   expected = !value        ? OperandSlotKind::kAbsent :
                                runtime[slot] ? OperandSlotKind::kTensor :
                                                OperandSlotKind::kAttribute;
        PADDLE_ENFORCE_EQ(
            operand.operand_index == slot && operand.kind == expected, true,
            ::common::errors::InvalidArgument("invocation operand slot has an incorrect identity or kind"));
        PADDLE_ENFORCE_EQ(operand.tensor.has_value(), runtime[slot],
                          ::common::errors::InvalidArgument("invocation tensor binding disagrees with operand kind"));
        if (!runtime[slot]) {
            PADDLE_ENFORCE_EQ(
                operand.accesses.empty(), true,
                ::common::errors::InvalidArgument("attribute or absent slot cannot have tensor accesses"));
            continue;
        }
        VerifyStorageIdentity(*operand.tensor, value);
        PADDLE_ENFORCE_EQ(
            !invocation.legacy_access || operand.accesses.empty(), true,
            ::common::errors::InvalidArgument("legacy access cannot silently carry a synthetic descriptor"));
        for (const auto & access : operand.accesses) {
            PADDLE_ENFORCE_EQ(access.operand_index, slot,
                              ::common::errors::InvalidArgument("access belongs to a different operand slot"));
            PADDLE_ENFORCE_EQ(access_ids.insert(access.access_id).second, true,
                              ::common::errors::InvalidArgument("access ID must identify one use within an operation"));
            PADDLE_ENFORCE_LT(access.output_index, invocation.outputs.size(),
                              ::common::errors::InvalidArgument("access refers to a missing result slot"));
            PADDLE_ENFORCE_EQ(access.input_axes.size(), operand.tensor->logical_domain.axes.size(),
                              ::common::errors::InvalidArgument("access rank does not match its input slot"));
            for (const auto & axis : access.input_axes) {
                if (axis.kind != framework::AxisAccessKind::kMapped) {
                    continue;
                }
                PADDLE_ENFORCE_EQ(axis.output_axis >= 0 &&
                                      static_cast<std::size_t>(axis.output_axis) <
                                          invocation.outputs[access.output_index].iteration_region.axes.size() &&
                                      axis.scale > 0 && axis.tap_count > 0 && axis.tap_stride > 0,
                                  true, ::common::errors::InvalidArgument("invalid mapped operand access axis"));
            }
        }
    }
    for (uint32_t result = 0; result < op->num_results(); ++result) {
        const auto & output = invocation.outputs[result];
        VerifyStorageIdentity(output.storage, op->result(result));
        const auto rank = output.storage.logical_domain.axes.size();
        PADDLE_ENFORCE_EQ(output.iteration_region.axes.size() == rank && output.defined_region.axes.size() == rank &&
                              (!output.owned_region || output.owned_region->axes.size() == rank),
                          true,
                          ::common::errors::InvalidArgument("invocation output region rank does not match its result"));
    }
}

OpTileInvocation MakeOpTileInvocation(const ::pir::Operation *                        op,
                                      const std::vector<std::optional<std::size_t>> & operand_argument_indices,
                                      const std::vector<TileStorageView> &            argument_views,
                                      const std::vector<TileOutput> &                 outputs,
                                      const framework::OpTileAccess &                 accesses) {
    PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("invocation requires a source operation"));
    PADDLE_ENFORCE_EQ(operand_argument_indices.size(), op->num_operands(),
                      ::common::errors::InvalidArgument("argument mapping must preserve every original operand slot"));
    OpTileInvocation invocation;
    invocation.op            = op;
    invocation.outputs       = outputs;
    invocation.legacy_access = accesses.legacy;
    invocation.legacy_reason = accesses.legacy_reason;
    std::vector<bool> bound(argument_views.size(), false);
    for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
        LoweringOperand operand;
        operand.operand_index = slot;
        if (operand_argument_indices[slot]) {
            const auto argument = *operand_argument_indices[slot];
            PADDLE_ENFORCE_LT(
                argument, argument_views.size(),
                ::common::errors::InvalidArgument("operand argument index is outside the runtime input segment"));
            PADDLE_ENFORCE_EQ(
                bound[argument], false,
                ::common::errors::InvalidArgument("distinct PIR uses must retain distinct argument entries"));
            bound[argument] = true;
            operand.kind    = OperandSlotKind::kTensor;
            operand.tensor  = argument_views[argument];
        } else {
            operand.kind = op->operand_source(slot) ? OperandSlotKind::kAttribute : OperandSlotKind::kAbsent;
        }
        invocation.operands.push_back(std::move(operand));
    }
    for (bool used : bound) {
        PADDLE_ENFORCE_EQ(used, true,
                          ::common::errors::InvalidArgument("runtime argument has no original operand slot"));
    }
    for (const auto & access : accesses.tensor_reads) {
        PADDLE_ENFORCE_LT(access.operand_index, invocation.operands.size(),
                          ::common::errors::InvalidArgument("access operand slot is out of range"));
        invocation.operands[access.operand_index].accesses.push_back(access);
    }
    VerifyOpTileInvocation(invocation);
    return invocation;
}

// --- shared lowering helpers ------------------------------------------------

std::string SpeDtypeName(common::Type type) {
    if (type.is_bool()) {
        return "bool";
    }
    if (type.is_float(32)) {
        return "float";
    }
    if (type.is_float(64)) {
        return "double";
    }
    if (type.is_float16()) {
        return "_spe_fp16_";
    }
    if (type.is_bfloat16()) {
        return "bfloat16_t";
    }
    if (type.is_uint(8)) {
        return "uint8_t";
    }
    if (type.is_int(8)) {
        return "int8_t";
    }
    if (type.is_int(16)) {
        return "int16_t";
    }
    if (type.is_uint(16)) {
        return "uint16_t";
    }
    if (type.is_int(32)) {
        return "int32_t";
    }
    if (type.is_uint(32)) {
        return "uint32_t";
    }
    if (type.is_int(64)) {
        return "int64_t";
    }
    if (type.is_uint(64)) {
        return "uint64_t";
    }
    PADDLE_THROW(::common::errors::InvalidArgument("unsupported spe kernel dtype"));
}

ir::Expr CeilDivExpr(ir::Expr a, int64_t b) {
    PADDLE_ENFORCE_GT(b, 0, ::common::errors::InvalidArgument("block size must be positive"));
    return ir::Div::Make(ir::Add::Make(a, ir::Expr(b - 1)), ir::Expr(b));
}

ir::Tensor MakeTempTensor(const std::string & name, const std::vector<ir::Expr> & shape, common::Type type) {
    return lang::CreatePlaceHolder(shape, type, name);
}

std::string TempName(const std::string & base, const ::pir::Operation * op) {
    return base + "_" + std::to_string(reinterpret_cast<uintptr_t>(op));
}

ir::Expr MakeSpeCall(std::string                       kernel,
                     std::vector<ir::Expr>             reads,
                     std::vector<ir::Expr>             writes,
                     std::map<std::string, ir::attr_t> attrs) {
    PADDLE_ENFORCE_EQ(!kernel.empty(), true,
                      ::common::errors::InvalidArgument("SPE call function name must not be empty"));
    const auto ns_it = attrs.find("spe.name_space");
    PADDLE_ENFORCE_NE(ns_it, attrs.end(),
                      ::common::errors::InvalidArgument("SPE call %s is missing spe.name_space", kernel));
    PADDLE_ENFORCE_EQ(std::holds_alternative<std::string>(ns_it->second), true,
                      ::common::errors::InvalidArgument("SPE call %s spe.name_space must be a string", kernel));
    PADDLE_ENFORCE_EQ(!std::get<std::string>(ns_it->second).empty(), true,
                      ::common::errors::InvalidArgument("SPE call %s has empty spe.name_space", kernel));
    for (std::size_t i = 0; i < reads.size(); ++i) {
        PADDLE_ENFORCE_EQ(reads[i].defined(), true,
                          ::common::errors::InvalidArgument("SPE call %s read argument %d is undefined", kernel, i));
    }
    for (std::size_t i = 0; i < writes.size(); ++i) {
        PADDLE_ENFORCE_EQ(writes[i].defined(), true,
                          ::common::errors::InvalidArgument("SPE call %s write argument %d is undefined", kernel, i));
    }
    for (const auto & [key, value] : attrs) {
        (void) key;
        PADDLE_ENFORCE_EQ(std::holds_alternative<int>(value) || std::holds_alternative<float>(value) ||
                              std::holds_alternative<bool>(value) || std::holds_alternative<std::string>(value),
                          true,
                          ::common::errors::InvalidArgument("SPE call %s has unsupported attribute form", kernel));
    }

    attrs["spe.kernel"]    = std::string(kernel);
    attrs["spe.func_name"] = std::string(kernel);
    return ir::Call::Make(common::Void(), kernel, std::move(reads), std::move(writes), ir::CallType::CINN,
                          ir::FunctionRef(), 0, attrs);
}

ir::Expr MakeSpeArray(std::vector<ir::Expr> elements, std::string element_type) {
    PADDLE_ENFORCE_EQ(element_type, std::string("int64_t"),
                      ::common::errors::InvalidArgument("unsupported SPE array element type %s", element_type));
    for (std::size_t i = 0; i < elements.size(); ++i) {
        PADDLE_ENFORCE_EQ(elements[i].defined(), true,
                          ::common::errors::InvalidArgument("SPE array element %d is undefined", i));
    }
    return ir::Call::Make(common::Type().with_type(common::Type::type_t::Int), "spe_array", std::move(elements),
                          {
    },
                          ir::CallType::CINN, ir::FunctionRef(), 0,
                          { { "spe.array_element_type", std::move(element_type) } });
}

ir::Expr MakeSpeArrayPointer(std::vector<ir::Expr> elements, std::string element_type) {
    PADDLE_ENFORCE_EQ(element_type, std::string("int64_t"),
                      ::common::errors::InvalidArgument("unsupported SPE array element type %s", element_type));
    for (std::size_t i = 0; i < elements.size(); ++i) {
        PADDLE_ENFORCE_EQ(elements[i].defined(), true,
                          ::common::errors::InvalidArgument("SPE array element %d is undefined", i));
    }
    return ir::Call::Make(common::Type().with_type(common::Type::type_t::Int), "spe_array", std::move(elements),
                          {
    },
                          ir::CallType::CINN, ir::FunctionRef(), 0,
                          { { "spe.array_element_type", std::move(element_type) }, { "spe.array_decay", true } });
}

ir::Expr MakeSpePackedView(ir::Expr ptr, ir::Expr byte_offset, std::string view_type) {
    PADDLE_ENFORCE_EQ(ptr.defined(), true,
                      ::common::errors::InvalidArgument("SPE packed view pointer is undefined"));
    PADDLE_ENFORCE_EQ(byte_offset.defined(), true,
                      ::common::errors::InvalidArgument("SPE packed view byte offset is undefined"));
    PADDLE_ENFORCE_EQ(!view_type.empty(), true,
                      ::common::errors::InvalidArgument("SPE packed view type must not be empty"));
    return ir::Call::Make(common::Void(), "spe_packed_view", { std::move(ptr), std::move(byte_offset) }, {},
                          ir::CallType::CINN, ir::FunctionRef(), 0, { { "spe.view_type", std::move(view_type) } });
}

std::string SpePackInViewType(int64_t elem_bytes) {
    return "mlir::speir::ConstPackedPtr<std::array<std::byte, " + std::to_string(elem_bytes) +
           ">, mlir::speir::Tile2D<1, 1>>";
}

std::string SpePackOutViewType(int64_t elem_bytes, int64_t mb, int64_t kb, bool perm_inner, bool perm_outer) {
    return "mlir::speir::PackedPtr<std::array<std::byte, " + std::to_string(elem_bytes) + ">, mlir::speir::" +
           std::string(perm_inner ? "Tile2D_T" : "Tile2D") + "<" + std::to_string(mb) + ", " + std::to_string(kb) +
           ">, mlir::speir::" + std::string(perm_outer ? "ColMajor" : "RowMajor") + ">";
}

std::string SpePanelViewType(const std::string & dtype,int64_t rows,int64_t cols,bool transposed) {
    return "mlir::speir::PackedPtr<"+dtype+", mlir::speir::"+(transposed?"Tile2D_T<":"Tile2D<")+
      std::to_string(rows)+", "+std::to_string(cols)+">>";
}

std::string SpeMmt4dLhsViewType(const std::string & dtype, int64_t mb, int64_t kb) {
    return "mlir::speir::ConstPackedPtr<" + dtype + ", mlir::speir::Tile2D<" + std::to_string(mb) + ", " +
           std::to_string(kb) + ">>";
}

std::string SpeMmt4dRhsViewType(const std::string & dtype, int64_t nb, int64_t kb, bool perm_inner) {
    return "mlir::speir::ConstPackedPtr<" + dtype + ", mlir::speir::" +
           std::string(perm_inner ? "Tile2D_T" : "Tile2D") + "<" + std::to_string(nb) + ", " + std::to_string(kb) +
           ">>";
}

std::string SpeMmt4dOutViewType(const std::string & dtype) {
    return "mlir::speir::PackedPtr<" + dtype + ", mlir::speir::Tile2D<1, 1>>";
}

std::string SpeMmt4dResidualViewType(const std::string & dtype) {
    return "mlir::speir::ConstPackedPtr<" + dtype + ", mlir::speir::Tile2D<1, 1>>";
}

ir::Expr MakeSpePadZero() {
    return ir::Call::Make(common::Void(), "spe_pad_zero", {}, {}, ir::CallType::CINN);
}

ir::Expr MakeSpePadNull() {
    return ir::Call::Make(common::Void(), "spe_pad_null", {}, {}, ir::CallType::CINN);
}

ir::Expr MakeSpeFillValue(double value, const std::string & dtype) {
    PADDLE_ENFORCE_EQ(!dtype.empty(), true, ::common::errors::InvalidArgument("fill value dtype must not be empty"));
    return ir::Call::Make(common::Void(), "spe_fill_value",
                          {
    },
                          {}, ir::CallType::CINN, ir::FunctionRef(), 0,
                          { { "spe.fill_value", static_cast<float>(value) }, { "spe.dtype", dtype } });
}

// --- v2 window row table (design: pool2d-dwconv-row-table-abi §7) -------------

ir::Expr MakeSpeRowPointer(const ir::Expr & condition, const ir::Expr & pointer) {
    PADDLE_ENFORCE_EQ(condition.defined(), true,
                      ::common::errors::InvalidArgument("row pointer condition is undefined"));
    PADDLE_ENFORCE_EQ(pointer.defined(), true, ::common::errors::InvalidArgument("row pointer is undefined"));
    // The condition and pointer ride as read args of a dedicated node the
    // codegen renders as the short-circuit `cond ? ptr : nullptr` — never as a
    // pre-formed address the kernel must promise not to read.
    return ir::Call::Make(common::Type().with_type(common::Type::type_t::Int), "spe_row_ptr", { condition, pointer },
                          {}, ir::CallType::CINN, ir::FunctionRef(), 0);
}

ir::Expr MakeSpeInputRows(const std::string & dtype, std::vector<ir::Expr> elements) {
    PADDLE_ENFORCE_EQ(!dtype.empty(), true,
                      ::common::errors::InvalidArgument("input row table dtype must not be empty"));
    for (std::size_t i = 0; i < elements.size(); ++i) {
        PADDLE_ENFORCE_EQ(elements[i].defined(), true,
                          ::common::errors::InvalidArgument("input row table element %d is undefined", i));
    }
    // Same spe_array node as the int64_t tables, but the element type is the
    // row POINTER dtype: the codegen renders the array temporary followed by
    // `.data()` — the prvalue lives through the full-expression containing the
    // kernel call, so the decayed `const T* const*` is valid for exactly that
    // call (no shared slot).
    return ir::Call::Make(common::Type().with_type(common::Type::type_t::Int), "spe_array", std::move(elements),
                          {
    },
                          ir::CallType::CINN, ir::FunctionRef(), 0,
                          { { "spe.array_element_type", dtype }, { "spe.array_pointer", true } });
}

// clamp(x, lo, hi) with lo <= hi, as IR.
static ir::Expr ClampExpr(const ir::Expr & x, const ir::Expr & lo, const ir::Expr & hi) {
    return ir::Min::Make(hi, ir::Max::Make(lo, x));
}

WindowRowTable BuildWindowRowTable(const WindowGeometry &      geometry,
                                   const WindowRowTableFrame & frame,
                                   const ir::Expr &            start_h,
                                   const ir::Expr &            start_w,
                                   const ir::Expr &            readable_h,
                                   const ir::Expr &            readable_w,
                                   const ir::Expr &            output_h_count,
                                   const ir::Expr &            output_w_count,
                                   const std::string &         dtype) {
    // The table length is a COMPILE-TIME count (the generated std::array<const
    // T*, N> is statically sized), so the call's oh must be a constant. The
    // window lowering passes the solved h_tile macro step. The kernel sees
    // the live output row count, which can shrink at the tail.
    PADDLE_ENFORCE_EQ(output_h_count.is_constant(), true,
                      ::common::errors::InvalidArgument("window row table requires a compile-time output row count"));
    PADDLE_ENFORCE_EQ(frame.col_stride.defined(), true,
                      ::common::errors::InvalidArgument("direct row tables need the input's physical column stride"));
    const int64_t  oh_ct            = output_h_count.as_int64();
    const int64_t  required_rows_ct = WindowRequiredRows(geometry, oh_ct);
    // required_w depends on the runtime output width (a tail-clamped block).
    const ir::Expr required_rows    = ir::Expr(required_rows_ct);
    const ir::Expr required_w =
        ir::Add::Make(ir::Mul::Make(ir::Sub::Make(output_w_count, ir::Expr(int64_t(1))), ir::Expr(geometry.sw)),
                      ir::Expr((geometry.kw - 1) * geometry.dw + 1));

    // Semantic W validity of the logical window: the image-clipped range in
    // window coordinates. Both bounds clamp into [0, required_w); an empty
    // range (valid_w_end == valid_w_begin) means the whole window column space
    // is padding.
    const ir::Expr valid_w_begin =
        ClampExpr(ir::Sub::Make(ir::Expr(int64_t(0)), start_w), ir::Expr(int64_t(0)), required_w);
    const ir::Expr valid_w_end = ClampExpr(ir::Sub::Make(readable_w, start_w), valid_w_begin, required_w);

    // When the entire width is padding there is no first readable column.
    // Even a real image row must then short-circuit before pointer formation.
    const auto has_columns = ir::LT::Make(valid_w_begin, valid_w_end);
    std::vector<ir::Expr> rows;
    rows.reserve(static_cast<std::size_t>(required_rows_ct));
    for (int64_t i = 0; i < required_rows_ct; ++i) {
        const ir::Expr row_frame = ir::Add::Make(start_h, ir::Expr(i));
        const ir::Expr valid_row =
            ir::And::Make(ir::GE::Make(row_frame, ir::Expr(int64_t(0))), ir::LT::Make(row_frame, readable_h));
        // Direct (design §7.6): the buffer is the input itself, read in place.
        // Row i's physical row is start_h + i and the row's first valid column
        // is start_w + valid_w_begin, both in the input's valid-plane
        // coordinates and both scaled by the input's PHYSICAL strides;
        // col_base carries the plane origin's element offset (batch + channel
        // block + the gather view's clipped-low shift), folded so `staged`
        // stays the RAW tensor — pointer Adds are single-level by convention
        // (an Add(tensor, int) node is float-typed, adding to it again breaks
        // int promotion). The short-circuit ternary below never EVALUATES the
        // pointer of a padding row, so the (start_h + i) term may be negative
        // without forming an out-of-object address.
        const ir::Expr row_base = ir::Add::Make(
            ir::Add::Make(frame.col_base, ir::Mul::Make(ir::Add::Make(start_h, ir::Expr(i)), frame.row_stride)),
            ir::Mul::Make(ir::Add::Make(start_w, valid_w_begin), frame.col_stride));
        rows.push_back(MakeSpeRowPointer(ir::And::Make(valid_row, has_columns), ir::Add::Make(frame.staged, row_base)));
    }

    // iw_stride: the input's physical W stride (element step between adjacent
    // window columns of a row).
    return { MakeSpeInputRows(dtype, std::move(rows)), required_rows, valid_w_begin, valid_w_end, frame.col_stride };
}

ir::Expr MakeSpeEpilogue(std::string kind, std::string dtype, std::string local_name) {
    PADDLE_ENFORCE_EQ(!kind.empty(), true, ::common::errors::InvalidArgument("SPE epilogue kind must not be empty"));
    PADDLE_ENFORCE_EQ(!dtype.empty(), true, ::common::errors::InvalidArgument("SPE epilogue dtype must not be empty"));
    const std::string name = std::move(local_name);
    PADDLE_ENFORCE_EQ(!name.empty(), true,
                      ::common::errors::InvalidArgument("SPE epilogue local name must not be empty"));
    return ir::Call::Make(
        common::Type().with_type(common::Type::type_t::Void), "make_epilogue",
        {
    },
        {}, ir::CallType::CINN, ir::FunctionRef(), 0,
        { { "spe.epilogue_kind", std::move(kind) }, { "spe.dtype", std::move(dtype) }, { "spe.epilogue_name", name } });
}

ir::Expr MakeSpeEpilogueUpdate(const ir::Expr & previous, std::string field_path, ir::Expr value) {
    PADDLE_ENFORCE_EQ(previous.defined(), true,
                      ::common::errors::InvalidArgument("SPE epilogue update has undefined previous value"));
    PADDLE_ENFORCE_EQ(!field_path.empty(), true,
                      ::common::errors::InvalidArgument("SPE epilogue update field path must not be empty"));
    PADDLE_ENFORCE_EQ(value.defined(), true,
                      ::common::errors::InvalidArgument("SPE epilogue update value is undefined"));
    std::map<std::string, ir::attr_t> attrs{
        {"spe.epilogue_field", std::move(field_path)}
    };
    if (const auto * previous_call = previous.As<ir::Call>()) {
        const auto name_it = previous_call->attrs.find("spe.epilogue_name");
        if (name_it != previous_call->attrs.end() && std::holds_alternative<std::string>(name_it->second)) {
            attrs["spe.epilogue_name"] = std::get<std::string>(name_it->second);
        }
    }
    return ir::Call::Make(common::Type().with_type(common::Type::type_t::Void), "epilogue_update", { previous, value },
                          {}, ir::CallType::CINN, ir::FunctionRef(), 0, attrs);
}

ir::Expr MakeSpeUnaryConfig(const std::string & kind, const std::vector<ir::Expr> & operands, int64_t precision_mode) {
    PADDLE_ENFORCE_EQ(!kind.empty(), true,
                      ::common::errors::InvalidArgument("SPE unary config kind must not be empty"));
    for (std::size_t i = 0; i < operands.size(); ++i) {
        PADDLE_ENFORCE_EQ(operands[i].defined(), true,
                          ::common::errors::InvalidArgument("SPE unary config operand %d is undefined", i));
    }
    return ir::Call::Make(common::Void(), "spe_unary_config", operands,
                          {
    },
                          ir::CallType::CINN, ir::FunctionRef(), 0,
                          { { "spe.kind", kind }, { "spe.precision_mode", static_cast<int>(precision_mode) } });
}

// --- dispatch ---------------------------------------------------------------

bool HasNonOverlappingPositiveStrides(const std::vector<int64_t> & shape,
                                      const std::vector<int64_t> & strides_elements) {
    if (shape.empty() || shape.size() != strides_elements.size()) {
        return false;
    }
    // Every varying outer axis starts beyond the actual inner address span.
    // Numel alone would miss gaps between inner rows. Singleton axes do not
    // move an address, but all pitches must still be positive.
    int64_t span = 1;
    for (size_t axis = shape.size(); axis-- > 0;) {
        const int64_t size = shape[axis], stride = strides_elements[axis];
        if (size <= 0 || stride <= 0 || (size > 1 && stride < span) ||
            size - 1 > (std::numeric_limits<int64_t>::max() - span) / stride) {
            return false;
        }
        span += (size - 1) * stride;
    }
    return true;
}

bool SupportsStridedPointwiseOutput(const ::pir::Operation & op,
                                    const std::vector<int64_t> & shape,
                                    const std::vector<int64_t> & strides_elements) {
    const auto * pointwise = ::spacemit::core::FindPointwise(op.name());
    if ((!pointwise || !pointwise->tile_elementwise) && op.name() != "pd_op.cast") {
        return false;
    }
    if ((op.name() == "pd_op.quantize_linear" || op.name() == "pd_op.dequantize_linear") &&
        paddle::dialect::QuantizationType(&op) != "pertensor") {
        return false;
    }
    if (shape.empty() || shape.size() != strides_elements.size() || strides_elements.back() != 1) {
        return false;
    }
    return HasNonOverlappingPositiveStrides(shape, strides_elements);
}

bool SupportsStridedPermuteOutput(const ::pir::Operation & op,
                                  const std::vector<int64_t> & shape,
                                  const std::vector<int64_t> & strides_elements) {
    const auto permute = op.dyn_cast<paddle::dialect::PermuteSingleAxisOp>();
    if (!permute || shape.size() < 2 || shape.size() != strides_elements.size()) { return false; }
    const auto in_type  = op.operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
    const auto out_type = op.result(0).type().dyn_cast<::pir::DenseTensorType>();
    if (!in_type || !out_type) { return false; }
    const auto in_shape = ::common::vectorize<int64_t>(in_type.dims());
    const auto rank     = static_cast<int64_t>(shape.size());
    if (in_shape.size() != shape.size()) { return false; }
    auto from = permute.from(), to = permute.to();
    if (from < 0) { from += rank; }
    if (to < 0) { to += rank; }
    if (from < 0 || to < 0 || from >= rank || to >= rank || from == to) { return false; }
    const auto row_axis = std::max(from, to);
    if (PermuteMoveAdmissible(in_shape, from, to)) {
        // Direct 1-byte permute sets spe.permute_vector_only (avoiding IME2
        // unstrided fast paths), and staged permute transposes in compact TCM
        // before scattering by the output DDR row pitch. Both paths require a
        // contiguous output matrix row at max(from, to).
        if (shape[row_axis] > 1 && strides_elements[row_axis] != 1) { return false; }
    }
    return HasNonOverlappingPositiveStrides(shape, strides_elements);
}

namespace {

std::string_view OpNameView(const ::pir::Operation & op) {
    const auto info = op.info();
    if (!info) {
        return {};
    }
    const char * name = info.name();
    return name != nullptr ? std::string_view(name) : std::string_view{};
}

using StridedWholeOutputFn = bool (*)(const std::vector<int64_t> & shape,
                                      const std::vector<int64_t> & strides_elements);

bool SupportsStridedGridSampleOutput(const std::vector<int64_t> & shape,
                                     const std::vector<int64_t> & /*strides_elements*/) {
    return shape.size() == 4;
}

bool SupportsStridedPermuteExpandOutput(const std::vector<int64_t> & shape,
                                        const std::vector<int64_t> & strides_elements) {
    // PermuteExpandSingleAxisForward supports pitched pixels via per-column
    // fill_n and passes out.strides[2] to permute; only the innermost
    // channel axis must stay unit-stride (RVV WordFormAvailable guards its
    // own compact fast path).
    return shape.size() == 4 && strides_elements[3] == 1;
}

bool SupportsUnitInnerStrideOutput(const std::vector<int64_t> & /*shape*/,
                                   const std::vector<int64_t> & strides_elements) {
    return strides_elements.back() == 1;
}

bool SupportsStridedYoloDecodeOutput(const std::vector<int64_t> & shape,
                                     const std::vector<int64_t> & strides_elements) {
    return shape.back() == 1 || strides_elements.back() == 1;
}

std::unordered_map<std::string_view, StridedWholeOutputFn> BuildStridedWholeOutputRegistry() {
    std::unordered_map<std::string_view, StridedWholeOutputFn> registry;
    registry.reserve(8);
    const auto add = [&](const char * op_name, StridedWholeOutputFn check) {
        PADDLE_ENFORCE_EQ(op_name != nullptr && op_name[0] != '\0' && check != nullptr, true,
                          ::common::errors::InvalidArgument(
                              "strided whole-op output entry requires non-empty name and predicate"));
        const auto [it, inserted] = registry.emplace(op_name, check);
        PADDLE_ENFORCE_EQ(inserted, true,
                          ::common::errors::InvalidArgument("duplicate strided whole-op output entry for %s", op_name));
    };
    add("pd_op.grid_sample", &SupportsStridedGridSampleOutput);
    add("pd_op.permute_expand_single_axis", &SupportsStridedPermuteExpandOutput);
    add("pd_op.attention", &SupportsUnitInnerStrideOutput);
    add("pd_op.swin_attention", &SupportsUnitInnerStrideOutput);
    add("pd_op.rotary_embedding", &SupportsUnitInnerStrideOutput);
    add("pd_op.yolo_decode", &SupportsStridedYoloDecodeOutput);
    add("pd_op.patch_embed_mmt4d", &SupportsUnitInnerStrideOutput);
    return registry;
}

const std::unordered_map<std::string_view, StridedWholeOutputFn> & StridedWholeOutputRegistry() {
    static const auto kRegistry = BuildStridedWholeOutputRegistry();
    return kRegistry;
}

using SectionStorageFn = bool (*)(const ::pir::Operation &     op,
                                  uint32_t                     slot,
                                  bool                         output,
                                  const std::vector<int64_t> & shape,
                                  const std::vector<int64_t> & strides_elements);

struct SectionStorageEntry {
    SectionStorageFn check{ nullptr };
    bool             checks_output{ false };
};

bool HasContiguousSuffix(const std::vector<int64_t> & shape,
                         const std::vector<int64_t> & strides_elements,
                         int64_t                      axis) {
    if (axis < 0 || static_cast<size_t>(axis) >= shape.size() || shape.size() != strides_elements.size()) {
        return false;
    }
    // Singleton axes do not move an address. Prefix padding is unrestricted;
    // only the selected input's inclusive logical suffix must be contiguous.
    int64_t compact = 1;
    for (size_t i = shape.size(); i-- > static_cast<size_t>(axis);) {
        if (shape[i] <= 0 || (shape[i] > 1 && strides_elements[i] != compact) ||
            shape[i] > std::numeric_limits<int64_t>::max() / compact) {
            return false;
        }
        compact *= shape[i];
    }
    return true;
}

bool AcceptsLayerNormSectionStorage(const ::pir::Operation &     op,
                                    uint32_t                     slot,
                                    bool                         output,
                                    const std::vector<int64_t> & shape,
                                    const std::vector<int64_t> & strides_elements) {
    try {
        const auto feature       = op.operand_source(0).type().cast<::pir::DenseTensorType>();
        const auto feature_shape = ::common::vectorize(feature.dims());
        const auto axis          = paddle::dialect::LayerNormAxis(op.attributes(), feature_shape.size());
        if (output || slot == 0) {
            return (!output || slot == 0) &&
                   paddle::dialect::LayerNormSuffixStep(shape, strides_elements, axis).has_value();
        }
        if (slot == 1 || slot == 2) {
            const auto step = paddle::dialect::LayerNormSuffixStep(shape, strides_elements, 0);
            return paddle::dialect::LayerNormAffineMatches(feature_shape, axis, shape) && step && *step == 1;
        }
        return true;
    } catch (const std::invalid_argument &) {
        return false;
    }
}

bool AcceptsAttentionLikeSectionStorage(uint32_t                     slot,
                                        bool                         require_rank4,
                                        const std::vector<int64_t> & shape,
                                        const std::vector<int64_t> & strides_elements) {
    if (slot >= 3) {
        return true;
    }
    // Match AttentionForward's Packed<T> contract (attention_impl.cc):
    // Q/K/V require rank 4 (for swin/masked attention) or 3/4 (for
    // 3-input attention), contiguous inner axis, and positive row pitch
    // so strided QKV views do not silently drop to Reference<T>.
    const size_t rank = shape.size();
    if ((require_rank4 ? rank != 4 : (rank != 3 && rank != 4)) || strides_elements.size() != rank) {
        return false;
    }
    const size_t row_axis = rank == 3 ? 1 : 2;
    return strides_elements.back() == 1 && strides_elements[row_axis] > 0 &&
           HasNonOverlappingPositiveStrides(shape, strides_elements);
}

bool AcceptsAttentionSectionStorage(const ::pir::Operation &     op,
                                    uint32_t                     slot,
                                    bool                         /*output*/,
                                    const std::vector<int64_t> & shape,
                                    const std::vector<int64_t> & strides_elements) {
    return AcceptsAttentionLikeSectionStorage(slot, op.num_operands() > 3, shape, strides_elements);
}

bool AcceptsSwinAttentionSectionStorage(const ::pir::Operation &     /*op*/,
                                        uint32_t                     slot,
                                        bool                         /*output*/,
                                        const std::vector<int64_t> & shape,
                                        const std::vector<int64_t> & strides_elements) {
    return AcceptsAttentionLikeSectionStorage(slot, /*require_rank4=*/true, shape, strides_elements);
}

bool AcceptsRotaryEmbeddingSectionStorage(const ::pir::Operation &     /*op*/,
                                          uint32_t                     slot,
                                          bool                         /*output*/,
                                          const std::vector<int64_t> & shape,
                                          const std::vector<int64_t> & strides_elements) {
    if (slot >= 3) {
        return true;
    }
    // Match RotaryEmbedding's schema and packed fast path
    // (rotary_embedding_utils.h / rotary_embedding.cc): data (slot 0,
    // rank 3/4) and cos/sin caches (slots 1..2, rank 3 {B, S, D/2})
    // require a contiguous innermost axis and non-overlapping positive
    // strides.
    const size_t rank = shape.size();
    if (strides_elements.size() != rank) {
        return false;
    }
    if (slot == 0 && rank != 3 && rank != 4) {
        return false;
    }
    if (slot > 0 && rank != 3) {
        return false;
    }
    return strides_elements.back() == 1 && HasNonOverlappingPositiveStrides(shape, strides_elements);
}

bool AcceptsPermuteExpandSectionStorage(const ::pir::Operation &     /*op*/,
                                        uint32_t                     slot,
                                        bool                         /*output*/,
                                        const std::vector<int64_t> & shape,
                                        const std::vector<int64_t> & strides_elements) {
    if (slot != 0) {
        return true;
    }
    // PermuteExpandSingleAxisForward requires a 4D channel-last contiguous input.
    return shape.size() == 4 && strides_elements.size() == 4 && strides_elements[3] == 1 &&
           HasNonOverlappingPositiveStrides(shape, strides_elements);
}

bool AcceptsPermuteSingleAxisSectionStorage(const ::pir::Operation &     op,
                                            uint32_t                     slot,
                                            bool                         /*output*/,
                                            const std::vector<int64_t> & shape,
                                            const std::vector<int64_t> & strides_elements) {
    if (slot != 0) {
        return true;
    }
    const auto permute = op.dyn_cast<paddle::dialect::PermuteSingleAxisOp>();
    if (!permute) {
        return true;
    }
    if (shape.size() < 2 || shape.size() != strides_elements.size()) {
        return false;
    }
    const auto rank = static_cast<int64_t>(shape.size());
    auto       from = permute.from(), to = permute.to();
    if (from < 0) {
        from += rank;
    }
    if (to < 0) {
        to += rank;
    }
    if (from < 0 || to < 0 || from >= rank || to >= rank || from == to) {
        return false;
    }
    if (PermuteMoveAdmissible(shape, from, to)) {
        const auto input_n = std::max(from, to);
        if (shape[input_n] > 1 && strides_elements[input_n] != 1) {
            return false;
        }
    }
    return HasNonOverlappingPositiveStrides(shape, strides_elements);
}

bool AcceptsReductionSectionStorage(const ::pir::Operation &     op,
                                    uint32_t                     slot,
                                    bool                         /*output*/,
                                    const std::vector<int64_t> & shape,
                                    const std::vector<int64_t> & strides_elements) {
    if (slot != 0) {
        return true;
    }
    // Multi-axis reduction is one accumulation. A section with row gaps
    // must be materialized by bufferization before its axes can flatten.
    if (shape.size() != strides_elements.size()) {
        return false;
    }
    const auto axes = op.attribute("axis").dyn_cast<::pir::ArrayAttribute>();
    if (!axes || axes.empty()) {
        return false;
    }
    int64_t previous = -1;
    for (const auto attr : axes.AsVector()) {
        const auto value = attr.dyn_cast<::pir::Int64Attribute>();
        if (!value) {
            return false;
        }
        int64_t axis = value.data();
        if (axis < 0) {
            axis += static_cast<int64_t>(shape.size());
        }
        if (axis < 0 || axis >= static_cast<int64_t>(shape.size()) || shape[axis] <= 0 || strides_elements[axis] <= 0) {
            return false;
        }
        if (previous >= 0 &&
            (axis != previous + 1 || shape[axis] > std::numeric_limits<int64_t>::max() / strides_elements[axis] ||
             strides_elements[previous] != shape[axis] * strides_elements[axis])) {
            return false;
        }
        previous = axis;
    }
    return true;
}

bool AcceptsSoftmaxSectionStorage(const ::pir::Operation &     op,
                                  uint32_t                     slot,
                                  bool                         /*output*/,
                                  const std::vector<int64_t> & shape,
                                  const std::vector<int64_t> & strides_elements) {
    if (slot != 0) {
        return true;
    }
    int64_t axis = -1;
    if (op.HasAttribute("axis")) {
        const auto attr = op.attribute("axis");
        if (const auto value = attr.dyn_cast<::pir::Int64Attribute>()) {
            axis = value.data();
        } else if (const auto value = attr.dyn_cast<::pir::Int32Attribute>()) {
            axis = value.data();
        } else {
            return false;
        }
    }
    if (axis < 0) {
        axis += static_cast<int64_t>(shape.size());
    }
    return HasContiguousSuffix(shape, strides_elements, axis);
}

bool AcceptsYoloDecodeSectionStorage(const ::pir::Operation &     /*op*/,
                                     uint32_t                     slot,
                                     bool                         /*output*/,
                                     const std::vector<int64_t> & shape,
                                     const std::vector<int64_t> & strides_elements) {
    if (slot != 0) {
        return true;
    }
    if (shape.size() != 3) {
        return false;
    }
    return HasContiguousSuffix(shape, strides_elements, 1);
}

bool AcceptsPatchEmbedSectionStorage(const ::pir::Operation &     /*op*/,
                                     uint32_t                     slot,
                                     bool                         /*output*/,
                                     const std::vector<int64_t> & shape,
                                     const std::vector<int64_t> & strides_elements) {
    if (slot == 0) {
        return shape.size() == 4 && strides_elements.size() == 4 &&
               HasNonOverlappingPositiveStrides(shape, strides_elements);
    }
    if (slot == 5) {
        return shape.size() >= 2 && shape.size() <= 4 && strides_elements.size() == shape.size() &&
               strides_elements.back() == 1 && HasNonOverlappingPositiveStrides(shape, strides_elements);
    }
    return HasContiguousSuffix(shape, strides_elements, 0);
}

bool AcceptsConvWithBinarySectionStorage(const ::pir::Operation &     /*op*/,
                                         uint32_t                     slot,
                                         bool                         /*output*/,
                                         const std::vector<int64_t> & shape,
                                         const std::vector<int64_t> & strides_elements) {
    if (slot != ::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp::kResidual) {
        return true;
    }
    return shape.size() == 4 && strides_elements.size() == 4 && strides_elements[3] == 1 &&
           (shape[1] <= 1 || strides_elements[1] == shape[2] * strides_elements[2]) &&
           HasNonOverlappingPositiveStrides(shape, strides_elements);
}

bool AcceptsMatmulWithBinarySectionStorage(const ::pir::Operation &     /*op*/,
                                           uint32_t                     slot,
                                           bool                         /*output*/,
                                           const std::vector<int64_t> & shape,
                                           const std::vector<int64_t> & strides_elements) {
    if (slot != ::paddle::dialect::MatmulMmt4dConstantWithBinaryOp::kResidual) {
        return true;
    }
    return shape.size() >= 2 && strides_elements.size() == shape.size() && strides_elements.back() == 1 &&
           HasNonOverlappingPositiveStrides(shape, strides_elements);
}

std::unordered_map<std::string_view, SectionStorageEntry> BuildSectionStorageRegistry() {
    std::unordered_map<std::string_view, SectionStorageEntry> registry;
    registry.reserve(16);
    const auto add = [&](const char * op_name, SectionStorageFn check, bool checks_output = false) {
        PADDLE_ENFORCE_EQ(op_name != nullptr && op_name[0] != '\0' && check != nullptr, true,
                          ::common::errors::InvalidArgument(
                              "section storage entry requires non-empty name and predicate"));
        const auto [it, inserted] = registry.emplace(op_name, SectionStorageEntry{ check, checks_output });
        PADDLE_ENFORCE_EQ(inserted, true,
                          ::common::errors::InvalidArgument("duplicate section storage entry for %s", op_name));
    };
    add("pd_op.layer_norm", &AcceptsLayerNormSectionStorage, /*checks_output=*/true);
    add("pd_op.attention", &AcceptsAttentionSectionStorage);
    add("pd_op.swin_attention", &AcceptsSwinAttentionSectionStorage);
    add("pd_op.rotary_embedding", &AcceptsRotaryEmbeddingSectionStorage);
    add("pd_op.permute_expand_single_axis", &AcceptsPermuteExpandSectionStorage);
    add(::paddle::dialect::PermuteSingleAxisOp::name(), &AcceptsPermuteSingleAxisSectionStorage);
    add(::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp::name(), &AcceptsConvWithBinarySectionStorage);
    add(::paddle::dialect::MatmulMmt4dConstantWithBinaryOp::name(), &AcceptsMatmulWithBinarySectionStorage);
    add("pd_op.mean", &AcceptsReductionSectionStorage);
    add("pd_op.sum", &AcceptsReductionSectionStorage);
    add("pd_op.softmax", &AcceptsSoftmaxSectionStorage);
    add("pd_op.log_softmax", &AcceptsSoftmaxSectionStorage);
    add("pd_op.yolo_decode", &AcceptsYoloDecodeSectionStorage);
    add("pd_op.patch_embed_mmt4d", &AcceptsPatchEmbedSectionStorage);
    return registry;
}

const std::unordered_map<std::string_view, SectionStorageEntry> & SectionStorageRegistry() {
    static const auto kRegistry = BuildSectionStorageRegistry();
    return kRegistry;
}

using LowerOpFn = ir::stmt::BlockRef (*)(const OpTileInvocation &, const TileLoweringContext &);

struct LowerDispatchEntry {
    LowerOpFn     lower{ nullptr };
    ::pir::TypeId required_type_id{};
};

using LowerDispatchMap = std::unordered_map<std::string_view, LowerDispatchEntry>;

LowerDispatchMap BuildSingleOutputLowerRegistry() {
    LowerDispatchMap registry;
    registry.reserve(128);

    const auto add_entry = [&](std::string_view op_name, LowerOpFn lower, ::pir::TypeId required_type_id) {
        PADDLE_ENFORCE_EQ(!op_name.empty() && lower != nullptr, true,
                          ::common::errors::InvalidArgument(
                              "lowering dispatch entry requires non-empty op name and handler"));
        const auto [it, inserted] = registry.emplace(op_name, LowerDispatchEntry{ lower, required_type_id });
        PADDLE_ENFORCE_EQ(inserted, true,
                          ::common::errors::InvalidArgument("duplicate lowering dispatch entry for %s", op_name));
    };
    const auto add_named = [&](const char * op_name, LowerOpFn lower) {
        PADDLE_ENFORCE_NOT_NULL(op_name, ::common::errors::InvalidArgument("lowering dispatch op name must not be null"));
        add_entry(op_name, lower, ::pir::TypeId());
    };
    const auto add_typed = [&](auto tag, LowerOpFn lower) {
        using OpT = decltype(tag);
        add_entry(OpT::name(), lower, ::pir::TypeId::get<OpT>());
    };

    // Typed convolution and window pooling ops
    add_typed(::paddle::dialect::Conv2dTransposeMmt4dOp(nullptr), &LowerConv2dTransposeMmt4d);
    add_typed(::paddle::dialect::Conv2dTransposeMmt4dPackWeightOp(nullptr), &LowerConv2dTransposePackWeight);
    add_typed(::paddle::dialect::Conv2dIm2colMmt4dOp(nullptr), &LowerConv2dIm2colMmt4d);
    add_typed(::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp(nullptr), &LowerConv2dIm2colMmt4d);
    add_typed(::paddle::dialect::Conv2dExpandIm2colMmt4dOp(nullptr), &LowerConv2dExpandIm2colMmt4d);
    add_typed(::paddle::dialect::Conv2dDirectOp(nullptr), &LowerConv2dDirect);
    add_typed(::paddle::dialect::Conv2dDwOp(nullptr), &LowerDwConv);
    add_typed(::paddle::dialect::Conv2dGdwOp(nullptr), &LowerGdwConv);
    add_typed(::paddle::dialect::Pool2DAvgOp(nullptr), &LowerPool2dAvg);
    add_typed(::paddle::dialect::Pool2DMaxOp(nullptr), &LowerPool2dMax);

    // Auxiliary quantized-convolution parameter ops
    add_typed(::paddle::dialect::ColScaleOp(nullptr), &LowerColScale);
    add_typed(::paddle::dialect::ColSumOp(nullptr), &LowerColSum);

    // Spatial transforms
    add_named("pd_op.depth_to_space", &LowerDepthToSpace);
    add_named("pd_op.resize2d", &LowerResize2d);

    // Global pool ops
    add_typed(::paddle::dialect::PoolNdGlobalAvgOp(nullptr), &LowerPoolNdGlobalAvg);
    add_typed(::paddle::dialect::PoolNdGlobalMaxOp(nullptr), &LowerPoolNdGlobalMax);

    // Prepack weight ops (hoisted into pd_op.module_init by PrepackHoist)
    add_typed(::paddle::dialect::Conv2dMmt4dPackWeightOp(nullptr), &LowerConv2dPackWeight);
    add_typed(::paddle::dialect::Conv2dDirectPackWeightOp(nullptr), &LowerConv2dDirectPackWeight);
    add_typed(::paddle::dialect::Conv2dDwPackWeightOp(nullptr), &LowerConv2dDwPackWeight);
    add_typed(::paddle::dialect::Conv2dGdwPackWeightOp(nullptr), &LowerConv2dGdwPackWeight);
    add_typed(::paddle::dialect::MatmulMmt4dPackWeightOp(nullptr), &LowerMatmulPackWeight);

    // Quantization boundary, cast, copy and constant fill
    add_named("pd_op.requantize_linear", &LowerRequantizeLinear);
    add_named("pd_op.cast", &LowerCast);
    add_named("pd_op.copy", &LowerCopy);
    add_named("pd_op.assign_value", &LowerAssignValue);

    // Permute, gather and zero-copy view ops
    add_named("pd_op.permute_single_axis", &LowerPermuteSingleAxis);
    add_named("pd_op.gather", &LowerGather);
    add_named("pd_op.gather_elements", &LowerGatherElements);
    add_named("pd_op.flatten", &LowerFlatten);
    add_named("pd_op.reshape", &LowerFlatten);
    add_named("pd_op.squeeze", &LowerFlatten);
    add_named("pd_op.unsqueeze", &LowerFlatten);
    add_named("pd_op.slice", &LowerFlatten);

    // Normalization, reductions and softmax
    add_named("pd_op.layer_norm", &LowerLayerNormalization);
    add_named("pd_op.mean", &LowerMean);
    add_named("pd_op.sum", &LowerMean);
    add_named("pd_op.softmax", &LowerSoftmax);
    add_named("pd_op.log_softmax", &LowerSoftmax);

    // Matrix and fused SE ops
    add_typed(::paddle::dialect::MatmulMmt4dConstantOp(nullptr), &LowerMatmulMmt4dConstant);
    add_typed(::paddle::dialect::MatmulMmt4dConstantWithBinaryOp(nullptr), &LowerMatmulMmt4dConstant);
    add_named("pd_op.matmul_mmt4d", &LowerMatmulMmt4d);
    add_typed(::paddle::dialect::SEModuleOp(nullptr), &LowerSEModule);

    // Pointwise elementwise ops derived from the single core/pointwise_ops.h table.
    for (const auto & pointwise : ::spacemit::core::kPointwiseOps) {
        if (!pointwise.tile_elementwise) {
            continue;
        }
        PADDLE_ENFORCE_EQ(pointwise.data_arity == 1U || pointwise.data_arity == 2U, true,
                          ::common::errors::InvalidArgument("unsupported tile_elementwise arity for %s",
                                                            pointwise.pir_name));
        add_entry(pointwise.pir_name, pointwise.data_arity == 2U ? &LowerBinary : &LowerUnary, ::pir::TypeId());
    }

    return registry;
}

const LowerDispatchMap & SingleOutputLowerRegistry() {
    static const auto kRegistry = BuildSingleOutputLowerRegistry();
    return kRegistry;
}

LowerDispatchMap BuildMultiOutputLowerRegistry() {
    const auto &     single_registry = SingleOutputLowerRegistry();
    LowerDispatchMap registry;
    registry.reserve(8);

    const auto add_entry = [&](std::string_view op_name, LowerOpFn lower, ::pir::TypeId required_type_id) {
        PADDLE_ENFORCE_EQ(!op_name.empty() && lower != nullptr, true,
                          ::common::errors::InvalidArgument(
                              "multi-output lowering entry requires non-empty op name and handler"));
        PADDLE_ENFORCE_EQ(single_registry.count(op_name), 0U,
                          ::common::errors::InvalidArgument(
                              "multi-output lowering entry %s overlaps single-output registry", op_name));
        const auto [it, inserted] = registry.emplace(op_name, LowerDispatchEntry{ lower, required_type_id });
        PADDLE_ENFORCE_EQ(inserted, true,
                          ::common::errors::InvalidArgument("duplicate multi-output lowering entry for %s", op_name));
    };

    add_entry("pd_op.split", &LowerSplit, ::pir::TypeId());
    add_entry("pd_op.concat", &LowerConcat, ::pir::TypeId());
    add_entry(::paddle::dialect::ColSumColScaleHpOp::name(), &LowerColsumColscaleHp,
              ::pir::TypeId::get<::paddle::dialect::ColSumColScaleHpOp>());

    return registry;
}

const LowerDispatchMap & MultiOutputLowerRegistry() {
    static const auto kRegistry = BuildMultiOutputLowerRegistry();
    return kRegistry;
}

LowerOpFn FindLowerOp(const LowerDispatchMap & registry, const ::pir::Operation & op) {
    const auto it = registry.find(OpNameView(op));
    if (it == registry.end()) {
        return nullptr;
    }
    const auto & entry = it->second;
    if (entry.required_type_id != ::pir::TypeId() && op.info().id() != entry.required_type_id) {
        return nullptr;
    }
    return entry.lower;
}

}  // namespace

bool SupportsStridedWholeOperatorOutput(const ::pir::Operation & op,
                                        const std::vector<int64_t> & shape,
                                        const std::vector<int64_t> & strides_elements) {
    if (!HasNonOverlappingPositiveStrides(shape, strides_elements)) {
        return false;
    }
    const auto & registry = StridedWholeOutputRegistry();
    const auto   it       = registry.find(OpNameView(op));
    return it != registry.end() && it->second(shape, strides_elements);
}

bool AcceptsSectionStorage(const ::pir::Operation & op, uint32_t slot, bool output,
                           const common::Type & /*dtype*/, const std::vector<int64_t> & shape,
                           const std::vector<int64_t> & strides_elements) {
    const auto & registry = SectionStorageRegistry();
    const auto   it       = registry.find(OpNameView(op));
    if (it == registry.end()) {
        return true;
    }
    if (output && !it->second.checks_output) {
        return true;
    }
    return it->second.check(op, slot, output, shape, strides_elements);
}

ir::stmt::BlockRef LowerOp(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    const auto * op = invocation.op;
    PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("LowerOp requires a source op"));
    if (const auto lower = FindLowerOp(SingleOutputLowerRegistry(), *op)) {
        return lower(invocation, ctx);
    }
    PADDLE_THROW(::common::errors::InvalidArgument("pd_op %s has no spine-kernel lowering", op->name()));
}

namespace {

bool IsGeneralAxisPermute(const ::pir::Operation & op) {
    const auto perm = op.dyn_cast<::paddle::dialect::PermuteSingleAxisOp>();
    if (!perm || op.num_operands() < 1) {
        return false;
    }
    const auto in_type = op.operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
    if (!in_type) {
        return false;
    }
    const auto in_shape = ::common::vectorize<int64_t>(in_type.dims());
    const auto rank     = static_cast<int64_t>(in_shape.size());
    if (rank < 2 || std::any_of(in_shape.begin(), in_shape.end(), [](int64_t d) { return d <= 0; })) {
        return false;
    }
    int64_t from = perm.from();
    int64_t to   = perm.to();
    if (from < 0) from += rank;
    if (to < 0) to += rank;
    if (from < 0 || from >= rank || to < 0 || to >= rank || from == to) {
        return false;
    }
    return !PermuteMoveAdmissible(in_shape, from, to);
}

}  // namespace

bool SupportsSegmentedTileCopyInput(const ::pir::Operation & op, uint32_t slot, bool output_in_tcm) {
    if (op.name() == "pd_op.concat") {
        return output_in_tcm && slot < op.num_operands();
    }
    return slot == 0 && IsGeneralAxisPermute(op);
}

bool SupportsSegmentedTileCopyOutput(const ::pir::Operation & op, uint32_t slot) {
    return slot == 0 && IsGeneralAxisPermute(op);
}

ir::stmt::BlockRef LowerOpMulti(const OpTileInvocation & invocation, const TileLoweringContext & ctx) {
    VerifyOpTileInvocation(invocation);
    const bool output_in_tcm = invocation.outputs.size() == 1 &&
                               invocation.outputs.front().storage.residency == Residency::kTcmScratch;
    for (const auto & operand : invocation.operands) {
        PADDLE_ENFORCE_EQ(operand.copy_sources.empty() ||
                              SupportsSegmentedTileCopyInput(*invocation.op, operand.operand_index, output_in_tcm),
                          true,
                          ::common::errors::InvalidArgument("segmented read has no tile-copy consumer"));
    }
    for (uint32_t result = 0; result < invocation.outputs.size(); ++result) {
        PADDLE_ENFORCE_EQ(invocation.outputs[result].copy_destinations.empty() ||
                              SupportsSegmentedTileCopyOutput(*invocation.op, result),
                          true,
                          ::common::errors::InvalidArgument("segmented write has no tile-copy producer"));
    }
    PADDLE_ENFORCE_EQ(invocation.legacy_access, false,
                      ::common::errors::InvalidArgument("lowering requires explicitly registered operand accesses"));
    PADDLE_ENFORCE_GE(invocation.outputs.size(), 1U,
                      ::common::errors::InvalidArgument("lowering requires at least one output"));
    if (const auto lower = FindLowerOp(MultiOutputLowerRegistry(), *invocation.op)) {
        return lower(invocation, ctx);
    }
    PADDLE_ENFORCE_EQ(invocation.outputs.size(), 1U,
                      ::common::errors::InvalidArgument("this compute family requires one output"));
    return LowerOp(invocation, ctx);
}

}  // namespace cinn::hlir::spe
