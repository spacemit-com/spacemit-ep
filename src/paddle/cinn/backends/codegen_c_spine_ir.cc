// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/backends/codegen_c_spine_ir.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/backends/spe_kernel_emitc_prologue.h"
#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/cinn/ir/lowered_func.h"
#include "paddle/cinn/ir/utils/ir_compare.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/cinn/ir/utils/stmt_converter.h"
#include "paddle/cinn/optim/ir_simplify.h"
#include "spe_kernel_cxx.h"
#include "spine_kernel_ext/inc/spe_kernel_artifacts.h"

namespace cinn {
namespace backends {
namespace {

// Call-site names of the helpers defined by the shared runtime context header
// (spacemit_epc_core.h). Keeping the qualified names here, in
// one place, is what ties the emitted calls to that definition: the generated
// unit includes the header, it does not redeclare the helpers.
constexpr const char * kSpineTemp        = "mlir::speir::SpineTemp";
constexpr const char * kSpineUnaryConfig = "mlir::speir::MakeSpineUnaryConfig";

// Upper bound on whole-operator call sites in one generated unit. The table is
// sized from the site ordinals, so a corrupt ordinal must not be able to ask for
// an unbounded container before the density check rejects it.
constexpr int64_t kMaxOperatorSites = 4096;

std::string HexId(uint64_t region_id) {
    char buffer[17];
    std::snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(region_id));
    return std::string(buffer);
}

// A full-precision decimal literal for a static fill constant. float keeps 9
// significant digits; _spe_fp16_ (a _Float16 alias) and float both convert
// exactly from the f-suffixed literal.
std::string FloatLiteral(float value, const std::string & dtype) {
    std::ostringstream out;
    out << std::setprecision(9) << value;
    std::string text = out.str();
    if (text.find('.') == std::string::npos && text.find('e') == std::string::npos &&
        text.find("inf") == std::string::npos && text.find("nan") == std::string::npos) {
        text += ".0";  // "0f" is not a literal; "0.0f" is.
    }
    if (dtype == "double") {
        return text;
    }
    if (dtype == "_spe_fp16_") {
        // The x86 _spe_fp16_ is a struct with an explicit ctor — only a
        // functional cast initializes it; the rv64 _Float16 accepts it too.
        return "_spe_fp16_(" + text + "f)";
    }
    return text + "f";
}

// The SPMD tile loop is the outermost ir::For of the lowered body. The lowering
// passes (SpmdMergeTileLoops) guarantee a single top-level `parallel` loop that
// CodeGenCSpine lowers to the `spert::Grid(extent)` launch; the loop var is bound
// to `ctx->program_id(0)`. Returns nullptr when there is no such loop.
const ir::For * OutermostTileLoop(const ir::Expr & body) {
    if (const ir::For * f = body.As<ir::For>()) {
        return f;
    }
    if (const ir::Block * b = body.As<ir::Block>()) {
        if (b->stmts.size() == 1) {
            return OutermostTileLoop(b->stmts[0]);
        }
    }
    return nullptr;
}

// The forward entry point: the module function whose body holds the SPMD tile
// loop. The init prologue (spine_init) has no tile loop and is recognized by
// name instead.
const ir::_LoweredFunc_ * FindForwardFunc(const ir::Module & module) {
    for (const auto & func : module.functions()) {
        if (func->name == "spine_init") {
            continue;
        }
        return func.operator->();
    }
    return nullptr;
}

const ir::_LoweredFunc_ * FindInitFunc(const ir::Module & module) {
    for (const auto & func : module.functions()) {
        if (func->name == "spine_init") {
            return func.operator->();
        }
    }
    return nullptr;
}

// The spine-kernel dtype tokens a typed spe_array may carry (the v2 window
// input row tables use the INPUT dtype as the pointer element type).
bool SpeDtypeNameIsValid(const std::string & dtype) {
    return dtype == "float" || dtype == "double" || dtype == "_spe_fp16_" || dtype == "bfloat16_t" ||
           dtype == "bool" || dtype == "int8_t" || dtype == "uint8_t" || dtype == "int16_t" || dtype == "uint16_t" ||
           dtype == "int32_t" || dtype == "uint32_t" || dtype == "int64_t" || dtype == "uint64_t";
}

using TileCompilerArgumentBinding = hlir::framework::TileCompilerArgumentBinding;
using TileCompilerArgumentRole    = hlir::framework::TileCompilerArgumentRole;
using TileCompilerArgumentMap     = std::unordered_map<std::string, const TileCompilerArgumentBinding *>;

std::string NormalizeBindingName(std::string name) {
    if (!name.empty() && name.front() == '_') {
        name.erase(name.begin());
    }
    return name;
}

TileCompilerArgumentMap MakeArgumentBindingMap(const std::vector<TileCompilerArgumentBinding> & argument_bindings) {
    TileCompilerArgumentMap bindings;
    for (const auto & binding : argument_bindings) {
        const auto normalized     = NormalizeBindingName(binding.name);
        const auto [it, inserted] = bindings.emplace(normalized, &binding);
        if (!inserted) {
            PADDLE_ENFORCE_EQ(it->second->value, binding.value,
                              ::common::errors::InvalidArgument(
                                  "TileCompiler has conflicting bindings for normalized name {}", normalized));
            PADDLE_ENFORCE_EQ(it->second->role, binding.role,
                              ::common::errors::InvalidArgument(
                                  "TileCompiler has conflicting roles for normalized name {}", normalized));
            PADDLE_ENFORCE_EQ(it->second->external_index, binding.external_index,
                              ::common::errors::InvalidArgument(
                                  "TileCompiler has conflicting external indices for normalized name {}", normalized));
        }
    }
    return bindings;
}

const TileCompilerArgumentBinding * FindArgumentBinding(const TileCompilerArgumentMap & bindings,
                                                        const ir::_Tensor_ &            tensor) {
    const auto find_name = [&bindings](const std::string & name) {
        if (name.empty()) {
            return bindings.end();
        }
        return bindings.find(NormalizeBindingName(name));
    };
    const auto tensor_it = find_name(tensor.name);
    const auto buffer_it = tensor.buffer.defined() ? find_name(tensor.buffer->name) : bindings.end();
    if (tensor_it != bindings.end() && buffer_it != bindings.end() && tensor_it != buffer_it) {
        PADDLE_ENFORCE_EQ(tensor_it->second->value, buffer_it->second->value,
                          ::common::errors::InvalidArgument(
                              "TileCompiler tensor {} and buffer {} resolve to different binding values", tensor.name,
                              tensor.buffer->name));
        PADDLE_ENFORCE_EQ(
            tensor_it->second->role, buffer_it->second->role,
            ::common::errors::InvalidArgument("TileCompiler tensor {} and buffer {} resolve to different binding roles",
                                              tensor.name, tensor.buffer->name));
        PADDLE_ENFORCE_EQ(tensor_it->second->external_index, buffer_it->second->external_index,
                          ::common::errors::InvalidArgument(
                              "TileCompiler tensor {} and buffer {} resolve to different external indices", tensor.name,
                              tensor.buffer->name));
    }
    const auto it = tensor_it != bindings.end() ? tensor_it : buffer_it;
    PADDLE_ENFORCE_NE(
        it, bindings.end(),
        ::common::errors::InvalidArgument("TileCompiler init tensor {} has no argument binding", tensor.name));
    return it->second;
}

std::string CanonicalTensorToken(const ir::_Tensor_ & tensor) {
    if (!tensor.name.empty()) {
        return NormalizeBindingName(tensor.name);
    }
    if (tensor.buffer.defined()) {
        return NormalizeBindingName(tensor.buffer->name);
    }
    return {};
}

// Scalar loads and pointer arithmetic also carry tensor dependencies. Inspect
// every read expression, not only bare tensor arguments.
std::vector<const ir::_Tensor_ *> InitReadTensors(const ir::Expr & read) {
    std::vector<const ir::_Tensor_ *> tensors;
    for (const auto & node : ir::ir_utils::CollectIRNodesInOrder(
             read, [](const ir::Expr * expr) { return expr->as_tensor() != nullptr; })) {
        tensors.push_back(node.as_tensor());
    }
    return tensors;
}

std::vector<const ir::_Tensor_ *> InitWrites(const ir::Call & call) {
    std::vector<const ir::_Tensor_ *> outputs;
    for (const auto & write : call.write_args) {
        if (const auto * tensor = write.as_tensor()) {
            outputs.push_back(tensor);
        }
    }
    PADDLE_ENFORCE_EQ(
        outputs.empty(), false,
        ::common::errors::InvalidArgument("init SPE call {} has no tensor-valued write", call.name));
    return outputs;
}

// Lexical producer order is binding metadata, not an executable flattening.
// An epoch completes only when its whole top-level statement has finished.
struct InitSpeCall {
    const ir::Call * call;
    std::size_t      epoch;
    const ir::stmt::_Schedule_ * group;
};

std::vector<InitSpeCall> CollectInitSpeCalls(const ir::_LoweredFunc_ * init_func) {
    std::vector<InitSpeCall> calls;
    if (init_func == nullptr) {
        return calls;
    }
    PADDLE_ENFORCE_EQ(init_func->body_block.defined(), true,
                      ::common::errors::InvalidArgument("spine_init must have a statement block body"));
    std::unordered_set<std::string>       loop_vars;
    std::function<void(const ir::Expr &)> check_scalar = [&](const ir::Expr & expr) {
        if (!expr.defined() || expr.as_tensor() != nullptr || expr.As<ir::_Buffer_>() != nullptr) {
            return;
        }
        if (const auto * var = expr.As<ir::_Var_>()) {
            PADDLE_ENFORCE_EQ(
                loop_vars.count(var->name), 1u,
                ::common::errors::InvalidArgument("spine_init has an unbound scalar variable {}", var->name));
            return;
        }
        if (const auto * call = expr.As<ir::Call>()) {
            const bool pure_helper =
                call->attrs.count("spe.kernel") == 0 &&
                (call->name == "spe_array" || call->name == "spe_packed_view" || call->name == "spe_row_ptr" ||
                 call->name == "spe_pad_zero" || call->name == "spe_pad_null" || call->name == "spe_fill_value" ||
                 call->name == "spe_unary_config" || call->name == "make_epilogue" || call->name == "epilogue_update");
            PADDLE_ENFORCE_EQ(
                pure_helper, true,
                ::common::errors::InvalidArgument("spine_init contains an unsupported nested call {}", call->name));
        }
        for (const auto * field : expr->expr_fields()) {
            check_scalar(*field);
        }
    };
    std::function<void(const ir::stmt::StmtRef &, std::size_t, const ir::stmt::_Schedule_ *)> walk =
        [&](const ir::stmt::StmtRef & stmt, std::size_t epoch, const ir::stmt::_Schedule_ * group) {
        if (stmt.isa<ir::stmt::Schedule>()) {
            const auto schedule = stmt.as<ir::stmt::Schedule>();
            PADDLE_ENFORCE_EQ(group == nullptr && loop_vars.empty() && schedule->iter_vars().empty() &&
                                  schedule->iter_values().empty(), true,
                              ::common::errors::InvalidArgument("init preparation groups must be top-level and untiled"));
            auto declared = [](const std::vector<ir::Expr> & ranges) {
                std::unordered_set<std::string> names;
                for (const auto & expr : ranges) {
                    const auto * range = expr.As<ir::_BufferRange_>();
                    PADDLE_ENFORCE_EQ(range != nullptr && range->buffer.As<ir::_Buffer_>() != nullptr &&
                                          range->ranges.size() == 1, true,
                                      ::common::errors::InvalidArgument("init preparation requires whole buffer ranges"));
                    const auto * buffer = range->buffer.As<ir::_Buffer_>();
                    const auto lo = optim::ArithSimplify(range->ranges[0]->lower_bound);
                    const auto hi = optim::ArithSimplify(range->ranges[0]->upper_bound);
                    PADDLE_ENFORCE_EQ(lo.is_constant() && hi.is_constant() && lo.as_int64() == 0 &&
                                          hi.as_int64() == buffer->numel(), true,
                                      ::common::errors::InvalidArgument("init preparation range must cover its buffer"));
                    names.insert(NormalizeBindingName(buffer->name));
                }
                return names;
            };
            const auto reads = declared(schedule->read_buffers()), writes = declared(schedule->write_buffers());
            PADDLE_ENFORCE_EQ(writes.empty(), false, ::common::errors::InvalidArgument("init preparation has no outputs"));
            const auto begin = calls.size();
            for (const auto & child : schedule->body()->stmts()) walk(child, epoch, schedule.operator->());
            std::unordered_set<std::string> written;
            for (size_t i = begin; i < calls.size(); ++i) {
                for (const auto * output : InitWrites(*calls[i].call)) {
                    PADDLE_ENFORCE_EQ(output->buffer.defined() && writes.count(NormalizeBindingName(output->buffer->name)), true,
                                      ::common::errors::InvalidArgument("init preparation has an undeclared write"));
                    written.insert(NormalizeBindingName(output->buffer->name));
                }
                for (const auto & read : calls[i].call->read_args) {
                    for (const auto * input : InitReadTensors(read)) {
                        PADDLE_ENFORCE_EQ(input->buffer.defined() &&
                                              (reads.count(NormalizeBindingName(input->buffer->name)) ||
                                               writes.count(NormalizeBindingName(input->buffer->name))), true,
                                          ::common::errors::InvalidArgument("init preparation has an undeclared read"));
                    }
                }
            }
            PADDLE_ENFORCE_EQ(written == writes, true,
                              ::common::errors::InvalidArgument("init preparation did not write every declared output"));
            return;
        }
        if (stmt.isa<ir::stmt::For>()) {
            const auto loop = stmt.as<ir::stmt::For>();
            PADDLE_ENFORCE_EQ(loop->is_serial() && loop->device_api() == ir::DeviceAPI::Host, true,
                              ::common::errors::InvalidArgument("spine_init supports only serial For"));
            check_scalar(loop->min());
            check_scalar(loop->extent());
            const auto min = optim::ArithSimplify(loop->min());
            const auto end = optim::ArithSimplify(loop->extent());
            PADDLE_ENFORCE_EQ(min.As<ir::IntImm>() != nullptr && end.As<ir::IntImm>() != nullptr, true,
                              ::common::errors::InvalidArgument("spine_init For bounds must be static integers"));
            // CodeGenC emits int32_t i=min; i<extent; ++i (extent is the end).
            PADDLE_ENFORCE_GE(min.as_int64(), static_cast<int64_t>(std::numeric_limits<int32_t>::min()),
                              ::common::errors::InvalidArgument("spine_init For minimum exceeds int32 range"));
            PADDLE_ENFORCE_LE(end.as_int64(), static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                              ::common::errors::InvalidArgument("spine_init For end exceeds int32 range"));
            PADDLE_ENFORCE_GT(end.as_int64(), min.as_int64(),
                              ::common::errors::InvalidArgument("spine_init For must have a positive trip count"));
            PADDLE_ENFORCE_EQ(loop_vars.insert(loop->loop_var()->name).second, true,
                              ::common::errors::InvalidArgument("spine_init loop variable is shadowed"));
            const auto before = calls.size();
            for (const auto & child : loop->body()->stmts()) {
                walk(child, epoch, group);
            }
            PADDLE_ENFORCE_GT(calls.size(), before,
                              ::common::errors::InvalidArgument("spine_init For has no preparation call"));
            loop_vars.erase(loop->loop_var()->name);
            return;
        }
        PADDLE_ENFORCE_EQ(stmt.isa<ir::stmt::Evaluate>(), true,
                          ::common::errors::InvalidArgument("spine_init contains an unsupported statement"));
        const auto * call = stmt.as<ir::stmt::Evaluate>()->value().As<ir::Call>();
        PADDLE_ENFORCE_EQ(call != nullptr && call->attrs.count("spe.kernel") != 0, true,
                          ::common::errors::InvalidArgument("spine_init Evaluate must contain one SPE call"));
        for (const auto & read : call->read_args) {
            check_scalar(read);
        }
        for (const auto & write : call->write_args) {
            check_scalar(write);
        }
        calls.push_back({ call, epoch, group });
    };
    const auto & stmts = init_func->body_block->stmts();
    for (std::size_t epoch = 0; epoch < stmts.size(); ++epoch) {
        walk(stmts[epoch], epoch, nullptr);
    }

    // Rechecked from the CURRENT tree by both request construction and EmitC.
    // Lexical order alone cannot detect two formerly separate loops merged into
    // one outer loop: its first producer is not a completed tensor yet.
    std::unordered_map<std::string, std::size_t> producers;
    auto                                         tokens = [](const ir::_Tensor_ & tensor) {
        std::unordered_set<std::string> result{ CanonicalTensorToken(tensor) };
        if (tensor.buffer.defined()) {
            result.insert(NormalizeBindingName(tensor.buffer->name));
        }
        result.erase("");
        return result;
    };
    for (std::size_t i = 0; i < calls.size(); ++i) {
        for (const auto * output : InitWrites(*calls[i].call)) {
            for (const auto & token : tokens(*output)) {
                const auto [previous, inserted] = producers.emplace(token, i);
                PADDLE_ENFORCE_EQ(inserted || (calls[i].group != nullptr &&
                                                  calls[previous->second].group == calls[i].group &&
                                                  calls[previous->second].epoch == calls[i].epoch), true,
                                  ::common::errors::InvalidArgument("init tensor {} is produced twice", token));
            }
        }
    }
    for (std::size_t i = 0; i < calls.size(); ++i) {
        std::unordered_set<std::string> destinations;
        for (const auto * output : InitWrites(*calls[i].call)) {
            const auto names = tokens(*output);
            destinations.insert(names.begin(), names.end());
        }
        for (const auto & read : calls[i].call->read_args) {
            // SPE read_args include the bare destination pointer. That is a
            // write address, but a nested Load of it would read storage which
            // this producer has not initialized. Check buffer aliases too.
            for (const auto & node : ir::ir_utils::CollectIRNodesInOrder(
                     read, [](const ir::Expr * expr) { return expr->As<ir::Load>() != nullptr; })) {
                for (const auto * tensor : InitReadTensors(node.As<ir::Load>()->tensor)) {
                    for (const auto & token : tokens(*tensor)) {
                        PADDLE_ENFORCE_EQ(
                            destinations.count(token), 0U,
                            ::common::errors::InvalidArgument("spine_init call {} loads its uninitialized output {}",
                                                              calls[i].call->name, token));
                    }
                }
            }
            for (const auto * tensor : InitReadTensors(read)) {
                for (const auto & token : tokens(*tensor)) {
                    const auto producer = producers.find(token);
                    if (producer == producers.end() || destinations.count(token)) {
                        continue;
                    }
                    PADDLE_ENFORCE_LT(
                        calls[producer->second].epoch, calls[i].epoch,
                        ::common::errors::InvalidArgument(
                            "spine_init tensor {} is unavailable until its top-level statement completes", token));
                }
            }
        }
    }
    return calls;
}

// Alias tensors have distinct tokens but read the proven-identical base of a
// real producer. Recheck that producer against the CURRENT statement epochs,
// including when EmitC receives a request built before an IR mutation.
void ValidateInitSourceCompletion(const std::vector<InitSpeCall> & calls, const SpineEmitCRequest & request) {
    using Producer = std::pair<const InitSpeCall *, std::string>;
    std::unordered_map<int64_t, Producer> producers;
    std::size_t index = 0;
    for (const auto & item : calls) {
        for (const auto * output : InitWrites(*item.call)) {
            PADDLE_ENFORCE_LT(index, request.init_pack_bindings.size(),
                              ::common::errors::InvalidArgument("spine_init output binding is missing"));
            const auto & binding = request.init_pack_bindings[index++];
            const auto token = CanonicalTensorToken(*output);
            PADDLE_ENFORCE_EQ(binding.output_name, token,
                              ::common::errors::InvalidArgument("spine_init output binding token does not match"));
            PADDLE_ENFORCE_EQ(binding.constant_index >= 0 && binding.constant_index < request.constant_count, true,
                              ::common::errors::InvalidArgument("spine_init producer slot is out of range"));
            const auto [previous, inserted] = producers.emplace(binding.constant_index, Producer{ &item, token });
            PADDLE_ENFORCE_EQ(inserted || (item.group != nullptr && previous->second.first->group == item.group &&
                                              previous->second.first->epoch == item.epoch && previous->second.second == token),
                              true, ::common::errors::InvalidArgument("spine_init constant slot has different producers"));
        }
    }
    PADDLE_ENFORCE_EQ(index, request.init_pack_bindings.size(),
                      ::common::errors::InvalidArgument("spine_init output binding count does not match"));
    index = 0;
    for (const auto & item : calls) {
        for (const auto * output : InitWrites(*item.call)) {
            (void) output;
            for (const auto & source : request.init_pack_bindings[index++].sources) {
                if (source.constant_index < 0) continue;
                const auto producer = producers.find(source.constant_index);
                PADDLE_ENFORCE_NE(producer, producers.end(),
                                  ::common::errors::InvalidArgument("Init source has no preparation producer"));
                PADDLE_ENFORCE_LT(producer->second.first->epoch, item.epoch,
                                  ::common::errors::InvalidArgument("Init source read precedes completion of its top-level statement"));
            }
        }
    }
}

}  // namespace

// The symbol suffix is part of the ABI between the generated unit and whoever
// dlsym's it. This is the exported spelling; the codegen's file-local HexId
// produces the same string and the two must stay identical.
std::string SpineEmitCHexId(uint64_t region_id) {
    char buffer[17];
    std::snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(region_id));
    return std::string(buffer);
}

SpineEmitCRequest BuildSpineEmitCRequest(const hlir::framework::TileCompilerLowerResult & lowered,
                                         const SpineEmitCHostConfig &                     config) {
    using TileCompilerArgumentRole = hlir::framework::TileCompilerArgumentRole;

    SpineEmitCRequest request;
    request.region_id                = config.region_id;
    request.abi_version              = config.abi_version;
    request.grid_size                = config.grid_size;
    request.arch                     = config.arch;
    request.kernel_capabilities      = config.kernel_capabilities;
    request.init_arch                = config.init_arch;
    request.input_tensor_count       = config.input_tensor_count;
    request.initializer_tensor_count = config.initializer_tensor_count;
    request.output_tensor_count      = config.output_tensor_count;
    request.enable_group_profiling   = config.enable_group_profiling;
    request.enable_group_dump        = config.enable_group_dump;

    // The forward function is the module's first lowered function (the composer
    // adds region_func before spine_init).
    const auto & func = lowered.module.functions().front();
    request.argument_slots.reserve(func->args.size());
    const auto bindings = MakeArgumentBindingMap(lowered.argument_bindings);
    // Constant buffers (copy-only initializers + folded packs) and intermediate
    // buffers each occupy a dense, executor-owned pointer table in the runtime context.
    // These counters assign each slot a unique index into those arrays.
    std::unordered_map<hlir::framework::SpineBufferViewId, int64_t> slot_of;
    int64_t                                                         next_constant_index     = 0;
    int64_t                                                         next_intermediate_index = 0;
    const auto add_slot = [&](hlir::framework::SpineBufferViewId value) {
        auto it = slot_of.find(value);
        if (it != slot_of.end()) {
            return it->second;
        }
        const int64_t slot = static_cast<int64_t>(slot_of.size());
        slot_of.emplace(value, slot);
        return slot;
    };
    for (const auto & arg : func->args) {
        if (!arg.is_buffer()) {
            continue;
        }
        const auto binding_it = bindings.find(NormalizeBindingName(arg.name()));
        PADDLE_ENFORCE_NE(
            binding_it, bindings.end(),
            ::common::errors::InvalidArgument("TileCompiler argument {} has no PIR value binding", arg.name()));
        const auto &  binding = *binding_it->second;
        const int64_t slot    = add_slot(binding.view_id);
        request.argument_slots.push_back(slot);
        const SpineEmitCBoundaryBinding boundary{ slot, binding.external_index };
        switch (binding.role) {
            case TileCompilerArgumentRole::kInput:
                request.input_bindings.push_back(boundary);
                break;
            case TileCompilerArgumentRole::kInitializer:
                // Every initializer is now materialized by spine_init (a pack, a
                // bias cast, or an explicit pd_op.copy), so a raw initializer
                // should never surface as a forward-function arg. Seeing one means
                // the weight-copy pass did not cover this constant.
                PADDLE_THROW(
                    ::common::errors::InvalidArgument("TileCompiler initializer {} reached the forward function; "
                                                      "the weight-copy pass should have hoisted it into spine_init",
                                                      binding.name));
            case TileCompilerArgumentRole::kOutput:
                request.output_bindings.push_back(boundary);
                break;
            case TileCompilerArgumentRole::kInternal:
                break;
        }
    }
    request.slot_count = static_cast<int64_t>(slot_of.size());

    // Init and Forward use separate planned arenas (ids 2000 and 1000).
    // Every constant view gets its own pointer slot, including Init-only temps.
    const ir::_LoweredFunc_ *                                       init_func = FindInitFunc(lowered.module);
    std::unordered_map<hlir::framework::SpineBufferViewId, int64_t> constant_of_view;
    SpineEmitCAllocationBlock                                       constants;
    constants.id   = kConstantArena;
    constants.size = lowered.bufferization.constant_arena_bytes();
    for (std::size_t id = 0; id < lowered.bufferization.views().size(); ++id) {
        const auto & view = lowered.bufferization.View(id);
        if (lowered.bufferization.Buffer(view.buffer_id).owner != hlir::framework::SpineBufferOwner::kInit) {
            continue;
        }
        const auto slot  = slot_of.find(id);
        const auto index = next_constant_index++;
        constant_of_view.emplace(id, index);
        constants.tensors.push_back(
            { slot == slot_of.end() ? -1 : slot->second, index, view.offset_bytes, view.SpanBytes() });
    }
    if (!constants.tensors.empty()) {
        request.constant_allocation_blocks.push_back(std::move(constants));
    }
    std::unordered_map<::pir::Value, int64_t>     prepared_values;
    std::unordered_map<::pir::Value, std::size_t> prepared_epochs;
    std::unordered_set<::pir::Value> alias_values;
    for (auto id : lowered.bufferization.init_outputs()) {
        if (lowered.bufferization.InitOrigin(id) != id) alias_values.insert(lowered.bufferization.View(id).value);
    }
    const auto init_calls = CollectInitSpeCalls(init_func);
    if (init_func != nullptr) {
        for (const auto & init_call : init_calls) {
            const auto * call    = init_call.call;
            // The binding pass validates init calls BEFORE any source is
            // rendered, so the kernel's ABI arity is checked here too: a call
            // whose read count no longer matches its kernel (a mutation that
            // deleted an argument, a broken lowering) must fail at binding
            // time, not deep in codegen.
            const auto   ns_attr = call->attrs.find("spe.name_space");
            PADDLE_ENFORCE_NE(ns_attr, call->attrs.end(),
                              ::common::errors::InvalidArgument("init SPE call {} has no spe.name_space", call->name));
            PADDLE_ENFORCE_EQ(
                std::holds_alternative<std::string>(ns_attr->second), true,
                ::common::errors::InvalidArgument("init SPE call {} spe.name_space is not a string", call->name));
            const KernelAbi * call_abi = GetKernelAbi(std::get<std::string>(ns_attr->second), call->name);
            PADDLE_ENFORCE_NOT_NULL(
                call_abi, ::common::errors::InvalidArgument("init SPE call {} is not registered", call->name));
            PADDLE_ENFORCE_GE(
                call->read_args.size(), call_abi->min_reads,
                ::common::errors::InvalidArgument("init SPE call {} has too few read arguments", call->name));
            PADDLE_ENFORCE_LE(
                call->read_args.size(), call_abi->max_reads,
                ::common::errors::InvalidArgument("init SPE call {} has too many read arguments", call->name));
            const auto outputs = InitWrites(*call);
            std::unordered_set<::pir::Value> output_values;
            for (const auto * output : outputs) {
                PADDLE_ENFORCE_EQ(output_values.insert(FindArgumentBinding(bindings, *output)->value).second, true,
                                  ::common::errors::InvalidArgument("init tensor {} is produced twice", output->name));
            }
            // Each output keeps its own binding. All destinations are address
            // operands, never sources; CollectInitSpeCalls rejects self loads.
            for (const auto * output : outputs) {
                const auto * output_binding = FindArgumentBinding(bindings, *output);
                PADDLE_ENFORCE_EQ(alias_values.count(output_binding->value), 0u,
                                  ::common::errors::InvalidArgument("Init alias cannot have a real preparation writer"));
                PADDLE_ENFORCE_EQ(
                    output_binding->role, TileCompilerArgumentRole::kInternal,
                    ::common::errors::InvalidArgument("init SPE output {} role must be kInternal", output->name));
                PADDLE_ENFORCE_EQ(prepared_values.count(output_binding->value) == 0 ||
                                      (init_call.group != nullptr && prepared_epochs.at(output_binding->value) == init_call.epoch &&
                                       prepared_values.at(output_binding->value) == constant_of_view.at(output_binding->view_id)), true,
                                  ::common::errors::InvalidArgument("init tensor {} is produced twice", output->name));
                SpineEmitCInitPackBinding binding;
                binding.constant_index    = constant_of_view.at(output_binding->view_id);
                const auto & planned_view = lowered.bufferization.View(output_binding->view_id);
                binding.capacity_bytes    = planned_view.SpanBytes();
                binding.output_name       = CanonicalTensorToken(*output);
                PADDLE_ENFORCE_EQ(!binding.output_name.empty(), true,
                                  ::common::errors::InvalidArgument("init SPE output has no canonical tensor name"));
                bool any_tensor_read = false;
                for (std::size_t read_index = 0; read_index < call->read_args.size(); ++read_index) {
                    for (const auto * tensor : InitReadTensors(call->read_args[read_index])) {
                        any_tensor_read           = true;
                        const auto * read_binding = FindArgumentBinding(bindings, *tensor);
                        if (output_values.count(read_binding->value) != 0) {
                            continue;
                        }
                        SpineEmitCInitSourceBinding source;
                        source.read_arg_index = static_cast<int64_t>(read_index);
                        source.tensor_name    = CanonicalTensorToken(*tensor);
                        if (read_binding->role == TileCompilerArgumentRole::kInitializer) {
                            PADDLE_ENFORCE_EQ(lowered.bufferization.View(read_binding->view_id).offset_bytes, 0,
                                              ::common::errors::InvalidArgument("Init initializer view must retain its external base"));
                            PADDLE_ENFORCE_GE(read_binding->external_index, 0L,
                                              ::common::errors::InvalidArgument("init initializer index is negative"));
                            PADDLE_ENFORCE_LT(read_binding->external_index, config.initializer_tensor_count,
                                              ::common::errors::InvalidArgument("init initializer index is out of range"));
                            source.external_index = read_binding->external_index;
                        } else {
                            const auto origin = lowered.bufferization.InitOrigin(read_binding->view_id);
                            const auto origin_value = lowered.bufferization.View(origin).value;
                            const auto prepared = prepared_values.find(origin_value);
                            PADDLE_ENFORCE_EQ(read_binding->role == TileCompilerArgumentRole::kInternal &&
                                                  prepared != prepared_values.end(),
                                              true,
                                              ::common::errors::InvalidArgument(
                                                  "init SPE call {} has an unavailable non-initializer tensor read {}",
                                                  call->name, tensor->name));
                            PADDLE_ENFORCE_LT(prepared_epochs.at(origin_value), init_call.epoch,
                                              ::common::errors::InvalidArgument(
                                                  "init tensor read precedes completion of its top-level statement"));
                            source.constant_index = prepared->second;
                        }
                        binding.sources.push_back(std::move(source));
                    }
                }
                PADDLE_ENFORCE_EQ(
                    any_tensor_read, true,
                    ::common::errors::InvalidArgument("init SPE call {} has no initializer tensor read", call->name));
                prepared_values.emplace(output_binding->value, binding.constant_index);
                prepared_epochs.emplace(output_binding->value, init_call.epoch);
                request.init_pack_bindings.push_back(binding);
            }
        }
    }

    for (auto id : lowered.bufferization.init_outputs()) {
        const auto origin = lowered.bufferization.InitOrigin(id);
        const auto & view = lowered.bufferization.View(origin);
        if (origin != id && lowered.bufferization.Buffer(view.buffer_id).owner == hlir::framework::SpineBufferOwner::kInitializer) {
            continue;
        }
        PADDLE_ENFORCE_EQ(prepared_values.count(view.value), 1u,
                          ::common::errors::InvalidArgument("planned init output has no producer call"));
    }

    // Serialize the already-frozen root bindings. No alias chasing, dtype-based
    // allocation sizing, or fallback allocation is permitted here.
    using Owner = hlir::framework::SpineBufferOwner;
    SpineEmitCAllocationBlock arena;
    arena.id   = kForwardArena;
    arena.size = lowered.bufferization.forward_arena_bytes();
    std::vector<hlir::framework::SpineBufferViewId> view_of_slot(slot_of.size());
    for (const auto & [view, slot] : slot_of) {
        view_of_slot.at(slot) = view;
    }
    for (std::size_t slot = 0; slot < view_of_slot.size(); ++slot) {
        const auto & view   = lowered.bufferization.View(view_of_slot[slot]);
        const auto & buffer = lowered.bufferization.Buffer(view.buffer_id);
        switch (buffer.owner) {
            case Owner::kInput:
            case Owner::kOutput:
                if (view.offset_bytes != 0) {
                    request.boundary_alias_bindings.push_back({ static_cast<int64_t>(slot), buffer.external_index,
                                                                buffer.owner == Owner::kInput, view.offset_bytes });
                }
                break;
            case Owner::kInit:
                PADDLE_ENFORCE_EQ(constant_of_view.count(view_of_slot[slot]), 1UL,
                                  ::common::errors::InvalidArgument("forward view has no initialized root buffer"));
                break;
            case Owner::kForward:
                arena.tensors.push_back({ static_cast<int64_t>(slot), next_intermediate_index++,
                                          buffer.arena_offset_bytes + view.offset_bytes, view.SpanBytes() });
                break;
            case Owner::kInitializer:
                PADDLE_THROW(::common::errors::InvalidArgument("raw initializer reached forward bufferization"));
            case Owner::kUnmaterialized:
                PADDLE_THROW(::common::errors::InvalidArgument(
                    "unmaterialized logical view reached forward runtime binding"));
        }
    }
    if (!arena.tensors.empty()) {
        request.allocation_blocks.push_back(std::move(arena));
    }
    request.intermediate_count = next_intermediate_index;
    request.constant_count     = next_constant_index;

    // Group dump plan: map each group's DDR output buffer name back to its slot
    // (same binding lookup the forward args use), so codegen can resolve the
    // buffer pointer expression when rendering spe_dump_group.
    for (const auto & plan : lowered.group_dump_plan) {
        SpineEmitCGroupDump dump;
        dump.group_index = plan.group_index;
        for (const auto & tensor : plan.tensors) {
            auto binding_it = bindings.find(tensor.name);
            if (binding_it == bindings.end() && !tensor.name.empty() && tensor.name.front() == '_') {
                binding_it = bindings.find(tensor.name.substr(1));
            }
            if (binding_it == bindings.end()) {
                continue;
            }
            const auto slot_it = slot_of.find(binding_it->second->view_id);
            if (slot_it == slot_of.end()) {
                continue;
            }
            const auto & view = lowered.bufferization.View(binding_it->second->view_id);
            dump.tensors.push_back(
                { slot_it->second, tensor.name, tensor.numel, tensor.elem_bytes, view.shape, view.strides_elements });
        }
        request.group_dump_plan.push_back(std::move(dump));
    }

    ValidateInitSourceCompletion(init_calls, request);
    return request;
}

void CodeGenCSpine::Visit(const ir::_LoweredFunc_ * op) {
    // Resolve argument addresses at their use sites. Eager locals for every
    // buffer keep inactive groups' pointers live across the whole worker and
    // can make release compilers spill beyond the fiber stack budget.
    size_t arg_index = 0;
    for (const auto & arg : op->args) {
        if (!arg.is_buffer()) {
            continue;
        }
        // The compute body references the tensor name, which is the buffer name
        // with the leading underscore stripped (see PrepareBufferCastExprs).
        const std::string name = NormalizeBindingName(arg.name());
        const std::string type = GetTypeName(arg.buffer_arg()->dtype);
        const int64_t     slot =
            arg_index < argument_slots_.size() ? argument_slots_[arg_index] : static_cast<int64_t>(arg_index);
        const auto ref_it = slot_refs_.find(slot);
        PADDLE_ENFORCE_NE(
            ref_it, slot_refs_.end(),
            ::common::errors::InvalidArgument("buffer argument %s has no slot reference for slot %d", name, slot));
        // Input addresses remain non-const: spine-kernel scalar kernels
        // (spe_unary/spe_binary/spe_mmt4d/...) take `void*` memref pointers,
        // while the kernel-ext templates take `const T*` — a non-const source
        // converts to both, a const one does not.
        const ForwardTensorBinding binding{ arg.buffer_arg()->dtype, "((" + type + "*)(" + ref_it->second + "))" };
        const auto [existing, inserted] = forward_tensor_exprs_.emplace(name, binding);
        PADDLE_ENFORCE_EQ(
            inserted || (existing->second.dtype == binding.dtype && existing->second.expression == binding.expression),
            true, ::common::errors::InvalidArgument("Forward buffer token has conflicting slot bindings"));
        ++arg_index;
    }

    // Bind the tile loop var to this tile's program id, then emit the compute
    // body (op loops + spert_sync barriers + temp-buffer Alloc/Free), reusing
    // CodeGenC's traversal.
    const ir::For * tile_loop = OutermostTileLoop(op->body);
    PADDLE_ENFORCE_NOT_NULL(tile_loop, ::common::errors::InvalidArgument(
                                           "CodeGenCSpine expects the lowered body to have a top-level loop"));
    PADDLE_ENFORCE_EQ(tile_loop->is_parallel(), true,
                      ::common::errors::InvalidArgument(
                          "CodeGenCSpine expects the top-level loop to be parallel (the SPMD tile loop)"));
    tile_loop_var_name_ = tile_loop->loop_var->name;
    str_ += "            const auto " + tile_loop->loop_var->name + " = static_cast<ptrdiff_t>(ctx->program_id(0));\n";
    // The lambda body is manually indented 12 spaces; align the compute body's
    // opening brace with it. IrPrinter indents in 2-space units and does not
    // indent a Block's opening brace, so advance 6 levels and emit the leading
    // indent ourselves. The body's own IncIndent/DecIndent is balanced, so
    // restore the level afterwards.
    for (int i = 0; i < 6; ++i) {
        IncIndent();
    }
    DoIndent();
    IrPrinter::Visit(tile_loop->body);
    for (int i = 0; i < 6; ++i) {
        DecIndent();
    }
}

SpineEmitCUnit CodeGenCSpine::CompileSpine(const ir::Module & module, const SpineEmitCRequest & request) {
    forward_tensor_exprs_.clear();
    const ir::_LoweredFunc_ * func      = FindForwardFunc(module);
    const ir::_LoweredFunc_ * init_func = FindInitFunc(module);
    PADDLE_ENFORCE_NOT_NULL(func,
                            ::common::errors::InvalidArgument("CodeGenCSpine expects a forward lowered function"));
    const ir::For * tile_loop = OutermostTileLoop(func->body);
    PADDLE_ENFORCE_NOT_NULL(tile_loop, ::common::errors::InvalidArgument("CodeGenCSpine expects a top-level loop"));
    PADDLE_ENFORCE_EQ(tile_loop->is_parallel(), true,
                      ::common::errors::InvalidArgument("CodeGenCSpine expects a parallel top-level loop"));

    argument_slots_  = request.argument_slots;
    arch_            = SpeKernelTarget(request.arch, request.kernel_capabilities);
    const SpeKernelTarget init_target(request.init_arch.value_or(HostArch(request.arch)));
    unary_config_id_ = 0;
    emitted_epilogue_names_.clear();
    emitted_memrefs_.clear();
    memref_local_names_.clear();
    memref_scope_depth_ = 0;
    group_dump_plan_    = request.group_dump_plan;
    tile_loop_var_name_.clear();
    operator_sites_.clear();
    emitted_operator_sites_.clear();
    prepare_memref_names_.clear();
    const std::string           hex = HexId(request.region_id);
    // Reject malformed plans before generating any allocation or pointer access.
    // Count validation precedes coverage checks so a corrupt count cannot request
    // a huge validation container. Slots are stored only for actual planned views.
    std::unordered_set<int64_t> allocation_ids{ kConstantPointerTable, kIntermediatePointerTable,
                                                kContribOperatorCtxTable, kContribOperatorWorkspace };
    const auto                  validate_allocations = [&](const auto & blocks, int64_t count) {
        PADDLE_ENFORCE_EQ(count >= 0 &&
                                               static_cast<uint64_t>(count) <= std::numeric_limits<int64_t>::max() / sizeof(void *) &&
                                               static_cast<uint64_t>(count) <= std::numeric_limits<size_t>::max() / sizeof(void *),
                                           true, ::common::errors::InvalidArgument("invalid pointer table capacity"));
        std::unordered_set<int64_t> indices;
        for (const auto & block : blocks) {
            PADDLE_ENFORCE_EQ(block.id >= 0 && allocation_ids.insert(block.id).second, true,
                                               ::common::errors::InvalidArgument("conflicting arena or pointer table allocation id"));
            PADDLE_ENFORCE_EQ(block.tensors.empty(), false,
                                               ::common::errors::InvalidArgument("arena allocation has no planned views"));
            PADDLE_ENFORCE_GT(block.size, 0L, ::common::errors::InvalidArgument("non-positive arena capacity"));
            for (const auto & tensor : block.tensors) {
                PADDLE_ENFORCE_EQ(tensor.buffer_index >= 0 && tensor.buffer_index < count && tensor.offset >= 0 &&
                                                       tensor.offset <= block.size && tensor.size >= 0 &&
                                                       tensor.size <= block.size - tensor.offset,
                                                   true, ::common::errors::InvalidArgument("invalid planned arena view"));
                PADDLE_ENFORCE_EQ(indices.insert(tensor.buffer_index).second, true,
                                                   ::common::errors::InvalidArgument("duplicate pointer table index"));
            }
        }
        PADDLE_ENFORCE_EQ(static_cast<uint64_t>(indices.size()), static_cast<uint64_t>(count),
                                           ::common::errors::InvalidArgument("incomplete pointer table bindings"));
    };
    validate_allocations(request.constant_allocation_blocks, request.constant_count);
    validate_allocations(request.allocation_blocks, request.intermediate_count);

    // A pack may read a complete zero row when padding. The second input
    // extent is usually constant K, but a KN pack uses the active column tile
    // there. Bound that dynamic extent by the statically allocated packed
    // capacity, with perm_outer selecting its second-source-axis block count.
    int64_t    max_pack_k  = 1;
    const auto pack_teller = [](const ir::Expr * x) {
        const auto * call = x->As<ir::Call>();
        return call != nullptr && call->name == "spe_pack_v2";
    };
    const auto absorb_pack_k = [&](const std::set<ir::Expr> & nodes) {
        for (const auto & node : nodes) {
            const auto * call = node.As<ir::Call>();
            PADDLE_ENFORCE_NE(call, nullptr,
                              ::common::errors::InvalidArgument("spe_pack_v2 collector hit a non-Call node"));
            PADDLE_ENFORCE_GT(call->read_args.size(), 4UL,
                              ::common::errors::InvalidArgument("spe_pack_v2 call has too few read_args"));
            const auto * in_size = call->read_args[4].As<ir::Call>();
            PADDLE_ENFORCE_NE(in_size, nullptr, ::common::errors::InvalidArgument("spe_pack_v2 in_size is not an array"));
            PADDLE_ENFORCE_EQ(in_size->name, std::string("spe_array"),
                              ::common::errors::InvalidArgument("spe_pack_v2 in_size is not a spe_array"));
            PADDLE_ENFORCE_GT(in_size->read_args.size(), 1UL,
                              ::common::errors::InvalidArgument("spe_pack_v2 in_size is missing the K extent"));
            const auto * k = in_size->read_args[1].As<ir::IntImm>();
            int64_t capacity = k ? k->value : 0;
            if (!k) {
                PADDLE_ENFORCE_GT(call->read_args.size(), 5UL,
                                  ::common::errors::InvalidArgument("spe_pack_v2 is missing output capacity"));
                const auto * out_size = call->read_args[5].As<ir::Call>();
                PADDLE_ENFORCE_EQ(out_size && out_size->name == "spe_array" && out_size->read_args.size() == 2, true,
                                  ::common::errors::InvalidArgument("spe_pack_v2 output capacity must be a two-element array"));
                const auto outer_attr = call->attrs.find("spe.perm_outer");
                const auto block_attr = call->attrs.find("spe.kb");
                PADDLE_ENFORCE_EQ(outer_attr != call->attrs.end() && block_attr != call->attrs.end(), true,
                                  ::common::errors::InvalidArgument("dynamic spe_pack_v2 extent requires explicit block geometry"));
                const auto outer = std::get<int>(outer_attr->second);
                const auto block = std::get<int>(block_attr->second);
                PADDLE_ENFORCE_EQ((outer == 0 || outer == 1) && block > 0, true,
                                  ::common::errors::InvalidArgument("invalid spe_pack_v2 block geometry"));
                const auto * count = out_size->read_args[outer ? 0 : 1].As<ir::IntImm>();
                PADDLE_ENFORCE_EQ(count && count->value > 0 && count->value <= std::numeric_limits<int64_t>::max() / block, true,
                                  ::common::errors::InvalidArgument("spe_pack_v2 second-axis capacity must be static, positive and nonoverflowing"));
                capacity = count->value * block;
            }
            PADDLE_ENFORCE_EQ(capacity > 0 && static_cast<uint64_t>(capacity) <= std::numeric_limits<size_t>::max() / sizeof(uint16_t), true,
                              ::common::errors::InvalidArgument("spe_pack_v2 pad byte capacity overflows"));
            max_pack_k = std::max(max_pack_k, capacity);
        }
    };
    for (const auto & fn : module.functions()) {
        if (fn->body.defined()) {
            absorb_pack_k(ir::ir_utils::CollectIRNodes(fn->body, pack_teller));
        }
        if (fn->body_block.defined()) {
            absorb_pack_k(ir::ir_utils::CollectIRNodes(fn->body_block, pack_teller));
        }
    }

    // The fill-value constants: one static constant per (value, dtype) the
    // region's spe_fill_n value tokens reference. Collected up front so the
    // declarations land in the prologue next to kSpinePackPadZero and the
    // expression rendering can hand out stable addresses.
    fill_values_.clear();
    const auto fill_value_teller = [](const ir::Expr * x) {
        const auto * call = x->As<ir::Call>();
        return call != nullptr && call->name == "spe_fill_value";
    };
    const auto absorb_fill_value = [&](const std::set<ir::Expr> & nodes) {
        for (const auto & node : nodes) {
            const auto * call = node.As<ir::Call>();
            PADDLE_ENFORCE_NE(call, nullptr,
                              ::common::errors::InvalidArgument("fill-value collector hit a non-Call node"));
            const auto value_it = call->attrs.find("spe.fill_value");
            const auto dtype_it = call->attrs.find("spe.dtype");
            PADDLE_ENFORCE_NE(value_it, call->attrs.end(),
                              ::common::errors::InvalidArgument("spe_fill_value is missing spe.fill_value"));
            PADDLE_ENFORCE_NE(dtype_it, call->attrs.end(),
                              ::common::errors::InvalidArgument("spe_fill_value is missing spe.dtype"));
            PADDLE_ENFORCE_EQ(std::holds_alternative<float>(value_it->second), true,
                              ::common::errors::InvalidArgument("spe_fill_value value must be a float attr"));
            PADDLE_ENFORCE_EQ(std::holds_alternative<std::string>(dtype_it->second), true,
                              ::common::errors::InvalidArgument("spe_fill_value dtype must be a string attr"));
            fill_values_.emplace(
                std::make_pair(std::get<float>(value_it->second), std::get<std::string>(dtype_it->second)),
                fill_values_.size());
        }
    };
    for (const auto & fn : module.functions()) {
        if (fn->body.defined()) {
            absorb_fill_value(ir::ir_utils::CollectIRNodes(fn->body, fill_value_teller));
        }
        if (fn->body_block.defined()) {
            absorb_fill_value(ir::ir_utils::CollectIRNodes(fn->body_block, fill_value_teller));
        }
    }

    // Collect the kernels this region actually dispatches to, so the generated
    // source declares only those (in the namespace the selector resolved them
    // to) instead of the whole kernel ABI. Init-side weight packs select against
    // the host-safe arch (scalar/rvv), forward tiles against the real core arch.
    const auto spe_teller = [](const ir::Expr * x) {
        const auto * call = x->As<ir::Call>();
        return call != nullptr && call->attrs.count("spe.kernel") != 0;
    };
    std::vector<SpeKernelEmitCUse> uses;
    const auto                     collect_uses = [&](const std::set<ir::Expr> & nodes, SpeKernelTarget sel_arch) {
        for (const auto & node : nodes) {
            const auto *      call       = node.As<ir::Call>();
            const std::string name_space = SpeStringAttr(call, "spe.name_space", "");
            const std::string func_name  = SpeStringAttr(call, "spe.kernel", "");
            const KernelAbi * abi        = GetKernelAbi(name_space, func_name);
            PADDLE_ENFORCE_NOT_NULL(abi, ::common::errors::InvalidArgument("SPE call is not registered"));
            uses.push_back({ abi->selector(sel_arch, call), func_name });
        }
    };
    if (init_func != nullptr && init_func->body_block.defined()) {
        collect_uses(ir::ir_utils::CollectIRNodes(init_func->body_block, spe_teller), init_target);
    }
    for (const auto & fn : module.functions()) {
        if (fn->name == "spine_init") {
            continue;
        }
        if (fn->body.defined()) {
            collect_uses(ir::ir_utils::CollectIRNodes(fn->body, spe_teller), arch_);
        }
        if (fn->body_block.defined()) {
            collect_uses(ir::ir_utils::CollectIRNodes(fn->body_block, spe_teller), arch_);
        }
    }

    std::map<std::string, const hlir::framework::OperatorCallSpec *> operator_uses;
    const auto                                                       operator_teller = [](const ir::Expr * expression) {
        const auto * call = expression->As<ir::Call>();
        return call && call->name == "spine.operator_call";
    };
    for (const auto & fn : module.functions()) {
        const auto collect_operators = [&](const std::set<ir::Expr> & nodes) {
            PADDLE_ENFORCE_EQ(fn->name != "spine_init" || nodes.empty(), true,
                              ::common::errors::InvalidArgument("whole operators cannot execute during module init"));
            for (const auto & node : nodes) {
                const auto &      spec       = hlir::framework::ValidateOperatorCall(*node.As<ir::Call>());
                const std::string symbol     = std::string(spec.name_space) + "::" + spec.func_name;
                const auto [entry, inserted] = operator_uses.emplace(symbol, &spec);
                PADDLE_ENFORCE_EQ(inserted || entry->second->abi_version == spec.abi_version, true,
                                  ::common::errors::InvalidArgument("conflicting whole-operator declarations"));
            }
        };
        if (fn->body.defined()) {
            collect_operators(ir::ir_utils::CollectIRNodes(fn->body, operator_teller));
        }
        if (fn->body_block.defined()) {
            collect_operators(ir::ir_utils::CollectIRNodes(fn->body_block, operator_teller));
        }
    }
    // Whole-operator call sites, indexed by the lowering-assigned ordinal. The
    // search is confined to `func` -- the one forward function this codegen emits
    // (see FindForwardFunc) -- and to its expr-form body, which is the only form
    // the emitter prints. ConvertStmtBlockToExprBlock reuses the same ir::Call
    // nodes, so the declaration collection above sees exactly these sites.
    //
    // A site's ordinal is its identity: the generated unit indexes the context
    // table, names the Forward local and sizes the table from it, so duplicates
    // and holes are rejected here, before any of that is emitted.
    if (func->body.defined()) {
        for (const auto & node : ir::ir_utils::CollectIRNodes(func->body, operator_teller)) {
            const auto * call    = node.As<ir::Call>();
            const auto * slot    = call->read_args[1].As<ir::Call>();
            const auto * ordinal = slot->read_args[0].As<ir::IntImm>();
            PADDLE_ENFORCE_NOT_NULL(ordinal, ::common::errors::InvalidArgument("operator site ordinal is not an imm"));
            PADDLE_ENFORCE_LT(ordinal->value, kMaxOperatorSites,
                              ::common::errors::InvalidArgument("operator site ordinal {} exceeds the supported "
                                                                "range",
                                                                ordinal->value));
            if (operator_sites_.size() <= static_cast<size_t>(ordinal->value)) {
                operator_sites_.resize(static_cast<size_t>(ordinal->value) + 1, nullptr);
            }
            PADDLE_ENFORCE_EQ(operator_sites_[static_cast<size_t>(ordinal->value)] == nullptr, true,
                              ::common::errors::InvalidArgument("duplicate whole-operator site ordinal {}",
                                                                ordinal->value));
            operator_sites_[static_cast<size_t>(ordinal->value)] = call;
        }
    }
    for (size_t site = 0; site < operator_sites_.size(); ++site) {
        PADDLE_ENFORCE_NOT_NULL(operator_sites_[site],
                                ::common::errors::InvalidArgument("whole-operator site ordinal {} is missing; the "
                                                                  "ordinals must be dense from zero",
                                                                  site));
    }
    const int64_t operator_site_count = static_cast<int64_t>(operator_sites_.size());

    str_.clear();
    str_ +=
        "#include <array>\n#include <cmath>\n#include <cstddef>\n#include <cstdint>\n#include <cstdlib>\n#include "
        "<cstring>\n"
        "#include <type_traits>\n#include <limits>\n#include <vector>\n"
        "#include \"spe_kernel_data_types.h\"\n#include \"spe_kernel_op_types.h\"\n#include \"spe_kernel_decl.h\"\n"
        "#include \"spert.hpp\"\n"
        "#include \"spacemit_epc_core.h\"\n"
        "using namespace mlir::speir::spekernel;\n\n";
    // Kernel declarations are emitted on demand (see spe_kernel_emitc_prologue):
    // only the kernels this region dispatches to, in the namespace the selector
    // resolved them to. The generated source therefore only depends on
    // the kernel/Spert type headers and the shared runtime context header.
    str_ += SpeKernelEmitCDecls(uses);
    if (!operator_uses.empty()) {
        // DLDataType / DLTensor come from spacemit_ep_core.h via the shared context header
        // the generated unit includes, exactly as spacemit_core's own
        // translation units do. Only the declarations of the operators this
        // region actually calls are inlined, each in its registered namespace.
        // Both entry points of each operator this region calls: Prepare, which the
        // generated ForwardPrepare runs once on the host, and Forward, which every
        // launch worker runs with the prepared context.
        for (const auto & [symbol, spec] : operator_uses) {
            str_ += std::string("namespace ") + spec->name_space + " {\nint32_t " + spec->prepare_name +
                    "(mlir::speir::SpineCompilerRuntimeContext*, int64_t, const DLTensor*, int64_t, const "
                    "DLTensor*, int64_t, const char*);\nvoid " +
                    spec->func_name +
                    "(spert::Context*, void*, const DLTensor*, int64_t, const DLTensor*, int64_t);\n}\n";
        }
    }
    str_ += "\n";
    str_ +=
        "template <typename A, typename B> constexpr std::common_type_t<A, B> cinn_min(A a, B b) { "
        "using R = std::common_type_t<A, B>; return static_cast<R>(a) < static_cast<R>(b) ? "
        "static_cast<R>(a) : static_cast<R>(b); }\n";
    str_ +=
        "template <typename A, typename B> constexpr std::common_type_t<A, B> cinn_max(A a, B b) { "
        "using R = std::common_type_t<A, B>; return static_cast<R>(a) > static_cast<R>(b) ? "
        "static_cast<R>(a) : static_cast<R>(b); }\n\n";
    // Host hooks, including allocation, travel through the shared context:
    // RTLD_LOCAL JIT objects must not resolve executor symbols by name.
    // SpineTemp / MakeSpineUnaryConfig are defined by the same shared header;
    // they are called fully qualified so the generated unit does not depend on
    // a using-directive for their names to resolve.
    // spe_pack dereferences its trailing `pad_raw` pointer unconditionally to
    // read the pad value, so it must never be nullptr even when the im2col feed
    // already zero-pads and the tail-pad branch is never taken. The M-tail path
    // reads a pad row as a FULL in_size1-wide row: _spe_pack_x16_m16n8_inner0_
    // outer0_p1 walks 128 B per 64-channel block past the row pointer, so a
    // single scalar would be read out of bounds (saturating packed fp16 A to
    // ±65504). A zero-fill buffer sized to the region's largest pack K keeps
    // every pad read inside a legal, all-zero row. Stored as uint16_t (the fp16
    // bit width) rather than `_spe_fp16_` so the zero-initializer works on both
    // the rv64 `_Float16` alias and the x86 struct (whose default ctor is
    // explicit); all pad consumers reinterpret_cast the pointer anyway, and a
    // zero-initialized array lands in .bss costing no image size.
    //
    // `static`, so each source that includes this header owns its own copy.
    // These are the only definitions the two sources share, and they must not be
    // resolved across them: a fill value's type is not trivially constructible,
    // so an `inline` variable here would need dynamic initialization and the
    // generated DSOs -- which the host dlopen's, several of them into one
    // process -- would then read it through the GOT during their own init. They
    // would also collide: the names carry no region id, so two regions with
    // different fill values would share whichever definition was loaded first.
    str_ += "static std::uint16_t kSpinePackPadZero[" + std::to_string(max_pack_k) + "] = {};\n";
    for (const auto & [key, index] : fill_values_) {
        str_ += "static const " + key.second + " kSpineFillVal_" + std::to_string(index) + " = " +
                FloatLiteral(key.first, key.second) + ";\n";
    }
    str_ += "\n";
    const std::string context_type = "mlir::speir::SpineCompilerRuntimeContext";
    const std::string abi          = "mlir::speir::kSpineCompilerRuntimeABIVersion";
    str_ += "static_assert(" + abi + " == " + std::to_string(request.abi_version) +
            ", \"generated TileCompiler ABI version mismatch\");\n\n";
    // The header is named here because both sources include it by name, so
    // whatever writes the files has to write it under exactly this one.
    SpineEmitCUnit unit;
    unit.header_name = "spine_tile_compiler_" + hex + ".h";
    unit.header      = str_;
    str_.clear();
    const auto runtime_check =
        "auto* runtime = static_cast<" + context_type +
        "*>(context);\n"
        "if (runtime == nullptr || runtime->abi_version != " +
        abi + " || runtime->struct_size != sizeof(" + context_type +
        ") || runtime->executor_handle == 0 || "
        "runtime->alloc_with_id_fn == nullptr || runtime->free_with_id_fn == nullptr || "
        "runtime->alloc_fn == nullptr || runtime->free_fn == nullptr) return -1;\n";
    const auto invalidate_table = [&](const std::string & name) {
        str_ += "runtime->" + name + " = nullptr; runtime->" + name + "_count = 0;\n";
    };
    const auto publish_table = [&](const std::string & name, int64_t count) {
        str_ += "runtime->" + name + " = " + name + "; runtime->" + name + "_count = " + std::to_string(count) + ";\n";
    };
    const auto table_check = [&](const std::string & name, int64_t count) {
        str_ += "if (runtime->" + name + "_count != " + std::to_string(count) + " || (runtime->" + name +
                " == nullptr) != " + (count == 0 ? "true" : "false") + ") return -1;\n";
    };
    const auto emit_allocations = [&](const auto & blocks, const std::string & name, int64_t count, int64_t table_id) {
        str_ += "void** " + name + " = nullptr;\n";
        if (count != 0) {
            // Check the target's pointer size too, even if codegen runs on a
            // different architecture. Only the JIT computes the table byte size.
            str_ += "static_assert(" + std::to_string(count) +
                    "ULL <= "
                    "static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / sizeof(void*) && " +
                    std::to_string(count) + "ULL <= std::numeric_limits<size_t>::max() / sizeof(void*));\n";
            str_ += name + " = static_cast<void**>(runtime->alloc_with_id_fn(runtime->executor_handle, " +
                    std::to_string(table_id) + ", " + std::to_string(count) +
                    "LL * sizeof(void*), 0));\n"
                    "if (" +
                    name + " == nullptr) return -2;\n";
        }
        for (const auto & block : blocks) {
            str_ += "void* buffer" + std::to_string(block.id) +
                    " = runtime->alloc_with_id_fn(runtime->executor_handle, " + std::to_string(block.id) + ", " +
                    std::to_string(block.size) + ", 0);\nif (buffer" + std::to_string(block.id) +
                    " == nullptr) return -2;\n";
            for (const auto & tensor : block.tensors) {
                str_ += name + "[" + std::to_string(tensor.buffer_index) + "] = static_cast<unsigned char*>(buffer" +
                        std::to_string(block.id) + ") + " + std::to_string(tensor.offset) + ";\n";
            }
        }
    };
    // --- the Init source: the constant arena's packing, and nothing else ---
    str_ += "#include \"" + unit.header_name + "\"\n\n";
    str_ += "extern \"C\" int SpineTileCompilerInit_" + hex +
            "(void* context, const void* const* weights, int64_t weight_count) {\ntry {\n" + runtime_check +
            "if (weight_count != " + std::to_string(request.initializer_tensor_count) +
            " || (weight_count != 0 && weights == nullptr)) return -1;\n";
    // Release the previous generation's whole-operator contexts before the table
    // that points at them is replaced. Each slot owns one final raw block;
    // serialized Prepare may transactionally replace an undersized block, while
    // Forward only reads metadata. Executor teardown tracks the blocks as a fallback, but
    // it is not the owner -- a dynamic-shape model re-Dispatches per shape, so
    // relying on teardown would accumulate one context per site per generation.
    str_ +=
        "if (runtime->contrib_operator_ctx_count != 0 && runtime->contrib_operator_ctx != nullptr) {\n"
        "for (int64_t site = 0; site < runtime->contrib_operator_ctx_count; ++site) {\n"
        "if (runtime->contrib_operator_ctx[site] != nullptr) {\n"
        "runtime->free_fn(runtime->executor_handle, runtime->contrib_operator_ctx[site], 0);\n"
        "}\n"
        "}\n"
        "}\n";
    invalidate_table("constant_buffer");
    invalidate_table("intermediate_buffer");
    invalidate_table("contrib_operator_ctx");
    emit_allocations(request.constant_allocation_blocks, "constant_buffer", request.constant_count,
                     kConstantPointerTable);
    // One slot per whole-operator call site. The table itself is executor-owned
    // and id-keyed like the two above; the contexts the slots point at are the
    // operators' own raw blocks (see the alloc_fn/free_fn contract). Zeroing is
    // explicit: AllocateData does not clear, and a reused id hands back the
    // previous generation's memory.
    str_ += "void** contrib_operator_ctx = nullptr;\n";
    if (operator_site_count != 0) {
        str_ += "static_assert(" + std::to_string(operator_site_count) +
                "ULL <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / sizeof(void*) && " +
                std::to_string(operator_site_count) + "ULL <= std::numeric_limits<size_t>::max() / sizeof(void*));\n";
        str_ += "contrib_operator_ctx = static_cast<void**>(runtime->alloc_with_id_fn(runtime->executor_handle, " +
                std::to_string(kContribOperatorCtxTable) + ", " + std::to_string(operator_site_count) +
                "LL * sizeof(void*), 0));\n"
                "if (contrib_operator_ctx == nullptr) return -2;\n";
        str_ += "for (int64_t site = 0; site < " + std::to_string(operator_site_count) +
                "; ++site) { contrib_operator_ctx[site] = nullptr; }\n";
    }
    // Constant-folded init ops use the same structural renderer as forward
    // calls. Lowering owns the complete ordered ABI in read_args; init codegen
    // only binds tensor tokens to weights[] and the freshly allocated output.
    const auto init_pack_calls = CollectInitSpeCalls(init_func);
    ValidateInitSourceCompletion(init_pack_calls, request);
    std::size_t init_output_count = 0;
    for (const auto & init_call : init_pack_calls) {
        init_output_count += InitWrites(*init_call.call).size();
    }
    PADDLE_ENFORCE_EQ(
        init_output_count, request.init_pack_bindings.size(),
        ::common::errors::InvalidArgument("spine_init has {} outputs but the host provided {} bindings",
                                          init_output_count, request.init_pack_bindings.size()));
    // Init weight packing runs on the host (GP) cores, not the CC cores the
    // forward tiles execute on, so it must not select ime1/ime2 kernels. Select
    // init-side kernels against a host-safe arch (scalar/rvv only).
    const SpeKernelTarget saved_arch = arch_;
    arch_                     = init_target;
    init_tensor_exprs_.clear();
    std::size_t binding_index = 0;
    for (const auto & init_call : init_pack_calls) {
        const ir::Call * call = init_call.call;
        const auto outputs = InitWrites(*call);
        std::unordered_map<std::string, std::string> output_tensor_exprs;
        // Bind every destination before inspecting read_args, which also carry
        // the output addresses. Preserve one capacity/token check per output.
        for (std::size_t output_index = 0; output_index < outputs.size(); ++output_index) {
            const auto * output = outputs[output_index];
            const auto & binding = request.init_pack_bindings[binding_index + output_index];
            PADDLE_ENFORCE_EQ(output->buffer.defined(), true,
                              ::common::errors::InvalidArgument("init SPE output has no buffer"));
            const std::string output_token = CanonicalTensorToken(*output);
            PADDLE_ENFORCE_EQ(output_token, binding.output_name,
                              ::common::errors::InvalidArgument(
                                  "spine_init binding {} output token {} does not match call output token {}",
                                  binding_index + output_index, binding.output_name, output_token));
            PADDLE_ENFORCE_GE(binding.capacity_bytes, output->buffer->numel() * output->buffer->dtype.bytes(),
                              ::common::errors::InvalidArgument("init call exceeds planned buffer capacity"));
            PADDLE_ENFORCE_EQ(binding.constant_index >= 0 && binding.constant_index < request.constant_count, true,
                              ::common::errors::InvalidArgument("spine_init output constant index is out of range"));
            const std::string expression = "constant_buffer[" + std::to_string(binding.constant_index) + "]";
            for (const auto & token : { output->name, output->buffer->name }) {
                const auto [existing, inserted] = output_tensor_exprs.emplace(token, expression);
                PADDLE_ENFORCE_EQ(inserted || existing->second == expression, true,
                                  ::common::errors::InvalidArgument("spine_init tensor has conflicting bindings"));
            }
        }
        // Validate each binding's complete source list independently. Sharing a
        // call must not let one output's list hide another's missing source.
        for (std::size_t output_index = 0; output_index < outputs.size(); ++output_index) {
            const auto & binding = request.init_pack_bindings[binding_index + output_index];
            auto call_tensor_exprs = output_tensor_exprs;
            auto bind_call_tensor = [&](const std::string & token, const std::string & expression) {
                const auto [existing, inserted] = call_tensor_exprs.emplace(token, expression);
                PADDLE_ENFORCE_EQ(inserted || existing->second == expression, true,
                                  ::common::errors::InvalidArgument("spine_init tensor has conflicting bindings"));
            };
            for (const auto & source : binding.sources) {
                PADDLE_ENFORCE_GE(source.read_arg_index, 0L,
                                  ::common::errors::InvalidArgument("spine_init source has no read index"));
                PADDLE_ENFORCE_LT(static_cast<size_t>(source.read_arg_index), call->read_args.size(),
                                  ::common::errors::InvalidArgument("spine_init source read index is out of range"));
                PADDLE_ENFORCE_EQ((source.external_index >= 0) != (source.constant_index >= 0), true,
                                  ::common::errors::InvalidArgument("spine_init source must have exactly one binding"));
                if (source.constant_index >= 0) {
                    PADDLE_ENFORCE_LT(
                        source.constant_index, request.constant_count,
                        ::common::errors::InvalidArgument("spine_init source constant index is out of range"));
                } else {
                    PADDLE_ENFORCE_LT(source.external_index, request.initializer_tensor_count,
                                      ::common::errors::InvalidArgument("spine_init source initializer is out of range"));
                }
                const std::string expression =
                    source.external_index >= 0 ?
                        "const_cast<void*>(weights[" + std::to_string(source.external_index) + "])" :
                        "constant_buffer[" + std::to_string(source.constant_index) + "]";
                bool matched = false;
                for (const auto * tensor : InitReadTensors(call->read_args[source.read_arg_index])) {
                    if (CanonicalTensorToken(*tensor) != source.tensor_name) {
                        continue;
                    }
                    bind_call_tensor(tensor->name, expression);
                    if (tensor->buffer.defined()) {
                        bind_call_tensor(tensor->buffer->name, expression);
                    }
                    matched = true;
                }
                PADDLE_ENFORCE_EQ(matched, true,
                                  ::common::errors::InvalidArgument("spine_init source tensor token mismatch"));
            }
            for (const auto & read : call->read_args) {
                for (const auto * tensor : InitReadTensors(read)) {
                    // An output alias may spell its tensor differently while sharing
                    // the destination buffer; every other dependency needs a source.
                    const auto found = call_tensor_exprs.find(tensor->name);
                    const auto buffer =
                        tensor->buffer.defined() ? call_tensor_exprs.find(tensor->buffer->name) : call_tensor_exprs.end();
                    PADDLE_ENFORCE_EQ(found != call_tensor_exprs.end() || buffer != call_tensor_exprs.end(), true,
                                      ::common::errors::InvalidArgument("spine_init tensor read has no source binding"));
                }
            }
            for (const auto & [token, expression] : call_tensor_exprs) {
                const auto [existing, inserted] = init_tensor_exprs_.emplace(token, expression);
                PADDLE_ENFORCE_EQ(inserted || existing->second == expression, true,
                                  ::common::errors::InvalidArgument(
                                      "spine_init tensor {} has conflicting source/output bindings", token));
            }
        }
        binding_index += outputs.size();
    }
    if (init_func != nullptr) {
        // Preparation groups express completion boundaries, not runtime loops.
        // CollectInitSpeCalls already checked the current structured IR above.
        std::vector<ir::stmt::StmtRef> statements;
        for (const auto & statement : init_func->body_block->stmts()) {
            if (statement.isa<ir::stmt::Schedule>()) {
                const auto & body = statement.as<ir::stmt::Schedule>()->body()->stmts();
                statements.insert(statements.end(), body.begin(), body.end());
            } else statements.push_back(statement);
        }
        VisitBlock(ir::stmt::BlockRef(statements));
    }
    str_ += "\n";
    init_tensor_exprs_.clear();
    arch_ = saved_arch;
    publish_table("constant_buffer", request.constant_count);
    publish_table("contrib_operator_ctx", operator_site_count);
    str_ += "return 0; } catch (...) { return -8; } }\n";
    unit.init_source = str_;

    // --- the Forward sources: everything a launch needs, and nothing Init owns ---
    str_.clear();
    str_ += "#include \"" + unit.header_name + "\"\n\n";
    // The ABI stamp lives in the Forward source, not in the shared header: it
    // must exist exactly once in the DSO a loader opens, and a plain `inline`
    // definition in the header would be emitted only if something odr-used it --
    // which nothing does, because the check below is a static_assert. The Init
    // source carries no stamp: nothing ever asks it for one, and in the split
    // layout its DSO is a compile-time artifact that no loader opens.
    str_ += "extern \"C\" uint32_t SpineTileCompilerABIVersion_" + hex + "() { return " + abi + "; }\n\n";
    str_ += "extern \"C\" int SpineTileCompilerForwardPrepare_" + hex + "(void* context) {\ntry {\n" + runtime_check;
    invalidate_table("intermediate_buffer");
    table_check("constant_buffer", request.constant_count);
    emit_allocations(request.allocation_blocks, "intermediate_buffer", request.intermediate_count,
                     kIntermediatePointerTable);
    publish_table("intermediate_buffer", request.intermediate_count);
    // The context table comes from Init, and every site's Prepare runs here, once,
    // on the host thread and before any launch. A site that reports failure makes
    // this entry point fail, so the host never reaches a launch with a half-built
    // context set.
    table_check("contrib_operator_ctx", operator_site_count);
    if (!operator_sites_.empty()) {
        // Prepare every whole-operator site to allocate its metadata and record
        // its aligned per-worker scratch demand, then allocate and bind one
        // shared per-worker workspace sized to the maximum across all sites.
        for (const auto * site : operator_sites_) {
            EmitOperatorPrepare(site);
        }
        str_ += "if (const int32_t bind_status = mlir::speir::speoperator::BindContribOperatorWorkspace(runtime, " +
                std::to_string(kContribOperatorWorkspace) + "ll); bind_status != 0) return bind_status;\n";
    }
    str_ += "return 0; } catch (...) { return -8; } }\n\n";
    str_ += "extern \"C\" int SpineTileCompilerForward_" + hex +
            "(void* context, const void* const* inputs, int64_t input_count, "
            "void* const* outputs, int64_t output_count) {\ntry {\n" +
            runtime_check +
            "if (runtime->stream == nullptr || runtime->launch_future == nullptr || "
            "runtime->num_threads != " +
            std::to_string(request.grid_size) + " || input_count != " + std::to_string(request.input_tensor_count) +
            " || output_count != " + std::to_string(request.output_tensor_count) +
            " || (input_count != 0 && inputs == nullptr) || (output_count != 0 && outputs == nullptr)) return -1;\n";
    table_check("constant_buffer", request.constant_count);
    table_check("intermediate_buffer", request.intermediate_count);
    table_check("contrib_operator_ctx", operator_site_count);
    // A slot is null only when a Prepare has not run or has failed; the host
    // refuses to launch in that case, but the check keeps "never hand a null
    // context to an operator" an invariant of the generated code rather than an
    // inference about host state. The locals are captured by value, exactly like
    // the two table addresses.
    for (size_t site = 0; site < operator_sites_.size(); ++site) {
        const std::string index = std::to_string(site);
        str_ += "if (runtime->contrib_operator_ctx[" + index + "] == nullptr) return -1;\n";
        str_ += "void* operator_ctx_" + index + " = runtime->contrib_operator_ctx[" + index + "];\n";
    }
    str_ +=
        "void* const* constant_buffer = runtime->constant_buffer;\n"
        "void* const* intermediate_buffer = runtime->intermediate_buffer;\n";
    // Build the slot -> reference-expression map instead of materializing a
    // stack `buffers[]` array that the launch lambda would then capture by
    // value. Constant/intermediate slots resolve through two executor-owned
    // pointer tables; the lambda captures their addresses, not their contents.
    // Input/output slots resolve to the Forward arguments captured by value.
    // Later entries win, matching the old overwrite order: input/output override any internal buffer a slot
    // may also belong to, and boundary aliases override everything.
    slot_refs_.clear();
    const auto bind_arena_slots = [&](const auto & blocks, const std::string & array_name) {
        for (const auto & block : blocks) {
            for (const auto & tensor : block.tensors) {
                if (tensor.tensor_slot < 0) {
                    continue;  // Init-only temporary.
                }
                slot_refs_[tensor.tensor_slot] = array_name + "[" + std::to_string(tensor.buffer_index) + "]";
            }
        }
    };
    bind_arena_slots(request.constant_allocation_blocks, "constant_buffer");
    bind_arena_slots(request.allocation_blocks, "intermediate_buffer");
    for (const auto & binding : request.input_bindings) {
        slot_refs_[binding.tensor_slot] = "const_cast<void*>(inputs[" + std::to_string(binding.external_index) + "])";
    }
    for (const auto & binding : request.output_bindings) {
        slot_refs_[binding.tensor_slot] = "outputs[" + std::to_string(binding.external_index) + "]";
    }
    for (const auto & alias : request.boundary_alias_bindings) {
        const std::string base        = alias.is_input ?
                                            "const_cast<void*>(inputs[" + std::to_string(alias.external_index) + "])" :
                                            "outputs[" + std::to_string(alias.external_index) + "]";
        slot_refs_[alias.tensor_slot] = "static_cast<unsigned char*>(" + base + ") + " + std::to_string(alias.offset);
    }
    std::string operator_ctx_captures;
    for (size_t site = 0; site < operator_sites_.size(); ++site) {
        operator_ctx_captures += ", operator_ctx_" + std::to_string(site);
    }
    const bool instrumentation = request.enable_group_profiling || request.enable_group_dump;
    if (instrumentation) {
        str_ +=
            "const auto executor_handle = runtime->executor_handle;\n"
            "const auto profile_group_fn = runtime->profile_group_fn;\n"
            "const auto dump_tensor_fn = runtime->dump_tensor_fn;\n";
    }
    str_ +=
        "auto* stream = static_cast<spert::Stream*>(runtime->stream); auto* future = "
        "static_cast<spert::Future*>(runtime->launch_future);\n"
        "if (!stream->valid()) return -1; *future = stream->launch(spert::Grid(" +
        std::to_string(request.grid_size) + "), [inputs, outputs, constant_buffer, intermediate_buffer" +
        (instrumentation ? ", executor_handle, profile_group_fn, dump_tensor_fn" : "") + operator_ctx_captures +
        "](spert::Context* ctx) {\n";
    Visit(func);
    // Every site collected from the Forward bodies must have been emitted exactly
    // once: a missing site would leave a slot that no Prepare ever fills.
    PADDLE_ENFORCE_EQ(emitted_operator_sites_.size(), operator_sites_.size(),
                      ::common::errors::InvalidArgument("whole-operator sites were not all emitted"));
    forward_tensor_exprs_.clear();
    str_ += "\n}); return future->valid() ? 0 : -7; } catch (...) { return -8; } }\n";
    argument_slots_.clear();
    unit.forward_source = str_;
    return unit;
}

void CodeGenCSpine::Visit(const ir::Call * op) {
    if (op->name.compare(0, 6, "spine.") == 0) {
        EmitOperatorExpression(op);
        return;
    }
    if (op->name == "spert_sync") {
        // Statement-level intrinsic; CodeGenC's Block visitor appends the ';'.
        str_ += "ctx->sync()";
        return;
    }
    if (op->name == "spe_profile_group") {
        // Group profiling: EVERY tile stamps its own begin/end through the host
        // hook passed on the runtime struct, with its tile id (the tile loop
        // variable, bound to ctx->program_id(0)) routing the event into the
        // profile's per-thread lane. No tile-0 guard — the stamps measure each
        // tile's own body time.
        PADDLE_ENFORCE_EQ(op->read_args.size(), 3UL,
                          ::common::errors::InvalidArgument("spe_profile_group takes (group_id, tid, is_begin)"));
        str_ += "profile_group_fn(executor_handle, ";
        IrPrinter::Visit(op->read_args[0]);
        str_ += ", ";
        IrPrinter::Visit(op->read_args[1]);
        str_ += ", ";
        IrPrinter::Visit(op->read_args[2]);
        str_ += ");";
        return;
    }
    if (op->name == "spe_dump_group") {
        // Group-boundary dump: tile 0 copies each of the group's DDR output
        // tensors to the host after the retiring barrier.
        PADDLE_ENFORCE_EQ(op->read_args.size(), 1UL,
                          ::common::errors::InvalidArgument("spe_dump_group takes (group_id)"));
        const int64_t group_id = op->read_args[0].as_int64();
        str_ += "if (" + tile_loop_var_name_ + " == 0) { ";
        for (const auto & plan : group_dump_plan_) {
            if (plan.group_index != group_id) {
                continue;
            }
            for (const auto & tensor : plan.tensors) {
                const auto ref_it = slot_refs_.find(tensor.tensor_slot);
                if (ref_it == slot_refs_.end()) {
                    continue;
                }
                bool    dense  = true;
                int64_t stride = 1;
                for (std::size_t a = tensor.shape.size(); a-- > 0;) {
                    dense &= tensor.shape[a] == 1 || tensor.strides_elements[a] == stride;
                    stride *= tensor.shape[a];
                }
                std::string pointer = ref_it->second;
                if (!dense) {
                    // Diagnostics retain logical element order without reading
                    // the gaps belonging to other views of the same buffer.
                    str_ += "{ std::vector<unsigned char> dump_bytes(" +
                            std::to_string(tensor.numel * tensor.elem_bytes) +
                            "); "
                            "for (int64_t i = 0; i < " +
                            std::to_string(tensor.numel) + "; ++i) { int64_t remaining = i, physical = 0; ";
                    for (std::size_t a = tensor.shape.size(); a-- > 0;) {
                        str_ += "physical += (remaining % " + std::to_string(tensor.shape[a]) + ") * " +
                                std::to_string(tensor.strides_elements[a]) +
                                "; remaining /= " + std::to_string(tensor.shape[a]) + "; ";
                    }
                    str_ += "std::memcpy(dump_bytes.data() + i * " + std::to_string(tensor.elem_bytes) +
                            ", static_cast<const unsigned char*>(" + pointer + ") + physical * " +
                            std::to_string(tensor.elem_bytes) + ", " + std::to_string(tensor.elem_bytes) + "); } ";
                    pointer = "dump_bytes.data()";
                }
                str_ += "dump_tensor_fn(executor_handle, " + std::to_string(group_id) + ", \"" + tensor.name + "\", " +
                        pointer + ", " + std::to_string(tensor.numel) + ", " + std::to_string(tensor.elem_bytes) +
                        "); ";
                if (!dense) {
                    str_ += "} ";
                }
            }
        }
        str_ += "}";
        return;
    }
    if (op->name == "spe_array") {
        const auto type_it = op->attrs.find("spe.array_element_type");
        PADDLE_ENFORCE_NE(type_it, op->attrs.end(),
                          ::common::errors::InvalidArgument("spe_array is missing element type"));
        PADDLE_ENFORCE_EQ(std::holds_alternative<std::string>(type_it->second), true,
                          ::common::errors::InvalidArgument("spe_array element type must be a string"));
        const std::string element_type = std::get<std::string>(type_it->second);
        // Three renderings, all materialising the array temporary and letting
        // it live to the end of the full-expression containing the kernel call
        // (so the pointer is valid for exactly that call):
        //   value    std::array<T, N>{...}                by-value / const-ref
        //   decay    std::array<T, N>{...}.data()         a decayed pointer to
        //                                                 the VALUES, which is
        //                                                 what a `const T*`
        //                                                 kernel parameter takes
        //   pointer  std::array<const T*, N>{...}.data()  a decayed pointer to
        //                                                 an array OF pointers
        //                                                 (the v2 window kernels'
        //                                                 input_rows)
        const bool as_pointer = op->attrs.count("spe.array_pointer") != 0;
        const bool as_decay   = op->attrs.count("spe.array_decay") != 0;
        const bool as_static  = op->attrs.count("spe.array_static") != 0;
        PADDLE_ENFORCE_EQ(as_pointer && as_decay, false,
                          ::common::errors::InvalidArgument("a spe_array cannot be both decayed and a pointer array"));
        if (as_static) {
            PADDLE_ENFORCE_EQ(as_decay && (element_type == "uint8_t" || element_type == "uint16_t" ||
                                           element_type == "uint32_t" || element_type == "uint64_t"), true,
                              ::common::errors::InvalidArgument("a static spe_array requires a decayed unsigned word array"));
            for (const auto & element : op->read_args) {
                PADDLE_ENFORCE_EQ(element.As<ir::UIntImm>() &&
                                      element_type == "uint" + std::to_string(element.type().bits()) + "_t", true,
                                  ::common::errors::InvalidArgument("static spe_array element differs from its word type"));
            }
            str_ += "[] { static constexpr ";
        } else {
            PADDLE_ENFORCE_EQ(SpeDtypeNameIsValid(element_type), true,
                              ::common::errors::InvalidArgument("unsupported spe_array element type %s", element_type));
        }
        str_ += "std::array<" + (as_pointer ? "const " + element_type + "*" : element_type) + ", " +
                std::to_string(op->read_args.size()) + (as_static ? "> values{" : ">{");
        for (std::size_t i = 0; i < op->read_args.size(); ++i) {
            if (i != 0) {
                str_ += ", ";
            }
            IrPrinter::Visit(op->read_args[i]);
        }
        str_ += "}";
        if (as_static) {
            str_ += "; return values.data(); }()";
        } else if (as_pointer || as_decay) {
            str_ += ".data()";
        }
        return;
    }
    if (op->name == "spe_packed_view") {
        const auto view_it = op->attrs.find("spe.view_type");
        PADDLE_ENFORCE_EQ(op->read_args.size() == 2UL && view_it != op->attrs.end() &&
                              std::holds_alternative<std::string>(view_it->second),
                          true,
                          ::common::errors::InvalidArgument("spe_packed_view expects (ptr, offset) and spe.view_type"));
        str_ += "mlir::speir::spekernel::memref_view<" + std::get<std::string>(view_it->second) + ">(";
        IrPrinter::Visit(op->read_args[0]);
        str_ += ", ";
        IrPrinter::Visit(op->read_args[1]);
        str_ += ")";
        return;
    }
    if (op->name == "spe_row_ptr") {
        // One v2 input-row table entry: a SHORT-CIRCUIT pointer select. The
        // pointer expression is only evaluated when the row is image-valid, so
        // a semantically-invalid (padding) row is nullptr and no out-of-object
        // address is ever formed.
        PADDLE_ENFORCE_EQ(op->read_args.size(), 2UL,
                          ::common::errors::InvalidArgument("spe_row_ptr takes a condition and a pointer"));
        str_ += "(";
        IrPrinter::Visit(op->read_args[0]);
        str_ += ") ? (";
        IrPrinter::Visit(op->read_args[1]);
        str_ += ") : nullptr";
        return;
    }
    if (op->name == "spe_pad_zero") {
        // The pad slot is a zero-fill buffer of `_spe_fp16_` (kSpinePackPadZero)
        // sized to the region's largest pack K; the array decays to a pointer to
        // its first element, which the kernel reads as `pad_val` while the M-tail
        // asm reads the whole row as a legal zero fill.
        str_ += "kSpinePackPadZero";
        return;
    }
    if (op->name == "spe_pad_null") {
        // A pad slot whose fill value is the literal zero: the kernel's null
        // convention — the pad vector is never read.
        str_ += "nullptr";
        return;
    }
    if (op->name == "spe_fill_value") {
        // A spe_fill_n value argument: the address of the static constant the
        // prologue materialized for this (value, dtype) pair.
        const auto value_it = op->attrs.find("spe.fill_value");
        const auto dtype_it = op->attrs.find("spe.dtype");
        PADDLE_ENFORCE_NE(value_it, op->attrs.end(),
                          ::common::errors::InvalidArgument("spe_fill_value is missing spe.fill_value"));
        PADDLE_ENFORCE_NE(dtype_it, op->attrs.end(),
                          ::common::errors::InvalidArgument("spe_fill_value is missing spe.dtype"));
        const auto found =
            fill_values_.find({ std::get<float>(value_it->second), std::get<std::string>(dtype_it->second) });
        PADDLE_ENFORCE_NE(found, fill_values_.end(),
                          ::common::errors::InvalidArgument("spe_fill_value was not collected into the prologue"));
        str_ += "&kSpineFillVal_" + std::to_string(found->second);
        return;
    }
    if (op->name == "spe_unary_config") {
        EmitUnaryConfigExpression(op);
        return;
    }
    if (op->name == "make_epilogue" || op->name == "epilogue_update") {
        // The immutable forms are normally lowered to statement sequences by
        // the schedule driver.  Keep expression rendering structural for
        // nested uses so no kernel-specific fields are reconstructed here.
        const auto name_it = op->attrs.find("spe.epilogue_name");
        if (name_it != op->attrs.end() && std::holds_alternative<std::string>(name_it->second) &&
            !std::get<std::string>(name_it->second).empty()) {
            str_ += "&" + std::get<std::string>(name_it->second);
        } else {
            str_ += "nullptr";
        }
        return;
    }
    if (op->attrs.count("spe.kernel") != 0) {
        PrintSpeKernelCall(op);
        return;
    }
    CodeGenC::Visit(op);
}

void CodeGenCSpine::EmitUnaryConfigExpression(const ir::Call * op) {
    const std::string kind = SpeStringAttr(op, "spe.kind", "");
    PADDLE_ENFORCE_EQ(!kind.empty(), true, ::common::errors::InvalidArgument("spe_unary_config is missing spe.kind"));
    // The implementation selector travels as a lowering attribute and is
    // rendered as the config's last field, after the op's own parameters.
    const auto precision = op->attrs.find("spe.precision_mode");
    PADDLE_ENFORCE_NE(precision, op->attrs.end(),
                      ::common::errors::InvalidArgument("spe_unary_config is missing spe.precision_mode"));
    PADDLE_ENFORCE_EQ(std::holds_alternative<int>(precision->second), true,
                      ::common::errors::InvalidArgument("spe_unary_config precision mode must be an integer"));
    const std::string mode = std::to_string(std::get<int>(precision->second));
    if (kind == "gelu") {
        PADDLE_ENFORCE_EQ(op->read_args.empty(), true,
                          ::common::errors::InvalidArgument("gelu config takes no operands"));
        str_ += std::string(kSpineTemp) + "(" + kSpineUnaryConfig +
                "(spe_unary_op::GeluErf, 0.0f, 0.0f, 1.0f, 0.0f, " + mode + "))";
        return;
    }
    if (kind == "swish") {
        PADDLE_ENFORCE_EQ(op->read_args.empty(), true,
                          ::common::errors::InvalidArgument("swish config takes no operands"));
        str_ += std::string(kSpineTemp) + "(" + kSpineUnaryConfig + "(spe_unary_op::Swish, 0.0f, 0.0f, 1.0f, 0.0f, " +
                mode + "))";
        return;
    }
    if (kind == "clip") {
        PADDLE_ENFORCE_EQ(op->read_args.size(), 2UL,
                          ::common::errors::InvalidArgument("clip config expects minimum and maximum"));
        str_ += std::string(kSpineTemp) + "(" + kSpineUnaryConfig + "(spe_unary_op::Clip, ";
        IrPrinter::Visit(op->read_args[0]);
        str_ += ", ";
        IrPrinter::Visit(op->read_args[1]);
        str_ += ", 1.0f, 0.0f, " + mode + "))";
        return;
    }
    if (kind == "hard_sigmoid") {
        PADDLE_ENFORCE_EQ(op->read_args.size(), 2UL,
                          ::common::errors::InvalidArgument("hard_sigmoid config expects slope and offset"));
        str_ += std::string(kSpineTemp) + "(" + kSpineUnaryConfig + "(spe_unary_op::HardSigmoid, 0.0f, 0.0f, ";
        IrPrinter::Visit(op->read_args[0]);
        str_ += ", ";
        IrPrinter::Visit(op->read_args[1]);
        str_ += ", " + mode + "))";
        return;
    }
    if (kind == "hard_swish") {
        PADDLE_ENFORCE_EQ(op->read_args.empty(), true,
                          ::common::errors::InvalidArgument("hard_swish config takes no operands"));
        str_ += std::string(kSpineTemp) + "(" + kSpineUnaryConfig +
                "(spe_unary_op::HardSwish, 0.0f, 0.0f, 1.0f / 6.0f, 0.5f, " + mode + "))";
        return;
    }
    if (kind == "shrink") {
        PADDLE_ENFORCE_EQ(op->read_args.size(), 2u,
                          ::common::errors::InvalidArgument("shrink config expects bias and lambd"));
        str_ += std::string(kSpineTemp) + "(" + kSpineUnaryConfig + "(spe_unary_op::Shrink, 0.0f, 0.0f, ";
        IrPrinter::Visit(op->read_args[0]);
        str_ += ", ";
        IrPrinter::Visit(op->read_args[1]);
        str_ += ", " + mode + "))";
        return;
    }
    if (kind == "thresholded_relu") {
        PADDLE_ENFORCE_EQ(op->read_args.size(), 1u,
                          ::common::errors::InvalidArgument("thresholded_relu config expects alpha"));
        str_ += std::string(kSpineTemp) + "(" + kSpineUnaryConfig + "(spe_unary_op::ThresholdedRelu, 0.0f, 0.0f, ";
        IrPrinter::Visit(op->read_args[0]);
        str_ += ", 0.0f, " + mode + "))";
        return;
    }
    PADDLE_THROW(::common::errors::InvalidArgument("unknown spe_unary_config kind '%s'", kind));
}

std::string CodeGenCSpine::EpilogueName(const ir::Call * op) const {
    const auto it = op->attrs.find("spe.epilogue_name");
    PADDLE_ENFORCE_NE(it, op->attrs.end(), ::common::errors::InvalidArgument("epilogue is missing spe.epilogue_name"));
    PADDLE_ENFORCE_EQ(std::holds_alternative<std::string>(it->second), true,
                      ::common::errors::InvalidArgument("epilogue name must be a string"));
    return std::get<std::string>(it->second);
}

void CodeGenCSpine::EmitEpilogueStatement(const ir::Call * op) {
    const std::string name = EpilogueName(op);
    if (op->name == "make_epilogue") {
        // The struct declaration is de-duplicated by epilogue NAME, not by node
        // identity: an op with a loop-dependent epilogue splits into an init
        // chain (hoisted) plus a trailing update chain (loop body), and lowering
        // may deep-copy the shared chain into two divergent node sets. Deduping
        // by pointer then re-emits the struct inside the loop, shadowing the
        // hoisted one. The name is unique per lowered op (TempName carries the
        // op address), so name-keyed dedup collapses both chains onto a single
        // declaration.
        if (emitted_epilogue_names_.count(name) != 0) {
            return;
        }
        emitted_epilogue_names_.insert(name);
        const std::string dtype = SpeStringAttr(op, "spe.dtype", "float");
        // Ordinary and INT8 HP kernels use a float container; FP16 HP uses
        // a half container. Lowering records the consumer's parameter ABI.
        PADDLE_ENFORCE_EQ(dtype == "float" || dtype == "_spe_fp16_", true,
                          ::common::errors::InvalidArgument("unsupported epilogue struct dtype %s", dtype));
        str_ += "spe_epilogue_params_t<" + dtype + "> " + name + "{}";
        return;
    }
    PADDLE_ENFORCE_EQ(op->name, std::string("epilogue_update"),
                      ::common::errors::InvalidArgument("unexpected epilogue statement"));
    PADDLE_ENFORCE_EQ(op->read_args.size(), 2UL,
                      ::common::errors::InvalidArgument("epilogue_update expects previous and value"));
    const auto * previous = op->read_args[0].As<ir::Call>();
    PADDLE_ENFORCE_NOT_NULL(previous, ::common::errors::InvalidArgument("epilogue_update previous is not an epilogue"));
    // Declaration identity does not erase pending field updates. A loop-local
    // chain may update bias, scale and compensation together; every supplied
    // update must run in order. Lowering roots such chains at make_epilogue,
    // not at the already-emitted initialization chain.
    if (previous->name != "make_epilogue" || emitted_epilogue_names_.count(name) == 0) {
        EmitEpilogueStatement(previous);
        str_ += ";\n";
        DoIndent();
    }
    const auto field_it = op->attrs.find("spe.epilogue_field");
    PADDLE_ENFORCE_NE(field_it, op->attrs.end(), ::common::errors::InvalidArgument("epilogue_update is missing field"));
    PADDLE_ENFORCE_EQ(std::holds_alternative<std::string>(field_it->second), true,
                      ::common::errors::InvalidArgument("epilogue field must be a string"));
    const auto & field = std::get<std::string>(field_it->second);
    const auto destination = name + ".parameters." + field;
    str_ += destination + " = ";
    // INT8 HP keeps the float parameter container but reads half payloads.
    // Preserve typed IR address arithmetic, then convert only the ABI pointer.
    const bool payload_pointer = field == "AddBias.bias" || field == "ReQuantAndDeQuant.scale";
    if (payload_pointer) { str_ += "static_cast<decltype(" + destination + ")>(static_cast<void*>("; }
    IrPrinter::Visit(op->read_args[1]);
    if (payload_pointer) { str_ += "))"; }
}

void CodeGenCSpine::ValidateMemrefReference(const ir::Call * op) const {
    PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("missing memref expression"));
    const auto name    = SpeStringAttr(op, "contrib.local_name", "");
    const auto current = emitted_memrefs_.find(name);
    PADDLE_ENFORCE_EQ(current != emitted_memrefs_.end(), true,
                      ::common::errors::InvalidArgument("memref must be declared before use: %s", name));
    PADDLE_ENFORCE_EQ(ir::ir_utils::IRCompare(ir::Expr(const_cast<ir::Call *>(op)),
                                              ir::Expr(const_cast<ir::Call *>(current->second.call))),
                      true, ::common::errors::InvalidArgument("stale or non-linear memref version: %s", name));
    if (op->name == "spine.memref_array") {
        for (const auto & entry : op->read_args) {
            ValidateMemrefReference(entry.As<ir::Call>());
        }
    }
}

void CodeGenCSpine::EmitMemrefMetadata(const ir::Expr & value) {
    const auto * array = value.As<ir::Call>();
    PADDLE_ENFORCE_EQ(array && array->name == "spine.metadata_array", true,
                      ::common::errors::InvalidArgument("invalid memref metadata array"));
    str_ += "{";
    for (size_t i = 0; i < array->read_args.size(); ++i) {
        if (i) {
            str_ += ", ";
        }
        IrPrinter::Visit(array->read_args[i]);
    }
    str_ += "}";
}

void CodeGenCSpine::EmitTensorDescriptor(const ir::Call * op, const std::string & name, bool metadata_only) {
    PADDLE_ENFORCE_EQ(op->read_args.size(), 5UL,
                      ::common::errors::InvalidArgument("make_memref expects five operands"));
    const auto * rank_value = op->read_args[3].As<ir::IntImm>();
    PADDLE_ENFORCE_EQ(rank_value && rank_value->value >= 0 && rank_value->value <= INT32_MAX, true,
                      ::common::errors::InvalidArgument("invalid memref rank"));
    const auto        rank = std::to_string(rank_value->value);
    const std::string fields[]{ "_shape", "_strides" };
    for (size_t i = 0; i < 2; ++i) {
        const auto & metadata = op->read_args[1 + i];
        const auto * array    = metadata.As<ir::Call>();
        PADDLE_ENFORCE_EQ(array && array->read_args.size() == static_cast<size_t>(rank_value->value), true,
                          ::common::errors::InvalidArgument("memref metadata rank mismatch"));
        str_ += "std::array<int64_t, " + rank + "> " + name + fields[i];
        EmitMemrefMetadata(metadata);
        str_ += ";\n";
        DoIndent();
    }
    str_ += "DLTensor " + name + "{";
    if (metadata_only) {
        str_ += "nullptr";
    } else {
        str_ += "static_cast<void*>(";
        IrPrinter::Visit(op->read_args[0]);
        str_ += ")";
    }
    const auto dtype = hlir::framework::DecodeOperatorDType(op->read_args[4]);
    str_ += ", DLDevice{kDLCPU, 0}, " + rank + ", DLDataType{" + std::to_string(dtype.code) + ", " +
            std::to_string(dtype.bits) + ", " + std::to_string(dtype.lanes) + "}, ";
    str_ += rank_value->value ? name + "_shape.data(), " + name + "_strides.data()" : "nullptr, nullptr";
    str_ += ", 0}";
}

void CodeGenCSpine::EmitMemrefStatement(const ir::Call * op) {
    const auto name = SpeStringAttr(op, "contrib.local_name", "");
    PADDLE_ENFORCE_EQ(!name.empty(), true, ::common::errors::InvalidArgument("memref statement requires a local name"));
    const auto declare = [&](const std::string & local) {
        PADDLE_ENFORCE_EQ(memref_local_names_.insert(local).second, true,
                          ::common::errors::InvalidArgument("duplicate memref local declaration: %s", local));
    };
    const auto line = [&]() {
        str_ += ";\n";
        DoIndent();
    };
    if (op->name == "spine.make_memref") {
        if (emitted_memrefs_.count(name)) {
            ValidateMemrefReference(op);
            return;
        }
        declare(name);
        declare(name + "_shape");
        declare(name + "_strides");
        EmitTensorDescriptor(op, name, false);
    } else if (op->name == "spine.memref_update") {
        PADDLE_ENFORCE_EQ(op->read_args.size(), 2UL,
                          ::common::errors::InvalidArgument("memref_update expects two operands"));
        const auto * previous = op->read_args[0].As<ir::Call>();
        PADDLE_ENFORCE_NOT_NULL(previous, ::common::errors::InvalidArgument("missing previous memref"));
        const auto current = emitted_memrefs_.find(name);
        if (current == emitted_memrefs_.end() ||
            !ir::ir_utils::IRCompare(op->read_args[0], ir::Expr(const_cast<ir::Call *>(current->second.call)))) {
            // Emit every pending predecessor, or reject a branch from an older
            // root. Never erase an update just because its root was declared.
            EmitMemrefStatement(previous);
            line();
        }
        ValidateMemrefReference(previous);
        PADDLE_ENFORCE_EQ(emitted_memrefs_.at(name).scope_depth, memref_scope_depth_,
                          ::common::errors::InvalidArgument("memref updates must stay in the root declaration scope"));
        const auto field = SpeStringAttr(op, "contrib.field", "");
        if (field == "shape" || field == "strides") {
            str_ += name + "_" + field + " = ";
            EmitMemrefMetadata(op->read_args[1]);
        } else if (field == "base") {
            str_ += name + ".data = static_cast<void*>(";
            IrPrinter::Visit(op->read_args[1]);
            str_ += ")";
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("unknown memref field: %s", field));
        }
    } else {
        PADDLE_ENFORCE_EQ(op->name, std::string("spine.memref_array"),
                          ::common::errors::InvalidArgument("unknown memref statement"));
        declare(name);
        str_ += "std::array<DLTensor, " + std::to_string(op->read_args.size()) + "> " + name + "{";
        for (size_t i = 0; i < op->read_args.size(); ++i) {
            if (i) {
                str_ += ", ";
            }
            const auto * entry = op->read_args[i].As<ir::Call>();
            ValidateMemrefReference(entry);
            str_ += SpeStringAttr(entry, "contrib.local_name", "");
        }
        str_ += "}";
    }
    emitted_memrefs_[name] = { op, memref_scope_depth_ };
}

// Prepare and Forward emit the same root geometry. Only Forward binds data.
void CodeGenCSpine::EmitPrepareMemref(const ir::Call * memref, const std::string & local_name) {
    PADDLE_ENFORCE_NOT_NULL(memref, ::common::errors::InvalidArgument("missing prepare descriptor"));
    PADDLE_ENFORCE_EQ(memref->name, std::string("spine.make_memref"),
                      ::common::errors::InvalidArgument("prepare descriptor must be a make_memref"));
    PADDLE_ENFORCE_EQ(memref->write_args.empty(), true,
                      ::common::errors::InvalidArgument("prepare descriptor cannot carry writes"));
    PADDLE_ENFORCE_EQ(prepare_memref_names_.insert(local_name).second, true,
                      ::common::errors::InvalidArgument("duplicate prepare descriptor: %s", local_name));
    EmitTensorDescriptor(memref, local_name, true);
    str_ += ";\n";
}

void CodeGenCSpine::EmitOperatorPrepare(const ir::Call * op) {
    const auto & spec = hlir::framework::ValidateOperatorCall(*op);
    const auto * slot    = op->read_args[1].As<ir::Call>();
    const auto * ordinal = slot->read_args[0].As<ir::IntImm>();
    PADDLE_ENFORCE_NOT_NULL(ordinal, ::common::errors::InvalidArgument("operator site ordinal is not an imm"));
    const auto * inputs_array  = op->read_args[2].As<ir::Call>();
    const auto * outputs_array = op->read_args[4].As<ir::Call>();
    PADDLE_ENFORCE_EQ(inputs_array != nullptr && inputs_array->name == std::string("spine.memref_array"),
                      true, ::common::errors::InvalidArgument("operator inputs must be a memref array"));
    PADDLE_ENFORCE_EQ(outputs_array != nullptr && outputs_array->name == std::string("spine.memref_array"),
                      true, ::common::errors::InvalidArgument("operator outputs must be a memref array"));
    const std::string site = std::to_string(ordinal->value);
    const auto        emit_array = [&](const ir::Call * array, std::string * names) {
        for (size_t i = 0; i < array->read_args.size(); ++i) {
            const auto * entry = array->read_args[i].As<ir::Call>();
            PADDLE_ENFORCE_NOT_NULL(entry, ::common::errors::InvalidArgument("missing prepare descriptor"));
            const std::string local = "prepare_" + SpeStringAttr(entry, "contrib.local_name", "");
            EmitPrepareMemref(entry, local);
            if (i) {
                *names += ", ";
            }
            *names += local;
        }
    };
    std::string input_names;
    std::string output_names;
    str_ += "{\n";
    emit_array(inputs_array, &input_names);
    emit_array(outputs_array, &output_names);
    const auto array_declaration = [&](const char * kind, size_t count, const std::string & names) {
        str_ += "std::array<DLTensor, " + std::to_string(count) + "> prepare_site_" + site + "_" + kind + "{" + names +
                "};\n";
    };
    array_declaration("inputs", inputs_array->read_args.size(), input_names);
    array_declaration("outputs", outputs_array->read_args.size(), output_names);
    // The op's serialized attributes travel with the call, so Prepare parses
    // exactly what this program declared.
    PADDLE_ENFORCE_EQ(op->read_args.size(), 7U,
                      ::common::errors::InvalidArgument("operator call is missing its attribute string"));
    str_ += "if (" + std::string(spec.name_space) + "::" + spec.prepare_name + "(runtime, " + site + "ll, prepare_site_" +
            site + "_inputs.data(), " + std::to_string(inputs_array->read_args.size()) + "ll, prepare_site_" + site +
            "_outputs.data(), " + std::to_string(outputs_array->read_args.size()) + "ll, ";
    IrPrinter::Visit(op->read_args[6]);
    str_ += ") != 0) return -3;\n}\n";
}

void CodeGenCSpine::EmitOperatorExpression(const ir::Call * op) {
    if (op->name == "spine.operator_context") {
        str_ += "ctx";
    } else if (op->name == "spine.operator_ctx_slot") {
        const auto * ordinal = op->read_args[0].As<ir::IntImm>();
        PADDLE_ENFORCE_NOT_NULL(ordinal, ::common::errors::InvalidArgument("operator site ordinal is not an imm"));
        str_ += "operator_ctx_" + std::to_string(ordinal->value);
    } else if (op->name == "spine.operator_attributes") {
        // A compile-time string literal: the op's attributes, already serialized
        // as `key=value;...`. Escape it so the generated unit cannot be broken by
        // a model-supplied name, and keep it a literal rather than a table so
        // the kernel's Prepare reads it directly.
        const auto found = op->attrs.find("contrib.value");
        PADDLE_ENFORCE_EQ(found != op->attrs.end() && std::holds_alternative<std::string>(found->second), true,
                          ::common::errors::InvalidArgument("operator attribute string is missing"));
        str_ += "\"";
        for (const char raw : std::get<std::string>(found->second)) {
            const auto ch = static_cast<unsigned char>(raw);
            if (ch == '"' || ch == '\\') {
                str_ += '\\';
                str_ += raw;
            } else if (ch < 0x20 || ch == 0x7f) {
                char buffer[8];
                std::snprintf(buffer, sizeof(buffer), "\\%03o", ch);
                str_ += buffer;
            } else {
                str_ += raw;
            }
        }
        str_ += "\"";
    } else if (op->name == "spine.operator_call") {
        const auto & spec = hlir::framework::ValidateOperatorCall(*op);
        const auto * slot    = op->read_args[1].As<ir::Call>();
        const auto * ordinal = slot->read_args[0].As<ir::IntImm>();
        PADDLE_ENFORCE_NOT_NULL(ordinal, ::common::errors::InvalidArgument("operator site ordinal is not an imm"));
        PADDLE_ENFORCE_LT(static_cast<size_t>(ordinal->value), operator_sites_.size(),
                          ::common::errors::InvalidArgument("operator site ordinal is out of range"));
        PADDLE_ENFORCE_EQ(operator_sites_[static_cast<size_t>(ordinal->value)] == op, true,
                          ::common::errors::InvalidArgument("operator call does not match its site ordinal"));
        PADDLE_ENFORCE_EQ(emitted_operator_sites_.insert(op).second, true,
                          ::common::errors::InvalidArgument("operator call site emitted twice"));
        // Forward takes the six ABI operands; the trailing attribute string is
        // Prepare's, and is rendered by EmitOperatorPrepare instead.
        str_ += std::string(spec.name_space) + "::" + spec.func_name + "(";
        for (size_t i = 0; i < 6; ++i) {
            if (i) {
                str_ += ", ";
            }
            IrPrinter::Visit(op->read_args[i]);
        }
        str_ += ")";
    } else {
        PADDLE_ENFORCE_EQ(
            op->name == "spine.make_memref" || op->name == "spine.memref_update" || op->name == "spine.memref_array",
            true, ::common::errors::InvalidArgument("unsupported whole-operator expression: %s", op->name));
        ValidateMemrefReference(op);
        str_ += SpeStringAttr(op, "contrib.local_name", "");
        if (op->name == "spine.memref_array") {
            str_ += ".data()";
        }
    }
}

void CodeGenCSpine::VisitStmt(const ir::stmt::Evaluate & stmt) {
    const auto * call = stmt->value().As<ir::Call>();
    if (call && (call->name == "spine.make_memref" || call->name == "spine.memref_update" ||
                 call->name == "spine.memref_array")) {
        EmitMemrefStatement(call);
        return;
    }
    if (call != nullptr && (call->name == "make_epilogue" || call->name == "epilogue_update")) {
        EmitEpilogueStatement(call);
        return;
    }
    IrPrinter::VisitStmt(stmt);
}

// The lowered body reaches the printer in BOTH forms: the group composer stores
// a stmt-form body_block (ConvertStmtBlockToExprBlock materializes a parallel
// expr-form body for CodeGenC's traversal). The epilogue declarators must be
// recognized at STATEMENT position in both — a stmt::Evaluate whose value is
// the call, and (the form the expr body actually contains) the bare call Expr
// sitting in an ir::Block's statement list. Intercepting only one form made
// every epilogue render as a bare `&name;` statement with the config variable
// never declared — a generated-source compile error, not a silent wrong value.
void CodeGenCSpine::Visit(const ir::Block * op) {
    const auto enclosing_memrefs = emitted_memrefs_;
    const auto enclosing_names   = memref_local_names_;
    ++memref_scope_depth_;
    str_ += "{\n";
    IncIndent();
    if (!op->stmts.empty()) {
        for (std::size_t i = 0; i + 1 < op->stmts.size(); ++i) {
            DoIndent();
            EmitBlockStatement(op->stmts[i]);
            str_ += ";\n";
        }
        DoIndent();
        EmitBlockStatement(op->stmts.back());
        str_ += ";";
    }
    DecIndent();
    str_ += "\n";
    DoIndent();
    str_ += "}";
    --memref_scope_depth_;
    emitted_memrefs_    = enclosing_memrefs;
    memref_local_names_ = enclosing_names;
}

void CodeGenCSpine::VisitBlock(const ir::stmt::BlockRef & block) {
    const auto enclosing_memrefs = emitted_memrefs_;
    const auto enclosing_names   = memref_local_names_;
    ++memref_scope_depth_;
    CodeGenC::VisitBlock(block);
    --memref_scope_depth_;
    emitted_memrefs_    = enclosing_memrefs;
    memref_local_names_ = enclosing_names;
}

void CodeGenCSpine::EmitBlockStatement(const ir::Expr & stmt) {
    if (const auto * call = stmt.As<ir::Call>()) {
        if (call->name == "spine.make_memref" || call->name == "spine.memref_update" ||
            call->name == "spine.memref_array") {
            EmitMemrefStatement(call);
            return;
        }
        if (call->name == "make_epilogue" || call->name == "epilogue_update") {
            EmitEpilogueStatement(call);
            return;
        }
    }
    IrPrinter::Visit(stmt);
}

void CodeGenCSpine::Visit(const ir::Load * op) {
    if (!init_tensor_exprs_.empty() && op->tensor.as_tensor() != nullptr) {
        PADDLE_ENFORCE_EQ(op->type().is_vector(), false,
                          ::common::errors::InvalidArgument("init preparation requires scalar parameter loads"));
        str_ += "static_cast<const " + GetTypeName(op->type()) + "*>(";
        IrPrinter::Visit(op->tensor);
        str_ += ")[";
        IrPrinter::Visit(op->index());
        str_ += "]";
        return;
    }
    CodeGenC::Visit(op);
}

void CodeGenCSpine::Visit(const ir::_Tensor_ * op) {
    if (!init_tensor_exprs_.empty()) {
        auto it = init_tensor_exprs_.find(op->name);
        if (it == init_tensor_exprs_.end() && op->buffer.defined()) {
            it = init_tensor_exprs_.find(op->buffer->name);
        }
        if (it != init_tensor_exprs_.end()) {
            // Tensor + offset uses element coordinates in both Init and
            // Forward. The host's initializer/constant slots are void*, so
            // retain the tensor dtype before emitting pointer arithmetic.
            str_ += "static_cast<" + GetTypeName(op->type()) + "*>(" + it->second + ")";
            return;
        }
    }
    if (const auto * expression = ForwardTensorExpression(op)) {
        str_ += *expression;
        return;
    }
    // Only local scratch pointers retain declarations. Match the Alloc name;
    // the classic base renderer's underscored buffer name is not a local here.
    str_ += op->buffer.defined() ? op->buffer->name.substr(1) : op->name;
}

const std::string * CodeGenCSpine::ForwardTensorExpression(const ir::_Tensor_ * tensor) const {
    if (tensor == nullptr) {
        return nullptr;
    }
    const auto token = NormalizeBindingName(tensor->buffer.defined() ? tensor->buffer->name : tensor->name);
    const auto found = forward_tensor_exprs_.find(token);
    if (found == forward_tensor_exprs_.end()) {
        return nullptr;
    }
    const auto dtype = tensor->buffer.defined() ? tensor->buffer->dtype : tensor->type();
    PADDLE_ENFORCE_EQ(dtype == found->second.dtype, true,
                      ::common::errors::InvalidArgument("Forward tensor dtype disagrees with its buffer slot"));
    return &found->second.expression;
}

void CodeGenCSpine::PrintTensorAddress(const ir::_Tensor_ * tensor) {
    if (const auto * expression = ForwardTensorExpression(tensor)) {
        str_ += *expression;
    } else {
        // Keep base load/store spelling for local buffers; the bare-tensor
        // scratch convention is a different rendering path.
        CodeGenC::PrintTensorAddress(tensor);
    }
}

void CodeGenCSpine::Visit(const ir::_Var_ * op) {
    // Buffer arguments in the SPE IR are tensors. Do not reinterpret loop or
    // epilogue variables by name, or silently accept an undeclared pointer Var.
    PADDLE_ENFORCE_EQ((op->type().is_cpp_handle() || op->type().is_cpp_handle2()) &&
                          forward_tensor_exprs_.count(NormalizeBindingName(op->name)) != 0,
                      false, ::common::errors::InvalidArgument("Forward buffer arguments require tensor references"));
    CodeGenC::Visit(op);
}

void CodeGenCSpine::PrintSpeKernelCall(const ir::Call * op) {
    SpeKernelCall c;
    c.kernel = SpeStringAttr(op, "spe.kernel", "");
    c.op     = op;

    const auto func_it = op->attrs.find("spe.func_name");
    PADDLE_ENFORCE_NE(func_it, op->attrs.end(), ::common::errors::InvalidArgument("SPE call is missing spe.func_name"));
    PADDLE_ENFORCE_EQ(std::holds_alternative<std::string>(func_it->second), true,
                      ::common::errors::InvalidArgument("SPE call spe.func_name must be a string"));
    PADDLE_ENFORCE_EQ(std::get<std::string>(func_it->second), c.kernel,
                      ::common::errors::InvalidArgument("SPE call func_name does not match call name"));

    EmitSpeKernel(c);
}

void CodeGenCSpine::EmitSpeKernel(const SpeKernelCall & c) {
    const auto ns_it = c.op->attrs.find("spe.name_space");
    PADDLE_ENFORCE_NE(ns_it, c.op->attrs.end(),
                      ::common::errors::InvalidArgument("SPE call is missing spe.name_space"));
    PADDLE_ENFORCE_EQ(std::holds_alternative<std::string>(ns_it->second), true,
                      ::common::errors::InvalidArgument("SPE call spe.name_space must be a string"));
    const std::string name_space = std::get<std::string>(ns_it->second);
    PADDLE_ENFORCE_EQ(!name_space.empty(), true,
                      ::common::errors::InvalidArgument("SPE call has empty spe.name_space"));
    const KernelAbi * abi = GetKernelAbi(name_space, c.kernel);
    PADDLE_ENFORCE_NOT_NULL(abi, ::common::errors::InvalidArgument("SPE call is not registered"));
    const ir::Call * op = c.op;
    PADDLE_ENFORCE_GE(op->read_args.size(), abi->min_reads,
                      ::common::errors::InvalidArgument("SPE call has too few read arguments"));
    PADDLE_ENFORCE_LE(op->read_args.size(), abi->max_reads,
                      ::common::errors::InvalidArgument("SPE call has too many read arguments"));
    // `spe.name_space` (lowering-owned) is authoritative for the emitted scope;
    // the selector must agree with it or the registry row is inconsistent.
    const SpeKernelNs selected    = abi->selector(arch_, op);
    const std::string selected_ns = selected.scope == SpeKernelScope::kSpeKernelExt ? "spekernel_ext" : "spekernel";
    PADDLE_ENFORCE_EQ(selected_ns, name_space,
                      ::common::errors::InvalidArgument("SPE call %s selector picked namespace %s but lowering "
                                                        "declared %s",
                                                        c.kernel, selected_ns, name_space));
    str_ += SpeNs(selected);
    str_ += c.kernel;
    const std::string templ = abi->template_maker ? abi->template_maker(op) : "";
    if (!templ.empty()) {
        str_ += "<" + templ + ">";
    }
    str_ += "(";
    for (std::size_t i = 0; i < op->read_args.size(); ++i) {
        if (i != 0) {
            str_ += ", ";
        }
        IrPrinter::Visit(op->read_args[i]);
    }
    str_ += ")";
}

void CodeGenCSpine::Visit(const ir::Alloc * op) {
    const ir::_Buffer_ * buffer = op->destination.As<ir::_Buffer_>();
    const std::string    name   = buffer->name.substr(1);
    const std::string    type   = GetTypeName(buffer->dtype);
    // Intermediate tensors live in the worker's shared scratch buffer at a fixed
    // lowering-computed byte offset (carried in the buffer's elem_offset); no
    // per-tile malloc/free.
    str_ += type + "* " + name + " = (" + type + "*)((unsigned char*)ctx->shared_buffer().data + " +
            std::to_string(buffer->elem_offset.as_int64()) + ")";
}

void CodeGenCSpine::Visit(const ir::IntImm * op) {
    if (op->type().is_int(64) && op->value == std::numeric_limits<int64_t>::min()) {
        str_ += "(-9223372036854775807ll - 1ll)";
        return;
    }
    IrPrinter::Visit(op);
}

void CodeGenCSpine::Visit(const ir::UIntImm * op) {
    if (op->type().is_uint(32)) {
        str_ += std::to_string(op->value);
        str_ += "u";
        return;
    }
    IrPrinter::Visit(op);
}

void CodeGenCSpine::Visit(const ir::FloatImm * op) {
    if (!op->type().is_float16()) {
        if ((op->type().is_float(32) || op->type().is_float(64)) && !std::isfinite(op->value)) {
            // Host EmitC has no GPU bit-cast intrinsics. Optional Clip bounds
            // and other nonfinite constants use the standard C++ representation.
            if (std::isinf(op->value) && std::signbit(op->value)) {
                str_ += "-";
            }
            str_ += "std::numeric_limits<" + GetTypeName(op->type()) +
                    ">::" + (std::isnan(op->value) ? "quiet_NaN()" : "infinity()");
        } else {
            IrPrinter::Visit(op);
        }
        return;
    }
    // The generated source does not define cinn::common::float16; emit
    // spine-kernel's `_spe_fp16_`, which is explicitly constructible from
    // float/double (and is `_Float16` on rv64+zfh). INFINITY/NAN come from
    // <cmath>, already included by the generated preamble.
    if (std::isinf(op->value)) {
        str_ += std::signbit(op->value) ? "(_spe_fp16_)(-INFINITY)" : "(_spe_fp16_)(INFINITY)";
    } else if (std::isnan(op->value)) {
        str_ += "(_spe_fp16_)(NAN)";
    } else {
        std::ostringstream ss;
        // showpoint keeps a trailing decimal point so `0.0` does not collapse
        // to `0f` (an invalid numeric literal).
        ss << std::showpoint << std::setprecision(std::numeric_limits<float>::max_digits10);
        ss << static_cast<float>(op->value) << "f";
        str_ += "(_spe_fp16_)(" + ss.str() + ")";
    }
}

void CodeGenCSpine::Visit(const ir::Cast * op) {
    if (op->type().is_float16()) {
        // Route through `(float)` so an int64/int32/float/double source always
        // picks `_spe_fp16_(float)` instead of an ambiguous constructor set.
        str_ += "(_spe_fp16_)((float)(";
        IrPrinter::Visit(op->v());
        str_ += "))";
        return;
    }
    CodeGenC::Visit(op);
}

}  // namespace backends
}  // namespace cinn
