// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/framework/spine_group_execution_plan.h"

#include <algorithm>
#include <limits>
#include <unordered_map>

#include "paddle/cinn/hlir/framework/operator_call.h"
#include "paddle/cinn/hlir/framework/spine_group_lowering.h"
#include "paddle/cinn/ir/stmt.h"
#include "paddle/common/enforce.h"

namespace cinn::hlir::framework {
namespace {

bool External(SpineBufferOwner owner) {
    return owner == SpineBufferOwner::kInput || owner == SpineBufferOwner::kOutput ||
           owner == SpineBufferOwner::kInitializer;
}

struct Footprint {
    int64_t span{ 0 };
    int64_t row_bytes{ 0 };
    int64_t pitch{ 0 };
};

int64_t CheckedSize(__int128 value) {
    PADDLE_ENFORCE_EQ(value >= 0 && value <= std::numeric_limits<int64_t>::max(), true,
                      ::common::errors::InvalidArgument("Spine access geometry overflows byte coordinates"));
    return static_cast<int64_t>(value);
}

Footprint Describe(const SpineStorageAccess & access) {
    PADDLE_ENFORCE_EQ(access.shape.size(), access.strides_bytes.size(),
                      ::common::errors::InvalidArgument("Spine access shape/stride rank mismatch"));
    PADDLE_ENFORCE_GT(access.element_bytes, 0,
                      ::common::errors::InvalidArgument("Spine access requires a positive element size"));
    PADDLE_ENFORCE_GE(access.offset_bytes, 0,
                      ::common::errors::InvalidArgument("Spine access has negative byte offset"));
    std::vector<std::pair<int64_t, int64_t>> dimensions;
    bool                                     empty = false;
    for (std::size_t i = 0; i < access.shape.size(); ++i) {
        PADDLE_ENFORCE_EQ(access.shape[i] >= 0 && access.strides_bytes[i] >= 0, true,
                          ::common::errors::InvalidArgument("Spine access has negative extent or stride"));
        empty |= access.shape[i] == 0;
        if (access.shape[i] > 1) {
            dimensions.emplace_back(access.strides_bytes[i], access.shape[i]);
        }
    }
    if (empty) {
        return {};
    }
    std::sort(dimensions.begin(), dimensions.end());
    int64_t span = access.element_bytes;
    for (const auto & [stride, extent] : dimensions) {
        span = CheckedSize(static_cast<__int128>(span) + static_cast<__int128>(stride) * (extent - 1));
    }
    CheckedSize(static_cast<__int128>(access.offset_bytes) + span);
    int64_t row = access.element_bytes, pitch = 0, rows = 1;
    bool    regular = true;
    for (const auto & [stride, extent] : dimensions) {
        if (pitch == 0 && stride == row) {
            row = CheckedSize(static_cast<__int128>(row) * extent);
        } else if (pitch == 0 && stride >= row) {
            pitch = stride;
            rows  = extent;
        } else if (pitch != 0 && static_cast<__int128>(pitch) * rows == stride) {
            rows = CheckedSize(static_cast<__int128>(rows) * extent);
        } else {
            regular = false;
        }
    }
    return { span, row, regular ? pitch : 0 };
}

// These are the metadata/address constructors rendered directly by
// CodeGenCSpine. Their operands can still contain scalar loads or nested calls.
// A constructor does not read the data addressed by a bare Tensor unless it is
// itself an operand of an executable kernel read.
bool PureConstructor(const ir::Call & call) {
    if (!call.write_args.empty() || call.attrs.count("spe.kernel")) {
        return false;
    }
    static const std::unordered_set<std::string> names{ "spe_array",
                                                        "spe_packed_view",
                                                        "spe_row_ptr",
                                                        "spe_pad_zero",
                                                        "spe_pad_null",
                                                        "spe_fill_value",
                                                        "spe_unary_config",
                                                        "make_epilogue",
                                                        "epilogue_update",
                                                        "spine.metadata_array",
                                                        "spine.make_memref",
                                                        "spine.memref_update",
                                                        "spine.memref_array",
                                                        "spine.operator_context",
                                                        "spine.operator_ctx_slot",
                                                        "spine.operator_attributes" };
    return names.count(call.name) != 0;
}

bool PointerLike(const common::Type & type) {
    return type.is_cpp_handle() || type.is_cpp_handle2() || type.is_customized() || type.is_void();
}

bool PureExpression(ir::IrNodeTy type) {
    switch (type) {
#define PURE_CASE(name) case ir::IrNodeTy::name:
        NODETY_PRIMITIVE_TYPE_FOR_EACH(PURE_CASE)
        NODETY_OP_FOR_EACH(PURE_CASE)
#undef PURE_CASE
        case ir::IrNodeTy::_Var_:
        case ir::IrNodeTy::Cast:
        case ir::IrNodeTy::Select:
        case ir::IrNodeTy::Let:
        case ir::IrNodeTy::Ramp:
        case ir::IrNodeTy::Broadcast:
        case ir::IrNodeTy::FracOp:
        case ir::IrNodeTy::Product:
        case ir::IrNodeTy::Sum:
            return true;
        default:
            return false;
    }
}

class EffectAnalysis {
  public:
    explicit EffectAnalysis(const SpineBufferizationResult * buffers) : buffers_(buffers) {
        if (!buffers_) {
            return;
        }
        for (std::size_t id = 0; id < buffers_->views().size(); ++id) {
            const auto & tensor = buffers_->View(id).tensor;
            if (!tensor.defined()) {
                continue;
            }
            named_views_.emplace(tensor->name, id);
            if (tensor->buffer.defined()) {
                named_views_.emplace(tensor->buffer->name, id);
            }
        }
    }

    SpineGroupEffects Run(const ir::LoweredFunc & function) {
        effects_ = {};
        locals_.clear();
        bindings_.clear();
        resolving_.clear();
        read_views_.clear();
        write_views_.clear();
        if (!function.defined() || !function->body_block.defined()) {
            Unknown();
            return effects_;
        }
        for (const auto & buffer : function->temp_bufs) {
            locals_.insert(buffer->name);
        }
        // SpmdAllocTempBuffersPass clears temp_bufs after materializing Alloc.
        RegisterLocals(function->body_block);
        Block(function->body_block);
        return effects_;
    }

  private:
    enum class AccessMode { kAddress, kRead, kWrite };

    void Unknown() { effects_.has_work = effects_.opaque = true; }

    void RegisterLocals(const ir::stmt::BlockRef & block) {
        if (!block.defined()) {
            return;
        }
        for (const auto & stmt : block->stmts()) {
            if (stmt.isa<ir::stmt::Alloc>()) {
                if (const auto * buffer = stmt.as<ir::stmt::Alloc>()->destination().As<ir::_Buffer_>()) {
                    locals_.insert(buffer->name);
                }
            }
            for (const auto & nested : stmt->block_fields()) {
                RegisterLocals(nested);
            }
        }
    }

    // Return the number of identified address roots, including worker-local
    // roots. A nonempty write contract with no root cannot be trusted.
    std::size_t Tensor(const std::string & name, const std::string & buffer_name, AccessMode mode) {
        if (mode == AccessMode::kAddress) {
            return 1;
        }
        effects_.has_work = true;
        auto found        = named_views_.find(name);
        if (found == named_views_.end()) {
            found = named_views_.find(buffer_name);
        }
        if (found == named_views_.end()) {
            if (!locals_.count(name) && !locals_.count(buffer_name)) {
                Unknown();
            }
            return 1;
        }
        const auto id   = found->second;
        auto &     seen = mode == AccessMode::kRead ? read_views_ : write_views_;
        if (!seen.insert(id).second) {
            return 1;
        }
        const auto &       view = buffers_->View(id);
        auto access = DescribeSpineStorageAccess(*buffers_, view);
        (mode == AccessMode::kRead ? effects_.reads : effects_.writes).push_back(std::move(access));
        return 1;
    }

    std::size_t Expression(const ir::Expr & expr, AccessMode mode = AccessMode::kAddress) {
        if (!expr.defined()) {
            return 0;
        }
        if (const auto * tensor = expr.as_tensor()) {
            return Tensor(tensor->name, tensor->buffer.defined() ? tensor->buffer->name : "", mode);
        }
        if (const auto * buffer = expr.As<ir::_Buffer_>()) {
            return Tensor(buffer->name, buffer->name, mode);
        }
        if (const auto * var = expr.As<ir::_Var_>()) {
            if (mode != AccessMode::kAddress) {
                const auto binding = bindings_.find(var->name);
                if (binding != bindings_.end()) {
                    if (!resolving_.insert(var->name).second) {
                        Unknown();
                        return 0;
                    }
                    const auto roots = Expression(binding->second, mode);
                    resolving_.erase(var->name);
                    if (roots == 0 && PointerLike(var->type())) {
                        Unknown();
                    }
                    return roots;
                }
                if (PointerLike(var->type())) {
                    Unknown();
                }
            }
            return 0;
        }
        if (const auto * load = expr.As<ir::Load>()) {
            Expression(load->tensor, AccessMode::kRead);
            for (const auto & index : load->indices) {
                Expression(index);
            }
            // Reading a pointer table identifies the table, not its pointee.
            if (mode != AccessMode::kAddress && PointerLike(load->type())) {
                Unknown();
            }
            return 0;
        }
        if (const auto * call = expr.As<ir::Call>()) {
            if (call->name == "spine.operator_call") {
                ValidateOperatorCall(*call);
                effects_.has_work   = true;
                const auto * inputs = call->read_args[2].As<ir::Call>();
                for (const auto & descriptor : inputs->read_args) {
                    Expression(ResolveTensorDescriptorBase(descriptor), AccessMode::kRead);
                }
                // The output descriptors are addresses, not data reads.
                for (const auto & arg : call->read_args) {
                    Expression(arg);
                }
                for (const auto & write : call->write_args) {
                    Expression(write, AccessMode::kWrite);
                }
                return 0;
            }
            if (call->attrs.count("spe.kernel")) {
                effects_.has_work = true;
                for (const auto & read : call->read_args) {
                    Expression(read, AccessMode::kRead);
                }
                std::size_t roots = 0;
                for (const auto & write : call->write_args) {
                    roots += Expression(write, AccessMode::kWrite);
                }
                if (roots == 0) {
                    Unknown();
                }
                return 0;
            }
            if (!PureConstructor(*call)) {
                Unknown();
            }
            std::size_t roots = 0;
            for (const auto & read : call->read_args) {
                roots += Expression(read, mode);
            }
            for (const auto & write : call->write_args) {
                Expression(write, AccessMode::kWrite);
            }
            return roots;
        }
        if (!PureExpression(expr.node_type())) {
            Unknown();
        }
        std::size_t roots = 0;
        for (const auto * field : expr->expr_fields()) {
            roots += Expression(*field, mode);
        }
        // Pointer-producing casts/arithmetic can wrap a scalar load, so this
        // check belongs to the consumer context, not only the Load node.
        if (mode != AccessMode::kAddress && roots == 0 && PointerLike(expr.type())) {
            Unknown();
        }
        return roots;
    }

    void Block(const ir::stmt::BlockRef & block) {
        if (!block.defined()) {
            return;
        }
        const auto outer_bindings = bindings_;
        for (const auto & stmt : block->stmts()) {
            if (stmt.isa<ir::stmt::Store>()) {
                const auto store  = stmt.as<ir::stmt::Store>();
                effects_.has_work = true;
                if (Expression(store->tensor(), AccessMode::kWrite) == 0) {
                    Unknown();
                }
                Expression(store->value());
                for (const auto & index : store->indices()) {
                    Expression(index);
                }
            } else if (stmt.isa<ir::stmt::Evaluate>()) {
                Expression(stmt.as<ir::stmt::Evaluate>()->value());
            } else if (stmt.isa<ir::stmt::Let>()) {
                const auto binding = stmt.as<ir::stmt::Let>();
                Expression(binding->body());
                if (const auto * symbol = binding->symbol().As<ir::_Var_>()) {
                    // Lowered variables are SSA within a lexical block. An
                    // unexpected redefinition cannot safely reuse an old base.
                    if (bindings_.count(symbol->name)) {
                        Unknown();
                    }
                    bindings_[symbol->name] = binding->body();
                } else {
                    Unknown();
                }
            } else if (stmt.isa<ir::stmt::For>()) {
                const auto loop = stmt.as<ir::stmt::For>();
                Expression(loop->min());
                Expression(loop->extent());
            } else if (stmt.isa<ir::stmt::IfThenElse>()) {
                Expression(stmt.as<ir::stmt::IfThenElse>()->condition());
            } else if (stmt.isa<ir::stmt::Schedule>()) {
                for (const auto & value : stmt.as<ir::stmt::Schedule>()->iter_values()) {
                    Expression(value);
                }
            } else if (stmt.isa<ir::stmt::Alloc>()) {
                const auto alloc = stmt.as<ir::stmt::Alloc>();
                if (!alloc->destination().As<ir::_Buffer_>()) {
                    Unknown();
                }
                Expression(alloc->condition());
                Expression(alloc->body());
                for (const auto & extent : alloc->extents()) {
                    Expression(extent);
                }
            } else if (stmt.isa<ir::stmt::Free>()) {
                const auto * buffer = stmt.as<ir::stmt::Free>()->destination().As<ir::_Buffer_>();
                if (!buffer || !locals_.count(buffer->name)) {
                    Unknown();
                }
            } else {
                Unknown();
            }
            for (const auto & nested : stmt->block_fields()) {
                Block(nested);
            }
        }
        bindings_ = outer_bindings;
    }

    const SpineBufferizationResult *                   buffers_;
    std::unordered_map<std::string, SpineBufferViewId> named_views_;
    std::unordered_set<std::string>                    locals_;
    std::unordered_map<std::string, ir::Expr>          bindings_;
    std::unordered_set<std::string>                    resolving_;
    std::unordered_set<SpineBufferViewId>              read_views_, write_views_;
    SpineGroupEffects                                  effects_;
};

std::vector<SpineBarrierReason> Hazards(const SpineGroupEffects & before, const SpineGroupEffects & after) {
    std::vector<SpineBarrierReason> reasons;
    if (before.opaque || after.opaque) {
        reasons.push_back({ before.group_index, after.group_index, SpineHazardKind::kOpaque, {}, {} });
        return reasons;
    }
    const auto overlaps = [&](const auto & a, const auto & b, SpineHazardKind kind) {
        for (const auto & left : a) {
            for (const auto & right : b) {
                if (SpineStorageMayOverlap(left, right)) {
                    reasons.push_back({ before.group_index, after.group_index, kind, left.name, right.name });
                }
            }
        }
    };
    overlaps(before.writes, after.reads, SpineHazardKind::kRaw);
    overlaps(before.reads, after.writes, SpineHazardKind::kWar);
    overlaps(before.writes, after.writes, SpineHazardKind::kWaw);
    return reasons;
}

const char * HazardName(SpineHazardKind kind) {
    switch (kind) {
        case SpineHazardKind::kRaw:
            return "RAW";
        case SpineHazardKind::kWar:
            return "WAR";
        case SpineHazardKind::kWaw:
            return "WAW";
        case SpineHazardKind::kOpaque:
            return "opaque";
        case SpineHazardKind::kDumpReady:
            return "dump-ready";
        case SpineHazardKind::kDumpComplete:
            return "dump-complete";
    }
    return "unknown";
}

}  // namespace

SpineStorageAccess DescribeSpineStorageAccess(const SpineBufferizationResult & buffers,
                                              const SpineBufferView & view) {
    SpineStorageAccess access;
    access.buffer_id = view.buffer_id;
    access.owner = buffers.Buffer(view.buffer_id).owner;
    access.offset_bytes = view.offset_bytes;
    access.element_bytes = view.dtype.bytes();
    access.shape = view.shape;
    access.name = view.tensor->name;
    for (const auto stride : view.strides_elements)
        access.strides_bytes.push_back(CheckedSize(static_cast<__int128>(stride) * access.element_bytes));
    return access;
}

bool SpineStorageMayOverlap(const SpineStorageAccess & a, const SpineStorageAccess & b) {
    const auto left = Describe(a), right = Describe(b);
    if (left.span == 0 || right.span == 0) {
        return false;
    }
    if (a.buffer_id != b.buffer_id || a.owner != b.owner) {
        // Pointer separation is known for compiler-owned allocations only.
        return External(a.owner) && External(b.owner);
    }
    if (a.offset_bytes + left.span <= b.offset_bytes || b.offset_bytes + right.span <= a.offset_bytes) {
        return false;
    }
    if (left.pitch > 0 && left.pitch == right.pitch) {
        const auto l = a.offset_bytes % left.pitch, r = b.offset_bytes % left.pitch;
        // Periodic row sections with non-wrapping disjoint residues can never
        // intersect, even when their bounding byte spans overlap.
        if (l + left.row_bytes <= left.pitch && r + right.row_bytes <= right.pitch &&
            (l + left.row_bytes <= r || r + right.row_bytes <= l)) {
            return false;
        }
    }
    return true;
}

SpineGroupEffects AnalyzeSpineGroupEffects(const ir::LoweredFunc & function, const SpineBufferizationResult * buffers) {
    return EffectAnalysis(buffers).Run(function);
}

SpineGroupExecutionPlan BuildSpineGroupExecutionPlan(std::vector<SpineGroupEffects> effects, bool enable_group_dump) {
    SpineGroupExecutionPlan plan;
    plan.effects           = std::move(effects);
    plan.enable_group_dump = enable_group_dump;
    std::vector<std::size_t> pending;
    for (std::size_t i = 0; i < plan.effects.size(); ++i) {
        const auto & next = plan.effects[i];
        PADDLE_ENFORCE_EQ(next.group_index, i,
                          ::common::errors::InvalidArgument("Spine effect group IDs must remain in program order"));
        PADDLE_ENFORCE_EQ(next.has_work || (!next.opaque && next.reads.empty() && next.writes.empty()), true,
                          ::common::errors::InvalidArgument("Empty Spine group {} carries effects", i));
        if (!next.has_work) {
            continue;
        }
        std::vector<SpineBarrierReason> reasons;
        for (const auto previous : pending) {
            auto hazards = Hazards(plan.effects[previous], next);
            reasons.insert(reasons.end(), hazards.begin(), hazards.end());
        }
        if (!reasons.empty()) {
            plan.steps.emplace_back(SpineBarrierStep{ std::move(reasons) });
            pending.clear();
        }
        plan.steps.emplace_back(SpineRunGroupStep{ i });
        pending.push_back(i);
        if (enable_group_dump) {
            plan.steps.emplace_back(SpineBarrierStep{ { { i, i, SpineHazardKind::kDumpReady, {}, {} } } });
            pending.clear();
            plan.steps.emplace_back(SpineDumpGroupStep{ i });
            const auto following = std::find_if(plan.effects.begin() + i + 1, plan.effects.end(),
                                                [](const auto & effect) { return effect.has_work; });
            if (following != plan.effects.end()) {
                plan.steps.emplace_back(
                    SpineBarrierStep{ { { i, following->group_index, SpineHazardKind::kDumpComplete, {}, {} } } });
            }
        }
    }
    return plan;
}

SpineGroupExecutionPlan BuildSpineGroupExecutionPlan(const SpineGroupLoweringResults & groups,
                                                     const SpineBufferizationResult &  buffers,
                                                     bool                              enable_group_dump) {
    std::vector<SpineGroupEffects> effects;
    EffectAnalysis                 analysis(&buffers);
    for (const auto & group : groups.groups) {
        auto effect        = analysis.Run(group.device_func);
        effect.group_index = group.group_index;
        effects.push_back(std::move(effect));
    }
    auto                            plan = BuildSpineGroupExecutionPlan(std::move(effects), enable_group_dump);
    std::unordered_set<std::string> internal_names;
    for (const auto & view : buffers.views()) {
        const auto owner = buffers.Buffer(view.buffer_id).owner;
        if (owner == SpineBufferOwner::kForward || owner == SpineBufferOwner::kUnmaterialized) {
            internal_names.insert(view.tensor->name);
            internal_names.insert(view.tensor->buffer->name);
        }
    }
    for (const auto & group : groups.groups) {
        for (const auto & arg : group.device_func->args) {
            if (plan.effects[group.group_index].has_work || !internal_names.count(arg.name())) {
                plan.retained_arguments.insert(arg.name());
            }
        }
    }
    return plan;
}

void ValidateSpineGroupExecutionPlan(const SpineGroupExecutionPlan & plan) {
    std::vector<std::size_t> pending;
    std::vector<bool>        ran(plan.effects.size(), false), dumped(plan.effects.size(), false);
    std::size_t              next           = 0;
    bool                     dump_in_flight = false;
    std::size_t              last_run       = plan.effects.size();
    bool                     after_barrier  = false;
    for (const auto & step : plan.steps) {
        if (const auto * run = std::get_if<SpineRunGroupStep>(&step)) {
            while (next < plan.effects.size() && !plan.effects[next].has_work) {
                ++next;
            }
            PADDLE_ENFORCE_EQ(run->group_index, next,
                              ::common::errors::InvalidArgument("Spine execution plan omitted or reordered a group"));
            PADDLE_ENFORCE_LT(next, plan.effects.size(),
                              ::common::errors::InvalidArgument("Spine execution plan has an extra group"));
            PADDLE_ENFORCE_EQ(dump_in_flight, false,
                              ::common::errors::InvalidArgument("Spine group may overwrite an unfinished dump"));
            const auto & effect = plan.effects[next];
            PADDLE_ENFORCE_EQ(effect.group_index, next,
                              ::common::errors::InvalidArgument("Spine execution effect ID mismatch"));
            for (const auto prior : pending) {
                PADDLE_ENFORCE_EQ(
                    Hazards(plan.effects[prior], effect).empty(), true,
                    ::common::errors::InvalidArgument("Unordered Spine effects between groups {} and {}", prior, next));
            }
            pending.push_back(next);
            ran[next]     = true;
            last_run      = next++;
            after_barrier = false;
        } else if (const auto * barrier = std::get_if<SpineBarrierStep>(&step)) {
            PADDLE_ENFORCE_EQ(!barrier->reasons.empty() && !after_barrier, true,
                              ::common::errors::InvalidArgument("Spine barrier is unexplained or duplicated"));
            pending.clear();
            dump_in_flight = false;
            after_barrier  = true;
        } else {
            const auto id = std::get<SpineDumpGroupStep>(step).group_index;
            PADDLE_ENFORCE_EQ(plan.enable_group_dump && after_barrier && id == last_run && id < ran.size(), true,
                              ::common::errors::InvalidArgument("Spine dump lacks a completion barrier"));
            PADDLE_ENFORCE_EQ(
                ran[id] && !dumped[id], true,
                ::common::errors::InvalidArgument("Spine dump references an unexecuted or already dumped group"));
            dumped[id]     = true;
            dump_in_flight = true;
            after_barrier  = false;
        }
    }
    for (std::size_t i = 0; i < plan.effects.size(); ++i) {
        const auto & effect = plan.effects[i];
        PADDLE_ENFORCE_EQ(effect.group_index, i,
                          ::common::errors::InvalidArgument("Spine execution effect ID mismatch"));
        PADDLE_ENFORCE_EQ(effect.has_work || (!effect.opaque && effect.reads.empty() && effect.writes.empty()), true,
                          ::common::errors::InvalidArgument("Empty Spine group carries runtime effects"));
        PADDLE_ENFORCE_EQ(ran[i], effect.has_work,
                          ::common::errors::InvalidArgument("Spine execution plan does not cover group {}", i));
        PADDLE_ENFORCE_EQ(dumped[i], plan.enable_group_dump && effect.has_work,
                          ::common::errors::InvalidArgument("Spine diagnostic plan does not cover group {}", i));
    }
}

void SpineGroupExecutionPlan::Dump(std::ostream & out) const {
    for (const auto & effect : effects) {
        out << "G" << effect.group_index << " work=" << effect.has_work << " opaque=" << effect.opaque << "\n";
        const auto dump_access = [&](const auto & accesses, const char * mode) {
            for (const auto & access : accesses) {
                out << "  " << mode << " " << access.name << " buffer=" << access.buffer_id
                    << " offset=" << access.offset_bytes << " span=" << Describe(access).span << " shape=[";
                for (const auto extent : access.shape) {
                    out << extent << ",";
                }
                out << "] strides_bytes=[";
                for (const auto stride : access.strides_bytes) {
                    out << stride << ",";
                }
                out << "]\n";
            }
        };
        dump_access(effect.reads, "read");
        dump_access(effect.writes, "write");
    }
    for (const auto & step : steps) {
        if (const auto * run = std::get_if<SpineRunGroupStep>(&step)) {
            out << "run G" << run->group_index << "\n";
        } else if (const auto * dump = std::get_if<SpineDumpGroupStep>(&step)) {
            out << "dump G" << dump->group_index << "\n";
        } else {
            out << "sync\n";
            for (const auto & reason : std::get<SpineBarrierStep>(step).reasons) {
                out << "  " << HazardName(reason.kind) << " G" << reason.before_group << " -> G" << reason.after_group
                    << " " << reason.before_access << " / " << reason.after_access << "\n";
            }
        }
    }
}

}  // namespace cinn::hlir::framework
