// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/spe/tile_scalar_sharing.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/common/context.h"
#include "paddle/cinn/hlir/spe/tile_access_lowering.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/cinn/ir/utils/stmt_converter.h"

namespace cinn::hlir::spe {
namespace {

using ir::Expr;
using ir::stmt::BlockRef;
using ir::stmt::StmtRef;

// Equality with these exact Types excludes lanes, unsigned arithmetic, handles,
// customized types and C++ qualifiers. Narrow arithmetic is promoted by C++.
int ScalarBits(const common::Type & type) {
    if (type == common::Bool()) return 1;
    if (type == common::Int(32)) return 32;
    if (type == common::Int(64)) return 64;
    return 0;
}

const std::string * StringAttr(const ir::Call & call, const char * name) {
    const auto found = call.attrs.find(name);
    return found == call.attrs.end() ? nullptr : std::get_if<std::string>(&found->second);
}

struct Binding {
    const ir::_Var_ * declaration;
    int emitted_bits;
};

struct Scope {
    std::unordered_map<std::string, Binding> scalars;
    std::unordered_map<std::string, common::Type> buffers;
    std::unordered_set<std::string> epilogues;
};

// Statement-form epilogue updates execute their chain. In a kernel argument,
// the same chain renders only &name and must remain an opaque address leaf.
const std::string * EpilogueRoot(const ir::Call & call) {
    const auto * name = StringAttr(call, "spe.epilogue_name");
    if (!name || name->empty() || call.call_type != ir::CallType::CINN || !call.write_args.empty()) return nullptr;
    if (call.name == "make_epilogue") {
        const auto * dtype = StringAttr(call, "spe.dtype");
        return call.read_args.empty() && dtype && (*dtype == "float" || *dtype == "_spe_fp16_") ? name : nullptr;
    }
    if (call.name != "epilogue_update" || call.read_args.size() != 2 ||
        !StringAttr(call, "spe.epilogue_field")) return nullptr;
    const auto * previous = call.read_args[0].As<ir::Call>();
    const auto * root = previous ? EpilogueRoot(*previous) : nullptr;
    return root && *root == *name ? name : nullptr;
}

// Structural interning uses child IDs, not expanded text or index algebra.
// Binding addresses identify actual current declarations, not copied uses.
using Key = std::tuple<ir::IrNodeTy, int, int, bool, int64_t, uintptr_t, std::vector<size_t>>;

struct Node {
    Expr expression;
    std::vector<size_t> children;
    std::vector<bool> eager;
    int emitted_bits{ 0 };
    bool scalar{ false };
    bool mandatory{ false };
    unsigned uses{ 0 };
    bool selected{ false };
    Expr local;
};

Expr CopyCall(const ir::Call & call, const std::vector<Expr> & reads) {
    auto result = ir::Call::Make(call.type(), call.name, reads, call.write_args,
                                 call.call_type, call.func, call.value_index, call.attrs);
    result->set_index(call.get_index());
    return result;
}

// Factories can promote their input nodes in place. Construct binary shells
// with private dummy leaves, then install the unchanged-typed children. Cast
// shells also avoid Cast::Make's in-place conversion and normalization.
template <typename Op>
Expr CopyBinary(const Expr & original, const std::vector<Expr> & children) {
    const bool logical = original.As<ir::And>() || original.As<ir::Or>();
    auto * node = common::make_shared<Op>(logical ? Expr(false) : Expr(0), logical ? Expr(false) : Expr(0));
    node->a() = children[0];
    node->b() = children[1];
    node->set_type(original.type());
    node->set_index(original->get_index());
    return Expr(node);
}

Expr Rebuild(const Expr & original, const std::vector<Expr> & children) {
    if (const auto * call = original.As<ir::Call>()) return CopyCall(*call, children);
    switch (original->node_type()) {
#define COPY_BINARY(Op) case ir::IrNodeTy::Op: return CopyBinary<ir::Op>(original, children);
        COPY_BINARY(Add) COPY_BINARY(Sub) COPY_BINARY(Mul) COPY_BINARY(Div) COPY_BINARY(Mod)
        COPY_BINARY(Min) COPY_BINARY(Max) COPY_BINARY(EQ) COPY_BINARY(NE) COPY_BINARY(LT)
        COPY_BINARY(LE) COPY_BINARY(GT) COPY_BINARY(GE) COPY_BINARY(And) COPY_BINARY(Or)
#undef COPY_BINARY
        case ir::IrNodeTy::Cast: {
            auto * node = common::make_shared<ir::Cast>();
            node->set_type(original.type());
            node->v() = children[0];
            node->set_index(original->get_index());
            return Expr(node);
        }
        case ir::IrNodeTy::Not: {
            auto * node = common::make_shared<ir::Not>(Expr(false));
            node->v() = children[0];
            node->set_type(original.type());
            node->set_index(original->get_index());
            return Expr(node);
        }
        case ir::IrNodeTy::Select: {
            auto * node = common::make_shared<ir::Select>(Expr(false), Expr(0), Expr(0));
            node->condition = children[0];
            node->true_value = children[1];
            node->false_value = children[2];
            node->set_type(original.type());
            node->set_index(original->get_index());
            return Expr(node);
        }
        default: return original;
    }
}

class StatementSharing {
  public:
    StatementSharing(const Scope & scope, std::unordered_set<std::string> * names) : scope_(scope), names_(names) {}

    std::vector<StmtRef> Run(const ir::stmt::Evaluate & statement) {
        const auto * call = statement->value().As<ir::Call>();
        if (!call || call->call_type != ir::CallType::CINN) return {};
        const auto * kernel = StringAttr(*call, "spe.kernel");
        const auto * function = StringAttr(*call, "spe.func_name");
        const auto * ns = StringAttr(*call, "spe.name_space");
        if (!kernel || kernel->empty() || !function || !ns || ns->empty() ||
            *kernel != call->name || *function != *kernel) return {};
        const auto * abi = backends::GetKernelAbi(*ns, *kernel);
        if (!abi || abi->init_only || call->read_args.size() < abi->min_reads ||
            call->read_args.size() > abi->max_reads) return {};
        std::vector<size_t> roots;
        for (const auto & argument : call->read_args) {
            const auto root = Analyze(argument);
            if (!root) return {};
            roots.push_back(*root);
        }
        for (auto root : roots) {
            nodes_[root].uses = std::min(2U, nodes_[root].uses + 1);
            nodes_[root].mandatory = true;
        }
        // Nodes are interned after their children. First derive mandatory
        // facts exclusively from the original statement, including lazy arms.
        for (size_t i = nodes_.size(); i-- > 0;) {
            const auto & node = nodes_[i];
            for (size_t j = 0; j < node.children.size(); ++j) {
                nodes_[node.children[j]].mandatory |= node.mandatory && node.eager[j];
            }
        }
        // An extracted parent is computed once; count its children once when
        // deciding whether they independently need another local binding.
        for (size_t i = nodes_.size(); i-- > 0;) {
            auto & node = nodes_[i];
            node.selected = node.scalar && !node.children.empty() && node.uses >= 2 && node.mandatory &&
                            ScalarBits(node.expression.type()) == node.emitted_bits;
            const unsigned uses = node.selected ? 1 : node.uses;
            for (auto child : node.children) nodes_[child].uses = std::min(2U, nodes_[child].uses + uses);
        }
        std::vector<StmtRef> result;
        for (size_t i = 0; i < nodes_.size(); ++i) {
            auto & node = nodes_[i];
            if (!node.selected) continue;
            std::string name;
            do { name = common::UniqName("tile_scalar"); } while (!names_->insert(name).second);
            ir::Var variable(name, node.expression.type());
            // Initializers may reference earlier selected children only.
            const auto initializer = Rewrite(i, false);
            node.local = Expr(variable);
            result.emplace_back(ir::stmt::Let(node.local, initializer));
        }
        if (result.empty()) return {};
        std::vector<Expr> reads;
        for (auto root : roots) reads.push_back(Rewrite(root, true));
        result.emplace_back(ir::stmt::Evaluate(CopyCall(*call, reads)));
        return result;
    }

  private:
    std::optional<size_t> Analyze(const Expr & expression) {
        if (!expression.defined()) return std::nullopt;
        const auto found = memo_.find(expression.get());
        if (found != memo_.end()) return found->second;
        if (!active_.insert(expression.get()).second) return std::nullopt;
        Node node;
        node.expression = expression;
        int64_t value = 0;
        const void * identity = nullptr;
        const auto kind = expression->node_type();
        const auto child = [&](const Expr & input, bool eager) {
            const auto id = Analyze(input);
            if (!id) return false;
            node.children.push_back(*id);
            node.eager.push_back(eager);
            return true;
        };
        if (const auto * tensor = expression.As<ir::_Tensor_>()) {
            if (!tensor->buffer.defined()) return std::nullopt;
            const auto buffer = scope_.buffers.find(tensor->buffer->name);
            if (buffer == scope_.buffers.end() || buffer->second != tensor->buffer->dtype) return std::nullopt;
            identity = tensor;
        } else if (const auto * buffer = expression.As<ir::_Buffer_>()) {
            const auto binding = scope_.buffers.find(buffer->name);
            if (binding == scope_.buffers.end() || binding->second != buffer->dtype) return std::nullopt;
            identity = buffer;
        } else if (const auto * add = expression.As<ir::Add>(); add && add->a().As<ir::_Tensor_>()) {
            if (!child(add->a(), true) || !child(add->b(), true) || !nodes_[node.children[1]].scalar) return std::nullopt;
            identity = expression.get();  // Address nodes are never candidates.
        } else if (const auto * call = expression.As<ir::Call>()) {
            if (call->call_type != ir::CallType::CINN || !call->write_args.empty()) return std::nullopt;
            identity = call;
            if (call->name == "spe_row_ptr") {
                if (call->read_args.size() != 2 || !child(call->read_args[0], true) ||
                    !child(call->read_args[1], false) || nodes_[node.children[0]].emitted_bits != 1 ||
                    nodes_[node.children[1]].scalar) return std::nullopt;
            } else if (call->name == "spe_packed_view") {
                if (call->read_args.size() != 2 || !StringAttr(*call, "spe.view_type") ||
                    !child(call->read_args[0], true) || !child(call->read_args[1], true) ||
                    nodes_[node.children[0]].scalar || !nodes_[node.children[1]].scalar) return std::nullopt;
            } else if (call->name == "spe_array") {
                const auto * dtype = StringAttr(*call, "spe.array_element_type");
                static const std::set<std::string> types{ "int64_t", "int32_t", "int8_t", "uint8_t", "float",
                                                          "double", "_spe_fp16_", "bfloat16_t" };
                if (!dtype || !types.count(*dtype)) return std::nullopt;
                const auto pointer = call->attrs.find("spe.array_pointer");
                const bool as_pointer = pointer != call->attrs.end();
                if (as_pointer && (!std::holds_alternative<bool>(pointer->second) || !std::get<bool>(pointer->second)))
                    return std::nullopt;
                for (const auto & item : call->read_args) {
                    if (!child(item, true) || nodes_[node.children.back()].scalar == as_pointer) return std::nullopt;
                }
            } else if (call->name == "make_epilogue" || call->name == "epilogue_update") {
                const auto * name = EpilogueRoot(*call);
                if (!name || !scope_.epilogues.count(*name)) return std::nullopt;
                // Do not descend into or copy the already-materialized chain.
            } else if (call->name == "spe_pad_zero" || call->name == "spe_pad_null") {
                if (!call->read_args.empty() || !call->attrs.empty()) return std::nullopt;
            } else if (call->name == "spe_fill_value") {
                const auto fill = call->attrs.find("spe.fill_value");
                if (!call->read_args.empty() || !StringAttr(*call, "spe.dtype") ||
                    fill == call->attrs.end() || !std::holds_alternative<float>(fill->second)) return std::nullopt;
            } else return std::nullopt;
        } else {
            const int bits = ScalarBits(expression.type());
            if (!bits) return std::nullopt;
            node.scalar = true;
            node.emitted_bits = bits;
            if (const auto * literal = expression.As<ir::IntImm>()) {
                // The bare -9223372036854775808ll spelling is not a signed
                // int64 literal in C++; do not infer its promoted type here.
                if (bits == 1 || (bits == 64 && literal->value == std::numeric_limits<int64_t>::min()) ||
                    (bits == 32 && (literal->value < std::numeric_limits<int32_t>::min() ||
                                    literal->value > std::numeric_limits<int32_t>::max()))) return std::nullopt;
                value = literal->value;
            } else if (const auto * literal = expression.As<ir::UIntImm>()) {
                if (bits != 1 || literal->value > 1) return std::nullopt;
                value = literal->value;
            } else if (const auto * variable = expression.As<ir::_Var_>()) {
                const auto binding = scope_.scalars.find(variable->name);
                if (binding == scope_.scalars.end() || !binding->second.emitted_bits ||
                    binding->second.declaration->type() != variable->type() || !variable->expr_fields().empty())
                    return std::nullopt;
                identity = binding->second.declaration;
                node.emitted_bits = binding->second.emitted_bits;
            } else {
                switch (kind) {
#define SCALAR_NODE(Op) case ir::IrNodeTy::Op:
                    SCALAR_NODE(Add) SCALAR_NODE(Sub) SCALAR_NODE(Mul) SCALAR_NODE(Div) SCALAR_NODE(Mod)
                    SCALAR_NODE(Min) SCALAR_NODE(Max) SCALAR_NODE(EQ) SCALAR_NODE(NE) SCALAR_NODE(LT)
                    SCALAR_NODE(LE) SCALAR_NODE(GT) SCALAR_NODE(GE) SCALAR_NODE(And) SCALAR_NODE(Or)
                    SCALAR_NODE(Not) SCALAR_NODE(Cast) SCALAR_NODE(Select)
#undef SCALAR_NODE
                        break;
                    default: return std::nullopt;
                }
                const auto fields = expression->expr_fields();
                for (size_t i = 0; i < fields.size(); ++i) {
                    const bool lazy = (kind == ir::IrNodeTy::Select && i > 0) ||
                                      ((kind == ir::IrNodeTy::And || kind == ir::IrNodeTy::Or) && i == 1);
                    if (!child(*fields[i], !lazy) || !nodes_[node.children.back()].scalar) return std::nullopt;
                }
                if (kind == ir::IrNodeTy::Mod) {
                    const auto * divisor = expression.As<ir::Mod>()->b().As<ir::IntImm>();
                    if (!divisor || divisor->value <= 0 || divisor->value > std::numeric_limits<int32_t>::max())
                        return std::nullopt;
                    // The emitter recognizes this original literal and may
                    // print a bitmask. Never replace its divisor with a Let.
                    node.eager[1] = false;
                    const bool mask = (divisor->value & (divisor->value - 1)) == 0;
                    node.emitted_bits = std::max(32, nodes_[node.children[0]].emitted_bits);
                    if (!mask) node.emitted_bits = std::max(node.emitted_bits, nodes_[node.children[1]].emitted_bits);
                } else if (kind == ir::IrNodeTy::Add || kind == ir::IrNodeTy::Sub || kind == ir::IrNodeTy::Mul ||
                           kind == ir::IrNodeTy::Div) {
                    node.emitted_bits = std::max({ 32, nodes_[node.children[0]].emitted_bits,
                                                  nodes_[node.children[1]].emitted_bits });
                } else if (kind == ir::IrNodeTy::Min || kind == ir::IrNodeTy::Max) {
                    node.emitted_bits = std::max(nodes_[node.children[0]].emitted_bits, nodes_[node.children[1]].emitted_bits);
                } else if (kind == ir::IrNodeTy::Select) {
                    node.emitted_bits = std::max(nodes_[node.children[1]].emitted_bits, nodes_[node.children[2]].emitted_bits);
                } else if (kind != ir::IrNodeTy::Cast) node.emitted_bits = 1;
            }
        }
        const Key key{ kind, ScalarBits(expression.type()), node.emitted_bits, expression->get_index(), value,
                       reinterpret_cast<uintptr_t>(identity), node.children };
        const auto [interned, inserted] = keys_.emplace(key, nodes_.size());
        if (inserted) nodes_.push_back(std::move(node));
        memo_.emplace(expression.get(), interned->second);
        active_.erase(expression.get());
        return interned->second;
    }

    Expr Rewrite(size_t id, bool use_local) {
        auto & node = nodes_[id];
        if (use_local && node.local.defined()) return node.local;
        if (node.children.empty()) return node.expression;
        std::vector<Expr> children;
        bool changed = false;
        for (auto child : node.children) {
            auto rewritten = Rewrite(child, true);
            changed |= rewritten.get() != nodes_[child].expression.get();
            children.push_back(std::move(rewritten));
        }
        return changed ? Rebuild(node.expression, children) : node.expression;
    }

    const Scope & scope_;
    std::unordered_set<std::string> * names_;
    std::vector<Node> nodes_;
    std::map<Key, size_t> keys_;
    std::unordered_map<const ir::IrNode *, size_t> memo_;
    std::unordered_set<const ir::IrNode *> active_;
};

bool ShareBlock(BlockRef block, Scope scope, const ir::stmt::_For_ * worker,
                 std::unordered_set<std::string> * names) {
    if (!block.defined()) return false;
    bool changed = false;
    std::vector<StmtRef> statements;
    std::unordered_set<std::string> local_names;
    for (const auto & statement : block->stmts()) {
        if (statement.isa<ir::stmt::For>()) {
            const auto loop = statement.as<ir::stmt::For>();
            auto inner = scope;
            const int bits = loop.operator->() == worker ? 64 : loop->for_type() == ir::ForType::Serial ? 32 : 0;
            inner.scalars[loop->loop_var()->name] = { loop->loop_var().get(), bits };
            changed |= ShareBlock(loop->body(), std::move(inner), worker, names);
        } else if (statement.isa<ir::stmt::IfThenElse>()) {
            const auto branch = statement.as<ir::stmt::IfThenElse>();
            changed |= ShareBlock(branch->true_case(), scope, worker, names);
            changed |= ShareBlock(branch->false_case(), scope, worker, names);
        } else if (statement.isa<ir::stmt::Let>()) {
            const auto binding = statement.as<ir::stmt::Let>();
            if (const auto * variable = binding->symbol().As<ir::_Var_>()) {
                const int bits = local_names.insert(variable->name).second && binding->body().defined()
                                     ? ScalarBits(variable->type()) : 0;
                scope.scalars[variable->name] = { variable, bits };
            }
        } else if (statement.isa<ir::stmt::Alloc>()) {
            const auto * buffer = statement.as<ir::stmt::Alloc>()->destination().As<ir::_Buffer_>();
            if (buffer) scope.buffers[buffer->name] = buffer->dtype;
        } else if (statement.isa<ir::stmt::Evaluate>()) {
            const auto evaluate = statement.as<ir::stmt::Evaluate>();
            if (const auto * call = evaluate->value().As<ir::Call>()) {
                if (const auto * name = EpilogueRoot(*call)) scope.epilogues.insert(*name);
            }
            auto replacement = StatementSharing(scope, names).Run(evaluate);
            if (!replacement.empty()) {
                statements.insert(statements.end(), replacement.begin(), replacement.end());
                changed = true;
                continue;
            }
        }
        statements.push_back(statement);
    }
    if (changed) block->set_stmts(statements);
    return changed;
}

}  // namespace

void ShareTileScalars(ir::LoweredFunc function, const common::Target & target) {
    if (!function.defined() || !function->body_block.defined() || target.bits != common::Target::Bit::k64) return;
    Scope scope;
    std::unordered_set<std::string> names;
    const auto reserve = [&](const std::string & name) {
        names.insert(name);
        // Buffer declarations may remove their leading underscore in EmitC.
        if (!name.empty() && name.front() == '_') names.insert(name.substr(1));
    };
    for (const auto & argument : function->args) {
        reserve(argument.name());
        if (argument.is_var()) {
            const auto variable = argument.var_arg();
            const auto [binding, inserted] = scope.scalars.emplace(
                variable->name, Binding{ variable.get(), ScalarBits(variable->type()) });
            if (!inserted) binding->second.emitted_bits = 0;
        } else if (argument.is_buffer()) scope.buffers[argument.buffer_arg()->name] = argument.buffer_arg()->dtype;
    }
    for (const auto & buffer : function->temp_bufs) {
        reserve(buffer->name);
        scope.buffers[buffer->name] = buffer->dtype;
    }
    for (const auto & expression : ir::ir_utils::CollectIRNodesWithoutTensor(
             function->body, [](const Expr * value) {
                 return value->As<ir::_Var_>() || value->As<ir::Call>() ||
                        value->As<ir::_Tensor_>() || value->As<ir::_Buffer_>();
             })) {
        if (const auto * variable = expression.As<ir::_Var_>()) reserve(variable->name);
        if (const auto * tensor = expression.As<ir::_Tensor_>()) {
            reserve(tensor->name);
            if (tensor->buffer.defined()) reserve(tensor->buffer->name);
        }
        if (const auto * buffer = expression.As<ir::_Buffer_>()) reserve(buffer->name);
        if (const auto * call = expression.As<ir::Call>()) {
            if (const auto * name = StringAttr(*call, "spe.epilogue_name")) reserve(*name);
        }
    }
    const ir::stmt::_For_ * worker = nullptr;
    const auto & body = function->body_block->stmts();
    if (body.size() == 1 && body.front().isa<ir::stmt::For>()) {
        const auto loop = body.front().as<ir::stmt::For>();
        if (loop->for_type() == ir::ForType::Parallel) worker = loop.operator->();
    }
    if (ShareBlock(function->body_block, std::move(scope), worker, &names)) {
        VerifyTileLoopBounds(function->body_block);
        function->body = ir::ConvertStmtBlockToExprBlock(function->body_block);
    }
}

}  // namespace cinn::hlir::spe
