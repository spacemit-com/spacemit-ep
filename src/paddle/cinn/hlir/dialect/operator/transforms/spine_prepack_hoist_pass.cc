// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_prepack_hoist_pass.h"

#include <algorithm>
#include <unordered_set>
#include <utility>
#include <vector>

#include "paddle/common/enforce.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_constant_preparation.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/core/type.h"
#include "paddle/pir/include/dialect/control_flow/ir/cf_op.h"

namespace cinn::dialect::ir {

void FoldAssignValueViewParameters(::pir::Block & block, const std::vector<::pir::Value> * graph_outputs) {
    for (auto & op : block) {
        const auto & name = op.name();
        if ((name != "pd_op.reshape" && name != "pd_op.squeeze" && name != "pd_op.unsqueeze") ||
            op.num_operands() != 2) {
            continue;
        }
        const auto values = ::paddle::dialect::ReadAssignValueIntegers(op.operand_source(1));
        if (!values) {
            continue;
        }
        const char * attribute = name == "pd_op.reshape" ? "shape" : "axis";
        const auto previous = op.attribute(attribute);
        PADDLE_ENFORCE_EQ(!previous || ::paddle::dialect::GetPdIntegerArray(previous) == *values, true,
                          ::common::errors::InvalidArgument("{} has conflicting literal and attribute values for {}",
                                                            name, attribute));
        op.set_attribute(attribute, ::paddle::dialect::MakePdAttribute(
                                        ::paddle::dialect::PdAttributeKind::kInt64Array, *values));
        op.operand(1).set_source({});
    }

    if (graph_outputs) {
        for (auto it = block.begin(); it != block.end();) {
            auto & op = *it++;
            if (op.name() == "pd_op.assign_value" && op.num_results() == 1 && op.result(0).use_empty() &&
                std::find(graph_outputs->begin(), graph_outputs->end(), op.result(0)) == graph_outputs->end()) {
                op.Erase();
            }
        }
    }
}

namespace {

using ::paddle::dialect::ModuleInitOp;

class PrepackHoistPass : public ::pir::Pass {
  public:
    explicit PrepackHoistPass(std::vector<::pir::Value> initializers)
        : ::pir::Pass("spine_prepack_hoist_pass", /*opt_level=*/2),
          initializers_(std::move(initializers)),
          initializer_set_(initializers_.begin(), initializers_.end()) {}

    bool CanApplyOn(::pir::Operation * op) const override { return op->isa<::pir::ModuleOp>(); }

    void Run(::pir::Operation * op) override {
        auto * block = &op->dyn_cast<::pir::ModuleOp>().block();

        auto * outputs =
            ::pir::GraphOutputs(*this);

        // Reopen an existing preparation region before collecting new work.
        // Flatten at its original position so its dependencies remain ordered;
        // all old results become their yielded values until the single combined
        // region below restores the boundary. Never emit a second module_init.
        ::pir::Operation * existing_init = nullptr;
        for (auto & sub : *block) {
            if (sub.isa<ModuleInitOp>()) {
                PADDLE_ENFORCE_EQ(existing_init, nullptr,
                                  ::common::errors::InvalidArgument("prepack hoist expects at most one module_init"));
                existing_init = &sub;
            }
        }
        std::unordered_set<::pir::Operation *> existing_preparation;
        if (existing_init) {
            auto * body = existing_init->dyn_cast<ModuleInitOp>().body();
            PADDLE_ENFORCE_EQ(body->empty(), false,
                              ::common::errors::InvalidArgument("module_init needs a yield terminator"));
            auto & yield = body->back();
            PADDLE_ENFORCE_EQ(yield.isa<::pir::YieldOp>(), true,
                              ::common::errors::InvalidArgument("module_init needs a yield terminator"));
            PADDLE_ENFORCE_EQ(yield.num_operands(), existing_init->num_results(),
                              ::common::errors::InvalidArgument("module_init yield/result arity mismatch"));
            // Init owns materialized results, not aliases of external buffers.
            // Validate all exports before changing any result handles.
            for (uint32_t i = 0; i < existing_init->num_results(); ++i) {
                const auto value = yield.operand_source(i);
                auto * producer = value ? value.defining_op() : nullptr;
                PADDLE_ENFORCE_EQ(producer != nullptr && producer->GetParent() == body, true,
                                  ::common::errors::InvalidArgument(
                                      "module_init must yield values materialized by its body"));
            }
            for (uint32_t i = 0; i < existing_init->num_results(); ++i) {
                const auto old_value = existing_init->result(i);
                const auto value = yield.operand_source(i);
                old_value.ReplaceAllUsesWith(value);
                if (outputs) {
                    for (auto & output : *outputs) {
                        if (output == old_value) { output = value; }
                    }
                }
            }
            while (&body->front() != &yield) {
                auto * prepared = &body->front();
                existing_preparation.insert(prepared);
                prepared->MoveTo(block, *existing_init);
            }
            existing_init->Erase();
        }
        FoldAssignValueViewParameters(*block, outputs);
        std::unordered_set<::pir::Value>       constants = initializer_set_;
        if (const auto * tensors = ::pir::GraphTensors(*this)) {
            for (auto value : tensors->Initializers()) {
                constants.insert(value);
            }
        }
        std::unordered_set<::pir::Operation *> candidate_set;
        std::vector<::pir::Operation *>        candidates;
        for (auto & sub : *block) {
            if (existing_preparation.count(&sub) != 0 || HasConstantPreparationInputs(&sub, constants)) {
                candidates.push_back(&sub);
                candidate_set.insert(&sub);
                for (uint32_t i = 0; i < sub.num_results(); ++i) { constants.insert(sub.result(i)); }
            }
        }
        if (candidates.empty()) {
            return;
        }

        // Export only live boundary values. In particular, an internal multiply
        // feeding a divide must remain an edge inside the init region.
        std::vector<::pir::Value> yielded;
        std::vector<::pir::Type> result_types;
        for (auto * candidate : candidates) {
            for (uint32_t i = 0; i < candidate->num_results(); ++i) {
                auto value = candidate->result(i);
                bool external = outputs && std::find(outputs->begin(), outputs->end(), value) != outputs->end();
                for (auto use = value.use_begin(); use != value.use_end(); ++use) {
                    external |= candidate_set.count(use->owner()) == 0;
                }
                if (external) {
                    yielded.push_back(value);
                    result_types.push_back(value.type());
                }
            }
        }
        ::pir::Builder builder(::pir::IrContext::Instance(), block);
        builder.SetInsertionPointToStart(block);
        auto init = builder.Build<ModuleInitOp>(result_types);
        for (std::size_t i = 0; i < yielded.size(); ++i) {
            auto                          value = yielded[i];
            std::vector<::pir::OpOperand> external_uses;
            for (auto use = value.use_begin(); use != value.use_end(); ++use) {
                if (candidate_set.count(use->owner()) == 0) {
                    external_uses.push_back(*use);
                }
            }
            for (auto use : external_uses) {
                use.set_source(init.result(static_cast<uint32_t>(i)));
            }
            if (outputs) {
                for (auto & output : *outputs) {
                    if (output == value) {
                        output = init.result(static_cast<uint32_t>(i));
                    }
                }
            }
        }
        auto * init_body = init.body();
        for (auto * candidate : candidates) {
            candidate->MoveTo(init_body, init_body->end());
        }
        builder.SetInsertionPointToBlockEnd(init_body);
        builder.Build<::pir::YieldOp>(yielded);

        // Initialization owns the source, but each invocation owns its output
        // buffers. Give every output index a distinct SSA write, including
        // repeated aliases and constants alongside ordinary runtime outputs.
        if (outputs) {
            builder.SetInsertionPointToBlockEnd(block);
            for (auto & output : *outputs) {
                if (output && output.defining_op() == init.operation()) {
                    output = builder.Build<::paddle::dialect::CopyOp>(output).result(0);
                }
            }
        }
    }

  private:
    std::vector<::pir::Value>        initializers_;
    std::unordered_set<::pir::Value> initializer_set_;
};

}  // namespace

std::unique_ptr<::pir::Pass> CreatePrepackHoistPass(std::vector<::pir::Value> initializers) {
    return std::make_unique<PrepackHoistPass>(std::move(initializers));
}

}  // namespace cinn::dialect::ir
