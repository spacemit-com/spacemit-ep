// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_weight_copy_pass.h"

#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "paddle/cinn/hlir/dialect/operator/transforms/spine_constant_preparation.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/operation.h"

namespace cinn::dialect::ir {
namespace {

using ::paddle::dialect::CastOp;
using ::paddle::dialect::Conv2dDirectPackWeightOp;
using ::paddle::dialect::Conv2dDwPackWeightOp;
using ::paddle::dialect::Conv2dGdwPackWeightOp;
using ::paddle::dialect::Conv2dMmt4dPackWeightOp;
using ::paddle::dialect::CopyOp;
using ::paddle::dialect::MatmulMmt4dPackWeightOp;
using ::paddle::dialect::ModuleInitOp;

// Ops that already materialize their own constant at init time (the weight
// packs) or are themselves constant-fed transform ops (the bias cast, a copy) —
// their initializer operand must NOT get an extra copy. module_init has no
// initializer operands but is listed defensively.
bool HasPrepackSemantics(::pir::Operation * op) {
    return op->isa<::paddle::dialect::Conv1dTransposeMmt4dPackWeightOp>() ||
           op->isa<::paddle::dialect::Conv3dTransposeMmt4dPackWeightOp>() ||
           op->isa<::paddle::dialect::Conv2dTransposeMmt4dPackWeightOp>() ||
           op->isa<::paddle::dialect::Conv1dTransposeSubpixelPackWeightOp>() ||
           op->isa<::paddle::dialect::Conv2dTransposeSubpixelPackWeightOp>() || op->isa<Conv2dMmt4dPackWeightOp>() || op->isa<::paddle::dialect::Conv1dMmt4dPackWeightOp>() || op->isa<::paddle::dialect::Conv3dMmt4dPackWeightOp>() || op->isa<Conv2dDirectPackWeightOp>() ||
           op->isa<MatmulMmt4dPackWeightOp>() || op->isa<Conv2dDwPackWeightOp>() || op->isa<Conv2dGdwPackWeightOp>() || op->isa<CastOp>() ||
           op->isa<CopyOp>() || op->isa<ModuleInitOp>();
}

class WeightCopyPass : public ::pir::Pass {
  public:
    explicit WeightCopyPass(std::vector<::pir::Value> initializers)
        : ::pir::Pass("spine_weight_copy_pass", /*opt_level=*/2),
          initializers_(std::move(initializers)) {}

    bool CanApplyOn(::pir::Operation * op) const override { return op->isa<::pir::ModuleOp>(); }

    void Run(::pir::Operation * op) override {
        auto * block = &op->dyn_cast<::pir::ModuleOp>().block();
        std::unordered_set<::pir::Value> initializer_set(initializers_.begin(), initializers_.end());
        if (const auto * tensors = ::pir::GraphTensors(*this)) {
            for (auto value : tensors->Initializers()) {
                initializer_set.insert(value);
            }
        }
        if (initializer_set.empty()) {
            return;
        }

        // Snapshot the block before mutating it so an inserted copy is never
        // revisited as a consumer.
        std::vector<::pir::Operation *> consumers;
        for (auto & sub : *block) {
            consumers.push_back(&sub);
        }

        std::unordered_set<::pir::Value>       constants = initializer_set;
        std::unordered_set<::pir::Operation *> constant_preparation;
        for (auto * consumer : consumers) {
            if (HasConstantPreparationInputs(consumer, constants)) {
                constant_preparation.insert(consumer);
                for (uint32_t i = 0; i < consumer->num_results(); ++i) { constants.insert(consumer->result(i)); }
            }
        }

        ::pir::Builder builder(::pir::IrContext::Instance(), block);
        // CSE already ran before this pass. Materialize each immutable source
        // once at its first use.
        std::unordered_map<::pir::Value, ::pir::Value> copies;
        const auto materialize = [&](::pir::Value source) {
            auto & copy = copies[source];
            if (!copy) copy = builder.Build<CopyOp>(source).result(0);
            return copy;
        };
        for (auto * consumer : consumers) {
            // Import and port materialization can already have emitted Copy.
            // Keep the first dominating copy.
            if (consumer->isa<CopyOp>() && initializer_set.count(consumer->operand_source(0))) {
                const auto [it, inserted] = copies.emplace(consumer->operand_source(0), consumer->result(0));
                if (!inserted) {
                    ::pir::ReplaceValueAndOutputs(consumer->result(0), it->second, ::pir::GraphOutputs(*this));
                    consumer->Erase();
                }
                continue;
            }
            if (HasPrepackSemantics(consumer) || constant_preparation.count(consumer) != 0) {
                continue;
            }
            for (uint32_t i = 0; i < consumer->num_operands(); ++i) {
                const ::pir::Value operand = consumer->operand_source(i);
                if (!operand || initializer_set.count(operand) == 0) {
                    continue;
                }
                builder.set_insertion_point(consumer);
                consumer->operand(i).set_source(materialize(operand));
            }
        }
        // Graph outputs have no SSA consumer. They still need owned storage
        // before hoisting, because Forward cannot retain an initializer pointer.
        if (::pir::GraphOutputs(*this) != nullptr) {
            auto & outputs = *::pir::GraphOutputs(*this);
            builder.SetInsertionPointToBlockEnd(block);
            for (auto & output : outputs) {
                if (initializer_set.count(output) == 0) {
                    continue;
                }
                output = materialize(output);
            }
        }
    }

  private:
    std::vector<::pir::Value> initializers_;
};

}  // namespace

std::unique_ptr<::pir::Pass> CreateWeightCopyPass(std::vector<::pir::Value> initializers) {
    return std::make_unique<WeightCopyPass>(std::move(initializers));
}

}  // namespace cinn::dialect::ir
