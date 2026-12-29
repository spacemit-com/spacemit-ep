// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/slice_to_split_pass.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/slice_candidate.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/dialect/shape/utils/shape_analysis.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

using Dims = std::vector<int64_t>;

struct GroupKey {
    Value   source;
    int64_t axis = 0;
};

struct Section {
    int64_t                  start = 0;
    int64_t                  end   = 0;
    std::vector<Operation *> slices;
};

bool TryFoldGroup(Block &                             block,
                  const GroupKey &                    key,
                  const std::vector<SliceCandidate> & group,
                  std::vector<Value> *                outputs,
                  ShapeConstraintIRAnalysis *         shape_analysis) {
    if (group.size() < 2) {
        return false;
    }
    const auto    src_type = key.source.type().cast<DenseTensorType>();
    const Dims    src_dims = ::common::vectorize<int64_t>(src_type.dims());
    const int64_t extent   = src_dims[static_cast<size_t>(key.axis)];

    // Group by unique [start, end) intervals so duplicate identical slices can
    // share the same split output while rejecting any partial overlap.
    std::map<std::pair<int64_t, int64_t>, std::vector<Operation *>> by_interval;
    Operation *                                                     earliest       = group.front().op;
    size_t                                                          earliest_order = group.front().order;
    for (const auto & item : group) {
        by_interval[{ item.start, item.end }].push_back(item.op);
        if (item.order < earliest_order) {
            earliest_order = item.order;
            earliest       = item.op;
        }
    }
    if (by_interval.size() < 2) {
        return false;
    }

    std::vector<Section> sections;
    sections.reserve(by_interval.size());
    int64_t cursor = 0;
    for (auto & [bounds, slices] : by_interval) {
        if (bounds.first != cursor) {
            return false;
        }
        cursor = bounds.second;
        sections.push_back({ bounds.first, bounds.second, std::move(slices) });
    }
    if (cursor != extent) {
        return false;
    }

    auto *     ctx  = earliest->ir_context();
    const auto info = ctx->GetRegisteredOpInfo("pd_op.split");
    if (!info) {
        return false;
    }

    std::vector<Attribute> section_attrs;
    std::vector<Type>      result_types;
    section_attrs.reserve(sections.size());
    result_types.reserve(sections.size());
    for (const auto & sec : sections) {
        const int64_t len = sec.end - sec.start;
        section_attrs.push_back(Int64Attribute::get(ctx, len));
        Dims dims                           = src_dims;
        dims[static_cast<size_t>(key.axis)] = len;
        result_types.push_back(DenseTensorType::get(ctx, src_type.dtype(), ::common::make_ddim(dims),
                                                    src_type.data_layout(), src_type.lod(), src_type.offset()));
    }

    AttributeMap attrs;
    attrs["axis"]  = Int64Attribute::get(ctx, key.axis);
    attrs["split"] = ArrayAttribute::get(ctx, section_attrs);
    auto * split   = Operation::Create({ key.source }, attrs, result_types, info);
    if (!split) {
        return false;
    }
    block.insert(Block::Iterator(*earliest), split);

    for (size_t i = 0; i < sections.size(); ++i) {
        const Value split_out = split->result(static_cast<uint32_t>(i));
        if (shape_analysis != nullptr) {
            for (Operation * slice : sections[i].slices) {
                if (shape_analysis->TryGetShapeOrDataForValue(slice->result(0)) != nullptr) {
                    shape_analysis->ShareShapeOrData(slice->result(0), split_out);
                    break;
                }
            }
        }
        for (Operation * slice : sections[i].slices) {
            ReplaceValueAndOutputs(slice->result(0), split_out, outputs);
            slice->Erase();
        }
    }
    return true;
}

class SliceToSplitPass : public Pass {
  public:
    SliceToSplitPass() : Pass("slice_to_split_pass", 2) {}

    bool CanApplyOn(Operation * op) const override { return op != nullptr && op->isa<ModuleOp>(); }

    void Run(Operation * module) override {
        auto module_op = module ? module->dyn_cast<ModuleOp>() : ModuleOp{};
        if (!module_op) {
            return;
        }
        auto &                      block          = module_op.block();
        auto *                      outputs        = ::pir::GraphOutputs(*this);
        ShapeConstraintIRAnalysis * shape_analysis = nullptr;
        if (auto * program = module->GetParentProgram()) {
            shape_analysis = &ShapeAnalysisManager::Instance().Get(program);
        }

        // Fixed-point rescan: folding a slice group erases its slices, which
        // may be the source values of downstream nested slices. Re-scanning
        // after each fold avoids stale Value handles and also allows duplicate-
        // slice merges to expose new foldable downstream groups.
        bool changed = false;
        do {
            changed = false;
            std::vector<GroupKey>                    keys;
            std::vector<std::vector<SliceCandidate>> groups;
            size_t                                   order = 0;
            for (auto & op : block) {
                SliceCandidate cand;
                if (!ExtractSliceCandidate(&op, order++, &cand)) {
                    continue;
                }
                size_t idx = 0;
                for (; idx < keys.size(); ++idx) {
                    if (keys[idx].source == cand.source && keys[idx].axis == cand.axis) {
                        break;
                    }
                }
                if (idx == keys.size()) {
                    keys.push_back({ cand.source, cand.axis });
                    groups.emplace_back();
                }
                groups[idx].push_back(cand);
            }

            for (size_t i = 0; i < keys.size(); ++i) {
                if (TryFoldGroup(block, keys[i], groups[i], outputs, shape_analysis)) {
                    changed = true;
                    break;
                }
            }
        } while (changed);
    }
};

}  // namespace

std::unique_ptr<Pass> CreateSliceToSplitPass() {
    return std::make_unique<SliceToSplitPass>();
}

}  // namespace pir

REGISTER_IR_PASS(slice_to_split_pass, pir::SliceToSplitPass);
