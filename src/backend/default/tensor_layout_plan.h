// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/tensor_layout.h"
#include "paddle/frontend/spine_graph_importer.h"

namespace spacemit::operator_impl {
// Default-local ownership recipes. Analyze runs once on finalized PIR; Resolve
// evaluates dimensions only and never changes an admitted storage relationship.
class TensorLayoutPlan {
  public:
    struct Resolved {
        pir::Value   root;
        TensorLayout layout;
        int64_t      offset{ 0 };
    };

    struct Group {
        pir::Value              root;
        std::vector<pir::Value> members;
        size_t                  begin{ SIZE_MAX }, end{ 0 };
    };

    void Analyze(const cinn::tile_compiler::SpineGraphImportResult & imported, bool parallel_stages = true);
    void Resolve(std::vector<Resolved> & out) const;

    pir::Value Root(pir::Value value) const;

    bool AliasOnly(const pir::Operation * operation) const { return aliases_.count(operation); }

    const std::vector<pir::Value> & Values() const { return values_; }

    size_t ValueCount() const { return values_.size(); }

    const std::vector<Group> & Groups() const { return groups_; }

    // Workers visit forward indices in the listed order, synchronizing between
    // stages. Every multi-item stage has a common direct PIR predecessor.
    const std::vector<std::vector<size_t>> & Stages() const { return stages_; }

    // Execution epoch used for lifetime intervals (stage when parallel_stages,
    // sequential op index when single-worker). Returns SIZE_MAX for non-exec ops.
    size_t OperationEpoch(size_t op_index) const { return op_epochs_.at(op_index); }

    size_t LifetimeEpochCount() const { return lifetime_epochs_; }

  private:
    struct PartitionSpec {
        const pir::Operation *  op{ nullptr };
        int64_t                 axis{ 0 };
        std::vector<pir::Value> sections;
    };

    struct Recipe {
        pir::Value parent;
        // A slice can be imposed on a reshaped producer root by a Concat.
        pir::Value slice_shape;
        size_t     partition_id{ SIZE_MAX };
        int64_t    axis{ -1 };
        size_t     section{ 0 };
        // True when this value is an exact ordered Concat rejoin of a complete Split partition.
        bool       is_full_rejoin{ false };
    };

    struct CompiledPartition {
        int64_t               axis{ 0 };
        std::vector<uint32_t> section_value_ids;
    };

    struct CompiledRecipe {
        uint32_t value_id{ 0 };
        uint32_t parent_id{ UINT32_MAX };
        uint32_t root_id{ 0 };
        uint32_t slice_shape_id{ 0 };
        uint32_t partition_id{ UINT32_MAX };
        uint32_t section_index{ 0 };
        int64_t  axis{ -1 };
    };

    void             BuildStages();
    void             FreezeRecipes();
    bool             Valid() const;
    bool             Compact(pir::Value value) const;
    int64_t          GuaranteedContiguousSuffix(pir::Value value, std::unordered_set<pir::Value> & visiting) const;
    bool             Disjoint(pir::Value a, pir::Value b) const;
    bool             Exact(pir::Value a, pir::Value b) const;
    bool             Reshapeable(pir::Value source, pir::Value destination) const;
    const Resolved & ResolveOne(pir::Value value, std::unordered_map<pir::Value, Resolved> & cache) const;

    bool                                       analyzed_{ false };
    std::vector<pir::Value>                    values_, outputs_;
    std::vector<pir::Operation *>              operations_;
    std::unordered_set<pir::Value>             borrowed_;
    std::unordered_map<pir::Value, Recipe>     recipes_;
    std::vector<PartitionSpec>                 partition_specs_;
    std::unordered_set<const pir::Operation *> aliases_;
    std::vector<Group>                         groups_;
    std::vector<std::vector<size_t>>           stages_;
    std::vector<size_t>                        op_epochs_;
    size_t                                     lifetime_epochs_{ 0 };

    // Frozen dense layout structures built at the end of Analyze().
    std::unordered_map<pir::Value, uint32_t> value_index_;
    std::vector<uint32_t>                    root_ids_;
    std::vector<CompiledPartition>           compiled_partitions_;
    std::vector<CompiledRecipe>              compiled_recipes_;
};
}  // namespace spacemit::operator_impl
