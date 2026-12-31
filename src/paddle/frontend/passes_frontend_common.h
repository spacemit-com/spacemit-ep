// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include <cstdint>

#include "paddle/fluid_meta/pir/transforms/general/qdq_policy.h"
#include "paddle/frontend/spine_graph_importer.h"

namespace cinn::tile_compiler {

struct FrontendPassOptions {
    enum class Inference { kAroundStructure, kDeferred };
    Inference inference{Inference::kAroundStructure};
    bool fp32_attention_to_fp16{false};
    ::pir::QdqPolicy qdq;
    bool move_attention_casts{false};
    bool             expand_attention_fp16_region{ false };
    bool             fuse_patch_embed{ false };
};

FrontendPassOptions DefaultFrontendOptions(int64_t dense_accuracy_level);
FrontendPassOptions TileFrontendOptions(int64_t dense_accuracy_level);

// Structural passes run the shared binder when enabled. Optional bindings
// and Max transport belong to the tail of RunPassesFrontendCommon.
void RunPassesFrontendStructure(::pir::Program * program, ::pir::PirGraphContext graph,
                                const ::pir::QdqPolicy & options = {},
                                bool fp32_attention_to_fp16 = false);

// The import result owns all bindings for the duration of this pipeline.
void RunPassesFrontendCommon(SpineGraphImportResult & imported, const FrontendPassOptions & options = {});

}  // namespace cinn::tile_compiler
