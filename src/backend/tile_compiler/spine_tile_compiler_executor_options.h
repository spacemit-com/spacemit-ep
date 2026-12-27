// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "utils/utils.h"

namespace spacemit::epc {
class SpineEpcSink;
}

namespace spacemit::backend {
struct SpineTileCompilerExecutorOptions {
    bool                disable_float16_epilogue{ false };
    int64_t             dense_accuracy_level{ 1 };
    bool                enable_group_profiling{ false };
    bool                enable_group_dump{ false };
    uint32_t            tile_compiler_compile_threads{ 0 };
    std::string         tile_compiler_cxx, tile_compiler_march, tile_compiler_ccpkg_dir;
    epc::SpineEpcSink * epc_sink{ nullptr };
    std::string         epc_target_core_arch;
};
}  // namespace spacemit::backend
