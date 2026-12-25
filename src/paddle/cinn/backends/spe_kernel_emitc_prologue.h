// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// On-demand kernel-ABI declarations for the generated EmitC translation unit.
//
// All mlir::speir::spekernel compile-time declarations (including v2 kernels,
// MEMREF_ARGDEF_* macros, and spe_kernel_block_* tags) come directly from
// #include "spe_kernel_decl.h". CodeGenCSpine asks SpeKernelEmitCDecls() only
// for the mlir::speir::spekernel_ext declarations this region dispatches to,
// placed in the namespace the selector resolved them to.
//
// The per-kernel declaration text MUST stay in sync with the kernel-ext ABI:
//   src/spine_kernel_ext/inc/spe_kernel_ext.h           (ext kernel templates)
//   src/paddle/cinn/backends/kernel_abi.cc              (the kEntries registry)
// A signature drift here breaks the JIT link step, so every registry change
// must cross-check this file.

#pragma once

#include <string>
#include <vector>

#include "spine_kernel_ext/inc/spe_kernel_artifacts.h"

namespace cinn {
namespace backends {

/// One kernel the generated source references, resolved to the dispatch
/// namespace (scope + arch) its declaration must live in.
struct SpeKernelEmitCUse {
    SpeKernelNs ns;
    std::string func_name;
};

/// Emit the inlined kernel-ext ABI declarations for the spekernel_ext kernels
/// in `uses` (deduplicated and grouped by namespace), plus the small ext enum
/// types those declarations reference (spe_resize2d_nearest_mode, etc.).
/// Core spekernel uses are skipped because spe_kernel_decl.h declares them.
std::string SpeKernelEmitCDecls(const std::vector<SpeKernelEmitCUse> & uses);

}  // namespace backends
}  // namespace cinn
