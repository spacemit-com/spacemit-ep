// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// ort header files
#include "utils/utils.h"

#include "backend/spine_executor_factory.h"
#include "core/core.h"
#include "core/cpu_utils.h"
#include "frontend/onnxruntime/onnxruntime_wraptypes.h"

namespace onnxruntime {

class SpaceMITExecutionProviderInfo {
  public:
    SpaceMITExecutionProviderInfo() : SpaceMITExecutionProviderInfo(std::unordered_map<std::string, std::string>{}) {}

    explicit SpaceMITExecutionProviderInfo(const std::unordered_map<std::string, std::string> & po);

    int64_t InterThreadNum() const;
    int64_t IntraThreadNum() const;

    static ProviderOptions ToProviderOptions(const SpaceMITExecutionProviderInfo & info);

    std::vector<std::string> disable_op_types{};
    std::vector<int>         intra_thread_affinity{};
    std::vector<std::string> disable_op_names{};

    bool    disable_float16_epilogue{ false };
    bool    disable_tls_release{ false };
    bool    dump_subgraphs{ false };
    bool    use_global_thread_pool{ false };
    bool    use_triton{ false };
    int64_t dense_accuracy_level{ 1 };
    int64_t shape_bucket_size{ ::spacemit::operator_impl::SpineDefaultExecutorOptions::kDefaultShapeBucketSize };
    // TileCompiler host-side compile fan-out; 0 = auto (see env.h).
    int64_t tile_compiler_compile_threads{ 0 };

    // Canonical device overrides after resolving provider/env aliases (env.h).
    // Empty selects the current mode/backend default.
    std::string tile_compiler_cxx;
    std::string tile_compiler_march;
    std::string tile_compiler_ccpkg_dir;

    std::string dump_tensors_prefix;
    std::string debug_profile_prefix;
    std::string spert_backend;
    // Non-empty requires the selected compiler backend to export a single
    // whole-model region through the EPC sink.
    std::string epc_dir;

    ::spacemit::backend::SpineImplBackendKind impl_backend{ ::spacemit::backend::SpineImplBackendKind::kDefaultImpl };
    spert::BackendHandle                      backend_handle{};
    SpineArchInfoDef                          core_arch_info{ .value = 0 };

  protected:
    int64_t         inter_thread_num{ 1 };
    mutable int64_t intra_thread_num{ -1 };
};

/// Parsed provider options. The EP used to wrap these in an IExecutionProviderFactory,
/// which is an ORT-internal interface a plugin cannot implement; the options are now
/// handed straight to SpacemitEp at construction time.
struct SpaceMITProviderFactoryCreator {
    static SpaceMITExecutionProviderInfo Create(const std::unordered_map<std::string, std::string> & provider_options) {
        return SpaceMITExecutionProviderInfo{ provider_options };
    }
};
}  // namespace onnxruntime
