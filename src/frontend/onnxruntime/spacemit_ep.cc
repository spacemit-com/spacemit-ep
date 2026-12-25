// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "frontend/onnxruntime/spacemit_ep.h"

#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include <google/protobuf/wire_format_lite.h>

#include "core/env.h"
#include "epc_cli/spine_epc_sink.h"
#include "framework/spine_graph_partitioning.h"
#include "frontend/onnxruntime/ort_graph_importer.h"
#include "spacemit_ep_core.h"

#include "backend/spine_executor_factory.h"
#include "utils/utils.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

namespace {

// FNV-1a over length-delimited graph fields gives generated symbols a stable
// identity without depending on ORT's private fused-node naming convention.
class GraphFingerprint final : public google::protobuf::io::CopyingOutputStream {
  public:
    void Add(std::string_view field) {
        Append(std::to_string(field.size()) + ":");
        Append(field);
    }

    void Add(const google::protobuf::MessageLite & message) {
        // Preserve the original serialized field and its length prefix without
        // allocating a second weight-sized serialization buffer.
        Append(std::to_string(message.ByteSizeLong()) + ":");
        AppendMessage(message);
    }

    void Add(const ::spacemit::framework::SpineGraph::Initializer & initializer) {
        const auto & metadata = *initializer.data;
        if (!initializer.borrowed || metadata.has_raw_data()) {
            Add(metadata);
            return;
        }

        // ORT's numeric import emits only dims, data_type and name before raw_data.
        // Hash the same length-delimited wire field without copying its payload
        // into the metadata proto or invoking its lazy compatibility reader.
        using Wire  = google::protobuf::internal::WireFormatLite;
        using Coded = google::protobuf::io::CodedOutputStream;
        constexpr auto tag =
            Wire::MakeTag(ONNX_NAMESPACE::TensorProto::kRawDataFieldNumber, Wire::WIRETYPE_LENGTH_DELIMITED);
        const auto raw = initializer.RawData();
        SPINE_EXPECT(raw.size() <= INT32_MAX, "Initializer exceeds the protobuf size limit");
        uint8_t header[Coded::StaticVarintSize32<tag>::value + Coded::StaticVarintSize32<INT32_MAX>::value];
        auto *  end            = Coded::WriteTagToArray(tag, header);
        end                    = Coded::WriteVarint32ToArray(static_cast<uint32_t>(raw.size()), end);
        const auto header_size = static_cast<size_t>(end - header);
        const auto size        = metadata.ByteSizeLong() + header_size + raw.size();
        SPINE_EXPECT(size <= INT32_MAX, "Initializer exceeds the protobuf size limit");
        Append(std::to_string(size) + ":");
        AppendMessage(metadata);
        Append({ reinterpret_cast<const char *>(header), header_size });
        Append(raw);
    }

    uint64_t Value() const { return hash_; }

  private:
    void AppendMessage(const google::protobuf::MessageLite & message) {
        google::protobuf::io::CopyingOutputStreamAdaptor stream(this);
        SPINE_EXPECT(message.SerializeToZeroCopyStream(&stream) && stream.Flush(), "Cannot fingerprint graph metadata");
    }

    bool Write(const void * buffer, int size) override {
        Append({ static_cast<const char *>(buffer), static_cast<size_t>(size) });
        return true;
    }

    void Append(std::string_view bytes) {
        for (unsigned char byte : bytes) {
            hash_ ^= byte;
            hash_ *= UINT64_C(1099511628211);
        }
    }

    uint64_t hash_ = UINT64_C(14695981039346656037);
};

}  // namespace

uint64_t GraphModelHash(const ::spacemit::framework::SpineGraph & graph) {
    GraphFingerprint fingerprint;
    for (const auto & entry : graph.Source().operator_sets) {
        fingerprint.Add(entry.first);
        fingerprint.Add(std::to_string(entry.second));
    }
    for (auto index : graph.GetSpineNodesInTopologicalOrder()) {
        const auto * node = graph.GetSpineNode(index);
        fingerprint.Add(node->Name());
        fingerprint.Add(node->OpDomain());
        fingerprint.Add(node->OpType());
        fingerprint.Add(std::to_string(node->SinceVersion()));
        for (const auto & args : { node->Inputs(), node->Outputs() }) {
            fingerprint.Add(std::to_string(args.size()));
            for (const auto * arg : args) {
                fingerprint.Add(arg ? arg->Name() : std::string());
                fingerprint.Add(arg && arg->GetDeclaredType() ? arg->GetDeclaredType()->SerializeAsString() :
                                                                std::string());
            }
        }
        for (const auto & attribute : node->Attributes()) {
            fingerprint.Add(attribute.first);
            fingerprint.Add(attribute.second);
        }
    }
    for (const auto & [name, initializer] : graph.Initializers()) {
        fingerprint.Add(name);
        SPINE_EXPECT(initializer.data != nullptr, "Initializer data missing before fingerprinting: {}", name);
        fingerprint.Add(initializer);
    }
    return fingerprint.Value();
}

namespace {

void ValidateEpcRegion(const ::spacemit::framework::SpineGraph & graph) {
    const auto check_static = [&graph](const std::vector<::spacemit::framework::SpineTensor *> & tensors,
                                       const char * role, bool skip_initializers) {
        for (const auto * tensor : tensors) {
            if (!tensor || (skip_initializers && graph.IsInitializer(tensor->Name()))) {
                continue;
            }
            SPINE_EXPECT(tensor->HasKnownRank(), "EPC export: {} '{}' has unknown rank", role, tensor->Name());
            const auto shape = tensor->Dim();
            SPINE_EXPECT(!shape.empty(), "EPC export: {} '{}' is a rank-0 scalar", role, tensor->Name());
            for (const auto dim : shape) {
                SPINE_EXPECT(dim > 0, "EPC export: {} '{}' is not fully static", role, tensor->Name());
            }
        }
    };
    check_static(graph.GetGraphInputs(), "input", true);
    check_static(graph.GetGraphOutputs(), "output", false);
}

::spacemit::backend::SpineExecutorConfiguration ExecutorConfiguration(const SpaceMITExecutionProviderInfo & info,
                                                                      uint64_t model_hash) {
    ::spacemit::backend::SpineExecutorConfiguration config;
    config.kind               = info.impl_backend;
    auto & runtime            = config.runtime;
    runtime.backend_handle    = info.backend_handle;
    runtime.core_arch_info    = info.core_arch_info;
    runtime.num_threads       = info.IntraThreadNum();
    runtime.model_hash        = model_hash;
    runtime.enable_graph_dump = info.dump_subgraphs;
    if (!info.dump_tensors_prefix.empty()) {
        runtime.dump_tensors_prefix = info.dump_tensors_prefix;
    }
    config.default_impl.disable_float16_epilogue = info.disable_float16_epilogue;
    config.default_impl.disable_quick_gelu       = info.disable_quick_gelu;
    config.default_impl.dense_accuracy_level     = info.dense_accuracy_level;
    config.default_impl.shape_bucket_size        = info.shape_bucket_size;
    auto & tile                                  = config.tile_compiler;
    tile.disable_float16_epilogue                = info.disable_float16_epilogue;
    tile.disable_quick_gelu                      = info.disable_quick_gelu;
    tile.dense_accuracy_level                    = info.dense_accuracy_level;
    tile.enable_group_profiling                  = !info.debug_profile_prefix.empty();
    tile.enable_group_dump                       = !info.dump_tensors_prefix.empty();
    tile.tile_compiler_compile_threads =
        static_cast<uint32_t>(std::max<int64_t>(0, info.tile_compiler_compile_threads));
    tile.tile_compiler_cxx       = info.tile_compiler_cxx;
    tile.tile_compiler_march     = info.tile_compiler_march;
    tile.tile_compiler_ccpkg_dir = info.tile_compiler_ccpkg_dir;
    tile.epc_target_core_arch    = spert::backend_name(info.backend_handle);
    return config;
}

}  // namespace

SpacemitEp::SpacemitEp(const OrtApi & ort_api, const OrtEpApi & ep_api, const SpaceMITExecutionProviderInfo & info) :
    // Value-initialize the base struct. Every optional vtable slot must start as nullptr;
    // leaving them uninitialized hands ONNX Runtime garbage function pointers.
    OrtEp{},
    ort_api_(ort_api),
    ep_api_(ep_api),
    info_(info),
    op_manager_(info.disable_op_types, info.disable_op_names) {
    ort_version_supported        = ORT_API_VERSION;
    GetName                      = GetNameImpl;
    GetPreferredDataLayout       = GetPreferredDataLayoutImpl;
    ShouldConvertDataLayoutForOp = ShouldConvertDataLayoutForOpImpl;
    GetCapability                = GetCapabilityImpl;
    Compile                      = CompileImpl;
    ReleaseNodeComputeInfos      = ReleaseNodeComputeInfosImpl;
    OnRunStart                   = OnRunStartImpl;
    OnRunEnd                     = OnRunEndImpl;

    auto intra_thread_num = info.IntraThreadNum();
    auto inter_thread_num = info.InterThreadNum();
    if (!spine_profile_ && !info.debug_profile_prefix.empty()) {
        auto profile_file_name  = fmt::format("{0}_{1}.json", info.debug_profile_prefix,
                                              absl::FormatTime("%Y%m%d_%H%M%S", absl::Now(), absl::LocalTimeZone()));
        auto profile_thread_num = inter_thread_num * intra_thread_num + 1;
        spine_profile_ = std::make_unique<::spacemit::core::SpineProfile>(profile_file_name, profile_thread_num);
        spine_profile_->StartProfiling();
    }
}

SpacemitEp::~SpacemitEp() {
    compute_info_handles_.clear();
    if (spine_profile_) {
        try {
            spine_profile_->EndProfiling();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "SpacemiT-EP: failed to finish profiling: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "SpacemiT-EP: unknown exception while finishing profiling\n");
        }
    }
}

OrtStatus * ORT_API_CALL SpacemitEp::OnRunStartImpl(OrtEp * this_ptr, const OrtRunOptions * /*run_options*/) noexcept {
    auto & ep = *static_cast<SpacemitEp *>(this_ptr);
    try {
#if defined(__riscv)
        // A60 core IDs refer to the native K1 topology, not a simulated host backend.
        if (ep.info_.core_arch_info.fields.core_arch_id == SpineCoreArchID::CoreArchA60) {
            const ::spacemit::utils::spine_hash_set<int> common_core_ids = { 4, 5, 6, 7 };
            const int                                    cur_cpu         = sched_getcpu();
            if (common_core_ids.find(cur_cpu) == common_core_ids.end()) {
                ::spacemit::utils::SetSchedAffinity({ 4, 5, 6, 7 });
            }
        }
#endif

        if (ep.spine_profile_) {
            ep.spine_profile_start_points_[std::this_thread::get_id()] = ep.spine_profile_->StartPoint(0);
        }
        return nullptr;
    } catch (const std::exception & e) {
        return ep.ort_api_.CreateStatus(ORT_EP_FAIL, e.what());
    } catch (...) {
        return ep.ort_api_.CreateStatus(ORT_EP_FAIL, "SpacemiT-EP: unknown exception in OnRunStart");
    }
}

OrtStatus * ORT_API_CALL SpacemitEp::OnRunEndImpl(OrtEp * this_ptr,
                                                  const OrtRunOptions * /*run_options*/,
                                                  bool /*sync_stream*/) noexcept {
    auto & ep = *static_cast<SpacemitEp *>(this_ptr);
    try {
        if (ep.spine_profile_) {
            auto start = ep.spine_profile_start_points_.find(std::this_thread::get_id());
            if (start != ep.spine_profile_start_points_.end()) {
                const auto start_point = start->second;
                ep.spine_profile_start_points_.erase(start);
                ep.spine_profile_->EndPoint(::spacemit::core::SpineEventCategory::SESSION_EVENT, "model_session",
                                            start_point, {}, 0);
            }
        }
        return nullptr;
    } catch (const std::exception & e) {
        return ep.ort_api_.CreateStatus(ORT_EP_FAIL, e.what());
    } catch (...) {
        return ep.ort_api_.CreateStatus(ORT_EP_FAIL, "SpacemiT-EP: unknown exception in OnRunEnd");
    }
}

// ---------------------------------------------------------------------------
// OrtEp vtable
// ---------------------------------------------------------------------------

const char * ORT_API_CALL SpacemitEp::GetNameImpl(const OrtEp * this_ptr) noexcept {
    (void) this_ptr;
    return "SpacemiTExecutionProvider";
}

OrtStatus * ORT_API_CALL SpacemitEp::GetPreferredDataLayoutImpl(OrtEp *           this_ptr,
                                                                OrtEpDataLayout * preferred_data_layout) noexcept {
    (void) this_ptr;
    if (preferred_data_layout == nullptr) {
        return nullptr;
    }
    // The SpeRT kernels consume NHWC. ONNX Runtime inserts the transposes at the EP boundary
    // based on this declaration; without it the fused node is treated as NCHW and channel and
    // spatial dimensions come out permuted.
    *preferred_data_layout = OrtEpDataLayout_NHWC;
    return nullptr;
}

OrtStatus * ORT_API_CALL SpacemitEp::ShouldConvertDataLayoutForOpImpl(OrtEp *         this_ptr,
                                                                      const char *    domain,
                                                                      const char *    op_type,
                                                                      OrtEpDataLayout target_data_layout,
                                                                      int *           should_convert) noexcept {
    (void) this_ptr;
    (void) domain;
    (void) op_type;
    (void) target_data_layout;
    // Leave the decision to ONNX Runtime's default heuristics.
    if (should_convert != nullptr) {
        *should_convert = -1;
    }
    return nullptr;
}

OrtStatus * ORT_API_CALL SpacemitEp::GetCapabilityImpl(OrtEp *                 this_ptr,
                                                       const OrtGraph *        graph,
                                                       OrtEpGraphSupportInfo * graph_support_info) noexcept {
    if (this_ptr == nullptr || graph == nullptr || graph_support_info == nullptr) {
        return nullptr;
    }
    auto & ep = *static_cast<SpacemitEp *>(this_ptr);
    try {
        return ep.DoGetCapability(*graph, *graph_support_info);
    } catch (const std::exception & e) {
        return ep.ort_api_.CreateStatus(ORT_EP_FAIL, e.what());
    } catch (...) {
        return ep.ort_api_.CreateStatus(ORT_EP_FAIL, "SpacemiT-EP: unknown exception in GetCapability");
    }
}

OrtStatus * SpacemitEp::DoGetCapability(const OrtGraph & graph, OrtEpGraphSupportInfo & graph_support_info) {
    frontend::OrtGraphImportResult imported;
    if (auto * status =
            frontend::OrtGraphImporter::Import(ort_api_, graph, imported, frontend::OrtImportMode::Capability)) {
        return status;
    }
    auto & spine_graph = *imported.graph;
    model_inputs_.clear();
    for (const auto * input : spine_graph.GetGraphInputs()) {
        if (input && !spine_graph.IsInitializer(input->Name())) {
            model_inputs_.push_back(input->Name());
        }
    }
    model_outputs_.clear();
    for (const auto * output : spine_graph.GetGraphOutputs()) {
        if (output) {
            model_outputs_.push_back(output->Name());
        }
    }
    auto partitions = ::spacemit::framework::GraphPartitioning(
        spine_graph,
        [&](const ::spacemit::framework::SpineNode * node, const ::spacemit::framework::SpineGraph & current) {
            if (&current == &spine_graph && imported.unsupported_nodes.count(node->Index())) {
                return std::make_pair(false, int64_t{ 0 });
            }
            return op_manager_.IsNodeSupported(node, current);
        },
        !info_.epc_dir.empty());
    OrtNodeFusionOptions fusion{};
    fusion.ort_version_supported = ORT_API_VERSION;
    fusion.drop_constant_initializers =
        !info_.epc_dir.empty() || info_.impl_backend == ::spacemit::backend::SpineImplBackendKind::kDefaultImpl;
    for (const auto & partition : partitions) {
        std::vector<const OrtNode *> nodes;
        for (const auto index : partition) {
            nodes.push_back(imported.nodes_by_spine_index.at(index));
        }
        if (auto * status =
                ep_api_.EpGraphSupportInfo_AddNodesToFuse(&graph_support_info, nodes.data(), nodes.size(),
                                                          fusion.drop_constant_initializers ? &fusion : nullptr)) {
            return status;
        }
    }
    return nullptr;
}

OrtStatus * ORT_API_CALL SpacemitEp::CompileImpl(OrtEp *               this_ptr,
                                                 const OrtGraph **     graphs,
                                                 const OrtNode **      fused_nodes,
                                                 size_t                count,
                                                 OrtNodeComputeInfo ** node_compute_infos,
                                                 OrtNode **            ep_context_nodes) noexcept {
    (void) ep_context_nodes;
    if (this_ptr == nullptr || graphs == nullptr || node_compute_infos == nullptr) {
        return nullptr;
    }
    auto & ep = *static_cast<SpacemitEp *>(this_ptr);
    try {
        return ep.DoCompile(graphs, fused_nodes, count, node_compute_infos);
    } catch (const std::exception & e) {
        return ep.ort_api_.CreateStatus(ORT_EP_FAIL, e.what());
    } catch (...) {
        return ep.ort_api_.CreateStatus(ORT_EP_FAIL, "SpacemiT-EP: unknown exception in Compile");
    }
}

OrtStatus * SpacemitEp::DoCompile(const OrtGraph * const * graphs,
                                  const OrtNode * const *  fused_nodes,
                                  size_t                   count,
                                  OrtNodeComputeInfo **    node_compute_infos) {
    const bool epc_mode = !info_.epc_dir.empty();
    const auto replicas = epc_mode ? int64_t{ 1 } : info_.InterThreadNum();
    SPINE_EXPECT(!epc_mode || ::spacemit::epc::ActiveSpineEpcSink(), "EPC compilation requires an export sink");
    const bool is_default  = info_.impl_backend == ::spacemit::backend::SpineImplBackendKind::kDefaultImpl;
    // Both Default and Tile EPC consume immutable sources synchronously.
    // A JIT replica may first initialize long after ORT releases this graph.
    const bool tile_export = epc_mode && info_.impl_backend == ::spacemit::backend::SpineImplBackendKind::kTileCompiler;
    const auto mode =
        is_default || tile_export ? frontend::OrtImportMode::BorrowForCompile : frontend::OrtImportMode::Owned;
    std::vector<std::unique_ptr<ComputeInfoHandle>> pending;
    pending.reserve(count);
    for (size_t graph_index = 0; graph_index < count; ++graph_index) {
        frontend::OrtGraphImportResult imported;
        if (auto * status = frontend::OrtGraphImporter::Import(ort_api_, *graphs[graph_index], imported, mode)) {
            return status;
        }
        if (!imported.unsupported_nodes.empty()) {
            return ort_api_.CreateStatus(ORT_EP_FAIL, imported.unsupported_nodes.begin()->second.c_str());
        }
        auto       graph = std::move(imported.graph);
        const auto hash  = is_default ? uint64_t{ 0 } : GraphModelHash(*graph);
        ::spacemit::backend::CheckAndLegalizeGraph(info_.impl_backend, *graph);
        SPINE_EXPECT(fused_nodes && fused_nodes[graph_index], "Compile requires fused node I/O bindings");
        frontend::OrtGraphBindings bindings;
        if (auto * status =
                frontend::OrtGraphImporter::ReadBindings(ort_api_, *fused_nodes[graph_index], *graph, bindings)) {
            return status;
        }
        const char * node_name = nullptr;
        if (auto * status = ort_api_.Node_GetName(fused_nodes[graph_index], &node_name)) {
            return status;
        }
        const std::string name = node_name && *node_name ? node_name : "FusedNode_" + std::to_string(graph_index);
        graph->SetName(name);
        if (epc_mode) {
            graph->ReorderGraphInputs(model_inputs_);
            graph->ReorderGraphOutputs(model_outputs_);
            ValidateEpcRegion(*graph);
            // The bundle has the source model's port order. Inference sessions
            // instead use the order of the corresponding ORT fused node.
            SPINE_EXPECT(std::is_permutation(model_inputs_.begin(), model_inputs_.end(), bindings.inputs.begin(),
                                             bindings.inputs.end()) &&
                             std::is_permutation(model_outputs_.begin(), model_outputs_.end(), bindings.outputs.begin(),
                                                 bindings.outputs.end()),
                         "EPC export requires all model ports in the compiled region");
            bindings.inputs  = model_inputs_;
            bindings.outputs = model_outputs_;
        }
        if (info_.dump_subgraphs) {
            ONNX_NAMESPACE::ModelProto model;
            model.set_ir_version(graph->Source().ir_version);
            model.mutable_graph()->set_name(name);
            for (const auto & entry : graph->Source().operator_sets) {
                auto * opset = model.add_opset_import();
                opset->set_domain(entry.first);
                opset->set_version(entry.second);
            }
            graph->SetDumpModelProto(std::move(model));
        }
        auto state                           = std::make_unique<NodeFunctionState>();
        state->epc_compile_only              = epc_mode;
        auto configuration                   = ExecutorConfiguration(info_, hash);
        configuration.tile_compiler.epc_sink = epc_mode ? ::spacemit::epc::ActiveSpineEpcSink() : nullptr;
        if (epc_mode && configuration.kind == ::spacemit::backend::SpineImplBackendKind::kSpineMLIRCompiler) {
            configuration.mlir.epc_sink             = configuration.tile_compiler.epc_sink;
            configuration.mlir.epc_target_core_arch = configuration.tile_compiler.epc_target_core_arch;
            configuration.mlir.ccpkg_dir            = info_.tile_compiler_ccpkg_dir;
            configuration.mlir.device_cxx           = info_.tile_compiler_cxx;
            configuration.mlir.device_march         = info_.tile_compiler_march;
        }
        state->subgraphs_executors = ::spacemit::backend::CompilePartition(
            std::move(graph), configuration, bindings.inputs, bindings.outputs, static_cast<size_t>(replicas));
        if (!epc_mode) {
            state->executor_state =
                std::make_unique<::spacemit::frontend::OrtExecutorPool>(static_cast<size_t>(replicas));
        }
        auto handle                          = std::make_unique<ComputeInfoHandle>();
        handle->ep                           = this;
        handle->state                        = std::move(state);
        handle->vtable.ort_version_supported = ORT_API_VERSION;
        handle->vtable.CreateState           = CreateStateImpl;
        handle->vtable.Compute               = ComputeImpl;
        handle->vtable.ReleaseState          = ReleaseStateImpl;
        pending.push_back(std::move(handle));
    }
    // No caller-visible handles until all partitions have successfully
    // detached from the input graphs, including the last replica.
    compute_info_handles_.reserve(compute_info_handles_.size() + count);
    for (size_t i = 0; i < count; ++i) {
        node_compute_infos[i] = &pending[i]->vtable;
        compute_info_handles_.push_back(std::move(pending[i]));
    }
    return nullptr;
}

OrtStatus * ORT_API_CALL SpacemitEp::CreateStateImpl(OrtNodeComputeInfo *    this_ptr,
                                                     OrtNodeComputeContext * compute_context,
                                                     void **                 compute_state) noexcept {
    auto * handle = reinterpret_cast<ComputeInfoHandle *>(this_ptr);
    (void) compute_context;
    // State belongs to this handle. Fused names can change or repeat in nested graphs.
    *compute_state = handle->state.get();
    return nullptr;
}

OrtStatus * ORT_API_CALL SpacemitEp::ComputeImpl(OrtNodeComputeInfo * this_ptr,
                                                 void *               compute_state,
                                                 OrtKernelContext *   kernel_context) noexcept {
    auto * handle = reinterpret_cast<ComputeInfoHandle *>(this_ptr);
    auto & ep     = *handle->ep;

    try {
        auto * node_state = reinterpret_cast<NodeFunctionState *>(compute_state);
        if (node_state == nullptr || kernel_context == nullptr) {
            return ep.ort_api_.CreateStatus(ORT_INVALID_ARGUMENT, "SpacemiT-EP: null compute state or context");
        }

        if (node_state->epc_compile_only) {
            return ep.ort_api_.CreateStatus(ORT_FAIL, "EPC compile-only session cannot run inference");
        }
        size_t executor_index = node_state->executor_state->AcquireExecutor();

        // Every exit path after acquisition must return the slot, otherwise the pool drains
        // and later runs block forever.
        struct ExecutorSlot {
            ::spacemit::frontend::OrtExecutorPool * state;
            size_t                                  index;

            ~ExecutorSlot() { state->ReleaseExecutor(index); }
        } slot_guard{ node_state->executor_state.get(), executor_index };

        auto   intra_thread_num    = ep.info_.IntraThreadNum();
        auto   thread_offset       = static_cast<ptrdiff_t>(executor_index * static_cast<size_t>(intra_thread_num)) + 1;
        auto * subgraph_executor_t = node_state->subgraphs_executors.at(executor_index).get();

        size_t context_num_inputs  = 0;
        size_t context_num_outputs = 0;
        if (OrtStatus * status = ep.ort_api_.KernelContext_GetInputCount(kernel_context, &context_num_inputs);
            status != nullptr) {
            return status;
        }
        if (OrtStatus * status = ep.ort_api_.KernelContext_GetOutputCount(kernel_context, &context_num_outputs);
            status != nullptr) {
            return status;
        }

        const auto session_start_point =
            ep.spine_profile_ ? ep.spine_profile_->StartPoint(thread_offset) : ::spacemit::core::GetTimeNow();

        auto fetch_input = [&](size_t i, void *& buffer, SpineDims & shape, int & data_type,
                               bool & present) -> OrtStatus * {
            present                      = false;
            const OrtValue * input_value = nullptr;
            if (OrtStatus * status = ep.ort_api_.KernelContext_GetInput(kernel_context, i, &input_value);
                status != nullptr) {
                return status;
            }
            if (input_value == nullptr) {
                // Optional input that the model did not supply. Report it as absent rather
                // than contributing a zero-filled entry to the executor's input map.
                return nullptr;
            }
            present                          = true;
            OrtTensorTypeAndShapeInfo * info = nullptr;
            if (OrtStatus * status = ep.ort_api_.GetTensorTypeAndShape(input_value, &info); status != nullptr) {
                return status;
            }
            // Release the type info on every exit path, including the error ones below.
            struct TypeInfoGuard {
                const OrtApi &              api;
                OrtTensorTypeAndShapeInfo * info;
                ~TypeInfoGuard() {
                    if (info != nullptr) {
                        api.ReleaseTensorTypeAndShapeInfo(info);
                    }
                }
            } type_info_guard{ ep.ort_api_, info };

            size_t dim_count = 0;
            if (OrtStatus * status = ep.ort_api_.GetDimensionsCount(info, &dim_count); status != nullptr) {
                return status;
            }
            shape.resize(dim_count);
            if (dim_count > 0) {
                if (OrtStatus * status = ep.ort_api_.GetDimensions(info, shape.data(), dim_count); status != nullptr) {
                    return status;
                }
            }
            ONNXTensorElementDataType element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
            if (OrtStatus * status = ep.ort_api_.GetTensorElementType(info, &element_type); status != nullptr) {
                return status;
            }
            // Hand the tensor's element type back to the caller. Without this the type stays
            // UNDEFINED and every kernel dispatch sees an invalid data type.
            data_type = static_cast<int>(element_type);

            const void * raw = nullptr;
            if (OrtStatus * status = ep.ort_api_.GetTensorData(input_value, &raw); status != nullptr) {
                return status;
            }
            buffer = const_cast<void *>(raw);
            return nullptr;
        };

        SPINE_EXPECT(context_num_inputs == subgraph_executor_t->GetOrderedInputs().size(),
                     "ORT input binding count mismatch");
        std::vector<SpineDims>        input_shapes(context_num_inputs);
        std::vector<DLTensor>         input_views(context_num_inputs);
        std::vector<const DLTensor *> input_bindings(context_num_inputs, nullptr);
        for (const auto & binding : subgraph_executor_t->GetRuntimeInputs()) {
            const auto i = binding.index;

            void * buffer    = nullptr;
            int    data_type = 0;
            bool   present   = false;
            if (auto * status = fetch_input(i, buffer, input_shapes[i], data_type, present)) {
                return status;
            }
            if (!present) {
                continue;
            }
            input_views[i] =
                ::spacemit::core::MakeTensor(buffer, ::spacemit::framework::SpineTensor::ConvertToDType(data_type),
                                             input_shapes[i].size(), input_shapes[i].data());
            input_bindings[i] = &input_views[i];
        }
        subgraph_executor_t->BindInputs(input_bindings);

        if (ep.spine_profile_) {
            subgraph_executor_t->SetProfileThreadOffset(thread_offset);
            subgraph_executor_t->SetProfileHandle(ep.spine_profile_.get());
        }

        subgraph_executor_t->PrepareForRun();

        SPINE_EXPECT(context_num_outputs == subgraph_executor_t->GetOrderedOutputs().size(),
                     "ORT output binding count mismatch");
        std::vector<DLTensor>         output_views(context_num_outputs);
        std::vector<const DLTensor *> output_bindings(context_num_outputs);
        for (size_t i = 0; i < context_num_outputs; ++i) {
            const auto & info         = subgraph_executor_t->GetOutputInfo(i);
            OrtValue *   output_value = nullptr;
            if (auto * status = ep.ort_api_.KernelContext_GetOutput(kernel_context, i, info.shape,
                                                                    static_cast<size_t>(info.ndim), &output_value)) {
                return status;
            }
            SPINE_EXPECT(output_value, "ORT did not allocate a required graph output");
            void * buffer = nullptr;
            if (auto * status = ep.ort_api_.GetTensorMutableData(output_value, &buffer)) {
                return status;
            }
            output_views[i]      = info;
            output_views[i].data = buffer;
            output_bindings[i]   = &output_views[i];
        }
        subgraph_executor_t->BindOutputs(output_bindings);

        if (ep.spine_profile_) {
            ep.spine_profile_->EndPoint(::spacemit::core::SpineEventCategory::SESSION_EVENT,
                                        subgraph_executor_t->GetGraphName() + "_init", session_start_point, {},
                                        thread_offset);
        }

        auto status = subgraph_executor_t->Predict();

        if (!status.ok()) {
            const std::string message(status.message());
            return ep.ort_api_.CreateStatus(ORT_FAIL, message.c_str());
        }
        return nullptr;
    } catch (const std::exception & e) {
        return ep.ort_api_.CreateStatus(ORT_FAIL, e.what());
    } catch (...) {
        return ep.ort_api_.CreateStatus(ORT_EP_FAIL, "SpacemiT-EP: unknown exception in Compute");
    }
}

void ORT_API_CALL SpacemitEp::ReleaseNodeComputeInfosImpl(OrtEp *               this_ptr,
                                                          OrtNodeComputeInfo ** node_compute_infos,
                                                          size_t                num_node_compute_infos) noexcept {
    if (this_ptr == nullptr || node_compute_infos == nullptr) {
        return;
    }
    auto * ep = static_cast<SpacemitEp *>(this_ptr);

    auto & handles = ep->compute_info_handles_;
    handles.erase(std::remove_if(handles.begin(), handles.end(),
                                 [&](const std::unique_ptr<ComputeInfoHandle> & handle) {
                                     for (size_t i = 0; i < num_node_compute_infos; ++i) {
                                         if (node_compute_infos[i] == &handle->vtable) {
                                             return true;
                                         }
                                     }
                                     return false;
                                 }),
                  handles.end());
}

void ORT_API_CALL SpacemitEp::ReleaseStateImpl(OrtNodeComputeInfo * this_ptr, void * compute_state) noexcept {
    (void) this_ptr;
    (void) compute_state;
}

}  // namespace spacemit
}  // namespace onnxruntime
