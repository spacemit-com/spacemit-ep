// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/tile_compiler/spine_tile_compiler_runtime.h"
#include "core/core.h"

#include <unistd.h>

#include "backend/tile_compiler/spine_tile_compiler_graph_executor.h"
#include "core/env.h"
extern "C" void spine_profile_group(int64_t, int64_t, int64_t, int64_t);
extern "C" void spine_dump_tensor(int64_t, int64_t, const char *, const void *, int64_t, int64_t);
#include "epc_cli/spine_epc_sink.h"
#include "epc_runtime/spine_epc_format.h"
#include "framework/spine_graph_executor.h"

#include "framework/spine_graph.h"
#include "paddle/cinn/backends/codegen_c_spine_ir.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "spine_kernel_ext/inc/spe_kernel_artifacts.h"
#include "utils/utils.h"

namespace spacemit::backend {

namespace {
constexpr uint32_t kAbiVersion = mlir::speir::kSpineCompilerRuntimeABIVersion;

// Returns the constant arena to zero when this allocation is the one EPC export
// needs a deterministic initial value for. AllocateDataWithId reuses the previous
// generation's memory without clearing it, so the bytes the pack does not
// overwrite would otherwise be whatever the last run left there -- and the bundle
// has to be byte-identical across compilations.
void EpcArenaToZero(SpineTileCompilerRuntime & runtime, int64_t id, void * block, int64_t size) {
    if (!runtime.EpcMode() || block == nullptr) {
        return;
    }
    if (id != cinn::backends::kConstantArena) {
        return;
    }
    std::memset(block, 0, static_cast<size_t>(size));
    runtime.SetEpcConstantArena(block);
}

// Resolve allocation locally: the JIT DSO cannot rely on host symbol visibility,
// and the Spert weak default ignores executor ownership and allocation IDs.
void * AllocateRuntimeBuffer(int64_t handle, int64_t id, int64_t size, int64_t type) noexcept {
    if (handle == 0) {
        return nullptr;
    }
    try {
        void * block =
            reinterpret_cast<SpineTileCompilerRuntime *>(handle)->Executor().AllocateDataWithId(id, size, type);
        // Zeroed BEFORE the generated Init writes the packed weights into it --
        // never after, which would replace those weights with zeros and leave a
        // bundle that is self-consistently wrong.
        EpcArenaToZero(*reinterpret_cast<SpineTileCompilerRuntime *>(handle), id, block, size);
        return block;
    } catch (...) {
        return nullptr;
    }
}

core::SpineTensorDesc BuildTensorDesc(const SpineTileCompilerSession::Binding & binding) {
    SPINE_EXPECT(binding.tensor != nullptr, "TileCompiler binding {0} has no tensor", binding.name);
    SPINE_EXPECT(binding.name.find(char{ 0 }) == std::string::npos, "TileCompiler EPC tensor name contains a NUL");
    auto view = binding.tensor->View();
    view.data = nullptr;
    // Preserve the EPC byte descriptor for logical BOOL ports.
    if (view.dtype == core::dtype::kBool) {
        view.dtype = core::dtype::kUInt8;
    }
    const auto bytes = ::spacemit::epc::EpcCompactTensorBytes(view);
    SPINE_EXPECT(bytes && bytes == static_cast<size_t>(binding.tensor->Info().GetMemSize()),
                 "TileCompiler boundary tensor {0} has invalid EPC geometry or dtype {1}", binding.name,
                 core::DTypeName(view.dtype));
    return { binding.name.c_str(), bytes, SPINE_CACHE_LINE, view };
}

void FreeRuntimeBuffer(int64_t, int64_t, void *) noexcept {}

// The plain pair a whole operator uses for its own per-site context: raw
// AllocateData/ReleaseData, no id-keyed reuse, no zero-fill. The generated Init
// sweeps the previous generation through FreeRuntimeBufferPlain, so the two must
// stay paired -- an operator that allocates through one hook and releases through
// the other would corrupt the executor's managed table.
void * AllocateRuntimeBufferPlain(int64_t handle, int64_t size, int64_t type) noexcept {
    if (handle == 0 || size <= 0 || static_cast<uint64_t>(size) > SIZE_MAX) {
        return nullptr;
    }
    try {
        return reinterpret_cast<SpineTileCompilerRuntime *>(handle)->Executor().AllocateData(
            static_cast<size_t>(size), static_cast<spert::MemType>(type));
    } catch (...) {
        return nullptr;
    }
}

void FreeRuntimeBufferPlain(int64_t handle, void * buffer, int64_t type) noexcept {
    if (handle == 0 || buffer == nullptr) {
        return;
    }
    try {
        reinterpret_cast<SpineTileCompilerRuntime *>(handle)->Executor().ReleaseData(buffer,
                                                                                     static_cast<spert::MemType>(type));
    } catch (...) {
    }
}

std::string RuntimeDumpStem(uint64_t region_id) {
    static std::atomic<uint64_t> sequence{ 0 };
    return ::spacemit::utils::ResolveSpacemitEpDumpPath(
        "", "tile_compiler_" + std::to_string(::getpid()) + "_" + std::to_string(region_id) + "_" +
                std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)));
}

void DumpPirProgram(const ::pir::Program & program, const std::string & dump_stem) {
    if (dump_stem.empty()) {
        return;
    }
    const auto path = std::filesystem::path(dump_stem + "_0_pir.txt");
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream dump(path);
    program.Print(dump);
}
}  // namespace

SpineTileCompilerRuntime::SpineTileCompilerRuntime(SpineTileCompilerGraphExecutor & executor,
                                                   SpineTileCompilerSession &       session) :
    session_(&session),
    executor_(&executor) {}

SpineTileCompilerRuntime::~SpineTileCompilerRuntime() {
    if (launch_future_.valid()) {
        launch_future_.sync();
    }
}

void SpineTileCompilerRuntime::Initialize() {
    auto & executor = *executor_;
    prepared_       = false;
    initialized_    = false;
    SPINE_EXPECT(session_ && session_->imported.program, "TileCompiler dispatch has no PIR program");
    SPINE_EXPECT(executor_ != nullptr, "TileCompiler runtime has no owning executor");
    SPINE_EXPECT(session_->shape_inferred, "TileCompiler dispatch requires shape inference");
    const auto   grid_size          = static_cast<uint32_t>(std::max<int64_t>(1, executor.GetThreadNum()));
    const auto   dump_stem          = RuntimeDumpStem(session_->region_id);
    const auto * toolchain          = executor.GetCompileOptions();
    compile_options_                = {};
    compile_options_.cxx_override   = toolchain->tile_compiler_cxx;
    compile_options_.march_override = toolchain->tile_compiler_march;
    compile_options_.ccpkg_dir      = toolchain->tile_compiler_ccpkg_dir;
    compile_options_.dump_stem      = dump_stem;
    compile_options_.split_units    = toolchain->epc_sink != nullptr;
    // Resolve before lowering: the device inventory determines packing and
    // schedule choices even when the compiler process runs on another ISA.
    compile_options_.resolved       = ResolveSpineEmitCToolchains(compile_options_);
    cinn::hlir::framework::TileCompilerOption option;

    option.target = cinn::common::MakeSpacemiTTarget(executor.GetBackendHandle(), cinn::common::Target::OS::Linux);
    option.target.kernel_capabilities = compile_options_.resolved->device.capabilities;
    option.dump_ir_prefix             = dump_stem;
    option.num_threads                = grid_size;
    option.disable_float16_epilogue   = executor.GetCompileOptions()->disable_float16_epilogue;
    option.compile_threads            = executor.GetCompileOptions()->tile_compiler_compile_threads;
    option.enable_group_profiling     = executor.GetCompileOptions()->enable_group_profiling;
    option.enable_group_dump          = executor.GetCompileOptions()->enable_group_dump;
    DumpPirProgram(*session_->imported.program, dump_stem);
    session_->lowered = std::make_unique<cinn::hlir::framework::TileCompilerLowerResult>(
        cinn::hlir::framework::TileCompilerLowerWithMetadata(session_->imported, option));
    // Generated code addresses scratch as ctx->shared_buffer().data + offset.
    // Reject plans that would write past a worker's shared buffer.
    const std::size_t scratch_bytes = session_->lowered->local_scratch_bytes;
    const std::size_t shared_bytes  = executor.GetSharedMemSize();
    SPINE_EXPECT(scratch_bytes <= shared_bytes,
                 "TileCompiler per-worker scratch of {0} bytes exceeds the {1}-byte shared buffer; "
                 "the tile plan must stage less data per tile",
                 scratch_bytes, shared_bytes);
    BuildAndCompile();
    session_->dispatched_shape_key = session_->inferred_shape_key;
    session_->dispatched           = true;
    prepared_                      = false;
}

void SpineTileCompilerRuntime::BuildAndCompile() {
    // Use precisely the order frozen for bufferization's external_index.
    // Specialization can introduce new constants or remove their last uses.
    const auto & imported = session_->imported;
    const auto & sources  = imported.constant_bindings.sources;
    input_ptrs_.clear();
    output_ptrs_.clear();
    cinn::backends::SpineEmitCHostConfig host_config;
    host_config.region_id           = session_->region_id;
    host_config.abi_version         = kAbiVersion;
    host_config.grid_size           = static_cast<uint32_t>(std::max<int64_t>(1, executor_->GetThreadNum()));
    host_config.arch                = executor_->GetCoreInfoU64();
    host_config.kernel_capabilities = compile_options_.resolved->device.capabilities;
    host_config.init_arch = SpineEmitCHostMachine() == "x86_64" ? 0 : cinn::backends::HostArch(host_config.arch);
    host_config.input_tensor_count       = static_cast<int64_t>(session_->runtime_inputs.size());
    host_config.initializer_tensor_count = static_cast<int64_t>(sources.size());
    host_config.output_tensor_count      = static_cast<int64_t>(session_->runtime_outputs.size());
    host_config.enable_group_profiling   = executor_->GetCompileOptions()->enable_group_profiling;
    host_config.enable_group_dump        = executor_->GetCompileOptions()->enable_group_dump;
    request_                             = cinn::backends::BuildSpineEmitCRequest(*session_->lowered, host_config);
    epc_mode_                            = executor_->GetCompileOptions()->epc_sink != nullptr;
    epc_constant_arena_                  = nullptr;
    cinn::backends::InitSpeKernelContext();
    auto codegen_target =
        cinn::common::MakeSpacemiTTarget(executor_->GetBackendHandle(), cinn::common::Target::OS::Linux);
    codegen_target.kernel_capabilities = compile_options_.resolved->device.capabilities;
    cinn::backends::CodeGenCSpine codegen(codegen_target);
    artifact_                 = CompileSpineTileCompilerEmitC(codegen.CompileSpine(session_->lowered->module, request_),
                                                              "tile_compiler", session_->region_id, compile_options_);
    runtime_                  = {};
    runtime_.abi_version      = kAbiVersion;
    runtime_.struct_size      = sizeof(runtime_);
    runtime_.executor_handle  = reinterpret_cast<int64_t>(this);
    runtime_.num_threads      = request_.grid_size;
    runtime_.profile_group_fn = &spine_profile_group;
    runtime_.dump_tensor_fn   = &spine_dump_tensor;
    runtime_.alloc_with_id_fn = &AllocateRuntimeBuffer;
    runtime_.free_with_id_fn  = &FreeRuntimeBuffer;
    runtime_.alloc_fn         = &AllocateRuntimeBufferPlain;
    runtime_.free_fn          = &FreeRuntimeBufferPlain;
    std::vector<const void *> weights;
    weights.reserve(sources.size());
    for (const auto value : sources) {
        const auto type = value.type().dyn_cast<::pir::DenseTensorType>();
        SPINE_EXPECT(type && type.dims().size() >= 0, "TileCompiler initializer requires a ranked dense type");
        const framework::SpineTensorInfo info(cinn::tile_compiler::PirTypeToDType(type.dtype()),
                                              ::common::vectorize<int64_t>(type.dims()));
        const auto                       payload = imported.tensor_data.Find(value);
        SPINE_EXPECT(payload && static_cast<size_t>(info.GetMemSize()) == payload->size() &&
                         (payload->empty() || payload->data()),
                     "TileCompiler missing or invalid initializer at slot {}", weights.size());
        weights.push_back(payload->data());
    }
    prepared_             = false;
    initialized_          = false;
    const int init_status = artifact_.GetInitialize()(&runtime_, weights.empty() ? nullptr : weights.data(),
                                                      static_cast<int64_t>(weights.size()));
    SPINE_EXPECT(init_status == 0, "SpineTileCompilerInit failed with status {0}", init_status);
    initialized_ = true;
    if (epc_mode_) {
        ExportToSink();
    }
    ++compilation_count_;
}

void SpineTileCompilerRuntime::ExportToSink() {
    ::spacemit::epc::SpineEpcSink * sink = executor_->GetCompileOptions()->epc_sink;
    SPINE_EXPECT(sink != nullptr, "EPC export was requested without a registered sink");

    ::spacemit::epc::SpineEpcArtifacts artifacts;
    artifacts.region_id                  = request_.region_id;
    artifacts.symbol_hex                 = cinn::backends::SpineEmitCHexId(request_.region_id);
    artifacts.shared_object              = artifact_.SharedObject().string();
    artifacts.generated_source_text      = artifact_.Unit().forward_source;
    artifacts.generated_init_source_text = artifact_.Unit().init_source;
    artifacts.generated_header_name      = artifact_.Unit().header_name;
    artifacts.generated_header_text      = artifact_.Unit().header;
    artifacts.grid_size                  = request_.grid_size;
    artifacts.arch                       = request_.arch;
    artifacts.core_arch_id               = static_cast<uint64_t>(executor_->GetCoreArchID());
    artifacts.scratch_bytes              = session_->lowered->local_scratch_bytes;
    artifacts.instrumentation_profiling  = request_.enable_group_profiling;
    artifacts.instrumentation_dump       = request_.enable_group_dump;
    artifacts.constant_arena             = epc_constant_arena_;
    artifacts.constant_arena_bytes = static_cast<uint64_t>(session_->lowered->bufferization.constant_arena_bytes());
    artifacts.forward_arena_bytes  = static_cast<uint64_t>(session_->lowered->bufferization.forward_arena_bytes());
    // Read back from the runtime context rather than counted here: Init publishes
    // the site count it actually emitted, and the runtime has to allocate exactly
    // that many slots.
    artifacts.site_count           = runtime_.contrib_operator_ctx_count;
    artifacts.target_core_arch     = executor_->GetCompileOptions()->epc_target_core_arch;
    artifacts.kernel_caps          = compile_options_.resolved->device.kernel_caps;
    artifacts.march                = artifact_.ForwardMarch();

    // The constant list comes from the request that generated the unit, so the
    // manifest's slot order IS the generated table's slot order. The names are
    // diagnostic: the loader matches on the index.
    for (const auto & block : request_.constant_allocation_blocks) {
        for (const auto & tensor : block.tensors) {
            artifacts.constants.push_back(::spacemit::epc::SpineEpcConstantView{
                tensor.buffer_index, tensor.offset, tensor.size, "constant_" + std::to_string(tensor.buffer_index) });
        }
    }
    // The request assigns the slot index in ascending view order across all
    // blocks; sorting restores that order even if a future layout splits the
    // constants over several blocks.
    std::sort(artifacts.constants.begin(), artifacts.constants.end(),
              [](const ::spacemit::epc::SpineEpcConstantView & lhs, const ::spacemit::epc::SpineEpcConstantView & rhs) {
                  return lhs.index < rhs.index;
              });

    for (const auto & binding : session_->runtime_inputs) {
        artifacts.inputs.push_back(BuildTensorDesc(binding));
    }
    for (const auto & binding : session_->runtime_outputs) {
        artifacts.outputs.push_back(BuildTensorDesc(binding));
    }

    sink->Export(artifacts);
}

void SpineTileCompilerRuntime::Prepare() {
    prepared_ = false;
    SPINE_EXPECT(initialized_, "TileCompiler ReDispatch requires successful Init");
    SPINE_EXPECT(session_->dispatched, "TileCompiler ReDispatch before Dispatch");
    if (session_->inferred_shape_key != session_->dispatched_shape_key) {
        SPINE_THROW_EX("SpineTileCompiler shape change is not supported after dispatch");
    }
    SPINE_EXPECT(artifact_.GetPrepare() != nullptr, "EPC export cannot prepare device execution");
    const int prepare_status = artifact_.GetPrepare()(&runtime_);
    SPINE_EXPECT(prepare_status == 0, "SpineTileCompilerForwardPrepare failed with status {0}", prepare_status);
    prepared_ = true;
}

spert::Future SpineTileCompilerRuntime::Launch(spert::Stream * stream, uint32_t num_threads) {
    SPINE_EXPECT(artifact_.GetForward() != nullptr, "SpineTileCompiler dispatch is not initialized");
    SPINE_EXPECT(prepared_, "SpineTileCompiler dispatch is not prepared");
    input_ptrs_.clear();
    input_ptrs_.reserve(session_->runtime_inputs.size());
    for (const auto & input : session_->runtime_inputs) {
        SPINE_EXPECT(input.tensor != nullptr, "TileCompiler input {0} is not bound", input.name);
        input_ptrs_.push_back(input.tensor->GetBufferRaw());
    }
    output_ptrs_.clear();
    output_ptrs_.reserve(session_->runtime_outputs.size());
    for (const auto & output : session_->runtime_outputs) {
        SPINE_EXPECT(output.tensor != nullptr, "TileCompiler output {0} is not bound", output.name);
        output_ptrs_.push_back(output.tensor->GetBufferRaw());
    }
    runtime_.stream          = stream;
    runtime_.num_threads     = num_threads;
    runtime_.launch_future   = &launch_future_;
    const int forward_status = artifact_.GetForward()(
        &runtime_, input_ptrs_.empty() ? nullptr : input_ptrs_.data(), static_cast<int64_t>(input_ptrs_.size()),
        output_ptrs_.empty() ? nullptr : output_ptrs_.data(), static_cast<int64_t>(output_ptrs_.size()));
    if (forward_status != 0 && launch_future_.valid()) {
        launch_future_.sync();
    }
    SPINE_EXPECT(forward_status == 0, "SpineTileCompilerForward failed with status {0}", forward_status);
    return std::move(launch_future_);
}
}  // namespace spacemit::backend
