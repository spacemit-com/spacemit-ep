// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <type_traits>

#include "spacemit_ep_core.h"

// The JIT kit supplies the kernel scalar types and the unary operation ABI
// used by the config factory below.
#include "spe_kernel_data_types.h"
#include "spe_kernel_op_types.h"

// The single definition of everything the host and the JIT-compiled region
// share: the runtime context, the descriptor types passed to whole operators,
// and the call-site helpers the generated source uses. The generated
// translation unit includes this header instead of re-deriving any of it, so a
// host/runtime/JIT mismatch is a compile error rather than a silent ODR
// divergence.
namespace mlir::speir {

// Shared by the host and installed JIT kit, including the DLTensor
// whole-operator call contract and region pointer and site tables.
// Bump when the layout or entry-point contract changes; independent of EP SONAME.
inline constexpr uint32_t kSpineCompilerRuntimeABIVersion = 1;

using SpineCompilerAllocWithIdFn = void * (*) (int64_t executor_handle,
                                               int64_t allocation_id,
                                               int64_t size_bytes,
                                               int64_t memory_type) noexcept;
using SpineCompilerFreeWithIdFn  = void (*)(int64_t executor_handle, int64_t allocation_id, void * buffer) noexcept;

// Plain allocator hooks: the executor's AllocateData(size, type) / ReleaseData(data, type)
// without the id-keyed reuse the two hooks above provide. A block obtained here is NOT
// registered in the executor's managed table, so its owner must release it (or hand it to
// something that will); it is tracked only for teardown, and it is never zeroed. Whole
// operators use these from their Prepare entry point, and the generated Init releases the
// previous generation through the matching free hook. The two families are separate
// contracts and must not be mixed: a pointer obtained through alloc_with_id_fn may only be
// released by the executor's own id-keyed teardown, never through free_fn. The EPC runtime
// keeps the two families apart in the same way, in two separate ledgers: plain blocks are
// released from its teardown ledger and id-keyed blocks from its own id table.
using SpineCompilerAllocFn = void * (*) (int64_t executor_handle, int64_t size_bytes, int64_t memory_type) noexcept;
using SpineCompilerFreeFn  = void (*)(int64_t executor_handle, void * buffer, int64_t memory_type) noexcept;

// One context per region executor. Under the EP the region executor owns both
// pointer tables and their tensor arenas, and these fields only borrow them.
// The standalone EPC runtime keeps the same field contract but splits ownership
// differently: the constant table and its arena belong to the loaded model
// (shared, read-only, possibly an mmap of the prepacked weights), while the
// intermediate table, the site table and the model's own blocks belong to the
// per-run context. See doc/tile_compiler/spine_epc_runtime.md.
// Init/Prepare/Launch and destruction must be serialized through completion of
// the previous Future.
struct SpineCompilerRuntimeContext {
    uint32_t abi_version;
    uint32_t struct_size;
    int64_t  executor_handle;
    void *   stream;
    uint32_t num_threads;
    uint32_t reserved;
    void *   launch_future;

    void (*profile_group_fn)(int64_t handle, int64_t group_id, int64_t tid, int64_t is_begin);
    void (*dump_tensor_fn)(int64_t      handle,
                           int64_t      group_id,
                           const char * name,
                           const void * data,
                           int64_t      numel,
                           int64_t      elem_bytes);

    SpineCompilerAllocWithIdFn alloc_with_id_fn;
    // Reserved for deferred release. The host currently binds a no-op; generated
    // code never calls it, including on failure. Executor destruction releases all.
    SpineCompilerFreeWithIdFn  free_with_id_fn;

    void ** constant_buffer;
    int64_t constant_buffer_count;
    void ** intermediate_buffer;
    int64_t intermediate_buffer_count;

    // One slot per whole-operator CALL SITE in the generated unit, indexed by the
    // contiguous ordinal the lowering assigned that site. Generated Init allocates the
    // table, zeroes every slot, and publishes it only after success. The EPC runtime
    // skips Init, so there the per-run context allocates and zeroes this table before
    // ForwardPrepare and releases it when it is destroyed; the generated
    // ForwardPrepare then calls each site's Prepare entry point once, on the host thread,
    // before any launch, and the operator stores its own context in its slot. Forward
    // only reads site metadata; each worker may write its exclusive scratch slice.
    // A slot is either null (Prepare has not run or has failed) or a live
    // pointer this table's operator allocated through alloc_fn; the next Init releases
    // every final non-null slot through free_fn before replacing the table. A
    // serialized Prepare may transactionally replace a plain site block; failure
    // preserves the old slot, success publishes the new block before freeing the old.
    //
    // contrib_operator_ctx_count is the number of call sites, NOT a capacity and not a
    // per-worker multiple: every worker of a launch shares the same slot.
    void ** contrib_operator_ctx;
    int64_t contrib_operator_ctx_count;

    SpineCompilerAllocFn alloc_fn;
    SpineCompilerFreeFn  free_fn;
};

static_assert(std::is_standard_layout_v<SpineCompilerRuntimeContext>);
static_assert(std::is_trivially_copyable_v<SpineCompilerRuntimeContext>);

// A whole operator exposes two entry points over this struct, and the generated
// unit declares exactly those two symbols:
//
//   int32_t Prepare(SpineCompilerRuntimeContext* rt_ctx, int64_t site_ordinal,
//                   const DLTensor* inputs, int64_t input_size,
//                   const DLTensor* outputs, int64_t output_size,
//                   const char* attributes);
//     `attributes` is the PIR op's own attribute set, serialized at compile time as
//     `key=value;...` in sorted key order (int64, bool and string attributes only).
//     It carries what the descriptors cannot: the raw's declared layout, the class
//     and grid counts, and whatever a later operator adds. Prepare parses it -- once
//     per region compile, not per call -- and rejects anything it does not
//     recognize or cannot reconcile with the descriptors, so a hand-written call
//     cannot talk the kernel into reading an axis order the compiler never bound.
//     Runs once per region compile, on the host thread, before any storage exists for the
//     region's outputs and intermediate buffers. Every descriptor therefore carries
//     metadata only -- shape, strides, rank, dtype -- with data == nullptr: the generated
//     Prepare has no access to any storage expression, and no buffer is bound yet, so the
//     operator cannot cache an address even by mistake. It allocates its own context with
//     rt_ctx->alloc_fn, stores it in rt_ctx->contrib_operator_ctx[site_ordinal], and
//     returns 0; a non-zero return fails the region's Prepare and the host refuses to
//     launch. Its descriptors are validated exactly like a Forward descriptor except that
//     data must be null. Serialized Prepare may transactionally grow its single raw
//     block: allocate and configure a replacement, publish the slot, then free the old
//     block through free_fn. Failure preserves the old slot and metadata. Callers
//     reread the slot after success. Init/EPC teardown releases the final block.
//
//   void Forward(spert::Context* ctx, void* operator_ctx,
//                const DLTensor* inputs, int64_t input_size,
//                const DLTensor* outputs, int64_t output_size);
//     Runs once per launch worker, after Prepare, with the slot's value. The context
//     metadata is read-only here; a worker may write its exclusive planned scratch.
//     Forward may not write the slot, allocate, or free.
namespace speoperator {
// Generic whole-operator shared-workspace binder. Scans every prepared site in
// runtime->contrib_operator_ctx[0..contrib_operator_ctx_count), allocates at
// most one id-keyed shared per-worker workspace sized to the maximum demand
// across sites (via runtime->alloc_with_id_fn using allocation_id), and binds
// every site to that aligned base and uniform per-worker stride. Returns 0 on
// success, -1 on contract/validation error, and -2 on allocation failure.
int32_t BindContribOperatorWorkspace(SpineCompilerRuntimeContext * runtime, int64_t allocation_id);
}  // namespace speoperator

// Kernel ABI params that take a decayed pointer to per-call runtime data — the
// v2 window kernels' `const T* const*` input row tables and spe_unary's
// `void* config` — are fed by TEMPORARIES constructed at the call site: a
// prvalue's lifetime spans the whole full-expression containing the kernel
// call, so the pointer is valid for exactly that call and there is no shared
// slot a later call could overwrite. SpineTemp materializes a by-value helper
// result and hands back a NON-const pointer (the unary ABI's config param is
// `void*`, which a `const T*` will not convert to).
template <typename T> inline std::remove_reference_t<T> * SpineTemp(T && value) {
    return &value;
}

// Fills the parameters the lowering passes as scalar operands; every other field,
// including the parameters not named by the selected op, keeps its
// value-initialized default.
//
// `precision_mode` selects between two implementations of the SAME op. Its
// meaning is op-specific and only the ops that define it may be given a
// non-zero value:
//   * the quantized integer kernels (sigmoid / swish / gelu) build a
//     256-entry table by evaluating their own per-element polynomial once per
//     int8 code and then gathering, so mode 1 is bit-identical to mode 0 for
//     an i8 -> i8 site.
//   * the f16/f32 kernels select between two DIFFERENT approximations
//     (e.g. high- vs low-precision exp), so mode 1 there is a numerical
//     choice, not a speed-up, and must stay 0 unless a caller asks for it.
//     Floating GeluErf is emitted with mode 0. Preserve explicit mode 1
//     (QuickGELU) for code generated by older compilers.
inline spekernel::spe_unary_config MakeSpineUnaryConfig(spekernel::spe_unary_op op,
                                                        float                   minimum,
                                                        float                   maximum,
                                                        float                   alpha,
                                                        float                   beta,
                                                        int64_t                 precision_mode) {
    spekernel::spe_unary_config config{};
    config.op             = op;
    config.precision_mode = precision_mode;
    if (op == spekernel::spe_unary_op::Clip) {
        config.parameters.Clip.minimum = minimum;
        config.parameters.Clip.maximum = maximum;
    } else if (op == spekernel::spe_unary_op::Swish) {
        config.parameters.Swish.alpha = alpha;
    } else if (op == spekernel::spe_unary_op::HardSigmoid || op == spekernel::spe_unary_op::HardSwish) {
        config.parameters.HardSigmoid.alpha = alpha;
        config.parameters.HardSigmoid.beta  = beta;
    } else if (op == spekernel::spe_unary_op::Shrink) {
        config.parameters.Shrink.bias  = alpha;
        config.parameters.Shrink.lambd = beta;
    } else if (op == spekernel::spe_unary_op::ThresholdedRelu) {
        config.parameters.ThresholdedRelu.alpha = alpha;
    }
    return config;
}

}  // namespace mlir::speir
