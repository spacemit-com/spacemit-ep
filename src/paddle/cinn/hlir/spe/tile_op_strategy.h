// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// The single per-`pd_op` lowering entry point for the tile-compiler path. Unlike
// the earlier TileOp-class abstraction (a base class + one subclass per op kind
// carrying a semantic-metadata `TileOpContract`), lowering here is a set of
// plain functions grouped by op category (nn / eltwise / transform), dispatched
// from `LowerOp`. There is no legacy CINN fallback:
// `LowerOp` throws when an op has no spine-kernel lowering.

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "paddle/cinn/common/target.h"
#include "paddle/cinn/common/type.h"
#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/spe/loop_schedule.h"
#include "paddle/cinn/hlir/spe/loop_schedule_declare.h"
#include "paddle/cinn/hlir/spe/tile_tensor_view.h"
#include "paddle/cinn/ir/ir.h"
#include "paddle/cinn/ir/stmt.h"
#include "paddle/cinn/ir/tensor.h"

namespace pir {
class Operation;
}

namespace paddle::dialect {
class Conv2dIm2colMmt4dOp;
class ColSumOp;
class ColScaleOp;
class ColSumColScaleHpOp;
class Conv2dDirectOp;
class Conv2dDwOp;
class Conv2dDwPackWeightOp;
class Conv2dGdwOp;
class Conv2dGdwPackWeightOp;
class Conv2dMmt4dPackWeightOp;
class Conv2dDirectPackWeightOp;
class MatmulMmt4dPackWeightOp;
class MatmulMmt4dConstantOp;
class Pool2DAvgOp;
class Pool2DMaxOp;
class PoolNdGlobalAvgOp;
class PoolNdGlobalMaxOp;
class SEModuleOp;
}  // namespace paddle::dialect

namespace cinn::hlir::spe {

/// Rank-4 conv/pool tensor layout axis indices, derived from an op's
/// `data_format` string. This is the SINGLE source of truth for the
/// `nhwc ? 3 : 1` axis mapping that lowering (nn.cc) and temp-buffer budgeting
/// used to hand-write in several places. Every consumer derives {n, c, h, w}
/// from here, so adding a layout (e.g. NCDHW) only ever touches this one rule.
struct LayoutAxes {
    int n{ 0 };
    int c{ 3 };
    int h{ 1 };
    int w{ 2 };

    /// Rule: NHWC (the spine-path default) maps {n,c,h,w} = {0,3,1,2}; NCHW
    /// maps {0,1,2,3}. Anything that is not explicitly NCHW is treated as NHWC.
    static LayoutAxes From(const std::string & data_format) {
        if (data_format == "NCHW") {
            return { 0, 1, 2, 3 };
        }
        return {};  // NHWC default
    }
};

// Each entry is one original PIR operand use. Attribute and absent entries
// occupy a slot without binding a tensor; repeated source Values stay separate.
enum class OperandSlotKind { kTensor, kAttribute, kAbsent };

struct LoweringOperand {
    uint32_t                              operand_index{ 0 };
    OperandSlotKind                       kind{ OperandSlotKind::kAbsent };
    std::optional<TileStorageView>        tensor;
    std::vector<framework::OperandAccess> accesses;
    // Complete disjoint physical rectangles for an implemented tile-copy input.
    // tensor remains the logical descriptor; these are the actual data sources.
    std::vector<TileStorageView> copy_sources;
};

struct TileInvocationCoverage;

struct OpTileInvocation {
    const ::pir::Operation *     op{ nullptr };
    std::vector<LoweringOperand> operands;  // Original PIR operand slots.
    std::vector<TileOutput>      outputs;   // Original PIR result slots.
    bool                         legacy_access{ false };
    std::string                  legacy_reason;
    std::shared_ptr<const TileInvocationCoverage> coverage;
};

// Prove storage, ownership and complete reads once on the frozen worker grid.
// The opaque proof is consumed by each access helper; changed bindings must be
// verified again before any kernel call can use them.
void VerifyInvocationCoverage(OpTileInvocation * invocation, const std::vector<ir::Var> & indices,
                              const std::vector<int64_t> & extents);
// Prove that every nonempty invocation writes the complete logical output.
// The caller must guard the whole kernel call by a nonempty iteration region;
// inactive workers are allowed, while active partial output regions are not.
void VerifyWholeOutput(const OpTileInvocation & invocation, uint32_t output_index);
// Unlike an intersected access proof, this requires the complete declared input
// domain. Active workers cannot read a clipped logical or available view.
void VerifyWholeOperand(const OpTileInvocation & invocation, uint32_t operand_index, uint32_t access_id,
                        const framework::TensorRegion & full_domain);
void VerifyStorageCopyCoverage(const TileStorageView & source, const TileOutput & destination,
                               const std::vector<ir::Var> & indices, const std::vector<int64_t> & extents);

// Default allow except Softmax input 0's axis-inclusive suffix, YoloDecode
// input 0's suffix from axis 1, Attention/SwinAttention Q/K/V slots 0..2
// (contiguous inner axis with positive row pitch), RotaryEmbedding slots 0..2
// (contiguous inner axis), PermuteExpandSingleAxis input 0 (4D contiguous
// channel axis), and PermuteSingleAxis input 0 (contiguous matrix row when
// using the transpose kernel). Lowering retains its own geometry and kernel
// access checks.
bool AcceptsSectionStorage(const ::pir::Operation & op, uint32_t slot, bool output,
                           const common::Type & dtype, const std::vector<int64_t> & shape,
                           const std::vector<int64_t> & strides_elements);

// Returns true iff `shape` and `strides_elements` are positive, match in rank,
// do not overflow element-span arithmetic, and every varying outer axis starts
// past the inner address span.
bool HasNonOverlappingPositiveStrides(const std::vector<int64_t> & shape,
                                      const std::vector<int64_t> & strides_elements);

// Whether lowering can consume rectangular physical leaves directly on this
// operand slot (via CopyOperandRegion). `output_in_tcm` indicates whether the
// op writes into group-local TCM scratch (required for group-local concat;
// general-axis permute lowers via CopyOperandRegion for both TCM and DDR).
bool SupportsSegmentedTileCopyInput(const ::pir::Operation & op, uint32_t slot, bool output_in_tcm);

// Whether lowering can write disjoint rectangular physical destination leaves
// directly on this result slot (via CopyOperandRegion).
bool SupportsSegmentedTileCopyOutput(const ::pir::Operation & op, uint32_t slot);

// Output-layout capability of the pointwise 2D lowering, independent of axis
// roles. This does not prove invocation coverage or override consumer/ownership
// checks. Shape and physical strides are in elements; unsupported/overflowing
// layouts return false so bufferization can retain materialization.
bool SupportsStridedPointwiseOutput(const ::pir::Operation & op,
                                    const std::vector<int64_t> & shape,
                                    const std::vector<int64_t> & strides_elements);

// The transpose matrix row must remain contiguous for direct and staged
// lowering. Outer row pitches may differ from the logical row length. Admitted
// 1-byte moves handled by direct/staged spe_permute remain dense until all
// specialized int8 permute fast paths honor out_stride.
bool SupportsStridedPermuteOutput(const ::pir::Operation & op,
                                  const std::vector<int64_t> & shape,
                                  const std::vector<int64_t> & strides_elements);

// Output-layout capability of whole-operator forward implementations under
// explicit physical byte strides.
bool SupportsStridedWholeOperatorOutput(const ::pir::Operation & op,
                                        const std::vector<int64_t> & shape,
                                        const std::vector<int64_t> & strides_elements);

// argument_views contains only the runtime INPUT segment, in the exact order
// recorded by SpineLoweredOp. No SSA-value lookup or coordinate inference is
// performed here. The caller binds each view and proves its storage guards.
OpTileInvocation MakeOpTileInvocation(const ::pir::Operation *                        op,
                                      const std::vector<std::optional<std::size_t>> & operand_argument_indices,
                                      const std::vector<TileStorageView> &            argument_views,
                                      const std::vector<TileOutput> &                 outputs,
                                      const framework::OpTileAccess &                 accesses);

// Structural/identity verification only. This does not prove symbolic storage
// containment or semantic coverage, which remain the binder's responsibility.
void                             VerifyOpTileInvocation(const OpTileInvocation & invocation);
const LoweringOperand &          RequireTensorOperand(const OpTileInvocation & invocation, uint32_t slot);
const TileOutput &               RequireOutput(const OpTileInvocation & invocation, uint32_t result);
const framework::OperandAccess & RequireOperandAccess(const LoweringOperand & operand, uint32_t access_id);

void VerifyOperandAccess(const OpTileInvocation & invocation, uint32_t operand_index, uint32_t access_id);
struct NormalizedPointwiseSpan;
// required_guard includes the input availability and output defined/storage
// guards. Prove them from the binder's whole access and output regions plus
// the exact pointwise block construction; never silently drop a symbolic guard.
void VerifyPointwiseAccess(const OpTileInvocation &        invocation,
                           uint32_t                        operand_index,
                           uint32_t                        access_id,
                           const framework::TensorRegion & output_block,
                           const NormalizedPointwiseSpan & normalized);

struct NormalizedWindow2D;
// The binder must supply a proof for this exact op/slot/access, its bound
// storage and complete output iteration region. A normalized block must be a
// subregion produced by MakeOutputAxisBlock with that same descriptor. Static
// false guards are errors; symbolic guards require the binder's coverage proof
// (or a dominating emitted assertion), never an unchecked boolean flag.
void VerifyBlockAccess(const OpTileInvocation &   invocation,
                       uint32_t                   operand_index,
                       uint32_t                   access_id,
                       const NormalizedWindow2D & normalized);

// Prove an additional lowering invariant on the invocation's frozen coverage grid.
void VerifyInvocationPredicate(const OpTileInvocation & invocation, const ir::Expr & predicate);

// Target, frozen schedule and preparation state. All geometry belongs to the
// explicit invocation, never to an operation/tensor-name lookup in context.
struct TileLoweringContext {
    common::Target                      target{ common::Target() };
    // Absent means the target capacity; explicit zero means no schedule
    // headroom. Lowering must never reinterpret zero as absence.
    std::optional<std::size_t>           schedule_budget;
    std::optional<LoopScheduleDecision> external_loop_schedule;

    /// The search's stamped feature plan (design §8.1): the feature INPUT's
    /// residency (kDdr vs kTcmScratch). Both are read DIRECTLY (no staging),
    /// so the plan is a single residency bit. When present the window lowering
    /// cross-validates the source against the input storage view's residency —
    /// a mismatch means the search and the lowering disagree on group topology
    /// and fails loud. Absent = the lowering derives the source locally
    /// (unstamped groups, tests).
    std::optional<ScheduledOpPlan> external_feature_plan;

    // The driver supplies this only when every operand is available at worker
    // entry. An op appends computed preparation here and returns its tile body.
    std::vector<ir::stmt::StmtRef> *           worker_prepare{ nullptr };
    std::optional<framework::WorkerBatchRange> worker_batches;
    // Floating GeluErf precision policy: false (default) selects QuickGelu
    // (precision_mode = 1); true selects exact GeluErf (precision_mode = 0).
    bool                                       disable_quick_gelu{ false };

    /// Per-worker TCM (shared buffer) capacity in bytes, read directly off the
    /// target's backend handle (`spert::backend_info(...).shared_mem_size`) — the
    /// single source of truth, never plumbed through the option/driver layers.
    /// The conv-family lowering derives its M-tile (spatial block) from this:
    /// the larger the M-tile the higher the im2col/pack/mmt4d block reuse,
    /// bounded by the im2col + pack + weight staging footprint.
    std::size_t TcmCapacity() const {
        if (schedule_budget.has_value()) {
            return *schedule_budget;
        }
        return static_cast<std::size_t>(spert::backend_info(target.backend_handle()).shared_mem_size);
    }
};

// --- shared lowering helpers ------------------------------------------------

/// The spine-kernel dtype string for a CINN type (float / double / _spe_fp16_ /
/// bfloat16_t / uint8_t / int32_t / int64_t).
std::string SpeDtypeName(common::Type type);

/// ceil(a / b) as an integer expression (b > 0).
ir::Expr CeilDivExpr(ir::Expr a, int64_t b);

/// A named temporary placeholder tensor (group-local scratch).
ir::Tensor MakeTempTensor(const std::string & name, const std::vector<ir::Expr> & shape, common::Type type);

/// Suffix a scratch-buffer base name with the source op's address so two
/// conv/dwconv ops in one composed region do not collide on the emitted C++
/// local name.
std::string TempName(const std::string & base, const ::pir::Operation * op);

/// Build a spine-kernel `ir::Call` with the given kernel name, runtime read /
/// write args, and `spe.*` attributes (template/geometry arguments). The kernel
/// name is also stored in `spe.kernel`.
ir::Expr MakeSpeCall(std::string                       kernel,
                     std::vector<ir::Expr>             reads,
                     std::vector<ir::Expr>             writes,
                     std::map<std::string, ir::attr_t> attrs);

/// Build a first-class runtime array value.  Arrays are represented by a
/// nested CINN Call so they participate in normal IR traversal/copy/mutation;
/// EmitC recognizes the node structurally and renders the stored expressions
/// in order.  `element_type` is a source token (currently `int64_t`).
ir::Expr MakeSpeArray(std::vector<ir::Expr> elements, std::string element_type = "int64_t");

/// Same node rendered as `std::array<T,N>{...}.data()`: for a kernel ABI
/// parameter that takes a decayed pointer to the VALUES (for example
/// spe_im2col_pack_2d's `const int64_t* input_shape`). The temporary lives to
/// the end of the full-expression containing the kernel call, so the pointer
/// is valid for exactly that call — unlike `spe.array_pointer`, which decays
/// an array OF pointers.
ir::Expr MakeSpeArrayPointer(std::vector<ir::Expr> elements, std::string element_type = "int64_t");

/// Build a v2 packed memref view (`memref_view<view_type>(ptr, byte_offset)`).
ir::Expr MakeSpePackedView(ir::Expr ptr, ir::Expr byte_offset, std::string view_type);

std::string SpePackInViewType(int64_t elem_bytes);
std::string SpePackOutViewType(int64_t elem_bytes, int64_t mb, int64_t kb, bool perm_inner, bool perm_outer);
std::string SpePanelViewType(const std::string & dtype,int64_t rows,int64_t cols,bool transposed);
std::string SpeMmt4dLhsViewType(const std::string & dtype, int64_t mb, int64_t kb);
std::string SpeMmt4dRhsViewType(const std::string & dtype, int64_t nb, int64_t kb, bool perm_inner);
std::string SpeMmt4dOutViewType(const std::string & dtype);
std::string SpeMmt4dResidualViewType(const std::string & dtype);

// --- v2 window row table (design: pool2d-dwconv-row-table-abi §7) -------------

/// A window op's effective receptive-field geometry. `kh*kw` is the TAP count
/// (the weight shape); the physical frame it covers is the effective extent
/// `(k-1)*d+1` per axis. Padding is per-side-top/left in IMAGE coordinates (the
/// ONNX convention the importer normalizes to).
struct WindowGeometry {
    int64_t kh{ 1 };
    int64_t kw{ 1 };
    int64_t sh{ 1 };
    int64_t sw{ 1 };
    int64_t dh{ 1 };
    int64_t dw{ 1 };
    int64_t pad_top{ 0 };
    int64_t pad_left{ 0 };
};

/// Rows the window's taps touch for an `oh`-row output block: the input rows
/// `[0, WindowRequiredRows)` of the logical window cover every tap
/// `(ohi, khi) -> row ohi*sh + khi*dh`.
inline int64_t WindowRequiredRows(const WindowGeometry & g, int64_t oh = 1) {
    return (oh - 1) * g.sh + (g.kh - 1) * g.dh + 1;
}

/// Columns the window's taps touch for an `ow`-column output block.
inline int64_t WindowRequiredW(const WindowGeometry & g, int64_t ow) {
    return (ow - 1) * g.sw + (g.kw - 1) * g.dw + 1;
}

/// Everything BuildWindowRowTable needs about the buffer the row pointers
/// address, in ONE value object — a value object, not a new abstraction layer:
///   staged        the buffer tensor expression (the input itself);
///   row_stride    element stride between adjacent buffer rows;
///   col_base      element offset of the window's LOGICAL column 0 within a
///                 row;
///   col_stride    the input row's physical element stride between adjacent
///                 window columns — also the row table's iw_stride;
///   ring_depth / ring_base  unused (the ring staging is gone; kept out of the
///                 value object entirely — see BuildWindowRowTable's signature).
struct WindowRowTableFrame {
    ir::Expr staged;
    ir::Expr row_stride;
    ir::Expr col_base;
    ir::Expr col_stride;
};

/// The normalized v2 window input: one decayed `const T* const*` table plus the
/// runtime count and the semantic W validity. Compiler-internal only — the
/// kernel ABI stays flat (design §7.1).
struct WindowRowTable {
    ir::Expr input_rows;  // decayed const T* const*
    ir::Expr input_row_count;
    ir::Expr valid_w_begin;
    ir::Expr valid_w_end;
    ir::Expr iw_stride;
};

/// Build the v2 row table for one window compute call. `start_h/start_w` is the
/// window's first row/column in the IMAGE-CLIPPED gather frame
/// (window_h0/w0 minus the gather shift) and `readable_h/readable_w` the
/// frame's extents, exactly what PlaneGatherView produces. Semantic validity —
/// null rows and the clamped [valid_w_begin, valid_w_end) — always derives from
/// the ORIGINAL image placement. Rows are built as short-circuit
/// `valid ? ptr : nullptr` expressions, so no out-of-object pointer is ever
/// formed.
WindowRowTable BuildWindowRowTable(const WindowGeometry &      geometry,
                                   const WindowRowTableFrame & frame,
                                   const ir::Expr &            start_h,
                                   const ir::Expr &            start_w,
                                   const ir::Expr &            readable_h,
                                   const ir::Expr &            readable_w,
                                   const ir::Expr &            output_h_count,
                                   const ir::Expr &            output_w_count,
                                   const std::string &         dtype);

/// Build a runtime row-pointer table element: renders the short-circuit
/// `condition ? pointer : nullptr` (never a pre-formed out-of-object address).
ir::Expr MakeSpeRowPointer(const ir::Expr & condition, const ir::Expr & pointer);

/// Build the v2 input_rows argument: a typed `const T*` array the codegen
/// renders as a call-site temporary handed to the kernel through `.data()`
/// (the prvalue outlives the full-expression containing the call).
/// `dtype` is the spine-kernel dtype token ("float" / "_spe_fp16_" / ...).
ir::Expr MakeSpeInputRows(const std::string & dtype, std::vector<ir::Expr> elements);

/// Explicit pointer token for the generated zero scalar used by pad arguments.
ir::Expr MakeSpePadZero();

/// Null pointer token for a pad argument: the kernel's fill value is the
/// literal zero and the pad vector is never read. This is the state the
/// conv-family pad operand resolves to while it carries the shared zero
/// vector (see EnforceZeroPadVector in spe/nn.cc).
ir::Expr MakeSpePadNull();

/// Pointer token for a spe_fill_n value argument: the codegen materializes
/// one static constant per (value, dtype) and renders its address. `value`
/// is the compile-time fill constant; `dtype` is the spine dtype token
/// naming the constant's C type (must match the fill buffer's element type).
ir::Expr MakeSpeFillValue(double value, const std::string & dtype);

/// Build an immutable epilogue value.  The value can be scheduled as a
/// statement or consumed by a later update/kernel call.
ir::Expr MakeSpeEpilogue(std::string kind = "bias_minmax", std::string dtype = "float", std::string local_name = {});

/// Return a new epilogue value with one field assignment.  `previous` is never
/// mutated; the update carries it as its first operand.
ir::Expr MakeSpeEpilogueUpdate(const ir::Expr & previous, std::string field_path, ir::Expr value);

/// Build the nested `spe_unary_config` ir::Call for a parameterized unary.
/// Clip carries explicit scalar min/max expressions, swish carries a fixed alpha = 1.0,
/// HardSigmoid carries slope/offset, and HardSwish carries canonical 1/6, 0.5.
/// GELU carries an explicit precision mode: floating GeluErf defaults to
/// QuickGELU (mode 1) unless `disable_quick_gelu` requests exact erf (mode 0).
/// The tanh variant ignores this config.
/// Plain elementwise unaries have no config and pass a placeholder expr instead
/// — codegen renders it as nullptr.
///
/// The `precision_mode` value that selects the library's table form for
/// quantized integer unary kernels, and QuickGELU for floating GeluErf.
constexpr int64_t kSpeUnaryTableMode     = 1;
constexpr int64_t kSpeUnaryQuickGeluMode = 1;

/// `precision_mode` is the site's request for one of the two implementations the
/// library offers for the same op. A QUANTIZED (int8 -> int8) site asks for mode 1,
/// which the library realizes as a 256-entry table over the int8 codes: the table
/// is built from the very polynomial mode 0 evaluates per element, so the two are
/// bit-identical and the table is pure savings. Floating `GeluErf` asks for mode 1
/// (QuickGELU) by default and falls back to mode 0 (exact erf) when
/// `SPACEMIT_EP_DISABLE_QUICK_GELU=1`. Every other floating site keeps mode 0.
/// See MakeSpineUnaryConfig in spacemit_epc_core.h for the ABI-level contract.
ir::Expr MakeSpeUnaryConfig(const std::string & kind, const std::vector<ir::Expr> & operands,
                            int64_t precision_mode = 0);

// --- per-op lowering (implemented in nn.cc / eltwise.cc / transform.cc) -----

/// pd_op.conv2d_im2col_mmt4d: im2col → pack(A) → mmt4d(epilogue fused).
ir::stmt::BlockRef LowerColsumColscaleHp(const OpTileInvocation & invocation, const TileLoweringContext & ctx);
ir::stmt::BlockRef LowerColScale(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

ir::stmt::BlockRef LowerColSum(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

ir::stmt::BlockRef LowerConv2dTransposeMmt4d(const OpTileInvocation & invocation, const TileLoweringContext & ctx);
ir::stmt::BlockRef LowerConv2dTransposePackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

ir::stmt::BlockRef LowerConv2dIm2colMmt4d(const OpTileInvocation & invocation, const TileLoweringContext & ctx);
/// pd_op.conv2d_expand_im2col_mmt4d: int8 NHWC conv over an already permuted,
/// padded and channel-aligned feature (pd_op.permute_expand_single_axis). The
/// body is one fused `spe_im2col_pack_2d` (im2col and A pack in one call, no
/// temp_im2col transient) followed by `spe_mmt4d_quantize`, inside an [n, oh]
/// loop nest -- W and C are never split, because the fused pack writes whole
/// aligned output rows. The whole packed weight is staged once above every
/// loop when it fits in TCM.
ir::stmt::BlockRef LowerConv2dExpandIm2colMmt4d(const OpTileInvocation & invocation,
                                                const TileLoweringContext & ctx);

/// pd_op.conv2d_direct: stage the [kc,kh,kw,nb,kb] weight block, pack the feature
/// (spe_direct_conv2d_pack), then spe_direct_conv2d_v2.
ir::stmt::BlockRef LowerConv2dDirect(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.conv2d_dw: copy the [KH,KW,nb] weight block into scratch and run
/// spe_conv2d_dw_nc DIRECTLY over the input (row table, no feature staging).
ir::stmt::BlockRef LowerDwConv(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.conv2d_gdw: copy the [KH,KW,M,nb] weight block into scratch and run
/// spe_conv2d_gdw_nc DIRECTLY over the input (row table, no feature staging).
ir::stmt::BlockRef LowerGdwConv(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// NHWC Resize: direct full-image gather into a tiled output, no feature staging.
ir::stmt::BlockRef LowerResize2d(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.pool2d_avg (window): spe_pool2d_avg_nc DIRECT over the input.
ir::stmt::BlockRef LowerPool2dAvg(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.pool2d_max (window): spe_pool2d_max_nc DIRECT over the input.
ir::stmt::BlockRef LowerPool2dMax(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.poolnd_global_avg: spe_reduce_nc (NHWC) or spe_reduce_cn (NCHW) with ReduceMean.
ir::stmt::BlockRef LowerPoolNdGlobalAvg(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.poolnd_global_max: spe_reduce_nc (NHWC) or spe_reduce_cn (NCHW) with ReduceMax.
ir::stmt::BlockRef LowerPoolNdGlobalMax(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.mean / pd_op.sum: worker-owned complete contiguous reductions.
ir::stmt::BlockRef LowerMean(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.softmax / pd_op.log_softmax: worker-owned complete distributions,
/// shared NC/CN geometry and float workspace contract.
ir::stmt::BlockRef LowerSoftmax(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.se_module: GAP (spe_reduce_nc<..., ReduceMean>) + two 1x1 FCs (spe_mv_v2, weights
/// streamed from DDR) + independent activations (spe_unary_2d) + broadcast mul
/// (spe_binary_2d). The scale vector is computed once per batch; only the final
/// mul iterates the (tiled) spatial plane.
ir::stmt::BlockRef LowerSEModule(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op elementwise unary family (tanh/sigmoid/relu/exp/clip): spe_unary_2d.
ir::stmt::BlockRef LowerUnary(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op elementwise binary family (add/sub/mul/div): spe_binary_2d.
ir::stmt::BlockRef LowerBinary(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.requantize_linear: the fused int8 -> int8 requantization boundary
/// (spe_requantize_2d), replacing an explicit DQ -> Q pair. The call uses byte
/// offsets/row strides and preserves the existing row/column partition so
/// strided sections retain the established scalar/RVV numerical paths.
ir::stmt::BlockRef LowerRequantizeLinear(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.conv2d_mmt4d_pack_weight: spe_conv2d_mmt4d_pack_weight.
ir::stmt::BlockRef LowerConv2dPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.conv2d_direct_pack_weight: spe_direct_conv2d_pack_weight ([oc,ic,kh,kw] ->
/// [nc,kc,kh,kw,nb,kb] for direct conv).
ir::stmt::BlockRef LowerConv2dDirectPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.conv2d_dw_pack_weight: spe_conv2d_dw_pack_weight ([ic,kh,kw] -> [nc,kh,kw,nb]).
ir::stmt::BlockRef LowerConv2dDwPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.conv2d_gdw_pack_weight: spe_conv2d_gdw_pack_weight ([oc,1,(kh,)kw] -> [nc,kh,kw,m,nb]).
ir::stmt::BlockRef LowerConv2dGdwPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.matmul_mmt4d_pack_weight: spe_pack (generic, perm selects [nc,kc,nb,kb]).
ir::stmt::BlockRef LowerMatmulPackWeight(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.cast: rank-generic tiled unary dtype conversion through spe_cast_2d. Also
/// used for constant-folded init-time bias conversion.
ir::stmt::BlockRef LowerCast(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.copy (external initializer -> internally-owned buffer, constant-folded
/// into init): spe_memcpy.
ir::stmt::BlockRef LowerCopy(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// Materialize a singleton broadcast or complete literal in init storage.
ir::stmt::BlockRef LowerAssignValue(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// DepthToSpace materializes a full rank-four permutation using strided width copies.
ir::stmt::BlockRef LowerDepthToSpace(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// Single-axis rank-four transpose with frozen worker ownership. A compiled
/// byte IME2 artifact and sufficient stamped headroom select bounded staging;
/// otherwise it remains direct. Adjacent matrix rows may coalesce only after
/// proving both physical stride relations and the complete logical rectangle.
ir::stmt::BlockRef LowerPermuteSingleAxis(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.flatten / reshape / squeeze / unsqueeze / slice: independently bound
/// result views. Bufferization owns any required copy; the view body is empty.
ir::stmt::BlockRef LowerFlatten(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.matmul_mmt4d_constant: A-pack the lhs ([M,K] -> [1,kc,mb,kb]) once per
/// m-block, stage the packed rhs ni-block via spe_memcpy, then spe_mmt4d with
/// the epilogue (ADD_BIAS_MINMAXCLIP, bias optional/null). The rhs is the
/// pre-packed constant [nc,kc,nb,kb] (never tiled); the output is tiled along N
/// (and M) by the group grid.
ir::stmt::BlockRef LowerMatmulMmt4dConstant(const OpTileInvocation & invocation, const TileLoweringContext & ctx);
/// pd_op.matmul_mmt4d: runtime rhs (attention). Both operands are packed inside
/// the group -- the rhs once per batch slice, the lhs once per m-block.
ir::stmt::BlockRef LowerMatmulMmt4d(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

// The caller must prove complete copy coverage immediately before lowering
// (VerifyStorageCopyCoverage in the binder). This has explicit copy semantics
// and does not synthesize an invocation for an unrelated source operation.
ir::stmt::BlockRef LowerStorageCopy(const TileStorageView &     source,
                                    const TileOutput &          destination,
                                    const TileLoweringContext & ctx);

/// Worker partition of a whole-window storage copy.
///
/// An atomic (merge-forbidden, untiled) group is launched on every worker but
/// planned as ONE tile, so its whole-window copy normally runs on tile 0's
/// worker. A single contiguous span or 2-D strided rectangle can instead be
/// partitioned into disjoint element or row ranges. `worker` is the group's
/// worker ordinal in [0, workers); `workers` is the launch width. The caller
/// keeps its tile-0 fallback for copies whose partition cannot be proved.
struct CopyWorkerPartition {
    ir::Expr worker;
    int64_t  workers{ 1 };
};

/// The lowered copy plus whether it took the partitioned form. A caller that
/// passed a partition MUST NOT wrap a `worker_partitioned` body in its
/// single-worker gate: every worker already moves its own range. Existing
/// storage-conflict barriers order the copy against its consumers.
struct PartitionedCopy {
    ir::stmt::BlockRef body;
    bool               worker_partitioned{ false };
};

/// Lower a whole-window storage copy with an explicit worker partition.
/// Falls back to the plain (caller-gated) form unless one static contiguous
/// span or 2-D strided rectangle and representable chunk arithmetic are proved.
/// `PartitionedCopy::worker_partitioned` reports which form was emitted.
PartitionedCopy LowerWorkerPartitionedStorageCopy(const TileStorageView &     source,
                                                  const TileOutput &          destination,
                                                  const TileLoweringContext & ctx,
                                                  const CopyWorkerPartition & partition);

// --- dispatch ---------------------------------------------------------------

/// The single lowering entry point: turn one compute `pd_op` (plus its already
/// bound input/output tensors) into the spine-kernel `ir::Call` loop nest.
/// Dispatches by op name (elementwise / pool) or op type (conv / dwconv /
/// weight pack). Throws when the op has no spine-kernel lowering — there is no
/// legacy fallback.
ir::stmt::BlockRef LowerOp(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// The multi-output lowering entry point: `outputs` carries every result tensor
/// (one for a single-output op, one per section for pd_op.split). Dispatches
/// split / concat to their dedicated lowering, then forwards single-output ops
/// to `LowerOp`. Original operand slots remain distinct from result slots.
ir::stmt::BlockRef LowerOpMulti(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.split: each result has an independent section view already bound by
/// bufferization. The atomic view body is empty; planned copies use the
/// explicit LowerStorageCopy entry at their assigned execution boundary.
ir::stmt::BlockRef LowerSplit(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.concat: fold every input section into the single output along `axis`
/// with a strided spe_memcpy2d per input (inverse of split). Atomic (untiled).
ir::stmt::BlockRef LowerConcat(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.gather: independent output stripes with explicit source/index strides.
/// Logical scalar indices remove an axis; non-scalar indices insert their axes.
ir::stmt::BlockRef LowerGather(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.gather_elements: independent output stripes indexed elementwise along `axis`.
ir::stmt::BlockRef LowerGatherElements(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

/// pd_op.layer_norm: complete-suffix NC normalization with independently
/// batched prefix rows and explicit physical byte strides.
ir::stmt::BlockRef LowerLayerNormalization(const OpTileInvocation & invocation, const TileLoweringContext & ctx);

}  // namespace cinn::hlir::spe
