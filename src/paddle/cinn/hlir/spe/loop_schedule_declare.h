// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Pure loop-schedule facts declaration: the shared single source of truth for
// the "which loop vars does each kernel call depend on, and what scratch
// footprint does the macro step inflate" facts that BOTH the lowering
// (ApplyLoopSchedule) and the fusion search (SolveLoopSchedule) consume.
//
// This is the §4.4 "macro-step decision pure-function extraction" from
// doc/tile_compiler/tcm_budget_fusion_schedule.md. Before this file existed,
// each `Lower*` in nn.cc built the solve-side `facts` inline, and the fusion
// search (spine_group_cluster_pass.cc) built a DIFFERENT single-axis toy model
// — two sources of truth for the same rule. Both now call the same declarers
// below, so the search's macro-step / level-B prediction is exactly what the
// lowering will emit. Permute is the explicit exception for traffic: its
// original-axis nominal block/cache accesses bound the stride-proven
// lower-time matrix coalescing; fixed scratch and algorithm replay stay exact.
//
// Contract that makes this pure (and therefore callable from a search that has
// no bound storage and no IR yet):
//
//   1. The declarer returns a `LoopScheduleProblem` whose `SpeCallDecl::call`
//      fields are all empty `ir::Expr()` — `SolveLoopSchedule` never reads the
//      call, only `loop_deps` / `writes` / `reads` / `write_numel` /
//      `write_scale` / `write_cost`. The lowering attaches the real kernel call
//      by `SpeCallDecl::id` (see nn.cc) WITHOUT re-declaring deps / numel — the
//      declarer's facts are the only copy.
//
//   2. Loop-var identity is by NAME (`LoopAxis::var->name`), so the search and
//      the lowering agree on placement / swap legality without sharing the
//      exact `ir::Var` instances. The declarer fixes the canonical names
//      ("n"/"oh"/"wi"/"ocb"/"h"/"ci"/"ni").
//
//   3. `extent` is passed as `std::vector<ir::Expr>` in the op's PHYSICAL axis
//      order, so the CONSTANTNESS of each axis survives. A boundary (group I/O)
//      tensor's spatial extent is the symbolic tail clamp
//      `Min(nominal, full - iter*p)`, which is NOT constant; `SolveLoopSchedule`
//      reads `extent.is_constant()` to cap `max_scale`, so feeding an int64
//      nominal tile instead would silently let the search enlarge a macro step
//      the lowering never would. The caller owns the extent (the lowering builds
//      it from the output iteration region, the search from the tile plan +
//      boundary/scratch status) — extent semantics are tile geometry, not
//      loop-schedule facts. The declarer resolves n/c/h/w from `data_format` (LayoutAxes) and
//      reads `extent[c_axis]` (full, constant) vs `extent[h/w]` (symbolic tile).
//
//      Convolution declarers also require `nominal_extent`, independently
//      supplied by the frozen nominal plan (search/DDR) or materialized static
//      scratch capacity (lowering). Capacity is never recovered by matching the
//      syntax of a runtime extent. Search halo parameters widen its nominal
//      input once; lowering passes already widened scratch capacity and no halo.
//
//   4. `write_numel` is declared at the BASE block step (`mb`/`nb`), and
//      `write_scale` NAMES which block axis inflates it — exactly the units
//      `SolveLoopSchedule` and `EvaluateScratchFootprint` expect. The lowering's
//      apply side reads the SOLVED macro step (`m_tile`/`n_tile`) from
//      `LoopScheduleDecision::steps` BY NAME and sizes its scratch / call args
//      from it — that is IR generation and stays in nn.cc.
//
//   5. The declarer returns the derived staging decisions (`weight_full_fits`,
//      `is_1x1_s1`, `stage_rhs`, `max_scale`, `mc_window`, ...) alongside the
//      problem, because the lowering needs them to size scratch / pick the
//      weight-staging mode — and because they are part of the SAME rule, so they
//      must not be recomputed by a second, independent implementation. The AXIS
//      ORDER, however, is the solver's decision (via `LoopAxis::allow_interchange`
//      and `DeriveSwappableAxes`), not a declarer-side bool.

#pragma once

#include "spine_kernel_ext/inc/spe_kernel_artifacts.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "paddle/cinn/hlir/spe/loop_schedule.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"

namespace cinn::hlir::spe {

// Stable call ids shared between the declarer (which emits the access facts with
// an empty `call`) and the apply side (which fills the real kernel call by id).
inline constexpr const char * kCallEpilogueInit     = "epilogue_init";
inline constexpr const char * kCallEpilogueUpdate   = "epilogue_update";
inline constexpr const char * kCallWeightCopy       = "weight_copy";
inline constexpr const char * kCallBiasStage        = "bias_stage";
inline constexpr const char * kCallIm2col           = "im2col";
inline constexpr const char * kCallPack             = "pack";
// A tile-local pack of a runtime operand (matmul_mmt4d rhs): produced once
// per batch slice and read by every n-block of that tile.
inline constexpr const char * kCallPackRhs          = "pack_rhs";
inline constexpr const char * kCallCompute          = "compute";

// One base width block's physical TCM capacities. Schedule declaration and
// lower share this record, including allocator-aligned full-row padding.
struct ConvTransposeScratchBytes {
    int64_t output_width, packed_input_channels;
    int64_t lhs, col, acc, rhs, pad;
    int64_t Total() const;
};
ConvTransposeScratchBytes PlanConvTransposeScratch(int64_t mb, int64_t nb, int64_t kb,
    int64_t input_channels, int64_t stride_width, int64_t elem_bytes, bool pad_row, int64_t col_elem_bytes = 0);

// Output-owned transpose convolution, with one source-row/tap at a time.
// Keep the recurrence indivisible except for proven disjoint i8 phases,
// which pack separately and finalize the column directly without ct_acc.
struct Conv2dTransposeMmt4dDecl {
    bool direct_quantize{ false };
    LoopScheduleProblem problem;
    int64_t base_output_width{ 0 };
    int64_t packed_input_channels{ 0 };
    int64_t pad_bytes{ 0 };
};
Conv2dTransposeMmt4dDecl DeclareConv2dTransposeMmt4dSchedule(
    const ::paddle::dialect::Conv2dTransposeMmt4dOp & conv, int64_t input_channels,
    const std::vector<ir::Expr> & extent, const std::vector<int64_t> & nominal_extent,
    int64_t elem_bytes);

// ============================================================================
// Conv2d im2col + mmt4d
// ============================================================================
struct Conv2dIm2colMmt4dDecl {
    LoopScheduleProblem problem;
    bool    is_1x1_s1{ false };
    bool    stage_rhs{ false };        // = !perm_inner (IME2 stages rhs)
    bool    weight_full_fits{ false };  // whole-weight prologue staging
    int64_t weight_full_numel{ 0 };
    int64_t nc_full{ 0 };            // ceil(oc_ext / nb), whole-weight stage size factor
    // The 2D [M, N] materialized schedule: the whole local spatial extent is
    // folded into ONE full-M A matrix (im2col + pack run once, above every
    // loop), and the N loop re-runs only weight staging + mmt4d against the
    // shared A. The problem's axes are then [n, ocb] only — no oh/wi — and the
    // im2col/pack facts carry EMPTY loop_deps (placement hoists them above
    // every loop). The lower loop count is paid for with the FULL window's
    // scratch: the gate and the declared footprints price every phase buffer
    // of the op TOGETHER (the im2col transient + packed A + one weight N-block
    // + bias pad, plus the staged-constant set under weight_prepared). The
    // phases are structurally disjoint in the emitted IR (im2col/pack above
    // every loop, the weight staging inside the N loop), so the physical
    // layout's true peak is lower — but the search's per-op level-B model
    // holds all of an op's buffers at ONE point, so the sum is the only sound
    // shared view: under-pricing it (omitting the transient) let the search
    // accept groups the physical layout then overflowed (resnet mid s2 f16:
    // prepared weight 262144 + im2col 100352 + pack 106496 = 471040 over the
    // 393216 budget while the search saw 370688).
    bool    a_materialized{ false };
    // The axis order is the solver's decision (not a declarer-side bool), and the
    // weight-copy access facts live in problem.calls[id="weight_copy"] — the apply
    // side reads them by id and never re-declares deps/numel.
};

// Whether `conv` takes the 1x1 stride-1 zero-padding direct-pack fast path
// (omitting `temp_im2col`). Shared by DeclareConv2dIm2colMmt4dSchedule and
// ConvMmt4dTempBufferInterface so static level-B accounting and loop-schedule
// facts cannot drift apart.
inline bool IsUnitPointwiseConv2dIm2colMmt4d(const ::pir::Operation & op) {
    if (const auto conv = op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dOp>()) {
        const auto kernel     = conv.kernel_size();
        const auto strides    = conv.strides();
        const auto paddings   = conv.paddings();
        const bool no_padding = paddings.size() == 4 &&
                                std::all_of(paddings.begin(), paddings.end(), [](int64_t pad) { return pad == 0; });
        return kernel.size() == 2 && strides.size() == 2 && kernel[0] == 1 && kernel[1] == 1 && strides[0] == 1 &&
               strides[1] == 1 && no_padding;
    }
    if (const auto conv = op.dyn_cast<::paddle::dialect::Conv2dIm2colMmt4dWithBinaryOp>()) {
        const auto kernel     = conv.kernel_size();
        const auto strides    = conv.strides();
        const auto paddings   = conv.paddings();
        const bool no_padding = paddings.size() == 4 &&
                                std::all_of(paddings.begin(), paddings.end(), [](int64_t pad) { return pad == 0; });
        return kernel.size() == 2 && strides.size() == 2 && kernel[0] == 1 && kernel[1] == 1 && strides[0] == 1 &&
               strides[1] == 1 && no_padding;
    }
    return false;
}

inline bool IsUnitPointwiseConv2dIm2colMmt4d(const ::paddle::dialect::Conv2dIm2colMmt4dOp & conv) {
    return IsUnitPointwiseConv2dIm2colMmt4d(*conv.operation());
}

// `input_channels` is the op's input channel count (ic) — the lowering reads it
// from the input logical domain, the search from the operand's static shape. It
// feeds K = kh*kw*ic and kc = ceil(K/kb).
//
// `staged_constant_bytes` is the whole-set level-A residency the prepared path
// would hold (weight + bias + whole-read scalar operands — the SUM of
// GetPrepareCandidates' bytes). `weight_full_fits` prices the ACTUAL prepared
// residency — staged constants + the minimum feature staging — against the TCM
// capacity; pricing the weight alone used to flip a boundary-layer conv to
// whole-weight staging whose level A + pack then overflowed at the unified
// check (a 128-channel fp16 3x3: weight+pack == TCM exactly, the un-priced bias
// pushing the total 576 bytes over).
//
// `weight_prepared` (default false) states that the caller's group_prepare
// segment stages this op's whole weight into TCM once per worker: the declared
// facts then carry NO weight_copy call and NO weight footprint — the TCM
// occupancy is priced exactly once, by the level-A budget. The caller only sets
// it from the SAME capacity rule that produced `weight_full_fits` (see
// DerivePreparePlan), so the search and the lowering never disagree.
// `feature_in_tcm` records that operand 0 is an in-group TCM producer. It does
// NOT gate the 1x1 s1 direct-input pack anymore: a TCM-scratch pointwise input
// uses the same direct pack (with h_tile == 1, so the H axis loses its fold —
// see DeclareConv2dIm2colMmt4dSchedule). The flag only routes the feature read
// to tcm_tensor_reads instead of ddr_reads in the access facts.
/// `a_materialized_replay` pins the 2D-vs-four-axis problem shape when the
/// caller replays a STAMPED decision (the search already chose): `true` forces
/// the 2D materialized problem, `false` the four-axis one, nullopt (default)
/// keeps the declarer's own sum-view capacity gate. The lowering MUST pin the
/// shape in BOTH directions — its declarer call carries different capacity
/// inputs (no staged-constant set) than the search's, so an unpinned gate could
/// return the other problem shape and the apply-side axis-count check would
/// reject the stamped order. A materialized decision is always stamped with a
/// full axis order carrying no oh/wi (the cluster pass completes it); a
/// four-axis decision carries oh/wi or an empty (identity) order.
/// `output_halo_before` / `output_halo_after` (per output axis, may be null)
/// widen the materialized window to nominal ⊕ halo — a 2D-materialized problem
/// has no oh/wi axis for WidenLoopScheduleForOutputHalo to touch, so the
/// consumer halo must be folded into the materialized gate and footprints HERE
/// (the four-axis problems are widened post-hoc and ignore these).
Conv2dIm2colMmt4dDecl DeclareConv2dIm2colMmt4dSchedule(const ::pir::Operation &      conv_op,
                                                       int64_t                       input_channels,
                                                       const std::vector<ir::Expr> & extent,
                                                       const std::vector<int64_t> &  nominal_extent,
                                                       int64_t                       elem_bytes,
                                                       std::size_t                   tcm_capacity,
                                                       int64_t staged_constant_bytes   = 0,
                                                       bool    weight_prepared         = false,
                                                       bool    feature_in_tcm          = false,
                                                       std::optional<bool> a_materialized_replay = std::nullopt,
                                                       const std::vector<int64_t> * output_halo_before = nullptr,
                                                       const std::vector<int64_t> * output_halo_after  = nullptr);

inline Conv2dIm2colMmt4dDecl DeclareConv2dIm2colMmt4dSchedule(const ::paddle::dialect::Conv2dIm2colMmt4dOp & conv,
                                                              int64_t                                        input_channels,
                                                              const std::vector<ir::Expr> &                  extent,
                                                              const std::vector<int64_t> &                   nominal_extent,
                                                              int64_t                                        elem_bytes,
                                                              std::size_t                                    tcm_capacity,
                                                              int64_t staged_constant_bytes   = 0,
                                                              bool    weight_prepared         = false,
                                                              bool    feature_in_tcm          = false,
                                                              std::optional<bool> a_materialized_replay = std::nullopt,
                                                              const std::vector<int64_t> * output_halo_before = nullptr,
                                                              const std::vector<int64_t> * output_halo_after  = nullptr) {
    return DeclareConv2dIm2colMmt4dSchedule(*conv.operation(), input_channels, extent, nominal_extent, elem_bytes,
                                            tcm_capacity, staged_constant_bytes, weight_prepared, feature_in_tcm,
                                            a_materialized_replay, output_halo_before, output_halo_after);
}

// ============================================================================
// Conv2d expanded im2col + mmt4d
// ============================================================================
// The expanded family has a narrower schedule contract than the general
// im2col+mmt4d form, and that is the whole reason it declares its own problem:
//
//   * The A side is ONE fused `spe_im2col_pack_2d` with no `temp_im2col`
//     transient and no separate `spe_pack`. It writes a whole aligned output
//     row per call, so it cannot be hoisted across a W or C tile.
//   * Only the batch and H axes may be split (see the op's contract). The loop
//     nest is therefore [n, oh] with the W and C axes fixed at their full
//     extent -- no `wi`, no `ocb`. `oh` is the macro-step axis and the packed A
//     covers `h_tile * OW` positions.
//   * There is no 1x1-s1 direct-pack form and no four-axis alternative, so
//     neither the axis arbitration nor the `a_materialized` gate exists here.
struct Conv2dExpandIm2colMmt4dDecl {
    LoopScheduleProblem problem;
    bool    stage_rhs{ false };         // IME2 always stages the rhs
    bool    weight_full_fits{ false };  // whole-weight prologue staging
    int64_t weight_full_numel{ 0 };
    int64_t nc_full{ 0 };  // ceil(OC / nb)
    int64_t kc{ 0 };       // ceil(K / kb) over the EXPANDED reduction domain
};

// `input_channels` is the producer's channel count, which the expanded contract
// fixes at the channel alignment (4). K is kh * kw_expand * input_channels --
// `kernel_size` is the op's EXPANDED [kh, kw_expand] pair.
//
// `weight_full_fits` prices the whole-weight staging against TCM using the A
// side's MINIMUM staging (one output row's packed A) rather than a whole-window
// A: enlarging the oh macro step is the solver's decision, and pricing the
// whole window here would make the prepare switch depend on a step the search
// has not chosen yet.
Conv2dExpandIm2colMmt4dDecl DeclareConv2dExpandIm2colMmt4dSchedule(
    const ::paddle::dialect::Conv2dExpandIm2colMmt4dOp & conv,
    int64_t                                             input_channels,
    const std::vector<ir::Expr> &                       extent,
    const std::vector<int64_t> &                        nominal_extent,
    int64_t                                             elem_bytes,
    std::size_t                                         tcm_capacity,
    int64_t                                             staged_constant_bytes = 0,
    bool                                                weight_prepared       = false,
    bool                                                feature_in_tcm        = false);

// ============================================================================
// Conv2d direct
// ============================================================================
struct Conv2dDirectDecl {
    LoopScheduleProblem problem;
    bool    weight_full_fits{ false };
    int64_t weight_full_numel{ 0 };
    int64_t nc_full{ 0 };
    int64_t mr{ 0 };
    int64_t mc_window{ 0 };
    // The 2D [n, ocb] materialized schedule: the whole local window packs ONCE
    // into the full direct-conv A slab [packed_h, mc, kc, mb, kb] (input-row
    // slabs, one pack call above every loop), and the N loop re-runs only the
    // weight staging + spe_direct_conv2d_v2 against the shared pack. Same
    // sum-view capacity contract as the im2col declarer's a_materialized: the
    // gate and footprints price the full pack plus the selected local RHS
    // footprint (zero for DDR) and the prepared constant set together.
    bool    a_materialized{ false };
    // Narrow single-block rows retain one explicitly packed trailing row for
    // the IME2 kernel's unconditional second-block load. Compute H is unchanged.
    int64_t pack_guard_rows{ 0 };
    bool stage_rhs{ false };
};

// allow_compact_rows lets lowering disable compaction for an already widened
// scratch window without applying its output halo a second time.
// See DeclareConv2dIm2colMmt4dSchedule for the `staged_constant_bytes`,
// `weight_prepared` and `a_materialized_replay` contracts.
Conv2dDirectDecl DeclareConv2dDirectSchedule(const ::paddle::dialect::Conv2dDirectOp & conv,
                                             int64_t                                  input_channels,
                                             const std::vector<ir::Expr> &             extent,
                                             const std::vector<int64_t> &              nominal_extent,
                                             int64_t                                  elem_bytes,
                                             std::size_t                              tcm_capacity,
                                             int64_t                                  staged_constant_bytes = 0,
                                             bool                                     weight_prepared = false,
                                             std::optional<bool>                      a_materialized_replay = std::nullopt,
                                             const std::vector<int64_t> *              output_halo_before = nullptr,
                                             const std::vector<int64_t> *              output_halo_after  = nullptr,
                                             bool                                     allow_compact_rows = true,
                                         bool                                     feature_in_tcm = false,
                                             bool                                     stage_rhs = true);

/// Conservative specialization admission threshold for the feature pack only.
/// Optional DDR RHS reads remove mandatory weight residency. Compact rows can
/// use less; the full schedule still validates halo, guards and epilogue storage.
int64_t DirectConvMinimumFeatureResidencyBytes(int64_t mb,
                                               int64_t kb,
                                               int64_t kh,
                                               int64_t kw,
                                               int64_t sw,
                                               int64_t input_channels,
                                               int64_t elem_bytes);

// ============================================================================
// Explicit feature plan (design §8.1)
// ============================================================================
//
// The window ops' (dwconv / pool2d) feature INPUT is read DIRECTLY (design
// §7.6): whether it comes from DDR (a group-boundary tensor) or from a
// group-local TCM scratch (a fused producer), the compute kernel reads the
// input in place through the typed row table — there is NO feature staging
// (the spe_tile_cpy_nc frame and the circular line buffer are gone). The
// feature source is a RESIDENCY fact the search knows (is the producer inside
// the fused group?); it is stamped so the search and the lowering still fail
// loud on a group-topology disagreement (ResolveFeatureSource), even though it
// no longer selects among staging variants.
enum class FeatureSource {
    kDdr,        // group-boundary feature input
    kTcmScratch, // group-local producer output
};

/// The per-op feature plan carried on the schedule-replay entry (design §8.1).
/// Only the source survives — the staging VARIANT is gone (direct is the only
/// window-input path), so a stamped plan is a single residency bit plus the
/// solved loop decision.
struct ScheduledOpPlan {
    FeatureSource        source{ FeatureSource::kDdr };
    LoopScheduleDecision loop;  // filled by the caller's solve or the stamped replay
};

/// The selected problem behind a feature plan: `problem` is the problem to
/// solve/emit and `plan` carries the source (with `loop` left default — the
/// caller fills it from its own solve or the stamped replay).
struct ScheduledProblem {
    const LoopScheduleProblem * problem{ nullptr };  // never null on return
    ScheduledOpPlan             plan;
};

// ============================================================================
// Depthwise conv2d (NC kernels with specialization-defined NB)
// ============================================================================
//
// ONE problem is declared (§8.3 DIRECT): the compute kernel reads the feature
// input in place (TCM scratch or DDR) through the typed row table — no feature
// gather / prime / increment, no feature footprint (the producer's occupancy is
// priced by the producer's own plan). The weight copy + epilogue + compute
// remain. The axis pattern is the im2col conv's (n, oh, wi, ocb):
//
//   - oh is a base-block-1 axis with a macro step up to the window extent: the
//     step folds output rows into ONE call whose row table spans
//     (h_tile-1)*sh + (kh-1)*dh + 1 pointers — MORE than the kernel height; the
//     kernel indexes input_rows[ohi*sh + khi*dh], so a multi-row call is the
//     same ABI as the historical oh==1 one. Rows are addressed independently,
//     so there is no flat-M contiguity prerequisite (no `requires_full`, unlike
//     the im2col conv's H fold).
//   - wi is the W block (mb) with a macro step up to the full row.
//   - ocb is FIXED at the base nb block: the v2 window kernels' RVV fast path
//     covers the whole channel block with a single SetVl(cin) and requires
//     cin <= nb, so an ocb step above nb would silently drop the overflow
//     channels (the "F16-only divergence" this was once papered over with a
//     max_scale hack — the rule is now declared in the axis itself).
struct DwConvDecl {
    LoopScheduleProblem direct_problem;
    bool    weight_full_fits{ false };  // whole-weight residency (prepare gate)
    int64_t weight_full_numel{ 0 };
    int64_t nc_full{ 0 };  // ceil(oc_ext / nb), whole-weight block count
};

// See DeclareConv2dIm2colMmt4dSchedule for the `staged_constant_bytes` and
// `weight_prepared` contracts. The capacity rule here prices the staged
// constant set alone: the DIRECT window path stages no feature, so the
// prepared residency IS the staged set (the conv family's minimum-feature
// term does not exist). `feature_in_tcm` routes the compute's feature read to
// tcm_tensor_reads instead of ddr_reads in the access facts (the read itself
// is DIRECT either way).
DwConvDecl DeclareDwConvSchedule(const ::paddle::dialect::Conv2dDwOp & dw,
                                 const std::vector<ir::Expr> &        extent,
                                 int64_t                              elem_bytes,
                                 std::size_t                          tcm_capacity,
                                 int64_t                              staged_constant_bytes = 0,
                                 bool                                 weight_prepared       = false,
                                 bool                                 feature_in_tcm        = false);

using GdwConvDecl = DwConvDecl;

GdwConvDecl DeclareGdwConvSchedule(const ::paddle::dialect::Conv2dGdwOp & gdw,
                                   const std::vector<ir::Expr> &          extent,
                                   int64_t                                elem_bytes,
                                   std::size_t                            tcm_capacity,
                                   int64_t                                staged_constant_bytes = 0,
                                   bool                                   weight_prepared       = false,
                                   bool                                   feature_in_tcm        = false);

// ============================================================================
// Window avg/max pool (NC kernels)
// ============================================================================
// Same single DIRECT problem as dwconv (see DwConvDecl); the pool has no weight
// or epilogue calls.
struct WindowPoolDecl {
    LoopScheduleProblem direct_problem;
};

WindowPoolDecl DeclareWindowPoolSchedule(int64_t                      mb,
                                         int64_t                      nb,
                                         const std::vector<int64_t> &  kernel_size,
                                         const std::vector<int64_t> &  strides,
                                         const std::vector<int64_t> &  paddings,
                                         const std::vector<int64_t> &  dilations,
                                         const std::string &           data_format,
                                         const std::vector<ir::Expr> & extent,
                                         int64_t                       elem_bytes,
                                         std::size_t                   tcm_capacity);

// ============================================================================
// Matmul mmt4d (constant rhs), M/N macro tiles and optional RHS staging
// ============================================================================
struct MatmulMmt4dConstantDecl {
    LoopScheduleProblem problem;
};

// `K` is the lhs reduce extent (lhs shape[1]); `kc` is the packed rhs K-block
// count (rhs shape[1]). The lowering reads both from the bound operand logical domains, the
// search off the operand static shapes.
MatmulMmt4dConstantDecl DeclareMatmulMmt4dConstantSchedule(const ::pir::Operation &      mm_op,
                                                           int64_t                       K,
                                                           int64_t                       kc,
                                                           int64_t                       full_n,
                                                           const std::vector<ir::Expr> & extent,
                                                           int64_t                       elem_bytes,
                                                           std::size_t                   tcm_capacity,
                                                           bool                          stage_rhs      = false,
                                                           bool                          feature_in_tcm = false,
                                                           backends::SpeKernelTarget     target_arch    = 0);

inline MatmulMmt4dConstantDecl DeclareMatmulMmt4dConstantSchedule(const ::paddle::dialect::MatmulMmt4dConstantOp & mm,
                                                                  int64_t                                          K,
                                                                  int64_t                                          kc,
                                                                  int64_t                                          full_n,
                                                                  const std::vector<ir::Expr> &                    extent,
                                                                  int64_t                                          elem_bytes,
                                                                  std::size_t               tcm_capacity,
                                                                  bool                      stage_rhs      = false,
                                                                  bool                      feature_in_tcm = false,
                                                                  backends::SpeKernelTarget target_arch    = 0) {
    return DeclareMatmulMmt4dConstantSchedule(*mm.operation(), K, kc, full_n, extent, elem_bytes, tcm_capacity,
                                              stage_rhs, feature_in_tcm, target_arch);
}

// Matmul mmt4d with a RUNTIME rhs (attention). Unlike the constant form, whose
// packed weight is hoisted into module_init, BOTH operands are packed inside the
// group on every tile: the rhs once per batch slice, the lhs once per m-block.
// The three solve axes are therefore the batch slice, the m-block and the
// n-block, and the search prices the two packs against the compute.
//
// `extent` is the active worker tile shape, possibly symbolic. `nominal_extent`
// sizes packed RHS capacity independently of active tails. `full_n` remains the
// logical N for global bias indexing; `kc = ceil(K/kb)`.
struct MatmulMmt4dDecl {
    LoopScheduleProblem problem;
    int64_t rhs_nc;
};

MatmulMmt4dDecl DeclareMatmulMmt4dSchedule(const ::paddle::dialect::MatmulMmt4dOp & mm,
                                           int64_t                                    K,
                                           int64_t                                    kc,
                                           int64_t                                    full_n,
                                           const std::vector<ir::Expr> &              extent,
                                           const std::vector<int64_t> &               nominal_extent,
                                           int64_t                                    elem_bytes,
                                           std::size_t                                tcm_capacity);

// Permute keeps a canonical, uncoalesced schedule for search. Its fixed
// workspace is exact; nominal block/cache traffic bounds the optional
// lower-time, stride-proven matrix-frame coalescing.
struct PermuteBlockSpec {
    int64_t m, n, buffer_bytes;
};

struct PermuteScheduleDecl {
    LoopScheduleProblem problem;
    bool                staged;
};

std::optional<PermuteBlockSpec> PermuteBlockSpecForTarget(backends::SpeKernelTarget target_arch, int64_t element_bytes);
// Whether a single-axis move is one the permute kernel can express: the two
// axes it exchanges must be the LAST two, up to size-1 axes between and after
// them. Anything else would need an outer stride the call does not carry.
// Declarer and lowering both ask this question, so they ask it here once -- a
// second copy is how the two drifted apart (the declarer rejected every
// non-rank-4 move while the lowering accepted them, and a move nobody
// declared still reached the lowering as an empty stamped decision).
bool PermuteMoveAdmissible(const std::vector<int64_t> & shape, int64_t from, int64_t to);
// Candidate-invariant rank-four staging eligibility from the complete logical op.
// Other legal ranks return false and keep the existing direct matrix path.
// One common prefix may expose a full block opportunity; actual worker tiles
// still need independent storage/rectangle proofs and may execute RVV tails.
bool PermuteStagingAdmissible(const std::vector<int64_t>& full_input_shape,
                             int64_t from, int64_t to, const PermuteBlockSpec& block);
// Search supplies the total before+after halo for each matrix axis. Direct
// calls embed these dimensions in their read volume, outside the loop axes.
// Staged matrix axes are widened separately with the canonical outer axes.
// Lowering passes already active extents and leaves both additions at zero.
// Unstamped staging also requires whole-op family admissibility. This fact
// never changes axes/traffic; stamped replay bypasses family selection.
PermuteScheduleDecl             DeclarePermuteSchedule(const std::vector<ir::Expr> &   output_extents,
                                                       int64_t                         output_m,
                                                       int64_t                         output_n,
                                                       int64_t                         element_bytes,
                                                       FeatureSource                   input_source,
                                                       std::optional<PermuteBlockSpec> block,
                                                       std::size_t                     schedule_headroom,
                                                       std::optional<bool>             staged_replay = std::nullopt,
                                                       int64_t                         matrix_m_halo = 0,
                                                       int64_t                         matrix_n_halo = 0,
                                                       bool                            staging_admissible = false);
// A complete canonical order identifies the algorithm without extending the
// schedule codec. These checks also reject unknown/duplicate axes and steps.
// Missing per-axis steps use the fixed base; each explicit step must match it.
std::optional<bool>             PermuteStagedReplay(const std::optional<LoopScheduleDecision> & decision);
void ValidatePermuteReplay(const PermuteScheduleDecl & declaration, const LoopScheduleDecision & decision);
inline constexpr const char * kPermuteInput     = "permute_input";
inline constexpr const char * kPermuteOutput    = "permute_output";
inline constexpr const char * kPermuteCache     = "permute_cache";
inline constexpr const char * kPermuteStageIn   = "permute_stage_in";
inline constexpr const char * kPermuteTranspose = "permute_transpose";
inline constexpr const char * kPermuteStageOut  = "permute_stage_out";

}  // namespace cinn::hlir::spe
