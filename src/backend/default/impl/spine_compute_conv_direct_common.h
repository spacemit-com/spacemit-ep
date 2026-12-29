// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "backend/default/operator_item.h"
#include "core/core.h"
#include "core/target_hardware_profile.h"
#include <cstring>

namespace spacemit::operator_impl::detail {
namespace sk = mlir::speir::spekernel;

struct DirectSelection {
    ConvKernelConfig                   config;
    sk::spe_direct_conv2d_function_def kernel{ nullptr };
    sk::spe_pack_function_def          pack{ nullptr };
    sk::spe_pack_slide_function_def    slide{ nullptr };
    DenseKChunkKernels                 kchunk;
    bool                               compact_rows{ false };
};

inline bool ResolveDirectPacking(const SpineTensorInfo &     input,
                                 const NativeKernelOptions & options,
                                 DirectSelection &           s) {
    const auto & c      = s.config;
    const auto   layout = PackTileLayout(input.dtype, c.mb, c.kb);
    s.pack              = sk::get_spe_pack_function_v2(options.arch, layout);
    s.slide             = sk::get_spe_pack_slide_function_v2(options.arch, layout);
    return s.pack && s.slide;
}

// The legacy direct kernel prefetches beyond the logical packed A tile. The
// same guard is reserved in DDR and TCM, never subtracted from an unsigned budget.
constexpr int64_t kDirectPackedAGuard          = 16 * 1024;
constexpr int64_t kDirectSplitICPartialsBudget = 512 * 1024;

class SpineConvDirectCommonDispatch : public ComputeDispatch {
  public:
    SpineConvDirectCommonDispatch(const OperatorItem &                 item,
                                  const std::vector<SpineTensorInfo> & inputs,
                                  const SpineTensorInfo &              output,
                                  DirectSelection                      selection) :
        quantized_(inputs[0].dtype == core::dtype::kInt8),
        selection_(std::move(selection)),
        has_bias_(item.HasInput(2)) {
        const auto & c     = selection_.config;
        bytes_             = core::DTypeBytes(inputs[0].dtype);
        ic_                = inputs[0].shape.back();
        oc_                = output.shape.back();
        icg_               = inputs[0].shape.back() / c.groups;
        n_                 = oc_ / c.groups;
        kh_                = c.kernel[0];
        kw_                = c.kernel.back();
        sh_                = c.strides[0];
        sw_                = c.strides.back();
        dw_                = c.dilations.back();
        nc_                = CeilDivide(n_, c.nb);
        kc_                = CeilDivide(icg_, c.kb);
        b_block_           = Multiply(Multiply(c.nb, c.kb), bytes_);
        b_row_             = Multiply(Multiply(kc_, Multiply(kh_, kw_)), b_block_);
        b_group_           = Multiply(nc_, b_row_);
        const bool dequant = quantized_ &&
                             (output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16) &&
                             (item.GetIntAttribute("epilogue") & (1u << sk::spe_epilogue_type::DEQUANT));
        epilogue_.Initialize(item, inputs, output.shape.back(), c.groups, c.nb, dequant);
        meta_bytes_ = epilogue_.MetadataBytes();
        if (inputs.size() <= 5 || !ValidDenseConvPad(inputs[0], inputs[5], epilogue_.flags, Multiply(kc_, c.kb))) {
            SPINE_THROW_INVALID_ARGUMENT("DirectConv pad requires an aligned channel row or a 2D INT8 DEQUANT scalar");
        }
    }

    size_t WorkspaceBytes() const override { return size_t(schedule_.workspace_bytes); }

    DenseScheduleDebugInfo DebugDenseSchedule() const override {
        return { static_cast<uint8_t>(schedule_.k_mode),
                 schedule_.m_tile,
                 schedule_.n_tile,
                 schedule_.k_tile,
                 schedule_.m_threads,
                 schedule_.n_threads,
                 schedule_.split_k,
                 false };
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, schedule_.workers);
        if (worker_num != schedule_.workers) {
            SPINE_THROW_INVALID_ARGUMENT("DirectConv worker count changed");
        }
        if (schedule_.m == 0) {
            return;
        }
        if (!detail::BufferData(inputs[1]) || !detail::BufferData(inputs[5]) || !workspace || !output ||
            (input_layout_.count && !detail::BufferData(inputs[0])) || (has_bias_ && !detail::BufferData(inputs[2]))) {
            SPINE_THROW_INVALID_ARGUMENT("missing DirectConv runtime storage");
        }

        // IC-blocked execution paths (Direct-S1-SeqIC and Direct-S2-SplitIC).
        if (schedule_.k_mode == detail::DenseKMode::SplitK) {
            RunSplitIC(inputs, outputs, workspace, worker_id, worker_num, context);
            return;
        }
        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.m_begin == range.m_end || range.n_begin == range.n_end ||
            range.group_begin >= selection_.config.groups) {
            return;
        }
        if (schedule_.k_mode == detail::DenseKMode::SeqK) {
            RunSeqIC(inputs, outputs, workspace, worker_id, context, range.group_begin, range.group_step, range.m_begin,
                     range.m_end, range.n_begin, range.n_end);
            return;
        }

        // Baseline `None` path (unchanged).
        const auto &  c       = selection_.config;
        auto *        scratch = static_cast<uint8_t *>(workspace) + worker_id * schedule_.worker_bytes;
        auto *        shared  = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool    tcm  = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        auto *        a    = tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch;
        auto *        b    = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
        auto *        meta = tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                     scratch + schedule_.bias_offset;
        const auto *  weight_base = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        auto *        pad         = detail::BufferData(inputs[5]);
        const int64_t guard_full  = PackedAGuardBytes(kc_);
        for (int64_t g = range.group_begin; g < c.groups; g += range.group_step) {
            sk::spe_epilogue_params_t<float> epilogue{};
            ConfigureEpilogue(inputs, g, meta, epilogue);
            for (int64_t batch = 0; batch < output_layout_.shape[0]; ++batch) {
                int64_t previous_m = -1, previous_n = -1;
                auto    run_tile = [&](int64_t m, int64_t n) {
                    const int64_t mt = std::min(schedule_.m_tile, range.m_end - m),
                                  nt = std::min(schedule_.n_tile, range.n_end - n);
                    const int64_t h = mt, w = ow_;
                    const int64_t hi = m, wi = 0;
                    const int64_t packed_h = (h - 1) * sh_ + kh_;
                    const int64_t mc = PackedWidthPanels(w), a_block = c.mb * c.kb * bytes_;
                    const int64_t a_mc = kc_ * a_block, a_h = mc * a_mc, a_batch = packed_h * a_h;
                    if (m != previous_m) {
                        auto * cached = schedule_.a_cache_bytes ? scratch + schedule_.a_cache_offset +
                                                                      ((m - range.m_begin) / schedule_.m_tile) *
                                                                          (schedule_.a_bytes - guard_full) :
                                                                     nullptr;
                        if (cached && n != range.n_begin) {
                            spe_memcpy(a, cached, a_batch);
                        } else {
                            PackAChunk(detail::BufferData(inputs[0]), batch, g, hi, wi, h, w, 0, icg_, kc_, a, pad, mc,
                                          a_h, a_mc, a_block);
                            if (cached) {
                                // Cache only writes, never the borrowed read
                                // tail: replaying that tail would overwrite B.
                                spe_memcpy(cached, a, a_batch);
                            }
                        }
                        previous_m = m;
                    }
                    auto * weight = const_cast<uint8_t *>(weight_base + g * b_group_ + (n / c.nb) * b_row_);
                    if (b) {
                        if (n != previous_n) {
                            spe_memcpy(b, weight, CeilDivide(nt, c.nb) * b_row_);
                        }
                        weight = b;
                    }
                    previous_n = n;
                    auto * out = static_cast<uint8_t *>(output) +
                                 output_layout_.Offset(((batch * oh_ + hi) * ow_ + wi) * oc_ + g * n_ + n);
                    selection_.kernel(
                        a, 0, { a_batch, a_h, a_mc, a_block }, weight, 0,
                        { b_row_, kh_ * kw_ * b_block_, kw_ * b_block_, b_block_ }, out, 0,
                        { output_layout_.strides[0], output_layout_.strides[1], output_layout_.strides[2] }, 1, h, w,
                        nt, icg_, wi, n, &epilogue);
                };
                if (schedule_.order == detail::DenseLoopOrder::MN) {
                    for (int64_t m = range.m_begin; m < range.m_end; m += schedule_.m_tile) {
                        for (int64_t n = range.n_begin; n < range.n_end; n += schedule_.n_tile) {
                            run_tile(m, n);
                        }
                    }
                } else {
                    for (int64_t n = range.n_begin; n < range.n_end; n += schedule_.n_tile) {
                        for (int64_t m = range.m_begin; m < range.m_end; m += schedule_.m_tile) {
                            run_tile(m, n);
                        }
                    }
                }
            }
        }
    }

  protected:
    virtual void ConfigureEpilogue(const std::vector<DLTensor *> &,
                                   int64_t,
                                   uint8_t *,
                                   sk::spe_epilogue_params_t<float> &) const = 0;

    void MakeSchedule(const NativeKernelOptions & options) {
        const auto & c = selection_.config;
        if (options.shared_mem_bytes > size_t(INT64_MAX)) {
            SPINE_THROW_OVERFLOW("DirectConv TCM size overflow");
        }
        auto & p       = schedule_;
        p              = {};
        p.m            = oh_;
        p.n            = n_;
        p.k            = icg_;
        p.groups       = c.groups;
        p.workers      = options.workers;
        p.mb           = 1;
        p.nb           = c.nb;
        p.kb           = c.kb;
        p.group_teams  = std::min(c.groups, p.workers);
        p.team_workers = p.workers / p.group_teams;
        p.m_tile       = p.mb;
        p.n_tile       = c.nb;
        p.k_tile       = Multiply(kc_, c.kb);
        if (!p.m || !ow_ || !output_layout_.shape[0]) {
            p.m = 0;
            return;
        }
        const int64_t          capacity = options.shared_mem_bytes;
        const SpineArchInfoDef arch{ options.arch };
        const int64_t          ic_aligned = Multiply(kc_, c.kb);

        // P0-3: A size & guard are pure functions of local `kt` (IC chunk).
        auto a_size = [&](int64_t mt, int64_t kt) {
            const int64_t kc_local = CeilDivide(kt > 0 ? kt : ic_aligned, c.kb);
            const int64_t h        = Add(Multiply(mt - 1, sh_), kh_);
            const int64_t width    = Multiply(PackedWidthPanels(ow_), c.mb);
            return Add(Align(Multiply(Multiply(h, width), Multiply(Multiply(kc_local, c.kb), bytes_))),
                       PackedAGuardBytes(kc_local));
        };
        auto b_size = [&](int64_t nt, int64_t kt) {
            const int64_t kc_local = CeilDivide(kt > 0 ? kt : ic_aligned, c.kb);
            return Align(Multiply(CeilDivide(nt, c.nb), Multiply(Multiply(kc_local, Multiply(kh_, kw_)), b_block_)));
        };
        const auto place_none = [&](int64_t a, int64_t b, int64_t metadata) {
            return PlaceStorage(a, b, metadata, capacity, arch.fields.core_arch_id);
        };

        const bool k_enabled = detail::IsDenseKBlockingEnabled() && selection_.kchunk.available && c.groups == 1 &&
                               kh_ == 3 && kw_ == 3 && sh_ == 1 && sw_ == 1 && kc_ >= 2;

        detail::DenseAnalysisOptions analysis_options;
        analysis_options.element_bytes = bytes_;
        analysis_options.ops_per_mnk =
            2.0 * static_cast<double>(ow_) * static_cast<double>(kh_) * static_cast<double>(kw_);
        analysis_options.b_reuse_per_m_block     = CeilDivide(ow_, c.mb);
        analysis_options.allow_a_cache           = selection_.compact_rows;
        analysis_options.allow_seq_k             = k_enabled;
        analysis_options.allow_split_k           = k_enabled && p.team_workers > 1;
        analysis_options.acc_tile_bytes          = selection_.kchunk.acc_tile_bytes;
        analysis_options.acc_tiles_per_m_block   = CeilDivide(ow_, c.mb);
        analysis_options.split_k_partials_budget = kDirectSplitICPartialsBudget;
        analysis_options.k_align                 = c.kb;

        detail::MatMulTileAnalysis analysis(
            p.m, p.n, ic_aligned, p.team_workers, a_size, b_size, capacity, arch.fields.core_arch_id,
            [&](int64_t, int64_t) { return meta_bytes_; }, place_none, analysis_options);
        detail::MatMulTileConfig tile{ p.mb, c.nb, c.kb, 1, 1, 1, detail::DenseKMode::None, false };
        analysis.BestTileConfig(tile);

        p.m_tile         = tile.m_tile;
        p.n_tile         = tile.n_tile;
        p.k_mode         = tile.k_mode;
        p.split_k        = tile.k_mode == detail::DenseKMode::SplitK ? std::max<int64_t>(2, tile.split_k) : 1;
        p.k_tile         = tile.k_mode == detail::DenseKMode::None ?
                               ic_aligned :
                               std::min(ic_aligned, Multiply(CeilDivide(std::max(tile.k_tile, c.kb), c.kb), c.kb));
        p.m_threads      = tile.m_thread;
        p.n_threads      = tile.n_thread;
        p.acc_tile_bytes = selection_.kchunk.acc_tile_bytes;
        p.a_bytes        = a_size(p.m_tile, p.k_tile);
        p.b_bytes        = b_size(p.n_tile, p.k_tile);
        p.bias_bytes     = meta_bytes_;

        const int64_t out_w_tiles = CeilDivide(ow_, c.mb);
        if (p.k_mode == detail::DenseKMode::None) {
            p.acc_bytes              = 0;
            p.tcm                    = place_none(p.a_bytes, p.b_bytes, p.bias_bytes);
            p.order                  = tile.prefer_nm && CeilDivide(n_, Multiply(p.n_tile, p.n_threads)) > 1 ?
                                           detail::DenseLoopOrder::NM :
                                           detail::DenseLoopOrder::MN;
            p.a_offset               = 0;
            p.acc_offset             = p.a_bytes;
            p.bias_offset            = p.a_bytes;
            p.a_cache_offset         = Align(Add(p.a_bytes, meta_bytes_));
            const int64_t guard_full = PackedAGuardBytes(kc_);
            p.a_cache_bytes          = selection_.compact_rows && p.tcm.a_offset >= 0 && p.n_threads == 1 &&
                                      p.order == detail::DenseLoopOrder::NM ?
                                           detail::DensePackedACacheBytes(p.a_bytes - guard_full,
                                                                          CeilDivide(CeilDivide(p.m, p.m_tile), p.m_threads),
                                                                          CeilDivide(CeilDivide(p.n, p.n_tile), p.n_threads)) :
                                           0;
            p.partials_split_stride  = 0;
            p.partials_bytes         = 0;
            p.worker_bytes           = Align(Add(p.a_cache_offset, p.a_cache_bytes));
            p.workspace_bytes        = Multiply(p.worker_bytes, p.workers);
        } else {
            // P0-3 & P0-4 & P0-8: conservative non-overlapping placement, no a_cache,
            // and full private DDR fallback scratch for A_chunk + C_acc + metadata.
            p.acc_bytes = Align(
                Multiply(Multiply(Multiply(p.m_tile, out_w_tiles), CeilDivide(p.n_tile, c.nb)), p.acc_tile_bytes));
            p.tcm   = detail::PlaceDenseStorageWithAcc(p.a_bytes, p.b_bytes, p.acc_bytes, p.bias_bytes, capacity,
                                                       arch.fields.core_arch_id);
            p.order = detail::DenseLoopOrder::MN;
            p.a_cache_bytes  = 0;
            p.a_offset       = 0;
            p.acc_offset     = p.a_bytes;
            p.bias_offset    = Add(p.acc_offset, p.acc_bytes);
            p.a_cache_offset = Align(Add(p.bias_offset, p.bias_bytes));
            p.worker_bytes   = p.a_cache_offset;
            if (p.k_mode == detail::DenseKMode::SplitK) {
                p.partials_split_stride = Align(Multiply(Multiply(Multiply(oh_, out_w_tiles), nc_), p.acc_tile_bytes));
                p.partials_bytes        = Multiply(p.split_k, p.partials_split_stride);
            } else {
                p.partials_split_stride = 0;
                p.partials_bytes        = 0;
            }
            p.workspace_bytes = Add(p.partials_bytes, Multiply(p.worker_bytes, p.workers));
        }
    }

    int64_t PackedWidthPanels(int64_t width) const {
        const auto mb = selection_.config.mb;
        SPINE_EXPECT(sw_ > 0 && mb % sw_ == 0, "DirectConv stride must divide the packed M block");
        if (selection_.compact_rows) {
            return CeilDivide(Add(Multiply(width - 1, sw_), kw_), mb);
        }
        return Add(CeilDivide(width, mb / sw_), CeilDivide(Multiply(kw_ - 1, dw_), mb));
    }

    int64_t PackedAGuardBytes(int64_t kc_local) const {
        if (!selection_.compact_rows) {
            return kDirectPackedAGuard;
        }
        const auto & c               = selection_.config;
        const auto   physical_panels = Add(CeilDivide(ow_, c.mb / sw_), int64_t{ 1 });
        const auto   extra_panels    = physical_panels - PackedWidthPanels(ow_);
        const auto   tail_bytes = Multiply(Multiply(extra_panels, kc_local), Multiply(c.mb, Multiply(c.kb, bytes_)));
        return std::max<int64_t>(4096, tail_bytes);
    }

    detail::DenseTcmLayout PlaceStorage(int64_t         a_bytes,
                                        int64_t         b_bytes,
                                        int64_t         metadata,
                                        int64_t         capacity,
                                        SpineCoreArchID arch) const {
        auto layout = detail::PlaceDenseStorage(a_bytes, b_bytes, metadata, capacity, arch);
        if (layout.a_offset >= 0) {
            return layout;
        }
        const auto payload    = a_bytes - PackedAGuardBytes(kc_);
        const bool use_hw_tcm = ::spacemit::core::GetTargetHardwareProfile(arch).has_hardware_tcm;
        if (use_hw_tcm && selection_.compact_rows && b_bytes <= layout.data_capacity &&
            payload <= layout.data_capacity - b_bytes && a_bytes <= capacity) {
            layout.a_offset       = 0;
            layout.b_offset       = payload;
            const auto end        = Add(payload, b_bytes);
            layout.bias_offset    = metadata && Align(metadata) <= capacity - end ? end : -1;
            layout.required_bytes = std::max(a_bytes, Add(end, layout.bias_offset >= 0 ? Align(metadata) : 0));
        }
        return layout;
    }

    void PackAChunk(const void * input,
                    int64_t      batch,
                    int64_t      group,
                    int64_t      hi,
                    int64_t      wi,
                    int64_t      h,
                    int64_t      w,
                    int64_t      ic_begin,
                    int64_t      ic_valid,
                    int64_t      kc_local,
                    uint8_t *    a,
                    void *       pad,
                    int64_t      mc,
                    int64_t      a_h,
                    int64_t      a_mc,
                    int64_t      a_block) const {
        const auto &  c         = selection_.config;
        const int64_t y0        = hi * sh_ - ph_;
        const int64_t x0        = wi * sw_ - pw_;
        const int64_t y_count   = (h - 1) * sh_ + kh_;
        const int64_t x_count   = (w - 1) * sw_ + (kw_ - 1) * dw_ + 1;
        const int64_t first_x   = std::clamp<int64_t>(x0, 0, iw_);
        const int64_t available = std::max<int64_t>(0, std::min(iw_, x0 + x_count) - first_x);
        auto *        base      = static_cast<const uint8_t *>(input);
        for (int64_t y = 0; y < y_count; ++y) {
            const int64_t iy   = y0 + y;
            auto *        dest = a + y * a_h;
            if (iy < 0 || iy >= ih_ || available == 0) {
                std::memset(dest, *static_cast<const uint8_t *>(pad), static_cast<size_t>(a_h));
                continue;
            }
            auto * src = const_cast<uint8_t *>(base + batch * input_layout_.strides[0] + iy * input_layout_.strides[1] +
                                               first_x * input_layout_.strides[2] + (group * icg_ + ic_begin) * bytes_);
            const std::array<int64_t, 2> in_stride{ input_layout_.strides[2], bytes_ };
            const std::array<int64_t, 2> out_stride{ a_mc, a_block };
            const std::array<int64_t, 4> out_size{ mc, kc_local, c.mb, c.kb };
            if (x0 < 0) {
                selection_.slide(src, 0, in_stride, dest, 0, out_stride, { available, ic_valid }, out_size, { -x0, 0 },
                                 pad);
            } else {
                selection_.pack(src, 0, in_stride, dest, 0, out_stride, { available, ic_valid }, out_size, pad);
            }
        }
    }

    void RunSeqIC(const std::vector<DLTensor *> & inputs,
                  std::vector<DLTensor *> &       outputs,
                  void *                          workspace,
                  int64_t                         worker_id,
                  spert::Context *                context,
                  int64_t                         group_begin,
                  int64_t                         group_step,
                  int64_t                         m_begin,
                  int64_t                         m_end,
                  int64_t                         n_begin,
                  int64_t                         n_end) const {
        const auto & c = selection_.config;
        auto *       scratch =
            static_cast<uint8_t *>(workspace) + schedule_.partials_bytes + worker_id * schedule_.worker_bytes;
        auto *     shared = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool tcm    = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        auto * a = tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
        auto * b_tcm = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
        auto * acc =
            tcm && schedule_.tcm.acc_offset >= 0 ? shared + schedule_.tcm.acc_offset : scratch + schedule_.acc_offset;
        auto * meta = tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                              scratch + schedule_.bias_offset;

        const auto *  weight_base = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        auto *        pad         = detail::BufferData(inputs[5]);
        auto *        output_root = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        const int64_t mc          = PackedWidthPanels(ow_);
        const int64_t out_w_tiles = CeilDivide(ow_, c.mb);
        const int64_t a_block     = c.mb * c.kb * bytes_;
        const int64_t tile_bytes  = schedule_.acc_tile_bytes;
        const int64_t kw_kh_b     = kh_ * kw_ * b_block_;

        for (int64_t g = group_begin; g < c.groups; g += group_step) {
            sk::spe_epilogue_params_t<float> epilogue{};
            ConfigureEpilogue(inputs, g, meta, epilogue);
            for (int64_t batch = 0; batch < output_layout_.shape[0]; ++batch) {
                for (int64_t hi = m_begin; hi < m_end; hi += schedule_.m_tile) {
                    const int64_t h        = std::min(schedule_.m_tile, m_end - hi);
                    const int64_t packed_h = (h - 1) * sh_ + kh_;
                    for (int64_t ni = n_begin; ni < n_end; ni += schedule_.n_tile) {
                        const int64_t                nt         = std::min(schedule_.n_tile, n_end - ni);
                        const int64_t                n_panels   = CeilDivide(nt, c.nb);
                        const std::array<int64_t, 3> acc_stride = { out_w_tiles * n_panels * tile_bytes,
                                                                    n_panels * tile_bytes, tile_bytes };
                        const auto *                 w_n_base   = weight_base + g * b_group_ + (ni / c.nb) * b_row_;

                        for (int64_t ic_begin = 0; ic_begin < icg_; ic_begin += schedule_.k_tile) {
                            const int64_t ic_valid    = std::min(schedule_.k_tile, icg_ - ic_begin);
                            const int64_t kc_local    = CeilDivide(ic_valid, c.kb);
                            const int64_t a_mc        = kc_local * a_block;
                            const int64_t a_h         = mc * a_mc;
                            const int64_t a_batch     = packed_h * a_h;
                            const int64_t b_chunk_off = (ic_begin / c.kb) * kw_kh_b;
                            const int64_t b_row_local = kc_local * kw_kh_b;

                            PackAChunk(detail::BufferData(inputs[0]), batch, g, hi, 0, h, ow_, ic_begin, ic_valid,
                                       kc_local, a, pad, mc, a_h, a_mc, a_block);

                            const uint8_t * w_ptr    = w_n_base + b_chunk_off;
                            int64_t         w_stride = b_row_;
                            if (b_tcm) {
                                detail::CopyPackedBChunk(b_tcm, w_n_base, n_panels, b_row_, b_chunk_off, b_row_local);
                                w_ptr    = b_tcm;
                                w_stride = b_row_local;
                            }
                            selection_.kchunk.direct_acc(a, { a_h, a_mc, a_block }, w_ptr,
                                                         { w_stride, kw_kh_b, kw_ * b_block_, b_block_ }, acc,
                                                         acc_stride, h, ow_, nt, kc_local, ic_begin == 0);
                        }
                        for (int64_t h_off = 0; h_off < h; ++h_off) {
                            auto * out_row = output_root + output_layout_.Offset(
                                                               ((batch * oh_ + hi + h_off) * ow_) * oc_ + g * n_ + ni);
                            selection_.kchunk.finalize(acc + h_off * acc_stride[0], { acc_stride[1], acc_stride[2] }, 0,
                                                       1, nullptr, { 0, 0 }, out_row,
                                                       { c.mb * output_layout_.strides[2], output_layout_.strides[2] },
                                                       ow_, nt, 0, ni, &epilogue);
                        }
                    }
                }
            }
        }
    }

    void RunSplitIC(const std::vector<DLTensor *> & inputs,
                    std::vector<DLTensor *> &       outputs,
                    void *                          workspace,
                    int64_t                         worker_id,
                    int64_t                         worker_num,
                    spert::Context *                context) const {
        const auto & c = selection_.config;
        // P0-7 context-free fallback: deterministic barrier-free SeqIC across workers.
        if (context == nullptr) {
            int64_t m_begin = 0, m_end = oh_, n_begin = 0, n_end = n_;
            if (oh_ >= nc_) {
                m_begin = detail::PartitionStart(oh_, worker_id, worker_num);
                m_end   = detail::PartitionStart(oh_, worker_id + 1, worker_num);
            } else {
                n_begin = std::min(detail::PartitionStart(nc_, worker_id, worker_num) * c.nb, n_);
                n_end   = std::min(detail::PartitionStart(nc_, worker_id + 1, worker_num) * c.nb, n_);
            }
            if (m_begin < m_end && n_begin < n_end) {
                RunSeqIC(inputs, outputs, workspace, worker_id, nullptr, 0, 1, m_begin, m_end, n_begin, n_end);
            }
            return;
        }

        auto * partials_base = static_cast<uint8_t *>(workspace);
        auto * scratch       = partials_base + schedule_.partials_bytes + worker_id * schedule_.worker_bytes;

        const auto *                 weight_base       = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        auto *                       pad               = detail::BufferData(inputs[5]);
        auto *                       output_root       = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        const int64_t                mc                = PackedWidthPanels(ow_);
        const int64_t                out_w_tiles       = CeilDivide(ow_, c.mb);
        const int64_t                a_block           = c.mb * c.kb * bytes_;
        const int64_t                tile_bytes        = schedule_.acc_tile_bytes;
        const int64_t                kw_kh_b           = kh_ * kw_ * b_block_;
        const std::array<int64_t, 3> global_acc_stride = { out_w_tiles * nc_ * tile_bytes, nc_ * tile_bytes,
                                                           tile_bytes };

        const auto    range        = detail::GetDenseWorkerRange(schedule_, worker_id);
        const int64_t total_row_nc = Multiply(oh_, nc_);
        const int64_t fin_begin    = detail::PartitionStart(total_row_nc, worker_id, worker_num);
        const int64_t fin_end      = detail::PartitionStart(total_row_nc, worker_id + 1, worker_num);

        const int64_t batches = output_layout_.shape[0];
        for (int64_t batch = 0; batch < batches; ++batch) {
            // Re-acquire thread-local shared_buffer() at each phase boundary in case a fiber migrated across sync().
            auto *     shared = static_cast<uint8_t *>(context->shared_buffer().data);
            const bool tcm    = detail::CanUseDenseTcm(schedule_.tcm, shared, context->shared_buffer().size);
            auto *     a =
                tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
            auto * b_tcm   = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
            auto * acc_tcm = tcm && schedule_.tcm.acc_offset >= 0 ? shared + schedule_.tcm.acc_offset : nullptr;

            // Phase 1: Parallel IC-split accumulation into partials[k_tid].
            if (range.group_begin < 1 && range.m_begin < range.m_end && range.n_begin < range.n_end &&
                range.k_begin < range.k_end) {
                const bool multi_ic_chunk = (range.k_end - range.k_begin) > schedule_.k_tile;
                const bool stage_in_tcm   = multi_ic_chunk && acc_tcm != nullptr;
                for (int64_t hi = range.m_begin; hi < range.m_end; hi += schedule_.m_tile) {
                    const int64_t h        = std::min(schedule_.m_tile, range.m_end - hi);
                    const int64_t packed_h = (h - 1) * sh_ + kh_;
                    for (int64_t ni = range.n_begin; ni < range.n_end; ni += schedule_.n_tile) {
                        const int64_t                nt            = std::min(schedule_.n_tile, range.n_end - ni);
                        const int64_t                n_panels      = CeilDivide(nt, c.nb);
                        const std::array<int64_t, 3> local_acc_str = { out_w_tiles * n_panels * tile_bytes,
                                                                       n_panels * tile_bytes, tile_bytes };
                        const int64_t                partial_off   = range.k_tid * schedule_.partials_split_stride +
                                                    hi * global_acc_stride[0] + (ni / c.nb) * tile_bytes;
                        const auto * w_n_base = weight_base + (ni / c.nb) * b_row_;

                        for (int64_t ic_begin = range.k_begin; ic_begin < range.k_end; ic_begin += schedule_.k_tile) {
                            const int64_t ic_valid    = std::min(schedule_.k_tile, range.k_end - ic_begin);
                            const int64_t kc_local    = CeilDivide(ic_valid, c.kb);
                            const int64_t a_mc        = kc_local * a_block;
                            const int64_t a_h         = mc * a_mc;
                            const int64_t a_batch     = packed_h * a_h;
                            const int64_t b_chunk_off = (ic_begin / c.kb) * kw_kh_b;
                            const int64_t b_row_local = kc_local * kw_kh_b;

                            PackAChunk(detail::BufferData(inputs[0]), batch, 0, hi, 0, h, ow_, ic_begin, ic_valid,
                                       kc_local, a, pad, mc, a_h, a_mc, a_block);

                            const uint8_t * w_ptr    = w_n_base + b_chunk_off;
                            int64_t         w_stride = b_row_;
                            if (b_tcm) {
                                detail::CopyPackedBChunk(b_tcm, w_n_base, n_panels, b_row_, b_chunk_off, b_row_local);
                                w_ptr    = b_tcm;
                                w_stride = b_row_local;
                            }
                            if (stage_in_tcm) {
                                selection_.kchunk.direct_acc(
                                    a, { a_h, a_mc, a_block }, w_ptr, { w_stride, kw_kh_b, kw_ * b_block_, b_block_ },
                                    acc_tcm, local_acc_str, h, ow_, nt, kc_local, ic_begin == range.k_begin);
                            } else {
                                selection_.kchunk.direct_acc(a, { a_h, a_mc, a_block }, w_ptr,
                                                             { w_stride, kw_kh_b, kw_ * b_block_, b_block_ },
                                                             partials_base + partial_off, global_acc_stride, h, ow_, nt,
                                                             kc_local, ic_begin == range.k_begin);
                            }
                        }
                        if (stage_in_tcm) {
                            for (int64_t h_off = 0; h_off < h; ++h_off) {
                                for (int64_t wt = 0; wt < out_w_tiles; ++wt) {
                                    spe_memcpy(partials_base + partial_off + h_off * global_acc_stride[0] +
                                                   wt * global_acc_stride[1],
                                               acc_tcm + h_off * local_acc_str[0] + wt * local_acc_str[1],
                                               static_cast<size_t>(n_panels * tile_bytes));
                                }
                            }
                        }
                    }
                }
            }

            // P0-7: ALL worker_num threads unconditionally enter the barrier before Phase 2.
            SPINE_EXPECT(context->sync() == spert::Status::Ok, "DirectConv SplitIC synchronization failed");

            // Phase 2: Parallel reduction + single-shot finalize across ALL workers.
            if (fin_begin < fin_end) {
                auto *     p2_shared = static_cast<uint8_t *>(context->shared_buffer().data);
                const bool p2_tcm    = detail::CanUseDenseTcm(schedule_.tcm, p2_shared, context->shared_buffer().size);
                auto *     meta = p2_tcm && schedule_.tcm.bias_offset >= 0 ? p2_shared + schedule_.tcm.bias_offset :
                                                                             scratch + schedule_.bias_offset;
                sk::spe_epilogue_params_t<float> epilogue{};
                ConfigureEpilogue(inputs, 0, meta, epilogue);
                for (int64_t t = fin_begin; t < fin_end; ++t) {
                    const int64_t hi      = t / nc_;
                    const int64_t nc_idx  = t % nc_;
                    const int64_t ni      = nc_idx * c.nb;
                    const int64_t nt      = std::min(c.nb, n_ - ni);
                    auto *        out_row = output_root + output_layout_.Offset(((batch * oh_ + hi) * ow_) * oc_ + ni);
                    selection_.kchunk.finalize(partials_base + hi * global_acc_stride[0] + nc_idx * tile_bytes,
                                               { global_acc_stride[1], global_acc_stride[2] },
                                               schedule_.partials_split_stride, schedule_.split_k, nullptr, { 0, 0 },
                                               out_row, { c.mb * output_layout_.strides[2], output_layout_.strides[2] },
                                               ow_, nt, 0, ni, &epilogue);
                }
            }

            if (batch + 1 < batches) {
                SPINE_EXPECT(context->sync() == spert::Status::Ok, "DirectConv SplitIC batch synchronization failed");
            }
        }
    }

  protected:
    const bool            quantized_;
    const DirectSelection selection_;
    const bool            has_bias_;
    int64_t               bytes_, ic_, oc_, icg_, n_, kh_, kw_, sh_, sw_, dw_, nc_, kc_;
    int64_t               b_block_, b_row_, b_group_, meta_bytes_;
    AlgorithmEpilogue     epilogue_;

    TensorLayout          input_layout_, output_layout_;
    detail::DenseSchedule schedule_;
    int64_t               ih_{ 0 }, iw_{ 0 }, oh_{ 0 }, ow_{ 0 }, ph_{ 0 }, pw_{ 0 };
};
}  // namespace spacemit::operator_impl::detail
