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
constexpr int64_t kDirectPackedAGuard = 16 * 1024;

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
        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.m_begin == range.m_end || range.n_begin == range.n_end ||
            range.group_begin >= selection_.config.groups) {
            return;
        }
        if (!detail::BufferData(inputs[1]) || !detail::BufferData(inputs[5]) || !workspace || !output ||
            (input_layout_.count && !detail::BufferData(inputs[0])) || (has_bias_ && !detail::BufferData(inputs[2]))) {
            SPINE_THROW_INVALID_ARGUMENT("missing DirectConv runtime storage");
        }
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
        const int64_t out_bytes   = output_layout_.element_bytes;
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
                                                                          (schedule_.a_bytes - PackedAGuardBytes()) :
                                                                     nullptr;
                        if (cached && n != range.n_begin) {
                            spe_memcpy(a, cached, a_batch);
                        } else {
                            PackA(detail::BufferData(inputs[0]), batch, g, hi, wi, h, w, a, pad, mc, a_h, a_mc,
                                     a_block);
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

  protected:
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
        if (!p.m || !ow_ || !output_layout_.shape[0]) {
            p.m = 0;
            return;
        }
        const int64_t          capacity = options.shared_mem_bytes;
        const SpineArchInfoDef arch{ options.arch };
        const auto             guard  = PackedAGuardBytes();
        auto                   a_size = [&](int64_t mt, int64_t) {
            const int64_t h     = Add(Multiply(mt - 1, sh_), kh_);
            const int64_t width = Multiply(PackedWidthPanels(ow_), c.mb);
            return Add(Align(Multiply(Multiply(h, Multiply(CeilDivide(width, c.mb), c.mb)),
                                                        Multiply(Multiply(kc_, c.kb), bytes_))),
                                         guard);
        };
        auto b_size = [&](int64_t nt, int64_t) {
            return Align(Multiply(CeilDivide(nt, c.nb), b_row_));
        };
        const auto place = [&](int64_t a, int64_t b, int64_t metadata) {
            return PlaceStorage(a, b, metadata, capacity, arch.fields.core_arch_id);
        };
        detail::DenseAnalysisOptions analysis_options;
        analysis_options.element_bytes = bytes_;
        analysis_options.ops_per_mnk =
            2.0 * static_cast<double>(ow_) * static_cast<double>(kh_) * static_cast<double>(kw_);
        analysis_options.b_reuse_per_m_block = CeilDivide(ow_, c.mb);
        analysis_options.allow_a_cache       = selection_.compact_rows;
        detail::MatMulTileAnalysis analysis(
            p.m, p.n, kc_ * c.kb, p.team_workers, a_size, b_size, capacity, arch.fields.core_arch_id,
            [&](int64_t, int64_t) { return meta_bytes_; }, place, analysis_options);
        detail::MatMulTileConfig tile{ p.mb, c.nb, c.kb, 1, 1 };
        analysis.BestTileConfig(tile);
        p.m_tile     = tile.m_tile;
        p.n_tile     = tile.n_tile;
        p.m_threads  = tile.m_thread;
        p.n_threads  = tile.n_thread;
        p.a_bytes    = a_size(p.m_tile, 0);
        p.b_bytes    = b_size(p.n_tile, 0);
        p.bias_bytes = meta_bytes_;
        p.tcm        = place(p.a_bytes, p.b_bytes, p.bias_bytes);
        // Honor the loop order selected by MatMulTileAnalysis so runtime execution
        // matches the analyzed packing and DRAM traffic contract.
        p.order = tile.prefer_nm && CeilDivide(n_, Multiply(p.n_tile, p.n_threads)) > 1 ? detail::DenseLoopOrder::NM :
                                                                                          detail::DenseLoopOrder::MN;
        p.bias_offset    = p.a_bytes;
        p.a_cache_offset = Align(Add(p.a_bytes, meta_bytes_));
        // Cache only the compact-row contract changed here; physical rows
        // also contain complete unused panels that would add DDR traffic.
        // N teams would duplicate the same A section in every worker.
        p.a_cache_bytes =
            selection_.compact_rows && p.tcm.a_offset >= 0 && p.n_threads == 1 &&
                    p.order == detail::DenseLoopOrder::NM ?
                detail::DensePackedACacheBytes(p.a_bytes - guard, CeilDivide(CeilDivide(p.m, p.m_tile), p.m_threads),
                                               CeilDivide(CeilDivide(p.n, p.n_tile), p.n_threads)) :
                0;
        p.worker_bytes    = Align(Add(p.a_cache_offset, p.a_cache_bytes));
        p.workspace_bytes = Multiply(p.worker_bytes, p.workers);
    }

    int64_t PackedWidthPanels(int64_t width) const {
        const auto mb = selection_.config.mb;
        SPINE_EXPECT(sw_ > 0 && mb % sw_ == 0, "DirectConv stride must divide the packed M block");
        if (selection_.compact_rows) {
            return CeilDivide(Add(Multiply(width - 1, sw_), kw_), mb);
        }
        // Kernels consume full input panels for an output tail. Reserve the
        // final sliding window on EVERY input row; a trailing byte guard alone
        // cannot replace a missing MC panel when KC is large.
        return Add(CeilDivide(width, mb / sw_), CeilDivide(Multiply(kw_ - 1, dw_), mb));
    }

    int64_t PackedAGuardBytes() const {
        if (!selection_.compact_rows) {
            return kDirectPackedAGuard;
        }
        const auto & c               = selection_.config;
        const auto   physical_panels = Add(CeilDivide(ow_, c.mb / sw_), int64_t{ 1 });
        const auto   extra_panels    = physical_panels - PackedWidthPanels(ow_);
        // Admitted kernels read the next MC panel only for unstored M-tail lanes.
        // Intermediate rows may share that read span with the following row;
        // the final row needs a KC-sized guard. Retain Default's 4 KiB floor.
        const auto   tail_bytes      = Multiply(Multiply(extra_panels, kc_), Multiply(c.mb, Multiply(c.kb, bytes_)));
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
        const auto payload    = a_bytes - PackedAGuardBytes();
        const bool use_hw_tcm = ::spacemit::core::GetTargetHardwareProfile(arch).has_hardware_tcm;
        if (use_hw_tcm && selection_.compact_rows && b_bytes <= layout.data_capacity &&
            payload <= layout.data_capacity - b_bytes && a_bytes <= capacity) {
            // Pack writes only logical panels. The trailing activation read
            // belongs to unstored M lanes and may borrow the following B bytes.
            // Run packs A, copies B, then invokes the read-only kernel.
            layout.a_offset       = 0;
            layout.b_offset       = payload;
            const auto end        = Add(payload, b_bytes);
            layout.bias_offset    = metadata && Align(metadata) <= capacity - end ? end : -1;
            layout.required_bytes = std::max(a_bytes, Add(end, layout.bias_offset >= 0 ? Align(metadata) : 0));
        }
        return layout;
    }

    void PackA(const void * input,
               int64_t      batch,
               int64_t      group,
               int64_t      hi,
               int64_t      wi,
               int64_t      h,
               int64_t      w,
               uint8_t *    a,
               void *       pad,
               int64_t      mc,
               int64_t      a_h,
               int64_t      a_mc,
               int64_t      a_block) const {
        const auto &  c  = selection_.config;
        const int64_t y0 = hi * sh_ - ph_, x0 = wi * sw_ - pw_;
        const int64_t y_count   = (h - 1) * sh_ + kh_;
        const int64_t x_count   = (w - 1) * sw_ + (kw_ - 1) * dw_ + 1;
        const int64_t first_x   = std::clamp<int64_t>(x0, 0, iw_);
        const int64_t available = std::max<int64_t>(0, std::min(iw_, x0 + x_count) - first_x);
        auto *        base      = static_cast<const uint8_t *>(input);
        for (int64_t y = 0; y < y_count; ++y) {
            const int64_t iy   = y0 + y;
            auto *        dest = a + y * a_h;
            if (iy < 0 || iy >= ih_ || available == 0) {
                // FP16 padding is zero; INT8 padding repeats the input zero point.
                std::memset(dest, *static_cast<const uint8_t *>(pad), a_h);
                continue;
            }
            auto * src = const_cast<uint8_t *>(base + batch * input_layout_.strides[0] + iy * input_layout_.strides[1] +
                                               first_x * input_layout_.strides[2] + group * icg_ * bytes_);
            const std::array<int64_t, 2> in_stride{ input_layout_.strides[2], bytes_ }, out_stride{ a_mc, a_block };
            const std::array<int64_t, 4> out_size{ mc, kc_, c.mb, c.kb };
            if (x0 < 0) {
                selection_.slide(src, 0, in_stride, dest, 0, out_stride, { available, icg_ }, out_size, { -x0, 0 },
                                 pad);
            } else {
                selection_.pack(src, 0, in_stride, dest, 0, out_stride, { available, icg_ }, out_size, pad);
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
