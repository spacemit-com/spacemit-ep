// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "core/core.h"

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;
using core::SpineDims;

// Rank-one scheduling keeps M on output width. Both narrow (K1) and wide (K3)
// paths call the unified 1xKW spe_direct_conv2d_quantize_v2 interface and
// pack per-dilation residues with spe_pack_v2 / spe_pack_slide_v2.
class SpineConv1dDirectDispatch final : public ComputeDispatch {
  public:
    SpineConv1dDirectDispatch(const OperatorItem &                 item,
                              const std::vector<SpineTensorInfo> & inputs,
                              const SpineTensorInfo &              output,
                              const NativeKernelOptions &          options) :
        config_(detail::AlgorithmConvConfig(item)),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")),
        dequant_(output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16),
        has_bias_(item.HasInput(2)) {
        SPINE_EXPECT(inputs.size() == 9 && inputs[0].shape.size() == 3 && output.shape.size() == 3,
                     "Conv1D Direct requires rank-three activations and nine operand slots");
        const auto & c = config_;
        SPINE_EXPECT(c.kernel.size() == 1 && !c.perm_inner && c.strides[0] == 1 &&
                         (output.dtype == core::dtype::kInt8 || dequant_) && inputs[0].shape.back() > 0 &&
                         output.shape.back() > 0 && inputs[0].shape.back() % c.groups == 0 &&
                         output.shape.back() % c.groups == 0,
                     "Conv1D Direct geometry/dtype is unsupported");
        const auto flags = item.GetIntAttribute("epilogue");
        const auto kw    = c.kernel[0];
        ic_              = inputs[0].shape.back();
        oc_              = output.shape.back();
        icg_             = ic_ / c.groups;
        n_               = oc_ / c.groups;
        kc_              = detail::CeilDivide(icg_, c.kb);
        const SpineDims packed{ c.groups, detail::CeilDivide(n_, c.nb), kc_, kw, c.nb, c.kb };
        SPINE_EXPECT(inputs[1].shape == packed, "Conv1D Direct packed weight must be [G,NC,KC,KW,NB,KB]");
        SPINE_EXPECT(
            item.HasInput(5) && detail::ValidDenseConvPad(inputs[0], inputs[5], flags, detail::Multiply(kc_, c.kb)),
            "Conv1D Direct requires an aligned-channel padding row or an INT8 DEQUANT scalar");
        SPINE_EXPECT(item.HasInput(6) && item.HasInput(7), "Conv1D Direct requires prepared scale and correction");
        const std::array<int, 3> block{ int(c.mb), int(c.nb), int(c.kb) };
        kernel2d_ = detail::SelectDirectKernel(options.arch, inputs[0].dtype, output.dtype, block, { 1, int(kw) },
                                               { 1, 1 }, flags);
        SPINE_EXPECT(kernel2d_, "Conv1D Direct kernel unavailable");
        const auto layout = detail::PackTileLayout(inputs[0].dtype, c.mb, c.kb);
        pack_             = sk::get_spe_pack_function_v2(options.arch, layout);
        slide_            = sk::get_spe_pack_slide_function_v2(options.arch, layout);
        SPINE_EXPECT(pack_ && slide_, "Conv1D Direct packing artifact unavailable");
        kchunk_ = detail::SelectDirectConv2dKChunkKernels(options.arch, inputs[0].dtype, output.dtype, c.mb, c.nb, c.kb,
                                                          1, kw, 1, 1, static_cast<size_t>(flags));
        b_block_ = detail::Multiply(c.nb, c.kb);
        b_row_   = detail::Multiply(detail::Multiply(kc_, kw), b_block_);
        b_group_ = detail::Multiply(detail::CeilDivide(n_, c.nb), b_row_);
        epilogue_.Initialize(item, inputs, oc_, c.groups, c.nb, dequant_);
    }

    std::string_view Name() const override { return "conv1d_direct_int8"; }

    size_t WorkspaceBytes() const override { return size_t(schedule_.workspace_bytes); }

    DenseScheduleDebugInfo DebugDenseSchedule() const override {
        return { static_cast<uint8_t>(schedule_.k_mode),
                 schedule_.m_tile,
                 schedule_.n_tile,
                 schedule_.k_tile,
                 schedule_.m_threads,
                 schedule_.n_threads,
                 schedule_.split_k,
                 false,
                 schedule_.m_macro,
                 schedule_.n_macro };
    }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 9 && inputs[0].shape.size() == 3 && output.shape.size() == 3,
                     "Conv1D Direct redispatch changes rank/arity");
        const auto next = detail::AlgorithmConfigForShape(item, inputs[0]);
        SPINE_EXPECT(padding_algorithm_ == item.GetStringAttribute("padding_algorithm", "EXPLICIT") &&
                         detail::SameAlgorithmConfig(config_, next, detail::AlgorithmRuntimePadding(item)) &&
                         item.GetIntAttribute("epilogue") == epilogue_.flags && inputs[0].shape.back() == ic_ &&
                         output.shape.back() == oc_ && inputs[0].shape[0] == output.shape[0],
                     "Conv1D Direct redispatch changes immutable kernel selection");
        epilogue_.CheckPreparedOperands(inputs, output);
        epilogue_.CheckRuntimeDequantLayouts(item, inputs);
        TensorBytes(inputs[0]);
        TensorBytes(output);
        const auto effective = detail::Add(detail::Multiply(next.kernel[0] - 1, next.dilations[0]), 1);
        const auto padded    = detail::Add(detail::Add(inputs[0].shape[1], next.paddings[0]), next.paddings[1]);
        const auto expected  = padded < effective ? 0 : padded - effective + 1;
        SPINE_EXPECT(output.shape[1] == expected, "Conv1D Direct output shape mismatch");
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        left_pad_      = next.paddings[0];
        MakeSchedule(options);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, schedule_.workers);
        SPINE_EXPECT(worker_num == schedule_.workers, "Conv1D Direct runtime worker count mismatch");
        if (!schedule_.m) {
            return;
        }
        SPINE_EXPECT(detail::BufferData(inputs[0]) && detail::BufferData(inputs[1]) && detail::BufferData(inputs[5]) &&
                         detail::BufferData(inputs[6]) && detail::BufferData(inputs[7]) && workspace &&
                         detail::BufferData(outputs[0]) && (!has_bias_ || detail::BufferData(inputs[2])),
                     "Conv1D Direct runtime storage is missing");
        if (schedule_.k_mode == detail::DenseKMode::SplitK) {
            RunSplitIC(inputs, outputs, workspace, worker_id, worker_num, context);
            return;
        }
        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.group_begin >= config_.groups || range.m_begin == range.m_end || range.n_begin == range.n_end) {
            return;
        }
        if (schedule_.k_mode == detail::DenseKMode::SeqK) {
            RunSeqIC(inputs, outputs, workspace, worker_id, context, range.group_begin, range.group_step, range.m_begin,
                     range.m_end, range.n_begin, range.n_end);
            return;
        }
        const auto & c        = config_;
        const auto & p        = schedule_;
        auto *       scratch  = static_cast<uint8_t *>(workspace) + worker_id * p.worker_bytes;
        auto *       shared   = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool   tcm      = detail::CanUseDenseTcm(p.tcm, shared, context ? context->shared_buffer().size : 0);
        auto *       a        = tcm && p.tcm.a_offset >= 0 ? shared + p.tcm.a_offset : scratch;
        auto *       b        = tcm && p.tcm.b_offset >= 0 ? shared + p.tcm.b_offset : nullptr;
        auto *       metadata = tcm && p.tcm.bias_offset >= 0 ? shared + p.tcm.bias_offset : scratch + p.bias_offset;
        const auto   width    = output_layout_.shape[1];
        void *       pad      = detail::BufferData(inputs[5]);
        for (int64_t group = range.group_begin; group < c.groups; group += range.group_step) {
            epilogue_.CopyGroup(metadata, group, inputs);
            auto ep = epilogue_.Bind(inputs, 0, c.nb, metadata);
            for (int64_t batch = 0; batch < output_layout_.shape[0]; ++batch) {
                int64_t previous_m = -1, previous_n = -1;
                auto    run_tile = [&](int64_t m, int64_t n) {
                    const auto mt = std::min(p.m_tile, range.m_end - m), nt = std::min(p.n_tile, range.n_end - n);
                    const auto mc            = PackedPanels(mt);
                    const auto a_mc          = detail::Multiply(kc_, detail::Multiply(c.mb, c.kb));
                    const auto residue_bytes = detail::Multiply(mc, a_mc);
                    if (m != previous_m) {
                        PackA(inputs, batch, group, m, mt, mc, residue_bytes, a, pad);
                        previous_m = m;
                    }
                    auto * weight = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(inputs[1])) +
                                                             group * b_group_ + (n / c.nb) * b_row_);
                    if (b) {
                        if (n != previous_n) {
                            spe_memcpy(b, weight, detail::CeilDivide(nt, c.nb) * b_row_);
                        }
                        weight = b;
                    }
                    previous_n = n;
                    auto * out = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(outputs[0]))) +
                                 output_layout_.Offset((batch * width + m) * oc_ + group * n_ + n);
                    for (int64_t r = 0; r < c.dilations[0]; ++r) {
                        const auto count = mt > r ? detail::CeilDivide(mt - r, c.dilations[0]) : 0;
                        if (!count) {
                            continue;
                        }
                        kernel2d_(a + r * residue_bytes, 0, { residue_bytes, residue_bytes, a_mc, c.mb * c.kb }, weight,
                                     0, { b_row_, c.kernel[0] * b_block_, c.kernel[0] * b_block_, b_block_ },
                                     out + r * output_layout_.strides[1], 0,
                                     { output_layout_.strides[0], output_layout_.strides[0],
                                    c.dilations[0] * output_layout_.strides[1] },
                                     1, 1, count, nt, icg_, m + r, n, &ep);
                    }
                };
                if (p.order == detail::DenseLoopOrder::MN) {
                    for (int64_t m = range.m_begin; m < range.m_end; m += p.m_tile) {
                        for (int64_t n = range.n_begin; n < range.n_end; n += p.n_tile) {
                            run_tile(m, n);
                        }
                    }
                } else {
                    for (int64_t n = range.n_begin; n < range.n_end; n += p.n_tile) {
                        for (int64_t m = range.m_begin; m < range.m_end; m += p.m_tile) {
                            run_tile(m, n);
                        }
                    }
                }
            }
        }
    }

  private:
    int64_t PackedPanels(int64_t m) const {
        // IME kernels read full output panels plus sliding lookahead, even for
        // masked output tails. Every dilation residue owns its physical guard.
        const auto count     = detail::CeilDivide(m, config_.dilations[0]);
        const auto lookahead = detail::CeilDivide(config_.kernel[0] - 1, config_.mb);
        return detail::Add(detail::CeilDivide(count, config_.mb), lookahead);
    }

    void MakeSchedule(const NativeKernelOptions & options) {
        SPINE_EXPECT(options.shared_mem_bytes <= size_t(INT64_MAX), "Conv1D Direct TCM size overflow");
        const auto & c           = config_;
        auto &       p           = schedule_;
        p                        = {};
        p.m                      = output_layout_.shape[0] ? output_layout_.shape[1] : 0;
        p.n                      = n_;
        p.k                      = icg_;
        p.groups                 = c.groups;
        p.workers                = options.workers;
        p.mb                     = c.mb;
        p.nb                     = c.nb;
        p.kb                     = c.kb;
        p.group_teams            = std::min(c.groups, p.workers);
        p.team_workers           = p.workers / p.group_teams;
        p.m_tile                 = c.mb;
        p.n_tile                 = c.nb;
        const int64_t ic_aligned = detail::Multiply(kc_, c.kb);
        p.k_tile                 = ic_aligned;
        p.m_macro                = p.m;
        p.n_macro                = p.n;
        if (!p.m) {
            return;
        }
        const auto a_size = [&](int64_t mt, int64_t kt) {
            const int64_t kc_local = detail::CeilDivide(kt > 0 ? kt : ic_aligned, c.kb);
            const int64_t residues = (kt > 0 && kt < ic_aligned) ? 1 : c.dilations[0];
            return detail::Align(detail::Multiply(detail::Multiply(PackedPanels(mt), residues),
                                                  detail::Multiply(kc_local, detail::Multiply(c.mb, c.kb))));
        };
        const auto b_size = [&](int64_t nt, int64_t kt) {
            const int64_t kc_local = detail::CeilDivide(kt > 0 ? kt : ic_aligned, c.kb);
            return detail::Align(detail::Multiply(detail::CeilDivide(nt, c.nb),
                                                  detail::Multiply(detail::Multiply(kc_local, c.kernel[0]), b_block_)));
        };
        const int64_t                capacity = options.shared_mem_bytes;
        const auto                   metadata = detail::Align(epilogue_.MetadataBytes());
        const SpineArchInfoDef       arch{ options.arch };
        const bool                   k_enabled = detail::IsDenseKBlockingEnabled() && kchunk_.available && kc_ >= 2;
        detail::DenseAnalysisOptions analysis_options;
        analysis_options.element_bytes = 1;
        analysis_options.ops_per_mnk   = 2.0 * static_cast<double>(c.kernel[0]);
        analysis_options.allow_a_cache = false;
        analysis_options.allow_seq_k   = k_enabled;
        analysis_options.allow_split_k =
            k_enabled && p.team_workers > 1 && c.groups == 1 && c.dilations[0] == 1 && output_layout_.Compact();
        analysis_options.allow_tiled_split_k     = analysis_options.allow_split_k && detail::IsTiledSplitKEnabled();
        analysis_options.acc_tile_bytes          = kchunk_.acc_tile_bytes;
        analysis_options.acc_tiles_per_m_block   = 1;
        analysis_options.split_k_partials_budget = 4 * 1024 * 1024;
        analysis_options.k_align                 = c.kb;
        detail::MatMulTileAnalysis analysis(
            p.m, p.n, ic_aligned, p.team_workers, a_size, b_size, capacity, arch.fields.core_arch_id,
            [=](int64_t, int64_t) { return metadata; }, {}, analysis_options);
        detail::MatMulTileConfig tile{ c.mb, c.nb, c.kb, 1, 1, 1, detail::DenseKMode::None, false };
        analysis.BestTileConfig(tile);
        p.m_tile  = tile.m_tile;
        p.n_tile  = tile.n_tile;
        p.k_mode  = tile.k_mode;
        p.split_k = tile.k_mode == detail::DenseKMode::SplitK ? std::max<int64_t>(2, tile.split_k) : 1;
        p.k_tile =
            tile.k_mode == detail::DenseKMode::None ?
                ic_aligned :
                std::min(ic_aligned, detail::Multiply(detail::CeilDivide(std::max(tile.k_tile, c.kb), c.kb), c.kb));
        p.m_threads = tile.m_thread;
        p.n_threads = tile.n_thread;
        p.m_macro   = (p.k_mode == detail::DenseKMode::SplitK && tile.m_macro > 0) ? std::min(p.m, tile.m_macro) : p.m;
        p.n_macro   = (p.k_mode == detail::DenseKMode::SplitK && tile.n_macro > 0) ? std::min(p.n, tile.n_macro) : p.n;
        p.acc_tile_bytes = kchunk_.acc_tile_bytes;
        p.a_bytes        = a_size(p.m_tile, p.k_tile);
        p.b_bytes        = b_size(p.n_tile, p.k_tile);
        p.bias_bytes     = metadata;
        if (p.k_mode == detail::DenseKMode::None) {
            p.acc_bytes = 0;
            p.tcm       = detail::PlaceDenseStorage(p.a_bytes, p.b_bytes, metadata, capacity, arch.fields.core_arch_id);
            p.order     = tile.prefer_nm && detail::CeilDivide(n_, detail::Multiply(p.n_tile, p.n_threads)) > 1 ?
                              detail::DenseLoopOrder::NM :
                              detail::DenseLoopOrder::MN;
            p.a_offset  = 0;
            p.acc_offset            = p.a_bytes;
            p.bias_offset           = p.a_bytes;
            p.partials_split_stride = 0;
            p.partials_buf_stride   = 0;
            p.partials_bytes        = 0;
            p.worker_bytes          = detail::Align(detail::Add(p.a_bytes, metadata));
            p.workspace_bytes       = detail::Multiply(p.worker_bytes, p.workers);
        } else {
            p.acc_bytes    = detail::Align(detail::Multiply(
                detail::Multiply(detail::CeilDivide(p.m_tile, c.mb), detail::CeilDivide(p.n_tile, c.nb)),
                p.acc_tile_bytes));
            p.tcm          = detail::PlaceDenseStorageWithAcc(p.a_bytes, p.b_bytes, p.acc_bytes, metadata, capacity,
                                                              arch.fields.core_arch_id);
            p.order        = detail::DenseLoopOrder::MN;
            p.a_offset     = 0;
            p.acc_offset   = p.a_bytes;
            p.bias_offset  = detail::Add(p.acc_offset, p.acc_bytes);
            p.worker_bytes = detail::Align(detail::Add(p.bias_offset, metadata));
            if (p.k_mode == detail::DenseKMode::SplitK) {
                const int64_t macro_mc = detail::CeilDivide(p.m_macro, c.mb);
                const int64_t macro_nc = detail::CeilDivide(p.n_macro, c.nb);
                p.partials_split_stride =
                    detail::Align(detail::Multiply(detail::Multiply(macro_mc, macro_nc), p.acc_tile_bytes));
                p.partials_buf_stride = detail::Multiply(p.split_k, p.partials_split_stride);
                const int64_t num_macros =
                    detail::Multiply(detail::CeilDivide(p.m, p.m_macro), detail::CeilDivide(p.n, p.n_macro));
                p.partials_bytes =
                    detail::Multiply(num_macros > 1 ? int64_t{ 2 } : int64_t{ 1 }, p.partials_buf_stride);
            } else {
                p.partials_split_stride = 0;
                p.partials_buf_stride   = 0;
                p.partials_bytes        = 0;
            }
            p.workspace_bytes = detail::Add(p.partials_bytes, detail::Multiply(p.worker_bytes, p.workers));
        }
    }

    void PackAResidueChunk(const std::vector<DLTensor *> & inputs,
                           int64_t                         batch,
                           int64_t                         group,
                           int64_t                         m,
                           int64_t                         r,
                           int64_t                         out_r,
                           int64_t                         mc,
                           int64_t                         ic_begin,
                           int64_t                         ic_valid,
                           int64_t                         kc_local,
                           uint8_t *                       dest,
                           void *                          pad) const {
        const auto & c          = config_;
        const auto   dilation   = c.dilations[0];
        const auto   iw         = input_layout_.shape[1];
        const auto   a_block    = detail::Multiply(c.mb, c.kb);
        const auto   a_mc       = detail::Multiply(kc_local, a_block);
        void *       pad_ptr    = epilogue_.HasScalarPad() ? pad : static_cast<uint8_t *>(pad) + ic_begin;
        const auto   row_start  = m - left_pad_ + r;
        const auto   group_left = row_start < 0 ? detail::CeilDivide(-row_start, dilation) : 0;
        const auto   first_pos  = row_start + detail::Multiply(group_left, dilation);
        const auto   total_rows = detail::Add(out_r, c.kernel[0] - 1);
        if (group_left >= total_rows || first_pos >= iw) {
            sk::scalar::spe_fill_n<1>(dest, detail::Multiply(mc, a_mc), pad_ptr);
            return;
        }
        const auto * in_base = static_cast<const uint8_t *>(detail::BufferData(inputs[0])) +
                               batch * input_layout_.strides[0] + group * icg_ + ic_begin;
        const std::array<int64_t, 2> in_stride{ detail::Multiply(input_layout_.strides[1], dilation), 1 };
        const std::array<int64_t, 2> out_stride{ a_mc, a_block };
        const std::array<int64_t, 4> out_size{ mc, kc_local, c.mb, c.kb };
        const auto                   avail_in        = detail::CeilDivide(iw - first_pos, dilation);
        const auto                   group_available = std::min(avail_in, total_rows - group_left);
        auto *                       input = const_cast<uint8_t *>(in_base + first_pos * input_layout_.strides[1]);
        if (group_left) {
            slide_(input, 0, in_stride, dest, 0, out_stride, { group_available, ic_valid }, out_size, { group_left, 0 },
                   pad_ptr);
        } else {
            pack_(input, 0, in_stride, dest, 0, out_stride, { group_available, ic_valid }, out_size, pad_ptr);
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
        const auto & c       = config_;
        const auto & p       = schedule_;
        auto *       scratch = static_cast<uint8_t *>(workspace) + p.partials_bytes + worker_id * p.worker_bytes;
        auto *       shared  = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool   tcm     = detail::CanUseDenseTcm(p.tcm, shared, context ? context->shared_buffer().size : 0);
        auto *       a_buf   = tcm && p.tcm.a_offset >= 0 ? shared + p.tcm.a_offset : scratch + p.a_offset;
        auto *       b_tcm   = tcm && p.tcm.b_offset >= 0 ? shared + p.tcm.b_offset : nullptr;
        auto *       acc_buf = tcm && p.tcm.acc_offset >= 0 ? shared + p.tcm.acc_offset : scratch + p.acc_offset;
        auto *       meta    = tcm && p.tcm.bias_offset >= 0 ? shared + p.tcm.bias_offset : scratch + p.bias_offset;

        const auto *  w_root      = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        void *        pad         = detail::BufferData(inputs[5]);
        auto *        out_root    = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        const int64_t width       = output_layout_.shape[1];
        const int64_t dilation    = c.dilations[0];
        const int64_t lookahead   = detail::CeilDivide(c.kernel[0] - 1, c.mb);
        const int64_t a_block     = detail::Multiply(c.mb, c.kb);
        const int64_t kw_b        = detail::Multiply(c.kernel[0], b_block_);
        const int64_t tile_bytes  = p.acc_tile_bytes;
        const int64_t out_row_str = detail::Multiply(dilation, output_layout_.strides[1]);

        for (int64_t group = group_begin; group < c.groups; group += group_step) {
            epilogue_.CopyGroup(meta, group, inputs);
            auto ep = epilogue_.Bind(inputs, 0, c.nb, meta);
            for (int64_t batch = 0; batch < output_layout_.shape[0]; ++batch) {
                for (int64_t m = m_begin; m < m_end; m += p.m_tile) {
                    const int64_t mt = std::min(p.m_tile, m_end - m);
                    for (int64_t n = n_begin; n < n_end; n += p.n_tile) {
                        const int64_t                nt         = std::min(p.n_tile, n_end - n);
                        const int64_t                n_panels   = detail::CeilDivide(nt, c.nb);
                        const std::array<int64_t, 2> acc_stride = { n_panels * tile_bytes, tile_bytes };
                        const auto *                 w_n_base   = w_root + group * b_group_ + (n / c.nb) * b_row_;
                        auto * out_base = out_root + output_layout_.Offset((batch * width + m) * oc_ + group * n_ + n);

                        for (int64_t r = 0; r < dilation; ++r) {
                            const int64_t out_r = mt > r ? detail::CeilDivide(mt - r, dilation) : 0;
                            if (!out_r) {
                                continue;
                            }
                            const int64_t mc_r = detail::Add(detail::CeilDivide(out_r, c.mb), lookahead);
                            for (int64_t ic_begin = 0; ic_begin < icg_; ic_begin += p.k_tile) {
                                const int64_t ic_valid    = std::min(p.k_tile, icg_ - ic_begin);
                                const int64_t kc_local    = detail::CeilDivide(ic_valid, c.kb);
                                const int64_t a_mc        = detail::Multiply(kc_local, a_block);
                                const int64_t b_chunk_off = (ic_begin / c.kb) * kw_b;
                                const int64_t b_row_local = detail::Multiply(kc_local, kw_b);

                                PackAResidueChunk(inputs, batch, group, m, r, out_r, mc_r, ic_begin, ic_valid, kc_local,
                                                  a_buf, pad);
                                const uint8_t * w_ptr    = w_n_base + b_chunk_off;
                                int64_t         w_stride = b_row_;
                                if (b_tcm) {
                                    detail::CopyPackedBChunk(b_tcm, w_n_base, n_panels, b_row_, b_chunk_off,
                                                             b_row_local);
                                    w_ptr    = b_tcm;
                                    w_stride = b_row_local;
                                }
                                kchunk_.direct_acc(a_buf, { detail::Multiply(mc_r, a_mc), a_mc, a_block }, w_ptr,
                                                   { w_stride, kw_b, kw_b, b_block_ }, acc_buf,
                                                   { 0, acc_stride[0], acc_stride[1] }, 1, out_r, nt, kc_local,
                                                   ic_begin == 0);
                            }
                            kchunk_.finalize(acc_buf, acc_stride, 0, 1, nullptr, { 0, 0 },
                                             out_base + r * output_layout_.strides[1],
                                             { c.mb * out_row_str, out_row_str }, out_r, nt, 0, n, &ep);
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
        const auto & c = config_;
        const auto & p = schedule_;
        // Context-free fallback: deterministic barrier-free SeqIC across workers.
        if (context == nullptr) {
            const int64_t m_blocks = detail::CeilDivide(p.m, c.mb);
            const int64_t n_blocks = detail::CeilDivide(n_, c.nb);
            int64_t       m_begin = 0, m_end = p.m, n_begin = 0, n_end = n_;
            if (m_blocks >= n_blocks) {
                m_begin = std::min(detail::PartitionStart(m_blocks, worker_id, worker_num) * c.mb, p.m);
                m_end   = std::min(detail::PartitionStart(m_blocks, worker_id + 1, worker_num) * c.mb, p.m);
            } else {
                n_begin = std::min(detail::PartitionStart(n_blocks, worker_id, worker_num) * c.nb, n_);
                n_end   = std::min(detail::PartitionStart(n_blocks, worker_id + 1, worker_num) * c.nb, n_);
            }
            if (m_begin < m_end && n_begin < n_end) {
                RunSeqIC(inputs, outputs, workspace, worker_id, nullptr, 0, 1, m_begin, m_end, n_begin, n_end);
            }
            return;
        }

        auto *        partials_base = static_cast<uint8_t *>(workspace);
        auto *        scratch       = partials_base + p.partials_bytes + worker_id * p.worker_bytes;
        const auto *  w_root        = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        void *        pad           = detail::BufferData(inputs[5]);
        auto *        out_root      = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        const int64_t width         = output_layout_.shape[1];
        const int64_t batches       = output_layout_.shape[0];
        const int64_t lookahead     = detail::CeilDivide(c.kernel[0] - 1, c.mb);
        const int64_t a_block       = detail::Multiply(c.mb, c.kb);
        const int64_t kw_b          = detail::Multiply(c.kernel[0], b_block_);
        const int64_t tile_bytes    = p.acc_tile_bytes;
        const int64_t m_macro_step  = p.m_macro > 0 ? p.m_macro : p.m;
        const int64_t n_macro_step  = p.n_macro > 0 ? p.n_macro : n_;
        const int64_t num_macros =
            detail::Multiply(detail::CeilDivide(p.m, m_macro_step), detail::CeilDivide(n_, n_macro_step));
        const std::array<int64_t, 2> out_str = { c.mb * output_layout_.strides[1], output_layout_.strides[1] };

        int64_t macro_idx = 0;
        for (int64_t batch = 0; batch < batches; ++batch) {
            for (int64_t m0 = 0; m0 < p.m; m0 += m_macro_step) {
                const int64_t m1       = std::min(p.m, m0 + m_macro_step);
                const int64_t macro_mc = detail::CeilDivide(m1 - m0, c.mb);
                for (int64_t n0 = 0; n0 < n_; n0 += n_macro_step, ++macro_idx) {
                    const int64_t n1       = std::min(n_, n0 + n_macro_step);
                    const int64_t macro_nc = detail::CeilDivide(n1 - n0, c.nb);
                    auto *        cur_partials =
                        partials_base + (num_macros > 1 ? (macro_idx & 1) * p.partials_buf_stride : int64_t{ 0 });
                    const std::array<int64_t, 2> macro_acc_stride = { macro_nc * tile_bytes, tile_bytes };

                    // Re-acquire thread-local shared_buffer() at Phase 1 entry (safe across prior sync()).
                    auto *     shared  = static_cast<uint8_t *>(context->shared_buffer().data);
                    const bool tcm     = detail::CanUseDenseTcm(p.tcm, shared, context->shared_buffer().size);
                    auto *     a_buf   = tcm && p.tcm.a_offset >= 0 ? shared + p.tcm.a_offset : scratch + p.a_offset;
                    auto *     b_tcm   = tcm && p.tcm.b_offset >= 0 ? shared + p.tcm.b_offset : nullptr;
                    auto *     acc_tcm = tcm && p.tcm.acc_offset >= 0 ? shared + p.tcm.acc_offset : nullptr;

                    // Phase 1: Parallel IC-split accumulation into cur_partials[k_tid].
                    const auto range = detail::GetDenseMacroWorkerRange(p, worker_id, m0, m1, n0, n1);
                    if (range.group_begin < 1 && range.m_begin < range.m_end && range.n_begin < range.n_end &&
                        range.k_begin < range.k_end) {
                        const bool multi_ic_chunk = (range.k_end - range.k_begin) > p.k_tile;
                        const bool stage_in_tcm   = multi_ic_chunk && acc_tcm != nullptr;
                        for (int64_t mi = range.m_begin; mi < range.m_end; mi += p.m_tile) {
                            const int64_t mt       = std::min(p.m_tile, range.m_end - mi);
                            const int64_t m_panels = detail::CeilDivide(mt, c.mb);
                            const int64_t mc_local = detail::Add(m_panels, lookahead);
                            for (int64_t ni = range.n_begin; ni < range.n_end; ni += p.n_tile) {
                                const int64_t                nt            = std::min(p.n_tile, range.n_end - ni);
                                const int64_t                n_panels      = detail::CeilDivide(nt, c.nb);
                                const std::array<int64_t, 2> local_acc_str = { n_panels * tile_bytes, tile_bytes };
                                const int64_t                partial_off   = range.k_tid * p.partials_split_stride +
                                                            ((mi - m0) / c.mb) * macro_acc_stride[0] +
                                                            ((ni - n0) / c.nb) * tile_bytes;
                                const auto * w_n_base = w_root + (ni / c.nb) * b_row_;

                                for (int64_t ic_begin = range.k_begin; ic_begin < range.k_end; ic_begin += p.k_tile) {
                                    const int64_t ic_valid    = std::min(p.k_tile, range.k_end - ic_begin);
                                    const int64_t kc_local    = detail::CeilDivide(ic_valid, c.kb);
                                    const int64_t a_mc        = detail::Multiply(kc_local, a_block);
                                    const int64_t b_chunk_off = (ic_begin / c.kb) * kw_b;
                                    const int64_t b_row_local = detail::Multiply(kc_local, kw_b);

                                    PackAResidueChunk(inputs, batch, 0, mi, 0, mt, mc_local, ic_begin, ic_valid,
                                                      kc_local, a_buf, pad);
                                    const uint8_t * w_ptr    = w_n_base + b_chunk_off;
                                    int64_t         w_stride = b_row_;
                                    if (b_tcm) {
                                        detail::CopyPackedBChunk(b_tcm, w_n_base, n_panels, b_row_, b_chunk_off,
                                                                 b_row_local);
                                        w_ptr    = b_tcm;
                                        w_stride = b_row_local;
                                    }
                                    if (stage_in_tcm) {
                                        kchunk_.direct_acc(a_buf, { detail::Multiply(mc_local, a_mc), a_mc, a_block },
                                                           w_ptr, { w_stride, kw_b, kw_b, b_block_ }, acc_tcm,
                                                           { 0, local_acc_str[0], local_acc_str[1] }, 1, mt, nt,
                                                           kc_local, ic_begin == range.k_begin);
                                    } else {
                                        kchunk_.direct_acc(a_buf, { detail::Multiply(mc_local, a_mc), a_mc, a_block },
                                                           w_ptr, { w_stride, kw_b, kw_b, b_block_ },
                                                           cur_partials + partial_off,
                                                           { 0, macro_acc_stride[0], macro_acc_stride[1] }, 1, mt, nt,
                                                           kc_local, ic_begin == range.k_begin);
                                    }
                                }
                                if (stage_in_tcm) {
                                    for (int64_t mp = 0; mp < m_panels; ++mp) {
                                        spe_memcpy(cur_partials + partial_off + mp * macro_acc_stride[0],
                                                   acc_tcm + mp * local_acc_str[0],
                                                   static_cast<size_t>(n_panels * tile_bytes));
                                    }
                                }
                            }
                        }
                    }

                    // ALL worker_num threads unconditionally enter the barrier before Phase 2.
                    SPINE_EXPECT(context->sync() == spert::Status::Ok, "Conv1D Direct SplitIC synchronization failed");

                    // Phase 2: Parallel reduction + single-shot finalize for this macro-block.
                    const int64_t macro_tiles = detail::Multiply(macro_mc, macro_nc);
                    const int64_t t_begin     = detail::PartitionStart(macro_tiles, worker_id, worker_num);
                    const int64_t t_end       = detail::PartitionStart(macro_tiles, worker_id + 1, worker_num);
                    if (t_begin < t_end) {
                        auto *     p2_shared = static_cast<uint8_t *>(context->shared_buffer().data);
                        const bool p2_tcm    = detail::CanUseDenseTcm(p.tcm, p2_shared, context->shared_buffer().size);
                        auto *     meta =
                            p2_tcm && p.tcm.bias_offset >= 0 ? p2_shared + p.tcm.bias_offset : scratch + p.bias_offset;
                        epilogue_.CopyGroup(meta, 0, inputs);
                        auto ep = epilogue_.Bind(inputs, 0, c.nb, meta);
                        for (int64_t t = t_begin; t < t_end; ++t) {
                            const int64_t lmc     = t / macro_nc;
                            const int64_t lnc     = t % macro_nc;
                            const int64_t mi      = m0 + lmc * c.mb;
                            const int64_t ni      = n0 + lnc * c.nb;
                            const int64_t rows    = std::min(c.mb, m1 - mi);
                            const int64_t cols    = std::min(c.nb, n1 - ni);
                            auto *        out_ptr = out_root + output_layout_.Offset((batch * width + mi) * oc_ + ni);
                            kchunk_.finalize(cur_partials + lmc * macro_acc_stride[0] + lnc * tile_bytes,
                                             macro_acc_stride, p.partials_split_stride, p.split_k, nullptr, { 0, 0 },
                                             out_ptr, out_str, rows, cols, 0, ni, &ep);
                        }
                    }
                }
            }
            if (num_macros == 1 && batch + 1 < batches) {
                SPINE_EXPECT(context->sync() == spert::Status::Ok,
                             "Conv1D Direct SplitIC batch synchronization failed");
            }
        }
    }

    void PackA(const std::vector<DLTensor *> & inputs,
               int64_t                         batch,
               int64_t                         group,
               int64_t                         m,
               int64_t                         count,
               int64_t                         mc,
               int64_t                         residue_bytes,
               uint8_t *                       output,
               void *                          pad) const {
        const auto & c        = config_;
        const auto   dilation = c.dilations[0];
        const auto   iw       = input_layout_.shape[1];
        const auto   start    = m - left_pad_;
        const auto   a_mc     = detail::Multiply(kc_, detail::Multiply(c.mb, c.kb));
        const auto * in_base  = static_cast<const uint8_t *>(detail::BufferData(inputs[0])) +
                               batch * input_layout_.strides[0] + group * icg_;
        const std::array<int64_t, 2> in_stride{ detail::Multiply(input_layout_.strides[1], dilation), 1 };
        const std::array<int64_t, 2> out_stride{ a_mc, c.mb * c.kb };
        const std::array<int64_t, 4> out_size{ mc, kc_, c.mb, c.kb };

        for (int64_t r = 0; r < dilation; ++r) {
            const auto out_r = count > r ? detail::CeilDivide(count - r, dilation) : 0;
            if (!out_r) {
                continue;
            }
            uint8_t *  dest       = output + r * residue_bytes;
            const auto row_start  = start + r;
            const auto group_left = row_start < 0 ? detail::CeilDivide(-row_start, dilation) : 0;
            const auto first_pos  = row_start + detail::Multiply(group_left, dilation);
            const auto total_rows = detail::Add(out_r, c.kernel[0] - 1);
            if (group_left >= total_rows || first_pos >= iw) {
                sk::scalar::spe_fill_n<1>(dest, residue_bytes, pad);
                continue;
            }
            const auto avail_in        = detail::CeilDivide(iw - first_pos, dilation);
            const auto group_available = std::min(avail_in, total_rows - group_left);
            auto *     input           = const_cast<uint8_t *>(in_base + first_pos * input_layout_.strides[1]);
            if (group_left) {
                slide_(input, 0, in_stride, dest, 0, out_stride, { group_available, icg_ }, out_size, { group_left, 0 },
                       pad);
            } else {
                pack_(input, 0, in_stride, dest, 0, out_stride, { group_available, icg_ }, out_size, pad);
            }
        }
    }

    const ConvKernelConfig    config_;
    const std::string         padding_algorithm_;
    detail::AlgorithmEpilogue epilogue_;
    const bool                dequant_, has_bias_;
    int64_t ic_{ 0 }, oc_{ 0 }, icg_{ 0 }, n_{ 0 }, kc_{ 0 }, b_block_{ 0 }, b_row_{ 0 }, b_group_{ 0 };
    sk::spe_direct_conv2d_function_def kernel2d_;
    sk::spe_pack_function_def          pack_;
    sk::spe_pack_slide_function_def    slide_;
    detail::DenseKChunkKernels         kchunk_;

    TensorLayout          input_layout_, output_layout_;
    detail::DenseSchedule schedule_;
    int64_t               left_pad_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateConv1dDirectDispatch(const OperatorItem &                 item,
                                                            const std::vector<SpineTensorInfo> & inputs,
                                                            const SpineTensorInfo &              output,
                                                            const NativeKernelOptions &          options) {
    detail::ValidatePackedDenseTypes(item, inputs, output);
    SPINE_EXPECT(inputs[0].dtype == core::dtype::kInt8, "Conv1D Direct requires INT8 operands");
    return std::make_unique<SpineConv1dDirectDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
