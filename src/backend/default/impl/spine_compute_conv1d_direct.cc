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
// paths call the unified 1xKW spe_direct_conv2d_quantize_channel interface and
// pack per-dilation residues with spe_pack_v2 / spe_pack_slide_v2.
class SpineConv1dDirectDispatch final : public ComputeDispatch {
  public:
    SpineConv1dDirectDispatch(const OperatorItem &                 item,
                              const std::vector<SpineTensorInfo> & inputs,
                              const SpineTensorInfo &              output,
                              const NativeKernelOptions &          options) :
        config_(detail::AlgorithmConvConfig(item)),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")),
        dequant_(output.dtype == core::dtype::kFloat32),
        has_bias_(item.HasInput(2)) {
        SPINE_EXPECT(inputs.size() == 9 && inputs[0].shape.size() == 3 && output.shape.size() == 3,
                     "Conv1D Direct requires rank-three activations and nine operand slots");
        const auto & c = config_;
        SPINE_EXPECT(c.kernel.size() == 1 && !c.perm_inner && c.strides[0] == 1 && inputs[0].shape.back() > 0 &&
                         output.shape.back() > 0 && inputs[0].shape.back() % c.groups == 0 &&
                         output.shape.back() % c.groups == 0,
                     "Conv1D Direct geometry/dtype is unsupported");
        const SpineArchInfoDef arch{ options.arch };
        const bool             narrow = (arch.fields.core_arch_id == SpineCoreArchID::CoreArchA60 ||
                             arch.fields.core_arch_id == SpineCoreArchID::CoreArchX100) &&
                            options.vector_bits == 256;
        const bool wide  = arch.fields.core_arch_id == SpineCoreArchID::CoreArchA100 && options.vector_bits == 1024;
        const auto flags = item.GetIntAttribute("epilogue");
        const auto kw = c.kernel[0], dilation = c.dilations[0];
        const bool requant_epilogue =
            output.dtype == core::dtype::kInt8 && flags == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
        const bool dequant_epilogue = dequant_ && flags == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
        SPINE_EXPECT((narrow && requant_epilogue && (kw == 3 || kw == 5 || kw == 7 || kw == 11) && dilation == 1 &&
                      c.mb == 8 && c.nb == 16 && c.kb == 8) ||
                         (wide && (dequant_epilogue || requant_epilogue) && kw >= 2 && dilation >= 1 &&
                          dilation <= 16 && c.mb == 16 && c.nb == 32 && c.kb == 16),
                     "Conv1D Direct tuple is outside the kernel contract");
        ic_  = inputs[0].shape.back();
        oc_  = output.shape.back();
        icg_ = ic_ / c.groups;
        n_   = oc_ / c.groups;
        kc_  = detail::CeilDivide(icg_, c.kb);
        const SpineDims packed{ c.groups, detail::CeilDivide(n_, c.nb), kc_, kw, c.nb, c.kb };
        SPINE_EXPECT(inputs[1].shape == packed, "Conv1D Direct packed weight must be [G,NC,KC,KW,NB,KB]");
        SPINE_EXPECT(
            item.HasInput(5) && detail::ValidDenseConvPad(inputs[0], inputs[5], flags, detail::Multiply(kc_, c.kb)),
            "Conv1D Direct requires an aligned-channel padding row or an INT8 DEQUANT scalar");
        SPINE_EXPECT(item.HasInput(6) && item.HasInput(7), "Conv1D Direct requires prepared scale and correction");
        const std::array<int, 3> block{ int(c.mb), int(c.nb), int(c.kb) };
        kernel2d_ = sk::get_spe_direct_conv2d_quantize_channel_function(
            options.arch, typeid(int8_t), typeid(int8_t), dequant_ ? typeid(float) : typeid(int8_t), block, 1,
            { 1, int(kw) }, { 1, 1 }, { 1, 1 }, flags);
        SPINE_EXPECT(kernel2d_, "Conv1D Direct kernel unavailable");
        const auto layout = detail::PackTileLayout(inputs[0].dtype, c.mb, c.kb);
        pack_             = sk::get_spe_pack_function_v2(options.arch, layout);
        slide_            = sk::get_spe_pack_slide_function_v2(options.arch, layout);
        SPINE_EXPECT(pack_ && slide_, "Conv1D Direct packing artifact unavailable");
        b_block_ = detail::Multiply(c.nb, c.kb);
        b_row_   = detail::Multiply(detail::Multiply(kc_, kw), b_block_);
        b_group_ = detail::Multiply(detail::CeilDivide(n_, c.nb), b_row_);
        epilogue_.Initialize(item, inputs, oc_, c.groups, c.nb, dequant_);
    }

    std::string_view Name() const override { return "conv1d_direct_int8"; }

    size_t WorkspaceBytes() const override { return size_t(schedule_.workspace_bytes); }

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
        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.group_begin >= config_.groups || range.m_begin == range.m_end || range.n_begin == range.n_end) {
            return;
        }
        SPINE_EXPECT(detail::BufferData(inputs[0]) && detail::BufferData(inputs[1]) && detail::BufferData(inputs[5]) &&
                         detail::BufferData(inputs[6]) && detail::BufferData(inputs[7]) && workspace &&
                         detail::BufferData(outputs[0]) && (!has_bias_ || detail::BufferData(inputs[2])),
                     "Conv1D Direct runtime storage is missing");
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
        const auto & c = config_;
        auto &       p = schedule_;
        p              = {};
        p.m            = output_layout_.shape[0] ? output_layout_.shape[1] : 0;
        p.n            = n_;
        p.k            = icg_;
        p.groups       = c.groups;
        p.workers      = options.workers;
        p.mb           = c.mb;
        p.nb           = c.nb;
        p.kb           = c.kb;
        p.group_teams  = std::min(c.groups, p.workers);
        p.team_workers = p.workers / p.group_teams;
        p.m_tile       = c.mb;
        p.n_tile       = c.nb;
        if (!p.m) {
            return;
        }
        const auto a_size = [&](int64_t mt, int64_t) {
            return detail::Align(detail::Multiply(detail::Multiply(PackedPanels(mt), c.dilations[0]),
                                                  detail::Multiply(kc_, detail::Multiply(c.mb, c.kb))));
        };
        const auto b_size = [&](int64_t nt, int64_t) {
            return detail::Align(detail::Multiply(detail::CeilDivide(nt, c.nb), b_row_));
        };
        const int64_t                capacity = options.shared_mem_bytes;
        const auto                   metadata = detail::Align(epilogue_.MetadataBytes());
        const SpineArchInfoDef       arch{ options.arch };
        detail::DenseAnalysisOptions analysis_options;
        analysis_options.element_bytes = 1;
        analysis_options.ops_per_mnk   = 2.0 * static_cast<double>(c.kernel[0]);
        analysis_options.allow_a_cache = false;
        detail::MatMulTileAnalysis analysis(
            p.m, p.n, detail::Multiply(kc_, c.kb), p.team_workers, a_size, b_size, capacity, arch.fields.core_arch_id,
            [=](int64_t, int64_t) { return metadata; }, {}, analysis_options);
        detail::MatMulTileConfig tile{ c.mb, c.nb, c.kb, 1, 1 };
        analysis.BestTileConfig(tile);
        p.m_tile       = tile.m_tile;
        p.n_tile       = tile.n_tile;
        p.m_threads    = tile.m_thread;
        p.n_threads    = tile.n_thread;
        p.a_bytes      = a_size(p.m_tile, 0);
        p.b_bytes      = b_size(p.n_tile, 0);
        p.bias_bytes   = metadata;
        p.tcm          = detail::PlaceDenseStorage(p.a_bytes, p.b_bytes, metadata, capacity, arch.fields.core_arch_id);
        p.order        = tile.prefer_nm && detail::CeilDivide(n_, detail::Multiply(p.n_tile, p.n_threads)) > 1 ?
                             detail::DenseLoopOrder::NM :
                             detail::DenseLoopOrder::MN;
        p.bias_offset  = p.a_bytes;
        p.worker_bytes = detail::Align(detail::Add(p.a_bytes, metadata));
        p.workspace_bytes = detail::Multiply(p.worker_bytes, p.workers);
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
