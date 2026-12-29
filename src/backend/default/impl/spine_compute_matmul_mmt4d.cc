// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "core/core.h"

namespace spacemit::operator_impl {
namespace sk = mlir::speir::spekernel;

namespace {
#ifdef __riscv_v
using sk::rvv::spe_fill_n;
#else
using sk::scalar::spe_fill_n;
#endif
using detail::Add;
using detail::Align;
using detail::CeilDivide;
using detail::Multiply;

constexpr int64_t kSplitKPartialsBudget = 4 * 1024 * 1024;

// Both matrix payloads and live DEQUANT encodings belong to forward.
// Packed tiles and epilogue arrays use the executor's workspace.
class SpineMatmulMmt4dDispatch final : public ComputeDispatch {
  public:
    SpineMatmulMmt4dDispatch(const OperatorItem &                 item,
                             const std::vector<SpineTensorInfo> & inputs,
                             const SpineTensorInfo &              output,
                             const NativeKernelOptions &          options) :
        config_(ReadConfig(item)),
        output_dtype_(output.dtype),
        trans_a_(item.GetBoolAttribute("transA")),
        trans_b_(item.GetBoolAttribute("transB")),
        quantized_(inputs.at(0).dtype == core::dtype::kInt8),
        has_bias_(item.HasInput(2)),
        flags_(item.GetIntAttribute("epilogue")),
        dequant_(quantized_ && output.dtype != core::dtype::kInt8),
        bytes_(core::DTypeBytes(inputs[0].dtype)),
        a_block_(Multiply(Multiply(config_.mb, config_.kb), bytes_)),
        b_block_(Multiply(Multiply(config_.nb, config_.kb), bytes_)),
        core_arch_id_(SpineArchInfoDef{ options.arch }.fields.core_arch_id) {
        if (quantized_) {
            SPINE_EXPECT(!config_.perm_inner && flags_ == (dequant_ ? EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT :
                                                                      EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                         "runtime INT8 MatMul requires the ordinary FP32 epilogue");
            SPINE_EXPECT(!dequant_ || (!item.HasInput(7) && !item.HasInput(8)),
                         "real-output MatMul cannot have an output quantization encoding");
            const size_t count = dequant_ ? 7 : 9;
            encoding_shapes_.reserve(count - 3);
            for (size_t i = 3; i < count; ++i) {
                encoding_shapes_.push_back(inputs[i].shape);
                const bool column = dequant_ && i >= 5 && inputs[i].shape.size() == 1 && inputs[i].shape[0] > 0;
                SPINE_EXPECT(item.HasInput(i) && (dequant_ || item.IsConstantInput(i)) && inputs[i].shape.size() <= 1 &&
                                 (column || detail::Product(inputs[i].shape) == 1),
                             "invalid runtime INT8 MatMul encoding");
            }
            if (dequant_) {
                SPINE_EXPECT(inputs[5].shape == inputs[6].shape,
                             "runtime MatMul RHS scale and zero-point shapes differ");
                per_column_scale_ = detail::Product(inputs[5].shape) > 1;
                if (per_column_scale_) {
                    SPINE_EXPECT(item.IsConstantInput(6), "runtime MatMul requires a uniform RHS zero point");
                    const auto * zeros = static_cast<const int8_t *>(detail::BufferData(&item.GetInput(6)));
                    SPINE_EXPECT(
                        std::all_of(zeros, zeros + inputs[6].shape[0], [&](int8_t z) { return z == zeros[0]; }),
                        "runtime MatMul requires a uniform RHS zero point");
                }
            }
            if (!dequant_) {
                const auto scalar = [&](size_t slot) {
                    return *static_cast<const float *>(detail::BufferData(&item.GetInput(slot)));
                };
                const auto zero = [&](size_t slot) {
                    return *static_cast<const int8_t *>(detail::BufferData(&item.GetInput(slot)));
                };
                const auto sa = scalar(3), sb = scalar(5), sy = scalar(7);
                scale_                = static_cast<float>(double(sa) * sb / sy);
                inverse_output_scale_ = 1.0f / sy;
                SPINE_EXPECT(std::isfinite(sa) && sa > 0 && std::isfinite(sb) && sb > 0 && std::isfinite(sy) &&
                                 sy > 0 && std::isfinite(scale_) && scale_ > 0 && std::isfinite(inverse_output_scale_),
                             "runtime INT8 MatMul has unrepresentable scales");
                lhs_zp_    = zero(4);
                rhs_zp_    = zero(6);
                output_zp_ = zero(8);
            }
        } else {
            SPINE_EXPECT(flags_ == (has_bias_ ? EPILOGUE_TYPE_ADD_BIAS : EPILOGUE_TYPE_NONE),
                         "runtime floating MatMul has an unsupported epilogue");
            for (size_t i = 3; i < inputs.size(); ++i) {
                SPINE_EXPECT(!item.HasInput(i), "floating MatMul has unexpected quantization operands");
            }
        }
        const auto lhs_tile = detail::PackTileLayout(inputs[0].dtype, config_.mb, config_.kb);
        pack_a_             = sk::get_spe_pack_function_v2(options.arch, lhs_tile);
        if (!trans_b_) {
            // Exchanging the tile axes lets a [K,N] source keep its row order
            // while producing the same packed RHS as the strided [N,K] view.
            const auto rhs_kn_tile =
                detail::PackTileLayout(inputs[1].dtype, config_.kb, config_.nb, !config_.perm_inner, true);
            pack_b_            = sk::get_spe_pack_function_v2(options.arch, rhs_kn_tile);
            exchange_rhs_axes_ = static_cast<bool>(pack_b_);
        }
        if (!pack_b_) {
            const auto rhs_nk_tile =
                detail::PackTileLayout(inputs[1].dtype, config_.nb, config_.kb, config_.perm_inner);
            pack_b_ = sk::get_spe_pack_function_v2(options.arch, rhs_nk_tile);
        }
        SPINE_EXPECT(pack_a_ && pack_b_, "runtime MatMul pack artifact unavailable");
        matrix_ = detail::SelectMmt4dKernel(options.arch, inputs[0].dtype, output.dtype, config_.mb, config_.nb,
                                            config_.kb, config_.perm_inner, flags_);
        SPINE_EXPECT(matrix_, "runtime MatMul MMT4D artifact unavailable");
        kchunk_ = detail::SelectMmt4dKChunkKernels(options.arch, inputs[0].dtype, output.dtype, config_.mb, config_.nb,
                                                   config_.kb, config_.perm_inner, flags_, 0);
    }

    std::string_view Name() const override { return quantized_ ? "matmul_mmt4d_int8" : "matmul_mmt4d"; }

    size_t WorkspaceBytes() const override {
        return static_cast<size_t>(Add(schedule_.partials_bytes, Multiply(worker_bytes_, schedule_.workers)));
    }

    DenseScheduleDebugInfo DebugDenseSchedule() const override {
        return { static_cast<uint8_t>(schedule_.k_mode),
                 schedule_.m_tile,
                 schedule_.n_tile,
                 schedule_.k_tile,
                 schedule_.m_threads,
                 schedule_.n_threads,
                 schedule_.split_k,
                 schedule_.fused_im2col_kslice,
                 schedule_.m_macro,
                 schedule_.n_macro };
    }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 9 && item.GetIntAttribute("mb") == config_.mb &&
                         item.GetIntAttribute("nb") == config_.nb && item.GetIntAttribute("kb") == config_.kb &&
                         item.GetBoolAttribute("perm_inner") == config_.perm_inner &&
                         item.GetBoolAttribute("transA") == trans_a_ && item.GetBoolAttribute("transB") == trans_b_ &&
                         item.GetIntAttribute("epilogue") == flags_,
                     "runtime MatMul redispatch changes kernel selection");
        for (size_t i = 0; i < encoding_shapes_.size(); ++i) {
            SPINE_EXPECT(inputs[i + 3].shape == encoding_shapes_[i],
                         "runtime MatMul redispatch changes immutable encodings");
        }
        SPINE_EXPECT(inputs[0].shape.size() >= 2 && inputs[1].shape.size() >= 2,
                     "runtime MatMul requires matrix operands of rank at least two");
        TensorBytes(inputs[0]);
        TensorBytes(inputs[1]);
        TensorBytes(output);
        lhs_layout_    = detail::Layout(inputs[0]);
        rhs_layout_    = detail::Layout(inputs[1]);
        output_layout_ = detail::Layout(output);
        const auto & a = inputs[0].shape;
        const auto & b = inputs[1].shape;
        m_             = a[a.size() - (trans_a_ ? 1 : 2)];
        k_             = a[a.size() - (trans_a_ ? 2 : 1)];
        n_             = b[b.size() - (trans_b_ ? 2 : 1)];
        SPINE_EXPECT(k_ == b[b.size() - (trans_b_ ? 1 : 2)], "runtime MatMul contraction mismatch");
        SPINE_EXPECT(!per_column_scale_ || inputs[5].shape[0] == n_, "runtime MatMul scale count must match N");
        const auto batch_rank = std::max(a.size(), b.size()) - 2;
        batch_shape_.assign(batch_rank, 1);
        lhs_batch_strides_.assign(batch_rank, 0);
        rhs_batch_strides_.assign(batch_rank, 0);
        for (size_t rev = 0; rev < batch_rank; ++rev) {
            const auto ad = rev + 2 < a.size() ? a[a.size() - 3 - rev] : 1;
            const auto bd = rev + 2 < b.size() ? b[b.size() - 3 - rev] : 1;
            SPINE_EXPECT(ad == bd || ad == 1 || bd == 1, "runtime MatMul batch dimensions are not broadcastable");
            const auto axis    = batch_rank - 1 - rev;
            batch_shape_[axis] = ad == 1 ? bd : ad;
            if (ad != 1) {
                lhs_batch_strides_[axis] = lhs_layout_.strides[a.size() - 3 - rev];
            }
            if (bd != 1) {
                rhs_batch_strides_[axis] = rhs_layout_.strides[b.size() - 3 - rev];
            }
        }
        auto expected = batch_shape_;
        expected.insert(expected.end(), { m_, n_ });
        SPINE_EXPECT(expected == output.shape, "runtime MatMul output shape mismatch");
        if (has_bias_) {
            SPINE_EXPECT(inputs[2].shape == core::SpineDims{ n_ }, "runtime MatMul bias must be FP32 [N]");
        }
        batches_ = detail::Product(batch_shape_);
        empty_   = output_layout_.count == 0;
        if (empty_) {
            schedule_         = {};
            schedule_.workers = options.workers;
            worker_bytes_     = 0;
            return;
        }
        // K=0 is a valid empty reduction and stays strictly on None (P0-6).
        const auto scheduled_k   = std::max<int64_t>(k_, 1);
        const auto metadata_size = [&](int64_t mt, int64_t nt) {
            const auto np       = Multiply(CeilDivide(nt, config_.nb), config_.nb);
            const auto mp       = Multiply(CeilDivide(mt, config_.mb), config_.mb);
            const auto elements = quantized_ ? Add(Multiply(np, 3), mp) : has_bias_ ? np : 0;
            return Align(Multiply(elements, sizeof(float)));
        };
        detail::DenseKChunkConfig k_cfg;
        k_cfg.allow_seq_k             = kchunk_.available && k_ > config_.kb;
        k_cfg.allow_split_k           = k_cfg.allow_seq_k && options.workers > 1 && batches_ == 1;
        k_cfg.allow_tiled_split_k     = k_cfg.allow_split_k;
        k_cfg.acc_tile_bytes          = kchunk_.acc_tile_bytes;
        k_cfg.split_k_partials_budget = kSplitKPartialsBudget;
        k_cfg.need_b_scratch          = true;

        schedule_ = detail::MakeDenseSchedule(m_, n_, scheduled_k, batches_, bytes_, metadata_size, false, config_,
                                              options, false, false, k_cfg);
        kp_       = Multiply(CeilDivide(scheduled_k, config_.kb), config_.kb);
        if (quantized_) {
            SPINE_EXPECT((dequant_ ? k_ : kp_) <= INT32_MAX / (4 * 128 * 128),
                         "runtime INT8 MatMul reduction may overflow INT32");
        }
        a_row_                = Multiply(kp_ / config_.kb, a_block_);
        b_row_                = Multiply(kp_ / config_.kb, b_block_);
        const auto np         = Multiply(CeilDivide(schedule_.n_tile, config_.nb), config_.nb);
        pad_offset_           = schedule_.worker_bytes;
        pad_bytes_            = Align(Multiply(std::max(kp_, np), bytes_));
        const auto    a_m_str = lhs_layout_.strides[lhs_layout_.shape.size() - (trans_a_ ? 1 : 2)];
        const auto    a_k_str = lhs_layout_.strides[lhs_layout_.shape.size() - (trans_a_ ? 2 : 1)];
        const auto    b_n_str = rhs_layout_.strides[rhs_layout_.shape.size() - (trans_b_ ? 2 : 1)];
        const auto    b_k_str = rhs_layout_.strides[rhs_layout_.shape.size() - (trans_b_ ? 1 : 2)];
        const int64_t a_as    = detail::PackAliasStageBytes(
            config_.mb, detail::IsPackRowStrideAliasing(a_m_str, a_k_str, m_, config_.mb, bytes_, core_arch_id_));
        const int64_t b_as =
            exchange_rhs_axes_ ?
                0 :
                detail::PackAliasStageBytes(config_.nb, detail::IsPackRowStrideAliasing(
                                                            b_n_str, b_k_str, n_, config_.nb, bytes_, core_arch_id_));
        alias_stage_offset_ = Align(Add(pad_offset_, Multiply(pad_bytes_, 2)));
        alias_stage_bytes_  = std::max(a_as, b_as);
        worker_bytes_       = Add(alias_stage_offset_, alias_stage_bytes_);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, schedule_.workers);
        SPINE_EXPECT(worker_num == schedule_.workers, "runtime MatMul worker count mismatch");
        if (empty_) {
            return;
        }
        if (schedule_.k_mode == detail::DenseKMode::SplitK) {
            RunSplitK(inputs, outputs, workspace, worker_id, worker_num, context);
            return;
        }

        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.m_begin == range.m_end || range.n_begin == range.n_end || range.group_begin >= batches_) {
            return;
        }
        if (schedule_.k_mode == detail::DenseKMode::SeqK) {
            RunSeqK(inputs, outputs, workspace, worker_id, context, range.group_begin, range.group_step, range.m_begin,
                    range.m_end, range.n_begin, range.n_end);
            return;
        }

        // Baseline `None` path (with PR0 8 KiB L1D aliasing protection).
        auto *     scratch = static_cast<uint8_t *>(workspace) + schedule_.partials_bytes + worker_id * worker_bytes_;
        auto *     shared  = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool use_tcm = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        auto *     packed_a =
            use_tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
        auto * packed_b =
            use_tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : scratch + schedule_.b_offset;
        auto *       metadata      = use_tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                                 scratch + schedule_.bias_offset;
        auto *       pad_a         = scratch + pad_offset_;
        auto *       pad_b         = pad_a + pad_bytes_;
        const auto   lhs_zp        = dequant_ ? *static_cast<const int8_t *>(detail::BufferData(inputs[4])) : lhs_zp_;
        const auto   rhs_zp        = dequant_ ? *static_cast<const int8_t *>(detail::BufferData(inputs[6])) : rhs_zp_;
        const float  input_scale   = dequant_ ? *static_cast<const float *>(detail::BufferData(inputs[3])) : 1.f;
        const auto * weight_scales = dequant_ ? static_cast<const float *>(detail::BufferData(inputs[5])) : nullptr;
        float        scale         = dequant_ ? input_scale * weight_scales[0] : scale_;
        const auto   encoded_k     = dequant_ ? k_ : kp_;
        const auto   pad_a_value   = dequant_ ? uint8_t{ 0 } : uint8_t(lhs_zp);
        const auto   pad_b_value   = dequant_ ? uint8_t{ 0 } : uint8_t(rhs_zp);
        spe_fill_n<1>(pad_a, pad_bytes_, const_cast<uint8_t *>(&pad_a_value));
        spe_fill_n<1>(pad_b, pad_bytes_, const_cast<uint8_t *>(&pad_b_value));
        const auto np     = CeilDivide(schedule_.n_tile, config_.nb) * config_.nb;
        auto *     cols   = quantized_ ? reinterpret_cast<int32_t *>(metadata) : nullptr;
        auto *     scales = quantized_ ? reinterpret_cast<float *>(cols + np) : nullptr;
        auto *     biases = has_bias_ ? (quantized_ ? scales + np : reinterpret_cast<float *>(metadata)) : nullptr;
        auto *     rows   = rhs_zp != 0 ? reinterpret_cast<int32_t *>(scales + 2 * np) : nullptr;
        if (quantized_ && !rows && !has_bias_) {
            biases = scales + np;
        }
        for (auto batch = range.group_begin; batch < batches_; batch += range.group_step) {
            int64_t a_base = 0, b_base = 0;
            BatchBases(batch, a_base, b_base);
            auto *     a          = static_cast<uint8_t *>(detail::BufferData(inputs[0]));
            auto *     b          = static_cast<uint8_t *>(detail::BufferData(inputs[1]));
            const auto a_m_stride = lhs_layout_.strides[lhs_layout_.shape.size() - (trans_a_ ? 1 : 2)];
            const auto a_k_stride = lhs_layout_.strides[lhs_layout_.shape.size() - (trans_a_ ? 2 : 1)];
            const auto b_n_stride = rhs_layout_.strides[rhs_layout_.shape.size() - (trans_b_ ? 2 : 1)];
            const auto b_k_stride = rhs_layout_.strides[rhs_layout_.shape.size() - (trans_b_ ? 1 : 2)];
            int64_t    previous_m = -1, previous_n = -1;
            const auto tile = [&](int64_t mi, int64_t ni) {
                const auto mt = std::min(schedule_.m_tile, range.m_end - mi);
                const auto nt = std::min(schedule_.n_tile, range.n_end - ni);
                if (!k_) {
                    WriteEmptyKTile(inputs, outputs, batch, mi, ni, mt, nt);
                    return;
                }
                if (mi != previous_m) {
                    PackAChunk(a, a_base, a_m_stride, a_k_stride, mi, mt, 0, k_, packed_a, a_row_, pad_a,
                               scratch + alias_stage_offset_);
                    if (rows) {
                        ComputeRowCorrections(a, a_base, a_m_stride, a_k_stride, mi, mt, encoded_k, lhs_zp, rhs_zp,
                                              rows);
                    }
                    previous_m = mi;
                }
                if (ni != previous_n) {
                    PackBChunk(b, b_base, b_n_stride, b_k_stride, ni, nt, 0, k_, packed_b, b_row_, pad_b,
                               scratch + alias_stage_offset_);
                    ComputeColMetadata(inputs, b, b_base, b_n_stride, b_k_stride, ni, nt, np, encoded_k, lhs_zp, rhs_zp,
                                       input_scale, weight_scales, scale, cols, scales, biases);
                    previous_n = ni;
                }
                auto ep = MakeEpilogue(cols, rows, scales, biases);
                matrix_(packed_a, 0, { a_row_, a_block_ }, packed_b, 0, { b_row_, b_block_ },
                        detail::BufferData(outputs[0]), output_layout_.Offset((batch * m_ + mi) * n_ + ni),
                        { config_.mb * output_layout_.strides[output_layout_.shape.size() - 2],
                          output_layout_.strides[output_layout_.shape.size() - 2] },
                        mt, nt, k_, 0, 0, &ep);
            };
            if (schedule_.order == detail::DenseLoopOrder::MN) {
                for (auto mi = range.m_begin; mi < range.m_end; mi += schedule_.m_tile) {
                    for (auto ni = range.n_begin; ni < range.n_end; ni += schedule_.n_tile) {
                        tile(mi, ni);
                    }
                }
            } else {
                for (auto ni = range.n_begin; ni < range.n_end; ni += schedule_.n_tile) {
                    for (auto mi = range.m_begin; mi < range.m_end; mi += schedule_.m_tile) {
                        tile(mi, ni);
                    }
                }
            }
        }
    }

  private:
    static ConvKernelConfig ReadConfig(const OperatorItem & item) {
        ConvKernelConfig config;
        config.mb         = item.GetIntAttribute("mb");
        config.nb         = item.GetIntAttribute("nb");
        config.kb         = item.GetIntAttribute("kb");
        config.perm_inner = item.GetBoolAttribute("perm_inner");
        SPINE_EXPECT(config.mb > 0 && config.nb > 0 && config.kb > 0, "runtime MatMul requires positive blocks");
        return config;
    }

    void BatchBases(int64_t batch, int64_t & ai, int64_t & bi) const {
        int64_t remaining = batch;
        ai                = 0;
        bi                = 0;
        for (size_t rev = 0; rev < batch_shape_.size(); ++rev) {
            const auto axis       = batch_shape_.size() - 1 - rev;
            const auto extent     = batch_shape_[axis];
            const auto coordinate = remaining % extent;
            remaining /= extent;
            ai += coordinate * lhs_batch_strides_[axis];
            bi += coordinate * rhs_batch_strides_[axis];
        }
    }

    void WriteEmptyKTile(const std::vector<DLTensor *> & inputs,
                         std::vector<DLTensor *> &       outputs,
                         int64_t                         batch,
                         int64_t                         mi,
                         int64_t                         ni,
                         int64_t                         mt,
                         int64_t                         nt) const {
        auto * y = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        for (int64_t i = 0; i < mt; ++i) {
            for (int64_t j = 0; j < nt; ++j) {
                const auto value = has_bias_ ? static_cast<const float *>(detail::BufferData(inputs[2]))[ni + j] : 0.0f;
                auto *     dest  = y + output_layout_.Offset((batch * m_ + mi + i) * n_ + ni + j);
                if (output_dtype_ == core::dtype::kInt8) {
                    *reinterpret_cast<int8_t *>(dest) = static_cast<int8_t>(
                        std::clamp(std::nearbyint(value * inverse_output_scale_) + output_zp_, -128.0f, 127.0f));
                } else if (output_dtype_ == core::dtype::kFloat32) {
                    *reinterpret_cast<float *>(dest) = value;
                } else {
                    *reinterpret_cast<_spe_fp16_ *>(dest) = _spe_fp16_(value);
                }
            }
        }
    }

    void PackAChunk(const uint8_t * a,
                    int64_t         a_base,
                    int64_t         a_m_stride,
                    int64_t         a_k_stride,
                    int64_t         mi,
                    int64_t         mt,
                    int64_t         k_begin,
                    int64_t         k_valid,
                    uint8_t *       dst,
                    int64_t         dst_row_stride,
                    void *          pad_a,
                    void *          alias_stage) const {
        detail::PackAliasSafe(pack_a_, a, a_base + mi * a_m_stride + k_begin * a_k_stride, a_m_stride, a_k_stride, dst,
                              0, dst_row_stride, a_block_, mt, k_valid, config_.mb, config_.kb, bytes_, pad_a,
                              core_arch_id_, alias_stage, static_cast<size_t>(alias_stage_bytes_));
    }

    void PackBChunk(const uint8_t * b,
                    int64_t         b_base,
                    int64_t         b_n_stride,
                    int64_t         b_k_stride,
                    int64_t         ni,
                    int64_t         nt,
                    int64_t         k_begin,
                    int64_t         k_valid,
                    uint8_t *       dst,
                    int64_t         dst_row_stride,
                    void *          pad_b,
                    void *          alias_stage) const {
        const int64_t src_off  = b_base + ni * b_n_stride + k_begin * b_k_stride;
        const int64_t kc_local = CeilDivide(k_valid, config_.kb);
        if (!exchange_rhs_axes_) {
            detail::PackAliasSafe(pack_b_, b, src_off, b_n_stride, b_k_stride, dst, 0, dst_row_stride, b_block_, nt,
                                  k_valid, config_.nb, config_.kb, bytes_, pad_b, core_arch_id_, alias_stage,
                                  static_cast<size_t>(alias_stage_bytes_));
        } else {
            pack_b_(const_cast<uint8_t *>(b), src_off, { b_k_stride, b_n_stride }, dst, 0, { dst_row_stride, b_block_ },
                    { k_valid, nt }, { CeilDivide(nt, config_.nb), kc_local, config_.kb, config_.nb }, pad_b);
        }
    }

    void ComputeRowCorrections(const uint8_t * a,
                               int64_t         a_base,
                               int64_t         a_m_stride,
                               int64_t         a_k_stride,
                               int64_t         mi,
                               int64_t         mt,
                               int64_t         encoded_k,
                               int32_t         lhs_zp,
                               int32_t         rhs_zp,
                               int32_t *       rows) const {
        for (int64_t i = 0; i < mt; ++i) {
            int64_t sum = (encoded_k - k_) * lhs_zp;
            for (int64_t k = 0; k < k_; ++k) {
                sum += *reinterpret_cast<const int8_t *>(a + a_base + (mi + i) * a_m_stride + k * a_k_stride);
            }
            const auto correction = -int64_t(rhs_zp) * sum + encoded_k * lhs_zp * rhs_zp;
            SPINE_EXPECT(correction >= INT32_MIN && correction <= INT32_MAX, "MatMul row correction overflow");
            rows[i] = static_cast<int32_t>(correction);
        }
    }

    void ComputeColMetadata(const std::vector<DLTensor *> & inputs,
                            const uint8_t *                 b,
                            int64_t                         b_base,
                            int64_t                         b_n_stride,
                            int64_t                         b_k_stride,
                            int64_t                         ni,
                            int64_t                         nt,
                            int64_t                         np,
                            int64_t                         encoded_k,
                            int32_t                         lhs_zp,
                            int32_t                         rhs_zp,
                            float                           input_scale,
                            const float *                   weight_scales,
                            float                           scale,
                            int32_t *                       cols,
                            float *                         scales,
                            float *                         biases) const {
        int32_t zero = 0;
        if (quantized_) {
            spe_fill_n<4>(cols, np, &zero);
            spe_fill_n<4>(scales, np, &scale);
        }
        if (biases) {
            spe_fill_n<4>(biases, np, &zero);
        }
        for (int64_t j = 0; j < nt; ++j) {
            if (quantized_) {
                if (per_column_scale_) {
                    scales[j] = input_scale * weight_scales[ni + j];
                }
                int64_t sum = (encoded_k - k_) * rhs_zp;
                for (int64_t k = 0; k < k_; ++k) {
                    sum += *reinterpret_cast<const int8_t *>(b + b_base + (ni + j) * b_n_stride + k * b_k_stride);
                }
                const auto correction = -int64_t(lhs_zp) * sum;
                SPINE_EXPECT(correction >= INT32_MIN && correction <= INT32_MAX, "MatMul column correction overflow");
                cols[j] = static_cast<int32_t>(correction);
            }
            if (has_bias_) {
                biases[j] = static_cast<const float *>(detail::BufferData(inputs[2]))[ni + j] *
                            (quantized_ ? inverse_output_scale_ : 1.0f);
            }
        }
    }

    sk::spe_epilogue_params_t<float> MakeEpilogue(int32_t * cols,
                                                  int32_t * rows,
                                                  float *   scales,
                                                  float *   biases) const {
        sk::spe_epilogue_params_t<float> ep{};
        ep.parameters.AddBias.bias                     = biases;
        ep.parameters.AddBias.bias_stride_0            = biases ? config_.nb * sizeof(float) : 0;
        ep.parameters.AddBias.bias_stride_1            = biases ? sizeof(float) : 0;
        ep.parameters.MMT4D.cols_sum                   = cols;
        ep.parameters.MMT4D.cols_sum_stride_0          = cols ? config_.nb * sizeof(int32_t) : 0;
        ep.parameters.MMT4D.cols_sum_stride_1          = cols ? sizeof(int32_t) : 0;
        ep.parameters.MMT4D.rows_sum                   = rows;
        ep.parameters.MMT4D.rows_sum_stride_0          = rows ? config_.mb * sizeof(int32_t) : 0;
        ep.parameters.MMT4D.rows_sum_stride_1          = rows ? sizeof(int32_t) : 0;
        ep.parameters.ReQuantAndDeQuant.scale          = scales;
        ep.parameters.ReQuantAndDeQuant.scale_stride_0 = scales ? config_.nb * sizeof(float) : 0;
        ep.parameters.ReQuantAndDeQuant.scale_stride_1 = scales ? sizeof(float) : 0;
        ep.parameters.ReQuantAndDeQuant.zero_point     = output_zp_;
        ep.parameters.MinMaxClip.f_min_value           = -std::numeric_limits<float>::infinity();
        ep.parameters.MinMaxClip.f_max_value           = std::numeric_limits<float>::infinity();
        ep.parameters.MinMaxClip.min_value             = -128;
        ep.parameters.MinMaxClip.max_value             = 127;
        return ep;
    }

    void RunSeqK(const std::vector<DLTensor *> & inputs,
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
        auto *     scratch = static_cast<uint8_t *>(workspace) + schedule_.partials_bytes + worker_id * worker_bytes_;
        auto *     shared  = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool use_tcm = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        auto *     packed_a =
            use_tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
        auto * packed_b =
            use_tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : scratch + schedule_.b_offset;
        auto * acc_buf  = use_tcm && schedule_.tcm.acc_offset >= 0 ? shared + schedule_.tcm.acc_offset :
                                                                     scratch + schedule_.acc_offset;
        auto * metadata = use_tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                      scratch + schedule_.bias_offset;
        auto * pad_a    = scratch + pad_offset_;
        auto * pad_b    = pad_a + pad_bytes_;

        const auto   lhs_zp        = dequant_ ? *static_cast<const int8_t *>(detail::BufferData(inputs[4])) : lhs_zp_;
        const auto   rhs_zp        = dequant_ ? *static_cast<const int8_t *>(detail::BufferData(inputs[6])) : rhs_zp_;
        const float  input_scale   = dequant_ ? *static_cast<const float *>(detail::BufferData(inputs[3])) : 1.f;
        const auto * weight_scales = dequant_ ? static_cast<const float *>(detail::BufferData(inputs[5])) : nullptr;
        const float  scale         = dequant_ ? input_scale * weight_scales[0] : scale_;
        const auto   encoded_k     = dequant_ ? k_ : kp_;
        const auto   pad_a_value   = dequant_ ? uint8_t{ 0 } : uint8_t(lhs_zp);
        const auto   pad_b_value   = dequant_ ? uint8_t{ 0 } : uint8_t(rhs_zp);
        spe_fill_n<1>(pad_a, pad_bytes_, const_cast<uint8_t *>(&pad_a_value));
        spe_fill_n<1>(pad_b, pad_bytes_, const_cast<uint8_t *>(&pad_b_value));

        const auto np     = CeilDivide(schedule_.n_tile, config_.nb) * config_.nb;
        auto *     cols   = quantized_ ? reinterpret_cast<int32_t *>(metadata) : nullptr;
        auto *     scales = quantized_ ? reinterpret_cast<float *>(cols + np) : nullptr;
        auto *     biases = has_bias_ ? (quantized_ ? scales + np : reinterpret_cast<float *>(metadata)) : nullptr;
        auto *     rows   = rhs_zp != 0 ? reinterpret_cast<int32_t *>(scales + 2 * np) : nullptr;
        if (quantized_ && !rows && !has_bias_) {
            biases = scales + np;
        }

        const int64_t tile_bytes = schedule_.acc_tile_bytes;
        const auto    a_m_stride = lhs_layout_.strides[lhs_layout_.shape.size() - (trans_a_ ? 1 : 2)];
        const auto    a_k_stride = lhs_layout_.strides[lhs_layout_.shape.size() - (trans_a_ ? 2 : 1)];
        const auto    b_n_stride = rhs_layout_.strides[rhs_layout_.shape.size() - (trans_b_ ? 2 : 1)];
        const auto    b_k_stride = rhs_layout_.strides[rhs_layout_.shape.size() - (trans_b_ ? 1 : 2)];
        const auto    out_m_str  = output_layout_.strides[output_layout_.shape.size() - 2];
        const auto *  a          = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        const auto *  b          = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));

        for (auto batch = group_begin; batch < batches_; batch += group_step) {
            int64_t a_base = 0, b_base = 0;
            BatchBases(batch, a_base, b_base);
            for (int64_t mi = m_begin; mi < m_end; mi += schedule_.m_tile) {
                const int64_t mt = std::min(schedule_.m_tile, m_end - mi);
                if (rows) {
                    ComputeRowCorrections(a, a_base, a_m_stride, a_k_stride, mi, mt, encoded_k, lhs_zp, rhs_zp, rows);
                }
                for (int64_t ni = n_begin; ni < n_end; ni += schedule_.n_tile) {
                    const int64_t                nt         = std::min(schedule_.n_tile, n_end - ni);
                    const int64_t                n_panels   = CeilDivide(nt, config_.nb);
                    const std::array<int64_t, 2> acc_stride = { n_panels * tile_bytes, tile_bytes };
                    ComputeColMetadata(inputs, b, b_base, b_n_stride, b_k_stride, ni, nt, np, encoded_k, lhs_zp, rhs_zp,
                                       input_scale, weight_scales, scale, cols, scales, biases);
                    for (int64_t k_begin = 0; k_begin < k_; k_begin += schedule_.k_tile) {
                        const int64_t k_valid     = std::min(schedule_.k_tile, k_ - k_begin);
                        const int64_t kc_local    = CeilDivide(k_valid, config_.kb);
                        const int64_t a_row_local = kc_local * a_block_;
                        const int64_t b_row_local = kc_local * b_block_;
                        PackAChunk(a, a_base, a_m_stride, a_k_stride, mi, mt, k_begin, k_valid, packed_a, a_row_local,
                                   pad_a, scratch + alias_stage_offset_);
                        PackBChunk(b, b_base, b_n_stride, b_k_stride, ni, nt, k_begin, k_valid, packed_b, b_row_local,
                                   pad_b, scratch + alias_stage_offset_);
                        kchunk_.mmt4d_acc(packed_a, { a_row_local, a_block_ }, packed_b, { b_row_local, b_block_ },
                                          acc_buf, acc_stride, mt, nt, kc_local, k_begin == 0);
                    }
                    auto   ep      = MakeEpilogue(cols, rows, scales, biases);
                    auto * out_ptr = static_cast<uint8_t *>(detail::BufferData(outputs[0])) +
                                     output_layout_.Offset((batch * m_ + mi) * n_ + ni);
                    kchunk_.finalize(acc_buf, acc_stride, 0, 1, nullptr, { 0, 0 }, out_ptr,
                                     { config_.mb * out_m_str, out_m_str }, mt, nt, 0, 0, &ep);
                }
            }
        }
    }

    void RunSplitK(const std::vector<DLTensor *> & inputs,
                   std::vector<DLTensor *> &       outputs,
                   void *                          workspace,
                   int64_t                         worker_id,
                   int64_t                         worker_num,
                   spert::Context *                context) const {
        // P0-7 context-free fallback: deterministic barrier-free SeqK across workers.
        if (context == nullptr) {
            const int64_t m_blocks = CeilDivide(m_, config_.mb);
            const int64_t n_blocks = CeilDivide(n_, config_.nb);
            int64_t       m_begin = 0, m_end = m_, n_begin = 0, n_end = n_;
            if (m_blocks >= n_blocks) {
                m_begin = std::min(detail::PartitionStart(m_blocks, worker_id, worker_num) * config_.mb, m_);
                m_end   = std::min(detail::PartitionStart(m_blocks, worker_id + 1, worker_num) * config_.mb, m_);
            } else {
                n_begin = std::min(detail::PartitionStart(n_blocks, worker_id, worker_num) * config_.nb, n_);
                n_end   = std::min(detail::PartitionStart(n_blocks, worker_id + 1, worker_num) * config_.nb, n_);
            }
            if (m_begin < m_end && n_begin < n_end) {
                RunSeqK(inputs, outputs, workspace, worker_id, nullptr, 0, 1, m_begin, m_end, n_begin, n_end);
            }
            return;
        }

        auto * partials_base = static_cast<uint8_t *>(workspace);
        auto * scratch       = partials_base + schedule_.partials_bytes + worker_id * worker_bytes_;
        auto * pad_a         = scratch + pad_offset_;
        auto * pad_b         = pad_a + pad_bytes_;

        const auto   lhs_zp        = dequant_ ? *static_cast<const int8_t *>(detail::BufferData(inputs[4])) : lhs_zp_;
        const auto   rhs_zp        = dequant_ ? *static_cast<const int8_t *>(detail::BufferData(inputs[6])) : rhs_zp_;
        const float  input_scale   = dequant_ ? *static_cast<const float *>(detail::BufferData(inputs[3])) : 1.f;
        const auto * weight_scales = dequant_ ? static_cast<const float *>(detail::BufferData(inputs[5])) : nullptr;
        const float  scale         = dequant_ ? input_scale * weight_scales[0] : scale_;
        const auto   encoded_k     = dequant_ ? k_ : kp_;
        const auto   pad_a_value   = dequant_ ? uint8_t{ 0 } : uint8_t(lhs_zp);
        const auto   pad_b_value   = dequant_ ? uint8_t{ 0 } : uint8_t(rhs_zp);
        spe_fill_n<1>(pad_a, pad_bytes_, const_cast<uint8_t *>(&pad_a_value));
        spe_fill_n<1>(pad_b, pad_bytes_, const_cast<uint8_t *>(&pad_b_value));

        const int64_t tile_bytes = schedule_.acc_tile_bytes;
        const auto    a_m_stride = lhs_layout_.strides[lhs_layout_.shape.size() - (trans_a_ ? 1 : 2)];
        const auto    a_k_stride = lhs_layout_.strides[lhs_layout_.shape.size() - (trans_a_ ? 2 : 1)];
        const auto    b_n_stride = rhs_layout_.strides[rhs_layout_.shape.size() - (trans_b_ ? 2 : 1)];
        const auto    b_k_stride = rhs_layout_.strides[rhs_layout_.shape.size() - (trans_b_ ? 1 : 2)];
        const auto    out_m_str  = output_layout_.strides[output_layout_.shape.size() - 2];
        const auto *  a          = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        const auto *  b          = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));

        const int64_t m_step    = schedule_.m_macro > 0 ? schedule_.m_macro : m_;
        const int64_t n_step    = schedule_.n_macro > 0 ? schedule_.n_macro : n_;
        int64_t       macro_idx = 0;
        for (int64_t m0 = 0; m0 < m_; m0 += m_step) {
            const int64_t m1       = std::min(m0 + m_step, m_);
            const int64_t macro_mc = CeilDivide(m1 - m0, config_.mb);
            for (int64_t n0 = 0; n0 < n_; n0 += n_step, ++macro_idx) {
                const int64_t n1           = std::min(n0 + n_step, n_);
                const int64_t macro_nc     = CeilDivide(n1 - n0, config_.nb);
                auto *        cur_partials = partials_base + (macro_idx & 1) * schedule_.partials_buf_stride;
                const std::array<int64_t, 2> macro_acc_stride = { macro_nc * tile_bytes, tile_bytes };

                // Re-acquire thread-local shared_buffer() at Phase 1 entry (safe across prior sync()).
                auto *     shared   = static_cast<uint8_t *>(context->shared_buffer().data);
                const bool use_tcm  = detail::CanUseDenseTcm(schedule_.tcm, shared, context->shared_buffer().size);
                auto *     packed_a = use_tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset :
                                                                               scratch + schedule_.a_offset;
                auto *     packed_b = use_tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset :
                                                                               scratch + schedule_.b_offset;
                auto * acc_tcm = use_tcm && schedule_.tcm.acc_offset >= 0 ? shared + schedule_.tcm.acc_offset : nullptr;

                // Phase 1: Parallel K-split accumulation into cur_partials[k_tid].
                const auto range = detail::GetDenseMacroWorkerRange(schedule_, worker_id, m0, m1, n0, n1);
                if (range.group_begin < batches_ && range.m_begin < range.m_end && range.n_begin < range.n_end &&
                    range.k_begin < range.k_end) {
                    const bool multi_k_chunk = (range.k_end - range.k_begin) > schedule_.k_tile;
                    const bool stage_in_tcm  = multi_k_chunk && acc_tcm != nullptr;
                    for (int64_t mi = range.m_begin; mi < range.m_end; mi += schedule_.m_tile) {
                        const int64_t mt       = std::min(schedule_.m_tile, range.m_end - mi);
                        const int64_t m_panels = CeilDivide(mt, config_.mb);
                        for (int64_t ni = range.n_begin; ni < range.n_end; ni += schedule_.n_tile) {
                            const int64_t                nt            = std::min(schedule_.n_tile, range.n_end - ni);
                            const int64_t                n_panels      = CeilDivide(nt, config_.nb);
                            const std::array<int64_t, 2> local_acc_str = { n_panels * tile_bytes, tile_bytes };
                            const int64_t                partial_off   = range.k_tid * schedule_.partials_split_stride +
                                                        ((mi - m0) / config_.mb) * macro_acc_stride[0] +
                                                        ((ni - n0) / config_.nb) * tile_bytes;

                            for (int64_t k_begin = range.k_begin; k_begin < range.k_end; k_begin += schedule_.k_tile) {
                                const int64_t k_valid     = std::min(schedule_.k_tile, range.k_end - k_begin);
                                const int64_t kc_local    = CeilDivide(k_valid, config_.kb);
                                const int64_t a_row_local = kc_local * a_block_;
                                const int64_t b_row_local = kc_local * b_block_;
                                PackAChunk(a, 0, a_m_stride, a_k_stride, mi, mt, k_begin, k_valid, packed_a,
                                           a_row_local, pad_a, scratch + alias_stage_offset_);
                                PackBChunk(b, 0, b_n_stride, b_k_stride, ni, nt, k_begin, k_valid, packed_b,
                                           b_row_local, pad_b, scratch + alias_stage_offset_);
                                if (stage_in_tcm) {
                                    kchunk_.mmt4d_acc(packed_a, { a_row_local, a_block_ }, packed_b,
                                                      { b_row_local, b_block_ }, acc_tcm, local_acc_str, mt, nt,
                                                      kc_local, k_begin == range.k_begin);
                                } else {
                                    kchunk_.mmt4d_acc(packed_a, { a_row_local, a_block_ }, packed_b,
                                                      { b_row_local, b_block_ }, cur_partials + partial_off,
                                                      macro_acc_stride, mt, nt, kc_local, k_begin == range.k_begin);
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

                // P0-7: ALL worker_num threads unconditionally enter the barrier before Phase 2.
                SPINE_EXPECT(context->sync() == spert::Status::Ok, "runtime MatMul SplitK synchronization failed");

                // Phase 2: Parallel reduction + single-shot epilogue finalization for this macro-block.
                const int64_t macro_tiles = Multiply(macro_mc, macro_nc);
                const int64_t t_begin     = detail::PartitionStart(macro_tiles, worker_id, worker_num);
                const int64_t t_end       = detail::PartitionStart(macro_tiles, worker_id + 1, worker_num);
                if (t_begin < t_end) {
                    auto *     p2_shared = static_cast<uint8_t *>(context->shared_buffer().data);
                    const bool p2_use_tcm =
                        detail::CanUseDenseTcm(schedule_.tcm, p2_shared, context->shared_buffer().size);
                    auto *        metadata = p2_use_tcm && schedule_.tcm.bias_offset >= 0 ?
                                                 p2_shared + schedule_.tcm.bias_offset :
                                                 scratch + schedule_.bias_offset;
                    const int64_t np       = config_.nb;
                    auto *        cols     = quantized_ ? reinterpret_cast<int32_t *>(metadata) : nullptr;
                    auto *        scales   = quantized_ ? reinterpret_cast<float *>(cols + np) : nullptr;
                    auto *        biases =
                        has_bias_ ? (quantized_ ? scales + np : reinterpret_cast<float *>(metadata)) : nullptr;
                    auto * rows = rhs_zp != 0 ? reinterpret_cast<int32_t *>(scales + 2 * np) : nullptr;
                    if (quantized_ && !rows && !has_bias_) {
                        biases = scales + np;
                    }
                    int64_t prev_lmc = -1;
                    for (int64_t t = t_begin; t < t_end; ++t) {
                        const int64_t lmc = t / macro_nc;
                        const int64_t lnc = t % macro_nc;
                        const int64_t mi  = m0 + lmc * config_.mb;
                        const int64_t ni  = n0 + lnc * config_.nb;
                        const int64_t mt  = std::min(config_.mb, m1 - mi);
                        const int64_t nt  = std::min(config_.nb, n1 - ni);
                        if (rows && lmc != prev_lmc) {
                            ComputeRowCorrections(a, 0, a_m_stride, a_k_stride, mi, mt, encoded_k, lhs_zp, rhs_zp,
                                                  rows);
                            prev_lmc = lmc;
                        }
                        ComputeColMetadata(inputs, b, 0, b_n_stride, b_k_stride, ni, nt, np, encoded_k, lhs_zp, rhs_zp,
                                           input_scale, weight_scales, scale, cols, scales, biases);
                        auto   ep      = MakeEpilogue(cols, rows, scales, biases);
                        auto * out_ptr = static_cast<uint8_t *>(detail::BufferData(outputs[0])) +
                                         output_layout_.Offset(mi * n_ + ni);
                        kchunk_.finalize(cur_partials + lmc * macro_acc_stride[0] + lnc * tile_bytes, macro_acc_stride,
                                         schedule_.partials_split_stride, schedule_.split_k, nullptr, { 0, 0 }, out_ptr,
                                         { config_.mb * out_m_str, out_m_str }, mt, nt, 0, 0, &ep);
                    }
                }
            }
        }
    }

    const ConvKernelConfig       config_;
    const DLDataType             output_dtype_;
    const bool                   trans_a_, trans_b_, quantized_, has_bias_;
    const int64_t                flags_;
    const bool                   dequant_;
    const int64_t                bytes_, a_block_, b_block_;
    const SpineCoreArchID        core_arch_id_;
    bool                         per_column_scale_{ false }, exchange_rhs_axes_{ false };
    std::vector<core::SpineDims> encoding_shapes_;
    int32_t                      lhs_zp_{ 0 }, rhs_zp_{ 0 }, output_zp_{ 0 };
    float                        scale_{ 1 }, inverse_output_scale_{ 1 };
    sk::spe_pack_function_def    pack_a_, pack_b_;
    sk::spe_mmt4d_function_def   matrix_;
    detail::DenseKChunkKernels   kchunk_;

    TensorLayout          lhs_layout_, rhs_layout_, output_layout_;
    bool                  empty_{ false };
    int64_t               m_{ 0 }, n_{ 0 }, k_{ 0 }, batches_{ 0 }, kp_{ 0 };
    int64_t               a_row_{ 0 }, b_row_{ 0 };
    int64_t               pad_offset_{ 0 }, pad_bytes_{ 0 }, worker_bytes_{ 0 };
    int64_t               alias_stage_offset_{ 0 }, alias_stage_bytes_{ 0 };
    core::SpineDims       batch_shape_, lhs_batch_strides_, rhs_batch_strides_;
    detail::DenseSchedule schedule_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateMatmulMmt4dDispatch(const OperatorItem &                 item,
                                                           const std::vector<SpineTensorInfo> & inputs,
                                                           const SpineTensorInfo &              output,
                                                           const NativeKernelOptions &          options) {
    SPINE_EXPECT(inputs.size() == 9 && item.HasInput(0) && item.HasInput(1),
                 "runtime MatMul requires its nine-slot operand schema");
    SPINE_EXPECT(inputs[1].dtype == inputs[0].dtype, "runtime MatMul input types must match");
    SPINE_EXPECT(!item.HasInput(2) || inputs[2].dtype == core::dtype::kFloat32, "runtime MatMul bias must be FP32");
    const bool floating = output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16;
    if (inputs[0].dtype == core::dtype::kInt8) {
        SPINE_EXPECT(floating || output.dtype == core::dtype::kInt8, "unsupported INT8 MatMul result type");
        const size_t count = floating ? 7 : 9;
        for (size_t i = 3; i < count; i += 2) {
            SPINE_EXPECT(inputs[i].dtype == core::dtype::kFloat32 && inputs[i + 1].dtype == core::dtype::kInt8,
                         "runtime INT8 MatMul requires FP32/I8 encodings");
        }
    } else {
        SPINE_EXPECT(floating && inputs[0].dtype == output.dtype, "floating MatMul input and output types must match");
    }
    return std::make_unique<SpineMatmulMmt4dDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
