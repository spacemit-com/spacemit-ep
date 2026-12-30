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
using detail::Add;
using detail::Align;
using detail::CeilDivide;
using detail::Multiply;

constexpr int64_t kMinSharedPackedABytes = 16 * 1024;
constexpr int64_t kSplitKPartialsBudget  = 4 * 1024 * 1024;

class SpineMatmulMmt4dConstantDispatch final : public ComputeDispatch {
  public:
    SpineMatmulMmt4dConstantDispatch(const OperatorItem &                 item,
                                     const std::vector<SpineTensorInfo> & inputs,
                                     const SpineTensorInfo &              output,
                                     const NativeKernelOptions &          options) :
        config_(detail::AlgorithmConvConfig(item)),
        trans_a_(item.GetBoolAttribute("transA")),
        packed_(config_,
                inputs,
                output,
                trans_a_ ? detail::PackedMatrixLayout::Source::TransposedMatmul :
                           detail::PackedMatrixLayout::Source::Matmul),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")),
        quantized_(inputs[0].dtype == core::dtype::kInt8),
        core_arch_id_(SpineArchInfoDef{ options.arch }.fields.core_arch_id) {
        if (quantized_ && config_.perm_inner) {
            SPINE_THROW_INVALID_ARGUMENT("native dense algorithm dtype/packing mismatch");
        }
        const bool dequant = quantized_ && detail::IsDenseDequant(item.GetIntAttribute("epilogue"));
        epilogue_.Initialize(item, inputs, output.shape.back(), config_.groups, config_.nb, dequant);
        if (TensorBytes(inputs[5]) < size_t(Multiply(Multiply(packed_.kc, config_.kb), packed_.bytes))) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense requires an explicit aligned-K padding row");
        }
        if (epilogue_.residual_add) {
            matrix_add_kernel_ =
                detail::SelectMmt4dAddKernel(options.arch, inputs[0].dtype, output.dtype, config_.mb, config_.nb,
                                             config_.kb, config_.perm_inner, epilogue_.flags);
        } else {
            matrix_kernel_ = detail::SelectMmt4dKernel(options.arch, inputs[0].dtype, output.dtype, config_.mb,
                                                       config_.nb, config_.kb, config_.perm_inner, epilogue_.flags);
        }
        pack_ =
            sk::get_spe_pack_function_v2(options.arch, detail::PackTileLayout(inputs[0].dtype, config_.mb, config_.kb));
        if ((epilogue_.residual_add ? !matrix_add_kernel_ : !matrix_kernel_) || !pack_) {
            SPINE_THROW_INVALID_ARGUMENT("native constant MatMul MMT4D artifact unavailable");
        }
        kchunk_ = detail::SelectMmt4dKChunkKernels(options.arch, inputs[0].dtype, output.dtype, config_.mb, config_.nb,
                                                   config_.kb, config_.perm_inner, epilogue_.flags, 0,
                                                   epilogue_.residual_add);
    }

    std::string_view Name() const override {
        return epilogue_.residual_add ?
                   (quantized_ ? "matmul_mmt4d_constant_int8_with_binary" : "matmul_mmt4d_constant_with_binary") :
                   (quantized_ ? "matmul_mmt4d_constant_int8" : "matmul_mmt4d_constant");
    }

    size_t WorkspaceBytes() const override {
        const int64_t shared_prefix = Add(schedule_.shared_a_bytes, schedule_.partials_bytes);
        return static_cast<size_t>(Add(shared_prefix, Multiply(worker_bytes_, schedule_.workers)));
    }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        const auto next_config = detail::AlgorithmConfigForShape(item, inputs.at(0));
        const auto rank        = inputs[0].shape.size();
        SPINE_EXPECT(rank >= 2, "constant MatMul requires a matrix activation");
        const auto k_axis = rank - (trans_a_ ? 2 : 1);
        const auto m_axis = rank - (trans_a_ ? 1 : 2);
        if (padding_algorithm_ != item.GetStringAttribute("padding_algorithm", "EXPLICIT") ||
            !detail::SameAlgorithmConfig(config_, next_config, detail::AlgorithmRuntimePadding(item)) ||
            item.GetIntAttribute("epilogue") != epilogue_.flags || inputs[0].shape.size() != packed_.rank ||
            output.shape.size() != packed_.rank || trans_a_ != item.GetBoolAttribute("transA") ||
            inputs[0].shape[k_axis] != packed_.ic || output.shape.back() != packed_.oc) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense redispatch changes immutable selection");
        }
        epilogue_.CheckPreparedOperands(inputs, output);
        epilogue_.CheckRuntimeDequantLayouts(item, inputs);

        TensorBytes(inputs[0]);
        TensorBytes(output);
        if (epilogue_.residual_add) {
            TensorBytes(inputs[9]);
        }
        if (inputs[0].shape[m_axis] != output.shape[rank - 2] ||
            !std::equal(inputs[0].shape.begin(), inputs[0].shape.end() - 2, output.shape.begin())) {
            SPINE_THROW_INVALID_ARGUMENT("constant MatMul requires matching batch/row dimensions");
        }
        const auto m   = detail::Product({ output.shape.begin(), output.shape.end() - 1 });
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        if (epilogue_.residual_add) {
            residual_layout_ = detail::Layout(inputs[9]);
        }
        const bool    residual_compact  = !epilogue_.residual_add || residual_layout_.Compact();
        const int64_t total_packed_a    = m > 0 ? Align(Multiply(CeilDivide(m, config_.mb), packed_.a_row)) : 0;
        const bool    can_coop_shared_a = options.workers > 1 && m > 0 && input_layout_.Compact() &&
                                       output_layout_.Compact() && residual_compact && !trans_a_ &&
                                       total_packed_a >= kMinSharedPackedABytes;
        // FP32 retains the existing full-M None sharing threshold.
        const bool allow_shared_a =
            can_coop_shared_a && (packed_.bytes < 4 || total_packed_a <= detail::kDensePackedACacheBudget);
        const bool allow_a_cache =
            input_layout_.Compact() && output_layout_.Compact() && residual_compact && !(trans_a_ && rank > 2);
        const bool uniform_m_tiles = output_layout_.Compact() && residual_compact &&
                                     (!trans_a_ || rank == 2 || (output.shape[rank - 2] % config_.mb) == 0);

        detail::DenseKChunkConfig k_cfg;
        k_cfg.allow_seq_k         = kchunk_.available && m > 0 && packed_.k > config_.kb;
        k_cfg.allow_split_k       = k_cfg.allow_seq_k && options.workers > 1 && config_.groups == 1 && uniform_m_tiles;
        k_cfg.allow_tiled_split_k = k_cfg.allow_split_k;
        k_cfg.allow_shared_packed_a = k_cfg.allow_seq_k && can_coop_shared_a;
        k_cfg.allow_tiled_shared_a  = can_coop_shared_a;
        k_cfg.allow_a_tile_cache    = k_cfg.allow_seq_k && input_layout_.Compact();
        k_cfg.shared_a_budget       = detail::kDenseSharedABudget;
        const bool alias_direct =
            !trans_a_ && detail::IsPackRowStrideAliasing(input_layout_.RowStride(), packed_.bytes, m, config_.mb,
                                                         packed_.bytes, core_arch_id_);
        k_cfg.pack_row_aliasing       = alias_direct;
        k_cfg.acc_tile_bytes          = kchunk_.acc_tile_bytes;
        k_cfg.split_k_partials_budget = kSplitKPartialsBudget;

        schedule_ = detail::MakeDenseSchedule(
            m, packed_.n, packed_.k, config_.groups, packed_.bytes,
            [&](int64_t, int64_t) { return epilogue_.MetadataBytes(); }, false, config_, options, allow_shared_a,
            allow_a_cache, k_cfg);
        if (schedule_.k_mode == detail::DenseKMode::None && !allow_a_cache &&
            schedule_.a_reuse == detail::DenseAReuseMode::WorkerTile) {
            schedule_.a_cache_bytes = 0;
            schedule_.a_reuse       = detail::DenseAReuseMode::None;
        }
        const int64_t stage_k =
            schedule_.k_mode == detail::DenseKMode::None ? packed_.k : std::min(packed_.k, schedule_.k_tile);
        stage_offset_           = schedule_.worker_bytes;
        stage_bytes_            = trans_a_ || input_layout_.Compact() ?
                                      0 :
                                      Align(Multiply(Multiply(schedule_.m_tile, stage_k), packed_.bytes));
        const bool alias_staged = stage_bytes_ > 0 && detail::IsPackRowStrideAliasing(
                                                          Multiply(stage_k, packed_.bytes), packed_.bytes,
                                                          schedule_.m_tile, config_.mb, packed_.bytes, core_arch_id_);
        alias_stage_offset_ = Add(stage_offset_, stage_bytes_);
        alias_stage_bytes_  = detail::PackAliasStageBytes(config_.mb, alias_direct || alias_staged);
        worker_bytes_       = Add(alias_stage_offset_, alias_stage_bytes_);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, schedule_.workers);
        if (worker_num != schedule_.workers) {
            SPINE_THROW_INVALID_ARGUMENT("algorithm worker count mismatch");
        }
        if (schedule_.m == 0) {
            return;
        }

        // Every participant validates the same bindings before entering any barrier.
        if ((input_layout_.count && !detail::BufferData(inputs[0])) || !detail::BufferData(inputs[1]) ||
            !detail::BufferData(outputs[0]) || !workspace || !detail::BufferData(inputs[5]) ||
            (epilogue_.residual_add && !detail::BufferData(inputs[9]))) {
            SPINE_THROW_INVALID_ARGUMENT("missing prepared dense algorithm buffers");
        }
        for (const auto * input : inputs) {
            if (!input || detail::BufferData(input)) {
                continue;
            }
            bool empty = false;
            for (int axis = 0; axis < input->ndim; ++axis) {
                empty = empty || input->shape[axis] == 0;
            }
            SPINE_EXPECT(empty, "missing prepared dense operand data");
        }
        // Validate epilogue operands in O(1) before any worker enters a cooperative phase.
        epilogue_.Validate(inputs);
        if (schedule_.k_mode == detail::DenseKMode::SplitK) {
            RunSplitK(inputs, outputs, workspace, worker_id, worker_num, context);
            return;
        }
        auto run_range = [&](const detail::DenseWorkerRange & range, bool has_shared_a, int64_t m0) {
            if (range.m_begin >= range.m_end || range.n_begin >= range.n_end || range.group_begin >= 1) {
                return;
            }
            if (schedule_.k_mode == detail::DenseKMode::SeqK) {
                RunSeqK(inputs, outputs, workspace, worker_id, context, range.m_begin, range.m_end, range.n_begin,
                        range.n_end, has_shared_a, m0);
            } else {
                RunNoneRange(inputs, outputs, workspace, worker_id, context, range, has_shared_a, m0);
            }
        };
        const bool cooperative_shared_a = (schedule_.a_reuse == detail::DenseAReuseMode::SharedFull ||
                                           schedule_.a_reuse == detail::DenseAReuseMode::SharedSlab) &&
                                          context != nullptr;
        if (cooperative_shared_a) {
            const int64_t m_step =
                schedule_.a_reuse == detail::DenseAReuseMode::SharedSlab ? schedule_.shared_a_m_macro : schedule_.m;
            for (int64_t m0 = 0; m0 < schedule_.m; m0 += m_step) {
                const int64_t m1 = std::min(m0 + m_step, schedule_.m);
                const int64_t mc = CeilDivide(m1 - m0, config_.mb);
                PackSharedAPanels(inputs, workspace, worker_id, m0, m1,
                                  detail::PartitionStart(mc, worker_id, worker_num),
                                  detail::PartitionStart(mc, worker_id + 1, worker_num));
                SPINE_EXPECT(context->sync() == spert::Status::Ok, "shared packed A synchronization failed");
                run_range(detail::GetDenseMacroWorkerRange(schedule_, worker_id, m0, m1, 0, schedule_.n), true, m0);
                // Idle tail workers also participate. Protect A readers before overwriting the next slab.
                if (m1 < schedule_.m) {
                    SPINE_EXPECT(context->sync() == spert::Status::Ok, "shared packed A reuse synchronization failed");
                }
            }
        } else {
            run_range(detail::GetDenseWorkerRange(schedule_, worker_id), false, 0);
        }
    }

  private:
    void RunNoneRange(const std::vector<DLTensor *> &  inputs,
                      std::vector<DLTensor *> &        outputs,
                      void *                           workspace,
                      int64_t                          worker_id,
                      spert::Context *                 context,
                      const detail::DenseWorkerRange & range,
                      bool                             use_shared_a,
                      int64_t                          shared_a_m0) const {
        // shared_buffer and packed-panel reuse are scoped to this barrier-free range.
        auto *     scratch = static_cast<uint8_t *>(workspace) + schedule_.shared_a_bytes + worker_id * worker_bytes_;
        auto *     shared  = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool tcm     = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        const bool a_in_tcm             = tcm && schedule_.tcm.a_offset >= 0;
        const bool copy_shared_a_to_tcm = a_in_tcm && schedule_.tcm.has_hardware_tcm;
        auto *     a                    = a_in_tcm ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
        auto *     b_tcm    = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
        auto *     metadata = tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                      scratch + schedule_.bias_offset;
        epilogue_.CopyGroup(metadata, 0, inputs);
        int64_t previous_m = -1, previous_n = -1;
        auto    tile = [&](int64_t mi, int64_t ni) {
            auto rows = std::min(schedule_.m_tile, output_layout_.RowRun(mi, range.m_end));
            if (epilogue_.residual_add) {
                rows = std::min(rows, residual_layout_.RowRun(mi, range.m_end));
            }
            auto       linear_m = mi;
            const auto cols     = std::min(schedule_.n_tile, range.n_end - ni);
            const auto matrix_m = output_layout_.shape[output_layout_.shape.size() - 2];
            if (trans_a_) {
                rows = std::min(rows, matrix_m - mi % matrix_m);
            }
            const auto packed_bytes = Multiply(CeilDivide(rows, config_.mb), packed_.a_row);
            auto *     a_ptr        = a;
            if (use_shared_a) {
                auto * shared_a_src =
                    static_cast<uint8_t *>(workspace) + ((mi - shared_a_m0) / config_.mb) * packed_.a_row;
                if (copy_shared_a_to_tcm) {
                    if (mi != previous_m) {
                        spe_memcpy(a, shared_a_src, packed_bytes);
                        previous_m = mi;
                    }
                    a_ptr = a;
                } else {
                    a_ptr      = shared_a_src;
                    previous_m = mi;
                }
            } else if (mi != previous_m) {
                const bool use_worker_cache =
                    schedule_.a_reuse == detail::DenseAReuseMode::WorkerTile && schedule_.a_cache_bytes > 0;
                auto * cache = use_worker_cache ? scratch + schedule_.a_cache_offset +
                                                      ((mi - range.m_begin) / schedule_.m_tile) * schedule_.a_bytes :
                                                     nullptr;
                if (use_worker_cache && schedule_.order == detail::DenseLoopOrder::NM && ni != range.n_begin) {
                    spe_memcpy(a, cache, packed_bytes);
                } else {
                    PackAChunk(inputs, scratch, linear_m, rows, 0, packed_.k, a, packed_.a_row);
                    if (use_worker_cache) {
                        spe_memcpy(cache, a, packed_bytes);
                    }
                }
                previous_m = mi;
            }
            auto * b = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(inputs[1]))) +
                       (ni / config_.nb) * packed_.b_row;
            if (b_tcm) {
                if (ni != previous_n) {
                    spe_memcpy(b_tcm, b, CeilDivide(cols, config_.nb) * packed_.b_row);
                }
                b = b_tcm;
            }
            previous_n = ni;
            auto ep    = epilogue_.Bind(inputs, ni, config_.nb, metadata);
            if (epilogue_.residual_add) {
                matrix_add_kernel_(a_ptr, 0, { packed_.a_row, packed_.a_block }, b, 0,
                                      { packed_.b_row, packed_.b_block }, detail::BufferData(inputs[9]),
                                      residual_layout_.Offset(linear_m * packed_.n + ni),
                                      { config_.mb * residual_layout_.RowStride(), residual_layout_.RowStride() },
                                      detail::BufferData(outputs[0]), output_layout_.Offset(linear_m * packed_.n + ni),
                                      { config_.mb * output_layout_.RowStride(), output_layout_.RowStride() }, rows, cols,
                                      packed_.k, 0, 0, &ep);
            } else {
                matrix_kernel_(a_ptr, 0, { packed_.a_row, packed_.a_block }, b, 0, { packed_.b_row, packed_.b_block },
                                  detail::BufferData(outputs[0]), output_layout_.Offset(linear_m * packed_.n + ni),
                                  { config_.mb * output_layout_.RowStride(), output_layout_.RowStride() }, rows, cols,
                                  packed_.k, 0, 0, &ep);
            }
            return rows;
        };
        if (schedule_.order == detail::DenseLoopOrder::MN) {
            for (auto m = range.m_begin; m < range.m_end;) {
                int64_t step = 0;
                for (auto n = range.n_begin; n < range.n_end; n += schedule_.n_tile) {
                    step = tile(m, n);
                }
                m += step;
            }
        } else {
            for (auto n = range.n_begin; n < range.n_end; n += schedule_.n_tile) {
                for (auto m = range.m_begin; m < range.m_end;) {
                    m += tile(m, n);
                }
            }
        }
    }

    void PackSharedAPanels(const std::vector<DLTensor *> & inputs,
                           void *                          workspace,
                           int64_t                         worker_id,
                           int64_t                         m0,
                           int64_t                         m1,
                           int64_t                         panel_begin,
                           int64_t                         panel_end) const {
        if (panel_begin >= panel_end) {
            return;
        }
        const int64_t shared_prefix  = Add(schedule_.shared_a_bytes, schedule_.partials_bytes);
        const int64_t row_begin      = m0 + panel_begin * config_.mb;
        const int64_t rows           = std::min(m0 + panel_end * config_.mb, m1) - row_begin;
        const auto *  x              = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        auto *        dst            = static_cast<uint8_t *>(workspace) + panel_begin * packed_.a_row;
        auto *        worker_scratch = static_cast<uint8_t *>(workspace) + shared_prefix + worker_id * worker_bytes_;
        detail::PackAliasSafe(pack_, x, input_layout_.Offset(row_begin * packed_.ic), input_layout_.RowStride(),
                              packed_.bytes, dst, 0, packed_.a_row, packed_.a_block, rows, packed_.k, config_.mb,
                              config_.kb, packed_.bytes, detail::BufferData(inputs[5]), core_arch_id_,
                              worker_scratch + alias_stage_offset_, static_cast<size_t>(alias_stage_bytes_));
    }

    void PackAChunk(const std::vector<DLTensor *> & inputs,
                    uint8_t *                       scratch,
                    int64_t                         linear_m,
                    int64_t                         rows,
                    int64_t                         k_begin,
                    int64_t                         k_valid,
                    uint8_t *                       dst,
                    int64_t                         dst_row_stride) const {
        const auto * x        = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
        const void * source   = x;
        int64_t      offset   = input_layout_.Offset(linear_m * packed_.ic) + k_begin * packed_.bytes;
        int64_t      stride   = input_layout_.RowStride();
        int64_t      k_stride = packed_.bytes;
        if (trans_a_) {
            const auto matrix_m = output_layout_.shape[output_layout_.shape.size() - 2];
            stride              = input_layout_.strides.back();
            k_stride            = input_layout_.strides[input_layout_.shape.size() - 2];
            offset = input_layout_.Offset((linear_m / matrix_m) * matrix_m * packed_.k + linear_m % matrix_m) +
                     k_begin * k_stride;
        } else if (input_layout_.RowRun(linear_m, linear_m + rows) < rows) {
            auto *        stage     = scratch + stage_offset_;
            const int64_t row_bytes = k_valid * packed_.bytes;
            for (int64_t row = 0; row < rows; ++row) {
                spe_memcpy(stage + row * row_bytes,
                           x + input_layout_.Offset((linear_m + row) * packed_.ic) + k_begin * packed_.bytes,
                           static_cast<size_t>(row_bytes));
            }
            source = stage;
            offset = 0;
            stride = row_bytes;
        }
        detail::PackAliasSafe(pack_, source, offset, stride, k_stride, dst, 0, dst_row_stride, packed_.a_block, rows,
                              k_valid, config_.mb, config_.kb, packed_.bytes, detail::BufferData(inputs[5]),
                              core_arch_id_, scratch + alias_stage_offset_, static_cast<size_t>(alias_stage_bytes_));
    }

    void RunSeqK(const std::vector<DLTensor *> & inputs,
                 std::vector<DLTensor *> &       outputs,
                 void *                          workspace,
                 int64_t                         worker_id,
                 spert::Context *                context,
                 int64_t                         m_begin,
                 int64_t                         m_end,
                 int64_t                         n_begin,
                 int64_t                         n_end,
                 bool                            has_shared_a,
                 int64_t                         shared_a_m0 = 0) const {
        const int64_t shared_prefix = Add(schedule_.shared_a_bytes, schedule_.partials_bytes);
        auto *        scratch       = static_cast<uint8_t *>(workspace) + shared_prefix + worker_id * worker_bytes_;
        auto *        shared        = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool    tcm = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        const bool    a_in_tcm      = tcm && schedule_.tcm.a_offset >= 0;
        const bool    copy_sh_a_tcm = a_in_tcm && schedule_.tcm.has_hardware_tcm;
        auto *        a_buf         = a_in_tcm ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
        auto *        b_tcm         = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
        auto *        acc_buf =
            tcm && schedule_.tcm.acc_offset >= 0 ? shared + schedule_.tcm.acc_offset : scratch + schedule_.acc_offset;
        auto * metadata = tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                  scratch + schedule_.bias_offset;
        epilogue_.CopyGroup(metadata, 0, inputs);

        const auto *  sh_a_root  = static_cast<const uint8_t *>(workspace);
        const auto *  b_root     = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        const int64_t tile_bytes = schedule_.acc_tile_bytes;
        const auto    matrix_m   = output_layout_.shape[output_layout_.shape.size() - 2];

        for (int64_t mi = m_begin; mi < m_end;) {
            int64_t rows = std::min(schedule_.m_tile, output_layout_.RowRun(mi, m_end));
            if (epilogue_.residual_add) {
                rows = std::min(rows, residual_layout_.RowRun(mi, m_end));
            }
            if (trans_a_) {
                rows = std::min(rows, matrix_m - mi % matrix_m);
            }
            const int64_t   m_panels = CeilDivide(rows, config_.mb);
            const uint8_t * a_m_base = nullptr;
            if (has_shared_a) {
                a_m_base = sh_a_root + ((mi - shared_a_m0) / config_.mb) * packed_.a_row;
            } else if (schedule_.a_reuse == detail::DenseAReuseMode::WorkerTile && schedule_.a_cache_bytes > 0) {
                auto * cache = scratch + schedule_.a_cache_offset;
                PackAChunk(inputs, scratch, mi, rows, 0, packed_.k, cache, packed_.a_row);
                a_m_base = cache;
            }
            for (int64_t ni = n_begin; ni < n_end; ni += schedule_.n_tile) {
                const int64_t                cols       = std::min(schedule_.n_tile, n_end - ni);
                const int64_t                n_panels   = CeilDivide(cols, config_.nb);
                const std::array<int64_t, 2> acc_stride = { n_panels * tile_bytes, tile_bytes };
                const auto *                 b_n_base   = b_root + (ni / config_.nb) * packed_.b_row;

                for (int64_t k_begin = 0; k_begin < packed_.k; k_begin += schedule_.k_tile) {
                    const int64_t k_valid     = std::min(schedule_.k_tile, packed_.k - k_begin);
                    const int64_t kc_local    = CeilDivide(k_valid, config_.kb);
                    const int64_t a_row_local = kc_local * packed_.a_block;
                    const int64_t b_row_local = kc_local * packed_.b_block;
                    const int64_t a_chunk_off = (k_begin / config_.kb) * packed_.a_block;
                    const int64_t b_chunk_off = (k_begin / config_.kb) * packed_.b_block;

                    const uint8_t * a_ptr    = a_buf;
                    int64_t         a_stride = a_row_local;
                    if (a_m_base != nullptr) {
                        if (copy_sh_a_tcm) {
                            detail::CopyPackedBChunk(a_buf, a_m_base, m_panels, packed_.a_row, a_chunk_off,
                                                     a_row_local);
                        } else {
                            a_ptr    = a_m_base + a_chunk_off;
                            a_stride = packed_.a_row;
                        }
                    } else {
                        PackAChunk(inputs, scratch, mi, rows, k_begin, k_valid, a_buf, a_row_local);
                    }
                    const uint8_t * b_ptr    = b_n_base + b_chunk_off;
                    int64_t         b_stride = packed_.b_row;
                    if (b_tcm) {
                        detail::CopyPackedBChunk(b_tcm, b_n_base, n_panels, packed_.b_row, b_chunk_off, b_row_local);
                        b_ptr    = b_tcm;
                        b_stride = b_row_local;
                    }
                    kchunk_.mmt4d_acc(a_ptr, { a_stride, packed_.a_block }, b_ptr, { b_stride, packed_.b_block },
                                      acc_buf, acc_stride, rows, cols, kc_local, k_begin == 0);
                }
                auto                         ep       = epilogue_.Bind(inputs, ni, config_.nb, metadata);
                const int64_t                elem_idx = mi * packed_.n + ni;
                const std::array<int64_t, 2> out_str  = { config_.mb * output_layout_.RowStride(),
                                                          output_layout_.RowStride() };
                const void *                 rhs_ptr  = epilogue_.residual_add ?
                                                            static_cast<const uint8_t *>(detail::BufferData(inputs[9])) +
                                               residual_layout_.Offset(elem_idx) :
                                                            nullptr;
                const std::array<int64_t, 2> rhs_str =
                    epilogue_.residual_add ? std::array<int64_t, 2>{ config_.mb * residual_layout_.RowStride(),
                                                                     residual_layout_.RowStride() } :
                                             std::array<int64_t, 2>{ 0, 0 };
                auto * out_ptr =
                    static_cast<uint8_t *>(detail::BufferData(outputs[0])) + output_layout_.Offset(elem_idx);
                kchunk_.finalize(acc_buf, acc_stride, 0, 1, rhs_ptr, rhs_str, out_ptr, out_str, rows, cols, 0, 0, &ep);
            }
            mi += rows;
        }
    }

    void RunSplitK(const std::vector<DLTensor *> & inputs,
                   std::vector<DLTensor *> &       outputs,
                   void *                          workspace,
                   int64_t                         worker_id,
                   int64_t                         worker_num,
                   spert::Context *                context) const {
        // Context-free fallback: deterministic barrier-free SeqK across workers.
        if (context == nullptr) {
            const int64_t m_blocks = CeilDivide(schedule_.m, config_.mb);
            const int64_t n_blocks = CeilDivide(schedule_.n, config_.nb);
            int64_t       m_begin = 0, m_end = schedule_.m, n_begin = 0, n_end = schedule_.n;
            if (m_blocks >= n_blocks) {
                m_begin = std::min(detail::PartitionStart(m_blocks, worker_id, worker_num) * config_.mb, schedule_.m);
                m_end = std::min(detail::PartitionStart(m_blocks, worker_id + 1, worker_num) * config_.mb, schedule_.m);
            } else {
                n_begin = std::min(detail::PartitionStart(n_blocks, worker_id, worker_num) * config_.nb, schedule_.n);
                n_end = std::min(detail::PartitionStart(n_blocks, worker_id + 1, worker_num) * config_.nb, schedule_.n);
            }
            if (m_begin < m_end && n_begin < n_end) {
                RunSeqK(inputs, outputs, workspace, worker_id, nullptr, m_begin, m_end, n_begin, n_end, false);
            }
            return;
        }

        const int64_t shared_prefix = Add(schedule_.shared_a_bytes, schedule_.partials_bytes);
        const auto *  sh_a_root     = static_cast<const uint8_t *>(workspace);
        auto *        partials_base = static_cast<uint8_t *>(workspace) + schedule_.shared_a_bytes;
        auto *        scratch       = static_cast<uint8_t *>(workspace) + shared_prefix + worker_id * worker_bytes_;

        const int64_t                tile_bytes     = schedule_.acc_tile_bytes;
        const auto *                 b_root         = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        const auto                   matrix_m       = output_layout_.shape[output_layout_.shape.size() - 2];
        const int64_t                out_row_stride = output_layout_.RowStride();
        const std::array<int64_t, 2> out_str        = { config_.mb * out_row_stride, out_row_stride };
        const std::array<int64_t, 2> rhs_str =
            epilogue_.residual_add ?
                std::array<int64_t, 2>{ config_.mb * residual_layout_.RowStride(), residual_layout_.RowStride() } :
                std::array<int64_t, 2>{ 0, 0 };
        const auto * rhs_root =
            epilogue_.residual_add ? static_cast<const uint8_t *>(detail::BufferData(inputs[9])) : nullptr;
        auto * out_root = static_cast<uint8_t *>(detail::BufferData(outputs[0]));

        const int64_t m_step    = schedule_.m_macro > 0 ? schedule_.m_macro : schedule_.m;
        const int64_t n_step    = schedule_.n_macro > 0 ? schedule_.n_macro : schedule_.n;
        int64_t       macro_idx = 0;
        for (int64_t m0 = 0; m0 < schedule_.m; m0 += m_step) {
            const int64_t m1           = std::min(m0 + m_step, schedule_.m);
            const int64_t macro_mc     = CeilDivide(m1 - m0, config_.mb);
            const bool    has_shared_a = schedule_.a_reuse == detail::DenseAReuseMode::SharedFull;
            if (has_shared_a) {
                PackSharedAPanels(inputs, workspace, worker_id, m0, m1,
                                  detail::PartitionStart(macro_mc, worker_id, worker_num),
                                  detail::PartitionStart(macro_mc, worker_id + 1, worker_num));
                SPINE_EXPECT(context->sync() == spert::Status::Ok, "SplitK shared packed A synchronization failed");
            }
            for (int64_t n0 = 0; n0 < schedule_.n; n0 += n_step, ++macro_idx) {
                const int64_t n1           = std::min(n0 + n_step, schedule_.n);
                const int64_t macro_nc     = CeilDivide(n1 - n0, config_.nb);
                // Ping-pong double buffer: 1 barrier per macro-block with zero WAR race.
                auto *        cur_partials = partials_base + (macro_idx & 1) * schedule_.partials_buf_stride;
                const std::array<int64_t, 2> macro_acc_stride = { macro_nc * tile_bytes, tile_bytes };

                // Re-acquire thread-local shared_buffer() at Phase 1 entry (safe across prior sync()).
                auto *     shared        = static_cast<uint8_t *>(context->shared_buffer().data);
                const bool tcm           = detail::CanUseDenseTcm(schedule_.tcm, shared, context->shared_buffer().size);
                const bool a_in_tcm      = tcm && schedule_.tcm.a_offset >= 0;
                const bool copy_sh_a_tcm = a_in_tcm && schedule_.tcm.has_hardware_tcm;
                auto *     a_buf         = a_in_tcm ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
                auto *     b_tcm   = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
                auto *     acc_tcm = tcm && schedule_.tcm.acc_offset >= 0 ? shared + schedule_.tcm.acc_offset : nullptr;

                // Phase 1: Parallel K-split accumulation into cur_partials[k_tid].
                const auto range = detail::GetDenseMacroWorkerRange(schedule_, worker_id, m0, m1, n0, n1);
                if (range.group_begin < 1 && range.m_begin < range.m_end && range.n_begin < range.n_end &&
                    range.k_begin < range.k_end) {
                    const bool multi_k_chunk = (range.k_end - range.k_begin) > schedule_.k_tile;
                    const bool stage_in_tcm  = multi_k_chunk && acc_tcm != nullptr;
                    for (int64_t mi = range.m_begin; mi < range.m_end;) {
                        int64_t rows = std::min(schedule_.m_tile, range.m_end - mi);
                        if (trans_a_) {
                            rows = std::min(rows, matrix_m - mi % matrix_m);
                        }
                        const int64_t m_panels = CeilDivide(rows, config_.mb);
                        const auto *  a_m_base =
                            has_shared_a ? sh_a_root + ((mi - m0) / config_.mb) * packed_.a_row : nullptr;
                        for (int64_t ni = range.n_begin; ni < range.n_end; ni += schedule_.n_tile) {
                            const int64_t                cols          = std::min(schedule_.n_tile, range.n_end - ni);
                            const int64_t                n_panels      = CeilDivide(cols, config_.nb);
                            const std::array<int64_t, 2> local_acc_str = { n_panels * tile_bytes, tile_bytes };
                            const int64_t partial_offset               = range.k_tid * schedule_.partials_split_stride +
                                                           ((mi - m0) / config_.mb) * macro_acc_stride[0] +
                                                           ((ni - n0) / config_.nb) * tile_bytes;
                            const auto * b_n_base = b_root + (ni / config_.nb) * packed_.b_row;

                            for (int64_t k_begin = range.k_begin; k_begin < range.k_end; k_begin += schedule_.k_tile) {
                                const int64_t k_valid     = std::min(schedule_.k_tile, range.k_end - k_begin);
                                const int64_t kc_local    = CeilDivide(k_valid, config_.kb);
                                const int64_t a_row_local = kc_local * packed_.a_block;
                                const int64_t b_row_local = kc_local * packed_.b_block;
                                const int64_t a_chunk_off = (k_begin / config_.kb) * packed_.a_block;
                                const int64_t b_chunk_off = (k_begin / config_.kb) * packed_.b_block;

                                const uint8_t * a_ptr    = a_buf;
                                int64_t         a_stride = a_row_local;
                                if (has_shared_a) {
                                    if (copy_sh_a_tcm) {
                                        detail::CopyPackedBChunk(a_buf, a_m_base, m_panels, packed_.a_row, a_chunk_off,
                                                                 a_row_local);
                                    } else {
                                        a_ptr    = a_m_base + a_chunk_off;
                                        a_stride = packed_.a_row;
                                    }
                                } else {
                                    PackAChunk(inputs, scratch, mi, rows, k_begin, k_valid, a_buf, a_row_local);
                                }
                                const uint8_t * b_ptr    = b_n_base + b_chunk_off;
                                int64_t         b_stride = packed_.b_row;
                                if (b_tcm) {
                                    detail::CopyPackedBChunk(b_tcm, b_n_base, n_panels, packed_.b_row, b_chunk_off,
                                                             b_row_local);
                                    b_ptr    = b_tcm;
                                    b_stride = b_row_local;
                                }
                                if (stage_in_tcm) {
                                    kchunk_.mmt4d_acc(a_ptr, { a_stride, packed_.a_block }, b_ptr,
                                                      { b_stride, packed_.b_block }, acc_tcm, local_acc_str, rows, cols,
                                                      kc_local, k_begin == range.k_begin);
                                } else {
                                    kchunk_.mmt4d_acc(a_ptr, { a_stride, packed_.a_block }, b_ptr,
                                                      { b_stride, packed_.b_block }, cur_partials + partial_offset,
                                                      macro_acc_stride, rows, cols, kc_local, k_begin == range.k_begin);
                                }
                            }
                            if (stage_in_tcm) {
                                for (int64_t mp = 0; mp < m_panels; ++mp) {
                                    spe_memcpy(cur_partials + partial_offset + mp * macro_acc_stride[0],
                                               acc_tcm + mp * local_acc_str[0],
                                               static_cast<size_t>(n_panels * tile_bytes));
                                }
                            }
                        }
                        mi += rows;
                    }
                }

                // All worker_num threads unconditionally enter the barrier before Phase 2.
                SPINE_EXPECT(context->sync() == spert::Status::Ok, "SplitK partial synchronization failed");

                // Phase 2: Parallel reduction + single-shot epilogue finalization for this macro-block.
                const int64_t macro_tiles = Multiply(macro_mc, macro_nc);
                const int64_t t_begin     = detail::PartitionStart(macro_tiles, worker_id, worker_num);
                const int64_t t_end       = detail::PartitionStart(macro_tiles, worker_id + 1, worker_num);
                if (t_begin < t_end) {
                    auto *     p2_shared = static_cast<uint8_t *>(context->shared_buffer().data);
                    const bool p2_tcm = detail::CanUseDenseTcm(schedule_.tcm, p2_shared, context->shared_buffer().size);
                    auto * metadata = p2_tcm && schedule_.tcm.bias_offset >= 0 ? p2_shared + schedule_.tcm.bias_offset :
                                                                                 scratch + schedule_.bias_offset;
                    epilogue_.CopyGroup(metadata, 0, inputs);
                    for (int64_t t = t_begin; t < t_end; ++t) {
                        const int64_t lmc      = t / macro_nc;
                        const int64_t lnc      = t % macro_nc;
                        const int64_t mi       = m0 + lmc * config_.mb;
                        const int64_t ni       = n0 + lnc * config_.nb;
                        const int64_t rows     = std::min(config_.mb, m1 - mi);
                        const int64_t cols     = std::min(config_.nb, n1 - ni);
                        const int64_t elem_idx = mi * packed_.n + ni;
                        const void *  rhs_ptr  = rhs_root ? (rhs_root + residual_layout_.Offset(elem_idx)) : nullptr;
                        auto          ep       = epilogue_.Bind(inputs, ni, config_.nb, metadata);
                        kchunk_.finalize(cur_partials + lmc * macro_acc_stride[0] + lnc * tile_bytes, macro_acc_stride,
                                         schedule_.partials_split_stride, schedule_.split_k, rhs_ptr, rhs_str,
                                         out_root + output_layout_.Offset(elem_idx), out_str, rows, cols, 0, 0, &ep);
                    }
                }
            }
        }
    }

    const ConvKernelConfig           config_;
    const bool                       trans_a_;
    const detail::PackedMatrixLayout packed_;
    const std::string                padding_algorithm_;
    const bool                       quantized_;
    const SpineCoreArchID            core_arch_id_;
    detail::AlgorithmEpilogue        epilogue_;
    sk::spe_mmt4d_function_def       matrix_kernel_;
    sk::spe_mmt4d_add_function_def   matrix_add_kernel_;
    sk::spe_pack_function_def        pack_;
    detail::DenseKChunkKernels       kchunk_;

    TensorLayout          input_layout_, output_layout_, residual_layout_;
    detail::DenseSchedule schedule_;
    int64_t               worker_bytes_{ 0 };
    int64_t               stage_offset_{ 0 }, stage_bytes_{ 0 };
    int64_t               alias_stage_offset_{ 0 }, alias_stage_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateMatmulMmt4dConstantDispatch(const OperatorItem &                 item,
                                                                   const std::vector<SpineTensorInfo> & inputs,
                                                                   const SpineTensorInfo &              output,
                                                                   const NativeKernelOptions &          options) {
    detail::ValidatePackedDenseTypes(item, inputs, output);
    return std::make_unique<SpineMatmulMmt4dConstantDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
