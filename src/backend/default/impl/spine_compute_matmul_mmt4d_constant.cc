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
        quantized_(inputs[0].dtype == core::dtype::kInt8) {
        if (quantized_ && config_.perm_inner) {
            SPINE_THROW_INVALID_ARGUMENT("native dense algorithm dtype/packing mismatch");
        }
        const bool dequant = quantized_ &&
                             (output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16) &&
                             (item.GetIntAttribute("epilogue") & (1u << sk::spe_epilogue_type::DEQUANT));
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
    }

    std::string_view Name() const override {
        return epilogue_.residual_add ?
                   (quantized_ ? "matmul_mmt4d_constant_int8_with_binary" : "matmul_mmt4d_constant_with_binary") :
                   (quantized_ ? "matmul_mmt4d_constant_int8" : "matmul_mmt4d_constant");
    }

    size_t WorkspaceBytes() const override {
        return static_cast<size_t>(Add(schedule_.shared_a_bytes, Multiply(worker_bytes_, schedule_.workers)));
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
        const bool    residual_compact = !epilogue_.residual_add || residual_layout_.Compact();
        const int64_t total_packed_a   = m > 0 ? Align(Multiply(CeilDivide(m, config_.mb), packed_.a_row)) : 0;
        const bool    allow_shared_a =
            options.workers > 1 && m > 0 && input_layout_.Compact() && output_layout_.Compact() && residual_compact &&
            !trans_a_ && total_packed_a >= kMinSharedPackedABytes && total_packed_a <= detail::kDensePackedACacheBudget;
        const bool allow_a_cache =
            input_layout_.Compact() && output_layout_.Compact() && residual_compact && !(trans_a_ && rank > 2);
        schedule_ = detail::MakeDenseSchedule(
            m, packed_.n, packed_.k, config_.groups, packed_.bytes,
            [&](int64_t, int64_t) { return epilogue_.MetadataBytes(); }, false, config_, options, allow_shared_a,
            allow_a_cache);
        if (!input_layout_.Compact() || !output_layout_.Compact() || !residual_compact || (trans_a_ && rank > 2)) {
            schedule_.a_cache_bytes  = 0;
            schedule_.shared_a_bytes = 0;
        }
        stage_offset_ = schedule_.worker_bytes;
        stage_bytes_  = trans_a_ || input_layout_.Compact() ?
                            0 :
                            Align(Multiply(Multiply(schedule_.m_tile, packed_.k), packed_.bytes));
        worker_bytes_ = Add(stage_offset_, stage_bytes_);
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
        const bool use_shared_a = schedule_.shared_a_bytes > 0 && context != nullptr;
        if (use_shared_a) {
            if ((input_layout_.count && !detail::BufferData(inputs[0])) || !workspace ||
                !detail::BufferData(inputs[5])) {
                SPINE_THROW_INVALID_ARGUMENT("missing prepared dense algorithm buffers");
            }
            const int64_t mc          = CeilDivide(schedule_.m, config_.mb);
            const int64_t panel_begin = detail::PartitionStart(mc, worker_id, worker_num);
            const int64_t panel_end   = detail::PartitionStart(mc, worker_id + 1, worker_num);
            if (panel_begin < panel_end) {
                const int64_t row_begin = panel_begin * config_.mb;
                const int64_t rows      = std::min(panel_end * config_.mb, schedule_.m) - row_begin;
                const auto *  x         = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
                auto *        dst       = static_cast<uint8_t *>(workspace) + panel_begin * packed_.a_row;
                pack_(const_cast<uint8_t *>(x), input_layout_.Offset(row_begin * packed_.ic),
                      { input_layout_.RowStride(), packed_.bytes }, dst, 0, { packed_.a_row, packed_.a_block },
                      { rows, packed_.k }, { panel_end - panel_begin, packed_.kc, config_.mb, config_.kb },
                      detail::BufferData(inputs[5]));
            }
            SPINE_EXPECT(context->sync() == spert::Status::Ok, "shared packed A synchronization failed");
        }
        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.m_begin == range.m_end || range.n_begin == range.n_end || range.group_begin >= 1) {
            return;
        }
        if ((input_layout_.count && !detail::BufferData(inputs[0])) || !detail::BufferData(inputs[1]) ||
            !detail::BufferData(outputs[0]) || !workspace || !detail::BufferData(inputs[5]) ||
            (epilogue_.residual_add && !detail::BufferData(inputs[9]))) {
            SPINE_THROW_INVALID_ARGUMENT("missing prepared dense algorithm buffers");
        }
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
                auto * shared_a_src = static_cast<uint8_t *>(workspace) + (mi / config_.mb) * packed_.a_row;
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
                auto * cache = schedule_.a_cache_bytes ?
                                      scratch + schedule_.a_cache_offset +
                                       ((mi - range.m_begin) / schedule_.m_tile) * schedule_.a_bytes :
                                      nullptr;
                if (schedule_.a_cache_bytes && schedule_.order == detail::DenseLoopOrder::NM && ni != range.n_begin) {
                    spe_memcpy(a, cache, packed_bytes);
                } else {
                    const auto * x      = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
                    const void * source = x;
                    int64_t offset = input_layout_.Offset(linear_m * packed_.ic), stride = input_layout_.RowStride();
                    int64_t k_stride = packed_.bytes;
                    if (trans_a_) {
                        // Pack the logical [M,K] directly from each physical [K,M] matrix.
                        offset   = input_layout_.Offset((mi / matrix_m) * matrix_m * packed_.k + mi % matrix_m);
                        stride   = input_layout_.strides.back();
                        k_stride = input_layout_.strides[input_layout_.shape.size() - 2];
                    } else if (input_layout_.RowRun(linear_m, linear_m + rows) < rows) {
                        auto * stage = scratch + stage_offset_;
                        for (int64_t row = 0; row < rows; ++row) {
                            spe_memcpy(stage + row * packed_.k * packed_.bytes,
                                          x + input_layout_.Offset((linear_m + row) * packed_.ic),
                                          packed_.k * packed_.bytes);
                        }
                        source = stage;
                        offset = 0;
                        stride = packed_.k * packed_.bytes;
                    }
                    pack_(const_cast<void *>(source), offset, { stride, k_stride }, a, 0,
                             { packed_.a_row, packed_.a_block }, { rows, packed_.k },
                             { CeilDivide(rows, config_.mb), packed_.kc, config_.mb, config_.kb },
                             detail::BufferData(inputs[5]));
                    if (schedule_.a_cache_bytes) {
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

  private:
    const ConvKernelConfig           config_;
    const bool                       trans_a_;
    const detail::PackedMatrixLayout packed_;
    const std::string                padding_algorithm_;
    const bool                       quantized_;
    detail::AlgorithmEpilogue        epilogue_;
    sk::spe_mmt4d_function_def       matrix_kernel_;
    sk::spe_mmt4d_add_function_def   matrix_add_kernel_;
    sk::spe_pack_function_def        pack_;

    TensorLayout          input_layout_, output_layout_, residual_layout_;
    detail::DenseSchedule schedule_;
    int64_t               worker_bytes_{ 0 };
    int64_t               stage_offset_{ 0 }, stage_bytes_{ 0 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateMatmulMmt4dConstantDispatch(const OperatorItem &                 item,
                                                                   const std::vector<SpineTensorInfo> & inputs,
                                                                   const SpineTensorInfo &              output,
                                                                   const NativeKernelOptions &          options) {
    if (item.OpType() == "pd_op.matmul_mmt4d_constant_with_binary") {
        SPINE_EXPECT(inputs.size() == 14 && inputs[9].dtype == inputs[0].dtype && inputs[9].dtype == output.dtype &&
                         (output.dtype == core::dtype::kInt8 || output.dtype == core::dtype::kFloat16 ||
                          output.dtype == core::dtype::kFloat32),
                     "MatMul Add requires matching INT8/FP16/FP32 data and output dtypes");
    }
    detail::ValidatePackedDenseTypes(item, inputs, output);
    return std::make_unique<SpineMatmulMmt4dConstantDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
