// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_conv_mmt4d_schedule.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "backend/default/impl/spine_strided_im2col.h"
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

// A single logical output channel is a weighted channel reduction. Its nb1
// packed RHS is still produced and owned by module_init; no matrix ABI is used.
class SpineConvReductionDispatch final : public ComputeDispatch {
  public:
    SpineConvReductionDispatch(const OperatorItem &                 item,
                               const std::vector<SpineTensorInfo> & inputs,
                               const SpineTensorInfo &              output,
                               const NativeKernelOptions &          options) :
        config_(detail::AlgorithmConvConfig(item)),
        kind_(item.OpType()),
        format_(item.GetStringAttribute("data_format")),
        padding_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")),
        logical_weight_(item.GetIntsAttribute("logical_weight_shape")) {
        SPINE_EXPECT(inputs.size() == 9 && item.HasInput(0) && item.HasInput(1) && item.HasInput(2),
                     "native Conv reduction requires activation, packed weight and prepared bias");
        for (size_t i = 0; i < inputs.size(); ++i) {
            constant_.push_back(item.IsConstantInput(i));
        }
        epilogue_.Initialize(item, inputs, 1, 1, 1);
        SPINE_EXPECT(epilogue_.flags == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP &&
                         item.GetStringAttribute("precision", "float") == "float" && !item.HasInput(6) &&
                         !item.HasInput(7) && !item.HasInput(8),
                     "native Conv reduction supports only FP32 bias followed by final clip");
        const size_t rank = config_.kernel.size() + 2;
        const auto   all  = [](const core::SpineDims & values, int64_t expected) {
            return std::all_of(values.begin(), values.end(), [=](int64_t value) { return value == expected; });
        };
        SPINE_EXPECT(config_.mb == 1 && config_.nb == 1 && config_.kb == 1 && !config_.perm_inner &&
                         config_.groups == 1 && all(config_.kernel, 1) && all(config_.strides, 1) &&
                         all(config_.dilations, 1) &&
                         (detail::AlgorithmRuntimePadding(item) || all(config_.paddings, 0)) &&
                         inputs[0].shape.size() == rank && output.shape.size() == rank && inputs[0].shape.back() > 0 &&
                         output.shape.back() == 1 && (format_ == "NWC" || format_ == "NHWC" || format_ == "NDHWC"),
                     "native Conv reduction requires single-output channels-last pointwise FP32 geometry");
        ic_ = inputs[0].shape.back();
        core::SpineDims weight{ 1, ic_ };
        weight.insert(weight.end(), rank - 2, 1);
        SPINE_EXPECT(logical_weight_ == weight && inputs[1].shape == (core::SpineDims{ 1, 1, ic_, 1, 1 }),
                     "native Conv reduction packed/logical weight layout mismatch");
        TensorBytes(inputs[1]);
        permute_      = sk::get_spe_permute_function(options.arch, kBytes);
        permute_safe_ = sk::get_spe_permute_function(detail::PreparationArch(options.arch), kBytes);
        multiply_add_ = sk::get_spe_binary_function(options.arch, typeid(float), typeid(float), typeid(float),
                                                    sk::spe_binary_op::MUL_ADD, true);
        add_          = sk::get_spe_binary_function(options.arch, typeid(float), typeid(float), typeid(float),
                                                    sk::spe_binary_op::ADD, true);
        clip_         = sk::get_spe_unary_function(options.arch, typeid(float), typeid(float), sk::spe_unary_op::Clip);
        fill_         = sk::get_spe_fill_n_function(options.arch, kBytes);
        SPINE_EXPECT(permute_ && multiply_add_ && add_ && clip_ && fill_, "native Conv reduction kernels unavailable");
    }

    std::string_view Name() const override { return "conv_nd_mmt4d"; }

    size_t WorkspaceBytes() const override { return Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        const auto next = detail::AlgorithmConfigForShape(item, inputs.at(0));
        SPINE_EXPECT(item.OpType() == kind_ && item.GetStringAttribute("data_format") == format_ &&
                         item.GetStringAttribute("padding_algorithm", "EXPLICIT") == padding_ &&
                         item.GetIntsAttribute("logical_weight_shape") == logical_weight_ &&
                         item.GetStringAttribute("precision", "float") == "float" &&
                         item.GetIntAttribute("epilogue") == epilogue_.flags &&
                         detail::SameAlgorithmConfig(config_, next, detail::AlgorithmRuntimePadding(item)) &&
                         inputs.size() == constant_.size(),
                     "native Conv reduction redispatch changes immutable selection");
        for (size_t i = 0; i < inputs.size(); ++i) {
            SPINE_EXPECT(item.IsConstantInput(i) == constant_[i],
                         "native Conv reduction redispatch changes prepared operand");
        }
        epilogue_.CheckPreparedOperands(inputs, output);
        const auto rank = config_.kernel.size() + 2;
        SPINE_EXPECT(inputs[0].shape.size() == rank && output.shape.size() == rank && inputs[0].shape.back() == ic_ &&
                         output.shape.back() == 1 &&
                         std::all_of(next.paddings.begin(), next.paddings.end(), [](int64_t value) { return !value; }),
                     "native Conv reduction requires single-output channels-last pointwise FP32 geometry");
        for (size_t axis = 0; axis + 1 < rank; ++axis) {
            SPINE_EXPECT(inputs[0].shape[axis] == output.shape[axis], "native Conv reduction output shape mismatch");
        }
        TensorBytes(inputs[0]);
        TensorBytes(output);
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        m_             = detail::Product(core::SpineDims(output.shape.begin(), output.shape.end() - 1));
        workers_       = options.workers;
        tile_          = 1;
        cn_bytes_ = worker_bytes_ = 0;
        if (!m_) {
            return;
        }
        SPINE_EXPECT(options.shared_mem_bytes <= size_t(INT64_MAX), "native Conv reduction scratch capacity overflows");
        const auto bytes = [&](int64_t positions) {
            return Add(Align(Multiply(Multiply(positions, ic_), kBytes)), Align(Multiply(positions, kBytes)));
        };
        // Price actual aligned regions, not only the ideal (C+1) payload. Keep
        // an explicit external fallback even when a runtime shared buffer vanishes.
        const int64_t capacity = options.shared_mem_bytes;
        if (bytes(1) <= capacity) {
            int64_t low  = 1,
                    high = std::min(detail::CeilDivide(m_, options.workers), capacity / Multiply(Add(ic_, 1), kBytes));
            while (low < high) {
                const auto mid = low + (high - low + 1) / 2;
                if (bytes(mid) <= capacity) {
                    low = mid;
                } else {
                    high = mid - 1;
                }
            }
            tile_ = low;
        }
        cn_bytes_     = Align(Multiply(Multiply(tile_, ic_), kBytes));
        worker_bytes_ = bytes(tile_);
        Multiply(worker_bytes_, options.workers);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(worker_num == workers_, "native Conv reduction worker count mismatch");
        const auto begin = detail::PartitionStart(m_, worker_id, worker_num);
        const auto end   = detail::PartitionStart(m_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        auto *     shared      = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool shared_fits = shared && context->shared_buffer().size >= size_t(worker_bytes_) &&
                                 reinterpret_cast<uintptr_t>(shared) % SPINE_CACHE_LINE == 0;
        SPINE_EXPECT(detail::BufferData(inputs[0]) && detail::BufferData(inputs[1]) && detail::BufferData(inputs[2]) &&
                         detail::BufferData(outputs[0]) && (shared_fits || workspace),
                     "missing native Conv reduction buffers");
        auto * scratch = shared_fits ? shared : static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        auto * result  = scratch + cn_bytes_;
        sk::spe_unary_config clip{};
        clip.op                      = sk::spe_unary_op::Clip;
        clip.parameters.Clip.minimum = epilogue_.Scalar(inputs, 3, -std::numeric_limits<float>::infinity());
        clip.parameters.Clip.maximum = epilogue_.Scalar(inputs, 4, std::numeric_limits<float>::infinity());
        SPINE_EXPECT(!std::isnan(clip.parameters.Clip.minimum) && !std::isnan(clip.parameters.Clip.maximum) &&
                         clip.parameters.Clip.minimum <= clip.parameters.Clip.maximum,
                     "invalid algorithm clipping bounds");
        const float zero = 0;
        for (auto position = begin; position < end;) {
            const auto count   = std::min(tile_, input_layout_.RowRun(position, end));
            const auto permute = input_layout_.Compact() ? permute_ : permute_safe_;
            permute(detail::BufferData(inputs[0]), input_layout_.Offset(position * ic_),
                    { input_layout_.RowStride(), kBytes }, scratch, 0, { count * kBytes, kBytes }, { count, ic_ },
                    nullptr);
            fill_(result, count, const_cast<float *>(&zero));
            for (int64_t channel = 0; channel < ic_; ++channel) {
                multiply_add_(scratch, channel * count * kBytes, kBytes, detail::BufferData(inputs[1]),
                              channel * kBytes, kBytes, result, 0, kBytes, count, 1, count);
            }
            add_(result, 0, kBytes, detail::BufferData(inputs[2]), 0, kBytes, result, 0, kBytes, count, 1, count);
            clip_(result, 0, kBytes, result, 0, kBytes, count, &clip);
            if (output_layout_.Compact()) {
                spe_memcpy(static_cast<uint8_t *>(detail::BufferData(outputs[0])) + position * kBytes, result,
                           count * kBytes);
            } else {
                for (int64_t row = 0; row < count; ++row) {
                    spe_memcpy(
                        static_cast<uint8_t *>(detail::BufferData(outputs[0])) + output_layout_.Offset(position + row),
                        result + row * kBytes, kBytes);
                }
            }
            position += count;
        }
    }

  private:
    static constexpr int64_t     kBytes = sizeof(float);
    const ConvKernelConfig       config_;
    const std::string            kind_, format_, padding_;
    const core::SpineDims        logical_weight_;
    std::vector<bool>            constant_;
    detail::AlgorithmEpilogue    epilogue_;
    int64_t                      ic_{};
    sk::spe_permute_function_def permute_, permute_safe_;
    sk::spe_binary_function_def  multiply_add_, add_;
    sk::spe_unary_function_def   clip_;
    sk::spe_fill_n_function_def  fill_;

    TensorLayout input_layout_, output_layout_;
    int64_t      workers_{}, m_{ 0 }, tile_{ 1 }, cn_bytes_{ 0 }, worker_bytes_{ 0 };
};

class SpineConvMmt4dDispatch final : public ComputeDispatch {
  public:
    SpineConvMmt4dDispatch(const OperatorItem &                 item,
                           const std::vector<SpineTensorInfo> & inputs,
                           const SpineTensorInfo &              output,
                           const NativeKernelOptions &          options) :
        config_(detail::AlgorithmConvConfig(item)),
        packed_(config_, inputs, output, detail::PackedMatrixLayout::Source::Convolution),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")),
        quantized_(inputs[0].dtype == core::dtype::kInt8),
        core_arch_id_(SpineArchInfoDef{ options.arch }.fields.core_arch_id) {
        if (quantized_ && config_.perm_inner) {
            SPINE_THROW_INVALID_ARGUMENT("native dense algorithm dtype/packing mismatch");
        }
        const bool dequant = quantized_ && detail::IsDenseDequant(item.GetIntAttribute("epilogue"));
        epilogue_.Initialize(item, inputs, output.shape.back(), config_.groups, config_.nb, dequant);
        if (!detail::ValidDenseConvPad(inputs[0], inputs[5], epilogue_.flags, Multiply(packed_.kc, config_.kb))) {
            SPINE_THROW_INVALID_ARGUMENT("Conv MMT4D pad requires an aligned K row or an INT8 DEQUANT scalar");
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
        im2col_ = sk::get_spe_im2col_function(options.arch, packed_.bytes, config_.kernel.size());
        physical_im2col_.Initialize(inputs[0].dtype, options.arch, config_);
        if ((epilogue_.residual_add ? !matrix_add_kernel_ : !matrix_kernel_) || !pack_ || !im2col_) {
            SPINE_THROW_INVALID_ARGUMENT("native Conv MMT4D artifact unavailable");
        }
        kchunk_1x1_ = detail::SelectMmt4dKChunkKernels(options.arch, inputs[0].dtype, output.dtype, config_.mb,
                                                       config_.nb, config_.kb, config_.perm_inner, epilogue_.flags, 0,
                                                       epilogue_.residual_add);
        const int spatial_rank = static_cast<int>(config_.kernel.size());
        if (spatial_rank >= 1 && spatial_rank <= 3) {
            kchunk_im2col_ = detail::SelectMmt4dKChunkKernels(options.arch, inputs[0].dtype, output.dtype, config_.mb,
                                                              config_.nb, config_.kb, config_.perm_inner,
                                                              epilogue_.flags, spatial_rank, epilogue_.residual_add);
        }
    }

    std::string_view Name() const override {
        return epilogue_.residual_add ? (quantized_ ? "conv_nd_mmt4d_int8_with_binary" : "conv_nd_mmt4d_with_binary") :
               quantized_             ? "conv_nd_mmt4d_int8" :
                                        "conv_nd_mmt4d";
    }

    size_t WorkspaceBytes() const override {
        const int64_t shared_prefix = Add(im2col_bytes_, schedule_.partials_bytes);
        return static_cast<size_t>(Add(shared_prefix, Multiply(worker_bytes_, schedule_.workers)));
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
        auto next_config = detail::AlgorithmConfigForShape(item, inputs.at(0));
        if (padding_algorithm_ != item.GetStringAttribute("padding_algorithm", "EXPLICIT") ||
            !detail::SameAlgorithmConfig(config_, next_config, detail::AlgorithmRuntimePadding(item)) ||
            item.GetIntAttribute("epilogue") != epilogue_.flags || inputs[0].shape.size() != packed_.rank ||
            output.shape.size() != packed_.rank || inputs[0].shape.back() != packed_.ic ||
            output.shape.back() != packed_.oc) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense redispatch changes immutable selection");
        }
        epilogue_.CheckPreparedOperands(inputs, output);
        epilogue_.CheckRuntimeDequantLayouts(item, inputs);
        paddings_ = std::move(next_config.paddings);
        TensorBytes(inputs[0]);
        TensorBytes(output);
        if (epilogue_.residual_add) {
            TensorBytes(inputs[9]);
        }
        const auto rank = config_.kernel.size();
        if (inputs[0].shape[0] != output.shape[0]) {
            SPINE_THROW_INVALID_ARGUMENT("packed Conv activation rank/batch mismatch");
        }
        in_spatial_  = { inputs[0].shape.begin() + 1, inputs[0].shape.end() - 1 };
        out_spatial_ = { output.shape.begin() + 1, output.shape.end() - 1 };
        for (size_t d = 0; d < rank; ++d) {
            const auto padded   = Add(Add(in_spatial_[d], paddings_[d]), paddings_[d + rank]);
            const auto extent   = Add(Multiply(config_.kernel[d] - 1, config_.dilations[d]), 1);
            const auto expected = padded < extent ? 0 : (padded - extent) / config_.strides[d] + 1;
            if (out_spatial_[d] != expected) {
                SPINE_THROW_INVALID_ARGUMENT("packed Conv output shape mismatch");
            }
        }
        output_m_ = detail::Product(out_spatial_);
        m_        = Multiply(output.shape[0], output_m_);
        with_im2col_ =
            (detail::Product(config_.kernel) != 1 ||
             !std::all_of(config_.strides.begin(), config_.strides.end(), [](int64_t v) { return v == 1; }) ||
             !std::all_of(paddings_.begin(), paddings_.end(), [](int64_t v) { return v == 0; }));
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        if (epilogue_.residual_add) {
            residual_layout_ = detail::Layout(inputs[9]);
        }
        const bool   residual_compact    = !epilogue_.residual_add || residual_layout_.Compact();
        const bool   allow_a_cache       = input_layout_.Compact() && output_layout_.Compact() && residual_compact;
        const auto & active_kchunk       = with_im2col_ ? kchunk_im2col_ : kchunk_1x1_;
        const bool   channels_contiguous = input_layout_.strides.back() == packed_.bytes;
        const bool   can_k_block         = active_kchunk.available && m_ > 0 && packed_.k > config_.kb &&
                                 (!with_im2col_ || (config_.kernel.size() >= 1 && config_.kernel.size() <= 3 &&
                                                    channels_contiguous && packed_.icg >= config_.kb));
        const bool uniform_splitk_m = output_layout_.Compact() && residual_compact &&
                                      (!with_im2col_ || output.shape[0] == 1 || (output_m_ % config_.mb) == 0);

        detail::DenseKChunkConfig k_cfg;
        k_cfg.allow_seq_k             = can_k_block;
        k_cfg.allow_split_k           = can_k_block && options.workers > 1 && config_.groups == 1 && uniform_splitk_m;
        k_cfg.allow_tiled_split_k     = k_cfg.allow_split_k;
        k_cfg.fused_im2col_kslice     = can_k_block && with_im2col_;
        k_cfg.acc_tile_bytes          = active_kchunk.acc_tile_bytes;
        k_cfg.split_k_partials_budget = 4 * 1024 * 1024;

        schedule_ = detail::MakeDenseSchedule(
            m_, packed_.n, packed_.k, config_.groups, packed_.bytes,
            [&](int64_t, int64_t) { return epilogue_.MetadataBytes(); }, with_im2col_, config_, options,
            /*allow_shared_packed_a=*/false,
            /*allow_a_cache=*/allow_a_cache, k_cfg);

        if (schedule_.k_mode != detail::DenseKMode::None) {
            // Fused K-Slice / 1x1 K-blocking uses zero full-matrix im2col DDR workspace.
            im2col_placement_       = detail::ConvIm2colPlacement::None;
            im2col_bytes_           = 0;
            stage_offset_           = schedule_.worker_bytes;
            const int64_t stage_k   = std::min(packed_.k, schedule_.k_tile);
            stage_bytes_            = (!with_im2col_ && !input_layout_.Compact()) ?
                                          Align(Multiply(Multiply(schedule_.m_tile, stage_k), packed_.bytes)) :
                                          0;
            const bool alias_direct = !with_im2col_ && detail::IsPackRowStrideAliasing(
                                                           input_layout_.RowStride(), packed_.bytes, schedule_.m_tile,
                                                           config_.mb, packed_.bytes, core_arch_id_);
            const bool alias_staged =
                stage_bytes_ > 0 &&
                detail::IsPackRowStrideAliasing(Multiply(stage_k, packed_.bytes), packed_.bytes, schedule_.m_tile,
                                                config_.mb, packed_.bytes, core_arch_id_);
            alias_stage_offset_ = Add(stage_offset_, stage_bytes_);
            alias_stage_bytes_  = detail::PackAliasStageBytes(config_.mb, alias_direct || alias_staged);
            worker_bytes_       = Add(alias_stage_offset_, alias_stage_bytes_);
        } else {
            im2col_placement_  = detail::SelectConvIm2colPlacement(schedule_, with_im2col_);
            im2col_bytes_      = im2col_placement_ == detail::ConvIm2colPlacement::OutLoop ?
                                     Align(Multiply(Multiply(Multiply(config_.groups, m_), packed_.k), packed_.bytes)) :
                                     0;
            schedule_.a_offset = (im2col_placement_ == detail::ConvIm2colPlacement::InLoop ||
                                  (!with_im2col_ && !input_layout_.Compact())) ?
                                     Align(Multiply(Multiply(schedule_.m_tile, packed_.k), packed_.bytes)) :
                                     0;
            if (!allow_a_cache) {
                schedule_.a_cache_bytes = 0;
            }
            if (m_) {
                schedule_.bias_offset     = Add(schedule_.a_offset, schedule_.a_bytes);
                schedule_.a_cache_offset  = Add(schedule_.bias_offset, schedule_.bias_bytes);
                schedule_.worker_bytes    = Align(Add(schedule_.a_cache_offset, schedule_.a_cache_bytes));
                schedule_.workspace_bytes = Multiply(schedule_.worker_bytes, options.workers);
            }
            stage_offset_       = 0;
            stage_bytes_        = 0;
            const int64_t k_row = Multiply(packed_.k, packed_.bytes);
            const bool    alias = detail::IsPackRowStrideAliasing(k_row, packed_.bytes, schedule_.m_tile, config_.mb,
                                                                  packed_.bytes, core_arch_id_) ||
                               (!with_im2col_ && detail::IsPackRowStrideAliasing(
                                                     input_layout_.RowStride(), packed_.bytes, schedule_.m_tile,
                                                     config_.mb, packed_.bytes, core_arch_id_));
            alias_stage_offset_ = schedule_.worker_bytes;
            alias_stage_bytes_  = detail::PackAliasStageBytes(config_.mb, alias);
            worker_bytes_       = Add(alias_stage_offset_, alias_stage_bytes_);
        }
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
        if (!m_) {
            return;
        }
        if ((input_layout_.count && !detail::BufferData(inputs[0])) || !detail::BufferData(inputs[1]) ||
            !detail::BufferData(outputs[0]) || !workspace || !detail::BufferData(inputs[5]) ||
            (epilogue_.residual_add && !detail::BufferData(inputs[9]))) {
            SPINE_THROW_INVALID_ARGUMENT("missing prepared Conv MMT4D buffers");
        }
        // K-blocked execution paths (Fused K-Slice 2D & 1x1 SeqK / SplitK).
        if (schedule_.k_mode != detail::DenseKMode::None) {
            if (schedule_.k_mode == detail::DenseKMode::SplitK) {
                RunSplitK(inputs, outputs, workspace, worker_id, worker_num, context);
            } else {
                const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
                if (range.m_begin < range.m_end && range.n_begin < range.n_end && range.group_begin < config_.groups) {
                    RunSeqK(inputs, outputs, workspace, worker_id, context, range.group_begin, range.group_step,
                            range.m_begin, range.m_end, range.n_begin, range.n_end);
                }
            }
            return;
        }
        auto * im2col_matrix = static_cast<uint8_t *>(workspace);
        if (im2col_placement_ == detail::ConvIm2colPlacement::OutLoop) {
            SPINE_EXPECT(context || worker_num == 1, "parallel outloop im2col requires a runtime barrier");
            // Scalar/RVV im2col writes every logical K element, including pad.
            // Packed KB/M tails are initialized separately by pack_ below.
            detail::ForEachConvIm2colSegment(config_.groups, m_, output_m_, worker_id, worker_num,
                                             [&](int64_t group, int64_t image, int64_t row, int64_t count) {
                                                 auto * destination =
                                                     im2col_matrix +
                                                     (group * m_ + image * output_m_ + row) * packed_.k * packed_.bytes;
                                                 GenerateIm2col(inputs, image, group, row, count, destination);
                                             });
            if (context) {
                SPINE_EXPECT(context->sync() == spert::Status::Ok, "outloop im2col synchronization failed");
            }
        }
        // Producer participation is independent of the M/N/group GEMM partition.
        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.m_begin == range.m_end || range.n_begin == range.n_end || range.group_begin >= config_.groups) {
            return;
        }
        auto *     scratch = im2col_matrix + im2col_bytes_ + worker_id * worker_bytes_;
        auto *     shared  = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool tcm     = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        auto * a = tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
        auto * b_tcm = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
        for (int64_t g = range.group_begin; g < config_.groups; g += range.group_step) {
            auto * metadata = tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                      scratch + schedule_.bias_offset;
            epilogue_.CopyGroup(metadata, g, inputs);
            int64_t previous_m = -1, previous_n = -1;
            auto    tile = [&](int64_t mi, int64_t ni) {
                auto rows = std::min(schedule_.m_tile, output_layout_.RowRun(mi, range.m_end));
                if (epilogue_.residual_add) {
                    rows = std::min(rows, residual_layout_.RowRun(mi, range.m_end));
                }
                auto       linear_m     = mi;
                const auto cols         = std::min(schedule_.n_tile, range.n_end - ni);
                const auto packed_bytes = Multiply(CeilDivide(rows, config_.mb), packed_.a_row);
                if (mi != previous_m) {
                    auto * cache = schedule_.a_cache_bytes ?
                                          scratch + schedule_.a_cache_offset +
                                           ((mi - range.m_begin) / schedule_.m_tile) * schedule_.a_bytes :
                                          nullptr;
                    if (schedule_.a_cache_bytes && schedule_.order == detail::DenseLoopOrder::NM &&
                        ni != range.n_begin) {
                        spe_memcpy(a, cache, packed_bytes);
                    } else {
                        const void * source = nullptr;
                        int64_t      offset = 0, stride = packed_.k * packed_.bytes;
                        if (im2col_placement_ == detail::ConvIm2colPlacement::OutLoop) {
                            source = im2col_matrix;
                            offset = (g * m_ + linear_m) * packed_.k * packed_.bytes;
                        } else if (im2col_placement_ == detail::ConvIm2colPlacement::InLoop) {
                            for (int64_t done = 0; done < rows;) {
                                const auto image = (linear_m + done) / output_m_;
                                const auto start = (linear_m + done) % output_m_;
                                const auto count = std::min(rows - done, output_m_ - start);
                                GenerateIm2col(inputs, image, g, start, count,
                                                  scratch + done * packed_.k * packed_.bytes);
                                done += count;
                            }
                            source = scratch;
                        } else {
                            // Only the no-im2col path addresses the input here.
                            // A pad-only empty input has no reachable address.
                            const auto * x = static_cast<const uint8_t *>(detail::BufferData(inputs[0])) +
                                             g * packed_.icg * packed_.bytes;
                            source = x;
                            offset = input_layout_.Offset(linear_m * packed_.ic);
                            stride = input_layout_.RowStride();
                            if (input_layout_.RowRun(linear_m, linear_m + rows) < rows) {
                                for (int64_t row = 0; row < rows; ++row) {
                                    spe_memcpy(scratch + row * packed_.k * packed_.bytes,
                                                  x + input_layout_.Offset((linear_m + row) * packed_.ic),
                                                  packed_.k * packed_.bytes);
                                }
                                source = scratch;
                                offset = 0;
                                stride = packed_.k * packed_.bytes;
                            }
                        }
                        detail::PackAliasSafe(pack_, source, offset, stride, packed_.bytes, a, 0, packed_.a_row,
                                                 packed_.a_block, rows, packed_.k, config_.mb, config_.kb, packed_.bytes,
                                                 detail::BufferData(inputs[5]), core_arch_id_,
                                                 scratch + alias_stage_offset_, static_cast<size_t>(alias_stage_bytes_));
                        if (schedule_.a_cache_bytes) {
                            spe_memcpy(cache, a, packed_bytes);
                        }
                    }
                    previous_m = mi;
                }
                auto * b = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(inputs[1]))) +
                           g * packed_.b_group + (ni / config_.nb) * packed_.b_row;
                if (b_tcm) {
                    if (ni != previous_n) {
                        spe_memcpy(b_tcm, b, CeilDivide(cols, config_.nb) * packed_.b_row);
                    }
                    b = b_tcm;
                }
                previous_n = ni;
                auto ep    = epilogue_.Bind(inputs, ni, config_.nb, metadata);
                if (epilogue_.residual_add) {
                    matrix_add_kernel_(a, 0, { packed_.a_row, packed_.a_block }, b, 0,
                                          { packed_.b_row, packed_.b_block }, detail::BufferData(inputs[9]),
                                          residual_layout_.Offset(linear_m * packed_.oc + g * packed_.n + ni),
                                          { config_.mb * residual_layout_.RowStride(), residual_layout_.RowStride() },
                                          detail::BufferData(outputs[0]),
                                          output_layout_.Offset(linear_m * packed_.oc + g * packed_.n + ni),
                                          { config_.mb * output_layout_.RowStride(), output_layout_.RowStride() }, rows,
                                          cols, packed_.k, 0, 0, &ep);
                } else {
                    matrix_kernel_(a, 0, { packed_.a_row, packed_.a_block }, b, 0, { packed_.b_row, packed_.b_block },
                                      detail::BufferData(outputs[0]),
                                      output_layout_.Offset(linear_m * packed_.oc + g * packed_.n + ni),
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
    }

  private:
    void PackConvAChunk(const std::vector<DLTensor *> & inputs,
                        uint8_t *                       scratch,
                        int64_t                         group,
                        int64_t                         linear_m,
                        int64_t                         rows,
                        int64_t                         k_begin,
                        int64_t                         k_valid,
                        uint8_t *                       dst,
                        int64_t                         dst_row_stride) const {
        if (with_im2col_) {
            const int64_t image        = linear_m / output_m_;
            const int64_t row_in_image = linear_m % output_m_;
            const void *  data_im      = input_layout_.count ?
                                             static_cast<const uint8_t *>(detail::BufferData(inputs[0])) +
                                           image * input_layout_.strides[0] + group * packed_.icg * packed_.bytes :
                                             nullptr;
            const size_t  spatial_rank = config_.kernel.size();
            if (spatial_rank == 1) {
                const std::array<int64_t, 2> i_size =
                    input_layout_.count ? std::array<int64_t, 2>{ 1, in_spatial_[0] } : std::array<int64_t, 2>{ 0, 0 };
                const std::array<int64_t, 2> i_stride = input_layout_.count ?
                                                            std::array<int64_t, 2>{ 0, input_layout_.strides[1] } :
                                                            std::array<int64_t, 2>{ 0, 0 };
                kchunk_im2col_.im2col_pack(data_im, i_stride, dst, { dst_row_stride, packed_.a_block }, i_size,
                                           { 1, out_spatial_[0] }, row_in_image, rows, 1, config_.kernel[0], 1,
                                           config_.strides[0], 1, config_.dilations[0], 0, paddings_[0], packed_.icg,
                                           k_begin, k_valid, detail::BufferData(inputs[5]));
            } else if (spatial_rank == 2) {
                const std::array<int64_t, 2> i_size = input_layout_.count ?
                                                          std::array<int64_t, 2>{ in_spatial_[0], in_spatial_[1] } :
                                                          std::array<int64_t, 2>{ 0, 0 };
                const std::array<int64_t, 2> i_stride =
                    input_layout_.count ? std::array<int64_t, 2>{ input_layout_.strides[1], input_layout_.strides[2] } :
                                          std::array<int64_t, 2>{ 0, 0 };
                kchunk_im2col_.im2col_pack(data_im, i_stride, dst, { dst_row_stride, packed_.a_block }, i_size,
                                           { out_spatial_[0], out_spatial_[1] }, row_in_image, rows, config_.kernel[0],
                                           config_.kernel[1], config_.strides[0], config_.strides[1],
                                           config_.dilations[0], config_.dilations[1], paddings_[0], paddings_[1],
                                           packed_.icg, k_begin, k_valid, detail::BufferData(inputs[5]));
            } else {
                const std::array<int64_t, 3> i_size =
                    input_layout_.count ? std::array<int64_t, 3>{ in_spatial_[0], in_spatial_[1], in_spatial_[2] } :
                                          std::array<int64_t, 3>{ 0, 0, 0 };
                const std::array<int64_t, 3> i_stride =
                    input_layout_.count ? std::array<int64_t, 3>{ input_layout_.strides[1], input_layout_.strides[2],
                                                                  input_layout_.strides[3] } :
                                          std::array<int64_t, 3>{ 0, 0, 0 };
                kchunk_im2col_.im2col_pack_3d(data_im, i_stride, dst, { dst_row_stride, packed_.a_block }, i_size,
                                              { out_spatial_[0], out_spatial_[1], out_spatial_[2] }, row_in_image, rows,
                                              { config_.kernel[0], config_.kernel[1], config_.kernel[2] },
                                              { config_.strides[0], config_.strides[1], config_.strides[2] },
                                              { config_.dilations[0], config_.dilations[1], config_.dilations[2] },
                                              { paddings_[0], paddings_[1], paddings_[2] }, packed_.icg, k_begin,
                                              k_valid, detail::BufferData(inputs[5]));
            }
            return;
        }
        // 1x1 s1 p0: direct K-slice pack from NHWC (with PR0 alias protection).
        const auto * x =
            static_cast<const uint8_t *>(detail::BufferData(inputs[0])) + group * packed_.icg * packed_.bytes;
        const void * source = x;
        int64_t      offset = input_layout_.Offset(linear_m * packed_.ic) + k_begin * packed_.bytes;
        int64_t      stride = input_layout_.RowStride();
        if (input_layout_.RowRun(linear_m, linear_m + rows) < rows) {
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
        detail::PackAliasSafe(pack_, source, offset, stride, packed_.bytes, dst, 0, dst_row_stride, packed_.a_block,
                              rows, k_valid, config_.mb, config_.kb, packed_.bytes, detail::BufferData(inputs[5]),
                              core_arch_id_, scratch + alias_stage_offset_, static_cast<size_t>(alias_stage_bytes_));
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
        const auto &  kc_kern       = with_im2col_ ? kchunk_im2col_ : kchunk_1x1_;
        const int64_t shared_prefix = Add(im2col_bytes_, schedule_.partials_bytes);
        auto *        scratch       = static_cast<uint8_t *>(workspace) + shared_prefix + worker_id * worker_bytes_;
        auto *        shared        = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool    tcm = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        auto *        a_buf =
            tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
        auto * b_tcm = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
        auto * acc_buf =
            tcm && schedule_.tcm.acc_offset >= 0 ? shared + schedule_.tcm.acc_offset : scratch + schedule_.acc_offset;
        auto * metadata = tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                  scratch + schedule_.bias_offset;

        const auto *  b_root     = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        const int64_t tile_bytes = schedule_.acc_tile_bytes;

        for (int64_t g = group_begin; g < config_.groups; g += group_step) {
            epilogue_.CopyGroup(metadata, g, inputs);
            for (int64_t mi = m_begin; mi < m_end;) {
                int64_t rows = std::min(schedule_.m_tile, output_layout_.RowRun(mi, m_end));
                if (epilogue_.residual_add) {
                    rows = std::min(rows, residual_layout_.RowRun(mi, m_end));
                }
                if (with_im2col_) {
                    rows = std::min(rows, output_m_ - (mi % output_m_));
                }
                for (int64_t ni = n_begin; ni < n_end; ni += schedule_.n_tile) {
                    const int64_t                cols       = std::min(schedule_.n_tile, n_end - ni);
                    const int64_t                n_panels   = CeilDivide(cols, config_.nb);
                    const std::array<int64_t, 2> acc_stride = { n_panels * tile_bytes, tile_bytes };
                    const auto * b_n_base = b_root + g * packed_.b_group + (ni / config_.nb) * packed_.b_row;

                    for (int64_t k_begin = 0; k_begin < packed_.k; k_begin += schedule_.k_tile) {
                        const int64_t k_valid     = std::min(schedule_.k_tile, packed_.k - k_begin);
                        const int64_t kc_local    = CeilDivide(k_valid, config_.kb);
                        const int64_t a_row_local = kc_local * packed_.a_block;
                        const int64_t b_row_local = kc_local * packed_.b_block;
                        const int64_t b_chunk_off = (k_begin / config_.kb) * packed_.b_block;

                        PackConvAChunk(inputs, scratch, g, mi, rows, k_begin, k_valid, a_buf, a_row_local);
                        const uint8_t * b_ptr    = b_n_base + b_chunk_off;
                        int64_t         b_stride = packed_.b_row;
                        if (b_tcm) {
                            detail::CopyPackedBChunk(b_tcm, b_n_base, n_panels, packed_.b_row, b_chunk_off,
                                                     b_row_local);
                            b_ptr    = b_tcm;
                            b_stride = b_row_local;
                        }
                        kc_kern.mmt4d_acc(a_buf, { a_row_local, packed_.a_block }, b_ptr, { b_stride, packed_.b_block },
                                          acc_buf, acc_stride, rows, cols, kc_local, k_begin == 0);
                    }
                    auto                         ep       = epilogue_.Bind(inputs, ni, config_.nb, metadata);
                    const int64_t                elem_idx = mi * packed_.oc + g * packed_.n + ni;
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
                    kc_kern.finalize(acc_buf, acc_stride, 0, 1, rhs_ptr, rhs_str, out_ptr, out_str, rows, cols, 0, 0,
                                     &ep);
                }
                mi += rows;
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
            const int64_t n_blocks = CeilDivide(packed_.n, config_.nb);
            int64_t       m_begin = 0, m_end = m_, n_begin = 0, n_end = packed_.n;
            if (m_blocks >= n_blocks) {
                m_begin = std::min(detail::PartitionStart(m_blocks, worker_id, worker_num) * config_.mb, m_);
                m_end   = std::min(detail::PartitionStart(m_blocks, worker_id + 1, worker_num) * config_.mb, m_);
            } else {
                n_begin = std::min(detail::PartitionStart(n_blocks, worker_id, worker_num) * config_.nb, packed_.n);
                n_end   = std::min(detail::PartitionStart(n_blocks, worker_id + 1, worker_num) * config_.nb, packed_.n);
            }
            if (m_begin < m_end && n_begin < n_end) {
                RunSeqK(inputs, outputs, workspace, worker_id, nullptr, 0, 1, m_begin, m_end, n_begin, n_end);
            }
            return;
        }

        const auto &  kc_kern       = with_im2col_ ? kchunk_im2col_ : kchunk_1x1_;
        auto *        partials_base = static_cast<uint8_t *>(workspace) + im2col_bytes_;
        const int64_t shared_prefix = Add(im2col_bytes_, schedule_.partials_bytes);
        auto *        scratch       = static_cast<uint8_t *>(workspace) + shared_prefix + worker_id * worker_bytes_;

        const int64_t                tile_bytes     = schedule_.acc_tile_bytes;
        const auto *                 b_root         = static_cast<const uint8_t *>(detail::BufferData(inputs[1]));
        const int64_t                out_row_stride = output_layout_.RowStride();
        const std::array<int64_t, 2> out_str        = { config_.mb * out_row_stride, out_row_stride };
        const std::array<int64_t, 2> rhs_str =
            epilogue_.residual_add ?
                std::array<int64_t, 2>{ config_.mb * residual_layout_.RowStride(), residual_layout_.RowStride() } :
                std::array<int64_t, 2>{ 0, 0 };
        const auto * rhs_root =
            epilogue_.residual_add ? static_cast<const uint8_t *>(detail::BufferData(inputs[9])) : nullptr;
        auto * out_root = static_cast<uint8_t *>(detail::BufferData(outputs[0]));

        const int64_t m_step    = schedule_.m_macro > 0 ? schedule_.m_macro : m_;
        const int64_t n_step    = schedule_.n_macro > 0 ? schedule_.n_macro : packed_.n;
        int64_t       macro_idx = 0;
        for (int64_t m0 = 0; m0 < m_; m0 += m_step) {
            const int64_t m1       = std::min(m0 + m_step, m_);
            const int64_t macro_mc = CeilDivide(m1 - m0, config_.mb);
            for (int64_t n0 = 0; n0 < packed_.n; n0 += n_step, ++macro_idx) {
                const int64_t n1           = std::min(n0 + n_step, packed_.n);
                const int64_t macro_nc     = CeilDivide(n1 - n0, config_.nb);
                auto *        cur_partials = partials_base + (macro_idx & 1) * schedule_.partials_buf_stride;
                const std::array<int64_t, 2> macro_acc_stride = { macro_nc * tile_bytes, tile_bytes };

                // Re-acquire thread-local shared_buffer() at Phase 1 entry (safe across prior sync()).
                auto *     shared = static_cast<uint8_t *>(context->shared_buffer().data);
                const bool tcm    = detail::CanUseDenseTcm(schedule_.tcm, shared, context->shared_buffer().size);
                auto *     a_buf =
                    tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
                auto * b_tcm   = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
                auto * acc_tcm = tcm && schedule_.tcm.acc_offset >= 0 ? shared + schedule_.tcm.acc_offset : nullptr;

                // Phase 1: Parallel K-split accumulation into cur_partials[k_tid].
                const auto range = detail::GetDenseMacroWorkerRange(schedule_, worker_id, m0, m1, n0, n1);
                if (range.group_begin < 1 && range.m_begin < range.m_end && range.n_begin < range.n_end &&
                    range.k_begin < range.k_end) {
                    const bool multi_k_chunk = (range.k_end - range.k_begin) > schedule_.k_tile;
                    const bool stage_in_tcm  = multi_k_chunk && acc_tcm != nullptr;
                    for (int64_t mi = range.m_begin; mi < range.m_end;) {
                        int64_t rows = std::min(schedule_.m_tile, range.m_end - mi);
                        if (with_im2col_) {
                            rows = std::min(rows, output_m_ - (mi % output_m_));
                        }
                        const int64_t m_panels = CeilDivide(rows, config_.mb);
                        for (int64_t ni = range.n_begin; ni < range.n_end; ni += schedule_.n_tile) {
                            const int64_t                cols          = std::min(schedule_.n_tile, range.n_end - ni);
                            const int64_t                n_panels      = CeilDivide(cols, config_.nb);
                            const std::array<int64_t, 2> local_acc_str = { n_panels * tile_bytes, tile_bytes };
                            const int64_t                partial_off   = range.k_tid * schedule_.partials_split_stride +
                                                        ((mi - m0) / config_.mb) * macro_acc_stride[0] +
                                                        ((ni - n0) / config_.nb) * tile_bytes;
                            const auto * b_n_base = b_root + (ni / config_.nb) * packed_.b_row;

                            for (int64_t k_begin = range.k_begin; k_begin < range.k_end; k_begin += schedule_.k_tile) {
                                const int64_t k_valid     = std::min(schedule_.k_tile, range.k_end - k_begin);
                                const int64_t kc_local    = CeilDivide(k_valid, config_.kb);
                                const int64_t a_row_local = kc_local * packed_.a_block;
                                const int64_t b_row_local = kc_local * packed_.b_block;
                                const int64_t b_chunk_off = (k_begin / config_.kb) * packed_.b_block;

                                PackConvAChunk(inputs, scratch, 0, mi, rows, k_begin, k_valid, a_buf, a_row_local);
                                const uint8_t * b_ptr    = b_n_base + b_chunk_off;
                                int64_t         b_stride = packed_.b_row;
                                if (b_tcm) {
                                    detail::CopyPackedBChunk(b_tcm, b_n_base, n_panels, packed_.b_row, b_chunk_off,
                                                             b_row_local);
                                    b_ptr    = b_tcm;
                                    b_stride = b_row_local;
                                }
                                if (stage_in_tcm) {
                                    kc_kern.mmt4d_acc(a_buf, { a_row_local, packed_.a_block }, b_ptr,
                                                      { b_stride, packed_.b_block }, acc_tcm, local_acc_str, rows, cols,
                                                      kc_local, k_begin == range.k_begin);
                                } else {
                                    kc_kern.mmt4d_acc(a_buf, { a_row_local, packed_.a_block }, b_ptr,
                                                      { b_stride, packed_.b_block }, cur_partials + partial_off,
                                                      macro_acc_stride, rows, cols, kc_local, k_begin == range.k_begin);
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
                        mi += rows;
                    }
                }

                // P0-7: ALL worker_num threads unconditionally enter the barrier before Phase 2.
                SPINE_EXPECT(context->sync() == spert::Status::Ok, "Conv MMT4D SplitK synchronization failed");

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
                        const int64_t elem_idx = mi * packed_.oc + ni;
                        const void *  rhs_ptr  = rhs_root ? (rhs_root + residual_layout_.Offset(elem_idx)) : nullptr;
                        auto          ep       = epilogue_.Bind(inputs, ni, config_.nb, metadata);
                        kc_kern.finalize(cur_partials + lmc * macro_acc_stride[0] + lnc * tile_bytes, macro_acc_stride,
                                         schedule_.partials_split_stride, schedule_.split_k, rhs_ptr, rhs_str,
                                         out_root + output_layout_.Offset(elem_idx), out_str, rows, cols, 0, 0, &ep);
                    }
                }
            }
        }
    }

    void GenerateIm2col(const std::vector<DLTensor *> & inputs,
                        int64_t                         image,
                        int64_t                         group,
                        int64_t                         row,
                        int64_t                         count,
                        void *                          destination) const {
        if (!input_layout_.count) {
            // Empty spatial input contributes only the scalar pad value. Do
            // not offset either a null input or its padding-row fallback by
            // image/group coordinates that have no physical storage.
            const auto elements = Multiply(count, packed_.k);
            auto *     pad      = detail::BufferData(inputs[5]);
            switch (packed_.bytes) {
                case 1:
                    spe_fill_n<1>(destination, elements, pad);
                    break;
                case 2:
                    spe_fill_n<2>(destination, elements, pad);
                    break;
                case 4:
                    spe_fill_n<4>(destination, elements, pad);
                    break;
                default:
                    SPINE_THROW_INVALID_ARGUMENT("unsupported im2col padding element width");
            }
            return;
        }
        auto * source = static_cast<uint8_t *>(detail::BufferData(inputs[0])) + image * input_layout_.strides[0] +
                        group * packed_.icg * packed_.bytes;
        if (config_.kernel.size() != 2 && input_layout_.Compact()) {
            im2col_(source, packed_.icg, packed_.ic, in_spatial_.data(), out_spatial_.data(), config_.kernel.data(),
                    config_.strides.data(), config_.dilations.data(), paddings_.data(), config_.kernel.size(), row,
                    count, destination, detail::BufferData(inputs[5]));
        } else {
            physical_im2col_.Run(source, input_layout_, out_spatial_, config_, paddings_, packed_.icg, row, count,
                                 destination, detail::BufferData(inputs[5]), quantized_ && epilogue_.HasScalarPad());
        }
    }

    const ConvKernelConfig                         config_;
    const detail::PackedMatrixLayout               packed_;
    const std::string                              padding_algorithm_;
    const bool                                     quantized_;
    const SpineCoreArchID                          core_arch_id_;
    detail::AlgorithmEpilogue                      epilogue_;
    sk::spe_mmt4d_function_def                     matrix_kernel_;
    sk::spe_mmt4d_add_function_def                 matrix_add_kernel_;
    sk::spe_pack_function_def                      pack_;
    detail::StridedIm2col                          physical_im2col_;
    decltype(sk::get_spe_im2col_function(0, 1, 2)) im2col_;
    detail::DenseKChunkKernels                     kchunk_1x1_, kchunk_im2col_;

    TensorLayout                input_layout_, output_layout_, residual_layout_;
    detail::DenseSchedule       schedule_;
    int64_t                     worker_bytes_{ 0 };
    int64_t                     stage_offset_{ 0 }, stage_bytes_{ 0 };
    int64_t                     alias_stage_offset_{ 0 }, alias_stage_bytes_{ 0 };
    bool                        with_im2col_{ false };
    detail::ConvIm2colPlacement im2col_placement_{ detail::ConvIm2colPlacement::None };
    int64_t                     im2col_bytes_{ 0 }, m_{ 0 }, output_m_{ 0 };
    core::SpineDims             in_spatial_, out_spatial_, paddings_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateConvMmt4dDispatch(const OperatorItem &                 item,
                                                         const std::vector<SpineTensorInfo> & inputs,
                                                         const SpineTensorInfo &              output,
                                                         const NativeKernelOptions &          options) {
    if (item.GetIntAttribute("nb") == 1) {
        SPINE_EXPECT(inputs.size() == 9 && inputs[0].dtype == core::dtype::kFloat32 &&
                         inputs[1].dtype == core::dtype::kFloat32 && output.dtype == core::dtype::kFloat32,
                     "native Conv reduction requires FP32 data");
        for (size_t slot : { size_t(3), size_t(4) }) {
            SPINE_EXPECT(!item.HasInput(slot) ||
                             (inputs[slot].dtype == core::dtype::kFloat32 && detail::Product(inputs[slot].shape) == 1),
                         "native Conv reduction clip bound must be an FP32 scalar");
        }
        return std::make_unique<SpineConvReductionDispatch>(item, inputs, output, options);
    }
    detail::ValidatePackedDenseTypes(item, inputs, output);
    return std::make_unique<SpineConvMmt4dDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
