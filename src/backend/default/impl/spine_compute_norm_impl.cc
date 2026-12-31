// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_normalization_rows.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/layer_norm_utils.h"
#include "spe_kernel_artifacts.h"

namespace spacemit::operator_impl {
namespace {
namespace sk        = mlir::speir::spekernel;
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

enum class NormKind { kLayer, kRms, kSimplified, kSkipSimplified, kInstance, kGroup };

struct NormDefaults {
    static constexpr size_t  gamma = 1, bias = 2, base_slots = 2, data_count = 1;
    static constexpr bool    spatial = false, has_bias = false;
    static constexpr int64_t output_bits = 1;
    static constexpr float   epsilon     = 1e-5f;
};
template <NormKind> struct NormPolicy;

template <> struct NormPolicy<NormKind::kLayer> : NormDefaults {
    static constexpr const char *name = "layernorm", *int8_name = "layernorm_int8", *op = "pd_op.layer_norm";
    static constexpr size_t      base_slots = 3;
    static constexpr bool        has_bias   = true;
};

template <> struct NormPolicy<NormKind::kRms> : NormDefaults {
    static constexpr const char *name = "rms_norm", *int8_name = "rms_norm_int8", *op = "pd_op.rms_norm";
};

template <> struct NormPolicy<NormKind::kSimplified> : NormDefaults {
    static constexpr const char *name = "simplified_layer_norm", *int8_name = "simplified_layer_norm_int8",
                                *op      = "pd_op.simplified_layer_norm";
    static constexpr int64_t output_bits = 3;
};

template <> struct NormPolicy<NormKind::kSkipSimplified> : NormDefaults {
    static constexpr const char *name = "skip_simplified_layer_norm", *int8_name = "skip_simplified_layer_norm_int8",
                                *op = "pd_op.skip_simplified_layer_norm";
    static constexpr size_t  gamma = 2, bias = 3, base_slots = 4, data_count = 2;
    static constexpr bool    has_bias    = true;
    static constexpr int64_t output_bits = 15;
    static constexpr float   epsilon     = 1e-12f;
};

template <> struct NormPolicy<NormKind::kInstance> : NormDefaults {
    static constexpr const char *name = "instance_norm", *int8_name = "instance_norm_int8", *op = "pd_op.instance_norm";
    static constexpr size_t      base_slots = 3;
    static constexpr bool        spatial = true, has_bias = true;
};

template <> struct NormPolicy<NormKind::kGroup> : NormDefaults {
    static constexpr const char *name = "group_norm", *int8_name = "group_norm_int8", *op = "pd_op.group_norm";
    static constexpr size_t      base_slots = 3;
    static constexpr bool        spatial = true, has_bias = true;
};

// The adapter is resolved once. It keeps public kernel signatures stable while
// the dispatch shares row movement, Q/DQ, scratch planning and worker scheduling.
struct NormCall {
    void *  input;
    void *  gamma;
    void *  bias;
    void *  skip;
    void *  output;
    void *  residual;
    float * mean;
    float * inverse;
    int64_t rows, columns, input_bytes, output_bytes;
    float   epsilon;
    int64_t input_pitch{ 0 }, output_pitch{ 0 }, input_channel_pitch{ 0 }, output_channel_pitch{ 0 };
};

using NormKernel = void (*)(const NormCall &);

template <NormKind kind, typename I, typename O, bool input_precision, bool rvv> auto NormEntry() {
    if constexpr (kind == NormKind::kLayer) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if constexpr (rvv) {
            return sk::rvv::spe_layernorm_nc<I>;
        }
#endif
        return sk::scalar::spe_layernorm_nc<I>;
    } else if constexpr (kind == NormKind::kRms) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if constexpr (rvv) {
            return sk::rvv::spe_rms_norm_nc<I, O>;
        }
#endif
        return sk::scalar::spe_rms_norm_nc<I, O>;
    } else if constexpr (kind == NormKind::kSimplified) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if constexpr (rvv) {
            return sk::rvv::spe_simplified_layer_norm_nc<I, O>;
        }
#endif
        return sk::scalar::spe_simplified_layer_norm_nc<I, O>;
    } else if constexpr (kind == NormKind::kSkipSimplified) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if constexpr (rvv) {
            return sk::rvv::spe_skip_simplified_layer_norm_nc<I, O>;
        }
#endif
        return sk::scalar::spe_skip_simplified_layer_norm_nc<I, O>;
    } else if constexpr (kind == NormKind::kInstance) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if constexpr (rvv) {
            return ext::rvv::spe_instance_norm_nc<I>;
        }
#endif
        return ext::scalar::spe_instance_norm_nc<I>;
    } else {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if constexpr (rvv) {
            return ext::rvv::spe_group_norm_nc<I, input_precision>;
        }
#endif
        return ext::scalar::spe_group_norm_nc<I, input_precision>;
    }
}

template <NormKind kind, typename I, typename O, bool input_precision, bool rvv>
void InvokeNorm(const NormCall & call) {
    const auto kernel      = NormEntry<kind, I, O, input_precision, rvv>();
    const auto in_pitch    = call.input_pitch ? call.input_pitch : call.columns * call.input_bytes;
    const auto out_pitch   = call.output_pitch ? call.output_pitch : call.columns * call.output_bytes;
    const auto in_channel  = call.input_channel_pitch ? call.input_channel_pitch : call.input_bytes;
    const auto out_channel = call.output_channel_pitch ? call.output_channel_pitch : call.output_bytes;
    if constexpr (kind == NormKind::kLayer) {
        kernel(call.input, 0, in_pitch, in_channel, call.gamma, 0, call.bias, 0, call.output, 0, out_pitch, out_channel,
               call.rows, call.columns, call.epsilon, nullptr);
    } else if constexpr (kind == NormKind::kRms) {
        kernel(call.input, 0, in_pitch, in_channel, call.gamma, call.output, 0, out_pitch, out_channel, call.rows,
               call.columns, call.epsilon);
    } else if constexpr (kind == NormKind::kSimplified) {
        kernel(call.input, 0, in_pitch, in_channel, call.gamma, call.output, 0, out_pitch, out_channel, call.inverse,
               call.rows, call.columns, call.epsilon);
    } else if constexpr (kind == NormKind::kSkipSimplified) {
        kernel(call.input, 0, in_pitch, in_channel, call.gamma, call.skip, call.bias, call.output, 0, out_pitch,
               out_channel, call.residual, call.mean, call.inverse, call.rows, call.columns, call.epsilon);
    } else {
        kernel(call.input, 0, in_pitch, in_channel, call.gamma, call.bias, call.output, 0, out_pitch, out_channel,
               call.rows, call.columns, call.epsilon);
    }
}

template <NormKind kind, typename I, typename O, bool input_precision = false>
NormKernel BindNorm(uint64_t arch, DLDataType input, DLDataType output) {
    const auto dtype = [](DLDataType d) {
        return int(d == core::dtype::kFloat16 ? artifacts::SpeKernelDType::kFloat16 :
                                                artifacts::SpeKernelDType::kFloat32);
    };
    const auto ns = [&] {
        if constexpr (kind == NormKind::kLayer) {
            return artifacts::SelectSpeLayernormNcNs(arch, dtype(input));
        } else if constexpr (kind == NormKind::kRms) {
            return artifacts::SelectSpeRmsNormNcNs(arch, dtype(input), dtype(output));
        } else if constexpr (kind == NormKind::kSimplified) {
            return artifacts::SelectSpeSimplifiedLayerNormNcNs(arch, dtype(input), dtype(output));
        } else if constexpr (kind == NormKind::kSkipSimplified) {
            return artifacts::SelectSpeSkipSimplifiedLayerNormNcNs(arch, dtype(input), dtype(output));
        } else if constexpr (kind == NormKind::kInstance) {
            return artifacts::SelectSpeInstanceNormNcNs(arch, dtype(input));
        } else {
            return artifacts::SelectSpeGroupNormNcNs(arch, dtype(input));
        }
    }();
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (ns.arch == artifacts::SpeKernelArch::kRvv) {
        return InvokeNorm<kind, I, O, input_precision, true>;
    }
#endif
    SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "{} floating kernel unavailable",
                 NormPolicy<kind>::name);
    return InvokeNorm<kind, I, O, input_precision, false>;
}

template <NormKind kind, bool input_precision = false>
NormKernel SelectNorm(uint64_t arch, DLDataType input, DLDataType output) {
    SPINE_EXPECT((input == core::dtype::kFloat16 || input == core::dtype::kFloat32) &&
                     (output == core::dtype::kFloat16 || output == core::dtype::kFloat32),
                 "Normalization floating dtype unsupported");
    if constexpr (kind == NormKind::kRms || kind == NormKind::kSimplified || kind == NormKind::kSkipSimplified) {
        if (input == core::dtype::kFloat16) {
            return output == core::dtype::kFloat16 ?
                       BindNorm<kind, _spe_fp16_, _spe_fp16_, input_precision>(arch, input, output) :
                       BindNorm<kind, _spe_fp16_, float, input_precision>(arch, input, output);
        }
        return output == core::dtype::kFloat16 ?
                   BindNorm<kind, float, _spe_fp16_, input_precision>(arch, input, output) :
                   BindNorm<kind, float, float, input_precision>(arch, input, output);
    } else {
        SPINE_EXPECT(input == output, "Normalization input/output floating dtypes must match");
        return input == core::dtype::kFloat16 ?
                   BindNorm<kind, _spe_fp16_, _spe_fp16_, input_precision>(arch, input, output) :
                   BindNorm<kind, float, float, input_precision>(arch, input, output);
    }
}

struct SpatialCall {
    NormCall row;
    int64_t  spatial, channels, groups;
    void *   workspace;
};

using SpatialKernel = void (*)(const SpatialCall &);

template <NormKind kind, typename T, bool input_precision, bool group_affine, bool rvv>
void InvokeSpatial(const SpatialCall & call) {
    const auto & row    = call.row;
    const auto   kernel = [] {
        if constexpr (kind == NormKind::kInstance) {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
            if constexpr (rvv)
                return ext::rvv::spe_instance_norm_spatial<T>;
#endif
            return ext::scalar::spe_instance_norm_spatial<T>;
        } else {
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
            if constexpr (rvv)
                return ext::rvv::spe_group_norm_spatial<T, input_precision, group_affine>;
#endif
            return ext::scalar::spe_group_norm_spatial<T, input_precision, group_affine>;
        }
    }();
    if constexpr (kind == NormKind::kInstance) {
        kernel(row.input, 0, row.input_pitch, row.input_channel_pitch, row.gamma, row.bias, row.output, 0,
               row.output_pitch, row.output_channel_pitch, call.spatial, call.channels, row.epsilon, call.workspace);
    } else {
        kernel(row.input, 0, row.input_pitch, row.input_channel_pitch, row.gamma, row.bias, row.output, 0,
               row.output_pitch, row.output_channel_pitch, call.spatial, call.channels, call.groups, row.epsilon,
               call.workspace);
    }
}

template <NormKind kind, typename T, bool input_precision, bool group_affine>
SpatialKernel BindSpatial(uint64_t arch, DLDataType dtype) {
    const auto type =
        int(dtype == core::dtype::kFloat16 ? artifacts::SpeKernelDType::kFloat16 : artifacts::SpeKernelDType::kFloat32);
    const auto ns = kind == NormKind::kInstance ? artifacts::SelectSpeInstanceNormSpatialNs(arch, type) :
                                                  artifacts::SelectSpeGroupNormSpatialNs(arch, type);
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
    if (ns.arch == artifacts::SpeKernelArch::kRvv) {
        return InvokeSpatial<kind, T, input_precision, group_affine, true>;
    }
#endif
    SPINE_EXPECT(ns.arch == artifacts::SpeKernelArch::kScalar, "spatial normalization kernel unavailable");
    return InvokeSpatial<kind, T, input_precision, group_affine, false>;
}

template <NormKind kind, typename T>
SpatialKernel SelectSpatialPolicy(uint64_t arch, DLDataType dtype, bool precision, bool affine) {
    if constexpr (kind == NormKind::kInstance) {
        return BindSpatial<kind, T, false, false>(arch, dtype);
    } else if (precision) {
        return affine ? BindSpatial<kind, T, true, true>(arch, dtype) : BindSpatial<kind, T, true, false>(arch, dtype);
    } else {
        return affine ? BindSpatial<kind, T, false, true>(arch, dtype) :
                        BindSpatial<kind, T, false, false>(arch, dtype);
    }
}

template <NormKind kind> class SpineNormDispatch final : public ComputeDispatch {
    using Policy = NormPolicy<kind>;
    using Kernel = std::conditional_t<Policy::spatial, SpatialKernel, NormKernel>;

  public:
    SpineNormDispatch(const OperatorItem &                 item,
                      const std::vector<SpineTensorInfo> & inputs,
                      const SpineTensorInfo &              output,
                      const NativeKernelOptions &          options) :
        quantized_(inputs[0].dtype == core::dtype::kInt8),
        bias_(Policy::has_bias && item.HasInput(Policy::bias)),
        axis_(item.GetIntAttribute(Policy::spatial ? "channel_axis" : "axis", -1)),
        epsilon_(item.GetFloatAttribute("epsilon", Policy::epsilon)),
        output_mask_(Policy::output_bits == 1 ? 1 : item.GetIntAttribute("output_mask", 1)),
        groups_(item.GetIntAttribute("groups", 1)),
        group_affine_(item.GetIntAttribute("group_affine", 0) != 0),
        input_precision_(item.GetIntAttribute("round_normalized", 1) == 0),
        qdq_(ReadEncoding(item, inputs, options.arch)),
        kernel_(SelectKernel(options.arch, inputs[0].dtype, output.dtype)) {
        SPINE_EXPECT(std::isfinite(epsilon_) && epsilon_ >= 0, "Normalization epsilon must be finite and nonnegative");
        const auto stash = item.GetIntAttribute("stash_type", 1);
        SPINE_EXPECT(kind == NormKind::kLayer ? (stash == 0 || stash == 1) : stash == 1,
                     "Normalization accumulation precision unsupported");
    }

  private:
    detail::NormalizationQdq ReadEncoding(const OperatorItem &                 item,
                                          const std::vector<SpineTensorInfo> & inputs,
                                          uint64_t                             arch) const {
        detail::NormalizationQdq qdq;
        if (quantized_) {
            qdq.Initialize(item, inputs, Policy::base_slots, Policy::data_count, inputs[Policy::gamma].dtype, arch);
        }
        return qdq;
    }

    Kernel SelectKernel(uint64_t arch, DLDataType input, DLDataType output) const {
        if (quantized_) {
            input = output = core::dtype::kFloat16;
        }
        if constexpr (Policy::spatial) {
            return input == core::dtype::kFloat16 ?
                       SelectSpatialPolicy<kind, _spe_fp16_>(arch, input, input_precision_, group_affine_) :
                       SelectSpatialPolicy<kind, float>(arch, input, input_precision_, group_affine_);
        } else {
            return SelectNorm<kind>(arch, input, output);
        }
    }

  public:
    std::string_view Name() const override { return quantized_ ? Policy::int8_name : Policy::name; }

    size_t WorkspaceBytes() const override { return scratch_.WorkspaceBytes(); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        ReDispatch(item, inputs, std::vector<SpineTensorInfo>{ output }, options);
    }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const std::vector<SpineTensorInfo> & outputs,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(!outputs.empty() && outputs.size() <= (kind == NormKind::kSkipSimplified ? 4u :
                                                            kind == NormKind::kSimplified     ? 2u :
                                                                                                1u),
                     "Normalization output arity invalid");
        SPINE_EXPECT(item.OpType() == Policy::op && inputs[0].shape == outputs[0].shape &&
                         item.GetIntAttribute(Policy::spatial ? "channel_axis" : "axis", -1) == axis_ &&
                         item.GetFloatAttribute("epsilon", Policy::epsilon) == epsilon_,
                     "Normalization redispatch changed its kernel contract");
        for (size_t slot = 0; slot < Policy::base_slots; ++slot) {
            operands_[slot] = item.HasInput(slot) ? detail::Layout(inputs[slot]) : TensorLayout{};
        }
        output_layout_ = detail::Layout(outputs[0]);
        if constexpr (Policy::spatial) {
            const auto axis   = detail::TensorAxis(axis_, inputs[0].shape.size());
            const auto groups = kind == NormKind::kInstance ? inputs[0].shape[axis] : groups_;
            rows_.Spatial(inputs[0], axis_, groups, kind == NormKind::kGroup && group_affine_);
            SPINE_EXPECT(inputs[Policy::gamma].shape == core::SpineDims{ rows_.AffineCount() } &&
                             inputs[Policy::bias].shape == inputs[Policy::gamma].shape,
                         "Spatial normalization affine size mismatch");
        } else {
            rows_.Suffix(inputs[0], axis_);
            if constexpr (kind == NormKind::kLayer) {
                for (size_t slot = 1; slot < Policy::base_slots; ++slot) {
                    SPINE_EXPECT(!item.HasInput(slot) || paddle::dialect::LayerNormAffineMatches(inputs[0].shape, axis_,
                                                                                                 inputs[slot].shape),
                                 "LayerNorm affine must cover its complete normalized suffix");
                }
            } else {
                for (size_t slot = 1; slot < Policy::base_slots; ++slot) {
                    if (item.HasInput(slot)) {
                        rows_.ValidateBroadcast(operands_[slot]);
                    }
                }
            }
        }
        ConfigureOutputs(item, outputs);
        workers_ = options.workers;
        scratch_.Reset(options);
        const auto c = rows_.Columns();
        if constexpr (Policy::spatial) {
            input_matrix_   = rows_.Matrix(operands_[0]);
            output_matrix_  = rows_.Matrix(output_layout_);
            spatial_direct_ = !quantized_ && input_matrix_.valid && output_matrix_.valid;
        }
        for (size_t slot = 0; slot < Policy::base_slots; ++slot) {
            const bool affine    = slot == Policy::gamma || (Policy::has_bias && slot == Policy::bias);
            const bool direct    = Policy::spatial ? (affine || spatial_direct_ || rows_.DirectRow(operands_[slot])) :
                                                     (slot == 0 ? rows_.DirectRow(operands_[slot]) :
                                                                  rows_.DirectBroadcast(operands_[slot]));
            stage_offsets_[slot] = scratch_.Reserve(
                item.HasInput(slot) && !direct ? detail::Multiply(c, operands_[slot].element_bytes) : 0);
        }
        output_offset_ = scratch_.Reserve(
            spatial_direct_ || rows_.DirectRow(output_layout_) ? 0 : detail::Multiply(c, output_layout_.element_bytes));
        for (size_t slot = 0; slot < Policy::data_count; ++slot) {
            decoded_offsets_[slot] = scratch_.Reserve(quantized_ ? detail::Multiply(c, sizeof(_spe_fp16_)) : 0);
        }
        computed_offset_        = scratch_.Reserve(quantized_ ? detail::Multiply(c, sizeof(_spe_fp16_)) : 0);
        const auto affine_count = Policy::spatial ? rows_.AffineCount() : c;
        half_affine_[0] = scratch_.Reserve(qdq_.cast_affine ? detail::Multiply(affine_count, sizeof(_spe_fp16_)) : 0);
        half_affine_[1] =
            scratch_.Reserve(qdq_.cast_affine && bias_ ? detail::Multiply(affine_count, sizeof(_spe_fp16_)) : 0);
        residual_offset_ = scratch_.Reserve((output_mask_ & 8) ? detail::Multiply(c, operands_[0].element_bytes) : 0);
        if constexpr (Policy::spatial) {
            spatial_groups_ =
                spatial_direct_ ?
                    std::max<int64_t>(1, std::min(rows_.Groups(), detail::CeilDivide(rows_.Count(), workers_))) :
                    1;
            const auto channels = detail::Multiply(spatial_groups_, rows_.GroupChannels());
            spatial_offset_ =
                scratch_.Reserve(detail::Multiply(ext::SpatialNormWorkspaceElements(channels), sizeof(float)));
        }
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        const auto begin = detail::PartitionStart(rows_.Count(), worker_id, worker_num);
        const auto end   = detail::PartitionStart(rows_.Count(), worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        auto * scratch = scratch_.Storage(workspace, worker_id, context);
        if constexpr (Policy::spatial) {
            RunSpatial(inputs, outputs, scratch, begin, end);
        } else {
            std::array<void *, 2> affine{};
            int64_t               affine_end = begin;
            for (auto row = begin; row < end;) {
                if (row == affine_end) {
                    const auto gamma_run = rows_.AffineRun(operands_[Policy::gamma], row, end);
                    const auto bias_run  = bias_ ? rows_.AffineRun(operands_[Policy::bias], row, end) : end - row;
                    affine_end           = row + std::min(gamma_run, bias_run);
                    affine               = GatherAffine(inputs, row, scratch);
                    CastAffine(affine, scratch, rows_.Columns());
                }
                auto * data =
                    rows_.Gather(detail::BufferData(inputs[0]), operands_[0], row, At(scratch, stage_offsets_[0]));
                auto * output =
                    rows_.Output(detail::BufferData(outputs[0]), output_layout_, row, At(scratch, output_offset_));
                NormCall call{ data,
                               affine[0],
                               affine[1],
                               nullptr,
                               output,
                               nullptr,
                               nullptr,
                               nullptr,
                               1,
                               rows_.Columns(),
                               operands_[0].element_bytes,
                               output_layout_.element_bytes,
                               epsilon_ };
                if (!quantized_ && rows_.DirectRow(operands_[0]) && rows_.DirectRow(output_layout_)) {
                    call.rows = std::min(rows_.RowRun(operands_[0], row, affine_end, call.input_pitch),
                                         rows_.RowRun(output_layout_, row, affine_end, call.output_pitch));
                    if constexpr (kind == NormKind::kSimplified || kind == NormKind::kSkipSimplified) {
                        for (size_t statistic = 0; statistic < statistics_.size(); ++statistic) {
                            if (output_mask_ & (int64_t(1) << (statistic + 1))) {
                                call.rows = std::min(call.rows, statistics_[statistic].Run(row, row + call.rows));
                            }
                        }
                    }
                }
                if constexpr (kind == NormKind::kSkipSimplified) {
                    call.skip = rows_.GatherBroadcast(detail::BufferData(inputs[1]), operands_[1], row,
                                                      At(scratch, stage_offsets_[1]));
                    if (!(operands_[1].shape == operands_[0].shape && operands_[1].Compact()) ||
                        ((output_mask_ & 8) && !residual_layout_.Compact())) {
                        call.rows = 1;
                    }
                }
                if (quantized_) {
                    call.rows  = 1;
                    call.input = Decode(data, 0, scratch);
                    if constexpr (kind == NormKind::kSkipSimplified) {
                        call.skip = Decode(call.skip, 1, scratch);
                    }
                    call.output      = At(scratch, computed_offset_);
                    call.input_bytes = call.output_bytes = sizeof(_spe_fp16_);
                    call.input_pitch = call.output_pitch = 0;
                } else {
                    if constexpr (kind == NormKind::kSimplified) {
                        call.inverse = Statistic(outputs, 1, row);
                    }
                    if constexpr (kind == NormKind::kSkipSimplified) {
                        call.mean    = Statistic(outputs, 1, row);
                        call.inverse = Statistic(outputs, 2, row);
                        if (output_mask_ & 8) {
                            call.residual = residual_layout_.Compact() ?
                                                static_cast<uint8_t *>(detail::BufferData(outputs[3])) +
                                                    row * rows_.Columns() * operands_[0].element_bytes :
                                                At(scratch, residual_offset_);
                        }
                    }
                }
                kernel_(call);
                if (quantized_) {
                    qdq_.encode(call.output, 0, rows_.Columns() * int64_t(sizeof(_spe_fp16_)), output, 0,
                                rows_.Columns(), 1, rows_.Columns(), qdq_.scales[Policy::data_count],
                                qdq_.zeros[Policy::data_count]);
                } else if constexpr (kind == NormKind::kSkipSimplified) {
                    if (call.residual && !residual_layout_.Compact()) {
                        rows_.Scatter(call.residual, detail::BufferData(outputs[3]), residual_layout_, row);
                    }
                }
                if (call.rows == 1) {
                    rows_.Scatter(output, detail::BufferData(outputs[0]), output_layout_, row);
                }
                row += call.rows;
            }
        }
    }

  private:
    static uint8_t * At(uint8_t * scratch, int64_t offset) { return scratch ? scratch + offset : nullptr; }

    void RunSpatial(const std::vector<DLTensor *> & inputs,
                    const std::vector<DLTensor *> & outputs,
                    uint8_t *                       scratch,
                    int64_t                         begin,
                    int64_t                         end) const {
        std::array<void *, 2> affine{ detail::BufferData(inputs[Policy::gamma]),
                                      detail::BufferData(inputs[Policy::bias]) };
        CastAffine(affine, scratch, rows_.AffineCount());
        const auto affine_bytes = quantized_ ? int64_t(sizeof(_spe_fp16_)) : operands_[Policy::gamma].element_bytes;
        const auto channels = rows_.GroupChannels(), groups = rows_.Groups();
        for (auto row = begin; row < end;) {
            const auto group        = row % groups;
            const auto count        = spatial_direct_ ? std::min({ end - row, groups - group, spatial_groups_ }) : 1;
            const auto affine_index = group_affine_ && kind == NormKind::kGroup ? group : group * channels;
            auto *     data =
                spatial_direct_ ?
                        static_cast<uint8_t *>(detail::BufferData(inputs[0])) +
                        (row / groups) * input_matrix_.batch_stride + group * channels * input_matrix_.channel_stride :
                        rows_.Gather(detail::BufferData(inputs[0]), operands_[0], row, At(scratch, stage_offsets_[0]));
            auto *   output = spatial_direct_ ? static_cast<uint8_t *>(detail::BufferData(outputs[0])) +
                                                  (row / groups) * output_matrix_.batch_stride +
                                                  group * channels * output_matrix_.channel_stride :
                                                rows_.Output(detail::BufferData(outputs[0]), output_layout_, row,
                                                             At(scratch, output_offset_));
            NormCall call{ data,
                           static_cast<uint8_t *>(affine[0]) + affine_index * affine_bytes,
                           static_cast<uint8_t *>(affine[1]) + affine_index * affine_bytes,
                           nullptr,
                           output,
                           nullptr,
                           nullptr,
                           nullptr,
                           1,
                           rows_.Columns(),
                           operands_[0].element_bytes,
                           output_layout_.element_bytes,
                           epsilon_ };
            if (quantized_) {
                call.input       = Decode(data, 0, scratch);
                call.output      = At(scratch, computed_offset_);
                call.input_bytes = call.output_bytes = sizeof(_spe_fp16_);
            }
            if (spatial_direct_) {
                call.input_pitch          = input_matrix_.spatial_stride;
                call.input_channel_pitch  = input_matrix_.channel_stride;
                call.output_pitch         = output_matrix_.spatial_stride;
                call.output_channel_pitch = output_matrix_.channel_stride;
            } else {
                call.input_pitch          = (rows_.ChannelLast() ? channels : 1) * call.input_bytes;
                call.input_channel_pitch  = (rows_.ChannelLast() ? 1 : rows_.SpatialElements()) * call.input_bytes;
                call.output_pitch         = (rows_.ChannelLast() ? channels : 1) * call.output_bytes;
                call.output_channel_pitch = (rows_.ChannelLast() ? 1 : rows_.SpatialElements()) * call.output_bytes;
            }
            kernel_({ call, rows_.SpatialElements(), count * channels, count, At(scratch, spatial_offset_) });
            if (quantized_) {
                qdq_.encode(call.output, 0, rows_.Columns() * int64_t(sizeof(_spe_fp16_)), output, 0, rows_.Columns(),
                            1, rows_.Columns(), qdq_.scales[Policy::data_count], qdq_.zeros[Policy::data_count]);
            }
            if (!spatial_direct_) {
                rows_.Scatter(output, detail::BufferData(outputs[0]), output_layout_, row);
            }
            row += count;
        }
    }

    void ConfigureOutputs(const OperatorItem & item, const std::vector<SpineTensorInfo> & outputs) {
        if constexpr (Policy::output_bits != 1) {
            SPINE_EXPECT((output_mask_ & 1) && !(output_mask_ & ~Policy::output_bits) &&
                             item.GetIntAttribute("output_mask", 1) == output_mask_,
                         "Normalization output slots changed");
            SPINE_EXPECT(!quantized_ || output_mask_ == 1, "Quantized normalization only exposes Y");
            const auto statistics = kind == NormKind::kSimplified ? 1u : 2u;
            for (size_t slot = 1; slot <= statistics; ++slot) {
                if (output_mask_ & (int64_t(1) << slot)) {
                    SPINE_EXPECT(outputs.size() > slot, "Normalization statistics output missing");
                    statistics_[slot - 1] = detail::Layout(outputs[slot]);
                    SPINE_EXPECT(statistics_[slot - 1].count == rows_.Count(),
                                 "Normalization statistics shape mismatch");
                }
            }
            if constexpr (kind == NormKind::kSkipSimplified) {
                if (output_mask_ & 8) {
                    SPINE_EXPECT(outputs.size() == 4 && outputs[3].shape == outputs[0].shape,
                                 "Normalization residual shape mismatch");
                    residual_layout_ = detail::Layout(outputs[3]);
                }
            }
        }
    }

    std::array<void *, 2> GatherAffine(const std::vector<DLTensor *> & inputs, int64_t row, uint8_t * scratch) const {
        const auto gather = [&](size_t slot) {
            auto * source = detail::BufferData(inputs[slot]);
            return rows_.GatherBroadcast(source, operands_[slot], row, At(scratch, stage_offsets_[slot]));
        };
        return { gather(Policy::gamma), bias_ ? gather(Policy::bias) : nullptr };
    }

    void CastAffine(std::array<void *, 2> & affine, uint8_t * scratch, int64_t count) const {
        if (!qdq_.cast_affine) {
            return;
        }
        for (size_t i = 0; i < affine.size(); ++i) {
            if (!affine[i]) {
                continue;
            }
            auto * target = At(scratch, half_affine_[i]);
            qdq_.cast_affine(affine[i], 0, count * sizeof(float), target, 0, count * sizeof(_spe_fp16_), 1, count);
            affine[i] = target;
        }
    }

    void * Decode(void * data, size_t slot, uint8_t * scratch) const {
        auto * decoded = At(scratch, decoded_offsets_[slot]);
        qdq_.decode(data, 0, rows_.Columns(), decoded, 0, rows_.Columns() * sizeof(_spe_fp16_), 1, rows_.Columns(),
                    qdq_.scales[slot], qdq_.zeros[slot]);
        return decoded;
    }

    float * Statistic(const std::vector<DLTensor *> & outputs, size_t slot, int64_t row) const {
        return (output_mask_ & (int64_t(1) << slot)) ?
                   reinterpret_cast<float *>(static_cast<uint8_t *>(detail::BufferData(outputs[slot])) +
                                             statistics_[slot - 1].Offset(row)) :
                   nullptr;
    }

    const bool                     quantized_, bias_;
    const int64_t                  axis_;
    const float                    epsilon_;
    const int64_t                  output_mask_, groups_;
    const bool                     group_affine_, input_precision_;
    const detail::NormalizationQdq qdq_;
    const Kernel                   kernel_;

    detail::NormalizationRows::SpatialView input_matrix_, output_matrix_;
    bool                                   spatial_direct_{ false };
    int64_t                                spatial_offset_{ 0 }, spatial_groups_{ 1 };
    std::array<TensorLayout, 4>            operands_;
    TensorLayout                           output_layout_, residual_layout_;
    std::array<TensorLayout, 2>            statistics_;
    detail::NormalizationRows              rows_;
    detail::NormalizationScratch           scratch_;
    int64_t                                workers_{ 1 };
    std::array<int64_t, 4>                 stage_offsets_{};
    std::array<int64_t, 2>                 decoded_offsets_{}, half_affine_{};
    int64_t                                output_offset_{ 0 }, computed_offset_{ 0 }, residual_offset_{ 0 };
};

template <NormKind kind>
std::unique_ptr<ComputeDispatch> CreateNorm(const OperatorItem &                 item,
                                            const std::vector<SpineTensorInfo> & inputs,
                                            const SpineTensorInfo &              output,
                                            const NativeKernelOptions &          options) {
    using Policy = NormPolicy<kind>;
    SPINE_EXPECT(inputs.size() > Policy::gamma && item.HasInput(0) && item.HasInput(Policy::gamma),
                 "Normalization requires data and scale");
    const auto input = inputs[0].dtype, affine = inputs[Policy::gamma].dtype;
    const bool quantized = input == core::dtype::kInt8;
    SPINE_EXPECT((affine == core::dtype::kFloat16 || affine == core::dtype::kFloat32) &&
                     (quantized ? output.dtype == core::dtype::kInt8 : affine == output.dtype),
                 "Normalization affine/output dtype mismatch");
    if constexpr (kind == NormKind::kLayer) {
        SPINE_EXPECT(
            inputs.size() == 7 && affine == (quantized ? core::dtype::kFloat32 : input) && output.dtype == input,
            "LayerNorm requires seven normalized slots and matching dtypes");
    }
    if constexpr (Policy::has_bias) {
        const bool bias = item.HasInput(Policy::bias);
        SPINE_EXPECT(!bias || (inputs.size() > Policy::bias && inputs[Policy::bias].dtype == affine),
                     "Normalization bias dtype mismatch");
        if constexpr (Policy::spatial) {
            SPINE_EXPECT(bias, "Spatial normalization requires bias");
            SPINE_EXPECT(input == output.dtype, "Spatial normalization requires matching data and output types");
        }
    }
    if constexpr (kind == NormKind::kSkipSimplified) {
        SPINE_EXPECT(item.HasInput(1) && inputs[1].dtype == input && output.dtype == input,
                     "SkipSimplifiedLayerNorm data and output dtypes must match");
    }
    if (!quantized) {
        for (size_t slot = Policy::base_slots; slot < inputs.size(); ++slot) {
            SPINE_EXPECT(!item.HasInput(slot), "Floating normalization cannot consume Q/DQ encodings");
        }
    }
    if constexpr (Policy::output_bits != 1) {
        const auto mask       = item.GetIntAttribute("output_mask", 1);
        const auto statistics = kind == NormKind::kSimplified ? 1u : 2u;
        for (size_t slot = 1; slot <= statistics; ++slot) {
            if (mask & (int64_t(1) << slot)) {
                SPINE_EXPECT(item.GetOutput(slot).dtype == core::dtype::kFloat32,
                             "Normalization statistics must be FP32");
            }
        }
        if constexpr (kind == NormKind::kSkipSimplified) {
            SPINE_EXPECT(!(mask & 8) || item.GetOutput(3).dtype == input, "Normalization residual dtype mismatch");
        }
    }
    return std::make_unique<SpineNormDispatch<kind>>(item, inputs, output, options);
}
}  // namespace

std::unique_ptr<ComputeDispatch> CreateLayerNormDispatch(const OperatorItem &                 item,
                                                         const std::vector<SpineTensorInfo> & inputs,
                                                         const SpineTensorInfo &              output,
                                                         const NativeKernelOptions &          options) {
    return CreateNorm<NormKind::kLayer>(item, inputs, output, options);
}

std::unique_ptr<ComputeDispatch> CreateRmsNormDispatch(const OperatorItem &                 item,
                                                       const std::vector<SpineTensorInfo> & inputs,
                                                       const SpineTensorInfo &              output,
                                                       const NativeKernelOptions &          options) {
    return CreateNorm<NormKind::kRms>(item, inputs, output, options);
}

std::unique_ptr<ComputeDispatch> CreateSimplifiedLayerNormDispatch(const OperatorItem &                 item,
                                                                   const std::vector<SpineTensorInfo> & inputs,
                                                                   const std::vector<SpineTensorInfo> & outputs,
                                                                   const NativeKernelOptions &          options) {
    return CreateNorm<NormKind::kSimplified>(item, inputs, outputs.at(0), options);
}

std::unique_ptr<ComputeDispatch> CreateSkipSimplifiedLayerNormDispatch(const OperatorItem &                 item,
                                                                       const std::vector<SpineTensorInfo> & inputs,
                                                                       const std::vector<SpineTensorInfo> & outputs,
                                                                       const NativeKernelOptions &          options) {
    return CreateNorm<NormKind::kSkipSimplified>(item, inputs, outputs.at(0), options);
}

std::unique_ptr<ComputeDispatch> CreateInstanceNormDispatch(const OperatorItem &                 item,
                                                            const std::vector<SpineTensorInfo> & inputs,
                                                            const SpineTensorInfo &              output,
                                                            const NativeKernelOptions &          options) {
    return CreateNorm<NormKind::kInstance>(item, inputs, output, options);
}

std::unique_ptr<ComputeDispatch> CreateGroupNormDispatch(const OperatorItem &                 item,
                                                         const std::vector<SpineTensorInfo> & inputs,
                                                         const SpineTensorInfo &              output,
                                                         const NativeKernelOptions &          options) {
    return CreateNorm<NormKind::kGroup>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
