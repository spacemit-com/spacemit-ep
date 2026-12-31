// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <array>
#include <cmath>

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "contrib_ops/patch_embed.h"

namespace spacemit::operator_impl {
namespace {

namespace pe = mlir::speir::speoperator::patch_embed_detail;
using detail::Multiply;

constexpr size_t kPatchEmbedMmt4dPirSlots = 10U;

bool ExactSameInPlaceLayout(const TensorLayout & a, const TensorLayout & b) {
    if (a.shape != b.shape || a.element_bytes != b.element_bytes || a.strides.size() != b.strides.size()) {
        return false;
    }
    for (size_t axis = 0; axis < a.shape.size(); ++axis) {
        if (a.shape[axis] > 1 && a.strides[axis] != b.strides[axis]) {
            return false;
        }
    }
    return true;
}

pe::Attributes ParseAttributes(const OperatorItem & item) {
    pe::Attributes a{};
    const auto     logical_w = item.GetIntsAttribute("logical_weight_shape");
    const auto     merge     = item.GetIntsAttribute("merge_factors", {});
    const auto     df        = item.GetStringAttribute("data_format", "NHWC");
    const auto     of        = item.GetStringAttribute("output_format", "NLC");
    const auto     prec      = item.GetStringAttribute("precision", "float");

    SPINE_EXPECT(prec == "float" || prec == "int8", "Default patch_embed_mmt4d supports float and int8 only");
    SPINE_EXPECT(
        logical_w.size() == 4 && logical_w[0] > 0 && logical_w[1] > 0 && logical_w[2] >= 1 && logical_w[3] >= 1,
        "patch_embed_mmt4d invalid logical_weight_shape");
    SPINE_EXPECT(df == "NHWC" || df == "NCHW", "patch_embed_mmt4d data_format must be NHWC or NCHW");
    SPINE_EXPECT((merge.size() % 2) == 0 && static_cast<int64_t>(merge.size() / 2) <= pe::kMaxMergeDepth,
                 "patch_embed_mmt4d invalid merge_factors");

    a.oc                  = logical_w[0];
    a.ic                  = logical_w[1];
    a.ph                  = logical_w[2];
    a.pw                  = logical_w[3];
    a.mb                  = item.GetIntAttribute("mb");
    a.nb                  = item.GetIntAttribute("nb");
    a.kb                  = item.GetIntAttribute("kb");
    a.perm_inner          = item.GetBoolAttribute("perm_inner", false);
    a.nhwc                = (df == "NHWC");
    a.has_residual        = item.GetBoolAttribute("has_residual", false);
    a.epilogue            = static_cast<size_t>(item.GetIntAttribute("epilogue", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    const auto norm_scale = item.GetFloatsAttribute("norm_scale", {});
    const auto norm_bias  = item.GetFloatsAttribute("norm_bias", {});
    SPINE_EXPECT(
        norm_scale.size() == norm_bias.size() && static_cast<int64_t>(norm_scale.size()) <= pe::kMaxNormChannels,
        "patch_embed_mmt4d invalid norm_scale/norm_bias");
    a.norm_count = static_cast<int64_t>(norm_scale.size());
    for (int64_t i = 0; i < a.norm_count; ++i) {
        a.norm_scale[i] = norm_scale[static_cast<size_t>(i)];
        a.norm_bias[i]  = norm_bias[static_cast<size_t>(i)];
    }
    if (of == "NLC") {
        a.output_kind = 0;
    } else if (of == "LC") {
        a.output_kind = 1;
    } else if (of == "NHWC") {
        a.output_kind = 2;
    } else {
        SPINE_THROW_INVALID_ARGUMENT("patch_embed_mmt4d unsupported output_format: {}", of);
    }

    a.merge_depth = static_cast<int64_t>(merge.size() / 2);
    a.mh          = 1;
    a.mw          = 1;
    for (int64_t i = 0; i < a.merge_depth; ++i) {
        const int64_t fh = merge[static_cast<size_t>(2 * i)];
        const int64_t fw = merge[static_cast<size_t>(2 * i + 1)];
        SPINE_EXPECT(fh >= 1 && fw >= 1 && (fh > 1 || fw > 1),
                     "patch_embed_mmt4d merge_factors pairs must be positive with at least one > 1");
        a.merge_h[i] = fh;
        a.merge_w[i] = fw;
        a.mh         = Multiply(a.mh, fh);
        a.mw         = Multiply(a.mw, fw);
    }
    return a;
}

void ValidatePirSlots(const OperatorItem &                 item,
                      const std::vector<SpineTensorInfo> & inputs,
                      const pe::Selection &                selection) {
    const auto & cur               = selection.attributes;
    const bool   fused_input_quant = selection.is_int8 && inputs.size() > 0 && inputs[0].dtype != core::dtype::kInt8;
    const bool   expect_scale      = selection.is_int8;
    const bool   expect_corr       = selection.is_int8 && !selection.is_hp;
    const bool   expect_out_zp     = selection.is_int8 && !selection.is_hp && !selection.is_dequant;
    SPINE_EXPECT(inputs.size() == kPatchEmbedMmt4dPirSlots && item.HasInput(0) && item.HasInput(1) &&
                     item.HasInput(2) && item.HasInput(3) && item.HasInput(4) == cur.has_residual &&
                     item.HasInput(5) == expect_scale && item.HasInput(6) == expect_corr &&
                     item.HasInput(7) == expect_out_zp && item.HasInput(8) == fused_input_quant &&
                     item.HasInput(9) == fused_input_quant,
                 "patch_embed_mmt4d requires 10 fixed positional slots matching precision/epilogue/has_residual");
}

DLTensor MakeDescriptor(const SpineTensorInfo & info,
                        std::vector<int64_t> *  shape_buf,
                        std::vector<int64_t> *  stride_buf) {
    *shape_buf = info.shape;
    DLTensor t{};
    t.device = { kDLCPU, 0 };
    t.ndim   = static_cast<int32_t>(shape_buf->size());
    t.dtype  = info.dtype;
    t.shape  = shape_buf->empty() ? nullptr : shape_buf->data();
    if (!info.element_strides.empty()) {
        *stride_buf = info.element_strides;
        t.strides   = stride_buf->data();
    } else {
        stride_buf->clear();
        t.strides = nullptr;
    }
    return t;
}

class SpinePatchEmbedDispatch final : public ComputeDispatch {
  public:
    SpinePatchEmbedDispatch(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const SpineTensorInfo &              output,
                            const NativeKernelOptions &          options) {
        const auto attrs = ParseAttributes(item);
        SPINE_EXPECT(inputs.size() == kPatchEmbedMmt4dPirSlots && item.HasInput(0) && item.HasInput(1),
                     "patch_embed_mmt4d requires 10 fixed positional slots");
        const bool prec_is_int8 = (item.GetStringAttribute("precision", "float") == "int8");
        SPINE_EXPECT(prec_is_int8 == (inputs[1].dtype == core::dtype::kInt8),
                     "patch_embed_mmt4d precision attribute disagrees with packed weight dtype");
        const char * err = pe::Select(attrs, inputs[1].dtype, output.dtype, options.arch, &selection_);
        SPINE_EXPECT(err == nullptr, "{}", err);
        ValidatePirSlots(item, inputs, selection_);
    }

    std::string_view Name() const override {
        return selection_.attributes.has_residual ? "patch_embed_mmt4d_with_binary" : "patch_embed_mmt4d";
    }

    size_t WorkspaceBytes() const override { return Multiply(static_cast<int64_t>(prepared_.worker_bytes), workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        const auto   next         = ParseAttributes(item);
        const auto & cur          = selection_.attributes;
        const bool   prec_is_int8 = (item.GetStringAttribute("precision", "float") == "int8");
        SPINE_EXPECT(prec_is_int8 == selection_.is_int8 && next.ph == cur.ph && next.pw == cur.pw &&
                         next.ic == cur.ic && next.oc == cur.oc && next.mb == cur.mb && next.nb == cur.nb &&
                         next.kb == cur.kb && next.perm_inner == cur.perm_inner && next.nhwc == cur.nhwc &&
                         next.has_residual == cur.has_residual && next.norm_count == cur.norm_count &&
                         next.epilogue == cur.epilogue && next.output_kind == cur.output_kind &&
                         next.merge_depth == cur.merge_depth,
                     "patch_embed_mmt4d redispatch changes immutable selection");
        for (int64_t i = 0; i < cur.norm_count; ++i) {
            SPINE_EXPECT(next.norm_scale[i] == cur.norm_scale[i] && next.norm_bias[i] == cur.norm_bias[i],
                         "patch_embed_mmt4d redispatch changes norm_scale/norm_bias");
        }
        for (int64_t i = 0; i < cur.merge_depth; ++i) {
            SPINE_EXPECT(next.merge_h[i] == cur.merge_h[i] && next.merge_w[i] == cur.merge_w[i],
                         "patch_embed_mmt4d redispatch changes merge_factors");
        }
        ValidatePirSlots(item, inputs, selection_);

        // Compact the 10 fixed PIR slots into the shared contrib_ops non-null ABI.
        active_pir_slots_.clear();
        active_pir_slots_.push_back(0);
        active_pir_slots_.push_back(1);
        active_pir_slots_.push_back(2);
        active_pir_slots_.push_back(3);
        for (size_t slot = 4; slot < kPatchEmbedMmt4dPirSlots; ++slot) {
            if (item.HasInput(slot)) {
                active_pir_slots_.push_back(slot);
            }
        }

        const size_t                      n_active = active_pir_slots_.size();
        std::vector<std::vector<int64_t>> in_shapes(n_active), in_strides(n_active);
        std::vector<DLTensor>             in_desc(n_active);
        layouts_.resize(n_active);
        for (size_t k = 0; k < n_active; ++k) {
            const size_t pir_slot = active_pir_slots_[k];
            TensorBytes(inputs[pir_slot]);
            layouts_[k] = detail::Layout(inputs[pir_slot]);
            in_desc[k]  = MakeDescriptor(inputs[pir_slot], &in_shapes[k], &in_strides[k]);
            if (pir_slot != 0 && pir_slot != 4) {
                SPINE_EXPECT(layouts_[k].Compact(), "patch_embed_mmt4d prepared operand at slot {} must be compact",
                             pir_slot);
            }
        }
        TensorBytes(output);
        out_layout_ = detail::Layout(output);
        std::vector<int64_t> out_shape, out_stride;
        const DLTensor       out_desc = MakeDescriptor(output, &out_shape, &out_stride);

        const char * err = pe::BindPlan(selection_, in_desc.data(), static_cast<int64_t>(in_desc.size()), out_desc,
                                        options.workers, &prepared_, options.shared_mem_bytes);
        SPINE_EXPECT(err == nullptr, "{}", err);
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(worker_num == workers_, "patch_embed_mmt4d worker count mismatch");
        SPINE_EXPECT(inputs.size() == kPatchEmbedMmt4dPirSlots, "patch_embed_mmt4d expects 10 fixed PIR input slots");

        std::array<const DLTensor *, kPatchEmbedMmt4dPirSlots> compact_inputs{};
        const size_t                                           n_active = active_pir_slots_.size();
        for (size_t k = 0; k < n_active; ++k) {
            const size_t pir_slot = active_pir_slots_[k];
            SPINE_EXPECT(inputs[pir_slot] != nullptr, "patch_embed_mmt4d missing active input tensor");
            compact_inputs[k] = inputs[pir_slot];
        }

        const auto & ctx = prepared_.context;
        if (!bindings_validated_) {
            out_layout_.ValidateBase(outputs[0]->data);
            for (size_t k = 0; k < n_active; ++k) {
                layouts_[k].ValidateBase(compact_inputs[k]->data);
                const bool overlaps =
                    LayoutsOverlap(compact_inputs[k]->data, layouts_[k].span, outputs[0]->data, out_layout_.span);
                if (static_cast<int64_t>(k) == ctx.residual_slot) {
                    // Only permit disjoint buffers or an exact in-place alias
                    // (identical base pointer, shape, and non-singleton strides).
                    SPINE_EXPECT(!overlaps || (compact_inputs[k]->data == outputs[0]->data &&
                                               ExactSameInPlaceLayout(layouts_[k], out_layout_)),
                                 "patch_embed_mmt4d output partially overlaps residual input");
                } else {
                    SPINE_EXPECT(!overlaps, "patch_embed_mmt4d output aliases input");
                }
            }
            if (ctx.fused_input_quant) {
                const float x_scale = *static_cast<const float *>(compact_inputs[ctx.x_scale_slot]->data);
                const float inv     = static_cast<float>(1.0 / static_cast<double>(x_scale));
                SPINE_EXPECT(std::isfinite(x_scale) && x_scale > 0.0f && std::isfinite(inv),
                             "patch_embed_mmt4d fused input quantization scale must be positive and finite");
            }
        }
        const auto shared         = context ? context->shared_buffer() : spert::SharedBufferView{};
        const auto aligned        = mlir::speir::speoperator::workspace_detail::AlignView(shared);
        const bool tcm_sufficient = !ctx.use_a_cache && ctx.stage_a_in_tcm && ctx.tcm_bytes > 0 &&
                                    aligned.data != nullptr && aligned.size >= ctx.tcm_bytes;
        const bool shared_ddr_sufficient =
            !ctx.use_a_cache && aligned.data != nullptr && aligned.size >= ctx.worker_bytes;
        SPINE_EXPECT(workspace || tcm_sufficient || shared_ddr_sufficient || ctx.worker_bytes == 0,
                     "missing patch_embed_mmt4d workspace");
        void * worker_ws =
            workspace ? static_cast<uint8_t *>(workspace) + static_cast<size_t>(worker_id) * prepared_.worker_bytes :
                        nullptr;
        pe::Forward(ctx, compact_inputs.data(), *outputs[0], worker_id, worker_num, shared, worker_ws);
    }

  private:
    pe::Selection                                                     selection_{};
    mlir::speir::speoperator::workspace_detail::Prepared<pe::Context> prepared_{};
    std::vector<size_t>                                               active_pir_slots_;
    std::vector<TensorLayout>                                         layouts_;
    TensorLayout                                                      out_layout_;
    int64_t                                                           workers_{ 1 };
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreatePatchEmbedDispatch(const OperatorItem &                 item,
                                                          const std::vector<SpineTensorInfo> & inputs,
                                                          const SpineTensorInfo &              output,
                                                          const NativeKernelOptions &          options) {
    return std::make_unique<SpinePatchEmbedDispatch>(item, inputs, output, options);
}

}  // namespace spacemit::operator_impl
