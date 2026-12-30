// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "contrib_ops/patch_embed.h"

namespace spacemit::operator_impl {
namespace {

namespace pe = mlir::speir::speoperator::patch_embed_detail;
using detail::Multiply;

pe::Attributes ParseAttributes(const OperatorItem & item) {
    pe::Attributes a{};
    const auto     patch_size = item.GetIntsAttribute("patch_size");
    const auto     logical_w  = item.GetIntsAttribute("logical_weight_shape");
    const auto     merge      = item.GetIntsAttribute("merge_factors", {});
    const auto     df         = item.GetStringAttribute("data_format", "NHWC");
    const auto     of         = item.GetStringAttribute("output_format", "NLC");
    const auto     prec       = item.GetStringAttribute("precision", "float");

    SPINE_EXPECT(prec == "float", "Stage-1 Default patch_embed_mmt4d supports precision==float only");
    SPINE_EXPECT(patch_size.size() == 2 && logical_w.size() == 4 && logical_w[2] == patch_size[0] &&
                     logical_w[3] == patch_size[1],
                 "patch_embed_mmt4d invalid patch_size or logical_weight_shape");
    SPINE_EXPECT(df == "NHWC" || df == "NCHW", "patch_embed_mmt4d data_format must be NHWC or NCHW");
    SPINE_EXPECT((merge.size() % 2) == 0 && static_cast<int64_t>(merge.size() / 2) <= pe::kMaxMergeDepth,
                 "patch_embed_mmt4d invalid merge_factors");

    a.ph           = patch_size[0];
    a.pw           = patch_size[1];
    a.oc           = logical_w[0];
    a.ic           = logical_w[1];
    a.mb           = item.GetIntAttribute("mb");
    a.nb           = item.GetIntAttribute("nb");
    a.kb           = item.GetIntAttribute("kb");
    a.perm_inner   = item.GetBoolAttribute("perm_inner", false);
    a.nhwc         = (df == "NHWC");
    a.has_lut      = item.GetBoolAttribute("has_lut", false);
    a.has_residual = item.GetBoolAttribute("has_residual", false);
    a.epilogue     = static_cast<size_t>(item.GetIntAttribute("epilogue", EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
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
        SPINE_EXPECT(fh >= 2 && fw >= 2, "patch_embed_mmt4d merge_factors must be >= 2");
        a.merge_h[i] = fh;
        a.merge_w[i] = fw;
        a.mh         = Multiply(a.mh, fh);
        a.mw         = Multiply(a.mw, fw);
    }
    return a;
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
        SPINE_EXPECT(inputs.size() >= 4 && item.HasInput(0) && item.HasInput(1) && item.HasInput(2) && item.HasInput(3),
                     "patch_embed_mmt4d requires x, packed_weight, bias and pad");
        const char * err = pe::Select(attrs, inputs[1].dtype, output.dtype, options.arch, &selection_);
        SPINE_EXPECT(err == nullptr, "{}", err);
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
        const auto   next = ParseAttributes(item);
        const auto & cur  = selection_.attributes;
        SPINE_EXPECT(next.ph == cur.ph && next.pw == cur.pw && next.ic == cur.ic && next.oc == cur.oc &&
                         next.mb == cur.mb && next.nb == cur.nb && next.kb == cur.kb &&
                         next.perm_inner == cur.perm_inner && next.nhwc == cur.nhwc && next.has_lut == cur.has_lut &&
                         next.has_residual == cur.has_residual && next.epilogue == cur.epilogue &&
                         next.output_kind == cur.output_kind && next.merge_depth == cur.merge_depth,
                     "patch_embed_mmt4d redispatch changes immutable selection");

        std::vector<std::vector<int64_t>> in_shapes(inputs.size()), in_strides(inputs.size());
        std::vector<DLTensor>             in_desc(inputs.size());
        layouts_.resize(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            TensorBytes(inputs[i]);
            layouts_[i] = detail::Layout(inputs[i]);
            in_desc[i]  = MakeDescriptor(inputs[i], &in_shapes[i], &in_strides[i]);
        }
        TensorBytes(output);
        out_layout_ = detail::Layout(output);
        std::vector<int64_t> out_shape, out_stride;
        const DLTensor       out_desc = MakeDescriptor(output, &out_shape, &out_stride);

        SPINE_EXPECT(layouts_[1].Compact() && layouts_[2].Compact() && layouts_[3].Compact(),
                     "patch_embed_mmt4d prepared weight/bias/pad must be compact");
        if (cur.has_lut) {
            SPINE_EXPECT(layouts_[4].Compact(), "patch_embed_mmt4d norm_lut must be compact");
        }

        const char * err = pe::BindPlan(selection_, in_desc.data(), static_cast<int64_t>(in_desc.size()), out_desc,
                                        options.workers, &prepared_);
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
        if (!bindings_validated_) {
            out_layout_.ValidateBase(outputs[0]->data);
            for (size_t i = 0; i < inputs.size(); ++i) {
                layouts_[i].ValidateBase(inputs[i]->data);
                if (static_cast<int64_t>(i) != prepared_.context.residual_slot) {
                    SPINE_EXPECT(!LayoutsOverlap(inputs[i]->data, layouts_[i].span, outputs[0]->data, out_layout_.span),
                                 "patch_embed_mmt4d output aliases input");
                }
            }
        }
        const auto shared = context ? context->shared_buffer() : spert::SharedBufferView{};
        SPINE_EXPECT(workspace || shared.size >= prepared_.worker_bytes, "missing patch_embed_mmt4d workspace");
        pe::Forward(prepared_.context, inputs.data(), *outputs[0], worker_id, worker_num, shared, workspace);
    }

  private:
    pe::Selection                                                     selection_{};
    mlir::speir::speoperator::workspace_detail::Prepared<pe::Context> prepared_{};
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
