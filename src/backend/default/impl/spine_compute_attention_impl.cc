// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "contrib_ops/attention.h"

namespace spacemit::operator_impl {
namespace {
namespace attention = mlir::speir::speoperator::attention_detail;
namespace workspace = mlir::speir::speoperator::workspace_detail;

constexpr size_t kOutputPort = 5;

attention::Attributes AttentionAttributes(const OperatorItem & item) {
    const auto heads = item.GetIntAttribute("q_num_heads");
    SPINE_EXPECT(heads > 0 && item.GetIntAttribute("kv_num_heads", heads) == heads,
                 "Default Attention requires equal positive Q/KV head counts");
    const auto scale = [&](const char * key) {
        const float value = item.GetFloatAttribute(key, 1);
        SPINE_EXPECT(std::isfinite(value), "Default Attention scales must be finite");
        return value;
    };
    return { heads, scale("q_scale"), scale("k_scale"), scale("v_scale"), scale("qk_scale") };
}

class SpineAttentionDispatch final : public ComputeDispatch {
  public:
    SpineAttentionDispatch(attention::Selection                 selection,
                           const std::vector<SpineTensorInfo> & inputs,
                           const SpineTensorInfo &              output) :
        selection_(selection),
        input_count_(inputs.size()) {
        for (size_t i = 0; i < input_count_; ++i) {
            ranks_[i] = inputs[i].shape.size();
        }
        ranks_[kOutputPort] = output.shape.size();
    }

    std::string_view Name() const override {
        if (flash_.br) {
            return selection_.swin ? "swin_attention_flash" : "attention_flash";
        }
        if (cooperative_.rows) {
            return "attention_cooperative";
        }
        return selection_.swin ? "swin_attention" : "attention";
    }

    size_t WorkspaceBytes() const override {
        return detail::Add(cooperative_.shared_bytes, detail::Multiply(worker_bytes_, workers_));
    }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == input_count_ && item.OutputCount() == 1,
                     "Default Attention redispatch must preserve the operand count");
        std::array<DLTensor, kOutputPort + 1> descriptors{};
        for (size_t i = 0; i < input_count_; ++i) {
            SPINE_EXPECT(item.HasInput(i), "Default Attention has an empty operand");
            SetDescriptor(i, inputs[i], item.GetInput(i), descriptors[i]);
        }
        SetDescriptor(kOutputPort, output, item.GetOutput(0), descriptors[kOutputPort]);
        workers_ = options.workers;
        workspace::Prepared<attention::Context> prepared{};
        const char *                            error =
            attention::BindPlan(selection_, descriptors.data(), input_count_, &descriptors[kOutputPort], 1,
                                /*plan_workspace=*/true, &prepared);
        SPINE_EXPECT(!error, "Default Attention metadata preparation failed: {}", error ? error : "");
        SPINE_EXPECT(prepared.worker_bytes > 0 && prepared.worker_bytes <= size_t(INT64_MAX),
                     "Default Attention workspace overflow");
        geometry_    = prepared.context;
        // Dispatch hierarchy when options.shared_mem_bytes > 0:
        //   1. Full-head Packed (when PlanAttention(S) fits TCM — both PlanFlash and
        //      PlanCooperative decline so short/medium heads keep zero-overhead Packed).
        //   2. TCM-resident FP16 FlashAttention (PlanFlash): lock-free, 0 shared DDR
        //      scores, FP32 online softmax + FP32 O accumulator. Preferred over
        //      Cooperative whenever feasible (beats Cooperative across t=8 and most
        //      t=4 shapes while avoiding O(S^2) shared DDR workspace).
        //   3. Cooperative (for FP32 or FP16 shapes where Flash cannot fit TCM).
        // When options.shared_mem_bytes == 0, both plans stay empty and Run() uses Forward().
        flash_       = attention::PlanFlash(geometry_, workers_, options.shared_mem_bytes);
        cooperative_ = (selection_.swin || flash_.br) ?
                           attention::CooperativePlan{} :
                           attention::PlanCooperative(geometry_, workers_, options.shared_mem_bytes);
        worker_bytes_ =
            static_cast<int64_t>(std::max({ prepared.worker_bytes, cooperative_.worker_bytes, flash_.bytes }));
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(workspace, "Default Attention requires externally planned workspace");
        std::array<DLTensor, kOutputPort + 1> descriptors{};
        descriptors[kOutputPort] = *outputs[0];
        SPINE_EXPECT(descriptors[kOutputPort].data, "Default Attention output is unbound");
        const auto dst = reinterpret_cast<uintptr_t>(descriptors[kOutputPort].data);
        for (size_t i = 0; i < input_count_; ++i) {
            descriptors[i] = *inputs[i];
            SPINE_EXPECT(descriptors[i].data, "Default Attention input is unbound");
            const auto src = reinterpret_cast<uintptr_t>(descriptors[i].data);
            SPINE_EXPECT(
                bindings_validated_ || (src <= dst ? dst - src >= bytes_[i] : src - dst >= bytes_[kOutputPort]),
                "Default Attention input/output must not overlap");
        }
        auto * local = static_cast<uint8_t *>(workspace) + cooperative_.shared_bytes + worker_id * worker_bytes_;
        if (flash_.br && worker_num == workers_) {
            attention::ForwardFlash(
                geometry_, flash_, descriptors.data(), input_count_, &descriptors[kOutputPort], worker_id, worker_num,
                context ? context->shared_buffer() : spert::SharedBufferView{}, { local, size_t(worker_bytes_) });
            return;
        }
        if (cooperative_.rows && context && worker_num == workers_ && context->grid_dim() == worker_num &&
            context->grid_dim(1) == 1 && context->grid_dim(2) == 1 &&
            workspace::AlignPadding(reinterpret_cast<uintptr_t>(workspace)) == 0) {
            attention::ForwardCooperative(geometry_, cooperative_, descriptors.data(), input_count_,
                                          &descriptors[kOutputPort], *context, workspace, local);
        } else {
            attention::Forward(geometry_, descriptors.data(), input_count_, &descriptors[kOutputPort], 1, worker_id,
                               worker_num, context ? context->shared_buffer() : spert::SharedBufferView{},
                               { local, size_t(worker_bytes_) });
        }
    }

  private:
    void SetDescriptor(size_t index, const SpineTensorInfo & spec, const DLTensor & live, DLTensor & desc) {
        SPINE_EXPECT(spec.shape.size() == ranks_[index], "Default Attention redispatch cannot change rank");
        bytes_[index] = detail::Layout(spec).span;
        desc          = live;
        desc.data     = nullptr;
    }

    const attention::Selection          selection_;
    const size_t                        input_count_;
    std::array<size_t, kOutputPort + 1> ranks_{}, bytes_{};
    attention::Context                  geometry_{};
    attention::FlashPlan                flash_{};
    attention::CooperativePlan          cooperative_{};
    int64_t                             worker_bytes_{ 0 };
    int64_t                             workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateAttentionDispatch(const OperatorItem &                 item,
                                                         const std::vector<SpineTensorInfo> & inputs,
                                                         const SpineTensorInfo &              output,
                                                         const NativeKernelOptions &          options) {
    const bool swin = item.OpType() == "pd_op.swin_attention";
    SPINE_EXPECT(swin ? inputs.size() == 5 : (inputs.size() == 3 || inputs.size() == 4),
                 "Default Attention requires Q/K/V and an optional mask, or both masks for Swin");
    SPINE_EXPECT(
        (output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16) && options.vector_bits > 0,
        "Default Attention requires floating-point operands and a valid vector length");
    for (const auto & input : inputs) {
        SPINE_EXPECT(input.dtype == output.dtype, "Default Attention requires matching operand types");
    }
    return std::make_unique<SpineAttentionDispatch>(
        attention::Select(AttentionAttributes(item), output.dtype, options.arch, options.vector_bits, swin), inputs,
        output);
}
}  // namespace spacemit::operator_impl
