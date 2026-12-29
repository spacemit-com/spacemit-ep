// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/operator_item.h"
#include "core/core.h"

#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/ir_adapter.h"
#include "backend/default/operator_manager.h"
#include "spacemit_ep_core.h"
#include <new>
#include <optional>

namespace spacemit::operator_impl {
namespace {
SpineTensorInfo Describe(const DLTensor * view) {
    if (!view) {
        return {};
    }
    SPINE_EXPECT(core::IsHostTensor(*view) && view->ndim >= 0 && (!view->ndim || view->shape),
                 "invalid Default tensor metadata");
    core::SpineDims shape;
    if (view->ndim) {
        shape.assign(view->shape, view->shape + view->ndim);
    }
    SpineTensorInfo spec(view->dtype, std::move(shape));
    if (TensorBytes(spec) && view->strides) {
        spec.element_strides.assign(view->strides, view->strides + view->ndim);
    }
    const auto layout = detail::Layout(spec);
    // Compare canonical strides on redispatch. Unused pitches and equivalent
    // ways to describe a compact tensor do not change its storage mapping.
    if (layout.Compact()) {
        spec.element_strides.clear();
    } else {
        std::transform(layout.strides.begin(), layout.strides.end(), spec.element_strides.begin(),
                       [&](int64_t pitch) { return core::StrideInElements(pitch, layout.element_bytes); });
    }
    return spec;
}

// Spatial kernels rely on explicit PIR layout transforms. Internal spatial
// and batch axes may still have independent pitches.
void ValidateSpatialLayout(const OperatorItem & item) {
    const auto format = item.GetStringAttribute("data_format", "NHWC");
    SPINE_EXPECT(format != "NCW" && format != "NCHW" && format != "NCDHW",
                 "Default spatial kernels require an explicit channels-last layout");
    if (format != "NWC" && format != "NHWC" && format != "NDHWC") {
        SPINE_THROW_INVALID_ARGUMENT("unsupported native spatial data_format: {}", format);
    }
}
}  // namespace

struct OperatorItem::Impl {
    Impl(const pir::Operation & op, OperatorSpec registration) : spec(registration), ir(op) {}

    const OperatorSpec spec;

    IRAdapter               ir;
    std::vector<DLTensor *> inputs, outputs;
    std::vector<bool>       constants;

    // A single item can own several dispatch objects over its lifetime. Their
    // effective target and ordered operand/result types must all agree.
    struct Contract {
        struct Input {
            DLDataType      dtype;
            bool            present, constant;
            const void *    base{};
            core::SpineDims constant_shape;
        };

        explicit Contract(const DispatchInputs & args) :
            arch(args.options.arch),
            vector_bits(args.options.vector_bits) {
            inputs.reserve(args.inputs.size());
            for (size_t i = 0; i < args.inputs.size(); ++i) {
                const auto & spec = args.inputs[i];
                auto &       slot =
                    inputs.emplace_back(Input{ spec.dtype, args.item.HasInput(i), args.item.IsConstantInput(i) });
                if (slot.constant) {
                    // Describe removes strides for every compact mapping.
                    SPINE_EXPECT(spec.element_strides.empty(), "Default immutable operands must be compact");
                    slot.base           = args.item.GetInput(i).data;
                    slot.constant_shape = spec.shape;
                }
            }
            outputs.reserve(args.outputs.size());
            for (const auto & spec : args.outputs) {
                outputs.push_back(spec.dtype);
            }
        }

        void Validate(const DispatchInputs & args) const {
            SPINE_EXPECT(args.options.arch == arch && args.options.vector_bits == vector_bits,
                         "Default dispatch target cannot change");
            SPINE_EXPECT(inputs.size() == args.inputs.size() && outputs.size() == args.outputs.size(),
                         "Default dispatch operand/result count cannot change");
            for (size_t i = 0; i < inputs.size(); ++i) {
                const auto & slot = inputs[i];
                const auto & spec = args.inputs[i];
                SPINE_EXPECT(slot.present == args.item.HasInput(i) && slot.constant == args.item.IsConstantInput(i) &&
                                 spec.dtype == slot.dtype,
                             "Default input {} changed presence, constness or dtype", i);
                if (slot.constant) {
                    SPINE_EXPECT(args.item.GetInput(i).data == slot.base && spec.shape == slot.constant_shape &&
                                     spec.element_strides.empty(),
                                 "Default externally owned constants cannot change storage or metadata");
                }
            }
            for (size_t i = 0; i < outputs.size(); ++i) {
                SPINE_EXPECT(args.outputs[i].dtype == outputs[i], "Default output {} changed dtype", i);
            }
        }

        uint64_t                arch;
        int64_t                 vector_bits;
        std::vector<Input>      inputs;
        std::vector<DLDataType> outputs;
    };

    std::optional<Contract>          contract;
    std::unique_ptr<ComputeDispatch> dispatch;
    int64_t                          workers{ 1 };
    bool                             ready{ false };
    bool                             constant_prepared{ false };
    bool                             bindings_validated{ false };
};

OperatorItem::OperatorItem(const pir::Operation & op, OperatorSpec spec) : impl_(std::make_unique<Impl>(op, spec)) {}

OperatorItem::~OperatorItem() = default;

const pir::Operation & OperatorItem::Operation() const {
    return impl_->ir.Operation();
}

void OperatorItem::SetBindingsValidated() {
    impl_->bindings_validated = true;
}

std::vector<DLTensor *> & OperatorItem::GetInputs() {
    return impl_->inputs;
}

const std::vector<DLTensor *> & OperatorItem::GetInputs() const {
    return impl_->inputs;
}

std::vector<DLTensor *> & OperatorItem::GetOutputs() {
    return impl_->outputs;
}

const std::vector<DLTensor *> & OperatorItem::GetOutputs() const {
    return impl_->outputs;
}

std::vector<bool> & OperatorItem::GetConstantInputs() {
    return impl_->constants;
}

size_t OperatorItem::InputCount() const {
    return impl_->inputs.size();
}

size_t OperatorItem::OutputCount() const {
    return impl_->outputs.size();
}

bool OperatorItem::HasInput(size_t i) const {
    return i < InputCount() && impl_->inputs[i];
}

DLTensor & OperatorItem::GetInput(size_t i) const {
    if (!HasInput(i)) {
        SPINE_THROW_INVALID_ARGUMENT("missing Default input slot {}", i);
    }
    return *impl_->inputs[i];
}

DLTensor & OperatorItem::GetOutput(size_t i) const {
    if (i >= OutputCount() || !impl_->outputs[i]) {
        SPINE_THROW_INVALID_ARGUMENT("missing Default output slot");
    }
    return *impl_->outputs[i];
}

bool OperatorItem::IsConstantInput(size_t i) const {
    return HasInput(i) && impl_->constants.at(i);
}

std::string OperatorItem::DispatchName() const {
    return impl_->dispatch ? std::string(impl_->dispatch->Name()) : std::string{};
}

std::string OperatorItem::Name() const {
    return impl_->ir.Name();
}

std::string OperatorItem::OpType() const {
    return impl_->ir.OpType();
}

std::string OperatorItem::Domain() const {
    return impl_->ir.Domain();
}

int64_t OperatorItem::Version() const {
    return impl_->ir.Version();
}

bool OperatorItem::HasAttribute(const std::string & k) const {
    return impl_->ir.Has(k);
}

int64_t OperatorItem::GetIntAttribute(const std::string & k, int64_t d) const {
    return impl_->ir.Int(k, d);
}

float OperatorItem::GetFloatAttribute(const std::string & k, float d) const {
    return impl_->ir.Float(k, d);
}

double OperatorItem::GetDoubleAttribute(const std::string & key, double fallback) const {
    return impl_->ir.Double(key, fallback);
}

bool OperatorItem::GetBoolAttribute(const std::string & k, bool d) const {
    return impl_->ir.Bool(k, d);
}

std::string OperatorItem::GetStringAttribute(const std::string & k, const std::string & d) const {
    return impl_->ir.String(k, d);
}

std::vector<int64_t> OperatorItem::GetIntsAttribute(const std::string & k, const std::vector<int64_t> & d) const {
    return impl_->ir.Ints(k, d);
}

std::vector<float> OperatorItem::GetFloatsAttribute(const std::string & k, const std::vector<float> & d) const {
    return impl_->ir.Floats(k, d);
}

void OperatorItem::Prerun(const NativeKernelOptions & native_options) {
    SPINE_EXPECT(!impl_->constant_prepared, "Default preparation item executes only once");
    for (size_t i = 0; i < InputCount(); ++i) {
        SPINE_EXPECT(!HasInput(i) || IsConstantInput(i), "Default preparation depends on runtime data");
    }
    ConfigureDispatch(native_options, DispatchMode::Prerun);
    const auto                                    bytes = WorkspaceBytes();
    std::unique_ptr<void, decltype(&spert::Free)> workspace(spert::Alloc(bytes), &spert::Free);
    if (bytes && !workspace) {
        throw std::bad_alloc();
    }
    Predict(0, 1, nullptr, workspace.get());
    impl_->constant_prepared = true;
}

void OperatorItem::KernelDispatch(const NativeKernelOptions & native_options) {
    ConfigureDispatch(native_options, DispatchMode::Initial);
}

void OperatorItem::KernelReDispatch(const NativeKernelOptions & native_options) {
    if (!impl_->dispatch) {
        SPINE_THROW_LOGIC_ERROR("Default redispatch requires an existing dispatch");
    }
    ConfigureDispatch(native_options, DispatchMode::Rebind);
}

void OperatorItem::SelectForNewPlan(const NativeKernelOptions & options) {
    SPINE_EXPECT(impl_->contract, "Default new plan requires an established dispatch contract");
    ConfigureDispatch(options, DispatchMode::SelectOnly);
}

void OperatorItem::SwapDispatch(std::unique_ptr<ComputeDispatch> & other) {
    // All plans for this item have the same workers, operand slots and constant storage.
    SPINE_EXPECT(!impl_->constant_prepared, "Default preparation item is immutable");
    SPINE_EXPECT(!impl_->dispatch || impl_->ready, "Default cannot cache an unbound dispatch");
    impl_->dispatch.swap(other);
    impl_->ready = impl_->dispatch != nullptr;
}

void OperatorItem::ConfigureDispatch(const NativeKernelOptions & native_options, DispatchMode mode) {
    const bool initialize = mode != DispatchMode::Rebind;
    SPINE_EXPECT(!impl_->constant_prepared, "Default preparation item is immutable");
    impl_->ready = false;
    SPINE_EXPECT(OutputCount() > 0, "Default executable item requires an output");
    SPINE_EXPECT(impl_->constants.size() == InputCount(), "Default constant flags must preserve input slots");
    if (impl_->spec.layout == LayoutRule::kChannelsLast) {
        ValidateSpatialLayout(*this);
    }
    std::vector<SpineTensorInfo> specs;
    specs.reserve(InputCount());
    for (const auto * input : impl_->inputs) {
        specs.push_back(Describe(input));
    }
    std::vector<SpineTensorInfo> output_specs;
    output_specs.reserve(OutputCount());
    for (size_t i = 0; i < OutputCount(); ++i) {
        output_specs.push_back(Describe(&GetOutput(i)));
    }
    NativeKernelOptions options = native_options;
    if (mode == DispatchMode::Prerun) {
        options.arch             = detail::PreparationArch(options.arch);
        options.workers          = 1;
        options.shared_mem_bytes = 0;
        options.use_triton       = false;
    }
    const DispatchInputs          args{ *this, specs, output_specs, options };
    std::optional<Impl::Contract> first;
    if (impl_->contract) {
        impl_->contract->Validate(args);
    } else {
        first.emplace(args);
    }
    std::unique_ptr<ComputeDispatch> pending;
    if (initialize) {
        SPINE_EXPECT(!impl_->dispatch, "Default kernel selection is initialized only once");
        pending = impl_->spec.create(args);
        if (options.use_triton) {
            pending = WithTritonPlans(std::move(pending));
        }
    }
    auto * dispatch = initialize ? pending.get() : impl_->dispatch.get();
    SPINE_EXPECT(dispatch, "Default item has no dispatch");
    if (mode == DispatchMode::SelectOnly) {
        impl_->dispatch = std::move(pending);
        return;
    }
    dispatch->SetBindingsValidated(impl_->bindings_validated);
    dispatch->ReDispatch(*this, specs, output_specs, options);
    if (first) {
        impl_->contract = std::move(first);
    }
    if (initialize) {
        impl_->dispatch = std::move(pending);
    }
    impl_->workers = options.workers;
    impl_->ready   = true;
}

size_t OperatorItem::WorkspaceBytes() const {
    return impl_->dispatch && impl_->ready ? impl_->dispatch->WorkspaceBytes() : 0;
}

void OperatorItem::Predict(int64_t worker_id, int64_t worker_num, spert::Context * context, void * workspace) {
    SPINE_EXPECT(!impl_->constant_prepared, "Default preparation item executes only once");
    if (!impl_->dispatch || !impl_->ready) {
        SPINE_THROW_LOGIC_ERROR("Default item is not prepared");
    }
    if (worker_num != impl_->workers) {
        SPINE_THROW_INVALID_ARGUMENT("Default worker count changed without redispatch");
    }
    impl_->dispatch->Run(impl_->inputs, impl_->outputs, workspace, worker_id, worker_num, context);
}
}  // namespace spacemit::operator_impl
