// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_binary_broadcast_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_view.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/default/tensor_layout.h"
#include "backend/default/tensor_layout_plan.h"
#include "backend/spine_executor_factory.h"
#include "core/core.h"
#include "framework/constant_buffer.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/frontend_optimize.h"
#include "pir_item_fixture.h"
#include "spacemit_ep_core.h"
#include "spert_arch_info.h"
#include "spine_graph_test_builder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

namespace spacemit::test::executor_lifecycle {
namespace {
using Dims    = core::SpineDims;
using Builder = onnxruntime::spacemit::SpineGraphTestBuilder;
using Item    = operator_impl::OperatorItem;

class Buffer {
  public:
    Buffer(DLDataType dtype, Dims shape) : dtype_(dtype), shape_(std::move(shape)) { Reset(); }

    Buffer(const Buffer &)             = delete;
    Buffer & operator=(const Buffer &) = delete;

    void Reset() {
        const auto bytes = core::DTypeBytes(dtype_);
        const auto count = Count();
        storage_.assign(guard + count * bytes + guard, poison);
        view = core::MakeTensor(storage_.data() + guard, dtype_, shape_.size(), shape_.data());
    }

    int64_t Count() const { return core::ShapeSize(shape_); }

    const Dims & Shape() const { return shape_; }

    DLDataType Type() const { return dtype_; }

    void Set(int64_t i, double value) {
        switch (core::DTypeKey(dtype_)) {
            case core::DTypeKey(core::dtype::kFloat32):
                Store<float>(i, value);
                break;
            case core::DTypeKey(core::dtype::kFloat16):
                Store<_spe_fp16_>(i, value);
                break;
            case core::DTypeKey(core::dtype::kInt8):
                Store<int8_t>(i, value);
                break;
            case core::DTypeKey(core::dtype::kInt64):
                Store<int64_t>(i, value);
                break;
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported lifecycle test dtype");
        }
    }

    double Get(int64_t i) const {
        switch (core::DTypeKey(dtype_)) {
            case core::DTypeKey(core::dtype::kFloat32):
                return Load<float>(i);
            case core::DTypeKey(core::dtype::kFloat16):
                return Load<_spe_fp16_>(i);
            case core::DTypeKey(core::dtype::kInt8):
                return Load<int8_t>(i);
            case core::DTypeKey(core::dtype::kInt64):
                return Load<int64_t>(i);
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported lifecycle test dtype");
        }
    }

    void ExpectGuards() const {
        const auto payload = static_cast<size_t>(Count() * core::DTypeBytes(dtype_));
        for (size_t i = 0; i < guard; ++i) {
            ASSERT_EQ(storage_[i], poison) << "leading guard " << i;
            ASSERT_EQ(storage_[guard + payload + i], poison) << "trailing guard " << i;
        }
    }

    std::vector<uint8_t> Snapshot() const { return storage_; }

    void ExpectUnchanged(const std::vector<uint8_t> & before) const { EXPECT_EQ(storage_, before); }

    DLTensor view{};

  private:
    template <typename T> void Store(int64_t i, double value) {
        T typed = static_cast<T>(value);
        std::memcpy(storage_.data() + guard + static_cast<size_t>(i) * sizeof(T), &typed, sizeof(T));
    }

    template <typename T> double Load(int64_t i) const {
        T value;
        std::memcpy(&value, storage_.data() + guard + static_cast<size_t>(i) * sizeof(T), sizeof(T));
        return static_cast<double>(value);
    }

    static constexpr size_t  guard  = 64;
    static constexpr uint8_t poison = 0xa5;
    DLDataType               dtype_;
    Dims                     shape_;
    std::vector<uint8_t>     storage_;
};

SpineArchInfoDef DefaultArch() {
    const auto       info = spert::backend_info(spert::default_backend());
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, SpineCoreArchID(info.core_arch_id));
    return arch;
}

std::unique_ptr<framework::SpineGraphExecutor> CompileGraph(std::unique_ptr<framework::SpineGraph>  graph,
                                                            const std::map<std::string, Buffer *> & inputs,
                                                            const std::map<std::string, Buffer *> & initializers) {
    for (const auto & [name, buffer] : initializers) {
        auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        data->set_name(name);
        switch (core::DTypeKey(buffer->Type())) {
            case core::DTypeKey(core::dtype::kFloat32):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
                break;
            case core::DTypeKey(core::dtype::kInt8):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
                break;
            case core::DTypeKey(core::dtype::kInt64):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
                break;
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported lifecycle test initializer dtype");
        }
        for (auto dim : buffer->Shape()) {
            data->add_dims(dim);
        }
        data->set_raw_data(buffer->view.data, buffer->Count() * core::DTypeBytes(buffer->Type()));
        graph->AddInitializerData(std::move(data), true);
    }
    backend::SpineExecutorConfiguration config;
    config.kind                   = backend::SpineImplBackendKind::kDefaultImpl;
    config.runtime.num_threads    = 3;
    config.runtime.core_arch_info = DefaultArch();
    auto executor                 = backend::CreateSpineGraphExecutor(std::move(graph), config);
    executor->Compile();
    std::vector<const DLTensor *> bindings;
    for (const auto & name : executor->GetOrderedInputs()) {
        const auto found = inputs.find(name);
        bindings.push_back(found == inputs.end() ? nullptr : &found->second->view);
    }
    executor->BindInputs(bindings);
    executor->PrepareForRun();
    return executor;
}

const Item & FindItem(const framework::SpineGraphExecutor & executor, const std::string & kind) {
    const auto & owner = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(executor);
    for (size_t i = 0; i < owner.OperatorCount(); ++i) {
        if (owner.OperatorAt(i).OpType() == kind) {
            return owner.OperatorAt(i);
        }
    }
    SPINE_THROW_INVALID_ARGUMENT("missing operation {}", kind);
}

int64_t BroadcastIndex(int64_t flat, const core::SpineDims & output, const core::SpineDims & input) {
    int64_t index = 0, stride = 1;
    for (size_t axis = output.size(); axis > 0; --axis) {
        const int64_t coordinate = flat % output[axis - 1];
        flat /= output[axis - 1];
        if (axis > output.size() - input.size()) {
            const int64_t extent = input[axis - 1 - (output.size() - input.size())];
            if (extent != 1) {
                index += coordinate * stride;
            }
            stride *= extent;
        }
    }
    return index;
}

template <typename T> void CheckSoftmaxWorkspaceFallback(DLDataType dtype, float tolerance) {
    const core::SpineDims shape{ 2, 5, 19 };
    std::vector<T>        input(190), output(192, T(-999.f));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = T(float(int(i % 17) - 8) * .25f);
    }
    auto                    x = core::MakeTensor(input.data(), dtype, shape.size(), shape.data());
    auto                    y = core::MakeTensor(output.data() + 1, dtype, shape.size(), shape.data());
    PirItems                ops;
    const pir::AttributeMap attrs{
        { "axis", ops.builder.int64_attr(1) }
    };
    auto                                              item = ops.Wire("pd_op.softmax", { &x }, { &y }, {}, attrs);
    const std::vector<operator_impl::SpineTensorInfo> specs{
        { dtype, shape }
    };
    const operator_impl::SpineTensorInfo result{ dtype, shape };
    for (size_t capacity : { size_t(0), size_t(8), size_t(65), size_t(160) }) {
        SCOPED_TRACE(capacity);
        std::fill(output.begin(), output.end(), T(-999.f));
        operator_impl::NativeKernelOptions options;
        options.workers          = 3;
        options.shared_mem_bytes = capacity;
        auto dispatch            = operator_impl::CreateSoftmaxDispatch(*item, specs, result, options);
        dispatch->ReDispatch(*item, specs, result, options);
        constexpr size_t     guard = 64;
        std::vector<uint8_t> scratch(guard + dispatch->WorkspaceBytes() + guard, 0xa5);
        for (int64_t worker = 0; worker < options.workers; ++worker) {
            dispatch->Run(item->GetInputs(), item->GetOutputs(), scratch.data() + guard, worker, options.workers,
                          nullptr);
        }
        EXPECT_EQ(float(output.front()), -999.f);
        EXPECT_EQ(float(output.back()), -999.f);
        for (int64_t outer = 0; outer < 2; ++outer) {
            for (int64_t inner = 0; inner < 19; ++inner) {
                double sum = 0;
                for (int64_t channel = 0; channel < 5; ++channel) {
                    sum += std::exp(double(float(input[(outer * 5 + channel) * 19 + inner])));
                }
                for (int64_t channel = 0; channel < 5; ++channel) {
                    const int64_t index    = (outer * 5 + channel) * 19 + inner;
                    const double  expected = std::exp(double(float(input[index]))) / sum;
                    EXPECT_NEAR(float(output[index + 1]), expected, tolerance);
                }
            }
        }
        EXPECT_TRUE(std::all_of(scratch.begin(), scratch.begin() + guard, [](auto v) { return v == 0xa5; }));
        EXPECT_TRUE(std::all_of(scratch.end() - guard, scratch.end(), [](auto v) { return v == 0xa5; }));
    }
}

TEST(DefaultTensorLayout, ValidatesPitchesAndIgnoresSingletonOrEmptyAxes) {
    const Dims shape{ 2, 3, 4 }, valid{ 80, 32, 4 }, overlap{ 64, 32, 4 }, inner{ 96, 32, 8 }, zero{ 96, 0, 4 };
    EXPECT_EQ(operator_impl::TensorLayout(shape, core::dtype::kFloat32, valid.data()).span, 160);
    EXPECT_THROW(operator_impl::TensorLayout(shape, core::dtype::kFloat32, overlap.data()), std::exception);
    EXPECT_THROW(operator_impl::TensorLayout(shape, core::dtype::kFloat32, inner.data()), std::exception);
    EXPECT_THROW(operator_impl::TensorLayout(shape, core::dtype::kFloat32, zero.data()), std::exception);

    const Dims                        unit_shape{ 2, 3, 1 }, unit_pitches{ 64, 16, -99 };
    const operator_impl::TensorLayout layout(unit_shape, core::dtype::kFloat32, unit_pitches.data());
    EXPECT_EQ(layout.strides.back(), 4);
    EXPECT_EQ(layout.Offset(4), 80);
    const Dims empty{ INT64_MAX, 0, INT64_MAX }, unused{ -1, 0, -7 };
    EXPECT_EQ(operator_impl::TensorLayout(empty, core::dtype::kFloat32, unused.data()).span, 0);
}

TEST(DefaultPhysicalViews, ReshapePreservesPhysicalChunksOrRequiresMaterialization) {
    const Dims                        unit_shape{ 2, 3, 1 }, unit_pitches{ 64, 16, 4 };
    const operator_impl::TensorLayout unit_source(unit_shape, core::dtype::kFloat32, unit_pitches.data());
    operator_impl::TensorLayout       result;
    EXPECT_FALSE(unit_source.TryReshape({ 2, 3 }, core::dtype::kFloat32, result));
    EXPECT_TRUE(unit_source.TryReshape({ 2, 3, 1, 1 }, core::dtype::kFloat32, result));
    for (int64_t i = 0; i < unit_source.count; ++i) {
        EXPECT_EQ(unit_source.Offset(i), result.Offset(i));
    }

    const Dims                        shape{ 2, 3, 4 }, pitches{ 128, 32, 4 };
    const operator_impl::TensorLayout source(shape, core::dtype::kFloat32, pitches.data());
    EXPECT_TRUE(source.TryReshape({ 2, 3, 2, 2 }, core::dtype::kFloat32, result));
    EXPECT_FALSE(source.TryReshape({ 2, 12 }, core::dtype::kFloat32, result));
    EXPECT_FALSE(source.SameMapping(operator_impl::TensorLayout(shape, core::dtype::kFloat32), core::dtype::kFloat32));
}

TEST(GraphBoundaryLayout, WholeGraphPortsRemainCompact) {
    Builder    builder("compact_default_boundary");
    const Dims shape{ 2, 3, 4 }, pitches{ 24, 8, 1 };
    builder.AddInput("x", shape, core::dtype::kFloat32);
    builder.AddOutput("y", shape, core::dtype::kFloat32);
    builder.AddNode("relu", "Relu", { "x" }, { "y" });
    backend::SpineExecutorConfiguration config;
    config.kind   = backend::SpineImplBackendKind::kDefaultImpl;
    auto executor = backend::CreateSpineGraphExecutor(builder.Build(), config);
    executor->Compile();
    std::array<float, 64> input{}, output{};
    for (size_t i = 0; i < 24; ++i) {
        input[i] = static_cast<float>(static_cast<int>(i) - 12);
    }
    auto x = core::MakeTensor(input.data(), core::dtype::kFloat32, shape.size(), shape.data(), pitches.data());
    EXPECT_THROW(executor->BindInputs({ &x }), std::exception);
    x.strides = nullptr;
    executor->BindInputs({ &x });
    executor->PrepareForRun();
    auto y = core::MakeTensor(output.data(), core::dtype::kFloat32, shape.size(), shape.data(), pitches.data());
    EXPECT_THROW(executor->BindOutputs({ &y }), std::exception);
    y.strides = nullptr;
    executor->BindOutputs({ &y });
    ASSERT_TRUE(executor->Predict().ok());
    for (size_t i = 0; i < 24; ++i) {
        EXPECT_EQ(output[i], std::max(input[i], 0.f));
    }
}

TEST(DefaultPartition, StaticReplicasShareOneCopyBeforeConcurrentFirstRun) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("static_replicas");
    builder.AddInput("x", { 4 }, dtype);
    builder.AddInitializer("bias", { 4 }, dtype);
    builder.AddTensor("a", { 4 }, dtype);
    builder.AddOutput("y", { 4 }, dtype);
    builder.AddNode("add", "Add", { "x", "bias" }, { "a" }).SetSinceVersion(13);
    builder.AddNode("mul", "Mul", { "a", "bias" }, { "y" }).SetSinceVersion(13);
    auto graph = builder.Build();
    auto bias  = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    bias->set_name("bias");
    bias->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT);
    bias->add_dims(4);
    const float values[]{ 1, 2, 3, 4 };
    bias->set_raw_data(values, sizeof(values));
    std::weak_ptr<const ONNX_NAMESPACE::TensorProto> source = bias;
    graph->AddInitializerData(std::move(bias), true);
    auto executors = backend::CompilePartition(std::move(graph), {}, { "x" }, { "y" }, 2);
    EXPECT_TRUE(source.expired());
    using Default      = operator_impl::SpineDefaultGraphExecutor;
    const auto & first = dynamic_cast<const Default &>(*executors[0]);
    ASSERT_EQ(first.PreparedConstantCount(), 1u);
    EXPECT_EQ(first.AdoptedConstantBytes(), 0u);
    const void * constant = first.PreparedConstantData(0);
    ASSERT_NE(constant, nullptr);
    for (const auto & executor : executors) {
        auto & instance = dynamic_cast<const Default &>(*executor);
        EXPECT_EQ(instance.GetOutputInfo("y").shape, Dims{ 4 });
        EXPECT_GT(instance.TemporaryBytes(), 0u);
        EXPECT_EQ(FindItem(instance, "pd_op.add").GetInput(1).data, constant);
        EXPECT_EQ(FindItem(instance, "pd_op.multiply").GetInput(1).data, constant);
    }
    EXPECT_NE(FindItem(first, "pd_op.add").GetOutput(0).data, FindItem(*executors[1], "pd_op.add").GetOutput(0).data);
    auto run = [&](size_t i) {
        auto &       executor     = *executors[i];
        const auto * intermediate = FindItem(executor, "pd_op.add").GetOutput(0).data;
        Buffer       a(dtype, { 4 }), b(dtype, { 4 }), y(dtype, { 4 });
        for (auto * x : { &a, &b }) {
            for (int j = 0; j < 4; ++j) {
                x->Set(j, (x == &a ? 1 : 10) + i);
            }
            executor.BindInputs({ &x->view });
            executor.PrepareForRun();
            executor.BindOutputs({ &y.view });
            ASSERT_TRUE(executor.Predict().ok());
            EXPECT_EQ(FindItem(executor, "pd_op.add").GetOutput(0).data, intermediate);
            for (int j = 0; j < 4; ++j) {
                EXPECT_EQ(y.Get(j), (x->Get(j) + values[j]) * values[j]);
            }
        }
    };
    auto first_run = std::async(std::launch::async, run, 0);
    run(1);
    first_run.get();
    Buffer wrong(dtype, { 5 });
    executors[0]->BindInputs({ &wrong.view });
    EXPECT_THROW(executors[0]->PrepareForRun(), std::exception);
}

TEST(DefaultPartition, FoldedConstantIsAdoptedAndProtectedAcrossReplicas) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("folded_partition");
    builder.AddInput("x", { 4 }, dtype);
    builder.AddInitializer("a", { 4 }, dtype);
    builder.AddInitializer("b", { 4 }, dtype);
    builder.AddTensor("sum", { 4 }, dtype);
    builder.AddOutput("w", { 4 }, dtype);
    builder.AddOutput("y", { 4 }, dtype);
    builder.AddNode("sum", "Add", { "a", "b" }, { "sum" }).SetSinceVersion(13);
    builder.AddNode("relu", "Relu", { "sum" }, { "w" });
    builder.AddNode("output", "Mul", { "w", "x" }, { "y" }).SetSinceVersion(13);
    auto        graph = builder.Build();
    const float data[]{ -1, 2, 3, -4 };
    for (auto name : { "a", "b" }) {
        auto source = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        source->set_name(name);
        source->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT);
        source->add_dims(4);
        source->set_raw_data(data, sizeof(data));
        graph->AddInitializerData(std::move(source), true);
    }
    auto   executors = backend::CompilePartition(std::move(graph), {}, { "x" }, { "w", "y" }, 2);
    auto & first     = dynamic_cast<operator_impl::SpineDefaultGraphExecutor &>(*executors[0]);
    auto & second    = dynamic_cast<operator_impl::SpineDefaultGraphExecutor &>(*executors[1]);
    EXPECT_EQ(first.PreparedConstantCount(), 1u);
    EXPECT_EQ(first.AdoptedConstantBytes(), sizeof(data));
    const void * weights = first.PreparedConstantData(0);
    EXPECT_EQ(second.PreparedConstantData(0), weights);
    Buffer x(dtype, { 4 }), w(dtype, { 4 }), y(dtype, { 4 });
    for (int i = 0; i < 4; ++i) {
        x.Set(i, 3);
    }
    first.BindInputs({ &x.view });
    first.PrepareForRun();
    auto overlap = y.view;
    overlap.data = static_cast<uint8_t *>(const_cast<void *>(weights)) + sizeof(float);
    first.BindOutputs({ &w.view, &overlap });
    EXPECT_THROW((void) first.Predict(), std::exception);
    first.BindOutputs({ &w.view, &y.view });
    ASSERT_TRUE(first.Predict().ok());
    w.Set(1, -1000);
    executors[0].reset();
    second.BindInputs({ &x.view });
    second.PrepareForRun();
    second.BindOutputs({ &w.view, &y.view });
    ASSERT_TRUE(second.Predict().ok());
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(w.Get(i), std::max(0.f, 2 * data[i]));
        EXPECT_EQ(y.Get(i), 3 * w.Get(i));
    }
}

TEST(DefaultPartition, LargeConstantsStaggerCacheSetOffsetsAndDynamicFailureReusesPacked) {
    // Part 1: Deterministic cache-set staggering across adopted and executor-allocated large constants.
    {
        const auto         dtype = core::dtype::kFloat32;
        constexpr int64_t  count = 131072;  // 512 KiB stagger threshold
        std::vector<float> w0(count), w1(count), fa(count), fb(count);
        for (int64_t i = 0; i < count; ++i) {
            w0[i] = static_cast<float>((i % 17) - 8);
            w1[i] = static_cast<float>((i % 13) - 6) * 0.5f;
            fa[i] = static_cast<float>((i % 11) - 5) * 0.25f;
            fb[i] = static_cast<float>((i % 7) - 3) * 0.25f;
        }
        const auto build_graph = [&]() {
            Builder builder("staggered_large_constants");
            builder.AddInput("x", { count }, dtype);
            builder.AddInitializer("small_bias", { 1 }, dtype);
            builder.AddInitializer("w0", { count }, dtype);
            builder.AddInitializer("w1", { count }, dtype);
            builder.AddInitializer("fa", { count }, dtype);
            builder.AddInitializer("fb", { count }, dtype);
            builder.AddTensor("folded", { count }, dtype);
            builder.AddTensor("s0", { count }, dtype);
            builder.AddTensor("s1", { count }, dtype);
            builder.AddTensor("s2", { count }, dtype);
            builder.AddOutput("y", { count }, dtype);
            builder.AddNode("fold_add", "Add", { "fa", "fb" }, { "folded" }).SetSinceVersion(13);
            builder.AddNode("add_small", "Add", { "x", "small_bias" }, { "s0" }).SetSinceVersion(13);
            builder.AddNode("add_w0", "Add", { "s0", "w0" }, { "s1" }).SetSinceVersion(13);
            builder.AddNode("add_w1", "Add", { "s1", "w1" }, { "s2" }).SetSinceVersion(13);
            builder.AddNode("add_folded", "Add", { "s2", "folded" }, { "y" }).SetSinceVersion(13);
            auto graph      = builder.Build();
            auto attach_f32 = [&](const char * name, const std::vector<float> & values) {
                auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
                proto->set_name(name);
                proto->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT);
                proto->add_dims(static_cast<int64_t>(values.size()));
                proto->set_raw_data(values.data(), values.size() * sizeof(float));
                graph->AddInitializerData(std::move(proto), true);
            };
            attach_f32("small_bias", { 1.5f });
            attach_f32("w0", w0);
            attach_f32("w1", w1);
            attach_f32("fa", fa);
            attach_f32("fb", fb);
            return graph;
        };
        const auto check_large = [](const void * ptr) -> uintptr_t {
            EXPECT_NE(ptr, nullptr);
            const auto addr = reinterpret_cast<uintptr_t>(ptr);
            EXPECT_EQ(addr % SPINE_CACHE_LINE, 0u);
            EXPECT_EQ(addr % framework::kConstantStaggerUnit, 0u);
            EXPECT_EQ(addr % (2 * framework::kConstantStaggerUnit), framework::kConstantStaggerUnit);
            EXPECT_NE(addr % 4096u, 0u);
            EXPECT_NE(addr % framework::kConstantStaggerPeriod, 0u);
            return addr;
        };
        auto   executors = backend::CompilePartition(build_graph(), {}, { "x" }, { "y" }, 1);
        auto & executor  = dynamic_cast<operator_impl::SpineDefaultGraphExecutor &>(*executors[0]);
        ASSERT_EQ(executor.PreparedConstantCount(), 4u);
        EXPECT_EQ(executor.AdoptedConstantBytes(), static_cast<size_t>(count) * sizeof(float));
        const auto                a0 = check_large(executor.OperatorAt(1).GetInput(1).data);
        const auto                a1 = check_large(executor.OperatorAt(2).GetInput(1).data);
        const auto                af = check_large(executor.OperatorAt(3).GetInput(1).data);
        const std::set<uintptr_t> bands{ a0 % framework::kConstantStaggerPeriod, a1 % framework::kConstantStaggerPeriod,
                                         af % framework::kConstantStaggerPeriod };
        EXPECT_EQ(bands.size(), 3u);
    }

    // Part 2: Dynamic partition failure reuses packed weight storage after first replica dies.
    {
        const auto dtype = core::dtype::kFloat32;
        Builder    builder("dynamic_packed");
        builder.AddInput("x", { -1, 2 }, dtype);
        builder.AddInitializer("w", { 2, 2 }, dtype);
        builder.AddOutput("y", { -1, 2 }, dtype);
        builder.AddNode("mm", "MatMul", { "x", "w" }, { "y" }).SetSinceVersion(13);
        auto graph = builder.Build();
        auto w     = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        w->set_name("w");
        w->set_data_type(ONNX_NAMESPACE::TensorProto::FLOAT);
        w->add_dims(2);
        w->add_dims(2);
        const float weights[]{ 1, 0, 0, 2 };
        w->set_raw_data(weights, sizeof(weights));
        std::weak_ptr<const ONNX_NAMESPACE::TensorProto> source = w;
        graph->AddInitializerData(std::move(w), true);
        backend::SpineExecutorConfiguration config;
        config.runtime.core_arch_info         = DefaultArch();
        config.default_impl.shape_bucket_size = 1;
        auto executors = backend::CompilePartition(std::move(graph), config, { "x" }, { "y" }, 2);
        EXPECT_TRUE(source.expired());
        using Default         = operator_impl::SpineDefaultGraphExecutor;
        auto &       executor = dynamic_cast<Default &>(*executors[1]);
        const auto & first    = dynamic_cast<const Default &>(*executors[0]);
        EXPECT_THROW(executor.GetOutputInfo(0), std::exception);
        const auto * prepared = FindItem(first, "pd_op.matmul_mmt4d_constant").GetInput(1).data;
        ASSERT_NE(prepared, nullptr);
        EXPECT_EQ(prepared, FindItem(executor, "pd_op.matmul_mmt4d_constant").GetInput(1).data);
        executors[0].reset();
        for (int64_t rows : { 1, 3, 1 }) {
            Buffer x(dtype, { rows, 2 }), y(dtype, { rows, 2 });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, i + 1);
            }
            executor.BindInputs({ &x.view });
            executor.PrepareForRun();
            EXPECT_EQ(prepared, FindItem(executor, "pd_op.matmul_mmt4d_constant").GetInput(1).data);
            executor.BindOutputs({ &y.view });
            ASSERT_TRUE(executor.Predict().ok());
            for (int64_t i = 0; i < y.Count(); ++i) {
                EXPECT_EQ(y.Get(i), x.Get(i) * (1 + i % 2));
            }
            if (rows == 3) {
                Buffer invalid(dtype, { 1, 3 });
                executor.BindInputs({ &invalid.view });
                EXPECT_THROW(executor.PrepareForRun(), std::exception);
                EXPECT_THROW(executor.GetOutputInfo(0), std::exception);
            }
        }
    }
}

TEST(DefaultTensorLayoutPlan, ExternalPortsCannotOverlapInternalArenaOrPersistentConstants) {
    // 1. External output and external input cannot alias internal arena storage.
    {
        Buffer  x(core::dtype::kFloat32, { 2, 4 }), y(core::dtype::kFloat32, { 2, 4 });
        Builder builder("arena_boundary_ownership");
        builder.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        builder.AddTensor("a", { 2, 4 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        builder.AddNode("relu", "Relu", { "x" }, { "a" });
        builder.AddNode("neg", "Neg", { "a" }, { "y" });
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i + 1);
        }
        auto   executor = CompileGraph(builder.Build(),
                                       {
                                         { "x", &x }
        },
                                       {});
        auto * internal = static_cast<uint8_t *>(FindItem(*executor, "pd_op.relu").GetOutput(0).data) + sizeof(float);

        auto alias_out = y.view;
        alias_out.data = internal;
        executor->BindOutputs({ &alias_out });
        EXPECT_THROW(executor->Predict(), std::exception);

        executor->BindOutputs({ &y.view });
        ASSERT_TRUE(executor->Predict().ok());

        auto alias_in = x.view;
        alias_in.data = internal;
        executor->BindInputs({ &alias_in });
        EXPECT_THROW(executor->Predict(), std::exception);

        executor->BindInputs({ &x.view });
        ASSERT_TRUE(executor->Predict().ok());
        for (int64_t i = 0; i < y.Count(); ++i) {
            EXPECT_EQ(y.Get(i), -x.Get(i));
        }
        y.ExpectGuards();
    }

    // 2. External input cannot borrow persistent preparation storage.
    {
        Builder builder("persistent_boundary_ownership");
        builder.AddInput("x", { 2, 4 }, core::dtype::kFloat32);
        builder.AddInitializer("a", { 2, 2 }, core::dtype::kFloat32);
        builder.AddInitializer("b", { 2, 2 }, core::dtype::kFloat32);
        builder.AddTensor("constant", { 2, 4 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 4 }, core::dtype::kFloat32);
        builder.AddNode("concat", "Concat", { "a", "b" }, { "constant" }).AddAttribute("axis", 1);
        builder.AddNode("add", "Add", { "x", "constant" }, { "y" });
        Buffer x(core::dtype::kFloat32, { 2, 4 }), a(core::dtype::kFloat32, { 2, 2 }),
            b(core::dtype::kFloat32, { 2, 2 }), y(core::dtype::kFloat32, { 2, 4 });
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i + 1);
        }
        for (int64_t i = 0; i < a.Count(); ++i) {
            a.Set(i, 2);
            b.Set(i, 3);
        }
        auto         executor = CompileGraph(builder.Build(),
                                             {
                                         { "x", &x }
        },
                                             { { "a", &a }, { "b", &b } });
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        ASSERT_GT(owner.PreparedConstantCount(), 0u);
        auto alias = x.view;
        alias.data = const_cast<void *>(owner.PreparedConstantData(0));
        executor->BindInputs({ &alias });
        executor->BindOutputs({ &y.view });
        EXPECT_THROW(executor->Predict(), std::exception);
        executor->BindInputs({ &x.view });
        ASSERT_TRUE(executor->Predict().ok());
        for (int64_t i = 0; i < y.Count(); ++i) {
            EXPECT_EQ(y.Get(i), x.Get(i) + (i % 4 < 2 ? 2 : 3));
        }
    }
}

TEST(DefaultTensorLayoutPlan, PrepareForRunRejectsOldArenaBorrowBeforeGrowth) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("reject_borrowed_old_arena");
    builder.AddInput("w", { -1, 4 }, dtype);
    builder.AddInput("x", { 1, 4 }, dtype);
    builder.AddTensor("a", { -1, 4 }, dtype);
    builder.AddOutput("y", { -1, 4 }, dtype);
    builder.AddNode("relu", "Relu", { "w" }, { "a" });
    builder.AddNode("add", "Add", { "a", "x" }, { "y" }).SetSinceVersion(13);

    framework::SpineExecutorOptions rt;
    rt.num_threads    = 2;
    rt.core_arch_info = DefaultArch();
    operator_impl::SpineDefaultGraphExecutor executor(builder.Build(), rt);
    executor.Compile();

    Buffer w_small(dtype, { 4, 4 }), x(dtype, { 1, 4 }), y_small(dtype, { 4, 4 });
    for (int64_t i = 0; i < w_small.Count(); ++i) {
        w_small.Set(i, i + 1);
    }
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, 2);
    }
    executor.BindInputs({ &w_small.view, &x.view });
    executor.PrepareForRun();
    executor.BindOutputs({ &y_small.view });
    ASSERT_TRUE(executor.Predict().ok());

    void * const old_internal = FindItem(executor, "pd_op.relu").GetOutput(0).data;
    const size_t old_cap      = executor.ArenaCapacityBytes();
    ASSERT_NE(old_internal, nullptr);
    ASSERT_GT(old_cap, 0u);

    Buffer w_big(dtype, { 256, 4 }), y_big(dtype, { 256, 4 });
    for (int64_t i = 0; i < w_big.Count(); ++i) {
        w_big.Set(i, 1);
    }
    DLTensor borrowed_x = x.view;
    borrowed_x.data     = old_internal;
    executor.BindInputs({ &w_big.view, &borrowed_x });
    EXPECT_THROW(executor.PrepareForRun(), std::exception);
    EXPECT_EQ(executor.TemporaryBytes(), 0u);
    EXPECT_EQ(executor.WorkspaceBytes(), 0u);
    EXPECT_EQ(executor.ArenaCapacityBytes(), old_cap);
    EXPECT_THROW((void) executor.Predict(), std::exception);

    executor.BindInputs({ &w_big.view, &x.view });
    executor.PrepareForRun();
    executor.BindOutputs({ &y_big.view });
    ASSERT_TRUE(executor.Predict().ok());
    for (int64_t i = 0; i < y_big.Count(); ++i) {
        EXPECT_EQ(y_big.Get(i), 3.0);
    }
}

TEST(DefaultTensorLayoutPlan, AttentionKeepsPitchedQkvSplitViews) {
    namespace fe = cinn::tile_compiler;
    for (int64_t s : { 1, 5 }) {
        SCOPED_TRACE(s);
        const auto f32 = core::dtype::kFloat32;
        const Dims heads{ 1, 2, s, 3 };
        Builder    b("pitched_qkv");
        b.AddInput("x", { s, 2, 9 }, f32);
        b.AddInput("scale", {}, f32);
        b.AddTensor("qkv", { s, 2, 9 }, f32);
        b.AddNode("qkv", "Relu", { "x" }, { "qkv" });
        for (const auto * name : { "q", "k", "v" }) {
            b.AddTensor(name, { s, 2, 3 }, f32);
        }
        auto & split = b.AddNode("split", "Split", { "qkv" }, { "q", "k", "v" });
        split.AddAttribute("axis", 2);
        split.AddAttribute("split", Dims{ 3, 3, 3 });
        for (const std::string name : { "q", "v" }) {
            b.AddTensor(name + "t", { 2, s, 3 }, f32);
            b.AddNode(name + "t", "Transpose", { name }, { name + "t" }).AddAttribute("perm", Dims{ 1, 0, 2 });
            b.AddTensor(name + "4", heads, f32);
            b.AddNode(name + "4", "Unsqueeze", { name + "t" }, { name + "4" }).AddAttribute("axes", Dims{ 0 });
        }
        b.AddTensor("k4", { 1, s, 2, 3 }, f32);
        b.AddNode("k4", "Unsqueeze", { "k" }, { "k4" }).AddAttribute("axes", Dims{ 0 });
        b.AddTensor("scaled", { 1, s, 2, 3 }, f32);
        b.AddNode("scaled", "Mul", { "k4", "scale" }, { "scaled" });
        b.AddTensor("kt", { 1, 2, 3, s }, f32);
        b.AddNode("kt", "Transpose", { "scaled" }, { "kt" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });
        b.AddTensor("dot", { 1, 2, s, s }, f32);
        b.AddNode("dot", "MatMul", { "q4", "kt" }, { "dot" });
        b.AddTensor("p", { 1, 2, s, s }, f32);
        b.AddNode("p", "Softmax", { "dot" }, { "p" }).AddAttribute("axis", -1);
        b.AddTensor("ctx", heads, f32);
        b.AddNode("ctx", "MatMul", { "p", "v4" }, { "ctx" });
        b.AddTensor("out", { 1, s, 2, 3 }, f32);
        b.AddNode("out", "Transpose", { "ctx" }, { "out" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
        b.AddOutput("y", { s, 6 }, f32);
        b.AddNode("y", "Reshape", { "out" }, { "y" }).AddAttribute("shape", Dims{ s, 6 });
        auto graph = b.Build();
        auto g     = fe::SpineGraphImporter::Import(*graph);
        fe::FrontendOptimizer::Optimize(g);
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(g);
        int splits = 0, attentions = 0, permutes = 0;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.split") {
                ++splits;
                EXPECT_TRUE(plan.AliasOnly(&op));
            } else if (op.name() == "pd_op.attention") {
                ++attentions;
                EXPECT_EQ(pir::ValueDims(op.result(0)), heads);
                EXPECT_TRUE(pir::ValueDtype(op.result(0)).isa<pir::Float16Type>());
            } else if (op.name() == "pd_op.permute_single_axis") {
                ++permutes;
            }
        }
        EXPECT_EQ(splits, 1);
        EXPECT_EQ(attentions, 1);
        EXPECT_EQ(permutes, s == 1 ? 0 : 4);
        EXPECT_TRUE(pir::ValueDtype(g.outputs.at(0)).isa<pir::Float32Type>());
    }
}

TEST(DefaultTensorLayoutPlan, QkvSplitReshapeRopeRank3AttentionIsZeroCopy) {
    namespace fe        = cinn::tile_compiler;
    constexpr int64_t S = 5, H = 3, D = 10, Half = 5, C = H * D;
    const auto        f32 = core::dtype::kFloat32;
    for (bool direct_split : { false, true }) {
        SCOPED_TRACE(direct_split ? "direct_split_axis1_with_id_splits_and_kscale" : "transpose_split_axis0");
        Builder b("vit_zero_copy_qkv_rope");
        b.AddInput("x", { S, 3 * C }, f32);
        b.AddInitializer("cos", { S, 1, D }, f32);
        b.AddInitializer("sin", { S, 1, D }, f32);
        b.AddInitializer("r_qkv", { 4 }, core::dtype::kInt64);
        b.AddInitializer("r_out", { 2 }, core::dtype::kInt64);
        if (direct_split) {
            b.AddInitializer("attn_scale", {}, f32);
        }
        b.AddTensor("qkv", { S, 3 * C }, f32);
        b.AddNode("relu", "Relu", { "x" }, { "qkv" });
        b.AddTensor("qkv4", { S, 3, H, D }, f32);
        b.AddNode("r1", "Reshape", { "qkv", "r_qkv" }, { "qkv4" });
        if (direct_split) {
            for (const auto * n : { "q0", "k0", "v0" }) {
                b.AddTensor(n, { S, 1, H, D }, f32);
            }
            auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
            sp.AddAttribute("axis", 1);
            sp.AddAttribute("split", Dims{ 1, 1, 1 });
            for (const auto * n : { "q", "k" }) {
                b.AddTensor(std::string(n) + "0_t", { 1, S, H, D }, f32);
                b.AddNode(std::string("tr_") + n + "0", "Transpose", { std::string(n) + "0" },
                          { std::string(n) + "0_t" })
                    .AddAttribute("perm", Dims{ 1, 0, 2, 3 });
                b.AddTensor(n, { S, H, D }, f32);
                b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0_t" }, { n })
                    .AddAttribute("axes", Dims{ 0 });
            }
            b.AddTensor("v", { S, H, D }, f32);
            b.AddNode("sq_v", "Squeeze", { "v0" }, { "v" }).AddAttribute("axes", Dims{ 1 });
        } else {
            b.AddTensor("qkv_t", { 3, S, H, D }, f32);
            b.AddNode("t1", "Transpose", { "qkv4" }, { "qkv_t" }).AddAttribute("perm", Dims{ 1, 0, 2, 3 });
            for (const auto * n : { "q0", "k0", "v0" }) {
                b.AddTensor(n, { 1, S, H, D }, f32);
            }
            auto & sp = b.AddNode("sp", "Split", { "qkv_t" }, { "q0", "k0", "v0" });
            sp.AddAttribute("axis", 0);
            sp.AddAttribute("split", Dims{ 1, 1, 1 });
            for (const auto * n : { "q", "k", "v" }) {
                b.AddTensor(n, { S, H, D }, f32);
                b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n })
                    .AddAttribute("axes", Dims{ 0 });
            }
        }
        const auto add_rope = [&](const std::string & pfx, const std::string & in, const std::string & out) {
            b.AddTensor(pfx + "_lo", { S, H, Half }, f32);
            b.AddTensor(pfx + "_hi", { S, H, Half }, f32);
            auto & rsp = b.AddNode(pfx + "_sp", "Split", { in }, { pfx + "_lo", pfx + "_hi" });
            rsp.AddAttribute("axis", 2);
            rsp.AddAttribute("split", Dims{ Half, Half });
            b.AddTensor(pfx + "_nhi", { S, H, Half }, f32);
            b.AddNode(pfx + "_neg", "Neg", { pfx + "_hi" }, { pfx + "_nhi" });
            b.AddTensor(pfx + "_rot", { S, H, D }, f32);
            b.AddNode(pfx + "_cat", "Concat", { pfx + "_nhi", pfx + "_lo" }, { pfx + "_rot" }).AddAttribute("axis", 2);
            b.AddTensor(pfx + "_mc", { S, H, D }, f32);
            b.AddTensor(pfx + "_ms", { S, H, D }, f32);
            b.AddNode(pfx + "_mulc", "Mul", { in, "cos" }, { pfx + "_mc" });
            b.AddNode(pfx + "_muls", "Mul", { pfx + "_rot", "sin" }, { pfx + "_ms" });
            b.AddTensor(out, { S, H, D }, f32);
            b.AddNode(pfx + "_add", "Add", { pfx + "_mc", pfx + "_ms" }, { out });
        };
        add_rope("q", "q", "qr");
        add_rope("k", "k", "kr");
        if (direct_split) {
            b.AddTensor("qt", { H, S, D }, f32);
            b.AddNode("tr_q", "Transpose", { "qr" }, { "qt" }).AddAttribute("perm", Dims{ 1, 0, 2 });
            b.AddTensor("qu", { 1, H, S, D }, f32);
            b.AddNode("unsq_q", "Unsqueeze", { "qt" }, { "qu" }).AddAttribute("axes", Dims{ 0 });
            b.AddTensor("q_id", { 1, H, S, D }, f32);
            auto & s1 = b.AddNode("sp_q", "Split", { "qu" }, { "q_id" });
            s1.AddAttribute("axis", 2);
            s1.AddAttribute("split", Dims{ S });
            b.AddTensor("q_sc", { 1, H, S, D }, f32);
            b.AddNode("mul_q", "Mul", { "q_id", "attn_scale" }, { "q_sc" });

            b.AddTensor("ku", { 1, S, H, D }, f32);
            b.AddNode("unsq_k", "Unsqueeze", { "kr" }, { "ku" }).AddAttribute("axes", Dims{ 0 });
            b.AddTensor("k_id", { 1, S, H, D }, f32);
            auto & s2 = b.AddNode("sp_k", "Split", { "ku" }, { "k_id" });
            s2.AddAttribute("axis", 1);
            s2.AddAttribute("split", Dims{ S });
            b.AddTensor("k_sc", { 1, S, H, D }, f32);
            b.AddNode("mul_k", "Mul", { "k_id", "attn_scale" }, { "k_sc" });
            b.AddTensor("kt", { 1, H, D, S }, f32);
            b.AddNode("tr_k", "Transpose", { "k_sc" }, { "kt" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });

            b.AddTensor("vt", { H, S, D }, f32);
            b.AddNode("tr_v", "Transpose", { "v" }, { "vt" }).AddAttribute("perm", Dims{ 1, 0, 2 });
            b.AddTensor("vu", { 1, H, S, D }, f32);
            b.AddNode("unsq_v", "Unsqueeze", { "vt" }, { "vu" }).AddAttribute("axes", Dims{ 0 });
            b.AddTensor("v_id", { 1, H, S, D }, f32);
            auto & s3 = b.AddNode("sp_v", "Split", { "vu" }, { "v_id" });
            s3.AddAttribute("axis", 2);
            s3.AddAttribute("split", Dims{ S });

            b.AddTensor("scores", { 1, H, S, S }, f32);
            b.AddNode("qk_mm", "MatMul", { "q_sc", "kt" }, { "scores" });
            b.AddTensor("probs", { 1, H, S, S }, f32);
            b.AddNode("sm", "Softmax", { "scores" }, { "probs" }).AddAttribute("axis", -1);
            b.AddTensor("ctx", { 1, H, S, D }, f32);
            b.AddNode("pv_mm", "MatMul", { "probs", "v_id" }, { "ctx" });
        } else {
            for (const auto & [src, dst] : std::vector<std::pair<std::string, std::string>>{
                     { "qr", "q4" },
                     { "kr", "k4" },
                     { "v",  "v4" }
            }) {
                b.AddTensor(dst + "_t", { H, S, D }, f32);
                b.AddNode(dst + "_t", "Transpose", { src }, { dst + "_t" }).AddAttribute("perm", Dims{ 1, 0, 2 });
                b.AddTensor(dst, { 1, H, S, D }, f32);
                b.AddNode(dst, "Unsqueeze", { dst + "_t" }, { dst }).AddAttribute("axes", Dims{ 0 });
            }
            b.AddTensor("ctx", { 1, H, S, D }, f32);
            b.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" })
                .AddAttribute("q_num_heads", static_cast<int>(H));
        }
        b.AddTensor("ctx_t", { 1, S, H, D }, f32);
        b.AddNode("ctx_t", "Transpose", { "ctx" }, { "ctx_t" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
        b.AddOutput("y", { S, C }, f32);
        b.AddNode("out_r", "Reshape", { "ctx_t", "r_out" }, { "y" });

        std::vector<float>   cos_vals(S * D, 0.8f), sin_vals(S * D, 0.6f), scale_val{ 0.35f };
        std::vector<int64_t> r_qkv{ S, 3, H, D }, r_out{ S, C };
        const auto           to_bytes = [](const auto & vec) {
            std::vector<uint8_t> out(vec.size() * sizeof(vec[0]));
            std::memcpy(out.data(), vec.data(), out.size());
            return out;
        };
        std::unordered_map<std::string, std::vector<uint8_t>> inits{
            { "cos",   to_bytes(cos_vals) },
            { "sin",   to_bytes(sin_vals) },
            { "r_qkv", to_bytes(r_qkv)    },
            { "r_out", to_bytes(r_out)    }
        };
        if (direct_split) {
            inits["attn_scale"] = to_bytes(scale_val);
        }
        auto graph = b.Build();
        auto g     = fe::SpineGraphImporter::ImportForAnalysis(*graph, inits);
        fe::FrontendOptimizer::Optimize(g);
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(g);
        std::vector<operator_impl::TensorLayoutPlan::Resolved> resolved;
        plan.Resolve(resolved);

        int                    splits = 0, ropes = 0, attns = 0, transposes = 0, muls = 0;
        const pir::Operation * split_op = nullptr;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.split") {
                ++splits;
                split_op = &op;
                EXPECT_TRUE(plan.AliasOnly(&op));
            } else if (op.name() == "pd_op.reshape") {
                EXPECT_TRUE(plan.AliasOnly(&op));
            } else if (op.name() == "pd_op.rotary_embedding") {
                ++ropes;
            } else if (op.name() == "pd_op.attention") {
                ++attns;
                EXPECT_EQ(pir::ValueDims(op.result(0)), (Dims{ 1, S, C }));
            } else if (op.name() == "pd_op.transpose" || op.name() == "pd_op.permute_single_axis") {
                ++transposes;
            } else if (op.name() == "pd_op.multiply") {
                ++muls;
            }
        }
        ASSERT_NE(split_op, nullptr);
        EXPECT_EQ(splits, 1);
        EXPECT_EQ(ropes, 2);
        EXPECT_EQ(attns, 1);
        EXPECT_EQ(transposes, 0);
        // On FP32 3-input Attention, pre-transpose K Mul stays in FP32 ahead of Cast(F32->F16)
        // so AttentionPrecisionPass never hoists Cast(F16) across an FP32 scalar Multiply.
        EXPECT_EQ(muls, direct_split ? 1 : 0);
        // Verify each Split output has exact 3*H*D*elem_bytes row pitch (zero-copy column slice).
        const int64_t elem_bytes = pir::ValueDtype(split_op->result(0)).isa<pir::Float16Type>() ? 2 : 4;
        const auto &  all_values = plan.Values();
        for (uint32_t r = 0; r < 3; ++r) {
            const auto it = std::find(all_values.begin(), all_values.end(), split_op->result(r));
            ASSERT_NE(it, all_values.end());
            const auto & res = resolved[static_cast<size_t>(it - all_values.begin())];
            ASSERT_EQ(res.layout.strides.size(), 2u);
            EXPECT_EQ(res.layout.strides[0], 3 * C * elem_bytes);
            EXPECT_EQ(res.layout.strides[1], elem_bytes);
            EXPECT_EQ(res.offset, int64_t(r) * C * elem_bytes);
        }
    }
}

TEST(DefaultTensorLayoutPlan, DynamicQwenQkvSplitAndRank3AttentionAreZeroCopyAndAccurate) {
    namespace fe        = cinn::tile_compiler;
    constexpr int64_t H = 2, D = 8, Half = 4, C = H * D;
    const auto        f32 = core::dtype::kFloat32;

    const auto build_graph = [&]() {
        Builder b("dynamic_qwen_zero_copy");
        b.AddInput("x", { -1, 3 * C }, f32);
        b.AddInput("cos", { -1, 1, D }, f32);
        b.AddInput("sin", { -1, 1, D }, f32);
        b.AddInitializer("r_qkv", { 4 }, core::dtype::kInt64);
        b.AddInitializer("r_3d", { 3 }, core::dtype::kInt64);
        b.AddInitializer("r_4d", { 4 }, core::dtype::kInt64);
        b.AddInitializer("r_out", { 2 }, core::dtype::kInt64);

        b.AddTensor("qkv", { -1, 3 * C }, f32);
        b.AddNode("relu", "Relu", { "x" }, { "qkv" });
        b.AddTensor("qkv4", { -1, 3, H, D }, f32);
        b.AddNode("r1", "Reshape", { "qkv", "r_qkv" }, { "qkv4" });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { -1, 1, H, D }, f32);
        }
        auto & sp = b.AddNode("sp", "Split", { "qkv4" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 1);
        sp.AddAttribute("split", Dims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddTensor(n, { -1, H, D }, f32);
            b.AddNode(std::string("r_") + n, "Reshape", { std::string(n) + "0", "r_3d" }, { n });
        }
        const auto add_rope = [&](const std::string & pfx, const std::string & in, const std::string & out) {
            b.AddTensor(pfx + "_lo", { -1, H, Half }, f32);
            b.AddTensor(pfx + "_hi", { -1, H, Half }, f32);
            auto & rsp = b.AddNode(pfx + "_sp", "Split", { in }, { pfx + "_lo", pfx + "_hi" });
            rsp.AddAttribute("axis", 2);
            rsp.AddAttribute("split", Dims{ Half, Half });
            b.AddTensor(pfx + "_nhi", { -1, H, Half }, f32);
            b.AddNode(pfx + "_neg", "Neg", { pfx + "_hi" }, { pfx + "_nhi" });
            b.AddTensor(pfx + "_rot", { -1, H, D }, f32);
            b.AddNode(pfx + "_cat", "Concat", { pfx + "_nhi", pfx + "_lo" }, { pfx + "_rot" }).AddAttribute("axis", 2);
            b.AddTensor(pfx + "_mc", { -1, H, D }, f32);
            b.AddTensor(pfx + "_ms", { -1, H, D }, f32);
            b.AddNode(pfx + "_mulc", "Mul", { in, "cos" }, { pfx + "_mc" });
            b.AddNode(pfx + "_muls", "Mul", { pfx + "_rot", "sin" }, { pfx + "_ms" });
            b.AddTensor(out, { -1, H, D }, f32);
            b.AddNode(pfx + "_add", "Add", { pfx + "_mc", pfx + "_ms" }, { out });
        };
        add_rope("q", "q", "qr");
        add_rope("k", "k", "kr");
        for (const auto & [src, dst] : std::vector<std::pair<std::string, std::string>>{
                 { "qr", "q4" },
                 { "kr", "k4" },
                 { "v",  "v4" }
        }) {
            b.AddTensor(dst + "_t", { H, -1, D }, f32);
            b.AddNode(dst + "_t", "Transpose", { src }, { dst + "_t" }).AddAttribute("perm", Dims{ 1, 0, 2 });
            b.AddTensor(dst, { 1, H, -1, D }, f32);
            b.AddNode(dst, "Reshape", { dst + "_t", "r_4d" }, { dst });
        }
        b.AddTensor("ctx", { 1, H, -1, D }, f32);
        b.AddNode("attn", "Attention", { "q4", "k4", "v4" }, { "ctx" })
            .AddAttribute("q_num_heads", static_cast<int>(H));
        b.AddTensor("ctx_t", { 1, -1, H, D }, f32);
        b.AddNode("ctx_t", "Transpose", { "ctx" }, { "ctx_t" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
        b.AddOutput("y", { -1, C }, f32);
        b.AddNode("out_r", "Reshape", { "ctx_t", "r_out" }, { "y" });
        return b.Build();
    };

    const auto to_bytes = [](const std::vector<int64_t> & vec) {
        std::vector<uint8_t> out(vec.size() * sizeof(int64_t));
        std::memcpy(out.data(), vec.data(), out.size());
        return out;
    };
    std::unordered_map<std::string, std::vector<uint8_t>> inits{
        { "r_qkv", to_bytes({ -1, 3, H, D }) },
        { "r_3d",  to_bytes({ -1, H, D })    },
        { "r_4d",  to_bytes({ 1, H, -1, D }) },
        { "r_out", to_bytes({ -1, C })       }
    };

    // 1. Structural layout check: dynamic QKV Split, RoPE Splits, and Reshapes are AliasOnly; 0 transposes.
    {
        auto graph = build_graph();
        auto g     = fe::SpineGraphImporter::ImportForAnalysis(*graph, inits);
        fe::FrontendOptimizer::Optimize(g, cinn::common::MakeSpacemiTTarget(spert::default_backend()),
                                        /*disable_float16_epilogue=*/false, /*dense_accuracy_level=*/0);
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(g);
        int qkv_splits = 0, attns = 0, transposes = 0;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.split") {
                EXPECT_TRUE(plan.AliasOnly(&op));
                if (op.num_results() == 3) {
                    ++qkv_splits;
                    EXPECT_EQ(pir::ValueDims(op.result(0)), (Dims{ -1, C }));
                }
            } else if (op.name() == "pd_op.reshape") {
                EXPECT_TRUE(plan.AliasOnly(&op));
            } else if (op.name() == "pd_op.attention") {
                ++attns;
                EXPECT_EQ(pir::ValueDims(op.result(0)), (Dims{ 1, -1, C }));
            } else if (op.name() == "pd_op.transpose" || op.name() == "pd_op.permute_single_axis") {
                ++transposes;
            }
        }
        EXPECT_EQ(qkv_splits, 1);
        EXPECT_EQ(attns, 1);
        EXPECT_EQ(transposes, 0);
    }

    // 2. End-to-end dynamic execution across S = 5 -> 1 -> 9 -> 5 (including cache reuse and S=1 boundary)
    //    verified against independent CPU reference.
    {
        Buffer r_qkv(core::dtype::kInt64, { 4 }), r_3d(core::dtype::kInt64, { 3 }), r_4d(core::dtype::kInt64, { 4 }),
            r_out(core::dtype::kInt64, { 2 });
        const auto fill_i64 = [](Buffer & buf, std::initializer_list<int64_t> vals) {
            int64_t idx = 0;
            for (int64_t v : vals) {
                buf.Set(idx++, static_cast<double>(v));
            }
        };
        fill_i64(r_qkv, { -1, 3, H, D });
        fill_i64(r_3d, { -1, H, D });
        fill_i64(r_4d, { 1, H, -1, D });
        fill_i64(r_out, { -1, C });
        Buffer dummy_x(f32, { 2, 3 * C }), dummy_cos(f32, { 2, 1, D }), dummy_sin(f32, { 2, 1, D });
        auto   exec_graph = build_graph();
        for (const auto & [name, buffer] : std::map<std::string, Buffer *>{
                 { "r_qkv", &r_qkv },
                 { "r_3d",  &r_3d  },
                 { "r_4d",  &r_4d  },
                 { "r_out", &r_out }
        }) {
            auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            proto->set_name(name);
            proto->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
            for (auto dim : buffer->Shape()) {
                proto->add_dims(dim);
            }
            proto->set_raw_data(buffer->view.data, buffer->Count() * core::DTypeBytes(buffer->Type()));
            exec_graph->AddInitializerData(std::move(proto), true);
        }
        backend::SpineExecutorConfiguration config;
        config.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
        config.runtime.num_threads               = 3;
        config.runtime.core_arch_info            = DefaultArch();
        config.default_impl.dense_accuracy_level = 0;
        config.default_impl.shape_bucket_size    = 4;
        auto executor                            = backend::CreateSpineGraphExecutor(std::move(exec_graph), config);
        executor->Compile();
        const auto & owner = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        // Confirm QKV Split is NOT in any execution stage (100% zero-copy!).
        for (const auto & stage : owner.ExecutionStages()) {
            for (size_t idx : stage) {
                EXPECT_NE(owner.OperatorAt(idx).OpType(), "pd_op.split");
                EXPECT_NE(owner.OperatorAt(idx).OpType(), "pd_op.transpose");
                EXPECT_NE(owner.OperatorAt(idx).OpType(), "pd_op.permute_single_axis");
            }
        }

        for (int64_t S : { 5, 1, 9, 5 }) {
            SCOPED_TRACE(S);
            Buffer x(f32, { S, 3 * C }), cos_b(f32, { S, 1, D }), sin_b(f32, { S, 1, D }), y(f32, { S, C });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, std::sin(static_cast<double>(i) * 0.13) * 0.8 + 0.1);
            }
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t d = 0; d < D; ++d) {
                    const double angle = static_cast<double>(s * D + d) * 0.07;
                    cos_b.Set(s * D + d, std::cos(angle));
                    sin_b.Set(s * D + d, std::sin(angle));
                }
            }
            executor->BindInputs({ &x.view, &cos_b.view, &sin_b.view });
            executor->PrepareForRun();
            executor->BindOutputs({ &y.view });
            ASSERT_TRUE(executor->Predict().ok());
            y.ExpectGuards();

            // Independent reference: Relu -> Split Q/K/V -> RoPE(Q,K) -> Attention(Q,K,V).
            std::vector<double> q(S * H * D), k(S * H * D), v(S * H * D);
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t c = 0; c < C; ++c) {
                    q[s * C + c] = std::max(0.0, x.Get(s * 3 * C + c));
                    k[s * C + c] = std::max(0.0, x.Get(s * 3 * C + C + c));
                    v[s * C + c] = std::max(0.0, x.Get(s * 3 * C + 2 * C + c));
                }
            }
            const auto apply_rope = [&](std::vector<double> & t) {
                std::vector<double> out(t.size());
                for (int64_t s = 0; s < S; ++s) {
                    for (int64_t h = 0; h < H; ++h) {
                        for (int64_t d = 0; d < Half; ++d) {
                            const int64_t i0 = (s * H + h) * D + d;
                            const int64_t i1 = i0 + Half;
                            out[i0]          = t[i0] * cos_b.Get(s * D + d) + (-t[i1]) * sin_b.Get(s * D + d);
                            out[i1] = t[i1] * cos_b.Get(s * D + Half + d) + t[i0] * sin_b.Get(s * D + Half + d);
                        }
                    }
                }
                t = std::move(out);
            };
            apply_rope(q);
            apply_rope(k);

            for (int64_t h = 0; h < H; ++h) {
                for (int64_t sq = 0; sq < S; ++sq) {
                    std::vector<double> scores(S, 0.0);
                    double              max_s = -1e30;
                    for (int64_t sk = 0; sk < S; ++sk) {
                        double dot = 0.0;
                        for (int64_t d = 0; d < D; ++d) {
                            dot += q[(sq * H + h) * D + d] * k[(sk * H + h) * D + d];
                        }
                        scores[sk] = dot;
                        max_s      = std::max(max_s, dot);
                    }
                    double denom = 0.0;
                    for (int64_t sk = 0; sk < S; ++sk) {
                        scores[sk] = std::exp(scores[sk] - max_s);
                        denom += scores[sk];
                    }
                    for (int64_t d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int64_t sk = 0; sk < S; ++sk) {
                            acc += (scores[sk] / denom) * v[(sk * H + h) * D + d];
                        }
                        EXPECT_NEAR(y.Get((sq * H + h) * D + d), acc, 2e-3);
                    }
                }
            }
        }
        EXPECT_GE(owner.ShapeCacheHits(), 1u);
    }
}

TEST(DefaultTensorLayoutPlan, DynamicPitchedReshapeRejectsCrossPitchMergeAndFinalAxisDrop) {
    const auto f32 = core::dtype::kFloat32;

    // 1. Merging across a last-axis Split pitch boundary: [-1, 2, 9] -> Split(axis=2, [3,3,3])
    //    -> [-1, 2, 3] -> Reshape([-1, 6]). MUST materialize (not crash on Resolve) and match reference.
    {
        const auto make_graph = [&]() {
            Builder b("dyn_cross_pitch_merge");
            b.AddInput("x", { -1, 2, 9 }, f32);
            b.AddTensor("u", { -1, 2, 9 }, f32);
            b.AddNode("relu", "Relu", { "x" }, { "u" });
            for (const auto * n : { "a", "b", "c" }) {
                b.AddTensor(n, { -1, 2, 3 }, f32);
            }
            auto & sp = b.AddNode("sp", "Split", { "u" }, { "a", "b", "c" });
            sp.AddAttribute("axis", 2);
            sp.AddAttribute("split", Dims{ 3, 3, 3 });
            b.AddTensor("ra", { -1, 6 }, f32);
            b.AddNode("reshape_a", "Reshape", { "a" }, { "ra" }).AddAttribute("shape", Dims{ -1, 6 });
            b.AddOutput("y", { -1, 6 }, f32);
            b.AddNode("neg", "Neg", { "ra" }, { "y" });
            return b.Build();
        };

        auto                            graph = make_graph();
        auto                            g     = cinn::tile_compiler::SpineGraphImporter::Import(*graph);
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(g);
        const pir::Operation * split_op = nullptr;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.split") {
                split_op = &op;
            }
        }
        ASSERT_NE(split_op, nullptr);
        EXPECT_FALSE(plan.AliasOnly(split_op));

        Buffer dummy_x(f32, { 2, 2, 9 });
        auto   executor = CompileGraph(make_graph(),
                                       {
                                         { "x", &dummy_x }
        },
                                       {});
        for (int64_t S : { 3, 1, 4 }) {
            Buffer x(f32, { S, 2, 9 }), y(f32, { S, 6 });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, static_cast<double>(i + 1));
            }
            executor->BindInputs({ &x.view });
            executor->PrepareForRun();
            executor->BindOutputs({ &y.view });
            ASSERT_TRUE(executor->Predict().ok());
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t h = 0; h < 2; ++h) {
                    for (int64_t d = 0; d < 3; ++d) {
                        EXPECT_FLOAT_EQ(y.Get(s * 6 + h * 3 + d), -x.Get((s * 2 + h) * 9 + d));
                    }
                }
            }
            y.ExpectGuards();
        }
    }

    // 2. Dropping a unit final axis after last-axis Split: [-1, 3] -> Split(axis=1, [1,1,1])
    //    -> [-1, 1] -> Reshape([-1]). MUST reject zero-copy on Split (would make final axis strided).
    {
        const auto make_graph = [&]() {
            Builder b("dyn_drop_final_unit_axis");
            b.AddInput("x", { -1, 3 }, f32);
            b.AddTensor("u", { -1, 3 }, f32);
            b.AddNode("relu", "Relu", { "x" }, { "u" });
            for (const auto * n : { "a", "b", "c" }) {
                b.AddTensor(n, { -1, 1 }, f32);
            }
            auto & sp = b.AddNode("sp", "Split", { "u" }, { "a", "b", "c" });
            sp.AddAttribute("axis", 1);
            sp.AddAttribute("split", Dims{ 1, 1, 1 });
            b.AddTensor("ra", { -1 }, f32);
            b.AddNode("reshape_a", "Reshape", { "a" }, { "ra" }).AddAttribute("shape", Dims{ -1 });
            b.AddOutput("y", { -1 }, f32);
            b.AddNode("neg", "Neg", { "ra" }, { "y" });
            return b.Build();
        };

        auto                            graph = make_graph();
        auto                            g     = cinn::tile_compiler::SpineGraphImporter::Import(*graph);
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(g);
        const pir::Operation * split_op = nullptr;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.split") {
                split_op = &op;
            }
        }
        ASSERT_NE(split_op, nullptr);
        EXPECT_FALSE(plan.AliasOnly(split_op));

        Buffer dummy_x(f32, { 4, 3 });
        auto   executor = CompileGraph(make_graph(),
                                       {
                                         { "x", &dummy_x }
        },
                                       {});
        for (int64_t S : { 4, 1 }) {
            Buffer x(f32, { S, 3 }), y(f32, { S });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, static_cast<double>(i + 1));
            }
            executor->BindInputs({ &x.view });
            executor->PrepareForRun();
            executor->BindOutputs({ &y.view });
            ASSERT_TRUE(executor->Predict().ok());
            for (int64_t s = 0; s < S; ++s) {
                EXPECT_FLOAT_EQ(y.Get(s), -x.Get(s * 3));
            }
            y.ExpectGuards();
        }
    }
}

TEST(DefaultTensorLayoutPlan, DynamicAttentionAndSplitEdgeCasesCrossBranchZeroAndDvNeqD) {
    const auto f32 = core::dtype::kFloat32;

    // 1. Runtime check for element-count-changing branch Reshape ([1, S, 2, 4] ->
    //    Reshape([2, 0, 2, 4])): must accept S == 0 and reject S == 2.
    {
        Builder b("dyn_qkv_branch_mismatch_rt");
        b.AddInput("x", { -1, 24 }, f32);
        b.AddTensor("r1", { -1, 3, 2, 4 }, f32);
        b.AddNode("reshape1", "Reshape", { "x" }, { "r1" }).AddAttribute("shape", Dims{ 0, 3, 2, 4 });
        b.AddTensor("tr", { 3, -1, 2, 4 }, f32);
        b.AddNode("tr0", "Transpose", { "r1" }, { "tr" }).AddAttribute("perm", Dims{ 1, 0, 2, 3 });
        for (const auto * n : { "q0", "k0", "v0" }) {
            b.AddTensor(n, { 1, -1, 2, 4 }, f32);
        }
        auto & sp = b.AddNode("sp", "Split", { "tr" }, { "q0", "k0", "v0" });
        sp.AddAttribute("axis", 0);
        sp.AddAttribute("split", Dims{ 1, 1, 1 });
        for (const auto * n : { "q", "k", "v" }) {
            b.AddOutput(n, { 2, -1, 2, 4 }, f32);
            b.AddNode(std::string("r_") + n, "Reshape", { std::string(n) + "0" }, { n })
                .AddAttribute("shape", Dims{ 2, 0, 2, 4 });
        }

        auto   graph = b.Build();
        Buffer init_x(f32, { 0, 24 });
        auto   executor = CompileGraph(std::move(graph),
                                       {
                                         { "x", &init_x }
        },
                                       {});

        // S == 0 is valid (8 * 0 == 16 * 0).
        Buffer x0(f32, { 0, 24 }), q0(f32, { 2, 0, 2, 4 }), k0(f32, { 2, 0, 2, 4 }), v0(f32, { 2, 0, 2, 4 });
        executor->BindInputs({ &x0.view });
        EXPECT_NO_THROW(executor->PrepareForRun());
        executor->BindOutputs({ &q0.view, &k0.view, &v0.view });
        ASSERT_TRUE(executor->Predict().ok());

        // S == 2 MUST be rejected (8 * 2 != 16 * 2).
        Buffer x2(f32, { 2, 24 });
        executor->BindInputs({ &x2.view });
        EXPECT_THROW(executor->PrepareForRun(), std::exception);
    }

    // 2. Dual-dynamic independent Q/K/V 4D -> 3D Attention with Dv != D:
    //    - Valid (B, S) = (2, 3), (1, 1), (3, 2) match reference with 0 transpose stages.
    //    - Cross-branch mismatch with same B*S ((2,3) vs (3,2)) and mismatched S ((2,3) vs (2,4))
    //      MUST be rejected.
    //    - Zero batch or sequence ((0, 3) and (2, 0)) MUST be rejected.
    {
        constexpr int64_t H = 2, D = 8, Dv = 12;
        const float       scale      = 1.0f / std::sqrt(static_cast<float>(D));
        const auto        make_graph = [&]() {
            Builder b("dual_dyn_indep_qkv_dv_neq_d");
            b.AddInput("q_in", { -1, -1, H, D }, f32);
            b.AddInput("k_in", { -1, -1, H, D }, f32);
            b.AddInput("v_in", { -1, -1, H, Dv }, f32);
            b.AddTensor("qt", { -1, H, -1, D }, f32);
            b.AddTensor("kt", { -1, H, -1, D }, f32);
            b.AddTensor("vt", { -1, H, -1, Dv }, f32);
            b.AddNode("tr_q", "Transpose", { "q_in" }, { "qt" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
            b.AddNode("tr_k", "Transpose", { "k_in" }, { "kt" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
            b.AddNode("tr_v", "Transpose", { "v_in" }, { "vt" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
            b.AddTensor("ctx", { -1, H, -1, Dv }, f32);
            auto & attn = b.AddNode("attn", "Attention", { "qt", "kt", "vt" }, { "ctx" });
            attn.AddAttribute("q_num_heads", static_cast<int>(H));
            attn.AddAttribute("kv_num_heads", static_cast<int>(H));
            attn.AddAttribute("qk_scale", scale);
            b.AddOutput("y", { -1, -1, H, Dv }, f32);
            b.AddNode("tr_out", "Transpose", { "ctx" }, { "y" }).AddAttribute("perm", Dims{ 0, 2, 1, 3 });
            return b.Build();
        };

        backend::SpineExecutorConfiguration config;
        config.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
        config.runtime.num_threads               = 2;
        config.runtime.core_arch_info            = DefaultArch();
        config.default_impl.dense_accuracy_level = 0;
        auto executor                            = backend::CreateSpineGraphExecutor(make_graph(), config);
        executor->Compile();
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        size_t       attn_ops = 0;
        for (const auto & stage : owner.ExecutionStages()) {
            for (size_t idx : stage) {
                const auto & op_type = owner.OperatorAt(idx).OpType();
                EXPECT_NE(op_type, "pd_op.transpose");
                EXPECT_NE(op_type, "pd_op.permute_single_axis");
                if (op_type == "pd_op.attention" || op_type == "pd_op.attention_flash") {
                    ++attn_ops;
                }
            }
        }
        EXPECT_EQ(attn_ops, 1u);

        for (const auto [B, S] : std::vector<std::pair<int64_t, int64_t>>{
                 { 2, 3 },
                 { 1, 1 },
                 { 3, 2 }
        }) {
            Buffer q(f32, { B, S, H, D }), k(f32, { B, S, H, D }), v(f32, { B, S, H, Dv }), y(f32, { B, S, H, Dv });
            for (int64_t i = 0; i < q.Count(); ++i) {
                q.Set(i, 0.1 * static_cast<double>((i * 7 + 3) % 13 - 6));
            }
            for (int64_t i = 0; i < k.Count(); ++i) {
                k.Set(i, 0.1 * static_cast<double>((i * 5 + 1) % 11 - 5));
            }
            for (int64_t i = 0; i < v.Count(); ++i) {
                v.Set(i, 0.1 * static_cast<double>((i * 3 + 2) % 17 - 8));
            }

            executor->BindInputs({ &q.view, &k.view, &v.view });
            ASSERT_NO_THROW(executor->PrepareForRun());
            executor->BindOutputs({ &y.view });
            ASSERT_TRUE(executor->Predict().ok());

            for (int64_t b = 0; b < B; ++b) {
                for (int64_t h = 0; h < H; ++h) {
                    for (int64_t sq = 0; sq < S; ++sq) {
                        std::vector<double> scores(static_cast<size_t>(S), 0.0);
                        double              max_s = -1e30;
                        for (int64_t sk = 0; sk < S; ++sk) {
                            double dot = 0.0;
                            for (int64_t d = 0; d < D; ++d) {
                                dot += q.Get(((b * S + sq) * H + h) * D + d) * k.Get(((b * S + sk) * H + h) * D + d);
                            }
                            scores[static_cast<size_t>(sk)] = dot * scale;
                            max_s                           = std::max(max_s, scores[static_cast<size_t>(sk)]);
                        }
                        double sum_e = 0.0;
                        for (int64_t sk = 0; sk < S; ++sk) {
                            scores[static_cast<size_t>(sk)] = std::exp(scores[static_cast<size_t>(sk)] - max_s);
                            sum_e += scores[static_cast<size_t>(sk)];
                        }
                        for (int64_t dv = 0; dv < Dv; ++dv) {
                            double ref = 0.0;
                            for (int64_t sk = 0; sk < S; ++sk) {
                                ref +=
                                    (scores[static_cast<size_t>(sk)] / sum_e) * v.Get(((b * S + sk) * H + h) * Dv + dv);
                            }
                            EXPECT_NEAR(y.Get(((b * S + sq) * H + h) * Dv + dv), ref, 2e-3);
                        }
                    }
                }
            }
            y.ExpectGuards();
        }

        // Cross-branch same B*S=6 but different (B, S): Q/V=[2,3], K=[3,2] MUST reject.
        {
            Buffer q(f32, { 2, 3, H, D }), k(f32, { 3, 2, H, D }), v(f32, { 2, 3, H, Dv });
            executor->BindInputs({ &q.view, &k.view, &v.view });
            EXPECT_THROW(executor->PrepareForRun(), std::exception);
        }
        // Cross-branch mismatched S: Q/V=[2,3], K=[2,4] MUST reject.
        {
            Buffer q(f32, { 2, 3, H, D }), k(f32, { 2, 4, H, D }), v(f32, { 2, 3, H, Dv });
            executor->BindInputs({ &q.view, &k.view, &v.view });
            EXPECT_THROW(executor->PrepareForRun(), std::exception);
        }
        // Zero B or zero S MUST remain rejected by Attention validator.
        for (const auto [B, S] : std::vector<std::pair<int64_t, int64_t>>{
                 { 0, 3 },
                 { 2, 0 }
        }) {
            Buffer q(f32, { B, S, H, D }), k(f32, { B, S, H, D }), v(f32, { B, S, H, Dv });
            executor->BindInputs({ &q.view, &k.view, &v.view });
            EXPECT_THROW(executor->PrepareForRun(), std::exception);
        }
    }

    // 3. Valid dual-dynamic QKV last-axis Split + Reshape([0,0,2,8]) across
    //    non-empty and empty shapes (2,3), (1,1), (0,3), (3,0), (0,0):
    //    - Directly verifies TensorLayoutPlan::Resolve() offsets, strides, spans, and empty layout.
    //    - Verifies actual compiled executor uses zero-copy alias path (0 split/reshape stages).
    //    - Uses asymmetric per-branch materialized consumers (yq=Relu(q), yk=Neg(k), yv=Add(v,v))
    //      exported separately so any branch offset swap fails immediately.
    {
        const auto make_graph = [&]() {
            Builder b("dual_dyn_split_reshape_empty_and_nonempty");
            b.AddInput("x", { -1, -1, 48 }, f32);
            b.AddTensor("u", { -1, -1, 48 }, f32);
            b.AddNode("relu_u", "Relu", { "x" }, { "u" });
            for (const auto * n : { "q0", "k0", "v0" }) {
                b.AddTensor(n, { -1, -1, 16 }, f32);
            }
            auto & sp = b.AddNode("sp", "Split", { "u" }, { "q0", "k0", "v0" });
            sp.AddAttribute("axis", 2);
            sp.AddAttribute("split", Dims{ 16, 16, 16 });
            for (const auto * n : { "q", "k", "v" }) {
                b.AddTensor(n, { -1, -1, 2, 8 }, f32);
                b.AddNode(std::string("r_") + n, "Reshape", { std::string(n) + "0" }, { n })
                    .AddAttribute("shape", Dims{ 0, 0, 2, 8 });
            }
            b.AddOutput("yq", { -1, -1, 2, 8 }, f32);
            b.AddOutput("yk", { -1, -1, 2, 8 }, f32);
            b.AddOutput("yv", { -1, -1, 2, 8 }, f32);
            b.AddNode("op_q", "Relu", { "q" }, { "yq" });
            b.AddNode("op_k", "Neg", { "k" }, { "yk" });
            b.AddNode("op_v", "Add", { "v", "v" }, { "yv" });
            return b.Build();
        };

        // 3a. Analyze once on dynamic PIR, then directly verify Resolve() across all 5 (B, S) pairs.
        auto                            graph = make_graph();
        auto                            g     = cinn::tile_compiler::SpineGraphImporter::Import(*graph);
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(g);
        pir::Value                u_val;
        const pir::Operation *    split_op = nullptr;
        std::array<pir::Value, 3> reshape_vals;
        size_t                    alias_splits = 0, alias_reshapes = 0;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.relu" && !u_val) {
                u_val = op.result(0);
            } else if (op.name() == "pd_op.split") {
                EXPECT_TRUE(plan.AliasOnly(&op));
                split_op = &op;
                ++alias_splits;
            }
        }
        EXPECT_EQ(alias_splits, 1u);
        ASSERT_NE(split_op, nullptr);
        ASSERT_TRUE(static_cast<bool>(u_val));
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.reshape") {
                EXPECT_TRUE(plan.AliasOnly(&op));
                ++alias_reshapes;
                for (uint32_t branch = 0; branch < 3; ++branch) {
                    if (op.operand_source(0) == split_op->result(branch)) {
                        reshape_vals[branch] = op.result(0);
                    }
                }
            }
        }
        EXPECT_EQ(alias_reshapes, 3u);
        for (size_t branch = 0; branch < 3; ++branch) {
            ASSERT_TRUE(static_cast<bool>(reshape_vals[branch]));
        }

        std::unordered_map<pir::Value, size_t> val_idx;
        for (size_t idx = 0; idx < plan.Values().size(); ++idx) {
            val_idx[plan.Values()[idx]] = idx;
        }
        const auto set_concrete_dims = [](pir::Value v, const Dims & dims) {
            const auto t = v.type().cast<pir::DenseTensorType>();
            v.set_type(pir::DenseTensorType::get(t.ir_context(), t.dtype(), ::common::make_ddim(dims), t.data_layout(),
                                                 t.lod(), t.offset()));
        };
        for (const auto [B, S] : std::vector<std::pair<int64_t, int64_t>>{
                 { 2, 3 },
                 { 1, 1 },
                 { 0, 3 },
                 { 3, 0 },
                 { 0, 0 }
        }) {
            SCOPED_TRACE(std::to_string(B) + "x" + std::to_string(S));
            for (const pir::Value v : plan.Values()) {
                const auto cur = v.type().cast<pir::DenseTensorType>().dims();
                if (cur.size() == 3) {
                    set_concrete_dims(v, Dims{ B, S, cur[2] });
                } else if (cur.size() == 4) {
                    set_concrete_dims(v, Dims{ B, S, cur[2], cur[3] });
                }
            }
            std::vector<operator_impl::TensorLayoutPlan::Resolved> resolved;
            ASSERT_NO_THROW(plan.Resolve(resolved));
            for (size_t branch = 0; branch < 3; ++branch) {
                const auto & r = resolved.at(val_idx.at(reshape_vals[branch]));
                EXPECT_EQ(r.root, u_val);
                EXPECT_EQ(r.offset, static_cast<int64_t>(branch * 16 * sizeof(float)));
                EXPECT_EQ(r.layout.shape, (Dims{ B, S, 2, 8 }));
                if (B == 0 || S == 0) {
                    EXPECT_EQ(r.layout.count, 0);
                    EXPECT_EQ(r.layout.span, 0);
                } else if (B == 2 && S == 3) {
                    EXPECT_EQ(r.layout.strides, (Dims{ 3 * 48 * 4, 48 * 4, 8 * 4, 4 }));
                    EXPECT_EQ(r.layout.span, ((2 * 3 - 1) * 48 + 16) * 4);
                } else if (B == 1 && S == 1) {
                    EXPECT_EQ(r.layout.strides, (Dims{ 16 * 4, 16 * 4, 8 * 4, 4 }));
                    EXPECT_EQ(r.layout.span, 16 * 4);
                }
            }
        }

        // 3b. Verify actual compiled executor runs zero-copy alias stages and per-branch outputs.
        Buffer       dummy_x(f32, { 2, 3, 48 });
        auto         executor = CompileGraph(make_graph(),
                                             {
                                         { "x", &dummy_x }
        },
                                             {});
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        for (const auto & stage : owner.ExecutionStages()) {
            for (size_t idx : stage) {
                const auto & op_type = owner.OperatorAt(idx).OpType();
                EXPECT_NE(op_type, "pd_op.split");
                EXPECT_NE(op_type, "pd_op.reshape");
            }
        }
        for (const auto [B, S] : std::vector<std::pair<int64_t, int64_t>>{
                 { 2, 3 },
                 { 1, 1 },
                 { 0, 3 },
                 { 3, 0 },
                 { 0, 0 }
        }) {
            Buffer x(f32, { B, S, 48 });
            Buffer yq(f32, { B, S, 2, 8 }), yk(f32, { B, S, 2, 8 }), yv(f32, { B, S, 2, 8 });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, static_cast<double>((i * 7 + 3) % 23) - 8.0);
            }
            executor->BindInputs({ &x.view });
            ASSERT_NO_THROW(executor->PrepareForRun());
            executor->BindOutputs({ &yq.view, &yk.view, &yv.view });
            ASSERT_TRUE(executor->Predict().ok());
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t s = 0; s < S; ++s) {
                    const int64_t row = (b * S + s) * 48;
                    const int64_t dst = (b * S + s) * 16;
                    for (int64_t c = 0; c < 16; ++c) {
                        const double qv = std::max(0.0, x.Get(row + c));
                        const double kv = std::max(0.0, x.Get(row + 16 + c));
                        const double vv = std::max(0.0, x.Get(row + 32 + c));
                        EXPECT_FLOAT_EQ(yq.Get(dst + c), static_cast<float>(std::max(0.0, qv)));
                        EXPECT_FLOAT_EQ(yk.Get(dst + c), static_cast<float>(-kv));
                        EXPECT_FLOAT_EQ(yv.Get(dst + c), static_cast<float>(2.0 * vv));
                    }
                }
            }
            yq.ExpectGuards();
            yk.ExpectGuards();
            yv.ExpectGuards();
        }
    }
}

TEST(DefaultTensorLayoutPlan, GeneralizationGqaAxis0SplitAllowZeroAndShiftedUnitViews) {
    const auto f32 = core::dtype::kFloat32;

    // 1. Unequal packed GQA QKV in Form B ([B, S, 80] -> Reshape([0,0,10,8]) ->
    //    Split(axis=2, [6,2,2])) rewrites to last-axis Split([48,16,16]), executes
    //    100% zero-copy (0 split/reshape stages), and matches asymmetric per-branch outputs.
    {
        constexpr int64_t Hq = 6, Hkv = 2, D = 8;
        const auto        make_graph = [&]() {
            Builder b("dyn_gqa_form_b_zero_copy");
            b.AddInput("x", { -1, -1, (Hq + 2 * Hkv) * D }, f32);
            b.AddTensor("u", { -1, -1, (Hq + 2 * Hkv) * D }, f32);
            b.AddNode("relu_u", "Relu", { "x" }, { "u" });
            b.AddTensor("r1", { -1, -1, Hq + 2 * Hkv, D }, f32);
            b.AddNode("reshape1", "Reshape", { "u" }, { "r1" }).AddAttribute("shape", Dims{ 0, 0, Hq + 2 * Hkv, D });
            b.AddTensor("q", { -1, -1, Hq, D }, f32);
            b.AddTensor("k", { -1, -1, Hkv, D }, f32);
            b.AddTensor("v", { -1, -1, Hkv, D }, f32);
            auto & sp = b.AddNode("sp", "Split", { "r1" }, { "q", "k", "v" });
            sp.AddAttribute("axis", 2);
            sp.AddAttribute("split", Dims{ Hq, Hkv, Hkv });
            b.AddOutput("yq", { -1, -1, Hq, D }, f32);
            b.AddOutput("yk", { -1, -1, Hkv, D }, f32);
            b.AddOutput("yv", { -1, -1, Hkv, D }, f32);
            b.AddNode("op_q", "Relu", { "q" }, { "yq" });
            b.AddNode("op_k", "Neg", { "k" }, { "yk" });
            b.AddNode("op_v", "Add", { "v", "v" }, { "yv" });
            return b.Build();
        };

        Buffer       dummy_x(f32, { 2, 3, 80 });
        auto         executor = CompileGraph(make_graph(),
                                             {
                                         { "x", &dummy_x }
        },
                                             {});
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        for (const auto & stage : owner.ExecutionStages()) {
            for (size_t idx : stage) {
                const auto & op_type = owner.OperatorAt(idx).OpType();
                EXPECT_NE(op_type, "pd_op.split");
                EXPECT_NE(op_type, "pd_op.reshape");
            }
        }
        for (const auto [B, S] : std::vector<std::pair<int64_t, int64_t>>{
                 { 2, 3 },
                 { 1, 1 },
                 { 0, 3 },
                 { 3, 0 }
        }) {
            Buffer x(f32, { B, S, 80 });
            Buffer yq(f32, { B, S, Hq, D }), yk(f32, { B, S, Hkv, D }), yv(f32, { B, S, Hkv, D });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, static_cast<double>((i * 11 + 5) % 29) - 10.0);
            }
            executor->BindInputs({ &x.view });
            ASSERT_NO_THROW(executor->PrepareForRun());
            executor->BindOutputs({ &yq.view, &yk.view, &yv.view });
            ASSERT_TRUE(executor->Predict().ok());
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t s = 0; s < S; ++s) {
                    const int64_t row = (b * S + s) * 80;
                    for (int64_t c = 0; c < Hq * D; ++c) {
                        const double qv = std::max(0.0, x.Get(row + c));
                        EXPECT_FLOAT_EQ(yq.Get((b * S + s) * (Hq * D) + c), static_cast<float>(qv));
                    }
                    for (int64_t c = 0; c < Hkv * D; ++c) {
                        const double kv = std::max(0.0, x.Get(row + Hq * D + c));
                        const double vv = std::max(0.0, x.Get(row + (Hq + Hkv) * D + c));
                        EXPECT_FLOAT_EQ(yk.Get((b * S + s) * (Hkv * D) + c), static_cast<float>(-kv));
                        EXPECT_FLOAT_EQ(yv.Get((b * S + s) * (Hkv * D) + c), static_cast<float>(2.0 * vv));
                    }
                }
            }
            yq.ExpectGuards();
            yk.ExpectGuards();
            yv.ExpectGuards();
        }
    }

    // 2. Pitched parent ([4, S, 16] from last-axis Split) followed by axis-0 Split
    //    ([1, S, 16], [3, S, 16]) + Reshape([0, 0, 2, 8]) stays 100% zero-copy.
    {
        const auto make_graph = [&]() {
            Builder b("dyn_pitched_axis0_split_reshape");
            b.AddInput("x", { 4, -1, 48 }, f32);
            b.AddTensor("u", { 4, -1, 48 }, f32);
            b.AddNode("relu_u", "Relu", { "x" }, { "u" });
            for (const auto * n : { "a", "b", "c" }) {
                b.AddTensor(n, { 4, -1, 16 }, f32);
            }
            auto & sp_last = b.AddNode("sp_last", "Split", { "u" }, { "a", "b", "c" });
            sp_last.AddAttribute("axis", 2);
            sp_last.AddAttribute("split", Dims{ 16, 16, 16 });
            b.AddTensor("a0", { 1, -1, 16 }, f32);
            b.AddTensor("a1", { 3, -1, 16 }, f32);
            auto & sp_ax0 = b.AddNode("sp_ax0", "Split", { "a" }, { "a0", "a1" });
            sp_ax0.AddAttribute("axis", 0);
            sp_ax0.AddAttribute("split", Dims{ 1, 3 });
            b.AddTensor("r0", { 1, -1, 2, 8 }, f32);
            b.AddTensor("r1", { 3, -1, 2, 8 }, f32);
            b.AddNode("reshape0", "Reshape", { "a0" }, { "r0" }).AddAttribute("shape", Dims{ 0, 0, 2, 8 });
            b.AddNode("reshape1", "Reshape", { "a1" }, { "r1" }).AddAttribute("shape", Dims{ 0, 0, 2, 8 });
            b.AddOutput("y0", { 1, -1, 2, 8 }, f32);
            b.AddOutput("y1", { 3, -1, 2, 8 }, f32);
            b.AddNode("op0", "Relu", { "r0" }, { "y0" });
            b.AddNode("op1", "Neg", { "r1" }, { "y1" });
            return b.Build();
        };

        Buffer       dummy_x(f32, { 4, 3, 48 });
        auto         executor = CompileGraph(make_graph(),
                                             {
                                         { "x", &dummy_x }
        },
                                             {});
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        for (const auto & stage : owner.ExecutionStages()) {
            for (size_t idx : stage) {
                const auto & op_type = owner.OperatorAt(idx).OpType();
                EXPECT_NE(op_type, "pd_op.split");
                EXPECT_NE(op_type, "pd_op.reshape");
            }
        }
        for (int64_t S : { 3, 1, 0 }) {
            Buffer x(f32, { 4, S, 48 }), y0(f32, { 1, S, 2, 8 }), y1(f32, { 3, S, 2, 8 });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, static_cast<double>((i * 5 + 1) % 19) - 5.0);
            }
            executor->BindInputs({ &x.view });
            ASSERT_NO_THROW(executor->PrepareForRun());
            executor->BindOutputs({ &y0.view, &y1.view });
            ASSERT_TRUE(executor->Predict().ok());
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t c = 0; c < 16; ++c) {
                    const double v0 = std::max(0.0, x.Get(s * 48 + c));
                    EXPECT_FLOAT_EQ(y0.Get(s * 16 + c), static_cast<float>(v0));
                }
                for (int64_t b_idx = 0; b_idx < 3; ++b_idx) {
                    for (int64_t c = 0; c < 16; ++c) {
                        const double v1 = std::max(0.0, x.Get(((b_idx + 1) * S + s) * 48 + c));
                        EXPECT_FLOAT_EQ(y1.Get((b_idx * S + s) * 16 + c), static_cast<float>(-v1));
                    }
                }
            }
            y0.ExpectGuards();
            y1.ExpectGuards();
        }
    }

    // 3. `allowzero=1` without literal `0` in target shape ([-1, 7, 2, 8]) is zero-copy;
    //    `allowzero=1` with literal `0` ([0, 7, 2, 8]) is NOT admitted as dynamic pitched view.
    {
        const auto make_graph = [&](bool literal_zero) {
            Builder b(literal_zero ? "dyn_allowzero_with_zero" : "dyn_allowzero_no_zero");
            b.AddInput("x", { -1, 7, 48 }, f32);
            b.AddTensor("u", { -1, 7, 48 }, f32);
            b.AddNode("relu_u", "Relu", { "x" }, { "u" });
            for (const auto * n : { "a", "b", "c" }) {
                b.AddTensor(n, { -1, 7, 16 }, f32);
            }
            auto & sp = b.AddNode("sp", "Split", { "u" }, { "a", "b", "c" });
            sp.AddAttribute("axis", 2);
            sp.AddAttribute("split", Dims{ 16, 16, 16 });
            b.AddTensor("ra", { literal_zero ? 0 : -1, 7, 2, 8 }, f32);
            auto & r = b.AddNode("reshape_a", "Reshape", { "a" }, { "ra" });
            r.AddAttribute("shape", Dims{ literal_zero ? 0 : -1, 7, 2, 8 });
            r.AddAttribute("allowzero", 1);
            b.AddOutput("y", { literal_zero ? 0 : -1, 7, 2, 8 }, f32);
            b.AddNode("neg", "Neg", { "ra" }, { "y" });
            return b.Build();
        };

        Buffer       dummy_x(f32, { 2, 7, 48 });
        auto         executor = CompileGraph(make_graph(false),
                                             {
                                         { "x", &dummy_x }
        },
                                             {});
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        for (const auto & stage : owner.ExecutionStages()) {
            for (size_t idx : stage) {
                const auto & op_type = owner.OperatorAt(idx).OpType();
                EXPECT_NE(op_type, "pd_op.split");
                EXPECT_NE(op_type, "pd_op.reshape");
            }
        }
        for (int64_t B : { 3, 1, 0 }) {
            Buffer x(f32, { B, 7, 48 }), y(f32, { B, 7, 2, 8 });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, static_cast<double>((i * 3 + 2) % 17) - 4.0);
            }
            executor->BindInputs({ &x.view });
            ASSERT_NO_THROW(executor->PrepareForRun());
            executor->BindOutputs({ &y.view });
            ASSERT_TRUE(executor->Predict().ok());
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t s = 0; s < 7; ++s) {
                    for (int64_t c = 0; c < 16; ++c) {
                        const double av = std::max(0.0, x.Get((b * 7 + s) * 48 + c));
                        EXPECT_FLOAT_EQ(y.Get((b * 7 + s) * 16 + c), static_cast<float>(-av));
                    }
                }
            }
            y.ExpectGuards();
        }

        // Literal `0` with `allowzero=1` must NOT be admitted on pitched dynamic Split.
        auto                            lit_graph = make_graph(true);
        auto                            g         = cinn::tile_compiler::SpineGraphImporter::Import(*lit_graph);
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(g);
        const pir::Operation * split_op = nullptr;
        for (auto & op : *g.program->block()) {
            if (op.name() == "pd_op.split") {
                split_op = &op;
            }
        }
        ASSERT_NE(split_op, nullptr);
        EXPECT_FALSE(plan.AliasOnly(split_op));
    }

    // 4. Unit-axis-shifted dual-dynamic Form A ([B, S, 48] -> ... -> [1, B, S, 2, 8]
    //    with shared branch consumers) rewrites via Split(last) -> Reshape([0,0,2,8])
    //    -> Unsqueeze(0), stays 100% zero-copy, and matches reference across (2,3),(1,1),(0,3),(3,0).
    {
        const auto make_graph = [&]() {
            Builder b("dual_dyn_unit_shift_form_a_rt");
            b.AddInput("x", { -1, -1, 48 }, f32);
            b.AddTensor("u", { -1, -1, 48 }, f32);
            b.AddNode("relu_u", "Relu", { "x" }, { "u" });
            b.AddTensor("r1", { -1, -1, 3, 2, 8 }, f32);
            b.AddNode("reshape1", "Reshape", { "u" }, { "r1" }).AddAttribute("shape", Dims{ 0, 0, 3, 2, 8 });
            b.AddTensor("tr", { 3, -1, -1, 2, 8 }, f32);
            b.AddNode("tr1", "Transpose", { "r1" }, { "tr" }).AddAttribute("perm", Dims{ 2, 0, 1, 3, 4 });
            for (const auto * n : { "q0", "k0", "v0" }) {
                b.AddTensor(n, { 1, -1, -1, 2, 8 }, f32);
            }
            auto & sp = b.AddNode("sp", "Split", { "tr" }, { "q0", "k0", "v0" });
            sp.AddAttribute("axis", 0);
            sp.AddAttribute("split", Dims{ 1, 1, 1 });
            b.AddOutput("yqa", { 1, -1, -1, 2, 8 }, f32);
            b.AddOutput("yqb", { 1, -1, -1, 2, 8 }, f32);
            b.AddOutput("yka", { 1, -1, -1, 2, 8 }, f32);
            b.AddOutput("ykb", { 1, -1, -1, 2, 8 }, f32);
            b.AddOutput("yva", { 1, -1, -1, 2, 8 }, f32);
            b.AddOutput("yvb", { 1, -1, -1, 2, 8 }, f32);
            b.AddNode("op_qa", "Relu", { "q0" }, { "yqa" });
            b.AddNode("op_qb", "Neg", { "q0" }, { "yqb" });
            b.AddNode("op_ka", "Neg", { "k0" }, { "yka" });
            b.AddNode("op_kb", "Add", { "k0", "k0" }, { "ykb" });
            b.AddNode("op_va", "Add", { "v0", "v0" }, { "yva" });
            b.AddNode("op_vb", "Relu", { "v0" }, { "yvb" });
            return b.Build();
        };

        Buffer       dummy_x(f32, { 2, 3, 48 });
        auto         executor = CompileGraph(make_graph(),
                                             {
                                         { "x", &dummy_x }
        },
                                             {});
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        for (const auto & stage : owner.ExecutionStages()) {
            for (size_t idx : stage) {
                const auto & op_type = owner.OperatorAt(idx).OpType();
                EXPECT_NE(op_type, "pd_op.transpose");
                EXPECT_NE(op_type, "pd_op.permute_single_axis");
                EXPECT_NE(op_type, "pd_op.split");
                EXPECT_NE(op_type, "pd_op.reshape");
                EXPECT_NE(op_type, "pd_op.unsqueeze");
            }
        }
        for (const auto [B, S] : std::vector<std::pair<int64_t, int64_t>>{
                 { 2, 3 },
                 { 1, 1 },
                 { 0, 3 },
                 { 3, 0 }
        }) {
            Buffer x(f32, { B, S, 48 });
            Buffer yqa(f32, { 1, B, S, 2, 8 }), yqb(f32, { 1, B, S, 2, 8 });
            Buffer yka(f32, { 1, B, S, 2, 8 }), ykb(f32, { 1, B, S, 2, 8 });
            Buffer yva(f32, { 1, B, S, 2, 8 }), yvb(f32, { 1, B, S, 2, 8 });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, static_cast<double>((i * 7 + 3) % 23) - 8.0);
            }
            executor->BindInputs({ &x.view });
            ASSERT_NO_THROW(executor->PrepareForRun());
            executor->BindOutputs({ &yqa.view, &yqb.view, &yka.view, &ykb.view, &yva.view, &yvb.view });
            ASSERT_TRUE(executor->Predict().ok());
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t s = 0; s < S; ++s) {
                    const int64_t row = (b * S + s) * 48;
                    const int64_t dst = (b * S + s) * 16;
                    for (int64_t c = 0; c < 16; ++c) {
                        const double qv = std::max(0.0, x.Get(row + c));
                        const double kv = std::max(0.0, x.Get(row + 16 + c));
                        const double vv = std::max(0.0, x.Get(row + 32 + c));
                        EXPECT_FLOAT_EQ(yqa.Get(dst + c), static_cast<float>(qv));
                        EXPECT_FLOAT_EQ(yqb.Get(dst + c), static_cast<float>(-qv));
                        EXPECT_FLOAT_EQ(yka.Get(dst + c), static_cast<float>(-kv));
                        EXPECT_FLOAT_EQ(ykb.Get(dst + c), static_cast<float>(2.0 * kv));
                        EXPECT_FLOAT_EQ(yva.Get(dst + c), static_cast<float>(2.0 * vv));
                        EXPECT_FLOAT_EQ(yvb.Get(dst + c), static_cast<float>(vv));
                    }
                }
            }
            yqa.ExpectGuards();
            yqb.ExpectGuards();
            yka.ExpectGuards();
            ykb.ExpectGuards();
            yva.ExpectGuards();
            yvb.ExpectGuards();
        }
    }

    // 5. Empty-tensor check for `Reshape([1, -1, 0, H, D])` synthesized from
    //    `[B, 1, S, 3*H*D] -> Reshape -> Transpose([3,1,0,2,4,5]) -> Split(0) -> Squeeze(0)`
    //    at B = 2 and S = 0, 1, 5 (verifies copied dynamic zero cancels before `-1` inference).
    {
        const auto make_graph = [&]() {
            Builder b("dyn_copy_zero_with_inferred_axis_rt");
            b.AddInput("x", { -1, 1, -1, 48 }, f32);
            b.AddTensor("u", { -1, 1, -1, 48 }, f32);
            b.AddNode("relu_u", "Relu", { "x" }, { "u" });
            b.AddTensor("r1", { -1, 1, -1, 3, 2, 8 }, f32);
            b.AddNode("reshape1", "Reshape", { "u" }, { "r1" }).AddAttribute("shape", Dims{ 0, 1, 0, 3, 2, 8 });
            b.AddTensor("tr", { 3, 1, -1, -1, 2, 8 }, f32);
            b.AddNode("tr1", "Transpose", { "r1" }, { "tr" }).AddAttribute("perm", Dims{ 3, 1, 0, 2, 4, 5 });
            for (const auto * n : { "q0", "k0", "v0" }) {
                b.AddTensor(n, { 1, 1, -1, -1, 2, 8 }, f32);
            }
            auto & sp = b.AddNode("sp", "Split", { "tr" }, { "q0", "k0", "v0" });
            sp.AddAttribute("axis", 0);
            sp.AddAttribute("split", Dims{ 1, 1, 1 });
            for (const auto * n : { "q", "k", "v" }) {
                b.AddTensor(n, { 1, -1, -1, 2, 8 }, f32);
                b.AddNode(std::string("sq_") + n, "Squeeze", { std::string(n) + "0" }, { n })
                    .AddAttribute("axes", Dims{ 0 });
            }
            b.AddOutput("yq", { 1, -1, -1, 2, 8 }, f32);
            b.AddOutput("yk", { 1, -1, -1, 2, 8 }, f32);
            b.AddOutput("yv", { 1, -1, -1, 2, 8 }, f32);
            b.AddNode("op_q", "Relu", { "q" }, { "yq" });
            b.AddNode("op_k", "Neg", { "k" }, { "yk" });
            b.AddNode("op_v", "Add", { "v", "v" }, { "yv" });
            return b.Build();
        };

        Buffer       dummy_x(f32, { 2, 1, 3, 48 });
        auto         executor = CompileGraph(make_graph(),
                                             {
                                         { "x", &dummy_x }
        },
                                             {});
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        for (const auto & stage : owner.ExecutionStages()) {
            for (size_t idx : stage) {
                const auto & op_type = owner.OperatorAt(idx).OpType();
                EXPECT_NE(op_type, "pd_op.transpose");
                EXPECT_NE(op_type, "pd_op.permute_single_axis");
                EXPECT_NE(op_type, "pd_op.split");
            }
        }
        for (int64_t S : { 0, 1, 5 }) {
            constexpr int64_t B = 2;
            Buffer            x(f32, { B, 1, S, 48 });
            Buffer            yq(f32, { 1, B, S, 2, 8 }), yk(f32, { 1, B, S, 2, 8 }), yv(f32, { 1, B, S, 2, 8 });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, static_cast<double>((i * 9 + 1) % 21) - 6.0);
            }
            executor->BindInputs({ &x.view });
            ASSERT_NO_THROW(executor->PrepareForRun());
            if (S == 0) {
                // Verify runtime inferred `[1, 2, 0, 2, 8]` rather than `[1, 0, 0, 2, 8]`:
                // binding wrong shape `[1, 0, 0, 2, 8]` MUST throw.
                Buffer wrong_q(f32, { 1, 0, 0, 2, 8 }), wrong_k(f32, { 1, 0, 0, 2, 8 }),
                    wrong_v(f32, { 1, 0, 0, 2, 8 });
                EXPECT_THROW(executor->BindOutputs({ &wrong_q.view, &wrong_k.view, &wrong_v.view }), std::exception);
            }
            executor->BindOutputs({ &yq.view, &yk.view, &yv.view });
            ASSERT_TRUE(executor->Predict().ok());
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t s = 0; s < S; ++s) {
                    const int64_t row = (b * S + s) * 48;
                    const int64_t dst = (b * S + s) * 16;
                    for (int64_t c = 0; c < 16; ++c) {
                        const double qv = std::max(0.0, x.Get(row + c));
                        const double kv = std::max(0.0, x.Get(row + 16 + c));
                        const double vv = std::max(0.0, x.Get(row + 32 + c));
                        EXPECT_FLOAT_EQ(yq.Get(dst + c), static_cast<float>(qv));
                        EXPECT_FLOAT_EQ(yk.Get(dst + c), static_cast<float>(-kv));
                        EXPECT_FLOAT_EQ(yv.Get(dst + c), static_cast<float>(2.0 * vv));
                    }
                }
            }
            yq.ExpectGuards();
            yk.ExpectGuards();
            yv.ExpectGuards();
        }
    }

    // 6. Full 3-stage LogicalViewPlan fallback (`Squeeze([1]) -> Reshape([0,0,2,8]) ->
    //    Unsqueeze([0,2])`) on `[B, 1, S, 48] -> ... -> shared [1, B, 1, S, 2, 8]`:
    //    zero-copy across all 3 view ops and exact per-branch outputs for non-empty & empty dims.
    {
        const auto make_graph = [&]() {
            Builder b("dyn_three_stage_view_fallback_rt");
            b.AddInput("x", { -1, 1, -1, 48 }, f32);
            b.AddTensor("u", { -1, 1, -1, 48 }, f32);
            b.AddNode("relu_u", "Relu", { "x" }, { "u" });
            b.AddTensor("r1", { -1, 1, -1, 3, 2, 8 }, f32);
            b.AddNode("reshape1", "Reshape", { "u" }, { "r1" }).AddAttribute("shape", Dims{ 0, 1, 0, 3, 2, 8 });
            b.AddTensor("tr", { 3, -1, 1, -1, 2, 8 }, f32);
            b.AddNode("tr1", "Transpose", { "r1" }, { "tr" }).AddAttribute("perm", Dims{ 3, 0, 1, 2, 4, 5 });
            for (const auto * n : { "q0", "k0", "v0" }) {
                b.AddTensor(n, { 1, -1, 1, -1, 2, 8 }, f32);
            }
            auto & sp = b.AddNode("sp", "Split", { "tr" }, { "q0", "k0", "v0" });
            sp.AddAttribute("axis", 0);
            sp.AddAttribute("split", Dims{ 1, 1, 1 });
            b.AddOutput("yqa", { 1, -1, 1, -1, 2, 8 }, f32);
            b.AddOutput("yqb", { 1, -1, 1, -1, 2, 8 }, f32);
            b.AddOutput("yka", { 1, -1, 1, -1, 2, 8 }, f32);
            b.AddOutput("ykb", { 1, -1, 1, -1, 2, 8 }, f32);
            b.AddOutput("yva", { 1, -1, 1, -1, 2, 8 }, f32);
            b.AddOutput("yvb", { 1, -1, 1, -1, 2, 8 }, f32);
            b.AddNode("op_qa", "Relu", { "q0" }, { "yqa" });
            b.AddNode("op_qb", "Neg", { "q0" }, { "yqb" });
            b.AddNode("op_ka", "Neg", { "k0" }, { "yka" });
            b.AddNode("op_kb", "Add", { "k0", "k0" }, { "ykb" });
            b.AddNode("op_va", "Add", { "v0", "v0" }, { "yva" });
            b.AddNode("op_vb", "Relu", { "v0" }, { "yvb" });
            return b.Build();
        };

        Buffer       dummy_x(f32, { 2, 1, 3, 48 });
        auto         executor = CompileGraph(make_graph(),
                                             {
                                         { "x", &dummy_x }
        },
                                             {});
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        for (const auto & stage : owner.ExecutionStages()) {
            for (size_t idx : stage) {
                const auto & op_type = owner.OperatorAt(idx).OpType();
                EXPECT_NE(op_type, "pd_op.transpose");
                EXPECT_NE(op_type, "pd_op.permute_single_axis");
                EXPECT_NE(op_type, "pd_op.split");
                EXPECT_NE(op_type, "pd_op.squeeze");
                EXPECT_NE(op_type, "pd_op.reshape");
                EXPECT_NE(op_type, "pd_op.unsqueeze");
            }
        }
        for (const auto [B, S] : std::vector<std::pair<int64_t, int64_t>>{
                 { 2, 3 },
                 { 1, 1 },
                 { 2, 0 },
                 { 0, 3 }
        }) {
            Buffer x(f32, { B, 1, S, 48 });
            Buffer yqa(f32, { 1, B, 1, S, 2, 8 }), yqb(f32, { 1, B, 1, S, 2, 8 });
            Buffer yka(f32, { 1, B, 1, S, 2, 8 }), ykb(f32, { 1, B, 1, S, 2, 8 });
            Buffer yva(f32, { 1, B, 1, S, 2, 8 }), yvb(f32, { 1, B, 1, S, 2, 8 });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, static_cast<double>((i * 13 + 2) % 23) - 7.0);
            }
            executor->BindInputs({ &x.view });
            ASSERT_NO_THROW(executor->PrepareForRun());
            executor->BindOutputs({ &yqa.view, &yqb.view, &yka.view, &ykb.view, &yva.view, &yvb.view });
            ASSERT_TRUE(executor->Predict().ok());
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t s = 0; s < S; ++s) {
                    const int64_t row = (b * S + s) * 48;
                    const int64_t dst = (b * S + s) * 16;
                    for (int64_t c = 0; c < 16; ++c) {
                        const double qv = std::max(0.0, x.Get(row + c));
                        const double kv = std::max(0.0, x.Get(row + 16 + c));
                        const double vv = std::max(0.0, x.Get(row + 32 + c));
                        EXPECT_FLOAT_EQ(yqa.Get(dst + c), static_cast<float>(qv));
                        EXPECT_FLOAT_EQ(yqb.Get(dst + c), static_cast<float>(-qv));
                        EXPECT_FLOAT_EQ(yka.Get(dst + c), static_cast<float>(-kv));
                        EXPECT_FLOAT_EQ(ykb.Get(dst + c), static_cast<float>(2.0 * kv));
                        EXPECT_FLOAT_EQ(yva.Get(dst + c), static_cast<float>(2.0 * vv));
                        EXPECT_FLOAT_EQ(yvb.Get(dst + c), static_cast<float>(vv));
                    }
                }
            }
            yqa.ExpectGuards();
            yqb.ExpectGuards();
            yka.ExpectGuards();
            ykb.ExpectGuards();
            yva.ExpectGuards();
            yvb.ExpectGuards();
        }
    }
}

TEST(DefaultTensorLayoutPlan, SplitConcatAndReshapeAliasingPreserveLogicalSemantics) {
    // 1. Dynamic Concat places producers directly into rebound caller output.
    {
        Builder builder("concat_direct_destinations");
        builder.AddInput("a", { -1, 2 }, core::dtype::kFloat32);
        builder.AddInput("b", { -1, 3 }, core::dtype::kFloat32);
        builder.AddTensor("u", { -1, 2 }, core::dtype::kFloat32);
        builder.AddTensor("v", { -1, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { -1, 5 }, core::dtype::kFloat32);
        builder.AddNode("relu", "Relu", { "a" }, { "u" });
        builder.AddNode("neg", "Neg", { "b" }, { "v" });
        builder.AddNode("concat", "Concat", { "u", "v" }, { "y" }).AddAttribute("axis", -1);
        Buffer       a(core::dtype::kFloat32, { 2, 2 }), b(core::dtype::kFloat32, { 2, 3 });
        auto         executor = CompileGraph(builder.Build(),
                                             {
                                         { "a", &a },
                                         { "b", &b }
        },
                                             {});
        const auto & item     = FindItem(*executor, "pd_op.concat");
        for (int64_t rows : { 2, 3, 2 }) {
            Buffer x(core::dtype::kFloat32, { rows, 2 }), z(core::dtype::kFloat32, { rows, 3 }),
                y(core::dtype::kFloat32, { rows, 5 });
            for (int64_t i = 0; i < x.Count(); ++i) {
                x.Set(i, i - 2);
            }
            for (int64_t i = 0; i < z.Count(); ++i) {
                z.Set(i, i + 1);
            }
            executor->BindInputs({ &x.view, &z.view });
            executor->PrepareForRun();
            executor->BindOutputs({ &y.view });
            ASSERT_TRUE(executor->Predict().ok());
            EXPECT_EQ(item.GetInput(0).data, y.view.data);
            EXPECT_EQ(item.GetInput(1).data, static_cast<uint8_t *>(y.view.data) + 2 * sizeof(float));
            EXPECT_EQ(item.GetInput(0).strides[0], 5);
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < 2; ++c) {
                    EXPECT_EQ(y.Get(r * 5 + c), std::max(0., x.Get(r * 2 + c)));
                }
                for (int64_t c = 0; c < 3; ++c) {
                    EXPECT_EQ(y.Get(r * 5 + 2 + c), -z.Get(r * 3 + c));
                }
            }
            y.ExpectGuards();
        }
    }

    // 2. Non-root exact reshape exported as graph output + borrowed Split->Concat rejected rejoin.
    {
        const auto dtype = core::dtype::kFloat32;
        Builder    builder("non_root_reshape_output");
        builder.AddInput("x", { 6 }, dtype);
        builder.AddTensor("u", { 6 }, dtype);
        builder.AddInitializer("shape", { 2 }, core::dtype::kInt64);
        builder.AddOutput("y", { 2, 3 }, dtype);
        builder.AddNode("relu", "Relu", { "x" }, { "u" });
        builder.AddNode("reshape", "Reshape", { "u", "shape" }, { "y" }).SetSinceVersion(14);
        Buffer x(dtype, { 6 }), shape(core::dtype::kInt64, { 2 }), y(dtype, { 2, 3 });
        shape.Set(0, 2);
        shape.Set(1, 3);
        for (int64_t i = 0; i < 6; ++i) {
            x.Set(i, i + 1);
        }
        auto executor = CompileGraph(builder.Build(),
                                     {
                                         { "x", &x }
        },
                                     { { "shape", &shape } });
        executor->BindOutputs({ &y.view });
        ASSERT_TRUE(executor->Predict().ok());
        EXPECT_EQ(FindItem(*executor, "pd_op.relu").GetOutput(0).data, y.view.data);

        Builder rejoin("borrowed_split_concat_rejoin_rejected");
        rejoin.AddInput("x", { 2, 5 }, dtype);
        rejoin.AddTensor("p", { 2, 2 }, dtype);
        rejoin.AddTensor("q", { 2, 3 }, dtype);
        rejoin.AddOutput("y", { 2, 5 }, dtype);
        auto & split = rejoin.AddNode("split", "Split", { "x" }, { "p", "q" });
        split.AddAttribute("axis", -1);
        split.AddAttribute("split", Dims{ 2, 3 });
        rejoin.AddNode("concat", "Concat", { "p", "q" }, { "y" }).AddAttribute("axis", -1);

        auto                            imported = cinn::tile_compiler::SpineGraphImporter::Import(*rejoin.Build());
        operator_impl::TensorLayoutPlan plan;
        plan.Analyze(imported, /*parallel_stages=*/true);
        const pir::Operation *split_op = nullptr, *concat_op = nullptr;
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.split") {
                split_op = &op;
            } else if (op.name() == "pd_op.concat") {
                concat_op = &op;
            }
        }
        ASSERT_NE(split_op, nullptr);
        ASSERT_NE(concat_op, nullptr);
        EXPECT_TRUE(plan.AliasOnly(split_op));
        EXPECT_FALSE(plan.AliasOnly(concat_op));
    }
}

TEST(DefaultTensorLayoutPlan, SplitCanAliasReadOnlyConvAddResidual) {
    const Dims whole{ 1, 1, 2, 6 }, half{ 1, 1, 2, 3 }, weights{ 3, 3, 1, 1 };
    Builder    builder("split_old_version_protection");
    builder.AddInput("x", whole, core::dtype::kFloat32);
    builder.AddInput("c", half, core::dtype::kInt8);
    builder.AddInitializer("w", weights, core::dtype::kInt8);
    builder.AddInitializer("bias", { 3 }, core::dtype::kFloat32);
    builder.AddInitializer("s", {}, core::dtype::kFloat32);
    builder.AddInitializer("z", {}, core::dtype::kInt8);
    builder.AddTensor("u", whole, core::dtype::kInt8);
    for (const auto * name : { "a", "b", "cq" }) {
        builder.AddTensor(name, half, core::dtype::kInt8);
    }
    for (const auto * name : { "cd", "conv", "conv_decoded", "ad", "sum" }) {
        builder.AddTensor(name, half, core::dtype::kFloat32);
    }
    builder.AddTensor("wd", weights, core::dtype::kFloat32);
    builder.AddTensor("ud", whole, core::dtype::kFloat32);
    builder.AddOutput("y", half, core::dtype::kInt8);
    builder.AddOutput("old", whole, core::dtype::kFloat32);
    builder.AddNode("quantize", "QuantizeLinear", { "x", "s", "z" }, { "u" });
    auto & split = builder.AddNode("split", "Split", { "u" }, { "a", "b" });
    split.AddAttribute("axis", -1);
    split.AddAttribute("split", Dims{ 3, 3 });
    builder.AddNode("cdq", "DequantizeLinear", { "c", "s", "z" }, { "cd" });
    builder.AddNode("wdq", "DequantizeLinear", { "w", "s", "z" }, { "wd" });
    auto & conv     = builder.AddNode("conv", "Conv", { "cd", "wd", "bias" }, { "conv" });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
    builder.AddNode("cq", "QuantizeLinear", { "conv", "s", "z" }, { "cq" });
    builder.AddNode("cdq2", "DequantizeLinear", { "cq", "s", "z" }, { "conv_decoded" });
    builder.AddNode("adq", "DequantizeLinear", { "a", "s", "z" }, { "ad" });
    builder.AddNode("add", "Add", { "conv_decoded", "ad" }, { "sum" });
    builder.AddNode("yq", "QuantizeLinear", { "sum", "s", "z" }, { "y" });
    builder.AddNode("udq", "DequantizeLinear", { "u", "s", "z" }, { "ud" });
    builder.AddNode("old_reader", "Neg", { "ud" }, { "old" });
    Buffer x(core::dtype::kFloat32, whole), c(core::dtype::kInt8, half), w(core::dtype::kInt8, weights),
        bias(core::dtype::kFloat32, { 3 });
    Buffer scale(core::dtype::kFloat32, {}), zero(core::dtype::kInt8, {}), y(core::dtype::kInt8, half),
        old(core::dtype::kFloat32, whole);
    for (int64_t i = 0; i < x.Count(); ++i) {
        x.Set(i, i + 1);
    }
    for (int64_t i = 0; i < c.Count(); ++i) {
        c.Set(i, i + 1);
    }
    for (int64_t i = 0; i < w.Count(); ++i) {
        w.Set(i, 1);
    }
    for (int64_t i = 0; i < bias.Count(); ++i) {
        bias.Set(i, 0);
    }
    scale.Set(0, 1);
    zero.Set(0, 0);
    auto                          executor = CompileGraph(builder.Build(),
                                                          {
                                     { "x", &x },
                                     { "c", &c }
    },
                                                          { { "w", &w }, { "bias", &bias }, { "s", &scale }, { "z", &zero } });
    std::vector<const DLTensor *> outputs;
    for (const auto & name : executor->GetOrderedOutputs()) {
        outputs.push_back(name == "y" ? &y.view : &old.view);
    }
    executor->BindOutputs(outputs);
    ASSERT_TRUE(executor->Predict().ok());
    const auto & item  = FindItem(*executor, "pd_op.split");
    const auto & fused = FindItem(*executor, "pd_op.conv2d_im2col_mmt4d_with_binary");
    EXPECT_NE(fused.GetInput(9).data, fused.GetOutput(0).data);
    EXPECT_EQ(item.GetOutput(0).data, item.GetInput(0).data);
    EXPECT_EQ(fused.GetInput(9).strides[2], 6);
    EXPECT_EQ(fused.GetOutput(0).strides[2], 3);
    for (int64_t i = 0; i < old.Count(); ++i) {
        EXPECT_EQ(old.Get(i), -x.Get(i));
    }
    for (int64_t i = 0; i < y.Count(); ++i) {
        EXPECT_EQ(y.Get(i), c.Get(i / 3 * 3) + c.Get(i / 3 * 3 + 1) + c.Get(i / 3 * 3 + 2) + x.Get(i / 3 * 6 + i % 3));
    }
}

TEST(DefaultTensorLayoutPlan, InvalidBroadcastDoesNotPoisonExecutor) {
    const auto dtype = core::dtype::kFloat32;
    Builder    builder("recover_dynamic_broadcast");
    builder.AddInput("a", { -1 }, dtype);
    builder.AddInput("b", { -1 }, dtype);
    builder.AddOutput("y", { -1 }, dtype);
    builder.AddNode("add", "Add", { "a", "b" }, { "y" }).SetSinceVersion(13);

    Buffer a(dtype, { 2 }), b(dtype, { 2 }), incompatible(dtype, { 3 }), y(dtype, { 2 });
    a.Set(0, 1);
    a.Set(1, 2);
    b.Set(0, 10);
    b.Set(1, 20);
    auto executor = CompileGraph(builder.Build(),
                                 {
                                     { "a", &a },
                                     { "b", &b }
    },
                                 {});
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    EXPECT_EQ(y.Get(0), 11);

    executor->BindInputs({ &a.view, &incompatible.view });
    EXPECT_THROW(executor->PrepareForRun(), std::exception);
    EXPECT_THROW(executor->GetOutputInfo(0), std::exception);

    a.Set(0, 3);
    executor->BindInputs({ &a.view, &b.view });
    ASSERT_NO_THROW(executor->PrepareForRun());
    executor->BindOutputs({ &y.view });
    ASSERT_TRUE(executor->Predict().ok());
    EXPECT_EQ(y.Get(0), 13);
    EXPECT_EQ(y.Get(1), 22);
}

TEST(DefaultShapeCache, EvictionRestoresAliasesWorkspacesAndSamePadding) {
    // 1. LRU eviction with Split alias offsets + Softmax workspace.
    {
        const auto dtype = core::dtype::kFloat32;
        Builder    builder("dynamic_cache_alias_workspace");
        builder.AddInput("x", { -1, 16 }, dtype);
        builder.AddTensor("u", { -1, 16 }, dtype);
        builder.AddTensor("p", { -1, 6 }, dtype);
        builder.AddTensor("q", { -1, 10 }, dtype);
        builder.AddTensor("sp", { -1, 6 }, dtype);
        builder.AddTensor("sq", { -1, 10 }, dtype);
        builder.AddOutput("y", { -1, 16 }, dtype);
        builder.AddNode("relu", "Relu", { "x" }, { "u" });
        auto & split = builder.AddNode("split", "Split", { "u" }, { "p", "q" });
        split.AddAttribute("axis", -1);
        split.AddAttribute("split", Dims{ 6, 10 });
        auto & sm0 = builder.AddNode("sm0", "Softmax", { "p" }, { "sp" });
        sm0.SetSinceVersion(13);
        sm0.AddAttribute("axis", 1);
        auto & sm1 = builder.AddNode("sm1", "Softmax", { "q" }, { "sq" });
        sm1.SetSinceVersion(13);
        sm1.AddAttribute("axis", 1);
        builder.AddNode("concat", "Concat", { "sp", "sq" }, { "y" }).AddAttribute("axis", -1);

        framework::SpineExecutorOptions rt;
        rt.num_threads    = 2;
        rt.core_arch_info = DefaultArch();
        operator_impl::SpineDefaultExecutorOptions opts;
        opts.shape_bucket_size = 2;
        operator_impl::SpineDefaultGraphExecutor executor(builder.Build(), rt, opts);
        executor.Compile();

        size_t                                        peak_cap = 0;
        const std::vector<std::pair<int64_t, size_t>> seq{
            { 4,  0 },
            { 32, 0 },
            { 4,  1 },
            { 16, 1 },
            { 32, 1 },
        };
        for (size_t step = 0; step < seq.size(); ++step) {
            const auto [rows, expected_hits] = seq[step];
            Buffer x(dtype, { rows, 16 }), y(dtype, { rows, 16 });
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < 16; ++c) {
                    x.Set(r * 16 + c, (c == 0 || c == 6) ? static_cast<double>((r + step) % 3) : 0.0);
                }
            }
            executor.BindInputs({ &x.view });
            executor.PrepareForRun();
            EXPECT_EQ(executor.ShapeCacheHits(), expected_hits);
            EXPECT_GT(executor.WorkspaceBytes(), 0u);
            EXPECT_GE(executor.ArenaCapacityBytes(), peak_cap);
            peak_cap = executor.ArenaCapacityBytes();
            executor.BindOutputs({ &y.view });
            ASSERT_TRUE(executor.Predict().ok());
            const auto & split_item = FindItem(executor, "pd_op.split");
            EXPECT_EQ(split_item.GetOutput(0).data, FindItem(executor, "pd_op.relu").GetOutput(0).data);
            EXPECT_EQ(split_item.GetOutput(1).data,
                      static_cast<uint8_t *>(split_item.GetOutput(0).data) + 6 * sizeof(float));
            y.ExpectGuards();
        }
    }

    // 2. Restores SAME_UPPER padding and prepared weights across equal output widths (5 vs 6 -> 3).
    {
        const auto dtype = core::dtype::kFloat32;
        Builder    builder("shape_conv_pads");
        builder.AddInput("x", { 1, 1, -1, 1 }, dtype);
        builder.AddInitializer("w", { 1, 1, 1, 3 }, dtype);
        builder.AddOutput("y", { 1, 1, -1, 1 }, dtype);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("auto_pad", std::string("SAME_UPPER"));
        conv.AddAttribute("strides", Dims{ 1, 2 });
        Buffer weights(dtype, { 1, 1, 1, 3 }), initial(dtype, { 1, 1, 5, 1 });
        for (int i = 0; i < 3; ++i) {
            weights.Set(i, 1);
        }
        auto         executor = CompileGraph(builder.Build(),
                                             {
                                         { "x", &initial }
        },
                                             { { "w", &weights } });
        const auto & owner    = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        ASSERT_GT(owner.PreparedConstantCount(), 0u);
        const auto * prepared = owner.PreparedConstantData(0);
        for (int64_t width : { 6, 5 }) {
            Buffer x(dtype, { 1, 1, width, 1 }), y(dtype, { 1, 1, 3, 1 });
            for (int64_t i = 0; i < width; ++i) {
                x.Set(i, i + 1);
            }
            executor->BindInputs({ &x.view });
            executor->PrepareForRun();
            executor->BindOutputs({ &y.view });
            ASSERT_TRUE(executor->Predict().ok());
            EXPECT_EQ(owner.PreparedConstantData(0), prepared);
            EXPECT_EQ(y.Get(0), width == 5 ? 3 : 6);
            EXPECT_EQ(y.Get(1), width == 5 ? 9 : 12);
            EXPECT_EQ(y.Get(2), width == 5 ? 9 : 11);
        }
        EXPECT_EQ(owner.ShapeCacheHits(), 1u);
    }
}

TEST(DefaultExecutionStages, SiblingStageGroupingAndFailurePropagation) {
    // 1. Only direct siblings share a stage before depth-first descent.
    {
        const auto dtype = core::dtype::kFloat32;
        const Dims shape{ 67 };
        Builder    builder("parallel_branches");
        builder.AddInput("x", shape, dtype);
        for (const auto * name : { "r", "a1", "a2", "b1", "b2" }) {
            builder.AddTensor(name, shape, dtype);
        }
        builder.AddOutput("y", shape, dtype);
        builder.AddNode("root", "Neg", { "x" }, { "r" });
        builder.AddNode("left", "Abs", { "r" }, { "a1" });
        builder.AddNode("left_neg", "Neg", { "a1" }, { "a2" });
        builder.AddNode("right", "Relu", { "r" }, { "b1" });
        builder.AddNode("right_neg", "Neg", { "b1" }, { "b2" });
        builder.AddNode("join", "Sub", { "a2", "b2" }, { "y" });

        Buffer       x(dtype, shape), y(dtype, shape);
        auto         executor = CompileGraph(builder.Build(),
                                             {
                                         { "x", &x }
        },
                                             {});
        const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        const auto & stages   = native.ExecutionStages();
        ASSERT_EQ(stages.size(), 5u);
        EXPECT_EQ(stages[1].size(), 2u);
        const auto & a = native.OperatorAt(stages[1][0]).GetOutput(0);
        const auto & b = native.OperatorAt(stages[1][1]).GetOutput(0);
        EXPECT_NE(a.data, b.data);
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i - 31);
        }
        executor->BindOutputs({ &y.view });
        ASSERT_TRUE(executor->Predict().ok());
        for (int64_t i = 0; i < y.Count(); ++i) {
            EXPECT_EQ(y.Get(i), -std::abs(-x.Get(i)) + std::max(0., -x.Get(i)));
        }
        y.ExpectGuards();
    }

    // 2. Collective sibling failure completes sibling collective but stops consumers.
    {
        const auto dtype = core::dtype::kFloat32;
        Builder    builder("collective_siblings");
        builder.AddInput("x", { 4 }, dtype);
        builder.AddTensor("neg", { 4 }, dtype);
        builder.AddTensor("a", { 2 }, dtype);
        builder.AddTensor("b", { 2 }, dtype);
        builder.AddNode("negate", "Neg", { "x" }, { "neg" });
        auto & split = builder.AddNode("split", "Split", { "neg" }, { "a", "b" });
        split.AddAttribute("axis", 0);
        split.AddAttribute("split", Dims{ 2, 2 });
        for (const std::string name : { "a", "b" }) {
            builder.AddTensor(name + "_q", { 2 }, core::dtype::kUInt8);
            builder.AddTensor(name + "_s", {}, dtype);
            builder.AddTensor(name + "_z", {}, core::dtype::kUInt8);
            builder
                .AddNode(name + "_quantize", "DynamicQuantizeLinear", { name },
                         { name + "_q", name + "_s", name + "_z" })
                .SetSinceVersion(11);
        }
        builder.AddOutput("y", {}, dtype);
        builder.AddNode("sum", "Add", { "a_s", "b_s" }, { "y" });
        Buffer       x(dtype, { 4 }), y(dtype, {});
        auto         executor = CompileGraph(builder.Build(),
                                             {
                                         { "x", &x }
        },
                                             {});
        const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        ASSERT_EQ(native.ExecutionStages()[1].size(), 2u);
        const auto & first      = native.OperatorAt(native.ExecutionStages()[1][0]);
        const auto & second     = native.OperatorAt(native.ExecutionStages()[1][1]);
        const auto & split_item = FindItem(*executor, "pd_op.split");
        executor->BindOutputs({ &y.view });
        x.Set(0, 0);
        x.Set(1, 255);
        x.Set(2, 0);
        x.Set(3, 510);
        ASSERT_TRUE(executor->Predict().ok());
        EXPECT_EQ(y.Get(0), 3);

        const auto bad            = first.GetInput(0).data == split_item.GetOutput(0).data ? 1 : 3;
        const auto valid          = x.Get(bad);
        auto *     sibling_scale  = static_cast<float *>(second.GetOutput(1).data);
        const auto expected_scale = *sibling_scale;
        x.Set(bad, std::numeric_limits<float>::infinity());
        *sibling_scale = -1;
        y.Set(0, -1);
        EXPECT_THROW((void) executor->Predict(), std::exception);
        EXPECT_EQ(*sibling_scale, expected_scale);
        EXPECT_EQ(y.Get(0), -1);
        x.Set(bad, valid);
        ASSERT_TRUE(executor->Predict().ok());
        EXPECT_EQ(y.Get(0), 3);
    }
}

TEST(DefaultExecutionStages, UnifiedArenaAndSingleWorkerReuseWorkspaceAndActivations) {
    // 1. Staggered activation and workspace share the unified arena.
    {
        const auto dtype = core::dtype::kFloat32;
        const Dims big{ 64, 64 }, small{ 1, 64 };
        Builder    builder("staggered_activation_workspace");
        builder.AddInput("x", big, dtype);
        builder.AddTensor("a", big, dtype);
        builder.AddTensor("b", small, dtype);
        builder.AddOutput("y", small, dtype);
        builder.AddNode("neg", "Neg", { "x" }, { "a" });
        auto & reduce = builder.AddNode("reduce", "ReduceMean", { "a" }, { "b" });
        reduce.SetSinceVersion(13);
        reduce.AddAttribute("axes", Dims{ 0 });
        reduce.AddAttribute("keepdims", 1);
        auto & softmax = builder.AddNode("softmax", "Softmax", { "b" }, { "y" });
        softmax.SetSinceVersion(13);
        softmax.AddAttribute("axis", 1);

        Buffer       x(dtype, big), y(dtype, small);
        auto         executor = CompileGraph(builder.Build(),
                                             {
                                         { "x", &x }
        },
                                             {});
        const auto & native   = dynamic_cast<const operator_impl::SpineDefaultGraphExecutor &>(*executor);
        const size_t a_bytes  = utils::ceil_align<size_t>(big[0] * big[1] * sizeof(float), SPINE_CACHE_LINE);
        const size_t b_bytes  = utils::ceil_align<size_t>(small[0] * small[1] * sizeof(float), SPINE_CACHE_LINE);
        const size_t ws_bytes = native.WorkspaceBytes();
        ASSERT_GT(ws_bytes, 0u);
        EXPECT_EQ(native.TemporaryBytes(), b_bytes + std::max(a_bytes, ws_bytes));
        EXPECT_LT(native.TemporaryBytes(), a_bytes + b_bytes + ws_bytes);
    }

    // 2. Single worker reuses sibling workspaces vs two workers running concurrently.
    {
        const auto dtype = core::dtype::kFloat32;
        Builder    builder("single_worker_parallel_softmax");
        builder.AddInput("x", { 6, 32 }, dtype);
        builder.AddTensor("a", { 3, 32 }, dtype);
        builder.AddTensor("b", { 3, 32 }, dtype);
        auto & split = builder.AddNode("split", "Split", { "x" }, { "a", "b" });
        split.AddAttribute("axis", 0);
        split.AddAttribute("split", Dims{ 3, 3 });
        for (const std::string name : { "a", "b" }) {
            builder.AddTensor(name + "_rows", { 3, 32 }, dtype);
            auto & op = builder.AddNode(name + "_softmax", "Softmax", { name }, { name + "_rows" });
            op.SetSinceVersion(13);
            op.AddAttribute("axis", 1);
        }
        builder.AddOutput("y", { 3, 32 }, dtype);
        builder.AddNode("join", "Add", { "a_rows", "b_rows" }, { "y" });
        const auto graph = builder.Build();
        const auto run   = [&](uint32_t workers) {
            framework::SpineExecutorOptions rt;
            rt.num_threads    = workers;
            rt.core_arch_info = DefaultArch();
            operator_impl::SpineDefaultGraphExecutor exec(std::make_unique<framework::SpineGraph>(*graph), rt);
            exec.Compile();
            Buffer x(dtype, { 6, 32 }), y(dtype, { 3, 32 });
            for (int64_t i = 0; i < y.Count(); ++i) {
                x.Set(i, 0);
                x.Set(i + y.Count(), i % 32 == 0 ? 1 : 0);
            }
            exec.BindInputs({ &x.view });
            exec.PrepareForRun();
            exec.BindOutputs({ &y.view });
            EXPECT_TRUE(exec.Predict().ok());
            const size_t ws0 = utils::ceil_align<size_t>(exec.OperatorAt(exec.ExecutionStages()[0][0]).WorkspaceBytes(),
                                                           SPINE_CACHE_LINE);
            return std::tuple{ exec.TemporaryBytes(), exec.WorkspaceBytes(), ws0 };
        };
        const auto [t1, w1, ws1] = run(1);
        const auto [t2, w2, ws2] = run(2);
        const size_t act_bytes   = utils::ceil_align<size_t>(3 * 32 * sizeof(float), SPINE_CACHE_LINE);
        EXPECT_EQ(w1, ws1);
        EXPECT_EQ(t1, 2 * act_bytes + ws1);
        EXPECT_EQ(w2, 2 * ws2);
        EXPECT_EQ(t2, 2 * act_bytes + 2 * ws2);
    }

    // 3. Single worker reuses expired sibling activations across stage ops.
    {
        const auto dtype = core::dtype::kFloat32;
        const Dims big{ 64, 64 }, tiny{ 1, 64 };
        Builder    builder("single_worker_sibling_activation_reuse");
        builder.AddInput("x", big, dtype);
        builder.AddTensor("a", big, dtype);
        builder.AddTensor("p", tiny, dtype);
        builder.AddTensor("big_b", big, dtype);
        builder.AddOutput("y0", big, dtype);
        builder.AddOutput("y1", big, dtype);
        builder.AddNode("neg", "Neg", { "x" }, { "a" });
        auto & red = builder.AddNode("red", "ReduceMean", { "a" }, { "p" });
        red.SetSinceVersion(13);
        red.AddAttribute("axes", Dims{ 0 });
        red.AddAttribute("keepdims", 1);
        builder.AddNode("add_b", "Add", { "x", "p" }, { "big_b" }).SetSinceVersion(13);
        builder.AddNode("out0", "Add", { "a", "p" }, { "y0" }).SetSinceVersion(13);
        builder.AddNode("out1", "Relu", { "big_b" }, { "y1" });
        const auto graph = builder.Build();
        const auto run   = [&](uint32_t workers) {
            framework::SpineExecutorOptions rt;
            rt.num_threads    = workers;
            rt.core_arch_info = DefaultArch();
            operator_impl::SpineDefaultGraphExecutor exec(std::make_unique<framework::SpineGraph>(*graph), rt);
            exec.Compile();
            Buffer x(dtype, big), y0(dtype, big), y1(dtype, big);
            exec.BindInputs({ &x.view });
            exec.PrepareForRun();
            exec.BindOutputs({ &y0.view, &y1.view });
            EXPECT_TRUE(exec.Predict().ok());
            return exec.TemporaryBytes();
        };
        const size_t big_b  = utils::ceil_align<size_t>(64 * 64 * sizeof(float), SPINE_CACHE_LINE);
        const size_t tiny_b = utils::ceil_align<size_t>(1 * 64 * sizeof(float), SPINE_CACHE_LINE);
        EXPECT_EQ(run(1), big_b + tiny_b);
        EXPECT_EQ(run(2), 2 * big_b + tiny_b);
    }
}

TEST(SharedGridSampleWorkspace, DefaultAccumulatesHalfInputsWithZeroWorkspace) {
    using Half       = _spe_fp16_;
    const auto dtype = core::dtype::kFloat16;
    int64_t    x_shape[]{ 1, 1, 2, 2 }, grid_shape[]{ 1, 1, 1, 2 }, y_shape[]{ 1, 1, 1, 1 };
    Half x[]{ Half(2048.f), Half(1.f), Half(-2048.f), Half(3.f) }, grid[]{ Half(0.f), Half(0.f) }, y[]{ Half(-1.f) };
    auto image       = core::MakeTensor(x, dtype, 4, x_shape);
    auto coordinates = core::MakeTensor(grid, dtype, 4, grid_shape);
    auto output      = core::MakeTensor(y, dtype, 4, y_shape);
    PirItems                           ops;
    auto                               item = ops.Wire("pd_op.grid_sample", { &image, &coordinates }, { &output });
    operator_impl::NativeKernelOptions options;
    item->KernelDispatch(options);
    ASSERT_EQ(item->WorkspaceBytes(), 0u);
    item->Predict(0, 1, nullptr, nullptr);
    EXPECT_EQ(static_cast<float>(y[0]), 1.f);
}

TEST(SharedAttentionWorkspace, DefaultBorrowsPlannedScratchWithoutAWorkerContext) {
    const Dims         shape{ 1, 1, 9, 4 };
    int64_t            dims[]{ 1, 1, 9, 4 }, strides[]{ 36, 36, 4, 1 };
    std::vector<float> q(36, 0), k(q), v(36), y(36, -999);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = float(i);
    }
    DLTensor                views[]{ core::MakeTensor(q.data(), core::dtype::kFloat32, 4, dims, strides),
                                     core::MakeTensor(k.data(), core::dtype::kFloat32, 4, dims, strides),
                                     core::MakeTensor(v.data(), core::dtype::kFloat32, 4, dims, strides),
                                     core::MakeTensor(y.data(), core::dtype::kFloat32, 4, dims, strides) };
    PirItems                ops;
    const pir::AttributeMap attrs{
        { "q_num_heads", ops.builder.int64_attr(1) }
    };
    auto item = ops.Wire("pd_op.attention", { &views[0], &views[1], &views[2] }, { &views[3] }, {}, attrs);
    operator_impl::NativeKernelOptions options;
    options.workers     = 3;
    options.vector_bits = 128;
    const operator_impl::SpineTensorInfo              spec{ core::dtype::kFloat32, shape };
    const std::vector<operator_impl::SpineTensorInfo> specs{ spec, spec, spec };
    auto dispatch = operator_impl::CreateAttentionDispatch(*item, specs, spec, options);
    dispatch->ReDispatch(*item, specs, spec, options);
    ASSERT_GT(dispatch->WorkspaceBytes(), 0u);
    auto * scratch = static_cast<uint8_t *>(spert::Alloc(dispatch->WorkspaceBytes() + 128));
    ASSERT_NE(scratch, nullptr);
    std::memset(scratch, 0xa5, dispatch->WorkspaceBytes() + 128);
    for (int id = 0; id < 3; ++id) {
        dispatch->Run(item->GetInputs(), item->GetOutputs(), scratch + 64, id, 3, nullptr);
    }
    for (size_t i = 0; i < y.size(); ++i) {
        EXPECT_NEAR(y[i], 16.f + float(i % 4), 2e-5);
    }
    EXPECT_TRUE(std::all_of(scratch, scratch + 64, [](auto val) { return val == 0xa5; }));
    EXPECT_TRUE(std::all_of(scratch + 64 + dispatch->WorkspaceBytes(), scratch + 128 + dispatch->WorkspaceBytes(),
                            [](auto val) { return val == 0xa5; }));
    spert::Free(scratch);
}

TEST(SharedRotaryWorkspace, DefaultDispatchZeroWorkspaceForNonInterleavedAndTcmOrFallbackForInterleaved) {
    const auto float_bits = [](float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    };
    constexpr int64_t  B = 1, H = 3, S = 5, D = 10, Half = 5;
    int64_t            x_dims[]{ B, S, H * D }, x_strides[]{ S * H * D, H * D, 1 };
    int64_t            c_dims[]{ B, S, Half }, c_strides[]{ S * Half, Half, 1 };
    std::vector<float> x(B * S * H * D), cos_v(B * S * Half), sin_v(B * S * Half), y(B * S * H * D, -999.f);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = float(int(i % 23) - 11) * 0.125f;
    }
    for (size_t i = 0; i < cos_v.size(); ++i) {
        cos_v[i] = std::cos(float(i) * 0.17f);
        sin_v[i] = std::sin(float(i) * 0.17f);
    }
    DLTensor views[]{ core::MakeTensor(x.data(), core::dtype::kFloat32, 3, x_dims, x_strides),
                      core::MakeTensor(cos_v.data(), core::dtype::kFloat32, 3, c_dims, c_strides),
                      core::MakeTensor(sin_v.data(), core::dtype::kFloat32, 3, c_dims, c_strides),
                      core::MakeTensor(y.data(), core::dtype::kFloat32, 3, x_dims, x_strides) };
    const operator_impl::SpineTensorInfo x_spec{
        core::dtype::kFloat32, { B, S, H * D }
    };
    const operator_impl::SpineTensorInfo c_spec{
        core::dtype::kFloat32, { B, S, Half }
    };
    const std::vector<operator_impl::SpineTensorInfo> specs{ x_spec, c_spec, c_spec };

    // 1. interleaved=0: zero external workspace required, works with workspace=nullptr and context=nullptr.
    {
        PirItems                ops;
        const pir::AttributeMap attrs{
            { "num_heads",            ops.builder.int64_attr(H) },
            { "interleaved",          ops.builder.int64_attr(0) },
            { "rotary_embedding_dim", ops.builder.int64_attr(D) }
        };
        auto item = ops.Wire("pd_op.rotary_embedding", { &views[0], &views[1], &views[2] }, { &views[3] }, {}, attrs);
        operator_impl::NativeKernelOptions options;
        options.workers = 3;
        auto dispatch   = operator_impl::CreateRotaryEmbeddingDispatch(*item, specs, x_spec, options);
        dispatch->ReDispatch(*item, specs, x_spec, options);
        EXPECT_EQ(dispatch->WorkspaceBytes(), 0u);
        std::fill(y.begin(), y.end(), -999.f);
        for (int64_t w = 0; w < 3; ++w) {
            dispatch->Run(item->GetInputs(), item->GetOutputs(), nullptr, w, 3, nullptr);
        }
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t p = 0; p < Half; ++p) {
                    const int64_t  base = (s * H + h) * D;
                    const float    c = cos_v[s * Half + p], t = sin_v[s * Half + p];
                    volatile float ac = x[base + p] * c, zs = x[base + Half + p] * t;
                    volatile float zc = x[base + Half + p] * c, as = x[base + p] * t;
                    EXPECT_EQ(float_bits(y[base + p]), float_bits(ac - zs));
                    EXPECT_EQ(float_bits(y[base + Half + p]), float_bits(zc + as));
                }
            }
        }
    }

    // 2. interleaved=1: external workspace fallback when context==nullptr, AND genuine TCM hit with workspace==nullptr.
    {
        PirItems                ops;
        const pir::AttributeMap attrs{
            { "num_heads",            ops.builder.int64_attr(H) },
            { "interleaved",          ops.builder.int64_attr(1) },
            { "rotary_embedding_dim", ops.builder.int64_attr(D) }
        };
        auto item = ops.Wire("pd_op.rotary_embedding", { &views[0], &views[1], &views[2] }, { &views[3] }, {}, attrs);
        operator_impl::NativeKernelOptions options;
        options.workers = 3;
        auto dispatch   = operator_impl::CreateRotaryEmbeddingDispatch(*item, specs, x_spec, options);
        dispatch->ReDispatch(*item, specs, x_spec, options);
        const size_t ws_bytes = dispatch->WorkspaceBytes();
        ASSERT_GT(ws_bytes, 0u);

        // 2a. Missing context + null external workspace must fail.
        EXPECT_THROW(dispatch->Run(item->GetInputs(), item->GetOutputs(), nullptr, 0, 3, nullptr), std::exception);

        // 2b. Missing context (empty TCM) falls back cleanly to external workspace and preserves 64B guards.
        auto * scratch = static_cast<uint8_t *>(spert::Alloc(ws_bytes + 128));
        ASSERT_NE(scratch, nullptr);
        std::memset(scratch, 0xa5, ws_bytes + 128);
        std::fill(y.begin(), y.end(), -999.f);
        for (int64_t w = 0; w < 3; ++w) {
            dispatch->Run(item->GetInputs(), item->GetOutputs(), scratch + 64, w, 3, nullptr);
        }
        EXPECT_TRUE(std::all_of(scratch, scratch + 64, [](uint8_t v) { return v == 0xa5; }));
        EXPECT_TRUE(std::any_of(scratch + 64, scratch + 64 + ws_bytes, [](uint8_t v) { return v != 0xa5; }));
        EXPECT_TRUE(
            std::all_of(scratch + 64 + ws_bytes, scratch + 128 + ws_bytes, [](uint8_t v) { return v == 0xa5; }));
        const std::vector<float> ref = y;
        spert::Free(scratch);

        // 2c. Genuine TCM hit: pass workspace=nullptr and verify worker shared_buffer() is actually written.
        const size_t tcm_bytes = spert::backend_info(spert::default_backend()).shared_mem_size;
        if (tcm_bytes >= ws_bytes + 64) {
            std::fill(y.begin(), y.end(), -999.f);
            std::atomic<int> tcm_touched{ 0 };
            spert::Stream    stream(spert::default_backend(), 3);
            ASSERT_TRUE(stream.valid());
            auto future = stream.launch(spert::Grid{ 3 }, [&](spert::Context * ctx) {
                const auto shared = ctx->shared_buffer();
                ASSERT_NE(shared.data, nullptr);
                ASSERT_GE(shared.size, ws_bytes + 64);
                auto * const tcm_ptr    = static_cast<uint8_t *>(shared.data);
                const size_t probe_size = std::min(shared.size, ws_bytes + 128);
                std::memset(tcm_ptr, 0xa5, probe_size);
                dispatch->Run(item->GetInputs(), item->GetOutputs(), /*workspace=*/nullptr,
                              static_cast<int64_t>(ctx->program_id(0)), 3, ctx);
                if (std::any_of(tcm_ptr, tcm_ptr + probe_size, [](uint8_t v) { return v != 0xa5; })) {
                    tcm_touched.fetch_add(1, std::memory_order_relaxed);
                }
            });
            ASSERT_TRUE(future.valid());
            ASSERT_EQ(future.sync(), spert::Status::Ok);
            EXPECT_EQ(tcm_touched.load(), 3);
            ASSERT_EQ(y.size(), ref.size());
            for (size_t i = 0; i < y.size(); ++i) {
                EXPECT_EQ(float_bits(y[i]), float_bits(ref[i])) << i;
            }
        }
    }

    // 3. interleaved=1 with non-null spert::Context whose TCM is strictly too small for 1 row:
    //    must reject TCM (throw on workspace=nullptr) and fall back to external workspace without touching TCM.
    const size_t tcm_bytes = spert::backend_info(spert::default_backend()).shared_mem_size;
    if (tcm_bytes > 0 && tcm_bytes <= 8u * 1024u * 1024u) {
        const int64_t      big_half = static_cast<int64_t>(tcm_bytes / (5 * sizeof(float))) + 64;
        const int64_t      big_d    = 2 * big_half;
        int64_t            bx_dims[]{ 1, 1, big_d }, bx_strides[]{ big_d, big_d, 1 };
        int64_t            bc_dims[]{ 1, 1, big_half }, bc_strides[]{ big_half, big_half, 1 };
        std::vector<float> bx(big_d), bcos(big_half), bsin(big_half), by(big_d, -999.f);
        for (int64_t i = 0; i < big_d; ++i) {
            bx[i] = float(int(i % 29) - 14) * 0.0625f;
        }
        for (int64_t p = 0; p < big_half; ++p) {
            bcos[p] = std::cos(float(p % 64) * 0.05f);
            bsin[p] = std::sin(float(p % 64) * 0.05f);
        }
        DLTensor bviews[]{ core::MakeTensor(bx.data(), core::dtype::kFloat32, 3, bx_dims, bx_strides),
                           core::MakeTensor(bcos.data(), core::dtype::kFloat32, 3, bc_dims, bc_strides),
                           core::MakeTensor(bsin.data(), core::dtype::kFloat32, 3, bc_dims, bc_strides),
                           core::MakeTensor(by.data(), core::dtype::kFloat32, 3, bx_dims, bx_strides) };
        const operator_impl::SpineTensorInfo bx_spec{
            core::dtype::kFloat32, { 1, 1, big_d }
        };
        const operator_impl::SpineTensorInfo bc_spec{
            core::dtype::kFloat32, { 1, 1, big_half }
        };
        const std::vector<operator_impl::SpineTensorInfo> bspecs{ bx_spec, bc_spec, bc_spec };
        PirItems                                          ops;
        const pir::AttributeMap                           attrs{
                                      { "num_heads",            ops.builder.int64_attr(1)     },
                                      { "interleaved",          ops.builder.int64_attr(1)     },
                                      { "rotary_embedding_dim", ops.builder.int64_attr(big_d) }
        };
        auto item =
            ops.Wire("pd_op.rotary_embedding", { &bviews[0], &bviews[1], &bviews[2] }, { &bviews[3] }, {}, attrs);
        operator_impl::NativeKernelOptions options;
        options.workers = 1;
        auto dispatch   = operator_impl::CreateRotaryEmbeddingDispatch(*item, bspecs, bx_spec, options);
        dispatch->ReDispatch(*item, bspecs, bx_spec, options);
        const size_t ws_bytes = dispatch->WorkspaceBytes();
        ASSERT_GT(ws_bytes, tcm_bytes);

        auto * scratch = static_cast<uint8_t *>(spert::Alloc(ws_bytes + 128));
        ASSERT_NE(scratch, nullptr);
        std::memset(scratch, 0xa5, ws_bytes + 128);

        bool          null_threw    = false;
        bool          tcm_untouched = false;
        spert::Stream stream(spert::default_backend(), 1);
        ASSERT_TRUE(stream.valid());
        auto future = stream.launch(spert::Grid{ 1 }, [&](spert::Context * ctx) {
            const auto shared = ctx->shared_buffer();
            ASSERT_LT(shared.size, ws_bytes);
            if (shared.data && shared.size > 0) {
                std::memset(shared.data, 0x5a, shared.size);
            }
            try {
                dispatch->Run(item->GetInputs(), item->GetOutputs(), /*workspace=*/nullptr, 0, 1, ctx);
            } catch (const std::exception &) {
                null_threw = true;
            }
            dispatch->Run(item->GetInputs(), item->GetOutputs(), scratch + 64, 0, 1, ctx);
            const auto * tcm_ptr = static_cast<const uint8_t *>(shared.data);
            tcm_untouched =
                !tcm_ptr || std::all_of(tcm_ptr, tcm_ptr + shared.size, [](uint8_t v) { return v == 0x5a; });
        });
        ASSERT_TRUE(future.valid());
        ASSERT_EQ(future.sync(), spert::Status::Ok);
        EXPECT_TRUE(null_threw);
        EXPECT_TRUE(tcm_untouched);
        EXPECT_TRUE(std::all_of(scratch, scratch + 64, [](uint8_t v) { return v == 0xa5; }));
        EXPECT_TRUE(std::any_of(scratch + 64, scratch + 64 + ws_bytes, [](uint8_t v) { return v != 0xa5; }));
        EXPECT_TRUE(
            std::all_of(scratch + 64 + ws_bytes, scratch + 128 + ws_bytes, [](uint8_t v) { return v == 0xa5; }));
        for (int64_t p = 0; p < big_half; ++p) {
            volatile float ac = bx[2 * p] * bcos[p], zs = bx[2 * p + 1] * bsin[p];
            volatile float zc = bx[2 * p + 1] * bcos[p], as = bx[2 * p] * bsin[p];
            ASSERT_EQ(float_bits(by[2 * p]), float_bits(ac - zs)) << p;
            ASSERT_EQ(float_bits(by[2 * p + 1]), float_bits(zc + as)) << p;
        }
        spert::Free(scratch);
    }
}

TEST(BinaryBroadcastSchedule, KeepsBroadcastColumnPairsWithinWorkers) {
    namespace detail = operator_impl::detail;
    detail::BinaryBroadcastSchedule schedule;
    for (int64_t width : { 2, 3, 5, 256, 257 }) {
        schedule.Schedule({ 5, width }, { 5, 1 }, { 5, width });
        for (int64_t workers : { 1, 3, 4, 8, 16 }) {
            ASSERT_EQ(schedule.WorkerStart(0, workers, true), 0);
            ASSERT_EQ(schedule.WorkerStart(workers, workers, true), schedule.Count());
            for (int64_t w = 0; w < workers; ++w) {
                EXPECT_EQ(schedule.WorkerStart(w, workers, false),
                          detail::PartitionStart(schedule.Count(), w, workers));
                auto       begin = schedule.WorkerStart(w, workers, true);
                const auto end   = schedule.WorkerStart(w + 1, workers, true);
                ASSERT_LE(begin, end);
                if (width >= 256) {
                    EXPECT_LT(begin, end);
                }
                while (begin < end) {
                    const auto slice = schedule.Slice(begin, end);
                    ASSERT_GE(slice.lhs_cols, 2);
                    ASSERT_EQ(slice.rhs_cols, 1);
                    begin += slice.rows * slice.cols;
                }
                EXPECT_EQ(begin, end);
            }
        }
    }
    schedule.Schedule({ 500, 2 }, { 500, 2 }, { 500, 2 });
    EXPECT_EQ(schedule.WorkerStart(1, 8, true), 125);
    schedule.Schedule({ 500, 1 }, { 500, 2 }, { 500, 2 });
    EXPECT_EQ(schedule.WorkerStart(1, 8, true), 125);
    schedule.Schedule({ 0, 2 }, { 0, 1 }, { 0, 2 });
    EXPECT_EQ(schedule.WorkerStart(1, 8, true), 0);
}

TEST(BinaryBroadcastSchedule, PreservesBroadcastBoundariesMixedWidthsAndValidation) {
    namespace detail = operator_impl::detail;
    // Mixed-width unary + pitched binary view address helpers.
    {
        std::array<_spe_fp16_, 32> input;
        std::array<float, 32>      output, expected;
        input.fill(static_cast<_spe_fp16_>(-1.f));
        output.fill(-99.0f);
        expected.fill(-99.0f);
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 7; ++col) {
                const size_t index = 1 + row * 10 + col;
                expected[index]    = 10.f * row + col;
                input[index]       = static_cast<_spe_fp16_>(expected[index]);
            }
        }
        detail::CallUnary2D(&detail::ext::scalar::spe_cast_2d<_spe_fp16_, float>,
                            detail::InputView::FromElements(input.data(), 1, 10, sizeof(_spe_fp16_)),
                            detail::OutputView::FromElements(output.data(), 1, 10, sizeof(float)), 3, 7);
        EXPECT_EQ(output, expected);
    }

    // Whole-tensor coalescing preserves scalar operand roles.
    {
        const Dims                      shape{ 3, 1, 5, 1, 17 };
        detail::BinaryBroadcastSchedule schedule;
        for (const bool lhs_scalar : { false, true }) {
            for (const bool rhs_scalar : { false, true }) {
                if (lhs_scalar && rhs_scalar) {
                    continue;
                }
                schedule.Schedule(lhs_scalar ? Dims{} : shape, rhs_scalar ? Dims{ 1, 1, 1 } : shape, shape);
                const auto slice = schedule.Slice(7, 249);
                EXPECT_EQ(slice.rows, 1);
                EXPECT_EQ(slice.cols, 242);
                EXPECT_EQ(slice.lhs_cols, lhs_scalar ? 1 : 242);
                EXPECT_EQ(slice.rhs_cols, rhs_scalar ? 1 : 242);
            }
        }
    }

    // Bounded scratch rectangles preserve exact broadcast coordinates across workers.
    struct Geometry {
        Dims lhs, rhs, output;
    };

    for (const auto & geometry : std::vector<Geometry>{
             { { 2, 1, 5, 7 },    { 1, 3, 1, 1 },    { 2, 3, 5, 7 }    },
             { { 2, 1, 5, 1, 7 }, { 1, 3, 1, 1, 7 }, { 2, 3, 5, 1, 7 } },
             { { 3, 1 },          { 1, 17 },         { 3, 17 }         },
             { {},                { 3, 17 },         { 3, 17 }         }
    }) {
        detail::BinaryBroadcastSchedule schedule;
        schedule.Schedule(geometry.lhs, geometry.rhs, geometry.output);
        for (const int64_t capacity : { int64_t(1), int64_t(13), INT64_MAX }) {
            for (int64_t worker = 0; worker < 4; ++worker) {
                int64_t    begin = detail::PartitionStart(schedule.Count(), worker, 4);
                const auto end   = detail::PartitionStart(schedule.Count(), worker + 1, 4);
                while (begin < end) {
                    const auto slice = schedule.Slice(begin, end, capacity);
                    ASSERT_GT(slice.rows, 0);
                    ASSERT_GT(slice.cols, 0);
                    ASSERT_LE(slice.rows * slice.cols, std::min(end - begin, capacity));
                    for (int64_t row = 0; row < slice.rows; ++row) {
                        for (int64_t col = 0; col < slice.cols; ++col) {
                            const auto flat = begin + row * slice.cols + col;
                            EXPECT_EQ(slice.lhs_offset + (slice.lhs_rows == 1 ? 0 : row * slice.lhs_pitch) +
                                          (slice.lhs_cols == 1 ? 0 : col),
                                      BroadcastIndex(flat, geometry.output, geometry.lhs));
                            EXPECT_EQ(slice.rhs_offset + (slice.rhs_rows == 1 ? 0 : row * slice.rhs_pitch) +
                                          (slice.rhs_cols == 1 ? 0 : col),
                                      BroadcastIndex(flat, geometry.output, geometry.rhs));
                        }
                    }
                    begin += slice.rows * slice.cols;
                }
            }
        }
    }

    // Invalid shapes throw; empty address products skip overflow.
    detail::BinaryBroadcastSchedule invalid;
    EXPECT_ANY_THROW(invalid.Schedule({ 2, 3 }, { 4 }, { 2, 3 }));
    EXPECT_ANY_THROW(invalid.Schedule({ -1 }, { 1 }, { -1 }));
    EXPECT_NO_THROW(invalid.Schedule({ INT64_MAX, INT64_MAX, 0 }, { 1 }, { INT64_MAX, INT64_MAX, 0 }));
    EXPECT_EQ(invalid.Count(), 0);
}

TEST(SoftmaxWorkspace, NonLastAxisPitchStabilityAndPlannedFallback) {
    // One NC column keeps aligned workspace across pitch changes.
    {
        constexpr int64_t       n = SPINE_CACHE_LINE / sizeof(float) - 1;
        const Dims              shape{ 2, n, 1 }, pitched{ 2 * n, 2, 1 };
        std::vector<float>      input(4 * n), output(2 * n);
        auto                    x = core::MakeTensor(input.data(), core::dtype::kFloat32, shape.size(), shape.data());
        auto                    y = core::MakeTensor(output.data(), core::dtype::kFloat32, shape.size(), shape.data());
        PirItems                ops;
        const pir::AttributeMap attrs{
            { "axis", ops.builder.int64_attr(-2) }
        };
        auto                               item = ops.Wire("pd_op.softmax", { &x }, { &y }, {}, attrs);
        operator_impl::NativeKernelOptions options;
        item->KernelDispatch(options);
        EXPECT_EQ(item->WorkspaceBytes(), SPINE_CACHE_LINE);
        x = core::MakeTensor(input.data(), core::dtype::kFloat32, shape.size(), shape.data(), pitched.data());
        item->KernelReDispatch(options);
        EXPECT_EQ(item->WorkspaceBytes(), SPINE_CACHE_LINE);
    }
    CheckSoftmaxWorkspaceFallback<float>(core::dtype::kFloat32, 1e-6f);
    CheckSoftmaxWorkspaceFallback<_spe_fp16_>(core::dtype::kFloat16, 5e-4f);
}

TEST(DefaultConvReduction, PlannedWorkspaceSurvivesMissingSharedMemoryAndEmptyRedispatch) {
    std::vector<float> input(35), weight{ .25f, -.5f, .75f, 1.f, -.25f }, output(9, -999.f), pad(5, 0.f);
    float              bias = 1.f;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = float(int(i % 11) - 5) * .25f;
    }
    std::vector<operator_impl::SpineTensorInfo> specs(9);
    specs[0] = {
        core::dtype::kFloat32, { 1, 7, 5 }
    };
    specs[1] = {
        core::dtype::kFloat32, { 1, 1, 5, 1, 1 }
    };
    specs[2] = { core::dtype::kFloat32, { 1 } };
    specs[5] = { core::dtype::kFloat32, { 5 } };
    const operator_impl::SpineTensorInfo result{
        core::dtype::kFloat32, { 1, 7, 1 }
    };
    const auto view = [](float * data, const operator_impl::SpineTensorInfo & spec) {
        return core::MakeTensor(data, spec.dtype, spec.shape.size(), spec.shape.data());
    };
    auto     x = view(input.data(), specs[0]), w = view(weight.data(), specs[1]);
    auto     b = view(&bias, specs[2]), p = view(pad.data(), specs[5]), y = view(output.data() + 1, result);
    PirItems ops;
    const pir::AttributeMap attrs{
        { "mb",                   ops.builder.int64_attr(1)                                 },
        { "nb",                   ops.builder.int64_attr(1)                                 },
        { "kb",                   ops.builder.int64_attr(1)                                 },
        { "epilogue",             ops.builder.int64_attr(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) },
        { "data_format",          ops.builder.str_attr("NWC")                               },
        { "kernel_size",          ops.Ints({ 1 })                                           },
        { "logical_weight_shape", ops.Ints({ 1, 5, 1 })                                     }
    };
    auto item = ops.Wire("pd_op.conv1d_im2col_mmt4d", { &x, &w, &b, nullptr, nullptr, &p, nullptr, nullptr, nullptr },
                         { &y }, { 1, 5 }, attrs);
    for (size_t capacity : { size_t(0), size_t(8), size_t(128), size_t(129), size_t(160) }) {
        SCOPED_TRACE(capacity);
        operator_impl::NativeKernelOptions options;
        options.workers          = 3;
        options.shared_mem_bytes = capacity;
        auto dispatch            = operator_impl::CreateConvMmt4dDispatch(*item, specs, result, options);
        dispatch->ReDispatch(*item, specs, result, options);
        constexpr size_t     guard = 64;
        std::vector<uint8_t> scratch(guard + dispatch->WorkspaceBytes() + guard, 0xa5);
        for (float current_bias : { 1.f, -2.f }) {
            bias = current_bias;
            for (int64_t worker = 0; worker < options.workers; ++worker) {
                dispatch->Run(item->GetInputs(), item->GetOutputs(), scratch.data() + guard, worker, options.workers,
                              nullptr);
            }
            EXPECT_EQ(output.front(), -999.f);
            EXPECT_EQ(output.back(), -999.f);
            for (int64_t position = 0; position < 7; ++position) {
                float expected = 0;
                for (int64_t channel = 0; channel < 5; ++channel) {
                    expected += input[position * 5 + channel] * weight[channel];
                }
                EXPECT_FLOAT_EQ(output[position + 1], expected + bias);
            }
        }
        EXPECT_TRUE(std::all_of(scratch.begin(), scratch.begin() + guard, [](auto v) { return v == 0xa5; }));
        EXPECT_TRUE(std::all_of(scratch.end() - guard, scratch.end(), [](auto v) { return v == 0xa5; }));
        auto empty     = specs;
        empty[0].shape = { 1, 0, 5 };
        dispatch->ReDispatch(*item, empty,
                             operator_impl::SpineTensorInfo{
                                 core::dtype::kFloat32, { 1, 0, 1 }
        },
                             options);
        EXPECT_EQ(dispatch->WorkspaceBytes(), 0u);
        std::vector<DLTensor *> absent(9, nullptr), no_output(1, nullptr);
        for (int64_t worker = 0; worker < options.workers; ++worker) {
            EXPECT_NO_THROW(dispatch->Run(absent, no_output, nullptr, worker, options.workers, nullptr));
        }
        auto changed        = specs;
        changed[1].shape[2] = 6;
        EXPECT_THROW(dispatch->ReDispatch(*item, changed, result, options), std::exception);
    }
}
}  // namespace
}  // namespace spacemit::test::executor_lifecycle
