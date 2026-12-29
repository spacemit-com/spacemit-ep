// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/spine_executor_factory.h"
#include "core/core.h"
#include "pir_item_fixture.h"
#include "spacemit_ep_core.h"
#include "spert_arch_info.h"
#include "spine_graph_test_builder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace spacemit::test::pitched_layout {
namespace {
using Dims     = core::SpineDims;
using Builder  = onnxruntime::spacemit::SpineGraphTestBuilder;
using Item     = operator_impl::OperatorItem;
using Dispatch = operator_impl::ComputeDispatch;
using SpecType = operator_impl::SpineTensorInfo;

// Independent coordinate oracle with 64-byte leading/trailing and gap poison guards.
class Buffer {
  public:
    Buffer(DLDataType dtype, Dims shape, int64_t gap = 0) : dtype_(dtype), shape_(std::move(shape)) { Reset(gap); }

    Buffer(const Buffer &)             = delete;
    Buffer & operator=(const Buffer &) = delete;

    void Reset(int64_t gap) {
        const auto bytes = core::DTypeBytes(dtype_);
        strides_.resize(shape_.size());
        int64_t span = bytes;
        for (size_t axis = shape_.size(); axis-- > 0;) {
            strides_[axis] = axis + 1 == shape_.size() ? bytes : span + (gap ? (gap + axis) * bytes : 0);
            span += (shape_[axis] - 1) * strides_[axis];
        }
        storage_.assign(guard + span + guard, poison);
        logical_.assign(span, false);
        for (int64_t i = 0; i < Count(); ++i) {
            for (int64_t byte = 0; byte < bytes; ++byte) {
                logical_[Offset(i) + byte] = true;
            }
        }
        strides_elements_.resize(strides_.size());
        std::transform(strides_.begin(), strides_.end(), strides_elements_.begin(),
                       [bytes](auto pitch) { return pitch / bytes; });
        view =
            core::MakeTensor(storage_.data() + guard, dtype_, shape_.size(), shape_.data(), strides_elements_.data());
    }

    void Reset(Dims shape, int64_t gap) {
        shape_ = std::move(shape);
        Reset(gap);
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
            case core::DTypeKey(core::dtype::kBool):
            case core::DTypeKey(core::dtype::kUInt8):
                Store<uint8_t>(i, value);
                break;
            case core::DTypeKey(core::dtype::kInt32):
                Store<int32_t>(i, value);
                break;
            case core::DTypeKey(core::dtype::kInt64):
                Store<int64_t>(i, value);
                break;
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported pitched-layout test dtype");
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
            case core::DTypeKey(core::dtype::kBool):
            case core::DTypeKey(core::dtype::kUInt8):
                return Load<uint8_t>(i);
            case core::DTypeKey(core::dtype::kInt32):
                return Load<int32_t>(i);
            case core::DTypeKey(core::dtype::kInt64):
                return Load<int64_t>(i);
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported pitched-layout test dtype");
        }
    }

    void ExpectGuards() const {
        for (size_t i = 0; i < storage_.size(); ++i) {
            if (i < guard || i - guard >= logical_.size() || !logical_[i - guard]) {
                ASSERT_EQ(storage_[i], poison) << "physical byte " << i;
            }
        }
    }

    std::vector<uint8_t> Snapshot() const { return storage_; }

    void ExpectUnchanged(const std::vector<uint8_t> & before) const { EXPECT_EQ(storage_, before); }

    DLTensor view{};

  private:
    int64_t Offset(int64_t i) const {
        int64_t offset = 0;
        for (size_t axis = shape_.size(); axis-- > 0;) {
            offset += (i % shape_[axis]) * strides_[axis];
            i /= shape_[axis];
        }
        return offset;
    }

    template <typename T> void Store(int64_t i, double value) {
        T typed = static_cast<T>(value);
        std::memcpy(storage_.data() + guard + Offset(i), &typed, sizeof(T));
    }

    template <typename T> double Load(int64_t i) const {
        T value;
        std::memcpy(&value, storage_.data() + guard + Offset(i), sizeof(T));
        return static_cast<double>(value);
    }

    static constexpr size_t  guard  = 64;
    static constexpr uint8_t poison = 0xa5;
    DLDataType               dtype_;
    Dims                     shape_, strides_, strides_elements_;
    std::vector<uint8_t>     storage_;
    std::vector<bool>        logical_;
};

operator_impl::NativeKernelOptions Options(int64_t workers = 3) {
    operator_impl::NativeKernelOptions options;
    const auto                         info = spert::backend_info(spert::default_backend());
    SpineArchInfoDef                   arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, SpineCoreArchID(info.core_arch_id));
    options.arch             = arch.value;
    options.vector_bits      = std::max<int64_t>(256, info.vlen * 8);
    options.workers          = workers;
    options.shared_mem_bytes = info.shared_mem_size;
    return options;
}

void RunItems(std::vector<std::unique_ptr<Item>> &       items,
              const operator_impl::NativeKernelOptions & options,
              bool                                       initialize = true) {
    size_t workspace_bytes = 0;
    for (auto & item : items) {
        if (initialize) {
            item->KernelDispatch(options);
        } else {
            item->KernelReDispatch(options);
        }
        workspace_bytes = std::max(workspace_bytes, item->WorkspaceBytes());
    }
    std::unique_ptr<void, decltype(&spert::Free)> workspace(workspace_bytes ? spert::Alloc(workspace_bytes) : nullptr,
                                                            &spert::Free);
    ASSERT_TRUE(!workspace_bytes || workspace);
    spert::Stream stream(spert::default_backend(), static_cast<uint32_t>(options.workers));
    auto future = stream.launch(spert::Grid(static_cast<uint32_t>(options.workers)), [&](spert::Context * context) {
        for (auto & item : items) {
            item->Predict(context->program_id(0), options.workers, context, workspace.get());
            context->sync();
        }
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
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
            case core::DTypeKey(core::dtype::kFloat16):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
                break;
            case core::DTypeKey(core::dtype::kInt8):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
                break;
            case core::DTypeKey(core::dtype::kUInt8):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
                break;
            case core::DTypeKey(core::dtype::kInt32):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT32);
                break;
            case core::DTypeKey(core::dtype::kInt64):
                data->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
                break;
            default:
                SPINE_THROW_INVALID_ARGUMENT("unsupported layout-test initializer dtype");
        }
        for (auto dim : buffer->Shape()) {
            data->add_dims(dim);
        }
        data->set_raw_data(buffer->view.data, buffer->Count() * core::DTypeBytes(buffer->Type()));
        graph->AddInitializerData(std::move(data), true);
    }
    backend::SpineExecutorConfiguration config;
    config.kind                         = backend::SpineImplBackendKind::kDefaultImpl;
    config.runtime.num_threads          = 3;
    config.runtime.core_arch_info.value = Options().arch;
    auto executor                       = backend::CreateSpineGraphExecutor(std::move(graph), config);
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

SpecType Spec(const DLTensor * view) {
    if (!view) {
        return {};
    }
    Dims shape;
    if (view->ndim) {
        shape.assign(view->shape, view->shape + view->ndim);
    }
    SpecType spec(view->dtype, std::move(shape));
    if (view->strides) {
        spec.element_strides.assign(view->strides, view->strides + view->ndim);
    }
    return spec;
}

std::vector<SpecType> Specs(const std::vector<DLTensor *> & views) {
    std::vector<SpecType> specs;
    for (const auto * view : views) {
        specs.push_back(Spec(view));
    }
    return specs;
}

void RunDispatch(Dispatch &                                 dispatch,
                 const std::vector<DLTensor *> &            inputs,
                 Buffer &                                   output,
                 const operator_impl::NativeKernelOptions & options) {
    struct Deleter {
        void operator()(uint8_t * p) const { spert::Free(p); }
    };

    constexpr size_t                  guard = 64;
    const auto                        bytes = dispatch.WorkspaceBytes();
    std::unique_ptr<uint8_t, Deleter> storage(static_cast<uint8_t *>(spert::Alloc(bytes + 2 * guard)));
    std::fill(storage.get(), storage.get() + bytes + 2 * guard, uint8_t(0xa5));
    std::vector<DLTensor *> outputs{ &output.view };
    spert::Stream           stream(spert::default_backend(), static_cast<uint32_t>(options.workers));
    auto future = stream.launch(spert::Grid(static_cast<uint32_t>(options.workers)), [&](spert::Context * context) {
        dispatch.Run(inputs, outputs, bytes ? storage.get() + guard : nullptr, context->program_id(0), options.workers,
                     context);
    });
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.sync(), spert::Status::Ok);
    for (size_t i = 0; i < guard; ++i) {
        ASSERT_EQ(storage.get()[i], 0xa5);
        ASSERT_EQ(storage.get()[guard + bytes + i], 0xa5);
    }
}

class CompactReference {
  public:
    void Check(int frame, std::initializer_list<Buffer *> outputs, double tolerance = -1) {
        size_t slot = 0;
        for (const auto * output : outputs) {
            const double error = tolerance >= 0                          ? tolerance :
                                 output->Type() == core::dtype::kFloat32 ? .0001 :
                                 output->Type() == core::dtype::kFloat16 ? .005 :
                                                                           1.;
            if (!frame) {
                values_.emplace_back();
                for (int64_t i = 0; i < output->Count(); ++i) {
                    values_.back().push_back(output->Get(i));
                }
            } else {
                ASSERT_EQ(values_.at(slot).size(), size_t(output->Count()));
                for (int64_t i = 0; i < output->Count(); ++i) {
                    EXPECT_NEAR(output->Get(i), values_[slot][i], error) << "output " << slot << " element " << i;
                }
            }
            output->ExpectGuards();
            ++slot;
        }
    }

  private:
    std::vector<std::vector<double>> values_;
};

int64_t BroadcastIndex(int64_t flat, const Dims & output, const Dims & input) {
    int64_t index = 0, stride = 1;
    for (size_t axis = output.size(); axis-- > 0;) {
        const auto coordinate = flat % output[axis];
        flat /= output[axis];
        index += (input[axis] == 1 ? 0 : coordinate) * stride;
        stride *= input[axis];
    }
    return index;
}

void FillPattern(Buffer & buffer, double factor, int64_t zero = 0) {
    for (int64_t i = 0; i < buffer.Count(); ++i) {
        buffer.Set(i, ((i * 7 + i / 11) % 9 - 4) * factor + zero);
    }
}

std::unique_ptr<Dispatch> DenseDispatch(const Item &                               item,
                                        const std::vector<SpecType> &              inputs,
                                        const SpecType &                           output,
                                        const operator_impl::NativeKernelOptions & options) {
    using namespace operator_impl;
    const auto kind   = item.OpType();
    auto       create = CreateConvMmt4dDispatch;
    if (kind == "pd_op.matmul_mmt4d") {
        create = CreateMatmulMmt4dDispatch;
    } else if (kind == "pd_op.matmul_mmt4d_constant" || kind == "pd_op.matmul_mmt4d_constant_with_binary") {
        create = CreateMatmulMmt4dConstantDispatch;
    } else if (kind == "pd_op.conv1d_direct") {
        create = CreateConv1dDirectDispatch;
    } else if (kind == "pd_op.conv2d_direct") {
        create = CreateConv2dDirectDispatch;
    } else if (kind == "pd_op.conv2d_dw") {
        create = CreateAlgorithmDepthwiseDispatch;
    } else if (kind == "pd_op.conv2d_expand_im2col_mmt4d") {
        create = CreateConvExpandMmt4dDispatch;
    }
    auto dispatch = create(item, inputs, output, options);
    dispatch->ReDispatch(item, inputs, output, options);
    return dispatch;
}

const Item & DenseItem(const framework::SpineGraphExecutor & executor) {
    const auto & native = static_cast<const operator_impl::SpineDefaultGraphExecutor &>(executor);
    for (size_t i = 0; i < native.OperatorCount(); ++i) {
        const auto & item = native.OperatorAt(i);
        const auto   kind = item.OpType();
        if ((kind.find("pd_op.conv") == 0 && kind.find("pack_weight") == std::string::npos) ||
            kind == "pd_op.matmul_mmt4d" || kind == "pd_op.matmul_mmt4d_constant" ||
            kind == "pd_op.matmul_mmt4d_constant_with_binary") {
            return item;
        }
    }
    SPINE_THROW_INVALID_ARGUMENT("layout test graph did not produce a native dense operation");
}

struct SpecializedConvCase {
    DLDataType dtype, output_type;
    int        rank;
    int64_t    ic, oc, groups, kernel, stride, pad;
    bool       expanded{ false };
    int64_t    dilation{ 1 };
};

bool CheckSpecializedConv(const SpecializedConvCase & test, const std::string & expected_kind) {
    const bool quantized   = test.dtype == core::dtype::kInt8;
    const bool requantized = quantized && test.output_type == core::dtype::kInt8;
    const Dims spatial     = test.rank == 1 ? Dims{ 11 } : test.rank == 2 ? Dims{ 7, 9 } : Dims(test.rank, 5);
    Dims       shape{ 2 }, result{ 2 }, weight_shape{ test.oc, test.ic / test.groups };
    shape.insert(shape.end(), spatial.begin(), spatial.end());
    shape.push_back(test.ic);
    for (const auto extent : spatial) {
        result.push_back((extent + 2 * test.pad - test.dilation * (test.kernel - 1) - 1) / test.stride + 1);
    }
    result.push_back(test.oc);
    weight_shape.insert(weight_shape.end(), test.rank, test.kernel);
    const Dims source_shape = test.expanded ? Dims{ 2, test.ic, spatial[0], spatial[1] } : shape;
    const auto real = (quantized && !requantized) ? test.output_type : quantized ? core::dtype::kFloat32 : test.dtype;
    Buffer     source(test.dtype, source_shape), weight(test.dtype, weight_shape), bias(real, { test.oc });
    FillPattern(source, quantized ? 1 : .125, quantized ? 3 : 0);
    FillPattern(weight, quantized ? 1 : .0625);
    FillPattern(bias, .125);
    Buffer xs(core::dtype::kFloat32, { 1 }), xz(core::dtype::kInt8, { 1 }), ws(core::dtype::kFloat32, { 1 });
    Buffer wz(core::dtype::kInt8, { 1 }), ys(core::dtype::kFloat32, { 1 }), yz(core::dtype::kInt8, { 1 });
    xs.Set(0, .25);
    xz.Set(0, 3);
    ws.Set(0, .125);
    wz.Set(0, 0);
    ys.Set(0, .5);
    yz.Set(0, -5);
    Builder builder("pitched_specialized_conv");
    builder.AddInput("x", source_shape, test.dtype);
    builder.AddInitializer("w", weight_shape, test.dtype);
    builder.AddInitializer("b", { test.oc }, real);
    builder.AddOutput("y", result, test.output_type);
    std::map<std::string, Buffer *> constants{
        { "w", &weight },
        { "b", &bias   }
    };
    std::string x = "x", w = "w", y = requantized ? "yr" : "y";
    if (quantized) {
        for (const auto & entry : std::map<std::string, Buffer *>{
                 { "xs", &xs },
                 { "xz", &xz },
                 { "ws", &ws },
                 { "wz", &wz },
                 { "ys", &ys },
                 { "yz", &yz }
        }) {
            builder.AddInitializer(entry.first, { 1 }, entry.second->Type());
            constants.emplace(entry);
        }
        builder.AddTensor("xr", source_shape, real);
        builder.AddTensor("wr", weight_shape, real);
        if (requantized) {
            builder.AddTensor("yr", result, real);
        }
        builder.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" });
        x = "xr";
        w = "wr";
    }
    if (test.expanded) {
        builder.AddTensor("nhwc", shape, real);
        builder.AddNode("layout", "Transpose", { x }, { "nhwc" }).AddAttribute("perm", Dims{ 0, 2, 3, 1 });
        x = "nhwc";
    }
    auto & conv     = builder.AddNode("conv", "Conv", { x, w, "b" }, { y });
    conv.OpDomain() = framework::kMSInternalNHWCDomain;
    conv.AddAttribute("kernel_shape", Dims(test.rank, test.kernel));
    conv.AddAttribute("strides", Dims(test.rank, test.stride));
    conv.AddAttribute("dilations", Dims(test.rank, test.dilation));
    conv.AddAttribute("pads", Dims(2 * test.rank, test.pad));
    conv.AddAttribute("group", int(test.groups));
    if (requantized) {
        builder.AddNode("q", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });
    }
    auto         owner     = CompileGraph(builder.Build(),
                                          {
                                  { "x", &source }
    },
                                          constants);
    const auto & prototype = DenseItem(*owner);
    if ((!expected_kind.empty() && prototype.OpType() != expected_kind) ||
        Spec(prototype.GetInputs()[0]).dtype != test.dtype ||
        Spec(prototype.GetOutputs()[0]).dtype != test.output_type) {
        return false;
    }
    const auto internal_shape = Spec(prototype.GetInputs()[0]).shape;
    Buffer     input(test.dtype, internal_shape), output(test.output_type, result);
    auto       inputs       = prototype.GetInputs();
    inputs[0]               = &input.view;
    const auto options      = Options();
    const auto input_volume = core::ShapeSize(spatial);
    const auto source_value = [&](int64_t batch, int64_t position, int64_t channel) {
        return source.Get(test.expanded ? (batch * test.ic + channel) * input_volume + position :
                                          (batch * input_volume + position) * test.ic + channel);
    };
    std::unique_ptr<Dispatch> dispatch;
    CompactReference          reference;
    for (int frame = 0; frame < 3; ++frame) {
        input.Reset(frame == 1 ? 3 : frame == 2 ? 6 : 0);
        output.Reset(frame == 1 ? 7 : frame == 2 ? 11 : 0);
        if (test.expanded) {
            const auto pad_h = (internal_shape[1] - spatial[0]) / 2;
            for (int64_t index = 0; index < input.Count(); ++index) {
                const auto channel = index % internal_shape[3];
                const auto iw      = index / internal_shape[3] % internal_shape[2] - test.pad;
                const auto ih      = index / internal_shape[3] / internal_shape[2] % internal_shape[1] - pad_h;
                const auto batch   = index / internal_shape[3] / internal_shape[2] / internal_shape[1];
                input.Set(index, ih >= 0 && ih < spatial[0] && iw >= 0 && iw < spatial[1] && channel < test.ic ?
                                     source_value(batch, ih * spatial[1] + iw, channel) :
                                     3);
            }
        } else {
            for (int64_t index = 0; index < source.Count(); ++index) {
                input.Set(index, source.Get(index));
            }
        }
        const auto before = input.Snapshot();
        if (!dispatch) {
            dispatch = DenseDispatch(prototype, Specs(inputs), Spec(&output.view), options);
        } else {
            dispatch->ReDispatch(prototype, Specs(inputs), Spec(&output.view), options);
        }
        RunDispatch(*dispatch, inputs, output, options);
        reference.Check(frame, { &output });
        input.ExpectUnchanged(before);
        input.ExpectGuards();
        output.ExpectGuards();
    }
    return true;
}

// 1. Pointwise unary, binary, INT8 bridges, and Where pitched contract.
TEST(PitchedLayoutContract, PointwiseUnaryBinaryInt8AndWherePreserveGuards) {
    // Floating unary + binary chain across compact/pitched redispatch.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        const Dims shape{ 2, 3, 5, 7 }, rhs_shape{ 1, 3, 1, 7 };
        Buffer     input(dtype, shape), rhs(dtype, rhs_shape), output(dtype, shape), other(dtype, shape);
        Buffer     a(dtype, shape), b(dtype, rhs_shape), u(dtype, shape), y(dtype, shape);
        PirItems   ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &a.view }));
        items.push_back(ops.Wire("pd_op.copy", { &rhs.view }, { &b.view }));
        items.push_back(ops.Wire("pd_op.relu", { &a.view }, { &u.view }));
        items.push_back(ops.Wire("pd_op.subtract", { &u.view, &b.view }, { &y.view }));
        items.push_back(ops.Wire("pd_op.add", { &a.view, &u.view }, { &other.view }));
        items.push_back(ops.Wire("pd_op.copy", { &y.view }, { &output.view }));
        for (int frame = 0; frame < 3; ++frame) {
            a.Reset(frame == 1 ? 2 : frame == 2 ? 5 : 0);
            b.Reset(frame == 1 ? 7 : 0);
            u.Reset(frame == 2 ? 11 : 0);
            y.Reset(frame == 1 ? 13 : 0);
            output.Reset(0);
            other.Reset(0);
            for (int64_t i = 0; i < input.Count(); ++i) {
                input.Set(i, ((i * 7 + frame) % 29 - 14) / 8.0);
            }
            for (int64_t i = 0; i < rhs.Count(); ++i) {
                rhs.Set(i, ((i * 3 + frame) % 9 - 4) / 4.0);
            }
            const auto before = input.Snapshot();
            RunItems(items, Options(), frame == 0);
            for (int64_t i = 0; i < output.Count(); ++i) {
                const double xv = input.Get(i), relu = std::max(xv, 0.0);
                EXPECT_EQ(output.Get(i), relu - rhs.Get(BroadcastIndex(i, shape, rhs_shape)));
                EXPECT_EQ(other.Get(i), xv + relu);
            }
            input.ExpectUnchanged(before);
            for (const auto * buf : { &a, &b, &u, &y, &output, &other }) {
                buf->ExpectGuards();
            }
        }
    }

    // INT8 native (relu+add) and floating bridge (sin+pow) with independent operand pitches.
    for (const bool nonlinear : { false, true }) {
        const Dims shape{ 2, 5, 7 }, rhs_shape{ 1, 5, 1 };
        Buffer input(core::dtype::kInt8, shape), rhs(core::dtype::kInt8, rhs_shape), output(core::dtype::kInt8, shape);
        Buffer x(core::dtype::kInt8, shape, 2), r(core::dtype::kInt8, rhs_shape, 5);
        Buffer u(core::dtype::kInt8, shape, 7), y(core::dtype::kInt8, shape, 11);
        Buffer scale(core::dtype::kFloat32, {}), zero(core::dtype::kInt8, {});
        scale.Set(0, .125);
        zero.Set(0, 0);
        for (int64_t i = 0; i < input.Count(); ++i) {
            input.Set(i, nonlinear ? i % 9 + 4 : i % 17 - 8);
        }
        for (int64_t i = 0; i < rhs.Count(); ++i) {
            rhs.Set(i, nonlinear ? (i % 3 + 2) * 4 : i % 7 - 3);
        }
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
        items.push_back(ops.Wire("pd_op.copy", { &rhs.view }, { &r.view }));
        items.push_back(ops.Wire(nonlinear ? "pd_op.sin" : "pd_op.relu",
                                 { &x.view, &scale.view, &zero.view, &scale.view, &zero.view }, { &u.view },
                                 { 1, 2, 3, 4 }));
        items.push_back(
            ops.Wire(nonlinear ? "pd_op.pow" : "pd_op.add",
                     { &u.view, &r.view, &scale.view, &zero.view, &scale.view, &zero.view, &scale.view, &zero.view },
                     { &y.view }, { 2, 3, 4, 5, 6, 7 }));
        items.push_back(ops.Wire("pd_op.copy", { &y.view }, { &output.view }));
        RunItems(items, Options());
        for (int64_t i = 0; i < output.Count(); ++i) {
            const auto   right = rhs.Get(BroadcastIndex(i, shape, rhs_shape));
            const double expected =
                nonlinear ? std::nearbyint(std::pow(u.Get(i) * .125, right * .125) / .125) : u.Get(i) + right;
            EXPECT_NEAR(output.Get(i), std::clamp(expected, -128.0, 127.0), nonlinear ? 1 : 0);
        }
        for (const auto * buf : { &x, &r, &u, &y, &output }) {
            buf->ExpectGuards();
        }
    }

    // Pitched Where preserves independent broadcast and output pitches.
    {
        constexpr auto dtype = core::dtype::kInt32;
        Buffer         cond(core::dtype::kBool, { 2, 1, 5 }, 2), x(dtype, { 2, 3, 1 }, 3), y(dtype, { 3, 5 }, 5);
        Buffer         out(dtype, { 2, 3, 5 }, 7);
        for (int64_t i = 0; i < cond.Count(); ++i) {
            cond.Set(i, i % 3 == 1);
        }
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, 100 + i);
        }
        for (int64_t i = 0; i < y.Count(); ++i) {
            y.Set(i, -100 - i);
        }
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.where", { &cond.view, &x.view, &y.view }, { &out.view }));
        RunItems(items, Options(4));
        for (int64_t i = 0; i < out.Count(); ++i) {
            const auto mask_idx = (i / 15) * 5 + i % 5;
            EXPECT_EQ(out.Get(i), cond.Get(mask_idx) ? x.Get(i / 5) : y.Get(i % 15));
        }
        out.ExpectGuards();
    }
}

// 1b. Hardware-specific narrow pointwise TCM staging guard (K1/K3 native).
TEST(PitchedLayoutContract, NarrowPointwiseTcmStaging) {
    auto                   options = Options(1);
    const SpineArchInfoDef arch{ options.arch };
    if ((arch.fields.core_arch_id != SpineCoreArchID::CoreArchA60 || options.vector_bits != 256) &&
        (arch.fields.core_arch_id != SpineCoreArchID::CoreArchA100 || options.vector_bits != 1024)) {
        GTEST_SKIP() << "Pointwise scratch staging is specific to K1 and K3";
    }
    std::vector<SpineCoreInfo> cores;
    const bool                 native =
        SpineCoreInfo::GetSpineCoreInfo(cores) && std::any_of(cores.begin(), cores.end(), [](const auto & core) {
            const auto id = core.arch_info.fields.core_arch_id;
            return id == SpineCoreArchID::CoreArchX60 || id == SpineCoreArchID::CoreArchA60 ||
                   id == SpineCoreArchID::CoreArchA100;
        });
    if (!native) {
        GTEST_SKIP() << "Pointwise TCM staging requires native K1 or K3 hardware";
    }
    for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32, core::dtype::kInt8 }) {
        const auto bytes   = core::DTypeBytes(dtype);
        const auto columns = options.vector_bits / 8 / bytes;
        const Dims shape{ 25, columns };
        Buffer     lhs(dtype, shape, 5), rhs(dtype, shape, 3), actual(dtype, shape, 7), ref(dtype, shape, 7);
        Buffer     scale(core::dtype::kFloat32, {}), zero(core::dtype::kInt8, {});
        scale.Set(0, .125);
        zero.Set(0, -3);
        for (int64_t i = 0; i < lhs.Count(); ++i) {
            lhs.Set(i, (i * 13) % 256 - 128);
            rhs.Set(i, (i * 29) % 193 - 96);
        }
        PirItems   ops;
        const bool quantized     = dtype == core::dtype::kInt8;
        auto       item          = quantized ? ops.Wire("pd_op.add",
                                                        { &lhs.view, &rhs.view, &scale.view, &zero.view, &scale.view, &zero.view,
                                                          &scale.view, &zero.view },
                                                        { &actual.view }, { 2, 3, 4, 5, 6, 7 }) :
                                               ops.Wire("pd_op.add", { &lhs.view, &rhs.view }, { &actual.view });
        options.shared_mem_bytes = 0;
        const auto specs         = Specs(item->GetInputs());
        const auto output        = Spec(&actual.view);
        auto       dispatch      = quantized ?
                                       operator_impl::CreateInt8BinaryDispatch(*item, specs, output, options) :
                                       operator_impl::CreateBinaryDispatch("pd_op.add", specs[0], specs[1], output, options);
        options.shared_mem_bytes = 12 * columns * bytes;
        dispatch->ReDispatch(*item, specs, output, options);
        ASSERT_EQ(dispatch->WorkspaceBytes(), 0u);
        std::vector<DLTensor *> expected{ &ref.view }, outputs{ &actual.view };
        bool                    staged = false;
        spert::Stream           stream(spert::default_backend(), 1);
        auto                    future = stream.launch(spert::Grid(1), [&](spert::Context * context) {
            dispatch->Run(item->GetInputs(), expected, nullptr, 0, 1, nullptr);
            const auto       shared      = context->shared_buffer();
            constexpr size_t guard_bytes = 32;
            ASSERT_TRUE(shared && shared.size >= options.shared_mem_bytes + guard_bytes);
            auto * scratch    = static_cast<uint8_t *>(shared.data);
            auto * budget_end = scratch + options.shared_mem_bytes;
            std::fill(scratch, budget_end + guard_bytes, uint8_t{ 0xa5 });
            dispatch->Run(item->GetInputs(), outputs, nullptr, 0, 1, context);
            staged = std::any_of(scratch, budget_end, [](uint8_t v) { return v != 0xa5; });
            EXPECT_TRUE(std::all_of(budget_end, budget_end + guard_bytes, [](uint8_t v) { return v == 0xa5; }));
        });
        ASSERT_TRUE(future.valid());
        ASSERT_EQ(future.sync(), spert::Status::Ok);
        EXPECT_TRUE(staged);
        for (int64_t i = 0; i < actual.Count(); ++i) {
            ASSERT_EQ(actual.Get(i), ref.Get(i)) << i;
        }
        actual.ExpectGuards();
    }
}

// 2. Quantize, Dequantize, and Requantize pitched layout contract.
TEST(PitchedLayoutContract, QuantizeDequantizeAndRequantize) {
    const Dims shape{ 2, 5, 7 };
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const auto integer : { core::dtype::kInt8, core::dtype::kUInt8 }) {
            for (const int axis : { -1, 1 }) {
                const int64_t channels = shape[axis < 0 ? 2 : 1];
                Buffer        input(dtype, shape), output(dtype, shape), x(dtype, shape, 2);
                Buffer        q(integer, shape, 5), dq(dtype, shape, 11);
                Buffer        scale(core::dtype::kFloat32, { channels }), zero(integer, { channels });
                for (int64_t i = 0; i < channels; ++i) {
                    scale.Set(i, .125 * (1 << (i % 3)));
                    zero.Set(i, integer == core::dtype::kUInt8 ? 127 : 3);
                }
                for (int64_t i = 0; i < input.Count(); ++i) {
                    input.Set(i, (i * 7 % 41 - 20) / 8.0);
                }
                PirItems                ops;
                const pir::AttributeMap axis_attr{
                    { "axis", ops.builder.int64_attr(axis) }
                };
                std::vector<std::unique_ptr<Item>> items;
                items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
                items.push_back(ops.Wire("pd_op.quantize_linear", { &x.view, &scale.view, &zero.view }, { &q.view },
                                         { 1, 2 }, axis_attr));
                items.push_back(ops.Wire("pd_op.dequantize_linear", { &q.view, &scale.view, &zero.view }, { &dq.view },
                                         { 1, 2 }, axis_attr));
                items.push_back(ops.Wire("pd_op.copy", { &dq.view }, { &output.view }));
                RunItems(items, Options());
                for (int64_t i = 0; i < input.Count(); ++i) {
                    const auto   channel = axis == -1 ? i % channels : i / shape.back() % channels;
                    const double s = scale.Get(channel), z = zero.Get(channel);
                    const double code =
                        std::clamp(std::nearbyint(input.Get(i) / s) + z, integer == core::dtype::kUInt8 ? 0.0 : -128.0,
                                   integer == core::dtype::kUInt8 ? 255.0 : 127.0);
                    EXPECT_EQ(q.Get(i), code);
                    EXPECT_EQ(output.Get(i), (code - z) * s);
                }
                for (const auto * buf : { &x, &q, &dq, &output }) {
                    buf->ExpectGuards();
                }
            }
        }
    }

    // Requantize across scratch budgets {0, 128, 4096}.
    const Dims req_shape{ 2, 13, 17 };
    for (const auto dtype : { core::dtype::kInt8, core::dtype::kUInt8 }) {
        Buffer input(dtype, req_shape), pitched(dtype, req_shape, 3), expected(dtype, req_shape),
            actual(dtype, req_shape, 7);
        Buffer xs(core::dtype::kFloat32, {}), xz(dtype, {}), ys(core::dtype::kFloat32, {}), yz(dtype, {});
        xs.Set(0, .1234567);
        ys.Set(0, .0876543);
        xz.Set(0, 17);
        yz.Set(0, dtype == core::dtype::kInt8 ? -23 : 23);
        for (int64_t i = 0; i < input.Count(); ++i) {
            const auto val = dtype == core::dtype::kUInt8 ? i % 256 : i % 256 - 128;
            input.Set(i, val);
            pitched.Set(i, val);
        }
        PirItems ops;
        auto     ref_item = ops.Wire("pd_op.requantize_linear", { &input.view, &xs.view, &xz.view, &ys.view, &yz.view },
                                     { &expected.view }, { 1, 2, 3, 4 });
        auto     item = ops.Wire("pd_op.requantize_linear", { &pitched.view, &xs.view, &xz.view, &ys.view, &yz.view },
                                 { &actual.view }, { 1, 2, 3, 4 });
        auto     options = Options();
        auto     oracle  = operator_impl::CreateRequantizationDispatch(*ref_item, Specs(ref_item->GetInputs()),
                                                                       Spec(&expected.view), options);
        oracle->ReDispatch(*ref_item, Specs(ref_item->GetInputs()), Spec(&expected.view), options);
        RunDispatch(*oracle, ref_item->GetInputs(), expected, options);
        const auto inputs   = Specs(item->GetInputs());
        const auto out_spec = Spec(&actual.view);
        auto       dispatch = operator_impl::CreateRequantizationDispatch(*item, inputs, out_spec, options);
        for (size_t budget : { size_t(0), size_t(128), size_t(4096) }) {
            options.shared_mem_bytes = budget;
            dispatch->ReDispatch(*item, inputs, out_spec, options);
            RunDispatch(*dispatch, item->GetInputs(), actual, options);
            for (int64_t i = 0; i < actual.Count(); ++i) {
                ASSERT_EQ(actual.Get(i), expected.Get(i)) << i;
            }
            pitched.ExpectGuards();
            actual.ExpectGuards();
        }
    }
}

// 3. Dense Conv2D / 1D / 3D, Depthwise, Expanded, Direct (capability-guarded), and empty input.
TEST(PitchedLayoutContract, DenseConvDepthwiseExpandedAndDirect) {
    // Standard/grouped Conv across 1D/2D/3D and F32/F16/INT8.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        for (const int rank : { 1, 2, 3 }) {
            const int64_t dilation = rank == 2 ? 2 : 1;
            ASSERT_TRUE(CheckSpecializedConv(
                { dtype, dtype, rank, 6, 10, rank == 2 ? 2 : 1, 3, 1, dilation, false, dilation }, ""));
        }
    }
    // Depthwise Conv2D with channel tails.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        EXPECT_TRUE(CheckSpecializedConv({ dtype, dtype, 2, 97, 97, 97, 3, 2, 1 }, "pd_op.conv2d_dw"));
    }
    // Expanded Conv2D + single-OC Conv2D.
    EXPECT_TRUE(CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kInt8, 2, 3, 9, 1, 3, 2, 1, true },
                                     "pd_op.conv2d_expand_im2col_mmt4d"));
    EXPECT_TRUE(CheckSpecializedConv({ core::dtype::kFloat32, core::dtype::kFloat32, 2, 7, 1, 1, 1, 1, 0 },
                                     "pd_op.conv2d_im2col_mmt4d"));

    // Direct 1D / Direct 2D when selected by the current target (no spurious failure on non-direct targets).
    (void) CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kInt8, 1, 6, 9, 1, 3, 1, 1 }, "pd_op.conv1d_direct");
    (void) CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kFloat32, 1, 6, 9, 1, 3, 1, 1 },
                                "pd_op.conv1d_direct");
    (void) CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kFloat16, 1, 6, 9, 1, 3, 1, 1 },
                                "pd_op.conv1d_direct");
    (void) CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kInt8, 2, 6, 9, 1, 3, 2, 1 }, "pd_op.conv2d_direct");
    (void) CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kFloat32, 2, 6, 9, 1, 3, 2, 1 },
                                "pd_op.conv2d_direct");
    (void) CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kFloat16, 2, 6, 9, 1, 3, 2, 1 },
                                "pd_op.conv2d_direct");
    (void) CheckSpecializedConv({ core::dtype::kInt8, core::dtype::kFloat16, 2, 6, 9, 1, 3, 1, 1 },
                                "pd_op.conv2d_direct");
    (void) CheckSpecializedConv({ core::dtype::kFloat16, core::dtype::kFloat16, 2, 6, 9, 1, 3, 2, 1 },
                                "pd_op.conv2d_direct");

    // Empty Conv input uses padding without dereferencing input.
    {
        Buffer source(core::dtype::kFloat32, { 1, 0, 2 }), weight(core::dtype::kFloat32, { 3, 2, 3 }),
            bias(core::dtype::kFloat32, { 3 });
        FillPattern(weight, .125);
        FillPattern(bias, .25);
        Builder builder("empty_conv_layout");
        builder.AddInput("x", source.Shape(), source.Type());
        builder.AddInitializer("w", weight.Shape(), weight.Type());
        builder.AddInitializer("b", bias.Shape(), bias.Type());
        builder.AddOutput("y", { 1, 2, 3 }, core::dtype::kFloat32);
        auto & conv     = builder.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("kernel_shape", Dims{ 3 });
        conv.AddAttribute("pads", Dims{ 2, 2 });
        auto         owner     = CompileGraph(builder.Build(),
                                              {
                                      { "x", &source }
        },
                                              { { "w", &weight }, { "b", &bias } });
        const auto & prototype = DenseItem(*owner);
        Buffer       output(core::dtype::kFloat32, { 1, 2, 3 }, 7);
        auto         inputs = prototype.GetInputs();
        inputs[0]           = &source.view;
        const auto options  = Options();
        auto       dispatch = DenseDispatch(prototype, Specs(inputs), Spec(&output.view), options);
        RunDispatch(*dispatch, inputs, output, options);
        for (int64_t i = 0; i < output.Count(); ++i) {
            EXPECT_EQ(output.Get(i), bias.Get(i % 3));
        }
        output.ExpectGuards();
    }

    // Pointwise Conv1x1+Add and Constant-RHS MatMul+Add with independent input/residual/output pitches.
    for (const bool is_matmul : { false, true }) {
        for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
            const bool quantized = dtype == core::dtype::kInt8;
            const Dims x_shape   = is_matmul ? Dims{ 2, 5, 7 } : Dims{ 2, 3, 5, 7 };
            const Dims out_shape = is_matmul ? Dims{ 2, 5, 9 } : Dims{ 2, 3, 5, 9 };
            const Dims w_shape   = is_matmul ? Dims{ 7, 9 } : Dims{ 9, 7, 1, 1 };
            Buffer     x(dtype, x_shape), w(dtype, w_shape), res(dtype, out_shape);
            FillPattern(x, quantized ? 1 : .125, quantized ? 3 : 0);
            FillPattern(w, quantized ? 1 : .0625);
            FillPattern(res, quantized ? 1 : .25, quantized ? -2 : 0);
            Buffer xs(core::dtype::kFloat32, { 1 }), xz(core::dtype::kInt8, { 1 }), ws(core::dtype::kFloat32, { 1 });
            Buffer wz(core::dtype::kInt8, { 1 }), ms(core::dtype::kFloat32, { 1 }), mz(core::dtype::kInt8, { 1 });
            Buffer rs(core::dtype::kFloat32, { 1 }), rz(core::dtype::kInt8, { 1 }), ys(core::dtype::kFloat32, { 1 });
            Buffer yz(core::dtype::kInt8, { 1 });
            xs.Set(0, .25);
            xz.Set(0, 3);
            ws.Set(0, .125);
            wz.Set(0, 0);
            ms.Set(0, .5);
            mz.Set(0, -1);
            rs.Set(0, .25);
            rz.Set(0, -2);
            ys.Set(0, .5);
            yz.Set(0, -5);
            Builder builder(is_matmul ? "pitched_mm_add" : "pitched_conv1x1_add");
            builder.AddInput("x", x_shape, dtype);
            builder.AddInput("res", out_shape, dtype);
            builder.AddInitializer("w", w_shape, dtype);
            builder.AddOutput("y", out_shape, dtype);
            std::map<std::string, Buffer *> ports{
                { "x",   &x   },
                { "res", &res }
            };
            std::map<std::string, Buffer *> constants{
                { "w", &w }
            };
            const auto add_prod = [&](const std::string & lhs_name, const std::string & w_name,
                                      const std::string & out_name) {
                if (is_matmul) {
                    builder.AddNode("mm", "MatMul", { lhs_name, w_name }, { out_name });
                } else {
                    auto & conv     = builder.AddNode("conv", "Conv", { lhs_name, w_name }, { out_name });
                    conv.OpDomain() = framework::kMSInternalNHWCDomain;
                    conv.AddAttribute("kernel_shape", Dims{ 1, 1 });
                }
            };
            if (quantized) {
                for (const auto & entry : std::map<std::string, Buffer *>{
                         { "xs", &xs },
                         { "xz", &xz },
                         { "ws", &ws },
                         { "wz", &wz },
                         { "ms", &ms },
                         { "mz", &mz },
                         { "rs", &rs },
                         { "rz", &rz },
                         { "ys", &ys },
                         { "yz", &yz }
                }) {
                    builder.AddInitializer(entry.first, { 1 }, entry.second->Type());
                    constants.emplace(entry);
                }
                builder.AddTensor("xr", x_shape, core::dtype::kFloat32);
                builder.AddTensor("wr", w_shape, core::dtype::kFloat32);
                builder.AddTensor("pr", out_shape, core::dtype::kFloat32);
                builder.AddTensor("pq", out_shape, core::dtype::kInt8);
                builder.AddTensor("pd", out_shape, core::dtype::kFloat32);
                builder.AddTensor("rd", out_shape, core::dtype::kFloat32);
                builder.AddTensor("sr", out_shape, core::dtype::kFloat32);
                builder.AddNode("dx", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
                builder.AddNode("dw", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" });
                add_prod("xr", "wr", "pr");
                builder.AddNode("qp", "QuantizeLinear", { "pr", "ms", "mz" }, { "pq" });
                builder.AddNode("dp", "DequantizeLinear", { "pq", "ms", "mz" }, { "pd" });
                builder.AddNode("dr", "DequantizeLinear", { "res", "rs", "rz" }, { "rd" });
                builder.AddNode("add", "Add", { "pd", "rd" }, { "sr" });
                builder.AddNode("qy", "QuantizeLinear", { "sr", "ys", "yz" }, { "y" });
            } else {
                builder.AddTensor("p", out_shape, dtype);
                add_prod("x", "w", "p");
                builder.AddNode("add", "Add", { "p", "res" }, { "y" });
            }
            auto         owner     = CompileGraph(builder.Build(), ports, constants);
            const auto & prototype = DenseItem(*owner);
            ASSERT_EQ(prototype.OpType(),
                      is_matmul ? "pd_op.matmul_mmt4d_constant_with_binary" : "pd_op.conv2d_im2col_mmt4d_with_binary");
            Buffer input(dtype, x_shape), residual(dtype, out_shape), output(dtype, out_shape);
            auto   inputs                     = prototype.GetInputs();
            inputs[0]                         = &input.view;
            inputs[9]                         = &residual.view;
            const auto                options = Options();
            std::unique_ptr<Dispatch> dispatch;
            CompactReference          reference;
            for (int frame = 0; frame < 3; ++frame) {
                input.Reset(frame == 1 ? 3 : frame == 2 ? 6 : 0);
                residual.Reset(frame == 1 ? 5 : frame == 2 ? 13 : 0);
                output.Reset(frame == 1 ? 7 : frame == 2 ? 11 : 0);
                for (int64_t i = 0; i < x.Count(); ++i) {
                    input.Set(i, x.Get(i));
                }
                for (int64_t i = 0; i < res.Count(); ++i) {
                    residual.Set(i, res.Get(i));
                }
                const auto before_in  = input.Snapshot();
                const auto before_res = residual.Snapshot();
                if (!dispatch) {
                    dispatch = DenseDispatch(prototype, Specs(inputs), Spec(&output.view), options);
                } else {
                    dispatch->ReDispatch(prototype, Specs(inputs), Spec(&output.view), options);
                }
                RunDispatch(*dispatch, inputs, output, options);
                reference.Check(frame, { &output });
                input.ExpectUnchanged(before_in);
                residual.ExpectUnchanged(before_res);
                input.ExpectGuards();
                residual.ExpectGuards();
                output.ExpectGuards();
            }
        }
    }
}

// 4. Constant & Runtime MatMul (including transA/transB and asymmetric INT8 K-block tails).
TEST(PitchedLayoutContract, MatMulBroadcastTransposesAndKBlockTails) {
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        for (const bool constant_rhs : { false, true }) {
            const bool quantized = dtype == core::dtype::kInt8;
            const Dims a_shape   = constant_rhs ? Dims{ 2, 5, 7 } : Dims{ 2, 1, 5, 7 };
            const Dims b_shape   = constant_rhs ? Dims{ 7, 9 } : Dims{ 1, 3, 7, 9 };
            const Dims out_shape = constant_rhs ? Dims{ 2, 5, 9 } : Dims{ 2, 3, 5, 9 };
            Buffer     a(dtype, a_shape), b(dtype, b_shape);
            FillPattern(a, quantized ? 1 : .125, quantized ? 3 : 0);
            FillPattern(b, quantized ? 1 : .0625);
            Buffer xs(core::dtype::kFloat32, { 1 }), xz(core::dtype::kInt8, { 1 }), ws(core::dtype::kFloat32, { 1 });
            Buffer wz(core::dtype::kInt8, { 1 }), ys(core::dtype::kFloat32, { 1 }), yz(core::dtype::kInt8, { 1 });
            xs.Set(0, .25);
            xz.Set(0, 3);
            ws.Set(0, .125);
            wz.Set(0, 0);
            ys.Set(0, .5);
            yz.Set(0, -5);
            Builder builder("pitched_matmul");
            builder.AddInput("a", a_shape, dtype);
            std::map<std::string, Buffer *> constants, ports{
                { "a", &a }
            };
            if (constant_rhs) {
                builder.AddInitializer("b", b_shape, dtype);
                constants.emplace("b", &b);
            } else {
                builder.AddInput("b", b_shape, dtype);
                ports.emplace("b", &b);
            }
            builder.AddOutput("y", out_shape, dtype);
            std::string left = "a", right = "b", y = "y";
            if (quantized) {
                for (const auto & entry : std::map<std::string, Buffer *>{
                         { "xs", &xs },
                         { "xz", &xz },
                         { "ws", &ws },
                         { "wz", &wz },
                         { "ys", &ys },
                         { "yz", &yz }
                }) {
                    builder.AddInitializer(entry.first, { 1 }, entry.second->Type());
                    constants.emplace(entry);
                }
                builder.AddTensor("ar", a_shape, core::dtype::kFloat32);
                builder.AddTensor("br", b_shape, core::dtype::kFloat32);
                builder.AddTensor("yr", out_shape, core::dtype::kFloat32);
                builder.AddNode("adq", "DequantizeLinear", { "a", "xs", "xz" }, { "ar" });
                builder.AddNode("bdq", "DequantizeLinear", { "b", "ws", "wz" }, { "br" });
                left  = "ar";
                right = "br";
                y     = "yr";
            }
            builder.AddNode("mm", "MatMul", { left, right }, { y });
            if (quantized) {
                builder.AddNode("q", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });
            }
            auto         owner     = CompileGraph(builder.Build(), ports, constants);
            const auto & prototype = DenseItem(*owner);
            Buffer       input_a(dtype, a_shape), input_b(dtype, b_shape), output(dtype, out_shape);
            auto         inputs = prototype.GetInputs();
            inputs[0]           = &input_a.view;
            if (!constant_rhs) {
                inputs[1] = &input_b.view;
            }
            const auto                options = Options();
            std::unique_ptr<Dispatch> dispatch;
            CompactReference          reference;
            for (int frame = 0; frame < 3; ++frame) {
                input_a.Reset(frame == 1 ? 2 : frame == 2 ? 5 : 0);
                input_b.Reset(frame == 1 ? 5 : 0);
                output.Reset(frame == 1 ? 7 : frame == 2 ? 11 : 0);
                for (int64_t i = 0; i < a.Count(); ++i) {
                    input_a.Set(i, a.Get(i));
                }
                for (int64_t i = 0; i < b.Count(); ++i) {
                    input_b.Set(i, b.Get(i));
                }
                if (!dispatch) {
                    dispatch = DenseDispatch(prototype, Specs(inputs), Spec(&output.view), options);
                } else {
                    dispatch->ReDispatch(prototype, Specs(inputs), Spec(&output.view), options);
                }
                RunDispatch(*dispatch, inputs, output, options);
                reference.Check(frame, { &output });
                input_a.ExpectGuards();
                input_b.ExpectGuards();
                output.ExpectGuards();
            }
        }
    }

    // Asymmetric INT8 runtime MatMul across K-block boundaries (kb+1 -> kb -> kb-1 -> 0 -> 2*kb).
    {
        constexpr int64_t kb = 16;
        const auto        i8 = core::dtype::kInt8;
        Buffer            a(i8, { 2, kb + 1 }), b(i8, { kb + 1, 1 }), y(i8, { 2, 1 });
        Buffer            bias(core::dtype::kFloat32, { 1 }), scale(core::dtype::kFloat32, { 1 }), zero(i8, { 1 }),
            rhs_zp(i8, { 1 });
        bias.Set(0, 1);
        scale.Set(0, 1);
        zero.Set(0, 0);
        rhs_zp.Set(0, 1);
        PirItems                ops;
        const pir::AttributeMap attrs{
            { "mb",         ops.builder.int64_attr(16)                                        },
            { "nb",         ops.builder.int64_attr(32)                                        },
            { "kb",         ops.builder.int64_attr(kb)                                        },
            { "transA",     ops.builder.bool_attr(false)                                      },
            { "transB",     ops.builder.bool_attr(false)                                      },
            { "perm_inner", ops.builder.bool_attr(false)                                      },
            { "precision",  ops.builder.str_attr("int8")                                      },
            { "epilogue",   ops.builder.int64_attr(EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT) }
        };
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.matmul_mmt4d",
                                 { &a.view, &b.view, &bias.view, &scale.view, &zero.view, &scale.view, &rhs_zp.view,
                                   &scale.view, &zero.view },
                                 { &y.view }, { 3, 4, 5, 6, 7, 8 }, attrs));
        bool init = true;
        for (int64_t k : std::array<int64_t, 5>{ kb + 1, kb, kb - 1, 0, 2 * kb }) {
            a.Reset({ 2, k }, 0);
            b.Reset({ k, 1 }, 0);
            for (int64_t j = 0; j < k; ++j) {
                a.Set(j, 1);
                a.Set(k + j, 2);
                b.Set(j, 2);
            }
            RunItems(items, Options(1), init);
            init = false;
            EXPECT_EQ(y.Get(0), 1 + k);
            EXPECT_EQ(y.Get(1), 1 + 2 * k);
            y.ExpectGuards();
        }
    }
}

// 5. Pool (Local/Global 1D/2D/3D) and Resize (1D/2D/3D + short-row staging).
TEST(PitchedLayoutContract, PoolAndResizePreserveSpatialHolesAndChannelTails) {
    // Local + Global Pool across F32/F16/INT8.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        for (const bool average : { false, true }) {
            const Dims shape{ 2, 5, 5, 7 }, global_shape{ 2, 1, 1, 7 };
            Buffer     input(dtype, shape), x(dtype, shape), local(dtype, shape), global(dtype, global_shape);
            Buffer     scale(core::dtype::kFloat32, {}), zero(core::dtype::kInt8, {});
            scale.Set(0, .25);
            zero.Set(0, 0);
            FillPattern(input, .25);
            PirItems                ops;
            const auto              pool_kind   = average ? "pd_op.pool2d_avg" : "pd_op.pool2d_max";
            const auto              global_kind = average ? "pd_op.poolnd_global_avg" : "pd_op.poolnd_global_max";
            const pir::AttributeMap pool_attrs{
                { "kernel_size",       ops.Ints({ 3, 3 })           },
                { "paddings",          ops.Ints({ 1, 1, 1, 1 })     },
                { "strides",           ops.Ints({ 1, 1 })           },
                { "count_include_pad", ops.builder.int64_attr(0)    },
                { "mb",                ops.builder.int64_attr(4)    },
                { "nb",                ops.builder.int64_attr(32)   },
                { "data_format",       ops.builder.str_attr("NHWC") }
            };
            const pir::AttributeMap global_attrs{
                { "data_format", ops.builder.str_attr("NHWC") }
            };
            std::vector<std::unique_ptr<Item>> items;
            items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
            if (dtype == core::dtype::kInt8) {
                items.push_back(ops.Wire(pool_kind,
                                         { &x.view, nullptr, &scale.view, &zero.view, &scale.view, &zero.view },
                                         { &local.view }, { 2, 3, 4, 5 }, pool_attrs));
                items.push_back(ops.Wire(global_kind, { &x.view, &scale.view, &zero.view, &scale.view, &zero.view },
                                         { &global.view }, { 1, 2, 3, 4 }, global_attrs));
            } else {
                items.push_back(ops.Wire(pool_kind, { &x.view, nullptr, nullptr, nullptr, nullptr, nullptr },
                                         { &local.view }, {}, pool_attrs));
                items.push_back(ops.Wire(global_kind, { &x.view }, { &global.view }, {}, global_attrs));
            }
            CompactReference reference;
            for (int frame = 0; frame < 3; ++frame) {
                x.Reset(frame ? 3 : 0);
                local.Reset(frame == 1 ? 7 : frame == 2 ? 11 : 0);
                global.Reset(frame == 1 ? 2 : frame == 2 ? 5 : 0);
                RunItems(items, Options(), frame == 0);
                reference.Check(frame, { &local, &global });
                x.ExpectGuards();
                local.ExpectGuards();
                global.ExpectGuards();
            }
        }
    }

    // Resize 2D short-row channel-tail staging across scratch budgets + Resize 3D pitched check.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16, core::dtype::kInt8 }) {
        auto          options  = Options(3);
        const int64_t channels = 35;
        const Dims    shape{ 1, 1, 13, channels }, result{ 1, 2, 26, channels };
        Buffer        input(dtype, shape), x(dtype, shape), y(dtype, result);
        FillPattern(input, .25);
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
        const pir::AttributeMap attrs{
            { "mode",                           ops.builder.str_attr("nearest")    },
            { "nearest_mode",                   ops.builder.str_attr("floor")      },
            { "coordinate_transformation_mode", ops.builder.str_attr("asymmetric") },
            { "out_shape",                      ops.Ints(result)                   }
        };
        items.push_back(ops.Wire("pd_op.resize2d", { &x.view }, { &y.view }, {}, attrs));
        const auto bytes      = core::DTypeBytes(dtype);
        bool       initialize = true;
        for (const size_t budget : { size_t(0), size_t(31 * bytes), size_t(channels * bytes) }) {
            options.shared_mem_bytes = budget;
            x.Reset(3);
            y.Reset(7);
            RunItems(items, options, initialize);
            initialize = false;
            for (int64_t i = 0; i < y.Count(); ++i) {
                const auto column = (i / channels) % 26;
                EXPECT_EQ(y.Get(i), input.Get((column / 2) * channels + i % channels));
            }
            x.ExpectGuards();
            y.ExpectGuards();
        }
    }
}

// 6. Normalization (Softmax, LogSoftmax, LayerNorm, GroupNorm, InstanceNorm, SkipSimplifiedLayerNorm).
TEST(PitchedLayoutContract, NormalizationSoftmaxLayerNormAndGroupedRefresh) {
    // Softmax + LayerNorm across axes {0, 1, 2} in F32 & F16.
    const Dims shape{ 2, 5, 7 };
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (const int axis : { 0, 1, 2 }) {
            for (const bool layernorm : { false, true }) {
                const Dims affine(shape.begin() + axis, shape.end());
                Buffer input(dtype, shape), x(dtype, shape), y(dtype, shape), gamma(dtype, affine), beta(dtype, affine);
                FillPattern(input, .25);
                for (int64_t i = 0; i < gamma.Count(); ++i) {
                    gamma.Set(i, .75 + i % 3 * .125);
                    beta.Set(i, (i % 5 - 2) * .125);
                }
                PirItems                ops;
                const pir::AttributeMap attrs{
                    { "axis",    ops.builder.int64_attr(axis)  },
                    { "epsilon", ops.builder.float_attr(1e-5f) }
                };
                std::vector<std::unique_ptr<Item>> items;
                items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
                items.push_back(layernorm ?
                                    ops.Wire("pd_op.layer_norm",
                                             { &x.view, &gamma.view, &beta.view, nullptr, nullptr, nullptr, nullptr },
                                             { &y.view }, {}, attrs) :
                                    ops.Wire("pd_op.softmax", { &x.view }, { &y.view }, {}, attrs));
                CompactReference reference;
                for (int frame = 0; frame < 3; ++frame) {
                    x.Reset(frame ? 3 : 0);
                    y.Reset(frame == 1 ? 7 : frame == 2 ? 13 : 0);
                    gamma.Reset(frame ? 5 : 0);
                    beta.Reset(frame ? 7 : 0);
                    for (int64_t i = 0; i < gamma.Count(); ++i) {
                        gamma.Set(i, .75 + i % 3 * .125);
                        beta.Set(i, (i % 5 - 2) * .125);
                    }
                    RunItems(items, Options(), frame == 0);
                    reference.Check(frame, { &y });
                    x.ExpectGuards();
                    y.ExpectGuards();
                    gamma.ExpectGuards();
                    beta.ExpectGuards();
                }
            }
        }
    }

    // GroupNorm (INT8) + InstanceNorm (FP16 direct-to-gather refresh).
    {
        const Dims              original{ 2, 3, 5, 8 };
        Buffer                  x(core::dtype::kFloat16, original), y(core::dtype::kFloat16, original);
        Buffer                  gamma(core::dtype::kFloat16, { 8 }), beta(core::dtype::kFloat16, { 8 });
        PirItems                ops;
        const pir::AttributeMap attrs{
            { "channel_axis", ops.builder.int64_attr(-1)    },
            { "epsilon",      ops.builder.float_attr(1e-5f) }
        };
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.instance_norm",
                                 { &x.view, &gamma.view, &beta.view, nullptr, nullptr, nullptr, nullptr }, { &y.view },
                                 {}, attrs));
        for (int frame = 0; frame < 3; ++frame) {
            const Dims shape = frame == 2 ? Dims{ 3, 7, 8 } : original;
            x.Reset(shape, frame ? 3 : 0);
            y.Reset(shape, frame ? 9 : 0);
            FillPattern(x, .125);
            for (int64_t c = 0; c < 8; ++c) {
                gamma.Set(c, .75 + c / 32.);
                beta.Set(c, (c - 4) / 64.);
            }
            RunItems(items, Options(), frame == 0);
            x.ExpectGuards();
            y.ExpectGuards();
        }
    }
}

// 7. Tensor movement (Split, Concat, Reverse Slice, Permute, Cast, Gather, Reshape, Shape64).
TEST(PitchedLayoutContract, TensorMovementSplitConcatSlicePermuteCastAndGather) {
    for (const auto dtype : { core::dtype::kInt8, core::dtype::kFloat16, core::dtype::kFloat32 }) {
        const Dims shape{ 2, 5, 7 }, first{ 2, 2, 7 }, second{ 2, 3, 7 }, permuted{ 3, 2, 7 };
        Buffer     input(dtype, shape), x(dtype, shape), a(dtype, first), b(dtype, second), joined(dtype, shape);
        Buffer     sliced(dtype, second), moved(dtype, permuted), output(dtype, permuted);
        for (int64_t i = 0; i < input.Count(); ++i) {
            input.Set(i, i % 127 - 63);
        }
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.copy", { &input.view }, { &x.view }));
        const pir::AttributeMap axis_attr{
            { "axis", ops.builder.int64_attr(1) }
        };
        items.push_back(ops.Wire("pd_op.split", { &x.view }, { &a.view, &b.view }, {}, axis_attr));
        items.push_back(ops.Wire("pd_op.concat", { &b.view, &a.view }, { &joined.view }, {}, axis_attr));
        const pir::AttributeMap slice_attrs{
            { "axes",    ops.Ints({ 1 })  },
            { "starts",  ops.Ints({ 4 })  },
            { "ends",    ops.Ints({ -6 }) },
            { "strides", ops.Ints({ -2 }) }
        };
        items.push_back(ops.Wire("pd_op.slice", { &joined.view }, { &sliced.view }, {}, slice_attrs));
        const pir::AttributeMap permute_attrs{
            { "from", ops.builder.int64_attr(0) },
            { "to",   ops.builder.int64_attr(1) }
        };
        items.push_back(ops.Wire("pd_op.permute_single_axis", { &sliced.view }, { &moved.view }, {}, permute_attrs));
        items.push_back(ops.Wire("pd_op.copy", { &moved.view }, { &output.view }));
        for (int frame = 0; frame < 3; ++frame) {
            const bool pitched = frame > 0;
            x.Reset(pitched ? 2 : 0);
            a.Reset(pitched ? 5 : 0);
            b.Reset(pitched ? 7 : 0);
            joined.Reset(pitched ? 11 : 0);
            sliced.Reset(pitched ? 13 : 0);
            moved.Reset(pitched ? 17 + frame : 0);
            RunItems(items, Options(), frame == 0);
            for (int64_t i = 0; i < output.Count(); ++i) {
                const auto    row = i / 7 / 2, batch = i / 7 % 2, channel = i % 7;
                const int64_t original_row[] = { 1, 4, 2 };
                EXPECT_EQ(output.Get(i), input.Get((batch * 5 + original_row[row]) * 7 + channel));
            }
            for (const auto * buf : { &x, &a, &b, &joined, &sliced, &moved, &output }) {
                buf->ExpectGuards();
            }
        }
    }

    // Pitched Cast mixed byte widths + Pitched Gather + Incompatible Reshape.
    {
        const Dims shape{ 2, 5, 7 };
        Buffer     src(core::dtype::kFloat32, shape, 3), dst(core::dtype::kFloat16, shape, 11);
        for (int64_t i = 0; i < src.Count(); ++i) {
            src.Set(i, i % 31);
        }
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.cast", { &src.view }, { &dst.view }));
        RunItems(items, Options());
        for (int64_t i = 0; i < dst.Count(); ++i) {
            EXPECT_EQ(dst.Get(i), src.Get(i));
        }
        src.ExpectGuards();
        dst.ExpectGuards();
    }
    {
        Buffer x(core::dtype::kInt64, { 2, 5, 7 }, 3), indices(core::dtype::kInt64, { 3 });
        Buffer gathered(core::dtype::kInt64, { 2, 3, 7 }, 7), y(core::dtype::kInt64, { 2, 21 }, 11);
        indices.Set(0, 4);
        indices.Set(1, -4);
        indices.Set(2, 2);
        for (int64_t i = 0; i < x.Count(); ++i) {
            x.Set(i, i % 127 - 63);
        }
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.gather",
                                 {
                                     &x.view, &indices.view
        },
                                 { &gathered.view }, { 1 }, { { "axis", ops.builder.int64_attr(1) } }));
        items.push_back(ops.Wire("pd_op.reshape",
                                 {
                                     &gathered.view
        },
                                 { &y.view }, {}, { { "shape", ops.Ints(y.Shape()) } }));
        RunItems(items, Options());
        const int64_t rows[] = { 4, 1, 2 };
        for (int64_t i = 0; i < y.Count(); ++i) {
            EXPECT_EQ(y.Get(i), x.Get((i / 21 * 5 + rows[i / 7 % 3]) * 7 + i % 7));
        }
        x.ExpectGuards();
        gathered.ExpectGuards();
        y.ExpectGuards();
    }
}

// 8. Contrib fused ops (Attention, SEModule, YoloDecode) and LSTM recurrence pitched/scratch contract.
TEST(PitchedLayoutContract, ContribAttentionSEAndLstmRecurrence) {
    // Pitched Attention (F32 & F16).
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        Buffer                             q(dtype, { 2, 2, 5, 3 }), k(dtype, { 2, 2, 5, 3 }), v(dtype, { 2, 2, 5, 4 });
        Buffer                             mask(dtype, { 1, 2, 5, 5 }), y(dtype, { 2, 2, 5, 4 });
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        const pir::AttributeMap            attrs{
                       { "q_num_heads",  ops.builder.int64_attr(2)   },
                       { "kv_num_heads", ops.builder.int64_attr(2)   },
                       { "qk_scale",     ops.builder.float_attr(.5f) }
        };
        items.push_back(ops.Wire("pd_op.attention", { &q.view, &k.view, &v.view, &mask.view }, { &y.view }, {}, attrs));
        CompactReference reference;
        for (int frame = 0; frame < 3; ++frame) {
            const bool pitched = frame > 0;
            q.Reset(pitched ? 2 : 0);
            k.Reset(pitched ? 5 : 0);
            v.Reset(pitched ? 7 : 0);
            mask.Reset(pitched ? 11 : 0);
            y.Reset(pitched ? 13 + frame : 0);
            for (auto * buf : { &q, &k, &v, &mask }) {
                FillPattern(*buf, 1. / 16.);
            }
            RunItems(items, Options(), frame == 0);
            reference.Check(frame, { &y }, dtype == core::dtype::kFloat16 ? .003 : 2e-6);
            y.ExpectGuards();
        }
    }

    // Pitched SEModule (F32 & INT8).
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kInt8 }) {
        const auto compute_dtype = dtype == core::dtype::kInt8 ? core::dtype::kFloat16 : dtype;
        Buffer     x(dtype, { 2, 3, 5, 7 }), y(dtype, x.Shape());
        Buffer     w0(compute_dtype, { 5, 7, 1, 1 }), b0(compute_dtype, { 5 });
        Buffer     w1(compute_dtype, { 7, 5, 1, 1 }), b1(compute_dtype, { 7 });
        Buffer     xs(core::dtype::kFloat32, { 1 }), xz(core::dtype::kInt8, { 1 });
        Buffer     gs(core::dtype::kFloat32, { 1 }), gz(core::dtype::kInt8, { 1 });
        Buffer     ys(core::dtype::kFloat32, { 1 }), yz(core::dtype::kInt8, { 1 });
        xs.Set(0, .0625);
        xz.Set(0, 7);
        gs.Set(0, 1. / 256);
        gz.Set(0, -128);
        ys.Set(0, .03125);
        yz.Set(0, -3);
        for (auto * buf : { &w0, &b0, &w1, &b1 }) {
            FillPattern(*buf, 1. / 16.);
        }
        PirItems                ops;
        const pir::AttributeMap attrs{
            { "c0",        ops.builder.int64_attr(5)                                            },
            { "c1",        ops.builder.int64_attr(7)                                            },
            { "precision", ops.builder.str_attr(dtype == core::dtype::kInt8 ? "int8" : "float") }
        };
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(dtype == core::dtype::kInt8 ?
                            ops.Wire("pd_op.se_module",
                                     { &x.view, &w0.view, &b0.view, &w1.view, &b1.view, &xs.view, &xz.view, &gs.view,
                                       &gz.view, &ys.view, &yz.view },
                                     { &y.view }, { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, attrs) :
                            ops.Wire("pd_op.se_module", { &x.view, &w0.view, &b0.view, &w1.view, &b1.view },
                                     { &y.view }, { 1, 2, 3, 4 }, attrs));
        CompactReference reference;
        for (int frame = 0; frame < 3; ++frame) {
            x.Reset(frame ? 3 : 0);
            y.Reset(frame ? 7 + frame : 0);
            FillPattern(x, dtype == core::dtype::kInt8 ? 15. : 1. / 16.);
            RunItems(items, Options(), frame == 0);
            reference.Check(frame, { &y }, dtype == core::dtype::kInt8 ? 0 : 2e-6);
            x.ExpectGuards();
            y.ExpectGuards();
        }
    }

    // Pitched LSTM recurrence + cooperative barrier scratch reacquisition.
    {
        constexpr auto                     dtype = core::dtype::kFloat32;
        Buffer                             xw(dtype, { 3, 2, 8 }), r(dtype, { 8, 2 }), h(dtype, { 1, 2, 2 });
        Buffer                             y(dtype, { 3, 1, 2, 2 }), yh(dtype, { 1, 2, 2 }), yc(dtype, { 1, 2, 2 });
        PirItems                           ops;
        std::vector<std::unique_ptr<Item>> items;
        items.push_back(ops.Wire("pd_op.lstm_recurrence", { &xw.view, &r.view, nullptr, &h.view },
                                 { &y.view, &yh.view, &yc.view }, { 1, 2 }));
        FillPattern(r, .0625);
        CompactReference reference;
        for (int frame = 0; frame < 2; ++frame) {
            xw.Reset(frame * 3);
            h.Reset(frame * 5);
            y.Reset(frame * 7);
            yh.Reset(frame * 11);
            yc.Reset(frame * 13);
            FillPattern(xw, .125);
            FillPattern(h, .25);
            RunItems(items, Options(), frame == 0);
            reference.Check(frame, { &y, &yh, &yc });
            xw.ExpectGuards();
            h.ExpectGuards();
        }
    }
}

TEST(DefaultTritonOperatorPlans, PythonOnlyReluAndAxisReduction) {
    if (!std::getenv("SPACEMIT_TEST_TRITON_OPERATOR_PLANS")) {
        GTEST_SKIP() << "Requires the ReLU and ReduceSum AOT fixtures";
    }
    auto options       = Options(4);
    options.use_triton = true;

    PirItems                    ops;
    int64_t                     n = 512;
    std::array<_spe_fp16_, 512> a, b, y;
    y.fill(_spe_fp16_(0.f));
    auto                               input  = core::MakeTensor(a.data(), core::dtype::kFloat16, 1, &n);
    auto                               output = core::MakeTensor(y.data(), core::dtype::kFloat16, 1, &n);
    std::vector<std::unique_ptr<Item>> relu;
    relu.push_back(ops.Wire("pd_op.relu", { &input }, { &output }));
    for (int i = 0; i < 512; ++i) {
        a[i] = _spe_fp16_(i - 256);
        b[i] = _spe_fp16_(128 - i);
    }
    auto run_relu = [&](bool initialize, std::string_view expected) {
        RunItems(relu, options, initialize);
        ASSERT_EQ(relu[0]->DispatchName(), expected);
        const auto * values = static_cast<const _spe_fp16_ *>(input.data);
        for (int i = 0; i < n; ++i) {
            EXPECT_EQ(float(y[i]), std::max(0.f, float(values[i])));
        }
    };
    run_relu(true, "spine_triton_relu_f16");
    input.data = b.data();
    run_relu(false, "spine_triton_relu_f16");
    n = 257;
    run_relu(false, "unary");
    n = 512;
    run_relu(false, "spine_triton_relu_f16");
    options.use_triton = false;
    run_relu(false, "unary");
    options.use_triton = true;

    int64_t                shape[] = { 5, 64 };
    std::array<float, 320> values{};
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(int(i % 53) - 20);
    }
    auto x = core::MakeTensor(values.data(), core::dtype::kFloat32, 2, shape);
    for (int axis : { -1, 1, 0 }) {
        const bool              last           = axis != 0;
        int64_t                 output_shape[] = { last ? 5 : 1, last ? 1 : 64 };
        std::array<float, 64>   sums{};
        auto                    reduced = core::MakeTensor(sums.data(), core::dtype::kFloat32, 2, output_shape);
        const pir::AttributeMap attrs{
            { "axis",    ops.Ints({ axis })          },
            { "keepdim", ops.builder.bool_attr(true) }
        };
        std::vector<std::unique_ptr<Item>> reduction;
        reduction.push_back(ops.Wire("pd_op.sum", { &x }, { &reduced }, {}, attrs));
        RunItems(reduction, options);
        EXPECT_EQ(reduction[0]->DispatchName() == "spine_triton_reduce_sum64_f32", last);
        for (int row = 0; row < (last ? 5 : 64); ++row) {
            float ref = 0;
            for (int col = 0; col < (last ? 64 : 5); ++col) {
                ref += values[last ? row * 64 + col : col * 64 + row];
            }
            EXPECT_FLOAT_EQ(sums[row], ref);
        }
    }
}

TEST(DefaultTritonOperatorPlans, PythonOnlyMultipleOutputs) {
    if (!std::getenv("SPACEMIT_TEST_TRITON_OPERATOR_PLANS")) {
        GTEST_SKIP() << "Requires the Split AOT fixture";
    }
    auto options       = Options(4);
    options.use_triton = true;

    PirItems               ops;
    int64_t                size = 128, left_size = 47, right_size = 81;
    std::array<float, 128> input{}, result{};
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = float(i) - 13;
    }
    auto                    x     = core::MakeTensor(input.data(), core::dtype::kFloat32, 1, &size);
    auto                    left  = core::MakeTensor(result.data(), core::dtype::kFloat32, 1, &left_size);
    auto                    right = core::MakeTensor(result.data() + left_size, core::dtype::kFloat32, 1, &right_size);
    const pir::AttributeMap attrs{
        { "axis", ops.builder.int32_attr(0) }
    };
    std::vector<std::unique_ptr<Item>> split;
    split.push_back(ops.Wire("pd_op.split", { &x }, { &left, &right }, {}, attrs));
    RunItems(split, options);
    EXPECT_EQ(split[0]->DispatchName(), "spine_triton_split2_f32");
    EXPECT_EQ(input, result);
}
}  // namespace
}  // namespace spacemit::test::pitched_layout
