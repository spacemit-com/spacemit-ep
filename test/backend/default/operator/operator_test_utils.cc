// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "operator_test_utils.h"
#include "spacemit_ep_core.h"

#include "backend/default/operator_item.h"
#include "backend/default/spine_default_graph_executor.h"
#include "backend/spine_executor_factory.h"
#include "spe_kernel_cxx.h"
#include "spert_arch_info.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
size_t Count(const Dims & shape) {
    size_t count = 1;
    for (auto extent : shape) {
        SPINE_EXPECT(extent >= 0, "test data requires concrete dimensions");
        SPINE_EXPECT(!extent || count <= SIZE_MAX / static_cast<size_t>(extent), "test tensor size overflow");
        count *= extent;
    }
    return count;
}

template <typename T> void Encode(std::vector<uint8_t> & bytes, const std::vector<double> & values) {
    bytes.resize(values.size() * sizeof(T));
    for (size_t i = 0; i < values.size(); ++i) {
        const T value = static_cast<T>(values[i]);
        std::memcpy(bytes.data() + i * sizeof(T), &value, sizeof(T));
    }
}

template <typename T> std::vector<double> Decode(const std::vector<uint8_t> & bytes) {
    SPINE_EXPECT(bytes.size() % sizeof(T) == 0, "invalid test tensor byte count");
    std::vector<double> values(bytes.size() / sizeof(T));
    for (size_t i = 0; i < values.size(); ++i) {
        T value;
        std::memcpy(&value, bytes.data() + i * sizeof(T), sizeof(T));
        values[i] = static_cast<double>(value);
    }
    return values;
}

}  // namespace

const char * PrecisionName(Precision precision) {
    switch (precision) {
        case Precision::F32:
            return "f32";
        case Precision::F16:
            return "f16";
        case Precision::StaticInt8:
            return "static_int8";
        case Precision::DynamicInt8:
            return "dynamic_int8";
    }
    SPINE_THROW_INVALID_ARGUMENT("invalid operator-test precision");
}

DType StorageType(Precision precision) {
    switch (precision) {
        case Precision::F32:
            return core::dtype::kFloat32;
        case Precision::F16:
            return core::dtype::kFloat16;
        case Precision::StaticInt8:
        case Precision::DynamicInt8:
            return core::dtype::kInt8;
    }
    SPINE_THROW_INVALID_ARGUMENT("invalid operator-test precision");
}

DType OutputType(Precision precision, DType dynamic_output) {
    if (precision != Precision::DynamicInt8) {
        return StorageType(precision);
    }
    SPINE_EXPECT(dynamic_output == core::dtype::kFloat32 || dynamic_output == core::dtype::kFloat16,
                 "dynamic INT8 tests require FP32 or FP16 output");
    return dynamic_output;
}

Tensor MakeBytePatternTensor(DType dtype, const Dims & shape, uint8_t seed) {
    Tensor tensor{ dtype, shape, std::vector<uint8_t>(Count(shape) * core::DTypeBytes(dtype)) };
    for (size_t i = 0; i < tensor.bytes.size(); ++i) {
        // Compare storage bits, including nonnumeric floating encodings. Bool
        // keeps its language-defined representation while all other bytes vary.
        tensor.bytes[i] = dtype == core::dtype::kBool ? (i + seed) % 2 : (i * 37 + i / 7 + seed) % 256;
    }
    return tensor;
}

Tensor MakeTensor(DType dtype, const Dims & shape, const std::vector<double> & values) {
    SPINE_EXPECT(Count(shape) == values.size(), "test tensor data does not match its shape");
    Tensor tensor{ dtype, shape, {} };
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat64):
            Encode<double>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kFloat32):
            Encode<float>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kFloat16):
            Encode<_spe_fp16_>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kInt8):
            Encode<int8_t>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kUInt8):
            Encode<uint8_t>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kInt16):
            Encode<int16_t>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kUInt16):
            Encode<uint16_t>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kInt32):
            Encode<int32_t>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kUInt32):
            Encode<uint32_t>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kInt64):
            Encode<int64_t>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kUInt64):
            Encode<uint64_t>(tensor.bytes, values);
            break;
        case core::DTypeKey(core::dtype::kBool):
            {
                tensor.bytes.resize(values.size());
                for (size_t i = 0; i < values.size(); ++i) {
                    tensor.bytes[i] = values[i] != 0.0 ? uint8_t{ 1 } : uint8_t{ 0 };
                }
                break;
            }
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported operator-test data type");
    }
    return tensor;
}

std::vector<double> Values(const Tensor & tensor) {
    switch (core::DTypeKey(tensor.dtype)) {
        case core::DTypeKey(core::dtype::kFloat64):
            return Decode<double>(tensor.bytes);
        case core::DTypeKey(core::dtype::kFloat32):
            return Decode<float>(tensor.bytes);
        case core::DTypeKey(core::dtype::kFloat16):
            return Decode<_spe_fp16_>(tensor.bytes);
        case core::DTypeKey(core::dtype::kInt8):
            return Decode<int8_t>(tensor.bytes);
        case core::DTypeKey(core::dtype::kUInt8):
            return Decode<uint8_t>(tensor.bytes);
        case core::DTypeKey(core::dtype::kInt16):
            return Decode<int16_t>(tensor.bytes);
        case core::DTypeKey(core::dtype::kUInt16):
            return Decode<uint16_t>(tensor.bytes);
        case core::DTypeKey(core::dtype::kInt32):
            return Decode<int32_t>(tensor.bytes);
        case core::DTypeKey(core::dtype::kUInt32):
            return Decode<uint32_t>(tensor.bytes);
        case core::DTypeKey(core::dtype::kInt64):
            return Decode<int64_t>(tensor.bytes);
        case core::DTypeKey(core::dtype::kUInt64):
            return Decode<uint64_t>(tensor.bytes);
        case core::DTypeKey(core::dtype::kBool):
            return Decode<uint8_t>(tensor.bytes);
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported operator-test result type");
    }
}

int ToOnnxDType(DType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat64):
            return ONNX_NAMESPACE::TensorProto_DataType_DOUBLE;
        case core::DTypeKey(core::dtype::kFloat32):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
        case core::DTypeKey(core::dtype::kFloat16):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
        case core::DTypeKey(core::dtype::kInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_INT8;
        case core::DTypeKey(core::dtype::kUInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT8;
        case core::DTypeKey(core::dtype::kInt16):
            return ONNX_NAMESPACE::TensorProto_DataType_INT16;
        case core::DTypeKey(core::dtype::kUInt16):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT16;
        case core::DTypeKey(core::dtype::kInt32):
            return ONNX_NAMESPACE::TensorProto_DataType_INT32;
        case core::DTypeKey(core::dtype::kUInt32):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT32;
        case core::DTypeKey(core::dtype::kInt64):
            return ONNX_NAMESPACE::TensorProto_DataType_INT64;
        case core::DTypeKey(core::dtype::kUInt64):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT64;
        case core::DTypeKey(core::dtype::kBool):
            return ONNX_NAMESPACE::TensorProto_DataType_BOOL;
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported operator-test dtype");
    }
}

void DeclareTensorType(framework::SpineTensor & tensor, int onnx_elem_type, const Dims & shape) {
    ONNX_NAMESPACE::TypeProto type;
    auto *                    tensor_type = type.mutable_tensor_type();
    tensor_type->set_elem_type(onnx_elem_type);
    auto * onnx_shape = tensor_type->mutable_shape();
    for (const auto dim : shape) {
        auto * extent = onnx_shape->add_dim();
        if (dim >= 0) {
            extent->set_dim_value(dim);
        }
    }
    tensor.SetDeclaredType(std::move(type));
}

void AttachInitializers(framework::SpineGraph & graph, const TensorMap & initializers) {
    for (const auto & [name, tensor] : initializers) {
        auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        data->set_name(name);
        data->set_data_type(ToOnnxDType(tensor.dtype));
        for (auto dim : tensor.shape) {
            data->add_dims(dim);
        }
        data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
        graph.AddInitializerData(std::move(data), true);
    }
}

void AddInitializer(GraphBuilder &              builder,
                    TensorMap &                 initializers,
                    const std::string &         name,
                    DType                       dtype,
                    const Dims &                shape,
                    const std::vector<double> & values) {
    builder.AddInitializer(name, shape, dtype);
    SPINE_EXPECT(initializers.emplace(name, MakeTensor(dtype, shape, values)).second, "duplicate test initializer: {}",
                 name);
}

TensorMap RunGraph(std::unique_ptr<framework::SpineGraph> graph,
                   const TensorMap &                      inputs,
                   const TensorMap &                      initializers,
                   int64_t                                workers,
                   std::string_view                       expected_dispatch,
                   int64_t                                dense_accuracy_level) {
    auto frames =
        RunGraphSequence(std::move(graph), { inputs }, initializers, workers, expected_dispatch, dense_accuracy_level);
    return std::move(frames.front());
}

std::vector<TensorMap> RunGraphSequence(std::unique_ptr<framework::SpineGraph> graph,
                                        const std::vector<TensorMap> &         input_batches,
                                        const TensorMap &                      initializers,
                                        int64_t                                workers,
                                        std::string_view                       expected_dispatch,
                                        int64_t                                dense_accuracy_level) {
    AttachInitializers(*graph, initializers);
    backend::SpineExecutorConfiguration configuration;
    configuration.kind                              = backend::SpineImplBackendKind::kDefaultImpl;
    configuration.runtime.num_threads               = workers;
    configuration.default_impl.dense_accuracy_level = dense_accuracy_level;
    const auto arch = SpineCoreArchID(spert::backend_info(configuration.runtime.backend_handle).core_arch_id);
    SpineCoreInfo::GetSpineCoreArchInfo(configuration.runtime.core_arch_info, arch);
    auto executor_owner = backend::CreateSpineGraphExecutor(std::move(graph), configuration);
    executor_owner->Compile();
    auto & executor = *executor_owner;

    std::vector<TensorMap> frames;
    for (const auto & inputs : input_batches) {
        std::map<std::string, std::unique_ptr<framework::SpineGraphIOTensor>> input_views;
        std::vector<const DLTensor *>                                         bindings;
        for (const auto & name : executor.GetOrderedInputs()) {
            const auto it = inputs.find(name);
            if (it == inputs.end()) {
                bindings.push_back(nullptr);
                continue;
            }
            const auto & tensor = it->second;
            auto         view   = std::make_unique<framework::SpineGraphIOTensor>(
                framework::SpineTensorInfo(tensor.dtype, tensor.shape), const_cast<uint8_t *>(tensor.bytes.data()));
            bindings.push_back(&view->View());
            input_views.emplace(name, std::move(view));
        }
        executor.BindInputs(bindings);
        executor.PrepareForRun();
        const auto * composite = static_cast<const operator_impl::SpineDefaultGraphExecutor *>(&executor);
        if (!expected_dispatch.empty()) {
            bool found = false;
            for (size_t i = 0; i < composite->OperatorCount(); ++i) {
                found |= composite->OperatorAt(i).DispatchName() == expected_dispatch;
            }
            SPINE_EXPECT(found, "operator test did not select the expected dispatch: {}", expected_dispatch);
        }

        // Own graph output storage in the caller and guard both ends. Allocation
        // and the expected numeric result are independent of internal memory plans.
        constexpr size_t                                            guard = 64;
        std::map<std::string, std::vector<uint8_t>>                 storage;
        TensorMap                                                   results;
        std::vector<std::unique_ptr<framework::SpineGraphIOTensor>> output_views;
        std::vector<const DLTensor *>                               output_bindings;
        for (const auto & name : executor.GetOrderedOutputs()) {
            const auto info   = executor.GetOutputInfo(name);
            const auto bytes  = static_cast<size_t>(info.GetMemSize());
            auto &     buffer = storage[name];
            buffer.assign(guard + bytes + guard, 0xa5);
            auto view = std::make_unique<framework::SpineGraphIOTensor>(info, buffer.data() + guard);
            output_bindings.push_back(&view->View());
            output_views.push_back(std::move(view));
            results.emplace(name, Tensor{ info.dtype, info.shape, std::vector<uint8_t>(bytes) });
        }
        executor.BindOutputs(output_bindings);
        const auto status = executor.Predict();
        SPINE_EXPECT(status.ok(), "operator test Predict failed: {}", status.message());
        for (auto & [name, tensor] : results) {
            const auto & buffer = storage.at(name);
            SPINE_EXPECT(std::all_of(buffer.begin(), buffer.begin() + guard, [](uint8_t x) { return x == 0xa5; }) &&
                             std::all_of(buffer.end() - guard, buffer.end(), [](uint8_t x) { return x == 0xa5; }),
                         "operator output {} wrote outside its binding", name);
            SPINE_EXPECT(executor.GetOutput(name)->GetBufferRaw() == buffer.data() + guard,
                         "operator output {} replaced its caller-owned binding", name);
            std::copy_n(buffer.begin() + guard, tensor.bytes.size(), tensor.bytes.begin());
        }
        frames.push_back(std::move(results));
    }
    return frames;
}

void ExpectTensorNear(const Tensor &              actual,
                      DType                       dtype,
                      const Dims &                shape,
                      const std::vector<double> & expected,
                      double                      atol,
                      double                      rtol) {
    ASSERT_EQ(actual.dtype, dtype);
    ASSERT_EQ(actual.shape, shape);
    const auto values = Values(actual);
    ASSERT_EQ(values.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_TRUE(std::isfinite(values[i])) << "element " << i;
        ASSERT_LE(std::abs(values[i] - expected[i]), atol + rtol * std::abs(expected[i]))
            << "element " << i << ", actual=" << values[i] << ", expected=" << expected[i];
    }
}
}  // namespace spacemit::test
