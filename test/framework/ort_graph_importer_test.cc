// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <onnx/onnx_pb.h>

#include "frontend/onnxruntime/ort_graph_importer.h"
#include "frontend/onnxruntime/spacemit_ep.h"
#include "spine_graph_test_builder.h"

namespace onnxruntime::spacemit {
namespace {

const OrtApi & Api() {
    return *OrtGetApiBase()->GetApi(ORT_API_VERSION);
}

void CheckApi(OrtStatus * status) {
    if (status) {
        const std::string error = Api().GetErrorMessage(status);
        Api().ReleaseStatus(status);
        throw std::runtime_error(error);
    }
}

struct ImportValue {
    std::string    name;
    OrtTypeInfo *  type{ nullptr };
    OrtValue *     initializer{ nullptr };
    bool           constant{ false };
    mutable size_t reads{ 0 };

    ~ImportValue() {
        Api().ReleaseTypeInfo(type);
        Api().ReleaseValue(initializer);
    }
};

struct ImportNode {
    size_t                     id{ 0 };
    std::string                name, op{ "Add" }, domain;
    int                        version{ 13 };
    std::vector<ImportValue *> inputs, outputs;
};

struct ImportGraph {
    std::vector<ImportValue *> inputs, outputs, initializers;
    std::vector<ImportNode *>  nodes;
};

template <typename Source, typename Target>
OrtStatus * CopyHandles(const std::vector<Source *> & values, const Target ** out, size_t count) {
    if (count != values.size()) {
        return Api().CreateStatus(ORT_INVALID_ARGUMENT, "Wrong handle array size");
    }
    for (size_t i = 0; i < count; ++i) {
        out[i] = reinterpret_cast<const Target *>(values[i]);
    }
    return nullptr;
}

class OrtGraphImportTest : public testing::Test {
  protected:
    OrtApi                                    api{ Api() };
    ImportGraph                               graph;
    std::vector<std::unique_ptr<ImportValue>> values;
    std::vector<std::unique_ptr<ImportNode>>  nodes;

    void SetUp() override {
        api.Graph_GetName = [](const OrtGraph *, const char ** v) noexcept -> OrtStatus * {
            *v = "import";
            return nullptr;
        };
        api.Graph_GetOnnxIRVersion = [](const OrtGraph *, int64_t * v) noexcept -> OrtStatus * {
            *v = 8;
            return nullptr;
        };
        api.Graph_GetNumOperatorSets = [](const OrtGraph *, size_t * n) noexcept -> OrtStatus * {
            *n = 1;
            return nullptr;
        };
        api.Graph_GetOperatorSets = [](const OrtGraph *, const char ** d, int64_t * v, size_t) noexcept -> OrtStatus * {
            d[0] = "";
            v[0] = 18;
            return nullptr;
        };
        api.Graph_GetNumInputs = [](const OrtGraph * g, size_t * n) noexcept -> OrtStatus * {
            *n = reinterpret_cast<const ImportGraph *>(g)->inputs.size();
            return nullptr;
        };
        api.Graph_GetInputs = [](const OrtGraph * g, const OrtValueInfo ** v, size_t n) noexcept {
            return CopyHandles(reinterpret_cast<const ImportGraph *>(g)->inputs, v, n);
        };
        api.Graph_GetNumOutputs = [](const OrtGraph * g, size_t * n) noexcept -> OrtStatus * {
            *n = reinterpret_cast<const ImportGraph *>(g)->outputs.size();
            return nullptr;
        };
        api.Graph_GetOutputs = [](const OrtGraph * g, const OrtValueInfo ** v, size_t n) noexcept {
            return CopyHandles(reinterpret_cast<const ImportGraph *>(g)->outputs, v, n);
        };
        api.Graph_GetNumInitializers = [](const OrtGraph * g, size_t * n) noexcept -> OrtStatus * {
            *n = reinterpret_cast<const ImportGraph *>(g)->initializers.size();
            return nullptr;
        };
        api.Graph_GetInitializers = [](const OrtGraph * g, const OrtValueInfo ** v, size_t n) noexcept {
            return CopyHandles(reinterpret_cast<const ImportGraph *>(g)->initializers, v, n);
        };
        api.Graph_GetNumNodes = [](const OrtGraph * g, size_t * n) noexcept -> OrtStatus * {
            *n = reinterpret_cast<const ImportGraph *>(g)->nodes.size();
            return nullptr;
        };
        api.Graph_GetNodes = [](const OrtGraph * g, const OrtNode ** v, size_t n) noexcept {
            return CopyHandles(reinterpret_cast<const ImportGraph *>(g)->nodes, v, n);
        };
        api.GetValueInfoName = [](const OrtValueInfo * v, const char ** n) noexcept -> OrtStatus * {
            *n = reinterpret_cast<const ImportValue *>(v)->name.c_str();
            return nullptr;
        };
        api.GetValueInfoTypeInfo = [](const OrtValueInfo * v, const OrtTypeInfo ** t) noexcept -> OrtStatus * {
            *t = reinterpret_cast<const ImportValue *>(v)->type;
            return nullptr;
        };
        api.ValueInfo_IsConstantInitializer = [](const OrtValueInfo * v, bool * b) noexcept -> OrtStatus * {
            *b = reinterpret_cast<const ImportValue *>(v)->constant;
            return nullptr;
        };
        api.ValueInfo_GetInitializerValue = [](const OrtValueInfo * v, const OrtValue ** out) noexcept -> OrtStatus * {
            const auto * src = reinterpret_cast<const ImportValue *>(v);
            ++src->reads;
            *out = src->initializer;
            return nullptr;
        };
        api.Node_GetName = [](const OrtNode * n, const char ** v) noexcept -> OrtStatus * {
            *v = reinterpret_cast<const ImportNode *>(n)->name.c_str();
            return nullptr;
        };
        api.Node_GetOperatorType = [](const OrtNode * n, const char ** v) noexcept -> OrtStatus * {
            *v = reinterpret_cast<const ImportNode *>(n)->op.c_str();
            return nullptr;
        };
        api.Node_GetDomain = [](const OrtNode * n, const char ** v) noexcept -> OrtStatus * {
            *v = reinterpret_cast<const ImportNode *>(n)->domain.c_str();
            return nullptr;
        };
        api.Node_GetSinceVersion = [](const OrtNode * n, int * v) noexcept -> OrtStatus * {
            *v = reinterpret_cast<const ImportNode *>(n)->version;
            return nullptr;
        };
        api.Node_GetId = [](const OrtNode * n, size_t * v) noexcept -> OrtStatus * {
            *v = reinterpret_cast<const ImportNode *>(n)->id;
            return nullptr;
        };
        api.Node_GetNumInputs = [](const OrtNode * n, size_t * c) noexcept -> OrtStatus * {
            *c = reinterpret_cast<const ImportNode *>(n)->inputs.size();
            return nullptr;
        };
        api.Node_GetNumImplicitInputs = [](const OrtNode *, size_t * c) noexcept -> OrtStatus * {
            *c = 0;
            return nullptr;
        };
        api.Node_GetInputs = [](const OrtNode * n, const OrtValueInfo ** v, size_t c) noexcept {
            return CopyHandles(reinterpret_cast<const ImportNode *>(n)->inputs, v, c);
        };
        api.Node_GetNumOutputs = [](const OrtNode * n, size_t * c) noexcept -> OrtStatus * {
            *c = reinterpret_cast<const ImportNode *>(n)->outputs.size();
            return nullptr;
        };
        api.Node_GetOutputs = [](const OrtNode * n, const OrtValueInfo ** v, size_t c) noexcept {
            return CopyHandles(reinterpret_cast<const ImportNode *>(n)->outputs, v, c);
        };
        api.Node_GetNumAttributes = [](const OrtNode *, size_t * c) noexcept -> OrtStatus * {
            *c = 0;
            return nullptr;
        };
    }

    ImportValue * Value(std::string                  name,
                        const std::vector<int64_t> & dims    = { 1 },
                        std::vector<const char *>    symbols = {},
                        ONNXTensorElementDataType    dtype   = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        auto v                           = std::make_unique<ImportValue>();
        v->name                          = std::move(name);
        OrtTensorTypeAndShapeInfo * info = nullptr;
        CheckApi(Api().CreateTensorTypeAndShapeInfo(&info));
        CheckApi(Api().SetTensorElementType(info, dtype));
        CheckApi(Api().SetDimensions(info, dims.data(), dims.size()));
        if (!symbols.empty()) {
            CheckApi(Api().SetSymbolicDimensions(info, symbols.data(), symbols.size()));
        }
        CheckApi(Api().GetModelEditorApi()->CreateTensorTypeInfo(info, &v->type));
        Api().ReleaseTensorTypeAndShapeInfo(info);
        auto * raw = v.get();
        values.push_back(std::move(v));
        return raw;
    }

    void TypedInitializer(ImportValue &                value,
                          const std::vector<int64_t> & dims,
                          ONNXTensorElementDataType    dtype,
                          const void *                 bytes,
                          size_t                       byte_count,
                          bool                         constant) {
        OrtAllocator * allocator = nullptr;
        CheckApi(Api().GetAllocatorWithDefaultOptions(&allocator));
        CheckApi(Api().CreateTensorAsOrtValue(allocator, dims.empty() ? nullptr : dims.data(), dims.size(), dtype,
                                              &value.initializer));
        if (byte_count > 0) {
            void * data = nullptr;
            CheckApi(Api().GetTensorMutableData(value.initializer, &data));
            std::memcpy(data, bytes, byte_count);
        }
        value.constant = constant;
    }

    void Initializer(ImportValue & value, bool constant) {
        const float scalar = 2.0f;
        TypedInitializer(value, { 1 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &scalar, sizeof(scalar), constant);
    }

    ImportNode * Node(size_t id, std::vector<ImportValue *> inputs, std::vector<ImportValue *> outputs) {
        auto node     = std::make_unique<ImportNode>();
        node->id      = id;
        node->inputs  = std::move(inputs);
        node->outputs = std::move(outputs);
        auto * raw    = node.get();
        nodes.push_back(std::move(node));
        graph.nodes.push_back(raw);
        return raw;
    }

    frontend::OrtGraphImportResult Import(frontend::OrtImportMode mode = frontend::OrtImportMode::Owned) {
        frontend::OrtGraphImportResult result;
        CheckApi(frontend::OrtGraphImporter::Import(api, *reinterpret_cast<const OrtGraph *>(&graph), result, mode));
        return result;
    }
};

TEST_F(OrtGraphImportTest, SparseIdsAndOptionalPortsKeepExactEdges) {
    auto *x = Value("x"), *a = Value("a"), *b = Value("b"), *y = Value("y");
    graph.inputs  = { x };
    graph.outputs = { y };
    auto * split  = Node(97, { x }, { nullptr, a, b });
    auto * add    = Node(4, { b, nullptr, b }, { y });
    auto   imp    = Import();
    EXPECT_EQ(imp.nodes_by_spine_index[0], reinterpret_cast<const OrtNode *>(split));
    EXPECT_EQ(imp.nodes_by_spine_index[1], reinterpret_cast<const OrtNode *>(add));
    EXPECT_EQ(imp.graph->GetSpineNode(0)->Outputs()[0], nullptr);
    EXPECT_EQ(imp.graph->GetSpineNode(1)->Inputs()[1], nullptr);
    auto * tensor = imp.graph->GetSpineTensor("b");
    EXPECT_EQ(tensor->GetProducer().GetIndex(), 2U);
    ASSERT_EQ(tensor->GetConsumers().size(), 2U);
    EXPECT_EQ(tensor->GetConsumers()[0].GetIndex(), 0U);
    EXPECT_EQ(tensor->GetConsumers()[1].GetIndex(), 2U);
    EXPECT_EQ(imp.graph->GetSpineNode(0)->Name(), "node_0");
    EXPECT_EQ(imp.graph->Source().operator_sets.at(""), 18);
}

TEST_F(OrtGraphImportTest, UnknownRankIsNotScalarAndMetadataIsOwned) {
    graph.inputs                    = { Value("x", {}), Value("dims", { 0, -1 }, { "", "batch" }) };
    api.TensorTypeAndShape_HasShape = [](const OrtTensorTypeAndShapeInfo *) noexcept {
        return false;
    };
    auto   unknown = Import();
    auto * x       = unknown.graph->GetSpineTensor("x");
    ASSERT_NE(x, nullptr);
    EXPECT_EQ(x->GetShape(), nullptr);
    EXPECT_FALSE(x->HasKnownRank());
    EXPECT_TRUE(x->IsDynamic());
    ONNX_NAMESPACE::GraphProto dumped;
    unknown.graph->ToProto(dumped);
    EXPECT_FALSE(dumped.input(0).type().tensor_type().has_shape());
    x->SetRuntimeMeta({}, ::spacemit::core::dtype::kFloat32);
    EXPECT_TRUE(x->HasKnownRank());
    x->ClearRuntimeMeta();
    EXPECT_FALSE(x->HasKnownRank());

    api.TensorTypeAndShape_HasShape = Api().TensorTypeAndShape_HasShape;
    auto scalar                     = Import();
    values.clear();
    EXPECT_EQ(scalar.graph->GetSpineTensor("x")->GetShape()->dim_size(), 0);
    EXPECT_TRUE(scalar.graph->GetSpineTensor("x")->HasKnownRank());
    EXPECT_FALSE(scalar.graph->GetSpineTensor("x")->IsDynamic());
    EXPECT_TRUE(scalar.graph->GetSpineTensor("dims")->IsDynamic());
    EXPECT_EQ(scalar.graph->GetSpineTensor("dims")->GetShape()->dim(1).dim_param(), "batch");
}

TEST_F(OrtGraphImportTest, AxisQueriesFollowShapeOverridesAndDistinctScalarEmptyMetadata) {
    namespace dtype = ::spacemit::core::dtype;
    using ::spacemit::framework::SpineTensorInfo;
    graph.inputs     = { Value("x", { 0, -1, 7 }, { "", "batch", "" }),
                         Value("flag", {}, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL),
                         Value("byte", { 1 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8),
                         Value("empty", { 0 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64), Value("zero_axis", { 2, 0, 3 }) };
    auto       imp   = Import();
    auto *     x     = imp.graph->GetSpineTensor("x");
    const auto check = [&](const SpineDims & dims) {
        EXPECT_EQ(x->Dim(), dims);
        ASSERT_EQ(x->Rank(), dims.size());
        for (size_t i = 0; i < dims.size(); ++i) {
            EXPECT_EQ(x->DimAt(i), dims[i]);
        }
        EXPECT_THROW(x->DimAt(dims.size()), std::runtime_error);
    };
    check({ 0, ::spacemit::core::kSpineDynamicDim, 7 });
    x->SetDim({ 2, 5 });
    check({ 2, 5 });
    x->SetRuntimeMeta({ 3 }, dtype::kFloat32);
    check({ 3 });
    x->ClearRuntimeMeta();
    check({ 2, 5 });
    x->SetDim({});
    check({});

    ::spacemit::framework::SpineGraph copy(*imp.graph);
    ONNX_NAMESPACE::ModelProto        model;
    copy.ToProto(*model.mutable_graph());
    auto roundtrip = SpineGraphTestBuilder(model).Build();
    for (auto * cur : { imp.graph.get(), &copy, roundtrip.get() }) {
        const auto * flag = cur->GetSpineTensor("flag");
        const auto * byte = cur->GetSpineTensor("byte");
        EXPECT_EQ(flag->Type(), dtype::kBool);
        EXPECT_TRUE(flag->HasKnownRank() && flag->Dim().empty());
        EXPECT_EQ(SpineTensorInfo(flag->Type(), flag->Dim()).ElementCount(), 1);
        EXPECT_EQ(byte->Type(), dtype::kUInt8);
        EXPECT_EQ(byte->Dim(), (SpineDims{ 1 }));
        EXPECT_EQ(
            SpineTensorInfo(cur->GetSpineTensor("empty")->Type(), cur->GetSpineTensor("empty")->Dim()).ElementCount(),
            0);
        EXPECT_EQ(SpineTensorInfo(cur->GetSpineTensor("zero_axis")->Type(), cur->GetSpineTensor("zero_axis")->Dim())
                      .ElementCount(),
                  0);
    }
}

TEST_F(OrtGraphImportTest, CapabilityDefersOuterWeightsAndSharesParameterReads) {
    auto *      x = Value("x", { 1, 2 }), *w = Value("w", { 2, 2 }), *bias = Value("bias"), *y = Value("y", { 1, 2 });
    const float raw[] = { 1, 2, 3, 4 };
    TypedInitializer(*w, { 2, 2 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, raw, sizeof(raw), true);
    Initializer(*bias, true);
    graph.inputs                       = { x };
    graph.outputs                      = { y };
    graph.initializers                 = { bias };
    Node(0, { x, w, bias }, { y })->op = "Gemm";
    auto imp                           = Import(frontend::OrtImportMode::Capability);
    EXPECT_TRUE(imp.graph->IsConstantInitializer("w"));
    EXPECT_EQ(w->reads, 0u);
    EXPECT_EQ(bias->reads, 0u);
    ::spacemit::framework::SpineGraph partition(*imp.graph);
    const auto *                      param = partition.GetConstantInitializer("bias");
    ASSERT_NE(param, nullptr);
    EXPECT_EQ(imp.graph->GetConstantInitializer("bias"), param);
    EXPECT_EQ(bias->reads, 1u);
    EXPECT_EQ(w->reads, 0u);
}

TEST_F(OrtGraphImportTest, CompileBorrowsBytesLazilyAndPreservesOwnedWireFingerprint) {
    for (int64_t size : { 127, 128 }) {
        SCOPED_TRACE(size);
        auto *                    weight = Value("w", { size }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
        const std::vector<int8_t> bytes(size, -7);
        TypedInitializer(*weight, { size }, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, bytes.data(), bytes.size(), true);
        graph.initializers   = { weight };
        const void * address = nullptr;
        CheckApi(api.GetTensorData(weight->initializer, &address));
        const auto   reference = GraphModelHash(*Import().graph);
        auto         borrowed  = Import(frontend::OrtImportMode::BorrowForCompile);
        const auto & entry     = borrowed.graph->Initializers().at("w");
        EXPECT_EQ(entry.RawData().data(), address);
        EXPECT_FALSE(entry.data->has_raw_data());
        EXPECT_EQ(GraphModelHash(*borrowed.graph), reference);
        ASSERT_EQ(borrowed.graph->GetConstantInitializer("w")->raw_data().size(), static_cast<size_t>(size));
        EXPECT_EQ(entry.RawData().data(), address);

        void * raw = nullptr;
        CheckApi(api.GetTensorMutableData(weight->initializer, &raw));
        static_cast<int8_t *>(raw)[size - 1] = 3;
        const auto changed                   = GraphModelHash(*Import(frontend::OrtImportMode::BorrowForCompile).graph);
        EXPECT_NE(changed, reference);
        EXPECT_EQ(changed, GraphModelHash(*Import().graph));
    }
}

TEST_F(OrtGraphImportTest, OuterWeightsAreOwnedAcrossClonesWhileDefaultsStayMutable) {
    auto *input = Value("input", { -1 }), *weight = Value("outer_weight"), *y = Value("y");
    Initializer(*input, false);
    Initializer(*weight, true);
    graph.inputs  = { input };
    graph.outputs = { y };
    Node(0, { input, weight }, { y });
    auto imp = Import();
    values.clear();
    EXPECT_TRUE(imp.graph->HasInitializer("input"));
    EXPECT_FALSE(imp.graph->IsConstantInitializer("input"));
    EXPECT_FALSE(imp.graph->GetSpineTensor("input")->GetShape()->dim(0).has_dim_value());
    ASSERT_TRUE(imp.graph->IsConstantInitializer("outer_weight"));
    const auto &                                     entry    = imp.graph->Initializers().at("outer_weight");
    std::weak_ptr<const ONNX_NAMESPACE::TensorProto> lifetime = entry.data;
    ::spacemit::framework::SpineGraph                clone(*imp.graph);
    EXPECT_EQ(clone.GetConstantInitializer("outer_weight"), entry.data.get());
    imp.graph->ReleaseCompileTimeInitializerData();
    EXPECT_FALSE(lifetime.expired());
    clone.ReleaseCompileTimeInitializerData();
    EXPECT_TRUE(lifetime.expired());
    EXPECT_FALSE(clone.IsInitializer("input"));
    EXPECT_TRUE(clone.IsInitializer("outer_weight"));
}

TEST_F(OrtGraphImportTest, TensorAttributesOwnPayloadsAndMissingPayloadIsAtomic) {
    // 1. Missing payload fails without mutating an existing output graph.
    {
        auto * weight = Value("weight");
        Initializer(*weight, true);
        graph.initializers = { weight };
        const auto orig    = api.GetTensorData;
        api.GetTensorData  = [](const OrtValue *, const void ** out) noexcept -> OrtStatus * {
            *out = nullptr;
            return nullptr;
        };
        frontend::OrtGraphImportResult result;
        result.graph = std::make_unique<::spacemit::framework::SpineGraph>();
        result.graph->SetName("keep");
        auto * status = frontend::OrtGraphImporter::Import(api, *reinterpret_cast<const OrtGraph *>(&graph), result);
        ASSERT_NE(status, nullptr);
        EXPECT_NE(std::string(Api().GetErrorMessage(status)).find("no tensor data"), std::string::npos);
        Api().ReleaseStatus(status);
        EXPECT_EQ(result.graph->Name(), "keep");
        api.GetTensorData = orig;
        graph             = {};
    }
    // 2. Scalar and empty TensorProto attributes survive source teardown.
    {
        Node(0, {}, { Value("scalar", {}) });
        Node(1, {}, { Value("empty", { 0 }) });
        api.Node_GetNumAttributes = [](const OrtNode *, size_t * c) noexcept -> OrtStatus * {
            *c = 1;
            return nullptr;
        };
        api.Node_GetAttributes = [](const OrtNode * n, const OrtOpAttr ** a, size_t) noexcept -> OrtStatus * {
            a[0] = reinterpret_cast<const OrtOpAttr *>(n);
            return nullptr;
        };
        api.OpAttr_GetName = [](const OrtOpAttr *, const char ** s) noexcept -> OrtStatus * {
            *s = "value";
            return nullptr;
        };
        api.OpAttr_GetType = [](const OrtOpAttr *, OrtOpAttrType * t) noexcept -> OrtStatus * {
            *t = ORT_OP_ATTR_TENSOR;
            return nullptr;
        };
        api.OpAttr_GetTensorAttributeAsOrtValue = [](const OrtOpAttr * attr, OrtValue ** val) noexcept -> OrtStatus * {
            OrtAllocator * alloc = nullptr;
            if (auto * st = Api().GetAllocatorWithDefaultOptions(&alloc)) {
                return st;
            }
            const int64_t zero = 0;
            const bool    sc   = reinterpret_cast<const ImportNode *>(attr)->id == 0;
            if (auto * st =
                    Api().CreateTensorAsOrtValue(alloc, &zero, sc ? 0 : 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, val)) {
                return st;
            }
            if (sc) {
                void * data = nullptr;
                if (auto * st = Api().GetTensorMutableData(*val, &data)) {
                    return st;
                }
                *static_cast<float *>(data) = 3.25f;
            }
            return nullptr;
        };
        auto imp = Import();
        nodes.clear();
        values.clear();
        const float  expected = 3.25f;
        const auto & sc       = imp.graph->GetSpineNode(0)->Attributes().at("value").t();
        EXPECT_EQ(sc.dims_size(), 0);
        EXPECT_EQ(sc.raw_data(), std::string(reinterpret_cast<const char *>(&expected), sizeof(expected)));
        const auto & emp = imp.graph->GetSpineNode(1)->Attributes().at("value").t();
        ASSERT_EQ(emp.dims_size(), 1);
        EXPECT_EQ(emp.dims(0), 0);
        EXPECT_TRUE(emp.raw_data().empty());
    }
}

TEST_F(OrtGraphImportTest, BindingOrderQuantizationFactAndImplicitCaptureGuard) {
    auto *a = Value("a"), *b = Value("b"), *y = Value("y");
    graph.inputs                         = { a, b };
    graph.outputs                        = { y };
    Node(0, { a, b }, { y })->op         = "DynamicQuantizeMatMul";
    auto imp                             = Import();
    imp.graph->GetSpineNode(0)->OpType() = "MatMul";
    EXPECT_TRUE(imp.graph->Source().has_activation_quant);

    ImportNode fused;
    fused.inputs  = { b, a };
    fused.outputs = { y };
    frontend::OrtGraphBindings bindings;
    CheckApi(frontend::OrtGraphImporter::ReadBindings(api, *reinterpret_cast<const OrtNode *>(&fused), *imp.graph,
                                                      bindings));
    EXPECT_EQ(bindings.inputs, (std::vector<std::string>{ "b", "a" }));
    EXPECT_EQ(bindings.outputs, (std::vector<std::string>{ "y" }));

    auto * c      = Value("c");
    graph.outputs = { c };
    Node(1, { y }, { c });
    api.Node_GetNumImplicitInputs = [](const OrtNode * n, size_t * cnt) noexcept -> OrtStatus * {
        *cnt = reinterpret_cast<const ImportNode *>(n)->id == 1 ? 1 : 0;
        return nullptr;
    };
    EXPECT_EQ(Import().unsupported_nodes.size(), 2U);
}

TEST_F(OrtGraphImportTest, GetCapabilityEnforcesPartitionSelfContainmentAndDtypeFallback) {
    OrtEpApi ep_api{};
    ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo * support, const OrtNode * const * selected,
                                                  size_t count, const OrtNodeFusionOptions *) noexcept -> OrtStatus * {
        auto & claimed = *reinterpret_cast<std::vector<const OrtNode *> *>(support);
        claimed.insert(claimed.end(), selected, selected + count);
        return nullptr;
    };
    // 1. Boundary-broken Conv loses DQ weight producer across CPU IsNaN and is excluded while neighbors stay claimed.
    {
        auto *       x = Value("x", { 1, 1, 2, 2 }), *rhs = Value("rhs", { 1, 1, 2, 2 });
        auto *       w_q = Value("w_q", { 1, 1, 1, 1 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
        auto *       w_s = Value("w_s", {}, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        auto *       w_z = Value("w_z", {}, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);
        const int8_t qv = 2, zv = 0;
        const float  sv = 0.5f;
        TypedInitializer(*w_q, { 1, 1, 1, 1 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, &qv, sizeof(qv), true);
        TypedInitializer(*w_s, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &sv, sizeof(sv), true);
        TypedInitializer(*w_z, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, &zv, sizeof(zv), true);
        auto *w    = Value("w", { 1, 1, 1, 1 }),
             *mask = Value("mask", { 1, 1, 1, 1 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL);
        auto *wy = Value("wy", { 1, 1, 2, 2 }), *cy = Value("cy", { 1, 1, 2, 2 }), *my = Value("my", { 1, 1, 2, 2 });
        graph.inputs                          = { x, rhs };
        graph.initializers                    = { w_q, w_s, w_z };
        graph.outputs                         = { cy, my };
        Node(0, { w_q, w_s, w_z }, { w })->op = "DequantizeLinear";
        Node(1, { w }, { mask })->op          = "IsNaN";
        auto * wh                             = Node(2, { mask, x, x }, { wy });
        wh->op                                = "Where";
        wh->version                           = 16;
        auto * conv                           = Node(3, { wy, w }, { cy });
        conv->op                              = "Conv";
        auto * mm                             = Node(4, { wy, rhs }, { my });
        mm->op                                = "MatMul";

        SpaceMITExecutionProviderInfo info({
            { "SPACEMIT_EP_IMPL_BACKEND", "default" }
        });
        SpacemitEp                    provider(api, ep_api, info);
        std::vector<const OrtNode *>  claimed;
        CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                        reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
        EXPECT_EQ(std::find(claimed.begin(), claimed.end(), reinterpret_cast<const OrtNode *>(conv)), claimed.end());
        EXPECT_NE(std::find(claimed.begin(), claimed.end(), reinterpret_cast<const OrtNode *>(wh)), claimed.end());
        EXPECT_NE(std::find(claimed.begin(), claimed.end(), reinterpret_cast<const OrtNode *>(mm)), claimed.end());
    }
    // 2. Unsupported ONNX dtype (BFloat16) falls back cleanly across backends.
    {
        graph                          = {};
        auto * x                       = Value("bf_x", { 2, 3 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        auto * y                       = Value("bf_y", { 2, 3 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        auto * out                     = Value("bf_out", { 2, 3 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16);
        graph.inputs                   = { x, y };
        graph.outputs                  = { out };
        Node(0, { x, y }, { out })->op = "Add";
        for (const auto * backend : { "default", "tile_compiler" }) {
            SpaceMITExecutionProviderInfo info({
                { "SPACEMIT_EP_IMPL_BACKEND", backend }
            });
            SpacemitEp                    provider(api, ep_api, info);
            std::vector<const OrtNode *>  claimed;
            CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                            reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
            EXPECT_TRUE(claimed.empty());
        }
    }
}

TEST_F(OrtGraphImportTest, GetCapabilityHandlesConstantSizesResize) {
    OrtEpApi ep_api{};
    ep_api.EpGraphSupportInfo_AddNodesToFuse = [](OrtEpGraphSupportInfo * support, const OrtNode * const * selected,
                                                  size_t count, const OrtNodeFusionOptions *) noexcept -> OrtStatus * {
        auto & claimed = *reinterpret_cast<std::vector<const OrtNode *> *>(support);
        claimed.insert(claimed.end(), selected, selected + count);
        return nullptr;
    };

    // Valid 4-input constant INT64 sizes Resize is claimed by Default.
    {
        auto *        x       = Value("x", { 1, 2, 4, 4 });
        auto *        w       = Value("w", { 1, 2, 4, 4 });
        auto *        mmo     = Value("mm_out", { 1, 2, 4, 4 });
        auto *        sz      = Value("sizes", { 4 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
        auto *        out     = Value("out", { 1, 2, 8, 8 });
        const int64_t sz_v[4] = { 1, 2, 8, 8 };
        TypedInitializer(*sz, { 4 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, sz_v, sizeof(sz_v), true);
        graph.inputs       = { x, w };
        graph.initializers = { sz };
        graph.outputs      = { out };
        auto * matmul      = Node(0, { x, w }, { mmo });
        matmul->op         = "MatMul";
        matmul->name       = "mm_before_resize";
        auto * resize      = Node(1, { mmo, nullptr, nullptr, sz }, { out });
        resize->op         = "Resize";
        resize->name       = "valid_sizes_resize";
        resize->version    = 11;
        SpaceMITExecutionProviderInfo info({
            { "SPACEMIT_EP_IMPL_BACKEND", "default" }
        });
        SpacemitEp                    provider(api, ep_api, info);
        std::vector<const OrtNode *>  claimed;
        CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                        reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
        EXPECT_EQ(claimed, (std::vector<const OrtNode *>{ reinterpret_cast<const OrtNode *>(matmul),
                                                          reinterpret_cast<const OrtNode *>(resize) }));
    }

    // Upsampling factors across the 32/33 boundary are admitted for both scales and sizes.
    for (bool use_sizes : { false, true }) {
        for (int64_t factor : { int64_t{ 32 }, int64_t{ 33 } }) {
            graph               = {};
            auto * x            = Value("x", { 1, 2, 2, 2 });
            auto * w            = Value("w", { 1, 2, 2, 2 });
            auto * mmo          = Value("mm_out", { 1, 2, 2, 2 });
            auto * out          = Value("out", { 1, 2, 2 * factor, 2 * factor });
            graph.inputs        = { x, w };
            graph.outputs       = { out };
            auto * matmul       = Node(0, { x, w }, { mmo });
            matmul->op          = "MatMul";
            matmul->name        = "mm_before_boundary_resize";
            ImportNode * resize = nullptr;
            if (use_sizes) {
                auto *        sz      = Value("sizes", { 4 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
                const int64_t sz_v[4] = { 1, 2, 2 * factor, 2 * factor };
                TypedInitializer(*sz, { 4 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, sz_v, sizeof(sz_v), true);
                graph.initializers.push_back(sz);
                resize = Node(1, { mmo, nullptr, nullptr, sz }, { out });
            } else {
                auto *      sc      = Value("scales", { 4 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
                const float sc_v[4] = { 1.f, 1.f, static_cast<float>(factor), static_cast<float>(factor) };
                TypedInitializer(*sc, { 4 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, sc_v, sizeof(sc_v), true);
                graph.initializers.push_back(sc);
                resize = Node(1, { mmo, nullptr, sc }, { out });
            }
            resize->op      = "Resize";
            resize->name    = "boundary_resize";
            resize->version = 11;
            SpaceMITExecutionProviderInfo info({
                { "SPACEMIT_EP_IMPL_BACKEND", "default" }
            });
            SpacemitEp                    provider(api, ep_api, info);
            std::vector<const OrtNode *>  claimed;
            CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                            reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
            EXPECT_EQ(claimed, (std::vector<const OrtNode *>{ reinterpret_cast<const OrtNode *>(matmul),
                                                              reinterpret_cast<const OrtNode *>(resize) }));
        }
    }

    // Invalid 4-input sizes Resize variants must fall back to CPU on Default.
    {
        struct InvalidResizeCase {
            std::vector<int64_t> out_dims;
            std::vector<int64_t> sizes_vals;
            bool                 also_scales;
            bool                 dynamic_sizes;
        };

        const std::vector<InvalidResizeCase> invalid_cases = {
            { { 1, 2, 2, 2 }, { 1, 2, 2, 2 }, false, false }, // downsampling
            { { 1, 4, 8, 8 }, { 1, 4, 8, 8 }, false, false }, // channel scaling
            { { 1, 2, 8, 8 }, { 1, 2, 8, 8 }, true,  false }, // both scales and sizes
            { { 1, 2, 8, 8 }, { 1, 2, 8, 8 }, false, true  }, // non-constant sizes
        };
        for (const auto & tc : invalid_cases) {
            graph        = {};
            auto * x     = Value("x", { 1, 2, 4, 4 });
            auto * w     = Value("w", { 1, 2, 4, 4 });
            auto * mmo   = Value("mm_out", { 1, 2, 4, 4 });
            auto * sz    = Value("sizes", { 4 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
            auto * out   = Value("out", tc.out_dims);
            graph.inputs = { x, w };
            if (tc.dynamic_sizes) {
                graph.inputs.push_back(sz);
            } else {
                TypedInitializer(*sz, { 4 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, tc.sizes_vals.data(),
                                 tc.sizes_vals.size() * sizeof(int64_t), true);
                graph.initializers.push_back(sz);
            }
            ImportValue * sc = nullptr;
            if (tc.also_scales) {
                sc                   = Value("scales", { 4 }, {}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
                const float sc_val[] = { 1.f, 1.f, 2.f, 2.f };
                TypedInitializer(*sc, { 4 }, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, sc_val, sizeof(sc_val), true);
                graph.initializers.push_back(sc);
            }
            graph.outputs   = { out };
            auto * matmul   = Node(0, { x, w }, { mmo });
            matmul->op      = "MatMul";
            matmul->name    = "mm_before_invalid_resize";
            auto * resize   = Node(1, { mmo, nullptr, sc, sz }, { out });
            resize->op      = "Resize";
            resize->name    = "invalid_sizes_resize";
            resize->version = 11;
            SpaceMITExecutionProviderInfo info({
                { "SPACEMIT_EP_IMPL_BACKEND", "default" }
            });
            SpacemitEp                    provider(api, ep_api, info);
            std::vector<const OrtNode *>  claimed;
            CheckApi(provider.GetCapability(&provider, reinterpret_cast<const OrtGraph *>(&graph),
                                            reinterpret_cast<OrtEpGraphSupportInfo *>(&claimed)));
            EXPECT_EQ(claimed, (std::vector<const OrtNode *>{ reinterpret_cast<const OrtNode *>(matmul) }));
        }
    }
}

std::string ResolveSpacemitEpLibraryPath() {
    namespace fs = std::filesystem;
    if (const char * env_path = std::getenv("SPACEMIT_EP_LIB"); env_path && *env_path && fs::exists(env_path)) {
        return env_path;
    }
    std::error_code ec;
    const fs::path  exe_path = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        const fs::path sibling_lib = exe_path.parent_path().parent_path() / "lib" / "libonnxruntime_ep_spacemit.so";
        if (fs::exists(sibling_lib)) {
            return sibling_lib.string();
        }
    }
#ifdef SPACEMIT_EP_TEST_EP_LIB_PATH
    if (fs::exists(SPACEMIT_EP_TEST_EP_LIB_PATH)) {
        return SPACEMIT_EP_TEST_EP_LIB_PATH;
    }
#endif
    return {};
}

std::string BuildNchwAsymmetricSizesResizeModel() {
    ONNX_NAMESPACE::ModelProto model;
    model.set_ir_version(8);
    auto * opset = model.add_opset_import();
    opset->set_domain("");
    opset->set_version(13);

    auto * g = model.mutable_graph();
    g->set_name("nchw_asymmetric_sizes_resize");

    auto add_value_info = [](ONNX_NAMESPACE::ValueInfoProto * info, const char * name,
                             std::initializer_list<int64_t> dims) {
        info->set_name(name);
        auto * tensor = info->mutable_type()->mutable_tensor_type();
        tensor->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        auto * shape = tensor->mutable_shape();
        for (int64_t d : dims) {
            shape->add_dim()->set_dim_value(d);
        }
    };

    add_value_info(g->add_input(), "x", { 1, 2, 3, 5 });
    add_value_info(g->add_output(), "y", { 1, 2, 6, 15 });

    // 1x1 identity Conv preserves [1, 2, 3, 5] while lifting the partition score above threshold.
    auto * conv_w = g->add_initializer();
    conv_w->set_name("conv_w");
    conv_w->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
    for (int64_t d : { 2, 2, 1, 1 }) {
        conv_w->add_dims(d);
    }
    for (float v : { 1.f, 0.f, 0.f, 1.f }) {
        conv_w->add_float_data(v);
    }

    // NCHW constant INT64 sizes: H x2 (3 -> 6), W x3 (5 -> 15).
    auto * sizes = g->add_initializer();
    sizes->set_name("sizes");
    sizes->set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    sizes->add_dims(4);
    for (int64_t d : { 1, 2, 6, 15 }) {
        sizes->add_int64_data(d);
    }

    auto * conv = g->add_node();
    conv->set_name("identity_conv");
    conv->set_op_type("Conv");
    conv->add_input("x");
    conv->add_input("conv_w");
    conv->add_output("conv_out");

    auto * resize = g->add_node();
    resize->set_name("sizes_resize");
    resize->set_op_type("Resize");
    resize->add_input("conv_out");
    resize->add_input("");
    resize->add_input("");
    resize->add_input("sizes");
    resize->add_output("y");
    auto add_str_attr = [](ONNX_NAMESPACE::NodeProto * node, const char * key, const char * val) {
        auto * attr = node->add_attribute();
        attr->set_name(key);
        attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_STRING);
        attr->set_s(val);
    };
    add_str_attr(resize, "mode", "nearest");
    add_str_attr(resize, "coordinate_transformation_mode", "asymmetric");
    add_str_attr(resize, "nearest_mode", "floor");

    std::string serialized;
    if (!model.SerializeToString(&serialized)) {
        throw std::runtime_error("Failed to serialize NCHW Resize ModelProto");
    }
    return serialized;
}

std::vector<float> RunOrtSessionFloat(OrtSession * session, const std::vector<float> & input_data) {
    const auto &    api = Api();
    OrtMemoryInfo * mem = nullptr;
    CheckApi(api.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem));
    std::unique_ptr<OrtMemoryInfo, decltype(api.ReleaseMemoryInfo)> mem_guard(mem, api.ReleaseMemoryInfo);

    const std::vector<int64_t> input_shape{ 1, 2, 3, 5 };
    std::vector<float>         mutable_input = input_data;
    OrtValue *                 input_tensor  = nullptr;
    CheckApi(api.CreateTensorWithDataAsOrtValue(mem, mutable_input.data(), mutable_input.size() * sizeof(float),
                                                input_shape.data(), input_shape.size(),
                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_tensor));
    std::unique_ptr<OrtValue, decltype(api.ReleaseValue)> input_guard(input_tensor, api.ReleaseValue);

    const char * input_names[]  = { "x" };
    const char * output_names[] = { "y" };
    OrtValue *   output_tensor  = nullptr;
    CheckApi(api.Run(session, nullptr, input_names, &input_tensor, 1, output_names, 1, &output_tensor));
    std::unique_ptr<OrtValue, decltype(api.ReleaseValue)> output_guard(output_tensor, api.ReleaseValue);

    OrtTensorTypeAndShapeInfo * out_info = nullptr;
    CheckApi(api.GetTensorTypeAndShape(output_tensor, &out_info));
    std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(api.ReleaseTensorTypeAndShapeInfo)> info_guard(
        out_info, api.ReleaseTensorTypeAndShapeInfo);
    size_t dim_count = 0;
    CheckApi(api.GetDimensionsCount(out_info, &dim_count));
    std::vector<int64_t> out_dims(dim_count);
    CheckApi(api.GetDimensions(out_info, out_dims.data(), dim_count));
    EXPECT_EQ(out_dims, (std::vector<int64_t>{ 1, 2, 6, 15 }));

    float * out_ptr = nullptr;
    CheckApi(api.GetTensorMutableData(output_tensor, reinterpret_cast<void **>(&out_ptr)));
    return std::vector<float>(out_ptr, out_ptr + 180);
}

TEST(OrtEndToEndResizeTest, ConstantSizesNchwToNhwcAsymmetricHwRunsOnDefaultEp) {
    const std::string ep_lib_path = ResolveSpacemitEpLibraryPath();
    ASSERT_FALSE(ep_lib_path.empty()) << "libonnxruntime_ep_spacemit.so not found for end-to-end ORT Resize test";

    const std::string  model_bytes = BuildNchwAsymmetricSizesResizeModel();
    std::vector<float> input_data(1 * 2 * 3 * 5);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = static_cast<float>(i) * 0.25f - 3.5f;
    }

    const auto & api = Api();
    OrtEnv *     env = nullptr;
    CheckApi(api.CreateEnv(ORT_LOGGING_LEVEL_WARNING, "ort_resize_sizes_e2e", &env));
    std::unique_ptr<OrtEnv, decltype(api.ReleaseEnv)> env_guard(env, api.ReleaseEnv);

    // 1. CPU reference execution.
    std::vector<float> cpu_output;
    {
        OrtSessionOptions * cpu_opts = nullptr;
        CheckApi(api.CreateSessionOptions(&cpu_opts));
        std::unique_ptr<OrtSessionOptions, decltype(api.ReleaseSessionOptions)> opts_guard(cpu_opts,
                                                                                           api.ReleaseSessionOptions);
        OrtSession *                                                            cpu_session = nullptr;
        CheckApi(api.CreateSessionFromArray(env, model_bytes.data(), model_bytes.size(), cpu_opts, &cpu_session));
        std::unique_ptr<OrtSession, decltype(api.ReleaseSession)> session_guard(cpu_session, api.ReleaseSession);
        cpu_output = RunOrtSessionFloat(cpu_session, input_data);
    }

    // 2. SpacemiT Default EP execution with CPU fallback disabled.
    const char * ep_reg_name = "spacemit_ep_resize_e2e";
    CheckApi(api.RegisterExecutionProviderLibrary(env, ep_reg_name, ep_lib_path.c_str()));

    struct UnregisterEpGuard {
        const OrtApi & api;
        OrtEnv *       env;
        const char *   name;

        ~UnregisterEpGuard() {
            if (auto * status = api.UnregisterExecutionProviderLibrary(env, name)) {
                api.ReleaseStatus(status);
            }
        }
    } ep_reg_guard{ api, env, ep_reg_name };

    const OrtEpDevice * const * devices     = nullptr;
    size_t                      num_devices = 0;
    CheckApi(api.GetEpDevices(env, &devices, &num_devices));
    const OrtEpDevice * spacemit_device = nullptr;
    for (size_t i = 0; i < num_devices; ++i) {
        const char * ep_name = api.EpDevice_EpName(devices[i]);
        if (ep_name && std::string(ep_name) == "SpacemiTExecutionProvider") {
            spacemit_device = devices[i];
            break;
        }
    }
    ASSERT_NE(spacemit_device, nullptr) << "SpacemiTExecutionProvider device not registered";

    OrtSessionOptions * ep_opts = nullptr;
    CheckApi(api.CreateSessionOptions(&ep_opts));
    std::unique_ptr<OrtSessionOptions, decltype(api.ReleaseSessionOptions)> ep_opts_guard(ep_opts,
                                                                                          api.ReleaseSessionOptions);
    CheckApi(api.AddSessionConfigEntry(ep_opts, "session.disable_cpu_ep_fallback", "1"));
    const char * keys[]   = { "SPACEMIT_EP_IMPL_BACKEND", "SPACEMIT_EP_INTRA_THREAD_NUM" };
    const char * values[] = { "default", "1" };
    CheckApi(api.SessionOptionsAppendExecutionProvider_V2(ep_opts, env, &spacemit_device, 1, keys, values, 2));

    OrtSession * ep_session = nullptr;
    CheckApi(api.CreateSessionFromArray(env, model_bytes.data(), model_bytes.size(), ep_opts, &ep_session));
    std::unique_ptr<OrtSession, decltype(api.ReleaseSession)> ep_session_guard(ep_session, api.ReleaseSession);

    const std::vector<float> ep_output = RunOrtSessionFloat(ep_session, input_data);
    ASSERT_EQ(ep_output.size(), cpu_output.size());
    for (size_t i = 0; i < cpu_output.size(); ++i) {
        EXPECT_FLOAT_EQ(ep_output[i], cpu_output[i]) << "Mismatch at flat index " << i;
    }

    // 3. Negative control: disabling Resize on SpacemiT EP with CPU fallback disabled must fail
    // session creation, proving Resize was genuinely assigned to Default EP above.
    {
        OrtSessionOptions * neg_opts = nullptr;
        CheckApi(api.CreateSessionOptions(&neg_opts));
        std::unique_ptr<OrtSessionOptions, decltype(api.ReleaseSessionOptions)> neg_opts_guard(
            neg_opts, api.ReleaseSessionOptions);
        CheckApi(api.AddSessionConfigEntry(neg_opts, "session.disable_cpu_ep_fallback", "1"));
        const char * neg_keys[]   = { "SPACEMIT_EP_IMPL_BACKEND", "SPACEMIT_EP_INTRA_THREAD_NUM",
                                      "SPACEMIT_EP_DISABLE_OP_TYPE_FILTER" };
        const char * neg_values[] = { "default", "1", "Resize" };
        CheckApi(
            api.SessionOptionsAppendExecutionProvider_V2(neg_opts, env, &spacemit_device, 1, neg_keys, neg_values, 3));
        OrtSession * neg_session = nullptr;
        OrtStatus *  neg_status =
            api.CreateSessionFromArray(env, model_bytes.data(), model_bytes.size(), neg_opts, &neg_session);
        if (neg_session) {
            api.ReleaseSession(neg_session);
        }
        EXPECT_NE(neg_status, nullptr) << "Expected CPU fallback rejection when Resize is disabled on Default EP";
        if (neg_status) {
            api.ReleaseStatus(neg_status);
        }
    }
}

}  // namespace
}  // namespace onnxruntime::spacemit
