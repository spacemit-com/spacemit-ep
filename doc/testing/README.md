# 测试目录结构

[Agent 工作流验证与回放](agent_workflow.md)覆盖工作流检查、OKF 知识包、决策权限和行为场景，单独执行，无需构建 EP。

所有 EP 测试和基准由 `test/CMakeLists.txt` 统一管理，生产库目录不注册测试。
正确性测试需启用 `SPACEMIT_EP_BUILD_TESTS=ON`，基准测试独立受 `SPACEMIT_EP_BUILD_BENCHMARKS=ON` 控制，
可选的整模型 ONNX E2E CTest 用例受 `SPACEMIT_EP_ENABLE_E2E_TESTS=ON` 控制（默认关闭）。

```text
test/
  ci_test/                       整模型 CI 与报告
  common/                        共享图构建器与测试辅助
  framework/                     EP 框架核心类型、分区算法与 ORT 图导入
  plugin/                        公共头文件命名空间编译期校验（随 framework 构建）
  python/                        onnxruntime_ep_spacemit Python 包单元测试
  optimizer/                     共享 PIR 前端优化器、QDQ/模式融合、规范化与符号形状
  backend/
    default/
      runtime/                   单 Arena 内存规划、执行器生命周期/缓存与行距布局契约
      operator/                  按算子族分组的纯 C++ 独立参考数值测试
        attention/ convolution/ matmul/ normalization/ pointwise/
        pooling/ quantization/ reduction/ recurrent/ tensor/
  contrib_ops/                   直接调用整算子的工作区与数值正确性
  spine_kernel_ext/              统一的 Scalar / RVV / IME2 扩展核正确性测试
  e2e_models/                    基于真实 ONNX 模型的 AOT EPC / Default 端到端测试框架
  benchmark/
    contrib_ops/                 整算子延迟（含数值校验）
    spine_kernel_ext/            内核延迟（RVV/IME2 构建）
  agent_workflow/                Agent 工作流与 OCR 规则回归测试
```

## 测试目标与 CTest 分层

| 目标 | `test/` 下的源码目录 | 验证范围 |
|---|---|---|
| `spacemit_ep_test_framework` | `framework/` + `plugin/` | 核心类型、EP 分区算法、ORT 图导入与公共头文件隔离（`spacemit_plugin_header_check`） |
| `spacemit_ep_test_optimizer` | `optimizer/` | 共享 PIR 前端优化：卷积/MatMul 特化、QDQ 融合、模式融合、规范化与符号形状 |
| `spacemit_ep_test_backend_default` | `backend/default/` | Default 运行时内存规划、形状缓存、行距契约与全算子族纯 C++ 独立参考数值测试 |
| `spacemit_ep_test_contrib_ops` | `contrib_ops/` | Attention/Rotary/GridSample 工作区规划、准备、数值计算与死亡测试 |
| `spacemit_ep_test_spine_kernel_ext` | `spine_kernel_ext/` | 统一单二进制覆盖 Scalar / RVV / IME2 扩展核与产物选择器（运行时检测 IME2/VLEN） |
| `e2e_models`（Python） | `e2e_models/` | 策展真实 ONNX 模型的 TileCompiler AOT EPC + 独立 runner + Default EP 端到端校验 |
| `spacemit_contrib*_perf_test` | `benchmark/contrib_ops/` | 整算子先通过参考值校验再计时 |
| `spacemit_spekernel_ext*_perf_test` | `benchmark/spine_kernel_ext/` | RVV/IME2 内核基准测试 |

### RV64 可选内核构建验证

使用 Linux RV64 工具链时，分别验证默认配置、仅传 `-DSPINE_KERNEL_ENABLE_RVV=OFF` 和同时关闭 RVV、IME1、IME2 的配置。
仅关闭 RVV 时，依赖 RVV 内核的 IME2 也随之停用，IME1 仍由原选项和工具链能力决定。重新启用 RVV 后恢复原有的 IME2 选项。
每种配置构建 `onnxruntime_ep_spacemit` 和 `spine_ccpkg`，核对 `ccpkg/lib/riscv64/target.txt` 的能力，并在目标机或 QEMU 上用配套的 core 加载插件。
Linux RV64 的插件与 core 在链接时检查未解析符号。Default 中引用 RVV 内核使用 `SPINE_OPERATOR_IMPL_HAS_RVV`，仅凭编译器定义的 `__riscv_v` 无法判断内核是否编入 core。

### Fast / Full / E2E 分层约定

所有 C++ 单元测试统一采用互斥的 GTest 命名分层：
- **Fast 层**（`ctest -L fast`）：使用 `--gtest_filter='-Full/*:*_Full'`，注册标签 `LABELS "fast;full"`，面向每次 PR 的秒级快速门禁；
- **Extended 层**（`ctest -L full` 额外运行）：使用 `--gtest_filter='Full/*:*_Full'`，注册标签 `LABELS "full"`，覆盖大矩阵、多维/跨秩网格与死亡测试；
- **E2E 模型层**（`ctest -L e2e`）：需同时配置 `-DSPACEMIT_EP_ENABLE_E2E_TESTS=ON -DSPACEMIT_EP_BUILD_TOOLS=ON`（校验独立 `epc_model_runner` 还需 `SPACEMIT_EP_BUILD_SAMPLES=ON`），通过 `test/e2e_models/run_e2e_tests.py` 运行策展 ONNX 模型（支持从 `spacemit-com/spacemit-ep-test-assets` / Nexus 镜像缓存下载或 `--assets-dir` 离线模型库，支持 `--mode compile|run|all` 拆分 x86 交叉编译与 RISC-V 真机执行）。

CTest 注册项如下：

| CTest 名称 | 标签 | 说明 |
|---|---|---|
| `framework.spacemit_ep` | `fast;full` | EP 框架核心类型、分区与 ORT 导入 |
| `optimizer.spacemit_ep` | `fast;full` | 共享前端优化器与符号形状 |
| `backend.default.fast` / `backend.default.extended` | `fast;full` / `full` | Default 运行时与算子快速 / 扩展集 |
| `contrib_ops.fast` / `contrib_ops.extended` | `fast;full` / `full` | Contrib 算子快速集 / 死亡测试扩展集 |
| `spine_kernel_ext.fast` / `spine_kernel_ext.extended` | `fast;full` / `full` | 扩展核快速集 / 大矩阵扩展集 |
| `python.onnxruntime_ep_spacemit` | `fast;full` | `onnxruntime_ep_spacemit` Python 包单测（标准库离线用例 + 安装 ORT 时的真实 `SessionOptions` 用例） |
| `e2e_models.unit_tests` | `fast;full` | `test/e2e_models/` 框架自身离线单测（仅依赖 Python 标准库） |
| `e2e_models.fast` / `e2e_models.full` | `e2e` | 可选（需 `SPACEMIT_EP_ENABLE_E2E_TESTS=ON` 且 `SPACEMIT_EP_BUILD_TOOLS=ON`）：真实 ONNX 模型端到端验证 |

```sh
# 构建全部测试目标
cmake --build build/x86_64/Release --target \
  spacemit_ep_test_framework spacemit_ep_test_optimizer \
  spacemit_ep_test_backend_default spacemit_ep_test_contrib_ops \
  spacemit_ep_test_spine_kernel_ext -j

# 按分层运行 CTest
ctest --test-dir build/x86_64/Release -L fast --output-on-failure
ctest --test-dir build/x86_64/Release -L full --output-on-failure

# 定向运行单个二进制与用例
build/x86_64/Release/test/framework/spacemit_ep_test_framework --gtest_filter='CoreTypesTest.*'
build/x86_64/Release/test/optimizer/spacemit_ep_test_optimizer --gtest_filter='OptimizerQdq.*'
build/x86_64/Release/test/backend/default/spacemit_ep_test_backend_default --gtest_filter='*OperatorConv*'
build/x86_64/Release/test/spine_kernel_ext/spacemit_ep_test_spine_kernel_ext --gtest_filter='Pointwise2D*'
```

用 `--gtest_list_tests` 列举用例，用 `--gtest_output=json:<output-path>` 保存结果，并可用 `python3 scripts/check_gtest_results.py <dir>` 汇总校验。
二进制文件在构建根目录下的相对路径与源码目录一致，无需安装测试程序。

在 K1/K3 上运行前，重新构建并部署 RISC-V 产物。
也可直接用 [`scripts/package_unit_tests.sh`](../../scripts/package_unit_tests.sh) 将 5 个 C++ 测试二进制与运行时库打包为自包含归档，
再用 [`scripts/run_unit_tests.sh`](../../scripts/run_unit_tests.sh) 在 `x86_64` 或 K3 上按 `fast` / `full` 分层离线执行（GitHub Actions CI 采用同一套脚本，详见 [CI 测试指南](../ci_test.md#github-actions-单元测试流水线)）。
部署见 [build-verify](../../.agents/skills/build-verify/SKILL.md)，整模型 E2E 资产与拆分命令见 [`test/e2e_models/README.md`](../../test/e2e_models/README.md)，延迟测试命令见[扩展算子基准](contrib_benchmarks.md)。

<a id="default-rank-and-attention"></a>

### Default 高秩形状与协作调度

构建 `spacemit_ep_test_backend_default` 后，可用如下过滤器定向验证高秩 Reshape 与 Attention 协作调度边界：

```sh
build/x86_64/Release/test/backend/default/spacemit_ep_test_backend_default \
  --gtest_filter='OperatorReshapeShapeDerived.*Rank16*:OperatorAttentionSchedule.*'
```

| 用例与源码 | 直接验证的行为 | 结论边界 |
|---|---|---|
| [`PreservesTrailingAxesThroughRank16`](../../test/backend/default/operator/tensor/data_movement_test.cc) | 运行时指定秩 10 至 16 的目标形状，末两轴为 2、3。逐项核对 shape、dtype 和输出字节 | 验证这条 Reshape 导入与执行路径，其他算子仍按各自约束判定 |
| `RejectsRuntimeTargetBeyondRank16BeforeImport` | 长度 17 的运行时目标向量在 `IsDefaultNodeSupported` 被拒绝 | 不推断分区后可以自动回退 CPU |
| [`CooperatesOnlyWhenShardedKvFitsPerWorker`](../../test/backend/default/operator/attention/attention_test.cc) | 3 个逻辑任务、序列长 145、Dq 11、Dv 19，在 20 KiB 预算下核对协作计划和参考输出 | 重绑至 128 KiB 或 1 KiB 检查恢复独立计划。这两次只断言计划名 |
| `CooperativeTilesCanShareOnePhysicalWorker_Full` | 两个逻辑任务共用一个物理工作线程，核对同步完成和输出（Extended 层） | 验证该网格的执行进展，不能据此推断目标机加速 |

运行 `spacemit_ep_test_contrib_ops --gtest_filter=SharedAttentionWorkspace.CooperativeValuePackingPreservesHeadOrderAndTail`
统计实际全宽打包调用，检查单个物理工作线程承载四个逻辑任务、面板数达到或超过任务数、序列尾行、面板补零及输出保护区。
全宽分支需要 K3 IME2。该用例在 Dv=160 时最大分片仍能放入暂存，Dv=161 时仅部分任务能放下，必须统一回退。

确认过滤器实际命中用例。若要证明[协作计算](../tile_compiler/operator_call.md#default-attention-schedule)确实执行，
在 `attention_impl.cc` 的 `Cooperative` 内记录 QK 和 PV 两处 `worker.sync()` 的到达情况。
按头和查询块核对参与者，包括没有分到输出行的任务。仅看 `DispatchName()` 无法排除运行时回退。

## 覆盖范围

### 1. 框架与优化器（`framework/`、`optimizer/`）
- `framework/` 验证核心类型宽度/形状乘积、图分区启发式与环路防断、ORT 图导入所有权与高秩支持，并在构建期通过 `spacemit_plugin_header_check` 校验公共头文件命名空间隔离。
- `optimizer/` 独立验证共享 PIR 前端优化流水线：卷积/MatMul 特化（含 Conv1D/2D/3D、ConvAdd、DW/GDW、Runtime MatMul）、QDQ 融合与实数输出边界、SE/Attention/SwiGLU/GeGLU 模式融合、池化/LayerNorm/Transpose/CSE 规范化与常量准备上提，以及动态符号形状推导。用例从源图驱动实际流水线并校验可观察图输出。

### 2. Default 后端（`backend/default/`）
- `runtime/` 覆盖单 Arena 离线内存规划与高水位扩容（`runtime_memory_plan_test.cc`）、多副本常量共享/形状缓存 LRU/执行分层与工作区（`executor_lifecycle_test.cc`）以及覆盖各算子族的物理行距与尾部保护契约（`pitched_layout_contract_test.cc`）。
- `runtime/dense_k_blocking_test.cc` 的 `DenseKBlocking.Track1*` 检查显式 `DenseAReuseMode`（`None`/`SharedFull`/`SharedSlab`/`WorkerTile`）与工作区分配不变式、4–8 MiB `None` 私有 2D 候选保留、workspace 上限与有效 L2 驻留双目标 slab 候选、slab 内 M tile 上限、full-M 共享计价、跨 cluster L2、cache 开关/预算与 schedule cache 隔离，并包含多线程协作路径下 `AlgorithmEpilogue::Validate` 非法 clip bounds / 缺失元数据 / 非法残差缩放的 barrier 前确定性抛错负向用例。数值用例以 A100 成本参数选择计划、以 scalar artifact 执行真实常量 MatMul dispatch（idle-tail 压力用例在原生 K3 上启用匹配的硬件 kernel，保留相同多 slab 和空闲尾部 worker；解析参考复杂度为 O(M×N)），覆盖重复执行、FP16 残差、INT8 requant/dequant、转置批次、pitch 及无 context 回退。host 执行证明路径与数值，不代表 K3 TCM 或性能验证。
- `operator/` 按 10 个算子族组织为 13 个测试文件，全部采用**纯 C++ 独立手写数值参考**（不依赖 ONNX Runtime 执行会话），并按 Fast / Extended 分层：
  - **Convolution**（`conv_test.cc`、`conv_transpose_test.cc`）：覆盖 1D/2D/3D 标准卷积（`G=1`）、分组卷积、Depthwise/Grouped-Depthwise 卷积，覆盖 FP32、FP16、静态 INT8、动态 INT8 实数输出（F32/F16）、ConvAdd、DirectConv 尾部与膨胀回归、ConvExpand、DeformConv 以及 ConvTranspose1D/2D/3D。
  - **MatMul**（`matmul_test.cc`）：覆盖常量与运行时 MatMul/Gemm（含向量权重、偏置融合、反量化）、`DynamicQuantizeMatMul`、`MatMulInteger`、`Einsum` 收缩、对齐与尾部维度、广播与跨 K 块非对称零点行补偿。
  - **Pooling**（`pool_test.cc`）：覆盖 1D/2D/3D 局部与全局 Avg/MaxPool（含 `count_include_pad` 与动态空间维度）及 FP32/FP16/INT8。
  - **Pointwise**（`unary_test.cc`、`binary_test.cc`）：覆盖一元算子族（含 Gelu 标准/Microsoft 域、Abs/Clip 扩展与新算子）、二元广播与 PRelu、Mod、Compare、Logical、Bitwise/BitShift、Where、N-ary（Sum/Mean/Max/Min）及 SwiGLU/GeGLU/GLU 门控激活。
  - **Normalization**（`normalization_test.cc`）：覆盖 LayerNorm（含分解融合与后缀几何）、RMSNorm、GroupNorm、InstanceNorm、BatchNorm、Softmax 与 LogSoftmax。
  - **Quantization**（`quantization_test.cc`）：覆盖 QuantizeLinear、DequantizeLinear、DynamicQuantizeLinear 及每张量/每轴编码与中点舍入边界。
  - **Reduction**（`reduction_test.cc`）：覆盖 ReduceSum/Mean/Max/L2、量化归约、融合 ReduceMean 以及 ArgMax/ArgMin（含标量边界）。
  - **Tensor**（`data_movement_test.cc`、`indexing_spatial_test.cc`）：覆盖 Cast（含扩展类型与 Bool 回归）、Slice、Split、Concat、Transpose、Reshape（含高秩与动态形状表达式）、Pad、ConstantOfShape、DepthToSpace、Gather、GatherElements、GridSample 与 Resize（1D/2D/3D）。
  - **Attention / Contrib / Recurrent**（`attention_test.cc`、`lstm_test.cc`）：覆盖融合多头 Attention（含动态符号形状与协作调度）、RotaryEmbedding、SEModule（含 INT8）、YoloDecode 以及单/双向与动态量化 LSTM。

浮点比较遵循 `abs(actual - expected) <= atol + rtol * abs(expected)`（FP32 Conv `1e-5/1e-4`、逐元素 `2e-5/2e-5`、FP16 `2e-3/2e-3`）。
量化 Conv 保留 ONNX 参考语义（中点取偶舍入后加输出零点），按 [HP 尾处理约定](../tile_compiler/qdq_representation.md)允许 ±1 量化码差异。
公共辅助函数 `GraphBuilder`、`MakeTensor`、`RunGraph` 通过执行器工厂直接构造 `kDefaultImpl` 并带输出边界哨兵保护，不调用生产内核或派发选择器推导参考值。

### 3. 扩展核与整模型 E2E（`spine_kernel_ext/`、`e2e_models/`）
- `spine_kernel_ext/` 合并为统一目标 `spacemit_ep_test_spine_kernel_ext`，直接链接 `spacemit_core`（不再私下重编内核源码），按构建架构启用 `SPACEMIT_SPEKERNEL_TEST_RVV` / `SPACEMIT_SPEKERNEL_TEST_IME2`，并在运行时对 IME2/VLEN128 用例做硬件能力守卫（K1 等无 IME2 硬件自动 `GTEST_SKIP`）。
- `e2e_models/` 以真实 ONNX 模型取代已清退的旧混合执行器 TileCompiler E2E 与 JIT 测试：
  - Fast 层覆盖分析回归 `epc_quantized_bias` 及 `mobilenet_v2_fp16`、`resnet50_int8`、`yolov8n_int8`；
  - Full 层追加 `resnet50_fp16`、`efficientnet_v1_b0_fp16`、`vit_b_16_int8`（全部 6 个真实模型均覆盖 TileCompiler AOT EPC + 独立 runner + Default EP）；
  - 遵循 [统一数值验收口径](../modelzoo_management.md#数值验收口径)（FP16 使用 `cosine >= 0.999`，INT8 使用 `cosine >= 0.99`），单线程保留双上下文并发覆盖，多线程收敛为单上下文。
