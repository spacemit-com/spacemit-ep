# SpacemiT-EP 开发指南

新贡献者先阅读[公开贡献入口](../CONTRIBUTING.md)与[详细贡献指南](CONTRIBUTING.md)，了解分支、PR、代码风格和提交要求。
[架构文档](architecture.md)说明源码模块、公共接口和依赖边界。
从发布包运行模型或接入应用，见[产品首页](../README.md)和[发布包使用说明](Release_README.md)。

## 选择开发入口

| 要改的行为 | 从哪里开始 | 怎样确认 |
| --- | --- | --- |
| Session 选项、分区和执行器副本 | [选项解析](../src/frontend/onnxruntime/spacemit_provider_factory_creator.cc)、[ORT 回调](../src/frontend/onnxruntime/spacemit_ep.cc) | 用 framework 单测检查默认值、覆盖顺序与错误输入，再核对实际 EP 分区。 |
| Default 的形状推导、布局、缓存或重绑 | [执行器生命周期](architecture.md#default-执行与内存规划)、[Item 与 dispatch](operator_development_guide.md#itemdispatch-与-kernel-的职责) | 在同一副本上依次执行多帧，检查历史恢复和未命中重绑。见[动态形状验证](#验证-default-动态形状)。 |
| 新算子或已有算子的支持范围 | [算子开发指南](operator_development_guide.md)、[后端支持表](supported_operators.md) | 从共享准入追到实际 kernel，验证成功、拒绝和需要物化的路径。 |
| Default 与 TileCompiler 共用的整算子 | [共享状态](tile_compiler/operator_call.md#default-与-tilecompiler-共用的状态) | 分别检查 Default 重绑、contrib 直接调用和 TileCompiler 的 Prepare/Forward。 |
| 扩展核 ABI 或生成代码 | [内核接口](okf-helper/references/INDEX.md)、[TileCompiler 调用约定](tile_compiler/spe_kernel.md) | 核对注册、lowering、EmitC、工作区与实际链接的实现，在相应目标上验证尾块和 stride。 |

## 源码构建

### 前提条件

- CMake 3.30 或更高版本。EP 主代码使用 C++17，CINN 组件要求 C++20，因此完整源码构建需支持 C++20 的 GCC 或 Clang。
- Linux 主机需提供 Git、C/C++ 编译器、构建工具（例如 Ninja 或 Make）、Python 3 和解压工具。`scripts/build.sh` 默认构建 Python wheel，需要 `setuptools` 与 `wheel`。公共 CI 使用 Ubuntu 24.04、Python 3.12，并由 [Build EP action](../.github/actions/build-ep/action.yml) 固定相关工具版本。
- ONNX Runtime SDK 的默认版本为 `1.31.1+spacemit.a0`，可通过 `ONNXRUNTIME_INSTALL_DIR` 覆盖。
- 使用包含匹配编译器和 sysroot 的 SpacemiT RISC-V 交叉工具链，例如 `spacemit-toolchain-linux-glibc-x86_64-v1.2.4`。

### 构建

构建时，CMake 按目标平台下载并校验 [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6)。
x86_64 主工程和 RISC-V 子工程分别选择对应的包，OpenHarmony 使用独立的 musl 版本。
本地开发可传 `-DSPINE_RUNTIME_SOURCE_DIR=/path/to/spine-runtime`，从已初始化子模块的独立源码树构建共享库。
两种方式都只用于构建。安装和部署时需另外提供 SpeRT，见[发布包使用说明](Release_README.md#包形态与目录)。

EP 使用预编译或已安装的 ONNX Runtime SDK。
未设置 `ONNXRUNTIME_INSTALL_DIR` 时，CMake 会按目标平台自动从 `cmake/deps.txt` 下载对应架构的
预编译 SDK（`rv64`、`rv64-ohos`、`x86_64`）。如需使用本地自定义 SDK，可将 `ONNXRUNTIME_INSTALL_DIR`
指向包含 `include` 和 `lib` 的安装目录（支持发行包的平铺头文件及 CMake install 的 `include/onnxruntime` 目录，无需 pkg-config）。
以下命令均从仓库根目录执行。公开贡献者可以直接从 GitHub 克隆或 fork，无需全量递归初始化子模块；可选 `spine-mlir` 指向内部 GitLab 源，需要额外授权。Default 和 TileCompiler 的常规构建无需该子模块。

```bash
git clone https://github.com/spacemit-com/spacemit-ep.git
cd spacemit-ep
```

从 [SpacemiT 工具链发布页](https://github.com/spacemit-com/toolchain/releases) 获取匹配的工具链（示例为 v1.2.4 Linux glibc），将 `TOOLCHAIN_ROOT` 设为解压后的工具链根目录，然后初始化固定的公开 kernel 子模块。
如果之前从 GitLab 初始化过 `spine-kernel`，先运行 `git submodule sync -- thirdparty/spine-kernel`，将本地子模块的远端地址更新为 GitHub 地址。

```bash
git submodule update --init -- thirdparty/spine-kernel
```

公共网络构建时建议显式使用 `-DSPACEMIT_EP_DEPS_SOURCE=UPSTREAM -DSPINE_KERNEL_DEPS_SOURCE=UPSTREAM`，与 GitHub Actions 使用的外部下载源一致，不需要内部 Nexus。下面示例中的平台和构建选项可按需要调整：

#### RISC-V 64 交叉编译

```bash
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
bash scripts/build.sh riscv64 Release --release \
    -DSPACEMIT_EP_DEPS_SOURCE=UPSTREAM -DSPINE_KERNEL_DEPS_SOURCE=UPSTREAM
```

#### 本地 x86 构建（调试用）

RISC-V 工具链用于构建 EPC 交叉编译所需的运行库。

```bash
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
bash scripts/build.sh x86_64 Debug \
    -DSPACEMIT_EP_DEPS_SOURCE=UPSTREAM -DSPINE_KERNEL_DEPS_SOURCE=UPSTREAM
```

#### RISC-V 64 Clang 交叉编译

```bash
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
bash scripts/build.sh riscv64.clang Release --release
```

#### RISC-V 64 OpenHarmony 交叉编译

将 `OHOS_TOOLCHAIN_ROOT` 设为 OpenHarmony 工具链根目录。

```bash
export RISCV_OHOS_ROOT_PATH="$OHOS_TOOLCHAIN_ROOT"
bash scripts/build.sh riscv64.ohos Release --release
```

#### 使用本地 ONNX Runtime SDK（可选）

如需覆盖默认下载的预编译 SDK，可在构建前设置 `ONNXRUNTIME_INSTALL_DIR` 或传入 `-DONNXRUNTIME_INSTALL_DIR=<SDK prefix>`：

```bash
export ONNXRUNTIME_INSTALL_DIR="$ORT_SDK_ROOT"
bash scripts/build.sh riscv64 Release --release
```

统一构建入口格式：

```text
bash scripts/build.sh <riscv64|x86_64|riscv64.clang|riscv64.ohos> <Release|Debug|RelWithDebInfo|MinSizeRel> [--release] [--with-spine-mlir] [extra_cmake_args...]
```

`--with-spine-mlir` 启用 spine_mlir 后端（等价 `-DSPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON`），
仅 x86_64 宿主构建有效；riscv64 交叉构建会忽略并提示。启用时必须提供预编译
LLVM/MLIR 工具链路径（`SPINE_MLIR_LLVM_DIR` 环境变量或 `-DSPINE_MLIR_LLVM_DIR=<dir>`），
且需已初始化 `thirdparty/spine-mlir` 子模块；缺失时脚本会在配置前报错。

MLIR 后端从 executor 的目标架构解析规范名称，向 `spine-graph-opt` 的编译和能力探测
传入 `-mtarget=<target>`。`SPERT_BACKEND` 的 `spacemit-k1`、
`spacemit-k3`、`spacemit-k3-x100` 分别选择 A60、A100、X100；llc 使用匹配的 CPU
和矩阵指令特性，EPC 元数据记录同一目标。所用 spine-mlir 工具须支持该选项；
工具路径仍可通过 `SPACEMIT_EP_MLIR_GRAPH_OPT` 指定。
固定的 spine-mlir 版本提供 reference Graph 流水线，默认使用 `ref`。
`SPACEMIT_EP_MLIR_PIPELINE=base` 保留完整优化流水线入口，需配合提供
`--spine-graph-e2e-pipeline` 的编译器。

`Release` 是编译配置，`--release` 选择发布构建选项。需要优化构建并运行单测时，使用
`bash scripts/build.sh riscv64 Release`。加 `--release` 会关闭测试、benchmark、I/O 张量导出和内核调试 Profile。
两种方式均默认构建工具、示例和 Python 包。可追加 CMake 参数覆盖脚本设置。
构建目录为 `build/<平台目录>/<config>`，平台目录依次为 `rv64`、`x86_64`、
`rv64-clang` 或 `rv64-ohos`，可用 `SPACEMIT_EP_BUILD_ROOT` 指定构建根目录。

默认安装目录为 `build/<平台目录>/<config>/installed`，可用 `SPACEMIT_EP_INSTALL_DIR` 覆盖。
构建完成后直接打包（未显式设置 `ONNXRUNTIME_INSTALL_DIR` 时自动复用本次构建记录的 SDK）：

```bash
bash scripts/release-package-spacemit-ort.sh riscv64 Release
```

发布包包含 SDK 头文件、EP/ORT 库、示例和 Python wheel；仅当输入 ORT SDK 带有 perf 工具时，
才会将它复制到发布包的 `bin/`。发布包中的 `libspacemit_core.so` 动态链接外部 `libspert.so.1`。

发布包包含本仓库构建的 [onnx_test_runner](tools/onnx_test_runner/README.md)，
只依赖 ORT 公共 SDK 和 ONNX/protobuf，支持 CPU 或标准 plugin EP 精度测试，不使用 ORT 内部测试源码。
`-c` 控制同一 Session 的数据集并发，`-r` 在串行和并发模式下均生效；任一数据集失败时返回非零退出码。

### 更新运行库和生成产物

- 修改 Default 与 [contrib 整算子](../src/contrib_ops/) 之间的 C++ 接口时，配套重编并部署
  `libonnxruntime_ep_spacemit.so` 与 `libspacemit_core.so`。例如 Default 按值保存的 Context
  在 core 中填充，双方必须使用相同的结构定义。运行前核对动态库的实际加载路径。
- 修改生成代码使用的 kernel ABI 时，同时更新编译机的 `ccpkg` 和目标机的 core。
  含旧 `spekernel_ext` Softmax 或 LogSoftmax 调用的 JIT 代码要重新生成，相关 EPC bundle 需重新导出。
  公共 `spekernel` 的同名入口保留原接口。详见[内核调用约定](tile_compiler/spe_kernel.md)。
- 依赖子模块修复时，核对父仓记录的版本和子模块工作区。仅在本地修改的内核不会随父仓提交交付。
  下面的前两条命令分别显示父仓提交记录和子模块实际检出的提交，第三条检查未提交的文件。

```bash
git ls-tree HEAD thirdparty/spine-kernel
git -C thirdparty/spine-kernel rev-parse HEAD
git -C thirdparty/spine-kernel status --short
```

## CMake 构建选项

下表列出直接配置 [CMake](../CMakeLists.txt) 的默认值。
[`scripts/build.sh`](../scripts/build.sh) 在开发构建中会显式打开测试和 benchmark。

| 选项 | 默认值 | 说明 |
|------|--------|------|
| `SPACEMIT_EP_BUILD_SAMPLES` | `ON` | 构建示例程序 |
| `SPACEMIT_EP_BUILD_TESTS` | `OFF` | 构建单元测试 |
| `SPACEMIT_EP_BUILD_BENCHMARKS` | `OFF` | 构建性能测试 |
| `SPACEMIT_EP_BUILD_PYTHON` | `OFF` | 构建 Python 包 |
| `SPACEMIT_EP_BUILD_EPC_PYTHON` | 跟随 `SPACEMIT_EP_BUILD_PYTHON` | 构建独立 EPC Python wheel |
| `SPACEMIT_EP_BUILD_TOOLS` | `OFF` | 构建工具 |
| `SPACEMIT_EP_BUILD_DUMP_IO_TENSOR` | `ON` | 启用 IO 张量导出功能 |
| `SPACEMIT_EP_KERNEL_DEBUG_PROFILE` | `ON` | 启用内核调试 Profile |
| `SPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL` | `OFF` | 启用详细 Profile |
| `SPACEMIT_EP_BUILD_WITH_SPINE_MLIR` | `OFF` | 在 x86 主机构建中启用可选 MLIR 后端 |
| `SPACEMIT_EP_DEPS_SOURCE` | `AUTO` | 依赖下载源：`AUTO`（Nexus 优先自动回退外部源）、`NEXUS`（仅使用 Nexus）、`UPSTREAM`（仅使用外部源） |

主项目固定构建 CINN 编译器、ONNX Runtime EP 和独立 EPC runtime，配置时自动获取匹配的预编译 ORT SDK（或使用 `ONNXRUNTIME_INSTALL_DIR` 覆盖）。
x86 构建还需要 RISC-V 工具链，用于编译器运行库包；设备库由内部 `cmake/spine_ccpkg_runtime` 子工程构建，不引入设备 ORT/ONNX/CINN。
Python wheel 仍由 `SPACEMIT_EP_BUILD_PYTHON` 和 `SPACEMIT_EP_BUILD_EPC_PYTHON` 分别控制。
共享库 target 定义位于 `src/CMakeLists.txt`，产物为 `libonnxruntime_ep_spacemit.so`。

## 外部依赖

`spine-kernel` 和可选的 `spine-mlir` 通过 Git 子模块管理。预编译 SpeRT、ONNX Runtime SDK 及第三方源码依赖通过 `cmake/deps.txt` + FetchContent/ExternalProject 管理。

`cmake/deps.txt` 采用 `name;url1|url2;sha1` 三列格式，全部条目均在第二列通过 `|` 同时提供内网 Nexus（在前）与外部源（在后）链接。默认 `SPACEMIT_EP_DEPS_SOURCE=AUTO` 会按序自动回退；内网构建可显式传入 `-DSPACEMIT_EP_DEPS_SOURCE=NEXUS` 仅从 Nexus 拉取，外网环境可传入 `-DSPACEMIT_EP_DEPS_SOURCE=UPSTREAM` 仅从外部源拉取。

### 更新子模块版本

将某个子模块切换到新的 commit / tag / branch。先将 `SUBMODULE_REVISION` 设置为目标版本，
以下以 `spine-kernel` 为例：

```bash
SUBMODULE_PATH=thirdparty/spine-kernel
git -C "$SUBMODULE_PATH" fetch
git -C "$SUBMODULE_PATH" checkout "$SUBMODULE_REVISION"
git add "$SUBMODULE_PATH"
pre-commit run && git commit -m "Update $SUBMODULE_PATH to $SUBMODULE_REVISION"
```

升级 SpeRT 时同步更新 `cmake/deps.txt` 中三个目标包的下载地址和校验值。

关键依赖：

| 依赖 | 版本 | 来源 | 说明 |
|------|------|------|------|
| **onnxruntime** | 1.31.1+spacemit.a0 | FetchContent | 预编译 ONNX Runtime SDK（`cmake/deps.txt`） |
| **spine-kernel** | `main` 分支上锁定的提交 | [GitHub 子模块](https://github.com/spacemit-com/spine-kernel) | SpacemiT 高性能 RVV 内核库 |
| **spine-runtime** | 0.7.6 | FetchContent | 执行运行时及架构信息，部署时由系统或外部安装提供 |
| fmt | 11.2.0 | FetchContent | 格式化库 |
| abseil-cpp | 20250512.0 | FetchContent | Google 基础库 |
| googletest | 1.17.0 | FetchContent | 单元测试框架 |
| google_benchmark | 1.8.5 | FetchContent | 性能测试框架 |
| Microsoft GSL | 4.0.0 | FetchContent | C++ 指导支持库 |
| safeint | 3.0.28 | FetchContent | 安全整数运算 |
| protobuf | 21.12 | FetchContent | 序列化库 |
| ONNX | 1.20.1 | FetchContent | ONNX 模型格式 |

## 测试

从仓库根目录运行以下命令。先按[源码构建](#源码构建)生成启用测试的主机构建树。
示例采用 x86 Debug，使用现有构建时将 `BUILD_DIR` 设为实际目录。
更改了共享前端或 kernel 时，按影响范围补充相应的后端或目标架构测试。

### 验证 Default 动态形状

```bash
BUILD_DIR="${SPACEMIT_EP_BUILD_ROOT:-build}/x86_64/Debug"
cmake --build "$BUILD_DIR" --target spacemit_ep_test_backend_default
default_test="$BUILD_DIR/test/backend/default/spacemit_ep_test_backend_default"
cases='DefaultPartition.*:DefaultExecutionStages.*:DefaultShapeCache.*:RuntimeMemoryPlan.*:OperatorReshapeShapeDerived.*'
"$default_test" --gtest_filter="$cases" --gtest_list_tests
"$default_test" --gtest_filter="$cases"
```

| 用例组 | 要验证的行为 |
| --- | --- |
| [DefaultPartition](../test/backend/default/runtime/executor_lifecycle_test.cc) | 编译返回时所有副本共享常量。静态副本已有输出形状和存储，动态副本能在失败后恢复而不重复打包。 |
| [DefaultShapeCache](../test/backend/default/runtime/executor_lifecycle_test.cc) | 第二个输入变化也要换计划。验证 LRU、扩容后旧签名的地址、相同输出宽度下的不同 padding 和独立的共享算子状态。 |
| [DefaultExecutionStages](../test/backend/default/runtime/executor_lifecycle_test.cc) | 检查深度优先分支顺序、共享直接前驱的同层执行、多输入汇合、同层存储隔离、动态形状、重复输出重绑和协作算子异常退出。 |
| [RuntimeMemoryPlan](../test/backend/default/runtime/runtime_memory_plan_test.cc) | 检查单 Arena 离线多策略排布、高水位几何扩容、拓扑身份校验、零字节与溢出边界。 |
| [OperatorReshapeShapeDerived](../test/backend/default/operator/tensor/data_movement_test.cc) | 在地址和形状相同时只改形状向量的值，检查输出元数据。非法目标应使本次形状准备失败，后续合法请求应能重建。 |

**每组请求复用同一个 Session。** 选一个接受动态维的模型，用下列 Provider Options 分别创建两个 Session。
把每个分区的副本数固定为 1，避免连续请求分散到不同副本。

```python
options = {
    "SPACEMIT_EP_IMPL_BACKEND": "default",
    "SPACEMIT_EP_INTER_THREAD_NUM": "1",
    "SPACEMIT_SHAPE_BUCKET_SIZE": "2",  # 对照组设为 "1"
}
```

按 `169 → 26 → 169` 改变同一个动态维，保持其他控制量一致。两组使用相同的输入序列。
每帧换一组实际数据和 I/O 地址，核对输出 shape、dtype 和数值。容量 1 在第三帧重新绑定，
容量 2 在第三帧恢复历史计划。若模型被切成多个分区，分别按每个分区实际收到的输入签名判断。

- ORT 通过 [Provider Options](configuration_reference.md#常用-provider-options) 解析容量。
  直接构造 Default 执行器的 C++ 单测通过 `SpineDefaultExecutorOptions::shape_bucket_size` 设置容量，
  跳过 Provider 的环境解析。
- 若需证明实际调用次数，运行 `DefaultShapeCache.EvictionRestoresAliasesWorkspacesAndSamePadding`，
  在 `CreateUnaryDispatch`、`SpineUnaryDispatch::ReDispatch`、`RuntimeMemoryPlan::Build` 和 `Apply` 处计数。
  按[容量 2 的七帧序列](architecture.md#动态形状缓存)，Neg 的创建和几何绑定应为 2 次与 4 次，
  整图的位置构建和应用应为 4 次与 6 次。连续复用当前计划时这四处都不会执行。
- 记录切换开销时分开统计分区编译、首次形状准备、沿用、历史恢复和未命中重绑。比较内存时固定输入顺序、线程和副本数，
  分开记录活动计划的中间块需求、执行器保留的工作区以及进程 RSS。

### 验证共享算子和扩展核

从上一节的 `BUILD_DIR` 中选择受影响的目标。以下示例覆盖共享计划及工作区、优化器前后端规约、扩展 Softmax 的两种布局、
LogSoftmax 以及 Reduce 的连续单列和尾部。

```bash
cmake --build "$BUILD_DIR" --target spacemit_ep_test_contrib_ops spacemit_ep_test_optimizer \
    spacemit_ep_test_spine_kernel_ext
"$BUILD_DIR/test/contrib_ops/spacemit_ep_test_contrib_ops" --gtest_filter='Shared*Workspace.*:SharedGridSample.*'
"$BUILD_DIR/test/optimizer/spacemit_ep_test_optimizer" \
    --gtest_filter='OptimizerCanonicalization.*:OptimizerPatternFusion.*'
"$BUILD_DIR/test/spine_kernel_ext/spacemit_ep_test_spine_kernel_ext" \
    --gtest_filter='SoftmaxExtensionTest.*:LogSoftmaxTest.*:SoftmaxWorkspaceTest.*:SpeReduceAllTest.*:SpeReduceQuantized.*'
```

### 目标设备与整模型

没有内部板卡或 NFS Modelzoo 权限的外部开发者，可先运行上述本地测试和[公开最小模型](quick_start.md)，提交实际运行结果并明确缺失的真机验证。整模型 CI 和内部资源的访问安排见[维护者 CI 指南](ci_test.md)。QEMU 用于功能验证，不作为 K1/K3 的性能依据。

交叉编译用 `bash scripts/build.sh riscv64 Release`。将本次构建的测试和依赖库部署到目标设备，确认无干扰负载后，在设备上运行选定的用例。
例如核对 IME2 INT8 MatMul 的单面板行补偿时，将 `DEVICE_TEST_DIR` 设为目标端测试程序所在目录。

```bash
matmul_cases='PitchedLayoutContract.MatMulBroadcastTransposesAndKBlockTails'
matmul_cases+=':OperatorMatmulRank.AsymmetricConstantGemmAppliesRowCorrectionAndColumnBiasBeforeRounding'
"$DEVICE_TEST_DIR/spacemit_ep_test_backend_default" --gtest_filter="$matmul_cases"
```

Default 原生路径可用 [onnx_test_runner](tools/onnx_test_runner/README.md) 对照独立参考，
确认实际分区、后端和输出。TileCompiler 的 JIT 用于单测，整模型验证通过 `epc_cli` 导出静态 AOT EPC，
再用目标端 [epc_test_runner](tools/README.md) 和带参考输出的数据集验证。分别报告构建、运行、
数值和性能结果。无参考的执行只证明模型可运行。

要列出整算子 benchmark，构建时启用 `SPACEMIT_EP_BUILD_BENCHMARKS=ON`，
并将 `DEVICE_BENCHMARK_DIR` 设为目标端程序所在目录。

```bash
"$DEVICE_BENCHMARK_DIR/spacemit_contrib_perf_test" --benchmark_list_tests
```

[测试目录与架构约束](testing/README.md) ·
[模型和 golden 数据](modelzoo_management.md) · [构建与板端验证](../.agents/skills/build-verify/SKILL.md)

## 提交前检查

编辑器配置由 [.editorconfig](../.editorconfig) 提供。
按[贡献指南](CONTRIBUTING.md#提交与-pr-检查)安装 pre-commit 和 Git hook。
提交前对暂存改动执行 `pre-commit run`，检查工具和作用范围见
[.pre-commit-config.yaml](../.pre-commit-config.yaml)。
