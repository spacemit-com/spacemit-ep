# SpacemiT-EP 配置参数参考

## 选择执行后端

在 Provider Options 中设置 `SPACEMIT_EP_IMPL_BACKEND`。EP 实例在创建时确定后端，
同一 Session 的所有分区和执行器副本使用该配置。

| 值 | 用途 |
| --- | --- |
| `default` | 缺省值。共享前端生成 PIR，经目标专化后由 Default 执行器直接执行。 |
| `tile_compiler` | 共享前端生成 PIR，再进行融合分组、分块和代码生成。EPC 编译工具选择此后端。 |
| `mlir` | 可选 MLIR 后端。构建时需要 `SPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON`。 |

`SPACEMIT_EP_IMPL_BACKEND` 只读取 Provider Options。`SPERT_BACKEND` 独立选择 SpeRT
硬件后端。`SPACEMIT_EP_DEBUG_DEFAULT_V2` 和 `SPACEMIT_EP_DISABLE_TILE_COMPILER` 的显式
Provider Option 或非空环境变量会触发迁移错误。此前的 `default_v2` 配置改用 `default`。

ORT 分区使用共享能力表。EP 的 Compile 阶段再按所选后端检查整个分区。所选后端拒绝已分配的节点时，
Session 创建或编译会报错。按模型中实际出现的 ONNX 节点查阅[后端支持表](supported_operators.md)。
[配置解析](../src/frontend/onnxruntime/spacemit_provider_factory_creator.cc) ·
[后端选择](../src/backend/spine_executor_factory.cc)

### 旧后端迁移

`default_legacy` 已移除，显式指定会报错。使用内置算子时改用 `default` 或省略后端选项。
旧后端专用的 `SPACEMIT_EP_DISABLE_PASSES_FILTER`、`SPACEMIT_EP_ENABLE_BLOCKLAYOUT`
和 `SPACEMIT_EP_STAGE_LOG` 已失效，可从配置中删除。

没有执行后端支持旧算子插件。非空的 `SPACEMIT_EP_PLUGIN_LIB` 会在创建 EP 时触发错误。
显式传入空值可覆盖同名环境变量。需要自定义算子时，可参考
[ORT 自定义算子示例](samples/README_CN.md#onnxruntime_custom_op_demo)重新实现和注册。

### 浮点 GELU

Default 和 TileCompiler 对缺省或 `approximate="none"` 的浮点 `Gelu` 使用标准误差函数公式。
`approximate="tanh"` 仍使用模型声明的 tanh 近似。QuickGELU 的环境变量和同名 Provider Option 已移除。
旧 EPC 若在编译时显式选择 QuickGELU，加载后仍沿用该选择。请重新编译这些 EPC 以使用标准 GELU。

## 常用 Provider Options

C++ 和 Python 均把选项作为字符串键值传入。表中注明可读同名环境变量的标量选项，显式 Provider Option
优先。分区过滤列表会合并两种来源。

| 参数 | 缺省值 | 同名环境 | 说明 |
| --- | --- | --- | --- |
| `SPACEMIT_EP_INTRA_THREAD_NUM` | 设备广告的 SpeRT 核数 | — | 每个执行器的 EP worker 数。传入非正值按所选后端核数自动确定，至少为 1。已知核数时，上限为该后端的 SpeRT 核数。 |
| `SPACEMIT_EP_INTER_THREAD_NUM` | 1 | 有 | 每个分区的执行器副本数，解析后限制在 1～4。ORT 设备选项也会提供缺省值，明确设置时请使用 Provider Option。 |
| `SPERT_BACKEND` | 自动 | 有 | 显式目标值为 `spacemit-k1`、`spacemit-k3` 或 `spacemit-k3-x100`。也可在 generic/QEMU 环境选择模拟目标。 |
| `SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE` | `0` | 有 | 设为 `1` 时，Default 和 TileCompiler 的目标专化选择常规 epilogue 及匹配的分块。 |
| `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER` | 空 | 有 | 按 ONNX op type 从 EP 分区候选中排除节点。 |
| `SPACEMIT_EP_DISABLE_OP_NAME_FILTER` | 空 | 有 | 按 ONNX 节点名从 EP 分区候选中排除节点。 |
| `SPACEMIT_EP_INTRA_THREAD_AFFINITY` | 空 | 有 | EP worker 的绑核列表，分号分隔的 CPU 编号，如 `0;2;4;6`。 |
| `SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD` | `0` | — | 设为 `1` 时各执行器副本共享一个 EP 线程池，而不是每副本独立。 |
| `SPACEMIT_EP_USE_TRITON` | `0` | 有 | 仅 Default。Provider Option 优先，创建会话时取值 `0` 或 `1`。`1` 在 K3 A100 优先使用已链接 AOT 包中匹配算子属性、形状和布局的 Triton 实现，接入和支持条件见 [Triton AOT 方案](triton_fallback_plan.md#用-python-接入算子)。库中无匹配内核时使用原生实现。未编入算子库却显式启用时，Default 执行器初始化报错。 |
| `SPACEMIT_EP_TRITON_LIBRARY` | 空 | — | 仅环境变量。Default 首次启用 Triton 时加载由 [triton_cli](triton_fallback_plan.md#triton_cli) 生成的可信本地 `.so` 绝对路径。未指定时使用内置内核。入口未知或签名、调度条件不兼容时初始化失败。替换后重启推理进程。 |
| `SPACEMIT_EP_DENSE_ACCURACY_LEVEL` | `1` | 有 | 稠密计算与 Attention 的精度级别（缺省 `1`）。为 `1` 时，Default / TileCompiler 共享前端的 `AttentionPrecisionPass` 会将 FP32 的 `pd_op.attention` / `pd_op.swin_attention` 通过前后 `pd_op.cast` 转为 FP16 执行；设为 `0` 可保持严格 FP32 Attention。Default 的 FP16 DeformConv 在级别 `1` 下以 FP32 插值，采样值写入 FP16 后做矩阵乘，通道抵消时可能损失低位。级别 `0` 将 X、W、offset 提升到 FP32，完成矩阵乘和偏置后再转回 FP16，增加临时存储和权重开销。FP32 DeformConv 始终用 FP32。 |
| `SPACEMIT_SHAPE_BUCKET_SIZE` | `5` | 有 | 所有后端均解析并校验正整数，Provider Option 优先于环境变量。仅 Default 用它限制每个子图执行器保留的输入签名数，含当前签名。`1` 仅保留当前计划，满时按 LRU 淘汰。见[动态形状缓存](architecture.md#动态形状缓存)。 |
| `SPACEMIT_EP_DISABLE_TLS_RELEASE` | A100 为 `1`，其余 `0` | 有 | 设为 `1` 时禁用 EP 线程本地存储的运行期释放。 |

过滤列表用分号分隔，例如 `Conv;MatMul`。过滤后的节点由 ORT 继续分配。测试
EP 覆盖时可用 `session.disable_cpu_ep_fallback=1` 检查是否仍有节点依赖 CPU EP。
EP worker 数由 Provider Options 控制，ORT SessionOptions 的 intra-op 与 inter-op
设置控制 ORT 自身线程池。[ORT factory](../src/frontend/onnxruntime/spacemit_ep_lib_entry.cc) ·
[分区与执行器配置](../src/frontend/onnxruntime/spacemit_ep.cc)

## TileCompiler 工具链与 EPC

以下 TileCompiler 选项均支持同名环境变量。

| 参数 | 缺省值 | 说明 |
| --- | --- | --- |
| `SPACEMIT_EP_TILE_COMPILER_COMPILE_THREADS` | `0` | 目标编译的主机并行度。0 自动取 `max(1, hardware_concurrency / 4)`，1 串行，大于 1 时受主机并行度限制。运行期 worker 仍由 `SPACEMIT_EP_INTRA_THREAD_NUM` 控制。 |
| `SPACEMIT_EPC_DEVICE_CXX` | 自动 | 设备 C++ 编译器的可执行文件名或路径。**所有后端共用**（TileCompiler 与 spine_mlir 的目标代码装配与链接）。 |
| `SPACEMIT_EPC_DEVICE_MARCH` | 自动 | 目标 ISA 编译参数（`-march`）。**所有后端共用**：TileCompiler 用于 Device Forward 编译，spine_mlir 用于 bundle 链接（缺省 `rv64gcv`，可覆盖）。 |
| `SPACEMIT_EPC_DEVICE_CCPKG_DIR` | 在库附近查找 | 指向包含 `include/` 和 `lib/<arch>/` 的设备开发包（目标 core 库）。**所有后端共用**（TileCompiler 与 spine_mlir、JIT 与 EPC）。安装包中的 `cc_env.sh` 可设置此路径。 |

`SPACEMIT_EPC_DEVICE_CXX` 的旧名 `SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX` 与
更早的 `SPACEMIT_EP_TILE_COMPILER_CXX`、`SPACEMIT_EPC_DEVICE_MARCH` 的旧名
`SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH` 与更早的 `SPACEMIT_EP_TILE_COMPILER_MARCH`、
ccpkg 的旧名 `SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR` 均为兼容别名。
同一优先级的两个名字值冲突时会报错。以空 Provider Option 指定某项时采用默认解析，并遮盖同名环境值。
JIT 中间产物使用 `TMPDIR` 指定的可写目录。

EPC 通过 `epc_cli --model model.onnx --output bundle-dir` 编译。用 CLI 的
`--threads` 和 `--target` 设置线程数和目标架构（`spacemit-k1`、`spacemit-k3` 或 `spacemit-k3-x100`）。`SPACEMIT_EPC_DEVICE_CXX`、`SPACEMIT_EPC_DEVICE_MARCH`、
`SPACEMIT_EPC_DEVICE_CCPKG_DIR` 三个 Provider Option 配置设备工具链，两种后端通用。
`--backend spine_mlir` 采用 MLIR，要求启用 `SPACEMIT_EP_BUILD_WITH_SPINE_MLIR`。安装包内的 MLIR 文本工具位于
`tools/spine_mlir/bin`，后端按自身库位置自动发现；也可用
`SPACEMIT_EP_MLIR_GRAPH_OPT`、`SPACEMIT_EP_MLIR_TRANSLATE`、
`SPACEMIT_EP_MLIR_LLC` 环境变量覆盖（链接编译器用共用的 `SPACEMIT_EPC_DEVICE_CXX`）。
用 `--options 'KEY|VALUE KEY|VALUE'` 可直接传入 Provider Option，也可以用
`--options options.txt` 读取每行一组 `KEY|VALUE` 的文件。两种形式都优先于对应的 CLI 参数，
但 `SPACEMIT_EP_IMPL_BACKEND` 与 `SPACEMIT_EP_EPC_DIR` 由 `--backend` / `--output` 管理，
`SPACEMIT_EP_INTRA_THREAD_NUM` 与 `--threads` 冲突时直接报错：线程网格会烧进 bundle，
部署侧必须与编译期一致。
编译工具通过 `--output` 管理 `SPACEMIT_EP_EPC_DIR` 与导出 sink。生成的 bundle 将运行网格和调试插桩写入产物。
[工具链选择](../src/backend/tile_compiler/spine_tile_compiler_toolchain.cc) ·
[EPC 编译与部署](tile_compiler/spine_epc_runtime.md)

### MLIR 后端环境变量

MLIR 后端的编译缓存与文本工具通过环境变量配置，不进入 Provider Options。

| 环境变量 | 缺省值 | 用途 |
| --- | --- | --- |
| `SPACEMIT_EP_MLIR_CACHE_DIR` | `TMPDIR/spacemit_ep_mlir_modules` | JIT/EPC 中间产物（shim 源码、目标文件、bundle .so）的缓存目录。多用户共享机器时建议显式设置，避免共享默认目录的权限冲突。 |
| `SPACEMIT_EP_MLIR_PIPELINE` | `base` | MLIR 端到端管线选择。`base` 为缺省优化管线，`ref` 切换参考管线。 |
| `SPACEMIT_EP_MLIR_DUMP_PREVERIFY` | `0` | 设为 `1` 时在验证前额外产出文本 IR dump。 |
| `SPACEMIT_EP_MLIR_SKIP_VERIFY` | `0` | 设为 `1` 时跳过 spine-graph-opt 产物的 verify 阶段，仅供调试。 |
| `SPACEMIT_EP_MLIR_GRAPH_OPT` / `SPACEMIT_EP_MLIR_TRANSLATE` / `SPACEMIT_EP_MLIR_LLC` | 安装目录自动发现 | 覆盖对应 MLIR 文本工具的路径。 |

[MLIR 工具解析](../src/backend/mlir/spine_mlir_env.h) ·
[MLIR 执行器](../src/backend/mlir/spine_mlir_graph_executor.cc)

## 调试与 Profile

| 参数 | 缺省值 | 说明 |
| --- | --- | --- |
| `SPACEMIT_EP_DUMP_SUBGRAPHS` | `0` | 设为 `1` 导出执行器子图 ONNX，默认写入当前工作目录。 |
| `SPACEMIT_EP_DUMP_TENSORS` | 空 | 指定导出目录。TileCompiler 在编译时插入 group dump，落盘文件形如 `tile_group_<id>_<tensor>.bin`。与子图导出一起打开时，ONNX 也写入该目录。 |
| `SPACEMIT_EP_DEBUG_PROFILE` | 空 | 设置 Profile 文件前缀，写出 `<prefix>_<timestamp>.json`。TileCompiler 同时记录已编译的 `tile_group_<id>` 事件。 |

这三个选项均可通过同名环境变量设置。多 executor 时，子图和张量输出目录可带
`_executor_<i>` 后缀。子图文件名以具体融合分区命名。
EPC bundle 的 group dump 和 Profile 在编译时经 `--options` 传入
`SPACEMIT_EP_DUMP_TENSORS` / `SPACEMIT_EP_DEBUG_PROFILE` 插桩，
运行时通过 [EPC 调试接口](tile_compiler/spine_epc_runtime.md) 指定输出位置。
EPC 编译还可设 `SPACEMIT_EP_EPC_KEEP_SOURCE=1`，把编译器生成的
Forward、Init 源码和共享头文件保留在 bundle 目录内（调试用途，不属于
bundle 格式，运行时不加载）。
[子图导出](../src/framework/spine_graph_executor.cc) ·
[TileCompiler 调试输出](../src/backend/tile_compiler/spine_tile_compiler_graph_executor.cc)

### 仅环境变量

| 环境变量 | 缺省值 | 用途 |
| --- | --- | --- |
| `SPACEMIT_EP_DUMP_PREFIX` | 空 | TileCompiler 编译过程的 dump 前缀。设置后写出 PIR 及编译中间产物。 |
| `SPERT_STACK_BYTES` | 64 KiB | SpeRT 每个 tile 的协程栈字节数，范围限制为 4～512 KiB。 |
| `SPERT_ARBITER` | `strict` | K1、K3 上的跨进程核预算仲裁模式。`strict` 要求共享内存仲裁可用，`try` 允许降级，`off` 关闭仲裁。 |

[编译产物导出](../src/backend/tile_compiler/spine_tile_compiler_runtime.cc) ·
[SpeRT 0.7.6 发布页](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6)

## ORT SessionOptions

C++ 帮助函数 `AppendSpacemiTEpToSessionOptions` 和 Python 帮助函数
`onnxruntime_ep_spacemit.init_default_session_config` 对缺省设置填入
`session.qdqisint8allowed=1`、`session.intra_op.allow_spinning=0` 和
`session.inter_op.allow_spinning=0`。Python 帮助函数还会在 ORT 线程数未设置（为 `0`）时将
`intra_op_num_threads` 与 `inter_op_num_threads` 缺省设为 `1`。上述配置均保留用户的显式设置，
调用方也可以在 `init_default_session_config` 返回后再自行修改。

ORT 在分区前可能用 `WeightBiasQuantization` 为 Conv、ConvTranspose 或 Gemm 的浮点常量插入量化。
例如已有 INT8 权重时，浮点 bias 会先除以输入尺度与权重尺度的乘积，再舍入并转换为 INT32。
这个过程会改变部分数值，越界时还可能丢失有效的偏置。SpacemiT 在编译时自行准备偏置。
C++ 帮助函数、Python `init_default_session_config`、选择 SpacemiT 的 `onnx_test_runner` 和视觉会话在未设置
`optimization.disable_specified_optimizers` 时，默认填入 `WeightBiasQuantization`。
调用方已设置该键时，整个值原样保留，包括显式空值。需要同时禁用其他优化器时，
请将所有名称放入同一列表，例如 `ConstantSharing;WeightBiasQuantization`。
EPC 编译驱动直接禁用该变换。模型自带的 INT32 bias 和显式 DequantizeLinear 仍按原图处理。

直接使用 ORT 注册插件时，请在创建 Session 前设置该项。它作用于整个会话，包含可能回退到 CPU 的节点。
`session.qdqisint8allowed` 单独控制 INT8 QDQ，不能代替这项配置。
[C++ SDK 帮助函数](../include/onnxruntime_ep_spacemit_env.h.in) ·
[Python 帮助函数](../python/onnxruntime_ep_spacemit/__init__.py)

### C++

```cpp
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
spacemit::RegisterSpacemiTEpLibrary(env);

Ort::SessionOptions options;
spacemit::AppendSpacemiTEpToSessionOptions(env, options, {
    {"SPACEMIT_EP_IMPL_BACKEND", "default"},
    {"SPACEMIT_EP_INTRA_THREAD_NUM", "4"},
});
Ort::Session session(env, "model.onnx", options);
```

每个 `Ort::Env` 注册一次库，再为各个 Session 设置设备。`RegisterSpacemiTEpLibrary` 也接受
显式库路径，缺省查找 `SPACEMIT_EP_LIB` 或 `libonnxruntime_ep_spacemit.so`。

### Python

```python
import onnxruntime as ort
import onnxruntime_ep_spacemit

ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
devices = [d for d in ort.get_ep_devices() if d.ep_name == onnxruntime_ep_spacemit.get_ep_name()]
if not devices:
    raise RuntimeError("SpacemiT EP reported no usable device")

options = onnxruntime_ep_spacemit.init_default_session_config()
options.add_provider_for_devices(devices[:1], {
    "SPACEMIT_EP_IMPL_BACKEND": "tile_compiler",
    "SPACEMIT_EP_INTRA_THREAD_NUM": "4",
})
session = ort.InferenceSession("model.onnx", sess_options=options)
```

`init_default_session_config(session_options=None)` 支持无参新建或传入已有 `ort.SessionOptions`
就地补齐并返回同一对象；已显式设置的 config entry（含空字符串）及非零 `intra_op_num_threads` /
`inter_op_num_threads` 均原样保留，返回后也可继续调整任意字段。该函数不会隐式注册 EP 库或挂载设备。

## 构建选项

以下为 CMake 初次配置的默认值。`scripts/build.sh` 为开发和发布提供不同的选项组合。
其中发布组合关闭算子调试 dump 和内核详细 Profile，打开示例、工具和 EP wheel。
[构建选项定义](../CMakeLists.txt) · [构建脚本](../scripts/build.sh)

| 选项 | 默认值 | 用途 |
| --- | --- | --- |
| `SPACEMIT_EP_BUILD_SAMPLES` | `ON` | 示例程序。 |
| `SPACEMIT_EP_BUILD_TESTS` | `OFF` | GTest 单元测试。 |
| `SPACEMIT_EP_BUILD_BENCHMARKS` | `OFF` | Google Benchmark。 |
| `SPACEMIT_EP_BUILD_TOOLS` | `OFF` | `onnx_test_runner`、`epc_cli`、`epc_test_runner`、`epc_imagenet_test`。 |
| `SPACEMIT_EP_BUILD_PYTHON` | `OFF` | ONNX Runtime EP wheel。 |
| `SPACEMIT_EP_BUILD_EPC_PYTHON` | 初次配置跟随 `SPACEMIT_EP_BUILD_PYTHON` | 独立 EPC wheel。 |
| `SPACEMIT_EP_BUILD_DUMP_IO_TENSOR` | `ON` | 编译算子 I/O 调试导出支持。 |
| `SPACEMIT_EP_KERNEL_DEBUG_PROFILE` | `ON` | 编译内核调试 Profile 支持。 |
| `SPACEMIT_EP_KERNEL_DEBUG_PROFILE_DETAIL` | `OFF` | 编译更详细的内核 Profile 支持。 |
| `SPACEMIT_EP_BUILD_WITH_SPINE_MLIR` | `OFF` | 编译可选 MLIR 后端。 |
| `SPACEMIT_EP_DEPS_SOURCE` | `AUTO` | `cmake/deps.txt` 依赖下载源：`AUTO`（按配置顺序自动回退，内网 Nexus 在前、外部源在后）、`NEXUS`（仅使用 Nexus，缺失时报错）、`UPSTREAM`（仅使用外部源，缺失时报错）。 |
| `SPACEMIT_BUILD_OHOS` | `OFF` | OpenHarmony 构建的链接选项及 `ccpkg/lib/riscv64_ohos` 布局。 |
| `RISCV_OHOS_ROOT_PATH` | 空 | OpenHarmony RISC-V 工具链根目录（`oh_riscv64.toolchain.cmake` 使用；在 x86_64 构建中指定时会一并编译 `ccpkg/lib/riscv64_ohos`）。 |

主项目构建 EP、CINN 和独立 EPC runtime，安装目录提供 `include/spacemit_ep/`、
`lib/cmake/spacemit_ep/` 与 `lib/pkgconfig/`。未设置 `ONNXRUNTIME_INSTALL_DIR` 时，CMake
自动从 `cmake/deps.txt` 获取目标架构的预编译 ORT SDK，也可显式指定本地 SDK 目录覆盖。
RISC-V 交叉构建的工具链配置使用 `RISCV_ROOT_PATH`。
x86 构建所需的设备侧编译器包由 `cmake/spine_ccpkg_runtime` 子工程构建。
主 SDK 和编译器包均带固定版本的 DLPack 头文件和许可证。
[构建与板端部署](../.agents/skills/build-verify/SKILL.md)
