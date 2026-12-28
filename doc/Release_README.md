<h1 align="center">SpacemiT-EP 发布包使用说明</h1>

<p align="center">
  <strong>面向 SpacemiT K1 / K3 的推理运行库、离线编译工具与开发 SDK</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ONNX%20Runtime-%3E%3D1.31.1-purple" alt="ONNX Runtime >= 1.31.1">
  <img src="https://img.shields.io/badge/RISC--V-K1%20%2F%20K3-orange?logo=riscv&amp;logoColor=white" alt="RISC-V K1 / K3">
  <img src="https://img.shields.io/badge/OS-Linux%20%7C%20OpenHarmony%20(OHOS)-0078D4" alt="OS: Linux | OpenHarmony">
</p>

<p align="center">
  <a href="#包形态与目录">包形态与目录</a> ·
  <a href="#default-eager">Default Eager</a> ·
  <a href="#epc-aot">EPC AOT</a> ·
  <a href="#构建与集成">构建与集成</a> ·
  <a href="#旧配置迁移">旧配置迁移</a>
</p>

---

## 包形态与目录

发布包对应的 tag 文档是该版本的使用和兼容性依据。通过 [Releases](https://github.com/spacemit-com/spacemit-ep/releases) 获取 SDK 压缩包及 `.sha256` 文件并先完成 `sha256sum -c` 校验。`main` 的说明可能包含后续尚未发版的接口或配置；版本及配套 SpeRT/ORT 信息以所选包为准。首次使用 Linux 发布包可从[在线双语快速入门](https://github.com/spacemit-com/spacemit-ep/blob/main/doc/quick_start.md)的示例开始，使用其中对应的版本参数。

发布包版本以根目录 `VERSION_NUMBER` 和 `manifest.json` 为准。最低支持 ONNX Runtime 1.31.1（`>= 1.31.1`），运行时、EP 与工具需使用匹配的架构、操作系统及兼容的 Plugin EP API 版本。

### 发布包形态

| 形态 | 包名格式 | `manifest.json` | 适用场景 |
| --- | --- | --- | --- |
| **带 ONNX Runtime（默认）** | `spacemit-ort.<platform>.<version>` | `"bundle_ort": true` | 叠加 ONNX Runtime SDK 与 SpacemiT-EP，同时支持 Default Eager 与 EPC AOT |
| **仅 SpacemiT-EP** | `spacemit-ep.<platform>.<version>` | `"bundle_ort": false` | 配合外部已部署的 ONNX Runtime（`>= 1.31.1`），或仅需独立 EPC AOT 运行时与编译工具 |

`<platform>` 支持 `riscv64`（Linux）、`riscv64.ohos`（OpenHarmony）和 `x86_64`（Linux 主机编译与调试）。

### 目录结构

```text
.
├── VERSION_NUMBER
├── LICENSE
├── THIRD-PARTY-NOTICES.md
├── LICENSES/     # 带 ORT 的 SDK 另含 onnxruntime/LICENSE 和 onnxruntime/ThirdPartyNotices.txt
├── manifest.json
├── cc_env.sh     # 导出 SPACEMIT_EPC_DEVICE_CCPKG_DIR
├── bin/          # onnxruntime_ep_demo、onnx_test_runner；带 ORT 包另含 onnxruntime_perf_test
├── include/      # include/spacemit_ep/（EP/EPC/core 公共头）；带 ORT 包另含 include/onnxruntime/
├── lib/          # 共享库及 SONAME 符号链接、lib/cmake/、lib/pkgconfig/
├── ccpkg/        # EPC 编译/运行 kit（ccpkg/include、ccpkg/lib/{riscv64,riscv64_ohos,x86_64}）
├── tools/        # tools/epc_aot/epc_cli、tools/onnx_test_runner/、tools/epc_imagenet_test/
├── python/       # onnxruntime_ep_spacemit 与 spacemit_epc wheel
├── samples/      # C++ / Python 示例、CMakeLists.txt 和双语指南
└── scripts/      # 示例构建脚本及目标平台 toolchain 文件
```

两个 wheel 均在 `.dist-info` 下附带项目许可证，在各自的 Python 包目录保留 `THIRD-PARTY-NOTICES.md` 和 `LICENSES/`。wheel 不包含 ONNX Runtime。EP 依赖 `onnxruntime>=1.31.1`，可使用匹配平台的 `1.31.1+spacemit.a0`。独立 EPC 无需安装 ONNX Runtime。

SDK、ccpkg 和两种 Python wheel 均不附带 SpeRT 头文件或库。请安装与平台匹配的 [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6)。
Linux 预编译库需要 glibc 2.38 及 GLIBCXX_3.4.30 或更新版本。OpenHarmony 使用文件名带 `.ohos.` 的包。
运行工具、加载 EP 或使用 Python 时，动态加载器必须能找到外部的 `libspert.so.1`。使用发布包时还需将包内 `lib/` 加入动态库搜索路径。
`onnxruntime_perf_test` 仅在打包所用的 ORT SDK 提供该工具时包含。

---

## Default Eager

Default Eager 模式通过 ONNX Runtime 标准 plugin EP API 加载 SpacemiT EP，直接执行 ONNX 模型中已接管的子图；未接管的节点可由 ORT 自动回退到 CPU。

### 快速运行

以下命令从解压后的发布包根目录执行，将 `MODEL_PATH` 设为 ONNX 模型路径。若 SpeRT 未安装在系统搜索路径中，可将 `SPERT_LIB_DIR` 指向其库目录。

```bash
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"
./bin/onnxruntime_ep_demo --model "$MODEL_PATH" \
    --options 'SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4' --runs 50
```

- `--options` 使用空格分隔的 `KEY|VALUE` 传递 EP 选项；`-x` 设置 ORT intra-op 线程数（默认 1）；`--runs` 设置预热后的计时次数。
- `--concurrency N`（或 `-c N`）在同一 Session 内提交并发请求，此时 EP inter 线程数默认为 `N`，也可通过 `--options` 显式覆盖。
- `--image` 可为单个 `float32` NCHW 输入加载图像，配合逗号分隔的 `--mean` / `--std` 归一化；`--input_shapes "1,3,224,224;1,3,32,32"` 按输入顺序指定动态维度。
- `--profile_prefix` 加上模型名（默认文件名去扩展名，可用 `--name` 覆盖）作为 ORT profile 和优化模型的输出前缀。

安装匹配的 ONNX Runtime 与 `onnxruntime-ep-spacemit` wheel 后，也可运行同参数风格的 Python 示例：

```bash
python3 samples/onnxruntime_ep_demo.py --model "$MODEL_PATH" \
    --options 'SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4' --runs 50
```

### C++ 接入

头文件位于 `include/spacemit_ep/onnxruntime_ep_spacemit_env.h`：

```cpp
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
spacemit::RegisterSpacemiTEpLibrary(env);  // 每个 Ort::Env 注册一次
Ort::SessionOptions options;
std::unordered_map<std::string, std::string> provider_options{
    {"SPACEMIT_EP_IMPL_BACKEND", "default"},
    {"SPACEMIT_EP_INTRA_THREAD_NUM", "4"},
};
spacemit::AppendSpacemiTEpToSessionOptions(env, options, provider_options)
    .SetIntraOpNumThreads(1)
    .SetInterOpNumThreads(1);
Ort::Session session(env, "model.onnx", options);
```

- 辅助函数仅使用公共 ORT API 并返回原 `Ort::SessionOptions&`，自动补齐缺失的 session 默认配置（`session.qdqisint8allowed=1`、`session.inter_op.allow_spinning=0`、`session.intra_op.allow_spinning=0`）。这三项优先使用调用方显式设置的值。
- 为保留源模型中的浮点偏置，帮助函数将 `optimization.disable_specified_optimizers` 的缺省值设为 `WeightBiasQuantization`。调用方显式提供的列表优先。直接使用 ORT API 时需在创建 Session 前自行配置。
- EP 配置只传入 `provider_options`，不要将 ORT session 配置混入其中。
- `RegisterSpacemiTEpLibrary` 默认读取环境变量 `SPACEMIT_EP_LIB`，也可通过第二个参数显式传入共享库路径。头文件同时公开 `SpaceMITPROVIDER_VERSION` 与 `SpaceMITPROVIDER_BUILD_DATE` 宏。

### Python 接入

Python 发行包名为 `onnxruntime-ep-spacemit`，导入名为 `onnxruntime_ep_spacemit`。安装目标架构对应的 ONNX Runtime（需单独提供）与包内 wheel：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "$ORT_WHEEL" python/onnxruntime_ep_spacemit-*.whl
```

```python
import numpy as np
import onnxruntime as ort
import onnxruntime_ep_spacemit

ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
device = next(d for d in ort.get_ep_devices() if d.ep_name == onnxruntime_ep_spacemit.get_ep_name())

options = onnxruntime_ep_spacemit.init_default_session_config()
options.add_provider_for_devices(
    [device],
    {"SPACEMIT_EP_IMPL_BACKEND": "default", "SPACEMIT_EP_INTRA_THREAD_NUM": "4"},
)
session = ort.InferenceSession("model.onnx", sess_options=options)

input_data = np.ones((1, 3, 224, 224), dtype=np.float32)
outputs = session.run(None, {session.get_inputs()[0].name: input_data})
```

- `init_default_session_config(session_options=None)` 一步装载 SpacemiT EP 推荐的 ORT 默认会话配置（`session.qdqisint8allowed=1`、`optimization.disable_specified_optimizers=WeightBiasQuantization`、`session.inter_op.allow_spinning=0`、`session.intra_op.allow_spinning=0`，以及未设置时将 `intra_op_num_threads` 与 `inter_op_num_threads` 缺省设为 `1`）。支持传入已有 `ort.SessionOptions` 原地补齐（保留已显式设置的项及非零线程数），调用方也可以在返回后自行修改。
- 导入 `onnxruntime_ep_spacemit` 不会隐式导入或修改 ORT；注册 EP 与配置 `add_provider_for_devices` 由调用方显式完成，配置后不要再用 `providers=` 覆盖。

### onnx_test_runner 精度测试

`bin/onnx_test_runner` 基于 ORT 公共 SDK 构建。`MODEL_DATA_DIR` 下放置一个 `.onnx` / `.ort` 模型及若干 `test_case_*`（或 `test_data_set_*`）子目录，每组目录内按 I/O 顺序存放 `input_N.npy` 和可选参考 `output_N.npy`（兼容尚未迁移的 `.pb` 用例）。

```bash
# CPU 基线参考
./bin/onnx_test_runner -e cpu "$MODEL_DATA_DIR"

# SpacemiT EP Default 后端验证
./bin/onnx_test_runner \
    -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
    -i "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|2" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -a 1e-4 -t 1e-4 -c 2 -r 3 "$MODEL_DATA_DIR"
```

- 浮点默认容差为 `atol=rtol=0.001`，可通过 `-a` / `-t` 调整；整数、布尔和字符串做精确比较。
- 传入 `--cosine`（默认阈值 `0.999`，或 `--cosine 0.99`）后，每个浮点输出满足「逐元素在 `atol/rtol` 内」或「余弦相似度 ≥ 阈值」其一即通过；零范数或非有限值不可靠 cosine 放行。
- `-c` 控制并发数据集数，`-r` 控制重复次数；`-I` 仅推理不比对，配合 `--output_dir DIR` 导出实际输出。
- 默认允许未接管节点回退 CPU，传入 `-C "session.disable_cpu_ep_fallback|1"` 可要求全图由 EP 执行。更多选项见 `-h`。

### ONNX Runtime 性能测试

`bin/onnxruntime_perf_test` 通过标准 plugin 参数加载 EP。先枚举设备确认版本号匹配：

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --list_ep_devices
```

确认输出包含 `SpacemiTExecutionProvider` 后执行性能测试：

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -x 1 -y 1 -m times -r 50 -I "$MODEL_PATH"
```

| 参数 | 含义 |
| --- | --- |
| `--plugin_ep_libs` | `注册名\|共享库路径`，注册名建议为 `spacemit_ep` |
| `--plugin_eps` | EP 准确名称：`SpacemiTExecutionProvider` |
| `--plugin_ep_options` | 空格分隔的 `KEY\|VALUE` EP 配置（省略时默认 inter=1、intra=默认后端核心数） |
| `-C` | ORT session 配置（perf 工具不经过 C++ 辅助头，需显式传入） |
| `-x` / `-y` | ORT 自身 intra / inter 线程数，与 EP 线程数独立 |
| `-m times -r 50` | 固定运行 50 次；也可使用 `-m duration -t 10` |
| `-I` | 使用生成的输入进行纯性能测试，不做精度比较 |
| `-f "batch:1"` | 指定动态维度大小 |
| `-p profile_prefix` | 导出 ORT profile，查看节点分区与耗时 |

若使用的是 `--without-ort` 发布的 `spacemit-ep` 包，请使用外部 ONNX Runtime SDK（`>= 1.31.1`）中的 `bin/onnxruntime_perf_test`。

---

## EPC AOT

EPC AOT 模式使用 TileCompiler 在离线阶段将静态 ONNX 模型编译为独立的 EPC bundle（包含 `model.json`、`model.so` 与 `weights.safetensors`）。设备端需要 `libspacemit_epc_runtime.so`、`libspacemit_core.so` 和外部 `libspert.so.1`，无需安装或链接 ONNX Runtime。

### 编译工具与 Kit

发布包内置离线编译工具 `tools/epc_aot/epc_cli`、设备侧编译/运行工具包 `ccpkg/` 以及环境脚本 `cc_env.sh`：

- `ccpkg/include/` 包含核心头文件与固定版本的 `dlpack/`。
- `ccpkg/lib/` 按目标平台存放配套的 `libspacemit_core.so*` 与 `target.txt`：
  - `x86_64` 包包含 `x86_64`、`riscv64`（若构建时配置了 `RISCV_OHOS_ROOT_PATH`，还包含 `riscv64_ohos`）多套 kit。
  - `riscv64` 包包含 `riscv64` kit；`riscv64.ohos` 包包含 `riscv64_ohos` kit。
- `tools/epc_aot/epc_cli` 已配置相对 `$ORIGIN/../../lib` 的运行时库搜索路径。编译器和 SpeRT 开发包由外部提供。

TileCompiler 的主机编译器和设备编译器、MLIR 的设备编译器都需要能找到对应平台的 `spert.hpp` 和 `-lspert`。
主机可将 SpeRT 前缀下的 `include` 和 `lib` 分别加入 `CPLUS_INCLUDE_PATH` 和 `LIBRARY_PATH`。
交叉编译时将目标包安装到工具链 sysroot，或让 `SPACEMIT_EPC_DEVICE_CXX` 指向添加目标路径的包装脚本，例如：

```bash
#!/bin/bash
exec "$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++" -I"$DEVICE_SPERT/include" -L"$DEVICE_SPERT/lib" "$@"
```

使用此脚本前，导出 `DEVICE_SPERT` 指向解压后的 RISC-V Linux 包根目录，并导出 `RISCV_ROOT_PATH`。

**在 x86_64 主机为 K3（Linux glibc）编译：**

```bash
export HOST_PACKAGE="$PWD/spacemit-ort.x86_64.<version>"
"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model "$MODEL_PATH" --output bundle-k3-t4 \
    --target spacemit-k3 --threads 4 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

**在 x86_64 主机为 OpenHarmony（`riscv64_ohos` musl）编译：**

将 `SPACEMIT_EPC_DEVICE_CXX` 指向 OpenHarmony 工具链中的 `riscv64-unknown-linux-musl-clang++`，编译器会根据目标三元组自动选用 `ccpkg/lib/riscv64_ohos` 并按 OpenHarmony 规范链接（目标端须提供 OpenHarmony 版 `libspert.so.1`）：

```bash
"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model "$MODEL_PATH" --output bundle-k3-ohos \
    --target spacemit-k3 --threads 4 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_OHOS_ROOT_PATH/bin/riscv64-unknown-linux-musl-clang++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

也可先执行 `source "$HOST_PACKAGE/cc_env.sh"` 以设置 `SPACEMIT_EPC_DEVICE_CCPKG_DIR`。完整参数说明见 `tools/epc_aot/epc_cli --help`。

> 升级主版本或 schema 变更后，请使用匹配版本的发布包重新编译 EPC bundle，并用对应版本的头文件重新构建客户端。

### C++ 独立部署

EPC C/C++ 头文件为 `include/spacemit_ep/spacemit_epc.h`，运行时依赖 `libspacemit_epc_runtime.so`、`libspacemit_core.so` 和外部 SpeRT。包内 `samples/epc_model_runner.cc` 提供了零 ORT 依赖的完整参考实现。

先从发布包构建示例（详见[编译包内示例](#编译包内示例)），随后在目标设备运行：

```bash
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./build/riscv64/epc_model_runner \
    --model bundle-k3-t4 \
    --runs 10 --warmup 2
```

- 查看 bundle 元信息与 I/O 签名：`--info`
- 传入原始小端输入文件并导出输出：`--input NAME=input.bin --output-dir out_dir`
- 多上下文并发验证：`--concurrency 2`

**宿主机 QEMU 功能验证**（性能数据须在目标板实测）：

```bash
# Linux glibc（riscv64）
"$RISCV_QEMU_ROOT_PATH/bin/qemu-riscv64" \
    -L "$RISCV_ROOT_PATH/sysroot" \
    -cpu max,vlen=1024,elen=64,vext_spec=v1.0 \
    -E "LD_LIBRARY_PATH=$PWD/lib" \
    -E "SPERT_BACKEND=spacemit-k3" \
    ./build/riscv64/epc_model_runner --model bundle-k3-t4 --runs 1 --warmup 0

# OpenHarmony musl（riscv64.ohos）
"$RISCV_QEMU_ROOT_PATH/bin/qemu-riscv64" \
    -cpu max,vlen=1024,elen=64,vext_spec=v1.0 \
    -E "SPERT_BACKEND=spacemit-k3" \
    "$RISCV_OHOS_ROOT_PATH/sysroot/lib/libc.so" \
    --library-path "$PWD/lib:$RISCV_OHOS_ROOT_PATH/sysroot/lib" \
    ./build/riscv64/epc_model_runner --model bundle-k3-ohos --runs 1 --warmup 0
```

### Python 独立推理

`python/spacemit_epc-*.whl` 提供 `spacemit_epc.InferenceSession`，用于直接加载已编译的 EPC bundle。该包内置 EPC 运行时与核心库，依赖 NumPy 和外部 `libspert.so.1`，无需安装 ONNX Runtime 或 `onnxruntime-ep-spacemit`。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install python/spacemit_epc-*.whl
```

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("bundle-k3-t4") as session:
    descriptor = session.get_inputs()[0]
    outputs = session.run(None, {descriptor.name: np.load("input_0.npy")})
```

- 输入名称、形状与数据类型须与 bundle 签名严格一致；输出在后续调用或关闭 Session 后依然有效。
- 线程网格由编译期参数决定（可通过 `session.grid_size` 查询）；单个 Session 拒绝并发重入，建议使用 `with` 上下文管理器确保确定性释放。
- 该包仅提供推理接口，不包含 ONNX 编译器；离线编译请使用 `tools/epc_aot/epc_cli`。

---

## 构建与集成

### CMake 与 pkg-config 集成

发布包在 `lib/cmake/spacemit_ep/` 下提供标准 CMake Package 配置，在 `lib/pkgconfig/` 下提供可重定位 `.pc` 文件。

将 SpeRT 安装前缀加入 `CMAKE_PREFIX_PATH`，或传入 `-Dspine-runtime_DIR=<prefix>/lib/cmake/spine-runtime`。
使用 pkg-config 时将其 `lib/pkgconfig` 加入 `PKG_CONFIG_PATH`。直接调用 SpeRT 的手写链接命令需增加 `-lspert`。

**CMake（`find_package`）：**

```cmake
find_package(spacemit_ep REQUIRED CONFIG)

# 按需链接对应目标：
#   spacemit_ep::onnxruntime_ep_spacemit  （Default Eager / Plugin EP）
#   spacemit_ep::spacemit_epc_runtime     （EPC AOT 独立运行时）
#   spacemit_ep::spacemit_core            （底层 core 与 SpeRT 运行时）
target_link_libraries(my_app PRIVATE spacemit_ep::spacemit_epc_runtime)
```

交叉编译时若工具链设置了 `CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY`，可通过 `-Dspacemit_ep_DIR=<pkg_root>/lib/cmake/spacemit_ep` 指定包配置目录。

**pkg-config：**

```bash
export PKG_CONFIG_PATH="$PWD/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
pkg-config --cflags --libs spacemit_epc_runtime   # 可选：spacemit_ep / spacemit_core / spacemit_epc_runtime
```

### 编译包内示例

各示例的详细说明见 [示例指南](samples/README_CN.md)。

```bash
# 宿主机交叉编译（自动识别包内 scripts/*.toolchain.cmake）
# Linux riscv64 使用 RISCV_ROOT_PATH；OpenHarmony riscv64.ohos 使用 RISCV_OHOS_ROOT_PATH
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"          # Linux riscv64
# export RISCV_OHOS_ROOT_PATH="$OHOS_TOOLCHAIN"   # OpenHarmony riscv64.ohos
bash scripts/build_samples_riscv64.sh

# x86_64 发布包本地编译
bash scripts/build_samples_local.sh
```

`spacemit-ort` 包会构建 `epc_model_runner`、`onnxruntime_ep_demo` 和 `onnxruntime_custom_op_demo`；`spacemit-ep`（`--without-ort`）包默认构建不依赖 ORT 的 `epc_model_runner`。如需覆盖默认工具链，可通过 `CMAKE_TOOLCHAIN_FILE` 指定。

---

## 旧配置迁移

`SPACEMIT_EP_IMPL_BACKEND=default_legacy` 已移除。使用内置算子的应用可改为 `default` 或省略该选项。
请同时清除 Provider Options 和环境变量中的 `SPACEMIT_EP_PLUGIN_LIB`。非空插件路径会导致创建 EP 失败。

发布包已移除算子插件 SDK、示例和执行接口。旧插件无法直接加载，内置算子也不再支持通过插件替换派发。
自定义算子可改用 ONNX Runtime 的自定义算子 API 实现和注册，参考包内 `samples/onnxruntime_custom_op_demo.cc`。
