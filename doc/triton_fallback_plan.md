# 在 K3 的 Default Eager 中使用 Triton AOT 算子

SpacemiT EP 可以在 Default Eager 中为已有算子选择提前编译的 Triton 内核。
ONNX Runtime 仍加载原始 ONNX 模型，Default 负责分区内的算子调度，C++ 通过 SpeRT 调用内核。
Python 和 Triton 只在编译内核时使用。

| 任务 | 操作 |
| --- | --- |
| 首次构建带 Triton 的 EP | [在 K3 导出 AOT 包，在主机交叉链接](#首次构建) |
| 修改已有内核的计算逻辑 | [用 triton_cli 生成替换库](#triton_cli)，重新启动推理程序 |
| 给已有算子增加实现 | [添加 Python 模块和 KERNELS 声明](#用-python-接入算子)，重新导出并链接 EP |
| 查看当前模型会选哪个内核 | [选核条件](#选核条件)和[整模型验证](#整模型验证) |
| 对比原生、内置和外部库 | [性能测试](#性能测试)和[K3 验收结果](#k3-验收结果) |

## 运行方式

同一份带 Triton 的 EP 可以运行下面三种配置。以 ViT-B/16 FP16 为例，假设内置包包含全部 8 个入口，
外部 `kernels.so` 只包含 `attention_packed.py` 中的 4 个阶段。

| `SPACEMIT_EP_USE_TRITON` | `SPACEMIT_EP_TRITON_LIBRARY` | Attention | Add 和 GELU |
| --- | --- | --- | --- |
| `0` 或未设置 | 未设置 | 原生 Default | 原生 Default |
| `1` | 未设置 | 内置 Triton | 内置 Triton |
| `1` | `kernels.so` 的绝对路径 | 外部库中的预打包 Attention | 内置 Triton |

启用 Triton 后，只有符合[选核条件](#选核条件)的算子使用 Triton。其余算子沿用原生实现。
外部库只替换已注册的同名函数，不能改变算子选择顺序。匹配失败和加载错误的处理方式如下表所示。

| 情况 | Default 行为 |
| --- | --- |
| 未开启，或输入没有匹配的候选，例如带掩码的 Attention | 使用原生实现 |
| 开启但构建时没有链接 AOT 包 | 初始化报错 |
| 指定外部库但加载失败、入口未知、重复或签名不兼容 | 初始化报错，不使用部分替换结果 |
| 执行时张量信息失效或内核出错 | 上报错误，避免在部分写入后重复执行 |

`SPACEMIT_EP_USE_TRITON` 在创建会话时确定，Provider Option 优先于同名环境变量。
`SPACEMIT_EP_TRITON_LIBRARY` 只读环境变量，进程首次启用 Triton 时加载一次。
重新执行命令行工具就会启动新进程。常驻推理服务需要重启服务，已有进程会继续使用已加载的代码。
两个设置只作用于 Default。详见[配置参数参考](configuration_reference.md)。

## 首次构建

### 在 K3 导出 AOT 包

在 K3 的独立工作目录中保留仓库的 `tools/triton_aot/` 和 `src/triton_kernel/kernels/` 目录结构。
在板端任务队列中执行下列命令。`TRITON_PYTHON` 可指定已安装 SpacemiT Triton 的 Python 解释器。
导出需要 `ar` 和 `nm`，编译外部库还需要 `cc`。以下命令在 Python 3.12、Triton 3.6.0 上验证过。

```bash
set -eu
python="${TRITON_PYTHON:-python3.12}"
export TMPDIR="$PWD"

# 新环境首次安装时执行
# "$python" -m pip install triton --index-url https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple

"$python" tools/triton_aot/export.py build/triton/aot
```

[导出器](../tools/triton_aot/export.py)默认扫描 `src/triton_kernel/kernels/*.py`。
测试算子集中在 `test/triton_aot/kernels/`，需要显式指定。例如，带上 [Copy 样例](../test/triton_aot/kernels/copy.py)后，
下列命令会生成包含两种 Attention 和一个 FP32 Copy 的独立测试包。

```bash
"$python" tools/triton_aot/export.py build/triton/multi \
  src/triton_kernel/kernels/attention.py test/triton_aot/kernels/copy.py
```

| AOT 包文件 | 用途 |
| --- | --- |
| `libspacemit_triton.a` | 本次选中的 RISC-V 64 位位置无关目标文件组成的静态库 |
| `triton_registry.h` | 自动生成的入口声明、参数绑定、调用和算子注册表 |
| `manifest.json` | 包版本、设备、Triton 版本、签名、依赖、TCM 需求和文件摘要 |

单个内核的 `.o` 只在导出或链接期间暂存。构建产物留在构建目录，源码仓库只维护内核和工具。

### 在交叉编译主机链接

把整个 `build/triton/aot` 目录传回主机。按[开发指南](development.md)配置 RISC-V 工具链和
`RISCV_ROOT_PATH`，在仓库根目录执行下列命令。主机无需导入 K3 的 Triton 包。

```bash
cmake -S . -B build/k3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/cmake/linux_riscv64.toolchain.cmake" \
  -DSPACEMIT_EP_BUILD_TOOLS=ON -DSPACEMIT_EP_BUILD_SAMPLES=OFF \
  -DSPACEMIT_TRITON_AOT_DIR="$PWD/build/triton/aot"
cmake --build build/k3 --target onnxruntime_ep_spacemit onnx_test_runner
```

[导入脚本](../src/triton_kernel/import_aot.cmake)只接受目标为 `spacemit-a100`、非空的第 5 版包。
CMake 会检查目标架构、三个文件和清单中的头文件与静态库摘要。
[Default 构建目标](../src/backend/default/CMakeLists.txt)私有链接该包，无需枚举内核文件。

新构建目录不指定 `SPACEMIT_TRITON_AOT_DIR` 时只构建原生版本。
已配置过的目录可在重新配置时传入 `-DSPACEMIT_TRITON_AOT_DIR=` 清空缓存。
从旧注册表升级到支持外部替换的版本时，先重新导出并构建一次 EP。

## triton_cli

修改已有内核的计算逻辑后，直接在 K3 上用 [triton_cli](../tools/triton_aot/triton_cli) 生成共享库。
可以使用源码目录，或使用 `SPACEMIT_EP_BUILD_TOOLS=ON` 安装的 `tools/triton_aot/`。
下列示例假设当前目录有与 EP 配套的 **Triton AOT 包清单** `manifest.json`。
`--base` 可选，建议使用它在发布前检查兼容性。推理时无需清单。

### 只替换预打包 Attention

```bash
set -eu
python="${TRITON_PYTHON:-python3.12}"
kernels=src/triton_kernel/kernels
"$python" tools/triton_aot/triton_cli \
  --kernel "$kernels/attention_packed.py" \
  --base manifest.json --output "$PWD/kernels.so"

export SPACEMIT_EP_USE_TRITON=1
export SPACEMIT_EP_TRITON_LIBRARY="$PWD/kernels.so"
```

随后运行[整模型验证](#整模型验证)中的推理命令。以当前 ViT-B/16 的 4 worker 配置为例，
要修改实际执行的 Attention，应编辑 `attention_packed.py`。修改 `attention.py` 只影响另外两种候选。

### 一次替换多个模块

```bash
kernels=src/triton_kernel/kernels
"$python" tools/triton_aot/triton_cli \
  --kernel "$kernels/attention.py" \
  --kernel "$kernels/attention_packed.py" \
  --kernel "$kernels/pointwise.py" \
  --base manifest.json --output "$PWD/kernels.so"
```

每个 `--kernel` 指定一个包含 `KERNELS` 的模块。一次调用生成一份完整的外部库。
若要保留上次替换的模块，本次仍需列出它。编译、检查或链接失败时，旧库保持不变。

| 改动 | 如何生效 |
| --- | --- |
| 只改计算，保持入口、参数顺序与类型、调度条件和资源要求不变 | 用 `triton_cli` 编译，重启推理进程 |
| 新增入口，或更改块大小、属性、优先级、工作区、TCM 需求等 | 重新导出静态包，重新配置并链接 EP |
| 恢复内置 Triton | `unset SPACEMIT_EP_TRITON_LIBRARY`，保持开关为 `1`，启动新进程 |
| 恢复原生 Default | 取消外部库设置，将开关设为 `0` 并重建会话，注意显式 Provider Option 优先 |

### 运行库和加载检查

工具根据目标文件引用的符号决定是否链接 SpeRT。`attention.py` 需要它，
单独编译 `attention_packed.py` 或 `pointwise.py` 时无需查找。
查找顺序为工具所属安装包的 `lib/`、包根目录、`LD_LIBRARY_PATH` 和系统链接器搜索路径。
独立安装的 `libspert.so.1` 若不在系统路径内，编译和推理时都应将其目录加入 `LD_LIBRARY_PATH`。

工具在输出目录内完成链接和导出符号检查，再原子替换目标文件。
[内核库加载器](../src/triton_kernel/kernel_library.h)通过 `dlopen` 加载可信的本地共享库，
检查 `spacemit_triton_v1` 中的入口和绑定信息，全部通过后才使用新函数表。
进程只接收一份外部库。修改文件后，即使文件名相同，也要启动新进程。

## 用 Python 接入算子

如果 Default 已支持该算子，且现有模板可以表达调度，开发者只需在
[内核目录](../src/triton_kernel/kernels/)中增加一个包含 Triton 函数和 `KERNELS` 的 Python 模块。
导出器根据声明生成调用代码。新增入口要执行一次[首次构建](#首次构建)中的导出和链接。

下面是一个完整的 [FP16 ReLU 示例](../test/triton_aot/kernels/relu.py)。

```python
import triton
import triton.language as tl
from spacemit_triton_aot import pointwise

@triton.jit
def spine_triton_relu_f16(x, out, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    value = tl.load(x + i)
    tl.store(out + i, tl.where(value < 0.0, 0.0, value))

KERNELS = [
    pointwise("pd_op.relu", spine_triton_relu_f16, dtype="fp16", block_size=256, allow_inplace=True),
]
```

逐元素内核先列输入指针，再列一个输出指针，最后可带一个 `tl.constexpr`。
`block_size` 同时用于编译期常量和运行时分块。ReLU 支持同一地址读写，因此显式声明
`allow_inplace=True`。输入长度不足整块或有余数时，整个算子使用原生实现。

### 选择注册函数

[注册函数](../tools/triton_aot/spacemit_triton_aot.py)覆盖 FP16 和 FP32 的以下绑定方式。

| 函数 | 适用场景及约束 | 示例 |
| --- | --- | --- |
| `pointwise()` | 同形、同类型、紧凑的完整块。默认输入输出不重叠。允许原地计算时也要求物理映射完全相同。 | [Add、GELU](../src/triton_kernel/kernels/pointwise.py) |
| `grouped_rows()` | 三维 BSH 张量按头和行分块，指定头数属性、块高和可选长度范围。 | [行分块 Attention](../src/triton_kernel/kernels/attention.py) |
| `last_axis()` | 按输入行和标量输出绑定。声明 `dtype` 和 `width`，默认检查 `axis`、`keepdim`。 | [ReduceSum](../test/triton_aot/kernels/reduce_sum.py) |
| `whole()` | 一个 worker 发起，按输入、输出顺序绑定完整紧凑张量。支持多个输出和按端口指定类型。 | [Split](../test/triton_aot/kernels/split.py) |
| `pipeline()` 和 `stage()` | 每个头独立执行多阶段计划。指定工作区、布局转换和调用顺序。 | [预打包 Attention](../src/triton_kernel/kernels/attention_packed.py) |

下面两段展示已有函数的注册方式。行分块内核通过参数名绑定，`sequence` 中的输入可以读取整个序列，
其余输入按行分块。`length`、`rows` 和 `<port>_pitch` 自动绑定。

```python
from spacemit_triton_aot import grouped_rows

KERNELS = [
    grouped_rows("pd_op.attention", spine_triton_attention_f16,
                 dtype="fp16", block_size=64, rows=16,
                 inputs=("q", "k", "v"), output="out", sequence=("k", "v"),
                 groups="q_num_heads", equal_groups="kv_num_heads",
                 attributes=dict(q_scale=(1., .125), k_scale=(1., 1.),
                                 v_scale=(1., 1.), qk_scale=(1., 1.))),
]
```

`whole()` 的末尾 i32 标量通过 `(端口, 轴)` 提取。端口从 0 开始，轴为 `-1` 时取元素总数。
Split 的两个输出端口分别为 1 和 2。

```python
from spacemit_triton_aot import last_axis, whole

KERNELS = [
    last_axis("pd_op.sum", spine_triton_reduce_sum64_f32, dtype="fp32", width=64),
    whole("pd_op.split", spine_triton_split2_f32, dtype="fp32", inputs=1, outputs=2,
          scalars=[(1, -1), (2, -1)], attributes={"axis": (0, 0)}),
]
```

`attributes` 中每个属性用 `(缺省值, 匹配值)` 表示。对于同一算子，可以按属性注册块长相同的多个候选。
每个候选要使用不同的整数 `priority`，数值越大越早尝试。导出时拒绝重复入口和优先级冲突。
开启 Triton 时，Default 会检查声明的 PIR 算子名，未知名称的错误信息包含源文件和入口。

对于多阶段计划，用 `pipeline()` 注册首阶段，`stage()` 注册其他阶段。
`PipelineSchedule` 提供 `let()`、`loop()`、`pack()`、`copy()`、`fill()` 和 `call()`。
在 `call()` 中直接引用已注册的函数，例如 `S.call(attention_qk, buffers, ["key_tiles"])`。
`pipeline(name=...)` 指定 trace 中显示的逻辑算子名称。

现有模板没有表达跨 worker 阶段同步和任意布局。此类需求需要扩展通用框架。
新增 ONNX 语义仍需由 Default 的导入、形状推导和准入层支持。

### 通用调用模板与 ABI

内核 ABI 限定在算子库内部。导出器从函数签名生成参数打包代码，检查 LLVM 参数顺序、ELF 类型、
导出符号和 TCM 分配。生成的头文件负责组装上下文、指针描述符、标量与隐式网格参数。
算子作者无需逐个编写 C++ 启动函数。

- `RowPlan` 在形状绑定时选择行内核，执行时检查当前张量、地址和行距，再分配任务。
- `CompactPlan` 将紧凑逐元素张量视为完整向量块，复用行内核模板。
- `Stage` 按阶段标识、元素类型、指针数和标量数绑定。调用方提供缓冲区地址、元素跨度和整数参数。
  阶段对象不能有未定义的外部符号。

## 选核条件

`OperatorItem` 在初始化时挂接通用派发。每次重新绑定形状时，先执行原生绑定检查，再尝试匹配 Triton 计划。
只有 K3 A100、VLEN 为 1024 位且满足内存和工作区要求时才会选中 Triton。
常量准备阶段不启用该路径。同一算子的所有 worker 使用同一个计划。

### Attention

当前三个候选面向无掩码、三输入的 BSH 自注意力。Q、K、V 类型均为 FP16，头数相同，
每头 64 维，Q 缩放为 0.125，其他缩放系数为 1。下表按优先级从高到低排列。

| 优先级 | trace 中的入口 | 额外条件与执行方式 |
| --- | --- | --- |
| 100 | `spine_triton_attention_packed_f16` | 长度 160–256，批量乘头数可均分给 worker。要求打包函数和每个 worker 的工作区可用。按头打包 K/V，依次执行 QK、Softmax、PV 和输出转换。 |
| 10 | `spine_triton_attention_full_kv_f16` | 长度 160–256，头任务均分。每次调用处理一个头，复用 K/V。 |
| 0 | `spine_triton_attention_f16` | 按 16 行 Q 和 32 行 K/V 分块，处理其他可匹配形状。两次点积及在线 Softmax 使用 FP32 累积，结果写回 FP16。 |

任务按批、头和 Q 行块划分，worker 只写负责的输出区间，沿用 SpeRT 同步。
尾部 K/V 要屏蔽越界读取并排除 Softmax 填充项，最后一个 Q 块只写有效行。
Swin、其他布局和不符合条件的输入保留原有实现。

ViT-B/16 的 Q/K/V 来自投影切片。实测逻辑形状 `[1,197,768]`，输入元素步距
`[453888,2304,1]`，输出步距 `[151296,768,1]`。若将输入行距固定为 768 会读错数据。
运行时按实际描述符检查维度、步距、地址范围和对齐。

### Add 和 GELU

- Add 要求紧凑同形 FP16 输入输出，以 256 个元素为一块。广播、余数块和其他精度由原生实现处理。
- GELU 要求 `approximate="none"`，以 1024 个元素为一块。中间值使用 FP32，用 11 阶多项式逼近
  erf 公式所需的正态分布上尾概率。tanh 模式和不足整块的输入由原生实现处理。

## 整模型验证

用 ViT-B/16 验证，模型相对路径及 SHA-256 如下。

```text
classification/vit_b_16/fp16/vit_b_16.fp16.onnx
SHA256 23a4408d4f275057d940a17e5c173c277ca4fe951ee017d1634418fb4bf61e98
```

模型为 ONNX opset 17，共 173,197,022 字节。输入 `input_0` 是 FP32 `[1,3,224,224]`，
输出 `1706` 是 FP32 `[1,1000]`。内部 12 层 Attention 均为 FP16，每层 12 个头，
197 个 token 包含分类 token，能覆盖尾块。计算关系如下。

```text
Q [12,197,64] / 8 × Kᵀ [12,64,197]
→ Softmax(axis=-1) [12,197,197]
→ × V [12,197,64] → [12,197,64]
```

### 准备运行环境

先在仓库根目录运行工具与包测试。

```bash
python3 -m unittest discover -s test/triton_aot -p 'test_*.py'
```

在 K3 的独立工作目录下放置 `onnx_test_runner`、EP、core、SpeRT、ORT 和
[check_vit.py](../test/triton_aot/check_vit.py)。检查脚本需要 NumPy。
设置 `MODELZOO` 为板端模型库根目录。以下脚本通过板端队列执行，使用同一份模型和二进制。

```bash
set -eu
python="${TRITON_PYTHON:-python3.12}"
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
model_dir="${MODELZOO:?请设置模型库根目录}/classification/vit_b_16/fp16"
model="$model_dir/vit_b_16.fp16.onnx"
ep="$PWD/libonnxruntime_ep_spacemit.so"
opts='SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1'
config='session.disable_cpu_ep_fallback|1 optimization.disable_specified_optimizers|WeightBiasQuantization'
sha256sum "$model" "$ep" lib*.so.* onnx_test_runner
```

### 核对输出和算子命中

在同一个脚本中执行下列命令。此处的 `kernels.so` 来自[单独编译预打包 Attention](#triton_cli)。
`--output_dir` 只负责导出结果，runner 会显示 5 个未核验输出。随后由 `check_vit.py` 逐个核对
输出类型、形状、有限性、数值、Top-1、worker 数和实际完成的算子。

```bash
verify_vit() {
  name=$1
  enabled=$2
  library=$3
  shift 3
  mkdir "$name"
  SPACEMIT_EP_USE_TRITON="$enabled" SPACEMIT_EP_TRITON_LIBRARY="$library" \
    ./onnx_test_runner -e SpacemiTExecutionProvider -l "$ep" \
    -C "$config" -m 5 -o 0 \
    -i "$opts SPACEMIT_EP_DEBUG_PROFILE|$PWD/$name/trace" \
    --output_dir "$PWD/$name/results" "$model_dir"
  "$python" check_vit.py "$name" "$model_dir" --workers 4 "$@"
}

verify_vit native 0 ""
for mode in builtin external; do
  library=""
  if [ "$mode" = external ]; then library="$PWD/kernels.so"; fi
  verify_vit "$mode" 1 "$library" --baseline native --triton --pointwise \
    --attention-entry spine_triton_attention_packed_f16
done
```

允许逐元素 `atol=rtol=0.001` 通过，或余弦相似度达到 0.999。要求 Top-1 一致。
检查 `Session.args.dispatches` 可以区分三个 Attention 候选。预打包方案的四个阶段合计为一个逻辑节点。
外部函数与内置函数共用逻辑名称，验证替换时还要检查推理进程的库映射。

## 性能测试

关闭 Profile，保留上文的 `ep`、`opts`、`config`、`model` 和 `LD_LIBRARY_PATH`。
使用配套 RISC-V ORT SDK 的 `onnxruntime_perf_test`。下面的命令以生成输入连续运行 50 次，
适合检查重新编译内核后整模型的吞吐量。每次调用都启动新进程。

```bash
unset SPACEMIT_EP_DEBUG_PROFILE
benchmark_vit() {
  SPACEMIT_EP_USE_TRITON="$1" SPACEMIT_EP_TRITON_LIBRARY="$2" \
    ./onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$ep" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "$opts" -C "$config" \
    -x 1 -y 1 -o 0 -c 1 -m times -r 50 -s -I "$model"
}

benchmark_vit 0 ""
benchmark_vit 1 ""
benchmark_vit 1 "$PWD/kernels.so"
```

检查 `Total inference requests` 是否为 50，用完成请求数除以 `Total inference run time` 得到每秒请求数。
`-I` 使用生成输入，不检查参考输出。与内置版本比较时保持线程数、图优化、模型和 EP 一致，
单独运行上面的精度检查，避免将 Profile 开销带入计时。

## K3 验收结果

以下数据来自 2026-12-29 的 K3 验证，使用移植到 GitHub 前的同一份 Release EP，
4 个 worker、1 个执行器、单并发，关闭 ORT 图优化和 CPU EP 回退。
该版本默认启用的 QuickGELU 使原生结果未通过模型的 FP16 参考阈值，四组测试均关闭了 QuickGELU。
当前 GitHub 基线的 FP16 GELU 默认使用精确路径，上面的命令无需额外设置。

| 配置 | 真实输入整模型 P50 | 相对原生性能 | 生成输入吞吐量 |
| --- | ---: | ---: | ---: |
| 原生 Default Eager | 45.216 ms | 100% | 21.88 请求/秒 |
| 内置 Triton | 58.689 ms | 77.02% | 17.07 请求/秒 |
| 外部库仅替换预打包 Attention | 58.653 ms | 77.13% | 17.03 请求/秒 |
| 外部库替换全部 8 个入口 | 58.583 ms | 77.26% | 16.92 请求/秒 |

- 真实输入由模型库提供。在 C++ runner 的 `Session::Run` 前后用 `steady_clock` 计时。每轮使用 5 组真实输入，
  每组预热 1 次、计时 2 次。四轮交替顺序共 240 次运行，160 个计时样本。表中为四轮 P50 的中位数。
  相对性能取各轮原生 P50 除以同轮候选 P50 的中位数，三组均超过 70% 目标。
- 生成输入用于测试吞吐。用上节的性能工具测量，每组 4 轮、每轮 50 次，共 800 次计时请求。
  表中取每秒请求数的四轮中位数。四轮结果未显示外部库与内置实现之间有稳定的速度差异。
- 独立验证时四组各 5 个样本全部通过，Top-1 一致，最低余弦相似度 0.9999896。
  两个外部库与内置 Triton 输出逐字节一致。每次启用 Triton 均命中 12 层预打包 Attention、
  25 个 Add 和 12 个 GELU。全量库含 8 个入口，模型实际使用 4 个预打包阶段和 2 个逐元素入口。

### 其他回归覆盖

| 场景 | 已验证的行为 |
| --- | --- |
| 预打包和行分块 | 完整 AOT 包在 1 和 4 worker 下命中预打包实现。只有行内核和 Copy 的示例包在 4 worker 下选中整头实现，8 worker 无法均分 12 个头时选中普通分块实现。 |
| 行距和尾块 | 序列长 1、17、32、33、197，包含不同读写步距及 FP16 中间值可能溢出的输入。 |
| 新增 Python 声明 | 覆盖 ReLU、末轴 ReduceSum、双输出 Split、换地址、形状 A→B→A、原地映射、余数块和非末轴回退。 |
| 计划注册 | 覆盖同块长不同优先级的 GELU 和未注册的 PIR 算子名。缺少 AOT 包时，关闭开关可运行，显式开启会报错。 |
| 替换生效 | 把预打包 Softmax 缩放从 0.125 临时改为 0.25，5 组输出均变化。恢复后结果复原，EP、core、SpeRT、ORT 和 runner 摘要未变。 |
| 不兼容的替换 | 将 Add 块长从 256 改成 512，`--base` 拒绝覆盖。省略清单检查时，EP 在执行前拒绝加载。链接失败时旧库保持不变。 |

### 工具链验证与 MLIR 断言

早期验证使用 K3 A100、Triton 3.6.0 和 PyTorch 2.8.0+spacemit.0。
`smt_rvisa.raw_kernel` 样例曾漏传输出指针，导致 `tle.dsl_region` 有 3 个操作数，
入口块却有 4 个参数，`spine-triton-opt` 在 TTIR 转 Linalg 时触发 `use_empty()` 断言。
该版本 `call_registry.py` 使用 `zip(inputs, param_tys)` 组装实参，
声明了 `out=True` 的指针也要按顺序放入 `inputs`。

下面的最小样例固定为 64 个 FP32 元素，仅用于检查调用约定。其他长度需要单独处理尾部。

```python
import torch
import triton
from triton.backends.spine_triton.driver import CPUDriver

triton.runtime.driver.set_active(CPUDriver())
import triton.language.extra.smt_rvisa as sr
from triton.language.extra.smt_rvisa import call as _sr_call

f32 = sr.f32

@sr.raw_kernel
def add_raw(X: sr.mem(f32), Y: sr.mem(f32),
            O: sr.mem(f32, out=True), N: sr.index):
    nvl = sr.vconfig(-1, 1)
    for i in sr.range(0, N, nvl):
        sr.vstore(O, i, sr.vload(X, i, dtype=f32) + sr.vload(Y, i, dtype=f32))

@triton.jit
def add_host(X, Y, O, N):
    _sr_call(add_raw, outputs=[], inputs=[X, Y, O, N])

x = torch.ones(64, dtype=torch.float32)
y = torch.ones(64, dtype=torch.float32)
o = torch.zeros(64, dtype=torch.float32)
add_host[(1,)](x, y, o, 64)
print(o[:8], o.sum())
assert torch.equal(o, x + y)
```

该样例得到 64 个 2，合计 128，生成了可重链接的目标文件。随后使用配套的 SpeRT 0.6.3，
通过 C++ 的 `dlopen` 和 `dlsym` 加载导出的 `add_host`，网格为 `(1,1,1)`。
对 `t=0..9`、`i=0..63`，令 `x[i]=i-t`、`y[i]=3*t-0.25*i`、`o[i]=-777`，
同步后逐项检查 `o[i]==x[i]+y[i]`。10 轮均通过，进程映射中没有 Python、Torch 或 Triton 动态库。

## 代码位置

| 文件 | 职责 |
| --- | --- |
| [attention.py](../src/triton_kernel/kernels/attention.py)、[attention_packed.py](../src/triton_kernel/kernels/attention_packed.py)、[pointwise.py](../src/triton_kernel/kernels/pointwise.py) | 定义内核，声明选核条件、工作区和执行顺序。 |
| [spacemit_triton_aot.py](../tools/triton_aot/spacemit_triton_aot.py)、[operator_registry.py](../tools/triton_aot/operator_registry.py)、[export.py](../tools/triton_aot/export.py) | 从 Python 声明生成计划、静态库和注册表。 |
| [import_aot.cmake](../src/triton_kernel/import_aot.cmake)、[Default CMake](../src/backend/default/CMakeLists.txt) | 校验 AOT 包，以私有依赖接入 Default。 |
| [triton_cli](../tools/triton_aot/triton_cli)、[kernel_library.h](../src/triton_kernel/kernel_library.h) | 编译替换库，在进程内校验、加载并绑定对应函数。 |
| [triton_launcher.h](../src/triton_kernel/triton_launcher.h) | 处理通用参数绑定、分片、行距、资源检查和调用。 |
| [Provider 配置](../src/frontend/onnxruntime/spacemit_provider_factory_creator.cc)、[env.h](../src/core/env.h) | 处理会话开关和环境变量。 |
| [Default 执行器](../src/backend/default/spine_default_graph_executor.cc)、[operator_item.cc](../src/backend/default/operator_item.cc) | 检查设备，接入派发，在同步后记录执行结果和 worker 数。 |
| [triton_dispatch.cc](../src/backend/default/triton_dispatch.cc)、[operator_dispatch.h](../src/backend/default/impl/operator_dispatch.h) | 绑定候选，管理按头执行时的工作区、复制、填充、打包与原生回退。 |
| [包测试](../test/triton_aot/test_package.py)、[CLI 测试](../test/triton_aot/test_cli.py)、[整模型检查](../test/triton_aot/check_vit.py) | 验证注册、编译、发布、实际执行路径和分类结果。 |
