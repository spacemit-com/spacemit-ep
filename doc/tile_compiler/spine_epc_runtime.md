# SpineModel 独立运行时（EPC bundle）

`tile_compiler` 通常在 onnxruntime 会话中编译一个区域，再通过 EP 执行。本文介绍同一编译单元的另一种使用方式。
`CompileSpineModel()` 将其写成磁盘上的部署包，加载并执行它的进程无需链接 onnxruntime 和 EP。

升级到主库二维和分 K 接口后，请使用配套的 ccpkg 和 `libspacemit_core.so` 重新导出引用旧扩展符号的 EPC 包，并重新编译对应的 JIT 缓存。逐轴 QuantizeLinear 现在和逐张量路径一样，先按最近偶数规则舍入，再加零点。奇数零点下的半整数输入可能与旧包相差一个量化单位。

TileCompiler 在构建主机执行 Init 并打包权重。x86 交叉构建和 RISC-V 本机构建都在创建 ORT 会话期间完成导出。
独立运行时加载 Forward DSO，校验 ABI 并在设备上运行模型。每个模型的设备输出都应与独立参考值比较。
真实输入的端到端验证使用 [`epc_imagenet_test` 和 `epc_test_runner`](../tools/README.md)。
校验器读取 NPY 用例目录，将 EPC 结果与 ONNX 结果或可选的参考输出比较。
ONNX 默认使用 CPU，传入 `--spacemit` 可启用 SpacemiT EP。ImageNet 每次评估一个 EPC 或 ONNX 模型。
这些组合验证工具链接 EPC 运行时、ORT 和 EP。独立的 `epc_model_runner` 仍只需部署运行时。

<a id="1-the-core-layer"></a>

## 1. Core 层

运行时链接 `libspacemit_core.so`、外部 `libspert.so.1` 和 libdl，私有依赖仅含头文件的 `nlohmann/json` 解析部署包。
JSON 库不进入 Core。
两端共享的模块位于 `src/core/`，通过 whole-archive 将静态 PIC 归档 `spacemit_core_common` 整体链接到核心库。

| 模块 | 命名空间 | 职责 |
| --- | --- | --- |
| `core.{h,cc}` | `spacemit::core` | 集中引入内部 SpeRT 头文件，提供已有的线程局部临时缓冲区（`SpineThreadedBufAlloc` 和 `SpineThreadedBufGet`） |
| `sha256.{h,cc}` | `spacemit::core` | 两端共用同一实现计算部署包摘要 |
| `spine_exception.h` | `spacemit::core` | 统一定义 `SPINE_THROW_EX` / `SPINE_EXPECT`，使 Core 只需依赖 fmt 即可处理异常 |
| `cpu_utils.h`、`profiling.{h,cc}` | 全局 / `spacemit::core` | 共享工具 |
| `env.h` | `spacemit::core` | 仅含环境常量。解析、转储路径与亲和性在 `utils/utils.{h,cc}` 中，不属于独立 Core |
| `include/spacemit_ep_core.h` | `spacemit::core` | 公开的 `SpineTensorDesc`、DLPack 类型和数据类型宽度及键值辅助函数 |

NPY 张量转储使用 `src/utils/cnpy.{h,cc}`，由图处理库链接的 `spine_utils` 提供，不属于独立 Core 或其 JIT 工具包。

该层通过自动检查限制依赖范围。

* 允许依赖 C/C++ 标准库、pthread/rt/atomic/dl、fmt 及 外部 `libspert.so.1`。
* 禁止依赖 onnxruntime、absl、Paddle、onnx/protobuf 和 glog/gflags。

审查边界时，检查 `src/core/` 内运行时核心代码是否引入禁止项。
使用 `nm -D -C` 查看 `libspacemit_core.so` 定义及引用的动态符号。
`-C` 可还原 C++ 名称，便于识别 `absl::` 等命名空间。

### 1.1 内存分配与所有权

分配器由 SpeRT 提供。SDK 客户端包含外部开发包的 `spert.hpp` 并链接 `-lspert`。
重新构建时，将 `spacemit::core::Alloc` 和 `spacemit::core::Free` 分别替换为 `spert::Alloc(bytes, kind)` 和 `spert::Free(ptr)`。
EP 张量头文件不再定义分配器、内存种类或对齐常量。主机内存分配使用 `spert_abi.h` 中的 `SPINE_CACHE_LINE` 对齐（64 字节）。

生成代码的 ABI 仍通过整数传递内存种类。
默认值为 `spert::kMemDefault`（0），MMZ 为 `spert::kMemMMZ`（2），已废弃的值 1 无效。
MMZ 后端不可用时，请求返回空指针。SpeRT 在释放时识别来源。只能释放该分配器返回的原始指针，不得释放内部视图或映射权重地址。

生成的模块通过运行时回调申请和复用缓冲区。回调在转换为 `size_t` 前检查带符号大小，处理分配返回空指针的情况，阻止异常跨越生成代码 ABI。执行器或运行上下文持有内存至最后一次使用或销毁。

## 2. EPC bundle（Schema 版本 1）

```text
<bundle>/
  model.so             生成的 Forward DSO
  model.json           结构化执行清单
  weights.safetensors  预打包的常量区，无常量时省略此文件
```

旧版部署包须用匹配的编译器重新生成。当前 JSON 清单采用 Schema 版本 1，生成代码的运行时 ABI 版本为 1。导出与运行时目标都将仅含头文件的 nlohmann/json 作为私有构建依赖。

`model.so` 导出 `SpineTileCompilerForward_<hex>`、`SpineTileCompilerForwardPrepare_<hex>` 及生成代码的 ABI 版本符号。
Init 在编译期执行并打包常量内存区，其 DSO 不随包发布。运行时不重复执行 Init，也不重新打包权重。
参见 [bufferization.md](bufferization.md)。

设置提供程序选项 `SPACEMIT_EP_EPC_KEEP_SOURCE=1` 后，部署包还会包含编译时实际使用的 `model.so.cc`、`model.init.cc` 以及生成的共享头文件。
这些产物仅供调试，运行时不加载。请求保留的源文件缺失时，编译会在发布前失败。

### 2.1 结构化清单与兼容性

[spine_epc_bundle.schema.json](spine_epc_bundle.schema.json) 为生成工具、CI 和外部使用者定义结构。
运行时无需 JSON Schema 库，先检查必需和允许的键及类型，再检查执行语义。
构造对象前拒绝重复的 JSON 键，同时拒绝原始 NUL 字节及含转义 NUL 的张量名。JSON 最多嵌套 64 层。

| 字段 | 含义 |
| --- | --- |
| `schema`、`schema_version` | `spacemit-aot-bundle` 和整数 `1` |
| `runtime_abi` | 整数 `1`，加载器还会检查生成的 DSO 版本标记 |
| `producer` | 供诊断使用的 `ep_version` |
| `region` | `id` 和生成的入口符号 `symbol_hex` |
| `target` | `core_arch`、`arch_info`、`grid_size`、`scratch_bytes`、数组 `kernel_caps` 和 `march` |
| `instrumentation` | 布尔值 `profiling` 和 `dump` |
| `io` | 有序的 `inputs` / `outputs` 描述符，记录名称、数据类型、形状、步长和字节数 |
| `weights` | 固定的文件名与张量名、内存区的 `bytes` 及含文件头在内的**完整文件**的 SHA256 |
| `constants` | `{index, offset, bytes}` 视图数组，偏移相对于常量内存区起点 |
| `code` | 固定文件名 `model.so` 及其 SHA256 |
| `arenas` | 每个上下文的 `forward_bytes` 和 `site_count` |
| `extensions` | 可选的不影响语义的注解对象，接受后忽略 |

所有 64 位整数均写为规范的非负十进制**字符串**，包括大小、维度、元素步长、常量索引和 `region.id`。
`arch_info` 使用带 `0x` 前缀的十六进制字符串。这样在用浮点数表示 JSON 数字的工具中也能保留完整位宽。
版本、运行时 ABI 和网格大小仍为 32 位 JSON 整数。safetensors 文件头独立采用其标准数值编码。
运行时同时按 `int64_t` 和 `size_t` 限制分配大小，检查几何参数和表大小运算是否溢出。

顶层 `extensions` 对象以外的未知键均报错。扩展不能改变执行或准入行为，也不会保留供改写。新增必需行为须变更 Schema 版本。
输入输出数组按 ABI 顺序排列。常量索引必须恰好覆盖 `[0, constants.size())`，不能重复或缺失。
名称按 `constant_<index>` 推导，不序列化。

TileCompiler 按已有 ONNX CLI 和部署包约定，将逻辑 BOOL 端口导出为 `uint8`。
加载器仍同时识别 `uint8` 和 `bool` 描述符。外部标量端口和未知秩端口会导致导出失败。常量内存区内的零秩常量仍合法。

运行时支持 `float16`、`float32`、`float64`、`int8`、`uint8`、`int16`、`uint16`、`int32`、`uint32`、`int64`、`uint64` 和 `bool`。
各类型对应 `DLDataType` 标量，`lanes = 1`。秩由 `shape` 推导，必须是 `int32_t` 可表示的正整数，每个维度的长度均为正。
`strides` 包含规范的行主序元素步长，包括单例轴。`bytes` 为各维长度与类型宽度之积，计算时检查溢出。
每个解析出的输入或输出对应一个 `SpineTensorDesc`，使用 CPU 设备 0、零字节偏移、64 字节对齐，`mem.data` 为空。
模型加载期间，清单持有只读名称、形状与元素步长。调用方每次调用时复制 `mem` 并绑定自己的缓冲区。

### 2.2 不透明的 safetensors 常量内存区

[safetensors 格式](https://github.com/safetensors/safetensors#format) 依次包含 8 字节小端头长度 N、N 字节 JSON 文件头和数据缓冲区。
仅有一个张量 `spine.constant_arena`，类型为 `U8`，形状为 `[arena_bytes]`，数据偏移为相对于缓冲区的 `[0, arena_bytes]`，覆盖整段缓冲区。
内部空隙和别名关系逐字节保留，不分别表示为 safetensors 张量。外部工具可以检查容器，看到的是预打包字节，无法直接取得原 ONNX 权重张量。
可选的 `__metadata__` 仅含字符串提示，不参与运行时执行决策。执行约定以清单为准。

写入器用空格填充文件头，使 `8 + N` 为 4096 的倍数。读取器要求 `data_start % 64 == 0`，每个常量偏移都按 64 字节对齐。
分配文件头前先校验 N（上限 1 MiB），再校验 U8、秩、形状和偏移，并要求 `file_size - data_start == weights.bytes`。
单个张量必须覆盖整个缓冲区，额外张量和尾部多余数据均被拒绝。清单中的常量视图允许重叠。

运行时只读映射**整个文件**，在 `mapping_base + data_start` 处访问常量内存区，不假定操作系统页大小为 4096 字节。
映射基址和长度与常量区基址和长度分别管理，解除映射时覆盖整个文件。`copy_weights` 仅将常量区读入模型私有的对齐存储，无需 mmap。
两种模式都在可能失败的校验阶段保持所有权，以便失败时清理已分配或映射的存储。模型加载期间文件必须保持不变。

指针表按槽位索引以 `arena_base + constants[i].offset` 重建。
写入器序列化生成该单元时使用的同一份 `SpineEmitCRequest`，无需重建图或生成新的 Load 入口。

### 2.3 无常量的情况

`constants` 数组为空时，既没有 `weights` 字段，也没有权重文件。数组非空时必须有非空常量区和权重字段。这样可以区分无常量区和损坏的空权重文件。常量数量只取自数组长度。

### 2.4 完整性策略与加载成本

`SpineModelOptions::weights_verification` 默认为 `SpineWeightsVerification::kVerifyFull`，按 `weights.sha256` 校验完整 safetensors 文件的 SHA256。
显式选择 `kSkipWeights` 只跳过该摘要。两种策略始终校验清单语义、容器布局、文件长度、常量对齐及 `model.so` 摘要。策略枚举值无效时失败。
清单本身仅做结构和语义校验，没有自摘要或签名。哈希可发现文件与清单不一致，不能证明来源真实。

`WeightsDigestVerified()` 指示权重校验是否成功，跳过校验或没有权重时为假。
`SpineModel::Info()` 区分 `weights_digest=verified`、`skipped` 和 `absent`。
对于可信且不可变的产物，运行工具提供 `--no-verify-weights` 选项。

完整哈希必须读取整个权重文件，会削弱 mmap 延迟加载的收益。单纯转换容器无法保证加载加速。
跳过权重摘要可减少加载工作，但会失去这项完整性检查，也可能将缺页开销推迟到首次 Forward。运算和打包行为不变。

## 3. 共享与执行

不同进程可以加载同一部署包，在各自的会话中运行。同一进程的线程可以共享不可变的 `SpineModel`。每个调用方创建自己的 `SpineRunContext`，由它持有一次运行所需的可写状态。

| 资源 | 持有者 | 说明 |
| --- | --- | --- |
| 清单、输入输出描述符、后端句柄 | `SpineModel` | Load 后只读 |
| `weights.safetensors` 映射和常量内存区 | `SpineModel` | 只读，默认为 `PROT_READ` |
| 常量指针表 | `SpineModel` | 借用映射，每次运行无需复制 |
| `model.so` 句柄及其三个符号 | `SpineModel` | 最后一个共享引用释放时关闭 |
| 运行时上下文、中间内存区和指针表 | `SpineRunContext` | ForwardPrepare 为每个上下文单独分配 |
| 整算子调用点表 | `SpineRunContext` | 原由 Init 构建，跳过 Init 后改由运行上下文负责 |
| 按 ID 管理和普通分配的记录表 | `SpineRunContext` | 两张表分别管理两种生命周期 |

只要仍有运行上下文使用模型状态，该状态就保持有效。

### 3.1 运行上下文

同一 `SpineRunContext` 每次只允许一个调用方使用。每次 `Run` 都获取一个 SpeRT 流，并在启动前核对工作线程数与编译时的 `grid_size` 是否一致。

### 3.2 所有权与销毁

跳过 Init 后，主机端接手三项职责，每项都有唯一的负责方。

* **常量指针表**由 `Load` 发布，所有上下文借用。
* **整算子调用点表**由每个上下文在 `ForwardPrepare` 前分配并清零。各调用点的 Prepare 根据槽位是否为空决定是否构建上下文。如果未清零，算子可能使用无效指针。
* **各调用点的算子上下文**在运行上下文销毁时释放，与 EP 路径中生成的 Init 对应。

两类 ABI 分配各有独立记录表。`alloc_with_id_fn` 分配的块按 ID 复用，随 ID 表销毁而释放。
`alloc_fn` 分配的块在另一张表中跟踪，由持有者释放。合并两表会破坏前者跨代复用和后者由所有者负责释放的约定。

每个整算子调用点使用一块原始元数据存储（通过 `alloc_fn` 管理）。
生成的 `ForwardPrepare` 入口在准备好所有调用点后调用一次 `BindContribOperatorWorkspace(runtime, 6000)`。
这套公共逻辑统计 Attention、SwinAttention、RotaryEmbedding 及后续扩展算子的所有调用点，取每线程外部临时空间需求的最大值，通过 `alloc_with_id_fn` 最多分配一块按 ID 管理的共享存储（`kContribOperatorWorkspace = 6000`）。
所有调用点使用统一的每线程步长，使线程在各组间使用互不重叠的切片，每个上下文复用一个池。串行 Prepare 先验证和配置局部候选，再发布槽位。
原元数据块足够大时复用，失败时保留旧槽位和元数据。普通分配表移除成功释放的块，销毁时只释放最终发布的调用点块。托管表负责释放共享工作区。
Forward 不做分配或释放。正的 `num_threads` 表示 Attention、Rotary 等使用工作区的扩展算子预先准备的线程容量。
零值沿用旧 TCM 或参考路径，不持有外部线程工作区池。

即使构造中途失败也会执行清理。首次分配前运行上下文已持有自身状态，因此 `ForwardPrepare` 失败时通过与正常上下文相同的析构函数释放资源。

## 3.3 调用方接口

C 和 C++ SDK 均包含 `spacemit_epc.h`。两者共用 `spacemit_ep_core.h` 中定义的 `SpineTensorDesc`。
描述符包含名称、逻辑字节数、对齐要求及一个 `DLTensor`。解析后的清单保存这些描述符，并持有名称、形状及步长存储。元数据查询与 `Run` 使用同一组描述符。
查询返回的元数据中数据指针为空。调用方复制 `mem`，并在副本中绑定当前数据地址。借用的元数据在会话或共享模型状态的生命周期内只读。

C++ 客户端使用 `spacemit::epc::SpineModel` 和 `SpineRunContext`。
`Run` 接收 `const DLTensor *` 数组。同步调用结束前，调用方须提供大小足够、互不重叠且按 64 字节对齐的缓冲区。
步长数组为空表示紧密布局，显式指定时必须匹配清单中的元素步长。运行时在启动前检查设备、偏移、形状、数据类型、对齐及地址范围。

SDK 和编译工具包分别在 `include/dlpack/` 与 `ccpkg/include/dlpack/` 下提供固定版本的 DLPack 头文件及许可证。
编译器 CLI 为 `epc_cli`，私有编译驱动声明在 `tools/epc_cli/spine_epc_compile.h`。

<a id="4-deploying-a-bundle"></a>

## 4. 部署 EPC bundle

DLPack C 适配器报告的 ABI 版本为 **2**，沿用原 C 函数名。使用 DLPack 调用签名前须检查适配器 ABI。
C++ 模型和运行上下文符号位于 `spacemit::epc`。生成的区域 ABI 版本为 **1**，整算子注册表 ABI 版本为 **4**。
请用匹配的发行版本重新生成部署包与 JIT 单元，并重新构建原生 SDK 调用程序。

CMake 根据 `VERSION_NUMBER` 推导共享库版本及 SONAME。
同一发行版提供 `libspacemit_epc_runtime`、`libspacemit_core` 和 EP。
Schema、生成代码、注册表及 SDK 各自独立编号。

`libspacemit_epc_runtime.so` 通过 SONAME 依赖 `libspacemit_core.so` 和 `libspert.so.1`，并依赖 libc/libstdc++/libdl。
部署设备必须能解析这两个 SONAME，部署包不内置核心库。

运行时**不检查**核心库版本。清单中的 `ep_version` 和 `kernel_caps` 仅供人工比对，不影响执行。
部署时使用的核心库若与生成部署包时的版本不同，数值结果可能在没有提示的情况下发生变化。这是已知并接受的限制。

## 5. 生成 EPC bundle

`tools/epc_cli/` 中的编译逻辑分成两部分。

* `spine_epc_export` 是进程全局的内部导出接收端，即使禁用 CLI 工具也会链接进 EP，不依赖 ORT、CINN 或 JSON。
* `epc_cli` 是可执行程序，内含私有编译驱动和部署包写入器，负责组装会话、模型准入和发布。
  它通过 ORT 公开插件 API 注册 EP 库、添加设备并使用 EP 持有的导出接收端。
  可用 `SPACEMIT_EP_LIB` 选择插件库，否则加载器解析 `libonnxruntime_ep_spacemit.so`。

共用的格式、JSON 与 safetensors 辅助函数位于 `src/epc_runtime/`，运行时不依赖编译器或工具头文件。
主项目始终构建 CINN、`src/CMakeLists.txt` 中定义的 `onnxruntime_ep_spacemit` 共享目标和独立 EPC 运行时。
ORT 适配层源码位于 `src/frontend/onnxruntime/`。
CLI 另需启用 `SPACEMIT_EP_BUILD_TOOLS`，EP 和 EPC 的 Python wheel 仍可分别选择。
内部 `cmake/spine_ccpkg_runtime` 项目为编译工具包构建设备核心库，无需目标端 ORT、ONNX 或 CINN。

编译会话禁用 ORT 的 `WeightBiasQuantization` 变换。
TileCompiler 已为原生 INT8 Conv/Gemm 准备实数域 FP32 偏置。
ORT 如果先计算 `Round(bias / (input_scale * weight_scale))` 再转为 INT32，量化码值超出 INT32 范围时就可能破坏有效的浮点偏置。
保留原始偏置还可避免一次多余舍入。其他 ORT 优化仍启用，源模型中显式的偏置 DQ 保持原语义。
调用方未提供优化器排除列表时，C++ SpacemiT 会话辅助函数和 `onnx_test_runner` 的 SpacemiT 路径默认采用此策略。显式列表优先。
该变换也处理浮点权重初始化器。直接添加插件设备的客户端须在创建会话前通过 ORT 会话选项禁用该变换。收到提供程序选项时，已无法撤销分区前的改写。

插件的 Compile 回调导入融合图，通过 ORT 张量 API 读取不可变初始化器。Tile EPC 在同步 Init 和导出期间借用已对齐的数值数据。
即使只物化元数据，区域指纹仍包含原始 TensorProto 的 raw_data 字段标签、编码长度和数据。未对齐的值使用自有存储。
目标特化后仍在使用的有序初始化器列表同时提供生成的 Init 源索引和临时地址数组。索引与部署包中的预处理视图相互独立。
运行时输入（包括默认值可覆盖的输入）只提供静态形状和数据类型。形状依赖运行时取值则编译失败。
两种主机架构的导出接收端都选择仅编译模式，由一个临时编译器实例同步导出区域。接收端在返回前用完输入输出元数据及常量内存区，随后即可释放实例，无需创建执行器池。
ORT Compute 回调和直接调用执行器 Predict 均拒绝推理。

TileCompiler 生成并链接两个单元。编译器只加载主机端 Init，将权重打包到常量区，随后与设备端 Forward DSO 一起导出。
目标运行时负责 ForwardPrepare、工作区及设备执行。
MLIR 导出原始的对齐初始化器槽供运行时绑定，详见 [MLIR 后端](../mlir_backend.md)。
区域符号取自图拓扑、属性、张量类型和初始化器内容的确定性哈希，不依赖 ORT 的融合节点名。常规 JIT 保持进程内执行流程。

TileCompiler 在 Init 成功后只读导出常量区。必须在打包**之前**清零。若在打包后清零，已打包的权重会被零覆盖，部署包虽内部一致，结果却是错误的。

仅编译驱动将区域的两个生成单元分别构建为两个 DSO（参见 [bufferization.md](bufferization.md)）。Init DSO 负责打包常量区，不能链接进随部署包发布的 DSO。

输出按事务发布。所有文件先写入目标旁的暂存目录，只有整个模型通过准入、CreateSession 成功且恰好导出一个区域后才整体替换。写入器发布前通过运行时解析器校验清单。失败时原部署包保持不变。

### 5.1 编译和运行工具

`epc_cli` 的源码为 `tools/epc_cli/spine_epc_cli.cc`，启用 `SPACEMIT_EP_BUILD_TOOLS` 时构建。
`scripts/build.sh` 在开发和发布构建中均启用此项。
该程序封装 `CompileSpineModel()`，每个选项对应 `SpineEpcCompileRequest` 的一个字段，所有失败信息直接来自私有驱动。

```
epc_cli --model model.onnx --output bundle-dir [--threads N] [--target NAME]
                     [--options 'KEY|VALUE ...' | --options FILE]
```

`--options` 以空白分隔的 `KEY|VALUE` 键值对或每行一对的文本文件传入会话级提供程序选项。这些值优先于对应 CLI 参数。
驱动保留 `SPACEMIT_EP_EPC_DIR`，用于指定按 `--output` 推导出的暂存目录。

通过 `--options` 传入 `SPACEMIT_EP_DUMP_TENSORS` 和 `SPACEMIT_EP_DEBUG_PROFILE`，分别在编译的部署包中启用分组转储与性能分析钩子。
两个选项可分别启用、同时启用或均不启用，互不影响。
生成的 `model.json` 在 `instrumentation.dump` 和 `instrumentation.profiling` 中记录实际设置。

编译驱动通过会话级提供程序选项传递设置，不修改进程环境。省略某项时沿用相应环境设置，显式提供时以选项值覆盖，并作为诊断文件前缀。
为张量转储和性能分析分别指定 `<bundle>.dump` 和 `<bundle>.profile` 形式的绝对路径前缀，可将诊断文件放在部署包旁，排除在暂存和发布内容之外。
销毁编译会话时，EP 将性能分析 JSON 写入 `<prefix>_<timestamp>.json`。
两种主机在编译期均不执行 Forward，因此运行时张量转储只在设备端生成。

这些开关决定编译时是否插桩。独立运行时要转储数据，还需设置 `SpineRunOptions::dump_dir`。
要记录性能，需将 `SpineRunOptions::profile_prefix` 设为非空，并使用已编译性能插桩的部署包。两者互不依赖。
与常规 EP 一样，运行时使用 `spacemit::core::SpineProfile`，在创建上下文时调用 `StartProfiling()`，每个逻辑分块的组调用 `StartPoint()` / `EndPoint()`，销毁上下文时调用 `EndProfiling()`。
输出沿用 `<prefix>_<YYYYMMDD_HHMMSS>.json` 命名和 Core 事件格式，包括名为 `tile_group_<id>` 的 `Kernel` 事件。
所有运行均有记录，包括预热。EPC 没有另建事件存储、JSON 写入器或清空与导出 API。若多个上下文可能使用相同文件名，调用方须提供不同前缀并确保父目录已存在。

设备端 Forward 编译器和 ISA 参数通过 `SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX` / `SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH` 指定，可用 `--options` 传入或设为环境变量。
优先级依次为显式提供程序选项、环境变量和后端默认值。显式空选项会屏蔽环境变量并选用默认值。以 `_CXX` / `_MARCH` 结尾的选项或环境变量名仍为设备别名。
同一优先级的规范名与别名取值相同则接受，取值不同则拒绝。编译器路径或 ISA 参数字符串内的空格会保留。

编译器分主机端和设备端。x86 主机自动从 PATH 依次查找 `g++`、`clang++`，不受设备端覆盖项影响。
在 rv64 上，JIT 和 EPC 都采用 `host_cxx = device_cxx`，包括显式指定的设备编译器。主机 ISA 参数仍按主机架构确定。
riscv64 的设备 ISA 参数默认为 `-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause`，可显式覆盖。
包含共享头文件和各架构库的工具包根目录由提供程序选项或环境变量 `SPACEMIT_EPC_DEVICE_CCPKG_DIR` 指定，例如 `--options "SPACEMIT_EPC_DEVICE_CCPKG_DIR|$CCPKG"`。
各架构的 `target.txt` 只包含 `machine` 和 `kernel_caps`，工具包元数据不含编译器默认值。
`kernel_caps` 始终包含 `scalar`，加速工具包也不例外，K3 为 `scalar,rvv,ime1,ime2`。

发布包提供已安装的 `ccpkg/` 和可重定位的 `cc_env.sh`。
x86_64 包同时包含主机和 riscv64 目标工具包，riscv64 包包含本机工具包。
可通过 source 加载 `cc_env.sh`，或用 `SPACEMIT_EPC_DEVICE_CCPKG_DIR` 传入解压后的工具包。
C++ 工具链和独立 spine-runtime 仍需单独安装。两种架构均提供预编译的 `tools/epc_aot/epc_cli`。
该程序通过 `LD_LIBRARY_PATH`（或 `$ORIGIN/../../lib`）从包内 `lib/` 目录加载 EP 和 ORT，无需另建 CLI 封装。
打包 EPC/CINN 安装树时，若缺少已安装的 CLI，打包直接失败。仅供仓库使用的 EPC 验证工具仍排除在外。

私有编译请求以提供程序选项携带插桩和设备工具链设置，不改变生成代码的运行时 ABI。当前没有公开编译 API。独立运行时客户端 ABI 见第 4 节。

`samples/epc_model_runner` 用于独立执行，**无需链接 onnxruntime 或 EP**。
它加载并运行部署包，可通过 `-c` / `--concurrency N` 并行运行多个上下文，并可将各输出写成原始字节文件。

```
epc_model_runner --model bundle-dir [--input name=file.bin]
                          [--runs N] [--warmup N] [-c|--concurrency N]
                          [--output-dir DIR] [--no-verify-weights]
                          [--dump-dir DIR] [--profile-prefix PREFIX]
```

仅在指定 `--output-dir` 时写出数据文件，否则为每个输出打印校验和。

运行工具用 `--profile-prefix PREFIX` 启用 Core 性能分析，无需其他开关，且与 `--dump-dir DIR` 相互独立。
省略时，分别从 `SPACEMIT_EP_DEBUG_PROFILE` 和 `SPACEMIT_EP_DUMP_TENSORS` 读取性能分析前缀及转储目录。
显式 CLI 值分别覆盖对应环境变量，显式空字符串禁用该项。环境变量未设或为空时保持禁用。来自环境变量的分析前缀与 CLI 前缀使用相同的上下文后缀。
运行工具在向运行时传递 `SpineRunOptions` 前完成此处理，直接使用 C++ 的调用方需自行提供选项。
单上下文输出为 `<PREFIX>_<YYYYMMDD_HHMMSS>.json`，多上下文时工具在各前缀后追加 `_ctx_<index>`，避免互相覆盖。
销毁上下文时写出分析结果。性能记录包含预热，与常规性能分析生命周期一致。计时汇总排除预热，测得的延迟包含性能分析开销。

例如，先用 `epc_cli --model model.onnx --output bundle-dir --options "SPACEMIT_EP_DEBUG_PROFILE|$PWD/bundle-dir.profile"` 编译，再运行 `epc_model_runner --model bundle-dir --profile-prefix model_profile`。

此路径用于整模型编译与端到端验收（见 `test/e2e_models/`），验证编译出的部署包离开原进程后仍可独立加载并产生正确数值。

未指定的输入按固定字节序列填充。运行前，程序打印目标、网格和输入输出签名。

程序还报告延迟及工作集，便于比较不同运行。

* 每个上下文报告计时调用的 `min / mean / median / p90 / max`。使用多个上下文时还对全部样本汇总相同指标，便于观察并发带来的额外开销。
* 计时前执行不计入统计的 `--warmup`（默认 1 次）。新上下文首次运行须调入内存区和指针表所在页面，这部分一次性开销单独测量，不摊入平均值。
* 从 `/proc/self/status` 读取峰值和当前工作集（`VmHWM` / `VmRSS`）。`VmHWM` 是整个进程生命周期的峰值，结束时读取一次。
  与 `VmRSS` 的差值可用于估计运行上下文的内存开销，供容量规划参考。
  以 yolov8n.q 为例，单上下文峰值为 46.7 MiB，四个上下文为 75.0 MiB。

在 QEMU 下，这些数值反映模拟器的资源消耗，仅适合在相同环境下比较两次运行，不代表目标设备的开销。

编译驱动支持上述 x86 到 RISC-V 的交叉导出。模型运行程序必须在部署包对应的目标硬件或兼容模拟器上执行。

## 6. 完全支持的图如何分区

若图中全部节点都通过 EP 能力检查，且总准入分数达到现有阈值，EPC 编译优先生成单个区域，包括互不连通的受支持组件。
整图选择可绕开运行时分区对 RotaryEmbedding 输入等共享缓存使用的扇出和深度启发式规则。
初始因仅含常量而跳过的节点在走整图路径前也会显式检查能力，但不计入准入分数。部分支持的图沿用原分区器，常规 EP 执行策略不变。

较大的生成区域可能超过运行时默认的 16 KiB 协程栈。
LightGlue depth-9 部署包应设置 `SPERT_STACK_BYTES=131072`，与现有 TileCompiler 端到端配置一致。
仅生成的工作线程栈帧就约为 27 KiB。清单中的临时空间大小只描述内核所需的临时内存，不为协程栈预留空间。用法如下。

```bash
SPERT_STACK_BYTES=131072 epc_model_runner --model bundle-dir \
  --input keypoints=keypoints.bin --input descriptors=descriptors.bin \
  --output-dir outputs --warmup 0 --runs 1
```


<a id="python-inference"></a>
<a id="python-inference-spacemit_epc"></a>

## 用 spacemit_epc 进行 Python 推理

`spacemit_epc` 在当前进程加载并执行已有的 EPC 部署包。
它以 `spacemit-epc` 单独发布，与 ORT 集成包 `onnxruntime-ep-spacemit` 分开。
要求 Python >= 3.9 和 NumPy >= 1.21，Python 模块旁附带匹配的 `libspacemit_epc_runtime.so.<ep-major>` 和 `libspacemit_core.so.<ep-major>`。SpeRT 由系统或外部安装提供。
打包时根据 EP 版本推导后缀，适配器加载 wheel 内唯一的运行时。推理无需导入 Python ORT，也无需 EP DSO、编译器或 ccpkg。
该平台 wheel 要求兼容的 Linux 架构及系统 C/C++ 运行时，不保证 manylinux 可移植性。部署包须匹配当前后端。
混合进程仍遵守原生 SONAME 解析规则。

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("bundle") as session:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    image = np.load("input_0.npy")
    result = session.run(None, {inputs[0].name: image})
    selected = session.run([outputs[0].name], {inputs[0].name: image})
    print(session.grid_size)  # Read-only compiled worker count.
```

`get_inputs()`/`get_outputs()` 返回不可变的 `NodeArg` 描述符列表，每项有 `name`、`shape`（元组）和 `dtype`（`numpy.dtype`）。
`run(output_names, input_feed)` 要求输入名与清单完全一致。
值须为形状精确匹配、数据类型使用本机字节序的 NumPy 数组，不隐式转换类型或预处理。非连续或未对齐的数组会复制到已对齐的原生输入输出存储。
同步运行返回前须保持输入不变。`None` 按清单顺序选择全部输出，也可用序列选择并调整返回顺序，原生运行时仍计算整图。
返回数组拥有自己的内存，后续运行或 `close()` 后仍有效。

每个会话只加载一次，持有一个模型和一个上下文，复用已对齐的原生输入输出缓冲区。Python 保护范围包括输入准备、Run、输出复制及关闭。
同一会话并发运行或关闭会抛出 `RuntimeError`。各进程分别创建会话。ctypes 原生调用期间释放 GIL。
显式 `close()` 幂等，上下文管理器保证按时关闭，遗弃的会话也有终结器。已关闭的会话再次推理会报错，已复制的元数据仍可用。

可选构造参数 `dump_dir` 和 `profile_prefix` 直接映射到 `SpineRunOptions`。部署包必须已编入相应插桩。
运行时检查是否允许性能分析，转储则要求编入转储钩子。性能分析在关闭时完成，建议使用上下文管理器。
Python 校验错误抛出 `TypeError`/`ValueError`，原生加载或执行失败抛出带运行时诊断的 `RuntimeError`，缺失或不兼容的共享库触发 `OSError`。

### 构建独立 wheel

在已配置的主机或交叉构建目录中执行以下命令。

```sh
cmake -S . -B "$BUILD_DIR" -DSPACEMIT_EP_BUILD_EPC_PYTHON=ON
cmake --build "$BUILD_DIR" --target spacemit_epc_python_wheel -j
python3 -m pip install "$BUILD_DIR"/epc_python/dist/spacemit_epc-*.whl
```

`SPACEMIT_EP_BUILD_EPC_PYTHON` 的初始默认值与 `SPACEMIT_EP_BUILD_PYTHON` 一致，可独立于 ORT Python wheel 启用。
构建主机需要 setuptools 和 wheel，打包解释器无需目标 Python 开发头文件。
`py3-none-linux_<arch>` wheel 包含 ctypes 代码，不含 CPython 扩展。交叉构建的 wheel 在目标端安装。
CMake 安装及发布打包均将生成的 wheel 放入 `python/`。

### C 适配器边界

C 客户端使用 SDK 前先比较 `SpacemitEpcAbiVersion()` 和 `SPACEMIT_EPC_ABI_VERSION`。
`SpacemitEpcCreate` 持有模型及运行上下文。
`SpacemitEpcGetTensorInfo` 写入 `SpineTensorDesc`，其中的数组和名称在 `SpacemitEpcDestroy` 前一直有效。

`SpacemitEpcRun` 的两个数组均按清单顺序接收 `const DLTensor *`，直接绑定及存储要求与 C++ 运行时一致。
Python 和模型校验工具在调用 Run 前准备对齐的缓冲区。C 调用方须将 Destroy 与所有句柄访问同步。
状态接口在内部处理 C++ 异常，并通过调用方的错误缓冲区报告错误。
