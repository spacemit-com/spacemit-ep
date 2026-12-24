# SPE Kernel ABI 与 CodeGen 代码生成契约（逐内核说明）

## 实数输出的 INT8 MatMul

`pd_op.matmul` 可以同时具备 `precision=int8`、`out_dtype=FLOAT16/FLOAT32` 和空的输出编码槽位。
常量权重算法使用现有的 15 参数 `spe_mmt4d_quantize<int8_t,int8_t,out_type,m16n32k16,false,
EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>` ABI。
`spe.out_dtype` 独立于 `spe.dtype`（INT8）选择实际模板和产物。

缩放因子和偏置数据保留 FP32。缩放因子为 `F_scale*W_scale`，偏置使用实数单位。仍附带 INT32 列和校正。
不加载输出零点，MinMaxClip 使用浮点字段。输入打包和 RHS 步幅仍按 INT8 字节数计算，输出步幅则乘以 FP16/FP32 输出宽度。
偏置的 DQ、Concat 和可选 Add 归 `module_init` 处理，不在优化阶段局部拼接数据。
依据前端显式近似策略，这种直接后处理省略私有中间值的 INT8 舍入和饱和。

## LayerNorm 工作空间与有效归一化行

`spekernel_ext::spe_layernorm_nc<T>` 在原有的字节步幅 NC ABI 末尾追加可为空、当前未使用的 `void *workspace`（共 16 个读参数）。
`spe_layernorm_quantize_nc<int8_t>` 沿用前 15 个参数，gamma/beta 为 FP32，再依次传入输入缩放因子、输入 int32 零点、输出缩放因子、输出 int32 零点和工作空间（共 20 个参数）。
注册的标量和 RVV 实现复用一行 FP16 数据执行 DQ、归一化和 Q。标量实现原地调用 FP16 LayerNorm。
RVV 将 DQ 与统计、仿射与 Q 分别融合为两轮遍历，保留有序归约和两处 FP16 舍入边界。
外部 FP32 仿射参数每次调用转换一次，写入另外两段各含 C 个元素的 FP16 存储。
统计和仿射运算保持 FP32（C > 1 时方差和平方根使用双精度）。工作空间按半精度对齐，与操作数互不重叠。
带校验的公共 `LayernormQuantizeWorkspaceElements(C)` 返回 3*C 个 FP16 元素，供 F16 lowering 分配和每线程 6*C 字节的暂存预算共用。
浮点 LayerNorm 仍为零暂存预算。

逐张量 INT8 `dequantize_linear` 的结果为 FP16 时，以 `spe_dequantize_2d<int8_t,_spe_fp16_>` 形式调用现有的十参数 2D ABI。
缩放因子保持 FP32，内核在寄存器中直接转换至 FP16 输出，无中间 Cast 或 FP32 张量。
其他半精度输出的 DQ 形式保留原有合法化流程。

LayerNorm 取 `C=product(shape[axis:])`。所有归一化后缀维度必须能折叠为同一个正物理通道步长。
输入与输出的步长和前缀行距各自独立，仿射参数保持稠密。内核 ABI 不变，接收已校验的几何信息。

LayerNorm、Softmax 和 LogSoftmax 从 `IntersectRegions(iteration_region, defined_region)` 推导有效的独立行。
单独用于证明的矩形将 LayerNorm 整个后缀（Softmax 的一条归约轴）扩展至完整逻辑区间，同时保留整个区域的空性。
仍须执行原有访问和所有权证明，不允许只处理有效归约轴的一部分。内核计数、偏移、循环边界和非空保护条件均使用有效行，不能使用补齐容量。


分段视图重定向只改变边界张量的物理偏移和步幅，不改变内核 ABI 或 `ir::Call` 参数顺序。
`AcceptsSectionStorage` 默认允许，仅要求 Softmax/log_softmax 输入槽位 0 从指定轴开始的后缀连续，以及 YoloDecode 原始输入槽位 0 从轴 1 起后缀连续。
后一条件要求除批次外各维全稠密，与布局无关，NCW 和 NWC 都满足。辅助输入和输出不受这两个输入策略限制，单例轴忽略不产生位移的步幅。
LayerNorm 在建立别名或重定向前还要校验输入输出后缀可折叠且仿射步长为一。后缀不兼容时沿用已有的稠密物化路径，不改变生成参数的数量或顺序。
Softmax 和 LogSoftmax 共用 CN 行批处理，物理行距独立。其他独立轴保留显式循环，避免将外层间隙计入逻辑归约长度。
两者使用下述同一工作空间契约。各 lowering 仍须遵守实际存储契约。
例如，逐点操作必须按所有输入输出的共有连续后缀决定向量长度，像素间隙留在外层循环。
DirectConv 特征打包按逻辑 input_channels 限制读取，不能按目标行距扩大逻辑尾块。
完整规划条件与事务回退见[Bufferization](bufferization.md#split--slice-分段存储族重定向)。

## 统一显式调用契约

Softmax 和 LogSoftmax 与扩展归约共用二维字节步幅 memref。
九个有序参数为 `input, input_offset_bytes, input_strides_bytes, output, output_offset_bytes,
output_strides_bytes, c, n, workspace`。
两个步幅数组分别由 `MakeSpeArray({row_pitch_bytes, sizeof(T)})` 构造，两个视图保留各自的形状。
每次调用归一化 `c` 个相互独立、各含 `n` 个元素的分布。

| 归一化轴 | 扩展布局 | 行距 | FP32 工作空间容量 |
| --- | --- | --- | --- |
| 非末轴 | NC `[n,c]` | 归约轴的物理步幅 | `c_capacity * (n+1)` |
| 末轴 | CN `[c,n]` | 前一轴的物理步幅，一阶时为 `n*sizeof(T)` | `n+8`，含 RVV FP16 批次最大值槽位 |

lowering 证明工作线程拥有完整归约轴，通过两个已绑定存储映射计算偏移。NC 将每个列块裁剪至有效宽度，保留原有行距。
其他轴仍用显式循环跨越物理间隙。空闲线程通过保护条件跳过调用。
`SoftmaxWorkspaceElements(nc,c_capacity,n)` 决定可复用暂存区的大小。
LogSoftmax 用它保存中心化的 FP32 logits 并稳定计算 logsumexp。

注册表对 FP32/FP16 存储选择标量或 RVV。EmitC 同时按作用域和名称解析声明。
公共 `spekernel` Softmax 入口保留原有标量行距参数。
部署新版 core 前须重新生成 JIT 代码，并重新导出包含旧 `spekernel_ext` Softmax 或 LogSoftmax 调用的 EPC 包。

SPE lowering 通过 `MakeSpeCall(func_name, reads, writes, attrs)` 生成统一的 `ir::Call` 表示。
`reads` 是完整且按 ABI 排列的运行时参数，`writes` 是依赖分析、分配和验证使用的副作用集合。
lowering 同时写入 `spe.name_space` 与 `spe.func_name`，`arch_space` 则由 EmitC 根据目标架构和调用属性选择。
EmitC 只查注册表、选择架构和模板，并按 `reads` 顺序生成参数，不根据张量形状、缓冲区或内核名重建偏移、步幅、几何或后处理参数。

`MakeSpeArray` 生成可嵌套、可复制和可遍历的 IR 值，渲染为 `std::array<int64_t, N>{...}`，元素表达式保持 lowering 时的顺序。
后处理使用不可变链。
`MakeSpeEpilogue()` 初始化结构，连续的 `MakeSpeEpilogueUpdate(previous, field_path, value)` 分别表示单个字段赋值。
驱动程序依据链中表达式的循环依赖安排声明和更新位置，EmitC 不推断不变性。

### 每次编译的产物清单

`SpeKernelTarget` 将逻辑架构与可用的 RVV/IME1/IME2 产物配对。
原生调用者默认使用 `NativeSpeKernelCapabilities()`。
交叉编译器通过 `Target`、`TargetCapabilities`、循环调度分析和 EmitC 请求显式传递所选设备套件的清单。
Permute 分块选择和 ABI 选择器使用同一组合，包括清除 IME 但不改变清单的纯向量副本。
原生 JIT 和交叉 EPC 交替执行时，不改变进程级选择器状态。

前向选择器使用设备组合。初始化选择器使用当前机器的组合，保留已由 lowering 确定的设备打包几何。链接时只保留实际编入原生 core 的产物。

### `spine_init` 的有序准备与绑定

`spine_init` 接受调用 SPE 的 Evaluate 语句、嵌套的宿主串行 For 语句及显式的顶层无分块 Schedule 准备组。
循环边界必须是静态整数，迭代次数为正，现有 CodeGenC 约定为 `for (int32_t i = min; i < extent; ++i)`。
并行循环、未知标量变量、嵌套的有副作用调用及其他语句类型均显式报错。请求构造与 EmitC 共用同一有序结构校验器。
渲染时展开通过校验的准备组，保留其串行循环作用域。

每个语法上的生产者都至少写入一个张量值。每个值在所有循环之外独立分配，生命周期覆盖整个会话。
来源可以是外部初始化器或先前**已经完成的顶层语句**的输出。循环产生的张量在整个外层循环结束后才可用。
同一循环内的其他生产者不能将它当作完整张量使用。此规则排除部分初始化依赖和循环携带依赖。
请求构造和渲染都会根据当前语法树重新校验完成状态，即使结构变化后调用顺序没变也要校验。

常量 Concat 等多区段准备使用单个显式 Schedule 组，声明完整缓冲区读写，不绑定迭代。
只有在同一组的同一个完成周期内，多个调用才可写同一张量。普通循环及不同组中仍拒绝重复生产者。整组完成后才可消费输出。
未声明的访问、已声明但未写入的输出、嵌套组及过早读取均被拒绝。
参见[Bufferization](bufferization.md#constant-concat-preparation)。

依赖发现涵盖标量加载和指针偏移表达式内部的依赖。每个来源记录读参数索引、规范张量标识，以及初始化器索引或已准备常量索引，两者只能有一个。
每个输出绑定单独校验，先按调用的词法顺序，再按张量值 `write_args` 的顺序排列。每个绑定都记录完整来源列表。所有目标都绑定后才校验读取。
单独出现的目标地址不算来源，加载同一调用的任一输出仍属非法。不论输出数多少，原 IR 的每个调用只渲染一次。
完整一致的替换映射使所有调用和归纳变量在原作用域内生成。Init 保留宿主安全的内核分派和现有运行时 ABI。

目标是 `kInternal` 值。
`module_init` 导出的值绑定到其前向张量槽位，私有的准备中间值没有前向槽位（`tensor_slot == -1`），使用独立常量缓冲区条目。
两者均使用执行器的会话级内存池。只有实际 yield 结果进入前向槽位映射，不能将语句顺序作为 yield 序号。

张量和缓冲区名称使用同一前导下划线规范化规则。两者的值、角色和外部索引必须一致。
来源缺失、提前读取未来的内部值、输入输出角色不合法、重复写入、未知张量标识、绑定冲突或内核参数个数无效，均在构造请求时失败。
EmitC 在渲染前检查记录的输出、来源标识和顺序。

`pd_op.assign_value` 分配预备缓冲区，调用的读参数将该缓冲区指定为目标。源指针取自生成模块中的静态字面量存储。
填充、复制、打包、算术准备和 ColSum 使用同一渲染器。

### `spe_mv`（SE 全连接层权重）

显式读参数仍为 `(vec, weight, bias, out, k, m, epilogue)`。
`spe.dtype`、`spe.nb`、`spe.kb`、`spe.epilogue_type` 和 `spe.perm_inner` 属性共同确定内核契约。
偏置使用计算 dtype。EmitC 直接渲染这些属性，不根据张量形状重建布局。

`nb=kb=1` 表示普通 `[m,k,1,1]` SE 权重。
打包全连接层要求 group=1、KB=8，FP32 使用 NB=16，FP16 使用 NB=32，各层逻辑块数均须校验。
`perm_inner=false` 对应 FP16 `[1,ceil(m/32),ceil(k/8),32,8]`，`true` 对应 `[1,ceil(m/nb),ceil(k/8),8,nb]`。
两个全连接层必须共用分块和布局。

所有布局和架构都使用 `spe_mv<T,nb,kb,epilogue,perm_inner>`。
EmitC 只声明该模板，始终生成第五个参数，包括行主序和 IME2 内层为 K 的权重所用的 `false`。
四参数符号已移除，客户端和生成模块须重新构建。内层为 N 时选择 `perm_inner=true` 的 RVV 或标量产物。
FP16 特化在 IME2/VLEN1024 目标上选择 false 布局，其他目标上选择 true 布局，与已编译的内核清单无关。
FP32 按 NB=16 准备 true 布局。若加速产物不可用，下游内核选择在同一预备布局下回退至标量。
禁止在前向执行时重排或依据目标隐式改变对已存储权重的解释。

### `spe_fill_n`（初始化常量填充）

```cpp
// thirdparty/spine-kernel/src/scalar/spe_memory.cc
template <size_t element_bytes> void* spe_fill_n(void* dst, int64_t size, const void* val_ptr);
// size 是元素数；取 val_ptr[0] 的值 fill 整个 buffer（std::fill_n 语义）。
```

`pd_op.assign_value` 在 `module_init` 中写入已分配的输出缓冲区。
单值广播使用 `spe_fill_n<elem_bytes>`，`reads` 依次为 `dst`、`numel`、`val_ptr`。
完整列表使用 `spe_memcpy`，`reads` 依次为 `dst`、源指针、总字节数。两种调用的 `writes` 都包含输出张量。
字面量转换为结果类型后，以同宽的无符号整数数组保存到生成模块的静态存储，INT64 位模式直接保留。前向执行的填充槽位读取准备后的缓冲区。
`spe_fill_n` 的 1/2/4/8 字节实例由 `libspacemit_core.so` 导出并由产物清单保留。

> 本文逐个介绍内核的**接口定义**（精确签名）、**参考实现**（从源码提炼的核心语义）
> 和 **ir::Call**（lowering 侧 `MakeSpeCall` 装配的读写参数、`spe.*` 属性及代码生成
> 最终发射的调用形态）。
>
> 修改代码前请回读以下源码，核对签名和步幅单位，避免凭印象推断实现。
> - 代码生成见 `src/paddle/cinn/backends/codegen_c_spine_ir.cc`（`PrintSpeKernelCall`）。
> - lowering 装配见 `src/paddle/cinn/hlir/spe/tile_op_strategy.cc`（`MakeSpeCall` 共用装配）与
>   `eltwise.cc` / `nn.cc` / `transform.cc`（各算子类别的 lowering）。
> - kernel-ext 声明见 `src/spine_kernel_ext/inc/spe_kernel_ext.h`，实现和模板实例见 `src/spine_kernel_ext/src/`。
> - 标量实现见 `thirdparty/spine-kernel/src/scalar/*.cc`（聚合至 `libspacemit_core.so`）。

## 内核总表

下表列出保留的公共和扩展 ABI 族。当前编译器的逐点路径采用下表列出的扩展 2D 接口，旧的 1D 入口仍兼容。
架构可用性取决于实际注册的 dtype 和算子实例，不能仅按族名判断。

| 内核 | 作用域 | 标量 | rvv | ime1 | ime2 | 详细说明 |
|---|---|:---:|:---:|:---:|:---:|---|
| `spe_unary_2d` | `spekernel_ext` | 是 | 已注册实例 | 否 | 否 | [2D 契约](#pointwise-2d) |
| `spe_clip_2d` | `spekernel_ext` | 是 | 全部 11 种数值类型 | 否 | 否 | [2D 契约](#pointwise-2d) |
| `spe_binary_2d` | `spekernel_ext` | 是 | 已注册实例 | 否 | 否 | [2D 契约](#pointwise-2d) |
| `spe_cast_2d` | `spekernel_ext` | 是 | 已注册实例 | 否 | 否 | [2D 契约](#pointwise-2d) |
| `spe_unary_2d_quantize` | `spekernel_ext` | 是 | 已注册实例 | 否 | 否 | [2D 契约](#pointwise-2d) |
| `spe_binary_2d_quantize` | `spekernel_ext` | 是 | 已注册实例 | 否 | 否 | [2D 契约](#pointwise-2d) |
| `spe_quantize_2d` | `spekernel_ext` | 是 | 已注册实例 | 否 | 否 | [2D 契约](#pointwise-2d) |
| `spe_dequantize_2d` | `spekernel_ext` | 是 | 已注册实例 | 否 | 否 | [2D 契约](#pointwise-2d) |
| `spe_requantize_2d` | `spekernel_ext` | 是 | 已注册实例 | 否 | 否 | [2D 契约](#pointwise-2d) |
| `spe_memcpy` | `spekernel` | 是 | 是 | 否 | 否 | [spe_memcpy](#spe_memcpy) |
| `spe_memcpy2d` | `spekernel` | 是 | 是 | 否 | 否 | [spe_memcpy2d](#spe_memcpy2d) |
| `spe_memcpy2d_quantize` | `spekernel` | 是 | 是 | 否 | 否 | [spe_memcpy2d_quantize](#spe_memcpy2d_quantize) |
| `spe_permute` | `spekernel` | 是 | 是 | 否 | 是 | [spe_permute](#spe_permute) |
| `spe_pack` | `spekernel` | 是 | 是 | 否 | 是 | [spe_pack](#spe_pack) |
| `spe_im2col_pack_2d` | `spekernel` | 是 | 是 | 否 | 是 | [融合 im2col 打包](#spe_im2col_pack_2d-融合-im2colpack-spekernel-ime2) |
| `spe_mmt4d` | `spekernel` | 是 | 否 | 量化 | 是 | [spe_mmt4d](#spe_mmt4d) |
| `spe_mmt4d_quantize` | `spekernel` | 是 | 否 | 是 | 是 | [量化 mmt4d 分派](#spe_mmt4d) |
| `spe_mmt4d_transb` | `spekernel` | 是 | 是 | 否 | 否 | [spe_mmt4d_transb](#spe_mmt4d_transb) |
| `spe_col2im_2d_nc` | `spekernel_ext` | 是 | F16/F16、F16/F32、F32/F32、I32/I32 | 否 | 否 | [ConvTranspose ABI](#convtranspose-packed-matrix) |
| `spe_col2im_2d_nc_common` | `spekernel_ext` | 是 | F16/F16、F16/F32、F32/F32、I32/I32 | 否 | 否 | [ConvTranspose ABI](#convtranspose-packed-matrix) |
| `spe_conv2d_transpose_mmt4d_pack_weight` | `spekernel_ext` | 是 | FP16/FP32 | 否 | 否 | [ConvTranspose ABI](#convtranspose-packed-matrix) |
| `spe_conv2d_transpose_finalize` | `spekernel_ext` | 是 | FP16/FP32 | 否 | 否 | [ConvTranspose ABI](#convtranspose-packed-matrix) |
| `spe_direct_conv2d` | `spekernel` | 是 | 否 | 否 | 是 | [spe_direct_conv2d](#spe_direct_conv2d) |
| `spe_unary` | `spekernel` | 是 | 是 | 否 | 否 | [spe_unary](#spe_unary) |
| `spe_unary`（Sigmoid/Swish 精确族） | `spekernel_ext` | 是 | 是 | 否 | 否 | [spe_unary 精确族](#spe_unary-精确族-sigmoidswish-spekernel_ext) |
| `spe_binary` | `spekernel` | 是 | 是 | 否 | 否 | [spe_binary](#spe_binary) |
| `spe_cast` | `spekernel` | 是 | 是 | 否 | 否 | [spe_cast](#spe_cast) |
| `spe_reduce_max_cn` | `spekernel` | 是 | 是 | 否 | 否 | [spe_reduce_max_cn](#spe_reduce_max_cn) |
| `spe_reduce_{nc,cn}` / `spe_reduce_quantize_{nc,cn}` (`spe_reduce_op`) | `spekernel_ext` | 是 | 是 | 否 | 否 | [扩展归约](#spe_reduce_avg_nc-kernel-ext) |
| `spe_resize2d_linear_nc` | `spekernel_ext` | 是 | 部分 | 否 | 否 | [spe_resize2d](#spe_resize2d_linear_nc--spe_resize2d_nearest_nc-kernel-ext) |
| `spe_resize2d_nearest_nc` | `spekernel_ext` | 是 | 是 | 否 | 否 | [spe_resize2d](#spe_resize2d_linear_nc--spe_resize2d_nearest_nc-kernel-ext) |
| kernel-ext 卷积和池化（v2 行表） | `spekernel_ext` | 是 | 是 | 否 | 否 | [v2 行表](#v2-行表窗口内核spe_conv2d_dw_nc-spe_pool2d_avgmax_nckernel-ext) |
| `spe_fill_n` | `spekernel` | 是 | 是 | 否 | 否 | 见下文初始化常量填充 |
| kernel-ext 卷积和池化（旧版 v1） | `spekernel_ext` | 是 | 否 | 否 | 否 | [kernel-ext](#spe_conv2d_mmt4d_pack_weight) |

<a id="pointwise-2d"></a>
## 逐点 2D ABI（当前编译器路径）

TileCompiler 的一元、二元、Cast、融合量化一元和二元、逐张量 Q/DQ 及再量化均选择 `spekernel_ext` 的 2D 实例。
下文旧的公共签名只为其他调用方及逐轴 Q/DQ 提供兼容性参考，当前逐点调用采用本节的装配方式。历史扩展高精度一元实例保持独立，此路径不选择它们。

| 函数 | 模板参数 | 读参数个数 |
| --- | --- | --- |
| `spe_cast_2d` | `I,O` | 8 |
| `spe_clip_2d` | `T` | 10 |
| `spe_unary_2d` | `I,O,op` | 9 |
| `spe_binary_2d` | `L,R,O,op` | 13 |
| `spe_unary_2d_quantize` | `I,O,op` | 13 |
| `spe_binary_2d_quantize` | `L,R,O,op` | 19 |
| `spe_quantize_2d` | `I,O` | 10 |
| `spe_quantize_2d`（仅用于 Default 显式除法） | `I,O,Division` | 10 |
| `spe_dequantize_2d` | `I,O` | 10 |
| `spe_requantize_2d` | `I,O` | 12 |

一元、Cast、Q、DQ 和再量化调用的起始参数均为 `in, in_byte_offset, in_byte_pitch, out, out_byte_offset, out_byte_pitch, rows, cols`。
一元追加 `config`，融合一元追加 `config, in_scale, in_zp,
out_scale, out_zp`。
Q 只追加 `out_scale, out_zp`，DQ 只追加 `in_scale, in_zp`，再量化追加 `in_scale, in_zp, out_scale, out_zp`。
缩放因子为 f32 值（包括 f16 Q），零点为从整数参数存储加载的 i32 值。不提供 Q/DQ 配置或实数侧无用的编码。
显式除法重载使用独立符号，`Division=float` 或 `_spe_fp16_`，`I=float` 或 `_spe_fp16_`，`O=int8_t` 或 `uint8_t`。
它按 Division 类型转换操作数并舍入商值，再执行整数 RNE、加零点和饱和。现有双类型符号保留 FP32 倒数算术。
Default 使用 `quantize_dtype`，TileCompiler 的 ABI 注册表和序言仍只公开现有双类型声明，拒绝新增元数据。

二元调用先传左操作数、右操作数和输出各自的指针、字节偏移和字节行距三元组，再传 `lhs_rows, lhs_cols, rhs_rows, rhs_cols`。
融合二元调用追加 `lhs_scale, lhs_zp, rhs_scale, rhs_zp, out_scale, out_zp`。
各维度须相同或从一广播，保留操作数顺序。
`pd_op.prelu` 语义选择 `spe_binary_op::PReLU`，左操作数为数据，右操作数为斜率。
FP32/FP16 使用现有标量或 RVV 的 13 读参数二元 ABI。库还通过 19 读参数量化 ABI 注册有符号 int8 PReLU。
TileCompiler 当前保留显式 PRelu Q/DQ，不绑定这些编码。逐点 IR 模式与后端 QDQ 能力彼此独立。
TileCompiler 融合白名单的一元算子有 Clip/Swish/HardSwish/Gelu（none/tanh），二元算子有 Add/Mul，均执行原生编码检查。
Default 独立接受其已注册的全部一元和二元算子。
原生量化内核不可用或编码不安全时，Default 可在线程内组合有界的 DQ/F32/Q 过渡路径。
此路径不会新增 TileCompiler lowering 或改变当前内核 ABI。
只有显式 `precision=int8` 时才规范化逐点编码槽位，浮点形式保留实际操作数和已有空尾槽。
Pow 的规范 RHS 是 Tensor，旧浮点改写必须保留已有 RHS 并拒绝编码形式。Concat 生产者重定向保留自身的消费者能力判定。

不再保留 `vector_scalar` 属性或模板参数。
输入和输出类型由独立的选择器属性表示（`spe.dtype`、`spe.lhs_dtype`、`spe.rhs_dtype`、`spe.out_dtype`）。
代码生成直接渲染显式读参数，不重建几何信息。

列必须连续。非空行的行距至少为对应操作数的列数乘以元素字节数，单行广播也一样。偏移和行距均以字节为单位，不再沿用旧 1D 元素步幅。空形状不发生访问。
输入输出矩形必须通过完整可用性、存储和已定义区域证明，不支持部分重叠。完全原地的逐点操作遵循内核别名契约。

`hlir/spe/pointwise_call.h` 定义普通和量化二元 2D 族的类型化 `Binary2DCall` 运行时 ABI 映射。
lowering 对具名地址、矩形及保持不变的参数表达式编码，执行细化阶段按同一契约解码和重新编码。全部偏移、行距均以字节为单位。
`KernelAbi` 注册表只含元数据，是执行细化与代码生成共用的实现选择器。EmitC 不重建几何信息。

`MakePointwise2DLoopNest` 选择共有连续后缀，随后只折叠对每个操作数都满足仿射映射或全程广播的行。
单元素尾块不改变逻辑广播关系。混合映射和广播或无法证明步幅相等时保留外层循环。确实跨步的末轴变成 `[C,1]`。
`column_begin`、剩余循环边界、首行锚点和 `covered_block` 各自独立，`PointwiseRectangleGuard` 验证每个折叠行。
复制和再量化保留原有行划分，现在也验证完整的 `PointwiseCoveredBlock`。

再量化保留旧的 n/c 划分、RVV 四行主体和尾部算术。不得展平矩形或将单行调用作为兼容性判据。
新的 12 参数签名将几何信息放在编码**之前**，与旧的 12 参数 memcpy2d_quantize 签名不兼容。
标量和 RVV 的逐点及 DQ 算术保留各自原有架构路径。
逐张量扩展 Q 先舍入 f32 归一化值再加零点，即使零点为奇数且值恰好位于中点也遵循 ONNX 规则。f32 倒数和字节行距 ABI 不变。
每个新调用只准备一次查找表和配置，LUT 大小按列数决定，以保留原有单行数值分支。

只有显式的逐张量 Q/DQ 且 count=1 时使用此路径。逐轴 Q/DQ 保留公共分段 ABI、参数轴和全局参数坐标。
浮点 SE 使用两个独立选择的 2D ReLU/Swish/Sigmoid 激活（`activation0`/`activation1`，默认为 Swish/Sigmoid）。
二者都使用已有的九参数一元 ABI，传入字节偏移和行距。Swish 要求 alpha=1、精度模式为 0，ReLU/Sigmoid 接收空配置。
整数 SE lowering 还支持准备阶段的 f16 到 i8 量化和共用 2D 门控几何，准备和注意力的生命周期不变。
逐点 2D 规范化不增加打包或张量暂存。

## 结论先行

1. 生成代码**直接调用模板**（`spe_mmt4d_v2<...>(...)`），**不通过 `get_spe_*_function` 查表**。
   所有 `mlir::speir::spekernel` 编译期声明（含 v2 内核、`MEMREF_ARGDEF_*` 宏和 `spe_kernel_block_*` 标签）均由 `#include "spe_kernel_decl.h"` 直接提供。
   代码生成器在 `CompileSpine` 中收集本区域实际分派到的 `mlir::speir::spekernel_ext` 扩展内核，再由 `SpeKernelEmitCDecls`（`src/paddle/cinn/backends/spe_kernel_emitc_prologue.{h,cc}`）**按需**生成这些扩展内核的模板声明，放进各自分派到的命名空间。
   实例聚合在 `libspacemit_core.so` 中，独立编译单元可直接使用，无须看到模板体。
   因此生成的源码**包含 `spe_kernel_data_types.h`、`spe_kernel_op_types.h`、`spe_kernel_decl.h`、`spert.hpp` 和 `spacemit_epc_core.h`**（后者包含 `spacemit_ep_core.h`），不再引入聚合运行时分发头 `spe_kernel_cxx.h` / `spe_kernel_ext.h` / `spe_kernel_def.h` / `spe_kernel_func_types.h`。
2. 内核分为以下两类。
   - **标量内核**（`thirdparty/spine-kernel`）包括 `spe_pack` / `spe_mmt4d` / `spe_unary` / `spe_binary` / 归约族 / `spe_memcpy`。
     普通浮点一元运算（含 Sigmoid/Swish）仍提供公共兼容 API，当前逐点 lowering 使用上述扩展 2D 族。
   - **kernel-ext**（`src/spine_kernel_ext/inc`，模板定义由共享库聚合）：`spe_im2col_2d` /
     `spe_conv2d_dw_nc` / `spe_conv2d_mmt4d_pack_weight` / `spe_reduce_nc`。后者以
     `spe_reduce_op` 模板参数区分规约语义，独立于第三方 `spe_reduce_{sum,avg,max}_{nc,cn}`。
3. 两类 memref 宏中的步幅和偏移**默认均以字节为单位**，例外是 `spe_memcpy2d_quantize`，其偏移和步幅以**元素**为单位（见 [spe_memcpy2d_quantize](#spe_memcpy2d_quantize)）。
   - `MEMREF_ARGDEF_STRIDEN_CXX(type,name,N)` → `void* name, int64_t name_offset, const std::array<int64_t,N>& name_stride`（用于 `spe_pack` / `spe_mmt4d` / 归约族）。
   - `MEMREF_ARGDEF_STRIDEN(type,name,1)` → `void* name, int64_t name_offset, int64_t name_stride_0`（用于 `spe_unary` / `spe_binary`）。
     旧 1D 一元和二元步幅为元素字节数。当前扩展 2D 步幅为字节行距，标量广播使用单例形状及规范化的非零行距。
     整数 SE 准备与门控能力遵循 2D ABI。Release 内核可能忽略步幅或关闭断言，不能据此将浮点步幅写成 1。
4. 代码生成只读 `tensor->name`，**绝不访问 `tensor->shape`**。
   PIR 形状上下文到代码生成阶段已悬空，解引用会触发 SIGSEGV。
   运行时参数（形状、步幅、几何、偏移）均由 lowering 以显式表达式装配至 `reads`，`MakeSpeArray` 表示 `std::array`。
   `spe.*` 属性只保留选择器和模板所需的元数据（dtype、block、kernel_shape、epilogue_type 等），代码生成不再从属性或张量形状重建任何运行时参数。

## Forward 参数地址的生命周期

Forward 根据已有槽位映射，在各参数的使用位置解析带类型的地址。
它不在工作线程入口为所有参数预加载局部指针，否则这些指针可能跨无关的组持续存活，编译器将寄存器值溢出到栈后可能使纤程栈溢出。
常量和中间值槽位读取共享运行时上下文中由执行器持有的表，只捕获这两张表的地址。外部槽位读取已捕获的 `inputs`/`outputs` 数组。
槽位优先级和带字节偏移的边界别名保持不变，使用 Prepare 所分配内存的任务仍须在 Prepare 完成后才能启动。

直接张量引用和带索引的读写共用这一地址解析方式。索引或算术运算前，完整类型转换表达式用括号括起。索引、值和向量加载形式沿用原有渲染。
局部 TCM 指针保留作用域内的声明，循环和后处理的标量变量不按名称替换。Init 使用独立绑定映射，保留原有来源依赖校验。
ABI 1 在宿主和生成代码间共用 `mlir::speir::SpineCompilerRuntimeContext`，并增加整体算子调用点上下文表，由各算子的 Prepare 入口填充。
地址解析规则不保证实际内核调用链的栈大小。

公共运行时头文件是 ABI 版本和结构布局的唯一来源。
生成源码使用 `static_assert` 核对生成时预期版本，导出的版本函数返回头文件中的常量，三个入口继续检查版本和结构大小。
Init 成功后才发布常量表和整体算子槽位表，Prepare 成功后才发布中间值表。所有表和内存池均通过上下文的宿主分配钩子分配。
暂不调用 `free_with_id_fn`。当前 ABI 1 生成的 Init 用裸 `free_fn` 释放上一代最终整体算子上下文。
串行 Prepare 可在替换成功发布后使用相同的普通钩子释放容量不足的原单块存储。Forward 不分配或释放内存。失败时保留原槽位和元数据。
具体所有权、ID、失败恢复与 Future 生命周期见[Bufferization](bufferization.md#emitc-runtime-context-与内存所有权)。

## 生成源码的 include 前缀

```cpp
#include <array> <cmath> <cstddef> <cstdint> <type_traits> <limits>
#include "spe_kernel_data_types.h" "spe_kernel_op_types.h" "spe_kernel_decl.h"
#include "spert.hpp" "spacemit_epc_core.h"
using namespace mlir::speir::spekernel;
// + SpeKernelEmitCDecls() 按需内联本 region 用到的 spekernel_ext 扩展声明（见下）
```

- 上述头文件通过 `spacemit_ep_core.h` 引入 DLPack。
  `SpineTemp` 和 `MakeSpineUnaryConfig` 由 `spacemit_epc_core.h` 提供。
  `mlir::speir::spekernel` 的全部编译期模板声明（含 v2 内核、`MEMREF_ARGDEF_*` 宏和 `spe_kernel_block_*` 标签）均由 `spe_kernel_decl.h` 提供；`spe_resize2d_nearest_mode`（`spe_kernel_ext.h`）及**本区域实际用到的 `spekernel_ext` 扩展内核模板声明**由 `SpeKernelEmitCDecls()` 内联到生成源码中，与代码生成器一起维护。
  修改扩展内核 ABI（`spe_kernel_ext.h` / kEntries 注册表）时必须同步 `spe_kernel_emitc_prologue.cc` 中对应的声明，否则 JIT 链接失败。
- `spe_kernel_op_types.h` 自行引入标量类型，定义 `IsBitSet/AnyBitSet`。
  `spe_kernel_data_types.h` 从 `spine-tensor-types` 引入类型并提供
  `numeric_limits_min/max`。两种包含顺序均可使用。启用 Zfh 的 RISC-V 构建
  使用原生 `_Float16`，x86 使用上游的软件 FP16 类型。
- kernel-ext 的指针类型遵循各自的 ABI 声明。
  现有入口通常使用 `void*`，下述 ConvTranspose 扩展入口使用带类型的指针，列输入和累加器输出类型相互独立。
  实现位于 `mlir::speir::spekernel_ext::{scalar,rvv}`，只有存在适配目标能力的导出实例时才可选用。

---

<a id="convtranspose-packed-matrix"></a>
## ConvTranspose 与公共矩阵 ABI

Col2im、权重打包和最终处理使用**元素步幅**，列数据行距按 `in_type` 元素计，累加器行距按 `out_type` 元素计。
公共 `spe_pack` 和公共矩阵调用使用**字节**偏移和步幅。
`reads` 按声明顺序包含所有运行时参数（包括目标指针），`writes` 标识被修改的底层存储，供依赖和生命周期分析使用。
生成调用时不再追加目标指针。

| 入口 | 运行时读参数个数 | 写入的底层存储 |
|---|---:|---|
| `spe_col2im_2d_nc<in_type,out_type,kh,kw,sh,sw>` | 14 | `acc`（读改写） |
| `spe_col2im_2d_nc_common<in_type,out_type>` | 20 | `acc`（读改写） |
| `spe_conv2d_transpose_mmt4d_pack_weight<T,nb,kb,perm_inner>` | 7 | `packed_weight` |
| `spe_conv2d_transpose_finalize<T>` | 9 | `output` |
| `spe_conv2d_transpose_finalize_quantize` | 9 | `output` (i8) |
| 公共 `spe_mmt4d_quantize<i8,i8,i32,block,false,NONE>` | 15 | `col`（i32） |
| `spe_pack<bytes,bytes,mb,kb,false,false>`（公共） | 9 | `packed_lhs` |
| 公共 `spe_mmt4d` / `spe_mmt4d_transb`，NONE | 15 | `col` |

Col2im 选择只接受四种 `(in_type,out_type)` 组合，即 F16/F16、F16/F32、F32/F32 和 I32/I32。
lowering 同时设置 `spe.dtype` 和 `spe.out_dtype`，ABI 注册表渲染这两个模板参数。
F16/F16 每次加上贡献值后都舍入，F16/F32 在 F32 相加前扩宽，I32/I32 直接相加，不转换为浮点也不饱和（由调用方证明所有部分和均可表示）。
现有浮点 ConvTranspose 选择 F16/F32 或 F32/F32，原生 INT8 选择 I32/I32。
累加器分配和调度不变，没有单独的 `_i32` 入口。

双类型模板改变了 C++ 符号，包括原有浮点入口。
ConvTranspose EPC 包和相应 core 库须一同重新构建，旧包与新版 core 不能混用。

固定 col2im 入口覆盖膨胀率为一的 K2S2、K3S3、K4S4、K8S8、K1X4S1X1 和 K1X8S1X8。
其他允许的几何配置使用通用入口。六个族都有实际的动态 VL RVV 实现，选择时不假定硬件 VLEN 固定。
矩阵选择按 dtype 冻结类型对和权重布局。
公共 FP16 使用 16x32x8 / `[nb,kb]`，公共 FP32 transb 使用 8x32x8 / `[kb,nb]`。
两者均有公共标量回退。调度检查 TCM 可行性，不据此改选矩阵布局。
打包始终使用公共九参数字节 memref ABI 和 `SelectSpePackNs`。
公共的 2/4 字节元素 8x8 false/false RVV 实例接受动态 VL 和跨步 K 视图，无扩展打包注册项。
公共 NONE 矩阵调用仍须接收有效的中性浮点后处理对象。
按 IME2 要求，FP16 打包在所有目标上接收完整对齐的 Kp 零行，FP32 打包使用带类型的标量零。
复合 lowering 在有效采样窗口内显式声明该后处理对象。若仅作为嵌套调用参数使用，只会生成引用，不生成声明。
FP32 静态标量零按现有只读 `void*` 填充 ABI 转换。
每次完整 K 归约从 F16 写至 F16、F32 写至 F32 或 I8 写至 I32。
整数 NONE 后处理提供逐采样点列和校正，不缩放、不加偏置也不再量化。整数输出的字节步幅使用 sizeof(i32)，与单字节打包输入无关。
所有矩阵累加都在公共内核内部完成。

每个工作线程负责完整的输出像素，浮点输入使用局部 F32 存储累加，原生 INT8 使用 I32。
lowering 将清零、按序累加各采样点的贡献以及一次最终处理组合为一个调度调用。Col2im 不清零也不加偏置。
浮点最终处理先加可选 FP32 偏置，再以 FP32 裁剪（缺省边界取无穷），最后只转换一次至输出 dtype，包括没有贡献的像素。
重叠部分不直接累加到共享输出存储。

权重打包在 Init 中按宿主目标选择产物。x86 EPC 使用标量权重打包，并按目标生成 Forward 调用。
原生 RISC-V Init 可选择 RVV。注册表、生成的声明和共享库保留的实例必须一致。
完整签名、指针原点、行距语义和已注册分块组合见[扩展 API 参考](../okf-helper/references/convtranspose.md)。

<a id="spe_im2col_2d_nc"></a>
## spe_im2col_2d_nc / spe_im2col_2d_nc_common（kernel-ext）

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
// 特化形式：kh/kw/sh/sw 模板参，dilation 固定 1（常见 conv 场景，便于未来特化向量化）
template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_im2col_2d_nc(void* data_im,   // NHWC [N, ih, iw, input_channels]
                      void* data_col,  // 连续 [oh*ow, kh*kw*group_channels]（局部 tile buffer）
                      std::array<int64_t, 2> i_size,    // ih, iw
                      std::array<int64_t, 2> i_stride,  // ih_stride, iw_stride（元素）
                      std::array<int64_t, 2> o_start,   // ohi, owi（全局 output 平面坐标）
                      std::array<int64_t, 2> o_size,    // oh, ow（本次 tile）
                      int64_t pad_t,
                      int64_t pad_l,
                      int64_t group_channels,   // ic/group
                      int64_t input_channels);  // ic

// 通用形式：所有几何（含 dilation）为 runtime 参数
template <typename T>
void spe_im2col_2d_nc_common(void* data_im,
                             void* data_col,
                             std::array<int64_t, 2> i_size,
                             std::array<int64_t, 2> i_stride,
                             std::array<int64_t, 2> o_start,
                             std::array<int64_t, 2> o_size,
                             int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                             int64_t dh, int64_t dw,
                             int64_t pad_t, int64_t pad_l,
                             int64_t group_channels, int64_t input_channels);
```

### 参考实现

```cpp
// 对 o_start..o_start+o_size 的每个输出像素，gather 一行 kh*kw*group_channels 元素
for lh in [0, oh):                      # oh = o_size[0], ow = o_size[1]
    oh_i = (ohi + lh) * sh
    for lw in [0, ow):
        ow_i = (owi + lw) * sw
        for khi in [0, kh):
            ih_i = oh_i + khi*dh - pad_t
            if 0 <= ih_i < ih:
                iw_base = ow_i - pad_l
                if dw == 1 && group_channels == input_channels:   # group==1 整行 C 走 memcpy 快路径
                    逐 kw 列 batch memcpy / 零填充
                else:
                    逐 kwi 列 gather group_channels / 零填充
            else:
                fill kw*group_channels zeros
```

- 特化形式 `dh==dw==1`（`spe_im2col_2d_nc`），通用形式带 `dh/dw`（`spe_im2col_2d_nc_common`）。
- 两者均按 dtype 提供标量与 RVV 实例，由选择器按目标架构选择。通用形式的 RVV 主体按运行时几何内部分派。
  满足 `K == S`、无膨胀和填充的单组采用按源顺序平铺的主体（K3 实测为参考速度的 1.49~1.95x），其余几何按连续段复制（慢约 10%）。
  见 `doc/benchmark.md` 的 `spe_im2col_patch_*` / `spe_im2col_common_*`。
- 对 2D NHWC 数据聚集读取，每个输出像素一行 `kh*kw*group_channels`。批次由外层 n 循环处理。
- `i_stride` 显式传入，由调用方根据输入物理形状计算。内核不区分边界和暂存区。
- `group==1 && dw==1` 走整行 C 的 `memcpy` 快速路径（RVV 对应整段向量复制），否则逐窗口列聚集读取 `group_channels`。

### ir::Call

- lowering（`Conv2dIm2colMmt4dOp`）**按膨胀率选择 func_name**。
  `dh==1 && dw==1` 走特化的 `spe_im2col_2d_nc`，否则走 `spe_im2col_2d_nc_common`。
  全部 11/17 个运行时参数显式装配为 `read = [data_im, data_col, {in_h, in_w}, {in_ih_stride, in_iw_stride},
  {ohi, owi}, {oh=1, ow=output_count}, pad_t, pad_l, group_channels, input_channels, pad]`（`_common` 还会将 `kh, kw, sh, sw, dh, dw` 作为运行时参数插到 `o_size` 之后）、`write = [data_col]`，属性为 `{name_space=spekernel_ext, dtype, kh, kw, sh, sw}`。
- 代码生成只查注册表选择 `arch_space` 和模板，按 `reads` 顺序渲染。
  ```cpp
  spe_im2col_2d_nc<T, kh, kw, sh, sw>(data_im, data_col,
                                      std::array<int64_t,2>{ih, iw},
                                      std::array<int64_t,2>{iw*ic, ic},
                                      std::array<int64_t,2>{ohi, owi},
                                      std::array<int64_t,2>{oh, ow},
                                      pad_t, pad_l, group_channels, input_channels, &kSpinePackPadZero)
  // 或
  spe_im2col_2d_nc_common<T>(data_im, data_col, i_size, i_stride, o_start, o_size,
                             kh, kw, sh, sw, dh, dw, pad_t, pad_l, group_channels, input_channels, &kSpinePackPadZero)
  ```

---

<a id="spe_permute"></a>
## spe_permute（scalar / rvv / ime2）

### 接口定义

```cpp
template <size_t bytes>
void spe_permute(MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, in, 2),
                 MEMREF_ARGDEF_STRIDEN_CXX(uint8_t, out, 2),
                 STATIC_RANGE_ARGS(in_size, 2), void *cache_buffer);
```

`spe_kernel_artifacts.cc` 按元素字节数 `1/2/4/8` 选择 `spekernel` 实现。
`1/2/4` 字节的 IME2 对特定分块形状走专用路径，其余情况与 `8` 字节均走 RVV 或标量实现。

Tile 的字节转置暂存使用三个独立的 16,384 字节 TCM 缓冲区 A（输入）、B（输出）和 C（已有的缓存指针）。
`spe_memcpy2d` 和 `spe_permute` 都保留八个有序读参数，步幅与偏移以字节为单位。

```text
memcpy2d(src, src_offset, src_M_pitch, A, 0, cur_n, cur_m, cur_n)
permute(A, 0, [cur_n,1], B, 0, [cur_m,1], [cur_m,cur_n], C)
memcpy2d(B, 0, cur_m, dst, dst_offset, dst_N_pitch, cur_n, cur_m)
```

`cur_m/cur_n` 裁剪固定 128x128 块，不读取未初始化的填充区。
紧凑的 128x128 字节转置使用现有 IME2 特化，短块可走已有的 RVV 回退路径。
`MakeSpeCall` 将 B 和 C 均记录为转置的写入目标。内核无隐藏分配器，三个缓冲区均由共用调度和分配方案计价、放置。
产物可用性由 `SelectSpePermuteNs` 判定，既检查目标架构的 IME2 标志，也检查产物是否已编译。
无决策记录时，启用暂存还要求余量充足且完整算子符合逻辑算法族准入条件。这不能保证各工作线程的有效分块都含有完整 IME2 块。
P3 单字节直接调用携带 `spe.permute_vector_only = int{1}`，显式选择 RVV 或标量算法。
ABI 选择器只清除目标副本的 IME 字段，再使用现有编译产物选择器。该属性只接受整数 0/1，取 1 时元素须为一字节。缺省或为零时正常分派。
暂存的单字节调用和普通 2/4 字节调用不加此标记。运行时参数、暂存区和公共 ABI 均不变。
此举避免 P3 直接路径的行距进入仅支持紧凑布局的旧 IME2 分支。外部直接调用公共 IME2 入口仍受原限制。

共有几何筛选、算法回放、精确工作空间和名义流量计量见[循环调度](loop_schedule.md)。


---

<a id="spe_pack"></a>
## spe_pack（scalar / rvv / ime2）

公共 RVV 的 `<2,2,8,8,false,false>` 和 `<4,4,8,8,false,false>` 支持动态 VL、两个输入字节步幅和完整物理填充，其他 RVV/IME2 实例仍要求 K 连续。
ABI 选择器检查 lowering 的 `reads[2]` 字节步幅，将第二项是否已证明等于 dtype 字节数传给 `SelectSpePackNs`。
产物选择器只允许上述两组实例在 K 步幅非连续或未知时使用 RVV，旧实例回退至标量。
此规则同时覆盖运行时 MatMul 的两个操作数和初始化权重打包，不从形状或转置标志推导步幅。
直接调用 `SelectSpePackNs` 默认 `contiguous_inner=true`，沿用原调用方的连续性前提。
公共运行时工厂没有步幅参数，旧实例仍由调用方保证连续。

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_pack.cc
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t nb,
          bool perm_inner, bool perm_outer>
void spe_pack(MEMREF_ARGDEF_STRIDEN_CXX(in_type,  in,  2),
              MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
              STATIC_RANGE_ARGS(in_size, 2),     // [M, K]
              STATIC_RANGE_ARGS(out_size, 4),    // [.., .., mb, nb]
              void* pad_raw);
```

### 参考实现

```cpp
pad_val = reinterpret_cast<out_type*>(pad_raw)[0]    // 无条件读，见下方坑
src = in + in_offset; dst = out + out_offset
// 四种 perm 组合选择布局（以 !perm_inner && !perm_outer 为例）：
//   [m, n] -> [m//mb, n//nb, mb, nb]
for mc in [0, out_size[0]):                    // m block
  for nc in [0, out_size[1]):                  // n block
    for mi in [0, mb):
      for ni in [0, nb):
        m_idx = mc*mb + mi; n_idx = nc*nb + ni
        dst[mi*nb + ni] = (m_idx<M && n_idx<K) ? src[m_idx*in_stride[0] + n_idx*in_stride[1]]
                                               : pad_val
```

四种 `perm` 布局：

| perm_inner | perm_outer | 输出布局 |
|---|---|---|
| false | false | `[m//mb, n//nb, mb, nb]`（行主序分块，供 A 矩阵使用） |
| true | false | `[m//mb, n//nb, nb, mb]`（块内转置，供 f32/f16 的 B 矩阵使用） |
| false | true | `[n//nb, m//mb, mb, nb]` |
| true | true | `[n//nb, m//mb, nb, mb]` |

### ir::Call

- 卷积 A 打包的 lowering 显式装配全部 9 个运行时参数（偏移和步幅均为字节单位），即 `read = [temp_im2col, 0, {K*bytes, bytes}, temp_pack, 0, {kc*mb*kb*bytes, mb*kb*bytes},
  {m_tile, K}, {mc, kc, mb, kb}, pad]`、`write = [temp_pack]`，属性为 `{name_space=spekernel, dtype, mb, kb, perm_inner, perm_outer}`。
- 代码生成只按 lowering 中 `reads` 的顺序渲染。
  ```cpp
  spe_pack<bytes, bytes, mb, kb, false, false>(
      in, 0, {in_cols*bytes, bytes},             // im2col [mb, K] 行主序
      out, 0, {kc*mb*kb*bytes, mb*kb*bytes},     // [nc,kc,mb,kb]
      {in_rows, in_cols}, {out_nc, out_kc, mb, kb}, &kSpinePackPadZero)
  ```
- **注意**，入口通过 `reinterpret_cast<out_type*>(pad_raw)[0]` 无条件读取 `pad_raw` 的填充值，因此即使分块整除也**不能传 `nullptr`**。
  lowering 用 `MakeSpePadZero()` 表达该参数，渲染为文件级 `&kSpinePackPadZero`（float 零值，兼容 fp32/fp16）。

对 `spe_pack`，生成的零填充行覆盖输入的第二维。
运行时 KN 打包可能使该维度包含有效列尾块，此时代码生成采用静态打包容量 `out_size[perm_outer ? 0 : 1] * spe.kb` 作为上界。
几何尺寸必须为静态正值，容量运算须通过检查，无法证明上界时仍会报错。打包布局和九参数内核 ABI 均不变。

---

<a id="spe_mmt4d"></a>
## spe_mmt4d（scalar / ime2）

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_mmt4d.cc
template <typename lhs_type, typename rhs_type, typename out_type,
          typename kernel_block, bool blockwise_output, size_t epilogue_type>
void spe_mmt4d(MEMREF_ARGDEF_STRIDEN_CXX(lhs_type, lhs, 2),
               MEMREF_ARGDEF_STRIDEN_CXX(rhs_type, rhs, 2),
               MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
               int64_t m, int64_t n, int64_t k,
               int64_t m_start, int64_t n_start,
               void* epilogue);   // spe_epilogue_params_t<float>*，非裸 bias 指针
```

`kernel_block` 即 `spe_kernel_block_m{mb}n{nb}k{kb}`（`spe_kernel_def.h`），`mb/nb/kb` 由分块类型决定。

### 参考实现

```cpp
kc = ceil(k/kb)
bias = epilogue->parameters.AddBias.bias + (n_start/nb) * bias_stride_0   // 可能 null
for mi, mc: mi += mb, lhs_ptr += lhs_stride[0], out_ptr += out_stride[0]:
  valid_m = min(m-mi, mb)
  for ni, nc: ni += nb, rhs_ptr += rhs_stride[0]:
    valid_n = min(n-ni, nb)
    accumulator[mb*nb] = 0
    for ki in [0, kc):                          // K 规约
      // C[mc, nc] += A[mc, ki] @ B[ki, nc]，块内 [mb,kb]x[kb,nb]
      ...
    out_val = accumulator  // 再按 epilogue_type 走 bias / MinMaxClip / inplace_add / mul_scalar ...
```

- 字节步幅（`[nc,kc,mb,kb]` 布局）按下列元素数乘以元素字节数得到。左操作数 M 块为 `kc*mb*kb`，行为 `mb*kb`。
  右操作数 N 块为 `kc*nb*kb`，行为 `nb*kb`。输出 M 块为 `mb*oc`，行为 `oc`。
- **后处理末参为 `spe_epilogue_params_t<float>*` 指针**，不能直接传偏置指针。
  标量实现经 `reinterpret_cast` 后按结构体解引用 `AddBias.bias` / `bias_stride_0` / `MinMaxClip.f_*`。

### ir::Call（v2 矩阵与残差相加接口）

- lowering（`Conv2dIm2colMmt4dOp` / `Conv2dIm2colMmt4dWithBinaryOp` / `MatmulMmt4dConstantOp` / `MatmulMmt4dConstantWithBinaryOp`）全部统一走 v2 打包视图接口，彻底移除 v1 `spe_mmt4d` / `spe_mmt4d_transb` / `spe_mmt4d_quantize` 与 `InplaceADD`：
  - 普通矩阵：`spe_mmt4d_v2`（浮点） / `spe_mmt4d_quantize_v2`（量化），共 12 个运行时参数：`[lhs_view, lhs_stride, rhs_view, rhs_stride, out_view, out_stride, m, n, K, m_start, n_start_global, epilogue]`，其中 `rhs_view` 按 `op.perm_inner()` 选择 `Tile2D<nb,kb>` 或 `Tile2D_T<nb,kb>`。
  - 残差融合矩阵：`spe_mmt4d_add_v2`（浮点） / `spe_mmt4d_add_quantize_v2`（量化），共 14 个运行时参数，在 `rhs_stride` 与 `out_view` 之间插入 `res_view`（`ConstPackedPtr<Out, Tile2D<1,1>>`）与 `res_stride`（字节步幅 `{mb*res_row_stride, res_row_stride}`）。统一采用 **Clip-before-Add** 语义。
- `n_start` 的 ABI 含义是**全局逻辑输出 C**，即 `MakeOutputAxisBlock(output.iteration_region.axes[C], ocb, n_tile).logical_begin`。
  它选择打包的 RHS 块和偏置块，并参与 `output_channels-n_start` 的逻辑尾块截断。
  `out_offset`、`res_offset` 和步幅完全由**物理分配**决定，使用绑定视图的实际元素步幅换算为字节偏移与字节步幅。
- 代码生成查 `kernel_abi` 注册表选择 `arch_space` 和 `Mmt4dV2Template`，渲染 `reads`（`spe_packed_view` 渲染为 `mlir::speir::spekernel::memref_view<ViewT>(base, byte_offset)`）。
  后处理为 lowering 预先调度的不可变链（`make_epilogue` 加逐字段 `epilogue_update`），内核调用引用其最终值。
  - INT8 残差相加在 `epilogue` 中额外写入 `MinMaxClip.f_min_value/f_max_value`（Add 前限幅）、`MinMaxClip.min_value=-128 / max_value=127` 以及 `InplaceAddOrMul.{rhs_scale, rhs_zero_point, out_scale(1/s_out), out_zero_point}`；其中 INT8 HP 路径将 `ColSumColScaleHpOp`、限幅边界和残差缩放统一按最终输出缩放 `1/y_s` 归一化到目标量化域（`out_scale=1.0`），避免实数域 `x_s*w_s` 在 FP16 下溢及 `1/y_s` 溢出。
  - FP16 HP 使用 `spe_epilogue_params_t<_spe_fp16_>`，INT8 HP 使用浮点容器并显式转换半精度偏置和缩放因子指针。
  - 参见[稠密 HP 后处理契约](qdq_representation.md#dense-hp-epilogue-contract)。
- **分块必须是标量与目标加速后端已实例化的组合**：
  FP32 RVV 走 `m8n32k8`（VLEN1024）/ `m8n16k8`（VLEN256）`Tile2D_T`；FP16 IME2 走 `m16n32k8` `Tile2D`（含 `HP_ADD_BIAS_MINMAXCLIP`），FP16 RVV VLEN256 走 `m8n16k8` `Tile2D_T`；INT8 IME2 走 `m16n32k16`（普通）/`m32n32k16`（HP），INT8 IME1 走 `m8n16k8`。

---

<a id="spe_mmt4d_transb"></a>
## 历史说明：已迁移至 `spe_mmt4d_v2` / `spe_mmt4d_add_v2`（`Tile2D_T`）

原 v1 `spe_mmt4d_transb` 已随 v1 清理移除；`perm_inner=true` 时 RHS 打包为 `[nc, kc, kb, nb]` 并以 `ConstPackedPtr<T, Tile2D_T<nb, kb>>` 视图直接调用 `spe_mmt4d_v2`（或 `spe_mmt4d_add_v2`）。
所有 `spe_pack` / `spe_im2col_pack_2d` 亦已统一迁移至 `spe_pack_v2` / `spe_im2col_pack_2d_v2`，EmitC 统一通过 `spe_kernel_decl.h` 提供 `spekernel` 编译期声明。

---

<a id="spe_direct_conv2d"></a>
## spe_direct_conv2d（scalar / ime2）

RHS 指针可指向 DDR、分块局部暂存的 TCM 或整体准备好的 TCM，17 参数内核 ABI 不变。
DDR lowering 通过 `ParameterPointer` 应用以元素为单位的全局分组打包块偏移，然后将 `weight_offset` 的字节数传为零。
局部块暂存传局部指针和零偏移，整体暂存或准备使用现有局部块字节偏移。因此绑定存储原点只应用一次。

### 通道坐标契约

`LowerConv2dDirect` 保留 17 个运行时读参数。`n_start` 为当前卷积组内的逻辑输出 C，偏置和量化指针已选好该组切片。
未分组卷积中它就是全局逻辑 C 坐标。

DDR RHS 在 `ParameterPointer` 内通过 `ConvGroupWeightBlock` 选择全局打包块，传入零 `weight_offset`。
局部暂存块也传零偏移，因为复制时已选定该块。整体局部暂存或已准备的 RHS 使用组内通道块计算驻留打包权重的字节偏移。

`out_offset` 和输出步幅描述物理分配，包括通道条带的存储原点。
有效 N 数量同时受当前窗口和逻辑张量末尾限制，补齐后的 `nc*nb` 不扩大尾部。

---

<a id="spe_conv2d_mmt4d_pack_weight"></a>
## spe_conv2d_mmt4d_pack_weight（kernel-ext）

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
template <typename T, size_t nb, size_t kb, bool perm_inner>
void spe_conv2d_mmt4d_pack_weight(void* weight,   // [oc, ic, kh, kw]
                                  void* packed,   // [g, nc, kc, nb, kb] 或 [g, nc, kc, kb, nb]
                                  int64_t ic,       // 每 group 输入通道（权重 dim1）
                                  int64_t kh, int64_t kw,
                                  int64_t oc,       // 全量输出通道（m 尾零填充守卫）
                                  int64_t group,    // group 数
                                  int64_t nc_start,  // group 内 N block 起始索引
                                  int64_t nc_count); // group 内本次 pack 的 N block 数
```

### 参考实现

```cpp
k = kh*kw*ic; kc = ceil(k/kb); kspan = kh*kw
ocg = oc/group; nc = ceil(ocg/nb); group_numel = nc*kc*nb*kb
for g in [0, group):
    wg = weight + g*ocg*ic*kspan
    pg = packed + g*group_numel
    for nc_i in [nc_start, nc_start+nc_count):
        oc_base = nc_i*nb
        for kci in [0, kc):
            for ni in [0, nb):
                oc = oc_base + ni
                for ki in [0, kb):
                    k_idx = kci*kb + ki
                    val = (k_idx < k && oc < ocg) ? wg[((oc*ic) + k_idx/kspan)*kspan + k_idx%kspan] : 0
                    if perm_inner:
                        pg[(((nc_i*kc) + kci)*kb + ki)*nb + ni] = val   // [kb, nb]
                    else:
                        pg[(((nc_i*kc) + kci)*nb + ni)*kb + ki] = val   // [nb, kb]
```

- 将 conv2d 权重 `[oc,ic,kh,kw]` 打包为 mmt4d 的 RHS `[g,nc,kc,nb,kb]`（转置读取时为 `[g,nc,kc,kb,nb]`）。
  按 nb 块循环，调用方遍历 `nc in [nc_start, nc_start+nc_count)`。
  初始化时通过 `nc_start=0, nc_count=nc` 一次打包全部区段。`perm_inner` 只交换内部索引顺序，大小不变。
- `perm_inner=false` → `[g,nc,kc,nb,kb]`（`spe_mmt4d` 读取），`true` → `[g,nc,kc,kb,nb]`（`spe_mmt4d_transb` 读取）。
  命名与 `spe_pack` 的 `perm_inner`（块内转置）一致。
- **分组语义**。分组卷积是 `group` 个**互相独立**的卷积问题共享一个权重张量。
  第 g 组占输出通道 `[g*ocg, (g+1)*ocg)`，读取输入通道 `[g*ic, (g+1)*ic)`（ONNX 权重 `[oc, ic/group, kh, kw]` 和 `[group, oc/group, ic/group, kh, kw]` 的内存布局相同）。
  因此 `ic` 为**每组**输入通道数，`oc` 为**全量**输出通道数，`nc`/`kc` 均为**每组**分块数，打包后的组步长恰好为一个组的体积。
  消费者按 `g*nc + (c % ocg)/nb` 选块，不能使用 `c/nb`（`nb ∤ ocg` 时两者不等）。
  `group == 1` 时所有表达式退化为原式。

### ir::Call

- lowering（`LowerConv2dPackWeight`，初始化路径）显式装配全部 10 个运行时参数，即 `read = [weight, packed, ic, kh, kw, oc, group, 0, nc, pad]`、`write = [packed]`，属性为 `{name_space=spekernel_ext, dtype, nb, kb, perm_inner}`。
- 代码生成的 `SpineTileCompilerInit` 段使用同一结构化渲染器，由 HostArch 选择宿主安全的命名空间，将读参数中的张量绑定到 `weights[]` / `constant_buffer[index]`。
  公共初始化序言按[Bufferization 规划](bufferization.md)一次性分配常量内存池，在首次调用前绑定全部视图。以下展示一个 Pack 的绑定。
  ```cpp
  // constant_buffer is an executor-owned pointer table allocated through the same hook.
  void* arena = runtime->alloc_with_id_fn(runtime->executor_handle, 2000, <planned_arena_bytes>, 0);
  constant_buffer[<index>] = static_cast<unsigned char*>(arena) + <planned_offset_bytes>;
  spe_conv2d_mmt4d_pack_weight<T, nb, kb, perm_inner>(
      const_cast<void*>(weights[<weight_idx>]),
      constant_buffer[<index>], ic, kh, kw, oc, group, 0, nc, &kSpinePackPadZero);
  ```
打包视图跨度为 `group * nc * kc * nb * kb * elem_bytes`（转置读取时不变）。
内存池容量、对齐、偏移及初始化临时量的复用由 Bufferization 决定，内核调用不再决定分配大小。

---

<a id="spe_im2col_pack_2d-融合-im2colpack-spekernel-ime2"></a>

## spe_im2col_pack_2d（融合 im2col + pack，spekernel，ime2）

### 接口定义

```cpp
template <size_t in_element_bytes, size_t out_element_bytes, size_t mb, size_t kb,
          size_t kernel_h, size_t kernel_w, size_t stride_h, size_t stride_w,
          size_t dilation_h, size_t dilation_w>
void spe_im2col_pack_2d(void* in, int64_t in_offset, const std::array<int64_t, 2>& in_stride,
                        void* out, int64_t out_offset, const std::array<int64_t, 2>& out_stride,
                        const int64_t* input_shape, const int64_t* output_shape,
                        int64_t pad_left, int64_t pad_right, int64_t pad_top, int64_t pad_bottom,
                        int64_t output_start, int64_t output_count, void* pad_raw);
```

把 im2col 聚集读取和 A 矩阵打包合成一次调用。
NHWC 输入直接写成 `[mc, kc, mb, kb]`，无须 `temp_im2col` 中转，也没有单独的 `spe_pack`。
K 轴顺序与 `spe_im2col_2d_nc` + `spe_pack` 完全一致，依次为 **kh、窗口列、通道，通道在最内层**。
标量参考实现按 `input_w_data[wb_ic_i * kb + kbi]` 读取从 `iw` 开始的行，每步一个通道。
权重侧须按相同顺序打包，否则每个采样点会配上错误的激活。

- `input_shape = [h, w]` 和 `output_shape = [OH, OW]` 是**当前分块**的范围。
  内核用 `mz / output_shape[1]` 解码行序号，`ih = oh * stride_h`，因此 `in` 已指向窗口首行。
  空间填充由生产者（`pd_op.permute_expand_single_axis`）提前完成，lowering 将 `pad_left`、`pad_right`、`pad_top`、`pad_bottom` 均传 0。
- `in_stride[1]` 是以**字节**计的通道步长，包装函数由它反推 `ic`，并要求 `kernel_w * ic` 的 K 分块数符合已注册实例，因此输入通道数必须等于 `channel_align`（4）。
- 融合打包会读取 `pad_raw` 的填充值，包括尾块填充。因此 lowering 传入 `module_init` 结果缓冲区的真实地址。
- K1 的 `mb=8, kb=8` INT8 组合支持 `3x4 / 6x6 / 7x8`。
  其中 `6x6` 的 RVV 路径处理已补边的 C4 同行完整块，并按字节使用 MC 和 KC 行距。显式补边、跨行和尾块走标量路径。
- K3 的 `mb=16/32, kb=16` 已注册 `3x4 / 6x8 / 7x8`（扩展后的卷积核宽度），`stride=2, dilation=1`，i8→i8。
  mb16 对应普通量化 MMT4D `m16n32k16`，mb32 对应 HP `m32n32k16`，两者的 kb 均等于本内核的 kb。

### ir::Call

- lowering（`LowerConv2dExpandIm2colMmt4d`）在 `spe_im2col_pack_2d` 之后调用 `spe_mmt4d_quantize`，循环嵌套只有 `[n, oh]`（见[算子策略](op_strategy.md#pd_opconv2d_expand_im2col_mmt4d)）。
- `input_shape` / `output_shape` 是 `const int64_t*` 参数，lowering 用 `MakeSpeArrayPointer` 生成 `std::array<int64_t,2>{...}.data()`。
  临时量存活到包含该内核调用的完整表达式结束，指针恰好在此次调用期间有效。

---

## v2 行表窗口内核：`spe_conv2d_dw_nc` / `spe_pool2d_avg/max_nc`（kernel-ext）

Pool2D 和 DWConv2D 共用计算 ABI，参数约定见下方接口定义及 [OKF 行表说明](../okf-helper/references/nn.md#spe_conv2d_dw_nc--spe_pool2d_avg_nc--spe_pool2d_max_nc)。
编译器路径**只生成 v2**，v1 稠密帧 ABI 保留用于兼容，见下节。

DW v2 为每个受支持的几何配置注册 NB16/32/64/128，包括 7x7/s1/d1。
FP32/FP16 使用 `ADD_BIAS_MINMAXCLIP`，INT8 使用 `ADD_BIAS_MINMAXCLIP_REQUANT`。
RVV 目标在选择产物时拒绝大于 `min(128, 2 * VLEN_bits / element_bits)` 的 NB。
RVV 内核也检查实际执行核心的容量。步幅以元素计，打包后的权重块均采用 `[KH,KW,NB]`。

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h（mlir::speir::spekernel_ext::{scalar,rvv}）
template <typename T, size_t nb, size_t kh, size_t kw,
          size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_conv2d_dw_nc(const T* const* input_rows,   // 行表：每逻辑窗行一个指针（null=图像 padding 行）
                         void* weight, void* out,
                         int64_t input_row_count,      // 行表运行时长度（>= 本调用几何触达的行数）
                         int64_t valid_w_begin, int64_t valid_w_end,  // 语义有效列范围 [begin, end)
                         int64_t iw_stride,            // 相邻逻辑 W 列的元素 stride
                         int64_t cin,                  // 本块实际通道数（<= nb，尾块收缩）
                         int64_t oh, int64_t ow,
                         int64_t oh_stride, int64_t ow_stride,
                         void* epilogue,               // spe_epilogue_params_t<float>*（bias/clip）
                         void* pad);                   // [cin] 逐通道窗口填充值；nullptr=字面 0
// spe_pool2d_avg_nc 同构，尾部多 int64_t count_include_pad，无 weight/epilogue/pad；
// spe_pool2d_max_nc 无 epilogue。arity：dw 14 / avg 12 / max 11。
```

### 输入契约（采样点语义）

- `weight` 是**一个补齐后的 `[kh, kw, nb]` 通道块**，对应打包权重的一个分块平面，尾块补零。
  内核读取权重的采样点步长为模板参数 `nb`，每个采样点只读前 `cin` 个通道。
  尾块若按 `cin` 作为步长或按 `c_count` 截断复制，均会打乱采样点的交错布局，144=4×32+16 通道的形状曾因此算错整个尾块。
- 采样点 `(ohi, khi, kwi)` 读取行 `ohi*sh + khi*dh`、列 `owi*sw + kwi*dw`。
  当且仅当行指针非空且列落在 `[valid_w_begin, valid_w_end)` 内时，该采样点才**有效**。
  内核从行基址偏移 `(col − valid_w_begin) * iw_stride` 取数，`input_rows[i]` 指向该行 `valid_w_begin` 列的元素。
- 无效采样点绝不访问行表指向的内存。深度卷积的贡献为 `pad == nullptr ? 0 : pad[c]`。
  `pad` 为从卷积算子填充槽位解析出的逐通道窗口填充值，调用前按当前全局通道起点定位。
  `nullptr` 表示存储值零，INT8 的实数零按输入零点填充。
  平均池化计 0，`count_include_pad==1` 时仍计入除数 `kh*kw`，`==0` 时除数为**本输出位置的有效采样点数**，无有效采样点的窗口写 0。
  最大池化忽略无效采样点，浮点全填充或全 NaN 窗口得到 `-infinity`，整数得到 dtype 最小值。
  浮点最大池化在与数值比较时忽略 NaN，`+0` 优先于 `-0`，与多维归约契约一致。
- 内核**不接收任何驻留信息**。DDR 组边界张量和 TCM 暂存区均由调用方（lowering）在原分配上直接构造相同的行表。
  ABI 已删除 `ih`/`ih_stride` 和 `row_offsets`。
- 膨胀率（`dh`/`dw`）为模板参数。选择器按完整有效几何索引，带膨胀的调用不会选中稠密采样点实例。
- int8 MaxPool 复用同一 11 参数 ABI。
  NB32/NB128 的 2x2/s2、3x3/s1、3x3/s2、5x5/s1、5x5/s2、7x7/s2（膨胀率 1）和 3x3/s1/膨胀率 2 在 RVV 上选择 `spekernel_ext::rvv`，其他请求保留标量扩展回退。
  行表与调度不变，最大池化保留输入编码，输出编码转换仍由后续公共再量化调用完成。

### 直接构造行表与 FeatureSource（lowering 侧）

- `FeatureSource{kDdr,kTcmScratch}` 只记录输入驻留状态，前者为组边界张量，后者为组内生产者暂存区。
  搜索将来源与已求解的循环方案一起记录。
  lowering 的 `ResolveFeatureSource` 只校验记录与实际驻留和拓扑一致，不用它选择执行变体。
- **kDdr 与 kTcmScratch 均直接读取**。
  lowering 在原输入分配上构造行表，**不复制或暂存特征**，不额外占用 TCM，也没有帧缓冲或行缓冲暂存变体。
  行表按窗口语义设置空行与有效列范围。
- **将 kTcmPrepared 用作特征输入**会直接报错，代码强制检查此约束。
- 行表容量静态确定（`std::array<const T*, N>`），一个指针指向一行 `[W, C]` 输入。
  N 由调用的**输出行宏步长**决定，`N = (h_tile-1)·sh + (kh-1)·dh + 1`，可超过卷积核高度。
  实际计算只访问尾部收缩后需要的行。
  生成代码在调用点构造 `std::array<const T*, N>` 临时量，通过 `.data()` 传出退化后的 `const T* const*`。
  纯右值的生命周期覆盖含内核调用的整个完整表达式，没有可能被后续调用覆盖的共享槽位。
  行指针采用**短路条件表达式**（`cond ? ptr : nullptr`），行超出图像或有效列区间为空时返回空指针，避免构造越界地址。

### 实现（标量 / RVV）

- 标量实现（`src/spine_kernel_ext/src/scalar/*_v2.cc`）是判断正确性的语义参考，对每个采样点单独判定有效性。
  平均池化以 float 累加，fp16 只在边界与 float 转换，避免逐步舍入影响均值。
- RVV 实现见 `src/spine_kernel_ext/src/rvv/*_v2.cc` 和设计文档第 10 节。
  - **内部快速路径**要求触及行指针均非空、`valid_w_begin==0` 且 `valid_w_end>=required`。
    采样点循环无须检查。最大和平均池化在列格点对齐时（`sw % dw == 0` 且 `sw/dw < kw`），**相邻输出列共享采样列**。
    并集中的每列只加载一次，供两个累加器使用，沿用 v1 内核的共享加载。
    深度卷积沿用 v1 多输出 ConvBlock 形式，W 块基址折入 `w_base`。
    fp16 扩宽到 f32 累加（`vfwcvt/vfwmacc`）。
  - **混合路径**用于整次调用不满足内部快速路径的深度卷积，逐输出位置判断稠密性。
    列 `owi` 稠密当且仅当采样列跨度包含在 `[valid_w_begin, valid_w_end)` 内，行 `ohi` 稠密当且仅当行表项全部非空。
    每行的稠密中段走内部快速路径的列级联（行指针重新定位 `-valid_w_begin*iw_stride`），只有边界列与空行进入边界处理。
    SAME 填充下，编译器折叠后的整行调用总不满足整次调用的内部快速路径条件（`valid_w_begin>0`），该混合路径是使深度卷积性能恢复到 Default 实现水平的关键。
  - **边界路径**根据 `[valid_w_begin, valid_w_end)` **算术推导**每个 `(khi, owi)` 的有效 kwi 区间。
    `TapLower` 按模板参数展开 khi 循环，kwi 循环直接寻址，无采样点数组或依赖加载链。
    平均池化除数按计数模式逐位置计算，无有效采样点的窗口写 0。
- 三个 v2 产物选择器各自挂接 kRvv 表（与实例化范围逐项对应，键包含 dh/dw）及 `RetainRvvExtensionKernels` 保留条目。
  不支持 RVV 的架构回退至标量 v2 参考实现，**绝不**回退至 v1 稠密帧内核，编译器已不再生成该 ABI。

### ir::Call

- lowering（`LowerDwConv` / `LowerWindowPool`）装配 v2 参数序列，深度卷积 14 项、通用深度卷积 20 项、平均池化 12 项、量化平均池化 16 项、最大池化 11 项。
  固定几何属性为 `{name_space=spekernel_ext, dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type}`。
  平均和最大池化均使用 `NONE`。深度卷积的偏置和裁剪上下界由后处理参数块提供，最后一项为填充指针。通用深度卷积在这两项之前传入六个几何参数。

---

## spe_conv2d_gdw_nc（kernel-ext，行表分组深度卷积）

`spe_conv2d_gdw_nc` 面向通道倍增 `mult ∈ {2, 4}` 的分组深度卷积（`group == C_in`，`C_out == C_in * mult`），复用与 `spe_conv2d_dw_nc_common` 相同的 20 参数运行时几何行表 ABI（详见 [OKF 分组深度卷积说明](../okf-helper/references/nn.md#spe_conv2d_gdw_nc--spe_conv2d_gdw_pack_weight)）。

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h（mlir::speir::spekernel_ext::{scalar,rvv}）
template <typename T, size_t nb, size_t mult, size_t epilogue_type>
void spe_conv2d_gdw_nc(const T* const* input_rows,
                       void* weight, void* out,
                       int64_t input_row_count,
                       int64_t valid_w_begin, int64_t valid_w_end,
                       int64_t iw_stride, int64_t cin,
                       int64_t oh, int64_t ow,
                       int64_t oh_stride, int64_t ow_stride,
                       int64_t kh, int64_t kw,
                       int64_t sh, int64_t sw,
                       int64_t dh, int64_t dw,
                       void* epilogue, void* pad);
```

### 输入契约与 ir::Call

- 权重块布局为 `[KH, KW, mult, nb]`，每采样点跨度为 `mult * nb`，块内输入通道数 `cin <= nb`（对应写入 `cin * mult` 个连续交错输出通道 `cc * mult + m`）。
- 导出组合：FP32 `nb ∈ {16, 32}`、FP16/INT8 `nb ∈ {16, 32, 64}` × `mult ∈ {2, 4}`（FP32/FP16 使用 `ADD_BIAS_MINMAXCLIP`，INT8 使用 `ADD_BIAS_MINMAXCLIP_REQUANT`）。
- `LowerGdwConv` 装配 20 个读参数，模板属性为 `{name_space=spekernel_ext, dtype, nb, mult, epilogue_type}`；`kernel_abi.cc` 经 `SelectGdwNc` 选择 `scalar` 或 `rvv` 命名空间。

---

## spe_conv2d_dw_nc（kernel-ext，旧版 v1）

> **旧版兼容接口**。编译器路径已全部迁移到 v2 行表 ABI（见上节），本内核及其
> `row_offsets` 参数只为已有的 v1 生成产物保留（kernel_abi 注册表条目仍在）。
> 新代码的产物选择器不再选中此入口。`WindowRowOffset` 位于内部实现头文件
> `src/spine_kernel_ext/src/spe_kernel_ext_common_inner.h`。

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t epilogue_type>
void spe_conv2d_dw_nc(void*    in,       // [ih, iw, cin] 感受野（dense 帧或环形行缓冲）
                      void*    weight,   // [kh, kw, cin] 当前 ci 块的 packed weight
                      void*    out,      // [oh, ow, cout] 全量输出（base 已偏移到 (n,h,wi*mb,ch_start)）
                      int64_t  ih, int64_t iw, int64_t cin,   // cin 是运行时实际块大小（<= nb）
                      int64_t  oh, int64_t ow,
                      int64_t  ih_stride, int64_t iw_stride,  // 输入 H/W 元素 stride（gather 空间）
                      int64_t  oh_stride, int64_t ow_stride,  // 输出 H/W 元素 stride（write 空间）
                      const int64_t* row_offsets,             // null = 线性行；否则环形行偏移表
                      void*    epilogue);                     // spe_epilogue_params_t<float>*
```

### 参考实现

```cpp
kHasBias = epilogue_type & 8; kHasClip = epilogue_type & 128
row_off(khi) = row_offsets ? row_offsets[khi] : khi*ih_stride   // WindowRowOffset
for ohi in [0, oh):
    for owi in [0, ow):
        in_row_base = ohi*sh*ih_stride + owi*sw*iw_stride   // 行缓冲模式 oh==1，ohi 项为 0
        for c in [0, cin):
            acc = 0
            for khi in [0, kh):
                for kwi in [0, kw):
                    acc += in_t[in_row_base + row_off(khi) + kwi*iw_stride + c] *
                           w_t[(khi*kw + kwi)*cin + c]
            if kHasBias && epilogue->AddBias.bias: acc += bias_t[c]
            if kHasClip: acc = max(acc, 0)
            out_t[ohi*oh_stride + owi*ow_stride + c] = acc
```

- 输入是 `spe_tile_cpy_nc` 已将填充及 halo 边界解析为零的**稠密感受野**，内核内无边界检查。
- 聚集读取（`ih_stride/iw_stride`）与写入（`oh_stride/ow_stride`）**彻底解耦**。
  输入完整而输出分块的错位只影响调用方传入的步幅和基址，不影响循环体，同一 `mz` 不再承担双重角色。
- `nb` 为每个向量的通道块模板参数，为后续按 dtype 和目标做向量化特化预留。
  `cin` 为当前块的实际运行时通道数（<= nb，尾块已由调用方截断）。
- **`row_offsets`（行缓冲滑窗，行缓冲暂存变体 B）**。
  为空时按线性行地址访问（当前的帧驻留方式），非空时窗口行 `khi` 读取 `in + row_offsets[khi]`。
  lowering 折入轮转偏移 `((h*sh − pad + khi) mod kh) · row_stride`（两次取模确保图像顶部填充为负时槽号非负），并把 `wi` 块列偏移折入 `in` 基址。
  行缓冲模式每次调用计算 1 行（`oh == 1`），H 循环位于生成代码中。
  帧驻留和行缓冲由循环调度求解器的成本模型选择（见 `loop_schedule.md` 第 7.2 节），ABI 层不固定选择。

### ir::Call

- lowering（`DwConvOp`）显式装配全部 14 个运行时参数。`ih/iw/cin/oh/ow` 和四个步幅是以元素为单位的标量。
  偏置和裁剪通过末尾的后处理指针传递。行缓冲模式传入 `std::array<int64_t,kh>` 偏移表，帧驻留传入字面量 0 表示空指针。
  读写参数为 `read = [feature_tmp(+列偏移), weight_tmp, out+out_base, ih, iw, cin, oh, ow,
  ih_stride, iw_stride, oh_stride, ow_stride, row_offsets, epilogue]`、`write = [out, out_base]`，属性 `{name_space=spekernel_ext, dtype, nb, kh, kw, sh, sw, epilogue_type}` 用作模板参数。
- 代码生成只查注册表选择 `arch_space` 和模板，渲染 `reads`。
  ```cpp
  spe_conv2d_dw_nc<T, nb, kh, kw, sh, sw, epilogue>(feature_tmp + col_off, weight_tmp,
                                                    out + out_base,
                                                    ih, iw, cin, oh, ow,
                                                    ih_stride, iw_stride, oh_stride, ow_stride,
                                                    row_table /* 或 0 */, &dwconv_epi_<id>)
  ```
- 后处理使用不可变链。
  初始化链（`AddBias.bias = bias` 为偏置基址，加上裁剪边界）调度至全部循环外，ci 循环内的 `epilogue_update` 重新赋值 `AddBias.bias = bias + ci*nb`。
  若偏置已在 group_prepare 段准备到 TCM 中（见下文驻留契约），`AddBias.bias` 直接指向 TCM 缓冲区。
  后处理值按张量引用渲染，分配后为 `shared_buffer + offset` 局部指针，只切换地址，ABI 不变。

---

## spe_tile_cpy_nc（kernel-ext，旧版 v1 辅助内核）

> **旧版辅助内核**。此 ABI 和参考实现为旧 v1 稠密帧生成产物保留。当前 `LowerDwConv` /
> `LowerWindowPool` 对 `kDdr` 和 `kTcmScratch` 都直接在原输入上构造 v2 行表，均不生成
> `spe_tile_cpy_nc`。本节后续的 lowering 和代码生成形式只描述旧版生成产物。

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_tile_cpy_nc.h
template <typename T, size_t rank>           // 当前只支持 rank == 2
void spe_tile_cpy_nc(const T* in,            // NHWC base，已偏移到通道块起始 ch_start
                     T*       out,           // dense [tile_size..., out_channel]
                     const T* pad,           // 标量 pad 值（nullptr -> 0）
                     int64_t  in_channel,    // 全量输入通道数
                     int64_t  out_channel,   // 输出通道数（== c_count，尾块可能 < nb）
                     std::array<int64_t, rank> in_size,     // 输入空间 extent（元素）
                     std::array<int64_t, rank> in_stride,   // 输入空间 stride（元素）
                     std::array<int64_t, rank> tile_start,  // 窗口起点（可为负，halo）
                     std::array<int64_t, rank> tile_size);  // 窗口 extent
```

### 参考实现

```cpp
pad_val = pad ? pad[0] : T{0}
for h in [0, tile_size[0]):
    gh = tile_start[0] + h
    for w in [0, tile_size[1]):
        gw = tile_start[1] + w
        ok = 0 <= gh < in_size[0] && 0 <= gw < in_size[1]
        src = ok ? in + gh*in_stride[0] + gw*in_stride[1] : nullptr
        dst = out + (h*tile_size[1] + w)*out_channel
        for c in [0, out_channel): dst[c] = ok ? src[c] : pad_val
```

- 在 v1 稠密帧路径中，该内核是分离聚集读取与计算的数据搬移原语。
  它把带填充的 halo 感受野紧密复制到连续暂存区，供旧深度卷积和窗口池化内核无边界检查地读取。`tile_start` 可为负（`-pad`）。
- `in` 已偏移到通道块起点（调用方传入 `input + ch_start`）。
  `in_stride` 使用完整张量的物理步幅（`iw*cin` / `cin`），因此仍能从该偏移正确取得通道段。
  指针运算以元素为单位，不区分局部和全局。

### ir::Call（旧版 v1 生成产物）

- 旧 v1 lowering（深度卷积和窗口池化共用）显式装配全部 9 个运行时参数，即 `read = [in+in_ch_off, feature_tmp, 0 /*pad=nullptr*/, in_channel, out_channel,
  {in_h, in_w}, {in_h_stride, in_w_stride}, {h_start, w_start}, {kh, tile_w}]`、`write = [feature_tmp]`，属性为 `{name_space=spekernel_ext, dtype, rank=2}`。
- 代码生成只查注册表选择 `arch_space` 和模板，渲染 `reads`。
  ```cpp
  spe_tile_cpy_nc<T, 2>(in + in_ch_off, feature_tmp, nullptr, in_channel, out_channel,
                        std::array<int64_t, 2>{in_h, in_w},
                        std::array<int64_t, 2>{in_h_stride, in_w_stride},
                        std::array<int64_t, 2>{h_start, w_start},
                        std::array<int64_t, 2>{kh, tile_w})
  ```

---

## spe_pool2d_avg_nc / spe_pool2d_max_nc（kernel-ext，旧版 v1）

> **旧版兼容接口**与 `spe_conv2d_dw_nc` 相同，编译器只生成 v2。此处保留 v1 ABI 的语义记录，
> 包括平均池化 `divisor = kh*kw` 的计入填充假设，v2 才支持除数排除填充。

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_pool2d_avg_nc.h / spe_pool2d_max_nc.h
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t epilogue_type>
void spe_pool2d_avg_nc(void* in, void* out,          // 特化形式（dense 感受野 + 元素 stride）
                       int64_t ih, int64_t iw, int64_t cin, int64_t oh, int64_t ow,
                       int64_t ih_stride, int64_t iw_stride, int64_t oh_stride, int64_t ow_stride);
template <typename T>
void spe_pool2d_avg_nc_common(void* in, void* out,   // 通用形式（几何全 runtime，含 epilogue）
                              int64_t ih, int64_t iw, int64_t cin,
                              int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                              int64_t oh, int64_t ow,
                              int64_t ih_stride, int64_t iw_stride,
                              int64_t oh_stride, int64_t ow_stride, size_t epilogue_type);
// spe_pool2d_max_nc / spe_pool2d_max_nc_common 同构，avg→max
```

### 参考实现

```cpp
// avg
divisor = kh*kw
for ohi, owi, c:
    acc = 0
    for khi, kwi: acc += in_t[in_row_base + khi*ih_stride + kwi*iw_stride + c]
    out_t[ohi*oh_stride + owi*ow_stride + c] = acc / divisor

// max
for ohi, owi, c:
    acc = numeric_limits<T>::lowest()
    for khi, kwi: acc = max(acc, in_t[in_row_base + khi*ih_stride + kwi*iw_stride + c])
    out_t[ohi*oh_stride + owi*ow_stride + c] = acc
```

- 与深度卷积共用契约。输入为 `spe_tile_cpy_nc` 的稠密感受野，聚集读取与写入通过步幅解耦。
- 平均池化的除数为 `kh*kw`（计入填充），填充采样点（tile_cpy 补零）贡献 0。最大池化以 `lowest()` 起步，零填充不影响结果。

### ir::Call

- lowering（`LowerWindowPool`）显式装配全部 11 个运行时参数，即 `read = [feature_tmp, out+out_base, ih, iw, cin, oh, ow, ih_stride, iw_stride,
  oh_stride, ow_stride]`、`write = [out, out_base]`，属性为 `{name_space=spekernel_ext, dtype, nb, kh, kw, sh, sw, epilogue_type}`（平均池化 → MINMAXCLIP=128，最大池化 → NONE=1）。
- 代码生成只查注册表选择 `arch_space` 和模板并渲染 `reads`。
  `spe_pool2d_{avg,max}_nc` 在注册表中各有一项，按 func_name 区分。
  ```cpp
  spe_pool2d_avg_nc<T, nb, kh, kw, sh, sw, epilogue>(feature_tmp, out + out_base,
                                                      ih, iw, cin, oh, ow,
                                                      ih_stride, iw_stride, oh_stride, ow_stride)
  ```

---

<a id="spe_resize2d_linear_nc--spe_resize2d_nearest_nc-kernel-ext"></a>

## spe_resize2d_linear_nc / spe_resize2d_nearest_nc（kernel-ext）

TileCompiler 只注册 `pd_op.resize2d` 和 `LowerResize2d`。
共用前端和 Default 还支持 `resize1d` / `resize3d`，二者均无 TileCompiler lowering。
参见[各维数的算子契约](../okf-helper/references/resize.md)。

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
template <typename T, size_t nb, mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize2d_linear_nc(void* in, void* out, int64_t cin,
                            std::array<int64_t,2> i_full,    // 全局输入范围 (H,W)：scale 分子 + 全局语义帧
                            std::array<int64_t,2> o_full,    // 全局输出范围 (H,W)：scale 分母
                            std::array<int64_t,2> i_view,    // 输入视图范围 (H,W)：本调用 clamp 域
                            std::array<int64_t,2> i_origin,  // 视图在全局 src 坐标系原点
                            std::array<int64_t,2> o_start,   // 输出块在全局 dst 坐标系原点
                            std::array<int64_t,2> o_size,    // 输出块范围 (oh, ow)
                            std::array<int64_t,2> i_stride,  // 输入物理 H/W stride（元素单位）
                            std::array<int64_t,2> o_stride); // 输出物理 H/W stride（元素单位）
// spe_resize2d_nearest_nc 同构，多一个模板参 spe_resize2d_nearest_mode（FLOOR /
// ROUND_PREFER_FLOOR）。`cin` 是本块实际通道数（<= nb，尾块由调用方收缩）。
```

**直接聚集读取契约**。与当前 v2 深度卷积和池化一样不暂存特征，但不使用行表。
内核一次调用完成整个输出块，在内核中将目标坐标变换为源坐标，无暂存或填充。输入为视图，输出为块，两者都由范围、全局原点和物理步幅描述。
现有接口可直接表示以下四种分块坐标系。

| 场景 | `in` 基址 | `i_view` / `i_origin` | `out` 基址 | `o_start` / o_stride |
|---|---|---|---|---|
| 输入输出均全局（独立执行） | 全局张量 + 通道偏移 | `i_full` / `{0,0}` | 全局张量 + 块偏移 | 块全局原点 / 张量步幅 |
| 输入局部（生产者暂存区） | 暂存区基址 + 通道偏移 | 暂存区范围（含 halo）/ 生产者分块原点 − halo_before | 全局张量 + 块偏移 | 块全局原点 / 张量步幅 |
| 输出局部（写暂存区供下游使用） | 全局张量 + 通道偏移 | `i_full` / `{0,0}` | 暂存区基址 | 块全局原点 / 暂存区步幅 |
| 输入输出均局部（组内中间算子） | 生产者暂存区 | 暂存区范围 / 原点 | 消费者暂存区 | 块全局原点 / 各自暂存区步幅 |

契约有两条规则。**截断域为 `i_view`**，边缘块的视图原点在图像边界处裁剪，局部截断等价于全局截断，内部块永不触发截断。
**覆盖责任在调用方**，`i_view` 必须覆盖当前输出块的聚集读取范围，线性插值还包括 `floor+1` 采样点。
融合时由 halo 传播机制保证覆盖。

### 参考实现

```cpp
// 精确 int64 有理数坐标（无浮点），对任意 (i_full, o_full) 正确：
asymmetric : num = dst * i_full,                  den = o_full
half_pixel : num = (2*dst + 1)*i_full - o_full,   den = 2*o_full
q = floordiv(num, den)                            // 负数安全（half_pixel 低边会出负）
// linear taps（ONNX 边缘语义：越界取边界值，双 tap 塌缩时 blend 退化为边界像素）：
l0 = clamp(q   - i_origin, 0, i_view-1);  l1 = clamp(q+1 - i_origin, 0, i_view-1)
frac = float(num - q*den) / float(den)            // 仅作 blend 权重（值域 <= 2^24，f32 精确）
out  = (1-fh)(1-fw)*in[l0,w0] + (1-fh)fw*in[l0,w1] + fh(1-fw)*in[l1,w0] + fh*fw*in[l1,w1]
     // float 累加、T 上单次回写；整型 T 用 std::round（int8 linear）
// nearest 索引：
floor              : floordiv(num, den)
round_prefer_floor : floordiv(2*num + den - 1, 2*den)   // ties→floor（半下调）
```

- 旧版缩放约束（整数 1..32 上采样或 0.5 下采样）只用于**策略层路径选择**，不属于内核正确性约束。
- 标量有 18 个实例（线性插值 3 种 dtype × 2 种坐标模式，最近邻再乘 2 种 nearest_mode）。RVV 有 16 个实例。
  线性插值只支持 float/fp16，int8 线性插值的 i8→f32 转换链代价过高，保留在标量产物中。最近邻仅搬运通道，支持全部 dtype。

### ir::Call

- `pd_op.resize2d` 通过 `LowerResize2d` 直接调用现有 kernel-ext ABI。
  `read` 有 11 个参数（每个 `std::array` 计 1 个），属性为 `{name_space=spekernel_ext, dtype, nb, coordinate_mode[, nearest_mode]}`。
  模板中坐标模式和最近邻模式渲染为全限定枚举标识，未知值直接报错。
  ```cpp
  spe_resize2d_linear_nc<T, nb, spe_resize_op_coordinate_mode::COORDINATE_MODE_*>(
      in + ch_off, out + out_base, cin,
      MakeSpeArray{i_full}, MakeSpeArray{o_full}, MakeSpeArray{i_view}, MakeSpeArray{i_origin},
      MakeSpeArray{o_start}, MakeSpeArray{o_size}, MakeSpeArray{i_stride}, MakeSpeArray{o_stride})
  ```
- 当前 lowering 支持 NHWC、常量四维 `scales` 的空间整数上采样。N/C 缩放因子必须为 1，H/W 缩放因子可不同。
  导入时验证缩放与静态输出形状一致，再将几何信息保存在 `out_shape`，移除运行时 scales/ROI 占位。
  `linear` / `nearest` 均支持 `asymmetric`、`half_pixel`，最近邻支持 `floor`、`round_prefer_floor`。
  未提供属性时遵循 ONNX 默认值 nearest / half_pixel / round_prefer_floor。
  此 lowering 尚未接入动态 scales、sizes 输入、分数缩放、抗锯齿、axes 子集及其他坐标模式。
- 元素类型来自输入张量（`spe.dtype`）。QDQ 融合把最近邻 Resize 的数据移至 i8 后，这里直接分派 int8 实例。
  最近邻使用 RVV（纯通道搬运），线性插值的 int8 实例只有标量参考实现，且其舍入与 f32 往返不同，因此前端不移动线性插值边界。
  Q/DQ 只加在 Resize 外部，算子自身没有量化参数操作数。
- 外层 `For` 遍历批次、输出行和 NB32 通道块。每次调用覆盖该行的有效 W 段，`cin` 按通道尾块收缩。
  输入输出指针偏移和 H/W 步幅均以元素为单位。`o_start` 使用输出全局坐标，不能以线程局部坐标替代。暂存输出范围在全局图像边界处裁剪。
- `Resize2dSpmdParallelInterface` 将输入 H/W 固定为完整图像，N/C 跟随输出分块。
  通过 `RequiresBoundaryFeatureInput` 保留 DDR 输入边界，输出仍可切分并供后继算子融合。
  因此当前 lowering 不依赖整数仿射 halo 传播来表示有理数插值范围，也无须特征暂存或感受野行表。
  上表的局部输入 ABI 能力尚未用于生产路径的 lowering。
- `TileCompilerE2EResizeTest` 使用共用的 `BuildResizeSingleOp` 和 `DescribeResizeCase`（构造器与数值判据的唯一来源），通过独立插值参考值覆盖 linear/half_pixel 与 nearest/asymmetric 两种典型几何，检查多批次、通道尾块和 1/2/4/8 线程下的字节一致性。
  `SupportsResize` 只接受 f32/f16 且要求输出 dtype 等于输入 dtype，因此 TileCompiler 不接管**原生** int8 Resize。
  `TileCompilerFrontendResizeTest` 断言后端不接管三种不支持的插值、坐标和舍入组合。
  QDQ 形式由同一测试夹具的 qdq 变体覆盖。ONNX 侧仍是 f32，量化只发生在导入后的程序中。
  nearest/asymmetric 的 DQ-Resize-Q 由前端改写为 i8 Resize，端到端（e2e）测试以整数参考结果做零容差比较。
  线性插值的边界不移动，由 `TileCompilerFrontendResizeTest.QdqPayloadTransportsThroughNearestResizeOnly` 验证。

---

## spe_conv2d_dw_pack_weight（kernel-ext）

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h
template <typename T>
void spe_conv2d_dw_pack_weight(void* weight,   // [ic, kh, kw]
                               void* packed,   // [nc, kh, kw, nb]
                               int64_t ic, int64_t kh, int64_t kw, int64_t nb);
```

### 参考实现

```cpp
nc = ceil(ic / nb)
for b in [0, nc):
    for khi in [0, kh):
        for kwi in [0, kw):
            for c in [0, nb):
                cc = b*nb + c
                packed[((b*kh + khi)*kw + kwi)*nb + c] = cc < ic ? weight[cc*kh*kw + khi*kw + kwi] : 0
```

- 深度卷积权重转置并分块为 `[IC,KH,KW] → [NC,KH,KW,NB]`，供 `spe_conv2d_dw_nc` 使用。
  **无 mmt4d 分块**，因为深度卷积不跨通道归约，`nb` 只表示通道分块，尾块补零。
  ONNX 深度卷积权重通常为四阶（rank-4）`[ic, 1, kh, kw]`，打包算子在 PIR 层将其作为 `[ic,kh,kw]`（第二维 == 1）处理。

### ir::Call

- lowering（`LowerConv2dDwPackWeight`，初始化路径）显式装配全部 6 个运行时参数，即 `read = [weight, packed, ic, kh, kw, nb]`、`write = [packed]`，属性为 `{name_space=spekernel_ext, dtype}`。
- 代码生成的 `SpineTileCompilerInit` 段使用同一结构化渲染器（HostArch）。
  目标指针已由公共序言按常量内存池的规划偏移绑定。
  ```cpp
  spe_conv2d_dw_pack_weight<T>(const_cast<void*>(weights[<weight_idx>]),
                               constant_buffer[<index>], ic, kh, kw, nb)
  ```

---

## spe_conv2d_gdw_pack_weight（kernel-ext）

### 接口定义

```cpp
// src/spine_kernel_ext/inc/spe_kernel_ext.h（mlir::speir::spekernel_ext::scalar）
template <typename T>
void spe_conv2d_gdw_pack_weight(void* weight,   // [ic * mult, 1, kh, kw]（1D 时 kh = 1）
                                void* packed,   // [nc, kh, kw, mult, nb]
                                int64_t ic, int64_t kh, int64_t kw,
                                int64_t nb, int64_t multiplier);
```

- 将分组深度卷积权重 `[IC*M, 1, KH, KW]` 重排为 `[NC, KH, KW, M, NB]`（`NC = ceil(IC / NB)`，`M ∈ {2, 4}`，输入通道尾块补零）。
- `LowerConv2dGdwPackWeight`（仅 `module_init` 路径）装配 7 个运行时参数 `[weight, packed, ic, kh, kw, nb, mult]`，属性 `{name_space=spekernel_ext, dtype}`，由 `SelectGdwPackWeight` 固定选择 `scalar` 命名空间。

---

<a id="spe_memcpy2d"></a>
## spe_memcpy2d（scalar / rvv）

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_memcpy2d.cc
template <size_t element_bytes>
void spe_memcpy2d(void* in, int64_t in_offset, int64_t in_stride_0,
                  void* out, int64_t out_offset, int64_t out_stride_0,
                  int64_t n, int64_t c);
```

### 参考实现

```cpp
input_ptr  = in + in_offset;  output_ptr = out + out_offset
copy_size = c * element_bytes
for i in [0, n):
    spe_memcpy(output_ptr, input_ptr, copy_size)
    input_ptr += in_stride_0; output_ptr += out_stride_0
```

- 按行进行 2D memcpy（字节单位），共 `n` 行，每行 `c` 个元素，输入和输出行步幅分别为 `in_stride_0`/`out_stride_0`。
- 深度卷积不再用 memcpy2d 取权重块。
  打包权重现为 `[NC,KH,KW,NB]` 分块布局，通道块是连续的 `[KH,KW,NB]` 平面，卷积体直接用 `spe_memcpy` 复制（见 `spe_conv2d_dw_pack_weight`）。

### ir::Call

- lowering（`DwConvOp` 权重块）显式装配全部 8 个运行时参数，即 `read = [weight, in_offset, in_stride0, weight_tmp, 0, out_stride0, kh*kw, c_count]`、`write = [weight_tmp]`，属性为 `{name_space=spekernel, dtype}`。
- 代码生成只查注册表选择 `arch_space` 和模板并渲染 `reads`。
  ```cpp
  spe_memcpy2d<element_bytes>(weight, in_offset, in_stride0, weight_tmp, 0, out_stride0, kh*kw, c_count)
  ```

---

<a id="spe_unary"></a>
## spe_unary（公共标量 / RVV）

本节供查阅旧公共 ABI。当前 TileCompiler 生成[扩展 2D 调用](#pointwise-2d)。

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_unary.cc
template <typename in_type, typename out_type, spe_unary_op op>
void spe_unary(MEMREF_ARGDEF_STRIDEN(in_type,  in,  1),
               MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
               int64_t size,
               void* config);   // spe_unary_config*，仅 clip/leaky 等参数化 op 非 null
```

### 参考实现

```cpp
for i in [0, size):
    in_val  = in_ptr[i]
    out_val = out_ptr[i]
    Relu:      out_val = max(0, in_val)
    Tanh:      out_val = tanh(in_val)
    Sigmoid:   out_val = 1/(1+exp(-in_val))
    Exp:       out_val = exp(in_val)
    Clip:      out_val = clamp(in_val, cfg->parameters.Clip.minimum, cfg->parameters.Clip.maximum)
    HardSigmoid: out_val = clamp(cfg->parameters.HardSigmoid.alpha * in_val
                                 + cfg->parameters.HardSigmoid.beta, 0, 1)
    HardSwish: out_val = in_val * clamp(cfg->parameters.HardSigmoid.alpha * in_val
                                        + cfg->parameters.HardSigmoid.beta, 0, 1)
    out_ptr[i] = out_val
```

`op` 枚举（`spe_unary_op`，`spe_kernel_op_types.h`）：
`Relu/LeakyRelu/Tanh/Sigmoid/Clip/HardSigmoid/Swish/HardSwish/Exp/…`。

### ir::Call

- 旧公共 1D 调用有 8 个读参数（当前 lowering 使用上述 2D ABI），读写参数为 `read = [in, in_offset, in_bytes, out, out_offset, out_bytes, size, config]`、`write = [out, out_offset]`，属性为 `{name_space, dtype, semantic=op->name()}`。
  普通浮点一元运算（含 Sigmoid/Swish）的 `name_space` 为 `spekernel`。
  `config` 是嵌套的 `spe_unary_config` IR 值。
  clip 显式携带 min/max 两个标量表达式，张量边界的 Load 包含该存储自身的元素偏移。
  swish 固定 alpha=1，hard_sigmoid 携带 slope/offset，hard_swish 固定 alpha=1/6、beta=0.5，GELU 显式携带 precision_mode。
  普通一元运算用 `0` 占位，渲染为 nullptr。
- 代码生成渲染 `reads`，将参数化一元运算的配置渲染为 `mlir::speir::SpineTemp(mlir::speir::MakeSpineUnaryConfig(op, minimum, maximum, alpha, beta, precision_mode))`。
  按值构造的临时量经转发引用物化并取指针，纯右值的生命周期覆盖包含内核调用的完整表达式。
  `spe_unary` 的配置参数是 `void*`，需要非 const 指针。最后一个实参指定该调用点请求的实现。
  **量化（i8→i8）调用点传 1，浮点 `GeluErf` 缺省传 1（QuickGelu，设 `SPACEMIT_EP_DISABLE_QUICK_GELU=1` 时传 0），其余浮点调用点传 0**，原因见下文。
  ```cpp
  spe_unary<T, T, spe_unary_op::Sigmoid>(in, in_offset, sizeof(T), out, out_offset, sizeof(T), size, nullptr)
  // clip:
  spe_unary<T, T, spe_unary_op::Clip>(in, in_offset, sizeof(T), out, out_offset, sizeof(T), size,
                                      mlir::speir::SpineTemp(mlir::speir::MakeSpineUnaryConfig(
                                          spe_unary_op::Clip, min_value, max_value, 1.0f, 0.0f)))
  // hard sigmoid:
  spe_unary<T, T, spe_unary_op::HardSigmoid>(in, in_offset, sizeof(T), out, out_offset, sizeof(T), size,
      mlir::speir::SpineTemp(mlir::speir::MakeSpineUnaryConfig(spe_unary_op::HardSigmoid, 0.0f, 0.0f, slope, offset)))
  ```
`SpineTemp` / `MakeSpineUnaryConfig` 定义在生成源码引入的 `spacemit_epc_core.h` 中，代码生成只输出全限定调用。

### `precision_mode` 与量化调用点的查表实现

`spe_unary_config.precision_mode` 是同一算子的两种实现之间的选择，含义**按算子而定**，只有定义了它
的算子可以收到非 0 值：

- **量化整数算子**（sigmoid / swish / gelu）先在库中对每个 int8 编码值按算子自身的逐元素多项式求值一次，构造 256 项表，再按编码值聚集查表。
  因此 i8→i8 调用点使用 `1` 和 `0` 的结果**逐位相同**，内层循环每个 VLEN 的向量指令从约 45 条降至约 7 条。
  TileCompiler 对这些量化调用点传入 `1`，避免回到逐元素路径。实测占比见该次评估的运行记录。
- **f16/f32 算子**通过 `precision_mode` 在两种**不同的近似**间选择（如 QuickGelu 与精确 `GeluErf`）。
  除浮点 `GeluErf`（`approximate="none"`）缺省选择模式 `1`（QuickGelu）且可通过 `SPACEMIT_EP_DISABLE_QUICK_GELU=1` 切回模式 `0`（精确 `GeluErf`）外，其余非量化调用点保持 `0`。代码生成只渲染 lowering 提供的值，不按算子名单判断。
  哪些调用点传 1 由 `LowerElementwise` 决定（见 `tile_op_strategy.h` 中的 `kSpeUnaryTableMode` 与 `kSpeUnaryQuickGeluMode`）。

浮点 `GeluErf` 总是显式传入配置：缺省模式为 `1`（QuickGelu，`x * sigmoid(1.702 * x)`），设置 `SPACEMIT_EP_DISABLE_QUICK_GELU=1` 时显式传入模式 `0`（精确 `GeluErf`）。
`approximate="tanh"` 仍选择 GeluTanh，该内核忽略配置。CodeGen 只生成请求的模式，不决定数值策略。

HardSigmoid/HardSwish 的 f16/f32 产物已列入标准 `spekernel` 产物表，两者都使用 `parameters.HardSigmoid.alpha/beta`。
HardSwish lowering 总是显式传入 `1/6, 0.5`，不依赖内核对空配置的隐式默认行为。

<a id="spe_unary-精确族-sigmoidswish-spekernel_ext"></a>
### spe_unary 精确族（Sigmoid/Swish × f32/f16，`spekernel_ext`）

**当前路径**保留下述旧高精度 `spe_unary` 实例，但 `SelectSpeUnary2DNs` 不会选用它们。
`LowerElementwise` 和 `LowerSEModule` 使用 `spekernel_ext::spe_unary_2d`，保留公共标量和 RVV 算术。
以下测量只描述历史高精度族，不代表新的 2D 数值契约。

**误差来源**。
第三方 RVV sigmoid/swish 内核（f32/f16）直接用 `vfrec7.v`（7 位倒数估计，无牛顿精化）并错误应用 Cody-Waite 低次项，输出相对误差约为 1e-3。
EfficientNet 深度卷积的权重和（Σ|w|~325）将误差放大 50-300×，导致 effb0_f32/f16、effb1_f32 共 9 个配置精度检查失败。
扩展内核保留第三方 exp 多项式，仅修正两处。
范围缩减采用正确的两步 Cody-Waite（`z + k*ln2_lo`），倒数改为 `vfrec7` 加**两步牛顿精化**（每步一条 vfnmsac 和一条 vfmacc，约 1/2 ulp/步，两步达到约 1 ulp。
一步只有 2^-14，精度不足）。下表为 qemu rv64 实测结果。

| 内核 | 扩展实现最大误差 | 第三方 RVV 最大误差 | 改善 |
|---|---|---|---|
| sigmoid f32 | 8.6e-8（≤3 ulp） | 2.14e-3 | ~25000× |
| swish f32 | 1.24e-6（≤4 ulp，多一次乘法舍入） | 1.33e-3 | ~1000× |
| sigmoid/swish f16 | 对双精度参考 ≤1 ulp（全 f16 域密集扫描） | — | — |

标量产物使用 double 和 `std::exp` 作为参考实现，供 x86 路径和非 RVV 回退使用，与第三方标量语义对齐。

**配置契约**。
扩展 `spe_unary` 与第三方 OP_DECL_UNARY 逐参一致，有 8 个运行时参数，含 `void* config`。
Swish 从 `spe_unary_config::parameters.Swish.alpha` 读 α，配置为空时默认 1.0。
Sigmoid 浮点实现忽略配置，lowering 传 nullptr 占位。
**量化**实现的 `precision_mode` 见 [spe_unary（公共标量 / RVV）](#spe_unary) 的 `precision_mode` 小节。
当前 lowering 的 swish 配置由代码生成器 `EmitUnaryConfigExpression` 渲染为 `mlir::speir::MakeSpineUnaryConfig(spe_unary_op::Swish, 0.0f, 0.0f, 1.0f, 0.0f)`。
**α 恒为 1.0，硬编码在代码生成器中**。Tile lowering 暂不生成 α≠1 的 swish。
将来若引入这类算子（模型带可学习 β），必须让配置支持传递 α，否则会静默按 α=1 计算。

**f16 NaN 语义**为对齐双精度参考，特意与第三方 RVV 保留以下三处差异。逐位对比基线时需考虑这些差异。
1. `|x|` 通过掩码合并截断，避免 `vfmin` 的 minNum 语义丢失 NaN 向量通道，保证 **sigmoid(NaN)=NaN**。
2. 负支路超过截断点时置零，精确得到 `sigma(-Inf)=0`、`swish(-Inf)=NaN`，与双精度参考一致。
3. f16 swish 饱和到 ±65504 时保留**饱和前**乘积的 NaN 掩码，使 **swish(NaN)=NaN**。
   第三方 vfmin/vfmax 会把 NaN 截断为数值。f16 swish 尾部饱和到 ±65504 与第三方一致。
   扩展**标量**实现不饱和，double→f16 存储直接得到 ±Inf，与第三方标量一致。这是同一算子在标量和 RVV 实现间已知的尾部差异。

**QuickGelu 说明**。
α≠1 时（QuickGelu α=1.702），RVV 内核复用 swish 实现（`spe_unary_inner_kernel.h` 中的 `_spe_unary_f32f32_quickgelu` / `_spe_unary_f16f16_quickgelu`），浮点 `GeluErf` 经 `precision_mode = 1` 缺省启用（设 `SPACEMIT_EP_DISABLE_QUICK_GELU=1` 回退至精确 `GeluErf`）。

---

<a id="spe_binary"></a>
## spe_binary（scalar / rvv）

本节供查阅旧公共 ABI。当前 lowering 使用[扩展逐点 2D 接口](#pointwise-2d)。

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_binary.cc
template <typename lhs_type, typename rhs_type, typename out_type, spe_binary_op op, bool vector_scalar>
void spe_binary(MEMREF_ARGDEF_STRIDEN(lhs_type, lhs, 1),
                MEMREF_ARGDEF_STRIDEN(rhs_type, rhs, 1),
                MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
                int64_t lhs_size, int64_t rhs_size, int64_t out_size);
```

### 参考实现

```cpp
for i in [0, out_size):
    lhs_val = lhs_ptr[i]; rhs_val = rhs_ptr[i]      // vector_scalar=false 时
    ADD: out_val = lhs+rhs; SUB: lhs-rhs; MUL: lhs*rhs; DIV: lhs/rhs
    out_ptr[i] = out_val

// vector_scalar=true 时（二元广播标量形式）：
for i in [0, out_size):
    lhs_val = lhs_size == 1 ? lhs_ptr[0] : lhs_ptr[i]
    rhs_val = rhs_size == 1 ? rhs_ptr[0] : rhs_ptr[i]
    out_ptr[i] = lhs_val op rhs_val
```

`op` 枚举：`ADD/SUB/MUL/DIV/MUL_ADD/POW/PReLU`。

#### 标量广播规则（大小三元组与模板尾参）

逐元素二元运算的任一操作数若为**广播标量**（完整形状的元素数为 1，即只为该操作数分配 1 个元素），必须生成向量与标量运算的内核调用。

- **标量侧大小恒为 1**，不得使用向量侧宽度。
- 模板尾参 `vector_scalar` 取 `true`，由 lowering 写入属性 `spe.vector_scalar`，代码生成器读取该属性，选择注册的 `<true>` 产物并渲染尾参。
- 右侧标量使用 `(vector_size, 1, vector_size)`，左侧标量使用 `(1, vector_size, vector_size)`。
  SUB/DIV 的左侧标量走内核的 fv/vf 形式。
  ADD/MUL 的左侧标量由内核利用交换律**交换操作数后走 vf**（spe_binary.cc:299-308）。
  两侧都是标量时（输出 1 个元素）退化为 `(1, 1, 1)`，与 vv 形式语义等价。
  DIV 的数值差异 ≤1 ulp，因 `<true>` 的右侧标量走 `1/x` 后乘，vv 走 `vfdiv.vv` 精确除法。

**越界原因**。`<false>`（vv）内核按元素逐段读取 RHS，RVV 汇编对 RHS 指针执行 `vle16.v`。
若将 1 个元素（fp16 即 2 字节）的缓冲区交给 size=6 的 vv 调用，内核会读取 12 字节，**静默越界读取堆内存**。
mnv3s_f16 的 SE 缩放链（`Add(x+3)`/`Div(/6)` 标量常量）曾因此将每 6 个通道中的 5 个缩放通道污染为 `clip(±inf)` 的 0/1，最终 softmax 输出虚假的主类别。

**检查失败即报错**。是否广播**只按轴映射结构判定**，不根据大小三元组推断。
`LinearPointwiseSuffix`（`src/paddle/cinn/hlir/spe/tile_access_lowering.cc`）逐轴检查向量后缀内该操作数是否有映射轴。
只有**没有任何映射轴**时才是广播（`broadcast = vector_begin < rank && !has_mapped_axis`），大小随即取 1。
后缀既含映射轴又含未映射轴时判为非线性，该轴留在迭代循环内，**不**并入向量段。缓冲区安全另由**逐块证明**保证。
`NormalizePointwiseSpan` 的 `required_guard` 要求存储有效且包含**请求区间**，广播操作数的请求区间收缩为单点。
绑定校验器须在冻结的分块网格上证明该条件（`VerifyPointwiseAccess` → `ProveBlockPredicate`，`src/paddle/cinn/hlir/spe/tile_invocation_binding.cc`），无法证明时在编译期报错。
内核自身的 `SPE_ASSERT` 只检查三个大小彼此相等，看不到缓冲区实际大小，无法拦截此类缺陷。

**符号长度下的有效性**。旧静态断言“元素数 == 1 或 ≥ vector_size”在长度变成符号量（分块窗口）后只能跳过，因而失效。
轴映射判断和 `required_guard` 证明均基于结构，与长度是否为常量无关。
因此 `lhs_size` / `rhs_size` / `out_size` 可为**逐块表达式**（`x86` 侧表现为共享的 `tile_scalar_*`）。
契约不要求常量，只要求广播侧的值恰为字面量 1，非广播侧与 out_size 为同一个表达式。
`test/spe/spe_eltwise_test.cc` 按此断言。

**fp16 DIV 精度**。
RVV 的 `<true>` DIV 遇到右侧标量时先计算 `rhs_val = 1/rhs_val`，再执行 `vfmul.vf`，多一次舍入，误差约 1 ulp。
左侧标量使用 `vfrdiv.vf` 精确除法。
hsigmoid 的 /6 属于前者，误差约 1 ulp（相对误差约 5e-4），远低于 f16 端到端容差，可以接受。
标量（x86）实现使用 double 精确除法，两侧数值测试各按自身精度验证。

### ir::Call

- 旧公共 1D 二元调用有 12 个读参数（当前 lowering 使用 13 个读参数的 2D 接口）。
  读写参数为 `read = [lhs, lhs_offset, lhs_bytes, rhs, rhs_offset, rhs_bytes, out, out_offset, out_bytes, lhs_size, rhs_size, out_size]`、`write = [out, out_offset]`，属性为 `{name_space=spekernel, dtype, semantic=op->name(),
  vector_scalar}`（仅二元写入，0 = 向量×向量，1 = 任一侧广播标量）。
- 代码生成只查注册表选择 `arch_space` 和模板，渲染 `reads`。尾参取自 `spe.vector_scalar`，缺省为 0。
  ```cpp
  // 向量 × 向量（三个 size 相等）
  spe_binary<T, T, T, spe_binary_op::ADD, false>(lhs, lhs_offset, sizeof(T), rhs, rhs_offset, sizeof(T),
                                                  out, out_offset, sizeof(T), size, size, size)
  // 向量 × 标量（rhs 广播标量；lhs 标量时为 (1, size, size)）
  spe_binary<T, T, T, spe_binary_op::ADD, true>(lhs, lhs_offset, sizeof(T), rhs, rhs_offset, sizeof(T),
                                                 out, out_offset, sizeof(T), size, 1, size)
  ```

---

<a id="spe_cast"></a>
## spe_cast（scalar / rvv）

本节供查阅旧公共 ABI。当前 lowering 使用[扩展逐点 2D 接口](#pointwise-2d)。

### 接口定义

```cpp
template <typename in_type, typename out_type>
void spe_cast(MEMREF_ARGDEF_STRIDEN(in_type, in, 1),
              MEMREF_ARGDEF_STRIDEN(out_type, out, 1),
              int64_t size);
```

RVV 注册了 `uint8_t/int32_t/int64_t/float/_spe_fp16_` 之间的实际转换组合，没有显式实例的类型组合回退到标量。

当前 `pd_op.cast` 使用 `spe_cast_2d<I,O>`，与一元运算共用完整矩形规范化逻辑，输入和输出各自使用独立字节行距。
稠密缓冲区仍只需一次调用。通道间有空隙时折叠为行，非单位内部步幅转换为单列矩形。`module_init` 中的常量偏置 Cast 也走此路径。
不再基于截断重建地址，也不采用旧 1D 步幅解释。参见[当前 ABI](#pointwise-2d)。

组级融合时，Cast 使用 Identity 并行和临时缓冲区接口，可融合到生产者组（`gemm → cast` 中 Cast 是 GEMM 组内逐元素尾部，一次调用覆盖结果），也可与消费者同组（`cast → transpose` 中开头的 Cast 与 permute 同区域）。
**mmt4d 输出直接写 f32** 可消除中间 f16 结果及末次舍入，但需要实例化 f32 输出的 mmt4d 汇编。
第三方 RVV 实现围绕 f16 汇编代码块做显式特化，这项工作留待后续处理。

<a id="spe_reduce_max_cn"></a>
## spe_reduce_max_cn（第三方兼容实现，scalar / rvv）

### 接口定义

```cpp
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_max_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c, int64_t n, int64_t n_start, void *epilogue);
```

RVV 与标量目前均只保留 `EPILOGUE_TYPE_NONE` 的 float/fp16 实例。

<a id="spe_reduce_avg_cn"></a>
## spe_reduce_avg_cn（第三方兼容实现）

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_reduce_avg_cn.cc
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_avg_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type,  in,  2),
                       MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                       int64_t c,         // 规约轴（spatial）
                       int64_t n,         // 通道数
                       int64_t n_start,   // 通道起始（当前恒 0）
                       void* epilogue);
```

### 参考实现

```cpp
for ni in [0, n):
    out_val = 0
    for ci in [0, c):
        out_val += in[ci*in_stride[0] + ni*in_stride[1]]
    out_val /= c
    if epilogue_type == MINMAXCLIP:
        out_val = clamp(out_val, min_value, max_value)   // epilogue 为 null 时取类型极值
    out[ni*out_stride[0]] = out_val
```

- `in_stride[0]` 为全通道空间步幅（字节），使相邻空间位置（相距 `full_c` 个通道）沿归约轴相加。
  `n` 遍历通道轴，`in_stride[1] == sizeof(in_type)`、`out_stride[0] == sizeof(out_type)`。
- `epilogue == nullptr` 时取 `numeric_limits<out_type>` 极值（安全）。

第三方 `spekernel` 的同名归约保留原有方向、三个模板参数和 10 个读参数。
NHWC GlobalAveragePool 使用下面的扩展 `_nc` 实现。

<a id="spe_reduce_avg_nc-kernel-ext"></a>
## 扩展归约（spekernel_ext，scalar / rvv）

### 接口和布局

普通 `spe_reduce_{nc,cn}` 和量化 `spe_reduce_quantize_{nc,cn}` 均将操作类型收进
`mlir::speir::spekernel::spe_reduce_op` 模板参数（普通支持 `ReduceSum`/`ReduceMean`/`ReduceMin`/`ReduceMax`，
量化支持 `ReduceMean`/`ReduceSum`）：

```cpp
template <typename in_type, typename out_type, spe_reduce_op op>
void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c, int64_t n);

template <typename in_type, typename out_type, spe_reduce_op op>
void spe_reduce_quantize_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                            int64_t c, int64_t n,
                            float in_scale, int32_t in_zero_point,
                            float out_scale, int32_t out_zero_point);
```

两种方向都先传独立输出数 `c`，再传每个输出的归约长度 `n`。以第 `j` 个输出
和第 `i` 个归约元素为例，所有偏移和步长都以字节计。

| 后缀 | 输入 | 输入相对 `in + in_offset` 的字节偏移 | 典型场景 |
| --- | --- | --- | --- |
| `_nc` | `[n,c]` | `i*in_stride[0] + j*in_stride[1]` | NHWC 全局池化、SE、跨行归约 |
| `_cn` | `[c,n]` | `j*in_stride[0] + i*in_stride[1]` | NCHW 全局池化、连续尾轴归约 |

输出写到 `out + out_offset + j*out_stride[0]`。调用端已将通道切片起点计入输入输出偏移。
扩展归约不接收 start、后处理指针或后处理模板参数。需裁剪时保留独立的 Clip。窗口池化仍按自身的行表和后处理契约执行。

普通四族的输入输出同型，均覆盖 FP16、FP32、FP64，以及 8、16、32、64 位的有符号和
无符号整数。量化 Avg 支持 INT8 输入和 INT8、FP16、FP32 输出，量化 Sum 支持 INT8
输入输出。量化归约对完整的整数和作零点修正，只有 Avg 除以 `n`。INT8 输出最后
执行一次重量化，浮点 Avg 输出直接存实域均值，忽略输出编码。内核类型覆盖范围与
ONNX 准入条件分别维护。

### ir::Call 和 EmitC

```text
reads  = [in, in_offset, {in_pitch, in_bytes},
          out, out_offset, {out_bytes, out_bytes}, c, n]
quantized_reads = reads + [in_scale, in_zero_point, out_scale, out_zero_point]
writes = [out, out_offset]
```

`LowerMean` 和 `MakePoolReduction` 显式传入 8 或 12 个读参数，并在写依赖中保留同一
输出张量和字节偏移。NHWC 全局池化的 `in_pitch` 是实际空间行距，`c` 是通道尾块
裁切后的有效元素数，`n=H*W`。SE 的 GAP 取全部 `C` 个通道，量化时向 FP16 临时向量
写入结果，输出编码传 `1.f, 0`。量化 Sum 有两种布局的 ABI 注册，当前图融合仅在
Default 使用。详见[量化归约](../okf-helper/references/nn.md#quantized-average-pooling-and-reduction)。

EmitC 按 `(spe.name_space, spe.func_name)` 选择注册项。扩展归约的模板由
`spe.dtype`、`spe.out_dtype`（缺省等于前者）和 `spe.semantic`（映射为 `spe_reduce_op`）
共同决定。扩展声明与第三方 `spe_reduce_{sum,avg,max}_{nc,cn}` 无同名冲突，统一登记在
`kKernelDecls`。变更前生成的扩展归约调用需重新编译。

---

<a id="spe_memcpy2d_quantize"></a>
## spe_memcpy2d_quantize（scalar / rvv）

保留的公共再量化 ABI 供旧调用方兼容使用。
当前 `pd_op.requantize_linear` 生成扩展 `spe_requantize_2d` 调用，将显式 `DQ -> Q`（i8→f32→i8）合为一轮整数读写。
若 f32 中间值作为图输出可被观察，则不合并。下文保留旧接口和算术依据，新接口沿用这些数值路径。

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_memcpy2d_quantize.cc
template <typename in_type>
void spe_memcpy2d_quantize(void* in, int64_t in_offset, int64_t in_stride_0,
                           void* out, int64_t out_offset, int64_t out_stride_0,
                           float in_scale, int32_t in_zero_point,
                           float out_scale, int32_t out_zero_point,
                           int64_t n, int64_t c);
```

- **偏移和步幅均以元素为单位**（`reinterpret_cast<in_type*>(in) + in_offset`、`input_ptr += in_stride_0`），与 `spe_memcpy2d<element_bytes>` 的字节单位不同。
  这是本文件第 3 条全局约定的唯一例外。
- 只实例化 `int8_t` / `uint8_t`，输入和输出同类型，模板只有一个参数。
- `n` 行、每行 `c` 个元素；行跨步 `in_stride_0`/`out_stride_0` 是**元素**单位，`n == 1` 时只被
  循环自增用一次，属惰性参数。`in_stride_0 >= c` 是合法输入：内核按行跨步推进，所以一个
  `[rows, c]` 的二维区域可以一次搬完，不需要连续的 `rows*c` 元素。

### 算术契约（**按实现分别陈述**）

同名内核在两种实现上的 f32 表达式并不等价，差异在于减法和乘法的结合顺序。

**① 标量实现**适用于无 RVV 的目标（即 x86 宿主构建），初始化和前向均走此路径。它合并零点，先截断再舍入。

```cpp
io_scale = in_scale / out_scale;                       // f32
io_zp    = out_zero_point - in_zero_point * io_scale;  // f32
v = static_cast<float>(x) * io_scale + io_zp;  clamp(v, -128, 127);  nearbyintf(v);
```

**② RVV 实现**适用于 K3。初始化阶段的架构为 `HostArch(arch_)`，保留 RVV，因此初始化与前向均走此路径。
它包含两种算术实现。

- `n/4 != 0` 的主体在 **fp16** 中执行 `vfmadd`（`merged_zp`/`scale_fp16`），相对误差约为 2⁻¹¹。
- `n%4` 的尾部行（**`n ∈ {1,2,3}` 时只走此路径**）执行 `vwsub.vx(x - in_zp)`（i16 精确）→ `vfwcvt.f.x.v` → `vfmul.vf(scale)` → `vfadd.vf(out_zp)` → `vfncvt.x.f.w` → `vnclip`（移位 0，不参与舍入），即先减零点，再乘，最后加。

`vfncvt.x.f.w` / `nearbyintf` 均使用**当前环境的 `frm`**。
本仓库不修改它们，实际模式为 RNE，因此契约是依赖环境舍入模式（当前 RNE）。

**算术路径由 `n` 决定，lowering 不能单方面选择**。`n >= 4` 时设备侧进入 fp16 主体。
用 `numpy` 逐位复现（20000 组编码 × 全部 256 个 i8 取值，缩放因子 `2^U(-9,1)`、零点 `U{-128..127}`）时，f32 尾部与标量参考只差 15/5120000 个元素（max|Δ|=1），而 fp16 主体有 1.91% 元素偏差、max|Δ|=128（含 656/20000 组编码的 fp16 溢出）。
将缩放因子收窄至 `2^U(-9,-6)` 后，fp16 主体仍有 2.11% 元素偏差。
因此 `LowerRequantizeLinear` 只在**行步幅均匀**时将整块行折入 `n`。
这是再量化边界在分段视图上避免逐像素调用的唯一途径，算术路径按上表随 `n` 选择。

### 数值差异（替换显式 DQ/Q 时的实测）

复现时旧组合为 `spe_dequantize`（整数精确减零点，再用 f32 乘 `in_scale`）加公共 `spe_quantize`（f32 路径，`scale = 1.0/out_scale`）。
两个缩放因子各自按对数均匀分布 `2^U(-9,1)` 取值，两个零点各自服从 `U{-128..127}`。
每组编码遍历全部 256 个 i8 取值。下表列出 20000 组编码中出现差异的组数。

| 对比 | 差异组数 |
| --- | --- |
| 标量合并式与 RVV 尾部行 | 9 |
| 标量合并式与旧 `DQ∘Q` 组合 | 9 |
| RVV 尾部行与旧 `DQ∘Q` 组合 | 2 |

**缩放因子很小**（≪1）时，设备侧与被替换的旧组合几乎一致，只差 `out_scale` 用除法还是乘倒数。x86 标量与两者都略有偏差。
缩放因子量级接近 1 时排序会反转。
现有测试夹具的编码（池化 `0.125/-11 → 0.09375/6`、二元乘法 `0.125/0 → 0.015625/0`）在三种表达式下对全部 256 个 i8 值均逐位一致。

### ir::Call

当前 `LowerRequantizeLinear` 在扩展命名空间生成 `spe_requantize_2d<I,O>`，使用字节偏移和行距，几何参数在编码之前。
参见[当前 2D ABI](#pointwise-2d)。上述旧公共签名保留为算术和兼容性参考，旧函数指针不能绑定新模板。
`FoldPointwiseRows` 保留 n/c，完整区域证明使用 `PointwiseCoveredBlock`，不再只用首行锚点。

---

<a id="spe_memcpy"></a>
## spe_memcpy（scalar / rvv）

### 接口定义

```cpp
// thirdparty/spine-kernel/src/scalar/spe_memory.cc
void spe_memcpy(void* dst, const void* src, int64_t size);   // size 单位字节
```

### 参考实现

```cpp
memcpy(dst, src, size)
```

### ir::Call

- lowering（权重暂存或初始化复制）显式装配全部 3 个运行时参数，即 `read = [dst, src /*或 src+off*/, size_bytes]`、`write = [dst]`，属性为 `{name_space=spekernel, dtype}`。
  dst 同时出现在 reads（ABI 第 1 参）和 writes（副作用集合）中。
- 代码生成只查注册表选择 `arch_space` 并渲染 `reads`。
  ```cpp
  spe_memcpy(weight_tmp, weight, kh*kw*cin*elem_bytes)
  ```

---

## 后处理位掩码（`spe_kernel_op_types.h`）

| 常量 | 值 | 含义 |
|---|---|---|
| `EPILOGUE_TYPE_NONE` | 1 | 纯 C=A·B |
| `EPILOGUE_TYPE_MINMAXCLIP` | 128（`1<<7`） | 裁剪到 [min,max]（relu = [0,+inf]） |
| `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP` | 136（`1<<3\|1<<7`） | 加偏置并裁剪（裁剪无界时等价于只加偏置） |
| `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT` | 140（`1<<2\|1<<3\|1<<7`） | int8 再量化 |
| `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT` | 138（`1<<1\|1<<3\|1<<7`） | int8 反量化 |

`spe_epilogue_params_t<float>` 的字段包括 `AddBias{ bias, bias_stride_0 }`、`MinMaxClip{ f_min_value,
f_max_value, min_value, max_value }`、`MulScalar`、`LeakyRelu`、`PReLU` 等，按后处理掩码选择性填充。
**不增加独立的 `EPILOGUE_TYPE_ADD_BIAS` 定义或实例**。
纯偏置用 `ADD_BIAS_MINMAXCLIP` 加无界裁剪区间表示。
无裁剪时 lowering 将 `f_min_value/f_max_value` 显式写为类型边界，fp16 输出为 ±65504，fp32 为 ±FLT_MAX。
后处理结构体固定为 `spe_epilogue_params_t<float>`，内核统一按 float 解读。

## 标量显式实例化矩阵（对比测试须使用这些组合，否则链接失败）

| dtype | mmt4d 分块（标量已实例化） |
|---|---|
| fp32 | `{16,32,8}` + `ADD_BIAS_MINMAXCLIP(136)`；transb `{8,32,8}` + `ADD_BIAS_MINMAXCLIP(136)` |
| fp16 | `{16,32,8}` + `ADD_BIAS_MINMAXCLIP(136)`、`ADD_BIAS_MINMAXCLIP_INPLACE_ADD` 等 |
| int8 | `{8,16,8}` 再量化(140)/反量化(138)/无后处理(1)、`{8,8,8}`（`spe_mmt4d_quantize.cc`） |

> 第 1 阶段 x86 模拟器报告 vlen=1024，`DecideInnerTile` 生成 `{16,32,8}`，与上表一致。
> 历史上，标量只实例化了 `{16,32,8}`，缺少 vlen256 的 `{8,16,8}`，导致首版端到端（e2e）测试报错
> `undefined symbol: spe_mmt4d<...,spe_kernel_block_m8n16k8,...>`。修复方法是让分块决策与
> 标量实例（`{16,32,8}`）一致，并补充 `ADD_BIAS` 实例。

## 代码生成的强制规则与实测问题

1. **`spe_pack` 无条件读 `pad_raw[0]`** → 传 `nullptr` 会 SIGSEGV。lowering 用
   `MakeSpePadZero()` 占位，渲染为 `&kSpinePackPadZero`。
2. **`spe_mmt4d` 的末参必须是结构体指针**。直接传偏置指针时，内核会按结构体解引用 `bias_stride_0`，导致非法访问。
   后处理由 lowering 以不可变链（`MakeSpeEpilogue` 和 `MakeSpeEpilogueUpdate`）装配，代码生成按链结构渲染 `spe_epilogue_params_t<float>` 声明及逐字段赋值。
3. **输入缓冲区声明为非 const**。标量内核的 memref 指针为 `void*`，kernel-ext 为 `const T*`。
   非 const 来源能同时转换为这两种类型，const 来源则不能。
4. **输入参数绑定使用 `arg.name().substr(1)`**，并检查槽位越界（EmitC 侧的 `%` 前缀约定）。
5. **生成源必须 `using namespace mlir::speir::spekernel`**，否则 `spe_mmt4d` 等非限定名找不到。
6. **临时缓冲区按源算子地址后缀命名**（`TempName`），避免同一区域内两个卷积的 `temp_im2col`/`dw_weight_tmp` 重名。
7. **组内暂存区用块内偏移 0 寻址**，持久张量和全局张量使用全局分块原点偏移。

## 偏移语义

- 组内中间缓冲区由组自行管理。`kGroupLocalScratch` 按分块长度精确分配，内核使用块内偏移 0。
- 持久张量和全局张量使用全局分块原点偏移（`global_offset * elem_bytes`，全局偏移用 `full_shape` 的行主序步幅计算）。
- `TileLoweringContext` 携带 `full_shape`（未分块的完整输出形状）和 `tile_local_tensors`（`view.storage==kGroupLocalScratch` 的集合）。
  卷积的 M 索引运算使用 `full_shape`，写暂存区输出使用块内 `oh_local = oh - origin[h]`。
  逐元素运算按集合判断各张量的偏移为 0 还是全局偏移。

## 遗留缺口（截至 2026-08-21，e2e N=1 未暴露）

- `spe_im2col_2d` 在 `N>1` 时，输入基址未按批次 `n` 偏移。

## 驻留契约与准备候选（group_prepare 段，已实现）

### 三层驻留（`Residency`，`tile_tensor_view.h`）

工作线程的 TCM 按生命周期分为三层，由不同层次的决策分别管理。

| 层 | 生命期 | 写者 | 寻址 |
|---|---|---|---|
| `kDdr` | 组边界张量（全局 DDR） | 按数据依赖完成的生产者 | 原点为 0，逻辑点减原点后乘实际步幅 |
| `kTcmPrepared` | 每线程常量（A 级集合） | **group_prepare 段**（分块循环前，每线程一次） | 原点为 0，独立的预备布局 |
| `kTcmScratch` | 每块数据（宏步暂存区和组内中间值） | 分块计算体内的内核调用 | 生产者原点为物化起点，内核暂存区保持自身局部布局 |

`Residency` 只描述存储位置与生命周期。
所有驻留形式均通过 `TileStorageView.origin` 和 `strides_elements` 映射逻辑坐标，不能由驻留标签推导可读域或输出迭代域。
循环调度的作用域止于分块计算体，准备段由 BucketLower 分层放置（详见 `loop_schedule.md` 第 7.1 节）。

### 工作线程的预计算

初始化器暂存和预计算均位于 `tile_inner` 之前，两者语义不同。
`worker_prepare` 是 lowering 为当前调用内的计算显式指定的位置，要求所有操作数在工作线程入口处可用。
浮点 SE 用它计算注意力。整数 SE 在 FP16 内部计算之后还会准备门控量化，保留 INT8 特征和输出边界。
这些持久张量属于内部暂存，与预先准备的初始化器操作数绑定相互独立。`worker_batches` 描述该线程覆盖的连续前导轴区间。
驱动程序通过保护条件使空闲线程跳过准备。

`SpmdTempBufferInterface::GetWorkerPreparation` 分别描述驻留缓冲区和工作空间。
驻留缓冲区在所有内层迭代中保持存活，工作空间仅用于准备，可与后续计算共享。两者均不属于初始化器暂存候选，校准常量容量时不能扣除它们的字节数。
准备内核调用在 read_args 和 write_args 的指针偏移表达式中均保留张量引用。

### A 级集合与准备候选由同一接口定义

**准备候选是 `SpmdTempBufferInterface::GetPrepareCandidates` 报告的操作数**，即 `DescribeTileAccess` 的完整读取包围范围覆盖整个逻辑域的常量操作数。
由唯一的 `PropagateInputTiles` 预算适配器投影，属性和缺省槽位不计存储。当前集合为卷积族的打包权重与偏置。
A 级的**预算侧**（`GetBudget` 的 `constant_buffer_size`）和**执行侧**（准备段暂存的内容）由同一接口定义，确保两侧一致。

- **是否准备**由声明器的整份权重容量规则 `weight_full_fits` 决定。
  检查暂存常量集（权重、偏置及完整读取标量，即 `GetPrepareCandidates` 之和）加最小特征驻留量是否 ≤ TCM。
  统一通过 `framework::DerivePreparePlan` 求值，搜索与执行共用判据，无须维护算子名单。
  启用时该算子的全部 A 级操作数（权重与偏置）进入准备段。深度卷积仅比较暂存常量集合本身，因为 DIRECT 原地读取特征，不计最小特征项。
  其预备偏置**不补零**，内核只读当前块的 cin 个偏置，无须像 mmt4d 族一样读满 nb。
  超容量的卷积和矩阵乘法不做预备，**A 级为 0**，group_prepare 段不搬移其任何数据。
  权重块驻留完全由声明器的 B 级占用量（`mmt4d_weight_tcm` / `dc_weight_tcm` / `dw_weight_tmp`）按缓冲区计价。
- **逐步暂存的寻址规则**必须与内核自身寻址一致，以下两项缺一不可。
  1. 源块是**全局逻辑块** `n_start / nb`，其中 `n_start` 为 `MakeOutputAxisBlock` 给出的输出 C 逻辑起点。
     使用物理暂存区 C 或窗口局部 `ocb` 会使切分到非零原点条带的组搬错权重切片。
  2. 跨度为该步内核实际读取的块数 `ceil(n_count / nb)`，不能取整个 `n_tile`。
     尾步的 n 被限制到剩余列数，多复制的块内核永远不读，却会越过打包常量的末端。
     以 resnet50 f16 t1 的 512→1024 1x1 为例，32 块缓冲区按 3×11 块步进复制，尾步多读 32768 字节。
     数值结果看不出差异，但 ASAN 会报错。
     直接卷积的整份权重驻留内核偏移按同一 `n_start/nb` 折算，im2col 的整份权重 RHS 使用同一全局逻辑块。
- **ABI 不变**。预备权重将原本位于分块计算体中的暂存 memcpy 移至准备段，目标按源算子和原始操作数槽位直接绑定到调用。
  预备偏置则将后处理链中 `AddBias.bias` 的值从 DDR 操作数换成 TCM 缓冲区张量。
  代码生成按引用渲染为 `shared_buffer + offset` 局部指针，只切换地址。

## 直接卷积的物理读取保护

IME2 直接卷积内核即使只有一个 W 块的有效输出，也可能加载两个打包后的 W 块。
对已知只有一个 W 步、输出无 W 方向 halo 且有效感受野不超过一个块的窗口，编译器可以使用单块行步长，但必须额外分配一个可读行。
`pack_guard_rows` 属于共用调度声明。特征打包显式写入该行，暂存容量包含该行，计算的逻辑输出高度不变。
无效 M 向量通道可读取后续行，最后一次读取落在保护行内。只截断到逻辑感受野大小不满足物理读取契约。

## 普通窗口 AveragePool 的后处理

`LowerPool2dAvg` 生成 `spe_pool2d_avg_nc` 调用，并设置 `spe.epilogue_type = EPILOGUE_TYPE_NONE`。
ONNX AveragePool 没有隐式激活，必须保留负均值。
`count_include_pad` 仍是第十二个运行时读参数，行表中的有效性决定除数。每个已注册的几何配置都提供 `NONE` 实例。
旧 `MINMAXCLIP` 仅表示按有序比较执行的 ReLU，无运行时边界。它保留 NaN 和负零，无法表示有限上界。有界 Clip 保持显式。
量化 ReLU 在加输出零点之前使用实数零。运行时参数顺序、元素单位步幅和行表所有权不变。


## 迁移到规范的窗口输入

所有 NN lowering 入口只接收 `OpTileInvocation` 和 `TileLoweringContext`。
调用对象提供几何与绑定存储，上下文保留冻结的调度、预算和准备生命周期决策。
特征操作数槽位 0 和访问 0 分别来自 `RequireTensorOperand` 和 `RequireOperandAccess`，输出结果 0 来自 `RequireOutput`。
每个输入请求都从 `MakeOutputAxisBlock` 在该结果绝对逻辑 `iteration_region` 上构造的块推导。
输入基址、N/C 映射、物理步幅和 H/W 语义边界只来自该操作数的 `TileStorageView`、`OperandAccess` 和 `NormalizeWindow2D`。

绑定器证明整个输出迭代区域的全部访问需求均可满足。使用规范化输入参数之前，`VerifyBlockAccess` 检查此证明。
符号分块保护条件只能依据有界的分块构造和已注册的单调映射，静态为假的条件会被拒绝。仅有存储容量无法证明数据可用。
不能将域内缺失的输入数据当作空行或填充值。

各适配器保留现有内核签名和冻结的调度信息。

- Im2col 使用 `o_start={0,0}`、`pad={valid_h_begin,valid_w_begin}`、首个有效输入基址和 `{readable_h,readable_w}`。
  已有的局部步幅和采样点计算随后定位到同一批请求的逻辑采样点。图像步幅仍以元素为单位，标量和 RVV 的边界检查处理全填充。
  后续打包只读取已初始化的 `output_count` 行 im2col 数据，未使用的打包容量由原有填充路径补齐。
- 直接打包使用相同的基址、可读大小、`o_start={start_h,start_w}` 及零运行时填充。打包的宏块尺寸和保护行不变。
  超出实际语义请求的向量通道由现有打包边界路径填充，不会额外请求其他线程的数据。
- 深度卷积、平均及最大池化在原始输入张量、规范化元素偏移和物理元素步幅上使用已有行表构造器，避免嵌套指针运算。
  空行和 W 掩码只表示语义填充，保留平均池化计入或排除填充的规则及最大池化初值规则。
- 1x1 直接输入的 `spe_pack` 路径没有前侧填充坐标，因此逐行和物化形式均只对有效区间打包和计算，输出起点按同样的规范化位移前移。
  若只前移输出指针而保留原数量，会越过前侧 halo 窗口。多行物化区间要求映射后的矩形物理连续。
  空区间也要使用真实底层张量和零偏移，因为公共 `spe_pack` 即使在 M=0 时也会形成字节基址，且其填充缓冲区仍须非空。
  此时计算的 M=0，并使用安全的输出偏移。

规范区域保持元素单位，直到公共 memref 适配器将偏移或步幅转换为字节。绑定视图的字节偏移不能重复相加。
输出地址按该结果迭代区域中的绝对点使用 `TileOutput.storage.ElemOffset` / `ByteOffset` 计算。
NN lowering 已无旧核心区原点或 halo 坐标适配器。物理步幅取自各绑定视图，包括沿用更大外层张量通道间距的输出区段。

即使前面有缺省槽位，参数选择仍依据原始操作数槽位。使用参数或非窗口特征之前，`VerifyOperandAccess` 验证绑定器的证明。
已准备的权重、偏置和缩放因子使用其实际存储视图及 `kTcmPrepared` 驻留状态替换对应调用槽位，NN lowering 不按张量名二次查找。
参数指针和标量加载使用参数自身的逻辑原点和存储偏移。现有局部暂存、补齐容量、后处理契约、内核选择、宏块大小及暂存预算均不变。

其他 NN 算子族也按相同原则分工。

- 全局平均和最大归约从输出块映射 N/C，通过访问描述符取得完整 H/W 归约域。
  仅检查布局的步幅校验与绑定器的可用性证明独立，因此有效 N/C 条带无须包含无关批次或通道。
- 矩阵乘法在左操作数视图独立映射的字节偏移处打包有效逻辑 M 区间，读取完整 K。打包后 RHS 的维度取自其自身逻辑域。
  保留冻结的单 M 块限制和打包数据读取调度。输出 N 选择全局权重和后处理块。
- Softmax 和 LogSoftmax 共用受线程范围限制的 NC/CN 迭代及公共工作空间大小契约。
  每个线程负责完整的归约分布，独立存储映射提供输入输出偏移和字节行距。容量形状不决定归约几何。
- SE 槽位 0 有独立的 GAP 和门控访问。
  GAP 访问 0 在独立校验的线程批次范围内读取完整边界输入，门控访问 `num_operands` 逐点映射语义输出区域。
  线程准备、注意力生命周期、FC 调用和量化顺序不变。
- Resize 保留完整输入上的有理数坐标采样和现有 NHWC 内核 ABI。输入输出指针偏移和 H/W 步幅以元素计，完整尺寸和输出起点仍为逻辑坐标。
  采样前将输出迭代区域与其逻辑域取交集。

直接卷积的紧凑行准入保留冻结的无 W 方向 halo 调度条件。仅在传播的非负 W 方向 halo 为零时，暂存容量 W 才等于记录的名义 W。
DDR 准入不变。此调度约束不参与语义输入窗口推导。所有算子族入口和驱动程序现均使用显式存储与调用绑定。
已删除旧 `TileTensor` API 和坐标适配器。覆盖证明须拒绝未知的分块谓词，优化前标记的序号范围须与实际具有支配关系的 For 匹配。

存储测试覆盖独立的步长和膨胀率采样点参考判据、前侧 halo 的逐点输出边界、全填充空区间以及非零批次和通道原点。
仍需通过内核和生成代码的回归测试验证完整 ABI 与调度集成，仅靠辅助函数测试不能证明绑定器正确。

卷积调度分别接收有效迭代长度和静态名义容量。调度使用的 DDR 输出容量来自冻结的算子分块方案，暂存容量来自物化存储视图。
搜索与准备分析提供相同的显式名义参数。
`Max(0, Min(origin + size, full) - Max(origin, 0))` 等裁剪表达式只决定有效数量。
NN lowering 和卷积声明器均不再使用 `NominalTileExtentOf` 从表达式语法恢复容量。
已有基于常量性的宏步长限制仍使用有效长度，搜索侧的 halo 投影只应用一次。

### DepthToSpace 复用现有 memcpy2d ABI

DepthToSpace 复用 `spekernel::spe_memcpy2d<element_bytes>`，显式传入八个读参数，依次为输入基址、输入字节偏移、输入字节行距、输出基址、输出字节偏移、输出字节行距、行数、列数。
取 `rows=W`、`columns=1`，输入行距为 `input_stride_w*sizeof(T)`，输出行距为 `blocksize*output_stride_w*sizeof(T)`。
行列数按元素计，偏移和行距按字节计。dtype 属性只选择已有的注册模板宽度，不额外传入运行时参数。
EmitC 按现有 ABI 注册项生成调用，不重建布局或维度。

### 常量 MatMul 的宏块调用回放

常量 MatMul 可打包多个 M 微块，并以大于 mb/nb 的有效 M/N 长度调用 MMT4D。
打包后的 A 为 `[Mstep/mb,kc,mb,kb]`。
显式选择的 RHS 暂存调度使用 `[Nstep/nb,kc,nb,kb]`，从全局打包 N 块偏移开始复制，只覆盖有效 N 向上取整后的块数。
复制指针运算按元素计，memref 偏移、步幅和复制大小仍按字节计。暂存后的计算使用零 RHS 偏移。
后处理保留原全局 `m_start`/`n_start`，输出保留实际行距。
现有标量和 IME2 内核已能遍历这些微块，无须增加内核签名或在 CodeGen 侧推断几何。

## 独立的规范化原语和运行时矩阵偏置

`pd_op.erf` 和 `pd_op.sqrt` 使用已有的带类型 `spe_unary_2d` 产物。
`pd_op.pow` 以有序操作数和常规广播步幅使用 `spe_binary_2d(POW)`。
它们的临时缓冲区声明均显式为零，这些内核不分配编译器管理的暂存区。

`pd_op.mean` 和 `pd_op.sum` 的每个线程均拥有完整归约域。只有证明对应物理步幅满足要求后才折叠连续归约轴。
两者均使用[扩展归约 ABI](#spe_reduce_avg_nc-kernel-ext)。
连续尾部区间采用 `spe_reduce_cn<T, T, op>`（`ReduceMean`/`ReduceSum`），每次调用输出一个结果。
其他区间采用 `spe_reduce_nc<T, T, op>`，尽可能使用映射后连续的输出向量，跨步视图则每次调用输出一个结果。
选择器根据目标能力选择标量或 RVV 产物。区段的归约轴无法折叠时，Bufferization 须物化一个兼容视图。

FP16 和 FP32 的 Sum/Mean 扩展实现保留 NaN 和有符号无穷，不隐式裁剪。RVV 以 FP32 累加，只转换一次到 FP16。
极端的有限 FP32 值求和时，标量 double 累加器即使仍为有限值，RVV 也可能溢出。第三方内核保留按 dtype 边界裁剪的行为。

运行时 `matmul_mmt4d` 保留浮点 AddBias 容器。可选偏置为逻辑 `[N]` 向量，特化前规范化为 FP32。
即使当前输出块从非零列开始，访问契约仍提供完整偏置存储。
尾块暂存复制整个逻辑向量，通过 `n_start` 和 `nb * sizeof(float)` 字节步幅选择全局偏置块。
打包后的 RHS 则是分块局部的，其静态 `rhs_nc` 由计算预算所用的同一名义容量声明提供。有效尾块控制打包读取，块内 `ni` 选择打包块。
不得将完整逻辑 N 用作打包 RHS 的容量。

### 数值稳定的 LogSigmoid 原语

执行提供程序在规范化外部不可观察的 `Log(Sigmoid(x))` 链时可生成 `pd_op.neg` 和 `pd_op.softplus`。
两者均映射到已有的 `spe_unary_2d` ABI 和 `spe_unary_op` 枚举值。
Neg 选择标量或 RVV 的 FP32/FP16 产物，Softplus 选择标量 FP32/FP16 产物。
Softplus 使用数值稳定的 `max(x,0) + log1p(exp(-abs(x)))` 公式，仅接受 ONNX 默认语义。
不新增配置数据、暂存空间或 ABI。

<a id="native-gather-stripe-abi"></a>

## 原生 Gather 条带 ABI

`mlir::speir::spekernel_ext::{scalar,rvv}::spe_gather<element_bytes, Index>` 恰好接收九个参数，即 `data, indices, output, axis_extent, axis_stride, data_step,
index_step, output_step, count`。
元素宽度为 1/2/4/8，Index 为 int32_t 或 int64_t。`SelectSpeGatherNs` 校验这八种已实例化的组合。
仅当请求的架构支持 RVV 且目标包声明具备 RVV 能力时，才选择 RVV 产物，否则选择可移植的标量产物。
交叉 EPC 按目标能力选择，不依赖宿主库的 ISA。两个命名空间共用同一条带 ABI。
复制语义见[内核实现](../okf-helper/references/gather.md)。
仅当裁剪后的线程区域和绑定步幅证明源与目标均连续，且索引坐标不变时，lowering 才合并保留的后缀。
单位步幅且索引不变的调用只校验一次，整段复制全部 `count` 个元素。
RVV 在分段循环内调用 `spe_memcpy`，有符号步幅、非连续或索引变化的调用仍逐元素分段。

对于通道 t，从 `data[t*data_step + normalize(indices[t*index_step])*axis_stride]` 复制一个元素到 `output[t*output_step]`。
每个步幅均按其指针类型的元素计，已应用视图偏移。负索引只在通过 `[-axis_extent,axis_extent)` 范围检查后才规范化。
几何或索引无效时直接报错。计数为零时不解引用任何指针。调用方须证明可达范围不越过分配、偏移中间计算不溢出且写入互不重叠，包括有符号步幅的情形。

lowering 提供线程实际有效区域和全部九个 read_args。
write_args 标识输出张量和偏移，属性显式指定命名空间、元素宽度和索引 dtype。内核 ABI 和序言注册控制符号选择与声明。
EmitC 不推断轴、形状、步幅或线程划分。内核不分配内存，也不在内部切分线程任务。
