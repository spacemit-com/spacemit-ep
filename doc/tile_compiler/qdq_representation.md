# 从导入到 Stage-2 的 QDQ 表示

本接口涵盖 GroupCluster 前的导入、前端融合、特化和常量准备。
生成可执行代码的 lowering 以此约定为基础，调度、kernel 和运行时绑定详见 [QDQ lowering](qdq_lowering.md)。

## 普通算子与显式操作数

ONNX QuantizeLinear-23 的整数 `precision` 在导入时解析，与 PIR 中表示计算模式的字符串属性分开处理。
独立的字符串属性 `quantize_dtype="float16"|"float32"` 记录解析出的除法精度。
ONNX 精度缺省或为零时使用缩放因子的数据类型，显式指定且受支持的精度优先。源实数计算的 `compute_dtype` 与量化除法的数据类型可以不同。
ONNX19/21 的 F16 数据和缩放因子也会解析为 `float16`，这两个版本的算子定义要求数据与缩放因子同类型。
未指定算子版本的手工 IR 和使用 F32 缩放因子的旧图仍以 FP32 做倒数乘法。不支持 BF16/FP64 除法。
ONNX 的 `output_dtype` 必须与结果声明一致。DQ23 的输出类型缺省或为零时还必须与缩放因子类型一致。
结果类型保留为 PIR DQ 的 `dtype`，独立于缩放因子的存储类型。整数 Q 读取 `saturate`，但不改变整数裁剪行为。

Default 用 `SPACEMIT_EP_DENSE_ACCURACY_LEVEL` 控制输出 Q 的绑定策略。

- 级别 `0` 保留显式除法语义。逐点桥接和扩展归一化能携带该属性，其他不支持显式除法的算子保留独立 Q。
- 级别 `1`（默认）允许 Conv、MatMul、逐点算子等在 FP32 结果后绑定按张量量化的 INT8 输出，使用已有的再量化实现。必须满足原有的编码、形状、权重、偏置和消费者限制，输出 scale 为 FP32 常量且倒数有限。整数累加、合并缩放和舍入顺序可能改变结果，尤其在半整数附近。
- 此策略仅适用于可完成绑定的输出 Q。独立 Q、被拒绝的候选以及 FP16 实数结果继续遵循原精度。它不会授权删除复合算子内部的显式 Q，也不会放宽 QDQ 传播或恒等消除的判断。

TileCompiler 的能力检查和 lowering 会拒绝显式除法，不会为此生成原有的倒数乘法 kernel。

量化算子沿用普通算子的名称。字符串属性 `precision` 默认为 `float`，也可取 `int8`。
它只描述计算模式，实际类型仍以张量元素类型为准，包括 f16 浮点运算和 s32 常量准备。对缩放因子和零点的依赖用 SSA 操作数表示。

| 算子 | 固定操作数顺序 |
| --- | --- |
| Conv / MatMul | F, W, Bias, F_scale, F_zp, W_scale, W_zp, Out_scale, Out_zp |
| Add / Subtract / Multiply / Divide | lhs, rhs, lhs_scale, lhs_zp, rhs_scale, rhs_zp, Out_scale, Out_zp |
| Pool（窗口或全局，平均或最大） | x, x_scale, x_zp, Out_scale, Out_zp |
| LayerNorm (S8 → FP16 → S8) | x, gamma, beta, x_scale, x_zp, Out_scale, Out_zp |
| Sigmoid / Swish / HardSwish / GELU / Clip | x, x_scale, x_zp, Out_scale, Out_zp |
| SE（INT8 边界，内部提升为 FP16） | F, W0, B0, W1, B1, F_scale, F_zp, Sigmoid_scale, Sigmoid_zp, Out_scale, Out_zp |

浮点算子的量化操作数留空。无偏置的 MatMul 保留空的 Bias 槽位。
完整的 QDQ 融合将输入接到 DQ 的整数操作数上，再用普通算子的 i8 结果替换输出 Q 的结果。上游 Q 仍是编码边界，下游 DQ 仍是解码边界。
图输出绑定随各使用位置一并重定向。若浮点结果可被独立观察，则不执行改写。输出 Q/DQ 参数不匹配时不吸收该边界。
Sigmoid 保留原输出编码。下游 Concat 使用不同编码时，保留中间舍入和再量化。

共享的整数 MatMul 绑定器要求右操作数的整数值是 `TensorDataContext` 中的初始化器。
在权重验证之前就排除运行时右操作数的候选项，为 TileCompiler 保留 DQ → 浮点 MatMul → Q。
Default 在公共前端的末尾、第二次形状推导之后及目标特化之前启用 `QdqBinding::RuntimeMatmul`。
它接受两个操作数均为有符号 INT8、实数域 Q/DQ 为 F32 的情况，要求逐张量 F32 缩放因子和 INT8 零点为不可变标量或 `[1]` 张量，允许右操作数零点非零。
输出仍为 INT8。FP16 实数域 Q/DQ 保留显式中间舍入。此约定不涵盖按通道非对称量化的右操作数、运行时编码和实数输出的整数 MatMul。
普通 FP32 收尾元数据暂存于外部前向工作区，不使用持久化的运行时权重缓存。权重来自初始化器的 MatMul 沿用现有的 INT8 路径。

激活和权重采用有符号 i8 存储。特征和输出参数按张量提供，权重参数可按张量或按输出通道提供。
Q/DQ 边界携带 `quantize_type="pertensor"|"perchannel"|"perblock"`。
缺少 `axis` 表示逐张量编码，不会隐式插入轴 1。逐张量参数必须是标量或 `[1]` 张量，导入时移除无关的轴。
逐通道编码需要显式整数轴和与之匹配的参数向量，负轴在导入时规范化。
若标量参数附带一个未使用的轴，除非显式 `quantize_type` 选择逐通道编码，否则一律规范化为逐张量编码。编译器可以识别逐块编码，但仍不支持执行。
融合算子记录 `quantize_type_<data-slot>` 和 `quantize_type_out`，仅逐通道操作数带有 `quant_axis_<data-slot>`。
权重零点必须全为零，缩放因子必须为有限的 f32 正值。权重轴以未打包的逻辑权重为准。
Conv/DW 使用轴 0，MatMul 的 [K,N] 使用轴 1，转置后的 [N,K] 使用轴 0。

Swish 结构融合可按文档规定的策略跨越内部 QDQ。Attention 核心融合按浮点近似策略有意省略私有的分数及概率 QDQ 对。
单个静态输入 Multiply 及其匹配的私有缩放后 QDQ 也可移入 q/k/v_scale，保留缩放前的解码和最终输出量化。这不会新增整数 Attention 模式。
标量编码和形状准入规则见 [Attention 融合](operator_call.md#attention-contract)。
SE 可将已识别的内部计算提升为 FP16，同时保留 INT8 边界。
转置输出形式的 Attention 还会省略单个分数 Multiply 前后以及经证明的概率转置前后通过验证的私有 QDQ 对，分数缩放仍在 QK 之后。
共享的输入 Split 值及其位置分支仍显式保留。外部 QDQ 绑定也保持显式。若中间值被共享或用作图输出，则不能移除匹配的内部边界。
经证明的通道优先 Attention 闭包可将外部标量 Q/DQ 移过输入、注意力头及形状还原的布局转换，不丢弃任何编码阶段。
共享的整数 V 可以分别为 Attention 和位置分支提供独立解码，两者都保留原始参数和数据类型。移动值的所有使用位置都必须属于已证明的闭包。
原始中间值若为图输出，则阻止打包改写。重新生成边界时，必要处保持原算子位置，以满足标量 SSA 支配关系。
得到的打包 DQ/Attention/Q 区域仍受现有 Attention 最终精度策略约束。
`IsPerTensorBoundary` 及调用它的改写逻辑首先要求数据和零点为 I8、缩放因子为 F32。
对于其他合法的 Q/DQ 类型，包括 FP32 到 UINT8 的 Q，该判定直接返回不匹配，避免模式匹配时触发 INT8 编码验证错误。
符合条件的 I8 编码仍须接受数值和形状验证。

独立的单路径 MatMul 偏置近似策略会移除加偏置前的私有 QDQ，同时保留最终 Add 编码和常规 INT8 绑定。
Attention 精度调整后的独立变换可将 MatMul/DQ 或 MatMul/Split/Add/DQ 融合为实数输出的 INT8 矩阵，移除私有输出量化边界，详见[前端规范化](frontend_canonicalization.md#matmul-dequantization-epilogue-fusion)。
不能据此认定任意 Q 后接 DQ 都是恒等变换。

GELU 使用已有的五槽位一元 ABI，数据为有符号 i8，缩放因子为 f32 标量，零点为有符号 i8。
绑定器接受普通 FP32 GELU，其 `approximate` 可以缺省（默认 erf）、为 `"none"` 或为 `"tanh"`。
布尔或未知取值、多余的非空参数及不支持的算术属性均会阻止融合。输入和输出映射及近似属性保持不变。浮点 GELU 规范化时将四个可选量化操作数补为空值。
一元 infermeta 从第 0 号操作数传播数据形状和类型，已绑定算子也可传播 INT8。不引入新的 kernel 或执行 ABI。

<a id="clip-quantization"></a>

## Clip 量化

边界为常量的 F32 `DQ -> Clip -> Q` 使用上述五槽位一元编码。绑定前先解析可选的边界张量，将结果存入实数标量属性 `min` 和 `max`。
省略的边界使用无穷值。若上下界颠倒，则规范化为恒取上界值。动态边界、NaN、不支持的编码和不安全的转换范围保留显式 Q/DQ。共享的输入 DQ 仍可观察。
有符号 INT8 零点可以非零，是否准入取决于算子的缩放因子及转换安全约定。
公共检查逻辑针对可达的 I8 端点，验证经过 F32 解码、裁剪和倒数缩放后能否安全地转换为 I32 并加上零点。
标量和 RVV Clip 都先按最接近值舍入，正中间取偶数，再加零点。

Stage2 激活融合可将编码相同的 Conv/Clip 折叠为 Conv 的编码最小值和最大值。
它从尚未执行的准备 DAG（包括 HP 路径）还原编码，按顺序组合现有的裁剪操作。若编码发生变化，则保留独立的量化 Clip。
Default 和 TileCompiler 共享此激活融合能力。

<a id="layernorm-quantization"></a>

## LayerNorm 量化

绑定器接受私有的 FP32 DQ → LayerNorm → Q，要求对完整后缀归一化，秩为正，维度静态，且仅有一个与输入同形的结果。
gamma 和 beta 都必须为匹配完整后缀的 FP32 张量，前面可带单例维度。二者保留原始 SSA 值，包括运行时输入。
它们既不是量化特征，也不是待折叠的稠密算子偏置。七槽位绑定仅使用 x 的输入编码和独立的输出编码，保留标量 f32 缩放因子和 i8 零点，生成 i8 结果。

轴及有限非负的 epsilon 属性原样保留。若提供 stash_type，则 FP32 内部计算要求其为整数 0 或 1。
其他取值、不支持的属性或额外的统计结果均阻止融合。若实数 LayerNorm 结果被共享或导出，则不能绑定。输入 DQ 可以共享，整数 Q 结果可以导出。
LayerNorm 不参与 Concat 生产者输出编码的调整。浮点归一化补齐四个空编码槽位。

Tile 将此形式转换为 `spekernel_ext::spe_layernorm_quantize_nc<int8_t>`，其中 `C=product(shape[axis:])`，每个工作线程负责所有归一化后缀轴。
标量和 RVV kernel 将一行反量化到调用方持有的 FP16 工作区中，用 FP32 计算统计量和仿射变换完成归一化，再量化经 FP16 舍入的结果。
标量实现原地调用已有的 FP16 kernel。RVV 将 DQ 与统计量计算、仿射变换与 Q 分别融合，分两遍执行，保留有序归约和两处 FP16 舍入边界。
外部 FP32 的 gamma 和 beta 每次调用只转换一次为 FP16。
工作区含 `LayernormQuantizeWorkspaceElements(C)` 个 FP16 元素，划分为数据、gamma 和 beta 三段，每段 C 个元素（每个工作线程 6*C 字节）。
各行复用数据段，内存分配和 TCM 预算遵循同一约定。该实现以 INT8 为输入输出边界，内部使用浮点归一化。尚未验证此新增实现的执行正确性和性能。

## 显式指定 DQ 实数精度

DQ 可通过已有的 DataTypeAttribute 属性 `dtype` 指定 FLOAT16 或 FLOAT32，不依赖 f32 缩放因子操作数。
属性缺失或为 UNDEFINED 时，仍按原有规则从缩放因子推导结果类型。显式指定其他数据类型会被拒绝。通用 Build 和 InferMeta 共用此规则。
Q 始终从零点推导存储类型，不受浮点输出类型覆盖设置的影响。符号推导保留形状。
普通 QDQ 融合后的最终 AttentionPrecisionPass 对闭合的 DQ/Attention/Q 区域使用此约定，保留全部外部整数编码。
结果为 FP16 的逐张量 INT8 DQ 直接通过 lowering 选择扩展库的二维 FP16 输出 kernel。
对于其他形式，特化阶段保留 FP32 DQ 加 Cast。
此变换只改变实数域精度，详见 [Attention 策略](operator_call.md#attention-contract)。

## 初始化器数据与偏置折叠

两条执行路径都使用 `SpineGraphImporter::Import`，将图中不可变数据注册为编译期内有效的视图或共享所有权的切片。允许覆盖的默认值仍作为运行时输入。
`ImportForAnalysis` 仅在结构分析时接受不完整的测试数据。
`SpineGraphImportResult::tensor_data` 记录源名称、可选的数据绑定和 SSA 顺序。
`RegisterConstant` 在创建块参数前检查类型与大小。生成常量的源名称为空。存在零字节数据与数据缺失是两种不同状态。量化参数仍是显式 SSA 操作数。
运行时形状值只在推导时的局部绑定范围内有效。

常量偏置反量化通过 `(wide(B) - wide(B_zp)) * B_scale` 计算实数域 f32 字节数据。
新块参数和初始化器绑定共同引用由系统持有的这些字节数据。仅对整数偏置做类型转换会产生错误。特化后，有效源列表包含 Init 仍需使用的所有已折叠输入。
Tile 根据该列表构建指针数组，供主机端 Init 执行期间使用。后端在接收 Q/DQ 节点前先检查有符号存储，并确认缩放因子和零点操作数为类型正确的常量。

<a id="default-inplace-convadd"></a>

## 共享 Conv1x1 / Constant-RHS MatMul + Add 融合

Default 与 TileCompiler 在 Stage2 共享同一改写（`TargetSpecializationOptions::enable_conv_add_fusion = true`），执行时机在特化及激活融合之后、分离初始化和前向计算之前。
该融合支持浮点、INT8 再量化和 INT8 反量化输出，限于两类生产者。

1. 逐点 NHWC `pd_op.conv2d_im2col_mmt4d` 要求 `group == 1`、`kernel_size == strides == dilations == [1,1]`、`paddings == [0,0,0,0]`，融合后为 `pd_op.conv2d_im2col_mmt4d_with_binary`。
2. 常量 RHS 的 `pd_op.matmul_mmt4d_constant` 融合后为 `pd_op.matmul_mmt4d_constant_with_binary`。运行时 RHS 的 `pd_op.matmul_mmt4d` 保留独立 Add。

生产者可位于 Add 的任一侧。生产者结果必须仅供这次 Add 使用且未导出。残差、生产者输出和 Add 输出必须同类型且同形状，不接受广播。静态维度须为正，动态维度须经符号形状分析逐轴证明相等，运行时 ReDispatch 再核对一次。此规则不涉及 Direct、DW/GDW、展开卷积、Conv1D/3D 或 Mul。

### 残差和编码槽位

`binary_type` 为 `add`。前九个槽位沿用稠密算子的布局，槽位 9 为只读残差 `out_rhs`，与 `out` 共享元素类型，物理行步长可以不同。只有 INT8 输出需要在槽位 10 至 13 提供残差 F32 缩放因子、残差 I8 零点、最终 F32 缩放因子及最终 I8 零点。两类融合算子均产生独立 SSA 结果，因而残差仍可来自图输入、导出输出、共享值或视图。

| 路径 | 槽位 6 | 槽位 7 | 槽位 8 | 槽位 10 至 13 |
|---|---|---|---|---|
| INT8 DEQUANT（138） | FP32 scale | INT32 列修正 | 空 | 空 |
| INT8 HP DEQUANT（208） | FP16 scale | 空，修正已折入偏置 | 空 | 空 |
| INT8 REQUANT（140） | FP32 scale | INT32 列修正 | 归一化零点 | 残差和输出编码 |
| INT8 HP REQUANT（224） | FP16 scale | 空 | 空 | 归一化后的残差和输出编码 |
| FP16 / FP32（136、192） | 空 | 空 | 空 | 空 |

### 先裁剪再加残差

- **DEQUANT** 复用已通过安全检查的生产者分块、权重、偏置、裁剪边界和量化参数。融合前检查目标是否提供相同分块、输出类型和 epilogue 的 `spe_mmt4d_add_quantize_v2`，若缺失则保留独立 Add。普通精度在 FP32 域做修正、缩放、偏置和裁剪，再转成输出类型。HP 使用 FP16 参数并在 FP16 域完成偏置与裁剪。两条路径都在输出类型下加残差，因而 208 的 FP32 输出先扩宽到 FP32 再加 FP32 残差。HP 无法精确表示的静态 Clip 端点和运行时 Clip 边界保留在独立算子上。
- **REQUANT** 根据 `col_scale`、`col_sum` 或 `colsum_colscale_hp` 及权重打包算子重建融合参数。普通精度（140）使用 `(1,0)` 归一化，裁剪边界转换为 `(code - out_zp) * out_scale`。HP（224）以最终输出缩放因子 `y_s` 归一化，给 `ColSumColScaleHpOp` 传入 `(y_s, 0)`，裁剪边界为 `(code - out_zp) * out_scale / y_s`，残差缩放为 `r_s / y_s`，`out_scale = 1.0`。两者都在加残差后再量化并饱和到 `[-128,127]`。K1、K3 仅在 HP 数值证明通过且 Conv 满足 `IC <= 256` 时才使用 224。
- **浮点** 调用 `spe_mmt4d_add_v2`，保留生产者已有的裁剪边界。FP16 Conv 在 `IC <= 256` 且有对应产物时尝试 192，其他浮点组合用 136。K3 FP16 HP 使用 `16x32x8`，K1 FP16 使用 `8x16x8, perm_inner=true`。FP32 在 K3、K1 分别使用 `8x32x8`、`8x16x8`，均为 `perm_inner=true`。

## 原生 ConvTranspose

ConvTranspose 在重叠累加完成后才应用偏置和输出编码，因此采用自己的九槽位准备约定 `x, packed_w, normalized_bias, min, max, scale, correction, x_zp, y_zp`。
INT8 下 min 和 max 缺省。缩放因子长度为 OCg，偏置长度为全局 OC，修正项保留分组轴、采样点轴和 N 块轴。
计算使用公开的 INT8 到 INT32 NONE 矩阵运算、整数 col2im 以及一次最终量化。
详见[完整的准入条件和算术约定](qdq_lowering.md#native-int8-convtranspose)。

## 特化的稠密算子

Conv 的 im2col/mmt4d、直接卷积、深度卷积和常量 MatMul 共用以下九个操作数。

```text
f, packed_w, bias, min, max, pad, scale, col_sum, out_zp
```

浮点精度下最后三个操作数留空。普通 INT8 REQUANT 的参数计算如下。

```text
col_sum[nc,nb] = -int32(F_zp) * sum_reduction_axes(int32(packed_W))
scale[n]     = F_scale * W_scale[n] / Out_scale
bias[n]      = Bias_real_f32[n] / Out_scale
pad[c]       = F_zp
min, max     = null
```

对于 MMT4D 算法，显式填充张量至少包含 `ceil(K/KB)*KB` 个元素，因为原生缺失行特征打包可能读取补齐后的整个归约行。窗口采集使用其通道前缀。
深度卷积填充张量包含 `ceil(C/NB)*NB` 个元素，覆盖最后一个通道块。这些张量是共享的预运行结果，各派发实现不再单独分配填充空间。


对于 `out_dtype=FLOAT16/FLOAT32` 的 INT8 Conv1D/2D/3D 或常量 MatMul，前端槽位 7 和 8 均为空，也没有输出编码属性。

Default 动态实数输出 MatMul 保留相同的语义槽位。第 3、4 号槽位分别存放运行时左操作数的标量缩放因子和零点。
特化阶段在前向 `pd_op.col_scale` 和 `pd_op.col_sum` 中使用它们，所得结果填入九操作数 `pd_op.matmul_mmt4d_constant` 的第 6、7 号槽位。
只将右操作数打包和其他不可变的准备操作提前。已有 kernel 的尾处理使用组合缩放因子及列修正项。

共享前端按 `QdqLegalizePass` → `QdqPropagatePass` → `QdqFusionPass` 的顺序处理 QDQ。
传播阶段在绑定计算精度前迭代到不再变化，将 DQ 移过保留编码的视图、最近邻 Resize、MaxPool、Concat 和 Split，并将输出 Q 移至常量边界 Clip 之前。
随后，融合阶段直接绑定相邻边界，包括确实没有输出 Q 的 Conv，不会穿过激活算子查找边界。因此，传播能在绑定前显露 Conv 的输出编码，保留整数输出的深度卷积特化。
传播和绑定都不要求形状完全静态。

合法化和融合各阶段按块内顺序向前扫描，成功后继续处理下一个存活算子，整轮有改写时才从块首复查。每个阶段独立收敛后再进入下一阶段。
共享融合依次处理单路径 MatMul 偏置、普通绑定和再量化。扩展融合先绑定选中的显式输出编码，再尝试实数输出 MatMul 和 Conv。
当实数输出绑定吸收紧随其后的私有 FP16 Cast 时，游标在删除前越过该 Cast。若 Cast 与计算之间还有其他算子，这些算子仍在本轮接受检查。

`RunPassesFrontendCommon` 接收仅包含值的 `FrontendPassOptions`。`qdq.fuse` 开关启用全部显式融合变换。
禁用融合后，独立的合法化和传播仍会执行，新 DQ/Q 边界保持显式。带编码的 SE 在结构变换时绑定输出量化器，因此也遵循此开关。浮点 SE 仍可参与融合。
扩展集合为空时常规绑定保持启用。可选的末尾处理在结构优化和可能执行的第二次推导之后运行。

| 策略 | 附加行为 |
| --- | --- |
| `qdq.transport_max` | 将经证明可移动的逐张量 DQ 移过 Max。输出编码不同时需要共享的再量化清理。 |
| `qdq.dynamic_matmul` | 对带缩放的 MatMulInteger 做合法化，在启用融合时将已有的动态激活绑定到符合条件的打包 MatMul。 |
| `QdqBinding::RealConv` | 扩展实数输出 Conv 和 ConvTranspose 绑定，保留实数偏置与动态激活路径。 |
| `QdqBinding::RealMatmul` | 接受实数输出 MatMul，包括符合条件的未打包权重。创建动态激活量化器还要求启用 `qdq.dynamic_matmul`。 |
| `QdqBinding::RuntimeMatmul` | 为具有已证实整数输出编码的 MatMul 绑定未打包的右操作数。 |
| `QdqBinding::Reduction` | 绑定逐张量 Mean 和 Sum。 |
| `QdqBinding::Normalization` | 所有辅助输出均为私有且未使用时，绑定扩展归一化算子。 |
| `QdqBinding::ExtendedPointwise` | 编码和精度检查通过后，允许使用扩展逐点桥接。 |

`CreateQdqFusionPass()` 负责普通绑定和再量化清理。`CreateExtendedQdqFusionPass` 只尝试选中的扩展项。
对于共同支持的模式，两者共用相同的可见性和数值检查。末尾处理先按配置执行 Max 传播，若启用融合则执行扩展绑定和共享清理，最后运行 DCE。

仅当没有 Q 算子直接使用 Conv 输出时，共享 QDQ 变换才会绑定 `DQ(feature), DQ(weight) -> Conv`。
计算精度仍为 `int8`，实数结果默认为 FP32，也可显式声明为 FP16。已导出或共享的 DQ 仍可观察。
特化后的 MMT4D 结果保留该浮点类型，普通路径使用 `ADD_BIAS_MINMAXCLIP_DEQUANT`（138），参数计算如下。

```text
col_sum[nc,nb] = -int32(F_zp) * sum_reduction_axes(int32(packed_W))
scale[n]      = F_scale * W_scale[n]
bias[n]       = Bias_real_f32[n]
out_zp        = null
```

准备阶段复用 ColScale，将分母设为 1，偏置保留实数单位，并沿用原有的有符号字节打包和填充方式。
只有 DEQUANT 算法允许省略输出零点，整数 REQUANT 不变。实数输出的 INT8 Conv 使用 MMT4D，也可使用从旧版迁移的 Direct 实现。
K1 和 K3 的量化 Direct2D 共用[三种输出的派发条件](op_strategy.md#pd_opconv2d_direct)。K3 的 Direct1D 1xKW（`KW ∈ {3, 5, 7, 11}`、`S=1`、`D ∈ [1, 16]`）也支持 FP32 和静态 INT8 输出。
Direct 支持 FP16 和 FP32 输出，DW 和 Expand 仍使用整数输出产物。所有 Direct 情形均保留 FP32 偏置和缩放因子，使用普通尾处理。
打包前，输出类型参与分块选择。K3 对两种实数输出都支持普通 m16n32k16 与 HP m32n32k16。
K1 保留 m8n16k8，使用 IME1 FP16/FP32 DEQUANT 及对应的标量参考实现。
普通 FP16 输出在 FP32 缩放、加偏置和裁剪后仅缩窄一次，不会换用较宽类型的标量回退实现。
整数累加前无需实际生成浮点 DQ 值，因此不保证对任意缩放因子都与经过 FP16 中间舍入的结果逐位等价。普通 138 的偏置和缩放因子按 FP32 准备。

普通 REQUANT 中 `out_zp` 保持独立。最终尾处理先对归一化后的实数结果舍入，再加输出零点。
将零点并入偏置会改变中点取偶的结果，例如 round_even(0.5)+3 与 round_even(3.5) 不同。
输出量化范围可能已包含 Relu/Clip 的限制，但导出的常量边界仍需显式保留，直至激活融合证明可在相同编码下折叠。
随后，INT8 Conv 在输出量化码域使用共享的最小值和最大值槽位，浮点 Conv 则使用实数域边界。仍不支持未经编码的激活属性。

对普通 REQUANT，`out_zp` 是直接加载到收尾字段中的标量，与浮点尾处理中的标量边界一样，不列入 TCM 准备候选项，也不计入容量。
偏置、缩放因子和 ColSum 仍按通道向量准备。

`pd_op.col_sum(packed_W, F_zp) {weight_format}` 直接计算有符号输入的零点修正项。
其输入为 i8 打包权重和逐张量的 i8 标量特征零点，结果为 s32[nc,nb]。ColSum 与特化计算算子共用同一打包权重。
当 `F_zp` 为运行时动态标量（例如来自 `pd_op.dynamic_quantize_linear`）时，特化阶段生成常量 `pd_op.col_sum(packed_W, +1)`，由 `PrepackHoistPass` 提升到 `pd_op.module_init` 中，只计算一次 `-sum(packed_W)`。
后续在运行时执行 `pd_op.cast(F_zp -> i32)`（由 CSE 在共享生产者之间去重）和 `pd_op.multiply(-sum(packed_W), i32(F_zp))`。

| weight_format | 打包输入 | 归约轴 | 输出 |
| --- | --- | --- | --- |
| nc_kc_nb_kb | [nc,kc,nb,kb] | kc,kb | [nc,nb] |
| nc_kc_kb_nb | [nc,kc,kb,nb] | kc,kb | [nc,nb] |
| nc_kc_kh_kw_nb_kb | [nc,kc,kh,kw,nb,kb] | kc,kh,kw,kb | [nc,nb] |
| nc_kh_kw_nb | [nc,kh,kw,nb] | kh,kw | [nc,nb] |
| nc_kh_kw_m_nb | [nc,kh,kw,m,nb] | kh,kw | [nc,m*nb] |

Conv im2col 和 MatMul 共用第一种布局，perm_inner 为 true 时使用第二种。直接卷积、深度卷积和分组深度卷积（`pd_op.conv2d_gdw`）分别使用第三、第四和第五种。其中 `nc_kh_kw_m_nb` 将 `[m, nb]` 保持为块内解交错顺序 `m*nb + c`，与 `spe_conv2d_gdw_nc` 读取 `cols_sum` 的布局直接对齐。
打包逻辑权重时应用 MatMul 的转置标志，ColSum 只读取最终的物理布局。格式、秩或数据类型无效时拒绝处理，不能仅凭秩推断。

ColSum 在取负和乘法之前先扩宽类型。生成打包准备 DAG 前，特化阶段对原始初始化器以更宽的类型求和，验证结果是否能用 s32 表示。
归约维度尾部补零不影响求和，输出通道尾部补零得到的补偿也为零。不同特征零点可以共用打包权重，但各自使用独立的 ColSum 操作。无需额外的类型转换、减法和乘法修正链。

缩放因子和偏置保留逻辑形状 [N]（支持时也可为标量），修正项则采用分块形状 [nc,nb]。lowering 按逻辑通道索引这些参数并填充打包尾部。
当 N 不是 nb 的整数倍时，不能将 [N] 直接变形为 [nc,nb]。普通二元算子构建器使用广播形状推导，使逐通道缩放因子在提升至初始化阶段前保留 [N] 形状。

沿用已有的权重打包操作。
选择 Conv 算法时查询 `target_capabilities`，Direct 的选择遵循 [op_strategy.md](op_strategy.md#pd_opconv2d_direct) 中完整的旧版约定，包括秩、目标、输入与输出数据类型、几何参数及分组。
K1 INT8 使用 m8n16k8，K3 浮点 Direct2D 使用 m16n32k8，整数 Direct 使用 m16n32k16。
缺少对应输出或收尾产物时保留 MMT4D。特化阶段保留强制禁用设置，并按实际元素字节宽度执行最小 TCM 驻留检查。
不支持的 Direct 候选项使用 im2col/mmt4d。深度卷积保留独立的几何规则。所选分块同时决定权重打包和可执行 kernel 的派发。
预打包 MatMul 要求右操作数为常量，Gemm 的 alpha 和 beta 均为 1，偏置缺省或为逻辑长度 N 的向量。
TileCompiler 在此路径要求 transA=false。Default 还允许转置左操作数，激活融合时保留 `transA`。
Gemm 的 C 为其他形状时保留通用算子。

### 稠密算子的权重范围证明

PIR 常量上下文在归约之前检查原始有符号 INT8 数据大小及逻辑形状。根据初始化器的数据类型和维度就可能证明取值范围。
例如，中心化后的 MatMul 激活值的绝对值最大为 255，所以 `K <= INT32_MAX / 255 / 128` 足以保证点积结果在 s32 范围内。
列和及零点修正各有独立检查。对于动态有符号零点，必须能表示取负后的列和，且零点取值范围两端的修正都必须安全。

对称量化卷积的再量化首先将 `128 * K` 同时作为 L1 范数和权重和绝对值的上界，结合实际编码和偏置进行判断。若无法得出结论，则对原始有符号字节做顺序归约。
融合与特化根据不可变初始化器、逻辑类型和通道轴复用所得的逐通道和及 L1 范数。替换或释放数据时，对应归约结果失效。目标特化完成后缓存失效。
这些检查仍保留执行 ABI 所需的打包列和计算。ConvTranspose 则保留独立的逐采样点证明和基于步长、膨胀率的重叠证明。

<a id="dense-hp-epilogue-contract"></a>

### 稠密算子的 HP 尾处理约定

`DecideInnerTileMMT4D` 将分块和 `InnerTile.hp_epilogue` 作为同一个决策返回。
特化先查询符合条件的目标候选项，只有在 HP 候选项可用时才进行 INT8 数值证明。若证明失败，同一策略会在打包前选择普通分块。
卷积 MMT4D 的各个变体和常量 MatMul 都按最终选定的分块打包并准备参数。
若为 IME2（VLEN=1024）、输入类型是 INT8 或 FP16，且原始输入通道数在 [1, 256] 内，则选择 `HP_ADD_BIAS | MinMaxClip`。
INT8 再量化还要求对常量缩放因子做数值证明，每个 F32 的 `Ws*Is/Os` 都必须落在闭区间 `[2^-8, max_binary16/(127*127*K)]` 内。
`K` 是打包、对齐和展开前原始卷积核每组的 `IC*KH*KW`。
Default 稠密算子初始化也使用内部共享策略 `spacemit::utils::IsInt8HpRequantScaleSafe`。
下界由该策略的精度要求给出，并非 binary16 的最小正规数。给定固定的缩放因子、偏置和零点，FP32 折叠序列相对于列和单调。
只有 `[-128*K, 127*K]` 的两个端点都通过 s32 修正和 FP16 转换检查，才能跳过读取该列量化码。若仍无法判断，则根据精确列和决定是否符合条件。
只要有一个通道不安全或无法证明，就选用普通精度和 MB16。未知编码或运行时编码仍无法通过已有的常量参数验证，不会因此获得运行时支持。
其他卷积使用 `ADD_BIAS | MinMaxClip`。展开卷积以展开前的通道数和逻辑归约几何参数为准。
量化 HP 增加 `HP_REQUANT`（224），普通量化 Conv 增加 `REQUANT`（140）。直接卷积和深度卷积保留普通偏置。
四种 Conv lowering 都直接将该属性复制到 `spe.epilogue_type` 中，不再重新选择。

右操作数为常量的 INT8 再量化 MatMul 使用相同的缩放因子证明和 HP 参数准备流程。
逻辑 K、N 根据原始二维右操作数及 `transB` 确定，不受卷积专用 IC 限制。证明时先确认右操作数为初始化器且输出为 INT8，再读取输出编码。
若偏置缺省，在 HP 准备前生成逻辑长度为 N 的 FP32 零向量。有任何缩放因子不安全或无法完成证明时，保留普通再量化。
浮点 MatMul、运行时右操作数和动态量化编码保持普通路径。

实数输出的 INT8 MMT4D 使用独立的逐通道 HP 证明。对静态、对称权重，令 `s = F_scale * W_scale`、`b = Bias_real - F_zp * sum(W) * s`，缺省偏置按零处理。准备时传入中性输出编码 (1, 0)，产生半精度 `s16` 和 `b16`。原始缩放因子须至少为最小正规半精度值 2⁻¹⁴。检查 `128 * sum(abs(W))` 在 INT32 内，缩放后的最大点积、折入的偏置及其绝对值和均适合 FP16。非零折入偏置不能下溢成零，且输入为零点时，半精度结果必须等于原偏置的半精度值。任何一列无法证明则整层回退 138。禁用半精度尾处理时也回退。

208 的计算顺序为整数点积、乘 s16、缩窄到 FP16、加 b16、FP16 裁剪、转换到输出类型。FP32 输出保留半精度舍入，无法保证与 138 逐元素相同。若融合残差，则在最后按输出精度相加。K1 与 K3 的分块同各自的 HP 再量化路径。

对于再量化，INT8 MMT4D 产物选择器接受 K3/IME2 的 `m16n32k16`/140 与 `m32n32k16`/224，以及 K1/IME1 的 `m8n16k8`/140 与 `m8n16k8`/224。
DEQUANT 支持 K3 的 `m16n32k16`/138、`m32n32k16`/208 及 K1 的 `m8n16k8`/138、208。
`DecideInnerTileMMT4D` 与 `DecideMmt4dAddTile` 选择相匹配的 M 块：K3 INT8 HP 使用 m32、普通使用 m16，K1 INT8 HP 与普通均使用 `m8n16k8`，K3 FP16 HP 保留 `m16n32k8`/192。
IME2 产物保留已有再量化实例，也保留适用于 3x4、6x8 和 7x8 卷积核、步长 2、膨胀率 1 的展开融合打包实现，支持 m16/m32 与 k16。
HP 分块及掩码遵循已有 kernel 实例，不引入 `m32n32k8` 或 HP 搭配普通 `REQUANT`（196）的组合。
代码生成原样转发已记录的分块和尾处理类型。
`kernel_abi.cc::EpilogueToken` 将 192 映射到 `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP`，将 224 映射到 `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`。
208 映射到 `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_DEQUANT`。生成源码包含这些标记的 kernel 头文件。只有产物选择和模板标记生成均支持所需的尾处理类型，模型才能编译成功。

INT8 HP 使用 `pd_op.colsum_colscale_hp`，经 lowering 调用扩展 kernel `spe_colsum_colscale_hp<int8_t, _spe_fp16_>`。
它由打包权重计算以下逐输出通道的逻辑向量。

```text
correction = float32(-input_zp * sum(packed_weight_channel))
scale_f32  = (input_scale * weight_scale) / output_scale
bias_f32   = bias_real / output_scale  // 无偏置时为零
bias_hp    = half((correction * scale_f32 + bias_f32) + float32(output_zp))
scale_hp   = half(scale_f32)
```

对于逐点 INT8 Conv1x1 / 常量右操作数 MatMul 与残差 Add 融合的 HP 路径（`spine_conv_add_fusion_pass`）：
为确保硬件 `smt.vmadot.hp` 实际使用的 `scale_hp` 与准入检查 `IsInt8HpRequantScaleSafe(x_s*w_s/y_s, K)` 完全一致并避免实数域 `x_s*w_s` 在 binary16 下溢或 `1/y_s` 溢出，融合 pass 将 HP 尾处理参数统一除以最终输出缩放 `y_s` 归一化到目标量化域：`ColSumColScaleHpOp` 传入 `output_scale = y_s` 与 `output_zero = 0`（输出零点 `y_zp` 由内核在残差相加后加上），限幅边界归一化为 `(lo/hi - oz) * os / y_s`，残差缩放归一化为 `r_s / y_s`，`out_scale` 设为 `1.0`。同时在准入阶段证明 `scale_hp`、`bias_hp`、`r_s / y_s`（不低于 binary16 最小正规数 `2^-14`，且最坏残差乘积 `max(|-128 - r_zp|, |127 - r_zp|) * half(r_s / y_s)` 在 binary16 下有限）及归一化限幅边界在 binary16 下均有限且有序；任一条件不满足则回退普通 INT8 融合尾处理（140）。

HP 的独立修正项和输出零点操作数留空。算子定义要求偏置和缩放因子均为半精度，lowering 不会再次应用补偿。
kernel 一次调用生成两个向量，逻辑输出不含各组局部 N 尾部的填充。常量准备提升到模块初始化阶段，输出分配与导出覆盖每个结果。
使用运行时偏置时，同一算子在每次调用中执行一次，准备整个向量。不注册额外的主机端初始化器，已有 `impl_tile_compiler` 初始化器绑定的生命周期保持不变。

FP16 HP 使用半精度偏置和 `spe_epilogue_params_t<_spe_fp16_>`。
INT8 HP 在已有的 `spe_epilogue_params_t<float>` 容器中存放半精度偏置及缩放因子数据。代码生成在按类型完成地址运算后仅转换指针字段。
偏置和缩放因子的步幅、尾部暂存以及调度预算都按它们实际占用的双字节存储宽度计算。分组卷积按组切分逻辑偏置和缩放因子，分别填充各组尾部。

HP 遵循现有 kernel 的半精度算术，在舍入之前折入输出零点，与普通 F32 REQUANT 不保证逐位相同。符合条件的常量 MatMul 也使用这种算术。
直接卷积和深度卷积保留已有的参数准备和算术方式。

<a id="quantized-se-eligibility-and-fp16-interior"></a>

## 量化 SE 准入条件与 FP16 内部计算

共享前端的 SE 融合会有意将匹配的内部计算提升到 FP16。GAP/FC/激活/FC/激活内部相互匹配的激活 Q/DQ 对会被绕过。
这项精度策略专用于复合算子，不代表任意 QDQ 都是恒等变换。Default 和 TileCompiler 使用相同的十一操作数约定。
边界编码不完整、未知或不匹配时均保留原始链。若内部结果可被外部观察或有其他使用方，则保留对应的原始生产者。
最终的实数 Multiply 只能有一个输出 Quantize，不能有实数域使用方。

若省略第一个激活函数，只有当两个 FC 之间直接相连且编码匹配的逐张量有符号 INT8 QDQ 的零点为 -128，且缩放因子是已知的有限正数时，才能还原为 ReLU，因为其解码下界恰好为零。
不能从其他编码推断出 ReLU。内部计算提升精度后会略去舍入和上界饱和处理，同时保留零下界。判断不依赖节点名称或模型标识。


SE 有十一个操作数。F 和结果为 i8，特化前 W0 和 W1 是持有自身数据的 fp16 初始化器值。
各源 i8 权重 DQ 都按原始缩放因子、零点和逻辑通道轴求值，再舍入为有限的 fp16 值。注册任何新初始化器前，先验证两次权重折叠及实数域 f32 偏置折叠。
折叠后，融合接口不再包含权重缩放因子和零点。偏置起初仍遵循实数域 f32 约定，特化阶段插入 fp16 类型转换，常量偏置的类型转换提升到初始化阶段。

F_scale/F_zp 同时描述全局池化输入和最终 Multiply 的特征分支。
Sigmoid_scale/Sigmoid_zp 来自 Sigmoid 输出 Q/DQ，描述已编码的门控分支。Out_scale/Out_zp 描述最终结果。
三套编码可以不同，均保留为显式 SSA 操作数。若门控 Q/DQ 缺失或不一致，则不满足 int8 SE 改写条件。

内部计算流程如下。

```text
F:i8 -> 全局平均池化与反量化 -> fp16
     -> MV(W0:fp16) -> fp16 -> Activation0 -> fp16
     -> MV(W1:fp16) -> fp16 -> Activation1 -> fp16
     -> quant(Sigmoid_scale, Sigmoid_zp) -> gate:i8
Multiply(F:i8, gate:i8; 两路输入编码, Out_scale, Out_zp) -> i8
```

最后一个操作是 Multiply（通道门控）。INT8 SE 特化使用已有的 mmt4d 打包算子处理两个已折叠的 fp16 权重，打包操作提升到初始化阶段。
Stage-2 到准备完成为止。可执行 SE 的 lowering 通过显式的 fp16 临时空间和 i8 门控缓冲区实现上述流程。现有浮点 SE 行为保持不变。

## 池化与形状变换中的编码传播

导入时直接选择 `pd_op.pool2d_avg` 或 `pd_op.pool2d_max`。
窗口池化在导入、QDQ 绑定及 Stage2 准备阶段始终保留以下六个操作数槽位。

```text
x, pad, x_scale, x_zp, Out_scale, Out_zp
```

全局平均池化和最大池化直接导入为 `pd_op.poolnd_global_avg` 或 `pd_op.poolnd_global_max`，使用五个固定操作数（不含填充）。
导入后填充槽和编码槽为空。QDQ 绑定四个编码槽，Stage2 添加分块属性及局部池化的填充准备操作。
无需通过通用 Pool 算子或 `pool_type`、`global_pooling` 标志还原 ONNX 池化种类。
AveragePool 的输入和输出编码可以不同，输出编码由其 lowering 实现。MaxPool 保留输入编码。
融合会将 DQ 移到 i8 窗口或全局最大池化之后，并为池化绑定相同的输入和输出参数。通过恒等性检查后移除匹配的输出 Q。若输出编码不同，则需要实际再量化。
除非移动后的 DQ 的 f32 结果被导出，否则转换为一个 `pd_op.requantize_linear`，经 lowering 只调用一次 `spe_requantize_2d`。
特化阶段会拒绝输入和输出编码不同的 int8 最大池化。MaxPool lowering 只生成比较 kernel。
平均池化用输入零点表示填充的实数零，最大池化用最小 i8 值填充。窗口几何参数和 `count_include_pad` 保留为显式属性。
已有的向上取整模式限制和平均池化膨胀率限制仍然有效。浮点池化的量化操作数留空。池化的 `kernel_size` 是静态整数数组属性，无需额外的张量操作数。

Reshape、Flatten、Squeeze、Unsqueeze、Transpose、Slice 和 Gather 保持整数数据不变。
它们保留原有操作数，包括形状和轴张量，且不带 `precision` 属性。输入和输出值的类型表示 i8 存储，量化参数保留在相邻的 Q/DQ 边界上。
改写将输入 DQ 移至整数视图之后，保留实数域使用方和输出。运行时 Reshape 没有静态形状属性时，推导会保留导入时的结果类型，不将缺失的属性当作标量形状。
符号推导读取静态形状、轴属性或已生成的整数数组。若运行时值尚不可用，则保留声明的维度，并为未知长度分配新符号。
Squeeze 和 Unsqueeze 保留其余输入维度的原始符号。该改写支持逐张量激活编码，不会跨形状变换或轴置换推导新的逐通道轴。
逐张量 Transpose 将相同的缩放因子和零点移过轴置换，不新增精度属性。逐通道或逐块 Transpose 保留显式 Q/DQ 边界。
Slice 和 Gather 只选择已有的值，不做算术运算。
仅其第 0 号数据操作数改为 i8，所有整数形状或索引操作数、属性和结果维度均不变，包括 Gather 第 1 号索引操作数。浮点控制参数不匹配。
反复执行局部传播可处理上述算子的任意组合，保留每个无法证明冗余的编码边界。
传播时若秩发生变化，则将移动后的标量 DQ 规范化为不带 axis 或 quant_axis 的显式逐张量编码，清除过时的形状缓存，缩放因子和零点原样保留。
现有 Gather 的标量索引、秩和步幅限制仍然有效。此前端规则没有增加 GatherND、Tile、填充或算术运算能力。

最近邻 Resize 也适用这一规则。每个输出元素均由一个输入元素原样复制而来，因此 i8 数据无需额外的量化参数或 `precision` 属性。
采样几何参数（`out_shape`、`mode`、`coordinate_transformation_mode`、`nearest_mode`、`data_format`）仍保留在算子上，只有操作数和结果的元素类型改变。
通过相同的恒等性检查后可移除匹配的输出 Q，使导出图像保持原生 i8。线性插值会混合相邻的量化码，整数结果需要对 f32 结果单独舍入，无法通过移动单个元素得到。
因此它不适用这一规则，必须同时保留两个边界和 f32 结果。

只有当输出 Q 的缩放因子和零点与传播的编码匹配，且对所有 i8 值进行的 f32 往返检查证明恒等时，才会移除该 Q。
编码不同的情况保留实际再量化，同一变换随后会将其融合为直接作用于整数字节的单个 `pd_op.requantize_linear`。
移动 DQ 后，即使原先不存在中间 Q，下游普通算子也能绑定视图的整数结果。共享输入 DQ 的其他使用方和可独立观察的浮点视图结果仍然有效。

## lowering 阶段与 IR 转储

`TileCompilerLowerWithMetadata` 使用下表所列的阶段边界。
若 `TileCompilerOption::dump_ir_prefix` 不为空，则使用该前缀启用全部三个快照。前缀为空时禁用这些转储。

| 阶段 | 边界 | 转储后缀 |
| --- | --- | --- |
| 2 | 针对目标硬件的行规范化、特化、尾处理融合、CSE、初始化器复制与提升，以及验证 | `_2_pir.txt` |
| 3 | 轴角色分析和 `RunGroupCluster`，包含 `pd_op.parallel_dispatch` 区域 | `_3_pir.txt` |
| 4 | 分组 lowering、区域组合和 `ir::Module::Builder::Build()` | `_4_ir.txt` |

第 4 阶段包含构建完成的整个模块的 CINN IR，包括前向函数及可能存在的初始化函数，此时已不再是 PIR。这些阶段号取代原来的 5/6/7 编号。
为保持现有链接有效，本文档保留原文件名。

## 按目标硬件调整常量 MatMul 的行布局

前端还原浮点常量 MatMul 的自然逻辑秩。
Stage2 开始时、特化之前，CINN 行变换可将共享常量右操作数且批量维度非单例的 FP16/FP32 通用 MatMul 展平。
它与特化共用目标 M 微块选择器，并要求补齐后的块数严格减少，即 `B*ceil(M/mb) > ceil(B*M/mb)`。
若行已对齐、有效批量为 1，或处理尾部后块数并未减少，则保留自然秩。外部形状、参数绑定及私有 Relu/标量 Clip 链均保留。量化 MatMul 保持不变。
还原形状的 Reshape 保留原始矩阵结果的逻辑批量、空间和通道轴签名，不声明存储或别名关系。
详见[行规范化约定](loop_schedule.md#shared-constant-matmul-rows)。

## 常量准备与阶段终点

`RunPassesTargetSpecialization(imported, target, options)` 是分组前的共享入口。
`TargetSpecializationOptions` 携带转储前缀、HP 收尾策略、ConvAdd 融合启用设置（`enable_conv_add_fusion`）和 Default 后端标志。
TileCompilerOption 重载仅负责适配这些参数。
共享流程依次执行针对目标硬件的行规范化、特化、尾处理融合、可选的 ConvAdd 融合、DCE、CSE、初始化器复制和准备操作提升，随后检查 SSA 支配关系、初始化区域 yield 的类型和数量，以及外部输出。
转储在这些检查完成后进行。Default 启用 ConvAdd 融合及其专属执行能力，TileCompiler 则均不启用。
完整的 lowering 驱动流程在分组前调用该适配器。

提升变换只识别限定范围内的纯操作，包括打包、复制、类型转换、`pd_op.assign_value`、col_sum 和普通加减乘除。
每个非空操作数都必须属于以初始化器绑定为起点构建的常量闭包。运行时块参数即使没有定义它的算子，也不能仅凭这一点判定为常量。
权重复制共用该闭包，避免在每条准备依赖边上插入复制。

各算子按依赖顺序移入 module_init。区域内部的使用方仍引用该区域中的生产者。只有主图或外部输出需要的结果才通过 yield 返回。
第 i 个结果对应 yield 的第 i 个操作数，与区域体内第 i 个算子无关。这可避免初始化区域自依赖和导出未使用的中间值。
提升表示在初始化时求值，与编译期偏置折叠的时机不同。新准备 DAG 在 PIR 层验证，其 int8 初始化 lowering 不属于本阶段的范围。

执行约定见[可执行 QDQ 的 lowering](qdq_lowering.md)。

## 常量边界 Clip 的 QDQ 传播

`QdqPropagatePass` 将 `x -> Clip -> Q_y` 改写为 `x -> Q_y -> DQ_y -> Clip -> Q_y`，不依赖生产者的类型。
要求上下界为常量标量，输出采用有符号 INT8 逐张量存储，FP32 缩放因子和 INT8 零点可读，实数运算使用 FP32，并证明完整 INT8 值域内都满足 `Q_y(DQ_y(code)) == code`。
Clip 的所有可达值也必须能安全转换。此时，量化的单调性可保证裁剪后输出的量化码不变，包括零点非零及在边界处舍入的情形。

已有的输入 DQ 是编码屏障，保持不变。若边界动态、算子定义不受支持或无法证明往返恒等，则保留显式实数计算。
只有接入 Q 的使用边会获得克隆的 Clip，浮点分支和图输出仍使用原始 Clip。新算子插在该 Q 之前、其编码定义之后，使较晚定义的常量仍符合 SSA 规则。
新输入 DQ 可防止重复插入。

对于私有的 `DQ(feature), DQ(weight) -> Conv -> Clip -> Q`，此变换会让普通 Q 直接使用 Conv 输出。
绑定器分别融合 Conv 和 Clip，随后目标特化阶段的激活变换可将编码后的边界并入 Conv 的尾处理。
无需为 Conv 单独添加跨激活算子查找边界的逻辑，也无需新 kernel ABI。计算边界时使用输出缩放因子和零点，不能仅用零点。

前端的行视图规范化（包括私有 Split/Add 分支）和浮点 Split 列偏置规范化先于特化执行。
适用条件、变换顺序及 FP16 偏置融合的舍入约定见 [frontend_canonicalization.md](frontend_canonicalization.md)。
直接行视图规范化也接受常量 INT8 MatMul，并保留逐张量输入和输出映射。
对于私有的 Split/列 Add/形状还原视图链，行规范化会校验并保留共享 F32 逐点绑定器的 `compute_dtype="float32"`。
若省略该元数据，沿用相同的原有 F32 计算约定。每个 Add 保留其操作数顺序和全部六个相互独立的编码操作数。存在不支持或未知的语义元数据时不执行此改写。
该改写独立于仍仅处理浮点运算的目标行变换及 Default F16 逐点桥接。单独允许的单路径 QDQ 偏置折叠在整数绑定前运行。
之后的 MatMul 反量化变换还会将完整的私有 Split/Add/DQ 分支折叠到实数输出矩阵中，不合并整数输出映射。

输入全为常量的 Concat 属于准备闭包。具体来说，前端 Split 偏置融合生成 Concat → 可选 f32 Cast，无需创建折叠后的新初始化器。
预打包将这部分 DAG 移入 `module_init`。初始化 lowering 按元素偏移量将所有拼接分段写入准备阶段持有的存储，此闭包在前向计算中无需执行拼接。
实数输出的 INT8 MatMul 融合同样在该闭包中生成偏置 DQ → Concat → 可选 FP32 Add，不在融合变换内创建合并后的初始化器。
带运行时输入的 Concat 不会提升。

最近邻插值的数据传递规则适用于按维度区分的 `pd_op.resize1d`、`pd_op.resize2d` 和 `pd_op.resize3d`。
Default 支持全部三种算子，TileCompiler 的准入和 lowering 仍只支持二维。各维度的线性插值都保留显式实数域边界。

<a id="default-pointwise-source-precision"></a>

### Default 逐点算子的源精度

Default 专用的一元及二元 QDQ 绑定会在融合算子上记录 `compute_dtype="float16"` 或 `"float32"`。
已有 IR 省略该元数据时表示 float32。所有解码输入和实数结果必须使用同一源数据类型。有符号 INT8 边界要求使用不可变的逐张量缩放因子和零点。
只有所有边界、属性和可观察性检查都通过后，才将 F16 缩放因子精确提升为拥有独立数据的 F32 初始化器。已有且仍可被观察的 DQ 操作保留原始参数。
融合后的编码操作数保持 F32/I8 ABI。

Default 的 F16 桥接先执行 INT8 到 F16 的 DQ，执行已有的 F16 算子，再执行 F16 到 INT8 的 Q，保留两处浮点存储舍入边界。
它不会选择绕过这些舍入的原生整数 kernel。每个工作线程使用的两块或三块矩形临时空间采用双字节元素，F32 桥接的矩形区域仍使用四字节元素。
输入输出的字节行跨度及广播方式独立于紧凑临时空间的行跨度。kernel 只在构造时选择一次，重新派发只调度几何参数和工作区。
TileCompiler 的逐点准入仍限于已有的 F32 子集，不随 Default 的这项策略扩大。

绑定后仍带有 `quantize_dtype` 的逐点算子使用桥接路径，即使源算子为 F32 也一样。
桥接在构造时选择带三个类型参数的 `spe_quantize_2d<Input,Output,Division>`。
F16 除法在执行整数 RNE 舍入之前，先将两个操作数和商都舍入到半精度。F32 除法直接执行除法，不使用倒数乘法。
源计算的存储类型与除法精度相互独立，绑定器为满足 ABI 将 F16 缩放因子提升到 F32 后，两者都保持不变。
