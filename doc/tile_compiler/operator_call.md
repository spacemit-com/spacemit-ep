# 整体算子调用

TileCompiler 在同一执行区域内支持普通分块内核和独立的整体算子。
后者由 `framework/operator_call.{h,cc}` 中的 `OperatorCallSpec` 注册，目前包括 `pd_op.attention`、`pd_op.swin_attention`、`pd_op.rotary_embedding`、`pd_op.grid_sample`、`pd_op.yolo_decode`、`pd_op.permute_expand_single_axis` 和 `pd_op.patch_embed_mmt4d`。
整体算子不经过 `LowerOpMulti` 或 SPE 内核选择器。
新增复杂算子时须分别注册其 PIR 校验和算子实现，不能仅凭名称绕过存储及调用契约。

算子**通过属性字符串传参**，无须另设入口。lowering 时按键名排序，将算子属性序列化为 `key=value;...`。
支持有限的 float32 值、int64、bool、字符串和 int64 数组，排除编译器管理的 `spine.*` 执行计划属性。
该字符串以 `spine.operator_attributes` 的形式附加到调用上，由 EmitC 原样生成为字符串字面量。
Prepare 通过最后一个参数接收，并在**编译每个区域时解析一次**。
所有参数值共用同一描述符结构和 Forward 签名，只有 Prepare 内部根据取值分支。
例如 `data_format` 的 NCW/NWC 就通过这种方式传入。
`ValidateOperatorCall` 校验字符串是否存在且格式正确，`ValidateWholeOperator` 仍按 PIR 属性进行编译期校验。
手写 PIR 也必须通过这两项校验。

## 逐点调用边界

`src/core/pointwise_ops.h` 记录逐点语义。
轴角色、Tile 逐元素 lowering、Default 注册和量化融合分别读取对应的候选范围。
`Binary2DCall` 按 `KernelAbi` 中的调用族校验逻辑、位运算和普通二元调用的 13 个读参数，以及量化二元调用的 19 个读参数。
写入张量和字节偏移必须与目标地址匹配。编译器中的地址保留为 IR 表达式，Default 的宿主视图独立转换为相同的字节单位。

## GridSample

Default 与 EPC 共用 `src/contrib_ops/grid_sample.cc` 中 `pd_op.grid_sample` 的采样实现。
EPC 通过 `GridSamplePrepare` 和 `GridSampleForward` 传入两个输入和一个输出。
Default 根据图像和网格的数据类型选择一次采样函数。每次绑定时，将选定的函数和插值标志复制到带有当前字节行距的新上下文中。
两个后端都用当前绑定的缓冲区调用同一工作线程函数。
X 和 Y 遵循 `data_format`（NCHW 或 NHWC），网格形状为 `[N,Hout,Wout,2]`，x 在 y 之前。
X 和网格各自可为 FP16 或 FP32，Y 保留 X 的 dtype 和通道数。

各工作线程负责跨批次、互不重叠的输出像素区间。每个像素只读一次网格，对所有通道使用同一组坐标。双线性插值使用 FP32 累加和零填充。
最近邻插值遇到正好居中的位置时舍入到偶数。每个张量使用自身的元素步幅，包括带行距且元素互不重叠的输出。
四个采样点可放在工作线程的栈上，因此 Default 向执行器申请的共享工作空间为零字节。

<a id="attention-contract"></a>

## Attention 契约

`pd_op.attention(Q, K, V, q_num_heads, q_scale=1.0, k_scale=1.0, v_scale=1.0, qk_scale=1.0, kv_num_heads)` 是由 `src/contrib_ops/attention.cc` 实现的三输入、单输出整体算子。
执行时 Q、K、V 和输出的各维均需解析为正值，秩、dtype（`float32` 或 `float16`）、批次大小、序列长度和注意力头数均相同。
Default 可在绑定时解析动态形状，TileCompiler 整算子入口仍要求静态形状。
Q 与 K 形状一致，每头宽度均为 `Dq`，V 的每头宽度 `Dv` 独立。
三阶布局中 Q/K 为 `[B,S,H*Dq]`，V 和输出为 `[B,S,H*Dv]`。
四阶布局中依次为 `[B,H,S,Dq]` 和 `[B,H,S,Dv]`。`H=q_num_heads` 为必填正整数。
可选属性 `kv_num_heads` 省略时默认为 `q_num_heads`，显式给出时必须是与 `q_num_heads` 相等的正整数。
不支持 Q 与 KV 头数不同的情况（GQA/MQA）。原有五个位置属性的槽位顺序不变，在末尾追加 `kv_num_heads`。
两个打包后的特征宽度都必须能被 H 整除。输出形状与 V 相同，并保留输入布局。
此契约不涵盖序列长度不同、分组查询头、因果注意力、随机失活和内部 QDQ 执行。无掩码 ABI 严格保留三个描述符，带掩码的形式增加第四个描述符。

前端和运行时还接受 `pd_op.attention(Q,K,V,attention_mask,...)`，必须恰有四个非空操作数。
省略可选掩码时只能有三个操作数，显式传入空的第四个槽位无效。使用掩码时 Q/K/V 必须为四阶。
掩码的浮点 dtype 须与它们一致，秩不超过四，各维为静态正值，也可为零阶标量。
右对齐广播的结果必须恰好等于分数形状 `[B,H,S,S]`，不能扩大该形状。不支持布尔掩码或隐式类型转换。
输出仍取 V 的形状和 Q 的 dtype。

`pd_op.swin_attention(Q,K,V,attention_mask,shift_mask,...)` 是独立注册的四阶整体算子，要求五个非空操作数。
它与 Attention 共用头数和缩放属性，两个掩码分别按同一分数形状校验。
QK 缩放后，普通 Attention 执行 `scores = T(scores + attention_mask)`。
SwinAttention 先执行 `scores = T(scores + attention_mask)`，再执行 `scores = T(scores + shift_mask)`，最后执行 Softmax 和 PV。
每次相加均按 T 舍入，绝不合并掩码。这些有序相加规则通用于各种模型名称及窗口尺寸。

AttentionPrepare/AttentionForward 接受三个或四个实际输入描述符，SwinAttentionPrepare/SwinAttentionForward 要求五个。
公共包装函数共用 `attention_impl.cc` 的校验和计算逻辑，准备好的 POD 上下文由运行时现有的分配和释放契约管理，无须新增 Destroy 入口。
`OperatorCallSpec` 记录输入数量的上下限。准入、捕获的读取、描述符数组和调用传参的计数必须与实际的 3/4/5 个输入一致。
第 2 阶段在修改程序之前校验整体算子契约。

掩码使用有符号字节步幅和指向逻辑零点的基址，支持负步幅、零步幅广播以及形状和步幅元数据为空的标量描述符。
Prepare 检查广播关系和字节跨度能否表示，并复制掩码元数据。Forward 拒绝任何元数据变化。
打包路径和参考路径（包括无分配的参考路径）都在 QK 缩放后分别执行每次同 dtype 的掩码相加。
打包执行时，若掩码行对齐、键元素连续且内核匹配分数存储类型，则使用已注册的逐元素 ADD 内核。相邻查询行的掩码数据也连续时合并为一次调用。
其他键步幅和未对齐掩码采用按字节安全加载元素的方式。加掩码与 Softmax 按完整查询行分工，共享只读掩码。
打包和参考 Softmax 沿用按容差判断的数值契约，不保证逐位相同。

各缩放因子均为可选的有限 FP32 属性，默认值为 `1.0`，不隐式应用 `1/sqrt(D)`。
旧的 `scale` 和 `scale_stage` 键不再接受。
执行时先将每个标量独立转换为张量 dtype T，包括 FP16 下溢和上溢，然后按下式相乘。

```text
Q' = T(Q * T(q_scale))
K' = T(K * T(k_scale))
V' = T(V * T(v_scale))
scores = T(float_accumulate(Q' @ K'^T))
scores = T(scores * T(qk_scale))
P = T(softmax(scores))
Y = T(float_accumulate(P @ V'))
```

Softmax 沿完整键序列以 FP32 归约。各缩放阶段不合并，也不跨越舍入边界移动，不同内核的累加顺序可以不同。
打包路径和标量回退路径均遵循这些边界。
在 K3 IME2 FP16（`m16n32k8`）长序列场景下，当单头完整打包超出 TCM 预算而 TCM 常驻分块 FlashAttention 可容纳时，仍保留全部 Q/K/V/分数缩放与有序同 dtype 掩码舍入边界（无掩码时 `T(scores * T(qk_scale))` 融合在 `spe_flash_online_softmax_f16` 寄存器内执行并保持相同 FP16 舍入）；区别在于在线 Softmax 按 `B_c` 列块将未归一化概率 `P_tilde_b = FP16(exp(scores_b - m_b))` 窄化为 FP16 送入 FP32 折叠累加器，并在块末以 `Y = FP16(O / l)` 一次性归一化，从而以按块未归一化 FP16 概率边界替代整行归一化 `P = FP16(softmax(scores))` 边界，数值保持在既有 FP16 容差契约内。
浮点属性使用经典区域设置和 `max_digits10` 精度序列化，确保运行时能收到精确的 FP32 值，包括次正规数。

转置核心匹配器还识别以 `[B,spatial...,H*(2*Dq+Dv)]` 为根、通道优先布局的完整闭包。
它验证通道前置的转置、`[B,H,2*Dq+Dv,S]` 形状变换、逐头 Q/K/V Split，以及 V/PV 恢复通道后置布局的每条路径。
保留的标量逐点或 QDQ 阶段可以位于输入转置、分头形状变换与 Split 之间，Q 的分头转置两侧，或各输出、合头形状变换的前后。
改写会重建 `[B,S,H,2*Dq+Dv]` 的末轴 Split 和打包布局的 Attention 输入、输出，消除注意力分支和共享 V 分支的外部转置。

每个 Q/DQ 编码独立校验，并使用原有参数 SSA 值、属性和结果 dtype 依次回放。缩放因子或零点不同的 Q/DQ 不能视为恒等变换。
必须证明 V 的完整使用闭包。共享的整数 Q 结果可分别送入 Attention 和位置分支的不同 DQ，各分支保留自身的解码。
除直接用作 PV 指定操作数的路径外，每个分支的末端都必须能证明完整恢复了通道后置布局。此类末端值可以共享或导出。
若中间布局可被外部观察、使用者未知、边界不受支持或显式角色冲突，则保留显式分头布局的回退路径。普通私有链匹配器及其优先级不变。

在旧 Split 之前创建原始打包视图，以支配较早使用 V 的算子。
在各原始操作之前回放 V/PV 逐点阶段，即使标量生产者位于 Split 之后也能保持非数据操作数的支配关系。
形状变换使用实际输入 dtype，Attention 仍只接收通过校验的浮点张量。
现有最终精度优化阶段可以识别新暴露的封闭 DQ/Attention/Q 区域，并应用文档规定的 FP16 策略。
Split 的非连续区段仍可能需要复制到紧凑存储，此改写不保证零复制，也不改变内部 QDQ 策略。

`AttentionFusionPass` 在 LayerNorm 融合后、QDQ 合法化前运行。Softmax 必须沿分数的最后一维归一化。
匹配器允许省略轴，或将轴设为 Int32/Int64 类型的 `-1` 或 `rank - 1`。
该优化按显式浮点近似策略识别私有的 `QK MatMul -> Q -> DQ -> Softmax -> Q -> DQ -> PV MatMul` 核心，省略内部两处 QDQ 舍入和饱和边界。
这种改写不属于恒等变换，也不保证与量化图数值等价。
两对 QDQ 均要求静态逐张量 FP32 缩放因子和有符号 INT8 零点在各自对内匹配，缩放因子有限且为正，形状和 dtype 保持不变，中间值不能共享或作为图输出。
不支持的编码不融合。除下述允许的输入缩放近似外，外部编码边界保持显式，不引入隐式 FP16 转换。
若能证明分头和合头布局，优先选择打包的 `[B,S,H*D]` 形式，并吸收实际的形状变换和转置。
有序标量逐点边界链可以与这些双射布局交换，并在打包张量上按原顺序回放。PV 输出的 Q/DQ 跟在打包 Attention 之后。
分头形状变换与分头转置之间、合头转置与合头形状变换之间的边界也按相同顺序保留和回放。
原参数值、标量生产者、dtype 和除法操作数顺序均保留，唯一例外是将单个静态 Multiply 吸收进对应的 q_scale/k_scale/v_scale 属性。
此时以原始 dtype 求值标量初始化器或常量标量 DQ（包括 f16 舍入），结果必须有限。
此显式近似只省略 Multiply 之后完整、匹配且私有的 Q/DQ 对，Multiply 之前的解码保留原编码。
多个算术阶段、除法、未知标量及未匹配的 Q/DQ 均按原样回放，不合并。此处理不保证与省略的量化舍入和饱和运算等价。
移动边界时，独立校验外部 Q 和 DQ，允许不同编码但不将其视为恒等变换。
参数必须是逐张量标量编码，算术标量广播和保留的轴属性在打包后的三阶布局下必须仍然有效。布局或边界中间值若被共享或作为图输出，则阻止这种更大范围的融合。
投影和偏置保留在融合范围之外。

无法证明打包布局闭包时，三阶批量计算核心 `[H,S,D]` 回退到显式分头的 `[1,H,S,D]`，K 由 `[H,D,S]` 转置得到，计算结果再恢复原始形状。
适配操作不会将该三阶布局解释为打包的 Attention 布局。
融合算子沿用现有浮点模式和可选算术缩放因子，不携带内部量化属性，也不引入新的执行 ABI。

另有一个优先级最低的匹配器识别转置的 PV 输出 `QK -> score scale -> Softmax -> transpose(P) -> MatMul(Vt, Pt) -> merge`。
它根据实际置换证明 `(Vt @ Pt)^T = P @ V`，接受显式概率转置 `[0,1,3,2]`，也接受折叠为 MatMul 的 `transB=true` 形式。
优先选择的打包形式要求证明 Q/K 来源为 `[B,S,H,Dq]`，V 来源为 `[B,S,H,Dv]`，查询置换为 `[0,2,1,3]`，键和值置换为 `[0,2,3,1]`，输出合头置换为 `[0,3,1,2]`。
该路径生成打包 Attention 并恢复 `[B,S,H,Dv]`，保留外层形状变换和全部共享源消费者。
尤其是位置分支使用的 Split 值会保留，无须私有。输入置换后和输出合头前的私有标量逐点边界按原编码依次回放。

该匹配器对紧邻单个分数 Multiply 前后的匹配私有逐张量 QDQ 对，以及已证明的概率转置一侧或两侧的此类 QDQ 对，应用相同的浮点近似策略。
分数 Multiply 保留为 QK 之后的 `qk_scale`。其标量可来自初始化器或已验证的常量标量 DQ，按原始实数 dtype 求值。
省略这些内部量化阶段属于显式近似，不保证与量化图相等。
每对均独立校验，编码未知或不匹配、内部结果可被观察、MatMul 属性不受支持或轴无法证明时不融合，原图保持不变。现有四个匹配器的顺序和准入条件不变。
随后显式分头的回退路径共用同一数学核心证明，直接匹配 PV。
其中 Q 为 `[B,H,S,Dq]`，Kt 为 `[B,H,Dq,S]`，Vt 为 `[B,H,Dv,S]`。
该路径将 K/V 转置为分头 Attention 输入，再将 `[B,H,S,Dv]` 输出转置回 `[B,H,Dv,S]`。
上游视图和缩放、全部下游形状变换、布局恢复及输出 QDQ 均保持显式。PV 结果可以有多个消费者或用作图输出，只有省略的分数和概率中间值必须私有。
打包融合仍要求自身的 PV 闭包私有。两条路径均不另加量化近似。
对于从 `[B,H,Dv,S]` 直接变为 `[B,H*Dv,spatial...]` 的静态输出形状变换，分头匹配器验证批次 B 边界保持不变、合并后特征宽度精确匹配且空间维度之积为 S，再声明结果角色 `[batch,channel,spatial...]`。
已有声明冲突时拒绝融合。这样，当 H 不再作为矩阵内部批次轴时，可恢复特征签名。任意折叠、QDQ 和视图遍历以及全局角色规则保持不变。
Bufferization 阶段仍会证明步幅合法或插入必要的复制。



独立的 `AttentionPrecisionPass` 在结构、QDQ 和恒等操作清理后运行。
不插入 `pd_op.cast` 的原地边界 FP16 转换仅应用于采用逐张量标量参数的封闭 `DQ -> Attention -> Q` 区域。
三个 FP32 输入均须为仅供该 Attention 使用的 DQ 结果，其 FP32 输出仅送入一个 Q，不能导出浮点值。
闭包内重复的 Q/K/V 输入边可共用同一个 DQ。共享整数来源以及共享或导出的整数 Q 结果均合法，但任何外部浮点观察者都会阻止转换。
所有边界都要求可读取的有限正 f32 缩放因子和 i8 零点。不同的输入、输出编码保持独立且不变。

该优化将每个不同的 DQ 结果和 Attention 结果转为 FP16，在 DQ 上记录 `dtype=FLOAT16`，使后续形状推断保留该精度。
输出侧 Q 接收 FP16，保留原有 i8 结果和参数。
Attention 头数和所有 q/k/v/qk 缩放属性不变，不插入新的 Attention 属性或类型转换。形状和布局元数据也保留。
这项精度调整不保证与 FP32 闭包数值等价，不改变全局默认浮点精度或此前融合阶段的 dtype 策略。
默认情况下（`SPACEMIT_EP_DENSE_ACCURACY_LEVEL=1`），会启用显式 FP32 到 FP16 的 Attention 降精度处理（`CreateAttentionPrecisionPass(/*cast_fp32_to_fp16=*/true, /*expand_fp16_region=*/...)`），对于其余通过半精度校验的 FP32 `pd_op.attention`（3 或 4 个操作数）或 `pd_op.swin_attention`（5 个操作数），会在操作数前插入 FP32→FP16 的 `pd_op.cast`，在结果后插入 FP16→FP32 的 `pd_op.cast`，并相应更新图输出和符号形状分析；将 `SPACEMIT_EP_DENSE_ACCURACY_LEVEL` 设为 `0` 可关闭该降精度并保持 FP32 执行。
同一块内直接共享的源值（如共享注意力掩码、共享 RoPE `cos`/`sin` 缓存）按支配关系插入并缓存，仅转换一次，常量缓存转换可继续提升至初始化模块。
Default 在 `SPACEMIT_EP_DENSE_ACCURACY_LEVEL=1` 下额外启用 `expand_attention_fp16_region`（`level=0` 与 TileCompiler 均关闭）：除可将转换放在[私有换轴链的外侧](frontend_canonicalization.md#保留换轴时的精度转换)外，还能在整片 Q/K/V 子图无外部 FP32 观察者时向上游扩展覆盖私有视图、`pd_op.rotary_embedding` 与共享三路 `pd_op.split` 至 QKV 实数输出边界（由 `ExtendedQdqFusionPass` 吸收为 `INT8→FP16` MatMul 并保留延迟缩放守卫，或直接缩窄已绑定且无延迟缩放的实数输出 INT8 MatMul），并在下游无外部 FP32 观察者时让 `pd_op.dynamic_quantize_linear` 直接接收 FP16 输入（输出仍为 `(I8/U8, F32, I8/U8)`，同时在 `ExtendedQdqFusionPass` 后通过 `HalfDynamicQuantizeCleanPass` 清理新插入的 `F16→Cast(F32)→[私有视图]→DQL` 链）。掩码的转换位置不变。

对普通浮点模式，该优化吸收分头的形状变换和转置、独立的 Q/K/V 与分数缩放、QK MatMul、末轴 Softmax、PV MatMul 以及存在时的合头转置和形状变换。
也接受规范四阶计算核心。被移除的中间算术值和分头布局值必须私有，概率可被外部观察或置换无法证明时不融合。
带掩码的核心输入可以保留可被观察或无法证明的缩放边界，不影响核心融合。
结构融合后，同一优化可将一个私有、同 dtype 的标量 Multiply 或可精确表示的 Divide（可跨越最多两层私有 `pd_op.transpose`）吸收进原生 `pd_op.attention`（3 或 4 输入）与 `pd_op.swin_attention` 缺省或为一的 q_scale、k_scale 或 v_scale。
只接受纯浮点算术属性和数据完整的初始化器。使用数据的实际值（包括 FP16 舍入），绝不使用理论注意力归一化常量。
因子必须不等于一，单位因子留在 SSA 中，以保证重复优化的幂等性。已有的非单位缩放属性和更早的输入算术阶段保持独立，不将系数相乘。
无掩码匹配器的控制流不变，共用的 MatchScale 校验现在也会拒绝格式错误的操作数或结果以及不支持的算术属性。
contrib 运行时保留各个独立的缩放阶段。
标量参数可以沿已验证的同 dtype、单元素静态 Reshape、Squeeze 和 Unsqueeze 链读取，链的源头必须是数据精确匹配的初始化器。
这些常量视图是只读依赖，可以共享或被观察。Compile 入口保留供这些视图使用的单元素初始化器数据，不将任意权重张量复制到标量上下文。
匹配器仍需校验实际视图和数据，运行时形状或轴操作数以及非标量数据不能证明常量性。仅在除数标量的倒数是张量 dtype 可精确表示的二次幂时才吸收除法。
单个缩放可以位于分头转置之前或之后，两侧缩放各有自己的 dtype 舍入，因此不能合并。同一输入上的多个连续缩放也不合并。投影和偏置保留在外部。
导出器生成的单批次布局 `[S,1,H*D]` 通过无复制形状变换规范化为 `[1,S,H*D]`，B>1 时绝不应用此规则。
使用打包布局的导出器可以在 Gemm 投影前将输入或合头输出展平为 `[B*S,H*D]`。
必须通过静态分头、合头目标形状和精确的头置换证明原始批次与序列顺序，仅有相等的元素数量还不够。
普通形状视图用于适配这些边界，Attention 仍保持 `[B,S,H*D]`，`B>1` 时也一样。
融合根据已证明的分头布局，在从二阶到打包布局的输入适配器上声明 `[batch, spatial, channel]` 角色，在打包到展平布局的输出适配器上声明 `[spatial, channel]` 角色。
Bufferization 阶段保留步幅证明和复制回退。上述声明只描述逻辑角色，不能证明物理连续性。通用形状变换分析仍拒绝未经证明的混合角色折叠。
Reshape 的形状操作数必须能解析为编译期整数常量。

Default 通过 `spine_compute_attention_impl.cc` 使用相同的 `pd_op.attention` 算子定义和 contrib 核心。
`attention_detail::Select` 根据架构、VLEN 和 dtype 解析不可变内核组合。
`BindPlan` 依据选择结果，为每种具体布局生成 `attention_detail::Context`，并计算每个工作线程对齐后的工作空间字节数。
FP16 注册表查找使用 SPE 的 `_spe_fp16_` 类型标识，宿主机使用软件 FP16，设备使用原生半精度。
优先选择目标架构和 VLEN 对应的组合，前提是 GEMM、Q/K/V 打包、复制、Softmax 和缩放内核均已完整注册。
缺少任何一项时，按同样的完整性要求尝试通用的转置 `m8n16k8` ABI。若仍不满足，原有不受支持的组合只能走 Reference 路径。
不能仅凭 VLEN 判定某种 dtype 和块大小的组合存在。内核选择后检查暂存空间溢出，溢出属于准备错误，不触发内核不受支持时的回退。
公共 Attention/Swin Prepare 包装函数接收 DLTensor 数组，使用进程默认目标，通过 `PreparePlan` 调用上述两个步骤。
Default 重新派发只更新具体形状、字节步幅元数据和调度。
Run 使用当前 DLTensor 数据指针、栈上局部描述符、实际 TCM 和预先规划的外部工作区，无须额外启动任务或在每次运行时分配内存。
也支持无上下文的公共核心预运行。此路径支持已解析的动态自注意力形状、FP32/FP16、独立的 Dv 以及一个可广播的加性掩码。
INT8 模型保留显式边界和已有的封闭区域 FP16 策略，未提供原生 INT8 Attention 内核，也未新增 TileCompiler 动态形状支持。
推断阶段接受 Default 的诊断字段 `source_name`、`source_domain` 和 `source_opset` 作为元数据，遇到未知语义属性仍会失败。
只有白名单中的头数和缩放属性传给 contrib Prepare。

<a id="default-attention-schedule"></a>

### Default Attention 的计划与执行

[Default 适配器](../../src/backend/default/impl/spine_compute_attention_impl.cc)在 `ReDispatch` 时先检查单头完整打包能否放入每核 TCM 预算；若放不下且满足 K3 IME2 FP16 `m16n32k8` 打包与微内核条件，优先调用 [`PlanFlash`](../../src/contrib_ops/attention_impl.cc) 规划无锁、零共享 DDR、零网格屏障的 TCM 常驻分块 FlashAttention（枚举 `(br, bc, m_sub)`，`DispatchName()` 返回 `attention_flash` 或 `swin_attention_flash`，`cooperative_` 为空且 `worker_bytes_` 至少预留 `flash_.bytes`）。`Run` 在 `flash_.br && worker_num == workers_` 时始终通过 `ForwardFlash` 执行，所有 worker 按确定性的簇内同头分组映射 `ForEachFlashOwnedBlock` 划分 `(head, q_block)` 归属，与各核实时 TCM 大小无关：TCM 足够时直接驻留 TCM，否则使用已预留的外部私有工作区（或按同一归属逐块回退 `Packed`/`Reference`），杜绝混合 TCM 容量下的归属偏移或竞态。

若未命中 FlashAttention，则为普通 Attention 调用
[`PlanCooperative`](../../src/contrib_ops/attention_impl.cc)，先检查每核 TCM 预算能否容纳完整打包 K/V 和至少一个查询行的暂存。
若能容纳，保留按连续查询行独立执行的计划。否则，多个逻辑任务可用同一套 v2 打包和矩阵乘内核协作处理一个头。
协作要求每个任务至少分得一个 K 列块，且单核预算能容纳两个阶段中较大的临时需求。
QK 阶段需要 K 分片和 Q 块，PV 阶段保留打包的 P，并复用分数、Softmax 和 V 列块的暂存。
查询块按逻辑任务数和微内核行数对齐，末块使用实际行数。只有一个逻辑任务、预算为零、分片仍放不下或内核与步幅不满足要求时，沿用独立执行及其回退逻辑。

`DispatchName()` 返回 `attention_cooperative` 表示计划的查询块行数大于零。实际走哪条路径还取决于本次绑定。

| 阶段 | 执行条件与回退 |
|---|---|
| `Run` | 协作计划要求存在同步上下文，实际任务数与计划一致，网格为对应的一维网格，外部工作区满足对齐。条件不全时走独立 `Forward`。 |
| `ForwardCooperative` | 校验当前描述符。Q、K、V 或输出的基址不满足元素自然对齐时改走独立路径。描述符与已绑定元数据不一致时直接报错。 |
| 协作计算 | 每阶段重新取得所在核的 TCM 视图。可用容量小于 `local_bytes` 时改用预留的外部私有暂存，协作分工和同步次数保持不变。 |

对每个头，各逻辑任务打包一次私有 K 分片。通常按互斥的输出列块打包共享 V。
IME2 的 FP16 `16×32×8` 路径从 `[S,Dv]` 读取 V，每次可一起打包两个 32 列面板。
当 Dv 至少为 64、V 不缩放、行距覆盖整行且最大分片能放入私有暂存时，
改为按 8 行一组均分序列。每个任务全宽打包到紧凑的私有暂存，再用二维复制将各面板的相应区段写入共享 V。
复制包含末行和末列的填充，行距以字节计，每行复制量以元素计。
整个网格按最大分片与已有 `local_bytes` 判断，借用外部暂存的任务也遵循相同分工。无需增加同步或工作区。
外部工作区的共享区保存 V 和分数矩阵，私有切片保存跨同步的 K 分片、临时空间和填充区。
每个查询块按两个阶段执行。

1. 各任务把 K 分片调入本地暂存，按列写分数矩阵。第一次同步发布完整分数和 V。
2. 各任务按完整行取回分数，执行缩放、可选掩码和 Softmax。打包概率矩阵 P 后，V 列块可复用原分数和 Softmax 暂存。
   计算 PV 并写回输出行后，全体再次同步，才允许下一块覆盖分数或下一头覆盖 V。

没有分到尾行的任务仍要参与两次同步。逻辑任务可以多于物理工作线程，跨屏障的数据不能依赖持续独占同一核的暂存。
见[调度与同步的定向验证](../testing/README.md#default-rank-and-attention)。

### 整算子入口与独立路径

SwinAttention 和 TileCompiler 的整算子入口保持独立调度。TileCompiler lowering 时创建仅含一个整体算子的组，复用区域现有的启动机制。
`AttentionPrepare` 校验仅含元数据的描述符，并保存不含张量基址的 POD 调用点上下文。
`AttentionForward` 对照该上下文校验当前描述符，将展平的 `batch × head × sequence` 查询行连续分给各工作线程。每个线程在自己的范围内按头分块，不在 Forward 中分配内存。
各线程使用已有的共享缓冲区，依次缩放并打包 K/V、缩放并打包 Q、计算 QK、执行全序列 Softmax、打包 P、计算 PV 并直接写入各头的最终位置。
Default、Attention 和 SwinAttention 共用 v2 MMT4D 和打包工厂的选择逻辑。K 从 `[N,K]` 视图打包。
V 从 `[K,N]` 打包并交换两个分块轴，若可用实例为转置 RHS 打包，则从带步幅的 `[N,K]` 视图打包。
打包路径是否合法取决于注册内核是否可用（包括已有的同 dtype 向量与标量 `spe_binary<MUL,true>`）、步幅和暂存容量。
否则使用只需一行分数的标量路径。输出步幅必须通过运行时的不重叠证明。按步幅绝对值排序后，每个非单例轴的步进都必须越过所有较小步幅轴覆盖的完整字节范围。
该规则接受稠密置换、行间空隙和反向轴，但会保守地拒绝某些交错视图。描述符无效时直接报错，不回退。
编译器不使用 Attention 专用分块调度，也不额外启动任务。
缩放因子不为一的查询行先用 `spe_memcpy2d<sizeof(T)>` 按源字节行距复制到紧凑暂存区，再执行一次原地二元 MUL。
QK 后的分数缩放也使用同一内核原地执行。标量操作数与张量 dtype 一致，二元调用的三个步幅都等于该类型的元素大小。
类型转换后标量等于一时省略调用。Q 缩放因子转换后为一时，暂存方案还会省略 Q 暂存，直接按实际偏移和行距打包原始来源。
独立调度下，若转换后 K/V 的任一标量不为一，暂存方案会预留一个逻辑大小为 `S*max(Dq,Dv)*sizeof(T)` 的可复用缓冲区。
先用同一 2D 复制内核按源行距复制 K，再缩放、打包，随后 V 在打包前复用该缓冲区。打包总在缩放后补零，即使 FP16 标量溢出也如此。
只有实际暂存的操作数才将源行距替换为紧凑暂存行距，转置 V 打包时交换两个步幅。优先使用完整且合法的实际 TCM 方案；若单头完整打包超出 TCM 容量而该核实际 TCM 可容纳 `PlanFlash`，`Forward` 通过 `RunFlashRange` 严格在当前 worker 自有的连续行区间 `[begin, end)` 内执行无同步 FlashAttention，保持不同 worker 在异构 TCM 容量下的绝对归属一致。
没有 TCM 或容量不足时使用预先准备的外部线程切片，存放完整的打包 K/V 和至多一个所选 GEMM 的 `mb` 查询块，绝不分配大小无上限的 S×S 分数矩阵。
精确且带校验的区域规划器同时决定字节数和执行偏移。打包步幅或自然对齐不满足要求、内核缺失时保留 Reference 路径。
除无掩码 FlashAttention 在线 Softmax 寄存器内保持精确 FP16 舍入的 `qk_scale` 融合外，缩放绝不折叠进 GEMM 或 Softmax。准备时记录的掩码数为零时，打包路径完全跳过分数掩码循环。
否则在 QK 缩放和 Softmax 之间按操作数顺序应用掩码，每次相加都按张量 dtype 舍入。
Q/K 打包和 QK 归约使用 Dq，V 打包、PV 输出列及 V 和输出的头偏移使用 Dv。Q 暂存使用 `rows*Dq` 个元素。
填充区覆盖最长的补齐归约行（Dq 或 S），所选转置 V 打包读取标量填充值，而其 NK 视图回退路径的源行宽为 S。因此 Dv 不会扩大填充区。
Prepare 和 Forward 接收 DLTensor 数组，通过属性获取算子的语义配置。


原生 Attention 的输入规范化保留 MatMul 对键的约定。
QK 使用 `[B,H,D,S]` 布局的键时，前端可以插入末两轴转置以得到 `[B,H,S,D]`。已有的逆转置在能证明时仍会消除。
其他键生产者和共享用途保持不变，只有形状、dtype、掩码和缩放校验通过后才创建适配操作。此举不放宽通用形状变换的角色推断，也不改变内核 ABI。

## RotaryEmbedding 契约

`pd_op.rotary_embedding(X, cos_cache, sin_cache, num_heads=0, interleaved=0,
rotary_embedding_dim=0)` 是由 `src/contrib_ops/rotary_embedding.cc` 实现的三输入、单输出整体算子。
所有张量使用 FP16 或 FP32。
X 各维均为静态正值，形状为 `[B,S,H*D]`（要求 `num_heads` 为正）或 `[B,H,S,D]`（`num_heads=0` 时推断 H）。
输出形状和 dtype 与 X 相同。缓存形状必须为 `[B,S,R/2]`。
R 取正偶数 `rotary_embedding_dim`，该属性为零时取 D，且 R 不能超过 D。不接受位置 ID 及其他输入或缓存模式。
`interleaved=1` 时将相邻元素配对，为零时将旋转前缀的前半和后半部分配对。R 之后的后缀直接复制。

实现沿用 DefaultImpl 旋转算子的分阶段算术，每个乘积先舍入至张量 dtype，最后再相加或相减。
Prepare 检查元数据并保存不含张量基址的 POD 上下文。
Forward 对照 Prepare 的元数据快照检查当前描述符，包括形状和字节步幅，允许张量基址变化。
几何信息和输出不重叠性仅在 Prepare 时校验一次。
工作线程按完整 `(B,H,S)` 行划分任务，分段处理序列，每段受线程行范围、注意力头边界和对齐的线程暂存容量限制。Forward 不分配内存。

张量自然对齐且内层步幅为一时，两条路径分别处理分半与交错布局：
- **分半布局（`interleaved=0`）**：直接调用已注册的融合内核 `spe_rotary_non_interleaved`（标量与 RVV 均显式使用 `vfmul` + `vfsub`/`vfadd`，禁用 FMA 收缩，与分阶段舍入保持 0-ULP 逐位一致），**无需外部暂存空间（`worker_bytes=0`）**、无暂存平面、无逐行复制。对三维 `[B,S,H*D]` 输入按 `(b,s)` 在外、`h` 在内分块，使 `cos`/`sin` 在所有注意力头之间驻留于寄存器/L1，并直接复制 `[R,D)` 未旋转后缀。
- **交错布局（`interleaved=1`）**：每段将实部和虚部打包成平面，在整段上调用六次已注册的 MUL/ADD/SUB 内核，通过已注册的 `spe_permute_3d` 执行 `[sequence,half,2] <-> [2,sequence,half]`。架构相关的置换选择保留在内核注册表中。五个对齐的暂存平面分别存放实部输入、虚部输入、两个乘积和实部结果，允许直接解包实部结果和更新后的虚部平面，无须将结果复制回输入平面；稠密的缓存序列区间直接读取，有行间空隙的缓存另用两个平面逐行复制（共七平面），外层负步幅和批次广播仍有效。不旋转的后缀直接从输入复制到输出，不占用暂存空间。容量规划包含对齐填充和全部所需平面。

若内核不可用、不满足对齐和内层步幅要求，或交错路径的暂存区放不下一行，则以按字节安全访问的标量方式执行相同运算，使用 spinekernel 标量 `spe_memcpy` 加载和存储未对齐元素。
缓存打包和后缀复制也使用已注册的 `spe_memcpy`。调用沿用整体算子已有的 ABI 和启动机制。

Default 通过 `contrib_ops/rotary_embedding.h` 及统一的 `rotary_embedding_detail::Select`、`BindPlan`、`Forward`、`CanUseScratch` 辅助函数复用同一套内部的分阶段算术实现。
公共 Prepare/Forward 和内核 ABI 不变。内核组合按 `(dtype, arch)` 缓存，包含公共核心准备时使用的架构。
FP16 选择使用 SPE 的 `_spe_fp16_` 注册标识，宿主机为软件实现，设备为原生实现。
重新派发时保存已校验为正的物理行距快照。当 `interleaved=0` 且 `spe_rotary_non_interleaved` 可用时，`worker_bytes` 为零，不借用外部内存池也不依赖 TCM；当 `interleaved=1` 时，通过与执行阶段相同的精确五平面或七平面规划器计算外部逐线程对齐暂存区大小。
显式行数上限为 `min(sequence, ceil(total_rows/workers))`。
首选字节预算为正时，在此上限内选择能放下的分段，至少保留一整行。预算为零时使用显式行数上限。
Default 使用后端的共享内存字节预算，从算子项的内存计划中借用相应外部内存池。
`Run` 接收 `spert::Context *`：在需要暂存区（`worker_bytes > 0`）且 `context` 非空时，优先在对齐后的工作线程 TCM（`context->shared_buffer()`）通过 `CanUseScratch` 容纳至少一整行时直接使用 TCM，否则回退至预先规划的外部工作区切片；`context == nullptr`（如单线程预运行）时直接使用外部工作区，无须构造虚拟工作线程。
公共 contrib 保留相同的描述符检查和真实工作线程网格，优先在实际 TCM 内容纳完整行，否则借用预先准备的外部线程切片。
内核或张量视图不受支持时仍回退到标量计算。
Microsoft Rotary 要求的四输入位置模式及非空 ONNX position_ids 仍不属于此无位置输入的导入契约。

[contrib 性能测试夹具](../testing/contrib_benchmarks.md#rotaryembedding-lightglue) 使用 LightGlue 的 FP16 `[2,512,256]` / `[2,512,32]` 签名、四个注意力头和交错的整头旋转。
计时前先检查分阶段算术，并在 1/2/4/8 个工作线程下分别报告线程执行时间和启动、同步开销。

## YOLO 解码前端契约

`RunPassesFrontendCommon` 在 QDQ 与卷积特化之前识别完整的 DFL 解码结构，将 split、sigmoid、reshape、softmax、transpose、1x1 卷积、slice 和框坐标运算融合为六输入、单输出的 `pd_op.yolo_decode`。
匹配按整数值检查轴、排列和卷积几何，包括导入器以 `Int32Attribute` 表示的 DFL Softmax 轴。
DFL 仍要求沿四维输入的轴 2 归一化，等价的负轴是 -2。匹配还检查结构常量、卷积参数和中间值用途，无法证明等价或中间结果外逸时保留原图。

原始除数可以是逻辑标量 `[]` 或规范的单元素向量 `[1]`。
所有匹配和外逸检查通过后，融合会对标量除数局部插入 `reshape`，将其变为 `[1]`，保持 dtype 和张量元数据不变。
源值、图端口和其他消费者保留原来的秩，六输入整体算子 ABI 仍接收 `[1]`。现有视图处理通过别名复用运行时除数，无须复制。
初始化器视图由通用常量准备流程处理。每次调用都读取除数当前值，融合时不捕获该值。此规则不规范化其他形状的除数。

属性为必填正整数 `classnum=C`、默认 `gridnum=4`、默认 `data_format="NCW"` 和默认 `out_format="NCW"`。
`data_format` 描述**原始输入（槽位 0）**的轴序。
`NCW` 为 `[N,G*X+C,F]`（通道在前），`NWC` 为 `[N,F,G*X+C]`（位置在前）。
两种布局中其余槽位的语义与轴序完全一致。`out_format` 描述**输出**轴序，当前只接受 `NCW`，算子结果恒为 `[N,G+C,F]`。
模型自身的输出张量就是 NCW，因此将原始输入改为 NWC 的前端改写必须显式指定 `out_format`，不能让输出随 `data_format` 变化。
当前要求各维尺寸为静态正值，`G=gridnum` 为正偶数，所有输入和输出具有相同的 f16/f32 dtype。

| 输入顺序 | 语义 | 形状 |
| --- | --- | --- |
| 0 | 原始预测 | `[N,G*X+C,F]`（NCW）或 `[N,F,G*X+C]`（NWC） |
| 1 | 原 1x1 卷积投影权重 | `[1,X,1,1]` |
| 2 | 前半边坐标偏移 | `[1或N,G/2,1或F]` |
| 3 | 后半边坐标偏移 | `[1或N,G/2,1或F]` |
| 4 | 中心坐标除数 | `[1]` |
| 5 | 框坐标缩放 | `[1,1或F]` |

输出为 `[N,G+C,F]`（恒为 NCW），依次为中心坐标、尺寸和 sigmoid 类别分数。`X` 由投影权重的输入通道决定，无须额外存储属性。
权重不必是 `arange(X)`，两个偏移可以不同，除数不必是 2。这些值均保留为张量操作数。
明确拒绝旧的五输入 `num_class/reg_max` 模式，Tile 后端仍不接受旧的直接导入 Yolo 算子。

设每个位置沿 X 做 softmax 后的投影为 `d`，则 `a=left-d[:G/2]`，`b=right+d[G/2:]`，`boxes=concat((a+b)/divisor,b-a)*scale`。
参考实现用 FP32 做 softmax 归约和投影累加，在原算子结果边界按 dtype 舍入。
f16 与原内核的内部运算次序可能不同，不保证逐位一致。现有 RVV 融合路径用 FP32 完成投影和框坐标计算，写入输出时才降低精度。
因此其 FP16 结果可能与反复舍入中间值的未融合图不同，尤其是相近的框坐标相减时。标量除数规范化不改变此算术策略。

### Default 执行适配器

Default 通过已注册的 `CreateYoloDecodeDispatch` 工厂使用六输入的 `pd_op.yolo_decode`。
sigmoid 函数和 NCW/NWC 解释方式只选择一次。
`ReDispatch` 检查具体类别和网格维度，并以仅含元数据的视图调用 `yolo_decode_detail::BindPlan`。
得到的上下文包含几何信息、字节步幅和对静态内核入口的引用。`Run` 根据当前绑定在栈上构造局部描述符，调用只读的工作线程函数。
该函数按 N*F 划分任务，当前线程有可用的共享缓冲区时就使用它。

该适配器新增了一个融合结果的消费者。
它不启用可选的布局改写，不改变 TileCompiler lowering，不增加量化解码，也不开放旧的五输入自定义 ONNX 入口。
`test/backend/default/operator/attention/attention_test.cc`（`OperatorYoloDecode*`）使用独立的 DFL 参考实现验证从 SpineGraph 到 Default 的常规流程，覆盖 FP32/FP16、广播操作数和多次调用之间的实时输入输出绑定。

### 输入轴序的前端改写（**已实现，默认关闭**）

EP 以 NHWC 运行。检测分支在展平的 reshape 之前会插入 `transpose[0,3,1,2]` 恢复 NCHW。
为使解码的原始输入保持通道在前，需要搬运一次完整张量。`YoloDecodeTransposeEliminationPass` 可以消除这次转置。
`transpose[0,3,1,2]` 和仅合并末两轴的 reshape 读取同一段字节，因此可以做如下改写。

```
reshape → [dequantize_linear] → concat(axis=rank-1) → yolo_decode(data_format="NCW")
```
直接改写成
```
reshape → [dequantize_linear] → concat(axis=1) → yolo_decode(data_format="NWC", out_format="NCW")
```

分支链上 reshape 的两侧各有一次逐张量量化往返（PPQ 导出的 Q+DQ）。
它们逐元素执行且与位置无关，因此**原地保留**，只将链首操作数改为指向分支的 NHWC 张量。
原链为 `transpose → [Q,DQ]ᵢₙₙₑᵣ → reshape → [Q,DQ]ₒᵤₜₑᵣ → concat`。
逐轴或逐块编码的量化轴会随布局移动，因此**不能跳过**此类编码，遇到时放弃改写整条链。

匹配要求整条链**逐项可证**。
perm 恰为 `[0,3,1,2]`，reshape 恰好将 `[N,H,W,C]` 折为 `[N,C,H*W]`，全部维度为静态正值，各分支 N 与 C 一致，每个中间值都只有本链内的一个消费者，且均非图输出。
最后用 `ValidateYoloDecode` 按新形状和新属性复验，要求结果形状不变。
分支数不限，concat 可以有任意数量的输入，也支持原始输入直接来自单个 reshape、没有 concat 的情况。任何一项不成立时整图保持原样。
改写只修改属性与视图，不移动数据。新 reshape 使用 `shape` 属性携带具体形状，不再依赖运行时形状操作数。
内层量化往返作用于 `[N,C,1,W]` 四阶张量，外层作用于 `[N,C,W]` 三阶张量，改写按各自的新形状更新结果类型。

**该优化未加入默认编译流程**（在 `passes_frontend_common.cc` 中已注释）。
改写本身已逐项验证，`TileCompilerFrontendYoloDecodeLayoutTest` 直接驱动该优化，端到端（e2e）和真实模型也做过对比，但**在该硬件上实测开销大于收益**。
改写使解码器的原始输入变为位置在前，而该算子按位置向量化，输出通道在前，因此需要在算子内部进行一次 f32 重排。
单算子与整网实测均比通道在前更慢，数据见该次评估的运行记录。
改写消除 3 个 **i8** 转置（流量约 1.2MB×2），却引入 **f32** 的算子内重排（4.8MB×2）。
重新启用前，需要先实现无须内部重排、按位置在前布局执行的解码器。

### 内核如何处理位置在前的输入

`pd_op.yolo_decode` 的 ABI 接受两种原始输入轴序，由属性字符串中的 `data_format` 决定。
取 `NWC` 时，原始输入的轴 1 是位置轴，轴 2 是通道轴。
位置在前的路径先将各位置块的原始输入搬入工作线程共享缓冲区的**通道在前窗口**（DDR 侧按位置逐行连续读取，重排写入在 L1 中完成），再对窗口执行同一套通道在前的内核。
这样原始输入只顺序读取一次，输出只顺序写入一次，重排只发生在 TCM 内，每个元素一次。
但这次重排正是上文“输入轴序的前端改写”中实测开销过高的操作，因此该路径目前没有调用方，保留用于配合后续重新启用这项优化。

## DLTensor 与 C++ ABI

宿主、`spacemit_core` 和 EmitC 生成源通过 `spacemit_ep_core.h`
引用同一份 DLPack 定义。RotaryEmbedding、Attention、SwinAttention、
GridSample、YoloDecode、PermuteExpandSingleAxis 和 PatchEmbed 共用以下签名。

```cpp
int32_t OpPrepare(SpineCompilerRuntimeContext * runtime, int64_t site,
                  const DLTensor * inputs, int64_t input_count,
                  const DLTensor * outputs, int64_t output_count,
                  const char * attributes);

void OpForward(spert::Context * worker, void * site_context,
               const DLTensor * inputs, int64_t input_count,
               const DLTensor * outputs, int64_t output_count);
```

Prepare 读取元数据和属性字符串，Forward 在每个工作线程上调用一次。描述符只读，输出的 `data` 指向可写存储。
整体算子注册表 ABI 为 **4**，生成代码 ABI 为 **1**。使用版本匹配的工具链重建 JIT 单元和 EPC 包。

## 调用点上下文

每个整体算子**调用点**都有独立的上下文，存放在 `SpineCompilerRuntimeContext` 的 `contrib_operator_ctx[site]` 中。
`contrib_operator_ctx_count` 表示调用点个数，与容量或工作线程数无关。同一次启动中的所有工作线程共用同一个槽位。

调用点上下文的生命周期分为四个阶段，每块内存只有一个所有者。

1. **Init**（生成代码）先使用当前仍在发布的表，对每个非空槽位调用 `free_fn`，释放上一代最终上下文块。
   执行器析构时对已跟踪分配的回收仅作兜底。随后根据本次调用点数，使用独立的分配 ID 申请表，**显式清零**后发布。
   普通分配接口 `AllocateData` 不保证清零，按 ID 复用的缓冲区也可能保留上一代内容。
2. **Prepare 与公共工作区绑定**（生成代码 → 各调用点的 `XXXPrepare` → `BindContribOperatorWorkspace`）由宿主线程单线程执行，早于任何任务启动。
   生成代码校验表后，按序号调用每个调用点的 Prepare。
   任一返回非 0 即导致整个 Prepare 失败，宿主 `SPINE_EXPECT` 报错，不会启动任务。
   所有整体算子调用点都以标准布局的 `SiteHeader` 为首成员，其指针可与 `Site<Context>` 指针互转。
   - 各调用点的 `Prepare` 只通过 `rt_ctx->alloc_fn` 申请自身的元数据块 `Site<Context>`，重新准备时原地复用已有块，校验失败时保留旧槽位和旧元数据。
     在 `SiteHeader::worker_bytes` 中记录对齐后的单线程外部工作区需求，不单独分配调用点私有暂存区。
   - 所有调用点准备完成后，生成代码调用与具体算子无关的通用入口 `mlir::speir::speoperator::BindContribOperatorWorkspace(runtime, kContribOperatorWorkspace)`，汇总所有调用点的 `max(worker_bytes)`。
     若 `num_threads > 0 && max > 0`，通过 `alloc_with_id_fn` 按 `num_threads * max + 63` 分配一块 64 字节对齐的公共外部工作区，并将统一基址和步幅（`max`）写入需要工作区的各调用点的 `SiteHeader`。
     即使不同工作线程同时执行不同算子组，其工作区切片 `[base + id * max, base + id * max + site.worker_bytes)` 仍严格互斥。
     同一线程可在多个 Attention、SwinAttention、RotaryEmbedding 及未来新增的 contrib 算子之间复用同一切片，容量从各项求和降为取最大值。
     若所有调用点需求均为 0，则不分配公共工作区。
3. **Forward**（算子）期间，**元数据只读，线程独占的暂存区可写**。
   生成代码在启动前逐个检查调用点的槽位非空，并将槽位读入局部变量（`operator_ctx_<site>`），由启动任务的 lambda 按值捕获后传给算子。
   算子校验 `SiteHeader` 的魔数和公共工作区绑定状态，未绑定时直接报错。算子不得写入槽位，也不得申请或释放内存。
4. **下一代 Init** 回到第 1 步。
   公共工作区由 `alloc_with_id_fn` 管理（ID 6000），在重新准备时按 ID 复用或替换，在执行器或 `SpineRunContext` 析构时统一释放。

因此 `XXXCtx` 必须是**可整体释放的单块标准布局 POD**。不能有虚表或非平凡析构函数，因为内存来自裸分配器，永远不会调用析构函数。
不能指向另一块需要单独释放的内存，也**不能保存任何张量基址**，原因见下文。公共工作区指针只是借用的视图，由按 ID 管理的分配器持有。
调用点的上下文块自身不拥有嵌套分配。

在 Attention/SwinAttention、Rotary 及后续使用该基础设施的 contrib 算子中，正值 `runtime.num_threads` 表示已准备的工作线程容量，Forward 的网格不得超过该值。
零仍表示未指定容量，此时没有外部线程工作区池，继续使用 TCM、参考实现或标量路径。

### Default 与 TileCompiler 共用的状态

Attention、SwinAttention、RotaryEmbedding、GridSample、YoloDecode 和 PermuteExpand 在 core 内通过 `Select`、`BindPlan` 和 `Forward` 分离固定选择、几何绑定与执行。

- `Select` 根据类型、属性和目标能力生成 Selection。
  Default 在创建派发对象时保存它，TileCompiler 在目标设备的调用点 Prepare 中临时创建它。
  含函数地址的选择结果仅在当前进程中使用。
- `BindPlan` 先验证当前元数据，成功后才发布 Context。Context 复制执行所需的值，只借用进程内稳定的内核表或函数地址。
  Selection 和描述符数组均可在绑定后销毁。
  Attention 和 RotaryEmbedding 通过 `Prepared<Context>` 一并返回每个工作线程的工作区需求。
- `Forward` 只读 Context，另行接收本次 I/O 和执行资源。调用方可以按值保留多份 Context，使用时须匹配对应布局和分工。
  工作线程结束前不能覆盖其读取的计划。
- Default 直接持有计划，外部工作区由执行器提供。普通 Attention 另持有[协作计划](#default-attention-schedule)，不改变共享 Context 和公共整算子 ABI。
  TileCompiler 沿用原有整体算子 ABI，每个调用点存储一份 Context，公共工作区地址由 SiteHeader 单独管理。
  EPC 在每个运行上下文的 ForwardPrepare 阶段生成本地状态。

### Prepare 的描述符只有元数据

生成的 `ForwardPrepare(void* context)` 先分配中间块并发布中间缓冲区指针表，
再依次调用各站点的 `XXXPrepare`，最后按各站点的最大需求绑定共享工作区。
任一站点准备失败都会阻止本次执行。

调用点的 `DLTensor` 在 Prepare 阶段只传递形状、步幅、秩和 dtype，`data` 统一置空。
即使中间存储已经分配，调用点也只能依据元数据生成计划。调用方的 I/O 数组要到 Forward 才传入。
Prepare 与 Forward 的描述符来自同一组 memref，运行时按调用点契约校验布局、存储和别名，并从当前描述符取得数据地址。
详见[生成代码实现](../../src/paddle/cinn/backends/codegen_c_spine_ir.cc)和[工作区绑定](../../src/contrib_ops/whole_operator_workspace.cc)。

### 序号与计数

`contrib_operator_index` 是该区域生成单元内整体算子调用点从 0 开始的连续序号。
`spine_group_lowering.cc` 的驱动程序在**并行分发之前**按程序顺序串行分配序号，并写入 IR（`spine.operator_ctx_slot` 的操作数），因此序号与哪个工作线程负责哪个组的 lowering 无关。
EmitC 由调用点序号推导表长（缺号即编译错误）、Forward 的局部变量名和调用点实参。
Forward 不再出现 `contrib.operator_index`，只取得自身槽位。

`data` 指向已应用视图偏移的逻辑原点。`device` 为 `{kDLCPU, 0}`，`byte_offset` 为零。
`ndim` 为 int32，`dtype` 包含 code、bits 和 lanes。
`strides` 为有符号元素步幅，空数组指针表示紧凑行主序。Prepare 校验跨度并将步幅换算为算子内部的字节行距。
输入可广播，也可使用算子支持的非连续或负步幅布局。形状、步幅和存储由调用者持有，借用到同步调用返回为止。

输出元素的字节范围必须互不重叠，且不得覆盖任何输入或其他输出。编译器依据缓冲区标识、偏移、跨度和步幅证明该条件，直接调用者承担相同义务。
运行时验证秩、形状、dtype、步幅跨度和工作线程范围。非法调用在给出诊断后终止，算子根据已校验的布局寻址。

所有 contrib 算子均位于 `mlir::speir::speoperator`，不派生架构命名空间，不使用 `extern "C"`。
每个算子对应一个 `.cc` 文件，架构优化可在实现内部选择，不改变调用方符号。
当前 ABI 使用 C++ 链接，部署时编译器、类型头文件和库必须一致。

## IR 与 EmitC

`spine.make_memref` 和 `spine.memref_update` 表达描述符构造与更新链，`spine.memref_array` 按原始操作数顺序建立浅复制数组，重复输入仍保留重复槽位。
`spine.operator_context` 提供当前工作线程上下文，`spine.operator_ctx_slot` 表示该调用点的上下文槽位，携带 lowering 分配的调用点序号，由 EmitC 解析为局部变量。
最终 `spine.operator_call` 的有序读参数恰好是 `ctx, ctx_slot, inputs, input_size, outputs, output_size, attributes`，写参数显式记录实际写入的张量。
`contrib.*` 属性保存注册名、C++ 符号和 ABI 版本，不得携带隐式运行时参数或套用 `spe.*` 模板选择。

EmitC 验证声明的支配关系、描述符更新顺序、数组引用的版本和写入目标标识。旧的浅复制数组不会自动跟随更新，更新后继续使用旧数组会被拒绝。
标量共享只处理既有 SPE 内核表达式，保留这些描述符语句和有副作用的算子语句。
当前更新必须形成与根描述符同作用域的线性链，构造或更新基址时必须提供显式张量标识，不接受任意指针表达式。

`spine.make_memref` 的五个操作数是逻辑地址 Tensor、形状数组、元素步幅数组、秩和 uint32 dtype 键。
键中的 code、bits、lanes 依次占低 8 位、次低 8 位和高 16 位。
lowering 从 `SpineBufferView::strides_elements` 取步幅。dtype 变化时重新构造根描述符。
EmitC 共用 Prepare 与 Forward 的 `DLTensor` 生成逻辑。
仅对实际调用的算子内联其**两个**入口声明（Prepare 和 Forward）并去重，再生成全限定符号调用。
生成的源码不包含算子聚合声明头文件，没有算子时不生成任何算子声明。算子不允许放入模块初始化阶段。

生成的 Prepare 段按调用点序号为每个调用点生成一份**仅含元数据的**描述符链（与 Forward 段同源，Prepare 的 `data` 固定为 `nullptr`）及一次 `XXXPrepare` 调用，失败返回非 0。
生成的 Forward 段在启动前逐个校验槽位非空并读入局部变量，lambda 按值捕获。每个调用点必须**恰好生成一次**。
遗漏会使某个槽位永远得不到 Prepare 填充，重复生成会使同一调用点取得两个槽位。两者都在编译期报错，无须等到运行时诊断。

## spacemit_core 打包与 JIT

`spacemit_core` 包含 SPE 内核及扩展实现、contrib 算子，内核静态库保留 whole-archive 导出策略。
core、宿主和 EmitC 生成的共享库动态链接外部 SpeRT，共用同一运行时实例。
EmitC 链接时传入 `libspacemit_core.so` 路径及 `-lspert`，编译器从外部开发包获取 SpeRT 头文件和库。

安装的 JIT 套件中，`ccpkg/lib/<machine>` 包含对应架构的 core、其 SONAME 链接与构建生成的 `target.txt`，`ccpkg/include` 包含 SPE 类型及 `spacemit_ep_core.h`、`spacemit_epc_core.h`、`dlpack/dlpack.h` 和 `dlpack/LICENSE`。
`cc_env.sh` 仅按安装位置设置套件根目录。
x86 构建通过内部 `cmake/spine_ccpkg_runtime` 子工程同时准备 x86_64 与 riscv64 的 core。
设备子构建不查找 ORT、ONNX 或 CINN，riscv64 产品只准备自身架构的套件。
构建树与安装树采用相同布局，显式编译器目标也依赖套件构建完成。
宿主与 JIT 使用同一个 `mlir::speir::SpineCompilerRuntimeContext` 公共定义（EmitC ABI 1），生成代码通过其中的分配钩子访问区域执行器。
独立的常量与中间值指针表及整体算子槽位表也归执行器所有。
ABI 1 中的 `alloc_fn` 和 `free_fn` 对应普通分配与释放接口 `AllocateData` 和 `ReleaseData`。
生成代码通过 `alloc_with_id_fn` 按 ID 申请或复用缓冲区。宿主将 `free_with_id_fn` 绑定为空实现，生成代码不调用它。
按 ID 管理的缓冲区随宿主的 ID 表统一释放。混用两套接口会导致内存错误。
失败恢复与异步生命周期见[Bufferization](bufferization.md#emitc-runtime-context-与内存所有权)。
现有 SPE 内核与新算子均使用该库，当前 SONAME 主版本为 2。
升级 ABI 时须同步生成声明、公共类型、实现和部署产物，不能混用旧 JIT 套件。

## 必要验证

前端用例检查 f16/f32、默认属性、非 4 的偶数 G、多批次和错误结构拒绝。
`YoloDecodeWholeOperatorMatchesDecomposedReference` 用共享小图构造器执行普通 Mul → 解码 → 普通 Add，与独立的逐阶段标量参考实现对比。
用例覆盖 f16/f32 和 1/3 个工作线程、不同偏移、非标准投影和除数，并检查融合、分组、两个入口的生成声明、调用点槽位的判空和捕获。
`SharedContribWorkspace.PermuteExpandKeepsIndependentGeometryAfterRebind` 检查两份几何配置能否独立执行及填充区间是否正确。
`SharedContribWorkspace.YoloDecodePlanSurvivesFailedBindAndMatchesSite` 比较直接执行和调用点执行，并验证绑定失败不修改已有计划。
RVV 的 C4 路径在寄存器内组装像素，以字节向量存储写回，不要求调用方地址按 4 字节对齐，避免 K1 的非对齐 e32 存储异常。
DefaultExpandExecution 另验证从完整的共享前端到原生调用的衔接。
这些验证不能替代 TileCompiler 的真实 JIT 集成。
当前 DefaultImpl 对此图的中间视图复用存在偏差，因此参考结果根据输入和原始算术语义独立计算，不调用 contrib 实现，也不通过放宽容差绕过偏差。
构建及硬件执行结果以本次验证日志为准。该测试不代表检测器全模型测试或性能测试。

<a id="group-execution-effects"></a>

## 组执行的副作用

即使描述符构造器只生成元数据，`spine.operator_call` 仍是可执行操作。
组副作用分析沿更新链解析每个输入描述符的最终基址，与 EmitC 共用描述符校验，已替换的历史基址不计入运行时读取。
输出描述符用于构造地址，通过校验的 `write_args` 声明输出写入。嵌在元数据中的可执行表达式仍会产生副作用。
无法解析的存储或无法识别的调用按不透明操作处理，必须保守排序。这项分析不改变算子 ABI 或 Prepare/Forward 调用点数量。

PermuteExpand 按实际的输出 W 间距只填充逻辑 CA 通道。像素间的空隙保持不变，像素连续时按字写入的快速路径保留原有要求。
此行为不改变 contrib 签名或 TileCompiler lowering。
