# ONNX 算子后端支持表

本表收录 **131 个算子**。其中 **121 个**由至少一个后端直接支持，标准域的 `Attention` 仅支持子图融合，其余 9 个在两个后端均无执行路径。

| 算子域 | 收录总数 | Default 直接支持 | TileCompiler 直接支持 | 两者均直接支持 | 至少一个后端直接支持 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [标准域](#标准域) | 120 | 113 | 72 | 72 | 113 |
| [扩展域](#扩展域) | 11 | 6 | 4 | 2 | 8 |
| **合计** | **131** | **119** | **76** | **74** | **121** |

按域和算子名计数，同一算子的不同版本、精度和布局只计一次。最后一列合并两个后端的直接支持项并去重。

直接支持指后端可在下表列出的条件下执行该 ONNX 源节点。**仅融合**表示后端可执行从已入区原语生成的 PIR，
该名称的独立 ONNX 节点不具备相同入口。`—` 表示当前该后端无此源节点的可执行路径。
PIR 内部算子和常量预处理契约见 [PIR 算子定义](pir_op_def.md)。

ORT 在 `GetCapability` 阶段不区分具体后端，统一直接按 **Default** 能力判定（`IsDefaultNodeSupported`）过滤候选节点，
并在多分区场景下对每个分区的诱导子图做自洽性复核，将不支持或因分区边界丧失邻居依赖的节点退回 CPU EP，同时检查分区综合评分。
EP 编译已分配的子图时，再通过 `CheckAndLegalizeGraph` 执行所选后端的校验与降低；使用 `tile_compiler` 等更窄的编译后端时，
仍可能因后端收窄约束或目标资源报编译错误。
维度、类型、常量和属性条件需一起满足。[ORT 分区与编译入口](../src/frontend/onnxruntime/spacemit_ep.cc) ·
[前端能力入口](../src/frontend/spacemit_op_manager.cc) ·
[Default 校验](../src/backend/default/spine_default_capability.cc) ·
[TileCompiler 校验](../src/backend/tile_compiler/spine_tile_compiler_capability.cc)

<a id="default-rank"></a>

Default 导入 PIR 时，[`DDim::kMaxRank`](../src/paddle/common/ddim.h) 限定已知秩为 0 到 16。
rank 0 表示标量，`DDim` 的 rank 值为 -1 表示秩未知。各算子仍有各自的准入、布局和后端约束。
例如，`Reshape` 由子图输入提供的运行时形状是一维整数向量，其长度才是目标秩。
长度 16 可以进入后续校验，长度 17 在 [Default 准入](../src/backend/default/spine_default_capability.cc)阶段即被拒绝。
见[高秩边界用例](testing/README.md#default-rank-and-attention)。

表中的 QDQ 指模型中的 QuantizeLinear / DequantizeLinear 边界及其融合条件。符合条件的 signed INT8 算术融合在
支持的实数域、形状和不可变编码上执行。独立 Q/DQ 的类型支持单列。TileCompiler 执行还要求编译时解析所需的
形状、索引或轴，并满足内核构件、布局和 TCM 预算。EPC 对整图另有静态 I/O 约束。
[量化约定](tile_compiler/qdq_representation.md) · [算法约束](tile_compiler/op_strategy.md) ·
[EPC 运行契约](tile_compiler/spine_epc_runtime.md)

## 标准域

`ai.onnx` 包括 ONNX 序列化中省略域的写法。ORT 布局转换产生的 `com.ms.internal.nhwc`
`Conv`、`ConvTranspose`、局部与全局池化、`Resize`、`DepthToSpace` 和 `GridSample` 按相应后端的
几何和 dtype 约束执行。这些节点的激活布局按内部域解析。
[布局与导入](tile_compiler/frontend_canonicalization.md)

Default 的 `Add`、`Sub`、`Mul`、`Div`、`Pow` 使用版本 7 起的尾轴广播。
对于运行时 INT32/INT64 逐元素运算，`Add`、`Sub`、`Mul` 溢出时保留对应位宽的低位。
`Div` 向零截断，最小值除以 −1 返回最小值，非空输出遇零除数时报错。
这些二元算子和 `PRelu` 在 Default 上要求标准 schema 的操作数广播，带旧 `axis` 或 `broadcast` 属性的节点会被拒绝。
[Default 二元算子校验](../src/backend/default/spine_default_capability.cc)

宿主 ORT 需要能够识别模型使用的标准域算子版本。除直接导入 `SwiGLU` 和 `GeGLU` 外，
符合条件的旧模型子图仍可通过[激活与乘法融合](tile_compiler/frontend_canonicalization.md)使用相同的计算内核。

| ONNX OP | Default | TileCompiler |
| --- | --- | --- |
| `Abs` | 同型同形，支持全部 11 种数值类型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64，不支持 BOOL）。FP16/FP32 路径可融合符合条件的逐张量 INT8 QDQ。 | 同型同形，支持全部 11 种数值类型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64），静态正尺寸，rank 1–4。 |
| `Add` | FP16/FP32、INT32/INT64 同型，按尾轴进行多向广播。浮点路径可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型，支持右对齐广播，维度角色须兼容。符合条件的逐张量 有符号 INT8 QDQ 可融合。 |
| `And` | opset 7+ 无旧广播属性，两输入和输出均为 BOOL，支持尾轴多向广播、动态维度、标量与空张量；非零字节按逻辑真归一输出 `0`/`1`。 | opset 7+，两输入和输出均为 BOOL，静态正尺寸，rank 1–4，支持右对齐广播（维度角色须兼容）。 |
| `ArgMax` | FP16/FP32 或 INT8 输入，INT64 输出。已知秩、单固定轴，支持动态维度、标量结果和首个或末个并列索引，归约轴非空。 | — |
| `ArgMin` | FP16/FP32 或 INT8 输入，INT64 输出。已知秩、单固定轴，支持动态维度、标量结果和首个或末个并列索引，归约轴非空。 | — |
| `Attention` | **仅融合**符合条件的自注意力子图。FP16/FP32，等 Q/KV 头数与序列长度，支持独立 V head 宽度。四维 Q/K/V（含动态 batch/seq、RoPE 广播序列符号及转置前输入缩放）可带一个同型广播加性 mask，Swin 融合携带两个按序相加的同型广播 mask。普通 Attention 可在既有支持范围内[选择协作调度](tile_compiler/operator_call.md#default-attention-schedule)。 | **仅融合**匹配的自注意力原语子图。融合后要求静态形状并满足整算子约束。 |
| `AveragePool` | 1D/2D/3D、单输出、同型 FP16/FP32。支持膨胀、ceil mode、非对称填充及 `count_include_pad=0/1`，静态逐张量 INT8 QDQ 可使用独立输出编码。 | FP16/FP32，仅四维二维窗口、单输出及 `ceil_mode=0`。有 padding（含 `SAME_*`）须 `count_include_pad=1`。dilation 为 `[1,1]`，也支持 3×3、stride 1、dilation 2 的组合，具体窗口须有目标构件。符合条件的逐张量 INT8 Q/DQ 可融合。 |
| `BatchNormalization` | opset 7+ 推理模式（`training_mode=0`、单 Y 输出），同型 FP16/FP32 输入输出，支持秩 1 及以上与 NCHW/NHWC（含 ORT `com.ms.internal.nhwc`）。opset 14+ 允许 `scale`/`B` 与 `mean`/`var` 独立使用 FP16/FP32，FP32 累加。 | — |
| `BitShift` | opset 11+，必需 `direction`（`LEFT`/`RIGHT`），两输入与输出同型，支持 4 种无符号整数类型（UINT8/UINT16/UINT32/UINT64），按尾轴多向广播，移位位数大于等于位宽时输出 `0`，支持动态维度、标量与空张量。 | opset 11+，必需 `direction`（`LEFT`/`RIGHT`），同型 4 种无符号整数类型，静态正尺寸，rank 1–4，支持右对齐广播（维度角色须兼容）。 |
| `BitwiseAnd` | opset 18+，两输入与输出同型，支持全部 8 种整数类型（INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64），按尾轴多向广播，支持动态维度、标量与空张量。 | opset 18+，同型全部 8 种整数类型，静态正尺寸，rank 1–4，支持右对齐广播（维度角色须兼容）。 |
| `BitwiseNot` | opset 18+，输入与输出同型同形，支持全部 8 种整数类型（INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64），支持动态维度、标量与空张量。 | opset 18+，同型同形全部 8 种整数类型，静态正尺寸，rank 1–4。 |
| `BitwiseOr` | opset 18+，两输入与输出同型，支持全部 8 种整数类型（INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64），按尾轴多向广播，支持动态维度、标量与空张量。 | opset 18+，同型全部 8 种整数类型，静态正尺寸，rank 1–4，支持右对齐广播（维度角色须兼容）。 |
| `BitwiseXor` | opset 18+，两输入与输出同型，支持全部 8 种整数类型（INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64），按尾轴多向广播，支持动态维度、标量与空张量。 | opset 18+，同型全部 8 种整数类型，静态正尺寸，rank 1–4，支持右对齐广播（维度角色须兼容）。 |
| `Cast` | 保持形状，开放全部 12×12 标量类型组合（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64、BOOL）。转为 BOOL 时在窄化前按非零转换（浮点 `±0.0` 为 false，非零与 NaN 为 true）；BOOL 使用一个字节。 | 保持形状，开放全部 12×12 标量类型组合（静态正尺寸，rank 1–4），BOOL 语义与 Default 一致。 |
| `Ceil` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `Celu` | FP16/FP32 同型同形，保留 `alpha`，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `Clip` | 同型同形，支持全部 11 种数值类型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64，不支持 BOOL），支持属性（opset 6）或同型标量输入（opset 11+，常量或运行时）形式的可选上下界。FP16/FP32 上下界可静态确定时支持逐张量 INT8 QDQ 融合。 | 同型同形，支持全部 11 种数值类型（静态正尺寸，rank 1–4），支持属性或 opset 11+ 可选标量上下界（常量或运行时）。FP16/FP32 常量界限及满足编码约束的有符号 INT8 QDQ 可融合。 |
| `Concat` | FP16/FP32、INT8/UINT8、INT32、INT64（形状路径）或 BOOL 同型输入和输出。固定轴可为负，支持动态数据维度和空分段，其他轴匹配。 | FP16/FP32、INT8/UINT8、INT32 同型拼接。支持负轴。其余各轴尺寸须一致，端口需要时物化复制。符合条件的相同 INT8 编码可跨视图保留。 |
| `Constant` | — | — |
| `ConstantOfShape` | 仅支持编译期常量一维 INT64 `shape` 输入（拒绝运行时动态 shape），导入为 `pd_op.assign_value`；支持全部 12 种标量填充类型（默认 FP32 `0.0`），含零维标量与零长度维度及完整 64 位无符号数。 | 仅支持编译期常量一维 INT64 `shape` 输入，结果须为静态正尺寸、rank 1–4，支持全部 12 种标量填充类型，导入为 `pd_op.assign_value`。 |
| `Conv` | 1D/2D/3D 同型 FP16/FP32，`kernel_shape` 与不可变 OI[spatial] 权重一致，支持分组、动态空间尺寸和合规的 有符号 INT8 QDQ 融合。权重可由不可变参数的 DQ 产生。 | FP16/FP32，仅二维。ONNX 入口要求 `kernel_shape` 和不可变 OIHW 权重（允许全常量 DQ）。偏置可省。支持合法分组、步长、dilation 和 pad，具体算法依目标构件与 TCM 预算。符合条件的 有符号 INT8 QDQ 可融合。 |
| `ConvInteger` | — | — |
| `ConvTranspose` | 1D/2D/3D 同型 FP16/FP32（支持动态 batch 和空间维），IO[spatial] 权重为不可变 initializer 或通过验证的常量 DQ，可带同型通道 bias。支持合法分组、膨胀、非对称填充、`output_padding` 和 `output_shape`，可融合符合条件的对称 INT8 QDQ。 | FP16/FP32，仅静态二维、执行时 NHWC。常量 IOHW 权重（允许全常量标准 DQ）与可选同型通道偏置。支持可解析的 group、dilation、非对称 padding、`output_padding` 和 `output_shape`，受 TCM 预算约束。符合条件的对称 有符号 INT8 QDQ 可融合。 |
| `Cos` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型同形，静态正尺寸，rank 1–4。 |
| `Cosh` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `DeformConv` | 标准域 opset 19 起，二维静态正尺寸，X、W、offset、可选 bias 和 Y 同型 FP16/FP32。常量 OIHW 权重和常量 bias，group=offset_group=1，未传入 mask。支持非对称零填充、步长和膨胀。offset 形状为 [B,2·KH·KW,OH,OW]，按 (dy,dx) 交替。FP16 精度见[配置参考](configuration_reference.md)。 | — |
| `DepthToSpace` | 静态正四维，输入输出同型 FP16/FP32、INT8/UINT8 或 INT32。DCR/CRD，通道能被 `blocksize²` 整除，输出形状匹配。标准域按 NCHW，ORT 内部 NHWC 变体按 NHWC。 | FP16/FP32、INT8/UINT8、INT32 同型。静态正尺寸四维 NCHW，`blocksize>0` 且通道数可被其平方整除。支持 DCR（默认）/CRD。 |
| `DequantizeLinear` | INT8/UINT8→FP16/FP32 或 INT16/INT32→FP32。支持不可变 FP16/FP32 scale 与可选同整数类型 zero point（逐张量或显式轴逐通道），并支持运行时标量（`{}` 或 `[1]`）scale/zero point（含 `DynamicQuantizeLinear → DequantizeLinear` 组合），遵循 opset 23+ 的 `output_dtype`。 | INT8 或不可变 INT32 数据，常量 FP32 scale，zero point 为同整数 dtype 常量或隐式零。支持标量和显式 `axis` 匹配静态轴长的向量，禁止 blocked。FP32 输出，合法 FP16 结果经 FP32 DQ 后 Cast（ONNX DQ23 起须显式匹配 `output_dtype`）。 |
| `Div` | FP16/FP32、INT32/INT64 同型，按尾轴进行多向广播。浮点路径可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型，支持右对齐广播，维度角色须兼容。量化图中的计算保留浮点路径。 |
| `DynamicQuantizeLinear` | 非空、有限的 FP32 输入，UINT8 数据与标量 zero point，FP32 标量 scale。项目扩展支持 FP16 输入及 `dtype=INT8`，scale 和倒数须可表示。 | — |
| `Einsum` | opset 12+，两个同型 FP16/FP32 输入，静态正尺寸。支持可转换为批量矩阵乘法的收缩和外积。两侧均须有独立输出轴，归约轴须在两侧出现且长度相同。不支持省略号、对角线或单侧归约。 | — |
| `Elu` | FP16/FP32 同型同形，保留 `alpha`，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `Equal` | opset 7+ 无旧广播属性，两输入同型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64 或 BOOL），BOOL 输出，支持尾轴多向广播、动态维度、标量与空张量。 | — |
| `Erf` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型同形，静态正尺寸，rank 1–4。 |
| `Exp` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型同形，静态正尺寸，rank 1–4，标准无属性 schema。 |
| `Expm1` | opset 29+，FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | opset 29+，FP16/FP32 同型同形，静态正尺寸，rank 1–4。 |
| `Expand` | 不可变 INT64 `shape` 按尾轴广播，目标秩不超过输入秩。重复次数能在导入时确定的广播归一为 `pd_op.tile`，数据类型与 Tile 相同。 | — |
| `Flatten` | FP16/FP32、INT8/UINT8、INT32 或 BOOL 同型。已知逻辑秩、轴在 `[-rank, rank]` 内，支持符号维度及标量输入 `axis=0`，输出为二维。 | FP16/FP32、INT8/UINT8、INT32 同型视图。输入需已知逻辑 rank，`axis` 可为负或等于 rank，按 ONNX 语义分别合并两段维度。 |
| `Floor` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `Gather` | FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64 或 BOOL 同型数据。支持静态/动态与空张量形状，常量或运行时 INT32/INT64 标量或张量索引，支持负轴、负索引与零维标量输出。 | FP16/FP32、INT8/UINT8、INT32 同型数据，静态正尺寸。常量 INT32/INT64 标量或张量索引，支持负轴与合法负索引，结果须为非标量。 |
| `GatherElements` | 按元素位宽（1/2/4/8 字节）派发，支持全部 12 种标量数据类型（同 `Gather`），INT32/INT64 常量或运行时索引；支持静态/动态与空张量形状、负轴及合法负索引，越界索引显式报错不静默截断。 | 按元素位宽（1/2/4/8 字节）派发，支持全部 12 种标量数据类型，静态正尺寸 rank 1–4，INT32/INT64 常量或运行时索引，支持负轴及合法负索引，越界显式报错。 |
| `GatherND` | — | — |
| `GeGLU` | opset 29+，`Gelu(A) * B`，`approximate` 缺省为 `none`，也支持 `tanh`。A、B、Y 为同型 FP16/FP32，必须同形，支持已知秩的动态维度。 | 同样的类型、属性和同形要求，静态正尺寸，rank 1–4。 |
| `Gelu` | FP16/FP32 同型同形，支持 `approximate=none/tanh`，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型，支持 `approximate=none/tanh`。符合条件的逐张量 有符号 INT8 QDQ 可融合。 |
| `Gemm` | 同型 FP16/FP32 二维矩阵，B 恒定，`transA=0`、`alpha=beta=1`，可选 `transB` 和 N 元素列 bias。可融合满足常量权重与编码条件的 INT8 QDQ。 | FP16/FP32 二维矩阵，`alpha=beta=1`、`transA=0`，`transB` 可选。可省略 C，提供时为长度 N 的列偏置向量。常量 RHS 可预打包并参与符合条件的 有符号 INT8 QDQ 融合。 |
| `GlobalAveragePool` | 秩 3–5，非空空间维，单输出，同型 FP16/FP32。静态逐张量 INT8 QDQ 可使用独立输出编码。 | FP16/FP32，实际降低只支持四维输入。完整且连续的空间平面归约。NHWC 下符合条件的逐张量 INT8 Q/DQ 可融合。 |
| `GlobalMaxPool` | 秩 3–5，非空空间维，单输出，同型 FP16/FP32。静态逐张量 INT8 QDQ 可保持编码传递。 | FP16/FP32，实际降低只支持四维输入。完整且连续的空间平面归约。符合条件的逐张量 INT8 Q/DQ 保持整数编码。 |
| `Greater` | opset 7+ 无旧广播属性，两输入同型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64），BOOL 输出，支持尾轴多向广播、动态维度、标量与空张量。 | — |
| `GreaterOrEqual` | opset 12+ 无旧广播属性，两输入同型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64），BOOL 输出，支持尾轴多向广播、动态维度、标量与空张量。 | — |
| `GridSample` | opset 16 起。二维采样，X 和 grid 可独立使用 FP16 或 FP32，Y 与 X 同型。支持双线性（opset 16 的 `bilinear`、20 起的 `linear`）和 `nearest`、零填充、两种 `align_corners`。grid 为 `[N,Hout,Wout,2]`，与 X 同批次，运行时各维须为正。 | 相同的类型和采样语义，要求静态正四维形状。通过共享 whole operator 执行。 |
| `GroupNormalization` | 同型 FP16/FP32，秩至少 3，单 Y 输出，通道数可被组数整除。opset 18–20 用每组 affine，opset 21+ 用每通道 affine。可融合逐张量 INT8 QDQ。 | — |
| `HardSigmoid` | FP16/FP32 同型同形，保留 `alpha` 和 `beta`，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型，同形输出。支持 `alpha`/`beta`（默认 0.2/0.5）。 |
| `HardSwish` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型、固定斜率 1/6 与截距 0.5。符合条件的逐张量 有符号 INT8 QDQ 可融合。 |
| `Identity` | FP16/FP32、INT8/UINT8、INT32 或 BOOL 同型同形，可别名或物化输出。 | — |
| `InstanceNormalization` | 同型 FP16/FP32，秩至少 3，单 Y 输出，scale/bias 是每通道向量。可融合逐张量 INT8 QDQ。 | — |
| `IsNaN` | — | — |
| `LayerNormalization` | FP16/FP32 同型，单 Y 输出，归一化尾段维度静态且为正，或在 `scale` 与可选 `bias` 为正静态且形状一致时允许动态/符号尾段维度。scale 和可选 bias 与该尾段形状一致，允许前置单位维。`stash_type=0/1`，可融合逐张量 INT8 QDQ。 | FP16/FP32 同型，仅主结果 Y，使用 FP32 统计（`stash_type=1`）。`axis`（默认 -1）定义完整归一化后缀，gamma 与可选 beta 同型且覆盖后缀（可带前导单例维）。要求静态正尺寸、`epsilon` 有限非负、归一化存储可合并。符合条件的逐张量 INT8 Q/DQ 可融合，仿射参数使用 FP32。 |
| `LeakyRelu` | FP16/FP32 同型同形，保留 `alpha`，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `Less` | opset 7+ 无旧广播属性，两输入同型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64），BOOL 输出，支持尾轴多向广播、动态维度、标量与空张量。 | — |
| `LessOrEqual` | opset 12+ 无旧广播属性，两输入同型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64），BOOL 输出，支持尾轴多向广播、动态维度、标量与空张量。 | — |
| `Log` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型同形，静态正尺寸，rank 1–4。相同 dtype/shape 的私有 `Log(Sigmoid(x))` 可改写为稳定形式。 |
| `Log1p` | opset 29+，FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | opset 29+，FP16/FP32 同型同形，静态正尺寸，rank 1–4。 |
| `LogSoftmax` | FP16/FP32 同型同形，已知秩，支持动态或空输入。opset 13+ 按单轴归约，较早版本从指定轴起展平后归约。 | FP16/FP32 同型。算子版本 13 起在单一 `axis` 上归约（默认 -1）。早期版本采用从 `axis` 起展平的语义（默认 1），源尺寸须为静态正值。 |
| `LSTM` | v7+。单向 forward、layout=0、默认激活、FP32/FP16 同型输入与输出。W/R 为常量，支持可选 bias、初始隐藏和细胞状态及三个可选输出。序列与 batch 维度可动态变化。输入投影降为普通 MatMul，FP16 时以 FP16 MatMul 计算、循环权重 R 保持 FP16 并走 FP16 `spe_mv_v2`，门更新与细胞状态保持 FP32。暂不支持 sequence_lens、peephole、clip 和耦合门。 | — |
| `MatMul` | 同型 FP16/FP32，A 至少二维。常量 B 为二维，运行时 B 至少二维且批次维右对齐广播。可融合满足编码条件的 INT8 QDQ，运行时 B 的融合使用 FP32 实域和逐张量编码。 | FP16/FP32，矩阵操作数 rank≥2。常量 rank-2 RHS 可预打包，并可参与符合条件的 有符号 INT8 QDQ 融合。运行时 RHS 要求两输入和输出同 rank、各 batch 维逐一相等，浮点计算。 |
| `MatMulInteger` | opset 10+，A/B 为 INT8/UINT8（矩阵秩≥2，支持静态与动态维度及可选标量/逐通道零点），输出 INT32。独立算子须满足 FP32 精确累积范围；配合 `DynamicQuantizeLinear`、常量 INT8 权重及 `Cast(FP32)->Mul` 反量化缩放时可解除 FP32 精确范围限制，融合成精确 INT32 累积的 INT8 `matmul_mmt4d_constant`。 | — |
| `Max` | opset 6+（opset 8+ 支持多向尾轴广播，opset 12+ 支持整数），支持 `N >= 1` 个同型输入（FP16/FP32 或全部 8 种整数类型），浮点遵循 PropagateNaN，支持动态维度、标量与空张量；导入为独立 `pd_op.max_n`。 | — |
| `MaxPool` | 1D/2D/3D、仅值输出、`storage_order=0`、同型 FP16/FP32。支持膨胀、ceil mode、非对称填充，静态逐张量 INT8 QDQ 可保持编码传递。 | FP16/FP32，仅四维二维窗口、单输出，`ceil_mode=0`、`storage_order=0`，不提供索引。窗口需匹配目标构件。符合条件的逐张量 INT8 Q/DQ 保持整数编码。 |
| `Mean` | opset 6+（opset 8+ 支持多向尾轴广播），支持 `N >= 1` 个同型 FP16/FP32 输入（FP16 按 FP32 累加求均），支持动态维度、标量与空张量；导入为独立 `pd_op.mean_n`。 | — |
| `Min` | opset 6+（opset 8+ 支持多向尾轴广播，opset 12+ 支持整数），支持 `N >= 1` 个同型输入（FP16/FP32 或全部 8 种整数类型），浮点遵循 PropagateNaN，支持动态维度、标量与空张量；导入为独立 `pd_op.min_n`。 | — |
| `Mish` | opset 18+，FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | opset 18+，FP16/FP32 同型同形，静态正尺寸，rank 1–4。 |
| `Mod` | opset 10+，属性 `fmod` 取 `0`（默认，floor 取模，支持全部 8 种整数类型）或 `1`（截断取模/`fmod`，支持 FP16/FP32 与全部 8 种整数类型），按尾轴多向广播，整数零除数显式报错、`INT_MIN % -1` 输出 `0`。浮点 `fmod=1` 路径可融合符合条件的逐张量 INT8 QDQ。 | opset 10+，属性 `fmod=0`（8 种整数）或 `fmod=1`（FP16/FP32 与 8 种整数），静态正尺寸，rank 1–4，支持右对齐广播（维度角色须兼容）。 |
| `Mul` | FP16/FP32、INT32/INT64 同型，按尾轴进行多向广播。浮点路径可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型，支持右对齐广播，维度角色须兼容。符合条件的逐张量 有符号 INT8 QDQ 可融合。 |
| `Neg` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型同形，静态正尺寸，rank 1–4，标准无属性 schema。 |
| `Not` | 输入与输出均为 BOOL 同形，支持动态维度、标量与空张量；非零字节按逻辑真取反输出 `0`/`1`。 | 输入与输出均为 BOOL 同形，静态正尺寸，rank 1–4。 |
| `Or` | opset 7+ 无旧广播属性，两输入和输出均为 BOOL，支持尾轴多向广播、动态维度、标量与空张量；非零字节按逻辑真归一输出 `0`/`1`。 | opset 7+，两输入和输出均为 BOOL，静态正尺寸，rank 1–4，支持右对齐广播（维度角色须兼容）。 |
| `Pad` | opset 11 起，FP32/FP16、INT8/UINT8、INT32/INT64 或 BOOL 同型。不可变 INT64 `pads`、可选不可变 `INT32`/`INT64` `axes` 和可选同型填充值（`constant` 模式下省略或为空端口默认填 0，`edge`/`reflect` 模式忽略填充值端口）。支持 `constant`、`edge`、`reflect`，负 padding 先裁剪。 | — |
| `Pow` | FP16/FP32 同型，按尾轴进行多向广播。可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型，两输入普通广播，静态正尺寸，结果 rank 1–4。整数 exponent 不支持。 |
| `PRelu` | FP16/FP32 同型，slope 只向数据形状广播，输出形状保持。可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型，X 为静态正尺寸、rank 1–4。slope 必须单向广播到 X，结果形状保持不变。周边 Q/DQ 保持浮点计算。 |
| `QuantizeLinear` | FP16/FP32→INT8/UINT8。不可变 FP16/FP32 scale 和显式同输出类型的 zero point，逐张量或显式轴的逐通道编码，支持 opset 23+ 的 FP16/FP32 除法 `precision`。 | 算子版本 10/13/19/21 的 FP32→INT8。常量 FP32 scale 和显式常量 INT8 zero point，标量或版本 13 起显式 `axis` 匹配静态轴长的向量。禁止 blocked 和显式除法精度（含算子版本 23 起按 scale 推导的精度与 19/21 的 FP16 除法）。 |
| `Reciprocal` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `ReduceL2` | 同型 FP16/FP32，已知秩，支持动态维度、标量结果、负轴和非连续多轴。opset 18 以前由属性指定 axes，18 起支持不可变的一维 INT64 axes 输入。空轴或省略轴时默认全归约，`noop_with_empty_axes=1` 时取逐元素绝对值。归约域须非空。 | — |
| `ReduceMax` | 同型 FP16/FP32 或 INT8。已知秩，支持动态维度、标量结果、负轴和非连续轴，axes 由属性或不可变 INT64 initializer 指定，支持空 axes 的 noop，归约域非空。INT8 可保持量化编码。 | — |
| `ReduceMean` | 同型 FP16/FP32。已知秩，支持动态维度、标量结果、负轴和非连续轴，axes 由属性或不可变 INT64 initializer 指定，支持空 axes 的 noop，归约域非空。可融合合规的 FP32 实域逐张量 INT8 QDQ。 | FP16/FP32 同型，静态正尺寸、输入 rank 1–4、输出非标量。负轴归一化后须是连续轴。可用旧 axes 属性或可折叠的常量 INT64 axes 输入。空轴表示全规约，`noop_with_empty_axes=1` 时为复制。 |
| `ReduceMin` | — | — |
| `ReduceSum` | 同型支持全部 11 种数值类型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64，不支持 BOOL）。已知秩，支持动态维度、标量结果、负轴和非连续轴，axes 由属性或不可变 INT64 initializer 指定，支持空 axes 的 noop，归约域非空。FP16/FP32 可融合合规的 FP32 实域逐张量 INT8 QDQ，未量化 INT8 走原生整数求和。 | 同型支持全部 11 种数值类型，静态正尺寸、输入 rank 1–4、输出非标量。负轴归一化后须是连续轴。可用旧 axes 属性或可折叠的常量 INT64 axes 输入（opset >= 13）。空轴表示全规约，`noop_with_empty_axes=1` 时为复制。 |
| `Relu` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型逐元素。满足条件时可吸收到卷积等算子的激活后处理。 |
| `Reshape` | FP16/FP32、INT8/UINT8、INT32/INT64 或 BOOL 同型。支持不可变形状向量、由 `Shape`/`Slice`/`Gather`/`Unsqueeze`/`Squeeze`/`Concat`/`Add`/`Sub`/`Mul`/`Div`/`Cast` 派生的形状表达式（可静态由 `ShapeReshapeFoldPass` 折为规范形状属性，或在运行时经 `ShapeInferencePass` 解析）以及一维 INT64/INT32 子图输入形状，允许 `0` 复制维度、一个 `-1` 推导以及 `allowzero`，支持动态数据维度和逻辑标量。 | FP16/FP32、INT8/UINT8、INT32 同型视图。shape 为不可变整数向量，必须解析为保持元素总数的形状，`0` 按 `allowzero` 解释。 |
| `Resize` | 同型 FP16/FP32 或 INT8。静态 1D/2D/3D，常量全秩 FP32 `scales` 或常量全秩 INT64 `sizes`（二者互斥），只放大空间轴且倍率为正整数（几何乘积在 INT64 范围内）。nearest/linear，asymmetric/half_pixel，nearest 仅 floor/round_prefer_floor。 | FP16/FP32 静态四维，执行时 NHWC。常量 FP32 scales 仅沿 H/W 按整数 1–32 放大，N/C 不变。`nearest`/`linear`、`asymmetric`/`half_pixel`。nearest 限 `floor`/`round_prefer_floor`。使用全秩 scales，要求 `antialias=exclude_outside=0`、比例策略为 `stretch`。 |
| `RMSNormalization` | FP16/FP32，按 `axis` 归一化尾段，scale 可广播到输入形状且与 Y 同型。`stash_type=1`，单 Y 输出，可融合逐张量 INT8 QDQ。 | — |
| `RotaryEmbedding` | opset 23+ 的三输入形式，FP16/FP32 同型、X 为静态正三维或四维，cos/sin 为正三维。支持分半或交错旋转及偶数宽度的部分前缀，三维 X 须指定 `num_heads`。 | 标准算子版本 23，限 X/cos/sin 三输入、FP16/FP32 同型静态 rank 3/4。缓存为 `[B,S,R/2]`，rank 3 需 `num_heads`，偶数 rotary 前缀可交错或分半旋转。无 position_ids。 |
| `Round` | opset 11+，FP16/FP32 同型同形，按 RNE（四舍六入五成双）舍入，可融合符合条件的逐张量 INT8 QDQ。 | opset 11+，FP16/FP32 同型同形，静态正尺寸，rank 1–4。 |
| `ScatterND` | — | — |
| `Selu` | FP16/FP32 同型同形，保留 `alpha` 和 `gamma`，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `Shape` | 已知秩输入，输出一维 INT64 形状向量（支持 `start`/`end` 切片属性与动态维度；可与 `Slice`/`Gather`/`Concat`/`Reshape` 组合折叠）。 | — |
| `Shrink` | opset 9+，支持 FP16/FP32 与全部 8 种整数类型同型同形，保留有限浮点属性 `bias`（默认 `0.0`）与 `lambd`（默认 `0.5`）。FP16/FP32 路径可融合符合条件的逐张量 INT8 QDQ。 | opset 9+，支持 FP16/FP32 与全部 8 种整数类型同型同形，静态正尺寸，rank 1–4，保留 `bias`/`lambd`。 |
| `Sigmoid` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型逐元素。匹配的私有 Sigmoid+Mul 可融合 Swish。 |
| `Sign` | opset 9+，支持 FP16/FP32 与全部 8 种整数类型同型同形（浮点 NaN 输出 `0`）。FP16/FP32 路径可融合符合条件的逐张量 INT8 QDQ。 | opset 9+，支持 FP16/FP32 与全部 8 种整数类型同型同形，静态正尺寸，rank 1–4。 |
| `SimplifiedLayerNormalization` | ORT 在标准域注册的实验算子。FP16/FP32，按 `axis` 归一化尾段，scale 广播到输入且与 Y 同型，`stash_type=1`。可选 FP32 逆 RMS，辅助输出不可观测时可融合逐张量 INT8 QDQ。 | — |
| `Sin` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型同形，静态正尺寸，rank 1–4。 |
| `Sinh` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `Slice` | opset 10+，FP16/FP32、INT8/UINT8、INT32、INT64（1D 形状路径）或 BOOL 同型。INT32/INT64 边界、轴与步长可为不可变 initializer 或静态可求值的 `Shape` 派生整数表达式，支持负轴、正负非零步长、动态数据维度和空结果。 | 算子版本 10 起。FP16/FP32、INT8/UINT8、INT32 同型，静态正尺寸。starts/ends 及可选 axes/steps 为常量 INT32/INT64 向量，步长为正且结果非空。 |
| `Softmax` | FP16/FP32 同型同形，支持动态维度。opset 13+ 按单轴归约（默认 `axis=-1`），旧版从指定轴起展平后归约（默认 `axis=1`）。量化图保留显式 Q/DQ。 | FP16/FP32 同型，算子版本 13 起按单轴归约（默认 `axis=-1`）。静态正尺寸的旧版节点从指定轴起展平后归约（默认 `axis=1`）。 |
| `Softplus` | FP16/FP32 同型同形，支持 ONNX 无属性形式，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型同形，静态正尺寸，rank 1–4，标准无属性 schema。 |
| `Softsign` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `Split` | FP16/FP32、INT8/UINT8、INT32 或 BOOL 同型。支持负轴、常量 sections、等分或 `num_outputs` 尾段、空分段及动态数据维度。 | FP16/FP32、INT8/UINT8、INT32 同型、支持负轴和多输出。支持旧 split 属性、常量 sections 向量、隐式等分及 `num_outputs` 尾段，分段须覆盖源轴。 |
| `Sqrt` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型同形，静态正尺寸，rank 1–4。 |
| `Squeeze` | FP16/FP32、INT8/UINT8、INT32/INT64 或 BOOL 同型。axes 为属性或不可变输入，指定轴的运行时长度须为 1，支持动态维度和标量结果。 | FP16/FP32、INT8/UINT8、INT32 同型，输入/输出逻辑 rank≤4、静态正尺寸，可得逻辑标量。axes 属性或可折叠常量 INT64 轴向量，归一化后只能删除唯一的单例轴。省略或空 axes 删除所有单例轴。 |
| `Sub` | FP16/FP32、INT32/INT64 同型，按尾轴进行多向广播。浮点路径可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型，支持右对齐广播，维度角色须兼容。量化图中的计算保留浮点路径。 |
| `Sum` | opset 6+（opset 8+ 支持多向尾轴广播），支持 `N >= 1` 个同型 FP16/FP32 输入，支持动态维度、标量与空张量；导入为独立 `pd_op.sum_n`。 | — |
| `SwiGLU` | opset 28+，`Swish(A) * B`，仅支持省略 `alpha` 或显式 `alpha=1.0`。A、B、Y 为同型 FP16/FP32，必须同形，支持已知秩的动态维度。 | 同样的类型、属性和同形要求，静态正尺寸，rank 1–4。 |
| `Swish` | opset 24+ 同型同形 FP16/FP32，保留 `alpha`，可融合符合条件的逐张量 INT8 QDQ。 | **仅融合**匹配的 Sigmoid + Mul 子图。 |
| `Tan` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | — |
| `Tanh` | FP16/FP32 同型同形，可融合符合条件的逐张量 INT8 QDQ。 | FP16/FP32 同型逐元素。 |
| `ThresholdedRelu` | opset 10+，FP16/FP32 同型同形，保留有限浮点属性 `alpha`（默认 `1.0`），严格大于 `alpha` 保留原值否则置 `0`，可融合符合条件的逐张量 INT8 QDQ。 | opset 10+，FP16/FP32 同型同形，静态正尺寸，rank 1–4，保留 `alpha`。 |
| `Tile` | FP32/FP16、INT8/UINT8、INT32/INT64 或 BOOL 同型，使用与输入秩等长的不可变 INT64 `repeats` 向量。每轴重复次数非负。 | — |
| `Transpose` | 同型支持全部 12 种 1/2/4/8 字节标量类型（FP16/FP32/FP64、INT8/UINT8、INT16/UINT16、INT32/UINT32、INT64/UINT64、BOOL），固定且合法的 `perm`，可由单轴搬移、位宽拷贝或形状视图实现。 | 同型支持全部 12 种 1/2/4/8 字节标量类型，有效 perm，省略时反转各轴。1/2/4/8 字节矩阵置换按 `spekernel::spe_permute<1\|2\|4\|8>`（含标量/RVV 实现）做 lowering，一般轴置换走通用拷贝路径。 |
| `Unsqueeze` | FP16/FP32、INT8/UINT8、INT32/INT64 或 BOOL 同型。常量 axes 属性或输入，支持负轴、动态维度和逻辑标量。 | FP16/FP32、INT8/UINT8、INT32 同型，输入/输出逻辑 rank≤4、静态正尺寸，允许逻辑标量输入。必需 axes 属性或可折叠常量 INT64 轴向量，按结果 rank 归一化并插入不重复单例轴。 |
| `Where` | 标准 ONNX 算子版本 9 起，BOOL 条件，X、Y 和输出同型，支持 FP16/FP32、INT8/UINT8、INT16/INT32/INT64 或 BOOL。三个输入按尾轴进行多向广播，支持已知秩的动态维度、标量及空张量，秩上限为 9。 | — |
| `Xor` | opset 7+ 无旧广播属性，两输入和输出均为 BOOL，支持尾轴多向广播、动态维度、标量与空张量；非零字节按逻辑真归一输出 `0`/`1`。 | opset 7+，两输入和输出均为 BOOL，静态正尺寸，rank 1–4，支持右对齐广播（维度角色须兼容）。 |

## 扩展域

| ONNX OP | Default | TileCompiler |
| --- | --- | --- |
| `com.microsoft::Attention` | — | — |
| `com.microsoft::DequantizeLinear` | — | v1。INT8 或不可变 INT32→FP32。FP32 scale 和同型 zero point 为常量，支持隐式零、逐张量或显式静态逐轴编码。 |
| `com.microsoft::DynamicQuantizeLSTM` | v1。沿用 LSTM 的方向、布局和可选槽位约定，FP32 激活及输出，常量同型 INT8/UINT8 W/R。FP32 scale 及同型 zero point 为 `[1]` 或 `[1,4H]`，逐门 INT8 zero point 为零、UINT8 zero point 相同。scale 有限且大于零，最大为 `FLT_MAX / 255`，以保证反量化权重可用 FP32 表示。整段输入以逐张量动态量化参与输入投影 MatMul：以 INT8 表示，与 ONNX 的 UINT8 编码 scale 相同、零点相差 128，反量化值一致。W 及其逐门编码在导入时不带单位方向轴（以 `[K,4H]` 和 `[4H]` 声明，字节不变），INT8 W 的反量化与输入投影 MatMul 融合为整数矩阵乘（输出 FP32），W 只在 module_init 中打包，不物化 FP32 副本；UINT8 W 没有整数路径，其反量化仍在 module_init 完成，输入投影走 FP32 MatMul 常量预打包路径。R 的反量化、squeeze 与转置都在 module_init 完成；当 R 的 scale 落在正常 FP16 表示范围内（`[2^-14, 65504/255]`）时直接反量化为 FP16 并走 FP16 `spe_mv_v2`，否则回退为 FP32。递推阶段门更新与细胞态保持 FP32，不引入逐时间步隐藏态再量化。ORT 的 DynamicQuantizeLSTM 会逐步对隐藏状态做 UINT8 动态量化，二者语义不同；在 `DefaultDynamicQuantizeLstm` 用例中相对 ORT 的偏差约 3e-4，该用例按 5e-4 容差校验。 | — |
| `com.microsoft::DynamicQuantizeMatMul` | v1。非空 FP32 激活（秩 ≥ 2）和 FP32 ONNX 结果，激活按张量动态量化为 INT8。二维 INT8/UINT8 权重采用常量 FP32 逐张量或逐列 scale，显式 zero point 与权重同型、与 scale 同形。可选 FP32 列 bias。满足累加及 scale 范围检查的对称 INT8 常量权重可走 INT8 MMT4D。内部 FP32 结果只供 FP16 Cast 使用时可融合为 FP16 写回。其余权重编码执行浮点 MatMul。 | — |
| `com.microsoft::Gelu` | FP16/FP32 同型同形，Microsoft schema 的精确 erf 形式，可融合符合条件的逐张量 INT8 QDQ。 | v1。FP16/FP32 同型 erf 版本。共享前端按 `Gelu` 查表。 |
| `com.microsoft::GridSample` | v1。`bilinear` 或 `nearest`，X 和 grid 同为 FP16 或同为 FP32，其余条件同标准域二维采样。 | 相同的采样语义，要求静态正四维形状。 |
| `com.microsoft::QuantizeLinear` | — | v1。FP32→INT8，常量 FP32 scale 和显式常量 INT8 zero point，逐张量或显式静态逐轴编码。 |
| `com.microsoft::SkipSimplifiedLayerNormalization` | 同型 FP16/FP32、秩 2/3，末轴归一化，支持广播残差和可选通道 bias。可选 FP32 统计量与同型残差和，辅助输出不可观测时可融合逐张量 INT8 QDQ。 | — |
| `spacemit_functions::WindowPartition` | — | — |
| `spacemit_functions::WindowReverse` | — | — |
| `spacemit_functions::YoloDecode` | v1，支持五输入节点和完整 DFL 解码子图融合。五输入节点要求 `num_class`、`reg_max` 为正整数，原始预测和输出为同型 FP16/FP32、NCW 布局，投影向量长度为 `reg_max`，左右偏移及缩放因子须满足广播约束。内部六输入融合路径也支持 NWC 原始预测。 | **仅融合**匹配的 DFL 解码子图。目标降低还需通过静态布局和资源校验。 |

维护时先检查共享分区入口，再核对后端校验、[PIR 导入](../src/paddle/frontend/spine_graph_importer.cc) 和最终执行实现。新增 PIR schema 时同步更新 [PIR 算子定义](pir_op_def.md)。
