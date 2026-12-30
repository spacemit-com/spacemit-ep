# Tile Compiler 算子策略（逐 pd_op 说明）

常规 QDQ 操作数模式和分组前的 int8 准备契约见[截至第 2 阶段的 QDQ 表示](qdq_representation.md)。
SE 和逐元素小节还说明整数边界的执行方式以及显式 Quantize/Dequantize 的 lowering。


> **统一 SPE IR** 要求所有内核的 lowering 都显式提供完整有序的 `reads`、副作用
> `writes` 及 `spe.name_space`/`spe.func_name` 属性。数组是 `MakeSpeArray` 的
> 一等 IR 值，后处理是不可变的构造与更新链。驱动程序从这些表达式收集循环
> 依赖并负责安排调用位置，EmitC 仅选择架构命名空间和模板，按序生成参数。

> 本文逐个介绍 `pd_op` 在 SPE（tile-compiler）上的 lowering 方式。每个算子各占一节，
> 给出**算子概况**（形状和语义变换）与**执行策略**（循环结构与 spine-kernel 调用伪代码）。
>
> 权威依据（落代码前回读源码核对行号，禁止凭印象）：
> - PIR 算子 → TileOp 的分派见 `src/paddle/cinn/hlir/spe/tile_op_strategy.cc`（`LowerOpMulti` / `LowerOp`）。
> - 各算子族的 lowering 见 `src/paddle/cinn/hlir/spe/nn.cc`、`eltwise.cc`、`transform.cc`。
> - 内核 ABI 与代码生成形式见同目录下的 `spe_kernel.md`。

整体算子的独立注册、分组、memref ABI 和 JIT 打包见[整体算子调用](operator_call.md)。
不带掩码的三输入 `pd_op.attention` 和 `pd_op.yolo_decode` 走该路径，不进入下述分块内核分派。

## 独立的规范化原语

`Erf`、`Sqrt`、`Log`、`Sin`、`Cos`、`Neg`、`Softplus`、`Pow`、`ReduceMean` 和 `ReduceSum` 的能力声明不依赖前端融合成功。
要求各维为静态正值、特征和输出类型匹配且为 FP16/FP32、输出秩为一至四（当前输入轴角色契约）。
标量 Pow 操作数沿用单元素存储和普通广播规则。
`Erf`/`Sqrt`/`Log`/`Sin`/`Cos`/`Neg`/`Softplus` 使用 `spe_unary_2d`。
按操作数顺序执行的 `Pow(base, exponent)` 使用 `spe_binary_2d` 和公共 `POW` 产物。
ORT 图导入后，后端检查拒绝整数指数以及不兼容的广播或输出形状。

在确定后端优化归属前，执行提供程序将外部不可观察且只有一个消费者的 `Log(Sigmoid(x))` 规范化为 `Neg -> Softplus -> Neg`。
该共用规则保留最终输出，只接受标准域内无属性且静态形状和 FP16/FP32 类型均相同的节点。
`pd_op.neg` 和 `pd_op.softplus` 复用普通一元访问、零暂存和 2D ABI 路径。
Softplus 只接受 ONNX 默认值（PIR 含相应属性时，beta 为 1，threshold 为 20），拒绝参数化变体。
Softplus 使用 `max(x,0) + log1p(exp(-abs(x)))`。Neg 和 Softplus 均可选标量或 RVV，沿用原有内核 ABI。

TileCompiler 的 `ResolveReduceMean` 适配器对 `ReduceMean` 和 `ReduceSum` 都保留以下准入要求。
各维为静态正值、秩 <=4、归约轴连续、输出非标量，且满足 ONNX 将轴作为输入的最低 opset 要求（`ReduceSum` 的 opset >= 13，`ReduceMean` 的 opset >= 18）。
现有图变换器可以提供折叠后的轴元数据。
共用导入流程通过 `ResolveReduction` 处理 Mean/Max/Sum 语义，直接读取不可变初始化器的实际字节。
Default 从不启用 SpineGraphTransformer。规范 PIR 使用 `axis` 和布尔属性 `keepdim`。
具体和符号推断也接受通用构造器生成的一阶整数 `pd_op.assign_value` 轴操作数。
缺少轴或轴为空时归约所有维度，若设置 `noop_with_empty_axes=1` 则导入 `pd_op.copy`。
共用推断保留逻辑零阶结果，无须后端专属的形状规则。Default 还可执行非连续轴和秩已知的动态维度，TileCompiler 的准入范围不变。

`pd_op.mean` 和 `pd_op.sum` 映射到现有的 `reduce_mean` / `reduce_sum` 访问接口。
输入归约轴保持完整读取，独立轴映射到输出分块，包括删除维度引起的变秩。
`eltwise.cc` 中的 `LowerMean` 先证明整个归约区间物理连续，再将其展平为一次内核归约。
`AcceptsSectionStorage` 在确定 Split/Concat 区段别名前应用相同条件。
带行距且未通过检查的归约区间由已有的 Bufferization 流程物化副本。
连续的尾部归约在 `[c,n]` 上选用 `spekernel_ext::spe_reduce_cn<T,T,op>`（`ReduceMean`/`ReduceSum`）。
其他归约在 `[n,c]` 上选用 `spe_reduce_nc<T,T,op>`，映射后的输出末轴物理连续时批量处理，跨步视图则逐元素循环。
两种布局都先传输出数量 `c`，再传归约长度 `n`。输入输出的字节偏移和行距取自绑定的存储视图。
多轴归约只累加一次，中间不做 FP16 舍入，无须分配暂存空间。

## 静态 Squeeze 和 Unsqueeze 视图

`Squeeze` 和 `Unsqueeze` 只有通过静态能力校验后才能进入 TileCompiler。
数据与结果须为导入器支持的相同 dtype，逻辑秩至多为四，各维长度为正，存储字节数必须能用 `int64` 表示。
声明的输出必须与 ONNX 轴语义完全一致。Squeeze 按输入秩、Unsqueeze 按输出秩规范化负轴。
重复轴、越界轴或 Squeeze 中长度不为一的轴均被拒绝。Squeeze 缺少轴或轴为空时移除所有单例维，Unsqueeze 必须提供轴属性。

轴作为输入时，`FoldShapeOpConstantAttrs` 必须已根据长度匹配的一维 INT64 常量初始化器生成 INTS 属性。
标量 INT64 初始化器无法提供所需的轴向量。ORT 图导入后，TileCompiler 检查会拒绝运行时轴或未解析的轴。
导入器移除已折叠的轴操作数并生成规范的 `axis` 属性。`ResolveShapeView` 为 TileCompiler 检查静态几何条件。
共用导入流程还接受符号长度，通过通用推断校验轴。
两个后端都为 BOOL 和其他受支持类型保留原生 Squeeze/Unsqueeze 及其轴角色传播，包括输入或输出为标量的情况。
物理存储由 Bufferization 流程和 `LowerFlatten` 处理。

<a id="native-constant-gather-import"></a>

## 原生常量索引 Gather 的导入

ONNX Gather 导入为单个已注册的 `pd_op.gather`，保留原数据、索引操作数和规范化的静态整数 `axis`。
导入时不生成 Slice/Squeeze/Concat 或输出 Reshape。
注意力模式匹配后，若能证明索引来自初始化器且 `index_is_scalar:true`，前端优化会将其变为同秩的单元素 Slice，再用 Reshape 移除选定的轴。
真正的单元素向量和多维索引保留原生形式。
参见[标量规范化](frontend_canonicalization.md#native-gather-logical-rank)。
算子模式为 `(Tensor x, Tensor index, int64_t axis=0,
bool index_is_scalar=false)`。
通用构造器也只生成两个张量操作数，用属性记录轴和标量元数据。

导入的标量索引为零阶且 `index_is_scalar=true`。该标记还能区分旧的标量载体与真正的单元素向量。
标记为真时要求索引存储为零阶或 `[1]`，输出形状不包含索引维。标记为假或缺省时保留所有索引维，原本零阶的索引自然没有可插入的维度。
绝不能根据元素数将形状为 `[1]` 或 `[1,1]` 的索引张量推断为标量。
结果形状始终为 `data[:axis] + logical_index_shape + data[axis+1:]`，dtype 与数据一致。
通用构造器委托静态 InferMeta，静态和符号推断共用显式的标量标记与轴校验。标记格式错误或标量底层存储几何不合法时直接失败，不按旧规则解释。

ONNX 准入仍要求常量 INT32/INT64 索引和各维为静态正值的数据与索引形状。
导入时必须确认索引确属初始化器，检查全部索引维度的乘积、数据字节数精确匹配且每个索引都在 `[-axis_extent, axis_extent)` 内。
标量计数为一。保留负索引、重复索引、原始初始化器 SSA 和数据，共享常量不改写。运行时索引、零长度和标量结果仍不在 ONNX 准入范围。
`ResolveGather` 还检查 dtype 匹配、字节大小、轴范围以及声明的 ONNX 输出形状是否精确匹配。

其余原生 Gather 在 lowering 时经 `SelectSpeGatherNs` 选择 ABI 相同的标量或 RVV `spekernel_ext::spe_gather` 条带内核。
选中的源轴在边界处完整读取，保留的源轴和逻辑索引轴显式映射到输出坐标。
现有 SPMD 调度器可切分任意独立输出轴，包括标量索引但输出较大的 Gather。
lowering 使用绑定视图的原点和元素步幅，串行遍历外层坐标，每次处理一个末轴条带，不假定稠密布局，也不二次划分工作线程。
逻辑标量索引移除对应轴，真正的 `[1]` 索引保留该轴。负索引经内核范围检查后规范化。旧的三操作数 pd-to-CINN 模式不处理此原生模式。
显式调用见[内核 ABI](spe_kernel.md#native-gather-stripe-abi)。

各线程的 Gather lowering 只合并经裁剪的输出区域中已证明连续的保留后缀。
索引不变且步幅为一的内核调用只检查一次索引就复制整个条带，其他调用保持逐元素语义。线程网格与九参数内核 ABI 不变。

## 操作数槽位调用契约

`OpTileInvocation` 将每个原始 PIR 操作数槽位保留为 `kTensor`、`kAttribute` 或 `kAbsent`，按结果顺序保留全部结果。
各张量槽位拥有独立的访问描述符，以 `access_id` 标识。两个槽位即使引用同一 SSA 值，仍是两次独立使用。
属性值从算子或定义它的已有常量读取。
`RequireTensorOperand`、`RequireOperandAccess` 和 `RequireOutput` 会拒绝缺失或错位的槽位。

`SpineLoweredOp::operand_argument_indices` 通过可选索引将原始槽位映射到运行时输入段。
`CompatibleInfo::RealOperandIndices` 复用已注册映射器的 ABI 顺序。
`RuntimeOperandIndices` 排除缺失操作数和 `pd_op.full` 元数据。
收集和准备查找均使用这些槽位，因此常量裁剪操作数不会使后续填充操作数错位，重复的 SSA 值也不会覆盖另一次使用。

`CompatibleInfo::IsMetadataOnlyOp` 是这些属性载体的共用分类判据。
组收集和 Bufferization 在创建可执行算子列表或为结果分配存储前排除它们。
Bufferization 的有序 `init_ops()` 列表还管理初始化生命周期区间，并供 `LowerInit` 使用。此时字面量视图参数已折叠为属性。
用作张量的每个 `pd_op.assign_value` 都在 `module_init` 中拥有存储，与其他张量一样要求各维长度为正。
单个值使用 `spe_fill_n`，显式列表使用 `spe_memcpy`。

`MakeOpTileInvocation` 只组装已绑定的视图，校验槽位、秩、dtype 和描述符标识。它不推断存储原点，也不证明符号覆盖范围。
尚未迁移的访问族保留明确的旧路径原因和空描述符，绝不人为构造恒等映射。
分派之前，绑定器必须证明 `TileStorageView::Validate` 成立，并证明每次访问在语义上有效的完整读取区域均在绑定的可用域内。

现在所有算子族都从唯一入口 `LowerOpMulti(invocation, ctx)` 调用 `LowerX(invocation, ctx)`，不再保留 `TileTensor` 适配器。
`TileStorageView::origin` 是已绑定基址指向的逻辑坐标。`ElemOffset` 减去视图自身原点并使用其显式步幅。
底层 Slice 偏移已由 Bufferization 应用，不能再次叠加。`TileLoweringContext` 携带调度和工作空间信息，不查询几何信息。

`VerifyBlockAccess` 使用绑定器针对同一算子、槽位、访问、存储及完整输出迭代区域给出的证明。
规范化块必须是 `MakeOutputAxisBlock` 从该迭代区域生成的子区域。
所需的符号保护条件必须能由覆盖证明和访问描述符的单调性推出，或由具有支配关系的运行时断言保证。仅凭标记或无关槽位的证明并不足够。
此接口不放宽 `MakeSpeCall` 的有序读写契约或任何内核 ABI。

## 分派总表

`LowerOpMulti` 保留所有结果，经映射表显式分派 `pd_op.split`、`pd_op.concat` 和 `pd_op.colsum_colscale_hp`。
单输出算子由 `LowerOp` 经统一映射表（显式条目与 `kPointwiseOps` 中的 `tile_elementwise` 算子）分派，类型化算子校验对应 PIR `TypeId`，遇到不支持的操作会抛出异常。

`src/core/pointwise_ops.h` 将 PIR 名称映射到数据操作数个数、轴传播、算子族及彼此独立的 Default、Tile 和原生 QDQ 候选集。
该表还提供 EmitC 的枚举名称和分派时使用的类型化操作码。执行提供程序的公共候选集保持独立。
描述符不能证明内核已注册、dtype 合法、量化编码安全或广播有效。例如 `pd_op.exp` 只走 Tile 一元路径。
Default 可以绑定量化 Sub 或 PRelu，而在二元算子中 Tile 只绑定 Add 和 Mul。
PRelu 仍按原有顺序将斜率广播到数据形状。

轴只沿主数据操作数传播。Clip 即使提供上下界，也只有一个主数据操作数。
Copy、Cast 和 Requantize 保留输入轴和各自独立的 lowering。
`pd_op.gelu_tanh` 是由 `pd_op.gelu` 的 `approximate` 属性选出的 lowering 标签。
逻辑和位运算共用广播几何，但枚举类型和内核各自独立。

| pd_op | 判断方式 | 内核调用序列 |
|---|---|---|
| `pd_op.tanh` / `sigmoid` / `relu` / `exp` / `swish` / `hard_sigmoid` / `hard_swish` / `gelu` / `abs` / `erf` / `sqrt` / `log` / `neg` / `softplus` / `sin` / `cos` | `FindPointwise` | `spekernel_ext::spe_unary_2d` |
| `pd_op.clip` | `FindPointwise`、dtype 和编码 | 非编码形式（全部 11 种数值类型，含 FP16 / FP32）统一走 `spe_clip_2d`，编码形式走 `spe_unary_2d_quantize` |
| `pd_op.logical_*` / `pd_op.bitwise_*` | `FindPointwise`、数据输入数 | 各自的 `spe_{logical,bitwise}_{unary,binary}_2d` |
| `pd_op.cast` | `op->name()` | `spekernel_ext::spe_cast_2d` |
| `pd_op.add` / `subtract` / `multiply` / `divide` / `pow` / `prelu` | `FindPointwise` | `spekernel_ext::spe_binary_2d` |
| `pd_op.conv2d_transpose_mmt4d` | `dyn_cast<Conv2dTransposeMmt4dOp>` | `spe_pack_v2` → `spe_mmt4d_v2` / `spe_mmt4d_quantize_v2` → `spe_col2im_2d_nc[_common]` → `spe_conv2d_transpose_finalize` |
| `pd_op.conv2d_transpose_mmt4d_pack_weight` | `dyn_cast<Conv2dTransposeMmt4dPackWeightOp>` | `spe_conv2d_transpose_mmt4d_pack_weight`（模块初始化） |
| `pd_op.conv2d_im2col_mmt4d` | `dyn_cast<Conv2dIm2colMmt4dOp>` | `spe_im2col_2d_nc` → `spe_pack_v2` → `spe_mmt4d_v2` / `spe_mmt4d_quantize_v2` |
| `pd_op.conv2d_im2col_mmt4d_with_binary` | `dyn_cast<Conv2dIm2colMmt4dWithBinaryOp>` | `spe_pack_v2`（1x1 点卷积直连）→ `spe_mmt4d_add_v2` / `spe_mmt4d_add_quantize_v2` |
| `pd_op.conv2d_expand_im2col_mmt4d` | `dyn_cast<Conv2dExpandIm2colMmt4dOp>` | `spe_im2col_pack_2d_v2`（融合 im2col 和打包）→ `spe_mmt4d_quantize_v2` |
| `pd_op.conv2d_direct` | `dyn_cast<Conv2dDirectOp>` | `spe_direct_conv2d_pack` → `spe_direct_conv2d_v2` |
| `pd_op.conv2d_dw` | `dyn_cast<Conv2dDwOp>` | `spe_memcpy2d`（权重块）→ 直接构造输入行表 → `spe_conv2d_dw_nc` |
| `pd_op.conv2d_dw_pack_weight` | `dyn_cast<Conv2dDwPackWeightOp>` | `spe_conv2d_dw_pack_weight` |
| `pd_op.conv2d_gdw` | `dyn_cast<Conv2dGdwOp>` | `spe_memcpy`（权重块）→ 直接构造输入行表 → `spe_conv2d_gdw_nc` |
| `pd_op.conv2d_gdw_pack_weight` | `dyn_cast<Conv2dGdwPackWeightOp>` | `spe_conv2d_gdw_pack_weight` |
| `pd_op.conv2d_mmt4d_pack_weight` | `dyn_cast<Conv2dMmt4dPackWeightOp>` | `spe_conv2d_mmt4d_pack_weight` |
| `pd_op.conv2d_direct_pack_weight` | `dyn_cast<Conv2dDirectPackWeightOp>` | `spe_direct_conv2d_pack_weight` |
| `pd_op.pool2d_avg`（窗口） | `dyn_cast<Pool2DAvgOp>` | 直接构造输入行表 → `spe_pool2d_avg_nc` |
| `pd_op.pool2d_max`（窗口） | `dyn_cast<Pool2DMaxOp>` | 直接构造输入行表 → `spe_pool2d_max_nc` |
| `pd_op.poolnd_global_avg` | `dyn_cast<PoolNdGlobalAvgOp>` | `spekernel_ext::spe_reduce_nc<..., ReduceMean>`（浮点 NHWC） |
| `pd_op.poolnd_global_max` | `dyn_cast<PoolNdGlobalMaxOp>` | `spekernel_ext::spe_reduce_nc<..., ReduceMax>`（NHWC） |
| `pd_op.se_module` | `dyn_cast<SEModuleOp>` | 扩展 GAP → `spe_mv_v2` → Activation0 → `spe_mv_v2` → Activation1 → 分块调用 `spe_binary_2d(MUL)` |
| `pd_op.matmul_mmt4d_pack_weight` | `dyn_cast<MatmulMmt4dPackWeightOp>` | `spe_pack_v2` |
| `pd_op.layer_norm` | `op->name()` | `spekernel_ext::spe_layernorm_nc` / `spe_layernorm_quantize_nc`（按各工作线程负责的完整归约行调用，见 [layer_norm 一节](#pd_oplayer_norm)） |
| `pd_op.gather` | `op->name()` | 原生逻辑标量或多维索引，边界输入的 SPMD 映射和 spe_gather 跨步输出复制 |
| `pd_op.matmul_mmt4d_constant` | `dyn_cast<MatmulMmt4dConstantOp>` | `spe_pack_v2`(A) → `spe_mmt4d_v2` / `spe_mmt4d_quantize_v2`（右操作数由 `module_init` 预打包） |
| `pd_op.matmul_mmt4d_constant_with_binary` | `dyn_cast<MatmulMmt4dConstantWithBinaryOp>` | `spe_pack_v2`(A) → `spe_mmt4d_add_v2` / `spe_mmt4d_add_quantize_v2`（带独立只读残差） |
| `pd_op.matmul_mmt4d` | `op->name()` | 每批次一次 `spe_pack_v2`(rhs) → 每个 M 块一次 `spe_pack_v2`(lhs) → 每个 N 块一次 `spe_mmt4d_v2` / `spe_mmt4d_quantize_v2` |
| `pd_op.split`（多输出） | `op->name()` | 零复制，计算体为空（各区段为源张量的偏移和步幅视图）。**导出为图输出的区段由前端复制算子处理**（见下文） |
| `pd_op.concat` | `op->name()` | 零复制，计算体为空（生产者写入侧使用偏移和步幅视图）。**绑定调用方端口的输入由前端复制算子处理**（见下文），其余不可重定向的输入仍要物化 |

> SpineGraph 导入时按 ONNX Pool 类型直接选择上表中的四类算子，动态维度不影响此分类。
> `SpineOpSpecializationPass` 只补充 `mb`/`nb` 和填充准备，保留类型及固定输入槽位。
> 窗口平均池化和最大池化使用 `_nc` 行表。普通和量化全局池化在 NHWC 下按行归约，在 NCHW 下沿尾轴归约。
> `pd_op.conv2d_dw` 的权重先由 `Conv2dDwPackWeightOp` 转置并分块成 `[NC,KH,KW,NB]`，
> `pd_op.conv2d_gdw` 的权重先由 `Conv2dGdwPackWeightOp` 转置并分块成 `[NC,KH,KW,M,NB]`，
> 再像 mmt4d 打包一样由 `PrepackHoist` 提升至 `pd_op.module_init`。

约定（贯穿全文）：
- `mb/nb/kb` 表示 mmt4d 分块。
  `K = kh*kw*ic`（卷积归约维），`kc = ceil(K/kb)`，`nc = ceil(oc/nb)`。
- 三个卷积算法算子均保存必需的 `output_channels` 属性。
  Build 只接受四阶（rank-4）NHWC/NCHW 输出形状且要求 C>0。
  分组过程中，结果张量类型保留完整逻辑维度，`output_channels` 显式记录算法契约。
  打包权重的 `nc*nb` 仅表示向上补齐后的存储容量，不能反推逻辑 OC。
  深度卷积还要求完整特征 C、`output_channels` 与打包后 `[KH,KW,C]` 中的 C 相等。
- 特化卷积算法算子使用固定五槽操作数 ABI，即 `feature / packed weight / bias / min / max`。
  当前只对实际有偏置的通用卷积做特化，`min/max` 槽位可为空。无偏置的通用卷积保持未特化，不进入这三类算法算子及其 lowering。
- **深度卷积和池化的 `mb` 表示输出 W 分块，`nb` 表示通道分块**。
  二者由 `DecideInnerTileNC` 决定，`nb = vlen/元素位宽`，`mb` 固定为 8，与 mmt4d 的 mb/nb/kb 语义不同。
- 运行时参数（几何、偏移、步幅、后处理值）全部由 lowering 以显式表达式装配至 `ir::Call` 的 `reads`。
  数组使用 `MakeSpeArray`，后处理使用不可变链。
  `spe.*` 属性只保留选择器和模板元数据（dtype、block、kernel_shape、epilogue_type）。
  代码生成仅选择命名空间和模板并按序生成参数，不判断策略，也不重建任何运行时参数。
- mmt4d 和归约的偏移与步幅以**字节**为单位，NC 窗口内核（深度卷积和池化）的步幅以**元素**为单位（内核内做 `T*` 指针运算）。
  代码生成的相应分支分别按各自的单位生成参数。

---

## 前端导入与 HardSwish 结构融合

`SpineGraphImporter` 将 ONNX `HardSigmoid` / `HardSwish` / `Cast` 分别导入为 `pd_op.hard_sigmoid` / `pd_op.hard_swish` / `pd_op.cast`。
属性在方言边界完成规范化。

- `HardSigmoid.alpha/beta` → `slope/offset`；属性缺失时物化 ONNX 默认值 `0.2/0.5`。
- `Cast.to` → `DataTypeAttribute dtype`；目标类型取已校验的输出张量元素类型，避免重复维护 ONNX dtype 枚举表。
- `HardSwish` 无属性。

导入前按实际可用的内核组合过滤后端能力。
HardSigmoid/HardSwish 只声明同类型 f16/f32，Cast 只声明已注册的 `f32/f16/u8/s32/s64` 精确输入输出组合，避免不受支持的 dtype 进入区域后才在 lowering 时失败。

`RunPassesFrontendCommon` 在通用流程（形状、QDQ、常量折叠和转置简化）之后、恒等清理与 DCE 之前插入 `ExternalPortCopyPass`。
**原子视图算子（`pd_op.concat` / `pd_op.split`）只与内部可重定向的缓冲区共享存储**。
凡是绑定调用方端口（图输入或图输出）的 concat 操作数和 split 结果，都在对应边上物化一个显式的 `pd_op.copy`，视图算子自身保持纯别名。
详见下文 split/concat 一节的“调用方端口适配”。

`RunPassesFrontendCommon` 复用 `SwishFusionPass` 同时处理以下两种模式。
Mul 的两个输入顺序均可，激活输出允许经过一次 QDQ 往返。

```text
x * Sigmoid(x)                         -> Swish(x)
x * HardSigmoid(x, slope=1/6, off=.5) -> HardSwish(x)
```

第二条仅在 `slope≈1/6 && offset≈0.5` 时成立。
ONNX HardSigmoid 默认值 `slope=0.2` 与 HardSwish 不等价，不得融合。
替换通过统一的图输出重定向完成，激活或 QDQ 仍有其他消费者时保留原节点。

---

## pd_op.conv2d_expand_im2col_mmt4d

### 算子概况

```
input  X    [N, H', W', 4]      pd_op.permute_expand_single_axis 的产物：已 NCHW→NHWC、已做空间
                                padding、通道已按 channel_align=4 补齐（补 input zero point）
input  Wp   [nc, kc, nb, kb]    已 pack 的权重；K = kh * kw_expand * 4（零扩展后的归约域）
input  B    [oc]                bias（f32）
input  Pad  [ic]                尾部填充值（operand 5）
output Y    [N, OH, OW, OC]

K = kh * kw_expand * 4, kc = ceil(K/kb)
```

`kernel_size` 存储**扩展后**的 `[kh, kw_expand]`（3x3→4、7x7→8，6x6 在 K1 保持 6，在 K3 扩展为 8）。
`paddings` 恒为 0，填充由生产者负责，lowering 会对此断言。
输入已补齐到 `padded_w >= (OW-1)*stride_w + kw_expand`（允许存在步长造成的未使用尾列），因此对补齐输入和扩展卷积核应用普通输出尺寸公式，恰好得到真实卷积输出，调度的几何推导成立。
动态宽度重新推导时，右侧填充不能小于当次逻辑右侧填充，不得用负填充裁剪输入尾列。

### 调度契约

循环嵌套只有 `[n, oh]`，**W 和 C 从不切分**。
融合打包每次写一整条对齐的输出行，`output_shape[1]` 是解码行序号的除数。
`oh` 是唯一的宏步轴，一次覆盖若干输出行（M = 行数 × OW）。没有 `ocb` 循环就没有更小的重复切片，因此权重不按块暂存。
放得下时在全部循环之外用 memcpy 将整份权重复制到 TCM，否则计算时直接从 DDR 读取。

生产者已完成空间填充，lowering 将 `spe_im2col_pack_2d` 的 `pad_left`、`pad_right`、`pad_top` 和 `pad_bottom` 均设为 0。
尾块仍需填充值，`pad_raw` 传入 `module_init` 结果缓冲区的真实地址。

## pd_op.conv2d_im2col_mmt4d

### 算子概况

```
input  X    [N, H, W, C]   （NHWC）或 [N, C, H, W]（NCHW，data_format 决定）
input  Wp   [g, nc, kc, nb, kb] 或 [g, nc, kc, kb, nb]（perm_inner）  已 pack 的权重（PrepackHoist 在 module_init 里 pack 好）
input  B    [oc]                bias（specialized 路径固定存在）
input  Pad  [ic]                窗口填充值（逐输入通道；operand 5。specialization 物化全图共享的
                                dtype 级 [max_ic] 零向量（单值 pd_op.assign_value），PrepackHoist 搬进
                                module_init：init 函数 alloc 输出 buffer 并用一条 spe_fill_n 填零，
                                forward 的 pad 槽引用该 init result、kernel 读真实 buffer 指针。
                                Stage-2 的 int8 路径使用 F_zp 填充，参见 qdq_representation.md。
                                填充范围由 paddings 属性指定）
output Y    [N, OH, OW, OC]

K = kh*kw*ic, kc = ceil(K/kb), nc = ceil(oc/nb)   （grouped 时 ic = IC/group、ocg = OC/group，见 §grouped conv）
block = {mb, nb, kb}（读自 Conv2dIm2colMmt4dOp 的 mb()/nb()/kb()）
perm_inner（读自 op 的 perm_inner()，DecideInnerTileMMT4D 产出）
epilogue 普通路径为 bias+clip=136（INT8 REQUANT=140），IME2 HP 路径为 bias+clip=192（INT8 HP_REQUANT=224）。
```

特化阶段决定完整的后处理掩码并选择匹配的分块，lowering 将两者原样传递。
选择规则、半精度参数准备及逐组字节步幅见 [HP 后处理契约](qdq_representation.md#dense-hp-epilogue-contract)。

权重已在 `pd_op.conv2d_mmt4d_pack_weight`（module_init）中打包为 `[nc,kc,nb,kb]`（启用 `perm_inner` 时为 `[nc,kc,kb,nb]`），卷积体内**不重复打包权重**。
偏置、ReLU 和 Clip 等后处理**融合进 mmt4d 调用**，不单独生成逐元素操作。
独立的 `pd_op.relu`/`pd_op.clip` 由 `SpineEpilogueFusionPass` 折叠进 min/max 槽位。
ReLU 的 0 边界与特化阶段解析激活函数得到的常量边界均为单值 `pd_op.assign_value`，与填充向量共用初始化路径。
Clip 的运行时初始化器边界按原值填入。
lowering 对非空 min/max 槽位一律用 `Load(tensor,0)` 在运行时读取，前向执行不再做常量折叠。

局部 `EpilogueSlots` 表允许浮点 Direct2D、Conv2D MMT4D 和常量 MatMul 融合 ReLU。
Clip 融合覆盖 Conv1D/2D/3D MMT4D、扩展 Conv2D、Direct1D/2D 和深度 Conv2D。
两种模式都要求生产者结果私有，并在激活处重建，保留全部算法属性、输入准备边和原生产者来源信息。ReLU 提供零下界。激活结果的每一处导出都跟随替换。
INT8 生产者可以吸收五槽编码的 Clip 或私有 `Conv -> DQ -> Clip -> Q` 形式。
边界必须为编译期标量，Conv 输出、Clip 输入和 Clip 输出必须具有相同的逐张量 F32 缩放因子和 I8 零点。
带类型的准备 DAG 提供原始编码，包括 HP。已准备的列缩放因子和缺省的 HP 输出零点槽位不能代替该编码。中间结果共享或导出时不融合。

每个实数边界先按 `saturate_i8(round_to_nearest_even(bound * (1 / Out_scale)) + Out_zp)` 转换，倒数运算使用 F32，再写入现有的 F32 标量 min/max 槽位。
连续裁剪按执行顺序复合，即使区间不相交也不取交集。上下界颠倒时统一为上界值。量化 Clip 遇到动态边界或编码变化时保留显式操作。
若无须与先前裁剪复合，也不会丢失仅由属性指定的边界，浮点 Clip 可传递单侧或双侧运行时张量边界。非法常量绝不转为运行时边界。
INT8 lowering 将编码值域的边界加载至 `MinMaxClip.min_value/max_value`，省略时使用 -128/127。
激活融合不改变准备、缩放、校正和调度。


`perm_inner=true` 时（fp32 RVV `mb=8/nb=32/kb=8` 或 K1 `mb=8/nb=16/kb=8`），右操作数的内部块从 `[nb,kb]` 转置为 `[kb,nb]`（`Tile2D_T<nb,kb>`），所有 mmt4d 路径已全面统一为 v2 内核 **`spe_mmt4d_v2`** / **`spe_mmt4d_quantize_v2`**（融合残差相加走 **`spe_mmt4d_add_v2`** / **`spe_mmt4d_add_quantize_v2`**），打包走 **`spe_pack_v2`** / **`spe_im2col_pack_2d_v2`**。
`DecideInnerTileMMT4D` 是 `mb/nb/kb`、打包置换和 `InnerTile.hp_epilogue` 的唯一决策点。
普通和扩展卷积都使用打包或扩展前的原始卷积输入通道数。
对于 INT8，特化阶段还按照与 Default 共用的数值策略，使用原始逐组滤波器的归约维 K 证明每个常量再量化缩放因子安全。
常量 INT8 再量化 MatMul 按原始逻辑 K 和 N（考虑 `transB`）进行相同证明，不受卷积通道数限制。
决策先取得显式证明，再选择 HP 及其 M 块。没有证明时采用普通精度。特化阶段只物化决策，不覆盖分块或后处理。
参见 [HP 准入契约](qdq_representation.md#dense-hp-epilogue-contract)。
浮点或运行时 RHS 的 MatMul 及实数输出的 DEQUANT 保留现有后处理。直接卷积和深度卷积各自独立判断能力。
扩展卷积遵循相同的目标分块规则，不在窄向量目标上强制使用宽向量块。
K1/X100 使用 8x16x8，K3 使用 16x32x16 或符合条件的 HP 32x32x16。
C4 扩展后的卷积核宽度按 KB/4 对齐，因此 K1 上的 6x6 保持 6x6，K3 则使用 6x8。
窄向量融合打包导出 3x4、6x6、7x8 的标量与 RVV 实现。
RVV 3x4 和 6x6 使用运行时 VL，RVV 7x8 使用 VLEN256。
窄向量矩阵在自身的 8x16x8 块上导出 IME1 REQUANT 和 FP16/FP32 DEQUANT。

准备之前，决策会对照实际分派使用的产物检查选定分块、内部顺序、输出 dtype 和后处理。Conv 与 MatMul 分别使用各自的权重打包契约。
ConvTranspose 检查自身的权重打包和采用 NONE 后处理的采样点矩阵。加速路径依据目标架构和设备套件能力选择。
若选择器返回标量命名空间，矩阵和打包检查会查询对应的标量工厂。HP 组合不可用时，分块和后处理一同回退到普通方案。

`InnerTile.perm_inner` 先物化为算子属性，再由 lowering 选择内核名，最终由代码生成器拼出模板名。

### 执行策略

```text
input storage X, packed Wp, bias B; output TileOutput Y
for each nonnegative output ordinal selected by the frozen loop schedule:
    block = MakeOutputAxisBlock for Y.iteration_region on each axis
    n_start = block's logical output C begin
    window = NormalizeWindow2D(X, feature_access, block, fixed N/C, input H/W axes)
    VerifyBlockAccess(invocation, feature_slot, access_id, window)
    im2col(base=window.base, o_start={0,0}, size=active H/W,
           pad={window.valid_h_begin,window.valid_w_begin}, input element strides)
    pack initialized im2col rows into the existing blocked A layout
    mmt4d reads the logical weight/bias block selected by n_start
          and writes Y.storage at block's absolute logical point
```

以上为调用顺序，完整 ABI 参数和元素或字节单位以 [SPE 内核说明](spe_kernel.md) 为准。
物化窗口与 1x1 直接打包的既有容量、连续性及冻结调度限制继续保留。

- 中间值 `temp_im2col[mb,K]`（仅非 `1x1 s1 p0` 几何分配与计入静态 Level-B 预算；`1x1 s1 p0` 走直接打包路径，不分配 `temp_im2col`）和 `temp_pack[1,kc,mb,kb]` 是组内暂存区（`MakeTempTensor` 按源算子地址后缀命名，避免同一区域内两个卷积重名），块内偏移为 0。
- im2col 的全部 11/17 个运行时参数由 lowering 显式装配进 `reads`。
  `i_size`/`i_stride`/`o_start`/`o_size` 为 `MakeSpeArray` 数组值，`i_stride` = `{in_ih_stride, in_iw_stride}`，以元素为单位。
  固定几何 ABI 要求膨胀率为一，且产物清单中有 `IsSpeIm2col2dNcSpecialized(dtype, kh, kw, sh, sw)` 报告的显式实例。
  否则 lowering 选择 `spe_im2col_2d_nc_common`，并将 `kh/kw/sh/sw/dh/dw` 作为运行时参数传入。
  仅回退到标量命名空间不足以证明模板符号存在。
  `data_col` 保持为连续的局部 `[oh*ow, kh*kw*group_channels]` 缓冲区。
- A 矩阵（左操作数）打包恒为 `perm_inner=perm_outer=false`（`[mb,kb]` 行主序），**不随 perm_inner 变化**，仅转置右操作数（权重）的内部块布局。
- `n_start` 和打包权重块、偏置的选择使用全局逻辑 C。
  输出基址的 C 使用 `logical_c - Y.storage.origin[C]`，输出行步幅来自实际缓冲区视图，默认值只取静态物理形状。
  逻辑 `output_channels` 绝不能充当各条带暂存区的回退步幅。
  **分组卷积例外**，权重块索引与 `n_start`（后处理的逐通道向量）改用组内局部坐标，见下文分组卷积一节。

---

## pd_op.conv2d_direct

在权重准备前，`QueryDirectConvCapability` 核对目标、几何、数据类型和打包能力，`PreferDirectConv2d` 选择普通卷积算法。Expand、DW 和 GDW 仍优先。Direct2D 要求膨胀率为 1，K3 的 FP16 输入仍只支持 3x3 S1/S2、m16n32k8。

INT8 输入使用下表。IC、OC 是每组的逻辑通道数，即 OIHW 权重的 I 和 O / group。REQUANT INT8 和 DEQUANT FP16/FP32 共用条件。

| 几何 | K1 / IME1（m8n16k8） | K3 / IME2（m16n32k16） |
|---|---|---|
| 3x3 S1/S2 | 沿用原策略 | 沿用原策略 |
| 5x5 S1 | IC ≥ 4 且（OC < 128 或 IC ≥ 32） | IC ≥ 4 且（OC < 128 或 IC ≥ 32） |
| 7x7 S2 | IC > 32 | IC ≥ 4，无额外上限 |

不按输出面积或线程数筛选。常规的左填充约束和单核 TCM 逐组特征驻留下限仍然生效。通道条件不满足时，计算与权重准备都使用普通 Im2col MMT4D 路径。
显式选择普通后处理，输出偏移和行距按输出存储宽度计算，与 INT8 输入无关。量化产物查找会校验分块、几何、输出和后处理的完整组合。
只有权重和特征打包均可用时才选择 Direct。Direct 候选不可用时，普通 MMT4D 路径仍可参与选择。

共用 Stage2 还定义了使用 NWC/NCW 三阶激活的 `pd_op.conv1d_direct`，以及生成 `[G,NC,KC,KW,NB,KB]` 的 `pd_op.conv1d_direct_pack_weight`。
K1 INT8（KW3/5/7/11、D1）和 K3 INT8（`KW ∈ {3, 5, 7, 11}`、`D ∈ [1, 16]`）均支持 REQUANT INT8 与 DEQUANT FP32/FP16，统一复用 `spe_direct_conv2d_quantize_v2` 的 `1xKW` ABI，并按膨胀余数逐组调用 `spe_pack_v2` / `spe_pack_slide_v2` 打包特征；单输入通道分组卷积优先使用符合条件的 DW/GDW 内核，其余情况按常规条件选择 Direct1D 或 MMT4D。静态输出宽为 1 或 KW 不在固定集合内时，在权重准备前改走普通算法。Direct1D 由 Default 执行。
Default 有按宽度处理的消费者。
与一维 MMT4D 一样，TileCompiler 下游仍不支持一维调度和 lowering，必须在不支持算子的边界报错，不能将其解释为四阶算子。

DirectConv 可以从 DDR 读取打包后的 RHS，将其复制到块内 TCM，也可以使用已准备的 TCM 存储。
局部暂存与宏步长联合选择，冻结在 `staged_read_operands` 中，不作为 lowering 的回退方式。
DDR 路径只在绑定的操作数原点上叠加一次 `ConvGroupWeightBlock` 的全局打包块偏移。
局部块复制使用零偏移，整体暂存或准备的权重保留原有组内局部寻址。

直接卷积既接受 DDR 特征边界，也接受组内 halo 暂存区。打包输入通过原操作数访问和输出逻辑块调用 `NormalizeWindow2D`。
批次和通道选择已验证的基点，请求窗口起点和语义边界适配现有打包 ABI。非物化打包依赖 N/H/W，物化的单批次窗口没有运行时 N 依赖。

Direct 的 H/W halo 均由窗口基址携带。
循环变量保持非负序号，实际起点为 `window_start + ordinal * macro_step`，因此带 H 方向 halo 时仍可选择多行打包。
尾块长度按尚未偏移的序号截断。声明层与 lowering 共用该坐标约定。

直接卷积与 im2col 族共用同一通道坐标契约。
特征先由 `spe_direct_conv2d_pack` 生成 `[kc,mb,kb]` 滑动块，再由 `spe_direct_conv2d_v2` 读取打包的 `[nc,kc,kh,kw,nb,kb]` 权重。
每个输出 C 块按下式寻址。

```
c_block  = MakeOutputAxisBlock(Y.iteration_region.axes[C], ocb, nb)
c_global = c_block.logical_begin
c_phys   = c_global - Y.storage.origin[C]
n        = min(c_block.active_count, output_channels-c_global)

weight block / bias / kernel n_start = c_global
output pointer C                     = c_phys
output strides                       = buffer strides, else physical output shape C
```

因此通道在前的第二个条带会读取第二个全局权重块和偏置块，但仍从该条带暂存区的物理 C=0 写起。
`nc*nb` 仍只表示补齐后的打包容量，不能代表逻辑 OC。

---

## 分组卷积（`group > 1` 的 `pd_op.conv2d_im2col_mmt4d` / `pd_op.conv2d_direct`）

### 模型

分组卷积由 `group` 个**互相独立**的卷积问题共享一个输入张量和一个输出张量。
第 g 组读输入通道 `[g*icg, (g+1)*icg)`，写输出通道 `[g*ocg, (g+1)*ocg)`（`icg = IC/group`、`ocg = OC/group`，ONNX 权重为 `[OC, IC/group, kh, kw]`）。
这项划分只在 `hlir/spe/conv_group.h` **一处实现**。
其导出的逐组几何信息供三处使用，即权重打包（`transform.cc`，打包布局增加前导 `g` 轴）、两个卷积的 lowering（`nn.cc`）以及 TCM 预算和调度信息（`spmd_temp_buffer_interface.cc` / `spine_loop_schedule_analysis.cc`）。

### 两条规则

**规则 1（分块对齐）**。
凡包含分组卷积的融合组，C 轴分块的**对齐量**取 `lcm(原有 nb 对齐, 每个 grouped 成员的 ocg)`（`spine_group_cluster_pass.cc::GroupChannelTileAlignment` + `GroupChannelExtent`）。
每个 C 分块（含末块）都覆盖**整数个**卷积组，`OC` 与 `nominal` 均为每个成员 `ocg` 的倍数。
多个分组卷积成员的对齐量取**最小公倍数**，无须彼此相等。分块的 C 窗口只需对每个成员都覆盖整数个组，各成员在自己的分组循环中按自身组数执行。
这是融合组级的约束，须对**每个成员**一致。
分块是融合组输出上的矩形，若成员各自按自身 `group` 属性分块，消费者的读窗可能超出生产者核心区，从而被 `spine_group_window_plan.cc` 的 `kIncompatibleTileOwnership` 拒绝。
只有空间轴可额外生成 halo，全通道归约构成切分边界。

**规则 2（按组循环）**。分块的工作线程归属由 `grid × parallel_loop_size` 决定。
该预算可能**小于**组数（单线程一次执行只有一个分块），因此一个分块可覆盖多个组。
lowering 中用一层循环处理分组（`LowerConv2dIm2colMmt4d` / `LowerConv2dDirect` 的 `emit_group`），每次迭代都构成独立完整的卷积问题，拥有各自的窗口、权重块、后处理向量和输出切片。
循环变量通过 `DeclareTileOutputOrdinal` 声明边界，使用与调度轴相同的验证机制。
组坐标会进入分块谓词，未验证的块坐标无法通过证明。

调度器、声明器、冻结决策、SPMD 网格、窗口和融合分析都只看到输出通道数为 ocg 的普通卷积，**无须感知分组**。
声明器接收的 C 长度（`extent[c_axis]`）替换为 `ocg`，其余不变。

### 逐组声明调度问题

分块的 C 窗口可能跨多个组，但**每个声明器都只声明单组问题**。
`loop_schedule_declare.cc` 中的 `ProblemChannelExtent(tile_extent, ax.c, GroupProblemChannels(op))` 将 C 长度限制为 `ocg`，N 块数 `nc`、N 宏步长和整份权重的驻留容量规则因而都按单组计算。
将此操作集中在声明器内部，是因为搜索侧的 `NominalExtent(plan)` 和 lowering 侧提供的都是同一分块长度。
两侧只在此处限制一次才能保持一致，否则回放已记录决策时双方使用的约束不等式会不同。

**逐通道后处理向量的暂存成本**也按同一规则计算。
- 偏置补齐（`BiasPadBytes`）按 `ocg` 计算，不能按 `OC` 计算。
  实际模型中可能 `OC % nb == 0` 但 `ocg % nb != 0`，按 `OC` 计算会**声明无须暂存**，而 lowering 仍需暂存。
  结果是分配了补齐缓冲区却从未填充，导致读取未初始化的共享内存。
- int8 缩放因子的补齐（`DeclareDenseSchedule` 的 `problem_channels`）同样按 `ocg` 计算。

### 逐组寻址（lowering）

组索引是循环内局部表达式 `g = tile_c_begin / ocg`。
`group == 1` 时恒为 0，因此不会把普通卷积的通道**条带**（C 轴的分块位移）误认为分组。

| 量 | 表达式 | `group == 1` 时 |
|---|---|---|
| 问题输出通道 | `ocg` | `OC` |
| 问题输入通道 / `K` | `icg` / `kh*kw*icg` | `IC` / `kh*kw*IC` |
| 打包权重块索引 | `g*nc + (c % ocg)/nb`（`nc = ceil(ocg/nb)`） | `c/nb` |
| 特征窗口通道原点 | `g*icg` 元素（`NormalizeInvocationWindow` 的 `channel_offset`） | 0 |
| 整份权重在 TCM 的暂存块偏移 | `(c % ocg)/nb`（该缓冲区只存放当前组） | `c/nb` |
| 后处理 `n_start` | `c - g*ocg` | `c` |
| 偏置或缩放因子基址 | `+ g*ocg` 元素（逐通道稠密存储，内核按组内 `n_start` 索引） | 原基址 |
| 校正量（col_sum）基址 | `+ g*nc*nb` 元素（分块存储，`[g*nc, nb]`） | 原基址 |

实现位于 `src/paddle/cinn/hlir/spe/conv_group.h`。
`ConvGroupProblemChannels(op)` 是将 `group` 和 `output_channels` 两个属性转换为 `ocg` 的**唯一**入口，声明器、预算和 lowering 均从这里取值。
`ConvGroupWeightBlock` / `ConvGroupBlockBegin` / `ConvGroupFeatureOffset` / `ConvGroupLocalChannel` 对应上表中的表达式。

`g` = 分块的起始组号 + 组循环变量（循环内局部值），`c` = 当前块的全局输出通道起点。
偏置和缩放因子稠密存储，校正量分块存储，因此在 `nb ∤ ocg` 时两者的组偏移**不同**。

- `nb ∤ ocg` 时 `g*nc + (c % ocg)/nb` 与 `c/nb` **不等**，所以权重块索引必须显式构造，
  不能沿用 `c/nb`。
- 偏置与量化缩放因子在 `ocg % nb != 0` 时**逐组补齐**，缓冲区长度为 `ceil(ocg/nb)*nb`，源指针偏移为 `+g*ocg`。
  按内核 ABI，mmt4d 后处理每块读满 nb 个偏置，跨组会读到相邻组或越过张量末尾。
  直接卷积按 `valid_n` 读取，两类实现仍采用相同的补齐规则。
- **分组卷积不参与常量预备**（`ConvPrepareCandidates` 返回空）。
  预先准备的权重是完整打包张量，偏置是完整逐通道向量，与声明器按**单组**计价的粒度不一致。
  代价是每个分块在自身计算体内暂存当前组的权重，使 `weight_full_fits` 与暂存布局一致。

### 违反即报错的约束

- 特化要求 `input_shape[C] == filter_shape[1] * group`，否则报告导入格式错误。
- 算子 Build 要求 `OC % group == 0`，`ic_expand != 0` 时还要求 `group == 1`（扩展融合打包只适用于 group-1 算法）。
- lowering 时，分组卷积不得出现 `weight_prepared` / `bias_prepared`。

---

## pd_op.conv2d_dw

### 算子概况

```
input  X    [N, ih, iw, cin]   （NHWC）
input  Wp   [nc, kh, kw, nb]   已 pack（转置+分块）的 weight（Conv2dDwPackWeightOp 产出 [NC,KH,KW,NB]）
input  B    [cin]              bias（specialized 路径固定存在）
input  Pad  [cin]              逐通道填充值（operand 5），INT8 按输入零点填充，nullptr 表示存储值 0
output Y    [N, oh, ow, cin]   （group == cin == cout）

block = {mb, nb}（DecideInnerTileDepthwise 产出，mb = 8，从 Conv2dDwOp 的 mb()/nb() 读取）
epilogue = ADD_BIAS_MINMAXCLIP (float) or ADD_BIAS_MINMAXCLIP_REQUANT (INT8)
```

`DecideInnerTileDepthwise` 在 RVV 上从 NB16 开始，依次考虑 NB32、NB64 和 NB128。
升档要求下一档不超过 `min(128, 2 * VLEN_bits / element_bits)`，且 `cin` 超过当前档与下一档的中点。
例如 VLEN256 允许 FP32 选择 NB16，FP16 选择 NB16/32。
无 RVV 的目标在通道数不超过 48 时选择 NB32，超过时选择 NB64。
特化阶段先检查权重打包、目标 LMUL 容量及固定或运行时几何计算实例，再将同一 `nb` 传给权重打包和 `Conv2dDwOp`。
ColSum 与通道循环准备从打包布局推导形状和步幅。池化使用自身的 NC 策略。
深度卷积的四个档位均为 FP32、FP16 和有符号 INT8 注册 7x7/s1/d1 实例。

`group == cin == cout` 时，每个输出通道从**同一**输入通道的 `kh*kw` 窗口聚集读取，无跨通道归约。
对 NWC 布局的一维深度卷积（`pd_op.conv1d`，`group > 1` 且 `cin == cout == group`、非 real-output INT8），Stage2 特化也会将其沿 `axis=1` 升维为零拷贝视图 `pd_op.unsqueeze -> pd_op.conv2d_dw(kh=1, kw=K, sh=1, sw=S, dh=1, dw=D, pads=[0,p0,0,p1]) -> pd_op.squeeze`，权重直接由 `pd_op.conv2d_dw_pack_weight` 从 `[C,1,K]` 打包为 `[NC,1,K,NB]` 并记录四维 `logical_weight_shape=[C,1,1,K]`，从而复用 `1xK` 深度卷积内核与 RVV 滑窗快路径。
权重在 `pd_op.conv2d_dw_pack_weight`（module_init）中由 `[ic,kh,kw]` 转置为分块的 `[nc,kh,kw,nb]`（`nc = ceil(ic/nb)`，尾块补零），卷积体内**不重复转置**。
输入聚集与输出写入的坐标空间通过 `ih_stride/iw_stride` 和 `oh_stride/ow_stride` **彻底解耦**，避免在输入完整、输出分块的错位场景（efficientnet）中读错区段。

### 执行策略

```
input X[N, ih, iw, cin], Wp[nc, kh, kw, nb], B[cin]
output Y[N, oh, ow, cin]

# 轴模式与 im2col conv 对齐（n/oh/wi/ocb）：oh 基块 1、宏步可折到整窗（多行调用）；
#   wi 基块 mb、宏步可折到整行；ocb 基块 nb、宏步钉死 1（RVV 快路径 SetVl(cin)<=nb 的
#   ABI 规则）但可 interchange 外提。冻结的 halo 宏步资格保持原约束；
#   逻辑 halo 起点属于 output interval，不属于 ordinal。
for n   in [0, n_ext):
  for oh in [0, ceil(h_ext / h_tile)):       # H 宏步（基块 1）
    for wi in [0, ceil(w_ext / m_tile)):      # W 宏步（基块 mb）
      for ocb in [0, ceil(cin_ext / nb)):     # channel block（固定 nb）
        h_block = MakeOutputAxisBlock(Y.iteration_region.axes[H], oh, h_tile)
        w_block = MakeOutputAxisBlock(Y.iteration_region.axes[W], wi, m_tile)
        c_block = MakeOutputAxisBlock(Y.iteration_region.axes[C], ocb, nb)
        oh_base = h_block.logical_begin
        ch_global = c_block.logical_begin
        h_count = h_block.active_count
        w_count = w_block.active_count
        c_count = min(c_block.active_count, output_channels-ch_global)

        # weight 驻留三态（声明器 weight_full_fits 容量规则的单一出处）：
        #   prepared —— group_prepare 每 worker 一次整份 [NC,KH,KW,NB] + [cin] bias
        #               （dwconv kernel 只读本块 cin 个 bias，无 mmt4d 家族的
        #               nb 宽读，prepared bias 无需补零布局）；
        #   per-block —— 循环体内 spe_memcpy 拷当前块（deps {ocb}，ocb 外提后
        #               每 tile body 一次；拷整块 padded [KH,KW,NB] 平面，尾块
        #               c_count < nb 原样 verbatim——kernel weight ABI 即此布局）。
        #   （whole 未 prepared 的整体 staging 分支与 conv 家族同构，防御性保留。）
        weight_ptr = prepared ? (prepared_buf + (ch_global/nb)*KH*KW*NB)
                              : weight_tmp       # per-block 块内偏移 0

        # ---- 两类 FeatureSource 都直接构造输入行表 ----
        # kDdr（group boundary）与 kTcmScratch（group-local producer）均在原输入上
        #   构造行表：零 feature copy、零 feature temp、零 staging variant。
        # FeatureSource 只校验输入 residency 与 search stamped topology 一致；
        #   窗口语义（null 行 / 有效列范围）由图像位置推导。
        # 行表长度 = (h_tile-1)*sh + (kh-1)*dh + 1：一个指针指一行 [W, C] 输入，
        #   **可超过 kernel h**（kernel 按 input_rows[ohi*sh + khi*dh] 索引，
        #   多行调用与历史 oh==1 调用同一 ABI）。
        valid_w_begin/end = NormalizeWindow2D 给出的 requested-frame 语义有效列范围
        input_rows[i] = valid_row && valid_w_begin < valid_w_end ? (行 i 的 valid_w_begin 列指针) : nullptr
        pad_ptr = Pad ? Pad + ch_global : nullptr

        # v2 行表 ABI 共 14 个参数
        n_point = MakeOutputAxisBlock(Y.iteration_region.axes[N], n, 1).logical_begin
        out_base = Y.storage.ElemOffset({n_point, oh_base, w_block.logical_begin, ch_global})
        spe_conv2d_dw_nc<nb, kh, kw, sh, sw, dh, dw, epilogue>(
            input_rows, weight_ptr, Y + out_base,
            (h_tile-1)*sh+(kh-1)*dh+1, valid_w_begin, valid_w_end,
            iw_stride, c_count, h_count, w_count, oh_stride, ow_stride, epilogue_ptr, pad_ptr)
```

- 权重有三种驻留状态。按块暂存时通过 `spe_memcpy`（标量，字节单位）一次复制。
  打包后 `[NC,KH,KW,NB]` 的通道块（第 `ch_global/nb` 块）是连续的 `[KH,KW,NB]` 平面，需**整块原样**复制到 `[KH*KW, NB]` 暂存区。
  内核的权重 ABI 规定采用该补齐布局，采样点步长为 NB，每个采样点只读前 cin 个通道。
  按 c_count 截断字节数会打乱尾块的采样点交错布局。预先准备时，整份常量集（权重与偏置）在 group_prepare 段每线程搬运一次。
  计算时以 `prepared_buf + (ch_global/nb)*KH*KW*NB` 按全局通道块寻址，与卷积族 RHS 偏移规则一致。
  后处理的偏置基址切换到已准备的缓冲区，`bias + ch_global` 结构不变。
- 深度卷积的完整 C 取特征的 `logical_domain.axes[C].size`，并与 `output_channels` 及打包权重的 `NC/KH/KW/NB` 交叉校验。
  全局 C 用于选择权重、偏置并在张量末尾截断。输出使用自身的物理偏移和步幅。输入按描述符映射逻辑点，再减去自身存储原点得到物理位置。
- **行表统一两种驻留来源**（DDR 组边界和 TCM 暂存区）。
  两者均直接寻址，内核只接收 `input_rows + input_row_count + valid_w_*`，不接收 `ih/ih_stride/row_offsets`。
  语义有效性与物理可读性分开，边界无效位置不参与采样。平均池化的除数、最大池化的累加器和深度卷积的 FMA 都按**语义**有效性判定。
- 膨胀率（`dh/dw`）用于采样点索引（`khi*dh / kwi*dw`）和模板参数。
  特化阶段与导入器全程保留 `count_include_pad` / `ceil_mode` / `padding` / `data_format`。
- `spe_conv2d_dw_nc` 的运行时参数全部作为**读参数**传入，几何信息（`nb/kh/kw/sh/sw/dh/dw`）和 `epilogue_type` 通过 `spe.*` 模板属性传入，符号分块长度不强制转换为 `as_int64`。
- **`DeclareDwConvSchedule` 声明 oh/wi 宏步长和准备方案**，与融合搜索共用这一唯一依据。
  只有长度为常量时才放开 `oh`/`wi` 的 `max_scale`，遇到 halo 或符号边界的尾部截断时回退到基础步长。
  特征读取（DIRECT 原地读）随 `{oh, wi}` 缩放。
  `weight_full_fits = staged 常量集 <= TCM` 的条件为暂存常量集合大小 <= TCM。
  DIRECT 无须暂存特征，故没有卷积族的最小特征占用项。
  `conv2d_dw` 在 `spmd_temp_buffer_interface` 注册 Conv 接口，此前使用 Identity，无准备候选，A 级恒为 0。
  准备候选包括权重和偏置，偏置不补零。

---

## pd_op.conv2d_dw_pack_weight

### 算子概况

```
input  W    [ic, kh, kw] 或 [ic, 1, kh, kw]   depthwise 权重（ONNX 常为 rank-4，第二维 == 1）
output Wp   [nc, kh, kw, nb]                   packed（转置+分块）布局，供 spe_conv2d_dw_nc 消费
```

只搬移数据，`[IC,KH,KW] → [NC,KH,KW,NB]`（`nc = ceil(ic/nb)`，尾块补零），**无 mmt4d 分块**。
深度卷积不跨通道归约，`nb` 仅表示通道分块。
`PrepackHoist` 将其从常量权重卷积提升到 `pd_op.module_init`，派发时一次性转置。

### 执行策略

```
input W[ic, kh, kw]
output Wp[nc, kh, kw, nb]

spe_conv2d_dw_pack_weight<T>(W, Wp, ic, kh, kw, nb)    # 转置 [ic,kh,kw] → [nc,kh,kw,nb]
```

- kernel-ext 仅用头文件实现，四重循环 `b/khi/kwi/c` 执行 `Wp[((b*kh+khi)*kw+kwi)*nb+c] = cc<ic ? W[cc*kh*kw+khi*kw+kwi] : 0`。
- 初始化时，lowering 将 6 个运行时参数（`W, Wp, ic, kh, kw, nb`）显式装配到 reads。
  代码生成在 `SpineTileCompilerInit` 段使用统一的结构化渲染器，由 HostArch 选择宿主机可安全使用的命名空间。
  `size` 取打包输出缓冲区的元素数乘以元素字节数（即 `nc*kh*kw*nb*elem`）。

---

## pd_op.conv2d_gdw

### 算子概况

```
input  X    [N, ih, iw, cin]       （NHWC）
input  Wp   [nc, kh, kw, m, nb]    已 pack 权重（Conv2dGdwPackWeightOp 产出，nc = ceil(cin/nb)）
input  B    [cout]                 bias（cout = cin * m）
input  Pad  [nc * nb]              逐输入通道补齐填充值（operand 5，内核从 ic_global 起消费 cin 项），INT8 按输入零点填充，nullptr 表示存储值 0
output Y    [N, oh, ow, cout]      （group == cin，cout == cin * m，m ∈ {2, 4}）

block = {mb, nb, multiplier}（DecideInnerTileGdw 产出，mb = 8；输出通道分块粒度 oc_block = nb * multiplier）
epilogue = ADD_BIAS_MINMAXCLIP (float/fp16) or ADD_BIAS_MINMAXCLIP_REQUANT (INT8)
```

- `DecideInnerTileGdw` 在 `NB ∈ {16, 32, 64}` 中选择输入通道块 `nb`（`float` 上限 32，`fp16`/`int8` 上限 64，同时受 `GdwChannelCapacity(vlen_bits, element_bits)` 约束），特化前通过 `SupportsGdwKernel` 同时校验打包与计算内核产物。
- 合法性门槛：仅当 `group > 1`、`cin == group`、`cout == cin * m`（`m ∈ {2, 4}`）、逻辑权重次维 `weight.shape[1] == 1`、NHWC（或 1D NWC）布局、非负填充且非 real-output INT8 时特化到 `pd_op.conv2d_gdw`；其他倍率或分组卷积保持在 MMT4D/Direct。
- 一维 NWC 分组 depthwise 卷积沿 `axis=1` 升维为零拷贝视图 `pd_op.unsqueeze -> pd_op.conv2d_gdw(kh=1, kw=K, sh=1, sw=S, dh=1, dw=D, pads=[0,p0,0,p1]) -> pd_op.squeeze`，权重由 `pd_op.conv2d_gdw_pack_weight` 从 `[IC*M, 1, K]` 直接打包为 `[NC, 1, K, M, NB]`，与 2D 共享后端实现。

### 执行策略

- **通道块粒度与 SPMD 对齐**：输出通道分块粒度为 `oc_block = nb * mult`。`spine_operation_tile_plan` 与 `GroupChannelAlignment` 均返回 `oc_block`，`spmd_parallel_interface` 注册 `ConvAlgorithmSpmdParallelInterface`（C 轴 `kFull`），`spmd_temp_buffer_interface` 注册 `ConvSpmdTempBufferInterface`。
- **调度声明（`DeclareGdwConvSchedule`）**：`nc_full = ceil(cout / oc_block)`，通过 `DeclareDenseSchedule(..., oc_block, weight_prepared)` 统一规划 `oh`/`wi` 宏步长与 TCM 准备方案（准备候选含权重 `[NC, KH, KW, M, NB]`、逻辑 `[cout]` 偏置/缩放以及 `[NC, M*NB]` `col_sum`）。按块搬运模式在 `LowerGdwConv` 中以 `staged_constant_bytes = 0`（使用块内临时槽 `gdw_weight_tmp`）与声明器保持一致。
- **循环与行表构造**：与 `LowerDwConv` 同构，支持 `kDdr` 与 `kTcmScratch` 两种特征来源的直接行表读取（零特征复制）；循环轴 `ocb` 以 `oc_block` 步进，输入通道起点 `ic_global = Div(oc_global, mult)`、有效输入通道数 `ic_count = Div(oc_count, mult)`、块索引 `block_idx = Div(oc_global, oc_block)`。
- **块内谓词证明与步幅校验**：`LowerGdwConv` 校验输入输出通道步幅均为 1 元素，并通过 `VerifyInvocationPredicate` 显式证明 `RegionIsEmpty || (Mod(tile_c.begin, oc_block) == 0 && Mod(tile_c.size, mult) == 0)`，确保块索引与输出/输入通道映射精确整除。
- **参数装配**：每块通过 `spe_memcpy` 复制完整 `[KH, KW, M, NB]`（未 prepared 时）或直接偏移 `prepared_buf + block_idx * KH * KW * M * NB`，随后装配 20 个运行时参数调用 `spe_conv2d_gdw_nc<T, nb, mult, epilogue>`。

---

## pd_op.conv2d_gdw_pack_weight

### 算子概况

```
input  W    [ic * m, 1, kh, kw] 或 [ic * m, 1, kw]   分组 depthwise 权重（m ∈ {2, 4}）
output Wp   [nc, kh, kw, m, nb]                      packed 布局（nc = ceil(ic/nb)，尾块补零）
```

### 执行策略

- `PrepackHoist` 将其提升到 `pd_op.module_init`，`LowerConv2dGdwPackWeight` 装配 7 个运行时参数 `[W, Wp, ic, kh, kw, nb, mult]` 调用 `spekernel_ext::scalar::spe_conv2d_gdw_pack_weight<T>`（1D 权重以 `kh = 1` 处理）。

---

## pd_op.conv2d_mmt4d_pack_weight

### 算子概况

```
input  W    [oc, ic, kh, kw]     conv2d 权重（OIHW；grouped 时 ic 即 dim1 = IC/group）
output Wp   [g, nc, kc, nb, kb] 或 [g, nc, kc, kb, nb]（perm_inner）   mmt4d rhs 布局

ocg = oc/group, nc = ceil(ocg/nb), kc = ceil(kh*kw*ic/kb)
perm_inner（读自 op 的 perm_inner()）：inner tile [nb,kb] ↔ [kb,nb]
```

`PrepackHoist` 将该算子从常量权重的卷积中提升到 `pd_op.module_init` 区域，**不属于任何分块组**。
它在 `spine_init` 函数中生成一次 `spe_conv2d_mmt4d_pack_weight` 调用，在 `SpineTileCompilerInit` 阶段（派发时）一次性打包全部 nc 段。
前向执行读取已打包的缓冲区。

### 执行策略

```
input W[oc, ic, kh, kw]
output Wp[g, nc, kc, nb, kb]（perm_inner 时 [g, nc, kc, kb, nb]）

spe_conv2d_mmt4d_pack_weight<Panel<T, nb, kb, perm_inner>>(W, Wp, ic, kh, kw, oc, group,
                                                 nc_start = 0, nc_count = nc, pad = nullptr)
```

- 内核按 nb 块循环，`nc in [nc_start, nc_start+nc_count)`。
  每块打包一个 `[kc, nb, kb]` 切片（转置读取时为 `[kc, kb, nb]`），`k_idx = kci*kb + ki` 越界时填 0。
- `perm_inner=true` 时，内部块从 `[nb,kb]` 转置为 `[kb,nb]`（供 MMT4D V2 的 Tile2D_T 视图读取），只交换索引顺序，`size = group*nc*kc*nb*kb*elem` 不变。
- **分组**时按组打包，每组步长为 `nc*kc*nb*kb`。
  `nc`/`kc` 均为每组块数，`m` 尾部补零保护条件使用 `ocg`，不能使用 `oc`。
  因此消费者（`LowerConv2dIm2colMmt4d`）按 `g*nc + (c % ocg)/nb` 选块，`nb ∤ ocg` 时该值与 `c/nb` 不同。
  `group == 1` 时布局和分块退化为原式。
- 初始化时，lowering 显式装配全部 10 个运行时参数（`W, Wp, ic, kh, kw, oc, group,
  nc_start=0, nc_count=nc, pad`）到 reads，`nb/kb/perm_inner` 保留为模板属性。
  代码生成使用统一的结构化渲染器，配合宿主的槽位、分配和权重绑定，在 `SpineTileCompilerInit` 中通过上下文的 `alloc_with_id_fn` 分配，打包写入局部 `constant_buffer[index]`，成功后发布 `runtime->constant_buffer`。

---

## pd_op.conv2d_direct_pack_weight

### 算子概况

```
input  W    [oc, ic, kh, kw]     conv2d 权重（OIHW；grouped 时 ic 即 dim1 = IC/group）
output Wp   [g, nc, kc, kh, kw, nb, kb]      direct-conv rhs 布局

ocg = oc/group, nc = ceil(ocg/nb), kc = ceil(ic/kb)
```

### 执行策略

```
spe_direct_conv2d_pack_weight<Panel<T, nb, kb>>(W, Wp, oc, ic, kh, kw, group,
                                      nc_start = 0, nc_count = nc, pad = nullptr)
```

- 直接卷积将 kh/kw 保留为独立的滑窗维（归约轴 k = ic），因此 `kc` 索引**输入通道**，`[kh, kw]` 平面位于 `kc` 与内部块 `[nb, kb]` 之间。
  内部块始终为 `[nb, kb]`，无 perm_inner。
- **分组**与 `pd_op.conv2d_mmt4d_pack_weight` 共用契约。
  使用前导 `g` 轴和每组的 `nc`/`kc`，组步长为 `nc*kc*kh*kw*nb*kb`，`m` 尾部保护条件使用 `ocg`。
- 初始化也有 10 个运行时参数（`W, Wp, oc, ic, kh, kw, group, nc_start=0, nc_count=nc, pad`），`nb/kb` 为模板属性。

---

## pd_op.matmul_mmt4d_pack_weight

### 算子概况

```
input  rhs   [k, n]  （transB=false）或 [n, k]（transB=true）     matmul 的 B 矩阵
output Wp    [nc, kc, nb, kb]     mmt4d rhs 布局

nc = ceil(n/nb), kc = ceil(k/kb)
```

与卷积打包相同，`PrepackHoist` 将其从常量 RHS 的矩阵乘法中提升至 `pd_op.module_init`。
RHS 为二阶（rank-2），直接复用通用 `spe_pack`，无须专门的权重打包模板。
`transB` 只决定将 RHS 的哪一维映射到 spe_pack 的 `[m,n]`，以及用哪组置换生成 `[nc,kc,nb,kb]`。

### 执行策略

```
input rhs[k,n] 或 [n,k]
output Wp[nc, kc, nb, kb]

// transB=false：rhs=[k,n]，m=k, n=n；m-block=kb、n-block=nb
spe_pack<.., kb, nb, perm_inner=true,  perm_outer=true >(rhs) -> [n//nb, k//kb, nb, kb] = [nc,kc,nb,kb]

// transB=true ：rhs=[n,k]，m=n, n=k；m-block=nb、n-block=kb
spe_pack<.., nb, kb, perm_inner=false, perm_outer=false>(rhs) -> [n//nb, k//kb, nb, kb] = [nc,kc,nb,kb]
```

- spe_pack 的模板参数 `mb/nb` 是输入 `[m,n]` 的第一、第二块维，`spe.mb`/`spe.kb` 属性分别承载这两个值。
  9 个运行时参数（指针、偏移、步幅、大小和填充）由 lowering 显式装配，与前向卷积 A 打包的 `spe_pack` 共用 IR 契约。
- 初始化与卷积打包共用同一循环。
  `LowerTileOpForPirOp(sub_op, ...)` 按算子类型分派到 `WeightPackOp::LowerMatmulPackWeight`，生成带完整运行时 `reads` 的 `spe_pack` 调用。
  初始化段使用统一的结构化渲染器，与前向执行共用注册表。

---

共用前端还定义 `pd_op.pool1d_avg/max` 和 `pd_op.pool3d_avg/max`，包括多维形状推断、目标分块属性和六槽量化模式。
这些维数的局部池化只能通过 Default 的有效采样点分派执行。
TileCompilerBackend 只声明支持四阶输入的局部池化，以下策略仍限于 2D。
此前端扩展不增加多维 SPE 调用生成、halo 或 SPMD lowering。

## pd_op.pool2d_avg / pd_op.pool2d_max（窗口池化）

共用特化流程始终解析秩和平均或最大池化类型，也处理符号长度和向上取整模式。
算法算子保留原有填充策略，共用形状推断与原生调度一致地解析 SAME/VALID/EXPLICIT。
当前编译器在构造行表调用前拒绝 `ceil_mode != 0`。
Default 的共用多维有效采样点回退路径支持浮点和静态 INT8 的向上取整及非方形几何，不扩大编译器内核契约。现有 2D 行表快速路径保留。
C 为符号值时，可选填充操作数留空，不创建持久的动态大小填充区。

`DecideInnerTilePool2d` 和 Default 的行表分派通过 `SupportsSpePool2dNcV2` 查询完整窗口和后处理的支持情况。
先尝试一个向量，再尝试固定导出的 NB32 和 NB64。
浮点 3×3、步长为二的 AveragePool 仅有标量实现，FP32 使用 NB32，FP16 使用 NB64。
行表模板缺失时，Default 仍可走多维回退路径。Tile 在 EmitC 引用标量模板之前验证固定实例。

### 算子概况

```
input  X    [N, H, W, C]     （NHWC）
input  Pad  [c]              operand 1 预留给填充值，行表内核按有效性处理边界
output Y    [N, OH, OW, C]   （窗口池化，非 global）

kernel = {kh, kw}（读自 op 的 kernel_size()），strides = {sh, sw}，paddings = [pt, pl, pb, pr]
block = {mb, nb}（DecideInnerTilePool2d 产出）
```

与深度卷积共用**直接构造行表和 v2 行表 ABI**。
kDdr 和 kTcmScratch 输入均在原分配上直接构造行表，不复制或暂存特征，也无暂存变体。FeatureSource 只校验驻留与拓扑一致。
计算使用 `spe_pool2d_{avg,max}_nc`（行表 ABI，参数个数 12/11），聚集读取与写入坐标同样通过步幅解耦。
普通平均池化以 `NONE` 保留负均值。旧 `MINMAXCLIP` 实例仅支持实数域 ReLU，无法表示 `Clip[-1,2]`。
有界 Clip 保持独立。量化平均池化使用同一行表，追加输入输出各自的缩放因子和零点。

### 执行策略

```
input X[N, H, W, C]
output Y[N, OH, OW, C]

for n / h(h_tile) / wi(w_tile) / ci(nb):       # solved H/W macro steps
  ch_start = ci*nb; w_count = min(w_tile, ow_ext - wi*w_tile); c_count = min(nb, C_ext - ci*nb)
  h_base = h*h_tile; h_count = min(h_tile, oh_ext - h_base)
  input_rows / valid_w_begin / valid_w_end      # 同 dwconv 的 direct row table
  out_base = (n*OH_ext + h_base)*OW_ext*C + (wi*w_tile)*C + ch_start
  spe_pool2d_avg_nc<nb, kh, kw, sh, sw, dh, dw, epilogue>(
      input_rows, Y + out_base, input_row_count, valid_w_begin, valid_w_end,
      iw_stride, c_count, h_count, w_count, oh_stride, ow_stride, count_include_pad)
  # spe_pool2d_max_nc 同构，无 count_include_pad
```

H/W 折叠遵循共用窗口调度声明。行表在编译期按 `h_tile` 预留容量，内核接收运行时经尾部裁剪的 H/W 数量。通道分块保持 NB。
计算量与特征流量都随选定的空间步长缩放，调用次数减少不代表工作量减少。
RVV 最大池化逐行按完全有效的列区间选择快速路径，单侧填充不再使整个宏块都走边界处理。

- **平均池化除数语义**。仅 v2 支持排除填充。
  `count_include_pad==1` 时除数恒为 `kh*kw`，填充采样点计 0 但计入除数。
  `==0` 时除数为**当前输出位置的有效采样点数**，填充采样点既不计入和也不计入除数，无有效采样点的窗口写 0。
  语义有效性与物理可读性分离，修正了 v1 假设总计入填充的行为。EP 共用白名单允许带填充且除数排除填充的 AveragePool。
  图导入后只有 Default 接受这种情况，TileCompiler 和 MLIR 在 Compile 时拒绝。
  SAME_UPPER/SAME_LOWER 遵循相同后端限制。现有 FP16 AveragePool 内核和调度不变。
- 最大池化忽略无效采样点，浮点从负无穷开始，整数从类型最小值开始。

---

## pd_op.poolnd_global_avg / pd_op.poolnd_global_max（全局池化）

### 算子概况

```
input  X    [N, H, W, C]     （NHWC）
output Y    [N, 1, 1, C]     （全局池化：H/W 规约到 1）

block = {nb}（DecideInnerTileNC 产出，仅通道分块，无 mb）
```

全局池化归约整个空间平面（`spatial = H*W`），逐通道输出。
全局池化与 SE 共用 `MakePoolReduction`，分别按输入、输出类型计算字节步幅。
NHWC 走 `spekernel_ext::spe_reduce_nc<in, out, op>`（`ReduceMean`/`ReduceMax`），NCHW 走 `_cn` 尾轴版本。
量化平均池化按同一布局选择 `spe_reduce_quantize_{nc,cn}<int8_t, out, ReduceMean>`，在 `c, n` 之后传入四个编码标量。
H/W 是归约轴，SPMD 读取完整长度，从不分块。通道轴按 `nb` 分块，也可由 SPMD 切分。

### 执行策略

```
input X[N, H, W, C]
output Y[N, 1, 1, C]

spatial = H * W
for n in [0, n_ext):
  for ci in [0, ceil(C_ext / nb)):
    ch_start = ci * nb                        # 通道元素索引（块起始）
    c_count  = min(nb, C_ext - ci*nb)         # 尾块
    ch_global = channel_origin + ch_start
    in_offset  = X.storage.ByteOffset({n_global, 0, 0, ch_global})
    out_offset = Y.storage.ByteOffset({n_global, 0, 0, ch_global})
    spekernel_ext::spe_reduce_nc<in, out, spe_reduce_op::ReduceMean>(
        X, in_offset, {X.stride_w*elem, elem}, Y, out_offset, {elem, elem},
        c=c_count, n=spatial) -> Y
    # max 使用相同 runtime 参数，模板参数改为 spe_reduce_op::ReduceMax
```

- NHWC 的 `in_stride[0]` 表示相邻空间位置的字节距离，`in_stride[1]` 为单个通道的元素宽度。
  NCHW 的 `in_stride[0]` 是输入通道间距，`in_stride[1]` 为单个空间元素的宽度。
- 平均和最大池化的扩展内核均无后处理。
  lowering 显式写入 `spe.name_space=spekernel_ext` 和 `spe.semantic`（`pd_op.mean` / `pd_op.max`），EmitC 据此生成 `spe_reduce_op` 模板实参。
- 归约轴（H/W）在 `spine_op_lowering_impl` 的隔离视图中按 `out==1 && in>1` 标记为 `kReduce`，完整读取，SPMD 不切分。
  `spatial = H*W` 取归约轴输入长度的乘积。

---

<a id="pd_opse_module-prepared-attention-and-tiled-multiply"></a>

## pd_op.se_module 的注意力预计算与分块 Multiply

`activation0` 和 `activation1` 分别为 FC1 和 FC2 独立选择 `relu`、`swish` 或 `sigmoid`。
缺省时沿用原有的 `swish`/`sigmoid`，格式错误或不支持的属性会直接报错。
前端接受 GlobalAveragePool，也接受只归约空间维、保留维度的等价 NHWC ReduceMean，因此 ReLU/Sigmoid SE 也使用同一预计算算法。
准入检查见[前端规范化](frontend_canonicalization.md#se-spatial-mean-and-activations)。
Swish 的 alpha=1，浮点精度模式为 0。ReLU 和 Sigmoid 使用空的一元配置。
两次原地激活均保留全连接层的计算 dtype、字节步幅和原有准备缓冲区预算。

SE 要求组边界处有完整的 NHWC 特征。聚类时 `RequiresBoundaryFeatureInput` 阻止与上游融合。
包括运行时偏置和编码参数在内的所有准备操作数必须在工作线程入口处可用。末尾的 Multiply 仍按空间和通道分块，可与下游窗口算子融合。

`BucketLower` 提供 `TileLoweringContext::worker_prepare` 和 `worker_batches`。
`LowerSEModule` 在 `tile_inner` 之前的工作线程准备段依次生成 GAP、MV、Activation0、MV、Activation1。
空闲线程跳过此计算。每个活跃线程对负责的每个批次只计算一次注意力，与内部的分块数无关。
每次调用都执行准备阶段，依赖特征的注意力既不能用作初始化器，也不能在线程之间共享缓存。

两个全连接层的权重使用普通 `[m,k,1,1]` 存储或共用的初始化打包。FP16 使用 NB=32/KB=8。
IME2/VLEN1024 目标选择 `perm_inner=false`，存储为 `[1,ceil(m/32),ceil(k/8),32,8]`。
其他目标选择 `perm_inner=true`，存储为 `[1,ceil(m/32),ceil(k/8),8,32]`。
FP32 使用 RVV NB=16/KB=8，`perm_inner=true`，存储为 `[1,ceil(m/16),ceil(k/8),8,16]`。
`DecideSEWeightTile` 校验两个激活实例、GAP 和 Multiply 门控，INT8 时还校验量化步骤。
两个全连接层采用同一布局，打包和 MV 实例必须匹配。回退到标量时保留已准备的布局。
若打包与 MV 组合不可用，可以用受支持的行主序 MV 直接处理普通权重。
lowering 校验 dtype、group=1、两个逻辑块数和完整内部布局，再向两次 MV 调用传入 `spe.nb`、`spe.kb` 和 `spe.perm_inner`。
布局不一致时在代码生成前报错。

`BuildWorkerBatchRange` 从工作线程首尾两个有效分块 ID 推导批次区间。NHWC 的批次轴是变化最慢的分块轴，因此区间连续。
静态注意力容量取所有线程中最大的批次覆盖数 B，无须按整个模型的批次数分配。批次轴不分块时覆盖全部 N 个批次。

浮点 SE 以输出 dtype 保存 `[B,C]` 注意力。
GAP 使用 `[C]` 工作空间，FC1/Activation0 使用 `[c0]`，FC2/Activation1 直接写入持久注意力行。
全连接层权重和偏置从已有的 DDR 操作数流式读取。
GAP 使用 `spekernel_ext::spe_reduce_nc<T, T, spe_reduce_op::ReduceMean>`，传入 `c=C`、`n=H*W` 和输入字节步幅 `{X.stride_w*elem, elem}`。

Multiply 根据输出迭代区间推导逻辑点，按门控访问映射特征，分别使用各视图的 `ByteOffset`。
注意力字节偏移为 `((global_batch - worker_batch_begin)*C + global_channel)*elem`，通道长度取输出窗口的实际长度。
现有 halo 裁剪不变。

`SEModuleTempBufferInterface::GetWorkerPreparation` 报告持久注意力、仅准备时使用的激活工作空间以及准备阶段的流量和计算量。
统一暂存模型将注意力保留到最后一次内层迭代，允许下游计算复用准备工作空间。
只有 Multiply 按分块计价，GAP 和全连接层按线程负责的批次计价，不再乘以 k。

### 整数 SE 的精度提升

共用前端选择完整的 INT8 SE 边界，将内部 GAP、全连接层和激活路径提升到 FP16。
有意省略已匹配的内部激活 QDQ，参数 DQ 仍实际求值。可被观察的内部值保留其来源链。
Default 直接通过 ComputeDispatch 使用同一组内核，TileCompiler 则生成下述准备和分块门控代码。

`precision="int8"` 时，十一个操作数依次为 `F, W0, B0, W1, B1, Fs, Fz, GateS, GateZ, Os, Oz`。
第 2 阶段已将两份权重反量化到各自拥有的 fp16 初始化器数据中，并按现有 32x8 MV 布局打包。
特征与结果保持 i8，三对缩放因子和零点仍是普通 SSA 依赖。

内部操作按以下顺序执行。

```text
module_init: cast constant B0/B1 from real-domain f32 to fp16
worker_prepare, for each owned batch:
    GAP(i8 feature, Fs, Fz) -> fp16[C]
    MV(fp16 vector, fp16 packed W0, fp16 B0) -> fp16[c0]
    Activation0 -> fp16[c0]
    MV(fp16 vector, fp16 packed W1, fp16 B1) -> fp16[C]
    Activation1 -> fp16[C]
    Quantize(GateS, GateZ) -> persistent i8[B,C] row
for each inner tile / batch / output pixel:
    quantized Multiply(gate row, feature, GateS/GateZ, Fs/Fz, Os/Oz) -> i8
```

fp16 `spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, nb, kb, perm_inner>, T, epilogue_type>` ABI 以 `T` 类型读取偏置。
特化阶段为 QDQ SE 的两份偏置插入 fp16 `pd_op.cast` 操作数，常量准备将它们与打包权重一起提升至 `module_init`。
前向执行直接使用已准备的操作数，无须偏置暂存区或运行时类型转换。MV 以 f32 累加、fp16 存储，两个选定激活也存储 fp16。
匹配到的 SE 内部 QDQ 有意不回放。

GAP 通过 `spekernel_ext::spe_reduce_quantize_nc<int8_t, _spe_fp16_, spe_reduce_op::ReduceMean>` 按行归约。
四个编码参数依次为特征缩放因子、特征零点、`1.f` 和 `0`。两个一元激活均使用 `spekernel_ext::spe_unary_2d`。
准备阶段的门控量化使用 `spe_quantize_2d<_spe_fp16_,int8_t>` 和 f32 缩放因子，随后用 `spe_binary_2d_quantize` 执行 Multiply。
这些扩展内核保留对应公共标量和 RVV 的算术规则。共用 2D 规范化合并仿射空间行，不将依赖批次的注意力纳入混合广播折叠。
每个工作线程准备时使用 `2*(C+c0)` 字节的工作空间和 `B*C` 字节的持久门控存储。
准备后 fp16 工作空间可复用，i8 门控在内层循环期间保持存活。分块坐标映射和尾部裁剪不变。

---

## pd_op.col_scale

三个 f32 操作数依次为输入、权重和输出缩放因子。输入和输出编码为标量，权重缩放因子为标量或 `[channels]`。
`channels` 属性决定 f32 结果形状。
lowering 生成 `spekernel_ext::spe_col_scale<float,float>` 调用，传入已定位的输入输出指针、逻辑通道数和权重缩放因子元素数。
内核计算 `(in_scale * weight_scale[c]) / out_scale` 并进行标量广播。
偏置准备以 `col_scale(1.0f, bias, out_scale)` 复用该内核，中间操作数可以为正、负或零，编码缩放因子仍须为正。

若所有操作数均为常量，常量准备将整个算子提升到初始化阶段。否则保留为前向执行中不分块的原子算子，读取完整的输入缩放因子并写入完整通道向量，无须暂存。
卷积和矩阵乘法沿用现有后处理准备和通道尾块处理。

## pd_op 元素一元族（tanh / sigmoid / relu / exp / clip / swish / hard_sigmoid / hard_swish）

### 算子概况

```
input  A    [s0, ..., s_{r-1}]    rank r >= 1
output Y    [s0, ..., s_{r-1}]    （同 shape）

semantic → spe_unary_op 枚举：
  tanh→Tanh, sigmoid→Sigmoid, relu→Relu, exp→Exp, neg→Neg, softplus→Softplus
  clip：非编码形式（含 FP16 / FP32 / FP64 / 整数）统一走 `spe_clip_2d<T>`；编码 INT8 走 `spe_unary_2d_quantize<..., Clip>`
  swish→Swish（固定 alpha=1）
  hard_sigmoid→HardSigmoid（参数化，带 slope/offset）
  hard_swish→HardSwish（固定 alpha=1/6, beta=0.5）
```

`MakePointwise2DLoopNest` 先选择输出与所有已映射特征共有的最长物理连续后缀。
随后，只有当每个操作数在整个行范围内具有单一的仿射正行距或全程广播时，才将相邻外层轴折叠为行。各输入的行、列维度独立广播。
行范围内混合映射和重复时停止折叠。

### 执行策略

```text
rectangle = MakePointwise2DLoopNest(output, feature_accesses)
for each remaining bounded outer ordinal:
    VerifyPointwiseAccess(invocation, slot, access_id, rectangle.covered_block,
                          rectangle.inputs[slot].required_guard)
    spe_unary_2d(in, in_offset_bytes, in_row_pitch_bytes,
                 out, out_offset_bytes, out_row_pitch_bytes, rows, cols, config)
```

锚点块只提供地址。`covered_block` 保留**所有**折叠轴的长度。
冻结的调用证明检查每个 `RequiredInputRegion`、输出存储及已定义区域。列边界和外层循环边界保持独立。仿射等式未知时停止折叠。
最内层物理步幅大于一时变为 `[active_columns,1]`，并以该步幅作为行距。空矩形不生成调用。
语义广播由访问映射确定，不能从单元素尾块推断。在装配调用时，所有偏移和行距分别按各操作数的元素字节宽度换算为字节。

Clip 配置显式携带最小值、最大值的标量 IR 表达式。
运行时张量边界在自身视图的元素偏移处用 `Load` 读取，PIR Full 字面量边界使用带类型的标量属性，缺省边界使用无穷值。
代码生成直接使用这些值，不附加隐式 `[0]`。

- `LowerElementwise` 为量化一元算子传入 `precision_mode = 1`，浮点一元算子传入 `0`，详见 [SPE 内核说明](spe_kernel.md#spe_unary)。
- 量化 `sigmoid` 使用 `spe_unary_2d_quantize`，由内核根据向量长度与列数选择查表或算术实现。浮点 `sigmoid` 仍传空配置。
- `hard_sigmoid`：将 PIR `slope/offset` 写入 `parameters.HardSigmoid.alpha/beta`。
- `hard_swish` 显式写入固定的 `parameters.HardSigmoid={1/6, 0.5}`。
  该内核与 HardSigmoid 复用参数槽位。
- 浮点一元运算使用扩展 2D 实例。
  RSqrt 计算 FP32 平方根和倒数，取代旧公共实现的七位估计，参见 [RSqrt 精度](../okf-helper/references/pointwise_2d.md#rsqrt-accuracy)。
  其他实例保留文档规定的算术规则，不选择旧的扩展高精度 Sigmoid/Swish 族。
- 两个 Hard 算子都显式注册 `IdentitySpmdParallelInterface`，输出分块一对一映射到唯一输入，与 `axis_role_analysis` 的一元角色继承规则一致。

---

## pd_op.cast（一元 dtype 转换）

Cast 使用 `MakePointwise2DLoopNest` 和 `spekernel_ext::spe_cast_2d<in_type,out_type>`，传入独立的字节行距、行数和列数（8 个读参数）。
常量 `module_init` 准备也采用相同的 lowering，不引入打包或暂存。

### 显式 Quantize/Dequantize 边界

仅支持逐张量标量（`[]` 或 `[1]`）及形状匹配的一维逐轴编码。
后端在分区前拒绝非零 `block_size`、形状不匹配的缩放因子和零点以及无效量化轴。导入器和直接边界 lowering 同样拒绝分块量化。

显式逐张量 `pd_op.quantize_linear` 和 `pd_op.dequantize_linear` 使用 `spe_quantize_2d<I,O>` / `spe_dequantize_2d<I,O>`（10 个读参数）。
前八项为输入输出指针、字节偏移和行距以及行数、列数，后两项为整数侧的 f32 缩放因子和 i32 零点值。Q 输入 f32/f16，输出 i8。
DQ 输入 i8 或常量 i32，输出 f32。需要 f16 结果时保留已有的 DQ-f32 后接 Cast 的准备流程。
逐张量分类要求显式量化类型且 count=1。

静态逐轴编码继续使用旧的公共 Q/DQ 边界 ABI，量化轴保留在连续向量区段之外。每次迭代按该轴的全局坐标加载缩放因子和零点。
若量化轴是最内轴，每次调用只处理一个元素。QDQ SPMD 接口读取完整参数向量，仅依据数据推导输出形状，避免将通道编码误作无关的末轴广播。
`axis` 和注册构造器的 `quant_axis` 遵循同一规则，包括负轴。

`pd_op.requantize_linear` 是实际 DQ → Q 对的融合形式，有五个操作数（整数张量、输入缩放因子、输入零点、输出缩放因子和输出零点），无属性。
每个可折叠行块生成一次 `spekernel_ext::spe_requantize_2d<int8_t,int8_t>` 调用，12 个读参数为 `in, in_byte_offset, in_byte_pitch, out, out_byte_offset,
out_byte_pitch, rows, cols, in_scale, in_zp, out_scale, out_zp`。
`FoldPointwiseRows` 依据布局合并行，保留输入和输出各自的字节行距。RVV 有符号 INT8 再量化使用与 Default 单行调用一致的 FP16 融合乘加。
`PointwiseCoveredBlock` 恢复整个折叠区域用于校验，`CopyRegion` 也遵循相同的全区域规则。
新 ABI 和保留的算术规则见 [SPE 内核说明](spe_kernel.md#pointwise-2d)。

Reshape、Flatten、Squeeze 和 Unsqueeze 对 i8 存储保留现有的零复制视图 lowering，无量化专用属性或参数槽位。

---

## pd_op 元素二元族（add / subtract / multiply / divide / pow / prelu）

### 算子概况

```
input  A, B  [s0, ..., s_{r-1}]    （可 broadcast，输入维 == 1 → index 0）
output Y     [s0, ..., s_{r-1}]

semantic → spe_binary_op 枚举：add→ADD, subtract→SUB, multiply→MUL, divide→DIV, pow→POW, prelu→PReLU
```

`PRelu` 接受数据、斜率和输出类型匹配的 FP32/FP16，要求数据形状为一至四阶且各维为静态正值。斜率广播到数据形状，不得扩大该形状。
操作数顺序为数据在前、斜率在后，计算 `y = x > 0 ? x : x * slope`。
轴角色分析、SPMD 映射和暂存预算沿用已有二元广播规则。PRelu 保留两个浮点操作数及显式 Q/DQ 边界，编译器不融合其量化编码。
库另通过 `spe_binary_2d_quantize` 提供标量和 RVV 的 int8 PReLU。

`precision="int8"` 时，二元 lowering 保留两个输入编码及输出编码，生成包含全部六个标量参数的 `spekernel_ext::spe_binary_2d_quantize` 调用。
Swish/HardSwish 同样生成 `spe_unary_2d_quantize`，传入四个边界参数及现有一元配置。
Swish 使用 alpha=1，HardSwish 使用 alpha=1/6 和 beta=0.5。
所有**量化**一元调用点还请求库中的查表形式（`precision_mode = 1`）。
库对每个 int8 编码值按算子自身的逐元素多项式求值一次，构造 256 项表后聚集查表，使 i8 → i8 调用点用约七分之一的内层循环指令得到逐位一致的输出。
浮点 GELU 显式传入 `precision_mode = 0`。缺省或 `approximate="none"` 选择 `GeluErf`，`approximate="tanh"` 选择 `GeluTanh`。
各算子字段语义见 [SPE 内核说明](spe_kernel.md#spe_unary)。编码参数不参与向量折叠。
数据广播、halo 读取、物理字节偏移及标量侧单元素处理复用浮点遍历。浮点分支使用 `spe_binary_2d`/`spe_unary_2d`。
各架构保留原有算术和舍入路径，此次迁移不以独立的再量化公式替代量化二元算术。

### 执行策略

二元 lowering 按原操作数顺序使用共用 2D 规范化。13 个读参数依次为三组指针、偏移、行距三元组，以及左、右操作数各自的行数和列数。
量化形式追加六个编码值（共 19 个读参数）。
`Binary2DCall::Encode` 和 `Decode` 共用按命名空间查询 `KernelAbi` 的逻辑，要求属于二元 2D 族。
普通、逻辑和位运算调用均使用 13 个读参数。量化一元 ABI 也有 13 个读参数，但属于其他算子族。
两个写参数必须与第三个三元组中的输出张量和字节偏移匹配。行广播和列广播都通过运行时形状表达，没有 vector_scalar 属性或模板参数。
重复子向量只阻止会混合广播与映射非单例轴的折叠。

浮点 Clip 允许省略末尾边界或显式提供空操作数槽位。标量边界加载使用原槽位和逻辑标量存储。
缺省边界使用标准 C++ `numeric_limits` 生成的无穷值，包括 Init 提供标量参数的情形。
编码 Clip 则有五个操作数 `(data, input_scale, input_zp, output_scale, output_zp)` 和实数 `min`/`max` 属性。
内核配置从属性读取边界，绝不将编码槽位当作边界。
参见 [Clip 的 QDQ 表示](qdq_representation.md#clip-quantization)。

物理线性与语义可用性分别检查。
精确步幅等式证明可合并性，绑定器的完整访问证明与 `VerifyPointwiseAccess` 保证受限区间可读且输出已定义。
生产者区域缺失时报错，不能截断输入坐标。无有效元素的尾块不生成调用。

**mmt4d 族后处理的偏置读取跨度（内核 ABI 契约）**。
`spe_mmt4d[_transb]` 的后处理按 `nb` 读取偏置，每个 N 块恒读 `nb` 个，只有输出写入按 `valid_n` 截断。
调用方必须保证偏置有 `ceil(N/nb)·nb` 个可读元素。
`N % nb != 0` 时（如 resnet 的 1000/1001 类 FC 头），**预先准备的偏置在 group_prepare 段直接按补齐布局驻留**。
准备缓冲区的驻留尺寸为 `[ceil(N/nb)·nb]`，复制时只搬运真实的 N 个值，允许读取补齐区中的无效值，与 bias_pad 契约一致。
分块内无须补齐复制，只有按块暂存时才将各条带的偏置暂存到补齐的临时区（`spe_memcpy` 每条带一次，`bias_pad`）。
`mm_bias_pad`（矩阵乘法，无预备分支）保持按条带暂存。补齐区的值只进入 `valid_n` 之外的无效列，永不写出。
**分组卷积的 `N` 为 `ocg`**。
其后处理只读取本组偏置切片，`n_start` 为组内局部坐标，因此补齐长度按 `ocg` 计算，源指针加 `g*ocg`。
按 `OC` 判断会漏掉这次暂存，参见分组卷积一节。

**块内有效数量的双重截断**。mmt4d 输出块同时受 `TileOutput.iteration_region` 和完整逻辑输出域约束。
`MakeOutputAxisBlock` 从非负序号得到逻辑起点和实际数量，通道尾块再按完整逻辑 C/N 限制有效写入。
通过输出存储的原点和步幅换算地址。预先准备的偏置的物理补齐容量只服务于内核读取，不扩大合法输出域。

## 存储复制与变换视图

`LowerStorageCopy(source, destination, ctx)` 是 Bufferization 方案中显式复制同形状数据的入口。
驱动程序在调用前直接验证 `VerifyStorageCopyCoverage`。两端各自保留原点、步幅和绑定的 Slice 基址。
区域完全连续时使用 `spe_memcpy`，否则 `CopyRegion` 构造连续列并将兼容的行合并为 `spe_memcpy2d` 调用，分别使用两个独立字节步幅。
末轴跨步时可按单列多行复制，保持内核的步幅 ABI。

Permute 按已注册的轴双射映射输出逻辑点。规范矩阵轴由单轴移动决定，其余各轴保留独立的工作线程局部序号。
对移入或移出末轴的单字节数据，`PermuteBlockSpecForTarget` 同时使用所选输出套件的显式产物清单和目标架构。
共用调度声明器根据驻留后的实际余量和固定的逻辑算子族，在直接执行和三缓冲区 TCM 暂存之间选择。
共用的 `PermuteStagingAdmissible` 拒绝对非四阶算子暂存，合法移动仍走现有直接路径。
直接执行仍要求矩阵内轴连续，不支持任意步幅。四阶策略使用完整算子形状和至多一个共用逻辑前缀，不假设存储行距。
完整 N 和可达到的完整 M 必须达到注册块的边长。分块候选缩小 H/N 不改变算法族，余量不足时仍可回退到直接路径。
实际线程矩形可包含 RVV 尾块。此策略不能取代存储合并证明或覆盖名义访问计量。已记录的原始轴跳过算法族选择并固定该选择。
暂存路径同时含 `m_block` 和 `n_block`，直接路径两者都不含。
每块依次调用现有 memcpy2d、permute 和 memcpy2d，源和目标各用独立行距。

校验原决策后，lowering 可合并矩阵 M 的一个相邻前缀，得到保持秩不变的 `[H,W] -> [1,H*W]` 坐标系。
前提是有效 W 完整、两端的实际步幅等式均成立且调用矩形完整覆盖。
`ApplyLoopSchedule` 保留全部轴名和固定步长，只改变生成代码的长度和地址。
M 为单例、行关系未知、不完整或带行距时，保留未合并的暂存坐标系。工作线程归属、前端能力和内核 ABI 均不变。
原有无需暂存的四阶真 2D 移动及其他元素宽度仍走直接路径。Split 和 flatten 的每个结果都有各自绑定的逻辑视图，无须移动数据。
原子 concat 保留完整输入描述符，物化区段通过对照 Bufferization 方案验证的显式区段偏移细化已证明的范围。
Pack/ColScale/ColSum 使用完整逻辑输入，验证指针 ABI 要求的稠密布局，并使用各绑定视图自身的逻辑基址。
矩阵乘法打包保留其支持的输入步幅。

## pd_op.split / pd_op.concat（沿轴切分 / 拼接）

### 算子概况

```
split : x [s0, ..., s_{r-1}] --axis--> out_i [s0, ..., s_axis/n, ..., s_{r-1}]  (i = 0..N-1, 多输出)
concat: in_i [s0, ..., s_axis_i, ...] (i = 0..N-1) --axis--> out [s0, ..., Σ s_axis_i, ...]  (单输出)
```

- `split` 是 spine 路径**第一个多输出算子**，将一个输入沿 `axis` 切为 `N` 个区段（`N = num_results`）。
  区段大小**逐个从 `op->result(i)` 的结果类型读取**，不依赖 `sections` 属性，均分与不均分均适用。
- `concat` 是单输出：`N` 个输入沿 `axis` 拼成一个输出，是 split 的逆操作。
- `split` 保持为**原子数据搬移算子**，使用 `ForbiddenMergeSpmdParallelInterface`，独占一个组，单线程读取全量输入、写入全量输出，与 transpose/reshape/flatten 同类。
- `concat` 单独执行时保持原子性，保留完整输入窗口和原 DDR 别名或复制行为，包括已证明互斥的多线程静态复制。
  内部单结果 concat 可加入多算子组。
  只有输出不外逸且访问几何、所有权和 TCM 预算均通过时，才将输入区段显式复制到组内 TCM 结果供组内消费者读取。
  否则保留原 DDR concat 路径。组内 concat 实际参与读写，必须纳入访问覆盖和同步规划。
- 导入器将 `axis` 属性存为 `Int64`。
  `ReadAxisAttr` 兼容 Int32/Int64，负轴由 `NormalizeAxis` 规范化到 `[0, rank)`。

### 执行策略（BufferView 与必要复制）

`spe::AcceptsSectionStorage` 保留按 PIR 算子、操作数或结果槽位、dtype、形状和元素步幅查询的接口。
默认允许分段存储，只排除输入槽位 0 不满足连续后缀要求的 Softmax/log_softmax（从规范化后的轴开始）和 YoloDecode（从轴 1 开始，除批次外全稠密，与布局无关，NCW 和 NWC 都适用）。
单例轴步幅不影响逻辑连续性，前缀填充不受此策略限制，其他端口和输出仍可通过。此检查不能证明内核支持任意步幅，也不批准输入输出别名。
Bufferization 阶段另行检查完整区段覆盖、全部 DDR 读写无冲突及事务发布。各 lowering 保留自身存储约束，不依赖此入口补充验证。
详见[分段存储族规则](bufferization.md#split--slice-分段存储族重定向)。

存储关系在 `RunGroupCluster` 后由 `RunSpineBufferization` 冻结，详见[组间 Bufferization](bufferization.md)。
`SpineGroupLoweringDriver::Run(program, buffers)` 读取规划，不再预遍历 concat 别名或在 GetTensor 中推导分段布局。

```text
split:
  section.buffer_id = source.buffer_id
  section.strides = source.strides
  section.offset_bytes = source.offset_bytes + prefix * source.strides[axis] * elem_bytes

concat:
  destination_section = section_view(concat_output, axis, prefix)
  eligible_producer.output_view = destination_section
  otherwise: CopyAction(source_view, destination_section)
```


为 concat 提供输入的普通逐点算子使用由 lowering 管理的 `SupportsStridedPointwiseOutput` 能力。
一元、二元和类型转换的 lowering（包括逐张量 Q/DQ）可写入任意秩为正、形状静态、最内轴连续的带行距行主序视图。
检查使用实际内部地址跨度（含行间空隙），拒绝重叠和算术溢出，与轴角色无关。逐轴 Q/DQ 保留原有布局路径。
消费者布局、外部或共享所有权、完整调用覆盖、分配和生命周期校验仍适用。
此输出能力不扩大前端支持的秩，也不扩展 Split/Slice 族重建或 reshape 逆向推导。

多个反量化后沿解码器的位置轴执行 concat 时，各反量化可继承 concat 目标布局及自身区段偏移。
Bufferization 因而无须生成 concat 复制动作，分配时从最早被重定向的写入者开始计算共用根存储的生命周期。
算子当前优先使用位置在前（NWC）的布局，此时区段是一段行范围，按 concat 自身步幅和起始行偏移重定向。
通道在前（NCW）时，区段为每行中的一段列范围，重定向还需考虑行距，因此只有这种布局要求写入者支持带行距的输出。
两种情况下，各分支的缩放因子、零点和逻辑长度都独立于共享物理布局。

- **split 读取侧**直接从源的实际步幅推导区段，源可为调用方输入。
  各区段保留独立的 Tensor/ViewId，运行时绑定 `buffer_base + offset_bytes`，兼容描述符使用 `elem_offset = 0`。
  固定在其他外部输出的区段执行必要的复制，不强行合并端口。
- **concat 写入侧**从最终目标建立分段，合法的内部生产者直接写入。自身也是图输出的输入保留独立的调用方绑定，必须复制该段。
  已经共享连续分段存储的输入可以重建整体视图。
- **调用方端口适配（前端）**。图输入属于调用方，图输出必须写入绑定地址，二者均不可重定向。
  前端 `ExternalPortCopyPass` 在这些边上插入 `pd_op.copy`，视图算子只看到内部生产者或只写入内部区段。
  concat/split 组保持零复制空体，不生成整组执行外层结构。
  搬移由普通可切分的复制完成，避免在原子组内执行 `full_window` 复制（默认 `if (tile_id == 0)`，其余线程空转。
  满足条件的连续或二维跨步复制按元素或行分配给全部线程，见 Bufferization 及策略文档的复制一节）。总字节数不变。
  **只适配直连端口**，`input -> split -> section -> concat` 这类隔一层视图的边不追溯数据流，仍由 Bufferization 物化。
- **布局**要求 BSSC 满足 `HStride == W * WStride`，允许像素、通道和批次间存在间隙。
  内核、打包和准备阶段读取描述符中的实际行距，无法证明布局兼容时保留物化。
- **复制**使用 `LowerStorageCopy` 统一处理源和目标形状、dtype 相同的 `SpineCopyAction`。
  每段独立读取源和目标步幅，不能将第一段的行距套到其他段。非连续 reshape 也通过规划的同形状写视图走这一路径。
- **原子组完整复制的两种形式**。
  完整窗口（`full_window`）的复制默认只由分块 0 执行一次（`if (tile_id == 0)`，其余线程空转）。
  若所属算子的计算体为空（`LowersToEmptyBody`，包含 reshape/flatten/squeeze/unsqueeze/split/concat/slice），且复制能降为**单条静态长度的连续复制**或**单条静态行数的二维跨步复制**，则分别按连续元素段或行段分给所有工作线程（`CopyWorkerPartition` / `LowerWorkerPartitionedStorageCopy`）。
  连续复制两端的指针按元素偏移，`spe_memcpy` 的长度及写效果偏移按字节计。二维复制保留两端各自的字节行距，以整行为单位分区。
  各段互斥，每字节只写一次，执行规划在后续存储冲突前插入屏障定序。
  这些语句必须生成在分块保护条件**之外**，因为原子组只有一个分块，保护条件只会放行该分块所属的线程。
  只有本算子所有复制源与所有复制目标的存储字节区间无交集时才允许分区。存在依赖链时整组回退，保持原顺序。
  折行后不能有外围循环，长度和访问保护条件必须能静态证明，否则仍由分块 0 复制。
  分到零个元素或零行的线程在整个调用之前跳过，指针参数同样受保护条件控制。
  连续复制取 `units = elements`，二维复制取 `units = rows`。
  分区公式为 `chunk = units / workers + (units % workers != 0)`，`begin = min(worker * chunk, units)`，`count = min(chunk, units - begin)`。
  最大线程编号对应的乘积必须可用 int64 表示，否则保留分块 0 复制。
  二维行分段与 `SpineConcatImpl` 的 `ParallelScheduleForRange` 一致，各线程按输入顺序生成复制调用。
- **计算体是否为空**取决于实际操作。
  视图、split、concat 都可能含复制动作，按名称判断的 `LowersToEmptyBody` 须结合 `HasCopies`。
  最终由 `AnalyzeSpineGroupEffects` 递归分析实际函数体，包括控制条件、Let、循环边界及嵌套 Load/Call。
  无法证明是纯元数据的节点按有执行效果处理。空组不进入执行计划，组合器不复制其保护条件、循环、性能分析或转储的外层结构。
  必要的调用方绑定、初始化视图和模块公开入口仍保留。物化组的读写参与统一同步规划。

- **窗口类算子的通道轴窗口规则**。
  卷积、深度卷积、池化和逐元素操作的循环边界及有效数量取各自的 `TileOutput.iteration_region`，并受完整逻辑域约束。
  全局通道坐标用于选择权重、偏置和量化参数。输入输出地址分别使用各自存储的原点和步幅。
  物理容量保持冻结的名义或 halo 分配尺寸，未切分轴保持张量自身的完整逻辑长度。异构组不会复制主输出的通道数，逐点操作的尾轴折叠另行证明连续性。

### 多输出 lowering 约定

- `SpineLoweredOp` 携带 `outputs` 向量。
  `LowerOps` 遍历 `op->num_results()`，`write_tensor_names` 覆盖每个区段。
  `spe::LowerOpMulti` 经映射表显式分派 `pd_op.split`、`pd_op.concat` 和 `pd_op.colsum_colscale_hp`，其余单输出算子转发给 `spe::LowerOp`。
- 三处放宽单输出假设。
  `BuildOperationTilePlan` / `spmd_temp_buffer_analysis` 用 `result(0)` 作为分块方案的代表输出（原子算子的网格恒为 1，永不分块）。
  由于 ForbiddenMerge，`HasCompatibleTileOwnership` 不会对 split 触发。
- split/concat 的区段不改变轴的语义角色，按通道切分仍得到通道区段。
  `RunAxisRoleAnalysis` 中二者均返回源操作数的角色（`UnaryRoles`）。

### 视图标识约定

- PIR Value 显式映射至 ViewId，Tensor/Buffer 兼容描述符的稳定名称解析回 ViewId。
  EmitC 槽位按 ViewId 去重，底层 BufferId 决定分配和绑定。缺失绑定直接报错。
- extract 的结果复用完整源张量的 ViewId，动态窗口仍取自 extract 属性。
  insert 的计算结果通过 destination/yield 连线关联完整输出，不能依赖 insert 遍历顺序。
- `buffer->strides` 保存 int64 元素步幅常量。字节偏移保存在 BufferView 中，运行时只应用一次。

---

## pd_op.module_init（区域算子）

### 算子概况

```
region 包含常量预处理 DAG（pack/copy/cast/fill 及 Stage-2 的 QDQ 运算）
result[i]  ← cf.yield 的第 i 个 operand（类型取自 yield operand）
```

`ModuleInitOp` 本身不生成分块计算，负责将常量权重打包从前向流程中分离。
lowering 驱动程序（`SpineGroupLoweringDriver::Run`）处理完所有 `parallel_dispatch` 组后，遍历程序查找 `pd_op.module_init`，通过同一个 TileOp 分派（`Conv2dMmt4dPackWeightOp → WeightPackOp`）将区域内的打包算子降为独立的 **`spine_init`** `LoweredFunc`，与前向的 `spine_region` 函数一起放进 `ir::Module`。

### 执行策略

```
// 无 tile loop，dispatch 时一次性执行的直通 prologue
for each sub_op in module_init.body():        # 跳过 cf.yield
  if sub_op is conv2d_mmt4d_pack_weight:
    emit spe_conv2d_mmt4d_pack_weight<Panel<T, nb, kb, perm_inner>>(...)  # 见该 op 的 strategy
```

- 初始化的 Tensor/ViewId 和持久缓冲区容量由 Bufferization 提供，lowering 保留预处理 DAG 的调用顺序。
  代码生成根据显式绑定及调用的张量读写解析 `weights[]` 和持久结果，不依靠参数相邻关系推导存储。
- 代码生成按名识别 `spine_init`，用与前向相同的结构化渲染器（注册表和显式读参数）把 `ir::Call` 翻译到 `SpineTileCompilerInit` 中，张量绑定至 `weights[]`/`constant_buffer[index]`。
  常量指针由统一内存池的规划偏移推导，不逐个 Pack 分配。
  初始化阶段按实际执行机器的架构和产物清单选择宿主命名空间（x86 使用标量，rv64 通过 HostArch 排除 IME），复用已按设备目标确定的打包分块、步幅和内存池布局。

---

## pd_op.parallel_dispatch / extract_tensor / insert_tensor（组边界与视图）

这三个**组结构算子**只描述分组结构，不执行计算，也不生成 spine-kernel 调用。

| pd_op | 角色 | lowering 处理 |
|---|---|---|
| `pd_op.parallel_dispatch` | 组边界。区域体表示一个组的计算，块参数为 `iter` 和各结果的全量输出缓冲区 | 驱动程序遍历该算子，以 `parallel_tile_sizes`/`num_threads` 属性作为分块决策和网格的唯一来源 |
| `pd_op.extract_tensor` | 输入 halo 视图。从 `source`（全量 DDR 输入）生成带 `{sizes, origin}` 的子视图 | Bufferization 映射到完整源张量的 ViewId，lowering 从属性中读取 halo 窗口 |
| `pd_op.insert_tensor` | 输出写回。`dest`（全量块参数）← `value`（计算子视图） | Bufferization 根据 dest/yield 连线映射完整输出 ViewId，lowering 和组合器使用稳定描述符 |

---

## pd_op.matmul_mmt4d_pack_weight（已接入 spe_pack）

`matmul_mmt4d_pack_weight` **已有** spine 路径，与卷积打包共用 `kWeightPack`，使用通用内核 `spe_pack`。
右操作数为二阶（rank-2），无须专用权重打包模板。
详见上文该算子专节（与 pd_op.conv2d_mmt4d_pack_weight 同级的矩阵乘法小节）和 spe_kernel.md 中的 spe_pack 一节。

- 分派：`MatmulMmt4dPackWeightOp → kWeightPack`（`tile_op_strategy.cc`）。
- lowering 由 `WeightPackOp::LowerMatmulPackWeight` 根据 `transB` 选择置换组合。
  - `transB=false`（rhs `[k,n]`）：`spe_pack<.., kb, nb, true, true>` → `[nc,kc,nb,kb]`
  - `transB=true`（rhs `[n,k]`）：`spe_pack<.., nb, kb, false, false>` → `[nc,kc,nb,kb]`
- `pd_op.module_init` 的初始化 lowering 与卷积打包共用同一循环，`LowerTileOpForPirOp(sub_op, ...)` 按算子类型自动分派。
  初始化段用统一的结构化渲染器生成代码，func_name（`spe_pack` / `spe_conv2d_mmt4d_pack_weight`）由 lowering 的 `spe.func_name` 决定。

## pd_op.matmul_mmt4d_constant

浮点列偏置使用 `ADD_BIAS_MINMAXCLIP`，省略裁剪操作数（中性边界），不用仅含偏置的掩码。
这是 TileCompiler 和 Default 共用的 K1/K3 产物契约，保留负输出，不隐含 ReLU。

INT8 常量 MatMul 支持有符号字节 REQUANT 输出或 FP16/FP32 DEQUANT 输出。
后者保留 `precision=int8`，普通模式使用实数 FP32 偏置和缩放因子、INT32 输入零点列校正及空输出零点。
输入打包、权重步幅和暂存空间按 INT8 元素大小计算，输出字节步幅和存储按结果 dtype 确定。
K3 的普通 DEQUANT 和普通 REQUANT 使用 `m16n32k16` 内核。安全的 HP DEQUANT 使用 `m32n32k16`/208，实数残差在裁剪和输出类型转换后相加。
缩放安全的常量 RHS REQUANT 选择现有 `m32n32k16` HP 内核，掩码为 224。
`colsum_colscale_hp` 生成 FP16 偏置和缩放因子，原偏置缺失时也会生成零偏置向量。校正量和输出零点折叠到偏置中。
lowering 转发特化后的量化后处理掩码，按实际参数 dtype 宽度计算偏置、缩放因子的块步幅和尾部暂存。
前端 MatMul/DQ 和完整的 Split/Add/DQ 融合遵循[前端规范化](frontend_canonicalization.md#matmul-dequantization-epilogue-fusion)中的近似与显式偏置准备规则。

Default 还允许动态量化的 I8 左操作数和对称 I8 常量权重使用 DEQUANT。Init 提升打包后的 RHS。
前向的 ColScale 和 ColSum 消费左操作数的动态缩放因子及零点，为现有的缩放和列校正槽位提供输入。
后处理以 FP32 计算，存储为 FP32 或只转换一次为 FP16。该形式使用 Default 中现有的 MMT4D 产物和布局。


程序级角色分析保留末轴常量投影左操作数的每个已确定行坐标，仅将新增的输出 N 坐标标记为通道。经过单例轴视图后不会将空间行重标为批次。
输入 K 通道契约与输出 N 独立。即使 reshape 的末尾收缩轴尚未解析，投影局部查询也可沿精确的一元、视图或置换关系解析未改变的行前缀。
混合或未知的非收缩角色推迟处理，广播冲突仍会失败。
外部按秩默认值和没有程序表的 AxisRoleInterface 保留矩阵回退规则，不覆盖生产者已确定的信息。


常量 RHS 在 `module_init` 打包，前向按 `[batch..., M, N]` 的各批次轴、M 块和 N 块执行。
每个批次的每个 M 块对原始左操作数 `[mb, K]` 打包一次，所有 N 块复用它。
M/N 尾块使用 `MakeOutputAxisBlock` 的有效长度。`mb/nb/kb` 来自特化。
输入和输出分别按绑定视图的完整逻辑坐标、字节偏移和行步幅寻址，输出 N 轴必须连续。

操作数布局与卷积族统一为 `(lhs, packed_rhs, bias, min, max, pad)`，后接量化槽位（`pd_op.matmul_mmt4d_constant_with_binary` 另接 `residual, res_scale?, res_zp?, out_scale?, out_zp?`）。
线性矩阵乘法没有空间窗口，填充值使用共用零向量。内核统一为 `spe_pack_v2` 和 `spe_mmt4d_v2` / `spe_mmt4d_quantize_v2`（带残差相加时为 `spe_mmt4d_add_v2` / `spe_mmt4d_add_quantize_v2`）。
偏置、上下界与量化准备保持原有 ABI。残差张量通过 SPMD 1:1 映射至全部输出轴，不进入常量准备列表。

搜索与 lowering 共用调度。保留每个批次轴的 output_axis，M/N 固定块大小分别为 `mb/nb`。
左操作数打包依赖批次和 M，计算依赖批次、M 和 N。一次左操作数打包占用的暂存空间计入 TCM，参数准备保持外提。

---

## pd_op.matmul_mmt4d（运行时 RHS）

### 算子概况

```
lhs  X  [batch..., M, K]      （transA 时最后两轴互换）
rhs  Y  [batch..., K, N]      （transB 时最后两轴互换）
bias    [N]                   （可省；epilogue 只描述按列向量）
out    Z  [batch..., M, N]
```

**算子契约与 `pd_op.matmul` 逐槽相同**，有九个操作数槽位（`lhs, rhs, bias, feature_scale,
feature_zp, weight_scale, weight_zp, out_scale, out_zp`，浮点精度下 3..8 为空）和 `transA` / `transB` / `precision`。
该算子用于**标记阶段**。
`pd_op.matmul` 在特化后只能是 `pd_op.matmul_mmt4d_constant`（右操作数为常量权重）或 `pd_op.matmul_mmt4d`（右操作数为运行时值）。
若通用 `pd_op.matmul` 在规划阶段仍存在，说明跳过了特化。注册表中没有对应条目，直接报错。

运行时 MatMul 的输出角色继承应用 `transA` 和 `transB` 后左操作数 M 与右操作数 N 的自由坐标，前导维度为矩阵批次坐标。
收缩轴不要求角色相同，也不能通过反向传播推断。因此 Q*K^T 保留两个位置轴，而概率与值特征相乘保留一个位置轴和一个特征轴。
常量权重投影保留已有特征签名。运行时 `MatmulMmt4dOp` 不声明与操作数无关的 `AxisRoleInterface`。
TileCompiler 运行时 lowering 要求操作数和输出秩相同，静态批次长度相同。
比较长度时按整数值判断，与 IR 表达式身份无关，仍不支持实际批次广播。
等形状残差的静态特征签名可通过精确矩阵关系约束外部左操作数 M 和右操作数 N 轴。
约束按输入轴保存并遵循 `transA`/`transB`，不能从结果推断 K 或输入批次角色。
未受约束的轴按秩回退，外部输入的所有使用者看到相同约束。
传播只能跨越保形的一元适配器，普通 reshape/transpose 和已确定的生产者签名仍构成边界。
非单例约束冲突、特征残差与显式位置分数矩阵相连时仍会失败，二元广播的角色相等规则不变。
即使 N 承担空间角色，显式逐轴规划约束仍使打包 N 的边界按 `nb` 对齐，末尾有效部分由现有内核截断。搜索和物化方案使用同一约束。

mmt4d 分块（`mb/nb/kb/perm_inner`）由特化阶段调用 `DecideInnerTileMMT4D` 一次决定并写入属性，lowering **只回放**这一决策，与卷积和常量矩阵乘法的约定相同。

### 执行策略

```
K  = lhs 的收缩维      kc = ceil(K / kb)      nc = ceil(N / nb)
for batch_coordinate in worker_batch_axes: # 各条前导轴分别循环
  spe_pack(rhs[batch_coordinate, :, tile_N] -> [nc,kc,nb,kb])       # 每个切片一次，被该切片所有 n-block 读
  for mi in [0, ceil(m_tile / mb)):
    spe_pack(lhs[batch_coordinate, mi*mb..] -> [1,kc,mb,kb])
    for ni in [0, ceil(n_tile / nb)):
      spe_mmt4d / spe_mmt4d_transb(packed A, packed B[ni], out[batch_coordinate, mi*mb, ni*nb], K, ...)
```

- RHS 打包通常读取 `[N,K]` 视图，模板块为 `(nb,kb)`，置换标志为 `(P,false)`，其中 P 是选定的矩阵布局。
  若 K 在元素级不连续、N 可证明连续且目标清单提供等价加速产物，lowering 改为读取 `[K,N]`，交换输入长度和字节步幅，使用 `(kb,nb,!P,true)`，保留源偏移和打包目标形状、块步幅。
  对 K3 FP16，这允许在转置存储视图上使用 `spe_pack<2,2,8,32,true,true>` 取代标量 `spe_pack<2,2,32,8,false,false>`。
  仍须执行 ABI 步幅检查，步幅未知或无等价产物时保留原通用标量路径。打包容量和调度不变。
  只使用有效 N 长度内的块，置换打包无须初始化未使用的预留容量。
- **两次打包都在组内**。常量形式的右操作数打包会被 `PrepackHoist` 提升至 `module_init`。
  运行时调度保留每个批次轴，再加 `mi / ni`，将两次打包与计算一同计价，打包后的 A/B 作为 `ScratchFootprint` 计入 TCM。
- 前导轴为批次轴，SPMD 将其 1:1 映射至输出分块，循环在分块内遍历对应切片。
- 运行时右操作数只读取当前分块的 N 区间，打包缓冲区以局部 `ni` 索引，后处理仍使用全局 `n_start`。
  物理打包容量包含 `ceil(N/nb) * nb` 的尾块填充，不能按未补齐的 N 计算预算。
- 常量 RHS 的预打包布局跨分块共享，仍按全局 `n_start / nb` 索引。

运行时 MatMul 通过增加固定 mb 的迭代次数支持 M 轴 halo。每次迭代打包一个 LHS 微块，裁剪其有效输出行。
`max_scale` 仍为一，RHS 打包容量不变。未声明 N 轴 halo，整块的 RHS 容量和流量仍使用名义 N。
在规划和 lowering 共用容量契约之前，不得启用列 halo。

### 违反即报错的约束

- 两个操作数的秩必须相同且 ≥ 2，前导批次轴必须逐轴相等。mmt4d 的分块映射是双射，没有广播规则。
- 只支持 `precision == "float"`。当前算法没有运行时整数 RHS 的准备与零点校正契约，即使编码参数为常量或零点为零也不支持。
  QDQ 绑定器在校验权重和改图前拒绝非初始化器 RHS，保留 DQ → 浮点 MatMul → Q，整条链仍由 TileCompiler 执行。
  常量权重仍可走 INT8 `pd_op.matmul_mmt4d_constant`。
- 偏置必须是逻辑 `[N]` 向量，算法的后处理只描述按列向量。
- ONNX Gemm 的非单位 `alpha` / `beta` 不进入本算法。

---

## pd_op.layer_norm

`axis` 默认为 -1，指定整个归一化后缀，并不限于单个维度。X 和主输出 Y 的秩、形状和 dtype 相同。
规范化后的轴为 `a` 时，`C=product(shape[a:])`，独立行数为 `product(shape[:a])`。
一阶张量或轴为零时只有一行。Gamma 和可选的 beta 覆盖完整逻辑后缀，前面允许有单例维。轴未对齐时，元素数相等不足以证明仿射兼容。
FP32/FP16 仿射参数与 X 同类型，七槽 INT8 形式保留外部 FP32 仿射参数和输入输出标量编码对。仍不支持额外的统计量结果。

### 前端融合与逻辑几何

对完整连续后缀执行保留维度的中心化平方归约时可直接融合。
已有的非末轴单轴分解表示为 Transpose（将归一化轴移至末尾）、后缀 LayerNorm（axis=-1）和逆 Transpose。
仿射参数的单例视图变形为对应向量。仍须满足原有的中间值私有、Pow 操作数有序、参数支配和图输出替换条件。
任何内部枢轴转置都必须保留归一化坐标和最终顺序。
参见[前端改写合法性](frontend_canonicalization.md#layernorm-rewrite-legality)。

### 所有权与物理存储

`LayerNormSpmdParallelInterface::FullOutputAxes` 声明所有后缀轴，只有独立的前缀轴映射到输出分块。
仿射和编码输入仍完整读取。这些约束仅作用于当前算子。LayerNorm 保留激活坐标角色，不会给下游 MatMul 或逐元素算子施加归约角色。
工作线程可切分前缀行、与相邻算子融合，但不得切分归一化后缀。

实际执行区域取 `IntersectRegions(iteration_region, defined_region)`。
证明时使用单独的矩形，将每条后缀轴扩展至完整逻辑区间，同时保持整个区域的空性。
`PointwiseRectangleGuard` 和 `VerifyPointwiseAccess` 必须证明完整的输入可用性和输出所有权。
若有效后缀不完整则拒绝执行。证明和 lowering 都不能把分配时的填充转为有效数据。

逻辑相邻不足以证明物理存储与 NC 兼容。特征和输出各自的所有非单例后缀步幅，必须等于行主序的后缀乘积乘以同一个正通道步长。
输入与输出的通道步长可不同，前缀行距保持独立。仿射参数要求单位步长。单例维的步幅不改变地址。
`AcceptsSectionStorage` 在建立别名或重定向写入前检查实际的输入、输出及仿射槽位。
Bufferization 阶段会物化未通过检查的输入别名，或按事务整体拒绝区段重定向。lowering 会再次验证物理存储，不增加允许的别名类型。

### lowering 与预算

`LowerLayerNormalization` 批量处理最后一个前缀坐标，显式循环遍历更早的前缀坐标。轴为零时直接生成一行，无须索引前缀轴。
每次调用从绑定的输入输出存储分别推导字节偏移、行步幅和通道步幅。Gamma 的物理布局是稠密 C 向量。
缺少 beta 时，在尝试绑定该槽位前就生成空指针和零偏移。
原有 `MakeSpeCall` 契约提供全部 16 个浮点或 20 个 INT8 读参数和输出写依赖，CodeGen 仅按注册表生成调用。

标量和 RVV 的 `spe_layernorm_nc` 沿用 FP32 矩方差公式 `E[x^2]-mean^2`，C>1 时减法和平方根使用双精度。
相消误差的限制和 C=1 时的行为不变，见[内核契约](../okf-helper/references/nn.md#spe_layernorm_nc)。
浮点工作空间未使用，可为空，预算为零字节。
INT8 使用 `spe_layernorm_quantize_nc<int8_t>`，转换路径为 S8 → FP16 → S8，使用外部 FP32 仿射参数、三段各含 C 个元素的 FP16 工作空间以及现有舍入边界。
分配和经过校验的逐线程 `6*C` 预算共用 `LayernormQuantizeWorkspaceElements(C)`。
无法满足最低预算时显式失败，不能切分后缀绕过检查。

固定工作量按完整后缀 C 和物化前缀行计量，包括有界前缀 halo。浮点特征计两次读取，INT8 计一次 S8 特征读取。
算术量沿用逐元素和逐行估算，INT8 仿射参数转换按前缀循环中实际的内核调用次数计价。该声明只计特征操作数 0，仿射和编码边界的计量不变。
不引入校准后的延迟、宏循环选择或性能结论。

## Softmax 与 LogSoftmax 共用的调度

两个算子共用 `SoftmaxSpmdParallelInterface` 和 `LowerSoftmax`。归约轴保持完整，独立轴分配给各工作线程。
即使末维长度为一，扩展入口也只由规范化后的归约轴决定。末轴归约时 CN 批量处理 `[c,n]` 的行。
其余轴归约时 NC 批量处理 `[n,c]` 连续的末轴列。在两种布局中，`n` 均为归约长度，`c` 为有效的独立分布数。其他轴保留显式循环。

对 NC，特化阶段通过 `DecideSoftmaxColumnTile` 选择 `column_tile`，受每核 TCM 容量限制。
预算与 lowering 都取 `min(column_tile, logical_last_extent)` 作为列容量，每次调用裁剪其有效宽度。
`SoftmaxWorkspaceElements` 给出统一分配契约。
NC 需要 `column_capacity * (n+1)` 个 float，CN 需要 `n+8` 个 float，其中包含 RVV FP16 的行最大值槽位。
每个工作线程在串行调用间复用工作空间。

LogSoftmax 暂存中心化的 FP32 logits，计算其指数和后写入 `x-max-log(sum)`。
两个算子都降为 `spekernel_ext` 的调用，使用两个独立的字节步幅数组及末尾的 `(c,n,workspace)` 参数。
输入分段存储仍要求从归约轴开始的整个后缀连续。引用旧扩展签名的包须重新导出。

## 根据布局执行 int8 Add

常规 lowering 通过 `MakePointwise2DLoopNest` 将矩形规范化一次，再通过 `Binary2DCall` 生成调用。
常规函数优化完成后，`PointwiseExecutionPass` 读取该实际调用的几何、字节地址、编码和内核属性。
`ResolvePointwiseExecutionProfile` 与代码生成共用 `KernelAbi` 选择器，仅启用已校准的 K3 RVV 有符号 int8、逐张量、无广播 Add 实现。
`TargetCapabilities` 只记录硬件信息，不保存 Add 专用配置。边界未知、实现不受支持或输入输出可能有别名时保留直接执行。

`PointwiseExecutionPlan` 对紧凑行块进行排序。
每个非连续操作数通过 `spe_memcpy2d<1>` 独立复制，稠密操作数沿用已有 DDR/TCM 视图。跨步输出先使用紧凑 TCM，再写回。
该优化依据整个组的物理暂存布局筛选候选，只替换对应调用点。常规 `eltwise.cc` 不接收或回放方案。
组、线程网格、输出窗口、编码、冻结调度、分段缓冲区、偏移和行距均不变。

几何证明使用实际外围 For 的下界和长度，只枚举行数和列数引用的变量。常量几何无须枚举。证明预算为 4096 个点，未知或更大的域保留直接调用。
此上限用于控制编译开销，不是性能阈值。该策略不展平广播或有效列宽变化的情形。

每个展平后的 int8 Add 区间生成一个长度为 VLMAX 整数倍的主调用和一个单独受保护、至多含 VLMAX 个元素的尾部调用。
当前 e8,m2 Add ABI 的 VLMAX 为 `2 * VlenBytes()`。
这样可避免已有浮点回退在长度不对齐时按过期 VL 读取输入，量化参数和算术规则不变。长度为零时两次调用均不执行。
生成的调用带有 `spe.pointwise_row_chunk` 和 `spe.pointwise_stage_mask` 诊断信息（左操作数、右操作数和输出的标志位）。

### DepthToSpace 物化

`pd_op.depth_to_space` 是原子四阶布局操作，区别于 reshape 别名和普通轴置换。
支持 DCR（ONNX 默认）和 CRD，要求静态几何尺寸和 `blocksize` 为正。
导入时根据保留的节点域，为 ONNX 域节点记录 NCHW，为 ORT 内部 NHWC 节点记录 NHWC，并设置对应的批次、空间和通道结果角色。
EP 能力检查、后端分派和导入通过 `paddle/frontend/op_utils.h` 共用形状、溢出、属性和 dtype 校验。
支持 f32/f16/s8/u8/s32，输入输出类型须相同。EP 为 Default 和 TileCompiler 声明支持该算子。
Default 自有原生字节复制分派，本节说明保持不变的 TileCompiler lowering。

`LowerDepthToSpace` 遍历 `(n,c,h,dh,dw)`，每次调用现有 `spe_memcpy2d` 复制 W 个跨步元素。
DCR 的输入通道为 `(dh*b+dw)*C+c`，CRD 为 `c*b*b+dh*b+dw`，目标坐标为 `(n,c,h*b+dh,w*b+dw)`。
物理地址由布局轴和绑定存储的步幅确定。此路径不放宽 reshape 角色规则，不新增优化阶段、内核 ABI、TCM 暂存或模型专用特化。
初始策略优先控制实现范围，暂未优化并行复制性能。

### 声明的布局决定 Resize 结果角色

TileCompiler 的 `pd_op.resize2d` 根据显式 `data_format` 确定四阶输出角色，与 DepthToSpace 共用已验证布局的角色辅助函数，不按逐元素一元规则继承角色。
图输入可以保持 NCHW，通过单通道元数据 reshape 到达 NHWC Resize。图输入按秩回退的规则无法识别此适配器的布局。
Resize 声明的布局决定自身结果及后续 Add 的角色。严格的 reshape、广播一致性检查和图输入默认行为均不变。
Resize 能力声明和 lowering 仍只支持 NHWC，共用角色辅助函数不扩大支持范围。
共用前端还为 Default 的 `resize1d`/`resize3d` 分别指定显式 NWC/NDHWC 角色，两个算子均无 TileCompiler SPMD 接口或 lowering。

### 单轴置换的通用复制路径

声明与 lowering 共用 `PermuteMoveAdmissible` 判断是否采用专用二维转置族。
重排靠前的轴且尾部存在非单例维时，不能假定 `spe_permute` 支持任意内轴步幅。
此时改用已有的 `CopyRegion`，通过同一双射访问描述符校验输入输出，证明共有连续后缀后使用 `spe_memcpy2d`，其他轴以循环遍历。
不增加内核 ABI 或临时缓冲区。
此路径沿用未声明数据搬移族的通用成本规则，组边界统计 DDR 读写，内部边统计 C 级读写，按输出元素数计搬移工作量。
专用转置族的暂存空间和调度不适用于该路径。

Softmax 和 LogSoftmax 的输出保留输入轴角色。完整归约长度是局部算子约束，不传播为 `kReduce` 角色。
两个算子都通过 `SpmdParallelInterface::FullOutputAxes` 声明归一化轴，策略搜索和冻结窗口校验保持该输出轴完整，并分配独立轴。
因此沿不同轴归一化的分支可以逐元素汇合，无须放宽布局冲突检查。分块不兼容的分支仍分别成组。
LayerNorm 同样保留激活坐标，其完整行约束只在 FullOutputAxes、调度和 lowering 覆盖检查中生效，残差汇合不会继承 Reduce 标签。
常量投影的局部行查询可穿过同形状的 LayerNorm 激活操作数零，以证明已有行坐标。只有投影指定其收缩特征轴的角色。
保留行角色混合或特征视图缺少锚点时仍拒绝。

旧版 ONNX LogSoftmax 后缀语义在选择策略前规范化为显式 reshape。
因此无论 ONNX 版本如何，lowering 契约都只有一条归约轴。
Softmax 降为 `spekernel_ext::spe_softmax_nc/cn`，LogSoftmax 降为 `spekernel_ext::spe_log_softmax_nc/cn`，直接计算 `x - max(x) - log(sum(exp(x - max(x))))`。
后者不物化已舍入的 FP16 概率，因此有限的大 logit 差值不会因概率下溢而变为负无穷。两者使用上述相同的工作空间和受 TCM 限制的列策略。

`LowerSoftmax` 在为两个算子生成调用前先证明归约轴归属完整，只遍历工作线程的有效输出矩形。
CN 批量处理相邻的行轴，输入输出各用独立的字节行距。一阶输入使用一行。
NC 批量处理连续末轴列，归约行距独立，`c=min(column_tile, remaining_live_columns)`。
其他独立轴保留显式循环，以保留物理切片间隙。非零原点使用绑定的存储映射。非活跃线程的指针和调用都受保护。
对 `[1,512,512]` 和八个工作线程，按行或列切分可分别得到 `[1,64,512]` 或 `[1,512,64]`，无须模型专用规则。

## ConvTranspose

共用前端将 `pd_op.conv{1,2,3}d_transpose` 特化为与维数匹配的 `Conv{1,2,3}dTransposeMmt4dOp` 和 `Conv{1,2,3}dTransposeMmt4dPackWeightOp`。
Default 使用全部三种静态维数，TileCompiler 只接受现有 2D 族。共用构造器检查各语义秩并保留实际激活秩。
常量权重按 IO[spatial] 排列，特化前规范化分组、前后填充、膨胀率和已解析的输出域。浮点偏置转为 FP32，可选裁剪边界保持标量。
常量权重的 DQ 和打包共用模块初始化，不符合条件的 QDQ 保留在浮点计算两侧。对称 QDQ 使用原生 INT8 契约。
见[前端规范化](frontend_canonicalization.md#convtranspose-import)和[量化契约](qdq_lowering.md#native-int8-convtranspose)。

FP32（perm_inner=true）初始化打包得到 `[G, T, ceil(OCg/nb), ceil(ICg/kb), kb, nb]`，T 为空间卷积核各维之积。
FP16 的内部布局为 `[nb,kb]`。每个采样点独立补齐输出通道，归约长度为 ICg，与 T 无关。
常量准备和权重复制阶段均能识别新的打包方式，因此模块初始化只重排一次 IOHW，无须额外生成等大的重排张量。

`DecideConvTransposeMmt4d(dtype)` 在常量准备前冻结 `matrix_kernel`、`pack_pad_row` 和 mb/nb/kb/perm_inner。
dtype 决定公共矩阵布局，硬件及构建能力决定实际采用的架构。两个族都有公共标量实例。

| dtype / 列数据 | 矩阵 | 分块 / RHS 内部顺序 | 特征打包 |
|---|---|---|---|
| FP16 | 公共 `spe_mmt4d`，NONE，标量/IME2 | 16x32x8 / `[nb,kb]` | 公共 16x8，完整零行 |
| FP32 | 公共 `spe_mmt4d_transb`，NONE，标量/RVV | 8x32x8 / `[kb,nb]` | 公共 8x8，标量或动态 VL 的 RVV |
| INT8 / INT32 | 公共 `spe_mmt4d_quantize`，NONE，标量/IME2 | 16x32x16 / `[nb,kb]` | 公共 16x16，完整输入零点行 |

全部特征打包都使用公共 `spekernel::spe_pack` 和九参数字节 memref 契约。
公共 2/4 字节 8x8 false/false RVV 实例不依赖 VLEN，支持任意 K 行距。
共用产物选择器对旧版 RVV/IME2 实例仍要求连续。无须额外的打包命名空间属性或扩展入口。
FP16 在所有目标上预留对齐的 Kp 零行，以匹配 IME2 的整行填充读取。调度和 lowering 通过共用暂存方案计入其成本。
矩阵选择与容量无关，最小方案超出可用 TCM 时抛出 ResourceExhausted。不保留较小的私有矩阵布局作为资源不足时的回退。

lowering 只生成公共的 15 参数矩阵 ABI，为 NONE 提供已声明的浮点后处理对象。INT8 只在该对象中提供逐采样点列和校正。
浮点偏置和裁剪在 FP32 重叠累加后执行，原生 INT8 偏置、缩放和再量化在 INT32 重叠累加后执行。计算吞吐量按实际选中的产物估算。
公共标量使用通用速率，实际 IME2 使用对应的 FP16/INT8 矩阵速率，并遵守编译能力掩码。
对浮点输入，完整 K 的 FP32 累加只舍入一次至列数据 dtype。不同公共架构的归约顺序无须保证逐位相同。

对于 NHWC、单组、输入和输出均为 INT8 的二维反卷积，若两轴分别满足核大小等于步长、膨胀率为一、四边零填充且逻辑输出尺寸恰好为输入尺寸乘步长，每个输出元素只收到一个采样点的贡献。
此时卷积核行由输出行取模确定，各卷积核列分别负责互不相交的输出列。矩阵仍使用相同的列和校正，直接从 INT32 列块调用原有再量化后处理，无须清零累加器或执行 col2im。
输出窗口可以从任意列开始。对每个相位先计算裁剪后的输入区间 `[begin, end)`，空区间跳过打包、权重读取、矩阵和写回。
首列坐标为 `begin * SW + kw`，使用输出视图计算首地址，像素间距为输出视图的 W 步长乘 `SW`，只写有效通道。

其余情形保留有序累加。每个浮点输出行和通道分块执行一次以下计算。
原生 INT8 使用 i32 列数据和状态、x_zp 填充及逐采样点校正，最后只做一次缩放、归一化偏置和再量化。

```
clear FP16 aligned zero row (when needed) and FP32 accumulator
for each kernel row contributing to this output row:
    for each kernel column with a nonempty input interval:
        pack NHWC input channels -> [mc,kc,mb,kb]
        copy this group's tap/N weight block to TCM
        packed MMT4D -> one tap's T-typed column values
        col2im: accumulator += float(column)
finalize: FP32 bias / clip -> one cast -> pitched output store
```

形成输入指针前先按步长整除性和原输入边界排除无效卷积核行。
`KH=SH,DH=1` 时，输出相位直接选出唯一可能的卷积核行，因此 K8S8 每个输出行至多执行八次 GEMM。
在任何打包或 GEMM 之前，先将列区间裁剪到原输入域和本线程负责的输出域。每次 GEMM 都完成整个输入通道归约。
FP16 对每次 GEMM 的贡献只转换一次，后续重叠累加保持 FP32。
缺省裁剪边界使用真正的 FP32 无穷值，保留最终类型转换的溢出行为，不静默饱和到 FP16 有限值范围。
偏置只应用一次，包括没有收到任何贡献的输出填充或显式扩展位置。

选择固定 col2im 要求输入输出 dtype 对和几何配置已注册，且膨胀率为一。
固定和通用调用均显式携带 `spe.dtype` 和 `spe.out_dtype`。
浮点路径使用 F16/F32 或 F32/F32，原生 INT8 通过相同的双类型模板族使用 I32/I32。
必需的固定族为 K2S2、K3S3、K4S4、K8S8、K1X4S1X1 和 K1X8S1X8。其他允许的几何配置使用相同契约的通用运行时内核。
沿用通用分组的输出通道对齐规则。一个工作线程可负责多个完整组，lowering 循环遍历这些组。
权重偏移显式遵循 `[group,tap,nc,kc,kb,nb]`，不使用普通卷积的权重块公式。

输入为物化的 DDR 组边界。输出块保持独立所有权，可有任意物理 H/W 行距，C 必须连续。所有临时存储均由共用调度管理，无须无界列工作空间。
最小占用量或回放占用量超过可用 TCM 时抛出 ResourceExhausted，报告分块、ICg、所需与可用字节数，不在编译期回退。

<a id="default-convtranspose-execution"></a>

### Default 的 ConvTranspose 执行

Default 负责完整的 `(batch, group, depth, height, width-tile, channel-block)` 输出条带。
宽度分块至多为选定矩阵的一个 M 块，因此暂存空间有界，与输入输出图像大小及步长无关。各执行单元只清零一次 FP32 或 I32 累加区。
对深度、H 和 W 上的每个有效采样点，先打包有贡献且通道连续的输入行，执行公共的完整 K 矩阵运算并写入临时列块，再调用已有的单采样点 col2im。
全部贡献累加后，一次最终处理写入偏置和裁剪结果，或缩放、偏置和 RNE 的结果，包括输出域空洞。深度是独立的调度循环，有自身的步长、膨胀率和填充。
仅在内核调用时将 1D 映射到高度为一的情形，或选择 3D 深度切片。保留实际批次、深度、高度和宽度的字节步幅。

打包权重和量化元数据由模块初始化负责，运行时偏置仍在运行时提供。分派只管理内核指针和几何信息。
外部规划的逐线程工作空间存放特征打包结果、列数据、累加区和对齐的 Kp 填充行，不物化完整 im2col 或插零特征张量。
上述公共 dtype 和块大小组合保持不变，包括目标缺少加速内核时的标量回退。此回退不代表任何性能结论。
TileCompiler 只对自身消费者执行暂存容量检查，Default 按常规工作空间计算大小。


## 带掩码的注意力整体算子

四输入 `pd_op.attention` 和五输入 `pd_op.swin_attention` 分别保留一次和两次有序分数相加。
共用前端校验要求四阶自注意力及可广播到 `[B,H,S,S]` 的同 dtype 掩码。Attention 携带三个或四个实际描述符。
SwinAttention 有独立的 Prepare/Forward 符号，必须提供五个描述符。
两者都复用整体算子注册表、完整字节步幅视图和按查询行划分工作线程的策略。原有无掩码三输入 ABI 仍有效。
