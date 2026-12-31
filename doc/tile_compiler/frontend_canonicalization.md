# 前端的张量、池化和线性运算规范化

`RunPassesFrontendCommon` 在算法特化、分组和 Bufferization 之前对通用 PIR 运行这些变换。
变换只依赖形状和算术约定，不依赖模型名称、kernel 分块大小或目标硬件的几何参数。

共享的 PIR 导入器将 `com.microsoft::DynamicQuantizeMatMul` v1 展开。
对激活值使用 INT8 `pd_op.dynamic_quantize_linear` 和 `pd_op.dequantize_linear`，对权重使用源整数类型的 `pd_op.dequantize_linear`。
按列编码时使用权重的最后一个轴。若省略权重零点，DQ 导入器会将其显式补齐。两个解码结果与可选的列偏置一起传给浮点 `pd_op.matmul`。
Default 可直接执行这种形式。对于对称量化的常量 INT8 权重，其 QDQ 变换可将两个输入的解码同时绑定到 INT8 MatMul。
Default 支持 `out_dtype=FLOAT32` 和 `out_dtype=FLOAT16`。ONNX v1 复合算子产生 FP32 结果。
如果该结果仅供一个转为 FP16 的 Cast 使用，Default 可将 Cast 折叠到最终写回操作中。其他使用方及图输出仍保留 FP32 值。
TileCompiler 不对运行时动态量化算子做 lowering。

## 前端整数属性

ONNX 导入器和带类型的 PIR 构建器可能用不同位宽存储同一整数。前端匹配器通过 `pass_utils.h` 中的共享读取函数比较整数值，无需缩窄位宽。
数组读取函数支持 32 位和 64 位元素，也支持二者混用的数组。若算子使用 `IntArrayAttribute` 保存形状等参数，读取函数也能解析。
提供默认值的匹配器会区分属性缺失和属性格式错误。

## 归约规范化与相邻归约融合

ReduceMean、ReduceMax 和 ReduceSum 将 ONNX 属性或不可变 INT64 输入指定的归约轴统一表示为整数数组 `axis`，并用布尔值 `keepdim` 表示是否保留维度。
能力检查读取图中初始化器的实际数据。导入时通过 TensorDataContext 访问图持有的字节数据，确认输入确属初始化器，并严格核对字节数和秩。仅有常量标记还不够。
负轴会被规范化，重复或越界的轴会被拒绝。若未请求 noop，空轴列表表示所有轴。这条路径不调用 SpineGraphTransformer。
秩已知时保留符号维度，具体形状推导和符号形状推导对逻辑标量输出的处理一致。
通用 PIR 构建器可将轴显式表示为一维 INT64 `pd_op.assign_value` 操作数，两种推导路径都能对其解码。

ArgMax 和 ArgMin 使用一个固定的 `int64_t axis` 属性以及两个布尔属性 `keepdims` 和 `select_last_index`。
导入时显式补齐 ONNX 默认值 axis=0、keepdims=true、select_last_index=false，并将输出类型设为 I64。
通用 PIR 的输出类型仍由独立的算子定义属性指定，Default 对 ONNX 的准入范围不变。
旧版 CINN 转换仍接受常量轴操作数，但其算子在出现相同极值时只取第一个索引，无法实现选择最后一个索引的语义。

AdjacentReductionFusion 在初次形状推导之后、匹配 SE 复合算子之前运行。
只有直接相连、浮点类型和 keepdim 模式均相同的两个 Mean 或两个 Max 才能合并。第一个结果必须仅有一处使用，且不能是图输出。
遍历不会跨越 Q/DQ、Cast 或视图。如果归约会移除轴，先根据仍保留的原始轴列表映射第二阶段的轴，再求并集。
合并后的轴必须连续，以免两个原本合法的 TileCompiler 算子合并后超出支持范围。变换会验证最终形状不变，并保留第二个 SSA 结果的所有外部句柄。
keepdim 模式不同的算子保持独立。合并 Mean 可能改变浮点运算的结合顺序以及中间结果的半精度舍入，验证时采用相应数据类型的常规容差，无需逐位相同。
例如 keepdims=false 时，先沿原始轴 3 再沿轴 2 归约，合并后为 {2,3}。从 NCHW 转换为 NHWC 后，同一条链可能变成 {1,2}。
改写以实际导入的轴为准，不使用特定模型的坐标。移除中间的浮点求和可能使原本可观察到的溢出消失，因此 Sum 链保持独立，原生 ReduceSum 的执行不受影响。

两个后端仍共用 SE 的空间 Mean/Conv/激活/Conv/激活/Mul 匹配器。相邻归约融合不会跨越 QDQ。
只有当 INT8 边界完整时，单独的 SE 复合算子策略才允许将内部计算提升到半精度。

## Split 和 Slice 参数

SpineGraph 的 Split 导入后包含一个数据操作数和一组平铺的稠密结果。可读取的常量分段输入与旧版 `split` 属性都使用已有的 `split` 数组。
隐式均分会记录 `num`，ONNX `num_outputs` 则保留向上取整的分段长度，最后一段可以较短。
具体形状推导与符号形状推导都区分这两种情况，保留未切分的维度，并在运行时形状确定后重新计算隐式分段。
仅用于符号推导的导入在缺少初始化器数据时会保留分段操作数和声明的结果长度。为 Default 导入可执行图时，分段数据必须不可变且可读。

Slice 将不可变的 INT32/INT64 参数输入或旧版属性折叠为 `axes`、`starts`、`ends` 和 `strides`。
省略的轴和步长采用 ONNX 默认值。
`common::NormalizeSliceRange` 负责按步长符号限制范围、处理负索引和零长度维度，并以避免溢出的方式计算长度，支持 INT64 哨兵值。
静态正步长区间仍在导入时规范化，以满足现有 TileCompiler 视图和前端融合的约定。负步长和符号维度上的边界值会保留原值，直至维度确定。
具体形状推导、符号形状推导和原生派发共用这套规则。Default 支持上述形式及空结果。TileCompiler 仍只接受静态、正步长且结果非空的已有情形。
仍不支持运行时提供边界张量，改变数据形状也不会修改边界元数据。

Concat 保留平铺的可变数量数据操作数。具体形状推导保留未知的拼接轴长度，并检查秩、数据类型及其他轴上已知的维度。
原生 Split、Concat 和 Slice 对 1、2、4 字节元素逐位保留存储内容，不执行量化转换。
现有 QDQ 变换可根据各自的证明条件保留显式 Q/DQ，或移动编码边界。

## Pad、Tile 和 Expand 参数

ONNX 全局白名单注册了 Pad、Tile 和 Expand，供图划分使用。各后端编译分区时会检查自身的执行约束。
Default 的准入检查与 PIR 导入共用初始化器检查和形状规则。ONNX Pad 先列出所有轴的起始端填充量，再列出所有轴的末端填充量。
导入时按逻辑轴顺序将各轴的起始端和末端填充量成对排列，若提供了可选的轴向量，则按该向量分配。每个轴都先裁剪，再按要求填充。属性中保存带类型的填充常量。
INT64 填充值保留原始整数值，浮点填充值保留原始位模式，包括零的符号。

Tile 将不可变的 INT64 重复次数向量折叠到 `repeat_times` 中。
若 Expand 的形状不可变、秩与输入兼容，且导入时能通过广播确定所有重复次数，也可使用同一算子。具体形状推导和 Default 派发都会检查结果维度。
Default 按解析出的源布局和目标布局复制张量数据。这些 PIR 算子都有对应的 Default 派发实现。

## GridSample 导入

导入器在 ONNX 图中将 X 和 Y 解析为 NCHW，在 ORT 内部 NHWC 域中则解析为 NHWC。
两种布局的网格都保留 `[N,Hout,Wout,2]` 坐标。
导入器将 ONNX 的 `linear`（opset 20 及以上）和 `bilinear`（opset 16）映射为 PIR 的 `bilinear`，并将 ONNX 的 `align_corners` 标志显式表示为布尔值，默认为 false。
Microsoft GridSample v1 使用 opset 16 的模式名称，要求 X 和网格的数据类型一致。
两个后端都能使用生成的 `pd_op.grid_sample`。

<a id="native-gather-logical-rank"></a>

## 原生 Gather 的逻辑秩

ONNX Gather 导入为原生算子，保留原有的两个操作数和常量索引数据，包括负索引。生成算子前会确认索引确属常量，严格核对数据大小，并逐一检查索引是否越界。

AttentionFusion 及其缩放因子吸收完成后，ScalarGatherToSlice 只改写显式标有 `index_is_scalar:true` 且已核实初始化器字节数据的 Gather。
它按原类型精确读取 i32/i64，先检查边界，再规范化负索引。
随后创建与输入同秩的 Slice，参数为 `starts=[i]`、`ends=[i+1]`、`axes=[axis]`、`strides=[1]`，再通过静态 Reshape 移除该长度为 1 的轴。
首次 TensorViewCanonicalize 和现有的保留图输出的 DCE 负责清理冗余视图。真正的 `[1]` 向量索引和多维索引仍使用原生 Gather。
若索引数据缺失或只能在运行时获取、属性不受支持，或形状、数据类型、布局、LoD、偏移量等元数据不一致，则不改写。
共享输入和索引的其他使用方不受影响，结果的所有使用方和已导出的输出句柄都会指向替换结果。此改写具有幂等性，不扩大准入范围。

对于秩为零的索引，导入器设置 `index_is_scalar`，并保留空的 PIR 形状。已有 PIR 也可显式标记用作标量载体的 `[1]` 张量。
标记为 false 或缺失时，保留操作数的索引形状。这项元数据仅作用于当前算子，不会改变其他使用方所见的初始化器张量类型。静态和符号形状推导采用相同的标量标记与轴检查。
通用构建器将形状推导交给静态 InferMeta，使用静态整数轴属性，无需第三个张量操作数。
修改算子定义时，更新 `ops.yaml` 后运行 `gen_generic_op.py` 重新生成 `pd_op.h`。
Gather 的构图策略和两种推断函数在[推断规则表](../../src/paddle/fluid_meta/pir/dialect/operator/interface/infer_rule.cc)中登记。

后端通过显式的输出轴 SPMD 映射和支持步幅的 Gather kernel 保持这一逻辑秩约定。
具体定义和限制见[原生 Gather](op_strategy.md#native-constant-gather-import)。

## 静态切片反向传播

[SlicePropagation](../../src/paddle/fluid_meta/pir/transforms/general/slice_propagation_pass.cc)
运行在 Default 和 TileCompiler 共享的结构优化阶段。标量 Gather 先转成保秩 Slice 和降秩 Reshape。
SliceToSplit 和 ConcatSliceElimination 先处理完整分段，DCE 清除量化融合留下的无用 DQ。
随后按实际使用次数判断哪些中间结果可以缩小。MatMul 视图折叠、目标特化、权重准备和调度读取缩小后的形状。

起点是静态正维度、单轴、单位步长的非空真子区间。复用 SliceToSplit 的区间规范化和类型检查。
逆拓扑遍历时，每条数据输入边提出所需区间。只有所有使用位置都要求相同的轴、起止位置且该值没有导出时，
才向生产者传播。未匹配的用途、区间冲突和图输出均保留完整值。正向重建时，在这些边界按需插入 Slice，
同一来源的相同区间只切一次。原图输出的秩、元素类型和顺序保持不变。

| 算子 | 可传播条件 |
| --- | --- |
| 逐元素与 Cast | 复用逐元素算子表的保轴和广播规则。按尾轴对齐，缺失轴和广播长度为 1 的轴不切。两个不同输入都需要新增切片且没有上游计算可缩小时，保留原算子。 |
| MatMul / Gemm | 右侧为二维常量，左侧不转置，偏置为空或一维列偏置。只缩小左侧批次或行轴，保持收缩轴、输出列和权重编码。 |
| LayerNorm / Softmax | LayerNorm 只允许归一化后缀之前的轴，缺省从最后一轴归一化。Softmax 保持完整归一化轴。 |
| Transpose / Reshape | Transpose 逆映射排列。静态 Reshape 需要切片轴长度与其后维度乘积分别相同，重建时更新目标形状。仅移动 Reshape 不节省计算，保留原切片。 |
| 激活 Q/DQ | 静态逐张量编码保留显式量化、反量化、再量化及已融合 INT8 算子的参数和精度属性。逐通道权重不随行裁剪。 |

TileCompiler 在矩阵特化后推导批次、空间和通道轴。把 Slice 移到外部输入和残差汇合点之间，可能切断原有的轴约束。
共享前端在向上游提出切片需求前，先检查以下条件。无法确认时保留原计算范围，两个后端沿用同一规则。

- 多元素区间只从末端 Slice 或后面仅接单用途保轴逐元素链的 Slice 开始传播。这允许末端 DQ，同时避免改变下游汇合点的行轴角色。
- 二元算子的两个输入不同时，需裁剪的分支应能追溯到内部投影、Attention、LayerNorm 或广播计算。图输入、常量、运行时权重的 MatMul 及其保轴链会阻止传播。若两条边都需裁剪，只允许长度为 1 的区间。
- MatMul 缩小后，除收缩轴外至多保留一个长度大于 1 的输入轴，避免后续 MatmulRows 将批次和空间轴折叠到一起。

动态量化、动态形状、不支持的量化粒度、融合 Attention 和未知算子均为传播边界。
例如两个分支分别输出首行和其余各行时，合并需求覆盖完整输入，不能只为首行缩小共享生产者。
本变换不改变算子准入、内存别名或线程同步协议。边界 Slice 仍由各后端按常规路径实现。

## Concat 中来自 Slice 的空输入

当实现后端负责优化时，`SpineGraphTransformer` 在折叠常量形状元数据之后、按后端划分图之前运行 `EliminateEmptyConcatInputs(graph)`。
必须在这里处理，否则空 Slice 会在 PIR 导入前将图切开。此变换不会启用 DefaultImpl 融合，也不会改变 PIR 变换的顺序。

改写适用于标准域中的 Concat，要求静态输出的各维长度为正，输入的类型、秩和非拼接轴维度一致，并在规范化后的拼接轴上校验长度之和与输出严格相等。
仅当零长度操作数来自标准域的 Slice，且可从图中已导入的不可变初始化器数据中读取常量 INT32/INT64 的 starts、ends、axes 和 steps 时，才能移除该操作数。
允许覆盖的输入默认值不能用于常量折叠。
改写依据 [ONNX Slice 规范](https://onnx.ai/onnx/operators/onnx__Slice.html) 推导完整的结果形状，涵盖负轴、负索引、按步长符号限制范围以及省略 axes 或 steps 的情形。
推导形状必须与声明的元数据完全相同，且在 Concat 轴上长度为零。
若生产者未知、零长度形状信息已过时、折叠后的步长冲突、数据格式错误、轴重复、步长为零，或形状是动态的，则保持原状。
整数长度计算会避免溢出，即使步长为 `INT64_MIN` 也能正确处理。

若反向 Slice 的结束位置是 `INT32_MAX` 或 `INT64_MAX`，则保持原状。
ORT 运行时辅助函数对这些正哨兵值的解释与 ONNX 的反向范围截断规则不同。该改写不处理这一独立的运行时差异。所有输入均为空的拼接也保持原状。

原有的 Concat 输出标识保持不变，包括作为图输出时。若只剩一个操作数，则由现有 PIR 恒等变换清理逻辑处理。操作数的使用方索引会重新构建，重复输入也计算在内。
只有在改写后不再有任何使用方的 Slice 才会被移除。若 Slice 结果已导出或另有分支使用，则保留其生产者，仍接受常规能力检查。
这条局部等价规则只适用于 Slice 和 Concat，不提供通用的空张量推导或运行时支持。

<a id="convtranspose-import"></a>

## ConvTranspose 导入

`paddle/common/conv_transpose_geometry.h` 中的 `ResolveConvTransposeGeometry` 负责计算并校验静态 1D、2D、3D 几何参数，供后端准入检查、SpineGraph 导入、infermeta 和符号形状推导共用。
Default 接受各维长度为正且通道在末尾的激活张量、IO[spatial] 格式的常量权重、类型匹配的 FP16/FP32 输入和结果、完整的输入通道分组，以及可选且与输出匹配的 `[Cout]` 偏置。
偏置可以是运行时操作数。Default 允许批量大小和空间维度动态变化。TileCompiler 要求静态四维形状。
特化之前会拒绝运行时权重、格式错误的元数据以及与推导结果不一致的输出声明。ORT 完成布局转换后，由 `com.ms.internal.nhwc` 域确定通道在末尾的布局。
标准域的 SpineGraph 必须显式声明 NWC、NHWC 或 NDHWC。不能仅凭秩重新解释通道在前的 ONNX 张量。

常量权重可直接来自浮点初始化器，也可由受支持的 `DequantizeLinear` 对整数数据、缩放因子及可选零点的初始化器进行反量化得到。
共享判定函数 `SupportsQdq` 接收源 `QdqFormat`，检查存储类型、缩放因子类型、除法精度及标量或向量对应的轴。
仅在明确请求且权重为有符号 I8 时，权重准备阶段才允许使用 F16 缩放因子。DQ 输入和输出的 IO[spatial] 形状必须相同。
由于分区边界的 `IsConstant` 标记也可能用于运行时输入，导入时会核实数据确实来自图初始化器。
原始 DQ 轴会保留，负轴按权重的实际秩规范化，不能套用普通 Conv 的 OIHW 格式。
对于未融合的浮点计算，常量准备闭包会将权重 DQ 和卷积核各采样点的打包提前执行。
符合条件的 F32 QDQ 可融合为具有九个操作数的 INT8 ConvTranspose，要求 x 和 y 使用标量编码，权重为对称量化的常量 i8，权重缩放因子为标量或沿 IO[spatial] 的轴 1 分布。
不支持的编码仍走浮点 QDQ 路径。详见[原生 ConvTranspose](qdq_lowering.md#native-int8-convtranspose)。

每个轴的自然输出长度为 `(I-1)*stride + (K-1)*dilation + 1 + output_padding`。
ONNX 显式指定的 `output_shape` 优先于填充量。有效总填充量为 `max(0, natural-output)`。
若总量为奇数，`SAME_UPPER` 将多出的一项放在末端，`NOTSET`、`VALID` 和 `SAME_LOWER` 将其放在起始端。
若显式输出长度大于自然长度，有效填充量保持为零，输出范围向外扩展，不会虚构负的起始端填充量来移动各项贡献的位置。
未指定 `output_shape` 时保留显式填充量，SAME 选择 `I*stride`，VALID 使用零填充量。
`output_padding` 必须非负，且小于对应的步长或膨胀率。计算几何参数或为张量分配存储空间前，会检查整数乘积是否溢出。

未显式指定输出形状时，SAME 遵循 [ONNX 规范](https://onnx.ai/onnx/operators/onnx__ConvTranspose.html)，输出长度为 `I*stride`，即使有效卷积核小于步长也如此。
在这种情况下，当前 ORT CPU/DefaultImpl 的形状辅助函数会返回较小的自然长度。
本实现采用规范规定的输出范围，并使用独立的散射测试验证，不以该辅助函数的结果为准。要求覆盖的六组固定几何参数均不会触发这一差异。

导入时按秩保留 `pd_op.conv1d_transpose`、`pd_op.conv2d_transpose` 或 `pd_op.conv3d_transpose`，同时保留偏置操作数、对应的 IOW/IOHW/IODHW 权重格式和 NWC/NHWC/NDHWC 激活格式。
规范的 Int64 属性包括 `groups`、`kernel_shape`、`strides`、`dilations`、`paddings` 和 `output_padding`。
导入后的填充量先列出所有轴的起始端，再列出所有轴的末端。直接构造的语义层 PIR 也可以使用空数组（全部为零），或为每个空间轴提供一个对称填充值。
特化阶段会在进入算法构建器前展开这些形式。
只有源图显式提供 `output_shape` 时才创建 `output_size`，否则合成该属性会使重复推导重新分配非对称填充量。
`padding_algorithm` 保留自动填充的对齐方式。语义算子有九个规范化槽位，分别容纳三个数据操作数和六个可选量化参数。
`output_size` 仍是 Int64 属性。
缺少 `kernel_shape` 时，根据 IO[spatial] 权重中长度为正的维度推导，常量输入经 DQ 得到的权重也适用。

特化保留各秩对应的 MMT4D 和打包算子标识。
`OpSpecializationPolicy::ConvTransposePlan::kStatic2dTcm` 要求几何参数已确定，以便 TileCompiler 执行二维调度和每核临时存储空间检查。
`kRuntimeNd` 允许在归约维度固定时于运行时确定空间维度。两种方案均保留按卷积核采样点打包的权重和现有 kernel ABI。
Default 无需为插零后的特征张量分配空间。
详见 [Default 执行方式](op_strategy.md#default-convtranspose-execution)。

原生算子的正确性由当前 `spacemit_ep_test_backend_default` 中的 `*OperatorConvTranspose*` 覆盖，使用独立的多维输入与卷积核采样点散射实现作为参考。
`spacemit_ep_test_optimizer` 中的 `OptimizerQdq.ConvTransposeAxisOverlapAndQuantizedReductionBoundary` 与 `OptimizerConvMatmul.*` 验证是否选用原生 INT8 实现、如何解释逐轴权重、由谁负责初始化，以及是否显式回退。
整模型 AOT EPC 端到端验证通过 `test/e2e_models/` 执行。

<a id="full-domain-pooling"></a>

## 全域池化

`pool_global_canonicalize_pass` 在 `OptimizeStructure` 中最先运行，使用导入的张量类型，先于复合算子匹配（包括 SE）和 QDQ 绑定。
生产路径在导入后直接调用 `OptimizeStructure`，便捷入口 `Optimize` 则会先额外执行一次形状推导。
导入器根据 ONNX 归约类型和已知输入秩区分局部池化 `pd_op.pool1d_avg/max`、`pd_op.pool2d_avg/max`、`pd_op.pool3d_avg/max`，并根据 ONNX 全局池化类型区分 `pd_op.poolnd_global_avg/max`。
本次迭代中的全域规范化仍仅适用于局部二维池化。
若能证明局部窗口覆盖全域，变换就用对应的全局算子替换它，重定向 SSA 使用方和图输出句柄，保留结果类型、精度、布局及来源信息。在整个流程中，池化种类均由算子类型表示。

准入要求只有一个数据操作数和一个结果，形状为四维 NHWC 或 NCHW，空间维度为已知正值，批量和通道维度不变，空间输出为 1×1。批量和通道维度可保留符号值。
池化核大小和步长各含两个正值，ONNX 填充量含四个非负值，膨胀率为 1，向上取整模式为零。
`padding_algorithm` 必须缺省、为 `NOTSET`，或为 `VALID` 且填充量全为零。
缺少可选属性时使用 ONNX 默认值，属性类型或长度错误时拒绝改写。带索引结果的 MaxPool 不改写。
局部池化有六个固定操作数槽位，可选填充槽和四个编码槽都必须为空，因此已准备或已绑定的池化不参与改写。替换后的全局池化有五个槽位，不含填充槽。

对每个空间轴，设输入长度为 `I`，起始端和末端填充量分别为 `Pb`、`Pe`，池化核长度为 `K`，步长为 `S`。
使用带溢出检查的整数运算，分别证明 `0 <= I + Pb + Pe - K < S` 和 `K - Pb >= I`。
仅声明 1×1 输出还不够，现有的有符号形状运算可能将负的分子向零截断。第一个不等式保证向下取整模式下恰好有一个合法窗口，第二个保证窗口覆盖完整输入。

AveragePool 未指定是否计入填充时，采用 ONNX 默认值 `count_include_pad=0`。
不计入填充时，窗口可以伸出输入范围，因为除数仍为真实空间面积。
若 `count_include_pad=1`，每个轴还必须满足 `Pb=0` 和 `K=I`，确保填充位置不计入除数。唯一窗口之外的末端填充不影响结果。
在执行上述证明或准备窗口之前，导入器会将 ONNX 默认值 `count_include_pad=0` 显式写入规范属性。

此变换先于 QDQ 绑定运行，此时池化只有一个浮点数据操作数，准备槽和编码槽均为空。绑定保留具体算子类型和固定槽位位置，重复运行前端优化仍得到相同结果。
这项覆盖证明不适用于向上取整或 SAME 窗口。这些窗口仍按常规流程准备平均池化或最大池化，变换不改变其 kernel ABI、调度、融合规范、TCM 预算或代码生成。

结构验证使用 `spacemit_ep_test_optimizer` 中的 `OptimizerCanonicalization.PoolImportSpecializationAndIdentityRules`，整模型数值验证使用 `test/e2e_models/`。

<a id="layernorm-rewrite-legality"></a>

## LayerNorm 改写的合法条件

规范形式 `pd_op.layer_norm(axis=-1)` 对完整的逻辑后缀 `[axis, rank)` 做归一化，与 ONNX LayerNormalization 一致。
`axis=1` 在 `[2,32,67]` 上归一化两行，每行 2144 个值。`axis=-1` 则归一化 64 行，每行 67 个值。
导入时保留输入和输出的秩及原始轴，不额外插入用于适配的 Flatten 或 Reshape。推导时检查轴、秩以及已知的仿射参数不兼容情况，未确定的维度保留为符号。
执行时要求各维长度为已知正值，且后缀维度的乘积通过溢出检查。

推导所用的算子定义包含七个规范化操作数 `x, gamma, beta?, x_scale?, x_zp?, out_scale?, out_zp?`，输出只有主结果 Y。
浮点 gamma 和可选的 beta 必须与输入同类型，右对齐并覆盖整个后缀，前缀可带长度为 1 的维度。仅有相同元素数量的其他向量不符合条件。
不会引入辅助归一化统计量或额外的仿射参数广播形式。

`layernorm_fusion_pass` 识别先中心化再平方的分解形式，要求各次归约都保留维度且归约轴相同。连续后缀可直接融合。
对于受支持的单个非末尾轴，先用普通 Transpose 将该轴移至末尾，沿轴 -1 归一化，再逆转置，保留原有语义。
带单例维度的仿射参数广播视图会转换为适配该输入的普通向量 Reshape。这些算子由现有的转置规范化处理。此变换不会把单轴归约解释为多轴后缀归约。
替换后，内部用于调整轴顺序的转置必须保留每个归一化坐标及其原有的最终顺序。

平方的操作数顺序必须是 `Pow(centered, 2)`，指数 2 必须来自可读的标量初始化器，epsilon 也必须来自可读的标量初始化器。
所有待删除的内部结果都必须仅在模式内部使用，包括中心化结果的任何转置。只要有内部值被导出，就不能融合。替代算子插在末尾的偏置 Add 之前、所有保留的运行时参数定义之后。
删除原算子前，先重定向末端图输出及其使用方。

后续的 QDQ 绑定器对完整后缀沿用相同的闭合 FP32 逐张量约定，保留 FP32 gamma/beta、原有输出 Q 映射和既有的 S8 → FP16 → S8 运算。
这次形状变更保留了原先通过透明后缀视图显露的闭合子图，未增加量化策略。
详见 [LayerNorm QDQ](qdq_representation.md#layernorm-quantization)。

当前优化器测试位于 `test/optimizer/canonicalization_test.cc`（`spacemit_ep_test_optimizer --gtest_filter='OptimizerLayerNorm.*'`）。
Default 算子正确性测试和整模型 E2E 测试分别验证运行时与端到端约定。

## 张量视图

`tensor_view_canonicalize_pass` 将视图整理为下表所列的规范形式。

| 输入 | 替换结果 | 需证明的条件 |
| --- | --- | --- |
| Transpose | Reshape | 去掉长度为 1 的轴后，原始轴顺序不变 |
| Reshape → Reshape | 单个 Reshape | 两个实际形状定义均可解析为各维长度为正且元素总数相同的静态形状 |
| Transpose → Reshape → Transpose | Reshape | 中间的 Reshape 合并连续的非单例轴，最后的置换恢复其原始顺序 |
| 形状不变的 Reshape | 输入 | 未显式声明结果轴角色 |

例如，只要各维长度为正，`[B,H,W,C] -> [B,C,H,W] -> [B,C,H*W] -> [B,H*W,C]` 就可简化为一次 Reshape。
证明时按顺序跟踪原始轴的分组，不拆分非单例轴，不凭元素总数相同推断等价，也不假设长度相同的轴可以互换。
若 B 和 S 均大于 1，`[B,S,C] -> [S,B,C]` 确实改变轴顺序，仍保留转置。

形状操作数必须是一维整数 `pd_op.assign_value` 的结果或可读的整数初始化器。字面量读取函数会将单个值扩展到声明的长度，并直接读取 INT64 值。
组合前相对于各自的直接输入解析 `allowzero` 和 `-1`，替换结果记录最终的正数维度。运行时形状输入、空维度或动态维度、无效置换以及乘积溢出均不匹配。
形状属性和形状操作数同时存在时，两者必须一致。

改写保留末端的类型和显式 `result_axis_roles`。中间结果显式声明轴角色时禁止组合。
已导出或共享的中间结果会保留，考虑图输出的 DCE 只移除无人使用的死值。这些条件仅证明逻辑顺序等价，不能据此认定物理存储可共用。
若源视图的步幅不兼容，Bufferization 时仍会实际生成 Reshape 的结果。

`result_axis_roles` 是 `pd_op.reshape` 的普通可选属性，在算子定义中声明为 Int32 数组。
各项按结果轴顺序使用 `AxisRole` 值，分别为 batch=0、spatial=1、channel=2、reduce=3、singleton=4。
省略该属性表示没有声明，显式空数组仅对标量结果有效。共享读取函数验证算子种类、稠密结果的秩、各项类型和枚举范围。构建器、形状推导及阶段入口检查均遵循这一约定。
CSE 会比较这些语义属性。若声明不同或一方缺少声明，即使输入和维度一致也不能合并。CSE 将属性视为无序的名称和值对进行哈希，插入或重新哈希的顺序不会妨碍复用。
操作数和结果类型的顺序仍然重要。恒等折叠和常量折叠会保留带声明的 Reshape，作为语义边界。
Reshape 现有的 `shape` 属性或操作数仍表示请求的变换，包括推导得到或运行时确定的维度，不能将其当作可丢弃的结果缓存。

## MatMul 右操作数转置

`matmul_transpose_fold_pass` 在常量折叠和冗余转置简化之后、张量视图规范化之前运行。
Attention 融合更早执行，以便匹配复合模式时仍能看到原始转置。

对浮点 `pd_op.matmul`，若确认右操作数的转置保持所有批量轴不变，仅交换最后两个轴，则将转置折叠到规范的布尔属性 `transB` 中。
新标志为原标志与 true 异或的结果，右操作数改用转置的源输入。秩、批量前缀、结果类型和其余操作数均不变。现有量化合法化流程保持独立。

内部矩阵算子仅使用 `transA` 和 `transB`。SpineGraph 存储整数标志，PIR 导入器将其转换为布尔值并保留原名。
ONNX Gemm 使用相同的标准属性名，内部不保留别名。PE、矩阵策略、特化的常量 MatMul 和权重打包算子共用这些规范名称。
权重打包中的右操作数标志为 `transB`。kernel 符号 `spe_mmt4d_transb` 描述打包后的内部布局，与原始矩阵转置标志无关。

共享转置会为其他使用方保留。即便最后一个使用转置的 MatMul 完成折叠，已导出的转置仍是有效的图输出。只要置换移动了批量轴，即使维度恰好相同，也不会匹配。

运行时 `pd_op.matmul_mmt4d` 保留 `pd_op.matmul` 的九个操作数槽位，共享的 Build、符号形状推导和具体形状推导都支持右对齐的批量广播。
已知的零长度维度与长度为 1 的维度广播时，结果仍为零。符号维度直到运行时绑定才确定。
Default 直接使用这种表示，支持 FP32/FP16，以及采用固定逐张量编码的 F32 域静态 INT8 QDQ。
其限定范围的 QDQ 变换位于 `RunPassesFrontendCommon` 末尾可选的后端处理步骤中，在第二次形状推导之后、`RunPassesTargetSpecialization` 之前运行。
TileCompiler 未启用这一末尾步骤。TileCompiler 的运行时访问映射和 lowering 明确要求使用浮点精度，操作数与结果同秩且批量维度相等。
共享表示不会扩大该后端对广播或 INT8 的支持范围。

运行 `spacemit_ep_test_optimizer` 并指定 `--gtest_filter='OptimizerConvMatmul.*:OptimizerCanonicalization.*'`，覆盖 MatMul 转置、偏置、常量权重准备、视图规范化及初始化闭包等核心前端约定；运行时与数值覆盖由 `spacemit_ep_test_backend_default`（`--gtest_filter='*OperatorMatmul*'`）及 `test/e2e_models/` 提供。

## 线性运算视图

当最终形状恰好为 `X.prefix + [N]` 时，`matmul_view_fold_pass` 将 `Reshape(X) -> MatMul(W, bias) -> Reshape` 折叠为 `MatMul(X, W, bias)`。
X 的秩至少为 2，批量前缀可为任意静态正值。W 是二维初始化器，A 未转置，K、N 和数据类型均匹配。偏置可缺省，也可以是逻辑形状为 `[N]` 的向量。
B 的转置标志、Gemm 缩放因子和操作数保持不变。直接的行视图形式也接受常量 INT8 ABI，要求偏置为 f32，特征和输出使用逐张量编码，量化操作数保持不变。
下文的 Split 形式同样接受这一整数矩阵约定。

MatMul 结果本身不能导出，所有使用方都必须是等价的形状还原视图。
内外层视图可以不声明轴角色，也可声明与各自结果秩相符的自然批量、空间和通道轴顺序，即零个或多个批量轴，随后是空间轴和通道轴。
例如将输入展平为 `[M,K]` 并声明角色 `[spatial,channel]`，不会阻止改写。相互冲突的声明仍会阻止折叠。
共享的内层视图为其他使用方保留形状和角色声明，只有 MatMul 的输入边绕过它。若视图不再使用，则由常规 DCE 移除。

同一变换还将完整且仅供内部使用的链 `Reshape(X) -> MatMul -> [optional Reshape] -> Split -> per-result Reshape` 折叠为 `MatMul(X) -> Split`。
对于常量 INT8 矩阵，在每个 Split 结果及其末端 Reshape 之间还可有一个私有的 INT8 列偏置 Add。
每个 Add 都保留操作数顺序、偏置和六个独立量化参数。其三个映射都必须是可读的逐张量标量编码，保留的轴标注在还原后的秩下也必须有效。
偏置为匹配对应分段的 i8 初始化器向量。为保持参数定义的支配关系，在原位置克隆各 Add。此处只调整行的组织方式，不融合偏置，各分支不同的输出编码仍相互独立。
共享 QDQ 绑定器将这些 Add 既有的 FP32 运算记录为 `compute_dtype="float32"`，行视图折叠会验证并保留该属性。
省略元数据时沿用原有 FP32 约定。若使用其他计算精度、元数据格式错误、显式指定量化除法元数据，或带有未知语义属性，则保留原链。
这项准入规则不会扩大 TileCompiler 逐点运算的范围，也不会改变量化边界。该 Split 链规则要求 M/K 之前的批量轴长度均为 1。
每个末端形状必须等于 `X.prefix + [section]`。
若有中间 Reshape，则必须保持末轴 N 的长度，Split 必须沿该轴以静态正长度分段并覆盖整个 N。
例如 `[1,M,K] -> [M,K] -> [M,N] -> [M,1,N] -> [M,1,section] -> [1,M,section]` 中所有私有的 Reshape 都会被移除。
在行规范化引入中间 Reshape 之前，直接的 `[M,1,K] -> MatMul -> Split` 也可匹配。各分段长度不同或有额外单例批量轴时，规则相同。

所有 Split 分支都必须匹配后才能修改。MatMul、中间 Reshape 和未经处理的 Split 结果不能有其他使用方或导出句柄。
输入 Reshape 可以为其他使用方保留，但若它显式覆盖角色，则不能折叠。中间和末端角色必须缺省或符合自然顺序。
只有完整证明这条私有链保持行顺序后，才可重建中间形状的自然角色。最终输出的类型、顺序和角色语义不变。新的 Split 使用还原后的最后一个轴，保留原有分段操作数。
丢弃缓存的逻辑结果形状，以便重新推导。移除旧链前先重连图输出句柄。

无论批量轴是否为单例，线性视图折叠都会还原自然形状 `[B...,M,K] -> MatMul -> [B...,M,N]`。
完整的静态证明必须确认行顺序、K 和 N 不变，前缀精确还原，权重来自初始化器，浮点类型匹配或常量 INT8 ABI 通过验证，转置标志合法，偏置缺省或仅按列提供，且自然角色声明兼容。
若还原后的前缀不同，仅元素总数相同并不足以折叠。

矩阵可以供多个形状还原视图使用，前提是每处使用都位于等价且经验证的 Reshape 的第零个操作数，并精确还原为上述形状。还原结果可有多个使用方，也可作为图输出。
若原始展平矩阵被导出、还原形状不同、形状在运行时确定、角色不兼容，或存在任何其他直接使用方，则整项改写都不执行。
修改前会检查所有使用位置，并将替代矩阵插在旧矩阵之前，以支配每条分支。
随后重连每个还原结果的输出句柄，移除过时的逻辑形状元数据，由常规 DCE 判断输入 Reshape 是否仍可观察。
在残差分支的使用方处，生成的 MatMul 具有自然的 `B...SC` 语义签名。重复运行前端优化仍保留这一形状。上文独立的 Split 链规则仍要求批量轴为单例。

针对目标硬件的行规范化稍后执行，紧邻算法特化之前。只有选定的 M 微块能证明补齐后的块数严格减少，才可引入展平和还原视图。
已对齐的矩阵以及其他无法节省填充的情况保留自然秩，详见 [loop_schedule.md](loop_schedule.md#shared-constant-matmul-rows)。

## Split 分支的列偏置

`matmul_split_bias_pass` 识别以下结构。
浮点常量权重 MatMul 后可接一个保持末尾通道长度不变的静态 Reshape，随后沿末轴做 Split，每个输出都送入一个带常量 `[section_width]` 偏置的 Add。
Add 的两种操作数顺序均可。分段长度必须为正且覆盖所有输出通道。
若 MatMul 已有偏置、Gemm 缩放因子不为 1、使用量化、分支缺失、偏置在运行时提供，或加偏置前的值可被其他位置观察，则不融合。

所有分支验证通过后，紧接在 MatMul 之前生成 `pd_op.concat(axis=0)`，偏置操作数按 **Split 结果顺序** 排列。
将其 `[N]` 结果绑定到 MatMul 的第 2 号操作数，并用对应的 Split 结果替换各 Add。前端不读取偏置数据，也不注册合并后的初始化器。
若 Add 是图输出，则更新对应输出，之后由外部端口变换为调用方生成实际输出。kernel 所需的 f32 偏置转换仍由特化阶段负责。

仅当所有操作数都属于常量闭包时，共享的常量准备分析才会识别 Concat。
预打包阶段将 Concat 及后续 Cast 提升到 `module_init`，含运行时输入的 Concat 仍在前向计算中执行。初始化值各自分配独立的实际存储。
Bufferization 将 Concat 分段记录为复制操作，同时检查规范化后的轴、秩、形状、数据类型、覆盖范围和溢出。每项初始化操作都保留完整的输出标识和显式逻辑子区域坐标。
通用 `LowerInit` 根据该计划执行转换。常规静态 Concat 无论秩和轴如何，都只在准备阶段执行一次，无需每次推理重复执行。

对 FP16 而言，这种算术融合不保证逐位等价。原图在 Add 前先对 MatMul 输出舍入，融合后的尾处理将偏置加到 f32 累加值上，只舍入一次。
验证时应使用原图的独立参考结果和整模型基准结果，沿用已有容差，不能替换基准结果或宣称逐字节相同。

## 执行顺序与验证

完成复合算子和 [QDQ 变换](qdq_representation.md)及常量折叠后，按以下顺序执行。

1. 依次执行现有的转置组合、常量标量 Gather 到 Slice + Reshape 的转换、张量视图规范化、Concat–Slice 完整操作数消除，以及会保留图输出的 DCE。
2. 执行 Split 偏置融合和 MatMul 视图折叠。
3. 执行张量视图规范化、外部端口复制和恒等操作清理。
4. 调整闭合 DQ/Attention/Q 子图的 FP16 精度。
5. 执行 MatMul 反量化融合、外部端口复制规范化，最后执行 DCE。

精度变换独立于模式融合，在 FP32 QDQ 绑定后运行。DQ 显式指定的数据类型在最终形状推导后仍保留。普通 FP32 图和外部可观察的浮点值维持原有精度。

Split 偏置融合先于视图折叠运行，以便在同一次前端调用中暴露分支末端的视图。
MatMul 折叠前的 DCE 移除已无作用的视图使用关系，同时保留对值仅供内部使用的严格要求。恒等折叠保留已声明的 Reshape 角色，转置组合保留已导出的中间值。
完整前端运行两次，结构和初始化器绑定必须保持一致。针对目标硬件的行规范化属于 Stage2，紧接在特化之前运行，且只有选定的微块尺寸能证明补齐后的 M 块更少时才会执行。

运行 `spacemit_ep_test_optimizer` 并指定 `--gtest_filter='OptimizerCanonicalization.*:OptimizerSymbolicShape.*'`，覆盖张量视图规范化、转置组合、CSE、常量准备上提、角色声明与动态形状推导。
端到端与多工作线程数值验证使用 `test/e2e_models/` 下的 AOT EPC 流程及 `spacemit_ep_test_backend_default`。K3 上必须部署新构建的二进制文件与依赖库。
整模型性能结论必须遵循另行声明的基准测试流程，单凭结构简化无法得出耗时结论。

多段初始化复制保留单个显式且不可拆分的准备边界。
EmitC 验证器会检查缓冲区声明，确保依赖这些复制的 Cast 在复制完成后才执行，详见 [bufferization.md](bufferization.md#constant-concat-preparation)。

## 外部输入的角色约束

根据秩分配的图输入角色用作默认值。
在轴角色传播前，若二元汇合算子的两个输入形状完全相同，则可根据另一操作数的静态语义签名（包括已声明的 MatMul 还原角色）约束外部输入。
恒等适配器将约束沿保持形状的一元算子、Cast 和 Copy 链传递，作用于同一输入的所有使用位置。
普通 Reshape、轴置换和 Slice 仍会阻断传播，广播不会产生这种约束。非单例轴上的显式约束冲突会导致失败，单例轴上的不同标签则合并为 `kSingleton`。
不受约束的输入保留已有默认值。`AxisRoleAnalysisTest.*` 检查分支一致性、默认值保留、视图阻断和声明冲突。

运行时 MatMul 可沿精确的自由轴对应关系反向传递相同的残差约束。
输出 M 约束左操作数的 M，输出 N 约束右操作数的 N，物理轴由 `transA` 和 `transB` 选定。
只有通过上述恒等关系可达的外部操作数才会收到这些局部约束。输出不能决定 K 或输入批量轴的角色，这些轴在受到独立约束前沿用默认值。
同一外部值所有使用位置的约束按轴合并，非单例轴上的冲突会被拒绝。这样，运行时特征投影可与常量投影汇合，同时保留已有成对位置数据生产者的角色标注。
普通 Reshape、Transpose 及生产者显式声明的签名仍会阻断传播。
`spacemit_ep_test_optimizer` 与整模型 AOT EPC（`test/e2e_models/`）分别验证前端规范化及端到端编译结果。

## 量化单路径 MatMul 偏置

常规 QDQ 绑定前，可将私有的 FP32 常量权重链 `MatMul -> Q -> DQ -> Add(constant bias) -> Q` 中的偏置折叠到 MatMul。
中间编码必须有效且匹配，输入和权重的 DQ 及最终 Add 输出的 Q 仍决定各自的编码。按照稠密算子偏置近似策略，有意移除加偏置前的舍入和饱和阶段。
随后，常规绑定器生成 INT8 MatMul，使用实数域 f32 偏置及 Add 的最终输出编码，不引入浮点投影回退。
偏置 DQ 使用自己的参数，替代算子插入 Add 所在位置，以保持支配关系。
若 Gemm 缩放因子不为 1、属性不受支持、已有偏置、权重在运行时提供、中间值被共享或导出，或最终使用方不兼容，则不改写。

现有行视图折叠也接受常量 INT8 MatMul 的操作数 ABI，包括 f32 偏置。特征和输出采用逐张量映射，无冗余轴标注，权重轴保持不变。
输入 K、输出 N 及所有量化操作数均不变，静态形状和所有还原视图的使用方必须能证明行的组织方式一致。行视图规则不会合并分支编码。
更早的 `matmul_split_bias_pass` 仍仅适用于浮点计算。
下文稍后执行的实数输出 `matmul_dequant_fusion_pass` 按照独立的近似策略移除私有分支的输出编码。

新的单路径偏置准入规则接受直接提供的 f32 初始化器，或对 i8 初始化器做 DQ 得到的 f32 输出。
此规则不适用于 i32 偏置 DQ，因为宽整数减法与实际的 f32 DQ 运算可能存在差异。现有共享偏置折叠不变。
调整 INT8 行组织方式时要求特征和输出使用逐张量编码，权重轴保持不变。

<a id="matmul-dequantization-epilogue-fusion"></a>

## MatMul 反量化尾处理融合

`matmul_dequant_fusion_pass` 紧接在 `attention_precision_pass` 之后运行。
它可识别常量权重 INT8 MatMul 后接匹配的逐张量 DQ，反量化结果为 FP16 或 FP32。
它也可识别私有的末轴 Split，其中每段都先接一个带常量 INT8 列偏置的量化 Add，再接匹配的 DQ。
Add 的操作数顺序和各分支算子的排列顺序均不限，所有末端 DQ 的数据类型必须一致。该规则与模型、形状和分支数量无关。

两种形式都会生成 `pd_op.matmul`，设定 `precision="int8"` 并显式指定 `out_dtype` 为 FP16 或 FP32。
输入编码保留在原槽位，输出缩放因子和零点所在的第 7、8 号槽位置空，不保留输出量化元数据。Split 形式在实数输出矩阵之后保留原有分段几何参数。
通用 InferMeta 保留显式指定的结果存储类型。

修改前先验证所有分支，要求矩阵几何参数静态，权重为对称量化的有符号常量，特征使用逐张量映射，权重使用逐张量或逐输出通道映射，每个待移除边界两侧的生产者和使用方编码一致，Gemm 缩放因子为 1，且左操作数未转置。
矩阵、Split 和 Add 的整数中间值必须仅供内部使用，且不能作为图输出。若属性不受支持、权重或偏置在运行时提供、分支缺失、实数输出精度不同或映射不匹配，则保留原图。
最终 DQ 值可以共享或导出，其使用位置和输出句柄都将重定向，已导出的 Split 端口由普通复制操作保留。生产流程在融合后还会再次运行外部端口复制规范化。

偏置准备仍显式执行。先用各偏置自己的缩放因子和零点生成 FP32 DQ，再按 **Split 结果顺序** 执行 `concat(axis=0)`。
已有的常量 FP32 矩阵偏置通过普通 FP32 Add 合并。前端不解码或拼接实际数据，也不注册合并后的初始化器。
现有的常量准备闭包将 DQ/Concat/Add 移至 `module_init`，仅在准备时生成一次实数偏置，前向计算不再拼接偏置。
直接的 MatMul/DQ 形式保留原有的可选偏置。

这里有意采用近似计算。直接 DEQUANT 从 INT32 累加值开始计算并加上实数偏置，移除私有 MatMul 输出的舍入和饱和处理。
Split 形式还会移除每个 Add 输出的舍入和饱和处理。由于替换后不再有整数输出映射，各分支不同的输出编码可以消失，但仍要求每个原始边界两侧的编码相匹配。
这项变换并非 QDQ 恒等变换，不能据此移除可被独立观察的整数边界。此次变更仅做了构建、EPC 编译及生成代码的静态检查，尚未验证数值精度和 K3 性能。

<a id="se-spatial-mean-and-activations"></a>

## SE 空间均值与激活函数

`SEModuleFusionPass` 可识别 `GAP -> Conv1x1 -> Activation0 -> Conv1x1 -> Activation1 -> Mul(feature)`。
两个激活函数均可独立选用 `relu`、`swish` 或 `sigmoid`，融合算子记录 `activation0` 和 `activation1`。
缺少这两个属性的旧算子仍使用 Swish 和 Sigmoid。不吸收参数化的 Swish，只接受规范的 alpha=1 形式。

空间和通道维度固定且为正时，浮点 SE 允许符号批量维度。Default 可在共享只读 FC 参数的同时重新绑定批量大小。
带编码的 SE 仍要求静态形状，以便进行 FP16 特化。

局部 GAP 匹配器还接受四维 NHWC 的 `pd_op.mean`，要求仅沿空间轴 1 和 2 归约（允许等价的负轴或逆序轴），保留维度，结果形状为 `[N,1,1,C]`。
若出现 axis/axes 或 keepdim/keepdims 中的任一拼写，属性类型必须正确，同义属性的值必须一致。
沿批量或通道轴归约、轴重复、秩降低、属性格式错误以及绑定额外操作数都不符合条件。这样可以识别导入的 SEResNet 均值运算，无需新增变换，也不影响无关的归约和布局转换。

两个 FC 都必须是实数域、未编码、分组数为 1 的逐点卷积，使用常量 OIHW 权重，填充量为零，步长和膨胀率均为 1，NHWC 形状链的通道变化为 C → c0 → C。
SE 不会吸收 Conv 和 Pool 尾处理中的激活函数。只有当激活属性缺省、为空或为 `None`，且参数数组缺省或为空时才符合条件。
末端 Multiply、两个 FC、激活算子和 GAP 都不能已绑定编码槽位。对完整的 INT8 SE 候选，内部计算有意提升到 FP16，绕过匹配的激活 QDQ。
两个 FC 的权重都可来自常量 DQ。绑定器检查其实际编码，并在十一个操作数槽位中保留特征、门控和输出编码。若编码不完整或不匹配，则保留原链。

若省略第一个激活函数，只有当两个 FC 之间直接相连且编码匹配的逐张量有符号 INT8 QDQ 的零点为 -128，且缩放因子是已知的有限正数时，才能还原为 ReLU，因为其解码下界恰好为零。
不能从其他编码推断出 ReLU。内部计算提升精度后会略去舍入和上界饱和处理，同时保留零下界。判断不依赖节点名称或模型标识。这项提升不保证与整数链逐位等价。
可观察的中间结果及其来源链仍会保留。
数值计算的 lowering 和准备数据的生命周期见 [op_strategy.md](op_strategy.md#pd_opse_module-prepared-attention-and-tiled-multiply)。

## 保留换轴时的精度转换

在 Default 的 FP32 Attention 降精度路径中，`AttentionPrecisionPass` 独立检查 Q、K、V 和输出。
仅当换轴可直接表示为一次单轴移动，且保留长度大于 1 的连续末维时，输入在换轴前转为 FP16，输出在换轴后恢复 FP32。
移动末轴的矩阵转置、末维为 1 或需要多步分解的置换均停止遍历。多步分解可能在中间步骤移动末轴。
换轴与 Attention 之间可以有静态 Squeeze、Unsqueeze 或仅改变单例轴的 Reshape。没有符合条件的换轴时保持原有的转换位置。

仅当中间值没有其他消费者且未导出时才移动。遇到算术、动态形状、未证明的视图或可观察的边界时停止。
例如 K 上的 FP32 标量乘法仍在转换前执行。最终换轴的外部消费者与图输出都接收恢复后的 FP32 值。
掩码继续使用原来的共享转换，闭合 QDQ 路径和模型已有的 Cast 保持原有处理。

在 Default 的 `SPACEMIT_EP_DENSE_ACCURACY_LEVEL=1` 配置下，`FrontendPassOptions::expand_attention_fp16_region` 额外允许 `AttentionPrecisionPass` 做严格逐位等价的 FP16 边界 Cast 消除（`level=0` 与 TileCompiler 关闭），且绝不扩大算术混合精度范围：
- **上游边界推进**：仅跨越私有视图、单外轴转置与闭合三路 `pd_op.split`（要求所有分支及共享 `Split` 均无外部 FP32 观察者），**绝不跨越 `Multiply`/`Divide` 缩放或 `pd_op.rotary_embedding`**（避免提前 `Cast(F32→F16)` 导致诸如 `MatMul(100000) * 1e-5` 或 `RoPE(100000, cos=0.5, sin=0)` 提前溢出为 `Inf`）。当推进边界紧邻私有且无延迟缩放的实数输出 INT8 `MatMul` 时，直接将其尾处理收窄为 FP16（与 `F32→Cast(F16)` 数值一致）；否则仅在共享 `Split` 前放置单次 `Cast(F32→F16)`。一旦存在外部 FP32 观察者或中间算术节点，则保持在算术节点之后转换。
- **下游边界消除**：当 Attention 输出经私有视图后仅送入 `pd_op.dynamic_quantize_linear` 且无外部 FP32 观察者时，直接令 DQL 接收 FP16 输入并省略 FP16→FP32 Cast（与 `F16→F32→DQL` 逐位一致，保留 `(I8/U8, F32, I8/U8)` 输出签名）；在 `ExtendedQdqFusionPass` 为权重型 `out_proj` 插入新 DQL 后，由 `HalfDynamicQuantizeCleanPass` 清理可证等价的 `F16→Cast(F32)→[私有视图]→DQL` 链。

此外，`RunPassesFrontendCommon` 在 `SwiGLUFusionPass` 之后、`ExternalPortCopyPass` 与 `AttentionPrecisionPass` 之前依次运行 `IdentityOpCleanPass`、`RotaryEmbeddingFusionPass` 与 `AttentionLayoutPass`：
- `IdentityOpCleanPass` 提前折叠输出类型不变的单输出 `pd_op.split`、`pd_op.assign`、同类型 `pd_op.cast` 与单输入 `pd_op.concat`，避免 1 输出恒等 Split 阻断后续注意力布局规约。
- `RotaryEmbeddingFusionPass` 识别分半旋转模式 `Add(Mul(x, cos_full), Mul(Concat(Neg|Mul(-1)(hi), lo, axis=-1), sin_full))`（兼容 `Split` 与 `Slice`、交换律以及三维 `[S,H,D]` 与四维 `[B,H,S,D]`/`[B,S,H,D]`），在静态证明 `cos`/`sin` 前后半段逐位一致（常量初始化器校验 `memcmp` 与有限值后注册紧凑 `[B,S,D/2]` 缓冲，动态路径校验同 SSA 的 `Concat`/`Tile` 与纯逐元素 `Cos`/`Sin`/`Cast` 并块内复用）后融合为 `pd_op.rotary_embedding`。
- `AttentionLayoutPass` 将私有的 `Reshape → Transpose(split_axis→0) → Split(axis=0)` 以及无转置的直接 `Reshape → Split(axis=prefix_len)`（含分支上可选的仅移动单例轴 `Transpose` 与 `Squeeze`/`Reshape`）规范化为末轴 `Split` 加分支视图（为 Default 的末轴 `Split` 别名规划提供候选；是否零拷贝取决于下游视图、输出边界及布局证明），并将前后带头换轴且无掩码的三输入四维 `pd_op.attention` 规范化为三维 `[B,S,H*Dv]` 形式（同时支持经 `ShapeConstraintIRAnalysis` 证明符号维相等的动态前导/批/序列维；严格拒绝带掩码 Attention、`pd_op.swin_attention`、未证明动态维、共享/导出输出及会破坏末轴 Split 零拷贝别名的分头步幅）。

## 四维加性掩码注意力

现有 Attention 融合变换将私有的四维浮点 `QK -> [scale] -> Add -> Softmax -> PV` 核心子图识别为 `pd_op.attention`，第四个输入为 `attention_mask`。
若按顺序还有第二个 Add，则生成 `pd_op.swin_attention`，必须提供 `attention_mask` 和 `shift_mask` 输入。
Q/K 形状为 `[B,H,S,Dq]`，V 和输出形状为 `[B,H,S,Dv]`，保留 V 独立的宽度。
QK 可使用 `transB=true`，也可使用经验证的 K 转置 `[0,1,3,2]`。Softmax 必须沿分数张量的最后一维归一化。
沿其他轴归约时保留原图，不融合。
结构融合后，同一变换还可独立地将 Q、K 或 V 上一个符合条件的私有标量 Multiply，或以精确的 2 的幂为除数的 Divide，吸收到已有的缩放属性中。
该属性必须缺省或等于 1。因子必须不为 1、有限、同类型且可精确表示，初始化器数据完整，浮点运算属性受支持。
若无法证明上述条件、因子在运行时提供或按通道给出，或缩放结果被共享或导出，则保留原始输入 SSA，带掩码的核心子图仍保持融合。
值为 1 的因子留在 SSA 中，以防重复优化再剥离一层舍入。不会将更早的缩放操作与已有的非 1 属性合并。
此步骤也适用于已有的原生掩码算子，仍不接受 K 转置后语义不透明的运算，也不跨转置移动算子。分数缩放仍先于两次加法。两个掩码不会相加，也不会跨越舍入阶段移动。

验证实际的静态 Reshape 定义后，可以吸收精确的分数视图 `[B,H,S,S] -> [1,B,H,S,S]`、后一个 Add 和逆向视图。
对五维移位掩码张量，仅去掉最前面的单例维度，较低秩的广播掩码保持不变。任意展平批量轴或窗口轴的视图都不能视为透明。两个掩码都必须能广播到原有的分数形状，且浮点类型相同。
匹配器支持 Add 的两种操作数顺序和可选的空收尾槽位。若有多余的有效操作数、存在不支持的算术属性或分数路径不明确，则拒绝匹配。

所有被移除的分数、Add、视图和概率值都必须仅供内部使用，且不能是图输出。共享的 Q/K/V 和掩码生产者保持不变。
外层合并注意力头的视图仍放在掩码核心子图之外，打包与 QDQ 匹配器的优先级不变。这些算子在前端优化后仍会保留，并使用单独验证过的 contrib lowering。
形状和算术约定见 [operator_call.md](operator_call.md#attention-contract)。

## 共享权重双分支的批量合并

`SharedWeightBatchMergePass` 在 `RunPassesFrontendCommon` 末尾运行，排在所有轮次的 QDQ 传播与融合之后，包括结构变换和 Default 特有的处理。
这样，沿轴 0 插入的 `Concat` 和 `Split` 视图就不会干扰 Q/DQ 绑定，也不会使 INT8 算子退回浮点计算。
只要至少合并了一个区域，就会在限定范围内依次运行 `ConcatSliceEliminationPass`、`GraphDeadCodeEliminationPass`、`ExternalPortCopyPass`、`IdentityOpCleanPass`，并在启用 `infer_shapes` 时运行 `RunPassesInferShape`。
对于权重不共享的单分支模型，变换在线性时间内返回，不修改 IR，也不执行额外变换。

该变换以 `pd_op.conv1d/2d/3d`、`pd_op.conv1d/2d/3d_transpose` 和右操作数为常量的 `pd_op.matmul` 为起点，查找共享常量权重、结构同构且连通的双分支，将各区域沿批量轴 `0` 合并（`2 x [B, ...] -> 1 x [2B, ...]`）。
每次调用合并后的区域时，共享权重只需加载一次，原先需要两次。

只有明确列入白名单且各批次间相互独立的算子才能加入区域，无法确认时一律拒绝。
白名单包括卷积、转置卷积、右操作数为常量的 MatMul，归约轴或通道轴规范化后满足 `!= 0` 的归一化算子，共享参数可沿批量轴广播的逐元素一元或二元算子，空间池化，编码匹配且按张量或沿非批量轴按通道量化的 `quantize_linear`、`dequantize_linear`、`requantize_linear`，批量轴填充量为零的 `pad`，沿非批量轴执行的 `split`、`concat`、`slice`、`softmax`，满足 `perm[0] == 0` 的 `transpose`，以及 `depth_to_space`。
每对待合并算子的语义属性、元数据、非批量维度、共享参数及 QDQ 编码都必须一致。改写前还要验证以下条件。
1. **输入有差异**。至少有一对外部激活输入满足 `va != vb`。输入相同的重复计算仍交由 CSE 处理。
2. **商图无环**。将块内 DAG 中每对待合并节点收缩为单个节点后，图仍须无环。通过 Kahn 算法验证这一点，确保生成合并算子后仍满足 SSA 支配关系。
3. **收益和内存峰值**。
   去重后的共享权重字节数必须达到 `min_shared_weight_bytes`（默认 32 KiB），且与入口和出口边界字节数的比值必须达到 `min_weight_to_boundary_ratio`（默认 `1.0`）。
   合并后任一激活张量的大小不得超过 `max_merged_tensor_bytes`（默认 64 MiB）。

入口边界生成去重后的 `pd_op.concat(axis=0)` 节点，内部边直接相连，不插入中间视图。
若两半输出都在区域外使用，出口生成 `pd_op.split(axis=0)`。
若只有一个分支有额外的外部使用方（例如左图的注意力头），则生成单侧 `pd_op.slice(axis=0)`。
如果将纯粹位于出入口边缘的转换纳入区域会增加边界元素的字节数，就把这些转换移出区域，例如入口的 `quantize_linear`（`f32->i8`）或出口的 `dequantize_linear`（`i8->f32`）。
这样边界的 `Concat` 和 `Split` 视图使用较窄的数据类型，内部 `DQ/Q/Cast` 链仍保持合并。
通过 `ReplaceValueAndOutputs` 更新所有图输出句柄，再由 `ConcatSliceEliminationPass` 折叠相邻的互逆视图，由 `ExternalPortCopyPass` 插入调用方端口的复制操作。

## 消除 Concat–Slice 和 Split–Concat 视图

`ConcatSliceEliminationPass` 在 `RunPassesFrontendStructure` 中运行，随后立即执行现有的保留图输出的 DCE。
若 `SharedWeightBatchMergePass` 改写了某个区域，批量合并后的清理阶段还会再运行一次。
该变换反复应用以下三条严格保持元素选择结果的恒等规则，直到不再发生变化。
1. **消除选中完整操作数的 Concat–Slice**。
   当静态、步长为 1 的 Slice 所选多维区域穿过一层或多层嵌套 Concat 后恰好对应一个完整操作数时，用该操作数替换 Slice。
   它可以是第一个、中间或最后一个操作数，相邻 Concat 可使用不同的轴。完整的中间 Concat 结果也可作为替代值。
2. **消除互逆的 Split–Concat**。
   当所有切分结果按原顺序沿同一规范化轴拼接，能重建整个张量且元数据匹配时，将 `Concat(Split(X, axis=a), axis=a)` 替换为 `X`。
3. **消除互逆的 Concat–Split**。
   若每个切分结果经一层或多层嵌套 Concat 都能选中一个完整的操作数，且 `DenseTensorType` 匹配，则用对应的源操作数替换 `Split(Concat(...), axis=a)`。

支持的 PIR 形式包括显式提供带类型的 `starts`、`ends`、`axes`、`strides` 数组的单输入 Slice，分段参数 `split`、`sections`、`num`、`num_outputs` 经过验证的单输入静态 Split，以及带有类型明确的 `axis` 属性、输入平铺的 Concat。
边界值必须已规范化且在输入维度范围内，所有步长均为 1。负轴在范围检查后规范化，负边界值、哨兵边界值、运行时参数及通用构建器的其他表示形式都保持不变。张量各维须为静态正值。
对遍历到的每个 Concat 和 Split，均检查秩、数据类型、布局、LoD、偏移量和非操作轴维度是否一致，以避免溢出的方式计算轴长度之和，并核对声明的结果。
Slice 推导出的结果形状必须与声明相符，最终选中的每个操作数的类型也必须与被替换的结果类型完全相同。

每遇到一层 Concat，所选区间必须完全落在一个操作数的区间内，减去该操作数之前的累计偏移量后继续查找。
若区间跨越多个操作数，或到达非 Concat 端点时仅选中部分区域，则不改写。这些元素选择恒等规则不对实际数据做任何假设，不新增局部视图或 Reshape，也不改变数值。
通过兼顾图输出的 SSA 替换机制，仅替换并删除匹配到的使用方（`Slice`、`Concat` 或 `Split`）。
共享或已导出的生产者保持不变，现有 DCE 只移除不再需要的生产者。该变换不要求生产者仅有一个使用方，也不改变后端对视图的管理职责或端口复制策略。

### 原生 Attention 的语义视图边界

在原生四维 Attention/SwinAttention 后，若可严格证明转置为 `[B,H,S,Dv] -> [B,S,H,Dv]`，随后静态合并注意力头得到 `[B*S,H*Dv]` 或 `[B,S,H*Dv]`，则为已有的 Reshape 结果分别声明 `[Spatial,Channel]` 或 `[Batch,Spatial,Channel]` 角色。
这样既能标明相互独立的矩阵行，也能保留通用 Reshape 对混合角色的检查。变换会验证 V 的独立宽度、静态属性、数据类型以及乘积是否安全。
SSA 和各使用方保持不变，已有的冲突角色声明不会被覆盖。

对于没有激活布局的外部参数或初始化参数的高秩 Reshape，只有通过形状和类型校验后，才允许推迟角色解析。
通过验证的 Attention 掩码使用方提供右对齐的分数轴角色 `[Batch,Batch,Spatial,Spatial]`，长度为 1 的维度使用 Singleton。
没有角色依据的视图仍会因无法解析而报错。这条规则不为任意高秩输入提供默认布局。

<a id="shared-frontend-and-stage2-for-default"></a>

## Default 共用的前端与 Stage2

导入结果持有当前有效的端口和常量数据。在同步执行的变换流程中，每个变换挂接一次借用的 `PirGraphContext`。
替换操作会更新输出列表，DCE 和 CSE 在执行时读取该列表。输入列表只读，新生成的常量直接追加到 `TensorDataContext`。
不影响语义的来源属性在改写时随主计算传递，不参与属性匹配。

`SpineGraphImporter` 保留一一对应的输入输出名称和 Value、有序的初始化器绑定，以及结果 Value 上的源节点信息。
源图必须比借用的节点指针存活更久。导入 Conv 时区分 `pd_op.conv1d`、`pd_op.conv2d` 和 `pd_op.conv3d`。
对于 Conv 和 Pool，ORT NHWC 域优先于显式 `data_format`。两者均未提供时，两个后端都按秩选择通道在末尾的默认格式。
两个后端均保留逻辑秩为零和秩未知的区别，并区分 BOOL 和 UINT8 类型。显式 Cast 目标必须与逻辑输出类型一致。

`DefaultFrontendOptions(level)` 和 `TileFrontendOptions(level)` 在执行入口构造仅包含值的策略。
`level == 1` 时，两者都启用注意力精度变换。
Default 要求在结构改写前后进行形状推导，并启用 Max 传递、动态 MatMul 和全部六种 [QDQ 绑定](qdq_representation.md)。
TileCompiler 将推导推迟到输入绑定时，并使用共享绑定器。公共驱动流程在完成策略要求的形状推导后运行扩展变换。
该变换从当前图读取不可变的编码数据，逐个检查候选项再进行改写。

`FrontendPassOptions::qdq.fuse` 控制结构绑定器、扩展绑定器和清理阶段的绑定器。
复合算子匹配、合法化、传播以及独立的 MatmulDequantFusion 变换各有自己的执行顺序。Max 传递先于扩展绑定及共享的再量化清理。
共享权重的批量合并在所有 QDQ 处理轮次结束后执行。合并成功后触发视图清理、DCE、端口修复以及策略要求的形状推导。

Stage2 将已解析的目标和 `TargetSpecializationOptions::algorithms` 传入特化变换。
MatMul 策略分别控制向量升维、转置 A 的预打包、右操作数矩阵各维必须为固定正值的要求，以及量化初始化器的预打包检查。
Conv 策略控制 FP32 单输出归约、ConvTranspose 方案和实数输出的 INT8 ConvTranspose。动态激活零点有独立开关。
`DefaultSpecializationOptions` 还会启用 ConvAdd 融合（`enable_conv_add_fusion`）。`TileSpecializationOptions` 转发转储文件前缀。
两者都保留调用方的 `disable_float16_epilogue` 设置。

Default 和 TileCompiler 通过 `cinn::common::MakeSpacemiTTarget(executor.GetBackendHandle())` 选择前端目标。
选择器依据后端的核心架构做决定，并原样保留传入的句柄，包括通用主机模拟实例的句柄。

| 运行时后端 | 核心架构 | 具名目标 | 指令集 / 向量长度 |
| --- | --- | --- | --- |
| `spacemit-k1` | A60 | `SpacemiTK1Target` | IME1 / 256 位 |
| `spacemit-k3` | A100 | `SpacemiTK3Target` | IME2 / 1024 位 |
| `spacemit-k3-x100` | X100 | `SpacemiTK3X100Target` | IME1 / 256 位 |

具名构造函数未收到句柄时会绑定同名运行时后端。若要沿用进程默认值，可无参调用选择器。对于无效或不受支持的后端句柄，选择器会拒绝处理，不会假定目标为 K3。
显式传入的句柄不会被具名后端替换，以免改变工作线程和 TCM 的归属。
`MakeTargetCapabilities` 仍从 SPERT 和 `SpineCoreInfo` 获取资源及指令集信息。
构造目标时不会重复维护 ISA/VLEN/TCM 表，也不固定 SPMD 线程数。kernel 产物是否可用仍是一项独立的能力约束。

Stage2 包括矩阵行规范化、算法特化、尾处理融合、仅 Default 启用的 ConvAdd 融合、DCE、CSE、权重复制和预打包提升。
对于权重、通道和归约维度固定的 Conv1D/2D/3D，以及 K、N 固定且右操作数为常量的 MatMul，即使 N、空间维度或 M 仍为符号值，也会转换为显式带有打包输入和分块属性的算法算子。
Default 直接使用这些约定。
新增的 `conv1d_im2col_mmt4d` 和 `conv3d_im2col_mmt4d` 算子定义不代表 TileCompiler 已支持多维分组、lowering 和代码生成。
TileCompiler 仍会明确拒绝尚未实现的算法族。仅 Default 入口启用 ConvAdd，执行时机在特化及激活融合之后、分离初始化和前向计算之前。
TileCompiler 从不请求这种会覆盖原数据的原生算法。静态 Conv2D 保留原有的展开、深度卷积、直接卷积和 MMT4D 选择策略。

Default 还通过已有的 `conv1d/2d/3d_im2col_mmt4d` 算子标识及 `mb=1,nb=1,kb=1,perm_inner=false` 启用 FP32 单输出逐点卷积。
要求权重不可变，分组数和输出通道数均为 1，IC 为固定正值，卷积核各空间维长度、步长、膨胀率均为 1，有效填充量为零。空间和批量维度可以保持符号值。
现有模块初始化阶段的权重打包闭包生成 `[1,1,C,1,1]`，形状变化时仍持有该数据。原生派发先完成整个 FP32 通道归约，再加偏置并裁剪数值。
每个工作线程使用大小受限的 CN 块和输出块，必要时回退到外部临时存储。FP16 和 INT8 保留原有矩阵约定。
TileCompiler 仍禁用 `fp32_conv_reduction`。此选择无需 NB1 矩阵产物、SPE 调用或 lowering。

### 符号形状策略

共享优化支持符号维度。需要具体几何参数的变换会逐个检查候选项，若所需维度尚未确定，则保持原样。
卷积和常量 MatMul 打包只要求右操作数几何参数固定，已知的输入通道数或 K 与其匹配。若激活的 C 或 K 是符号值，不可变权重和卷积分组数可证明其唯一合法值。
特化时输入类型保留符号维度，在形状绑定时验证实际值。批量、空间和行维度不影响准入。相邻静态算子仍可特化。已知的秩、属性、数据类型关系、维度及 SSA 支配关系错误仍会报错。
完整算子的静态 ABI 检查与全局具体形状准入仍由 TileCompiler lowering 阶段负责。共享 Stage2 只在局部检查已知的具体约定。

`RunPassesFrontendCommon` 首先折叠由形状推导出的 Reshape 参数。折叠成功后刷新块元数据。
只有此次刷新或期间的形状推导可能带来新的折叠机会时，结构处理阶段才会重复折叠。
`Inference::kAroundStructure` 在结构处理前后都运行全量推导。结构改写可能删除约束来源或增加常量参数，即使某个算子的操作数没变，也要从当前块重新推导它的形状。共享权重批合并成功后，清理阶段结束时再做一次全量推导。
`Inference::kDeferred` 将推导交给 TileCompiler，在绑定具体输入后的形状阶段执行。
仅处理结构的辅助函数始终尝试初始折叠，遵循带缩放的 MatMulInteger、共享融合及注意力设置，跳过推导和末尾处理。
准备阶段遇到输入张量秩未知的算子时，会推迟到绑定提供秩后再处理。包括 SE 在内的保形算法都遵循当前输入轴，即使先前调用留下了具体的结果类型。
两个后端都调用 `src/paddle/frontend/passes_infer_shape.cc` 中的 `RunPassesInferShape(imported, phase, runtime)`。
仅接收程序的重载是供变换流程和手工构建的 PIR 使用的准备入口。

| 阶段 | 合法输入 | 必需结果 |
| --- | --- | --- |
| `ShapePhase::kPrepare` | 当前类型、原始输入符号和不可变常量 | 已知维度和符号关系。传入运行时作用域会报错。 |
| `ShapePhase::kBound` | 具体输入类型，以及可选的仅在本次调用内有效的 `TensorDataContext::RuntimeDataScope` | 在布局或派发前确定稠密张量的具体几何参数，并验证每个由操作数驱动的 Reshape 的目标形状。TileCompiler 不提供运行时数据。 |

每次遍历都为当前程序创建新的推导上下文。各轮折叠独立证明目标形状，旁支算子在全图推导中引入的等式不能授权折叠。全量推导成功后才发布结果，失败时仍可查询上次完整发布的事实。
重新绑定后保留 ONNX 原始 `dim_param` 标识。先前的结果类型不能用于证明后续调用的目标形状。
发布推导结果前丢弃临时数据和派生的整数值，包括经由 `module_init` 的 yield 返回的值。
`ShapeConstraintIRAnalysis::TryGetShapeOrDataForValue` 只查看已有条目，不回溯，也不根据结果类型补建缺失条目。

`InferMetaInterface` 计算具体几何参数。符号接口沿相同的 SSA 边传播关系和小规模整数值。
遍历先处理嵌套块，再处理其父块，并将每个 `cf.yield` 操作数映射到对应的 `module_init` 结果。对每个结果，检查当前两种推导的结论。
若形状不兼容，则报告算子和结果索引。访问使用方之前，先应用已证实的维度。SSA 值、数据类型、布局、LoD 和偏移量保持不变。标量结果和含零长度轴的张量同样适用。

Conv、ConvTranspose、Pool、MatMul、Copy、SE 及展开置换分别使用自己的推导接口。
打包权重的逻辑几何参数保持不变，包括 MatMul 未补齐的 N。Conv 根据当前输入、卷积核、步长和膨胀率重新计算 SAME/VALID 填充量。
调用方将具体的 `pads` 和 `paddings` 写入语义层 Conv，将 `paddings` 写入算法层 Conv。
展开置换先应用逻辑填充，再覆盖最后一个展开的采样点。Pool 和 ConvTranspose 保留声明的填充量供重新派发使用，并在每一帧调用各自共享的几何计算辅助函数。
固定块大小和已打包常量保持不变。

### 整数形状表达式

源图解析器在 PIR 导入前运行，提供常量 Slice 边界。完整推导前，PIR 折叠通过符号接口遍历每个 Reshape 目标形状的依赖项。
它只替换经证明的目标形状，更新外部输出句柄，并保留无关类型供延迟推导使用。两条路径都使用 `paddle/common/shape_expression.h`。

在一次 `kAroundStructure` 调用中，首次折叠只记录成功解码的不可变整数初始化器。结构前的全量推导和结构入口的第二次折叠分别将这些整数写入各自的新上下文。复用期间块参数及载荷必须保持不变。结构改写开始后、延迟推导、独立调用和运行时绑定均按当前输入重新读取。运行时值和算子推导出的中间值不参与复用。

* 分析跟踪 I32/I64 标量和最多含 64 个元素的向量。最终目标形状还需单独满足 `DDim::kMaxRank`。空向量表示已知的标量目标形状。
  它与长度为 1 的向量广播时，无论操作数顺序如何，结果长度仍为零。
* Gather 规范化负索引，Slice 使用 `NormalizeSliceRange`。缩窄位宽必须保持整数值不变。若发生溢出、除零或索引越界，则无法完成证明。
  未解析的目标形状在准备阶段仍作为 SSA 操作数保留，需要使用时若仍无法确定，则绑定失败。
* 当 `allowzero=0` 时，目标形状中的零表示复制当前输入的对应维度。用此标记替换符号目标前，必须证明对应轴的长度相等，包括嵌套 Reshape 取零时的分支。
  相互独立的未知维度不能证明相等。当 `allowzero=1` 时，字面值零不得与待推导的维度同时出现。
* 动态 Reshape 使用与不可变目标相同的 infermeta 规则验证原始目标形状。派发使用由此得到的类型。运行时数据不会保存为 IR 属性。
  静态视图改写还要求参数不可变，几何参数与声明一致，并保留可观察的图输出。

Default 将决定 Reshape 目标形状的运行时整数输入值纳入[执行器缓存](../architecture.md#动态形状缓存)签名。
缓存未命中时，`kBound` 推导会绑定同一份快照。命中历史记录时，还原具体的 SSA 类型、填充属性、布局和前向派发。
两条路径都保留已有的 OperatorItems 和结构特化结果。

来源信息使用不影响语义的 Value 属性记录，由共享替换辅助函数传播，因此严格的算子定义匹配器看不到用于诊断的来源属性。
`SourceOf` 直接读取仍保留的计算，包括嵌套的准备算子。融合后的实数 MatMul 保留源矩阵算子，带编码的 SE 保留执行缩放的 Mul。
删除任何定义值的算子之前，先更新图输出句柄。

<a id="preparation-and-runtime-consumers"></a>

### 准备阶段和运行时的使用方

浮点 Conv 的偏置在语义优化期间保留声明的类型。
只有 Stage2 特化会通过 `CastBiasToF32` 插入所需的 FP16 到 FP32 偏置转换，随后选择普通或 HP 尾处理的表示形式。
前端没有单独的偏置准备变换。常量类型转换会提升到初始化阶段，运行时偏置的类型转换留在前向计算中。

制订执行计划前，将 `reshape`、`squeeze` 和 `unsqueeze` 中可解析的字面量操作数折叠到 `shape` 或 `axis` 属性。
仅用于提供这些操作数的字面量，在 SSA 和图输出都不再引用时即可移除。
预打包提升将仅依赖常量的纯计算闭包划入 `pd_op.module_init`，通过 `cf.yield` 导出持久化结果。
其中包括常量偏置 DQ、F16 到 F32 偏置转换、字面量、权重打包和收尾参数准备。常量 Q/DQ 保留声明的结果类型。
若结果为 FLOAT16，则在任何扩宽类型的转换之前都必须保留其舍入效果。动态数据留在运行时图中。是否为常量由共享的纯度和依赖规则判定，不能只看操作数数量是否为零。

Stage 2 验证后，`ConstantBindings` 记录按序排列的有效数据源、直接读取项以及 Init 结果与 yield 操作数的对应关系。
判断依据包括 SSA 的使用情况（含捕获）和图输出。释放不再使用的数据，同时保留声明供分析使用。
若逐点折叠器能访问图输出列表，并确认自身产生的中间结果不在其中，则可以在这些结果最后一次使用后提前释放。

在 ORT Compile 中，Default 对每个分区只执行一次初始化区域。
满足对齐要求的独立折叠结果可直接提供只读槽位，也可替代保持布局不变、用于取得存储所有权的 Copy。每个槽位保留其存储块的所有者和范围。
执行器会对照所有这些存储块检查调用方的缓冲区。剩余的准备阶段 Item 按依赖顺序用标量或 RVV 实现执行，将结果写入计划好的存储区。
每个源绑定都可在最后一个读取它的 Item 执行后释放。共享存储只保留导出值和直接读取的值。其他准备结果按最后使用时间复用临时空间。
使用同一不可变数据源的各方共享一次 Copy，包括导入或实际生成外部端口时已插入的复制操作。原地存储的根对象保持独立。图输出保留各自可写的目标区域。

每个执行器从模板实例化私有的前向 Item 和可修改的 PIR，模板中的常量参数引用上述存储。
静态形状在 Compile 返回前完成 kernel 选择、几何参数调度和前向存储分配，动态形状则在输入绑定后完成这些工作。
若形状计划失败，可从同一模板重新构建，无需重复初始化。
当前可在准备阶段执行的操作包括复制、`pd_op.assign_value`、Conv/ConvTranspose/MatMul 权重打包、col_sum、col_scale、colsum_colscale_hp 和 Concat。
新增准备算子必须注册相应的执行实现。

Default 持有稳定的 DLTensor 记录，各使用方 Item 共享这些记录。每条记录对外提供以元素为单位的步幅，并保留经过校验的字节布局供存储规划使用。
重新派发时根据描述符的几何参数推导 kernel 所用的字节跨度。BindRuntimeBuffers 在启动前更新数据地址。
工作线程通过 Item 原有的描述符列表读取当前数据指针。对于直接转发或重复的图端口，若共享 Stage2 尚未生成独立输出，则通过显式 CopyOp 结果生成实际输出。
Predict 不会隐式执行最终复制。

重新派发和恢复历史计划时都要执行运行时内存规划。先对紧凑视图和显式原地版本分组，再在对齐的 8 MiB 内存区中复用生命周期已结束的存储范围。
普通输出不能复用同一算子仍在读取的输入。超大张量单独整块分配。每个 SSA 值保留自己的形状和步幅描述符。精确视图共享基址，原地版本保留各自的读取生命周期。
Copy 仍是独立生成实际存储的边界。内部分组可绑定到一个调用方输出。源自只读输入或持久化存储的根对象以及重复输出都需要显式复制。
工作线程执行前，BindRuntimeBuffers 传播选定的基址，不更改 OperatorItem 指针向量。准备阶段的 Item 用后即丢弃。
形状变化时持久化值保持不变。程序输入输出均不纳入这两类计划，只在调用时绑定到调用方缓冲区。

共享的外部输出复制规则保护持久化存储，避免其受调用方重新绑定影响。运行时输出仍直接绑定到调用方，准备阶段生成的图输出则在每次调用时由显式运行时操作复制。
准备完成后，常量的值、形状和数据类型均不可变。

### 其他原生支持范围

Default 支持现有的语义层 Conv、Unary、Binary、Pool、MatMul 和张量算子族，以及已迁移的 Stage2 算法。
Requantize 和单轴展开置换各有专用原生派发。Swish 和 Gelu 复用现有的一元算子实现。
LayerNorm、Attention、SwinAttention、SE 和 YoloDecode 均有 Default 原生执行实现。
Default 的 Attention 和 SwinAttention 共用支持步幅的 Attention 派发。
SwinAttention 按 PIR 操作数顺序传递五个输入描述符，使用独立的输出描述符和每个工作线程各自的工作区。
YoloDecode 通过已有的 contrib 元数据 Prepare 和工作线程 Forward ABI 使用共享的六输入 FP32/FP16 融合结果。
可选的原始布局改写及旧版自定义 ONNX 算子定义均不变。
共享融合既接受源标量除数，也接受 `[1]`，只有在证明完整模式成立后，才为该算子局部插入将标量转为长度为 1 的向量的 Reshape。
这样既满足现有六输入 ABI，又保留 Default 的逻辑标量导入策略，不影响其他标量使用方。运行时视图共享存储，初始化器视图走公共常量准备路径。
执行边界由注册表定义，不依赖优化器私有的判定函数。

独立的激活、语义层 ConvExpand 和转置改写变换 API 仍可直接使用和测试。
Default 不再单独按序运行这些变换，统一采用完整的共享流程，其中包括特化阶段的转置规范化和尾处理融合。
原先要求仅含语义算子的 IR 或仅针对特定后端的一元 QDQ 的测试，应改为验证共享输出约定和实际可执行行为。

### 多维矩阵打包和填充操作数

`pd_op.conv1d_im2col_mmt4d` 和 `pd_op.conv3d_im2col_mmt4d` 沿用九槽位矩阵 ABI，依次为特征、打包权重、偏置、最小值、最大值、填充值、缩放因子、修正值和输出零点。
strides、dilations、kernel_size 各包含与空间秩相同数量的元素。paddings 先列出所有轴的起始端，再列出所有轴的末端。
NWC 和 NDHWC 均为通道在末尾的格式。
`logical_weight_shape` 保留 `[OC, IC/group, spatial...]`，`padding_algorithm` 在运行时形状变化时保留 SAME/VALID 策略。
普通偏置使用 FP32，HP 尾处理所需的 FP16 偏置由显式的最终类型转换或 HP 参数准备生成。

对应的 `conv1d_mmt4d_pack_weight` 和 `conv3d_mmt4d_pack_weight` 算子携带 nb、kb、perm_inner 和 group。
两者读取逻辑 O/I/空间维顺序的权重，生成 `[group, ceil(OC/group/NB), ceil(K/KB), NB, KB]`，当 perm_inner 为 true 时交换末两轴。
K 按先空间采样点、再输入通道的顺序遍历。将空间前缀展平为已有标量二维打包实现的高度参数即可保持这一顺序。一维时高度为 1，宽度为卷积核宽度。
三维时高度为 KD×KH，宽度为 KW。
共享变换将常量 DQ、类型转换及打包组成的闭包提升到初始化阶段，因此未融合的非对称权重 QDQ 卷积保留显式 DQ，并交给使用打包权重的浮点算子执行。
这不意味着支持非对称融合 INT8 修正 ABI。

显式填充张量必须同时覆盖特征通道范围和补齐后的完整归约行 `ceil(K/KB)*KB`。IME2 对缺失行进行特征打包时，读取可能超出逻辑通道向量，因此需要该范围。
深度卷积的填充范围为 `ceil(C/NB)*NB`，覆盖最后一个通道块。这些与形状无关的张量由预运行阶段生成，保存在持久化内存中。
使用方不得在派发初始化时重新构建或自行扩展。

Default 和 TileCompiler 都将现有的 `disable_float16_epilogue` 编译选项传给共享 Stage2。
该选项在选择 MB/NB/KB 之前就参与特化。运行时派发不能切换已公布的尾处理和打包 ABI。
INT8 HP 准入检查必须证明每个通道的缩放因子以及完整折叠后的偏置 `bias / output_scale - input_zero * weight_sum * combined_scale + output_zero` 都能表示为有限的 FP16 值。
证明时读取不可变初始化器或偏置的 DQ/Cast/复制闭包，不替换显式预运行操作。闭包未知或不安全时保留普通尾处理。

共享的无输出 Q 的 Conv 融合允许 Conv1D/2D/3D 使用 INT8 计算，默认输出 FP32，也可输出 FP16。
它沿用已有的 MMT4D DEQUANT 路径，保留可观察的 DQ 和实数输出。
存在输出 Q 时，Conv1D 和 Conv3D 复用经过验证的同一个 Conv 绑定器及常量偏置折叠逻辑。若编码、累加范围或激活边界不受支持，则保留显式 Q/DQ。
Conv2D 沿用原有的整数输出和 HP 准入规则。
Direct1D 统一复用 `1xKW` `spe_direct_conv2d_quantize_v2` 内核，为 K1（KW3/5/7/11、D1）与 K3（`KW ∈ {3, 5, 7, 11}`, `dilation ∈ [1, 16]`）的 INT8/FP32/FP16 输出做特化，符合 DW/GDW 条件的卷积仍优先使用专用内核。其三维算子定义和准备好的六维权重仍显式保留。INT8 Direct2D 的 3x3 S1/S2、5x5 S1 和 7x7 S2 按[每组通道策略](op_strategy.md#pd_opconv2d_direct)选择，INT8、FP32、FP16 输出共用阈值。
下游 TileCompiler 一维 lowering 的支持边界不变。

### 规范化的原生注册表与池化执行

Default 直接按最终算子名称派发，不使用 ONNX 别名注册表或属性反向映射。
共享导入器将 LeakyRelu 的 alpha 转为 negative_slope、Swish 的 alpha 转为 beta、Selu 的 gamma 转为 scale，沿用已有的 HardSigmoid 将 alpha/beta 转为 slope/offset 的做法。
来源信息仍用于诊断。原生 PRelu 在运行时形状绑定后仍检查广播方向。

共享全局池化算法命名为 `pd_op.poolnd_global_avg` 和 `pd_op.poolnd_global_max`，算子定义、特化、SPMD 注册及 lowering 均严格使用这两个名称。
全局形状推导与 Default 归约支持秩 3、4、5，保留 N 和 C 并将所有空间维度归约到 1。
沿用同一个 NC kernel ABI，传入已校验的空间维度乘积，无需新增 kernel。TileCompiler 全局池化 lowering 仍仅支持四维。
原生局部 Pool1D、Pool2D 和 Pool3D 使用按秩区分的显式算子，共享仅处理有效采样点的标量或 RVV 回退实现。Pool2D 保留现有的行表快速路径。
共享前端负责这三种局部池化的导入、推导和特化，局部池化有六个操作数槽位，全局池化保留五个。局部一维和三维池化通过 Default 执行。
由于未提供新的分块 lowering 实现，TileCompilerBackend 在查询按名称声明的支持集合前就会拒绝这两种局部池化。
导入时选择具体池化类型，不受符号维度和向上取整模式影响，不经过通用 `pd_op.pool2d` 中间形式。
Stage2 添加目标分块属性，准备可选的局部填充操作数，不改变算子类型或操作数位置。在 Stage2 前没有 `mb` 和 `nb`，已完成准备的算子保留已有调度元数据。
只有证明窗口池化与全局池化等价时才需要验证空间覆盖范围。具体的窗口算子定义保留 `padding_algorithm`、向上取整、膨胀率和除数属性。
共享几何计算逻辑在刷新形状和原生重新派发时解析 SAME/VALID/EXPLICIT，不改变不可变的策略。通道维度为符号值时，可选填充操作数留空，不创建大小为负的常量。
原生多维回退和行表 kernel 不读取这一填充操作数。多维采样点表使用每个工作线程的外部工作区。
完整的内部窗口沿末轴滑动此表，到达边界时重新计算采样点有效性和按声明填充量确定的除数。回退路径的 Run 不分配内存，也没有公开的运行时采样点调用。
三个空间秩的局部平均池化在浮点和静态 INT8 下均支持向上取整和非方形几何参数。INT8 平均池化支持相互独立的逐张量编码。最大池化保留输入编码，并显式转换输出。
新增的有效采样点 kernel 不读取填充向量。TileCompiler 的 lowering 仍明确限定为向下取整模式。

共享恒等清理仅在完整校验形状、类型和语义属性后，才会移除单点、步长为 1、填充量为零的局部池化。已绑定的 INT8 池化会变成显式的五操作数再量化，保留输入和输出两套编码。
仅输出形状相同不足以证明恒等。


### 规范的视图算子定义

共享导入器生成带 `axis` 的 `pd_op.squeeze` 和 `pd_op.unsqueeze`，将不可变的整数轴或形状操作数折叠为单个属性，同时保留激活的符号维度。
Squeeze 按输入秩规范化负轴，Unsqueeze 按输出秩规范化负轴。重复或无效的轴会导致失败。Default 保留逻辑秩为零的张量。
TileCompiler 现有的标量存储适配仍由其导入选项控制。

`pd_op.flatten` 将 `start_axis` 到 `stop_axis` 之间的轴合并，包括两个端点。
因此，ONNX Flatten 的前缀和后缀乘积最多转换为两次按范围执行的 Flatten。前缀或后缀为空时使用 Unsqueeze。推导时保留两个符号乘积。
Default 后端验证与导入共用逻辑秩和轴检查，要求输入秩已知，轴为 `[-rank, rank]` 范围内的整数（默认为 1）。负轴只规范化一次，两个端点都合法。
若秩未知，导入后的后端验证会拒绝该输入，即使轴为 0 也一样，不会将其视为标量。声明为秩零的标量支持轴 0，长度为 1 的一维向量仍为一维。
秩已知但维度为符号值时仍受支持，无需静态求出乘积。Reshape 支持用零表示复制维度和一个待推导的维度，避免将值为零的已知乘积用作除数。
Identity 导入为已有的 `pd_op.assign`，IdentityOpClean 可在更新图输出的同时折叠它。
之后 ExternalPortCopy 为调用方生成独立的实际输出。常量视图使用共享的纯计算准备规则，原生执行实现也支持残留的视图算子。


## Default 的归约与旧版 Softmax 算子族

Default 在公共前端的末尾、第二次形状推导之后，启用该后端专用的 Max DQ 传播以及 Mean/Sum QDQ 绑定。
仅 Default 会得到五槽位的带编码 Mean/Sum。Max 仍仅有一个量化码操作数，输出编码发生变化时仍执行再量化。
Softmax 和 LogSoftmax 在导入时规范化 ONNX 轴。
opset ≤ 12（默认轴 1）先使用 `reshape(shape=[0, ..., -1])`，沿 `axis=-1` 做相应的单轴归一化，再通过 Reshape 还原输入形状。
opset ≥ 13 保留其单轴语义（默认轴 -1）。静态还原使用形状属性，因此旧版算子定义在各维均为静态正值时可供 TileCompiler 使用，无需运行时形状操作。
TileCompiler 拒绝旧版的动态形状或空形状，Default 仍保留这些形式。
若秩已知且需动态还原，则用 `pd_op.shape64(original_input)` 作为最终 Reshape 的形状操作数。
Default 的 Shape64 Item 在运行时写入当前的 I64 维度。
infermeta、符号推导和 Reshape 重新派发从该源的元数据推导目标形状，不依赖可变常量或尚未执行写入的形状缓冲区。多个未知维度保留各自的原始符号。
Reshape 在推导 `-1` 前先约去复制的维度，包括复制的零长度维度。
两个后端都执行标准的单轴 Softmax 和 LogSoftmax，保持输出形状和数据类型不变，外围视图沿用常规布局规划。

## 仅 Default 支持的扩展归一化算子定义

`pd_op.rms_norm`、`pd_op.simplified_layer_norm`、`pd_op.skip_simplified_layer_norm`、`pd_op.instance_norm` 和 `pd_op.group_norm` 使用 ONNX 语义，取代此前未使用的 Paddle 训练算子定义。
RMS 和 Simplified 使用 `axis`，空间归一化显式使用 `channel_axis`，Group 还记录 `groups`、`group_affine`（opset 18/20）和 `round_normalized`（opset 21 及以上）。
只接受 FP32 的 `stash_type=1`。

RMS 和 Simplified 的操作数槽位为 `[x, scale, xs, xz, ys, yz]`，Instance 和 Group 为 `[x, scale, bias, xs, xz, ys, yz]`，SkipSimplified 为 `[x, skip, scale, bias, xs, xz, ss, sz, ys, yz]`。
浮点形式的编码槽位留空。RMS、Instance 和 Group 有且仅有一个结果 Y，不带 `output_mask`。
只有 Simplified 和 SkipSimplified 使用 `output_mask` 保留 ONNX 请求的结果位置。
Simplified 可选的均方根倒数结果中，每个归一化后缀维度均为 1。Skip 的各个结果依次为 Y、零均值、均方根倒数和归一化前的和。
若请求了后面的结果，前面省略的槽位会赋予有效的归约后张量类型，运行时内存规划不会接收到未定义结果。

Default 专用的 QDQ 绑定保留浮点仿射参数依赖，只有全部辅助结果都不可观察时才融合主输出。
派发分别调用 DQ、浮点归一化和 Q 的 kernel，在外部规划的工作线程缓冲区中使用 FP16 中间值并以 FP32 累加。
Default 在 `spine_norm.cc` 中将这些 Item 与 LayerNorm 归为一组，使用同一个编译期特化的归一化派发实现。
各算子族保留独立的公开浮点 kernel 入口，内部带类型的策略共享行处理逻辑，保留各族的算术和输出约定。Q/DQ 仍由派发层编排，不新增量化归一化包装层。
现有 TileCompiler LayerNorm 的浮点及量化 kernel ABI 均不变。共享前端注册这些算子定义并不意味着 TileCompiler 可以执行它们。
本次未新增 TileCompiler 能力、SPMD 接口、lowering 实现或 CodeGen 调用。

## Slice 到 Split 规范化与 GeGLU / SwiGLU 融合

标准域独立节点也可直接导入这两个 PIR。共享前端按 `(A, B)` 的顺序保留操作数，激活 A 后乘 B，禁止广播。
`GeGLU`（opset 29）保留 `approximate`，默认 `none`，可选 `tanh`。
`SwiGLU`（opset 28）仅接受缺省或值为 1 的浮点 `alpha`，导入时将其移除以匹配 `pd_op.swiglu` 的固定语义。
Default 在动态维度绑定后复核两路输入与输出同形。TileCompiler 要求静态正尺寸且秩为 1 到 4。

公共前端 `RunStructure` 新增三项与后端无关的通用变换，Default 与 TileCompiler 共用：

- **`slice_to_split_pass`**（位于 `tensor_view_canonicalize_pass` 之后、`concat_slice_elimination_pass` 之前）：将作用于同一源张量、同一规范化轴、单位步长（`strides=[1]`）的一组单轴 `pd_op.slice`（切片轴源维度为静态正值，未切片轴允许为 `-1`）在证明其规范化区间无重叠且完整覆盖 `[0, extent)` 后，按区间升序合并为单个 `pd_op.split`，支持任意顺序排列、重复相同区间共享输出以及定点重扫安全处理嵌套切片。改写会保留外部图输出句柄并同步符号形状（`pd_op.split` 同步支持 1D 形状张量的符号 `data()` 按段传播）；合并为 `pd_op.split` 后，后续 `concat_slice_elimination_pass`、`matmul_split_bias_pass`、`external_port_copy_pass` 与 Default 的末轴/首轴零拷贝跨步视图规划可直接生效。
- **`geglu_fusion_pass` / `swiglu_fusion_pass`**（位于 `matmul_split_bias_pass` / `matmul_view_fold_pass` / `tensor_view_canonicalize_pass` 之后、`external_port_copy_pass` 之前）：分别将 `pd_op.multiply(pd_op.gelu(x), gate)` 与 `pd_op.multiply(pd_op.swish(x), gate)`（均支持交换操作数顺序）融合为 `pd_op.geglu(x, gate)`（保留 `approximate` 属性 `"none"` 或 `"tanh"`）与 `pd_op.swiglu(x, gate)`（前序 `swish_fusion_pass` 已将 `x * sigmoid(x)` 规范化为 `pd_op.swish(x)`）。准入条件要求激活与乘法均同块且非量化、数据类型为匹配的 FP32 或 FP16、激活结果仅有单处使用且非图输出，并且必须严格证明 `x` 与 `gate` 形状完全一致（全静态相等、`x == gate`、`ShapeConstraintIRAnalysis` 逐维相等、同一 `pd_op.split` 等长分段或同一 `pd_op.slice` 源/轴的等长切片）；任何可广播或无法证明同形的情形均保持原状。

Default 通过 `SelectBinaryDispatch`（`pd_op.geglu` / `pd_op.geglu_tanh` / `pd_op.swiglu`）绑定 `spe_binary_2d<T, T, T, GegluErf/GegluTanh/Swiglu>`，可直接消费 `pd_op.split` 生成的跨步视图；TileCompiler 通过 `spmd_parallel_interface`、`spmd_temp_buffer_interface`、`LowerEltwise` 与 `kernel_abi` 接通 `spe_binary_2d` 同形 lowering。

## RoPE 融合、Attention 布局规范化与 Default FP16 边界扩展

公共前端 `RunStructure` 在 `swiglu_fusion_pass` 之后、`external_port_copy_pass` 之前顺序执行：

1. **`identity_op_clean_pass(preserve_direct_port_copy=true)`**：提前清理内部 1-output `pd_op.split`（单输出且与输入类型一致）、`pd_op.assign`、同类型 `pd_op.cast` 与单输入 `pd_op.concat`，避免恒等 `Split` 阻断后续 Attention 布局重写；对直接连接图输入或图输出端口的单输入 `Concat` / 单输出 `Split` 延迟至 `external_port_copy_pass` 之后再清理，以确保退化直通图仍物化边界 `pd_op.copy`。
2. **`rotary_embedding_fusion_pass`**：匹配静态正尺寸且末轴 `D` 为偶数的完整半旋转模式 `Add(Mul(x, cos_full), Mul(Concat(Neg|Mul(-1)(hi), lo, axis=-1), sin_full))`（兼容 `Split` 与 `Slice`、交换律及 3D `[S, H, D]` / 4D `[B, H, S, D]`）。仅在逐位证明常量缓存前后半段严格相等（`memcmp`）或动态缓存来自同一 SSA 值 `Concat(u, u)` / `Cos|Sin(Concat(u, u))` / `Tile(u, 2)` 时，提取紧凑 `[1|B, S, D/2]` 半宽缓存（同块 Q/K 共享）并重写为非交错 `pd_op.rotary_embedding(interleaved=0)`。
3. **`attention_layout_pass`**：
   - 规则 1（QKV 切分规范化）：将 `Reshape([...prefix..., M, ...inner...]) -> [Transpose(M -> axis 0)] -> Split(axis=0|prefix_len, sections) -> [unit-axis Transpose] -> Squeeze/Reshape` 重写为末轴 `Split(x, axis=-1, sections=[section_k * inner, ...]) -> 逻辑视图`，为 Default 的末轴 `Split` 别名规划提供候选；其中无转置的 Form B 同时支持非等长打包 GQA 切分（如 `sections=[Hq, Hkv, Hkv]`），有转置的 Form A 保持各 section 为 1。在 `ShapeConstraintIRAnalysis` 证明前缀符号维一致且切分份数与内层尾轴均为静态正数时支持动态前缀维（优先单 `Reshape`，遇到非末维静态单例轴导致多动态轴错位时回退为有界 `[Squeeze] → Reshape → [Unsqueeze]`）；要求上游 `Reshape`/`Transpose` 中间值私有且原 `Split` 结果不直接导出（共享的 `Split` 结果通过恢复原形状的逻辑视图统一替换），并拒绝未证明或不可表示的动态维度以及交换非单例轴的 `Transpose`。
   - 规则 2（无掩码 4D→3D Attention）：将三输入无掩码 `pd_op.attention` 两侧的头维转置（含 `B==1` 下输入/输出侧对称的 `Unsqueeze(0)` / `Squeeze(0)` 或等价 `Reshape`）规范化为 rank-3 `[B, S, H*D]` `pd_op.attention`；在 `ShapeConstraintIRAnalysis` 证明各分支输入/输出头换轴链符号维一致且 `H`、`D`、`Dv` 为静态正数时支持动态 `B` / `S`，显式拒绝四输入带掩码 `pd_op.attention`、`pd_op.swin_attention` 及会跨过末轴 Split 步幅边界的合并。

输入缩放吸收与精度策略边界：

- `attention_fusion_pass` 中的 `AbsorbInputScales` 对三输入无掩码 `pd_op.attention` 仅在算子本身已为 `Float16Type` 时吸收前置标量乘法（四输入带掩码 Attention 与 `swin_attention` 保持原有行为），避免在 FP32 三输入 Attention 上先吸收外部缩放、随后 `attention_precision_pass` 将 `Cast(F32->F16)` 移至缩放前导致大输入溢出（如 `1e5 * 1e-5`）。
- 当 Default 启用 `expand_attention_fp16_region`（`dense_accuracy_level == 1`）时，`attention_precision_pass` 在 `pd_op.attention` 上游原子校验闭合 Q/K/V 区域（私有视图、单外轴转置、`pd_op.rotary_embedding`、共享 3 路 `pd_op.split` 与 QKV 矩阵乘边界），仅当分支上游本身已处于闭合 FP16 区域内（经 `RoPE` 或 QKV 矩阵乘）时才吸收该分支私有的 FP32 标量缩放；`F32 -> F16 Cast` 经支配安全缓存按 SSA 值去重并尽量下沉至 QKV 矩阵乘输出（供 `qdq_fusion_pass` 吸收为 `INT8 -> FP16` 并保留延迟缩放守卫），下游若仅馈入 `pd_op.dynamic_quantize_linear` 则直接传入 FP16（`half_dynamic_quantize_clean_pass` 同步清理 QDQ 阶段新引入的 `F16 -> Cast(F32) -> DQL`）。TileCompiler 与 `dense_accuracy_level == 0` 保持关闭。

## PatchEmbed 融合与目标专化

`patch_embed_fusion_pass` 由 `FrontendPassOptions::fuse_patch_embed` 控制（在 `DefaultFrontendOptions` 与 `TileFrontendOptions` 中均启用），在两轮 QDQ 与清理之后、最终形状推断之前执行，将视觉/声谱编码器头部的无重叠二维 patchify 子图融合为语义级 `pd_op.patch_embed`：

- **模式 1（Conv2d patchify，浮点与 INT8）**：匹配 `data_format == "NHWC"`、`strides == kernel_shape`（含 `1×P`/`P×1` 非方 patch）、`paddings == 0`、`dilations == [1, 1]`、`group == 1`、无融合激活、空间维经静态或符号整除证明的常量权重 `pd_op.conv2d`（`precision == "float"` 或 `precision == "int8"`，含 INT8 Requant 与 Real-Output Dequant），按需吸收上游 `NCHW -> NHWC` `Transpose([0,2,3,1])`（记录 `data_format="NCHW"`）、浮点 `FP32 -> FP16` `Cast` / `UINT8` 线性归一化链（折叠为标量或按通道 `norm_scale`/`norm_bias` 属性），或 INT8 同编码标量 `pd_op.quantize_linear(FP32/FP16 -> INT8)`（支持 `Q -> Transpose -> Conv` 与 `Transpose -> Q -> Conv` 两种顺序），并折叠经静态/显式 shape 或符号分析证明语义等价的下游 token 展平链为 `"NLC"` / `"LC"` 或保留 `"NHWC"`。
- **模式 2（合并重排 MatMul）**：匹配 `UINT8`/`FP16`/`FP32` `NHWC` 输入经像素归一化（对 `UINT8` 折叠为 `norm_scale`/`norm_bias` 属性）、非重叠 `Ph x Pw` patch 切分与可选递归 2D/单轴/Z-order 合并重排（`merge_factors`，如 MiniCPM `[2,2,2,2]`、Qwen `[2,2]`）、可选沿时间轴重复拼接（`temporal_repeat`，前端改写前先验证权重折叠有限性）及常量 RHS `pd_op.matmul(transB=true/false)`（无融合激活）的完整链条，统一改写为 `pd_op.patch_embed`。

阶段 2 `SpineOpSpecializationPass`（由 `OpSpecializationPolicy::patch_embed` 控制，在 `DefaultSpecializationOptions` 与 `TileSpecializationOptions` 中均启用）将浮点与 INT8 `pd_op.patch_embed` 通过生成式 `PatchEmbedMmt4dOp` 专化为 10 槽固定位置操作数的 `pd_op.patch_embed_mmt4d`（以 `logical_weight_shape=[Cout,C,Ph,Pw]` 作为通道与 patch 几何唯一真相源）：对 `temporal_repeat > 1` 的常量浮点权重在 FP32 累加中沿时间轴折叠；`NHWC` 复用 `pd_op.conv2d_mmt4d_pack_weight`（HWC K 序），`NCHW` 复用 `pd_op.reshape + pd_op.matmul_mmt4d_pack_weight(transB=true)`（CHW K 序）；INT8 路径复用 `SelectDenseTile`（经 `ProveInt8HpScaleSafety` 证明安全时自动启用 K3 HP `32×32×16`）与 `PrepareQuantization`，并按需透传输入量化参数 `x_scale`/`x_zp`，所有常量准备自动提升至 `pd_op.module_init`。随后 `SpineConvAddFusionPass` 可将同形状浮点 `pd_op.add`（含浮点和实数输出 INT8 Dequant 的 `patch_embed_mmt4d`）写入槽位 4 并置 `has_residual=true`。Default 后端与 TileCompiler（`kWholeOperator` 经 `PatchEmbedPrepare`/`PatchEmbedForward`）共享 `src/contrib_ops/patch_embed.{h,cc}` 内核，在运行时以 1D/2D 无锁切分结合 K3 硬件 TCM 暂存、M×N 宏分块与 RVV 直接 FMA 归一化/量化采集 patch 到 MMT4D 左矩阵并复用 `spe_mmt4d_v2` / `spe_mmt4d_quantize_v2` 及残差变体。
