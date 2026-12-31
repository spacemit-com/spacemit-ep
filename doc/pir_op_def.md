# PIR 算子定义

本页覆盖 SpacemiT-EP 的 `RegisterOperatorDialect()` 注册的 **209 个 `pd_op.*`**。其中 **155** 个由 `ops.yaml` 生成，**49** 个在 `spine_op.h/.cc` 中定义，另有 **3** 个手写通用算子和 **2** 个控制流算子。注册以 C++ 的方言入口为准。 [方言注册] [YAML 定义] [生成器] [手写通用定义] [控制流定义] [Spine 定义]

`SpineGraphImporter` 通过统一的 `ImportOpRule` 映射表驱动 6 阶段节点派发（`LookupPdOp` 直接复用同一张表作为唯一真相源，构建时校验名称非空、无重复登记及阶段组合合法性）：阶段 1 解析目标 `pd_op`（含按张量秩选择 Conv、ConvTranspose、局部 Pool、Resize 及按方向选择 BitShift）；阶段 2 执行通用与算子专用属性归一化；阶段 3 按 `OperandPolicy` 收集操作数；阶段 4 执行量化前准备或直接展开（`ConstantOfShape`、`Shape`、`Gather`、`GatherElements`、`DeformConv`、`YoloDecode`、`LSTM`/`DynamicQuantizeLSTM`）；阶段 5 统一补齐量化槽位并按 `ResultTypePolicy` 生成结果类型；阶段 6 执行后置规范化（静态 QDQ、`Softmax`/`LogSoftmax` 旧 opset、`Flatten`）或默认单 op 创建。后端可接受的 ONNX 版本、数据类型和形状见 [ONNX 支持算子](supported_operators.md)。 [SpineGraph 导入器]

Default 与 TileCompiler 共用逻辑张量类型。`kBool` 与 `BoolType`、`kUInt8` 与 `UInt8Type` 分别双向转换。
`Cast.to` 与输出类型冲突时，导入错误包含源节点名。标量在 PIR 中保留空维度，未知秩使用未设置的 `DDim`。
`Squeeze([1])` 的结果是标量，其 `Shape` 输出为长度零的 INT64 向量。标量执行 `Flatten(axis=0)` 得到 `[1,1]`。

`com.microsoft::DynamicQuantizeMatMul` v1 在导入时将左输入接到
`pd_op.dynamic_quantize_linear` 和 `pd_op.dequantize_linear`。左侧 DQ 使用动态量化产生的 INT8
数据、FP32 标量 scale 和 INT8 标量 zero point。右侧按输入类型反量化，以权重最后一轴作为列轴，
缺省 zero point 由导入器补为同型全零常量。两个 DQ 结果与可选列 bias 接入 `pd_op.matmul`，
MatMul 绑定原节点的结果和来源信息。

## 通用算子

[生成器] 从两个方言各自的 `ops.yaml` 生成只读的 [PD 构图描述表] 和 [CINN 构图描述表]。
通用构造器按完整算子名查一次 `PdOpSchema`，按声明顺序收集参数。描述表保存常规输入计数、属性名、类型和物化标志。
`OpInferRule` 独立选择静态推断、符号推断和输出类型构造策略。

PD 构造器将每个 `Tensor` 或 `Tensor[]` 参数计为一个常规输入。常规输入之后的 SSA 值可以占用可物化的属性槽，
例如 `reshape` 接受已有的形状张量后，下个参数对应 `result_axis_roles`。`pad` 的 `pad_value` 保留为属性。
未登记的名称沿用一个常规输入和空属性列表。CINN 保留全部属性，参数收集器沿用计数 1，此值不限制实际的张量输入数量。

下表按 YAML 的张量参数和结果次序列出定义。`?` 表示 schema 明确标注为可选的张量槽位，`Tensor[]` 表示张量列表。构造参数的 `*` 表示通用 `BuildPdOperation` 可把该参数物化成 SSA 操作数，标量用 `pd_op.full`，整数数组用一维 INT64 `pd_op.assign_value`。未标星号的构造参数为属性。 [YAML 定义] [通用构造]

表中的 `=` 为 YAML 声明值。通用 `Build` 自动补齐的值集中在 `AddPdDefaultAttributes`，包括 `gather`、`concat`、`empty`、`full`、`scale`、`accuracy_check`、`isclose`、`yolo_decode` 的部分参数。量化槽位补齐和各自的 InferMeta、符号推断或执行属性解析还有独立的缺省规则。通用 `Build` 允许调用方传入显式结果类型，通用类挂接静态和符号形状推断接口。 [通用构造] [静态推断] [符号推断] [量化操作数]

### 逐元素算术、比较与激活

| PIR 名称 | 张量参数 → 结果 | 构造属性与参数值 | 语义 |
| --- | --- | --- | --- |
| `pd_op.abs` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素取绝对值。 |
| `pd_op.add` | `x, y, x_scale, x_zp, y_scale, y_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 按广播规则相加。 |
| `pd_op.atan2` | `x, y` → `out` | 无 | 以 `x` 为纵坐标、`y` 为横坐标，求带象限的角。 |
| `pd_op.bitwise_and` | `x, y` → `out` | 无 | 逐元素按位与。 |
| `pd_op.bitwise_left_shift` | `x, y` → `out` | 无 | 逐元素无符号逻辑左移（移位量大于等于位宽时置 `0`）。 |
| `pd_op.bitwise_not` | `x` → `out` | 无 | 逐元素按位取反。 |
| `pd_op.bitwise_or` | `x, y` → `out` | 无 | 逐元素按位或。 |
| `pd_op.bitwise_right_shift` | `x, y` → `out` | 无 | 逐元素无符号逻辑右移（移位量大于等于位宽时置 `0`）。 |
| `pd_op.bitwise_xor` | `x, y` → `out` | 无 | 逐元素按位异或。 |
| `pd_op.cast` | `x` → `out` | `dtype: DataType` | 逐元素转为目标 `dtype`，保持形状。 |
| `pd_op.ceil` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素向上取整。 |
| `pd_op.celu` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `alpha: float = 1.0`, `precision: str = "float"` | CELU 激活，`alpha` 控制负半轴的指数支路。 |
| `pd_op.clip` | `x` → `out` | `min: Scalar(float)`\*, `max: Scalar(float)`\* | 逐元素裁剪到给定上下界。导入和执行路径支持缺省界限以及常量属性形式。INT8 形式见下文。 |
| `pd_op.cos` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素余弦。 |
| `pd_op.cosh` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素双曲余弦。 |
| `pd_op.divide` | `x, y, x_scale, x_zp, y_scale, y_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 按广播规则相除。 |
| `pd_op.elementwise_pow` | `x, y` → `out` | 无 | 普通二输入逐元素幂。 |
| `pd_op.elu` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `alpha: float = 1.0f`, `precision: str = "float"` | ELU 激活，`alpha` 缩放负半轴的指数支路。 |
| `pd_op.equal` | `x, y` → `out` | 无 | 逐元素相等比较。 |
| `pd_op.erf` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素误差函数。 |
| `pd_op.exp` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素自然指数。 |
| `pd_op.expm1` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素计算 `exp(x) - 1`。 |
| `pd_op.floor` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素向下取整。 |
| `pd_op.floor_divide` | `x, y` → `out` | 无 | 逐元素相除后向下取整。 |
| `pd_op.gelu` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `approximate: bool = false`, `precision: str = "float"` | 高斯误差线性激活。YAML 的 `approximate` 为布尔值，Default 执行使用字符串 `"none"`（erf 公式）或 `"tanh"`。 [Default 一元算子] |
| `pd_op.geglu` | `x, gate` → `out` | `approximate: str = "none"` | 融合 GeGLU：`gelu(x, approximate) * gate`。`approximate` 须为 `"none"` 或 `"tanh"`；仅支持非量化同类型 FP32/FP16 且要求 `x`、`gate`、`out` 严格同形（不支持广播）。Default 与 TileCompiler 均支持。 |
| `pd_op.swiglu` | `x, gate` → `out` | 无 | 融合 SwiGLU：`swish(x) * gate = (x * sigmoid(x)) * gate`。仅支持非量化同类型 FP32/FP16 且要求 `x`、`gate`、`out` 严格同形（不支持广播）。Default 与 TileCompiler 均支持。 |
| `pd_op.greater_than` | `x, y` → `out` | 无 | 逐元素大于比较。 |
| `pd_op.greater_equal` | `x, y` → `out` | 无 | 逐元素大于等于比较。 |
| `pd_op.hard_sigmoid` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `slope: float = 0.2`, `offset: float = 0.5`, `precision: str = "float"` | 将 `slope * x + offset` 限制在 `[0, 1]`。 |
| `pd_op.hard_swish` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 计算 `x * clip(x / 6 + 0.5, 0, 1)`。 |
| `pd_op.is_nan` | `x` → `out` | 无 | 逐元素检测 NaN。 |
| `pd_op.isclose` | `x, y` → `out` | `rtol: Scalar(double) = 1e-5`\*, `atol: Scalar(double) = 1e-8`\*, `equal_nan: bool = false` | 逐元素检查 `abs(x - y) <= atol + rtol * abs(y)`，`equal_nan` 控制成对 NaN。 |
| `pd_op.leaky_relu` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `negative_slope: double = 0.02`, `precision: str = "float"` | 负半轴乘 `negative_slope`。导入 ONNX 时从 `alpha` 取得该值，缺省为 `0.01`。 [SpineGraph 导入器] |
| `pd_op.less_than` | `x, y` → `out` | 无 | 逐元素小于比较。 |
| `pd_op.less_equal` | `x, y` → `out` | 无 | 逐元素小于等于比较。 |
| `pd_op.log` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素自然对数。 |
| `pd_op.log1p` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素计算 `log(1 + x)`。 |
| `pd_op.logical_and` | `x, y` → `out` | 无 | 逐元素逻辑与。 |
| `pd_op.logical_not` | `x` → `out` | 无 | 逐元素逻辑非。 |
| `pd_op.logical_or` | `x, y` → `out` | 无 | 逐元素逻辑或。 |
| `pd_op.logical_xor` | `x, y` → `out` | 无 | 逐元素逻辑异或。 |
| `pd_op.max_n` | `x[]` → `out` | 无 | 对 `N >= 1` 个同型张量按广播规则逐元素取最大值（浮点遵循 PropagateNaN）。 |
| `pd_op.maximum` | `x, y` → `out` | 无 | 按广播规则取两个值的较大值。 |
| `pd_op.mean_n` | `x[]` → `out` | 无 | 对 `N >= 1` 个同型浮点张量按广播规则逐元素求算术平均。 |
| `pd_op.min_n` | `x[]` → `out` | 无 | 对 `N >= 1` 个同型张量按广播规则逐元素取最小值（浮点遵循 PropagateNaN）。 |
| `pd_op.minimum` | `x, y` → `out` | 无 | 按广播规则取两个值的较小值。 |
| `pd_op.mish` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | Mish 激活：`x * tanh(softplus(x))`。 |
| `pd_op.mod` | `x, y, x_scale, x_zp, y_scale, y_zp, out_scale, out_zp` → `out` | `fmod: int = 0`, `precision: str = "float"` | 按广播规则逐元素取模；`fmod=0` 为整数 floor 取模，`fmod=1` 为整数截断取模或浮点 `fmod`。 |
| `pd_op.multiply` | `x, y, x_scale, x_zp, y_scale, y_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 按广播规则相乘。 |
| `pd_op.neg` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素取负。 |
| `pd_op.not_equal` | `x, y` → `out` | 无 | 逐元素不等比较。 |
| `pd_op.pow` | `x, y, x_scale, x_zp, y_scale, y_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 按广播规则计算 `x` 的 `y` 次幂，带量化编码形式。 |
| `pd_op.prelu` | `x, alpha, x_scale, x_zp, y_scale, y_zp, out_scale, out_zp` → `out` | `data_format: str = "NCHW"`, `mode: str = "all"`, `precision: str = "float"` | 非负元素保持原值，负元素乘张量 `alpha`。量化槽位的 `y_scale`、`y_zp` 对应 `alpha`。 |
| `pd_op.reciprocal` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素倒数。 |
| `pd_op.relu` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素计算 `max(x, 0)`。 |
| `pd_op.remainder` | `x, y` → `out` | 无 | 逐元素求余。 |
| `pd_op.round` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素向最近偶数（RNE）舍入。 |
| `pd_op.rsqrt` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素计算平方根的倒数。 |
| `pd_op.scale` | `x` → `out` | `scale: Scalar = 1.0`\*, `bias: Scalar = 0.0`\*, `bias_after_scale: bool = true` | 计算 `x * scale + bias`。当 `bias_after_scale=false` 时计算 `(x + bias) * scale`。 |
| `pd_op.selu` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `scale: float = 1.0507009873554804934193349852946`, `alpha: float = 1.6732632423543772848170429916717`, `precision: str = "float"` | 由 `scale` 和 `alpha` 控制的 SELU 激活。 |
| `pd_op.shrink` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `bias: float = 0.0`, `lambd: float = 0.5`, `precision: str = "float"` | 逐元素软阈值收缩：`x < -lambd` 取 `x + bias`，`x > lambd` 取 `x - bias`，否则 `0`。 |
| `pd_op.sigmoid` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素计算 logistic sigmoid。 |
| `pd_op.sign` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素符号函数（正数 `1`、负数 `-1`、零及浮点 NaN 为 `0`）。 |
| `pd_op.sin` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素正弦。 |
| `pd_op.sinh` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素双曲正弦。 |
| `pd_op.softplus` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `beta: double = 1.0`, `threshold: double = 20.0`, `precision: str = "float"` | 带 `beta` 和 `threshold` 的平滑整流。 |
| `pd_op.softsign` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 计算 `x / (1 + abs(x))`。 |
| `pd_op.sqrt` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素平方根。 |
| `pd_op.subtract` | `x, y, x_scale, x_zp, y_scale, y_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 按广播规则相减。 |
| `pd_op.sum_n` | `x[]` → `out` | 无 | 对 `N >= 1` 个同型浮点张量按广播规则逐元素求和。 |
| `pd_op.swish` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 计算 `x * sigmoid(x)`。Default 的推理属性 `beta` 可将 sigmoid 的输入改为 `beta * x`，缺省为 `1`。 [Default 一元算子] |
| `pd_op.tan` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素正切。 |
| `pd_op.tanh` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `precision: str = "float"` | 逐元素双曲正切。 |
| `pd_op.thresholded_relu` | `x, x_scale, x_zp, out_scale, out_zp` → `out` | `alpha: float = 1.0`, `precision: str = "float"` | 阈值 ReLU：`x > alpha` 保留 `x`，否则输出 `0`。 |
| `pd_op.where` | `condition, x, y` → `out` | 无 | 三个输入按尾轴进行多向广播，按布尔 `condition` 在同型的 `x`、`y` 中逐元素选择，保持数据类型。 |

### 归约与归一化

| PIR 名称 | 张量参数 → 结果 | 构造属性与参数值 | 语义 |
| --- | --- | --- | --- |
| `pd_op.accuracy_check` | `x, y` → `out` | `fn_name: str`, `rtol: double = 1e-5`, `atol: double = 1e-8`, `equal_nan: bool = false` | 按容差比较 `x` 和 `y`，`fn_name` 标识被检查的函数。 |
| `pd_op.all` | `x` → `out` | `axis: int64_t[] = {}`, `keepdim: bool = false` | 沿 `axis` 做逻辑全真归约。 |
| `pd_op.argmax` | `x` → `out` | `axis: int64_t = 0`, `keepdims: bool = false`, `flatten: bool = false`, `dtype: DataType = DataType::INT64`, `select_last_index: bool = false` | 返回指定轴的最大值索引。相同极值由 `select_last_index` 选择首项或末项。 |
| `pd_op.argmin` | `x` → `out` | `axis: int64_t = 0`, `keepdims: bool = false`, `flatten: bool = false`, `dtype: DataType = DataType::INT64`, `select_last_index: bool = false` | 返回指定轴的最小值索引。相同极值由 `select_last_index` 选择首项或末项。 |
| `pd_op.max` | `x` → `out` | `axis: IntArray = {}`\*, `keepdim: bool = false` | 沿 `axis` 取最大值。 |
| `pd_op.mean` | `x` → `out` | `axis: IntArray = {}`\*, `keepdim: bool = false` | 沿 `axis` 求算术平均，可带 INT8 输入和输出编码。 |
| `pd_op.min` | `x` → `out` | `axis: IntArray = {}`\*, `keepdim: bool = false` | 沿 `axis` 取最小值。 |
| `pd_op.prod` | `x` → `out` | `axis: IntArray`\*, `keepdim: bool`, `reduce_all: bool` | 沿 `axis` 求积，`reduce_all` 表示全归约。 |
| `pd_op.reduce_as` | `x, target` → `out` | 无 | 归约广播产生的维度，将结果形状匹配到 `target`。 |
| `pd_op.reduce_l2` | `x` → `out` | `axis: IntArray = {}`\*, `keepdim: bool = false` | 对同型 FP16/FP32 沿指定轴求平方和并开方。空轴表示全归约。ONNX 空轴且启用 noop 时，导入器使用 `pd_op.abs`。 |
| `pd_op.sum` | `x` → `out` | `axis: IntArray = {}`\*, `dtype: DataType = DataType::UNDEFINED`, `keepdim: bool = false` | 沿 `axis` 求和，`dtype` 指定结果类型，可带 INT8 输入和输出编码。 |
| `pd_op.variance` | `x` → `out` | `axis: int64_t[] = {}`, `keepdim: bool = false` | 沿 `axis` 求方差。 |
| `pd_op.batch_norm` | `x, scale, bias, mean, variance` → `out` | `epsilon: float = 1e-5`, `momentum: float = 0.9`, `is_test: bool = true`, `use_global_stats: bool = false`, `channel_axis: int64_t = -1` | 沿 `channel_axis` 使用给定均值、方差、缩放和偏置完成推理批归一化。 |
| `pd_op.group_norm` | `x, scale, bias, x_scale, x_zp, out_scale, out_zp` → `y` | `epsilon: float = 1e-5`, `groups: int64_t = 1`, `channel_axis: int64_t = -1`, `group_affine: int64_t = 0`, `round_normalized: int64_t = 1`, `stash_type: int64_t = 1`, `precision: str = "float"` | 按组归一化空间和通道，`group_affine` 选择按组或按通道的仿射参数。 |
| `pd_op.instance_norm` | `x, scale, bias, x_scale, x_zp, out_scale, out_zp` → `y` | `epsilon: float = 1e-5`, `channel_axis: int64_t = -1`, `stash_type: int64_t = 1`, `precision: str = "float"` | 对每个实例的各通道分别归一化，再施加仿射参数。 |
| `pd_op.layer_norm` | `x, scale, bias?, x_scale?, x_zp?, out_scale?, out_zp?` → `out` | `epsilon: double = 1e-5`, `axis: int64_t = -1`, `precision: str = "float"`, `stash_type: int = 1` | 归一化从 `axis` 起的轴后缀，乘 `scale` 并可加 `bias`。推理接口返回主结果。 |
| `pd_op.rms_norm` | `x, scale, x_scale, x_zp, out_scale, out_zp` → `y` | `axis: int64_t = -1`, `epsilon: float = 1e-5`, `stash_type: int64_t = 1`, `precision: str = "float"` | 用轴后缀均方根做归一化，再乘 `scale`。 |
| `pd_op.simplified_layer_norm` | `x, scale, x_scale, x_zp, out_scale, out_zp` → `y, inverse` | `axis: int64_t = -1`, `epsilon: float = 1e-5`, `stash_type: int64_t = 1`, `output_mask: int64_t = 1`, `precision: str = "float"` | RMS 形式归一化并缩放，可输出逆均方根。辅助结果由 `output_mask` 控制。 |
| `pd_op.skip_simplified_layer_norm` | `x, skip, scale, bias, x_scale, x_zp, skip_scale, skip_zp, out_scale, out_zp` → `y, mean, inverse, residual` | `epsilon: float = 1e-12`, `axis: int64_t = -1`, `stash_type: int64_t = 1`, `output_mask: int64_t = 1`, `precision: str = "float"` | 合并残差 `x + skip` 和可选偏置，再做 RMS 形式归一化。辅助结果由 `output_mask` 控制。 |
| `pd_op.softmax` | `x` → `out` | `axis: int = -1` | 沿 `axis` 进行指数归一化。 |
| `pd_op.log_softmax` | `x` → `out` | `axis: int = -1` | 沿单轴计算稳定的对数 softmax。 |

### 张量创建、形状与索引

| PIR 名称 | 张量参数 → 结果 | 构造属性与参数值 | 语义 |
| --- | --- | --- | --- |
| `pd_op.arange` | 无 → `out` | `start: Scalar`\*, `end: Scalar`\*, `step: Scalar`\*, `dtype: DataType = DataType::INT64` | 用 `start`、`end`、`step` 生成一维半开区间序列。 |
| `pd_op.assign` | `x` → `out` | 无 | 赋值/恒等语义。ONNX `Identity` 导入为此操作。 |
| `pd_op.assign_value` | 无 → `out` | `shape: int64_t[]`, `dtype: DataType`, `values: Scalar[]`, `place: Place = {}` | 生成静态张量。单值广播到所有元素，完整列表按逻辑顺序写入。INT64/UINT64 以无损 64 位整数保留。常量 shape 的 ONNX `ConstantOfShape` 导入为此操作。 |
| `pd_op.assign_value_` | `output` → `out` | `shape: int[]`, `dtype: DataType`, `values: Scalar[]`, `place: Place = {}` | 带已有 `output` 操作数的赋值形式，YAML 声明写入 `output`。 |
| `pd_op.data` | 无 → `out` | `name: str`, `shape: IntArray`\*, `dtype: DataType`, `place: Place` | 用名称、形状、类型和位置描述一个数据输入。 |
| `pd_op.empty` | 无 → `out` | `shape: IntArray`\*, `dtype: DataType = DataType::FLOAT32`, `place: Place = CPUPlace()` | 分配指定形状、类型和位置的未初始化张量。 |
| `pd_op.feed` | 无 → `out` | `name: str`, `col: int = 0` | 通过 `name` 与 `col` 声明输入。 |
| `pd_op.full` | 无 → `out` | `shape: IntArray`\*, `value: Scalar(double)`\*, `dtype: DataType = DataType::FLOAT32`, `place: Place = CPUPlace()` | 创建每个元素都等于标量 `value` 的张量，构造器也用此操作承载标量常量。 |
| `pd_op.full_with_tensor` | `value` → `out` | `shape: IntArray`\*, `dtype: DataType = DataType::FLOAT32` | 以张量操作数 `value` 提供填充值。 |
| `pd_op.uniform` | 无 → `out` | `shape: IntArray`\*, `dtype: DataType`, `min: Scalar`\*, `max: Scalar`\*, `seed: int`, `place: Place = {}` | 按形状、上下界与种子生成均匀分布张量。 |
| `pd_op.shape64` | `input` → `out` | 无 | 返回由各轴长度组成的 INT64 一维张量。 |
| `pd_op.flatten` | `x` → `out` | `start_axis: int = 1`, `stop_axis: int = 1` | 把 `start_axis` 到 `stop_axis` 的闭区间合并成一个轴。 |
| `pd_op.flip` | `x` → `out` | `axis: int[]` | 反转所列轴上的元素顺序。 |
| `pd_op.reshape` | `x` → `out` | `shape: IntArray`\*, `result_axis_roles: int[] = {}` | 按目标形状重解释元素顺序，`-1` 表示推断维度。导入路径使用 `allowzero` 区分字面零与复制输入维度。 |
| `pd_op.reshape_` | `x` → `out` | `shape: IntArray`\* | 兼容的带下划线重塑定义，使用目标形状参数。 |
| `pd_op.share_data_` | `x` → `out` | 无 | 表达与输入共享数据的兼容定义。 |
| `pd_op.squeeze` | `x` → `out` | `axis: IntArray = {}`\* | 移除指定的单位轴，空轴列表表示移除全部单位轴。 |
| `pd_op.unsqueeze` | `x` → `out` | `axis: IntArray = {}`\* | 在指定位置添加长度为一的轴。 |
| `pd_op.transpose` | `x` → `out` | `perm: int[]` | 按 `perm` 置换轴。 |
| `pd_op.concat` | `x[]` → `out` | `axis: Scalar = 0`\* | 沿指定轴拼接张量列表。导入形式可展开成多个张量操作数并保留 `axis` 属性。 |
| `pd_op.split` | `x` → `Tensor[]`（sections.size()） | `sections: IntArray`\*, `axis: Scalar(int)`\* | 沿指定轴按区段切分。导入形式具有独立 SSA 结果，见下文。 |
| `pd_op.split_with_num` | `x` → `Tensor[]`（num） | `num: int`, `axis: Scalar(int)`\* | 按 `num` 产生指定数量的分段，CINN 兼容重写按轴长计算区段并转成 `pd_op.split`。 |
| `pd_op.slice` | `input` → `out` | `axes: int64_t[]`, `starts: IntArray`\*, `ends: IntArray`\*, `infer_flags: int64_t[]`, `decrease_axis: int64_t[]` | 对指定轴做区间截取。导入形式把静态 `starts`、`ends`、`axes`、`strides` 规范化为属性。 |
| `pd_op.tile` | `x` → `out` | `repeat_times: int64_t[]` | 每轴重复整个输入区间，`out[d] = x[d] * repeat_times[d]`。重复次数非负，长度等于输入秩。支持重复次数可静态确定的 ONNX Expand。 |
| `pd_op.pad` | `x` → `out` | `paddings: int[]`, `mode: str`\*, `pad_value: Scalar`\*, `pad_value_bits: int64_t`\* | 按逐轴 `[begin, end]` 成对裁剪和填充。`constant` 模式使用同型标量，省略时填零。浮点常量也可用 `pad_value_bits` 传递其 IEEE 位模式，两种填充值属性互斥。另支持 `edge` 和 `reflect`，反射宽度小于裁剪后的轴长。 |
| `pd_op.gather` | `x, index` → `out` | `axis: int64_t = 0`, `index_is_scalar: bool = false` | 沿 `axis` 选取 INT32 或 INT64 索引指定的元素。标量索引由 `index_is_scalar` 表达。 |
| `pd_op.gather_elements` | `x, index` → `out` | `axis: int64_t = 0` | 与输入同秩的逐元素索引采集：在 `axis` 维用 `index` 对应位置的值（支持负索引）替换坐标，输出形状与 `index` 相同。 |
| `pd_op.gather_nd` | `x, index` → `out` | 无 | 由 `index` 最后一维的坐标组索引输入切片。 |
| `pd_op.scatter_nd` | `x, index, updates` → `out` | 无 | 把 `updates` 写到 `index` 指定的输入位置。 |
| `pd_op.deform_conv2d` | `x, filter, offset, bias` → `out` | `kernel_size, strides, paddings, dilations, data_format` | Default 二维可变形卷积。X、offset、Y 采用 NHWC，常量 filter 采用 OIHW，bias 统一为 FP32 向量，省略时补零。padding 按上、左、下、右排列。 |
| `pd_op.deform_conv2d_mmt4d` | `x, packed_filter, offset, bias` → `out` | 上述几何及 `logical_weight_shape, mb, nb, kb, perm_inner` | 专化时保留原 OIHW 形状。预打包权重的末两轴由 perm_inner 决定。运行期按输出位置分块，将双线性采样值直接写入 MMT4D 左矩阵。 |
| `pd_op.grid_sample` | `x, grid` → `out` | `mode: str = "bilinear"`, `padding_mode: str = "zeros"`, `align_corners: bool = true`, `data_format: str = "NCHW"` | 二维双线性或最近邻采样。X 和 out 同为 NCHW 或 NHWC，out 的批次、通道和类型取自 X，高宽取自 `grid[N,Hout,Wout,2]`。网格尾轴为 (x,y)。ONNX 导入显式写入其缺省值 `align_corners=false`。 |
| `pd_op.depth_to_space` | `x` → `out` | `blocksize: int64_t`, `mode: str = "DCR"`, `data_format: str = "NCHW"`, `out_shape: int64_t[] = {}` | 按 `blocksize` 把通道数据重排到两个空间轴，排列由 `mode` 选择。 |
| `pd_op.resize1d` | `x` → `out` | `out_shape: int64_t[]`, `data_format: str = "NWC"`, `mode: str = "nearest"`, `coordinate_transformation_mode: str = "half_pixel"`, `nearest_mode: str = "round_prefer_floor"` | 在一维空间轴上重采样，目标尺寸来自 `out_shape`。 |
| `pd_op.resize2d` | `x` → `out` | `out_shape: int64_t[]`, `data_format: str = "NHWC"`, `mode: str = "nearest"`, `coordinate_transformation_mode: str = "half_pixel"`, `nearest_mode: str = "round_prefer_floor"` | 在二维空间轴上重采样，目标尺寸来自 `out_shape`。 |
| `pd_op.resize3d` | `x` → `out` | `out_shape: int64_t[]`, `data_format: str = "NDHWC"`, `mode: str = "nearest"`, `coordinate_transformation_mode: str = "half_pixel"`, `nearest_mode: str = "round_prefer_floor"` | 在三维空间轴上重采样，目标尺寸来自 `out_shape`。 |

### 卷积与矩阵乘

| PIR 名称 | 张量参数 → 结果 | 构造属性与参数值 | 语义 |
| --- | --- | --- | --- |
| `pd_op.conv1d` | `input, filter, bias, input_scale, input_zp, weight_scale, weight_zp, out_scale, out_zp` → `out` | `strides: int[] = {1}`, `paddings: int[] = {0}`, `padding_algorithm: str = "EXPLICIT"`, `dilations: int[] = {1}`, `groups: int = 1`, `data_format: str = "NCW"`, `precision: str = "float"`, `out_dtype: DataType = DataType::UNDEFINED` | 一维卷积，使用逻辑 OIW 权重。 |
| `pd_op.conv2d` | `input, filter, bias, input_scale, input_zp, weight_scale, weight_zp, out_scale, out_zp` → `out` | `strides: int[] = {1, 1}`, `paddings: int[] = {0, 0}`, `padding_algorithm: str = "EXPLICIT"`, `dilations: int[] = {1, 1}`, `groups: int = 1`, `data_format: str = "NCHW"`, `precision: str = "float"`, `out_dtype: DataType = DataType::UNDEFINED` | 二维卷积，使用逻辑 OIHW 权重。 |
| `pd_op.conv2d_expand` | `input, filter, bias, input_scale, input_zp, weight_scale, weight_zp, out_scale, out_zp` → `out` | `strides: int[] = {1, 1}`, `paddings: int[] = {0, 0}`, `padding_algorithm: str = "EXPLICIT"`, `dilations: int[] = {1, 1}`, `groups: int = 1`, `data_format: str = "NCHW"`, `precision: str = "float"`, `out_dtype: DataType = DataType::UNDEFINED` | 二维卷积的扩展算法候选，仍接收逻辑特征和 OIHW 权重。 |
| `pd_op.conv3d` | `input, filter, bias, input_scale, input_zp, weight_scale, weight_zp, out_scale, out_zp` → `out` | `strides: int[] = {1, 1, 1}`, `paddings: int[] = {0, 0, 0}`, `padding_algorithm: str = "EXPLICIT"`, `dilations: int[] = {1, 1, 1}`, `groups: int = 1`, `data_format: str = "NCDHW"`, `precision: str = "float"`, `out_dtype: DataType = DataType::UNDEFINED` | 三维卷积，使用逻辑 OIDHW 权重。 |
| `pd_op.conv1d_transpose` | `x, filter, bias?, input_scale?, input_zp?, weight_scale?, weight_zp?, out_scale?, out_zp?` → `out` | `strides: int64_t[] = {1}`, `paddings: int64_t[] = {0}`, `output_padding: int64_t[] = {}`, `output_size: int64_t[] = {}`, `padding_algorithm: str = "NOTSET"`, `groups: int64_t = 1`, `dilations: int64_t[] = {1}`, `data_format: str = "NCW"`, `weight_format: str = "IOW"`, `precision: str = "float"` | 一维转置卷积，形状由步长、填充、膨胀和显式输出控制。 |
| `pd_op.conv2d_transpose` | `x, filter, bias?, input_scale?, input_zp?, weight_scale?, weight_zp?, out_scale?, out_zp?` → `out` | `strides: int64_t[] = {1, 1}`, `paddings: int64_t[] = {0, 0}`, `output_padding: int64_t[] = {}`, `output_size: int64_t[] = {}`, `padding_algorithm: str = "NOTSET"`, `groups: int64_t = 1`, `dilations: int64_t[] = {1, 1}`, `data_format: str = "NCHW"`, `weight_format: str = "IOHW"`, `precision: str = "float"` | 二维转置卷积，形状由步长、填充、膨胀和显式输出控制。 |
| `pd_op.conv3d_transpose` | `x, filter, bias?, input_scale?, input_zp?, weight_scale?, weight_zp?, out_scale?, out_zp?` → `out` | `strides: int64_t[] = {1, 1, 1}`, `paddings: int64_t[] = {0, 0, 0}`, `output_padding: int64_t[] = {}`, `output_size: int64_t[] = {}`, `padding_algorithm: str = "NOTSET"`, `groups: int64_t = 1`, `dilations: int64_t[] = {1, 1, 1}`, `data_format: str = "NCDHW"`, `weight_format: str = "IODHW"`, `precision: str = "float"` | 三维转置卷积，形状由步长、填充、膨胀和显式输出控制。 |
| `pd_op.matmul` | `x, y, bias, x_scale, x_zp, y_scale, y_zp, out_scale, out_zp` → `out` | `transA: bool = false`, `transB: bool = false`, `precision: str = "float"`, `out_dtype: DataType = DataType::UNDEFINED` | 按 `transA`、`transB` 计算矩阵乘，批维广播，支持偏置和量化编码。 |

### 显式量化与兼容算子

| PIR 名称 | 张量参数 → 结果 | 构造属性与参数值 | 语义 |
| --- | --- | --- | --- |
| `pd_op.quantize_linear` | `x, scale, zero_point` → `out` | `quant_axis: int = -1`, `bit_length: int = 8`, `round_type: int = 0`, `is_test: bool = true`, `only_scale: bool = false`, `data_format: str = "NCHW"`, `dtype: DataType = DataType::INT8` | 用 scale/zero point 将实值编码为整数，结果元素类型取自 `zero_point`。 |
| `pd_op.dequantize_linear` | `x, scale, zero_point` → `out` | `quant_axis: int = -1`, `bit_length: int = 8`, `round_type: int = 0`, `data_format: str = "NCHW"`, `dtype: DataType = DataType::FLOAT32` | 将整数解码为 `(x - zero_point) * scale`。InferMeta 缺省 `dtype` 时跟随 `scale` 的类型。 |
| `pd_op.requantize_linear` | `x, in_scale, in_zero_point, out_scale, out_zero_point` → `out` | 无 | 保持实值语义，将输入整数编码转换为输出整数编码。 |
| `pd_op.dynamic_quantize_linear` | `x` → `out, scale, zero_point` | `dtype: DataType = DataType::UINT8` | 根据输入极值计算每张量编码，同时返回量化数据、F32 标量 scale 和整数标量 zero point。形状推断接收 F16/F32 输入，输出存储为 U8 或 I8。 |
| `pd_op.lstm_recurrence` | `xw, r, bias?, initial_h?, initial_c? → y, y_h, y_c` | 无 | 单向前向 LSTM 递推，只做逐步 R·h、门计算和状态更新。`xw` 是输入投影 X·W 的结果 `[S,B,4H]`，由独立的 `pd_op.matmul` 产生，FP32 或 FP16。`r` 支持两种紧凑布局、FP32 或 FP16：① 行主序 `[4H,H]`（运行时非常量输入或未打包目标）；② 按门打包的 5 维 `[4, CeilDiv(H, nb), CeilDiv(H, kb), inner0, inner1]`（常量 `r` 在 Stage-2 特化经 `pd_op.reshape([4H,H,1,1])` 与 `pd_op.conv2d_mmt4d_pack_weight(group=4)` 预处理并提升至 `pd_op.module_init`：FP32 为 `(nb=16, kb=8, perm_inner=true)` 即 `[4,nc,kc,8,16]`，派发 RVV 打包 `spe_mv_v2`；FP16 在 IME2/VLEN1024 上为 `(nb=32, kb=8, perm_inner=false)` 即 `[4,nc,kc,32,8]` 走 `vfwmadot`，否则为 `(nb=32, kb=8, perm_inner=true)` 即 `[4,nc,kc,8,32]` 走 RVV 打包 `spe_mv_v2`）。可选 FP32 bias 为 ONNX 原始 `[1,8H]`（Wb 与 Rb 两半在门 epilogue 相加）。初态为 `[1,B,H]`，dtype 与 `xw` 一致。固定输出 `[S,1,B,H]` 和两份 `[1,B,H]`，dtype 与 `xw` 一致，门序为 ONNX 的 IOFC。算子内部门计算与细胞态更新保持 FP32；FP16 `r` 仅在 `R·h` 投影前将当前 `h` 转为 FP16、投影后将 `R·h` 转回 FP32。本算子不携带属性，也不读取 X 和 W，内部拷贝、清零与门运算均通过已注册的 SPE kernel 执行。并行：batch 不少于 worker 数时按 batch 行切分，各 worker 原地更新自己的行，无需步间同步；否则（典型为 batch=1）按隐藏列切分（打包 `r` 按每门 `nc` 个 `nb` 块均匀切分，避免跨块与跨门填充行干扰，并逐门调用 `spe_mv_v2`；未打包 `r` 按隐藏列直接切分），隐藏状态双缓冲，每个时间步一次栅栏。门投影相加、两半 bias 合并及输出门相乘复用已注册的 FP32 二元 kernel；bias 合并复用已消费的 recurrent_gates 临时区，保持原加法顺序和 cell 更新表达式。每个 worker 优先用本核 TCM 存放门临时量（及 FP16 `r` 所需的 `h`/`R·h` 小缓冲）；剩余容量能容纳该 worker 负责的全部 R 行（未打包）或每门负责的打包块切片（打包），且同一无同步区间内有多次投影时，才复制复用。同步可能迁移执行核，因此每步同步完成后重新获取 TCM；权重缓存只能在同一步的 batch 行之间复用，或在无需同步时跨时间步复用。无可用 TCM 时使用原 DDR 工作区和权重。两种切分的逐元素运算相同，结果与 worker 数无关。 |

### 注意力、位置编码与模型复合算子

| PIR 名称 | 张量参数 → 结果 | 构造属性与参数值 | 语义 |
| --- | --- | --- | --- |
| `pd_op.attention` | `query, key, value, attention_mask?` → `out` | `q_num_heads: int64_t`, `q_scale: float = 1.0`, `k_scale: float = 1.0`, `v_scale: float = 1.0`, `qk_scale: float = 1.0`, `kv_num_heads: int64_t` | 浮点自注意力，计算缩放的 QK 分数和 softmax 后加权 V。可携带一个分数加性 mask。 |
| `pd_op.swin_attention` | `query, key, value, attention_mask, shift_mask` → `out` | `q_num_heads: int64_t`, `q_scale: float = 1.0`, `k_scale: float = 1.0`, `v_scale: float = 1.0`, `qk_scale: float = 1.0`, `kv_num_heads: int64_t` | 窗口注意力，按顺序向分数加 `attention_mask` 与 `shift_mask` 后继续 softmax。 |
| `pd_op.rotary_embedding` | `x, cos, sin` → `out` | `num_heads: int64_t = 0`, `interleaved: int64_t = 0`, `rotary_embedding_dim: int64_t = 0` | 用 `cos`、`sin` 对输入前缀进行旋转位置编码，`interleaved` 控制配对方式。 |
| `pd_op.window_partition` | `x` → `out` | `window_size: int` | 将空间特征划分为大小为 `window_size` 的窗口。 |
| `pd_op.window_reverse` | `x` → `out` | `window_size: int` | 把窗口张量恢复为连续空间特征。 |
| `pd_op.yolo_decode` | `raw, projection, left_offset, right_offset, divisor, scale` → `out` | `classnum: int64_t`, `gridnum: int64_t = 4`, `data_format: str = "NCW"`, `out_format: str = "NCW"` | 融合分布式边框回归解码和分类结果。原始特征支持 NCW/NWC，结果为 NCW 的 `[N, gridnum + classnum, F]`。 |
| `pd_op.patch_embed` | `x, weight, bias?, x_scale?, x_zp?, weight_scale?, weight_zp?, out_scale?, out_zp?` → `out` | `patch_size: int64_t[]`, `strides: int64_t[] = {}`, `merge_factors: int64_t[] = {}`, `temporal_repeat: int64_t = 1`, `data_format: str = "NHWC"`, `weight_format: str = "OIHW"`, `output_format: str = "NLC"`, `precision: str = "float"`, `norm_scale: float[] = {}`, `norm_bias: float[] = {}`, `out_dtype: DataType = DataType::UNDEFINED` | 语义级无重叠二维 Patch Embedding（视觉/声谱编码器入口）。支持 `NHWC`/`NCHW` 输入（浮点支持 `FP32`/`FP16`/`UINT8`，其中 `UINT8` 可选携带标量或按通道 `norm_scale`/`norm_bias` 仿射归一化系数，`FP32` 可在融合投影中转为 `FP16`；INT8 支持 `INT8`/`FP32`/`FP16` 输入与 `INT8` Requant 或 `FP16`/`FP32` Real-Output Dequant 输出）、`OIHW`/`OITHW` 权重（浮点 `temporal_repeat > 1` 表示沿时间维重复采样）、递归 Z-order/2D 合并重排 `merge_factors` 以及 `"NLC"`/`"LC"`/`"NHWC"` 输出。前端融合覆盖浮点与 INT8 Conv2d patchify（如 ViT、Swin）及合并重排 MatMul（如 MiniCPM、Qwen）。 [PatchEmbed 校验] |
| `pd_op.patch_embed_mmt4d` | `x, packed_weight, bias, pad, residual?, quant_scale?, quant_correction?, quant_out_zp?, x_scale?, x_zp?` → `out` | `logical_weight_shape: int64_t[]`, `merge_factors: int64_t[] = {}`, `data_format: str = "NHWC"`, `output_format: str = "NLC"`, `mb, nb, kb: int64_t`, `perm_inner: bool = false`, `epilogue: int64_t = 0`, `precision: str = "float"`, `has_residual: bool = false`, `norm_scale: float[] = {}`, `norm_bias: float[] = {}`, `out_dtype: DataType = DataType::UNDEFINED` | `pd_op.patch_embed` 的目标专化形式。`logical_weight_shape = [Cout, C, Ph, Pw]` 作为通道与 patch 尺寸唯一真相源；`temporal_repeat > 1` 浮点权重在专化期沿时间轴折叠；`NHWC` 复用 `pd_op.conv2d_mmt4d_pack_weight`（HWC K 序），`NCHW` 复用 `reshape + pd_op.matmul_mmt4d_pack_weight(transB=true)`（CHW K 序）。PIR 保持 10 个固定位置槽位（`residual`=4、`quant_scale`=5、`quant_correction`=6、`quant_out_zp`=7、`x_scale`=8、`x_zp`=9）；`UINT8` 归一化系数通过 `norm_scale`/`norm_bias` 属性透传并在运行期直接以 RVV 向量 FMA 计算（FP16 路径允许 `<= 1 ULP`，FP16 缩放溢出/下溢时自动回退 FP32 FMA 再转 FP16）；INT8 复用 `PrepareQuantization` 同时支持普通 Requant/Dequant 与 K3 HP `32×32×16`（折叠 bias/scale 为 FP16），以及融合 `FP32/FP16 → INT8` 输入量化。运行期共享内核支持硬件 TCM 暂存、M×N 宏分块与 RVV 融合量化/归一化采集，复用 `spe_mmt4d_v2`/`spe_mmt4d_quantize_v2` 及残差变体。 [PatchEmbed 校验] [Default PatchEmbed 派发] |

### 导入和构造的实际表示

[推断规则表] 按完整的 `pd_op.*` 名称记录静态推断函数、符号推断函数和构图策略。
静态推断缺失时返回空类型列表，符号推断缺失时返回 `false`。两者都保留算子本身的参数校验和异常。
调用方显式提供结果类型时，通用构造器直接保留这些类型。其余情况按下表选择构图路径。

| Build 策略 | 构图时的结果类型 | 示例 |
| --- | --- | --- |
| `kMetaFirst` | 先调用静态推断，采用全部返回类型。列表为空时回到通用构造。 | `add`、`dynamic_quantize_linear` |
| `kViewMeta` | 按需从常量操作数恢复 `shape` 或 `axis`，用局部属性调用静态推断。若有结果，取首个类型。 | `reshape`、`squeeze` |
| `kGeneric` | 由通用构造器处理结果类型及封装。算子仍可在后续形状推断中调用静态和符号规则。 | `mod`、`split` |

- 张量列表构造形式以 `builtin.combine` 的单个 `VectorType` 值传给 `pd_op.concat`。导入形式可把列表元素直接排成操作数。通用 `pd_op.split` 构造路径返回一个含分段成员的 `VectorType` 值，可用 `builtin.slice` 或 `builtin.split` 读取。导入形式每段一个结果，分段属性为 `split`、`num` 或 `num_outputs`，后者表示向上取整的段长和可能更短的尾段。兼容定义 `pd_op.split_with_num` 的通用构造沿用单结果回退，调用方可指定向量结果类型。 [通用构造] [SpineGraph 导入器] [CINN 兼容改写]
- 直接构造时，星号参数按声明顺序成为操作数。例如 `pd_op.scale(x, scale, bias)` 显式传值时两个标量都可物化，省略时构造器补标量 `scale=1` 和属性 `bias=0`。用于承载标量的 `pd_op.full` 本身由生成器直接写入 `shape`、`value`、`dtype`、`place` 属性。导入形式可把 `reshape` 的 `shape`、`squeeze` 或 `unsqueeze` 的 `axis` 以及常量归约 `axis` 留在属性里。`reshape` 的 `result_axis_roles` 若显式存在，其长度等于结果秩，每项取 `AxisRole` 枚举之一。空数组描述零秩结果，省略属性表示由分析推导。 [通用构造] [SpineGraph 导入器] [Reshape 轴角色]
- `pd_op.assign_value` 的 `values` 长度必须为 1 或等于结果元素数。`shape=[]` 产生一个标量，含零长维的形状允许空列表。静态和符号推断可读取一维 INT32/INT64 结果作为参数。编译器把可解析的 view 参数折入属性，把用作数据的结果放进 `pd_op.module_init` 统一物化。TileCompiler 对物化张量沿用各维长度为正的约束。 [字面量读取] [初始化准备]
- 通用定义中的计算模式 `precision` 为 `"float"` 或 `"int8"`，张量元素类型由各个 SSA 值的类型给出。Conv、MatMul 和归一化等固定槽位形式会补空操作数。例如普通的无偏置浮点 Conv/MatMul 会保留空偏置槽和空编码槽。逐元素浮点形式保留实际操作数，编码一元形式统一为 `(x, x_scale, x_zp, out_scale, out_zp)`，编码二元形式统一为 `(x, y, x_scale, x_zp, y_scale, y_zp, out_scale, out_zp)`。其中 `clip` 的 `min`、`max`，以及编码 `mean`、`sum` 的 `axis` 保留为属性。Conv/MatMul 的 `out_dtype` 可显式选择 INT8 计算的 F16/F32 实值结果，此时两个输出编码槽留空。 [通用构造] [量化操作数] [QDQ 表示]
- 静态 Q/DQ 的入口统一为三个显式操作数。导入器可为省略 zero point 的 DQ 生成零常量，在 `quantize_type` 中记录 `"pertensor"` 或 `"perchannel"`，后者带已规范化的 `axis`。按块量化有 `"perblock"` 和 `block_size` 的属性表示，当前导入只接收逐张量或逐通道。融合后的量化普通算子可用 `quantize_type_0`、`quantize_type_1`、`quantize_type_out` 及对应的 `quant_axis_*` 描述编码，物理数据仍由操作数携带。 [SpineGraph 导入器] [量化操作数] [QDQ 表示]
- `pd_op.simplified_layer_norm` 的 `output_mask` 位 0、1 对应 `y`、`inverse`，`pd_op.skip_simplified_layer_norm` 的位 0 至 3 对应 `y`、`mean`、`inverse`、`residual`。静态推断要求位 0，按最高有效位保持前缀结果槽位。辅助统计量为 F32，归一化域的各维长度为一，残差与输入同形同类型。量化形式的 mask 为 `1`。这两个操作的通用 `Build` 省略显式结果类型时采用单结果回退。导入器为扩展归一化调用对应的多结果推断。 [通用构造] [归一化校验] [SpineGraph 导入器]
- `pd_op.attention` 的必需属性为 `q_num_heads`，省略 `kv_num_heads` 时按相同头数校验，显式指定时也必须相等。Q/K/V 支持同类型 F16/F32，三维布局为 `[B,S,H*D]`，四维布局为 `[B,H,S,D]`。加性 mask 使用四维 Q/K/V，mask 张量可广播到分数形状 `[B,H,S,S]`。可选 mask 通过省去第四操作数表示。 [注意力校验]
- `pd_op.swin_attention` 使用四维 Q/K/V，两个加性 mask 均为必需输入，分别广播到分数形状 `[B,H,S,S]`。Default 通过共享 Attention 派发按操作数顺序执行两次加法，各步保留 Score 的元素类型。 [注意力校验] [Default Attention 派发]

## 手写通用与控制流算子

本地兼容定义保留了 PIR 名称和现有调用方使用的接口。其构造和属性来自手写 C++。 [手写通用定义] [控制流定义] [控制流属性] [CINN 兼容改写]

| PIR 名称 | 操作数 → 结果 | 属性 | 语义 |
| --- | --- | --- | --- |
| `pd_op.expand` | `x, shape → out` | 无 | 按目标形状广播张量。CINN 兼容改写读取常量 `shape`。 |
| `pd_op.assign_out_` | `x, output → out` | 无 | 向已有目标赋值。循环体重写使用 `output` 找到目标块参数，条件满足时把 `out` 的使用改接到 `x`。 |
| `pd_op.shape_broadcast` | `x, y → out` | 无 | 对两个形状值计算广播后的形状，用于显式广播改写。 |
| `pd_op.while` | 首项为 `cond`，循环携带量和结果由创建者提供 | 无 | 第一个 region 的首块是循环体，`block_args()` 返回其块参数。本地类提供读接口。 |
| `pd_op.assert` | `cond, data →` 无结果 | `summarize: i64` | 条件断言，`data` 供诊断输出。类保留诊断属性键 `error_info`，`Build` 写入 `summarize`。 |

## Spine 调度、布局与算法算子

本节的操作数表示 C++ `Build` 写入 PIR 的顺序。`?` 表示可空槽位，固定槽位即使为空也保留序号。`i64`、`i32` 和 `f64` 表示属性类型，`i64[]` 表示由 `Int64Attribute` 元素组成的数组。下面标出的 `=` 来自 C++ 构造默认值。`output_shape`、`output_dtype` 之类的构造参数记录在结果类型中。 [Spine 定义] [Spine 构造与推断]

### 调度边界和布局操作

| PIR 名称 | 操作数 → 结果 | 属性 | 语义 |
| --- | --- | --- | --- |
| `pd_op.parallel_dispatch` | 无 → 零个或多个结果 | `num_threads: i32`、`parallel_tile_sizes: i64[]`（只传线程数时为 `[]`） | 一个 SPMD region，循环迭代块参数 `iter` 标识每个 worker 的 tile。各结果按 `cf.yield` 的操作数顺序导出，构造时给定结果类型。 |
| `pd_op.extract_tensor` | `source, iter → out` | `sizes: i64[]`、`origin: i64[]` | 标记 group 对完整源张量的一次读取需求。`sizes`、`origin` 是首个 tile 的读区域描述，包含 halo，长度等于输入秩。结果与 `source` 同类型并共享存储。 |
| `pd_op.insert_tensor` | `dest, iter, value →` 无结果 | `sizes: i64[]`、`origin: i64[]` | 标记 group 向完整目标张量写回的一次有副作用操作。写入范围由每个 worker 的拥有区域和已定义区域决定。 |
| `pd_op.module_init` | 无 → 零个或多个结果 | 无 | 在初始化 region 运行移出的常量准备操作，例如权重打包，通过 `cf.yield` 把结果交给执行阶段。 |
| `pd_op.copy` | `input → out` | 无 | 将完整张量的数据复制到结果，形状和元素类型保持一致。 |
| `pd_op.permute_single_axis` | `input → out` | `from: i64`、`to: i64` | 将 `from` 轴移到 `to`，其他轴维持相对顺序。两轴索引均须位于 `[0, rank)`。 |
| `pd_op.permute_expand_single_axis` | `input, fill → out` | `from: i64`、`to: i64`、`paddings: i64[]`、`channel_align: i64`、`precision: str` | 单轴移动后，把四维结果按 NHWC 解释，按 `[top,left,bottom,right]` 扩展 H/W，并把 C 向上对齐到 `channel_align` 的倍数。新增位置使用 `fill`。 |

### 量化准备

| PIR 名称 | 操作数 → 结果 | 属性 | 语义 |
| --- | --- | --- | --- |
| `pd_op.col_scale` | `in_scale, weight_scale, out_scale → scale` | `channels: i64` | 生成 `f32[channels]` 的 `in_scale * weight_scale / out_scale`。`weight_scale` 可为标量或逐通道向量。用 `in_scale=1` 和实值 bias 复用同一计算时，结果为归一化 bias。 |
| `pd_op.col_sum` | `packed_weight, feature_zp → correction` | `weight_format: str` | 对已打包的 i8 权重求每个输出通道的 `-feature_zp * sum(weight)` 修正，保留通道块内轴，外层 group/tap 等独立块域展平。结果为 `i32[blocks, nb]`。 |
| `pd_op.colsum_colscale_hp` | `weight, bias, in_scale, weight_scale, out_scale, in_zp, out_zp → hp_bias, hp_scale` | `channels: i64`、`weight_format: str` | 从已打包 i8 权重及实值 bias/scale 生成两条 `f16[channels]`。scale 为 `in_scale * weight_scale / out_scale`，bias 折入 `-in_zp * sum(weight) * scale + bias / out_scale + out_zp`。输出仅包含逻辑通道。 |

`col_sum` 的 `weight_format` 接收 `"nc_kh_kw_nb"`、`"nc_kh_kw_m_nb"`、`"nc_kc_nb_kb"`、`"nc_kc_kb_nb"`、`"nc_kc_kw_nb_kb"`、`"nc_kc_kh_kw_nb_kb"`（其中 `"nc_kh_kw_m_nb"` 对分组 depthwise 权重 `[nc,kh,kw,m,nb]` 归约 `kh,kw` 并输出 `i32[nc, m*nb]`）。`colsum_colscale_hp` 接收 `"nc_kc_nb_kb"` 和 `"nc_kc_kh_kw_nb_kb"`，支持前置 group 轴，输入和输出 zero point 均为 i8 标量，bias 为逻辑 F32 通道向量。 [Spine 构造与推断] [HP 准备内核] [QDQ 表示]

### 卷积与矩阵乘算法

普通 im2col、direct、depthwise 和常量 RHS MatMul 的固定操作数依次为 `input, packed_weight, bias?, min?, max?, pad, scale?, col_sum?, out_zp?`，MatMul 的前两项在构造器中称 `lhs`、`packed_rhs`。`pad` 是补值张量，`paddings` 是几何参数。后三项的构造默认值为空，`precision` 默认 `"float"`。普通 INT8 requant 传入 F32 scale、I32 列和修正与 I8 输出 zero point。INT8 dequant 留空 `out_zp`，HP requant 使用 F16 bias/scale，列和修正与输出 zero point 已折入 bias。 [Spine 定义] [Spine 构造与推断] [QDQ 表示]

以下属性表的「卷积几何」指 `data_format: str`、`strides: i64[]`、`paddings: i64[]`、`dilations: i64[]`、`kernel_size: i64[]`、`output_channels: i64`。最后一项从逻辑输出的通道维取得。`mb`、`nb`、`kb` 是 M/N/K 内块大小，均存为 i64。`epilogue` 为 i64 位掩码，具体组合由 `SpineEpilogue` 和内核 ABI 约束。`perm_inner: bool` 选择权重内块顺序。 [Spine 定义] [Spine 构造与推断] [内核 ABI]

| PIR 名称 | 操作数 → 结果 | 属性 | 语义 |
| --- | --- | --- | --- |
| `pd_op.conv1d_im2col_mmt4d` | 上述固定九项 → `out` | 卷积几何、`mb, nb, kb, epilogue, group, perm_inner, precision` | 将一维卷积窗口展开后做分块矩阵乘。 |
| `pd_op.conv2d_im2col_mmt4d` | 上述固定九项 → `out` | 卷积几何、`mb, nb, kb, epilogue, group, perm_inner, precision` | 将二维卷积窗口展开后做分块矩阵乘。 |
| `pd_op.conv3d_im2col_mmt4d` | 上述固定九项 → `out` | 卷积几何、`mb, nb, kb, epilogue, group, perm_inner, precision` | 将三维卷积窗口展开后做分块矩阵乘。 |
| `pd_op.conv2d_im2col_mmt4d_with_binary` | 上述固定九项，再接 `residual, residual_scale?, residual_zp?, output_scale?, output_zp? → out` | 继承二维 im2col 属性，要求 `binary_type="add"` | 融合逐点（`1x1, s1, d1, p0, g1, NHWC`）Conv2D 与同形状残差相加（支持 INT8/FP16/FP32，不含广播）。无副作用，`residual` 只读，输出独立分配的同类型同形状四维张量。按 Clip-before-Add 语义执行，通过 `spe_mmt4d_add_v2` / `spe_mmt4d_add_quantize_v2`（不含 `InplaceADD`）降低。INT8 模式下槽位 10..13 必需，浮点模式下留空。 |
| `pd_op.conv2d_expand_im2col_mmt4d` | 上述固定九项 → `out` | 卷积几何、`mb, nb, kb, epilogue, precision` | 接收已完成轴移动、补值和通道对齐的 NHWC 输入。要求 `paddings=[0,0,0,0]`，`kernel_size` 是扩展后窗口，结果沿用输入元素类型。 |
| `pd_op.conv1d_direct` | 上述固定九项 → `out` | 卷积几何、`mb, nb, kb, epilogue, group, precision` | 一维直接卷积，预打包权重保留 `kw` 轴。 |
| `pd_op.conv2d_direct` | 上述固定九项 → `out` | 卷积几何、`mb, nb, kb, epilogue, group, precision` | 二维直接卷积，预打包权重保留 `kh, kw` 轴。 |
| `pd_op.conv2d_dw` | 上述固定九项 → `out` | 卷积几何、`mb, nb, epilogue, precision` | 输入通道各自独立的二维 depthwise 卷积，消费 `[nc,kh,kw,nb]` 权重，结果沿用输入元素类型。 |
| `pd_op.conv2d_gdw` | 上述固定九项 → `out` | 卷积几何、`mb, nb, multiplier, epilogue, precision` | 通道倍增 `multiplier ∈ {2, 4}` 的二维分组 depthwise 卷积（`group == cin`，`cout == cin * multiplier`），消费 `[nc,kh,kw,m,nb]` 权重，结果沿用输入元素类型；一维 NWC 同类卷积通过 `unsqueeze -> conv2d_gdw -> squeeze` 复用。 |
| `pd_op.conv1d_transpose_mmt4d` | `input, packed_weight, bias?, min?, max?, scale?, correction?, input_zp?, output_zp? → out` | 卷积几何、`mb, nb, kb, perm_inner, group, matrix_kernel, pack_pad_row` | 在 NWC 上做一维分块转置卷积，计算后累加重叠窗口。 |
| `pd_op.conv1d_transpose_subpixel_mmt4d` | `input, packed_weight, bias?, min?, max? → out` | 卷积几何、`mb, nb, kb, perm_inner, group, matrix_kernel, pack_pad_row` | Default 专用一维浮点多相位转置卷积：在 NWC 输入网格上以 `ceil(kw/sw)` 窗口做 `im2col + mmt4d`（融合 bias 与 clip epilogue），直接按 `sw` 子相位写回输出，消除 `col2im` 叠加。 |
| `pd_op.conv2d_transpose_mmt4d` | `input, packed_weight, bias?, min?, max?, scale?, correction?, input_zp?, output_zp? → out` | 卷积几何、`mb, nb, kb, perm_inner, group, matrix_kernel, pack_pad_row` | 在 NHWC 上做二维分块转置卷积，计算后累加重叠窗口。 |
| `pd_op.conv2d_transpose_subpixel_mmt4d` | `input, packed_weight, bias?, min?, max? → out` | 卷积几何、`mb, nb, kb, perm_inner, group, matrix_kernel, pack_pad_row` | Default 专用二维浮点多相位转置卷积：在输入网格上以 `ceil(kh/sh)×ceil(kw/sw)` 窗口做 `im2col + mmt4d`（融合 bias 与 clip epilogue），直接按 `sh×sw` 子相位写回输出，消除 `col2im` 叠加。 |
| `pd_op.conv3d_transpose_mmt4d` | `input, packed_weight, bias?, min?, max?, scale?, correction?, input_zp?, output_zp? → out` | 卷积几何、`mb, nb, kb, perm_inner, group, matrix_kernel, pack_pad_row` | 在 NDHWC 上做三维分块转置卷积，计算后累加重叠窗口。 |
| `pd_op.matmul_mmt4d_constant` | 上述固定九项 → `out` | `mb, nb, kb, epilogue, transB, perm_inner, precision` | 分块矩阵乘，右矩阵为预打包常量。逻辑结果 N 由结果类型给出，支持有尾块的 N。Default 的动态 INT8 路径可写 F16 或 F32 结果，并在运行时计算 `scale` 与 `col_sum`。 |
| `pd_op.matmul_mmt4d_constant_with_binary` | 上述固定九项，再接 `residual, residual_scale?, residual_zp?, output_scale?, output_zp? → out` | `mb, nb, kb, epilogue, transB, perm_inner, precision, transA?, binary_type="add"` | 融合常量 RHS 分块矩阵乘与同形状残差相加（支持 INT8/FP16/FP32，不含广播，不覆盖运行时 RHS `matmul_mmt4d`）。无副作用，`residual` 只读，按 Clip-before-Add 语义通过 `spe_mmt4d_add_v2` / `spe_mmt4d_add_quantize_v2` 执行。 |
| `pd_op.matmul_mmt4d` | `lhs, rhs, bias?, feature_scale?, feature_zp?, weight_scale?, weight_zp?, out_scale?, out_zp? → out` | `mb, nb, kb, transA, transB, perm_inner, epilogue, precision="float"` | 右矩阵由运行期提供，批维可广播，尾两轴应用转置标志并收缩 K。结果沿用 lhs 元素类型。六个编码操作数默认为空，INT8 模式须全部给出。 |

普通 im2col 和常量 RHS MatMul 可在 INT8 dequant 后得到 F16/F32，direct 卷积的 dequant 结果为 F32。上述类通过构造参数 `output_dtype` 传递该类型，省略时结果跟随首操作数。转置卷积以输入元素类型和 `matrix_kernel: str`、`pack_pad_row: bool` 一起确定内核布局。后四个转置卷积量化槽位默认为空，INT8 模式四项必需，`min`、`max` 留空。在重叠累加完成后再应用归一化 bias、scale 和输出编码。 [Spine 构造与推断] [转置卷积量化]

### 预打包权重

所有结果均沿用权重的元素类型。符号 `G` 为组数，`OCg`、`ICg` 为组内通道数。正向卷积的逻辑权重首维为总输出通道数、次维为 `ICg`，转置卷积的逻辑权重首维为总输入通道数、次维为 `OCg`。除 depthwise、grouped depthwise 和普通 MatMul 的打包外，结果首轴为 `G`，包括单组情形。 [Spine 定义] [Spine 构造与推断]

| PIR 名称 | 操作数 → 结果 | 属性 | 语义 |
| --- | --- | --- | --- |
| `pd_op.conv1d_mmt4d_pack_weight` | `weight → packed_weight` | `nb, kb, perm_inner, group=1` | OIW → `[G,nc,kc,nb,kb]`，`nc=ceil(OCg/nb)`，`kc=ceil(ICg*KW/kb)`。 |
| `pd_op.conv2d_mmt4d_pack_weight` | `weight → packed_weight` | `nb, kb, perm_inner, ic_expand=0, kw_expand=0, group=1` | OIHW → `[G,nc,kc,nb,kb]`，K 按组内通道与二维窗口折叠。单组时可同时用 `ic_expand` 和 `kw_expand` 扩大 K 的两个因子并补零。 |
| `pd_op.conv3d_mmt4d_pack_weight` | `weight → packed_weight` | `nb, kb, perm_inner, group=1` | OIDHW → `[G,nc,kc,nb,kb]`，`kc=ceil(ICg*KD*KH*KW/kb)`。 |
| `pd_op.conv1d_direct_pack_weight` | `weight → packed_weight` | `nb, kb, group=1` | OIW → `[G,nc,kc,kw,nb,kb]`，K 分块只沿组内输入通道。 |
| `pd_op.conv2d_direct_pack_weight` | `weight → packed_weight` | `nb, kb, group=1` | OIHW → `[G,nc,kc,kh,kw,nb,kb]`，K 分块只沿组内输入通道。 |
| `pd_op.conv2d_dw_pack_weight` | `weight → packed_weight` | `nb` | `[IC,1,KH,KW]` 或 `[IC,KH,KW]` → `[ceil(IC/nb),KH,KW,nb]`，通道尾块补零。 |
| `pd_op.conv2d_gdw_pack_weight` | `weight → packed_weight` | `nb, multiplier` | `[IC*M,1,KH,KW]` 或 `[IC*M,1,KW]`（一维 `KH=1`）→ `[ceil(IC/nb),KH,KW,M,nb]`，`M ∈ {2, 4}`，输入通道尾块补零。 |
| `pd_op.conv1d_transpose_mmt4d_pack_weight` | `weight → packed_weight` | `nb, kb, perm_inner, group` | IOW → `[G,KW,ceil(OCg/nb),ceil(ICg/kb),nb,kb]`，每个窗口位置独立分块。 |
| `pd_op.conv1d_transpose_subpixel_pack_weight` | `weight → packed_weight` | `nb, kb, perm_inner, group, strides` | IOW → `[G,ceil(sw*OCg/nb),ceil(ceil(kw/sw)*ICg/kb),nb,kb]`，按 `sw` 输出子相位和等效子卷积核重排分块。 |
| `pd_op.conv2d_transpose_mmt4d_pack_weight` | `weight → packed_weight` | `nb, kb, perm_inner, group` | IOHW → `[G,KH*KW,ceil(OCg/nb),ceil(ICg/kb),nb,kb]`。 |
| `pd_op.conv2d_transpose_subpixel_pack_weight` | `weight → packed_weight` | `nb, kb, perm_inner, group, strides` | IOHW → `[G,ceil(sh*sw*OCg/nb),ceil(ceil(kh/sh)*ceil(kw/sw)*ICg/kb),nb,kb]`，按 `sh×sw` 输出子相位和等效子卷积核重排分块。 |
| `pd_op.conv3d_transpose_mmt4d_pack_weight` | `weight → packed_weight` | `nb, kb, perm_inner, group` | IODHW → `[G,KD*KH*KW,ceil(OCg/nb),ceil(ICg/kb),nb,kb]`。 |
| `pd_op.matmul_mmt4d_pack_weight` | `rhs → packed_rhs` | `nb, kb, transB, perm_inner` | 根据 `transB` 从 `[K,N]` 或 `[N,K]` 读取右矩阵，产生 `[ceil(N/nb),ceil(K/kb),nb,kb]`。 |

表中带 `perm_inner` 的打包操作在该属性为 `true` 时交换末尾两轴，得到 `[...,kb,nb]`。前向卷积用每组逻辑输出通道数计算 `nc`。直接卷积保持 `[nb,kb]` 内块且 `kc=ceil(ICg/kb)`。 [Spine 构造与推断]

### 池化与 SE

Pool 导入形式保存窗口语义以及量化操作数，目标专门化后用同一个注册名携带 tile 参数。局部 Pool 在首张量后预留 `pad` 槽，目标专门化时可填入补值张量。下表给出目标 `Build` 的完整操作数。浮点形式的末四项为空，INT8 形式要求 F32 scale 和 I8 zero point。局部窗口属性包括 `mb: i64`、`nb: i64`、`kernel_size: i64[]`、`strides: i64[]`、`paddings: i64[]`、`dilations: i64[]`、`ceil_mode: i64`、`data_format: str`、`precision="float"`、`padding_algorithm="EXPLICIT"`。导入的局部 Pool 使用 ONNX 属性值。`kernel_shape` 提供窗口，步长和膨胀缺省为 1，填充缺省为 0，`ceil_mode` 和平均池化的 `count_include_pad` 缺省均为 0，缺省 `auto_pad` 规范化为 `"NOTSET"`。 [Spine 定义] [Spine 构造与推断] [SpineGraph 导入器] [目标专门化]

| PIR 名称 | 操作数 → 结果 | 属性 | 语义 |
| --- | --- | --- | --- |
| `pd_op.pool1d_avg` | `input, pad, input_scale?, input_zp?, out_scale?, out_zp? → out` | 局部窗口属性、`count_include_pad: i64` | 一维局部平均池化，`count_include_pad` 决定分母是否包含填充位置。 |
| `pd_op.pool1d_max` | `input, pad, input_scale?, input_zp?, out_scale?, out_zp? → out` | 局部窗口属性 | 一维局部最大池化。 |
| `pd_op.pool2d_avg` | `input, pad, input_scale?, input_zp?, out_scale?, out_zp? → out` | 局部窗口属性、`count_include_pad: i64` | 二维局部平均池化。 |
| `pd_op.pool2d_max` | `input, pad, input_scale?, input_zp?, out_scale?, out_zp? → out` | 局部窗口属性 | 二维局部最大池化。 |
| `pd_op.pool3d_avg` | `input, pad, input_scale?, input_zp?, out_scale?, out_zp? → out` | 局部窗口属性、`count_include_pad: i64` | 三维局部平均池化。 |
| `pd_op.pool3d_max` | `input, pad, input_scale?, input_zp?, out_scale?, out_zp? → out` | 局部窗口属性 | 三维局部最大池化。 |
| `pd_op.poolnd_global_avg` | `input, input_scale?, input_zp?, out_scale?, out_zp? → out` | `nb: i64`、`data_format: str`、`precision="float"` | 沿全部空间轴求平均，保留长度为一的空间轴。 |
| `pd_op.poolnd_global_max` | `input, input_scale?, input_zp?, out_scale?, out_zp? → out` | `nb: i64`、`data_format: str`、`precision="float"` | 沿全部空间轴取最大值，保留长度为一的空间轴。 |
| `pd_op.se_module` | `input, w0, b0?, w1, b1?, feature_scale?, feature_zp?, gate_scale?, gate_zp?, out_scale?, out_zp? → out` | `data_format: str`、`c0, c1: i64`、`precision="float"`、`activation0="swish"`、`activation1="sigmoid"` | Squeeze-and-Excitation。全局平均后做两次投影和激活，得到的门控按通道乘回输入。INT8 边界使用 feature/gate/output 三组编码，权重为已解码的 F16，bias 如提供则为 F32。两处激活均可选 `relu`、`swish`、`sigmoid`。 |

## 相关 PIR 基础操作

PIR 运行时的顶层模块、张量列表和 region 终结操作如下。 [PIR 基础定义] [PIR 基础实现] [PIR Region 终结操作]

| PIR 名称 | 操作数 → 结果 | 属性与作用 |
| --- | --- | --- |
| `builtin.module` | 无 → 无 | 用 `program` 关联 `Program`，包含顶层 block。 |
| `builtin.combine` | 多个值 → 一个 `VectorType` 值 | 按操作数顺序组合列表。 |
| `builtin.slice` | 一个 `VectorType` 值 → 一个成员 | `index: i32` 选取列表成员。 |
| `builtin.split` | 一个 `VectorType` 值 → 多个成员 | 按列表顺序导出全部成员。 |
| `cf.yield` | 零个或多个值 → 无 | region 终结操作，按顺序把值传给外层操作的结果。 |

[方言注册]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.cc#L21
[YAML 定义]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/ops.yaml
[生成器]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/gen_generic_op.py
[PD 构图描述表]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h#L57
[CINN 构图描述表]: ../src/paddle/cinn/hlir/dialect/operator/ir/cinn_op.h#L14
[通用构造]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h#L1108
[推断规则表]: ../src/paddle/fluid_meta/pir/dialect/operator/interface/infer_rule.cc
[字面量读取]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h
[初始化准备]: tile_compiler/frontend_canonicalization.md#preparation-and-runtime-consumers
[手写通用定义]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/manual_op.h
[控制流定义]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/control_flow_op.h
[控制流属性]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/manual_op.cc#L14
[Spine 定义]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h
[Spine 构造与推断]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/spine_op.cc
[静态推断]: ../src/paddle/fluid_meta/pir/dialect/operator/interface/infermeta.cc
[符号推断]: ../src/paddle/fluid_meta/pir/dialect/operator/interface/infer_symbolic_shape.cc
[SpineGraph 导入器]: ../src/paddle/frontend/spine_graph_importer.cc
[归一化校验]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h
[注意力校验]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/attention_utils.h
[Default Attention 派发]: ../src/backend/default/impl/spine_compute_attention_impl.cc
[PatchEmbed 校验]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/patch_embed_utils.h
[Default PatchEmbed 派发]: ../src/backend/default/impl/spine_compute_patch_embed_impl.cc
[Default 一元算子]: ../src/backend/default/impl/spine_unary_utils.h
[Reshape 轴角色]: ../src/paddle/fluid_meta/pir/dialect/operator/interface/axis_role.h#L26
[量化操作数]: ../src/paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h
[HP 准备内核]: ../src/spine_kernel_ext/src/scalar/spe_colsum_colscale_hp.cc
[目标专门化]: ../src/paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.cc
[CINN 兼容改写]: ../src/paddle/cinn/hlir/dialect/operator/transforms/pd_to_cinn_pass.cc
[PIR 基础定义]: ../src/paddle/pir/include/core/builtin_op.h
[PIR 基础实现]: ../src/paddle/pir/src/core/builtin_op.cc
[PIR Region 终结操作]: ../src/paddle/pir/src/dialect/control_flow/ir/cf_op.cc#L25
[QDQ 表示]: tile_compiler/qdq_representation.md
[转置卷积量化]: tile_compiler/qdq_lowering.md#native-int8-convtranspose
[内核 ABI]: tile_compiler/spe_kernel.md
