# 二维逐元素扩展内核

- 下文显式注册的实例状态为 `stable`，声明、实现和 artifact 表一致。硬件验证是独立的发布条件，这一状态不代表已通过 K3 性能或数值验证。
- 作用域为 `spekernel_ext`。
- 支持 `scalar` 和 `rvv`，命名空间为 `mlir::speir::spekernel_ext::<arch>`。
- 语义分类包括一元运算、二元运算、类型转换和逐张量量化。
- 已交叉核对主模板声明、显式定义及精确匹配的选择器。内核测试链接 `libspacemit_core.so` 的实际导出符号。

## API

Default 在调用边界通过 `src/backend/default/impl/spine_pointwise_view.h` 构造只读和可写字节视图。
二元广播调度给出的偏移量和步长以元素计，须按各自的元素宽度换算一次。物理行调度直接使用字节。暂存块在临时缓冲区中的起始偏移量为零，原张量保留自身的字节偏移量。
Cast 的输入输出元素宽度可以不同。

下文 `U` 和 `B` 分别代表 `spekernel::spe_unary_op` 和 `spekernel::spe_binary_op`，均为编译期操作枚举。
二元运算未新增 `vector_scalar` 模板参数或操作配置。

```cpp
template <typename I, typename O, spekernel::spe_unary_op op>
void spe_unary_2d(void* in, int64_t in_offset, int64_t in_stride,
                  void* out, int64_t out_offset, int64_t out_stride,
                  int64_t rows, int64_t cols, void* config);

template <typename I, typename O, spekernel::spe_unary_op op>
void spe_unary_2d_quantize(void* in, int64_t in_offset, int64_t in_stride,
                           void* out, int64_t out_offset, int64_t out_stride,
                           int64_t rows, int64_t cols, void* config,
                           float in_scale, int32_t in_zp,
                           float out_scale, int32_t out_zp);

template <typename L, typename R, typename O, spekernel::spe_binary_op op>
void spe_binary_2d(void* lhs, int64_t lhs_offset, int64_t lhs_stride,
                   void* rhs, int64_t rhs_offset, int64_t rhs_stride,
                   void* out, int64_t out_offset, int64_t out_stride,
                   int64_t lhs_rows, int64_t lhs_cols,
                   int64_t rhs_rows, int64_t rhs_cols);

template <typename L, typename R, typename O, spekernel::spe_binary_op op>
void spe_binary_2d_quantize(void* lhs, int64_t lhs_offset, int64_t lhs_stride,
                            void* rhs, int64_t rhs_offset, int64_t rhs_stride,
                            void* out, int64_t out_offset, int64_t out_stride,
                            int64_t lhs_rows, int64_t lhs_cols,
                            int64_t rhs_rows, int64_t rhs_cols,
                            float lhs_scale, int32_t lhs_zp,
                            float rhs_scale, int32_t rhs_zp,
                            float out_scale, int32_t out_zp);

template <typename I, typename O>
void spe_cast_2d(void* in, int64_t in_offset, int64_t in_stride,
                 void* out, int64_t out_offset, int64_t out_stride,
                 int64_t rows, int64_t cols);

template <typename I, typename O>
void spe_quantize_2d(void* in, int64_t in_offset, int64_t in_stride,
                     void* out, int64_t out_offset, int64_t out_stride,
                     int64_t rows, int64_t cols, float out_scale, int32_t out_zp);

// Separate overload: explicit division precision, same 10 runtime arguments.
template <typename I, typename O, typename Division>
void spe_quantize_2d(void* in, int64_t in_offset, int64_t in_stride,
                     void* out, int64_t out_offset, int64_t out_stride,
                     int64_t rows, int64_t cols, float out_scale, int32_t out_zp);

template <typename I, typename O>
void spe_dequantize_2d(void* in, int64_t in_offset, int64_t in_stride,
                       void* out, int64_t out_offset, int64_t out_stride,
                       int64_t rows, int64_t cols, float in_scale, int32_t in_zp);

template <typename I, typename O>
void spe_requantize_2d(void* in, int64_t in_offset, int64_t in_stride,
                       void* out, int64_t out_offset, int64_t out_stride,
                       int64_t rows, int64_t cols,
                       float in_scale, int32_t in_zp,
                       float out_scale, int32_t out_zp);

template <typename T>
void spe_clip_2d(void* in, int64_t in_offset, int64_t in_stride,
                 void* out, int64_t out_offset, int64_t out_stride,
                 int64_t rows, int64_t cols, T min_val, T max_val);

template <spe_logical_op op>
void spe_logical_unary_2d(void* in, int64_t in_offset, int64_t in_stride,
                          void* out, int64_t out_offset, int64_t out_stride,
                          int64_t rows, int64_t cols);

template <spe_logical_op op>
void spe_logical_binary_2d(void* lhs, int64_t lhs_offset, int64_t lhs_stride,
                           void* rhs, int64_t rhs_offset, int64_t rhs_stride,
                           void* out, int64_t out_offset, int64_t out_stride,
                           int64_t lhs_rows, int64_t lhs_cols,
                           int64_t rhs_rows, int64_t rhs_cols);

template <typename T, spe_bitwise_op op>
void spe_bitwise_unary_2d(void* in, int64_t in_offset, int64_t in_stride,
                          void* out, int64_t out_offset, int64_t out_stride,
                          int64_t rows, int64_t cols);

template <typename T, spe_bitwise_op op>
void spe_bitwise_binary_2d(void* lhs, int64_t lhs_offset, int64_t lhs_stride,
                           void* rhs, int64_t rhs_offset, int64_t rhs_stride,
                           void* out, int64_t out_offset, int64_t out_stride,
                           int64_t lhs_rows, int64_t lhs_cols,
                           int64_t rhs_rows, int64_t rhs_cols);

template <typename T, spekernel::spe_nary_op op>
void spe_nary_2d(const void* const* inputs,
                 const int64_t* in_offsets, const int64_t* in_strides,
                 const int64_t* in_rows, const int64_t* in_cols,
                 int64_t num_inputs,
                 void* out, int64_t out_offset, int64_t out_stride,
                 int64_t out_rows, int64_t out_cols);
```

参数个数依次为 9、13、13、19、8、10、10、12、10、8、13、8、13 和 11。
Requantize 是独立的转换，不能通过给 memcpy 函数指针改名来替代。
旧版 `spe_memcpy2d_quantize<T>` 将形状参数放在编码参数之后，偏移量和步长以元素计，其 12 参数 ABI 与这里的 ABI 不兼容。

artifact 语义解析器将 `pd_op.log`、`pd_op.sin` 和 `pd_op.cos` 映射到现有的 `U::Log`、`U::Sin` 和 `U::Cos` FP16/FP32 实例，沿用其他一元调用的 scalar/RVV 选择规则。
`pd_op.prelu` 解析为 `B::PReLU`，对应现有 scalar/RVV 中同类型的 FP32/FP16 二元实例和有符号 int8 量化二元实例。
数据始终为左操作数，斜率为右操作数。量化形式分别携带数据、斜率和输出的独立编码。注册该内核不代表前端会融合 PRelu 的 Q/DQ。
`pd_op.geglu`、`pd_op.geglu_tanh` 与 `pd_op.swiglu` 分别解析为 `B::GegluErf`、`B::GegluTanh` 与 `B::Swiglu`，对应 scalar/RVV 中同类型的 FP32/FP16 二元实例（不提供量化实例）。左操作数为激活输入 `x`，右操作数为门控输入 `gate`，要求 `lhs_rows == rhs_rows && lhs_cols == rhs_cols`，任何广播几何均抛出 `std::invalid_argument`。

## 布局、边界与别名

连续性为 `strided`，每个逻辑行内部连续，行间可有间隙。所有偏移量和行距均以**字节**计。
元素地址为 `base + offset + row * pitch + col * sizeof(T)`。即使输入输出元素大小不同，行距也相互独立。
非空时，行距不得小于相应逻辑行宽。偏移量和行距均非负，每个被访问的行起点须满足元素类型的自然对齐。调用方须证明容量足够且最后一个字节的位置计算不会发生整数溢出。
此 ABI 不携带存储容量，也不自行确定分配边界。RVV s8 反量化的多行批处理路径在构造新地址前还会拒绝不可表示的字节跨度，这项检查不能替代调用方的证明。

一元运算、类型转换、量化、反量化和再量化的形状若有任一轴长度为零，在指针运算前直接返回。二元运算按 `a == b ? a : a == 1 ? b : b == 1 ? a
: invalid` 逐轴广播，特别是 0 与 1 广播得到 0。维度为负或二元广播不兼容时抛出异常。重复读取输入行或列由维度长度 1 表示，不能通过公共接口传入步长 0 表示。有效非空形状支持行广播和列广播，包括 `[M,1] x [1,N]` 及其反向组合。

同类型一元运算和再量化允许原地更新完全相同的矩形区域。二元运算的输出可与一个未广播的同类型输入完整重合。输出不得直接或通过另一输入覆盖重复使用的广播输入。
禁止部分重叠或错位重叠。不同类型之间的 Cast 及 Q/DQ 均禁止任何输入输出重叠。输入可以共用只读存储。同一存储中互不相交的通道切片，其外包地址区间可能相交。
Default 编译生成的存储规划可以在派发前证明这些逻辑区域互不相交。独立调用方须自行保留重叠检查。
所有行内核都必须严格按逻辑列数写回，向量尾部也一样，以免改动相邻切片。调用方无需提供临时缓冲区、填充值或后处理参数。
配置在整个调用期间只读，需参数的操作必须提供有效的 `spe_unary_config`。

<a id="template-instances-and-selection"></a>

## 模板实例与选择

这些集合描述库中可用的实例，不能据此推断前端算子支持范围。`f16` 表示 `_spe_fp16_`。所有普通二元实例都满足 `L == R`。
选择器拒绝不支持的组合。对于支持的组合，仅在已编译 RVV 且明确请求 RVV 时返回 RVV，否则回退到匹配的扩展 scalar 实例。
选择器不会选择 ABI 不兼容的公共一维函数。

| 内核类别 | scalar 实例 | RVV 实例 |
|---|---|---|
| 一元运算 | 下文列出的精确操作与类型组合，包含全部 11 种数值类型的 `Abs`，以及 10 种数值类型（`f16/f32` 与 8 种整数）的 `Sign`、`Shrink` | f32/f16 同类型各 36 种操作（含 `Abs`、`Sign`、`Shrink`）、f16 转 f32 的 `Exp`，以及其余数值类型的 `Abs` 和整数类型的 `Sign`、`Shrink` |
| 限幅 | 全部 11 种数值类型（`spe_clip_2d<T>`），使用对应类型的 `(min_val, max_val)` 参数，按 `min(max(x, min_val), max_val)` 的顺序计算 | 同样的 11 种数值类型 |
| 逻辑运算 | `spe_logical_unary_2d<Not>` 和 `spe_logical_binary_2d<And\|Or\|Xor>`（将输入字节按是否非零规范化为 `0`/`1`，支持完整二维广播） | 同左（`Not`、`And`、`Or`、`Xor`） |
| 按位运算 | `spe_bitwise_unary_2d<T, Not>` 和 `spe_bitwise_binary_2d<T, And\|Or\|Xor>` 覆盖全部 8 种整数类型（`i8..u64`）；`spe_bitwise_binary_2d<T, ShiftLeft\|ShiftRight>` 覆盖 4 种无符号整数类型（`u8/u16/u32/u64`），支持完整二维广播与非交换 `xv` 广播，`shift >= bitwidth` 时输出 `0` | 同左（含无符号移位 `vv`/`vx`/`xv` 及移位溢出掩码保护） |
| 二元运算 | f32 到 f32/f16、f16 到 f16/f32、i32 到 i32、i64 到 i64 支持 ADD/SUB/MUL/DIV/MUL_ADD/POW；f32/f16 同类型支持 PReLU、GegluErf、GegluTanh、Swiglu、ModTrunc；8 种整数同类型支持 ModFloor 与 ModTrunc | f32/f16 同类型支持十一种操作（含 PReLU、GegluErf、GegluTanh、Swiglu、ModTrunc），f32 到 f16 的 MUL，i32 和 i64 同类型的 ADD/SUB/MUL/DIV，以及 8 种整数同类型的 ModFloor/ModTrunc |
| 多输入逐元素（N-ary） | `spe_nary_2d<T, Sum\|Mean>` 覆盖 `f32`/`f16`（FP16 以 FP32 累加）；`spe_nary_2d<T, Max\|Min>` 覆盖 10 种类型（`f32`/`f16` 与 8 种整数，浮点采用 PropagateNaN），支持每输入独立二维广播 | 同左（`Sum`/`Mean`/`Max`/`Min` 全部支持 RVV） |
| 量化一元运算 | i8/u8 同类型的 Relu、LeakyRelu、Tanh、Sigmoid、Clip、HardSigmoid、Swish、HardSwish、Elu、GeluTanh、GeluErf、Abs、Erf，另有 i8 到 f32 的 Exp | 同左 |
| 量化二元运算 | i8 的 ADD/MUL/PReLU 和 u8 的 ADD/MUL，均为同类型 | 同左，支持所有合法广播方向 |
| 类型转换 | 完整的 12×12 标量类型矩阵（`bool`、`i8/u8/i16/u16/i32/u32/i64/u64`、`f16/f32/f64`）。所有 `X -> bool` 均在缩窄前判断是否非零。浮点 `±0.0` 为假，非零值或 NaN 为真 | 完整的 12×12 标量类型矩阵。支持的组合使用 RVV 向量化，其余回退到标量循环 |
| 量化 | f32 到 i8/u8/i16/i32，f16 到 i8/u8，缩放系数始终为 f32 | 同左 |
| 反量化 | i8/u8/i16/i32 到 f32，i8/u8 到 f16，使用 f32 缩放系数 | 除 u8 到 f16 回退到扩展 scalar 实现外，其余同左 |
| 再量化 | i8 到 i8，u8 到 u8 | 同左 |

选择器包括 `SelectSpeUnary2DNs`、`SelectSpeBinary2DNs`、`SelectSpeNary2DNs`、`SelectSpeCast2DNs`、`SelectSpeClip2DNs`、`SelectSpeLogicalUnary2DNs`、`SelectSpeLogicalBinary2DNs`、`SelectSpeBitwiseUnary2DNs`、`SelectSpeBitwiseBinary2DNs`、`SelectSpeUnary2DQuantizeNs`、`SelectSpeBinary2DQuantizeNs`、`SelectSpeQuantize2DNs`、`SelectSpeDequantize2DNs` 和 `SelectSpeRequantize2DNs`。
它们依次接收架构值、各自独立的数据类型，以及可选的操作枚举。
独立的双类型归约签名和 NC/CN 几何配置见[扩展归约](nn.md#extension-reductions)。

scalar 一元运算按类型组合分为以下几组。

- `float -> float` 支持 Relu、LeakyRelu、Sigmoid、HardSigmoid、Swish、HardSwish、Elu、Celu、Selu、GeluTanh、GeluErf、Exp、Expm1、Log1p、Sqrt、Reciprocal、RSqrt、Abs、Neg、Log、Erf、Softplus、Softsign、Sin、Cos、Tan、Sinh、Cosh、Tanh、Floor、Ceil、Round、Sign、Mish、Shrink、ThresholdedRelu。
- `_spe_fp16_ -> float` 支持 Exp。
- `_spe_fp16_ -> _spe_fp16_` 支持 Relu、LeakyRelu、Tanh、Sigmoid、HardSigmoid、Swish、HardSwish、Elu、Celu、Selu、GeluTanh、GeluErf、Exp、Expm1、Log1p、Sqrt、Reciprocal、RSqrt、Abs、Neg、Log、Erf、Softplus、Softsign、Sin、Cos、Tan、Sinh、Cosh、Floor、Ceil、Round、Sign、Mish、Shrink、ThresholdedRelu。
- 8 种整数类型同类型支持 Abs、Sign、Shrink（另 `double` 支持 Abs）。

上述 FP32、FP16 同型一元实例均有 RVV 版本。RVV 还覆盖 11 种数值类型的 Abs、10 种类型的 Sign 和 Shrink。
全部 11 种数值类型（包括 FP16 和 FP32）的非量化 Clip 都直接使用 `spe_clip_2d<T>`，不经过 `spe_unary_2d`。
同型 FP16/FP32 的 `Floor`、`Ceil` 和 `Round` 分别向下、向上和按最近偶数取整，结果为零时保留输入符号。
`Softsign` 计算 `x / (1 + |x|)`，保留有符号零，正负无穷及 NaN 均返回 NaN。
上述运算沿用标量的二维步长和原地更新约定。Default 可按目标能力选择 RVV 或标量实现。
独立的 FP16/FP32 `Erf` 在 FP32 域分段计算，保留有符号零，正负无穷分别返回 ±1，NaN 返回 NaN。近似值与逐元素 `erff` 可能相差末位。
FP16 `POW` 的两侧均可广播。右侧每行只有一个元素且其值为 2 时使用向量平方。一般路径以 FP32 计算幅值，负底数根据指数是否为整数及其奇偶性恢复结果。输入非有限或结果接近 FP16 舍入中点时，仅对应元素沿用 `powf` 后窄化的行为。
大多数类型转换组合仍使用标量循环。
f32/f32 到 f16 的混合 MUL 在 vv 形式下可回退到使用双精度中间值的扩展 scalar 实现，vs/sv 形式沿用已有向量路径。
量化 PReLU 的标量数据与向量斜率组合使用扩展 scalar 运算，因为旧 RVV 实现不支持该方向。

RVV 二维浮点 `GeluErf` 在 `precision_mode = 0` 下按标准 GELU 计算。FP16 与 FP32 共用 FP32 多项式，FP16 在写回时窄化。
令 `a = |x|`，`Q(a) = erfc(a / √2) / 2`，负半轴返回 `x Q(a)`，正半轴返回 `x (1 − Q(a))`，避免在负半轴用接近 1 的数相减。
内核将 `a` 限制在 13.5 以内用于求尾概率，指数缩放因子下溢时置零，最终乘数仍使用原始输入。
用 `t = (a − 2.5) / (a + 2.5)` 映射到 `[−1, 11/16]`，取 10 个第一类切比雪夫根，在这些点插值 `(a + 2.5) exp(a²/2) Q(a)` 并转换到幂基，得到内核中的 9 次多项式系数。
空配置也按标准 GELU 计算。为兼容旧 EPC，显式 `precision_mode = 1` 仍走 QuickGELU。独立的 `Erf`、`GeluTanh` 和量化路径不使用此多项式。

u8 到 f16 及 i32 到 f16 的 Cast 实例按输入类型加载，scalar 和 RVV 构建逐元素使用相同的 binary16 转换。
binary16 能精确表示所有 u8 值。
默认按最近值舍入、等距取偶数，i32 转换会舍入到最近的可表示值，若舍入后的绝对值超出 binary16 范围，则得到相应符号的无穷大。

`spe_cast_2d<int32_t, bool>`、`spe_cast_2d<int64_t, bool>`、`spe_cast_2d<float, bool>` 和 `spe_cast_2d<_spe_fp16_, bool>` 每个元素写入一个字节。
零（含浮点 `-0.0`）写为 `0`，所有非零值（含 NaN）写为 `1`。
RVV 路径先将全宽整数或浮点值与零比较，float/f16 使用 `vmfne`，使 NaN 也得到 `1`，再生成字节结果。每行尾部按当前向量长度处理。
独立字节行距和 Cast 的重叠限制同样适用于这些实例。

## 参考语义与数值兼容性

普通运算保留对应架构已有的计算方式。二元运算先按广播规则选择各输入的行和列，再按操作数顺序执行。

RVV FP16 除法在两侧列数相同时直接相除，右侧按列广播时先将倒数舍入到 FP16 再乘。Default 将右侧按列广播的除法按每行两列一组分配给线程，奇数尾列并入末组，避免单列切片改变舍入方式。
只有 `MUL_ADD` 同时读写输出，即 `out = lhs * rhs + old_out`。其他二元运算均只赋值。
`GegluErf`、`GegluTanh` 与 `Swiglu` 禁止广播（`lhs_rows != rhs_rows || lhs_cols != rhs_cols` 时抛出异常），FP32 与 FP16 均在 FP32 域计算 `act_f32(float(x)) * float(gate)` 后向输出类型窄化一次。RVV `GegluErf` 沿用现有分段 erf 多项式近似，RVV `GegluTanh` 沿用现有 Padé 有理近似（仅将 Padé 自变量钳位到 `[-9, 9]`，不对最终输出做 `[-256, 256]` 截断），RVV `Swiglu` 沿用现有 `SpeSigmoidConstants` 指数多项式与 2 步 Newton-Raphson 倒数近似（直接通过 IEEE-754 `vfncvt` 窄化到 FP16，不做 `±65504` 截断以保留 `NaN`/`±Inf`）。
新增逐元素内核在数值与边界上与 ORT CPU 对齐：`Round` 执行与舍入模式无关的 ties-to-even（RNE）并保留 `-0.0`/`±Inf`/`NaN`；`Sign` 对浮点 `NaN` 和 `±0.0` 返回 `+0.0`；`ThresholdedRelu` 按严格 `x > alpha`（`NaN` 返回 `0`）；`Shrink` 按 FP32 域比较与偏移截断转换回目标类型（`NaN` 返回 `0`）；`Mish` 标量采用稳定 `double` 形式、RVV 采用基于单次 `exp(-|x|)` 的有理形式；`ModFloor`/`ModTrunc` 整数除零在写输出前抛出 `std::invalid_argument`，并安全处理 `INT_MIN % -1 == 0`；`BitShift`（`ShiftLeft`/`ShiftRight`）在 `shift >= sizeof(T) * 8` 时返回 `0`；`spe_nary_2d` 中 `Sum`/`Mean` 对 FP16 采用 FP32 累加并在 `Mean` 除法后单次窄化，`Max`/`Min` 浮点采用 PropagateNaN 且与输入 0 完整同形时支持原地别名。
同型 FP16/FP32 的 `ModTrunc` 对应 `Mod(fmod=1)`。标量和 RVV 都遵循 `fmod` 的结果语义，
余数沿用被除数的符号，包括整除产生的零。有限值对无穷取余返回被除数。
除数为零、被除数为无穷或任一输入为 NaN 时返回 NaN。浮点 `ModFloor` 不提供实例。

同型 INT32/INT64 的二维 ADD、SUB、MUL 和 DIV 在标量与 RVV 路径上都直接用整数计算，不经过双精度浮点转换。
加、减、乘保留结果的低 32 或 64 位并按二进制补码解释。除法向零截断，`INT_MIN / -1` 返回对应位宽的 `INT_MIN`。
非空 DIV 调用在写输出前检查右输入矩形的所有逻辑元素，遇零抛出 `std::invalid_argument`。空矩形直接返回。
预检范围限于一次内核调用。Default 可把输出拆成多个矩形并行执行，除零失败时其他矩形可能已经写回。
整数 MUL_ADD 和 POW 仍沿用标量双精度中间值及其 i64 精度限制。浮点 RVV Sigmoid/Swish 保留近似指数、倒数修正及 f16 提升和尾部处理方式。
有符号 scalar INT8 Sigmoid 按显式 F32 解码和 Sigmoid 输出精度计算，先舍入再加输出零点。
有符号 RVV INT8 Sigmoid 在舍入、加输出零点前，采用与 F32 Sigmoid 相同的指数范围缩减和两步倒数精化。
普通路径和查表路径均保持显式 DQ → F32 Sigmoid → Q 的输出编码。这项修正不保证无符号 Sigmoid 或其他量化一元运算也满足同样的等价性。

量化二元运算先对两个值反量化，执行运算后再量化。
scalar 使用双精度中间值，限幅前执行 `nearbyintf(real / out_scale + out_zp)`。
RVV 保留定点乘数和移位量选择及浮点回退路径。不额外保证跨架构逐位一致。有符号 RVV PReLU 现在会应用斜率的字节偏移量。
无符号再量化和浮点二元回退路径会处理每一段 VL，包括超过 VLMAX 且非其整数倍的宽度。

对 `vlenb == 128` 的工作线程，有符号 RVV INT8 Add 批量处理输入形状相同的窄矩形区域。这是实测有收益的向量宽度范围。
要求至少两行，无行广播和列广播，满足已有定点条件 `0 <= Shift < 32`，且 `columns <= vlenb`。
运算寄存器组容纳 `2 * vlenb` 个逻辑元素，至少可放下两个完整行。
在写入任何输出前，按精确行宽加载并通过寄存器滑动操作打包两批输入，之后保持结果不变并按精确行宽逐行写回。
保留相互独立的字节行距、所有间隙字节以及输出与完整输入完全重合的能力。批次地址运算在使用前检查。
其他向量宽度、较宽行、单行、广播、浮点回退和最后剩余的单行均沿用普通行循环。不使用索引访存，也不分配临时缓冲区。

同型 INT8/UINT8 的量化 `Abs` 和 `Erf` 对整块矩形共用一次 256 项查表，索引为输入的原始字节。
`Abs` 先按零点和缩放系数解码，再取绝对值。`Erf` 将解码值舍入至 FP32 后计算误差函数。
两者按双精度计算 `value / out_scale + out_zero_point`，再按 FP32 的 `nearbyintf` 规则取整并饱和至输出范围。
`precision_mode` 不改变这两个操作的计算方式。运行时向量宽度不足 256 位、舍入模式非最近偶数、
缩放系数非正规正数或零点超出对应类型范围时，沿用标量实现。
Default 的原生量化入口选择 INT8 实例。UINT8 是扩展内核实例，不改变 Default 的 QDQ 准入。

采用整数零点加法的有符号量化一元运算在转为整数后使用 I32 饱和加法加上零点。这样即使归一化后的有限值超出 I32 范围，最终仍能正确饱和到 I8，包括输出缩放系数极小或输出零点非零的情况。浮点零点加法保留已有舍入顺序。

每次二维调用中，量化一元运算最多准备一次查找表。启用有符号 RVV Swish 查表路径要求精度模式为 1 且 `vlenb == 128`。
行宽至少为 512 时仍沿用原查表路径。
行宽更小时，若矩形区域包含至少八次常规算术向量迭代，即 `rows * ceil(columns / vlenb) >= 8`，也可查表。
实现通过除法比较等价的行数阈值，无需将各维尺寸相乘。这一保守的 K3 切换阈值使小矩形仍走算术路径，多条窄行则可分摊一次建表成本。
同样使用自动查表策略的有符号 Sigmoid 和 Gelu 在自动模式下要求行宽达到 512 列才启用查表。查表寄存器在整个行循环中保持有效。其他迁移过来的编码准备也在行遍历前完成。
依赖某行标量的参数会在该标量变化时重新计算。配置联合体的约定不变，包括普通 Swish 与量化标量 Swish 对 alpha 的不同访问方式。

有符号 I8 到 I8 的量化 Clip 先用 F32 解码、限幅并乘输出缩放系数的倒数，再舍入到最近整数，等距取偶数，最后加输出零点并饱和，公式为 `sat(RNE(clamp((code-in_zp)*in_scale,min,max)*(1/out_scale))+out_zp)`。
其 scalar 二维实现沿用已有的有符号 RVV 运算顺序，包括零点为奇数且数值恰在两个整数中间的情况。
除前述有符号 Sigmoid 修正外，其他一元和二元运算不变。
Clip 使用现有 Clip ABI 和 artifact，U8 保留各架构的旧运算顺序，无须增加内核类别。

逐张量扩展量化使用 f32 倒数，将归一化值舍入到最近整数，等距时取偶数，然后加整数零点并饱和。f16 量化仍使用 f32 缩放系数。
这修正了旧公共量化接口先加零点再舍入的顺序，两种顺序在零点为奇数且值恰好等距时结果不同。scalar 将舍入后的平移和限幅扩宽到双精度。
RVV 在平移前转为整数，输出 i32 时使用扩宽的 i64 中间值。RVV 使用动态 VL，输入输出的字节行距相互独立。已有的六个量化实例及 ABI 保持不变。
公共逐轴量化沿用旧运算方式。反量化使用原有的减法和乘法路径，或合并零点的向量路径。各编码在整个矩形内保持恒定，缩放系数必须为有限正数，零点须可由对应整数类型表示。
公共逐轴 Q/DQ 仍为兼容接口。
Default 对每段连续且编码一致的数据调用扩展内核，调用前将以 F16 存储的缩放系数提升到 F32，无需生成 F32/I16 数据转换张量。

`spe_quantize_2d` 的所有运算变体均在舍入和饱和之前将归一化值中的 NaN 映射到输出零点。正负无穷分别饱和到输出类型的上下界。
因此，Default 将浮点归一化与独立量化内核组合时仍能保留旧量化 LayerNorm 约定。
scalar 和 RVV 在最小值、最大值运算或整数转换前均应用同一规则。

再量化的 scalar 实现计算 `ratio = in_scale / out_scale` 和 `merged_zp = out_zp - in_zp * ratio`，对 `float(in)*ratio + merged_zp` 限幅，再应用 `nearbyintf`。
有符号 RVV 先将输入扩宽到 i16 并减去输入零点，再将差值转换为 f16，用一次 f16 融合乘加计算 `(in - in_zp) * ratio16 + out_zp`，最后舍入并饱和到 i8。
`ratio16` 取 f32 比值与 256 的较小值再转为 f16。比值达到 256 时，任意非零整数差值加上输出零点后都已越过 i8 范围。限制比值可避免 f16 溢出，同时保证输入零点映射到输出零点。
相同编码下，逐行调用与合并多行的结果逐字节一致。带行距的输入输出须分别保留各自的字节行距。
标量实现合并零点，运算顺序不同，不能据此保证与标量或独立 DQ+Q 在舍入边界逐位一致。对非有限值或行为未定义的浮点到整数转换不作额外保证。

## 示例与性能说明

```cpp
// Three WC section rows, each 24 contiguous fp16 channels from a parent C=64.
// Output is compact i8. Offsets/pitches are bytes, scale is f32.
spekernel_ext::scalar::spe_quantize_2d<_spe_fp16_, int8_t>(
    in, 16 * sizeof(_spe_fp16_), 64 * sizeof(_spe_fp16_),
    out, 0, 24, 3, 24, 0.03125f, 0);
```

符合规则的 WC 区段只需一次公共内核调用即可处理多行，无需打包、解包或为张量准备临时缓冲区。
RVV 保留连续逻辑行的加载和存储，符合条件的有符号 Add 矩形还通过寄存器滑动批量处理多行。没有引入索引访存或任意内层步长。此处不给出实测加速比。
尚未迁移的调用方仍可使用旧公共符号和获取函数。旧接口中名称相近、仅用于 PReLU 的二维 API 与这里的接口不同。

## 来源与验证

算术逻辑和私有向量辅助函数迁移自采用 MIT 许可证的 `thirdparty/spine-kernel` scalar/RVV 逐元素内核，并保留其版权声明。
新源码直接实现计算，不会逐行调用公共一维内核。运算方式未变的内核仍以旧函数为兼容性参考。
扩展量化对全部六个实例使用独立的 ONNX 参考结果，覆盖奇数零点下的等距舍入、跨越 VL 边界的带间距行，以及扩宽后执行的 i32 平移和饱和。

`spacemit_ep_test_spine_kernel_ext`（`--gtest_filter='Pointwise2D*'`）检查每个注册符号的实际链接地址及选择器、带非零偏移量且行间有间隙的布局、保留操作数顺序的广播、LUT 阈值路径、Q/DQ 编码顺序和再量化分块。
源码、头文件、选择器的一致性检查和 x86 测试不能替代重新构建后的 K3 集成与模型检查。
浮点 PReLU 用例包含负数、零和正数，并以独立且保留操作数顺序的 PReLU 实现作参考，忽略斜率的恒等实现无法通过。
有符号 int8 用例覆盖数据零点两侧，数据、斜率和输出的零点均非零。

### RVV s8 到 f32 反量化的多行批处理

输入紧凑、输出行距严格大于行宽、至少还剩两行且执行线程的向量容量足以容纳至少两个完整行时，s8 到 f32 实例可跨行复用算术操作。
容量从 `vlenb` 读取，满足 `VLMAX(e8,m1) = VLEN/8`。
这种内部执行方式不会新增公共数据类型、artifact、配置或临时缓冲区分配，也不放宽调用方的布局限制。

一批最多有 `floor(VLMAX / cols)` 行。保留原有的有符号 i8 扩宽到 i16 的减法、f32 转换及一次 f32 缩放乘法。
完整批次保存在一组只读的 f32 寄存器中，另一组寄存器使用 `vslidedown` 逐行提取数据，严格按逻辑列数写回。
将 VL 缩短至行宽不会丢弃已生成且位于该 VL 以上的源向量元素。提取的所有元素下标均小于已生成的批次元素总数，行距间隙保持不变。

输出稠密、输入不紧凑、单行调用或向量容量不足时使用现有逐行实现。最后只剩一行时也恢复该实现及其常规 VL 设置。偏移量和两个行距仍以字节计。
编码要求、调用方的边界和对齐约束，以及 Q/DQ 禁止重叠的规则不变。此优化不针对特定 VLEN 或几何配置作性能保证。硬件验证和完整模型性能仍是独立的发布条件。

### INT8 直接反量化为 FP16

`spe_dequantize_2d<int8_t,_spe_fp16_>` 已注册 scalar/RVV 实例，`uint8_t,_spe_fp16_` 组合在所有目标上都使用 scalar。
两者均保留十参数字节行距 API、FP32 缩放系数和 int32 零点。
以 FP32 计算 `(float(x)-float(zp))*scale`，再一次性缩窄为 FP16 输出。
RVV 在 16 位存储前于寄存器中完成缩窄，无需 FP32 中间张量。输入输出保留独立的行距和偏移量。这样即可直接得到 FP16 反量化结果，无需单独的 Cast。
Default 也用这些实例处理逐轴编码区段。公共兼容内核保留原有运算方式。硬件另行验证。

### Softplus、Log1p 与 Expm1

FP32/FP16 的 scalar Softplus 先以双精度计算 `max(x,0) + log1p(exp(-abs(x)))`，再转换为输出类型。
这样可以避免较大的有限正输入引起指数溢出，以及负值尾部的相消。公共路径和二维扩展路径共用此公式，保留原有 ABI。Softplus 无额外内核配置参数。

三个算子都提供 FP16 和 FP32 同型 RVV 实例。没有 RVV 能力时使用标量实现。RVV 路径以 FP32 计算，
在缩窄至 FP16 时对接近舍入中点的元素复用双精度标量实现。FP32 多项式近似可能与标量结果有末位差异。
`Log1p` 和 `Expm1` 保留有符号零。`Log1p(-1)` 返回负无穷，小于 −1 时返回 NaN。
`Expm1(-∞)` 返回 −1，`Softplus(-∞)` 返回正零。三个算子都保留正无穷并传播 NaN。

### Celu、Tan、Sinh 与 Cosh

同型 FP16/FP32 的四个运算均可在 Default 中选择 RVV 版本，标量实现继续供非 RVV 目标和特殊输入使用。

- `Celu` 读取 `spe_unary_config::parameters.Celu.alpha`。有限正参数使用向量计算，非正或非有限参数沿用整块标量计算。
  极小的负比值会按原双精度 `exp(x/alpha) - 1` 公式重算。输入为 NaN 或有符号零时沿用原公式的正零结果。
- `Tan` 对绝对值不超过 2³¹ 的有限输入做向量角度缩减，其他元素调用原标量实现。
- `Sinh` 保留有符号零和无穷的符号，`Cosh` 在零处返回 1，在正负无穷处均返回正无穷。两者都传播 NaN。

FP16 窄化时，接近舍入中点的元素复用原标量计算。对照范围和性能见实际验证记录。
这些实例不改变 TileCompiler 的算子准入条件。

### Default 绑定

Default 在构造派发时将 Unary/Binary（含 INT8）、Cast、Q/DQ 和 Requantize 解析为这些扩展函数。
重新派发时保留所选函数，只更新几何参数。Binary 通过输入尺寸表示行广播和列广播，也覆盖标量位于左侧、须保留操作数顺序的运算。
仅当两个操作数映射和独立的输出映射在整个维度边界上均保持连续或广播时，二元调度才合并相邻维度。完整张量和真正的全局标量按展平区间分配给工作线程。
局部广播保留自身边界，INT8 与 FP32 之间的转换路径按临时缓冲区容量限制区间。Unary 和逐张量 Q/DQ 已对紧凑存储使用展平区间。

内部带行距的 Unary/QDQ 数据使用行距独立的矩形区域，同时保留最大公共连续列宽、外层步长间隙和逐轴编码的通道边界。
Unary 的 FP32 转换路径在展平的 FP32 调用前后分别按矩形解码和分散写回。Requantize 的数值函数保持 rows=1。
多条有间距的行可以收集到工作线程本地的定长字节缓冲区，执行展平转换后再分散写回。

Default 整图输入输出保持紧凑。内部数据要求最后的 C 个元素连续，外层各字节步长相互独立、为正、按元素对齐且不会导致重叠。
C=1 时带填充的 W 也须满足这些要求。重新派发时缓存这些实际布局，Run 从共享的 DLTensor 描述符中获取当前数据指针。
描述符对象及元数据属于所在区域，OperatorItem 不暂存或重新绑定它们。语义上的数据搬移由显式 PIR 布局操作处理。

对输入形状相同、带行距的窄矩形，Default 在原生二元运算前后暂存数据。每个逻辑行的上限在 K1 上为 32 字节，在 K3 上为 128 字节。
使用 memcpy2d 收集带行距的操作数，并分散写回带行距的结果。紧凑操作数和结果直接参与展平后的原生调用。
暂存使用工作线程的共享缓冲区，TCM 可用时由运行时提供 TCM 存储。广播、INT32 和 INT8 浮点转换路径保留已有派发方式。

## Default 动态量化对内核的调用

Default DynamicQuantizeLinear 对 F32/F16 输入和 I8/U8 输出使用 `spe_quantize_2d` 的 F32 除法重载。
单独的最小值和最大值计算阶段为每次调用生成标量编码。输入输出行距相互独立，以字节计。各工作线程负责互不重叠的物理区间。
三个输出及同步均由算子负责，此内核 ABI 及其实例集合不变。调用方要求输入为有限值、F32 缩放系数为有限正数且倒数也有限。
此约定不涵盖任意 NaN/Inf 输入的行为。

<a id="rsqrt-accuracy"></a>

### RSqrt 精度

RVV F32/F16 的 `spe_unary_2d` RSqrt 实例在 F32 中计算平方根和倒数，仅在最终输出 F16 时缩窄。
它们不会返回旧公共接口的七位平方根倒数估计值。输入输出独立的字节行距和偏移量沿用已有约定，无需工作区。scalar 实现仍是数值参考。

### 显式除法重载

`scalar` 和 `rvv` 各提供八个 `spe_quantize_2d<I,O,Division>` 实例。
I 取 {float, _spe_fp16_}，O 取 {int8_t, uint8_t}，Division 取 {float, _spe_fp16_}。
独立的四参数 `SelectSpeQuantize2DNs(target,I,O,Division)` 精确检查此集合。旧选择器和双类型符号保持不变。
没有新增临时缓冲区、对齐要求、别名许可、行距单位或运行时参数。

操作数先转换为 Division，商在 Division 精度下舍入，然后按 RNE 舍入为整数，再加零点并饱和。
半精度除法与先乘 F32 倒数再直接转成整数的结果可能不同。
例如 half(0.25) / half(0.1) 得到 half(2.5)，因此零点为 0 时编码为 2。显式 F32 商也使用除法，不乘预先舍入的倒数。
缩放系数转换到 Division 后须为有限正数。商溢出时饱和到输出端点。旧双类型重载保留原有的 FP32 倒数运算和 I16/I32 输出实例。
直接 Q/DQ 仍禁止重叠，所有偏移量和步长均以字节计，空矩形不解引用指针。由 Default 选择这些重载，TileCompiler 生成的 ABI 不使用它们。
内核测试对全部八个实例覆盖不等行距、偏移量、尾部、非二次幂的缩放系数、带符号的等距舍入和饱和。硬件验证与注册状态仍单独判定。
