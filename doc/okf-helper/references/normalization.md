# 按类型实现的逐行归一化

## 状态、作用域与架构

- 完成硬件集成验证前，状态为 `experimental`。
- 浮点 LayerNorm、RMSNorm、SimplifiedLayerNorm、SkipSimplifiedLayerNorm 由 `spekernel` 提供。量化 LayerNorm、InstanceNorm、GroupNorm 与空间归一化仍由 `spekernel_ext` 提供。
- 支持 `scalar` 和 `rvv`，向量长度在运行时确定，使用 FP32 累加。
- 各类归一化保留独立的公共入口。
  主库声明见 [spe_kernel_decl.h](../../../thirdparty/spine-kernel/inc/spe_kernel_decl.h)。EP 的逐行 InstanceNorm 和 GroupNorm 共用 `scalar/spe_norm_nc.cc` 与 `rvv/spe_norm_nc.cc`。
  `spe_kernel_ext_common_inner.h` 中的模板特化保留每类操作的统计方法和精度缩窄位置。
  同一架构的逐行处理逻辑共用寻址、归约遍历和仿射结果写回代码。这些浮点内核的接口约定不包含运行时归一化模式或量化封装。
  LayerNorm 为 TileCompiler 调用方保留了原有的独立量化入口。
- `SelectSpeRmsNormNcNs`、`SelectSpeSimplifiedLayerNormNcNs` 和 `SelectSpeSkipSimplifiedLayerNormNcNs` 选择输入输出数据类型组合。
  `SelectSpeInstanceNormNcNs` 和 `SelectSpeGroupNormNcNs` 选择单个数据类型。
  本机选择以编译时纳入的架构为准，无 RVV 的目标使用 scalar 实现。分组归一化的精度由模板参数决定。

## 模板与 API

在 RMS、SimplifiedLayerNorm 和 SkipSimplifiedLayerNorm 中，`InT` 和 `OutT` 各自可选 `float` 或 `_spe_fp16_`。
InstanceNorm 和 GroupNorm 支持 `T=float` 和 `T=_spe_fp16_`。
`input_precision` 的两个取值均有显式 GroupNorm 实例。仿射数据采用输出数据类型（`OutT` 或 `T`）。

```cpp
template <typename InT, typename OutT>
void spe_rms_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    int64_t n, int64_t c, float epsilon);

template <typename InT, typename OutT>
void spe_simplified_layer_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    float* inverse, int64_t n, int64_t c, float epsilon);

template <typename InT, typename OutT>
void spe_skip_simplified_layer_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma, void* skip, void* pre_bias,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    void* residual, float* mean, float* inverse,
    int64_t n, int64_t c, float epsilon);

template <typename T>
void spe_instance_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma, void* beta,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    int64_t n, int64_t c, float epsilon);

template <typename T, bool input_precision>
void spe_group_norm_nc(
    void* in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void* gamma, void* beta,
    void* out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    int64_t n, int64_t c, float epsilon);
```

## 布局与所有权

以下约定适用于上面列出的五个 API。
LayerNorm 沿用 `n` 和 `c` 必须为正的前置条件，并在 ABI 中保留工作区参数，详见 [LayerNorm 约定](nn.md#spe_layernorm_nc)。

- 激活张量各行采用 `strided` 布局，输入和输出步长相互独立。激活张量的偏移量及行、通道步长都以**字节**计，必须为正且按元素类型对齐。
  每行含 `c` 个元素，`n` 表示独立归一化区域的个数。几何尺寸为空时不访问内存。
- gamma 必需，含 `c` 个连续值，由所有行共用。Instance/Group 的 beta 布局相同，可以为空。派发逻辑在调用内核前展开广播的仿射参数。
- Skip 的可选 skip/residual 各含 `n*c` 个连续的 `InT` 值，可选的前置偏置含 `c` 个连续的 `InT` 值。这些张量不沿用输入输出的行步长或通道步长。
- Simplified 的可选倒数和 Skip 的可选均值、倒数各含 `n` 个 FP32 值。Skip 使用 RMS 统计，因此均值为零。各可选输出均可独立省略。
  RMS、Instance 和 Group 只暴露 Y，不接收可选的统计量或残差指针。
- 这些内核均无需工作区、填充、保留状态或后处理对象。仅在数据类型和视图均相同时，才支持输入与输出完全共用存储。
  不支持混合数据类型的别名、部分重叠、行间重叠、不同输出之间的别名，以及输出与 gamma、beta、skip 或前置偏置之间的别名。

## 参考运算

- **RMSNorm** 先以 FP32 计算 `inverse = 1 / sqrt(mean(x*x) + epsilon)`，再计算 `OutT(InT(x*inverse) * gamma)`。
  即使输出为 FP32，归一化值也先缩窄到输入类型，再执行仿射变换。
- **SimplifiedLayerNorm** 使用相同的 RMS 倒数，再以 FP32 中间值计算 `OutT(x*inverse*gamma)`。可选的倒数输出存储 FP32 统计量。
- **SkipSimplifiedLayerNorm** 以 FP32 计算 `v = x + skip + pre_bias`，再计算其 RMS 倒数和 `OutT(v*inverse*gamma)`，中间不转回输入类型。
  可选残差输出存储 `InT(v)`，不改变统计量或 Y。
- **InstanceNorm** 先计算 FP32 均值，再遍历一次 `(x-mean)*(x-mean)` 求方差。归一化和仿射变换都在 FP32 中计算，仅在最终写回 `T` 类型输出时缩窄。
- **GroupNorm，`input_precision=false`（opset 21）** 使用 FP32 原点矩公式 `mean(x*x)-mean(x)*mean(x)`，以 FP32 加上 epsilon 并开平方。
  通过除法完成归一化，将归一化值和仿射乘积分别转换为 `T`，再加 beta，最后以 `T` 写回。
- **GroupNorm，`input_precision=true`（opset 18/20）** 保留原点矩公式，但将函数中的每个张量都舍入为 `T`，包括均值、逐元素平方、平方的均值、均值的平方、方差、epsilon、加稳定项后的方差、平方根、中心化值、除法结果和仿射乘积。
  累加仍用 FP32。

LayerNorm 共用按类型实现的行处理策略，同时保留现有公共 ABI、用 FP32 FMA 计算矩、`c > 1` 时用双精度计算方差以及 `c == 1` 时用标量 FP32 计算的行为。
其 RVV 特化保留成对处理行和共享仿射参数加载的方式。详见 [LayerNorm 约定](nn.md#spe_layernorm_nc)。

RMS 和 Simplified 共用 RMS 统计循环。Skip 在此循环中增加 FP32 残差加载策略。
Group 在一次输入遍历中同时计算和与平方和，不改变累加顺序，也不引入融合的 RVV 平方运算。Instance 保留计算中心化方差所需的第二次遍历。

在保持上述数据类型转换位置不变的前提下，RVV 的归约顺序可以与 scalar 不同。原点矩仍有相消问题。GroupNorm 不会自行切换为 InstanceNorm 的中心化方差，也不会对负方差做截断。

## 派发与量化边界

Default 归一化派发模板按各类算子的策略，一次选定浮点内核、Q/DQ 内核和仿射类型转换。
量化执行使用外部为每个工作线程规划的缓冲区，执行 `I8 -> FP16 -> normalization -> FP16 -> I8`。
独立的 skip 编码和输出量化的除法精度仍由派发逻辑负责。浮点归一化内核不接收量化缩放系数、零点或运算枚举，也不调用 Q/DQ。
上述五个 API 没有临时缓冲区参数。LayerNorm 保留原有但未使用的工作区参数。

对可表示为行的尾部维度，Default 传入实际输入输出 NC 步长。仅当连续行使用相同的仿射参数且辅助输出存储符合要求时，才批量处理。
根据广播关系划出的连续区间内会复用运行时仿射参数的暂存和类型转换结果，每次 Run 都刷新数据。Skip 批处理还须满足独立的稠密 skip/residual 约定。
无法直接表示的行仍按规划暂存并分散写回。空间维度上的执行使用下文新增的入口。
这些入口未增加 TileCompiler lowering 逻辑或 CodeGen 生成的声明。

<a id="compact-affine-spatial-entries"></a>

## 使用紧凑仿射参数的空间归一化入口

状态为 `experimental`，支持 scalar/RVV 和 F32/F16。现有 NC 签名及其按区域长度提供仿射参数的约定保持不变。新增入口如下。

```cpp
template <typename T>
void spe_batch_norm_spatial(
    void* x, int64_t x_offset, int64_t x_spatial_stride, int64_t x_channel_stride,
    const float* alpha, const float* beta,
    void* y, int64_t y_offset, int64_t y_spatial_stride, int64_t y_channel_stride,
    int64_t spatial, int64_t channels);

template <typename T>
void spe_instance_norm_spatial(
    void* x, int64_t x_offset, int64_t x_spatial_stride, int64_t x_channel_stride,
    void* gamma, void* beta,
    void* y, int64_t y_offset, int64_t y_spatial_stride, int64_t y_channel_stride,
    int64_t spatial, int64_t channels, float epsilon, void* workspace);

template <typename T, bool input_precision, bool group_affine>
void spe_group_norm_spatial(
    void* x, int64_t x_offset, int64_t x_spatial_stride, int64_t x_channel_stride,
    void* gamma, void* beta,
    void* y, int64_t y_offset, int64_t y_spatial_stride, int64_t y_channel_stride,
    int64_t spatial, int64_t channels, int64_t groups,
    float epsilon, void* workspace);
```

逻辑矩阵为 `[S,C]`，地址为 `base+offset+s*spatial_stride+
c*channel_stride`。所有偏移量和步长均以**字节**计，各维尺寸以元素计。步长须为正且按元素对齐，输入与输出的步长相互独立。调用方须证明矩阵元素互不重叠且对应存储可访问。实现会检查几何参数、对齐情况及地址跨度能否用有符号整数表示。S 或 C 为空时不访问任何缓冲区。非空调用要求 gamma 和 X/Y 有效、epsilon 有限且非负。Group 还要求 `C%G==0`。beta 可选。

BatchNorm 使用预先计算的紧凑 FP32 通道系数，计算 `y(s,c) =
T(alpha[c] * float(x(s,c)) + beta[c])`。通过 `SelectSpeBatchNormSpatialNs` 选取实现，无需工作区，并支持 X/Y 在完全相同的视图上共用存储。Instance 对每个通道的 S 个位置独立归一化，按 C 索引紧凑的 gamma/beta。Group 对一个完整分组内全部 S*C/G 个值归一化。`group_affine=true` 时索引紧凑的 G 维向量，否则索引紧凑的 C 维向量。`input_precision` 严格沿用 Group 现有的版本策略，与仿射索引方式无关。任何仿射向量都不沿 S 展开。

工作区容量以带检查的 `SpatialNormWorkspaceElements(C)` 为准。它返回 `2*C` 个 FP32 元素，并检查换算为字节数时是否越界。
每次非空调用均须提供这么大的独立临时缓冲区，按 float 对齐，即使选定的遍历方式实际使用量更少。线程池还须将经检查的单次调用容量乘以预备的工作线程数。
内核均不分配内存、保留状态、填充操作数或调用 Q/DQ。支持类型和视图完全相同的 X/Y 共用存储。不支持部分重叠，也不支持输出与仿射参数或临时缓冲区共用存储。

RVV Instance 将 NHWC 通道作为独立的向量通道，分三次遍历，分别计算均值、计算中心化后的平方、应用归一化。
统计量紧凑存入临时缓冲区，最终按标量策略使用相同的均值和平方根倒数公式。空间维连续的 NCHW 则在通道内沿 S 向量化。
Group 先跨所有通道和 VL 块累加完整分组，再计算最终统计量，保留原点矩、除法及每次按输入类型舍入的位置。所有遍历共用已有的私有数值策略和仿射、输出辅助函数。
受布局影响，FP32 归约顺序可能与 NC 或 scalar 遍历不同，需要验证数值容差。仍须严格遵守显式缩窄位置，不允许融合平方运算、截断方差或用乘倒数替代除法。

Default 分别为 X 和 Y 合并所有长度不为一的空间轴，以确认空间步长恒定。批次步长保持独立。
Default 划分 N*G 个独立区域，在单个批次内合并同一线程负责的完整分组，线程间无需同步屏障。
每次调用的通道数受各工作线程的规划容量限制，即使执行时的线程数少于预备线程数也一样。
无法合并维度的多维视图仍对激活数据进行收集和分散写回，中间在紧凑的局部矩阵上以紧凑仿射参数调用同一空间归一化入口。
量化路径也使用该局部 F16 矩阵，紧凑的运行时仿射参数在每个工作线程每次 Run 中只转换一次。选定的 DQ/Q 仍由 Default 派发。
N*G 较小时，并行度受独立区域的分配限制。

## 示例

```cpp
// One contiguous FP16 RMS row with FP32 affine/output.
mlir::speir::spekernel::scalar::spe_rms_norm_nc<_spe_fp16_, float>(
    x, 0, c * sizeof(_spe_fp16_), sizeof(_spe_fp16_), gamma,
    y, 0, c * sizeof(float), sizeof(float), 1, c, 1e-5f);
```

`x`、`gamma` 和 `y` 必须各自指向 `c` 个符合声明元素类型的值。对应的混合类型选择器按目标和已注册的输入输出类型选择 scalar 或 RVV。

## 证据与性能

公共声明、按类型实现的 scalar/RVV 内核和 artifact 保留列表描述相同的实例。
`NormalizationNc.*` 直接覆盖上述五个入口、混合精度、偏移量和步长、可选输出空位、中心化方差以及 Group 各版本的舍入行为。
算子测试覆盖 Q/DQ 编码和导入的 ONNX 约定。硬件验证另行报告，仅编译成功不能视为设备验证通过。RVV 对通道统计和仿射变换做向量化，此处不给出吞吐量结论。
