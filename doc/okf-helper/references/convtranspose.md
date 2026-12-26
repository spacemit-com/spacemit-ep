# ConvTranspose 内核与公共矩阵接口集成

## 状态、作用域与架构

下文的扩展入口均为 `stable` 的显式 `spekernel_ext` 接口约定，声明、scalar/RVV 实现和 artifact 选择结果一致。
已有的 F16/F32 和 F32/F32 语义已在 x86 scalar 和 VLEN 为 256、1024 的 RVV QEMU 上核对。
此前的证据不覆盖新增的 F16/F16 组合。模拟器计时不能作为硬件性能证据，K3 执行和测量结果由集成流程另行报告。
原生 INT8 新增功能已在 x86 scalar 和 K3 scalar/RVV 上做针对性检查，包括原生 IME2 输出 I32 的矩阵集成及浮点路径回归。
详见 [ConvTranspose lowering 约定](../../tile_compiler/op_strategy.md#convtranspose)。

两个命名空间分别为 `mlir::speir::spekernel_ext::{scalar,rvv}`。
RVV 使用动态 VL 内建函数，执行实际的向量加载、存储以及 FP16、FP32 或 I32 运算，不依赖特定 VLEN，也不调用标量数据内核。
scalar 提供参考实现，在选定的库没有 RVV 能力时也用作回退。遇到未知的数据类型、几何配置或分块组合时，选择直接失败，以免引用不存在的符号。

下列所有 API 都要求输入、输出和临时缓冲区视图正确对齐且彼此无别名。坐标、乘积和指针偏移量必须可表示。
步长以**元素**计，源步长按输入元素计，累加器步长按输出元素计。例外是 `spe_pack` 和公共矩阵接口，其偏移量和步长都以**字节**计。

## spe_col2im_2d_nc / spe_col2im_2d_nc_common

- 语义分类为图像部分和累加。外层轴可跨步，C 轴连续。
- 显式 `(in_type,out_type)` 组合仅有 `(_spe_fp16_,_spe_fp16_)`、`(_spe_fp16_,float)`、`(float,float)` 和 `(int32_t,int32_t)`。
- 加法使用 `out_type`。
  F16/F16 按顺序加入每一项后都舍入，F16/F32 将每个输入扩宽并保持 FP32 累加，I32/I32 保持精确整数运算，不做浮点转换。
  调用方须证明每个有符号部分和均不会溢出。
- 固定 `(kh,kw,sh,sw)` 组合为 `(2,2,2,2)`、`(3,3,3,3)`、`(4,4,4,4)`、`(8,8,8,8)`、`(1,4,1,1)`、`(1,8,1,8)`。
  固定入口的膨胀率均为一。
- 通用入口在运行时接收取值为正的卷积核尺寸、步幅和膨胀率。

```cpp
template <typename in_type, typename out_type, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_col2im_2d_nc(const in_type* data_col, out_type* data_acc,
    std::array<int64_t, 2> input_size, std::array<int64_t, 2> col_start,
    std::array<int64_t, 2> col_size, std::array<int64_t, 3> col_stride,
    int64_t tap_start, int64_t tap_count, std::array<int64_t, 2> output_start,
    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,
    int64_t channels, int64_t pad_t, int64_t pad_l);

template <typename in_type, typename out_type>
void spe_col2im_2d_nc_common(const in_type* data_col, out_type* data_acc,
    std::array<int64_t, 2> input_size, std::array<int64_t, 2> col_start,
    std::array<int64_t, 2> col_size, std::array<int64_t, 3> col_stride,
    int64_t tap_start, int64_t tap_count, std::array<int64_t, 2> output_start,
    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,
    int64_t channels, int64_t kh, int64_t kw, int64_t sh, int64_t sw,
    int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l);
```

一次调用处理一个批次中的一个分组和一段连续的输出通道。调用方对相应指针偏移量只应用一次。
`data_col` 指向 `[col_start.h,col_start.w,tap_start,channel_begin]`，`data_acc` 指向 `[output_start.h,output_start.w,channel_begin]` 对应的本地存储。
源 H/W/采样点的步长相互独立，累加器 H/W 步长也相互独立。`channels` 表示有效通道数，不能传入补齐后的微块宽度。
源采样点区间必须位于 `[0,kh*kw)` 内。即使膨胀率大于一，采样点也仍按稠密卷积核坐标展平。空调用不做指针运算。

参考语义中，每个输出都按采样点编号递增的顺序累加。

```text
oh = ih*sh - pad_t + (tap/kw)*dh
ow = iw*sw - pad_l + (tap%kw)*dw
if input coordinate belongs to both original input and supplied col window
   and output coordinate belongs to the owned output window:
    acc[oh-output_start.h, ow-output_start.w, c] += out_type(col[ih, iw, tap, c])
```

内核不负责清零累加器，也不执行最终处理。重复调用会再次累加，即使 K=S 且窗口互不重叠也是如此。位于当前 col 窗口之外的有效输入应留待后续累加，不能视为零填充。
调用方须在负责该输出的工作线程上，将所有有贡献的窗口和采样点各调度一次，在累加前清零一次，累加结束后执行一次最终处理。
输出形状和输出填充均由调用方预先确定，此 ABI 不推导这两项。

scalar 和 RVV 共用裁剪输入区间的几何计算逻辑。单采样点流式处理和 K=S 路径只遍历实际写入位置。RVV 对连续通道向量化，按目标类型运算。
F16/F16 使用 F16 向量加法，F16/F32 将 FP16 扩宽后使用 FP32 加法，F32/F32 使用 FP32 加法，I32/I32 使用 I32 向量加法。
横向步幅为一且有重叠时，每个目标通道向量在多个采样点按顺序累加期间始终保留。不使用原子操作、隐藏工作区或同步。没有基准测试结果时不给出加速比。

下例处理 K2S2 的单个采样点和一个输出通道块。

```cpp
scalar::spe_col2im_2d_nc<float, float, 2, 2, 2, 2>(
    col, acc, {hi, wi}, {input_h, input_w}, {1, input_count},
    {input_count * nb, nb, nb}, tap, 1, {output_h, output_w},
    {1, output_count}, {output_count * nb, nb}, active_channels, pad_t, pad_l);
```

其中 `col` 和 `acc` 已指向局部源窗口和输出窗口。示例不分配或初始化 `acc`。

双类型模板取代了原来的单类型浮点签名和独立的 `_i32` 系列。这些 C++ 符号与旧版 ConvTranspose 包不兼容，须同时重新构建该包和核心库。
运行时上下文 ABI 不变。固定和通用入口的运行时参数个数仍分别为 14 和 20。数据类型选择器在生成调用前精确核验输入输出类型组合。

## spe_conv2d_transpose_mmt4d_pack_weight

- 语义分类为布局转换。输入采用稠密的 ONNX IOHW 布局，输出采用稠密分块布局。
- 显式 scalar/RVV 组合中，两种浮点类型均使用 `nb=32`、`kb=8`，支持两种内层顺序。
  有符号 INT8 使用 `nb=32`、`kb=16`、`perm_inner=false`。INT8 权重要求对称量化且零点为零，这样打包后尾部的零仍表示实数零。

```cpp
template<class Dst>
void spe_conv2d_transpose_mmt4d_pack_weight(const typename Dst::raw_elem_t* weight, Dst packed,
    int64_t ic, int64_t oc, int64_t kh, int64_t kw, int64_t group);
```

`ic` 和 `oc` 为全局通道数，均须能被正整数 `group` 整除。源形状为 `[ic,oc/group,kh,kw]`。
完整输出形状为 `[group,kh*kw,ceil(oc/group/nb),ceil(ic/group/kb),nb,kb]`。
当 `perm_inner=true` 时，最后两轴转置为 `[kb,nb]`。各组和各采样点独立地对 IC/OC 尾部补零。
`(g,t,oc_local,ic_local)` 对应的源读取位置为 `weight[((g*icg+ic_local)*ocg+oc_local)*kh*kw+t]`。
无需重排工作区。该变换仅在初始化时对整个张量执行。

Default 对 1D/3D 复用同一 IOtap 存储。IOW 使用 `kh=1,kw=KW`，IODHW 使用 `kh=KD*KH,kw=KW`。
该映射仅用于稠密权重打包，激活张量的秩及空间步幅、膨胀和填充坐标保持不变。
Default 执行 3D 时，在外层选取每个有效深度采样点，按已有二维 col2im 约定依次处理其 H/W 采样点。
每个完整输出条带拥有自己的累加器，在所有深度采样点处理完后统一执行一次最终处理。无需新增符号、打包布局或内核 ABI。

RVV 沿 IC（`perm_inner=false`）或 OC（`true`）跨步加载，以连续存储复制位模式，尾部用向量写零。这样即可处理 IOHW 的内层步长，无需满足公共打包接口对内层连续性的限制。

## spe_conv2d_transpose_finalize

- 语义分类为后处理。H/W 可跨步，C 连续，支持两种浮点类型。

```cpp
template <typename T>
void spe_conv2d_transpose_finalize(const float* acc, const float* bias, T* output,
    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,
    std::array<int64_t, 2> output_stride, int64_t channels,
    float clip_min, float clip_max);
```

所有指针已指向当前输出和通道切片。`bias` 是可选的 FP32 通道向量，空指针表示无偏置。
先计算 `float(acc + bias)`，在 FP32 中限幅，再一次性转换为 T。限幅时 NaN 会传播。上下界默认为正无穷和负无穷，因此负输出仍为负。
须处理所负责的全部像素，包括没有 col 贡献的像素。输入累加器和输出的步长相互独立，不改写填充通道。

## spe_conv2d_transpose_finalize_quantize

- 语义分类为输出后处理。H/W 可跨步，C 连续。
- 提供 scalar 和动态 VL 的 RVV 实现。接口为非模板函数，含九个运行时参数。

```cpp
void spe_conv2d_transpose_finalize_quantize(const int32_t* acc,
    const float* bias, const float* scale, int8_t* output,
    std::array<int64_t, 2> output_size, std::array<int64_t, 2> acc_stride,
    std::array<int64_t, 2> output_stride, int64_t channels,
    int8_t output_zero_point);
```

指针已指向当前通道块。`scale` 是必需的 F32 向量，按 `x_scale * weight_scale / y_scale` 预先计算。
对分组 IOHW 权重，逐轴缩放系数属于轴 1（`OC/group`），在各组重复使用。调用方按组内输出通道访问 `scale`。
可选的 `bias` 为实数域 F32 偏置除以 `y_scale` 的结果，按全局输出通道访问。偏置为空时加零。偏置始终不会转换为 I32 累加器域中的值。

对负责的每个像素（包括空洞），分开执行 F32 乘法 `float(acc) * scale` 和 F32 偏置加法，禁止合并为 FMA。
**先将归一化值舍入到最近整数，等距时取偶数，再加上整数输出零点**，随后饱和到 `[-128,127]`。
实现在转换前将归一化值限制到 `[-128-output_zero_point,127-output_zero_point]`，效果与饱和等价，并可避免无穷中间值导致溢出。
NaN 映射到零的编码。步长间隙中的保护区和未激活通道保持不变。这是唯一的输出量化边界。各采样点不单独舍入、限幅或加偏置，该 API 也不融合激活。

## spe_pack

特征打包使用公共 `spekernel::spe_pack` 的九参数字节 memref API。公共 scalar 实现支持所有允许的布局。
公共 RVV 的 2/4 字节 8x8 false/false 实例支持动态 VL、输入的两个步长以及独立的输出块步长。没有扩展打包 ABI 或命名空间选择属性。
详见完整的[公共打包约定](transform.md#spe_pack)。

<a id="public-matrix-integration"></a>

## 公共矩阵接口集成

ConvTranspose 在所有目标平台上均使用现有的公共 `spekernel` 矩阵接口。
所有接口都导出了 scalar 实现，存在加速实例时由 artifact 选用。准备常量前，根据数据类型确定物理布局。

| 数据类型 / col | 公共内核系列，`blockwise=false`、`NONE` | 块大小 | 右操作数内层顺序 | K3 A100 |
|---|---|---|---|---|
| FP16 | `spe_mmt4d<_spe_fp16_,_spe_fp16_,_spe_fp16_,...>` | 16x32x8 | `[nb,kb]` | IME2 |
| FP32 | `spe_mmt4d_transb<float,float,float,...>` | 8x32x8 | `[kb,nb]` | RVV |
| INT8 / I32 | `spe_mmt4d_quantize<int8_t,int8_t,int32_t,...>` | 16x32x16 | `[nb,kb]` | IME2 |

浮点操作数按完整块补零。调用传入公共接口的 15 个运行时参数，使用字节偏移量和字节步长、完整逻辑 K、`m_start=0` 和 `n_start=0`。
输出 col 允许有行距，N 方向连续，仅写入有效 M/N。公共 `NONE` 仍接收有效且不改变结果的 FP32 后处理对象。
详见 [spe_mmt4d](nn.md#spe_mmt4d) 和 [spe_mmt4d_transb](nn.md#spe_mmt4d_transb)。

FP16 始终使用公共 16x8 打包接口和一整行对齐的 Kp 个零元素，scalar 执行时亦然。对缺失的 M 行，IME2 可能读取整个逻辑行。
FP32 使用公共 8x8 打包接口（scalar/动态 VL 的 RVV）和对应类型的标量零。详见[公共打包接口](transform.md#spe_pack)。

每个浮点矩阵都在 FP32 中完成整个 K 轴的归约，然后按 col 数据类型写入一次。
因此 FP16 col 在每次完整 K 轴点积后舍入，FP32 col 始终保留 FP32。
Col2im 的重叠部分以 FP32 累加，之后执行一次 FP32 偏置加法和限幅，再转换到最终输出类型。没有私有矩阵 ABI 或 split-K 状态。
共享调度考虑固定布局和填充行的空间需求。TCM 不足时抛出 ResourceExhausted，不会选择更小的私有矩阵。

原生 INT8 使用公共 `spe_pack<1,1,16,16,false,false>` 和一整行填有 `x_zero_point` 的 Kp 个元素。
IOHW 权重变换以整数零填充。
公共 `spe_mmt4d_quantize` 在输出为 I32、后处理为 `NONE` 时执行完整整数归约和逐采样点列修正 `-x_zero_point * sum(weight)`，矩阵阶段不加偏置、不缩放，也不做再量化。
其 `spe_epilogue_params_t<float>` 仅携带 `MMT4D.cols_sum` 及其 N 块字节步长。对称权重的行和指针为空。
修正指针选择当前分组、采样点和输出通道块。原生 col 的步长按四字节 I32 元素计，与单字节打包输入相互独立。
只有空间位置有效的采样点才进入 I32 col2im，因此边界或步幅导致的空洞不会收到无效采样点的修正项。在所有贡献项累加前将累加器清零一次，结束后执行一次最终处理。
artifact 选择只允许 I8/I8/I32、m16n32k16、`blockwise=false`、`NONE` 这一组合，可回退到公共 scalar 实现。
