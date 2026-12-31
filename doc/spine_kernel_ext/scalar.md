通用内核的标量参考实现

[主库](../../thirdparty/spine-kernel/doc/operators/INDEX.md) 提供二维算术、Q/DQ、浮点 LayerNorm 与 RMSNorm、Softmax、归约、窗口计算、Resize 和分 K 计算的标量实现。EP 保留逻辑与位运算、LogSoftmax、量化 LayerNorm 和下文的可变形卷积打包等扩展。

[`spe_deform_im2col_pack_2d`](../okf-helper/references/nn.md#spe_deform_im2col_pack_2d)
按输出像素和采样点计算四邻双线性权重，以 FP32 累加后写入 A。K 维以通道为最内轴，
不同采样点可以共享同一 KB 块。支持 FP16 M8/M16 和 FP32 M8，KB 均为 8。

QDQ 使用有符号 i8 边界和 f32 量化参数。

- 逐张量及逐轴 Q/DQ、量化一元和二元以及浮点逐点运算统一使用主库二维接口。
- 窗口 AveragePool 在 `NONE` 模式下保留带符号均值。
  原有 `MINMAXCLIP` 模板仅应用 `mean < 0 ? 0 : mean`，保留 NaN 和负零。有界 Clip 仍显式执行。
  i8 NB32/NB128 变体以实数零填充，按计入或排除填充确定除数，先舍入再加输出零点。
- `spe_reduce.cc` 为全部 11 种数值类型实现输入输出同类型的 Sum、Avg、Min 和 Max。两种布局都接收 `c,n`，沿 N 归约。
  单个连续 NC 列沿用 CN 行遍历。整数求和按输出位宽回绕，整数平均用有符号 128 位累加器并向零截断。
  同型 FP16/FP32 还支持 L2，每块最多 256 项，FP32 累加平方和，FP64 合并各块，转回 FP32 开方后写入目标类型。
- `spe_reduce_quantize.cc` 将有符号 I8 累加到 I64，最后转换一次。仅 Avg 除以 n，也支持 F16/F32 实数输出。
  参见[共享字节步长约定](../okf-helper/references/nn.md#extension-reductions)。
- `spe_col_scale.cc` 按 f32 计算输入缩放系数乘权重缩放系数再除以输出缩放系数。标量权重缩放系数广播到完整的逻辑输出通道向量。
- `spe_colsum.cc` 对规范的五维打包权重做校正，NC 步长以元素计，中间运算用 i64。
- `spe_colsum_colscale_hp.cc` 将分组打包的 i8 权重和 f32 量化参数转换为按逻辑通道紧密排列的 fp16 HP 偏置和缩放系数。
  将经范围检查的 i32 输入零点校正值和输出零点折入偏置。两个输出向量都不包含组内通道填充。所有目标均支持标量预处理。
- 已有 DW/MV 内核支持 f32 REQUANT 尾处理。打包、im2col 和分块复制模板都有有符号 i8 实例。
  公开的 Direct 和 MMT4D i8 计算通过量化产物选择器使用 m16n32k16。

单测目标 `spacemit_ep_test_spine_kernel_ext`（`--gtest_filter='*Quant*'`）覆盖上述约定，包括奇数输出零点、非零输入填充、物理步长及打包尾部。
可调用的 ABI 和支持组合见 `doc/okf-helper/references/nn.md` 和 `unary.md`。

- `spe_conv2d_dw_nc` 提供 NB16/32/64/128 参考实现，支持 fp32/fp16 ADD_BIAS_MINMAXCLIP 与 i8 ADD_BIAS_MINMAXCLIP_REQUANT。
  窗口组合有 3×3 s1/s2、5×5 s1/s2、7×7 s1 及 3×3 s1 d2。
  `spe_conv2d_dw_nc_common` 为任意正值运行时参数 `(kh, kw, sh, sw, dh, dw)` 导出对应的 NB16/32/64/128 参考实现。
  两者共用行表、打包权重和通道尾部约定。
- `spe_conv2d_gdw_pack_weight` 与 `spe_conv2d_gdw_nc` 面向通道倍增 `mult ∈ {2, 4}` 的分组 depthwise 卷积。
  打包将 `[IC*M,1,KH,KW]` 转为 `[NC,KH,KW,M,NB]` 并补零尾块；计算内核复用 20 参运行时几何行表 ABI，导出 FP32 `NB ∈ {16, 32}` 与 FP16/INT8 `NB ∈ {16, 32, 64}`（共 16 个实例）。
  输出、偏置和量化缩放按逻辑通道 `cc*M+m` 寻址，INT8 `cols_sum` 按块内解交错 `[M, NB]` 寻址。单测目标 `spacemit_ep_test_spine_kernel_ext`（`--gtest_filter='*Gdw*'`）覆盖标量参考与产物选择约定。

## 二维逐元素算子族

各二维逐元素算子族分别实现迁移后的标量运算，使用字节偏移和独立的字节行距。二元算子支持两个轴上的广播。
同型 INT32/INT64 的加减乘使用同宽无符号运算保留低位，避免 C++ 有符号溢出。
整数除法先检查零除数，单独处理最小值除以 −1。四种运算均保留 INT64 在 2⁵³ 以外的有效位。
具体实例、编码顺序、别名及兼容约束见[完整 OKF 约定](../okf-helper/references/pointwise_2d.md)。
标量一元量化每个矩形只构建一次 LUT，普通二元算子仅在 MUL_ADD 时读取原输出。不使用公开的逐行派发封装。
`spe_binary_2d` 新增同类型 FP32/FP16 的 `GegluErf`、`GegluTanh` 与 `Swiglu` 实例，均严格要求输入同形（拒绝广播），并在 FP32 域完成 `gelu(x) * gate` / `swish(x) * gate` 后窄化一次到输出类型。
此外，`spe_unary_2d` 新增 `Expm1`/`Log1p`/`Round`/`Mish`/`ThresholdedRelu`（FP32/FP16）与 `Sign`/`Shrink`（FP32/FP16 与 8 种整数）；`spe_binary_2d` 新增 `ModFloor`（8 种整数）与 `ModTrunc`（8 种整数与 FP32/FP16）；`spe_bitwise_binary_2d` 新增无符号整数 `ShiftLeft`/`ShiftRight`；新增 `spe_nary_2d.cc` 提供 `Sum`/`Mean`（FP32/FP16）与 `Max`/`Min`（10 种类型，浮点 PropagateNaN）。

`spe_cast_2d<int32_t/int64_t, bool>` 每个输出写一个字节，零写 `0`，非零写 `1`。输入输出的字节行距彼此独立。

## 数值稳定的 Softmax 和 LogSoftmax

`spe_log_softmax.cc` 提供 FP32 和 FP16 的 Softmax 与 LogSoftmax 标量实例。
两者均使用字节偏移，每个操作数有两个字节步长，内维连续，行距各自独立。参数 `(c,n)` 表示 `c` 个长度为 `n` 的独立分布。
NC 对 `[n,c]` 逐列归约，CN 对 `[c,n]` 逐行归约。
可选工作区容纳 `SoftmaxWorkspaceElements(nc,c,n)` 个 float。NC 预留 `c*(n+1)` 个，CN 预留 `n+8` 个。
标量路径不使用 NC 开头的 `c` 个槽和 CN 末尾的八个槽。工作区按 float 对齐且不与输入输出重叠。
当 `c == 1` 且两个行距均为 `sizeof(T)` 时，NC 按一行 CN 计算，仍保留第一个工作区槽。

Softmax 暂存减去最大值后的指数结果，LogSoftmax 暂存中心化的 logits。
最大值、求和与对数使用 double 运算，最终转换输出前以 FP32 暂存。
LogSoftmax 直接从中心化 logits 计算，即使 FP16 概率下溢，也能保留有限的对数概率。空调用不访问任何缓冲区。
参见 [Softmax 约定](../okf-helper/references/nn.md#spe_softmax_nc--spe_softmax_cn) 和 [LogSoftmax 约定](../okf-helper/references/nn.md#spe_log_softmax_nc--spe_log_softmax_cn)。

## LayerNorm 工作区

`spe_layernorm_nc<float/_spe_fp16_>` 末尾预留 `void *workspace`，目前未使用，允许为空。
`spe_layernorm_quantize_nc<int8_t>` 使用调用方提供的 3*C 个 half 的工作区完成 S8 → FP16 → S8。
data[C] 跨行复用，gamma[C] 和 beta[C] 存放每次调用只转换一次的 FP16 仿射参数。
已有 FP16 LayerNorm 保留 FP32 统计量，不分配堆内存。
输入输出使用独立的字节行步长、通道步长和逐张量编码，gamma/beta 保持紧密存储的 FP32。分配、别名及舍入约定见 OKF LayerNorm 条目。
新增量化路径尚未执行测试。

`spe_dequantize_2d<int8_t,_spe_fp16_>` 使用 FP32 缩放系数和独立的字节行距，直接写入 FP16，无需 FP32 中间张量或 Cast。

## ConvTranspose 与打包

- `spe_conv2d_expand_mmt4d_pack_weight<Panel<int8_t, NB, KB, false>>` 导出 NB16/KB8 和 NB32/KB16。
  两者在打包前都将 OIHW 的通道和宽度补零扩展至所需的 C4 归约形式，沿用原有填充和尾部约定。
- `spe_conv2d_mmt4d_pack_weight` 也导出 K1 的 NB16/KB8 组合。
  FP32、FP16 使用转置的内部块，INT8 使用普通内部块。三者共用分组 OIHW 到 KH/KW/IC 的参考实现，各组 N/K 尾部分别填充。
  选择产物时严格校验已导出的组合。本机预处理这些权重时不会选择 AI 核内核。
- FP32 的 `(NB,KB,perm_inner)=(1,1,false)` 组合为 Default 单输出逐元素归约保留输入通道顺序。
  预处理权重仍放在外部持有的持久缓冲区中。此组合不对外提供 NB1 矩阵计算内核，也不改变 TileCompiler 的矩阵选择。

- `spe_col2im_2d_nc<in_type,out_type,...>` 覆盖 K2S2、K3S3、K4S4、K8S8、K1X4S1X1 和 K1X8S1X8。
  `spe_col2im_2d_nc_common<in_type,out_type>` 覆盖运行时几何参数和膨胀率。
  两者均只支持 F16/F16、F16/F32、F32/F32 和 I32/I32，源与累加器的间距独立且以元素计。
  F16/F16 按顺序对每次累加舍入，F16/F32 保留 FP32 累加，I32/I32 全程不经浮点转换，且每个部分和都必须在有符号 I32 范围内。
- `spe_conv2d_transpose_mmt4d_pack_weight<Panel<T, 32, 8, perm_inner>>` 直接读取分组 IOHW，分别填充每个卷积核位置和通道块，支持两种内部顺序。
- `spe_conv2d_transpose_finalize<T>` 支持可选的 FP32 偏置、裁剪和一次输出类型转换，也处理仅含偏置的像素及带行距的输出。

- `spe_conv2d_transpose_mmt4d_pack_weight<Panel<int8_t, 32, 16, false>>` 将分组 IOHW 打包，各尾部独立对称补零。RVV 使用跨步字节加载。
- 非模板函数 `spe_conv2d_transpose_finalize_quantize` 有九个参数，依次为 I32 累加器、可选的 F32 归一化偏置、F32 缩放系数、I8 输出、输出大小、累加器和输出的元素间距、有效通道数及 I8 输出零点。
  F32 乘加分开执行，先按 RNE 舍入，再加整数零点，最后安全饱和到 I8。输出空洞只做一次最终处理。
  RVV 使用 I32 向量加法、F32 向量乘加和动态 VL 下的显式 RNE 转换。

特征打包使用公开的 `spekernel::spe_pack`。spine-kernel 中 2/4 字节的 8×8 RVV 实例支持动态 VL 和跨步 K 视图。
矩阵计算使用公开的 FP16 `spe_mmt4d`（16×32×8）或 FP32 `spe_mmt4d_transb`（8×32×8），col 数据类型与之匹配，可回退到公开标量实现。
原生 INT8 使用公开的 `spe_mmt4d_quantize` I8/I8/I32 m16n32k16/NONE，对每个卷积核位置做列校正，再执行 I32 col2im 和一次最终处理。
公开的 16×16 字节特征打包接收以输入零点填满的整行 Kp。
参见 [OKF 约定](../okf-helper/references/convtranspose.md)。

现有双类型 `spe_quantize_2d<I,O>` 按逐张量规则先乘 f32 倒数，再按最近偶数舍入、加整数零点并饱和。
对于奇数零点的中点值，这与旧公开 Q 的运算顺序不同。原六种实例和字节间距不变。i32 输出在饱和前扩宽零点平移运算。
详见 pointwise_2d 的 OKF 参考。
独立重载 `spe_quantize_2d<I,O,Division>` 新增 F32/F16 输入、I8/U8 输出和 F32/F16 除法的全部八种组合。
两个操作数和商均按 Division 类型舍入，再执行整数 RNE、加零点和饱和。显式 F32 同样执行实际除法。
十参数的字节间距 ABI 相同，旧双模板参数符号仍可供 TileCompiler 生成的调用使用。

## Gather 条带

`spe_gather.cc` 提供 1/2/4/8 字节不透明数据与 INT32/INT64 索引的八种组合。
按带符号元素步长复制一条输出，在范围检查后归一化负索引，允许存储未对齐。调用方保证访问区间有效且可表示，并保证输出写入互不重叠。计数为零时不访问指针。
内部不划分线程，也不使用临时空间。目标不支持 RVV 时选用标量实现。RVV 实现按相同语义复制字节。
两者都将单位步长、索引不变的条带合并为一次带检查的复制，其余情况保留逐元素循环。公开的计数单位仍为元素。
`spacemit_ep_test_spine_kernel_ext`（`--gtest_filter='*Gather*'`）覆盖内核语义和精确的产物选择。
参见 [Gather ABI](../okf-helper/references/gather.md)。

## Where 数据块

`spe_where_1d` 依据单字节条件选择 1/2/4/8 字节的不透明元素。每个输入在块内保持不变或每次前进一个元素。
常量条件选择一次连续复制或重复填充一个元素，变化的条件逐元素选择来源。标量和 RVV 实例共用输出对齐与别名约定。
参见 [Where ABI](../okf-helper/references/where.md)。

- `spe_direct_conv2d_pack_weight` 导出 K1 的 INT8 NB16/KB8，以及 INT8 NB32/KB16 和 FP16 NB32/KB8。
  每种组合都将 KH/KW 保留在各通道块内，分别填充组内 N/K 尾部。
- `spe_direct_conv2d_pack` 对 INT8 M8K8、INT8 M16K16 及 FP16 M16K8 使用分类型的标量打包和滑移。
  所有空间或通道尾部都使用调用方的标量填充值，包括图像外的完整块。
  参见 [Direct 特征打包约定](../okf-helper/references/nn.md#spe_direct_conv2d_pack)。

为兼容 Default，二维标量实例包含 FP32/FP16 Celu 和 UINT8 到 FP16 的 Dequantize。
Celu 复用已有标量公式，U8 DQ 使用 FP32 缩放系数及运算，最后窄化一次。U8 DQ 在 RVV 目标上仍使用标量实现。Celu 的 RVV 路径在 alpha 非正或非有限时回退到标量实现。
精确选择规则见 pointwise_2d 的 OKF 参考。

## 稠密 K 分块累加、单次尾处理与融合 Im2col 切片打包

- `spe_dense_kchunk.cc` 采用 `PackedPtr` 接口为 `spe_mmt4d_kchunk_acc`、`spe_direct_conv2d_kchunk_acc`（3×3 s1）、`spe_dense_epilogue_finalize`（显式可选 `out_rhs` 残差输入与精简生产后处理集：浮点 `NONE`/`ADD_BIAS`/`ADD_BIAS_MINMAXCLIP`/`HP_ADD_BIAS_MINMAXCLIP`，INT8 `REQUANT`/`DEQUANT` 及诊断 `NONE`→INT32；当 `out_rhs != nullptr` 时在 `ADD_BIAS_MINMAXCLIP`/`HP_ADD_BIAS_MINMAXCLIP`/`REQUANT`/`DEQUANT` 上执行原地或非原地残差加）和 `spe_im2col_pack_kslice_2d` 提供通用行优先标量参考实现。
- `spacemit_ep_test_spine_kernel_ext`（`SpeDenseKChunkTest.*`）直接校验标量、RVV 与 IME2 实例的语义一致性和产物选择器。详见 [OKF 稠密 K 分块内核](../okf-helper/references/nn.md#dense-k-blocking-and-split-k-kernels)。
- `spe_flash_attention.cc` 为 TCM 常驻分块 FP16 FlashAttention 提供标量参考实现：`spe_flash_online_softmax_f16`（支持可选 FP16 `qk_scale` 融合，原地输出未归一化概率并补零填充列，更新 running rowmax/rowsum 与 rescale 因子）、`spe_flash_pack_v_f16`（`PackedPtr` V 矩阵打包），以及面向 `TileLayout<R<2>, C<4>, R<8>, C<8>>` 与 `Tile2D<16, 32>` 两种 `16×32` 累加器布局的 `spe_flash_pv_acc`（融合逐行缩放与 PV K 分块累加）、`spe_flash_acc_rescale_f32` 与 `spe_flash_acc_finalize_f16`。详见 [OKF FlashAttention 微内核](../okf-helper/references/nn.md#flash-attention-micro-kernels)。

- `spe_poolnd_nc.cc` 对紧凑排列的有效采样点执行与秩无关的最大池化（F32/F16/I8）、平均池化（F32/F16）和量化平均池化（I8）。
  调用方提供几何参数及按声明填充显式确定的除数。INT8 使用校正后的 I64 累加和不受舍入模式影响的私有最终 RNE 函数，已有量化辅助函数不变。
  不分配内存、不用临时空间、不保留采样点存储。平均池化的空窗口输出实数零，浮点最大值以负无穷初始化。准确 ABI 见 OKF 的 nn.md。

## 空间 Resize

`spe_resize1d.cc` 通过长度为 1 的 H 轴复用二维 ABI。
`spe_resize3d.cc` 增加最近邻和三线性采样，使用元素间距、全局坐标及显式输入视图。
FP32、FP16 和 INT8 在两种坐标模式及两种最近邻模式下都有显式 NB32 实例。原有二维 ABI 不变。
参见[完整约定](../okf-helper/references/resize.md)。

`spe_norm_nc.cc` 通过统一的类型化逐行引擎和 `spe_kernel_ext_common_inner.h` 中的策略特化保留 `spe_layernorm_nc`、`spe_rms_norm_nc`、`spe_simplified_layer_norm_nc`、`spe_skip_simplified_layer_norm_nc`、`spe_instance_norm_nc` 和 `spe_group_norm_nc` 浮点公开入口。
RMS 先窄化归一化结果再做仿射变换。Simplified/Skip 保留 FP32 中间值，Instance 采用两遍中心化方差。
Group 一次遍历输入累加两个矩，保留 opset 18/20 或 21 的原点矩舍入语义。
LayerNorm 保留 FMA 平方累加、double 方差运算及 C=1 的 FP32 特例。
仅 Simplified/Skip 提供可选统计量，仅 Skip 接受残差操作数和输出。入口不含工作区或 Q/DQ，转换与暂存由 Default 派发层负责。
参见[归一化约定](../okf-helper/references/normalization.md)。


## 使用紧凑仿射参数的空间归一化

`spe_norm_spatial.cc` 新增 `spe_instance_norm_spatial<T>` 和 `spe_group_norm_spatial<T,input_precision,group_affine>`，支持具有独立 X/Y 间距的 F32/F16 正字节步长 `[S,C]` 视图。
仿射参数按 C/G 紧凑排列，经检查的 `SpatialNormWorkspaceElements(C)` 约定每次调用预留两个长度为 C 的 FP32 数组。
内核不分配内存，不执行 Q/DQ。Instance 保留中心化方差，Group 保留原点矩、除法及各版本的窄化行为。已有 NC ABI 不变，共用内部仿射和输出策略。
标量遍历定义区域归属、紧凑仿射索引、字节视图检查及中间值精确窄化的参考语义。独立的朴素参考测试覆盖两种矩阵方向及填充保护。
参见[空间 API 约定](../okf-helper/references/normalization.md#compact-affine-spatial-entries)。

## INT8 MV

`spe_mv_v2<Panel<const Lhs, 1, 1>, Panel<const Rhs, NB, KB, perm_inner>, Out, Epilogue>` 分别用前两个模板实参指定向量和权重视图。两者元素类型必须相同，向量只支持只读 1×1 布局。Out 指定输出类型。
本组实例使用 INT8 向量和 INT8 权重，`perm_inner=false`。向量和输出长度分别为 K、M。
行主序权重为 `[M,K]`（1×1）。分块权重为 `[ceil(M/NB),ceil(K/KB),NB,KB]`，
支持 16×8、32×16 和历史 32×8 布局。后端不可用时使用相同布局的 Scalar 实现。

每次调用使用一组连续的 FP32 通道参数，调用方将通道指针移至第一个输出。
Scalar 对每个输出通道直接用 INT64 累加点积，随即加上可选的 `MMT4D.rows_sum[0]` 和 `MMT4D.cols_sum[j]`。
之后乘 `ReQuantAndDeQuant.scale[j]` 并加可选 FP32 偏置。非空的显式偏置优先于 `AddBias.bias`。
- REQUANT（140）先舍入到最近偶数，再加输出零点，按整数裁剪边界饱和后写入 INT8。
- DEQUANT（138）按实数边界裁剪，最后写入 FP16 或 FP32。该路径不加输出零点。

MV 不接受 HP 后处理。现有浮点 MV 保持相同的输入、权重、偏置和输出类型以及原有布局。
