# RVV 扩展内核

二维逐元素运算、归约、窗口计算和分 K 等 RVV 实例由 [spine-kernel](../../thirdparty/spine-kernel/doc/operators/INDEX.md) 提供。EP 根据目标能力和可用实例选择 RVV 或标量实现，并保留 LogSoftmax 等专用扩展。

在采用 GNU ELF 的 Linux RISC-V 构建中，SPE 归档库代码段单独对齐，排在扩展代码段之后。
共享的 16 KiB 虚拟 PC 周期取自受支持 K1/K3 中最大的指令缓存容量与路数之比，详见 [INDEX.md](../okf-helper/references/INDEX.md) 的运行时打包约定。
该布局不保证物理缓存着色，也不固定扩展函数地址。

- `spe_colsum<int8_t,int32_t>` 跨打包的 K 块归约连续通道条带。校正值可能超出 i32 时，使用带检查的标量路径。激活零点为零时，将有效输出列填零。
- `spe_col_scale<float,float>` 对连续通道向量执行 f32 乘除。广播输入只计算一次组合缩放系数，再用向量存储填充输出。
- `spe_direct_conv2d_pack<Panel<int8_t, MB, KB>>` 在 VLENB32 上对 M8K8 和 M16K16 使用分类型的 RVV 打包和滑移。
  图像 H/W 间距以元素计，通道连续。纯填充行和开头完整 M 块采用 RVV 填充，标量填充值与打包内核相同。
  参见 [Direct 特征打包约定](../okf-helper/references/nn.md#spe_direct_conv2d_pack)。

- `spe_colsum_colscale_hp<int8_t,_spe_fp16_>` 对打包列做归约，分别执行 F32 运算，再将偏置和缩放系数窄化为 FP16。
  输出向量排除各组通道填充。校正值可能超出 I32 时使用带检查的标量路径。

- `spe_gather<element_bytes, Index>` 提供 1/2/4/8 字节不透明数据与 INT32/INT64 索引的八种组合。
  索引不变且数据与输出步长均为 1 时，计数循环一次复制一条连续数据，否则每轮复制一个元素。每块先检查索引再调用 RVV `spe_memcpy`。
  字节对齐、有符号步长和变化索引沿用原 ABI。负索引先检查范围，再以 int64 归一化。计数为零时不访问指针。内部不使用临时空间或多线程。
  输出与输入区间必须不重叠，各工作线程写入的输出元素也不能重叠。此处未给出实测性能结论。

- `spe_where_1d<ElementBytes>` 按单字节条件选择 1/2/4/8 字节的不透明元素。掩码与数据向量组共用 VLMAX。
  加载时采用 mask-undisturbed 策略保留已选 lane，每个向量只写一次输出。常量条件选择一次 RVV 字节复制或向量填充。
  尾部不足一块时按当前 VL 处理。参见 [Where ABI](../okf-helper/references/where.md)。

- `spe_softmax_nc<T>` 和 `spe_softmax_cn<T>` 支持 FP32 和 FP16。
  扩展 ABI 每个操作数有两个字节步长，内轴连续，`(c,n)` 表示 `c` 个长度为 `n` 的独立分布。
  NC 沿 `[n,c]` 的行维归约，CN 沿 `[c,n]` 的列维归约。两者都先减去归约最大值再求指数。FP16 CN 每八行一批归约最大值，其余行单独处理。
  工作区为空或张量布局未对齐时走标量路径。

- `spe_log_softmax_nc<T>` 和 `spe_log_softmax_cn<T>` 遵循相同的布局及字节步长规则。
  NC 对独立的 C 列向量化，使用 FP32 补偿求和及基于指数和尾数的对数计算。CN 沿 N 向量化，做 FP32 归约、double 向量和累加及标量对数计算。
  两者都用七次多项式计算指数。FP16 在运算前扩宽，仅在最终写回时窄化。NaN/Inf 分类与标量一致。有效基址或行距未对齐时选择标量路径。
  提供工作区时暂存中心化 FP32 logits，否则走流式路径。

两种算子均支持输入输出完全重合的原地执行。维度非正时不访问缓冲区。
`SoftmaxWorkspaceElements(nc,c,n)` 返回所需 float 元素数，工作区按 float 对齐且与输入输出不重叠。
NC 预留开头 `c` 个槽，随后放置 `[n,c]` 分块。CN 使用含 `n` 个元素的一行，另用八个槽存放 FP16 Softmax 行最大值。
当 `c == 1` 且两个行距均为 `sizeof(T)` 时，NC 按单行 CN 处理，仍保留含首个预留槽在内的 `n+1` 个 float。
`spacemit_ep_test_spine_kernel_ext`（`--gtest_filter='SoftmaxExtensionTest.*:LogSoftmaxTest.*:SoftmaxWorkspaceTest.*'`）直接验证这些边界。

- `spe_layernorm_nc<T>` 支持 f32/f16 跨步 NC 视图，所有偏移和步长都以字节计。
  成对的行共享 gamma/beta，按输入与输出各自的连续性选择单位步长或跨步向量访存。
  FP32 和及平方和沿用 spine-kernel NC 的矩法方差，C>1 时用 double 做减法和平方根倒数。
  FP16 在运算前扩宽，C=1 时遵循上游标量行为。无需临时空间，支持完全原地的视图。均值很大时可能发生消减误差。
  `spacemit_ep_test_spine_kernel_ext`（`--gtest_filter='SpeLayerNorm*'`）直接验证此约定。

- `spe_reduce.cc` 对全部 11 种数值类型实现 Sum、Avg、Max 和 Min。两种布局均接收 `c,n`，沿 N 归约。
  FP16 和 FP32 的 NC Sum、Avg 以两行分别初始化偶数和奇数 FP32 累加链。再有四行即可进入汇编循环。
  仅当还剩完整块时预加载下一对，使用能容纳当前条带的最小 LMUL。FP16 在加载后显式扩宽再独立相加。剩余行保留原合并顺序。
  CN 交错处理两个独立输出行，奇数尾行单独处理，最后的短条带保留部分和，水平求和前恢复初始 VL。
  NC 仅有一个连续列时（`c == 1`，输入行距等于元素大小），所有操作都走 CN 路径。普通 NC Avg 乘倒数，CN Avg 除以 N。
  整数 Avg 按需使用更宽的 lane 或精确的 128 位参考实现。
  同型 FP16/FP32 的 L2 使用 FP32 平方累加，FP16 乘积直接扩宽。NC 沿输出分片并按输入行顺序累加，CN 对连续归约轴分片，以有序水平求和延续前一段的部分和。
  每块最多 256 项，块间以 FP64 合并，最终转回 FP32 开方并按输出类型存储。
- `spe_reduce_quantize.cc` 处理 I8 Avg 和 Sum。
  NC 交替使用成对的加载寄存器，每个有符号 I16 lane 最多累加 256 个输入字节，两条累加链扩宽后合并。
  CN 每次处理两个输出行，每个 lane 同样最多 256 项，水平求和时扩宽。仅有一个连续列且可向量化的 NC 调用使用 CN 单行尾部路径。
  I32 总和只计入一次输入零点校正。内维不连续或不满足 `255*n <= INT32_MAX` 时沿用 I64 标量回退。I8 结果先按最近偶数舍入，再加输出零点。
  CN 钳位后显式执行 RNE 转换。参见[二维归约](../okf-helper/references/nn.md#extension-reductions)。
- `spe_pool2d_avg_quantize_nc` 支持 i8 NB32/NB128、NONE 和原有 MINMAXCLIP（实数域 ReLU）。
  实数零映射到输出零点。各通道共享有效采样点指针，按有效点数准备缩放和补偿。缺失采样点（包括填充）均视为实数零。
- `spe_pool2d_max_nc` 的 f32/f16/i8 共用逐行划分内部与边缘的逻辑。即使整宽调用两端有填充，有效连续列仍成对加载向量。缺行窗口走边缘路径。
  浮点归约从负无穷开始，比较时优先保留数值而忽略 NaN，+0 优先于 -0。空窗口和全 NaN 窗口也遵循这些规则。
- `spe_im2col_2d_nc` 的 int8 实现增加 1×1 s1/s2、3×3 s1/s2、5×5 s1/s2、7×7 s2 和 1×3/3×1/1×7/7×1 s1。
  字节复制合并连续窗口行区间和填充段，单列窗口复用纵向相邻窗口。分组通道保留逐像素向量复制。
- `spe_im2col_2d_nc_common` 为膨胀卷积及固定组合以外的几何参数提供 f32/f16/i8 运行时回退。根据运行时几何条件选择以下两种遍历方式。
  - **提取图像块**。当 `kh == sh`、`kw == sw`、膨胀率为 1、无填充、仅一组且分块位于平面内时，窗口正好铺满输入。
    内核按源数据顺序逐行访问采样点，源指针每次前进 `kw*group_channels` 个元素，避免每个输出像素反复访问 `kh` 个跨步行。
    在 K3 上，K 为 4/8/16/32 时实测速度为标量参考的 1.49～1.95 倍，优势随 K 增大（`doc/benchmark.md`、`spe_im2col_patch_*`）。
  - **其他情况**。当 `dw == 1` 且通道块按像素连续时，一次写完每个输出像素的一行采样点。
    内部像素用 `spe_memcpy`，边界像素连同填充段处理，也覆盖 `kw == 1`。其余情况每个采样点执行一次通道向量复制。越界输入行只需一次连续填充。
    窗口重叠或有填充时只能逐段复制，比参考实现逐段调用 `memcpy`（`spe_im2col_common_*`）慢约 10%。
    选择器按数据类型选择，无法按几何条件拆分，因此采用 RVV 的总体收益取决于模型。以 `K == S` 的起始层为主的模型能获益，只有膨胀卷积的模型约慢 10%。
    两种路径都不复用纵向行，因几何参数在运行时确定，区域缓存所需的临时空间无法通过现有 ABI 传递。

完整 API、导出集合及布局约定见 [OKF 神经网络内核](../okf-helper/references/nn.md)。RVV 复制、量化平均、最大值归约和产物单测覆盖这些导出项。

- `spe_conv2d_dw_nc<int8_t,NB,...,ADD_BIAS_MINMAXCLIP_REQUANT>` 为 3×3 s1/s2、5×5 s1/s2、7×7 s1 和 3×3 s1 d2 导出 NB32/NB64。
  在整个空间分块内复用预处理的通道缩放系数、colsum 和 f32 偏置。
  水平膨胀率为 1 的 3×3/5×5 内部区域在四个相邻输出间共享输入列并集和权重，需检查的边缘保留双输出或单输出。
  有符号输入与权重先扩宽到 i16，再做扩宽乘加并精确累加到 i32。可选填充向量、整数裁剪边界、奇数输出宽度及通道尾部遵循标量约定。
  调用方提供的校正值过大时回退到标量 i64 累加。量化实现与浮点 DW 分开派发，共用行表 ABI。

- 浮点 `spe_conv2d_dw_nc` 为相同六种几何配置导出 NB16/NB32/NB64/NB128（受 LMUL=2 容量限制）。
  按有效通道容量选择 f32 m1/m2/m4 累加，fp16 输入扩宽后使用相同的累加器；入口检测可选填充向量是否全零以跳过零填充乘加，并在每输出行压缩非空行指针且将非零空行填充贡献折叠到行初始值，使上下边界行仍可在有效中段走多输出快路径。
  - 单位步长与单位膨胀（3×3、5×5、7×7 s1 d1）：完全有效的 FP32 3×3 M1 保留权重驻留 8 输出快路径；其余场景统一走水平滑窗路径，密集中段采用零溢出内联汇编寄存器环滑窗与权重双缓冲（`F32M1`/`F16Mf2M1`/`F16M1M2` 并发 8 输出、`F32M2`/`F16M2M4` 并发 4 输出，无越界预读）配 4/2/1 尾部，左右边界与窄宽采用共享权重的多输出边缘块（8/4/3/2/1 列）。
  - 非单位步长或膨胀几何（3×3 s2、5×5 s2、3×3 s1 d2）：沿用对应 8/4/2 个空间输出的多输出块，对含空行的混合路径同样在密集中段复用压缩有效行块。
  量化 DW 的有效通道超过 m1 容量时使用 m2，否则用 m1，与 NB 无关。打包后采样点的步长始终为 NB。

- `spe_conv2d_dw_nc_common<T,NB,epilogue>` 针对 fp32/fp16 `ADD_BIAS_MINMAXCLIP` 和 int8 `ADD_BIAS_MINMAXCLIP_REQUANT`，在运行时指定 `(kh, kw, sh, sw, dh, dw)` 时导出 NB16/NB32/NB64/NB128（受 LMUL=2 容量限制）。
  浮点实现在入口检测可选填充向量是否全零，跳过零填充采样点的无效乘加，并按运行时几何分流三条路径：
  - **横向条形（`kh == 1 && sw == 1 && dw == 1`）**：完整内部区间采用编译期展开的寄存器环形滑窗（`F32M1/F16Mf2M1/F16M1M2` 并发 8 列，`F32M2/F16M2M4` 并发 4 列，逐次轮转仅加载 1 个新输入且不越界预读）；左右边界及窄图（`ow < kw`）采用 8/4 列共享权重边缘块消除单列串行延迟。
  - **纵向条形（`kw == 1 && kh <= 64`）**：每输出行预先压缩非空 `(row_ptr, weight_ptr)` 对，消除块内空行判断与单次 `kwi` 循环，并将并发列块放宽至 16/8/4 列（`F32M1/F16Mf2M1` 16 列、`F32M2/F16M1M2` 8 列、`F16M2M4` 4 列）。
  - **其他通用几何（及量化路径）**：将每个输出行划分为若干有效采样点集合不变的连续列段，每段只在循环外计算一次空行和越界填充的贡献，然后运行无需边界检查的多输出 RVV 块（float/fp16 为 8/4/2/1，int8 为 4/2/1）。
- `spe_conv2d_gdw_nc<T,NB,mult,epilogue>` 面向通道倍增 `mult ∈ {2, 4}` 的分组 depthwise 卷积，复用 20 参运行时几何行表 ABI，导出 FP32 `NB ∈ {16, 32}` 与 FP16/INT8 `NB ∈ {16, 32, 64}`（共 16 个 RVV 实例，受 `GdwChannelCapacity` 限制）。
  - **零寄存器溢出 L1 栈解交错**：在通道条带循环入口一次性将当前条带的交错 `bias`（及 INT8 `scale`）解交错写入对齐栈缓冲 `[mult][nb]`，避免在最内层循环中反复使用跨步加载，确保 `M=4, LMUL=2` 时活跃向量寄存器不溢出。INT8 `cols_sum` 已由 `pd_op.col_sum("nc_kh_kw_m_nb")` 以 `[mult, nb]` 连续排布提供。
  - **多输出空间计算与交错写回**：每个输入向量加载一次，连续乘加 `mult` 组连续打包权重 `[m, nb]`，写回前完成偏置/裁剪/再量化，再用 `vsseg2e` / `vsseg4e` 一次交错写回 `[cc*mult + m]` 输出像素。
  - **几何快路径**：对常见稠密内部区间（如 `7×7 s=2` 与 `3×3 s=1/2`）提供复用输入加载的多输出内部快路径，其余几何及边界位置按有效水平采样区间不变的连续段分解执行，并跳过全零填充项。INT8 路径在 `cols_sum` 超出安全累加边界时回退到标量 i64 累加。

## 二维逐元素算子族

各二维逐元素算子族分别实现迁移后的 RVV 运算，使用字节偏移和独立的字节行距。二元算子支持两个轴上的广播。
具体实例、编码顺序、别名及兼容约束见[完整 OKF 约定](../okf-helper/references/pointwise_2d.md)。

同型 FP16/FP32 的 `ModTrunc` 将两个输入的幅值放入 FP32 向量。除法显式向零舍入，避免把略小于整数的商向上舍入。
小于 2²³ 的商截去小数部分，更大的 FP32 商本身已经是整数。每轮用融合乘减计算余量，避免先舍入乘积。
只要余量仍不小于原除数，就继续处理该元素。其他元素保持原值，最后恢复被除数的符号，包括负零。

FP32 极大比值可能使除法溢出。若两个正数的位模式之差超过 `101 << 23`，先将除数乘 2¹⁰⁰，
最多执行两次。放大后的除数不超过当前余量，且仍是原除数的整数倍。FP16 扩宽后的最大比值小于 2⁴⁰，无需缩放。
设当前除数为 d，截断商的整数步长为 2ᵏ，最小步长为 1。融合乘减后的余量小于 d·2ᵏ，
并且是 `ulp(d)·2ᵏ` 的整数倍，因此可以用 FP32 精确表示。特别大的商可能需要多轮，成本取决于同批输入的指数差。
除零和非有限输入的处理见[二维逐元素内核约定](../okf-helper/references/pointwise_2d.md)。

同型 INT32 和 INT64 的 `spe_binary_2d` 用 `vadd`、`vsub`、`vmul`、`vdiv` 计算。
右侧为标量时使用向量与标量指令。左侧为标量时，加法和乘法可交换操作数，减法用 `vrsub.vx`，
除法将被除数从整数寄存器广播到向量，再按原顺序执行 `vdiv.vv`，避免 K3 上的零步长向量加载。
整数除法和取模共用除数预检，广播输入只检查实际存在的行和列。整数 POW、MUL_ADD 保持标量路径。

`Floor`、`Ceil` 与 `Round` 共用行循环，分别用 RDN、RUP 和 RNE 将 FP32 值转换为整数，再转回浮点并恢复输入符号。
FP16 输入先扩宽到 FP32。绝对值不小于 2²³ 的有限数已经是整数，与无穷、NaN 一同跳过整数转换。
取整方向由操作指定，调用结束时保留原浮点舍入模式。

`Softsign` 计算 `x / (1 + |x|)`。FP32 输入扩宽到 FP64，使 2²⁴ 附近的分母加法保留个位。
FP16 输入扩宽到 FP32，仅分母加法使用 RUP，确保非零输入的分母大于 1。
例如，最小正 FP16 次正规数为 2⁻²⁴，若分母舍入到 1，向零舍入的商就会错误地保留原值。
除法和窄化写回使用调用方的舍入模式。

`Softplus`、`Log1p`、`Expm1` 的 FP16 和 FP32 实例共用 FP32 行内计算。
`Expm1` 将输入分解为 `n·ln(2) + r`，用多项式计算 `expm1(r)`，在零附近直接保留小量。
`Log1p` 用 `1+x` 选择指数 n，再从原始 x 计算 `2⁻ⁿ·x + (2⁻ⁿ−1)`，避免小输入在加一时丢失。
`Softplus` 复用两者的区间缩减和多项式，计算 `max(x,0) + log1p(exp(-|x|))`。指数分两次缩放，防止负尾过早下溢。
写回 FP16 前，三个算子都使用下文 `POW` 的舍入中点检查，保护范围为平移后 FP32 值的 2 ULP。
向量存储跳过需要修正的元素，随后用原标量内核逐个求值，允许完全原地更新。

`Celu` 的有限正参数路径复用 `Expm1` 的指数缩减，正半轴直接返回输入。负半轴计算 `alpha · expm1(x/alpha)`。
当负输入除以 alpha 后的值大于 −2⁻²⁴ 时，沿用双精度标量公式，保留小量相消及比值下溢到负零时的原有行为。
非正或非有限 alpha 触发整块标量回退。

`Tan` 将绝对值不超过 2³¹ 的有限输入扩宽为 FP64，以最接近 `2x/π` 的整数 n 为象限编号，
用两次融合乘加减去 `n·π/2` 的高位和低位。对剩余角 r 用奇多项式求正切，只有奇数象限求负倒数。
超出范围的输入沿用标量角度缩减。

`Sinh` 和 `Cosh` 共用 `h = exp(|x|)/2`，分别用 `h − 0.25/h` 和 `h + 0.25/h` 求幅值。
指数缩放先构造 `2^(n−2)`，乘完再加倍，使 `exp(|x|)` 溢出而最终结果仍有限的输入可以正常计算。
`Sinh` 在 `|x| ≤ 1` 时改用保留线性项的奇多项式，最后恢复符号。

这四个运算的 FP16 结果都按 2 ULP 的保护范围检查舍入中点。向量写回跳过待标量重算的元素，以支持原地更新。

独立 `Erf` 的 FP16 与 FP32 版本共用 FP32 计算。令 `a = |x|`，当 `a < 1` 时用 `a + a·P(a²)` 保留小量，
当 `1 ≤ a ≤ 4` 时用 `1 − Q(a − 2)` 近似，其中 Q 拟合余误差函数。输入幅值超过 4 时按 4 计算，最后恢复符号。

FP16 `POW` 将非零有限底数的幅值分解为 `2ⁿ·(1+r)`，使尾数位于 `[√0.5, √2)`，在 FP32 域计算 `exp2(y·log2(|x|))`。
底数为零时按指数符号选择幅值，仅奇整数次幂保留负零的符号。右侧按列广播且指数为 2 时复用 FP16 向量乘法。
非有限输入和舍入中点附近的元素由 `powf` 单独计算。中点检查先将次正规结果平移到 FP16 最小正规数所在的指数区间，
再检查将被丢弃的 13 位是否落在 `0x1000 ± 64` 内。向量写回跳过这些元素，保证输出与未广播输入完整重合时仍能读取原值。

`spe_cast_2d<int32_t/int64_t, bool>` 用全位宽 RVV 非零比较，存储字节值 `0` 或 `1`。各行使用各自的字节间距，最后一次向量存储只写有效 lane。

量化 `Abs`、`Erf` 的 INT8 和 UINT8 同型实例用 RVV 生成 256 个输出码，每次调用建表一次。
有符号输入仅在建表时做符号扩展，查表时两种类型均以原始字节为索引。
`vlenb >= 128` 时使用 e8/m2，`32 <= vlenb < 128` 时使用 e8/m8。
先加载完整表，再以各行实际有效长度执行 `vrgather.vv`，尾部仍可索引第 255 项。支持独立字节行距和完全原地更新。

`Abs` 在 FP64 域解码。`Erf` 复用独立 FP32 Erf 多项式。解码幅值达到 4 时，按符号取精确舍入后的 ±1。
未饱和时，误差函数值除以输出尺度的幅值至多约 256。为防止浮点近似使量化结果跨过半整数，
在距半整数不超过 2⁻¹⁰ 个码值的区间内，使用标量 `erff` 重算对应表项。
两个操作都在双精度除法后加输出零点，再按 FP32 取整。回退条件见[二维逐元素约定](../okf-helper/references/pointwise_2d.md)。

有符号 INT8 Swish 在整个二维矩形上共享寄存器表，仍要求精度模式 1 且 `vlenb == 128`。
除已有的 512 列路径外，短行在所有行合计至少需要八次普通 e8/m1 算术向量迭代时也使用查表。行数阈值用除法计算以免维度相乘溢出。
依据 K3 实测性能转折点，较小矩形沿用算术路径。编码、算术、独立字节行距及完全原地执行语义不变。

有符号 INT8 Add 在形状相同、无广播、`vlenb == 128`、e8/m2 至少能容纳两行（`columns <= vlenb`）且定点 Shift 在 `[0,31]` 内时批量处理行。
该向量宽度门槛依据多核实测转折点确定，较小 VLEN 的工作线程沿用原路径。
先按逻辑行加载并通过寄存器滑移打包两批输入，再写任何输出，保持完全别名和独立行距中的间隙，无需 TCM 或索引访存。
末尾单行及不符合条件的调用沿用原算术循环，保留当前工作线程的 VXRM 模式。
`asm/` 下的查表实现仍受精度模式与 VLEN 限制。
有符号 INT8 再量化先精确减去输入零点，所有行使用相同的 FP16 融合乘加，分块和行数不影响舍入。更新核心库后，舍入边界处的输出可能与原 FP32 路径不同。
LUT 跨行保留。u8 再量化与二元浮点回退覆盖所有 VL 迭代，遵守 PReLU 斜率偏移。
混合数据类型 MUL vv 和量化 PReLU sv 的主库标量回退见相关说明。
`spe_binary_2d` 新增同类型 FP32/FP16 的 `GegluErf`、`GegluTanh` 与 `Swiglu` 零溢出 2D RVV 内联汇编实例（仅 `vv` 同形，拒绝广播）：常量表放 `.rodata` 且在 2D 外层行循环之前一次性加载；FP32 `GegluErf` 使用 `e32m4`（8 组满载、无常量预广播），FP32 `GegluTanh` 使用 `e32m2`、GeGLU FP16 均使用 `e16m1` 扩宽至 `e32m2` 并在外层行循环前预广播多项式常量，`Swiglu` FP32/FP16 分别使用 `e32m4` 与 `e16m2` 扩宽至 `e32m4`（11 个 `SpeSigmoidConstants` 常量全部常驻 `ft0..ft10`），均在 FP32 域完成激活与门控乘法后仅窄化写回一次；`GegluTanh` 先算 `0.5 * (1 + tanh(t))` 再乘 `x` 避免 FP32 大值提前溢出，仅对 Padé 自变量钳位至 `[-9, 9]`，不对最终输出截断；`Swiglu` FP16 直接使用 `vfncvt` 窄化以保留 `NaN`/`±Inf`。
此外，`spe_unary_2d` 新增 `Round`/`Mish`/`ThresholdedRelu`（FP32/FP16）与 `Sign`/`Shrink`（10 种类型）的 RVV 向量实现（`Round` 显式使用 `__RISCV_FRM_RNE`，`Mish` 使用单次 `exp(-|x|)` 有理形式）；`spe_binary_2d` 新增 8 种整数 `ModFloor`/`ModTrunc`（前置向量零除数检测与 `vrem`/`vremu`）；`spe_bitwise_binary_2d` 新增 4 种无符号整数 `ShiftLeft`/`ShiftRight`（区分 `vv`/`vx`/`xv` 且对 `shift >= bitwidth` 掩码归零）；新增 `spe_nary_2d.cc` 提供 `Sum`/`Mean`（FP32/FP16，FP16 扩宽 FP32 累加）与 `Max`/`Min`（10 种类型，浮点通过 `vmfne` 显式 PropagateNaN）。

s8 到 f32 的二维反量化仅在输入行紧密排列、输出行有额外间距且运行时向量容量可跨至少两行复用时批量处理。
一个寄存器组保存整批转换结果，另一组逐行提取，保留字节行距和原数值运算顺序。不符合条件的几何配置及单行尾部沿用逐行循环，无需新增产物或临时内存。
详见 OKF 二维逐元素算子约定。

## LayerNorm 工作区

`spe_layernorm_nc<float/_spe_fp16_>` 末尾预留 `void *workspace`，目前未使用，允许为空。
`spe_layernorm_quantize_nc<int8_t>` 用调用方提供的 3*C 个 half 的工作区完成 S8 → FP16 → S8。
data[C] 跨行复用，gamma[C] 和 beta[C] 存放每次调用只转换一次的 FP16 仿射参数。
RVV 将 DQ 与 FP32 矩累加融合，将仿射变换与 Q 融合，共遍历通道两次，无需逐行单独调用 LN。两处 FP16 舍入边界和有序归约均保留。
排除仿射参数和外部 S8 访问后，数据行的工作区流量从 10*C 降至 4*C 字节，实际加速比需另行测量。
输入输出的字节行步长和通道步长彼此独立，各有单位步长特化，使用逐张量编码。gamma/beta 仍为紧密排列的 FP32。无需堆分配。
分配、别名及舍入约定见 OKF LayerNorm 条目。新增量化路径尚未执行测试。

`spe_dequantize_2d<T,_spe_fp16_>` 支持 `int8_t` 和 `uint8_t`，分别按有符号和无符号扩展后减去零点。两者均使用 FP32 缩放系数和独立的字节行距，直接写入 FP16，无需 FP32 中间张量或 Cast。

## DeformConv 采样打包

[`spe_deform_im2col_pack_2d`](../okf-helper/references/nn.md#spe_deform_im2col_pack_2d)
在通道数是 8 的倍数时沿 C 用运行时 VL 连续加载。向量以 FP32 累加，按 KB=8 分段索引写入 A。
每段以当前采样点和通道片段为基址，16 位索引只表示该向量内部的字节偏移。
通道不对齐时使用 scalar 实现。

## ConvTranspose 与打包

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

浮点扩展入口在 VLEN 256 和 1024 下都用动态 VL 执行向量运算，RVV 符号内无标量数据回退。
水平方向有多个采样点时，col2im 将目标类型向量保存在寄存器中。其他布局先裁剪源区间，再沿通道向量累加。权重打包使用跨步向量加载及写零。
此前 F16/F32 和 F32/F32 的 QEMU 测试已验证两种向量长度，尚未覆盖新增的 F16/F16。硬件计时需单独验证。

现有双类型 `spe_quantize_2d<I,O>` 按逐张量规则先乘 f32 倒数，再按最近偶数舍入、加整数零点并饱和。
对于奇数零点的中点值，这与旧公开 Q 的运算顺序不同。原六种实例和字节间距不变。i32 输出在饱和前扩宽零点平移运算。
详见 pointwise_2d 的 OKF 参考。
独立重载 `spe_quantize_2d<I,O,Division>` 新增 F32/F16 输入、I8/U8 输出和 F32/F16 除法的全部八种组合。
两个操作数和商均按 Division 类型舍入，再执行整数 RNE、加零点和饱和。显式 F32 同样执行实际除法。
十参数的字节间距 ABI 相同，旧双模板参数符号仍可供 TileCompiler 生成的调用使用。

### 打包的 MV

`spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, nb, 8, true>, T, epilogue>` 使用 `[nc,kc,kb,nb]` 权重。FP32 取 NB=16，FP16 取 NB=32。
沿 N 向量化，广播每个有效 K 上的输入，以 FP32 累加 FP16 乘积。输入、偏置和输出均无需填充。权重在共享初始化阶段打包，内核不重排也不持有权重。
行主序使用 `spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, 1, 1, false>, T, epilogue>`。
所有架构均使用这个五参数模板，内层为 K 的权重仍由 IME2 或标量实现处理，并使用 `perm_inner=false`。
完整约定见 `doc/okf-helper/references/nn.md`。

- `spe_poolnd_nc.cc` 对 ND 有效采样点执行池化，ABI 及数据类型与标量实现一致。通道向量归约使用动态 VL。
  F16 平均池化扩宽到 F32，INT8 平均池化扩宽到 I64，最后显式执行 RNE 转换。调用方提供有效指针和考虑声明填充的除数。
  内核不分配存储，也不改动工作线程的 fenv。无需几何参数组合、NB 模板或 IME，不替换既有二维快速路径。交叉编译与硬件验证需分别提供证据。

- `spe_pool2d_avg_nc<_spe_fp16_,32,3,3,1,1,1,1,EPI>` 对内部区域合并加载八个输出所需的数据，从 f16mf2 扩宽到 f32m1。
  18 个活跃的 m1 组分别保存八个有序和及十个输入列。沿通道分段以支持较短的 VLEN，避免同时使用八组 m2 输出累加器造成寄存器溢出。
  保留 FP32 采样点顺序、除法和最终一次半精度转换。原 FP16、FP32 ReLU 实例都用有序比较与合并，保留 NaN 和负零，不接受任意 Clip 边界。
  需检查的填充以及计入或排除填充的除数仍走原路径。

有符号 INT8 Sigmoid 及其查表路径均采用 F32 Sigmoid 的范围缩减方式，在整数舍入前做两次倒数校正，使 Default 融合逐元素 QDQ 后仍符合显式 DQ/Sigmoid/Q 的码值边界。
逐元素内核测试以该显式流水线为参考，遍历全部 INT8 输入，并覆盖有符号编码偏移、带间距的行和向量及查表尾部。

## 空间 Resize

`spe_resize1d.cc` 通过长度为 1 的 H 轴复用二维 ABI。
`spe_resize3d.cc` 增加最近邻和三线性采样，使用元素间距、全局坐标及显式输入视图。
FP32/FP16 线性插值和三种类型的最近邻采样使用 RVV，INT8 线性插值仍走标量路径。原二维 ABI 不变。
参见[完整约定](../okf-helper/references/resize.md)。

`spe_unary_2d` 中的 RSqrt 使用 FP32 向量平方根及倒数。FP16 输入先扩宽，最终只窄化一次。旧公开接口未经迭代修正的七位估算精度无法满足 Default QDQ 桥接要求。

`spe_norm_nc.cc` 通过类型化的逐行引擎保留 `spe_layernorm_nc`、`spe_rms_norm_nc`、`spe_simplified_layer_norm_nc`、`spe_skip_simplified_layer_norm_nc`、`spe_instance_norm_nc` 和 `spe_group_norm_nc` 公开入口，使用字节行距、通道间距以及运行时 VL。
`spe_normalization_rvv_utils.h` 负责通道加载、存储、归约和显式窄化。
`spe_kernel_ext_common_inner.h` 中的策略特化保留各族统计与仿射边界。LayerNorm 保留成对行、FMA 矩计算及共享仿射参数加载。
Group 一次遍历输入累加两个非 FMA 矩，Instance 保留第二遍中心化处理。
RMS 输入转换、Skip 的 FP32 求和、Instance 中心化方差和 Group 各版本的舍入均符合标量约定。Q/DQ 由 Default 派发层负责。
这些浮点内核无需临时空间，也不依赖 IME。参见[归一化约定](../okf-helper/references/normalization.md)。


## 使用紧凑仿射参数的空间归一化

`spe_norm_spatial.cc` 新增 `spe_instance_norm_spatial<T>` 和 `spe_group_norm_spatial<T,input_precision,group_affine>`，支持具有独立 X/Y 间距的 F32/F16 正字节步长 `[S,C]` 视图。
仿射参数按 C/G 紧凑排列，经检查的 `SpatialNormWorkspaceElements(C)` 约定每次调用预留两个长度为 C 的 FP32 数组。
内核不分配内存，不执行 Q/DQ。Instance 保留中心化方差，Group 保留原点矩、除法及各版本的窄化行为。已有 NC ABI 不变，共用内部仿射和输出策略。
NHWC 的 Instance 在三次空间遍历中对独立通道向量化，NCHW 则对空间采样点向量化。Group 在同一组的统计中合并全部通道块。
由布局决定的归约顺序可能与标量或 NC 不同，显式舍入边界保持不变。未引入 IME 依赖。
参见[空间 API 约定](../okf-helper/references/normalization.md#compact-affine-spatial-entries)。

### INT8 MV

`spe_mv_v2<Panel<const int8_t, 1, 1>, Panel<const int8_t, 1, 1, false>, Out, Epilogue>` 直接读取行主序 `[M,K]` 权重。
当 0 < K ≤ VLENB 时，在各输出行间复用一个输入寄存器。长行使用 LMUL=2 加载有符号字节。
两条路径都将 INT16 乘积拓宽归约到 INT32。
每段最多处理 65536 个 K 元素，以 INT64 汇总各段结果。每行归约后立即做后处理并写回。
INT8 REQUANT 和 FP16/FP32 DEQUANT 语义见 [MV 约定](scalar.md#int8-mv)。

## 稠密 K 分块与融合 Im2col 打包

- `spe_mmt4d_kchunk_acc` 与全原生 RVV `spe_dense_epilogue_finalize` 采用 `PackedPtr` 接口导出 `perm_inner=true` 的 FP32 `m4n16k8`/`m8n16k8`/`m8n32k8` 与 FP16 `m4n16k8`/`m8n16k8` 行优先累加块实现（VLEN=256 `m8n16k8` 与 VLEN=1024 `m8n32k8` 均采用 `B` 双缓冲手写交错调度汇编，其余几何与非连续步幅使用动态 VL `e32m1`/`e32m2` 向量化回退，支持 `NONE`/`ADD_BIAS`/`ADD_BIAS_MINMAXCLIP` 及 `out_rhs != nullptr` 时的原地/非原地残差加，零栈缓冲）。
- `spe_im2col_pack_kslice_2d` 与 `spe_im2col_pack_kslice_3d` 按等宽字节存储视图（4B/2B/1B）共享实现，直接从 1D NWC / 2D NHWC / 3D NDHWC 融合切片打包任意 1D/2D/3D 卷积的 `[k_begin, k_begin + k_count)`，无坐标或填充栈缓冲，消除整矩阵 im2col DDR 工作区。详见 [OKF 稠密 K 分块内核](../okf-helper/references/nn.md#dense-k-blocking-and-split-k-kernels)。

## FlashAttention 微内核

- `spe_flash_attention.cc` 提供动态 VL、零栈缓冲、零 libc `expf` 调用的 `spe_flash_online_softmax_f16`（支持可选融合 FP16 `qk_scale`，三阶段执行：正有限 `scale_h` 外提的 8 行 `e16m2` 并行最大值归约与跨 8 行共享 `tu` `vmaxu` NaN 检测、向量 `e32m1` 七阶 `exp` 更新 `m_new`/`alpha` 及特殊行判定、整行循环单内联汇编 `e32m4` 约束四阶 minimax `exp2`（`c0=1` 精确，`c0/c1/c2` 驻留 `v20..v31`，循环内零 `vfmv.v.f` 与零常量重载）+ FP32 求和 + FP16 写回 + 融合 `l_io` 更新并清零填充列），以及面向 IME2 折叠布局 `TileLayout<R<2>, C<4>, R<8>, C<8>>` 的 `spe_flash_acc_rescale_ime2_f32`（VLEN≥1024 采用 `e32m2` 64 通道向量广播缩放，其余 VLEN 走 8 通道动态 VL 回退）和 `spe_flash_acc_finalize_ime2_f16`。详见 [OKF FlashAttention 微内核](../okf-helper/references/nn.md#flash-attention-micro-kernels)。
