# OpenKernelFormat（OKF）索引

**OKF 版本：** `0.1`

OpenKernelFormat 是描述 `spine-kernel` 和 `spine-kernel-ext` 的文档规范。
每个条目都应遵循 [TEMPLATE.md](TEMPLATE.md)，并区分“已经注册的特化”和
“只有通用声明的形式”。本目录只保留接口、布局、调度和使用约束，不展开工程
实现细节。

## 公共头文件的职责边界

`src/spine_kernel_ext/inc/spe_kernel_ext.h` 提供内核声明、必需的 ABI 类型和公共内存分配约定。
同目录的 `spe_kernel_artifacts.h` 提供内核实现（artifact）选择 API。
`src/spine_kernel_ext/inc/spe_kernel_ext_utils.h` 定义扩展内核与 Default 后端共用的量化辅助函数和策略。

`src/spine_kernel_ext/src/spe_kernel_ext_common_inner.h` 定义各扩展实现共用的可移植辅助函数和实例列表。
架构专用的辅助函数与调用方位于同一目录，例如 `spe_normalization_rvv_utils.h` 就位于 `src/spine_kernel_ext/src/rvv/`。
这些私有头文件使用源码树中的实现层头文件搜索路径。公共内核头文件仅依赖 SPE 数据类型和操作类型，无需依赖内部块实现或汇总的 SPE 公共函数声明。
显式实例化和特化定义应放在实现文件中。
公共头文件仅声明内核主模板，不包含具体实例列表、`extern template`、`template <>` 声明或枚举受支持模板实参的宏。
可供派发的实现由 artifact 注册信息给出。

扩展版 Softmax 和 LogSoftmax 与 Reduce 使用相同的二维字节步长和 `(c,n)` 参数顺序。
NC 将 `[n,c]` 中的 n 行按列归约，CN 将 `[c,n]` 中的 n 列按行归约。
`SoftmaxWorkspaceElements(nc,c,n)` 返回所需的 float 元素数，NC 为 `c*(n+1)`，CN 为 `n+8`。
几何尺寸为空时返回零，计数超出可表示范围时抛出异常。使用旧扩展 ABI 的调用方和 EPC 包需要重新构建。公共 `spekernel` 符号保留原有 ABI。

## 运行库打包

SPE 内核、扩展内核、Contrib 算子统一打包为 `libspacemit_core.so`。TileCompiler JIT 同时链接该库和外部 SpeRT。
既有内核命名空间和 artifact 选择规则不变。
Contrib 使用独立的 `mlir::speir::speoperator` C++ 调用和以元素计步长的 `DLTensor`，不进入 SPE 内核注册表。
详见[整算子调用约定](../../tile_compiler/operator_call.md)。

Linux RISC-V 的 GNU ELF 链接将原 SPE 静态库的代码放入独立的 `.text.spekernel`，保持库内顺序及 whole-archive 行为。
模块按当前 K1/K3 所支持核心中最大的指令缓存 `size / ways` 周期（64 KiB / 4 = 16 KiB）与 ELF 通用页大小中的较大者对齐，同时设置节对齐，使加载段及 ASLR 基址遵守该边界。
扩展代码增长不再改变 SPE 模块的虚拟 PC 低位周期。这不保证物理缓存着色，也不固定整个 DSO 或扩展函数的位置。
该布局仅对已验证的 GNU RISC-V Linux 链接配置启用，不改变导出、ABI、运行时后端选项或 JIT 链接接口。
新增核心时应复核此资源上界并进行整模型回归测试。

## 状态与证据

| 状态 | 含义 | 采用条件 |
|---|---|---|
| `stable` | 当前可以对外说明的可选内核特化 | 声明、实现和注册信息三者一致 |
| `experimental` | 有实现依据，但不属于默认可选集合 | 有实现依据，注册信息可能不完整 |
| `deprecated` | 为迁移或兼容性保留 | 仍可使用，但必须说明替代方案 |
| `unverified` | 只有通用形式或局部依据，不能直接承诺可用 | 使用前必须重新核对当前构建产物 |

状态针对具体的模板参数组合，而不是整个算子家族。例如，通用
`_common` 形式可以是 `unverified`，同一家族中已经注册的 RVV 特化仍可为
`stable`。

## 术语

- **作用域（Scope）** 中，`spekernel` 表示公共/第三方 ABI，`spekernel_ext` 表示扩展 ABI。
- **架构（Arch）** 包括 `scalar`、`rvv`、`ime1`、`ime2`。
- **数据类型（Dtype）** 使用 `float`、`_spe_fp16_`、`int8_t`、`uint8_t`、`int32_t`、`int64_t` 等接口中的原始拼写。
- **步长单位** 以条目说明为准。公共 `spekernel` 的 memref 通常使用字节，扩展图像内核的几何步长通常使用元素个数。
- **连续性** 分为 `contiguous`、`strided` 和 `restricted`。签名中出现步长参数，并不代表实现支持任意非连续视图。

## 分类

| 分类 | 文档 | 覆盖家族 |
|---|---|---|
| 二维逐元素扩展 | [pointwise_2d.md](pointwise_2d.md) | 按字节指定行距的二维内核，涵盖一元、二元、类型转换、量化、反量化和再量化。量化另有显式除法重载 |
| 一元与逐元素 | [unary.md](unary.md) | `spe_unary`、`spe_binary`、`spe_cast` |
| 神经网络与扩展 | [nn.md](nn.md) | `spe_mmt4d`、`spe_mmt4d_transb`、`spe_permute`、卷积、池化、`spe_mv_v2`、分块复制 |
| 数据布局转换 | [transform.md](transform.md) | `spe_pack` |

## 内核目录

| 内核 | 作用域 | 状态 | 架构摘要 | 文档 |
|---|---|---|---|---|
| `spe_resize{1,2,3}d_linear_nc` / `spe_resize{1,2,3}d_nearest_nc` | `spekernel_ext` | 显式注册的实例 | scalar/RVV，INT8 线性插值使用 scalar。Default 支持 1D/2D/3D，TileCompiler 仅支持 2D | [Resize](resize.md) |
| `spe_gather<element_bytes,Index>` | `spekernel_ext` | `stable`，每种架构八个实例，硬件验证另计 | scalar/RVV 按连续条带处理，可回退到逐元素处理。支持有符号元素步长、INT32/INT64 索引和负索引检查 | [Gather](gather.md) |
| `spe_where_1d<ElementBytes>` | `spekernel_ext` | `stable`，显式实例 | scalar/RVV，将 1/2/4/8 字节的元素视作不透明数据，各输入可独立广播 | [Where](where.md) |
| `spe_log_softmax_nc` / `spe_log_softmax_cn` | `spekernel_ext` | `stable`，显式 FP32/FP16 实例 | scalar/RVV，二维字节步长，与 Softmax 共用工作区，张量几何参数未对齐时回退到 scalar | [nn.md](nn.md#spe_log_softmax_nc--spe_log_softmax_cn) |
| `spe_softmax_nc` / `spe_softmax_cn` | `spekernel_ext` | stable | FP32/FP16，scalar/RVV，二维字节步长和共享工作区。Default 和 TileCompiler 使用 `SelectSpeSoftmaxExtNs` | [nn.md](nn.md#spe_softmax_nc--spe_softmax_cn) |
| `spe_{unary,binary,nary,cast,clip,logical_unary,logical_binary,bitwise_unary,bitwise_binary,quantize,dequantize,requantize}_2d` 和融合的 `_2d_quantize` | `spekernel_ext` | `stable`，显式实例集合，硬件验证另计 | scalar/RVV，各自独立的字节行距，二元与多输入运算支持双轴广播 | [二维逐元素内核](pointwise_2d.md) |
| `spe_unary<Tin,Tout,op>` | `spekernel` | `stable` | scalar、RVV | [一元与逐元素内核](unary.md#spe_unary) |
| `spe_binary<Tlhs,Trhs,Tout,op,vector_scalar>` | `spekernel` | `stable` | scalar、RVV | [一元与逐元素内核](unary.md#spe_binary) |
| `spe_cast<Tin,Tout>` | `spekernel` | `stable` | scalar、RVV | [一元与逐元素内核](unary.md#spe_cast) |
| `spe_cast_2d<int32_t/int64_t, bool>` | `spekernel_ext` | `stable` | scalar、RVV，按整数是否非零转换并写入单字节 BOOL | [二维逐元素内核](pointwise_2d.md#template-instances-and-selection) |
| `spe_mmt4d<L,R,O,block,blockwise,epilogue>` | `spekernel` | `stable` | scalar、IME2 | [nn](nn.md#spe_mmt4d) |
| MMT4D v2 矩阵乘法、transb 和量化 | `spekernel` | 与相应 v1 内核注册的实例相同 | 矩阵乘法为 scalar/IME2，transb 为 scalar/RVV，量化为 scalar/IME1/IME2 | [MMT4D v2](nn.md#mmt4d-v2) |
| `spe_mmt4d_quantize<i8,i8,f16,m8n16k8,false,DEQUANT>` | `spekernel` | scalar 参考实现和 IME1 特化 | VLEN256，使用 FP32 进行缩放、加偏置和截断，最终存为 FP16 | [nn](nn.md#ime1-int8-matrix-with-fp16-output) |
| `spe_mmt4d_quantize<i8,i8,i8,block,false,epilogue>` | `spekernel` | 已记录 HP 参数 ABI，已做针对性验证 | scalar/IME2，m16n32k16/140 和 m32n32k16/224 | [nn](nn.md#dense-depthwise-and-matrix-vector-requantization) |
| `spe_mmt4d_transb<...>` | `spekernel` | `stable` | scalar、RVV | [nn](nn.md#spe_mmt4d_transb) |
| `spe_direct_conv2d_pack<Panel<T, MB, KB>>` | `spekernel_ext` | `stable` | scalar 支持 FP16 16×8 和 INT8 8×8/16×16，RVV VLENB32 支持 INT8 8×8/16×16，IME2 VLENB128 支持 FP16 16×8 和 INT8 16×16 | [nn](nn.md#spe_direct_conv2d_pack) |
| `spe_permute<bytes>` | `spekernel` | `stable` | `1/2/4` 字节 scalar/RVV/IME2；`8` 字节 scalar/RVV | [nn](nn.md#spe_permute) |
| `spe_memcpy2d<element_bytes>` | `spekernel` | `stable` | scalar/RVV，列方向连续，输入输出的字节行距相互独立 | [布局转换](transform.md#spe_memcpy2d) |
| `spe_pack<in_bytes,out_bytes,mb,nb,perm_inner,perm_outer>` | `spekernel` | `stable` | scalar/RVV/IME2。公共 2/4 字节 8x8 false/false RVV 实现支持动态 VL 和两个维度的字节步长 | [布局转换](transform.md#spe_pack) |
| Pack v2、滑动打包和融合 im2col | `spekernel` | 与相应 v1 内核的选择键相同 | 根据内核类别选择 scalar/RVV/IME2 | [Pack v2](transform.md#pack-v2) |
| `spe_mmt4d_quantize<i8,i8,i32,m16n32k16,false,NONE>` | `spekernel` | `stable`，已有 scalar/IME2 导出 | 精确整数点积加上按卷积核采样点计算的列修正，不做再量化 | [ConvTranspose](convtranspose.md#public-matrix-integration) |
| `spe_conv2d_transpose_finalize_quantize` | `spekernel_ext` | `stable`，I32/F32/I8 ABI，K3 验证另计 | scalar/RVV 分开执行 F32 乘法和加法，先按 RNE 舍入，再加整数零点并饱和 | [ConvTranspose](convtranspose.md#spe_conv2d_transpose_finalize_quantize) |
| `spe_col2im_2d_nc` / `spe_col2im_2d_nc_common` | `spekernel_ext` | `stable`，显式指定输入输出类型，K3 验证另计 | scalar/RVV 支持六种固定几何配置和动态几何配置。部分和累加支持 F16/F16、F16/F32、F32/F32 和 I32/I32 | [ConvTranspose](convtranspose.md#spe_col2im_2d_nc--spe_col2im_2d_nc_common) |
| `spe_conv2d_transpose_mmt4d_pack_weight` / `spe_conv2d_transpose_finalize` | `spekernel_ext` | `stable`，显式 FP16/FP32 实例，打包还支持 INT8 NB32/KB16/false | scalar/RVV 按采样点打包 IOHW 权重，使用 FP32 加偏置、截断和写回 | [ConvTranspose](convtranspose.md) |
| `spe_im2col_2d_nc<T,kh,kw,sh,sw>` | `spekernel_ext` | 已列出的 RVV 特化为 `stable` | RVV 几何特化、scalar 参考 | [nn](nn.md#spe_im2col_2d_nc) |
| `spe_im2col_pack_2d<1,1,8,8,KH,KW,2,2,1,1>` | `spekernel` | 3x4 和 6x6 均有显式 scalar/RVV 实例 | RVV 以运行时 VL 按字节打包带填充的 NHWC 窗口，scalar 处理 K/M 尾块 | [nn](nn.md#public-narrow-fused-im2col-pack) |
| `spe_deform_im2col_pack_2d<Panel<T, MB, 8>>` | `spekernel_ext` | `stable`，scalar、RVV，FP16 M8/M16、FP32 M8。融合像素坐标采样与 A 打包 | [nn](nn.md#spe_deform_im2col_pack_2d) |
| `spe_im2col_2d_nc_common<T>` | `spekernel_ext` | `stable` | 通用几何形式。按架构选中 RVV 时，K=S 的速度为原来的 1.5~1.95x，其余几何配置慢约 10% | [nn](nn.md#spe_im2col_2d_nc_common) |
| `spe_conv2d_dw_nc<T,NB,kh,kw,sh,sw,dh,dw,epilogue>` | `spekernel_ext` | 已列出的 scalar 参考实现和 RVV 特化为 `stable`（K1/K3 实测） | fp32/fp16/i8 使用 NB16/32/64/128，RVV 上受 LMUL=2 限制。共六种几何配置，包括 7x7/s1 | [nn](nn.md#spe_conv2d_dw_nc--spe_pool2d_avg_nc--spe_pool2d_max_nc) |
| `spe_conv2d_dw_nc_common<T,NB,epilogue>` | `spekernel_ext` | scalar 参考实现和 RVV 通用几何实现为 `stable`（K3 实测） | fp32/fp16/i8 使用 NB16/32/64/128，RVV 上受 LMUL=2 限制。运行时指定 kh/kw/sh/sw/dh/dw，支持任意膨胀率和非对称几何配置 | [nn](nn.md#spe_conv2d_dw_nc--spe_pool2d_avg_nc--spe_pool2d_max_nc) |
| `spe_conv2d_gdw_nc<T,NB,mult,epilogue>` | `spekernel_ext` | scalar 参考实现和 RVV 特化为 `stable`（K3 实测） | 分组 depthwise（`mult ∈ {2, 4}`）；FP32 使用 NB16/32，FP16/I8 使用 NB16/32/64，受 RVV 寄存器与 LMUL 容量限制；20 参运行时几何行表 ABI | [nn](nn.md#spe_conv2d_gdw_nc--spe_conv2d_gdw_pack_weight) |
| `spe_conv2d_gdw_pack_weight<T>` | `spekernel_ext` | `stable`（仅 scalar 预处理） | 将 `[IC*M, 1, KH, KW]` 打包为 `[NC, KH, KW, M, NB]`，支持 FP32/FP16/INT8 与 `M ∈ {2, 4}`，输入通道尾块补零 | [nn](nn.md#spe_conv2d_gdw_nc--spe_conv2d_gdw_pack_weight) |
| `spe_poolnd_max_nc` / `spe_poolnd_avg_nc` / `spe_poolnd_avg_quantize_nc` | `spekernel_ext` | `experimental`，设备验证另计 | scalar/RVV 对有效采样点逐通道归约。F32/F16 支持最大和平均池化，I8 支持最大和量化平均池化。显式指定除数，使用 I64 安全求和 | [nn](nn.md#spe_poolnd_max_nc--spe_poolnd_avg_nc--spe_poolnd_avg_quantize_nc) |
| `spe_pool2d_avg_nc<T,NB,kh,kw,sh,sw,dh,dw,epilogue>` | `spekernel_ext` | 列出的 scalar/RVV 实例为 `stable`，有序 ReLU 的硬件验证另计 | 除数可计入或排除填充。NONE 保留有符号值，MINMAXCLIP 仅用于旧版 ReLU | [nn](nn.md#spe_conv2d_dw_nc--spe_pool2d_avg_nc--spe_pool2d_max_nc) |
| `spe_pool2d_max_nc<T,NB,kh,kw,sh,sw,dh,dw,epilogue>` | `spekernel_ext` | 已列出的浮点 scalar 参考实现和 RVV 特化为 `stable`（K3 实测），i8 见参考页 | RVV 内部和边界路径、scalar 参考实现。浮点支持 NB32，i8 支持 NB32/NB128 | [nn](nn.md#spe_conv2d_dw_nc--spe_pool2d_avg_nc--spe_pool2d_max_nc) |
| `spe_conv2d_dw_nc<T,32,kh,kw,sh,sw,epilogue>` | `spekernel_ext` | 已列出的 RVV 特化为 `stable`（旧版 v1，编译器不再生成） | RVV 几何特化、scalar 参考实现 | [nn](nn.md#spe_conv2d_dw_nc) |
| `spe_pool2d_avg_nc<T,32,kh,kw,sh,sw,epilogue>` | `spekernel_ext` | 已列出的 RVV 特化为 `stable`（旧版 v1，编译器不再生成） | RVV 特化、scalar 参考实现 | [nn](nn.md#spe_pool2d_avg_nc) |
| `spe_pool2d_max_nc<T,32,kh,kw,sh,sw,epilogue>` | `spekernel_ext` | 已列出的 RVV 特化为 `stable`（旧版 v1，编译器不再生成） | RVV 特化、scalar 参考实现 | [nn](nn.md#spe_pool2d_max_nc) |
| `spe_reduce<Tin,Tout,op>` | `spekernel` | 已从源码核对所列实例，硬件证据另计 | scalar/RVV 仅支持连续向量。支持 F32/F16 归约和 F32/F16/I8 输入、I64 输出的 Arg 运算。F16 Mean/Arg 有使用限制 | [nn](nn.md#spe_reduce) |
| `spe_reduce_{nc,cn}<T,T,op>` | `spekernel_ext` | `stable` scalar/RVV | `Reduce{Sum,Mean,Min,Max}` 支持 11 种数值类型，`ReduceL2` 仅支持 F16/F32。参数为 `c,n`，N 为归约轴，C 为输出轴，8 个实参 | [nn](nn.md#extension-reductions) |
| `spe_reduce_quantize_{nc,cn}<I,O,op>` | `spekernel_ext` | `stable` scalar/RVV | `op` 为 `Reduce{Mean,Sum}`，I8→I8，`ReduceMean` 还支持 F16/F32 输出。显式传入缩放系数和零点，共 12 个实参 | [nn](nn.md#extension-reductions) |
| `spe_pool2d_avg_quantize_nc` | `spekernel_ext` | `stable` scalar/RVV | i8 NB32/NB128，NONE 或实数域 ReLU，按有效计数修正填充影响 | [nn](nn.md#quantized-average-pooling-and-reduction) |
| `spe_layernorm_nc<T>` | `spekernel_ext` | `stable` scalar/RVV | f32/fp16 跨步 NC 布局，以字节计步长，沿用上游基于矩的方差计算方式，末尾保留工作区参数 | [nn](nn.md#spe_layernorm_nc) |
| `spe_layernorm_quantize_nc<int8_t>` | `spekernel_ext` | 已注册，执行尚未验证 | scalar/RVV，外部 FP32 仿射参数，S8/FP16/S8 路径，工作区容纳 3*C 个半精度值，INT8 编码相互独立 | [nn](nn.md#spe_layernorm_quantize_nc) |
| `spe_batch_norm_spatial<T>` | `spekernel_ext` | experimental scalar/RVV | S/C 字节步长相互独立且为正，逐通道紧凑存储 FP32 alpha/beta，无需工作区 | [归一化](normalization.md#compact-affine-spatial-entries) |
| `spe_instance_norm_spatial<T>` | `spekernel_ext` | experimental scalar/RVV | S/C 字节步长相互独立且为正，按通道紧凑存储仿射参数，中心化计算方差，检查容纳 2*C 个 float 的临时缓冲区 | [归一化](normalization.md#compact-affine-spatial-entries) |
| `spe_group_norm_spatial<T,input_precision,group_affine>` | `spekernel_ext` | experimental scalar/RVV | 完整分组，按通道或组（C/G）紧凑存储仿射参数，舍入规则依版本而定，检查容纳 2*C 个 float 的临时缓冲区 | [归一化](normalization.md#compact-affine-spatial-entries) |
| `spe_mv_v2<Panel<const Lhs, 1, 1>, Panel<const Rhs, nb, kb, perm_inner>, Out, epilogue>` | `spekernel_ext` | 浮点同类型计算，INT8×INT8 可再量化或反量化 | scalar、RVV 行主序，IME1 INT8 16×8，IME2 INT8 32×16，FP16/FP32 打包见条目 | [nn](nn.md#spe_mv_v2) |
| `spe_tile_cpy_nc<T,rank>` | `spekernel_ext` | 二维 float/fp16 为 `stable` | RVV、scalar | [nn](nn.md#spe_tile_cpy_nc) |
| `spe_binary_quantize<L,R,O,op,vector_scalar>` | `spekernel` | 已注册组合为 `stable` | i8 ADD/MUL 的 scalar 和 RVV 实现支持连续向量，或其中一个输入为标量 | [一元与逐元素内核](unary.md#spe_binary_quantize) |
| 公共 Q/DQ 边界 | `spekernel` | 已注册组合为 `stable` | f32/fp16 量化使用 f32 缩放系数，i8/i32 反量化为 f32。支持 scalar 和 RVV | [一元与逐元素内核](unary.md#public-qdq-boundaries) |
| QDQ 一元运算 | `spekernel` | scalar/RVV | Sigmoid/Swish/HardSwish，遵循公共量化约定 | [一元与逐元素内核](unary.md#qdq-elementwise-unary) |
| `spe_col_scale<I,O>` | `spekernel_ext` | `stable` scalar/RVV | 以 f32 计算输入缩放系数 × 权重缩放系数 / 输出缩放系数，权重缩放系数可为标量或逐通道值 | [nn](nn.md#spe_col_scale) |
| `spe_colsum_colscale_hp<int8_t,_spe_fp16_>` | `spekernel_ext` | `stable`，声明、实现和注册一致，运行时验证另计 | scalar/RVV 分组准备 HP 偏置和缩放系数 | [nn](nn.md#spe_colsum_colscale_hp) |
| `spe_colsum<int8_t,int32_t>` | `spekernel_ext` | `stable` scalar/RVV | 五维打包权重修正，NC 步长独立 | [nn](nn.md#packed-weight-column-correction) |
| 量化 MV | `spekernel_ext` | `stable` scalar | f32 再量化后处理 | [nn](nn.md#qdq-extension-kernels) |
| 量化 MMT4D / 直接卷积 | `spekernel` | 已声明且已注册的组合为 `stable` | IME1 m8n16k8（FP32/HP）及 IME2 m16n32k16（FP32）或 m32n32k16（HP）支持 INT8 原地 Add，可回退到 scalar。INT8 Direct2D 支持 3x3 S1/S2、5x5 S1 和 7x7 S2，图选择还受每组通道数限制 | [nn](nn.md#qdq-extension-kernels) |
| `spe_conv2d_expand_mmt4d_pack_weight<Panel<T, nb, kb, perm_inner>>` | `spekernel_ext` | `experimental`，scalar i8 NB16/KB8 和 NB32/KB16 | 沿输入通道和卷积核宽度对 OIHW 补零，再按 `[nc,kc,nb,kb]` 打包 | [nn](nn.md#spe_conv2d_expand_mmt4d_pack_weight) |
| `spe_direct_conv2d_pack_weight<Panel<T, nb, kb>>` | `spekernel_ext` | 显式 scalar 实例，目标机验证另计 | FP16 NB32/KB8，INT8 在 K1 上使用 NB16/KB8、在 K3 上使用 NB32/KB16。按组打包并保留各采样点 | [nn](nn.md#spe_direct_conv2d_pack_weight) |
| `spe_conv2d_mmt4d_pack_weight<Panel<T, nb, kb, perm_inner>>` | `spekernel_ext` | 显式 scalar 实例，目标机执行验证另计 | 将分组 OIHW 转换为 im2col 右操作数顺序，使用 K1 NB16/KB8 和 K3 NB32 参数组合 | [nn](nn.md#spe_conv2d_mmt4d_pack_weight) |
| `spe_mmt4d_kchunk_acc` / `spe_direct_conv2d_kchunk_acc` / `spe_dense_epilogue_finalize` / `spe_im2col_pack_kslice_{2d,3d}` | `spekernel_ext` | `stable`，显式 scalar/RVV/IME1/IME2 实例（`PackedPtr`） | 稠密 GEMM 与卷积 K/IC 分块累加（含 DirectConv 3×3 与 1×{3,5,7,11} s1；标准 `TileLayout<R<2>, C<4>, R<4>, C<4>>` / `TileLayout<R<2>, C<4>, R<8>, C<8>>` / `Tile2D`）、单次尾处理归约（含普通/HP 量化与显式 `out_rhs` 可选残差输入，同时支持原地与非原地二元加，零非标量栈缓冲）与 1D/2D/3D 融合 im2col+pack K 切片 | [nn](nn.md#dense-k-blocking-and-split-k-kernels) |
| `spe_flash_online_softmax_f16` / `spe_flash_pack_v_f16` / `spe_flash_pv_acc` / `spe_flash_acc_rescale_f32` / `spe_flash_acc_finalize_f16` | `spekernel_ext` | `stable`，显式 scalar/RVV/IME2 实例（`PackedPtr`） | TCM 常驻分块 FP16 FlashAttention 微内核：可选融合 `qk_scale` 的三阶段零栈在线 softmax、支持尾列/尾行的 IME2 V 打包、融合寄存器内逐行缩放与 PV 累加、独立逐行 FP32 缩放及归一化 FP16 写回 | [nn](nn.md#flash-attention-micro-kernels) |

## 证据规则

条目的状态来自三类交叉核对：公共声明、具体实现和运行时注册/调度信息。
文档不展开这些信息的内部位置；如果当前构建与本文描述不一致，以当前注册
结果和实际 ABI 为准。

性能只允许记录有基准测试依据的数字，或者来自实现结构的定性结论，不能凭经验补写吞吐量。调度说明必须同时考虑数据类型、模板参数、后处理和目标架构，不能只根据函数名选择实现。

## 阅读顺序

1. 先在本索引中确认内核家族、作用域、状态和架构范围。
2. 再阅读对应分类文档的完整条目，不要只复制调用片段。
3. 将数据类型、模板参数、后处理和架构作为一个整体匹配。
4. 看到 `unverified` 时，必须把“需要重新核对”写进使用建议。


### Default 扩展归一化

- [逐行归一化](normalization.md)中的公共 `spe_rms_norm_nc`、`spe_simplified_layer_norm_nc`、`spe_skip_simplified_layer_norm_nc`、`spe_instance_norm_nc` 和 `spe_group_norm_nc` 的 scalar/RVV 入口与 `spe_layernorm_nc` 共用按类型实现的行处理逻辑。
  编译期策略保留浮点类型转换边界和各版本的分组归一化运算规则。Default 派发逻辑负责 Q/DQ 和逐行暂存。
