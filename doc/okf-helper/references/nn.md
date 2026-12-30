# 神经网络与扩展内核

本页描述矩阵乘法以及卷积、池化等 `spekernel_ext` 计算内核。公共 `spekernel` memref 的偏移量和步长都以**字节**计，扩展计算内核的几何步长通常按元素计，不能混用。

### `spe_mmt4d`

- 状态（Status）为 `stable`，适用于已注册的分块与后处理组合。
- 作用域（Scope）为 `spekernel`。
- 已交叉核对声明、scalar/IME2 实现、分块注册信息和后处理组合。

#### 架构（Arch）

按架构列出已注册的代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_mmt4d<float, float, float, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  ```
- `ime2`：
  ```cpp
  template void spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_NONE>(...);
  template void spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_MULSCALAR>(...);
  ```
IME2 需要对应的目标扩展，不匹配时才考虑回退到 scalar。
#### 模板参数（Template）

```cpp
template <typename lhs_type, typename rhs_type, typename out_type,
          typename kernel_block, bool blockwise_output, size_t epilogue_type>
void spe_mmt4d(void *lhs, int64_t lhs_offset,
               const std::array<int64_t, 2> &lhs_stride,
               void *rhs, int64_t rhs_offset,
               const std::array<int64_t, 2> &rhs_stride,
               void *out, int64_t out_offset,
               const std::array<int64_t, 2> &out_stride,
               int64_t m, int64_t n, int64_t k,
               int64_t m_start, int64_t n_start,
               void *epilogue);
```

`kernel_block` 提供编译期 `mb`、`nb`、`kb`，例如 `spe_kernel_block_m16n32k8`。
`blockwise_output` 控制输出分块模式。`epilogue_type` 是后处理位掩码，精确组合必须已注册。

#### 接口（API）

偏移量和步长都以字节计。输入必须按以下打包形状解释。

```text
lhs[mc, kc, mb, kb] @ rhs[nc, kc, nb, kb] = out[m, n]
```

其中 `mb`、`nb`、`kb` 来自 `kernel_block`，`mc`、`nc`、`kc` 分别是 M、N、K 方向的块数，通常 `kc = ceil(k / kb)`。
`mc` 和 `nc` 必须覆盖有效输出范围，即 `m <= mc * mb`、`n <= nc * nb`。LHS/RHS 的前两维是分块维度，后两维是块内维度。
不要把 RHS 误读为 `[kc, nc, kb, nb]`。

当 LHS、RHS 和输出使用同一类型 `T` 时，LHS/RHS 的步长是打包块的间距，须满足下列约束。

```text
lhs_stride[0] >= kc * mb * kb * sizeof(T)
lhs_stride[1] = mb * kb * sizeof(T)
rhs_stride[0] >= kc * nb * kb * sizeof(T)
rhs_stride[1] = nb * kb * sizeof(T)
```

第一维允许更大的字节间距，以容纳外层填充。第二维必须正好跨过一个完整的打包块。
若模板使用混合类型，将每个 `sizeof(T)` 替换为对应的 `sizeof(lhs_type)`、`sizeof(rhs_type)` 或 `sizeof(out_type)`。
输出为稠密、行优先的 `[m, n]`，其步长须满足下列约束。

```text
row_bytes >= n * sizeof(T)
out_stride[0] = mb * row_bytes
out_stride[1] = row_bytes
```

这里第一项是相邻 M 块的字节跨度，第二项是块内相邻行的字节跨度，列方向隐式连续。
输出可以带行填充，例如 Attention 合头直接写回 `[B,S,H*D]` 时使用 `row_bytes=H*D*sizeof(T)`。
调用方仍须为所有打包块（包括 K 尾块）分配足够空间。

末尾的 `epilogue` 解释为 `spe_epilogue_params_t<float> *`，不能传入裸偏置指针。
偏置的步长也以字节计，并按 `n_start / nb` 选择对应块。
`m_start` 和 `n_start` 指示当前输出 tile 在全局 M/N 范围内的起点，必须符合调用方的 tile 对齐约束。
以上描述 `blockwise_output=false` 的稠密输出 ABI，不能直接传入普通二维步长 `{row_bytes, sizeof(T)}`。
`blockwise_output=true` 的特化有独立的分块输出布局，必须按对应实现核对。转置 RHS 另见对应条目。

#### 参考语义（ref）

```text
for each M block mc_i in [0, mc):
  for each N block nc_i in [0, nc):
    accumulator[mb, nb] = 0
    for each K block kc_i in [0, kc):
      for mi in [0, mb), ni in [0, nb), ki in [0, kb):
        accumulator[mi, ni] +=
            lhs[mc_i, kc_i, mi, ki] * rhs[nc_i, kc_i, ni, ki]
    apply selected epilogue
    store only rows < m and columns < n into dense out[m, n]
```

#### 示例

```cpp
using Block = spe_kernel_block_m16n32k8;
constexpr int64_t m = 16;
constexpr int64_t n = 32;
constexpr int64_t k = 24;
constexpr int64_t mc = (m + 16 - 1) / 16;
constexpr int64_t nc = (n + 32 - 1) / 32;
const int64_t kc = (k + 7) / 8;
std::array<int64_t, 2> lhs_stride{kc * 16 * 8 * sizeof(float),
                                  16 * 8 * sizeof(float)};
std::array<int64_t, 2> rhs_stride{kc * 32 * 8 * sizeof(float),
                                  32 * 8 * sizeof(float)};
std::array<int64_t, 2> out_stride{16 * n * sizeof(float), n * sizeof(float)};
spe_mmt4d<float, float, float, Block, false,
          EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    lhs, 0, lhs_stride, rhs, 0, rhs_stride, out, 0, out_stride,
    m, n, k, 0, 0, &epilogue_params);
```

此例中 `lhs` 的逻辑形状为 `[mc, kc, 16, 8]`，`rhs` 的逻辑形状为 `[nc, kc, 32, 8]`。
若 `m` 或 `n` 小于一个完整块，仍必须满足 `m <= mc * 16`、`n <= nc * 32`，并为尾块提供完整存储。

#### 性能说明

分块类型是性能约定的核心。应先按目标架构选择分块，再一次性打包操作数。IME2 和其他目标的分块组合不同，打包后不能随意复用。

#### 已知陷阱

- 末尾指针须指向后处理结构体，不能直接指向偏置。
- 字节步长错误会让 tile 地址整体偏移。
- 不得交换 LHS/RHS 的分块维度。LHS 必须是 `[mc, kc, mb, kb]`，RHS 必须是 `[nc, kc, nb, kb]`。
- `lhs_stride[0]`、`rhs_stride[0]` 只能大于或等于各自的最小值。
  对应的 `stride[1]` 和输出 `out_stride[1]` 必须分别等于完整打包块大小和块内相邻输出行的字节跨度。
  `out_stride[0]` 则跨过 `mb` 行。
- `m <= mc * mb`、`n <= nc * nb` 是有效范围约束。越界的向量元素不属于输出结果，但尾部打包块仍需分配完整空间。
- `m_start`、`n_start` 会影响偏置选择。
- 代码生成阶段应使用已经固化的几何属性，不能读取已经失效的 shape 对象。

#### 证据

声明、分块定义、后处理语义和注册调度结果已完成交叉核对。

### `spe_mmt4d_transb`

- 状态（Status）：注册的 scalar/RVV 组合为 `stable`
- 作用域（Scope）为 `spekernel`。
- 已交叉核对转置 RHS 实现、分块组合和注册调度结果。

#### 架构（Arch）

按架构列出已注册的显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE>(...);
  template void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE>(...);
  template void spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m4n16k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE>(...);
  template void spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_NONE>(...);
  ```
向量宽度必须与已登记的分块组合一致。
#### 模板参数（Template）

模板参数和运行时签名与 `spe_mmt4d` 相同，函数名替换为
`spe_mmt4d_transb`，并按转置 RHS 契约准备输入。

#### 接口（API）

偏移量和步长仍以字节计。RHS 的打包布局为 `[nc,kc,kb,nb]`，普通 `spe_mmt4d` 的 `[nc,kc,nb,kb]` 缓冲区不能直接复用。
`rvv` 的部分 transb 特化按固定步长跨 NC 块。
例如 FP32 的 m8n32k8 要求相邻 NC 块的字节间距为 `ceil(k/kb)*kb*nb*sizeof(float)`。
Default 打包提供这种紧凑 RHS。
`blockwise_output=false` 的输出仍使用 `{mb*row_bytes,row_bytes}`，列方向连续，支持三维 Attention 合头输出跨多个头的行跨度。

#### 参考语义（ref）

```text
accumulate lhs[mc,kc] * rhs_transposed[nc,kc]
apply epilogue and store output tiles
```

#### 示例

```cpp
spe_epilogue_params_t<float> neutral{};
spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8,
                 false, EPILOGUE_TYPE_NONE>(
    lhs, 0, lhs_stride, rhs_transposed, 0, rhs_stride,
    out, 0, out_stride, m, n, k, 0, 0, &neutral);
```

部分公共 RVV NONE 实现仍会读取后处理结构体中的字段。务必传入有效且不改变结果的对象。即使指定 NONE，也不能假定所有已注册的矩阵实例都允许传入 nullptr。

#### 性能说明

当生产者已经生成转置 RHS 时，直接使用此变体可以避免额外转置；否则转置成本
可能抵消计算收益。

#### 已知陷阱

- 普通 RHS 和转置 RHS 布局不可混用。
- 后处理和字节步长规则与 `spe_mmt4d` 相同。

#### 证据

转置 RHS 语义、模板组合和目标调度结果已完成交叉核对。

### MMT4D v2

`spe_kernel_cxx_v2.h` 提供直接调用和工厂入口，`spe_kernel_func_types_v2.h` 集中定义函数签名。
`get_spe_mmt4d_function_v2<Lhs,Rhs,Out>(march, epilogue)` 从三个 `PackedPtr` 类型取得
元素类型、MB/NB/KB、RHS 块内顺序和输出布局。它按 RHS 类型选择普通矩阵或 transb。
量化矩阵使用独立的 `get_spe_mmt4d_quantize_function_v2`。
普通矩阵工厂返回 `spe_mmt4d_function_def`，量化工厂返回 `spe_mmt4d_quantize_function_def`。两者的 memref 签名相同，同一变量可以持有不同块的入口。
普通矩阵使用 scalar 或 IME2，transb 使用 scalar 或 RVV，量化矩阵使用 scalar、IME1 或 IME2。
工厂按架构、VLEN 和 epilogue 查询对应的 v2 实例，找不到实例时返回空。
浮点实现统一放在 `src/<arch>/spe_mmt4d_v2.cc`。scalar 的同一乘加循环按 RHS 布局处理普通矩阵和 transb，
RVV 提供 transb，IME2 提供普通矩阵。量化实现位于 `spe_mmt4d_quantize_v2.cc`。
scalar 在同一张 `func_table` 中登记两种 RHS 顺序。各架构的 `spe_kernel_helper.h` 将 v2 工厂声明集中在一起。
`inc/spe_kernel_cxx_v2.h` 按 scalar、RVV、IME1、IME2 集中列出各架构支持的直接入口。函数类型和声明宏在 `inc/spe_kernel_func_types_v2.h`，内核共用的字节寻址与量化块映射在 `src/spe_kernel_common_inner_v2.h`。

`spe_mmt4d_v2` 和 `spe_mmt4d_quantize_v2` 的直接入口使用相同的参数顺序。
LHS、RHS、输出三个 `PackedPtr` 各自后跟一个 `STATIC_RANGE_ARGS(..., 2)`，
即 `const std::array<int64_t, 2>&`，元素是有符号字节步长。最后依次传 M、N、K、epilogue 的行列起点和参数指针。
两个直接入口的模板参数依次为 LHS、RHS、输出视图类型和 epilogue 位掩码。
两者的函数指针类型同为 `spekernel::spe_mmt4d_v2_function_def<Lhs,Rhs,Out>*`。
顶层同名函数调用已编译的 scalar 实例。块尺寸、RHS 顺序、输出布局和 epilogue 的组合必须有对应实现。
等价的折叠布局和更强的对齐沿用同一个实例。运行时需要探测支持情况时使用工厂。
已知目标架构时也可以在对应架构命名空间内直调已提供的实例。
旧调用方通过 `spe_mmt4d_entry_v2<Lhs,Rhs,Out,Kernel>` 传入原有 15 个 memref 实参。
它将每个有符号字节 offset 加到基址上，构造视图，并将原来的三组步长直接传给指定的 `Kernel`。
RVV transb 在 RHS 的 N 块紧凑时可连续处理多个块。非紧凑或反向的 N 块按传入的字节步长分别定位。
IME1 的 requant 内核按 RHS、输出和元数据的实际步长一次处理多个 N 块。
DEQUANT 汇编每次接收一个 N 块。HP requant 在 bias 指针为空且 bias 块步长非零时也逐块调用，保持空 bias 语义。
scalar 的普通整元素量化路径先完成整数点积及行列零点修正，再转为 FP32。requant 在转换到整数输出前作饱和处理。
scalar 浮点内核分别使用 LHS、RHS 的 K 块字节步长。要求紧凑 K 块的架构内核使用单个 tile 的字节数作为 K 块步长。
对于普通整元素输入，LHS 使用逻辑轴 (M,K)，RHS 使用
(N,K)。transb 在行优先块网格中使用 `TileLayout<C<kb>,R<nb>>`，物理布局为
`[nc,kc,kb,nb]`。相邻同轴折叠可以使用上游类型库的等价转换。

平铺输出用 `Tile2D<1,1>`。对行主序 `C[M,N]`，列连续，物理行距
`P >= N * sizeof(T)`，传入 `out_stride = {MB * P, P}`。两个步长分别跨 M 块和块内一行。原有
`blockwise_output=true` 使用完整的 MB×NB 输出块，两个步长分别跨 M 块和 N 块。
固定 8×8 的 repack 系列有自己的 v1 接口。亚字节类型的 tile 尺寸按存储单元
书写，x4×x4 输入沿 K 成对，x8×x4 的 RHS 沿 N 成对。原有 K 尾块、对齐、
全局 `m_start/n_start` 以及 `spe_epilogue_params_t` 的要求同样适用于 v2。

以下调用直接计算一个 8×32 的输出块。RHS 的每个 8×32 小块按 K、N 顺序存储。

```cpp
#include "spe_kernel_cxx_v2.h"

using namespace mlir::speir;
namespace sk = mlir::speir::spekernel;
void multiply_tile(ConstPackedPtr<float, Tile2D<8, 8>> lhs,
                   ConstPackedPtr<float, TileLayout<C<8>, R<32>>> rhs,
                   PackedPtr<float, Tile2D<1, 1>> out) {
    sk::spe_mmt4d_v2<ConstPackedPtr<float, Tile2D<8, 8>>,
                     ConstPackedPtr<float, TileLayout<C<8>, R<32>>>,
                     PackedPtr<float, Tile2D<1, 1>>, EPILOGUE_TYPE_NONE>(
        lhs, {lhs.tile_bytes, lhs.tile_bytes}, rhs, {rhs.tile_bytes, rhs.tile_bytes},
        out, {8 * 32 * sizeof(float), 32 * sizeof(float)}, 8, 32, 8, 0, 0, nullptr);
}
```

普通和带残差的 INT8 MMT4D v2 都支持 FP16、FP32 实数输出。138 使用 FP32 scale、可选偏置及显式修正。208 使用 FP16 scale 和折入列修正的 FP16 偏置，先完成整数点积，缩放后转为 FP16，再加偏置和裁剪。FP32 输出在裁剪后扩宽。残差与输出同型，最后相加。IME1 对两种尾处理使用 8×16×8，IME2 分别使用 16×32×16 与 32×32×16。按 NB 补齐参数，末块也必须可读。详见[准入和准备](../../tile_compiler/qdq_representation.md#dense-hp-epilogue-contract)。

### `spe_permute`

- 状态（Status）：元素字节数 1、2、4、8 的注册组合为 `stable`
- 作用域（Scope）为 `spekernel`。
- 证据：二维 permute 声明、目标特化和注册信息已交叉核对

#### 架构（Arch）

按架构列出元素字节数特化；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_permute<1>(...);
  template void spe_permute<2>(...);
  template void spe_permute<4>(...);
  template void spe_permute<8>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_permute<1>(...);
  template void spe_permute<2>(...);
  template void spe_permute<4>(...);
  template void spe_permute<8>(...);
  ```
- `ime2`：
  ```cpp
  template void spe_permute<1>(...);
  template void spe_permute<2>(...);
  template void spe_permute<4>(...);
  ```
#### 模板参数（Template）

```cpp
template <size_t element_bytes>
void spe_permute(void *in, int64_t in_offset,
                 const std::array<int64_t, 2> &in_stride,
                 void *out, int64_t out_offset,
                 const std::array<int64_t, 2> &out_stride,
                 const std::array<int64_t, 2> &in_size,
                 void *cache_buffer);
```

#### 接口（API）

偏移量和步长以字节计。`in_size` 是二维输入范围，具体排列由上层调度约定决定。`cache_buffer` 是实现使用的临时缓冲区，是否允许为空须遵循调用方约定。

#### 参考语义（ref）

```text
for each source coordinate:
  read source using in_stride
  write the permuted coordinate using out_stride
```

#### 示例

```cpp
spe_permute<sizeof(float)>(in, 0, in_stride, out, 0, out_stride,
                           {rows, cols}, cache_buffer);
```

#### 性能说明

使用已注册的元素宽度和目标特化。如果消费者可以直接接受目标布局，应避免额外生成中间转置操作。

#### 已知陷阱

- `element_bytes` 必须与实际对象表示一致。
- 即使周围的扩展 API 使用元素步长，此处的步长仍以字节计。

#### 证据

二维布局语义、元素宽度和目标调度结果已完成交叉核对。


## 扩展 NN 算子

### `spe_deform_im2col_pack_2d`

- 状态（Status）为 `stable`，适用于下列已注册的分块。
- 作用域（Scope）为 `spekernel_ext`，语义分类为 nn。

#### 架构（Arch）

`scalar` 和 `rvv` 均实例化 `<_spe_fp16_, 16, 8>`、`<_spe_fp16_, 8, 8>`、`<float, 8, 8>`。
`SelectSpeDeformIm2colPack2dNs` 检查类型、块型、RVV 能力和通道数。`C % KB != 0` 时选择 scalar。

#### 模板参数（Template）

T 是特征、偏移和打包值的存储类型。MB 是每次调用覆盖的最大输出像素数。KB 是归约轴的块宽。

#### 接口（API）

```cpp
template<class Dst>
void spe_deform_im2col_pack_2d(const typename Dst::raw_elem_t * image, const typename Dst::raw_elem_t * offsets, const DeformPack2D & geometry,
                              int64_t first_pixel, int64_t rows, Dst packed_a);
```

`restricted`。单张图的两个输入均按 HWC 寻址，通道连续，首地址满足 T 的对齐。
`x_h_bytes, x_w_bytes, offset_h_bytes, offset_w_bytes` 是各自的空间字节间距。
输入形状为 [IH,IW,C]、[OH,OW,2·KH·KW]。first_pixel 是输出图内的线性像素序号。
调用方保证范围有效且 0 < rows ≤ MB。输出由调用方独占，不能与输入重叠。
容量至少为 ceil(K/KB)·MB·KB 个 T，K=KH·KW·C。核内无需另行分配暂存或传入 epilogue。

#### 参考语义（ref）

对位置 (oy,ox)、核点 t=ky·KW+kx，采样坐标为
(oy·sh−pad_top+ky·dh+dy, ox·sw−pad_left+kx·dw+dx)，dy、dx 取自通道 2t、2t+1。
越界邻点贡献零，保留有效邻点的原权重。以 FP32 双线性插值后转成 T。
令 k=t·C+c，结果写至 A[k/KB,r,k%KB]，r 是块内行号。M 和 K 尾部清零。

#### 示例（example）

```cpp
// Two FP32 pixels, 1x1 kernel, eight channels, zero displacement.
using namespace mlir::speir::spekernel_ext;
float x[16]{}, delta[4]{}, a[64]{};
const DeformPack2D g{1, 2, 8, 2, 1, 1, 1, 1, 1, 1, 0, 0, 64, 32, 16, 8};
scalar::spe_deform_im2col_pack_2d<Panel<float, 8, 8>>(x, delta, g, 0, 2, Panel<float,8,8>(a));
```

#### 性能说明与已知陷阱

同一个 A 块供整个 N 维复用。只允许在全 K 末尾补零，不能在每个核点的通道末尾单独补齐。
偏移值单位为像素，负坐标使用 floor。FP16 存储会在矩阵乘前发生舍入。

#### 证据

已核对声明、显式实例、选择器和 Default 调用方。单元测试覆盖带行距的输入、边界采样、尾部和输出保护区。

### `spe_im2col_2d_nc`

- 状态（Status）：已列出的 RVV 几何/dtype 组合为 `stable`
- 作用域（Scope）为 `spekernel_ext`。
- 证据：scalar 参考、RVV 特化和几何注册信息已交叉核对

#### 架构（Arch）

按架构列出代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_im2col_2d_nc<float, 3, 3, 1, 1>(...);
  template void spe_im2col_2d_nc<_spe_fp16_, 3, 3, 1, 1>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_im2col_2d_nc<float, 1, 1, 2, 2>(...);
  template void spe_im2col_2d_nc<float, 3, 3, 1, 1>(...);
  template void spe_im2col_2d_nc<_spe_fp16_, 3, 3, 2, 2>(...);
  template void spe_im2col_2d_nc<float, 7, 7, 2, 2>(...);
  template void spe_im2col_2d_nc<int8_t, 1, 1, 1, 1>(...);
  ```
RVV int8 支持的 `(kh,kw,sh,sw)` 组合包括 `(1,1,1,1)`、`(1,1,2,2)`、`(3,3,1,1)`、`(3,3,2,2)`、`(5,5,1,1)`、`(5,5,2,2)`、`(7,7,2,2)`、`(1,3,1,1)`、`(3,1,1,1)`、`(1,7,1,1)`、`(7,1,1,1)`。
它将窗口行中连续的列合并为宽字节向量复制，并合并连续填充段。1x1 且步幅为一时，一次复制整条输出行。单列窗口在相邻输出窗口之间复用输入行。
分组通道仍按像素进行向量复制，由物理像素步长决定。浮点实现保留现有窗口复用算法。仍支持分组通道和自定义行距。artifact 选择要求几何配置精确匹配。
固定几何 ABI 还要求存在显式 scalar 实例，由 `IsSpeIm2col2dNcSpecialized` 检查。
命名空间选择器能回退到 scalar 并不保证相应模板符号存在。
仅膨胀率为一还不够，未列出的几何配置使用 `spe_im2col_2d_nc_common`，在运行时指定几何参数，遵循相同的元素步长和局部输出缓冲区约定。
#### 模板参数（Template）

```cpp
template <typename T, size_t kh, size_t kw, size_t sh, size_t sw>
void spe_im2col_2d_nc(
    void *data_im, void *data_col,
    std::array<int64_t, 2> i_size,
    std::array<int64_t, 2> i_stride,
    std::array<int64_t, 2> o_start,
    std::array<int64_t, 2> o_size,
    int64_t pad_t, int64_t pad_l,
    int64_t group_channels, int64_t input_channels,
    void *pad);
```

`T` 通常为 `float` 或 `_spe_fp16_`。`kh`、`kw`、`sh`、`sw` 在编译期固定，膨胀率固定为 1。
`group_channels` 是每组的输入通道数，组数为 1 时等于 `input_channels`。

#### 接口（API）

`data_im` 是 NHWC 输入平面 `[ih, iw, input_channels]`，批次维由外层循环负责。
`i_size` 为 `{ih, iw}`，`i_stride` 为 `{ih_stride, iw_stride}`，单位是元素，连续 NHWC 通常为 `{iw * input_channels, input_channels}`。
`o_start` 是全局输出平面的起点，`o_size` 是当前 tile 的 `{oh, ow}`。
`data_col` 必须连续，逻辑形状为 `[oh*ow, kh*kw*group_channels]`。`pad` 可为空，默认填零。
输入 H/W 可以跨步，但输出临时缓冲区必须按约定连续。公共接口不保证支持别名。
拆分通道视图的 `iw_stride` 可以大于逻辑 `input_channels`。
连续复制多个窗口列必须同时满足 `group_channels == input_channels` 和 `iw_stride == input_channels`，否则按每个像素的物理步长分别收集。
scalar 模板及通用形式均遵循此规则。

#### 参考语义（ref）

```text
for each local output (lh, lw):
  for each kh/kw tap:
    if source coordinate is in bounds:
      gather group_channels values from NHWC input
    else:
      write pad value
```

#### 示例

```cpp
std::array<int64_t, 2> i_size{ih, iw};
std::array<int64_t, 2> i_stride{iw * ic, ic};
spe_im2col_2d_nc<float, 3, 3, 1, 1>(
    input_nhwc, col_tile, i_size, i_stride,
    {oh_start, ow_start}, {oh_tile, ow_tile},
    pad_top, pad_left, ic / groups, ic, nullptr);
```

#### 性能说明

组数为 1 且横向膨胀率为 1 时，可以对连续水平区间使用批量复制。分组场景只收集 `group_channels` 个通道。RVV 特化避免了运行时按几何配置派发。

#### 已知陷阱

- `i_stride` 以元素计，不要传入公共 memref 的字节步长。
- `data_col` 必须覆盖所有输出像素、卷积核采样点和填充元素。
- 此特化只支持膨胀率为 1 的情况。其他膨胀率应使用通用形式并重新核对状态。

#### 证据

scalar 参考语义、RVV 特化范围、填充行为和调度键已完成交叉核对。

### `spe_im2col_2d_nc_common`

- 状态（Status）：`stable`
- 作用域（Scope）为 `spekernel_ext`。
- 已交叉核对 17 参数 ABI 注册、标量导出与选择器。
  rvv 实例与标量参考在 K3 上逐位一致（`spacemit_ep_test_spine_kernel_ext`，含膨胀、分组视图、填充和尾块），并在 QEMU 上对 419 万组几何配置做过逐位比对。

通用 ABI 是膨胀卷积和固定模板集之外的几何配置所用的 lowering 回退路径。FP32、FP16 和 int8 均导出 scalar 和 rvv 实例。
artifact 选择器以 dtype 为键，几何配置由运行时参数指定。目标包含 rvv 实例时优先选用，回退路径为 scalar 参考实现。

**性能边界（重要）** 取决于几何配置。rvv 实例内部按运行时几何参数派发到两种实现，收益方向相反，见 `doc/benchmark.md`。

- **图像块提取**（`K == S`、无膨胀、无填充、单组）的窗口正好铺满输入，内核按源数据顺序遍历一次，形成单条顺序流。
  K3 实测相对参考实现的加速比为 **1.49~1.95x**（K=4/8/16/32）。
- **其余几何配置**（膨胀、重叠或带填充的窗口、拆分通道视图）退化为逐段复制，K3 实测比参考实现的逐段 `memcpy` **慢约 10%**。

选择器仅以 dtype 为键，无法按几何配置分流。因此整体取舍是 K=S 类几何占主导的模型有净收益，仅有膨胀类几何的模型损失约 10%。

#### 架构（Arch）

所有几何参数均在运行时指定，因此只有 dtype 决定实例化组合。

- `scalar`（语义参考）：
  ```cpp
  template void spe_im2col_2d_nc_common<float>(...);
  template void spe_im2col_2d_nc_common<_spe_fp16_>(...);
  template void spe_im2col_2d_nc_common<int8_t>(...);
  ```
- `rvv`：
  ```cpp
  template <> void spe_im2col_2d_nc_common<float>(...);
  template <> void spe_im2col_2d_nc_common<_spe_fp16_>(...);
  template <> void spe_im2col_2d_nc_common<int8_t>(...);
  ```
仅收集和搬运数据，与 scalar 逐位一致。内部有两种实现。
  - **分块路径（tiled）** 要求 `dh == dw == 1 && pad_t == pad_l == 0 && kh == sh && kw == sw`、通道块在像素内连续且整个 tile 位于界内。
    对每个输出行，按采样点行 → 输出像素的顺序遍历源，源指针每步前进一个 `kw*group_channels`，整条源行顺序读取。
    目标每步跨一个像素块 `kh*kw*group_channels`。无截断、填充段或越界判断。
  - **带边界检查的路径（guarded）** 用于其余情况。
    `dw == 1` 且通道块在像素内连续时，内部点的一整行采样点只做一次宽复制（使用 `spekernel::rvv::spe_memcpy`，即工作线程侧搬移所用的内核 ABI），边界像素含左右填充段。
    否则每个采样点做一次通道向量复制。输入行越界时一次填充整行采样点。两种实现都不复用垂直方向的行。几何参数在运行时确定，行缓存需要的临时缓冲区不在此 ABI 中。

#### 模板参数（Template）

```cpp
template <typename T>
void spe_im2col_2d_nc_common(
    void *data_im, void *data_col,
    std::array<int64_t, 2> i_size,
    std::array<int64_t, 2> i_stride,
    std::array<int64_t, 2> o_start,
    std::array<int64_t, 2> o_size,
    int64_t kh, int64_t kw, int64_t sh, int64_t sw,
    int64_t dh, int64_t dw, int64_t pad_t, int64_t pad_l,
    int64_t group_channels, int64_t input_channels, void *pad);
```

#### 接口（API）

内存布局和步长约定与特化形式相同。膨胀率改为运行时参数，采样点的输入坐标使用 `khi * dh` 和 `kwi * dw`。scalar 参考实现中 `pad` 可为空，默认填零。

#### 参考语义（ref）

```text
row = output_row * sh + khi * dh - pad_t
col = output_col * sw + kwi * dw - pad_l
gather valid group channels, otherwise write pad value
```

#### 示例

```cpp
spe_im2col_2d_nc_common<float>(
    input, col, {ih, iw}, {iw * ic, ic}, {0, 0}, {oh, ow},
    kh, kw, sh, sw, dh, dw, pad_t, pad_left, ic, ic, nullptr);
```

#### 性能说明

通用形式没有编译期特化，收益完全取决于几何配置。主要场景是 `K == S` 的图像块提取（K3 实测加速比为 1.49~1.95x），其余几何配置慢约 10%。
两条曲线都在 `doc/benchmark.md`（`spe_im2col_patch_*` / `spe_im2col_common_*`）里，引用收益时必须指明是哪一类几何配置。

#### 已知陷阱

- 收益因几何配置而异。`K == S` 的加速比为 1.49~1.95x，其余几何配置慢约 10%。不要笼统宣称“rvv 通用形式更快”。
- 步长仍以元素计，不能与公共内核的字节步长混淆。

#### 证据

通用几何配置、膨胀率、填充和默认调度行为已完成核对。

### `spe_conv2d_dw_nc` / `spe_pool2d_avg_nc` / `spe_pool2d_max_nc`

- 已列出的 scalar 参考实现和 RVV 特化状态（Status）为 `stable`（K3 实测行表单元测试 15/15、TileCompiler 端到端测试 31/31）。
- 作用域（Scope）为 `spekernel_ext`。
- 已交叉核对行表 ABI 约定、三种暂存方式（DDR 整帧 / DDR 行缓冲 / TCM 直连）、膨胀率、平均池化计入或排除填充时的除数、RVV 内部和边界路径以及 artifact 注册。

#### 模板参数（Template）

```cpp
template <typename T, size_t nb, size_t kh, size_t kw,
          size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_conv2d_dw_nc(const T *const *input_rows, void *weight, void *out,
                         int64_t input_row_count,
                         int64_t valid_w_begin, int64_t valid_w_end,
                         int64_t iw_stride, int64_t cin,
                         int64_t oh, int64_t ow,
                         int64_t oh_stride, int64_t ow_stride,
                         void *epilogue, void *pad);
template <typename T, size_t nb, size_t epilogue_type>
void spe_conv2d_dw_nc_common(const T *const *input_rows, void *weight, void *out,
                             int64_t input_row_count,
                             int64_t valid_w_begin, int64_t valid_w_end,
                             int64_t iw_stride, int64_t cin,
                             int64_t oh, int64_t ow,
                             int64_t oh_stride, int64_t ow_stride,
                             int64_t kh, int64_t kw,
                             int64_t sh, int64_t sw,
                             int64_t dh, int64_t dw,
                             void *epilogue, void *pad);
// pad 指向当前通道块的第一项，nullptr 表示存储值 0。
// dw arity 14，dw_common arity 20（将 kh/kw/sh/sw/dh/dw
// 移至运行时参数，支持任意 dilation 与非对称几何）。
// spe_pool2d_avg_nc：尾部多 int64_t count_include_pad（arity 12）；
// spe_pool2d_max_nc：无 epilogue（arity 11）。
```

#### 接口（API）

输入是**行表**。`input_rows[i]` 指向逻辑窗口行 `i` 的 `valid_w_begin` 列元素，整行图像均为填充时为 `nullptr`。
`input_row_count` 是表长（内核仅读取 `[0, (oh-1)*sh+(kh-1)*dh+1)`）。
采样点 `(ohi,khi,kwi)` 读取行 `ohi*sh+khi*dh`、列 `owi*sw+kwi*dw`，当且仅当行非空且列位于 `[valid_w_begin, valid_w_end)` 时有效。
内核从行基址偏移 `(col-valid_w_begin)*iw_stride` 取数。**无效采样点从不访问内存**。
内核不接收驻留位置或暂存方式信息，调用方将 DDR 整帧、环形行缓冲、TCM 直连统一表示为行表。

#### 参考语义（ref）

```text
dwconv: 有效 tap 进 FMA；无效 tap 贡献 pad == nullptr ? 0 : pad[c]（乘对应 tap 权重，
        与真实输入同权参与累加）；bias/clip 走尾部 epilogue。
avg:    divisor = count_include_pad ? kh*kw : 本位置有效 tap 数（零 tap 窗写 0）。
max:    有效 tap 取 max；浮点 seed = -infinity，整数 seed = dtype minimum；
        全 padding 窗得 seed。浮点 NaN 不覆盖数值，+0 优先于 -0；全 NaN 窗得 -inf。
        （pool 尚无 pad 向量，padding 语义不变）。
```

#### AveragePool 后处理约定

每种已列出的 scalar/RVV 平均池化几何配置都导出 `EPILOGUE_TYPE_NONE`（保留有符号平均值）和 `EPILOGUE_TYPE_MINMAXCLIP`（对平均值应用旧版 ReLU）。
选择器和保留的符号会区分这两个模板实例。普通 ONNX AveragePool 使用 `NONE`。填充和除数选择与激活无关。
两个实例使用相同的十二个运行时参数，步长以元素计。ReLU 在缩窄前执行有序比较 `mean < 0 ? 0 : mean`，NaN 和舍入为负零的平均值会原样通过。
接口没有运行时边界参数，有界 Clip 仍作为显式操作保留。有效列区间为空时，编译器生成空行指针。

scalar 回退路径还导出 k3s2d1 平均池化的 `float, NB=32` 和 `_spe_fp16_, NB=64` 实例，均支持两种后处理。
这与编译器按 dtype 选择的通道块大小相匹配。这种几何配置没有对应的 RVV 特化，启用 RVV 后仍走 scalar。
独立的 FP32/FP16 端到端用例仅在 x86 上验证了计入和排除填充时的行为。

#### 性能说明

浮点 AveragePool 按整次调用选择 RVV 内部或边界路径。DWConv 另提供按位置拆分的混合路径。
FP16 3x3/s1/d1 内部路径让八个相邻输出共享十个并集列的加载，使用 f16mf2 加载和 f32m1 累加器。
通过分段处理通道，在任意 VLEN 下都能将十八个活跃向量寄存器组控制在寄存器预算内。
每个输出仍按顺序以 FP32 累加采样点、以 FP32 做除法并只转换一次至 FP16 输出。边界除数不变。
浮点 DW 对 FP32/FP16 导出 NB16/32/64/128，后处理为 ADD_BIAS_MINMAXCLIP，支持 3x3/s1,s2、5x5/s1,s2、7x7/s1 和 3x3/s1/d2。
RVV 选择器和内核均拒绝打包 NB 大于 `min(128, 2 * VLEN_bits / element_bits)` 的情况。
NB 有效时，依据实际 `cin` 选择 FP32 m1/m2 并处理 8/4 个相邻输出，或选择 FP16 mf2/m1/m2 并扩宽至 FP32 累加，处理 8/4/2 个输出。
即使有通道尾部，打包的采样点步长仍为 NB。

有符号 DW REQUANT 见[量化逐通道卷积](#dense-depthwise-and-matrix-vector-requantization)。
MaxPool 对每个输出行分类，在完全有效的连续列区间内沿用已有的成对内部循环。仅左右边缘及缺少采样点的行使用边界循环。
此规则适用于 f32/f16/i8，行表 ABI 不变。下列浮点数据来自历史测量，不能代表当前 int8 性能。测量环境为 K3、16x16x32，记录内核耗时。

- 内部路径（interior）要求整次调用全部有效，即所有行非空、`valid_w_begin==0` 且覆盖完整列跨度。
  最大池化 f32 5.67us / f16 8.70us，平均池化 f32 24.6us / f16 39.5us，逐通道卷积 f32 6.19us / f16 8.58us，与 v1 稠密整帧内核持平（最大池化 f32 5.76，平均池化 f16 42.5）。
  池化在列格点对齐（`sw%dw==0`）时，相邻输出列共享采样列加载。
- 混合路径（hybrid）在整次调用不满足内部路径条件时按位置切分。**密集性是逐输出位置的性质**。
  输出列 `owi` 密集，当且仅当其整个采样列跨度落在 `[valid_w_begin, valid_w_end)` 内。
  输出行 `ohi` 密集，当且仅当其 kh 个行表项全部非空。
  每行的密集中段走内部路径的列级联，行指针按 `-valid_w_begin*iw_stride` 重新定位到窗口列 0。仅左右边界列和含空行的行走边界路径。
  SAME 填充使编译器折叠的整行调用恒有 `valid_w_begin>0`，此前整次调用都走边界路径，导致 MobileNetV2 的逐通道卷积单算子比 Default 实现慢 2-4x，切分后恢复到 1.0-2.5x。
- 边界路径（edge）处理空行和截断的列范围。最大池化 f32 为 19.4us，逐通道卷积 f32 为 25.8us。通过算术推导有效 kwi 区间，无采样点数组。
  比内部路径多出的开销用于保证边界语义正确。v1 没有边界路径，将填充零当作数据计算。

#### 已知陷阱

- TileCompiler 生成的行表为静态 `std::array<const T*, N>`。
  调用点的临时量经 `.data()` 传出退化后的指针，临时量的生命周期覆盖整个调用表达式。原生派发在 ReDispatch 中为每个工作线程规划运行时行表容量。
  每个指针指向一行 `[W, C]` 输入，N 由调用的输出行数决定（`(oh-1)·sh+(kh-1)·dh+1`，可超过卷积核高度）。
  调用方必须保证 `input_row_count` 覆盖几何配置触及的行数。
- 判定能否使用内部路径时，**所需行数从 `oh` 推导，所需列数从 `ow` 推导**（`WindowFullyValid`）。
  历史版本两者都从 `ow` 推导，使 `oh != ow` 的全有效窗口（含编译器生成的 oh==1 宽调用和多行宽块调用）被误判并进入边界路径，数值正确但慢数倍。
  Max 的 RVV 内核在每行内切分内部和边界路径。
  浮点 Avg 的 `WindowFullyValid` 仍按整次调用判定，且要求 `valid_w_begin == 0`。
  因此 Avg 调用方应分离填充边界，并将内部行指针重定位到首个窗口对应的输入列。仅传入负的 begin 无法进入内部路径。
  INT8 Avg 按窗口收集有效采样点，不使用这项整次调用快速路径判断。
- **权重是补齐后的 `[kh, kw, nb]` 通道块**（打包权重的逐块平面，尾块补零）。
  内核采样点步长为模板参数 `nb`，只读每个采样点的前 `cin` 个通道。逐块暂存时须复制整块，不能按 `c_count` 截断，否则尾块的采样点会交错排错。
  144 通道的形状曾出现整个尾块计算错误，因后继的 1x1 投影稀释了误差而长期未被发现。
- `iw_stride` 是相邻逻辑 W 列之间的元素步长（暂存帧取 c_count，直连视图取物理 W 步长），与 v1 的收集步长含义不同。
- 膨胀率（`dh/dw`）是模板参数，选择器以完整有效几何配置为键，膨胀调用不会落到稠密采样点实例。
  对于上述 6 组固定几何配置以外的任意正整数 `(kh, kw, sh, sw, dh, dw)`（含任意 `dilation` 和非对称几何配置），`SupportsSpeConv2dDwNcCommon` / `SelectSpeConv2dDwNcCommonNs` 路由到 `spe_conv2d_dw_nc_common<T, nb, epilogue_type>`。
  RVV 按水平有效采样点区间 `[k_lo, k_hi)` 保持不变的连续段分解执行，在段内将填充贡献提到循环外，使用无边界分支的多输出向量块。

#### 证据

scalar 参考实现和 RVV 特化均与独立的朴素实现逐点比较，覆盖稠密行、W 轴跨步行、环形行布局、空行、计入或排除填充、-inf 输入、通道尾块，以及步幅 2 或膨胀率 2 的几何配置。
TileCompiler 的端到端测试（DDR 整帧、行缓冲和 TCM 直连三种暂存方式）在 K3 实测通过。

### `spe_conv2d_gdw_nc` / `spe_conv2d_gdw_pack_weight`

- 状态（Status）：已列出组合的 scalar 参考实现和 RVV 特化为 `stable`（K3 实测 `spacemit_ep_test_spine_kernel_ext` GDW 用例、TileCompiler AOT EPC 4/4 及 FastVLM 512 FP16 端到端验证通过）。
- 作用域（Scope）：`spekernel_ext`。
- 适用于 `group == C_in` 且 `C_out == C_in * mult`（`mult ∈ {2, 4}`，逻辑权重 `[C_in * mult, 1, KH, KW]`）的二维及升维一维分组 depthwise 卷积。

#### 模板参数（Template）

```cpp
template <typename T, size_t nb, size_t mult, size_t epilogue_type>
void spe_conv2d_gdw_nc(const T *const *input_rows, void *weight, void *out,
                       int64_t input_row_count,
                       int64_t valid_w_begin, int64_t valid_w_end,
                       int64_t iw_stride, int64_t cin,
                       int64_t oh, int64_t ow,
                       int64_t oh_stride, int64_t ow_stride,
                       int64_t kh, int64_t kw,
                       int64_t sh, int64_t sw,
                       int64_t dh, int64_t dw,
                       void *epilogue, void *pad);

template <typename T>
void spe_conv2d_gdw_pack_weight(void *weight, void *packed,
                                int64_t ic, int64_t kh, int64_t kw,
                                int64_t nb, int64_t multiplier);
```

- 导出集合（scalar 与 rvv 各 16 个计算实例，共 32 个）：
  - `float`：`nb ∈ {16, 32}` × `mult ∈ {2, 4}` × `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP`（`float` 禁用 `nb = 64`）。
  - `_spe_fp16_`：`nb ∈ {16, 32, 64}` × `mult ∈ {2, 4}` × `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP`。
  - `int8_t`：`nb ∈ {16, 32, 64}` × `mult ∈ {2, 4}` × `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT`。
- `spe_conv2d_gdw_pack_weight<T>` 仅提供 `scalar` 预处理实现（`float` / `_spe_fp16_` / `int8_t`），`SupportsSpeConv2dGdwPackWeight` / `SelectSpeConv2dGdwPackWeightNs` 在所有目标上均返回 `scalar`。
- RVV 容量约束：`GdwChannelCapacity(vlen_bits, element_bits)` 按 32 位累加器 `LMUL <= 2` 限制 `nb <= min(element_bits == 32 ? 32 : 64, VLEN_bits / 16)`（例如 VLEN=256 对 FP32/FP16/INT8 均允许 NB16；VLEN=1024 允许 FP32 NB16/32、FP16/INT8 NB16/32/64）。

#### 接口与数据布局（API & Layout）

- 行表契约与 `spe_conv2d_dw_nc_common` 完全一致：20 个运行时参数，步幅以元素计；`cin` 是当前块的实际**输入**通道数（`1 <= cin <= nb`），对应输出通道数为 `cin * mult`；无效采样点绝不解引用 `input_rows`，贡献 `pad == nullptr ? 0 : pad[c]`（`pad` 长度为 `cin`，按输入通道索引）。
- **权重布局**：`spe_conv2d_gdw_pack_weight` 将逻辑 `[IC * M, 1, KH, KW]`（或一维 `[IC * M, 1, KW]`，视作 `KH = 1`）重排为 `[NC, KH, KW, M, NB]`（`NC = ceil(IC / NB)`），索引满足：
  `packed[((((b * kh + khi) * kw + kwi) * M + m) * NB) + c] = (b * NB + c < IC) ? weight[((b * NB + c) * M + m) * kh * kw + khi * kw + kwi] : 0`。
  单次计算调用消费连续的一个 `[KH, KW, M, NB]` 块，采样点步长为 `M * NB`、`m` 轴步长为 `NB`。
- **输出与尾处理参数布局**：
  - `out` 指向当前块首个输出通道 `(b * NB) * M`，像素内通道按交错顺序写入：`out[ohi * oh_stride + owi * ow_stride + cc * M + m]`（`0 <= cc < cin`, `0 <= m < M`）。
  - `epilogue->parameters.AddBias.bias` 与 INT8 `ReQuantAndDeQuant.scale` 按逻辑输出通道寻址（调用方指向块首偏移 `(b * NB) * M`，内核读取 `cc * M + m`）。
  - INT8 `epilogue->parameters.MMT4D.cols_sum` 由 `pd_op.col_sum(weight_format="nc_kh_kw_m_nb")` 生成，采用与权重一致的块内解交错布局 `[NC, M * NB]`（调用方指向块首偏移 `b * M * NB`，内核读取 `m * NB + cc`）。

#### 已知陷阱

- 必须整块搬运 `[KH, KW, M, NB]` 权重平面，不能按 `cin` 截断，否则破坏尾块内 `m * NB` 与采样点步长。
- TileCompiler C 轴切分和块对齐均以输出通道粒度 `oc_block = nb * mult` 为单位，保证 `tile_c.begin % (nb * mult) == 0` 且 `tile_c.size % mult == 0`。

### `spe_conv2d_dw_nc`

- 已列出的 RVV `nb=32` 组合状态（Status）为 `stable`（**旧版 v1**，TileCompiler 已迁移到 v2 行表 ABI，此内核仅为已有的 v1 生成物保留）。
- 作用域（Scope）为 `spekernel_ext`。
- 已交叉核对逐通道卷积参考实现、RVV 特化、后处理和注册信息。

#### 架构（Arch）

按架构列出代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_conv2d_dw_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_conv2d_dw_nc<_spe_fp16_, 32, 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_conv2d_dw_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_conv2d_dw_nc<_spe_fp16_, 32, 3, 3, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  template void spe_conv2d_dw_nc<float, 32, 5, 5, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(...);
  ```
#### 模板参数（Template）

```cpp
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw,
          size_t epilogue_type>
void spe_conv2d_dw_nc(void *in, void *weight, void *out,
                      int64_t ih, int64_t iw, int64_t cin,
                      int64_t oh, int64_t ow,
                      int64_t ih_stride, int64_t iw_stride,
                      int64_t oh_stride, int64_t ow_stride,
                      void *epilogue);
```

`nb` 是向量或通道块大小，`cin` 是运行时实际通道数，不能超过 `nb`。
`weight` 按补齐后的 `[kh, kw, nb]` 布局保存当前通道块（打包权重的逐块平面，尾块补零）。
内核采样点步长为模板参数 `nb`，只读每个采样点的前 `cin` 个通道。

#### 接口（API）

输入是已准备好的 `[ih, iw, cin]` 感受野，输出是 `[oh, ow, cout]` 视图。四个 H/W 步长都以元素计。
后处理指针解释为 `spe_epilogue_params_t<float> *`。偏置为 f32，可以为空，限幅边界从 `MinMaxClip` 读取。
后处理指针为空表示无偏置且不限制范围。内部使用 float 累加，写回时转换为 `T`。

#### 参考语义（ref）

```text
for each output pixel and channel c:
  acc = sum input[pixel + tap, c] * weight[tap, c]
  acc += bias[c] when supplied
  clamp when requested
  output[pixel, c] = cast<T>(acc)
```

#### 示例

```cpp
spe_conv2d_dw_nc<float, 32, 3, 3, 1, 1,
                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>(
    tile_input, packed_weight, output,
    ih, iw, std::min<int64_t>(cin, 32), oh, ow,
    iw * 32, 32, ow * 32, 32, &epilogue_params);
```

边界和填充应预先由 `spe_tile_cpy_nc` 处理，此计算内核不做边界判断。

#### 性能说明

RVV 将通道循环向量化，按 `cin` 截断尾部通道。显式输入输出步长允许在完整张量视图与 tile 局部临时缓冲区之间切换。

#### 已知陷阱

- 步长以元素计，不能使用字节数。
- `cin` 是当前 tile 的实际尾部大小；不能对所有 tile 都传 `nb`。
- 同一后处理组合通过运行时字段覆盖仅加偏置、仅限幅、加偏置并限幅三种形式，不存在独立的 `ADD_BIAS` 特化。

#### 证据

逐通道卷积计算、尾部通道、后处理和填充前置条件已完成核对。

### `spe_pool2d_avg_nc`

- 状态（Status）：已列出的 RVV 组合为 `stable`；通用形式为 `unverified`
- 作用域（Scope）为 `spekernel_ext`。
- 已交叉核对平均池化参考实现、RVV 组合、步长和后处理。

#### 架构（Arch）

按架构列出代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_pool2d_avg_nc<float, 32, 2, 2, 2, 2, EPILOGUE_TYPE_NONE>(...);
  template void spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>(...);
  template void spe_pool2d_avg_nc<_spe_fp16_, 32, 3, 3, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>(...);
  ```
#### 模板参数（Template）

```cpp
template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw,
          size_t epilogue_type>
void spe_pool2d_avg_nc(void *in, void *out,
                       int64_t ih, int64_t iw, int64_t cin,
                       int64_t oh, int64_t ow,
                       int64_t ih_stride, int64_t iw_stride,
                       int64_t oh_stride, int64_t ow_stride);
```

#### 接口（API）

输入是已准备好的稠密感受野，输出是 NHWC tile。H/W 步长以元素计。平均值严格以 `kh * kw` 为除数。
填充区域已由前置 tile 阶段填零，边界窗口不会改变除数。当前 RVV 的限幅组合会按运行时字段执行裁剪。

#### 参考语义（ref）

```text
for output pixel and channel:
  sum all kh*kw input taps
  output = sum / (kh*kw)
  optionally clamp
```

#### 示例

```cpp
spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>(
    tile_input, output, ih, iw, cin, oh, ow,
    iw * 32, 32, ow * 32, 32);
```

#### 性能说明

RVV 在通道维度上向量化，并在 3x3 路径中合并相邻输出列。稠密 tile 使内层循环无需重复判断边界。

#### 已知陷阱

- 步长以元素计。
- 填充区补零，边界窗口不减少除数。
- 通用运行时几何必须重新确认注册信息。

#### 证据

平均池化的除数、填充、限幅和目标特化已完成核对。

### `spe_pool2d_max_nc`

- 已列出的 RVV 组合状态（Status）为 `stable`，通用形式为 `unverified`（**旧版 v1**，编译器已迁移至 v2 行表 ABI）。
- 作用域（Scope）为 `spekernel_ext`。
- 已交叉核对最大池化参考实现、RVV 组合、步长和后处理。

#### 架构（Arch）

按架构列出代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_pool2d_max_nc<float, 32, 2, 2, 2, 2, EPILOGUE_TYPE_NONE>(...);
  template void spe_pool2d_max_nc<float, 32, 3, 3, 2, 2, EPILOGUE_TYPE_NONE>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_pool2d_max_nc<float, 32, 3, 3, 1, 1, EPILOGUE_TYPE_NONE>(...);
  template void spe_pool2d_max_nc<_spe_fp16_, 32, 3, 3, 2, 2, EPILOGUE_TYPE_NONE>(...);
  ```
#### 模板参数（Template）

模板参数与 `spe_pool2d_avg_nc` 相同，函数名改为 `spe_pool2d_max_nc`，并使用已登记的最大池化后处理组合。

#### 接口（API）

H/W 步长以元素计。输入是稠密感受野，输出为每个窗口的最大值。某些后处理组合会额外执行零截断，具体由模板位掩码决定。

#### 参考语义（ref）

```text
acc = lowest representable value
for each tap: acc = max(acc, input[tap])
optionally acc = max(acc, 0)
store acc
```

#### 示例

```cpp
spe_pool2d_max_nc<float, 32, 3, 3, 2, 2, EPILOGUE_TYPE_NONE>(
    tile_input, output, ih, iw, cin, oh, ow,
    iw * 32, 32, ow * 32, 32);
```

#### 性能说明

RVV 向量化通道维度，稠密 tile 使内层循环无需边界判断。

#### 已知陷阱

- `EPILOGUE_TYPE_NONE` 和带零截断的组合是不同模板特化。
- 不要把公共内核的字节步长直接传给这里的元素步长参数。

#### 证据

最大值语义、零截断、步长单位和目标特化已完成核对。

<a id="extension-reductions"></a>

### 扩展归约

`spekernel_ext::scalar` 和 `spekernel_ext::rvv` 共用一套接口。以下两种签名分别以普通归约和量化归约为例，操作类型通过 `mlir::speir::spekernel::spe_reduce_op` 模板参数指定。各输入、输出 memref 依次展开为基址、字节偏移和两个字节步长组成的数组引用。

```cpp
template <typename in_type, typename out_type, mlir::speir::spekernel::spe_reduce_op op>
void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c, int64_t n);

template <typename in_type, typename out_type, mlir::speir::spekernel::spe_reduce_op op>
void spe_reduce_quantize_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                            MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                            int64_t c, int64_t n, float in_scale,
                            int32_t in_zero_point, float out_scale,
                            int32_t out_zero_point);
```

| 布局 | 输入 | 归约 N | 输出 |
| --- | --- | --- | --- |
| `_nc` | `[n,c]` | 每列累积 n 行 | c 个值 |
| `_cn` | `[c,n]` | 每行累积 n 列 | c 个值 |

始终先传输出元素数 `c`，再传归约长度 `n`，两者为正。分块起点由调用者在字节偏移中定位一次。输出 `i` 写入 `out_offset + i * out_stride[0]`。要求存储有效、自然对齐且读写范围分离。无需工作区或内核间同步。旧版扩展核调用需重新编译，包括引用它们的 EPC bundle。第三方 `spekernel` 的按操作命名接口（`spe_reduce_{sum,avg,max}_{nc,cn}`）独立维护。

**普通归约**包含 `spe_reduce_{nc,cn}<T, T, op>`，其中 `op` 为 `ReduceSum`、`ReduceMean`、`ReduceMin` 或 `ReduceMax`。四种操作均支持 F16、F32、F64 以及有符号和无符号 8/16/32/64 位整数。内轴连续，输入行跨度按 `in_stride[0]`，输出连续。整数 Sum 按元素位宽取模。整数 Mean 在足够宽的累加器中求和后向零截断。浮点 Min/Max 以数据作初值，单侧 NaN 取数值，全 NaN 输出 NaN。浮点 Sum/Mean 的标量参考用 double 累加，RVV 对 F16 使用 F32 累加，向量归约顺序可能带来舍入差异。

`ReduceL2` 也使用上述普通归约接口，仅支持 F16→F16 和 F32→F32。沿 N 归约输出 C 个范数，NC 的每列或 CN 的每行独立计算。每 256 项以内用 F32 累加平方和，块间以 F64 合并以降低长轴舍入误差，最终以 F32 开方并转换到输出类型。调用方无需提供工作区。扩展核的 N 表示归约轴，与公共 `spe_reduce_L2_nc` 和 `spe_reduce_L2_cn` 中的 C 对应。

**量化归约**包含 `spe_reduce_quantize_{nc,cn}<I, O, op>`，其中 `op` 为 `ReduceMean` 或 `ReduceSum`。输入为 I8，输出 I8。`ReduceMean` 另支持 F16、F32 输出。先完整累加，减 `n * in_zero_point`，`ReduceMean` 再计入除数 n。输出 I8 时将输入 scale、除数和输出 scale 合并后乘以中心化的和，按最近偶数舍入，再加输出零点并饱和。实数输出忽略输出编码。编码 scale 为有限正数，零点在 I8 范围内。必须满足 `255*n <= INT64_MAX`。通用正步长或较长归约由标量 I64 处理，RVV 要求连续内轴、连续输出和 `255*n <= INT32_MAX`。

当 `c == 1` 且 `in_stride[0] == sizeof(in_type)` 时，NC 的单列在内存中等价于 CN 的单行。普通归约在核内复用 CN 计算。量化归约沿用原有向量化条件和标量回退，符合条件时 RVV 复用 CN。浮点求和与平均的累加顺序及舍入可能随之变化。

RVV 的 F16/F32 Sum 和 Mean 在 NC 沿输出方向分片，双链累加并预载完整行组。CN 交错处理两行，在尾条保留有效部分和。I8 量化归约对每个 I16 通道最多累加 256 项，扩宽到 I32 后合并。分块不改变入参、量化顺序或调用者的内存要求，末行后无需额外可读空间。测量方法见[归约基准](../../spine_kernel_ext/benchmark.md#rvv-reduction-matrix)。

如下非方阵可以区分两个方向。

```cpp
float x[]{1, 2, 3, 10, 20, 30}, columns[3], rows[2];
namespace ref = mlir::speir::spekernel_ext::scalar;
using mlir::speir::spekernel::spe_reduce_op;
ref::spe_reduce_nc<float, float, spe_reduce_op::ReduceSum>(x, 0, {12, 4}, columns, 0, {4, 4}, 3, 2);
ref::spe_reduce_cn<float, float, spe_reduce_op::ReduceSum>(x, 0, {12, 4}, rows, 0, {4, 4}, 2, 3);
// columns = {11,22,33}, rows = {6,60}.
```

`spe_kernel_ext.h` 直接提供函数模板声明。`spe_kernel_ext_common_inner.h` 保存实现间共享的类型清单、布局规则与实例化。`src/{scalar,rvv}/spe_reduce.cc` 与 `spe_reduce_quantize.cc` 实现计算。`spe_kernel_artifacts.cc` 在选择 ISA 前检查 dtype 与 `op` 组合。测试见 `spe_kernel_ext_reduce_test.cc`、`spe_reduce_quantize_test.cc` 和 `spine_kernel_artifacts_test.cc`。

### `spe_mv_v2`

作用域为 `spekernel_ext`。FP32/FP16 都以 FP32 累加。偏置可为空，使用计算类型 `T`，与 MMT4D 后处理使用 FP32 偏置的约定不同。

```cpp
template<class V, class W, class Out, size_t Epilogue>
typename MvSignature<V, W>::type spe_mv_v2(V vec,
               W weight, const MvBias<W>* bias, Out* out,
               int64_t k, int64_t m, void* epilogue);
```

`Panel<T,R,C,Perm>` 是扩展库的 `PackedPtr` 别名。Perm 默认为 false，使用 `Tile2D<R,C>`。true 表示 `Tile2D_T<R,C>`。V 和 W 分别指定向量与权重视图。两者都只读且元素类型必须相同，V 目前只支持 1×1。I8 的显式偏置为 FP32，优先于后处理参数中的偏置。

`vec[k]`、可选的 `bias[m]` 和 `out[m]` 均按实际逻辑大小存储。
打包权重分别有 `nc=ceil(m/nb)` 和 `kc=ceil(k/kb)` 个块。
`Conv2dMmt4dPackWeightOp` 初始化器保留长度为一的前导分组轴。支持的浮点后处理为 NONE 和 MINMAXCLIP。
限幅从 `spe_epilogue_params_t<float>` 读取参数，参数为空时使用 `T` 的取值范围。

| 布局 | FP32 | FP16 |
| --- | --- | --- |
| 行优先 `[m,k]`，`1,1,...,false` | RVV / scalar | IME2 / RVV / scalar |
| `[nc,kc,32,8]`，`32,8,...,false` | 未注册 | IME2 / scalar |
| `[nc,kc,8,16]`，`16,8,...,true` | RVV / scalar | 未注册 |
| `[nc,kc,8,32]`，`32,8,...,true` | 未注册 | RVV / scalar |

选用 IME2 需要已注册的 VLEN=1024 artifact。
共享的 SE 特化在 IME2/VLEN1024 目标上为 FP16 选择 K 为最内层的打包布局，否则选择 32x8 内层转置打包。
FP32 使用 16x8 内层转置打包。此决定只依赖目标，后续 artifact 选择必须保持已准备的布局，包括回退到 scalar 时。
原生和 TileCompiler 调用方均验证完整打包几何配置并显式传递布局。
`perm_inner=false` 在 `nb=kb=1` 时表示行优先，对打包权重则表示最内层为 K。`true` 表示打包权重最内层为 N。
IME2 仅提供 `false` 特化。调用方和已有的 AOT 模块需使用四个模板实参重新构建。

对逻辑权重 `[n,i]`，perm_inner 为 true 时的寻址公式是 `(((n/nb)*kc+i/8)*8+i%8)*nb+n%nb`。
RVV 将一个输入标量广播到连续的输出通道向量元素上。FP16 使用扩宽 FMA，之后加偏置并按需限幅。
只读取有效 K、写入有效 M，无需在运行时重新打包权重，输入、偏置和输出也无需填充。四个独立的 K 累加器隐藏 FMA 延迟。
若核心的 FP32 VLMAX 能覆盖对应 dtype 的 NB，则使用 LMUL=1。更窄的核心使用 LMUL=4 处理同一逻辑块。两者使用完全相同的存储布局。

```cpp
using W = ConstPackedPtr<float, Tile2D_T<16,8>>;
using V = ConstPackedPtr<float, Tile2D<1,1>>;
rvv::spe_mv_v2<V, W, float, EPILOGUE_TYPE_NONE>(
    V(vec), W(packed_weight), bias, out, k, m, nullptr);
```

接口约定测试 `spe_kernel_ext_packed_mv_test.cc` 覆盖 scalar/RVV 的独立逻辑参考、K/M 尾部、偏置、限幅和输出保护区。
artifact 选择测试保留旧布局的反例。SE 集成测试检查初始化打包与前向 `spe.perm_inner` 是否一致。
基准测试在相同几何配置和测量规则下比较行优先与打包布局的 MV。

**量化 MV**　`Lhs=Rhs=int8_t`、`perm_inner=false` 时，140 输出 INT8，138 输出 FP16 或 FP32。无 HP 变体。Scalar 支持行主序及 16×8、32×8、32×16，RVV 使用行主序，IME1 和 IME2 分别使用 16×8 和 32×16。打包权重按 [NC,KC,NB,KB] 为尾块留足空间。输入向量只读取 K 个元素。

Scalar 直接以 INT64 累加。RVV 和 IME 每段最多计算 65536 个 K 元素，再以 INT64 汇总。IME 在寄存器中拼接各累加器的首行并完成后处理。所有路径都支持可选的逐列修正和单行修正。缩放和偏置为连续的 FP32 向量，显式偏置优先。138 先在实数域裁剪再转换，140 采用现有再量化舍入和饱和规则。覆盖见 `test/spine_kernel_ext/spe_kernel_ext_quantized_mv_test.cc`。SE 和 LSTM 继续采用浮点 MV，M=1 的 MatMul 保留已有矩阵派发。

### `spe_tile_cpy_nc`

- 二维 float/fp16 组合的状态（Status）为 `stable`。
- 作用域（Scope）为 `spekernel_ext`。
- 已交叉核对边界复制、填充、二维实现和目标组合。

#### 架构（Arch）

按架构列出二维显式实例，`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_tile_cpy_nc<float, 2>(...);
  template void spe_tile_cpy_nc<_spe_fp16_, 2>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_tile_cpy_nc<float, 2>(...);
  template void spe_tile_cpy_nc<_spe_fp16_, 2>(...);
  ```
#### 模板参数（Template）

```cpp
template <typename T, size_t rank>
void spe_tile_cpy_nc(void *in, void *out, void *pad,
                     int64_t in_channel, int64_t out_channel,
                     std::array<int64_t, rank> in_size,
                     std::array<int64_t, rank> in_stride,
                     std::array<int64_t, rank> tile_start,
                     std::array<int64_t, rank> tile_size);
```

#### 接口（API）

二维情况下，`in` 是已定位到通道起点的 NHWC 输入，`out` 为稠密的 `[tile_h, tile_w, out_channel]`。
`in_size`、`in_stride`、`tile_start` 和 `tile_size` 都表示以元素计的坐标或数量。`pad` 可为空，默认填零。
H/W 越界位置使用填充值，合法位置复制连续的 `out_channel` 个通道。

#### 参考语义（ref）

```text
for local h,w:
  if global h,w is in bounds: copy out_channel input values
  else: fill output channel block with pad
```

#### 示例

```cpp
spe_tile_cpy_nc<float, 2>(
    input, scratch, &zero, 0, 32,
    {input_h, input_w}, {input_w * input_channels, input_channels},
    {output_h_start - pad_top, output_w_start - pad_left},
    {tile_h, tile_w});
```

#### 性能说明

先用该内核处理边界并生成稠密 tile，再调用逐通道卷积或池化，可让后续计算的内层循环避免边界分支。

#### 已知陷阱

- `in_stride` 是元素单位。
- `out_channel` 同时决定复制通道数和稠密输出行宽，必须与后续计算内核的尾部约束一致。
- `tile_start` 可以为负值，这正是产生填充的方式。

#### 证据

边界坐标、默认填充值、输出布局和秩限制已完成核对。

### `spe_layernorm_nc`

浮点实现采用 `spe_kernel_ext_common_inner.h` 中定义的编译期归一化策略。详见[共享实现](normalization.md)。
- 状态（Status）：`stable`
- 作用域（Scope）为 `spekernel_ext`。
- 证据：`inc/spe_kernel_ext.h` 声明、`src/scalar/spe_norm_nc.cc` 与 `src/rvv/spe_norm_nc.cc` 实现、
  `spe_kernel_artifacts.cc` 对 `float` / `_spe_fp16_` 两个实参在 scalar 与 rvv 两个命名空间下的注册一致
- 语义分类：nn

#### 架构（Arch）
- `scalar`：`template void spe_layernorm_nc<float>(...)`、`< _spe_fp16_ >(...)`
- `rvv`：同两种模板实参；两行并行归约并共享 gamma / beta，奇数末行单独处理。输入、输出按各自通道步长选择连续或跨步访存；f16 载入即加宽到 f32、写回时收窄。
- 按 dtype 在 scalar / rvv 之间调度与回退，无 IME 路径。

#### 模板参数（Template）
- `in_type`：`float` 或 `_spe_fp16_`（`static_assert` 限定）。gamma / beta 与输入同类型，归约与归一化在 f32 上做。

#### 接口（API）
```cpp
template <typename in_type>
void spe_layernorm_nc(void *  in,     int64_t in_offset,     int64_t in_row_stride,  int64_t in_chan_stride,
                      void *  gamma,  int64_t gamma_offset,
                      void *  beta,   int64_t beta_offset,
                      void *  out,    int64_t out_offset,    int64_t out_row_stride, int64_t out_chan_stride,
                      int64_t n,      int64_t c,             float   epsilon, void * workspace);
```
- 输入输出：`n` 行 × `c` 通道的二维视图。核内不假设哪个轴是哪个——一行是调用方拍平出来的。
- 所有步长与偏移量**均以字节计**。`in_chan_stride` / `out_chan_stride` 必须为正。
- 连续性为 `strided`。同一内核通过通道步长支持两种布局。通道在末尾时取元素大小（如 f32 为 4），通道在前时取归约维长度。
- 对齐与有效范围：`n > 0`、`c > 0`、`epsilon >= 0`。
- gamma / beta：各 `c` 个元素的**稠密**每通道向量，所有行共享；`beta == nullptr` 表示不加偏置。
- 末尾的工作区参数 `workspace` 为保留参数，目前未使用，可为空。无填充或后处理参数。
- 支持输入输出地址、偏移量、各步长完全相同的原地调用。不支持部分重叠、逻辑行重叠或输出覆盖 gamma / beta。

#### 参考语义（ref）
```text
for row in [0, n):
    mean = sum_c(x[row, c]) / c
    var  = sum_c(x[row, c]^2) / c - mean^2
    y[row, c] = (x[row, c] - mean) / sqrt(var + eps) * gamma[c] + (beta ? beta[c] : 0)
```
采用 spine-kernel NC 实现的 `E[x^2] - mean^2` 算法。
在一次遍历中用 FP32 累加总和与平方和，再乘 FP32 的 `1/c` 得到两个矩。
`c > 1` 时，方差相减、加 epsilon、开平方与求倒数均用双精度计算，标准差的倒数再转回 FP32。归一化和仿射运算使用 FP32。
RVV 使用有序向量归约，scalar 的累加顺序不同，不承诺逐位相同。`c == 1` 时沿用上游 scalar 回退逻辑，方差与平方根使用 FP32。
若输入及平方均有限且 epsilon 为正，输出为 beta（无 beta 时为零）。epsilon 为零时可能产生 NaN。

此实现不再承诺中心化方差的数值稳定性：大均值、小方差输入可能丢失方差信息，
舍入所得负方差不做截断，可能产生 NaN。与 ONNX 中心化算子链存在浮点数值差异。

#### 示例
```cpp
// channels-last [1,197,768] axis=2：rows = 197，row_pitch = 768*sizeof(T)，chan_stride = sizeof(T)
spekernel_ext::rvv::spe_layernorm_nc<float>(x, 0, 768 * 4, 4, g, 0, b, 0, y, 0, 768 * 4, 4, 197, 768, 1e-6f, nullptr);
// channels-first [1,768,197] axis=1：rows = 197，row_pitch = sizeof(T)，chan_stride = 197*sizeof(T)
spekernel_ext::rvv::spe_layernorm_nc<float>(x, 0, 4, 197 * 4, g, 0, b, 0, y, 0, 4, 197 * 4, 197, 768, 1e-6f, nullptr);
```

#### 性能说明
- 每行读取两遍（矩归约、归一化写回），写入一遍，不分配临时缓冲区。连续通道使用 `vle/vse`，跨步通道使用 `vlse/vsse`。两行并行以隐藏归约依赖并复用仿射参数。

#### 已知陷阱
- `E[x^2] - mean^2` 的消减误差是上游算法的数值限制；不能用中心化平方和参考要求大均值输入逐位一致。
- gamma / beta 必须是稠密的 `c` 元素缓冲，带步长的每通道参数不被支持。
- `in` 与 `out` 不得部分重叠（写回会覆盖尚未读到的行数据）。

#### 证据
- 声明（`inc/spe_kernel_ext.h`）、实现（scalar / rvv）、注册（`spe_kernel_artifacts.cc`）三者已交叉核对。

## spe_direct_conv2d_pack

**作用域**为 `spekernel_ext`，**状态**为 `stable`。选择特化实例时，必须满足下表中的目标能力和向量寄存器宽度要求。

| 元素类型 | MB × KB | 可用实现 |
| --- | --- | --- |
| INT8 | 8 × 8 | scalar, RVV VLENB32 |
| INT8 | 16 × 16 | scalar, RVV VLENB32, IME2 VLENB128 |
| FP16 | 16 × 8 | scalar, IME2 VLENB128 |

```cpp
template<class Dst>
void spe_direct_conv2d_pack(const typename Dst::raw_elem_t *data_im, Dst data_col,
                            std::array<int64_t, 2> i_size, std::array<int64_t, 2> i_stride,
                            std::array<int64_t, 2> o_start, std::array<int64_t, 3> o_size,
                            int64_t pad_t, int64_t pad_l, int64_t input_channels, const typename Dst::raw_elem_t *pad);
```

`data_im` 指向一个 NHWC 平面，`i_size = {ih, iw}`，通道连续，H/W 步长以元素计。
`data_col` 拥有独立连续的 `[kh, mc, kc, mb, kb]` 缓冲区，`o_size = {kh, mc, kc}`。
打包后的元素 `[y, m, k, i, j]` 从图像坐标 `(o_start[0] - pad_t + y, o_start[1] - pad_l + m*mb + i, k*kb + j)` 读取。
越界位置使用单个 `T` 类型的填充值，由 `pad` 指向，指针为空时填零。这也适用于额外物理块的所有向量元素。输出为空时两个缓冲区都不访问。
窗口内没有可读输入时，只填充输出。

包装函数将字节步长和两个物理块数传给对应架构、相应类型的 `spe_pack_v2` 或 `spe_pack_slide_v2`。
左侧需要完全填充的块直接填充，因此滑动打包只处理余下的部分块。每个实例使用一个标量填充值，不分配临时缓冲区。

<a id="qdq-extension-kernels"></a>

### QDQ 扩展内核

- 下列显式 scalar 组合状态为 `stable`。其声明、实现和 artifact 选择器一致，主机端的接口约定测试覆盖算术运算和内存布局。此处不给出 RVV 性能结论。
- 作用域为 `spekernel_ext`，命名空间为 `mlir::speir::spekernel_ext::scalar`。
- 激活和权重采用有符号 i8，缩放系数为 f32，显式指定零点。量化时，**先**将归一化实数值舍入到最近整数，等距取偶数，再加输出零点，最后饱和到 i8。
  因此不得将奇数零点折叠进舍入表达式。调用方使用默认的就近舍入浮点环境。

#### spe_col_scale

- 状态为 `stable`，作用域为 `spekernel_ext`，支持 `scalar`、`rvv`。
- 模板参数为 `<typename in_type, typename out_type>`，已注册的组合为 `<float,float>`，符合编译器的 f32 缩放系数约定。
  选择其他 dtype 会显式失败。

```cpp
template <typename in_type, typename out_type>
void spe_col_scale(void *in_scale, void *weight_scale, void *out_scale,
                   void *col_scale, int64_t channels, int64_t weight_scale_count);
```

各编码缩放系数指针都指向一个元素。`weight_scale_count` 为 1 或 `channels`，后者表示按逻辑输出通道连续存储的向量。
`col_scale` 拥有 `channels` 个连续的输出元素。所有计数都以元素为单位，无隐式偏移、步长或填充。
指针已定位且按各自 dtype 对齐，输出不得与任何输入重叠。输入输出编码的缩放系数须为有限正数。中间操作数也可为带符号或为零的 f32 偏置。
`spe_col_scale(1, bias, out_scale, ...)` 按相同的运算和存储约定对偏置做归一化。内核不会检查中间操作数是否为正。
无需临时缓冲区、后处理参数或配置。

```text
product = f32(in_scale[0] * weight_scale[weight_scale_count == 1 ? 0 : c])
col_scale[c] = f32(product / out_scale[0])
```

例如 `<float,float>` 在 `channels=64, weight_scale_count=1` 时，将组合后的标量缩放系数复制到 64 个通道。
PIR 中显式保留三项张量依赖。全部输入为常量时在 module_init 中执行，含非常量时每次前向调用执行一次。
两种缩放模式下 Default 均可直接调用 RVV 入口。逐通道路径以 f32 做乘法和除法，广播路径计算一个 f32 结果再通过向量存储复制。
EmitC 仍通过 `SelectSpeColScaleNs` 选择 scalar 入口。

#### spe_colsum_colscale_hp

- 声明、显式实例和选择器的状态为 `stable`，执行另行验证。作用域为 `spekernel_ext`，语义分类为辅助工具。
- 架构为 `scalar`、`rvv`，位于 `mlir::speir::spekernel_ext` 下。CPU 支持时 Default 可调用 RVV 入口。
  EmitC 通过 `SelectSpeColsumColscaleHpNs(arch, in_dtype, out_dtype)` 选择 scalar。
- 模板参数为 `<typename T, typename C>`，注册的组合为 `<int8_t,_spe_fp16_>`。调用方可以一次性准备常量，也可在动态偏置或缩放系数变化时再次调用。

```cpp
template <typename T, typename C>
void spe_colsum_colscale_hp(
    void *weight, void *bias, void *in_scale, void *weight_scale,
    void *out_scale, void *hp_bias, void *hp_scale,
    std::array<int64_t,5> shape, int64_t in_nc_stride,
    int64_t groups, int64_t channels_per_group, int64_t weight_scale_count,
    T in_zp, T out_zp);
```

**布局与所有权** 由 `shape` 描述，其值为 `[groups*ceil(channels_per_group/NB), K0, K1, NB, K2]`，各维尺寸均为正。
每个 NC 块内部连续，`in_nc_stride` 以输入元素计，至少为 `K0*K1*NB*K2`。各组占有连续的 NC 块。
这是受限的跨步布局，不支持任意步长的视图。基址指针已计入所有偏移量，并须按各自 dtype 对齐。
所有打包后的 K 维填充均须为零，每组最后一块的 N 维填充会被忽略。输入缓冲区须覆盖所描述的块。尺寸或偏移量发生整数溢出时拒绝执行。

`bias` 为可空的 F32 `[groups*channels_per_group]`，按逻辑通道顺序存储，空指针表示零。
`in_scale` 和 `out_scale` 指向有限的正 F32 标量。
`weight_scale` 包含一个有限的正 F32 值，或一个含 `groups*channels_per_group` 个元素的 F32 逻辑向量，由 `weight_scale_count` 选择。
调用方须保证缩放系数为正且有限。
`hp_bias` 和 `hp_scale` 各占用恰好 `groups*channels_per_group` 个连续的 FP16 元素，**各组不按 NB 填充**。
两个输出不得与任何输入重叠，彼此也不能重叠。调用方无需提供临时、后处理或配置缓冲区。若处理后续通道时内核抛出异常，前面的输出可能已写入。

**参考语义** 规定，对每个逻辑通道 `c`，仅沿所属组中对应块和向量元素的 K 轴求打包权重之和。

```text
sumW = i64(sum(weight[c, all packed K]))
correction = -i64(in_zp) * sumW            # must fit i32, otherwise fail
product = f32(in_scale[0] * weight_scale[broadcast ? 0 : c])
scale = f32(product / out_scale[0])
scaled_correction = f32(f32(correction) * scale)
normalized_bias = bias ? f32(bias[c] / out_scale[0]) : 0
corrected_bias = f32(scaled_correction + normalized_bias)
hp_bias[c] = fp16(f32(corrected_bias + f32(out_zp)))
hp_scale[c] = fp16(scale)
```

修正项的乘积必须在加法之前舍入到 F32，不能合并为融合乘加。偏置计算使用 F32 缩放系数，不用已缩窄的 `hp_scale`。
HP_REQUANT 将两个零点均折叠到参数中，其计算内核不使用普通修正项和输出零点字段。

**示例** 中有两组，每组五个逻辑通道，NB=4，连续打包的归约维度为 `[2,2,3]`。
使用 `shape={4,2,2,4,3}`、`in_nc_stride=48`、`groups=2`、`channels_per_group=5` 和 `weight_scale_count=10`。
每个输出分配十个 FP16 值，无需填充到十六个。
将选定的有符号输入和输出零点直接传给 `scalar::spe_colsum_colscale_hp<int8_t,_spe_fp16_>(...)`。

**性能与注意事项** 涉及分块、舍入和溢出处理。RVV 在大小受限的通道切片中复用打包列归约，分别执行 F32 算术指令，并将两个输出缩窄到 FP16。
输入零点为零时跳过权重读取。若修正项的保守界限超出 i32，scalar 实现检查实际值并在溢出时保持通道写入顺序。
调用方完成逻辑参数准备后，按组分别填充计算所用的后处理缓冲区。测试覆盖分组和通道尾部、K 填充、NC 步长间隙、广播缩放系数、无偏置、F32 舍入及修正项溢出。

<a id="quantized-average-pooling-and-reduction"></a>

#### 量化平均池化与归约

```cpp
// Same geometry template parameters and row-table contract as avg_nc.
spe_pool2d_avg_quantize_nc<int8_t, NB, KH, KW, SH, SW, DH, DW, EPI>(
    rows, out, row_count, valid_w_begin, valid_w_end, iw_stride,
    channels, oh, ow, oh_stride, ow_stride, count_include_pad,
    input_scale, input_zero_point, output_scale, output_zero_point);

// NC reads [n,c] and returns c values. Both scales and zero points are explicit.
spe_reduce_quantize_nc<int8_t, OutputType, mlir::speir::spekernel::spe_reduce_op::ReduceMean>(
    in, in_offset, in_stride, out, out_offset, out_stride,
    c, n, input_scale, input_zero_point, output_scale, output_zero_point);
```

- 两种布局和归约转换规则见[扩展归约](#extension-reductions)。窗口池化保留独立的行表 ABI。
- 池化准备阶段计算 `scale=(input_scale/divisor)/output_scale` 和 `colsum=valid_count*input_zero_point`。
  归约输出为浮点数时省略除以输出缩放系数的步骤。
  内层循环对原始编码求和，再应用 `(sum-colsum)*scale`，按最近整数舍入且等距取偶数，加上输出零点，最后饱和。
  scalar 和 RVV 共用这一合并缩放系数的计算方式。浮点运算重新结合后，与逐通道连续做除法在舍入边界上的结果可能不同。输出零点始终在舍入之后加入。
- 窗口池化以 i16 累加原始编码（导出的最大窗口有 49 个采样点），再扩宽为 i32 进行补偿。新增几何配置的导出实例时，编译期限值可防止原始和溢出。
- 窗口池化每次调用为每种可能的有效采样点数量准备一次参数，并在通道循环外为每个输出像素构造一次有效采样点指针。计入填充时使用完整卷积核面积作为除数，但列和仍仅计算有效采样点。调用方无需提供临时缓冲区。
- 池化的几何步长以元素计，行指针已包含通道块偏移量。缺失的行和列不会触发内存读取。无效采样点贡献实数零，仅在计入填充时参与平均值除数的计算。减去输入零点前先扩宽累加结果。完全为空的窗口输出实数零对应的编码。
- 池化 `NB` 为 32 或 128。
  支持的 `(KH,KW,SH,SW,DH,DW)` 组合为 `(2,2,2,2,1,1)`、`(3,3,1,1,1,1)`、`(3,3,2,2,1,1)`、`(5,5,1,1,1,1)`、`(5,5,2,2,1,1)`、`(7,7,2,2,1,1)`、`(3,3,1,1,2,2)`。
  `EPI` 为 NONE 或 MINMAXCLIP。MINMAXCLIP 表示在实数域以零为下界，因此窗口结果为负或窗口为空时输出零点。
  通用 Clip 边界需另加一个操作。
- MaxPool 复用 `spe_pool2d_max_nc<int8_t,NB,...,NONE>`，支持上文列出的相同几何配置和 NB 取值。
  它保留整数编码、跳过填充，全填充窗口输出 -128。任何编码变换都由编译器单独安排，没有独立的 MaxPool 量化 ABI。
  scalar 和 RVV 均导出 NB32/NB128 与 2x2/s2、3x3/s1、3x3/s2、5x5/s1、5x5/s2、7x7/s2（膨胀率 1）及 3x3/s1/膨胀率 2 的组合。
  RVV 可用时，`SelectSpePool2dMaxNcV2Ns` 仅对这十四种组合选择 RVV，其他请求保留扩展 scalar 回退路径。
  RVV 路径复用内部和边界循环，使用有符号 i8 M1 比较和运行时通道 VL。步长仍以元素计，仅写入有效通道。不做浮点转换或缩放系数、零点运算。
- `SelectSpePool2dAvgQuantizeNcV2Ns` 选择行表平均池化实现。
  `SelectSpeReduceQuantizeNcNs` 按目标、dtype 组合和 `spe_reduce_op` 选择 NC 归约。

<a id="packed-weight-column-correction"></a>

#### 打包权重的列修正

```cpp
template <typename InputType, typename ColsumType = int32_t>
void spe_colsum(void *in, void *out, std::array<int64_t,5> in_shape,
                int64_t in_nc_stride, int64_t out_nc_stride,
                int64_t nb, InputType zero_point);
```

- `<int8_t,int32_t>` 已在 `scalar` 和 `rvv` 中注册。Default 可直接使用 RVV。`SelectSpeColsumNs` 为 EmitC 选择 scalar。
- 布局为 `[NC,K0,K1,NB,K2]`，每个 NC 块内部连续。
  沿三个 K 轴归约，输出为 `[NC,NB]`，内容为 `-zero_point * sum(weight)`。两个基址指针均已计入偏移量。
  NC 步长以相应输入或输出 dtype 的元素计，因此输出步长 NB 表示 NB 个 i32 元素。`nb` 不得超过 `in_shape[3]`。
- 统一后的视图无需复制数据。
  MMT4D 为 `[NC,KC,1,NB,KB]`，直接卷积为 `[NC,KC,KH*KW,NB,KB]`，逐通道卷积为 `[NC,1,KH*KW,NB,1]`，ConvTranspose 为 `[G*T*NC,KC,1,NB,KB]`，由连续的 `[G,T,NC,KC,NB,KB]` 得到。
  最后一种视图保留各组、各采样点独立的修正。由于权重打包时已写零，填充通道保持为零。每块只写前 `nb` 列。
  scalar 路径使用 i64，拒绝超出 i32 的修正项。
  RVV 扩宽部分和，若根据几何配置和零点无法保证所有修正项均在 i32 范围内，则使用 scalar 路径。零点为零时，直接生成全零修正项，不遍历权重。

#### ConvTranspose 的有符号 INT8 矩阵精确累加

保留公共 `spe_mmt4d_quantize<int8_t,int8_t,int32_t,spe_kernel_block_m16n32k16,
false,EPILOGUE_TYPE_NONE>`，可选择 scalar/IME2。完整点积和 `MMT4D.cols_sum` 修正均保持 I32，不加偏置、不缩放，也不对输出限幅。`cols_sum_stride_0` 和所有公共矩阵 memref 步长都以字节计。扩展流水线分散写入这些逐采样点的 I32 列，再做一次输出量化。详见 [ConvTranspose 约定](convtranspose.md)。该选择器不接受其他整数输出分块或后处理组合。

<a id="ime1-int8-matrix-with-fp16-output"></a>

#### 输出 FP16 的 IME1 INT8 矩阵运算

- **作用域与状态** 为公共 `spekernel` 中的 scalar 参考实现和 IME1 特化。
- **模板参数组合** 为 `spe_mmt4d_quantize<int8_t,int8_t,_spe_fp16_,spe_kernel_block_m8n16k8,false,EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>`。
- **目标架构** 为 VLEN256 的 IME1。`SelectSpeMmt4dQuantizeNs` 仅选择精确匹配的组合，保留窄块打包方式。
  未启用 IME1 的构建使用对应的 scalar 参考实现。
- **布局** 采用打包的 A `[MC,KC,8,8]` 和 B `[NC,KC,16,8]`，K 分块内部连续。
  为满足已有 `vle32.v` 加载要求，打包后的 A/B 有效地址和外层 tile 步长须按四字节对齐。
  FP32/INT32 后处理数组按四字节对齐，FP16 输出地址和步长按两字节对齐。所有公共偏移量、外层 tile 步长和输出行步长都以字节计。
  输出 N 方向为连续的 FP16。`out_stride[0]` 跨过一个八行块，`out_stride[1]` 跨过块内一行。
- **后处理** 使用 `spe_epilogue_params_t<float>`，其中包含 FP32 缩放系数指针和可选的 FP32 偏置指针、INT32 列修正和可选的 INT32 行修正。
  依次执行整数点积与修正、FP32 乘法、加偏置和浮点限幅，最后只转换一次到 FP16。DEQUANT 忽略输出零点，此处不使用 HP 后处理。
- **尾部与内存** 方面，打包后的 K 向上补齐到 8 的倍数。A/B 及传入的修正项覆盖完整的 8 行或 16 列分块。
  只写入有效 M/N 输出，保留输出行距中的间隙。无需填充输出或生成中间 FP32 输出。操作数与输出必须互不重叠。
  可选的偏置和行修正指针为空时，跨 tile 后仍须为空，即使未使用的步长字段非零也一样。
- **子区间** 通过块对齐的 `m_start`/`n_start` 选择后处理分块，调用方分别定位打包张量的基址和偏移量。无需额外的临时缓冲区。F32 和无符号 F32 相关实例保留原有指令。

<a id="dense-depthwise-and-matrix-vector-requantization"></a>

#### 稠密矩阵、逐通道卷积与矩阵向量乘法的再量化

Default ConvAdd 融合通过 `spe_mmt4d_add_quantize_v2`（工厂 `get_spe_mmt4d_add_quantize_function_v2`）使用以下有符号 I8 矩阵实现。
VLEN256/IME1 支持 `m8n16k8` 的标准 ordinary（140：`EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT`）和 HP（224：`EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`），VLEN1024/IME2 支持 `m16n32k16` 的 ordinary（140）和 `m32n32k16` 的 HP（224），均有参数完全相同的 scalar 回退实现；epilogue 标志不再包含 `InplaceADD`。
它们通过独立的只读参数 `out_rhs` / `out_rhs_stride` 读取残差，并写入 `out` / `out_stride`（同时兼容非原地独立步长与完全原地别名），无需强制别名规划。偏置和列缩放系数使用实数域单位。
普通路径采用 F32 偏置和缩放系数，另有独立的 I32 修正项。HP 参数使用 F16，修正项折叠到偏置中。
`spe_epilogue_params_t::parameters.InplaceAddOrMul` 沿用原结构体字段，提供残差缩放系数和零点、最终输出缩放系数的倒数及最终零点。
Add 前的限幅使用 `MinMaxClip.f_min_value/f_max_value`，包括 IME2 HP 包装函数。
独立非残差 HP224 仍用整数编码域的限幅字段；带残差的 `spe_mmt4d_add_quantize_v2` HP224 在最终量化后固定饱和到 `[-128,127]`，与 Add 前的实数域限幅相互独立。

对 ordinary（140），IME1 和 IME2 将残差缩放系数和输出缩放系数的倒数合并为一个 FP32 乘数，并将两个零点折叠为一个偏移量。
对已限幅的 Conv 值和原始残差编码执行两次 FP32 融合乘加，再一次舍入并饱和到 INT8。
scalar 参考实现在实数域加入解码后的残差，再应用最终缩放系数，在半整数附近的舍入结果可能不同。
普通 IME1 后处理只读取逻辑残差行和列，包括不完整的 `m8n16` tile 和行距带填充的残差或输出。
IME2 的全列 HP tile 对两次十六行残差加载都按逻辑 M 限制范围。
N 不满时，使用跨步字节向量加载，只读取有效行列，再通过零扩展、移位和按位或重建相同的每行八字节寄存器片段。
矩阵计算和后处理均在 IME2 上执行，尾部不回退到 scalar，也无需填充残差或输出。
普通 IME2 的残差行加载独立于 N/VL，使用剩余 M 计数，也覆盖仅剩第九行的情况。未增加残差暂存缓冲区。
准备和原生路径适用条件见 [Default ConvAdd 融合](../../tile_compiler/qdq_representation.md#default-inplace-convadd)。

- 公共 `spekernel::{scalar,ime2}` 提供 `spe_mmt4d_quantize<int8_t,int8_t,int8_t,spe_kernel_block_m16n32k16,false,
  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>` 和具有相同 dtype 与分块组合的 `spe_direct_conv2d_quantize_v2`，其中 slide_h=1，支持 3x3/s1、3x3/s2、5x5/s1、7x7/s2 以及固定 1xKW（`KW ∈ {3, 5, 7, 11}, stride=1`），均提供 REQUANT INT8 和 DEQUANT FP32/FP16（`EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT`），膨胀率为 1；IME1（`8x16x8`）同样为 3x3/s1、3x3/s2、5x5/s1、7x7/s2、1x3/5/7/11 提供 REQUANT INT8 和 DEQUANT FP32/FP16。对应量化选择器仅在构建和目标均支持时选择公共 IME1/IME2，否则选择公共 scalar。i8 的 K 块为 16（IME2）/ 8（IME1），f16 直接卷积的 K 块仍为 8。
- 同一选择器还支持已有的 `m16n32k16` 有符号 INT8 输入、FP16/FP32 输出的 `EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT`（138）实例。
  即使输出为 FP16，偏置和缩放系数也使用 FP32。
  先计算 `(accumulator + column_correction) * scale + real_bias`，再做浮点限幅和输出转换。
  TileCompiler 保留并选择实际输出 dtype，无输出零点。
  FP32 DEQUANT 现在会跨 N 块保留空偏置指针、跨 M 块保持行和指针为空，与已有 FP16 保护逻辑一致。
  此路径仅通过构建和 EPC 检查，未做数值或 K3 性能验证。
- 量化 MMT4D artifact 选择器也接受已有 INT8 HP 实例 `m32n32k16` 和 `EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT`（`HP_REQUANT | HP_ADD_BIAS | MinMaxClip`，224）的组合。
  分块与后处理必须一起匹配，INT8 输出使用 m16/140 或 m32/224，均为 N32/K16。
  IME2 保留两个符号，已有的 32x16 字节 A 打包实现也可直接使用。
  扩宽卷积的融合打包保留并选择 m16 和 m32 两种 k16 实例，支持 3x4/6x8/7x8、步幅 2、膨胀率 1，沿用四通道扩宽约定。
  Default 和 TileCompiler 共用内部 INT8 HP 缩放策略，所有 F32 `Ws*Is/Os` 值必须落在闭区间 `[2^-8, max_binary16/(127*127*K)]` 内，K 使用物理扩宽前各组的原始逻辑 K。
  此项数值条件在选择匹配的分块和后处理前检查，内核 ABI 不变。无法在编译期证明缩放系数满足条件时，Tile 不启用 HP，已有的常量参数校验仍会拒绝运行时编码。
  HP INT8 使用 `spe_epilogue_params_t<float>` 容器，但读取 FP16 偏置和缩放系数。
  修正项与输出零点都必须折叠到 FP16 偏置中。
  TileCompiler 调用 `spe_colsum_colscale_hp` 在 F32 中计算 `(correction*scale_f32 + bias/output_scale) + output_zp`，最后转为半精度，并在同一次调用中生成半精度缩放系数。
  HP 路径省略独立的修正项和零点输入。FP16 HP 使用半精度偏置和半精度参数容器。两者的参数步长均为两字节，各组分别填充尾部。
  HP 运算遵循已有的半精度内核约定，不要求与普通 F32 REQUANT 逐位一致。scalar HP 在偏置缺失时使用半精度零。
  若用整数零，主机的半精度包装类型会提升为整数，导致普通和原地加法的 HP 后处理均丢失偏置的小数部分。主机 scalar 路径用 F32 对半精度参数做乘法和加法。
  原生 RISC-V 半精度标量和 IME2 则在整数转换前，分别将缩放后的累加值和加偏置的结果舍入到半精度。
- 扩展 scalar 和 RVV 逐通道卷积为 NB16/32/64/128、3x3/s1,s2、5x5/s1,s2、7x7/s1、3x3/s1/d2 提供 i8 REQUANT。
  单个通道块的打包权重为 `[KH,KW,NB]`，要求 `0 < cin <= NB`。
  无效图像采样点使用传入的逐通道 i8 特征零点填充向量，填充指针为空时贡献整数零。
  RVV 对每段通道只加载一次通道缩放系数、列和与 f32 偏置，再在多个空间输出间复用。
  对横向膨胀率为一且完全有效的 3x3/5x5 内部区域，四个相邻输出共享输入列并集和打包权重。
  输入和权重先符号扩展到 i16，再通过扩宽乘加写入精确的 i32 累加器。需要边界检查的成对输出和奇数尾部单个输出均保留填充语义。
  RVV 拒绝打包 NB 超过 `min(128, 2 * VLEN_bits / 8)` 的配置。
  有效块可由 i32m1 覆盖时使用 i8mf4/i16mf2/i32m1，更大的有效块使用 i8mf2/i16m1/i32m2。四个 m2 累加和占用八个向量寄存器。
  通道循环跨多个向量拆分工作时，仍保留打包权重的 NB 步长。对于接近 i32 极值的任意列和，回退到 scalar i64，保持已有的累加器范围。
  再量化后处理与 RISC-V scalar 构建一样使用 f32 FMA，先舍入到最近整数且等距取偶数，再加输出零点并在整数编码域限幅。
  浮点 DW 沿用现有内部、混合和边界实现。调用方无需临时缓冲区，ABI 不变。
- 扩展 scalar `spe_mv_v2<Panel<const int8_t, 1, 1>, Panel<const int8_t, NB, KB, false>, int8_t, REQUANT>` 支持 `(NB,KB)=(1,1)`、`(16,8)`、`(32,8)`、`(32,16)`。
  `(1,1)` 读取行优先的 `[M,K]`，打包变体读取 `[ceil(M/NB),ceil(K/KB),NB,KB]`。向量仅含 K 个逻辑元素，不读取填充位置。
  只写回 M 个输出。
- 普通再量化后处理使用 `spe_epilogue_params_t<float>`。
  `MMT4D.cols_sum` 是 i32 修正项，`ReQuantAndDeQuant.scale` 为 `F_scale*W_scale/Out_scale`，`AddBias.bias` 是 f32 类型的 `Bias_real/Out_scale`，`ReQuantAndDeQuant.zero_point` 是独立的输出零点。
  公式为 `round_even((dot+correction)*scale+bias)+out_zp`。
  `MinMaxClip.min_value` 和 `max_value` 是整数编码域的界限。公共稠密矩阵的参数步长为通道块间的字节数。
  DW/MV 指针已指向本次调用的首个通道，通道数组连续。MV 单独传入的非空偏置参数优先于 `AddBias.bias`，在 i8 REQUANT 中使用 f32。
  已有浮点 MV 的偏置仍使用相应的浮点数据类型。
- scalar i8 数据搬移内核覆盖直接特征打包 `<int8_t,8,8>` / `<int8_t,16,16>`、直接权重打包 `<int8_t,16,8>` / `<int8_t,32,16>`、MMT4D 权重打包 `<int8_t,32,8/16,
  true/false>`、逐通道卷积打包、im2col/通用 im2col 和二维 tile 复制。沿用已有元素步长、标量填充和打包布局约定。

## spe_softmax_nc / spe_softmax_cn

`spekernel_ext::scalar` 和 `spekernel_ext::rvv` 命名空间均为 `float` 和 `_spe_fp16_` 提供这两个内核。
Default 和 TileCompiler 对两种布局都使用 `SelectSpeSoftmaxExtNs(target, dtype)`。
选择器要求 FP16 或 FP32，在目标与编译包都支持 RVV 时选择 RVV。

两种扩展布局均遵循 [Reduce 约定](#extension-reductions)。N 是归约轴，C 是独立分布的个数，输出与输入同形。
归约轴不是最后一轴时，NC 对 `[n,c]` 按列处理。归约轴是最后一轴时，CN 对 `[c,n]` 按行处理。内轴长度为一或行距变化都不会影响布局选择。

```cpp
template <typename T>
void spe_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                    int64_t c, int64_t n, void* workspace);
template <typename T>
void spe_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                    MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                    int64_t c, int64_t n, void* workspace);
```

每个 memref 由基址指针、字节偏移量和类型为 `const std::array<int64_t, 2>&` 的字节步长数组组成。
输入输出的行距相互独立，内层步长均等于 `sizeof(T)`。完全原地调用的几何配置须相同，其他情况下存储须互不重叠。任何维度非正时均不访问缓冲区。

`SoftmaxWorkspaceElements(nc, c, n)` 以 float 元素数返回 Softmax 和 LogSoftmax 共用的工作区大小。
NC 预留 `c*(n+1)`，CN 预留 `n+8`。RVV FP16 CN 用最后八个位置批量处理行最大值。非空工作区必须按 float 对齐，并与张量存储分离。
调用方须检查从元素数换算得到的字节数能否用分配类型表示。张量几何参数未对齐或工作区为空指针时，RVV Softmax 使用 scalar。
工作区为空指针时，scalar 在最终写回时重新计算减去最大值后的指数。

对 Softmax 和 LogSoftmax，`c == 1` 的 NC tile 只有在两个行距均等于 `sizeof(T)` 时才可使用 CN 单行计算。
调用仍使用 NC 工作区，`n` 个暂存值之前预留一个 float，且无需 FP16 行批处理。任一操作数存在行间隙时仍按列遍历。

例如，两行三列的 FP32 tile 可以沿任一方向归一化。输出的每一行都有一个额外的填充元素。

```cpp
namespace ref = mlir::speir::spekernel_ext::scalar;
float x[]{1, 2, 3, 10, 20, 30}, y[8], scratch[11];
ref::spe_softmax_nc<float>(x, 0, {12,4}, y, 0, {16,4}, 3, 2, scratch);
ref::spe_softmax_cn<float>(x, 0, {12,4}, y, 0, {16,4}, 2, 3, scratch);
```

- 两种布局均在求指数前减去该分布的最大值。scalar 采用扩宽运算。RVV 保留向量指数近似和 FP16 CN 行批处理。
  近似计算会截断移位后的值，因此非有限输入在 RVV 和 scalar 下的行为可能不同。
- TileCompiler 对 Softmax 和 LogSoftmax 使用相同调度。CN 沿前一轴批量处理行，NC 只将最后一轴按 TCM 容量分成列块。
  其他独立轴保持显式循环。各块和外层迭代复用工作区。尾部传入实际的 `c`。
- Default 将独立分布划分给各工作线程。每次 NC 调用都保留归约行的完整字节行距。
  列范围取决于每列 `(n+1)*sizeof(float)` 的开销和线程本地共享容量。空间足够时借用对齐的共享内存，同时保留至少容纳一列的外部工作区作为回退。
  CN 在各行间复用 `n+8` 个 float 元素。

若使用旧版 `spekernel_ext` 的 Softmax 或 LogSoftmax ABI，须重新构建扩展并重新导出 EPC 包。
独立的公共 `spekernel` Softmax 仍接收标量行距，保留原始布局名称。相应调用须保留在各自作用域内。

### spe_direct_conv2d_pack_weight

- 已提供显式 scalar 实例，目标机执行另行验证。
- 作用域为 `spekernel_ext`，属于布局转换，仅在通用核准备阶段使用。
- FP16/NB32/KB8 和 INT8/NB16/KB8 或 NB32/KB16 使用 scalar。artifact 选择器拒绝无显式实例的组合。
- 接口声明如下。
  ```cpp
  template<class Dst>
  void spe_direct_conv2d_pack_weight(const typename Dst::raw_elem_t *weight, Dst packed,
      int64_t oc, int64_t ic, int64_t kh, int64_t kw, int64_t group,
      int64_t nc_start, int64_t nc_count, const typename Dst::raw_elem_t *pad);
  ```
- 输入是连续的 OIHW，`ic` 为每组输入通道数，`oc` 为完整输出通道数。
  输出为 `[group, ceil((oc/group)/nb), ceil(ic/kb), kh, kw, nb, kb]`。几何参数和块索引按元素计。
  缓冲区须按 dtype 对齐且互不重叠。`nc_start`/`nc_count` 为各组内的局部输出通道块起点和数量。
  尾部通道使用标量 `pad` 填充，`pad == nullptr` 时填零。无需临时缓冲区。
- Prerun 持有输出。运行时 DirectConv 直接使用该地址。复制到 TCM 的数据仅临时驻留，不会形成第二份持久权重张量。
- 例如 `spe_direct_conv2d_pack_weight<Panel<int8_t, 16, 8>>(w,Panel<int8_t,16,8>(p),38,11,3,3,2,0,2,nullptr)` 为两组分别保留各自补齐的通道尾部。
- 声明、scalar 实例和 artifact 参数组合一致。

### spe_conv2d_mmt4d_pack_weight

打包入口从可写 `Dst = PackedPtr<T, Tile2D<NB,KB>>` 或块内转置视图推导元素类型和块布局。Direct 和 Deform 仅支持普通内块。普通卷积打包接收完整目标，各组按 nc_start 定位写入。Direct 和 Expanded 保留原约定，nc_start 选择源块，目标指针已指向第一个待写块。单点普通卷积可直接复用已注册的 scalar `spe_pack_v2`，一般卷积须保留 KH、KW、IC 的重排。

- **作用域** 为 `spekernel_ext`。显式 scalar 实例和 artifact 选择结果一致。新增 K1 组合须单独验证构建和执行。
- **架构** 在所有目标上均使用 scalar，包括通用核准备阶段。此类内核没有 RVV/IME 准备阶段的特化。
- **模板参数组合 `(T, NB, KB, perm_inner)`** 中，FP32 支持 `(1,1,false)`、`(16,8,true)` 和 `(32,8,true)`，FP16 支持 `(16,8,true)` 和 `(32,8,false/true)`，INT8 支持 `(16,8,false)`，以及 NB32 搭配 KB8/KB16 的任一内层顺序。
  artifact 选择器拒绝其他组合，不会假定存在对应 scalar 符号。

```cpp
template<class Dst>
void spe_conv2d_mmt4d_pack_weight(const typename Dst::raw_elem_t *weight, Dst packed,
    int64_t ic, int64_t kh, int64_t kw, int64_t oc, int64_t group,
    int64_t nc_start, int64_t nc_count, const typename Dst::raw_elem_t *pad);
```

`weight` 为连续的 OIHW。`ic` 是每组输入通道数。`oc` 是完整的输出通道数，必须能被正整数 `group` 整除。所有几何参数和计数参数按元素计。
归约顺序为 KH、KW、IC，与 NHWC im2col 一致。
令 `NC=ceil((oc/group)/nb)`、`KC=ceil((kh*kw*ic)/kb)`。
目标布局为连续的 `[group, NC, KC, nb, kb]`，或采用内层转置的 `[group, NC, KC, kb, nb]`（`perm_inner` 为 true 时）。
每组的 N 维填充区域相互独立。

`nc_start/nc_count` 选择每组内的 N 块，调用方提供完整的目标存储和有效子区间。N 和 K 尾部都用 `pad` 处的相应类型标量填充。
`pad` 为空时填零。输入与输出须互不重叠并按 T 自然对齐，无需工作区。调用方校验几何参数为正且乘积可表示。
处理完整权重时，传入 `nc_start=0` 和 `nc_count=NC`。
这种打包除了分块，还改变通道及采样点的顺序，因此仅对 OIHW 使用普通二维 `spe_pack` 无法满足要求。
FP32 `(1,1,false)` 组合也用于 Default 单输出逐点卷积的准备阶段。
组数为一、空间卷积核为单位大小时，`[1,1,C,1,1]` 含 C 个连续且不可变的权重。
存在这一组合不代表已注册 NB1 的公共 MMT4D 矩阵内核，也不代表 TileCompiler 支持对该组合做 lowering。

### spe_conv2d_expand_mmt4d_pack_weight
- 状态（Status）：`experimental`
- 作用域（Scope）为 `spekernel_ext`。
- 语义分类：nn

#### 架构（Arch）
- 提供 scalar 参考实现，调用方可在支持的目标架构上复用该 ABI。
- 当前显式实例：`int8_t, nb=16, kb=8, perm_inner=false`（K1）与 `int8_t, nb=32, kb=16, perm_inner=false`（K3）。

#### 接口（API）
```cpp
template<class Dst>
void spe_conv2d_expand_mmt4d_pack_weight(const typename Dst::raw_elem_t *weight, Dst packed,
    int64_t ic, int64_t ic_expand, int64_t kh, int64_t kw,
    int64_t kw_expand, int64_t oc, int64_t nc_start, int64_t nc_count,
    const typename Dst::raw_elem_t *pad);
```
- `weight` 是连续 OIHW `[oc,ic,kh,kw]`，`packed` 是 `[nc,kc,nb,kb]`（`perm_inner=false`）或内层转置布局。
- 归约顺序为 `(h, expanded_w, expanded_c)`。新增的通道和宽度位置恒填零，只有 K/OC 尾块使用 `pad`（空指针时为零）。
- 几何步长以元素计。输入输出均为连续缓冲区，尾部 K/M 块使用 `pad` 填充。

### 原生 INT8 ConvExpand 的内核组合

`SpineConvExpandMmt4dDispatch` 使用准备好的 C4 NHWC 激活和打包权重。
在量化 MMT4D 之前，先通过公共 `spekernel::spe_im2col_pack_2d` 选择器选择实现。
由于激活已含空间填充，这一路径为 `pad_left`、`pad_right`、`pad_top` 和 `pad_bottom` 均传入零。权重要求对称零点。
共用的运行前权重准备逻辑在通用核上使用 `spe_conv2d_expand_mmt4d_pack_weight`，K1 采用 NB16/KB8，K3 采用 NB32/KB16。
宽度按 KB/4 对齐。窄块 3x4、6x6 和 7x8 融合打包均有 scalar 实现。
3x4 和 6x6 的 RVV 版本使用运行时向量长度，7x8 的 RVV 实例使用 VLEN256。宽块 3x4、6x8 和 7x8 均有 IME2 实例。
K1 INT8 矩阵始终保留 m8n16k8，不会为了回退到 scalar 而改用 m16n32k16。
其普通 DEQUANT 支持 FP16/FP32 输出，ConvExpand 仍只接受整数输出的 artifact。

IME2 融合打包快速路径处理完整输出行。即使剩余逻辑输出不足一块，内建函数的尾部路径也会读取完整的 M 块。
仅当调用的逻辑 M 可被 MB 整除、W 步长等于逻辑 C 的字节数、且完整访问窗口位于图像内时，调用方才可直接读取外部准备的 C4 输入。
融合打包通过该步长表示逻辑通道数，因此更宽的物理 W 步长也需要按窗口边界暂存数据。
不符合直读条件时，须为 `ceil(ceil(logical_m / mb) * mb / output_width)` 个输出行分配并初始化暂存区，并按步幅和卷积核几何配置换算为输入窗口高度。
额外行以输入零点填充，打包和 MMT4D 调用只传入逻辑输出数量。scalar 实现的尾部检查不能证明 IME2 访存安全。
原生调度按输出像素数估算 M 的开销，计入实际的后处理预留空间，再将执行范围向上取整到完整输出行，并根据 TCM 容量重新检查 A 的物理占用。
若把行数当作像素数评分，A 的估算值将只有实际值的 1/输出宽度，不能用于容量规划。

<a id="public-narrow-fused-im2col-pack"></a>

### 公共窄块融合 im2col 打包

`spekernel::rvv::spe_im2col_pack_2d<1,1,8,8,KH,KW,2,2,1,1>` 与其 scalar 参考实现使用相同的公共签名和 `[MC,KC,8,8]` 布局，支持 `KH, KW = (3,4)` 或 `(6,6)`。
公共获取函数和 `SelectSpeIm2colPack2dNs` 在 RVV 上选择这两个实例时均不限制向量长度。外层 C++ 包装函数处理几何参数和边界。
`asm/spe_im2col_pack_inner_kernel.h` 中的内联汇编内核按实际 VL 分段处理字节区间。
对已填充的 NHWC 激活（通常为 C4），四个空间填充参数均传零。
在公共 ABI 中，`pad_left`、`pad_right`、`pad_top`、`pad_bottom` 位于 `output_shape` 之后、`output_start` 之前。
偏移量和步长以字节计。输入步长表示物理行距和像素间距，`out_stride[0]` 表示 MC 间距。
scalar/RVV 共用的布局按 K 顺序（卷积核行、卷积核列、通道）打包整个窗口，再将 K 补齐为 8 的倍数。
3x4 C4 RVV 快速路径应使用紧凑的 64 字节 KC 分块（`out_stride[1]=64`）。6x6 C4 RVV 路径同时遵循 MC 和 KC 间距。

任意合法的输出起点和数量均可跨图像行。位于同一输出行内的完整 C4/s2 MB8 分块使用 RVV 汇编。
每个卷积核行对 3x4 贡献两个 64 字节 KC 分块，对 6x6 贡献三个。6x6 路径有显式空间填充时使用 scalar 参考实现。
其他像素间距、跨行块和不完整的 MB 也使用 scalar 参考实现，包括 K 尾部填充。
最后一个 MB 中未使用的向量元素用传入的有符号字节填充值补齐，不读取额外输入窗口。字节加载和存储无对齐要求。此窄块实现不放宽上文独立的 IME2 完整窗口暂存约定。
输入与输出必须分离，几何计算和内存分配运算均须有效，所提供的填充后输入必须覆盖所有逻辑源窗口。

## spe_log_softmax_nc / spe_log_softmax_cn

- FP32 和 FP16 的 scalar/RVV 实例集合均为 `stable`。
- 作用域为 `spekernel_ext`，语义分类为归一化。
- 架构命名空间为 `mlir::speir::spekernel_ext::scalar` 和 `...::rvv`。
  选择器 `SelectSpeLogSoftmaxNcNs` 和 `SelectSpeLogSoftmaxCnNs` 只接受 `float` 与 `_spe_fp16_`。
  构建和请求的目标均启用 RVV 时选择 RVV，否则选择 scalar。
- 模板参数 `T` 同时指定输入和输出存储类型，显式实例包括 `float` 和 `_spe_fp16_`。

Default 也通过 `SpineSoftmaxDispatch` 为 LogSoftmax 选择 scalar/RVV 的 NC/CN 实例。
已有的工作线程划分提供相互独立的完整分布和共享的 FP32 工作区。保留显式 Cast/QDQ 边界，不融合量化 LogSoftmax。
Default 和 TileCompiler 使用上述架构选择器。opset 13 之前，算子使用旧 ONNX 从指定轴起展平的语义。
从 opset 13 起采用单轴语义。

```cpp
template <typename T>
void spe_log_softmax_nc(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                        int64_t c, int64_t n, void* workspace);
template <typename T>
void spe_log_softmax_cn(MEMREF_ARGDEF_STRIDEN_CXX(T, input, 2),
                        MEMREF_ARGDEF_STRIDEN_CXX(T, output, 2),
                        int64_t c, int64_t n, void* workspace);
```

此处遵循[扩展 Softmax ABI](#spe_softmax_nc--spe_softmax_cn)，包括旧调用方须重新构建的要求。
两种布局都采用字节偏移量和独立的字节行距，内轴连续。CN 计算 `c` 个独立行，每行 `n` 个连续元素。
NC 计算 `c` 个连续且相互独立的列，每列跨 `n` 个归约行。NC 列块分别调整基址偏移量，用 `c` 传入实际列数，并保留原始完整行距。

允许基址未对齐，也允许行间隙。scalar 实现按字节寻址加载和存储。RVV 检查两个有效基址和两个行距是否按元素对齐，任一未对齐则交给 scalar。
只要寻址的存储有效，输入行距可独立取正、零或负值，输出行距还须满足下文的单元互不重叠要求。所有被寻址的元素和有符号地址运算都必须处于调用方有效存储范围内。
各输出单元必须互不重叠。输入输出几何配置完全相同时支持原地执行，不支持错位或部分重叠的输入输出。`n` 或 `c` 非正时不访问任何内存，包括工作区。
工作区指针非空时，须按 float 对齐，与输入输出分离，且至少容纳 `SoftmaxWorkspaceElements(nc,c,n)` 个 float。
CN 使用前 `n` 个 float 存放中心化 logits，最后八个位置留空。
NC 预留前 `c` 个 float，随后用 `n*c` 个 float 按 `[n,c]` 顺序存放中心化 logits。
FP16 和 FP32 使用相同的 FP32 临时存储布局。传入空指针时选择流式路径。无需内部动态分配、填充值、配置或后处理。

标量参考实现对每个独立分布进行如下计算。

```text
m = max(double(X))
s = sum(exp(double(X) - m))
Y = T(double(X) - m - log(s))
```

工作区为空时，scalar 参考实现使用双精度中间值，最后转换为 T 一次。
有工作区时，最大值、指数和与对数仍使用双精度，但中心化 logits 会先舍入为 FP32 再供输出阶段使用，因此最终舍入结果可能与流式路径不同。
RVV 在运算前将 FP16 扩宽至 FP32，仅对最终结果缩窄。CN 对连续归约轴向量化。最大值和各向量的指数和以 FP32 计算，随后用双精度标量求和及计算对数。
NC 对独立连续的列向量化，在遍历归约行时使用 FP32 补偿求和。计算对数时将 FP32 和分解为指数和尾数，再使用展开到十一阶的 atanh 奇次幂级数。

两种 RVV 布局都使用 FP32 范围缩减和七阶指数多项式。
移位后的 logits 小于 -87 时，对应指数项不计入分母（每项约低于 1.65e-38，而分母含有一个精确的 1）。原始 logits 和最终输出不做限幅。
两种布局都直接计算数值稳定的 log-softmax 表达式，不会对已舍入的 FP16 Softmax 概率取对数。
因此当 FP16 数值差距很大时，只要结果可表示，仍能得到有限的对数概率。

RVV 不保证与双精度 scalar 参考实现逐位相同，也不给出通用的输出 ULP 上界。FP32 中间舍入和向量归约顺序均可能影响最终结果。
接近零的 FP16 次正规输出须比较绝对误差，不能仅比较相对误差。数值测试须对照扩宽精度的参考实现，覆盖有限值差距、归约尾部和两种布局，不得放宽模型级验收容差。

所有实现都保留以下非有限值分类行为。分布中有 NaN 或正无穷时传播 NaN。全部为负无穷的分布也产生 NaN。如果其余值都有限，则负无穷元素对应的输出为负无穷。
RVV 在可能丢弃 NaN 的数学运算后显式恢复 NaN。这并未给编译器现有的归一化约定增加对非有限输入的保证。

对紧凑的三行五列 FP32 矩阵，按行归一化时分配 `SoftmaxWorkspaceElements(false,3,5)` 个 float（13 个），并调用 `spe_log_softmax_cn<float>(x, 0, {20,4}, y, 0, {20,4}, 3, 5, workspace)`。
按列归一化时调用 `spe_log_softmax_nc<float>(x, 0, {20,4}, y, 0, {20,4}, 5, 3, workspace)`，工作区为 `SoftmaxWorkspaceElements(true,5,3)` 个 float（20 个）。
两者均接受 `nullptr`。

工作区路径读取输入求最大值和指数和，在求指数和时暂存中心化的 FP32 logits。输出阶段直接读取临时缓冲区，无需再读输入或重新减去最大值。
工作区为空时遍历输入三次，分别求最大值、求指数和、计算输出。RVV 使用运行时向量长度，无需填充便可处理尾部。没有基准测试时不给出吞吐量或加速比。
直接测试 `spacemit_ep_test_spine_kernel_ext`（`--gtest_filter='SoftmaxExtensionTest.*:LogSoftmaxTest.*:SoftmaxWorkspaceTest.*'`）覆盖内存和数值约定、带保护标记的精确工作区容量、空指针兼容性和 artifact 选择。
TileCompiler 归一化端到端测试覆盖正交轴和差距较大的有限 FP16 值。

### `spe_layernorm_quantize_nc`

- 已注册 scalar/RVV INT8 实例，执行和性能尚未验证。
- 作用域为 `spekernel_ext`，分类为归一化，无 IME 特化。
- 模板参数 `in_type=int8_t` 同时用于输入和输出。gamma 和可选的 beta 是所有行共用的稠密 FP32 向量，各有 C 个元素。

```cpp
template <typename in_type>
void spe_layernorm_quantize_nc(
    void *in, int64_t in_offset, int64_t in_row_stride, int64_t in_chan_stride,
    void *gamma, int64_t gamma_offset, void *beta, int64_t beta_offset,
    void *out, int64_t out_offset, int64_t out_row_stride, int64_t out_chan_stride,
    int64_t n, int64_t c, float epsilon,
    float in_scale, int32_t in_zero_point, float out_scale, int32_t out_zero_point,
    void *workspace);
```

所有偏移量和步长都以字节计。通道步长为正，行视图不得重叠。输入输出均采用逐张量编码，缩放系数为有限的正 FP32 值，零点为有符号 INT8。epsilon 非负。
n 或 c 为空时不访问缓冲区。
工作区含 `LayernormQuantizeWorkspaceElements(c)` 个按半精度对齐的 FP16 元素（3*C 个元素 / 6*C 字节，已检查溢出），布局为 `data[C], gamma[C], beta[C]`。
工作区与所有操作数分离，每个并发调用方独享一份。支持视图完全相同的输入输出共用存储。不支持部分重叠或输出与仿射参数共用存储。

每次调用将外部 FP32 的 gamma/beta 转换到各自的 FP16 区段一次，beta 为空时跳过。
每行按 S8 → FP16 反量化 → FP32 统计和仿射变换 → FP16 LN 结果 → S8 量化的顺序执行。
scalar 原地调用 `spe_layernorm_nc<_spe_fp16_>`。RVV 将上述操作融合为两次通道遍历。

1. 反量化后缩窄至 FP16 并存入 `data[C]`，然后在寄存器中扩宽已舍入的 FP16 值，以 FP32 累加总和与平方和。
2. 读取 `data[C]`，执行 FP32 归一化和仿射变换，将结果缩窄到 FP16，再在寄存器中扩宽以量化，直接写入 S8，不将 LN 结果写回工作区。

RVV 保留独立半精度内核的 VLMAX e32m4 逐向量元素累加和有序归约，包括尾部保持不变的累加器。
C > 1 时，矩法方差的减法、加 epsilon、求平方根和倒数使用双精度。C = 1 时统计量仍用 FP32，不对方差做截断。
两处 FP16 舍入边界、浮点内核的矩法方差限制和归约顺序限制均适用。
量化先乘输出缩放系数的倒数，再按最近整数舍入且等距取偶数，随后加输出零点并饱和到 [-128,127]。NaN 映射到输出零点。
scalar 要求默认的 RNE 浮点环境。RVV 显式要求 RNE 转换，包括 C = 1 时。

两种实现均在全部 N 行间复用一行含 C 个半精度值的数据，无隐藏堆分配或整块中间张量。RVV 分别对输入和输出的单位通道步长进行特化，并保留通用的正字节步长路径。
两次遍历将数据行的工作区访存量从 10*C 降至 4*C 字节（不含仿射和外部 S8 访问），并移除了逐行调用独立 LN 的开销。
这是静态访存量统计，不能视为实测加速比。该精度路径对数据和仿射参数均进行半精度舍入，与先前内部 FP32 路径的数值结果不等价。融合实现的执行和 K3 性能尚未验证。

```cpp
std::vector<_spe_fp16_> workspace(spekernel_ext::LayernormQuantizeWorkspaceElements(c));
spekernel_ext::rvv::spe_layernorm_quantize_nc<int8_t>(
    x, 0, c, 1, gamma, 0, beta, 0, y, 0, c, 1, n, c, 1e-6f,
    input_scale, input_zp, output_scale, output_zp, workspace.data());
```

### 量化 MMT4D 跨列块的可选偏置

IME2 有符号 INT8 `m16n32k16`、`ADD_BIAS_MINMAXCLIP_REQUANT` 内核接受 `AddBias.bias == nullptr`。
缺少偏置时，所有 N 块的偏置指针都保持为空，包括 K32 快速路径。`bias_stride_0` 只在存在偏置时应用。
这样可为多块 QKV 投影及其他无偏置量化矩阵乘法保留既有的可选偏置 ABI。非零偏置步长不能将空指针哨兵变成会被内部内核解引用的低地址。

IME2 单分块快速路径要求偏置存在、输出零点为零并使用完整的 INT8 限幅区间。完整和不完整的 K 分块都支持可选的 INT32 行修正。
`rows_sum` 存在时，内核在执行点积前将行修正和列修正加入累加器。
每处理一个 16 行块，将行修正地址前进 `rows_sum_stride_0` 字节，每个 N 分块都从同一 M 起点重新开始。最后一个 M 块只读取有效行。
空指针选择仅做列修正的变体，不加载行修正项。

### 直接卷积的物理尾部与已有 K1 打包方式

scalar 和 RVV VLENB32 的 `spe_direct_conv2d_pack<Panel<int8_t, 8, 8>>` 提供 K1 特征布局。
其签名和以元素计的几何步长与 16x16 INT8、16x8 FP16 实例一致。未注册的 dtype 和分块组合会被拒绝。
量化 Direct2D 的 artifact 选择同时检查输入输出 dtype、MB/NB/KB、KH/KW、SH/SW 以及后处理。
K1 m8n16k8 和 K3 m16n32k16 的固定几何均支持 REQUANT INT8 与 DEQUANT FP32/FP16。
K3 的 5x5 S1 在每个 KC 内复用五行固定 1x5 点积，支持 M/N/K 尾块。每行至少准备 ceil((M+4)/16) 个物理宽度块，尾块有效输出不超过 12 列时复用当前块做预读。
EP 按[每组通道策略](../../tile_compiler/op_strategy.md#pd_opconv2d_direct)选择 5x5 S1 和 7x7 S2，INT8、FP16 和 FP32 输出使用相同阈值。

默认物理分块约定如下。对 Direct2D D1，令 MR=MB/SW、MC_window=ceil((MR*SW+KW-1)/MB)。
每个打包输入行需要 `ceil(W/MR)-1+MC_window` 个分块，须填满全部容量。
K1 1xKW 使用 `ceil(W/8)+ceil((KW-1)/8)` 个分块。
K3 Direct1D 1xKW（`KW ∈ {3, 5, 7, 11}`，`dilation ∈ [1, 16]`）的每个非空膨胀余数类使用 `ceil(W/16)+ceil((KW-1)/16)` 个分块。
一个 MC 分块占 `KC*MB*KB*sizeof(input)` 字节。工作区、TCM 预算、各余数类和行的步长以及打包输出尺寸都须使用相同物理范围。
额外分块用输入零点填充，不得超出实际激活范围读取。固定的末尾保护区不能取代逐行物理分块。

现有 IME1 INT8 3x3 步幅 2 的内核（m8n16k8、VLEN256、`new_version=0`、MR=4）也允许紧凑的逻辑行，即 `logical_MC=ceil(((W-1)*2+3)/8)`，而全部向量元素的访问范围为 `physical_MC=ceil(W/4)+1`。
每个 KC 从当前分块读取 32 字节，在 +32 处再读 32 字节，并从下一分块读取 32 字节，每次推进 64 字节。最后一个 KC 不再预加载另一个激活块。
越过紧凑逻辑行的读取只影响实际 M 写回边界以外不会写入的输出元素。因此中间行可与下一行共享这段可读空间。
最后一行的可读保护区至少为 `(physical_MC-logical_MC)*KC*8*8` 字节。
原生派发保留 Default 的 4 KiB 保护区下限，并随 KC 增大，将其计入评分、TCM 放置和 DDR 分配。
此例外仅适用于已验证的 IME1 k3s2 ABI，不改变其他尚未验证的 Direct 组合的物理分块要求。

IME2/VLEN1024 FP16 m16n32k8 3x3 D1 在两个方向步幅相同且为 1 或 2、后处理为 ADD_BIAS_MINMAXCLIP 时也允许紧凑行。
令 `P=KC*16*8*2`、`MR=16/SW`、`L=ceil(((W-1)*SW+3)/16)` 和 `PH=(output_tile_height-1)*SH+3`。
打包写入 `PH*L*P` 字节。激活加载的上界（不含）为 `(PH-1)*L*P + (ceil(W/MR)+1)*P - 128`。
每个 KC 读取当前分块中各 128 字节的两个半块，以及下一分块的前半块，最后一个 KC 不再预加载激活。只有不会写回的 M 向量元素才使用越过逻辑行的加载结果。
已有的 IME1 边界与此类似，其中 `P=KC*8*8`，半块为 32 字节。

对这些已验证的紧凑行组合，末尾可读范围可与后续只读 B 缓冲区重叠。只打包 A 的逻辑数据，然后在调用内核前初始化 B。
A/B/元数据的写入区域仍相互分离，完整读取范围须落在已分配的 TCM 内。一个 NB 权重分块足以覆盖实际额外读取的激活数据，无需覆盖任意设定的保护区分配下限。
因此原生放置预留 `max(A_payload+guard, A_payload+B_bytes+placed_metadata_bytes)` 字节，不能将重叠的读写范围直接相加。
DDR 回退路径保留独立保护区。新增的运行时打包 A 缓存仅用于这些紧凑行组合。复制时须排除保护区，使用实际短 tile 的数据大小。
若将可读尾部一并复制回 A，可能破坏 B。

## spe_poolnd_max_nc / spe_poolnd_avg_nc / spe_poolnd_avg_quantize_nc

- 状态为 `experimental`。已有 scalar/RVV 声明、显式实例和 artifact 选择器。硬件验证另行报告，交叉编译成功不能视为硬件验证通过。
- 作用域为 `spekernel_ext`，语义分类为池化中的逐通道归约。
- 架构命名空间为 `mlir::speir::spekernel_ext::{scalar,rvv}`。RVV 要求支持 RV64 向量执行，半精度实例还要求支持 FP16 向量。无 IME 要求。
- 唯一的模板参数为 `T`。
  最大池化导出 `float`、`_spe_fp16_`、`int8_t`，平均池化导出 `float`、`_spe_fp16_`，量化平均池化导出 `int8_t`。
  秩、窗口几何参数和 NB 均不作为模板参数。

### API

scalar 和 RVV 命名空间的声明相同。

```cpp
template <typename T>
void spe_poolnd_max_nc(const T * const * input_taps, T * output,
                       int64_t valid_taps, int64_t channels);
template <typename T>
void spe_poolnd_avg_nc(const T * const * input_taps, T * output,
                       int64_t valid_taps, int64_t channels, int64_t divisor);
template <typename T>
void spe_poolnd_avg_quantize_nc(const T * const * input_taps, T * output,
                                int64_t valid_taps, int64_t channels, int64_t divisor,
                                float input_scale, int32_t input_zero_point,
                                float output_scale, int32_t output_zero_point);
```

一次调用将一个窗口归约为一个输出空间位置上的一段连续通道。每个有效采样点都已指向其首个通道。
采样点地址之间可以没有关联，每个地址指向 `channels` 个可读元素。输出包含 `channels` 个可写元素，不得与输入重叠。
所有计数以**元素**为单位，此 ABI 没有步长或偏移量字段。调用方只计算一次字节地址和通道偏移量，并进行检查。
数据满足 T 的常规对齐要求即可，无需按向量对齐或补齐通道分配。

`valid_taps`、`channels` 和 `divisor` 均非负。有效采样点指针非空，`valid_taps == 0` 时，表本身可以为空。
通道数为零时，输出也可为空，不访问任何数据。指针表和激活数据只需在同步调用期间保持有效。内核不保留状态、不分配堆内存，也无需临时缓冲区、填充行或后处理指针。
指针表、表的工作区和全部输入输出存储均由调用方持有。

调用方只枚举真实的输入采样点。不计入填充的平均池化传入 `divisor = valid_taps`。
计入填充时，在各轴上分别判断采样坐标是否位于**声明的填充后输入域**内，传入该域内的采样点数量。仅因向上取整而在该域之外新增的位置不计数。
膨胀率影响的是采样坐标，不按稠密的填充包围框计数。内核直接使用显式传入的除数，无需知道秩或几何配置。最大池化绝不在有效采样点表中插入填充值。

### 参考语义

```text
maximum: seed = -infinity (floating) / -128 (INT8)
         reduce fmax / integer max across valid taps
average: sum valid samples in FP32, divide by divisor, convert to T
INT8 average:
  corrected = exact INT64(sum(raw_codes) - valid_taps * input_zero_point)
  scale = (input_scale / float(divisor)) / output_scale
  normalized = float(corrected) * scale
  result = saturate_INT8(RNE(normalized) + output_zero_point)
```

浮点最大池化在 NaN 与数值初始值或其他数值比较时忽略 NaN。全为 NaN 或空窗口的结果为 -infinity。
这是此处选定的带初始值 fmax 约定，不能据此推断不同 ONNX 执行提供程序未明确规定的 NaN 载荷行为。
浮点平均池化按普通求和规则传播 NaN，F16 输入先以 F32 累加再缩窄。窗口为空或除数为零时，平均池化安全输出实数零或 INT8 输出零点。
原生算子的接入检查会独立拒绝实际输出中除数为空的情况。

INT8 缩放系数为有限正数，零点位于 [-128,127]。
调用方在启动前须保证 `valid_taps <= INT64_MAX / 255`，使原始和、修正项及修正后的累加值均可表示。
RVV 扩宽至 INT64，不沿用旧二维平均池化内核中的小窗口 INT16 限制。最终转换时**先**按最近整数舍入且等距取偶数，再加输出零点。
归一化后的 NaN 映射到实数零对应的编码，无穷值饱和。新的 scalar 私有辅助函数结合有界向下取整、半值判断和奇偶判断，RVV 使用显式 RNE 转换。
两者均不改变调用方的浮点环境或旧的共享量化辅助函数。
前面的 FP32 归一化仍使用既有的 SPE 调用环境，不保证任意 fenv 模式下整条流水线的 FP32 运算完全相同。

### 选择与示例

`SelectSpePoolNdMaxNcNs(target,dtype)`、`SelectSpePoolNdAvgNcNs(target,dtype)` 和 `SelectSpePoolNdAvgQuantizeNcNs(target,dtype)` 精确选择上文列出的 dtype，遇到未注册的 dtype 则抛出异常。
目标包和硬件配置都支持 RVV 时选择 RVV，否则选择 scalar。原生调用方使用已编译库的能力，交叉编译调用方必须提供实际目标包的能力。
取得选择结果并不会执行内核。

```cpp
const float a[] = {-5, -2}, b[] = {-3, -4};
const float * taps[] = {a, b};
float out[2];
// Two valid samples and one declared pad sample: divide by three.
scalar::spe_poolnd_avg_nc<float>(taps, out, 2, 2, 3);
```

RVV 以动态 VL 对通道向量化，处理尾部时不会越界读取。此处没有实测性能结论。窗口枚举和调度由调用方负责，这些原语不取代现有二维行表快速路径。
链接实际发布的核心库的 `PoolNdKernel.*` 测试会交叉检查声明、显式实例和选择器集合。设备验证仍单独进行。

## 空间维度 Resize

NWC/NHWC/NDHWC 签名、显式 scalar/RVV 实例、元素步长、全局与视图几何配置以及后端边界见[完整的 Resize 约定](resize.md)。
Default 支持 1D/2D/3D，TileCompiler 仅对 `pd_op.resize2d` 执行 lowering。

### `spe_reduce`

- 所列实例已经源码核对，状态为 `stable`。设备执行证据另计。
- 作用域为 `spekernel`，语义分类为 nn。
- 通过 `get_spe_reduce_function(arch, Tin, Tout, op)` 选择 scalar 或 RVV。
- 本条目涉及的实例包括 ReduceMean/ReduceSum/ReduceMax/ReduceMinMax 的 F32/F16 同类型输入输出，以及 ArgMax/ArgMin 的 F32/F16/I8 输入和 I64 输出。
  不能据此推断还有其他实例集合。

```cpp
template <typename in_type, typename out_type, spe_reduce_op op>
void spe_reduce(void *in, int64_t in_offset, int64_t in_stride_0,
                void *out, int64_t out_offset, int64_t out_stride_0,
                int64_t in_size);
```

偏移量和步长均以**字节**计，但此接口仅支持连续向量，即 `in_stride_0=sizeof(Tin)`、`out_stride_0=sizeof(Tout)`。
若逻辑轴不是最后一轴，须在调用前收集数据。计数必须为正。除 ReduceMinMax 按最小值、最大值的顺序写入两个连续值外，其他操作只写一个输出元素。
存储须自然对齐且彼此分离。内核不持有临时缓冲区或数据存储。

Arg 返回首个极值的索引。若需最后一个极值索引，可反向收集逻辑元素，并用精确的整数元数据运算 `count-1-index` 映射返回的 I64 索引。
现有 F16 RVV Arg 路径使用有限的极值初值。为正确处理无穷值和极值并列情况，Default 选择其 scalar 实例。
通用 F16 RVV Mean 在除法前会先生成半精度和，即使最终平均值可表示也可能溢出，因此 Default 不将该组合用于通用 Mean。
下述扩展 Avg NC 保持宽精度累加直至最终转换。

```cpp
int64_t index;
auto argmax = get_spe_reduce_function(arch, typeid(float), typeid(int64_t), spe_reduce_op::ArgMax);
argmax(contiguous_input, 0, sizeof(float), &index, 0, sizeof(index), count);
```

DynamicQuantizeLinear 先对物理连续区段调用 MinMax，再用标量合并各段统计结果。
MinMax 无法校验所有元素是否有限，NaN 的处理可能随位置和架构变化。调用方仍须保证输入为有限值。源码注册信息无法证明吞吐量。

### `spe_reduce_sum_cn`

- F32/F16 MINMAXCLIP 实例的状态为 `stable`，硬件另行验证。
- 作用域为 `spekernel`，语义分类为 nn。
- 公共架构选择器当前返回已有的 scalar 实现。

```cpp
template <typename in_type, typename out_type, size_t epilogue_type>
void spe_reduce_sum_cn(void *in, int64_t in_offset,
                      const std::array<int64_t, 2> &in_stride,
                      void *out, int64_t out_offset,
                      const std::array<int64_t, 2> &out_stride,
                      int64_t c, int64_t n, int64_t n_start, void *epilogue);
```

相关注册组合为输入输出同为 F32 或 F16，且后处理为 `EPILOGUE_TYPE_MINMAXCLIP`。
输入为 `[c,n]`，沿第一维归约，得到含 `n` 个输出的连续向量。
输入行距可包含间隙，`in_stride[1]=sizeof(T)` 且 `out_stride[0]=sizeof(T)`。两个计数均为正。
`n_start` 不会移动已定位的指针。偏移量和步长按字节计，存储自然对齐，输入输出无别名，无需临时缓冲区。scalar 求和以双精度累加，只转换一次。

后处理指针为空时，使用 dtype 的有限值上下界限幅。
若要保留无穷值，须提供 `spe_epilogue_params_t<float>`，将 MinMaxClip 上下界设为 `-infinity,+infinity`。
公共 CN 的参数顺序 `[reduced,surviving]` 与扩展 Avg/Max NC 的物理布局 `[n,c]` 一致，尽管名称顺序相反。
未核实精确声明前，不要互换它们的参数名。

```cpp
spe_epilogue_params_t<float> bounds{};
bounds.parameters.MinMaxClip.f_min_value = -std::numeric_limits<float>::infinity();
bounds.parameters.MinMaxClip.f_max_value = std::numeric_limits<float>::infinity();
auto sum = get_spe_reduce_sum_cn_function(arch, typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP);
sum(input, 0, {row_pitch_bytes, sizeof(float)}, output, 0,
    {sizeof(float), sizeof(float)}, reduction_rows, channels, 0, &bounds);
```

已交叉核对声明、实现和选择器。Default 原生归约调用方未引入新的内核 ABI 或实例。

### Dense K-Blocking and Split-K Kernels {#dense-k-blocking-and-split-k-kernels}

- 所列实例状态（Status）为 `stable`；作用域（Scope）为 `spekernel_ext`。
- 选择器：`SelectSpeMmt4dKChunkAccNs`、`SelectSpeDirectConv2dKChunkAccNs`、`SelectSpeDenseEpilogueFinalizeNs`、`SelectSpeIm2colPackKSlice2dNs`、`SelectSpeIm2colPackKSlice3dNs`；运行时工厂：`get_spe_mmt4d_kchunk_acc_function`、`get_spe_direct_conv2d_kchunk_acc_function`、`get_spe_dense_epilogue_finalize_function`、`get_spe_im2col_pack_kslice_2d_function`、`get_spe_im2col_pack_kslice_3d_function`（与选择器共享同一份实例清单）。

#### 架构（Arch）

- `ime2`（VLENB128）：FP16 `m16n32k8` 与 INT8 `m16n32k16` 的 `spe_mmt4d_kchunk_acc`、`spe_direct_conv2d_kchunk_acc`（FP16/INT8 3×3 s1 及 INT8 1×{3,5,7,11} s1）及 `spe_dense_epilogue_finalize`。累加器视图直接采用标准 `PackedPtr` 折叠布局 `TileLayout<R<2>, C<4>, R<8>, C<8>>`（`PackedPtr<float, TileLayout<R<2>, C<4>, R<8>, C<8>>>` / `PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<8>, C<8>>>`，每 16×32 微块 2048 字节，精确对应 `v16..v31` 物理排布），无需自定义布局标签，在编译期与行优先 `Tile2D<16, 32>` 隔离；finalize 将加载、多 Split 归约、行列零点修正、后处理（含显式 `out_rhs` 残差读取）与写回融合在单一内联汇编块内，**零栈缓冲**并完整声明 `v0..v31` 向量寄存器破坏。
- `ime1`（VLENB32，K1 A60 / K3 X100）：INT8 `m8n16k8` 的 `spe_mmt4d_kchunk_acc`、`spe_direct_conv2d_kchunk_acc`（3×3 s1 及 1×{3,5,7,11} s1）及 `spe_dense_epilogue_finalize`。累加器视图直接采用标准 `PackedPtr` 折叠布局 `TileLayout<R<2>, C<4>, R<4>, C<4>>`（`PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>>`，每 8×16 微块 512 字节，精确对应 `v16..v31` 物理排布）；finalize 同样在单一内联汇编块内完成多 Split 归约、单次 `SLIDE_M8x16` 解排布、常规/HP 量化后处理（含显式 `out_rhs` 残差读取）与写回，**零栈缓冲**并完整声明 `v0..v31` 向量寄存器破坏。
- `rvv`（动态 VL）：`perm_inner=true` 的 FP32 `m4n16k8`/`m8n16k8`/`m8n32k8`、FP16 `m4n16k8`/`m8n16k8` 的 `spe_mmt4d_kchunk_acc` 与全原生 RVV `spe_dense_epilogue_finalize`（标准行优先 `Tile2D<mb, nb>`），以及按字节存储视图 `std::array<std::byte, Bytes>` 共享实现的 `spe_im2col_pack_kslice_2d`（同时服务 1D NWC 与 2D NHWC）和 `spe_im2col_pack_kslice_3d`（3D NDHWC，4B/2B/1B 全部已注册块，unit-stride 向量化与跨 tap 除法外提），**零栈缓冲**。
- `scalar`：覆盖全部已注册块（含 1×{3,5,7,11} s1 DirectConv 与 3D im2col+pack K-slice）及精简后处理集的 `PackedPtr` 行优先参考实现。

#### 接口与约定（API）

- 内部内核均采用 `PackedPtr` / `ConstPackedPtr` 强类型视图与**已定位基址**（无地址 `offset` 参数），所有步长以**字节**计。DirectConv2D 的 `feature_stride` 为 `{h_stride, mc_stride, kc_stride}` 三元组。
- `spe_mmt4d_kchunk_acc` 与 `spe_direct_conv2d_kchunk_acc` 仅做 `kc` 个 K/IC 块的纯累加（`init_zero=true` 清零，`false` 续加），不施加任何后处理。
- `spe_dense_epilogue_finalize` 跨 `split_count >= 1` 个间距为 `split_stride` 字节的只读部分和归约并单次执行尾处理，入参显式接收 `(out_rhs, out_rhs_stride)`（`ConstPackedPtr`）和 `(out, out_stride)`（`PackedPtr`）：
  - 与主线 `spe_mmt4d_add_v2` / `spe_mmt4d_add_quantize_v2` 保持一致，不依赖 `InplaceADD` 标志；当 `out_rhs.data() != nullptr` 时，在对应常规后处理上从 `out_rhs`（按 `out_rhs_stride` 字节步长）读取残差并写回 `out`（按 `out_stride`），同时支持原地（`out_rhs == out && out_rhs_stride == out_stride`）与非原地独立步长残差视图；非残差调用传入 `nullptr` / `{0, 0}`。
  - 严格裁剪至 Default 生产所需掩码集合：
    - 浮点（FP32/FP16）：`NONE`、`ADD_BIAS`、`ADD_BIAS_MINMAXCLIP`（`out_rhs != nullptr` 时执行 post-clip 残差加），外加 FP16 `16×32` 的 `HP_ADD_BIAS_MINMAXCLIP`（同样支持 `out_rhs != nullptr` 残差加）；
    - 量化（INT8 输入）：`ADD_BIAS_MINMAXCLIP_REQUANT` 与 `HP_ADD_BIAS_MINMAXCLIP_REQUANT`（→INT8，`out_rhs != nullptr` 时使用 `InplaceAddOrMul` 参数融合残差再量化）、`ADD_BIAS_MINMAXCLIP_DEQUANT` 与 `HP_ADD_BIAS_MINMAXCLIP_DEQUANT`（→FP32/FP16，`out_rhs != nullptr` 时在输出类型域加残差），以及用于测试校验的诊断实例 `NONE`（→INT32）。
    - 明确不注册 `MULSCALAR`、`PRELU*`、`LEAKYRELU*`、`SWISH*` 与已移除的 `InplaceADD` 组合掩码。
- `spe_im2col_pack_kslice_2d` 与 `spe_im2col_pack_kslice_3d` 分别直接从 1D/2D（NWC 折算为 `ih=oh=kh=sh=dh=1, pad_t=0` / NHWC）与 3D（NDHWC）输入打包 `[m_start, m_start + m_count) × [k_begin, k_begin + k_count)`（`k_begin` 须为 `kb` 的整数倍），输出 `[mc, kc_chunk, mb, kb]`，空输入安全填充 `pad`。

#### Default 常量 MatMul 调度

- 分析层通过显式枚举 `DenseAReuseMode`（`None` / `SharedFull` / `SharedSlab` / `WorkerTile`）统一决策 A 复用策略，直接写入 `MatMulTileConfig` 与 `DenseSchedule`，调度与派发层按枚举直连执行，避免跨层反推失配。
- `MakeDenseSchedule` 对常量 B 派发路径的 A 复用能力保持按需开启（opt-in）。`None` / `SeqK` 可将全 K 维度 A 打包至上限 `8 MiB` 的共享工作区；激活体量超过旧 `4 MiB` 上限（或更小显式共享预算）时，通过 `shared_a_m_macro` M 宏块分片（`SharedSlab`，与 Split-K 的 `m_macro`/`n_macro` 独立）参与竞价。候选生成区分 **workspace 上限**（`shared_a_budget / a_panel_bytes`）与 **单簇有效 L2 驻留目标**（`l2_usable / a_panel_bytes`），两者均作为候选交由 Roofline 代价模型按整/尾 slab 实际 worker 区间、B 扫描次数、A 写回量及 `2 * slabs - 1` 次同步 barrier 公平竞价，绝不因更小 slab 而盲目强制。
- `4–8 MiB` 区间内 `None` 模式在 `nt > 1` 时同时评估私有 `None` 与全 M 共享 `SharedFull` 两个候选（`<= 4 MiB` 保持旧逻辑零漂移）；超过旧 `4 MiB` 上限的 `SharedFull` 仅在硬件 TCM 目标上 A 分块可驻留 TCM 时准入并计入原始 A 读取、打包 A 写回与打包 barrier 开销，若不满足则合法私有 2D 候选仍可正常胜出。非分片协作 K 共享保留聚合簇 L2 容量，分片 slab 与私有 tile 缓存按单簇 L2 容量建模；分片候选须相对非分片最优方案提升 ≥ 3%（同时保留既有 `None`→K 分块 5% 切换阈值）。
- 8 KiB 行步长别名打包惩罚与多轮 B 扫描 L2 漂移仅作用于开启 opt-in 且激活体量超过旧 `4 MiB` `None` 缓存上限（或更小显式共享预算）、或存在行步长别名的负载，不改变小规模非别名调度、运行时 MatMul 与卷积的默认策略；FP32 `None` 保持原有 `4 MiB` 共享阈值。
- 协作打包阶段所有参与 worker（含无输出行的尾部空闲 worker）均按 slab 相对偏移打包所分配面板并同步；每个计算区间重新获取 TCM 并重置面板复用状态，进入下一 slab 复用共享 A 前再次同步。Split-K 在 N 宏块循环前完成当前 M 条带的共享 A 打包，并复用第一阶段 barrier 结束 A 读取。无 `context` 时回退至私有 DDR 暂存、不执行协作打包；入口通过 O(1) 无拷贝 `AlgorithmEpilogue::Validate` 在进入任何 barrier 前统一校验后处理绑定与标量边界。
- 当 `SeqK` 仅有一个活跃 N worker 且开启 `allow_a_tile_cache` 时，在已满足全 A 共享准入、全 A 超预算或重复打包需别名安全暂存的场景下，可在同样 `8 MiB` 聚合预算内选择无 barrier 的逐 worker 单 full-K M tile 私有缓存（`WorkerTile`，关闭该开关则保留原 `SharedFull` 分配）。小规模非别名调度维持原有分块几何；缓存行数在输出/残差 pitch 与转置批次边界截断，`None` 既有的逐 worker NM 缓存保留独立 `4 MiB` 上限，共享打包要求非转置紧凑输入与紧凑输出/残差。

#### 证据

`spacemit_ep_test_spine_kernel_ext`（`SpeDenseKChunkTest.*`）覆盖标量、RVV、IME1 与 IME2 的 SeqK（`init_zero=false`）与 Split-K（`split_count>1`）正确性、FP16 `+4097/-4096` 抵消与 HP 偏置舍入边界、FP32/FP16/FP16-HP/INT8-REQUANT/INT8-HP-REQUANT/INT8-DEQUANT/INT8-HP-DEQUANT 全部残差加路径（`out_rhs == out` 原地与 `out_rhs != out` 独立跨步非原地均对照主线 `spe_mmt4d_add_v2` / `spe_mmt4d_add_quantize_v2`）、`unpack_matrix_ref` 对硬件折叠累加器视图的逐元素校验、IME1/IME2 DirectConv2D（3×3 s1）与 DirectConv1D（1×{3,5,7,11} s1）、2D/3D 融合 im2col 字节级对比，以及裁剪后处理/累加器布局失配反例；`DenseKBlocking.*` 验证 Default 派发层在 K1/K3 统一代价模型、宏块双缓冲 Tiled Split-K、1D/2D/3D 卷积（含 `conv_nd_mmt4d`、`conv_nd_mmt4d_with_binary` 与 `conv1d_direct_int8`，以及 `icg < kb` 保持 `None`）、批量 `transA` Split-K、动态形状/同 shape 重绑定/非紧凑步长、外部 scratch 别名保护与回退路径下的端到端一致性。

### FlashAttention Micro-Kernels {#flash-attention-micro-kernels}

- 所列实例状态（Status）为 `stable`；作用域（Scope）为 `spekernel_ext`。
- 选择器：`SelectSpeFlashOnlineSoftmaxF16Ns`、`SelectSpeFlashAccRescaleF32Ns`、`SelectSpeFlashAccFinalizeF16Ns`、`SelectSpeFlashPackVF16Ns`、`SelectSpeFlashPvAccNs`；运行时工厂：`get_spe_flash_online_softmax_f16_function`、`get_spe_flash_acc_rescale_f32_function`、`get_spe_flash_acc_finalize_f16_function`、`get_spe_flash_pack_v_f16_function`、`get_spe_flash_pv_acc_function`（累加器类按 `spe_mmt4d_kchunk_acc_artifact::acc_type` 分派）。

#### 架构（Arch）

- `ime2`（VLENB128）：`spe_flash_pack_v_f16`（`PackedPtr` ABI，12 条 `smt.vpack.vv` 覆盖整 64 列、`1..63` 尾列及 `1..7` 尾行）、`spe_flash_pv_acc`（`PackedPtr` ABI，任意 `m ≥ 1` 寄存器内逐行 FP32 缩放 + `MMT4D_FP16_M16N32K8_COMPUTE_LOOP` 融合累加，零栈缓冲）与 `spe_flash_acc_finalize_ime2_f16`（`TileLayout<R<2>, C<4>, R<8>, C<8>>`，复用 `MMT4D_FP16_UNPACK_M16N32`/`CONVERT`/`STORE`，零栈缓冲）。
- `rvv`（动态 VL）：`spe_flash_online_softmax_f16`（可选融合 FP16 `qk_scale`，正有限 scale 外提的 8 行 `e16m2` max + 共享 `vmaxu` NaN 检测、向量 `e32m1` 七阶 `exp` 更新 `alpha` 零 `expf` 调用、整行循环单 asm `e32m4` 约束四阶 minimax `exp2`（`c0=1` 精确，零 `vfmv.v.f` 与零常量重载），零栈缓冲）、`spe_flash_acc_rescale_ime2_f32`（`TileLayout<R<2>, C<4>, R<8>, C<8>>`，VLEN≥1024 64 通道向量缩放 + 动态 VL 回退）及 `spe_flash_acc_finalize_ime2_f16`。
- `scalar`：`spe_flash_online_softmax_f16`、`spe_flash_pack_v_f16`，以及覆盖 `TileLayout<R<2>, C<4>, R<8>, C<8>>` 与 `Tile2D<16, 32>` 两种 `16×32` 累加器布局的 `spe_flash_pv_acc` / `spe_flash_acc_rescale_f32` / `spe_flash_acc_finalize_f16`。

#### 证据

`spacemit_ep_test_spine_kernel_ext`（`SpeFlashAttentionTest.*`）、`spacemit_ep_test_backend_default`（`OperatorAttentionFlash.*`）与 `spacemit_ep_test_contrib_ops`（`SharedAttentionWorkspace.EpcFlashAttentionSingleWorkerTcmIsolationAndRebind`）验证微内核多块在线 softmax（含正/负融合 `qk_scale` 与大 `m_sub`）、`spe_flash_pack_v_f16` 全尾列/尾行越界保护、`spe_flash_pv_acc` 多条带融合累加、折叠累加器 round-trip、K3/K1/FP32/短序列回退守卫、簇对齐调度断言、异构每 worker TCM 归属不变性、mask/Swin/反步长/全屏蔽行、A→B→A 重绑定及无同步 EPC 隔离执行。
