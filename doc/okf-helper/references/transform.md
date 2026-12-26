# 数据布局转换内核

本页描述用于矩阵布局准备和数据重排的转换类内核。公共 memref 的偏移量和步长都以**字节**计。

### `spe_pack`

- 状态（Status）：注册表中存在的 scalar/RVV/IME2 模板组合为 `stable`
- 作用域（Scope）为 `spekernel`。
- 证据：声明、scalar 实现、目标特化和注册信息已交叉核对

#### 架构（Arch）

按架构列出已注册的代表性显式实例；`...` 表示完整 ABI 参数列表。

- `scalar`：
  ```cpp
  template void spe_pack<1, 1, 8, 8, false, false>(...);
  template void spe_pack<2, 2, 16, 16, false, false>(...);
  template void spe_pack<4, 4, 8, 16, true, true>(...);
  ```
- `rvv`：
  ```cpp
  template void spe_pack<1, 1, 8, 8, false, false>(...);
  template void spe_pack<2, 2, 16, 16, false, false>(...);
  template void spe_pack<4, 4, 8, 16, false, true>(...);
  ```
- `ime2`：
  ```cpp
  template void spe_pack<1, 1, 16, 16, false, false>(...);
  template void spe_pack<2, 2, 16, 8, false, false>(...);
  template void spe_pack<2, 2, 8, 16, true, true>(...);
  ```
调度必须同时匹配元素字节数、分块尺寸和两个排列布尔值。模板能够编译不等于该组合已注册。

公共 RVV 实例 `<2,2,8,8,false,false>` 和 `<4,4,8,8,false,false>` 使用动态 VL，包括 VLEN256 和 VLEN1024。
公共运行时工厂和 TileCompiler artifact 表均注册了这两组参数，不限制固定 VLEN。
两个实例都遵循输入两个维度的字节步长和输出外层步长，填满声明的所有物理块（包括额外的填充块及逻辑范围为零的情况），并保留输入和非零填充值的位模式。
掩码加载 K 尾部时不读取被屏蔽的向量元素，完全填充的行或块不会计算源地址。无需扩展打包入口。公共 scalar 仍提供通用参考实现。

公共 IME2 FP16 16x8 在 M 行缺失时会从 `pad_raw` 读取整个逻辑 K 行。应提供完整的一行零（编译器分配对齐的 Kp 容量），仅提供一个标量不够。

#### 模板参数（Template）

```cpp
template <size_t in_element_bytes, size_t out_element_bytes,
          size_t mb, size_t nb, bool perm_inner, bool perm_outer>
void spe_pack(void *in, int64_t in_offset,
              const std::array<int64_t, 2> &in_stride,
              void *out, int64_t out_offset,
              const std::array<int64_t, 2> &out_stride,
              const std::array<int64_t, 2> &in_size,
              const std::array<int64_t, 4> &out_size,
              void *pad_raw);
```

- `in_element_bytes`、`out_element_bytes` 是输入和输出元素字节数，常见稳定值为 1、2、4。
- `mb`、`nb` 是内部 tile 的两个维度。
- `perm_inner` 调换 tile 内部的 `mb/nb` 顺序，`perm_outer` 调换外层块的顺序。
- `in_size` 为 `[M,K]`；`out_size` 为 `[outer0,outer1,mb,nb]`，
  还包含尾块的分配尺寸。

#### 接口（API）

偏移量和两个步长数组都以字节计。
输入可以是带步长的二维矩阵，scalar 参考实现按 `in[m*in_stride[0] + k*in_stride[1]]` 取值。
输出必须为对应打包布局分配足够空间。越界输入元素使用 `pad_raw` 指向的值填充。公共约定不保证支持别名，默认输入输出不重叠。

除上述两组动态 VL 的 8x8 RVV 实例外，现有 RVV/IME2 特化仍要求 `in_stride[1] == in_element_bytes`。
TileCompiler 的 ABI 选择器根据 lowering 的字节步长判断连续性，`SelectSpePackNs` 按实例能力决定是否加速。
上述两组实例支持非连续或未知的 K 步长，其他实例在未证明连续时使用 scalar。
直接调用该选择器时默认为 `contiguous_inner=true`，调用者须满足既有连续性前提。公共运行时工厂没有步长参数，旧实例的连续性前提仍由调用者保证。

scalar 实现即使 M/K 整除也会读取 `pad_raw`。调用方传入一个有效的填充值元素。
IME2 的 FP16 行优先 `16x8` 和 `32x8` 内核会广播该值，填充缺失的行和列。

#### 参考语义（ref）

```text
for each outer block and each inner (mi, ni):
  source = input[m_idx, n_idx] if in bounds else pad_value
  write source according to perm_inner and perm_outer
```

布局组合如下：

| `perm_inner` | `perm_outer` | 打包顺序 |
|---|---|---|
| false | false | `[m//mb, n//nb, mb, nb]` |
| true | false | `[m//mb, n//nb, nb, mb]` |
| false | true | `[n//nb, m//mb, mb, nb]` |
| true | true | `[n//nb, m//mb, nb, mb]` |

#### 示例

```cpp
constexpr int64_t M = 16;
constexpr int64_t K = 24;
constexpr int64_t mb = 16;
constexpr int64_t nb = 8;
constexpr int64_t out_nc = 1;
constexpr int64_t out_kc = (K + nb - 1) / nb;
float pad = 0.0f;
std::array<int64_t, 2> in_stride{K * sizeof(float), sizeof(float)};
std::array<int64_t, 2> out_stride{out_kc * mb * nb * sizeof(float),
                                   mb * nb * sizeof(float)};
spe_pack<sizeof(float), sizeof(float), 16, 8, false, false>(
    input, 0, in_stride, packed, 0, out_stride,
    {M, K}, {out_nc, out_kc, mb, nb}, &pad);
```

调用前必须按 dtype、`mb`、`nb` 和两个排列布尔值查询特化，不要只看
模板签名。

#### 性能说明

`spe_pack` 为后续 `spe_mmt4d` 创建分块布局。生产者和消费者使用相同分块尺寸时，可以避免重复打包。RVV/IME2 对部分 tile 有专门实现，scalar 提供参考实现和回退路径。

#### 已知陷阱

- `pad_raw` 须指向一个有效的填充值元素。
- 步长以字节计，有别于扩展计算内核的元素步长。
- `out_size` 描述打包存储的分配尺寸，除了逻辑 `[M,K]` 范围，还必须为尾块留出空间。

#### 证据

声明、布局语义、目标特化和注册调度结果已完成交叉核对。

## Pack v2

`spe_kernel_cxx_v2.h` 提供普通打包、滑动打包和融合 im2col 的直接入口与工厂。三个直接入口均按值接收输入和输出视图，步长以字节计。
对应的直接函数类型为 `spekernel::spe_pack_v2_function_def<Src,Dst>`、`spekernel::spe_pack_slide_v2_function_def<Src,Dst>` 和 `spekernel::spe_im2col_pack_2d_v2_function_def<Src,Dst>`，由 `spe_kernel_func_types_v2.h` 声明。
工厂按 `march` 和视图类型选取架构实例。
融合 im2col 的模板工厂接受编译期卷积几何配置，其输入可以写成 NHWC 的元素类型或对应的 1×1 行优先视图。
Default 的 expanded Conv 使用同一工厂的运行时重载，传入目标布局的类型标识、PIR 扩宽后的卷积窗口、步长和膨胀率。
各架构的实现和工厂位于 `src/<arch>/spe_pack_v2.cc`、`spe_pack_slide_v2.cc` 和 `spe_im2col_pack_v2.cc`。
普通打包、滑动打包和 im2col 的直接入口均要求有对应的已编译实例。每个架构在本算子的 `.cc` 中登记布局，im2col 还登记卷积核、步长和膨胀率。
等价的折叠布局和更强对齐复用同一实例。运行时用工厂查询支持情况，未登记组合返回空。

| 工厂 | 函数类型 | 架构 |
|---|---|---|
| `get_spe_pack_function_v2<Src,Dst>` | `spe_pack_function_def` | scalar、RVV、IME2 |
| `get_spe_pack_slide_function_v2<Src,Dst>` | `spe_pack_slide_function_def` | scalar、RVV、IME2 |
| `get_spe_im2col_pack_2d_function_v2<In,Dst,KH,KW,SH,SW,DH,DW>` | `spe_im2col_pack_2d_function_def` | scalar、RVV、IME2 |

已知目标架构时，也可在相应的架构命名空间绑定对应类型的实现，例如 `rvv::spe_pack_v2<Src,Dst>`。
直接绑定须满足该架构实例的几何和 ISA 条件。运行时工厂负责检查这些条件并选择回退实现。

直接调用 `spe_pack_v2` 或 `spe_pack_slide_v2` 时，`in_size` 是有效输入的行数和列数，`out_size` 是两条物理外轴上的块数。
行优先网格传 `{行块数, 列块数}`，列优先网格传 `{列块数, 行块数}`。目标视图确定块内尺寸和排列。
工厂返回的 memref 入口沿用四维 `out_size`，取前两维传给直接入口，并把各自的有符号字节偏移量加到基址。
下例将 31×5 个 FP32 权重打包为一个 32×8 的 transb 块。

```cpp
#include "spe_kernel_cxx_v2.h"

using namespace mlir::speir;
void pack_weights(const float *weights, float *packed) {
    float pad = 0;
    spekernel::spe_pack_v2(ConstPackedPtr<float, Tile2D<1, 1>>(weights), {5 * sizeof(float), sizeof(float)},
                           PackedPtr<float, Tile2D_T<32, 8>>(packed), {256 * sizeof(float), 256 * sizeof(float)},
                           {31, 5}, {1, 1}, &pad);
}
```

按 `out_size` 传入完整物理分配，包括额外的全填充块。填充值保持原始位模式。这三类打包操作搬运字节宽度相等的完整存储单元。
已打包的 INT4 数组可用 `std::byte` 视图按字节原样搬运。字节内重新配对半字节属于独立的 `spe_shuffle_pack_x4` 操作。
行优先输入 `T[M,N]` 按字节传 `in_stride = {P, sizeof(T)}`，其中 `P >= N * sizeof(T)`。
RVV/IME2 的普通打包和滑动打包用实际行距读取有效列，按请求的物理网格写入紧排的输出块，多出的块填入 `pad_raw` 的值。
水平或反向滑动，以及原生内核无法表示的步长，由 scalar v2 处理。各特化按实际访存宽度检查对齐。
例如 RVV INT8 的 8×8 和 16×16 滑动打包对未按 8 字节对齐的输出使用字节向量写入，输入行距可以是奇数。
RVV 行优先 8×8 的 x16/x32 普通打包还支持独立的列和块步长。滑动偏移量按逻辑输入元素计。
扩张卷积按膨胀余数分组打包直接复用 `spe_pack_v2` / `spe_pack_slide_v2`（传入 `in_stride = {dilation * row_stride, sizeof(T)}`），不再维护独立的 `spe_pack_slide_shuffle`。

融合 im2col 的两组二维尺寸分别传 `{输入高, 输入宽}` 和 `{输出高, 输出宽}`，`output_start/output_count` 选定要打包的输出位置。
NHWC 行和像素的步长仍按字节计，块内尺寸由目标视图提供。
IME2 的 INT8 IC4 3×4、6×8 和 7×8 窗口在输出宽度对齐且从行首打包完整行时可用整行汇编。
非整块宽度、行中起点和跨行区间可用向量内建函数打包完整 M 块，最后一个不满的 M 块由 scalar 填充。
RVV VLEN256 的 7×8 IC4 窗口支持行中切片，在输入行或输出块不满足 64 位访存对齐时使用字节向量搬运。长度为零时不写输出。
RVV 的 INT8 8×8 块在 3×4、步幅为 2 的窗口上支持显式空间填充。v2 的边界处理使用实例自身的 3×4 几何配置。
v1 的这个实例需使用预先填充的图像并传入零填充量。

scalar 滑动打包的 v2 对已登记的混合 `perm_inner/perm_outer` 组合按布局填充。v1 scalar 对这些组合在启用断言时报告未实现，关闭断言时跳过写入。

## spe_memcpy2d

- **作用域与状态** 为 `spekernel`，元素大小为 1、2、4 和 8 字节的实例均为 `stable`。
- **架构** 由公共派发选择。RVV 可用时选择 RVV，否则使用 scalar。不涉及 IME 专用布局。
- **模板参数** 为 `template<size_t element_bytes>`。复制时保留原始字节，不做类型转换。

```cpp
void spe_memcpy2d(void* in, int64_t in_offset, int64_t in_stride_0,
                  void* out, int64_t out_offset, int64_t out_stride_0,
                  int64_t n, int64_t c);
```

偏移量和行步长以**字节**计。`n` 表示行数，`c` 表示每行的元素个数。列方向连续，输入输出行间可有独立的间隙。
每行复制 `c * element_bytes` 字节。调用方提供有效且互不重叠的源区域和目标区域，以及非负的维度。
内核不分配内存、不验证边界，也不提供 memmove 语义。RVV 使用字节加载和存储，无需缓存行对齐或独立的临时、填充缓冲区。行数或列数为零时不复制。
Contrib attention 的打包路径仅支持正行步长，使用 `<2>`/`<4>` 暂存 FP16/FP32。
其支持任意步长的 Reference 路径仍保持独立。

```cpp
auto copy = get_spe_memcpy2d_function(arch, sizeof(T));
copy(source, head_offset_bytes, source_row_pitch_bytes,
     compact, 0, D * sizeof(T), rows, D);
```

scalar 实现通过 `spe_memcpy` 逐个复制逻辑行。单行可放入一个向量寄存器时，RVV 实现使用 LMUL=1 的八行汇编循环。
在 VLEN 为 1024 位的 K3 上，129 到 256 字节的行使用相同循环，LMUL=2。剩余行使用单行汇编循环。
行宽超出上述限制时，逐行使用已有的 RVV `spe_memcpy`。两条路径均保留行间空隙，只复制请求的矩形区域。

## DepthToSpace 对字节复制接口的调用

Default 和 TileCompiler 为 DepthToSpace 复用现有 `spe_memcpy2d<element_bytes>`。
每个 `(N,C,H,dh,dw)` 条带复制 `W` 行，每行一个元素。
源和目标使用的步长分别为源宽度方向的字节步长和 `blocksize * destination_width_byte_pitch`。
DCR 选择源通道 `(dh*blocksize+dw)*Cout+c`，CRD 选择 `c*blocksize*blocksize+dh*blocksize+dw`。
显式的 NCHW/NHWC 布局决定物理轴位置。对允许的 1/2/4 字节存储，数据搬移保持位模式不变，无需临时缓冲区、类型转换或新增内核 ABI。
