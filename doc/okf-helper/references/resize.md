# 空间维度 Resize 扩展

## 作用域与实例

`mlir::speir::spekernel_ext::{scalar,rvv}` 导出 `spe_resize{1,2,3}d_linear_nc` 和 `spe_resize{1,2,3}d_nearest_nc`。
各空间维数的显式实例集合相同。

| 内核类别 | scalar | RVV |
|---|---|---|
| 线性插值（linear） | FP32、FP16、INT8，NB32，asymmetric / half_pixel | FP32、FP16，NB32，asymmetric / half_pixel |
| 最近邻插值（nearest） | FP32、FP16、INT8，NB32，两种坐标模式及 floor / round_prefer_floor | 与 scalar 实例相同 |

以上均为已注册的扩展实例。INT8 线性插值选择 scalar。未注册 IME 实例。一维调用通过长度为 1 的 H 轴复用现有二维内核。
三维线性插值依次处理八个采样点，以 FP32 累加，仅在最终写回时缩窄一次至 FP16。
INT8 线性插值使用 `std::round`，最近邻直接复制存储值，不做再量化。新增维度暂无性能结论。

## ABI

空间秩 `R` 为 1、2 或 3 时，接口均有十一个参数。

```cpp
template <typename T, size_t nb,
          mlir::speir::spekernel::spe_resize_op_coordinate_mode coordinate_mode>
void spe_resize3d_linear_nc(
    void *in, void *out, int64_t cin,
    std::array<int64_t, 3> i_full, std::array<int64_t, 3> o_full,
    std::array<int64_t, 3> i_view, std::array<int64_t, 3> i_origin,
    std::array<int64_t, 3> o_start, std::array<int64_t, 3> o_size,
    std::array<int64_t, 3> i_stride, std::array<int64_t, 3> o_stride);
```

1D 和 2D 的签名只需相应替换函数名和数组维数。最近邻在模板参数末尾增加 `spe_resize2d_nearest_mode nearest_mode`。
为保持 2D ABI，三个维度共用这个历史枚举名。

- 空间轴依次为 W、H/W 或 D/H/W。通道连续，且 `0 <= cin <= nb`。
- 输入和输出步长相互独立，均以**元素**计。
- 输入指向单个批次输入视图中 `i_origin` 处的通道切片。输出指向输出块中 `o_start` 处的通道切片。
- 完整尺寸定义全局坐标。视图尺寸限定局部坐标的截断范围。调用方须包含所有必需的源采样点，包括线性插值时的高侧采样点。裁剪视图必须保持全局边界语义，并覆盖采样范围。
- 输出尺寸描述局部块，起点仍使用全局坐标。输入与输出存储不得重叠。各工作线程负责的输出元素必须互不重叠。内核无需工作区，不分配内存，也不在内部调度线程。
- 各维尺寸、步长、坐标乘积、最近邻等距判定表达式和最后一次增量推进的结果均须在有符号 INT64 范围内。调用前须完成校验，底层内核不检查几何参数。
  Default 派发使用经过检查的几何参数，并对每个轴采用保守上界 `4*(O+1)*(I+1)`。

坐标计算使用整数运算精确表示有理数。
asymmetric 使用 `src = dst*I/O`，half_pixel 使用 `src = (dst+.5)*I/O-.5`。
线性插值对周围样本加权，越界时将坐标限制在边界上。最近邻的 floor 模式取 `floor(src)`，round_prefer_floor 模式在等距时向下取整。
现有 2D 内核签名、实例和舍入行为保持不变。

## 后端边界

共享前端将秩为 3/4/5 的 ONNX Resize 分别导入为 `pd_op.resize1d` / `pd_op.resize2d` / `pd_op.resize3d`，采用 NWC / NHWC / NDHWC 存储。
每个算子只有一个张量操作数，静态 `out_shape` 和插值属性携带几何信息。
常量参数须覆盖所有维度，表示空间维度上的正整数倍上采样，保持 N/C 不变，并与输出形状相符。
Default 后端同时支持三输入常量 FP32 `scales` 与四输入常量 INT64 `sizes`（二者互斥，兼容省略空名或长度为 0 的常量占位），对支持的非裁剪坐标模式忽略 ROI。
动态缩放系数/目标尺寸、非整数倍缩放、下采样、抗锯齿或部分轴选择均不支持。

Default 派发全部三种语义算子。初始化时选择内核，重新派发仅更新几何参数和工作线程调度。
运行时使用所属 OperatorItem 持有的稳定 memref 向量。
二维最近邻 asymmetric/floor 上采样在两轴倍率相同且为 [2, 16] 范围内的整数时，为每个工作线程分配完整的源矩形区域。
线程将矩形区域复制到本地 TCM 一次，供多次 NB32 通道调用及对应输出像素复用。
每处理完一个源行的所有通道切片后才进入下一行，使输出复用距离与暂存矩形的高度无关。
重新派发时按 TCM 容量限制矩形大小，必要时拆分宽度或通道，以满足容量或线程利用率要求。输入复制使用字节步长，传给 Resize 的紧凑 TCM 布局使用元素步长。
裁剪视图保留全局源坐标原点。TCM 容量为零或不足时，回退到原存储中的同一矩形区域，不分配 DDR 暂存缓冲区。其他模式仍直接读取源数据。
内核选择和已注册的 NB32 实例集合不变。最近邻允许直接传递 QDQ 数据，线性插值将 QDQ 保留在插值过程之外。

TileCompiler 仅注册 `resize2d`、对应的 SPMD 接口和 `LowerResize2d`。
ONNX 接入范围仍为秩 4 的 FP32/FP16，导入后最近邻可直接搬运 QDQ 数据。
未增加 TileCompiler 的 1D/3D lowering 逻辑或 `ir::Call` ABI。
详见[二维 lowering 约定](../../tile_compiler/spe_kernel.md#spe_resize2d_linear_nc--spe_resize2d_nearest_nc-kernel-ext)。

## 证据与针对性验证

声明、显式实例、artifact 选择器和 Default 派发使用相同的实例集合。
`spe_resize_nd_test.cc`（编入统一目标 `spacemit_ep_test_spine_kernel_ext`）对照独立参考实现，验证 1D/3D 插值的数学结果、带步长视图、裁剪视图、通道尾部以及填充区未被改写。
`test/backend/default/operator/tensor/indexing_spatial_test.cc` 通过 SpineGraph 和 Default 执行器验证数值结果。
`test/optimizer/` 验证共享前端符号形状与 QDQ 边界。
现有 2D 内核测试继续覆盖原 ABI。硬件执行结果另行报告。
