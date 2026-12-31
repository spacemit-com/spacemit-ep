# 逐元素调用迁移

公共接口以 [spine-kernel 逐元素清单](../../../thirdparty/spine-kernel/doc/operators/pointwise.md) 和 [EP 二维布局](pointwise_2d.md) 为准。
原来连续的一维向量改用单行视图，行距按字节传入。输入、输出都保留独立的起点偏移。不要把原来的元素步长当作多行数据的行距。

### `spe_unary`

浮点和整型一元运算用 `spe_unary_2d<I,O,op>`。参数末尾为行数、列数和配置指针。带类型的上下界裁剪用 `spe_clip_2d`。

### `spe_binary`

用 `spe_binary_2d<L,R,O,op>`。两个输入各有一组行列数，按轴广播。向量与标量相乘时传 `1,N,1,1`，两个向量相加时传 `1,N,1,N`。标量在左侧时保留操作数顺序。

### `spe_cast`

用 `spe_cast_2d<I,O>`。只传地址、字节偏移、字节行距和共同的行列数。

### `spe_binary_quantize`

用 `spe_binary_2d_quantize<L,R,O,op>`，在两组形状之后依次传左右输入和输出的缩放因子与零点。

### 公共 Q/DQ 边界

`spe_quantize_2d` 与 `spe_dequantize_2d` 都接收十个参数。逐轴编码在调用前按轴索引取一对标量参数。再量化用 `spe_requantize_2d`，输入编码在前，输出编码在后。

### QDQ 逐元素一元运算

用 `spe_unary_2d_quantize<I,O,op>`。配置指针位于形状与两组编码之间。各操作的舍入顺序见[二维逐元素数值契约](pointwise_2d.md#参考语义与数值兼容性)。

### 数值稳定的 scalar Softplus

FP32/FP16 的 scalar Softplus 先以双精度计算 `max(x,0) + log1p(exp(-abs(x)))`，再转换为输出类型。
这样可以避免较大的有限正输入引起指数溢出，以及负值尾部的相消。Softplus 无额外内核配置参数。
