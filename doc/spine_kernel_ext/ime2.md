# IME2 扩展内核

`spe_conv2d_direct_pack<T,MB,KB>` 在 IME2 VLENB128 上导出 FP16 M16K8 和 INT8 M16K16 两种特化。
两者都使用与数据类型对应的 IME2 `spe_pack_v2` 和 `spe_pack_slide_v2` 处理可读取的图像行。
RVV 填充操作负责整行填充和开头需要完整填充的 M 块。三种调用使用相同的标量填充值，M/K 尾块也不例外。
详见[直接卷积的特征打包约定](../okf-helper/references/nn.md#spe_conv2d_direct_pack)。

`spe_mv<T,T,T,nb,kb,epilogue_type,perm_inner>` 提供 `perm_inner=false` 的 FP16 NONE/MINMAXCLIP 特化。
`(nb,kb)=(1,1)` 对应行优先布局，`(32,8)` 对应打包布局 `[nc,kc,nb,kb]`。运行时参数和算术运算保持不变。
布局约定详见 [OKF MV](../okf-helper/references/nn.md#spe_mv)。

## INT8 MV

`spe_mv<int8_t,int8_t,Out,32,16,Epilogue,false>` 在 IME2 且 VLENB=128 时使用
`[ceil(M/32),ceil(K/16),32,16]` 权重。每个 K 块用四条 `smt.vmadot` 计算 32 个输出，
只取各累加器的首行。向量末块只读有效元素，缺少的 K 元素在寄存器内补零。
每段最多处理 65536 个 K 元素，用 `vslideup` 将四个首行拼成 32 个通道，拓宽到 INT64 后跨段累加。
行列修正、缩放、偏置、裁剪和输出转换都在寄存器中完成。M 尾块只读取有效通道参数并写回有效输出。
量化语义见 [MV 约定](scalar.md#int8-mv)。
