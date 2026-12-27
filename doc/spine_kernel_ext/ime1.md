# IME1 扩展内核

## INT8 MV

`spe_mv_v2<Panel<const int8_t, 1, 1>, Panel<const int8_t, 16, 8, false>, Out, Epilogue>` 在 IME1 且 VLENB=32 时读取
`[ceil(M/16),ceil(K/8),16,8]` 权重。每个 K 块用四条 `smt.vmadot` 计算 16 个输出，
只取各累加器的首行。向量末块只读有效元素，缺少的 K 元素在寄存器内补零。
每段最多处理 65536 个 K 元素，用 `vslideup` 将四个首行拼成 16 个通道，拓宽到 INT64 后跨段累加。
行列修正、缩放、偏置、裁剪和输出转换都在寄存器中完成。M 尾块只读取有效通道参数并写回有效输出。


普通 REQUANT 输出 INT8，普通 DEQUANT 输出 FP16 或 FP32。详见 [MV 约定](scalar.md#int8-mv)。
