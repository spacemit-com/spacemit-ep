# IME1 扩展内核

## INT8 MV

`spe_mv<int8_t,int8_t,Out,16,8,Epilogue,false>` 在 IME1 且 VLENB=32 时读取
`[ceil(M/16),ceil(K/8),16,8]` 权重。每个 K 块用四条 `smt.vmadot` 计算 16 个输出，
只取各累加器的首行。向量末块只读有效元素，缺少的 K 元素在寄存器内补零。
每个分块在栈上保存一行点积，空间与 K 无关。

普通 REQUANT 输出 INT8，普通 DEQUANT 输出 FP16 或 FP32。详见 [MV 约定](scalar.md#int8-mv)。
