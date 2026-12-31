# IME1 扩展内核

IME1 的分 K 累加使用[主库接口](../../thirdparty/spine-kernel/doc/operators/kchunk.md)，参数 `k` 表示本次有效长度。INT8 MV 的打包与派发仍在 EP 扩展中。

## INT8 MV

`spe_mv_v2<Panel<const int8_t, 1, 1>, Panel<const int8_t, 16, 8, false>, Out, Epilogue>` 在 IME1 且 VLENB=32 时读取
`[ceil(M/16),ceil(K/8),16,8]` 权重。每个 K 块用四条 `smt.vmadot` 计算 16 个输出，
只取各累加器的首行。向量末块只读有效元素，缺少的 K 元素在寄存器内补零。
每段最多处理 65536 个 K 元素，用 `vslideup` 将四个首行拼成 16 个通道，拓宽到 INT64 后跨段累加。
行列修正、缩放、偏置、裁剪和输出转换都在寄存器中完成。M 尾块只读取有效通道参数并写回有效输出。


普通 REQUANT 输出 INT8，普通 DEQUANT 输出 FP16 或 FP32。详见 [MV 约定](scalar.md#int8-mv)。

## Dense K-Blocking / Split-K（INT8 `m8n16k8`）

在 IME1 且 VLENB=32（K1 A60 / K3 X100）下提供标准 `PackedPtr` 接口的纯累加与单次尾处理内核，全部实现**零栈缓冲**并声明完整 `v0..v31` 向量寄存器破坏：

- `spe_mmt4d_kchunk_acc`：INT8 `m8n16k8`（`Tile2D<8, 8>` × `Tile2D<16, 8>`）纯累加，输出累加器采用标准折叠视图 `PackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>>`（每 `8×16` 微块 512 字节，直接对应硬件寄存器 `v16..v31`）。
- `spe_direct_conv2d_kchunk_acc`：INT8 `m8n16k8` 3×3 stride-1 与 1×{3,5,7,11} stride-1 直接卷积纯累加，输出同上 `TileLayout<R<2>, C<4>, R<4>, C<4>>` 累加器视图。
- `spe_dense_epilogue_finalize`：读取 `ConstPackedPtr<int32_t, TileLayout<R<2>, C<4>, R<4>, C<4>>>`，在 `v16..v31` 寄存器内完成多 Split 归约与单次 `SLIDE_M8x16` 解排布，并融合完成以下 7 个后处理（支持显式 `out_rhs` 原地与非原地跨步残差加）：
  - `ADD_BIAS_MINMAXCLIP_REQUANT` → `int8_t`
  - `HP_ADD_BIAS_MINMAXCLIP_REQUANT` → `int8_t`
  - `ADD_BIAS_MINMAXCLIP_DEQUANT` → `float` / `_spe_fp16_`
  - `HP_ADD_BIAS_MINMAXCLIP_DEQUANT` → `float` / `_spe_fp16_`
  - `NONE` → `int32_t`（诊断校验路径）
