# IME2 扩展内核

IME2 的 DirectConv 打包和分 K 累加由[主库](../../thirdparty/spine-kernel/doc/operators/kchunk.md) 提供。累加传本次有效长度 `k`，打包步长仍按块计算。EP 的 FlashAttention 专用 PV 入口保留块数 `kc`。

`spe_direct_conv2d_pack<Panel<T, MB, KB>>` 在 IME2 VLENB128 上导出 FP16 M16K8 和 INT8 M16K16 两种特化。
两者都使用与数据类型对应的 IME2 `spe_pack_v2` 和 `spe_pack_slide_v2` 处理可读取的图像行。
RVV 填充操作负责整行填充和开头需要完整填充的 M 块。三种调用使用相同的标量填充值，M/K 尾块也不例外。
详见[直接卷积的特征打包约定](../okf-helper/references/nn.md#spe_direct_conv2d_pack)。

`spe_mv_v2<Panel<const T, 1, 1>, Panel<const T, nb, kb, perm_inner>, T, epilogue_type>` 提供 `perm_inner=false` 的 FP16 NONE/MINMAXCLIP 特化。
`(nb,kb)=(1,1)` 对应行优先布局，`(32,8)` 对应打包布局 `[nc,kc,nb,kb]`。运行时参数和算术运算保持不变。
布局约定详见 [OKF MV](../okf-helper/references/nn.md#spe_mv_v2)。

## INT8 MV

`spe_mv_v2<Panel<const int8_t, 1, 1>, Panel<const int8_t, 32, 16, false>, Out, Epilogue>` 在 IME2 且 VLENB=128 时使用
`[ceil(M/32),ceil(K/16),32,16]` 权重。每个 K 块用四条 `smt.vmadot` 计算 32 个输出，
只取各累加器的首行。向量末块只读有效元素，缺少的 K 元素在寄存器内补零。
每段最多处理 65536 个 K 元素，用 `vslideup` 将四个首行拼成 32 个通道，拓宽到 INT64 后跨段累加。
行列修正、缩放、偏置、裁剪和输出转换都在寄存器中完成。M 尾块只读取有效通道参数并写回有效输出。
量化语义见 [MV 约定](scalar.md#int8-mv)。

## 稠密 K 分块累加与单次尾处理

`spe_mmt4d_kchunk_acc`、`spe_direct_conv2d_kchunk_acc`（覆盖 FP16/INT8 3×3 s1 及 INT8 1×{3,5,7,11} s1）和 `spe_dense_epilogue_finalize` 在 IME2 VLENB128 上采用标准 `PackedPtr` 接口（累加器使用折叠布局 `TileLayout<R<2>, C<4>, R<8>, C<8>>`，每 `16×32` 微块 2048 字节，精确对应 `v16..v31` 物理排布），为 FP16 `m16n32k8` 与 INT8 `m16n32k16` 提供零栈缓冲的 K/IC 分块累加与单次尾处理归约（显式接收可选 `out_rhs` 残差输入，同时支持 FP16、INT8→INT8 REQUANT 及 INT8→FP32/FP16 DEQUANT 的原地与非原地二元加，将多 Split 寄存器内归约、零点修正、后处理与写回融合在单一内联汇编块中，完整声明 `v0..v31` clobber），详见 [OKF 稠密 K 分块内核](../okf-helper/references/nn.md#dense-k-blocking-and-split-k-kernels)。

## FlashAttention 微内核

- `spe_flash_pack_v_f16`（`PackedPtr` ABI：`ConstPackedPtr<_spe_fp16_, Tile2D<1, 1>>` → `PackedPtr<_spe_fp16_, Tile2D_T<8, 32>, ColMajor>`）在 IME2 VLENB128 上通过 12 条 `smt.vpack.vv` 向量转置同时覆盖 64 列整组、`1..63` 尾列（`tu` 掩码加载补零，当 `rem ≤ 32` 时仅写回 1 个 `[32, 8]` 块，不越界写入）及 `1..7` 尾行，消除非 64 倍数 `Dv`（如 `Dv=72`）的标量回退。
- `spe_flash_pv_acc`（`PackedPtr` ABI，`TileLayout<R<2>, C<4>, R<8>, C<8>>`）支持任意 `m ≥ 1`（适配 `m_sub = 16/32/64`），将按行 FP32 缩放（`e32m2` 8 条 `vfmul.vv`，尾部行以 `1.0f` 填充且全 `1.0f` 16 行条带直接跳过缩放）融合在寄存器内并衔接主线 `MMT4D_FP16_M16N32K8_COMPUTE_LOOP`，省去重复累加器读写，零栈缓冲。
- `spe_flash_acc_finalize_ime2_f16` 在 IME2 VLENB128 上直接复用主线 `MMT4D_FP16_UNPACK_M16N32`、`MMT4D_FP16_CONVERT_M16N32` 与 `MMT4D_FP16_M16N32K8_STORE`，在 `v16..v31` 寄存器内对折叠布局 `TileLayout<R<2>, C<4>, R<8>, C<8>>` 完成解排布、逐行乘 `1/l[r]`、FP32→FP16 窄化与按任意行步长仅写回有效 `[0, rows) × [0, dv)`，零栈缓冲。详见 [OKF FlashAttention 微内核](../okf-helper/references/nn.md#flash-attention-micro-kernels)。
