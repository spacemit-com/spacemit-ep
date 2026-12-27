---
type: Optimization
title: 量化 MV 在寄存器中完成后处理
description: IME 点积结果写回临时数组再读出时，尝试在寄存器中完成修正与缩放，并验证长轴和舍入边界。
tags: [int8, mv, ime1, ime2, k3, epilogue, rounding]
sources:
  - id: old
    resource: "SpacemiT-EP Git 97304679748b50ab5ed3c49e71fab9beb2ee954e:src/spine_kernel_ext/src/spe_mv_quantized.h"
    title: 旧版 QuantizedMv 的分块中间数组
  - id: ime1
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:src/spine_kernel_ext/src/ime1/spe_mv.cc#L79-L124"
    title: IME1 的 INT8 向量后处理
  - id: ime2
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:src/spine_kernel_ext/src/ime2/spe_mv.cc#L650-L696"
    title: IME2 的 INT8 向量后处理
  - id: tests
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:test/spine_kernel_ext/spe_kernel_ext_quantized_mv_test.cc"
    title: QuantizedMV 的舍入、尾块和溢出对照
  - id: timing
    resource: "https://github.com/spacemit-com/spacemit-ep/pull/27"
    title: "PR #27 的单工作线程 MV 直调对照"
generated: {by: "codex/gpt-6", at: "2026-12-27T21:57:03+08:00"}
verified: {by: "codex/gpt-6", at: "2026-12-27T22:00:39+08:00"}
status: stable
---

# 核心判断

若量化矩阵向量乘（MV）把每个分块的部分点积写入临时数组，再逐通道读取做后处理，先检查这次往返能否省掉。旧实现用 `partial` 和 `sums` 传值。IME1 和 IME2 都能让向量点积结果直接进入宽累加和修正，再缩放、加偏置、裁剪并只写有效通道。两种架构仍各自安排载入与点积。[^old][^ime1][^ime2]

# 一次直调对照

PR #27 从 `97304679` 到 `6b45f25d`，K3 A100、IME2、单工作线程、预打包权重、INT8 输出，`M=37, K=33` 的每次调用耗时从 **1.884 µs 降到 0.541 µs**。同板交替 8 对进程，统计批次中位数的中位数。对照包含点积循环的变化，无法单独量出省掉临时数组的贡献。该次直调绕过模型派发，不能推断 `M=1` 的 MatMul 会自动使用 MV。[^timing]

# 最小验证

1. **隔离舍入**。`K=0`，行修正为 0、列修正为 5，缩放为 `1 + 2^-23`，偏置为 `-4.5 - 2^-21`。按 FP32 先乘后加得到 0.5，融合乘加会略大于 0.5。按最近偶数舍入、输出零点 −7，INT8 应为 −7，误用融合乘加会得到 −6。[^tests]
2. **检查位宽和尾部**。用 `K=131073`、两侧全为 −128 让点积超过 INT32，按块累加并与 INT64 参考比对。另用 `M=37, K=33` 检查输入和输出尾部，给输出末尾放哨兵。分别覆盖 INT8、FP16、FP32 输出。
3. **核对实际代价**。在相应核上运行 `QuantizedMV.Ime1Packed` 或 `QuantizedMV.Ime2Packed`，确认没有跳过。检查目标反汇编中点积到最终写回之间的栈读写。用同一批预打包数据做单线程配对直调。若寄存器溢出又引入额外访存，或正确性未保持，不能沿用该收益。

本例关注乘积的舍入点。若同时改变浮点累加顺序，另用[大数消去反例](reduction-accumulation-order.md)验证。

[^old]: 旧实现使用 partial 和 sums 在点积与逐通道后处理之间传值。
[^ime1]: 按有效通道合并部分点积，缩放和加偏置分步完成。
[^ime2]: 当前 spe_mv_v2 接口保留了寄存器内合并与尾部存储。
[^tests]: VerifyMvEpilogue 隔离乘加舍入，VerifyMv 包含超长 K 和多种输出类型。
[^timing]: 见 Earlier K3 single-worker MV latency at 6b45f25d，区别于其后仅迁移源码目录的对照。
