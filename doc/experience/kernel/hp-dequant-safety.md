---
type: Pitfall
title: 半精度反量化既要检查范围，也要保住输入零点
description: INT8 MMT4D 折叠零点修正时，用极值和零输入分别检查中间溢出与半精度抵消误差。
tags: [int8, fp16, mmt4d, dequant, zero-point, ime1, ime2]
sources:
  - id: guard
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:src/paddle/cinn/hlir/dialect/operator/transforms/spine_op_specialization_pass.cc#L186-L201"
    title: HpDequantSafe 的逐列判断
  - id: test
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:test/optimizer/qdq_fusion_test.cc#L271-L318"
    title: 零点和最后一个不安全通道的回归用例
  - id: order
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:doc/tile_compiler/qdq_representation.md#L315-L320"
    title: 反量化顺序与支持的分块
generated: {by: "codex/gpt-6", at: "2026-12-27T21:57:51+08:00"}
verified: {by: "codex/gpt-6", at: "2026-12-27T22:00:39+08:00"}
status: stable
---

# 核心判断

INT8 MMT4D 输出 FP16 或 FP32 时，若把输入零点修正折入偏置，半精度反量化（208）需要分别证明中间值安全、实数零仍映射到原偏置。即使最后写 FP32，前面发生的半精度舍入也会保留。[^order]

# 为什么有限值也会出错

对静态对称权重的一列，设组合缩放为 `s`、输入零点为 `z`，折入偏置为 `b = bias - z × sum(W) × s`。实际使用分别舍入的 `s16` 和 `b16`。输入全为 `z` 时，先缩放点积并舍入到 FP16，再加 `b16`，结果应等于原偏置的半精度值。两个有限项的舍入误差可能无法抵消。[^guard]

# 最小验证

在具备 208 的目标上启用半精度尾处理，选 FP32 输出，固定权重零点和偏置为 0。检查优化图的 `epilogue`，再用对应输入核对结果。

1. **范围反例**。用常量右矩阵的 MatMul，取 `K=4`，输入和权重全为 `-128`，`z=0`、`s=1`。点积为 65536，超过最大有限半精度值 65504。预期打包前回退普通反量化（138）。只用 127 作为极值会漏掉这个边界。
2. **抵消反例**。沿用 Conv3D 测试的 5 个输出通道，每列 81 个权重，仅最后一列的最后一个值为 `-128`，其余权重全为 0。输入全为 `z=127`，权重缩放为 1。只改变输入缩放，预期如下。[^test]

| 输入缩放 | 假设使用 208 时最后一列的计算 | 应选路径 |
|---|---|---|
| 0.1 | −1625 + 1626 = 1 | 138，避免把实数零算成 1 |
| 0.125 | −2032 + 2032 = 0 | 208，保留安全路径 |

两组实际输出均应为零。只看输出会漏掉两组都回退的情况。任一列无法证明安全时整层回退。这组反例针对实数输出，不能套用到 INT8 再量化或 MV。完整规则见[量化表示](../../tile_compiler/qdq_representation.md)。

[^guard]: 检查整数点积界、半精度缩放与偏置、相加范围以及零点处的结果。
[^test]: OptimizerQdq.HpDequantPreservesTheInputZeroPoint 与 HpDequantRejectsUnsafeChannelsBeforeWeightPacking。
[^order]: 实数输出的 208 和 138 有各自的参数准备与分块规则。
