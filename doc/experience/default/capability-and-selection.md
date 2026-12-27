---
type: Design Pattern
title: 在权重打包前分开判断内核能力与性能策略
description: 当候选算法使用不同权重布局时，先查能力，再按逻辑形状选算法，让执行端校验已选布局。
tags: [default, dispatch, direct-conv, packing, ime1, ime2]
sources:
  - id: policy
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:doc/tile_compiler/op_strategy.md#pd_op.conv2d_direct"
    title: DirectConv 的优先级、组内通道与回退
  - id: bind
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:src/backend/default/impl/spine_compute_conv2d_direct.cc#L16-L75"
    title: Default 对已特化 DirectConv 的绑定
  - id: test
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:test/optimizer/conv_matmul_specialization_test.cc#L85-L200"
    title: 能力与图选择的独立断言
generated: {by: "codex/gpt-6", at: "2026-12-27T21:56:12+08:00"}
verified: {by: "codex/gpt-6", at: "2026-12-27T22:00:39+08:00"}
status: stable
---

# 核心判断

当算法决定权重布局时，把性能选择放在仍能看到原始形状、还能更换打包方式的位置。若把通道阈值写进能力查询，其他调用方也会失去一个合法内核。若到执行时才按阈值改派，准备好的权重可能已经无法使用。

# INT8 DirectConv 的分工

- `QueryDirectConvCapability` 检查目标、几何、数据类型及所需打包能力。保留 Expand、DW、GDW 的优先级和驻留约束。对普通卷积，`PreferDirectConv2d` 用 OIHW 的 `I` 和 `O / group` 作组内通道数，在打包前选择 Direct 或 Im2col MMT4D。[^policy]
- Default 收到 Direct 节点后核对权重形状、分块、后处理和实际可用的内核。合法但这次不优选的形状仍能绑定。布局不符时要报错，不能把 Direct 权重直接交给 MMT4D。[^bind]

# 最小验证

在支持 INT8 Direct 的 IME1 或 IME2 上，固定 5×5、步长 1、膨胀率 1，保证其余条件满足。用 PR #29 的三个用例区分判断依据。[^test]

| 组数 | 每组输入 | 每组输出 | 预期选择及判别点 |
|---|---|---|---|
| 2 | 3 | 32 | MMT4D。误用总输入 6 会选错 |
| 2 | 4 | 127 | Direct。误用总输出 254 会选错 |
| 1 | 4 | 128 | MMT4D。跨过性能阈值，几何仍受支持 |

分别断言能力查询、前向算子及对应的权重打包算子。再改为 5×5 步长 2，验证能力查询本身拒绝。其他目标或版本须重查[当前策略](../../tile_compiler/op_strategy.md)，这些边界只用来区分派发层次。实际执行另查[路径命中](../debugging/dispatch-coverage.md)。

[^policy]: 完整条件见 pd_op.conv2d_direct，阈值取自 PR #29 合入版本。
[^bind]: SpineConv2dDirectDispatch::Select 校验打包形状和内核组合。
[^test]: OptimizerConvMatmul.DirectVsMmt4dSelectionFor2dAnd1dConv 同时核对 Forward 和 Prepared。
