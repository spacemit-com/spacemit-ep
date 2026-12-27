---
type: Diagnosis
title: 用禁用对照定位单个算子的 CPU 回退开销
description: 大张量跨越 CPU 和 EP 时，按节点检查 Cast 和分区归属，用同版禁用对照验证整图影响。
tags: [default, onnx, partition, fallback, fp16, reducel2, k3]
sources:
  - id: aliked
    resource: "https://github.com/spacemit-com/spacemit-ep/pull/3"
    title: "PR #3 的 ALIKED-T16 整图计时与节点归属"
  - id: filter
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:doc/configuration_reference.md"
    title: 按 ONNX 算子类型排除分区候选
generated: {by: "codex/gpt-6", at: "2026-12-27T21:56:12+08:00"}
verified: {by: "codex/gpt-6", at: "2026-12-27T22:00:39+08:00"}
status: stable
---

# 核心判断

ORT 允许 CPU 回退时，EP 分区数量不变也可能有很大的时延差异。先查大张量的生产者、消费者、执行设备和相邻 Cast。若中间只有少数节点落到 CPU，优先测把这一段留在 EP 的整图影响。

# ALIKED-T16 的两处归约

FP16 模型的两个 ReduceL2 原先在 CPU 上用 FP32 计算，较大的输入为 `[1,64,512,512]`。Default 支持这两个节点后，EP 分区数仍为 4，CPU 节点数从 34 降到 21。[^aliked]

K3 同板、Default 4 工作线程、单并发，测预热后的同步 `Session::Run`。基线 `2213a7d6`、PR #3 候选、同一候选禁用 ReduceL2 的时延分别为 **3071.01、401.70、3084.78 ms**。前两组取 4 轮 P50 的中位数，禁用组单测 2 轮。基线波动大，最有用的信号是禁用后时延回到了原来的范围。该差值包含分区内相关计算及转换的变化，不能全部归给归约核。[^aliked]

# 最小验证

1. 先用满足分区评分的 `MatMul → ReduceL2` 子图，关闭 CPU 回退，核对节点归属和独立参考输出。单节点因评分落在 CPU 时，无法据此判断 kernel 是否支持。
2. 在允许正常分区的原模型上，用同一候选分别启动干净进程，仅在一侧设置 `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER=ReduceL2`。独立采集节点归属和 Cast，关闭 profiling 后用相同输入交替计时。[^filter]
3. 若节点确实迁移而时延没有随之恢复，降低这一假设的优先级。若同类节点很多，按子图缩小范围。按类型禁用只能估算它们的共同影响。

本例限于 ORT Default。其他后端需要各自确认编译和执行支持，整图输出还需[单独核对参考](../debugging/version-and-reference.md)。

[^aliked]: 整模型性能及验证与限制两节给出独立诊断、计时轮次和关掉 CPU 回退后的子图检查。
[^filter]: SPACEMIT_EP_DISABLE_OP_TYPE_FILTER 作用于同类型的所有候选节点。
