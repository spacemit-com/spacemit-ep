---
type: Pitfall
title: 整模型跑通后，如何确认优化路径确实执行
description: 用只改变一个准入条件的正反例核对派发，再判断真实模型覆盖了哪条路径。
tags: [dispatch, profiling, mmt4d, dequant, k3]
sources:
  - id: models
    resource: "https://github.com/spacemit-com/spacemit-ep/pull/27"
    title: "PR #27 的整模型、抽取层与定向用例"
  - id: sample
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:test/optimizer/qdq_fusion_test.cc#L232-L269"
    title: 常量右矩阵与实数残差的正例
  - id: switch
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:doc/configuration_reference.md"
    title: 关闭 FP16 尾处理的配置
  - id: tiles
    resource: "SpacemiT-EP Git 11694078cde12128379f032a75cbb1114710eb84:doc/tile_compiler/qdq_representation.md#L319-L321"
    title: IME1 与 IME2 的普通及半精度反量化分块
generated: {by: "codex/gpt-6", at: "2026-12-27T22:00:21+08:00"}
verified: {by: "codex/gpt-6", at: "2026-12-27T22:00:39+08:00"}
status: stable
---

# 核心判断

确认[实际加载的库](runtime-library-identity.md)后，还要把目标节点、输入形状和本次执行的实现对应起来。优化图能说明编译器选了什么，AOT 导入符号能说明包里引用了什么，运行记录才能回答这个输入走了哪条路。

# 一个容易误判的样本集

PR #27 早期在 K3 A100 Default 上测了 5 个整模型，每个模型一个输入，均未选中 INT8 MMT4D 的半精度反量化（208）。再抽取 6 个真实层，安全检查仍全部选了普通反量化（138）。这些样本有助于检查回退。另做的定向模型才覆盖了 208。用整模型的时延变化估算 208 的收益会把其他改动算进去。[^models]

# 最小验证

1. 在支持 208 的目标上，复用测试中的 MatMul + Add。两侧 INT8 输入先反量化，左侧形状 `[1,5]`、编码（缩放，零点）为（0.25，3），右侧常量 `[5,33]` 全为 2、编码为（0.125，0），加同形 FP32 残差。[^sample] 固定输入，在新进程中分别使用默认配置和 `SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE=1`。AOT 要按两套配置各自重新生成包。[^switch]
2. 在诊断轮记录这个节点的优化图属性和执行时的调用记录，预期依次为 208、138。若两次都走 138，先查目标能力、常量权重与[逐通道安全检查](../kernel/hp-dequant-safety.md)。若只看到了符号，保留为静态证据。
3. 对真实输入再查同一位置，分开列出两条路径的命中次数。确认输出后关闭插桩配对计时。同时核对实际分块。由 208 切到 138 时，IME2 从 `m32n32k16` 改为 `m16n32k16`，时延差包含分块变化的影响。IME1 两条路径都用 `m8n16k8`，仅看分块无法区分。[^tiles]

直接调用 kernel 可验证实现本身。若模型没有进入对应的算子，直调跑分无法补上这段证据。

[^models]: 见 Earlier performance measurements 和 Earlier verification。前者使用早期候选，后者记录合入依赖后的功能检查。
[^sample]: OptimizerQdq.SharedRealMatmulUsesPackedConstantRhsOnly 的常量分支断言优化图选择 208。运行命中需要另测。
[^switch]: SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE 设为 1 时选择常规尾处理及匹配的分块。
[^tiles]: 在该版本的 INT8 MMT4D 中，IME2 与 IME1 的 M 分块选择不同。
