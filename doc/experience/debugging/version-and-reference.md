---
type: Pitfall
title: 新旧输出一致时仍要核对独立参考
description: 对同一输入做版本间和各自对参考的三组比较，区分行为变化与既有精度差异。
tags: [accuracy, regression, reference, onnx, default, aot]
sources:
  - id: lcnet
    resource: "https://github.com/spacemit-com/spacemit-ep/pull/27"
    title: "PR #27 的 LCNet 0.5 对照"
  - id: speech
    resource: "https://github.com/spacemit-com/spacemit-ep/pull/26"
    title: "PR #26 的 MeloTTS 对照"
  - id: inception
    resource: "https://github.com/spacemit-com/spacemit-ep/pull/29"
    title: "PR #29 的 Inception 和 ResNet18 对照"
generated: {by: "codex/gpt-6", at: "2026-12-27T21:57:51+08:00"}
verified: {by: "codex/gpt-6", at: "2026-12-27T22:00:39+08:00"}
status: stable
---

# 核心判断

做等价重构或精度敏感的优化时，给每个输入保留两项结论。候选相对基线改变了什么？两版各自是否满足模型的验收标准？用一版 EP 的输出生成另一版的参考，会让两版共有的错误消失在比较中。

# 三个案例

- PR #27 的 LCNet 0.5 样本在基线和候选上的最终输出逐字节相同，两版相对 CPU 参考的余弦相似度都约为 0.706。差异在基线已存在，具体原因仍需定位。[^lcnet]
- PR #26 的 K3 Default 对照中，44 对末次输出都逐字节一致，MeloTTS 两版对数据集参考的余弦相似度仍为 0.9585。比较时要保留参考来源，不能把数据集结果和独立重算的 CPU 结果混用。[^speech]
- PR #29 在 K1、K3 上的 60 组新旧输出逐字节一致。ResNet18 通过了独立检查，部分 Inception 样本两版都低于该次约定的 0.999。后者的时延只用于诊断。这个阈值仅适用于该次验收。[^inception]

# 最小验证

固定原始 ONNX、一个可复现输入和输出映射。分别保存基线 A、候选 B 以及独立参考 R，例如禁用 EP 的 ORT CPU 结果。记录参考版本和优化选项。按输出名核对形状、类型及非有限值，再按预先约定的规则比较。

| A 与 B | A 对 R | B 对 R | 下一步 |
|---|---|---|---|
| 相同 | 未过 | 未过 | 先复核参考和预处理，再定位两版共有的首个偏差 |
| 不同 | 通过 | 未过 | 沿候选路径排查新增偏差 |
| 不同 | 通过 | 通过 | 若要求逐位保持，继续追查差异。若允许容差，记录误差范围 |

参考缺失时只报告版本差异。多个样本逐个保留结果，防止平均值掩盖失败输入。

[^lcnet]: Earlier performance measurements 中的 K3 A100 Default 早期候选，以 f7815a5a 为基线。
[^speech]: K3 Default EP performance against main 比较 3631466c 与 98afbd4d，早于最后的依赖更新。
[^inception]: Model checks and limitations 中以 9a8e254a 为基线，分别报告版本间比较与独立 CPU 检查。
