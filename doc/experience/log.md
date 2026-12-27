# 经验变更

## 2026-12-27

* 新增 [路径覆盖](debugging/dispatch-coverage.md) 和 [版本与参考对照](debugging/version-and-reference.md)，分别验证实际执行和数值结论。
* 新增 [CPU 回退开销](default/cpu-fallback-cost.md) 和 [能力与性能策略](default/capability-and-selection.md)，记录 ALIKED 禁用实验和分组卷积派发反例。
* 新增 [半精度反量化准入](kernel/hp-dequant-safety.md) 和 [量化 MV 寄存器后处理](kernel/quantized-mv-register-epilogue.md)，用零点抵消、长轴与乘加舍入检查数值边界。

## 2026-12-21

* 新增 [K3 上 RVV INT8 填充的零步长加载](kernel/rvv-int8-pad-broadcast.md)，记录如何用相同源码、不同工具链和相反方向的卷积窗口定位广播指令变化。

## 2026-12-17

* 新增 [高秩形状的末轴反例](default/rank-boundaries.md) 和 [协作网格的空分片](default/cooperative-barriers.md)，区分准入、计划选择与实际执行。
* 新增 [RVV 扩宽累加](kernel/rvv-fp16-widening.md) 和 [归约次序反例](kernel/reduction-accumulation-order.md)，分别描述性能选择和数值约束。
* 新增 [运行库身份](debugging/runtime-library-identity.md)，标注历史记录的可复核范围。
* 将内网来源地址换成可在本地核对的固定 Git 对象，保留原始版本和位置。
