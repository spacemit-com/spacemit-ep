# 内核优化与数值边界

* [RVV FP16 宽加与寄存器复制](rvv-fp16-widening.md) - FP16 输入、FP32 累加的热点有寄存器组复制时，对照显式扩宽与普通加法。
* [浮点归约次序与大数消去](reduction-accumulation-order.md) - 合并累加器或改变展开顺序前，用大数与小增量构造可区分结果的反例。
* [K3 上 RVV INT8 填充的零步长加载](rvv-int8-pad-broadcast.md) - 升级工具链后卷积边界变慢时，检查标量广播是否生成了零步长向量加载。
* [半精度反量化既要检查范围，也要保住输入零点](hp-dequant-safety.md) - INT8 MMT4D 折叠零点修正时，用极值和零输入分别检查中间溢出与半精度抵消误差。
* [量化 MV 在寄存器中完成后处理](quantized-mv-register-epilogue.md) - IME 点积结果写回临时数组再读出时，尝试在寄存器中完成修正与缩放，并验证长轴和舍入边界。
