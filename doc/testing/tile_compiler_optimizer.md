# 优化器测试约定

共享前端与目标特化优化器测试位于 `test/optimizer/`，编译为独立目标 `spacemit_ep_test_optimizer`（注册为 CTest `optimizer.spacemit_ep`，归入 `fast;full` 分层）。用以下命令构建和选择对应测试集：

```sh
cmake --build build/x86_64/Release --target spacemit_ep_test_optimizer -j
build/x86_64/Release/test/optimizer/spacemit_ep_test_optimizer --gtest_list_tests
build/x86_64/Release/test/optimizer/spacemit_ep_test_optimizer \
  --gtest_filter='OptimizerConvMatmul.*:OptimizerQdq.*'
```

主要用例按功能组织。

- `conv_matmul_specialization_test.cc`：Conv1D/2D/3D、ConvAdd 原地残差边界、DW/GDW、ConvTranspose 与 Runtime MatMul 专化。
- `qdq_fusion_test.cc`：QDQ 权重累加证明、HP 折叠偏置回退、实数输出 INT8 Conv、逐元素链式再量化与量化归约边界。
- `pattern_fusion_test.cc`：SE 模块融合与幂等性、Attention 融合与 Cast 移动、SwiGLU/GeGLU 门控融合。
- `canonicalization_test.cc`：Pool/LayerNorm/Normalization/LogSoftmax/Reduction 导入、Transpose/CSE/属性映射合并与 `module_init` 常量准备上提。
- `slice_propagation_test.cc` 使用 `SlicePropagation.*` 过滤器，覆盖共享残差、广播、静态视图、激活 Q/DQ、INT8 MatMul 和不应裁剪的分支。
- `symbolic_shape_test.cc`：动态符号身份规范化、Conv 动态空间与 SAME padding、YOLO Head 不等分 Split/Reshape、广播/Where/MatMul/Attention/LayerNorm 符号形状传播。

每例都要先构造使变换合法或非法的条件，再检查变换后的数据依赖和可观察输出。导入与完整流水线测试应从源图开始。检查属性前先确认预期算子存在，避免因搜索结果为空而误判拒绝用例通过。

对顺序敏感的别名测试在导入源图并完成 QDQ 和算法特化后，单独运行实际的优化流程。执行覆盖原数据的融合前，显式建立合法 PIR 调度，断言相关顺序和共享输入。
`AddNode` 的插入顺序不能约束 `SpineGraph::TopoSort` 中的独立算子。

| 验证项 | 所需证据 |
|---|---|
| Attention 融合与 Cast 移动 | `pattern_fusion_test.cc` 检查多头 Attention 融合、单轴 Cast 移动、导出与多消费者保护及 SSA 顺序。Default 的 `DefaultTensorLayoutPlan.AttentionKeepsPitchedQkvSplitViews` 核对末轴 Split 别名与 FP32 K 缩放。 |
| 目标特化与 ConvAdd 残差 | 固定前端切换原地残差覆盖选项，确保有真实消费者在 Add 之后读取旧视图；融合不能将原 Conv 特征读取移至残差写入之后。 |
| CSE 与属性映射 | 受保护的规范结果吸收重复项，后出现且受保护的重复项保持活跃；内容相同但插入顺序不同的属性映射应合并并按索引重连结果，属性值不同的算子保持独立。 |
| SE 幂等性 | 比较第二轮 IR、常量、初始化器和输出前，先确认第一轮已生成量化 SE 并折叠半精度权重。 |
| 量化归约与实数输出 | 实际流水线运行后检查轴、keepdim、输出形状和类型，以及显式 QDQ、实数输出和再量化边界。 |
| 运行时 MatMul 与符号形状 | 导入并特化含零维长、动态维和符号广播维度的源图，检查实际算法输出、符号身份与输入绑定。 |

即使共用测试环境，准入、可观察输出、量化和准备阶段的不同约定仍应独立验证。仅当保留的替代用例能证明相同条件时才合并或删除用例。用例数量减少不能证明正确性。
