# Tile-Compiler TCM 预算闭环与全局融合调度

> 本文确定 tile-compiler 中 TCM 预算、循环调度和融合分区三者的关系，作为实现依据。
> 设计须满足以下三项架构要求。
> 1. 在循环调度和分组聚类分析时**确定 TCM 使用预算，后续 lowering 不得超出预算**。
> 2. 按生命周期复用存储和分析预算时，必须**使用循环调度的结果**，通过**迭代式循环优化**求解，单次变换无法完成。
> 3. 将 op1 与 op2 融合会**改变整个调度策略**。决定扩大融合范围还是保持独立时，必须**比较全局代价**，不能逐个算子做贪心选择。
>
> 开始编码前请查阅以下权威源码并核对行号，不要凭印象判断。
> - 聚类与预算见 `src/paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.cc`（`RunGroupCluster` 第 1 阶段）
> - 预算分析见 `src/paddle/cinn/hlir/framework/spmd_temp_buffer_analysis.{h,cc}`（`AnalyzeTempBuffers`）
> - 预算接口见 `src/paddle/cinn/hlir/framework/spmd_temp_buffer_interface.{h,cc}`（`SpmdTempBufferInterface::GetBudget`）
> - 分配实现见 `src/paddle/cinn/optim/spmd_alloc_temp_buffers_pass.cc`（`SpmdAllocTempBuffersPass`）
> - 循环调度见 `src/paddle/cinn/hlir/spe/loop_schedule.{h,cc}`（`SolveLoopScheduleScored` / `TrafficOfOrder`）
> - 代价模型的带宽参数见 `src/paddle/cinn/hlir/framework/target_capabilities.{h,cc}`（`TargetCapabilities`）
> - 驱动流程见 `src/paddle/cinn/hlir/framework/tile_compiler.cc`（`RunGroupCluster` → `RunSpineBufferization` → `SpineGroupLoweringDriver`）

## 预算所依据的窗口信息

`AnalyzeGroupWindows` 为候选评估和冻结计划的物化提供统一的几何参数。C 级使用其中的 `capacity_shape`。
临时空间预算接口所需的前后两侧 halo 由 `ProjectLegacyHalos` 投影得到，不另做一次 halo 不动点迭代。
裁剪临时存储的逻辑尾部不改变静态分配容量或物理步幅。输入提取仅给出读取包络，不能缩小 DDR 中可读数据的定义域。

`schedule_budget`、`prepare_capacity`、A/B/C 各级生命周期及分配模拟器的管理职责不变。
已有的 `scheduled_read_operands` 仍用于排除精确调度中已计价的读取。
未声明调度的算子族从窗口计划获取重复读取边界的附加量，不再调用旧的反向传播，也不增加独立的 halo 惩罚项。打包右操作数的完整读取包络不能替代打包调度的精确流量统计。
原子算子在候选评估和物化阶段均按单个工作线程处理完整域，修复了原先按分块候选估值与实际不分块执行之间的差异。仍有一处已知差异。
原子组的整窗存储复制在 lowering 中可能按行分给全部工作线程，详见 `op_strategy.md` 的复制一节。按单个工作线程处理完整域会高估该复制的代价。

## 当前实现

- `EvaluateUnifiedFootprint` 和按生命周期执行的首次适配分配**只**计算每个工作线程的 TCM 峰值并提供 `fits`，不再将峰值占用算作一次 TCM 读取和一次 TCM 写入。
- `TrafficOfOrder` 按调用中数据的存放位置、宏步长和执行次数，分别累计 DDR 读取、TCM 读写、变换的等效字节数和计算操作数。
  未求解时采用的默认方案也通过同一函数计价。
- DDR 流量按所有工作线程在**整颗 SoC 上的总字节数**计算。除边界激活和输出外，还统计调度实际读取的权重、偏置及边界特征。
  准备阶段的数据源按工作线程的副本数计算，每份副本读取一次。
- TCM 流量分为准备和分块计算两部分。group_prepare 向目标写入数据，每个工作线程计一次。
  分块临时存储的访问、组内张量读取以及 C 级生产者写入都乘以最慢工作线程处理的分块数。调度已精确覆盖的使用方读取，不再按完整的 C 级遍历重复计价。
- `prepare_capacity` 选择 A 级驻留集合。
  `operation_schedule_budgets[i]` 将每个算子的 B 级求解器可用容量冻结为 `TCM − prepared_A − computed_residents − live_C[i]`，同时完整比较原有的 peak-C 统一预算候选。
  标量 `schedule_budget` 既保留保守基线，也供旧 IR 回退使用。搜索和 lowering 按相同的算子程序顺序回放该向量。
- `parallel_loop_size` 的上界在非原子组中取目标平台配置值和首个可切分空间轴长度除以工作线程数后向上取整的较大值。没有可切分的空间轴时沿用配置值。相同的分块形状会去重。
  因此，只有内存占用需要或代价更低时才会出现更细的 H 轴分块，不再受固定 `max_k=4` 的限制。

## 1. 预算的统一管理

候选评分、循环调度及物理分配共用每个缓冲区的生命周期和容量信息。分组层负责选择驻留方案及各算子的可用容量，lowering 负责回放该决策。
局部临时存储计划不得自行假设可使用设备的全部 TCM。融合除检查可行性外，还要比较边界流量和调度工作量。仅能放入 TCM 不足以证明更大的分组代价更低。

## 2. 组内调度与双层搜索

将三项要求纳入同一框架。**内层**对每个组做不动点迭代（要点 1 和 2），**外层**搜索融合分区（要点 3）。

```
GroupCost(g) = min over (macro_steps, axis_order):
                   TrafficOfOrder(...)              # 访问账本（规则式），时间化
                 + boundary_cost(g)                 # 新增：DDR round-trip（写回 + 读回）
               subject to:
                   level_A + level_C_peak(lifetime) + Σ level_B(macro_steps) ≤ TCM
```

外层每尝试一种切分，内层就通过一次不动点迭代求出 `GroupCost`，交给外层比较。

### 2.1 收敛性与迭代的必要性

内层不动点迭代的变量是各算子的宏步长向量，具有以下关键性质。

```
宏步长↑ → level_B↑ → headroom↓ → 宏步长↓   （单调有界）
```

单调有界保证**不动点迭代必然收敛**，无需依赖启发式判断。循环调度的宏步长决策会改变预算，预算又反过来约束宏步长，所以两者必须迭代至不动点，无法通过单次变换完成优化。

## 3. 带宽建模（分目标硬件画像参数）

`TargetCapabilities`（`target_capabilities.h`）按目标架构（`spacemit-k3` / `spacemit-k1` / `spacemit-k3-x100`）从共享的 `src/core/target_hardware_profile.h`（`spacemit::core::TargetHardwareProfile`，内嵌为 `TargetCapabilities::hardware_profile` 并同步 TileCompiler 常用顶层字段）加载带宽、缓存与算力参数，供 TileCompiler 与 Default 后端的代价模型将数据量与计算量**统一折算为物理时间（秒）**。

| 字段 | K3 (`A100`) | K1 (`A60`) | K3-X100 (`X100`) | 物理含义 |
|---|---:|---:|---:|---|
| `ddr_bandwidth_bytes_per_sec` | `30 GB/s` | `6 GB/s` | `20 GB/s` | DRAM 带宽，按**整颗 SoC / 目标核群**计算，所有工作核共享 |
| `tcm_bandwidth_bytes_per_sec` | `100 GB/s` | `25 GB/s` | `40 GB/s` | TCM/scratch 带宽，按**每个核心**计算 |
| `l2_bandwidth_bytes_per_sec` | `45 GB/s` | `8 GB/s` | `15 GB/s` | 单核 L2 流式带宽（有硬件 TCM 时用于计算非 TCM 惩罚） |
| `cluster_l2_bandwidth_bytes_per_sec` | `100 GB/s` | `20 GB/s` | `35 GB/s` | 单 Cluster 共享 L2 聚合带宽（无硬件 TCM 时按活跃 Cluster 数约束 L2 流量） |
| `l1d_bytes` / `cluster_l2_bytes` | `64 KB` / `1 MB` | `32 KB` / `512 KB` | `64 KB` / `4 MB` | 实测每核私有 L1D 与 4 核 Cluster 共享 L2 容量 |
| `has_hardware_tcm` | `true` | `true` | `false` | `shared_buffer()` 是否为独立硬件 TCM SRAM（`X60`/`X200` 同样为 `false`） |
| `per_core_flops_per_sec` | `20 GOP/s` | `6 GOP/s` | `10 GOP/s` | FP32 RVV 通用计算速率估计 |
| `per_core_int8_matrix_flops_per_sec` | `600 GOP/s` | `80 GOP/s` | `120 GOP/s` | IME2 / IME1 有符号 INT8 矩阵有效计算速率估计 |
| `per_core_fp16_matrix_flops_per_sec` | `400 GFLOP/s` | `12 GFLOP/s` | `20 GFLOP/s` | IME2 / RVV FP16 矩阵有效计算速率估计 |

代价模型按 `time = bytes / bandwidth` 与 `time = ops / flops` 统一换算耗时，从而比较不同性质的开销：

- **DDR 往返传输**用于外层融合决策与 Default Roofline，耗时按 `system_total_boundary_bytes / ddr_bandwidth` 计算。
  整颗 SoC 共享 DDR，不能再将带宽除以工作线程数，否则分片后的激活和输出开销会重复乘以工作线程数。
- **TCM 内临时存储流量**用于内层 `TrafficOfOrder` 与 Default TCM 拷贝，耗时按 `max_worker(read_bytes + write_bytes) / tcm_bandwidth` 计算。
  每个核心独占 TCM，不分摊带宽，读写量均根据实际调用中的访问信息计算。

> 分目标静态微架构画像统一存放在 `src/core/target_hardware_profile.h`（不改动 `spine-runtime` 的 `spert::BackendInfo` ABI）。
> `MakeTargetCapabilities` 与 Default 的 `MatMulTileAnalysis` 均按 `core_arch_id` 查同一份表；待 `BackendInfo` 未来扩展带宽查询字段后，只需在桥接处覆盖。

## 4. 内层迭代闭环（要点 1 + 2）

### 4.1 当前的逐组迭代流程

```
for tile_strategy in canonical_tile_strategies:
    computed_residents, setup = WorkerPreparation(all plans)
    if computed_residents > TCM: continue
    check ownership; propagate windows; derive level_C_peak
    for prepare_capacity in [TCM] + remaining ascending flip thresholds:
        prepared_A = DerivePreparePlan(all ops, prepare_capacity)
        if prepared_A + computed_residents + level_C_peak > TCM: continue
        schedule_budget = TCM - prepared_A - computed_residents - level_C_peak
        for budget_mode in [uniform_peak_C, operation_local_C]:
            budgets[i] = schedule_budget + (peak_C - live_C[i] if local else 0)
            macro_steps[i] = SolveLoopScheduleScored(access_facts[i], budgets[i])
            fits = UnifiedFirstFit(prepared_A, solved_level_B, level_C, setup) <= TCM
            score DDR/TCM/compute traffic and keep the best visited complete choice
```

- `level_C_peak` 由分块计划和传递的 halo 决定。`prepared_A` 随容量阈值变化。各候选的宏步长决策可精确推导 B 级占用。
- 阈值集合覆盖现有单调准备接口能表示的所有集合，无需穷举 2^N 种组合，也不引入特定模型的模式。全量准备方案无法给出后续分块代价的下界，不能据此提前停止。
  更小的中间窗口可能为 kernel 调度留出更大的空间。A 级按实际打包和填充后的常驻字节数计，包括偏置、常量及各算子的实际副本，不按原始权重大小计。
  计算生成的常驻数据和准备工作区始终参与完整布局。
- 最终由 `GroupPlan` 冻结驻留方案、预算和循环决策，后续只做回放。
- 容量循环得到每份计划中待准备候选项的 `resident_bytes` 列表后，这组数据同时用于计算 `prepared_A`（每个缓冲区按 64 字节对齐后求和）和 `EvaluateUnifiedFootprint` 中逐张量的 A 级占用。
  可选的 `prepared_buffers_by_plan` 与 `plans` 顺序一致。未准备时为空，已准备时保存各候选项的 `resident_bytes`。
  每个已准备张量对应一条 `[0, last_epoch]` 区间，与物化时逐张量按 64 字节对齐的布局一致。
  评估器校验列表长度和各值的非负性，兼容重载仍保留标量 `prepared_bytes_by_plan`。
  A/B 数组均按对应计划的实际位置读取，`plans` 可以与这两个数组同步重排，`ops` 仍保留执行顺序。同一 `source_op` 的重复计划会被显式拒绝。
  未提供列表时，仍按 `prepare_capacity` 解析原有准备规则，并在 `SpmdTempBufferCalibrationCache` 中同步保留逐张量的 `constant_buffers`。
- `RunGroupCluster` 还会在本次搜索内以不可变的算子标识和完整的标称输出形状为键缓存 `GetBudget`，这两项正是该接口的全部输入。
  缓存不跨运行复用，也不包含求解结果，更不替代准备、halo、特征来源或调度缓存各自的完整键。
- 静态 `AnalyzeTempBuffers` 可额外接收 `SpmdTempBufferCalibrationCache`（默认为 `nullptr`），按 `(op identity, 完整 nominal shape, 精确 int64 TCM capacity)` 复用原 `CalibratedLevelBytes` 成功返回的 A/B 结果。
  该缓存与上述原始 `GetBudget` 缓存相互独立，校准后的 A 与原始 A 不能互换。查询仍在原本逐算子校准的位置执行，查询前完成所有计划、来源和形状验证。
  若查询失败，则不写入默认值或“不适用”条目，也不能将错误降为候选不可行。缓存只由一次上下文不变的搜索中工作线程的评分器持有，并在其领取的区间行之间复用。
  操作数及其来源、逻辑形状、目标和注册表上下文均保持不变。物化、重连或销毁算子后不得复用缓存。
  标称形状相同时，不同工作线程网格或内层循环计划可共享 A/B，但每次仍须验证完整计划。工作线程的准备开销必须按当前计划计算，统计结果在该计划的准备容量循环内复用。
  完整的 A/B/C 区间构造、静态分配器以及所有错误检查和结果字段均保留。halo、组生命周期和求解器结果不进入该缓存。
  统一网格重载和 `EvaluateUnifiedFootprint` 继续使用各自原有的默认路径。

### 4.2 注入驻留方案与可用容量

- `parallel_dispatch` 携带 `prepare_capacity`、保守标量 `schedule_budget` 和逐计算算子的 `operation_schedule_budgets`。
  预算向量与 `external_loop_schedule` 同序，须严格检查长度、int64 类型及 `[0, TCM]` 取值范围。
  缺少预算向量的旧 IR 使用标量。
- `BucketLower` 单独使用准备容量调用 `DerivePreparePlan`。
  `TcmCapacity()` 接收可选预算，显式指定 0 时返回 0，只有未指定时才返回硬件容量。Permute 也通过该接口使用冻结预算。
- live-C 与统一分配区间共用同一次扫描，区间包含生产者和最后一个使用方两个端点，也包括 halo 和生命周期较长的分支。
  局部方案可能因内存碎片而失败，必须保留已完整求解并计价的统一方案。最终能否满足容量要求，仍以物理分配为准。
- 窗口算子的 lowering 不会重新求解驻留方案或宏步长（Stage-4 逐点优化见文末）。
  搜索与执行使用的规则若存在偏差，冻结计划、临时空间上限或回放校验就会显式报错。

### 分块执行前的准备计算

共享的区间构造逻辑预留准备阶段，随后才进入分块计算。`GetWorkerPreparation` 分别报告每个持久化张量和工作区张量的字节数。
计算得到的注意力值从准备阶段写入时起，一直存活到内层分块循环结束。激活工作区仅在对应的准备阶段存活。静态准入检查和考虑求解器结果的内存占用评估共用这些信息。
循环求解器会扣除计算生成的常驻数据、已暂存的常量及 C 级需求，但准备工作区不占用分块计算时的可用容量。

SE 注意力的代价按各工作线程负责的批次计算。准备阶段的 DDR 流量按整个系统统计，TCM 流量和 `setup_compute_ops` 则以最繁忙的工作线程为准。
分块调度只为 Multiply 建模，计入其特征和注意力值读取，以及 halo 窗口。准备代价只计一次，不乘以 `tiles_per_worker`。
初始化器的暂存偏好与计算所得注意力值的缓存大小相互独立。

### 4.3 按生命周期复用存储（已实现）

`SpmdAllocTempBuffersPass` 按实际 lowering IR 的访问生命周期分配临时缓冲区。
`ComputeSpmdScratchLayout` 为每个缓冲区构造闭区间 `[first write, last read/write]`，再调用 `SimulateSpmdAllocation`。
分配按 64 字节对齐，生命周期不重叠的缓冲区可共享字节偏移。
`SimulateSpmdAllocation` 和 `SimulateBufferAllocation` 使用以下两条确定性规则，减少碎片并避免分析与实际分配结果发生偏差。
1. **优先放置全局冲突的常驻数据**。
   任何大小大于零的区间若与所有非零区间都冲突（`birth <= min_death && death >= max_birth`，如在整个派发期间存活的已准备常量），就不可能与其他缓冲区共享偏移。
   优先从内存区基址开始，在 `[0, sum)` 范围内连续放置这些区间，可证明得到的布局不劣于任意合法布局，还能防止无法移动的中小常量分布在内存区中部，将短期可用空间割裂。
   这也使逐张量常量布局与连续基址布局完全等价。
2. **按两种顺序确定性选择布局**。第一种顺序优先处理全局冲突区间，再按字节数降序及 birth/death/name 全序执行精确的首次适配分配。
   若已达到同时存活字节数的精确下界（`global_max_live`），直接返回。
   否则按每个 `birth` 时刻同时存活的总字节数，计算各区间的峰值压力（`peak_pressure`）。
   第二种顺序仍优先处理全局冲突区间，随后按 peak_pressure 降序排列，其余按第一种顺序排列，再做首次适配。
   仅当第二种顺序严格减小 `peak_bytes` 时才采用，平局时保留第一种顺序。这样可消除仅按字节数降序贪心分配造成的非单调碎片。

分配变换只对实际分配前的 IR 计算一次布局，按其中的偏移量分配缓冲区，并通过可选的 `std::size_t* peak_bytes` 返回同一结果中的峰值。
驱动程序直接将其写入 `local_scratch_bytes`，不再另算布局。该输出由调用方持有，在对应的同步 `Run` 期间必须保持有效。
没有临时缓冲区时输出 0，否则在完成分配并清空 `temp_bufs` 后写回。
变换管理器原有的 Expr/Stmt 转换顺序保持不变，因此最终准入检查使用的峰值和物理偏移出自同一份实际分配结果。区域仍取各组峰值中的最大值。

实际生命周期提取遵循 `spmd_alloc_temp_buffers_pass.cc` 中的以下规则。

1. **条件中的顺序语句保持独立阶段**。`IfFusionPass` 可合并保护条件相同的代码。
   条件本身先占一个读取阶段，true/false 分支中的顺序语句各自递归保留独立阶段，嵌套 If 也遵循此规则。不能将合并后的多个调用压缩到同一存活时刻。
   两个分支按顺序嵌入分析区间，取所有可能访问中最早的写入和最后的读写。后续共同读取还会延长生命周期。条件表达式中的张量引用只计读取，不作为生命周期起点。
2. **计算循环保守地视为一个阶段**。
   在保护条件内部遇到 For 时，整个循环占一个阶段，循环内的全部参数和条件读取都计入该阶段，不再进入 `IsDispatchFor` 分类。
   这样能避免跨迭代仍需读取的数据与同一循环中后续使用的工作区重叠。保护条件之外的派发层仍按已有结构规则遍历。
   提升到计算循环外的前置 Evaluate、准备和计算语句分别保留独立阶段，不再把前置语句强行并入后续计算。
   这样，已物化卷积的 im2col、打包和权重处理也保留各自独立的阶段。
3. **收集访问时遍历完整表达式**。
   `CollectIRNodes` 找出 Call 参数和 If 条件中的全部张量引用，包括 Load、`cond ? tensor+offset : nullptr`（`spe_row_ptr`）和嵌套表达式。
   计算 For 内的 If 条件也必须计入读取，否则缓冲区可能在条件求值前被复用。
4. **延长串行派发循环中不变量的生命周期**。每个工作线程重复运行 `tile_inner` 共 k 次。
   若缓冲区在循环外创建、在循环内读取（如 group_prepare 常量），每次迭代都要重新读取，生命周期必须延长到循环结束。
   循环内生成且每次迭代都重写的数据仍按已有的单次迭代区间处理。

`spmd_temp_buffer_analysis.cc` 和 `spmd_temp_buffer_interface.cc` 通过以下三条规则使预算与物化一致。

- **A 级只对暂存路径计价，并按张量区间建模**。
  RVV mmt4d（`perm_inner == true`，f32 路径）直接从 DDR 读取打包的右操作数，权重不驻留，A 级为空。
  准备路径给每个已准备候选项生成一个独立区间（`const_<i>_<b>`，覆盖 `[0, last_epoch]`），不合并为单一的 `const_buffer`，与物化时逐张量按 64 字节对齐并放置的规则一致。
- **C 级按物化形状计价**。每个组内值的字节数按生产者的标称分块 ⊕ halo 计算。
  阶段 C 会将 PIR 结果的类型改为这一形状，lowering 实际也按此分配。halo 具有**传递性**。
  例如，步长为 2 的池化输出经过 1x1 卷积后，若 3x3 卷积需读取 halo，池化输出自身也要加宽。
  仅取各使用方传播窗口的并集会漏掉这条反向传播，使搜索接受随后会被物理布局拒绝的分组。
- **B 级对每个缓冲区分阶段计价**。
  搜索评分通过 `EvaluateScratchPhases`（`loop_schedule.cc`）采用与 `ApplyLoopSchedule` 相同的 `loop_deps.empty()` 规则，将 `outermost` 前置调用映射为各自独立的顺序阶段（`0..P-1`），将循环内调用合为一个保守阶段（`P`）。
  同时导出 `input_last_phase`（最后一个带 `tcm_tensor_reads` 的阶段，默认为末阶段）和 `output_first_phase`（首个计算或写入输出的阶段）。
  `EvaluateUnifiedFootprint` 按算子的阶段序列构建 `op_base[i]`，将 B 级缓冲区放在 `[op_base[i] + birth_phase, op_base[i] + death_phase]`，将 C 级边放在 `[op_base[p] + output_first_phase[p], max(op_base[c] + use_phase)]`（第 0 号操作数使用 `input_last_phase`，其余操作数保守取末阶段）。
  这样，对于二维物化卷积等多阶段算子，搜索与物理 `WalkOps` 具有相同的逐张量字节粒度和阶段重叠图。

针对 effb1 f32、irv2 t4 和全 f16 链问题的根因，后续批次又统一了四项分析与物化规则。

- **评分必须按程序顺序索引**。搜索按 BFS 顺序累积候选，物化按程序顺序生成代码。区间构造、逐算子计划向量和写入的计划信息都按传入顺序索引。
  在多分支图（如 Inception 的 mixed 层）中，两种顺序不同，导致某个值的生命周期结束槽位发生偏移。
  irv2 t4 曾出现估值为 355328、实际物化为 393728 的情况，相差一个 38400 字节的打包槽位。
  修复后，评分入口先执行一次 `SortAndUniqueByProgramOrder`（`spine_group_cluster_pass.cc`）。
- **实际布局与搜索共用阶段语义和模拟器**。`SpmdAllocTempBuffersPass` 保留独立的前置语句阶段及保守的计算 For 阶段。
  搜索通过 `EvaluateScratchPhases` 导出等价的阶段图，两者共用同一个确定性的 `SimulateSpmdAllocation`，优先处理全局冲突的常驻数据，并比较两种放置顺序。
- **没有声明器的算子依赖静态 GetBudget 回退，预算必须反映实际占用**。
  `se_module` 曾注册为 identity（B 级占用为 0），`DeclareLoopSchedule` 又没有 se_module 分支，导致搜索完全忽略其临时存储。
  effb1 f32 的单算子组因此在派发时超出容量（622400 > 393216）。修复分两部分。首先，f32 行主序 SE 权重不再进入 TCM。
  MV 在每个批次恰好读取每个权重元素一次，无法通过复用分摊暂存带来的额外流量，宽 SE 头仅 [c0*C] 区域就大于整个 TCM。
  现在与打包的 fp16 路径一样，直接从 DDR 常量流式读取（`nn.cc` 中的 LowerSEModule）。
  其次，剩余 [C]+[c0] 向量由 `SEModuleTempBufferInterface` 按 (C+c0)*elem 计价，与分块无关，和 lowering 的分配依据相同。
  identity 注册清单的含义随之收紧，**列入 identity 的算子必须确实不使用临时存储**，否则需要声明器或提供真实预算的接口。
  Softmax 和 LogSoftmax 的 `SoftmaxTempBufferInterface` 按完整归约长度 `n` 计价。
  末轴 CN 使用 `n+8` 个 FP32 元素。
  非末轴 NC 将独立的末轴列数限制到 `c_capacity=min(column_tile, logical_last_extent)`，使用 `c_capacity*(n+1)` 个 FP32 元素。
  外层循环遍历其余独立轴，列尾块只传实际列数并复用同一块工作区。
- **声明器计算内存占用时纳入 bias_pad 和 mm_bias_pad**。
  按 kernel ABI，mmt4d 尾处理为每块固定读取 nb 个偏置，与尾部裁剪无关。
  当 OC 或 N 不是 nb 的整数倍时，物化侧需要一份 [ceil(n/nb)*nb] 的 f32 暂存副本。
  现在声明器将其计入占用，避免接受仅因填充就超出预算的计划。iv3 f16 曾出现 393728 与 393216 的差异，恰好相差一份 [128]f32。
  **判定所用的 n 是当前声明的计算问题的通道数**。
  分组卷积使用 `ocg = OC/group`（`ConvGroupProblemChannels`），不能使用整个张量的 `OC`。
  实际分组模型中，可能始终满足 `OC % nb == 0`，但 `ocg % nb != 0`。
  若按 `OC` 判断，就会**声明无需这份暂存空间**，而 lowering 仍需使用它。
  暂存调用找不到可绑定的访问信息就会被直接丢弃，导致填充缓冲区已分配却从未写入，尾处理读到未初始化的共享内存（resnext50 实测）。
  同一判据也用于 int8 缩放因子的填充（`DeclareDenseSchedule` 中的 `problem_channels`）。
  同样，**该副本的字节数按偏置自身的 f32 宽度**计算。若误用输入元素宽度，fp16 输入时就只会复制一半的数据，导致尾块读到未初始化内存并产生数值错误。
  **启用预先准备时不再需要这项暂存操作**。group_prepare 按补齐后的布局驻留已准备的偏置。
  候选项的 `resident_bytes` 按填充后的大小计算，复制时仍只搬运实际的 n 个值。
  声明器不再声明 `kCallBiasStage` 访问信息或 `bias_pad` 的内存占用，计算时直接读取已准备的缓冲区。
  A 级计价（`CalibratedLevelBytes`）也按各候选项的常驻字节数求和，与物化侧使用同一组缓冲区。
- **完整权重驻留规则按暂存的常量集合计价**。卷积声明器的 `weight_full_fits` 过去只比较权重本身的大小，遗漏偏置及整份读取的标量。
  现在比较 GetPrepareCandidates 的总大小与最小特征驻留量之和，通过 `staged_constant_bytes` 参数传入，搜索与 DerivePreparePlan 共用同一来源。
  相应地，lowering 采用 `weight_full_fits = weight_prepared || decl.weight_full_fits`，因为已准备的权重本就完整驻留，预算侧标志不应否决已经发生的暂存。
  判定能否放入时采用**非严格比较** `<=`，与求解器的 FitsInSharedMem 和派发的 `scratch_bytes <= shared_bytes` 一致。
  严格比较 `<` 会拒绝恰好占满 TCM 的合法布局。schedule_budget 为 0 也是合法情况，求解器回退到基础分块，不再抛出异常。
- **直接卷积特化的准入检查**按组比较 `DirectConvMinimumFeatureResidencyBytes(mb,kb,kh,kw,sw,ic,elem)` 和 `PerCoreTcmBytes()`。
  这一保守阈值只包含 `kh*mc_window*ceil(ic/kb)*mb*kb*elem`，因为打包的右操作数可以留在 DDR。紧凑行布局的实际需求可能低于该阈值。
  通过准入不能证明完整调度能放入 TCM，统一布局仍须计入 halo、物理读取保护、常量和尾处理的临时存储。回退到 im2col 也不保证能放下。
  未预先准备权重的 DirectConv 同时声明暂存右操作数和从 DDR 读取右操作数两种候选。能否预先准备完整权重仍由外层根据准备容量决定。
  选定的 `staged_read_operands` 与物化后的四轴形状一起冻结。

### 4.4 将宏步长决策提取为纯函数，解耦决策与 IR

当前 `SolveLoopSchedule` 嵌在 `LowerOp` 内，涉及 `nn.cc` 中的五处实现，即 im2col-mmt4d、direct-conv、dwconv、pool 和 mmt4d-constant。
流程从决策直接进入 `n_tile` 计算和 IR 生成。要支持迭代，必须能在不生成 IR 的情况下反复试算决策。

- 将宏步长决策提取为纯函数 `SolveXxxLoopSchedule(ctx, ...) → LoopScheduleDecision`。
- `LowerOp` 接收外部决策，由迭代循环传入收敛结果。默认仍使用内部求解器以保持兼容。

## 5. 外层融合搜索（要点 3）

### 5.1 补全边界代价模型

`TrafficOfOrder` 统计组内调用的访问量。跨组 DDR 写回和读回由 GroupCost 的边界遍历与调度中的张量读取共同累计。

```
boundary_cost(g) = Σ over g 的 DDR 边界张量:  system_total(write_back_bytes + read_back_bytes) / ddr_bandwidth_per_soc
```

只有为这一代价建模，才能比较两种方案。融合能省去往返传输，但宏步长会缩小。保持独立可将宏步长取到最大，却需承担往返传输的代价。

### 5.2 BFS 拓扑区间动态规划

当前保留算子 BFS 和极大线性链商图 BFS 两种顺序，均逐根以 FIFO 展开就绪后继。只有连接唯一后继和唯一前驱的边才构成链。
链展开后，候选中的新增成员仍必须直接连接已有成员。对硬切点之间满足前缀连通条件的连续拓扑区间评分，以前缀动态规划选出总代价最低的划分。
比较两种顺序各自的最优总代价，平局时保留原算子 BFS。链内硬切点仍生效。按有序序列去重的候选只评分一次，选定获胜顺序后才冻结完整策略数据。
单次追加成员后，代价暂时增加或候选暂时不合法，不代表加入完整使用方链后仍是如此，因此不以此为由提前结束区间枚举。每个候选内部联合选择外层分块、准备容量和循环调度。
分组成员固定后，先尝试全量准备。即使该方案可行，也要继续比较其他分块和准备容量组合。
详见[融合与切分搜索](fusion_tile_strategy_search.md#5-bfs-拓扑区间融合搜索)。

原子算子及需要边界输入的算子决定硬切点。归属、逃逸输出及 TCM 容量按完整候选校验。
长度为 n 的硬切段最多对 O(n²) 个区间评分，以额外的编译工作换取比较那些可能先增加代价、随后产生收益的融合机会。

## 6. 实现位置

| 项 | 文件 | 动作 |
|---|---|---|
| 带宽参数 | `target_capabilities.{h,cc}` | ✅ 已实现（`ddr/tcm_bandwidth_bytes_per_sec` 及其访问器） |
| 注入可用容量 | `tile_op_strategy.h` 中的 `TileLoweringContext` | 增加 `schedule_budget`，由 `TcmCapacity()` 返回剩余可用容量 |
| 计算可用容量 | `spine_group_cluster_pass.cc` | 搜索时扣除常驻数据和各算子的 live-C，保留统一方案，lowering 只回放冻结预算 |
| 按生命周期复用存储 | `spmd_alloc_temp_buffers_pass.cc` | 将连续累加改为按区间分配，利用生命周期差异复用空间 |
| 将宏步长决策提取为纯函数 | `nn.cc` 中的五处实现及 `loop_schedule.cc` | 提取 `SolveXxxLoopSchedule`，由 `LowerOp` 接收外部决策 |
| 候选容量检查 | `spine_group_cluster_pass.cc` | 针对每个完整预算方案求解宏步长，回填各缓冲区的 B 级占用，再按统一的生命周期分配规则检查 |
| 边界代价模型 | `loop_schedule.cc` 及新增的 `fusion_cost` | 用 `boundary_bytes / ddr_bandwidth` 换算为耗时 |
| 外层搜索 | `spine_group_cluster_pass.cc` | BFS 拓扑区间动态规划 |

## 7. 现状与规划

| 项 | 状态 |
|---|---|
| 将带宽参数纳入 `TargetCapabilities` | ✅ 本轮已实现 |
| 按生命周期复用存储（按区间分配及三条提取规则） | ✅ 已实现。A 级只对暂存路径计价，C 级按物化的标称分块 ⊕ halo 计价，与实际分配共用模拟器 |
| 统一三级预算（注入可用容量） | ⏳ 阶段 1 |
| 将宏步长决策提取为纯函数，在各组内做不动点迭代 | ⏳ 阶段 1 |
| 边界 DDR 往返代价模型（折算为时间） | ✅ 已实现，按整颗 SoC 的总流量计算 |
| 融合的 BFS 拓扑区间搜索 | ✅ 已实现，比较完整候选的代价 |
| 验证（x86 lowering 单元测试、K3 `onnx_test_runner -e spacemit` 正确性验证和 resnet50 溢出修复） | ⏳ 阶段 3 |

## 8. 适用范围与限制

- 使用声明式内层调度和拓扑区间动态规划即可完成结构优化，无需外部 MILP 求解器（HiGHS）。
- 不改动调用内部逻辑，不做多面体变换。
- 原子算子、完整特征边界和分块归属是外层搜索中保证正确性的硬约束，不参与代价比较。搜索不得放宽这些约束，否则将破坏分块对齐和 halo 几何稳定等既有不变量。
- 带宽使用固定常量，不做运行时实测标定。若后续需要更准确的参数，可在 `BackendInfo` 扩展后回填。

### 外部残差输入与直接卷积打包

融合候选来自从指定根节点出发的算子 BFS 或极大线性链商图 BFS，均为前缀连通的连续区间。每种顺序分别做区间动态规划，总代价相同时选原算子 BFS。
链不强制融合，按完全一致的有序序列对候选去重，既遵循评分器约定，又可避免重复评分。外部前驱已在较早的组中执行完成，仅因它提供 DDR 输入，无需在残差 Add 处切组。
每个候选策略仍须满足归属、逃逸输出、共享边界提取坐标框架及 TCM 预算约束。对于共享输入，每个使用方的标称提取尺寸和原点都必须相同。
不兼容的策略在物化前就会被拒绝，物化器仍保留断言作为最终检查。

直接卷积不再仅为打包而要求特征位于 DDR。其 lowering 规范化输入坐标框架，与其他使用感受野的算子一样，先将该框架裁剪到图像范围内。
调度按实际的 DDR 或 TCM 数据源计算打包读取的代价。打包临时空间的占用仍显式记录，独立于数据源的驻留位置。SE 和改变布局的使用方保留要求完整特征的边界约定。

### 组内共享输出

只要实际分块步长一致，就允许多个 DDR 输出和多个使用方。搜索逐个验证策略，不用默认分块计划预先筛选，也不要求未分块的空间维度相等。
边界输出仍驻留在 DDR，只写入核心区域。同一工作线程上的生产者完成后，融合的使用方可以读取该核心区域。仍禁止读取其他工作线程的核心区域。
此检查使用传递后已收敛的 halo 窗口，包括经过逐点中间算子传播的 halo。
外部使用位置重连到派发结果，内部使用位置保留生产者的 SSA 值，lowering 让该值与同一份完整输出共用存储。

正向遍历完整形状时，在处理内部使用方之前，必须先根据完整的 DDR 输出类型初始化生产者的逃逸值。它们在区域内的局部类型只能描述一个分块。
若将这些类型当作图像形状，即使通过归属和 TCM 容量检查，后续工作线程仍可能算出负的打包窗口。
反向遍历保留初始化时确定的 DDR 核心区域坐标框架，不将使用方临时存储的 halo 合并到逃逸输出。

临时张量保留标称物理容量和步幅，包括空间 halo。其非空间轴的逻辑长度不能超过从当前全局原点算起的图像剩余长度。
最后一个通道分块未占满时，不得将补齐的块作为有效输出调度，否则下游 kernel 可能收到负的通道数。
残差、卷积和深度卷积的端到端测试夹具覆盖完整输入通道读取，以及未占满的临时通道分块。

打包 MatMul 使用全局输出通道坐标索引权重块、偏置、缩放因子和列和，使用物理坐标计算输出地址。这两套坐标在 DDR 输出上相同，在融合的 TCM 输出上不同。
准备偏置时使用完整的逻辑通道数，输出步幅则按临时存储的分配形状确定。QDQ 分类器尾部的端到端用例会在不同线程数下验证此差异。


### Permute 固定的 B 级工作区

框架声明将准备容量和调度可用容量作为两个独立参数接收。Permute 可选的三缓冲区工作区只使用后者。
采用暂存时会产生三个 16,384 字节的区间，生命周期均与同一算子一致。
因此，`EvaluateUnifiedFootprint` 和最终缓冲区分配保持相同的粒度，均按 64 字节对齐。直接路径的 B 级占用为零字节。
经证明合法的矩阵合并只改变执行几何参数，不改变上述内存分配和组归属。输入驻留与其他已调度的张量读取共用同一规则，根据生产者是否位于组内且结果不逃逸来确定。

按块计算合并前的标称访问流量，包括内部缓存的读写。此计算不增加额外分配，也不会再次从已记录的可用容量中扣除求解得到的 B 级占用。
最终的 DDR 和 C 级输出写入仍由现有的分组流量统计逻辑负责。

## Stage-4 物理绑定后的逐点执行优化

卷积和 Permute 继续回放 Stage-3 选定的驻留方案与宏步长。
逐点执行优化在常规 lowering 和 Optimize 之后处理实际调用，此时已能获取分段的行跨度和完整的工作线程执行体。
优化不能改变组成员、网格、窗口、halo、已准备数据的驻留方式、`schedule_budget` 或 `prepare_capacity`。

同一条 `FuncPassManager` 流程依次运行 `PointwiseExecutionPass`、分组验证和 `SpmdAllocTempBuffersPass`。
入口只做一次 Expr 到 Stmt 的转换，出口只做一次 Stmt 到 Expr 的同步。每个有收益的候选项局部替换一个原有调用，并追加新的临时缓冲区。
已有的生产者缓冲区和预加载缓冲区保留。处理候选项时，不对 PIR 重新做 lowering，不重建调用信息，不深拷贝函数，也不重新运行 Optimize。

`ComputeSpmdScratchLayout` 分析**当前工作线程的完整执行体**，包括准备操作、仍存活的生产者以及先前已接受的优化位置。
准入以每个工作线程在后端上的实际物理 `shared_mem_size` 为准，不使用剩余调度预算。若候选被拒绝，则还原该位置和临时缓冲区列表，按排序尝试下一个分块。
最终分配使用已接受的 IR 和缓冲区。组内可选的已批准布局记录所有字节偏移量及峰值。在写入任何物理偏移量之前，分配器会通过相同分析重新计算，并同时核对偏移量和峰值。
算子 lowering 实现未增加逐点专用的读取接口。

新临时存储通过显式 Alloc 语句传入 SPE 代码生成环节，无需新增函数参数或缓冲区类型转换元数据。现有的副作用规划器可以识别新增的复制操作，负责安排同步。
不会插入逐点算子专用的同步屏障。

<a id="convtranspose-workspace"></a>

## ConvTranspose 工作区

搜索、最小预算报告和 lowering 都调用 `DeclareConv2dTransposeMmt4dSchedule`，并使用配套的 `PlanConvTransposeScratch` 分配模型。
设求解得到的输出宽度 Wm 是 `stride_w*mb` 的整数倍，令 `Mp=Wm/stride_w`、`Kp=ceil(ICg/kb)*kb`。
通用路径中四个数据缓冲区和一行 FP16/INT8 填充数据同时存活。`C` 是列数据类型（浮点输入时使用与之匹配的 F16 或 F32，INT8 输入时使用 I32）。
`A` 是累加器数据类型（浮点输入时使用 F32，INT8 输入时使用 I32）。

| 缓冲区 | 字节数 |
|---|---|
| 打包特征 | `Mp*Kp*sizeof(T)` |
| 当前采样点的列数据 | `Mp*nb*sizeof(C)` |
| 当前计算负责的输出累加器 | 通用路径为 `Wm*nb*sizeof(A)`，单贡献 INT8 直接写回时不分配 |
| 当前采样点和 N 块的权重 | `Kp*nb*sizeof(T)` |
| 所有目标上的填充行（FP16 填零，INT8 填输入零点） | `Kp*sizeof(T)`，按分配器要求对齐 |

权重每次只暂存一个采样点的一个 N 块，不预先驻留全部权重。列缓冲区的容量不乘 KH*KW。
偏置为只读 FP32 向量，显式提供有效通道数，因此通道尾部无需为补齐后的偏置分配临时缓冲区。输出的物理行跨度独立于打包累加器的行跨度。
运行时尾部的实际长度限制写入范围，缓冲区容量则完全由冻结的调度决定。

特化阶段在准备权重前固定公开布局，FP16 使用 16x32x8，FP32 使用 8x32x8，INT8 使用 16x32x16。目标能力掩码只用于选择公开的矩阵计算架构。
FP16 填充容量采用 `SimulateSpmdAllocation` 的对齐规则，因此逻辑 Kp=8 的一行按 64 字节分配和计价。
对于标量和 IME2 目标，调度和 lowering 使用相同的物理内存占用。若最小方案超出 TCM，则报 ResourceExhausted。
没有私有的 MB8 FP16 回退实现。例如，ICg=4096、stride_w=8 时，公开 FP16 布局至少需要 418816 字节，超过 393216 字节的预算。
与以前的私有矩阵实现相比，此处有意缩小了可行范围。

lowering 还会根据该方案的精确调度可用容量验证回放的决策。求解器失败时不得生成基础方案，存储计算一旦检测到溢出就必须报错。

分块权重大小、填充后通道数的向上取整、临时空间乘积及调度流量求和都采用带溢出检查的 int64 运算。带类型的初始化算子与调度声明共用这些计算。
即使原始张量大小可表示，填充或最小打包特征块也可能超出存储范围。此类几何参数在分配或调度搜索之前就会触发 ResourceExhausted。
还会检查声明的最大宏步内存占用和整块访问上界，确保共享调度评估器不会收到发生溢出的 ConvTranspose 计数值。
