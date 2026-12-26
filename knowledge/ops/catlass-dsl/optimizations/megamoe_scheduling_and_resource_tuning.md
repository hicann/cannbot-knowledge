---
type: Optimization
title: "MegaMoE 调度、GMM2 滞后与资源预算调优"
description: "基于 CATCCOS MegaMoE 固定源码整理 wave budget、GMM2 lag、共享专家和 UB/L1 容量候选，并区分可验证假设。"
tags: [task.optimization, topic.performance.optimization.optimization_overview, topic.mixture_of_experts, topic.tiling, topic.implementation.synchronization]
status: draft
sources:
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/README.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/policy.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/layouts.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/constants.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/schedule.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/benchmark.py
  role: evidence
created_at: '2026-12-17T03:10:27Z'
updated_at: '2026-12-18T06:52:18Z'
platforms: ['950']
verified:
- {by: "process:catccos-source-audit", at: '2026-12-17T03:10:27Z'}
---
# MegaMoE 调度、GMM2 滞后与资源预算调优

## 接口与概念

本卡的源码机制来自 CATCCOS MegaMoE 单 MIX 样例，优化候选中除源码已采用的策略外均未在当前
工程完成配对实测，不能直接宣称收益。算子的完整数据流和同步契约见
[MegaMoE 单 MIX 通算融合算子](../guides/operator_playbooks/moe/mega_moe.md)。[^readme]

MegaMoE 优化有三个耦合轴：

1. **调度**：每 wave 的 M256 块预算、GMM1/GMM2 顺序、task 轮转；
2. **驻留**：FP32 激活、量化结果、权重槽和 ready 状态占用的 UB/L1；
3. **通信/计算错位**：Dispatch/GMM1、GMM2/Combine 的 overlap 与跨 rank 完成时机。

任何单轴候选都必须先证明正确性，再用同配置 profile 和 paired benchmark 比较；不得同时改变
wave budget、tile、量化格式和 communication batching。

## 用法

### 当前源码已经采用的调度

令 `A=workers`、`I` 为中间维、`H` 为 hidden、`E` 为每卡路由专家数、`S` 为共享专家数：[^policy]

```text
T = ceil_div(2A, ceil_div(2I, 256))

Decode:
  S == 0 or B < A -> 2T
  其他             -> max(2T, min(E, 2A))

Prefill:
  max(T, ceil_div(A, ceil_div(H, 256)))
```

- `B<=256` 为 Decode，`B>256` 为 Prefill；
- `B>=512` 时 GMM2 滞后一个 wave，末尾补跑；
- 显式 `m_groups_per_wave` 可覆盖默认预算；
- 调度边界 `B=256/257` 和 `511/512` 是性能对照的必测点。

预算是延迟和驻留之间的折中：过小会频繁在 GMM1/GMM2 间切换，过大增加激活驻留、首包延迟和
UB/L1 占用。共享专家存在且 `B>=A` 时增大 Decode 预算，允许 AIC 多推进路由 GMM1，让 AIV1
处理共享 tile；其收益依赖 shared 工作量与资源占用，不能外推到 `S=0` 或 `B<A`。[^readme][^policy]

### 资源规划是可复算约束

以下候选必须由源码中的 host policy 和 layout 重新推导，不能跨 shape 复制常量：[^layouts][^policy]

- `default_m_groups_per_wave`：Decode/Prefill、shared 和 `B/A` 关系决定 wave 预算；
- `estimate_ready_flag_elements(max_output, local_experts, workers)`：按 max output 和本地专家估算
  ready 区规模；
- `plan_input_config`：按 capacity、topk、world、local experts、hidden、max output 和 AIV job 数
  分配固定区、ring buffers、reset 与累加器；
- `_unpermute_ub_partition`：按 `8192/topk`、权重区和 2–6 组输入槽规划行/列 Unpermute；
- `FusedLayout` 的分阶段容量检查：UB、L1、L0A、L0B、L0C 必须覆盖最终 dtype、tile 和 shape。

Route ring 槽必须按固定源码保留双重取整边界：[^policy]

```text
matched = ceil_div(n + topk - 1, topk)
slot_bytes = align_up(matched * 4, 32)
```

`topk=6,n=12288` 时结果为 `matched=2049`、`slot_bytes=8224`；若化简为 `ceil_div(n,topk)` 会得到
8192，六槽少算 192 B。修改 hidden、intermediate、topk、experts、shared、workers、capacity 或
dtype 后，必须重新计算全部槽数、对齐、尾块、live workspace 和峰值。

FP4→FP8 权重 prologue 的 L1 固定占满 512 KiB：A data `3×64 KiB`、B data `4×64 KiB`、
scale A `2×16 KiB`、scale B `2×16 KiB`。更换权重格式或 tile 后，容量账必须整体重做，不能只改
一个槽数。[^layouts]

Ascend 950 的 L0A/L0B 物理容量各 64 KiB；官方 MegaMoE 的 `L0_STAGE_BYTES=32 KiB` 是单槽大小，
`mega_moe.py` 各分配 2 槽，因此资源峰值是 64 KiB，不能把单槽 32 KiB 误当成层级总容量。[^constants]

## 代码模式

### 候选优化轴

| 候选 | 预期收益来源 | 主要风险 | 需要证据 |
| --- | --- | --- | --- |
| 调整 `m_groups_per_wave` | 减少 GMM1/GMM2 切换或减少激活驻留 | 首包延迟、UB 压力、通信延迟被放大 | 边界 B、resident bytes、rank max p50/p95 |
| 调整 GMM2 lag | 隐藏激活与 GMM2/Combine 延迟 | ready 驻留过长、尾部补跑 | B=256/257/511/512、kernel timeline |
| shared 存在时增大 Decode wave | 路由/共享 tile 重叠 | shared 少或无任务时无效 | `S` 与 B 扫描、AIC/AIV1 忙闲 |
| tile ready 替代 expert ready | 更早启动计算 | 计数和释放复杂度、死锁 | 生产者计数、错误/空 expert 用例 |
| peer-first 跨节点调度 | 优先掩盖远端延迟 | 本地任务延迟与公平性改变 | 多机慢 rank 与通信占比 |
| 增加 L1/UB 槽或改队列 | 改进搬运 overlap | 容量不足、occupancy 或事件增加 | 容量账、队列 profile、单轴消融 |
| `H%128==0` 时使用列 Unpermute | 改善大 hidden 尾块与 UB 复用 | 列 tile 过小或路径转换开销 | 行/列路径对照、UB scratch |
| 关闭 `debug_intermediates` | 去除调试写回和 ready | 不影响正确性，但失去诊断输出 | 功能回归与生产布局分开 |

### 可证伪实验流程

1. 冻结当前正确性基线，记录 kernel/reference/workload/checker 哈希和完整多 rank 结果；
2. fresh profile 定位最慢 rank 的首个瓶颈，不能只看自身平均；
3. 一次只改一个候选，先写预期改善的指标和可能回退的指标；
4. 通过 focused 与完整多 rank 正确性后再配对计时；
5. 未超过噪声门槛、慢 rank 未改善或带宽下降即拒绝并恢复 best；
6. 结论只适用于测过的 platform、world size、topology、transport、shape 和输入分布。

## 约束

- 源码中的调度选择是基线，不等同于任意 workload 的最优解；优化结论必须自己测量。
- 小批次 Decode 更关注延迟和 GMM2 同 wave；大 Prefill 更关注吞吐、驻留与 lag 尾部。
- 所有资源规划必须在 host/编译期冻结；运行时改变 layout 不能沿用旧 workspace。
- 不能为了腾出 UB 删除 alignment、哨兵或 ready guard；应缩 tile、增轮次、回退路径或明确拒绝。
- 不得把其他环境 README 中的 p50 收益写成当前硬件承诺；引用时注明版本、shape、rank 数和口径。
- 资源规划除申报容量和峰值外，必须给出 `resource_plan.derivation`（真实 shape/tile/formula 与
  五级 `min_bytes`）；最低需求不得低于 1 KiB，容量和申报峰值不得低于该值。1 字节占位缓冲、
  `required_bytes=available_bytes=0`、只改 capacity 不重算 shape/tile 都不能作为优化依据。
- 优化 MegaMoE 时必须重跑阶段调用图、checker 自检、逐阶段证据、最终坏元素/最大误差一致性、
  129 次同布局 epoch/双 bank 测试和 MegaMoE 动态边界；不能复用旧阶段或旧 epoch 结果。
  阶段/设备用例数量必须来自真实运行，不能写无法对应到设备运行的 `cases`。Host 集合调用
  不得由本地 cache/window-ready/编译缓存命中决定；单 rank 配置/epoch/ID/缓存故障必须由各 rank
  一致决策。Full Test 必须保留逐 case 原始运行证据，禁止汇总脚本硬编码通过状态；单 case
  finite/rank/metadata/源码 SHA/坏元素/NaN/超差比例必须能被复算发现，正式/调试对比必须给出
  真实 case 而非空列表。

## 失败表现

- 带宽上升但最慢 rank 延迟变差：通信与计算争用或 peer 分布不均。
- 首轮快、连续 launch 变慢或错：保留状态、double bank 或缓存没有按轮重置/推进。
- 大 B 出现长尾：GMM2 lag 导致末尾补跑，或激活驻留占满 UB/L1。
- shape 放大后编译失败或 buffer overlap：沿用了小 shape 的 M256/route/Unpermute 常量。
- 单轴结果不稳定：同一轮同时改了 tile、队列和 wave budget，无法归因。

## 验证方法

正确性先覆盖源码完整用例，再对每个候选增加边界 case；性能使用同配置多轮采集，每轮取最慢
rank，保留均值、p50、p95、remote bytes、effective GB/s 和 utilization。完整门禁与采集口径见
[多 rank 正确性验证与性能采集](../guides/multi_rank_validation_and_profiling.md)。[^benchmark]

[^readme]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/README.md> 固定提交中的调度策略、shape 边界、共享专家和性能口径。
[^policy]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/policy.py> 固定提交中的 wave、Route 与 Unpermute 规划函数。
[^layouts]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/layouts.py> 固定提交中的阶段 layout、L1/L0/UB 容量账和 fallback。
[^constants]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/constants.py> 固定提交中的 `L0_STAGE_BYTES=32 KiB` 与 L1/UB 常量。
[^benchmark]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/benchmark.py> 固定提交中的 AIC/AIV launch 合并、慢 rank 和尾半采样口径。
