---
type: Guide
title: "CATCCOS 多 rank 通信与通算融合模式"
description: "点对点搬运、集合通信与计算融合、AllToAll、MoE Dispatch/Combine 的任务拆分、数据流和静态审查方法。"
tags: [task.design, task.implementation, topic.data_movement.communication.collective_communication, topic.implementation.synchronization, topic.mixture_of_experts]
status: stable
sources:
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/operators/implementation_patterns.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/quant_matmul_alltoall.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/fusion_ops/quant_matmul_alltoall.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/common/comm/tile/remote_copy.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/common/comm/tile/hierarchical_ready.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/common/comm/block/alltoall_swizzle.py
  role: implementation
created_at: '2026-12-17T03:10:27Z'
updated_at: '2026-12-24T07:15:18Z'
platforms: ['950']
verified:
- {by: "process:catccos-source-audit", at: '2026-12-17T03:10:27Z'}
---
# CATCCOS 多 rank 通信与通算融合模式

## 接口与概念

通信融合先决定每一段由谁生产、谁消费和谁拥有最终输出，再选择传输与同步原语。同步语义见
[多 rank 通信同步模型](../concepts/multi_rank_communication_synchronization.md)，参数约束见
[CATCCOS tla_dist 通信 API](../apis/tla_dist.md)。[^patterns]

### 点对点搬运

- 小标量使用 `p/g`，连续视图使用阻塞 `put/get`；
- 流水线和大消息使用 `put_nbi/get_nbi` 或 warp/block 协作版本；
- 阻塞返回不等价于对端可见；消费者仍需 ready；
- MTE、UDMA、RDMA 的参数、队列和单次请求限制不同，不能互换参数对象。

## 用法

### AllGather + MatMul

```text
local A_r --PUT--> symmetric A_full -> MMAD(A_full, B) -> C
```

各 rank 只持有 A 的局部行，写入对称窗口对应 rank 位置；生产者 `quiet`/barrier 后发布 ready，
计算前所有参与者确认 A 完整，任务 swizzle 与通信块映射保持一致。[^patterns]

| 变体 | 做法 | 前提或代价 |
| --- | --- | --- |
| Remote Read | 计算块直接读远端 A | 省本地汇聚；依赖直连、重复远端读和延迟 |
| RDMA Write | 各 rank 把 A 分片写到对端 | 来源一次写多次；依赖 RDMA 与一致性协议 |
| Shallow Fusion | 通信和计算分段但同调度重叠 | 结构简单、风险低，边界仍可见 |

### MatMul + ReduceScatter / AllReduce

```text
A_r * B -> partial C_r --atomic add to owner--> output slice
```

- ReduceScatter：每 rank 只拥有 `1/P` 输出；AllReduce：每 rank 拥有完整输出；
- FP32 目的地先初始化并对 contributor 可见，再用 MTE `AtomicMode.ADD` 累加；
- rank-shift swizzle 轮转目标，避免集中打同一 peer；
- 以输出 tile 为单位发布，只有全部 contributor 到达后消费者才可读；
- 原子加顺序会影响浮点尾差；确定性场景需要固定归约顺序。[^rs]

### QuantMatmul + AllToAll

每 rank 计算 `C_r = A_r @ B`，沿 N 轴切成 `P` 份；本地分片直写，其他分片经交替 TX 槽发给目标，
接收方按来源 rank 拼成 `(P×M, N/P)`。[^alltoall]

1. 布局采用 `[slot, destination_rank, row, shard_column]`；
2. 远端分片写入当前 TX 槽，AIV 按 peer 发送；
3. 槽必须等所有 AIV 读完本轮 tile、目标 peer 队列完成且 AIC 消费完，才能复用；
4. `ordered_peer` 依次选择跨组 peer、同组 peer、self；`comm_swizzle` 把输出 tile 映射到
   target peer、staging row 和目的坐标；每 peer 的 QP0 由固定 AIV 驱动；
5. 每轮最多 `128 × comm_interval` 行，尾轮允许不足；
6. RDMA 在同一有序 QP0 上先 data 后 Ready；UDMA 先 `quiet` 再 Ready；接收方等全部外部来源
   epoch 后消费。

### MoE Dispatch / FFN / Combine

```text
top-k route -> count/prefix -> Dispatch(AllToAllV)
            -> GMM1 -> activation/quant -> GMM2 -> Combine(AllToAllV)
            -> weighted Unpermute
```

- Dispatch 发布 `(expert, source_rank)` 计数，把 count 与 epoch 编入同一槽，按来源 rank 排列前缀并
  按 `max_output` 裁剪；
- metadata 保存来源 rank、token 和 top-k slot，供 Combine 回传；
- 计算按 M tile 消费，不等完整 expert；
- Combine 未 ready 时立即让出，所有 rank 写回后再全局握手；
- 裁剪槽保持零，保护区保留哨兵，Unpermute 使用 FP32 累加后只舍入一次 BF16。[^patterns]

完整单 MIX 实现见
[MegaMoE 单 MIX 通算融合算子](operator_playbooks/moe/mega_moe.md)。

## 代码模式

### 单 launch 融合清单

1. 计算和通信分别有可对比基线；
2. 中间量生产/消费、有效范围和写完成标准明确；
3. AIC/AIV 任务编号与输出 tile 映射一致；
4. 参数显式传入，不读取模块 closure/隐藏全局；
5. buffer live range 不超过 UB/L1/L0，尾块单独验证；
6. 无循环等待，所有 rank 的全局 barrier 到达次数一致；
7. 连续 launch 不受上一轮残留状态影响。

### 静态审查清单

除“存在某个 API”外，核对执行顺序与生命周期：

1. `destination_ready_before_put`：目标初始化或槽释放先于远端写入；
2. `remote_completion_before_read`：消费前有逐 `(peer, qp)` 完成证据；
3. `buffer_reuse_safe`：槽复用发生在上次消费者完成之后；
4. `rank_direction_correct`：发送目标、接收来源和语义一致；
5. `all_rank_barrier_order`：所有 rank/AIV 的集合次数和顺序一致；
6. `reuse_evidence_derived`：状态结论来自实际运行，不写常量；
7. `fulltest_evidence_complete`：结果覆盖全部 workload 配置；
8. `tail_chunk_covered`：覆盖 chunk 前后、2 倍 chunk 和对齐边界；
9. `failure_cleanup`：失败/超时路径释放窗口和设备资源。

## 优化候选轴

以下轴只作为性能实验候选，不保证收益；必须由 profile 证据选择一个可证伪轴，每次只改一个，
并用正式/冻结 workload 的完整 `run()`、配对计时和 fresh best 复测确认。无法由实测支持的
差异标为 `not measured`。

1. **减少搬运/中间量**：远端读取替代完整 AllGather、清理重复 Host padding/copy、对 self 分片直写、
   合并 Stage 间 GM 往返、关闭 debug 输出。
2. **通信调度**：remote-first peer swizzle、跨来源轮转、每 peer 独立 QP/AIV、增加可并行 peer。
3. **流水与槽位**：tile/slice 粒度、双缓冲/环形槽、RDMA data+Ready 同队列、UDMA 先 quiet 再 Ready。
4. **通算 overlap**：计算 tile 与通信任务映射一致、GMM2 滞后 wave、让未 ready 的通信任务立即
   让出 AIV、避免高优先级等待堵住释放槽位。
5. **传输选择**：同机 MTE/UDMA、跨机 RDMA；根据消息大小和拓扑选择，先把后端选择条件写为
   可判伪假设，再实测。
6. **同步开销**：M tile ready 替代整 expert ready、减少全局 barrier、只在必要范围 `quiet`、
   调整轮询退避；不得删除保持正确性必需的完成条件。
7. **存储与计算**：UB/L1/L0 容量、FP4→FP8 权重 prologue、L2 hint、SwiGLU/MX 尾块、Unpermute
   行/列路径；含 MMAD 时服从现有 GEMM 阶梯。
8. **实际 shape Tiling 与映射**：当活跃 AIC/AIV 远低于核数或波次不均时，比较更小合法
   候选 tile（如 `128×128`、`128×256`）及 swizzle/稠密映射；必须用正式/冻结 workload 的
   完整 `run()` 与 device profile 选择，不得只沿用放大骨架的 tile。
9. **Host 快速路径**：按实测组件占比优化 SHMEM 窗口生命周期、对称窗口与 DLPack/TLA 视图
   缓存、输出/scratch 分配、初始化 fill 与同步位置；缓存必须按 shape/dtype/window 正确失效，
   每轮完整写有效区并保留多轮稳定性验证。

MegaMoE 专项调度、GMM2 滞后和资源预算候选见
[MegaMoE 调度、GMM2 滞后与资源预算调优](../optimizations/megamoe_scheduling_and_resource_tuning.md)。

## UDMA ReduceScatter 专项模式

以下条目是 CATCCOS UDMA MatMul ReduceScatter 的实现候选与复验边界，不代表本卡已经在 950 上
得到定量阈值或收益。具体参数、阈值和收益必须在目标 shape、world_size、dtype、layout、
transport、QP 和包版本上配对实测并保留证据，不能直接外推为硬件禁令。

- **传输语义**：UDMA `UDMARemoteCopyParams` 只支持非原子模式；C++ 基线的原子归约必须先定位
  原子发生在哪个阶段，再映射为 UDMA 发送到独立分片加接收端本地归约，不能直接生成不支持的
  UDMA 原子写接口。参数约束见 [CATCCOS tla_dist 通信 API](../apis/tla_dist.md)。
- **分片与三级流水**：候选按每轮覆盖所有 rank 的均衡 slice，并组织 GEMM → UDMA 分片发送 →
  本地归约流水；允许不同轮次交错时，必须验证旧分片已消费完成并释放槽后才能写下一轮。Partials、
  通信和归约使用同一精度路径，不能只比较最终输出 dtype。
- **紧凑窗口与尾块**：候选按实际 `[M,N]` 计算对称窗口容量，并用 `actual_rows/actual_cols`
  裁剪动态尾块；必须同时验证容量账、有效通信字节与尾块正确性，不能把候选直接写成通用收益。
- **首源初始化与 Bias 复用**：只有在首源贡献可以覆盖初始化语义时才考虑 `zero_acc`；bias
  可按列 tile 外层复用作为减少重复加载的候选。两者都必须保留对照路径、正确性证据和配对计时。
- **QP 与视图**：单 QP/多 QP、二维视图/扁平视图不是通用越优结论；先确认消息大小、队列开销和
  布局合法性，再用配对实测决定。若某配置触发设备异常或超时，只能记录为该 H/W/SDK、Shape
  和 layout 组合的待复验失败，不能概括为“扁平化永不支持”。
- **负向结果记录**：若配对实验出现多 QP 无收益、宽行合并收益不足、UB 增大回退或 FP16/BF16
  Partial 精度失败，只能说明当时的 H/W/SDK、Shape 和 layout 条件；记录失败条件、原始瓶颈、
  前后测量与重新尝试条件，不能永久禁用该类优化。

## 约束

- 对称窗口所有 rank 同序、同 shape/dtype；普通本地 tensor 不能作为远端目标。
- 目标窗口清零、哨兵或 padding 必须先于远端写入并全局可见。
- 发送槽与接收槽分离；每个双缓冲/环形槽有独立事件或 ready。
- 集合接口不代替队列完成；ready 发布不得早于源端 `quiet`/写回。
- 环形 slot 和双 bank 必须满足“消费完再复用”；只靠增加轮询次数不能消除覆盖。
- 通信和计算重叠时，未 ready 的通信任务应让出，不得阻塞 AIC credit 或槽释放。

## 失败表现

- 目标槽已有新数据却被本地初始化覆盖：启动同步缺失；
- 第二遍结果残留上轮数据：epoch/ready 槽复用或状态分类错误；
- 计算先于数据完整开始：按来源 ready 数不足或 ready 发布早于队列完成；
- AIC/AIV 挂起：生产者/消费者互相等待，或高优先级循环占住释放路径；
- 单机 MTE 正常、跨机异常：RDMA/UDMA QP、端口、后端或消息拆分不一致。

## 验证方法

逐模式建立最小 CPU reference 和多 rank runner，覆盖 world size、同机/跨机、transport、空 rank、
尾块、裁剪、非法输入、重复 launch 和哨兵。先在单 rank 验证 Host/launch，再跑 2 rank，再覆盖
目标并行度与拓扑；单机结果不能代替跨机认证。[^patterns][^alltoall]

[^patterns]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/operators/implementation_patterns.md> 固定提交中的通信、融合、数据流、同步和分核模式。
[^rs]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py> 固定提交中的 MatMul+通信任务、swizzle、原子累加和完成协议。
[^alltoall]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/quant_matmul_alltoall.md> 固定提交中的 QuantMatmul+AllToAll 布局、槽复用、QP0 与 transport 语义。
