---
type: Runbook
title: "多 rank 通信卡死、残留与跨机异常定位"
description: "按调用顺序、完成语义、资源生命周期、状态复用和网络后端定位多 rank 通信挂起与数据残留。"
tags: [task.debugging, topic.implementation.synchronization, topic.data_movement.communication.collective_communication, topic.implementation.resource_lifecycle]
status: stable
sources:
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/synchronization.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/protocol.py
  role: evidence
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/workspace.py
  role: evidence
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/checks.py
  role: evidence
created_at: '2026-12-17T03:10:27Z'
updated_at: '2026-12-17T03:10:27Z'
platforms: ['950']
verified:
- {by: "process:catccos-source-audit", at: '2026-12-17T03:10:27Z'}
---
# 多 rank 通信卡死、残留与跨机异常定位

## 触发条件

- 进程或 kernel 超时，部分 rank 正常、部分 rank 卡住；
- 输入变化后仍读到上一轮数据，或结果随重复运行偶发变化；
- 单机 MTE 通过，同机 UDMA 或跨机 RDMA 失败；
- barrier 能返回，但消费者读到的数据不完整。

## 分诊步骤

### 1. 固定规模与顺序

1. 确认所有 rank 的 world size、device 映射、layout、worker 数、SHMEM 堆、初始 epoch 和启动顺序
   一致；
2. 确认所有 rank/AIV 进入每个集合接口的次数、顺序和 participant 完全一致；
3. 若规模变化后失败，先缩到 2 rank 和最小 shape 复现，再增加节点或 transport。[^sync]

### 2. 审计完成语义

逐条核对生产者顺序：

```text
目标槽空 → 写数据 → quiet/写回屏障 → 发布 ready/epoch
        → 消费者等待 → 消费完成 → 反向释放
```

- `put_nbi/get_nbi` 返回后是否先等对应 `(peer, qp_idx)` 的 `quiet`；
- RDMA/UDMA 是否等整个队列，不只等最后一条请求；
- ready 是否在所有 contributor 完成且 GM 写回后才发布；
- `sync` 是否被误当作队列完成；需要后端完成时是否使用覆盖该队列的 `barrier`；
- 远端写后读取是否遵守 bypass/invalidate 顺序。

### 3. 审计循环等待与调度优先级

- 画 resource producer→consumer→owner 表，检查是否存在“A 等 B 释放、B 又等 A ready”的闭环；
- AIC 的 FIX credit 是否被 AIV1 未及时消费；
- Combine 未 ready 时 AIV1 是否立即让出，还是进入高优先级等待；
- 有上限的 `poll_backoff` 是否堵塞应释放槽位或推进下一阶段的角色；
- 跨 rank 握手是否使用紧轮询，且每个 job 只承担其 peer 子集。[^protocol]

### 4. 审计初始化和跨轮状态

- Host 清零/哨兵后是否先本地同步，再由全 rank barrier 隔离远端写入；
- kernel 初始化是否在首笔 PUT 前完成并全局可见；
- `route_counts/rank_sync` 等保留窗口是否跨轮保留，其他 ready/输出槽是否重置或写哨兵；
- 初始 epoch 是否在 `0x80..0xFF` 并使用
  `((epoch & 127) - 1) & 127`，回读是否使用
  `((count + 1) & 127) | 128`；[^workspace]
- 双 bank 是否由计数奇偶选择，复用前双方是否已结束上一轮；
- layout 切换是否重建 workspace 和 layout，而不是沿用旧窗口；
- 失败的 launch 是否逆序释放窗口、finalize，并避免下一轮残留。

### 5. 区分数据问题与同步问题

按阶段检查首个错误：

1. 输入复制和 `topk_ids` 校验是否执行；
2. Dispatch 的 data/scale/metadata 是否与来源 rank、token、slot 对应；
3. Count ready 是否预期数量到达，是否错误地等待整个 expert；
4. GMM FIX 写回是否完成，激活量化是否在写回后发布 ready；
5. Combine 预期生产者计数是否正确，回传目标是否按 metadata；
6. Unpermute 是否使用设备实际 `expanded` 和独立参考重算。[^checks]

### 6. 跨机故障

仅在单机通过后检查：

- 各 rank 的 QP 数和初始化地址/UID 是否一致；
- DEFAULT 端口是否与 `MASTER_PORT` 或固定服务冲突；
- RDMA/UDMA 后端选择、网卡路由和 native library 是否正常；
- 消息是否超过单次限制并按完整队列 `quiet`；
- cross-rank handshake 的 peer 遍历是否覆盖所有外部 rank。

## 判定与停止条件

- 用同卡运行官方或最小通信样例：探针通过优先判本算子同步问题；探针失败则设备/环境问题，
  换卡只重试一次。
- 修复后先跑最小重复 launch，再跑完整多 rank matrix；只有全部 rank、transport 和拓扑通过
  才关闭问题。
- 不得靠增大 timeout 掩盖死锁；超时是定位信号。
- 偶发问题若未复现，保留完整日志和复现条件并标记未确认，不写成已修复。

[^sync]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/synchronization.md> 固定提交中的同步、完成和集合语义。
[^protocol]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/protocol.py> 固定提交中的双 bank 握手、跨核事件和轮询退避。
[^workspace]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/workspace.py> 固定提交中的初始 epoch、保留状态、哨兵和对称窗口。
[^checks]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/checks.py> 固定提交中的逐阶段首错检查与精确比较。
