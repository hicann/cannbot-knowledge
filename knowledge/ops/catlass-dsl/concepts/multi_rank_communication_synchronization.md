---
type: Concept
title: "多 rank 通信同步模型与跨 launch 状态"
description: "区分队列完成、远端 ready、全局会合与后端 barrier，并定义 epoch、双 bank 和跨轮保留状态。"
tags: [task.design, task.implementation, topic.data_movement.communication.collective_communication, topic.implementation.synchronization, topic.implementation.resource_lifecycle]
status: stable
sources:
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/synchronization.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/direct.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/collective.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/host.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/protocol.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/workspace.py
  role: implementation
created_at: '2026-12-17T03:10:27Z'
updated_at: '2026-12-25T06:47:39Z'
platforms: ['950']
verified:
- {by: "process:catccos-source-audit", at: '2026-12-17T03:10:27Z'}
---
# 多 rank 通信同步模型与跨 launch 状态

## 接口与概念

跨 rank 通信不能用一个 `barrier` 表达全部依赖。每一层需要单独定义生产者、消费者、完成条件和
释放条件：[^sync][^direct]

| 语义 | 典型原语 | 证明什么 | 不证明什么 |
| --- | --- | --- | --- |
| 本地队列完成 | `quiet`、`quiet_warp/block` | 提交者发往指定 `(peer, qp_idx)` 的已提交请求完成 | 对端已读取，或所有 rank 已到达 |
| 对端数据 ready | `signal_op` + `signal_wait` | 指定槽或 epoch 的数据已发布，可被消费者观察 | 其他来源或后续槽已完成 |
| 全局会合 | `sync`、`sync_all` | 参与者已到达同一点 | 非默认队列已经排空 |
| 后端完成加会合 | `barrier`、`barrier_all` | 所选后端队列完成且参与者会合 | 未覆盖的 QP 或任意非团队队列完成 |

一次远端传输的顺序应为：

```text
目标槽可复用 → 写数据 → quiet/写回屏障 → 发布 ready/epoch
             → 消费方等待 ready → 消费完成 → 反向释放槽
```

无状态算子也要区分“调用返回”和“远处可见”；有状态算子还必须规定连续 launch 的初始化与推进。

## 用法

### 先固定语义与所有权

设计前写出四段：

1. **local compute**：每个 rank 本地算哪些元素；
2. **communication**：哪些元素跨 rank，发送方、接收方、顺序和变长语义；
3. **finalize**：接收后是否归约、量化、激活、拼接或反排列；
4. **result**：最终所有权、是否允许重复写、原子加和裁剪。

同时登记 world size、节点拓扑、team/peer 映射、transport/QP、消息范围、对称窗口和精度路径。

### 跨 launch 状态分类

| 状态类型 | 处理 | 必须验证 |
| --- | --- | --- |
| 无持久状态 | 不保留 ready/epoch；每轮输入与哨兵独立 | 输入变化、旧值残留、slot 复用 |
| 每轮重置或单调更新 | 初始化 epoch/counter，或用 wrap 规则隔离旧信号 | epoch 不匹配槽被忽略、回绕后不重复 |
| 指定窗口跨轮保留 | 保留并推进指定窗口，其他槽清零/写哨兵 | 状态确实保留、值按协议推进 |
| 双 bank 状态 | 计数奇偶选择 bank，避免覆盖对端未读槽 | 相邻轮次和高频复用时不被覆盖 |
| layout 变化 | 重建对称窗口、layout 和初值 | 旧状态不泄漏到新 layout |

将状态抽象为 `stateless`、`epoch`、`counter` 或 `preserved`。最后一个表示指定窗口跨轮保留并
推进，不能用“每轮清零”冒充验证。正确性验证与性能采集应使用同一协议和状态键集合，避免实验
时把一个有状态实现误当作无状态实现。

### MegaMoE 双 bank 握手

CATCCOS MegaMoE 的 `rank_sync` 是固定源码可验证的双 bank 实例：[^protocol][^workspace]

```python
initial_count = ((initial_epoch & 127) - 1) & 127
current_epoch = ((count + 1) & 127) | 128
count += 1
bank = (count & 1) * world
```

- `initial_epoch` 范围是 `0x80..0xFF`；
- 本地持久计数每轮加一，奇偶选择两个 bank，逐 peer 写对端槽并等对端写本 rank 的槽；
- 全部 peer 返回同一个 count 后才写回本地持久计数并本卡 AIV 同步；
- 不能用简化的 `initial_epoch - 1` 代替位运算；
- `route_counts` 使用高 8 位 epoch、低 24 位计数，route 数据先 PUT/quiet，再发布 count。

MegaMoE 每次 launch 执行两次跨 rank 握手。以 `i` 从 1 起计数，第 i 次同布局 launch 首个
握手的 epoch 为 `128 | ((initial_epoch - 128 + 2 * (i - 1)) & 127)`，同一布局每 64 次
launch 就会重复一次：以 `0x81` 为例，launch 1/63/64/65/129 的首个握手 epoch 分别为
`0x81/0xFD/0xFF/0x81/0x81`；完整握手计数继续递增，第二次握手在此基础上继续推进，双 bank
按握手次数交替。必须用 129 次同布局连续 launch 覆盖两次周期重复，并保留每条
`launch/epoch/handshake count/bank` 记录；同时覆盖初始 `0x80/0x81/0xFF`、回绕时慢 rank、
空专家、layout 切换后重新初始化。每条记录还必须保留
`observed/expected_persistent_count`、逐次握手 `persistent_count/epoch`、`route_counts_epoch_ok`、
`meta_ok` 与逐 rank 观察；只写“代码里有双 bank”或只记录 100 次通用 stress 的 `wrap=true`
不能证明 epoch 回绕正确。[^protocol]

Host 侧还要保证**控制流 rank 对称**：不能用本地 `windows_ready`、编译缓存或 `artifact`
命中决定是否执行 `all_gather_object`/`broadcast`/`barrier`。单 rank 修改配置/epoch、出现
重复或非法 ID、丢失编译缓存时，所有 rank 必须经过同一个状态/错误交换，然后一致 launch 或
一致错误退出。验证应包含单 rank 故障矩阵（config/epoch/duplicate-id/invalid-id/compile-cache-
miss），逐 rank 记录 decision、集合调用数、launch 数并确认无挂死；只测两个 rank 同时失败
无法发现单侧漂移。

## 代码模式

### 生产者/消费者记录

每个资源至少记录以下一行：

| 资源 | 生产者 | 消费者 | 就绪条件 | 释放条件 | 防死锁措施 |
| --- | --- | --- | --- | --- | --- |
| ready 计数 | 搬运/活跃阶段 | 计算或 Combine | 数据写回后按 tile 累加 | 消费完成 | 未 ready 主动让出 |
| L1/L0 槽 | 权重/数据生产者 | 计算侧 | 独立 ready 事件 | 消费后 free 事件 | 每槽独立事件，不共享循环依赖 |
| 跨 rank 槽 | 发送方 | 接收方 | full `quiet` + epoch | 反向释放或双 bank | 切 bank 时不覆盖未读槽 |

### 初始化必须先于远端写入

- Host 对对称目标清零、填哨兵或 padding 后，先完成本地设备同步，再由全 rank barrier 隔离，
  才能 launch 远端写入；
- kernel 内初始化必须在首笔 peer PUT 前完成，并经过全 rank 初始会合；
- 尾部 `sync_all` 只约束退出，不能修复“对端已写、本卡随后清零/覆盖”的启动竞态。[^host]

## 约束

- `sync` 不等待任意通信队列；需要远端数据可见时必须先 `quiet` 或使用覆盖该队列的 `barrier`。
- ready 发布必须晚于数据完成；消费者不能只凭 epoch 相同推断数据完整。
- 所有 rank/AIV 的集合调用次数与顺序必须一致；每张卡的 AIV 也属于参与者。
- 跨 rank 写入后若本地可能命中旧 cache，使用固定样例支持的 bypass/invalidate 顺序。
- 循环等待不能靠无限轮询解决：AIC/AIV 两侧需要独立资源槽或非阻塞让出；高优先级等待不得堵住
  释放槽位的角色。

## 跨 launch 安全与缓冲区生命周期（必须证明）

单次 launch 内正确不等于连续调用正确。通信缓冲区至少要区分 `Free → Writing → Ready →
Reading → Consumed → Reusable/Released`，并逐项回答：所有者、写者、读者、就绪条件、消费完成、
可复用条件、释放条件和异常回收。只写“双缓冲/有 barrier”不能证明跨轮安全。

跨 launch 安全证明至少包含：

1. **远端消费者完成条件**：发送方在覆盖某个槽前，必须拿到所有远端消费者的完成信号或反向
   free；`quiet` 只证明本地队列提交完成，不证明对端已读完。
2. **快慢 rank 时序**：构造快 rank 提前结束、慢 rank 仍在消费第一轮数据、快 rank 发起第二轮
   PUT 的交错。若第二轮覆盖仍被读取的槽，会出现“第一轮计算读到第二轮数据”。
3. **槽位级 Ready/Free**：多阶段循环窗口需要分片级 ready/free（或双 bank 回绕），不能只用
   整轮全局 barrier 代替；消费完成确认必须能反压生产者。
4. **回绕与复用**：证明每个槽都被实际命中、相邻轮次不会覆盖未读信号，并覆盖
   `W×S-1 / W×S / W×S+1` 边界。
5. **异常回收**：写入失败、消费失败、进程组关闭或单 rank 提前退出时，必须按逆序释放/回滚，
   并让所有 rank 统一感知失败；不能留下悬空 ready 或半初始化窗口。

回归与门禁证据：DESIGN 必须给出“跨 Launch 通信安全”和“缓冲区生命周期”表；结果必须保留
100 次无额外轮间 barrier 的逐次 `shape/window/path/delay_rank/second_slot/wrap/...` 记录、
`verification.rank_consistency`（全 rank 集合/barrier 次数、block 数与缓存代次一致）和
`failure_propagation` 场景。删掉逐次记录、只写布尔标志或只验证 rank 0 都不能算证据。

## 失败表现

- **偶发 hang**：参与者顺序不一致、集合遗漏 AIV、ready 非单调，或生产者等消费者释放、
  消费者又等生产者 ready。
- **偶发旧值/数据错**：ready 早于队列完成、只等了部分 QP、epoch 覆盖未读槽，或远端写后未处理
  cache。
- **第一轮正确、第二轮错**：遗漏持久状态初始化或错误地把跨轮状态每轮清零。
- **单机通过、跨机失败**：QP 数、初始化地址、RDMA 后端和网卡路径不一致。

**典型失效机制**：

- 若快 rank 在慢 rank 仍消费第一轮时发起第二轮 PUT 并复用同一槽，消费者可能读到第二轮覆盖值；
  “本地 quiet + 第一轮结束”没有证明远端消费者完成。应通过延迟单 rank 消费、保留 slot/epoch
  记录并在目标设备上验证，不能用本地时序推断远端完成。
- 若各 rank 仅按本地状态更新 Block 配置、shape 或缓存键，可能选择不同的集合调用数和屏障次数，
  导致集合通信错位。必须逐 rank 核对控制流、集合调用数、barrier 次数和缓存代次。
- 若快速启动缓存指向已释放 workspace、输出在 `detach()` 后仍被复用，或快速路径直接使用非连续
  Tensor 的原始地址，接口返回成功也不能证明结果正确；这些场景都必须进入正确性回归。

诊断步骤见
[多 rank 通信卡死与残留诊断](../runbooks/runtime/multi_rank_communication_hang_and_residue.md)，
接口签名、参数与 Host/编译入口见 [CATCCOS tla_dist 通信 API](../apis/tla_dist.md)；本卡只定义
同步时序、完成语义与跨 launch 状态，不重复 API 参数表。

## 验证方法

至少覆盖：无状态/复用两类 launch、输入变化、空任务、尾块、双 bank 回绕、layout 变化、哨兵和
目标拓扑。每个 rank 独立与 reference 比较，并保留每轮最慢 rank；重复 launch 必须证明状态按
预期变化，而不是只看到前后数值不同。

[^sync]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/synchronization.md> 固定提交中的同步原语和完成语义。
[^direct]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/direct.md> 固定提交中的 signal、wait、地址转换与 peer 通信约束。
[^protocol]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/protocol.py> 固定提交中的双 bank 握手、轮询退避和跨核事件。
[^workspace]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/workspace.py> 固定提交中的对称窗口、初始 epoch、保留窗口和哨兵。
[^host]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/host.md> 固定提交中的 Host SHMEM 初始化与资源生命周期。
