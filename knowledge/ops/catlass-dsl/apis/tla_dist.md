---
type: API
title: "CATCCOS tla_dist 通信 API 与 Host 契约"
description: "CATCCOS tla_dist 的调用域、远端搬运、队列完成、信号与集合同步、Host SHMEM 和编译约束。"
tags: [task.lookup, task.implementation, topic.data_movement.communication.collective_communication, topic.implementation.api_layer, topic.implementation.synchronization]
status: stable
sources:
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/api.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/rma.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/direct.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/synchronization.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/collective.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/host.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/build.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/catccos/tla_dist/__init__.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/catccos/tla_dist/params.py
  role: header
created_at: '2026-12-17T03:10:27Z'
updated_at: '2026-12-25T06:47:39Z'
platforms: ['950']
verified:
- {by: "process:catccos-source-audit", at: '2026-12-17T03:10:27Z'}
---
# CATCCOS tla_dist 通信 API 与 Host 契约

## 接口与概念

`catlass.tla` 负责计算、tensor/layout 与片内流水，`catccos.tla_dist` 负责跨 rank 通信、PE
查询、队列完成、信号和对称内存。[^api] 含 `tla_dist.*` 的 `@tla.kernel` 使用
`tla_dist.compile`，纯计算 kernel 使用 `tla.compile`。[^host]

### 调用域

| 域 | 可调用的通信接口 |
| --- | --- |
| AIV 标量区 | `tla.vector()` 内、`tla.vec.func` 外的 `tla_dist` API |
| SIMT | `tla.vec.func(mode="simt", ...)` 中的单线程、warp 或 block 协作接口 |
| AIC | 只做计算，不直接调用跨 rank API |

`IndexLike` 接受 Python `int`、整数 `Numeric` 或 MLIR 整数值；PE 和 team 句柄在设备侧按
32 位接收。可选 `loc` 只记录源位置。[^api]

### PE 与搬运参数

| API / 类型 | 用途 | 关键约束 |
| --- | --- | --- |
| `my_pe()` / `n_pes()` | WORLD rank / PE 数 | AIV 标量区或 SIMT |
| `team_my_pe(team)` / `team_n_pes(team)` | team 内 rank / PE 数 | 无效 team 返回 `-1` |
| `MTERemoteCopyParams` | MTE GM→GM、GM↔UB、SIMT 协作 | `atomic_mode`、`compact`、`ub_workspace`、`event_id` |
| `UDMARemoteCopyParams` | GM→GM 网络直连队列 | `qp_idx`、256 B `ub_workspace`、`event_id`；只支持非原子模式 |
| `RDMARemoteCopyParams` | 跨机 RDMA GM→GM | `qp_idx`、128 B `ub_workspace`、`event_id`；只支持非原子模式 |

MTE GM→GM 必须显式给 `ub_workspace` 与编译期 `event_id`（0–7），每行按 32 B 对齐；
GM↔UB 不占 workspace/事件。`compact=True` 只适用于 UB→GM PUT。SIMT 协作必须由全部参与线程
传入相同参数并全部到达调用，MTE warp 接口含 block 屏障。[^rma]

### 拓扑与传输后端组合

API 的传输参数是 `MTE`、`UDMA`、`RDMA`，没有独立的 `roce` 参数；RDMA 链路实际使用的
XSCALE 或 HNS_1825 后端由 SHMEM 在每个进程启动时选择。[^rma][^build]

| 部署/拓扑范围 | 可用 transport | 约束与完成边界 |
| --- | --- | --- |
| 单机同节点 PE | `MTE`、`UDMA` | MTE 可用于 GM→GM、GM↔UB，GM→GM 须给 `ub_workspace`/`event_id`；UDMA 只支持 GM→GM，`0 <= qp_idx < qp_num <= 56`，每次请求 2 B–256 MiB，只支持非原子模式。 |
| 跨机 PE | `RDMA` | 每台机器运行前确认 SHMEM 的 RDMA 后端（XSCALE 或 HNS_1825）可用且一致；后端不可用时显式 RDMA 在 MLIR 转换阶段失败，MTE 与直连 UDMA 仍可用。RDMA 每次提交/`quiet` 使用 128 B UB workspace，只支持非原子模式。 |
| 集合同步 `sync`/`sync_all`/`barrier` | `auto`、`mte`、`rdma` | `mte` 要求参与者可直访；`rdma` 要求 SHMEM RDMA 后端可用；`auto` 按可达性选择直连 MTE 或 MTE/RDMA 信号。`barrier("auto")` 只等直连 UDMA/RDMA 的 QP0，`barrier("rdma")` 等待 team 内全部 RDMA QP，其他活跃队列须先由提交者 `quiet`。 |

单机 MTE 或 UDMA 通过不能替代目标拓扑的跨机 RDMA 验证；实际 `backend.selected_backend`
必须与目标机器一致。[^build][^collective]

### RMA 接口

```python
tla_dist.p(dst, value, peer)
value = tla_dist.g(src, peer)
tla_dist.put(dst, src, peer)
tla_dist.get(dst, src, peer)

tla_dist.put_nbi(dst, src, peer, params)
tla_dist.get_nbi(dst, src, peer, params)
tla_dist.put_warp(...) / get_warp(...)
tla_dist.put_block(...) / get_block(...)
```

- `p/g` 操作单个对称 GM 元素；`put/get` 操作连续一维或二维视图，类型相同，支持
  f16/bf16/f32 与 8/16/32/64 位整数，最多 `UINT32_MAX` 个元素。[^direct]
- AIV 标量区的 NBI 支持 MTE（GM→GM 或 UB↔GM）、UDMA（GM→GM）和 RDMA（GM→GM）；
  SIMT 单线程省略参数时使用 MTE。[^rma]
- UDMA 单次范围为 2 B–256 MiB；RDMA 每条最多 `UINT32_MAX / sizeof(T)` 个完整元素；
  后端拆分后由提交者负责等整个队列完成。[^rma]
- 阻塞调用或 NBI 返回都不表示远端已消费；远端可见性仍需队列完成与 ready 协议。

### 队列完成、信号与集合同步

```python
tla_dist.quiet(peer, params)
tla_dist.signal_op(flag, value, tla_dist.SIGNAL_SET, peer)
seen = tla_dist.signal_wait(flag, tla_dist.CMP_GE, target)
tla_dist.sync_all(transport="auto")
tla_dist.barrier_all(transport="auto")
```

| API | 保证 | 不保证 |
| --- | --- | --- |
| `quiet` / `quiet_warp` / `quiet_block` | 提交者发往 `(peer, qp_idx)` 的队列完成 | 对端开始消费、全局会合 |
| `signal_op` / `signal_wait` | 通过对称 Int32 发布和观察值；支持 SET/ADD 与比较等待 | 自动等待数据队列；必须在 `quiet` 后发布 |
| `sync` / `sync_all` | team 或 WORLD 参与者到会合点 | 任意活跃通信队列已经完成 |
| `barrier` / `barrier_all` | 等所选后端通信完成后进行 team/WORLD 会合 | 非 QP0 队列自动排空 |

同一 team 的全部成员和每张卡参与 kernel 的全部 AIV 必须以相同顺序到达集合接口。
`barrier("auto")` 只等直连 UDMA/RDMA 的 QP0，其他 QP 由提交者先 `quiet`；
`barrier("rdma")` 等 team 内全部 RDMA QP。无效 RDMA team 返回 `-1`，不能进入成功路径。[^collective]

### 地址转换与原子累加

`tla_dist.shmem_ptr(local_symmetric_ptr, peer)` 只把本地对称 GM 指针换算为指定 PE 的地址，
不搬运数据，也不建立 ready。FP32 累加使用
`MTERemoteCopyParams(atomic_mode=tla.params.AtomicMode.ADD, compact=False)`，源/目的均为
FP32 且目的位于对称 GM；目的必须已初始化并对 contributor 可见。Int32 计数使用
`signal_op(..., SIGNAL_ADD, peer)`，链路需支持远端原子加。[^direct]

## 代码模式

### Host 对称内存

每个进程绑定一张设备，各 rank 按相同顺序分配相同 shape/dtype 的对称 tensor。`rows`/`cols`
来自算子规模，`device_id` 是当前进程绑定的设备号：

```python
import shmem
import torch

buf = shmem.aclshmem_create_tensor((rows, cols), dtype=torch.uint8, device_id=device_id)
```

普通 `torch.empty(..., device="npu")` 不是对称内存，不能作为远端 PUT/GET 目标。使用网络队列时，
所有 rank 初始化前配置相同 QP 数；UID 或 DEFAULT 模式都必须让全部 rank 使用同一初始化参数。
任务完成后按相同逆序释放窗口、检查每次 `aclshmem_finalize()` 返回码，再销毁进程组。[^host]

### 编译与启动

```python
artifact = tla_dist.compile(kernel, *samples, **compile_options)
artifact(*launch_args, block_num=aic_count)
```

样本可用 `tla.make_fake_tensor`；启动时传入绑定设备的真实 tensor，编译和启动必须在同一
CATLASS/CATCCOS/SHMEM 版本上完成。缓存键覆盖 CATLASS IR、CATCCOS pipeline 扩展与 SHMEM
bitcode；修改设备函数后重启进程，修改通信类型表后重建扩展。[^host]

## 约束

- 跨 rank 目标必须来自对称分配；远端地址转换与 ready 是两件事。
- NBI 之后固定顺序为：等待目标槽空 → 写数据 → 队列 `quiet`/写回等待 → 发布 ready →
  消费者等待 → 反向释放。
- 多来源和连续 launch 必须为来源或轮次提供独立槽、epoch 或双 bank，不能覆盖未读值。
- 同一个驱动 PE 的 SIMD 与 SIMT 组使用不同队列；每个并发请求满足后端最小 lane 要求。
- SHMEM 返回码必须逐个检查；初始化失败时逆序释放资源，禁止继续 launch。

## 失败表现

| 现象 | 首查 |
| --- | --- |
| `requires the scalar body of tla.vector()` | API 被放进 `tla.vec.func`，迁到 AIV 标量区或改用 SIMT 接口 |
| `requires a tla_dist operation` | 纯计算 kernel 误用 `tla_dist.compile`，或 IR 未生成通信操作 |
| MTE GM→GM 参数错误 | 缺 `ub_workspace`/`event_id`，或行未按 32 B 对齐 |
| `quiet` 后仍读到旧值或覆盖 | ready 早于 data 完成，或只等了部分 QP |
| 偶发死锁 | rank/AIV 调用顺序不一致、集合漏参与者、ready 非单调 |
| 单机通过、跨机失败 | QP 数、DEFAULT 端口、RDMA 后端或网卡路由不一致 |

## 验证方法

先用带通信操作的最小 `@tla.kernel` 做 `--dump-tlair` 和 compile-only，再在单 rank 验证 Host
初始化、对称分配与释放，最后用 2 rank 和目标 transport 验证真实远端搬运。跨机结论必须覆盖
目标节点和 RDMA/UDMA 路径；单机 MTE 通过不能替代跨机验证。[^host][^build]

同步语义与多 rank 模式分别见
[多 rank 通信同步模型](../concepts/multi_rank_communication_synchronization.md)和
[CATCCOS 多 rank 通信与通算融合模式](../guides/multi_rank_communication_patterns.md)。

[^api]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/api.md> 固定提交中的总览、调用域和编译入口。
[^rma]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/rma.md> 固定提交中的参数对象、队列和单次请求限制。
[^direct]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/direct.md> 固定提交中的点对点、信号、地址转换和原子操作。
[^collective]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/collective.md> 固定提交中的 sync/barrier 与后端队列边界。
[^host]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/host.md> 固定提交中的 Host SHMEM、编译、缓存和资源生命周期。
[^build]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/build.md> 固定提交中的平台、依赖、构建和运行条件。
