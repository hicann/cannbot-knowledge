---
type: Guide
title: "MegaMoE 单 MIX 通算融合算子"
description: "CATCCOS MegaMoE 的完整数据流、AIC/AIV 分工、通信握手、资源规划、量化和验证约束。"
tags: [task.design, task.implementation, topic.mixture_of_experts, topic.data_movement.communication.collective_communication, topic.tiling, topic.implementation.synchronization]
status: stable
sources:
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/README.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/mega_moe.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/prepare.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/dispatch.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/communication.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/protocol.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/policy.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/layouts.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/checks.py
  role: evidence
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/reference.py
  role: evidence
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/schedule.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/compute.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/gmm.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/weight_prologue.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/activation.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/combine.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/unpermute.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/shared_experts.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/constants.py
  role: implementation
created_at: '2026-12-17T03:10:27Z'
updated_at: '2026-12-24T07:15:18Z'
platforms: ['950']
verified:
- {by: "process:catccos-source-audit", at: '2026-12-17T03:10:27Z'}
---
# MegaMoE 单 MIX 通算融合算子

## 接口与概念

CATCCOS MegaMoE 在一个 MIX kernel launch 内完成 Pack、Route、Count/Prefix、Dispatch、
GMM1、SwiGLU/MX 量化、GMM2、Combine 和 Unpermute；可选每卡 0–8 个本地 A8W8 共享专家。
路由专家为 A8W4，输入为预量化 FP8 E4M3 字节与每 32 元素的 E8M0 scale，Combine 直接回传
BF16。[^readme][^entry]

| 维度 | 范围或模式 |
| --- | --- |
| rank | `1..8` |
| 每卡 token `B` | `1 <= B <= capacity < 2^24` |
| 模型维度 | `H % 64 == 0` 且 `H <= 8192`；`I % 128 == 0` |
| 路由 | `E >= 1`，`1 <= K <= W×E`，每 token 的 K 个专家 ID 互异且在范围内 |
| 共享专家 | `S` 为 `0..8` |
| 调度 | `B<=256` Decode；`B>256` Prefill；`B>=512` 时 GMM2 滞后一个 wave |

入口为 `mega_moe(*routed, rank, _layout, shared_tensors)`；`routed` 按 `TENSOR_NAMES`
固定传 30 个 tensor，`shared_tensors` 没有默认值，禁用共享专家时也必须显式传 `None`。
Host 侧使用 `mega_moe_layout`、`pack_weights`、`MegaMoELauncher`。[^readme]

### 模块职责

| 模块 | 责任 |
| --- | --- |
| `prepare.py` | Pack、Route、Count/Prefix、计数重置 |
| `dispatch.py` | 按来源 rank 搬运 data/scale/metadata，发布 `dispatch_ready` |
| `compute.py` / `gmm.py` | GMM1/GMM2、L1/L0 流水和 FIX |
| `weight_prologue.py` | AIV0 将 FP4 权重展开为 FP8 并写入 L1 B 槽 |
| `activation.py` | SwiGLU、MXFP8/E8M0 量化 |
| `communication.py` | AIV1 优先级调度 Dispatch、激活量化、GMM2 通知和 Combine |
| `combine.py` / `unpermute.py` | 跨 rank 回传和 FP32 加权归并 |
| `shared_experts.py` | 本地共享专家投影、激活、量化和完成计数 |
| `schedule.py` / `protocol.py` / `events.py` | task/wave 游标、跨 rank 握手和跨核事件 |
| `layouts.py` / `policy.py` | Host/kernel 共用 layout、资源规划和槽数选择 |
| `host/` / `validation/` | 权重与工作区、启动、benchmark、CPU reference 和阶段校验 |

## 用法

### 数据与对称窗口

输入 `data_bytes` 为 `(B,H)` uint8，`scale_bytes` 为 `(B,H/32)` uint8；`topk_ids` 按 token、slot
展平，`topk_weights` 是归一化 FP32 `(B,K)`。Pack 记录大小为
`record_bytes = align_up(H,256) + align_up(ceil(H/32),32)`。[^readme]

五个必须以相同 shape/dtype 分配的对称窗口按 `workspace_specs` 顺序为：

```text
rank_sync, packed, route_counts, routes, expanded
```

同 layout 连续 launch 时保留 `route_counts` 与 `rank_sync`；`packed`、`routes`、`expanded` 和
阶段 ready 计数按准备流程重置或写哨兵。切换 layout、worker 数或工作区形状时必须重新初始化。
[^workspace]

### 准备、路由与跨 rank 握手

每个 AIV 以 `job = block×2 + sub_block` 划分专家：

1. 初始化 UB 输入 scratch 并 Pack 数据和 scale；
2. 重置 Combine 接收区；
3. 压缩匹配 route ID，MTE PUT 到目标 rank `routes`，排空 PUT 后写
   `(epoch << 24) | count` 到 `route_counts`；
4. 重置阶段 ready/issued 计数；
5. 本卡 AIV 同步后进行第一次全 rank 握手；
6. AIV1 等待所有 count epoch 匹配，计算前缀和并按 `max_output` 裁剪，再发布 `count_ready`。[^prepare]

跨 rank 握手直接操作 `rank_sync`，不使用 SHMEM collective：[^protocol]

```python
initial_count = ((initial_epoch & 127) - 1) & 127
current_epoch = ((count + 1) & 127) | 128
count += 1
bank = (count & 1) * world
```

- `initial_epoch` 必须在 `0x80..0xFF`；
- `bank` 在两组信号槽间交替，避免相邻轮次覆盖对端未读值；
- 每个 job 分摊 peer：写远端 `(bank+rank)`，紧轮询本地 `(bank+peer)` 直到等于同一 count；
- 全部 peer 完成后写回本地持久计数并 `sync_aiv`；输入准备后和 Combine 后各执行一次；
- bypass dcache 轮询不插退避；局部轮询可插 `poll_backoff`（200 system cycles）。

`route_counts` 的高 8 位为 epoch、低 24 位为计数；不匹配 epoch 的槽必须忽略。route PUT 必须
排空后才能发布 count。[^prepare]

### Count、前缀和与裁剪

- Decode 一次重读整张 count，SIMD 校验 epoch 并按 `(expert,rank)` 重排；
- Prefill 先批量检查，失配时逐槽 bypass 轮询；
- 前缀和按 64 lane、6 级 scan 加跨块 carry；
- 每专家有效行数为
  `min(prefix_end,max_output) - min(prefix_previous_end,max_output)`；
- 超出 `max_output` 的行被裁剪，Combine 槽保持零。[^prepare]

### Dispatch：Decode 与 Prefill

| 场景 | 策略 |
| --- | --- |
| `B<=256` | 从前缀和二分定位 owned range 首个 `(source_rank,offset)`，按来源 rank 顺序搬运；`get_nbi` 到 UB 乒乓槽后写 data/scale/metadata |
| `B>256` | 根据每来源计数选择 `minimum×W` 快速路径或完整轮数/额外 PE 二分切点；`dispatch_pe` 生成目的顺序；设置 `ranks_per_node` 时先换节点再节点内换卡 |

- metadata 固定写 `(source_rank, source_token, topk_slot)`；
- 写完全部 token/scale/metadata 后先 `data_sync_barrier(GM)`，再原子增加 `dispatch_ready`；
- 消费者按 M256 tile 等 ready，不等整个 expert。[^dispatch]

### Wave、任务映射与调度

令 `A=workers`、`I` 为中间维、`H` 为 hidden、`E` 为每卡路由专家数、`S` 为共享专家数，[^policy]

```text
T = ceil_div(2A, ceil_div(2I, 256))

Decode:
  S == 0 or B < A -> 2T
  其他             -> max(2T, min(E, 2A))

Prefill:
  max(T, ceil_div(A, ceil_div(H, 256)))
```

显式 `m_groups_per_wave` 可覆盖预算。预算过小会频繁在 GMM1/GMM2 间切换；过大增加激活驻留和
首包延迟。slice 内行按 `owned_rows(worker,workers,wave,global_start,rows)` 轮转；空切片仍推进
游标，AIC/AIV0/AIV1 使用一致游标。N 向 mapping 使用蛇形 block swizzle。[^schedule]

### AIC/AIV 分工与计算

- AIC：GMM1/GMM2 MMAD、FIX、共享 GMM1/GMM2；
- AIV0：FP4 权重展开、L1 B 槽投递、共享权重槽释放；
- AIV1：Dispatch、SwiGLU/MX、GMM2 通知、Combine、共享激活；
- 每 block 为 1 AIC + 2 AIV，`aiv_jobs == 2×workers`。[^compute]

#### FP4→FP8 权重 prologue

AIV0 按 N128 panel 将 FP4 E2M1 装到 UB，以原值 `1/64` 展开 FP8 E4M3，按 K32 优先 NZ 交错；
两个 UB 输出槽各 64 KiB，每次最多投递 64 KiB 到 4 个 L1 B 槽。AIC 计算后的
`quant_scale=64.0` 补回倍率。[^weight]

L1 恰好占满 512 KiB：

| 区域 | 槽数与单槽 | 地址范围 | 小计 |
| --- | --- | --- | --- |
| L1 A data | `3×64 KiB` | `0..192 KiB` | 192 KiB |
| L1 B data | `4×64 KiB` | `192..448 KiB` | 256 KiB |
| L1 scale A | `2×16 KiB` | `448..480 KiB` | 32 KiB |
| L1 scale B | `2×16 KiB` | `480..512 KiB` | 32 KiB |

L0A/L0B 物理容量各 64 KiB；固定源码各分配 2×32 KiB 双缓冲
（`L0_STAGE_BYTES=32 KiB`），L0C 为 `256×256` FP32。[^constants]

#### GMM tile 与共享专家

- GMM1 同时形成 gate/up 两个 N128 半块，共 N256；
- `M<=128` 使用 K512/N128/L0K256 并重用 A；否则 K256/N256/L0K128；
- 路由 scale 按 N256/K64 打包；共享 scale 为平面 FP8；
- 共享 GMM1/GMM2 的 N tile 在 Decode 为 192/224，在 Prefill 为 256，尾块按剩余列；
- GMM1 FIX 后通知 AIV1，激活量化完成后发布 `quant_ready`；
- GMM2 FIX 后 AIC 通知 AIV1，完成计数满足后 Combine 消费 slice。[^gmm]

共享专家只处理本地 token；其路由 ID、top-k 和 `max_output` 不参与裁剪。共享输出进入 Unpermute
时权重为 1，并按专家顺序加入 FP32 累加器。[^shared]

### SwiGLU 与 MXFP8

- GMM1 gate/up BF16 加载后提升 FP32；
- `gate=min(gate,L)`，`up=clamp(up,-L,L)`，默认 `L=FLT_MAX`；
- `silu(gate)×up` 在 FP32 计算后 BF16 RINT；
- 每 32 个 BF16 元素取共享 E8M0：按最大指数求倒数、缩放后舍入 E4M3FN；
- scale 紧凑写 GM，奇数 scale 后补零；
- `debug_intermediates=True` 才写 BF16 activation 和更新 `activation_ready`；
- GM 写回完成后才能发布 `quant_ready`。[^activation]

### AIV1 优先级循环与 Combine/Unpermute

AIV1 同时推进：GMM2 完成通知、GMM1 激活量化、可选共享激活、Combine、Dispatch。[^communication]

- 先消费 GMM2 FIX 通知，避免堵住 AIC FIX credit；
- 需要 GMM1 激活时优先于后续 GMM2；
- Combine 未 ready 时立即让出，不阻塞 Scalar；
- Combine/Dispatch 间保持交替，避免饥饿；无进展才使用有上限退避。

Combine 使用两个 UB 行槽把 `gmm2_output` 发到原 rank 的
`expanded[token×K + topk_slot]`；预期 GMM2 生产者数为
`min(workers, ceil_div(rows,256)×gmm2.tiles_per_m)`。全部 AIV 回传完成后执行第二次全 rank
握手；裁剪槽保持零，`expanded` 尾 3 行保持哨兵。[^combine]

Unpermute 每 AIV 处理连续 token 范围；`H%128==0` 且 full/tail 的非空计划都能得到至少 128 列块
时使用列融合，否则回退行路径。路由输出 BF16→FP32 后乘 FP32 权重，共享输出转 FP32 后权重 1；
全部累加后只做一次 BF16 饱和 RINT。[^unpermute]

## 代码模式

### 动态资源预算

`policy.py` 将形状、token、专家和 tile 变化映射为容量账。改动任何维度或 dtype 后必须重算，
不能复制旧槽数。[^policy]

关键入口：`estimate_ready_flag_elements`、`plan_input_config`、`plan_input_layout`、
`plan_unpermute_rows_layout`、`plan_unpermute_cols_layout` 和 `_unpermute_ub_partition`。

```text
waves = ceil_div(max_output, 256)
ready_elements = local_experts * (3 * waves * 16 + 16 * workers) + 16 * workers

reset = min(ceil_div(ready_elements, jobs), 2048)
input_bytes = align_up(hidden,128) * 2
accumulator = align_up(ceil_div(total_experts,jobs) * 4, 32)
fixed = align_up(reset,8)*4 + 2048 + 2*record_bytes + 2*input_bytes + accumulator
```

Route 阶段对每个 AIV 的 `total=capacity×topk`：

```text
items = min(align_up(total,256), 12288)
batches = ceil_div(total,items)
matched = ceil_div(items + topk - 1, topk)
slot_bytes = align_up(matched * 4, 32)
ring_bytes = slot_bytes

buffers = min(max(0, ub_bytes - fixed - 2*items*4) // ring_bytes, 6)
if batches * owned_experts > 0:
    buffers = min(buffers, batches * owned_experts)
buffers = max(2, buffers)
```

必须保留固定源码 `ceil_div(n + topk - 1, topk)` 的边界，不能化简成 `ceil_div(n, topk)`：
`topk=6,n=12288` 时，源码得到 `matched=2049`、`slot_bytes=8224`，不是 8192；六槽相差 192 B。
若 `items<total`，源码还会按剩余 UB 和环形索引位数重新扩大 `items`，最终必须满足
`layout.scratch_bytes <= ub_bytes`。[^policy]

Unpermute 的公共分区先取 `base_tokens=floor(8192/topk)`，再按 `slot_bytes` 划分 2–6 组输入空间、
结果和 FP32 累加器；行路径 `slot_bytes=align_up(H*2,32)+align_up(H*4,32)`，列路径每个 128 列
tile 占 `2*(topk+shared)*128*2` 字节。full/tail 各规划后取最大 scratch，容量不足必须报错或
缩小 tile。[^policy]

### 同步与资源生命周期

| 资源/缓冲 | 生产者 | 消费者 | 就绪条件 | 释放条件 | 防死锁 |
| --- | --- | --- | --- | --- | --- |
| `routes` + `route_counts` | Route AIV | Count/Prefix | route PUT 排空后发布带 epoch count | Count 完成 | epoch 不匹配即忽略 |
| Dispatch data/scales + `dispatch_ready` | Dispatch AIV | GMM1 | GM 写回后按 M tile 累加 | 消费该 tile | 按 tile 等待 |
| GMM1 `gate_up` + FIX 通知 | AIC Fix | AIV1 | FIX 完成并发 cross-core flag | 激活读完 | 优先消费 FIX |
| quant data/scale + `quant_ready` | AIV1 | GMM2 AIC | 写回后发布 slice ready | 消费完 slice | ready 不早于写回 |
| `gmm2_output` + `gmm2_ready` | AIC GMM2 Fix | Combine | 生产者数达到要求 | 发送/队列完成 | 未 ready 让出 |
| `expanded` | Combine AIV | Unpermute | 第二次全 rank 握手 | 归并完成 | 禁提前读，保留哨兵 |
| L1 B 槽 | AIV0 prologue | AIC MMAD | `l1b_ready[slot]` | 消费后 `l1b_free[slot]` | 每槽独立事件 |
| 共享完成计数 | 共享计算角色 | Unpermute | 本地 token/层计数满足 | 最终归并 | 不与路由 ready 混用 |
| `rank_sync` 双 bank | 各 AIV/rank | 对端与下一阶段 | 增加 count 并写 peer | 全 peer 返回 | 奇偶 bank 隔离 |

## 约束

- 所有 rank 使用相同 layout、AIC group 数、SHMEM 堆大小、初始 epoch 和启动顺序；
  `layout.aiv_jobs == 2×workers`。
- 相邻 launch 保留 `route_counts/rank_sync`；layout 变化必须重建。`max_output`、`capacity`、
  元素总量和权重字节必须满足 `2^31` 与 24 位计数约束。
- `topk_ids` 类型、shape、范围与每 token 去重必须在每次复制前校验；权重更新和输入更新不能
  互相替代。
- `debug_intermediates` 改变布局，只用于功能回归；生产 benchmark 必须关闭。
- 性能路径不得依赖整 expert ready 或无限 `poll_backoff`；跨 rank 握手不使用退避。
- 用固定源码中的 `ceil_div` 边界核对资源，任何“数学化简”都必须与真实实现对照。
- Host 快速启动缓存必须绑定 device/rank/world_size/进程组代次/workspace 代次/kernel/runtime/
  ABI；close、换窗失败、分配失败和进程组失效后全部失效。输出 Tensor 默认独立 Storage，
  不能依赖引用计数；`detach` / `detach+slice` 不得覆盖历史结果。ABI 要校验字段级布局，
  不能只校验 payload 总长度；SHMEM 创建后 TLA 包装失败必须逆序回收。
- 非连续输入、切片、转置、Storage Offset、Padding 和不同 LD 必须分别验证标准路径与快速
  路径；快速路径不得绕过 `contiguous()` 后继续使用原始地址。动态 Shape 边界按真实 tile/
  chunk/block/槽位数推导 `N-1/N/N+1`；多卡容量必须覆盖目标 world size 的 SHMEM、窗口、
  workspace 与输入/输出显存。
- 集合调用次数、barrier 次数、block 数和缓存代次必须在所有 rank 一致；单 rank 编译、分配、
  输入或启动失败必须通知其他 rank 并统一退出，不能让其他 rank 等 barrier。不能用本地
  `windows_ready`/cache/`artifact` 命中决定是否执行集合调用；必须覆盖单 rank config/epoch、
  duplicate-id、invalid-id、compile-cache-miss 故障矩阵，逐 rank 记录 decision/集合调用/launch
  并确认无挂死。
- 量化阶段独立验收：量化/编码用独立 Golden；HiFloat8/FP8/FP4/MX data 与 scale 跨卡传输
  逐字节一致；Index/Count/Prefix 整数精确；GEMM 累加按数值合同。已完成码字传输 0 误码。
- 结果必须保留 `evidence_binding`、`verification` 与 100 次无额外轮间 barrier 的逐次记录；
  复用旧结果、缺压力明细、只写布尔标志或只验证 rank 0 不得记为通过。
- `@tla.kernel` 入口必须实际调用全部必需阶段；只定义 `stage_*` 函数而 kernel 返回常量不算构建
  了 MegaMoE。run/launcher 必须到达 kernel，可达调用图必须包含 `tla_dist` 通信与 MMAD 计算。
- `reference.py::run` 和 checker 函数必须包含真实计算/比较，不能原样返回输入或只 `return
  True/False`。每个阶段/精确检查必须有 input/output/reference 摘要、比较数量、mismatch 与误差
  上限；checker 必须有故障注入与干净对照的自检，而不是只绑定文件 SHA。最终输出必须同时给出
  坏元素数量和最大混合误差，二者口径要一致。设备运行与阶段覆盖数量必须绑定真实执行规模；
  必须保留逐 case 原始运行证据，由原始记录复算 rank/阶段状态，不能把汇总状态硬编码为通过，
  NaN 和非有限误差必须显式拒绝。
- 资源规划除了重新计算申报峰值，还必须给出真实 shape/tile/formula 与五级最低需求，最低不得
  低于 1 KiB；只申报 1 字节缓冲或容量 0 的占位方案不能通过。
- MegaMoE 动态边界必须覆盖 Decode/Prefill 255/256/257、GMM2 Lag 511/512/513、M256
  255/256/257、GMM K 127/128/129、Hidden 63/64/65、Intermediate 127/128/129、TopK、
  Shared Expert 0/1/8/9、Capacity、Epoch 63/64/65、max_output 与 balanced/random/skewed/empty。
- Epoch/双 bank 必须覆盖 0x80/0x81/0xFF 初始值、129 次同布局连续 launch、2 次握手/launch、
  epoch 公式与 bank 交替、回绕时慢 rank/空专家和 layout 切换重建；必须保留持久计数、逐次握手
  epoch/count/bank 与逐 rank 观察。
- 量化 MegaMoE 的 Data、Scale、Index 必须分别逐字节验收，并保留 MX data/scale 与 weight layout
  的精确检查；Index 不能替代 Scale。
- 生产结果必须区分正式路径与调试中间量路径，并逐 case 证明阶段链和布局等价；不能把打开调试
  中间量的功能回归路径当作生产结果。

## 失败表现

- **首轮或连续轮数据错**：初始 epoch 公式、route count 编码、保留窗口或 layout 重建错误。
- **缺 token/乱序或裁剪槽有毒**：前缀/裁剪方向、metadata 坐标或 Combine 回传槽错误。
- **偶发挂起**：双 bank 覆盖、AIV1 高优先级堵住 FIX credit、ready 非单调或共享完成计数混用。
- **GMM 数值偏差**：FP4 权重展开倍率、scale 布局、gate/up 交错、尾块 N tile 或 FIX 写回不一致。
- **Unpermute 错误**：行/列路径选择、top-k 权重乘法、共享权重为 1 或最后舍入位置错误。
- **单机通过跨机失败**：`ranks_per_node` 顺序、RDMA/UDMA 后端或 QP 配置不一致。

## 验证方法

能力分级与 M01–M26 专项迁移/优化验证矩阵见
[MegaMoE 知识迁移与优化能力矩阵](../../mega_moe_capability_matrix.md)。

参考实现必须独立于 candidate，并由 Pack→Route→Count/Prefix→Dispatch→GMM1→SwiGLU 与
MX 量化→GMM2→Combine→Unpermute 两段 CPU reference 组成。[^validation]

- Pack/Route/Count/Dispatch、MX data/scale、Combine 回传和 Unpermute 使用逐位比较；BF16 精确
  比较先 `view(torch.int16)` 区分 `+0/-0`；
- GMM1/GMM2 使用独立参考和 `rtol=0.016, atol=0.5`，SwiGLU 使用
  `rtol=0.008, atol=0.0078125`；
- 最终输出按官方混合误差同时约束坏元素比例和最大单元素混合误差；
- 覆盖 1/2/4/8 rank、`B=1/256/257/511/512`、balanced/random/skewed、共享专家有无、裁剪、
  多轮 launch、layout 复用、E8M0 255/次正规数/饱和/±0、空专家和空 worker。

通用多 rank 验证与 profiling 方法见
[多 rank 正确性验证与性能采集](../../multi_rank_validation_and_profiling.md)，优化轴见
[MegaMoE 调度与资源优化](../../../optimizations/megamoe_scheduling_and_resource_tuning.md)，故障排查见
[多 rank 通信卡死与残留诊断](../../../runbooks/runtime/multi_rank_communication_hang_and_residue.md)。

[^readme]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/README.md> 固定提交中的入口、参数、布局、Host 使用范围和代码组织。
[^entry]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/mega_moe.py> 固定提交中的单 MIX kernel 入口和 TENSOR_NAMES。
[^prepare]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/prepare.py> 固定提交中的 Pack、Route、count 编码、前缀和裁剪。
[^dispatch]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/dispatch.py> 固定提交中的 Decode/Prefill 任务定位、metadata 和完成协议。
[^policy]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/policy.py> 固定提交中的 wave、Route 和 Unpermute 动态预算。
[^schedule]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/schedule.py> 固定提交中的专家切片、owned_rows 和游标推进。
[^compute]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/compute.py> 固定提交中的 AIC/AIV wave、GMM1/GMM2 与阶段顺序。
[^weight]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/weight_prologue.py> 固定提交中的 FP4→FP8 展开、NZ 布局和 L1 槽投递。
[^constants]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/constants.py> 固定提交中的容量、槽数、对齐和常量。
[^gmm]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/gmm.py> 固定提交中的 GMM tile、L1/L0 流水、FIX 和完成通知。
[^shared]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/shared_experts.py> 固定提交中的共享专家权重、投影、激活和完成屏障。
[^activation]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/activation.py> 固定提交中的 SwiGLU 与 MXFP8/E8M0 量化。
[^communication]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/communication.py> 固定提交中的 AIV1 优先级调度和非阻塞让出。
[^combine]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/combine.py> 固定提交中的 GMM2 ready 生产者数、UB 行槽和 Combine 回传。
[^unpermute]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/unpermute.py> 固定提交中的行/列路径选择、FP32 累加和最终 BF16 舍入。
[^protocol]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/protocol.py> 固定提交中的 rank_sync、双 bank、epoch 和退避。
[^workspace]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/workspace.py> 固定提交中的对称窗口、初值、保留状态、哨兵和释放顺序。
[^validation]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/checks.py> 固定提交中的逐阶段比较、逐位检查和最终混合误差。
