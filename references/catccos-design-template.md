# CATLASS Python 通信算子 DESIGN 叠加模板

在基础 `DESIGN.md` 模板上增加以下通信字段和章节；普通 `compute` 不使用本文件。
具体字段语义与拒绝规则见 `catccos-verification-and-profiling.md` 和
`knowledge/ops/catlass-dsl/guides/multi_rank_validation_and_profiling.md`。

## 设计摘要增补

```text
- 算子类型：<communication | fused_compute_comm>
- 通信拓扑：<world size、节点数、ranks-per-node、team 与 peer 映射>
- 传输后端：<MTE / UDMA / RDMA / SHMEM / HCCL 及消息范围>
- 样例仓提交：<manifest 中的 40 位 CATCCOS commit>
- 目标通信 DSL：<ascend-catccos、SHMEM、CANN 版本>
```

`性能要求：none` 时写“本次不采集性能”；通信类型在 `none` 时不进入 optimize、benchmark
与 profiling，但必须完成当前 kernel 全量测试后进入 finish。

## 通信语义与启动

```text
- 通信语义：<local compute / communication / finalize / result；participant、peer 顺序、
  空 rank、可变长度、裁剪、原子累加、重复写、输出所有权>
- 启动元数据：<solution.spec.launch 的 world_sizes / transports / symmetric_windows>
- 复用协议：<stateless | epoch | counter | preserved>
- 保留状态键：<preserved 时列出 state_keys_preserved，其他写 N/A>
- 初始化/推进/回绕：<state_retained / state_progressed / layout_reinitialized 的验证方法>
- 通信覆盖机制：<standard_path, fast_path, second_slot, wrap, shape_switch,
  window_switch, slow_rank, window_rebuild, exception_recovery；按实现裁剪>
```

`preserved` 必须记录初值、每轮推进、回绕/双 bank、切 layout 重初始化；不得按“重置”清空
应保留的状态。

## 实际 Workload 并行度与通信覆盖

| uuid | Shape | 有效 GEMM 块 | 活跃 AIC | 活跃 AIV | 通信任务 | 每 AIV 任务/槽位 | 消息档位/尾块 | 覆盖结论 |
|---|---|---|---|---|---|---|---|---|
| `<uuid>` | `<M×N×K 或 payload>` | `<数量或 N/A>` | `<n/总数>` | `<n/总数>` | `<数量>` | `<任务数/命中槽>` | `<4 KiB/1 MiB/4–8 MiB；尾块>` | `<覆盖或缺口>` |

- 按 `S` 个槽、每槽 `W` 个任务覆盖 `W×S-1 / W×S / W×S+1`；
- 消息至少覆盖 `4 KiB / 1 MiB / 4–8 MiB`，分块路径覆盖
  `chunk-1/chunk/chunk+对齐单位/2×chunk+对齐单位/大消息+尾块`；
- 用户用例不足时以 `origin=agent_supplemented` 补充，不得修改或删除用户原用例。

## 跨 Launch 通信安全

| 依赖 | 生产者 | 远端消费者 | 完成条件 | 覆盖前安全条件 | 验证用例 |
|---|---|---|---|---|---|
| `<轮次覆盖依赖>` | `<rank/角色>` | `<rank/角色>` | `<quiet+ready+消费完成>` | `<等待全部消费者完成再写>` | `<快慢 rank/连续 launch>` |
| `<分片 Ready/Free 或整轮 barrier>` | `<rank/角色>` | `<rank/角色>` | `<ready/反向 free>` | `<整轮 barrier 与释放边界>` | `<协议差异用例>` |

## 缓冲区生命周期

| 资源/缓冲 | 所有者 | 写者 | 读者 | 就绪条件 | 消费完成 | 可复用条件 | 释放条件 | 异常回收 |
|---|---|---|---|---|---|---|---|---|
| `<远端槽/UB/L1>` | `<rank>` | `<角色>` | `<角色>` | `<ready>` | `<反向信号>` | `<free/回绕>` | `<进程组关闭>` | `<逆序释放>` |

## 同步与资源生命周期

| 资源/缓冲 | 生产者 | 消费者 | 就绪条件 | 释放条件 | 防死锁措施 |
|---|---|---|---|---|---|
| `<数据/scale/ready/UB/L1/L0/共享完成>` | `<角色>` | `<角色>` | `<写回/计数/ready>` | `<反向 free/消费完成>` | `<独立事件/非阻塞探测/优先级让出>` |

`fused_compute_comm` 另写生产者→消费者→释放生命周期表，覆盖数据、scale、ready 计数、
UB/L1/L0 槽、共享完成计数和跨 rank 握手；防死锁必须说明独立事件、非阻塞探测或优先级让出。

### UB/L1/L0 容量账

| 存储层级 | 缓冲/用途 | 数量 | 单份大小 | 总量 | 容量 | 公式/结论 |
|---|---:|---:|---:|---:|---:|---|
| `<UB/L1/L0A/L0B/L0C>` | `<缓冲>` | `<N>` | `<shape×dtype+align>` | `<sum>` | `<capacity>` | `<总量<=容量或回退>` |

## Host 启动与所有权

| 项目 | 键/ABI | 所有权或失效 | 验证场景 |
|---|---|---|---|
| 快速启动缓存 | `<device_id/rank/world_size/process_group/workspace_generation/kernel/runtime/abi>` | `<close/换窗/进程组失效清理>` | `<同 Shape/切换/失败恢复>` |
| 输出 Tensor | `<默认独立 Storage；显式复用写 alias_contract>` | `<不依赖 Python 引用计数>` | `<tensor/clone/detach/detach+slice>` |
| ABI | `<字段顺序/Descriptor 偏移/Shape/Stride/dtype/标量/版本/Kernel 签名>` | `<不匹配即拒绝>` | `<同长度不同布局/版本变化>` |
| 异常清理 | `<SHMEM 包装/换窗/编译失败/Close>` | `<分配即登记，失败逆序回滚>` | `<异常注入/回收>` |

## 输入布局与动态泛化

| 场景 | 构造 | 标准路径 | 快速路径 | 边界 | 验证 |
|---|---|---|---|---|---|
| 连续 | `<contiguous>` | `<通过>` | `<通过>` | `<N/A>` | `<数值一致>` |
| 间隔切片 | `<stride slice>` | `<contiguous 后通过>` | `<拒绝或标准路径>` | `<N-1/N/N+1>` | `<0 错>` |
| Transpose / Storage Offset / Padding / 不同 LD | `<构造>` | `<标准路径>` | `<拒绝或标准路径>` | `<N/A>` | `<0 错>` |
| 动态 Shape | `<shape sweep>` | `<通过>` | `<通过>` | `<真实 tile/chunk/槽位边界>` | `<逐边界结果>` |
| 最大 World Size | `<world sweep>` | `<通过>` | `<通过>` | `<目标并行度>` | `<容量核算>` |

## 多 Rank 一致性与异常传播

| 决策点 | 集合调用 | 顺序 | 各 Rank 一致性 | 异常传播 | 验证 |
|---|---|---|---|---|---|
| `<Block/编译缓存>` | `<是否进入集合>` | `<barrier/编译顺序>` | `<同一版本/缓存代次>` | `<单 rank 失败统一退出>` | `<单 rank 改配置/shape>` |
| `<SHMEM 窗口缓存>` | `<换窗集合>` | `<创建/销毁顺序>` | `<缓存代次一致>` | `<失败通知全 rank>` | `<命中/失效组合>` |

## 量化通信验收

| 阶段 | 格式 | 独立 Golden | 传输逐字节 | 容差/验收 |
|---|---|---|---|---|
| 量化/编码 | `<HiFloat8/FP8/FP4/MX>` | `<量化标准独立参考>` | `<否>` | `<量化误差界>` |
| Data | `<格式>` | `<独立 Golden>` | `<是>` | `<0 误码>` |
| Scale | `<格式>` | `<独立 Golden>` | `<是>` | `<0 误码>` |
| Index | `<格式>` | `<独立 Golden>` | `<是>` | `<0 误码>` |

## MegaMoE 扩展

`definition.json.operator_profile` 必须包含：

```json
{
  "family": "mega_moe",
  "variant": "a8w4 | bf16",
  "kernel_mode": "single_mix | multi_kernel",
  "features": {
    "mx_quant": true,
    "shared_expert": false,
    "epoch": true,
    "double_bank": true
  },
  "resource_plan": {
    "phases": ["pack", "route", "..."],
    "levels": {
      "UB": {
        "capacity_bytes": 262144,
        "reserved_bytes": 0,
        "buffers": [
          {"name": "<buffer>", "count": 2, "unit_bytes": 4096,
           "alignment_bytes": 32, "phases": ["dispatch"]}
        ]
      }
    },
    "derivation": {
      "shape": {"B": 256, "H": 7168, "I": 3072, "E": 48, "topk": 6},
      "tile": {"m": 256, "n": 128, "k": 128},
      "formula": "<按真实 tile/槽位推导每级最低需求>",
      "levels": {"UB": {"min_bytes": 4096, "rationale": "<公式>"}}
    }
  }
}
```

`levels` 覆盖 UB/L1/L0A/L0B/L0C，按 `align_up(unit_bytes, alignment_bytes) × count`
和生命周期峰值复算。A8W4 Route 槽保留
`ceil_div(n + topk - 1, topk)` 双重取整；不得用 1 字节占位缓冲。

阶段验证计划写清：

- 实际 kernel 入口及 run/launcher→kernel 的调用图可达性；
- 独立 reference、stage oracle、checker 与故障注入/干净对照；
- `device_run`、逐 case 原始证据、最终坏元素比例与最大混合误差；
- Epoch/双 bank（`0x80/0x81/0xFF`、129 次、每轮两次握手、持久计数和回绕）；
- `mega_moe_boundaries`、量化 Data/Scale/Index 逐字节传输和
  `production_equivalence`。
