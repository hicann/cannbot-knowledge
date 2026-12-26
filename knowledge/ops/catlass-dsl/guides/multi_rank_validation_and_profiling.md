---
type: Guide
title: "多 rank 通信正确性验证与性能采集"
description: "按静态、编译、单 rank、目标拓扑和复用分层验证多 rank 通信，并规范性能对标、Host 归因、最慢 rank、带宽与混合误差口径。"
tags: [task.testing, task.debugging, topic.data_movement.communication.collective_communication, topic.performance.analysis, topic.mixture_of_experts]
status: stable
sources:
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/checks.py
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/reference.py
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/benchmark.py
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/README.md
  role: supporting
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/build.md
  role: supporting
- resource: https://gitcode.com/cann/cannbot-skills/pull/2208
  role: supporting
created_at: '2026-12-17T03:10:27Z'
updated_at: '2026-12-26T02:47:00Z'
platforms: ['950']
verified:
- {by: "process:catccos-source-audit", at: '2026-12-17T03:10:27Z'}
- {by: "process:catccos-knowledge-migration", at: '2026-12-24T14:18:41Z'}
- {by: "process:catccos-knowledge-migration", at: '2026-12-24T15:32:22Z'}
---
# 多 rank 通信正确性验证与性能采集

## 接口与概念

通信算子的“通过”必须同时覆盖每个 rank、目标拓扑、传输路径、边界规模、连续 launch 和清理。
静态检查或单选 rank 不能替代目标多 rank 运行。[^mega-validation]

| 层级 | 证明什么 | 最低证据 |
| --- | --- | --- |
| 静态/前端 | Python、符号、`@tla.kernel` 和 API 调用域可构造 IR | TLAIR 或等价前端输出 |
| 编译 | 特化 kernel 可 lower 并生成二进制 | 真实目标架构编译及产物 |
| 单 rank | Host、对称分配、launch 和写回可运行 | world=1，仅证明本地路径 |
| 双 rank | 至少一条真实跨 rank 数据路径正确 | 全部 rank 退出码 0 且结果正确 |
| 目标拓扑 | 节点内/节点间 transport 和 peer/QP 路径正确 | 实际节点、卡数和 backend |
| 压力/复用 | 连续 launch、epoch、计数与槽重置正确 | 输入变化、重复 launch、状态与哨兵 |
| 边界/错误 | 尾块、空分配、裁剪和非法参数有定义行为 | 每个边界独立 case 或明确拒绝 |

`blocked/not_run` 只表示未执行；CPU reference、静态检查或单 rank 结果不能写成多 rank 通过。

## 用法

### 多 rank 正确性矩阵

拓扑与传输至少覆盖：

- `world_size=1`、`2`、目标并行度（4/8/16/32）；
- 同机 MTE，以及声明支持的 UDMA/RDMA 路径；
- 多机时每节点卡数、rank/device 映射、QP 数和 `qp_idx` 一致；
- peer 顺序覆盖 remote-first、同组和 self。

数据规模至少覆盖：

- 小消息：1 B、对齐边界、4 KiB；
- 中等消息：64 KiB、1 MiB；
- 大消息：4 MiB、8 MiB 及后端单请求限制附近；
- chunk/tile 边界：`chunk-1`、`chunk`、`chunk+对齐单位`、`2×chunk+对齐单位` 和尾块；
- MoE：空专家、空 worker、单 token、不等量 rank、策略切换点 `256/257` 与 `511/512`、
  `max_output` 裁剪和非对齐尾块。

### 实际 workload 并行度与通信覆盖

放大 shape 的 GEMM 骨架只证明流水段可行，不能直接决定最终的通信/融合 tiling。设计阶段应在
通信覆盖表中按实际 `BM/BN/tile`、AIC/AIV 数和通信切分，逐个或按代表档核算冻结 workload：

```text
uuid | Shape | 有效 GEMM 块 | 活跃 AIC | 活跃 AIV | 通信任务 |
每 AIV 任务/槽位 | 消息档位/尾块 | 覆盖结论
```

- 纯通信的有效 GEMM 列写 `N/A`，仍须核算 AIC/AIV 通信任务、槽位和消息大小；
- 实现使用 `S` 个槽且每槽承载 `W` 个任务时，覆盖
  `W×S-1 / W×S / W×S+1`，确保实际进入第二槽和回绕分支；只有代码存在双缓冲不算覆盖；
- 消息至少覆盖约 `4 KiB`、`1 MiB`、`4–8 MiB` 三档，分块路径同时覆盖
  `chunk-1/chunk/chunk+对齐单位/2×chunk+对齐单位/大消息+尾块`；
- 用户已有用例不满足槽位、消息或尾块覆盖时，以 `origin=agent_supplemented` 补充，不得修改
  或删除用户原用例；未确认底层对齐前不得擅自构造非对齐输入。

设计表的估算用于冻结候选范围；实现后必须用实际 profile 和配对计时回填最终 tile、活跃核数
与分支覆盖。
优化第一轮开始前必须重新核对真实 workload，不能把放大 shape 的骨架覆盖或估算值直接当作
优化依据。

### 复用与状态

- 同 layout 连续 launch 2 次以上并改变输入；
- 每轮切换路由或 shape 分布；
- layout 切换后重新初始化，旧状态不得泄漏；
- 下一轮不能覆盖上一轮未读 epoch/ready；
- 清零、哨兵和 padding 先于远端写入并对全 rank 可见；
- 就绪计数、输出尾行和被裁剪槽使用哨兵并在 launch 后检查。
- 除常规 `repeat >= 2` 外，压力验证至少连续调用 100 次，测试框架不得在轮间额外插入跨 rank
  `synchronize()` 或 `barrier()`；算子入口自身要求的同步保留在 `run()` 内；
- 100 次压力需加入随机 rank 延迟、shape 交替、对称窗口切换/复用、独立哨兵、越界写保护和上一轮
  输出覆盖检查，并保留每次调用的 rank 状态明细；只记录总次数/布尔标志不足以证明执行覆盖。

### 数值验证

- 每 rank 与独立 reference 比较，不只比较 rank 0；
- 记录 `atol`、`rtol`、匹配比例和最大误差，调试中禁止静默放宽；
- 逐 rank 明细必须与冻结 workload 交叉绑定：覆盖全部 `0..world_size-1`，每 rank 恰好记录
  `repeat_completed` 轮且迭代编号唯一；每轮 `required_matched_ratio` 必须等于 workload 容差，
  `max_abs_error` 不得超过 `max_error_cap`。删除 rank/迭代、重复编号或同时降低实际比例与结果内
  阈值都不能视为通过；
- 检查 NaN/Inf、±0、E8M0 255、次正规数和饱和；
- 累加、量化、舍入或归并顺序变化后重新核算容差；
- 传输、Combine 回传和 Unpermute 使用逐位比较，不用通用 `allclose` 代替。

BF16 精确比较先 `view(torch.int16)`，否则普通数值相等会把 `+0` 与 `-0` 混为一谈。MegaMoE
阶段容差为：GMM1/GMM2 `rtol=0.016, atol=0.5`，SwiGLU
`rtol=0.008, atol=0.0078125`。[^checks]

最终输出使用官方混合误差，而非单一 `allclose`：

```python
absolute = abs(actual - expected)
threshold = 0.01
scale = max(abs(actual), abs(expected)).clamp_min(2**-14 / threshold) + 1e-9
mixed = where(absolute < threshold, absolute, absolute / scale)
bad = (mixed > threshold).sum()

passed = finite(actual) and finite(expected) \
    and bad <= 0.05 * total \
    and mixed.max() <= 0.1
```

必须同时记录坏元素比例 `bad/total` 和最大混合误差，不能只保留其中一项。[^checks]

### Profiling 与指标

通信计时边界沿用 CATLASS Python benchmark：

- 不计：构建、首次编译、SHMEM 初始化、输入生成和后处理；
- 计入：一次调用中不可分割的计算、通信、核内同步、异步队列等待和端到端同步；
- candidate/reference 使用相同输入、world size、拓扑、设备、频率和采样；
- 不把 barrier、队列完成或远端传输移出计时窗口来制造加速。
- `environment.warmup/trials` 与实际样本必须一致：candidate/reference 的 `all_ms` 与逐 rank
  `rank_times_ms` 长度都等于 `trials`；通信正式 benchmark 的 warmup 不少于 5；
- profiling 不能只检查路径存在：必须解析 `kernel_details.csv` 的 kernel 名称、`Duration(us)` 和
  `Step Id`，按目标 kernel 名称重算全部任务时长与目标 kernel 时长，并用 `step_trace_time.csv`
  核对选中 Step；
- 小 shape 的 `device_ms / end2end_ms < 0.5` 或大 shape 的
  `host_gap_ms / end2end_ms > 5%` 时，必须实测 host 关键路径：SHMEM 窗口管理、输出分配/初始化、
  `partial_c.fill`、TLA/DLPack、synchronize、barrier、launch 与返回等待；每项记录
  `measured_ms`、测量方法与 `measured_ms/end2end_ms` 占比。来自不同采样运行的
  `end2end_ms - device_ms` 只作总 gap 校验；

每个 case 至少报告：[^benchmark]

- 每 rank launch 时间与每轮 `rank_max_ms`；
- `rank_max_ms` 的 mean、p50、p95 和离散度；
- `logical_payload_bytes`、`remote_bytes_per_rank`、`bus_factor`；
- `effective_GBps`、`peak_GBps` 和 `utilization`；
- profiler artifact、kernel 名称匹配规则、CSV 路径和解析错误。

有效带宽分子只算发往其他 peer 的有效字节，不含本 rank 分片和接收：

```text
effective_GBps = remote_bytes_per_rank / (time_us × 1000)
utilization = effective_GBps / peak_GBps
```

`peak_GBps` 必须是声明 transport 对应的实测链路/MTE 带宽；HBM 平台峰值不是 MTE/SHMEM/RDMA
通信利用率的分母，来源口径必须明确写出 transport 与测量范围。

### 性能对标、Host 实测与结构差异

性能对标先确认“比较的是同一种工作”。只根据后端名称、dtype 或单个耗时差写加速比，会把算法、
精度路径和计时边界的变化误归因给实现。通信任务至少区分以下对比对象，并按实际可用来源选择
直接对照或跨配置参考：

1. **独立 Golden**：只证明数值正确性，不用于 speedup；
2. **原始生成版本**：保存初始 kernel SHA、源码与配对结果，用来衡量本轮优化收益；
3. **官方同精度 Python DSL**：样例路径、commit 和前处理必须由知识仓样例 manifest 固定；
4. **官方 C++ 高性能实现**：另外记录编译选项、融合/重叠策略与计时边界，不能只写“官方基线”。

只有在物理设备与卡映射、world size、topology、transport、输入/输出/累加及中间通信精度、算法
重叠、计时范围、warmup 和 trials 都一致时，才能标为直接对照。任一条件不同只能作为跨配置
参考，并写明差异；例如 BF16/FP32 对比 FP16/FP16，或完整 `run()` 对比预分配 launch + 同步，
不能用来推断 Python 调度或实现质量。[^workflow-contract]

Host 差距触发小 shape `device_ms / end2end_ms < 0.5` 或大 shape
`host_gap_ms / end2end_ms > 5%` 时，必须实测 `run()` 内的关键路径，不能只列静态动作名称。
逐组件使用分段计时 `perf_counter_ns` 或开启/关闭单段消融 `ablation` 二选一，记录
`measured_ms`、方法和 `measured_ms / end2end_ms` 占比。同一 case 优先统一使用一种方法；
确需混用时应记录各组件真实方法和混用原因。分段值与消融值受缓存/预热影响，不能直接相加，
也不能要求二者之和解释 `end2end_ms - device_ms`；后者来自不同采样运行，只作总量校验。
组件至少覆盖 SHMEM 窗口创建/缓存查找/销毁、输出分配与初始化、`partial_c.fill`、TLA/DLPack
包装、synchronize、barrier、kernel launch/enqueue 和返回前完成等待。[^workflow-contract]

开始优化轮次前还要先把当前实现与主参考样例做结构差异对照，至少核对阶段与拷贝链、通信粒度、
任务映射、同步、计算流水和精度路径。每项差异都写清证据；没有实测支撑的差异保持
`not measured`，不能直接作为优化收益或失败原因。候选优化轴的选择与单轴实验分别见
[多 rank 通信与通算融合模式](multi_rank_communication_patterns.md)和
[MegaMoE 调度、GMM2 滞后与资源预算调优](../optimizations/megamoe_scheduling_and_resource_tuning.md)。

## 代码模式

### 分阶段 oracle

完整 MegaMoE/MoE 不能用“写出全部中间量后再统一 `allclose`”替代逐阶段定位：

1. Pack/Route/Count/Prefix/Dispatch 与 CPU reference 精确比较；
2. GMM1、SwiGLU 和共享专家分别与独立计算比较；
3. MX 量化数据与 scale 先逐位比较，再以数值容差比较 GMM2；
4. Combine 接收区与设备 GMM2 重建值逐位比较；
5. Unpermute 用设备 `expanded` 和共享输出独立重算并逐位比较；
6. 最终输出单独使用混合误差双门槛。

阶段 reference 与 checker 不能 import candidate 或调用待测 kernel；跨阶段中间量必须绑定真实
有效范围和 padding 语义。MegaMoE 的完整阶段映射与数值契约见
[MegaMoE 单 MIX 通算融合算子](operator_playbooks/moe/mega_moe.md)。[^reference]

### Profiler 时间线

MegaMoE 的单 launch 会在 profiler 中产生 AIC/AIV 多段记录。采集器按 `Start Time` 将同一 launch
分段合并，每轮取所有 rank 的最大耗时，再保留后 `ceil(N/2)` 轮统计；不得只取本地 rank 或单段
kernel 耗时。[^benchmark]

### 验证证据绑定与压力记录

- 每个完整结果必须能绑定 definition、reference、workload、solution、solution.sources、
  runner、environment 的路径与 SHA 以及 seed；任何输入、参考、Runner、环境、solution 或辅助
  源码变化都必须使旧 Full Test / Benchmark / 优化轮次失效。`workload_dev.jsonl` 的 SHA 必须
  在 DESIGN 登记，optimize 轮次绑定它。
- 100 次连续调用压力测试必须保留逐次记录（shape、window、快慢路径、槽位/回绕/窗口重建/恢复、
  哨兵/覆盖/越界、无额外轮间 barrier）；机制覆盖必须能从记录推导，只给计数或布尔标志不够。
- 结果必须保存 host_cache、output_ownership、abi、cleanup、layout、rank_consistency、
  failure_propagation、dynamic_shape、capacity 等专项验证，量化算子追加 quant；验证必须有
  独立 Golden、逐 rank 结果和可复算指标。
- benchmark 必须提供 correctness_only 和性能基线；`candidate.device_ms` 必填；无法 profiling
  时必须保留至少两次重采失败记录、artifact 绑定、原因和降级方案。性能基线必须核对硬件、输入、
  dtype、累加精度、通信量、算法和计时范围，direct 只用于真正同配置比较。

**已知失败反例**：回归中门禁曾放行“无压力明细、某轮哨兵/越界失败、没有真实 shape/窗口切换、
改 workload 后复用旧结果、空 baselines、缺少 device_ms”等证据；这些在生成评测中已复现。
验证内容必须能由原始记录复算，而不是依赖汇总布尔字段。

### 量化通信的独立验收

量化传输不能用通用宽松容差替代独立验收：

| 检验对象 | 验收方式 |
| --- | --- |
| BF16/FP16 → FP32 数值 | 数值 reference + 冻结容差 |
| FP32 → HiFloat8/FP8/FP4 量化 | 量化标准的独立 Golden，不能复用 candidate 量化器 |
| HiFloat8/FP8/FP4 跨卡传输 | 逐字节一致，已完成码字传输 0 误码 |
| MXFP8 Data / Scale | 逐位一致；Data 与 Scale 分组边界、关联关系单独检查 |
| Index / Count / Prefix | 整数精确一致 |
| GEMM 累加 | 按数值合同设置容差，不要求逐位复现 |

边界测试至少覆盖 HiFloat8 舍入边界、FP8/FP4 极值、饱和与非饱和转换、±0、Scale 极值、
NaN/Inf 处理合同、MX 分组边界、Data/Scale 关联以及不同 rank 的 Scale 一致性或独立性。
结果写入 `verification.quant.stages`：量化/编码阶段要有 `independent_golden=true`，Data 与
Scale/Index 传输要有 `bitwise_transport=true` 且 `max_abs_error=0`。

**已知失败反例**：QuantAllGather 用通用宽松容差时会掩盖少量通信错误；量化验收必须区分
“量化精度”和“传输误码”，不能用一个最终 `allclose` 同时证明两者。

### MegaMoE 阶段调用图、Checker 与 Epoch 专项

- 真实 `@tla.kernel` 必须调用所有阶段；只有 `stage_*` 定义、kernel 返回常量的合成工程不能
  作为生成成功。run/launcher 必须到达 kernel，可达子图需含 `tla_dist` 通信与 MMAD 计算。
- `reference.run` 与 checker 必须有真实计算/比较逻辑；每个阶段/精确检查保留
  input/output/reference SHA、`compared`、`mismatches=0`、`max_abs_error`。checker 自检必须
  为每个阶段/精确检查提供故障注入（能检出）和干净对照（不误报）两类结果；仅更新 checker 文件
  哈希不足以证明有效性。
- 阶段 `cases` 与设备运行覆盖数量必须相互绑定；`final_output` 必须给出总元素/坏元素并复算
  坏元素比例与最大混合误差。Full Test / Benchmark 必须保留逐 case 原始运行证据，由原始记录
  复算各阶段/rank 状态与指标；汇总脚本不得硬编码通过状态，也不能吞掉 NaN/非有限误差。
- Host 集合调用必须 rank 对称，不能由本地 cache/window-ready/编译缓存命中决定；必须覆盖单 rank
  配置/epoch 变化、重复/非法 ID、编译缓存丢失等故障，逐 rank 记录 decision、集合调用与 launch，
  要求所有 rank 一致且无挂死。只测“两个 rank 同时失败”不能证明单侧异常传播正确。
- Epoch/双 bank：每次 launch 两次握手；以 `i` 从 1 起计，第 i 次同布局 launch 首个握手的
  epoch 为 `0x80 | ((epoch0 - 128 + 2 * (i - 1)) & 127)`，同一布局每 64 次 launch 重复；
  必须执行 129 次同布局测试并覆盖 0x80/0x81/0xFF、回绕时慢 rank/空专家、layout 切换重建。
  必须保留持久计数、逐次握手 epoch/count/bank 与逐 rank 观察；只写通用 stress 的
  `wrap=true` 不够。
- 生产结果必须区分调试中间量与生产路径，并逐 case 证明阶段链/布局等价；只有计数或空列表不能
  证明对比。
- 资源规划必须给出真实 shape/tile/formula 与五级最低需求；最低不得低于 1 KiB，容量和申报峰值
  不得低于该值。动态边界必须覆盖 Decode/Prefill 255/256/257、GMM2 Lag 511/512/513、M256、
  GMM K、Hidden、Intermediate、TopK、Shared Expert、Capacity、Epoch、max_output 与 expert
  distribution。量化 MegaMoE 的 Data、Scale、Index 必须分别逐字节验收。

**已知失败反例**：合成工程定义通信/MMAD 阶段但 kernel 不调用，仍能通过交付；checker 全部
`return False`、reference 原样返回输入时仍能通过；`max_mixed_error` 与 `bad_elements` 互相矛盾、
Epoch 记录保持不变、阶段 `cases` 虚报、`double_bank` 只申报单槽、动态边界写成无关值时，均不应
被接受。单 rank 配置/epoch/ID 故障时若由本地 cache 决定集合调用，各 rank 会进入不同启动路径；
汇总脚本硬编码 `finite/status/reuse_validation` 会掩盖单 case rank/metadata/finite/源码 SHA/
坏元素/NaN/超差比例失败；空的逐 case 生产/调试对比同样不能证明等价。

### UDMA ReduceScatter 与三级流水专项验证

以下验证项用于 UDMA MatMul ReduceScatter 及同类通算融合算子；本卡不固化未附实验产物的阈值
或收益。目标硬件、包版本、shape、rank、dtype、layout 和 transport 上的配对测量及原始记录
完成后，才能把结果沉淀为稳定规则。

- **五组阶段归因**：同一正式精度路径、tiling、QP、rank 和输入下，分别记录 GEMM-only、
  Communication-only、Reduce-only、Compute+Communication 串行和完整流水；比较完整流水与
  `max(GEMM-only, Communication-only)` 的差值，并用时间线解释归约、流水首尾、同步和资源竞争，
  不能只凭两个独立阶段声称“完全重叠”。诊断变体放在临时目录，不改变最终单 kernel 交付。
- **三级流水与窗口生命周期**：每轮覆盖所有 rank 的均衡 slice，确认 Partial 就绪、UDMA 远端
  完成、本地归约、消费完成和槽释放的顺序；首源初始化、bias 复用、紧凑窗口和动态尾块必须有
  独立对照。所有 rank 的决策和调用序列一致；区分本卡会合、每 peer/QP 传输完成和远端消费完成。
- **同步生命周期**：用正式交付的 `run()` 连续执行至少 100 次且不插入额外轮间 barrier；分别
  延迟各 rank 的末轮消费，验证下一轮写入不会早于上一轮消费完成；另测换窗和异常恢复。若同步
  由测试 runner 补齐，不能作为生产接口的安全证据；生产必需的同步必须计入正式计时。
- **Shape 自适应调度**：覆盖实现中实际候选阈值的前、等、后及交叉组合，比较 RPC=1/2/4/8、
  两卡/四卡、尾块和有无 bias；候选必须由真实 M/N/K、world_size、total_tiles、chunk_m、
  精度、活跃 AIC/AIV、transport、QP 和 barrier 成本推导。阈值在训练用例上选择，并在未参与
  选参的形状上报告相对最优合法候选的耗时差；不得把未附实验产物的常量写成通用阈值。
- **精度与失败反例**：固定在相同 FP32 路径上对比；若 FP16/BF16 Partial 在目标配置中失败，
  只能证明该精度路径不满足合同，不能推出所有混合精度方案都不可行。若出现多 QP、宽行合并、
  UB 增大或扁平视图等负向结果，要保留硬件/软件版本、shape、layout、修改前后测量和重试条件。
- **关联机制**：UDMA 非原子传输、均衡 slice 和三级流水的实现约束见
  [多 rank 通信与通算融合模式](multi_rank_communication_patterns.md) 的 UDMA ReduceScatter 节。

### 优化动作与专项回归

任何触及同步、内存、通信协议、启动参数或输出所有权的性能优化，都必须先通过对应专项回归，
再进入性能收益判断。只跑原有 full test 不足以证明等价性：

| 优化动作 | 必跑专项回归 |
| --- | --- |
| 删除/移动同步或 barrier | 跨轮覆盖、快慢 rank 交错、100 次无额外轮间 barrier 压力 |
| 复用输出 Tensor / 去掉 clone | tensor/clone/detach/detach_slice 历史结果保留 |
| 缓存 launch 参数或 workspace | close/换窗失败/分配失败/进程组失效后的缓存失效 |
| 快速路径绕过标准包装 | 连续/切片/转置/Storage Offset/Padding/不同 LD |
| 缓存 Block 数或配置 | 全 rank 集合/barrier 调用次数、block 数与缓存代次一致 |
| 复用 SHMEM 窗口 | 生命周期、状态残留、窗口重建与异常回收 |
| 量化/反量化 | 独立 Golden、Data/Scale 逐字节传输、量化边界 |

**已知失败反例**：优化通过删除同步获得性能提升但引入跨轮覆盖；复用输出导致历史结果被改；
缓存启动参数复用旧地址；快速路径绕过标准包装导致非连续输入错误；缓存 Block 数导致 rank 调用
顺序错位。性能收益不能抵消这些正确性回归。

### 性能归因清单

端到端差距先拆成 Host 与 Device 两部分，再按下列项目记账，不能只归因给“Python 慢”或
“通信慢”：

- Host：参数校验、Tensor 包装/DLPack、SHMEM 初始化与换窗、集合通信控制操作、Kernel Launch、
  临时内存分配/释放、同步等待、返回等待；
- Device：计算段、通信段、同步/等待、尾块与负载不均；
- 运行状态：冷启动、热启动、动态 Shape、异常恢复后的性能；
- 对标配置：硬件、输入、dtype/累加精度、通信量、算法、计时范围与统计方法必须一致。

### 跨算子迁移验证

知识迁移不能只验证已生成的单个算子；用全新工程和独立 Agent 会话，至少覆盖以下迁移路径，
并尽量保留隐藏官方实现，验证工作流能否独立完成机制迁移：

| 已有实现 | 迁移验证 |
| --- | --- |
| Ring PUT | Ring GET、AllToAll |
| MatMul ReduceScatter | MatMul AllReduce |
| AllGather MatMul | AllGather MatMul Dequant |
| QuantAllGather | QuantAllToAll、MX QuantAllGather |
| Dispatch | AllToAllV |
| Combine | Combine + Unpermute |
| MegaMoE | BF16 MegaMoE、A8W4 MegaMoE |

迁移验收同时看正确性、资源容量、重复 launch、跨 rank 一致性和性能归因；不能只复用旧工程的
证据或只看单次运行。

## 约束

- `ranks` 必须恰好覆盖 `0..world_size-1`；缺 rank、重复 rank 或部分 rank 失败不能报总体通过。
- `(world_size, topology, transport)` 必须来自 workload 并被 launcher 支持；单卡结果不能覆盖双卡。
- 多 case 结果必须精确覆盖每个 workload 配置；重复 launch 写在同 case 的重复证据中。
- full test 使用覆盖完整 workload 的单个合并结果；逐 scale 文件只能用于诊断。
- benchmark 配置必须已通过当前 kernel/reference/workload 对应的 full test。

## 失败表现

- rank 数量和状态一致但数值错：检查独立 oracle、dtype/layout、尾块和每个 rank 的输入切分。
- 只有跨机失败：核对 RDMA 后端、QP、端口、网络路由和跨机 Ready 顺序。
- 重复 launch 才失败：检查 epoch、双 bank、保留窗口和初始化可见性。
- 性能提升但正确性或哨兵失败：该结果无效，必须先修复再做 profile。
- 时间下降但有效带宽下降：可能把通信移出了计时窗口或换了 workload，必须回退重新配对。

## 验证方法

测试应产出统一 JSON，记录命令、退出码、kernel/reference/workload/checker 哈希、全部 rank 状态、
每 case 配置、重复次数、哨兵、数值指标和 benchmark artifact。运行顺序为先静态/编译，再单 rank，
再 2 rank，最后目标并行度/拓扑；每一步失败时保留首个错误并停止向下游报通过。[^build]

具体故障定位见
[多 rank 通信卡死与残留诊断](../runbooks/runtime/multi_rank_communication_hang_and_residue.md)。

[^checks]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/checks.py> 固定提交中的逐阶段检查、BF16 正负零和最终混合误差公式。
[^reference]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/reference.py> 固定提交中的独立输入与分段 CPU reference。
[^benchmark]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/benchmark.py> 固定提交中的 profiler 分段合并、rank max 和尾半统计。
[^mega-validation]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/README.md> 固定提交中的验证覆盖、多 rank 和参数边界。
[^build]: <https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/docs/zh/dsl/build.md> 固定提交中的目标硬件、依赖、构建和运行条件。
[^workflow-contract]: <https://gitcode.com/cann/cannbot-skills/pull/2208> 临时工作项引用：CATLASS Python 通信工作流 PR 尚未合入，合入后替换为固定提交链接。该提交中的性能对标公平性、Host 实测拆分和优化前结构差异审查要求已迁入本仓 `references/catccos-verification-and-profiling.md`；当前快照依据固定于 `references/catccos-source-manifest.json` 的 `workflow_contract_snapshot`（skills commit `e6da42637c1f164c58cab7187ec219ca98617acf`，`community/ops/catlass-python-workflow/SKILL.md` SHA-256 `beb217c4115e296af0285524f96d717d63a8fa9ceb1aa14585ee31fefe4360ec`）。
