# CATLASS Python 通信性能对标与稳定性记录模板

> 本模板只供 `communication` / `fused_compute_comm` 的专项 benchmark 填写；普通 `compute`
> 保持既有结果契约。
>
> 字段语义、公平性条件、采样边界、压力记录和 Gate 校验以
> `references/catccos-verification-and-profiling.md` 为准；泛化的多 rank 验证与性能方法见
> `knowledge/ops/catlass-dsl/guides/multi_rank_validation_and_profiling.md`。
> 本文件只保留工作流需要填写的矩阵和证据入口。

## 1. 四类基线

| baseline_id | 类型 | 源码 / commit / kernel SHA | 物理设备 | world / topology / transport | 输入 / 累加 / 输出 dtype | Partial / 通信 / 归约 dtype | 融合与重叠策略 | 计时范围 | warmup / trials | result path | comparison_kind |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| golden | 独立 Golden | `<reference.py sha256>` | `<device>` | `<...>` | `<...>` | `<N/A>` | `<N/A>` | 正确性 | `<...>` | `<evidence>` | `correctness_only` |
| generated-v0 | 原始生成版本 | `<sha256>` | `<device>` | `<...>` | `<...>` | `<...>` | `<...>` | `<run / launch>` | `<...>` | `<evidence>` | `direct \| cross_config_reference` |
| official-python-dsl | 官方同精度 Python DSL | `<manifest source_commit + sample>` | `<device>` | `<...>` | `<...>` | `<...>` | `<...>` | `<run / launch>` | `<...>` | `<evidence>` | `direct \| cross_config_reference` |
| official-cpp | 官方 C++ 高性能实现 | `<manifest source_commit + build flags>` | `<device>` | `<...>` | `<...>` | `<...>` | `<...>` | `<launch + sync>` | `<...>` | `<evidence>` | `direct \| cross_config_reference` |

- 每行对应 `baselines[]` 的一个对象；`result_path` 必须指向非空、显式 passed 的结果 JSON。
- 只有设备、world/topology/transport、完整精度路径、算法重叠、计时范围和 warmup/trials
  均一致的对比才能写 `direct`；其他情况只能写 `cross_config_reference`。
- 至少保留一条 `correctness_only` 和一条性能基线。官方样例和 commit 从
  `catccos-sample-index.json` 与 `catccos-source-manifest.json` 取值。

## 2. Host 关键路径

触发小 shape `device_ms / end2end_ms < 0.5` 或大 shape
`host_gap_ms / end2end_ms > 5%` 时填写。

| component | measured_ms | method | share_of_end2end | classification | evidence |
|---|---:|---|---:|---|---|
| `shmem_window_create/cache/close` | `<...>` | `perf_counter_ns \| ablation` | `<...>` | `<...>` | `<...>` |
| `output_alloc/init` | `<...>` | `perf_counter_ns \| ablation` | `<...>` | `<...>` | `<...>` |
| `partial_c.fill` | `<...>` | `perf_counter_ns \| ablation` | `<...>` | `<...>` | `<...>` |
| `tla_dlpack_wrap` | `<...>` | `perf_counter_ns \| ablation` | `<...>` | `<...>` | `<...>` |
| `synchronize/barrier/launch/return_wait` | `<...>` | `perf_counter_ns \| ablation` | `<...>` | `<...>` | `<...>` |

- 结果字段为 `host_attribution.mode=measured`、`end2end_ms` 和上述 `components[]`。
- 同一 case 优先统一使用 `perf_counter_ns` 或 `ablation`；混用时必须填写
  `host_attribution.method_note`，说明各组件方法和混用原因。不同方法的结果不可直接相加。
- 每项 `share_of_end2end` 按 `measured_ms / end2end_ms` 复算，不要求各组件之和等于 1。

## 3. 无额外轮间屏障的连续压力

| calls | inter_call_barrier | random rank delay | shape switch | window switch/reuse | sentinel / overwrite / OOB | execution path + SHA |
|---:|---|---|---|---|---|---|
| 100 | false | `<true/false>` | `<...>` | `<...>` | `<...>` | `<evidence>` |

执行明细使用 `records[0..calls-1]`，每次保留 shape、window、path、delay rank、second slot、
wrap、window rebuild、exception recovery、sentinel/overwrite/OOB、inter-call barrier 和全部
rank 状态。结果字段为 `communication.stress`；完整字段和拒绝规则见
`catccos-verification-and-profiling.md`。

删除 Kernel 末尾同步、把会合移到 Host 或复用对称窗口时，另填：

| 字段 | 值 / 证据 |
|---|---|
| `barrier_owner` | `production \| runner \| none` |
| production sync counted | `<true/false>` |
| remote completion / consume completion | `<条件与 rank 观察>` |
| tail consume delay / window switch / recovery | `<逐 rank 证据>` |

## 4. 证据绑定

| 项目 | path | sha256 |
|---|---|---|
| definition | `<path>` | `<sha256>` |
| reference | `<path>` | `<sha256>` |
| workload | `<path>` | `<sha256>` |
| solution | `<path>` | `<sha256>` |
| solution bundle | `<sources>` | `<bundle_sha256>` |
| runner | `<path>` | `<sha256>` |
| environment | `<path>` | `<sha256>` |

另保留 seed，以及 `verification` 的 `host_cache`、`output_ownership`、`abi`、`cleanup`、
`layout`、`rank_consistency`、`failure_propagation`、`dynamic_shape`、`capacity`；量化算子
增加 `quant`。完整必需场景、通信指标和 `bytes_model` 以
`catccos-verification-and-profiling.md` 为准。
