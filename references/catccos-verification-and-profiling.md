# CATCCOS 通信结果与 MegaMoE 证据契约

本文件只描述 `catlass-python-workflow/scripts/gate.py` 消费的通信结果和 MegaMoE 机器可读证据。
多 rank 正确性矩阵、阶段 oracle 设计、混合误差公式和 profiling 口径属于可复用领域知识，已迁入
`cannbot-knowledge`：

- `knowledge/ops/catlass-dsl/guides/multi_rank_validation_and_profiling.md`；
- `knowledge/ops/catlass-dsl/concepts/multi_rank_communication_synchronization.md`；
- `knowledge/ops/catlass-dsl/runbooks/runtime/multi_rank_communication_hang_and_residue.md`。

## 1. 通用通信结果

Full Test 和 Benchmark 结果必须包含顶层 `status: "passed"`、`solution.source_sha256` 和
`communication` 对象。`communication` 必须记录：

- `world_size`、`topology`、`transport`、`ranks`、`all_ranks_passed`；
- 每个 rank 的状态、可选 `correctness.status` 和 `exit_code`；
- 多配置 workload 的 `cases` 必须精确覆盖每个
  `(uuid, world_size, topology, transport)`；
- `repeat_requested`、`repeat_completed`、`failed_iterations`、`sentinel_passed`；
- `reuse_protocol`、`epoch_reset_applicable`、`state_keys_preserved` 和 `reuse_validation`。

协议约束：

| `reuse_protocol` | 必填语义 |
| --- | --- |
| `stateless` | `epoch_reset_applicable=false`；不得伪填 `epoch_reset_passed=true` |
| `epoch` / `counter` | `epoch_reset_applicable=true`、`epoch_reset_passed=true` |
| `preserved` | `epoch_reset_applicable=false`；非空 `state_keys_preserved`；`reuse_validation` 证明 `state_retained/state_progressed/layout_reinitialized` |

`definition.json.communication.reuse_protocol` 与 `state_keys_preserved` 是冻结契约。MegaMoE 固定
为 `preserved` 和 `["route_counts", "rank_sync"]`；结果顶层、cases、Full Test 与 Benchmark 必须
使用同一协议签名。

`solution.spec.launch` 登记 `world_sizes`、`transports`、`symmetric_windows`；如声明多拓扑，只允许
标准 `topologies` 列表，`extra_topology`、`topology_details` 等冲突字段直接判失败。

结果还必须包含 `verification`：`host_cache`、`output_ownership`、`abi`、`cleanup`、`layout`、
`rank_consistency`、`failure_propagation`、`dynamic_shape`、`capacity`。Host 集合调用不得由本地
cache/window-ready/artifact/编译缓存命中决定；`failure_propagation` 必须包含
`single_rank_config_change`、`single_rank_epoch_change`、`single_rank_duplicate_id`、
`cold_start_single_rank_invalid_id`、`single_rank_compile_cache_miss`，每场景逐 rank 记录
`decision/collective_calls/barrier_calls/launch_calls/terminated`，各 rank 的 decision 与调用
次数必须一致且无挂死。

### 1.1 证据绑定与专项验证

每个通信完整结果 JSON 的 `evidence_binding` 至少绑定：

- definition、reference、workload、solution、runner、environment 的路径与 SHA-256；
- `solution.bundle_sha256`，覆盖全部 `solution.sources` 辅助源码；
- seed。

任一输入、参考、Runner、环境、solution 或辅助源码变化，都必须使旧 Full Test、Benchmark 和
优化结果失效并重新运行。优化轮次使用冻结的 `workload_dev.jsonl`；其摘要还须在 DESIGN 中登记
并进入轮次绑定。

`verification` 至少包含 `host_cache`、`output_ownership`、`abi`、`cleanup`、`layout`、
`rank_consistency`、`failure_propagation`、`dynamic_shape`、`capacity`；量化算子再包含
`quant`。对应场景至少覆盖：

| 域 | 必须覆盖的验证 |
| --- | --- |
| `host_cache` | `same_shape`、`shape_switch`、`close_reinit`、`alloc_failure_recovery`、`process_group_invalid` |
| `output_ownership` | 默认独立返回；`tensor`、`clone`、`detach`、`detach_slice` 历史结果均保留 |
| `abi` | 字段顺序、Descriptor 偏移、Shape/Stride、dtype、标量、Runtime/编译器版本、Kernel 签名 |
| `cleanup` | SHMEM 创建后 TLA 包装失败、换窗失败、编译失败和 Close 均逆序释放 |
| `layout` | contiguous、slice、transpose、storage_offset、padding、different_ld；标准与快速路径均 0 错 |
| `rank_consistency` | 每个 world size 的全部 rank 集合/barrier 次数、block 数与缓存代次一致 |
| `failure_propagation` | 编译、分配、非法输入、启动和提前退出均通知全部 rank，并完成单 rank 故障矩阵 |
| `dynamic_shape` | 由真实 tile/chunk/block/槽位推导的 `N-1/N/N+1` |
| `capacity` | 每个目标 world size 均满足 `required_bytes <= available_bytes` |
| `quant` | 量化/编码、Data、Scale、Index 的独立 Golden 与逐字节传输 |

快速启动或 `fast_path` 缓存若存在，cache key 至少绑定 `device_id`、`rank`、`world_size`、
`process_group_generation`、`workspace_generation`、`kernel_sha256`、`runtime_version` 和
`abi_version`。Close、换窗失败、分配失败恢复和进程组失效后不得复用旧地址。输出 Tensor
默认返回独立 Storage，不得依赖 Python 引用计数；显式复用必须声明 `alias_contract`，且
`detach` / `detach+slice` 不得覆盖历史结果。

Host 集合调用不得由本地 cache/window-ready/artifact/编译缓存命中决定；先执行 rank 对称的
状态与错误交换，再由全部 rank 一致 launch 或统一失败退出。完整的泛化验证与 Host 归因方法见
`knowledge/ops/catlass-dsl/guides/multi_rank_validation_and_profiling.md`。

### 1.2 性能对标基线

通信类型声明性能要求且存在对标实现时，结果和 `ITERATIONS.md` 至少可追溯以下四类基线；机器
门禁最低要求一条 `correctness_only` 和一条性能基线：

| `baseline_id` | 类型 | 作用 | `comparison_kind` |
| --- | --- | --- | --- |
| `golden` | 独立 Golden | 数值正确性；不得 import candidate | `correctness_only` |
| `generated-v0` | 原始生成版本 | 衡量本轮优化收益；保存初始 kernel SHA 与源码 | `direct \| cross_config_reference` |
| `official-python-dsl` | 官方同精度 Python DSL | 衡量与官方 DSL 的差距 | `direct \| cross_config_reference` |
| `official-cpp` | 官方 C++ 高性能实现 | 衡量与高性能实现的差距 | `direct \| cross_config_reference` |

官方 Python DSL 与 C++ 基线的样例路径和 `source_commit` 必须固定到
`references/catccos-source-manifest.json`，并与 `references/catccos-sample-index.json` 一致。
无等价实现时允许记录 `not_applicable` 和具体原因，但最低性能基线仍须成立。

每条基线记录物理设备及可见卡映射、`world_size/topology/transport`、输入 dtype、累加/输出
dtype、`partial_dtype/communication_dtype/reduction_dtype`、算法融合与重叠策略、计时范围、
warmup、trials、结果路径和 `comparison_kind`。直接对照必须同时匹配：

- 当前定义的目标设备、world size、topology 与 transport；
- 输入、输出、累加路径，以及 partial、通信和归约 dtype；
- DESIGN 声明的算法与融合/重叠方式；
- 完整 `run()` 或等价预分配 launch + 同步计时范围；
- warmup 与 trials。

任一条件不同只能写 `cross_config_reference`，不得归因成 Python 调度或实现质量差异。每条
`result_path` 指向非空 JSON 且显式 `status=passed`，递归不得含 failed。性能基线结果需包含可
复算的 `performance.candidate` 与 `performance.reference`：样本含 `mean_ms`、`all_ms` 和逐
rank `rank_times_ms`，样本数等于 trials、rank 数等于 world size；只有 `min_us`、
`statistic=min` 或缺少逐次样本的结果无效。纯正确性 Golden 只要求非空且 passed。

### 1.3 Host 关键路径实测

触发小 shape `device_ms / end2end_ms < 0.5` 或大 shape
`host_gap_ms / end2end_ms > 5%` 时，通信类型结果必须提供 `host_attribution`：
触发后 `host_attribution.mode=measured` 为必填。

```json
{
  "host_attribution": {
    "mode": "measured",
    "end2end_ms": 0.12,
    "components": [
      {
        "name": "partial_c.fill",
        "measured_ms": 0.03,
        "method": "perf_counter_ns",
        "share_of_end2end": 0.25,
        "classification": "removable"
      }
    ],
    "method_note": "<仅混用方法时填写>"
  }
}
```

组件至少覆盖 SHMEM 窗口创建/缓存查找/销毁、输出分配与初始化、`partial_c.fill`、
TLA/DLPack、`torch.npu.synchronize()`、`dist.barrier()`、kernel launch/enqueue 和返回前完成
等待。异步命令必须在明确同步边界内计量。每项 `method` 只取 `perf_counter_ns` 或
`ablation`，`share_of_end2end` 按 `measured_ms / end2end_ms` 复算；同一 case 优先统一方法，
混用时 `method_note` 必填并说明各组件方法与混用原因。混用口径不可直接相加或用于解释总和，
`end2end_ms - device_ms` 只作量级校验。

无法取得 profiling 时，通信结果还必须保留结构化 `profiling_unavailable`：至少两次重采失败
的退出码、原因和 artifact 绑定，以及非空降级方案；只写一行“profiling 不可用”不能通过。

### 1.4 连续压力与 barrier 归属

通信算子除常规 repeat 外，必须执行至少 100 次连续 `run()` 调用。测试 runner 不得在调用之间
额外插入跨 rank `synchronize()` 或 `barrier()`；算子入口自身的必要同步保留并计入正式计时。
压力必须包括随机 rank 延迟、shape 交替、对称窗口切换/复用、独立哨兵、越界写保护和上一轮
输出覆盖检查。

`communication.stress` 记录 `status`、`calls`、`inter_call_barrier`、机制 flags 和
`execution.path/sha256`。执行文件必须含 `calls >= 100`，`records` 精确覆盖 `0..calls-1`；
每条记录保留 shape、window、path、delay rank、second slot、wrap、window rebuild、异常恢复、
sentinel/overwrite/OOB、inter-call barrier 以及全部 rank 状态。rank 状态至少包含
`meta_ok/meta_bounds_ok/sentinel_ok/overwrite_ok/route_counts_ok/count_ok/bad_elements/`
`matched_ratio/rank_sync_count/expected_count`。Gate 从逐次记录复算顶层 flags 和机制覆盖，
只写调用次数或布尔摘要不能通过。

删除 Kernel 末尾同步、把会合移到 Host、复用对称窗口或修改 barrier 时，还必须记录：

- `barrier_owner`：`production`、`runner` 或 `none`；
- 生产接口必需同步是否计入正式计时；
- 各 rank 尾轮消费延迟、远端完成条件和消费完成条件；
- 换窗、异常恢复以及不插入轮间 barrier 的连续调用结果。

Runner 补的 barrier 只能形成常规 repeat 证据，不能证明生产接口的连续调用安全。

若常规 runner 在每次调用后统一补 `post-call` 的 `synchronize(); barrier()`，只能另存为常规
repeat 证据；不能替代正式 `run()` 的连续压力证据。

### 1.6 优化轮次与源码快照

通信优化轮次沿用统一 `Performance Rounds`，并额外满足：

- 每轮保存修改前 `kernel-before.py` 与采纳后的 `kernel-after.py`，SHA 链必须可复算；
- 模式 B 的 `early_stop` 必须写实测 `skeleton_ratio_evidence` JSON，纯通信不得用 GEMM
  skeleton 规则跳过轮次；
- 每轮的 baseline、Before/After、通信指标和正确性证据绑定同一冻结 `workload_dev.jsonl`；
- rejected/failed 轮次保留证据但不更新 best；当前 best 必须能由当前 kernel、后续 Full Test
  或 `kernel-after.py` 快照证实。
- 通算融合至少拆录 GEMM-only、Communication-only、Reduce-only、串行 Compute+Communication、
  Full Pipeline 五组；同一 Round 含多个独立改动时必须拆 `R3.1/R3.2/...` 子实验或拆轮，
  不能把组合结果冒充单轴收益。Host 与连续压力记录使用 `catccos-reference-matrix.md`。
- 存在 Shape 自适应调度/阈值时，必须保留可复算的 `shape_adaptive_evidence`：候选阈值及推导、
  阈值前/等/后与交叉组合、RPC/world_size/尾块/有无 bias、训练 shape 与未参与选参的留出 shape、
  相对最优合法候选耗时差；不得把未附实验产物的常量写成通用阈值。

### 1.5 通信指标与字节模型

性能结果中的 `communication.metrics` 至少记录 `rank_max_ms` 的 mean/p50/p95、
`logical_payload_bytes`、`remote_bytes_per_rank`、`effective_GBps`、`peak_GBps`、
`utilization`、transport、world size、`peak_source` 和 `bytes_model`。指标必须为有限数值，
`p95_ms >= p50_ms`，`utilization` 为 `0..1` 比例，并与
`effective_GBps / peak_GBps` 一致；`effective_GBps` 与
`remote_bytes_per_rank / (rank_max_ms.mean_ms × 1e6)` 一致，允许同一舍入误差。

`bytes_model.kind` 只接受：

| 算子 | `remote_bytes_per_rank` |
| --- | --- |
| `all_gather` | `logical_payload_bytes × (world_size - 1)` |
| `reduce_scatter` | `logical_payload_bytes × (world_size - 1) / world_size` |
| `custom` | 必须提供 `formula` 与 `basis` |

`peak_source` 必须说明声明 transport 对应的实测链路/MTE 带宽及测量范围；HBM 平台峰值不能
充作 MTE/SHMEM/RDMA 通信利用率分母。多 case 时每个 case 自带 `metrics`；单 case 的顶层
metrics 必须与 case 一致，多 case 顶层 metrics 可为主指标，各 case 按自身配置复算。

## 2. MegaMoE 专项证据

`definition.json.operator_profile.family="mega_moe"` 时，Full Test 和 Benchmark 必须提供顶层
`mega_moe` 对象。`stage_oracle`、`exact_checks`、`final_output`、`bad_ratio` 和
`max_mixed_error` 不得散落在结果顶层或 `communication` 中。
`solution.spec.mega_moe.stages` 必须逐项从真实 `@tla.kernel` 可达，并与 `stage_oracle`、
`case_evidence` 的阶段集合和顺序一致；只写静态阶段表或用汇总脚本硬编码 passed 不算证据。

```json
{
  "mega_moe": {
    "status": "passed",
    "solution_sha256": "<current kernel>",
    "definition_sha256": "<definition.json>",
    "reference_sha256": "<reference.py>",
    "workload_sha256": "<workload.jsonl>",
    "checker": {
      "path": "tools/check_mega_moe.py",
      "sha256": "<checker>"
    },
    "device_run": {
      "path": "evidence/device-run.json",
      "sha256": "<raw run>"
    },
    "case_evidence": [
      {
        "uuid": "case-1",
        "path": "evidence/fulltest_cases/case-1.json",
        "sha256": "<raw case JSON>"
      }
    ],
    "stage_oracle": {
      "dispatch": {
        "status": "passed",
        "mode": "exact",
        "oracle": "tools/check_mega_moe.py::check_dispatch",
        "cases": 2,
        "compared": 2,
        "mismatches": 0,
        "max_abs_error": 0.0,
        "input_sha256": "<input>",
        "output_sha256": "<output>",
        "reference_sha256": "<reference>"
      },
      "gmm1": {
        "status": "passed",
        "mode": "numeric",
        "oracle": "tools/check_mega_moe.py::check_gmm1",
        "cases": 2,
        "compared": 2,
        "mismatches": 0,
        "max_abs_error": 0.001,
        "input_sha256": "<input>",
        "output_sha256": "<output>",
        "reference_sha256": "<reference>",
        "atol": 0.5,
        "rtol": 0.016
      }
    },
    "exact_checks": {
      "signed_zero": {
        "status": "passed",
        "mode": "exact",
        "oracle": "tools/check_mega_moe.py::check_exact",
        "cases": 2,
        "compared": 2,
        "mismatches": 0,
        "max_abs_error": 0.0,
        "input_sha256": "<input>",
        "output_sha256": "<output>",
        "reference_sha256": "<reference>"
      }
    },
    "checker_selftest": {
      "status": "passed",
      "fault_injections": [
        {"stage": "dispatch", "fault": "flip_one_byte",
         "detected": true, "checker_exit_code": 1}
      ],
      "clean_controls": [
        {"stage": "dispatch", "detected": false, "checker_exit_code": 0}
      ]
    },
    "epoch_validation": {
      "status": "passed",
      "initial_epochs_tested": [128, 129, 255],
      "initial_epoch": 129,
      "launch_count": 129,
      "handshakes_per_launch": 2,
      "same_layout": true,
      "layout_generation": "g0",
      "wrap_slow_rank": true,
      "wrap_empty_expert": true,
      "layout_change_reinitialized": true,
      "additional_initial_epochs": {
        "128": {"status": "passed", "launch_count": 129},
        "255": {"status": "passed", "launch_count": 129}
      },
      "records": [
        {"launch": 0, "status": "passed", "epoch": 129,
         "shape": "2x64x32", "window": "slot0", "layout_generation": "g0",
         "observed_persistent_count": 2, "expected_persistent_count": 2,
         "route_counts_epoch_ok": true, "meta_ok": true,
         "bad_ratio": 0.0, "max_mixed_error": 0.0,
         "route_counts_sha256": "<route>",
         "rank_observations": [
           {"rank": 0, "status": "passed", "observed_persistent_count": 2,
            "max_mixed_error": 0.0}
         ],
         "handshakes": [
           {"count": 0, "bank": 0, "persistent_count": 1, "epoch": 129},
           {"count": 1, "bank": 1, "persistent_count": 2, "epoch": 130}
         ]}
      ]
    },
    "production_equivalence": {
      "status": "passed",
      "debug_intermediates": false,
      "stage_chain_equivalent": true,
      "layout_equivalent": true,
      "comparison_cases": 2,
      "comparison_case_ids": ["case-1", "case-2"]
    },
    "final_output": {
      "status": "passed",
      "finite": true,
      "threshold": 0.01,
      "total_elements": 1024,
      "bad_elements": 0,
      "bad_ratio": 0.0,
      "max_bad_ratio": 0.05,
      "max_mixed_error": 0.008,
      "max_mixed_error_limit": 0.1
    }
  }
}
```

### 阶段与模式

必需阶段由 `definition.json.operator_profile.variant/features` 推导：

- 公共：`pack`、`route`、`count_prefix`、`dispatch`、`gmm1`、`activation`、`gmm2`、
  `combine`、`unpermute`；
- `a8w4` 追加：`weight_dequant`、`quant`；
- `features.shared_expert=true` 追加：`shared_expert`；
- BF16 变体不要求 MX/FP4 专属阶段。

机器证据还必须证明阶段调用图可达性：从 `run`/launcher 到真实 `@tla.kernel` 的路径必须覆盖
全部阶段，可达子图同时包含 `tla_dist` 通信和 MMAD/GMM/MatMul 计算；只定义 `stage_*`
但 kernel 不调用不能算生成成功。

`gmm1`、`gmm2`、`activation`、`shared_expert` 使用 `mode=numeric`，容差不得超过领域知识规定的
上限；其余阶段使用 `mode=exact`。每个 `oracle` 必须写成
`<python-path>::<top-level-function>`，由 Gate 在当前工作区解析。

公共精确检查必须包含 `signed_zero`、`sentinel`、`combine_transfer`、`unpermute_output`；
`mx_quant=true` 时还必须包含 `mx_data`、`mx_scale`、`weight_layout`。所有 exact check 的
`status` 必须为 `passed`。每个阶段/精确检查还必须写 `compared >= cases`、`mismatches=0`、
数值 `max_abs_error`，以及 input/output/reference 三个 64 位 SHA；`cases` 不得超过
`device_run` 实际覆盖的用例总数。`reference.py::run` 和 oracle 函数必须包含真实计算/比较逻辑，
不能原样返回输入或只 `return True/False`。

`checker_selftest` 必须为每个必需阶段和精确检查提供两类结果：故障注入（`detected=true`、
`checker_exit_code` 非零，并写明 `fault`）与干净对照（`detected=false`、
`checker_exit_code=0`）。只更新 checker 文件 SHA 不足以证明检查器能发现错误。

### 最终混合误差

`final_output.threshold` 固定为 `0.01`，`max_bad_ratio <= 0.05`，
`max_mixed_error_limit <= 0.1`；实际 `bad_ratio` 和 `max_mixed_error` 必须在各自上限内且数值
有限。必须同时提供 `total_elements`、`bad_elements`，由 Gate 复算
`bad_ratio=bad_elements/total_elements`；`max_mixed_error > threshold` 时 `bad_elements` 必须
非零，`max_mixed_error <= threshold` 时 `bad_elements` 必须为 0，不能出现两者互相矛盾的记录。
公式定义与分阶段解释见知识仓的
`knowledge/ops/catlass-dsl/guides/multi_rank_validation_and_profiling.md`。

### Device-run 绑定

`device_run` 指向独立 JSON，顶层至少包含：

```json
{
  "status": "passed",
  "solution_sha256": "<current kernel>",
  "reference_sha256": "<reference.py>",
  "workload_sha256": "<workload.jsonl>",
  "definition_sha256": "<definition.json>",
  "checker_sha256": "<checker>",
  "runs": [
    {
      "uuid": "case-1",
      "world_size": 2,
      "topology": "single-node",
      "transport": "mte",
      "status": "passed",
      "all_ranks_passed": true,
      "ranks": [{"rank": 0, "status": "passed"}],
      "iterations": 2,
      "cases": 2
    }
  ]
}
```

Gate 会重算当前 solution/definition/reference/workload/checker/device-run 文件 SHA，枚举
`runs` 精确覆盖 workload 配置并检查全部 rank 和重复次数。`runs[].cases` 必须是正整数且不超过
`iterations × workload 配置数`；同一 `(uuid, world_size, topology, transport)` 重复出现会
FAIL。`reference.py` 必须独立表达 Torch 数学语义，不得 import candidate、`catlass` 或
`catccos`；其 `run` 不能只原样返回输入。

### 逐 case 原始证据与 Host 控制流

`mega_moe.case_evidence` 必须逐 case 绑定原始运行 JSON，数量等于 `device_run` 总 `cases`；原始
case 至少包含 `status/uuid/world_size/topology/transport/repeat/ranks/all_stage_passed`、
`iteration_rank_rows`（逐行 `status/finite/meta_ok/stage_passed/matched_ratio/max_abs_error/
max_mixed_error/bad_elements/total_elements`）、`solution_sha256`、`stage_stats/stage_hashes`、
`correctness` 与 `final_output`。Gate 会复算原始 case 的阶段统计、逐 rank 求和、单 case 坏元素
比例/最大误差及源码 SHA；汇总脚本必须从原始 case 推导状态，不能 hardcode
`status/finite/reuse_validation` 等字段，也不能以 `max(0, NaN)` 静默吞掉非有限误差。

Host 集合调用（`all_gather_object`、`broadcast_object_list`、`barrier` 等）必须由 rank 对称
协议决定，不能先看本地 cache/window-ready/artifact/编译缓存命中再决定是否调用。通用
`failure_propagation` 的五个单 rank 故障矩阵与逐 rank `decision/collective/launch/terminated`
约束见 §1；MegaMoE 必须提供同一矩阵并证明所有 rank 决策与调用次数一致、无挂死。

### Epoch 回绕与双 Bank

MegaMoE 每次 launch 执行两次跨 rank 握手。`epoch_validation` 必须覆盖初始 epoch
`0x80/0x81/0xFF`、129 次同布局连续 launch、`handshakes_per_launch=2`，并逐条记录
`launch/epoch/shape/window/layout_generation/handshakes[count,bank,persistent_count,epoch]`、
`observed/expected_persistent_count`、`route_counts_epoch_ok`、`meta_ok`、逐 rank 观察及
`additional_initial_epochs` 中 0x80/0xFF 的 129 次记录。Gate 按
`128 | ((initial_epoch-128+2*launch) & 127)` 复算每个 epoch，要求同布局期间 shape/window 不变、
handshake count 连续、`persistent_count` 与 epoch 递增、bank 相邻交替、持久计数与逐 rank 观察
一致，并覆盖回绕时慢 rank、空专家与 layout 切换重建。

### 生产路径与调试路径等价

`production_equivalence` 必须 `status=passed`、`debug_intermediates=false`、
`stage_chain_equivalent=true`、`layout_equivalent=true`，并写正数 `comparison_cases` 与非空
`comparison_case_ids`，且这些 ID 必须指向 `case_evidence` 中的真实 case。生产 Full Test/Benchmark
不能使用打开调试中间量的路径；功能调试路径必须与生产布局/阶段链等价。只写计数或空列表不能
证明逐 case 对比。

### 资源推导与 MegaMoE 边界

`definition.json.operator_profile.resource_plan` 必须含 `derivation`：`shape`（B/H/I/E/topk）、
`tile`（m/n/k）、`formula` 和五级存储的 `min_bytes/rationale`。每级 `min_bytes` 不得低于
1 KiB，容量和申报峰值不得低于该值；只写 1 字节占位缓冲会 FAIL。

结果 `verification.mega_moe_boundaries` 必须覆盖：Decode/Prefill 255/256/257、GMM2 Lag
511/512/513、M256 255/256/257、GMM K 127/128/129、Hidden 63/64/65、Intermediate
127/128/129、TopK（含 1、典型值、专家总数、越界值）、Shared Expert 0/1/8/9、Capacity、
Epoch 63/64/65、max_output 和 balanced/random/skewed/empty 分布。量化 MegaMoE 的
`verification.quant.stages` 必须分别包含 Data、Scale、Index 的逐字节传输，不能用 Index 代替
Scale，并保留 `mx_data`、`mx_scale`、`weight_layout` 精确检查。

## 3. 合并证据与旧结果迁移

- Full Test 必须产出一个覆盖完整 `workload.jsonl` 的合并 JSON；逐 scale 结果只能用于诊断；
- Benchmark 配置必须已在当前 kernel 的 Full Test 中通过；
- Full Test 与 Benchmark 的 `reuse_protocol/state_keys_preserved` 必须一致；
- 旧 runner 缺少复用字段或 MegaMoE 顶层证据时，必须升级 runner 并真实重跑，不能向结果手工补
  `passed` 字段。
