# CATCCOS 通信算子样例与工作流桥接入口

本文件是现有 `catlass-python-knowledge` 的通信算子扩展入口，复用同一套知识查询、查询词归一化、
证据分层和 learned 入库流程。可复用技术知识已经归入 `cannbot-knowledge` 的
`knowledge/ops/catlass-dsl/`；本文件只保留工作流使用的样例选择和门禁桥接信息。来源由
[CATCCOS 算子样例仓](https://gitcode.com/cann/catccos) 固定提交中的源码、测试和文档提炼。
本文件的快速表是精选路由，`catccos-sample-catalog.md` 是精选说明；完整路径清单以
`catccos-sample-index.json` 为准，未逐字列出的样例变体也算已登记。

## 唯一权威与修改入口

- `references/catccos-*` 的唯一修改入口是本知识仓；`cannbot-skills` 的工作流入口与
  `catlass-python-workflow/scripts/gate.py` 只通过 `CANNBOT_KNOWLEDGE_ROOT` 只读消费，
  阶段 Skill 的通信扩展由 `catccos-workflow-patch.md` 提供；不得在 skills 仓复制这些模板、
  清单或证据合同。skills 仓回归测试同时断言不存在
  `catccos-*` 平行副本。
- 技术知识与合同分工固定为：可复用 API、通信模式、MegaMoE 机制、优化与诊断知识维护在
  `knowledge/ops/catlass-dsl/`；样例路由、来源指纹、查询词覆盖、设计/验证/性能模板和结果
  合同维护在本目录，只承载工作流桥接与机器字段，不重复技术正文。
- 跨仓校验机制：`gate.py design` 读取 `catccos-source-manifest.json` 与
  `catccos-sample-index.json`，要求二者 `source_commit` 一致且与 `DESIGN.md` 的
  `样例仓提交` 相同；本地 `.catlass-python/references/catccos/` 存在时逐文件核对 manifest
  的路径与 SHA-256，缺文件或摘要不一致直接失败。
- `catccos-source-manifest.json` 的 `workflow_contract_snapshot` 固定尚未合入 skills PR 的
  临时文件摘要；skills PR 合入后改为正式固定提交链接，不在 skills 仓保存本目录副本。

## 来源基线

- 仓库：`https://gitcode.com/cann/catccos`
- 固定提交：`d6d5197547b518ebb43083ef16a979e89341448e`
- 提交时间：`2026-12-16T10:30:57+08:00`
- Python 包：`ascend-catccos 0.1.0`，导入路径 `catccos.tla_dist`
- Python DSL 设备范围：Ascend 950PR / 950DT
- 关键依赖：`ascend-catlass`、`cann-shmem==1.9.0.post20261214`

工作流下载样例仓后，固定路径为 `<workspace>/.catlass-python/references/catccos/`。知识条目只
陈述该提交可直接证明的事实；性能表是特定环境、版本和形状下的实测记录，不得外推。当前源码与
静态条目不一致时，以固定源码为准，并通过现有 `catlass-python-knowledge-upgrade` 流程更新。

## 何时读取

当 `DESIGN.md` 的 `算子类型` 为 `communication` 或 `fused_compute_comm`，或用户任务涉及
SHMEM、`tla_dist`、AllGather/AllReduce/ReduceScatter/AllToAll(V)、MoE Dispatch/Combine、
MegaMoE、多 rank 同步和通信性能时，先读本入口。

## 阅读顺序

0. [catccos-workflow-patch.md](catccos-workflow-patch.md)：通信阶段扩展、样例下载与门禁输入要求；仅在 `communication` / `fused_compute_comm` 时叠加。
1. 技术知识先读 `knowledge/ops/catlass-dsl/`：
   - `knowledge/ops/catlass-dsl/apis/tla_dist.md`：`tla_dist` API、Host SHMEM 与编译契约；
   - `knowledge/ops/catlass-dsl/concepts/multi_rank_communication_synchronization.md`：完成、ready、
     会合、barrier 与跨轮状态；
   - `knowledge/ops/catlass-dsl/guides/multi_rank_communication_patterns.md`：点对点、集合通信、
     AllToAll 和融合模式；
   - `knowledge/ops/catlass-dsl/guides/operator_playbooks/moe/mega_moe.md`：MegaMoE 单 MIX 全链路；
   - `knowledge/ops/catlass-dsl/guides/mega_moe_capability_matrix.md`：四阶段能力、M01–M26 迁移与
     优化验证矩阵；
   - `knowledge/ops/catlass-dsl/optimizations/megamoe_scheduling_and_resource_tuning.md`：调度和资源
     候选；
   - `knowledge/ops/catlass-dsl/guides/multi_rank_validation_and_profiling.md`：正确性矩阵与性能口径；
   - `knowledge/ops/catlass-dsl/runbooks/runtime/multi_rank_communication_hang_and_residue.md`：卡死、
     残留和跨机诊断。
2. [catccos-sample-catalog.md](catccos-sample-catalog.md)：按通信模式和硬件筛样例；
   [catccos-sample-index.json](catccos-sample-index.json) 是机器可读索引。
3. [catccos-verification-and-profiling.md](catccos-verification-and-profiling.md)：工作流结果的
   机器可读字段、哈希绑定和复用协议约束。
4. [catccos-query-vocabulary.yaml](catccos-query-vocabulary.yaml)：追加到
   `catlass-python-knowledge` 基础检索词之上的通信算子族与别名覆盖。
5. [catccos-learned-entry.md](catccos-learned-entry.md)：项目 learned 的通信字段、证据和
   模板叠加要求。
6. [catccos-source-manifest.json](catccos-source-manifest.json)：固定提交和主要来源文件 SHA-256。

上述外部知识卡若尚未随已安装的 `cannbot-knowledge` 发布，属于可恢复的知识缺口：不要停止
通信任务或退化成凭记忆实现，改读本目录的桥接规则、`catccos-verification-and-profiling.md`
以及 `.catlass-python/references/catccos/` 固定提交的 `docs/zh/dsl/`、
`python/tla_dist_dsl/` 和 `examples/mega_moe/` 源码与测试，并把缺口和采用的回退来源写入
`DESIGN.md` 与 `ITERATIONS.md`。

## 快速判断

表中 `apis/`、`concepts/`、`guides/`、`optimizations/`、`runbooks/` 路径相对
`knowledge/ops/catlass-dsl/`；`catccos-*` 文件相对本目录。

| 用户需求 | 先读 | 首要样例（相对 `.catlass-python/references/catccos/`） |
| --- | --- | --- |
| 点对点标量 / 连续搬运 | `apis/tla_dist.md`、`guides/multi_rank_communication_patterns.md` | `python/tla_dist_dsl/examples/common/comm/tile/remote_copy.py` |
| AllGather + Matmul | `guides/multi_rank_communication_patterns.md` | `examples/allgather_matmul/`、`examples/allgather_matmul_remote_read/` |
| Matmul + ReduceScatter / AllReduce | `guides/multi_rank_communication_patterns.md` | `python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py` |
| QuantMatmul + AllToAll | `guides/multi_rank_communication_patterns.md` | `python/tla_dist_dsl/examples/fusion_ops/quant_matmul_alltoall.py` |
| MoE Dispatch / FFN / Combine | `guides/multi_rank_communication_patterns.md`、`guides/operator_playbooks/moe/mega_moe.md` | `python/tla_dist_dsl/examples/mega_moe/` |
| MegaMoE 机制迁移 / 独立优化 | `guides/operator_playbooks/moe/mega_moe.md`、`guides/mega_moe_capability_matrix.md` | `python/tla_dist_dsl/examples/mega_moe/` |
| 同步死锁、数据未就绪、复用覆盖 | `concepts/multi_rank_communication_synchronization.md`、`runbooks/runtime/multi_rank_communication_hang_and_residue.md` | `mega_moe/protocol.py`、`docs/zh/dsl/synchronization.md` |
| 带宽、p50 / p95、最慢 rank | `guides/multi_rank_validation_and_profiling.md` | `python/tla_dist_dsl/examples/mega_moe/host/benchmark.py` |

## 与现有 CATLASS Python 工作流的复用关系

- **产物不变**：仍使用 `DESIGN.md`、`reference.py`、`definition.json`、`workload.jsonl`、
  `workload_dev.jsonl`、`solution.json`、`ITERATIONS.md` 和 `evidence/`。
- **类型绑定**：`DESIGN.md` 的 `算子类型` 必须唯一；`definition.json` 含 `communication` 时，
  不能缺失类型或降级为 `compute` 绕过通信门禁。
- **阶段不变**：仍按 design → develop → full test → merge（条件）→ optimize → benchmark（条件）
  → finish 推进，由同一个 `gate.py` 校验。
- **知识查询入口不变**：仍由 `catlass-python-knowledge` 发起；先读外部 CATLASS 知识索引，通信任务
  再读本入口。检索词在 `catlass-python-knowledge` Skill 的基础词表上叠加本目录的
  `catccos-query-vocabulary.yaml`。
- **样例仓并列**：计算样例位于 `.catlass-python/references/catlass/`，通信样例位于
  `.catlass-python/references/catccos/`；通算融合同时使用两者。
- **项目经验入口不变**：仍写入 `<project>/.catlass-python/knowledge/learned/`，并遵守现有
  `learned-entry-standards.md`；通信字段、证据和模板叠加按本目录 `catccos-learned-entry.md`
  追加。

## 约束提醒

- CATCCOS `tla_dist` API 在 CATLASS Python 通信算子中只适用于 AIV 或 MIX kernel 的 AIV 侧；调用域错误会在前端 lowering
  阶段报错。
- 所有跨 rank 读写 buffer 必须来自同序、同 shape、同 dtype 的 SHMEM 对称分配；普通本地 GM/UB
  不能作为远端目标。
- `put_nbi` / `get_nbi` 返回不代表数据完成。必须在对应 `(pe, qp_idx)` 完成后发布 ready。
- `sync` 只保证参与者会合，不等待任意通信队列；等待后端完成用 `barrier` 或先逐队列 `quiet`。
- 当前 CATLASS Python 使用的 CATCCOS 通信样例面向 Ascend 950；Atlas A2/A3 通信融合样例是 C++ 模板路径，不能
  直接写成 Python DSL 能力。
