# CATCCOS 通信工作流知识补丁

> 本补丁仅对 `communication` / `fused_compute_comm` 生效，是 `catlass-python-workflow` 的知识库扩展。
> 原有阶段顺序、产物、`gate.py` 接口与普通 `compute` 行为保持不变；本补丁只补充通信算子的阶段输入与证据要求。
> 对外统一称为 CATLASS Python 算子；CATCCOS 是通信 DSL/库名称，不作为对外语言名称。

## 共享入口与约束

- 通信算子复用 `design → develop → full test #1 → merge → full test #2 → optimize → full test #3 → [benchmark] → finish`，不新增阶段或状态机；通信算子复用本工作流的全部阶段、产物、`gate.py` 和证据模型。
- `DESIGN.md` 用独立行声明唯一 `算子类型：compute | communication | fused_compute_comm`；含 `definition.json.communication` 的工程不得降级为 `compute`。未声明时默认 `compute`。
- 开始前按 `catccos-index.md` 的阅读顺序完整读取知识卡和本目录合同；机器字段与失败判定以 `catccos-verification-and-profiling.md`、`catccos-design-template.md` 与 `catccos-reference-matrix.md` 为准，不在 skills 仓维护第二套副本。
- 阶段门禁继续使用 `gate.py` 的原命令和原有阶段；通信扩展字段及通信结果由 `references/catccos-verification-and-profiling.md` 定义，`gate.py` 只读消费并在通信类型下追加校验。
- 通信类型 `性能要求：none` 时跳过 optimize、benchmark 与 profiling，当前 kernel 全量测试通过后直接 finish；`requested` 时沿用原阶段。普通 `compute` 的行为与阶段不变。
- 技术知识、通信优化候选与失败经验维护在 `knowledge/ops/catlass-dsl/` 的通信卡中；本补丁只做阶段路由和知识桥接。

## 版本与参考源码

- CATLASS Python DSL 基线为 `2.3.0`；通信类型还要确定 `ascend-catccos`（默认 `0.1.0`）及 CANN/SHMEM 版本，并冻结进设计。
- 除按 workflow §6 下载 catlass 归档外，通信类型还需下载 CATCCOS 样例快照到 `.catlass-python/references/catccos/`。使用 `catccos-source-manifest.json` 的 `source_commit` 核对 `DESIGN.md`，并核对 manifest 中每个文件的 SHA-256；GitCode 无法直接按 commit 下载归档时，分支归档只作为传输载体，`gate.py design` 会拒绝缺文件或摘要漂移的本地快照。
- 当前样例归档地址为 `https://raw.gitcode.com/cann/catccos/archive/refs/heads/dsl.zip`；缺少 `python/tla_dist_dsl` 或 `examples/mega_moe/mega_moe.py` 时阻塞。样例选择按 `catccos-index.md`、`catccos-sample-catalog.md` 与 `catccos-sample-index.json` 执行。

## 通信算子扩展

### design 阶段（复用同一设计产物）

仅 `communication` / `fused_compute_comm` 启用。仍输出同一组五件交付物并使用同一个
`gate.py design`；`DESIGN.md` 以唯一独立行声明
`算子类型：compute | communication | fused_compute_comm`（未声明时默认 `compute`）。
通信设计字段、样例路由、拓扑/传输约束和失败判定统一按知识仓
`references/catccos-index.md`、`references/catccos-design-template.md` 与
`references/catccos-verification-and-profiling.md` 执行；`DESIGN.md` 只冻结该合同要求的
通信输入，基础 `templates/DESIGN.md` 和普通 `compute` 设计流程不变。
通信类型在 `性能要求：none` 时跳过 optimize、benchmark 与 profiling，全量测试通过后
finish；`requested` 时沿用原阶段。

### develop 阶段（复用同一开发与 merge 流程）

仅 `communication` / `fused_compute_comm` 启用。通信实现所需的 API、Host/SHMEM、传输同步、
MegaMoE 阶段证据与验证字段统一按知识仓 `references/catccos-index.md` 的阅读顺序和
`references/catccos-verification-and-profiling.md` 合同执行；本补丁只保留阶段路由与
证据入口，不改变普通 compute 的既有流程。通信类型在 `性能要求：none` 时跳过 optimize、
benchmark 与 profiling，当前 kernel 全量测试通过后直接 finish。

### bench 阶段（复用同一 benchmark）

仅 `communication` / `fused_compute_comm` 启用；普通 `compute` 继续按原流程执行。沿用同一
runner、`solution.json`、`workload.jsonl`、`end2end_ms`/`device_ms` 与结果路径，不新增
benchmark 阶段。通信 workload/launch 字段、多 rank 采集、baseline/Host/stress 与 MegaMoE
证据统一按知识仓 `references/catccos-index.md`、`references/catccos-verification-and-profiling.md`
和 `references/catccos-reference-matrix.md` 生成并由同一个 `gate.py benchmark` 校验。
`性能要求：none` 时跳过 benchmark/profiling（通信类型同时跳过 optimize），当前 kernel
全量测试通过后直接 finish；`requested` 时才采集通信性能证据。

### optimize 阶段（复用同一优化轮次）

仅 `communication` / `fused_compute_comm` 启用。通信类型只在 `性能要求：requested` 时进入
optimize；`none` 时不进入本 Skill，跳过 optimize、benchmark 与 profiling，当前 kernel 全量
测试通过后直接 finish。轮次账本、模式 A/B、单轴实验、`kernel-before.py`、fresh profile、adopted/rejected
恢复与 Full Test 复验全部沿用上文，不新增状态机。通信优化候选、证据要求、专项回归和每轮
结果字段统一按知识仓 `references/catccos-index.md` 与
`references/catccos-verification-and-profiling.md` 执行；通信优化经验全部维护在知识仓，
本补丁不保存优化经验正文。

## 门禁与知识维护

- `gate.py` 的阶段命令和普通 `compute` 判定不变；通信类型追加的 `all_ranks_passed`、逐 rank 结果、Host/ABI/生命周期、通信覆盖机制、baseline、字节模型、压力与 MegaMoE 证据字段按 `references/catccos-verification-and-profiling.md` 校验。
- 学习记录、升级与维护分别按 `catccos-learned-entry.md`、`catccos-maintenance.md` 和 `catlass-python-knowledge-upgrade` 沿用原流程；知识卡查询与词表覆盖按 `catccos-query-vocabulary.yaml` 执行。
