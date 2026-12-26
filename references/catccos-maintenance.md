# CATCCOS 通信知识维护合同

本文件供 `catlass-python-knowledge-upgrade` 在升级 CATCCOS 或维护通信知识时读取；沿用其
K0–K5 阶段和产物，不另建升级流程。

## 来源与版本

- 来源 checkout：`https://gitcode.com/cann/catccos`，能力与语义以目标 tag/commit 或已安装
  `ascend-catccos` wheel 为准，文件路径以目标 checkout 为准；两者冲突时记录 review。
- K0 至少确认 `python/tla_dist_dsl/pyproject.toml`、`catccos/tla_dist/__init__.py`、
  `docs/zh/dsl/api.md`、`examples/mega_moe/mega_moe.py` 存在，并记录 `ascend-catccos`、
  SHMEM、CANN 版本范围。
- 每次升级把来源 commit、文件 SHA-256 和目标版本写进
  `references/catccos-source-manifest.json`；样例集合同步到
  `references/catccos-sample-index.json`，二者 commit 必须一致。

## 矩阵与知识归属

- K1/K2 除 API、样例、语义和文档 diff 外，还要覆盖 MegaMoE 的
  `tests/test_mega_moe*.py`、测试函数、policy/host/validation 入口，以及跨 launch 状态、
  ready/Epoch、资源规划、精确检查和混合误差变化。
- K3 将可复用 API、通信模式、MegaMoE 机制、能力矩阵、验证、优化和诊断知识写入
  `knowledge/ops/catlass-dsl/`；样例索引、来源指纹、查询词覆盖和结果合同写入
  `references/catccos-*`。产品 Skill 不保存第二套通信技术知识。
- 维护器更新知识卡后，必须回填验证矩阵或失败反例，并为可由 Gate 拒绝的约束提供工作流
  回归；无法自动门禁的项在升级报告标记 `review`，不能只更新文字。
- 性能失败经验保留硬件/软件版本、shape、world_size、dtype/layout、原始瓶颈、前后测量、
  失败原因、重试条件和证据 SHA；它只适用于已测条件。

## 验证

- `catccos-sample-index.json` 的路径均来自实际解析结果；MegaMoE `tests` 集合等于 checkout
  的完整 `test_mega_moe*.py` 集合。
- `catccos-source-manifest.json` 每个文件摘要与目标 checkout 一致，query vocabulary 无重复
  或冲突别名。
- 协议、容量或数值公式改变时运行知识 lint、Query 索引校验和受影响工作流 pytest；不能只检查
  Markdown 关键词。
- 通信/MegaMoE Gate 回归同时覆盖普通 compute 既有流程、通信类型 `none` 跳过
  optimize/benchmark、Host 控制流、单 rank 故障传播和逐 case 原始证据。

## 交付

升级报告列出 from/to 版本、API/样例/语义 diff、知识卡与 `references/catccos-*` 改动、
manifest/索引 SHA、验证命令与结果、`review` 项和回退条件。样例路径、来源 commit 或查询词
未同步时不得报告完成。
