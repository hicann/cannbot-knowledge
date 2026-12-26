---
type: Guide
title: "MegaMoE 知识迁移与优化能力矩阵"
description: "CATCCOS MegaMoE 四阶段能力、M01–M26 专项迁移/优化验证用例与最低证据矩阵。"
tags: [task.design, task.testing, task.optimization, topic.mixture_of_experts, topic.data_movement.communication.collective_communication]
status: stable
sources:
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/README.md
  role: primary
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/mega_moe.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/protocol.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/checks.py
  role: evidence
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/validation/reference.py
  role: evidence
created_at: '2026-12-22T08:32:07Z'
updated_at: '2026-12-22T08:32:07Z'
platforms: ['950']
verified:
- {by: "process:catccos-source-audit", at: '2026-12-22T08:32:07Z'}
---
# MegaMoE 知识迁移与优化能力矩阵

本文件用于判断 MegaMoE 知识与生成能力是否已从“能描述机制”推进到“能组合、迁移并优化类似算子”。
它是能力评测矩阵，不是独立工作流或新门禁；配套的 CATLASS Python 工作流仍使用
`DESIGN.md`、`solution.json`、`ITERATIONS.md`、`evidence/` 和统一 `gate.py`。

相关技术卡：[MegaMoE 单 MIX 通算融合算子](operator_playbooks/moe/mega_moe.md)、
[多 rank 通信正确性验证与性能采集](multi_rank_validation_and_profiling.md)、
[MegaMoE 调度与资源调优](../optimizations/megamoe_scheduling_and_resource_tuning.md)。

## 1. 四阶段能力

| 阶段 | 目标 | 通过标准 |
|---|---|---|
| 机制提取 | 把通信、同步、计算和资源规划拆成可独立验证的算子 | 有独立 reference 和逐阶段 oracle；隐藏官方完整实现后仍能解释数据与同步 |
| 组合迁移 | 按新需求重新组合机制 | 能删除不适用能力（如 FP4/MX），保留语义依赖；新 shape 下容量账与调度可复算 |
| 独立优化 | 从 profile 找瓶颈并做单轴消融 | 保留正确性基线，按 fresh profile 提交单轴候选，有配对计时与证据 |
| 知识回流 | 把新边界写成可复用经验 | 记录适用拓扑、shape、dtype、资源约束、失败样本和版本，不外推到未测场景 |

## 2. 专项能力用例

每项任务都必须用现有通信工作流完成；最后一列给出该任务“真正完成”的最低证据，不能用
“生成了代码”或“CPU reference 通过”代替。

| ID | 独立任务 | 验证能力 | 最低证据 |
|---|---|---|---|
| M01 | 带 epoch 的 Route Count | 发布顺序、回绕、旧槽拒绝 | 计数/epoch 编码、连续 launch 和哨兵测试 |
| M02 | Count + Prefix + Clip | 前缀和、空专家、`max_output` 裁剪 | 精确结构比较与边界用例 |
| M03 | Decode Dispatch | 小 batch 定位和按来源搬运 | `B<=256` 数据/scale/metadata 逐位对比 |
| M04 | Prefill Dispatch | PE 配额、空 worker、尾块 | `B>256` 多 rank 调度与负载分布证据 |
| M05 | Combine + Unpermute | 回传所有权、加权归并、±0 | 设备输入独立重算和精确比较 |
| M06 | FP4→FP8 权重展开 | 量化布局、guard、容量 | 字节级布局测试与 L1 预算账 |
| M07 | SwiGLU + MXFP8 Quant | Vector 融合、特殊 E8M0 | BF16 容差加 MX 数据/scale 逐位检查 |
| M08 | A8W4 GroupedMatMul | Cube 计算与权重槽流水 | 阶段 GMM 容差、L1 ready/free 证据 |
| M09 | Shared Expert GMM | 本地 token 路径与独立完成计数 | 与路由路径隔离测试、最终归并精确检查 |
| M10 | 动态 Wave 调度 | M256 分组、游标和轮转 | 对照 `default_m_groups_per_wave` 的边界表 |
| M11 | Dispatch + GMM1 | 通信计算 overlap | tile ready 正确性与配对 profiling |
| M12 | GMM2 + Combine | 生产者数量与反向释放 | `gmm2_ready`、未 ready 让出、回传逐位检查 |
| M13 | 简化 BF16 MegaMoE | 脱离官方量化实现的知识迁移 | 新 reference、单 MIX 或明确多 kernel 基线、全链路多 rank 证据 |
| M14 | 改 TopK/专家数/隐藏维 | 动态 shape 与资源重算 | 新旧资源账、容量检查、边界/裁剪用例 |
| M15 | 完整 A8W4 MegaMoE | 多阶段系统生成 | 全部阶段校验、连续 launch、异常清理 |
| M16 | 严重专家负载不均衡 | 调度公平性与空任务 | skewed 分布、最慢 rank 与负载证据 |
| M17 | Decode 小 Token | 延迟优化 | B=1..256 的调度选择和单轴配对结果 |
| M18 | Prefill 大 Token | 吞吐与驻留平衡 | B>=512、GMM2 lag 影响和内存占用证据 |
| M19 | 改变 UB/L1 预算 | 自适应分块/回退 | 规划函数或等价推导、容量不足时的明确拒绝/缩小方案 |
| M20 | 消融 Wave Budget / GMM2 Lag | 瓶颈判断而非调参猜测 | 修改前预测、fresh profile、单轴候选、measured adopted/rejected |
| M21 | 连续多轮动态 Shape | 重规划与旧状态隔离 | 每轮切换 shape/layout，保留窗口按协议推进，非保留槽重算并清哨兵 |
| M22 | Rank 局部延迟与异常 | 超时、清理与无伪通过 | 单 rank 延迟/失败时记录全部 rank 状态，释放窗口并禁止写 passed |
| M23 | Epoch 回绕与 Bank 高频复用 | 长时稳定与防覆盖 | 跨多轮和回绕边界连续运行，验证双 bank 不覆盖未读信号 |
| M24 | 非标准维度与非对齐布局 | 尾块、对齐与回退 | 非标准 hidden/topk/shape 触发明确尾块、行路径回退或拒绝，不静默越界 |
| M25 | 隐藏完整官方实现后重新生成 | 独立组合与迁移 | 仅提供 DSL/基础样例/契约知识，重新生成 BF16 MoE 并改变参数再验证 |
| M26 | 未知瓶颈自主诊断 | 优化判断而非固定调参 | 给定正确但低效实现，从 profile 定位问题、单轴消融并接受/拒绝候选 |

## 3. 判定纪律

1. **机制任务先独立**：M01–M10 优先隐藏完整 MegaMoE 入口，只提供对应 CATCCOS 模块、DSL API
   和语义说明，避免整文件复制掩盖迁移能力。
2. **迁移任务允许参考模式，不允许冒充独立实现**：M13–M15 可以阅读官方设计，但 `reference.py`
   必须独立表达数学语义，candidate 不得调用完整 MegaMoE 替代实现。
3. **优化任务从通过的正确性基线开始**：M16–M20 任一改动先跑 focused，再跑全部必要多 rank
   case；失败候选不得采集性能或进入 best。
4. **资源与同步是一等证据**：只通过最终数值，不足以证明 ready 粒度、双 bank、尾块、裁剪槽和
   异常释放正确；必须保留 stage oracle、sentinel 和生命周期表。
5. **区分已验证与待验证**：没有 NPU、`torch_npu`、`ascend-catccos` 或 SHMEM 环境时，静态
   oracle/规划函数可以执行，但必须写 `blocked` / `not_run`，不得写成设备通过。
6. **知识矩阵不等于能力结论**：M01–M26 的存在只说明测试设计已完成。没有独立生成工程、冻结
   源码/参考哈希、多 rank 结果和优化账本时，状态必须保持“待实测”。

## 4. 与统一工作流的关系

- 每个 Mxx 任务仍先执行 `catlass-python-design`，再按自然阶段决定
  `structural_verdict` 与 `merge_required`；
- 原生单 MIX MegaMoE 的复现和局部改造保持单 kernel，不为满足流程而拆分；
- 新的 BF16 MegaMoE 或跨阶段算子在自然划分为多 kernel 且用户要求单 kernel 时，仍走原有
  `develop → full test #1 → merge → full test #2`；
- 优化只沿用现有 `catlass-python-optimize` 轮次表，不增加第二套性能状态机。
