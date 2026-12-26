# Ascend C 算子优化经验

## 实验类型

- [受控代码扰动](controlled_code_perturbation/index.md)：通过受控改动代码并比较性能变化沉淀的 180 张知识卡。
- [进化策略实验](evolution_strategies/index.md)：AscendC 算子性能进化优化沉淀的 186 张策略卡（按算子族分组索引）+ 166 条进化运行期发现（X 系列）。
- [MoE Shape 选择](moe_shape_selection/index.md)：MoE 算子 shape/负载参数与性能关系的实测知识卡。
- [MoE 跨卡 dispatch](moe_cross_rank_dispatch/index.md)：专家并行下跨卡 token 分发路径的优化经验，含不适用边界的 1 张知识卡。

- [moe fused small batch](moe_fused_small_batch/index.md)：共 1 张知识卡（A 的有效搬运行高 ~191 行的反解模型已【撤回】；仍成立的是实测 aic_mte1 显著超出 A+B 的朴素字节预测，且缺口随 m 增大）。

- [小批量 decode 固定开销削减](small_batch_decode_fixed_overhead/index.md)：小批量 decode 形态下 Cube+Vector 混合 kernel 缩减 launch 规模、单轮 K 驻留 L1 的实测经验，1 张知识卡（mhc_pre_sinkhorn，Ascend 910B3，两个 decode 样例时延 -33.5%、-36.6%）。
- [SIMT 写穿 → AIV MTE 大块写重写](simt_write_to_mte/index.md)：写出段由 SIMT 逐元素 asc_stwt 写 GM 主导时，改写为 AIV MTE 大块写（片上转置 + chunk 级三级软件流水 + DataCopyPad），950 上同核数 A/B：写带宽约 1.7–2×、写出段 solo 约 −25%、端到端约 −17%。
- [fp16 中转反量化链](fp16_pivot_dequant/index.md)：目标 bf16 的 8bit 反量化链（int8 → ×scale → bf16）整链停在 fp16 域、末端用 950 硬件 `Cast<bfloat16_t, half>` 一步写回，1 张知识卡（同核数 A/B 约 2.0×，msprof 设备侧，950 64-AIV 档、T≈1e4；含三档回退与 arch22 白名单缺项边界）。
