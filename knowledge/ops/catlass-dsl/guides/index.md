# guides

- [CATCCOS 多 rank 通信与通算融合模式](multi_rank_communication_patterns.md)：点对点搬运、AllGather/ReduceScatter/AllToAll 融合、MoE Dispatch/Combine 与单 launch 静态审查。
- [多 rank 通信正确性验证与性能采集](multi_rank_validation_and_profiling.md)：按静态、编译、单 rank、目标拓扑和复用分层验证，并规范性能对标、Host 归因、混合误差与最慢 rank 口径。
- [MegaMoE 知识迁移与优化能力矩阵](mega_moe_capability_matrix.md)：四阶段能力、M01–M26 专项迁移/优化验证用例与最低证据。
- [operator playbooks](operator_playbooks/index.md)：按算子家族组织的实现任务知识卡，共 40 张，分布在 7 个子目录（convolution、flash attention、linear attention、matmul、moe、sparse attention、vector）。
- [profiling](profiling/index.md)：共 5 张知识卡（如 msOpProf 上板采集与 CATLASS 调用流程、msOpProf CSV 指标解读与瓶颈归因、msOpProf Simulator 仿真采集与指令级分析 等）。
- [implementation patterns](implementation_patterns/index.md)：共 14 张知识卡（如 bf16 ties-to-even 舍入仿真、广播加载与 SIMT 收尾、容量反推 tiling 等）。
