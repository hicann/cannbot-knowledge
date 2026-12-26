# CATCCOS 通信算子样例目录

样例来自 [catccos](https://gitcode.com/cann/catccos) 提交
`d6d5197547b518ebb43083ef16a979e89341448e`。机器可读清单见
[catccos-sample-index.json](catccos-sample-index.json)。工作流下载后的根目录固定为
`<workspace>/.catlass-python/references/catccos/`。本文件是精选与选择指南，不是完整路径表；
下面只列重点路由和常用变体，完整机器清单以 `catccos-sample-index.json` 为准，允许索引中存在
未逐字出现在本表的样例。

## 1. 选择原则

先按“通信模式 → 是否融合计算 → 硬件/DSL → 数据类型 → 传输后端”筛选，再比较阶段序列、数据流、
分核与同步方式。不要只按算子名选样例：

- 目标接口是 Python `@tla.kernel`＋`catccos.tla_dist` 时，只把 `python/tla_dist_dsl/` 作为可执行
  基线；`examples/` 下的 C++ 模板用于理解通信数据流和 tiling，不得伪写成 Python API。
- Python DSL 当前面向 Ascend 950PR / 950DT；Atlas A2/A3 算子只能沿 C++ 样例实现，除非目标
  环境已证明支持 Python DSL。
- 纯搬运或集合通信没有 MMAD，不套用 Cube 骨架门禁；通算融合仍要分别说明计算段与通信段。
- 需要跨机 RDMA 时同时覆盖单机 UDMA / MTE 与跨机路径；只跑通单机不等于 RDMA 正确。
- 用到远端读取、原子累加、epilogue 或特殊布局时，选择覆盖该机制的辅助样例。

## 2. Python DSL 可执行样例

### 2.1 `matmul_reduce_scatter.py`

- 路径：`python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py`
- 模式：各 rank 计算本地矩阵积，再跨 rank 累加并按行分片到目标 rank。
- 结构：
  - `_MmadBuffers` / `_MmadFlags`：AIC 的 L1/L0A/L0B 双缓冲和 L0C 累加器；
  - `_CommBuffers` / `_CommFlags`：AIV 通信 UB 双缓冲与事件；
  - `block_mmad` / `block_comm`：一个计算块与一个通信块；
  - `mmad_swizzle` / `comm_swizzle`：对齐生产与消费任务；
  - `matmul_reduce_scatter`：AIC/AIV 融合入口；
  - `dump_tlair`、`run`：离线 IR 与双卡入口。
- 关键约束：FP32 原子 `AtomicMode.ADD` 前目的 buffer 已初始化；各 rank 同步顺序一致；覆盖 MTE、
  UDMA、RDMA 实际路径。
- 同精度对标入口：
  `python/tla_dist_dsl/examples/fusion_ops/matmul_reduce_scatter.py --dtype-a bf16 --dtype-b bf16 --dtype-c f32`。
- 适用：MatMul→ReduceScatter、通算重叠、rank-shift swizzle。

### 2.2 `quant_matmul_alltoall.py`

- 入口：`python/tla_dist_dsl/examples/fusion_ops/quant_matmul_alltoall.py`
- 核心 kernel：`python/tla_dist_dsl/examples/common/dgemm/kernel/quant_matmul_alltoall.py`
- 辅助模块：
  - `python/tla_dist_dsl/examples/common/comm/block/alltoall_swizzle.py`：远端优先、跨来源轮转、self 最后；
  - `python/tla_dist_dsl/examples/common/comm/block/hierarchical_copy.py`：peer window 与分层搬运；
  - `python/tla_dist_dsl/examples/common/comm/tile/hierarchical_ready.py`：Ready epoch 发布/等待；
  - `python/tla_dist_dsl/examples/common/comm/tile/remote_copy.py`：MTE/UDMA/RDMA PUT 与 `quiet`。
- 模式：每 rank 计算 `A @ B`，沿 N 轴切成 `P` 份；本地份直写输出，其他份经两个交替 TX 槽发往
  目标 rank；接收 rank 按来源 rank 拼出 `(P×M, N/P)`。
- 可复用机制：
  - 每轮最多 `128 × comm_interval` 行，槽复用完才释放；
  - 每 peer 的 QP0 由固定 AIV 驱动，data 写完后发 Ready；
  - RDMA 在同一有序 QP0 上先 data 后 Ready；UDMA 先 `quiet` 再 Ready；
  - 接收端等待所有非本 rank 来源的 epoch；
  - 本机 MTE 走配对 AIV tile copy，分层路径按 peer PUT；
  - 支持 BF16、MXFP8、MXFP4，对应不同 K tile 与 scale。

### 2.3 `mega_moe/`

- 入口：`python/tla_dist_dsl/examples/mega_moe/mega_moe.py`
- 模块地图：
  - `prepare.py`：Pack、Route、Count/Prefix、计数器重置；
  - `dispatch.py`：按来源 rank 取 token，写 data/scales/metadata 并发布 tile ready；
  - `communication.py`：AIV1 优先级调度 Dispatch、激活量化、GMM2 通知与 Combine；
  - `compute.py` / `gmm.py`：AIC 与 AIV0 重放 wave，A8W4 MX GMM；
  - `weight_prologue.py`：FP4 路由权重按 `1/64` 展开为 FP8 并写入 L1；
  - `activation.py`：SwiGLU、E8M0/MXFP8 量化、ready 发布；
  - `combine.py`：按 metadata 回传专家输出；
  - `unpermute.py`：FP32 加权归并 top-k 与共享专家，最后舍入 BF16；
  - `shared_experts.py`：本地 A8W8 共享专家；
  - `schedule.py` / `policy.py`：wave 预算、专家切片与 tile 归属；
  - `protocol.py` / `events.py`：跨 rank 握手、事件组、退避；
  - `layouts.py`：host/kernel 共用布局；
  - `host/`：权重打包、工作区、编译启动、benchmark；
  - `validation/`：独立 CPU 参考与逐阶段校验。
- 完整算法、同步、资源与验证契约见知识仓
  `knowledge/ops/catlass-dsl/guides/operator_playbooks/moe/mega_moe.md`。
- 机制提取、迁移生成和优化验收任务见
  `knowledge/ops/catlass-dsl/guides/mega_moe_capability_matrix.md`。

## 3. C++ 通信融合样例

路径相对 catccos 根目录。C++ 样例只用于理解通信语义、tiling 和 overlap；生成 Python DSL 时必须
映射到 `catlass.tla` 与 `catccos.tla_dist` 的真实接口。

### 3.1 MatMul + 集合通信（Atlas A2 / A3）

| 路径 | 通信 | 关键机制 |
| --- | --- | --- |
| `examples/matmul_allreduce` | AllReduce | MatMul 与 AllReduce overlap |
| `examples/allgather_matmul` | AllGather | 先汇聚 A 再计算 |
| `examples/matmul_reduce_scatter` | ReduceScatter | 本地结果分块归约 |
| `examples/allgather_matmul_with_gather_result` | AllGather | 保留完整 gathered A |
| `examples/allgather_matmul_remote_read` | AllGather | 直接远端读取，减少整块本地汇聚 |
| `examples/allgather_matmul_rdma` | AllGather | RDMA write，受 `RDMA_TRANSPORT` 控制 |
| `examples/allgather_matmul_shallow_fusion` | AllGather | 浅融合基线 |
| `examples/matmul_allreduce_shallow_fusion` | AllReduce | 浅融合基线 |
| `examples/matmul_reduce_scatter_shallow_fusion` | ReduceScatter | 浅融合基线 |
| `examples/allgather_matmul_optional_backend/allgather_matmul_shmem` | AllGather | SHMEM 后端 |
| `examples/allgather_matmul_optional_backend/allgather_matmul_hccl` | AllGather | HCCL 后端 |

### 3.2 量化融合（Atlas A2 / A3）

| 路径 | 通信 | 数据类型 / 机制 |
| --- | --- | --- |
| `examples/allgather_matmul_dequant` | AllGather | INT8→FP16 dequant，含 padding 变体 |
| `examples/allgather_matmul_dequant_bias` | AllGather | dequant + bias |
| `examples/matmul_dequant_reduce_scatter_write` | ReduceScatter | dequant + ReduceScatter write |
| `examples/allgather_matmul_w4a4` | AllGather | W4A4 |

### 3.3 MoE / GroupedMatMul + AllToAllV（Atlas A2 / A3）

| 路径 | 通信 | 关键机制 |
| --- | --- | --- |
| `examples/grouped_matmul_alltoallv` | AllToAllV | GMM→AllToAllV |
| `examples/grouped_matmul_alltoallv_tla` | AllToAllV | TLA 变体 |
| `examples/alltoallv_grouped_matmul` | AllToAllV | AllToAllV→GMM |
| `examples/alltoallv_gmm_v2` | AllToAllV | GMM v2 |
| `examples/dispatch_gmm` | AllToAllV | MoE dispatch→GMM |
| `examples/dispatch_gmm_swiglu` | AllToAllV | dispatch→GMM→SwiGLU |
| `examples/dispatch_gmm_dequant_swiglu` | AllToAllV | dispatch→dequant→SwiGLU |
| `examples/gmm_alltoallv_v2` | AllToAllV | GMM→AllToAllV |
| `examples/dispatch_ffn_combine` | AllToAllV | 完整 dispatch→FFN→combine |
| `examples/grouped_matmul_alltoallv_small_m` | AllToAllV | small-M 特化 |

`examples/aux_ops/` 是 routing、token unpermute 等组合算子组件，不是完整通信入口。

### 3.4 Ascend 950 通用融合、MX 与纯通信

| 类别 | 路径 |
| --- | --- |
| AllGather / ReduceScatter / AllToAll | `examples/ascend950_allgather_matmul`、`examples/ascend950_matmul_reduce_scatter`、`examples/ascend950_alltoall_matmul`、`examples/ascend950_matmul_alltoall` |
| AllToAllV + GroupedMatMul | `examples/ascend950_grouped_matmul_alltoallv`、`examples/ascend950_alltoallv_grouped_matmul` |
| UDMA | `examples/ascend950_allgather_matmul_udma`、`examples/ascend950_matmul_reduce_scatter_udma` |
| Dispatch / Combine | `examples/ascend950_dispatch_ffn_combine`、`examples/ascend950_dispatch` |
| Hierarchical | `examples/ascend950_hierarchical_alltoall` |
| MX-FP8 | `examples/ascend950_fp8_mx_allgather_matmul`、`examples/ascend950_fp8_mx_grouped_matmul_alltoallv`、`examples/ascend950_fp8_mx_alltoallv_grouped_matmul`、`examples/ascend950_mxfp8_matmul_alltoall`、`examples/ascend950_mxfp8_matmul_reduce_scatter` |
| MX-FP4 | `examples/ascend950_fp4_mx_allgather_matmul`、`examples/ascend950_fp4_mx_grouped_matmul_alltoallv`、`examples/ascend950_fp4_mx_alltoallv_grouped_matmul`、`examples/ascend950_fp4_mx_matmul_reduce_scatter` |
| Split-K / URMA | `examples/ascend950_mxfp8_alltoall_matmul_split_k_urma` |
| 纯通信 + 量化 | `examples/ascend950_quant_allgather`、`examples/ascend950_quant_alltoall`、`examples/ascend950_mx_quant_allgather` |
| QuantMatmul + AllToAll | `examples/ascend950_quant_matmul_alltoall` |

## 4. 样例阅读检查表

选择样例后记录：

1. 入口、Launch 维度和 AIC/AIV 分工；
2. 输入、输出、权重、workspace 的 shape/dtype/layout，哪些是 SHMEM 对称窗口；
3. 通信语义：发送者、接收者、消息顺序、按 peer 还是按 tile；
4. 传输选择：MTE / UDMA / RDMA、QP、UB scratch、事件 ID；
5. 同步协议：队列完成、远端 ready、集合 barrier、epoch / 信号复用；
6. 任务映射：swizzle、wave、双缓冲、尾块；
7. 精度路径：累加 dtype、量化、舍入、共享专家归并；
8. 验证入口：单/双/多机测试、边界 shape、重复 launch、哨兵；
9. 运行时限制：硬件、CANN、SHMEM、QP、消息大小、workspace；
10. 知识来源 commit；源码漂移时更新静态知识。
