---
type: Concept
title: "Tensor、layout 与本地内存"
description: "Tensor 视图、layout 标签、地址空间及 C310 本地内存容量的源码约束。"
tags: [task.implementation, topic.memory, topic.programming_model]
status: stable
sources:
- resource: https://gitcode.com/cann/catlass/blob/599d727990147bcfe8ebacc7ef01c849acc389d5/python/tla_dsl/catlass/address_space.py
- resource: https://gitcode.com/cann/catlass/blob/599d727990147bcfe8ebacc7ef01c849acc389d5/python/tla_dsl/catlass/base_dsl/arch.py
- resource: https://gitcode.com/cann/catlass/blob/599d727990147bcfe8ebacc7ef01c849acc389d5/python/tla_dsl/catlass/tla/tensor.py
- resource: https://gitcode.com/cann/catlass/blob/599d727990147bcfe8ebacc7ef01c849acc389d5/python/tla_dsl/catlass/core_api.py
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/launcher.py
  role: implementation
- resource: https://gitcode.com/cann/catccos/blob/d6d5197547b518ebb43083ef16a979e89341448e/python/tla_dist_dsl/examples/mega_moe/host/workspace.py
  role: implementation
created_at: '2026-08-10T00:00:00Z'
updated_at: '2026-12-24T07:15:18Z'
platforms: ['950']
verified:
- {by: "process:catlass-dsl-source-audit", at: '2026-08-10T00:00:00Z'}
- {by: "process:catlass-dsl-source-audit", at: '2026-08-29T00:00:00Z'}
---
# Tensor、layout 与本地内存


## 接口与概念

`Tensor` 同时携带 shape、dtype、origin shape、coord、stride 与 layout tag；
`tile_view` 创建子视图，`make_tensor_like` 让本地 tensor 复用已有视图的逻辑
描述。[^tensor]

指针地址空间是 `generic`、`gm`、`l1`、`l0a`、`l0b`、`l0c`、`ub`。[^address]
C310 源码容量表给出 L1/cbuf 512 KiB、L0A 64 KiB、L0B 64 KiB、
L0C 256 KiB、UB 248 KiB。[^arch]

公共查询是 `tla.arch.get_capacity_in_bytes(tla.AddressSpace.<scope>)`；参数必须是
`AddressSpace.l1/l0a/l0b/l0c/ub`，`gm`/`generic` 会被拒绝。该函数在 Host
直接返回 Python int，在 kernel 内于 trace 期折叠为编译期常量。[^arch][^core]

## 用法

### Tensor 可用信息

kernel 参数和 `tile_view` 返回的 tensor 提供 `shape`、`dtype`、`ptr`、
`addrspace`、`layout_tag` 等结构信息；UB tensor 在 `tla.vec.func` 中使用：

```python
values = ub_tile.load(params=None)
ub_tile.store(values, params=None, mask=None)
offset_ptr = ub_tile.ptr + 8  # 按元素偏移，不是按 byte 偏移
```

`load(params=None)` 返回 `VectorSSA`；使用 `MaskLoadParams` 时返回 `MaskSSA`。
`store(value, params=None, *, mask=None)` 支持 vector predicate store。两者只接受
UB tensor，并且必须位于 `tla.vec.func`。[^tensor]

### Layout 构造

```python
row = tla.make_layout(
    tla.make_shape(rows, cols),
    tla.make_stride(cols, 1),
)
column = tla.make_layout(
    tla.make_shape(rows, cols),
    tla.make_stride(1, rows),
)
gm = tla.make_tensor(mem.ptr, row, tla.make_coord(0, 0))
tile = tla.tile_view(gm, tla.make_shape(16, 32), tla.make_coord(tile_m, tile_n))

ptr = tla.allocate(16 * 32, tla.Float32, tla.AddressSpace.ub, 256)
ub = tla.make_tensor_like(ptr, tile, tla.arch.RowMajor)
```

## 代码模式

### 地址空间与容量

| 地址空间 | C310 容量 | 常见用途 |
| --- | ---: | --- |
| `gm` | 外部设备内存 | kernel 输入输出 |
| `l1` | 512 KiB | Cube 输入 staging |
| `l0a` | 64 KiB | MMAD A operand |
| `l0b` | 64 KiB | MMAD B operand |
| `l0c` | 256 KiB | MMAD accumulator |
| `ub` | 248 KiB | Vector 数据与中间结果 |

容量按物理驻留量计算：

```text
tile_bytes = product(physical_shape) * dtype_bytes
resident_bytes =
    tile_bytes * buffer_count
    + temporary_tensor_bytes
    + alignment_and_layout_padding
```

例如三个 `float32[16, 32]` UB tensor 各占 2,048 bytes，共 6,144 bytes；
双缓冲则为 12,288 bytes。`allocate(shape, dtype, mem_scope, byte_alignment)`
要求 shape 完全静态，内部记录的 `size_bytes` 是元素数乘 dtype bytes。[^tensor]

Packed Cube layout 使用 `tla.arch.zN`、`nZ`、`zZ`、`nN`、`zNUnAlign` 或
`L0Clayout`；不能使用逻辑 M/N/K 元素数替代其物理占用核算。

### 非连续输入、动态 Shape 与多卡容量

Host wrapper 的“标准路径”与“快速启动路径”必须对同一输入布局给出一致结果。标准路径执行
`contiguous()` 不能成为快速路径跳过布局检查的理由；快速路径若直接使用原始地址，必须先证明
stride/shape/storage offset 与连续布局一致，否则必须拒绝或回退标准路径。

必须验证的输入布局（标准路径与快速路径都测）：

| 布局 | 构造 | 检查点 |
| --- | --- | --- |
| 连续 | `contiguous` | 基准 |
| 间隔切片 | 带 stride 的 slice | leading dimension/stride |
| 转置 | `transpose(0, 1)` | storage 共享但逻辑 layout 变化 |
| Storage Offset | 非零 storage offset | 实际地址偏移 |
| Padding | padded leading dimension | 每行间隙 |
| 不同 LD | 不同 leading dimension | stride 与 tensor size |

动态 Shape 必须按实现真实的 tile、chunk、block、缓冲槽数和动态分桶推导边界，至少覆盖每个维度
的 `N-1 / N / N+1`（例如 63/64/65、2047/2048/2049、32767/32768/32769、
262143/262144/262145、2097151/2097152/2097153），并把推导依据与测试结果写入
`verification.dynamic_shape`。多卡资源规划还要对每个目标 world size 核算最大 Shape 所需的
SHMEM heap、对称窗口、临时 workspace、输入/输出显存与多阶段流水空间，结果写入
`verification.capacity`；单卡能跑不代表 4 卡/8 卡能跑。

若快速启动路径直接读取原始 Tensor 地址而未校验上述条件，逻辑间隔可能被当作连续数据读取并
表现为稳定错位；实际结果必须以目标设备上的独立 oracle 为准。多卡容量也必须按目标
world size、shape、dtype 与 layout 重新核算；若超过平台容量，应在 launch 前拒绝或改变布局，
不能由单卡通过推导。相关专项验证口径见
[多 rank 验证与性能采集](../guides/multi_rank_validation_and_profiling.md)。

## 约束

- AIV 使用 `aiv.c310`，AIC/Cube 使用 `aic.c310`。[^arch]
- L0A/L0B/L0C 分别服务 MMAD 操作数与累加结果，不能当作任意通用缓存。
- coord、stride 与 layout 必须描述同一物理存储，否则逻辑 shape 正确也会读错。
- `make_tensor_like` 的 `dst_dtype` 已 deprecated；通过 typed pointer 指定 dtype。
- `allocate` 不接受 `generic` 或 `gm`，alignment 必须是正整数。
- 公共 layout 名严格为 `tla.arch.RowMajor` / `tla.arch.ColumnMajor`；不要使用旧式
  `row_major` / `column_major`。

## 失败表现

- `expected on-chip AddressSpace`：把 `gm/generic` 传给 `allocate`。
- `load/store ... expected addrspace ub`：在 L1/L0/GM tensor 上调用 vector
  register load/store。
- `expected tla.make_layout`：把普通 tuple 当 layout 传入。
- layout/stride 不一致更常表现为结果稳定错位，而不是立即异常。

## 验证方法

静态核对 `get_localmem_capacity_bytes`，对 tensor dump TLAIR，并以非对称 shape
和非默认 layout 构造正确性 oracle。本文未在设备上验证容量边界。

[^address]: <https://gitcode.com/cann/catlass/blob/599d727990147bcfe8ebacc7ef01c849acc389d5/python/tla_dsl/catlass/address_space.py> 固定提交中的 `AddressSpace` 枚举。
[^arch]: <https://gitcode.com/cann/catlass/blob/599d727990147bcfe8ebacc7ef01c849acc389d5/python/tla_dsl/catlass/base_dsl/arch.py> 固定提交中的 C310 target 与 `LOCALMEM_CAPACITY_BYTES`。
[^tensor]: <https://gitcode.com/cann/catlass/blob/599d727990147bcfe8ebacc7ef01c849acc389d5/python/tla_dsl/catlass/tla/tensor.py> 固定提交中的 tensor 类型与视图实现。
[^core]: <https://gitcode.com/cann/catlass/blob/599d727990147bcfe8ebacc7ef01c849acc389d5/python/tla_dsl/catlass/core_api.py> 固定提交中的公共 layout token 与 `arch.get_capacity_in_bytes` 参数检查。
