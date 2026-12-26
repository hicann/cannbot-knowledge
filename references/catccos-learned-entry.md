# CATCCOS 通信 learned 准入扩展

本文件补充 `catlass-python-knowledge` 的 `learned-entry-standards.md` 和 `learned-entry.md`；普通
compute 仍按原标准和模板。项目通信实测仍写入 `.catlass-python/knowledge/learned/`。

## 追加字段

在原有 learned 字段之外，通信算子条目追加：

- `world_size`、`topology`、`transport`、`qp`；
- `message_bytes`；
- `ascend_catccos_version`、`shmem_version`。

单 rank 结论不得标成多 rank 或跨机结论；不同 transport、拓扑或版本下的结果必须分别记录适用
条件，不得写成通用结论。

## 证据要求

- 通信正确性 evidence 必须覆盖声明中的全部 rank、transport、拓扑和复用 launch；只测 rank 0、
  只有 CPU 参考或只有单机 MTE 时不得写成多 rank/RDMA 已通过。
- 通信性能 evidence 另保留每轮最慢 rank、rank 分布、计时边界、有效带宽和 profiler artifact。
- evidence、最终 kernel 的 64 位小写 `kernel_sha256` 和结论状态仍遵守原 learned 标准。

## 模板叠加

在 `learned-entry.md` 的 frontmatter 中追加：

```yaml
world_size: <world_size>
topology: <single-node | multi-node ...>
transport: <mte | udma | rdma | shmem | hccl ...>
qp: <qp 或 N/A>
message_bytes: <bytes>
ascend_catccos_version: <version>
shmem_version: <version>
```

在正文“适用条件”下追加：

```text
- 通信扩展（非通信算子填 `N/A`）：world size `<...>`，拓扑 `<...>`，transport `<...>`，
  QP `<...>`，消息大小 `<...>`，`ascend-catccos` `<...>`，SHMEM `<...>`
```
