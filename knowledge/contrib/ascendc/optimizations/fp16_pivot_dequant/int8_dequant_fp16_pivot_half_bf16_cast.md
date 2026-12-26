---
type: Optimization
title: "8bit 反量化链中间态降 fp16：int8→half + half 域乘 scale + fp16→bf16 硬件直转（950 专属通路）"
description: "目标输出 bf16 的 8bit 反量化链（int8 → ×scale → bf16）整链停在 fp16 域：Cast int8→half、Mul<half> 乘 per-channel scale（mask 上限 128）、末端 Cast half→bf16 一步写回；省掉 fp32 中间态（4B→2B/元素，UB 读写减半）并把乘法吞吐翻倍。bf16↔half 直转对仅存在于 950（arch35）Cast 白名单（asc-devkit dav_3510 impl cast_round_all 含 Tuple<bfloat16_t, half>；dav_c220 白名单无此组合），arch22 必须退回 h→f→bf16 三段。缺直转 ≠ 全 fp32：C 档（末尾补一趟升精度 Cast）保住 Mul<half>，严格优于全 fp32 的 B 档。同核数 A/B（msprof 设备侧，950 64-AIV 档，T≈1e4、numHeads=2、headDim=128）约 2.0×（8–32 核各档均约 2.0×；单核约 1.02×，收益随核数放大）；UB 融合消 GM 往返仅小步增益——反量化逐元素链上指令数才是主项。附 arch35 禁 Cast<float,int8_t>（运行时垃圾值）、BinaryRepeatParams 步长可表示+对齐、repeatTimes ≤255 分批等失效边界。"
tags: [task.optimization, topic.compute.elementwise.type_conversion, topic.compute.quantization, topic.precision]
status: stable
platforms: ["950"]
created_at: "2026-12-24T16:00:00Z"
updated_at: "2026-12-25T09:34:28Z"
sources:
  - resource: https://gitcode.com/cann/asc-devkit/blob/639b2b5c1031188107d23d785d52b935f1b4f13b/impl/basic_api/dav_3510/kernel_operator_vec_vconv_impl.h
    role: primary
  - resource: https://gitcode.com/cann/asc-devkit/blob/639b2b5c1031188107d23d785d52b935f1b4f13b/impl/basic_api/dav_c220/kernel_operator_vec_vconv_impl.h
    role: constraint
  - resource: https://gitcode.com/cann/asc-devkit/blob/639b2b5c1031188107d23d785d52b935f1b4f13b/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/type_conversion/Cast.md
    role: constraint
  - resource: https://gitcode.com/cann/asc-devkit/blob/639b2b5c1031188107d23d785d52b935f1b4f13b/docs/zh/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Mul.md
    role: constraint
---

# 8bit 反量化链中间态降 fp16：int8→half + half 域乘 scale + fp16→bf16 硬件直转（950 专属通路）

## 1. 触发信号（性能问题模式）

- **链路形态**：目标输出 bf16 的 8bit 反量化链 `int8 → Cast → Mul(×scale) → Cast → bf16`，链内两跳以上 Cast + 一次乘法；典型场景如 KV cache gather+dequant 融合算子（`GatherPaKvCache` 形态，int8 Key 页取回后反量化）、权重反量化。
- **trace 特征**：`vcvt_s2f` / `vcvt_f2f` + `vec_mul` + `vcvt_f2f` 多于两段串行，且每个 chunk 都完整走一遍；VEC 泳道被转换与乘法占满，`aiv_vec_ratio` 偏高但「有效算术」只有一次乘。
- **最灵敏的信号：同一算子里两路 dtype 不对称。** 一条路径走多段 Cast + `Mul`、另一条路径走单条 anti-quant 融合指令（`AscendAntiQuant` / `AscendAntiQuantV2`，fp8 解码 + 反量化一步完成）时，前者每元素要多次过 VEC、后者一步到位，慢路成为整体瓶颈。优先把慢路压到与快路相当的指令数，收益通常最大。
- **前提**：目标输出 dtype 为 bf16；精度标准允许 fp16 中间（fp16 rtol/atol 2⁻⁹）；scale 值域能被 fp16 表示。

## 2. 原理与硬件通路证据

### 与「先融合、再降精度」的关系

这条优化通常不是第一步。先做 UB 融合把 GM 往返消掉（gather 与 dequant 合到一个 kernel，省 3 次中间结果写 GM + 2 次读回 UB，小步增益），再降中间态位宽（本卡，最大单步收益）。两者收益来源不同、可叠加：融合省的是 GM 往返带宽，本卡省的是每元素的 VEC 通过次数（指令数）——反量化是逐元素链，指令数才是主项，所以融合后仍可能 VEC bound，那正是本卡的入口。

### 两条独立收益来源

1. **UB 带宽与预算**：中间态从 fp32（4B/元素）降到 fp16（2B/元素），同一 chunk 的 UB 读写量减半，还省掉一整块 fp32 buffer；融合算子里 UB 是硬约束，省下的预算可以换更大的 chunk。
2. **指令吞吐**：`Mul<half>` 的 mask 上限 128，`Mul<float>` 只有 64（`alignedCols ≤ 64 (FP32) / ≤ 128 (FP16)`），同样一次 repeat 覆盖的元素数翻倍；half 向量吞吐约为 float 的 2×。

### 硬件通路证据（asc-devkit @639b2b5c）

- **dav_3510（950 / arch35）**：`impl/basic_api/dav_3510/kernel_operator_vec_vconv_impl.h` 第 1373–1374、1846–1847 行，`cast_round_all` 支持对清单含 `Tuple<bfloat16_t, half>` 与 `Tuple<half, bfloat16_t>`——fp16↔bf16 双向硬件直转存在。
- **dav_c220（arch22 / A2、A3）**：`impl/basic_api/dav_c220/kernel_operator_vec_vconv_impl.h` 第 978–987 行，`CheckCastDatatype()` 白名单无 `half↔bfloat16_t` 组合：`src=half` 的合法 dst 仅 int32/int16/float/int8/uint8/int4b，`bfloat16_t` 只配了 float / int32 数据通路。缺项即无该指令编码、无模拟回退。

结论：**「fp16 中转免 fp32」仅在 950 上完整成立**；移植回 A2/A3 时链退回三段 Cast（见三档回退），收益预期需折减，引用前先 grep 目标代际白名单确认。

### 三处 dtype 必须「同拍」

算术指令 dtype = 乘法结果 buffer dtype = 末端 Cast 的源 dtype，三者必须一致，改一个就要把另外两个一起改（只换 `Mul` 不换 buffer 与末端 Cast 的源类型，会拿到类型不匹配的结果）。

### 舍入口径

末端 `Cast`（`scale → half` 与 `half → bf16`）用 `CAST_ROUND` 时是 **ties away from zero**（就近舍入、平局远离零，等价 `std::round`），不是 ties-to-even（`CAST_RINT`）。写精度 golden 时两处 `Cast` 须用同一舍入口径，否则落在平局上的元素差 1 ulp（在 bf16 2⁻⁶ 容差内）。

## 3. 实施要点

链路 pattern（950）：

```text
int8 → Cast<half, int8_t> → Mul<half>(×scale, mask 128, src1RepStride=0 广播) → Cast<bfloat16_t, half> → GM
```

- scale 先 `Cast<half, float>` 降 half（per-channel 量纲只覆盖 numHeads×headDim，不是全量元素数，代价可忽略）；`src1RepStride = 0` 表达 per-channel scale 广播语义（scale 形如 `[numHeads, headDim]`，只随 h/d 推进、不随 token/repeat 前进）；per-token 标量 scale 应改用 `Muls<half>`。
- **`BinaryRepeatParams` 步长必须同时满足「可表示」与「对齐」**（三个 `*RepStride` 均为 `uint8_t`、单位 32B block）：可表示 = 每 token 字节数/32 ≤ 255（`uint8_t` 上限 255 × 32 B = 8160 B，half 下即每 token 不超过 4080 元素；超过即溢出截断——如恰好 4096 元素时 8192 B / 32 = 256 → 0，repeat ≥ 2 会反复读写同一 token，静默出错）；对齐 = 每个 h 行起点 `h×headDim×sizeof(half)` 须 32B 对齐（`headDim×sizeof(half) % 32 == 0`，half 下 headDim 为 16 的倍数）。对齐不满足时逐 token 偏移 + `repeat=1` 也不能绕过——行内偏移本身不对齐，设备侧报 `aivec error 340`（UB 地址未对齐，kernel 返回 507035），必须重排/填充每行或换实现。写入前须显式断言两个条件。
- **`repeatTimes` 是 `uint8_t`，上限 255**（与步长是两回事）：token 数 > 255 会被截断（如 257 → 1，只算首个 token，而末端 Cast 仍按全量写出，未被计算的 token 保留旧值——静默错误），必须按 ≤255 分批，批间推进 src0/dst 偏移、`src1RepStride` 保持 0。
- **arch35 禁止 `Cast<float, int8_t>` / `Cast<bfloat16_t, int8_t>`**：编译通过但运行时产出垃圾位型（实测 `42 → 0x3b16`，正确 bf16 应为 `0x4228`），int8 必须经 half 中转。
- **三档回退（先查目标代际 `Cast<bfloat16_t, half>` 白名单再选）**：
  - **A（本卡）**：直转可用，且 fp16 中间精度够。
  - **C 混合**（缺直转、fp16 中间精度够）：末尾改 `half→float→bf16` 两步，保住 `Mul<half>`（mask 128 与 half 吞吐），只多一趟升精度 Cast——**缺直转 ≠ 必须全 fp32，C 严格优于 B**。
  - **B 全 fp32**（缺直转**且**中间乘积会溢出 fp16）：相对 A 多付四笔全量开销——一趟升精度 Cast（读 2B 写 4B）、`Mul<float>` repeat ×2（mask 64 vs 128）、fp32 中间 buffer（UB 读写量 ×2 + 多占一份预算）、降精度 Cast 源操作数 4B（带宽翻倍）。
- **fp8 源未在本卡启用**：本卡实测算子 `op_def` 仅注册 `DT_INT8`。若目标算子需要 fp8 输入，先查当前 CANN 的 Cast dtype 组合表——arch35 的 fp8→16bit 是「fp8→float 拆合 + float→目标」两步路径，不是一步 `Cast<half, fp8>`，收益需重新评估。

> before/after 完整代码、`BinaryRepeatParams` 字段级展开与 API 规格限制全表（Brcb ≤255 与每 repeat 8 元素、高维切分额外占 8KB UB、地址重叠约束等）见技能仓规范正文（相关节链接）；本卡只保留检索级结论。

## 4. 性能数据（实测口径）

- 实测算子：某 8bit 反量化融合算子（gather 取 KV 页 + 反量化，int8 → bf16；仅 `ascend950` 注册），Ascend 950（**950DT_9582，64 AIV 核档**；同芯片 950PR 为 56 AIV 核档，换档按核数折算）· msprof 设备侧，同核数 A/B：
  - 匿名形状量级：`T ≈ 1e4`（单 batch，约 1 万 token；kernel 内按 ≤255 token 分批）、`numHeads = 2`、`headDim = 128`、`blockSize = 128` → 每 token 2×128 = 256 元素（步长 512 B / 32 = 16 block，远低于 255 上限，本组数据未触步长截断边界）
  - 版本 2（本卡）：约 **2.0×**（8/16/32 核三档 A/B 分别约 2.01×/1.98×/1.97×；单核仅约 1.02×，Vec 近满载——收益随核数放大，多核 scaling 兑现后达上值）
  - 版本 1（UB 融合）：小步增益（省 3 次中间结果写 GM + 2 次读回 UB）
  - 整算子累计耗时：较改造前约 **−1/3**
- 收益机制归因：两版收益量级差一个量级——融合省 GM 往返（带宽），本卡省每元素 VEC 通过次数（指令数）。
- 跨代（A2/A3）性能**未实测**，不要引用倍数。

## 5. 失效边界与坑

- **中间乘积越界即回 fp32**：scale 与值的乘积接近/超过 65504（fp16 最大值），或 scale 超出 fp16 表示范围时，中间必须留 fp32（B 档）。int8 量化 scale 的 KV cache 反量化场景基本安全；越界风险高的 scale 必须留在 fp32。
- **极小 scale 的下溢/精度边界**：fp16 最小正规数约 6.1e-5（2⁻¹⁴）、最小次正规数约 6e-8（2⁻²⁴）。per-channel scale 或其与值的乘积低于 6.1e-5 时落入次正规区，有效尾数位随量级递减而丢失（低于 6e-8 归零）——本算子精度回归里 `scale = 1e-6` 量级的用例即落在此区，表现为 bf16 ULP 级相对误差（非 bug）。这类 scale 应留 fp32（B 档），或在 half 域前先对 scale 预乘 2^k 归一、Cast 后回乘 2⁻ᵏ。
- **bf16 不是合法中转类型**：bf16 尾数短，任何「经 bf16 中转再落整型」的用法错误——量化尾段固定 half 中转（反方向同源机制见 [int8 量化尾段 Cast 走固定 half 两步中转](../../../../ops/ascendc/runbooks/precision/cast_int8_output_two_step_half_pivot.md)）。half 是 950 上 16-bit 域转换的枢纽类型。
- **只适用于「逐元素乘一个 scale」**：累加/归约（reduction、softmax 分母、per-token sum）仍按 fp16/bf16 累加精度规则处理，不能因本卡把累加器降到 fp16。
- **与平台卡已知缺陷的关系**：[Ascend950PR 平台卡](../../../../common/platforms/concepts/target_ascend950pr.md)已知缺陷表的「bf16 Cast not supported（bisheng 15.0.5）」仅指 bf16↔float 高级 Cast 需走 MicroAPI；bf16↔half 走另一条 vconv 编码，不在该限制范围内。
- **收益不可跨代外推**：arch22 无直转对，仅 `Mul<half>` 部分可用（half←int8 两代都有），fp32 段省不掉。

## 6. 验证清单

- [ ] 全 dtype 精度回归：fp16 rtol/atol 2⁻⁹、bf16 2⁻⁶，另满足 `max_abs_error_limit`；确认输出 dtype 契约仍是 bf16
- [ ] `repeatTimes` 边界 255 / 256 / 257（numHeads=1、headDim=128 造 257 token 可复现「只算首个 token」）
- [ ] 步长断言：每 token 字节数/32 ≤ 255（half 下每 token ≤ 4080 元素）且 `(headDim×sizeof(half)) % 32 == 0`
- [ ] 同核数 A/B 单变量对比（同一二进制开关，msprof 设备侧，多轮取中位）

## 7. 相关

- 技能仓规范正文（before/after 代码 + API 规格限制全表）：cannbot-skills 技术卡 vec-15-dequant-half-path（[cann/cannbot-skills PR #2182](https://gitcode.com/cann/cannbot-skills/pull/2182)，当前 open 未合入；合入后位于 `ops/ascendc-perf-optimize/references/single-core-pipeline/techniques/vec-15-dequant-half-path.md`，届时改为固定 commit 链接）
- [int8 量化尾段 Cast 走固定 half 两步中转](../../../../ops/ascendc/runbooks/precision/cast_int8_output_two_step_half_pivot.md)
- [fp16 complex math — Cast to fp32 only when precision fails](../../../../ops/ascendc/optimizations/ol_65_fp16_cast_fp32_only_on_precision_fail.md)：同为「fp16 域计算免 fp32 中转」族的收益判据。
- [Ascend950PR 平台卡](../../../../common/platforms/concepts/target_ascend950pr.md)：DAV_3510/arch35 规格与已知缺陷。
- API 卡：[Cast](../../../../ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/type_conversion/cast.md) · [Mul](../../../../ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/basic_arithmetic/mul.md) · [高维切分](../../../../ops/ascendc/apis/simd_api/basic_api/memory_vector_compute/simd_compute/high_dim_split.md) · [SIMD 通用描述与约束](../../../../ops/ascendc/apis/simd_api/general_description_and_constraints.md)
