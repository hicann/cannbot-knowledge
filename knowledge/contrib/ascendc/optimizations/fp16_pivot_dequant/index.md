# fp16 中转反量化链（int8→half 域乘 scale + fp16→bf16 硬件直转）

目标输出 bf16 的 8bit 反量化链（int8 → ×scale → bf16）整链停在 fp16 域、末端用 950 硬件 `Cast<bfloat16_t, half>` 一步写回的优化经验，
含触发判据、asc-devkit Cast 白名单证据、三档回退与失效边界。

## 知识卡

- [8bit 反量化链中间态降 fp16：int8→half + half 域乘 scale + fp16→bf16 硬件直转（950 专属通路）](int8_dequant_fp16_pivot_half_bf16_cast.md)：同核数 A/B 约 2.0×（msprof 设备侧，950 64-AIV 档，T≈1e4/nh=2/hd=128）；bf16↔half 直转对仅 950 Cast 白名单有，arch22 须退回 h→f→bf16 三段；缺直转 ≠ 全 fp32（C 档保住 `Mul<half>` mask 128）；含 arch35 禁 `Cast<float,int8_t>`、步长可表示+对齐、`repeatTimes` ≤255 分批等踩坑边界。
