# 08 · 总决赛赛题 3：xLLM 推理模型性能优化

> 资料来源：总决赛答辩材料（`reference/第十届华为ICT大赛中国总决赛-挑战赛解决方案.pdf` 第 3–7 页）

## 1. 赛题与目标

在昇腾 910B 系列 NPU 上，对 **xLLM** 框架进行深度修改，优化 **Qwen3.5 Hybrid** 模型的推理性能。

答辩材料给出的整体成果：

- xLLM 框架吞吐性能大幅提升；
- 单卡 910B1 支持 **128k+ 长序列推理**；
- 使用 TileLang 高效组图，实现长上下文下的高吞吐。

## 2. 核心优化方案

### 2.1 算子融合

对以下算子组合做融合，减少临时 tensor 分配、类型转换与 kernel 发射次数：

| 融合组合 |
| --- |
| Q / K / V 投影 与 Z / B / A 投影 |
| Add 与 RmsNorm |
| Causal Conv1d 与 SiLU |
| Fused Recurrent 循环计算 |
| GDN Gating 算子 |
| RmsNorm 与 SiLU Gating |

### 2.2 TileLang / Triton 高性能 NPU 算子

针对 Hybrid Attention 中的高频 / 困难算子，分别用 TileLang 与 Triton 实现自定义 NPU 算子：

**TileLang 优化算子**（利用图模式优势，用于调用频繁的简单算子）：

- `causal_conv1d_silu`
- `causal_conv1d_mtp_silu`
- `fused_recurrent`
- `fused_gdn_gating`
- `rms_norm_gated`

**Triton 优化算子**（用于实现困难且调用相对较少的算子，提升开发效率）：

- `causal_conv1d_update_qwen_decode`
- `causal_conv1d_update_no_cache_no_mtp`
- `fused_recurrent_gated_delta_rule_fwd`
- `fused_gdn_gating_decode`

关键设计：

| 设计 | 说明 |
| --- | --- |
| 参数特化 | 每个 kernel 针对模型具体维度编译，消除运行时 `if / else` 分支 |
| 片上融合 | Conv1d + SiLU 在单次 kernel launch 内完成，避免中间 tensor |
| MTP 批量 | 多 token 顺序处理在单个 kernel 内完成，消除 N 次循环 launch |

### 2.3 MTP 投机解码

**原理**：利用额外的预测头并行生成 k 个 token，在验证通过后一次性提交，从而提升 decode 阶段吞吐率。

**实现**：

- 可配置的 MTP 推测解码机制（`k = 4 / 8`）；
- 专项优化：Conv1d 状态管理、SSM 状态回滚、批量 recurrent 合并计算；
- Aclnn 算子支持捕获为 ACL Graph，消除逐算子 launch 开销；使用 TileLang 替换 Triton 后即可应用。

### 2.4 ACL Graph 计算图捕获

- 预分配所有 tensor，避免动态内存分配；
- 针对 speculative validation 的不同 batch size 预建 Graph 缓存；
- 将可捕获的算子序列整体捕获，降低逐 kernel 下发的 CPU 开销。

### 2.5 Hybrid Cache 优化

Qwen3.5 Hybrid 中 Full Attention 层与 Linear Attention 层的 Cache 结构不同：

- **解耦 SSM / Conv Cache 与 KV Cache 块数的绑定**：每层按照 MTP 所需 slot 分配固定大小；
- **KV Cache 与 SSM / Conv Cache 按对应层数一一对应分配**：充分发挥 Hybrid Attention 的结构优势，避免显存浪费与错配。

## 3. 技术要点总结

| 维度 | 关键点 |
| --- | --- |
| 算子层 | 6 组融合 + 10 个 TileLang/Triton 自定义算子；参数特化、片上融合 |
| 解码策略 | MTP 投机解码 k=4/8，状态回滚与批量 recurrent 合并 |
| 执行层 | ACL Graph 捕获，预分配 + 按 batch size 缓存 Graph |
| 显存管理 | Hybrid Cache 按层对应分配、SSM/Conv Cache 与 KV 块解耦 |

## 4. 复盘

- 长上下文推理的性能由**算子融合、解码策略、图执行、缓存管理**共同决定，单点优化收益有限；
- TileLang 与 Triton 可根据"调用频率 × 实现难度"分工：高频简单算子用 TileLang 图模式，复杂低频算子用 Triton 快速迭代；
- 投机解码（MTP）必须处理好状态管理与回滚，否则正确性难以保证；
- Hybrid 架构下不同类型层需要不同的 Cache 管理策略，不能套用统一的 KV Cache 方案。
