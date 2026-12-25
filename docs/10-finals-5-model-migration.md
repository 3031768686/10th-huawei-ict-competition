# 10 · 总决赛赛题 5：模型迁移优化（vLLM Ascend + Gemma 4 E2B）

> 资料来源：总决赛答辩材料（`reference/第十届华为ICT大赛中国总决赛-挑战赛解决方案.pdf` 第 13–15 页）

## 1. 赛题目标

在昇腾 NPU 上完成 **Gemma 4 E2B** 模型对 **vLLM / vLLM Ascend** 的适配，并通过推理参数与执行模式调优提升吞吐、降低时延。

## 2. 赛前准备与赛时策略

### 赛前

- 提前准备赛题 5 所需的 vLLM Ascend 环境；
- 得到赛题预告后，根据对前沿模型与 910B1 配置的了解，预测需要适配 Gemma 4 模型，提前完成预研；
- 借助 Agent 快速配置 **CANN 8.5.1 + Torch NPU + Triton + vLLM** 环境。

### 赛时

- 成功将 Gemma 4 E2B 支持添加到 vLLM 与 vLLM Ascend，并通过基准测试；
- 使用 Claude Code 与 Claude Opus 4.7 模型进行性能分析与参数调整；
- 结合赛题 3 的经验，利用 Agent Plan Mode 完成全自动优化调参测试；
- 添加基础 Chat Template 以完成精度测试。

## 3. 优化方向与结果

### 3.1 优化方向

1. 开启 **Chunked Prefill**，尝试增大 `Max Num Batched Tokens`；
2. 开启 **Full ACL Graph** 模式，减少 kernel 下发额外开销。

### 3.2 基准测试结果

| 方案 | Throughput (tokens/s) | Throughput 变化 | TTFT (ms) | TPOT (ms) |
| --- | --- | --- | --- | --- |
| Baseline | 1159.53 | - | 254.9 | 14.42 |
| 4k Chunked Prefill | 1126.36 | -33.17 | 257.4 | 14.85 |
| **Full ACL Graph** | **1274.00** | **+114.47** | **235.9** | **13.12** |

结论：

- Chunked Prefill 在该场景下吞吐反而略降（-33.17），TTFT / TPOT 也略有上升，需要结合模型与 batch 特征判断是否启用；
- Full ACL Graph 将吞吐从 1159.53 提升到 **1274.00 tokens/s（+114.47）**，TTFT 降至 235.9 ms，TPOT 降至 13.12 ms，是该场景下有效的优化方向。

## 4. 遇到的问题与对赛题的建议（答辩记录）

- 精度测试中使用未经指令微调的 Base Model 测试 MMLU Pro，无法达到官方精度水准，建议使用 **Gemma 4 E2B IT** 模型；
- 赛时时间紧，修改框架和算子尝试空间有限，参数调一轮测试需 3–5 分钟，建议延长赛时或参考赛题 3 提前预告基准代码；
- 赛题推荐使用 Agent Skill，但存在隐性要求（如 Skill 会生成报告，导致题目需要提交报告），建议赛方明确提交内容要求；
- 建议赛方提供一定的模型 API 额度以保证公平性。

## 5. 复盘

- 模型迁移优化要先打通"能跑通 + 能测准"，再做参数与执行模式调优；
- ACL Graph 对降低 kernel 下发开销、提升 decode 吞吐效果显著；
- Chunked Prefill 并非对所有负载都正向，需要以实测数据为准；
- 提前准备环境、预研可能的模型适配目标，能在赛时把时间留给优化而不是装环境。
