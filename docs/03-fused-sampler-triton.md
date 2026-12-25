# 03 · 推理引擎加速：Triton 融合采样算子

> 原始笔记：[notes/总结.md](notes/总结.md)
> 提交版代码：[solutions/fused_sampler/](../solutions/fused_sampler/)

## 1. 任务背景

赛道：推理引擎加速（Llama-3-8B 场景）。

采样（Sampler）位于 LLM 前向计算之后，需要把 `[B, V]` 的 logits 经 Temperature、Repetition Penalty、Top-K、Top-P、Softmax 等步骤转换为下一个 token。典型配置：

- Batch `B = 32`
- 词表 `V = 128256`（Llama-3 系列）
- 输入 dtype：`float16`

### 瓶颈本质

PyTorch 分步实现会产生多次 HBM 读写：

```text
logits ──► temperature 缩放 ──► softmax ──► topk ──► 排序/top-p ──► 归一化 ──► 采样
         读+写                 读+写         读+写      读+写          读+写
```

大词表（128K）下，采样阶段是典型的 **Memory Bound**：计算量不大，但每多一轮读写都在 128K 维度上放大。PyTorch 基线延迟约 **86.6 ms**。

## 2. 方案：Map-Reduce 融合架构

```text
                    ┌──────────────────┐
 logits [B, V] ───► │  Map：Triton Kernel │
                    │  - 1 次读取 logits  │
                    │  - fp16 → fp32      │
                    │  - 温度缩放          │
                    │  - 局部 softmax 统计 │
                    │  - 局部 Top-K 候选   │
                    └────────┬─────────┘
                             │ [B, num_blocks, K_LOCAL] 极小候选集
                             ▼
                    ┌──────────────────┐
                    │ Reduce：PyTorch / NPU │
                    │  - 聚合全局 max/sum │
                    │  - 计算真实概率      │
                    │  - Top-K / Top-P   │
                    │  - 确定性/随机采样   │
                    └────────┬─────────┘
                             ▼
                         next token
```

### 2.1 Map 阶段：Triton 融合 Kernel

每个 block 处理词表的一段（`BLOCK_SIZE = 4096`，`K_LOCAL = 50`），在片上 SRAM / 寄存器中一次性完成：

1. 连续合并访存（Coalesced Load）读取 logits；
2. 立即转 `float32`，保证 Online Softmax 累加精度（0 误差要求）；
3. 温度缩放（`Temperature != 1.0` 时生效）；
4. 求块内最大值与 `sum(exp(x - max))`，写回统计量；
5. 在寄存器中迭代 `K` 次取最大值，写入局部 Top-K 的值与全局索引，并用 `-inf` mask 掉已选元素。

核心收益：**logits 只读一次**，不再把 `[B, V]` 的中间结果反复写回 HBM。

### 2.2 Reduce 阶段：全局汇总

Map 产出的数据量仅为约 `B × num_blocks × K_LOCAL`（相对完整词表约 0.04%），在 Reduce 阶段完成：

1. 聚合全局 softmax 统计量：
   ```python
   global_max = max(block_max)
   global_sum = sum(block_sum * exp(block_max - global_max))
   ```
2. 展平所有候选者，计算真实概率 `exp(v - global_max) / global_sum`；
3. 按概率降序排序，做全局 Top-K 截断（保证与 baseline 的归一化基数一致）；
4. Top-P 累积概率过滤、重新归一化；
5. 采样：
   - 给定 `u`：确定性采样（按 CDF 找第一个 `cdf >= u` 的位置）；
   - 未给定 `u`：`torch.multinomial` 随机采样。

### 2.3 Repetition Penalty 的稀疏处理

不把非连续的 `prev_tokens` 访问塞进主 Kernel，而是单独用 PyTorch 原地操作：

```python
score = torch.gather(logits, 1, prev_tokens)
score = torch.where(score < 0, score * penalty, score / penalty)
logits.scatter_(1, prev_tokens, score)
```

这样主 Kernel 保持纯粹的连续访存，重复惩罚的额外显存开销接近于 0。

## 3. 精度设计

| 点 | 做法 |
| --- | --- |
| 累加精度 | Map 阶段立即把 fp16 logits 转为 fp32，Softmax 统计量全程 fp32 |
| 全局归一化 | 使用 `global_max` 稳定指数计算，避免溢出 |
| Top-K 基数一致 | Reduce 阶段先做全局 Top-K 截断，再做 Top-P，和 baseline 的归一化基数保持一致 |
| 验证 | `torch.allclose` 对比原生实现，logits 差异约 `0.00000000` |

## 4. 性能结果

| 实现 | 平均延迟 |
| --- | --- |
| PyTorch 基线（`baseline.py`） | 86.6 ms |
| Triton 融合方案（`solution.py`） | **3.9 ms** |
| 加速比 | **22.2x** |

Roofline 视角：

- Baseline：logits 需多轮读写，HBM 流量约为 `4 × B × V × 2` Bytes；
- 本方案：HBM 流量降为约 `1 × B × V × 2` Bytes（读一次），计算强度提升，瓶颈从 Memory Bound 转向 Compute Bound；
- Grid 大小由 `vocab_size` 动态计算，可适配不同 batch 与词表规模。

> 数据来源：提交版 benchmark 记录（见 `notes/总结.md`）。实际延迟与 NPU 型号、Triton / torch-npu 版本相关。

## 5. 提交代码

| 文件 | 说明 |
| --- | --- |
| [`solution.py`](../solutions/fused_sampler/solution.py) | `AscendFusedSampler` 类 + `fused_sampler_kernel` |
| [`run_benchmark.py`](../solutions/fused_sampler/run_benchmark.py) | 100 次迭代平均延迟测试 |
| [`baseline.py`](../solutions/fused_sampler/baseline.py) | PyTorch 原生参考采样实现 |

运行：

```bash
cd solutions/fused_sampler
python run_benchmark.py
python baseline.py
```

> 该代码为赛时提交版本，依赖当时的 `torch`、`triton`、`torch_npu` 接口。不同版本 Triton 对 `tl.max(..., return_indices=True)` 等 API 的支持可能不同，移植时需按当前环境调整。

## 6. 复盘

- **融合的边界**：不是把所有逻辑都塞进一个 Kernel 就最好。128K 词表适合"分块 Map + 小数据 Reduce"，既避免多次读写，又保持 Reduce 逻辑简单可控。
- **稀疏操作单独处理**：Repetition Penalty 只涉及少量历史 token，用 `gather + scatter_` 比在 Kernel 里做随机访问更划算。
- **数值稳定性先于性能**：fp16 输入转 fp32 累加既解决了编译器类型推断问题，也满足了 0 误差精度要求。
