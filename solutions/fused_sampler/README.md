# Triton 融合采样算子（Fused Sampler）

推理引擎加速赛道提交版代码：在 Ascend 910B 上使用 Triton 融合 Kernel + Map-Reduce 架构加速大词表（128K）LLM 采样。

## 文件

| 文件 | 说明 |
| --- | --- |
| `solution.py` | 核心提交代码：`AscendFusedSampler` 类 + `fused_sampler_kernel` |
| `run_benchmark.py` | 性能测试：Batch=32、Vocab=128256、fp16 输入，100 次迭代取平均 |
| `baseline.py` | PyTorch 原生参考实现（对照基线） |

## 方案要点

- **Map 阶段（Triton）**：按 `BLOCK_SIZE=4096` 切分词表，一次读取 logits → 立即转 fp32 → Temperature 缩放 → 块内 max/sum 统计 → 寄存器级迭代取 `K_LOCAL=50` 个局部 Top-K 候选；
- **Reduce 阶段（PyTorch / NPU）**：聚合全局 max/sum、计算真实概率、全局 Top-K 截断、Top-P 过滤与重新归一化、确定性 / 随机采样；
- **Repetition Penalty**：`gather + where + scatter_` 原地稀疏更新，避免主 Kernel 内随机访存；
- **精度**：fp32 累加 + Online Softmax，`torch.allclose` 对比原生实现差异约 0。

## 结果

| 实现 | 平均延迟 |
| --- | --- |
| PyTorch baseline | 86.6 ms |
| 本方案 | **3.9 ms**（22.2x） |

## 运行

```bash
cd solutions/fused_sampler
python baseline.py
python run_benchmark.py
```

依赖：`torch`、`triton`、`torch_npu`（NPU 环境）。无 NPU 时 `run_benchmark.py` 会回退到 CPU，但 Triton Kernel 通常需要加速器环境。

> 说明：代码为赛时提交版本，保留原始写法；不同版本的 Triton / torch-npu 在 API（如 `tl.max(..., return_indices=True)`）与 stride 约定上可能存在差异，复现时请以对应版本环境为准。
