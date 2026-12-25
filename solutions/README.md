# Solutions

本目录收录各赛道的核心代码与实现说明。

| 目录 | 内容 | 状态 |
| --- | --- | --- |
| [`cholesky/`](cholesky/) | Ascend C Cholesky 算子（`ops-math` 9.0.0-beta.2）个人优化版：批量指令下发 + 细粒度同步 + 流水线并行 | 完整可编译代码（需合入上游 `ops-math` 工程） |
| [`cholesky-final/`](cholesky-final/) | 按答辩方案 5 项优化点重建的 Cholesky 最终方案参考实现（行主序历史行 + Tile 双缓冲 + `Axpy` + 容量调优） | 重建参考代码，未在 NPU 上重新编译验证，非原始提交源码 |
| [`fused_sampler/`](fused_sampler/) | Triton Map-Reduce 融合采样算子：`solution.py` / `baseline.py` / `run_benchmark.py` | 赛时提交版完整 Python 代码 |
| [`modulate_grad/`](modulate_grad/) | `modulate_grad` 反传算子优化：Double Buffer、3-Stage 流水线、PipeBarrier 消除 | 方案与关键代码变更说明（上游 `ops-nn` 完整工程未归档） |
| [`pdist/`](pdist/) | Ascend C `Pdist` p-范数距离算子：Tiling、向量化、混合精度 | 设计总结（完整工程未归档） |

## 使用说明

- `cholesky/` 需要配合 CANN 9.0.0-beta.2 与 `ops-math-9.0.0-beta.2` 工程使用，详见 [cholesky/README.md](cholesky/README.md)。
- `fused_sampler/` 可直接运行 benchmark（需 `torch`、`triton`、`torch_npu`），详见 [fused_sampler/README.md](fused_sampler/README.md)。
- 各目录中涉及的官方参考实现版权说明见仓库根目录 [NOTICE.md](../NOTICE.md)。
