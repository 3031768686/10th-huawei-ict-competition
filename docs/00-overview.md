# 00 · 赛事、平台与优化方法论

> 第十届华为 ICT 大赛中国总决赛挑战赛 · 全国三等奖
> 郑州大学 · 求实担当队（指导教师：段鹏松）

## 1. 赛事结构

本仓库覆盖华为 ICT 大赛从前期赛道到中国总决赛挑战赛的完整技术经历。

### 前期赛道

| 赛道 | 目标 | 关键技术 |
| --- | --- | --- |
| Ascend C 算子开发（`Pdist`） | 在昇腾 NPU 上实现 `pdist` p-范数距离算子 | Host-Kernel 架构、Tiling、向量化、混合精度 |
| Ascend C 算子优化（`modulate_grad`） | 保持功能不变，提升融合反向算子性能 | Double Buffer、3-Stage 流水线、`PipeBarrier` 消除 |
| 推理引擎加速（Sampler） | 优化 Llama-3-8B 大词表采样延迟 | Triton 融合算子、Map-Reduce、Online Softmax |
| LLM 推理优化 | 提升 Llama3-8B 长序列推理性能与精度 | FlashAttention、PagedAttention、`msprobe` |

### 总决赛挑战赛

第十届华为 ICT 大赛中国总决赛挑战赛包含五道赛题，覆盖从底层算子到上层模型部署的完整技术栈：

| 赛题 | 方向 | 平台 |
| --- | --- | --- |
| 赛题 1 | 高性能计算优化 | 鲲鹏 920（ARMv8，MPI + OpenMP） |
| 赛题 2 | Cholesky 算子性能优化 | Ascend 910B（Ascend C） |
| 赛题 3 | 推理模型性能优化 | Ascend 910B1（xLLM + Qwen3.5 Hybrid） |
| 赛题 4 | 算子迁移优化 | Ascend NPU（FlashInfer → Ascend C） |
| 赛题 5 | 模型迁移优化 | Ascend NPU（vLLM Ascend + Gemma 4 E2B） |

## 2. 硬件与软件环境

### 昇腾 NPU 环境（算子类赛题）

| 项目 | 值 |
| --- | --- |
| NPU | Ascend 910B / 910B4 / 910B1（Atlas A2 系列） |
| CANN | 9.0.0-beta.2（部分前期任务使用 8.5.0-beta.1） |
| 编译器 | BiSheng Compiler（`bisheng` / `ccec`） |
| Profiling | `msprof op`、`msprof op simulator`、MindStudio Insight |
| 操作系统 | 容器内 Ubuntu 22.04.5 LTS，宿主机 EulerOS，aarch64 |

`msprof op` 常用采集指标：

```bash
msprof op \
  --output=<output_dir> \
  --kernel-name="Cholesky*" \
  --application=<test_binary> \
  --aic-metrics=PipeUtilization,MemoryUB,ArithmeticUtilization
```

产物包括：

- `OpBasicInfo.csv`：算子类型、Task Duration、Block Dim、频率
- `PipeUtilization.csv`：Vector / MTE2 / MTE3 / Scalar 流水占比
- `MemoryUB.csv`：UB 读写带宽
- `ArithmeticUtilization.csv`：Vector FP32 等计算利用率
- `visualize_data.bin`：可在 MindStudio Insight 中查看流水图

### 鲲鹏 HPC 环境（赛题 1）

| 项目 | 值 |
| --- | --- |
| CPU | 鲲鹏 920（ARMv8 / AArch64，多 NUMA 节点） |
| 编译器 | 毕昇编译器 / HPCKit 26.0 + GCC 2025.12 |
| 并行模型 | MPI（OpenMPI / HyperMPI）+ OpenMP |
| 调优工具 | Kunpeng DevKit / Hyper Tuner（热点分析、访存分析、火焰图） |

## 3. 优化方法论

所有赛题都遵循同一个从"测量"到"验证"的闭环：

```text
1. 跑通基线并记录数据
2. 采集 profiling 数据，定位瓶颈类型
3. 提出优化假设，做最小改动验证
4. 功能 + 精度回归测试
5. 记录性能变化与结论，进入下一轮
```

### 3.1 判断瓶颈类型（Bound 分析）

以 Ascend C 算子为例，打开 `PipeUtilization.csv` 观察各流水线 ratio：

| 指标 | 含义 | 判断 |
| --- | --- | --- |
| `aiv_vec_ratio` | Vector 计算流水占比 | 低说明计算密度不足或存在等待 |
| `aiv_mte2_ratio` | GM → UB 搬运流水占比 | 接近 95% 说明是 **MTE2 Bound（搬运瓶颈）** |
| `aiv_mte3_ratio` | UB → GM 写回流水占比 | 低说明写回未打满 |
| `aiv_scalar_ratio` | 标量指令占比 | 过高说明标量循环 / 同步开销大 |
| `Block Dim` | 启动的核数 | 小于物理核数则存在并行度浪费 |

### 3.2 常用优化手段

| 层次 | 手段 |
| --- | --- |
| 算法 | 分块（Tiling）、Right-Looking 重排、消除 `ReduceSum`、特殊值特化 |
| 指令 | NEON / SVE 向量化、FMA、`AscendC::Axpy` 融合乘加、指令批处理 |
| 流水 | Double Buffer（`TQue` 深度 1→2）、CopyIn / Compute / CopyOut 三段重叠、细粒度 `PipeBarrier` |
| 存储 | 连续访存、GM 512B 对齐、避免同地址访问冲突、L2 Cache 切分、UB Bank 冲突规避 |
| 调度 | 多核负载均衡、单矩阵多核分块、按 NUMA 绑核、避免线程漂移 |
| 编译 | `-O3`、`-mcpu=tsv110` / `-mcpu=native`、`-ffast-math`、LTO、HPCKit 专用参数 |

### 3.3 精度与正确性

- 算子类赛题要求"优化前后功能不变"，任何改动都需要通过功能用例与残差检查。
- 混合精度场景（如 `Pdist` 的 fp16 输入）通过 fp32 中间累加、epsilon 保护、结果再转回 fp16 来保证精度。
- LLM 推理优化使用 `msprobe` 逐层比对核心张量，确保最大差异低于 `1e-6`。

## 4. 数据来源约定

本仓库所有性能数字均区分来源：

| 标记 | 含义 |
| --- | --- |
| **答辩材料** | 第十届华为 ICT 大赛中国总决赛挑战赛答辩 PDF 中的数据 |
| **msprof 实测** | 本地 `msprof op` 采集的 CSV 数据，原始文件见 `benchmarks/data/` |
| **实验报告** | 当时提交的优化报告 / 日志中的数据 |

后续文档均按此约定标注，原始记录见 [notes/](notes/)。
