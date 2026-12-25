# Huawei ICT Competition · Ascend C 算子优化与昇腾推理实践

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Ascend%20910B%20NPU-0A7AFF" alt="Platform">
  <img src="https://img.shields.io/badge/Toolchain-CANN%209.0.0--beta.2-FF6A00" alt="CANN">
  <img src="https://img.shields.io/badge/Language-Ascend%20C%20%7C%20C%2B%2B%20%7C%20Python%20%7C%20Triton-3776AB" alt="Language">
  <img src="https://img.shields.io/badge/Domain-Operator%20Optimization%20%7C%20LLM%20Inference-2E7D32" alt="Domain">
  <img src="https://img.shields.io/badge/Award-National%20Third%20Prize-C8102E" alt="Award">
  <img src="https://img.shields.io/badge/University-Zhengzhou%20University-3F51B5" alt="University">
  <img src="https://img.shields.io/badge/Team-Qiushi%20Dandang-1E88E5" alt="Team">
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="License">
</p>

> 作者：朱添强 · 郑州大学 · 求实担当队
>
> 第十届华为 ICT 大赛中国总决赛挑战赛项目合集：覆盖 **Ascend C 算子开发与性能优化**、**LLM 推理引擎加速**、**鲲鹏高性能计算调优**、**算子/模型迁移** 等多个赛题方向。核心方法是用 `msprof` 做性能画像，定位硬件瓶颈，再针对昇腾 NPU 与鲲鹏 ARM 平台的微架构特性做逐层优化。

## 获奖信息

| 项目 | 内容 |
| --- | --- |
| 赛事 | 第十届华为 ICT 大赛中国总决赛 · 挑战赛 |
| 奖项 | **全国三等奖** |
| 队伍 | 求实担当 |
| 学校 | 郑州大学 |
| 指导教师 | 段鹏松 |
| 证书编号 | ICT202603000071 |
| 时间 | 2026 年 4 月 |

<p align="center">
  <img src="docs/assets/award-certificate.png" width="720" alt="第十届华为ICT大赛中国总决赛挑战赛 全国三等奖证书">
</p>

<p align="center">
  <img src="docs/assets/award-trophy.jpg" width="280" alt="挑战赛三等奖奖杯">
  <img src="docs/assets/award-ceremony.jpg" width="460" alt="第十届华为ICT大赛中国总决赛颁奖典礼">
</p>

## 项目简介

华为 ICT 大赛的算子与推理类赛题强调 **"功能正确的前提下追求极致性能"**。本仓库整理了整个比赛周期内完成的技术方案、优化过程、核心代码、性能数据与复盘笔记，主要包括：

| 阶段 | 方向 | 核心工作 |
| --- | --- | --- |
| 前期赛道 | Ascend C 算子开发 | `Pdist` p-范数距离算子：Host-Kernel 双层架构、Tiling、向量化、混合精度 |
| 前期赛道 | Ascend C 算子优化 | `modulate_grad`：Double Buffer、三阶段流水线、消除 28 处 `PipeBarrier` |
| 前期赛道 | 推理引擎加速 | Triton Map-Reduce 融合采样算子：Online Softmax、Top-K/Top-P、稀疏重复惩罚 |
| 前期赛道 | LLM 推理优化 | Llama3-8B 集成 FlashAttention + PagedAttention，`msprobe` 逐层精度验证 |
| 总决赛 | 赛题 1 · 高性能计算 | 鲲鹏 920 HPCG 3.1 基线搭建；FFTW / OpenMP / HPCKit 编译与运行调优 |
| 总决赛 | 赛题 2 · Cholesky 算子优化 | Ascend 910B 矩阵分解算子优化，最终答辩方案相对基线 **28.9x** |
| 总决赛 | 赛题 3 · 推理模型优化 | xLLM + Qwen3.5 Hybrid：算子融合、TileLang/Triton、MTP、ACL Graph、Hybrid Cache |
| 总决赛 | 赛题 4 · 算子迁移 | FlashInfer → 昇腾 NPU，基于 Ascend Agent Skills 的七阶段迁移工作流 |
| 总决赛 | 赛题 5 · 模型迁移 | vLLM Ascend 适配 Gemma 4 E2B：Chunked Prefill、Full ACL Graph |

## 核心成果

| 项目 | 指标 | 结果 | 数据来源 |
| --- | --- | --- | --- |
| Cholesky 算子优化（赛题 2） | 相对 baseline 加速 | **28.9x** | 总决赛答辩材料 |
| Cholesky 512×512（个人实测） | Task Duration | **74.71 ms → 40.26 ms**（耗时降低 46.1%，约 1.86x） | `msprof op` 实测 |
| Cholesky V2 指令批处理（个人） | 512×512 耗时 | **69.29 ms → 41.19 ms**（+40.5%） | `msprof op` 实测 |
| `modulate_grad`（个人） | TmSim 仿真耗时 | **14,754 ms → 3,316 ms**（+77.5%） | UT 模式实测 |
| Triton 融合采样算子 | 端到端采样延迟 | **86.6 ms → 3.9 ms**（22.2x） | 提交版 benchmark |
| Llama3-8B 推理优化 | 平均加速 / 长序列加速 | **1.5x / 2.22x**，显存占用降低 40% | 实验报告 |
| xLLM 推理优化（赛题 3） | 单卡 910B1 长上下文 | 支持 **128k+** 长序列推理，吞吐大幅提升 | 总决赛答辩材料 |
| 算力迁移（赛题 4） | 精度与工程化 | 功能 **100% 对齐**，≥30 例精度用例、≥8 例性能用例 | 总决赛答辩材料 |
| 模型迁移（赛题 5） | 吞吐 / TTFT / TPOT | **1159.53 → 1274.00** tokens/s，TTFT 254.9 → 235.9 ms，TPOT 14.42 → 13.12 ms | 总决赛答辩材料 |

> 说明：答辩数据与个人实测数据均在对应文档中明确标注来源，避免混淆。

## 赛题与技术地图

### 前期赛道

| 文档 | 主题 | 关键技术与收获 |
| --- | --- | --- |
| [01 · Pdist 算子开发](docs/01-pdist-ascend-c.md) | p-范数距离算子 | Host-Kernel 架构、Tiling、SIMD 向量化、fp16/fp32 混合精度、特殊 p 值优化 |
| [02 · modulate_grad 性能优化](docs/02-modulate-grad-optimization.md) | 融合反向算子优化 | `TQue` 深度 1→2、3-Stage 流水线、删除 28 处 `PipeBarrier`、性能 77.5% 提升 |
| [03 · Triton 融合采样算子](docs/03-fused-sampler-triton.md) | LLM 推理 Sampler 加速 | Map-Reduce 架构、Online Softmax、寄存器级 Top-K、稀疏 Repetition Penalty |
| [04 · LLM 后处理与融合采样](docs/04-llm-postprocess-notes.md) | 后处理参数与算子融合 | Temperature / Top-K / Top-P / 重复惩罚、算子融合、昇腾 Vector Core 适配 |
| [05 · Llama3-8B 推理优化](docs/05-llama3-inference-optimization.md) | 注意力与 KV Cache 优化 | FlashAttention、PagedAttention、`msprobe` 精度验证、端到端性能剖析 |

### 总决赛挑战赛

| 文档 | 赛题 | 核心方案 |
| --- | --- | --- |
| [06 · 赛题 1 鲲鹏 HPC 优化](docs/06-finals-1-kunpeng-hpc.md) | 高性能计算（鲲鹏） | HPCG 3.1 基线、毕昇编译器、NUMA 绑核、HPCKit/GCC 编译选项、SVE、`-owisdom` |
| [07 · 赛题 2 Cholesky 算子优化](docs/07-finals-2-cholesky-optimization.md) | 算子性能优化（重点） | 计算顺序重排、History-row Tiling + 双缓冲、Axpy 融合、PipeBarrier 精简、容量调优 |
| [08 · 赛题 3 xLLM 推理优化](docs/08-finals-3-xllm-inference.md) | 推理模型性能优化 | 算子融合、TileLang/Triton 自研算子、MTP 投机解码、ACL Graph、Hybrid Cache |
| [09 · 赛题 4 算子迁移](docs/09-finals-4-operator-migration.md) | 算子迁移优化 | Ascend Agent Skills 七阶段工作流、多人并行优化探索、自动化精度/性能测试 |
| [10 · 赛题 5 模型迁移](docs/10-finals-5-model-migration.md) | 模型迁移优化 | vLLM Ascend 适配 Gemma 4 E2B、Chunked Prefill、Full ACL Graph |

## 技术栈

| 层次 | 技术 |
| --- | --- |
| 加速器与工具链 | Ascend 910B / 910B1 NPU、CANN 9.0.0-beta.2、BiSheng Compiler、`msprof`、`msprof op simulator`、`msprobe` |
| 算子开发 | Ascend C（`TQue`、`DataCopyPad`、`PipeBarrier`、`Muls`、`Add`、`Sub`、`ReduceSum`、`Axpy`、Nd2Nz / Fractal 格式、Cube 单元） |
| 推理框架 | xLLM、vLLM / vLLM Ascend、torch-npu、TileLang、Triton |
| 高性能计算（鲲鹏） | HPCG 3.1、MPI（OpenMPI / HyperMPI）、OpenMP、HPCKit 26.0、GCC 2025.12、SVE / NEON、NUMA 绑核 |
| 性能分析 | `PipeUtilization`、`MemoryUB`、`ArithmeticUtilization`、`OpBasicInfo`、火焰图、Roofline 分析 |

## 仓库结构

```text
huawei-ict-competition/
├── README.md                       # 项目总览与导航
├── LICENSE                         # MIT License（文档、脚本与原创代码）
├── NOTICE.md                       # 第三方材料与上游代码授权说明
├── .gitignore                      # 编译产物、性能采集目录、Python 缓存
├── .gitattributes                  # 行尾与二进制文件配置
├── docs/
│   ├── README.md                   # 文档导航
│   ├── 00-overview.md              # 赛事、平台与性能方法论总览
│   ├── 01-pdist-ascend-c.md
│   ├── 02-modulate-grad-optimization.md
│   ├── 03-fused-sampler-triton.md
│   ├── 04-llm-postprocess-notes.md
│   ├── 05-llama3-inference-optimization.md
│   ├── 06-finals-1-kunpeng-hpc.md
│   ├── 07-finals-2-cholesky-optimization.md
│   ├── 08-finals-3-xllm-inference.md
│   ├── 09-finals-4-operator-migration.md
│   ├── 10-finals-5-model-migration.md
│   ├── assets/                     # 获奖证书、奖杯与颁奖典礼照片
│   ├── notes/                      # 原始调优日志与前期笔记（归档）
│   └── reference/                  # 总决赛答辩材料 PDF
├── solutions/
│   ├── README.md
│   ├── cholesky/                   # Ascend C Cholesky 算子核心实现（个人 V2 Batch8 优化版）
│   ├── cholesky-final/             # 按答辩方案重建的最终方案参考实现（非原始提交源码）
│   ├── fused_sampler/              # Triton 融合采样算子（solution / baseline / benchmark）
│   ├── modulate_grad/              # modulate_grad 优化方案与代码变更说明
│   └── pdist/                      # Pdist 算子设计与优化说明
├── benchmarks/
│   ├── README.md                   # 性能结果汇总与指标说明
│   └── data/                       # msprof 导出的 OpBasicInfo / PipeUtilization 等 CSV
└── scripts/
    ├── build_test_cholesky.sh      # 编译、安装、运行 Cholesky 算子示例
    └── profile_cholesky.sh         # 使用 msprof 采集算子性能数据
```

## 快速开始

### 1. Cholesky 算子（Ascend 910B）

前置条件：Ascend 910B NPU、CANN 9.0.0-beta.2、`ops-math-9.0.0-beta.2` 算子工程。

```bash
# 将 solutions/cholesky 下的文件覆盖到 ops-math 工程的 math/cholesky 目录
WORKSPACE=/path/to/workspace bash scripts/build_test_cholesky.sh
```

脚本等价于：

```bash
source /usr/local/Ascend/cann-9.0.0-beta.2/set_env.sh
cd <workspace>/ops-math-9.0.0-beta.2
rm -rf build build_out
bash build.sh --pkg --ops=cholesky --soc=ascend910b -j64
./build_out/cann-ops-math-custom_linux-aarch64.run --install
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0-beta.2/opp/vendors/custom_math/op_api/lib:$LD_LIBRARY_PATH
bash build.sh --run_example cholesky eager cust --vendor_name=custom --soc=ascend910b
```

性能采集：

```bash
WORKSPACE=/path/to/workspace bash scripts/profile_cholesky.sh
```

### 2. Triton 融合采样算子

```bash
cd solutions/fused_sampler
python run_benchmark.py   # 输出本方案平均延迟（需 torch + triton + torch_npu）
python baseline.py        # 输出 PyTorch 原生实现平均延迟
```

## 优化方法论

各赛题共用一套"测量驱动"的优化闭环：

```text
基线跑通 → msprof 采集 → 定位瓶颈 → 提出假设 → 最小改动验证 → 功能/精度回归 → 记录数据 → 下一轮
```

在 Cholesky 算子优化的实践中，这套方法体现为：

1. **先看数据再动手**：通过 `OpBasicInfo.csv`、`PipeUtilization.csv`、`MemoryUB.csv`、`ArithmeticUtilization.csv` 判断算子处于 MTE Bound、Vector Bound 还是 Scalar Bound。
2. **算法层与微架构层联合优化**：Bordered → Right-Looking 消除 `ReduceSum`；用 `Axpy` 融合乘加；用 History-row 重排改善空间局部性。
3. **流水线编排**：Tile 分块 + 双缓冲（`BUFFER_NUM=2`）+ 细粒度同步（`PIPE_MTE2` / `PIPE_V`），让 MTE 与 Vector 并行。
4. **敢于做负优化复盘**：记录 `BUFFER_NUM=2` 未正确实现、标量循环转换、全矩阵 ND2NZ 预转换等导致的回退，并分析根因（例如全量预转换导致 L2 Cache 污染）。
5. **精度是底线**：任何优化后先跑功能用例与残差检查，性能排名只建立在功能正确之上。

## 说明

- 本仓库为个人参赛资料的整理与复盘，**所有官方赛题、参考代码与答辩材料的版权归华为及其赛事组织方所有**。
- `solutions/cholesky` 中的 Kernel / Host / 示例代码基于 `ops-math` 的 `math/cholesky` 参考实现修改而来，遵循 CANN Open Software License Agreement Version 2.0，详见 [NOTICE.md](NOTICE.md)。
- `solutions/cholesky-final` 是根据总决赛答辩方案 5 项优化点重建的参考实现，不是比赛时内网环境中的原始提交源码，也未在 NPU 上重新编译验证；用于呈现最终方案的代码思路。
- 答辩成绩（如 28.9x）来自总决赛答辩材料；个人实测数据来自本地 `msprof op` 运行记录，原始 CSV 已保存在 `benchmarks/data/`。
- 部分前期赛道仅保留了设计文档与关键代码，未归档完整工程（原始算子工程体量较大，请在昇腾社区获取对应版本的 `ops-nn` / `ops-math` 仓库）。

## License

本仓库中原创的文档、脚本与代码采用 [MIT License](LICENSE)。第三方与上游代码适用其原有许可，见 [NOTICE.md](NOTICE.md)。
