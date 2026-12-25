# Notes（原始笔记归档）

本目录保存比赛过程中形成的原始笔记、调优日志与团队方案总结，未做结构化改写，保留当时的思考过程、命令与数据。

## 文件索引

| 文件 | 对应阶段 |
| --- | --- |
| `Pdist算子开发优化核心思路总结.md` | 前期 · Pdist 算子开发 |
| `AscendC_modulate_grad_全流程复现与优化指南.md` | 前期 · modulate_grad 性能优化 |
| `AscendC_modulate_grad_复现环境准备指南.md` | 前期 · 环境搭建 |
| `QUICK_START-GUIDE.md` | 前期 · 算子编译/安装/测试速查 |
| `modulate_grad 算子开发流程总结.md` | 前期 · modulate_grad 开发流程 |
| `mudulate_grad目录分析.md` | 前期 · ops-nn 工程目录分析 |
| `Ascend C 算子性能分析与优化速查手册.md` | 通用 · 性能分析方法论 |
| `总结.md` | 前期 · Triton 融合采样提交方案 |
| `后处理方案.md` | 前期 · LLM 后处理参数机制与算子融合 |
| `大模型推理后处理与融合采样实现.md` | 前期 · Ascend C / Triton 融合采样算子实现、ATC 编译与 vLLM 集成 |
| `环境配置.md` | 前期 · Llama3-8B 推理优化实验报告 |
| `赛题路线.md` | 决赛 · 赛题 1 HPCG 备考路线 |
| `总结hpcg3.1.md` | 决赛 · 鲲鹏 HPCG 3.1 基线搭建 SOP |
| `鲲鹏devkit.md` | 决赛 · Kunpeng DevKit / Hyper Tuner 使用 |
| `hardware_info.md` | 早期 · 硬件环境探测（x86 本地机） |
| `environment_summary.md` | 训练/开发服务器环境信息 |
| `ztq1047_44-性能调优日志.md` | 决赛赛题 2 · Cholesky 调优日志（V0–V23） |
| `ztq1124_42-性能调优日志.md` | 决赛赛题 2 · Cholesky 调优日志（V26–V29） |
| `ztq11049_41-优化进度汇报.md` | 决赛赛题 2 · Cholesky 指令批处理与流水优化 |
| `ztq11125_39-优化进度汇报.md` | 决赛赛题 2 · Cholesky Blocked + 多核探索 |
| `team/lsd-可行方法.md` | 决赛赛题 2 · Right-Looking 算法优化总结 |
| `team/sjq-优化总结.md` | 决赛赛题 2 · 双缓冲 / 多核 / Cube 方向总结 |

## 阅读建议

- 想看完整优化脉络：先读 `docs/07-finals-2-cholesky-optimization.md`，再对照本目录中的调优日志；
- 想看原始 profiling 数字：查看 `benchmarks/data/`；
- 本目录记录各阶段的实现方案、实验过程与性能数据，整理后的文档见 `docs/` 下对应章节；
- 归档笔记中的相对链接指向原始实验环境的路径（如 `../ops-nn-v8.5.0-development-summary.md`、`.trae/skills/...`），在本仓库中可能无效，仅保留作上下文参考。
