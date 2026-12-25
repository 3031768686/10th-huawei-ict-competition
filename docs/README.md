# 文档导航

本目录收录整个华为 ICT 大赛周期内各赛题 / 赛道的技术整理文档。所有数字均标明来源：**答辩材料** 指总决赛答辩 PDF，**msprof 实测** 指本地采集的 `OpBasicInfo.csv` / `PipeUtilization.csv` 等原始数据，**实验报告** 指当时项目提交的报告。

## 总览

- [00 · 赛事、平台与优化方法论](00-overview.md)

## 前期赛道

| 编号 | 文档 | 主题 | 对应原始笔记 |
| --- | --- | --- | --- |
| 01 | [Pdist 算子开发](01-pdist-ascend-c.md) | Ascend C 距离算子设计与优化 | `notes/Pdist算子开发优化核心思路总结.md` |
| 02 | [modulate_grad 性能优化](02-modulate-grad-optimization.md) | 双缓冲、三阶段流水线与 PipeBarrier 消除 | `notes/AscendC_modulate_grad_*.md` |
| 03 | [Triton 融合采样算子](03-fused-sampler-triton.md) | Map-Reduce 融合 Softmax / Top-K / Top-P | `notes/总结.md` |
| 04 | [LLM 后处理与 Ascend C 融合采样](04-llm-postprocess-notes.md) | 参数机制、Ascend C / Triton 融合采样实现与性能调优 | `notes/后处理方案.md`、`notes/大模型推理后处理与融合采样实现.md` |
| 05 | [Llama3-8B 推理优化](05-llama3-inference-optimization.md) | FlashAttention + PagedAttention + msprobe 验证 | `notes/环境配置.md` |

## 总决赛挑战赛

| 编号 | 文档 | 赛题 | 来源 |
| --- | --- | --- | --- |
| 06 | [鲲鹏 HPC 优化](06-finals-1-kunpeng-hpc.md) | 赛题 1 | 答辩材料 + HPCG 基线笔记 |
| 07 | [Cholesky 算子性能优化](07-finals-2-cholesky-optimization.md) | 赛题 2（核心） | 答辩材料 + 个人调优日志 + msprof 数据 |
| 08 | [xLLM 推理模型性能优化](08-finals-3-xllm-inference.md) | 赛题 3 | 答辩材料 |
| 09 | [算子迁移优化](09-finals-4-operator-migration.md) | 赛题 4 | 答辩材料 |
| 10 | [模型迁移优化](10-finals-5-model-migration.md) | 赛题 5 | 答辩材料 |

## 获奖材料

| 文件 | 说明 |
| --- | --- |
| [assets/award-certificate.png](assets/award-certificate.png) | 第十届华为 ICT 大赛中国总决赛挑战赛 全国三等奖证书（朱添强，郑州大学，求实担当队） |
| [assets/award-trophy.jpg](assets/award-trophy.jpg) | 挑战赛三等奖奖杯 |
| [assets/award-ceremony.jpg](assets/award-ceremony.jpg) | 中国总决赛颁奖典礼合影 |

## 归档目录

- `assets/`：获奖证书、奖杯与颁奖典礼照片
- `notes/`：前期原始笔记与个人调优日志（未加工，保留当时的思考与踩坑过程）
- `notes/team/`：团队其他优化路线的总结（Right-Looking、Cube 等）
- `reference/`：总决赛答辩材料 PDF
