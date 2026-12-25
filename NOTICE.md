# NOTICE

本仓库包含以下第三方或上游材料，其版权与许可归原作者 / 原组织所有：

## 1. Ascend C Cholesky 算子代码

路径：`solutions/cholesky/`、`solutions/cholesky-final/`

来源：华为 Ascend `ops-math` 仓库 `math/cholesky` 算子（CANN 9.0.0-beta.2）。

`solutions/cholesky` 下的 Kernel、Host 与示例代码基于该参考实现修改而来；`solutions/cholesky-final/op_kernel/cholesky.h` 则是在同一参考实现框架上按答辩材料思路重建的参考代码。两者文件头部均保留原始版权声明，遵循 **CANN Open Software License Agreement Version 2.0**。本仓库对其的收录仅用于参赛过程记录与技术学习，不改变其原有许可。

- 上游地址参考：<https://gitcode.com/cann/ops-math/tree/9.0.0-beta.2/math/cholesky>

## 2. 赛事官方材料

路径：`docs/reference/第十届华为ICT大赛中国总决赛-挑战赛解决方案.pdf`

来源：第十届华为 ICT 大赛中国总决赛挑战赛答辩材料。版权归华为技术有限公司及赛事组织方所有，此处仅作个人参赛复盘引用，不得用于商业用途。

## 3. 文档与笔记

`docs/notes/` 下的原始笔记、调优日志与 `docs/` 下的整理文档均为个人学习与实验记录，部分内容参考了昇腾 CANN 官方文档、华为开发者社区公开资料与相关论文，引用内容版权归原作者所有。

## 4. 获奖材料与照片

路径：`docs/assets/`

第十届华为 ICT 大赛中国总决赛挑战赛全国三等奖证书、奖杯照片与颁奖典礼合影，版权归本人及参赛团队所有，仅用于个人参赛记录展示，不用于商业用途。

## 5. 本仓库原创部分

除上述材料外，本仓库的整理文档、脚本、`solutions/fused_sampler` 中的提交版代码以及 `benchmarks/` 下的实验数据采用 MIT License（见 `LICENSE`）。
