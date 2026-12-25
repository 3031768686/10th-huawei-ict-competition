# Benchmarks

本目录汇总 `msprof op` 采集的 Cholesky 算子性能数据，用于支撑 [docs/07-finals-2-cholesky-optimization.md](../docs/07-finals-2-cholesky-optimization.md) 中的分析与结论。

## 硬件与配置

| 项目 | 值 |
| --- | --- |
| NPU | Ascend 910B |
| CANN | 9.0.0-beta.2 |
| 测试矩阵 | 512 × 512，Float32，Batch = 1 |
| 核数（Block Dim） | 1（Vector Core） |
| 额定频率 | 1850 MHz |
| 采集命令 | `msprof op --aic-metrics=PipeUtilization,MemoryUB,ArithmeticUtilization` |

## 性能汇总

| 版本 | Task Duration | 相对基线 | 数据文件 |
| --- | --- | --- | --- |
| 官方原始基线 V0 | 74.71 ms | - | （个人日志记录，见 `docs/notes/`） |
| 个人 V1（结构重构） | 69.29 ms | -7.3% | `data/baseline_512_*.csv` |
| 个人 V2（Batch8 + 流水） | **41.19 ms** | **-40.5%** | `data/v2_512_*.csv` |
| 个人 V28（ND2NZ + Cube） | **40.26 ms** | **-46.1%** | `data/v28_512_OpBasicInfo.csv` |
| 总决赛答辩方案（团队） | - | **28.9x**（答辩数据） | `docs/reference/` |

> 28.9x 来自总决赛答辩材料，没有对应的原始 `msprof` CSV；`solutions/cholesky-final/` 中的答辩思路重建版尚未在 NPU 上采集性能数据。

## V1 → V2 关键指标对比

| 指标 | V1（69.29 ms） | V2（41.19 ms） | 说明 |
| --- | --- | --- | --- |
| `aiv_vec_time` | 12,991 µs | 12,957 µs | Vector 时间基本不变 |
| `aiv_vec_ratio` | 18.75% | 31.46% | 计算占比提升 |
| `aiv_mte2_time` | 49,309 µs | 40,395 µs | 搬运时间下降 |
| `aiv_mte2_ratio` | 71.16% | **98.07%** | 确认 MTE2 Bound |
| `aiv_mte2_active_bw` | 54.41 GB/s | 66.41 GB/s | +22.0% |
| `aiv_scalar_time` | 9,814 µs | 6,839 µs | -30.3% |
| `aiv_ub_read_bw_vector` | 29.48 GB/s | 51.51 GB/s | +74.7% |
| `aiv_ub_write_bw_vector` | 9.84 GB/s | 16.54 GB/s | +68.1% |
| `aiv_scalar_mte2_stall_time` | 8,459 µs | 21,164 µs | 标量更多时间在等 MTE2，再次印证搬运瓶颈 |

## 数据文件说明

| 文件 | 内容 |
| --- | --- |
| `data/baseline_512_OpBasicInfo.csv` | V1 基线算子类型、Task Duration、Block Dim、频率 |
| `data/baseline_512_PipeUtilization.csv` | V1 各流水线耗时与占比 |
| `data/baseline_512_MemoryUB.csv` | V1 UB 读写带宽 |
| `data/baseline_512_ArithmeticUtilization.csv` | V1 Vector 计算利用率 |
| `data/v2_512_OpBasicInfo.csv` | V2 Batch8 算子基础信息（Task Duration 41,193.7 µs） |
| `data/v2_512_PipeUtilization.csv` | V2 流水线利用率（MTE2 ratio 98.07%） |
| `data/v2_512_MemoryUB.csv` | V2 UB 带宽（读 51.51 GB/s、写 16.54 GB/s） |
| `data/v2_512_ArithmeticUtilization.csv` | V2 Vector 利用率（fp32 ratio 26.57%，FOPS 399,146,592） |
| `data/v28_512_OpBasicInfo.csv` | V28 Cube 路线 Task Duration 40,258.4 µs |

## 如何用自己的环境复现

```bash
WORKSPACE=/path/to/workspace bash scripts/build_test_cholesky.sh
WORKSPACE=/path/to/workspace bash scripts/profile_cholesky.sh
```

采集完成后在输出目录查看：

- `OpBasicInfo.csv`：先看 Task Duration 与 Block Dim；
- `PipeUtilization.csv`：判断 Vector / MTE2 / MTE3 / Scalar 谁是瓶颈；
- `MemoryUB.csv`：看 UB 读写带宽是否打满；
- `ArithmeticUtilization.csv`：看计算利用率。

> 数据来源说明：`baseline_512_*`、`v2_512_*`、`v28_512_*` 来自本地运行的 `msprof op` 原始 CSV；`74.71 ms`、`28.9x` 等来自个人调优日志与总决赛答辩材料，已在文档中标明。
