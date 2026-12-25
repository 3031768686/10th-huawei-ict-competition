# 07 · 总决赛赛题 2：Cholesky 算子性能优化（Ascend 910B）

> 资料来源：
> - 总决赛答辩材料（`reference/第十届华为ICT大赛中国总决赛-挑战赛解决方案.pdf` 第 2 页）
> - 个人调优日志：[ztq1047_44](notes/ztq1047_44-性能调优日志.md)、[ztq11049_41](notes/ztq11049_41-优化进度汇报.md)、[ztq11125_39](notes/ztq11125_39-优化进度汇报.md)、[ztq1124_42](notes/ztq1124_42-性能调优日志.md)
> - 原始性能数据：[benchmarks/data/](../benchmarks/data/)
> - 个人优化版代码：[solutions/cholesky/](../solutions/cholesky/)

## 1. 赛题说明

| 项目 | 内容 |
| --- | --- |
| 赛道 | 总决赛挑战赛 · 赛题 2（算子性能优化） |
| 平台 | 仅使用昇腾服务器，Ascend 910B NPU |
| 算子 | `ops-math/math/cholesky`（对称正定矩阵 Cholesky 分解） |
| CANN 版本 | 9.0.0-beta.2 |
| 参考代码 | <https://gitcode.com/cann/ops-math/tree/9.0.0-beta.2/math/cholesky> |
| 目标 | 在保证功能正确的前提下，获得算子最高性能 |
| 要求 | 1) 优化前后算子功能不变；2) 通过全部功能测试；3) 以指定性能测试用例结果排名 |

测试规模覆盖小矩阵（3×3、64×64）与大矩阵（512×512），性能用 `msprof op` 采集 `OpBasicInfo` / `PipeUtilization` / `MemoryUB` / `ArithmeticUtilization`。

## 2. 环境

| 项目 | 值 |
| --- | --- |
| 宿主机 | EulerOS，ARM64（AArch64），192 核，约 1.5 TB 内存 |
| 容器 | Ubuntu 22.04.5 LTS |
| NPU | Ascend 910B（AI Core，Rated Freq 1850 MHz） |
| CANN | 9.0.0-beta.2（安装路径 `/usr/local/Ascend/cann-9.0.0-beta.2`） |
| 编译器 | BiSheng Compiler（`tools/ccec_compiler/bin/bisheng`） |
| Profiling | `msprof op --aic-metrics=PipeUtilization,MemoryUB,ArithmeticUtilization` |

## 3. 基线实现与瓶颈分析

### 3.1 原始算法

参考实现采用 **Bordered（内积形式）** 分步分解：

```text
L(i,j) = (A(i,j) - Σ_{k=0}^{j-1} L(i,k) * L(j,k)) / L(j,j)
```

Kernel 按列 / 行逐步推进：`FirstColumn` → `FirstRow` → `SecondToNColumn` → `SecondToNRow`。每一步都要：

1. 以带 stride 的 `DataCopyPad` 读取 / 写回 GM；
2. 用 `Mul` + `ReduceSum` 计算点积；
3. 使用大量 `PipeBarrier<PIPE_ALL>` 保证数据依赖；
4. `BUFFER_NUM = 1`，搬运与计算完全串行。

### 3.2 基线性能

| 版本 | 矩阵 | Task Duration | 说明 |
| --- | --- | --- | --- |
| 官方原始基线 V0 | 512×512 | **74.71 ms** | `BUFFER_NUM=1`，含大量 `PipeBarrier`（个人日志） |
| 结构重构版 V1 | 512×512 | **69.29 ms** | 移除全局 Barrier、调整结构（`msprof` 实测） |
| 原始基线 | 64×64 | 633.65 µs | 团队记录（`docs/notes/team/lsd-可行方法.md`） |

### 3.3 瓶颈定位

`msprof` 数据（V1 版本，512×512）：

| 指标 | 数值 | 解读 |
| --- | --- | --- |
| `aiv_vec_time` | 12,991 µs（18.75%） | Vector 计算占比低 |
| `aiv_mte2_time` | 49,309 µs（**71.16%**） | GM → UB 搬运是大头 |
| `aiv_mte3_ratio` | 0.16% | 写回占比很小 |
| `aiv_scalar_time` | 9,814 µs（14.16%） | 标量 / 控制开销偏高 |
| `aiv_scalar_mte2_stall_time` | 8,459 µs | 标量大量时间在等 MTE2 |
| Block Dim | 1 | 单核执行 |

结论：**典型 MTE2 Bound**。数据搬运次数多、跨步访存不连续、标量循环发起大量小块 `DataCopyPad`，是性能的主要限制。

## 4. 最终答辩方案

总决赛答辩材料中，赛题 2 的最终方案在保证精度要求的前提下，相对 Baseline 获得了 **28.9x** 的优化效果，包含 5 个优化点：

| # | 优化点 | 具体做法 | 答辩报告加速 |
| --- | --- | --- | --- |
| 1 | `SecondToNRow` 计算顺序调整 | History-row 读取从列主序改为行主序，改善空间局部性 | 7.63x |
| 2 | `SecondToNRow` Buffer | History-row 做 Tile 分块，增加双缓冲，减少 GM → UB 搬运次数（复杂度较高，需针对昇腾 NPU 适配） | 11.57x |
| 3 | 删除不必要的 Assert 和 PipeBarrier | 减少同步与分支开销，恢复流水线并行 | 2.1x |
| 4 | 使用 Ascend C 矢量算子 `Axpy` 替换 `Muls + Add` | 减少数据搬运次数与同步，提升流水线效率 | 2.8x |
| 5 | History-row 容量调优 | 根据 UB 容量与访存特征调整 History-row 缓存规模 | 5.6x |
| - | **综合效果** | 精度满足要求 | **28.9x** |

亮点总结（答辩材料）：

- 使用 `msprof` 做 profiling，发现 **访存瓶颈** 与 **热点函数**；
- 尝试调整函数内计算顺序即获得明显收益，由此确定后续优化方向；
- 采用昇腾已有的优化算子（`Axpy`）替换组合算子，减少数据搬运与同步次数。

> 注：上表"加速"为答辩材料中各优化点对应的效果记录，其叠加关系并非严格相乘，最终综合结果为 28.9x。

## 5. 个人优化探索：从 74.71 ms 到 40.26 ms

在最终方案形成过程中，围绕"单核性能极限""算法重排""Cube 单元""多核分块"等方向做了大量对照实验。以下均来自个人调优日志与 `msprof` 实测数据。

### 5.1 第一阶段：记忆化流水线优化（512×512）

| 版本 | 优化内容 | 耗时 | 变化 | 状态 |
| --- | --- | --- | --- | --- |
| V0 | 原始基线，`BUFFER_NUM=1`，含 `PipeBarrier` | 74.71 ms | 基准 | 正确 |
| V1 | Double Buffer：`BUFFER_NUM` 1→2 | 73.33 ms | +1.8% | 正确 |
| V11 | 修复上三角清理逻辑 + Vector 更新 | 74.45 ms | 基准正确 | 数值 22.627 |
| V13 | 消除 GM `SetValue`，改为 UB 清理写回 | 73.81 ms | +0.8% | 正确 |
| V20 | 回归单核 + GM-to-GM MatMul 分块 | 69.25 ms | +7.3% | 生效但 Cube 未真正用上 |
| V22 | 大颗粒列更新（480×480×32） | 70.07 ms | -1.1% | 瓶颈在 ND Stride |

**发现**：单纯把 `TQue` 深度改成 2 只带来约 1.8% 收益——真正的瓶颈是 GM 访存模式与数据布局，而不是双缓冲本身。

### 5.2 第二阶段：NZ（Fractal）格式与 Cube 探索

| 版本 | 优化内容 | 耗时 | 变化 | 结论 |
| --- | --- | --- | --- | --- |
| V23 | ND2NZ 预转换 + NZ 格式原生 MatMul | **43.27 ms** | **+38.3%** | NZ 是昇腾矩阵计算的"性能母语" |
| V24 | 大块搬运 + UB 内标量循环转换 | 72.79 ms | **-68.2%** | 严重退化：标量循环是性能杀手 |
| V25 | Stride `DataCopy` 矢量化转换（1024 次） | 69.90 ms | +4.0% | 恢复基准，证明 Stride 有效 |
| V26 | 随算随转 + 局部 NZ 缓存 + 异步 Cube | ~41.5 ms | 大幅提升 | 仍有 NaN 待修 |
| V28 | 8MB Workspace Offset + TransposeB 修复 + NaN 修复 | **40.26 ms** | 数值正确 | 数值 22.627 |

**关键复盘：全矩阵预转换为什么会回退**

- V23（43.27 ms）之后，V25 反而回到 69.90 ms，原因是一开始一次性把 512×512（1 MB）全量转换为 NZ 写入 Workspace 再读回；
- 全量转换刷爆 L2 Cache，后续计算只能从 DDR 读取，同时引入额外全量写 GM 开销；
- 结论：**不要做全矩阵预转换**，应采用"随算随转"（On-the-fly Conversion），只转换当前 Tile，让 Fractal 数据停留在高速缓存中。

### 5.3 第三阶段：指令批处理与流水重叠（`ztq11049_41` 线路）

| 版本 | 优化内容 | 512×512 耗时 | 变化 |
| --- | --- | --- | --- |
| V1 Base | 结构重构 + 移除全局 Barrier | 69.29 ms | 基准（`msprof` 实测） |
| V2 Batch8 | 批量指令下发（`batchRows=8`）+ 精细流水并行 | **41.19 ms** | **+40.5%** |
| V3 Batch32 | 极致批量化（`batchRows=32`） | 41.39 ms | -0.5%（负优化） |

实现要点：

1. **批量指令连发**：把逐行搬运重构为 8 行一组的批量搬运，显著降低 MTE 指令调度频率，消除小碎块搬运导致的硬件"饥饿"；
2. **流水线掩盖**：利用 `PIPE_MTE2` / `PIPE_V` 私有 Barrier，让搬运与向量计算并行，计算被隐藏在下一批数据搬运之后；
3. **指令级精简**：提前计算标量倒数平方根，移除循环内已有标量除法。

`batchRows=8` vs `32` 对比：32 行批量使 UB 单次占用变大、尾块和流水填充开销增加，收益反而变差，说明批量大小需要与 UB 容量、Tile 数平衡，而非越大越好。

### 5.4 第四阶段：Blocked Cholesky + 多核并行（`ztq11125_39` 线路）

- 将 `O(N³)` 的 Panel 更新任务分发到多核（20 核行并行）；
- Blocked 架构减少 `SyncAll` 频率；
- App 层执行时间从 **1.41 s 缩短至 0.56 s**；
- 后续计划在 Blocked 架构上引入 Cube 单元做 Panel 更新（最终与答辩方案的 Tile 分块 + 双缓冲思路一致）。

### 5.5 实测性能汇总（512×512）

| 阶段 | Task Duration | 相对官方基线 | 来源 |
| --- | --- | --- | --- |
| 官方原始 V0 | 74.71 ms | - | 调优日志 |
| 个人 V1（结构重构） | 69.29 ms | -7.3% | `baseline_512_OpBasicInfo.csv` |
| 个人 V2（Batch8 + 流水） | **41.19 ms** | **-44.9%** | `v2_512_OpBasicInfo.csv` |
| 个人 V28（ND2NZ + Cube + 修复） | **40.26 ms** | **-46.1%（1.86x）** | `v28_512_OpBasicInfo.csv` |
| 答辩最终方案（团队） | - | **28.9x** | 答辩材料 |

### 5.6 V1 → V2 的 `msprof` 指标变化

| 指标 | V1 基线（69.29 ms） | V2 Batch8（41.19 ms） | 变化 |
| --- | --- | --- | --- |
| `aiv_vec_time` | 12,991 µs | 12,957 µs | 基本不变 |
| `aiv_vec_ratio` | 18.75% | 31.46% | 提升 |
| `aiv_mte2_time` | 49,309 µs | 40,395 µs | 下降 18.1% |
| `aiv_mte2_ratio` | 71.16% | **98.07%** | 接近打满，确认 **MTE2 Bound** |
| `aiv_mte2_active_bw` | 54.4 GB/s | 66.4 GB/s | +22% |
| `aiv_scalar_time` | 9,814 µs | 6,839 µs | 下降 30.3% |
| `aiv_ub_read_bw_vector` | 29.48 GB/s | 51.51 GB/s | +74.7% |
| `aiv_ub_write_bw_vector` | 9.84 GB/s | 16.54 GB/s | +68.1% |

**解读**：V2 把 Vector 时间基本保持住、同时压缩了搬运和标量开销，MTE2 流水占比被推到 98%。这直接指向下一步优化方向——**减少 GM → UB 的搬运次数 / 重数**，也就是最终方案中的 History-row 重排、Tile 分块 + 双缓冲与容量调优。

## 6. 核心代码解读

个人 Batch8 优化版 Kernel 保存在 [`solutions/cholesky/op_kernel/cholesky.h`](../solutions/cholesky/op_kernel/cholesky.h)。

### 6.1 批量搬运 + 细粒度同步

```cpp
// 每次处理 8 行，平衡 UB 占用与搬运效率
const uint32_t batchRows = 8;
for (uint32_t i = 0; i < matSizeN - index; i += batchRows) {
    uint32_t actualRows = (i + batchRows <= matSizeN - index) ? batchRows : (matSizeN - index - i);

    // 批量搬运当前 8 行
    for (uint32_t r = 0; r < actualRows; r++) {
        DataCopyPad(matRightLocal[r * BASIC_BLOCK / sizeof(T)],
                    outGM[matrixoffset + (index + i + r) * matSizeN],
                    copyParamsMatLocal, padParamsMatLocal);
    }
    PipeBarrier<PIPE_MTE2>();   // 只等待 MTE2，不阻塞其他流水

    // 批量计算
    for (uint32_t r = 0; r < actualRows; r++) {
        Mul(matResultLocal, matLeftLocal, matRightLocal[r * BASIC_BLOCK / sizeof(T)], index);
        ReduceSum<T>(matResultLocal, matResultLocal, matResultLocal, index);
        PipeBarrier<PIPE_V>();  // 只等待 Vector
        matLLocal.SetValue((i + r) * BASIC_BLOCK / sizeof(T), matResultLocal.GetValue(0));
    }
}
```

### 6.2 从全流水同步改为分级同步

- 原来：几乎每一步都用 `PipeBarrier<PIPE_ALL>()`；
- 优化后：读数据后 `PipeBarrier<PIPE_MTE2>()`，计算后 `PipeBarrier<PIPE_V>()`；
- 效果：Vector 与 MTE 可以部分并行，Scalar 不再无谓等待所有流水。

### 6.3 Host 侧 Tiling

`cholesky_tiling.cpp` 中按场景设置核数：

```cpp
if (matrixNumCount == 1 && matSizeN >= 256) {
    needCoreNum = (matSizeN + 31) / 32;
    if (needCoreNum > 20) needCoreNum = 20;   // 910B 常规配置
} else if (matrixNumCount == 1) {
    needCoreNum = 1;
} else {
    needCoreNum = matrixNumCount > 32 ? 32 : matrixNumCount;
}
```

### 6.4 按答辩方案重建的最终方案参考实现

由于最终提交版源码位于内网环境、未能导出，仓库在 [`solutions/cholesky-final/`](../solutions/cholesky-final/) 按答辩材料的 5 项优化点重建了上三角路径（`SecondToNRow`）的参考实现，核心文件为 [`op_kernel/cholesky.h`](../solutions/cholesky-final/op_kernel/cholesky.h)。

| 答辩优化点 | 重建实现 |
| --- | --- |
| `SecondToNRow` 计算顺序调整，History-row 列主序 → 行主序 | `ProcessTriu` 改为按行 right-looking：对每个历史行 `U(k, index:N)` 一次连续 `DataCopyPad` 读取，替代原实现跨步逐元素读列与 `ReduceSum` 点积 |
| History-row Tile 分块 + 双缓冲 | `historyQueue` 使用 `TQue<..., 2>`，每次搬入 `historyTile` 行，`EnQue / DeQue` 让下一 Tile 的 MTE2 搬运与当前 Tile 的 Vector 计算重叠 |
| 删除不必要的 Assert 和 PipeBarrier | 每行仅在主元处做一次 `ascendc_assert(pivot > 0)`；内层循环改用 `PIPE_MTE2` / `PIPE_V` / `PIPE_MTE3` 细粒度屏障，不再使用 `PIPE_ALL` |
| Ascend C `Axpy` 替换 `Muls + Add` | `Axpy(rowLocal, hist[r * rowStride], -coeff, vecLen)` 一条融合指令完成 `row -= coeff * historyRow`，省掉临时 buffer 与一次 `Sub` |
| History-row 容量调优 | `InitTriu` 根据 `HISTORY_UB_BUDGET` 与行字节数自适应计算 `historyTile = min(16, (budget / 2) / rowBytes)` |

数学上从"按元素求内积"改为"按行更新"：

```text
row = A[index, index:N] - Σ_{k < index} U[k, index] * U[k, index:N]
pivot = row[0]
U[index, index:N] = row / sqrt(pivot)
```

> 该重建版本沿用原参考实现的 Host 接口与 `CholeskyTilingData`，但**不是比赛最终提交的原始源码，也未在 Ascend 910B 上重新编译验证**；`28.9x` 仍为答辩材料数据。合入后的验证步骤见 [solutions/cholesky-final/README.md](../solutions/cholesky-final/README.md)。下三角路径（`ProcessTril`）仍沿用个人 V2 Batch8 实现。

## 7. 编译、测试与性能采集

将 `solutions/cholesky/` 下的文件覆盖到 `ops-math-9.0.0-beta.2/math/cholesky/` 对应位置后（若要验证重建的最终方案参考实现，再用 `solutions/cholesky-final/op_kernel/cholesky.h` 覆盖 `op_kernel/cholesky.h`）：

```bash
source /usr/local/Ascend/cann-9.0.0-beta.2/set_env.sh
cd <workspace>/ops-math-9.0.0-beta.2

# 编译
rm -rf build build_out
bash build.sh --pkg --ops=cholesky --soc=ascend910b -j64

# 安装
./build_out/cann-ops-math-custom_linux-aarch64.run --install

# 运行示例
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0-beta.2/opp/vendors/custom_math/op_api/lib:$LD_LIBRARY_PATH
bash build.sh --run_example cholesky eager cust --vendor_name=custom --soc=ascend910b

# 性能采集
msprof op \
  --output=<output_dir> \
  --kernel-name="Cholesky*" \
  --application=<workspace>/ops-math-9.0.0-beta.2/build/test_aclnn_cholesky \
  --aic-metrics=PipeUtilization,MemoryUB,ArithmeticUtilization
```

也可直接使用仓库脚本：

```bash
WORKSPACE=/path/to/workspace bash scripts/build_test_cholesky.sh
WORKSPACE=/path/to/workspace bash scripts/profile_cholesky.sh
```

## 8. 复盘与经验

1. **先 profiling 再优化**：69.29 ms 时 MTE2 已占 71%，V2 之后升到 98%，每一步都由数据驱动下一步方向，而不是凭感觉改代码。
2. **空间局部性收益巨大**：列主序 → 行主序读取（计算顺序重排）是答辩方案中收益最大的单项优化（7.63x），说明跨步访存对 NPU 带宽的杀伤。
3. **Tiling + 双缓冲是处理 MTE Bound 的标准解**：但前提是理解 GM → UB 的真实访存模式，单纯把 `BUFFER_NUM` 改成 2 收益有限。
4. **用融合指令减少搬运和同步**：`Axpy` 替代 `Muls + Add`，一次乘加融合同时减少中间结果和同步。
5. **同步不是越多越安全**：全流水 `PipeBarrier<PIPE_ALL>` 会抹掉并行；确认依赖后改用 `PIPE_MTE2` / `PIPE_V` 等细粒度屏障。
6. **不要做全矩阵预转换**：1 MB 的全量 ND2NZ 会污染 L2 Cache，后续全从 DDR 读，反而变慢——随算随转更好。
7. **标量循环是隐形杀手**：V24 在 UB 内用标量循环做格式转换，性能直接回退 68%。
8. **批量化存在最优值**：`batchRows` 8 有效、32 反而变差，需要结合 UB 容量与流水节奏调参。
9. **精度是底线**：Cube / ND2NZ 路径曾出现 NaN，通过 8 MB Workspace Offset 与 TransposeB 修复后数值才正确；所有优化必须回归功能与数值。
