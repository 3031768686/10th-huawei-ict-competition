# Cholesky 最终方案参考实现（根据答辩材料重建）

> 重要声明：本目录代码是依据《第十届华为ICT大赛中国总决赛-挑战赛解决方案》赛题 2 答辩思路，在 `ops-math` 的 `math/cholesky` 参考实现框架上**重建的参考实现**，不是比赛时最终提交的原始源码（原开发环境在内网，未导出）。代码未在 Ascend 910B 上重新编译运行，`28.9x` 为答辩材料中的数据，不是本重建版本的实测结果。

## 为什么要重建

仓库里 [solutions/cholesky/](../cholesky/) 保存的是个人探索阶段的 **V2 Batch8** 优化版（512×512 实测 41.19 ms，`msprof` 数据齐全）。答辩材料中的最终方案（相对 baseline **28.9x**）源码未留存，但 5 项优化思路在答辩 PDF 中有明确描述，因此在现有 kernel 结构上按这 5 点重建了上三角路径的实现。

## 答辩 5 项优化点与本实现的对应

| # | 答辩材料优化点 | 本实现位置 / 做法 |
| --- | --- | --- |
| 1 | `SecondToNRow` 计算顺序调整，History-row 由列主序读取改为行主序读取，改善空间局部性 | 重写 `ProcessTriu` 为按行 right-looking 计算（`SecondToNRowFinal`）；历史行 `U(k, index:N)` 改为一次连续 `DataCopyPad` 读取，不再按列跨步逐元素读取；同时省掉了 `ReduceSum` 点积 |
| 2 | `SecondToNRow` Buffer：History-row Tile 分块 + 双缓冲，减少 GM→UB 搬运次数 | `historyQueue` 使用 `TQue<..., 2>`，每次搬入 `historyTile` 行历史数据，`EnQue / DeQue` 使下一 Tile 的 MTE2 搬运与当前 Tile 的 Vector 计算重叠 |
| 3 | 删除不必要的 Assert 和 PipeBarrier | 每个待求行仅在主元处做一次 `ascendc_assert(pivot > 0)`；内层循环不再使用 `PipeBarrier<PIPE_ALL>`，改为 `PIPE_MTE2` / `PIPE_V` / `PIPE_MTE3` 细粒度屏障 |
| 4 | Ascend C 矢量算子 `Axpy` 替换 `Muls + Add` | 用 `Axpy(rowLocal, hist[r * rowStride], -coeff, vecLen)` 一条融合指令完成 `row += (-coeff) * historyRow`，替代 `Muls(temp, hist, coeff)` + `Sub(row, row, temp)`，省掉临时 buffer 与一次数据读写 |
| 5 | History-row 容量调优 | `InitTriu` 根据 UB 预算 `HISTORY_UB_BUDGET` 与行字节数 `rowStride * sizeof(T)` 自适应计算 `historyTile = min(16, (budget/2) / rowBytes)`，在 UB 容量内尽量多缓存历史行 |

## 算法说明（上三角，A = U^T U）

对第 `index` 行：

```text
row = A[index, index:N] - sum_{k < index} U[k, index] * U[k, index:N]
pivot = row[0]
U[index, index:N] = row / sqrt(pivot)
```

原始 `SecondToNRow` 是左看（left-looking）逐元素求值：对每个元素 `j`，读历史列 `U[0:index, j]` 做点积，访存是跨步的。重建版改为右看（right-looking）按行更新：

- 对每个历史行 `k`：读取连续的 `U[k, index:N]`，用 `Axpy` 把整行从当前行中减掉；
- 历史行按 `historyTile` 行一组搬入 UB，双缓冲掩盖 GM 延迟；
- 不再需要 `ReduceSum`，访存全部是行主序连续访问。

## 文件与集成方式

本目录只包含重建的核心头文件：

```text
cholesky-final/
├── README.md
└── op_kernel/
    └── cholesky.h      # 重建版 Kernel（上三角按答辩思路重写，下三角沿用 V2 Batch8）
```

`op_host/`、`op_api/`、`examples/`、`CMakeLists.txt` 与 `solutions/cholesky/` 保持一致，不需要修改。集成步骤：

```bash
# 1. 将 solutions/cholesky/ 整体合入 ops-math 工程后，用本目录的 cholesky.h 覆盖 kernel 头文件
cp solutions/cholesky/* <workspace>/ops-math-9.0.0-beta.2/math/cholesky/ -r
cp solutions/cholesky-final/op_kernel/cholesky.h <workspace>/ops-math-9.0.0-beta.2/math/cholesky/op_kernel/cholesky.h

# 2. 编译、安装、测试
WORKSPACE=/path/to/workspace bash scripts/build_test_cholesky.sh
```

> 测试用例 `examples/test_aclnn_linalg_cholesky_512.cpp` 默认调用 `aclnnLinalgCholesky(self, false, ...)` 走的是下三角路径（`upper=false`）。验证重建的上三角路径需要将 `upper` 置为 `true`，并同时修改 Kernel 初始化时的 `InitTriu` 路径（`TILING_KEY_TRUE`），或新增对应的测试入口。

## 验证建议

由于是未编译验证的重建代码，合入后请按以下顺序检查：

1. **小矩阵正确性**：先用 3×3、8×8、64×64 与 `torch.linalg.cholesky(A, upper=True)` 对比；
2. **数值范围**：检查非正定输入是否触发断言、是否有 NaN/Inf；
3. **U 结果校验**：验证 `U^T @ U ≈ A`（上三角）与残差；
4. **性能采集**：`msprof op --aic-metrics=PipeUtilization,MemoryUB,ArithmeticUtilization`，对比 `OpBasicInfo.csv` 的 Task Duration 与 `PipeUtilization.csv` 的 `aiv_mte2_ratio`；
5. **边界**：`index = 0` 行、`matSizeN < ALIGN_ELEMS`、`historyTile` 在极小/极大 N 下的取值。

## 需要留意的实现细节

- `DataCopyPadParams` 中 `rightPad = vecLen - len`，用 0 填充尾部，保证 Vector 指令按 32B 对齐长度执行；
- `historyQueue` 深度为 2，`EnQue` 后立即 `DeQue` 是 Ascend C 双缓冲的标准写法，由队列的同步机制实现跨迭代重叠；
- `hist.GetValue(r * rowStride)` 读取历史行首元素作为 `Axpy` 系数，依赖 `DeQue` 的 MTE2 完成同步；
- 写回后加了 `PipeBarrier<PIPE_MTE3>()` 再 `FreeTensor`，避免下一行复用 buffer 时上一次 MTE3 尚未完成（如果性能敏感可改为 VECOUT 队列管理）；
- 下三角路径未按答辩思路改造；如需对称优化，可对下三角按同样的"按行连续读 + Axpy"方式重写，或先转置为上三角计算再写回。

## 授权

本文件基于华为 `ops-math` 的 `math/cholesky` 参考实现修改，遵循 CANN Open Software License Agreement Version 2.0，详见仓库根目录 [NOTICE.md](../../NOTICE.md)。
