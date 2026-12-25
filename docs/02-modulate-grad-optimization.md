# 02 · Ascend C 算子性能优化：modulate_grad

> 原始笔记：
> - [notes/AscendC_modulate_grad_全流程复现与优化指南.md](notes/AscendC_modulate_grad_全流程复现与优化指南.md)
> - [notes/AscendC_modulate_grad_复现环境准备指南.md](notes/AscendC_modulate_grad_复现环境准备指南.md)
> - [notes/QUICK_START-GUIDE.md](notes/QUICK_START-GUIDE.md)

## 1. 赛题要求

- 基于 `modulate_grad` 参考代码优化算子性能；
- 性能优化前后算子功能不变；
- 至少通过 2 个性能测试用例验证；
- 优化方向：流水线优化、Double Buffer 等。

算子位置（上游 `ops-nn` 工程）：

```text
ops-nn-8.5.0/vfusion/modulate_grad/
├── op_host/                      # 算子原型、Tiling、注册
└── op_kernel/modulate_grad.cpp   # Device 侧核心计算（优化主战场）
```

## 2. 环境

| 项目 | 值 |
| --- | --- |
| 硬件 | Ascend 910B4 NPU |
| CANN | 8.5.0-beta.1（容器 `cann_8_5_0_container`） |
| 镜像 | `xllm-npu-gfh:latest` |
| 仿真/测试 | TmSim 仿真 + gtest（op_kernel / op_host / op_api） |

## 3. 基线瓶颈

原始基线实现：

- 所有 `TQue` 队列深度为 1；
- CopyIn → Compute → CopyOut 完全串行阻塞；
- 代码中分布 28 处 `PipeBarrier<PIPE_ALL>` / `PipeBarrier<PIPE_V>`。

结果：AI Core 的计算单元（Vector）与搬运单元（MTE）严重互相等待，硬件利用率低。

TmSim 仿真基线耗时：**14,754 ms**

## 4. 三项核心优化

### 4.1 开启 Double Buffer

将队列深度从 1 提升到 2，使当前 Tile 在计算时可以后台异步搬运下一个 Tile，隐藏 GM 访存延迟。

```cpp
// 优化前：队列深度为 1，只能串行
TQue<TPosition::VECIN, 1> inputQueue_;

// 优化后：深度为 2，开启双缓冲
TQue<TPosition::VECIN, 2> inputQueue_;
TQue<TPosition::VECIN, 2> gradOutputQueue_;
TQue<TPosition::VECIN, 2> scaleQueue_;
TQue<TPosition::VECOUT, 2> gradInputQueue_;
```

### 4.2 三阶段流水线并行

把 CopyIn / Compute / CopyOut 三个阶段安排到不同 Tile 上交叠执行：

```cpp
if (totalTiles >= 2) {
    // Stage 1: 预加载前两个 Tile 的数据
    CopyIn(0, 0);
    CopyIn(1, 1);
    tileIdx = 2;

    // Stage 2: 主流水线循环
    for (int32_t computeIdx = 0; tileIdx < totalTiles; computeIdx++) {
        Compute(computeIdx, computeIdx % 2);   // 计算当前 Tile
        CopyIn(tileIdx, tileIdx % 2);          // 异步搬入后续 Tile
        tileIdx++;
    }

    // Stage 3: 尾部 Tile 搬出
    for (int32_t computeIdx = 0; computeIdx < totalTiles; computeIdx++) {
        int32_t copyOutIdx = computeIdx + 2;
        if (copyOutIdx < totalTiles) {
            CopyOut(copyOutIdx, computeIdx % 2);
        }
    }
}
```

### 4.3 消除 PipeBarrier 同步开销

`PipeBarrier<PIPE_ALL>` 会阻塞所有流水线，直接抹掉 Double Buffer 的异步收益。

依据：Ascend C 的 `DataCopy` 与 `TQue` 的 `EnQue` / `DeQue` 底层已经隐含必要的数据依赖同步，因此删除了代码中多达 **28 处** `PipeBarrier` 调用，让流水线真正跑起来。

## 5. 优化结果

| 状态 | 环境 | 执行耗时 | 提升 |
| --- | --- | --- | --- |
| 基线代码 | TmSim 仿真 | 14,754 ms | - |
| 优化后代码 | TmSim 仿真 | 3,316 ms | **+77.5%** |

> 注：UT / 仿真模式测的是 Kernel 侧微架构行为，提升最明显；端到端 Eager 模式会叠加前端框架开销，实际收益约 30%–50%。

## 6. 完整编译与测试流程

所有操作在 CANN 容器内执行：

```bash
docker exec -it cann_8_5_0_container bash
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh
cd /path/to/ops-nn-8.5.0

# 1. 清理
rm -rf build build_out

# 2. 编译算子包
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j16

# 3. 安装并注册算子
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet

# 4. 运行单元测试
bash build.sh -u --ops=modulate_grad --soc=ascend910b

# 5. 运行 eager 示例
bash build.sh --run_example modulate_grad eager cust --vendor_name=custom --soc=ascend910b
```

## 7. 踩坑记录

| 问题 | 原因 | 解决 |
| --- | --- | --- |
| 运行报 `161001` | 算子未安装 / 未注册 | 执行 `.run` 安装包并验证注册 |
| 运行报 `161002` | 测试用例张量 shape 不对 | 核对 `grad_output` / `input` 为 `[B, L, D]`，`scale` / `shift` 为 `[B, D]` |
| `undefined symbol` | 编译产物没有注册到系统 | 重新编译并安装算子 |
| 编译报 `tileIndex was not declared` | 变量名笔误（`tileDIndex` 误写为 `tileIndex`） | 修正 `CalculateOffsets` 中的偏移变量 |
| `aclrtSetDevice failed. ERROR: 107001` | 测试代码使用 `deviceId=1`，容器只有 0 号 NPU | 将 `deviceId` 改为 0，必要时重启容器 |
| 找不到 `aclnn_modulate_grad.h` | 测试头文件名与源码提供的 `aclnn_modulate_backward.h` 不一致 | 复制 / 软链接为目标头文件名 |
| 安装成功但测试失败 | "安装 ≠ 注册"：安装只是复制文件 | 用头文件、kernel、tiling 配置、动态库符号、实际运行五步验证注册 |

## 8. 复盘

- `TQue` 深度是双缓冲的前提，但仅把深度改成 2 不等于实现了流水线；还需要配合合理的 `AllocTensor` / `EnQue` / `DeQue` 顺序。
- 同步屏障不是越多越安全：在确认 API 已隐含数据依赖后，删除多余的 `PipeBarrier` 是收益最大的改动之一。
- 优化前后都要保证精度一致，并用至少两个用例回归。
