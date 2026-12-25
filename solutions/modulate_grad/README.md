# modulate_grad 算子性能优化方案

赛题：基于 `ops-nn-8.5.0/vfusion/modulate_grad` 参考代码做算子性能优化，要求功能不变并通过至少 2 个性能用例。

> 说明：上游 `ops-nn` 工程体量较大未归档，本目录保留优化方案与关键代码变更；完整复现步骤见 [docs/02-modulate-grad-optimization.md](../../docs/02-modulate-grad-optimization.md)。

## 优化前后对比

| 状态 | 环境 | 耗时 | 提升 |
| --- | --- | --- | --- |
| 基线（`TQue` 深度 1 + 28 处 `PipeBarrier`） | TmSim 仿真 | 14,754 ms | - |
| 优化后 | TmSim 仿真 | **3,316 ms** | **+77.5%** |

## 三项核心改动

### 1. Double Buffer

```cpp
// 优化前
TQue<TPosition::VECIN, 1> inputQueue_;

// 优化后
TQue<TPosition::VECIN, 2> inputQueue_;
TQue<TPosition::VECIN, 2> gradOutputQueue_;
TQue<TPosition::VECIN, 2> scaleQueue_;
TQue<TPosition::VECOUT, 2> gradInputQueue_;
```

### 2. 三阶段流水线

```cpp
if (totalTiles >= 2) {
    // Stage 1: 预加载前两个 Tile
    CopyIn(0, 0);
    CopyIn(1, 1);
    tileIdx = 2;

    // Stage 2: 主流水线
    for (int32_t computeIdx = 0; tileIdx < totalTiles; computeIdx++) {
        Compute(computeIdx, computeIdx % 2);
        CopyIn(tileIdx, tileIdx % 2);
        tileIdx++;
    }

    // Stage 3: 尾部搬出
    for (int32_t computeIdx = 0; computeIdx < totalTiles; computeIdx++) {
        int32_t copyOutIdx = computeIdx + 2;
        if (copyOutIdx < totalTiles) {
            CopyOut(copyOutIdx, computeIdx % 2);
        }
    }
}
```

### 3. 删除 28 处 PipeBarrier

`DataCopy` 与 `TQue` 的 `EnQue` / `DeQue` 已隐含必要的依赖同步，原实现中 28 处 `PipeBarrier<PIPE_ALL>` / `PipeBarrier<PIPE_V>` 会阻塞所有流水，直接删除以恢复异步流水。

## 编译与测试（容器内）

```bash
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh
cd <workspace>/ops-nn-8.5.0

rm -rf build build_out
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j16
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet
bash build.sh -u --ops=modulate_grad --soc=ascend910b
bash build.sh --run_example modulate_grad eager cust --vendor_name=custom --soc=ascend910b
```

## 常见问题

| 报错 | 原因 | 解决 |
| --- | --- | --- |
| `161001` | 算子未安装 / 未注册 | 执行 `.run` 安装包 |
| `161002` | 输入 shape 错误 | `input` / `grad_output` 为 `[B, L, D]`，`scale` / `shift` 为 `[B, D]` |
| `undefined symbol` | 算子未注册 | 重新编译并安装 |
| `aclrtSetDevice failed. 107001` | `deviceId=1` 但只有 0 号卡 | 改为 `deviceId=0` 或重启容器 |
| 找不到 `aclnn_modulate_grad.h` | 头文件名与源码不一致 | 复制 / 链接 `aclnn_modulate_backward.h` |
