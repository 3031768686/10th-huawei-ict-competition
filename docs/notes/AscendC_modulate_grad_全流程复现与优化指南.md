# Ascend C 算子 (`modulate_grad`) 全流程开发、优化与复现指南

> 📢 **重要提示：关于路径的说明**
>
> 本文档中所有的 `/songdata/song/ztq` 均为**原始环境路径（仅作示例）**。
> 请在复现操作时，将其统一替换为你自己服务器上的实际绝对路径（例如 `/home/user/workspace`）。

## 1. 背景与目标
本文档旨在完整记录 `modulate_grad` 算子从基线运行、性能瓶颈分析到极致性能优化的全过程。通过本文档，团队成员可以完全复现算子的编译、运行、测试流程，并深刻理解 Ascend C 算子的三大核心优化手段（Double Buffer、流水线并行、PipeBarrier 消除），最终实现 **77.5%** 的仿真环境性能提升。

## 2. 环境准备与算子注册机制
### 2.1 运行环境
- **平台**: Docker 容器化环境 (`cann_8_5_0_container`，使用镜像 `xllm-npu-gfh:latest`)
- **CANN 版本**: CANN 8.5.0
- **硬件模式**: 真实 910B4 NPU 硬件环境 (Host + Device)

### 2.2 算子注册与工程结构
算子的核心代码位于容器内的 `/songdata/song/ztq/ops-nn-8.5.0/vfusion/modulate_grad/` 目录下：
- `op_host/`: 包含算子的原型定义与 Tiling（数据切分）逻辑，负责算子在 Host 侧的注册（如输入输出 shape、dtype 的推导）。
- `op_kernel/modulate_grad.cpp`: 运行在 NPU AI Core 上的 Device 侧核心计算逻辑，也是我们**性能优化的主战场**。

---

## 3. 基线版本（优化前）的编译与运行

### 3.1 进入 Docker 容器并加载环境
**注意：必须在配置好的 Docker 容器内执行以下所有操作！切勿在物理机直接运行。**

依次执行以下命令进入环境：
```bash
# 1. 进入之前搭建好的特权 Docker 容器
#    执行后注意观察提示符是否变化（Welcome 欢迎信息出现即为成功进入容器）
docker exec -it cann_8_5_0_container bash

# 2. 在容器内加载 CANN 环境变量（非常重要，否则找不到编译工具）
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh
```

**如何判断是否已成功进入容器？**
执行第1步后，终端会打印 `Welcome to 5.10.0...` 等欢迎信息，且提示符会变化。此时你已经在容器内，**不要**再次执行 `docker exec`，后续的所有 `cp`、`cd` 和 `bash` 命令都请在这个终端内继续执行。

### 3.2 查看并理解当前代码状态
当前容器内 `/songdata/song/ztq/ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp` 已经**是优化后的版本**（队列深度为2，含流水线并行逻辑）。

如果你需要复现"基线版本"的性能（~14,754 ms），需要先把代码回滚到优化前的状态，步骤如下。

### 3.3 回滚到基线版本（用于复现对比）
在**容器内**执行以下命令，将当前优化版代码备份，并替换为**真正的原始基线版本**：
```bash
# 1. 备份当前的优化版本
cp /songdata/song/ztq/ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp \
   /songdata/song/ztq/modulate_grad_optimized_current.cpp  # <--- 请替换此处的两处路径

# 2. 用真正的基线版本覆盖当前文件
cp /songdata/song/ztq/ops-nn-8.5.0-backup/modulate_grad/op_kernel/modulate_grad.cpp \
   /songdata/song/ztq/ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp  # <--- 请替换此处的两处路径
```

**注意：真正的基线版本具有 Queue 深度为 1 且包含 28 个 PipeBarrier，会产生约 14,754 ms 的基线性能。**

### 3.4 编译与运行基线版本 (UT模式)
在**容器内**继续执行编译测试：

```bash
# 1. 进入算子工程的根目录
cd /songdata/song/ztq/ops-nn-8.5.0  # <--- 请替换这里的路径

# 2. 清理旧产物并编译运行测试脚本
rm -rf build build_out
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j64
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet
bash build.sh -u --ops=modulate_grad --soc=ascend910b
```

**基线性能表现**：
在 TmSim 仿真环境下，基线代码的执行时间约为 **14,754 ms**。
**瓶颈分析**：基线代码采用了最基础的串行执行逻辑（CopyIn -> Compute -> CopyOut 完全阻塞），且 Queue 深度为 1，AI Core 的计算单元（Cube/Vector）和搬运单元（MTE）处于严重的闲置等待状态。

### 3.5 恢复为优化版本（复现优化后性能）
基线测试完成后，想恢复优化版本来验证优化效果，在**容器内**执行以下命令：
```bash
# 1. 用优化版代码覆盖回去
cp /songdata/song/ztq/modulate_grad_optimized_current.cpp \
   /songdata/song/ztq/ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp  # <--- 请替换此处的两处路径

# 2. 重新编译测试
rm -rf build build_out
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j64
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet
bash build.sh -u --ops=modulate_grad --soc=ascend910b
```

---

## 4. 核心优化全过程（实战讲解）

为了打破串行瓶颈，我们对 `op_kernel/modulate_grad.cpp` 进行了深度重构，主要应用了以下三大优化策略：

### 优化一：开启 Double Buffer (双缓冲)
将所有的 `TQue`（队列）深度从 1 提升到 2。这允许 AI Core 在处理当前数据块（Tile）的计算时，后台异步搬运下一个数据块，隐藏内存访问延迟。
**代码修改**：
```cpp
// 优化前
TQue<TPosition::VECIN, 1> inputQueue_;

// 优化后
TQue<TPosition::VECIN, 2> inputQueue_;      // 开启 Double Buffer
TQue<TPosition::VECIN, 2> gradOutputQueue_; // 开启 Double Buffer
TQue<TPosition::VECIN, 2> scaleQueue_;      // 开启 Double Buffer
TQue<TPosition::VECOUT, 2> gradInputQueue_; // 开启 Double Buffer
```

### 优化二：实现 3-Stage 流水线并行 (Pipeline)
打破原来的同步阻塞循环，将数据的搬入（CopyIn）、计算（Compute）和搬出（CopyOut）在不同的 Tile 上交叠执行。
**代码修改**（`Process` 函数核心逻辑重构）：
```cpp
if (totalTiles >= 2) {
    // Stage 1: 预加载前两个 Tile 的数据
    CopyIn(0, 0);           // 加载 Tile 0 到 Buffer 0
    CopyIn(1, 1);           // 加载 Tile 1 到 Buffer 1
    tileIdx = 2;

    // Stage 2: 核心流水线循环
    for (int32_t computeIdx = 0; tileIdx < totalTiles; computeIdx++) {
        Compute(computeIdx, computeIdx % 2);    // 计算当前 Tile
        CopyIn(tileIdx, (tileIdx % 2));         // 异步搬入未来的 Tile
        tileIdx++;
    }

    // Stage 3: 处理尾部数据的搬出
    for (int32_t computeIdx = 0; computeIdx < totalTiles; computeIdx++) {
        int32_t copyOutIdx = computeIdx + 2;
        if (copyOutIdx < totalTiles) {
            CopyOut(copyOutIdx, computeIdx % 2);
        }
    }
}
```

### 优化三：消除灾难性的指令同步开销 (PipeBarrier)
在早期的代码中，开发者为了保证数据正确性，滥用了 `PipeBarrier<PIPE_ALL>` 和 `PipeBarrier<PIPE_V>`。
- **原理解析**：`PipeBarrier` 会强制阻塞 AI Core 的所有流水线，直到之前的指令全部完成。这直接抹杀了 Double Buffer 带来的所有异步优势。
- **优化动作**：由于 Ascend C 的 `DataCopy` 和 `Queue` 出入队 API 底层已经隐式包含了必要的数据依赖同步，我们**大胆删除了代码中多达 28 处的 `PipeBarrier` 调用**。

---

## 5. 优化后的编译、运行与性能验证

### 5.1 性能对比与复现确认
观察控制台输出的 gtest 耗时统计：

| 状态 | 环境 | 执行耗时 (ms) | 提升比例 |
| :--- | :--- | :--- | :--- |
| **基线代码** | TmSim 仿真 | ~ 14,754 ms | - |
| **优化后代码** | TmSim 仿真 | ~ 3,316 ms | **+ 77.5%** |

**为什么能取得如此巨大的提升？**
虽然端到端 Eager 模式下的前端框架开销会稍微稀释总体提升（预计真实提升在 30%-50%），但通过 UT 模式（Unit Test）测出的 Kernel 侧数据，真实反映了我们在微观硬件层面的极限压榨：消除了 28 个 Barrier 并引入了流水线，使得 AI Core 硬件计算资源被充分激活。

### 5.2 常见编译报错及修复
在之前的版本中，如果在执行 `build.sh` 时遇到如下报错：
```text
error: ‘tileIndex’ was not declared in this scope; did you mean ‘tileLIndex’?
```
**原因及修复**：这是因为在计算数据偏移量（`CalculateOffsets`）时发生了变量名笔误。将 `modulate_grad.cpp` 中第 285 行附近的 `d_block_offset = tileIndex * MAX_TILE_LENGTH;` 修改为正确的 `d_block_offset = tileDIndex * MAX_TILE_LENGTH;` 即可解决。**目前最新代码已修复该问题**，如果你是从当前工程直接拉取的代码，则不会再遇到。

## 6. 团队复现 Checklist
1. **拉取代码**：确保拿到的是包含双缓冲和 Pipeline 重构的最新 `modulate_grad.cpp`。
2. **环境确认**：切忌在物理机执行，请使用以下命令进入环境：
   ```bash
   docker exec -it cann_8_5_0_container bash
   source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh
   ```
3. **编译执行**：请在容器内执行以下命令，确认耗时是否落在 3300ms 左右：
   ```bash
   cd /songdata/song/ztq/ops-nn-8.5.0  # <--- 请替换这里的路径
   rm -rf build build_out
   bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j64
   ./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet
   bash build.sh -u --ops=modulate_grad --soc=ascend910b
   ```
4. **性能验证体验**：可尝试将 `TQue` 深度改回 1，或者手动加回 `PipeBarrier<PIPE_ALL>`，重新编译运行，你们会直观地看到耗时重新飙升回 14000ms+，借此可以深刻体会这些优化策略的威力。