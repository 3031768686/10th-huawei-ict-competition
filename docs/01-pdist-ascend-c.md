# 01 · Ascend C 算子开发：Pdist p-范数距离算子

> 原始笔记：[notes/Pdist算子开发优化核心思路总结.md](notes/Pdist算子开发优化核心思路总结.md)

## 1. 任务目标

在昇腾 910B NPU 上使用 Ascend C 实现 `pdist`（成对 p-范数距离）算子，在保证精度的前提下支持多种距离类型与数据类型。

支持的 p 值与对应距离：

| p 值 | 距离类型 | 计算方式 |
| --- | --- | --- |
| `p = 0` | Hamming 距离 | 非零元素计数 |
| `p = 1` | Manhattan 距离 | 绝对值之和 |
| `p = 2`（默认） | Euclidean 距离 | 平方和开方 |
| `p > 2` | 通用 p-范数 | $(\sum \lvert x_i - y_i \rvert^p)^{1/p}$ |
| `p = ∞` | Chebyshev 距离 | 最大绝对值 |

数据类型支持 `float16` 与 `float32`。

## 2. 整体架构

采用昇腾算子典型的 **Host-Kernel 双层架构**：

```text
┌─────────────────────────────────────────────┐
│  Host 侧                                     │
│  - 内存分配（workspace）                      │
│  - 参数校验与传递                             │
│  - Tiling 计算                                │
│  - Kernel 启动                                │
├─────────────────────────────────────────────┤
│  Kernel 侧（NPU AI Core）                     │
│  - 初始化参数与 Local Memory 缓冲区            │
│  - 分块搬运 GM → UB                           │
│  - 向量化距离计算                              │
│  - 结果写回 GM                                │
└─────────────────────────────────────────────┘
```

### 工程结构

```text
pdist/
├── op_host/          # Host 侧接口、内存管理与 Kernel 启动
├── op_kernel/        # Device 侧核心计算逻辑
├── test/             # 正确性与性能测试
└── scripts/          # 编译脚本（ccec + CMake）
```

### Kernel 核心类

```cpp
template <typename T>
class PdistKernel {
public:
    __aicore__ inline void Init();             // 初始化参数与缓冲区
    __aicore__ inline T ComputePower(T x, int p);  // p 值特化的幂运算
    __aicore__ inline T ComputeRoot(T x);      // 根运算
    __aicore__ inline T ComputeDistance(...);  // 两个向量之间的距离
    __aicore__ inline void Process();          // 遍历所有向量对
};
```

## 3. 精度设计

| 策略 | 说明 |
| --- | --- |
| fp16 → fp32 计算 | Kernel 内使用 float32 做中间累加，避免 fp16 累加溢出与精度损失 |
| 结果转回 fp16 | 最终结果按目标 dtype 输出，与参考实现对比 |
| epsilon 保护 | 使用 `1e-8` 避免除零与开方溢出 |
| p 值特化 | 不同 p 值使用专门实现，避免通用幂运算的误差和开销 |

测试覆盖：

- 多维规模：`100×400` 到 `2024×3000`
- 两种 dtype：`float16`、`float32`
- 多种 p 值：`0.0`、`1.0`、`2.0`、`3.0`
- 多组数值范围：`[-1, 1]`、`[-1000, 1000]`、`[1, 10]`
- 与 PyTorch、NumPy 参考结果对比验证

## 4. 性能优化策略

### 4.1 算法层：特殊 p 值专门优化

- `p = 2` 直接使用平方运算，避免通用幂运算（`pow`）的高开销。
- `p = 0/1/∞` 分别走计数、绝对值和、最大值路径，不做冗余的通用计算。
- 整数 p 值使用快速幂（重复乘法 + 平方）代替通用 `pow`。

### 4.2 计算层：向量化与并行化

- 利用 NPU 的 SIMD 向量计算能力，一次处理多个元素。
- 在 Ascend C 并行编程模型下实现数据并行与任务并行。
- 合并访存操作，减少 GM 与 Local Memory 之间的数据传输次数。

### 4.3 存储层：Tiling 分块

```text
大向量 ──► 按维度切分为若干 Tile ──► 逐块搬入 Local Memory ──► 计算 ──► 写回
```

- 根据向量维度与硬件特性动态调整分块大小，提高缓存命中率。
- 减少 GM-LM 往返次数，降低访存延迟。
- 优化数据加载顺序，提升局部性。

### 4.4 编译与构建

- 使用 `ccec` 将 Ascend C Kernel 编译为 `.o`：`pdist_kernel.o`、`pdist_float_kernel.o`。
- Host 侧通过 CMake 构建为动态库。
- 工程目录结构参考 Ascend C 算子中级认证规范（`op_host/`、`op_kernel/`、`test/`、`scripts/`）。

## 5. 收获与复盘

- **双层架构理解**：Host 负责内存与调度，Kernel 负责计算，二者通过参数与 workspace 解耦。
- **数据类型特化**：模板 `PdistKernel<T>` 同时覆盖 fp16 / fp32，编译期特化避免运行时分支。
- **精度与性能的平衡**：fp32 累加 + fp16 输出是昇腾算子常用的混合精度手段。
- **测试先行**：PyTorch / NumPy 双参考 + 多 shape / 多范围覆盖，能尽早暴露 Tiling 边界问题。

> 该赛道仅保留设计总结与核心思路，完整工程需在昇腾社区对应版本 `ops-nn` 工程中构建。
