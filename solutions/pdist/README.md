# Pdist 算子开发（Ascend C）

在昇腾 910B 上实现的成对 p-范数距离算子 `pdist`，支持多 p 值与 fp16 / fp32 两种数据类型。

> 说明：本目录保留设计总结与实现思路，完整工程未归档；详细说明见 [docs/01-pdist-ascend-c.md](../../docs/01-pdist-ascend-c.md)。

## 支持的距离

| p | 距离 | 实现要点 |
| --- | --- | --- |
| 0 | Hamming | 非零元素计数 |
| 1 | Manhattan | 绝对值之和 |
| 2 | Euclidean | 平方和开方（默认） |
| >2 | 通用 p-范数 | 快速幂（整数 p 用重复乘法） |
| ∞ | Chebyshev | 最大绝对值 |

## 核心设计

- **Host-Kernel 双层架构**：Host 负责 workspace 分配、参数校验、Kernel 启动；Kernel 负责分块搬运与向量计算；
- **模板化 Kernel**：`PdistKernel<T>` 通过模板特化支持 fp16 / fp32；
- **混合精度**：fp16 输入转 fp32 累加，结果再转回 fp16；
- **Tiling**：按向量维度分块搬入 Local Memory，减少 GM-LM 往返；
- **特殊 p 值优化**：p=0/1/2/∞ 走专门路径，避免通用幂运算；
- **构建**：`ccec` 编译 Kernel 为 `.o`，CMake 构建 Host 动态库。

## Kernel 类结构

```cpp
template <typename T>
class PdistKernel {
public:
    __aicore__ inline void Init();
    __aicore__ inline T ComputePower(T x, int p);
    __aicore__ inline T ComputeRoot(T x);
    __aicore__ inline T ComputeDistance(...);
    __aicore__ inline void Process();
};
```

## 测试覆盖

- Shape：`100×400` ~ `2024×3000`；
- 数据类型：`float16`、`float32`；
- p 值：`0.0`、`1.0`、`2.0`、`3.0`；
- 数值范围：`[-1, 1]`、`[-1000, 1000]`、`[1, 10]`；
- 参考实现：PyTorch、NumPy 双向对比。
