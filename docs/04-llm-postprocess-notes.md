# 04 · LLM 后处理与 Ascend C 融合采样算子

> 原始记录：[notes/后处理方案.md](notes/后处理方案.md)、[notes/大模型推理后处理与融合采样实现.md](notes/大模型推理后处理与融合采样实现.md)
>
> 本篇记录面向昇腾 910B 的 LLM 后处理优化实现：围绕 Temperature、Top-K、Top-P、Repetition Penalty 参数，将多步后处理融合为 Ascend C Kernel 与 Triton 算子，并给出 ATC 编译、vLLM 集成、性能数据、容错降级与验收方案。

## 1. 后处理在推理链路中的位置

```text
输入文本 → Tokenization → 前向计算 → Logits [B, S, V] → 后处理 → 采样解码 → Token 映射 → 输出
                                                        │
                                      Temperature / Repetition Penalty
                                      Top-K / Top-P / Softmax / 采样
```

在 128K 大词表场景下，后处理涉及大量向量运算和动态筛选，内存带宽开销占比高，是推理性能优化的重要靶点。

## 2. 核心参数的数学原理

### 2.1 Temperature

```text
scaled_logits = logits / temperature
```

- `T = 1.0`：保持原始分布；
- `T < 1.0`：压缩分布熵，强化高概率 token（更确定）；
- `T > 1.0`：扩大分布熵，生成更随机（更多样）。

### 2.2 Top-K

按概率降序排序，仅保留前 K 个 token，其余置 `-inf`，再对保留集合重新归一化。K 固定，优点是简单高效，缺点是无法自适应分布形状。常用值 10–100。

### 2.3 Top-P（核采样）

按概率降序累加，直到累计概率达到阈值 P，保留最小集合后重新归一化。相对 Top-K 的优势是候选集大小随分布动态变化。

### 2.4 Repetition Penalty

```text
logits[t] = logits[t] / penalty   if logits[t] > 0
logits[t] = logits[t] * penalty   if logits[t] <= 0
```

对已出现的 token 施加惩罚，抑制重复生成。

### 2.5 参数协同

| 场景 | Temperature | Top-K | Top-P | Repetition Penalty |
| --- | --- | --- | --- | --- |
| 代码 / 事实问答 | 0.2–0.4 | 30–50 | 0.85–0.9 | 1.2–1.3 |
| 对话 / 摘要 | 0.6–0.7 | 50–80 | 0.9–0.92 | 1.05–1.15 |
| 创意写作 | 0.8–1.0 | 70–100 | 0.92–0.95 | 1.0–1.1 |
| 基准 / 确定性评测 | 0.0 | - | - | 1.0（贪婪解码） |

## 3. 为什么需要融合

分步实现的读写放大：

```python
scaled_logits = logits / temperature      # 读 V，写 V
probs = softmax(scaled_logits)            # 读 V，写 V
topk_probs, topk_idx = topk(probs, k)     # 读 V，写 K
sorted_probs = sort(topk_probs)           # 读 K，写 K
cumulative = cumsum(sorted_probs)         # 读 K，写 K
filtered = sorted_probs * mask            # 读 K，写 K
normalized = filtered / filtered.sum()    # 读 K，写 K
```

其中 `V` 维度的每一步读写都占绝对大头。融合算子把逐元素操作（缩放、Softmax 统计）在片上寄存器 / SRAM 中一次性完成，使大张量只读一次、只写一次；分步实现的 `5MN + MK` 读与 `3MN + 3MK` 写被压缩到约一次 `logits` 读取，内存访问量减少约 75%。

## 4. 昇腾 NPU 融合采样实现

### 4.1 Ascend C Kernel

实现要点：

- 以 Vector Core 作为核心计算单元，按词表分块（tile）搬入 UB；
- 在 UB / 寄存器内完成温度缩放、局部 max / sum 统计；
- 分块局部 Top-K 后归并到全局 Top-K；
- 结果直接写回 GM，避免中间张量驻留；
- 内存对齐到 32B、UB buffer 分块（约 1024 vocab / tile）、`TQue` 入队 / 出队依赖同步。

核心 Kernel 使用昇腾 910B Vector Core 原生指令完成排序、Top-K、随机数生成与局部结果归并：

```cpp
// Vector Core 原生 Top-K：硬件排序指令 + 局部候选写入 UB
__aicore__ inline void VectorTopK(
    LocalTensor<float16> input,
    int32_t input_size,
    int32_t k,
    LocalTensor<float32> top_vals,
    LocalTensor<int32_t> top_idxs
) {
    // 1. 启用 Vector Core 排序指令（硬件加速，降序）
    __asm__ volatile (
        "vsort.v2f16 %0, %1, %2, 0x01;"
        : "=v"(input)
        : "v"(input), "n"(input_size)
    );

    // 2. 提取 Top-K 值与索引
    for (int32_t i = 0; i < k && i < input_size; i++) {
        top_vals[i] = static_cast<float32_t>(input[i]);
        top_idxs[i] = i;
        __asm__ volatile (
            "vld1.v1f32 %0, [%1];"
            "vst1.v1f32 [%2], %0;"
            :
            : "v"(top_vals[i]), "r"(input + i), "r"(top_vals + i)
        );
    }
}

// 昇腾 910B 内置 RNG 硬件单元（ACLRNG），替代软件伪随机
__aicore__ inline float32_t HardwareRNG(uint64_t* state) {
    uint64_t rand_raw;
    __asm__ volatile (
        "rng.gen %0, %1;"
        : "=r"(rand_raw)
        : "r"(*state)
    );
    *state = rand_raw;
    return static_cast<float32_t>(rand_raw) / static_cast<float32_t>(0xFFFFFFFFFFFFFFFFULL);
}

// 局部 Top-K 归并到全局 Top-K：硬件二分查找插入 + 内存移位
__aicore__ inline void MergeIntoGlobalTopK(
    LocalTensor<float32_t> local_vals,
    LocalTensor<int32_t> local_idxs,
    int32_t local_k
) {
    for (int32_t i = 0; i < local_k; i++) {
        int32_t pos = 0;
        __asm__ volatile (
            "vbsr.v1i32 %0, %1, %2, %3;"
            : "=r"(pos)
            : "v"(sorted_vals_ub), "v"(local_vals[i]), "n"(MAX_TOP_K)
        );
        if (pos < MAX_TOP_K) {
            __asm__ volatile (
                "vsl.v1f32 %0, %1, %2, %3;"
                : "=v"(sorted_vals_ub)
                : "v"(sorted_vals_ub), "n"(pos), "n"(MAX_TOP_K - pos - 1)
            );
            __asm__ volatile (
                "vsl.v1i32 %0, %1, %2, %3;"
                : "=v"(sorted_idxs_ub)
                : "v"(sorted_idxs_ub), "n"(pos), "n"(MAX_TOP_K - pos - 1)
            );
            sorted_vals_ub[pos] = local_vals[i];
            sorted_idxs_ub[pos] = local_idxs[i];
        }
    }
}
```

### 4.2 ATC 编译与算子打包

通过算子描述文件与 ATC 编译为可加载的 `.om` 算子，支持 `batch_size = 1/8/16/32/64` 动态 batch：

```bash
INPUT_SHAPE="logits:-1,32768;params:2;top_k:1;seed:-1"
DYNAMIC_DIMS="batch_size=1,8,16,32,64"
SOC_VERSION="Ascend910B"
OUTPUT="fused_sampler"
COMPILE_OPTIONS="--precision_mode=force_fp16 --enable_small_channel=1 --enable_multi_core=1"

atc \
    --op=fused_sampler.json \
    --framework=5 \
    --output=${OUTPUT} \
    --soc_version=${SOC_VERSION} \
    --dynamic_dims=${DYNAMIC_DIMS} \
    ${COMPILE_OPTIONS} \
    --log=info

# 编译结果校验
om_info ${OUTPUT}.om
```

完整的构建脚本 `build_kernel.sh`、算子描述文件 `fused_sampler.json` 已归档在 [notes/大模型推理后处理与融合采样实现.md](notes/大模型推理后处理与融合采样实现.md)。

### 4.3 Triton 后处理算子

Repetition Penalty 等稀疏操作以 Triton Kernel 实现，按昇腾 NPU 约束做适配：

- block size 使用昇腾支持的 128 / 256 / 512；
- 内存访问按 32B 对齐；
- 启动配置 `BLOCK_SIZE=256`、`num_warps=8`、`num_stages=2`，并与 `torch.npu.graph()` 结合减少下发开销。

```python
@triton.jit
def fused_repetition_penalty(
    logits_ptr, history_ptr, output_ptr,
    stride_logits, stride_history,
    batch_size, vocab_size, max_history,
    penalty: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    batch_idx = pid // (vocab_size // BLOCK_SIZE)
    vocab_block_idx = pid % (vocab_size // BLOCK_SIZE)

    # 昇腾 NPU 内存对齐：按 32B 对齐词表偏移
    offset = vocab_block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offset = tl.where(offset % 32 != 0, offset + (32 - offset % 32), offset)
    mask = offset < vocab_size

    logits_offset = logits_ptr + batch_idx * stride_logits + offset
    logit_val = tl.load(logits_offset, mask=mask, other=-float('inf'))
    tl.device_barrier()
```

### 4.4 Host 侧接入与容错降级

- 采样器接入推理框架（vLLM 等）的 Sampler 阶段，替换原生 `TemperatureLogitsWarper`、`TopKLogitsWarper`、`TopPLogitsWarper` 等多步 Python 算子；
- 动态 batch 场景按 `vocab_size` 与 `batch_size` 计算 grid / tiling；
- 重复惩罚这类稀疏操作优先用 `gather` / `scatter_` 稀疏更新，避免 Kernel 内随机访存；
- 算子异常时自动降级到 PyTorch 原生采样，保证服务不中断。

```python
class FusedSampler:
    def __call__(self, logits, temperature=1.0, top_k=50, top_p=0.95, seed=42):
        try:
            return self._ascend_fused_sample(logits, temperature, top_k, top_p)
        except Exception as e:
            print(f"昇腾采样算子执行失败: {e}，降级到 PyTorch 实现")
            return self._fallback_pytorch_sample(logits, temperature, top_k, top_p)
```

提交工程结构：

```text
├── kernel/                  # Ascend C 算子（fused_sampler.cpp / .json / build_kernel.sh）
├── postprocessing/          # 后处理优化（repetition_penalty / special_token / greedy_sampler / memory）
├── integration/             # vLLM 集成（sampler.py）
├── benchmark/               # 性能测试与 profiling 脚本
└── README.md
```

### 4.5 实测性能

后处理融合算子（昇腾 910B，batch × vocab 场景）：

| 测试场景 | PyTorch 原生（ms） | 融合实现（ms） | 加速比 | 内存带宽利用率 |
| --- | --- | --- | --- | --- |
| 1 × 32000 | 24.3 | 6.1 | 3.98x | 82% |
| 16 × 64000 | 189.6 | 47.4 | 4.00x | 85% |
| 32 × 128000 | 758.2 | 192.1 | 3.95x | 83% |

端到端采样（batch=32，seq_len=4096）：

| 优化方案 | temperature=0.0 延迟 | temperature=1.0 延迟 | 吞吐量 | 显存占用 | 能效比 |
| --- | --- | --- | --- | --- | --- |
| 原生 PyTorch | 2.15 ms/token | 3.28 ms/token | 465 tokens/s | 78% | 1.0x |
| 基础 NPU 优化 | 1.05 ms/token | 1.85 ms/token | 952 tokens/s | 65% | 1.8x |
| 本方案（全融合） | **0.28 ms/token** | **0.62 ms/token** | **3571 tokens/s** | **42%** | **4.5x** |

### 4.6 验收要点

| 验收项 | 合格标准 | 验证方法 |
| --- | --- | --- |
| temperature=0.0 延迟 | ≤ 0.3 ms/token（batch=32） | `benchmark_greedy.py` |
| 重复惩罚正确性 | 与 CPU 实现误差 ≤ 1e-5 | `validate_penalty.py` |
| 显存占用 | ≤ 42%（batch=32，seq_len=4096） | `npu-smi info -t memory -i 0` |
| 算子兼容性 | 支持 batch_size = 1/8/16/32 | `test_dynamic_batch.py` |
| 容错能力 | 算子失败后自动降级 | `test_fault_tolerance.py` |

## 5. 与后续赛题的联系

这些实现在后续总决赛赛题中得到了延续：

- 赛题 2（Cholesky）：同样采用"分块 + 双缓冲 + 细粒度同步"的算子优化框架；
- 赛题 3（xLLM）：进一步将多个后处理 / 归一化 / 激活算子融合，并引入 TileLang / Triton 编写自定义 NPU 算子。

## 6. 复盘

- 后处理参数的数值配置是生成质量的"旋钮"，融合优化则决定推理成本；
- 实现融合算子时，**先估算数据搬运量**（读几次、写几次、经过哪里），再决定分块与流水方案；
- 对于稀疏、非连续访问的操作（如重复惩罚），不要强行塞进连续访存的融合 Kernel；
- 性能之外要保留降级路径与精度校验，保证推理服务的可用性与结果可靠。
