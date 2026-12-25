# Cholesky 算子优化版（Ascend C）

本目录是华为 ICT 大赛总决赛赛题 2 的个人优化版 Cholesky 算子代码，基于 `ops-math-9.0.0-beta.2/math/cholesky` 修改而来。

## 优化要点

对照上游参考实现，主要改动集中在 [`op_kernel/cholesky.h`](op_kernel/cholesky.h) 与 [`op_host/cholesky_tiling.cpp`](op_host/cholesky_tiling.cpp)：

| 优化 | 改动位置 | 说明 |
| --- | --- | --- |
| 批量指令下发 | `SecondToNColumn` / `SecondToNRow` | 行处理从逐行改为 `batchRows = 8` 一组，降低 MTE 指令调度频率 |
| 细粒度同步 | 上述函数 | `PipeBarrier<PIPE_ALL>` 改为 `PipeBarrier<PIPE_MTE2>` / `PipeBarrier<PIPE_V>` |
| 预计算标量倒数 | `FirstColumn` / `FirstRow` | 用 `inv_sqrt_A11` 乘法替代循环内除法 |
| 单大矩阵多核 Tiling | `cholesky_tiling.cpp` | `matrixNumCount == 1 && matSizeN >= 256` 时按 32 行分块、最多 20 核 |

## 实测性能（Ascend 910B，512×512 Batch=1）

| 版本 | Task Duration | 相对个人基线 |
| --- | --- | --- |
| 结构重构基线 V1 | 69.29 ms | - |
| **本目录代码（V2 Batch8）** | **41.19 ms** | **+40.5%** |

原始 `msprof` 数据见 [`benchmarks/data/v2_512_*.csv`](../../benchmarks/data/)。更完整的优化过程（含 ND2NZ / Cube / 多核分块探索）见 [docs/07-finals-2-cholesky-optimization.md](../../docs/07-finals-2-cholesky-optimization.md)。

> 答辩方案（28.9x）的最终版源码因原开发环境在内网未能导出，仓库在 [`solutions/cholesky-final/`](../cholesky-final/) 按答辩材料的 5 项优化点重建了一份参考实现。

## 文件说明

```text
cholesky/
├── CMakeLists.txt
├── UPSTREAM_README.md                  # 上游算子 README（原始）
├── docs/
│   └── aclnnLinalgCholesky.md          # 算子 API 文档
├── examples/
│   ├── test_aclnn_linalg_cholesky.cpp
│   └── test_aclnn_linalg_cholesky_512.cpp   # 512×512 性能测试用例
├── op_host/
│   ├── cholesky_def.cpp                # 算子定义
│   ├── cholesky_tiling.cpp             # Tiling 策略
│   ├── cholesky_tiling.h
│   └── CMakeLists.txt
└── op_kernel/
    ├── cholesky.cpp                    # Kernel 入口
    └── cholesky.h                      # 核心实现（优化主战场）
```

> 仅保留了有实际内容的文件；上游工程中部分 `op_api` 与 `config` 文件在本快照中为空，使用时请与完整的 `ops-math-9.0.0-beta.2/math/cholesky` 目录合并。
>
> `docs/aclnnLinalgCholesky.md` 为上游 API 文档，其中的相对链接（如 `../../../docs/zh/context/...`）指向 `ops-math` 仓库内的文档目录，在本仓库中不存在对应文件。

## 合入与编译

```bash
# 1. 备份并合入本目录代码到 ops-math 工程
cp -r solutions/cholesky/* <workspace>/ops-math-9.0.0-beta.2/math/cholesky/

# 2. 编译、安装、运行
source /usr/local/Ascend/cann-9.0.0-beta.2/set_env.sh
cd <workspace>/ops-math-9.0.0-beta.2
rm -rf build build_out
bash build.sh --pkg --ops=cholesky --soc=ascend910b -j64
./build_out/cann-ops-math-custom_linux-aarch64.run --install
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0-beta.2/opp/vendors/custom_math/op_api/lib:$LD_LIBRARY_PATH
bash build.sh --run_example cholesky eager cust --vendor_name=custom --soc=ascend910b
```

或使用仓库脚本：

```bash
WORKSPACE=/path/to/workspace bash scripts/build_test_cholesky.sh
```

## 许可

本目录代码基于华为 `ops-math` 的 `math/cholesky` 算子修改，遵循 CANN Open Software License Agreement Version 2.0，详见仓库根目录 [NOTICE.md](../../NOTICE.md)。
