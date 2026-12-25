# 06 · 总决赛赛题 1：鲲鹏高性能计算优化

> 资料来源：
> - [notes/赛题路线.md](notes/赛题路线.md)
> - [notes/总结hpcg3.1.md](notes/总结hpcg3.1.md)
> - [notes/鲲鹏devkit.md](notes/鲲鹏devkit.md)
> - 总决赛答辩材料（`reference/第十届华为ICT大赛中国总决赛-挑战赛解决方案.pdf` 第 8–10 页）

## 1. 赛题与平台

在鲲鹏（ARMv8）平台上进行高性能计算程序优化。

赛前准备围绕 **HPCG 3.1** 展开：

- 测试规模：`128 × 128 × 128` 网格；
- 正确性：输出的残差值小于设定阈值，满足 HPCG 精度要求；
- 基线代码：开源 HPCG 3.1；
- 编程语言：C / C++ / 汇编 / intrinsics；
- 编译器：GCC / 毕昇编译器；
- 并行模型：MPI（OpenMPI / HyperMPI）+ OpenMP。

HPCG 与 HPL（Linpack）不同，它更侧重 **内存带宽** 与 **延迟**，是典型的 Memory Bound 负载，因此调优重点是访存局部性、线程 / 进程绑定与编译优化，而不是单纯堆计算。

决赛答辩中展示的方案进一步采用 **FFTW benchmark + OpenMP + HPCKit/GCC 编译调优** 的路线。

## 2. HPCG 3.1 基线搭建（鲲鹏 920）

### 2.1 环境准备

```bash
# 安装 OpenMPI（可按赛题推荐改用 HyperMPI）
yum install openmpi openmpi-devel -y

# 加载 MPI 与毕昇编译器环境
source /etc/profile.d/modules.sh
module load mpi/openmpi-aarch64
export PATH=/opt/compiler/bin:$PATH
export LD_LIBRARY_PATH=/opt/compiler/lib:$LD_LIBRARY_PATH
```

### 2.2 源码适配

毕昇编译器（基于 Clang）对 OpenMP 语法检查严格，官方源码存在一处遗漏：

- 文件：`src/ComputeResidual.cpp` 第 56 行附近；
- 修改：`#pragma omp ... shared(..., v2v)` → `shared(..., v2v, n)`。

### 2.3 编译配置 `setup/Make.Kunpeng`

```makefile
CXX = mpicxx              # 底层指向毕昇 clang++
CXXFLAGS = -O3 -mcpu=tsv110 -ffast-math -fopenmp
```

- `-mcpu=tsv110` 针对鲲鹏 920 架构生成指令；
- `-O3`、`-ffast-math` 开启激进浮点与循环优化；
- `-fopenmp` 开启线程并行。

### 2.4 构建与运行

```bash
mkdir build && cd build
chmod +x ../configure
../configure Kunpeng
make
# 生成 bin/xhpcg

# hpcg.dat 共 4 行：前两行为标题/机构说明，第三行为网格尺寸，第四行为运行秒数
printf "HPCG Benchmark input file\nSandia National Laboratories; University of Tennessee, Knoxville\n128 128 128\n60\n" > hpcg.dat
sed -i 's/\r//' hpcg.dat

ldd ./xhpcg          # 检查依赖
mpirun -np 4 ./xhpcg
```

结果判读：

- 检查输出中 `Final Summary = VALID`；
- 记录 `HPCG 2.4 Rating`（GFLOP/s）作为成绩；
- 任何优化都必须保证残差收敛。

## 3. 性能分析与优化路线

### 3.1 Profiling（Kunpeng DevKit / Hyper Tuner）

工具能力：

- **Porting（迁移）**：扫描 x86 遗留指令（如 AVX）并给出 NEON 替换建议；
- **Tuning（调优）**：应用性能分析、热点函数分析、访存分析、火焰图、伪共享检测。

预期热点函数：

| 函数 | 作用 | 调优方向 |
| --- | --- | --- |
| `ComputeSYMGS` | 对称 Gauss-Seidel | 存在前后数据依赖，难并行；多色法（Graph Coloring） |
| `ComputeSPMV` | 稀疏矩阵向量乘 | 非连续访存，核心是带宽；NEON/SVE 向量化、预取 |
| `ComputeMG` | 多重网格 | 包含上述核心 |
| `ComputeWAXPBY` / `ComputeDotProduct` | 向量运算 | 向量化 + 循环展开 |

### 3.2 优化清单

| 层次 | 做法 |
| --- | --- |
| 编译 | 毕昇编译器、`-O3`、`-mcpu=tsv110`、`-ffast-math`、LTO |
| 绑定 | `OMP_PROC_BIND=close OMP_PLACES=cores`；按 NUMA 节点配置 MPI × OpenMP 组合（如 4×16、8×8、1×64） |
| 算法 | SymGS 多色法并行、Trailing / 分块更新、ELLPACK / Blocked CSR 稀疏格式 |
| 指令 | NEON / SVE intrinsics 重写 SpMV、WAXPBY；FMA；`__builtin_prefetch` |
| 存储 | 循环分块（Loop Tiling）提高 L2/L3 命中率；数据对齐到 Cache Line |
| 通信 | `MPI_Isend` / `MPI_Irecv` 计算通信重叠；优化 Halo Exchange |

## 4. 决赛答辩方案（FFTW / HPCKit 调优）

答辩材料给出的优化点为：

| # | 优化点 | 说明 | 加速 |
| --- | --- | --- | --- |
| 1 | 使用 `fftw3-master` 分支最新 commit `6c8f5c3` 的代码 | 用 `mkdist.sh` 生成与分发版等价的源码包；配置 ocaml 工具链支持 C 代码生成 | ~1.5x |
| 2 | `OMP_PROC_BIND=close OMP_PLACES=cores` 绑核 | 减少线程调度漂移，线程固定在物理核上 | ~1.8x |
| 3 | HPCKit 26.0 + GCC 2025.12 静态编译优化 | 参考 GCC for openEuler 手册，启用大量静态编译参数与 LTO，需反复筛选试验 | ~1.4x |
| 4 | `bench -opatient -owisdom` 搜索优质 plan | 加 `-owisdom-only` 复用 plan；搜索耗时较长，加速较不稳定 | 最高 ~2x |

亮点：

- **编译侧**：针对鲲鹏启用 HPCKit GCC 的特殊参数（`-fipa-struct-reorg=6`、`-fipa-reorder-fields`、`-ftree-slp-transpose-vectorize`、`-fccmp2`、`-farray-widen-compare` 等）；
- **运行侧**：OpenMP 绑核、选择适量 NUMA 节点、禁用透明大页（THP）。

### 4.1 实测过程（`icf256x256x256`，`-onthreads=152`）

```bash
# 基线：NEON
CFLAGS="-O3 -mcpu=native" ./configure --disable-{doc,fortran} --enable-{openmp,neon,armv8-cntvct-el0}
taskset -c 456-607 ./tests/bench -onthreads=152 --report-mflops -r 50 -s icf256x256x256
# 最高约 97,443 MFLOPs

# 改用 SVE
--enable-{openmp,sve,armv8-cntvct-el0}
# 最高约 129,105 MFLOPs

# OMP 绑核
OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 456-607 ./tests/bench ... -r 50 -s icf256x256x256
# 最高约 228,806 MFLOPs

# 叠加 HPCKit + GCC 2025.12 编译选项 + LTO
# 最高约 337,881 MFLOPs

# 叠加 -opatient -owisdom -owisdom-only
# 最高约 507,631 MFLOPs

# 增加迭代次数 -r 500 提升稳定性
# 输出（109770 503767 615348 555001），最高约 615,348 MFLOPs
```

### 4.2 关键洞察：为什么禁用透明大页（THP）

- **TLB 与预取的协同**：关闭 THP 虽然增加 TLB Miss，但硬件预取器能稳定地按 4KB 页连续模式工作，预取量刚好，避免缓存污染；
- **2MB 大页的"过冲"效应**：THP 下预取器可能预取过多数据，挤占 HBM Cache，把热点数据踢出，导致 HBM 与 DDR 之间来回搬运，性能抖动；
- **NUMA 与内存碎片**：鲲鹏 920 跨 NUMA 访问延迟高，THP 的 2MB 连续物理内存容易因碎片分配失败或触发整理。

## 5. 复盘

- 高性能计算优化的收益排序往往是：**访存与并行调度 > 编译选项 > 指令级微调**；
- 每次调参都要固定测试条件（`taskset` 绑核、关闭 THP、固定线程数），否则数字不可比；
- ARM 平台上要充分利用 SVE（优先于 NEON）与 NUMA 亲和性；
- 性能分析工具（Hyper Tuner / DevKit）能快速定位热点与访存瓶颈，避免盲调。
