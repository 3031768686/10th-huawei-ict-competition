这是你刚刚亲历的**“从零构建鲲鹏 HPCG 基线”**的全过程复盘。

这一份总结非常有价值，它不仅是你这次操作的记录，更是你未来参加决赛或做其他优化的**标准 SOP（标准作业程序）**。

---

### 🏆 华为鲲鹏 HPCG 3.1 基线构建全流程
#### 第一阶段：环境准备 (Environment Setup)
**核心目标：** 让服务器拥有编译和并行计算的能力。

1. **安装编译器：** 下载并安装 **毕昇编译器 (BiSheng Compiler)**，这是华为针对鲲鹏架构优化的 C/C++ 编译器。
2. **安装并行库：** 安装 **OpenMPI**，用于支持多核/多节点并行计算。

```bash
yum install openmpi openmpi-devel -y
```

3. **加载环境变量（重中之重）：** 确保系统能找到编译器和 MPI 库。

```bash
# 加载 MPI
source /etc/profile.d/modules.sh
module load mpi/openmpi-aarch64
# 加载编译器
export PATH=/opt/compiler/bin:$PATH
export LD_LIBRARY_PATH=/opt/compiler/lib:$LD_LIBRARY_PATH
```

---

#### 第二阶段：源码处理 (Source Code Prep)
**核心目标：** 获取并修正官方源码。

1. **上传与解压：** 将 `hpcg-3.1.zip` 上传至服务器并解压。
2. **代码修正 (Bug Fix)：**
    - **问题：** 毕昇编译器（Clang）检查严格，官方源码中 OpenMP 语法有疏漏。
    - **位置：** `src/ComputeResidual.cpp` 第 56 行左右。
    - **操作：** 将 `#pragma omp ... shared(..., v2v)` 修改为 `#pragma ... shared(..., v2v, n)`。

---

#### 第三阶段：编译配置 (Configuration)
**核心目标：** 告诉 HPCG 如何利用鲲鹏芯片的特性。

1. **创建配置文件：**  
进入 `setup` 目录，复制模板生成 `Make.Kunpeng`。
2. **定制参数（关键提分点）：**  
修改 `Make.Kunpeng` 中的编译器设置：
    - **编译器：** `CXX = mpicxx` (底层指向 clang++)
    - **优化参数 (**`CXXFLAGS`**)：**
        * `-O3`: 最高级通用优化。
        * `-mcpu=tsv110`: **核心参数**，针对鲲鹏920芯片架构进行指令集优化。
        * `-ffast-math`: 激进浮点优化。
        * `-fopenmp`: 开启多线程并行。

---

#### 第四阶段：构建与编译 (Build)
**核心目标：** 生成可执行文件 `xhpcg`。

1. **建立构建目录：** 为了保持源码整洁，在根目录下新建 `build` 文件夹。
2. **生成 Makefile：**
    - **注意：** 赋予脚本权限 `chmod +x ../configure`。
    - **命令：** `../configure Kunpeng` (调用 setup 目录下的 Make.Kunpeng)。
3. **编译：** 执行 `make`。
    - **结果：** 在 `bin` 目录下生成绿色的 `xhpcg` 可执行文件。

---

#### 第五阶段：运行参数设置 (Runtime Config)
**核心目标：** 符合赛题要求。

1. **修改 **`hpcg.dat`**：**
    - **网格大小：** 修改为 `128 128 128`。
    - **运行时间：** 修改为 `60` 秒。
2. **格式清洗：** 使用 `sed -i 's/\r//' hpcg.dat` 去除 Windows 换行符，防止程序读取错误。

---

#### 第六阶段：运行与验证 (Run & Verify)
**核心目标：** 跑出分数。

1. **检查依赖：** 使用 `ldd ./xhpcg` 确保没有 `not found` 的库。
2. **执行命令：**

```bash
mpirun -np 4 ./xhpcg
```

_(含义：使用 4 个进程并行运行)_

3. **查看结果：**  
运行结束后查看生成的 `.yaml` 或 `.txt` 文件：
    - 检查 `Final Summary = VALID`。
    - 记录 `HPCG 2.4 Rating` (GFLOP/s) 作为成绩。

---

### 📝 总结：你做了什么“鲲鹏特有”的操作？
你在整个流程中，最关键的、区别于普通 x86 服务器的操作是：

1. **换枪：** 使用了 **毕昇编译器 (clang)** 而不是普通的 GCC。
2. **瞄准：** 在编译参数里加了 `-mcpu=tsv110`，这让编译出来的代码完美适配了鲲鹏 920 的电路特性。

如果接下来你想拿更高的分，你的主战场将转移到 **代码修改**（引入 KML 数学库）和 **DevKit 调优**（分析热点）上！祝你好运！

