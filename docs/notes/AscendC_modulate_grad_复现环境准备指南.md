# Ascend C 算子 `modulate_grad` 复现环境准备指南

> 📢 **重要提示：关于路径的说明**
>
> 本文档中所有的 `<YOUR_WORKSPACE_DIR>` 均为**工作目录占位符**。
> 请在复现操作时，将其统一替换为你自己服务器上的实际绝对路径（例如 `/home/user/workspace`）。

> 本文档面向需要**从零开始搭建环境**以复现 `modulate_grad` 算子性能优化全流程的队员。  
> 如果你已经在正确的环境里，请参考配套文档 [AscendC_modulate_grad_全流程复现与优化指南.md](./AscendC_modulate_grad_全流程复现与优化指南.md)。

---

## 1. 复现前需要准备的材料

### 1.1 代码文件清单

复现本项目需要以下**4 个关键文件**，它们的关系如下：

| 文件路径 | 身份 | TQue 深度 | PipeBarrier | 预期耗时 |
|---------|------|-----------|-------------|---------|
| `ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp` | **当前工作文件**（会不断被覆盖） | ? | ? | 取决于当前装的是什么 |
| `modulate_grad_optimized_current.cpp` | 优化版备份（你自己用 cp 生成的） | 2 | 0 | ~3,300 ms |
| `modulate_grad_optimized_backup/op_kernel/modulate_grad.cpp` | 优化版备份（赛前已生成） | 2 | 0 | ~3,300 ms |
| `ops-nn-8.5.0-backup/modulate_grad/op_kernel/modulate_grad.cpp` | **真正的原始基线** | **1** | **28 个** | **~14,754 ms** |

> ⚠️ **特别重要**：很多人会误以为 `modulate_grad_optimized_backup` 是基线，实际上它是**优化版**！真正的原始基线在 `ops-nn-8.5.0-backup` 目录中。

### 1.2 目录结构参考

复现前，请确认你的 `<YOUR_WORKSPACE_DIR>` 目录下有这些子目录（对应上述4个文件）：

```
<YOUR_WORKSPACE_DIR>/
├── ops-nn-8.5.0/                              ← 主要代码目录（会在复现中被反复覆盖）
│   └── vfusion/modulate_grad/
│       └── op_kernel/modulate_grad.cpp         ← 当前工作文件（请确认这是优化版后再开始）
├── ops-nn-8.5.0-backup/                        ← **真正的原始基线目录**（不要修改了！）
│   └── modulate_grad/
│       └── op_kernel/modulate_grad.cpp         ← TQue深度=1，有28个PipeBarrier
├── modulate_grad_optimized_backup/             ← 优化版备份（已经被优化过）
│   └── op_kernel/modulate_grad.cpp             ← TQue深度=2，0个PipeBarrier
└── modulate_grad_optimized_current.cpp         ← 你执行备份命令时生成的临时文件
```

---

## 2. 硬件与环境准备

### 2.1 硬件要求

| 项目 | 最低要求 | 推荐配置 |
|------|---------|---------|
| NPU 卡 | Ascend 910B4 | 8卡集群，单卡空闲 |
| 内存 | 16 GB | 32 GB+ |
| 硬盘 | 100 GB 可用 | SSD 200 GB+ |
| 操作系统 | Linux (aarch64) | EulerOS / CentOS 7 |

### 2.2 宿主机环境

复现需要在**物理服务器**上操作，不支持云服务器。

**查询当前 NPU 状态：**
```bash
npu-smi info
```
确认有空闲卡（Status 为 OK 且 Unoccupied）。

### 2.3 Docker 环境

复现需要 Docker 容器环境。推荐配置：

- **镜像**：`xllm-npu-gfh:latest`（已验证可用）
- **容器名**：`cann_8_5_0_container`
- **特权模式**：`--privileged`（必须，否则 CMake 无法编译）
- **设备映射**：将 NPU 卡映射到容器内
- **目录挂载**：`<YOUR_WORKSPACE_DIR>:<YOUR_WORKSPACE_DIR>`（将宿主机代码映射到容器内）

**创建容器参考命令：**
```bash
docker run -dit \
  --name cann_8_5_0_container \
  --privileged \
  --device /dev/davinci0 \
  -v <YOUR_WORKSPACE_DIR>:<YOUR_WORKSPACE_DIR> \
  xllm-npu-gfh:latest \
  bash
```

### 2.4 CANN 环境

容器内已预装 CANN 8.5.0。加载环境变量：
```bash
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh
```

---

## 3. 搭建复现环境的检查清单

请按以下顺序逐一确认，打勾即为通过：

### 前期检查（在宿主机执行）

- [ ] **a.** 确认有 8 张 910B4 NPU 卡可用：`npu-smi info`
- [ ] **b.** 确认 Docker 已安装：`docker --version`
- [ ] **c.** 确认有 `xllm-npu-gfh:latest` 镜像：`docker images | grep xllm-npu`
- [ ] **d.** 确认代码目录存在：`ls <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0`
- [ ] **e.** 确认基线目录存在：`ls <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0-backup/modulate_grad/op_kernel/modulate_grad.cpp`
- [ ] **f.** 确认优化版目录存在：`ls <YOUR_WORKSPACE_DIR>/modulate_grad_optimized_backup/op_kernel/modulate_grad.cpp`

### 容器内检查（进入容器后执行）

- [ ] **g.** 确认已进入容器（看到 Welcome 信息）
- [ ] **h.** 确认 CANN 环境变量生效：`echo $ASCEND_AICORE_PATH`
- [ ] **i.** 确认代码目录可见：`ls <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0`
- [ ] **j.** 确认基线目录在容器内可见：`ls <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0-backup/modulate_grad/op_kernel/modulate_grad.cpp`

---

## 4. 算子编译、安装、注册和测试完整流程

> ⚠️ **重要**：以下所有操作必须在 Docker 容器内执行，因为宿主机没有 NPU 和 CANN 环境。

### 4.1 完整流程概览

```
1. 进入容器并加载环境
   ↓
2. 清理旧的构建文件
   ↓
3. 编译算子（生成 .run 安装包）
   ↓
4. 安装算子到 CANN 环境（注册算子）
   ↓
5. 运行单元测试（验证功能正确性）
```

### 4.2 详细操作步骤

#### 步骤 1：进入容器并加载环境

```bash
# 进入容器
docker exec -it cann_8_5_0_container bash

# 加载 CANN 环境变量
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh

# 进入工作目录
cd <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0
```

#### 步骤 2：清理旧的构建文件

```bash
# 清理 build 和 build_out 目录
rm -rf build build_out
```

**为什么要清理？**
- CMake 会缓存之前的编译配置
- 修改代码后必须清理才能重新编译
- 避免旧文件干扰新编译

#### 步骤 3：编译算子

```bash
# 编译 modulate_grad 算子，生成安装包
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j16
```

**参数说明：**
- `--pkg`：生成安装包（.run 文件）
- `--ops=modulate_grad`：只编译 modulate_grad 算子
- `--soc=ascend910b`：目标芯片型号
- `-j16`：使用 16 个线程并行编译

**预期输出：**
```
[100%] Built target nn_opkernel
[100%] Built target nn_ophost
[100%] Built target nn_opapi
[100%] Built target cann-ops-nn-custom-linux.aarch64.run
```

**生成的文件：**
- `build_out/cann-ops-nn-custom-linux.aarch64.run` - 安装包

#### 步骤 4：安装算子到 CANN 环境

```bash
# 运行安装包，将算子注册到 CANN
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet
```

**参数说明：**
- `--quiet`：静默安装，不显示详细输出

**安装过程做了什么？**
1. 将算子库文件复制到 `/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/`
2. 注册算子信息到 CANN 的算子注册表
3. 生成算子配置文件（.json）

**安装后的目录结构：**
```
/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/
├── op_api/
│   ├── include/
│   │   └── aclnn_modulate_backward.h
│   └── lib/
│       └── libcust_opapi.so
├── op_impl/
│   └── ascend910b/
│       └── modulate_grad/
│           ├── modulate_grad.cpp
│           ├── modulate_grad.h
│           ├── modulate_grad_tiling_data.h
│           └── modulate_grad_tiling_key.h
└── op_proto/
    └── inc/
        └── modulate_grad_proto.h
```

#### 步骤 5：运行单元测试

```bash
# 运行所有单元测试（op_kernel + op_host + op_api）
bash build.sh -u --ops=modulate_grad --soc=ascend910b
```

**参数说明：**
- `-u`：运行单元测试（unit test）
- `--ops=modulate_grad`：只测试 modulate_grad 算子
- `--soc=ascend910b`：目标芯片型号

**测试类型：**
1. **op_kernel 测试**：测试 NPU kernel 功能
2. **op_host 测试**：测试 tiling 功能
3. **op_api 测试**：测试 API 接口

**预期输出：**
```
[==========] Running 2 tests from 1 test suite.
[----------] 2 tests from modulate_grad_test
[ RUN      ] modulate_grad_test.modulate_grad_kernel_test_TilingA_8_4_512
[       OK ] modulate_grad_test.modulate_grad_kernel_test_TilingA_8_4_512
[ RUN      ] modulate_grad_test.modulate_grad_kernel_test_TilingB_8_4_512
[       OK ] modulate_grad_test.modulate_grad_kernel_test_TilingB_8_4_512
[----------] 2 tests from modulate_grad_test (约 3,300 ms total)
[  PASSED  ] 2 tests.

[==========] Running 1 test from 1 test suite.
[----------] 1 test from ModulateGradTiling
[ RUN      ] ModulateGradTiling.test_modulate_grad_tiling_000
[       OK ] ModulateGradTiling.test_modulate_grad_tiling_000
[--------------------] 1 test from ModulateGradTiling (0 ms total)
[  PASSED  ] 1 test.

[==========] Running 1 test from 1 test suite.
[----------] 1 test from l2_modulate_backward_test
[ RUN      ] l2_modulate_backward_test.ascend910B_case_0
[       OK ] l2_modulate_backward_test.ascend910B_case_0
[----------] 1 test from l2_modulate_backward_test (0 ms total)
[  PASSED  ] 1 test.
```

### 4.3 一键执行完整流程

```bash
# 进入容器
docker exec -it cann_8_5_0_container bash

# 加载环境
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh

# 进入工作目录
cd <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0

# 清理旧构建
rm -rf build build_out

# 编译算子
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j16

# 安装算子
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet

# 运行测试
bash build.sh -u --ops=modulate_grad --soc=ascend910b
```

### 4.4 分步运行测试（可选）

如果只想运行特定类型的测试：

```bash
# 只运行 op_kernel 测试
bash build.sh -u --opkernel --ops=modulate_grad --soc=ascend910b

# 只运行 op_host 测试
bash build.sh -u --ophost --ops=modulate_grad --soc=ascend910b

# 只运行 op_api 测试
bash build.sh -u --opapi --ops=modulate_grad --soc=ascend910b
```

---

## 5. 开始复现的正确顺序

### 第一次：验证优化版（~3,300 ms）

```bash
# 1. 确保当前是优化版（通常 ops-nn-8.5.0 默认就是优化版）
# 2. 进入容器
docker exec -it cann_8_5_0_container bash
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh

# 3. 清理旧编译产物
cd <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0
rm -rf build build_out

# 4. 编译算子
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j16

# 5. 安装算子
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet

# 6. 运行测试
bash build.sh -u --ops=modulate_grad --soc=ascend910b
```

**预期结果**：`2 tests from modulate_grad_test (约 3,300 ms total)`

### 第二次：验证基线版（~14,754 ms）

```bash
# 1. 在容器内备份当前优化版
cp <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp \
   <YOUR_WORKSPACE_DIR>/modulate_grad_optimized_current.cpp

# 2. 覆盖为真正的基线版本
cp <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0-backup/modulate_grad/op_kernel/modulate_grad.cpp \
   <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp

# 3. 重新清理编译产物（必须！）
rm -rf build build_out

# 4. 重新编译算子
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j16

# 5. 重新安装算子
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet

# 6. 重新运行测试
bash build.sh -u --ops=modulate_grad --soc=ascend910b
```

**预期结果**：`2 tests from modulate_grad_test (约 14,754 ms total)`

### 第三次：恢复优化版对比

```bash
# 1. 换回优化版
cp <YOUR_WORKSPACE_DIR>/modulate_grad_optimized_current.cpp \
   <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp

# 2. 重新清理编译产物
rm -rf build build_out

# 3. 重新编译算子
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j16

# 4. 重新安装算子
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet

# 5. 重新运行测试
bash build.sh -u --ops=modulate_grad --soc=ascend910b
```

**预期结果**：`2 tests from modulate_grad_test (约 3,300 ms total)`

---

## 6. 常见问题汇总

### 6.1 编译相关问题

| 问题现象 | 原因 | 解决方案 |
|---------|------|---------|
| `build.sh: No such file or directory` | 没有在容器内执行 | 先 `docker exec` 进入容器 |
| 编译报错 `tileIndex was not declared` | CMake 缓存未清理 | 在编译前执行 `rm -rf build build_out` |
| 编译报错 `undefined reference to xxx` | 链接错误，缺少依赖 | 检查 CANN 环境变量是否正确加载 |
| 编译速度很慢 | 线程数设置过少 | 使用 `-j16` 或更多线程 |

### 6.2 安装和注册相关问题

| 问题现象 | 原因 | 解决方案 |
|---------|------|---------|
| `[ERROR] env ASCEND_OPP_PATH no exist` | CANN 环境变量未加载 | 执行 `source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh` |
| 安装后运行测试报错 `161001`（算子未注册） | 安装失败或未执行安装 | 确保执行了 `./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet` |
| 算子注册后仍然报错 | 旧算子未卸载 | 检查 `/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/` 目录 |

### 6.3 测试相关问题

| 问题现象 | 原因 | 解决方案 |
|---------|------|---------|
| 基线跑出来 ~2400ms（跟优化版一样） | 复制了错误的基线文件 | 用 `ops-nn-8.5.0-backup` 下的文件，不是 `modulate_grad_optimized_backup` |
| 两次测试时间几乎一样，没有对比效果 | 同上，复制了优化版当基线 | 见上方"第二次"步骤，确保用的是 `ops-nn-8.5.0-backup` |
| 测试报错 `malloc_consolidate()` | 堆内存损坏 | 检查代码中的内存管理逻辑 |
| 测试报错 `Segmentation fault` | 内存访问错误 | 使用 gdb 调试或检查数组越界 |

### 6.4 路径相关问题

| 问题现象 | 原因 | 解决方案 |
|---------|------|---------|
| `bash: cd: <YOUR_WORKSPACE_DIR>/... No such file or directory` | 容器内路径错误 | 用 `cd <YOUR_WORKSPACE_DIR>/ops-nn-8.5.0` |
| 找不到 `build_out/cann-ops-nn-custom-linux.aarch64.run` | 编译未完成或路径错误 | 确保先执行编译步骤，然后在正确目录下运行 |

---

## 7. 关键文件路径速查表

> 容器内路径和宿主机路径保持一致（因为使用了 `-v <YOUR_WORKSPACE_DIR>:<YOUR_WORKSPACE_DIR>` 挂载）。

| 操作 | 路径 |
|------|------|
| 主要代码目录 | `<YOUR_WORKSPACE_DIR>/ops-nn-8.5.0` |
| **真正的原始基线** | `<YOUR_WORKSPACE_DIR>/ops-nn-8.5.0-backup/...` |
| 优化版备份（勿当基线用） | `<YOUR_WORKSPACE_DIR>/modulate_grad_optimized_backup/...` |
| 当前工作文件 | `<YOUR_WORKSPACE_DIR>/ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp` |
| 编译产物目录 | `<YOUR_WORKSPACE_DIR>/ops-nn-8.5.0/build/` |
| 安装包目录 | `<YOUR_WORKSPACE_DIR>/ops-nn-8.5.0/build_out/` |
| CANN 算子安装目录 | `/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/` |
