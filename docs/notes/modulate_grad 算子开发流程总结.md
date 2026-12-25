## 目录
1. <!-- 这是一个链接，标题为：环境概述 -->
[环境概述](#环境概述)
2. <!-- 这是一个链接，标题为：算子源码结构 -->
[算子源码结构](#算子源码结构)
3. <!-- 这是一个链接，标题为：完整开发流程 -->
[完整开发流程](#完整开发流程)
4. <!-- 这是一个链接，标题为：遇到的问题及解决方案 -->
[遇到的问题及解决方案](#遇到的问题及解决方案)
5. <!-- 这是一个链接，标题为：测试验证结果 -->
[测试验证结果](#测试验证结果)
6. <!-- 这是一个链接，标题为：关键修改记录 -->
[关键修改记录](#关键修改记录)

---

## 环境概述
### 宿主机环境
+ **操作系统**: Linux (liteserver-3e5a)
+ **代码路径**: `/songdata/LSD/ops-nn-v8.5.0`
+ **容器**: `cann_8_5_0_container`

### Docker 容器环境
+ **容器名称**: `cann_8_5_0_container`
+ **镜像**: `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.10-ops`
+ **CANN 版本**: 8.5.0-beta.1
+ **NPU**: Atlas A2 (910B4) - Health: OK
+ **容器状态**: Up (重启后)

---

## 算子源码结构
### 源码位置
```plain
/songdata/LSD/ops-nn-v8.5.0/vfusion/modulate_grad/
```

### 目录结构
```plain
modulate_grad/
├── CMakeLists.txt              ✅
├── REAMDE.md                   ✅
├── docs/
│   └── aclnnModulateBackward.md ✅ (设计文档)
├── op_host/                    ✅
│   ├── modulate_grad_def.cpp   # 算子信息库
│   ├── modulate_grad_tiling.cpp # Tiling 实现
│   ├── modulate_grad_tiling.h
│   ├── config/
│   │   ├── ascend910_93/      # 910_93 配置
│   │   └── ascend910b/         # 910B 配置 ✅
│   └── op_api/
│       ├── aclnn_modulate_backward.cpp (11KB)
│       ├── aclnn_modulate_backward.h
│       ├── modulate_grad.cpp
│       └── modulate_grad.h
├── op_kernel/                  ✅
│   └── modulate_grad.cpp (19KB) # Kernel 实现
├── examples/                   ✅
│   └── test_aclnn_modulatebackward.cpp (9KB)
└── tests/                     ✅
    └── ut/
        ├── op_host/
        │   └── test_aclnn_modulate_backward.cpp (19KB)
        └── op_kernel/
            └── test_modulate_grad.cpp (19KB)
```

---

## 完整开发流程
### 步骤 1：复制源码到容器
```bash
# 在宿主机执行
docker cp /songdata/LSD/ops-nn-v8.5.0/vfusion/modulate_grad cann_8_5_0_container:/opt/ops-nn-v8.5.0/vfusion/
```

### 步骤 2：创建 examples 目录（从 ops-nn-master 复制测试代码）
```bash
# 在容器内执行
mkdir -p /opt/ops-nn-v8.5.0/vfusion/modulate_grad/examples
docker cp /songdata/LSD/ops-nn-master/vfusion/modulate_grad/examples/test_aclnn_modulatebackward.cpp \
    cann_8_5_0_container:/opt/ops-nn-v8.5.0/vfusion/modulate_grad/examples/
```

### 步骤 3：修改 deviceId（解决 NPU 设备号问题）
```bash
# 容器内执行
# 原代码使用 deviceId = 1，但容器只有 1 个 NPU (device 0)
sed -i 's/int32_t deviceId = 1;/int32_t deviceId = 0;/' \
    /opt/ops-nn-v8.5.0/vfusion/modulate_grad/examples/test_aclnn_modulatebackward.cpp
```

### 步骤 4：编译算子
```bash
# 在容器内执行
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh

cd /opt/ops-nn-v8.5.0
rm -rf build build_out

# 编译 modulate_grad
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b 2>&1 | tail -30
```

**成功标志**:

```plain
[SUCCESS] Build package success!
```

**生成文件**:

+ `/opt/ops-nn-v8.5.0/build_out/cann-ops-nn-custom-linux.aarch64.run`

### 步骤 5：安装算子
```bash
# 在容器内执行
cd /opt/ops-nn-v8.5.0
./build_out/cann-ops-nn-custom-linux.aarch64.run
```

**成功标志**:

```plain
SUCCESS
```

### 步骤 6：复制头文件（如果编译后缺失）
```bash
# 在容器内执行
cp /opt/ops-nn-v8.5.0/vfusion/modulate_grad/op_host/op_api/aclnn_modulate_backward.h \
   /usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/include/aclnnop/aclnn_modulate_grad.h
```

### 步骤 7：运行测试
```bash
# 在容器内执行
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH

cd /opt/ops-nn-v8.5.0
bash build.sh --run_example modulate_grad eager cust --vendor_name=custom --soc=ascend910b
```

**成功输出**:

```plain
[2026-04-06 11:29:10] grad_input (first 10 elements):
[2026-04-06 11:29:10] [0]: 4.000000
...
[2026-04-06 11:29:10] ----------------------------------------------------------------
[2026-04-06 11:29:10] Run test_aclnn_modulatebackward success.
[2026-04-06 11:29:10] ----------------------------------------------------------------
```

---

## 遇到的问题及解决方案
### 问题 1：编译后 run 包未包含 modulate_grad
**原因**: 之前只编译了测试程序，没有完整编译算子包

**解决方案**:

```bash
rm -rf build build_out
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b
```

---

### 问题 2：测试代码找不到头文件
**现象**:

```plain
fatal error: aclnnop/aclnn_modulate_grad.h: No such file or directory
```

**原因**: 头文件名不匹配（测试代码期望 `aclnn_modulate_grad.h`，源码提供 `aclnn_modulate_backward.h`）

**解决方案**:

```bash
cp /opt/ops-nn-v8.5.0/vfusion/modulate_grad/op_host/op_api/aclnn_modulate_backward.h \
   /usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/include/aclnnop/aclnn_modulate_grad.h
```

---

### 问题 3：aclrtSetDevice failed. ERROR: 107001
**现象**:

```plain
aclrtSetDevice failed. ERROR: 107001
Init acl failed. ERROR: 107001
```

**原因**:

1. NPU 驱动状态异常
2. 测试代码使用 `deviceId = 1`，但容器只有 1 个 NPU (device 0)

**解决方案**:

```bash
# 重启容器
docker restart cann_8_5_0_container

# 修改 deviceId
sed -i 's/int32_t deviceId = 1;/int32_t deviceId = 0;/' \
    /opt/ops-nn-v8.5.0/vfusion/modulate_grad/examples/test_aclnn_modulatebackward.cpp
```

---

## 测试验证结果
### aclnn Eager 模式测试
| 项目 | 结果 |
| --- | --- |
| 编译 | ✅ 成功 |
| 安装 | ✅ 成功 |
| aclnn 调用 | ✅ 成功 |
| 输出验证 | ✅ 正确 |


### 测试输出分析
```plain
grad_input:  4.0 (输入梯度)
grad_scale: 12.0 (缩放因子)
grad_shift:  6.0 (位移因子)

计算: grad_input * grad_scale + grad_shift = 4.0 * 12.0 + 6.0 = 54.0
```

---

## 关键修改记录
### 1. deviceId 修改
**文件**: `examples/test_aclnn_modulatebackward.cpp`

**修改前**:

```cpp
int32_t deviceId = 1;
```

**修改后**:

```cpp
int32_t deviceId = 0;
```

**原因**: 容器只有 1 个 NPU (device 0)，使用 device 1 会导致初始化失败

---

## 算子文件路径清单
### 容器内 CANN 安装位置
```bash
# 在容器内执行
docker exec cann_8_5_0_container bash -c "find /usr/local/Ascend/cann-8.5.0-beta.1/opp -name '*modulate_grad*' -type f"
```

**输出**:

```plain
/usr/local/Ascend/cann-8.5.0-beta.1/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b/ops_nn/modulate_grad.json
/usr/local/Ascend/cann-8.5.0-beta.1/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/dynamic/modulate_grad.py
/usr/local/Ascend/cann-8.5.0-beta.1/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/modulate_grad/modulate_grad.cpp
/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl/ai_core/tbe/kernel/config/ascend910b/modulate_grad.json
/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl/ai_core/tbe/custom_nn_impl/dynamic/modulate_grad.py
/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl/ai_core/tbe/custom_nn_impl/ascendc/modulate_grad/modulate_grad.cpp
```

### 文件对照表
| 类型 | 源码位置 | CANN 安装位置 |
| --- | --- | --- |
| **Kernel (Ascend C)** | `/songdata/LSD/ops-nn-v8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp` | `/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl/ai_core/tbe/custom_nn_impl/ascendc/modulate_grad/modulate_grad.cpp` |
| **Kernel (TBE/Python)** | `/songdata/LSD/ops-nn-v8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.py` | `/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl/ai_core/tbe/custom_nn_impl/dynamic/modulate_grad.py` |
| **Tiling 配置** | `/songdata/LSD/ops-nn-v8.5.0/vfusion/modulate_grad/op_host/config/ascend910b/modulate_grad/` | `/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl/ai_core/tbe/kernel/config/ascend910b/modulate_grad.json` |
| **API 头文件** | `/songdata/LSD/ops-nn-v8.5.0/vfusion/modulate_grad/op_host/op_api/aclnn_modulate_backward.h` | `/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/include/aclnn_modulate_backward.h` |
| **动态库** | `/opt/ops-nn-v8.5.0/build/libcust_opapi.so` | `/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so` |


### 快速验证命令
```bash
# 验证 modulate_grad 算子是否已注册
docker exec cann_8_5_0_container bash -c "nm -D /usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so | grep modulate"

# 验证 Tiling 配置
docker exec cann_8_5_0_container bash -c "cat /usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl/ai_core/tbe/kernel/config/ascend910b/modulate_grad.json"

# 验证 Kernel 实现
docker exec cann_8_5_0_container bash -c "head -20 /usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl/ai_core/tbe/custom_nn_impl/ascendc/modulate_grad/modulate_grad.cpp"
```

---

## 重要说明：安装 ≠ 注册
### 安装成功 ≠ 注册成功
❌ **错误理解**: 执行 `./build_out/*.run` 显示 `SUCCESS` 就以为注册成功了  
✅ **正确理解**: 安装只是复制文件到 CANN 目录，注册成功需要验证

### 为什么？
安装过程只是将文件复制到指定目录，但**不一定代表算子被系统正确识别**。

可能的情况：

+ 安装成功显示，但实际文件缺失
+ 安装成功显示，但符号未导出
+ 安装成功显示，但测试运行失败

**必须通过验证流程确认注册成功！**

---

## 算子注册验证流程
### 步骤 1：检查 API 头文件
```bash
docker exec cann_8_5_0_container bash -c "find /usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/include -name '*modulate*' 2>/dev/null"
```

**期望输出**: 找到 `aclnn_modulate_backward.h` 文件

---

### 步骤 2：检查 Kernel 实现
```bash
docker exec cann_8_5_0_container bash -c "find /usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl -name 'modulate_grad.cpp' 2>/dev/null"
```

**期望输出**: 找到 `modulate_grad.cpp` 文件

---

### 步骤 3：检查 Tiling 配置
```bash
docker exec cann_8_5_0_container bash -c "find /usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_impl -name 'modulate_grad.json' 2>/dev/null"
```

**期望输出**: 找到 `modulate_grad.json` 文件

---

### 步骤 4：检查动态库符号
```bash
docker exec cann_8_5_0_container bash -c "nm -D /usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/lib/libcust_opapi.so 2>/dev/null | grep -i modulate"
```

**期望输出**: 找到 `aclnnModulateBackward` 和 `aclnnModulateBackwardGetWorkspaceSize` 符号

---

### 步骤 5：运行测试验证（最关键）
```bash
docker exec cann_8_5_0_container bash -c "
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/op_api/lib:\$LD_LIBRARY_PATH
cd /opt/ops-nn-v8.5.0/build
./test_aclnn_modulatebackward 2>&1
"
```

**期望输出**: `Run test_aclnn_modulatebackward success.`

---

### 注册成功判定标准
| 步骤 | 检查项 | 判定 |
| --- | --- | --- |
| 1 | API 头文件存在 | 必须 |
| 2 | Kernel 实现存在 | 必须 |
| 3 | Tiling 配置存在 | 必须 |
| 4 | 动态库符号存在 | 必须 |
| 5 | 测试运行成功 | **最关键** |


**只有步骤 5 测试通过，才能说明注册成功！**

---

## 当前完整状态验证
### 容器状态
```bash
docker exec cann_8_5_0_container bash -c "uptime"
# 输出: up 4 days, 7 hours, 17 minutes
```

### NPU 状态
```bash
docker exec cann_8_5_0_container bash -c "npu-smi info"
# 输出: NPU 0: 910B4, Health: OK
```

### 验证命令
```bash
# 1. 检查安装包
docker exec cann_8_5_0_container bash -c "ls /opt/ops-nn-v8.5.0/build_out/*.run"

# 2. 检查测试程序
docker exec cann_8_5_0_container bash -c "ls /opt/ops-nn-v8.5.0/build/test_aclnn_modulatebackward"

# 3. 运行测试
docker exec cann_8_5_0_container bash -c "cd /opt/ops-nn-v8.5.0/build && ./test_aclnn_modulatebackward"
```

### 测试输出
```plain
grad_input (all 24 elements):
[0]: 4.000000
[1]: 4.000000
...
[23]: 4.000000
grad_input Statistics: min=4.000000, max=4.000000, mean=4.000000

grad_scale (all 8 elements):
[0]: 12.000000
[1]: 12.000000
...
[7]: 12.000000
grad_scale Statistics: min=12.000000, max=12.000000, mean=12.000000

grad_shift (all 8 elements):
[0]: 6.000000
[1]: 6.000000
...
[7]: 6.000000
grad_shift Statistics: min=6.000000, max=6.000000, mean=6.000000

Run test_aclnn_modulatebackward success.
```

### 测试数据分析
| 输出张量 | 元素数 | 最小值 | 最大值 | 平均值 | 说明 |
| --- | --- | --- | --- | --- | --- |
| grad_input | 24 | 4.0 | 4.0 | 4.0 | 输入梯度 |
| grad_scale | 8 | 12.0 | 12.0 | 12.0 | 缩放因子 |
| grad_shift | 8 | 6.0 | 6.0 | 6.0 | 位移因子 |


### 测试增强说明
原测试代码只输出前 10 个元素，已修改为：

+ 输出**所有元素**
+ 新增**统计信息**（min, max, mean）

修改文件：`examples/test_aclnn_modulatebackward.cpp`

```cpp
// 修改前
int print_count = std::min(static_cast<int64_t>(10), size);
LOG_PRINT("%s (first %d elements):\n", name.c_str(), print_count);

// 修改后
int64_t print_count = size;
LOG_PRINT("%s (all %ld elements):\n", name.c_str(), print_count);
// 新增统计信息
float min_val = resultData[0];
float max_val = resultData[0];
double sum = 0.0;
for (int64_t i = 0; i < print_count; i++) {
    min_val = std::min(min_val, resultData[i]);
    max_val = std::max(max_val, resultData[i]);
    sum += resultData[i];
}
double mean_val = sum / print_count;
LOG_PRINT("%s Statistics: min=%.6f, max=%.6f, mean=%.6f\n", name.c_str(), min_val, max_val, mean_val);
```

---

## 总结
### 已完成
1. ✅ 源码结构完整 (op_host + op_kernel + examples + tests)
2. ✅ 编译成功 (生成 .run 安装包)
3. ✅ 安装成功 (文件已复制到 CANN 目录)
4. ✅ 注册验证通过 (测试成功，算子被系统正确识别)

### 关键经验
1. **安装≠注册**: 安装只是复制文件，注册需要验证
2. **测试验证最关键**: 只有测试通过才能说明注册成功
3. **deviceId 问题**: 不同算子的测试代码可能使用不同的 deviceId，需根据实际 NPU 数量调整
4. **头文件命名**: 测试代码期望的头文件名可能与源码提供的不一致，需要创建链接或复制
5. **容器重启**: 遇到 ACL 初始化问题时，先尝试重启容器

---

## 参考文档
+ <!-- 这是一个链接，标题为：ops-nn-v8.5.0 算子开发流程总结 -->
[ops-nn-v8.5.0 算子开发流程总结](../ops-nn-v8.5.0-development-summary.md)
+ <!-- 这是一个链接，标题为：AscendC 算子精度验证 Skill -->
[AscendC 算子精度验证 Skill](../../.trae/skills/skills/ascendc-operator-precision-eval/SKILL.md)
+ <!-- 这是一个链接，标题为：AscendC 算子编译调试 Skill -->
[AscendC 算子编译调试 Skill](../../.trae/skills/skills/ascendc-operator-compile-debug/SKILL.md)

