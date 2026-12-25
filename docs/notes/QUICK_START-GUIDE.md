# 算子开发快速上手指南

## 环境信息

| 项目      | 值                                                        |
| ------- | -------------------------------------------------------- |
| 容器名称    | `cann_8_5_0_container`                                   |
| CANN 版本 | `cann-8.5.0-beta.1`                                      |
| 项目路径    | `/songdata/song/ztq/ops-nn-8.5.0`                        |
| 算子目录    | `/songdata/song/ztq/ops-nn-8.5.0/vfusion/modulate_grad/` |

## 快速命令

### 编译算子

```bash
docker exec -w /songdata/song/ztq/ops-nn-8.5.0 cann_8_5_0_container bash -c \
  'source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh && bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j16'
```

### 安装算子

```bash
docker exec -w /songdata/song/ztq/ops-nn-8.5.0 cann_8_5_0_container bash -c \
  './build_out/cann-ops-nn-custom-linux.aarch64.run --quiet'
```

### 运行测试

```bash
docker exec -w /songdata/song/ztq/ops-nn-8.5.0 cann_8_5_0_container bash -c \
  'source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh && bash build.sh --run_example modulate_grad eager cust --vendor_name=custom --soc=ascend910b'
```

## 完整流程（修改代码后）

```bash
# 1. 进入容器
docker exec -it cann_8_5_0_container bash

# 2. 进入项目目录并设置环境
cd /songdata/song/ztq/ops-nn-8.5.0
source /usr/local/Ascend/cann-8.5.0-beta.1/set_env.sh

# 3. 清理旧的编译产物（可选）
rm -rf build build_out

# 4. 编译
bash build.sh --pkg --ops=modulate_grad --soc=ascend910b -j16

# 5. 安装
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet

# 6. 测试
bash build.sh --run_example modulate_grad eager cust --vendor_name=custom --soc=ascend910b
```

## 相关文件

| 文件          | 路径                                                                                            |
| ----------- | --------------------------------------------------------------------------------------------- |
| 优化后的算子代码    | `/songdata/song/ztq/ops-nn-8.5.0/vfusion/modulate_grad/op_kernel/modulate_grad.cpp`           |
| 测试用例        | `/songdata/song/ztq/ops-nn-8.5.0/vfusion/modulate_grad/examples/test_aclnn_modulate_grad.cpp` |
| 编译产物 (.run) | `/songdata/song/ztq/ops-nn-8.5.0/build_out/cann-ops-nn-custom-linux.aarch64.run`              |
| 已安装的算子      | `/usr/local/Ascend/cann-8.5.0-beta.1/opp/vendors/custom_nn/`                                  |

## 常见问题

### Q: 运行报 161001 错误

A: 算子未正确安装。执行安装命令：

```bash
./build_out/cann-ops-nn-custom-linux.aarch64.run --quiet
```

### Q: 运行报 161002 错误

A: 测试用例参数错误。检查 Tensor 的 shape 是否正确：

- grad\_output, input: \[B, L, D] (3D)
- scale, shift: \[B, D] (2D)

### Q: 报 undefined symbol 错误

A: 编译的算子没有注册到系统中。需要重新编译并安装。

## 性能优化说明

当前 `modulate_grad.cpp` 已应用以下优化：

1. **Double Buffer**: Queue 深度从 1 改为 2，实现数据搬运与计算重叠
2. **流水线优化**: 移除冗余的 `PipeBarrier<PIPE_ALL>`，改用精细化同步

优化后需验证精度和性能提升。
