#!/usr/bin/env bash
# 编译、安装并运行 Cholesky 算子示例（Ascend 910B / CANN 9.0.0-beta.2）
#
# 用法：
#   WORKSPACE=/path/to/workspace bash scripts/build_test_cholesky.sh
#
# 前置条件：
#   1. 已将 solutions/cholesky/ 下的文件覆盖到 <WORKSPACE>/ops-math-9.0.0-beta.2/math/cholesky/
#   2. 当前环境为包含 NPU 与 CANN 的容器（root 用户）
set -euo pipefail

WORKSPACE=${WORKSPACE:-"/data/question2/ztq"}
CANN_ENV=${CANN_ENV:-"/usr/local/Ascend/cann-9.0.0-beta.2/set_env.sh"}
OPS_DIR="${WORKSPACE}/ops-math-9.0.0-beta.2"

if [[ ! -d "${OPS_DIR}" ]]; then
    echo "[ERROR] 找不到 ops-math 工程目录: ${OPS_DIR}" >&2
    echo "        请通过 WORKSPACE=/path/to/workspace 指定工作目录" >&2
    exit 1
fi

if [[ ! -f "${CANN_ENV}" ]]; then
    echo "[ERROR] 找不到 CANN 环境脚本: ${CANN_ENV}" >&2
    exit 1
fi

source "${CANN_ENV}"

cd "${OPS_DIR}"

echo "==> 清理旧的构建产物"
rm -rf build build_out

echo "==> 编译 cholesky 算子（ascend910b）"
bash build.sh --pkg --ops=cholesky --soc=ascend910b -j64

echo "==> 安装算子"
./build_out/cann-ops-math-custom_linux-aarch64.run --install

echo "==> 运行示例测试（eager / custom）"
export LD_LIBRARY_PATH="/usr/local/Ascend/cann-9.0.0-beta.2/opp/vendors/custom_math/op_api/lib:${LD_LIBRARY_PATH:-}"
bash build.sh --run_example cholesky eager cust --vendor_name=custom --soc=ascend910b

echo "==> Done"
