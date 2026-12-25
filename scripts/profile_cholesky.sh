#!/usr/bin/env bash
# 使用 msprof 采集 Cholesky 算子性能数据
#
# 用法：
#   WORKSPACE=/path/to/workspace bash scripts/profile_cholesky.sh [output_tag]
#
# 采集指标：PipeUtilization, MemoryUB, ArithmeticUtilization
set -euo pipefail

WORKSPACE=${WORKSPACE:-"/data/question2/ztq"}
CANN_ENV=${CANN_ENV:-"/usr/local/Ascend/cann-9.0.0-beta.2/set_env.sh"}
TAG=${1:-"run_$(date +%Y%m%d_%H%M%S)"}
OUT_DIR="${WORKSPACE}/ztq-result/${TAG}"
APP="${WORKSPACE}/ops-math-9.0.0-beta.2/build/test_aclnn_cholesky"

if [[ ! -f "${CANN_ENV}" ]]; then
    echo "[ERROR] 找不到 CANN 环境脚本: ${CANN_ENV}" >&2
    exit 1
fi

if [[ ! -x "${APP}" ]]; then
    echo "[ERROR] 找不到可执行测试程序: ${APP}" >&2
    echo "        请先运行 scripts/build_test_cholesky.sh" >&2
    exit 1
fi

source "${CANN_ENV}"

mkdir -p "${OUT_DIR}"

echo "==> 采集输出目录: ${OUT_DIR}"
msprof op \
    --output="${OUT_DIR}" \
    --kernel-name="Cholesky*" \
    --application="${APP}" \
    --aic-metrics=PipeUtilization,MemoryUB,ArithmeticUtilization

echo "==> 采集完成，关键文件："
find "${OUT_DIR}" -maxdepth 3 -name "OpBasicInfo.csv" -o -name "PipeUtilization.csv" -o -name "MemoryUB.csv" -o -name "ArithmeticUtilization.csv"

echo "==> 查看 Task Duration："
find "${OUT_DIR}" -name "OpBasicInfo.csv" -exec head -2 {} \;
