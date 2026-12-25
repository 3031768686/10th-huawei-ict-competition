/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * ============================================================================
 * 重建说明
 * ----------------------------------------------------------------------------
 * 本文件根据《第十届华为ICT大赛中国总决赛-挑战赛解决方案》赛题 2 答辩思路，
 * 在 ops-math math/cholesky 参考实现的接口与 TilingData 结构上重建，用于展示
 * 最终方案的代码形态。它不是比赛时最终提交的原始源码（原环境在内网，未导出）。
 *
 * 对应答辩材料中的 5 项优化点：
 *   1. SecondToNRow 计算顺序调整：历史行从"按列跨步读取"改为"按行连续读取"，
 *      空间局部性优化（原实现逐元素 DataCopyPad 跨步读列，本实现一次读整段行）。
 *   2. History-row Tile 分块 + 双缓冲：TQue<..., 2> 一次搬入 historyTile 行，
 *      通过 EnQue / DeQue 让下一 Tile 的 GM->UB 搬运与当前 Tile 的 Vector 计算重叠。
 *   3. 删除不必要的 Assert 与 PipeBarrier：仅在当前主元处做一次正定性检查，
 *      同步屏障细化为 PIPE_MTE2 / PIPE_V / PIPE_MTE3，不再使用 PIPE_ALL。
 *   4. 使用 Ascend C 矢量算子 Axpy 替换 Muls + Sub：一条 Axpy 完成
 *      row += (-coeff) * historyRow，省掉临时 buffer 与一次 Sub。
 *   5. History-row 容量调优：根据 UB 预算与行步长自适应计算 historyTile。
 *
 * 注意：
 *   - 本重建版本未在 Ascend 910B 上重新编译运行，合入后请先跑功能与精度用例；
 *   - 上三角路径（ProcessTriu）为按答辩思路重写的重点；下三角路径（ProcessTril）
 *     沿用个人 Batch8 优化版实现，答辩材料的 5 项优化均围绕 SecondToNRow。
 * ============================================================================
 */

#ifndef CHOLESKY_H
#define CHOLESKY_H

#include "kernel_operator.h"

using namespace AscendC;

namespace Cholesky {
constexpr int32_t BUFFER_NUM = 1;
constexpr uint32_t BASIC_BLOCK = 32;              // 32B 对齐粒度
constexpr uint32_t ALIGN_ELEMS = 8;               // 32B / sizeof(float)
constexpr uint32_t HISTORY_TILE_MAX = 16;         // 单次搬入历史行数上限
constexpr uint32_t HISTORY_UB_BUDGET = 128 * 1024; // 历史行双缓冲的 UB 预算（字节）

template <typename T>
class Cholesky {
public:
    __aicore__ inline Cholesky(){};
    __aicore__ inline void InitTril(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, const CholeskyTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void InitTriu(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, const CholeskyTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void ProcessTril();
    __aicore__ inline void ProcessTriu();

private:
    __aicore__ inline void GetTilingData(const CholeskyTilingData* tilingData);
    __aicore__ inline void FirstColumn(uint32_t offsetPrefix, uint32_t matrixoffset);
    __aicore__ inline void SecondToNColumn(uint32_t index, uint32_t offsetPrefix, uint32_t matrixoffset);
    __aicore__ inline void SecondToNRowFinal(uint32_t index, uint32_t matrixoffset);

    template <typename T1, typename T2>
    __aicore__ inline T1 CeilA2B(T1 a, T2 b) {
        return b == 0 ? a : (a + b - 1) / b;
    }

private:
    uint32_t matSizeN = 0;
    uint32_t matrixNumCount = 0;
    uint32_t blockSize = 0;
    uint32_t blockNum = 0;
    int32_t blockIdx = 0;
    int32_t numBlocks = 0;

    // 上三角路径（重建版）参数
    uint32_t rowStride = 0;     // UB 中每行对齐后的元素个数
    uint32_t historyTile = 1;   // 每个 Tile 搬入的历史行数

    TQue<QuePosition::VECIN, BUFFER_NUM> matAQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> matLeftQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> matRightQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> matResultQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> matLQueue;
    // History-row 双缓冲队列：深度 2 使相邻 Tile 的搬运与计算可以重叠
    TQue<QuePosition::VECIN, 2> historyQueue;

    GlobalTensor<T> matAGM;
    GlobalTensor<T> outGM;
};

template <typename T>
__aicore__ inline void Cholesky<T>::InitTril(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, const CholeskyTilingData* tilingData, TPipe* pipe) {
    blockIdx = GetBlockIdx();
    numBlocks = GetBlockNum();
    GetTilingData(tilingData);

    matAGM.SetGlobalBuffer((__gm__ T*)self, matSizeN * matSizeN);
    outGM.SetGlobalBuffer((__gm__ T*)out, matSizeN * matSizeN);

    uint32_t columnBufferSize = matSizeN * BASIC_BLOCK;
    uint32_t rowBufferSize = CeilA2B(matSizeN * sizeof(T), BASIC_BLOCK) * BASIC_BLOCK;

    pipe->InitBuffer(matAQueue, BUFFER_NUM, columnBufferSize);
    pipe->InitBuffer(matLQueue, BUFFER_NUM, columnBufferSize);
    pipe->InitBuffer(matLeftQueue, BUFFER_NUM, rowBufferSize);
    pipe->InitBuffer(matRightQueue, BUFFER_NUM, rowBufferSize);
    pipe->InitBuffer(matResultQueue, BUFFER_NUM, rowBufferSize);
}

template <typename T>
__aicore__ inline void Cholesky<T>::InitTriu(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, const CholeskyTilingData* tilingData, TPipe* pipe) {
    blockIdx = GetBlockIdx();
    numBlocks = GetBlockNum();
    GetTilingData(tilingData);

    matAGM.SetGlobalBuffer((__gm__ T*)self, matSizeN * matSizeN);
    outGM.SetGlobalBuffer((__gm__ T*)out, matSizeN * matSizeN);

    // 优化点 5：History-row 容量调优
    // 在 UB 预算内尽可能一次多搬历史行；双缓冲需要 2 份空间。
    rowStride = CeilA2B(matSizeN, ALIGN_ELEMS) * ALIGN_ELEMS;
    uint32_t rowBytes = rowStride * sizeof(T);
    uint32_t maxTile = (HISTORY_UB_BUDGET / 2) / rowBytes;
    historyTile = maxTile > HISTORY_TILE_MAX ? HISTORY_TILE_MAX : maxTile;
    if (historyTile == 0) {
        historyTile = 1;
    }

    pipe->InitBuffer(matAQueue, BUFFER_NUM, rowBytes);                  // 当前行工作缓冲
    pipe->InitBuffer(historyQueue, 2, historyTile * rowBytes);          // History-row 双缓冲
}

template <typename T>
__aicore__ inline void Cholesky<T>::ProcessTril() {
    auto loopTimes = (matrixNumCount + numBlocks - 1) / numBlocks;
    for (uint32_t loopIndex = 0; loopIndex < loopTimes; loopIndex++) {
        uint32_t offsetPrefix = blockIdx + numBlocks * loopIndex;
        if (offsetPrefix < matrixNumCount) {
            uint32_t offset = offsetPrefix * matSizeN * matSizeN;
            FirstColumn(offsetPrefix, offset);
            for (uint32_t index = 1; index < matSizeN; index++) {
                SecondToNColumn(index, offsetPrefix, offset);
            }
        }
    }
}

template <typename T>
__aicore__ inline void Cholesky<T>::ProcessTriu() {
    if (blockIdx >= numBlocks) {
        return;
    }
    auto loopTimes = (matrixNumCount + numBlocks - 1) / numBlocks;
    for (uint32_t loopIndex = 0; loopIndex < loopTimes; loopIndex++) {
        uint32_t offsetPrefix = blockIdx + numBlocks * loopIndex;
        if (offsetPrefix < matrixNumCount) {
            uint32_t matrixoffset = offsetPrefix * matSizeN * matSizeN;
            for (uint32_t index = 0; index < matSizeN; index++) {
                SecondToNRowFinal(index, matrixoffset);
            }
        }
    }
}

template <typename T>
__aicore__ inline void Cholesky<T>::GetTilingData(const CholeskyTilingData* tilingData) {
    matSizeN = tilingData->matSizeN;
    matrixNumCount = tilingData->matrixNumCount;
    blockSize = tilingData->blockSize;
    blockNum = tilingData->blockNum;
}

// ---------------------------------------------------------------------------
// 下三角路径：沿用个人 V2 Batch8 优化版（批量搬运 + 细粒度同步）
// ---------------------------------------------------------------------------

template <typename T>
__aicore__ inline void Cholesky<T>::FirstColumn(uint32_t offsetPrefix, uint32_t matrixoffset) {
    LocalTensor<T> matALocal = matAQueue.AllocTensor<T>();
    DataCopyParams copyParamsMatALocal {static_cast<uint16_t>(matSizeN), sizeof(T), static_cast<uint16_t>((matSizeN - 1) * sizeof(T)), 0};
    DataCopyPadParams padParamsMatALocal {true, 0, BASIC_BLOCK / sizeof(T) - 1, 0};
    DataCopyPad(matALocal, matAGM[matrixoffset], copyParamsMatALocal, padParamsMatALocal);

    PipeBarrier<PIPE_MTE2>();

    T A11_val = matALocal.GetValue(0);
    if (matrixNumCount > 1) {
        ascendc_assert(A11_val > 0.0f, "(Batch element %d): The factorization could not be completed because the input is not positive-definite (the leading minor of order 1 is not positive-definite).\n", offsetPrefix);
    } else {
        ascendc_assert(A11_val > 0.0f, "The factorization could not be completed because the input is not positive-definite (the leading minor of order 1 is not positive-definite).\n");
    }

    T inv_sqrt_A11 = T(1.0) / sqrt(A11_val);
    Muls(matALocal, matALocal, inv_sqrt_A11, matSizeN * BASIC_BLOCK / sizeof(T));
    PipeBarrier<PIPE_V>();

    DataCopyParams dataCopyOutParams {static_cast<uint16_t>(matSizeN), sizeof(T), 0, static_cast<uint16_t>((matSizeN - 1) * sizeof(T))};
    DataCopyPad(outGM[matrixoffset], matALocal, dataCopyOutParams);
    matAQueue.FreeTensor(matALocal);
}

template <typename T>
__aicore__ inline void Cholesky<T>::SecondToNColumn(uint32_t index, uint32_t offsetPrefix, uint32_t matrixoffset) {
    LocalTensor<T> matALocal = matAQueue.AllocTensor<T>();
    DataCopyParams copyParamsMatALocal {static_cast<uint16_t>(matSizeN - index), sizeof(T), static_cast<uint16_t>((matSizeN - 1) * sizeof(T)), 0};
    DataCopyPadParams padParamsMatALocal {true, 0, BASIC_BLOCK / sizeof(T) - 1, 0};
    DataCopyPad(matALocal, matAGM[matrixoffset + index * matSizeN + index], copyParamsMatALocal, padParamsMatALocal);

    LocalTensor<T> matLeftLocal = matLeftQueue.AllocTensor<T>();
    DataCopyParams copyParamsMatLocal {1, static_cast<uint16_t>(sizeof(T) * index), 0, 0};
    DataCopyPadParams padParamsMatLocal {false, 0, 0, 0};
    DataCopyPad(matLeftLocal, outGM[matrixoffset + index * matSizeN], copyParamsMatLocal, padParamsMatLocal);

    LocalTensor<T> matLLocal = matLQueue.AllocTensor<T>();
    LocalTensor<T> matRightLocal = matRightQueue.AllocTensor<T>();
    LocalTensor<T> matResultLocal = matResultQueue.AllocTensor<T>();

    PipeBarrier<PIPE_MTE2>();

    // 批量指令下发：每次处理 8 行，降低 MTE 指令调度频率
    const uint32_t batchRows = 8;
    for (uint32_t i = 0; i < matSizeN - index; i += batchRows) {
        uint32_t actualRows = (i + batchRows <= matSizeN - index) ? batchRows : (matSizeN - index - i);

        for (uint32_t r = 0; r < actualRows; r++) {
            DataCopyPad(matRightLocal[r * BASIC_BLOCK / sizeof(T)], outGM[matrixoffset + (index + i + r) * matSizeN], copyParamsMatLocal, padParamsMatLocal);
        }
        PipeBarrier<PIPE_MTE2>();

        for (uint32_t r = 0; r < actualRows; r++) {
            Mul(matResultLocal, matLeftLocal, matRightLocal[r * BASIC_BLOCK / sizeof(T)], index);
            ReduceSum<T>(matResultLocal, matResultLocal, matResultLocal, index);
            PipeBarrier<PIPE_V>();
            matLLocal.SetValue((i + r) * BASIC_BLOCK / sizeof(T), matResultLocal.GetValue(0));
        }
    }

    Sub(matLLocal, matALocal, matLLocal, (matSizeN - index) * BASIC_BLOCK / sizeof(T));
    PipeBarrier<PIPE_V>();

    T b1 = matLLocal.GetValue(0);
    T inv_b1 = T(1.0) / sqrt(b1);
    Muls(matLLocal, matLLocal, inv_b1, (matSizeN - index) * BASIC_BLOCK / sizeof(T));
    PipeBarrier<PIPE_V>();

    DataCopyParams dataCopyOutParams {static_cast<uint16_t>(matSizeN - index), sizeof(T), 0, static_cast<uint16_t>((matSizeN - 1) * sizeof(T))};
    DataCopyPad(outGM[matrixoffset + index * matSizeN + index], matLLocal, dataCopyOutParams);

    matResultQueue.FreeTensor(matResultLocal);
    matRightQueue.FreeTensor(matRightLocal);
    matLQueue.FreeTensor(matLLocal);
    matLeftQueue.FreeTensor(matLeftLocal);
    matAQueue.FreeTensor(matALocal);
}

// ---------------------------------------------------------------------------
// 上三角路径：按答辩方案重建
//
// 数学形式（A = U^T U，按行 right-looking 计算 U）：
//   对第 index 行：
//     row(index, index:N) = A(index, index:N)
//                          - sum_{k < index} U(k, index) * U(k, index:N)
//     pivot = row(index, index)
//     U(index, index:N) = row(index, index:N) / sqrt(pivot)
//
// 原始 SecondToNRow 对每个待求元素做"按列跨步读 + 点积"；本实现对历史行
// U(k, index:N) 按行连续读取，再用 Axpy 一次更新整行。
// ---------------------------------------------------------------------------

template <typename T>
__aicore__ inline void Cholesky<T>::SecondToNRowFinal(uint32_t index, uint32_t matrixoffset) {
    const uint32_t len = matSizeN - index;
    const uint32_t vecLen = CeilA2B(len, ALIGN_ELEMS) * ALIGN_ELEMS;
    const uint8_t rightPad = static_cast<uint8_t>(vecLen - len);

    DataCopyParams rowCopyParams {1, static_cast<uint16_t>(len * sizeof(T)), 0, 0};
    DataCopyPadParams rowPadParams {true, 0, rightPad, 0};

    LocalTensor<T> rowLocal = matAQueue.AllocTensor<T>();

    // 优化点 1 的配套：当前行按行主序一次连续读入
    DataCopyPad(rowLocal, matAGM[matrixoffset + index * matSizeN + index], rowCopyParams, rowPadParams);
    PipeBarrier<PIPE_MTE2>();

    // 优化点 1 / 2 / 4 / 5：历史行按行主序分段搬入，Tile 分块 + 双缓冲，Axpy 融合更新
    for (uint32_t k = 0; k < index; k += historyTile) {
        uint32_t tileRows = (k + historyTile <= index) ? historyTile : (index - k);

        LocalTensor<T> histLocal = historyQueue.AllocTensor<T>();
        for (uint32_t r = 0; r < tileRows; r++) {
            // 连续读取历史行 U(k+r, index:N)；原实现按列跨步逐元素读取
            DataCopyPad(histLocal[r * rowStride],
                        outGM[matrixoffset + (k + r) * matSizeN + index],
                        rowCopyParams, rowPadParams);
        }
        historyQueue.EnQue(histLocal);

        LocalTensor<T> hist = historyQueue.DeQue<T>();
        for (uint32_t r = 0; r < tileRows; r++) {
            // 历史行首元素即 U(k+r, index)，作为标量系数
            T coeff = hist.GetValue(r * rowStride);
            // row -= coeff * historyRow，一条融合指令替代 Muls + Sub
            Axpy(rowLocal, hist[r * rowStride], -coeff, vecLen);
        }
        historyQueue.FreeTensor(hist);
    }

    // 优化点 3：仅保留当前主元的一次正定性检查
    PipeBarrier<PIPE_V>();
    T pivot = rowLocal.GetValue(0);
    ascendc_assert(pivot > T(0), "Cholesky: the factorization could not be completed because the input is not positive-definite.\n");

    T invSqrt = T(1.0) / sqrt(pivot);
    Muls(rowLocal, rowLocal, invSqrt, vecLen);
    PipeBarrier<PIPE_V>();

    DataCopyPad(outGM[matrixoffset + index * matSizeN + index], rowLocal, rowCopyParams);
    PipeBarrier<PIPE_MTE3>();
    matAQueue.FreeTensor(rowLocal);
}

}
#endif
