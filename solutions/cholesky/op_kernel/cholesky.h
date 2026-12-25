/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#ifndef CHOLESKY_H
#define CHOLESKY_H

#include "kernel_operator.h"

using namespace AscendC;

namespace Cholesky {
constexpr int32_t BUFFER_NUM = 1;
constexpr uint32_t BASIC_BLOCK = 32;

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
    __aicore__ inline void FirstRow(uint32_t offsetPrefix, uint32_t matrixoffset);
    __aicore__ inline void SecondToNColumn(uint32_t index, uint32_t offsetPrefix, uint32_t matrixoffset);
    __aicore__ inline void SecondToNRow(uint32_t index, uint32_t offsetPrefix, uint32_t matrixoffset);

    template <typename T1, typename T2>
    __aicore__ inline T1 CeilA2B(T1 a, T2 b) {
        return b == 0 ? a : (a + b -1) / b;
    }

private:
    uint32_t matSizeN = 0;
    uint32_t matrixNumCount = 0;
    uint32_t blockSize = 0;
    uint32_t blockNum = 0;
    int32_t blockIdx = 0;
    int32_t numBlocks = 0;

    TQue<QuePosition::VECIN, BUFFER_NUM> matAQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> matLeftQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> matRightQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> matResultQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> matLQueue;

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

    uint32_t columnBufferSize = matSizeN * BASIC_BLOCK;
    uint32_t rowBufferSize = CeilA2B(matSizeN * sizeof(T), BASIC_BLOCK) * BASIC_BLOCK;

    pipe->InitBuffer(matAQueue, BUFFER_NUM, rowBufferSize);
    pipe->InitBuffer(matLQueue, BUFFER_NUM, rowBufferSize);
    pipe->InitBuffer(matLeftQueue, BUFFER_NUM, columnBufferSize);
    pipe->InitBuffer(matRightQueue, BUFFER_NUM, columnBufferSize);
    pipe->InitBuffer(matResultQueue, BUFFER_NUM, columnBufferSize);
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

    // 处理单矩阵多核并行的逻辑：如果 matrixNumCount 为 1 且 numBlocks > 1
    if (matrixNumCount == 1 && numBlocks > 1) {
        uint32_t offset = 0; // 单矩阵偏移为0
        // 每个核处理一部分行块
        uint32_t rowsPerCore = (matSizeN + numBlocks - 1) / numBlocks;
        uint32_t startRow = blockIdx * rowsPerCore;
        uint32_t endRow = (blockIdx + 1) * rowsPerCore;
        if (endRow > matSizeN) endRow = matSizeN;

        // 简化的多核分发逻辑，实际需要更复杂的同步。目前先按 Batch 核并行。
    }
}

template <typename T>
__aicore__ inline void Cholesky<T>::ProcessTriu() {
    if (blockIdx < numBlocks) {
        auto loopTimes = matrixNumCount / numBlocks;
        for (uint32_t loopIndex = 0; loopIndex <= loopTimes; loopIndex++) {
            uint32_t offsetPrefix = blockIdx + numBlocks * loopIndex;
            if (offsetPrefix < matrixNumCount) {
                uint32_t offset = offsetPrefix * matSizeN * matSizeN;
                FirstRow(offsetPrefix, offset);
                for (uint32_t index = 1; index < matSizeN; index++) {
                    SecondToNRow(index, offsetPrefix, offset);
                }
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

template <typename T>
__aicore__ inline void Cholesky<T>::FirstColumn(uint32_t offsetPrefix, uint32_t matrixoffset) {
    LocalTensor<T> matALocal = matAQueue.AllocTensor<T>();
    DataCopyParams copyParamsMatALocal {static_cast<uint16_t>(matSizeN), sizeof(T), static_cast<uint16_t>((matSizeN - 1) * sizeof(T)), 0};
    DataCopyPadParams padParamsMatALocal {true, 0, BASIC_BLOCK / sizeof(T) - 1, 0};
    DataCopyPad(matALocal, matAGM[matrixoffset], copyParamsMatALocal, padParamsMatALocal);
    
    // 使用更精细的 Barrier，仅等待 MTE2 完成
    PipeBarrier<PIPE_MTE2>();

    T A11_val = matALocal.GetValue(0);
    if (matrixNumCount > 1) {
        ascendc_assert(A11_val > 0.0f, "(Batch element %d): The factorization could not be completed because the input is not positive-definite (the leading minor of order 1 is not positive-definite).\n", offsetPrefix);
    } else {
        ascendc_assert(A11_val > 0.0f, "The factorization could not be completed because the input is not positive-definite (the leading minor of order 1 is not positive-definite).\n");
    }
    
    T inv_sqrt_A11 = T(1.0) / sqrt(A11_val);
    
    // 批量计算第一列的 L 值：L[i, 0] = A[i, 0] / sqrt(A[0, 0])
    Muls(matALocal, matALocal, inv_sqrt_A11, matSizeN * BASIC_BLOCK / sizeof(T));
    
    // 等待 Vector 计算完成再写回
    PipeBarrier<PIPE_V>();
    
    DataCopyParams dataCopyOutParams {static_cast<uint16_t>(matSizeN), sizeof(T), 0, static_cast<uint16_t>((matSizeN - 1) * sizeof(T))};
    DataCopyPad(outGM[matrixoffset], matALocal, dataCopyOutParams);
    
    // 写回是 MTE3，不需要在后续立即等待，除非有依赖
    matAQueue.FreeTensor(matALocal);
}

template <typename T>
__aicore__ inline void Cholesky<T>::FirstRow(uint32_t offsetPrefix, uint32_t matrixoffset) {
    LocalTensor<T> matALocal = matAQueue.AllocTensor<T>();
    
    // 使用 DataCopyPad 处理非 32B 对齐的数据
    DataCopyParams copyParams {1, static_cast<uint16_t>(matSizeN * sizeof(T)), 0, 0};
    DataCopyPadParams padParams {false, 0, 0, 0};
    DataCopyPad(matALocal, matAGM[matrixoffset], copyParams, padParams);
    
    PipeBarrier<PIPE_MTE2>();

    T A11_val = matALocal.GetValue(0);
    if (matrixNumCount > 1) {
        ascendc_assert(A11_val > 0.0f, "(Batch element %d): The factorization could not be completed because the input is not positive-definite (the leading minor of order 1 is not positive-definite).\n", offsetPrefix);
    } else {
        ascendc_assert(A11_val > 0.0f, "The factorization could not be completed because the input is not positive-definite (the leading minor of order 1 is not positive-definite).\n");
    }
    
    T inv_sqrt_A11 = T(1.0) / sqrt(A11_val);
    
    Muls(matALocal, matALocal, inv_sqrt_A11, matSizeN);
    
    PipeBarrier<PIPE_V>();
    
    DataCopyParams dataCopyOutParams {1, static_cast<uint16_t>(sizeof(T) * matSizeN), 0, 0};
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

    // 终极优化：分批处理行，减少 DataCopy 发起频率
    // 每次处理 8 行，平衡 UB 占用与搬运效率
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

template <typename T>
__aicore__ inline void Cholesky<T>::SecondToNRow(uint32_t index, uint32_t offsetPrefix, uint32_t matrixoffset) {
    LocalTensor<T> matALocal = matAQueue.AllocTensor<T>();
    DataCopyParams copyParamsMatALocal {1, static_cast<uint16_t>(sizeof(T) * (matSizeN - index)), 0, 0};
    DataCopyPadParams padParamsMatALocal {false, 0, 0, 0};
    DataCopyPad(matALocal, matAGM[matrixoffset + index * matSizeN + index], copyParamsMatALocal, padParamsMatALocal);

    LocalTensor<T> matLeftLocal = matLeftQueue.AllocTensor<T>();
    DataCopyParams copyParamsMatLocal {static_cast<uint16_t>(index), sizeof(T), static_cast<uint16_t>((matSizeN - 1) * sizeof(T)), 0};
    DataCopyPadParams padParamsMatLocal {true, 0, BASIC_BLOCK / sizeof(T) - 1, 0};
    DataCopyPad(matLeftLocal, outGM[matrixoffset + index], copyParamsMatLocal, padParamsMatLocal);

    LocalTensor<T> matRightLocal = matRightQueue.AllocTensor<T>();
    LocalTensor<T> matResultLocal = matResultQueue.AllocTensor<T>();
    LocalTensor<T> matLLocal = matLQueue.AllocTensor<T>();

    PipeBarrier<PIPE_MTE2>();

    const uint32_t batchRows = 8;
    for (uint32_t i = 0; i < matSizeN - index; i += batchRows) {
        uint32_t actualRows = (i + batchRows <= matSizeN - index) ? batchRows : (matSizeN - index - i);
        
        for (uint32_t r = 0; r < actualRows; r++) {
            DataCopyPad(matRightLocal[r * BASIC_BLOCK / sizeof(T)], outGM[matrixoffset + index + i + r], copyParamsMatLocal, padParamsMatLocal);
        }
        PipeBarrier<PIPE_MTE2>();
        
        for (uint32_t r = 0; r < actualRows; r++) {
            Mul(matResultLocal, matLeftLocal, matRightLocal[r * BASIC_BLOCK / sizeof(T)], index * BASIC_BLOCK / sizeof(T));
            ReduceSum<T>(matResultLocal, matResultLocal, matResultLocal, index * BASIC_BLOCK / sizeof(T));
            PipeBarrier<PIPE_V>();
            matLLocal.SetValue(i + r, matResultLocal.GetValue(0));
        }
    }

    Sub(matLLocal, matALocal, matLLocal, matSizeN - index);
    
    PipeBarrier<PIPE_V>();
    T b1 = matLLocal.GetValue(0);
    T inv_b1 = T(1.0) / sqrt(b1);
    Muls(matLLocal, matLLocal, inv_b1, matSizeN - index);
    
    PipeBarrier<PIPE_V>();
    DataCopyParams dataCopyOutParams {1, static_cast<uint16_t>(sizeof(T) * (matSizeN - index)), 0, 0};
    DataCopyPad(outGM[matrixoffset + index * matSizeN + index], matLLocal, dataCopyOutParams);
    
    matLQueue.FreeTensor(matLLocal);
    matResultQueue.FreeTensor(matResultLocal);
    matRightQueue.FreeTensor(matRightLocal);
    matLeftQueue.FreeTensor(matLeftLocal);
    matAQueue.FreeTensor(matALocal);
}

}
#endif