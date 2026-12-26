/**
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>

#include "core/wrappers/generic_tensor_wrapper.hpp"

namespace Kernels {
namespace Device {
// All tensors are indexed as (d0, d1, d2, axis). blockIdx.x is the row within d0 (d1 and d2),
// blockIdx.y is the part of the row the block handles and blockIdx.z is d0.

// Marks every output slot as empty.
__global__ void topk_clear(roccv::GenericTensorWrapper<int> indices, roccv::GenericTensorWrapper<float> values) {
    const int64_t slot = blockIdx.y * blockDim.x + threadIdx.x;
    if (slot >= indices.shape[3]) return;

    const uint32_t numD2 = indices.shape[2];
    const uint32_t d0 = blockIdx.z;
    const uint32_t d1 = blockIdx.x / numD2;
    const uint32_t d2 = blockIdx.x % numD2;
    indices.at(d0, d1, d2, slot) = -1;
    values.at(d0, d1, d2, slot) = -std::numeric_limits<float>::infinity();
}

// One thread handles one input element. It counts the elements which come before it in the sorted order, which is also
// the output slot the element belongs to, and stops once the top k is full.
// This needs up to size^2 comparisons per row. Rows with 100k+ elements would be better served by a radix select.
__global__ void topk(roccv::GenericTensorWrapper<float> input, roccv::GenericTensorWrapper<int> indices,
                     roccv::GenericTensorWrapper<float> values, float scoreThreshold) {
    const int64_t x = blockIdx.y * blockDim.x + threadIdx.x;
    if (x >= input.shape[3]) return;

    const uint32_t numD2 = input.shape[2];
    const uint32_t d0 = blockIdx.z;
    const uint32_t d1 = blockIdx.x / numD2;
    const uint32_t d2 = blockIdx.x % numD2;
    const float* row = &input.at(d0, d1, d2, 0);
    const int64_t step = input.strides[3] / static_cast<int64_t>(sizeof(float));

    const int idx = x;
    const float score = row[idx * step];
    if (!(score >= scoreThreshold)) return;  // Also skips NaN

    const int size = input.shape[3];
    const int k = indices.shape[3];
    int slot = 0;
    for (int i = 0; i < size && slot < k; i++) {
        const float other = row[i * step];
        slot += other > score || (other == score && i < idx);
    }

    if (slot < k) {
        indices.at(d0, d1, d2, slot) = idx;
        values.at(d0, d1, d2, slot) = score;
    }
}
}  // namespace Device
}  // namespace Kernels
