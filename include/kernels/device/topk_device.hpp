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

#include <algorithm>
#include <bit>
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
// This needs up to size^2 comparisons per row, so it is only used for short rows and a large k. See topk_select.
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

constexpr uint32_t topkSelectBlockSize = 1024;
constexpr uint32_t topkSelectMaxK = 4096;  // Must be a power of two. Uses 32 KiB of shared memory.

// One block handles one row (blockIdx.y is unused). It finds the k-th largest element with a radix select, collects the
// elements from there on in shared memory and sorts them. The row is read 1 to 4 times if there are few equal values
// and at most 7 times. min(k, size) must not exceed topkSelectMaxK.
//
// Elements are compared by a 64 bit key: the score with its bits changed so that they order as an unsigned integer,
// followed by the distance to the end of the row. No two keys are equal and the largest key comes first in the output.
__global__ void topk_select(roccv::GenericTensorWrapper<float> input, roccv::GenericTensorWrapper<int> indices,
                            roccv::GenericTensorWrapper<float> values, float scoreThreshold) {
    constexpr int digitBits = 11;
    constexpr uint32_t numBins = 1 << digitBits;
    __shared__ union {
        uint32_t tree[2 * numBins];  // The upper half is the histogram. Below, node i is the sum of 2i and 2i + 1.
        uint64_t best[topkSelectMaxK];
    } shared;
    __shared__ uint32_t numBest;

    const uint32_t numD2 = input.shape[2];
    const uint32_t d0 = blockIdx.z;
    const uint32_t d1 = blockIdx.x / numD2;
    const uint32_t d2 = blockIdx.x % numD2;
    const float* row = &input.at(d0, d1, d2, 0);
    const int64_t step = input.strides[3] / static_cast<int64_t>(sizeof(float));

    const uint32_t size = input.shape[3];
    const uint32_t k = indices.shape[3];
    const uint32_t capacity = std::bit_ceil(std::min(k, size));
    const int indexBits = std::bit_width(size - 1);

    // Returns 0 for elements which must not be selected, which no other element has.
    const auto getKey = [&](uint32_t i) -> uint64_t {
        const float score = row[i * step];
        if (!(score >= scoreThreshold)) return 0;                                  // Also skips NaN
        const uint32_t bits = score == 0.0f ? 0 : std::bit_cast<uint32_t>(score);  // -0 equals +0
        const uint32_t ordered = bits >> 31 ? ~bits : bits | 0x80000000u;
        return static_cast<uint64_t>(ordered) << indexBits | (size - 1 - i);
    };

    // Narrow down the smallest key to collect, one digit at a time, until the collected keys fit.
    uint64_t minKey = 0;
    uint32_t numKeys = size;  // Upper bound for the number of keys >= minKey
    uint32_t numMissing = k;  // How many of the top k have the same leading digits as minKey
    for (int shift = 32 + indexBits; numKeys > capacity;) {
        const int lastShift = shift;
        shift = std::max(shift - digitBits, 0);

        __syncthreads();
        for (uint32_t i = threadIdx.x; i < 2 * numBins; i += blockDim.x) shared.tree[i] = 0;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < size; i += blockDim.x) {
            const uint64_t key = getKey(i);
            if (key != 0 && key >> lastShift == minKey >> lastShift) {
                atomicAdd(&shared.tree[numBins + (key >> shift) % numBins], 1u);
            }
        }
        for (uint32_t width = numBins / 2; width > 1; width /= 2) {  // The root is not needed
            __syncthreads();
            for (uint32_t i = width + threadIdx.x; i < 2 * width; i += blockDim.x) {
                shared.tree[i] = shared.tree[2 * i] + shared.tree[2 * i + 1];
            }
        }
        __syncthreads();

        // Walk down to the bin which contains the k-th key, or to the lowest bin if there are fewer than k keys.
        uint32_t node = 1;
        while (node < numBins) {
            node = 2 * node + 1;
            if (numMissing > shared.tree[node]) numMissing -= shared.tree[node--];
        }
        minKey |= static_cast<uint64_t>(node - numBins) << shift;
        numKeys = k - numMissing + shared.tree[node];
    }

    __syncthreads();
    for (uint32_t i = threadIdx.x; i < capacity; i += blockDim.x) shared.best[i] = 0;
    if (threadIdx.x == 0) numBest = 0;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < size; i += blockDim.x) {
        const uint64_t key = getKey(i);
        if (key != 0 && key >= minKey) shared.best[atomicAdd(&numBest, 1u)] = key;
    }
    __syncthreads();

    // Bitonic sort, largest key first. Unused slots are 0 and stay at the end.
    const uint32_t sortSize = std::bit_ceil(numBest);
    for (uint32_t length = 2; length <= sortSize; length *= 2) {
        for (uint32_t distance = length / 2; distance > 0; distance /= 2) {
            for (uint32_t i = threadIdx.x; i < sortSize / 2; i += blockDim.x) {
                const uint32_t a = i + (i & ~(distance - 1));
                const uint32_t b = a ^ (distance == length / 2 ? length - 1 : distance);
                const uint64_t keyA = shared.best[a], keyB = shared.best[b];
                if (keyA < keyB) {
                    shared.best[a] = keyB;
                    shared.best[b] = keyA;
                }
            }
            __syncthreads();
        }
    }

    for (uint32_t slot = threadIdx.x; slot < k; slot += blockDim.x) {
        const uint64_t key = slot < capacity ? shared.best[slot] : 0;
        const int idx = key != 0 ? static_cast<int>(size - 1 - (key & ((1ull << indexBits) - 1))) : -1;
        indices.at(d0, d1, d2, slot) = idx;
        values.at(d0, d1, d2, slot) = idx >= 0 ? row[idx * step] : -std::numeric_limits<float>::infinity();
    }
}
}  // namespace Device
}  // namespace Kernels
