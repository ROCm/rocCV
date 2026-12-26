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

#include "core/wrappers/generic_tensor_wrapper.hpp"
#include "kernels/common/argmax_helpers.hpp"

namespace Kernels {
namespace Device {
// All tensors are indexed as (d0, d1, d2, axis). One thread reduces one row: y is d0, x covers d1 and d2.
__global__ void argmax(roccv::GenericTensorWrapper<float> input, roccv::GenericTensorWrapper<int> indices,
                       roccv::GenericTensorWrapper<float> values) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= input.shape[1] * input.shape[2]) return;

    const uint32_t numD2 = input.shape[2];
    const uint32_t d0 = blockIdx.y;
    const uint32_t d1 = x / numD2;
    const uint32_t d2 = x % numD2;
    const float* row = &input.at(d0, d1, d2, 0);
    const int64_t step = input.strides[3] / static_cast<int64_t>(sizeof(float));
    const int best = ArgMaxRow(row, step, input.shape[3]);

    indices.at(d0, d1, d2, 0) = best;
    values.at(d0, d1, d2, 0) = row[best * step];
}
}  // namespace Device
}  // namespace Kernels
