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

#include "core/wrappers/generic_tensor_wrapper.hpp"
#include "kernels/common/argmax_helpers.hpp"

namespace Kernels {
namespace Host {
// All tensors are indexed as (d0, d1, d2, axis).
inline void argmax(roccv::GenericTensorWrapper<float> input, roccv::GenericTensorWrapper<int> indices,
                   roccv::GenericTensorWrapper<float> values) {
    const int64_t step = input.strides[3] / static_cast<int64_t>(sizeof(float));

#pragma omp parallel for collapse(3)
    for (int64_t z = 0; z < input.shape[0]; z++) {
        for (int64_t y = 0; y < input.shape[1]; y++) {
            for (int64_t x = 0; x < input.shape[2]; x++) {
                const float* row = &input.at(z, y, x, 0);
                const int best = ArgMaxRow(row, step, input.shape[3]);

                indices.at(z, y, x, 0) = best;
                values.at(z, y, x, 0) = row[best * step];
            }
        }
    }
}
}  // namespace Host
}  // namespace Kernels
