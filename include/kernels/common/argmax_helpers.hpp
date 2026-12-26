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

namespace Kernels {
/**
 * @brief Finds the index of the largest value in a row. The lowest index wins ties. NaN compares lower than every other
 * value, so index 0 is returned if the whole row is NaN.
 *
 * @param[in] row The first element of the row.
 * @param[in] step The distance between neighbouring elements of the row, in elements.
 * @param[in] size The number of elements in the row.
 * @return The index of the largest value.
 */
inline __device__ __host__ int ArgMaxRow(const float* row, int64_t step, int size) {
    int bestIdx = 0;
    float best = row[0];
    for (int i = 1; i < size; i++) {
        const float value = row[i * step];
        // !(value <= best) is also true when best is NaN, value == value is only false when value is NaN.
        if (!(value <= best) && value == value) {
            best = value;
            bestIdx = i;
        }
    }
    return bestIdx;
}
}  // namespace Kernels
