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

#include <array>
#include <cstdint>
#include <string>

#include "core/exception.hpp"
#include "core/status_type.h"
#include "core/tensor.hpp"
#include "core/tensor_data.hpp"
#include "core/wrappers/generic_tensor_wrapper.hpp"

namespace roccv {

/**
 * @brief Converts an axis which may be negative (-1 is the last dimension) into a dimension index.
 *
 * @param[in] axis The axis to convert.
 * @param[in] rank The rank of the tensor the axis refers to.
 * @return The dimension index in the range [0, rank).
 */
inline int NormalizeAxis(int32_t axis, int rank) {
    if (axis < -rank || axis >= rank) {
        throw Exception("Invalid axis = " + std::to_string(axis) + ": Must be in the range [-rank, rank).",
                        eStatusType::INVALID_VALUE);
    }
    return axis < 0 ? axis + rank : axis;
}

/**
 * @brief Wraps a tensor with at most 3 dimensions besides the given axis as a rank 4 tensor with that axis moved last.
 * Missing dimensions have size 1. No data is copied.
 *
 * @tparam T The datatype of the tensor's elements.
 * @param[in] tensor The tensor to wrap.
 * @param[in] axis The dimension to move last, or -1 if the tensor does not have it.
 * @return A wrapper indexed as at(d0, d1, d2, axis).
 */
template <typename T>
GenericTensorWrapper<T> MakeAxisLastWrapper(const Tensor& tensor, int axis) {
    auto tensorData = tensor.exportData<TensorDataStrided>();

    std::array<int64_t, ROCCV_TENSOR_MAX_RANK> shape, strides;
    shape.fill(1);
    strides.fill(0);

    int nextDim = 2;
    for (int i = tensor.rank() - 1; i >= 0; i--) {
        const int dim = (i == axis) ? 3 : nextDim--;
        shape[dim] = tensor.shape(i);
        strides[dim] = tensorData.stride(i);
    }

    return GenericTensorWrapper<T>(tensorData.basePtr(), shape, strides, 4);
}
}  // namespace roccv
