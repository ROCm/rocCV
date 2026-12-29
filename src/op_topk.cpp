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

#include "op_topk.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "common/validation_helpers.hpp"
#include "core/hip_assert.h"
#include "details/axis_wrapper.hpp"
#include "kernels/device/topk_device.hpp"
#include "kernels/host/topk_host.hpp"

namespace roccv {
void TopK::operator()(hipStream_t stream, const Tensor& input, const Tensor& indices, const Tensor& values,
                      int32_t axis, bool sorted, float scoreThreshold, eDeviceType device) const {
    // Validate input tensor
    CHECK_TENSOR_DEVICE(input, device);
    CHECK_TENSOR_DATATYPES(input, DATA_TYPE_F32);
    CHECK_TENSOR_LAYOUT(input, TENSOR_LAYOUT_NW, TENSOR_LAYOUT_NC, TENSOR_LAYOUT_NWC, TENSOR_LAYOUT_HWC,
                        TENSOR_LAYOUT_CHW, TENSOR_LAYOUT_NHWC, TENSOR_LAYOUT_NCHW);

    // Validate output tensors
    CHECK_TENSOR_DEVICE(indices, device);
    CHECK_TENSOR_DATATYPES(indices, DATA_TYPE_S32);
    CHECK_TENSOR_COMPARISON(indices.layout() == input.layout());

    const int selectedAxis = NormalizeAxis(axis, input.rank());
    for (int i = 0; i < input.rank(); i++) {
        CHECK_TENSOR_COMPARISON(i == selectedAxis || indices.shape(i) == input.shape(i));
    }

    CHECK_TENSOR_DEVICE(values, device);
    CHECK_TENSOR_DATATYPES(values, DATA_TYPE_F32);
    CHECK_TENSOR_COMPARISON(values.shape() == indices.shape());

    const auto inputPtr = input.exportData<TensorDataStrided>().basePtr();
    if (values.exportData<TensorDataStrided>().basePtr() == inputPtr ||
        indices.exportData<TensorDataStrided>().basePtr() == inputPtr) {
        throw Exception("The outputs must not use the same memory as the input.", eStatusType::INVALID_COMBINATION);
    }

    if (hasDimExceedingInt32(input) || hasDimExceedingInt32(indices)) {
        throw Exception("Tensor dimensions exceed int32_t limits.", eStatusType::INVALID_OPERATION);
    }

    if (std::isnan(scoreThreshold)) {
        throw Exception("Score threshold must not be NaN.", eStatusType::INVALID_VALUE);
    }

    auto inputWrapper = MakeAxisLastWrapper<float>(input, selectedAxis);
    auto indicesWrapper = MakeAxisLastWrapper<int>(indices, selectedAxis);
    auto valuesWrapper = MakeAxisLastWrapper<float>(values, selectedAxis);

    switch (device) {
        case eDeviceType::GPU: {
            // Both kernels always sort, which also keeps the result deterministic if !sorted.
            const int64_t k = indicesWrapper.shape[3];
            const int64_t size = inputWrapper.shape[3];
            const int64_t rows = inputWrapper.shape[1] * inputWrapper.shape[2];

            // A row of up to 256 elements fits into a single block of the other kernel, which needs no setup.
            if (size > 256 && std::min(k, size) <= Kernels::Device::topkSelectMaxK &&
                rows <= std::numeric_limits<uint32_t>::max() / Kernels::Device::topkSelectBlockSize) {
                dim3 block(Kernels::Device::topkSelectBlockSize);
                dim3 grid(rows, 1, inputWrapper.shape[0]);
                Kernels::Device::topk_select<<<grid, block, 0, stream>>>(inputWrapper, indicesWrapper, valuesWrapper,
                                                                         scoreThreshold);
                HIP_VALIDATE_NO_ERRORS(hipGetLastError());
                break;
            }

            dim3 clearBlock(std::min<int64_t>(k, 256));
            dim3 block(std::min<int64_t>(size, 256));

            // The y and z grid dimensions are limited to 65536 on some GPUs, so d1 and d2 share x. HIP does not report
            // it if the number of threads in x exceeds 32 bits.
            if (rows > std::numeric_limits<uint32_t>::max() / std::max(clearBlock.x, block.x)) {
                throw Exception("Input tensor has too many rows for a single launch.", eStatusType::INVALID_OPERATION);
            }

            dim3 clearGrid(rows, (k + clearBlock.x - 1) / clearBlock.x, inputWrapper.shape[0]);
            Kernels::Device::topk_clear<<<clearGrid, clearBlock, 0, stream>>>(indicesWrapper, valuesWrapper);
            HIP_VALIDATE_NO_ERRORS(hipGetLastError());

            dim3 grid(rows, (size + block.x - 1) / block.x, inputWrapper.shape[0]);
            Kernels::Device::topk<<<grid, block, 0, stream>>>(inputWrapper, indicesWrapper, valuesWrapper,
                                                              scoreThreshold);
            HIP_VALIDATE_NO_ERRORS(hipGetLastError());
            break;
        }

        case eDeviceType::CPU: {
            Kernels::Host::topk(inputWrapper, indicesWrapper, valuesWrapper, sorted, scoreThreshold);
            break;
        }
    }
}
}  // namespace roccv
