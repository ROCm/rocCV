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

#include "op_argmax.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>

#include "common/validation_helpers.hpp"
#include "core/hip_assert.h"
#include "details/axis_wrapper.hpp"
#include "kernels/device/argmax_device.hpp"
#include "kernels/host/argmax_host.hpp"

namespace roccv {
namespace {
// Checks that the output has the input's shape with the reduced axis either set to 1 or removed.
bool IsReducedShape(const Tensor& input, const Tensor& output, int axis) {
    const bool axisKept = output.rank() == input.rank();
    if (axisKept ? output.layout() != input.layout() : output.rank() != input.rank() - 1) return false;

    int outputDim = 0;
    for (int i = 0; i < input.rank(); i++) {
        if (i == axis && !axisKept) continue;
        if (output.shape(outputDim++) != (i == axis ? 1 : input.shape(i))) return false;
    }
    return true;
}
}  // namespace

void ArgMax::operator()(hipStream_t stream, const Tensor& input, const Tensor& indices, const Tensor& values,
                        int32_t axis, eDeviceType device) const {
    // Validate input tensor
    CHECK_TENSOR_DEVICE(input, device);
    CHECK_TENSOR_DATATYPES(input, DATA_TYPE_F32);
    CHECK_TENSOR_LAYOUT(input, TENSOR_LAYOUT_NW, TENSOR_LAYOUT_NC, TENSOR_LAYOUT_NWC, TENSOR_LAYOUT_HWC,
                        TENSOR_LAYOUT_CHW, TENSOR_LAYOUT_NHWC, TENSOR_LAYOUT_NCHW);
    if (hasDimExceedingInt32(input)) {
        throw Exception("Input tensor dimensions exceed int32_t limits.", eStatusType::INVALID_OPERATION);
    }

    const int reducedAxis = NormalizeAxis(axis, input.rank());

    // Validate output tensors
    CHECK_TENSOR_DEVICE(indices, device);
    CHECK_TENSOR_DATATYPES(indices, DATA_TYPE_S32);
    CHECK_TENSOR_COMPARISON(IsReducedShape(input, indices, reducedAxis));

    CHECK_TENSOR_DEVICE(values, device);
    CHECK_TENSOR_DATATYPES(values, DATA_TYPE_F32);
    CHECK_TENSOR_COMPARISON(values.shape() == indices.shape());

    const int outputAxis = indices.rank() == input.rank() ? reducedAxis : -1;
    auto inputWrapper = MakeAxisLastWrapper<float>(input, reducedAxis);
    auto indicesWrapper = MakeAxisLastWrapper<int>(indices, outputAxis);
    auto valuesWrapper = MakeAxisLastWrapper<float>(values, outputAxis);

    switch (device) {
        case eDeviceType::GPU: {
            // The y and z grid dimensions are limited to 65536 on some GPUs, so d1 and d2 share x.
            const int64_t rows = inputWrapper.shape[1] * inputWrapper.shape[2];
            if (rows > std::numeric_limits<int32_t>::max()) {
                throw Exception("Input tensor has too many rows for a single launch.", eStatusType::INVALID_OPERATION);
            }

            dim3 block(256);
            dim3 grid((rows + block.x - 1) / block.x, inputWrapper.shape[0]);
            Kernels::Device::argmax<<<grid, block, 0, stream>>>(inputWrapper, indicesWrapper, valuesWrapper);
            HIP_VALIDATE_NO_ERRORS(hipGetLastError());
            break;
        }

        case eDeviceType::CPU: {
            Kernels::Host::argmax(inputWrapper, indicesWrapper, valuesWrapper);
            break;
        }
    }
}
}  // namespace roccv
