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

#include <operator_types.h>

#include <limits>

#include "core/tensor.hpp"
#include "i_operator.hpp"

namespace roccv {
/**
 * @brief Class for managing the TopK operator.
 *
 */
class TopK final : public IOperator {
   public:
    TopK() {}
    ~TopK() {}

    /**
     * @brief Finds the K largest values along an axis of a tensor and their indices. Typically used to select the best
     * candidates of an NMS-free detection model, or the top classes of a classification model.
     *
     * K is the size of the indices and values tensors along the axis. The selection works on tensor dimensions, not on
     * what the layout calls them. For example, scores stored as [batch, classes, boxes] can use TENSOR_LAYOUT_NWC.
     *
     * Values below the score threshold and NaN are never selected. If fewer than K values remain, including when K is
     * larger than the axis, the remaining slots at the end have index -1 and value -infinity. The number of selected
     * values is therefore the number of indices which are not negative.
     *
     * Equal values are ordered by their index, lowest first. This also decides which of them are selected if there is
     * not enough space for all.
     *
     * On the GPU, the smaller of K and the axis size should not exceed 4096. Larger selections need up to size^2
     * comparisons per row.
     *
     * Limitations:
     *
     * Input:
     *       Supported TensorLayout(s): [NW, NC, NWC, HWC, CHW, NHWC, NCHW]
     *       Supported DataType(s):     [F32]
     *
     * Indices:
     *       Supported TensorLayout(s): [NW, NC, NWC, HWC, CHW, NHWC, NCHW]
     *       Supported DataType(s):     [S32]
     *
     * Values:
     *       Supported TensorLayout(s): [NW, NC, NWC, HWC, CHW, NHWC, NCHW]
     *       Supported DataType(s):     [F32]
     *
     * Input/Output dependency:
     *
     *       Property      |  Input == Indices, Values
     *      -------------- | -------------
     *       TensorLayout  | Yes
     *       DataType      | No
     *       Shape         | Yes, except for the given axis
     *
     * @param[in] stream The HIP stream to run this operation on.
     * @param[in] input Input tensor containing the scores.
     * @param[out] indices Output tensor for the indices of the K largest values. Must have the same shape as the input,
     * except for the given axis, which has size K.
     * @param[out] values Output tensor for the K largest values. Must have the same shape as indices and must not be
     * the input tensor.
     * @param[in] axis The axis to select from. Negative values count from the last dimension.
     * @param[in] sorted If true, the selected values are in descending order. If false, the same values are selected
     * but their order is unspecified and may differ between the CPU and GPU. (Default: true)
     * @param[in] scoreThreshold The minimum value required to be selected. (Default: -infinity, which selects any
     * number)
     * @param[in] device The device to run this operation on. (Default: GPU)
     */
    void operator()(hipStream_t stream, const Tensor& input, const Tensor& indices, const Tensor& values, int32_t axis,
                    bool sorted = true, float scoreThreshold = -std::numeric_limits<float>::infinity(),
                    eDeviceType device = eDeviceType::GPU) const;
};
}  // namespace roccv
