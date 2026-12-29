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

#include "core/tensor.hpp"
#include "i_operator.hpp"

namespace roccv {
/**
 * @brief Class for managing the ArgMax operator.
 *
 */
class ArgMax final : public IOperator {
   public:
    ArgMax() {}
    ~ArgMax() {}

    /**
     * @brief Finds the largest value along an axis of a tensor and its index. Typically used to get the best class and
     * its score from the output of a classification, detection or segmentation model.
     *
     * The reduction works on tensor dimensions, not on what the layout calls them. For example, scores stored as
     * [batch, classes, boxes] can use TENSOR_LAYOUT_NWC with axis = 1.
     *
     * If the largest value occurs more than once, the lowest index is returned. NaN is treated as lower than every
     * other value: it is only returned, with index 0, if all values along the axis are NaN.
     *
     * Limitations:
     *
     * Input:
     *       Supported TensorLayout(s): [NW, NC, NWC, HWC, CHW, NHWC, NCHW]
     *       Supported DataType(s):     [F32]
     *
     * Indices:
     *       Supported TensorLayout(s): [N, NW, NC, NWC, HWC, CHW, NMC, NMD, NHWC, NCHW]
     *       Supported DataType(s):     [S32]
     *
     * Values:
     *       Supported TensorLayout(s): [N, NW, NC, NWC, HWC, CHW, NMC, NMD, NHWC, NCHW]
     *       Supported DataType(s):     [F32]
     *
     * Input/Output dependency:
     *
     *       Property      |  Input == Indices, Values
     *      -------------- | -------------
     *       TensorLayout  | Only if the reduced axis is kept
     *       DataType      | No
     *       Shape         | Yes, except for the reduced axis
     *
     * @param[in] stream The HIP stream to run this operation on.
     * @param[in] input Input tensor containing the scores.
     * @param[out] indices Output tensor for the index of the largest value. Its shape is the shape of the input with
     * the reduced axis either set to 1 (the layout must match the input) or removed (any layout with the right rank).
     * For example, both [B, N, 1] and [B, N] are accepted when reducing the last axis of [B, N, C].
     * @param[out] values Output tensor for the largest value. Must have the same shape and layout as indices.
     * @param[in] axis The axis to reduce. Negative values count from the last dimension.
     * @param[in] device The device to run this operation on. (Default: GPU)
     */
    void operator()(hipStream_t stream, const Tensor& input, const Tensor& indices, const Tensor& values, int32_t axis,
                    eDeviceType device = eDeviceType::GPU) const;
};
}  // namespace roccv
