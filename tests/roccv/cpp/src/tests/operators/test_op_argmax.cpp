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

#include <algorithm>
#include <cmath>
#include <limits>
#include <op_argmax.hpp>
#include <vector>

#include "test_helpers.hpp"

using namespace roccv;
using namespace roccv::tests;

namespace {

constexpr float NaN = std::numeric_limits<float>::quiet_NaN();
constexpr float Inf = std::numeric_limits<float>::infinity();

/**
 * @brief Golden model for the ArgMax operator.
 *
 * @param[in] input Contiguous input data.
 * @param[in] shape Shape of the input data.
 * @param[in] axis The axis to reduce. Must not be negative.
 * @param[out] indices Index of the largest value for each row.
 * @param[out] values The largest value for each row.
 */
void GoldenArgMax(const std::vector<float>& input, const std::vector<int64_t>& shape, int axis,
                  std::vector<int>& indices, std::vector<float>& values) {
    // Rows along the axis are spaced by the product of all dimensions which come after it.
    size_t step = 1;
    for (size_t i = axis + 1; i < shape.size(); i++) step *= shape[i];

    for (size_t begin = 0; begin < input.size(); begin++) {
        if ((begin / step) % shape[axis] != 0) continue;

        std::vector<float> row(shape[axis]);
        for (size_t i = 0; i < row.size(); i++) row[i] = input[begin + i * step];

        // std::max_element returns the first of the largest elements.
        auto best = std::max_element(row.begin(), row.end());
        indices.push_back(best - row.begin());
        values.push_back(*best);
    }
}

/**
 * @brief Compares ArgMax against the golden model on random data with many ties.
 *
 * @param[in] layout Layout of the input tensor.
 * @param[in] shape Shape of the input tensor.
 * @param[in] axis The axis to reduce.
 * @param[in] outputLayout Layout of the output tensors. The reduced axis is kept if this is the input layout.
 * @param[in] device The device to run the operator on.
 * @param[in] rowAlign Row alignment for the tensors in bytes, 0 for the default.
 */
void TestCorrectness(eTensorLayout layout, const std::vector<int64_t>& shape, int axis, eTensorLayout outputLayout,
                     eDeviceType device, int rowAlign = 0) {
    const int goldenAxis = axis < 0 ? axis + static_cast<int>(shape.size()) : axis;
    std::vector<int64_t> outputShape = shape;
    if (outputLayout == layout) {
        outputShape[goldenAxis] = 1;
    } else {
        outputShape.erase(outputShape.begin() + goldenAxis);
    }

    const auto& alloc = GlobalContext().getDefaultAllocator();
    const MemAlignment align = MemAlignment().rowAddr(rowAlign);
    Tensor input(TensorShape(TensorLayout(layout), shape), DataType(DATA_TYPE_F32), align, alloc, device);
    Tensor indices(TensorShape(TensorLayout(outputLayout), outputShape), DataType(DATA_TYPE_S32), align, alloc, device);
    Tensor values(TensorShape(TensorLayout(outputLayout), outputShape), DataType(DATA_TYPE_F32), align, alloc, device);

    std::vector<float> inputData(input.shape().size());
    FillVectorRange(inputData, -8.0f, 8.0f);
    for (float& value : inputData) value = std::round(value);
    CopyVectorIntoTensor(input, inputData);

    hipStream_t stream;
    HIP_VALIDATE_NO_ERRORS(hipStreamCreate(&stream));
    ArgMax op;
    op(stream, input, indices, values, axis, device);
    HIP_VALIDATE_NO_ERRORS(hipStreamSynchronize(stream));
    HIP_VALIDATE_NO_ERRORS(hipStreamDestroy(stream));

    std::vector<int> actualIndices(indices.shape().size()), goldenIndices;
    std::vector<float> actualValues(values.shape().size()), goldenValues;
    CopyTensorIntoVector(actualIndices, indices);
    CopyTensorIntoVector(actualValues, values);
    GoldenArgMax(inputData, shape, goldenAxis, goldenIndices, goldenValues);

    EXPECT_VECTOR_EQ(actualIndices, goldenIndices);
    EXPECT_VECTOR_EQ(actualValues, goldenValues);
}

/**
 * @brief Checks ties, infinities and NaN.
 */
void TestSpecialValues(eDeviceType device) {
    // clang-format off
    std::vector<float> inputData = {
        1.0f, 3.0f, 3.0f, 2.0f,   // The lowest index wins ties
        2.0f, 2.0f, 2.0f, 2.0f,
        -0.0f, 0.0f, -1.0f, 0.0f,  // -0 and +0 are equal
        NaN, -5.0f, NaN, -4.0f,   // NaN is never picked over a number
        1.0f, NaN, 0.0f, NaN,
        NaN, -Inf, NaN, NaN,
        -Inf, 1.0f, Inf, Inf,
        NaN, NaN, NaN, NaN};
    // clang-format on
    std::vector<int> expectedIndices = {1, 0, 0, 3, 0, 1, 2, 0};
    std::vector<float> expectedValues = {3.0f, 2.0f, 0.0f, -4.0f, 1.0f, -Inf, Inf, NaN};

    Tensor input(TensorShape(TensorLayout(TENSOR_LAYOUT_NC), {8, 4}), DataType(DATA_TYPE_F32), device);
    Tensor indices(TensorShape(TensorLayout(TENSOR_LAYOUT_N), {8}), DataType(DATA_TYPE_S32), device);
    Tensor values(TensorShape(TensorLayout(TENSOR_LAYOUT_N), {8}), DataType(DATA_TYPE_F32), device);
    CopyVectorIntoTensor(input, inputData);

    ArgMax op;
    op(nullptr, input, indices, values, -1, device);
    HIP_VALIDATE_NO_ERRORS(hipStreamSynchronize(nullptr));

    std::vector<int> actualIndices(8);
    std::vector<float> actualValues(8);
    CopyTensorIntoVector(actualIndices, indices);
    CopyTensorIntoVector(actualValues, values);

    EXPECT_VECTOR_EQ(actualIndices, expectedIndices);
    EXPECT_TRUE(std::isnan(actualValues.back()));
    actualValues.pop_back();
    expectedValues.pop_back();
    EXPECT_VECTOR_EQ(actualValues, expectedValues);
}

/**
 * @brief Checks that unsupported parameters are rejected.
 */
void TestInvalidParameters(eDeviceType device) {
    const DataType s32(DATA_TYPE_S32), f32(DATA_TYPE_F32);
    const TensorLayout nw(TENSOR_LAYOUT_NW), nwc(TENSOR_LAYOUT_NWC);

    Tensor input(TensorShape(nwc, {2, 5, 3}), f32, device);
    Tensor indices(TensorShape(nw, {2, 5}), s32, device);
    Tensor values(TensorShape(nw, {2, 5}), f32, device);
    ArgMax op;

    // Axis out of range
    EXPECT_EXCEPTION(op(nullptr, input, indices, values, 3, device), eStatusType::INVALID_VALUE);
    EXPECT_EXCEPTION(op(nullptr, input, indices, values, -4, device), eStatusType::INVALID_VALUE);

    // Unsupported datatypes
    EXPECT_EXCEPTION(op(nullptr, indices, indices, values, 1, device), eStatusType::NOT_IMPLEMENTED);
    EXPECT_EXCEPTION(op(nullptr, input, values, values, 2, device), eStatusType::NOT_IMPLEMENTED);
    EXPECT_EXCEPTION(op(nullptr, input, indices, indices, 2, device), eStatusType::NOT_IMPLEMENTED);

    // Unsupported input layout
    Tensor inputN(TensorShape(TensorLayout(TENSOR_LAYOUT_N), {5}), f32, device);
    EXPECT_EXCEPTION(op(nullptr, inputN, indices, values, 0, device), eStatusType::INVALID_COMBINATION);

    // Output shape does not match the reduced axis
    EXPECT_EXCEPTION(op(nullptr, input, indices, values, 1, device), eStatusType::INVALID_COMBINATION);
    Tensor fullIndices(TensorShape(nwc, {2, 5, 3}), s32, device);
    Tensor fullValues(TensorShape(nwc, {2, 5, 3}), f32, device);
    EXPECT_EXCEPTION(op(nullptr, input, fullIndices, fullValues, 2, device), eStatusType::INVALID_COMBINATION);

    // Indices and values differ in shape
    Tensor keptValues(TensorShape(nwc, {2, 5, 1}), f32, device);
    EXPECT_EXCEPTION(op(nullptr, input, indices, keptValues, 2, device), eStatusType::INVALID_COMBINATION);

    // Tensors on the wrong device
    const eDeviceType otherDevice = device == eDeviceType::GPU ? eDeviceType::CPU : eDeviceType::GPU;
    EXPECT_EXCEPTION(op(nullptr, input, indices, values, 2, otherDevice), eStatusType::INVALID_OPERATION);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    TEST_CASES_BEGIN();

    for (eDeviceType device : {eDeviceType::GPU, eDeviceType::CPU}) {
        // Classification
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NC, {7, 1000}, 1, TENSOR_LAYOUT_N, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NC, {600, 10}, -1, TENSOR_LAYOUT_NC, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {3, 257}, 0, TENSOR_LAYOUT_N, device));

        // Detection, classes last and classes first
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {3, 840, 80}, 2, TENSOR_LAYOUT_NW, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {3, 840, 80}, -1, TENSOR_LAYOUT_NWC, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {3, 80, 840}, 1, TENSOR_LAYOUT_NW, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {3, 80, 840}, 1, TENSOR_LAYOUT_NWC, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {5, 256, 4}, 0, TENSOR_LAYOUT_NW, device));

        // Segmentation
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NHWC, {2, 33, 300, 21}, 3, TENSOR_LAYOUT_NHWC, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NHWC, {2, 33, 300, 21}, 3, TENSOR_LAYOUT_HWC, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NCHW, {2, 21, 33, 300}, 1, TENSOR_LAYOUT_NCHW, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NCHW, {2, 21, 33, 30}, 2, TENSOR_LAYOUT_NCHW, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_HWC, {33, 300, 21}, 2, TENSOR_LAYOUT_NW, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_CHW, {21, 33, 300}, 0, TENSOR_LAYOUT_CHW, device));

        // More than 65536 rows, which is the limit for the y and z grid dimensions on gfx12
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {70000, 2, 3}, 2, TENSOR_LAYOUT_NW, device));

        // Single class
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {2, 64, 1}, 2, TENSOR_LAYOUT_NW, device));

        // Rows padded to 512 bytes and tightly packed rows
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {3, 17, 5}, 2, TENSOR_LAYOUT_NW, device, 512));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NCHW, {2, 5, 7, 9}, 1, TENSOR_LAYOUT_NCHW, device, 512));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {3, 17, 5}, 1, TENSOR_LAYOUT_NC, device, 1));

        TEST_CASE(TestSpecialValues(device));
        TEST_CASE(TestInvalidParameters(device));
    }

    TEST_CASES_END();
}
