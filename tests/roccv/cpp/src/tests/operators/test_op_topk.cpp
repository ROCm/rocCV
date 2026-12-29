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
#include <op_topk.hpp>
#include <utility>
#include <vector>

#include "test_helpers.hpp"

using namespace roccv;
using namespace roccv::tests;

namespace {

constexpr float NaN = std::numeric_limits<float>::quiet_NaN();
constexpr float Inf = std::numeric_limits<float>::infinity();

/**
 * @brief Golden model for the TopK operator.
 *
 * @param[in] input Contiguous input data.
 * @param[in] shape Shape of the input data.
 * @param[in] axis The axis to select from. Must not be negative.
 * @param[in] k The number of values to select.
 * @param[in] scoreThreshold The minimum value required to be selected.
 * @param[out] indices Contiguous index data in the shape of the input, except for the axis which has size k.
 * @param[out] values Contiguous value data in the same shape as indices.
 */
void GoldenTopK(const std::vector<float>& input, const std::vector<int64_t>& shape, int axis, int64_t k,
                float scoreThreshold, std::vector<int>& indices, std::vector<float>& values) {
    // Rows along the axis are spaced by the product of all dimensions which come after it.
    size_t step = 1;
    for (size_t i = axis + 1; i < shape.size(); i++) step *= shape[i];
    const size_t size = shape[axis];

    indices.assign(input.size() / size * k, -1);
    values.assign(input.size() / size * k, -Inf);

    for (size_t outer = 0; outer < input.size() / (size * step); outer++) {
        for (size_t inner = 0; inner < step; inner++) {
            std::vector<std::pair<float, int>> row;
            for (size_t i = 0; i < size; i++) {
                const float score = input[(outer * size + i) * step + inner];
                if (score >= scoreThreshold) row.push_back({score, i});
            }
            // A stable sort keeps equal values ordered by their index.
            std::stable_sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

            for (size_t slot = 0; slot < std::min<size_t>(k, row.size()); slot++) {
                values[(outer * k + slot) * step + inner] = row[slot].first;
                indices[(outer * k + slot) * step + inner] = row[slot].second;
            }
        }
    }
}

/**
 * @brief Compares TopK against the golden model.
 *
 * @param[in] layout Layout of the tensors.
 * @param[in] shape Shape of the input tensor.
 * @param[in] axis The axis to select from.
 * @param[in] k The number of values to select.
 * @param[in] sorted Whether to request sorted values.
 * @param[in] scoreThreshold The minimum value required to be selected.
 * @param[in] ties Whether the input contains many equal values.
 * @param[in] device The device to run the operator on.
 * @param[in] rowAlign Row alignment for the tensors in bytes, 0 for the default.
 */
void TestCorrectness(eTensorLayout layout, const std::vector<int64_t>& shape, int axis, int64_t k, bool sorted,
                     float scoreThreshold, bool ties, eDeviceType device, int rowAlign = 0) {
    const int goldenAxis = axis < 0 ? axis + static_cast<int>(shape.size()) : axis;
    std::vector<int64_t> outputShape = shape;
    outputShape[goldenAxis] = k;

    const auto& alloc = GlobalContext().getDefaultAllocator();
    const MemAlignment align = MemAlignment().rowAddr(rowAlign);
    Tensor input(TensorShape(TensorLayout(layout), shape), DataType(DATA_TYPE_F32), align, alloc, device);
    Tensor indices(TensorShape(TensorLayout(layout), outputShape), DataType(DATA_TYPE_S32), align, alloc, device);
    Tensor values(TensorShape(TensorLayout(layout), outputShape), DataType(DATA_TYPE_F32), align, alloc, device);

    std::vector<float> inputData(input.shape().size());
    FillVectorRange(inputData, -1.0f, 1.0f);
    if (ties) {
        for (float& value : inputData) value = std::round(value * 8.0f) / 8.0f;
    }
    CopyVectorIntoTensor(input, inputData);

    hipStream_t stream;
    HIP_VALIDATE_NO_ERRORS(hipStreamCreate(&stream));
    TopK op;
    op(stream, input, indices, values, axis, sorted, scoreThreshold, device);
    HIP_VALIDATE_NO_ERRORS(hipStreamSynchronize(stream));
    HIP_VALIDATE_NO_ERRORS(hipStreamDestroy(stream));

    std::vector<int> actualIndices(indices.shape().size()), goldenIndices;
    std::vector<float> actualValues(values.shape().size()), goldenValues;
    CopyTensorIntoVector(actualIndices, indices);
    CopyTensorIntoVector(actualValues, values);
    GoldenTopK(inputData, shape, goldenAxis, k, scoreThreshold, goldenIndices, goldenValues);

    if (!sorted) {
        // The order is unspecified, so bring the selected values into sorted order. Empty slots must be at the end.
        size_t step = 1;
        for (size_t i = goldenAxis + 1; i < shape.size(); i++) step *= shape[i];
        for (size_t begin = 0; begin < actualIndices.size(); begin++) {
            if ((begin / step) % k != 0) continue;
            std::vector<std::pair<float, int>> row;
            for (int64_t i = 0; i < k && actualIndices[begin + i * step] >= 0; i++) {
                row.push_back({-actualValues[begin + i * step], actualIndices[begin + i * step]});
            }
            std::sort(row.begin(), row.end());
            for (size_t i = 0; i < row.size(); i++) {
                actualValues[begin + i * step] = -row[i].first;
                actualIndices[begin + i * step] = row[i].second;
            }
        }
    }

    EXPECT_VECTOR_EQ(actualIndices, goldenIndices);
    EXPECT_VECTOR_EQ(actualValues, goldenValues);
}

/**
 * @brief Checks ties, infinities, NaN and empty slots.
 */
void TestSpecialValues(float scoreThreshold, const std::vector<int>& expectedIndices,
                       const std::vector<float>& expectedValues, eDeviceType device) {
    // clang-format off
    std::vector<float> inputData = {
        1.0f, 3.0f, 3.0f, 3.0f, 3.0f,
        NaN,  -5.0f, NaN, 0.0f, -0.0f,
        -Inf, NaN,  Inf,  NaN,  NaN,
        NaN,  NaN,  NaN,  NaN,  NaN};
    // clang-format on

    Tensor input(TensorShape(TensorLayout(TENSOR_LAYOUT_NW), {4, 5}), DataType(DATA_TYPE_F32), device);
    Tensor indices(TensorShape(TensorLayout(TENSOR_LAYOUT_NW), {4, 3}), DataType(DATA_TYPE_S32), device);
    Tensor values(TensorShape(TensorLayout(TENSOR_LAYOUT_NW), {4, 3}), DataType(DATA_TYPE_F32), device);
    CopyVectorIntoTensor(input, inputData);

    TopK op;
    op(nullptr, input, indices, values, 1, true, scoreThreshold, device);
    HIP_VALIDATE_NO_ERRORS(hipStreamSynchronize(nullptr));

    std::vector<int> actualIndices(expectedIndices.size());
    std::vector<float> actualValues(expectedValues.size());
    CopyTensorIntoVector(actualIndices, indices);
    CopyTensorIntoVector(actualValues, values);

    EXPECT_VECTOR_EQ(actualIndices, expectedIndices);
    EXPECT_VECTOR_EQ(actualValues, expectedValues);
}

/**
 * @brief Repeats a pattern along a row and checks the selection, including the sign of zeros.
 *
 * @param[in] pattern The values to repeat.
 * @param[in] size The size of the row.
 * @param[in] k The number of values to select.
 * @param[in] device The device to run the operator on.
 */
void TestRepeatedValues(const std::vector<float>& pattern, int64_t size, int64_t k, eDeviceType device) {
    std::vector<float> inputData(size);
    for (int64_t i = 0; i < size; i++) inputData[i] = pattern[i % pattern.size()];

    Tensor input(TensorShape(TensorLayout(TENSOR_LAYOUT_NW), {1, size}), DataType(DATA_TYPE_F32), device);
    Tensor indices(TensorShape(TensorLayout(TENSOR_LAYOUT_NW), {1, k}), DataType(DATA_TYPE_S32), device);
    Tensor values(TensorShape(TensorLayout(TENSOR_LAYOUT_NW), {1, k}), DataType(DATA_TYPE_F32), device);
    CopyVectorIntoTensor(input, inputData);

    TopK op;
    op(nullptr, input, indices, values, 1, true, -Inf, device);
    HIP_VALIDATE_NO_ERRORS(hipStreamSynchronize(nullptr));

    std::vector<int> actualIndices(k), goldenIndices;
    std::vector<float> actualValues(k), goldenValues;
    CopyTensorIntoVector(actualIndices, indices);
    CopyTensorIntoVector(actualValues, values);
    GoldenTopK(inputData, {1, size}, 1, k, -Inf, goldenIndices, goldenValues);

    EXPECT_VECTOR_EQ(actualIndices, goldenIndices);
    EXPECT_VECTOR_EQ(actualValues, goldenValues);
    for (int64_t i = 0; i < k; i++) EXPECT_EQ(std::signbit(actualValues[i]), std::signbit(goldenValues[i]));
}

/**
 * @brief Checks that unsupported parameters are rejected.
 */
void TestInvalidParameters(eDeviceType device) {
    const DataType s32(DATA_TYPE_S32), f32(DATA_TYPE_F32);
    const TensorLayout nw(TENSOR_LAYOUT_NW);

    Tensor input(TensorShape(nw, {2, 5}), f32, device);
    Tensor indices(TensorShape(nw, {2, 3}), s32, device);
    Tensor values(TensorShape(nw, {2, 3}), f32, device);
    TopK op;

    // Axis out of range
    EXPECT_EXCEPTION(op(nullptr, input, indices, values, 2, true, 0.0f, device), eStatusType::INVALID_VALUE);
    EXPECT_EXCEPTION(op(nullptr, input, indices, values, -3, true, 0.0f, device), eStatusType::INVALID_VALUE);

    // Invalid threshold
    EXPECT_EXCEPTION(op(nullptr, input, indices, values, 1, true, NaN, device), eStatusType::INVALID_VALUE);

    // Unsupported datatypes
    EXPECT_EXCEPTION(op(nullptr, indices, indices, values, 1, true, 0.0f, device), eStatusType::NOT_IMPLEMENTED);
    EXPECT_EXCEPTION(op(nullptr, input, values, values, 1, true, 0.0f, device), eStatusType::NOT_IMPLEMENTED);
    EXPECT_EXCEPTION(op(nullptr, input, indices, indices, 1, true, 0.0f, device), eStatusType::NOT_IMPLEMENTED);

    // Unsupported input layout
    Tensor inputN(TensorShape(TensorLayout(TENSOR_LAYOUT_N), {5}), f32, device);
    EXPECT_EXCEPTION(op(nullptr, inputN, indices, values, 0, true, 0.0f, device), eStatusType::INVALID_COMBINATION);

    // Shapes and layouts do not match
    EXPECT_EXCEPTION(op(nullptr, input, indices, values, 0, true, 0.0f, device), eStatusType::INVALID_COMBINATION);
    Tensor otherValues(TensorShape(nw, {2, 4}), f32, device);
    EXPECT_EXCEPTION(op(nullptr, input, indices, otherValues, 1, true, 0.0f, device), eStatusType::INVALID_COMBINATION);
    Tensor indicesNC(TensorShape(TensorLayout(TENSOR_LAYOUT_NC), {2, 3}), s32, device);
    EXPECT_EXCEPTION(op(nullptr, input, indicesNC, values, 1, true, 0.0f, device), eStatusType::INVALID_COMBINATION);

    // The outputs must not overwrite the input
    Tensor inputIndices(TensorShape(nw, {2, 5}), s32, device);
    EXPECT_EXCEPTION(op(nullptr, input, inputIndices, input, 1, true, 0.0f, device), eStatusType::INVALID_COMBINATION);
    Tensor inputValues(TensorShape(nw, {2, 5}), f32, device);
    Tensor inputAsS32 = input.reshape(s32, input.shape());
    EXPECT_EXCEPTION(op(nullptr, input, inputAsS32, inputValues, 1, true, 0.0f, device),
                     eStatusType::INVALID_COMBINATION);

    // Tensors on the wrong device
    const eDeviceType otherDevice = device == eDeviceType::GPU ? eDeviceType::CPU : eDeviceType::GPU;
    EXPECT_EXCEPTION(op(nullptr, input, indices, values, 1, true, 0.0f, otherDevice), eStatusType::INVALID_OPERATION);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    TEST_CASES_BEGIN();

    for (eDeviceType device : {eDeviceType::GPU, eDeviceType::CPU}) {
        for (bool ties : {true, false}) {
            // Detection
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {3, 8400}, 1, 300, true, -Inf, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {3, 8400}, 1, 300, true, 0.25f, ties, device));
            // Fewer than k values reach the threshold
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {5, 840}, -1, 300, true, 0.9f, ties, device));
            // Nothing reaches the threshold
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {5, 100}, 1, 10, true, 2.0f, ties, device));
            // Classification
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NC, {7, 1000}, 1, 5, true, -Inf, ties, device));
            // k = 1, k = axis size and k > axis size
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NC, {7, 100}, 1, 1, true, -Inf, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NC, {7, 100}, 1, 100, true, -Inf, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NC, {7, 100}, 1, 270, true, -Inf, ties, device));
            // Single element
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {4, 1}, 1, 1, true, 0.0f, ties, device));
            // Other layouts and axes
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {300, 9}, 0, 20, true, 0.0f, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {3, 300, 8}, 1, 10, true, 0.0f, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {3, 40, 80}, 2, 3, true, 0.0f, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_HWC, {15, 20, 21}, 2, 3, true, 0.0f, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_CHW, {21, 15, 20}, 0, 3, true, 0.0f, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NHWC, {2, 15, 20, 21}, 3, 3, true, 0.0f, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NCHW, {2, 21, 15, 20}, 1, 3, true, 0.0f, ties, device));
            // Rows padded to 512 bytes
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {5, 70}, 1, 9, true, 0.0f, ties, device, 512));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NCHW, {2, 9, 5, 7}, 1, 4, true, 0.0f, ties, device, 512));
        }

        // More than 65536 rows, which is the limit for the y and z grid dimensions on gfx12
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NWC, {70000, 2, 5}, 2, 3, true, 0.0f, true, device));

        // Unsorted
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {3, 8400}, 1, 300, false, -Inf, true, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NC, {7, 100}, 1, 270, false, -Inf, false, device));
        TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NCHW, {2, 21, 15, 20}, 1, 3, false, 0.0f, true, device));

        TEST_CASE(TestSpecialValues(-Inf, {1, 2, 3, 3, 4, 1, 2, 0, -1, -1, -1, -1},
                                    {3.0f, 3.0f, 3.0f, 0.0f, 0.0f, -5.0f, Inf, -Inf, -Inf, -Inf, -Inf, -Inf}, device));
        TEST_CASE(TestSpecialValues(0.0f, {1, 2, 3, 3, 4, -1, 2, -1, -1, -1, -1, -1},
                                    {3.0f, 3.0f, 3.0f, 0.0f, 0.0f, -Inf, Inf, -Inf, -Inf, -Inf, -Inf, -Inf}, device));
        // A value equal to the threshold is selected
        TEST_CASE(TestSpecialValues(3.0f, {1, 2, 3, -1, -1, -1, 2, -1, -1, -1, -1, -1},
                                    {3.0f, 3.0f, 3.0f, -Inf, -Inf, -Inf, Inf, -Inf, -Inf, -Inf, -Inf, -Inf}, device));

        // Both sides of the limits between the two GPU kernels
        for (bool ties : {true, false}) {
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {2, 9000}, 1, 4096, true, -Inf, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {2, 9000}, 1, 4097, true, -Inf, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {2, 4096}, 1, 5000, true, 0.0f, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {2, 4097}, 1, 5000, true, 0.0f, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {3, 256}, 1, 20, true, -Inf, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NW, {3, 257}, 1, 20, true, -Inf, ties, device));
            TEST_CASE(TestCorrectness(TENSOR_LAYOUT_NCHW, {2, 700, 3, 5}, 1, 33, true, -Inf, ties, device));
        }

        // The k-th value has thousands of ties
        TEST_CASE(TestRepeatedValues({0.5f}, 33600, 300, device));
        TEST_CASE(TestRepeatedValues({0.5f, 0.25f, 0.5f, 1.0f, -1.0f}, 5000, 1500, device));
        TEST_CASE(TestRepeatedValues({-0.0f, 0.0f, NaN, -1.0f}, 5000, 1, device));
        TEST_CASE(TestRepeatedValues({-0.0f, 0.0f, NaN, -1.0f}, 5000, 1000, device));
        TEST_CASE(TestRepeatedValues({-Inf, 1e-42f, Inf, -0.0f, NaN, -1e-42f, 0.0f}, 700, 650, device));
        TEST_CASE(TestRepeatedValues({NaN}, 700, 10, device));

        TEST_CASE(TestInvalidParameters(device));
    }

    TEST_CASES_END();
}
