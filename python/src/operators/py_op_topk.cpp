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

#include "operators/py_op_topk.hpp"

#include <details/axis_wrapper.hpp>
#include <limits>
#include <op_topk.hpp>

namespace {
constexpr float kNoThreshold = -std::numeric_limits<float>::infinity();
}  // namespace

std::pair<PyTensor, PyTensor> PyOpTopK::Execute(PyTensor& input, int64_t k, int axis, bool sorted,
                                                std::optional<float> scoreThreshold,
                                                std::optional<std::reference_wrapper<PyStream>> stream,
                                                eDeviceType device) {
    hipStream_t hipStream = stream.has_value() ? stream.value().get().getStream() : nullptr;

    auto inputTensor = input.getTensor();
    auto shapeData = inputTensor->shape().shape();
    shapeData[roccv::NormalizeAxis(axis, inputTensor->rank())] = k;
    const roccv::TensorShape outputShape(shapeData, inputTensor->rank(), inputTensor->layout());
    auto indices = std::make_shared<roccv::Tensor>(outputShape, roccv::DataType(eDataType::DATA_TYPE_S32), device);
    auto values = std::make_shared<roccv::Tensor>(outputShape, roccv::DataType(eDataType::DATA_TYPE_F32), device);

    roccv::TopK op;
    op(hipStream, *inputTensor, *indices, *values, axis, sorted, scoreThreshold.value_or(kNoThreshold), device);
    return {PyTensor(indices), PyTensor(values)};
}

void PyOpTopK::ExecuteInto(PyTensor& indices, PyTensor& values, PyTensor& input, int axis, bool sorted,
                           std::optional<float> scoreThreshold, std::optional<std::reference_wrapper<PyStream>> stream,
                           eDeviceType device) {
    hipStream_t hipStream = stream.has_value() ? stream.value().get().getStream() : nullptr;

    roccv::TopK op;
    op(hipStream, *input.getTensor(), *indices.getTensor(), *values.getTensor(), axis, sorted,
       scoreThreshold.value_or(kNoThreshold), device);
}

void PyOpTopK::Export(py::module& m) {
    using namespace py::literals;
    m.def("topk", &PyOpTopK::Execute, "src"_a, "k"_a, "axis"_a = -1, "sorted"_a = true, "score_threshold"_a = nullptr,
          "stream"_a = nullptr, "device"_a = eDeviceType::GPU, R"pbdoc(

            Executes the TopK operation on the given HIP stream.

            See also:
                Refer to the rocCV C++ API reference for more information on this operation.

            Args:
                src (rocpycv.Tensor): Input tensor containing the scores.
                k (int): The number of values to select. May be larger than the size of the axis.
                axis (int, optional): The axis to select from. Negative values count from the last dimension. Defaults to -1.
                sorted (bool, optional): Return the values in descending order. The order is unspecified if False. Defaults to True.
                score_threshold (float, optional): Minimum value required to be selected. Defaults to None, which selects any number.
                stream (rocpycv.Stream, optional): HIP stream to run this operation on.
                device (rocpycv.Device, optional): The device to run this operation on. Defaults to GPU.

            Returns:
                tuple[rocpycv.Tensor, rocpycv.Tensor]: The indices (S32) and values (F32) of the k largest elements. The lowest index wins ties. Unused slots at the end have index -1 and value -infinity.
          )pbdoc");

    m.def("topk_into", &PyOpTopK::ExecuteInto, "dst_indices"_a, "dst_values"_a, "src"_a, "axis"_a = -1,
          "sorted"_a = true, "score_threshold"_a = nullptr, "stream"_a = nullptr, "device"_a = eDeviceType::GPU,
          R"pbdoc(

            Executes the TopK operation on the given HIP stream.

            See also:
                Refer to the rocCV C++ API reference for more information on this operation.

            Args:
                dst_indices (rocpycv.Tensor): The output tensor (S32) for the indices of the k largest elements, where k is its size along the axis. The lowest index wins ties. Unused slots at the end are set to -1.
                dst_values (rocpycv.Tensor): The output tensor (F32) for the k largest elements. Must have the same shape and layout as dst_indices. Unused slots at the end are set to -infinity.
                src (rocpycv.Tensor): Input tensor containing the scores.
                axis (int, optional): The axis to select from. Negative values count from the last dimension. Defaults to -1.
                sorted (bool, optional): Return the values in descending order. The order is unspecified if False. Defaults to True.
                score_threshold (float, optional): Minimum value required to be selected. Defaults to None, which selects any number.
                stream (rocpycv.Stream, optional): HIP stream to run this operation on.
                device (rocpycv.Device, optional): The device to run this operation on. Defaults to GPU.

            Returns:
                None
          )pbdoc");
}
