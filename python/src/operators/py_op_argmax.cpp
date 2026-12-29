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

#include "operators/py_op_argmax.hpp"

#include <details/axis_wrapper.hpp>
#include <op_argmax.hpp>
#include <string>
#include <vector>

namespace {
// Shape of the outputs: the reduced axis is set to 1 if keepdims is true, or removed otherwise.
roccv::TensorShape GetOutputShape(const roccv::Tensor& input, int axis, bool keepdims) {
    const int reducedAxis = roccv::NormalizeAxis(axis, input.rank());

    std::vector<int64_t> shape;
    for (int i = 0; i < input.rank(); i++) shape.push_back(input.shape(i));

    if (keepdims) {
        shape[reducedAxis] = 1;
        return roccv::TensorShape(input.layout(), shape);
    }

    shape.erase(shape.begin() + reducedAxis);
    std::string outputLayout = input.layout().string();
    outputLayout.erase(reducedAxis, 1);
    for (const auto& [layout, name] : roccv::TensorLayout::layoutStringTable) {
        if (name == outputLayout) return roccv::TensorShape(roccv::TensorLayout(layout), shape);
    }
    throw roccv::Exception("There is no tensor layout " + outputLayout + " for the output. Use keepdims=True instead.",
                           roccv::eStatusType::INVALID_COMBINATION);
}
}  // namespace

std::pair<PyTensor, PyTensor> PyOpArgMax::Execute(PyTensor& input, int axis, bool keepdims,
                                                  std::optional<std::reference_wrapper<PyStream>> stream,
                                                  eDeviceType device) {
    hipStream_t hipStream = stream.has_value() ? stream.value().get().getStream() : nullptr;

    auto inputTensor = input.getTensor();
    const roccv::TensorShape outputShape = GetOutputShape(*inputTensor, axis, keepdims);
    auto indices = std::make_shared<roccv::Tensor>(outputShape, roccv::DataType(eDataType::DATA_TYPE_S32), device);
    auto values = std::make_shared<roccv::Tensor>(outputShape, roccv::DataType(eDataType::DATA_TYPE_F32), device);

    roccv::ArgMax op;
    op(hipStream, *inputTensor, *indices, *values, axis, device);
    return {PyTensor(indices), PyTensor(values)};
}

void PyOpArgMax::ExecuteInto(PyTensor& indices, PyTensor& values, PyTensor& input, int axis,
                             std::optional<std::reference_wrapper<PyStream>> stream, eDeviceType device) {
    hipStream_t hipStream = stream.has_value() ? stream.value().get().getStream() : nullptr;

    roccv::ArgMax op;
    op(hipStream, *input.getTensor(), *indices.getTensor(), *values.getTensor(), axis, device);
}

void PyOpArgMax::Export(py::module& m) {
    using namespace py::literals;
    m.def("argmax", &PyOpArgMax::Execute, "src"_a, "axis"_a = -1, "keepdims"_a = false, "stream"_a = nullptr,
          "device"_a = eDeviceType::GPU, R"pbdoc(

            Executes the ArgMax operation on the given HIP stream.

            See also:
                Refer to the rocCV C++ API reference for more information on this operation.

            Args:
                src (rocpycv.Tensor): Input tensor containing the scores.
                axis (int, optional): The axis to reduce. Negative values count from the last dimension. Defaults to -1.
                keepdims (bool, optional): Keep the reduced axis with size 1 instead of removing it. Must be True if there is no tensor layout without the reduced axis (e.g. the C axis of NHWC). Defaults to False.
                stream (rocpycv.Stream, optional): HIP stream to run this operation on.
                device (rocpycv.Device, optional): The device to run this operation on. Defaults to GPU.

            Returns:
                tuple[rocpycv.Tensor, rocpycv.Tensor]: The indices (S32) and values (F32) of the largest elements. The lowest index wins ties.
          )pbdoc");

    m.def("argmax_into", &PyOpArgMax::ExecuteInto, "dst_indices"_a, "dst_values"_a, "src"_a, "axis"_a = -1,
          "stream"_a = nullptr, "device"_a = eDeviceType::GPU, R"pbdoc(

            Executes the ArgMax operation on the given HIP stream.

            See also:
                Refer to the rocCV C++ API reference for more information on this operation.

            Args:
                dst_indices (rocpycv.Tensor): The output tensor (S32) for the index of the largest elements. The reduced axis must be either removed or of size 1. The lowest index wins ties.
                dst_values (rocpycv.Tensor): The output tensor (F32) for the value of the largest elements. Must have the same shape and layout as dst_indices.
                src (rocpycv.Tensor): Input tensor containing the scores.
                axis (int, optional): The axis to reduce. Negative values count from the last dimension. Defaults to -1.
                stream (rocpycv.Stream, optional): HIP stream to run this operation on.
                device (rocpycv.Device, optional): The device to run this operation on. Defaults to GPU.

            Returns:
                None
          )pbdoc");
}
