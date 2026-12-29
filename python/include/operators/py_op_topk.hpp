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
#include <pybind11/pybind11.h>

#include <functional>
#include <optional>
#include <utility>

#include "py_stream.hpp"
#include "py_tensor.hpp"

namespace py = pybind11;

class PyOpTopK {
   public:
    static void Export(py::module& m);
    static std::pair<PyTensor, PyTensor> Execute(PyTensor& input, int64_t k, int axis, bool sorted,
                                                 std::optional<float> scoreThreshold,
                                                 std::optional<std::reference_wrapper<PyStream>> stream,
                                                 eDeviceType device);
    static void ExecuteInto(PyTensor& indices, PyTensor& values, PyTensor& input, int axis, bool sorted,
                            std::optional<float> scoreThreshold, std::optional<std::reference_wrapper<PyStream>> stream,
                            eDeviceType device);
};
