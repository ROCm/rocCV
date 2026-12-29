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

#include <core/hip_assert.h>

#include <core/tensor.hpp>
#include <op_argmax.hpp>
#include <roccvbench/registry.hpp>
#include <roccvbench/utils.hpp>

#include "roccv_bench_helpers.hpp"

using namespace roccv;

template <eDeviceType DeviceType>
static roccvbench::BenchmarkResults RunArgMaxBenchmark(roccvbench::BenchmarkParamsList params) {
    roccvbench::BenchmarkResults results;

    int samples = roccvbench::GetParamValue<int>(params, "samples");
    int runs = roccvbench::GetParamValue<int>(params, "runs");
    int warmupRuns = roccvbench::GetParamValue<int>(params, "warmupRuns");
    int boxes = roccvbench::GetParamValue<int>(params, "boxes");
    int classes = roccvbench::GetParamValue<int>(params, "classes");
    int axis = roccvbench::GetParamValue<int>(params, "axis");

    // Detection scores, stored as either [samples, boxes, classes] or [samples, classes, boxes].
    TensorShape inputShape = axis == 2 ? TensorShape(TensorLayout(TENSOR_LAYOUT_NWC), {samples, boxes, classes})
                                       : TensorShape(TensorLayout(TENSOR_LAYOUT_NWC), {samples, classes, boxes});
    TensorShape outputShape(TensorLayout(TENSOR_LAYOUT_NW), {samples, boxes});
    Tensor input(inputShape, DataType(DATA_TYPE_F32), DeviceType);
    Tensor indices(outputShape, DataType(DATA_TYPE_S32), DeviceType);
    Tensor values(outputShape, DataType(DATA_TYPE_F32), DeviceType);

    RegisterMemoryUsage(input, results.readMemoryBytes);
    RegisterMemoryUsage(indices, results.writtenMemoryBytes);
    RegisterMemoryUsage(values, results.writtenMemoryBytes);

    FillTensor(input);

    ArgMax op;

    hipStream_t stream;
    HIP_VALIDATE_NO_ERRORS(hipStreamCreate(&stream));

    roccvbench::RecordRuns<DeviceType>(stream, runs, warmupRuns, results.executionTimes,
                                       [&]() { op(stream, input, indices, values, axis, DeviceType); });

    HIP_VALIDATE_NO_ERRORS(hipStreamDestroy(stream));

    return results;
}

#define DEFINE_ARGMAX_BENCHMARK(name, device, boxes, classes, axis)                                              \
    BENCHMARK_P(                                                                                                 \
        ArgMax, name,                                                                                            \
        BENCH_PARAMS(BENCH_PARAM("boxes", boxes), BENCH_PARAM("classes", classes), BENCH_PARAM("axis", axis))) { \
        return RunArgMaxBenchmark<device>(params);                                                               \
    }

// GPU benchmarks
DEFINE_ARGMAX_BENCHMARK(GPU, eDeviceType::GPU, 8400, 80, 2);
DEFINE_ARGMAX_BENCHMARK(GPU, eDeviceType::GPU, 8400, 80, 1);

// CPU benchmarks
DEFINE_ARGMAX_BENCHMARK(CPU, eDeviceType::CPU, 8400, 80, 2);
DEFINE_ARGMAX_BENCHMARK(CPU, eDeviceType::CPU, 8400, 80, 1);
