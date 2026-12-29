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
#include <op_topk.hpp>
#include <roccvbench/registry.hpp>
#include <roccvbench/utils.hpp>
#include <vector>

#include "roccv_bench_helpers.hpp"

using namespace roccv;

template <eDeviceType DeviceType>
static roccvbench::BenchmarkResults RunTopKBenchmark(roccvbench::BenchmarkParamsList params) {
    roccvbench::BenchmarkResults results;

    int samples = roccvbench::GetParamValue<int>(params, "samples");
    int runs = roccvbench::GetParamValue<int>(params, "runs");
    int warmupRuns = roccvbench::GetParamValue<int>(params, "warmupRuns");
    int boxes = roccvbench::GetParamValue<int>(params, "boxes");
    int k = roccvbench::GetParamValue<int>(params, "k");
    float scoreThreshold = roccvbench::GetParamValue<float>(params, "scoreThreshold");
    bool ascending = roccvbench::GetParamValue<bool>(params, "ascending");

    TensorShape outputShape(TensorLayout(TENSOR_LAYOUT_NW), {samples, k});
    Tensor input(TensorShape(TensorLayout(TENSOR_LAYOUT_NW), {samples, boxes}), DataType(DATA_TYPE_F32), DeviceType);
    Tensor indices(outputShape, DataType(DATA_TYPE_S32), DeviceType);
    Tensor values(outputShape, DataType(DATA_TYPE_F32), DeviceType);

    RegisterMemoryUsage(input, results.readMemoryBytes);
    RegisterMemoryUsage(indices, results.writtenMemoryBytes);
    RegisterMemoryUsage(values, results.writtenMemoryBytes);

    if (ascending) {
        std::vector<float> scores(input.shape().size());
        for (size_t i = 0; i < scores.size(); i++) scores[i] = i % boxes;
        input.copyFromHostAsync(scores.data());
        HIP_VALIDATE_NO_ERRORS(hipStreamSynchronize(nullptr));
    } else {
        FillTensor(input);
    }

    TopK op;

    hipStream_t stream;
    HIP_VALIDATE_NO_ERRORS(hipStreamCreate(&stream));

    roccvbench::RecordRuns<DeviceType>(stream, runs, warmupRuns, results.executionTimes, [&]() {
        op(stream, input, indices, values, 1, true, scoreThreshold, DeviceType);
    });

    HIP_VALIDATE_NO_ERRORS(hipStreamDestroy(stream));

    return results;
}

#define DEFINE_TOPK_BENCHMARK(name, device, boxes, k, scoreThreshold, ascending)                                    \
    BENCHMARK_P(TopK, name,                                                                                         \
                BENCH_PARAMS(BENCH_PARAM("boxes", boxes), BENCH_PARAM("k", k),                                      \
                             BENCH_PARAM("scoreThreshold", scoreThreshold), BENCH_PARAM("ascending", ascending))) { \
        return RunTopKBenchmark<device>(params);                                                                    \
    }

// GPU benchmarks
DEFINE_TOPK_BENCHMARK(GPU, eDeviceType::GPU, 8400, 300, 0.0f, false);
DEFINE_TOPK_BENCHMARK(GPU, eDeviceType::GPU, 8400, 300, 0.99f, false);
DEFINE_TOPK_BENCHMARK(GPU, eDeviceType::GPU, 33600, 300, 0.0f, false);
DEFINE_TOPK_BENCHMARK(GPU, eDeviceType::GPU, 33600, 300, 0.0f, true);

// CPU benchmarks
DEFINE_TOPK_BENCHMARK(CPU, eDeviceType::CPU, 8400, 300, 0.0f, false);
DEFINE_TOPK_BENCHMARK(CPU, eDeviceType::CPU, 8400, 300, 0.99f, false);
DEFINE_TOPK_BENCHMARK(CPU, eDeviceType::CPU, 33600, 300, 0.0f, false);
DEFINE_TOPK_BENCHMARK(CPU, eDeviceType::CPU, 33600, 300, 0.0f, true);
