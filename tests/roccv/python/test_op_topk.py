# ##############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# ##############################################################################

import numpy as np
import pytest
import rocpycv

from test_helpers import compare_tensors, generate_tensor_generic

Layout = rocpycv.eTensorLayout


def to_numpy(tensor: rocpycv.Tensor) -> np.ndarray:
    return np.from_dlpack(tensor.copy_to(rocpycv.eDeviceType.CPU))


def golden_topk(scores, k, axis, threshold):
    scores = np.moveaxis(scores, axis, -1)
    if threshold is not None:
        scores = np.where(scores >= threshold, scores, -np.inf)

    # A stable sort keeps equal values ordered by their index.
    indices = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    values = np.take_along_axis(scores, indices, axis=-1)
    indices = np.where(values == -np.inf, -1, indices)

    padding = [(0, 0)] * (scores.ndim - 1) + [(0, k - indices.shape[-1])]
    indices = np.pad(indices, padding, constant_values=-1)
    values = np.pad(values, padding, constant_values=-np.inf)
    return np.moveaxis(indices, -1, axis), np.moveaxis(values, -1, axis)


@pytest.mark.parametrize("device", [rocpycv.eDeviceType.GPU, rocpycv.eDeviceType.CPU])
@pytest.mark.parametrize("sorted", [True, False])
@pytest.mark.parametrize("score_threshold", [None, 0.95])
@pytest.mark.parametrize("shape,layout,axis,k", [
    ([3, 840], Layout.NW, -1, 100),
    ([7, 1000], Layout.NC, 1, 5),
    ([3, 20], Layout.NW, 1, 30),
    ([3, 80, 84], Layout.NWC, 1, 3),
    ([2, 30, 40, 21], Layout.NHWC, 3, 21),
])
def test_op_topk(shape, layout, axis, k, score_threshold, sorted, device):
    input = generate_tensor_generic(shape, layout, rocpycv.eDataType.F32, device)
    expected_indices, expected_values = golden_topk(to_numpy(input), k, axis, score_threshold)

    output_shape = list(expected_indices.shape)
    indices_golden = rocpycv.Tensor(output_shape, layout, rocpycv.eDataType.S32, device)
    values_golden = rocpycv.Tensor(output_shape, layout, rocpycv.eDataType.F32, device)

    stream = rocpycv.Stream()
    rocpycv.topk_into(indices_golden, values_golden, input, axis, sorted, score_threshold, stream, device)
    indices, values = rocpycv.topk(input, k, axis, sorted, score_threshold, stream, device)
    stream.synchronize()

    compare_tensors(indices, indices_golden)
    compare_tensors(values, values_golden)
    for actual_indices, actual_values in ((indices, values), (indices_golden, values_golden)):
        actual_indices, actual_values = to_numpy(actual_indices), to_numpy(actual_values)
        if not sorted:
            order = np.lexsort((actual_indices, -actual_values), axis=axis)
            actual_indices = np.take_along_axis(actual_indices, order, axis=axis)
            actual_values = np.take_along_axis(actual_values, order, axis=axis)
        np.testing.assert_array_equal(actual_indices, expected_indices)
        np.testing.assert_array_equal(actual_values, expected_values)
