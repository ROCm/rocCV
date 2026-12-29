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


@pytest.mark.parametrize("device", [rocpycv.eDeviceType.GPU, rocpycv.eDeviceType.CPU])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("shape,layout,axis,squeezed_layout", [
    ([7, 100], Layout.NC, 1, Layout.N),
    ([3, 840, 80], Layout.NWC, -1, Layout.NW),
    ([3, 80, 840], Layout.NWC, 1, Layout.NC),
    ([2, 30, 40, 21], Layout.NHWC, 0, Layout.HWC),
    ([2, 21, 30, 40], Layout.NCHW, 0, Layout.CHW),
])
def test_op_argmax(shape, layout, axis, squeezed_layout, keepdims, device):
    input = generate_tensor_generic(shape, layout, rocpycv.eDataType.F32, device)
    input_np = to_numpy(input)
    expected_indices = np.argmax(input_np, axis=axis, keepdims=keepdims)
    expected_values = np.max(input_np, axis=axis, keepdims=keepdims)

    output_layout = layout if keepdims else squeezed_layout
    output_shape = list(expected_indices.shape)
    indices_golden = rocpycv.Tensor(output_shape, output_layout, rocpycv.eDataType.S32, device)
    values_golden = rocpycv.Tensor(output_shape, output_layout, rocpycv.eDataType.F32, device)

    stream = rocpycv.Stream()
    rocpycv.argmax_into(indices_golden, values_golden, input, axis, stream, device)
    indices, values = rocpycv.argmax(input, axis, keepdims, stream, device)
    stream.synchronize()

    compare_tensors(indices, indices_golden)
    compare_tensors(values, values_golden)
    for actual in (indices, indices_golden):
        np.testing.assert_array_equal(to_numpy(actual), expected_indices)
    for actual in (values, values_golden):
        np.testing.assert_array_equal(to_numpy(actual), expected_values)


@pytest.mark.parametrize("device", [rocpycv.eDeviceType.GPU, rocpycv.eDeviceType.CPU])
def test_op_argmax_segmentation(device):
    input = generate_tensor_generic([2, 30, 40, 21], Layout.NHWC, rocpycv.eDataType.F32, device)

    # There is no NHW layout, the channel dimension has to be kept.
    with pytest.raises(rocpycv.Exception):
        rocpycv.argmax(input, axis=3, device=device)

    stream = rocpycv.Stream()
    indices, _ = rocpycv.argmax(input, axis=3, keepdims=True, stream=stream, device=device)
    stream.synchronize()

    assert indices.layout() == Layout.NHWC
    np.testing.assert_array_equal(to_numpy(indices), np.argmax(to_numpy(input), axis=3, keepdims=True))
