# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import numpy as np

from msit_opcheck.golden_funcs.stridedslice import StridedSliceOperation
from mock_operation_test import MockOperationTest

StridedSliceOperation.__bases__ = (MockOperationTest,)

# 测试用例
@pytest.fixture
def strided_slice_op():
    # 定义默认操作参数
    op_param = {
        "attr": [
            {"key": "begin_mask", "value": {"i": 0}},
            {"key": "end_mask", "value": {"i": 0}},
            {"key": "ellipsis_mask", "value": {"i": 0}},
            {"key": "new_axis_mask", "value": {"i": 0}},
            {"key": "shrink_axis_mask", "value": {"i": 0}}
        ]
    }
    return StridedSliceOperation(op_param=op_param)

# 参数化测试
@pytest.mark.parametrize("input_tensors, expected_output", [
    # 测试用例 1: 1D 张量
    (
        [np.array([0, 1, 2, 3, 4]), np.array([1]), np.array([3]), np.array([1])],
        [np.array([1, 2])]
    ),
    # 测试用例 2: 2D 张量
    (
        [np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), np.array([1, 0]), np.array([2, 2]), np.array([1, 1])],
        [np.array([[4, 5]])]
    ),
    # 测试用例 3: 3D 张量
    (
        [np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]), np.array([0, 0, 0]), np.array([1, 1, 2]), np.array([1, 1, 1])],
        [np.array([[[1, 2]]])]
    ),
])
def test_golden_calc(strided_slice_op, input_tensors, expected_output):
    result = strided_slice_op.golden_calc(input_tensors)
    np.testing.assert_array_equal(result[0], expected_output[0])