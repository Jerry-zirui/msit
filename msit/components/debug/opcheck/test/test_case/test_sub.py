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

from msit_opcheck.golden_funcs.sub import SubOperation
from mock_operation_test import MockOperationTest

SubOperation.__bases__ = (MockOperationTest,)

# 测试用例
@pytest.fixture
def sub_op():
    return SubOperation({})  # 初始化 SubOperation 实例

@pytest.mark.parametrize("input_tensors, expected_output", [
    # 测试用例 1: 数值类型（int）
    (
        [np.array([1, 2, 3]), np.array([4, 5, 6])],
        [np.array([-3, -3, -3])]
    ),
    # 测试用例 2: 数值类型（float）
    (
        [np.array([1.5, 2.5, 3.5]), np.array([1.0, 2.0, 3.0])],
        [np.array([0.5, 0.5, 0.5])]
    ),
    # 测试用例 3: 布尔类型
    (
        [np.array([True, False, True]), np.array([False, True, True])],
        [np.array([True, True, False])]
    ),
    # 测试用例 4: 广播机制
    (
        [np.array([[1, 2], [3, 4]]), np.array([1, 1])],
        [np.array([[0, 1], [2, 3]])]
    ),
    # 测试用例 5: 多维数组
    (
        [np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]), np.array([[[1, 1], [1, 1]], [[2, 2], [2, 2]]])],
        [np.array([[[0, 1], [2, 3]], [[3, 4], [5, 6]]])]
    )
])
def test_golden_calc(sub_op, input_tensors, expected_output):
    result = sub_op.golden_calc(input_tensors)
    np.testing.assert_array_equal(result[0], expected_output[0])