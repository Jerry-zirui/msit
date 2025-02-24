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

from msit_opcheck.golden_funcs.less import LessOperation
from mock_operation_test import MockOperationTest

LessOperation.__bases__ = (MockOperationTest,)

# 初始化 LessOperation 类
@pytest.fixture
def less_op():
    return LessOperation()

# 测试函数
def test_golden_calc(less_op):
    # 测试用例数据
    test_cases = [
        # 测试用例 1: 简单的标量比较
        {
            "input_tensors": [np.array(3), np.array(5)],
            "expected_output": [np.array(True)]
        },
        # 测试用例 2: 数组比较
        {
            "input_tensors": [np.array([1, 2, 3]), np.array([3, 2, 1])],
            "expected_output": [np.array([True, False, False])]
        },
        # 测试用例 3: 广播机制
        {
            "input_tensors": [np.array([1, 2, 3]), np.array(2)],
            "expected_output": [np.array([True, False, False])]
        },
        # 测试用例 4: 多维数组比较
        {
            "input_tensors": [np.array([[1, 2], [3, 4]]), np.array([[2, 2], [3, 3]])],
            "expected_output": [np.array([[True, False], [False, False]])]
        }
    ]

    # 遍历测试用例
    for idx, case in enumerate(test_cases):
        input_tensors = case["input_tensors"]
        expected_output = case["expected_output"]
        result = less_op.golden_calc(input_tensors)
        np.testing.assert_array_equal(result[0], expected_output[0])