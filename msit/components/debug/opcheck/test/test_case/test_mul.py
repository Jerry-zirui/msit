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

from msit_opcheck.golden_funcs.mul import MulOperation
from mock_operation_test import MockOperationTest

MulOperation.__bases__ = (MockOperationTest,)

# 初始化 MulOperation 类
@pytest.fixture
def mul_op():
    op = MulOperation()
    op.op_param = {
        'input_desc': [
            {'dtype': 'DT_FLOAT'},
            {'dtype': 'DT_FLOAT'}
        ],
        'output_desc': [
            {'dtype': 'DT_FLOAT'}
        ]
    }
    return op

# 测试函数
def test_golden_calc(mul_op):
    # 测试用例数据
    test_cases = [
        # 测试用例 1: 简单的标量乘法
        {
            "input_tensors": [np.array(3, dtype=np.float32), np.array(5, dtype=np.float32)],
            "expected_output": [np.array(15, dtype=np.float32)]
        },
        # 测试用例 2: 数组乘法
        {
            "input_tensors": [np.array([1, 2, 3], dtype=np.float32), np.array([4, 5, 6], dtype=np.float32)],
            "expected_output": [np.array([4, 10, 18], dtype=np.float32)]
        },
        # 测试用例 3: 广播机制
        {
            "input_tensors": [np.array([1, 2, 3], dtype=np.float32), np.array(2, dtype=np.float32)],
            "expected_output": [np.array([2, 4, 6], dtype=np.float32)]
        },
        # 测试用例 4: 多维数组乘法
        {
            "input_tensors": [np.array([[1, 2], [3, 4]], dtype=np.float32), np.array([[2, 2], [3, 3]], dtype=np.float32)],
            "expected_output": [np.array([[2, 4], [9, 12]], dtype=np.float32)]
        },
        # 测试用例 5: 复数乘法
        {
            "input_tensors": [np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32).reshape(2, 2),  # 实部和虚部
                              np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32).reshape(2, 2)],  # 实部和虚部
            "expected_output": [np.array([[5, 12],
                                          [21, 32]], dtype=np.float32).reshape(2, 2)]
        }
    ]

    # 遍历测试用例
    for idx, case in enumerate(test_cases):
        input_tensors = case["input_tensors"]
        expected_output = case["expected_output"]
        result = mul_op.golden_calc(input_tensors)
        np.testing.assert_array_equal(result[0], expected_output[0])