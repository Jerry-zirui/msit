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

from msit_opcheck.golden_funcs.select import SelectOperation
from mock_operation_test import MockOperationTest

SelectOperation.__bases__ = (MockOperationTest,)

# 初始化 SelectOperation 类
@pytest.fixture
def select_op():
    # 初始化 SelectOperation 类实例，并设置 op_param
    op = SelectOperation()
    op.op_param = {
        'input_desc': [
            {'dtype': 'DT_FLOAT'},
            {'dtype': 'DT_FLOAT'},
            {'dtype': 'DT_FLOAT'}
        ],
        'output_desc': [
            {'dtype': 'DT_FLOAT'}
        ]
    }
    return op

# 测试函数
def test_golden_calc(select_op):
    # 测试用例数据
    test_cases = [
        # 测试用例 1: 简单的标量输入
        {
            "input_tensors": [
                np.array(1.0, dtype=np.float32),  # condition
                np.array(10.0, dtype=np.float32),  # x1
                np.array(20.0, dtype=np.float32)   # x2
            ],
            "expected_output": [np.array(10.0, dtype=np.float32)]
        },
        # 测试用例 2: 一维数组输入
        {
            "input_tensors": [
                np.array([1.0, 0.0, 1.0], dtype=np.float32),  # condition
                np.array([10.0, 20.0, 30.0], dtype=np.float32),  # x1
                np.array([40.0, 50.0, 60.0], dtype=np.float32)   # x2
            ],
            "expected_output": [np.array([10.0, 50.0, 30.0], dtype=np.float32)]
        },
        # 测试用例 3: 多维数组输入
        {
            "input_tensors": [
                np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),  # condition
                np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32),  # x1
                np.array([[50.0, 60.0], [70.0, 80.0]], dtype=np.float32)   # x2
            ],
            "expected_output": [np.array([[10.0, 60.0], [70.0, 40.0]], dtype=np.float32)]
        },
        # 测试用例 4: 广播机制
        {
            "input_tensors": [
                np.array([1.0, 0.0], dtype=np.float32),  # condition
                np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32),  # x1
                np.array([[50.0, 60.0], [70.0, 80.0]], dtype=np.float32)   # x2
            ],
            "expected_output": [np.array([[10.0, 60.0], [30.0, 80.0]], dtype=np.float32)]
        },
    ]

    # 遍历测试用例
    for idx, case in enumerate(test_cases):
        input_tensors = case["input_tensors"]
        expected_output = case["expected_output"]
        if "output_dtype" in case:
            select_op.op_param['output_desc'][0]['dtype'] = case["output_dtype"]

        result = select_op.golden_calc(input_tensors)
        np.testing.assert_allclose(result[0], expected_output[0], atol=1e-6, rtol=1e-6)