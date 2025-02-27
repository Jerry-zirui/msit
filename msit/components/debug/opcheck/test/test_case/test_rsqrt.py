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

from msit_opcheck.golden_funcs.rsqrt import RsqrtOperation
from mock_operation_test import MockOperationTest

RsqrtOperation.__bases__ = (MockOperationTest,)

# 初始化 RsqrtOperation 类
@pytest.fixture
def rsqrt_op():
    op = RsqrtOperation()
    op.op_param = {
        'input_desc': [
            {'dtype': 'DT_FLOAT'}
        ],
        'output_desc': [
            {'dtype': 'DT_FLOAT'}
        ]
    }
    return op

# 测试函数
def test_golden_calc(rsqrt_op):
    # 测试用例数据
    test_cases = [
        # 测试用例 1: 简单的标量输入
        {
            "input_tensors": [np.array(4.0, dtype=np.float32)],
            "expected_output": [np.array(0.5, dtype=np.float32)]
        },
        # 测试用例 2: 一维数组输入
        {
            "input_tensors": [np.array([1.0, 4.0, 9.0], dtype=np.float32)],
            "expected_output": [np.array([1.0, 0.5, 1.0 / 3.0], dtype=np.float32)]
        },
        # 测试用例 3: 多维数组输入
        {
            "input_tensors": [np.array([[1.0, 4.0], [9.0, 16.0]], dtype=np.float32)],
            "expected_output": [np.array([[1.0, 0.5], [1.0 / 3.0, 0.25]], dtype=np.float32)]
        },
        # 测试用例 4: 输入为零（反平方根为无穷大）
        {
            "input_tensors": [np.array([0.0, 1.0], dtype=np.float32)],
            "expected_output": [np.array([np.inf, 1.0], dtype=np.float32)]
        }
    ]

    # 遍历测试用例
    for idx, case in enumerate(test_cases):
        input_tensors = case["input_tensors"]
        expected_output = case["expected_output"]
        if "output_dtype" in case:
            rsqrt_op.op_param['output_desc'][0]['dtype'] = case["output_dtype"]

        result = rsqrt_op.golden_calc(input_tensors)
        np.testing.assert_allclose(result[0], expected_output[0], atol=1e-6, rtol=1e-6)