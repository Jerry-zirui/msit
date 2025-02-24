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

from msit_opcheck.golden_funcs.concat_d import ConcatOperation
from mock_operation_test import MockOperationTest

ConcatOperation.__bases__ = (MockOperationTest,)

@pytest.fixture
def concat_op():
    op = ConcatOperation()
    op.op_param = {
        'input_desc': [
            {
                'dtype': 'float32',
                'layout': 'NCHW',
                'attr': [
                    {'key': 'origin_format', 'value': {'s': 'NHWC'}},
                    {'key': 'origin_shape', 'value': {'list': {'i': [1, 3, 32, 32]}}}
                ]
            }
        ],
        'attr': [
            {'key': 'concat_dim', 'value': {'i': 1}}
        ]
    }
    return op

# 测试函数
def test_golden_calc(concat_op):
    # 测试用例数据
    test_cases = [
        # 测试用例 1: 一维数组拼接
        {
            "input_tensors": [np.array([1, 2, 3], dtype=np.float32), np.array([4, 5, 6], dtype=np.float32)],
            "expected_output": [np.array([1, 2, 3, 4, 5, 6], dtype=np.float32)],
            "concat_dim": 0
        },
        # 测试用例 2: 二维数组拼接（沿轴 0）
        {
            "input_tensors": [np.array([[1, 2], [3, 4]], dtype=np.float32), np.array([[5, 6], [7, 8]], dtype=np.float32)],
            "expected_output": [np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.float32)],
            "concat_dim": 0
        },
        # 测试用例 3: 二维数组拼接（沿轴 1）
        {
            "input_tensors": [np.array([[1, 2], [3, 4]], dtype=np.float32), np.array([[5, 6], [7, 8]], dtype=np.float32)],
            "expected_output": [np.array([[1, 2, 5, 6], [3, 4, 7, 8]], dtype=np.float32)],
            "concat_dim": 1
        },
    ]

    # 遍历测试用例
    for idx, case in enumerate(test_cases):
        input_tensors = case["input_tensors"]
        expected_output = case["expected_output"]
        if "concat_dim" in case:
            concat_op.op_param['attr'][0]['value']['i'] = case["concat_dim"]
        if "input_format" in case:
            concat_op.op_param['input_desc'][0]['layout'] = case["input_format"]

        result = concat_op.golden_calc(input_tensors)
        np.testing.assert_array_equal(result[0], expected_output[0])