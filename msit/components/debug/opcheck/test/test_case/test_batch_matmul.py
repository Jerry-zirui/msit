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

from msit_opcheck.golden_funcs.batch_matmul import BatchMatMulOperation
from mock_operation_test import MockOperationTest

BatchMatMulOperation.__bases__ = (MockOperationTest,)

@pytest.fixture
def batch_matmul_op():
    # 定义操作参数
    op_param = {
        "output_desc": [{"dtype": "DT_FLOAT"}],
        "attr": [
            {"key": "adj_x1", "value": {"b": False}},
            {"key": "adj_x2", "value": {"b": False}}
        ]
    }
    return BatchMatMulOperation(op_param = op_param)

# 参数化测试
@pytest.mark.parametrize("input_tensors, expected_output", [
    # 测试用例 1: 2D 矩阵相乘
    (
        [np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])],
        [np.array([[19, 22], [43, 50]])],
    ),
    # 测试用例 2: 3D 矩阵相乘
    (
         [np.array([[[2, 3], [4, 5]], [[6, 7], [8, 9]]]), np.array([[[1, 0], [0, 1]], [[1, 1], [1, 1]]])],
    [np.array([[[2, 3], [4, 5]], [[13, 13], [17, 17]]])],
    ),
])
def test_golden_calc(batch_matmul_op, input_tensors, expected_output):
    result = batch_matmul_op.golden_calc(input_tensors)
    np.testing.assert_array_almost_equal(result[0], expected_output[0])