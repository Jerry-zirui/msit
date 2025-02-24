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

from msit_opcheck.constants import FLOAT32, BFLOAT16
from msit_opcheck.golden_funcs.clip_by_value import ClipByValueOperation
from mock_operation_test import MockOperationTest

ClipByValueOperation.__bases__ = (MockOperationTest,)


# 测试用例
@pytest.fixture
def clip_by_value_op():
    return ClipByValueOperation({})

# 参数化测试
@pytest.mark.parametrize("input_tensors, expected_output", [
    # 测试用例 1: 浮点数输入
    (
        [np.array([-1.0, 0.5, 2.0, 3.0], dtype=FLOAT32), np.array(0.0, dtype=FLOAT32), np.array(2.0, dtype=FLOAT32)],
        [np.array([0.0, 0.5, 2.0, 2.0], dtype=FLOAT32)]
    ),
    # 测试用例 2: 包含超出范围的值
    (
        [np.array([-10.0, -5.0, 0.0, 5.0, 10.0], dtype=FLOAT32), np.array(-3.0, dtype=FLOAT32), np.array(7.0, dtype=FLOAT32)],
        [np.array([-3.0, -3.0, 0.0, 5.0, 7.0], dtype=FLOAT32)]
    ),
    # 测试用例 3: 多维数组
    (
        [np.array([[1.0, 2.0], [3.0, 4.0]], dtype=FLOAT32), np.array(1.5, dtype=FLOAT32), np.array(3.5, dtype=FLOAT32)],
        [np.array([[1.5, 2.0], [3.0, 3.5]], dtype=FLOAT32)]
    ),
    # 测试用例 4: 全部值都在范围内
    (
        [np.array([1.0, 2.0, 3.0], dtype=FLOAT32), np.array(0.0, dtype=FLOAT32), np.array(5.0, dtype=FLOAT32)],
        [np.array([1.0, 2.0, 3.0], dtype=FLOAT32)]
    )
])

def test_golden_calc(clip_by_value_op, input_tensors, expected_output):
    result = clip_by_value_op.golden_calc(input_tensors)
    np.testing.assert_array_almost_equal(result[0], expected_output[0])