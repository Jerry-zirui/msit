#  -*- coding: utf-8 -*-
#  Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from msmodelslim.quant.session import quant_model
from .base import SessionTestCaseBase, is_npu_available


def mock_smooth_quant(*args, **kwargs):
    pass

class SimpleModel(nn.Module):
    """简单的测试模型，包含LayerNorm和Linear层"""

    def __init__(self, hidden_size=64):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_size, dtype=torch.float32)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size, dtype=torch.float32)

    def forward(self, x):
        x = self.ln(x)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.ln2(x)
        return x


@pytest.mark.parametrize("test_device, test_dtype", [
    pytest.param("cpu", torch.float32),
    pytest.param("npu", torch.float16, marks=pytest.mark.skipif(not is_npu_available(), reason="NPU not available")),
    pytest.param("npu", torch.bfloat16, marks=pytest.mark.skipif(not is_npu_available(), reason="NPU not available")),
])
@pytest.mark.smoke
class TestM1Processor(SessionTestCaseBase):
    """测试M1处理器通过quant_model函数的功能"""

    def yaml_file_name(self) -> str:
        return "m1_only.yaml"

    @pytest.fixture(autouse=True)
    def setup_test_model(self):
        """设置测试模型"""
        self.batch_size = 4
        self.hidden_size = 64

    def create_model(self):
        return SimpleModel(self.hidden_size)

    @property
    def calib_data(self):
        return [torch.randn(self.batch_size, self.hidden_size) for _ in range(2)]

    @patch('msmodelslim.quant.processor.anti_outlier.m1.smooth_quant', wraps=mock_smooth_quant)
    def test_quant_model_with_m1(self, mock_smooth_ln_fcs, test_device, test_dtype):
        """测试使用quant_model函数应用M1处理器"""

        with torch.device(test_device):
            torch.set_default_dtype(test_dtype)

            model = self.create_model()

            # 应用量化处理
            quant_model(model, self.session_cfg, self.calib_data)

            # 验证模型是否被正确处理
            # 这里我们主要验证模型结构是否保持不变，以及是否可以正常前向传播
            test_input = torch.randn(self.batch_size, self.hidden_size)
            output = model(test_input)

        # 验证输出形状是否正确
        assert output.shape == (self.batch_size, self.hidden_size)

        # 验证smooth_ln_fcs是否被调用
        assert hasattr(mock_smooth_ln_fcs, 'call_args')
        smooth_args = mock_smooth_ln_fcs.call_args[0]
        assert smooth_args[0].__class__.__name__ == "NormLinearSubgraph"
        assert smooth_args[1].__class__.__name__ == "SmoothQuantConfig"
