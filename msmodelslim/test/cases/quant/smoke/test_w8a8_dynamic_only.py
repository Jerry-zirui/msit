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

import pytest
import torch
import torch.nn as nn

from msmodelslim.quant.ir import W8A8DynamicFakeQuantLinear
from msmodelslim.quant.session import quant_model
from .base import SessionTestCaseBase, is_npu_available, is_cuda_available


@pytest.mark.parametrize("test_device", [
    pytest.param("cpu"),
    pytest.param("npu", marks=pytest.mark.skipif(not is_npu_available(), reason="NPU not available")),
    pytest.param("cuda", marks=pytest.mark.skipif(not is_cuda_available(), reason="CUDA not available"))
])
@pytest.mark.smoke
class TestW8A8DynamicQuantization(SessionTestCaseBase):
    """测试W8A8动态量化功能的单元测试类"""

    def yaml_file_name(self) -> str:
        return "w8a8_dynamic_only.yaml"

    @pytest.fixture(autouse=True)
    def setup_test_model(self):
        """设置测试模型"""

        # 创建一个简单的模型
        self.model = nn.Sequential(
            nn.Linear(10, 20, dtype=torch.float32),
            nn.LayerNorm([20]),
            nn.Linear(20, 5, dtype=torch.float32, bias=True)
        )

        self.calib_data = [
            torch.ones([10])
        ]

        for data in self.calib_data:
            self.model(data)

    def test_w8a8_dynamic_quantization_basic(self, test_device):
        """测试基本的W8A8动态量化功能"""
        # 记录原始模型的权重
        original_weights = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                original_weights.append((name, module.weight.data.clone()))

        # 执行量化
        quant_model(self.model.to(test_device), self.session_cfg, self.calib_data)

        # 检查伪量化成功部署
        for name, _ in original_weights:
            assert isinstance(self.model.get_submodule(name), W8A8DynamicFakeQuantLinear)

        # 检查伪量化推理
        for data in self.calib_data:
            self.model(data)
