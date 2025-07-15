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

import json
import os
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from safetensors.torch import safe_open

from msmodelslim.quant.session import quant_model
from .test_m1_only import TestM1Processor


def mock_smooth_quant(*args, **kwargs):
    pass


class SimpleModel(nn.Module):
    """简单的测试模型，包含LayerNorm和Linear层"""

    def __init__(self, hidden_size=64):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        x = self.ln(x)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.ln2(x)
        return x


@pytest.mark.smoke
class TestM1AscendV1Processor(TestM1Processor):
    """测试M1处理器通过quant_model函数的功能"""

    def yaml_file_name(self) -> str:
        return "m1_ascendV1.yaml"

    @patch('msmodelslim.quant.processor.anti_outlier.m1.smooth_quant', wraps=mock_smooth_quant)
    def test_m1_and_save_ascendv1(self, mock_smooth_ln_fcs, test_device, test_dtype):
        """测试使用quant_model函数应用M1处理器"""

        with torch.device(test_device):
            torch.set_default_dtype(test_dtype)
            model = self.create_model()
            quant_model(model, self.session_cfg, self.calib_data)

        with open(os.path.join(self.temp_dir, "quant_model_description.json"), "r") as f:
            config_data = json.load(f)

        expected_config_data = {
            "ln.weight": "FLOAT",
            "ln.bias": "FLOAT",
            "fc1.weight": "FLOAT",
            "fc1.bias": "FLOAT",
            "fc2.weight": "FLOAT",
            "fc2.bias": "FLOAT",
            "ln2.weight": "FLOAT",
            "ln2.bias": "FLOAT"
        }

        assert config_data.keys() == expected_config_data.keys()

        for key, value in expected_config_data.items():
            assert value == config_data[key]

        dtype_check = {
            "ln.weight": torch.float32,
            "ln.bias": torch.float32,
            "fc1.weight": test_dtype,
            "fc1.bias": test_dtype,
            "fc2.weight": test_dtype,
            "fc2.bias": test_dtype,
            "ln2.weight": torch.float32,
            "ln2.bias": torch.float32
        }

        shape_check = {
            "ln.weight": (self.hidden_size,),
            "ln.bias": (self.hidden_size,),
            "fc1.weight": (self.hidden_size, self.hidden_size),
            "fc1.bias": (self.hidden_size,),
            "fc2.weight": (self.hidden_size, self.hidden_size),
            "fc2.bias": (self.hidden_size,),
            "ln2.weight": (self.hidden_size,),
            "ln2.bias": (self.hidden_size,)
        }

        # 检查safetensors中的tensor数据类型
        with safe_open(os.path.join(self.temp_dir, "quant_model_weights.safetensors"), framework="pt") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                # 根据key的模式匹配对应的dtype
                matched_dtype = None
                for pattern, expected_dtype in dtype_check.items():
                    if key.endswith(pattern.replace("*", "")):
                        matched_dtype = expected_dtype
                        break

                if matched_dtype is not None:
                    assert tensor.dtype == matched_dtype, \
                        f"Tensor {key} has incorrect dtype. Expected {matched_dtype}, got {tensor.dtype}"

                # 根据key的模式匹配对应的shape
                matched_shape = None
                for pattern, expected_shape in shape_check.items():
                    if key.endswith(pattern.replace("*", "")):
                        matched_shape = expected_shape
                        break

                if matched_shape is not None:
                    assert tensor.shape == matched_shape, \
                        f"Tensor {key} has incorrect shape. Expected {matched_shape}, got {tensor.shape}"
