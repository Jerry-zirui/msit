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
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
from safetensors.torch import safe_open
from transformers.configuration_utils import PretrainedConfig

from msmodelslim.quant.processor.anti_outlier.m4 import M4ProcessorConfig
from msmodelslim.quant.processor.anti_outlier.m4 import iter_smooth
from msmodelslim.quant.processor.save.saver import SaverProcessorConfig
from msmodelslim.quant.session.session import quant_model, SessionConfig


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_type = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_type)


class SimpleModel(nn.Module):
    """简单的Qwen2RMSNorm测试模型，包含Qwen2RMSNorm和Linear层"""

    def __init__(self, hidden_size=64):
        super().__init__()
        self.ln = Qwen2RMSNorm(hidden_size)
        self.q = nn.Linear(hidden_size, hidden_size)
        self.k = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, hidden_size)
        self.o = nn.Linear(hidden_size, hidden_size)
        self.ln2 = Qwen2RMSNorm(hidden_size)

    def forward(self, x):
        x = self.ln(x)
        q = self.q(x)
        k = self.k(x)
        attn_weights = torch.matmul(q, k.transpose(0, 1))
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        v = self.v(x)
        attn_output = torch.matmul(attn_weights, v)
        o = self.o(attn_output)
        out = self.ln2(o)
        return out


class TestM4Processor(unittest.TestCase):
    """测试M4处理器通过quant_model函数的功能"""

    def setUp(self):
        """测试前的准备工作"""
        self.batch_size = 4
        self.hidden_size = 64
        self.model = SimpleModel(self.hidden_size)
        self.model.config = PretrainedConfig(num_attention_heads=4)
        self.calib_data = [torch.randn(self.batch_size, self.hidden_size) for _ in range(2)]
        self.temp_dir = tempfile.mkdtemp()
        self.saver_cfg = SaverProcessorConfig(
            save_output_path=self.temp_dir,
            safetensors_name="m4_model.safetensors",
            json_name="m4_config.json",
            save_type="safe_tensor"
        )
    
    @patch('msmodelslim.quant.processor.anti_outlier.m4.iter_smooth', wraps=iter_smooth)
    def test_quant_model_with_m4(self, mock_iter_smooth):
        """测试使用quant_model函数应用M4处理器"""
        # 创建会话配置
        session_cfg = SessionConfig(
            processor_cfg_map={
                "m4": M4ProcessorConfig(),
                "save": self.saver_cfg
            },
            calib_data=self.calib_data
        )

        # 应用量化处理
        quant_model(self.model, session_cfg)

        # 验证模型是否被正确处理
        # 这里我们主要验证模型结构是否保持不变，以及是否可以正常前向传播
        test_input = torch.randn(self.batch_size, self.hidden_size)
        output = self.model(test_input)

        # 验证输出形状是否正确
        self.assertEqual(output.shape, (self.batch_size, self.hidden_size))

        # 验证iter_smooth是否被调用
        self.assertTrue(hasattr(mock_iter_smooth, "call_args"))
        smooth_args = mock_iter_smooth.call_args_list
        self.assertEqual(smooth_args[0][0][0].__class__.__name__, "NormBias")
        self.assertEqual(smooth_args[1][0][0].__class__.__name__, "Linear")
        self.assertEqual(smooth_args[0][0][1], [self.model.q, self.model.k, self.model.v])
        self.assertEqual(smooth_args[1][0][1], [self.model.o])

        with open(os.path.join(self.temp_dir, "m4_config.json"), "r") as f:
            config_data = json.load(f)
        
        expected_config_data = {
            "model_quant_type": "W8A8",
            "ln.weight": "FLOAT",
            "ln.bias": "FLOAT",
            "q.weight": "FLOAT",
            "q.bias": "FLOAT",
            "k.weight": "FLOAT",
            "k.bias": "FLOAT",
            "v.weight": "FLOAT",
            "v.bias": "FLOAT",
            "o.weight": "FLOAT",
            "o.bias": "FLOAT",
            "ln2.weight": "FLOAT"  # bias not for Qwen2RMSNorm
        }

        self.assertEqual(config_data.keys(), expected_config_data.keys())

        for key, value in expected_config_data.items():
            self.assertEqual(value, config_data[key])

        dtype_check = {
            "ln.weight": torch.float32,
            "ln.bias": torch.float32,
            "q.weight": torch.float32,
            "q.bias": torch.float32,
            "k.weight": torch.float32,
            "k.bias": torch.float32,
            "v.weight": torch.float32,
            "v.bias": torch.float32,
            "o.weight": torch.float32,
            "o.bias": torch.float32,
            "ln2.weight": torch.float32
        }

        shape_check = {
            "ln.weight": (64,),
            "ln.bias": (64,),
            "q.weight": (64, 64),
            "q.bias": (64,),
            "k.weight": (64, 64),
            "k.bias": (64,),
            "v.weight": (64, 64),
            "v.bias": (64,),
            "o.weight": (64, 64),
            "o.bias": (64,),
            "ln2.weight": (64,)
        }

        # 检查safetensor中的tensor数据类型
        with safe_open(os.path.join(self.temp_dir, "m4_model-00001-of-00001.safetensors"), framework="pt") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                # 根据key的模式匹配对应的dtype
                matched_dtype = None
                for pattern, expected_dtype in dtype_check.items():
                    if key.endswith(pattern.replace("*", "")):
                        matched_dtype = expected_dtype
                        break

                if matched_dtype is not None:
                    self.assertEqual(tensor.dtype, matched_dtype,
                                     f"Tensor {key} has incorrect dtype. Expected {matched_dtype}, got {tensor.dtype}")

                # 根据key的模式匹配对应的shape
                matched_shape = None
                for pattern, expected_shape in shape_check.items():
                    if key.endswith(pattern.replace("*", "")):
                        matched_shape = expected_shape
                        break

                if matched_shape is not None:
                    self.assertEqual(tensor.shape, matched_shape,
                                     f"Tensor {key} has incorrect shape. Expected {matched_shape}, got {tensor.shape}")

if __name__ == "__main__":
    unittest.main()
