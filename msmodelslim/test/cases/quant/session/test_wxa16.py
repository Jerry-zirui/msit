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
import unittest

import torch
import torch.nn as nn
from safetensors import safe_open

import test.cases.quant.session.conftest
from msmodelslim.quant.processor.quant.wxa16 import W4A16ProcessorConfig, W4A16LinearFakeQuantizer
from msmodelslim.quant.processor.quant.wxa16 import W4A16QuantConfig
from msmodelslim.quant.processor.quant.wxa16 import W8A16ProcessorConfig, W8A16LinearFakeQuantizer
from msmodelslim.quant.processor.quant.wxa16 import W8A16QuantConfig
from msmodelslim.quant.processor.save.saver_processor import SaverProcessorConfig
from msmodelslim.quant.session.session import quant_model, SessionConfig
from msmodelslim.quant.quantizer.base.const import WeightQuantMethod, WeightQuantScope


class TestW4A16Quantization(unittest.TestCase):
    """测试W4A16量化功能的单元测试类"""

    def setUp(self):
        """测试前的准备工作"""
        # 创建一个简单的模型
        self.model = nn.Sequential(
            nn.Linear(10, 20, dtype=torch.float32),
            nn.LayerNorm([20]),
            nn.Linear(20, 5, dtype=torch.float32)
        )

        # 创建W4A16量化配置
        self.w4a16_config = W4A16QuantConfig(
            w_cfg=dict(
                bits=4,
                symmetric=True,
                per_channel=True,
                method=WeightQuantMethod.GPTQ,
                scope=WeightQuantScope.PER_CHANNEL,
            ),
            a_cfg=dict(
                bits=16,
            )
        )

        W4A16QuantConfig.model_validate(self.w4a16_config)

        # 创建会话配置
        self.session_config = SessionConfig(
            processor_cfg_map={
                "w4a16": W4A16ProcessorConfig(
                    cfg_map={
                        "*": self.w4a16_config
                    }
                ),
                "save": SaverProcessorConfig(
                    save_output_path=".",
                    safetensors_name="w4a16_model.safetensors",
                    json_name="w4a16_config.json",
                    save_type="safe_tensor"
                )
            },
            calib_data=[
                torch.ones([10])
            ]
        )

        self.session_config.model_validate(self.session_config)

    def test_w4a16_quantization_basic(self):
        """测试基本的W4A16量化功能"""
        # 记录原始模型的权重
        original_weights = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                original_weights.append((name, module.weight.data.clone()))

        # 执行量化
        quant_model(self.model, self.session_config)

        # 检查伪量化成功部署
        for name, _ in original_weights:
            self.assertIsInstance(self.model.get_submodule(name), W4A16LinearFakeQuantizer)

        # 验证模型文件是否被保存
        import os
        self.assertTrue(os.path.exists("./w4a16_model.safetensors"))
        self.assertTrue(os.path.exists("./w4a16_config.json"))

        # 检查json内容
        with open("./w4a16_config.json", "r") as f:
            config_data = json.load(f)

        expected_config_data = {
            "model_quant_type": "W8A8 ",
            "0.weight": "W4A16",
            "0.bias": "W4A16",
            "0.weight_scale": "W4A16",
            "0.weight_offset": "W4A16",
            "1.weight": "FLOAT",
            "1.bias": "FLOAT",
            "2.weight": "W4A16",
            "2.bias": "W4A16",
            "2.weight_scale": "W4A16",
            "2.weight_offset": "W4A16",
        }

        self.assertEqual(config_data.keys(), expected_config_data.keys())

        for key, value in expected_config_data.items():
            self.assertEqual(value, config_data[key])

        os.remove("./w4a16_model.safetensors")
        os.remove("./w4a16_config.json")


class TestW8A16Quantization(unittest.TestCase):
    """测试W8A16量化功能的单元测试类"""

    def setUp(self):
        """测试前的准备工作"""
        # 创建一个简单的模型
        self.model = nn.Sequential(
            nn.Linear(10, 20, dtype=torch.float32),
            nn.LayerNorm([20]),
            nn.Linear(20, 5, dtype=torch.float32)
        )

        # 创建W4A16量化配置
        self.w8a16_config = W8A16QuantConfig(
            w_cfg=dict(
                bits=8,
                symmetric=True,
                per_channel=True,
                method=WeightQuantMethod.GPTQ,
                scope=WeightQuantScope.PER_CHANNEL,
            ),
            a_cfg=dict(
                bits=16,
            )
        )

        W8A16QuantConfig.model_validate(self.w8a16_config)

        # 创建会话配置
        self.session_config = SessionConfig(
            processor_cfg_map={
                "w8a16": W8A16ProcessorConfig(
                    cfg_map={
                        "*": self.w8a16_config
                    }
                ),
                "save": SaverProcessorConfig(
                    save_output_path=".",
                    safetensors_name="w8a16_model.safetensors",
                    json_name="w8a16_config.json",
                    save_type="safe_tensor"
                )
            },
            calib_data=[
                torch.ones([10])
            ]
        )

        self.session_config.model_validate(self.session_config)

    def test_w8a16_quantization_basic(self):
        """测试基本的W8A16量化功能"""
        # 记录原始模型的权重
        original_weights = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                original_weights.append((name, module.weight.data.clone()))

        # 执行量化
        quant_model(self.model, self.session_config)

        # 检查伪量化成功部署
        for name, _ in original_weights:
            self.assertIsInstance(self.model.get_submodule(name), W8A16LinearFakeQuantizer)

        # 验证模型文件是否被保存
        import os
        self.assertTrue(os.path.exists("./w8a16_model.safetensors"))
        self.assertTrue(os.path.exists("./w8a16_config.json"))

        # 检查json内容
        with open("./w8a16_config.json", "r") as f:
            config_data = json.load(f)

        expected_config_data = {
            "model_quant_type": "W8A8 ",
            "0.weight": "W8A16",
            "0.bias": "W8A16",
            "0.weight_scale": "W8A16",
            "0.weight_offset": "W8A16",
            "1.weight": "FLOAT",
            "1.bias": "FLOAT",
            "2.weight": "W8A16",
            "2.bias": "W8A16",
            "2.weight_scale": "W8A16",
            "2.weight_offset": "W8A16",
        }

        self.assertEqual(config_data.keys(), expected_config_data.keys())

        for key, value in expected_config_data.items():
            self.assertEqual(value, config_data[key])

        os.remove("./w8a16_model.safetensors")
        os.remove("./w8a16_config.json")


if __name__ == '__main__':
    unittest.main()
