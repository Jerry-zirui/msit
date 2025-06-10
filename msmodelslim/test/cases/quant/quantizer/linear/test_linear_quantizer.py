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

from msmodelslim.quant.quantizer.linear.base import BaseLinearQuantizer, QuantizerRegistry
from msmodelslim.quant.quantizer.linear.config import LinearQuantConfig, WeightQuantConfig
from msmodelslim.quant.quantizer.activation.config import ActQuantConfig


class TestLinearQuantizer:
    @pytest.fixture
    def linear_module(self):
        return nn.Linear(10, 20)

    @pytest.fixture
    def quant_config(self):
        return LinearQuantConfig(
            w_cfg=WeightQuantConfig(
                bits=8,
                symmetric=True,
                per_channel=True
            ),
            a_cfg=ActQuantConfig(
                bits=8,
                symmetric=True
            )
        )

    def test_quantizer_creation(self, linear_module, quant_config):
        """测试量化器的创建"""
        registry = QuantizerRegistry()
        quantizer_cls = registry.get_quantizer(linear_module, quant_config)
        assert quantizer_cls is not None, "应该能找到合适的量化器类"
        
        quantizer = quantizer_cls(linear_module, quant_config)
        assert isinstance(quantizer, BaseLinearQuantizer), "创建的量化器应该是BaseLinearQuantizer的子类"
        assert quantizer.input_quantizer is not None, "输入量化器应该被创建"
        assert quantizer.weight_quantizer is not None, "权重量化器应该被创建"

    def test_quantizer_forward(self, linear_module, quant_config):
        """测试量化器的前向传播"""
        registry = QuantizerRegistry()
        quantizer_cls = registry.get_quantizer(linear_module, quant_config)
        quantizer = quantizer_cls(linear_module, quant_config)
        
        # 创建测试输入
        x = torch.randn(5, 10)
        
        # 测试前向传播
        output = quantizer(x)
        assert output.shape == (5, 20), "输出形状应该正确"
        assert not torch.isnan(output).any(), "输出不应该包含NaN值"

    def test_quantizer_named_modules(self, linear_module, quant_config):
        """测试量化器的named_modules方法"""
        registry = QuantizerRegistry()
        quantizer_cls = registry.get_quantizer(linear_module, quant_config)
        quantizer = quantizer_cls(linear_module, quant_config)
        
        # 获取所有模块名称
        module_names = [name for name, _ in quantizer.named_modules()]
        
        # 验证关键组件是否存在
        assert any('input_quantizer' in name for name in module_names), "应该包含input_quantizer"
        assert any('weight_quantizer' in name for name in module_names), "应该包含weight_quantizer"

    def test_quantizer_deploy(self, linear_module, quant_config):
        """测试量化器的部署功能"""
        registry = QuantizerRegistry()
        quantizer_cls = registry.get_quantizer(linear_module, quant_config)
        quantizer = quantizer_cls(linear_module, quant_config)
        
        # 测试部署
        fake_quantizer = quantizer.deploy()
        assert fake_quantizer is not None, "部署应该返回一个伪量化器" 