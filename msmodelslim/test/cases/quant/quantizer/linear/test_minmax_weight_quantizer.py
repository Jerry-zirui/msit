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

from msmodelslim.quant.quantizer.linear.minmax.minmax import MinMaxWeightQuantizer
from msmodelslim.quant.quantizer.linear.config import WeightQuantConfig
from msmodelslim.quant.quantizer.base.const import QuantScope


class TestMinMaxWeightQuantizer:
    @pytest.fixture
    def weight_config(self):
        return WeightQuantConfig(
            base={
                'bits': 8,  
                'symmetric': True,
                'signed': True
            },
            scope={
                'type': 'per_channel'
            },
            method={
                'type': 'minmax'
            }
        )

    @pytest.fixture
    def weight_tensor(self):
        return torch.randn(20, 10)  # 输出维度为20，输入维度为10

    @pytest.fixture
    def bias_tensor(self):
        return torch.randn(20)  # 输出维度为20

    def test_quantizer_creation(self, weight_config):
        """测试量化器的创建"""
        quantizer = MinMaxWeightQuantizer(weight_config)
        assert isinstance(quantizer, MinMaxWeightQuantizer)
        assert quantizer.weight_scale is None
        assert quantizer.weight_offset is None

    def test_forward_without_scale_offset(self, weight_config, weight_tensor, bias_tensor):
        """测试未初始化scale和offset时的前向传播"""
        quantizer = MinMaxWeightQuantizer(weight_config)
        
        # 前向传播应该初始化scale和offset
        dequant_weight, dequant_bias = quantizer.forward(weight_tensor, bias_tensor)
        
        assert dequant_weight.shape == weight_tensor.shape
        assert dequant_bias.shape == bias_tensor.shape
        assert quantizer.weight_scale is not None
        assert quantizer.weight_offset is not None

    def test_quant_without_scale_offset(self, weight_config, weight_tensor, bias_tensor):
        """测试未初始化scale和offset时的量化"""
        quantizer = MinMaxWeightQuantizer(weight_config)
        
        # 应该抛出RuntimeError
        with pytest.raises(RuntimeError):
            quantizer.quant(weight_tensor, bias_tensor)

    def test_get_scale_offset(self, weight_config, weight_tensor):
        """测试获取scale和offset"""
        quantizer = MinMaxWeightQuantizer(weight_config)
        
        # 先进行前向传播以初始化scale和offset
        quantizer.forward(weight_tensor)
        
        scale, offset = quantizer.get_scale_offset()
        assert scale is not None
        assert offset is not None
        assert scale.shape == (20,) if weight_config.scope.type == QuantScope.PER_CHANNEL else (1,)
        assert offset.shape == (20,) if weight_config.scope.type == QuantScope.PER_CHANNEL else (1,)

    def test_get_quantized_weight_and_bias(self, weight_config, weight_tensor):
        """测试获取量化后的权重"""
        quantizer = MinMaxWeightQuantizer(weight_config)
        
        # 先进行前向传播以初始化scale和offset
        quantizer.forward(weight_tensor)
        
        int_weight, dequant_weight = quantizer.get_quantized_weight_and_bias(weight_tensor)
        assert int_weight.shape == weight_tensor.shape
        assert dequant_weight.shape == weight_tensor.shape

    def test_per_tensor_quantization(self, weight_tensor):
        """测试per-tensor量化"""
        config = WeightQuantConfig(
            bits=8,
            symmetric=True,
            per_channel=False,
            scope=QuantScope.PER_TENSOR
        )
        quantizer = MinMaxWeightQuantizer(config)
        
        dequant_weight, _ = quantizer.forward(weight_tensor)
        scale, offset = quantizer.get_scale_offset()
        
        assert scale.shape == (1,)
        assert offset.shape == (1,)
        assert dequant_weight.shape == weight_tensor.shape

    def test_per_channel_quantization(self, weight_tensor):
        """测试per-channel量化"""
        config = WeightQuantConfig(
            bits=8,
            symmetric=True,
            per_channel=True,
            scope=QuantScope.PER_CHANNEL
        )
        quantizer = MinMaxWeightQuantizer(config)
        
        dequant_weight, _ = quantizer.forward(weight_tensor)
        scale, offset = quantizer.get_scale_offset()
        
        assert scale.shape == (20,)  # 输出维度
        assert offset.shape == (20,)  # 输出维度
        assert dequant_weight.shape == weight_tensor.shape 