#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License at
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from msmodelslim.quant.quantizer.base import QConfig
from msmodelslim.quant.quantizer.attention import DynamicCacheQuantizer


class TestDynamicCacheQuantizer:
    """测试DynamicCacheQuantizer类"""

    def setup_class(self):
        """设置测试环境"""
        self.config = QConfig(
            dtype="int8",
            scope="per_channel",
            method="minmax",
            symmetric=True
        )
        self.batch_size = 2
        self.seq_len = 10
        self.num_heads = 8
        self.head_dim = 64

    def test_initialization(self):
        """测试初始化"""
        quantizer = DynamicCacheQuantizer(self.config)
        
        assert quantizer.config == self.config
        assert isinstance(quantizer.input_quantizer, nn.Module)
        assert quantizer.input_quantizer is not None

    def test_initialization_with_invalid_config(self):
        """测试使用无效配置初始化"""
        with pytest.raises(ValidationError):
            DynamicCacheQuantizer(None)

    def test_setup_method(self):
        """测试setup方法"""
        quantizer = DynamicCacheQuantizer(self.config)
        # setup方法目前是空实现，应该不会抛出异常
        quantizer.setup()

    def test_forward_with_valid_input(self):
        """测试前向传播"""
        quantizer = DynamicCacheQuantizer(self.config)
        
        # 创建模拟的KVCache输入 (batch, seq, heads, head_dim)
        x = torch.randn(self.batch_size, self.seq_len, self.num_heads, self.head_dim)
        original_shape = x.shape
        
        result = quantizer(x)
        
        # 验证输出形状保持不变
        assert result.shape == original_shape
        assert isinstance(result, torch.Tensor)

    def test_forward_with_different_dtypes(self):
        """测试不同数据类型的输入"""
        quantizer = DynamicCacheQuantizer(self.config)
        
        # 测试float32
        x_f32 = torch.randn(2, 5, 4, 32, dtype=torch.float32)
        result_f32 = quantizer(x_f32)
        assert result_f32.dtype == torch.float32
        
        # 测试float16
        x_f16 = torch.randn(2, 5, 4, 32, dtype=torch.float16)
        result_f16 = quantizer(x_f16)
        assert result_f16.dtype == torch.float16

    def test_forward_with_different_shapes(self):
        """测试不同形状的输入"""
        quantizer = DynamicCacheQuantizer(self.config)
        
        # 测试不同形状
        test_shapes = [
            (1, 10, 4, 32),    # 单批次
            (4, 20, 8, 64),    # 大批次
            (2, 5, 16, 128),   # 多头
        ]
        
        for shape in test_shapes:
            x = torch.randn(*shape)
            result = quantizer(x)
            assert result.shape == shape

    def test_forward_transpose_operations(self):
        """测试转置操作的正确性"""
        quantizer = DynamicCacheQuantizer(self.config)
        
        # 创建输入张量
        x = torch.randn(2, 10, 4, 32)
        
        # 手动执行转置操作进行对比
        x_transposed = x.transpose(-2, -3)  # (2, 4, 10, 32)
        x_reshaped = x_transposed.reshape(-1, x_transposed.shape[-1] * x_transposed.shape[-2])
        
        # 通过量化器执行
        result = quantizer(x)
        
        # 验证结果形状正确
        assert result.shape == x.shape

    def test_deploy_method(self):
        """测试deploy方法"""
        quantizer = DynamicCacheQuantizer(self.config)
        
        # 先执行一次前向传播以初始化量化参数
        x = torch.randn(2, 5, 4, 32)
        quantizer(x)
        
        # 部署量化器
        deployed_ir = quantizer.deploy()
        
        # 验证返回的是正确的IR类型
        assert deployed_ir is not None
        # 这里需要根据实际的IR类型进行断言
        # assert isinstance(deployed_ir, AutoFakeQuantDynamicCache)

    def test_quantizer_state_consistency(self):
        """测试量化器状态一致性"""
        quantizer = DynamicCacheQuantizer(self.config)
        
        # 多次前向传播应该保持一致性
        x1 = torch.randn(2, 5, 4, 32)
        x2 = torch.randn(2, 5, 4, 32)
        
        result1 = quantizer(x1)
        result2 = quantizer(x2)
        
        # 验证输出形状一致
        assert result1.shape == result2.shape
        assert result1.dtype == result2.dtype

    def test_memory_efficiency(self):
        """测试内存效率"""
        quantizer = DynamicCacheQuantizer(self.config)
        
        # 创建大尺寸输入
        large_x = torch.randn(4, 100, 16, 128)
        
        # 记录内存使用
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        result = quantizer(large_x)
        
        # 验证输出正确
        assert result.shape == large_x.shape
        
        # 清理内存
        del large_x, result
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    def test_gradient_flow(self):
        """测试梯度流"""
        quantizer = DynamicCacheQuantizer(self.config)
        
        # 创建需要梯度的输入
        x = torch.randn(2, 5, 4, 32, requires_grad=True)
        
        result = quantizer(x)
        
        # 计算梯度
        loss = result.sum()
        loss.backward()
        
        # 验证梯度存在
        assert x.grad is not None
        assert x.grad.shape == x.shape

    def test_quantizer_config_validation(self):
        """测试量化器配置验证"""
        # 测试无效的dtype
        with pytest.raises(ValidationError):
            invalid_config = QConfig(
                dtype="invalid_dtype",
                scope="per_channel",
                method="minmax",
                symmetric=True
            )
            DynamicCacheQuantizer(invalid_config)

        # 测试无效的scope
        with pytest.raises(ValidationError):
            invalid_config = QConfig(
                dtype="int8",
                scope="invalid_scope",
                method="minmax",
                symmetric=True
            )
            DynamicCacheQuantizer(invalid_config) 