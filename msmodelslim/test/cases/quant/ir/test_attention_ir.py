#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#  http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import pytest
import torch
import torch.nn as nn

from msmodelslim.core import QDType, QParam, QStorage
from msmodelslim.core.QAL.qbase import QScope, QScheme
from msmodelslim.quant.ir.attention import FakeQuantDynamicCache


class TestFakeQuantDynamicCache:
    """Test FakeQuantDynamicCache IR class"""

    def setup_class(self):
        """Setup test environment"""
        self.batch_size = 2
        self.seq_len = 10
        self.num_heads = 4
        self.head_dim = 32
        
        # Create mock QParam with required ext attributes
        # For per_channel quantization, scale/offset should match the channel dimension
        # After reshape: (batch * heads, seq * head_dim), so scale should match seq * head_dim
        mock_scale = torch.randn(160)  # seq * head_dim = 10 * 16 = 160
        mock_offset = torch.randn(160)
        
        # Create QScheme first
        q_scheme = QScheme(
            scope=QScope.PER_CHANNEL,
            dtype=QDType.INT8,
            symmetric=True
        )
        
        self.q_param = QParam(
            scheme=q_scheme,
            ext={
                "scale": mock_scale,
                "offset": mock_offset
            }
        )

    def test_initialization(self):
        """Test initialization"""
        ir = FakeQuantDynamicCache(self.q_param)
        
        assert ir.x_q_param == self.q_param
        assert isinstance(ir.kv_cache_scale, nn.Parameter)
        assert isinstance(ir.kv_cache_offset, nn.Parameter)
        assert not ir.kv_cache_scale.requires_grad
        assert not ir.kv_cache_offset.requires_grad
        assert torch.equal(ir.kv_cache_scale.data, self.q_param.ext["scale"])
        assert torch.equal(ir.kv_cache_offset.data, self.q_param.ext["offset"])

    def test_forward_basic(self):
        """Test basic forward pass"""
        ir = FakeQuantDynamicCache(self.q_param)
        
        # Use dimensions that match our scale size (160 = seq * head_dim)
        x = torch.randn(2, 10, 4, 16)  # batch=2, seq=10, heads=4, head_dim=16
        result = ir(x)
        
        assert result.shape == x.shape
        assert isinstance(result, torch.Tensor)

    def test_forward_with_different_shapes(self):
        """Test forward with various input shapes"""
        ir = FakeQuantDynamicCache(self.q_param)
        
        # Create new QParam for each shape to match dimensions
        test_shapes = [
            (1, 8, 2, 16),    # Single batch: seq*head_dim = 8*16 = 128
            (4, 12, 6, 32),   # Multiple heads: seq*head_dim = 12*32 = 384
            (2, 6, 4, 64),    # Large head dim: seq*head_dim = 6*64 = 384
        ]
        
        for shape in test_shapes:
            seq, head_dim = shape[1], shape[3]
            scale_size = seq * head_dim
            
            # Create QParam with matching scale size
            q_scheme = QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT8, symmetric=True)
            q_param = QParam(
                scheme=q_scheme,
                ext={
                    "scale": torch.randn(scale_size),
                    "offset": torch.randn(scale_size)
                }
            )
            
            ir = FakeQuantDynamicCache(q_param)
            x = torch.randn(*shape)
            result = ir(x)
            assert result.shape == shape

    def test_forward_quantization_effect(self):
        """Test that quantization actually affects the output"""
        # Create QParam with matching scale size for this input
        seq, head_dim = 5, 16
        scale_size = seq * head_dim
        
        q_scheme = QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT8, symmetric=True)
        q_param = QParam(
            scheme=q_scheme,
            ext={
                "scale": torch.randn(scale_size),
                "offset": torch.randn(scale_size)
            }
        )
        
        ir = FakeQuantDynamicCache(q_param)
        x = torch.randn(2, seq, 3, head_dim)
        result = ir(x)
        
        # Result should be different from input due to quantization
        assert not torch.equal(x, result)

    def test_forward_consistency(self):
        """Test forward pass consistency"""
        # Create QParam with matching scale size for this input
        seq, head_dim = 5, 16
        scale_size = seq * head_dim
        
        q_scheme = QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT8, symmetric=True)
        q_param = QParam(
            scheme=q_scheme,
            ext={
                "scale": torch.randn(scale_size),
                "offset": torch.randn(scale_size)
            }
        )
        
        ir = FakeQuantDynamicCache(q_param)
        x = torch.randn(2, seq, 3, head_dim)
        
        result1 = ir(x)
        result2 = ir(x)
        
        assert torch.equal(result1, result2)

    def test_forward_parameter_access(self):
        """Test that parameters are accessible and correct"""
        ir = FakeQuantDynamicCache(self.q_param)
        
        assert hasattr(ir, 'kv_cache_scale')
        assert hasattr(ir, 'kv_cache_offset')
        assert hasattr(ir, 'x_q_param')
        
        # Check that parameters have correct shapes
        assert ir.kv_cache_scale.data.shape == self.q_param.ext["scale"].shape
        assert ir.kv_cache_offset.data.shape == self.q_param.ext["offset"].shape
        
        # Check that scale size matches expected dimensions
        expected_scale_size = 10 * 16  # seq * head_dim from setup_class
        assert ir.kv_cache_scale.data.shape[0] == expected_scale_size
        assert ir.kv_cache_offset.data.shape[0] == expected_scale_size

