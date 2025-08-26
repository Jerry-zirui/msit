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
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import pytest
import torch
import torch.nn as nn
import numpy as np

from msmodelslim.core.KIA.impl.iter_smooth import (
    iter_smooth_impl_OV
)
from msmodelslim.core.QAL.qtypes import (
    OVSubgraph,
    SmoothContext,
    IterSmoothConfig
)


class TestIterSmoothOV:
    """测试 iter_smooth_impl_OV 函数"""
    
    @pytest.fixture
    def setup_test_environment(self):
        """设置测试环境"""
        # 设置随机种子确保测试可重复
        torch.manual_seed(42)
        np.random.seed(42)
        
        # 测试参数
        hidden_dim = 512
        num_attention_heads = 8
        key_value_heads = 8
        batch_size = 2
        seq_len = 10
        
        # 创建测试用的线性模块
        o_proj = nn.Linear(hidden_dim, hidden_dim)
        v_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # 初始化权重和偏置，确保偏置不为 None
        o_proj.weight.data = torch.randn(hidden_dim, hidden_dim) * 0.1
        o_proj.bias.data = torch.randn(hidden_dim) * 0.01
        
        v_proj.weight.data = torch.randn(hidden_dim, hidden_dim) * 0.1
        v_proj.bias.data = torch.randn(hidden_dim) * 0.01
        
        # 创建子图
        subgraph = OVSubgraph(
            o_proj=o_proj,
            v_proj=v_proj,
            num_attention_heads=num_attention_heads,
            key_value_heads=key_value_heads
        )
        
        # 创建配置，启用 shift
        config = IterSmoothConfig(
            version=1,
            alpha=0.9,
            shift=True,  # 启用偏移调整
            scale_min=1e-5
        )
        
        # 创建上下文
        a_smooth_scale = torch.randn(hidden_dim) * 0.1 + 1.0
        w_smooth_scale = torch.ones_like(a_smooth_scale)
        shift = torch.randn(hidden_dim) * 0.01
        
        context = SmoothContext(
            version=1,
            a_smooth_scale=a_smooth_scale,
            w_smooth_scale=w_smooth_scale,
            shift=shift,
            ext={'alpha': 0.9, 'module_names': ['test_o_proj', 'test_v_proj']}
        )
        
        # 创建测试输入
        test_input = torch.randn(batch_size, seq_len, hidden_dim)
        
        return {
            'subgraph': subgraph,
            'config': config,
            'context': context,
            'test_input': test_input,
            'hidden_dim': hidden_dim,
            'num_attention_heads': num_attention_heads,
            'key_value_heads': key_value_heads
        }
    
    def test_iter_smooth_ov_output_consistency(self, setup_test_environment):
        """测试 iter_smooth_impl_OV 的输出一致性
        
        验证：经过 iter_smooth_impl_OV 处理后，o_proj 的输出理论上应该与
        原始输出保持一致（考虑数学等价性）
        """
        env = setup_test_environment
        
        # 获取原始模块的副本用于对比
        o_proj_orig = nn.Linear(env['hidden_dim'], env['hidden_dim'])
        o_proj_orig.weight.data = env['subgraph'].o_proj.weight.data.clone()
        o_proj_orig.bias.data = env['subgraph'].o_proj.bias.data.clone()
        
        v_proj_orig = nn.Linear(env['hidden_dim'], env['hidden_dim'])
        v_proj_orig.weight.data = env['subgraph'].v_proj.weight.data.clone()
        v_proj_orig.bias.data = env['subgraph'].v_proj.bias.data.clone()
        
        # 计算原始输出
        with torch.no_grad():
            original_v_output = v_proj_orig(env['test_input'])
            original_o_output = o_proj_orig(original_v_output)
        
        # 执行迭代平滑
        iter_smooth_impl_OV(env['subgraph'], env['config'], env['context'])
        
        # 计算平滑后的输出
        with torch.no_grad():
            smoothed_v_output = env['subgraph'].v_proj(env['test_input'])
            smoothed_o_output = env['subgraph'].o_proj(smoothed_v_output)
        
        # 验证输出形状一致
        assert smoothed_o_output.shape == original_o_output.shape
        assert smoothed_v_output.shape == original_v_output.shape
        
        # 验证输出数值在合理范围内（由于数值精度差异，使用较大的容差）
        assert torch.allclose(smoothed_o_output, original_o_output, atol=1e-5, rtol=1e-5)

if __name__ == "__main__":
    pytest.main([__file__, "-v"]) 