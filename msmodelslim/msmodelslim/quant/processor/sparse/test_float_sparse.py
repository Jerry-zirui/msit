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

"""
FloatSparseProcessor 测试文件

这个文件用于测试 FloatSparseProcessor 的基本功能。
"""

import torch
import torch.nn as nn
from unittest.mock import Mock

from msmodelslim.quant.processor.sparse.float_sparse import (
    FloatSparseProcessorConfig, 
    FloatSparseConfig, 
    ClipConfig,
    FloatSparseProcessor
)
from msmodelslim.core.base.protocol import BatchProcessRequest


class SimpleModel(nn.Module):
    """简单的测试模型"""
    
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=64):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        x = self.linear3(x)
        return x


def test_config_creation():
    """测试配置创建"""
    print("测试配置创建...")
    
    # 创建基础配置
    config = FloatSparseProcessorConfig(
        type="float_sparse",
        float_sparse_config=FloatSparseConfig(
            sparse_ratio=0.5,
            clip_config=ClipConfig(
                is_clip=True,
                keep_proportion=0.02,
                keep_bits=8
            )
        ),
        include=["linear1", "linear2"],
        exclude=["linear3"]
    )
    
    assert config.type == "float_sparse"
    assert config.float_sparse_config.sparse_ratio == 0.5
    assert config.float_sparse_config.clip_config.keep_bits == 8
    assert "linear1" in config.include
    assert "linear3" in config.exclude
    
    print("✓ 配置创建测试通过")


def test_processor_initialization():
    """测试处理器初始化"""
    print("测试处理器初始化...")
    
    model = SimpleModel()
    config = FloatSparseProcessorConfig(
        type="float_sparse",
        float_sparse_config=FloatSparseConfig(
            sparse_ratio=0.5,
            clip_config=ClipConfig(
                is_clip=True,
                keep_proportion=0.02,
                keep_bits=8
            )
        )
    )
    
    processor = FloatSparseProcessor(model, config)
    
    assert processor.model is model
    assert processor.config is config
    assert len(processor.admm_pruners) == 0
    assert len(processor.hook_handles) == 0
    assert len(processor.collected_data) == 0
    
    print("✓ 处理器初始化测试通过")


def test_hook_installation():
    """测试hook安装"""
    print("测试hook安装...")
    
    model = SimpleModel()
    config = FloatSparseProcessorConfig(
        type="float_sparse",
        float_sparse_config=FloatSparseConfig(
            sparse_ratio=0.5,
            clip_config=ClipConfig(
                is_clip=True,
                keep_proportion=0.02,
                keep_bits=8
            )
        ),
        include=["linear1", "linear2"],
        exclude=[]
    )
    
    processor = FloatSparseProcessor(model, config)
    
    # 创建模拟的BatchProcessRequest
    mock_request = Mock(spec=BatchProcessRequest)
    mock_request.name = "test_module"
    mock_request.module = model
    
    # 执行预处理
    processor.preprocess(mock_request)
    
    # 验证hook是否正确安装
    assert len(processor.hook_handles) == 2  # linear1 和 linear2
    assert len(processor.admm_pruners) == 2
    assert "test_module.linear1" in processor.hook_handles
    assert "test_module.linear2" in processor.hook_handles
    
    print("✓ Hook安装测试通过")


def test_process_method():
    """测试process方法"""
    print("测试process方法...")
    
    model = SimpleModel()
    config = FloatSparseProcessorConfig(
        type="float_sparse",
        float_sparse_config=FloatSparseConfig(
            sparse_ratio=0.5,
            clip_config=ClipConfig(
                is_clip=True,
                keep_proportion=0.02,
                keep_bits=8
            )
        ),
        include=["linear1", "linear2"],
        exclude=[]
    )
    
    processor = FloatSparseProcessor(model, config)
    
    # 创建模拟的BatchProcessRequest
    mock_request = Mock(spec=BatchProcessRequest)
    mock_request.name = "test_module"
    mock_request.module = model
    
    # 先执行预处理安装hook
    processor.preprocess(mock_request)
    
    # 执行process方法
    processor.process(mock_request)
    
    # 验证状态
    assert len(processor.hook_handles) == 2
    assert len(processor.admm_pruners) == 2
    
    print("✓ Process方法测试通过")


def test_cleanup():
    """测试资源清理"""
    print("测试资源清理...")
    
    model = SimpleModel()
    config = FloatSparseProcessorConfig(
        type="float_sparse",
        float_sparse_config=FloatSparseConfig(
            sparse_ratio=0.5,
            clip_config=ClipConfig(
                is_clip=True,
                keep_proportion=0.02,
                keep_bits=8
            )
        ),
        include=["linear1", "linear2"],
        exclude=[]
    )
    
    processor = FloatSparseProcessor(model, config)
    
    # 创建模拟的BatchProcessRequest
    mock_request = Mock(spec=BatchProcessRequest)
    mock_request.name = "test_module"
    mock_request.module = model
    
    # 执行预处理安装hook
    processor.preprocess(mock_request)
    
    # 验证hook已安装
    assert len(processor.hook_handles) == 2
    
    # 执行清理
    processor._cleanup()
    
    # 验证资源已清理
    assert len(processor.hook_handles) == 0
    assert len(processor.admm_pruners) == 0
    assert len(processor.collected_data) == 0
    
    print("✓ 资源清理测试通过")


def test_forward_pass_with_hooks():
    """测试带hook的前向传播"""
    print("测试带hook的前向传播...")
    
    model = SimpleModel()
    config = FloatSparseProcessorConfig(
        type="float_sparse",
        float_sparse_config=FloatSparseConfig(
            sparse_ratio=0.5,
            clip_config=ClipConfig(
                is_clip=True,
                keep_proportion=0.02,
                keep_bits=8
            )
        ),
        include=["linear1", "linear2"],
        exclude=[]
    )
    
    processor = FloatSparseProcessor(model, config)
    
    # 创建模拟的BatchProcessRequest
    mock_request = Mock(spec=BatchProcessRequest)
    mock_request.name = "test_module"
    mock_request.module = model
    
    # 执行预处理安装hook
    processor.preprocess(mock_request)
    
    # 创建测试输入
    x = torch.randn(2, 128)
    
    # 执行前向传播
    with torch.no_grad():
        output = model(x)
    
    # 验证输出形状
    assert output.shape == (2, 64)
    
    # 验证hook是否收集了数据
    assert "test_module.linear1" in processor.collected_data
    assert "test_module.linear2" in processor.collected_data
    
    # 验证ADMM稀疏器是否被更新
    assert processor.admm_pruners["test_module.linear1"].nsamples > 0
    assert processor.admm_pruners["test_module.linear2"].nsamples > 0
    
    print("✓ 前向传播测试通过")
    
    # 清理资源
    processor._cleanup()


def run_all_tests():
    """运行所有测试"""
    print("开始运行 FloatSparseProcessor 测试...\n")
    
    try:
        test_config_creation()
        test_processor_initialization()
        test_hook_installation()
        test_process_method()
        test_cleanup()
        test_forward_pass_with_hooks()
        
        print("\n🎉 所有测试通过！")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()
