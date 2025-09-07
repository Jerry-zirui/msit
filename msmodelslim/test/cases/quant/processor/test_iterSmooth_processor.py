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

from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn
from msmodelslim.core.QAL.qtypes import RMSNormBias
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.model.adapter_types import MappingConfig, AdapterConfig, FusionConfig
from msmodelslim.model.adapter_types import SubgraphInfo
from msmodelslim.quant.processor.anti_outlier.base import SubgraphProcessor, VirtualVModule
from msmodelslim.quant.processor.anti_outlier.iter_smooth import M4ProcessorConfig, M4Processor


class MockModel(nn.Module):
    """模拟模型类，基于get_adapter_config_for_subgraph中的模块名称构建"""

    def __init__(self):
        super().__init__()
        self.config = Mock()
        self.config.num_attention_heads = 8
        self.config.num_key_value_heads = 8
        self.config.num_hidden_layers = 2

        # 创建模型层结构
        self.layers = nn.ModuleList()
        for layer_idx in range(2):
            layer = MockLayer(layer_idx)
            self.layers.append(layer)

    def get_submodule(self, name):
        """模拟get_submodule方法，支持完整的模块路径"""
        # 解析模块路径
        parts = name.split('.')

        if parts[0] == 'model' and parts[1] == 'layers':
            layer_idx = int(parts[2])
            if layer_idx < len(self.layers):
                layer = self.layers[layer_idx]
                return layer.get_submodule('.'.join(parts[3:]))

        raise ValueError(f"Module {name} not found")

    def named_modules(self, memo=None, prefix=''):
        """模拟named_modules方法，返回所有模块的命名"""
        if memo is None:
            memo = set()

        # 添加自身
        if self not in memo:
            memo.add(self)
            yield prefix, self

            # 递归添加子模块，使用model.layers.{idx}的命名格式
            for layer_idx, layer in enumerate(self.layers):
                layer_prefix = f"model.layers.{layer_idx}"
                yield layer_prefix, layer

                # 添加input_layernorm
                yield f"{layer_prefix}.input_layernorm", layer.input_layernorm

                # 添加self_attn及其子模块
                yield f"{layer_prefix}.self_attn", layer.self_attn
                yield f"{layer_prefix}.self_attn.q_proj", layer.self_attn.q_proj
                yield f"{layer_prefix}.self_attn.k_proj", layer.self_attn.k_proj
                yield f"{layer_prefix}.self_attn.v_proj", layer.self_attn.v_proj
                yield f"{layer_prefix}.self_attn.o_proj", layer.self_attn.o_proj

                # 添加mlp及其子模块
                yield f"{layer_prefix}.mlp", layer.mlp
                yield f"{layer_prefix}.mlp.up_proj", layer.mlp.up_proj
                yield f"{layer_prefix}.mlp.down_proj", layer.mlp.down_proj


class MockLayer(nn.Module):
    """模拟单个Transformer层"""

    def __init__(self, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx

        # 输入层归一化
        self.input_layernorm = nn.LayerNorm(512)

        # 自注意力层
        self.self_attn = MockSelfAttention()

        # MLP层
        self.mlp = MockMLP()

    def get_submodule(self, name):
        """获取子模块"""
        if name == 'input_layernorm':
            return self.input_layernorm
        elif name == 'self_attn':
            return self.self_attn
        elif name == 'mlp':
            return self.mlp
        else:
            raise ValueError(f"Submodule {name} not found in layer {self.layer_idx}")


class MockSelfAttention(nn.Module):
    """模拟自注意力层"""

    def __init__(self):
        super().__init__()
        # QKV投影层
        self.q_proj = nn.Linear(512, 512)
        self.k_proj = nn.Linear(512, 512)
        self.v_proj = nn.Linear(512, 512)

        # 输出投影层
        self.o_proj = nn.Linear(512, 512)

    def get_submodule(self, name):
        """获取子模块"""
        if name == 'q_proj':
            return self.q_proj
        elif name == 'k_proj':
            return self.k_proj
        elif name == 'v_proj':
            return self.v_proj
        elif name == 'o_proj':
            return self.o_proj
        else:
            raise ValueError(f"Submodule {name} not found in self_attn")


class MockMLP(nn.Module):
    """模拟MLP层"""

    def __init__(self):
        super().__init__()
        # 上投影层
        self.up_proj = nn.Linear(512, 2048)

        # 下投影层
        self.down_proj = nn.Linear(2048, 512)

    def get_submodule(self, name):
        """获取子模块"""
        if name == 'up_proj':
            return self.up_proj
        elif name == 'down_proj':
            return self.down_proj
        else:
            raise ValueError(f"Submodule {name} not found in mlp")


class MockAdapter:
    """模拟适配器类"""

    def get_adapter_config_for_subgraph(self):
        adapter_config = []
        for layer_idx in range(2):
            # Norm-Linear融合的映射配置1：输入层归一化到QKV投影
            norm_linear_mapping_config1 = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",  # 第一个LayerNorm
                targets=[f"model.layers.{layer_idx}.self_attn.k_proj",
                         f"model.layers.{layer_idx}.self_attn.q_proj",
                         f"model.layers.{layer_idx}.self_attn.v_proj"]  # 注意力层的QKV投影
            )

            # OV融合的映射配置（QKV到输出投影）
            ov_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.v_proj",  # V投影层
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]  # 输出投影层
            )

            # Up-Down融合的映射配置
            up_down_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.mlp.up_proj",  # 上投影层
                targets=[f"model.layers.{layer_idx}.mlp.down_proj"]  # 下投影层
            )
            # ov融合配置
            ov_fusion_mapping_config = FusionConfig(
                fusion_type="qkv",
                num_attention_heads=8,
                num_key_value_heads=8
            )

            # 为当前layer添加4个配置
            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config1
                ),
                AdapterConfig(
                    subgraph_type="ov",
                    mapping=ov_mapping_config
                ),
                AdapterConfig(
                    subgraph_type="ov",
                    mapping=ov_mapping_config,
                    fusion=ov_fusion_mapping_config
                ),
                AdapterConfig(
                    subgraph_type="up-down",
                    mapping=up_down_mapping_config
                )
            ])
        return adapter_config


class TestM4ProcessorConfig:
    """测试M4ProcessorConfig配置类"""

    def test_default_config_creation(self):
        """测试默认配置创建"""
        config = M4ProcessorConfig()
        assert config.type == "iter_smooth"
        assert config.alpha == 0.9
        assert config.scale_min == 1e-5
        assert config.symmetric == False
        assert config.enable_subgraph_type == ["norm-linear", "linear-linear", "ov", "up-down"]
        assert config.include == []
        assert config.exclude == []
        assert config.subgraph_priority["up-down"] == 1
        assert config.subgraph_priority["ov"] == 2
        assert config.subgraph_priority["norm-linear"] == 3
        assert config.subgraph_priority["linear-linear"] == 4

    def test_custom_config_creation(self):
        """测试自定义配置创建"""
        config = M4ProcessorConfig(
            alpha=0.8,
            scale_min=1e-6,
            symmetric=True,
            enable_subgraph_type=["norm-linear", "ov"],
            include=["module1", "module2"],
            exclude=["module3"]
        )
        assert config.alpha == 0.8
        assert config.scale_min == 1e-6
        assert config.symmetric == True
        assert config.enable_subgraph_type == ["norm-linear", "ov"]
        assert config.include == ["module1", "module2"]
        assert config.exclude == ["module3"]


class TestM4Processor:
    """测试M4Processor处理器"""

    def setup_method(self):
        """每个测试方法前的设置"""
        self.model = MockModel()
        self.config = M4ProcessorConfig()
        self.adapter = MockAdapter()

        # Mock分布式环境
        with patch('torch.distributed.is_initialized', return_value=False):
            self.processor = M4Processor(self.model, self.config, self.adapter)

    def test_initialization(self):
        """测试初始化"""
        assert self.processor.config == self.config
        assert self.processor.act_stats == {}
        assert self.processor.dist_helper is None
        assert self.processor.hook_handles == {}
        assert hasattr(self.model, 'anti_method')

    def test_validate_parameters_valid(self):
        """测试参数验证 - 有效参数"""
        # 这应该不会抛出异常
        self.processor.validate_parameters()

    def test_validate_parameters_invalid_alpha(self):
        """测试参数验证 - 无效alpha"""
        self.config.alpha = -0.1
        with pytest.raises(ValueError, match="alpha 必须是大于0的数值"):
            self.processor.validate_parameters()

    def test_validate_parameters_invalid_alpha_type(self):
        """测试参数验证 - 无效alpha类型"""
        self.config.alpha = "invalid"
        with pytest.raises(ValueError, match="alpha 必须是大于0的数值"):
            self.processor.validate_parameters()

    def test_validate_parameters_invalid_scale_min(self):
        """测试参数验证 - 无效scale_min"""
        self.config.scale_min = -1e-6
        with pytest.raises(ValueError, match="scale_min 必须是大于0的数值"):
            self.processor.validate_parameters()

    def test_validate_parameters_invalid_symmetric(self):
        """测试参数验证 - 无效symmetric"""
        self.config.symmetric = "invalid"
        with pytest.raises(ValueError, match="symmetric 必须是布尔类型"):
            self.processor.validate_parameters()

    def test_validate_parameters_invalid_enable_subgraph_type(self):
        """测试参数验证 - 无效enable_subgraph_type"""
        self.config.enable_subgraph_type = "invalid"
        with pytest.raises(ValueError, match="enable_subgraph_type 必须是列表类型"):
            self.processor.validate_parameters()

    def test_validate_parameters_invalid_subgraph_type_element(self):
        """测试参数验证 - 无效子图类型元素"""
        self.config.enable_subgraph_type = ["invalid-type"]
        with pytest.raises(ValueError, match="enable_subgraph_type 中的元素必须在"):
            self.processor.validate_parameters()

    def test_validate_parameters_invalid_include(self):
        """测试参数验证 - 无效include"""
        self.config.include = "invalid"
        with pytest.raises(ValueError, match="include 必须是列表类型"):
            self.processor.validate_parameters()

    def test_validate_parameters_invalid_exclude(self):
        """测试参数验证 - 无效exclude"""
        self.config.exclude = "invalid"
        with pytest.raises(ValueError, match="exclude 必须是列表类型"):
            self.processor.validate_parameters()

    # ==================== 预处理相关测试用例 ====================
    @patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.SubgraphProcessor')
    @patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.GraphOpt')
    def test_preprocess_with_adapter_config(self, mock_graph_opt, mock_subgraph_processor):
        """测试预处理方法使用adapter配置获取子图信息"""
        # Mock子图处理器
        mock_processor_instance = Mock()
        mock_subgraph_processor.return_value = mock_processor_instance

        # 模拟adapter配置
        adapter_config = self.adapter.get_adapter_config_for_subgraph()
        assert len(adapter_config) == 8

        smooth_processor = SubgraphProcessor(model=self.model, adapter_config=adapter_config, m4_config=self.config)
        # 获取全量子图
        self.subgraph_info = smooth_processor.get_global_subgraph_info()
        # 根据配置过滤子图
        self.subgraph_info = smooth_processor.find_subgraphs_by_config(
            self.subgraph_info,
            self.config,
            "model.layers.0"
        )
        # 模拟基于adapter配置的子图信息
        adapter_based_subgraph_info = [
            SubgraphInfo(
                subgraph_type="norm-linear",
                name="model.layers.0.input_layernorm_norm-linear_subgraph",
                metadata={
                    'source_name': 'model.layers.0.input_layernorm',
                    'source_module': self.model.layers[0].input_layernorm,
                    'target_names': [
                        'model.layers.0.self_attn.k_proj',
                        'model.layers.0.self_attn.q_proj',
                        'model.layers.0.self_attn.v_proj'
                    ],
                    'target_modules': [self.model.layers[0].self_attn.q_proj, self.model.layers[0].self_attn.k_proj,
                                       self.model.layers[0].self_attn.v_proj]
                }
            ),
            SubgraphInfo(
                subgraph_type="ov",
                name="model.layers.0.self_attn.v_proj_ov_subgraph",
                metadata={
                    'source_name': 'model.layers.0.self_attn.v_proj',
                    'source_module': self.model.layers[0].self_attn.v_proj,
                    'target_names': [
                        'model.layers.0.self_attn.o_proj'
                    ],
                    'target_modules': [self.model.layers[0].self_attn.o_proj],
                    'fusion_type': "none",
                    'num_attention_heads': None,
                    'num_key_value_heads': None
                }
            ),
            SubgraphInfo(
                subgraph_type="ov",
                name="model.layers.0.self_attn.v_proj_ov_subgraph",
                metadata={
                    'source_name': 'model.layers.0.self_attn.v_proj',
                    'source_module': self.model.layers[0].self_attn.v_proj,
                    'target_names': [
                        'model.layers.0.self_attn.o_proj'
                    ],
                    'target_modules': [self.model.layers[0].self_attn.o_proj],
                    'fusion_type': "qkv",
                    'num_attention_heads': 8,
                    'num_key_value_heads': 8
                }
            ),
            SubgraphInfo(
                subgraph_type="up-down",
                name="model.layers.0.mlp.up_proj_up-down_subgraph",
                metadata={
                    'source_name': 'model.layers.0.mlp.up_proj',
                    'source_module': self.model.layers[0].mlp.up_proj,
                    'target_names': [
                        'model.layers.0.mlp.down_proj'
                    ],
                    'target_modules': [self.model.layers[0].mlp.down_proj]
                }
            )
        ]

        for i in range(min(len(self.subgraph_info), len(adapter_based_subgraph_info))):
            actual = self.subgraph_info[i]
            expected = adapter_based_subgraph_info[i]

            assert actual.name == expected.name

    def test_config_enable_subgraph_type(self):
        """测试配置中的enable_subgraph_type功能"""
        # 验证默认配置
        assert "norm-linear" in self.config.enable_subgraph_type
        assert "linear-linear" in self.config.enable_subgraph_type
        assert "ov" in self.config.enable_subgraph_type
        assert "up-down" in self.config.enable_subgraph_type

        # 创建自定义配置，只启用部分子图类型
        custom_config = M4ProcessorConfig(
            enable_subgraph_type=["norm-linear", "ov"]
        )

        assert "norm-linear" in custom_config.enable_subgraph_type
        assert "ov" in custom_config.enable_subgraph_type
        assert "linear-linear" not in custom_config.enable_subgraph_type
        assert "up-down" not in custom_config.enable_subgraph_type

    def test_config_include_exclude(self):
        """测试配置中的include和exclude功能"""
        # 验证默认配置
        assert self.config.include == []
        assert self.config.exclude == []

        # 创建自定义配置，包含include和exclude
        custom_config = M4ProcessorConfig(
            include=["model.layers.0", "model.layers.1"],
            exclude=["model.layers.2"]
        )

        assert "model.layers.0" in custom_config.include
        assert "model.layers.1" in custom_config.include
        assert "model.layers.2" in custom_config.exclude

    # ==================== 集成测试用例 ====================

    @patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.SubgraphProcessor')
    def test_integration_adapter_config_with_processor(self, mock_subgraph_processor):
        """测试adapter配置与processor的集成"""
        # Mock子图处理器
        mock_processor_instance = Mock()
        mock_subgraph_processor.return_value = mock_processor_instance

        # 获取adapter配置
        adapter_config = self.adapter.get_adapter_config_for_subgraph()

        # 模拟基于adapter配置的子图信息
        mock_subgraph_info = []
        for i, config in enumerate(adapter_config):
            mock_subgraph_info.append(Mock(
                subgraph_type=config.subgraph_type,
                name=f"{config.mapping.source}_{config.subgraph_type}_subgraph",
                metadata={
                    'source_name': config.mapping.source,
                    'target_names': config.mapping.targets,
                    'source_module': self.model.layers[0].input_layernorm,
                    'target_modules': [self.model.layers[0].self_attn.q_proj, self.model.layers[0].self_attn.k_proj,
                                       self.model.layers[0].self_attn.v_proj]
                }
            ))

        # 设置mock返回值
        mock_processor_instance.get_global_subgraph_info.return_value = mock_subgraph_info
        mock_processor_instance.find_subgraphs_by_config.return_value = mock_subgraph_info

        # 创建请求
        request = BatchProcessRequest(name="test_module", module=self.model.layers[0].self_attn.q_proj)

        # 调用预处理方法
        self.processor.preprocess(request)

        # 验证SubgraphProcessor被正确创建
        mock_subgraph_processor.assert_called_once_with(
            model=self.model,
            adapter_config=adapter_config,
            m4_config=self.config
        )

        # 验证子图信息被正确获取和设置
        assert self.processor.subgraph_info == mock_subgraph_info
        assert len(self.processor.subgraph_info) == len(adapter_config)

        # 验证每个子图的类型和元数据
        for i, subgraph in enumerate(self.processor.subgraph_info):
            expected_config = adapter_config[i]
            assert subgraph.subgraph_type == expected_config.subgraph_type
            assert subgraph.metadata['source_name'] == expected_config.mapping.source
            assert subgraph.metadata['target_names'] == expected_config.mapping.targets

    # ==================== QKV融合平滑相关测试用例 ====================

    @patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.get_logger')
    def test_apply_qkv_fusion_smooth_success(self, mock_logger):
        """测试应用QKV融合平滑 - 成功情况"""
        v_module = nn.Linear(10, 20)
        o_module = nn.Linear(20, 10)
        v_name = 'v_proj'
        o_name = 'o_proj'
        num_attention_heads = 8
        num_key_value_heads = 8

        with patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.VirtualVModule') as mock_virtual_v:
            mock_virtual_v_instance = Mock()
            mock_virtual_v.return_value = mock_virtual_v_instance

            with patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.OVSubgraph') as mock_ov_subgraph:
                mock_ov_subgraph_instance = Mock()
                mock_ov_subgraph.return_value = mock_ov_subgraph_instance

                with patch.object(self.processor, '_apply_smooth_to_subgraph') as mock_apply:
                    self.processor._apply_qkv_fusion_smooth(
                        v_module, o_module, v_name, o_name,
                        num_attention_heads, num_key_value_heads
                    )

                    # 验证VirtualVModule被创建
                    mock_virtual_v.assert_called_once_with(v_module, num_attention_heads, num_key_value_heads)

                    # 验证OVSubgraph被创建
                    mock_ov_subgraph.assert_called_once_with(
                        o_proj=o_module,
                        v_proj=mock_virtual_v_instance,
                        num_attention_heads=num_attention_heads,
                        key_value_heads=num_key_value_heads
                    )

                    # 验证平滑被应用
                    mock_apply.assert_called_once_with(mock_ov_subgraph_instance, [o_module])

                    # 验证权重被更新
                    mock_virtual_v_instance.update_qkv_weights.assert_called_once()

                    # 验证日志
                    mock_logger.return_value.debug.assert_called_with("成功应用QKV融合平滑: v_proj -> o_proj")

    # ==================== 标准OV平滑相关测试用例 ====================

    @patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.get_logger')
    def test_apply_standard_ov_smooth_success(self, mock_logger):
        """测试应用标准OV平滑 - 成功情况"""
        v_module = nn.Linear(10, 20)
        o_module = nn.Linear(20, 10)
        v_name = 'v_proj'
        o_name = 'o_proj'
        num_attention_heads = 8
        num_key_value_heads = 8

        with patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.OVSubgraph') as mock_ov_subgraph:
            mock_ov_subgraph_instance = Mock()
            mock_ov_subgraph.return_value = mock_ov_subgraph_instance

            with patch.object(self.processor, '_apply_smooth_to_subgraph') as mock_apply:
                self.processor._apply_standard_ov_smooth(
                    v_module, o_module, v_name, o_name,
                    num_attention_heads, num_key_value_heads
                )

                # 验证OVSubgraph被创建
                mock_ov_subgraph.assert_called_once_with(
                    o_proj=o_module,
                    v_proj=v_module,
                    num_attention_heads=num_attention_heads,
                    key_value_heads=num_key_value_heads
                )

                # 验证平滑被应用
                mock_apply.assert_called_once_with(mock_ov_subgraph_instance, [o_module])

                # 验证日志
                mock_logger.return_value.debug.assert_called_with("成功应用标准OV平滑: v_proj -> o_proj")

    # ==================== 其他子图类型平滑相关测试用例 ====================

    def test_apply_norm_linear_smooth_success(self):
        """测试应用Norm-Linear平滑 - 成功情况"""
        # 准备测试数据
        common_metadata = {
            'source_name': 'norm',
            'source_module': Mock(spec=RMSNormBias),  # 使用spec确保类型检查
            'target_modules': [nn.Linear(10, 20), nn.Linear(20, 10)],
            'target_names': ['linear1', 'linear2'],
            'fusion_flag': False,
            'num_attention_heads': 8,
            'num_key_value_heads': 8
        }

        with patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.NormLinearSubgraph') as mock_norm_linear:
            mock_norm_linear_instance = Mock()
            mock_norm_linear.return_value = mock_norm_linear_instance

            with patch.object(self.processor, '_apply_smooth_to_subgraph') as mock_apply:
                self.processor._apply_norm_linear_smooth(common_metadata)

                # 验证NormLinearSubgraph被创建
                mock_norm_linear.assert_called_once_with(
                    common_metadata['source_module'],
                    common_metadata['target_modules']
                )

                # 验证平滑被应用
                mock_apply.assert_called_once_with(mock_norm_linear_instance, common_metadata['target_modules'])

    def test_apply_linear_linear_smooth_success(self):
        """测试应用Linear-Linear平滑 - 成功情况"""
        # 准备测试数据
        common_metadata = {
            'source_name': 'linear1',
            'source_module': nn.Linear(10, 20),
            'target_modules': [nn.Linear(20, 10)],
            'target_names': ['linear2'],
            'fusion_flag': False,
            'num_attention_heads': 8,
            'num_key_value_heads': 8
        }

        with patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.LinearLinearSubgraph') as mock_linear_linear:
            mock_linear_linear_instance = Mock()
            mock_linear_linear.return_value = mock_linear_linear_instance

            with patch.object(self.processor, '_apply_smooth_to_subgraph') as mock_apply:
                self.processor._apply_linear_linear_smooth(common_metadata)

                # 验证LinearLinearSubgraph被创建
                mock_linear_linear.assert_called_once_with(
                    common_metadata['source_module'],
                    common_metadata['target_modules'][0]
                )

                # 验证平滑被应用
                mock_apply.assert_called_once_with(mock_linear_linear_instance, [common_metadata['target_modules'][0]])

    def test_apply_up_down_smooth_success(self):
        """测试应用Up-Down平滑 - 成功情况"""
        # 准备测试数据
        common_metadata = {
            'source_name': 'up_proj',
            'source_module': nn.Linear(10, 20),
            'target_modules': [nn.Linear(20, 10), nn.Linear(20, 10)],  # down和gate模块
            'target_names': ['down_proj', 'gate_proj'],
            'fusion_flag': False,
            'num_attention_heads': 8,
            'num_key_value_heads': 8
        }

        with patch('msmodelslim.quant.processor.anti_outlier.iter_smooth.UpDownSubgraph') as mock_up_down:
            mock_up_down_instance = Mock()
            mock_up_down.return_value = mock_up_down_instance

            with patch.object(self.processor, '_apply_smooth_to_subgraph') as mock_apply:
                self.processor._apply_up_down_smooth(common_metadata)

                # 验证UpDownSubgraph被创建
                mock_up_down.assert_called_once_with(
                    common_metadata['source_module'],
                    common_metadata['target_modules'][0],  # down模块
                    common_metadata['target_modules'][1]  # gate模块
                )

                # 验证平滑被应用
                mock_apply.assert_called_once_with(mock_up_down_instance, [common_metadata['target_modules'][0]])


class TestVirtualVModule:
    """测试VirtualVModule类，支持MHA、MQA和GQA三种注意力结构"""

    def setup_method(self):
        """每个测试方法前的设置"""
        self.batch_size = 2
        self.seq_len = 10
        self.hidden_size = 512
        self.head_dim = 64

    def _create_qkv_module(self, num_attention_heads: int, num_key_value_heads: int, has_bias: bool = True):
        """创建 QKV 融合模块"""
        # 计算输出维度
        q_size = num_attention_heads * self.head_dim
        k_size = num_key_value_heads * self.head_dim
        v_size = num_key_value_heads * self.head_dim
        total_size = q_size + k_size + v_size

        qkv_module = nn.Linear(self.hidden_size, total_size, bias=has_bias)

        # 初始化权重，使不同部分有明显区别
        with torch.no_grad():
            # Q 部分权重
            qkv_module.weight[:q_size] = 1.0
            # K 部分权重  
            qkv_module.weight[q_size:q_size + k_size] = 2.0
            # V 部分权重
            qkv_module.weight[q_size + k_size:] = 3.0

            if has_bias:
                # Q 部分偏置
                qkv_module.bias[:q_size] = 0.1
                # K 部分偏置
                qkv_module.bias[q_size:q_size + k_size] = 0.2
                # V 部分偏置
                qkv_module.bias[q_size + k_size:] = 0.3

        return qkv_module

    def test_mha_structure(self):
        """测试 MHA (Multi-Head Attention) 结构"""
        num_attention_heads = 8
        num_key_value_heads = 8  # 等于 num_attention_heads

        qkv_module = self._create_qkv_module(num_attention_heads, num_key_value_heads)
        virtual_v = VirtualVModule(qkv_module, num_attention_heads, num_key_value_heads)

        # 验证注意力类型
        assert virtual_v.attention_type == "MHA"
        # 验证 V 部分权重形状
        expected_v_size = num_attention_heads * self.head_dim  # 8 * 64 = 512
        assert virtual_v.v_weight.shape == (expected_v_size, self.hidden_size)

        # 验证 V 部分偏置形状
        assert virtual_v.v_bias.shape == (expected_v_size,)

        # 验证权重值
        assert torch.allclose(virtual_v.v_weight, torch.full_like(virtual_v.v_weight, 3.0))
        assert torch.allclose(virtual_v.v_bias, torch.full_like(virtual_v.v_bias, 0.3))

        # 测试前向传播
        x = torch.randn(self.batch_size, self.seq_len, self.hidden_size)
        output = virtual_v(x)
        assert output.shape == (self.batch_size, self.seq_len, expected_v_size)

    def test_mqa_structure(self):
        """测试 MQA (Multi-Query Attention) 结构"""
        num_attention_heads = 8
        num_key_value_heads = 1  # 只有 1 个 K/V 头

        qkv_module = self._create_qkv_module(num_attention_heads, num_key_value_heads)
        virtual_v = VirtualVModule(qkv_module, num_attention_heads, num_key_value_heads)

        # 验证注意力类型
        assert virtual_v.attention_type == "MQA"

        # 验证 V 部分权重形状
        expected_v_size = 1 * self.head_dim  # 1 * 64 = 64
        assert virtual_v.v_weight.shape == (expected_v_size, self.hidden_size)

        # 验证 V 部分偏置形状
        assert virtual_v.v_bias.shape == (expected_v_size,)

        # 验证权重值
        assert torch.allclose(virtual_v.v_weight, torch.full_like(virtual_v.v_weight, 3.0))
        assert torch.allclose(virtual_v.v_bias, torch.full_like(virtual_v.v_bias, 0.3))

        # 测试前向传播
        x = torch.randn(self.batch_size, self.seq_len, self.hidden_size)
        output = virtual_v(x)
        assert output.shape == (self.batch_size, self.seq_len, expected_v_size)

    def test_gqa_structure(self):
        """测试 GQA (Grouped-Query Attention) 结构"""
        num_attention_heads = 8
        num_key_value_heads = 4  # 介于 1 和 num_attention_heads 之间

        qkv_module = self._create_qkv_module(num_attention_heads, num_key_value_heads)
        virtual_v = VirtualVModule(qkv_module, num_attention_heads, num_key_value_heads)

        # 验证注意力类型
        assert virtual_v.attention_type == "GQA"

        # 验证 V 部分权重形状
        expected_v_size = num_key_value_heads * self.head_dim  # 4 * 64 = 256
        assert virtual_v.v_weight.shape == (expected_v_size, self.hidden_size)

        # 验证 V 部分偏置形状
        assert virtual_v.v_bias.shape == (expected_v_size,)

        # 验证权重值
        assert torch.allclose(virtual_v.v_weight, torch.full_like(virtual_v.v_weight, 3.0))
        assert torch.allclose(virtual_v.v_bias, torch.full_like(virtual_v.v_bias, 0.3))

        # 测试前向传播
        x = torch.randn(self.batch_size, self.seq_len, self.hidden_size)
        output = virtual_v(x)
        assert output.shape == (self.batch_size, self.seq_len, expected_v_size)

    def test_no_bias(self):
        """测试无偏置的情况"""
        num_attention_heads = 8
        num_key_value_heads = 8

        qkv_module = self._create_qkv_module(num_attention_heads, num_key_value_heads, has_bias=False)
        virtual_v = VirtualVModule(qkv_module, num_attention_heads, num_key_value_heads)

        # 验证偏置为 None
        assert virtual_v.v_bias is None

        # 测试前向传播（应该正常工作）
        x = torch.randn(self.batch_size, self.seq_len, self.hidden_size)
        output = virtual_v(x)
        expected_v_size = num_attention_heads * self.head_dim
        assert output.shape == (self.batch_size, self.seq_len, expected_v_size)

    def test_weight_update(self):
        """测试权重更新功能"""
        num_attention_heads = 8
        num_key_value_heads = 8

        qkv_module = self._create_qkv_module(num_attention_heads, num_key_value_heads)
        virtual_v = VirtualVModule(qkv_module, num_attention_heads, num_key_value_heads)

        # 保存原始权重
        original_v_weight = virtual_v.v_weight.clone()

        # 修改 V 部分权重
        new_v_weight = torch.full_like(virtual_v.v_weight, 5.0)
        with torch.no_grad():
            virtual_v.v_weight.copy_(new_v_weight)

        # 更新 QKV 模块
        virtual_v.update_qkv_weights()

        # 验证 QKV 模块中的 V 部分已被更新
        expected_v_size = num_attention_heads * self.head_dim
        q_size = num_attention_heads * self.head_dim
        k_size = num_key_value_heads * self.head_dim
        v_start = q_size + k_size
        v_end = v_start + expected_v_size

        updated_v_weight = qkv_module.weight[v_start:v_end]
        assert torch.allclose(updated_v_weight, new_v_weight)
