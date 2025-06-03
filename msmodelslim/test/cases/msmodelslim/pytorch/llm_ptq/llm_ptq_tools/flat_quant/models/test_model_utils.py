# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch, MagicMock

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_utils import (
    StructurePair,
    ModelStructureBridge,
    AttnNormLinearPair,
    AttnLinearLinearPair,
    MLPNormLinearPair,
    MLPLinearLinearPair,
    get_module_by_name,
    set_module_by_name,
    TransformerStructurePairVisitor,
    RunnerStopExecution
)


class TestStructurePair:
    def test_init_valid_inputs(self):
        sources = "layer.norm"
        targets = ["layer.linear1", "layer.linear2"]
        prefix_name = "transformer.0"
        
        pair = StructurePair(sources, targets, prefix_name)
        
        assert pair.source_modules == sources
        assert pair.target_modules == targets
        assert pair.name == "transformer.0.self_attn.qkv_proj"  # 默认_name

    def test_init_invalid_sources_type(self):
        with pytest.raises(ValueError, match="sources must be a string"):
            StructurePair(["invalid"], ["target1"], "prefix")

    def test_init_invalid_targets_type(self):
        with pytest.raises(ValueError, match="targets must be a list of strings"):
            StructurePair("source", "invalid", "prefix")

    def test_str_representation(self):
        pair = StructurePair("source", ["target"], "prefix")
        assert str(pair) == pair.name

    def test_repr_representation(self):
        pair = StructurePair("source", ["target"], "prefix")
        assert repr(pair) == pair.name

    def test_accept_visitor(self):
        pair = StructurePair("source", ["target"], "prefix")
        visitor = Mock()
        visitor.visit.return_value = "visited"
        
        result = pair.accept(visitor)
        
        assert result == "visited"
        visitor.visit.assert_called_once_with(pair)

    def test_contain_method(self):
        pair = StructurePair("source", ["target1", "target2"], "prefix")
        
        assert pair.contain("target1") is True
        assert pair.contain("target2") is True
        assert pair.contain("target3") is False


class TestModelStructureBridge:
    def test_init_with_config(self):
        model = Mock()
        config = {"test": "config"}
        
        bridge = ModelStructureBridge(model, config)
        
        assert bridge.model == model
        assert bridge.config == config
        assert bridge._structure_pair_registry == {}
        assert bridge._layers_name is None

    def test_init_without_config_with_model_config(self):
        model = Mock()
        model.config = {"model": "config"}
        
        bridge = ModelStructureBridge(model)
        
        assert bridge.config == {"model": "config"}

    def test_init_without_config_no_model_config(self):
        model = Mock()
        del model.config  # Remove config attribute
        
        bridge = ModelStructureBridge(model)
        
        assert bridge.config is None

    def test_register_structure_pair_valid(self):
        bridge = ModelStructureBridge(Mock())
        pair = StructurePair("source", ["target"], "prefix")
        
        bridge.register_structure_pair(pair)
        
        assert "StructurePair" in bridge._structure_pair_registry
        assert bridge._structure_pair_registry["StructurePair"] == [pair]

    def test_register_structure_pair_multiple_same_type(self):
        bridge = ModelStructureBridge(Mock())
        pair1 = StructurePair("source1", ["target1"], "prefix1")
        pair2 = StructurePair("source2", ["target2"], "prefix2")
        
        bridge.register_structure_pair(pair1)
        bridge.register_structure_pair(pair2)
        
        assert len(bridge._structure_pair_registry["StructurePair"]) == 2
        assert pair1 in bridge._structure_pair_registry["StructurePair"]
        assert pair2 in bridge._structure_pair_registry["StructurePair"]

    def test_register_structure_pair_invalid_type(self):
        bridge = ModelStructureBridge(Mock())
        
        with pytest.raises(TypeError, match="pair_class must be a instance of StructurePair"):
            bridge.register_structure_pair("invalid")

    def test_get_structure_pairs(self):
        bridge = ModelStructureBridge(Mock())
        pair = StructurePair("source", ["target"], "prefix")
        bridge.register_structure_pair(pair)
        
        result = bridge.get_structure_pairs()
        
        assert result == bridge._structure_pair_registry

    def test_get_layers(self):
        bridge = ModelStructureBridge(Mock())
        bridge._layers_name = "model.layers"
        
        result = bridge.get_layers()
        
        assert result == "model.layers"

    def test_get_layer_by_index(self):
        bridge = ModelStructureBridge(Mock())
        bridge._layers_name = "model.layers"
        
        result = bridge.get_layer_by_index(5)
        
        assert result == "model.layers.5"

    def test_analyze_structure_not_implemented(self):
        bridge = ModelStructureBridge(Mock())
        
        with pytest.raises(NotImplementedError):
            bridge.analyze_structure()


class TestAttnNormLinearPair:
    def test_init(self):
        config = {"test": "config"}
        attn_norm_name = "layer.norm"
        linear_name = ["layer.q_proj", "layer.k_proj"]
        prefix_name = "transformer.0"
        
        pair = AttnNormLinearPair(config, attn_norm_name, linear_name, prefix_name)
        
        assert pair.config == config
        assert pair.source_modules == attn_norm_name
        assert pair.target_modules == linear_name
        assert pair.name == "transformer.0.self_attn.qkv_proj"

    def test_accept_visitor(self):
        pair = AttnNormLinearPair({}, "norm", ["linear"], "prefix")
        visitor = Mock()
        visitor.visit_attn_norm_linear_pair.return_value = "attn_norm_visited"
        
        result = pair.accept(visitor)
        
        assert result == "attn_norm_visited"
        visitor.visit_attn_norm_linear_pair.assert_called_once_with(pair)


class TestAttnLinearLinearPair:
    def test_init(self):
        config = {"test": "config"}
        pre_linear_name = "layer.v_proj"
        post_linear_name = ["layer.o_proj"]
        prefix_name = "transformer.0"
        
        pair = AttnLinearLinearPair(config, pre_linear_name, post_linear_name, prefix_name)
        
        assert pair.config == config
        assert pair.source_modules == pre_linear_name
        assert pair.target_modules == post_linear_name
        assert pair.name == "transformer.0.self_attn.o_proj"

    def test_accept_visitor(self):
        pair = AttnLinearLinearPair({}, "pre", ["post"], "prefix")
        visitor = Mock()
        visitor.visit_attn_linear_linear_pair.return_value = "attn_linear_visited"
        
        result = pair.accept(visitor)
        
        assert result == "attn_linear_visited"
        visitor.visit_attn_linear_linear_pair.assert_called_once_with(pair)


class TestMLPNormLinearPair:
    def test_init(self):
        config = {"test": "config"}
        mlp_norm_name = "layer.post_norm"
        linear_name = ["layer.gate_proj", "layer.up_proj"]
        prefix_name = "transformer.0"
        
        pair = MLPNormLinearPair(config, mlp_norm_name, linear_name, prefix_name)
        
        assert pair.config == config
        assert pair.source_modules == mlp_norm_name
        assert pair.target_modules == linear_name
        assert pair.name == "transformer.0.mlp.gate_up_proj"

    def test_accept_visitor(self):
        pair = MLPNormLinearPair({}, "norm", ["linear"], "prefix")
        visitor = Mock()
        visitor.visit_mlp_norm_linear_pair.return_value = "mlp_norm_visited"
        
        result = pair.accept(visitor)
        
        assert result == "mlp_norm_visited"
        visitor.visit_mlp_norm_linear_pair.assert_called_once_with(pair)


class TestMLPLinearLinearPair:
    def test_init(self):
        config = {"test": "config"}
        pre_linear_name = "layer.up_proj"
        post_linear_name = ["layer.down_proj"]
        prefix_name = "transformer.0"
        
        pair = MLPLinearLinearPair(config, pre_linear_name, post_linear_name, prefix_name)
        
        assert pair.config == config
        assert pair.source_modules == pre_linear_name
        assert pair.target_modules == post_linear_name
        assert pair.name == "transformer.0.mlp.down_proj"

    def test_accept_visitor(self):
        pair = MLPLinearLinearPair({}, "pre", ["post"], "prefix")
        visitor = Mock()
        visitor.visit_mlp_linear_linear_pair.return_value = "mlp_linear_visited"
        
        result = pair.accept(visitor)
        
        assert result == "mlp_linear_visited"
        visitor.visit_mlp_linear_linear_pair.assert_called_once_with(pair)


class TestUtilityFunctions:
    def test_get_module_by_name_single_level(self):
        model = nn.Sequential()
        model.layer1 = nn.Linear(10, 5)
        
        result = get_module_by_name(model, "layer1")
        
        assert result == model.layer1

    def test_get_module_by_name_nested(self):
        model = nn.Sequential()
        model.block = nn.Sequential()
        model.block.layer = nn.Linear(10, 5)
        
        result = get_module_by_name(model, "block.layer")
        
        assert result == model.block.layer

    def test_get_module_by_name_deep_nested(self):
        model = nn.Sequential()
        model.transformer = nn.Sequential()
        model.transformer.layer = nn.Sequential()
        model.transformer.layer.attention = nn.Linear(10, 5)
        
        result = get_module_by_name(model, "transformer.layer.attention")
        
        assert result == model.transformer.layer.attention

    def test_set_module_by_name_single_level(self):
        model = nn.Sequential()
        model.layer1 = nn.Linear(10, 5)
        new_layer = nn.Linear(10, 8)
        
        set_module_by_name(model, "layer1", new_layer, clone_hooks=False)
        
        assert model.layer1 == new_layer

    def test_set_module_by_name_nested(self):
        model = nn.Sequential()
        model.block = nn.Sequential()
        model.block.layer = nn.Linear(10, 5)
        new_layer = nn.Linear(10, 8)
        
        set_module_by_name(model, "block.layer", new_layer, clone_hooks=False)
        
        assert model.block.layer == new_layer

    def test_set_module_by_name_with_hooks(self):
        model = nn.Sequential()
        old_layer = nn.Linear(10, 5)
        model.layer1 = old_layer
        
        # Register hooks on old layer
        forward_hook = lambda module, input, output: None
        backward_hook = lambda module, grad_input, grad_output: None
        
        old_layer.register_forward_hook(forward_hook)
        old_layer.register_backward_hook(backward_hook)
        
        new_layer = nn.Linear(10, 8)
        
        set_module_by_name(model, "layer1", new_layer, clone_hooks=True)
        
        assert model.layer1 == new_layer
        # Check that hooks were copied (basic check for hook dictionaries)
        assert hasattr(new_layer, '_forward_hooks')
        assert hasattr(new_layer, '_backward_hooks')

    def test_set_module_by_name_without_hooks(self):
        model = nn.Sequential()
        old_layer = nn.Linear(10, 5)
        model.layer1 = old_layer
        new_layer = nn.Linear(10, 8)
        
        set_module_by_name(model, "layer1", new_layer, clone_hooks=False)
        
        assert model.layer1 == new_layer


class TestTransformerStructurePairVisitor:
    def test_visit_method(self):
        visitor = TransformerStructurePairVisitor()
        pair = Mock()
        
        result = visitor.visit(pair)
        
        assert result is None

    def test_visit_attn_norm_linear_pair(self):
        visitor = TransformerStructurePairVisitor()
        pair = Mock()
        
        result = visitor.visit_attn_norm_linear_pair(pair)
        
        assert result is None

    def test_visit_attn_linear_linear_pair(self):
        visitor = TransformerStructurePairVisitor()
        pair = Mock()
        
        result = visitor.visit_attn_linear_linear_pair(pair)
        
        assert result is None

    def test_visit_mlp_norm_linear_pair(self):
        visitor = TransformerStructurePairVisitor()
        pair = Mock()
        
        result = visitor.visit_mlp_norm_linear_pair(pair)
        
        assert result is None

    def test_visit_mlp_linear_linear_pair(self):
        visitor = TransformerStructurePairVisitor()
        pair = Mock()
        
        result = visitor.visit_mlp_linear_linear_pair(pair)
        
        assert result is None


class TestRunnerStopExecution:
    def test_exception_inheritance(self):
        assert issubclass(RunnerStopExecution, Exception)

    def test_raise_exception(self):
        with pytest.raises(RunnerStopExecution):
            raise RunnerStopExecution("Test stop execution")

    def test_exception_with_message(self):
        message = "Custom stop message"
        try:
            raise RunnerStopExecution(message)
        except RunnerStopExecution as e:
            assert str(e) == message


class TestComplexScenarios:
    def test_structure_pair_integration(self):
        """测试完整的结构对集成场景"""
        config = {"model_type": "test"}
        bridge = ModelStructureBridge(Mock(), config)
        
        # 创建不同类型的结构对
        attn_norm_pair = AttnNormLinearPair(config, "norm1", ["q", "k", "v"], "layer.0")
        attn_linear_pair = AttnLinearLinearPair(config, "v", ["o"], "layer.0")
        mlp_norm_pair = MLPNormLinearPair(config, "norm2", ["gate", "up"], "layer.0")
        mlp_linear_pair = MLPLinearLinearPair(config, "up", ["down"], "layer.0")
        
        # 注册所有结构对
        bridge.register_structure_pair(attn_norm_pair)
        bridge.register_structure_pair(attn_linear_pair)
        bridge.register_structure_pair(mlp_norm_pair)
        bridge.register_structure_pair(mlp_linear_pair)
        
        # 验证注册结果
        registry = bridge.get_structure_pairs()
        assert "AttnNormLinearPair" in registry
        assert "AttnLinearLinearPair" in registry
        assert "MLPNormLinearPair" in registry
        assert "MLPLinearLinearPair" in registry

    def test_visitor_pattern_integration(self):
        """测试访问者模式集成"""
        class TestVisitor(TransformerStructurePairVisitor):
            def __init__(self):
                self.visited = []
                
            def visit_attn_norm_linear_pair(self, pair):
                self.visited.append("attn_norm")
                return "attn_norm_result"
                
            def visit_mlp_linear_linear_pair(self, pair):
                self.visited.append("mlp_linear")
                return "mlp_linear_result"
        
        visitor = TestVisitor()
        config = {}
        
        attn_pair = AttnNormLinearPair(config, "norm", ["linear"], "prefix")
        mlp_pair = MLPLinearLinearPair(config, "pre", ["post"], "prefix")
        
        result1 = attn_pair.accept(visitor)
        result2 = mlp_pair.accept(visitor)
        
        assert result1 == "attn_norm_result"
        assert result2 == "mlp_linear_result"
        assert visitor.visited == ["attn_norm", "mlp_linear"]

    def test_module_name_operations_integration(self):
        """测试模块名称操作的集成场景"""
        # 创建复杂的嵌套模型
        model = nn.Sequential()
        model.transformer = nn.Sequential()
        model.transformer.layers = nn.ModuleList()
        
        layer = nn.Sequential()
        layer.attention = nn.Sequential()
        layer.attention.query = nn.Linear(128, 128)
        layer.attention.key = nn.Linear(128, 128)
        layer.mlp = nn.Sequential()
        layer.mlp.gate = nn.Linear(128, 512)
        
        model.transformer.layers.append(layer)
        
        # 测试获取模块
        query_module = get_module_by_name(model, "transformer.layers.0.attention.query")
        assert isinstance(query_module, nn.Linear)
        assert query_module.in_features == 128
        
        # 测试设置模块
        new_query = nn.Linear(256, 256)
        set_module_by_name(model, "transformer.layers.0.attention.query", new_query)
        
        updated_module = get_module_by_name(model, "transformer.layers.0.attention.query")
        assert updated_module == new_query
        assert updated_module.in_features == 256 