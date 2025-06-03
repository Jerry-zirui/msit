# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch, MagicMock
import re

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_bridge_registry import (
    ModelMatcher,
    ConfigMatcher,
    ModuleNameMatcher,
    ClassNameMatcher,
    CompositeMatcher,
    ModelBridgeRegistry,
    model_bridge_registry,
    register_model_bridge,
    get_model_bridge
)
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.models.model_utils import ModelStructureBridge


class MockModelStructureBridge(ModelStructureBridge):
    """Mock bridge class for testing"""
    def __init__(self, model, config=None):
        super().__init__(model, config)
        
    def analyze_structure(self):
        pass


class AnotherMockBridge(ModelStructureBridge):
    """Another mock bridge class for testing"""
    def __init__(self, model, config=None):
        super().__init__(model, config)
        
    def analyze_structure(self):
        pass


class TestConfigMatcher:
    def test_init(self):
        config_patterns = {"model_type": "qwen", "architectures": ["QwenLMHeadModel"]}
        matcher = ConfigMatcher(config_patterns)
        
        assert matcher.config_patterns == config_patterns

    def test_match_with_valid_config_string_pattern(self):
        matcher = ConfigMatcher({"model_type": "qwen"})
        
        model = Mock()
        model.config = Mock()
        model.config.model_type = "qwen"
        
        result = matcher.match(model)
        
        assert result is True

    def test_match_with_valid_config_regex_pattern(self):
        matcher = ConfigMatcher({"model_type": r"^qwen\d*$"})
        
        model = Mock()
        model.config = Mock()
        model.config.model_type = "qwen2"
        
        result = matcher.match(model)
        
        assert result is True

    def test_match_with_valid_config_list_pattern(self):
        matcher = ConfigMatcher({"architectures": ["QwenLMHeadModel", "Qwen2LMHeadModel"]})
        
        model = Mock()
        model.config = Mock()
        model.config.architectures = "QwenLMHeadModel"
        
        result = matcher.match(model)
        
        assert result is True

    def test_match_with_no_config(self):
        matcher = ConfigMatcher({"model_type": "qwen"})
        
        model = Mock()
        del model.config  # Remove config attribute
        
        result = matcher.match(model)
        
        assert result is False

    def test_match_with_missing_attribute(self):
        matcher = ConfigMatcher({"model_type": "qwen"})
        
        model = Mock()
        model.config = Mock()
        # Don't set model_type attribute
        
        result = matcher.match(model)
        
        assert result is False

    def test_match_with_invalid_string_pattern(self):
        matcher = ConfigMatcher({"model_type": "llama"})
        
        model = Mock()
        model.config = Mock()
        model.config.model_type = "qwen"
        
        result = matcher.match(model)
        
        assert result is False

    def test_match_with_invalid_list_pattern(self):
        matcher = ConfigMatcher({"architectures": ["LlamaLMHeadModel"]})
        
        model = Mock()
        model.config = Mock()
        model.config.architectures = "QwenLMHeadModel"
        
        result = matcher.match(model)
        
        assert result is False

    def test_match_with_multiple_patterns_all_match(self):
        matcher = ConfigMatcher({
            "model_type": "qwen",
            "architectures": ["QwenLMHeadModel"]
        })
        
        model = Mock()
        model.config = Mock()
        model.config.model_type = "qwen"
        model.config.architectures = "QwenLMHeadModel"
        
        result = matcher.match(model)
        
        assert result is True

    def test_match_with_multiple_patterns_partial_match(self):
        matcher = ConfigMatcher({
            "model_type": "qwen",
            "architectures": ["LlamaLMHeadModel"]
        })
        
        model = Mock()
        model.config = Mock()
        model.config.model_type = "qwen"
        model.config.architectures = "QwenLMHeadModel"
        
        result = matcher.match(model)
        
        assert result is False


class TestModuleNameMatcher:
    def test_init_match_all_true(self):
        patterns = ["attention", "mlp"]
        matcher = ModuleNameMatcher(patterns, match_all=True)
        
        assert matcher.module_patterns == patterns
        assert matcher.match_all is True

    def test_init_match_all_false(self):
        patterns = ["attention", "mlp"]
        matcher = ModuleNameMatcher(patterns, match_all=False)
        
        assert matcher.module_patterns == patterns
        assert matcher.match_all is False

    def test_match_all_true_success(self):
        matcher = ModuleNameMatcher(["attention", "mlp"], match_all=True)
        
        model = Mock()
        model.named_modules.return_value = [
            ("layer.attention.query", Mock()),
            ("layer.mlp.gate", Mock()),
            ("layer.norm", Mock())
        ]
        
        result = matcher.match(model)
        
        assert result is True

    def test_match_all_true_failure(self):
        matcher = ModuleNameMatcher(["attention", "ffn"], match_all=True)
        
        model = Mock()
        model.named_modules.return_value = [
            ("layer.attention.query", Mock()),
            ("layer.mlp.gate", Mock()),
            ("layer.norm", Mock())
        ]
        
        result = matcher.match(model)
        
        assert result is False

    def test_match_all_false_success(self):
        matcher = ModuleNameMatcher(["attention", "ffn"], match_all=False)
        
        model = Mock()
        model.named_modules.return_value = [
            ("layer.attention.query", Mock()),
            ("layer.mlp.gate", Mock()),
            ("layer.norm", Mock())
        ]
        
        result = matcher.match(model)
        
        assert result is True

    def test_match_all_false_failure(self):
        matcher = ModuleNameMatcher(["ffn", "transformer"], match_all=False)
        
        model = Mock()
        model.named_modules.return_value = [
            ("layer.attention.query", Mock()),
            ("layer.mlp.gate", Mock()),
            ("layer.norm", Mock())
        ]
        
        result = matcher.match(model)
        
        assert result is False

    def test_match_with_regex_patterns(self):
        matcher = ModuleNameMatcher([r".*attention.*", r".*mlp.*"], match_all=True)
        
        model = Mock()
        model.named_modules.return_value = [
            ("layer.0.attention.query", Mock()),
            ("layer.0.mlp.gate", Mock()),
            ("layer.norm", Mock())
        ]
        
        result = matcher.match(model)
        
        assert result is True


class TestClassNameMatcher:
    def test_init(self):
        patterns = ["QwenLMHeadModel", "Qwen2LMHeadModel"]
        matcher = ClassNameMatcher(patterns)
        
        assert matcher.class_patterns == patterns

    def test_match_success(self):
        matcher = ClassNameMatcher(["QwenLMHeadModel", "Qwen2LMHeadModel"])
        
        model = Mock()
        model.__class__.__name__ = "QwenLMHeadModel"
        
        result = matcher.match(model)
        
        assert result is True

    def test_match_case_insensitive(self):
        matcher = ClassNameMatcher(["qwenlmheadmodel"])
        
        model = Mock()
        model.__class__.__name__ = "QwenLMHeadModel"
        
        result = matcher.match(model)
        
        assert result is True

    def test_match_failure(self):
        matcher = ClassNameMatcher(["LlamaLMHeadModel"])
        
        model = Mock()
        model.__class__.__name__ = "QwenLMHeadModel"
        
        result = matcher.match(model)
        
        assert result is False

    def test_match_with_regex_pattern(self):
        matcher = ClassNameMatcher([r"^Qwen.*Model$"])
        
        model = Mock()
        model.__class__.__name__ = "QwenLMHeadModel"
        
        result = matcher.match(model)
        
        assert result is True


class TestCompositeMatcher:
    def test_init_and_logic(self):
        matcher1 = Mock()
        matcher2 = Mock()
        composite = CompositeMatcher([matcher1, matcher2], logic="AND")
        
        assert composite.matchers == [matcher1, matcher2]
        assert composite.logic == "AND"

    def test_init_or_logic(self):
        matcher1 = Mock()
        matcher2 = Mock()
        composite = CompositeMatcher([matcher1, matcher2], logic="OR")
        
        assert composite.logic == "OR"

    def test_init_invalid_logic(self):
        matcher1 = Mock()
        matcher2 = Mock()
        
        with pytest.raises(ValueError, match="logic must be 'AND' or 'OR'"):
            CompositeMatcher([matcher1, matcher2], logic="XOR")

    def test_match_and_logic_all_true(self):
        matcher1 = Mock()
        matcher1.match.return_value = True
        matcher2 = Mock()
        matcher2.match.return_value = True
        
        composite = CompositeMatcher([matcher1, matcher2], logic="AND")
        model = Mock()
        
        result = composite.match(model)
        
        assert result is True
        matcher1.match.assert_called_once_with(model)
        matcher2.match.assert_called_once_with(model)

    def test_match_and_logic_partial_true(self):
        matcher1 = Mock()
        matcher1.match.return_value = True
        matcher2 = Mock()
        matcher2.match.return_value = False
        
        composite = CompositeMatcher([matcher1, matcher2], logic="AND")
        model = Mock()
        
        result = composite.match(model)
        
        assert result is False

    def test_match_or_logic_partial_true(self):
        matcher1 = Mock()
        matcher1.match.return_value = True
        matcher2 = Mock()
        matcher2.match.return_value = False
        
        composite = CompositeMatcher([matcher1, matcher2], logic="OR")
        model = Mock()
        
        result = composite.match(model)
        
        assert result is True

    def test_match_or_logic_all_false(self):
        matcher1 = Mock()
        matcher1.match.return_value = False
        matcher2 = Mock()
        matcher2.match.return_value = False
        
        composite = CompositeMatcher([matcher1, matcher2], logic="OR")
        model = Mock()
        
        result = composite.match(model)
        
        assert result is False

    def test_match_empty_matchers(self):
        composite = CompositeMatcher([], logic="AND")
        model = Mock()
        
        result = composite.match(model)
        
        assert result is False


class TestModelBridgeRegistry:
    def test_init(self):
        registry = ModelBridgeRegistry()
        
        assert registry._registry == []
        assert registry._priority_registry == []

    def test_register_valid_bridge(self):
        registry = ModelBridgeRegistry()
        matcher = Mock()
        
        registry.register(MockModelStructureBridge, matcher, priority=10)
        
        assert len(registry._priority_registry) == 1
        assert registry._priority_registry[0] == (10, matcher, MockModelStructureBridge)
        assert len(registry._registry) == 1
        assert registry._registry[0] == (matcher, MockModelStructureBridge)

    def test_register_invalid_bridge_class(self):
        registry = ModelBridgeRegistry()
        matcher = Mock()
        
        with pytest.raises(TypeError, match="bridge_class must be a subclass of ModelStructureBridge"):
            registry.register(str, matcher)

    def test_register_priority_ordering(self):
        registry = ModelBridgeRegistry()
        matcher1 = Mock()
        matcher2 = Mock()
        matcher3 = Mock()
        
        # Register with different priorities
        registry.register(MockModelStructureBridge, matcher1, priority=5)
        registry.register(AnotherMockBridge, matcher2, priority=10)
        registry.register(MockModelStructureBridge, matcher3, priority=1)
        
        # Check priority ordering (higher priority first)
        priorities = [entry[0] for entry in registry._priority_registry]
        assert priorities == [10, 5, 1]

    def test_register_by_config(self):
        registry = ModelBridgeRegistry()
        config_patterns = {"model_type": "qwen"}
        
        registry.register_by_config(MockModelStructureBridge, config_patterns, priority=5)
        
        assert len(registry._priority_registry) == 1
        priority, matcher, bridge_class = registry._priority_registry[0]
        assert priority == 5
        assert isinstance(matcher, ConfigMatcher)
        assert bridge_class == MockModelStructureBridge

    def test_register_by_class_name(self):
        registry = ModelBridgeRegistry()
        class_patterns = ["QwenLMHeadModel"]
        
        registry.register_by_class_name(MockModelStructureBridge, class_patterns, priority=3)
        
        assert len(registry._priority_registry) == 1
        priority, matcher, bridge_class = registry._priority_registry[0]
        assert priority == 3
        assert isinstance(matcher, ClassNameMatcher)
        assert bridge_class == MockModelStructureBridge

    def test_register_by_module_names(self):
        registry = ModelBridgeRegistry()
        module_patterns = ["attention", "mlp"]
        
        registry.register_by_module_names(MockModelStructureBridge, module_patterns, 
                                        match_all=True, priority=7)
        
        assert len(registry._priority_registry) == 1
        priority, matcher, bridge_class = registry._priority_registry[0]
        assert priority == 7
        assert isinstance(matcher, ModuleNameMatcher)
        assert bridge_class == MockModelStructureBridge

    def test_get_bridge_success(self):
        registry = ModelBridgeRegistry()
        matcher = Mock()
        matcher.match.return_value = True
        config = {"test": "config"}
        
        registry.register(MockModelStructureBridge, matcher, priority=10)
        
        model = Mock()
        bridge = registry.get_bridge(model, config)
        
        assert isinstance(bridge, MockModelStructureBridge)
        assert bridge.model == model
        assert bridge.config == config
        matcher.match.assert_called_once_with(model)

    def test_get_bridge_no_match(self):
        registry = ModelBridgeRegistry()
        matcher = Mock()
        matcher.match.return_value = False
        
        registry.register(MockModelStructureBridge, matcher)
        
        model = Mock()
        model.__class__.__name__ = "TestModel"
        
        with pytest.raises(ValueError, match="No matching bridge found for model TestModel"):
            registry.get_bridge(model)

    def test_get_bridge_priority_selection(self):
        registry = ModelBridgeRegistry()
        
        # Create matchers with different priorities
        low_priority_matcher = Mock()
        low_priority_matcher.match.return_value = True
        high_priority_matcher = Mock()
        high_priority_matcher.match.return_value = True
        
        # Register bridges with different priorities
        registry.register(MockModelStructureBridge, low_priority_matcher, priority=1)
        registry.register(AnotherMockBridge, high_priority_matcher, priority=10)
        
        model = Mock()
        bridge = registry.get_bridge(model)
        
        # Should get the higher priority bridge
        assert isinstance(bridge, AnotherMockBridge)
        high_priority_matcher.match.assert_called_once_with(model)

    def test_get_bridge_class_success(self):
        registry = ModelBridgeRegistry()
        matcher = Mock()
        matcher.match.return_value = True
        
        registry.register(MockModelStructureBridge, matcher)
        
        model = Mock()
        bridge_class = registry.get_bridge_class(model)
        
        assert bridge_class == MockModelStructureBridge
        matcher.match.assert_called_once_with(model)

    def test_get_bridge_class_no_match(self):
        registry = ModelBridgeRegistry()
        matcher = Mock()
        matcher.match.return_value = False
        
        registry.register(MockModelStructureBridge, matcher)
        
        model = Mock()
        bridge_class = registry.get_bridge_class(model)
        
        assert bridge_class is None

    def test_list_registered_bridges(self):
        registry = ModelBridgeRegistry()
        
        config_matcher = ConfigMatcher({"model_type": "qwen"})
        class_matcher = ClassNameMatcher(["QwenModel"])
        
        registry.register(MockModelStructureBridge, config_matcher, priority=10)
        registry.register(AnotherMockBridge, class_matcher, priority=5)
        
        bridges = registry.list_registered_bridges()
        
        assert len(bridges) == 2
        priority1, desc1, class1 = bridges[0]
        priority2, desc2, class2 = bridges[1]
        
        assert priority1 == 10
        assert "ConfigMatcher" in desc1
        assert class1 == MockModelStructureBridge
        
        assert priority2 == 5
        assert "ClassNameMatcher" in desc2
        assert class2 == AnotherMockBridge

    def test_clear(self):
        registry = ModelBridgeRegistry()
        matcher = Mock()
        
        registry.register(MockModelStructureBridge, matcher)
        assert len(registry._registry) == 1
        assert len(registry._priority_registry) == 1
        
        registry.clear()
        
        assert len(registry._registry) == 0
        assert len(registry._priority_registry) == 0


class TestConvenienceFunctions:
    def setUp(self):
        # Clear global registry before each test
        model_bridge_registry.clear()
    
    def test_register_model_bridge(self):
        self.setUp()
        matcher = Mock()
        
        register_model_bridge(MockModelStructureBridge, matcher, priority=5)
        
        assert len(model_bridge_registry._priority_registry) == 1
        priority, registered_matcher, bridge_class = model_bridge_registry._priority_registry[0]
        assert priority == 5
        assert registered_matcher == matcher
        assert bridge_class == MockModelStructureBridge

    def test_get_model_bridge(self):
        self.setUp()
        matcher = Mock()
        matcher.match.return_value = True
        config = {"test": "config"}
        
        register_model_bridge(MockModelStructureBridge, matcher)
        
        model = Mock()
        bridge = get_model_bridge(model, config)
        
        assert isinstance(bridge, MockModelStructureBridge)
        assert bridge.model == model
        assert bridge.config == config


class TestIntegrationScenarios:
    def setUp(self):
        # Clear global registry before each test
        model_bridge_registry.clear()

    def test_qwen_model_matching_scenario(self):
        """测试类似Qwen模型的完整匹配场景"""
        self.setUp()
        
        # Create a mock Qwen-like model
        model = Mock()
        model.__class__.__name__ = "QwenLMHeadModel"
        model.config = Mock()
        model.config.model_type = "qwen2"
        model.config.architectures = "Qwen2LMHeadModel"
        model.named_modules.return_value = [
            ("model.layers.0.input_layernorm", Mock()),
            ("model.layers.0.self_attn.q_proj", Mock()),
            ("model.layers.0.self_attn.k_proj", Mock()),
            ("model.layers.0.mlp.gate_proj", Mock()),
            ("model.layers.0.mlp.down_proj", Mock())
        ]
        
        # Create composite matcher similar to QwenStructureBridge
        config_matcher = ConfigMatcher({
            "model_type": r"^qwen\d*$",
            "architectures": ["Qwen2LMHeadModel", "QwenLMHeadModel"]
        })
        
        module_matcher = ModuleNameMatcher([
            "input_layernorm",
            "self_attn.q_proj",
            "mlp.gate_proj"
        ], match_all=True)
        
        composite_matcher = CompositeMatcher([config_matcher, module_matcher], logic="OR")
        
        # Register the bridge
        register_model_bridge(MockModelStructureBridge, composite_matcher, priority=100)
        
        # Test bridge retrieval
        bridge = get_model_bridge(model)
        
        assert isinstance(bridge, MockModelStructureBridge)
        assert bridge.model == model

    def test_multiple_bridge_priority_scenario(self):
        """测试多个bridge优先级选择场景"""
        self.setUp()
        
        model = Mock()
        model.__class__.__name__ = "TestModel"
        
        # Create matchers with different priorities
        general_matcher = ClassNameMatcher(["TestModel"])
        specific_matcher = ClassNameMatcher(["TestModel"])
        
        # Register bridges with different priorities
        register_model_bridge(MockModelStructureBridge, general_matcher, priority=1)
        register_model_bridge(AnotherMockBridge, specific_matcher, priority=10)
        
        # Should get the higher priority bridge
        bridge = get_model_bridge(model)
        assert isinstance(bridge, AnotherMockBridge)

    def test_no_matching_bridge_scenario(self):
        """测试没有匹配bridge的场景"""
        self.setUp()
        
        model = Mock()
        model.__class__.__name__ = "UnknownModel"
        
        # Register a bridge that won't match
        matcher = ClassNameMatcher(["KnownModel"])
        register_model_bridge(MockModelStructureBridge, matcher)
        
        with pytest.raises(ValueError, match="No matching bridge found for model UnknownModel"):
            get_model_bridge(model)

    def test_config_and_module_matching_combination(self):
        """测试配置和模块名称匹配的组合场景"""
        self.setUp()
        
        model = Mock()
        model.config = Mock()
        model.config.model_type = "test_model"
        model.named_modules.return_value = [
            ("encoder.layer.attention", Mock()),
            ("decoder.layer.ffn", Mock())
        ]
        
        # Create a composite matcher requiring both config and module patterns
        config_matcher = ConfigMatcher({"model_type": "test_model"})
        module_matcher = ModuleNameMatcher(["attention", "ffn"], match_all=True)
        
        composite_matcher = CompositeMatcher([config_matcher, module_matcher], logic="AND")
        
        register_model_bridge(MockModelStructureBridge, composite_matcher)
        
        bridge = get_model_bridge(model)
        assert isinstance(bridge, MockModelStructureBridge)

    def test_registry_management_scenario(self):
        """测试注册表管理场景"""
        self.setUp()
        
        # Register multiple bridges
        matcher1 = ClassNameMatcher(["Model1"])
        matcher2 = ClassNameMatcher(["Model2"])
        matcher3 = ClassNameMatcher(["Model3"])
        
        register_model_bridge(MockModelStructureBridge, matcher1, priority=5)
        register_model_bridge(AnotherMockBridge, matcher2, priority=10)
        register_model_bridge(MockModelStructureBridge, matcher3, priority=1)
        
        # List bridges and verify ordering
        bridges = model_bridge_registry.list_registered_bridges()
        assert len(bridges) == 3
        
        # Verify priority ordering
        priorities = [bridge[0] for bridge in bridges]
        assert priorities == [10, 5, 1]
        
        # Clear registry
        model_bridge_registry.clear()
        assert len(model_bridge_registry._registry) == 0
        assert len(model_bridge_registry._priority_registry) == 0 