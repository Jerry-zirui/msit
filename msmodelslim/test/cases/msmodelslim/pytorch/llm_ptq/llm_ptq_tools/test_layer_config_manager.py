# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import pytest

import torch

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import QuantConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.layer_config_manager import LayerConfigManager


class TestLayerConfigManager:

    @pytest.fixture
    def default_cfg(self):
        """提供一个默认的 QuantConfig"""
        return QuantConfig(w_bit=8, a_bit=8, mm_tensor=False)

    @pytest.fixture
    def layer_manager_class(self, default_cfg):
        """返回一个 LayerConfigManager 的实例，方便在测试用例中复用。"""
        cfg_store = {
            "default": default_cfg,
            "rollback": QuantConfig(w_bit=16, a_bit=16),
            "w8a8": QuantConfig(w_bit=8, a_bit=8),
            "w8a8_dynamic": QuantConfig(w_bit=8, a_bit=8, is_dynamic=True),
        }
        yield LayerConfigManager(cfg_store=cfg_store)

    def test_resolve_cfg_reference_exists(self, layer_manager_class):
        """测试: resolve_cfg_reference 若 key 存在则成功返回。"""
        cfg = layer_manager_class.resolve_cfg_reference("default", layer_manager_class.cfg_store)
        assert cfg is not None, "Should get a valid config for 'default'"

    def test_resolve_cfg_reference_not_exists(self, layer_manager_class):
        """测试: 若 key 不在 cfg_store, 应立即抛出 ValueError."""
        with pytest.raises(ValueError) as exc_info:
            layer_manager_class.resolve_cfg_reference("unknown_key", layer_manager_class.cfg_store)
        assert "not found in cfg_store" in str(exc_info.value)

    def test_build_layer_config_rollback(self, layer_manager_class):
        """
        测试: 当layer出现在rollback名单时，优先使用'rollback'配置
        """
        layer_manager_class.rollback_names = ["encoder.layer.0.attention.dense"]
        name = "encoder.layer.0.attention.dense"
        cfg = layer_manager_class.build_layer_config(name)
        assert cfg == layer_manager_class.cfg_store["rollback"], "Should use rollback config"

    def test_build_layer_config_mix_cfg_exact(self, layer_manager_class):
        """
        测试: mix_cfg中显式指定层名 -> 优先使用该映射
        """
        layer_manager_class.mix_cfg = {
            "encoder.layer.0.mlp.dense_h_to_4h": "w8a8_dynamic"
        }
        name = "encoder.layer.0.mlp.dense_h_to_4h"
        cfg = layer_manager_class.build_layer_config(name)
        assert cfg == layer_manager_class.cfg_store["w8a8_dynamic"]

    def test_build_layer_config_mix_cfg_wildcard(self, layer_manager_class):
        """
        测试: mix_cfg中通配符匹配 -> 使用对应映射
        """
        layer_manager_class.mix_cfg = {
            "*.mlp.*": "w8a8_dynamic"
        }
        name = "encoder.layer.3.mlp.dense_4h_to_h"
        cfg = layer_manager_class.build_layer_config(name)
        assert cfg == layer_manager_class.cfg_store["w8a8_dynamic"]

    def test_build_layer_config_mix_cfg_not_in_store(self, layer_manager_class):
        """
        测试: mix_cfg中映射到cfg_store里不存在的key, 调用 build_layer_config时应抛出ValueError
        """
        layer_manager_class.mix_cfg = {
            "decoder.layer.1.some_module": "some_unknown_key"
        }
        name = "decoder.layer.1.some_module"
        with pytest.raises(ValueError) as exc_info:
            _ = layer_manager_class.build_layer_config(name)
        assert "not found in cfg_store" in str(exc_info.value)

    def test_build_config_map(self, layer_manager_class):
        """
        测试: build_config_map能够遍历model中的nn.Linear层,
        并将其存到layer_cfg中 (此处用一个简单的Mock Model).
        """
        class MockLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = torch.nn.Linear(10, 20)
                self.linear2 = torch.nn.Linear(20, 30)
                self.norm = torch.nn.LayerNorm(20)  # not a linear

        mock_model = MockLinear()
        layer_manager_class.build_config_map(mock_model)
        # 只包含 linear1, linear2
        expected_keys = {"linear1", "linear2"}
        assert set(layer_manager_class.layer_cfg.keys()) == expected_keys
        for name in expected_keys:
            assert layer_manager_class.layer_cfg[name] == layer_manager_class.cfg_store["default"], \
                f"{name} should use default config"