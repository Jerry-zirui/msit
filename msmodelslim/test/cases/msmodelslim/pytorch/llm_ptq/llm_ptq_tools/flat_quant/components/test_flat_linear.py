# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.components.flat_linear import (
    ForwardMode,
    FakeQuantizedLinearConfig,
    FakeQuantizedLinear,
    FlatQuantizedLinear,
    FlatNormWrapper
)


class TestForwardMode:
    def test_forward_mode_enum_values(self):
        assert ForwardMode.ORG.value == "org"
        assert ForwardMode.CALIB.value == "calib"
        assert ForwardMode.EVAL.value == "eval"


class TestFakeQuantizedLinearConfig:
    def test_init_with_default_values(self):
        config = FakeQuantizedLinearConfig()
        
        assert config.w_bits == 16
        assert config.a_bits == 16
        assert config.w_asym is False
        assert config.a_asym is False
        assert config.lwc is False
        assert config.lac is False
        assert config.a_groupsize == -1
        assert config.a_per_tensor is False

    def test_init_with_custom_values(self):
        config = FakeQuantizedLinearConfig(
            w_bits=8,
            a_bits=8,
            w_asym=True,
            a_asym=True,
            lwc=True,
            lac=True,
            a_groupsize=128,
            a_per_tensor=True
        )
        
        assert config.w_bits == 8
        assert config.a_bits == 8
        assert config.w_asym is True
        assert config.a_asym is True
        assert config.lwc is True
        assert config.lac is True
        assert config.a_groupsize == 128
        assert config.a_per_tensor is True


class TestFakeQuantizedLinear:
    @pytest.fixture
    def linear_layer(self):
        return nn.Linear(10, 5)

    @pytest.fixture
    def linear_layer_with_bias(self):
        layer = nn.Linear(10, 5)
        layer.bias = nn.Parameter(torch.randn(5))
        return layer

    @pytest.fixture
    def linear_layer_no_bias(self):
        return nn.Linear(10, 5, bias=False)

    @pytest.fixture
    def config(self):
        return FakeQuantizedLinearConfig(w_bits=8, a_bits=8)

    def test_init_with_bias(self, config, linear_layer_with_bias):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer_with_bias)
        
        assert fake_quant_linear.config == config
        assert torch.equal(fake_quant_linear.weight, linear_layer_with_bias.weight)
        assert torch.equal(fake_quant_linear.bias, linear_layer_with_bias.bias)
        assert fake_quant_linear._mode == ForwardMode.ORG

    def test_init_without_bias(self, config, linear_layer_no_bias):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer_no_bias)
        
        assert fake_quant_linear.bias is None

    def test_extra_repr(self, config, linear_layer):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        repr_str = fake_quant_linear.extra_repr()
        
        assert "weight shape: (5, 10)" in repr_str
        assert "bias=True" in repr_str

    def test_extra_repr_no_bias(self, config, linear_layer_no_bias):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer_no_bias)
        repr_str = fake_quant_linear.extra_repr()
        
        assert "bias=False" in repr_str

    def test_set_act_clip_factor_with_lac_enabled(self, linear_layer):
        config = FakeQuantizedLinearConfig(lac=True)
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        
        fake_quant_linear.set_act_clip_factor(0.8)
        assert fake_quant_linear.act_quantizer.clip_factor == 0.8

    def test_set_act_clip_factor_with_lac_disabled(self, linear_layer):
        config = FakeQuantizedLinearConfig(lac=False)
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        
        # Should not raise error even if lac is disabled
        fake_quant_linear.set_act_clip_factor(0.8)

    def test_to_org_mode(self, config, linear_layer):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        fake_quant_linear.to_org_mode()
        
        assert fake_quant_linear._mode == ForwardMode.ORG

    def test_to_calib_mode(self, config, linear_layer):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        fake_quant_linear.to_calib_mode()
        
        assert fake_quant_linear._mode == ForwardMode.CALIB

    def test_to_eval_mode(self, config, linear_layer):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        fake_quant_linear.to_eval_mode()
        
        assert fake_quant_linear._mode == ForwardMode.EVAL

    def test_forward_org_mode(self, config, linear_layer):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        fake_quant_linear.to_org_mode()
        
        input_tensor = torch.randn(3, 10)
        output = fake_quant_linear(input_tensor)
        
        assert output.shape == (3, 5)

    def test_forward_calib_mode(self, config, linear_layer):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        fake_quant_linear.to_calib_mode()
        
        input_tensor = torch.randn(3, 10)
        output = fake_quant_linear(input_tensor)
        
        assert output.shape == (3, 5)

    def test_forward_eval_mode(self, config, linear_layer):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        fake_quant_linear.to_eval_mode()
        
        input_tensor = torch.randn(3, 10)
        output = fake_quant_linear(input_tensor)
        
        assert output.shape == (3, 5)

    def test_fake_quant_weight(self, config, linear_layer):
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        original_weight = fake_quant_linear.weight.data.clone()
        
        fake_quant_linear.fake_quant_weight()
        
        # Weight should be modified after fake quantization
        assert not torch.equal(fake_quant_linear.weight.data, original_weight)


class TestFlatQuantizedLinear:
    @pytest.fixture
    def linear_layer(self):
        return nn.Linear(10, 5)

    @pytest.fixture
    def config(self):
        return FakeQuantizedLinearConfig(w_bits=8, a_bits=8)

    def test_init(self, config, linear_layer):
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        
        assert flat_quant_linear.weight_in_trans is None
        assert flat_quant_linear.weight_out_trans is None
        assert flat_quant_linear.act_in_trans is None
        assert flat_quant_linear.save_trans is None

    def test_set_trans(self, config, linear_layer):
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        mock_trans = Mock()
        
        flat_quant_linear.set_trans(
            weight_in_trans=mock_trans,
            weight_out_trans=mock_trans,
            act_in_trans=mock_trans,
            save_trans=mock_trans
        )
        
        assert flat_quant_linear.weight_in_trans == mock_trans
        assert flat_quant_linear.weight_out_trans == mock_trans
        assert flat_quant_linear.act_in_trans == mock_trans
        assert flat_quant_linear.save_trans == mock_trans

    def test_set_trans_partial(self, config, linear_layer):
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        mock_trans = Mock()
        
        flat_quant_linear.set_trans(weight_in_trans=mock_trans)
        
        assert flat_quant_linear.weight_in_trans == mock_trans
        assert flat_quant_linear.weight_out_trans is None

    def test_forward_org_mode(self, config, linear_layer):
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        flat_quant_linear.to_org_mode()
        
        input_tensor = torch.randn(3, 10)
        output = flat_quant_linear(input_tensor)
        
        assert output.shape == (3, 5)
        assert flat_quant_linear._mode == ForwardMode.ORG

    def test_forward_calib_mode(self, config, linear_layer):
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        flat_quant_linear.to_calib_mode()
        
        input_tensor = torch.randn(3, 10)
        output = flat_quant_linear(input_tensor)
        
        assert output.shape == (3, 5)
        assert flat_quant_linear._mode == ForwardMode.CALIB

    def test_forward_eval_mode(self, config, linear_layer):
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        flat_quant_linear.to_eval_mode()
        
        input_tensor = torch.randn(3, 10)
        output = flat_quant_linear(input_tensor)
        
        assert output.shape == (3, 5)
        assert flat_quant_linear._mode == ForwardMode.EVAL

    def test_forward_calib_mode_with_transforms(self, config, linear_layer):
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        
        # Mock transforms
        mock_act_in_trans = Mock(side_effect=lambda x: x)
        mock_weight_in_trans = Mock(side_effect=lambda x, inv_t=False: x)
        mock_weight_out_trans = Mock(side_effect=lambda x: x)
        
        flat_quant_linear.set_trans(
            act_in_trans=mock_act_in_trans,
            weight_in_trans=mock_weight_in_trans,
            weight_out_trans=mock_weight_out_trans
        )
        flat_quant_linear.to_calib_mode()
        
        input_tensor = torch.randn(3, 10)
        output = flat_quant_linear(input_tensor)
        
        assert output.shape == (3, 5)
        mock_act_in_trans.assert_called_once()
        mock_weight_in_trans.assert_called_once()
        mock_weight_out_trans.assert_called()

    def test_reparameterize(self, config, linear_layer):
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        
        # Mock transforms
        mock_weight_in_trans = Mock(side_effect=lambda x, inv_t=False: x)
        mock_weight_out_trans = Mock(side_effect=lambda x: x)
        
        flat_quant_linear.set_trans(
            weight_in_trans=mock_weight_in_trans,
            weight_out_trans=mock_weight_out_trans
        )
        
        flat_quant_linear.reparameterize()
        
        # Transforms should be deleted after reparameterization
        assert flat_quant_linear.weight_in_trans is None
        assert flat_quant_linear.weight_out_trans is None

    def test_reparameterize_in_eval_mode(self, config, linear_layer):
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        flat_quant_linear._mode = ForwardMode.EVAL
        
        # Should not perform reparameterization if already in eval mode
        flat_quant_linear.reparameterize()


class TestFlatNormWrapper:
    @pytest.fixture
    def norm_layer(self):
        return nn.LayerNorm(10)

    @pytest.fixture
    def norm_layer_with_bias(self):
        norm = nn.LayerNorm(10)
        norm.bias = nn.Parameter(torch.randn(10))
        return norm

    @pytest.fixture
    def norm_layer_no_bias(self):
        return nn.LayerNorm(10, elementwise_affine=False)

    def test_init_with_bias(self, norm_layer_with_bias):
        wrapper = FlatNormWrapper(norm_layer_with_bias)
        
        assert wrapper._mode == ForwardMode.ORG
        assert hasattr(wrapper.norm, 'weight')
        assert hasattr(wrapper.norm, 'bias')

    def test_init_without_bias(self, norm_layer_no_bias):
        wrapper = FlatNormWrapper(norm_layer_no_bias)
        
        assert wrapper._mode == ForwardMode.ORG

    def test_init_with_transform(self, norm_layer):
        mock_trans = Mock()
        wrapper = FlatNormWrapper(norm_layer, trans=mock_trans)
        
        assert wrapper.trans == mock_trans

    def test_weight_property(self, norm_layer):
        wrapper = FlatNormWrapper(norm_layer)
        
        assert torch.equal(wrapper.weight, wrapper.norm.weight)

    def test_bias_property(self, norm_layer_with_bias):
        wrapper = FlatNormWrapper(norm_layer_with_bias)
        
        assert torch.equal(wrapper.bias, wrapper.norm.bias)

    def test_to_org_mode(self, norm_layer):
        wrapper = FlatNormWrapper(norm_layer)
        wrapper.to_org_mode()
        
        assert wrapper._mode == ForwardMode.ORG

    def test_to_calib_mode(self, norm_layer):
        wrapper = FlatNormWrapper(norm_layer)
        wrapper.to_calib_mode()
        
        assert wrapper._mode == ForwardMode.CALIB

    def test_to_eval_mode(self, norm_layer):
        wrapper = FlatNormWrapper(norm_layer)
        wrapper.to_eval_mode()
        
        assert wrapper._mode == ForwardMode.EVAL

    def test_forward_org_mode(self, norm_layer):
        wrapper = FlatNormWrapper(norm_layer)
        wrapper.to_org_mode()
        
        input_tensor = torch.randn(3, 10)
        output = wrapper(input_tensor)
        
        assert output.shape == (3, 10)

    def test_forward_calib_eval_mode_without_transform(self, norm_layer):
        wrapper = FlatNormWrapper(norm_layer)
        wrapper.to_calib_mode()
        
        input_tensor = torch.randn(3, 10)
        output = wrapper(input_tensor)
        
        assert output.shape == (3, 10)

    def test_forward_calib_eval_mode_with_transform(self, norm_layer):
        mock_trans = Mock(side_effect=lambda x: x)
        wrapper = FlatNormWrapper(norm_layer, trans=mock_trans)
        wrapper.to_calib_mode()
        
        input_tensor = torch.randn(3, 10)
        output = wrapper(input_tensor)
        
        assert output.shape == (3, 10)
        mock_trans.assert_called_once()

    def test_reparameterize(self, norm_layer):
        wrapper = FlatNormWrapper(norm_layer)
        wrapper.reparameterize()
        
        assert wrapper._mode == ForwardMode.EVAL

    def test_reparameterize_in_eval_mode(self, norm_layer):
        wrapper = FlatNormWrapper(norm_layer)
        wrapper._mode = ForwardMode.EVAL
        
        # Should not change mode if already in eval mode
        wrapper.reparameterize()
        assert wrapper._mode == ForwardMode.EVAL


class TestEdgeCases:
    def test_fake_quantized_linear_with_zero_bits(self):
        config = FakeQuantizedLinearConfig(w_bits=0, a_bits=0)
        linear_layer = nn.Linear(10, 5)
        
        # Should still initialize without error
        fake_quant_linear = FakeQuantizedLinear(config, linear_layer)
        assert fake_quant_linear.config.w_bits == 0
        assert fake_quant_linear.config.a_bits == 0

    def test_flat_quantized_linear_mode_transitions(self):
        config = FakeQuantizedLinearConfig()
        linear_layer = nn.Linear(10, 5)
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        
        # Test multiple mode transitions
        flat_quant_linear.to_org_mode()
        assert flat_quant_linear._mode == ForwardMode.ORG
        
        flat_quant_linear.to_calib_mode()
        assert flat_quant_linear._mode == ForwardMode.CALIB
        
        flat_quant_linear.to_eval_mode()
        assert flat_quant_linear._mode == ForwardMode.EVAL

    def test_flat_norm_wrapper_with_none_transform(self):
        norm_layer = nn.LayerNorm(10)
        wrapper = FlatNormWrapper(norm_layer, trans=None)
        wrapper.to_calib_mode()
        
        input_tensor = torch.randn(3, 10)
        output = wrapper(input_tensor)
        
        assert output.shape == (3, 10)

    def test_flat_quantized_linear_with_lwc_enabled(self):
        config = FakeQuantizedLinearConfig(lwc=True)
        linear_layer = nn.Linear(10, 5)
        flat_quant_linear = FlatQuantizedLinear(config, linear_layer)
        
        # Test that lwc functionality doesn't break forward pass
        input_tensor = torch.randn(3, 10)
        output = flat_quant_linear(input_tensor)
        
        assert output.shape == (3, 5) 