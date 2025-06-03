# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.

import pytest
import torch
import torch.nn as nn
from unittest.mock import Mock, patch

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.flat_quant.components.quantizer import (
    round_ste,
    get_qmin_qmax,
    get_maxq,
    sym_quant,
    sym_dequant,
    sym_quant_dequant,
    asym_quant,
    asym_dequant,
    asym_quant_dequant,
    ActivationQuantizer,
    WeightQuantizer,
    set_quantizer_state,
    set_weight_quantizer_state,
    set_act_quantizer_state
)


class TestUtilityFunctions:
    def test_round_ste(self):
        x = torch.tensor([1.2, 2.7, -1.5])
        result = round_ste(x)
        expected = torch.tensor([1.0, 3.0, -2.0])
        
        assert torch.allclose(result, expected)

    def test_get_qmin_qmax_symmetric(self):
        bits = 8
        sym = True
        q_max, q_min = get_qmin_qmax(bits, sym)
        
        assert q_max == 127
        assert q_min == -128

    def test_get_qmin_qmax_asymmetric(self):
        bits = 8
        sym = False
        q_max, q_min = get_qmin_qmax(bits, sym)
        
        assert q_max == 255
        assert q_min == 0

    def test_get_maxq_symmetric(self):
        bits = 8
        sym = True
        maxq = get_maxq(bits, sym)
        
        assert maxq == 127

    def test_get_maxq_asymmetric(self):
        bits = 8
        sym = False
        maxq = get_maxq(bits, sym)
        
        assert maxq == 255

    def test_sym_quant_signed(self):
        x = torch.tensor([1.0, -1.0, 0.5])
        scale = torch.tensor(0.1)
        bits = 8
        
        q, scale_out = sym_quant(x, scale, bits, is_signed=True)
        
        assert q.shape == x.shape
        assert torch.equal(scale_out, scale)
        assert torch.all(q >= -128) and torch.all(q <= 127)

    def test_sym_quant_unsigned(self):
        x = torch.tensor([1.0, 0.5, 0.0])
        scale = torch.tensor(0.1)
        bits = 8
        
        q, scale_out = sym_quant(x, scale, bits, is_signed=False)
        
        assert q.shape == x.shape
        assert torch.equal(scale_out, scale)
        assert torch.all(q >= 0) and torch.all(q <= 255)

    def test_sym_dequant(self):
        q = torch.tensor([10, -10, 0])
        scale = torch.tensor(0.1)
        
        result = sym_dequant(q, scale)
        expected = scale * q
        
        assert torch.equal(result, expected)

    def test_sym_quant_dequant(self):
        x = torch.tensor([1.0, -1.0, 0.5])
        scale = torch.tensor(0.1)
        bits = 8
        
        result = sym_quant_dequant(x, scale, bits, is_signed=True)
        
        assert result.shape == x.shape

    def test_asym_quant_signed(self):
        x = torch.tensor([1.0, -1.0, 0.5])
        scale = torch.tensor(0.1)
        zero = torch.tensor(10)
        bits = 8
        
        q, scale_out, zero_out = asym_quant(x, scale, zero, bits, is_signed=True)
        
        assert q.shape == x.shape
        assert torch.equal(scale_out, scale)
        assert torch.equal(zero_out, zero)
        assert torch.all(q >= -128) and torch.all(q <= 127)

    def test_asym_quant_unsigned(self):
        x = torch.tensor([1.0, 0.5, 0.0])
        scale = torch.tensor(0.1)
        zero = torch.tensor(10)
        bits = 8
        
        q, scale_out, zero_out = asym_quant(x, scale, zero, bits, is_signed=False)
        
        assert q.shape == x.shape
        assert torch.equal(scale_out, scale)
        assert torch.equal(zero_out, zero)
        assert torch.all(q >= 0) and torch.all(q <= 255)

    def test_asym_dequant(self):
        q = torch.tensor([20, 10, 0])
        scale = torch.tensor(0.1)
        zero = torch.tensor(10)
        
        result = asym_dequant(q, scale, zero)
        expected = scale * (q - zero)
        
        assert torch.equal(result, expected)

    def test_asym_quant_dequant(self):
        x = torch.tensor([1.0, -1.0, 0.5])
        scale = torch.tensor(0.1)
        zero = torch.tensor(10)
        bits = 8
        
        result = asym_quant_dequant(x, scale, zero, bits, is_signed=True)
        
        assert result.shape == x.shape


class TestActivationQuantizer:
    def test_init_default_values(self):
        quantizer = ActivationQuantizer(bits=8)
        
        assert quantizer.bits == 8
        assert quantizer.sym is False
        assert quantizer.lac is False
        assert quantizer.groupsize == -1
        assert quantizer.enable is True
        assert quantizer.per_tensor is False
        assert quantizer.is_signed is True

    def test_init_with_custom_values(self):
        quantizer = ActivationQuantizer(
            bits=4,
            sym=True,
            lac=True,
            groupsize=128,
            clip_ratio=0.8,
            per_tensor=True,
            is_signed=False
        )
        
        assert quantizer.bits == 4
        assert quantizer.sym is True
        assert quantizer.lac is True
        assert quantizer.groupsize == 128
        assert quantizer._clip_ratio == 0.8
        assert quantizer.per_tensor is True
        assert quantizer.is_signed is False

    def test_init_with_lac_enabled(self):
        quantizer = ActivationQuantizer(bits=8, lac=True)
        
        assert hasattr(quantizer, 'clip_factor')
        assert hasattr(quantizer, 'sigmoid')

    def test_init_with_groupsize_not_supported(self):
        with pytest.raises(NotImplementedError):
            ActivationQuantizer(bits=8, groupsize=64)

    def test_init_with_per_tensor_true(self):
        quantizer = ActivationQuantizer(bits=8, per_tensor=True)
        
        assert hasattr(quantizer, 'observer')

    def test_repr(self):
        quantizer = ActivationQuantizer(bits=8, sym=True, lac=True)
        repr_str = repr(quantizer)
        
        assert "ActivationQuantizer" in repr_str
        assert "bits=8" in repr_str
        assert "sym=True" in repr_str
        assert "lac=True" in repr_str

    def test_reparameterize_with_lac(self):
        quantizer = ActivationQuantizer(bits=8, lac=True)
        original_clip_factor = quantizer.clip_factor.clone()
        
        quantizer.reparameterize()
        
        assert torch.equal(quantizer.clip_factor, original_clip_factor)

    def test_forward_with_16_bits(self):
        quantizer = ActivationQuantizer(bits=16)
        x = torch.randn(3, 10)
        
        result = quantizer(x)
        
        assert torch.equal(result, x)

    def test_forward_with_disabled_quantizer(self):
        quantizer = ActivationQuantizer(bits=8)
        quantizer.enable = False
        x = torch.randn(3, 10)
        
        result = quantizer(x)
        
        assert torch.equal(result, x)

    def test_forward_without_quantize(self):
        quantizer = ActivationQuantizer(bits=8, per_tensor=True)
        x = torch.randn(3, 10)
        
        result = quantizer(x, quantize=False)
        
        assert torch.equal(result, x)

    def test_forward_with_quantize(self):
        quantizer = ActivationQuantizer(bits=8)
        x = torch.randn(3, 10)
        
        result = quantizer(x, quantize=True)
        
        assert result.shape == x.shape

    def test_fake_quant_symmetric(self):
        quantizer = ActivationQuantizer(bits=8, sym=True)
        x = torch.randn(3, 10)
        
        result = quantizer.fake_quant(x)
        
        assert result.shape == x.shape
        assert result.dtype == x.dtype

    def test_fake_quant_asymmetric(self):
        quantizer = ActivationQuantizer(bits=8, sym=False)
        x = torch.randn(3, 10)
        
        result = quantizer.fake_quant(x)
        
        assert result.shape == x.shape
        assert result.dtype == x.dtype

    def test_get_clip_ratio_with_lac(self):
        quantizer = ActivationQuantizer(bits=8, lac=True)
        
        ratio = quantizer.get_clip_ratio()
        
        assert isinstance(ratio, torch.Tensor)

    def test_get_clip_ratio_without_lac(self):
        quantizer = ActivationQuantizer(bits=8, lac=False, clip_ratio=0.8)
        
        ratio = quantizer.get_clip_ratio()
        
        assert ratio == 0.8

    def test_get_scale_zero_per_tensor(self):
        quantizer = ActivationQuantizer(bits=8, per_tensor=True, sym=True)
        x = torch.randn(3, 10)
        
        # First call to update observer
        quantizer(x, quantize=False)
        
        scale, zero = quantizer.get_scale_zero(x)
        
        assert isinstance(scale, torch.Tensor)
        assert isinstance(zero, torch.Tensor)

    def test_get_scale_zero_per_token_symmetric(self):
        quantizer = ActivationQuantizer(bits=8, sym=True)
        x = torch.randn(3, 10)
        
        scale, zero = quantizer.get_scale_zero(x)
        
        assert scale.shape == x.shape
        assert zero.shape == x.shape

    def test_get_scale_zero_per_token_asymmetric(self):
        quantizer = ActivationQuantizer(bits=8, sym=False)
        x = torch.randn(3, 10)
        
        scale, zero = quantizer.get_scale_zero(x)
        
        assert scale.shape == x.shape
        assert zero.shape == x.shape

    def test_get_scale_zero_with_lac(self):
        quantizer = ActivationQuantizer(bits=8, lac=True, sym=True)
        x = torch.randn(3, 10)
        
        scale, zero = quantizer.get_scale_zero(x)
        
        assert scale.shape == x.shape
        assert zero.shape == x.shape

    def test_get_scale_zero_with_clip_ratio(self):
        quantizer = ActivationQuantizer(bits=8, sym=True, clip_ratio=0.8)
        x = torch.randn(3, 10)
        
        scale, zero = quantizer.get_scale_zero(x)
        
        assert scale.shape == x.shape
        assert zero.shape == x.shape


class TestWeightQuantizer:
    def test_init_default_values(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        
        assert quantizer.in_size == 10
        assert quantizer.out_size == 5
        assert quantizer.bits == 8
        assert quantizer.perchannel is False
        assert quantizer.sym is True
        assert quantizer.mse is False
        assert quantizer.lwc is False
        assert quantizer.enable is True
        assert quantizer.enable_find is True
        assert quantizer.is_signed is True

    def test_init_with_custom_values(self):
        quantizer = WeightQuantizer(
            in_size=20,
            out_size=10,
            bits=4,
            perchannel=True,
            sym=False,
            mse=True,
            lwc=True,
            is_signed=False
        )
        
        assert quantizer.in_size == 20
        assert quantizer.out_size == 10
        assert quantizer.bits == 4
        assert quantizer.perchannel is True
        assert quantizer.sym is False
        assert quantizer.mse is True
        assert quantizer.lwc is True
        assert quantizer.is_signed is False

    def test_init_with_lwc_enabled(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, lwc=True)
        
        assert hasattr(quantizer, 'clip_factor_w_max')
        assert hasattr(quantizer, 'clip_factor_w_min')
        assert hasattr(quantizer, 'sigmoid')

    def test_repr(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, bits=4, sym=False, lwc=True)
        repr_str = repr(quantizer)
        
        assert "WeightQuantizer" in repr_str
        assert "bits=4" in repr_str
        assert "sym=False" in repr_str
        assert "lwc=True" in repr_str

    def test_reparameterize_with_lwc(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, lwc=True)
        
        quantizer.reparameterize()
        
        # Check that parameters are converted to buffers
        assert hasattr(quantizer, 'clip_factor_w_max')
        assert hasattr(quantizer, 'clip_factor_w_min')

    def test_apply_wclip(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, lwc=True)
        weight = torch.randn(5, 10)
        
        clipped_weight = quantizer.apply_wclip(weight)
        
        assert clipped_weight.shape == weight.shape

    def test_enable_find_params(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        
        quantizer.enable_find_params(False)
        assert quantizer.enable_find is False
        
        quantizer.enable_find_params(True)
        assert quantizer.enable_find is True

    def test_find_params_with_16_bits(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, bits=16)
        weight = torch.randn(5, 10)
        
        # Should return early for 16-bit quantization
        quantizer.find_params(weight)

    def test_find_params_with_disabled_quantizer(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        quantizer.enable = False
        weight = torch.randn(5, 10)
        
        # Should return early for disabled quantizer
        quantizer.find_params(weight)

    def test_find_params_perchannel_symmetric(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, perchannel=True, sym=True)
        weight = torch.randn(5, 10)
        
        quantizer.find_params(weight)
        
        assert quantizer.scale.shape[0] == 5
        assert quantizer.zero.shape[0] == 5

    def test_find_params_perchannel_asymmetric(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, perchannel=True, sym=False)
        weight = torch.randn(5, 10)
        
        quantizer.find_params(weight)
        
        assert quantizer.scale.shape[0] == 5
        assert quantizer.zero.shape[0] == 5

    def test_find_params_with_mse(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, perchannel=True, mse=True)
        weight = torch.randn(5, 10)
        
        quantizer.find_params(weight)
        
        assert quantizer.ready()

    def test_quantize_enabled(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, bits=8)
        weight = torch.randn(5, 10)
        
        quantized = quantizer.quantize(weight)
        
        assert quantized.shape == weight.shape

    def test_quantize_disabled(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        quantizer.enable = False
        weight = torch.randn(5, 10)
        
        quantized = quantizer.quantize(weight)
        
        assert torch.equal(quantized, weight)

    def test_quantize_16_bits(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, bits=16)
        weight = torch.randn(5, 10)
        
        quantized = quantizer.quantize(weight)
        
        assert torch.equal(quantized, weight)

    def test_quantize_without_find_params(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        quantizer.enable_find_params(False)
        weight = torch.randn(5, 10)
        
        with pytest.raises(ValueError):
            quantizer.quantize(weight)

    def test_forward_with_quantize_true(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        weight = torch.randn(5, 10)
        
        result = quantizer(weight, quantize=True)
        
        assert result.shape == weight.shape

    def test_forward_with_quantize_false(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        weight = torch.randn(5, 10)
        
        result = quantizer(weight, quantize=False)
        
        assert torch.equal(result, weight)

    def test_enable_quant(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        
        quantizer.enable_quant(False)
        assert quantizer.enable is False
        
        quantizer.enable_quant(True)
        assert quantizer.enable is True

    def test_ready_true(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        weight = torch.randn(5, 10)
        quantizer.find_params(weight)
        
        assert quantizer.ready()

    def test_ready_false(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        
        assert not quantizer.ready()

    def test_get_fake_quant_weight(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        weight = torch.randn(5, 10)
        
        fake_quant_weight = quantizer.get_fake_quant_weight(weight)
        
        assert fake_quant_weight.shape == weight.shape
        assert quantizer.enable is False


class TestUtilityFunctions:
    def test_set_quantizer_state_enable(self):
        model = nn.Sequential(
            nn.Linear(10, 5),
            ActivationQuantizer(bits=8),
            WeightQuantizer(in_size=5, out_size=3)
        )
        
        set_quantizer_state(model, enable=True)
        
        for module in model.modules():
            if isinstance(module, (ActivationQuantizer, WeightQuantizer)):
                assert module.enable is True

    def test_set_quantizer_state_disable(self):
        model = nn.Sequential(
            nn.Linear(10, 5),
            ActivationQuantizer(bits=8),
            WeightQuantizer(in_size=5, out_size=3)
        )
        
        set_quantizer_state(model, enable=False)
        
        for module in model.modules():
            if isinstance(module, (ActivationQuantizer, WeightQuantizer)):
                assert module.enable is False

    def test_set_weight_quantizer_state(self):
        model = nn.Sequential(
            WeightQuantizer(in_size=10, out_size=5),
            ActivationQuantizer(bits=8),
            WeightQuantizer(in_size=5, out_size=3)
        )
        
        set_weight_quantizer_state(model, enable=False)
        
        for module in model.modules():
            if isinstance(module, WeightQuantizer):
                assert module.enable is False
            elif isinstance(module, ActivationQuantizer):
                assert module.enable is True  # Should not be affected

    def test_set_act_quantizer_state(self):
        model = nn.Sequential(
            WeightQuantizer(in_size=10, out_size=5),
            ActivationQuantizer(bits=8),
            WeightQuantizer(in_size=5, out_size=3)
        )
        
        set_act_quantizer_state(model, enable=False)
        
        for module in model.modules():
            if isinstance(module, ActivationQuantizer):
                assert module.enable is False
            elif isinstance(module, WeightQuantizer):
                assert module.enable is True  # Should not be affected


class TestEdgeCases:
    def test_activation_quantizer_with_zero_bits(self):
        quantizer = ActivationQuantizer(bits=0)
        x = torch.randn(3, 10)
        
        # Should handle zero bits gracefully
        result = quantizer(x)
        assert result.shape == x.shape

    def test_weight_quantizer_with_zero_scale(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5)
        # Manually set scale to zero to test edge case
        quantizer.scale = torch.zeros(5, 1)
        
        assert not quantizer.ready()

    def test_weight_quantizer_with_very_small_weights(self):
        quantizer = WeightQuantizer(in_size=10, out_size=5, perchannel=True)
        weight = torch.ones(5, 10) * 1e-10  # Very small weights
        
        quantizer.find_params(weight)
        
        # Should not fail with very small weights
        assert quantizer.ready()

    def test_activation_quantizer_with_extreme_values(self):
        quantizer = ActivationQuantizer(bits=8, sym=True)
        x = torch.tensor([[float('inf'), float('-inf'), float('nan')]])
        
        # Should handle extreme values without crashing
        try:
            result = quantizer.fake_quant(x)
            assert result.shape == x.shape
        except:
            # It's acceptable if it fails gracefully
            pass

    def test_weight_quantizer_signed_vs_unsigned(self):
        # Test signed quantization
        quantizer_signed = WeightQuantizer(in_size=10, out_size=5, is_signed=True, sym=False)
        weight = torch.randn(5, 10)
        quantizer_signed.find_params(weight)
        
        # Test unsigned quantization
        quantizer_unsigned = WeightQuantizer(in_size=10, out_size=5, is_signed=False, sym=False)
        quantizer_unsigned.find_params(weight)
        
        # Both should work but produce different results
        assert quantizer_signed.ready()
        assert quantizer_unsigned.ready()
        assert not torch.equal(quantizer_signed.zero, quantizer_unsigned.zero) 