from typing import Tuple
from unittest.mock import patch

import torch
import torch.nn as nn


# 在导入任何可能使用这些函数的模块之前进行mock
def mock_init_weight_quant_normal(weight: torch.Tensor,
                                  bits: int = 8,
                                  is_sym=True,
                                  is_signed: bool = True,
                                  intergral_zp=True,
                                  admm=None,
                                  round_opt=False,
                                  mm_tensor=True,
                                  fake_quant=True,
                                  hqq=False,
                                  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回原始值，不进行量化"""
    return weight, weight, torch.tensor(1.0), torch.tensor(0.0)


def mock_linear_quantization_params(bit: int, x_min: torch.Tensor, x_max: torch.Tensor, q_signed: bool, sym: bool) -> \
        Tuple[torch.Tensor, torch.Tensor]:
    """返回原始值，不进行量化"""
    return torch.tensor(1.0), torch.tensor(0.0)


def mock_fake_quantize(tensor: torch.Tensor,
                       scale: torch.Tensor,
                       zero_point: torch.Tensor,
                       bits: int = 8,
                       is_signed: bool = True,
                       round_opt: bool = False,
                       is_fp=False,
                       dequant=True,
                       group_size=-1,
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回原始值，不进行量化"""
    return tensor, tensor


# 使用patch装饰器进行全局mock
patch('msmodelslim.quant.kia.utils.init_weight_quant_normal', mock_init_weight_quant_normal).start()
patch('msmodelslim.quant.kia.utils.linear_quantization_params', mock_linear_quantization_params).start()
patch('msmodelslim.quant.kia.utils.fake_quantize', mock_fake_quantize).start()

from msmodelslim.quant.quantizer.activation.base import ActivationQuantConfig
from msmodelslim.quant.quantizer.base.const import WeightQuantMethod, WeightQuantScope
from msmodelslim.quant.quantizer.linear.base import (
    BaseWeightQuantizer,
    BaseLinearQuantizer,
    QuantizerRegistry,
    LINEAR_QUANTIZER_REGISTRY
)
from msmodelslim.quant.quantizer.linear.config import WeightQuantConfig, LinearQuantConfig
from msmodelslim.quant.quantizer.linear.fake import W8A8LinearFakeQuantizer, WXA16LinearFakeQuantizer