#  -*- coding: utf-8 -*-
#  Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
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

from typing import Dict

from pydantic import BaseModel
import torch
from torch import nn

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import QuantType
from msmodelslim.quant.processor.quant.base import LinearQuantProcessor, BaseSessionQuantConfig
from msmodelslim.quant.processor.registry import PROCESSOR_REGISTRY, PROCESSOR_CONFIG_REGISTRY

from msmodelslim.quant.quantizer.base.const import WeightQuantMethod
from msmodelslim.quant.quantizer.base.fake import BaseFakeQuantizer, FAKE_QUANTIZER_REGISTRY

from msmodelslim.quant.quantizer.linear.base import BaseLinearQuantizer, BaseWeightQuantizer, LINEAR_QUANTIZER_REGISTRY
from msmodelslim.quant.quantizer.linear.config import LinearQuantConfig, WeightQuantConfig
from msmodelslim.quant.quantizer.linear.minmax.minmax import MinMaxWeightQuantizer
from msmodelslim.quant.quantizer.linear.gptq.gptq import GPTQWeightQuantizer, GPTQLinearQuantConfig
from msmodelslim.quant.quantizer.linear.hqq.hqq import HQQWeightQuantizer
from msmodelslim.utils.config_map import ConfigMap


class WXA16LinearFakeQuantizer(BaseFakeQuantizer):
    def __init__(self,
                 cfg: LinearQuantConfig,
                 weight: torch.Tensor,
                 bias: torch.Tensor,
                 weight_scale: torch.Tensor,
                 weight_offset: torch.Tensor,
                 ):
        super().__init__(cfg)
        self.cfg = cfg
        self.weight = nn.Parameter(weight.to(torch.int8), requires_grad=False)
        self.bias = nn.Parameter(bias)
        self.weight_scale = nn.Parameter(weight_scale.to(torch.int32), requires_grad=False)
        self.weight_offset = nn.Parameter(weight_offset.to(torch.int32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight * self.weight_scale + self.weight_offset
        x = F.linear(x, weight, self.bias)
        return x


class WXA16LinearQuantizer(BaseLinearQuantizer):
    def __init__(self, module: nn.Linear, cfg: LinearQuantConfig):
        super().__init__(module, cfg)

    def deploy(self, *args, **kwargs) -> BaseFakeQuantizer:
        weight_scale, weight_offset = self.weight_quantizer.get_scale_offset()
        quant_weight, _ = self.weight_quantizer.quant(self.fp_weight, self.fp_bias)
        return self._get_fake_quantizer()(self.cfg, quant_weight, self.fp_bias, weight_scale, weight_offset)

    def _get_fake_quantizer(self) -> str:
        if self.cfg.a_cfg.bits == 16 and self.cfg.w_cfg.bits == 4:
            return  W4A16LinearFakeQuantizer
        elif self.cfg.a_cfg.bits == 16 and self.cfg.w_cfg.bits == 8:
            return W8A16LinearFakeQuantizer
        else:
            raise ValueError(f"Unsupported quant type: {self.cfg.w_cfg.bits}x{self.cfg.a_cfg.bits}")

    def _create_weight_quantizer(self, cfg: WeightQuantConfig) -> BaseWeightQuantizer:
        if cfg.method == WeightQuantMethod.MINMAX:
            return MinMaxWeightQuantizer(cfg)
        elif cfg.method == WeightQuantMethod.GPTQ:
            return GPTQWeightQuantizer(cfg)
        elif cfg.method == WeightQuantMethod.HQQ:
            return HQQWeightQuantizer(cfg)
        else:
            raise ValueError(f"Unsupported weight quant method: {cfg.method}")


class WXA16QuantConfig(BaseSessionQuantConfig, GPTQLinearQuantConfig):
    def quant_type(self) -> QuantType:
        if self.w_cfg.bits == 4 and self.a_cfg.bits == 16:
            return QuantType.W4A16
        elif self.w_cfg.bits == 8 and self.a_cfg.bits == 16:
            return QuantType.W8A16
        else:
            raise ValueError(f"Unsupported quant type: {self.w_cfg.bits}x{self.a_cfg.bits}")


@FAKE_QUANTIZER_REGISTRY.register_by_name('w4a16')
class W4A16LinearFakeQuantizer(WXA16LinearFakeQuantizer):
    pass


@LINEAR_QUANTIZER_REGISTRY.register()
class W4A16LinearQuantizer(WXA16LinearQuantizer):
    @staticmethod
    def match(module: nn.Module, cfg: LinearQuantConfig) -> bool:
        return cfg.a_cfg.bits == 16 and cfg.w_cfg.bits == 4


@PROCESSOR_CONFIG_REGISTRY.register_by_name("w4a16")
class W4A16ProcessorConfig(BaseModel):
    cfg_map: Dict[str, WXA16QuantConfig] = {}


@PROCESSOR_REGISTRY.register_by_name("w4a16")
class W4A16Processor(LinearQuantProcessor):

    def __init__(self, model: nn.Module, cfg: W4A16ProcessorConfig):
        cfg.model_validate(cfg)
        self.cfg_manager = ConfigMap[WXA16QuantConfig](cfg.cfg_map)
        super().__init__(model, self.cfg_manager)

    def is_data_free(self) -> bool:
        return False


@FAKE_QUANTIZER_REGISTRY.register_by_name('w8a16')
class W8A16LinearFakeQuantizer(WXA16LinearFakeQuantizer):
    pass


@LINEAR_QUANTIZER_REGISTRY.register()
class W8A16LinearQuantizer(WXA16LinearQuantizer):
    @staticmethod
    def match(module: nn.Module, cfg: LinearQuantConfig) -> bool:
        return cfg.a_cfg.bits == 16 and cfg.w_cfg.bits == 8


@PROCESSOR_CONFIG_REGISTRY.register_by_name("w8a16")
class W8A16ProcessorConfig(BaseModel):
    cfg_map: Dict[str, WXA16QuantConfig] = {}


@PROCESSOR_REGISTRY.register_by_name("w8a16")
class W8A16Processor(LinearQuantProcessor):

    def __init__(self, model: nn.Module, cfg: W8A16ProcessorConfig):
        cfg.model_validate(cfg)
        self.cfg_manager = ConfigMap[WXA16QuantConfig](cfg.cfg_map)
        super().__init__(model, self.cfg_manager)

    def is_data_free(self) -> bool:
        return False