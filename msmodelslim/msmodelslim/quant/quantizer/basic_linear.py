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
from typing import Optional

import torch
from torch import F
from torch import nn

from msmodelslim.core.QAL import QTensor
from msmodelslim.core.QAL.qregistry import QABCRegistry
from .base import AutoActQuantizer, AutoWeightQuantizer, AutoLinearQuantizer, QConfig, AutoQConfig


class BasicLinearQConfig(AutoQConfig):
    type: str = "basic_linear"
    act: QConfig
    weight: QConfig


@QABCRegistry.register(dispatch_key=("basic_linear",), abc_name=AutoLinearQuantizer.__name__)
class BasicLinearQuantizer(nn.Module):

    def __init__(self, config: BasicLinearQConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        self.input_quantizer = AutoActQuantizer.from_config(config.act)
        self.weight_quantizer = AutoWeightQuantizer.from_config(config.weight)
        self.weight: Optional[nn.Parameter] = None
        self.bias: Optional[nn.Parameter] = None
        self.q_weight: Optional[QTensor] = None

    def setup(self, linear: nn.Linear):
        self.weight = linear.weight
        self.bias = linear.bias
        self.weight_quantizer.init_weight(self.weight, self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_quantizer(x)
        if not self.self.q_weight:
            self.self.q_weight = self.weight_quantizer.quantize(x)
        return F.linear(x, self.q_weight.dequantize(), self.linear.bias)
