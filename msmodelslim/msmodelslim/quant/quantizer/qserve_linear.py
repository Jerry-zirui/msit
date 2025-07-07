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


class QserveLinearQConfig(AutoQConfig):
    type: str = "qserve_linear"
    act: QConfig
    weight1: QConfig
    weight2: QConfig


@QABCRegistry.register(dispatch_key=("qserve_linear",), abc_name=AutoLinearQuantizer.__name__)
class QServeLinearQuantizer(AutoLinearQuantizer):

    def __init__(self, config: QserveLinearQConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        self.input_quantizer = AutoActQuantizer.from_config(config.act)
        self.weight_quantizer1 = AutoWeightQuantizer.from_config(config.weight1)
        self.weight_quantizer2 = AutoWeightQuantizer.from_config(config.weight2)
        self.weight: Optional[nn.Parameter] = None
        self.bias: Optional[nn.Parameter] = None
        self.q_weight1: Optional[QTensor] = None
        self.q_weight2: Optional[QTensor] = None

    def setup(self, linear: nn.Linear):
        self.weight = linear.weight
        self.bias = linear.bias
        self.weight_quantizer1.init_weight(self.weight, self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_quantizer(x)
        if not self.q_weight1:
            self.q_weight1 = self.weight_quantizer1.quantize(x)
        if not self.q_weight2:
            self.weight_quantizer2.init_weight(self.q_weight1, self.linear.bias)
            self.q_weight2 = self.weight_quantizer2.quantize(x)
        return F.linear(x, self.q_weight2.dequantize(), self.linear.bias)
