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
import torch.nn as nn
import torch.nn.functional as F

from msmodelslim.core.QAL import PerTensorAsymQParam
from msmodelslim.core.QAL.qapi.base_api import fake_quantize


class W8A8FakeQuantLinear(nn.Module):

    def __init__(
            self,
            input_scale: torch.Tensor,
            input_offset: torch.Tensor,
            weight_scale: torch.Tensor,
            weight_offset: torch.Tensor,
            weight: torch.Tensor,
            bias: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.input_scale = input_scale
        self.input_offset = input_offset
        self.weight_scale = weight_scale
        self.weight_offset = weight_offset
        self.weight = weight
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q_param = PerTensorAsymQParam(scale=self.input_scale, offset=self.input_offset)
        x = fake_quantize(x, x_q_param, self.q_dtype)
        weight = fake_quantize(self.weight, self.weight_q_param, self.q_dtype)

        return F.linear(fake_quantize(x, self.input_q_param, self.q_dtype), self.weight_q_tensor.dequantize(),
                        self.bias)
