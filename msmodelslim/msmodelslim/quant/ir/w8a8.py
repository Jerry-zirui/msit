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

import torch
import torch.nn.functional as F
import torch.nn as nn
from typing import Optional

from msmodelslim.core.QAL.qapi.base_api import fake_quantize
from msmodelslim.core.QAL.qbase import QDType, QParam, QTensor
from msmodelslim.core.QAL.qdtypes import QInt8DType, QFP8Dtype, QMXFP8Dtype
from msmodelslim.core.QAL.qparams.pertensor import PerTensorQParam



class FakeQuantLinear(nn.Module):
    
    def __init__(self, 
                 input_q_param: PerTensorQParam,
                 input_q_dtype: QDType,
                 weight_q_tensor: QTensor,
                 bias: Optional[torch.Tensor] = None,
        ):
        self.input_q_dtype = input_q_dtype
        self.input_q_param = input_q_param
        self.weight_q_tensor = weight_q_tensor
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(fake_quantize(x, self.input_q_param, self.q_dtype), self.weight_q_tensor.dequantize(), self.bias)