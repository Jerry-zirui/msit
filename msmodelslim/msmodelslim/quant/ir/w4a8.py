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
from torch import nn as nn
from torch.nn import functional as F

from msmodelslim.core.API import fake_quantize, dequantize
from msmodelslim.core.QAL import QParam, QStorage
from msmodelslim.core.QAL.qregistry import QABCRegistry
from .auto import AutoFakeQuantLinear
from .const import int8_per_token_asym_minmax, int4_two_stage_qserve, int4_per_group_sym_minmax, int4_per_group_sym_hqq, \
    int4_per_channel_sym_minmax, int4_per_channel_sym_hqq
from ...core import calculate_qparam, QDType
from ...core.QAL.qbase import QScope


@QABCRegistry.multi_register(
    dispatch_key=[
        (int8_per_token_asym_minmax, int4_per_group_sym_minmax),
        (int8_per_token_asym_minmax, int4_per_group_sym_hqq),
        (int8_per_token_asym_minmax, int4_per_channel_sym_minmax),
        (int8_per_token_asym_minmax, int4_per_channel_sym_hqq),
    ],
    abc_type=AutoFakeQuantLinear
)
class W4A8DynamicFakeQuantLinear(AutoFakeQuantLinear):
    def __init__(
            self,
            x_q_param: QParam,
            w_q_param: QParam,
            w_q: QStorage,
            bias: torch.Tensor
    ):
        super().__init__()

        self.x_q_param = x_q_param
        self.w_q_param = w_q_param
        self.w_q_storage = w_q

        self.weight_scale = nn.Parameter(w_q_param.ext["scale"])
        self.weight_offset = nn.Parameter(w_q_param.ext["offset"])
        self.weight = nn.Parameter(w_q.value)
        self.bias = nn.Parameter(bias) if bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_reshape = x.reshape(-1, x_shape[-1])
        x_token_min = torch.amin(x_reshape, dim=0)
        x_token_max = torch.amax(x_reshape, dim=0)
        x_q_param = calculate_qparam(x_token_min, x_token_max, QDType.INT8, QScope.PER_TOKEN, False)
        x_q_dq = fake_quantize(QStorage(QDType.FLOAT, x), x_q_param)
        weight_q_dq = dequantize(self.w_q_storage, self.w_q_param)
        return F.linear(x_q_dq.value, weight_q_dq.value, self.bias)

@QABCRegistry.multi_register(
    dispatch_key=[
        (int8_per_token_asym_minmax, int4_two_stage_qserve),
    ],
    abc_type=AutoFakeQuantLinear
)
class W4A8DynamicTwoStageQServeFakeQuantLinear(AutoFakeQuantLinear):
    def __init__(
            self,
            x_q_param: QParam,
            w_q_param: QParam,
            w_q: QStorage,
            bias: torch.Tensor
    ):
        super().__init__()
        self.x_q_param = x_q_param
        self.w_q_param = w_q_param
        self.w_q_storage = w_q

        self.weight_scale = nn.Parameter(w_q_param.ext["scale"])
        self.weight_offset = nn.Parameter(w_q_param.ext["offset"])
        self.weight_scale_second = nn.Parameter(w_q_param.ext["scale_second"])
        self.weight_offset_second = nn.Parameter(w_q_param.ext["offset_second"])
        self.weight = nn.Parameter(w_q.value)
        self.bias = nn.Parameter(bias) if bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_reshape = x.reshape(-1, x_shape[-1])
        x_token_min = torch.amin(x_reshape, dim=0)
        x_token_max = torch.amax(x_reshape, dim=0)
        x_q_param = calculate_qparam(x_token_min, x_token_max, QDType.INT8, QScope.PER_TOKEN, False)
        x_q_dq = fake_quantize(QStorage(QDType.FLOAT, x), x_q_param)
        w_q_dq = dequantize(self.w_q_storage, self.w_q_param)
        return F.linear(x_q_dq.value, w_q_dq.value, self.bias)
