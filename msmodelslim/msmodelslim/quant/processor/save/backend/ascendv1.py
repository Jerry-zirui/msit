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

import msmodelslim.quant.ir as qir


def w8a8(module: qir.W8A8FakeQuantLinear):
    with torch.device(module.weight.device):
        input_scale, input_offset = module.input_scale, module.input_offset
        input_scale = input_scale.unsqueeze(0) if input_scale.ndim == 0 else input_scale
        input_offset = input_offset.unsqueeze(0) if input_offset.ndim == 0 else input_offset
        weight_scale = module.weight_scale
        quant_weight = module.weight
        deq_scale = input_scale * weight_scale
        deq_scale = deq_scale.squeeze(1) if deq_scale.ndim > 1 else deq_scale
        fp_weight_bias = module.fp_bias if module.fp_bias is not None else torch.zeros(module.fp_weight.shape[0])
        correction = quant_weight.to(torch.float32).sum(dim=1) * input_offset.to(torch.float32)
        quant_bias = torch.round(fp_weight_bias / deq_scale - correction).to(torch.int32)


def w4a8_two_stage_dynamic(module: qir.W4A8DynamicTwoStageQServeFakeQuantLinear):
    pass
