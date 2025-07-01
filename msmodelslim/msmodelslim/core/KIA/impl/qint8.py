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

from msmodelslim.core.QAL import QInt8DType, PerTensorQParam, PerChannelQParam, PerGroupQParam
from msmodelslim.core.QAL.qdtypes.qint8 import QInt8Tensor
from msmodelslim.core.QAL.qregistry import QFuncRegistry


@QFuncRegistry.register(dispatch_key=(QInt8DType, PerTensorQParam), api_name="quantize")
def qint8_per_tensor_quantize(tensor: torch.Tensor, q_param: PerTensorQParam) -> QInt8Tensor:
    raise NotImplementedError("not implemented")


@QFuncRegistry.register(dispatch_key=(QInt8DType, PerTensorQParam), api_name="dequantize")
def qint8_per_tensor_dequantize(q_tensor: QInt8Tensor) -> torch.Tensor:
    raise NotImplementedError("not implemented")


@QFuncRegistry.register(dispatch_key=(QInt8DType, PerChannelQParam), api_name="quantize")
def qint8_per_channel_quantize(tensor: torch.Tensor, q_param: PerChannelQParam) -> QInt8Tensor:
    raise NotImplementedError("not implemented")


@QFuncRegistry.register(dispatch_key=(QInt8DType, PerChannelQParam), api_name="dequantize")
def qint8_per_channel_dequantize(q_tensor: QInt8Tensor) -> torch.Tensor:
    raise NotImplementedError("not implemented")


@QFuncRegistry.register(dispatch_key=(QInt8DType, PerGroupQParam), api_name="quantize")
def qint8_per_group_quantize(tensor: torch.Tensor, q_param: PerGroupQParam) -> QInt8Tensor:
    raise NotImplementedError("not implemented")


@QFuncRegistry.register(dispatch_key=(QInt8DType, PerGroupQParam), api_name="dequantize")
def qint8_per_group_dequantize(q_tensor: QInt8Tensor) -> torch.Tensor:
    raise NotImplementedError("not implemented")
