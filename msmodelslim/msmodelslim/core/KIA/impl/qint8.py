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
from msmodelslim.core.QAL.qbase import QDType, QTensor, QScheme, QScope, QParam
from msmodelslim.core.QAL.qregistry import QFuncRegistry

@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_TENSOR, False)), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_TENSOR, True)), api_name="quantize")
def qint8_per_tensor_sym_quantize(tensor: torch.Tensor, q_param: QParam) -> QTensor:
    raise NotImplementedError("not implemented")

@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_TENSOR, False)), api_name="dequantize")
@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_TENSOR, True)), api_name="dequantize")
def qint8_per_tensor_sym_dequantize(q_tensor: QTensor) -> torch.Tensor:
    raise NotImplementedError("not implemented")

@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_CHANNEL, False)), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_CHANNEL, True)), api_name="quantize")
def qint8_per_channel_sym_quantize(tensor: torch.Tensor, q_param: QParam) -> QTensor:
    raise NotImplementedError("not implemented")

@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_CHANNEL, False)), api_name="dequantize")
@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_CHANNEL, True)), api_name="dequantize")
def qint8_per_channel_sym_dequantize(q_tensor: QTensor) -> torch.Tensor:
    raise NotImplementedError("not implemented")

@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_GROUP, False)), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_GROUP, True)), api_name="quantize")
def qint8_per_group_sym_quantize(tensor: torch.Tensor, q_param: QParam) -> QTensor:
    raise NotImplementedError("not implemented")

@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_GROUP, False)), api_name="dequantize")
@QFuncRegistry.register(dispatch_key=(QDType.INT8, QScheme(QScope.PER_GROUP, True)), api_name="dequantize")
def qint8_per_group_sym_dequantize(q_tensor: QTensor) -> torch.Tensor:
    raise NotImplementedError("not implemented")
