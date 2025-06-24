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

from typing import Tuple, Type

import torch

from QAL.qbase import QDType
from QAL.qbase import QParam, QTensor
from QAL.qregistry import QFuncRegistry


@QFuncRegistry.register_api(dispatch_key=Tuple[Type[QDType], Type[QParam]])
def quantize(tensor: torch.Tensor, q_param: QParam, q_dtype: QDType) -> QTensor:
    """
    量化函数，用于将浮点张量量化为量化张量。
    
    Args:
        tensor: 需要进行量化操作的浮点张量，可以是以下类型:
            torch.float32
            torch.float16
            torch.bfloat16
        
        q_param: 量化过程所需要的量化参数，可以是以下类型:
            PerTensorQParam
            PerChannelQParam
            PerGroupQParam

        q_dtype: 目标量化数据类型, 可以是以下类型:
            QInt8DType
            QInt4DType
        
    Returns:
        QTensor: 量化张量，取决于q_dtype，可以是以下类型:
            QInt8Tensor
            QInt4Tensor
        
    Note:
        由于实现上的限制，并非所有的入参组合都是合法的，对于非法组合，QFuncRegistry.dispatch()接口将会抛出NotImplementedError异常。
        
    """

    return QFuncRegistry.dispatch("quantize", (type(q_dtype), type(q_param)), tensor, q_param, q_dtype)


@QFuncRegistry.register_api(dispatch_key=Tuple[Type[QDType], Type[QParam]])
def dequantize(q_tensor: QTensor) -> torch.Tensor:
    """
    反量化函数，用于将量化张量反量化为浮点张量。
    
    Args:
        q_tensor: 使用quantize接口所创建的量化张量，可以是以下类型:
            QInt8Tensor
            QInt4Tensor

    Returns:
        torch.Tensor: 反量化后的浮点张量，dtype/shape与输入的q_tensor.src_dtype/shape一致。
    """

    return QFuncRegistry.dispatch("dequantize", (type(q_tensor.q_dtype), type(q_tensor.q_param)), q_tensor)


@QFuncRegistry.register_api(dispatch_key=Tuple[Type[QDType], Type[QParam]])
def fake_quantize(tensor: torch.Tensor, q_param: QParam, q_dtype: QDType) -> torch.Tensor:
    """
    伪量化函数，将浮点张量以特定的量化参数进行量化然后反量化后，返回一个与输入张量shape/dtype一致的新张量。
    
    Args:
        tensor: 浮点张量, 类型与quantize()接口保持一致
        q_param: 量化参数, 类型与quantize()接口保持一致
        q_dtype: 量化数据类型, 类型与quantize()接口保持一致

    Returns:
        torch.Tensor: 伪量化后的浮点张量，dtype/shape与输入的tensor一致，与输入张量不共享存储空间。
    """

    q_tensor = quantize(tensor, q_param, q_dtype)
    return q_tensor.dequantize()


@QFuncRegistry.register_api(dispatch_key=Type[QDType])
def hqq_search(tensor: torch.Tensor, q_dtype: QDType) -> QParam:
    """
    
    HQQ量化参数搜索函数，使用HQQ算法搜索量化参数。
    
    Args:
        tensor: 浮点张量
        q_dtype: 量化数据类型

    Returns:
        QParam: 量化参数
    """
    return QFuncRegistry.dispatch("hqq_search", (type(q_dtype)), tensor)


@QFuncRegistry.register_api(dispatch_key=Type[QDType])
def gptq_search(tensor: torch.Tensor, q_dtype: QDType) -> QParam:
    """
    GPTQ量化参数搜索函数，使用GPTQ算法搜索量化参数。
    
    Args:
        tensor: 浮点张量
        q_dtype: 量化数据类型

    Returns:
        QParam: 量化参数
    """

    return QFuncRegistry.dispatch("gptq_search", (type(q_dtype)), tensor)
