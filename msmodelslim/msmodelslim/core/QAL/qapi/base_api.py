#  -*- coding: utf-8 -*-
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

from typing import Tuple

import torch

from msmodelslim.core.QAL import PerTensorSymQParam, PerTensorAsymQParam
from msmodelslim.core.QAL.qbase import QDType, QParam, QTensor, QScheme
from msmodelslim.core.QAL.qregistry import QFuncRegistry


@QFuncRegistry.register_api(dispatch_key=Tuple[QDType, QScheme])
def calculate_per_tensor_qparam(
        min_val: torch.Tensor,
        max_val: torch.Tensor,
        q_dtype: QDType,
        q_scheme: QScheme,
) -> [PerTensorSymQParam, PerTensorAsymQParam]:
    return QFuncRegistry.dispatch("calculate_per_tensor_qparam", (q_dtype, q_scheme), min_val, max_val)


@QFuncRegistry.register_api(dispatch_key=Tuple[QDType, QScheme])
def query_support(q_dtype: QDType, q_scheme: QScheme) -> bool:
    """
    查询某种量化组合是否支持。

    Args:
        q_dtype: 量化数据类型
        q_scheme: 量化方案描述

    Returns:
        bool: 量化方式和量化数据类型是否支持
    """

    try:
        QFuncRegistry.dispatch("query_support", None, q_dtype, q_scheme)
    except NotImplementedError:
        return False
    else:
        return True


@QFuncRegistry.register_api(dispatch_key=Tuple[QDType, QScheme])
def quantize(tensor: torch.Tensor, q_param: QParam, q_scheme: QScheme, q_dtype: QDType) -> QTensor:
    """
    量化函数，用于将浮点张量量化为量化张量。
    
    Args:
        tensor: 需要进行量化操作的浮点张量，可以是以下类型:
            torch.float32
            torch.float16

        q_param: 量化过程所需要的量化参数，类型取决于q_scheme
        q_scheme: 量化方案描述
        q_dtype: 目标量化数据类型
        
    Returns:
        QTensor: 量化张量，取决于q_dtype，可以是以下类型:
            QInt8Tensor
            QInt4Tensor

    Note:
        由于实现上的限制，并非所有的入参组合都是合法的，对于非法组合，QFuncRegistry.dispatch()接口将会抛出NotImplementedError异常。
        
    """

    return QFuncRegistry.dispatch("quantize", (q_dtype, q_scheme), tensor, q_param)


@QFuncRegistry.register_api(dispatch_key=Tuple[QDType, QScheme])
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

    return QFuncRegistry.dispatch("dequantize", (q_tensor.q_dtype, q_tensor.q_scheme), q_tensor)


@QFuncRegistry.register_api(dispatch_key=Tuple[QDType, QScheme])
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
