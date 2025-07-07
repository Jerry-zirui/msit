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

from dataclasses import dataclass
from enum import Enum

import torch

from .qregistry import QFuncRegistry


class QDType(Enum):
    INT8 = "int8"
    INT4 = "int4"

    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"

    MX_FP8 = "mx_fp8"
    MX_FP4 = "mx_fp4"

    NV_FP8 = "nv_fp8"
    NV_FP4 = "nv_fp4"

    HI_FP8 = "hi_fp8"
    HI_FP4 = "hi_fp4"

    PLACEHOLDER = "placeholder"


class QScope(Enum):
    PER_TENSOR = "per_tensor"
    PER_CHANNEL = "per_channel"
    PER_GROUP = "per_group"
    PER_BLOCK = "per_block"
    PER_TOKEN = "per_token"

    PLACEHOLDER = "placeholder"


@dataclass
class QScheme:
    scope: QScope
    symmetric: bool


class QParam:
    """

    A class placeholder for quantization parameters.

    The specific quantization parameters are defined in the concrete subclass.

    """

    pass


class QTensorStorage:
    """

    A class placeholder for quantization storage.

    The specific quantization storage are defined in the concrete subclass.

    """

    pass


class QTensor:
    """
    量化张量，用于存储量化结果，类似于torch.Tensor对于数据类型的一种拓展，如torch.qint8，但torch
    所支持的数据类型有限，且迭代计划与本项目不匹配，因此需要引入一个新的抽象层，以自由地支持数据类型的拓展。
    
    在torch的文档中，对于torch.qint8的描述如下：
    
    "qint8 is a quantized tensor type which represents a compressed floating point tensor, it has an underlying int8 data layer, a scale, a zero_point and a qscheme"
    """

    def __init__(
            self,
            q_dtype: QDType,
            q_scheme: QScheme,
            q_param: QParam,
            q_storage: QTensorStorage
    ):
        self.q_dtype = q_dtype
        self.q_scheme = q_scheme
        self.q_param = q_param
        self.q_storage = q_storage

    def dequantize(self) -> torch.Tensor:
        return QFuncRegistry.dispatch("dequantize", (type(self.q_dtype), type(self.q_scheme)), self)
