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

from .qregistry import QFuncRegistry


class QDType:
    name: str
    bit_width: int

    def __repr__(self):
        return f"{self.name}"


class QParam:
    symmetric: bool


class QTensor:
    """
    量化张量，用于存储量化结果，类似于torch.Tensor对于数据类型的一种拓展，如torch.qint8，但torch
    所支持的数据类型有限，且迭代计划与本项目不匹配，因此需要引入一个新的抽象层，以自由地支持数据类型的拓展。
    
    在torch的文档中，对于torch.qint8的描述如下：
    
    "qint8 is a quantized tensor type which represents a compressed floating point tensor, it has an underlying int8 data layer, a scale, a zero_point and a qscheme"
    
    QTensor也有着相似的定位，不同的是我们对它进行了一定程度的拓展，同时构建了一个Python侧的继承体系与其他API进行交互。
    
    """

    src_shape: torch.Size
    src_dtype: torch.dtype
    q_param: QParam
    q_dtype: QDType

    def dequantize(self) -> torch.Tensor:
        return QFuncRegistry.dispatch("dequantize", (type(self.q_dtype), type(self.q_param)), self)
