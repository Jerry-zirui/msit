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


from abc import abstractmethod
from typing import Dict, Any

import torch


class QIR:
    """
    量化中间表示，用于存储量化结果，定义了一个稳定的量化中间表示。
    从某种程度上来说，QIR是对torch.Tensor所支持的数据类型的一种拓展，如torch.qint8。
    然而某些量化可能并不能够使用单个Tensor进行描述，可能需要引入多个Tensor，或是添加一些额外信息。
    """

    @abstractmethod
    def meta_info(self) -> Dict[str, Any]:
        """
        返回量化中间表示的元信息。
        """
        pass

    @abstractmethod
    def tensor_map(self) -> Dict[str, torch.Tensor]:
        """
        返回量化中间表示的tensor映射。
        """
        pass


class TensorQIR(QIR):
    """
    量化中间表示，用于存储量化结果，使用torch.Tensor存储量化结果。
    """
    torch_dtype: torch.dtype
    value: torch.Tensor

    def meta_info(self) -> Dict[str, Any]:
        return {
            "type": self.__class__.__name__,
        }

    def tensor_map(self) -> Dict[str, torch.Tensor]:
        return {
            "value": self.value,
        }


class Int8QIR(TensorQIR):
    """
    8-bit量化中间表示，用于存储8-bit量化结果，使用8-bit tensor存储8-bit数值。
    """
    torch_dtype: torch.dtype = torch.int8
    value: torch.Tensor


class Int4QIR(TensorQIR):
    """
    4-bit量化中间表示，用于存储4-bit量化结果，使用8-bit tensor存储4-bit数值。
    """
    torch_dtype: torch.dtype = torch.int8
    value: torch.Tensor


class FP8E4M3QIR(TensorQIR):
    """
    FP8E4M3量化中间表示，用于存储FP8E4M3量化结果，使用FP8E4M3 tensor存储FP8E4M3数值。
    """
    torch_dtype: torch.dtype = torch.float8_e4m3fn
    value: torch.Tensor

class FP8E5M2QIR(TensorQIR):
    """
    FP8E5M2量化中间表示，用于存储FP8E5M2量化结果，使用FP8E5M2 tensor存储FP8E5M2数值。
    """
    torch_dtype: torch.dtype = torch.float8_e5m2
    value: torch.Tensor