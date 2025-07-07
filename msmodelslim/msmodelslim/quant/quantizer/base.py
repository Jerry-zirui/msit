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
from typing import Tuple, Self, Optional, Dict, Any

import torch
from pydantic import BaseModel
from torch import nn

from msmodelslim.core.QAL import QTensor
from msmodelslim.core.QAL.qregistry import QABCRegistry
from msmodelslim.utils.auto_config import BaseAutoConfig


class QConfig(BaseModel):
    dtype: str
    scope: str
    method: str
    symmetric: bool
    ext: Dict[str, Any]


class AutoQConfig(BaseAutoConfig):
    type: str


@QABCRegistry.register_abc(dispatch_key=Tuple[str, str, str, bool])
class AutoActQuantizer(nn.Module):

    @classmethod
    def from_config(cls, config: QConfig) -> Self:
        return QABCRegistry.create(
            abc_name=AutoActQuantizer.__name__,
            dispatch_key=(config.scope, config.dtype, config.symmetric, config.method),
            config=config
        )

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass


@QABCRegistry.register_abc(dispatch_key=Tuple[str, str, str, bool])
class AutoWeightQuantizer(nn.Module):

    @classmethod
    def from_config(cls, config: QConfig) -> Self:
        return QABCRegistry.create(
            AutoWeightQuantizer.__name__,
            (config.scope, config.dtype, config.symmetric, config.method),
            config
        )

    @abstractmethod
    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        对权重进行量化和反量化
        
        Args:
            x: 激活值
        
        Returns:
            torch.Tensor: 量化然后反量化后的激活值，与init_weight所提供的权重shape/dtype相同
        """

        pass

    @abstractmethod
    def init_weight(self, weight: torch.Tensor | QTensor, bias: Optional[torch.Tensor] = None) -> None:
        """
        初始化权重Tensor

        Args:
            bias: 偏移
            weight: 权重

        Returns:
            None
        """

        pass

    @abstractmethod
    def quantize(self, x: Optional[torch.Tensor] = None) -> QTensor:
        """
        仅对权重进行量化操作

        Args:
            x: 输入的激活值，可选值，由实现决定是否必要

        Returns:
            QTensor: 量化后的权重   
        """

        pass


@QABCRegistry.register_abc(dispatch_key=Tuple[str])
class AutoLinearQuantizer(nn.Module):

    @classmethod
    def from_config(cls, config: AutoQConfig) -> Self:
        return QABCRegistry.create(
            AutoLinearQuantizer.__name__,
            (config.scope, config.dtype, config.symmetric, config.method),
            config
        )

    @abstractmethod
    def setup(self, linear: nn.Linear):
        pass

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass
