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

from abc import ABC, abstractmethod

import torch

from .quantizer import Quantizer
from .qparam import QParam


class QParamSearcher(ABC):
    """
    量化参数搜索器，用于搜索量化参数。
    """

    @abstractmethod
    def search(self, x: torch.Tensor, quantizer: Quantizer) -> QParam:
        pass


class HQQSearcher(QParamSearcher):
    """
    HQQ量化参数搜索器，使用HQQ算法搜索量化参数。
    """

    def search(self, x: torch.Tensor, quantizer: Quantizer) -> QParam:
        raise NotImplementedError(f"QParamSearcher {self.__class__.__name__} does not implement search method")


class GPTQSearcher(QParamSearcher):
    """
    GPTQ量化参数搜索器，使用GPTQ算法搜索量化参数。
    """

    def search(self, x: torch.Tensor, quantizer: Quantizer) -> QParam:
        raise NotImplementedError(f"QParamSearcher {self.__class__.__name__} does not implement search method")