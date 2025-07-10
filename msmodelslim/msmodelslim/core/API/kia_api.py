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

import copy
from dataclasses import dataclass
from typing import Type, List, Union

import torch
import torch.nn as nn

from msmodelslim.core.KIA.manager import KIAManager
from msmodelslim.core.QAL.qbase import QDType, QParam, QScheme
from msmodelslim.core.QAL.qregistry import QFuncRegistry


class Subgraph:
    pass


class NormBias(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module
        self.weight = nn.Parameter(copy.deepcopy(module.weight))
        if not hasattr(module, "weight"):
            raise AttributeError(f"norm_class {module.__class__.__name__} don't have weight variable.")
        hidden_size = module.weight.size(0)
        self.bias = nn.Parameter(torch.zeros(hidden_size).to(module.weight.device))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.module(hidden_states)
        hidden_states += self.bias
        return hidden_states


@dataclass
class NormLinearSubgraph(Subgraph):
    """
    
    该子图可以用以下计算公式表示：

    y = linear(norm(x))
    
    其中，norm是归一化层，linear是线性层。
    
    目前支持以下归一化：
    - nn.LayerNorm
    - NormBias
    - Multiplier
    
    """

    norm: nn.Module
    linear: Union[nn.Linear, List[nn.Linear]]


@dataclass
class SmoothQuantConfig:
    version: int = 1
    alpha: float = 0.5


@KIAManager.require_version(min_version="1.0.0")
@QFuncRegistry.register_api(dispatch_key=(Type[Subgraph], int))
def smooth_quant(subgraph: Subgraph, config: SmoothQuantConfig) -> None:
    """
    使用HQQ算法进行smooth量化
    
    Args:
        subgraph: 应用异常值抑制算法的子图，支持以下类型：
            NormLinearSubgraph
        config: SmoothQuant算法配置

    Returns:
        None: 无返回值
        
    Note：
    
        SmoothQuant算法通过在激活和权重之前进行等价缩放以抑制异常值。
        
        原始计算：$Y = X \\cdot W$，其中$X$是激活值，$W$是权重。
        
        引入缩放因子：$Y = (X \\cdot S^{-1}) \\cdot (S \\cdot W)$
        
        其中$S$是对角矩阵，用于平衡激活值$X$和权重$W$的数值分布，使量化误差最小化。
    
        关于smooth_quant算法的更多细节，可以参考我们的算法文档。
    """

    return QFuncRegistry.dispatch("smooth_quant",
                                  (type(subgraph), config.version),
                                  subgraph, config)


class AWQConfig:
    version: int = 1


class OSPlusConfig:
    version: int = 1


@KIAManager.require_version(min_version="1.0.0")
@QFuncRegistry.register_api(dispatch_key=(Type[Subgraph], int))
def os_plus(subgraph: Subgraph, config: OSPlusConfig) -> QParam:
    """
    使用OS+算法进行异常值抑制
    
    Args:
        subgraph: 应用异常值抑制算法的子图，支持以下类型：
            NormLinearSubgraph
        config: OS+算法配置
        
    Returns:
        None: 无返回值
    """
    return QFuncRegistry.dispatch("os_plus",
                                  (type(subgraph), config.version),
                                  subgraph, config)


@KIAManager.require_version(min_version="1.0.0")
@QFuncRegistry.register_api(dispatch_key=(Type[Subgraph], int))
def awq(subgraph: Subgraph, config: AWQConfig) -> None:
    """
    使用AWQ算法进行量化
    
    Args:
        subgraph: 应用AWQ算法的子图，支持以下类型：
            NormLinearSubgraph
        config: AWQ算法配置

    Returns:
        None: 无返回值
        
    Note:
        
    """
    return QFuncRegistry.dispatch("awq",
                                  (type(subgraph), config.version),
                                  subgraph, config)


class IterSmoothConfig:
    version: int = 1
    alpha: float


class LinearLinearSubgraph:
    linear1: nn.Linear
    linear2: nn.Linear


@KIAManager.require_version(min_version="1.0.0")
@QFuncRegistry.register_api(dispatch_key=(Type[Subgraph], int))
def iter_smooth(subgraph: Subgraph, config: IterSmoothConfig) -> None:
    """
    使用AWQ算法搜索量化参数
    
    Args:
        subgraph: 应用AWQ算法的子图，支持以下类型：
            NormLinearSubgraph
            LinearLinearSubgraph
        config: AWQ算法配置
        
    Returns:
        None: 无返回值
        
    """
    return QFuncRegistry.dispatch("awq_search",
                                  (type(subgraph), config.version),
                                  subgraph, config)


class HQQConfig:
    version: int = 1


@KIAManager.require_version(min_version="1.0.0")
@QFuncRegistry.register_api(dispatch_key=(QDType, QScheme, int))
def hqq_search(tensor: torch.Tensor, config: HQQConfig, scheme: QScheme, q_dtype: QDType) -> QParam:
    """
    使用HQQ算法搜索量化参数
    
    Args:
        tensor: 输入张量，支持以下数据类型：
            torch.float32
            torch.float16
            torch.bfloat16
            torch.int8
        config: HQQ算法配置
        scheme: 量化方式描述
        q_dtype: 量化数据类型
    

    Returns:
        QParam: 量化参数，与q_param_placeholder类型相同
        
    Note:
        并非所有的入参组合都是合法的，对于非法组合，QFuncRegistry.dispatch()接口将会抛出NotImplementedError异常。
        
        如果不想处理异常，可以先调用QFuncRegistry.has_dispatch()查询是否存在对应的实现。
        
    """

    return QFuncRegistry.dispatch("hqq_search",
                                  (q_dtype, scheme, config.version),
                                  tensor, config, scheme, q_dtype)


class GPTQConfig:
    version: int = 1


@KIAManager.require_version(min_version="1.0.0")
@QFuncRegistry.register_api(dispatch_key=(QDType, QScheme, int))
def gptq_search(
        tensor: torch.Tensor,
        config: GPTQConfig,
        scheme: QScheme,
        q_dtype: QDType
) -> [QParam, torch.Tensor]:
    """
    使用GPTQ算法搜索量化参数

    Args:
        tensor: 输入张量，支持以下数据类型：
            torch.float32
            torch.float16
            torch.bfloat16
            torch.int8
        config: GPTQ算法配置
        scheme: 量化方式描述
        q_dtype: 量化数据类型

    Returns:
        QParam: 量化参数，与q_param_placeholder类型相同
        torch.Tensor: 微调后的权重

    Note:
        并非所有的入参组合都是合法的，对于非法组合，QFuncRegistry.dispatch()接口将会抛出NotImplementedError异常。
        
        如果不想处理异常，可以先调用QFuncRegistry.has_dispatch()查询是否存在对应的实现。
        
    """

    return QFuncRegistry.dispatch("gptq_search",
                                  (q_dtype, scheme, config.version),
                                  tensor, config, scheme, q_dtype)
