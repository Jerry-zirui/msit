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

from typing import Type, Tuple

from msmodelslim.core.KIA.manager import KIAManager
from msmodelslim.core.QAL.qregistry import QFuncRegistry
from msmodelslim.core.QAL.qtypes import Subgraph, SmoothQuantConfig, SmoothContext, IterSmoothConfig


@KIAManager.mark_require_version(min_version="1.0.0")
@QFuncRegistry.register_api(dispatch_key=Tuple[Type[Subgraph], int])
def smooth_quant(subgraph: Subgraph, config: SmoothQuantConfig, context: SmoothContext) -> None:
    """
    使用HQQ算法进行smooth量化
    
    Args:
        subgraph: 应用异常值抑制算法的子图，支持以下类型：
            NormLinearSubgraph
        config: SmoothQuant算法配置
        context: 上下文，用于输入激活的smooth_scale，并记录权重的smooth_scale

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
                                  *(subgraph, config, context))


@KIAManager.mark_require_version(min_version="1.0.0")
@QFuncRegistry.register_api(dispatch_key=Tuple[Type[Subgraph], int])
def iter_smooth(subgraph: Subgraph, config: IterSmoothConfig, context: SmoothContext) -> None:
    """
    使用iter_smooth算法进行异常值抑制
    
    Args:
        subgraph: 应用iter_smooth算法的子图，支持以下类型：
            NormLinearSubgraph
            LinearLinearSubgraph
            OVSubgraph
            UpDownSubgraph
        config: IterSmooth算法配置
        context: 上下文，用于输入激活的smooth_scale，并记录权重的smooth_scale
        
    Returns:
        None: 无返回值
        
    """
    return QFuncRegistry.dispatch("iter_smooth",
                                  (type(subgraph), config.version),
                                  *(subgraph, config, context))
