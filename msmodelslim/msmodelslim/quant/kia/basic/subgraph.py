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

from torch import nn

class SubGraph:
    
    """
    神经网络模型可以被视作一个超大的计算图，而子图是计算图中的一个子图，通常由一个或多个算子组成。
    
    某些算法只能处理特定的子图结构，如基于Smooth的异常值抑制算法（包括它的诸多改进如AWQ、IterSmooth、FlexSmooth），
    其基于数学上的等价变换，将权重的异常值迁移至其前置的Norm/Linear等模块中，从而达到异常值抑制的目的。
    
    SmoothQuant: NormLinear
    OutlierSuppression+: NormLinear
    Activation-aware Weight Quantization: NormLinear
    IterSmooth: NormLinear/LinearLinear/AttentionVO/MLPUpDown
    CBQ: NormLinear
    FlexSmooth: NormLinear/LinearLinear/AttentionVO/MLPUpDown

    """

    pass

class NormLinear(SubGraph):
    """
    NormLinear代表了如LayerNorm/RMSNorm后直接接Linear的一种子图。
    
    x -> norm -> linear

    其forward形式通常如下：
        x = linear(norm(x))
    """
    
    norm: nn.Module
    linear: nn.Linear
    
class LinearLinear(SubGraph):
    """
    LinearLine代表了如Linear后接Linear的一种子图。

    x -> linear1 -> linear2

    其forward形式通常如下：
        x = linear1(x)
        x = linear2(x)
        
    """
    
    linear1: nn.Linear
    linear2: nn.Linear
    
class AttentionVO(SubGraph):
    """
    AttentionVO代表了如Attention后接Linear的一种子图。
    """

    v_proj: nn.Linear
    o_proj: nn.Linear
    
class MLPUpDown(SubGraph):
    """
    MLPUpDown代表了如MLP后接Linear的一种子图。
    """

    up_proj: nn.Linear
    down_proj: nn.Linear

    