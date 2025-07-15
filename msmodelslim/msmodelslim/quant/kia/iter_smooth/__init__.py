#  -*- coding: utf-8 -*-
#  Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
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

from functools import lru_cache
from typing import Callable, Dict, List, Optional, Union

import torch
from torch import nn

from msmodelslim.pytorch.llm_ptq.anti_outlier.config import AntiOutlierConfig


@lru_cache(maxsize=None)
def get_kia_iter_smooth() -> Callable:
    """
    Get the KIA iter_smooth function with caching.
    
    Returns:
        The cached iter_smooth function from anti_utils
    """
    from msmodelslim.pytorch.llm_ptq.anti_outlier.anti_utils import iter_smooth as kia_iter_smooth
    return kia_iter_smooth


def iter_smooth(
        layer_norm: nn.Module,
        linears: Union[nn.Module, List[nn.Module]],
        statis: Dict[str, torch.Tensor],
        num_attention_heads: int,
        cfg: Optional[AntiOutlierConfig] = None,
        smooth_kwargs: Optional[Dict] = None
    ) -> None:
    """
    Apply iterative smoothing to the model layers.
    
    Args:
        layer_norm: The normalization layer
        linears: Linear layer(s) to smooth
        statis: Statistics dictionary
        num_attention_heads: Number of attention heads
        cfg: Anti-outlier configuration
        smooth_kwargs: Additional keyword arguments for smoothing
        
    Returns:
        None
    """
    cfg = cfg or AntiOutlierConfig(anti_method="m4")
    smooth_kwargs = smooth_kwargs or {}
    kia_smooth_func = get_kia_iter_smooth()
    return kia_smooth_func(cfg, layer_norm, linears, statis, num_attention_heads, **smooth_kwargs)
