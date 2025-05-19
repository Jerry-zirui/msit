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


@lru_cache(maxsize=None)
def get_kia_init_weight_quant_normal() -> Callable:
    from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_funcs import init_weight_quant_normal
    return init_weight_quant_normal


def init_weight_quant_normal(weight: torch.Tensor,
                             bits: int = 8,
                             is_sym=True,
                             is_signed: bool = True,
                             intergral_zp=True,
                             admm=None,
                             round_opt=False,
                             mm_tensor=True,
                             fake_quant=True,
                             hqq=False,
                             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    初始化权重量化
    
    参数:
        weight: 权重张量
        bits: 量化的位数
        is_sym: 是否是对称量化
        is_signed: 是否是有符号量化
        intergral_zp: 是否使用整数零点
        admm: 是否使用ADMM算法
        round_opt: 是否使用四舍五入
        mm_tensor: 是否使用PerTensor量化
        fake_quant: 是否使用伪量化
        hqq: 是否使用HQQ算法
    返回值:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: 分别是量化后的权重，反量化后的权重，量化比例因子，量化零点
    """
    return get_kia_init_weight_quant_normal()(weight, bits, is_sym, is_signed, intergral_zp, admm, round_opt, mm_tensor,
                                              fake_quant, hqq)