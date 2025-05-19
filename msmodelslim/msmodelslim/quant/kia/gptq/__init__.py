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
import torch
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Union


@lru_cache(maxsize=None)
def get_kia_init_weight_quant_hessian() -> Callable:
    from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.quant_funcs import init_weight_quant_hessian
    return init_weight_quant_hessian


def init_weight_quant_hessian(
                            weight: torch.Tensor,
                            input: torch.Tensor,
                            bit: int = 8,
                            is_sym: bool = True,
                            is_signed: bool = True,
                            integral_zp: bool = True,
                            admm: Optional[bool] = None,
                            mm_tensor: bool = True,
                            fake_quant: bool = True,
                            blocksize: int = 128,
                            percdamp: float = 0.01,
                            group_size: int = -1
):
    return get_kia_init_weight_quant_hessian()( weight=weight,
                                                input=input,
                                                bit=bit,
                                                is_sym=is_sym,
                                                is_signed=is_signed,
                                                integral_zp=integral_zp,
                                                admm=admm,
                                                mm_tensor=mm_tensor,
                                                fake_quant=fake_quant,
                                                blocksize=blocksize,
                                                percdamp=percdamp,
                                                group_size=group_size)