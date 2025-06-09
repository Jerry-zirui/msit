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

from pydantic import BaseModel, InstanceOf

from msmodelslim.utils.registry import Registry
from msmodelslim.quant.quantizer.activation.base import ActQuantConfig
from msmodelslim.quant.quantizer.base.const import QuantMethod, QuantScope


class WeightQuantBaseConfig(BaseModel):
    bits: int = 8
    symmetric: bool = True
    signed: bool = True


class WeightQuantMethodConfig(BaseModel):
    
    def __init_subclass__(cls, type: QuantMethod, *args, **kwargs):
        super().__init_subclass__(*args, **kwargs)
        QUANT_METHOD_CONFIG_REGISTRY.register(cls, type.value)

class WeightQuantScopeConfig(BaseModel):
    def __new__(cls, type: QuantScope, *args, **kwargs):
        return QUANT_SCOPE_CONFIG_REGISTRY.get_by_name(type.value)(*args, **kwargs)


class WeightQuantConfig(BaseModel):
    base: InstanceOf[WeightQuantBaseConfig]
    scope: InstanceOf[WeightQuantScopeConfig]
    method: InstanceOf[WeightQuantMethodConfig]


QUANT_METHOD_CONFIG_REGISTRY = Registry[WeightQuantMethodConfig]
QUANT_SCOPE_CONFIG_REGISTRY = Registry[WeightQuantScopeConfig]

class LinearQuantConfig(BaseModel):
    a_cfg: ActQuantConfig
    w_cfg: WeightQuantConfig
