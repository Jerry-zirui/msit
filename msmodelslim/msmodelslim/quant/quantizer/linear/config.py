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


from pydantic import BaseModel, Field

from msmodelslim.quant.quantizer.activation.base import ActQuantConfig
from msmodelslim.quant.quantizer.base.const import QuantMethod, QuantScope
from msmodelslim.utils.auto_config import BaseAutoConfig


class WeightQuantBaseConfig(BaseModel):
    bits: int = 8
    symmetric: bool = True
    signed: bool = True


class AutoWeightMethod(BaseAutoConfig):
    type: QuantMethod


class AutoWeightScope(BaseAutoConfig):
    type: QuantScope


class PerTensorWeightQuantConfig(AutoWeightScope):
    type: QuantScope = QuantScope.PER_TENSOR


class PerChannelWeightQuantConfig(AutoWeightScope):
    type: QuantScope = QuantScope.PER_CHANNEL


class PerGroupWeightQuantConfig(AutoWeightScope):
    type: QuantScope = QuantScope.PER_GROUP
    group_size: int = 0


class WeightQuantConfig(BaseModel):
    base: WeightQuantBaseConfig = Field(default=WeightQuantBaseConfig())
    scope: AutoWeightScope
    method: AutoWeightMethod


class LinearQuantConfig(BaseModel):
    a_cfg: ActQuantConfig
    w_cfg: WeightQuantConfig
