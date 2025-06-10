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


from typing import ClassVar, final, Self, Any

from pydantic import BaseModel, field_validator, Field, ValidationError

from msmodelslim.quant.quantizer.activation.base import ActQuantConfig
from msmodelslim.quant.quantizer.base.const import QuantMethod, QuantScope
from msmodelslim.utils.registry import Registry


@final
class WeightQuantBaseConfig(BaseModel):
    bits: int = 8
    symmetric: bool = True
    signed: bool = True


class WeightQuantMethodConfig(BaseModel):
    """
    权重量化方法配置类
    
    该类定义了权重量化方法的配置，并提供了注册机制以便在子类中注册新的量化方法。
    
    
    """
    REGISTRY: ClassVar[Registry] = Registry[Self]()

    @classmethod
    def from_dict(cls, obj: dict) -> Self:
        if 'type' not in obj:
            raise ValidationError.from_exception_data(
                title=f"WeightQuantMethodConfig's subclass must have a type attribute",
                line_errors=[]
            )

        method_type = obj['type']

        if isinstance(method_type, QuantMethod): method_type = method_type.value

        subclass = WeightQuantMethodConfig.REGISTRY.get_by_name(method_type)

        if subclass is None:
            raise ValidationError.from_exception_data(
                title="Unsupported quant method type: {method_type}",
                line_errors=[]
            )

        return subclass.model_validate(obj)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any):
        super().__pydantic_init_subclass__(**kwargs)

        if 'type' not in cls.model_fields:
            raise TypeError(f"WeightQuantMethodConfig's subclass must have a type field")

        type_field = cls.model_fields['type']

        if not isinstance(type_field.default, QuantMethod):
            raise TypeError(f"WeightQuantMethodConfig's subclass's type field must be a QuantMethod")

        WeightQuantMethodConfig.REGISTRY.register_by_name(type_field.default.value)(cls)


class WeightQuantScopeConfig(BaseModel):
    """
    权重量化范围配置类
    
    该类定义了权重量化范围的配置，并提供了注册机制以便在子类中注册新的量化范围。
    
    
    """
    REGISTRY: ClassVar[Registry] = Registry[Self]()

    @classmethod
    def from_dict(cls, obj: dict):
        if 'type' not in obj:
            raise ValidationError.from_exception_data(
                title=f"WeightQuantScopeConfig's subclass must have a type attribute",
                line_errors=[]
            )

        scope_type = obj['type']

        if isinstance(scope_type, QuantScope): scope_type = scope_type.value

        subclass = WeightQuantScopeConfig.REGISTRY.get_by_name(scope_type)

        if subclass is None:
            raise ValidationError.from_exception_data(
                title=f"Unsupported quant method type: {scope_type}",
                line_errors=[]
            )

        return subclass.model_validate(obj)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any):
        super().__pydantic_init_subclass__(**kwargs)

        if 'type' not in cls.model_fields:
            raise TypeError(f"WeightQuantScopeConfig's subclass must have a type field")

        type_field = cls.model_fields['type']

        if not isinstance(type_field.default, QuantScope):
            raise TypeError(f"WeightQuantScopeConfig's subclass's type field must be a QuantScope")

        WeightQuantScopeConfig.REGISTRY.register_by_name(type_field.default.value)(cls)


class PerTensorWeightQuantConfig(WeightQuantScopeConfig):
    type: QuantScope = QuantScope.PER_TENSOR


class PerChannelWeightQuantConfig(WeightQuantScopeConfig):
    type: QuantScope = QuantScope.PER_CHANNEL


class PerGroupWeightQuantConfig(WeightQuantScopeConfig):
    type: QuantScope = QuantScope.PER_GROUP
    group_size: int = 0


class WeightQuantConfig(BaseModel):
    base: WeightQuantBaseConfig = Field(default=WeightQuantBaseConfig())
    scope: WeightQuantScopeConfig
    method: WeightQuantMethodConfig

    @field_validator('method', mode='before')
    @classmethod
    def validate_method(cls, v):
        return WeightQuantMethodConfig.from_dict(v)

    @field_validator('scope', mode='before')
    @classmethod
    def validate_scope(cls, v):
        return WeightQuantScopeConfig.from_dict(v)


class LinearQuantConfig(BaseModel):
    a_cfg: ActQuantConfig
    w_cfg: WeightQuantConfig
