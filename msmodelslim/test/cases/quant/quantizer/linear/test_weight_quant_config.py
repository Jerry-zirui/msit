#  -*- coding: utf-8 -*-
#  Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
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

from typing import Optional

import pytest
from pydantic import Field, ValidationError
from pydantic_core import PydanticCustomError

from msmodelslim.quant.quantizer.base.const import QuantMethod
from msmodelslim.quant.quantizer.linear.config import (
    AutoWeightMethod
)


class TestWeightQuantMethodConfig(AutoWeightMethod):
    type: QuantMethod = Field(default=QuantMethod.MINMAX, frozen=True)
    required_int_field: int = Field(default=1)
    optional_int_field: Optional[int] = Field(default=None)


@pytest.mark.parametrize("valid_method_config_dict", [
    {"type": QuantMethod.MINMAX, "required_int_field": 1},
    {"type": QuantMethod.MINMAX.value, "required_int_field": 1},
    {"type": QuantMethod.MINMAX, "required_int_field": 1, "optional_int_field": 2},
    {"type": QuantMethod.MINMAX.value, "required_int_field": 1, "optional_int_field": 2},
])
def test_method_config_creation_with_dict(valid_method_config_dict):
    """测试通过字典创建方法配置"""
    AutoWeightMethod.from_dict(valid_method_config_dict)


@pytest.mark.parametrize("invalid_method_config_dict, error_type, error_message", [
    ({"type": "invalid_type"}, PydanticCustomError, "invalid auto config type"),
    ({"type": ""}, PydanticCustomError, "invalid auto config type"),
    ({"type": None}, PydanticCustomError, "invalid auto config type"),
    ({}, ValidationError, "missing"),
])
def test_method_config_creation_with_invalid_type_throw_error(invalid_method_config_dict, error_type, error_message):
    """测试使用无效类型创建方法配置"""
    with pytest.raises(error_type, match=error_message):
        AutoWeightMethod.model_validate(invalid_method_config_dict)


def test_method_config_creation_without_type():
    """测试创建缺少类型字段的方法配置"""
    with pytest.raises(ValueError):
        AutoWeightMethod.model_validate({})


def test_method_config_serialization():
    """测试方法配置的序列化"""
    config = AutoWeightMethod.model_validate({"type": QuantMethod.MINMAX.value})
    config_dict = config.model_dump()
    assert config_dict["type"] == QuantMethod.MINMAX.value
