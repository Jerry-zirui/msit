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
from typing import Dict, Optional, List, Any

from pydantic import BaseModel, InstanceOf, Field, field_validator, field_serializer

from msmodelslim.quant.processor.registry import PROCESSOR_CONFIG_REGISTRY


class SessionConfig(BaseModel):
    processor_cfg_map: Dict[str, InstanceOf[BaseModel]] = Field(default_factory=dict)
    calib_data: Optional[List[Any]] = Field(default=None, exclude=True)

    @field_validator('processor_cfg_map', mode='before')
    @classmethod
    def validate_processor_cfg_map(cls, v):
        if isinstance(v, dict):
            return {k: PROCESSOR_CONFIG_REGISTRY.get_by_name(k).model_validate(val)
                    for k, val in v.items()}
        return v

    @field_serializer('processor_cfg_map')
    @classmethod
    def serialize_processor_cfg_map(cls, v):
        return {k: v.model_dump() for k, v in v.items()}
