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

from typing import List, Any, Optional

from pydantic import BaseModel, field_validator

from msmodelslim.quant.processor.base import AutoProcessorConfig


class ProcessorGroupConfig(BaseModel):
    name: str
    configs: List[AutoProcessorConfig]

    @field_validator('configs', mode='before')
    @classmethod
    def validate_configs(cls, v: Any) -> List[AutoProcessorConfig]:
        if isinstance(v, list):
            validated_configs = []
            for item in v:
                if isinstance(item, dict):
                    # 如果是字典，使用 AutoProcessorConfig 的 model_validate
                    validated_configs.append(AutoProcessorConfig.model_validate(item))
                elif issubclass(item, AutoProcessorConfig):
                    # AutoProcessorConfig类没有意义，子类才有意义
                    validated_configs.append(item)
                else:
                    raise ValueError(f"Invalid config item type: {type(item)}")
            return validated_configs
        return v


class MultiModalConfig(BaseModel):
    capture_mode: str
    dump_data_dir: str
    override_config_path: str


class SessionCfg(BaseModel):
    processor_groups: List[ProcessorGroupConfig]
    multimodal_config: Optional[MultiModalConfig] = None

