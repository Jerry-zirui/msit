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

from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field
from typing_extensions import Self, Literal

from msmodelslim.app.base.quant_config import BaseQuantConfig
from msmodelslim.quant.processor.base import AutoProcessorConfigList
from .save import AscendV1Config
from .save.saver import AutoSaverConfigList
from .quant_config import ModelslimV1QuantConfig, ModelslimV1ServiceConfig


# 多模态基础配置
class MultiModalConfig(BaseModel):
    capture_mode: Literal["args", "kwargs", "timestep"] = Field(default="args")
    dump_data_dir: str = Field(default="./dump_data")
    override_config_path: Optional[str] = Field(default=None)


class MultiModalServiceConfig(ModelslimV1ServiceConfig):
    multimodal_config: MultiModalConfig = Field(default_factory=MultiModalConfig)


@dataclass
class MultiModalModelslimV1QuantConfig(ModelslimV1QuantConfig):
    """支持多模态的量化配置类"""
    spec: MultiModalServiceConfig  # 使用新的多模态配置

    @classmethod
    def from_base(cls, quant_config: BaseQuantConfig) -> Self:
        return cls(
            apiversion=quant_config.apiversion,
            metadata=quant_config.metadata,
            spec=load_specific_config(quant_config.spec),
        )


def load_specific_config(yaml_spec: object) -> MultiModalServiceConfig:
    """Load specific configuration from YAML spec"""
    if not isinstance(yaml_spec, dict):
        raise ValueError("task spec must be dict")
    return MultiModalServiceConfig.model_validate(yaml_spec)
