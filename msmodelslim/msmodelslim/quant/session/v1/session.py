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

from dataclasses import dataclass
from typing import Dict, Optional, List, Any

import torch.nn as nn
from pydantic import BaseModel, InstanceOf, Field, field_serializer, field_validator

from msmodelslim import logger
from msmodelslim.core.base.runner import BaseRunner
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.core.runner.legacy_runner import LegacyRunner
from msmodelslim.quant.model.base import BaseModelAdapter
from msmodelslim.quant.processor.base import SessionBaseProcessor
from msmodelslim.quant.processor.registry import PROCESSOR_REGISTRY, PROCESSOR_CONFIG_REGISTRY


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


@dataclass
class SessionContext:
    config: SessionConfig
    model: nn.Module
    adapter: BaseModelAdapter
    runner: BaseRunner


def _create_processor(session_context: SessionContext, name: str, cfg: BaseModel) -> SessionBaseProcessor:
    processor_cls = PROCESSOR_REGISTRY.get_by_name(name)
    if processor_cls is None:
        raise ValueError(f"Processor for {name} is not found")
    logger.info(f"Create {name} processor with cfg {cfg}")
    kwargs = {
        "adapter": session_context.adapter,
        "runner": session_context.runner,
    }
    return processor_cls(session_context.model, cfg, **kwargs)


def _create_runner(model: nn.Module, model_adapter: BaseModelAdapter) -> BaseRunner:
    try:
        if model_adapter is not None:
            model_adapter.get_decoder_layers()
            return LayerWiseRunner(model)
        return LegacyRunner(model)
    except NotImplementedError:
        logger.warning(f"Can't create layer wise runner, use legacy runner instead")
        return LegacyRunner(model)
    except Exception as e:
        raise e
