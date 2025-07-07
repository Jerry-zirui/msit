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

from typing import Optional, Type

from pydantic import BaseModel, Field, ConfigDict
from torch import nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.llm_ptq_utils import QuantType
from msmodelslim.quant.processor.base import SessionBaseProcessor
from msmodelslim.quant.quantizer.base import AutoLinearQuantizer, AutoQConfig
from msmodelslim.utils.config_map import ConfigSet


class LinearQuantProcessor(SessionBaseProcessor):
    def __init__(
            self,
            model: nn.Module,
            config: AutoQConfig,
            include: Optional[ConfigSet[str]] = None,
            exclude: Optional[ConfigSet[str]] = None,
            target: Optional[Type] = None,
    ):
        super().__init__(model)
        self.config = config
        self.target = target if target else nn.Linear
        self.include = include if include else ConfigSet(["*"])
        self.exclude = exclude if exclude else ConfigSet([])

    def is_data_free(self) -> bool:
        return False

    def preprocess(self, request: BatchProcessRequest) -> None:
        self._install_quantizer(request.name, request.module)

    def postprocess(self, request: BatchProcessRequest) -> None:
        self._deploy(request.name, request.module)

    def _install_quantizer(self, prefix: str, module: nn.Module) -> None:
        for name, module in module.named_modules():
            full_name = f"{prefix}.{name}" if prefix != "" else name

            if not isinstance(module, self.target):
                continue

            if full_name not in self.include:
                continue

            if full_name in self.exclude:
                continue

            self._process_linear(full_name, module)

    def _deploy(self, prefix: str, module: nn.Module) -> None:
        for name, module in module.named_modules():
            full_name = f"{prefix}.{name}" if prefix != "" else name
            if hasattr(module, "deploy"):
                self.model.set_submodule(full_name, module.deploy())

    def _process_linear(self, full_name: str, module: nn.Linear) -> None:
        quantizer = AutoLinearQuantizer.from_config(self.config)
        quantizer.setup(module)
        self.model.set_submodule(full_name, quantizer)


class BaseSessionQuantConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quant_type: QuantType = Field(default=QuantType.UNKNOWN)


class FloatQuantConfig(BaseSessionQuantConfig):
    quant_type: QuantType = Field(default=QuantType.FLOAT)
