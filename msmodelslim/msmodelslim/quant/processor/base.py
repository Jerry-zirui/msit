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

from typing import Type

from torch import nn

from msmodelslim.core.QAL.qregistry import QABCRegistry
from msmodelslim.core.base.processor import BaseProcessor
from msmodelslim.utils.auto_config import BaseAutoConfig


class AutoProcessorConfig(BaseAutoConfig):
    type: str


@QABCRegistry.register_abc(dispatch_key=[Type[AutoProcessorConfig]])
class AutoSessionProcessor(BaseProcessor):
    """
    会话基础处理器。
    """

    @classmethod
    def from_config(cls, model: nn.Module, config: AutoProcessorConfig, adapter: object, *args, **kwargs):
        return QABCRegistry.create(
            AutoSessionProcessor,
            (type(config),),
            *(model, config, adapter, *args),
            **kwargs,
        )

    def __init__(self, model: nn.Module):
        super().__init__(model)

    def support_distributed(self) -> bool:
        return False

    def is_data_free(self) -> bool:
        return False
