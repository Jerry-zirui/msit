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

from typing import Tuple, Type

from torch import nn as nn

from msmodelslim.core.QAL.qregistry import QFuncRegistry
from msmodelslim.quant import SessionConfig


@QFuncRegistry.register_api(dispatch_key=Tuple[Type[SessionConfig]])
def quant_model(
        model: nn.Module,
        session_cfg: SessionConfig,
) -> None:
    """
    根据会话配置对模型进行量化处理。

    该方法会根据session_cfg中的配置类型集合构造相应的处理器，并对模型进行处理。

    参数:
        model: 需要处理的模型
        session_cfg: 会话配置，描述整个量化策略，包含cfg_map/save_cfg
    """

    return QFuncRegistry.dispatch("quant_model", (type(session_cfg),), model, session_cfg)
