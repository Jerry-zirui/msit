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

from typing import Optional, List, Any

from torch import nn as nn

from msmodelslim.core.QAL.qregistry import QFuncRegistry
from msmodelslim.core.base.runner import BaseRunner
from msmodelslim.quant.model.base import BaseModelAdapter
from msmodelslim.quant.session.v2.config import SessionCfgV2


@QFuncRegistry.register_api(dispatch_key=None)
def quant_model_v2(
        model: nn.Module,
        session_cfg: SessionCfgV2,
        calib_data: Optional[List[Any]] = None,
        runner: Optional[BaseRunner] = None,
        adapter: Optional[BaseModelAdapter] = None
) -> None:
    """
    根据会话配置对模型进行量化处理。

    该方法会根据session_cfg中的配置类型集合构造相应的处理器，并对模型进行处理。

    参数:
        model: 需要处理的模型
        session_cfg: 会话配置，描述整个量化策略
    """

    return QFuncRegistry.dispatch(
        "quant_model",
        None,
        (model, session_cfg, calib_data, runner, adapter)
    )
