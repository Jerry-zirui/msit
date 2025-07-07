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
from typing import Tuple, Dict

from pydantic import BaseModel
from torch import nn as nn, distributed as dist

from msmodelslim import logger
from msmodelslim.core.QAL.qregistry import QFuncRegistry
from msmodelslim.core.base.runner import BaseRunner
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.core.runner.legacy_runner import LegacyRunner
from msmodelslim.quant.model.base import BaseModelAdapter
from msmodelslim.quant.model.registry import create_model_adapter
from msmodelslim.quant.processor.base import SessionBaseProcessor
from msmodelslim.quant.processor.registry import PROCESSOR_REGISTRY
from .config import SessionConfig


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


@QFuncRegistry.register(dispatch_key=Tuple[SessionConfig], api_name="quant_model")
def quant_model_v1(
        model: nn.Module,
        session_cfg: SessionConfig,
):
    """
    根据会话配置对模型进行量化处理。

    该方法会根据session_cfg中的配置类型集合构造相应的处理器，并对模型进行处理。

    参数:
        model: 需要处理的模型
        session_cfg: 会话配置，描述整个量化策略，包含cfg_map/save_cfg
    """

    logger.info(f"Quant model with cfg: {session_cfg.processor_cfg_map}")

    model_adapter = create_model_adapter(model)
    runner = _create_runner(model, model_adapter)
    session_context = SessionContext(config=session_cfg,
                                     model=model,
                                     adapter=model_adapter,
                                     runner=runner)

    processor_map: Dict[str, SessionBaseProcessor] = {}
    for name, cfg in session_cfg.processor_cfg_map.items():
        processor_map[name] = _create_processor(session_context, name, cfg)

    is_distributed = dist.is_initialized()
    support_map = {name: processor.support_distributed() for name, processor in processor_map.items()}
    support_distributed = all(processor.support_distributed() for processor in processor_map.values())
    if is_distributed and not support_distributed:
        raise ValueError(f"Distributed is enabled but some processor does not support distributed: {support_map}")

    for _, processor in processor_map.items():
        stage_data = None if processor.is_data_free() else session_cfg.calib_data
        runner.add_processor(processor, stage_data)

    runner.run()
