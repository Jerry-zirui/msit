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

from typing import Tuple, Dict

from torch import nn as nn, distributed as dist

from msmodelslim import logger
from msmodelslim.QAL.qregistry import QFuncRegistry
from msmodelslim.quant import SessionConfig
from msmodelslim.quant.model.registry import create_model_adapter
from msmodelslim.quant.processor.base import SessionBaseProcessor
from msmodelslim.quant.processor.const import ProcessStage
from msmodelslim.quant.session.v1.backward import BackwardProcessorMerger
from msmodelslim.quant.session.v1.forward import ForwardProcessorMerger
from msmodelslim.quant.session.v1.session import _create_runner, SessionContext, _create_processor


@QFuncRegistry.register(dispatch_key=Tuple[SessionConfig], api_name="quant_model")
def quant_model_v1_pipeline(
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

    stage_processor_map = {}
    for _, processor in processor_map.items():
        if processor.stage() not in stage_processor_map:
            stage_processor_map[processor.stage()] = []
        stage_processor_map[processor.stage()].append(processor)

    for stage, processors in stage_processor_map.items():

        if not isinstance(stage, ProcessStage):
            raise ValueError(f"Unsupported stage: {stage}")

        stage_container = {
            ProcessStage.LOAD_MODEL: ForwardProcessorMerger,
            ProcessStage.FORWARD_ANTI_OUTLIER: ForwardProcessorMerger,
            ProcessStage.BACKWARD_ANTI_OUTLIER: BackwardProcessorMerger,
            ProcessStage.FORWARD_QUANT: ForwardProcessorMerger,
            ProcessStage.BACKWARD_QUANT: BackwardProcessorMerger,
            ProcessStage.SAVE_MODEL: ForwardProcessorMerger,
            ProcessStage.OFFLOAD_MODEL: ForwardProcessorMerger,
        }

        stage_processor = stage_container[stage](model, processors)

        if not stage_processor.is_data_free() and not session_cfg.calib_data:
            raise ValueError(f"Calib data is required for {stage} stage but not provided")

        stage_data = None if stage_processor.is_data_free() else session_cfg.calib_data
        runner.add_processor(stage_processor, stage_data)

    runner.run()
