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

import torch.distributed as dist
from torch import nn

from msmodelslim import logger
from msmodelslim.core.QAL.qregistry import QFuncRegistry
from msmodelslim.core.base.runner import BaseRunner
from msmodelslim.quant.model.base import BaseModelAdapter
from msmodelslim.quant.model.registry import create_model_adapter
from msmodelslim.quant.processor.base import AutoSessionProcessor
from msmodelslim.quant.session.utils import create_runner
from msmodelslim.quant.session.utils.merge import ProcessorMerger
from .config import SessionCfgV2


@QFuncRegistry.register(dispatch_key=None, api_name="quant_model_v2")
def quant_model_v2_impl(
        model: nn.Module,
        session_cfg: SessionCfgV2,
        calib_data: Optional[List[Any]] = None,
        runner: Optional[BaseRunner] = None,
        adapter: Optional[BaseModelAdapter] = None
):
    logger.info(f"[Session] Quant model with cfg: {session_cfg}")

    model_adapter = create_model_adapter(model) if adapter is None else adapter
    runner = create_runner(model, model_adapter) if runner is None else runner

    all_processors: List[AutoSessionProcessor] = []

    for group in session_cfg.processor_groups:
        logger.info(f"[Session] Create processors in group: {group.name}")
        processors = [
            AutoSessionProcessor.from_config(model, processor_cfg, model_adapter)
            for processor_cfg in group.configs
        ]
        all_processors.extend(processors)
        group_merger = ProcessorMerger(model, processors)

        no_data_free_processors = [
            processor.__class__.__name__
            for processor in processors if not processor.is_data_free()
        ]

        if not group_merger.is_data_free() and calib_data is None:
            raise ValueError(f"[Session] Calib data is needed because {no_data_free_processors} is not data-free")

        stage_data = None if group_merger.is_data_free() else calib_data
        runner.add_processor(group_merger, stage_data)

    is_distributed = dist.is_initialized()
    support_map = {processor.__class__.__name__: processor.support_distributed() for processor in all_processors}
    support_distributed = all(processor.support_distributed() for processor in all_processors)
    if is_distributed and not support_distributed:
        raise ValueError(
            f"[Session] Distributed is enabled but some processor does not support distributed: {support_map}")

    runner.run()
