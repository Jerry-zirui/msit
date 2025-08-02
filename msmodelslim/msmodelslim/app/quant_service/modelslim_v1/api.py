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

from torch import nn as nn, distributed as dist

from msmodelslim import logger
from msmodelslim.core.base.runner import BaseRunner
from msmodelslim.core.runner.layer_wise_runner import LayerWiseRunner
from msmodelslim.core.runner.legacy_runner import LegacyRunner
from msmodelslim.quant.processor.base import AutoSessionProcessor
from .config import SessionCfg
from .model.base import BaseModelAdapter
from .model.registry import create_model_adapter
from .utils.merge import ProcessorMerger


def quant_model(
        model: nn.Module,
        session_cfg: SessionCfg,
        calib_data: Optional[List[Any]] = None,
        runner: Optional[BaseRunner] = None,
        adapter: Optional[BaseModelAdapter] = None
) -> None:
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
            for processor in processors
            if not processor.is_data_free()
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


def create_runner(model: nn.Module, model_adapter: BaseModelAdapter) -> BaseRunner:
    try:
        if model_adapter is not None:
            model_adapter.get_decoder_layers()
            return LayerWiseRunner(model)
        return LegacyRunner(model)
    except NotImplementedError:
        logger.warning(f"[Session] Can't create layer wise runner, use legacy runner instead")
        return LegacyRunner(model)
    except Exception as e:
        raise e
