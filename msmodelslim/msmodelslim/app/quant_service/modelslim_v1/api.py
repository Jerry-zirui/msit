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

from typing import Optional, List, Any, cast, Literal

from torch import nn as nn

from msmodelslim import logger
from msmodelslim.core.runner.generated_runner import GeneratedRunner, GeneratedForwardFuncType, GeneratedVisitFuncType
from msmodelslim.core.runner.layer_wise_forward import transformers_generated_forward_func, \
    generated_decoder_layer_visit_func
from msmodelslim.core.runner.model_wise_forward import model_wise_forward_func, model_wise_visit_func
from msmodelslim.model.default import BaseModelAdapter
from msmodelslim.quant.processor.base import AutoSessionProcessor, AutoProcessorConfig
from msmodelslim.quant.processor.memory.load import LoadProcessorConfig


def process_model(
        model: nn.Module,
        process_cfgs: List[AutoProcessorConfig],
        pipeline: Literal['auto', 'model_wise', 'layer_wise'] = "model_wise",
        calib_data: Optional[List[Any]] = None,
        adapter: Optional[BaseModelAdapter] = None,
        execution_device: str = "cpu",
        offload_device: str = "cpu",
) -> None:
    logger.info(f"[Session] Quant model with cfg: {process_cfgs}")

    model_adapter = adapter

    generated_forward_func: Optional[GeneratedForwardFuncType] = None
    generated_visit_func: Optional[GeneratedVisitFuncType] = None

    if pipeline == "model_wise":
        generated_forward_func = cast(GeneratedForwardFuncType, model_wise_forward_func)
        generated_visit_func = cast(GeneratedVisitFuncType, model_wise_visit_func)
    elif pipeline == "layer_wise":
        generated_forward_func = cast(GeneratedForwardFuncType, transformers_generated_forward_func)
        generated_visit_func = cast(GeneratedVisitFuncType, generated_decoder_layer_visit_func)
    elif pipeline == "auto":
        generated_forward_func = None
        generated_forward_func = None
    else:
        raise ValueError()

    if pipeline == "layer_wise":
        process_cfgs.insert(0, LoadProcessorConfig(device=execution_device))
        process_cfgs.append(LoadProcessorConfig(device=offload_device))

    runner = GeneratedRunner(model, generated_forward_func, generated_visit_func)

    processors = [AutoSessionProcessor.from_config(model, cfg, model_adapter) for cfg in process_cfgs]

    for processor in processors:
        if not processor.is_data_free() and calib_data is None:
            raise ValueError(f"[Session] Calib data is needed because {processor} is not data-free")
        stage_data = None if processor.is_data_free() else calib_data
        runner.add_processor(processor, stage_data)

    runner.run()
