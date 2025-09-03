# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any, List, Optional, Tuple, Generator

from torch import nn

from msmodelslim.app.quant_service.modelslim_v0.pipeline_interface import PipelineInterface as PipelineInterfaceV0
from msmodelslim.core.runner.pipeline_interface import PipelineInterface as PipelineInterfaceV1
from .common.layer_wise_forward import generated_decoder_layer_visit_func, transformers_generated_forward_func
from .factory import ModelFactory
from .transformers import TransformersModel
from ..app import DeviceType
from ..app.naive_quantization.model_info_interface import ModelInfoInterface
from ..core.base.protocol import ProcessRequest
from ..utils.logging import logger_setter


@ModelFactory.register("Qwen-QwQ-32B")
@logger_setter()
class QwqModelAdapter(TransformersModel,
                      ModelInfoInterface,  # support naive quantization
                      PipelineInterfaceV0,  # support modelslim v0
                      PipelineInterfaceV1,  # support modelslim v1
                      ):
    def get_model_type(self) -> str:
        return self.model_type

    def get_model_pedigree(self) -> str:
        return 'qwq'

    def load_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        return self._load_model(device)

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_tokenized_data(dataset, device)

    def handle_dataset_by_batch(self,
                                dataset: Any,
                                batch_size: int,
                                device: DeviceType = DeviceType.NPU) -> List[Any]:
        return self._get_batch_tokenized_data(calib_list=dataset,
                                              batch_size=batch_size,
                                              device=device)

    def generate_model_visit(self, model: nn.Module, transformer_blocks: Optional[List[Tuple[str, nn.Module]]] = None,
                             ) -> Generator[ProcessRequest, Any, None]:
        yield from generated_decoder_layer_visit_func(model, transformer_blocks)

    def generate_model_forward(self, model: nn.Module, inputs: Any,
                               ) -> Generator[ProcessRequest, Any, None]:
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        return self._enable_kv_cache(model, need_kv_cache)
