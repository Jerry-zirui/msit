# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from pathlib import Path
from typing import List

from transformers import PreTrainedTokenizerBase, PreTrainedModel, PretrainedConfig
from msmodelslim.model.adapter_types import AdapterConfig, MappingConfig
from msmodelslim.quant.processor.anti_outlier.smooth_interface import IterSmoothInterface
from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.exception_decorator import exception_handler
from msmodelslim.utils.security.model import SafeGenerator
from msmodelslim.app.base.const import DeviceType
from msmodelslim.app.base.model import BaseModelAdapter
from .factory import ModelFactory
from ..utils.logging import logger_setter, get_logger


@ModelFactory.register("deepseek_v3")
@ModelFactory.register("deepseekv3")
@ModelFactory.register("deepseek_r1")
@ModelFactory.register("deepseekr1")
@logger_setter(subfix='deepseekv3')
class DeepseekV3ModelAdapter(BaseModelAdapter, IterSmoothInterface):
    @exception_handler('Using deepseekv3-like model',
                        err_cls=Exception,
                        ms_err_cls=InvalidModelError,
                        action='Please check the model type')
    def __init__(self,
                 model_type: str,
                 ori_path: Path,
                 device: DeviceType = DeviceType.NPU,
                 trust_remote_code: bool = False):
        super().__init__(model_type, ori_path, device, trust_remote_code)
    
    def _get_model_pedigree(self) -> str:
        return 'deepseekv3'

    def _load_config(self) -> PretrainedConfig:
        return SafeGenerator.get_config_from_pretrained(model_path=str(self.ori))

    def _load_tokenizer(self, trust_remote_code=False) -> PreTrainedTokenizerBase:
        return SafeGenerator.get_tokenizer_from_pretrained(
            model_path=str(self.ori),
            use_fast=False,
            legacy=False,
            trust_remote_code=trust_remote_code)

    def _load_model(self, device_map=None, torch_dtype=None) -> PreTrainedModel:
        device_map = device_map if device_map is not None else self._device_map
        dtype = torch_dtype if torch_dtype is not None else self._torch_dtype

        return SafeGenerator.get_model_from_pretrained(
            model_path=str(self.ori),
            device_map=device_map,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=self._trust_remote_code)

    def _load_hook(self) -> None:
        pass

    def _persist_hook(self) -> None:
        pass


    def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
        adapter_config = []
        for layer_idx in range(self.config.num_hidden_layers):
            # OKV_b融合的映射配置：o_proj -> kv_b_proj
            okv_b_mapping_config = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.kv_b_proj", # KV_b投影层
                targets=[f"model.layers.{layer_idx}.self_attn.o_proj"]  # 输出投影层
            )
        
            # Norm-Linear融合的映射配置1：q_a_proj, kv_a_proj_with_mqa -> input_layernorm
            norm_linear_mapping_config1 = MappingConfig(
                source=f"model.layers.{layer_idx}.input_layernorm",  # 第一个LayerNorm
                targets=[f"model.layers.{layer_idx}.self_attn.q_a_proj",
                            f"model.layers.{layer_idx}.self_attn.kv_a_proj_with_mqa"]  # 注意力层的Q_a,KV_a投影
            )

            # Norm-Linear融合的映射配置2：q_b_proj -> q_a_layernorm
            norm_linear_mapping_config2 = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.q_a_layernorm",  # q_a_layernorm
                targets=[f"model.layers.{layer_idx}.self_attn.q_b_proj"]  # q_b投影
            )
            # Norm-Linear融合的映射配置3：kv_b_proj -> kv_a_layernorm
            norm_linear_mapping_config3 = MappingConfig(
                source=f"model.layers.{layer_idx}.self_attn.kv_a_layernorm",  # kv_a_layernorm
                targets=[f"model.layers.{layer_idx}.self_attn.kv_b_proj"]  # kv_b投影
            )

            # 为当前layer添加4个配置
            adapter_config.extend([
                AdapterConfig(
                    subgraph_type="linear-linear",
                    mapping=okv_b_mapping_config
                ),
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config1
                ),
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config2
                ),
                AdapterConfig(
                    subgraph_type="norm-linear",
                    mapping=norm_linear_mapping_config3
                )
            ])

        return adapter_config