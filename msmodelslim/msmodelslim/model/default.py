# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from pathlib import Path
from typing import List, Any, Optional, Tuple, Generator

import torch.nn as nn

from msmodelslim.app.base.const import DeviceType
from msmodelslim.app.quant_service.modelslim_v0.pipeline_interface import PipelineInterface as PipelineInterfaceV0
from msmodelslim.core.runner.pipeline_interface import PipelineInterface as PipelineInterfaceV1
from msmodelslim.model.adapter_types import (
    SUPPORTED_SUBGRAPH_TYPES,
    SubgraphInfo
)
from msmodelslim.model.common.layer_wise_forward import transformers_generated_forward_func, \
    generated_decoder_layer_visit_func
from msmodelslim.model.transformers import TransformersModel
from msmodelslim.utils.exception import InvalidModelError, SchemaValidateError
from msmodelslim.utils.exception_decorator import exception_handler
from msmodelslim.utils.logging import logger_setter, get_logger
from .factory import ModelFactory
from ..app.naive_quantization.model_info_interface import ModelInfoInterface
from ..core.base.protocol import ProcessRequest


@ModelFactory.register("default")
@logger_setter()
class DefaultModelAdapter(TransformersModel,
                          ModelInfoInterface,  # support naive quantization
                          PipelineInterfaceV0, # support modelslim v0
                          PipelineInterfaceV1,  # support modelslim v1
                          ):
    """
    Default model adapter which implements some widely used interface.
    You can try to quant new unadapted model by using this model adapter.
    HOWEVER, it may be not functional.
    You can treat this model adapter as a reference to implement your own model adapter.
    """

    @exception_handler('You are creating default model adapter but failed',
                       ms_err_cls=InvalidModelError,
                       action='Please ensure default model adapter is supported for your model')
    def __init__(self,
                 model_type: str,
                 ori_path: Path,
                 trust_remote_code: bool = False):
        super().__init__(model_type, ori_path, trust_remote_code)

    def get_model_type(self) -> str:
        get_logger().warning(f"You are using default get_model_type, "
                             f"which may be not functional. "
                             f"Please implement get_model_type for your model.")
        return self.model_type

    def get_model_pedigree(self) -> str:
        get_logger().warning(f"You are using default get_model_pedigree, "
                             f"which may be not functional. "
                             f"Please implement get_model_pedigree for your model.")
        return self.model_pedigree

    @exception_handler('You are using default load_model to load model but failed',
                       ms_err_cls=InvalidModelError,
                       action='Please ensure default model adapter is supported for your model')
    def load_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        get_logger().warning(f"You are using default load_model, "
                             f"which may be not functional. "
                             f"Please implement load_model for your model.")
        return self._load_model(device)

    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        get_logger().warning(f"You are using default generate_dataset, "
                             f"which may be not functional. "
                             f"Please implement generate_dataset for your model.")
        return self._get_tokenized_data(dataset, device)

    def handle_dataset_by_batch(self,
                                dataset: Any,
                                batch_size: int,
                                device: DeviceType = DeviceType.NPU) -> List[Any]:
        get_logger().warning(f"You are using default generate_dataset_by_batch, "
                             f"which may be not functional. "
                             f"Please implement generate_dataset_by_batch for your model.")
        return self._get_batch_tokenized_data(calib_list=dataset,
                                              batch_size=batch_size,
                                              device=device)

    def generate_model_visit(self, model: nn.Module, transformer_blocks: Optional[List[Tuple[str, nn.Module]]] = None,
                             ) -> Generator[ProcessRequest, Any, None]:
        get_logger().warning(f"You are using default generate_model_visit, "
                             f"which may be not functional. "
                             f"Please implement generate_model_visit for your model.")
        yield from generated_decoder_layer_visit_func(model, transformer_blocks)

    def generate_model_forward(self, model: nn.Module, inputs: Any,
                               ) -> Generator[ProcessRequest, Any, None]:
        get_logger().warning(f"You are using default generate_model_forward, "
                             f"which may be not functional. "
                             f"Please implement generate_model_forward for your model.")
        yield from transformers_generated_forward_func(model, inputs)

    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        get_logger().warning(f"You are using default enable_kv_cache, "
                             f"which may be not functional. "
                             f"Please implement enable_kv_cache for your model.")
        return self._enable_kv_cache(model, need_kv_cache)

    def get_default_global_subgraph_info(self, module: nn.Module, dummy_input: Any) -> List[SubgraphInfo]:
        """获取所有全局子图信息，优先使用子类实现"""
        result = []
        for subgraph in SUPPORTED_SUBGRAPH_TYPES:
            if subgraph == 'norm-linear':
                result.extend(self._get_default_norm_linear_subgraph(module, dummy_input))
            elif subgraph == 'linear-linear':
                result.extend(self._get_default_linear_linear_subgraph(module, dummy_input))
            elif subgraph == 'ov':
                result.extend(self._get_default_o_v_subgraph(module, dummy_input))
            elif subgraph == 'up-down':
                result.extend(self._get_default_up_down_subgraph(module, dummy_input))
            else:
                raise ValueError(f"Unsupported subgraph type: {subgraph}")
        return result

    def _get_default_norm_linear_subgraph(self,
                                          module: nn.Module,
                                          dummy_input: Any) -> List[SubgraphInfo]:
        """获取Norm->Linear子图（默认实现）"""

        subgraph_type = 'norm-linear'
        norm_class = [m.__class__ for m in module.modules() if "norm" in m.__class__.__name__.lower()]
        if dummy_input is None or norm_class is None:
            raise ValueError("dummy_input and norm_class must be provided if using default model adapter")

        from msmodelslim.utils.graph_utils import extract_dag

        dag = extract_dag(module,
                          dummy_input,
                          hook_nodes=norm_class)

        norm_linear_subgraph = dag.get_norm_linear_subgraph()

        result = []
        for norm_node, linear_list in norm_linear_subgraph.items():
            # 获取norm模块的实际对象
            norm_module = None
            try:
                norm_module = module.get_submodule(norm_node)
            except (AttributeError, KeyError, ValueError):
                get_logger().warning(f"Cannot find norm module: {norm_node}")

            # 获取linear模块的实际对象列表
            linear_modules = []
            linear_names = []
            for linear_name in linear_list:
                try:
                    linear_module = module.get_submodule(linear_name)
                    linear_modules.append(linear_module)
                    linear_names.append(linear_name)
                except (AttributeError, KeyError, ValueError):
                    get_logger().warning(f"Cannot find linear module: {linear_name}")

            # 构建SubgraphInfo对象
            subgraph_info = SubgraphInfo(
                name=f"{norm_node}_{subgraph_type}_subgraph",
                subgraph_type=subgraph_type,
                metadata={
                    'source_name': norm_node,
                    'source_module': norm_module,
                    'target_names': linear_names,
                    'target_modules': linear_modules,
                }
            )
            result.append(subgraph_info)

        del dag
        return result

    def _get_default_linear_linear_subgraph(self,
                                            module: nn.Module,
                                            dummy_input: Any, subgraph_type: str = 'linear-linear') -> List[
        SubgraphInfo]:
        """获取Linear->Linear子图（默认实现）"""
        norm_class = [m.__class__ for m in module.modules() if "norm" in m.__class__.__name__.lower()]
        if dummy_input is None or norm_class is None:
            raise ValueError("dummy_input and norm_class must be provided if using default model adapter")

        from msmodelslim.utils.graph_utils import extract_dag

        dag = extract_dag(module,
                          dummy_input,
                          hook_nodes=norm_class)

        linear_linear_subgraph = dag.get_linear_linear_subgraph()

        result = []
        for linear1_name, linear2_list in linear_linear_subgraph.items():
            # 获取linear1模块的实际对象
            linear1_module = None
            try:
                linear1_module = module.get_submodule(linear1_name)
            except (AttributeError, KeyError, ValueError):
                get_logger().warning(f"Cannot find linear1 module: {linear1_name}")

            # 获取linear2模块的实际对象
            linear2_module = None
            linear2_name = ""
            if linear2_list:
                linear2_name = linear2_list[0]  # 取第一个linear2模块
                try:
                    linear2_module = module.get_submodule(linear2_name)
                except (AttributeError, KeyError, ValueError):
                    get_logger().warning(f"Cannot find linear2 module: {linear2_name}")

            # 构建SubgraphInfo对象
            subgraph_info = SubgraphInfo(
                name=f"{linear1_name}_{subgraph_type}_subgraph",
                subgraph_type=subgraph_type,
                metadata={
                    'source_name': linear1_name,
                    'source_module': linear1_module,
                    'target_names': linear2_name,
                    'target_modules': linear2_module,
                }
            )
            result.append(subgraph_info)

        del dag
        return result

    def _get_default_o_v_subgraph(self,
                                  module: nn.Module,
                                  dummy_input: Any, subgraph_type: str = 'ov') -> List[SubgraphInfo]:
        """获取OV子图（默认实现）"""
        return self._get_default_linear_linear_subgraph(module, dummy_input, subgraph_type='ov')

    def _get_default_up_down_subgraph(self,
                                      module: nn.Module,
                                      dummy_input: Any) -> List[SubgraphInfo]:
        """获取Up-Down子图（默认实现）"""
        return self._get_default_linear_linear_subgraph(module, dummy_input, subgraph_type='up-down')
