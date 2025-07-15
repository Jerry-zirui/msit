#  -*- coding: utf-8 -*-
#  Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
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

"""
M4 Anti-Outlier Processor Module

This module implements the M4 anti-outlier processing algorithm for neural network quantization.
It provides functionality for smoothing activation statistics and replacing normalization layers
to improve quantization performance.
"""

from functools import partial
from typing import Dict, List, Callable, Any, Optional
from collections import OrderedDict as OrderedDict_CHECK

import inspect
import torch
import torch.nn as nn
from pydantic import BaseModel
from transformers.configuration_utils import PretrainedConfig

from ascend_utils.common.security import check_type
from msmodelslim import logger
from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.pytorch.llm_ptq.anti_outlier.anti_utils import iter_smooth as kia_iter_smooth
from msmodelslim.pytorch.llm_ptq.anti_outlier.graph_utils import NormBias, GraphOpt, extract_dag
from msmodelslim.pytorch.llm_ptq.accelerate_adapter import PrepareWeight, move_update_weight_hook_if_need
from msmodelslim.pytorch.llm_ptq.accelerate_adapter.utils import judge_module_with_accelerate
from msmodelslim.quant.processor.const import ProcessStage
from msmodelslim.quant.processor.registry import PROCESSOR_REGISTRY, PROCESSOR_CONFIG_REGISTRY
from msmodelslim.quant.kia.iter_smooth import iter_smooth
from msmodelslim.quant.processor.anti_outlier.base import BaseSmoothProcessor, StatKey
from msmodelslim.quant.processor.anti_outlier.m1 import RMSNormBias

# Constants
COMMON_NORM_CLASS_NAME = "layernorm"
SCALE_MIN_LLM = 1e-5
ATTENTION_HEAD_KEYS = ["num_attention_heads", "num_heads", "n_head", "heads_num"]


def _create_norm_bias_module(norm_module: nn.Module) -> NormBias:
    """
    Create a new NormBias module from the given normalization module.
    
    Args:
        norm_module: The original normalization module
        
    Returns:
        A new NormBias module instance
    """
    new_module = NormBias(norm_module)
    new_module.to(norm_module.weight.data.device)
    return new_module


def replace_rms_norm(model: nn.Module, smooth_pair: Dict[str, List[str]], norm_class_name: str) -> None:
    """
    Replace RMS normalization layers with NormBias modules for anti-outlier processing.
    
    Args:
        model: The neural network model
        smooth_pair: Dictionary mapping norm layer names to their corresponding linear layer names
        norm_class_name: The name of the normalization class to replace
        
    Raises:
        ValueError: If an unsupported normalization module is encountered
    """
    for norm_name in smooth_pair.keys():
        norm_module = model.get_submodule(norm_name)
        module_class_name = norm_module.__class__.__name__.lower()
        
        # Skip if it's already the common norm class
        if module_class_name == COMMON_NORM_CLASS_NAME:
            continue
            
        # Replace if it matches the target norm class
        if (norm_class_name != COMMON_NORM_CLASS_NAME and 
            module_class_name == norm_class_name.lower()):
            
            new_module = _create_norm_bias_module(norm_module)
            
            if judge_module_with_accelerate(norm_module):
                with PrepareWeight(norm_module):
                    move_update_weight_hook_if_need(norm_module, new_module, as_submodule=True)
                    GraphOpt.set_module(model, norm_name, new_module)
            else:
                GraphOpt.set_module(model, norm_name, new_module)


@PROCESSOR_CONFIG_REGISTRY.register_by_name("m4")
class M4ProcessorConfig(BaseModel):
    """Configuration class for M4 anti-outlier processor."""
    
    w_adjust: bool = True


@PROCESSOR_REGISTRY.register_by_name("m4")
class M4Processor(BaseSmoothProcessor):
    """
    M4 Anti-Outlier Processor
    
    This processor implements the M4 algorithm for anti-outlier processing during
    neural network quantization. It smooths activation statistics and replaces
    normalization layers to improve quantization performance.
    """

    def __init__(self, model: nn.Module, cfg: M4ProcessorConfig, **kwargs):
        """
        Initialize the M4 processor.
        
        Args:
            model: The neural network model to process
            cfg: Configuration for the M4 processor
            **kwargs: Additional keyword arguments
        """
        super().__init__(model, adapter=kwargs.pop("adapter", None))
        self.cfg = cfg
        self.act_stats: Dict[str, Dict[str, torch.Tensor]] = {}
        self.smooth_pair: Dict[str, List[str]] = {}
        self.norm_class_name: Optional[str] = None

    def stage(self) -> ProcessStage:
        """Return the processing stage for this processor."""
        return ProcessStage.FORWARD_ANTI_OUTLIER

    def get_num_attention_heads(self) -> int:
        """
        Extract the number of attention heads from the model configuration.
        
        Returns:
            The number of attention heads
            
        Raises:
            ValueError: If the model config doesn't contain attention head information
        """
        check_type(self.model.config, (PretrainedConfig, OrderedDict_CHECK), param_name="model.config")

        num_attention_heads = None
        for key in ATTENTION_HEAD_KEYS:
            if hasattr(self.model.config, key):
                num_attention_heads = getattr(self.model.config, key)
                break
        
        if num_attention_heads is None:
            raise ValueError(
                f"The config of model must have one of {ATTENTION_HEAD_KEYS}, "
                "please check or modify the config of model"
            )
        return num_attention_heads

    def preprocess(self, request: BatchProcessRequest) -> None:
        """
        Preprocess the model by extracting smooth pairs and replacing normalization layers.
        
        Args:
            request: The batch processing request containing module information
        """
        self.smooth_pair = self._get_local_norm_linear_smooth_pair(
            request.name, 
            request.module,
            request.datas[0] if request.datas else None
        )
        
        replace_rms_norm(self.model, self.smooth_pair, self.norm_class_name)

        logger.info(f"Smooth pair for submodule {request.name} is {self.smooth_pair}")
        return super().preprocess(request)
    
    def _extract_layer_wise_norm_linear_smooth_pair(
        self, 
        prefix: str, 
        module: nn.Module, 
        dummy_input: Any
    ) -> Dict[str, List[str]]:
        """
        Extract layer-wise normalization-linear smooth pairs from the module.
        
        Args:
            prefix: Module name prefix
            module: The module to extract pairs from
            dummy_input: Dummy input for graph extraction
            
        Returns:
            Dictionary mapping norm layer names to their corresponding linear layer names
        """
        # Find normalization classes in the module
        norm_classes = [
            m.__class__ 
            for m in module.modules() 
            if "norm" in m.__class__.__name__.lower()
        ]
        
        if not norm_classes:
            raise ValueError("No normalization layers found in the module")
            
        self.norm_class_name = norm_classes[0].__name__.lower()

        # Extract DAG and get subgraphs
        dag = extract_dag(module, dummy_input, hook_nodes=norm_classes)
        norm_linear_subgraph = dag.get_norm_linear_subgraph()
        linear_linear_subgraph = dag.get_linear_linear_subgraph()
        norm_linear_subgraph.update(linear_linear_subgraph)
        
        # Build result with proper naming
        result = {}
        for norm_node, linear_list in norm_linear_subgraph.items():
            full_norm_name = f"{prefix}.{norm_node}" if prefix else norm_node
            full_linear_names = [
                f"{prefix}.{linear}" if prefix else linear 
                for linear in linear_list
            ]
            result[full_norm_name] = full_linear_names
            
        return result

    def _update_statistics(
        self, 
        statis_dict: Dict[str, torch.Tensor], 
        tensor: torch.Tensor
    ) -> None:
        """
        Update activation statistics with new tensor data.
        
        Args:
            statis_dict: Dictionary to store statistics
            tensor: Input tensor for statistics calculation
        """
        # Calculate min and max values
        coming_max = torch.max(tensor, dim=0)[0]  # [C]
        coming_min = torch.min(tensor, dim=0)[0]  # [C]

        # Update max statistics
        if StatKey.STAT_KEY_MAX in statis_dict:
            statis_dict[StatKey.STAT_KEY_MAX] = torch.max(
                statis_dict[StatKey.STAT_KEY_MAX], coming_max
            )
        else:
            statis_dict[StatKey.STAT_KEY_MAX] = coming_max

        # Update min statistics
        if StatKey.STAT_KEY_MIN in statis_dict:
            statis_dict[StatKey.STAT_KEY_MIN] = torch.min(
                statis_dict[StatKey.STAT_KEY_MIN], coming_min
            )
        else:
            statis_dict[StatKey.STAT_KEY_MIN] = coming_min

        # Calculate channel shifting
        if StatKey.STAT_KEY_SHIFT in statis_dict:
            statis_dict[StatKey.STAT_KEY_SHIFT] = (
                statis_dict[StatKey.STAT_KEY_MAX] + statis_dict[StatKey.STAT_KEY_MIN]
            ) / 2
        else:
            statis_dict[StatKey.STAT_KEY_SHIFT] = (coming_max + coming_min) / 2

        # Calculate smooth scale
        channel_max = torch.max(tensor.abs().detach(), dim=0)[0]
        if StatKey.STAT_KEY_SMOOTH_SCALE in statis_dict:
            statis_dict[StatKey.STAT_KEY_SMOOTH_SCALE] = torch.max(
                statis_dict[StatKey.STAT_KEY_SMOOTH_SCALE], channel_max
            )
        else:
            statis_dict[StatKey.STAT_KEY_SMOOTH_SCALE] = channel_max

    def _get_stats_hook(self, name: str) -> Callable:
        """
        Create a statistics collection hook for linear layers.
        
        Args:
            name: Name of the linear layer
            
        Returns:
            A callable hook function
        """
        def stats_hook(name: str, module: nn.Linear, args: tuple, kwargs: dict) -> None:
            """Hook function to collect activation statistics."""
            tensor = args[0]

            # Initialize statistics dictionary if needed
            if name not in self.act_stats:
                self.act_stats[name] = {}
            
            # Store original tensor
            self.act_stats[name][StatKey.TENSOR] = tensor.cpu()

            # Reshape tensor for processing
            hidden_dim = tensor.shape[-1]
            reshaped_tensor = tensor.reshape(-1, hidden_dim).detach()  # [N,C]

            # Update statistics
            self._update_statistics(self.act_stats[name], reshaped_tensor)

        return partial(stats_hook, name)

    def _install_statis_hook(self, name: str, module: nn.Module) -> None:
        """
        Install statistics collection hooks on linear layers.
        
        Args:
            name: Module name (unused but required by interface)
            module: The module to install hooks on
        """
        for linear_names in self.smooth_pair.values():
            for linear_name in linear_names:
                linear_module = self.model.get_submodule(linear_name)
                linear_module.register_forward_hook(self._get_stats_hook(linear_name))

    def _build_smooth_kwargs(self) -> Dict[str, Any]:
        """
        Build keyword arguments for the smooth function based on available parameters.
        
        Returns:
            Dictionary of smooth function parameters
        """
        smooth_kwargs = {}
        
        # Check if scale_min parameter is supported
        if 'scale_min' in inspect.signature(kia_iter_smooth).parameters:
            smooth_kwargs["scale_min"] = SCALE_MIN_LLM
            
        # Check if check_group_fusions parameter is supported
        if 'check_group_fusions' in inspect.signature(kia_iter_smooth).parameters:
            smooth_kwargs["check_group_fusions"] = None
            
        return smooth_kwargs

    def _apply_smooth(self, name: str, module: nn.Module) -> None:
        """
        Apply smoothing to the model layers.
        
        Args:
            name: Module name (unused but required by interface)
            module: The module to apply smoothing to
        """
        for norm_name, linear_names in self.smooth_pair.items():
            if not linear_names:
                logger.warning(f"No linear modules provided for {norm_name} to apply smooth")
                continue

            logger.debug(f"Apply m4 smooth: {linear_names} --> {norm_name}, cfg: {self.cfg}")

            # Get modules
            norm_module = self.model.get_submodule(norm_name)
            linear_modules = [
                self.model.get_submodule(linear_name) 
                for linear_name in linear_names
            ]
            
            # Get configuration
            num_attention_heads = self.get_num_attention_heads()
            smooth_kwargs = self._build_smooth_kwargs()
            
            # Apply smoothing
            iter_smooth(
                norm_module, 
                linear_modules, 
                self.act_stats[linear_names[0]], 
                num_attention_heads, 
                smooth_kwargs
            )

            # Deploy NormBias to RMSNormBias if applicable
            if isinstance(norm_module, NormBias):
                llama_norm_bias = RMSNormBias(norm_module)
                logger.debug(f"{norm_name}: {type(norm_module)} -> {type(llama_norm_bias)}")
                self.model.set_submodule(norm_name, llama_norm_bias)

        # Clean up
        self.act_stats.clear()
        self.smooth_pair.clear()
