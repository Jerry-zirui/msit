# # Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# import os
# from pathlib import Path
# from typing import Any, List, Dict, Callable
# import functools
# import inspect
# import contextvars
# import torch
# import torch.nn as nn
# 
# from msmodelslim.utils.logging import logger
# from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.timestep.manager import TimestepManager
# from ascend_utils.common.security import get_valid_read_path
# from ascend_utils.common.security import get_valid_write_path
# from ascend_utils.common.security.pytorch import safe_torch_load
# from msmodelslim.app.quant_service.dataset_interface import DatasetLoaderInterface
# 
# MAX_RECURSION_DEPTH = 20
# MAX_READ_FILE_SIZE_32G = 34359738368  # 32G, 32 * 1024 * 1024 * 1024
# 
# 
# class DumpDatasetLoader(DatasetLoaderInterface):
# 
#     def get_dataset_by_name(self, dataset_id: str) -> Any:
#         pass
# 
#     def get_dataset_by_path(self, dataset_path: str, model, capture_mode: str) -> Any:
#         """
#         有就读，没有就dump
#         """
#         if not isinstance(dataset_path, str):
#             raise ValueError(f'dataset_path must be a str')
#         if not os.path.exists(dataset_path):  # 检查校准数据是否已存在，不存在则dump
#             os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
#             dataset_path = get_valid_write_path(dataset_path)
#             model.dump_calib_data(dataset_path, capture_mode=capture_mode)
# 
#         # 从dump文件加载数据
#         get_valid_read_path(dataset_path, "pth", MAX_READ_FILE_SIZE_32G)
#         return safe_torch_load(dataset_path, map_location='cpu')
# 
# 
# class InputCapture:
#     """Handles capturing and storing function inputs and outputs."""
# 
#     _captured_inputs_var = contextvars.ContextVar("captured_inputs", default=[])
# 
#     @classmethod
#     def reset(cls) -> None:
#         """Reset all captured inputs."""
#         cls._captured_inputs_var.set([])
# 
#     @classmethod
#     def get_all(cls) -> List[Dict[str, Any]]:
#         """Get all captured inputs."""
#         return cls._captured_inputs_var.get()
# 
#     @classmethod
#     def add_record(cls, record: Dict[str, Any]) -> None:
#         """Add a new record to the captured inputs."""
#         inputs = cls._captured_inputs_var.get()
#         inputs.append(record)
#         cls._captured_inputs_var.set(inputs)
# 
#     @classmethod
#     def capture_forward_inputs(
#             cls,
#             func: Callable,
#             capture_mode: str = 'args',
#     ) -> Callable:
#         """
#         Decorator to capture inputs to a forward function.
# 
#         Args:
#             func: Forward function to decorate
#             capture_mode: 'args', 'kwargs', 'timestep'
# 
#         Returns:
#             Wrapped function
#         """
# 
#         @functools.wraps(func)
#         def wrapper(*args, **kwargs):
#             # Get function signature and bind arguments
#             sig = inspect.signature(func)
#             bound = sig.bind(*args, **kwargs)
#             bound.apply_defaults()
# 
#             # Handle 'self' for methods
#             is_method = 'self' in sig.parameters
#             captured_args = list(bound.args[1:]) if is_method else list(bound.args)
# 
#             captured_kwargs = bound.arguments.copy()
#             if is_method and 'self' in captured_kwargs:
#                 del captured_kwargs['self']
# 
#             # Apply capture mode
#             if capture_mode == 'args':
#                 captured_kwargs = {}
#                 record = captured_args
#             elif capture_mode == 'kwargs':
#                 captured_args = []
#                 record = captured_kwargs
#             elif capture_mode == 'timestep':
#                 record = {
#                     "tag": "",
#                     "timestep_idx": TimestepManager.get_timestep_idx(),
#                     "module_name": func.__qualname__,
#                     "args": captured_args,
#                     "kwargs": captured_kwargs
#                 }
#             else:
#                 raise ValueError(f"Invalid capture_mode: {capture_mode}. Must be 'args' or 'kwargs' or 'timestep'")
# 
#             # Execute original function
#             result = func(*args, **kwargs)
# 
#             # Store record
#             record = to_device(record, device='cpu')
#             cls.add_record(record)
# 
#             return result
# 
#         return wrapper
# 
# 
# class DumperManager(nn.Module):
#     """Module that listens to and captures forward pass inputs and outputs."""
# 
#     def __init__(
#             self,
#             module: nn.Module,
#             capture_mode: str = 'args',
#     ):
#         """
#         Initialize a listener for the given module.
# 
#         Args:
#             module: Module to listen to
#             capture_mode: 'args' or 'kwargs' or 'timestep'
#         """
#         super().__init__()
#         self.module = module
#         self.capture_mode = capture_mode
#         self.old_forward = None
# 
#         if capture_mode not in {'args', 'kwargs', 'timestep'}:
#             raise ValueError(f"Invalid capture_mode: {capture_mode}. Must be 'args' or 'kwargs' or 'timestep'")
# 
#         self._add_hook(self.module)
# 
#     def save(self, path: str = '__output.pth') -> List[Dict[str, Any]]:
#         """Save captured data and restore original forward method."""
#         data = InputCapture.get_all()
#         torch.save(data, path)
# 
#         # Restore original forward method
#         if self.old_forward:
#             self.module.forward = self.old_forward
#             self.old_forward = None
# 
#         logger.info('Captured data saved to: %r', path)
#         return data
# 
#     def reset(self) -> None:
#         """Reset captured inputs."""
#         InputCapture.reset()
# 
#     def _add_hook(self, module: nn.Module) -> Callable:
#         """Add forward hook to the module."""
#         self.old_forward = module.forward
#         wrapper = InputCapture.capture_forward_inputs(
#             self.old_forward,
#             capture_mode=self.capture_mode,
#         )
#         module.forward = wrapper
#         return wrapper
# 
# 
# def to_device(data, device, depth=0):
#     """ recursive function to move data to the specified device """
#     if depth > MAX_RECURSION_DEPTH:
#         raise RecursionError(f"Maximum recursion depth {MAX_RECURSION_DEPTH} exceeded")
# 
#     if isinstance(data, dict):
#         return {k: to_device(v, device, depth=depth + 1) for k, v in data.items()}
#     elif isinstance(data, list):
#         return [to_device(item, device, depth=depth + 1) for item in data]
#     elif isinstance(data, tuple):
#         return tuple(to_device(item, device, depth=depth + 1) for item in data)
#     elif isinstance(data, torch.Tensor):
#         return data.to(device)
#     else:
#         return data
# 
# 
# def get_rank():
#     """
#     Get the rank of the current process.
#     """
#     if torch.distributed.is_initialized():
#         return torch.distributed.get_rank()
#     else:
#         return 0
