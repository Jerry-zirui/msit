import os
from typing import Mapping, Dict, Optional, Union, List

import torch
from accelerate.hooks import ModelHook
from accelerate.hooks import AlignDevicesHook, SequentialHook
from accelerate.utils import PrefixedDataset, OffloadedWeightsLoader, load_offloaded_weight, offload_state_dict, offload_weight, save_offload_index


class PrepareWeight:
    def __init__(self, module: torch.nn.Module):
        self.module = module

    def __enter__(self):
        if hasattr(self.module, '_hf_hook'):
            self.module._hf_hook.pre_forward(self.module, *[], **{})
        pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        if hasattr(self.module, '_hf_hook'):
            self.module._hf_hook.post_forward(self.module, *[torch.zeros([1])], **{})
        pass

class WritableOffloadedWeightsLoader(OffloadedWeightsLoader):
    """
    A writable collection taht loads weights stored in a given state dict or memory-mapped on disk.

    Args:
        state_dict (`Dict[str, torch.Tensor]`, *optional*):
            A dictionary parameter name to tensor.
        save_folder (`str` or `os.PathLike`, *optional*):
            The directory in which the weights are stored (by `offload_state_dict` for instance).
        index (`Dict`, *optional*):
            A dictionary from weight name to their information (`dtype`/ `shape` or safetensors filename). Will default
            to the index saved in `save_folder`.
    """

    def __init__(self, state_dict: Dict[str, torch.Tensor] = None,
                 save_folder: Optional[Union[str, os.PathLike]] = None, index: Mapping = None, device=None):
        super().__init__(state_dict, save_folder, index, device)

    def update_all_keys(self):
        self.all_keys = list(self.state_dict.keys())

    def __setitem__(self, key, value):
        if key in self.state_dict:
            self.state_dict[key] = value.cpu()
            self.update_all_keys()
            return
        index = offload_weight(value, key, self.save_folder, index=self.index)
        save_offload_index(index, self.save_folder)
        offload_state_dict(self.save_folder, {key:value})
        self.update_all_keys()
        return

class UpdateWeightsMapHook(ModelHook):
    def __init__(self, name: str, old_hook: AlignDevicesHook):
        if not isinstance(old_hook, AlignDevicesHook):
            raise ValueError("old_hook must be AlignDevicesHook")

        self.name = name
        self.old_hook = old_hook

    def update_offload_weights_map(self, module, recurse=False):
        align_device_hook = get_device_align_hook(self.old_hook)
        weights_map = align_device_hook.weights_map

        if not isinstance(weights_map, PrefixedDataset):
            raise ValueError("weights_map is not PrefixedDataset")

        print({key: item.device for key, item in module.named_parameters(recurse=recurse)})

        if weights_map:
            for key, item in module.named_parameters(recurse=recurse):
                if key not in weights_map:
                    print(f"{weights_map.prefix + key} not in weight map, add it")

                    dataset = weights_map.dataset

                    if not isinstance(dataset, WritableOffloadedWeightsLoader):
                        raise ValueError("dataset must be WriableOffloadedWeightsLoader")

                    dataset[weights_map.prefix+key] = item

    def init_hook(self, module):
        self.update_offload_weights_map(module, False)
        return self.old_hook.init_hook(module)

    def detach_hook(self, module):
        return self.detach_hook(module)

    def pre_forward(self, module, *args, **kwargs):
        return self.pre_forward(module, *args, **kwargs)

    def post_forward(self, module, output):
        self.update_offload_weights_map(module, False)
        return self.post_forward(module, output)

def replace_offload_weights_loader(hook: AlignDevicesHook):
    pass

def get_device_align_hook(obj) -> AlignDevicesHook:
    if isinstance(obj, AlignDevicesHook):
        return obj
    elif isinstance(obj, torch.nn.Module) and hasattr(obj, '_hf_hook'):
        return get_device_align_hook(getattr(obj, '_hf_hook'))
    elif isinstance(obj, SequentialHook):
        for hook in obj.hooks:
            if isinstance(hook, AlignDevicesHook):
                return hook
    raise ValueError("this obj has no AlignDevicesHook")
