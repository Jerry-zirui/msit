# Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.
import os
from typing import Mapping, Dict, Optional, Union

import torch
from accelerate.hooks import ModelHook, AlignDevicesHook, remove_hook_from_module, add_hook_to_module
from accelerate.utils import PrefixedDataset, OffloadedWeightsLoader
from accelerate.utils import offload_state_dict, offload_weight, save_offload_index


class PrepareWeight:
    """
    调用Accelerate的Hook，将模块的权重准备至执行设备上
    """

    def __init__(self, module: torch.nn.Module, post_force=False, post_recurse=False):
        self.module = module
        self.post_force = post_force
        self.post_recurse = post_force

    def __enter__(self):
        if hasattr(self.module, '_hf_hook'):

            hook = getattr(self.module, '_hf_hook')

            if isinstance(hook, UpdateWeightsMapHook):
                hook.enable_post_force(self.post_force)
                hook.enable_post_recurse(self.post_recurse)

            hook.pre_forward(self.module, *[], **{})

    def __exit__(self, exc_type, exc_val, exc_tb):
        if hasattr(self.module, '_hf_hook'):
            hook = getattr(self.module, '_hf_hook')
            hook.post_forward(self.module, *[torch.zeros([1])], **{})


def upload_module_weights(module: torch.nn.Module, post_force=False, post_recurse=False):
    if hasattr(module, '_hf_hook'):
        hook = getattr(module, '_hf_hook')

        if isinstance(hook, UpdateWeightsMapHook):
            hook.enable_post_force(post_force)
            hook.enable_post_recurse(post_recurse)

        hook.pre_forward(module, *[], **{})

def offload_module_weights(module: torch.nn.Module):
    if hasattr(module, '_hf_hook'):
        hook = getattr(module, '_hf_hook')
        hook.post_forward(module, *[torch.zeros([1])], **{})


class WritableOffloadedWeightsLoader(OffloadedWeightsLoader):
    """
    对OffloadedWeightsLoader的拓展，支持参数写入
    """

    def __init__(self,
                 state_dict: Dict[str, torch.Tensor] = None,
                 save_folder: Optional[Union[str, os.PathLike]] = None,
                 index: Mapping = None,
                 device=None):
        super().__init__(state_dict, save_folder, index, device)

    def update_all_keys(self):
        self.all_keys = list(self.state_dict.keys())
        self.all_keys.extend([key for key in self.index if key not in self.all_keys])
        pass

    def __setitem__(self, key, value):
        if key in self.state_dict:
            self.state_dict[key] = value.cpu()
            self.update_all_keys()
            return
        index = offload_weight(value, key, self.save_folder, index=self.index)
        save_offload_index(index, self.save_folder)
        offload_state_dict(self.save_folder, {key: value})
        self.update_all_keys()
        return


class UpdateWeightsMapHook(ModelHook):
    """
    包装AlignDevicesHook并拓展其功能，可以支持模块动态添加参数
    """

    def __init__(self, old_hook: AlignDevicesHook):
        if not isinstance(old_hook, AlignDevicesHook):
            raise ValueError("old_hook must be AlignDevicesHook")

        self.old_hook = old_hook
        self.post_force = False
        self.post_recurse = False

    def enable_post_force(self, enable: bool):
        self.post_force = enable
        return self

    def enable_post_recurse(self, enable: bool):
        self.post_recurse = enable
        return self

    def update_weights_map(self, module, force_update=False, recurse=False):

        weights_map = self.old_hook.weights_map

        if not isinstance(weights_map, PrefixedDataset):
            raise ValueError("weights_map is not PrefixedDataset")

        for key, item in module.named_parameters(recurse=recurse):
            if force_update or key not in weights_map:
                print(f"{weights_map.prefix + key} not in weight map, add it")

                dataset = weights_map.dataset

                if not isinstance(dataset, WritableOffloadedWeightsLoader):
                    raise ValueError("dataset must be WritableOffloadedWeightsLoader")

                dataset[weights_map.prefix + key] = item

        return self

    def init_hook(self, module):
        self.update_weights_map(module, force_update=True, recurse=True)
        return self.old_hook.init_hook(module)

    def detach_hook(self, module):
        return self.old_hook.detach_hook(module)

    def pre_forward(self, module, *args, **kwargs):
        return self.old_hook.pre_forward(module, *args, **kwargs)

    def post_forward(self, module, output):
        self.update_weights_map(module, force_update=self.post_force, recurse=self.post_recurse)
        return self.old_hook.post_forward(module, output)


def replace_offloaded_weights_loader(hook: AlignDevicesHook):
    if not isinstance(hook.weights_map, PrefixedDataset):
        raise ValueError("Unexpected weights map")

    old_loader: OffloadedWeightsLoader = getattr(hook.weights_map, 'dataset')
    new_loader = WritableOffloadedWeightsLoader(old_loader.state_dict, old_loader.save_folder, old_loader.index,
                                                old_loader.device)
    setattr(hook, 'dataset', new_loader)


def replace_device_align_hook_if_needed(module: torch.nn.Module, recurse=False):
    if hasattr(module, '_hf_hook') and isinstance(getattr(module, '_hf_hook'), AlignDevicesHook) \
            and module._hf_hook.weights_map is not None:
        old_hook = getattr(module, '_hf_hook')
        replace_offloaded_weights_loader(old_hook)
        new_hook = UpdateWeightsMapHook(getattr(module, '_hf_hook'))
        setattr(module, '_hf_hook', new_hook)

    if not recurse:
        return

    for name, module in module.named_modules():
        replace_device_align_hook_if_needed(module, recurse)


def move_update_weight_hook_if_need(old_module, new_module, as_submodule=False):
    if hasattr(old_module, '_hf_hook'):

        old_hook: UpdateWeightsMapHook = getattr(old_module, '_hf_hook')
        remove_hook_from_module(old_module)

        if as_submodule:
            old_hook.old_hook.place_submodules = True

        add_hook_to_module(new_module, old_hook)
