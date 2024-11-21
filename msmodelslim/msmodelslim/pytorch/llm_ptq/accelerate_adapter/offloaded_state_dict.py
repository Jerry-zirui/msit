import copy
import os
from typing import Dict, Optional, Union, Mapping, MutableMapping

import torch
from typing_extensions import Self

from msmodelslim.pytorch.llm_ptq.accelerate_adapter.hook_adapter import WritableOffloadedWeightsLoader, \
    upload_module_weights, offload_module_weights
from msmodelslim.pytorch.llm_ptq.accelerate_adapter.utils import DEVICE_CPU

OFFLOAD_MEMORY = "memory"
OFFLOAD_DISK = "disk"


class StateDictConfig(dict):
    typ = None


def create_state_dict(config: StateDictConfig) -> MutableMapping:
    if not isinstance(config, StateDictConfig):
        raise ValueError("state dict config must be StateDictConfig")

    offload_typ = config.typ
    if offload_typ == OFFLOAD_MEMORY:
        return MemoryStateDict(**config)
    elif offload_typ == OFFLOAD_DISK:
        return DiskStateDict(**config)


def copy_offloaded_state_dict(model: torch.nn.Module, config: StateDictConfig) -> Mapping:
    remove_handler = []
    for name, m in model.named_modules():
        remove_handler.append(m.register_state_dict_pre_hook(
            lambda module, prefix, keep_vars: upload_module_weights(module)))
        remove_handler.append(m._register_state_dict_hook(
            lambda module, state_dict, prefix, local_metadata: offload_module_weights(module)))
    new_state_dict = create_state_dict(config)
    new_state_dict = model.state_dict(destination=new_state_dict)
    for handler in remove_handler:
        handler.remove()
    return new_state_dict


class MemoryStateDictConfig(StateDictConfig):
    typ = OFFLOAD_MEMORY


class MemoryStateDict(dict):
    """

    """

    def __setitem__(self, __key: str, __value: torch.Tensor):
        __value = copy.deepcopy(__value).to(DEVICE_CPU)
        return super().__setitem__(__key, __value)


class DiskStateDictConfig(StateDictConfig):
    typ = OFFLOAD_DISK
    ARG_SAVE_FOLDER = "save_folder"

    def __init__(self) -> None:
        super().__init__(save_folder=None)

    def save_folder(self, __save_folder: Optional[Union[str, os.PathLike]]) -> Self:
        if not isinstance(__save_folder, (str, os.PathLike)):
            raise ValueError("path to state dict must be str or os.PathLike")

        self[self.ARG_SAVE_FOLDER] = __save_folder
        return self


class DiskStateDict(WritableOffloadedWeightsLoader):
    """

    """

    def __init__(self, save_folder: Optional[Union[str, os.PathLike]]):
        os.makedirs(save_folder, exist_ok=True)
        super().__init__(save_folder=save_folder, index={})
