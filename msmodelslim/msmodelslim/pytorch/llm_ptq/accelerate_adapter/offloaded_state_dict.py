import copy
import os
from typing import Dict, Optional, Union, Mapping

import torch

from msmodelslim.pytorch.llm_ptq.accelerate_adapter.hook_adapter import WritableOffloadedWeightsLoader, \
    upload_module_weights, offload_module_weights


def copy_offloaded_state_dict(model: torch.nn.Module, save_folder: Optional[Union[str, os.PathLike]]) -> Mapping:
    remove_handler = []
    for name, m in model.named_modules():
        remove_handler.append(m.register_state_dict_pre_hook(
            lambda module, prefix, keep_vars: upload_module_weights(module)))
        remove_handler.append(m._register_state_dict_hook(
            lambda module, state_dict, prefix, local_metadata: offload_module_weights(module)))
    new_state_dict = OffloadedStateDict(save_folder=save_folder)
    new_state_dict = model.state_dict(destination=new_state_dict)
    for handler in remove_handler:
        handler.remove()
    return new_state_dict


class OffloadedStateDict(WritableOffloadedWeightsLoader):
    """

    """
    def __init__(self, save_folder: Optional[Union[str, os.PathLike]]):
        os.makedirs(save_folder, exist_ok=True)
        super().__init__(save_folder=save_folder, index={})
