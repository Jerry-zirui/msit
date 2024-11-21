import torch
from accelerate.utils import OffloadedWeightsLoader

HF_HOOK = '_hf_hook'
WEIGHTS_MAP = 'weights_map'
OLD_HOOK = 'old_hook'
DEVICE_CPU = 'cpu'


def judge_model_with_accelerate(model: torch.nn.Module) -> bool:
    """

    """
    for _, mod in model.named_modules():
        if hasattr(mod, HF_HOOK):
            return True
    return False


def get_offloaded_dataset(model: torch.nn.Module) -> OffloadedWeightsLoader | None:
    """
    if accelerate is on and offload to disk, return dataset, else return None
    """

    for _, mod in model.named_modules():
        if hasattr(mod, HF_HOOK):
            hook = mod._hf_hook
            if hasattr(hook, OLD_HOOK):
                hook = hook.old_hook
            if hasattr(hook, WEIGHTS_MAP) \
                    and hook.weights_map is not None \
                    and isinstance(hook.weights_map.dataset, OffloadedWeightsLoader) \
                    and hook.weights_map.dataset.save_folder:
                return hook.weights_map.dataset
    return None
