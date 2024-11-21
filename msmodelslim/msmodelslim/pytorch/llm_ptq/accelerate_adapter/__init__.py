from .hook_adapter import replace_device_align_hook_if_needed
from .hook_adapter import move_update_weight_hook_if_need
from .hook_adapter import get_state_dict_copy
from .hook_adapter import clear_unused_module

__all__ = ['replace_device_align_hook_if_needed', 'move_update_weight_hook_if_need', 'get_state_dict_copy',
           'clear_unused_module']
