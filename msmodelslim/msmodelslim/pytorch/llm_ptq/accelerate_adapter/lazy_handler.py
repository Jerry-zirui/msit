from typing import Callable

import torch

from msmodelslim.pytorch.llm_ptq.llm_ptq_tools.save_utils import get_tensor_size


def handle_lazy_tensor(dic: dict):
    for key, tensor in dic:
        if isinstance(tensor, LazyTensor):
            dic[key] = tensor.value


class LazyTensor:
    def __init__(self, func: Callable[..., torch.Tensor], tensor: torch.Tensor = None, **kwargs):
        self._func = func
        self._kwargs = kwargs
        self._size = tensor is not None and get_tensor_size(tensor)

        if self._size is not None:
            return

        tensor = self._func(**self._kwargs)
        self._size = get_tensor_size(tensor)

    @property
    def value(self):
        return self._func(**self._kwargs).cpu().contiguous()

    @property
    def size(self):
        return self._size
