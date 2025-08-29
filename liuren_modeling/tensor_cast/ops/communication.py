import torch

from ..utils import divide, register_tensor_cast_op


@register_tensor_cast_op("all_reduce_fake")
def _all_reduce_fake(x: torch.Tensor, group_name: str) -> torch.Tensor:
    return torch.empty_like(x)


@register_tensor_cast_op("reduce_scatter_fake")
def _reduce_scatter_fake(
    x: torch.Tensor, dim: int, world_size: int, group_name: str
) -> torch.Tensor:
    new_shape = list(x.shape)
    new_shape[dim] = divide(new_shape[dim], world_size)
    return torch.empty(new_shape, dtype=x.dtype, device=x.device)


@register_tensor_cast_op("all_gather_fake")
def _all_gather_fake(
    x: torch.Tensor, dim: int, world_size: int, group_name: str
) -> torch.Tensor:
    new_shape = list(x.shape)
    new_shape[dim] = new_shape[dim] * world_size
    return torch.empty(new_shape, dtype=x.dtype, device=x.device)
