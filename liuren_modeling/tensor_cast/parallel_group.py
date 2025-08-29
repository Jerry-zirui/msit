from typing import Optional

import torch

from .model_config import ParallelConfig
from .utils import divide


class ParallelGroup:
    """
    ParallelGroup handles all communication operations of its process group.
    """

    rank: int  # global rank
    local_rank: int  # local rank in the group
    ranks: list[int]  # global ranks in the group

    def __init__(
        self, rank, local_rank, group_ranks: list[list[int]], use_custom_op_call=True
    ):
        self.rank = rank
        self.local_rank = local_rank
        for ranks in group_ranks:
            if self.rank in ranks:
                self.ranks = ranks
                self.ranks.sort()
                self.rank_in_group = ranks.index(self.rank)
                break
        self.world_size = len(self.ranks)
        self.group_name = self.get_group_name()
        self.use_custom_op_call = use_custom_op_call

    def get_group_name(self):
        return "_".join([str(rank) for rank in self.ranks])

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        if self.use_custom_op_call:
            return torch.ops.tensor_cast.all_reduce_fake(input_, self.group_name)
        else:
            # TO-DO
            pass

    def reduce_scatter(self, input_: torch.Tensor, dim: int = 0) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        if self.use_custom_op_call:
            return torch.ops.tensor_cast.reduce_scatter_fake(
                input_, dim, self.world_size, self.group_name
            )
        else:
            # TO-DO
            pass

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        if self.use_custom_op_call:
            return torch.ops.tensor_cast.all_gather_fake(
                input_, dim, self.world_size, self.group_name
            )
        else:
            # To-do
            pass

    def slice(self, input_: torch.Tensor, dim: int = 0) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        split_size = divide(input_.size()[dim], self.world_size)
        return torch.split(input_, split_size_or_sections=split_size, dim=dim)[
            self.rank_in_group
        ]


_TP: Optional[ParallelGroup] = None
_DP: Optional[ParallelGroup] = None

_ATTN_TP: Optional[ParallelGroup] = None
_ATTN_DP: Optional[ParallelGroup] = None

_LMHEAD_TP: Optional[ParallelGroup] = None
_LMHEAD_DP: Optional[ParallelGroup] = None


def get_tp_group() -> ParallelGroup:
    assert _TP is not None, "tensor parallel group is not initialized"
    return _TP


def get_dp_group() -> ParallelGroup:
    assert _TP is not None, "data parallel group is not initialized"
    return _TP


def get_attn_tp_group() -> ParallelGroup:
    assert _ATTN_TP is not None, "attention tensor parallel group is not initialized"
    return _ATTN_TP


def get_attn_dp_group() -> ParallelGroup:
    assert _ATTN_TP is not None, "attention data parallel group is not initialized"
    return _ATTN_TP


def get_lmhead_tp_group() -> ParallelGroup:
    assert _LMHEAD_TP is not None, "lmhead tensor parallel group is not initialized"
    return _LMHEAD_TP


def get_lmhead_dp_group() -> ParallelGroup:
    assert _LMHEAD_TP is not None, "lmhead data parallel group is not initialized"
    return _LMHEAD_TP


def initialize_model_parallel(parallel_config: ParallelConfig) -> None:
    world_size = parallel_config.world_size
    rank = parallel_config.rank
    local_rank = parallel_config.local_rank

    tensor_parallel_size = parallel_config.tensor_parallel_size
    pipeline_parallel_size = parallel_config.pipeline_parallel_size
    data_parallel_size = parallel_config.data_parallel_size

    all_ranks = torch.arange(world_size)

    def initialize_parallel(
        init_tensor_parallel, tensor_parallel_size, data_parallel_size
    ):
        if init_tensor_parallel:
            group_ranks = all_ranks.reshape(-1, tensor_parallel_size).unbind(0)
        else:
            group_ranks = (
                all_ranks.reshape(
                    -1, data_parallel_size, pipeline_parallel_size, tensor_parallel_size
                )
                .transpose(1, 3)
                .reshape(-1, data_parallel_size)
                .unbind(0)
            )

        _ParallelGroup = ParallelGroup(
            rank=rank,
            local_rank=local_rank,
            group_ranks=[x.tolist() for x in group_ranks],
        )
        return _ParallelGroup

    global _TP
    _TP = initialize_parallel(True, tensor_parallel_size, data_parallel_size)

    global _DP
    _DP = initialize_parallel(False, tensor_parallel_size, data_parallel_size)

    global _ATTN_TP
    _ATTN_TP = initialize_parallel(
        True,
        parallel_config.attention_tensor_parallel_size,
        parallel_config.attention_data_parallel_size,
    )
    global _ATTN_DP
    _ATTN_DP = initialize_parallel(
        False,
        parallel_config.attention_tensor_parallel_size,
        parallel_config.attention_data_parallel_size,
    )

    global _LMHEAD_TP
    _LMHEAD_TP = initialize_parallel(
        True,
        parallel_config.lmhead_tensor_parallel_size,
        parallel_config.lmhead_data_parallel_size,
    )
    global _LMHEAD_DP
    _LMHEAD_DP = initialize_parallel(
        False,
        parallel_config.lmhead_tensor_parallel_size,
        parallel_config.lmhead_data_parallel_size,
    )
