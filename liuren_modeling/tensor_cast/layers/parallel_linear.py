from typing import Optional

import torch
from torch import nn

from ..parallel_group import ParallelGroup
from ..utils import divide


class ParallelLinearBase(torch.nn.Module):
    """
    A parallel linear layer that replaces a standard torch.nn.Linear layer.
    It handles different tensor parallel types.
    """

    def __init__(self, linear_layer: torch.nn.Linear):
        super().__init__()
        self.layer = linear_layer
        self.in_features = linear_layer.in_features
        self.out_features = linear_layer.out_features

    def create_weights(self):
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

class RowParallelLinear(ParallelLinearBase):
    def __init__(
        self,
        linear_layer: torch.nn.Linear,
        tp_group: ParallelGroup,
        slice_input_by_last_dim: bool = False,
        reduce_output: bool = True,
    ):
        super().__init__(linear_layer)
        self.tp_group = tp_group
        self.tp_size = self.tp_group.world_size
        self.tp_rank = self.tp_group.rank_in_group
        self.in_features_per_partition = divide(self.in_features, self.tp_size)
        self.out_features_per_partition = self.out_features
        self.create_weights()
        self.slice_input_by_last_dim = slice_input_by_last_dim
        self.reduce_output = reduce_output

    def create_weights(self):
        shard_weights = torch.split(
            self.layer.weight,
            split_size_or_sections=self.in_features_per_partition,
            dim=1,
        )
        self.layer.weight = nn.Parameter(shard_weights[self.tp_rank].contiguous())
        if self.layer.bias is not None:
            # need to check
            if self.tp_rank != 0:
                self.layer.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.slice_input_by_last_dim:
            slice_inputs = torch.split(
                x, split_size_or_sections=self.in_features_per_partition, dim=-1
            )
            x = slice_inputs[self.tp_rank].contiguous()

        output = self.layer(x)
        if self.reduce_output:
            output = self.tp_group.all_reduce(output)

        return output


class ColumnParallelLinear(ParallelLinearBase):
    def __init__(
        self,
        linear_layer: torch.nn.Linear,
        tp_group: ParallelGroup,
        dp_group: ParallelGroup,
        prev_dp_group: ParallelGroup,
        gather_output: bool = False,
    ):
        super().__init__(linear_layer)
        self.tp_group = tp_group
        self.tp_size = self.tp_group.world_size
        self.tp_rank = self.tp_group.rank_in_group
        self.in_features_per_partition = self.in_features
        self.out_features_per_partition = divide(self.out_features, self.tp_size)
        self.create_weights()
        self.dp_group = dp_group
        self.prev_dp_group = prev_dp_group
        self.gather_slice_input = (
            self.prev_dp_group.world_size != self.dp_group.world_size
        )
        self.gather_output = gather_output

    def create_weights(self):
        shard_weights = torch.split(
            self.layer.weight,
            split_size_or_sections=self.out_features_per_partition,
            dim=0,
        )
        self.layer.weight = nn.Parameter(shard_weights[self.tp_rank].contiguous())
        if self.layer.bias is not None:
            shard_biases = torch.split(
                self.layer.bias, split_size_or_sections=self.out_features_per_partition
            )
            self.layer.bias = nn.Parameter(shard_biases[self.tp_rank].contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gather_slice_input:
            x = self.prev_dp_group.all_gather(x)
            x = self.dp_group.slice(x, dim=0).contiguous()

        output = self.layer(x)
        if self.gather_output:
            output = self.tp_group.all_gather(output)

        return output


COLWISE = "colwise"
ROWWISE = "rowwise"
REPLICATED = "replicated"

PARALLEL_LINEAR_CLS = {
    COLWISE: ColumnParallelLinear,
    ROWWISE: RowParallelLinear,
}
