#  -*- coding: utf-8 -*-
#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.


from typing import List, Optional, Tuple

import torch
from torch import distributed as dist
from torch.ao.quantization import HistogramObserver

from msmodelslim.quant.observer.base import QObserverConfig, AutoMinMaxObserver


# this code is modified from torch.ao.quantization.observer.HistogramObserver._upscale_histogram
def _upscale_histogram(
        histogram: torch.Tensor,
        orig_min: torch.Tensor,
        orig_max: torch.Tensor,
        update_min: torch.Tensor,
        update_max: torch.Tensor,
        bins: int = 2048,
        upsample_rate: int = 16,
):
    # this turns the histogram into a more fine-coarsed histogram to reduce
    # bin quantization errors
    histogram = histogram.repeat_interleave(upsample_rate) / upsample_rate
    bin_size = (orig_max - orig_min) / (bins * upsample_rate)
    mid_points_histogram = (
            torch.linspace(
                orig_min,
                orig_max,
                bins * upsample_rate + 1,
                device=orig_min.device,
            )[:-1].to(histogram.device)
            + 0.5 * bin_size
    )
    boundaries_new_histogram = torch.linspace(
        update_min, update_max, bins + 1, device=update_min.device
    ).to(histogram.device)
    # this maps the mid-points of the histogram to the new histogram's space
    bucket_assignments = (
            torch.bucketize(mid_points_histogram, boundaries_new_histogram, right=True)
            - 1
    )
    # this then maps the histogram mid-points in the new space, weighted by the original histogram's values
    # this is just the old histogram in the new histogram's space

    # In case due to numerical issues the values land higher/lower than the maximum/minimum
    bucket_assignments[bucket_assignments >= bins] = bins - 1
    bucket_assignments[bucket_assignments < 0] = 0

    update_histogram = torch.bincount(
        bucket_assignments, weights=histogram, minlength=bins
    )
    return update_histogram


def _merge_histogram(
        histogram_list: List[torch.Tensor],
        min_val_list: List[torch.Tensor],
        max_val_list: List[torch.Tensor]
):
    new_min_val = torch.min(torch.stack(min_val_list))
    new_max_val = torch.max(torch.stack(max_val_list))
    histogram_list = [_upscale_histogram(histogram, min_val, max_val, new_min_val, new_max_val) for
                      histogram, min_val, max_val in zip(histogram_list, min_val_list, max_val_list)]
    new_histogram = torch.zeros_like(histogram_list[0])
    for histogram in histogram_list:
        new_histogram += histogram
    return new_histogram, new_min_val, new_max_val


class HistogramStrategyConfig(QObserverConfig):
    type: str = "histogram"


class HistogramStatistic(AutoMinMaxObserver):

    def __init__(self, config: HistogramStrategyConfig):
        self.config = config
        self.min_val = torch.tensor(float('-inf'))
        self.max_val = torch.tensor(float('inf'))
        self.torch_observer = HistogramObserver(
            dtype=torch.qint8,
            qscheme=torch.per_tensor_affine
        )
        self.upsample_rate = (
            16  # used to reduce quantization errors when up scaling histogram
        )

    def update(self, x: torch.Tensor, sync: bool = False, group: Optional[dist.ProcessGroup] = None):
        self.torch_observer.forward(x)
        self.min_val, self.max_val = self.torch_observer._non_linear_param_search()

        if sync and group:
            self.torch_observer.forward(x)
            histogram_list = [torch.zeros(self.torch_observer.histogram.shape) for _ in
                              range(dist.get_world_size(group))]
            min_val_list = [torch.zeros(self.torch_observer.min_val.shape) for _ in range(dist.get_world_size(group))]
            max_val_list = [torch.zeros(self.torch_observer.max_val.shape) for _ in range(dist.get_world_size(group))]
            dist.all_gather(histogram_list, self.torch_observer.histogram, group=group)
            dist.all_gather(min_val_list, self.torch_observer.min_val, group=group)
            dist.all_gather(max_val_list, self.torch_observer.max_val, group=group)
            new_histogram, new_min_val, new_max_val = _merge_histogram(histogram_list, min_val_list, max_val_list)
            self.torch_observer.histogram = new_histogram
            self.torch_observer.min_val = new_min_val
            self.torch_observer.max_val = new_max_val
            self.min_val, self.max_val = self.torch_observer._non_linear_param_search()

    def reset(self):
        self.min_val = torch.tensor(float('-inf'))
        self.max_val = torch.tensor(float('inf'))
        self.torch_observer = HistogramObserver()

    def get_min_max(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.min_val, self.max_val
