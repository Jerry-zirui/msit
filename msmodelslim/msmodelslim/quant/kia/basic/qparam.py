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

from typing import Dict, Set, Any

import torch


class QParam:
    """
    QParam用于描述量化参数的抽象类，通常我们可以用若干个torch.Tensor以及一些额外信息来描述量化参数。
    因此，QParma定义了两个接口tensor_map和meta_info，分别用于获取这些torch.Tensor和额外信息。
    """

    tensor_names: Set[str] = set()
    param_dict: Dict[str, torch.Tensor] = dict()

    def meta_info(self) -> Dict[str, Any]:
        return {
            "type": self.__class__.__name__,
            "tensor_names": self.tensor_names,
        }

    def tensor_map(self) -> Dict[str, torch.Tensor]:
        return {
            name: self.param_dict[name]
            for name in self.tensor_names
        }

    def is_valid(self) -> bool:
        is_subset = self.tensor_names.issubset(self.param_dict.keys())
        is_all_tensor = all(isinstance(self.param_dict[name], torch.Tensor) for name in self.tensor_names)
        return is_subset and is_all_tensor


class PerTensorQParam(QParam):
    """
    PerTensorQParam是用于描述PerTensor量化参数的类，其由scale和offset两个参数组成。
    scale和offset的shape均为[1]。
    """

    tensor_names = {"scale", "offset"}

    def is_valid(self) -> bool:
        return (
                super().is_valid()
                and self.param_dict["scale"].shape == [1]
                and self.param_dict["offset"].shape == [1]
        )


class PerChannelQParam(QParam):
    """
    PerChannelQParam是用于描述PerChannel量化参数的类，其由scale和offset两个参数组成。
    scale和offset的shape均为[1, channel]。
    """

    tensor_names = {"scale", "offset"}
    channel_dim: int = 128

    def is_valid(self) -> bool:
        return (
                super().is_valid()
                and self.param_dict["scale"].shape == [1, self.channel_dim]
                and self.param_dict["offset"].shape == [1, self.channel_dim]
        )


class PerGroupQParam(QParam):
    """
    PerGroupQParam是用于描述PerGroup量化参数的类，其由scale和offset两个参数组成。
    scale和offset的shape均为[group_size, :], x为输入tensor的channel维度。
    """

    tensor_names = {"scale", "offset"}
    group_size: int

    def is_valid(self) -> bool:
        return (
                super().is_valid()
                and self.param_dict["scale"].shape[0] == self.group_size
                and self.param_dict["offset"].shape[0] == self.group_size
        )
