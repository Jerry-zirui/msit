#  -*- coding: utf-8 -*-
#  Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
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

from abc import abstractmethod
from typing import Optional, Dict, Any

import torch
from pydantic import Field, BaseModel
from torch import distributed as dist

from msmodelslim.core.QAL.qbase import QScope


class QObserverConfig(BaseModel):
    method: str = Field(default="minmax")
    scope: QScope = Field(default=QScope.PER_TENSOR)
    ext: Dict[str, Any] = Field(default_factory=dict)


class BaseObserver:
    """
    观察者的基类，用于观察和收集张量数据的统计信息。

    观察者负责统计某种具体的统计信息，例如，MinMaxObserver 负责统计张量数据的min和max值。

    通过多次调用 update 方法，可以更新观察者的统计信息。

    """

    @abstractmethod
    def update(self, x: torch.Tensor, sync: bool = False, group: Optional[dist.ProcessGroup] = None):
        """
        更新观察者的统计信息。

        根据输入张量和内部确定的缩减维度，更新统计策略的状态。

        参数:
            x: 输入张量，包含需要观察的数据
            sync: 是否同步更新统计信息
            group: 通信组，用于同步更新统计信息的进程组
        """

    @abstractmethod
    def reset(self) -> None:
        """
        重置观察者的统计信息。
        """
        pass
