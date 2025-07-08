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

from typing import Optional

import torch

from msmodelslim.core.QAL import QDType, QStorage, QParam
from msmodelslim.core.QAL.qapi import fake_quantize
from msmodelslim.core.QAL.qapi.base_api import calculate_per_tensor_qparam
from msmodelslim.core.QAL.qbase import QScope
from msmodelslim.core.QAL.qregistry import QABCRegistry
from msmodelslim.quant.observer.base import QObserverConfig
from msmodelslim.quant.observer.minmax import MsMinMaxObserver
from msmodelslim.quant.quantizer.base import AutoActQuantizer, AutoWeightQuantizer, QConfig


@QABCRegistry.multi_register(
    dispatch_key=[
        (QScope.PER_TENSOR, QDType.INT8, "minmax", True),
        (QScope.PER_TENSOR, QDType.INT8, "minmax", False),
        (QScope.PER_TENSOR, QDType.FP8_E4M3, "minmax", True),
        (QScope.PER_TENSOR, QDType.FP8_E4M3, "minmax", True)
    ],
    abc_name=AutoActQuantizer.__name__
)
class ActPerTensorMinmax(AutoActQuantizer):

    def __init__(self, config: QConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.config = config
        minmax_config_ext = config.ext.pop("minmax_config", None)
        minmax_config = QObserverConfig.model_validate({
            "method": "minmax",
            "scope": "per_tensor",
            "ext": minmax_config_ext
        })
        self.minmax_observer = MsMinMaxObserver(minmax_config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.minmax_observer.reset()
        self.minmax_observer.update(x)
        min_val, max_val = self.minmax_observer.get_min_max()
        qparam = calculate_per_tensor_qparam(
            min_val=min_val,
            max_val=max_val,
            q_dtype=QDType(self.config.dtype),
            q_scope=QScope(self.config.scope),
            symmetric=self.config.symmetric,
        )
        return fake_quantize(x, qparam)


@QABCRegistry.multi_register(
    dispatch_key=[
        (QScope.PER_TOKEN, QDType.INT8, "minmax", True),
        (QScope.PER_TOKEN, QDType.INT8, "minmax", False),
        (QScope.PER_TOKEN, QDType.FP8_E4M3, "minmax", True),
        (QScope.PER_TOKEN, QDType.FP8_E4M3, "minmax", True)
    ],
    abc_name=AutoActQuantizer.__name__
)
class ActPerTokenMinmax(ActPerTensorMinmax):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.minmax_observer.reset()
        return super().forward(x)


@QABCRegistry.multi_register(
    dispatch_key=[
        (QScope.PER_GROUP, QDType.INT8, "minmax", True),
        (QScope.PER_GROUP, QDType.INT8, "minmax", False),
        (QScope.PER_GROUP, QDType.FP8_E4M3, "minmax", True),
        (QScope.PER_GROUP, QDType.FP8_E4M3, "minmax", True)
    ],
    abc_name=AutoWeightQuantizer.__name__
)
class WeightPerGroupMinmax(AutoWeightQuantizer):


    def __init__(self, config: QConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        raise NotImplementedError()

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        raise NotImplementedError()

    def init_weight(self, weight: torch.Tensor | QStorage, bias: Optional[torch.Tensor] = None) -> None:
        raise NotImplementedError()

    def get_q_storage(self) -> QStorage:
        pass

    def get_q_param(self) -> QParam:
        pass
