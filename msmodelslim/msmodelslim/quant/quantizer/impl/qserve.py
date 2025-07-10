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

from typing import Optional, Tuple

import torch
import torch.nn as nn

import msmodelslim.quant.ir as qir
from msmodelslim import logger
from msmodelslim.core.QAL import QParam
from msmodelslim.core.API import dequantize
from msmodelslim.core.QAL.qbase import QStorage, QScheme
from msmodelslim.core.QAL.qregistry import QABCRegistry
from msmodelslim.quant.quantizer.base import AutoWeightQuantizer, QConfig


@QABCRegistry.register_abc(
    dispatch_key=Tuple[QScheme, QScheme],
)
class QServerWeightQuantizerImpl(nn.Module):

    @classmethod
    def from_config(cls, stage1_cfg: QConfig, stage2_cfg: QConfig, *args, **kwargs) -> "QServerWeightQuantizerImpl":
        return QABCRegistry.create(
            QServerWeightQuantizerImpl,
            (stage1_cfg.to_scheme(), stage2_cfg.to_scheme(),
            ),
            (stage1_cfg, stage2_cfg, *args),
            **kwargs
        )

    def __init__(self, stage1_cfg: QConfig, stage2_cfg: QConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stage1_cfg = stage1_cfg
        self.stage2_cfg = stage2_cfg
        self.stage1_quantizer = AutoWeightQuantizer.from_config(stage1_cfg)
        self.stage2_quantizer = AutoWeightQuantizer.from_config(stage2_cfg)
        self.weight: Optional[torch.Tensor] = None
        self.bias: Optional[torch.Tensor] = None


@QABCRegistry.multi_register(
    dispatch_key=[
        qir.int4_two_stage_qserve,
    ],
    abc_type=AutoWeightQuantizer
)
class QServeTwoStageWeightQuantizer(AutoWeightQuantizer):

    def __init__(self, config: QConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)

        stage1_cfg = config.ext.get('stage1', None)

        if stage1_cfg is None:
            raise ValueError(
                "Stage1 config is required when using QServeTwoStageWeightQuantizer, this quantizer uses two stages to quantize weights, for more details, please refer to paper for QServe")

        if not isinstance(stage1_cfg, QConfig):
            raise TypeError(
                "Stage1 config must be a QConfig, it's used to describe the first stage of quantization, but got {}".format(
                    type(stage1_cfg)))

        stage2_method = config.ext.get('stage2_method', None)

        if stage2_method is None:
            logger.warning("Stage2 method is not specified, using minmax for default")
            stage2_method = "minmax"

        stage2_cfg = QConfig(
            scope=config.scope,
            dtype=config.dtype,
            symmetric=config.symmetric,
            method=stage2_method
        )

        self.config = config
        self.impl = QServerWeightQuantizerImpl.from_config(stage1_cfg, stage2_cfg)

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.impl(x)

    def init_weight(self, weight: torch.Tensor | QStorage, bias: Optional[torch.Tensor] = None) -> None:
        return self.impl.stage1_quantizer.init_weight(weight, bias)

    def get_q_storage(self) -> QStorage:
        return self.impl.stage2_quantizer.get_q_storage()

    def get_q_param(self) -> QParam:
        return QParam(
            scheme=qir.int4_two_stage_qserve,
            ext={
                "stage1_q_param": self.impl.stage1_quantizer.get_q_param(),
                "stage2_q_param": self.impl.stage2_quantizer.get_q_param()
            }
        )

@QABCRegistry.multi_register(
    dispatch_key=[
        (qir.int8_per_channel_sym_minmax, qir.int4_per_group_sym_minmax),
        (qir.int8_per_channel_sym_minmax, qir.int4_per_group_sym_hqq),
    ],
    abc_type=QServerWeightQuantizerImpl
)
class QServerWeightQuantizerImpl1(QServerWeightQuantizerImpl):

    def __init__(self, stage1_cfg: QConfig, stage2_cfg: QConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stage1_cfg = stage1_cfg
        self.stage2_cfg = stage2_cfg
        self.stage1_quantizer = AutoWeightQuantizer.from_config(stage1_cfg)
        self.stage2_quantizer = AutoWeightQuantizer.from_config(stage2_cfg)
        self.weight: Optional[torch.Tensor] = None
        self.bias: Optional[torch.Tensor] = None

    def forward(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.weight is None:
            raise RuntimeError("Weight is not initialized, please call init_weight first")

        self.stage1_quantizer.init_weight(self.weight, self.bias)
        self.stage1_quantizer(x)

        # _q suffix means quantized, _dq suffix means dequantized
        weight_q = self.stage1_quantizer.get_q_storage()
        weight_q_param = self.stage1_quantizer.get_q_param()

        self.stage2_quantizer.init_weight(weight_q.value.to(self.weight.dtype), self.bias)
        weight_q_q_dq = self.stage2_quantizer(x)
        weight_q_q_dq_dq = dequantize(weight_q_q_dq, weight_q_param)

        return weight_q_q_dq_dq.value
