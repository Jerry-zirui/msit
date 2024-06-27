# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd. 2022-2022. All rights reserved.

from automl.modelslim.pytorch.quant.ptq_tools import QuantConfig

__all__ = ['QuantConfig']

try:
    from automl.modelslim.pytorch.quant.ptq_tools import Calibrator
except ModuleNotFoundError as exception:
    from modelslim import logger

    logger.info("can not import Calibrator")
else:
    __all__ += ['Calibrator']
