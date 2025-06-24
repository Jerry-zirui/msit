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

"""
Quantization Abstract Layer，量化抽象层，提供了可拓展的量化函数管理。
"""

__all__ = [
    "quantize",
    "dequantize",
    "fake_quantize",

    "PerGroupQParam",
    "PerChannelQParam",
    "PerTensorQParam",

    "qint8",
    "qint4",
]

from QAL.qbase import QDType
from QAL.qdtypes import QInt4DType, QInt8DType
from QAL.qparams import PerGroupQParam, PerChannelQParam, PerTensorQParam
from .qapi import quantize, dequantize, fake_quantize

qint8: QDType = QInt8DType()
qint4: QDType = QInt4DType()
