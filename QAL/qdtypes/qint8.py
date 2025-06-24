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

import torch

from QAL.qbase import QDType, QTensor


class QInt8DType(QDType):
    name = "qint8"
    bit_width = 8


class QInt8Tensor(QTensor):
    """
    8-bit量化中间表示，用于存储8-bit量化结果，使用8-bit tensor存储8-bit数值。
    """
    q_dtype: QDType = QInt8DType()
    torch_dtype: torch.dtype = torch.int8
    value: torch.Tensor
