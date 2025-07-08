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

from ..qbase import QStorage, QDType


class QInt8Storage(QStorage):
    """
    8-bit int8 在基于QAL的量化系统中的存储表示。
    
    dtype代表了所存储的数据类型
    value代表了存储数据的torch.Tensor
    value_dtype代表了存储数据的torch.dtype
    
    该类的定义表明，int8的张量，在基于QAL的量化系统中，存储为int8的torch.Tensor，其dtype为torch.int8。
    
    """
    dtype: QDType = QDType.INT8
    value: torch.Tensor
    value_dtype: torch.dtype = torch.int8


class QInt4Storage(QStorage):
    """
    4-bit int4 在基于QAL的量化系统中的存储表示。
    
    dtype代表了所存储的数据类型
    value代表了存储数据的torch.Tensor
    value_dtype代表了存储数据的torch.dtype
    
    该类的定义表明，int4的张量，在基于QAL的量化系统中，存储为int8的torch.Tensor，其dtype为torch.int8。
    """
    dtype: QDType = QDType.INT4
    value: torch.Tensor
    value_dtype: torch.dtype = torch.int8
