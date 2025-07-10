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
from msmodelslim.core.QAL import QDType
from msmodelslim.core.QAL.qbase import QScheme, QScope

int8_per_token_asym_minmax = QScheme(scope=QScope.PER_TOKEN, dtype=QDType.INT8, symmetric=False, method="minmax")
int8_per_token_sym_minmax = QScheme(scope=QScope.PER_TOKEN, dtype=QDType.INT8, symmetric=False, method="minmax")
int8_per_tensor_asym_minmax = QScheme(scope=QScope.PER_TENSOR, dtype=QDType.INT8, symmetric=False, method="minmax")
int8_per_tensor_sym_minmax = QScheme(scope=QScope.PER_TENSOR, dtype=QDType.INT8, symmetric=True, method="minmax")
int8_per_channel_sym_minmax = QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT8, symmetric=True, method="minmax")
int8_per_channel_sym_hqq = QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT8, symmetric=True, method="hqq")
int8_per_group_sym_minmax = QScheme(scope=QScope.PER_GROUP, dtype=QDType.INT8, symmetric=True, method="minmax")
int8_per_group_sym_hqq = QScheme(scope=QScope.PER_GROUP, dtype=QDType.INT8, symmetric=True, method="hqq")
int4_two_stage_qserve = QScheme(scope=QScope.PER_GROUP, dtype=QDType.INT4, symmetric=True, method="qserve")

int4_per_group_sym_minmax = QScheme(scope=QScope.PER_GROUP, dtype=QDType.INT4, symmetric=True, method="minmax")
int4_per_group_sym_hqq = QScheme(scope=QScope.PER_GROUP, dtype=QDType.INT4, symmetric=True, method="hqq")
int4_per_channel_sym_minmax = QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT4, symmetric=True, method="minmax")
int4_per_channel_sym_hqq = QScheme(scope=QScope.PER_CHANNEL, dtype=QDType.INT4, symmetric=True, method="hqq")
