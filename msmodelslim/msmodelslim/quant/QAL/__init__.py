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
Quantization Algorithm Library，简写为QAL，是基于KIA代码的一种应用封装。

QAL首先定义了基础的数值量化器，如int8、int4、fp8_e4m3、fp8_e5m2等。

QAL提供面向对象的各种量化算法，包括面向Tensor量化的HQQ、GPTQ等算法，以及基于Subgraph的各种各类异常值抑制算法。

"""