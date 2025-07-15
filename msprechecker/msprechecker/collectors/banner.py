# -*- coding: utf-8 -*-
# Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import platform

from .base import BaseCollector
from .ascend import AscendCollector
from .sys import LscpuCollector
from ..utils import get_pkg_version, get_npu_type


class BannerCollector(BaseCollector):
    def get_platform_info(self):
        return {
            'system': platform.system(),
            'node': platform.node(),
            'release': platform.release(),
            'processor': platform.processor()
        }

    def get_python_info(self):
        return {
            'python': platform.python_version(),
            'torch': get_pkg_version('torch'),
            'torch-npu': get_pkg_version('torch_npu'),
            'transformers': get_pkg_version('transformers')
        }
    
    def get_cpu_info(self):
        ret = LscpuCollector().collect()
        ret['cpu_count'] = os.cpu_count()
        return ret

    def get_npu_info(self):
        return dict(
            zip(
                ('npu_type', 'npu_count'),
                get_npu_type()
            )
        )
    
    def get_ascend_info(self):
        return AscendCollector().collect()

    def collect(self):
        return {
            'platform': self.get_platform_info(),
            'python': self.get_python_info(),
            'cpu': self.get_cpu_info(),
            'npu': self.get_npu_info(),
            'ascend': self.get_ascend_info()
        }
