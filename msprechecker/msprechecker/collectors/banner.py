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
from abc import ABC, abstractmethod

from .base import BaseCollector
from .ascend import AscendCollector
from .sys import LscpuCollector
from ..utils import get_pkg_version, get_npu_type, get_npu_count


PYTHON_INFO_PACKAGES = ['msprechecker', 'torch', 'torch_npu', 'transformers']


class InfoSection(ABC):
    @abstractmethod
    def get_info(self):
        pass


class PlatformInfoSection(InfoSection):
    def get_info(self):
        return f"Platform: {platform.platform()}"


class PythonInfoSection(InfoSection):
    def __init__(self, packages):
        self.packages = packages

    def get_info(self):
        python_info = f"Python {platform.python_version()}"
        for package in self.packages:
            package_ver = get_pkg_version(package)
            if package_ver:
                python_info += f", {package}-{package_ver}"
            else:
                python_info += f", {package} [not installed]"
        return python_info


class CpuInfoSection(InfoSection):
    def get_info(self):
        ret = LscpuCollector().collect()
        model_name = ret.get('model_name') or 'Unknown Type'
        return f"CPU: {model_name} ({os.cpu_count()} cores)"


class NpuInfoSection(InfoSection):
    def get_info(self):
        npu_type, npu_device_nums = get_npu_type()
        npu_type = npu_type or "Unknown Type"
        npu_device_nums = npu_device_nums or 0
        npu_count = get_npu_count()
        return f"NPU: {npu_type} ({npu_device_nums} devices {npu_count} chips)"


class AscendInfoSection(InfoSection):
    def get_info(self):
        ret = AscendCollector().collect()
        if not ret:
            return "Ascend: not found"

        prefix = "Ascend: "
        indent = " " * len(prefix)

        items = list(ret.items())
        first_comp, first_info = items[0]
        lines = [f"{prefix}{first_comp}: {self._format_version(first_info)}"]

        for comp, info in items[1:]:
            lines.append(f"{indent}{comp}: {self._format_version(info)}")

        return "\n".join(lines)

    def _format_version(self, info):
        comp_ver = info.get('version', "not found")
        timestamp = info.get('timestamp')
        if timestamp:
            comp_ver += f" ({timestamp})"
        commit_id = info.get('commit')
        if commit_id:
            comp_ver += f" -- {commit_id}"
        return comp_ver


class BannerCollector(BaseCollector):
    def __init__(self):
        self.sections = [
            PlatformInfoSection(),
            PythonInfoSection(PYTHON_INFO_PACKAGES),
            CpuInfoSection(),
            NpuInfoSection(),
            AscendInfoSection()
        ]
        super().__init__()

    def collect(self):
        return [section.get_info() for section in self.sections]
