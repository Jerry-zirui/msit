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

from msguard.security import open_s

from .base import BaseCollector


class AscendCollector(BaseCollector):
    ASCEND_DRIVER_VERSION_FILE = '/usr/local/Ascend/driver/version.info'

    ASCEND_TOOLKIT_HOME_ENV = "ASCEND_TOOLKIT_HOME"
    ASCEND_TOOLKIT_DEFAULT_HOME = '/usr/local/Ascend/ascend-toolkit/latest/'
    ASCEND_TOOLKIT_HOME = os.getenv(ASCEND_TOOLKIT_HOME_ENV) or ASCEND_TOOLKIT_DEFAULT_HOME
    ASCEND_TOOLKIT_VERSION_FILE = os.path.join(ASCEND_TOOLKIT_HOME, "compiler", "version.info")

    ATB_HOME_PATH_ENV = "ATB_HOME_PATH"
    ATB_DEFAULT_HOME = '/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_0'
    ATB_HOME = os.getenv(ATB_HOME_PATH_ENV) or ATB_DEFAULT_HOME
    ATB_VERSION_FILE = os.path.join(ATB_HOME, "..", "..", "version.info")

    ATB_SPEED_HOME_ENV = "ATB_SPEED_HOME_PATH"
    ATB_SPEED_DEFAULT_HOME = '/usr/local/Ascend/atb-models'
    ATB_SPEED_HOME = os.getenv(ATB_SPEED_HOME_ENV) or ATB_SPEED_DEFAULT_HOME
    ATB_SPEED_VERSION_FILE = os.path.join(ATB_SPEED_HOME, "version.info")

    MINDIE_LLM_HOME_ENV = "MINDIE_LLM_HOME_PATH"
    MINDIE_LLM_DEFAULT_HOME = '/usr/local/Ascend/mindie/latest/mindie-llm'
    MINDIE_LLM_HOME = os.getenv(MINDIE_LLM_HOME_ENV) or MINDIE_LLM_DEFAULT_HOME
    MINDIE_VERSION_FILE = os.path.join(MINDIE_LLM_HOME, "..", "version.info")

    @classmethod
    def _collect_driver(cls):
        version_str = None
        try:
            with open_s(cls.ASCEND_DRIVER_VERSION_FILE) as f:
                for line in f:
                    if line.startswith('Version='):
                        version_str = line.split('=', 1)[1].strip()
                        break
        except Exception:
            version_str = ""

        return {"version": version_str}
    
    @classmethod
    def _collect_toolkit(cls):
        version_str = None
        timestamp = None

        try:
            with open_s(cls.ASCEND_TOOLKIT_VERSION_FILE) as f:
                for line in f:
                    if line.startswith('version_dir='):
                        version_str = line.split('=', 1)[1].strip()
                    elif line.startswith('timestamp='):
                        timestamp = line.split('=', 1)[1].strip()
        except Exception:
            version_str = ""
            timestamp = ""

        return {"version": version_str, "timestamp": timestamp}

    @classmethod
    def _collect_atb(cls):
        version_str = None
        commit_id = None

        try:
            with open_s(cls.ATB_VERSION_FILE) as f:
                for line in f:
                    if "version" in line.lower():
                        version_str = line.split(':', 1)[1].strip()
                    elif "commit id" in line.lower():
                        commit_id = line.split(':', 1)[1].strip()
        except Exception:
            version_str = ""
            commit_id = ""

        return {"version": version_str, "commit_id": commit_id}

    @classmethod
    def _collect_atb_speed(cls):
        version_str = None
        commit_id = None
        timestamp = None

        try:
            with open_s(cls.ATB_SPEED_VERSION_FILE) as f:
                for line in f:
                    if "version" in line.lower():
                        version_str = line.split(':', 1)[1].strip()
                    elif "commit id" in line.lower():
                        commit_id = line.split(':', 1)[1].strip()
                    elif "time" in line.lower():
                        timestamp = line.split(':', 1)[1].strip()
        except Exception:
            version_str = ""
            commit_id = ""
            timestamp = ""

        return {"version": version_str, "commit_id": commit_id, "timestamp": timestamp}
    
    @classmethod
    def _collect_mindie(cls):
        version_str = None
        try:
            with open_s(cls.MINDIE_VERSION_FILE) as f:
                for line in f:
                    if line.startswith("mindie"):
                        version_str = line.split(':', 1)[1].strip()
                        break
        except Exception:
            version_str = ""

        return {"version": version_str}

    def collect(self):
        ret = {}

        ret['driver'] = self._collect_driver()
        ret['toolkit'] = self._collect_toolkit()
        ret['atb'] = self._collect_atb()
        ret['mindie'] = self._collect_mindie()
        ret['atb_speed'] = self._collect_atb_speed()

        return ret
