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

from pathlib import Path

from msit.utils.io import load_json
from msit.common.exceptions import MsitException
from msit.common.constants import DumpConst, MsgConst


class BaseConfig:
    def __init__(self, config_path):
        self.is_cmd = False
        self.config_path = config_path
        if not self.config_path:
            self.config_path = Path(__file__).resolve().parent.parent / DumpConst.CONFIG_JSON
        self.config = load_json(self.config_path)
        self.task_config = {}


class Dict2Class:
    def __init__(self, data: dict):
        if data.get(DumpConst.TASK) in data:
            data_pop = data.pop(data.get(DumpConst.TASK))
            for key, value in data_pop.items():
                setattr(self, key, value)
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Dict2Class(value))
            else:
                setattr(self, key, value)

    def __getattr__(self, item):
        raise MsitException(MsgConst.ATTRIBUTE_ERROR, f'"Config" object has no attribute "{item}".')
