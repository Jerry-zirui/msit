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

import json

from msguard.security import open_s

from .base import BaseCollector
from ..utils import Config


class RankTableCollector(BaseCollector):
    def __init__(self, config: Config, raw=False):
        self.rank_table_path = config.rank_table
        self.raw = raw

    @staticmethod
    def _load_data(config_path):
        total_lines = []
        structure = {}

        if not config_path:
            return total_lines, structure

        depth = 0
        try:
            with open_s(config_path, 'r', encoding='utf-8') as f:
                for lineno, line in enumerate(f):
                    line = line.rstrip('\n')
                    total_lines.append(line)

                    if not line.strip():
                        continue

                    prev_depth = depth
                    for ch in line:
                        if ch in '{[':
                            depth += 1
                        elif ch in '}]':
                            depth -= 1

                    if prev_depth != depth:
                        structure[lineno] = depth
            return total_lines, structure
        except Exception:
            return total_lines, structure
    
    @staticmethod
    def _load_json(config_path):
        if not config_path:
            return {}

        try:
            with open_s(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}

    def collect(self):
        total_lines = []
        structure = {}
    
        if self.raw:
            total_lines, structure = self._load_data(self.rank_table_path)
            return (total_lines, structure)
        else:
            return self._load_json(self.rank_table_path)


class ConfigCollector(BaseCollector):
    def __init__(self, config: Config, raw=False):
        self.config = config
        self.raw = raw

    @staticmethod
    def _load_data(config_path):
        total_lines = []
        structure = {}

        if not config_path:
            return total_lines, structure

        depth = 0
        try:
            with open_s(config_path, 'r', encoding='utf-8') as f:
                for lineno, line in enumerate(f):
                    line = line.rstrip('\n')
                    total_lines.append(line)

                    if not line.strip():
                        continue

                    prev_depth = depth
                    for ch in line:
                        if ch in '{[':
                            depth += 1
                        elif ch in '}]':
                            depth -= 1

                    if prev_depth != depth:
                        structure[lineno] = depth
            return total_lines, structure
        except Exception:
            return total_lines, structure
    
    @staticmethod
    def _load_json(config_path):
        if not config_path:
            return {}

        try:
            with open_s(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}

    def collect(self):
        ret = {}

        for item in {'user_config', 'mindie_env', 'mies_config', 'model_config', 'rank_table'}:
            if self.raw:
                total_lines, structure = self._load_data(getattr(self.config, item))
                ret[item] = (total_lines, structure)
            else:
                ret[item] = self._load_json(getattr(self.config, item))

        return ret
