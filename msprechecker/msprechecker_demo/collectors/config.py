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


class ConfigCollector(BaseCollector):
    def __init__(self, config: Config):
        self.config = config

    @staticmethod
    def _load_data(config_path):
        structure = {}
        total_lines = []
        depth = 0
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

    def collect(self):
        ret = {}
        lineno_to_depth = {}
        for item in {'user_config', 'mindie_env', 'mies_config', 'model_config', 'rank_table'}:
            try:
                total_lines, structure = self._load_data(getattr(self.config, item))
            except Exception:
                total_lines = "{}"
                structure = {}

            ret[item] = "\n".join(total_lines)
            lineno_to_depth[item] = structure

        return ret, lineno_to_depth
