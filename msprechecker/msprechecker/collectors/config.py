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
    def _load_json(config_path):
        data = None
        try:
            with open_s(config_path) as f:
                data = json.load(f)
        except Exception:
            data = {}

        return data
        
    def collect(self):
        ret = {}
        ret['user_config'] = self._load_json(self.config.user_config)
        ret['mindie_env'] = self._load_json(self.config.mindie_env)
        ret['mies_config'] = self._load_json(self.config.mies_config)
        ret['model_config'] = self._load_json(self.config.model_config)
        ret['rank_table'] = self._load_json(self.config.rank_table)
        return ret
