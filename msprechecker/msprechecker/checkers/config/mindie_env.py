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

from ..base import ConfigRuleChecker
from ...collectors import ConfigCollector


class MindIEEnvChecker(ConfigRuleChecker):
    def __init__(self, collector=None, custom_rule_path=None, mindie_env_path: str = None):
        collector = ConfigCollector(mindie_env_path)
        super().__init__(collector, custom_rule_path)

    def _get_rules(self):
        return self.rule_manager.get_rules('mindie_env')
