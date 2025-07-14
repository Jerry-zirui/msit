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

from ..base import BaseChecker
from ...collectors import ConfigCollector
from ...utils import get_pkg_version


class ModelConfigChecker(BaseChecker):
    def __init__(self, *, collector=ConfigCollector, model_config_path: str):
        super().__init__(collector=collector(model_config_path, raw=True))

    @staticmethod
    def _create_expect_rule(type, value, reason="", severity="high"):
        return {
            "expected":
                {
                    "type": type,
                    "value": value
                },
            "reason": reason,
            "severtiy": severity
        }

    def get_rules(self):
        cur_transformers_version = get_pkg_version('transformers')

        return {
            "torch_dtype": self._create_expect_rule(
                type='eq',
                value='float16',
                reason='部分模型的算子可能不支持 bfloat16, 请确保当前模型算子支持 bfloat16',
                severity='low'
            ),
            'transformers_version': self._create_expect_rule(
                type='le',
                value=cur_transformers_version,
                reason=f'当前机器的 "transformers" 的版本（{cur_transformers_version}）如果小于配置文件要求版本，会导致服务启动失败',
                severity='high'
            )
        }
