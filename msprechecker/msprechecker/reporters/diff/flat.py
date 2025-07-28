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

from ..base import BaseReporter


class FlatReporter(BaseReporter):
    def report(self, diff):
        for k, v in diff.items():
            self.print_title(f"{k} diff report".upper())

            if not v:
                self.logger.error('\033[92mThere is no difference found.\033[0m')
                continue
            
            indent = " " * 2
            for k, diff in v.items():
                self.logger.error(f"-- {k}")
                for path, val in diff.items():
                    self.logger.error(f"{indent} - {path}: {val}")
