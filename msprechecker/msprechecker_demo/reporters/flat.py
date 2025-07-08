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

from .base import BaseReporter


class FlatReporter(BaseReporter):
    SECTION_TO_TITLE = {
        "env": "Environment Diff Report",
        "sys": "System Diff Report",
        'ascend': 'Ascend Diff Report'
    }

    def report(self, data, section_name):
        if section_name not in self.SECTION_TO_TITLE:
            raise ValueError(
                f"'section_name' expected to be {set(self.SECTION_TO_TITLE)}. "
                f"Got {section_name} instead."
            )
        
        self.print_title(self.SECTION_TO_TITLE[section_name])

        section_data = data.get(section_name, {})
        if not section_data:
            self.logger.error("There is no difference found.")
            return

        indent = " " * 2
        for k, diff in section_data.items():
            self.logger.error(f"-- {k}")
            for path, val in diff.items():
                self.logger.error(f"{indent} - {path}: {val}")

    def report_check(self, data, section_name):
        # if section_name not in self.SECTION_TO_TITLE:
        #     raise ValueError(
        #         f"'section_name' expected to be {set(self.SECTION_TO_TITLE)}. "
        #         f"Got {section_name} instead."
        #     )
        
        # self.print_title(self.SECTION_TO_TITLE[section_name])
        self.print_title(section_name, '-')

        section_data = data#.get(section_name, {})
        if not section_data:
            self.logger.error("There is no difference found.")
            return

        for error in section_data:
            self.logger.error(f"\033[96m-- {error.path} \033[0m{error.severity}")
            self.logger.error(
                f"    - \033[1;91m{error.actual}\033[0m "
                f"\033[1;97m->\033[0m "
                f"\033[1;92m{error.expected}\033[0m "
                f"\033[38;5;247m<-- {error.reason}\033[0m"
            )
