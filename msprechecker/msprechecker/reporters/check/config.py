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


class ConfigReporter(BaseReporter):
    def report(self, error_handler):
        self.print_title('config check report'.upper())

        if error_handler.empty():
            self._print_all_passed()
            return 0

        for error in error_handler:
            self.print_title(f'{config_type}'.upper(), '*')

            if not errors:
                self._print_all_passed()
                continue

            self._dispatch_error(errors)

    def _dispatch_error(self, errors):
        first_error = errors[0]
        if isinstance(first_error, CheckConfigErrorContainer):
            self._print_check_error(errors)
        elif isinstance(first_error, CollectErrorContainer):
            self._print_collect_error(errors)
        else:
            raise TypeError(
                f"Expected 'errors' to be List of CheckConfigErrorContainer or CollectErrorContainer. "
                f"Got List of {type(first_error).__name__} instead"
            )

    def _print_check_error(self, check_errors):
        filtered_errors = self._filter_by_severity(check_errors, self.severity_level)
        if not filtered_errors:
            self.logger.error(
                f'{self.COLOR_GREEN}All checks passed for current severity: {self.severity_level} {self.COLOR_RESET}'
            )
            return
        
        errors = sorted(filtered_errors, key=lambda e: e.lineno)
        max_lineno = max(
            len(str(e.lineno + 1))
            for e in filtered_errors
            if isinstance(e.lineno, int)
        )

        for error in errors:
            lineno = error.lineno + 1
            line = error.line
            start_col = error.start_col
            severity = error.severity
            reason = error.reason

            if start_col < 0:
                self.logger.error(f"{lineno:>{max_lineno}}: {line}")
                continue

            if isinstance(lineno, float):
                lineno = "?"
                line = " " * start_col + line
            self.logger.error(f"{lineno:>{max_lineno}}: {line} {severity} <--- {reason}")
            indent = max_lineno + 2 + start_col + 1
            width = len(line)
            self.logger.error(f"{' ' * indent}{'^' * width}")

