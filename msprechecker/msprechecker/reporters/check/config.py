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

import bisect

from ..base import BaseReporter
from ...utils import CollectErrorContainer, CheckErrorContainer


class ConfigReporter(BaseReporter):
    @staticmethod
    def _prepare_error_locations(lines, structure):
        max_line = len(lines) - 1
        forward_list = [[] for _ in range(max_line + 1)]

        stack = []
        for l in range(max_line + 1):
            if l in structure:
                depth = structure[l]
                if not stack or depth > structure[stack[-1]]:
                    stack.append(l)
                elif depth < structure[stack[-1]]:
                    stack.pop()
                forward_list[l] = stack.copy()

        prev = []
        for i, l in enumerate(forward_list):
            if not l:
                forward_list[i] = prev
            else:
                prev = l

        return forward_list

    @staticmethod
    def _map_errors_to_lines(forward_list, key_map, errors):
        shown = set()
        sorted_map = sorted(key_map)
        lineno_to_error = {}

        count = 1
        for error in errors:
            path = error.path
            if path in key_map:
                lineno, start_col, end_col = key_map[path]
                shown.add(lineno)
                shown.update(forward_list[lineno])
            else:
                path_pos = bisect.bisect_left(sorted_map, path)
                nearest_path = sorted_map[path_pos - 1] if path_pos > 0 else sorted_map[0]
                lineno, start_col, end_col = key_map[nearest_path]
                shown.update(forward_list[lineno])
                lineno += count / len(errors)
                shown.add(lineno)
                count += 1

            lineno_to_error[lineno] = {
                'path': path.split('.')[-1],
                'actual': error.actual,
                'expected': error.expected,
                'reason': error.reason,
                'severity': error.severity,
                'start_col': start_col,
                'end_col': end_col
            }
        
        return shown, lineno_to_error

    def report(self, errors_dict):
        self.print_title('config check report'.upper())

        if not errors_dict:
            self.logger.error('\033[92mAll checks passed\033[0m')
            return

        for config_type, (errors, traverser) in errors_dict.items():
            self.print_title(f'{config_type}'.upper(), '*')

            if not errors:
                self.logger.error('\033[92mAll checks passed\033[0m')
                continue

            if isinstance(errors[0], CheckErrorContainer):
                self._print_check_error(errors, traverser)
            elif isinstance(errors[0], CollectErrorContainer):
                self._print_collect_error(errors)
            else:
                raise TypeError(f"Expected 'errors' to be List of CheckErrorContainer or CollectErrorContainer. Got List of {type(errors[0]).__name__} instead")


    def _print_check_error(self, check_errors, traverser):
        check_errors = self._filter_by_severity(check_errors, self.severity_level)
        if not check_errors:
            self.logger.error(f'{self.COLOR_GREEN}All checks passed for current severity: {self.severity_level} {self.COLOR_RESET}')
            return
        
        forward_list = self._prepare_error_locations(traverser.lines, traverser.structure)
        shown, lineno_to_error = self._map_errors_to_lines(forward_list, traverser.key_map, check_errors)

        for lineno in sorted(shown):
            if lineno in lineno_to_error:
                error_info = lineno_to_error[lineno]
                path = error_info['path']
                actual = error_info['actual']
                reason = error_info['reason']
                severity = error_info['severity']
                start_col = error_info['start_col']
                end_col = error_info['end_col']

                if isinstance(lineno, float):
                    self.logger.error(f'{self.COLOR_CYAN}?:{self.COLOR_RESET} {" " * (start_col + 1)} "{path}": {actual} {severity} <--- {reason}')
                else:
                    print(f"{lineno + 1}: {traverser.lines[lineno]} {severity} <--- {reason}")

                marker = ' ' * (start_col + 1) + self.COLOR_RED + '^' * (end_col - start_col) + self.COLOR_RESET
                self.logger.error(f"     {marker}")
            else:
                self.logger.error(f"{lineno + 1}: {traverser.lines[lineno]}")
