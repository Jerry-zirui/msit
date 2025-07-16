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
from ..utils import CollectErrorContainer, CheckErrorContainer


class DefaultReporter(BaseReporter):
    def _print_check_error(self, errors):
        for error in errors:
            self.logger.error(f"\033[96m-- {error.path}\033[0m {error.severity}")
            self.logger.error(
                f"    - \033[1;91m{error.actual}\033[0m "
                f"\033[1;97m->\033[0m "
                f"\033[1;92m{error.expected}\033[0m "
                f"\033[38;5;247m<-- {error.reason}\033[0m"
            )

    def report(self, errors_dict):
        for check_type, errors in errors_dict.items():
            self.print_title(f"{check_type} check report".upper(), '=')

            if not errors:
                self.logger.error('\033[92mAll checks passed\033[0m')
                continue

            if isinstance(errors[0], CheckErrorContainer):
                self._print_check_error(errors)
            elif isinstance(errors[0], CollectErrorContainer):
                self._print_collect_error(errors)
            else:
                raise TypeError(f"Expected 'errors' to be List of CheckErrorContainer or CollectErrorContainer. Got List of {type(errors[0]).__name__} instead")
