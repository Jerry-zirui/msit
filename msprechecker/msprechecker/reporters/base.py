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

import shutil
import logging
from abc import ABC, abstractmethod

from ..utils import ErrorSeverity


class BaseReporter(ABC):
    COLOR_RESET = "\033[0m"
    COLOR_RED = "\033[91m"
    COLOR_GREEN = "\033[92m"
    COLOR_YELLOW = "\033[93m"
    COLOR_BLUE = "\033[94m"
    COLOR_CYAN = "\033[96m"

    def __init__(self, severity_level='low'):
        self.logger = self._init_logger()
        self.severity_level = ErrorSeverity(severity_level)

    @staticmethod
    def _init_logger():
        local_logger = logging.getLogger(__name__)
        local_logger.setLevel(logging.INFO)
        local_logger.propagate = False

        if not local_logger.handlers:
            stream_handler = logging.StreamHandler()
            formatter = logging.Formatter("%(message)s")
            stream_handler.setFormatter(formatter)
            local_logger.addHandler(stream_handler)
        return local_logger
    
    @staticmethod
    def _filter_by_severity(errors, severity_level):
        filtered_result = []
        for error in errors:
            error_severity = error.severity
            if severity_level > error_severity:
                continue
            filtered_result.append(error)
        
        return filtered_result

    @abstractmethod
    def report(self, errors_dict):
        pass

    def print_title(self, title: str, fillchar="="):
        cols, _ = shutil.get_terminal_size()
        self.logger.info(f" {title} ".center(cols, fillchar))
    
    def _print_all_passed(self):
        self.logger.error('\033[92mAll checks passed\033[0m')

    def _print_collect_error(self, errors):
        for error in errors:
            if self.severity_level > error.severity:
                continue

            self.print_title(error.context, '-')
            self.logger.info(
                "%s \033[91m%s\033[0m -- \033[94m%s\033[0m", error.severity, error.what, error.reason
            )
