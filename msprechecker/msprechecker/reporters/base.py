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

from ..utils import CollectErrorContainer


class BaseReporter(ABC):
    def __init__(self):
        self.logger = self._init_logger()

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

    @abstractmethod
    def report(self, data):
        pass

    def _print_collect_error(self, errors):
        for error in errors:
            self.print_title(error.context, '-')
            self.logger.error("%s \033[91m%s\033[0m -- \033[94m%s\033[0m", error.severity, error.what, error.reason)
    
    def print_title(self, title: str, fillchar="="):
        cols, _ = shutil.get_terminal_size()
        self.logger.error(f" {title} ".center(cols, fillchar))
