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

from ..utils import ErrorHandler, CollectErrorHandler, ConfigErrorHandler, CheckErrorHandler, singleton

    # COLOR_RESET = "\033[0m"
    # COLOR_RED = "\033[91m"
    # COLOR_GREEN = "\033[92m"
    # COLOR_YELLOW = "\033[93m"
    # COLOR_BLUE = "\033[94m"
    # COLOR_CYAN = "\033[96m"

    # def __init__(self):
    #     self.logger = self._init_logger()

    # @staticmethod
    # def _init_logger():
    #     local_logger = logging.getLogger(__name__)
    #     local_logger.setLevel(logging.INFO)
    #     local_logger.propagate = False

    #     if not local_logger.handlers:
    #         stream_handler = logging.StreamHandler()
    #         formatter = logging.Formatter("%(message)s")
    #         stream_handler.setFormatter(formatter)
    #         local_logger.addHandler(stream_handler)
    #     return local_logger

    # def report(error_handler: ErrorHandler) -> None:
    #     if isinstance(error_handler, CollectErrorHandler):
    #         CollectReporter().report(error_handler)
    #     elif isinstance(error_handler, CheckErrorHandler):
    #         CheckReporter().report(error_handler)
    #     elif isinstance(error_handler, ConfigErrorHandler):
    #         ConfigErrorHandler().report(error_handler)
    #     else:
    #         raise TypeError

    # def _print_title(self, title: str, fillchar="="):
    #     cols, _ = shutil.get_terminal_size()
    #     self.logger.info(f" {title} ".center(cols, fillchar))
    
    # def _print_all_passed(self):
    #     self.logger.error('\033[92mAll checks passed\033[0m')

    # def _print_collect_error(self, errors):
    #     for error in errors:
    #         if self.severity_level > error.severity:
    #             continue

    #         self._print_title(error.context, '-')
    #         self.logger.info(
    #             "%s \033[91m%s\033[0m -- \033[94m%s\033[0m", error.severity, error.what, error.reason
    #         )


from abc import ABC, abstractmethod


class ErrorDisplayStrategy(ABC):
    COLOR_RESET = "\033[0m"
    COLOR_GRAY = "\033[38;5;247m"
    COLOR_RED = "\033[91m"
    COLOR_GREEN = "\033[92m"
    COLOR_YELLOW = "\033[93m"
    COLOR_BLUE = "\033[94m"
    COLOR_CYAN = "\033[96m"
    COLOR_MAGENTA = "\033[95m"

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
    
    def _print_title(self, title: str, fillchar="="):
        cols, _ = shutil.get_terminal_size()
        self.logger.info(f" {title} ".center(cols, fillchar))


    @abstractmethod
    def display(self, error_handler: ErrorHandler):
        pass


class CollectErrorDisplay(ErrorDisplayStrategy):
    def display(self, error_handler):
        title = f"{error_handler.type} collect report".upper()
        self._print_title(title)
        for error in error_handler:
            self._print_title(f"{error.filename}({error.lineno}){error.function}()")
            self.logger.info(
                f"%s {self.COLOR_YELLOW}%s. Details are below:{self.COLOR_RESET}\n%s",
                error.severity,
                error.what,
                error.reason
            )


class CheckErrorDisplay(ErrorDisplayStrategy):
    def display(self, error_handler):
        title = f"{error_handler.type} check report".upper()
        self._print_title(title)
        for error in error_handler:
            self.logger.error(f"\033[96m-- {error.path}\033[0m {error.severity}")
            self.logger.error(
                f"    - \033[1;91m{error.actual}\033[0m "
                f"\033[1;97m->\033[0m "
                f"\033[1;92m{error.expected}\033[0m "
                f"\033[38;5;247m<-- {error.reason}\033[0m"
            )


class ConfigErrorDisplay(ErrorDisplayStrategy):
    def display(self, error_handler):
        lineno_mapping = dict()
        max_lineno = 0

        title = f"{error_handler.type} check report".upper()
        self._print_title(title)

        for error in error_handler:
            lineno_mapping.update(error.context_lines)
            lineno_mapping[error.lineno] = error

            if isinstance(error.lineno, int):
                max_lineno = max(max_lineno, len(str(error.lineno)))

        for lineno in sorted(lineno_mapping):
            value = lineno_mapping[lineno]
            if isinstance(value, str): 
                self.logger.error(f"{self.COLOR_GRAY}{lineno:>{max_lineno}}: %s{self.COLOR_RESET}", value)
                continue

            path = value.path
            expected = value.expected
            start_col = value.start_col
            severity = value.severity
            reason = value.reason

            if isinstance(lineno, float):
                lineno = "?"

            line = " " * start_col + f'{self.COLOR_RESET}"{path}": {value.actual}{self.COLOR_RESET}'
            self.logger.error(f"{self.COLOR_RED}{lineno:>{max_lineno}}:{self.COLOR_RESET} {line} {severity}")
            indent = max_lineno + 2 + start_col + 1
            width = len(path)
            self.logger.error(f"{' ' * indent}{self.COLOR_RED}{'^' * width}{self.COLOR_RESET}")
            guess = ' ' * (max_lineno + 2 + start_col) + f'{self.COLOR_MAGENTA}"{path}": {expected}{self.COLOR_RESET} <--- {reason}'
            self.logger.error("%s", guess)


@singleton
class ErrorDisplayStrategyFactory:
    _strategy_map = {
        CollectErrorHandler: CollectErrorDisplay,
        CheckErrorHandler: CheckErrorDisplay,
        ConfigErrorHandler: ConfigErrorDisplay
    }

    @classmethod
    def get_strategy(cls, error_handler: ErrorHandler) -> ErrorDisplayStrategy:
        for handler_type, strategy in cls._strategy_map.items():
            if isinstance(error_handler, handler_type):
                return strategy()
        raise TypeError
    
    @classmethod
    def register_strategy(cls, error_type, strategy: ErrorDisplayStrategy):
        cls._strategy_map[error_type] = strategy


@singleton
class Reporter:
    def __init__(self):
        self._factory = ErrorDisplayStrategyFactory()
    
    def report(self, error_handler):
        display_strategy = self._factory.get_strategy(error_handler)
        display_strategy.display(error_handler)
