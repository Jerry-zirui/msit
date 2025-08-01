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

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..utils import ErrorSeverity


@dataclass
class CollectResult:
    data: dict  
    errors: list


@dataclass
class ErrorContext:
    filename: str
    function: str
    lineno: int

    def __str__(self):
        return f"{self.filename}({self.lineno}){self.function}()"


@dataclass
class CollectErrorContainer:
    context: ErrorContext
    what: str
    reason: str
    severity = ErrorSeverity.MEDIUM


class BaseCollector(ABC):
    def __init__(self):
        self.collect_errors: CollectErrorContainer = []
    
    @staticmethod
    def create_collect_result(data, errors):
        return CollectResult(data, errors)

    def add_collect_error(self, filename: str, function: str, lineno: int, what: str, reason: str):
        context = ErrorContext(filename, function, lineno)

        collect_error = CollectErrorContainer(
            context=context,
            what=what,
            reason=reason
        )
        self.collect_errors.append(collect_error)
    
    @abstractmethod
    def _collect_data(self) -> dict:
        pass

    def collect(self) -> CollectResult:
        data = self._collect_data()
        return CollectResult(data, self.collect_errors)
