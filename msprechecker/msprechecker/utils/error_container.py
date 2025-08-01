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

from enum import Enum
from dataclasses import dataclass


class ErrorSeverity(Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

    @property
    def symbol(self):
        return {
            ErrorSeverity.HIGH: "NOK",
            ErrorSeverity.MEDIUM: "WARNING",
            ErrorSeverity.LOW: "RECOMMEND"
        }[self]

    @property
    def color_code(self):
        return {
            ErrorSeverity.HIGH: "\033[91m",
            ErrorSeverity.MEDIUM: "\033[93m",
            ErrorSeverity.LOW: "\033[96m"
        }[self]

    def colored_symbol(self):
        return f"{self.color_code}[{self.symbol}]\033[0m"
    
    def __str__(self):
        return self.colored_symbol()
    
    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str):
            value = value.upper()
            for member in cls:
                if member.value == value:
                    return member
        raise ValueError(f"Invalid severity: {value}. Must be one of {list(ErrorSeverity)}")

    def __gt__(self, other):
        _order = {
            "LOW": 0,
            "MEDIUM": 1,
            "HIGH": 2
        }
        if isinstance(other, ErrorSeverity):
            return _order[self.value] > _order[other.value]

        if isinstance(other, str):
            return _order[self.value] > _order[other.upper()]
        return NotImplemented


@dataclass
class ErrorContainer:
    reason: str
    severity: str

    def __post_init__(self):
        if isinstance(self.severity, str):
            self.severity = ErrorSeverity(self.severity)


class CheckErrorContainer(ErrorContainer):
    path: str
    actual: str
    expected: str


@dataclass
class CheckConfigErrorContainer(ErrorContainer):
    lineno: int
    path: str
    start_col: int
    end_col: int


@dataclass
class ErrorContext:
    filename: str
    function: str
    lineno: int

    def __str__(self):
        return f"{self.filename}({self.lineno}){self.function}()"


@dataclass
class CollectErrorContainer(ErrorContainer):
    context: ErrorContext
    what: str
    reason: str
    severity: str

    def __post_init__(self):
        if isinstance(self.severity, str):
            self.severity = ErrorSeverity(self.severity)


@dataclass
class CollectResult:
    data: dict  
    errors: list

