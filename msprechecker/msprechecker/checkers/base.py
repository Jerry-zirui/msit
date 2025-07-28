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

from collections import deque
from abc import ABC, abstractmethod

from ..validators import get_validator
from ..traversers import get_traverser
from ..utils import CheckErrorContainer, ExpandError, MacroExpander, Compiler, ErrorSeverity


class BaseChecker(ABC):
    def __init__(self):
        self.check_errors = []

    @abstractmethod
    def check(self):
        pass


class BaseDictChecker(BaseChecker):
    def __init__(self):
        super().__init__()
        collector = getattr(self, '_collector', None)
        if collector is None:
            raise NotImplementedError("Must implement 'self.collector'")
        data = collector.collect()
        self.collect_errors = self._collector.errors
        self._traverser = get_traverser(data) if not self.collect_errors else None
        self.rules = self.get_rules()

    @property
    def collector(self):
        return self._collector

    @property
    def traverser(self):
        return self._traverser

    @abstractmethod
    def get_rules(self):
        pass

    def check(self):
        if self.collect_errors:
            return self.collect_errors

        self._validate_node()
        return self.check_errors

    def _validate_node(self):
        queue = deque()
        queue.append((self.rules, ""))

        while queue:
            node, path = queue.popleft()

            if isinstance(node, dict) and 'expected' in node:
                self._validate_expected(node, path)
            elif isinstance(node, dict):
                self._validate_dict(node, path, queue)
            elif isinstance(node, list):
                self._validate_list(node, path, queue)

    def _validate_expected(self, node: dict, path: str):
        expect = node['expected']
        actual = self.traverser.visited_path.get(path)
        expected_value = expect['value']

        try:
            expanded_value = MacroExpander.expand(expected_value, path, self.traverser.visited_path)
        except ExpandError as e:
            self._add_error(
                path=path,
                actual=actual,
                expected=expected_value,
                reason=str(e),
                severity=ErrorSeverity.HIGH
            )
            return

        validator = get_validator(expect['type'])
        evaluated_value = Compiler.compile(expanded_value)
        reason = node.get('reason', 'No reason provided')
        severity = node.get('severity', ErrorSeverity.HIGH)

        if not validator.validate(actual, evaluated_value):
            self._add_error(
                path=path,
                expected=evaluated_value,
                actual=actual,
                reason=reason,
                severity=severity
            )

    def _validate_dict(self, node: dict, path: str, queue: deque):
        for k, v in node.items():
            new_path = k if not path else f"{path}.{k}"
            if new_path not in self.traverser.visited_path:
                expected = v.get('expected', {})
                expected_type = expected.get('type', "")
                expected_value = expected.get('value', "")
                # If type is 'eq' and value is None, we expect the key to be missing, so skip error
                if not (expected_type == 'eq' and expected_value is None):
                    self._add_missing_error(v, new_path)
                continue
            queue.append((v, new_path))

    def _validate_list(self, node: list, path: str, queue: deque):
        for i, v in enumerate(node):
            new_path = f"[{i}]" if not path else f"{path}[{i}]"
            if new_path not in self.traverser.visited_path:
                expected = v.get('expected', {})
                expected_type = expected.get('type', "")
                expected_value = expected.get('value', "")
                # If type is 'eq' and value is None, we expect the key to be missing, so skip error
                if not (expected_type == 'eq' and expected_value is None):
                    self._add_missing_error(v, new_path)
                continue
            queue.append((v, new_path))

    def _add_error(self, **kwargs):
        self.check_errors.append(CheckErrorContainer(**kwargs))

    def _add_missing_error(self, node: dict, path: str):
        self._add_error(
            path=path,
            actual='missing',
            expected=node.get('expected', {}).get('value', 'exists'),
            reason=node.get('reason', 'Field should exist'),
            severity=node.get('severity', ErrorSeverity.HIGH)
        )
