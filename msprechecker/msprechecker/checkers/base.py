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

import re
import json
from collections import deque
from abc import ABC, abstractmethod

from ..collectors import BaseCollector
from ..validators import get_validator
from ..utils import ErrorContainer, ExpandError, MacroExpander, Compiler, ErrorSeverity


class BaseTraverser(ABC):
    def __init__(self, data):
        self.data = data
        self.visited_path = {}
        self._traverse()

    def _traverse(self):
        queue = deque()
        queue.append((self.data, ""))

        while queue:
            node, path = queue.popleft()

            if path:
                self.visited_path[path] = node

            if isinstance(node, dict):
                self._traverse_dict(node, path, queue)
            elif isinstance(node, list):
                self._traverse_list(node, path, queue)

    @abstractmethod
    def _traverse_dict(self, node: dict, path: str, queue: deque):
        pass

    def _traverse_list(self, node: list, path: str, queue: deque):
        for i, v in enumerate(node):
            new_path = f"[{i}]" if not path else path + f"[{i}]"
            queue.append((v, new_path))


class SimpleTraverser(BaseTraverser):
    def _traverse_dict(self, node: dict, path: str, queue: deque):
        for k, v in node.items():
            new_path = k if not path else path + "." + k
            queue.append((v, new_path))


class SourceMappingTraverer(BaseTraverser):
    def __init__(self, lines, structure):
        self.lines = lines
        self.structure = structure
        self.key_map = {}
        self.seen_line_idx = set()
        super().__init__(json.loads('\n'.join(lines)) if lines else {})

    def _traverse_dict(self, node: dict, path: str, queue: deque):
        current_line = 0
        
        for k, v in node.items():
            new_path = k if not path else path + "." + k
            found = False
            
            for line_idx in range(current_line, len(self.lines)):
                cur = self.lines[line_idx]
                m = re.search(rf'\s*"{(re.escape(k))}"\s*:', cur)
                if m:
                    start_col = m.start(0) + len(m.group(0).split('"')[0])
                    self.key_map[new_path] = (line_idx, start_col, start_col + len(k))
                    if line_idx in self.seen_line_idx:
                        continue
                    self.seen_line_idx.add(line_idx)
                    found = True
                    break
                    
            if not found:
                raise ValueError(f"Key '{k}' not found in JSON")
                
            queue.append((v, new_path))


def get_traverser(data):
    if isinstance(data, tuple):
        if not len(data) == 2:
            raise ValueError(f"Unknown data: {data}")
        
        lines, structure = data
        return SourceMappingTraverer(lines, structure)

    if isinstance(data, dict):
        return SimpleTraverser(data)

    raise ValueError(f"Unknown data type: {type(data).__name__}")


class BaseChecker(ABC):
    def __init__(self, *, collector: BaseCollector):
        self.traverser = get_traverser(collector.collect())
        self.rules = self.get_rules()
        self.errors = []

    @abstractmethod
    def get_rules(self):
        pass

    def check(self):
        self._validate_node()
        return self.errors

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
            new_path = k if not path else path + "." + k
            if new_path not in self.traverser.visited_path:
                self._add_missing_error(v, new_path)
                continue
            queue.append((v, new_path))

    def _validate_list(self, node: list, path: str, queue: deque):
        for i, v in enumerate(node):
            new_path = f"[{i}]" if not path else path + f"[{i}]"
            if new_path not in self.traverser.visited_path:
                self._add_missing_error(v, new_path)
                continue
            queue.append((v, new_path))

    def _add_error(self, **kwargs):
        self.errors.append(ErrorContainer(**kwargs))

    def _add_missing_error(self, node: dict, path: str):
        self._add_error(
            path=path,
            actual='missing',
            expected=node.get('expected', {}).get('value', 'exists'),
            reason=node.get('reason', 'Field should exist'),
            severity=node.get('severity', ErrorSeverity.HIGH)
        )
