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
import bisect
from collections import deque
import json

from .base import BaseChecker
from ..utils import ErrorContainer, ExpandError, MacroExpander, Compiler, ErrorSeverity
from ..validators import get_validator
from ..presets import get_default_rules


class TreeChecker(BaseChecker):
    def __init__(self, json_data, structure=None):
        self.json_str = json_data
        self.data = json.loads(json_data)
        self.structure = structure or {}
        self.lines = json_data.split('\n')

        self.errors = []
        self.visited_path = {}
        self.key_map = {}
        self.traverse()
        self.rules = get_default_rules('user_config')

    def traverse(self):
        queue = deque()
        queue.append((self.data, ""))
        current_line = 0

        while queue:
            node, path = queue.popleft()
            
            if path:
                self.visited_path[path] = node
            
            if isinstance(node, dict):
                for k, v in node.items():
                    new_path = k if not path else path + "." + k
                    found = False
                    for line_idx in range(current_line, len(self.lines)):
                        cur = self.lines[line_idx]
                        m = re.search(rf'\s*"{(re.escape(k))}"\s*:', cur)
                        if m:
                            start_col = m.start(0) + len(m.group(0).split('"')[0])
                            self.key_map[new_path] = (line_idx, start_col, start_col + len(k))
                            found = True
                            break
                    if not found:
                        raise ValueError(f"Key '{k}' not found in JSON")
                    queue.append((v, new_path))
                    
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    new_path = f"[{i}]" if not path else path + f"[{i}]"
                    queue.append((v, new_path))

    def validate_node(self):
        queue = deque()
        queue.append((self.rules, ""))
        
        while queue:
            node, path = queue.popleft()

            if isinstance(node, dict) and 'expected' in node:
                expect = node['expected']
                actual = self.visited_path.get(path)
                expected_value = expect['value']
                try:
                    expanded_value = MacroExpander.expand(expected_value, path, self.visited_path)
                except ExpandError as e:
                    self.errors.append(ErrorContainer(
                        path=path,
                        actual=actual,
                        expected=expected_value,  # Use original value if expansion fails
                        reason=str(e),
                        severity=ErrorSeverity.HIGH
                    ))
                    continue

                validator = get_validator(expect['type'])
                evaluated_value = Compiler.compile(expanded_value)
                reason = node.get('reason', 'No reason provided')
                severity = node.get('severity', ErrorSeverity.HIGH)

                if not validator.validate(actual, evaluated_value):
                    self.errors.append(ErrorContainer(
                        path=path,
                        expected=evaluated_value,
                        actual=actual,
                        reason=reason,
                        severity=severity
                    ))
  
            elif isinstance(node, dict):
                for k, v in node.items():
                    new_path = k if not path else path + "." + k
                    if new_path not in self.visited_path:
                        self.errors.append(ErrorContainer(
                            path=new_path,
                            actual='missing',
                            expected=v.get('expected', {}).get('value', 'exists'),
                            reason=v.get('reason', 'Field should exist'),
                            severity=v.get('severity', ErrorSeverity.HIGH)
                        ))
                        continue
                    queue.append((v, new_path))
                    
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    new_path = f"[{i}]" if not path else path + f"[{i}]"
                    if new_path not in self.visited_path:
                        self.errors.append(ErrorContainer(
                            path=new_path,
                            actual='missing',
                            expected=v.get('expected', {}).get('value', 'exists'),
                            reason=v.get('reason', 'Field should exist'),
                            severity=v.get('severity', ErrorSeverity.HIGH)
                        ))
                        continue
                    queue.append((v, new_path))

    def check(self):
        self.validate_node()
        return self.errors
