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

import os
from collections import deque

import yaml

from .base import BaseChecker
from ..utils import ErrorContainer, ExpandError, MacroExpander, Compiler, ErrorSeverity
from ..validators import get_validator


class FlatChecker(BaseChecker):
    def __init__(self, data, section_name):
        self.section_name = section_name
        self.data = data.get(self.section_name, {})
        self.errors = []
        self.visited_path = {}
        self.traverse()
        self.rules = self.load_rules()

    def load_rules(self):
        dir_path = os.path.dirname(__file__)
        default_rule_path = os.path.join(dir_path, 'default.yaml')
        with open(default_rule_path) as f:
            return yaml.safe_load(f).get(self.section_name, {})

    def traverse(self):
        queue = deque()
        queue.append((self.data, ""))
        
        while queue:
            node, path = queue.popleft()
            
            if path:
                self.visited_path[path] = node
            
            if isinstance(node, dict):
                for k, v in node.items():
                    new_path = k if not path else path + "." + k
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
                actual = self.visited_path[path]
                expected_value = expect['value']
                try:
                    expanded_value = MacroExpander.expand(expected_value, path, self.visited_path)
                except ExpandError as e:
                    self.errors.append(ErrorContainer(
                        path=path,
                        actual=actual,
                        expected=expanded_value,
                        reason=str(e),
                        severity=ErrorSeverity.HIGH
                    ))
                    continue
                
                validator = get_validator(expect['type'])
                evaluated_value = Compiler.compile(expanded_value)
                reason = node.get('reason', 'No Reason')
                severity = node.get('severity', 'high') 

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
                            reason=v.get('reason', 'shold exists'),
                            severity=v.get('severity', 'high')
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
                            reason=v.get('reason', 'shold exists'),
                            severity=v.get('severity', 'high')
                        ))
                        continue
                    queue.append((v, new_path))

    def check(self):
        self.validate_node()
        return self.errors
