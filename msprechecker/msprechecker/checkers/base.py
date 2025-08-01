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

import bisect
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass

from ..collectors import BaseCollector
from ..presets import RuleManager
from ..utils import Traverser, MacroExpander, ExpandError, Evaluator, ErrorSeverity
from ..validators import get_validator


@dataclass
class CheckErrorContainer:
    path: str
    actual: str
    expected: str
    reason: str
    severity: str

    def __post_init__(self):
        if isinstance(self.severity, str):
            self.severity = ErrorSeverity(self.severity)


class BaseChecker(ABC):
    def __init__(self, collector: BaseCollector = None):
        self.collector = collector
        self.check_errors = []

    @abstractmethod
    def check(self):
        pass


class RuleChecker(BaseChecker):
    def __init__(self, collector=None, custom_rule_path: str = None):
        super().__init__(collector)
        self.rule_manager = RuleManager(custom_rule_path)
    
    @abstractmethod
    def _get_rules(self):
        pass
    
    def check(self):
        collect_result = self.collector.collect()
        if collect_result.errors:
            return collect_result.errors
        visited_nodes = Traverser.traverse(collect_result.data)
        rules = self._get_rules()
        self._validate_nodes(rules, visited_nodes)
        return self.check_errors

    def _validate_nodes(self, rules, visited_nodes):
        queue = deque()
        queue.append((rules, ""))

        while queue:
            node, path = queue.popleft()
            self._dispatch_node(node, path, queue, visited_nodes)

    def _dispatch_node(self, node, path, queue, visited_nodes):
        if isinstance(node, dict) and 'expected' in node:
            self._validate_expected(node, path, visited_nodes)
        elif isinstance(node, dict):
            self._validate_dict(node, path, queue, visited_nodes)
        elif isinstance(node, list):
            self._validate_list(node, path, queue, visited_nodes)

    def _validate_expected(self, node: dict, path: str, visited_nodes: dict):
        expect = node['expected']
        actual = visited_nodes.get(path)
        expected_value = expect['value']

        try:
            expanded_value = MacroExpander.expand(expected_value, path, visited_nodes)
        except ExpandError as e:
            self._add_error(
                path=path,
                actual=actual,
                expected=expected_value,
                reason=str(e),
                severity="high"
            )
            return

        validator = get_validator(expect['type'])
        evaluated_value = Evaluator.evaluate(expanded_value)
        reason = node.get('reason', '暂无原因')
        severity = node.get('severity', "high")

        if not validator.validate(actual, evaluated_value):
            self._add_error(
                path=path,
                expected=evaluated_value,
                actual=actual,
                reason=reason,
                severity=severity
            )

    def _validate_dict(self, node: dict, path: str, queue: deque, visited_nodes: dict):
        for k, v in node.items():
            new_path = k if not path else f"{path}.{k}"
            if new_path not in visited_nodes:
                self._handle_missing_dict_key(v, new_path)
                continue
            queue.append((v, new_path))

    def _handle_missing_dict_key(self, node, path):
        expected = node.get('expected', {})
        expected_type = expected.get('type', "")
        expected_value = expected.get('value', "")
        if not (expected_type == 'eq' and expected_value is None):
            self._add_missing_error(node, path)

    def _validate_list(self, node: list, path: str, queue: deque, visited_nodes: dict):
        for i, v in enumerate(node):
            new_path = f"[{i}]" if not path else f"{path}[{i}]"
            if new_path not in visited_nodes:
                self._handle_missing_list_item(v, new_path)
                continue
            queue.append((v, new_path))

    def _handle_missing_list_item(self, node, path):
        expected = node.get('expected', {})
        expected_type = expected.get('type', "")
        expected_value = expected.get('value', "")
        if not (expected_type == 'eq' and expected_value is None):
            self._add_missing_error(node, path)

    def _add_error(self, **kwargs):
        self.check_errors.append(CheckErrorContainer(**kwargs))

    def _add_missing_error(self, node: dict, path: str):
        self._add_error(
            path=path,
            actual='缺失',
            expected=node.get('expected', {}).get('value', '存在'),
            reason=node.get('reason', '这个字段应该存在'),
            severity=node.get('severity', ErrorSeverity.HIGH)
        )


class HardCodedRuleChecker(RuleChecker):
    @staticmethod
    def _create_expect_rule(type, value, reason="", severity="high"):
        return {
            "expected":
                {
                    "type": type,
                    "value": value
                },
            "reason": reason,
            "severtiy": severity
        }


@dataclass
class CheckConfigErrorContainer:
    lineno: str
    line: str
    start_col: int
    severity: str
    reason: str


class ConfigRuleChecker(HardCodedRuleChecker):
    @staticmethod
    def _find_lineno_and_col(path, key_mapping, sorted_key_mapping, count, total_errors):
        if path in key_mapping:
            lineno, start_col = key_mapping[path]
        else:
            path_pos = bisect.bisect_left(sorted_key_mapping, path)
            if path_pos == 0:
                nearest_path = sorted_key_mapping[path_pos]
            elif path_pos == len(sorted_key_mapping) - 1:
                nearest_path = sorted_key_mapping[path_pos - 1]
            else:
                candidate = sorted_key_mapping[path_pos]
                second_candidate = sorted_key_mapping[path_pos - 1]
                if abs(len(candidate) - len(path)) < abs(len(second_candidate) - len(path)):
                    nearest_path = candidate
                else:
                    nearest_path = second_candidate
            lineno, start_col = key_mapping[nearest_path]
            lineno += count / total_errors
        return lineno, start_col

    def check(self):
        collect_result = self.collector.collect()
        if collect_result.errors:
            return collect_result.errors
        
        self._validate_collect_result_type(collect_result)
        json_content, file_lines, key_mapping, context_hierarchy = collect_result.data
        visited_nodes = Traverser.traverse(json_content)
        rules = self._get_rules()
        self._validate_nodes(rules, visited_nodes)

        config_errors = self._generate_config_errors(
            key_mapping, context_hierarchy, file_lines
        )
        self.check_errors = config_errors
        return config_errors

    def _validate_collect_result_type(self, collect_result):
        if not isinstance(collect_result.data, tuple):
            raise TypeError(f"Expected 'collect_result' to be tuple. Got '{type(collect_result.data).__name__}' instead.")
        if len(collect_result.data) != 4:
            raise ValueError(f"Expected 'collect_result' containing 4 elements. Got '{len(collect_result.data)}' instead.")

    def _generate_config_errors(self, key_mapping, context_hierarchy, file_lines):
        context_lineno_set = set()
        error_lineno = set()

        sorted_key_mapping = sorted(key_mapping)
        total_errors = len(self.check_errors)
        config_errors = []

        for count, error in enumerate(self.check_errors, start=1):
            lineno, start_col = self._find_lineno_and_col(
                error.path, key_mapping, sorted_key_mapping, count, total_errors
            )
            if isinstance(lineno, int):
                context_lineno_set.update(context_hierarchy[lineno])
            path = error.path.split('.')[-1]
            config_errors.append(self._create_config_error(
                lineno, file_lines, path, start_col, error
            ))
            error_lineno.add(lineno)

        context_lineno_set -= error_lineno
        for lineno in context_lineno_set:
            config_errors.append(CheckConfigErrorContainer(
                lineno=lineno,
                line=file_lines[lineno],
                start_col=-1,
                severity="high",
                reason=""
            ))

        return config_errors

    def _create_config_error(self, lineno, file_lines, path, start_col, error):
        if isinstance(lineno, int):
            line = file_lines[lineno]
        else:
            line = f'"{path}": 缺失'
        return CheckConfigErrorContainer(
            lineno=lineno,
            line=line,
            start_col=start_col,
            severity=error.severity,
            reason=error.reason
        )