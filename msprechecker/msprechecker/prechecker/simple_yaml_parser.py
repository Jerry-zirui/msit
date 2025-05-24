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
import io
from typing import Union, List, Dict, Tuple, TextIO


def parse_value(value: str) -> Union[str, int, float, bool, None, List]:
    """解析单个值"""
    if not value or not isinstance(value, str):
        return value

    # 处理 null 值
    if value.lower() == "null":
        return None

    # 处理空列表
    if value.strip() == "[]":
        return []

    # 处理布尔值
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False

    # 处理数字
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        pass

    # 处理字符串(移除引号如果有)
    if (value.startswith("'") and value.endswith("'")) or (value.startswith('"') and value.endswith('"')):
        return value[1:-1]

    return value


def parse_key_value(line: str) -> Tuple[str, str]:
    """解析键值对，返回键和原始值字符串"""
    key, value = [part.strip() for part in line.split(":", 1)]
    return key, value.strip()


def has_nested_content(lines: List[str], current_line: int, expected_indent: int) -> bool:
    """检查当前行之后是否有嵌套内容"""
    has_nested = current_line + 1 < len(lines)
    return has_nested and len(lines[current_line + 1]) - len(lines[current_line + 1].lstrip()) >= expected_indent


def parse_list_item(lines: List[str], current_line: int, indent: int):
    """解析列表项"""
    line = lines[current_line]
    item_value = line.strip()[1:].strip()
    next_line_indent = indent + 2
    nested = has_nested_content(lines, current_line, next_line_indent)

    if not nested and item_value:
        if ":" in item_value:  # 列表中的字典
            key, value = parse_key_value(item_value)
            return {key: parse_value(value)}, current_line + 1
        else:
            return parse_value(item_value), current_line + 1
    elif item_value and ":" in item_value:  # 处理类似 "- key: value" 的情况
        key, value = parse_key_value(item_value)
        sub_result = {key: parse_value(value)}
        if has_nested_content(lines, current_line, next_line_indent):
            nested_content, current_line = parse_lines(lines, current_line + 1, next_line_indent)
            sub_result.update(nested_content)
        return sub_result, current_line
    else:
        # 纯嵌套结构
        return parse_lines(lines, current_line + 1, next_line_indent)


def parse_dict_item(lines: List[str], current_line: int, indent: int):
    """解析字典项，返回键、值、是否有嵌套内容和新行号"""
    key, value = parse_key_value(lines[current_line].strip())
    next_line_indent = indent + 2
    # print(f"{value = }")

    # 检查是否是空列表的特殊情况
    if value == "[]":
        return key, [], False, current_line + 1

    nested = has_nested_content(lines, current_line, next_line_indent) or value == ""

    if nested:
        sub_result, current_line = parse_lines(lines, current_line + 1, next_line_indent)
        return key, sub_result, True, current_line
    return key, parse_value(value), False, current_line + 1


def parse_lines(lines: List[str], current_line: int, indent: int) -> Tuple[Union[Dict, List], int]:
    """递归解析 YAML 行，返回解析结果和当前处理到的行号"""
    is_list = current_line < len(lines) and lines[current_line].lstrip().startswith("-")
    result = [] if is_list else {}

    while current_line < len(lines):
        line = lines[current_line]
        if line.startswith("#"):
            current_line += 1
            continue

        current_indent = len(line) - len(line.lstrip())
        if current_indent < indent:
            break
        if current_indent > indent:
            current_line += 1
            continue

        stripped = line.strip()

        if stripped.startswith("-"):
            result_item, current_line = parse_list_item(lines, current_line, indent)
            result.append(result_item)
        elif ":" in stripped:
            key, value, has_nested, current_line = parse_dict_item(lines, current_line, indent)
            # print(f"{key = }, {value = }, {has_nested = }")
            result[key] = value if has_nested else parse_value(value)
            # print(f"{result = }")
        else:
            current_line += 1
    return result, current_line - 1


def parse_yaml(content: Union[str, TextIO]) -> Union[Dict, List]:
    """简易 YAML 解析器，支持: 键值对(字典)/列表/嵌套结构；不支持: 特殊字符(*等)/多行字符串/引用等高级特性"""
    if isinstance(content, io.TextIOBase):
        # 如果是文件对象，读取全部内容
        content = content.read()
    lines = [line.rstrip() for line in content.split("\n") if line.strip()]
    return parse_lines(lines, 0, 0)[0]
