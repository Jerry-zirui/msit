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
import yaml
import pytest
import msprechecker
from msprechecker.prechecker import simple_yaml_parser

YAML_CONTENT = """
test_str: test2
test_int: 42
test_bool: false
test_list:
  - list_0
  - list_1
  - list_2
test_dict:
  key_0: value_0
  key_1: "value_1"
  key_2: 42.2
test_list_dict:
  - key_0: value_0
    key_1: 5
  - key_0: value_1
    key_2: null
empty_list: []
nested_list:
  -
    - item1
    - item2
  -
    - item3
    - item4
"""


def test_simple_yaml_parser_basic():
    assert yaml.safe_load(YAML_CONTENT) == simple_yaml_parser.parse_yaml(YAML_CONTENT)


def test_simple_yaml_parser_preset_yaml():
    preset_yaml_checkers_path = os.path.join(msprechecker.__path__[0], "preset_yaml_checkers")
    for yaml_file in os.listdir(preset_yaml_checkers_path):
        file_ext = os.path.splitext(yaml_file)[-1]
        if file_ext.lower() not in [".yml", ".yaml"]:
            continue
        cur_yaml_path = os.path.join(preset_yaml_checkers_path, yaml_file)
        with open(cur_yaml_path, "r") as ff:
            origin_yaml = yaml.safe_load(ff)
            ff.seek(0)  # reset file cursor
            simple_yaml = simple_yaml_parser.parse_yaml(ff)
        assert origin_yaml == simple_yaml


def test_simple_yaml_parser_matmul_shape_yaml():
    matmul_shape_yaml = os.path.join(msprechecker.__path__[0], "prechecker", "hardware_capacity", "matmul_shape.yaml")
    with open(matmul_shape_yaml, "r") as ff:
        yaml_content = ff.read()
        assert yaml.safe_load(yaml_content) == simple_yaml_parser.parse_yaml(yaml_content)
