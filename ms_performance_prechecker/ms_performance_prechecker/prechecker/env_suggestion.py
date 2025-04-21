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
import yaml
"""
Yaml 配置模板：
# 配置建议模板
version: 1.0
description: MindIE server config template

# 环境变量建议配置
environment_variables:
  # 简易配置
  - name: "HOST"
    value: "localhost"
    reason: "配置为本机地址"

  # 扩展配置
  - name: "PORT"
    suggestions:
      - value: "AIV"
        suggested:
          condition: {"Ascend-mindie": [">2.1"]}
          reason: "该版本使用该配置"
        not_suggested:
          condition: {"Ascend-mindie": ["2.0.T3", "2.0.T6"]}
          reason: "早期版本不建议指定"
      - value: "another_value"
        suggested:
          condition: {"Ascend-mindie": [">2.2"]}
          reason: "该版本使用该配置"

# config.json 建议配置
mindie_config_json:
  # 简易配置
  - path: "connection:host"
    value: "127.0.0.1"
    reason: "配置为本机地址"

  # 扩展配置
  - name: "features:experimental:enabled"
    suggestions:
      - value: false
        suggested:
          condition: {"mindie_version": [">2.1"]}
          reason: "实验性功能不应在生产环境启用"
        not_suggested:
          condition: {"mindie_version": ["<2.1"]}
          reason: "早期版本不建议指定"
"""

"""
配置指南：
ENV_suggestions 配置项说明：
  * ENV: 环境变量名
  * suggestions: 建议列表
      - VALUE: 环境变量值（如果不建议配置，可以配置为None，表示不建议配置该环境变量）
      - SUGGESTION: 建议配置该值
          + VERSION_LIST: 哪些版本建议配置，不配置表示所有版本适用
          + REASON: 建议值对应的原因
      - NOT_SUGGESTION: 不建议配置该值（优先级高）
          + VERSION_LIST: 哪些版本不建议配置，不配置表示所有版本适用
          + REASON: 不建议的原因

简化配置：
  ENV: 环境变量名
  SUGGESTION_VALUE: 建议值
  REASON: 建议原因


建议样例1： 环境变量 ENV_SUGGEST_DEMO, 一般情况下建议配置为 VALUE1
建议配置1：
  {
    "ENV": "ENV_SUGGEST_DEMO",
    "SUGGESTION_VALUE": "VALUE1",
    "REASON": "建议配置为VALUE1",
  }
建议样例2： 背景同样例1，但是在版本 1.0.0 版本不建议配置为 VALUE1（建议不配置）
建议配置2：
  {
    "ENV": "ENV_SUGGEST_DEMO",
    "suggestions": [
      {
        "VALUE": "VALUE1",
        "SUGGESTION": {
          "REASON": "建议配置为VALUE1",
        },
        "NOT_SUGGESTION": {
          "VERSION_LIST": {"Ascend-mindie": ["1.0.0"]},
          "REASON": "不建议配置为VALUE1",
        }
      }
    ]
  }

建议样例3： 背景同样例2，但是在版本 1.0.2 版本建议配置为 VALUE2
建议配置3：
  {
    "ENV": "ENV_SUGGEST_DEMO",
    "suggestions": [
      {
        "VALUE": "VALUE1",
        "SUGGESTION": {
          "REASON": "建议配置为VALUE1",
        },
        "NOT_SUGGESTION": {
          "VERSION_LIST": {"Ascend-mindie": ["1.0.0"]},
          "REASON": "不建议配置为VALUE1",
        }
      },
      {
        "VALUE": "VALUE2",
        "SUGGESTION": {
          "VERSION_LIST": {"Ascend-mindie": ["1.0.2"]},
          "REASON": "建议配置为 VALUE2",
        },
    ]
  }

"""

def get_default_config():
    suggestion_file = os.path.join(os.path.dirname(__file__), "default_config.yaml")
    with open(suggestion_file, "r") as ff:
        suggestion_content = yaml.safe_load(ff)
    return suggestion_content

GLOBAL_DEFAULT_CONFIG = get_default_config()
ENV_SUGGESTIONS = GLOBAL_DEFAULT_CONFIG.get("environment_variables", [])
