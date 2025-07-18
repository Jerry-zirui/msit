# Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings


def module_deprecated(module_name="msit", version="8.2.0", new_tool_name="msprobe"):
    """
    用于标记模块已过时并发出警告
    Args:
        module_name (str): 模块名称
        version (str): 模块过时的版本号
        new_tool_name (str): 推荐的替代工具名称
    """
    message = f"Module: {module_name} will be deprecated in version {version}. Please use {new_tool_name} instead."
    warnings.warn(message, DeprecationWarning, stacklevel=2)
    