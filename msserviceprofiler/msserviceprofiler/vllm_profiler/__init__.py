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
from os import path
from .utils import logger, set_log_level
from .module_hook import apply_hooks
from .dynamic_hook import apply_hooks_with_config

set_log_level("info")  # Default is info, put here for user changes
VLLM_USE_V1 = os.environ.get('VLLM_USE_V1', '0')

# 1) 先按版本导入内置 hookers，确保其完成注册，供配置复用
if VLLM_USE_V1 == "0":
    from .vllm_v0 import batch_hookers, kvcache_hookers, model_hookers, request_hookers  # noqa: F401
elif VLLM_USE_V1 == "1":
    from .vllm_v1 import batch_hookers, kvcache_hookers, model_hookers, request_hookers  # noqa: F401
else:
    logger.error(f"unknown vLLM interface version: VLLM_USE_V1={VLLM_USE_V1}")

# 2) 配置加载
cfg_path = None

try:
    import vllm  # 延迟导入以获取版本
    ver = getattr(vllm, '__version__', '').strip()
except Exception:
    ver = ''
if ver:
    ver_token = ver.replace('.', '_')
    vtag = 'V1' if VLLM_USE_V1 == '1' else 'V0'
    cfg_candidate = f"hooks_v{ver_token}_{vtag}.yaml"
    cfg_guess_path = path.join(path.dirname(__file__), 'config', cfg_candidate)
    if path.isfile(cfg_guess_path):
        cfg_path = cfg_guess_path

if cfg_path and path.isfile(cfg_path):
    successfully_load = apply_hooks_with_config(cfg_path, prefer_builtin=True)
    if not successfully_load:
        apply_hooks()  # 配置不可用时回退
else:
    apply_hooks()  # 未找到对应 YAML，则使用默认全量打点
