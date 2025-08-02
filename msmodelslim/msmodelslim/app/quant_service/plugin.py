#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

from importlib.metadata import entry_points
from typing import Dict, Type

from msmodelslim.app.quant_service import BaseQuantService
from msmodelslim.utils.logging import get_logger

_QUANT_SERVICE_PLUGINS: Dict[str, Type[BaseQuantService]] = {}


def load_plugins() -> Dict[str, Type[BaseQuantService]]:
    for entry in entry_points(group="msmodelslim.quant_service.plugins"):
        try:
            plugin_class = entry.load()
            if issubclass(plugin_class, BaseQuantService):
                _QUANT_SERVICE_PLUGINS[plugin_class.backend_name] = plugin_class
        except Exception as e:
            get_logger().warning(f"Failed to load plugin {entry.name}: {e}")
        else:
            get_logger().info(f"Load quant service plugin {entry.name} success!")
    return _QUANT_SERVICE_PLUGINS


def load_quant_service_cls(backend_name: str) -> Type[BaseQuantService]:
    if not _QUANT_SERVICE_PLUGINS:
        raise ValueError("No quant service plugin found")
    if backend_name not in _QUANT_SERVICE_PLUGINS:
        raise ValueError(f"No quant service plugin found for backend {backend_name}")
    return _QUANT_SERVICE_PLUGINS[backend_name]
