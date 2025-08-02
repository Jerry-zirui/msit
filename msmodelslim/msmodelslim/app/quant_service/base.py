# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import ABC, abstractmethod
from importlib.metadata import entry_points
from pathlib import Path
from typing import Optional, Type, Dict

from msmodelslim import logger
from msmodelslim.app.quant_service.dataset_interface import DatasetLoaderInterface
from ..base.model import BaseModel
from ..base.quant_config import BaseQuantConfig


class BaseQuantService(ABC):
    backend_name: str = "Unknown"

    def __init__(self, dataset_loader: DatasetLoaderInterface):
        self.dataset_loader = dataset_loader

    @abstractmethod
    def quantize(self, model: BaseModel, quant_config: BaseQuantConfig, save_path: Optional[Path] = None) -> None:
        raise NotImplementedError


_QUANT_SERVICE_PLUGINS: Dict[str, Type[BaseQuantService]] = {}


def load_plugins() -> Dict[str, Type[BaseQuantService]]:
    for entry in entry_points(group="msmodelslim.quant_service.plugins"):
        try:
            plugin_class = entry.load()
            if issubclass(plugin_class, BaseQuantService):
                _QUANT_SERVICE_PLUGINS[plugin_class.backend_name] = plugin_class
        except Exception as e:
            logger.warning(f"Failed to load plugin {entry.name}: {e}")
        else:
            logger.info(f"Load quant service plugin {entry.name} success!")
    return _QUANT_SERVICE_PLUGINS


def load_quant_service_cls(backend_name: str) -> Type[BaseQuantService]:
    if not _QUANT_SERVICE_PLUGINS:
        raise ValueError("No quant service plugin found")
    if backend_name not in _QUANT_SERVICE_PLUGINS:
        raise ValueError(f"No quant service plugin found for backend {backend_name}")
    return _QUANT_SERVICE_PLUGINS[backend_name]
