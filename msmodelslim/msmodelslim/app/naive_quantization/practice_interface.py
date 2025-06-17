# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Generator

from msmodelslim.app.quant_service.base import BaseTask


class PracticeManagerInterface(ABC):
    @abstractmethod
    def get_task_by_name(self, model_type, config_id: str) -> BaseTask:
        """Get configuration by ID"""
        raise NotImplementedError

    @abstractmethod
    def get_task_by_path(self, config_path: Path) -> BaseTask:
        """Get configuration by path"""
        raise NotImplementedError

    @abstractmethod
    def iter_task(self, model_type) -> Generator[BaseTask, None, None]:
        """Iterate configurations by priority"""
        raise NotImplementedError
