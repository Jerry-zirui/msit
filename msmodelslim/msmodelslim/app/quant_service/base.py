# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from msmodelslim.app.model.base import BaseModelAdapter
from .dataset_interface import DatasetLoaderInterface


@dataclass
class Metadata:
    config_id: str
    score: float
    label: dict  # e.g., {'w_bit': 8, 'a_bit': 8, 'is_sparse': True, 'kv_cache': True}
    verified_model_types: List[str] = field(default_factory=list)  # e.g., ['LLaMa3.1-70B', 'Qwen2.5-72B']


@dataclass
class BaseTask:
    apiversion: str
    metadata: Metadata
    spec: dict


class BaseQuantizationService(ABC):
    def __init__(self, dataset_loader: DatasetLoaderInterface):
        self.dataset_loader = dataset_loader

    def quantize(self,
                 model: BaseModelAdapter,
                 task: BaseTask,
                 save_path: Optional[Path] = None,
                 ) -> None:
        if not isinstance(model, BaseModelAdapter):
            raise ValueError("model must be a BaseModelAdapter")
        if not isinstance(task, BaseTask):
            raise ValueError("task must be a BaseTask")
        if save_path is not None and not isinstance(save_path, Path):
            raise ValueError("save_path must be a Path or None")
        self._quantize(model, task, save_path)

    @abstractmethod
    def _quantize(self,
                  model: BaseModelAdapter,
                  task: BaseTask,
                  save_path: Optional[Path] = None) -> None:
        raise NotImplementedError
