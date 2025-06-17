# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import ABC, abstractmethod
from typing import Callable, Generator, Dict

from msmodelslim.app.base import EvaluationDatasetType
from msmodelslim.app.model.base import BaseModelAdapter


class BaseTuningStrategy(ABC):
    def __init__(self,
                 kwargs: Dict[str, str],
                 config_detail_getter: Callable):
        self.kwargs = kwargs
        self.config_detail_getter = config_detail_getter

    @abstractmethod
    def generator(self,
                  model: BaseModelAdapter,
                  float_result: Dict[EvaluationDatasetType, float],
                  demand: Dict[EvaluationDatasetType, float]
                  ) -> Generator[Dict[str, object], Dict[EvaluationDatasetType, float], None]:
        raise NotImplementedError
