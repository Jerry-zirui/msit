# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import ABC, abstractmethod
from typing import List, Dict

from msmodelslim.app.base import EvaluationDatasetType
from msmodelslim.app.model.base import BaseModelAdapter


class EvaluationServiceInterface(ABC):
    @abstractmethod
    def evaluate(self,
                 model: BaseModelAdapter,
                 datasets: List[EvaluationDatasetType]) -> Dict[EvaluationDatasetType, float]:
        raise NotImplementedError
