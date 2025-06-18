# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import ABC, abstractmethod

from msmodelslim.app.quant_service.base import BaseTask


class PracticeManagerInterface(ABC):
    @abstractmethod
    def save_task(self, model_type: str, task_config: BaseTask) -> None:
        raise NotImplementedError
