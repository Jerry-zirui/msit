# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from abc import ABC, abstractmethod

from msmodelslim.app.quant_service.base import BaseTask


class TemplateManagerInterface(ABC):
    @abstractmethod
    def get_template_by_name(self, name: str) -> BaseTask:
        raise NotImplementedError
