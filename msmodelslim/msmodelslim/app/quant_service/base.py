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

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from msmodelslim.app.quant_service.dataset_interface import DatasetLoaderInterface
from ..base.model import BaseModelAdapter
from ..base.quant_config import BaseQuantConfig


class BaseQuantService(ABC):
    backend_name: str = "Unknown"

    def __init__(self, dataset_loader: DatasetLoaderInterface):
        self.dataset_loader = dataset_loader

    @abstractmethod
    def quantize(
            self,
            model: BaseModelAdapter,
            quant_config: BaseQuantConfig,
            save_path: Optional[Path] = None
    ) -> None:
        raise NotImplementedError
