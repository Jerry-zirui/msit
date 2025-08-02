#  -*- coding: utf-8 -*-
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

from abc import abstractmethod
from pathlib import Path
from typing import Optional

from msmodelslim.app.base import BaseModelAdapter, BaseQuantConfig
from msmodelslim.app.quant_service import BaseQuantService, DatasetLoaderInterface, load_plugins, load_quant_service_cls
from msmodelslim.utils.logging import logger_setter


@logger_setter(prefix='msmodeslim.app.quant_service.proxy')
class QuantServiceProxy(BaseQuantService):

    def __init__(self, dataset_loader: DatasetLoaderInterface):
        super().__init__(dataset_loader)
        self.quant_service: Optional[BaseQuantService] = None

    @abstractmethod
    def quantize(
            self,
            model: BaseModelAdapter,
            quant_config: BaseQuantConfig,
            save_path: Optional[Path] = None
    ) -> None:
        load_plugins()
        self.quant_service = load_quant_service_cls(quant_config.apiversion)(self.dataset_loader)
        self.quant_service.quantize(model, quant_config, save_path)
