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

import os
from pathlib import Path
from typing import Optional

from msmodelslim.infra.multimodal_sd_dataset_loader import to_device
from msmodelslim.app.quant_service.base import BaseModelAdapter, BaseQuantConfig, BaseQuantService
from msmodelslim.app.quant_service.dataset_interface import DatasetLoaderInterface
from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.logging import set_logger_level
from .api import process_model
from .quant_config import ModelslimV1QuantConfig


class MultiModalSDModelslimV1QuantService(BaseQuantService):
    backend_name: str = "multimodal_sd_modelslim_v1"

    def __init__(self, dataset_loader: DatasetLoaderInterface):
        super().__init__(dataset_loader)

    def quantize(self, model: BaseModelAdapter, quant_config: BaseQuantConfig, save_path: Optional[Path] = None):
        if not isinstance(model, BaseModelAdapter):
            raise ValueError("model must be a BaseModelAdapter")
        if not isinstance(quant_config, BaseQuantConfig):
            raise ValueError("task must be a BaseTask")
        if save_path is not None and not isinstance(save_path, Path):
            raise ValueError("save_path must be a Path or None")

        return self.quant_process(model, ModelslimV1QuantConfig.from_base(quant_config), save_path)

    def quant_process(self, model: BaseModelAdapter, quant_config: ModelslimV1QuantConfig, save_path: Optional[Path]):

        set_logger_level("info")

        # self._set_model_load_to_cpu_if_need_laye_wise_schedule()
        # self._load_model()

        # 覆盖配置
        model.set_model_args(quant_config.spec.multimodal_config.override_config_path)
        # 加载模型
        model.load_pipeline()

        get_logger().info(f"==========QUANTIZATION: Prepare Dataset==========")
        # TODO 这里执行数据获取（先读取，读不到就dump）
        calib_dataset_name = 'calib_data.pth'
        dataset_path = os.path.join(quant_config.spec.multimodal_config.dump_data_dir, calib_dataset_name)
        calib_data = self.dataset_loader.get_dataset_by_path(
            dataset_path,
            model=model,
            capture_mode=quant_config.spec.multimodal_config.capture_mode)

        calib_data = to_device(calib_data, model.device.value)

        for save_cfg in quant_config.spec.save:
            save_cfg.set_save_directory(save_path)

        final_process_cfg = quant_config.spec.process + quant_config.spec.save

        # TODO 多模态每个模型都不同处理，考虑提到adapter去实现
        model.apply_quantization(process_model, final_process_cfg, calib_data)

        model.persisted(save_path)

        # copy_files(str(model.ori), str(model.path))  # 没有能复制的配置文件

        get_logger().info(f"quantized model: \n {model.transformer}")
        get_logger().info(f"==========QUANTIZATION: END==========")
