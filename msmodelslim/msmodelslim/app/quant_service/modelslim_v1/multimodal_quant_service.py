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

import torch
import torch.nn.functional as F

from ascend_utils.common.security import safe_copy_file
from msmodelslim.infra.dataset_loader import FileDatasetLoader
from msmodelslim.infra.multimodal_sd_dataset_loader import DumpDatasetLoader, get_rank, to_device
from msmodelslim.app.quant_service.base import BaseModel, BaseQuantConfig, BaseQuantService
from msmodelslim.app.quant_service.dataset_interface import DatasetLoaderInterface
from msmodelslim.tools import logger as msmodelslim_logger
from msmodelslim.tools.logger import set_logger_level
from .api import quant_model
from .quant_config import ModelslimV1QuantConfig
from .save.ascendv1 import AscendV1Config
from msmodelslim.model.hunyuanvideo import HunyuanVideoAdapter
from msmodelslim.model.wan2_1 import Wan2_1Adapter


def get_padding_data(tokenizer, calib_list, device_type):
    """
    Get the padding data for the calibration.
    """
    calib_dataset = []
    max_len = 0
    for calib_data in calib_list:
        inputs = tokenizer(calib_data, return_tensors='pt', add_special_tokens=False)
        calib_dataset.append(
            inputs.data['input_ids'].to(device_type)
        )
        max_len = max(max_len, inputs.data['input_ids'].size(1))
    new_calib_dataset = []
    for inputs in calib_dataset:
        new_inputs = F.pad(inputs, (0, max_len - inputs.size(1)), value=0)
        new_calib_dataset.append(new_inputs)
    return [torch.cat(new_calib_dataset)]


def get_batch_tokenized_data(model_tokenizer, calib_list, batch_size, device="npu"):
    """
    Get the batch tokenized data for the calibration.
    """
    calib_dataset = []
    calib_list = [calib_list[i:i + batch_size] for i in range(0, len(calib_list), batch_size)]
    for calib_data in calib_list:
        tmp = get_padding_data(model_tokenizer, calib_data, device)
        calib_dataset.append(tmp)
    return calib_dataset


def get_tokenized_data(tokenizer, calib_list, device,
                       input_ids_name='input_ids',
                       attention_mask_name='attention_mask'):
    tokenized_data = []
    for input_text in calib_list:
        inputs = tokenizer(input_text, return_tensors='pt', padding=True).to(device)
        tokenized_data.append(
            [inputs.data[input_ids_name], inputs.data[attention_mask_name]])
    return tokenized_data


def copy_files(input_path, output_path):
    """
    复制模型配置文件
    @param input_path: 源目录
    @param output_path: 目标目录
    """
    for file in os.listdir(input_path):
        if not any((file.endswith(subfix) for subfix in ['.json', '.py'])):
            continue

        if any((file.endswith(subfix) for subfix in ['index.json'])):
            continue

        ori_file = os.path.join(input_path, file)
        dest_file = os.path.join(output_path, file)
        safe_copy_file(src_path=ori_file, dest_path=dest_file)
        os.chmod(dest_file, int("600", 8))


class MultiModalModelslimV1QuantService(BaseQuantService):
    backend_name: str = "multimodal_modelslim_v1"
    logger = msmodelslim_logger.get_logger()

    def __init__(self, dataset_loader: DatasetLoaderInterface):
        super().__init__(dataset_loader)

    def quantize(self, model: BaseModel, quant_config: BaseQuantConfig, save_path: Optional[Path] = None):
        if not isinstance(model, BaseModel):
            raise ValueError("model must be a BaseModelAdapter")
        if not isinstance(quant_config, BaseQuantConfig):
            raise ValueError("task must be a BaseTask")
        if save_path is not None and not isinstance(save_path, Path):
            raise ValueError("save_path must be a Path or None")

        return self.quant_process(model, ModelslimV1QuantConfig.from_base(quant_config), save_path)

    def quant_process(self, model: BaseModel, quant_config: ModelslimV1QuantConfig, save_path: Optional[Path]):

        set_logger_level("info")

        self.logger.info(f"==========QUANTIZATION: Prepare Dataset==========")

        # 覆盖配置
        model.set_model_args(quant_config.spec.multimodal_config.override_config_path)
        # 加载模型
        model.load_pipeline()

        # TODO 这里执行数据获取（先读取，读不到就dump）
        calib_dataset_name = 'calib_data.pth'
        dataset_path = os.path.join(quant_config.spec.multimodal_config.dump_data_dir, calib_dataset_name)
        calib_data = self.dataset_loader.get_dataset_by_path(
            dataset_path,
            model=model,
            capture_mode=quant_config.spec.multimodal_config.capture_mode)

        calib_data = to_device(calib_data, model.device.value)

        for cfg_group in quant_config.spec.processor_groups:
            for cfg_item in cfg_group.configs:
                if isinstance(cfg_item, AscendV1Config):
                    cfg_item.save_directory = str(save_path)

        # TODO 多模态每个模型都不同处理，考虑提到adapter去实现
        if isinstance(model, HunyuanVideoAdapter):
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True):
                quant_model(model.transformer, quant_config.spec, calib_data)
        elif isinstance(model, Wan2_1Adapter):
            from contextlib import contextmanager
            import torch.cuda.amp as amp

            @contextmanager
            def noop_no_sync():
                yield

            no_sync = getattr(model, 'no_sync', noop_no_sync)
            with amp.autocast(dtype=torch.bfloat16), torch.no_grad(), no_sync():
                quant_model(model.transformer, quant_config.spec, calib_data)
        else:
            quant_model(model.model, quant_config.spec, calib_data)

        model.persisted(save_path)

        # copy_files(str(model.ori), str(model.path))  # 没有能复制的配置文件

        self.logger.info(f"quantized model: \n {model.model}")
        self.logger.info(f"==========QUANTIZATION: END==========")
