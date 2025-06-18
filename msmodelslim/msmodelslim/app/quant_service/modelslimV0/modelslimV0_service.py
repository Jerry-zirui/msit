# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import os
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F

from ascend_utils.common.security import safe_copy_file, json_safe_load, json_safe_dump
from msmodelslim.app import DeviceType
from msmodelslim.app.model import BaseModelAdapter
from msmodelslim.app.quant_service import BaseQuantizationService, BaseTask, DatasetLoaderInterface
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlier, AntiOutlierConfig
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
from msmodelslim.tools import logger as msmodelslim_logger
from msmodelslim.tools.logger import set_logger_level
from .modelslimV0_task import ConfigTask, load_specific_config


class HookRegistry:
    def __init__(self):
        """Registering a special process for a model"""
        self.functions = {}

    def register(self, hook_name, function_name, func):
        self.functions.setdefault(hook_name, {})[function_name] = func

    def get(self, hook_name, function_name):
        return self.functions.get(hook_name, {}).get(function_name, None)


def modify_config_json(model: BaseModelAdapter):
    config = json_safe_load(os.path.join(model.path, 'config.json'))
    config["mla_quantize"] = "w8a8"
    config["quantize"] = "w8a8_dynamic"
    config["moe_quantize"] = "w4a8_dynamic"
    config["model_type"] = "deepseekv2"
    json_safe_dump(obj=config, path=os.path.join(model.path, 'config.json'), indent=4)


def get_padding_data(tokenizer, calib_list, device_type):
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


def get_batch_tokenized_data(model_tokenizer, calib_list, batch_size, max_len=512, device="npu"):
    calib_dataset = []

    def truncate_strings(strings: List[str], max_len=max_len) -> List[str]:
        result = []
        for s in strings:
            current = s
            while True:
                chunk = current[:max_len]
                result.append(chunk)
                current = current[max_len:]
                if not current:
                    break
        return result

    calib_list = truncate_strings(calib_list)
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

        safe_copy_file(
            src_path=os.path.join(input_path, file),
            dest_path=os.path.join(output_path, file))


class ModelslimV0QuantizationService(BaseQuantizationService):
    logger = msmodelslim_logger.get_logger()

    def __init__(self, dataset_loader: DatasetLoaderInterface):
        super().__init__(dataset_loader)

        self.hook_registry = HookRegistry()
        self.hook_registry.register("post_quantization", "deepseekv2", modify_config_json)
        self.hook_registry.register("post_quantization", "deepseekv3", modify_config_json)
        self.hook_registry.register("post_quantization", "deepseek_v2", modify_config_json)
        self.hook_registry.register("post_quantization", "deepseek_v3", modify_config_json)

    def _quantize(self,
                  model: BaseModelAdapter,
                  task: BaseTask,
                  save_path: Optional[Path] = None,
                  ):
        task = ConfigTask(
            apiversion=task.apiversion,
            metadata=task.metadata,
            spec=load_specific_config(task.spec),
        )
        return self.quant_process(task, model, save_path)

    def quant_process(self, config_task: ConfigTask,
                      model: BaseModelAdapter,
                      save_path: Path):
        # init
        set_logger_level("info")
        if model.device == DeviceType.NPU:
            # 如果使用npu进行量化需开启二进制编译，避免在线编译算子
            torch.npu.set_compile_mode(jit_compile=False)

        # handle dataset
        self.logger.info(f"==========Quantization: Prepare Dataset==========")
        anti_dataset = config_task.spec.anti_dataset
        calib_dataset = config_task.spec.calib_dataset
        batch_size = config_task.spec.batch_size

        calib_data = None

        if calib_dataset is not None:
            self.logger.info(f"prepare calib_data from {calib_dataset}")
            dataset = self.dataset_loader.get_dataset_by_name(calib_dataset)
            calib_data = get_tokenized_data(model.tokenizer, dataset, device=model.device.value)
            self.logger.info(f"prepare calib_data success")

        anti_data = calib_data

        if anti_dataset is not None:
            self.logger.info(f"prepare anti_data from {anti_dataset}")
            dataset = self.dataset_loader.get_dataset_by_name(anti_dataset)
            anti_data = get_batch_tokenized_data(model.tokenizer, dataset, batch_size, device=model.device.value)
            self.logger.info(f"prepare anti_data success")

        # anti outlier
        if config_task.spec.anti_cfg is not None:
            self.logger.info(f"==========Quantization: Anti Outlier==========")
            self.logger.debug(f"anti outlier config: {config_task.spec.anti_cfg}")
            anti_cfg = AntiOutlierConfig(dev_type=model.device.value, **config_task.spec.anti_cfg)
            anti_outlier = AntiOutlier(
                model=model.model,
                calib_data=anti_data,
                cfg=anti_cfg,
                **config_task.spec.anti_params)
            anti_outlier.process()
            self.logger.info(f"anti outlier success")

        # quantization
        self.logger.info(f"==========Quantization: Calibration==========")
        self.logger.debug(f"calibration config: {config_task.spec.calib_cfg}")
        calib_cfg = QuantConfig(dev_type=model.device.value, **config_task.spec.calib_cfg)

        use_fa_quant = bool(config_task.spec.calib_cfg.get('use_fa_quant', False))
        if use_fa_quant:
            calib_cfg = calib_cfg.fa_quant(fa_amp=config_task.spec.calib_cfg.get('fa_amp', 0))

        calibrator = Calibrator(
            model=model.model,
            cfg=calib_cfg,
            calib_data=calib_data,
            **config_task.spec.calib_params)
        calibrator.run()
        self.logger.info(f"calibration success")

        # persist stage
        if not save_path:
            self.logger.warning(f"save_path is not provided, skip persist")
            self.logger.info(f"==========Quantization: End==========")
            return

        # persist
        self.logger.info(f"==========Quantization: Persist==========")
        model.persist(
            save_path=save_path,
            save_hook=lambda module, path: calibrator.save(
                output_path=str(path),
                json_name='quant_model_description.json',
                save_type=['ascendV1'],
                part_file_size=4,
            )
        )

        # copy .json and .py files
        copy_files(str(model.ori), str(model.path))

        # deepseek-v2 modify config.json
        post_quantization = self.hook_registry.get("post_quantization", model.config.model_type)
        if post_quantization:
            post_quantization(model)

        self.logger.info(f"==========Quantization: End==========")
