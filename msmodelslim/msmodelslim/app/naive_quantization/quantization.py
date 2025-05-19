# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import functools
import json

from msmodelslim.security.path import get_valid_path, get_valid_read_path
import torch
from tqdm import tqdm
from typing import List

from msmodelslim.tools.copy_config_files import copy_config_files, modify_config_json
from msmodelslim.tools.logger import set_logger_level
from msmodelslim.tools.convert_fp8_to_bf16 import auto_convert_model_fp8_to_bf16, OpsType
from msmodelslim.tools.add_safetensors import add_safetensors
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlier
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator
from msmodelslim.infra.practice_data import ConfigTask
from msmodelslim.utils.safe_utils import SafeGenerator


class HookRegistry:
    def __init__(self):
        """Registering a special process for a model"""
        self.functions = {}

    def register(self, hook_name, function_name, func):
        self.functions.setdefault(hook_name, {})[function_name] = func

    def get(self, hook_name, function_name):
        return self.functions.get(hook_name, {}).get(function_name, None)


def custom_hook(model_config):
    model_config["mla_quantize"] = "w8a8"
    model_config["quantize"] = "w8a8_dynamic"
    model_config["moe_quantize"] = "w4a8_dynamic"
    model_config["model_type"] = "deepseekv2"


def get_calib_dataset_batch(model_tokenizer, calib_list, batch_size, max_len=512, device="npu"):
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
        inputs = model_tokenizer(calib_data, return_tensors='pt', padding=True).to(device)
        calib_dataset.append(
            [value.to(device) for key, value in inputs.data.items() if isinstance(value, torch.Tensor)])
    return calib_dataset


def convert_model(model, model_path):
    auto_convert_model_fp8_to_bf16(model, model_path, OpsType.AUTO)
    return model


def add_safetensors_func(model_path, save_path):
    add_safetensors(org_paths=model_path, target_dir=save_path, safetensors_prefix="mtp_float",
                    max_file_size_gb=5, prefix="model.layers.61.")


class Quantization:
    def __init__(self):
        self.hook_registry = HookRegistry()
        self.hook_registry.register("convert_dtype", "deepseekv2", convert_model)
        self.hook_registry.register("post_quantization", "deepseekv2", add_safetensors_func)
    
    def quant_process(self, config_task:ConfigTask):
        set_logger_level("info")

        customized_params = config_task.customized_config
        if customized_params is not None:    
            model_path = customized_params.model_path
            save_path = customized_params.save_path
            device_type = customized_params.device_type
            device_map = customized_params.device_map
        else:
            raise ValueError("Required parameters are missing.")
        
        tokenizer_cfg = config_task.specific.tokenizer_cfg
        model_cfg = config_task.specific.model_cfg
        anti_cfg = config_task.specific.anti_cfg
        anti_params = config_task.specific.anti_params
        calib_cfg = config_task.specific.calib_cfg
        calib_params = config_task.specific.calib_params
        calib_save_params = config_task.specific.calib_save_params

        pbar = tqdm(total=5, position=0, desc="Total Process")

        # load model and tokenizer
        safe_generator = SafeGenerator()
        auto_config = safe_generator.get_config_from_pretrained(model_path, **model_cfg)
        tokenizer = safe_generator.get_tokenizer_from_pretrained(model_path, **tokenizer_cfg)
        model = safe_generator.get_model_from_pretrained(model_path, **model_cfg)
        
        convert_dtype = self.hook_registry.get("convert_dtype", auto_config.model_type)
        if convert_dtype is not None:
            model = convert_dtype(model, model_path)

        pbar.update(1)

        # handle dataset        
        anti_file = config_task.specific.anti_file
        calib_path = config_task.specific.calib_file
        batch_size = config_task.specific.batch_size

        anti_data = None
        
        if calib_path is not None:
            calib_path = get_valid_read_path(calib_path, "jsonl", is_dir=False)
            calib_prompt = safe_generator.load_jsonl(calib_path)
            calib_data = get_calib_dataset_batch(tokenizer, calib_prompt, batch_size, device=model.device)
        
        anti_data = calib_data

        if anti_file is not None:
            anti_file = get_valid_read_path(anti_file, "jsonl", is_dir=False)
            anti_prompt = safe_generator.load_jsonl(anti_file)
            anti_data = get_calib_dataset_batch(tokenizer, anti_prompt, batch_size, device=model.device)

        if anti_cfg is not None:
            anti_outlier = AntiOutlier(model=model, calib_data=anti_data, cfg=anti_cfg, **anti_params)
            anti_outlier.process()

        pbar.update(1)

        # TODO: 这部分代码需要根据实际情况进行修改
        # if args.use_fa_quant:
        #         args.specific.calib_config = args.specific.calib_config.fa_quant(fa_amp=args.fa_amp)

        if device_type == "npu":
        # 如果使用npu进行量化需开启二进制编译，避免在线编译算子
            torch.npu.set_compile_mode(jit_compile=False)

        # TODO: check 这部分option代码是否需要保留，来源 quant_gpt_neox.py
        # option = {}
        # option["NPU_FUZZY_COMPILE_BLACKLIST"] = "ReduceProd"
        # torch.npu.set_option(option)

        # quantization
        calibrator = Calibrator(model=model, cfg=calib_cfg, calib_data=calib_data, **calib_params)
        calibrator.run()

        pbar.update(1)

        calibrator.save(save_path=save_path, **calib_save_params)

        custom_hooks = {
            'config.json': functools.partial(modify_config_json, custom_hook=custom_hook)
        }
        copy_config_files(input_path=model_path, output_path=save_path, quant_config=calib_cfg,
                        custom_hooks=custom_hooks)

        # TODO: 参数需要调整
        # safe_generator.modify_config(model_path, save_path, auto_config.torch_dtype,
        #             args.quant_type, args)
        # safe_generator.copy_tokenizer_files(model_path, save_path)
        pbar.update(1)


        # deepseekv2  add safetensors
        post_quantization = self.hook_registry.get("post_quantization", auto_config.model_type)
        if post_quantization:
            post_quantization(model, model_path, save_path)
        pbar.update(1)
 
