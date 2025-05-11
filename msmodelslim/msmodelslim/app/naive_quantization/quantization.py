# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import argparse
import functools
import json
import copy
from unittest.mock import patch

import torch
import torch_npu

from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

from convert_fp8_to_bf16 import auto_convert_model_fp8_to_bf16, OpsType
from add_safetensors import add_safetensors

from ascend_utils.common.security import get_valid_read_path, get_write_directory, check_number
from example.common.utils import SafeGenerator, ArgumentParser, StringArgumentValidator, MAX_JSON_LENGTH, MAX_KEY_LENGTH
from msmodelslim.tools.copy_config_files import copy_config_files, modify_config_json
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlierConfig, AntiOutlier
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
from msmodelslim.tools.logger import set_logger_level


# 量化过程

class quantization:
    def __init__(self, **kwargs):
        # 实例化hook注册器
        self.hook_registry = HookRegistry()
        # 注册这些函数到对应的hook点
        self.hook_registry.register("preprocess", "A", self.preprocess_strategy_a)
        self.hook_registry.register("modelconvert", "deepseekv2",self.convert_model)
        self.hook_registry.register("postquantization", "deepseekv2", self.add_safetensors_func)

    ### ------------- Hook函数 -------------  ###
    # 数据预处理策略 A
    def preprocess_strategy_a(self,data):
        print("执行预处理策略 A")

    ## -- 下列特殊过程都属于 deepseekv2 -- ##
    # 模型转换函数
    def convert_model(self, model, model_path, args):
        auto_convert_model_fp8_to_bf16(model, model_path, OpsType.get_ops_type(args.from_bf16, args.from_fp8)) 
        return model    
    # add_safetensors函数
    def add_safetensors_func(self, model_path, save_path):
        add_safetensors(org_paths=model_path, target_dir=save_path, safetensors_prefix="mtp_float",
                        max_file_size_gb=5, prefix="model.layers.61.")
        return model
    
    def quant_process(self, agrs, **kwargs):
        set_logger_level("info")
        # 显示整个量化过程各个步骤的进度条
        pbar = tqdm(total=5, position=0, desc="Total Process")
        # todo  trust_remote_code这个参数在多个位置出现，  get_auto_config  get_tokenizer_from_pretrained,get_model_from_pretrained

        


        safe_generator = SafeGenerator()
        auto_config = safe_generator.get_auto_config(args.customized_config.model_path, trust_remote_code=args.trust_remote_code)
        # Set model type to deepseekv2 because we only support deepseekv2 now,
        # but v3's architecture is same as v2 without mtp layers so that we can reuse
        auto_config.model_type = args.model_type
        # Disable use cache because we don't need to use cache, otherwise it will use too much device memory then cause OO        # deepseek

            

        #  todo  补充一下tokenizer的额外参数
        tokenizer_args = args.get("tokenizer_args", {})
        tokenizer = safe_generator.get_tokenizer_from_pretrained(pretrained_model_name_or_path=args.customized_config.model_path,
                                                      args.specific.tokenizer_cfg)

        model =  safe_generator.get_model_from_pretrained(pretrained_model_name_or_path=args.customized_config.model_path,
                                                   args.specific.model_cfg)
        # 执行后处理策略（根据入参）
        
        postModelLoad = self.hook_registry.get("modelconvert", auto_config.model_type)
        if postModelLoad:
            model = postModelLoad(model, args.customized_config.model_path, args)
        

        pbar.update(1)

     
    
        # 离群值抑制校准集路径
        with open(args.anti_dataset, "r") as file:
            anti_prompt = json.load(file)
        # 量化校准集路径
        with open(args.calib_dataset, "r") as file:
            calib_prompt = json.load(file)
        anti_data = get_calib_dataset_batch(tokenizer, anti_prompt, args.batch_size, device=model.device)
        calib_data=get_calib_dataset_batch(tokenizer, calib_prompt, args.batch_size, device=model.device) 
        if args.specific.anti_cfg:
            anti_outlier = AntiOutlier(model, calib_data=anti_data, cfg=args.specific.anti_cfg)
        anti_outlier.process()
        pbar.update(1)



        if args.use_fa_quant:
                args.specific.calib_config = args.specific.calib_config.fa_quant(fa_amp=args.fa_amp)

        if self.device_type == "npu":
        # 如果使用npu进行量化需开启二进制编译，避免在线编译算子
            torch.npu.set_compile_mode(jit_compile=False)

        # todo check 这部分option代码是否需要保留，来源 quant_gpt_neox.py
        # option = {}
        # option["NPU_FUZZY_COMPILE_BLACKLIST"] = "ReduceProd"
        # torch.npu.set_option(option)

        calibrator = Calibrator(model, args.specific.calib_config, calib_data=calib_data)
        calibrator.run()
        pbar.update(1)

        calibrator.save(args.save_path,
                        json_name="quant_model_description_w8a8_dynamic.json",
                        safetensors_name="quant_model_weight_w8a8_dynamic.safetensors",
                        save_type=["safe_tensor"],
                        part_file_size=args.part_file_size)

        custom_hooks = {
            'config.json': functools.partial(modify_config_json, custom_hook=custom_hook)
        }
        copy_config_files(input_path=args.customized_config.model_path, output_path=args.save_path, quant_config=args.specific.calib_config,
                        custom_hooks=custom_hooks)

        safe_generator.modify_config(args.customized_config.model_path, save_directory, auto_config.torch_dtype,
                    args.quant_type, args)
        safe_generator.copy_tokenizer_files(args.customized_config.model_path, args.save_path)
        pbar.update(1)


        # deepseekv2  add safetensors
        postQuantization = self.hook_registry.get("postquantization", args.model_type)
        if  postQuantization:
            postQuantization(model, args.customized_config.model_path, args.save_path)
        pbar.update(1)

   


### ------------- Hook结构体定义用于后续注册某些模型单独跑的特殊过程-------------  ###
class HookRegistry:
    def __init__(self):
        # 用字典存储每个钩子点的策略函数
        self.functions = {}

    def register(self, hook_name, function_name, func):
        # 注册函数到指定钩子点
        self.functions.setdefault(hook_name, {})[function_name] = func

    def get(self, hook_name, function_name):
        # 获取钩子点对应的策略函数
        return self.functions.get(hook_name, {}).get(function_name)
    


def custom_hook(model_config):
    model_config["mla_quantize"] = "w8a8"
    model_config["quantize"] = "w8a8_dynamic"
    model_config["moe_quantize"] = "w4a8_dynamic"
    model_config["model_type"] = "deepseekv2"


def get_calib_dataset_batch(model_tokenizer, calib_list, batch_size, max_len=512, device="npu"):
    calib_dataset = []

    def truncate_strings(strings: list[str], max_len=max_len) -> list[str]:
        result = []
        for s in strings:
            current = s
            while True:
                # 截断前 512 字符作为一个块
                chunk = current[:max_len]
                result.append(chunk)
                # 剩余部分继续处理
                current = current[max_len:]
                # 没有剩余内容时结束循环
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

def parse_args():
    args = [] # 接受参数接口
    args.customized_config.model_path = get_valid_read_path(args.customized_config.model_path, is_dir=True, check_user_stat=False)
    args.save_path = get_write_directory(args.save_path, write_mode=0o750)
    args.anti_dataset = get_valid_read_path(args.anti_dataset, is_dir=False, check_user_stat=False)
    args.calib_dataset = get_valid_read_path(args.calib_dataset, is_dir=False, check_user_stat=False)

    check_number(args.batch_size, int, 1, 16, "batch_size")
    return args





