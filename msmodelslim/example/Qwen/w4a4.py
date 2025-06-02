# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import os
import sys
import argparse
import functools
import json


import torch
import torch_npu


current_directory = os.path.dirname(os.path.abspath(__file__))
parent_directory = os.path.abspath(os.path.join(current_directory, '..', ".."))
sys.path.append(parent_directory)

from ascend_utils.common.security import get_valid_read_path, get_write_directory, check_number
from example.common.utils import SafeGenerator
from msmodelslim.tools.copy_config_files import copy_config_files, modify_config_json
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
from msmodelslim.tools.logger import set_logger_level


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, help="The path of float model and tokenizer"),
    parser.add_argument('--save_path', type=str, help="The path to save quant model"),
    parser.add_argument('--layer_count', type=int, default=0, help="Layer count when loading model")
    parser.add_argument('--calib_dataset', type=str, default="../common/wiki.jsonl",
                        help="The calib data for calibration")
    parser.add_argument('--batch_size', type=int, default=4, help="Batch size for anti and calibration")
    parser.add_argument('--mindie_format', action="store_true", help="Compatible with quantization formats \
                        supported by before 2.1.RC1 version of MindIE")
    parser.add_argument('--eval', action="store_true")
    return parser.parse_args()


def custom_hook(model_config):
    model_config["quantize"] = "w4a4_dynamic"


def get_calib_dataset_batch(model_tokenizer, calib_list, batch_size, device="npu"):
    calib_dataset = []
    calib_list = [calib_list[i:i + batch_size] for i in range(0, len(calib_list), batch_size)]
    for calib_data in calib_list:
        inputs = model_tokenizer(calib_data, return_tensors='pt', padding=True).to(device)
        calib_dataset.append(
            [value.to(device) for key, value in inputs.data.items() if isinstance(value, torch.Tensor)])
    return calib_dataset


def set_initialized_submodules(model, state_dict_keys):
    """
    Sets the `_is_hf_initialized` flag in all submodules of a given model when all its weights are in the loaded state
    dict.
    """
    state_dict_keys = set(state_dict_keys)
    not_initialized_submodules = {}
    for module_name, module in model.named_modules():
        if module_name == "":
            # When checking if the root module is loaded there's no need to prepend module_name.
            module_keys = set(module.state_dict())
        else:
            module_keys = {f"{module_name}.{k}" for k in module.state_dict()}
        if module_keys.issubset(state_dict_keys):
            module._is_hf_initialized = True
        else:
            not_initialized_submodules[module_name] = module
    return not_initialized_submodules


def main():
    args = parse_args()
    set_logger_level("info")
    # 显示整个量化过程各个步骤的进度条

    model_path = args.model_path
    batch_size = args.batch_size

    save_path = get_write_directory(args.save_path, write_mode=0o750)
    check_number(batch_size, int, 1, 16, "batch_size")

    safe_generator = SafeGenerator()
 
    config = safe_generator.get_config_from_pretrained(model_path=model_path, 
                                                       trust_remote_code=True)
    num_layer = config.num_hidden_layers
    if args.layer_count < 0 or args.layer_count > num_layer:
        raise ValueError(
            f"Invalid value for parameter layer_count: {args.layer_count}."
            f"Must be between 0 and {num_layer}."
        )
    # Set layer count to 0 means use all layers, otherwise it will only use the first layer_count layers
    config.num_hidden_layers = args.layer_count if args.layer_count != 0 else config.num_hidden_layers

    # Disable use cache because we don't need to use cache, otherwise it will use too much device memory then cause OOM
    config.use_cache = False

    tokenizer = safe_generator.get_tokenizer_from_pretrained(model_path=model_path,
                                                             config=config,
                                                             trust_remote_code=True,
                                                             use_fast=True,
                                                             add_eos_token=True)

    model = safe_generator.get_model_from_pretrained(model_path=model_path,
                                                     config=config,
                                                     trust_remote_code=True,
                                                     device_map="auto",
                                                     torch_dtype="auto",
                                                     attn_implementation='eager')

    calib_dataset_path = get_valid_read_path(args.calib_dataset, "jsonl", is_dir=False)
    calib_prompt = []
    with open(calib_dataset_path, "r", encoding="utf-8") as file:
        lines = file.readlines()
        for line in lines:
            calib_prompt.append(json.loads(line)['inputs_pretokenized'])
    dataset_calib = get_calib_dataset_batch(tokenizer, calib_prompt, batch_size, model.device)

    disable_names = []

    quant_config = QuantConfig(
        a_bit=4,
        w_bit=4,
        disable_names=disable_names,
        dev_type='npu',
        dev_id=model.device.index,
        act_method=1,
        pr=1.0,
        w_sym=True,
        mm_tensor=False,
        is_dynamic=True
    )

    calibrator = Calibrator(model, 
                            quant_config, 
                            calib_data=dataset_calib, 
                            disable_level="L0",
                            mix_cfg={"*.o_proj":"w8a8_dynamic",
                                     "*.down_proj":"w8a8_dynamic",
                                     })
    calibrator.run()

    if args.mindie_format:
        quant_model_description_json_name = "quant_model_description_w4a4_dynamic.json"
    else:
        quant_model_description_json_name = "quant_model_description.json"
    calibrator.save(save_path,
                    json_name=quant_model_description_json_name,
                    safetensors_name="quant_model_weight_w4a4_dynamic.safetensors",
                    save_type=["safe_tensor"],
                    part_file_size=4)

    # custom_hooks = {
    #     'config.json': functools.partial(modify_config_json, custom_hook=custom_hook)
    # }
    # copy_config_files(input_path=model_path, output_path=save_path, quant_config=quant_config,
    #                   mindie_format=args.mindie_format, custom_hooks=custom_hooks)
    if args.eval:
        from precision_tool import PrecisionTest
        tester = PrecisionTest(model, tokenizer, "boolq", 1, "npu")
        tester.test()
        tester = PrecisionTest(model, tokenizer, "ceval_5_shot", 1, "npu")
        tester.test()
        model.config.use_cache = True
        import lm_eval
        from lm_eval.models.huggingface import HFLM
        hflm = HFLM(model, tokenizer=tokenizer, batch_size=100)
        results = lm_eval.simple_evaluate(hflm, 
                                          tasks=["gsm8k"], 
                                          num_fewshot=0, 
                                          log_samples=True,
                                          batch_size=100,
                                          gen_kwargs="max_gen_toks=512")
        print(results)
if __name__ == "__main__":
    main()
