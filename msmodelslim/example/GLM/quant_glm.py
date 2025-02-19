# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
import os
import sys
import json
import argparse
import torch
import torch_npu
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from msmodelslim.pytorch.llm_ptq.anti_outlier import AntiOutlierConfig, AntiOutlier
from msmodelslim.pytorch.llm_ptq.llm_ptq_tools import Calibrator, QuantConfig
from msmodelslim import set_logger_level
set_logger_level("INFO")
from example.common.utils import SafeGenerator


# 混合校准集解析
def get_anti_dataset(tokenizer, anti_dict, device="npu"):
    anti_dataset = []
    max_len = 0
    anti_list = [anti_dict['prompt']]
    for anti_data in anti_list:
        inputs = tokenizer(anti_data, return_tensors='pt')
        anti_dataset.append(inputs.data['input_ids'].to(device))
        max_len = max(max_len, inputs.data['input_ids'].shape[1])
    for i in range(len(anti_dataset)):
        anti_dataset[i] = F.pad(anti_dataset[i], (0, max_len - anti_dataset[i].shape[1]), value=0)
    return torch.cat(anti_dataset)

def get_calib_dataset(tokenizer, calib_dict, device="npu"):
    calib_dataset = []
    calib_list = [calib_dict['prompt']]
    for calib_data in calib_list:
        inputs =tokenizer(calib_data, return_tensors='pt').to(device)
        calib_dataset.append([inputs.data['input_ids']])
    return calib_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len_out", default=100, type=int, help="The length of the LLM output sequence")
    parser.add_argument("--model_path", type=str, default="", help="The path to the bf16 model")
    parser.add_argument("--device_type", type=str, default="npu", help="The device type")
    parser.add_argument("--batch_size", default=5, type=int, help="The batch size for the calibration dataset")
    parser.add_argument("--w_bit", type=int, default=8, help="The weight bit")
    parser.add_argument("--a_bit", type=int, default=8, help="The activation bit")
    parser.add_argument("--use_kvcache_quant", type=bool, default=True, help="The flag to enable kvcache quantization")
    parser.add_argument("--calibrator_dataset_path", default=None, type=str, help="The path to the calibration dataset")
    parser.add_argument("--anti_outlier_dataset_path", default=None, type=str, help="The path to the anti-outlier dataset")
    parser.add_argument("--select_act_method", default=2, type=int, help="The activation quantization method")
    parser.add_argument("--select_anti_method", default="m4", type=str, help="The anti-outlier method")
    parser.add_argument("--select_disable_level", default="L0", type=str, help="The disable level")
    parser.add_argument("--select_disable_layer_start", default=0, type=int, help="The start layer to disable")
    parser.add_argument("--select_disable_layer_end", default=39, type=int, help="The end layer to disable")
    parser.add_argument("--save_directory", default=None, type=str, help="The path to save the quantizated model weights")
    args = parser.parse_args()
    checker = SafeGenerator()
    
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path = args.model_path, 
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path = args.model_path,
        torch_dtype = 'auto',
        trust_remote_code=True
    ).to(args.device_type)
    
    with open(args.anti_outlier_dataset_path, 'r') as f:
        anti_prompts = json.load(f)
    with open(args.calibrator_dataset_path, 'r') as f:
        calib_prompts = json.load(f)
        
    anti_dataset = []
    for anti_prompt in anti_prompts:
        tokenizer_anti_prompt = get_anti_dataset(tokenizer, anti_prompt, args.device_type)
        anti_dataset.append([tokenizer_anti_prompt])
    
    calib_dataset = []
    for clib_prompt in calib_prompts:
        tokenizer_calib_prompt = get_calib_dataset(tokenizer, clib_prompt, args.device_type)
        calib_dataset += (tokenizer_calib_prompt)
        
    anti_config = AntiOutlierConfig(anti_method=args.select_anti_method, dev_type=args.device_type)
    anti_outlier = AntiOutlier(model, calib_data=anti_dataset, cfg=anti_config)
    anti_outlier.process()
    
    disable_names = [f"transformer.encoder.layers.{i}.mlp.dense_4h_to_h" 
                     for i in range(args.select_disable_layer_start, args.select_disable_layer_end)]
    
    quant_config = QuantConfig(
        a_bit = args.w_bit,
        w_bit= args.a_bit,
        disable_names = disable_names,
        dev_type= args.device_type,
        act_method=args.select_act_method,
        pr=1.0,
        w_sym=True,
        mm_tensor=False,
        use_kvcache_quant=args.use_kvcache_quant
    )
    
    calibrator = Calibrator(model, quant_config, calib_data=calib_dataset, disable_level=args.select_disable_level)
    calibrator.run()
    calibrator.save(args.save_directory, save_type=["safe_tensor", "numpy"])
    
    auto_config = checker.get_config_from_pretrained(args.model_path, trust_remote_code=True)
    checker.modify_config(args.model_path, args.save_directory, auto_config.torch_dtype, "w8a8c8", args)
    checker.copy_tokenizer_files(args.model_path, args.save_directory)
    
    print("testing quantized weights...")
    test_prompt = "Common sense and answers\n\nQuestion: How to learn a new language\nFactual answer:"
    test_inputs = tokenizer(test_prompt, return_tensors='pt')
    print("model is inferencing...")
    model = model.to(args.device_type)
    model.eval()
    generate_ids = model.generate(
        test_inputs.input_ids.to(args.device_type),
        attention_mask=test_inputs.attention_mask.to(args.device_type),
        max_length=args.seq_len_out,
    )
    
    res = tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    for idx, item in enumerate(res):
        print(item)


if __name__ == "__main__":
    torch.npu.set_compile_mode(jit_compile=False)
    option = {}
    option['NPU_FUZZY_COMPILE_BLACKLIST'] = 'ReduceProd'
    torch.npu.set_option(option)
    main()  
    