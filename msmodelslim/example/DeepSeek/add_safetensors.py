# Copyright Huawei Technologies Co., Ltd. 2025. All rights reserved.
import json
import os
import glob
import re
import argparse
from tqdm import tqdm
from safetensors import safe_open
from safetensors.torch import save_file

from convert_fp8_to_bf16 import weight_dequant

from ascend_utils.common.security import json_safe_load, json_safe_dump, get_valid_read_path, check_int, check_character
from msmodelslim import logger as msmodelslim_logger


from dataclasses import dataclass, field
import torch

@dataclass
class AddTensorsConfig:
    """
    org_paths (str): 原始模型safetensors文件所在目录路径
    target_dir (str): 目标量化模型目录路径
    safetensors_prefix (str): 新生成的safetensors文件的前缀名
    max_file_size_gb (float): 单个safetensors文件的最大大小(GB)，默认5GB
    tensor_prefix (str): 只添加指定前缀的tensor，默认None表示添加所有tensor
    should_quant (bool, optional): 是否量化tensor_prefix对应tensor，当前仅支持W8A8动态量化
    """

    org_paths: str
    target_dir: str
    safetensors_prefix: str
    max_file_size_gb: int
    tensor_prefix: str 
    should_quant: bool = field(default=False)

    def __post_init__(self):
        # 路径校验（提前失败，避免后续无效操作）
        self.org_paths = get_valid_read_path(self.org_paths, is_dir=True, check_user_stat=False)
        self.target_dir = get_valid_read_path(self.target_dir, is_dir=True, check_user_stat=False)
        
        # 类型校验
        check_int(self.max_file_size_gb, min_value=0)
        check_character(self.tensor_prefix)
        check_character(self.safetensors_prefix)



def weight_quant(tensor: torch.Tensor):
    qmax = 127.0
    abs_max = torch.abs(tensor).max(dim=1, keepdim=True)[0]  # [rows, 1]
    scale = abs_max / qmax  # [rows, 1]
    quantized = torch.round(tensor / scale)
    quantized = torch.clamp(quantized, -qmax, qmax)
    return quantized.to(torch.int8), scale.to(tensor.dtype)


def find_file_with_pattern(target_dir, pattern):
    """查找目录下的符合pattern的文件"""
    pattern = os.path.join(target_dir, pattern)
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"can't find {pattern} in {target_dir}")
    if len(files) > 1:
        raise ValueError(f"find mutiple json files")
    return files[0]


def calculate_tensor_size(tensor):
    # 计算单个张量的总字节数
    return tensor.numel() * tensor.element_size()


def get_weight_map(float_index_path):
    org_data = json_safe_load(float_index_path)
    return org_data.get("weight_map", {})


def get_tensor(tensor_name, safetensor_path, weight_map):
    filename = weight_map[tensor_name]
    file_path = os.path.join(safetensor_path, filename)
    with safe_open(file_path, framework="pt", device="cpu") as f:
        if tensor_name in f.keys():
            tensor = f.get_tensor(tensor_name)
        else:
            raise KeyError(f"tensor {tensor_name} not found in {file_path}")
    return tensor


def get_prefix(name, last_index=-1):
    key_list = name.split(".")[:last_index]
    return ".".join(key_list)


def tensor_should_quantize(tensor_name, cfg):
    """判断输入tensor是否需要被量化"""
    if not cfg.should_quant:
        return False
    if 'layernorm' in tensor_name:
        return False
    if not ('self_attn' in tensor_name or 'experts' in tensor_name):
        return False
    if tensor_name in (
            f'{cfg.tensor_prefix}self_attn.kv_b_proj.weight',
    ):
        return False
    return True


def add_safetensors(cfg: AddTensorsConfig):
    """
    将原始模型张量添加到量化模型，支持分文件保存和权限控制
    
    Args:
        cfg: 配置参数实例
    """

    quant_type_lower = "w8a8_dynamic" if cfg.should_quant else "float"
    # 验证输入输出路径
    org_paths = cfg.org_paths
    target_dir = cfg.target_dir
    index_path = find_file_with_pattern(target_dir, "quant_model_weight_*.index.json")
    desc_path = find_file_with_pattern(target_dir, "quant_model_description_*.json")

    msmodelslim_logger.info(f"find file in target_dir: \nindex: {index_path}\ndescription: {desc_path}")

    float_index_path = find_file_with_pattern(org_paths, "*.index.json")
    msmodelslim_logger.info(f"find index file in org_path: \n{float_index_path}")

    weight_map = get_weight_map(float_index_path)

    
    index_data = json_safe_load(index_path)
    desc_data = json_safe_load(desc_path)
    if "metadata" not in index_data:
        index_data["metadata"] = {}
    if "weight_map" not in index_data:
        index_data["weight_map"] = {}
    current_total_size = index_data.get("metadata", {}).get("total_size", 0)
    tensor_names = weight_map.keys()

    if cfg.tensor_prefix:
        tensor_names = [name for name in tensor_names if name.startswith(cfg.tensor_prefix)]

    max_file_size = cfg.max_file_size_gb * (1024 ** 3) 
    current_file_size = 0
    new_data = {}
    file_count = 0


    def _flash_tensors():
        nonlocal new_data
        nonlocal current_file_size
        nonlocal file_count

        if not new_data:
            return
        file_name = f"{cfg.safetensors_prefix}-{quant_type_lower}-{file_count + 1}.safetensors"
        ori_mask = os.umask(0o377)
        save_file(new_data, os.path.join(target_dir, file_name))
        os.umask(ori_mask)
        # 更新索引
        for name in new_data.keys():
            index_data["weight_map"][name] = file_name
        new_data = {}
        current_file_size = 0
        file_count += 1
    
    
    def _add_tensor(name, quant_type, quant_tensor):
        nonlocal current_file_size
        nonlocal current_total_size

        tensor_size = calculate_tensor_size(quant_tensor)
        current_total_size += tensor_size
        # 如果当前文件大小超过限制，保存当前文件并开始新文件
        if current_file_size + tensor_size > max_file_size:
            _flash_tensors()
        new_data[name] = quant_tensor
        desc_data[name] = quant_type
        current_file_size += tensor_size
    

    for tensor_name in tqdm(tensor_names):
        if "weight_scale_inv" in tensor_name:
            continue

        tensor = get_tensor(tensor_name, org_paths, weight_map)
        mod_name = get_prefix(tensor_name)
        scale_inv_name = mod_name + ".weight_scale_inv"
        if scale_inv_name in tensor_names:
            try:
                weight_scale_inv = get_tensor(mod_name + ".weight_scale_inv", org_paths, weight_map)
                tensor = weight_dequant(tensor, weight_scale_inv)

            except KeyError:
                msmodelslim_logger.warning(f"{mod_name + '.weight_scale_inv'} not found in org_paths, \
                                           skip convert {mod_name} from fp8 to bf16")

        if tensor_should_quantize(tensor_name, cfg):
            tensor, scale = weight_quant(tensor)
            _add_tensor(tensor_name, 'W8A8_DYNAMIC', tensor)
            _add_tensor(tensor_name + '_scale', 'W8A8_DYNAMIC', scale)
            _add_tensor(tensor_name + '_offset', 'W8A8_DYNAMIC', torch.zeros_like(scale))
        else:
            _add_tensor(tensor_name, 'FLOAT', tensor)

    # 保存最后一个文件
    _flash_tensors()


    index_data["metadata"]["total_size"] = current_total_size
    json_safe_dump(index_data, index_path, indent=4)
    json_safe_dump(desc_data, desc_path, indent=4)
    msmodelslim_logger.info("add success!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='添加新的safetensors文件到现有模型')
    parser.add_argument('--quant_dir',type=str, help='量化模型文件所在目录')
    parser.add_argument('--float_dir',type=str, help='浮点safetensors文件所在目录')
    parser.add_argument("--tensor_prefix",type=str, default='', help="张量名称前缀过滤, 如 model.layers.61.")
    parser.add_argument("--safetensors_prefix",type=str, default='', help="保存safetensor的名称前缀, 如 mtp")
    parser.add_argument("--should_quant", action="store_true", help="选择量化指定的tensor")
    parser.add_argument("--max_file_size_gb",type=int, default=5, help="保存文件最大GB")
    
    args = parser.parse_args()
    
    config = AddTensorsConfig(
        org_paths=args.float_dir,
        target_dir=args.quant_dir,
        safetensors_prefix=args.safetensors_prefix,
        max_file_size_gb=args.max_file_size_gb, 
        tensor_prefix=args.tensor_prefix,
        should_quant=args.should_quant
        )
    add_safetensors(config)


def weight_quant(tensor: torch.Tensor):
    qmin, qmax = -128.0, 127.0  # int8范围

    # 计算每层的最小值和最大值
    min_val = tensor.min(dim=1, keepdim=True)[0]  # [rows, 1]
    max_val = tensor.max(dim=1, keepdim=True)[0]  # [rows, 1]

    # 计算缩放因子（确保不为零）
    scale = (max_val - min_val) / (qmax - qmin)
    scale = torch.max(scale, torch.tensor(1e-8, device=tensor.device))  # 防止除零

    # 计算偏移量（四舍五入为整数）
    offset = qmin - torch.round(min_val / scale)
    offset = torch.clamp(offset, qmin, qmax)  # 确保offset在有效范围内

    # 量化
    quantized = torch.round(tensor / scale + offset)
    quantized = torch.clamp(quantized, qmin, qmax)  # 裁剪到int8范围

    # 反量化验证（可选）
    # dequantized = (quantized - offset) * scale

    return quantized.to(torch.int8), scale.to(tensor.dtype), offset.to(torch.int32)

def weight_quant(tensor: torch.Tensor):
    qmax = 127.0
    abs_max = torch.abs(tensor).max(dim=1, keepdim=True)[0]  # [rows, 1]
    scale = abs_max / qmax  # [rows, 1]
    quantized = torch.round(tensor / scale)
    quantized = torch.clamp(quantized, -qmax, qmax)
    return quantized.to(torch.int8), scale.to(tensor.dtype)