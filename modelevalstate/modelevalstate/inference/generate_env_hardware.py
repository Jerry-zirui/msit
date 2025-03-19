# -*- coding: utf-8 -*-
# Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import json
import subprocess
import functools
from pathlib import Path


class Utils:
    @staticmethod
    def save_dict_data(dict_data: dict, save_file_path):
        with open(save_file_path, "w") as f:
            json.dump(dict_data, f)

    @staticmethod
    def dump_env_info(save_file_path: Path):
        """
        保存环境变量信息
        """
        all_env_keys = [
            {'key': 'atb_llm_razor_attention_enable', 'default': 0},
            {'key': 'atb_llm_razor_attention_rope', 'default': 0},
            {'key': 'bind_cpu', 'default': 1},
            {'key': 'atb_llm_lcoc_enable', 'default': 0},
            {'key': 'lccl_deterministic', 'default': 0},
            {'key': 'hccl_deterministic', 'default': 0},
            {'key': 'atb_matmul_shuffle_k_enable', 'default': 1},
            {'key': 'mies_use_mb_swapper', 'default': 0},
            {'key': 'mies_pecompute_threshold', 'default': 0.5},
            {'key': 'mies_tokenizer_sliding_window_size', 'default': 0}
        ]

        res_dict = {}
        for data in all_env_keys:
            key, dft = data['key'], data['default']
            value = os.getenv(key.upper(), dft)
            res_dict[key] = type(dft)(value)
        Utils.save_dict_data(res_dict, save_file_path.joinpath("env.json"))

    @staticmethod
    def dump_hardware_info(save_file_path: Path):
        """
        保存硬件信息
        """
        cpu_count = subprocess.run('grep -c processor /proc/cpuinfo', shell=True, capture_output=True).stdout.decode()
        cpu_mem = subprocess.run('grep MemAvailable /proc/meminfo | awk \'{print $2}\'', shell=True, capture_output=True).stdout.decode()
        chip_type = subprocess.run(
            'npu-smi info -t board -i 0 -c 0 | grep "Chip Type" | awk \'{printf $4}\'', shell=True, capture_output=True).stdout.decode()
        chip_name = subprocess.run(
            'npu-smi info -t board -i 0 -c 0 | grep "Chip Name" | awk \'{printf $4}\'', shell=True, capture_output=True).stdout.decode()
        # 总显存
        hbm_capacity = subprocess.run(
            'npu-smi info -t usages -i 0 -c 0 | grep "HBM Capacity(MB)" | awk \'{printf $4}\'', shell=True, capture_output=True).stdout.decode()
        # 已使用显存
        hbm_usage_rate = subprocess.run(
            'npu-smi info -t usages -i 0 -c 0 | grep "HBM Usage Rate(%)" | awk \'{printf $5}\'', shell=True, capture_output=True).stdout.decode()
        # 可用显存
        hbm_available = int(hbm_capacity) * (100 - int(hbm_usage_rate)) / 100

        res_dict = {
            'cpu_count': int(cpu_count),
            'cpu_mem': int(float(cpu_mem) / 2 ** 10),  # Kb -> Mb
            'soc_name': chip_type + chip_name,
            'npu_mem': int(hbm_available)
        }
        Utils.save_dict_data(res_dict, save_file_path.joinpath("hardware.json"))

