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

import re
import os
import stat
import json
import itertools
import subprocess

from msguard.security import open_s


NPU_DEVICE_MAPPING = {
    'd100': '300',
    'd500': '300I DUO',
    'd801': '800I A1',
    'd802': '800I A2',
    'd803': '800I A3'
}


def get_npu_count():
    davinci_path_template = "/dev/davinci{}"

    for device_id in itertools.count(0):
        device_path = davinci_path_template.format(device_id)
        try:
            f_mode = os.stat(device_path).st_mode
        except Exception:
            break

        if not stat.S_ISCHR(f_mode):
            break

    return device_id


def get_npu_type():
    def extract_from_lspci():
        try:
            output = subprocess.check_output(['lspci'], stderr=subprocess.DEVNULL, text=True)
        except Exception:
            return None, None

        device_pattern = re.compile(r'device\s*(\w+)', re.IGNORECASE)
        device_list = []
        for line in output.split('\n'):
            if 'accelerator' in line:
                m = device_pattern.search(line)
                if not m:
                    return
                device_list.append(m.group(1))
        
        if not device_list:
            return None, None

        if any(device != device_list[0] for device in device_list):
            return None, None
        
        npu_type = device_list[0]
        if npu_type not in NPU_DEVICE_MAPPING:
            return None, None

        return NPU_DEVICE_MAPPING[npu_type], len(device_list)

    def extract_from_npu_smi():
        try:
            output = subprocess.check_output(['npu-smi', 'info'], stderr=subprocess.DEVNULL, text=True)
        except Exception:
            return None, None

        lines = output.split('\n')

        device_list = []
        for i, line in enumerate(lines):
            if not '=' in line:
                continue

            next_line = '' if i + 1 >= len(lines) else lines[i + 1]
            fields = next_line.split()

            if len(fields) < 3:
                continue

            left_bracket = fields[0]
            npu_no = fields[1]
            if left_bracket != '|' or not npu_no.isdigit():
                continue

            npu_type = fields[2]
            device_list.append(npu_type)
        
        if not device_list:
            return None, None

        if any(device != device_list[0] for device in device_list):
            return None, None

        return npu_type, len(device_list)

    return extract_from_lspci() or extract_from_npu_smi()


def extract_info_from_rank_table(rank_table):
    if isinstance(rank_table, str):
        with open_s(rank_table) as f:
            rank_table = json.load(f)
    elif not isinstance(rank_table, dict):
        raise TypeError(f"'rank_table' expected to be str and dict. Got {type(rank_table).__name__} instead.")

    ip_to_rank_id = {}
    for server in rank_table.get("server_list", []):
        server_id = server["server_id"]

        rank_id_to_device_ip = {}
        ip_to_rank_id[server_id] = rank_id_to_device_ip
    
        for device in server.get("device", []):
            rank_id = device.get("rank_id")
            device_ip = device.get("device_ip")
            rank_id_to_device_ip[rank_id] = device_ip

    return ip_to_rank_id
