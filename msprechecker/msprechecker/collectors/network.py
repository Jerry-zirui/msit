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
import json
import shutil
import socket
import itertools
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import psutil
from msguard.security import checkoutput_s, open_s

from .base import BaseCollector


def npu_count():
    davinci_path_template = "/dev/davinci{}"

    for device_id in itertools.count(0):
        if not os.path.exists(davinci_path_template.format(device_id)):
            break

    return device_id


def get_current_ip_and_addr():
    for interface, addrs in psutil.net_if_addrs().items():
        if any(interface.startswith(prefix) for prefix in ("docker", "lo")):
            continue
        for addr in addrs:
            if addr.family == socket.AF_INET and not addr.address.startswith("127"):
                return interface, addr.address
    return "", ""


def extract_info_from_rank_table(rank_table_file):
    with open_s(rank_table_file) as f:
        rank_table = json.load(f)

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


class HCCLCollector(BaseCollector):
    HCCN_COMMANDS = {
        "lldp": ("hccn_tool -i {device} -lldp -g", re.compile(r"Ifname: ([\w+//:]+)")),
        "link": ("hccn_tool -i {device} -link -g", re.compile(r"link status: (\w+)")),
        "tls": ("hccn_tool -i {device} -tls -g", re.compile(r"tls switch\[(\d)\]"))
    }
    NPU_COUNT = npu_count()

    def __init__(self, rank_table_file: str):
        self.rank_table_file = rank_table_file
    
    def collect(self):
        if shutil.which("hccn_tool") is None:
            return {"lldp": {}, "link": {}, "tls": {}, "ping": {}}

        metrics = self._collect_device_metrics()
        metrics["ping"] = self._collect_ping_metrics()
        return metrics
    
    def _run_hccn_cmd(self, cmd: str, device: str) -> str:
        command_template, regex = self.HCCN_COMMANDS[cmd]
        command = command_template.format(device=device)
        output = checkoutput_s(
            command, stderr=subprocess.STDOUT, text=True
        )
        match = regex.search(output)
        return match.group(1) if match else output

    def _collect_device_metrics(self):
        results = {cmd: {} for cmd in self.HCCN_COMMANDS}
        max_workers = self.NPU_COUNT * len(self.HCCN_COMMANDS)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_metric = {}
            
            for cmd in self.HCCN_COMMANDS:
                for device in range(self.NPU_COUNT):
                    future = executor.submit(self._run_hccn_cmd, cmd, device)
                    future_to_metric[future] = (cmd, device)
            
            for future in as_completed(future_to_metric):
                cmd, device = future_to_metric[future]
                results[cmd][device] = future.result()
                
        return results
    
    def _run_ping_test(self, src_device_id: str, dst_device_ip: str) -> bool:
        command = f"hccn_tool -i {src_device_id} -ping -g address {dst_device_ip}"
        subprocess.check_call(
            command.split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, timeout=3
        )
        return True

    def _collect_ping_metrics(self):
        _, current_ip = get_current_ip_and_addr()
        if current_ip is None:
            raise RuntimeError("Failed to get current IP address.")
        
        ip_to_rank_id = extract_info_from_rank_table(self.rank_table_file)
        if not ip_to_rank_id:
            raise RuntimeError("Failed to extract server and device information from rank table.")
        
        ip_to_rank_id.pop(current_ip)

        max_workers = self.NPU_COUNT ** 2
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for local_device_id in range(self.NPU_COUNT):
                for _, rank_id_to_device_ip in ip_to_rank_id.items():
                    for remote_rank_id, remote_device_ip in rank_id_to_device_ip.items():
                        future = executor.submit(self._run_ping_test, local_device_id, remote_device_ip)
                        futures[future] = (local_device_id, remote_rank_id)

            metrics = {}
            for future, (local_device_id, remote_rank_id) in futures.items():
                metrics.setdefault(local_device_id, {})
                try:
                    metrics[local_device_id][remote_rank_id] = future.result()
                except Exception:
                    metrics[local_device_id][remote_rank_id] = False

        return metrics


class PINGCollector(BaseCollector):
    PING_COMMAND_TERMPLATE = "ping -c 3 -q -W 2 {}"
    PING_RESULT_PATTERN = re.compile(
        r"rtt min/avg/max/mdev = (?P<min>\d+\.\d+)/(?P<avg>\d+\.\d+)/(?P<max>\d+\.\d+)/(?P<mdev>\d+\.\d+) ms"
    )

    def __init__(self, rank_table_file: str):
        self.rank_table_file = rank_table_file

    def collect(self):
        if shutil.which("ping") is None:
            return {}
        
        _, current_ip = get_current_ip_and_addr()
        if current_ip is None:
            raise RuntimeError("Failed to get current IP address.")
        
        ip_to_rank_id = extract_info_from_rank_table(self.rank_table_file)
        if not ip_to_rank_id:
            raise RuntimeError("Failed to extract server and device information from rank table.")
        
        ip_to_rank_id.pop(current_ip)

        ret = {}
        for remote_ip in ip_to_rank_id:
            output = checkoutput_s(
                self.PING_COMMAND_TERMPLATE.format(remote_ip),
                stderr=subprocess.STDOUT,
                text=True,
                timeout=5
            )
            m = self.PING_RESULT_PATTERN.search(output)

            if not m:
                ret[remote_ip] = output
            else:
                ret[remote_ip] = m.group("avg")

        return ret


class NetWorkCollector:
    def __init__(self, rank_table_file: str):
        self.rank_table_file = rank_table_file

    def collect(self):
        ret = {}
        if self.rank_table_file:
            ret['hccl'] = HCCLCollector(self.rank_table_file).collect()
            ret['ping'] = PINGCollector(self.rank_table_file).collect()

        return ret
