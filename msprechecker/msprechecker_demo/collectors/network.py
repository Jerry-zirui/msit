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
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

from msguard.security import checkoutput_s, open_s

from .base import BaseCollector
from ..utils import get_npu_count, get_current_ip_and_addr, extract_info_from_rank_table

import os
import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor

from .base import BaseCollector
from ..utils import get_npu_count


class HCCLCollector(BaseCollector):
    COMMON_CMD_TEMPLATE = "hccn_tool -i {device} {option} -g"
    HCCN_OPTIONS_TO_REGEX = {
        "ip": re.compile(r"ipaddr:([\d.]+)", re.IGNORECASE),
        "netdetect": re.compile(r"netdetect address:\s*([\d.]+)", re.IGNORECASE),
        "net_health": re.compile(r"net health status:\s*(\w+)", re.IGNORECASE),
        "gateway": re.compile(r"gateway:\s*([\d.]+)", re.IGNORECASE),
        "lldp": re.compile(r"Ifname: ([\w/:.]+)", re.IGNORECASE),
        "link": re.compile(r"link status: (\w+)", re.IGNORECASE),
        "tls":  re.compile(r"tls switch\[(\d)\]", re.IGNORECASE)
    }

    def _run_hccn_cmd(self, option: str, device: int) -> str:
        regex = self.HCCN_OPTIONS_TO_REGEX[option]
        command = self.COMMON_CMD_TEMPLATE.format(device=device, option="-" + option)
        output = None
        try:
            output = subprocess.check_output(
                shlex.split(command), stderr=subprocess.STDOUT, text=True
            )
        except Exception:
            return output

        m = regex.search(output)
        if m:
            return m.group(1)

        return None

    # def _run_ping_test(self, src_device_id: int, dst_device_ip: str) -> bool:
    #     command = f"hccn_tool -i {src_device_id} -ping -g address {dst_device_ip}"
    #     try:
    #         subprocess.check_call(
    #             shlex.split(command), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, timeout=2
    #         )
    #     except Exception:
    #         return False

    #     return True

    def collect(self):
        npu_count = get_npu_count()
        max_workers = max(npu_count * len(self.HCCN_OPTIONS_TO_REGEX), os.cpu_count())

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            option_to_futures = {option: [executor.submit(self._run_hccn_cmd, option, device) for device in range(npu_count)] for option in self.HCCN_OPTIONS_TO_REGEX}
            metric = {option: [future.result() for future in futures] for option, futures in option_to_futures.items()}

        # max_ping_workers = 8
        # with ThreadPoolExecutor(max_workers=max_ping_workers) as executor:
        #     remote_device_ips = metric['netdetect']
        #     device_to_futures = {devid: [executor.submit(self._run_ping_test, devid, remote_device_ip) for remote_device_ip in remote_device_ips] for devid in range(npu_count)}
        #     metric['ping'] = {devid: [future.result() for future in futures] for devid, futures in device_to_futures.items()}

        return metric

# class HCCLCollector(BaseCollector):
#     HCCN_COMMANDS = {
#         "lldp": ("hccn_tool -i {device} -lldp -g", re.compile(r"Ifname: ([\w+//:]+)")),
#         "link": ("hccn_tool -i {device} -link -g", re.compile(r"link status: (\w+)")),
#         "tls": ("hccn_tool -i {device} -tls -g", re.compile(r"tls switch\[(\d)\]"))
#     }
#     NPU_COUNT = get_npu_count()

#     def __init__(self, rank_table_file: str):
#         self.rank_table_file = rank_table_file
    
#     def collect(self):
#         if shutil.which("hccn_tool") is None:
#             return {"lldp": {}, "link": {}, "tls": {}, "ping": {}}

#         metrics = self._collect_device_metrics()
#         metrics["ping"] = self._collect_ping_metrics()
#         return metrics
    
#     def _run_hccn_cmd(self, cmd: str, device: int) -> str:
#         command_template, regex = self.HCCN_COMMANDS[cmd]
#         command = command_template.format(device=device)
#         output = checkoutput_s(
#             command, stderr=subprocess.STDOUT, text=True
#         )
#         match = regex.search(output)
#         return match.group(1) if match else output

#     def _collect_device_metrics(self):
#         results = {cmd: {} for cmd in self.HCCN_COMMANDS}
#         max_workers = self.NPU_COUNT * len(self.HCCN_COMMANDS)
        
#         with ThreadPoolExecutor(max_workers=max_workers) as executor:
#             future_to_metric = {}
            
#             for cmd in self.HCCN_COMMANDS:
#                 for device in range(self.NPU_COUNT):
#                     future = executor.submit(self._run_hccn_cmd, cmd, device)
#                     future_to_metric[future] = (cmd, device)
            
#             for future in as_completed(future_to_metric):
#                 cmd, device = future_to_metric[future]
#                 results[cmd][device] = future.result()
                
#         return results
    
#     def _run_ping_test(self, src_device_id: int, dst_device_ip: str) -> bool:
#         command = f"hccn_tool -i {src_device_id} -ping -g address {dst_device_ip}"
#         subprocess.check_call(
#             command.split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, timeout=3
#         )
#         return True

#     def _collect_ping_metrics(self):
#         _, current_ip = get_current_ip_and_addr()
#         if current_ip is None:
#             raise RuntimeError("Failed to get current IP address.")
        
#         ip_to_rank_id = extract_info_from_rank_table(self.rank_table_file)
#         if not ip_to_rank_id:
#             raise RuntimeError("Failed to extract server and device information from rank table.")
        
#         if current_ip not in ip_to_rank_id:
#             return {}

#         ip_to_rank_id.pop(current_ip)

#         max_workers = self.NPU_COUNT ** 2
#         with ThreadPoolExecutor(max_workers=max_workers) as executor:
#             futures = {}
#             for local_device_id in range(self.NPU_COUNT):
#                 for _, rank_id_to_device_ip in ip_to_rank_id.items():
#                     for remote_rank_id, remote_device_ip in rank_id_to_device_ip.items():
#                         future = executor.submit(self._run_ping_test, local_device_id, remote_device_ip)
#                         futures[future] = (local_device_id, remote_rank_id)

#             metrics = {}
#             for future, (local_device_id, remote_rank_id) in futures.items():
#                 metrics.setdefault(local_device_id, {})
#                 try:
#                     metrics[local_device_id][remote_rank_id] = future.result()
#                 except Exception:
#                     metrics[local_device_id][remote_rank_id] = False

#         return metrics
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

        if current_ip in ip_to_rank_id:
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
        ret = {'hccl': {}, 'ping': {}}
        if self.rank_table_file:
            ret['hccl'] = HCCLCollector(self.rank_table_file).collect()
            ret['ping'] = PINGCollector(self.rank_table_file).collect()

        return ret
