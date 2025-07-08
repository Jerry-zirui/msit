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

import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor

from ..base import BaseChecker
from ...collectors import RankTableCollector, HCCLCollector
from ...utils import Config, ErrorContainer, get_npu_count, get_current_ip_and_addr, extract_info_from_rank_table


class RankTableChecker(BaseChecker):
    def __init__(self, *, collector=RankTableCollector, config: Config):
        self.config = config
        self.hccl_data = HCCLCollector().collect()
        self.connection = self.get_connection_mode()
        self.ip_to_rank_id = extract_info_from_rank_table(self.config.rank_table)
        super().__init__(collector=collector(config, raw=True))

    @staticmethod
    def get_connection_mode():
        lldp_cmd = "hccn_tool -i 0 -lldp -g"
        try:
            output = subprocess.check_output(
                shlex.split(lldp_cmd), 
                stderr=subprocess.DEVNULL, 
                text=True
            )
        except Exception:
            return None
        
        if not output:
            return None
        
        fields = output.split('\n')
        tlv_desc = 'System Description TLV'
        if tlv_desc not in fields:
            return None
        
        desc_idx = fields.index(tlv_desc)
        if desc_idx >= len(fields):
            return None
        
        route_fields = "Routing"
        fiber_fields = "AscendNPU"
        if route_fields in fields[desc_idx + 1]:
            return "route"
        
        if fiber_fields in fields[desc_idx + 1]:
            return "fiber"
        
        return None

    @staticmethod
    def _create_expect_rule(type, value, reason="", severity="high"):
        return {
            "expected":
                {
                    "type": type,
                    "value": value
                },
            "reason": reason,
            "severtiy": severity
        }

    def get_rules(self):
        _, cur_ip = get_current_ip_and_addr()

        cur_device_info = [
            {
                "device_id": self._create_expect_rule("eq", str(i), reason=f"device_id should be {i}"),
                "device_ip": self._create_expect_rule("eq", ip, reason=f"device_ip should be {ip}")
            }
            for i, ip in enumerate(self.hccl_data['ip'])
        ]
        cur_server_info = {
            "server_id": self._create_expect_rule("eq", cur_ip, reason=f"server_id should be {cur_ip}"),
            "container_ip": self._create_expect_rule("eq", cur_ip, reason=f"container_ip should be {cur_ip}"),
            "device": cur_device_info
        }

        server_list = []
        for ip in self.ip_to_rank_id:
            if ip == cur_ip:
                break

            server_list.append({})

        if len(server_list) == len(self.ip_to_rank_id):
            server_list[-1] = cur_server_info
        else:
            server_list.append(cur_server_info)
        
        return {"server_list": server_list}

    def _run_ping_test(self, src_device_id: int, dst_device_ip: str) -> bool:
        command = f"hccn_tool -i {src_device_id} -ping -g address {dst_device_ip}"
        try:
            subprocess.check_call(
                shlex.split(command), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, timeout=2
            )
        except Exception:
            return False
        
        return True
    
    def _collect_ping_metrics(self):
        _, current_ip = get_current_ip_and_addr()
        if current_ip is None:
            raise RuntimeError("Failed to get current IP address.")
        
        if not self.ip_to_rank_id:
            raise RuntimeError("Failed to extract server and device information from rank table.")
        
        if current_ip in self.ip_to_rank_id:
            self.ip_to_rank_id.pop(current_ip)
        
        npu_count = get_npu_count()

        max_workers = npu_count * npu_count
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for local_device_id in range(npu_count):
                for server_list_idx, (_, rank_id_to_device_ip) in enumerate(self.ip_to_rank_id.items()):
                    for device_idx, (remote_rank_id, remote_device_ip) in enumerate(rank_id_to_device_ip.items()):
                        future = executor.submit(self._run_ping_test, local_device_id, remote_device_ip)
                        futures[future] = (local_device_id, remote_rank_id, server_list_idx, device_idx)

            error_path_to_device_lists = {}
            for future, (local_device_id, remote_rank_id, server_list_idx, device_idx) in futures.items():
                if not future.result():
                    if self.connection == "fiber" and int(remote_rank_id) % npu_count == int(local_device_id):
                        error_path = f"server_list[{server_list_idx}].device[{device_idx}].device_ip"
                        error_path_to_device_lists.setdefault(error_path, [])
                        error_path_to_device_lists[error_path].append(local_device_id)
                    elif self.connection == "route":
                        error_path = f"server_list[{server_list_idx}].device[{device_idx}].device_ip"
                        error_path_to_device_lists.setdefault(error_path, [])
                        error_path_to_device_lists[error_path].append(local_device_id)
            
            for error_path, device_lists in error_path_to_device_lists.items():
                self.errors.append(ErrorContainer(
                    path=error_path,
                    actual="",
                    expected="",
                    reason=f"本机的 {', '.join(map(str, device_lists))} 卡 ping 不通这个 device",
                    severity="high"
                ))

    def check(self):
        if not self.connection:
            return self.errors

        super().check()
        self._collect_ping_metrics()
        return self.errors
