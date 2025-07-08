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

from .base import BaseChecker
from ..utils import Config, get_current_ip_and_addr, extract_info_from_rank_table, ErrorContainer, ErrorSeverity


# class RankTableChecker(BaseChecker):
#     def __init__(self, config: Config):
#         self.rank_table_path = config.rank_table

#     def check(self, collected_data):
#         errors = []
#         _, cur_ip = get_current_ip_and_addr()

#         if not self.rank_table_path:
#             return errors

#         ip_to_rank_id = extract_info_from_rank_table(self.rank_table_path)

#         found_cur_ip = False
#         for ip, rank_id_to_device_ip in ip_to_rank_id.items():
#             actual = list(rank_id_to_device_ip.values())
#             if ip == cur_ip:
#                 found_cur_ip = True
#                 expected = collected_data['ip']
#             else:
#                 expected = collected_data['netdetect']

#             if actual != expected:
#                 errors.append(ErrorContainer(
#                     path=f"device_ip",
#                     actual=actual,
#                     expected=expected,
#                     reason=f"rank table 中，{ip} 下的 device_ip 的值和主机配置必须一致",
#                     severity="high"
#                 ))
        
#         if not found_cur_ip:
#             errors.append(ErrorContainer(
#                 path="device_id",
#                 actual="missing",
#                 expected=cur_ip,
#                 reason=f"rank table 中必须有当前 IP：{cur_ip}",
#                 severity="high"
#             ))

#         return errors


import re
import json
import shlex
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from .base import BaseChecker
from ..utils import ErrorContainer, ExpandError, MacroExpander, Compiler, ErrorSeverity, get_npu_count
from ..validators import get_validator
from ..collectors import HCCLCollector, RankTableCollector


class RankTableChecker(BaseChecker):
    def __init__(self, config: Config):
        self.hccl_data = HCCLCollector().collect()
        self.lines, self.structure = RankTableCollector(config, True).collect()
        self.data = json.loads('\n'.join(self.lines))
        self.connection = self.get_connection_mode()
        
        self.visited_path = {}
        self.key_map = {}
        self.errors = []
        self.traverse()
        self.rules = self.get_default_rules()

    @staticmethod
    def get_connection_mode():
        lldp_cmd = "hccn_tool -i 0 -lldp -g"
        try:
            output = subprocess.check_output(shlex.split(lldp_cmd), stderr=subprocess.DEVNULL, text=True)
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

    def get_default_rules(self):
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
        ip_to_rank_id = extract_info_from_rank_table(self.data)

        server_list = []
        for i, ip in enumerate(ip_to_rank_id):
            if ip == cur_ip:
                break

            server_list.append({})

        if len(server_list) == len(ip_to_rank_id):
            server_list[-1] = cur_server_info
        else:
            server_list.append(cur_server_info)
        
        return {"server_list": server_list}

    def traverse(self):
        queue = deque()
        queue.append((self.data, ""))
        current_line = 0
        seen_line_idx = set()

        while queue:
            node, path = queue.popleft()
            
            if path:
                self.visited_path[path] = node
            
            if isinstance(node, dict):
                for k, v in node.items():
                    new_path = k if not path else path + "." + k
                    found = False
                    for line_idx in range(current_line, len(self.lines)):
                        cur = self.lines[line_idx]
                        m = re.search(rf'\s*"{(re.escape(k))}"\s*:', cur)
                        if m:
                            start_col = m.start(0) + len(m.group(0).split('"')[0])
                            self.key_map[new_path] = (line_idx, start_col, start_col + len(k))
                            if line_idx in seen_line_idx:
                                continue
                            seen_line_idx.add(line_idx)
                            found = True
                            break
                    if not found:
                        raise ValueError(f"Key '{k}' not found in JSON")
                    queue.append((v, new_path))
                    
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    new_path = f"[{i}]" if not path else path + f"[{i}]"
                    queue.append((v, new_path))

    def validate_node(self):
        queue = deque()
        queue.append((self.rules, ""))
        
        while queue:
            node, path = queue.popleft()

            if isinstance(node, dict) and 'expected' in node:
                expect = node['expected']
                actual = self.visited_path.get(path)
                expected_value = expect['value']
                try:
                    expanded_value = MacroExpander.expand(expected_value, path, self.visited_path)
                except ExpandError as e:
                    self.errors.append(ErrorContainer(
                        path=path,
                        actual=actual,
                        expected=expected_value,  # Use original value if expansion fails
                        reason=str(e),
                        severity=ErrorSeverity.HIGH
                    ))
                    continue

                validator = get_validator(expect['type'])
                evaluated_value = Compiler.compile(expanded_value)
                reason = node.get('reason', 'No reason provided')
                severity = node.get('severity', ErrorSeverity.HIGH)

                if not validator.validate(actual, evaluated_value):
                    self.errors.append(ErrorContainer(
                        path=path,
                        expected=evaluated_value,
                        actual=actual,
                        reason=reason,
                        severity=severity
                    ))
  
            elif isinstance(node, dict):
                for k, v in node.items():
                    new_path = k if not path else path + "." + k
                    if new_path not in self.visited_path:
                        self.errors.append(ErrorContainer(
                            path=new_path,
                            actual='missing',
                            expected=v.get('expected', {}).get('value', 'exists'),
                            reason=v.get('reason', 'Field should exist'),
                            severity=v.get('severity', ErrorSeverity.HIGH)
                        ))
                        continue
                    queue.append((v, new_path))
                    
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    new_path = f"[{i}]" if not path else path + f"[{i}]"
                    if new_path not in self.visited_path:
                        self.errors.append(ErrorContainer(
                            path=new_path,
                            actual='missing',
                            expected=v.get('expected', {}).get('value', 'exists'),
                            reason=v.get('reason', 'Field should exist'),
                            severity=v.get('severity', ErrorSeverity.HIGH)
                        ))
                        continue
                    queue.append((v, new_path))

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
        
        ip_to_rank_id = extract_info_from_rank_table(self.data)
        if not ip_to_rank_id:
            raise RuntimeError("Failed to extract server and device information from rank table.")
        
        if current_ip in ip_to_rank_id:
            ip_to_rank_id.pop(current_ip)
        
        npu_count = get_npu_count()

        max_workers = npu_count * npu_count
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for local_device_id in range(npu_count):
                for server_list_idx, (_, rank_id_to_device_ip) in enumerate(ip_to_rank_id.items()):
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

        self.validate_node()
        self._collect_ping_metrics()
        return self.errors


# class HCCLChecker(BaseChecker):
#     def get_default_rules(self):
#         ip_to_rank_id = extract_info_from_rank_table(self.data)


# class TreeChecker(BaseChecker):
#     def __init__(self, data):
#         self.json_str = json_data
#         self.structure = structure or {}
#         self.data = json.loads(json_data)
#         self.lines = json_data.split('\n')

#         self.errors = []
#         self.visited_path = {}
#         self.key_map = {}

#     def traverse(self):
#         queue = deque()
#         queue.append((self.data, ""))
#         current_line = 0

#         while queue:
#             node, path = queue.popleft()
            
#             if path:
#                 self.visited_path[path] = node
            
#             if isinstance(node, dict):
#                 for k, v in node.items():
#                     new_path = k if not path else path + "." + k
#                     found = False
#                     for line_idx in range(current_line, len(self.lines)):
#                         cur = self.lines[line_idx]
#                         m = re.search(rf'\s*"{(re.escape(k))}"\s*:', cur)
#                         if m:
#                             start_col = m.start(0) + len(m.group(0).split('"')[0])
#                             self.key_map[new_path] = (line_idx, start_col, start_col + len(k))
#                             found = True
#                             break
#                     if not found:
#                         raise ValueError(f"Key '{k}' not found in JSON")
#                     queue.append((v, new_path))
                    
#             elif isinstance(node, list):
#                 for i, v in enumerate(node):
#                     new_path = f"[{i}]" if not path else path + f"[{i}]"
#                     queue.append((v, new_path))

#     def validate_node(self, rules):
#         queue = deque()
#         queue.append((rules, ""))
        
#         while queue:
#             node, path = queue.popleft()

#             if isinstance(node, dict) and 'expected' in node:
#                 expect = node['expected']
#                 actual = self.visited_path.get(path)
#                 expected_value = expect['value']
#                 try:
#                     expanded_value = MacroExpander.expand(expected_value, path, self.visited_path)
#                 except ExpandError as e:
#                     self.errors.append(ErrorContainer(
#                         path=path,
#                         actual=actual,
#                         expected=expected_value,  # Use original value if expansion fails
#                         reason=str(e),
#                         severity=ErrorSeverity.HIGH
#                     ))
#                     continue

#                 validator = get_validator(expect['type'])
#                 evaluated_value = Compiler.compile(expanded_value)
#                 reason = node.get('reason', 'No reason provided')
#                 severity = node.get('severity', ErrorSeverity.HIGH)

#                 if not validator.validate(actual, evaluated_value):
#                     self.errors.append(ErrorContainer(
#                         path=path,
#                         expected=evaluated_value,
#                         actual=actual,
#                         reason=reason,
#                         severity=severity
#                     ))
  
#             elif isinstance(node, dict):
#                 for k, v in node.items():
#                     new_path = k if not path else path + "." + k
#                     if new_path not in self.visited_path:
#                         self.errors.append(ErrorContainer(
#                             path=new_path,
#                             actual='missing',
#                             expected=v.get('expected', {}).get('value', 'exists'),
#                             reason=v.get('reason', 'Field should exist'),
#                             severity=v.get('severity', ErrorSeverity.HIGH)
#                         ))
#                         continue
#                     queue.append((v, new_path))
                    
#             elif isinstance(node, list):
#                 for i, v in enumerate(node):
#                     new_path = f"[{i}]" if not path else path + f"[{i}]"
#                     if new_path not in self.visited_path:
#                         self.errors.append(ErrorContainer(
#                             path=new_path,
#                             actual='missing',
#                             expected=v.get('expected', {}).get('value', 'exists'),
#                             reason=v.get('reason', 'Field should exist'),
#                             severity=v.get('severity', ErrorSeverity.HIGH)
#                         ))
#                         continue
#                     queue.append((v, new_path))

#     def check(self):
#         self.validate_node()
#         return self.errors
