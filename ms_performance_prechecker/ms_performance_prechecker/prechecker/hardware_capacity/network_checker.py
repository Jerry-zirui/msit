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

from ms_performance_prechecker.prechecker.register import PrecheckerBase
from ms_performance_prechecker.prechecker.utils import logger
from ms_performance_prechecker.prechecker.hardware_capacity.time_analyze import TimeAnalyze
from ms_performance_prechecker.prechecker.utils import SimpleProgressBar, parse_ranktable_file, get_interface_by_ip, \
    run_shell_command


class NetworkChecker(PrecheckerBase):
    PING_COMMAND = "ping -c 3 -q -W 2"
    PING_RESULT_PATTERN = r"rtt min/avg/max/mdev = (\d+\.\d+)/(\d+\.\d+)/(\d+\.\d+)/(\d+\.\d+) ms"
    FAIL_MSG = " - Ping command failed, network may have issues."
    ERROR_VALUE = "error"

    @classmethod
    def ping_servers(cls, ips):
        ping_results = {}
        for ip in SimpleProgressBar(ips):
            ping_cmd = f"{cls.PING_COMMAND} {ip}"
            result = run_shell_command(ping_cmd, fail_msg=cls.FAIL_MSG)
            
            if not result or result.returncode != 0:
                ping_results[ip] = cls.ERROR_VALUE
                continue
                
            if not result.stdout:
                ping_results[ip] = cls.ERROR_VALUE
                continue
                
            match = re.search(cls.PING_RESULT_PATTERN, result.stdout)
            if match:
                ping_results[ip] = float(match.group(2))
            else:
                ping_results[ip] = cls.ERROR_VALUE
        
        return ping_results

    @classmethod
    def filter_hostips_k8s(cls, data):
        hostips = []
        for item in data.get('items', []):
            phase = item.get('status', {}).get('phase')
            if phase != 'Running':
                continue
                
            namespace = item.get('metadata', {}).get('namespace', '')
            if 'mindie' not in namespace:
                continue
                
            labels = item.get('metadata', {}).get('labels', {})
            app = labels.get('app', '')
            if 'mindie' not in app or 'server' not in app:
                continue
                
            hostip = item.get('status', {}).get('hostIP')
            if hostip:
                hostips.append(hostip)
                
        return hostips

    def collect_env(self, **kwargs):
        ranktable = parse_ranktable_file()
        server_list = ranktable.get("server_list", [])
        ranktable_map = [serv.get("server_id", None) for serv in server_list]
        if not ranktable_map:
            ips_k8s = run_shell_command("kubectl get pods -A").stdout
            ranktable_map = self.filter_hostips_k8s(ips_k8s)
        other_ips = [ip for ip in ranktable_map if ip and not get_interface_by_ip(ip)[0]]
        breakpoint()
        return self.ping_servers(other_ips)

    def do_precheck(self, envs, **kwargs):
        if not envs:
            logger.warning("No IPs available for network checking")
            return
        
        error_ips = [ip for ip, result in envs.items() if result == self.ERROR_VALUE]
        if error_ips:
            logger.error(f"Network connection issues detected for IPs: {', '.join(error_ips)}")
        
        valid_results = {ip: result for ip, result in envs.items() if result != self.ERROR_VALUE}
        
        if not valid_results:
            logger.error("No valid ping results available for analysis")
            return
            
        ip_analyze = TimeAnalyze(valid_results)
        slow_ip, slow_time, max_ratio, is_problem = ip_analyze.time_analyze()
        
        if is_problem:
            logger.warning(
                f"The ip: {slow_ip} may have performance issues, its calculation time is {slow_time} ms, "
                f"the relative difference from the average calculation time is {round(max_ratio * 100)}%. "
                f"It is recommended to check and optimize the ip performance on the server."
            )
        else:
            logger.info("All IPs are working well, no performance issues found.")


network_checker = NetworkChecker()
