import argparse

import os


class EnvCollector():
    def __init__(self, filter):
        self.filter = filter

    def collect(self) -> dict:
        if self.filter:
            f = [
                "ASCEND",
                "MINDIE",
                "ATB_",
                "HCCL_",
                "MIES",
                "RANKTABLE",
                "GE_",
                "TORCH",
                "ACL_",
                "NPU_",
                "LCCL_",
                "LCAL_",
                "OPS",
                "INF_",
            ]
            ret = {k: v for k, v in os.environ.items() if any(item in k for item in f)}
        else:
            ret = {k: v for k, v in os.environ.items()}

        return ret
    
import re
import psutil
import subprocess

class LscpuCollector():
    def collect(self):
        translation_keys = {
            "Vendor ID": "vendor_id",
            "Model name": "model_name",
            "厂商 ID": "vendor_id",
            "型号名称": "model_name"
        }

        lscpu_info = {"vendor_id": "", "model_name": ""}
        try:
            lscpu_output = subprocess.check_output(['lscpu'], text=True)
        except Exception:
            return lscpu_info

        for line in lscpu_output.splitlines():
            if ':' not in line:
                continue
            key, value = [x.strip() for x in line.split(':', 1)]
            if key in translation_keys:
                lscpu_info[translation_keys[key]] = value

        return lscpu_info


class VirtualMachineCollector:
    def collect(self):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if 'hypervisor' in line.lower():
                    return {"virtual_machine": True}

        return {"virtual_machine": False}


class CPUHighPerformanceCollector():
    @staticmethod
    def _collect_from_dmidecode():
        max = []
        current =[]

        try:
            dmi_output = subprocess.check_output(
                ['dmidecode', '-t', 'processor'],
                stderr=subprocess.DEVNULL,
                text=True
            )
        except Exception:
            return None

        for line in dmi_output.splitlines():
            m_max = re.search(r'Max Speed:\s*([^\n]+)', line, re.IGNORECASE)
            m_cur = re.search(r'Current Speed:\s*([^\n]+)', line, re.IGNORECASE)
            if m_max:
                max.append(m_max.group(1).strip())
            if m_cur:
                current.append(m_cur.group(1).strip())
        return max and current and max == current

    @staticmethod
    def _collect_from_cpupower():
        try:
            output = subprocess.check_output(
                ['cpupower', 'frequency-info'],
                stderr=subprocess.DEVNULL,
                text=True
            )
        except Exception:
            return False

        # Extract max hardware limit only
        max_limit_match = re.search(r'hardware limits:\s*[\d\.]+\s*[GMK]?Hz\s*-\s*([\d\.]+\s*[GMK]?Hz)', output, re.IGNORECASE)
        if max_limit_match:
            max_limit = max_limit_match.group(1).strip()
        else:
            return False

        # Extract current CPU frequency
        cur_freq_match = re.search(r'current CPU frequency:\s*([\d\.]+\s*[GMK]?Hz)', output, re.IGNORECASE)
        if cur_freq_match:
            cur_freq = cur_freq_match.group(1).strip()
            return max_limit == cur_freq

        return False

    @staticmethod
    def _collect_from_lshw():
        try:
            lshw_output = subprocess.check_output(
                ['lshw', '-c', 'cpu'],
                stderr=subprocess.DEVNULL,
                text=True
            )
        except Exception:
            return False

        size = []
        capacity = []
        for line in lshw_output.splitlines():
            m_size = re.search(r'size:\s*([^\n]+)', line, re.IGNORECASE)
            m_capacity = re.search(r'capacity:\s*([^\n]+)', line, re.IGNORECASE)
            if m_size:
                size.append(m_size.group(1).strip())
            if m_capacity:
                capacity.append(m_capacity.group(1).strip())

        return size and capacity and size == capacity

    @staticmethod
    def _collect_from_scaling_governor():
        cpu_count = os.cpu_count()
        if cpu_count is None:
            return False
        
        for core_id in range(cpu_count):
            gov_path = f'/sys/devices/system/cpu/cpu{core_id}/cpufreq/scaling_governor'
            if not os.path.isfile(gov_path):
                return False

            with open(gov_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line or line.strip() != "performance":
                        return False

        return True
    
    @staticmethod
    def _collect_from_psutil(): 
        cpu_freq = psutil.cpu_freq()
        if not cpu_freq:
            return False

        current, _, max = cpu_freq
        return current == max
    
    def collect(self) -> dict:
        return {
            "high_performance": self._collect_from_dmidecode() or \
                                self._collect_from_lshw() or \
                                self._collect_from_scaling_governor() or \
                                self._collect_from_cpupower() or \
                                self._collect_from_psutil()
        }
    
import platform
class KernelInfoCollector:
    def collect(self):
        kernel_info = {}
        kernel_info.update(platform.uname()._asdict())

        thp_path = '/sys/kernel/mm/transparent_hugepage/enabled'
        with open(thp_path) as f:
            content = f.read()

        if content is None:
            kernel_info['transparent_hugepage'] = False
        else:
            m = re.search(r'\[(\w+)\]', content)
            kernel_info['transparent_hugepage'] = m.group(1) if m else content.strip()
        return kernel_info


class MemoryInfoCollector:
    def collect(self):
        mem_info = {}
        try:
            mem_info['page_size'] = os.sysconf("SC_PAGESIZE")
        except Exception:
            mem_info['page_size'] = None

        with open("/proc/sys/vm/overcommit_memory") as f:
            mem_info['overcommit_memory'] = f.read().strip()
        
        return mem_info


from dataclasses import dataclass

@dataclass
class Config:
    user_config: str
    mindie_env: str
    mies_config: str
    model_config: str
    rank_table: str


import json
class ConfigCollector:
    def __init__(self, config: Config):
        self.config = config

    @staticmethod
    def _load_json(config_path):
        data = {}
        try:
            with open(config_path) as f:
                data = json.load(f)
        except Exception:
            data = {}

        return data
        
    def collect(self):
        ret = {}
        ret['user_config'] = self._load_json(self.config.user_config)
        ret['mindie_env'] = self._load_json(self.config.mindie_env)
        ret['mies_config'] = self._load_json(self.config.mies_config)
        ret['model_config'] = self._load_json(self.config.model_config)
        ret['rank_table'] = self._load_json(self.config.rank_table)
        return ret
    

class SysCollector:
    def collect(self):
        ret = {}
        ret.update(LscpuCollector().collect())
        ret.update(VirtualMachineCollector().collect())
        ret.update(CPUHighPerformanceCollector().collect())
        ret.update(KernelInfoCollector().collect())
        ret.update(MemoryInfoCollector().collect())
        return ret


class AscendCollector:
    def collect(self):
        ret = {}

        ret['driver'] = self._collect_driver()
        ret['toolkit'] = self._collect_toolkit()
        ret['atb'] = self._collect_atb()
        ret['mindie'] = self._collect_mindie()
        ret['atb_speed'] = self._collect_atb_speed()

        return ret

    
    @staticmethod
    def _collect_driver():
        version_file = '/usr/local/Ascend/driver/version.info'
        try:
            with open(version_file) as f:
                for line in f:
                    if line.startswith('Version='):
                        version_str = line.split('=', 1)[1].strip()
                        break
        except Exception:
            version_str = ""

        return {"version": version_str}
    
    @staticmethod
    def _collect_toolkit():
        toolkit_home = os.getenv("ASCEND_TOOLKIT_HOME") or '/usr/local/Ascend/ascend-toolkit/latest/'
        version_file = os.path.join(toolkit_home, "compiler", "version.info")
        try:
            with open(version_file) as f:
                for line in f:
                    if line.startswith('version_dir='):
                        version_str = line.split('=', 1)[1].strip()
                    elif line.startswith('timestamp='):
                        timestamp = line.split('=', 1)[1].strip()
        except Exception:
            version_str = ""
            timestamp = ""

        return {"version": version_str, "timestamp": timestamp}

    @staticmethod
    def _collect_atb():
        atb_home = os.getenv("ATB_HOME_PATH") or '/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_0'
        atb_version_file = os.path.join(atb_home, "..", "..", "version.info")

        try:
            with open(atb_version_file) as f:
                for line in f:
                    if "version" in line.lower():
                        version_str = line.split(':', 1)[1].strip()
                    elif "commit id" in line.lower():
                        commit_id = line.split(':', 1)[1].strip()
        except Exception:
            version_str = ""
            commit_id = ""

        return {"version": version_str, "commit_id": commit_id}

    @staticmethod
    def _collect_atb_speed():
        atb_speed_home = os.getenv("ATB_SPEED_HOME_PATH") or '/usr/local/Ascend/atb-models'
        atb_speed_version_file = os.path.join(atb_speed_home, "version.info")
    
        try:
            with open(atb_speed_version_file) as f:
                for line in f:
                    if "version" in line.lower():
                        version_str = line.split(':', 1)[1].strip()
                    elif "commit id" in line.lower():
                        commit_id = line.split(':', 1)[1].strip()
                    elif "time" in line.lower():
                        timestamp = line.split(':', 1)[1].strip()
        except Exception:
            version_str = ""
            commit_id = ""
            timestamp = ""

        return {"version": version_str, "commit_id": commit_id, "timestamp": timestamp}
    
    @staticmethod
    def _collect_mindie():
        mindie_home = os.getenv("MINDIE_LLM_HOME_PATH") or '/usr/local/Ascend/mindie/latest/mindie-llm'
        mindie_version_file = os.path.join(mindie_home, "..", "version.info")

        try:
            with open(mindie_version_file) as f:
                for line in f:
                    if line.startswith("mindie"):
                        version_str = line.split(':', 1)[1].strip()
                        break
        except Exception:
            version_str = ""

        return {"version": version_str} 


import socket
from concurrent.futures import ThreadPoolExecutor, as_completed


def build_device_mappings(rank_table_file, ip):
    with open(rank_table_file) as f:
        rank_table = json.load(f)

    server_ids = []
    remote_device_ips = {}
    
    for server in rank_table.get("server_list", []):
        server_id = server["server_id"]
        server_ids.append(server_id)

        if server_id != ip:
            for device in server.get("device", []):
                device_ip = device.get("device_ip")
                rank_id = device.get("rank_id")

                remote_device_ips[device_ip] = rank_id

    return server_ids, remote_device_ips


class HCCLCollector:
    NPU_DEVICES = [
        name[7:]
        for name in os.listdir("/dev")
        if name.startswith("davinci") and name[7:].isdigit()
    ]
    HCCN_COMMANDS = {
        "lldp": ("hccn_tool -i {device} -lldp -g", re.compile(r"Ifname: ([\w+//:]+)")),
        "link": ("hccn_tool -i {device} -link -g", re.compile(r"link status: (\w+)")),
        "tls": ("hccn_tool -i {device} -tls -g", re.compile(r"tls switch\[(\d)\]"))
    }

    def __init__(self, rank_table_file: str):
        self.rank_table_file = rank_table_file
        self.ip = self.get_current_ip_and_addr()[-1]
        _, self.remote_device_ips = build_device_mappings(self.rank_table_file, self.ip)

    def get_current_ip_and_addr(self):
        for interface, addrs in psutil.net_if_addrs().items():
            if any(interface.startswith(prefix) for prefix in ("docker", "lo")):
                continue
            for addr in addrs:
                if addr.family == socket.AF_INET and not addr.address.startswith("127"):
                    return interface, addr.address
        return "", []

    def _run_hccn_cmd(self, cmd: str, device: str) -> str:
        command_template, regex = self.HCCN_COMMANDS[cmd]
        command = command_template.format(device=device)
        output = subprocess.check_output(
            command.split(), stderr=subprocess.STDOUT, text=True
        )
        match = regex.search(output)
        return match.group(1) if match else output

    def _run_ping_test(self, src_device_id: str, dst_device_ip: str) -> bool:
        command = f"hccn_tool -i {src_device_id} -ping -g address {dst_device_ip}"
        subprocess.check_call(
            command.split(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, timeout=3
        )
        return True

    def _collect_ping_data(self):
        max_workers = len(self.NPU_DEVICES) * len(self.remote_device_ips)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {local_device_id: {remote_rank_id: executor.submit(self._run_ping_test, local_device_id, remote_device_ip) for remote_device_ip, remote_rank_id in self.remote_device_ips.items()} for local_device_id in self.NPU_DEVICES}

        for _, future_list in futures.items():
            for remote_rank_id, future in future_list.items():
                try:
                    future_list[remote_rank_id] = future.result()
                except Exception:
                    future_list[remote_rank_id] = False

        return futures

    def collect_npu_metrics(self):
        results = {cmd: {} for cmd in self.HCCN_COMMANDS}
        
        with ThreadPoolExecutor(max_workers=len(self.NPU_DEVICES) * len(self.HCCN_COMMANDS)) as executor:
            future_to_metric = {}
            
            for cmd in self.HCCN_COMMANDS:
                for device in self.NPU_DEVICES:
                    future = executor.submit(self._run_hccn_cmd, cmd, device)
                    future_to_metric[future] = (cmd, device)
            
            for future in as_completed(future_to_metric):
                cmd, device = future_to_metric[future]
                results[cmd][device] = future.result()
                
        return results

    def collect(self):
        import shutil

        if shutil.which("hccn_tool") is None:
            return {"lldp": {}, "link": {}, "tls": {}, "ping": {}}

        metrics = self.collect_npu_metrics()
        metrics["ping"] = self._collect_ping_data()
        return metrics


class PINGCollector:
    def __init__(self, rank_table_file: str):
        self.rank_table_file = rank_table_file
        self.ip = self.get_current_ip_and_addr()[-1]
        self.server_ids, _ = build_device_mappings(self.rank_table_file, self.ip)

    def get_current_ip_and_addr(self):
        for interface, addrs in psutil.net_if_addrs().items():
            if any(interface.startswith(prefix) for prefix in ("docker", "lo")):
                continue
            for addr in addrs:
                if addr.family == socket.AF_INET and not addr.address.startswith("127"):
                    return interface, addr.address
        return "", []
    
    def collect(self):
        import shutil

        if shutil.which("ping") is None:
            return {}
        
        PING_COMMAND = "ping -c 3 -q -W 2 {}"
        PING_RESULT_PATTERN = re.compile(r"rtt min/avg/max/mdev = (?P<min>\d+\.\d+)/(?P<avg>\d+\.\d+)/(?P<max>\d+\.\d+)/(?P<mdev>\d+\.\d+) ms")
        self.server_ids.remove(self.ip)

        ret = {server_id: "" for server_id in self.server_ids if server_id != self.ip}
        for remote_ip in self.server_ids:
            output = subprocess.check_output(PING_COMMAND.format(remote_ip).split(), stderr=subprocess.STDOUT, text=True, timeout=5)
            m = PING_RESULT_PATTERN.search(output)

            if not m:
                ret[remote_ip] = output
            else:
                ret[remote_ip] = m.group("avg")

        return ret


class NetWorkCollector:
    def __init__(self, config):
        self.config = config

    def collect(self):
        ret = {}
        if self.config.rank_table:
            ret['hccl'] = HCCLCollector(self.config.rank_table).collect()
            ret['ping'] = PINGCollector(self.config.rank_table).collect()

        return ret


def main():
    main_parser = argparse.ArgumentParser()
    subparsers = main_parser.add_subparsers(dest="command", title="Available Commands", metavar="")

    precheck_parser = subparsers.add_parser("precheck", help="Precheck")

    env_group = precheck_parser.add_argument_group("Env Options")
    env_group.add_argument("--save-env-path")
    env_group.add_argument("--filter", action="store_true")

    pd_disagg_group = precheck_parser.add_argument_group("PD Disaggregation Options")
    pd_disagg_group.add_argument("--user-config-path")
    pd_disagg_group.add_argument("--mindie-env-path")

    pd_mix_group = precheck_parser.add_argument_group("PD Mix Options")
    pd_mix_group.add_argument("--mies-config-path")

    network_group = precheck_parser.add_argument_group("Network Options")
    network_group.add_argument("--rank-table-path")

    model_group = precheck_parser.add_argument_group("Model Options")
    model_group.add_argument("--weight-dir")
    model_group.add_argument("--block-num")

    custom_group = precheck_parser.add_argument_group("Custom Options")
    custom_group.add_argument("--custom-config-path")
    custom_group.add_argument("--severity-level", default="low", help="Report only issues of a given severity level or higher.")
    custom_group.add_argument("--cc", "--compute-capability", action='store_true')

    dump_parser = subparsers.add_parser("dump", help="Dump")
    dump_parser.add_argument("--output-path", default="./msprechecker_dumped")

    extra_group = dump_parser.add_argument_group("Extra Options")
    extra_group.add_argument("--filter", action="store_true")
    extra_group.add_argument("--user-config-path")
    extra_group.add_argument("--mindie-env-path")
    extra_group.add_argument("--mies-config-path")
    extra_group.add_argument("--rank-table-path")
    extra_group.add_argument("--weight-dir")

    compare_parser = subparsers.add_parser("compare", help="Compare")
    compare_parser.add_argument("dumped_path", nargs="+")

    args = main_parser.parse_args()

    if not args.command:
        main_parser.print_help()
        return 1

    if args.command == "dump":
        args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
        config = Config(args.user_config_path, args.mindie_env_path, args.mies_config_path, args.model_config_path, args.rank_table_path)
        dump_info = {}
        dump_info['env'] = EnvCollector(args.filter).collect()
        dump_info['sys'] = SysCollector().collect()
        dump_info['conf'] = ConfigCollector(config).collect()
        dump_info['ascend'] = AscendCollector().collect()
        dump_info['network'] = NetWorkCollector(config).collect()

        import json
        with open(args.output_path, "w") as f:
            json.dump(dump_info, f, indent=4)

    if args.command == "precheck":
        args.model_config_path = os.path.join(args.weight_dir, "config.json") if args.weight_dir else ""
        config = Config(args.user_config_path, args.mindie_env_path, args.mies_config_path, args.model_config_path, args.rank_table_path)

        from .a import foo

        foo(config.user_config, "msprechecker/presets/A2/arm/config_check_dsr1_pd.yaml")
        print()
        foo(config.mindie_env, "msprechecker/presets/A2/arm/env_check_dsr1_pd.yaml")
        print()

    import json
    import shutil
    
    if args.command == 'compare':
        if len(args.dumped_path) < 2:
            print("You need two or more files to compare")
            compare_parser.print_help()
            return 1

        path_to_data = {}
        for path in args.dumped_path:
            with open(path) as f:
                path_to_data[path] = json.load(f)

        env_to_path = {k: {path: v} for path, data in path_to_data.items() for k, v in data.get('env', {}).items()}
        for k in sorted(env_to_path):
            v = env_to_path[k]
            if len(v) < len(args.dumped_path) or any(x != v.values[0] for x in v.values()):
                print("--", k)
                for path in args.dumped_path:
                    value = v.get(path, "Not Set")
                    print(f"  - {path}: {value}")

        from collections import defaultdict

        env_to_path = defaultdict(dict)
        for path, data in path_to_data.items():
            for k, v in data.get('env', {}).items():
                env_to_path[k][path] = v

        for k in sorted(env_to_path):
            v = env_to_path[k]
            if len(v) < len(args.dumped_path) or any(x != list(v.values())[0] for x in v.values()):
                print("--", k)
                for path in args.dumped_path:
                    value = v.get(path, "Not Set")
                    print(f"  - {path}: {value}")

        sys_to_path = defaultdict(dict)
        for path, data in path_to_data.items():
            for k, v in data.get('sys', {}).items():
                sys_to_path[k][path] = v

        for k in sorted(sys_to_path):
            v = sys_to_path[k]
            if len(v) < len(args.dumped_path) or any(x != list(v.values())[0] for x in v.values()):
                print("--", k)
                for path in args.dumped_path:
                    value = v.get(path, "Not Set")
                    print(f"  - {path}: {value}")

        ascend_to_path = defaultdict(dict)
        for path, data in path_to_data.items():
            for k, v in data.get('sys', {}).items():
                ascend_to_path[k][path] = v

        for k in sorted(ascend_to_path):
            v = ascend_to_path[k]
            if len(v) < len(args.dumped_path) or any(x != list(v.values())[0] for x in v.values()):
                print("--", k)
                for path in args.dumped_path:
                    value = v.get(path, "Not Set")
                    print(f"  - {path}: {value}")

        def traverse_optimized(data, visited_path, file_path, path=()):
            """Optimized traversal function that avoids unnecessary recursive calls."""
            stack = [(data, path)]
            
            while stack:
                current_data, current_path = stack.pop()
                
                if isinstance(current_data, dict):
                    for k, v in current_data.items():
                        new_path = current_path + (k,)
                        if k == "npuDeviceIds":
                            visited_path[new_path][file_path] = v
                        else:
                            stack.append((v, new_path))
                elif isinstance(current_data, list):
                    for i, v in enumerate(reversed(current_data)):
                        new_path = current_path + (i,)
                        stack.append((v, new_path))
                else:
                    visited_path[current_path][file_path] = current_data

        def unflatten_optimized(flat_dict):
            """Optimized unflatten function that builds the structure in one pass."""
            root = {}
            
            for path, value in flat_dict.items():
                node = root
                for i, part in enumerate(path[:-1]):
                    next_part = path[i + 1]
                    if isinstance(next_part, int):
                        if part not in node:
                            node[part] = [{}]
                        while len(node[part]) <= next_part:
                            node[part].append({})
                    else:
                        if part not in node:
                            node[part] = {}
                    node = node[part]
                node[path[-1]] = value

            return root

        # Main processing
        def process_data_optimized(path_to_data, dumped_path):
            """Optimized version of the entire processing pipeline."""
            flatten_data_to_path = defaultdict(dict)
            
            # Process all paths in one go
            for path, data in path_to_data.items():
                conf_data = data.get('conf', {})
                traverse_optimized(conf_data, flatten_data_to_path, path, ())
            
            # Filter results more efficiently
            results = {}
            iter_values = iter(flatten_data_to_path.values())
            first_value = next(iter_values, None)

            if first_value is not None:
                for k, v in flatten_data_to_path.items():
                    if len(v) < len(dumped_path) or any(x != next(iter(v.values())) for x in v.values()):
                        for path in args.dumped_path:
                            value = v.get(path, "Not Set")
                            results.setdefault(k, {})
                            results[k][path] = value
            
            return unflatten_optimized(results)

        # results = {
        #     k: v for k, v in flatten_data_to_path.items()
        #     if len(v) < len(args.dumped_path) or any(x != next(iter(v.values())) for x in v.values())
        # }
        # json_dict = unflatten(results)
        results = process_data_optimized(path_to_data, args.dumped_path)
        print(json.dumps(results, indent=2))
