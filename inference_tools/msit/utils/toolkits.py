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
from functools import wraps
from time import time, sleep
from subprocess import Popen, PIPE

from msit.utils.env import evars
from msit.utils.log import logger
from msit.utils.constants import MsgConst
from msit.utils.dependencies import dependent
from msit.utils.exceptions import MsitException

torch = dependent.get("torch")

_INVALID_CHARS = ["|", ";", "$", "&", "&&", "||", ">", ">>", "<", "`", "\\", "!", "\n"]
_SECOND_5 = 5
_SECOND_300 = 300


def is_file(path: str):
    return os.path.isfile(path)


def is_dir(path: str):
    return os.path.isdir(path)


def get_basename_from_path(path: str):
    return os.path.basename(path)


def get_file_size(path: str):
    return os.path.getsize(path)


def join_path(*args, max_depth=5):
    if not isinstance(max_depth, int) or max_depth <= 0:
        raise MsitException(MsgConst.INVALID_DATA_TYPE, "max_depth must be a positive integer.")
    
    def flatten(items, depth=0):
        if depth > max_depth:
            raise MsitException(MsgConst.RISK_ALERT, f"Maximum recursion depth {max_depth} exceeded")
        for item in items:
            if isinstance(item, str):
                yield item
            elif isinstance(item, (list, tuple)):
                yield from flatten(item, depth + 1)
            else:
                pass
    return os.path.join(*flatten(args))


def get_name_and_ext(model_path):
    basename = get_basename_from_path(model_path)
    name_ext = os.path.splitext(basename)
    if len(name_ext) == 2:
        return name_ext
    return None, None


def is_saved_model_scene(model_path):
    saved_model_pb = join_path(model_path, "saved_model.pb")
    if not is_file(saved_model_pb):
        return False
    variables_dir = join_path(model_path, "variables")
    return is_dir(variables_dir)


def convert_bytes(bytes_size):
    if bytes_size < 1024:
        return f"{bytes_size} Bytes"
    elif bytes_size < 1_048_576:  # 1024 * 1024
        return f"{bytes_size / 1024:.2f} KB"
    elif bytes_size < 1_073_741_824:  # 1024 * 1024 * 1024
        return f"{bytes_size / (1_048_576):.2f} MB"
    else:
        return f"{bytes_size / (1_073_741_824):.2f} GB"


def filter_cmd(paras, invalid_chars):
    for inv_char in invalid_chars:
        if inv_char in paras:
            paras.remove(inv_char)
    return paras


def register(name, tmp_map):
    @wraps(name)
    def wrapper(comp_type):
        tmp_map[name] = comp_type
        return comp_type
    return wrapper


def safely_compute(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.warning(f"Calculation failed via {func.__name__}: {e}")
            return None
    return wrapper


def get_valid_name(name: str):
    if name and name[0] == "/":
        name = name.lstrip("/")
    return name.replace(".", "_").replace("/", "_")


def run_subprocess(cmd, check_interval=1, capture_output=False):
    if not isinstance(cmd, list):
        raise MsitException(MsgConst.INVALID_DATA_TYPE, "`cmd` must be a list of strings.")
    cmd = filter_cmd(cmd, _INVALID_CHARS)
    if not isinstance(check_interval, (int, float)) or check_interval < 0:
        raise MsitException(MsgConst.INVALID_DATA_TYPE, "`check_interval` must be a non-negative number.")
    with Popen(cmd, stdout=(PIPE if capture_output else None), stderr=PIPE, shell=False) as process:
        output = [] if capture_output else None
        start_time = time()
        while process.poll() is None:
            elapsed_time = time() - start_time
            if elapsed_time > _SECOND_5:
                check_interval = min(check_interval * 2, _SECOND_300)
            if capture_output:
                output_chunk = process.stdout.read(1024).decode("utf-8")
                if output_chunk:
                    output.append(output_chunk)
            if check_interval > 0:
                logger.info(
                    f"Running sub-process..., elapsed time={elapsed_time:.1f}s, next check in {check_interval} seconds."
                )
            sleep(check_interval)
        _, stderr = process.communicate(timeout=_SECOND_300)
        if process.returncode != 0:
            logger.error(f"Sub-process failed with error: {stderr}.")
            process.terminate()
            raise MsitException(MsgConst.CALL_FAILED, f"Failed to execute command: {' '.join(cmd)}.")
    if capture_output:
        return "".join(output)
    return None


class DistBackend:
    dist_map = {"cuda": "nccl", "npu": "hccl", "cpu": "gloo"}

    @staticmethod
    def _get_visible_device(device_type) -> int:
        return int(evars.get(device_type, "0").split(",")[0])

    @classmethod
    def get(cls):
        return cls.dist_map.get(cls._get_global_device(), "cpu")

    @classmethod
    def _is_device_available(cls, device_name, device_type):
        if device_name == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
            return cls._get_visible_device(device_type) >= 0
        elif device_name == "cuda" and hasattr(torch, "cuda") and torch.cuda.is_available():
            return cls._get_visible_device(device_type) >= 0
        elif device_name == "cpu":
            return True
        return False

    @classmethod
    def _get_global_device(cls):
        if cls._is_device_available("npu", "ASCEND_VISIBLE_DEVICES"):
            return "npu"
        elif cls._is_device_available("cuda", "CUDA_VISIBLE_DEVICES"):
            return "cuda"
        else:
            return "cpu"


def timestamp_sync(timestamp: int):
    world_size = int(evars.get(MsgConst.ENVVAR_LOCAL_WORLD_SIZE, "1"))
    if world_size < 2:
        return timestamp
    if torch:
        timestamp = torch.tensor(timestamp)
        if not torch.distributed.is_initialized():
            rank = int(evars.get(MsgConst.ENVVAR_LOCAL_RANK, "0"))
            torch.distributed.init_process_group(backend=DistBackend.get(), rank=rank, world_size=world_size)
        torch.distributed.all_reduce(timestamp, op=torch.distributed.ReduceOp.MAX)
        return timestamp.item()
    return timestamp


def get_rank():
    if torch and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return ""
