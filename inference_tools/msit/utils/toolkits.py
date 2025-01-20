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
from sys import stdout
from functools import wraps
from datetime import datetime
from time import strftime, localtime, time, perf_counter_ns


def is_file(path):
    return os.path.isfile(path)


def is_dir(path):
    return os.path.isdir(path)


def get_pid():
    return os.getpid()


def join_path(*args):
    def flatten(items):
        for item in items:
            if isinstance(item, (list, tuple)):
                yield from flatten(item)
            else:
                yield str(item)
    return os.path.join(*flatten(args))


def get_name_and_ext(model_path):
    basename = os.path.basename(model_path)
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


def get_current_time(used_for_log=True, microsecond=False):
    if used_for_log:
        return strftime("%Y-%m-%d %H:%M:%S", localtime())
    else:
        if microsecond:
            return round(time() * 1e6) % 10**10
        else:
            now = datetime.now()
            nano_time = perf_counter_ns() % 1_000_000_000
            return f"{now.strftime('%Y%m%d_%H%M%S')}_{nano_time:09d}"


def stdout_flush():
    stdout.flush()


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


def get_valid_name(name: str):
    if name and name[0] == "/":
        name = name.lstrip("/")
    return name.replace(".", "_").replace("/", "_")


