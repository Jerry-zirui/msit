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
import shlex
import shutil
import subprocess

from .base import BaseCollector
from ..utils import get_current_ip_and_addr, extract_info_from_rank_table


class PingCollector(BaseCollector):
    PING_COMMAND_TERMPLATE = "ping -c 3 -q -W 2 {}"
    PING_RESULT_PATTERN = re.compile(
        r"rtt min/avg/max/mdev = (?P<min>\d+\.\d+)/(?P<avg>\d+\.\d+)/(?P<max>\d+\.\d+)/(?P<mdev>\d+\.\d+) ms"
    )

    def __init__(self, rank_table_file=None):
        self.rank_table_file = rank_table_file
        super().__init__()

    def collect(self):
        if shutil.which("ping") is None:
            error_context = self.create_error_context(__file__, 'collect', 36)
            self.add_error(
                error_context,
                what="当前环境没有 'ping' 命令",
                reason="需要使用 'ping' 命令来进行多机的连通性检测"
            )
            return {}
        
        if not self.rank_table_file:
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
            output = subprocess.check_output(
                shlex.split(self.PING_COMMAND_TERMPLATE.format(remote_ip)),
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
