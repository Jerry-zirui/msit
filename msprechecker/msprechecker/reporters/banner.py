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

from .base import BaseReporter


class BannerReporter(BaseReporter):
    def report(self, data):
        data = {
            "platform": "Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-debian-bookworm-sid",
            "packages": "Python 3.7.5, torch N/A, torch_npu N/A, transformers N/A, msprechecker-0.1.0",
            "cpu": "Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz - 12 cores",
            "npu": "Ascend910B3 - 8 cores"
        }

        self.print_title("MindStudio Prechecker Tool")
        first_line = "platform: Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-debian-bookworm-sid -- Python 3.7.5, torch N/A, torch_npu N/A, transformers N/A, msprechecker-0.1.0"
        second_line = "cpu: Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz -- Core Nums: 12"
        thrid_line = "npu: Huawei Technologies Co., Ltd. Ascend 800I A2 -- Core Nums: 8"
        fourth_line = "cann: driver-24.1.t33, toolkit-8.2.RC1(20250522_142641356), opp_kernel-8.2.RC1(20250522_142641356), mindie-MindIE 2.1.RC1.B030, atb-2.1.RC2.B030(2025-05-24 08:38:39 AM CST)"

        self.logger.info(first_line)
        self.logger.info(second_line)
        self.logger.info(thrid_line)
        self.logger.info(fourth_line)


