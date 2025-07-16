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

import yaml
from msguard.security import open_s

from ..base import BaseCollector


class BaseStressCollector(BaseCollector):
    def __init__(self):
        super().__init__()
        try:
            import torch
        except ImportError as e:
            error_context = self.create_error_context(__file__, '__init__', 26)
            self.add_error(
                error_context,
                "当前环境没有安装 torch",
                str(e)
            )
            self.torch = None
        else:
            self.torch = torch

    def _matmul_stress_test(self, device_type, device_id):
        check_type = f"{device_type}_check"
        device_pos = f"{device_type}:{device_id}"

        env_check_dir = os.path.dirname(__file__)
        yaml_file = os.path.join(env_check_dir, "matmul_shape.yaml")
        with open_s(yaml_file, "r") as f:
            shape_dict = yaml.safe_load(f)
        batch_size = shape_dict[check_type]["batch_size"]
        seq_len = shape_dict[check_type]["seq_len"]
        hidden_size = shape_dict[check_type]["hidden_size"]
        intermediate_size = shape_dict[check_type]["intermediate_size"]

        # 执行多次矩阵运算：mat_c + mat_a × mat_b
        for _ in range(10):
            mat_a = self.torch.randn(batch_size, seq_len, hidden_size).to(device_pos)
            mat_b = self.torch.randn(batch_size, hidden_size, intermediate_size).to(device_pos)
            mat_c = self.torch.randn(seq_len, intermediate_size).to(device_pos)
            self.torch.addbmm(mat_c, mat_a, mat_b)
