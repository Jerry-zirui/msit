#  -*- coding: utf-8 -*-
#  Copyright (c) 2024-2024 Huawei Technologies Co., Ltd.
#  #
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  #
#  http://www.apache.org/licenses/LICENSE-2.0
#  #
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
import json
import unittest

import pytest
import torch
from safetensors import safe_open

from cases.quant.smoke.test_w8a8_only import TestW8A8Quantization

if __name__ == '__main__':
    unittest.main()


@pytest.mark.smoke
class TestW8A8AscendV1Quantization(TestW8A8Quantization):
    """测试W8A8量化功能的单元测试类"""

    def yaml_file_name(self) -> str:
        return "w8a8_ascendV1.yaml"

    def setUp(self):
        super().setUp()
        self.setup_ascendv1()

    @pytest.mark.smoke
    def test_w8a8_quantization_basic(self):
        """测试基本的W8A8量化功能"""

        super().test_w8a8_quantization_basic()

        # 验证模型文件是否被保存
        import os
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "quant_model_description.json")))
        self.assertTrue(os.path.exists(os.path.join(self.temp_dir, "quant_model_weights.safetensors")))

        # 检查json内容
        with open(os.path.join(self.temp_dir, "quant_model_description.json"), "r") as f:
            config_data = json.load(f)

        expected_config_data = {
            "0.weight": "W8A8",
            "0.input_scale": "W8A8",
            "0.input_offset": "W8A8",
            "0.deq_scale": "W8A8",
            "0.quant_bias": "W8A8",
            "1.weight": "FLOAT",
            "1.bias": "FLOAT",
            "2.weight": "W8A8",
            "2.input_scale": "W8A8",
            "2.input_offset": "W8A8",
            "2.deq_scale": "W8A8",
            "2.quant_bias": "W8A8"
        }

        self.assertEqual(config_data.keys(), expected_config_data.keys())

        for key, value in expected_config_data.items():
            self.assertEqual(value, config_data[key])

        dtype_check = {
            "[02].weight": torch.int8,
            "[02].input_scale": torch.float32,
            "[02].input_offset": torch.float32,
            "[02].deq_scale": torch.float32,
            "[02].quant_bias": torch.int32
        }

        shape_check = {
            "0.weight": (20, 10),
            "0.input_scale": (1,),
            "0.input_offset": (1,),
            "0.deq_scale": (20,),
            "0.quant_bias": (20,),
            "2.weight": (5, 20),
            "2.input_scale": (1,),
            "2.input_offset": (1,),
            "2.deq_scale": (5,),
            "2.quant_bias": (5,)
        }

        # 检查safetensors中的tensor数据类型
        with safe_open(os.path.join(self.temp_dir, "quant_model_weights.safetensors"), framework="pt") as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                # 根据key的模式匹配对应的dtype
                matched_dtype = None
                for pattern, expected_dtype in dtype_check.items():
                    if key.endswith(pattern.replace("*", "")):
                        matched_dtype = expected_dtype
                        break

                if matched_dtype is not None:
                    self.assertEqual(tensor.dtype, matched_dtype,
                                     f"Tensor {key} has incorrect dtype. Expected {matched_dtype}, got {tensor.dtype}")

                # 根据key的模式匹配对应的shape
                matched_shape = None
                for pattern, expected_shape in shape_check.items():
                    if key.endswith(pattern.replace("*", "")):
                        matched_shape = expected_shape
                        break

                if matched_shape is not None:
                    self.assertEqual(tensor.shape, matched_shape,
                                     f"Tensor {key} has incorrect shape. Expected {matched_shape}, got {tensor.shape}")
