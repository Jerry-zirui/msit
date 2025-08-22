#  -*- coding: utf-8 -*-
#  -*- coding: utf-8 -*-
#  Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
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

"""
LoadProcessor单元测试
"""

import unittest

import torch
import torch.nn as nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.quant.processor import LoadProcessor, LoadProcessorConfig


class TestLoadProcessor(unittest.TestCase):
    """LoadProcessor测试类"""

    def setUp(self):
        """测试前的准备工作"""
        self.model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 5)
        )
        self.sample_module = nn.Linear(5, 3)

    def test_load_processor_initialization(self):
        """测试LoadProcessor的初始化"""
        config = LoadProcessorConfig(device="cpu")
        processor = LoadProcessor(self.model, config)

        self.assertEqual(processor.device, torch.device("cpu"))
        self.assertFalse(processor.non_blocking)
        self.assertTrue(processor.is_data_free())

    def test_load_processor_with_gpu_config(self):
        """测试LoadProcessor的GPU配置"""
        if torch.cuda.is_available():
            config = LoadProcessorConfig(device="cuda", non_blocking=True)
            processor = LoadProcessor(self.model, config)

            self.assertEqual(processor.device, torch.device("cuda"))
            self.assertTrue(processor.non_blocking)

    def test_preprocess_device_movement(self):
        """测试preprocess方法中的设备移动"""
        config = LoadProcessorConfig(device="cpu")
        processor = LoadProcessor(self.model, config)

        # 确保模块在CPU上
        self.sample_module.to("cpu")

        request = BatchProcessRequest(
            name="test_module",
            module=self.sample_module,
            datas=None,
            outputs=None
        )

        # 执行预处理
        processor.preprocess(request)

        # 验证模块已移动到指定设备
        self.assertEqual(next(self.sample_module.parameters()).device, torch.device("cpu"))

    def test_pre_run_model_movement(self):
        """测试pre_run方法中的模型移动"""
        config = LoadProcessorConfig(device="cpu")
        processor = LoadProcessor(self.model, config)

        # 确保模型在CPU上
        self.model.to("cpu")

        # 执行pre_run
        processor.pre_run()

        # 验证模型已移动到指定设备
        self.assertEqual(next(self.model.parameters()).device, torch.device("cpu"))

    def test_repr_method(self):
        """测试__repr__方法"""
        config = LoadProcessorConfig(device="cpu", non_blocking=True)
        processor = LoadProcessor(self.model, config)

        expected_repr = "LoadProcessor(device=cpu, non_blocking=True)"
        self.assertEqual(repr(processor), expected_repr)

    def test_none_module_handling(self):
        """测试处理None模块的情况"""
        config = LoadProcessorConfig(device="cpu")
        processor = LoadProcessor(self.model, config)

        request = BatchProcessRequest(
            name="none_module",
            module=None,
            datas=None,
            outputs=None
        )

        # 应该不会抛出异常
        try:
            processor.preprocess(request)
            processor.postprocess(request)
        except Exception as e:
            self.fail(f"处理None模块时不应该抛出异常: {e}")

    def test_none_model_handling(self):
        """测试处理None模型的情况"""
        config = LoadProcessorConfig(device="cpu")
        processor = LoadProcessor(None, config)

        # 应该不会抛出异常
        try:
            processor.pre_run()
            processor.post_run()
        except Exception as e:
            self.fail(f"处理None模型时不应该抛出异常: {e}")


if __name__ == "__main__":
    unittest.main()
