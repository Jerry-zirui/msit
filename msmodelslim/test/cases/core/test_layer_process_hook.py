#  -*- coding: utf-8 -*-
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

import unittest
from typing import Tuple, Optional

import torch
import torch.nn as nn

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.runner.layer_wise_runner import LayerProcessHook


class TestDecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) \
            -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        return (x, None)


class SimpleModel(nn.Module):
    """简单的测试模型，包含一个线性层和一个TransformerDecoder层"""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 10)
        self.decoder = TestDecoderLayer()

    def forward(self, x):
        x = self.linear(x)
        x = self.decoder(x, x)
        return x


class TestLayerProcessHook(unittest.TestCase):
    """测试LayerProcessHook的功能"""

    def setUp(self):
        """测试前的准备工作"""
        self.model = SimpleModel()
        self.hook = LayerProcessHook(self.model)

    def test_set_process_func(self):
        """测试设置处理函数的功能"""
        # 创建一个标志变量
        process_func_called = False

        # 定义处理函数
        def process_func(name, module):
            nonlocal process_func_called
            process_func_called = True
            self.assertEqual(name, "test")
            self.assertEqual(module, self.model)

        # 设置处理函数
        self.hook.set_process_func(process_func)

        # 调用处理函数
        self.hook.process(BatchProcessRequest("test", self.model, []))

        # 验证处理函数是否被调用
        self.assertTrue(process_func_called)

    def test_process_without_func(self):
        """测试没有设置处理函数时的处理功能"""
        # 调用处理函数，不应该抛出异常
        self.hook.process(BatchProcessRequest("test", self.model, []))

    def test_process_with_func(self):
        """测试设置了处理函数时的处理功能"""
        # 创建一个标志变量
        process_func_called = False

        # 定义处理函数
        def process_func(name, module):
            nonlocal process_func_called
            process_func_called = True

        # 设置处理函数
        self.hook.set_process_func(process_func)

        # 调用处理函数
        self.hook.process(BatchProcessRequest("test", self.model, []))

        # 验证处理函数是否被调用
        self.assertTrue(process_func_called)


if __name__ == '__main__':
    unittest.main()
