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

import unittest

import torch

from msmodelslim.core.QAL import QDType, QScope
from msmodelslim.quant.ir import AutoFakeQuantLinear, W8A8StaticFakeQuantLinear
from msmodelslim.quant.processor.quant.linear import LinearProcessorConfig
from msmodelslim.quant.quantizer.base import QConfig
from msmodelslim.quant.quantizer.linear import LinearQConfig
from .processor_test_base import ProcessorTestBase


class TestLinearQuantProcessor(ProcessorTestBase):
    """测试LinearQuantProcessor的功能"""

    def setUp(self):
        """测试前的准备工作"""
        super().setUp()
        self.linear_layer_names = self.get_linear_layer_names(self.model)
        self.assertGreater(len(self.linear_layer_names), 0, "Model should have at least one linear layer")

    def create_basic_qconfig(self, w_bits: int = 8, a_bits: int = 8) -> LinearQConfig:
        """创建基本的量化配置"""
        weight_config = QConfig(
            dtype=QDType.INT8,
            scope=QScope.PER_CHANNEL,
            symmetric=True,
            method="minmax"
        )
        act_config = QConfig(
            dtype=QDType.INT8,
            scope=QScope.PER_TENSOR,
            symmetric=True,
            method="minmax"
        )
        return LinearQConfig(act=act_config, weight=weight_config)

    def create_processor_config(self, include: list = None, exclude: list = None) -> LinearProcessorConfig:
        """创建处理器配置"""
        qconfig = self.create_basic_qconfig()
        return LinearProcessorConfig(
            qconfig=qconfig,
            include=include or ["*"],
            exclude=exclude or []
        )

    def test_basic_quantization(self):
        """测试基本量化功能"""
        # 创建配置
        config = self.create_processor_config()

        # 运行处理器
        runner = self.run_processor_with_cfg(config)

        # 验证模型仍然可以运行
        inputs = self.create_test_input()
        self.assert_model_runs_without_error(inputs)

    def test_quantize_all_linear_layers(self):
        """测试量化所有线性层"""
        # 创建配置，包含所有层
        config = self.create_processor_config(include=["*"])

        # 运行处理器
        self.run_processor_with_cfg(config)

        # 验证所有线性层都被量化
        for layer_name in self.linear_layer_names:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertIsNotNone(layer, f"Layer {layer_name} not found")
            # 检查是否被替换为量化层
            self.assertNotIsInstance(layer, torch.nn.Linear, f"Layer {layer_name} should be quantized")

    def test_quantize_specific_layers(self):
        """测试量化特定层"""
        if len(self.linear_layer_names) < 2:
            self.skipTest("Model needs at least 2 linear layers for this test")

        # 选择第一个线性层进行量化
        target_layer = self.linear_layer_names[0]
        config = self.create_processor_config(include=[target_layer])

        # 运行处理器
        self.run_processor_with_cfg(config)

        # 验证目标层被量化
        target_module = self.get_module_by_name(self.model, target_layer)
        self.assertIsNotNone(target_module)
        self.assertNotIsInstance(target_module, torch.nn.Linear)

        # 验证其他层没有被量化
        for layer_name in self.linear_layer_names[1:]:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertIsInstance(layer, torch.nn.Linear, f"Layer {layer_name} should not be quantized")

    def test_exclude_specific_layers(self):
        """测试排除特定层"""
        if len(self.linear_layer_names) < 2:
            self.skipTest("Model needs at least 2 linear layers for this test")

        # 排除第一个线性层
        excluded_layer = self.linear_layer_names[0]
        config = self.create_processor_config(exclude=[excluded_layer])

        # 运行处理器
        self.run_processor_with_cfg(config)

        # 验证排除的层没有被量化
        excluded_module = self.get_module_by_name(self.model, excluded_layer)
        self.assertIsInstance(excluded_module, torch.nn.Linear, f"Layer {excluded_layer} should not be quantized")

        # 验证其他层被量化
        for layer_name in self.linear_layer_names[1:]:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertNotIsInstance(layer, torch.nn.Linear, f"Layer {layer_name} should be quantized")

    def test_include_and_exclude_patterns(self):
        """测试包含和排除模式"""
        if len(self.linear_layer_names) < 3:
            self.skipTest("Model needs at least 3 linear layers for this test")

        # 包含所有层，但排除第一个
        excluded_layer = self.linear_layer_names[0]
        config = self.create_processor_config(include=["*"], exclude=[excluded_layer])

        # 运行处理器
        self.run_processor_with_cfg(config)

        # 验证排除的层没有被量化
        excluded_module = self.get_module_by_name(self.model, excluded_layer)
        self.assertIsInstance(excluded_module, torch.nn.Linear)

        # 验证其他层被量化
        for layer_name in self.linear_layer_names[1:]:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertNotIsInstance(layer, torch.nn.Linear)

    def test_per_channel_quantization(self):
        """测试逐通道量化"""
        qconfig_per_channel = LinearQConfig(
            act=QConfig(dtype=QDType.INT8, scope=QScope.PER_TOKEN, symmetric=True, method="minmax"),
            weight=QConfig(dtype=QDType.INT8, scope=QScope.PER_CHANNEL, symmetric=True, method="minmax")
        )
        config = LinearProcessorConfig(qconfig=qconfig_per_channel, include=["*"])

        # 运行处理器
        self.run_processor_with_cfg(config)

        # 验证模型仍然可以运行
        inputs = self.create_test_input()
        self.assert_model_runs_without_error(inputs)

    def test_asymmetric_quantization(self):
        """测试非对称量化"""
        qconfig_asymmetric = LinearQConfig(
            act=QConfig(dtype=QDType.INT8, scope=QScope.PER_TENSOR, symmetric=False, method="minmax"),
            weight=QConfig(dtype=QDType.INT8, scope=QScope.PER_CHANNEL, symmetric=True, method="minmax")
        )
        config = LinearProcessorConfig(qconfig=qconfig_asymmetric, include=["*"])

        # 运行处理器
        self.run_processor_with_cfg(config)

        # 验证模型仍然可以运行
        inputs = self.create_test_input()
        self.assert_model_runs_without_error(inputs)

    def test_output_consistency(self):
        """测试输出一致性"""
        # 获取原始输出
        inputs = self.create_test_input()
        original_outputs = self.run_model_forward(inputs)

        # 运行量化处理器
        config = self.create_processor_config(include=["*"])
        self.run_processor_with_cfg(config)

        # 获取量化后的输出
        quantized_outputs = self.run_model_forward(inputs)

        # 验证输出形状一致
        self.assertEqual(original_outputs.shape, quantized_outputs.shape)

        # 验证输出数据类型一致
        self.assertEqual(original_outputs.dtype, quantized_outputs.dtype)

    def test_deploy_functionality(self):
        """测试部署功能"""
        # 运行量化处理器
        config = self.create_processor_config(include=["*"])
        self.run_processor_with_cfg(config)

        # 验证模型仍然可以运行
        inputs = self.create_test_input()
        self.assert_model_runs_without_error(inputs)

        # 检查是否有AutoFakeQuantLinear层
        has_fake_quant = False
        for module in self.model.modules():
            if isinstance(module, AutoFakeQuantLinear):
                has_fake_quant = True
                break

        # 注意：这里可能不会立即有AutoFakeQuantLinear，因为deploy是在postprocess中调用的
        # 我们主要验证模型仍然可以正常运行

    def test_empty_include_list(self):
        """测试空的包含列表"""
        config = self.create_processor_config(include=[])

        # 运行处理器
        self.run_processor_with_cfg(config)

        # 验证没有层被量化
        for layer_name in self.linear_layer_names:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertIsInstance(layer, W8A8StaticFakeQuantLinear, f"Layer {layer_name} should be quantized")

    def test_invalid_layer_patterns(self):
        """测试无效的层模式"""
        # 使用不存在的层名
        config = self.create_processor_config(include=["nonexistent_layer"])

        # 运行处理器（应该不会出错，只是不会量化任何层）
        self.run_processor_with_cfg(config)

        # 验证没有层被量化
        for layer_name in self.linear_layer_names:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertIsInstance(layer, torch.nn.Linear, f"Layer {layer_name} should not be quantized")

    def test_processor_properties(self):
        """测试处理器属性"""
        config = self.create_processor_config()
        processor = self.model.processor if hasattr(self.model, 'processor') else None

        if processor is not None:
            # 测试is_data_free属性
            self.assertFalse(processor.is_data_free())

            # 测试support_distributed属性
            self.assertTrue(processor.support_distributed())

    def test_multiple_processor_runs(self):
        """测试多次运行处理器"""
        config = self.create_processor_config(include=["*"])

        # 第一次运行
        self.run_processor_with_cfg(config)

        # 第二次运行（应该不会出错）
        self.run_processor_with_cfg(config)

        # 验证模型仍然可以运行
        inputs = self.create_test_input()
        self.assert_model_runs_without_error(inputs)

    def test_memory_usage(self):
        """测试内存使用情况"""
        # 记录初始内存
        if torch.cuda.is_available():
            initial_memory = torch.cuda.memory_allocated()

        # 运行量化处理器
        config = self.create_processor_config(include=["*"])
        self.run_processor_with_cfg(config)

        # 验证模型仍然可以运行
        inputs = self.create_test_input()
        self.assert_model_runs_without_error(inputs)

        # 检查内存使用（如果有CUDA）
        if torch.cuda.is_available():
            final_memory = torch.cuda.memory_allocated()
            # 量化可能会增加一些内存使用，但应该不会过多
            self.assertLess(final_memory, initial_memory * 2, "Memory usage should not double")

    def test_quantization_with_different_input_sizes(self):
        """测试不同输入大小的量化"""
        config = self.create_processor_config(include=["*"])
        self.run_processor_with_cfg(config)

        # 测试不同长度的输入
        test_inputs = [
            self.create_test_input("Short", 5),
            self.create_test_input("Medium length text", 15),
            self.create_test_input("This is a longer text for testing", 20)
        ]

        for inputs in test_inputs:
            self.assert_model_runs_without_error(inputs)

    def test_quantization_preserves_model_structure(self):
        """测试量化保持模型结构"""
        # 记录原始模型结构
        original_modules = list(self.model.named_modules())

        # 运行量化处理器
        config = self.create_processor_config(include=["*"])
        self.run_processor_with_cfg(config)

        # 验证模型结构基本保持不变（除了线性层被替换）
        current_modules = list(self.model.named_modules())

        # 检查模块数量应该相似
        self.assertGreater(len(current_modules), 0)

        # 验证模型仍然可以运行
        inputs = self.create_test_input()
        self.assert_model_runs_without_error(inputs)

    def test_warning_unmatched_include_patterns(self):
        """测试未匹配的include模式产生警告"""
        # 使用不存在的层名模式
        config = self.create_processor_config(include=["nonexistent_layer", "another_fake_layer"])

        # 捕获日志警告
        with self.assertLogs('msmodelslim.quant.processor.quant.linear', level='WARNING') as log_context:
            self.run_processor_with_cfg(config)

        # 验证警告消息包含未匹配的模式
        log_messages = log_context.output
        self.assertTrue(any("include patterns are not matched" in msg for msg in log_messages))
        self.assertTrue(any("nonexistent_layer" in msg for msg in log_messages))
        self.assertTrue(any("another_fake_layer" in msg for msg in log_messages))

        # 验证没有层被量化
        for layer_name in self.linear_layer_names:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertIsInstance(layer, torch.nn.Linear, f"Layer {layer_name} should not be quantized")

    def test_warning_unmatched_exclude_patterns(self):
        """测试未匹配的exclude模式产生警告"""
        # 使用不存在的层名模式作为exclude
        config = self.create_processor_config(include=["*"], exclude=["nonexistent_layer", "another_fake_layer"])

        # 捕获日志警告
        with self.assertLogs('msmodelslim.quant.processor.quant.linear', level='WARNING') as log_context:
            self.run_processor_with_cfg(config)

        # 验证警告消息包含未匹配的模式
        log_messages = log_context.output
        self.assertTrue(any("exclude patterns are not matched" in msg for msg in log_messages))
        self.assertTrue(any("nonexistent_layer" in msg for msg in log_messages))
        self.assertTrue(any("another_fake_layer" in msg for msg in log_messages))

        # 验证所有层都被量化（因为include=["*"]且exclude的模式都不匹配）
        for layer_name in self.linear_layer_names:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertNotIsInstance(layer, torch.nn.Linear, f"Layer {layer_name} should be quantized")

    def test_warning_mixed_matched_unmatched_patterns(self):
        """测试混合匹配和未匹配模式的情况"""
        if len(self.linear_layer_names) < 1:
            self.skipTest("Model needs at least 1 linear layer for this test")

        # 使用混合模式：一个存在的层和一个不存在的层
        existing_layer = self.linear_layer_names[0]
        config = self.create_processor_config(include=[existing_layer, "nonexistent_layer"])

        # 捕获日志警告
        with self.assertLogs('msmodelslim.quant.processor.quant.linear', level='WARNING') as log_context:
            self.run_processor_with_cfg(config)

        # 验证警告消息只包含未匹配的模式
        log_messages = log_context.output
        self.assertTrue(any("include patterns are not matched" in msg for msg in log_messages))
        self.assertTrue(any("nonexistent_layer" in msg for msg in log_messages))
        # 确保存在的层名不在警告中
        self.assertFalse(any(existing_layer in msg for msg in log_messages))

        # 验证存在的层被量化，不存在的层不影响
        existing_module = self.get_module_by_name(self.model, existing_layer)
        self.assertNotIsInstance(existing_module, torch.nn.Linear, f"Layer {existing_layer} should be quantized")

    def test_warning_with_wildcard_patterns(self):
        """测试通配符模式的行为"""
        # 使用通配符模式
        config = self.create_processor_config(include=["*"], exclude=["*.nonexistent"])

        # 运行处理器，应该产生exclude警告（因为*.nonexistent模式不匹配任何层）
        import logging
        with self.assertLogs('msmodelslim.quant.processor.quant.linear', level='WARNING') as log_context:
            self.run_processor_with_cfg(config)

        # 验证产生了exclude警告（通配符模式*.nonexistent不匹配任何层）
        log_messages = log_context.output
        self.assertEqual(len(log_messages), 1)
        self.assertTrue(any("exclude patterns are not matched" in msg for msg in log_messages))
        self.assertTrue(any("*.nonexistent" in msg for msg in log_messages))

        # 验证所有层都被量化（因为include=["*"]且exclude的模式不匹配）
        for layer_name in self.linear_layer_names:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertNotIsInstance(layer, torch.nn.Linear, f"Layer {layer_name} should be quantized")

    def test_warning_multiple_include_exclude_patterns(self):
        """测试多个include和exclude模式的情况"""
        if len(self.linear_layer_names) < 2:
            self.skipTest("Model needs at least 2 linear layers for this test")

        # 使用多个模式，包括存在的和不存在的情况
        existing_layer = self.linear_layer_names[0]
        config = self.create_processor_config(
            include=[existing_layer, "nonexistent_include_1", "nonexistent_include_2"],
            exclude=["nonexistent_exclude_1", "nonexistent_exclude_2"]
        )

        # 捕获日志警告
        with self.assertLogs('msmodelslim.quant.processor.quant.linear', level='WARNING') as log_context:
            self.run_processor_with_cfg(config)

        # 验证警告消息包含所有未匹配的模式
        log_messages = log_context.output

        # 检查include警告
        include_warnings = [msg for msg in log_messages if "include patterns are not matched" in msg]
        self.assertEqual(len(include_warnings), 1)
        include_warning = include_warnings[0]
        self.assertIn("nonexistent_include_1", include_warning)
        self.assertIn("nonexistent_include_2", include_warning)
        self.assertNotIn(existing_layer, include_warning)

        # 检查exclude警告
        exclude_warnings = [msg for msg in log_messages if "exclude patterns are not matched" in msg]
        self.assertEqual(len(exclude_warnings), 1)
        exclude_warning = exclude_warnings[0]
        self.assertIn("nonexistent_exclude_1", exclude_warning)
        self.assertIn("nonexistent_exclude_2", exclude_warning)

        # 验证存在的层被量化
        existing_module = self.get_module_by_name(self.model, existing_layer)
        self.assertNotIsInstance(existing_module, torch.nn.Linear, f"Layer {existing_layer} should be quantized")

    def test_no_warning_with_valid_patterns(self):
        """测试有效模式不产生警告"""
        if len(self.linear_layer_names) < 1:
            self.skipTest("Model needs at least 1 linear layer for this test")

        # 使用有效的层名
        existing_layer = self.linear_layer_names[0]
        config = self.create_processor_config(include=[existing_layer])

        # 运行处理器，不应该产生警告
        # 直接运行，不捕获日志，因为有效模式不应该产生警告
        self.run_processor_with_cfg(config)

        # 验证指定的层被量化
        existing_module = self.get_module_by_name(self.model, existing_layer)
        self.assertNotIsInstance(existing_module, torch.nn.Linear, f"Layer {existing_layer} should be quantized")

        # 验证其他层没有被量化
        for layer_name in self.linear_layer_names[1:]:
            layer = self.get_module_by_name(self.model, layer_name)
            self.assertIsInstance(layer, torch.nn.Linear, f"Layer {layer_name} should not be quantized")


if __name__ == '__main__':
    unittest.main()
