# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
补充测试用例：提升layer_selector.py的代码覆盖率到80%以上

该测试文件专门针对msmodelslim/app/analysis_service/layer_selector.py中
未被充分覆盖的代码行，补充完整的测试用例。
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, call
import torch
import torch.nn as nn

from msmodelslim.app.base import DeviceType
from msmodelslim.app.analysis_service import LayerSelectorAnalysisService
from msmodelslim.app.analysis_service.layer_selector import (
    AnalysisResult,
    get_tokenized_data
)
from msmodelslim.utils.exception import SchemaValidateError


class TestLayerSelectorComprehensive(unittest.TestCase):
    """LayerSelectorAnalysisService的完整测试用例"""

    def setUp(self):
        """测试前的准备工作"""
        self.mock_dataset_loader = MagicMock()
        self.service = LayerSelectorAnalysisService(self.mock_dataset_loader)

    def tearDown(self):
        """测试后的清理工作"""
        pass

    @patch('msmodelslim.app.analysis_service.layer_selector.torch')
    def test_analyze_with_npu_device_compilation(self, mock_torch):
        """测试NPU设备的编译设置"""
        # 创建模拟的NPU设备模型
        mock_model = MagicMock()
        mock_model.device.value = 'npu'

        # 设置模拟返回值
        with patch('msmodelslim.app.analysis_service.layer_selector.AnalysisMethodFactory') as mock_factory:
            mock_method = MagicMock()
            mock_method.name = 'std'
            mock_factory.create_method.return_value = mock_method

            # 模拟_run_analysis返回空列表（测试无数据情况）
            with patch.object(self.service, '_run_analysis', return_value=[]):
                with patch.object(self.service, '_prepare_calibration_data', return_value=None):
                    with patch.object(self.service, '_get_target_layers', return_value=[]):
                        result = self.service.analyze(
                            model=mock_model,
                            patterns=['*'],
                            analysis_config={'metrics': 'std', 'calib_dataset': None}
                        )

                        # 验证NPU编译设置被调用
                        mock_torch.npu.set_compile_mode.assert_called_once_with(jit_compile=False)

                        # 验证返回结果
                        self.assertIsInstance(result, AnalysisResult)
                        self.assertEqual(result.layer_scores, [])

    def test_analyze_with_valid_patterns_none_config(self):
        """测试有效的patterns和None配置"""
        mock_model = MagicMock()
        mock_model.device.value = 'cpu'

        with patch('msmodelslim.app.analysis_service.layer_selector.AnalysisMethodFactory') as mock_factory:
            mock_method = MagicMock()
            mock_method.name = 'quantile'
            mock_factory.create_method.return_value = mock_method

            with patch.object(self.service, '_run_analysis', return_value=[
                {'name': 'layer1', 'score': 0.8}
            ]):
                with patch.object(self.service, '_prepare_calibration_data', return_value=None):
                    with patch.object(self.service, '_get_target_layers', return_value=['layer1']):
                        result = self.service.analyze(
                            model=mock_model,
                            patterns=['*'],
                            analysis_config=None
                        )

                        self.assertIsInstance(result, AnalysisResult)
                        self.assertEqual(result.method, None)  # config为None时method为None
                        self.assertEqual(result.patterns, ['*'])

    def test_analyze_with_empty_config_dict(self):
        """测试空配置字典"""
        mock_model = MagicMock()
        mock_model.device.value = 'cpu'

        with patch('msmodelslim.app.analysis_service.layer_selector.AnalysisMethodFactory') as mock_factory:
            mock_method = MagicMock()
            mock_method.name = 'std'
            mock_factory.create_method.return_value = mock_method

            with patch.object(self.service, '_run_analysis', return_value=[]):
                with patch.object(self.service, '_prepare_calibration_data', return_value=None):
                    with patch.object(self.service, '_get_target_layers', return_value=[]):
                        result = self.service.analyze(
                            model=mock_model,
                            patterns=['attention.*'],
                            analysis_config={}
                        )

                        self.assertIsInstance(result, AnalysisResult)
                        self.assertEqual(result.method, None)  # 空字典中没有metrics
                        self.assertEqual(result.patterns, ['attention.*'])

    def test_analyze_invalid_patterns_empty_list(self):
        """测试空patterns列表"""
        mock_model = MagicMock()
        mock_model.device.value = 'cpu'

        with self.assertRaises(SchemaValidateError) as cm:
            self.service.analyze(
                model=mock_model,
                patterns=[],  # 空列表
                analysis_config={'metrics': 'std'}
            )
        self.assertIn("patterns must be a list", str(cm.exception))

    def test_run_analysis_with_calibration_data_tuple(self):
        """测试_run_analysis使用元组格式的校准数据"""
        # 创建测试模型
        model = nn.Sequential(nn.Linear(10, 5))
        target_layers = ['0']
        analysis_method = MagicMock()

        # 模拟钩子函数
        hook_func = MagicMock()
        analysis_method.get_hook.return_value = hook_func

        # 模拟校准数据（元组格式）
        calib_data = [
            (torch.randn(1, 10), torch.randn(1, 10))  # (input_ids, attention_mask)
        ]

        # 模拟analyze_layers方法
        analysis_method.analyze_layers.return_value = [
            {'name': '0', 'score': 0.5}
        ]

        with patch('msmodelslim.app.analysis_service.layer_selector.tqdm') as mock_tqdm:
            mock_tqdm.return_value = calib_data  # 模拟tqdm迭代器

            result = self.service._run_analysis(model, target_layers, analysis_method, calib_data)

            # 验证结果
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['name'], '0')
            self.assertEqual(result[0]['score'], 0.5)

    def test_run_analysis_with_calibration_data_dict(self):
        """测试_run_analysis使用字典格式的校准数据"""
        # 创建测试模型
        model = nn.Sequential(nn.Linear(10, 5))
        target_layers = ['0']
        analysis_method = MagicMock()

        # 模拟钩子函数
        hook_func = MagicMock()
        analysis_method.get_hook.return_value = hook_func

        # 模拟校准数据（字典格式）
        calib_data = [
            {'input_ids': torch.randn(1, 10), 'attention_mask': torch.randn(1, 10)}
        ]

        # 模拟analyze_layers方法
        analysis_method.analyze_layers.return_value = [
            {'name': '0', 'score': 0.7}
        ]

        with patch('msmodelslim.app.analysis_service.layer_selector.tqdm') as mock_tqdm:
            mock_tqdm.return_value = calib_data

            result = self.service._run_analysis(model, target_layers, analysis_method, calib_data)

            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['score'], 0.7)

    def test_run_analysis_with_unsupported_data_type(self):
        """测试_run_analysis使用不支持的数据类型"""
        model = nn.Sequential(nn.Linear(10, 5))
        target_layers = ['0']
        analysis_method = MagicMock()

        hook_func = MagicMock()
        analysis_method.get_hook.return_value = hook_func

        # 不支持的数据类型
        calib_data = ["unsupported_string"]

        analysis_method.analyze_layers.return_value = []

        with self.assertRaises(NotImplementedError) as cm:
            self.service._run_analysis(model, target_layers, analysis_method, calib_data)

        self.assertIn("Unsupported data type", str(cm.exception))

    def test_run_analysis_no_calibration_data(self):
        """测试_run_analysis无校准数据的情况"""
        model = nn.Sequential(nn.Linear(10, 5))
        target_layers = ['0']
        analysis_method = MagicMock()

        hook_func = MagicMock()
        analysis_method.get_hook.return_value = hook_func

        # 无校准数据
        calib_data = None

        # 模拟analyze_layers返回空结果
        analysis_method.analyze_layers.return_value = []

        with patch('msmodelslim.app.analysis_service.layer_selector.tqdm'):
            result = self.service._run_analysis(model, target_layers, analysis_method, calib_data)

            # 应该返回空列表，因为没有统计数据
            self.assertEqual(result, [])

    def test_run_analysis_no_target_layers(self):
        """测试_run_analysis无目标层的情况"""
        model = nn.Sequential(nn.Linear(10, 5))
        target_layers = []  # 空目标层列表
        analysis_method = MagicMock()

        hook_func = MagicMock()
        analysis_method.get_hook.return_value = hook_func

        calib_data = None
        analysis_method.analyze_layers.return_value = []

        result = self.service._run_analysis(model, target_layers, analysis_method, calib_data)

        # 应该返回空列表
        self.assertEqual(result, [])

    def test_run_analysis_hook_registration_and_removal(self):
        """测试钩子的注册和移除"""
        model = nn.Sequential(nn.Linear(10, 5))
        target_layers = ['0']
        analysis_method = MagicMock()

        hook_func = MagicMock()
        analysis_method.get_hook.return_value = hook_func

        # 模拟钩子对象
        mock_hook = MagicMock()
        hook_func.return_value = mock_hook

        calib_data = None
        analysis_method.analyze_layers.return_value = []

        # 执行分析
        self.service._run_analysis(model, target_layers, analysis_method, calib_data)

        # 验证钩子被正确移除
        mock_hook.remove.assert_called_once()

    def test_print_analysis_results_with_different_disable_levels(self):
        """测试_print_analysis_results不同disable_level值"""
        result = AnalysisResult([
            {'name': 'layer1', 'score': 0.9},
            {'name': 'layer2', 'score': 0.9},  # 相同分数
            {'name': 'layer3', 'score': 0.7},
            {'name': 'layer4', 'score': 0.5}
        ], 'std', ['*'])

        # 测试disable_level = 0
        self.service._print_analysis_results(result, disable_level=0)
        # 测试disable_level = 1
        self.service._print_analysis_results(result, disable_level=1)
        # 测试disable_level超过分组数
        self.service._print_analysis_results(result, disable_level=10)
        # 测试disable_level = -1（无效值）
        self.service._print_analysis_results(result, disable_level=-1)

    def test_print_analysis_results_empty_result(self):
        """测试_print_analysis_results空结果"""
        result = AnalysisResult([], 'std', ['*'])

        # 应该不抛出异常
        self.service._print_analysis_results(result, disable_level=5)

    def test_print_analysis_results_single_layer_group(self):
        """测试_print_analysis_results单个层分组"""
        result = AnalysisResult([
            {'name': 'layer1', 'score': 0.8}
        ], 'quantile', ['attention.*'])

        self.service._print_analysis_results(result, disable_level=1)

    def test_get_tokenized_data_function(self):
        """测试get_tokenized_data函数"""
        # 创建模拟tokenizer
        mock_tokenizer = MagicMock()
        mock_inputs = MagicMock()
        mock_inputs.data = {
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.tensor([[1, 1, 1]])
        }
        mock_tokenizer.return_value = mock_inputs

        calib_list = ['test input']
        device = 'cpu'

        result = get_tokenized_data(mock_tokenizer, calib_list, device)

        # 验证tokenizer被调用
        mock_tokenizer.assert_called_once_with('test input', return_tensors='pt', padding=True)

        # 验证返回结果
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]), 2)  # [input_ids, attention_mask]

    def test_get_tokenized_data_multiple_inputs(self):
        """测试get_tokenized_data多个输入"""
        mock_tokenizer = MagicMock()
        mock_inputs = MagicMock()
        mock_inputs.data = {
            'input_ids': torch.tensor([[1, 2]]),
            'attention_mask': torch.tensor([[1, 1]])
        }
        mock_tokenizer.return_value = mock_inputs

        calib_list = ['input1', 'input2', 'input3']
        device = 'cpu'

        result = get_tokenized_data(mock_tokenizer, calib_list, device)

        # 验证调用次数
        self.assertEqual(mock_tokenizer.call_count, 3)
        # 验证返回结果长度
        self.assertEqual(len(result), 3)

    def test_get_tokenized_data_custom_names(self):
        """测试get_tokenized_data自定义字段名"""
        mock_tokenizer = MagicMock()
        mock_inputs = MagicMock()
        mock_inputs.data = {
            'input_ids': torch.tensor([[1, 2]]),
            'attention_mask': torch.tensor([[1, 1]]),
            'token_type_ids': torch.tensor([[0, 1]])
        }
        mock_tokenizer.return_value = mock_inputs

        calib_list = ['test']
        device = 'cpu'

        result = get_tokenized_data(
            mock_tokenizer, calib_list, device,
            input_ids_name='input_ids',
            attention_mask_name='attention_mask'
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]), 2)

    def test_analyze_with_method_params(self):
        """测试analyze方法带参数的情况"""
        mock_model = MagicMock()
        mock_model.device.value = 'cpu'

        with patch('msmodelslim.app.analysis_service.layer_selector.AnalysisMethodFactory') as mock_factory:
            mock_method = MagicMock()
            mock_method.name = 'quantile'
            mock_factory.create_method.return_value = mock_method

            with patch.object(self.service, '_run_analysis', return_value=[]):
                with patch.object(self.service, '_prepare_calibration_data', return_value=None):
                    with patch.object(self.service, '_get_target_layers', return_value=[]):
                        result = self.service.analyze(
                            model=mock_model,
                            patterns=['*'],
                            analysis_config={
                                'metrics': 'quantile',
                                'calib_dataset': 'test.jsonl',
                                'method_params': {'sample_step': 50}
                            }
                        )

                        # 验证方法工厂被正确调用（带参数）
                        mock_factory.create_method.assert_called_once_with('quantile', sample_step=50)

    def test_run_analysis_with_multiple_hooks(self):
        """测试_run_analysis多个钩子的注册和移除"""
        # 创建包含多个Linear层的模型
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 2)
        )

        # 手动设置named_modules以返回特定的层
        original_named_modules = model.named_modules
        model.named_modules = lambda: [
            ('0', model[0]),
            ('2', model[2])
        ]

        try:
            target_layers = ['0', '2']
            analysis_method = MagicMock()

            hook_func = MagicMock()
            analysis_method.get_hook.return_value = hook_func

            # 模拟两个钩子
            mock_hook1 = MagicMock()
            mock_hook2 = MagicMock()
            hook_func.side_effect = [mock_hook1, mock_hook2]

            calib_data = None
            analysis_method.analyze_layers.return_value = []

            self.service._run_analysis(model, target_layers, analysis_method, calib_data)

            # 验证两个钩子都被移除
            mock_hook1.remove.assert_called_once()
            mock_hook2.remove.assert_called_once()

        finally:
            # 恢复原始方法
            model.named_modules = original_named_modules

    def test_run_analysis_statistics_collection(self):
        """测试统计数据收集过程"""
        model = nn.Sequential(nn.Linear(10, 5))
        target_layers = ['0']
        analysis_method = MagicMock()

        # 创建真正的钩子函数来测试统计收集
        collected_stats = {}

        def mock_hook_func(module, input_tensor, output_tensor, layer_name, stats_dict):
            if layer_name not in stats_dict:
                stats_dict[layer_name] = {'count': 0}
            stats_dict[layer_name]['count'] += 1

        analysis_method.get_hook.return_value = mock_hook_func
        analysis_method.analyze_layers.return_value = []

        calib_data = [
            (torch.randn(1, 10), torch.randn(1, 10))
        ]

        with patch('msmodelslim.app.analysis_service.layer_selector.tqdm') as mock_tqdm:
            mock_tqdm.return_value = calib_data

            self.service._run_analysis(model, target_layers, analysis_method, collected_stats)

            # 验证统计数据被收集（通过analyze_layers的参数验证）
            analysis_method.analyze_layers.assert_called_once()
            call_args = analysis_method.analyze_layers.call_args[0][0]
            self.assertIn('0', call_args)  # 层名在统计数据中

    def test_print_analysis_results_yaml_format(self):
        """测试YAML格式输出"""
        result = AnalysisResult([
            {'name': 'layer1', 'score': 0.8},
            {'name': 'layer2', 'score': 0.6}
        ], 'std', ['*'])

        with patch('msmodelslim.app.analysis_service.layer_selector.clean_output'):
            with patch('msmodelslim.utils.logging.get_logger') as mock_logger:
                mock_logger_instance = MagicMock()
                mock_logger.return_value = mock_logger_instance

                self.service._print_analysis_results(result, disable_level=2)

                # 验证YAML格式输出
                yaml_calls = [call for call in mock_logger_instance.info.call_args_list
                            if 'top 2:' in str(call)]
                self.assertTrue(len(yaml_calls) > 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)