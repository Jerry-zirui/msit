# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
综合测试用例：验证分析模块的完整功能覆盖
包括CLI、APP和分析服务模块的所有功能
目标覆盖率：>80%
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open
from argparse import Namespace

import torch
import torch.nn as nn

from msmodelslim.app.base import DeviceType
from msmodelslim.utils.exception import SchemaValidateError


class TestComprehensiveAnalysisCoverage(unittest.TestCase):
    """综合测试分析模块的所有功能"""

    def setUp(self):
        """测试前的准备工作"""
        self.temp_dir = tempfile.mkdtemp()
        self.dataset_dir = Path(self.temp_dir) / "lab_calib"
        self.dataset_dir.mkdir()

        # 创建模拟的校准数据集文件
        self.calib_file = self.dataset_dir / "boolq.jsonl"
        with open(self.calib_file, 'w') as f:
            f.write('{"data": "mock calibration data"}')

        # 创建模型文件
        self.model_path = Path(self.temp_dir) / "model"
        self.model_path.mkdir()

    def tearDown(self):
        """测试后的清理工作"""
        import shutil
        shutil.rmtree(self.temp_dir)


class TestCLIAnalysisModule(TestComprehensiveAnalysisCoverage):
    """测试CLI分析模块"""

    @patch('msmodelslim.cli.analysis.__main__.LayerAnalysisApplication')
    @patch('msmodelslim.cli.analysis.__main__.ModelFactory')
    @patch('msmodelslim.cli.analysis.__main__.FileDatasetLoader')
    @patch('msmodelslim.cli.analysis.__main__.get_valid_read_path')
    def test_main_function_success(self, mock_get_path, mock_dataset_loader,
                                   mock_model_factory, mock_app):
        """测试main函数正常执行"""
        from msmodelslim.cli.analysis.__main__ import main

        # 准备模拟对象
        mock_get_path.return_value = self.dataset_dir
        mock_dataset_instance = MagicMock()
        mock_dataset_loader.return_value = mock_dataset_instance
        mock_model_factory_instance = MagicMock()
        mock_model_factory.create.return_value = mock_model_factory_instance
        mock_app_instance = MagicMock()
        mock_app.return_value = mock_app_instance
        mock_result = MagicMock()
        mock_app_instance.analyze.return_value = mock_result

        # 创建模拟参数
        args = Namespace(
            model_type="Qwen2.5-7B-Instruct",
            model_path=str(self.model_path),
            pattern=["*"],
            device="npu",
            metrics="std",
            calib_dataset="boolq.jsonl",
            topk=15,
            trust_remote_code=False
        )

        # 执行测试
        result = main(args)

        # 验证调用
        mock_get_path.assert_called_once()
        mock_dataset_loader.assert_called_once_with(self.dataset_dir)
        mock_model_factory.create.assert_called_once()
        mock_app.assert_called_once()
        mock_app_instance.analyze.assert_called_once()
        self.assertEqual(result, mock_result)

    @patch('msmodelslim.cli.analysis.__main__.LayerAnalysisApplication')
    @patch('msmodelslim.cli.analysis.__main__.ModelFactory')
    @patch('msmodelslim.cli.analysis.__main__.FileDatasetLoader')
    @patch('msmodelslim.cli.analysis.__main__.get_valid_read_path')
    def test_main_function_with_exception(self, mock_get_path, mock_dataset_loader,
                                          mock_model_factory, mock_app):
        """测试main函数异常处理"""
        from msmodelslim.cli.analysis.__main__ import main

        # 准备模拟对象，让analyze抛出异常
        mock_get_path.return_value = self.dataset_dir
        mock_dataset_instance = MagicMock()
        mock_dataset_loader.return_value = mock_dataset_instance
        mock_model_factory_instance = MagicMock()
        mock_model_factory.create.return_value = mock_model_factory_instance
        mock_app_instance = MagicMock()
        mock_app.return_value = mock_app_instance
        mock_app_instance.analyze.side_effect = Exception("Test exception")

        # 创建模拟参数
        args = Namespace(
            model_type="Qwen2.5-7B-Instruct",
            model_path=str(self.model_path),
            pattern=["*"],
            device="npu",
            metrics="std",
            calib_dataset="boolq.jsonl",
            topk=15,
            trust_remote_code=False
        )

        # 执行测试，期望抛出异常
        with self.assertRaises(Exception):
            main(args)

    @patch('msmodelslim.cli.analysis.__main__.os.path.dirname')
    @patch('msmodelslim.cli.analysis.__main__.os.path.abspath')
    @patch('msmodelslim.cli.analysis.__main__.os.path.join')
    @patch('msmodelslim.cli.analysis.__main__.get_valid_read_path')
    def test_get_dataset_dir(self, mock_get_path, mock_join, mock_abspath, mock_dirname):
        """测试get_dataset_dir函数"""
        from msmodelslim.cli.analysis.__main__ import get_dataset_dir

        # 准备模拟
        mock_dirname.return_value = "/path/to/cli"
        mock_abspath.return_value = "/absolute/path/to/lab_calib"
        mock_join.return_value = "/absolute/path/to/lab_calib"
        mock_get_path.return_value = Path("/absolute/path/to/lab_calib")

        # 执行测试
        result = get_dataset_dir()

        # 验证结果
        self.assertEqual(result, Path("/absolute/path/to/lab_calib"))
        mock_get_path.assert_called_once_with("/absolute/path/to/lab_calib", is_dir=True)


class TestAppAnalysisModule(TestComprehensiveAnalysisCoverage):
    """测试APP分析模块"""

    def test_layer_analysis_application_init(self):
        """测试LayerAnalysisApplication初始化"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        mock_service = MagicMock()
        mock_factory = MagicMock()

        app = LayerAnalysisApplication(mock_service, mock_factory)

        self.assertEqual(app.analysis_service, mock_service)
        self.assertEqual(app.model_factory, mock_factory)

    def test_analyze_with_valid_parameters(self):
        """测试analyze方法使用有效参数"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        # 创建模拟对象
        mock_service = MagicMock()
        mock_model_factory = MagicMock()
        mock_model_adapter = MagicMock()
        mock_result = MagicMock()

        # 设置模拟返回值
        mock_model_factory.return_value.return_value = mock_model_adapter
        mock_service.analyze.return_value = mock_result

        app = LayerAnalysisApplication(mock_service, mock_model_factory)

        # 调用analyze方法
        result = app.analyze(
            model_type="Qwen2.5-7B-Instruct",
            model_path=self.model_path,
            patterns=["*"],
            device=DeviceType.NPU,
            metrics="std",
            calib_dataset="boolq.jsonl",
            topk=15,
            trust_remote_code=False
        )

        # 验证结果
        self.assertEqual(result, mock_result)

        # 验证模型工厂调用
        mock_model_factory.assert_called_once()
        mock_model_factory.return_value.assert_called_once_with(
            model_type="Qwen2.5-7B-Instruct",
            ori_path=self.model_path,
            device=DeviceType.NPU,
            trust_remote_code=False
        )

        # 验证分析服务调用
        mock_service.analyze.assert_called_once_with(
            model=mock_model_adapter,
            patterns=["*"],
            analysis_config={
                'metrics': 'std',
                'calib_dataset': 'boolq.jsonl',
                'method_params': {}
            }
        )

        # 验证结果导出
        mock_service.export_results.assert_called_once_with(result, 15)

    def test_analyze_with_enum_metrics(self):
        """测试analyze方法使用枚举metrics"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication, AnalysisMetrics

        mock_service = MagicMock()
        mock_model_factory = MagicMock()
        mock_model_adapter = MagicMock()
        mock_result = MagicMock()

        mock_model_factory.return_value.return_value = mock_model_adapter
        mock_service.analyze.return_value = mock_result

        app = LayerAnalysisApplication(mock_service, mock_model_factory)

        result = app.analyze(
            model_type="Qwen2.5-7B-Instruct",
            model_path=self.model_path,
            patterns=["*"],
            device=DeviceType.NPU,
            metrics=AnalysisMetrics.KURTOSIS,
            calib_dataset="boolq.jsonl",
            topk=15,
            trust_remote_code=False
        )

        # 验证metrics被正确转换为字符串
        mock_service.analyze.assert_called_once_with(
            model=mock_model_adapter,
            patterns=["*"],
            analysis_config={
                'metrics': 'kurtosis',
                'calib_dataset': 'boolq.jsonl',
                'method_params': {}
            }
        )

    def test_analyze_parameter_validation(self):
        """测试analyze方法的参数验证"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        mock_service = MagicMock()
        mock_model_factory = MagicMock()

        app = LayerAnalysisApplication(mock_service, mock_model_factory)

        # 测试无效的model_type类型
        with self.assertRaises(SchemaValidateError):
            app.analyze(
                model_type=123,  # 应该是字符串
                model_path=self.model_path,
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )

        # 测试无效的model_path类型
        with self.assertRaises(SchemaValidateError):
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path="not_a_path",  # 应该是Path对象
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )

        # 测试无效的patterns类型
        with self.assertRaises(SchemaValidateError):
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.model_path,
                patterns="not_a_list",  # 应该是列表
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )

        # 测试无效的device类型
        with self.assertRaises(SchemaValidateError):
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.model_path,
                patterns=["*"],
                device="invalid_device",  # 应该是DeviceType枚举
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )

        # 测试无效的metrics值
        with self.assertRaises(SchemaValidateError):
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.model_path,
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="invalid_metrics",  # 无效的metrics值
                calib_dataset="boolq.jsonl",
                topk=15,
                trust_remote_code=False
            )

        # 测试无效的calib_dataset格式
        with self.assertRaises(SchemaValidateError):
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.model_path,
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="invalid.txt",  # 无效的文件格式
                topk=15,
                trust_remote_code=False
            )

        # 测试无效的topk值
        with self.assertRaises(SchemaValidateError):
            app.analyze(
                model_type="Qwen2.5-7B-Instruct",
                model_path=self.model_path,
                patterns=["*"],
                device=DeviceType.NPU,
                metrics="std",
                calib_dataset="boolq.jsonl",
                topk=0,  # 无效的topk值
                trust_remote_code=False
            )

    def test_internal_analyze_method(self):
        """测试内部_analyze方法"""
        from msmodelslim.app.analysis.application import LayerAnalysisApplication

        mock_service = MagicMock()
        mock_model_factory = MagicMock()
        mock_model_adapter = MagicMock()
        mock_result = MagicMock()

        mock_model_factory.return_value.return_value = mock_model_adapter
        mock_service.analyze.return_value = mock_result

        app = LayerAnalysisApplication(mock_service, mock_model_factory)

        # 调用内部方法
        result = app._analyze(
            model_type="Qwen2.5-7B-Instruct",
            model_path=self.model_path,
            patterns=["*"],
            device=DeviceType.NPU,
            metrics="std",
            calib_dataset="boolq.jsonl",
            topk=15,
            trust_remote_code=False
        )

        self.assertEqual(result, mock_result)


class TestAnalysisServiceModule(TestComprehensiveAnalysisCoverage):
    """测试分析服务模块"""

    def test_base_analysis_service_init(self):
        """测试BaseAnalysisService初始化"""
        from msmodelslim.app.analysis_service.base import BaseAnalysisService

        mock_dataset_loader = MagicMock()
        service = BaseAnalysisService(mock_dataset_loader)

        self.assertEqual(service.dataset_loader, mock_dataset_loader)

    def test_layer_selector_analysis_service_init(self):
        """测试LayerSelectorAnalysisService初始化"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        self.assertEqual(service.dataset_loader, mock_dataset_loader)

    @patch('msmodelslim.app.analysis_service.layer_selector.AnalysisMethodFactory')
    @patch('msmodelslim.app.analysis_service.layer_selector.AnalysisTargetMatcher')
    def test_analyze_method(self, mock_matcher, mock_factory):
        """测试analyze方法"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService, AnalysisResult

        # 创建模拟对象
        mock_dataset_loader = MagicMock()
        mock_model = MagicMock()
        mock_model.device = MagicMock()
        mock_model.device.value = 'cpu'

        service = LayerSelectorAnalysisService(mock_dataset_loader)

        # 设置模拟返回值
        mock_matcher.get_linear_conv_layers.return_value = ['layer1', 'layer2']
        mock_matcher.filter_layers_by_patterns.return_value = ['layer1', 'layer2']
        mock_factory.create_method.return_value = MagicMock()
        mock_factory.create_method.return_value.name = 'test_method'

        # 模拟_run_analysis方法
        with patch.object(service, '_prepare_calibration_data', return_value=None):
            with patch.object(service, '_get_target_layers', return_value=['layer1', 'layer2']):
                with patch.object(service, '_run_analysis', return_value=[{'name': 'layer1', 'score': 1.0}]):
                    result = service.analyze(
                        model=mock_model,
                        patterns=['*'],
                        analysis_config={'metrics': 'std', 'calib_dataset': 'test.jsonl'}
                    )

        # 验证结果
        self.assertIsInstance(result, AnalysisResult)
        self.assertEqual(result.layer_scores, [{'name': 'layer1', 'score': 1.0}])
        self.assertEqual(result.method, 'std')
        self.assertEqual(result.patterns, ['*'])

    def test_analyze_with_invalid_model(self):
        """测试analyze方法使用无效的model"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        with self.assertRaises(SchemaValidateError):
            service.analyze(
                model="not_a_model_adapter",  # 无效的model类型
                patterns=['*'],
                analysis_config={}
            )

    def test_analyze_with_invalid_patterns(self):
        """测试analyze方法使用无效的patterns"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        mock_model = MagicMock()
        mock_model.device = MagicMock()
        mock_model.device.value = 'cpu'

        with self.assertRaises(SchemaValidateError):
            service.analyze(
                model=mock_model,
                patterns="not_a_list",  # 无效的patterns类型
                analysis_config={}
            )

    def test_prepare_calibration_data(self):
        """测试_prepare_calibration_data方法"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        mock_model = MagicMock()
        mock_model.tokenizer = MagicMock()

        # 测试有校准数据集的情况
        mock_dataset = ['sample1', 'sample2']
        mock_dataset_loader.get_dataset_by_name.return_value = mock_dataset

        with patch('msmodelslim.app.analysis_service.layer_selector.get_tokenized_data') as mock_tokenize:
            mock_tokenize.return_value = ['tokenized_data']
            result = service._prepare_calibration_data(mock_model, 'test.jsonl')

        mock_dataset_loader.get_dataset_by_name.assert_called_once_with('test.jsonl')
        mock_tokenize.assert_called_once()
        self.assertEqual(result, ['tokenized_data'])

    def test_prepare_calibration_data_no_dataset(self):
        """测试_prepare_calibration_data方法无校准数据集"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        mock_model = MagicMock()

        result = service._prepare_calibration_data(mock_model, None)

        self.assertIsNone(result)

    def test_get_target_layers(self):
        """测试_get_target_layers方法"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        mock_model = MagicMock()

        with patch('msmodelslim.app.analysis_service.layer_selector.AnalysisTargetMatcher') as mock_matcher:
            mock_matcher.get_linear_conv_layers.return_value = ['layer1', 'layer2', 'layer3']
            mock_matcher.filter_layers_by_patterns.return_value = ['layer1', 'layer2']

            result = service._get_target_layers(mock_model, ['layer*'])

        mock_matcher.get_linear_conv_layers.assert_called_once_with(mock_model)
        mock_matcher.filter_layers_by_patterns.assert_called_once_with(['layer1', 'layer2', 'layer3'], ['layer*'])
        self.assertEqual(result, ['layer1', 'layer2'])

    def test_run_analysis_with_calibration_data(self):
        """测试_run_analysis方法有校准数据"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        # 创建模拟模型
        mock_model = MagicMock()
        mock_layer = MagicMock()
        mock_model.named_modules.return_value = [('layer1', mock_layer)]

        # 模拟校准数据
        calib_data = [('input1', 'mask1'), ('input2', 'mask2')]

        # 模拟分析方法
        mock_analysis_method = MagicMock()
        mock_hook = MagicMock()
        mock_analysis_method.get_hook.return_value = mock_hook
        mock_analysis_method.analyze_layers.return_value = [{'name': 'layer1', 'score': 1.0}]

        # 执行测试
        with patch('torch.no_grad'):
            result = service._run_analysis(mock_model, ['layer1'], mock_analysis_method, calib_data)

        # 验证结果
        self.assertEqual(result, [{'name': 'layer1', 'score': 1.0}])

    def test_run_analysis_without_calibration_data(self):
        """测试_run_analysis方法无校准数据"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        mock_model = MagicMock()
        mock_layer = MagicMock()
        mock_model.named_modules.return_value = [('layer1', mock_layer)]

        mock_analysis_method = MagicMock()
        mock_analysis_method.analyze_layers.return_value = []

        result = service._run_analysis(mock_model, ['layer1'], mock_analysis_method, None)

        self.assertEqual(result, [])

    def test_export_results(self):
        """测试export_results方法"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService, AnalysisResult

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        result = AnalysisResult(
            layer_scores=[{'name': 'layer1', 'score': 2.0}, {'name': 'layer2', 'score': 1.0}],
            method='test',
            patterns=['*']
        )

        with patch.object(service, '_print_analysis_results') as mock_print:
            service.export_results(result, 10)

        mock_print.assert_called_once_with(result, 10)

    def test_print_analysis_results(self):
        """测试_print_analysis_results方法"""
        from msmodelslim.app.analysis_service.layer_selector import LayerSelectorAnalysisService, AnalysisResult

        mock_dataset_loader = MagicMock()
        service = LayerSelectorAnalysisService(mock_dataset_loader)

        result = AnalysisResult(
            layer_scores=[
                {'name': 'layer1', 'score': 2.0},
                {'name': 'layer2', 'score': 1.0},
                {'name': 'layer3', 'score': 3.0}
            ],
            method='test',
            patterns=['*']
        )

        with patch('msmodelslim.utils.logging.get_logger') as mock_logger:
            service._print_analysis_results(result, 2)

        # 验证日志调用
        self.assertTrue(mock_logger.return_value.info.called)


class TestAnalysisMethods(TestComprehensiveAnalysisCoverage):
    """测试分析方法"""

    def test_analysis_target_matcher_get_linear_conv_layers(self):
        """测试AnalysisTargetMatcher的get_linear_conv_layers方法"""
        from msmodelslim.app.analysis_service.analysis_methods import AnalysisTargetMatcher

        # 创建模拟模型
        mock_model = MagicMock()

        # 创建模拟层
        mock_linear = MagicMock(spec=nn.Linear)
        mock_conv = MagicMock(spec=nn.Conv2d)
        mock_other = MagicMock()

        mock_model.named_modules.return_value = [
            ('linear1', mock_linear),
            ('conv1', mock_conv),
            ('other1', mock_other)
        ]

        result = AnalysisTargetMatcher.get_linear_conv_layers(mock_model)

        self.assertEqual(result, ['linear1', 'conv1'])

    def test_analysis_target_matcher_filter_layers_by_patterns(self):
        """测试AnalysisTargetMatcher的filter_layers_by_patterns方法"""
        from msmodelslim.app.analysis_service.analysis_methods import AnalysisTargetMatcher

        layer_names = ['layer1.linear', 'layer2.conv', 'layer3.other']

        # 测试通配符模式
        result = AnalysisTargetMatcher.filter_layers_by_patterns(layer_names, ['*'])
        self.assertEqual(result, layer_names)

        # 测试具体模式
        result = AnalysisTargetMatcher.filter_layers_by_patterns(layer_names, ['layer1.*'])
        self.assertEqual(result, ['layer1.linear'])

        # 测试空模式
        result = AnalysisTargetMatcher.filter_layers_by_patterns(layer_names, [])
        self.assertEqual(result, layer_names)

    def test_quantile_analysis_method(self):
        """测试QuantileAnalysisMethod"""
        from msmodelslim.app.analysis_service.analysis_methods import QuantileAnalysisMethod

        method = QuantileAnalysisMethod(sample_step=10)

        # 测试name属性
        self.assertEqual(method.name, 'quantile')

        # 测试compute_score方法
        layer_data = {
            'tensor': [torch.tensor([[1.0, 2.0, 3.0, 4.0]])],
            'device': torch.device('cpu')
        }

        score = method.compute_score(layer_data)
        self.assertIsInstance(score, float)

        # 测试get_hook方法
        hook = method.get_hook()
        self.assertTrue(callable(hook))

    def test_std_analysis_method(self):
        """测试StdAnalysisMethod"""
        from msmodelslim.app.analysis_service.analysis_methods import StdAnalysisMethod

        method = StdAnalysisMethod()

        # 测试name属性
        self.assertEqual(method.name, 'std')

        # 测试compute_score方法
        layer_data = {
            't_max': torch.tensor(5.0),
            't_min': torch.tensor(1.0),
            'std': torch.tensor(2.0)
        }

        score = method.compute_score(layer_data)
        self.assertIsInstance(score, float)

        # 测试get_hook方法
        hook = method.get_hook()
        self.assertTrue(callable(hook))

    def test_kurtosis_analysis_method(self):
        """测试KurtosisAnalysisMethod"""
        from msmodelslim.app.analysis_service.analysis_methods import KurtosisAnalysisMethod

        method = KurtosisAnalysisMethod(sample_step=10)

        # 测试name属性
        self.assertEqual(method.name, 'kurtosis')

        # 测试compute_score方法
        layer_data = {
            'tensor': [torch.tensor([[1.0, 2.0, 3.0, 4.0]])],
            'device': torch.device('cpu')
        }

        score = method.compute_score(layer_data)
        self.assertIsInstance(score, float)

        # 测试get_hook方法
        hook = method.get_hook()
        self.assertTrue(callable(hook))

    def test_analysis_method_factory(self):
        """测试AnalysisMethodFactory"""
        from msmodelslim.app.analysis_service.analysis_methods import AnalysisMethodFactory

        # 测试create_method方法
        method = AnalysisMethodFactory.create_method('std')
        self.assertEqual(method.name, 'std')

        # 测试无效方法名
        with self.assertRaises(ValueError):
            AnalysisMethodFactory.create_method('invalid_method')

        # 测试register_method方法
        from msmodelslim.app.analysis_service.analysis_methods import LayerAnalysisMethod

        class TestMethod(LayerAnalysisMethod):
            @property
            def name(self):
                return 'test'

            def get_hook(self):
                return lambda: None

            def compute_score(self, layer_data):
                return 0.0

        AnalysisMethodFactory.register_method('test', TestMethod)
        method = AnalysisMethodFactory.create_method('test')
        self.assertIsInstance(method, TestMethod)

        # 测试get_supported_methods方法
        supported = AnalysisMethodFactory.get_supported_methods()
        self.assertIn('std', supported)
        self.assertIn('test', supported)

    def test_kurtosis_function(self):
        """测试kurtosis函数"""
        from msmodelslim.app.analysis_service.analysis_methods import kurtosis

        # 创建测试张量
        x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

        result = kurtosis(x)
        self.assertIsInstance(result, torch.Tensor)

        # 测试带维度的kurtosis
        x_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        result = kurtosis(x_2d, dim=0)
        self.assertIsInstance(result, torch.Tensor)


class TestAnalysisResult(TestComprehensiveAnalysisCoverage):
    """测试AnalysisResult类"""

    def test_analysis_result_init(self):
        """测试AnalysisResult初始化"""
        from msmodelslim.app.analysis_service.layer_selector import AnalysisResult

        layer_scores = [{'name': 'layer1', 'score': 2.0}, {'name': 'layer2', 'score': 1.0}]
        result = AnalysisResult(layer_scores, 'test_method', ['*'])

        self.assertEqual(result.layer_scores, layer_scores)
        self.assertEqual(result.method, 'test_method')
        self.assertEqual(result.patterns, ['*'])

    def test_get_sorted_layers(self):
        """测试get_sorted_layers方法"""
        from msmodelslim.app.analysis_service.layer_selector import AnalysisResult

        layer_scores = [
            {'name': 'layer1', 'score': 2.0},
            {'name': 'layer2', 'score': 1.0},
            {'name': 'layer3', 'score': 3.0}
        ]
        result = AnalysisResult(layer_scores, 'test_method', ['*'])

        # 测试升序排序
        sorted_layers = result.get_sorted_layers(reverse=False)
        self.assertEqual(sorted_layers[0]['name'], 'layer2')
        self.assertEqual(sorted_layers[1]['name'], 'layer1')
        self.assertEqual(sorted_layers[2]['name'], 'layer3')

        # 测试降序排序（默认）
        sorted_layers = result.get_sorted_layers(reverse=True)
        self.assertEqual(sorted_layers[0]['name'], 'layer3')
        self.assertEqual(sorted_layers[1]['name'], 'layer1')
        self.assertEqual(sorted_layers[2]['name'], 'layer2')


if __name__ == '__main__':
    unittest.main()